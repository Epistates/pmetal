//! Following a file another process appends lines to.

use std::path::{Path, PathBuf};

use tokio::io::{AsyncReadExt, AsyncSeekExt};

/// Maximum bytes per read.
const CHUNK: u64 = 256 * 1024;
/// A "line" longer than this has no newline coming and is not a record.
const MAX_PENDING: usize = crate::log::MAX_LINE_BYTES * 4;

/// A reader positioned in a JSONL file that is still being written.
///
/// Each [`poll`](Self::poll) returns the complete lines appended since the last
/// one. A file that does not exist yet is not an error (the writer may not have
/// started), and one that shrank was rewritten, so it is read again from its
/// start.
#[derive(Debug)]
pub struct Tail {
    path: PathBuf,
    offset: u64,
    #[cfg(unix)]
    identity: Option<(u64, u64)>,
    pending: Vec<u8>,
    skipping: bool,
}

impl Tail {
    /// Follow `path` from its start.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            offset: 0,
            #[cfg(unix)]
            identity: None,
            pending: Vec::new(),
            skipping: false,
        }
    }

    /// The file being followed.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Start over from the beginning of the file, forgetting a half-read line.
    pub fn rewind(&mut self) {
        self.offset = 0;
        #[cfg(unix)]
        {
            self.identity = None;
        }
        self.skipping = false;
        self.pending.clear();
    }

    /// Read one chunk of records. After the writer exits, call with `last`
    /// until the result is empty. Only EOF terminates an unterminated record.
    /// Records over 64 KiB are discarded through their next newline.
    pub async fn poll(&mut self, last: bool) -> Vec<String> {
        let mut lines = Vec::new();
        while let Ok((bytes, eof)) = self.read_new().await {
            // Walk each byte once. Draining each line from the front moves
            // the rest of a full chunk once per record.
            for part in bytes.split_inclusive(|&b| b == b'\n') {
                let line = part.strip_suffix(b"\n");
                let data = line.unwrap_or(part);
                if !self.skipping {
                    if self.pending.len() + data.len() > MAX_PENDING {
                        self.skipping = true;
                        self.pending.clear();
                    } else {
                        self.pending.extend_from_slice(data);
                    }
                }
                if line.is_some() {
                    if !self.skipping {
                        lines.push(String::from_utf8_lossy(&self.pending).into_owned());
                        self.pending.clear();
                    }
                    self.skipping = false;
                }
            }
            if last && eof && !self.pending.is_empty() {
                lines.push(String::from_utf8_lossy(&self.pending).into_owned());
                self.pending.clear();
            }
            if !last || eof || !lines.is_empty() {
                break;
            }
        }
        lines
    }

    async fn read_new(&mut self) -> std::io::Result<(Vec<u8>, bool)> {
        let mut file = tokio::fs::File::open(&self.path).await?;
        let meta = file.metadata().await?;
        let len = meta.len();
        #[cfg(unix)]
        let file_id = {
            use std::os::unix::fs::MetadataExt;
            (meta.dev(), meta.ino())
        };
        #[cfg(unix)]
        if self.identity.is_some_and(|prev| prev != file_id) {
            self.rewind();
        }
        if len < self.offset {
            self.rewind();
        }
        #[cfg(unix)]
        {
            self.identity = Some(file_id);
        }
        if len == self.offset {
            return Ok((Vec::new(), true));
        }
        file.seek(std::io::SeekFrom::Start(self.offset)).await?;
        let mut buf = Vec::new();
        let read = file.take(CHUNK).read_to_end(&mut buf).await?;
        self.offset += read as u64;
        Ok((buf, read == 0 || self.offset >= len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[tokio::test]
    async fn final_drain_preserves_a_record_split_inside_utf8() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.jsonl");
        let mut bytes = b"ok!\n".repeat(CHUNK as usize / 4 - 1);
        bytes.extend_from_slice("abc🦀\nlast".as_bytes());
        std::fs::write(&path, bytes).unwrap();
        let mut tail = Tail::new(path);
        let lines = tail.poll(true).await;
        assert_eq!(lines.len(), CHUNK as usize / 4 - 1);
        assert_eq!(tail.poll(true).await, ["abc🦀", "last"]);
        assert!(tail.poll(true).await.is_empty());
    }

    #[tokio::test]
    async fn skips_an_oversized_record_without_returning_its_suffix() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.jsonl");
        let mut bytes = vec![b'x'; CHUNK as usize];
        bytes.extend_from_slice(b"suffix\nvalid\n");
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(Tail::new(path).poll(true).await, ["valid"]);
    }

    #[tokio::test]
    async fn complete_lines_are_returned_once_and_a_partial_one_waits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.jsonl");
        let mut tail = Tail::new(&path);
        // Not there yet.
        assert!(tail.poll(false).await.is_empty());

        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(b"one\ntwo\nthr").unwrap();
        assert_eq!(tail.poll(false).await, ["one", "two"]);
        file.write_all(b"ee\nfour").unwrap();
        assert_eq!(tail.poll(false).await, ["three"]);
        assert!(tail.poll(false).await.is_empty());
        // At the end of the job the unterminated line counts.
        assert_eq!(tail.poll(true).await, ["four"]);
    }

    #[tokio::test]
    async fn a_rewritten_file_is_read_from_its_start() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.jsonl");
        std::fs::write(&path, "aaaa\nbbbb\n").unwrap();
        let mut tail = Tail::new(&path);
        assert_eq!(tail.poll(false).await, ["aaaa", "bbbb"]);
        std::fs::write(&path, "c\n").unwrap();
        assert_eq!(tail.poll(false).await, ["c"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn atomic_replace_with_same_or_larger_file_rewinds_to_start() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.jsonl");
        let tmp = dir.path().join("m.jsonl.tmp");
        std::fs::write(&path, "aaaa\nbbbb\n").unwrap();
        let mut tail = Tail::new(&path);
        assert_eq!(tail.poll(false).await, ["aaaa", "bbbb"]);

        // Same-length atomic replacement (different inode/dev).
        std::fs::write(&tmp, "cccc\ndddd\n").unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        assert_eq!(tail.poll(false).await, ["cccc", "dddd"]);

        // Larger atomic replacement also rewinds cleanly from offset 0.
        std::fs::write(&tmp, "eeee\nffff\ngggg\n").unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        assert_eq!(tail.poll(false).await, ["eeee", "ffff", "gggg"]);
    }

    #[tokio::test]
    async fn a_runaway_line_with_no_newline_does_not_grow_memory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.jsonl");
        std::fs::write(&path, vec![b'x'; MAX_PENDING * 3]).unwrap();
        let mut tail = Tail::new(&path);
        for _ in 0..8 {
            assert!(tail.poll(false).await.is_empty());
            assert!(tail.pending.len() <= MAX_PENDING + CHUNK as usize);
        }
    }
}
