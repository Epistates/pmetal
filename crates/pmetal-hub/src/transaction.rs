//! Atomic multi-artifact staging, verification, commit, and rollback.
//!
//! When downloading or exporting paired artifacts (for example, a target model
//! alongside its speculative drafter checkpoint), partial failure must not leave
//! a mismatched pair on disk. [`ArtifactTransaction`] stages every file first,
//! verifies sizes and SHA-256 digests, renames them into place with sibling
//! backups for pre-existing files, and restores all backups if any commit step
//! fails.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TX_NONCE: AtomicU64 = AtomicU64::new(0);

/// Fsync a regular file to stable storage.
fn sync_file(path: &Path) -> io::Result<()> {
    fs::File::open(path)?.sync_all()
}

/// Best-effort fsync of a file's parent directory so renames and unlinks survive
/// power loss on POSIX filesystems.
fn sync_parent_dir(path: &Path) {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Ok(dir) = fs::File::open(parent) {
        let _ = dir.sync_all();
    }
}

fn is_cross_device(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::CrossesDevices {
        return true;
    }
    #[cfg(unix)]
    if err.raw_os_error() == Some(18) {
        // EXDEV on macOS/Linux
        return true;
    }
    false
}

/// Copy `src` to a sibling temp file next to `dst`, fsync it, atomically rename
/// it into `dst`, fsync the destination directory, and unlink `src`.
fn copy_atomic_replace(src: &Path, dst: &Path) -> io::Result<()> {
    let parent = dst
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = dst
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");
    let seq = TX_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".pmetal-xdev-{}-{seq}-{name}", std::process::id()));
    let result = (|| -> io::Result<()> {
        let mut reader = fs::File::open(src)?;
        let mut writer = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        io::copy(&mut reader, &mut writer)?;
        writer.sync_all()?;
        drop(writer);
        fs::rename(&tmp, dst)?;
        sync_parent_dir(dst);
        let _ = fs::remove_file(src);
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Move `src` to `dst`, falling back to atomic copy-fsync-rename on `EXDEV`.
fn move_or_copy(src: &Path, dst: &Path) -> io::Result<()> {
    match fs::rename(src, dst) {
        Ok(()) => {
            sync_parent_dir(dst);
            Ok(())
        }
        Err(err) if is_cross_device(&err) => copy_atomic_replace(src, dst),
        Err(err) => Err(err),
    }
}

/// Compute the lowercase hex SHA-256 digest of a file on disk.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    crate::download::sha256_of(path)
}

/// One staged artifact participating in an [`ArtifactTransaction`].
#[derive(Debug, Clone)]
pub struct ArtifactEntry {
    /// Final destination path committed on success.
    pub target_path: PathBuf,
    /// Temporary staged file holding the candidate bytes.
    pub staged_path: PathBuf,
    /// Optional expected lowercase/uppercase hex SHA-256 digest.
    pub expected_sha256: Option<String>,
    /// Optional expected byte length.
    pub expected_size: Option<u64>,
}

/// Tracks a backup created when replacing an existing destination file.
struct CommittedEntry {
    target_path: PathBuf,
    backup_path: Option<PathBuf>,
}

/// Atomic multi-artifact transaction (stage -> verify SHA-256 -> rename commit
/// -> rollback on failure).
#[derive(Debug)]
pub struct ArtifactTransaction {
    staging_root: PathBuf,
    entries: Vec<ArtifactEntry>,
    nonce: u64,
    committed: bool,
}

impl ArtifactTransaction {
    /// Create a new transaction staging files under `staging_root`.
    pub fn new(staging_root: impl Into<PathBuf>) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let seq = TX_NONCE.fetch_add(1, Ordering::Relaxed);
        let nonce = now ^ (u64::from(std::process::id()) << 32) ^ seq;
        Self {
            staging_root: staging_root.into(),
            entries: Vec::new(),
            nonce,
            committed: false,
        }
    }

    /// The staging root directory owned by this transaction.
    pub fn staging_root(&self) -> &Path {
        &self.staging_root
    }

    /// Number of staged artifacts currently enrolled.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no artifacts have been staged yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Register an already-written staged file for atomic verification and commit.
    pub fn stage_file(
        &mut self,
        target_path: PathBuf,
        staged_path: PathBuf,
        expected_sha256: Option<String>,
        expected_size: Option<u64>,
    ) {
        self.entries.push(ArtifactEntry {
            target_path,
            staged_path,
            expected_sha256,
            expected_size,
        });
    }

    /// Write `bytes` to a staging file under [`Self::staging_root`] and enroll it.
    pub fn stage_bytes(
        &mut self,
        label: &str,
        target_path: PathBuf,
        bytes: &[u8],
        expected_sha256: Option<String>,
    ) -> io::Result<PathBuf> {
        if label.is_empty()
            || label.contains('/')
            || label.contains('\\')
            || label.contains("..")
            || label.contains('\0')
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid staging artifact label: {label:?}"),
            ));
        }
        fs::create_dir_all(&self.staging_root)?;
        let idx = self.entries.len();
        let staged_path = self
            .staging_root
            .join(format!(".stage-{}-{idx}-{label}", self.nonce));
        {
            use std::io::Write;
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&staged_path)?;
            file.write_all(bytes)?;
            file.sync_all()?;
        }
        let size = bytes.len() as u64;
        self.entries.push(ArtifactEntry {
            target_path,
            staged_path: staged_path.clone(),
            expected_sha256,
            expected_size: Some(size),
        });
        Ok(staged_path)
    }

    /// Verify that every staged artifact exists and matches its declared size
    /// and SHA-256 digest before any destination path is modified.
    pub fn verify_all(&self) -> io::Result<()> {
        for entry in &self.entries {
            let meta = fs::metadata(&entry.staged_path).map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!(
                        "staged artifact missing for {}: {} ({e})",
                        entry.target_path.display(),
                        entry.staged_path.display()
                    ),
                )
            })?;
            if let Some(expected_size) = entry.expected_size
                && meta.len() != expected_size
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "staged artifact size mismatch for {}: expected {expected_size} bytes, got {}",
                        entry.target_path.display(),
                        meta.len()
                    ),
                ));
            }
            if let Some(ref expected_hex) = entry.expected_sha256 {
                let actual = sha256_file(&entry.staged_path)?;
                if !actual.eq_ignore_ascii_case(expected_hex.trim()) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "SHA-256 mismatch for {}: expected {expected_hex}, got {actual}",
                            entry.target_path.display()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Verify all staged artifacts and atomically rename them into place.
    ///
    /// If any verification or rename step fails, all previously moved targets
    /// are rolled back to their prior state (restoring backups when present)
    /// and staged files are cleaned up.
    pub fn commit(mut self) -> io::Result<Vec<PathBuf>> {
        if let Err(err) = self.verify_all() {
            self.rollback();
            return Err(err);
        }

        let mut moved: Vec<CommittedEntry> = Vec::with_capacity(self.entries.len());
        let mut commit_err: Option<io::Error> = None;

        for (idx, entry) in self.entries.iter().enumerate() {
            let step = (|| -> io::Result<CommittedEntry> {
                sync_file(&entry.staged_path)?;
                if let Some(parent) = entry.target_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                let backup_path = if entry.target_path.exists() {
                    let parent = entry.target_path.parent().unwrap_or_else(|| Path::new("."));
                    let name = entry
                        .target_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("artifact");
                    let bak = parent.join(format!(".pmetal-bak-{}-{idx}-{name}", self.nonce));
                    fs::rename(&entry.target_path, &bak)?;
                    sync_parent_dir(&entry.target_path);
                    Some(bak)
                } else {
                    None
                };
                if let Err(move_err) = move_or_copy(&entry.staged_path, &entry.target_path) {
                    if let Some(ref bak) = backup_path {
                        let _ = fs::rename(bak, &entry.target_path);
                        sync_parent_dir(&entry.target_path);
                    }
                    return Err(move_err);
                }
                Ok(CommittedEntry {
                    target_path: entry.target_path.clone(),
                    backup_path,
                })
            })();

            match step {
                Ok(committed) => moved.push(committed),
                Err(e) => {
                    commit_err = Some(e);
                    break;
                }
            }
        }

        if let Some(err) = commit_err {
            // Roll back in reverse order so earlier targets return to prior state.
            for done in moved.into_iter().rev() {
                let _ = fs::remove_file(&done.target_path);
                if let Some(bak) = done.backup_path {
                    let _ = fs::rename(bak, &done.target_path);
                }
                sync_parent_dir(&done.target_path);
            }
            self.rollback();
            return Err(err);
        }

        // All renames succeeded; remove sibling backups and sync directories.
        let targets: Vec<PathBuf> = moved.iter().map(|m| m.target_path.clone()).collect();
        for done in moved {
            if let Some(bak) = done.backup_path {
                let _ = fs::remove_file(bak);
                sync_parent_dir(&done.target_path);
            }
        }
        self.committed = true;
        Ok(targets)
    }

    /// Remove any remaining staged files owned by this transaction.
    pub fn rollback(&mut self) {
        if self.committed {
            return;
        }
        for entry in &self.entries {
            let _ = fs::remove_file(&entry.staged_path);
        }
        self.committed = true;
    }
}

impl Drop for ArtifactTransaction {
    fn drop(&mut self) {
        self.rollback();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn hex_sha256(bytes: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(bytes);
        let digest = h.finalize();
        let mut out = String::with_capacity(digest.len() * 2);
        for b in digest {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }

    #[test]
    fn commits_paired_model_and_drafter_atomically() {
        let tmp = tempfile::tempdir().unwrap();
        let staging = tmp.path().join("staging");
        let model_dest = tmp.path().join("model/weights.safetensors");
        let draft_dest = tmp.path().join("drafter/weights.safetensors");
        let model_bytes = b"model-weights-v2";
        let draft_bytes = b"draft-weights-v2";

        let mut tx = ArtifactTransaction::new(&staging);
        let s1 = tx
            .stage_bytes(
                "model.st",
                model_dest.clone(),
                model_bytes,
                Some(hex_sha256(model_bytes)),
            )
            .unwrap();
        let s2 = tx
            .stage_bytes(
                "draft.st",
                draft_dest.clone(),
                draft_bytes,
                Some(hex_sha256(draft_bytes)),
            )
            .unwrap();
        let committed = tx.commit().unwrap();
        assert_eq!(committed.len(), 2);
        assert_eq!(fs::read(&model_dest).unwrap(), model_bytes);
        assert_eq!(fs::read(&draft_dest).unwrap(), draft_bytes);
        assert!(!s1.exists());
        assert!(!s2.exists());
    }

    #[test]
    fn rejects_sha256_mismatch_without_touching_existing_targets() {
        let tmp = tempfile::tempdir().unwrap();
        let staging = tmp.path().join("staging");
        let model_dest = tmp.path().join("model.st");
        fs::write(&model_dest, b"old-good-model").unwrap();

        let mut tx = ArtifactTransaction::new(&staging);
        let s1 = tx
            .stage_bytes(
                "model.st",
                model_dest.clone(),
                b"corrupted-model",
                Some("0".repeat(64)),
            )
            .unwrap();
        let err = tx.commit().unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert_eq!(fs::read(&model_dest).unwrap(), b"old-good-model");
        assert!(!s1.exists());
    }

    #[test]
    fn rolls_back_first_target_when_second_rename_fails() {
        let tmp = tempfile::tempdir().unwrap();
        let staging = tmp.path().join("staging");
        let model_dest = tmp.path().join("model.st");
        let blocker = tmp.path().join("blocker_file");
        // Force the second commit step to fail: its parent path is a regular
        // file, so `create_dir_all` fails deterministically after the first
        // target has already been moved into place.
        fs::write(&model_dest, b"v1-model").unwrap();
        fs::write(&blocker, b"not-a-directory").unwrap();
        let draft_dest = blocker.join("draft.st");

        let mut tx = ArtifactTransaction::new(&staging);
        let s1 = tx
            .stage_bytes(
                "model.st",
                model_dest.clone(),
                b"v2-model",
                Some(hex_sha256(b"v2-model")),
            )
            .unwrap();
        let s2 = tx
            .stage_bytes(
                "draft.st",
                draft_dest,
                b"v2-draft",
                Some(hex_sha256(b"v2-draft")),
            )
            .unwrap();
        assert!(tx.commit().is_err());
        assert_eq!(fs::read(&model_dest).unwrap(), b"v1-model");
        assert!(!s1.exists());
        assert!(!s2.exists());
        // No leftover `.pmetal-bak-*` backup files.
        let leftover: Vec<_> = fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".pmetal-bak-"))
            .collect();
        assert!(leftover.is_empty(), "leftover backups: {leftover:?}");
    }

    #[test]
    fn copy_atomic_replace_replaces_target_and_removes_source() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("src.bin");
        let dst = tmp.path().join("dst.bin");
        fs::write(&src, b"new-payload").unwrap();
        fs::write(&dst, b"old-payload").unwrap();

        copy_atomic_replace(&src, &dst).unwrap();
        assert_eq!(fs::read(&dst).unwrap(), b"new-payload");
        assert!(!src.exists());
    }

    #[test]
    fn is_cross_device_recognizes_exdev() {
        assert!(is_cross_device(&io::Error::from(
            io::ErrorKind::CrossesDevices
        )));
        #[cfg(unix)]
        assert!(is_cross_device(&io::Error::from_raw_os_error(18)));
        assert!(!is_cross_device(&io::Error::from(io::ErrorKind::NotFound)));
    }
}
