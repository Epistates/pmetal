//! 4 KiB-aligned, crash-safe `PSSS` slab stream store and APFS volume selector.
//!
//! Layout of `model.sss`:
//! - Bytes `[0, 4096)`: zero-padded header starting with magic `PSSS`,
//!   little-endian `u32` format version (`1`), `u64` slab count, and `u64` total
//!   data size.
//! - Every slab begins at a 4096-byte-aligned offset (`O_DIRECT` / `F_NOCACHE`
//!   ready) and is zero-padded to the next 4096-byte boundary.
//!
//! `model.sss.idx` is a JSON manifest recording the caller's `meta` reuse key
//! and per-slab `crc32c` checksums. [`SssWriter`] writes to `.tmp` files,
//! `fsync`s both, renames the data file first and the index file last, and
//! `fsync`s the parent directory so readers never observe a half-committed store.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crc::{CRC_32_ISCSI, Crc};
use serde::{Deserialize, Serialize};

pub use crate::volume_selector::{SSS_VOLUME_KEEP_FREE_FRACTION, StoreVolumeSelector, VolumeInfo};

/// Binary magic bytes starting every `model.sss` file.
pub const SSS_MAGIC: [u8; 4] = *b"PSSS";

/// Format version written into both the binary header and JSON index.
pub const SSS_FORMAT_VERSION: u32 = 1;

/// Slab and header alignment boundary in bytes (4 KiB).
pub const SSS_ALIGNMENT: usize = 4096;

/// Size of the zero-padded `model.sss` header in bytes.
pub const SSS_HEADER_BYTES: usize = SSS_ALIGNMENT;

/// Suffix appended to `model.sss` for its JSON manifest.
pub const SSS_INDEX_SUFFIX: &str = ".idx";

/// Checksum algorithm recorded in `model.sss.idx`.
pub const SSS_CHECKSUM_ALGO: &str = "crc32c";

const CRC32C: Crc<u32> = Crc::<u32>::new(&CRC_32_ISCSI);
const HEADER_PREFIX_BYTES: usize = 24; // 4 + 4 + 8 + 8

/// Unique slab identifier `(layer_idx, part_or_expert_idx)`.
pub type SlabKey = (u32, u32);

/// Errors produced by [`SssWriter`] and [`SssReader`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SssError {
    #[error("I/O error on `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid SSS store format: {0}")]
    Format(String),

    #[error("slab {key:?} crc32c mismatch: expected {expected:#010x}, got {actual:#010x}")]
    ChecksumMismatch {
        key: SlabKey,
        expected: u32,
        actual: u32,
    },

    #[error("slab {0:?} not found")]
    SlabNotFound(SlabKey),

    #[error("invalid slab write: {0}")]
    InvalidWrite(String),

    #[error("incomplete slabs on finish: {0}")]
    IncompleteSlabs(String),
}

fn io_err(path: &Path, source: std::io::Error) -> SssError {
    SssError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Compute CRC-32C (Castagnoli / iSCSI) over `bytes`.
pub fn slab_crc32c(bytes: &[u8]) -> u32 {
    CRC32C.checksum(bytes)
}

fn align_up(n: u64) -> u64 {
    let a = SSS_ALIGNMENT as u64;
    n.div_ceil(a).saturating_mul(a)
}

fn idx_path_for(data_path: &Path) -> PathBuf {
    let mut os = data_path.as_os_str().to_os_string();
    os.push(SSS_INDEX_SUFFIX);
    PathBuf::from(os)
}

fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

/// One slab entry recorded in `model.sss.idx`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlabEntry {
    pub key: SlabKey,
    pub kind: String,
    pub offset: u64,
    pub nbytes: u64,
    pub crc32c: u32,
}

/// JSON manifest written atomically to `model.sss.idx`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SssIndex {
    pub format: String,
    pub version: u32,
    pub alignment: usize,
    pub checksum_algo: String,
    pub data_nbytes: u64,
    pub meta: serde_json::Value,
    pub slabs: Vec<SlabEntry>,
}

struct Coverage {
    sizes: BTreeMap<SlabKey, usize>,
    ranges: BTreeMap<SlabKey, Vec<(usize, usize)>>,
}

impl Coverage {
    fn new(slabs: &[(SlabKey, usize)]) -> Result<Self, SssError> {
        let mut sizes = BTreeMap::new();
        let mut ranges = BTreeMap::new();
        for &(key, nbytes) in slabs {
            if nbytes == 0 {
                return Err(SssError::InvalidWrite(format!(
                    "slab {key:?} must have non-zero size"
                )));
            }
            if sizes.insert(key, nbytes).is_some() {
                return Err(SssError::InvalidWrite(format!(
                    "slab {key:?} declared twice"
                )));
            }
            ranges.insert(key, Vec::new());
        }
        Ok(Self { sizes, ranges })
    }

    fn record(&mut self, key: SlabKey, start: usize, len: usize) -> Result<(), SssError> {
        let &size = self.sizes.get(&key).ok_or(SssError::SlabNotFound(key))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| SssError::InvalidWrite(format!("overflow writing slab {key:?}")))?;
        if end > size {
            return Err(SssError::InvalidWrite(format!(
                "write [{start}, {end}) exceeds slab {key:?} size {size}"
            )));
        }
        let spans = self.ranges.entry(key).or_default();
        for &(a, b) in spans.iter() {
            if start < b && a < end {
                return Err(SssError::InvalidWrite(format!(
                    "write [{start}, {end}) overlaps [{a}, {b}) in slab {key:?}"
                )));
            }
        }
        spans.push((start, end));
        Ok(())
    }

    fn check_complete(&self) -> Result<(), SssError> {
        for (&key, &size) in &self.sizes {
            let covered: usize = self
                .ranges
                .get(&key)
                .map(|v| v.iter().map(|(a, b)| b - a).sum())
                .unwrap_or(0);
            if covered != size {
                return Err(SssError::IncompleteSlabs(format!(
                    "slab {key:?} missing {} bytes",
                    size.saturating_sub(covered)
                )));
            }
        }
        Ok(())
    }
}

/// Crash-safe writer for 4 KiB-aligned `model.sss` + `model.sss.idx` stores.
pub struct SssWriter {
    data_path: PathBuf,
    idx_path: PathBuf,
    tmp_data_path: PathBuf,
    tmp_idx_path: PathBuf,
    file: Option<File>,
    data_nbytes: u64,
    meta: serde_json::Value,
    entries: Vec<SlabEntry>,
    offsets: BTreeMap<SlabKey, u64>,
    coverage: Coverage,
    finished: bool,
}

impl SssWriter {
    /// Create a new staged store using default slab kind `"layer"`.
    pub fn create(
        data_path: impl AsRef<Path>,
        slabs: &[(SlabKey, usize)],
        meta: serde_json::Value,
    ) -> Result<Self, SssError> {
        Self::create_with_kinds(data_path, slabs, meta, &BTreeMap::new())
    }

    /// Create a new staged store with per-slab `kind` metadata.
    pub fn create_with_kinds(
        data_path: impl AsRef<Path>,
        slabs: &[(SlabKey, usize)],
        meta: serde_json::Value,
        kinds: &BTreeMap<SlabKey, String>,
    ) -> Result<Self, SssError> {
        let data_path = data_path.as_ref().to_path_buf();
        let idx_path = idx_path_for(&data_path);
        let tmp_data_path = tmp_path_for(&data_path);
        let tmp_idx_path = tmp_path_for(&idx_path);
        let coverage = Coverage::new(slabs)?;

        let parent = data_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;

        let mut offset = SSS_HEADER_BYTES as u64;
        let mut entries = Vec::with_capacity(slabs.len());
        let mut offsets = BTreeMap::new();
        for &(key, nbytes) in slabs {
            offsets.insert(key, offset);
            entries.push(SlabEntry {
                key,
                kind: kinds
                    .get(&key)
                    .cloned()
                    .unwrap_or_else(|| "layer".to_owned()),
                offset,
                nbytes: nbytes as u64,
                crc32c: 0,
            });
            offset = offset.saturating_add(align_up(nbytes as u64));
        }

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_data_path)
            .map_err(|e| io_err(&tmp_data_path, e))?;
        file.set_len(offset)
            .map_err(|e| io_err(&tmp_data_path, e))?;

        let mut header = [0u8; SSS_HEADER_BYTES];
        header[0..4].copy_from_slice(&SSS_MAGIC);
        header[4..8].copy_from_slice(&SSS_FORMAT_VERSION.to_le_bytes());
        header[8..16].copy_from_slice(&(entries.len() as u64).to_le_bytes());
        header[16..24].copy_from_slice(&offset.to_le_bytes());
        file.write_all_at(&header, 0)
            .map_err(|e| io_err(&tmp_data_path, e))?;

        Ok(Self {
            data_path,
            idx_path,
            tmp_data_path,
            tmp_idx_path,
            file: Some(file),
            data_nbytes: offset,
            meta,
            entries,
            offsets,
            coverage,
            finished: false,
        })
    }

    /// Write `data` at byte `offset` within slab `key`.
    pub fn write(&mut self, key: SlabKey, offset: usize, data: &[u8]) -> Result<(), SssError> {
        self.coverage.record(key, offset, data.len())?;
        let base = *self.offsets.get(&key).ok_or(SssError::SlabNotFound(key))?;
        let file = self
            .file
            .as_ref()
            .ok_or_else(|| SssError::Format("writer already closed".to_owned()))?;
        file.write_all_at(data, base + offset as u64)
            .map_err(|e| io_err(&self.tmp_data_path, e))
    }

    /// Verify completeness, checksum every slab from disk, `fsync` both `.tmp`
    /// files, rename data first and index last, and `fsync` the parent directory.
    pub fn finish(mut self) -> Result<SssReader, SssError> {
        self.coverage.check_complete()?;
        let file = self
            .file
            .take()
            .ok_or_else(|| SssError::Format("writer already closed".to_owned()))?;
        file.sync_all()
            .map_err(|e| io_err(&self.tmp_data_path, e))?;

        for entry in &mut self.entries {
            entry.crc32c = crc_file_range(&file, entry.offset, entry.nbytes, &self.tmp_data_path)?;
        }
        drop(file);

        let index = SssIndex {
            format: "pmetal.sss".to_owned(),
            version: SSS_FORMAT_VERSION,
            alignment: SSS_ALIGNMENT,
            checksum_algo: SSS_CHECKSUM_ALGO.to_owned(),
            data_nbytes: self.data_nbytes,
            meta: self.meta.clone(),
            slabs: self.entries.clone(),
        };
        let json = serde_json::to_vec_pretty(&index)
            .map_err(|e| SssError::Format(format!("serialize index: {e}")))?;

        let mut idx_file =
            File::create(&self.tmp_idx_path).map_err(|e| io_err(&self.tmp_idx_path, e))?;
        idx_file
            .write_all(&json)
            .map_err(|e| io_err(&self.tmp_idx_path, e))?;
        idx_file
            .write_all(b"\n")
            .map_err(|e| io_err(&self.tmp_idx_path, e))?;
        idx_file
            .sync_all()
            .map_err(|e| io_err(&self.tmp_idx_path, e))?;
        drop(idx_file);

        // Commit data first, index last.
        fs::rename(&self.tmp_data_path, &self.data_path).map_err(|e| io_err(&self.data_path, e))?;
        fs::rename(&self.tmp_idx_path, &self.idx_path).map_err(|e| io_err(&self.idx_path, e))?;

        let parent = self
            .data_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        File::open(parent)
            .and_then(|d| d.sync_all())
            .map_err(|e| io_err(parent, e))?;

        self.finished = true;
        SssReader::open(&self.data_path)
    }

    /// Remove staged temporary files without committing anything.
    pub fn abort(mut self) {
        self.cleanup();
    }

    fn cleanup(&mut self) {
        self.file.take();
        if !self.finished {
            let _ = fs::remove_file(&self.tmp_data_path);
            let _ = fs::remove_file(&self.tmp_idx_path);
        }
    }
}

impl Drop for SssWriter {
    fn drop(&mut self) {
        self.cleanup();
    }
}

fn crc_file_range(file: &File, offset: u64, nbytes: u64, path: &Path) -> Result<u32, SssError> {
    let mut digest = CRC32C.digest();
    let mut buf = vec![0u8; (nbytes as usize).min(1 << 20)];
    let mut pos = offset;
    let mut left = nbytes;
    while left > 0 {
        let take = (left as usize).min(buf.len());
        file.read_exact_at(&mut buf[..take], pos)
            .map_err(|e| io_err(path, e))?;
        digest.update(&buf[..take]);
        pos += take as u64;
        left -= take as u64;
    }
    Ok(digest.finalize())
}

/// Verified reader for a committed `model.sss` + `model.sss.idx` store.
pub struct SssReader {
    data_path: PathBuf,
    file: File,
    index: SssIndex,
    by_key: BTreeMap<SlabKey, usize>,
}

impl SssReader {
    /// Open and validate a committed `model.sss` store header and index.
    pub fn open(data_path: impl AsRef<Path>) -> Result<Self, SssError> {
        let data_path = data_path.as_ref().to_path_buf();
        let idx_path = idx_path_for(&data_path);
        let idx_bytes = fs::read(&idx_path).map_err(|e| io_err(&idx_path, e))?;
        let index: SssIndex = serde_json::from_slice(&idx_bytes)
            .map_err(|e| SssError::Format(format!("parse index: {e}")))?;
        if index.format != "pmetal.sss" || index.version != SSS_FORMAT_VERSION {
            return Err(SssError::Format(format!(
                "unsupported format {} v{}",
                index.format, index.version
            )));
        }
        if index.alignment != SSS_ALIGNMENT || index.checksum_algo != SSS_CHECKSUM_ALGO {
            return Err(SssError::Format(format!(
                "unsupported alignment {} or checksum {}",
                index.alignment, index.checksum_algo
            )));
        }

        let file = File::open(&data_path).map_err(|e| io_err(&data_path, e))?;
        let meta = file.metadata().map_err(|e| io_err(&data_path, e))?;
        if !meta.is_file() {
            return Err(SssError::Format(
                "data path is not a regular file".to_owned(),
            ));
        }
        if meta.len() != index.data_nbytes {
            return Err(SssError::Format(format!(
                "size mismatch: file is {} bytes, index expects {}",
                meta.len(),
                index.data_nbytes
            )));
        }

        let mut header = [0u8; HEADER_PREFIX_BYTES];
        file.read_exact_at(&mut header, 0)
            .map_err(|e| io_err(&data_path, e))?;
        let magic = &header[0..4];
        let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        let count = u64::from_le_bytes([
            header[8], header[9], header[10], header[11], header[12], header[13], header[14],
            header[15],
        ]);
        let total = u64::from_le_bytes([
            header[16], header[17], header[18], header[19], header[20], header[21], header[22],
            header[23],
        ]);
        if magic != SSS_MAGIC
            || version != SSS_FORMAT_VERSION
            || count != index.slabs.len() as u64
            || total != index.data_nbytes
        {
            return Err(SssError::Format("header does not match index".to_owned()));
        }

        let mut by_key = BTreeMap::new();
        for (idx, entry) in index.slabs.iter().enumerate() {
            if entry.offset % (SSS_ALIGNMENT as u64) != 0 {
                return Err(SssError::Format(format!(
                    "slab {:?} offset {} is not {}-byte aligned",
                    entry.key, entry.offset, SSS_ALIGNMENT
                )));
            }
            if entry.offset.saturating_add(entry.nbytes) > index.data_nbytes {
                return Err(SssError::Format(format!(
                    "slab {:?} extends past data_nbytes",
                    entry.key
                )));
            }
            if by_key.insert(entry.key, idx).is_some() {
                return Err(SssError::Format(format!(
                    "duplicate slab key {:?} in index",
                    entry.key
                )));
            }
        }

        Ok(Self {
            data_path,
            file,
            index,
            by_key,
        })
    }

    /// Reuse an existing store iff it is valid and its `meta` matches `expected_meta`.
    pub fn open_if_matches(
        data_path: impl AsRef<Path>,
        expected_meta: &serde_json::Value,
    ) -> Result<Option<Self>, SssError> {
        let data_path = data_path.as_ref();
        if !idx_path_for(data_path).is_file() || !data_path.is_file() {
            return Ok(None);
        }
        match Self::open(data_path) {
            Ok(reader) if reader.matches_meta(expected_meta) => Ok(Some(reader)),
            Ok(_) | Err(SssError::Format(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// True iff this store's recorded `meta` equals `expected`.
    pub fn matches_meta(&self, expected: &serde_json::Value) -> bool {
        &self.index.meta == expected
    }

    pub fn meta(&self) -> &serde_json::Value {
        &self.index.meta
    }

    pub fn entries(&self) -> &[SlabEntry] {
        &self.index.slabs
    }

    pub fn data_nbytes(&self) -> u64 {
        self.index.data_nbytes
    }

    pub fn path(&self) -> &Path {
        &self.data_path
    }

    /// Read slab `key` into a fresh buffer and verify its `crc32c` checksum.
    pub fn read_slab(&self, key: SlabKey) -> Result<Vec<u8>, SssError> {
        let &idx = self.by_key.get(&key).ok_or(SssError::SlabNotFound(key))?;
        let entry = &self.index.slabs[idx];
        let mut buf = vec![0u8; entry.nbytes as usize];
        self.read_slab_into(key, &mut buf, true)?;
        Ok(buf)
    }

    /// Read slab `key` into caller-provided `dst`, optionally verifying `crc32c`.
    pub fn read_slab_into(
        &self,
        key: SlabKey,
        dst: &mut [u8],
        verify: bool,
    ) -> Result<(), SssError> {
        let &idx = self.by_key.get(&key).ok_or(SssError::SlabNotFound(key))?;
        let entry = &self.index.slabs[idx];
        if dst.len() != entry.nbytes as usize {
            return Err(SssError::InvalidWrite(format!(
                "buffer len {} != slab {key:?} nbytes {}",
                dst.len(),
                entry.nbytes
            )));
        }
        self.file
            .read_exact_at(dst, entry.offset)
            .map_err(|e| io_err(&self.data_path, e))?;
        if verify {
            let actual = slab_crc32c(dst);
            if actual != entry.crc32c {
                return Err(SssError::ChecksumMismatch {
                    key,
                    expected: entry.crc32c,
                    actual,
                });
            }
        }
        Ok(())
    }

    /// Verify every slab's `crc32c` checksum from disk.
    pub fn verify_all(&self) -> Result<(), SssError> {
        for entry in &self.index.slabs {
            let actual = crc_file_range(&self.file, entry.offset, entry.nbytes, &self.data_path)?;
            if actual != entry.crc32c {
                return Err(SssError::ChecksumMismatch {
                    key: entry.key,
                    expected: entry.crc32c,
                    actual,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_reader_roundtrip_alignment_and_reuse() {
        let dir = tempfile::tempdir().unwrap();
        let sss = dir.path().join("model.sss");
        let meta = serde_json::json!({"model": "tiny", "rev": 1});
        let s0: Vec<u8> = (0u8..=255).cycle().take(5000).collect();
        let s1: Vec<u8> = (0u8..=127).cycle().take(123).collect();

        let mut writer = SssWriter::create(
            &sss,
            &[((0, 0), s0.len()), ((1, 2), s1.len())],
            meta.clone(),
        )
        .unwrap();
        writer.write((0, 0), 0, &s0[..2000]).unwrap();
        writer.write((0, 0), 2000, &s0[2000..]).unwrap();
        writer.write((1, 2), 0, &s1).unwrap();
        let reader = writer.finish().unwrap();

        assert_eq!(reader.entries().len(), 2);
        assert_eq!(reader.entries()[0].offset, 4096);
        assert_eq!(reader.entries()[1].offset, 4096 + 8192);
        assert_eq!(reader.data_nbytes(), 4096 + 8192 + 4096);
        assert_eq!(reader.read_slab((0, 0)).unwrap(), s0);
        assert_eq!(reader.read_slab((1, 2)).unwrap(), s1);
        reader.verify_all().unwrap();

        assert!(SssReader::open_if_matches(&sss, &meta).unwrap().is_some());
        let other = serde_json::json!({"model": "tiny", "rev": 2});
        assert!(SssReader::open_if_matches(&sss, &other).unwrap().is_none());

        // Corrupt one byte -> checksum mismatch on read.
        let mut raw = fs::read(&sss).unwrap();
        raw[4096 + 10] ^= 0x01;
        fs::write(&sss, raw).unwrap();
        let err = reader.read_slab((0, 0)).unwrap_err();
        assert!(matches!(
            err,
            SssError::ChecksumMismatch { key: (0, 0), .. }
        ));
    }

    #[test]
    fn writer_rejects_overlap_and_cleans_up_on_abort() {
        let dir = tempfile::tempdir().unwrap();
        let sss = dir.path().join("abort.sss");
        let mut writer = SssWriter::create(&sss, &[((0, 0), 16)], serde_json::json!({})).unwrap();
        writer.write((0, 0), 0, &[1u8; 8]).unwrap();
        let err = writer.write((0, 0), 4, &[2u8; 4]).unwrap_err();
        assert!(matches!(err, SssError::InvalidWrite(_)));
        writer.abort();
        assert!(!sss.exists());
        assert!(!tmp_path_for(&sss).exists());
        assert!(!idx_path_for(&sss).exists());
    }
}
