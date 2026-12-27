//! [`RecallStore`] persistence, lookup, update, and binary format helpers.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use super::*;

impl RecallStore {
    /// Create a new empty recall store locked to `tokenizer_hash`.
    pub fn new(tokenizer_hash: [u8; 32], config: RecallConfig) -> Self {
        Self {
            index: RecallIndex::new(tokenizer_hash, config),
        }
    }

    /// SHA-256 tokenizer identity lock embedded in this store.
    pub fn tokenizer_hash(&self) -> &[u8; 32] {
        self.index.tokenizer_hash()
    }

    /// Active normalized configuration caps.
    pub fn config(&self) -> &RecallConfig {
        self.index.config()
    }

    /// Number of distinct n-gram entries currently held.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Whether the store contains no entries.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Exact serialized on-disk byte size of the current store.
    pub fn serialized_bytes(&self) -> usize {
        self.index.serialized_bytes()
    }

    /// Fetch an entry by exact n-gram key without modifying LRU order.
    pub fn get(&self, key: &[u32]) -> Option<&RecallEntry> {
        self.index.get(key)
    }

    /// Record or corroborate a single `(key, continuation)` n-gram entry.
    ///
    /// Returns `false` if `key` violates `[min_ngram, max_ngram]`, `continuation`
    /// is empty, `max_entries == 0`, or the single entry cannot fit in
    /// `max_disk_bytes`.
    pub fn record_ngram(&mut self, key: &[u32], continuation: &[u32]) -> bool {
        self.index.record_ngram(key, continuation)
    }

    /// Observe a committed token sequence, indexing all n-gram widths in
    /// `min_ngram..=max_ngram` and their verbatim following tokens.
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        self.index.observe_tokens(tokens);
    }

    /// Propose up to `budget` continuation tokens for trailing `context` using
    /// longest-key-first matching over entries meeting `min_corroborations`.
    /// Updates the matched entry's LRU tick on hit.
    pub fn draft(&mut self, context: &[u32], budget: usize) -> Vec<u32> {
        self.index.draft(context, budget)
    }

    /// Immutable variant of [`Self::draft`] that does not touch LRU timestamps.
    pub fn draft_readonly(&self, context: &[u32], budget: usize) -> Vec<u32> {
        self.index.draft_readonly(context, budget)
    }

    /// Serialize the store into its self-verifying `PMRC` binary representation.
    pub fn to_bytes(&self) -> Result<Vec<u8>, RecallError> {
        self.index
            .to_bytes()
            .map_err(|e| recall_error(Path::new(""), e))
    }

    /// Atomically persist the store to `path` with mode `0o600`, `sync_all`,
    /// sibling temp file, atomic rename, and parent-directory fsync.
    pub fn save(&self, path: &Path) -> Result<(), RecallError> {
        let bytes = self.index.to_bytes().map_err(|e| recall_error(path, e))?;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| RecallError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }

        let tmp_path = unique_temp_sibling(path);
        let write_result = write_private_temp_file(&tmp_path, &bytes);
        if let Err(source) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(RecallError::Io {
                path: tmp_path,
                source,
            });
        }

        if let Err(source) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(RecallError::Io {
                path: path.to_path_buf(),
                source,
            });
        }

        // Best-effort parent directory fsync for crash durability.
        #[cfg(unix)]
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && let Ok(dir) = File::open(parent)
        {
            let _ = dir.sync_all();
        }

        Ok(())
    }

    /// Load and strictly verify a persisted recall store from `path`.
    ///
    /// Fails closed on:
    /// - Symlinks or non-regular files ([`RecallError::NotRegularFile`])
    /// - Non-`0o600` permissive/executable file permissions ([`RecallError::InsecurePermissions`])
    /// - Files exceeding `config.max_disk_bytes` ([`RecallError::FileTooLarge`])
    /// - Truncation, trailing bytes, or bad magic/version ([`RecallError::Corrupt`] / [`RecallError::UnsupportedVersion`])
    /// - Any header or payload bitflip ([`RecallError::ChecksumMismatch`])
    /// - Cross-tokenizer hash mismatch ([`RecallError::TokenizerMismatch`])
    pub fn load(
        path: &Path,
        expected_tokenizer_hash: [u8; 32],
        config: RecallConfig,
    ) -> Result<Self, RecallError> {
        let config = config.normalized();
        verify_file_security_and_size(path, config.max_disk_bytes as u64)?;

        let bytes = fs::read(path).map_err(|source| RecallError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let index = RecallIndex::from_bytes(&bytes, expected_tokenizer_hash, config)
            .map_err(|e| recall_error(path, e))?;
        Ok(Self { index })
    }

    /// Load if `path` exists, or initialize an empty store locked to
    /// `expected_tokenizer_hash` if `path` does not exist yet.
    ///
    /// Any security, corruption, or tokenizer-mismatch error on an existing
    /// file is returned fail-closed (never silently ignored).
    pub fn load_or_new(
        path: &Path,
        expected_tokenizer_hash: [u8; 32],
        config: RecallConfig,
    ) -> Result<Self, RecallError> {
        match fs::symlink_metadata(path) {
            Ok(_) => Self::load(path, expected_tokenizer_hash, config),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                Ok(Self::new(expected_tokenizer_hash, config))
            }
            Err(source) => Err(RecallError::Io {
                path: path.to_path_buf(),
                source,
            }),
        }
    }
}

/// Attach `path` to a path-free [`IndexError`], preserving the variant.
fn recall_error(path: &Path, err: IndexError) -> RecallError {
    let path = path.to_path_buf();
    match err {
        IndexError::FileTooLarge {
            actual_bytes,
            max_bytes,
        } => RecallError::FileTooLarge {
            path,
            actual_bytes,
            max_bytes,
        },
        IndexError::Corrupt { reason } => RecallError::Corrupt { path, reason },
        IndexError::ChecksumMismatch { expected, actual } => RecallError::ChecksumMismatch {
            path,
            expected,
            actual,
        },
        IndexError::TokenizerMismatch { expected, actual } => RecallError::TokenizerMismatch {
            path,
            expected_hex: encode_hex_32(&expected),
            actual_hex: encode_hex_32(&actual),
        },
        IndexError::UnsupportedVersion(version) => RecallError::UnsupportedVersion(version),
    }
}

fn unique_temp_sibling(path: &Path) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("recall.pmrc");
    path.with_file_name(format!(".{name}.tmp.{pid}.{seq}"))
}

fn write_private_temp_file(tmp_path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let mut file = opts.open(tmp_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    file.write_all(bytes)?;
    file.flush()?;
    file.sync_all()?;
    Ok(())
}

fn verify_file_security_and_size(path: &Path, max_disk_bytes: u64) -> Result<(), RecallError> {
    let meta = fs::symlink_metadata(path).map_err(|source| RecallError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if !meta.file_type().is_file() {
        return Err(RecallError::NotRegularFile {
            path: path.to_path_buf(),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let mode = meta.mode() & 0o777;
        if (mode & 0o177) != 0 {
            return Err(RecallError::InsecurePermissions {
                path: path.to_path_buf(),
                mode,
            });
        }
    }
    if meta.len() > max_disk_bytes {
        return Err(RecallError::FileTooLarge {
            path: path.to_path_buf(),
            actual_bytes: meta.len(),
            max_bytes: max_disk_bytes,
        });
    }
    Ok(())
}
