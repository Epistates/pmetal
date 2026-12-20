//! Persistent disk recall store for cross-session verbatim n-gram suffix drafting.
//!
//! [`RecallStore`] persists recurring token n-gram -> continuation tables to a
//! private, integrity-checked binary file (`PMRC` format) so repeated code
//! idioms, tool schemas, and prompt structures accelerate speculative drafting
//! across server restarts without extra GPU memory.
//!
//! # Security & Integrity Invariants
//!
//! - **Private `0o600` persistence**: files are written atomically to a unique
//!   sibling temp file created with mode `0o600`, flushed via `sync_all`, and
//!   renamed into place. On load, symlinks, non-regular files, and any file
//!   with group/world or execute permission bits (`mode & 0o177 != 0`) are
//!   rejected fail-closed with [`RecallError::InsecurePermissions`].
//! - **Tokenizer-hash lock**: a domain-separated SHA-256 digest of the active
//!   tokenizer identity is embedded in the header; cross-tokenizer loads fail
//!   closed with [`RecallError::TokenizerMismatch`].
//! - **CRC-32 integrity & hard caps**: every header prefix and payload is
//!   covered by IEEE CRC-32 (`0xEDB88320`), and disk bytes, entry count, and
//!   n-gram width are strictly bounded both in memory and on load.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

/// Magic prefix identifying PMetal Recall Store files (`PMRC`).
pub const RECALL_MAGIC: [u8; 4] = *b"PMRC";

/// Current binary format version.
pub const RECALL_FORMAT_VERSION: u32 = 1;

/// Fixed binary header size in bytes (`4 + 4 + 32 + 4 + 4 + 4 + 4`).
pub const RECALL_HEADER_BYTES: usize = 56;

/// Fixed per-entry serialized metadata overhead in bytes (`u16 + u16 + u32 + u64`).
const ENTRY_HEADER_BYTES: usize = 16;

/// Default maximum serialized disk budget (16 MiB).
pub const DEFAULT_MAX_DISK_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum distinct n-gram entries retained.
pub const DEFAULT_MAX_ENTRIES: usize = 32_768;

/// Default shortest indexed n-gram key width (tokens).
pub const DEFAULT_MIN_NGRAM: usize = 3;

/// Default longest indexed n-gram key width (tokens).
pub const DEFAULT_MAX_NGRAM: usize = 10;

/// Default maximum continuation tokens stored per entry.
pub const DEFAULT_MAX_CONTINUATION_TOKENS: usize = 16;

/// Default corroborations required before an entry is drafted.
pub const DEFAULT_MIN_CORROBORATIONS: u32 = 2;

const TOKENIZER_IDENTITY_DOMAIN: &[u8] = b"pmetal-recall-tokenizer-identity-v1\0";
const TOKENIZER_FILES_DOMAIN: &[u8] = b"pmetal-recall-tokenizer-files-v1\0";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Pure-Rust IEEE CRC-32 (ISO 3309 / HDLC, polynomial 0xEDB88320)
// ---------------------------------------------------------------------------

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut crc = i;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i as usize] = crc;
        i += 1;
    }
    table
};

/// Compute the IEEE 802.3 CRC-32 checksum over `chunks`.
pub fn crc32_ieee_chunks(chunks: &[&[u8]]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for chunk in chunks {
        for &byte in *chunk {
            let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
            crc = (crc >> 8) ^ CRC32_TABLE[idx];
        }
    }
    !crc
}

/// Compute the IEEE 802.3 CRC-32 checksum over `bytes`.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    crc32_ieee_chunks(&[bytes])
}

// ---------------------------------------------------------------------------
// Tokenizer-Hash Lock Helpers
// ---------------------------------------------------------------------------

/// Compute a domain-separated SHA-256 tokenizer lock digest from a canonical
/// tokenizer identity string (e.g. repo ID + vocabulary fingerprint).
pub fn tokenizer_hash_from_identity(identity: &str) -> [u8; 32] {
    tokenizer_hash_from_bytes(identity.as_bytes())
}

/// Compute a domain-separated SHA-256 tokenizer lock digest from raw bytes
/// (e.g. serialized `tokenizer.json` bytes).
pub fn tokenizer_hash_from_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(TOKENIZER_IDENTITY_DOMAIN);
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Compute a deterministic SHA-256 tokenizer lock digest from the tokenizer
/// artifact files in `model_dir` (`tokenizer.json`, `tokenizer-compat/tokenizer.json`,
/// `vocab.json`, `merges.txt`, `tokenizer_config.json`, `special_tokens_map.json`).
///
/// Fails closed with `ErrorKind::NotFound` if no tokenizer files are present.
pub fn tokenizer_hash_from_model_dir(model_dir: &Path) -> std::io::Result<[u8; 32]> {
    const CANDIDATES: &[&str] = &[
        "tokenizer.json",
        "tokenizer-compat/tokenizer.json",
        "vocab.json",
        "merges.txt",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ];
    let mut hasher = Sha256::new();
    hasher.update(TOKENIZER_FILES_DOMAIN);
    let mut hashed_any = false;
    let mut buf = [0u8; 64 * 1024];

    for rel in CANDIDATES {
        let p = model_dir.join(rel);
        if !p.is_file() {
            continue;
        }
        let mut f = File::open(&p)?;
        hasher.update(rel.as_bytes());
        hasher.update([0u8]);
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        hasher.update([0xFFu8]);
        hashed_any = true;
    }

    if !hashed_any {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "no tokenizer artifacts found in `{}` to derive recall tokenizer lock",
                model_dir.display()
            ),
        ));
    }

    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(out)
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn encode_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

// ---------------------------------------------------------------------------
// Errors & Configuration
// ---------------------------------------------------------------------------

/// Errors returned by [`RecallStore`] persistence and validation routines.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RecallError {
    #[error("I/O error accessing recall store `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error(
        "recall store `{path}` has insecure permissions {mode:04o}; owner-only 0600 is required"
    )]
    InsecurePermissions { path: PathBuf, mode: u32 },

    #[error("recall store `{path}` is not a regular file (symlinks and directories are refused)")]
    NotRegularFile { path: PathBuf },

    #[error("recall store `{path}` exceeds max disk budget ({actual_bytes} > {max_bytes} bytes)")]
    FileTooLarge {
        path: PathBuf,
        actual_bytes: u64,
        max_bytes: u64,
    },

    #[error("corrupt or truncated recall store `{path}`: {reason}")]
    Corrupt { path: PathBuf, reason: String },

    #[error(
        "CRC-32 checksum mismatch in recall store `{path}` (expected {expected:#010x}, computed {actual:#010x})"
    )]
    ChecksumMismatch {
        path: PathBuf,
        expected: u32,
        actual: u32,
    },

    #[error(
        "tokenizer hash mismatch in recall store `{path}`: expected {expected_hex}, file locked to {actual_hex}"
    )]
    TokenizerMismatch {
        path: PathBuf,
        expected_hex: String,
        actual_hex: String,
    },

    #[error("unsupported recall store format version {0}")]
    UnsupportedVersion(u32),
}

/// Hard caps and drafting parameters for [`RecallStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecallConfig {
    /// Maximum serialized on-disk file size in bytes.
    pub max_disk_bytes: usize,
    /// Maximum distinct n-gram entries kept in the store.
    pub max_entries: usize,
    /// Minimum n-gram prefix key width in tokens.
    pub min_ngram: usize,
    /// Maximum n-gram prefix key width in tokens.
    pub max_ngram: usize,
    /// Maximum continuation draft tokens stored per entry.
    pub max_continuation_tokens: usize,
    /// Minimum corroboration count required before proposing a continuation.
    pub min_corroborations: u32,
}

impl Default for RecallConfig {
    fn default() -> Self {
        Self {
            max_disk_bytes: DEFAULT_MAX_DISK_BYTES,
            max_entries: DEFAULT_MAX_ENTRIES,
            min_ngram: DEFAULT_MIN_NGRAM,
            max_ngram: DEFAULT_MAX_NGRAM,
            max_continuation_tokens: DEFAULT_MAX_CONTINUATION_TOKENS,
            min_corroborations: DEFAULT_MIN_CORROBORATIONS,
        }
    }
}

impl RecallConfig {
    /// Return a sanitized copy with strictly valid non-zero bounds.
    pub fn normalized(&self) -> Self {
        let min_ngram = self.min_ngram.clamp(1, u16::MAX as usize);
        let max_ngram = self.max_ngram.clamp(min_ngram, u16::MAX as usize);
        let max_continuation_tokens = self.max_continuation_tokens.clamp(1, u16::MAX as usize);
        let max_disk_bytes = self.max_disk_bytes.max(RECALL_HEADER_BYTES);
        Self {
            max_disk_bytes,
            max_entries: self.max_entries,
            min_ngram,
            max_ngram,
            max_continuation_tokens,
            min_corroborations: self.min_corroborations.max(1),
        }
    }
}

/// Single persisted n-gram -> continuation record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecallEntry {
    /// Exact trailing context n-gram token IDs.
    pub key: Vec<u32>,
    /// Verbatim continuation token IDs following `key`.
    pub continuation: Vec<u32>,
    /// Corroboration count across observed committed token streams.
    pub count: u32,
    /// Monotonic access/update tick for deterministic LRU eviction.
    pub last_tick: u64,
}

impl RecallEntry {
    fn serialized_len(&self) -> usize {
        entry_serialized_bytes(self.key.len(), self.continuation.len())
    }
}

fn entry_serialized_bytes(key_len: usize, cont_len: usize) -> usize {
    ENTRY_HEADER_BYTES
        .saturating_add(key_len.saturating_mul(4))
        .saturating_add(cont_len.saturating_mul(4))
}

// ---------------------------------------------------------------------------
// RecallStore
// ---------------------------------------------------------------------------

/// Bounded, tokenizer-locked, CRC-32-protected persistent n-gram recall store.
#[derive(Debug, Clone)]
pub struct RecallStore {
    tokenizer_hash: [u8; 32],
    config: RecallConfig,
    entries: HashMap<Vec<u32>, RecallEntry>,
    payload_bytes: usize,
    tick: u64,
}

impl RecallStore {
    /// Create a new empty recall store locked to `tokenizer_hash`.
    pub fn new(tokenizer_hash: [u8; 32], config: RecallConfig) -> Self {
        Self {
            tokenizer_hash,
            config: config.normalized(),
            entries: HashMap::new(),
            payload_bytes: 0,
            tick: 1,
        }
    }

    /// SHA-256 tokenizer identity lock embedded in this store.
    pub fn tokenizer_hash(&self) -> &[u8; 32] {
        &self.tokenizer_hash
    }

    /// Active normalized configuration caps.
    pub fn config(&self) -> &RecallConfig {
        &self.config
    }

    /// Number of distinct n-gram entries currently held.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the store contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Exact serialized on-disk byte size of the current store.
    pub fn serialized_bytes(&self) -> usize {
        RECALL_HEADER_BYTES.saturating_add(self.payload_bytes)
    }

    /// Fetch an entry by exact n-gram key without modifying LRU order.
    pub fn get(&self, key: &[u32]) -> Option<&RecallEntry> {
        self.entries.get(key)
    }

    fn next_tick(&mut self) -> u64 {
        let t = self.tick;
        self.tick = self.tick.saturating_add(1);
        t
    }

    /// Record or corroborate a single `(key, continuation)` n-gram entry.
    ///
    /// Returns `false` if `key` violates `[min_ngram, max_ngram]`, `continuation`
    /// is empty, `max_entries == 0`, or the single entry cannot fit in
    /// `max_disk_bytes`.
    pub fn record_ngram(&mut self, key: &[u32], continuation: &[u32]) -> bool {
        if self.config.max_entries == 0
            || !(self.config.min_ngram..=self.config.max_ngram).contains(&key.len())
            || continuation.is_empty()
        {
            return false;
        }
        let cont_len = continuation.len().min(self.config.max_continuation_tokens);
        let cont = &continuation[..cont_len];
        let needed = entry_serialized_bytes(key.len(), cont.len());
        if RECALL_HEADER_BYTES.saturating_add(needed) > self.config.max_disk_bytes {
            return false;
        }

        let tick = self.next_tick();
        if let Some(existing) = self.entries.get_mut(key) {
            let old_len = existing.serialized_len();
            if existing.continuation == cont {
                existing.count = existing.count.saturating_add(1);
                existing.last_tick = tick;
            } else if cont.starts_with(&existing.continuation) {
                existing.continuation = cont.to_vec();
                existing.count = existing.count.saturating_add(1);
                existing.last_tick = tick;
            } else if existing.continuation.starts_with(cont) {
                existing.count = existing.count.saturating_add(1);
                existing.last_tick = tick;
            } else {
                existing.continuation = cont.to_vec();
                existing.count = 1;
                existing.last_tick = tick;
            }
            let new_len = existing.serialized_len();
            self.payload_bytes = self
                .payload_bytes
                .saturating_sub(old_len)
                .saturating_add(new_len);
        } else {
            let entry = RecallEntry {
                key: key.to_vec(),
                continuation: cont.to_vec(),
                count: 1,
                last_tick: tick,
            };
            self.payload_bytes = self.payload_bytes.saturating_add(entry.serialized_len());
            self.entries.insert(key.to_vec(), entry);
        }

        self.evict_to_budget();
        true
    }

    /// Observe a committed token sequence, indexing all n-gram widths in
    /// `min_ngram..=max_ngram` and their verbatim following tokens.
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        if tokens.len() <= self.config.min_ngram || self.config.max_entries == 0 {
            return;
        }
        let max_w = self.config.max_ngram.min(tokens.len() - 1);
        for width in self.config.min_ngram..=max_w {
            for start in 0..(tokens.len() - width) {
                let key = &tokens[start..start + width];
                let rest = &tokens[start + width..];
                if !rest.is_empty() {
                    let _ = self.record_ngram(key, rest);
                }
            }
        }
    }

    /// Propose up to `budget` continuation tokens for trailing `context` using
    /// longest-key-first matching over entries meeting `min_corroborations`.
    /// Updates the matched entry's LRU tick on hit.
    pub fn draft(&mut self, context: &[u32], budget: usize) -> Vec<u32> {
        if budget == 0 || context.len() < self.config.min_ngram {
            return Vec::new();
        }
        let max_w = self.config.max_ngram.min(context.len());
        let min_corr = self.config.min_corroborations;
        for width in (self.config.min_ngram..=max_w).rev() {
            let suffix = &context[context.len() - width..];
            let matched = self
                .entries
                .get(suffix)
                .is_some_and(|e| e.count >= min_corr && !e.continuation.is_empty());
            if matched {
                let tick = self.next_tick();
                if let Some(entry) = self.entries.get_mut(suffix) {
                    entry.last_tick = tick;
                    let take = entry.continuation.len().min(budget);
                    return entry.continuation[..take].to_vec();
                }
            }
        }
        Vec::new()
    }

    /// Immutable variant of [`Self::draft`] that does not touch LRU timestamps.
    pub fn draft_readonly(&self, context: &[u32], budget: usize) -> Vec<u32> {
        if budget == 0 || context.len() < self.config.min_ngram {
            return Vec::new();
        }
        let max_w = self.config.max_ngram.min(context.len());
        for width in (self.config.min_ngram..=max_w).rev() {
            let suffix = &context[context.len() - width..];
            if let Some(entry) = self.entries.get(suffix)
                && entry.count >= self.config.min_corroborations
                && !entry.continuation.is_empty()
            {
                let take = entry.continuation.len().min(budget);
                return entry.continuation[..take].to_vec();
            }
        }
        Vec::new()
    }

    /// Evict entries until both `max_entries` and `max_disk_bytes` are satisfied.
    ///
    /// Evicts uncorroborated entries (`count < min_corroborations`) oldest-first
    /// before touching corroborated LRU entries, breaking ties deterministically.
    fn evict_to_budget(&mut self) {
        let min_corr = self.config.min_corroborations;
        while self.entries.len() > self.config.max_entries
            || self.serialized_bytes() > self.config.max_disk_bytes
        {
            let victim_key = self
                .entries
                .iter()
                .min_by(|(ka, ea), (kb, eb)| {
                    let a_corr = ea.count >= min_corr;
                    let b_corr = eb.count >= min_corr;
                    a_corr
                        .cmp(&b_corr)
                        .then_with(|| ea.last_tick.cmp(&eb.last_tick))
                        .then_with(|| ea.count.cmp(&eb.count))
                        .then_with(|| ka.cmp(kb))
                })
                .map(|(k, _)| k.clone());

            match victim_key {
                Some(key) => {
                    if let Some(removed) = self.entries.remove(&key) {
                        self.payload_bytes =
                            self.payload_bytes.saturating_sub(removed.serialized_len());
                    }
                }
                None => break,
            }
        }
    }

    /// Serialize the store into its self-verifying `PMRC` binary representation.
    pub fn to_bytes(&self) -> Result<Vec<u8>, RecallError> {
        let mut sorted: Vec<&RecallEntry> = self.entries.values().collect();
        sorted.sort_by(|a, b| a.key.cmp(&b.key));

        let mut payload = Vec::with_capacity(self.payload_bytes);
        for entry in &sorted {
            let key_len = u16::try_from(entry.key.len()).map_err(|_| RecallError::Corrupt {
                path: PathBuf::new(),
                reason: "n-gram key length exceeds u16::MAX".into(),
            })?;
            let cont_len =
                u16::try_from(entry.continuation.len()).map_err(|_| RecallError::Corrupt {
                    path: PathBuf::new(),
                    reason: "continuation length exceeds u16::MAX".into(),
                })?;
            payload.extend_from_slice(&key_len.to_le_bytes());
            payload.extend_from_slice(&cont_len.to_le_bytes());
            payload.extend_from_slice(&entry.count.to_le_bytes());
            payload.extend_from_slice(&entry.last_tick.to_le_bytes());
            for &tok in &entry.key {
                payload.extend_from_slice(&tok.to_le_bytes());
            }
            for &tok in &entry.continuation {
                payload.extend_from_slice(&tok.to_le_bytes());
            }
        }

        let total_bytes = RECALL_HEADER_BYTES.saturating_add(payload.len());
        if total_bytes > self.config.max_disk_bytes {
            return Err(RecallError::FileTooLarge {
                path: PathBuf::new(),
                actual_bytes: total_bytes as u64,
                max_bytes: self.config.max_disk_bytes as u64,
            });
        }

        let entry_count = u32::try_from(sorted.len()).map_err(|_| RecallError::Corrupt {
            path: PathBuf::new(),
            reason: "entry count exceeds u32::MAX".into(),
        })?;
        let max_ngram = u32::try_from(self.config.max_ngram).unwrap_or(u32::MAX);
        let payload_len = u32::try_from(payload.len()).map_err(|_| RecallError::Corrupt {
            path: PathBuf::new(),
            reason: "payload length exceeds u32::MAX".into(),
        })?;

        let mut header_prefix = Vec::with_capacity(RECALL_HEADER_BYTES - 4);
        header_prefix.extend_from_slice(&RECALL_MAGIC);
        header_prefix.extend_from_slice(&RECALL_FORMAT_VERSION.to_le_bytes());
        header_prefix.extend_from_slice(&self.tokenizer_hash);
        header_prefix.extend_from_slice(&entry_count.to_le_bytes());
        header_prefix.extend_from_slice(&max_ngram.to_le_bytes());
        header_prefix.extend_from_slice(&payload_len.to_le_bytes());

        let checksum = crc32_ieee_chunks(&[&header_prefix, &payload]);

        let mut out = Vec::with_capacity(total_bytes);
        out.extend_from_slice(&header_prefix);
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Atomically persist the store to `path` with mode `0o600`, `sync_all`,
    /// sibling temp file, atomic rename, and parent-directory fsync.
    pub fn save(&self, path: &Path) -> Result<(), RecallError> {
        let bytes = self.to_bytes().map_err(|e| match e {
            RecallError::FileTooLarge {
                actual_bytes,
                max_bytes,
                ..
            } => RecallError::FileTooLarge {
                path: path.to_path_buf(),
                actual_bytes,
                max_bytes,
            },
            RecallError::Corrupt { reason, .. } => RecallError::Corrupt {
                path: path.to_path_buf(),
                reason,
            },
            other => other,
        })?;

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
        Self::from_bytes(path, &bytes, expected_tokenizer_hash, config)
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

    fn from_bytes(
        path: &Path,
        bytes: &[u8],
        expected_tokenizer_hash: [u8; 32],
        config: RecallConfig,
    ) -> Result<Self, RecallError> {
        if bytes.len() > config.max_disk_bytes {
            return Err(RecallError::FileTooLarge {
                path: path.to_path_buf(),
                actual_bytes: bytes.len() as u64,
                max_bytes: config.max_disk_bytes as u64,
            });
        }
        if bytes.len() < RECALL_HEADER_BYTES {
            return Err(RecallError::Corrupt {
                path: path.to_path_buf(),
                reason: format!(
                    "truncated header: got {} bytes, need at least {RECALL_HEADER_BYTES}",
                    bytes.len()
                ),
            });
        }

        if bytes[0..4] != RECALL_MAGIC {
            return Err(RecallError::Corrupt {
                path: path.to_path_buf(),
                reason: "invalid magic bytes (expected PMRC)".into(),
            });
        }
        let version = read_u32_le(bytes, 4)?;
        if version != RECALL_FORMAT_VERSION {
            return Err(RecallError::UnsupportedVersion(version));
        }

        let mut file_hash = [0u8; 32];
        file_hash.copy_from_slice(&bytes[8..40]);
        let entry_count = read_u32_le(bytes, 40)? as usize;
        let _file_max_ngram = read_u32_le(bytes, 44)?;
        let payload_len = read_u32_le(bytes, 48)? as usize;
        let stored_crc = read_u32_le(bytes, 52)?;

        let expected_total = RECALL_HEADER_BYTES
            .checked_add(payload_len)
            .ok_or_else(|| RecallError::Corrupt {
                path: path.to_path_buf(),
                reason: "payload_len overflow".into(),
            })?;
        if bytes.len() != expected_total {
            return Err(RecallError::Corrupt {
                path: path.to_path_buf(),
                reason: format!(
                    "length mismatch: file has {} bytes, header declares {expected_total}",
                    bytes.len()
                ),
            });
        }

        let payload = &bytes[RECALL_HEADER_BYTES..];
        let computed_crc = crc32_ieee_chunks(&[&bytes[0..52], payload]);
        if computed_crc != stored_crc {
            return Err(RecallError::ChecksumMismatch {
                path: path.to_path_buf(),
                expected: stored_crc,
                actual: computed_crc,
            });
        }

        if !ct_eq_32(&file_hash, &expected_tokenizer_hash) {
            return Err(RecallError::TokenizerMismatch {
                path: path.to_path_buf(),
                expected_hex: encode_hex_32(&expected_tokenizer_hash),
                actual_hex: encode_hex_32(&file_hash),
            });
        }

        let mut store = Self::new(expected_tokenizer_hash, config);
        let mut cursor = 0usize;
        let mut max_tick = 1u64;

        for idx in 0..entry_count {
            if payload.len().saturating_sub(cursor) < ENTRY_HEADER_BYTES {
                return Err(RecallError::Corrupt {
                    path: path.to_path_buf(),
                    reason: format!("truncated entry header at record {idx}"),
                });
            }
            let key_len = usize::from(read_u16_le(payload, cursor)?);
            let cont_len = usize::from(read_u16_le(payload, cursor + 2)?);
            let count = read_u32_le(payload, cursor + 4)?;
            let last_tick = read_u64_le(payload, cursor + 8)?;
            cursor += ENTRY_HEADER_BYTES;

            if key_len == 0 || cont_len == 0 {
                return Err(RecallError::Corrupt {
                    path: path.to_path_buf(),
                    reason: format!("empty key or continuation at record {idx}"),
                });
            }
            let tokens_bytes = key_len
                .checked_add(cont_len)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| RecallError::Corrupt {
                    path: path.to_path_buf(),
                    reason: format!("token length overflow at record {idx}"),
                })?;
            if payload.len().saturating_sub(cursor) < tokens_bytes {
                return Err(RecallError::Corrupt {
                    path: path.to_path_buf(),
                    reason: format!("truncated token payload at record {idx}"),
                });
            }

            let mut key = Vec::with_capacity(key_len);
            for _ in 0..key_len {
                key.push(read_u32_le(payload, cursor)?);
                cursor += 4;
            }
            let mut continuation = Vec::with_capacity(cont_len);
            for _ in 0..cont_len {
                continuation.push(read_u32_le(payload, cursor)?);
                cursor += 4;
            }

            max_tick = max_tick.max(last_tick);

            // Enforce active runtime n-gram / continuation caps cleanly.
            if !(store.config.min_ngram..=store.config.max_ngram).contains(&key.len()) {
                continue;
            }
            if continuation.len() > store.config.max_continuation_tokens {
                continuation.truncate(store.config.max_continuation_tokens);
            }
            let entry = RecallEntry {
                key: key.clone(),
                continuation,
                count: count.max(1),
                last_tick,
            };
            let entry_bytes = entry.serialized_len();
            if let Some(prev) = store.entries.insert(key, entry) {
                store.payload_bytes = store.payload_bytes.saturating_sub(prev.serialized_len());
            }
            store.payload_bytes = store.payload_bytes.saturating_add(entry_bytes);
        }

        if cursor != payload.len() {
            return Err(RecallError::Corrupt {
                path: path.to_path_buf(),
                reason: format!(
                    "trailing unconsumed payload bytes ({} unread)",
                    payload.len().saturating_sub(cursor)
                ),
            });
        }

        store.tick = max_tick.saturating_add(1);
        store.evict_to_budget();
        Ok(store)
    }
}

fn read_u16_le(buf: &[u8], offset: usize) -> Result<u16, RecallError> {
    let slice = buf
        .get(offset..offset + 2)
        .ok_or_else(|| RecallError::Corrupt {
            path: PathBuf::new(),
            reason: "unexpected EOF reading u16".into(),
        })?;
    let mut arr = [0u8; 2];
    arr.copy_from_slice(slice);
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, RecallError> {
    let slice = buf
        .get(offset..offset + 4)
        .ok_or_else(|| RecallError::Corrupt {
            path: PathBuf::new(),
            reason: "unexpected EOF reading u32".into(),
        })?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(buf: &[u8], offset: usize) -> Result<u64, RecallError> {
    let slice = buf
        .get(offset..offset + 8)
        .ok_or_else(|| RecallError::Corrupt {
            path: PathBuf::new(),
            reason: "unexpected EOF reading u64".into(),
        })?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    Ok(u64::from_le_bytes(arr))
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

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn crc32_ieee_matches_standard_check_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee_chunks(&[b"1234", b"56789"]), 0xCBF4_3926);
    }

    #[test]
    fn roundtrip_persistence_and_0o600_mode_verification() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("recall.pmrc");
        let tok_hash = tokenizer_hash_from_identity("Qwen/Qwen3-8B:vocab-151936");

        let mut store = RecallStore::new(tok_hash, RecallConfig::default());
        // Record twice to satisfy default min_corroborations = 2.
        assert!(store.record_ngram(&[10, 20, 30], &[40, 50, 60]));
        assert!(store.draft(&[10, 20, 30], 4).is_empty());
        assert!(store.record_ngram(&[10, 20, 30], &[40, 50, 60]));
        assert_eq!(store.draft(&[99, 10, 20, 30], 4), vec![40, 50, 60]);

        // Longer n-gram supersedes shorter suffix when corroborated.
        assert!(store.record_ngram(&[99, 10, 20, 30], &[77, 88]));
        assert!(store.record_ngram(&[99, 10, 20, 30], &[77, 88]));
        assert_eq!(store.draft(&[99, 10, 20, 30], 4), vec![77, 88]);

        store.save(&file).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            let mode = fs::metadata(&file).unwrap().mode() & 0o777;
            assert_eq!(mode, 0o600, "saved recall file must be exact 0o600");
        }

        let mut reloaded = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap();
        assert_eq!(reloaded.len(), store.len());
        assert_eq!(reloaded.draft(&[99, 10, 20, 30], 4), vec![77, 88]);
        assert_eq!(reloaded.draft(&[1, 10, 20, 30], 2), vec![40, 50]);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_permissive_file_mode_on_load() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = TempDir::new().unwrap();
        let file = dir.path().join("recall.pmrc");
        let tok_hash = tokenizer_hash_from_identity("model-a");

        let mut store = RecallStore::new(tok_hash, RecallConfig::default());
        store.record_ngram(&[1, 2, 3], &[4, 5]);
        store.save(&file).unwrap();

        for bad_mode in [0o644, 0o640, 0o604, 0o666, 0o700] {
            fs::set_permissions(&file, fs::Permissions::from_mode(bad_mode)).unwrap();
            let err = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap_err();
            assert!(
                matches!(err, RecallError::InsecurePermissions { mode, .. } if mode == bad_mode),
                "expected InsecurePermissions for {bad_mode:04o}, got {err:?}"
            );
        }

        // Restoring 0o600 succeeds again.
        fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(RecallStore::load(&file, tok_hash, RecallConfig::default()).is_ok());
    }

    #[test]
    fn rejects_cross_tokenizer_mismatch_fail_closed() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("recall.pmrc");
        let qwen_hash = tokenizer_hash_from_identity("qwen3-bpe");
        let llama_hash = tokenizer_hash_from_identity("llama3-tiktoken");

        let mut store = RecallStore::new(qwen_hash, RecallConfig::default());
        store.record_ngram(&[5, 6, 7], &[8, 9]);
        store.save(&file).unwrap();

        let err = RecallStore::load(&file, llama_hash, RecallConfig::default()).unwrap_err();
        assert!(
            matches!(err, RecallError::TokenizerMismatch { .. }),
            "expected TokenizerMismatch, got {err:?}"
        );
    }

    #[test]
    fn detects_crc32_bitflips_truncation_and_trailing_garbage() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("recall.pmrc");
        let tok_hash = tokenizer_hash_from_identity("tok-integrity");

        let mut store = RecallStore::new(tok_hash, RecallConfig::default());
        store.record_ngram(&[100, 200, 300], &[400, 500, 600]);
        store.save(&file).unwrap();
        let valid_bytes = fs::read(&file).unwrap();

        // 1. Single-bit flip in payload -> ChecksumMismatch.
        let mut flipped_payload = valid_bytes.clone();
        let last = flipped_payload.len() - 1;
        flipped_payload[last] ^= 0x01;
        fs::write(&file, &flipped_payload).unwrap();
        let err = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap_err();
        assert!(matches!(err, RecallError::ChecksumMismatch { .. }));

        // 2. Single-bit flip in tokenizer hash inside header -> ChecksumMismatch.
        let mut flipped_header = valid_bytes.clone();
        flipped_header[12] ^= 0x80;
        fs::write(&file, &flipped_header).unwrap();
        let err = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap_err();
        assert!(matches!(err, RecallError::ChecksumMismatch { .. }));

        // 3. Truncated file -> Corrupt.
        fs::write(&file, &valid_bytes[..valid_bytes.len() - 5]).unwrap();
        let err = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap_err();
        assert!(matches!(err, RecallError::Corrupt { .. }));

        // 4. Trailing extra byte -> Corrupt.
        let mut trailing = valid_bytes;
        trailing.push(0xAA);
        fs::write(&file, &trailing).unwrap();
        let err = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap_err();
        assert!(matches!(err, RecallError::Corrupt { .. }));
    }

    #[test]
    fn enforces_max_entries_max_ngram_and_disk_byte_eviction() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("bounded.pmrc");
        let tok_hash = tokenizer_hash_from_identity("tok-bounded");

        // Each 3-token key + 2-token continuation = 16 + 4*(3+2) = 36 bytes.
        // Header = 56 bytes. Budget = 56 + 3 * 36 = 164 bytes -> fits at most 3 entries!
        let cfg = RecallConfig {
            max_disk_bytes: 164,
            max_entries: 10,
            min_ngram: 3,
            max_ngram: 4,
            max_continuation_tokens: 2,
            min_corroborations: 2,
        };
        let mut store = RecallStore::new(tok_hash, cfg.clone());

        // Rejects keys shorter than min_ngram or longer than max_ngram.
        assert!(!store.record_ngram(&[1, 2], &[3]));
        assert!(!store.record_ngram(&[1, 2, 3, 4, 5], &[6]));

        // Insert corroborated entry A (count = 2) and uncorroborated B, C, D.
        assert!(store.record_ngram(&[1, 1, 1], &[10, 11, 12])); // cont truncated to 2 tokens
        assert!(store.record_ngram(&[1, 1, 1], &[10, 11]));
        assert!(store.record_ngram(&[2, 2, 2], &[20, 21]));
        assert!(store.record_ngram(&[3, 3, 3], &[30, 31]));
        assert!(store.record_ngram(&[4, 4, 4], &[40, 41]));

        // Disk budget of 164 bytes caps live entries at 3 and preserves corroborated [1,1,1]
        // while evicting oldest uncorroborated [2,2,2].
        assert!(store.len() <= 3);
        assert!(store.serialized_bytes() <= cfg.max_disk_bytes);
        assert!(
            store.get(&[1, 1, 1]).is_some(),
            "corroborated entry must outlive older uncorroborated entry"
        );
        assert!(
            store.get(&[2, 2, 2]).is_none(),
            "oldest uncorroborated entry should be evicted first"
        );

        store.save(&file).unwrap();
        let disk_len = fs::metadata(&file).unwrap().len() as usize;
        assert!(disk_len <= cfg.max_disk_bytes);

        let reloaded = RecallStore::load(&file, tok_hash, cfg).unwrap();
        assert_eq!(reloaded.len(), store.len());
    }
}
