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
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;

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
        "tokenizer-compat/tokenizer_config.json",
        "tokenizer-compat/special_tokens_map.json",
        "tokenizer-compat/vocab.json",
        "tokenizer-compat/merges.txt",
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

mod store;

#[cfg(test)]
mod tests;
