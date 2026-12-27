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

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;

use sha2::{Digest, Sha256};

mod index;

pub use index::{
    DEFAULT_MAX_CONTINUATION_TOKENS, DEFAULT_MAX_DISK_BYTES, DEFAULT_MAX_ENTRIES,
    DEFAULT_MAX_NGRAM, DEFAULT_MIN_CORROBORATIONS, DEFAULT_MIN_NGRAM, IndexError,
    RECALL_FORMAT_VERSION, RECALL_HEADER_BYTES, RECALL_MAGIC, RecallConfig, RecallEntry,
    RecallIndex, crc32_ieee, crc32_ieee_chunks,
};

const TOKENIZER_IDENTITY_DOMAIN: &[u8] = b"pmetal-recall-tokenizer-identity-v1\0";
const TOKENIZER_FILES_DOMAIN: &[u8] = b"pmetal-recall-tokenizer-files-v1\0";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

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

// ---------------------------------------------------------------------------
// RecallStore
// ---------------------------------------------------------------------------

/// Bounded, tokenizer-locked, CRC-32-protected persistent n-gram recall store.
///
/// Thin filesystem wrapper around the pure in-memory [`RecallIndex`].
#[derive(Debug, Clone)]
pub struct RecallStore {
    index: RecallIndex,
}

mod store;

#[cfg(test)]
mod tests;
