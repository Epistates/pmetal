//! Pure-`std` in-memory n-gram recall index and its `PMRC` wire format.
//!
//! This module holds everything the persistent recall store needs that does
//! not touch the filesystem or hash tokenizer artifacts: configuration caps,
//! the IEEE CRC-32, the bounded n-gram -> continuation table with
//! deterministic eviction, and the self-verifying binary encoding.
//!
//! It depends on `std` only (no external crates) so it can be compiled
//! standalone by `challenges/serve-recall-store`.

use std::fmt;

/// Magic prefix identifying PMetal Recall Store files (`PMRC`).
pub const RECALL_MAGIC: [u8; 4] = *b"PMRC";

/// Current binary format version.
pub const RECALL_FORMAT_VERSION: u32 = 1;

/// Fixed binary header size in bytes (`4 + 4 + 32 + 4 + 4 + 4 + 4`).
pub const RECALL_HEADER_BYTES: usize = 56;

/// Fixed per-entry serialized metadata overhead in bytes (`u16 + u16 + u32 + u64`).
const ENTRY_HEADER_BYTES: usize = 16;

/// Empty open-addressing bucket sentinel.
const EMPTY_BUCKET: u32 = u32::MAX;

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

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn hash_tokens(tokens: &[u32]) -> usize {
    let mut h =
        0xcbf2_9ce4_8422_2325u64 ^ (tokens.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &t in tokens {
        h = (h ^ u64::from(t)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h ^ (h >> 32)) as usize
}

// ---------------------------------------------------------------------------
// Errors & Configuration
// ---------------------------------------------------------------------------

/// Path-free wire/validation errors returned by [`RecallIndex`].
///
/// The persistent store maps each variant onto its path-carrying error type.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum IndexError {
    /// Serialized bytes exceed the configured disk budget.
    FileTooLarge { actual_bytes: u64, max_bytes: u64 },
    /// Truncated, malformed, or unrepresentable data.
    Corrupt { reason: String },
    /// CRC-32 over the header prefix and payload does not match.
    ChecksumMismatch { expected: u32, actual: u32 },
    /// The embedded tokenizer lock differs from the expected one.
    TokenizerMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    /// Unknown binary format version.
    UnsupportedVersion(u32),
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileTooLarge {
                actual_bytes,
                max_bytes,
            } => write!(
                f,
                "recall index exceeds max disk budget ({actual_bytes} > {max_bytes} bytes)"
            ),
            Self::Corrupt { reason } => write!(f, "corrupt or truncated recall index: {reason}"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "CRC-32 checksum mismatch (expected {expected:#010x}, computed {actual:#010x})"
            ),
            Self::TokenizerMismatch { .. } => f.write_str("recall index tokenizer hash mismatch"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported recall store format version {v}"),
        }
    }
}

impl std::error::Error for IndexError {}

fn corrupt(reason: impl Into<String>) -> IndexError {
    IndexError::Corrupt {
        reason: reason.into(),
    }
}

/// Hard caps and drafting parameters for the recall store.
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
// RecallIndex
// ---------------------------------------------------------------------------

/// Bounded, tokenizer-locked, in-memory n-gram recall table with a
/// CRC-32-protected `PMRC` wire encoding.
///
/// Stores entries contiguously in a `Vec<RecallEntry>` indexed by a compact
/// open-addressing bucket table (with backward-shift deletion) so keys are
/// never duplicated in memory and evicted entry buffers are reused in place.
#[derive(Debug, Clone)]
pub struct RecallIndex {
    tokenizer_hash: [u8; 32],
    config: RecallConfig,
    entries: Vec<RecallEntry>,
    buckets: Vec<u32>,
    payload_bytes: usize,
    tick: u64,
}

impl RecallIndex {
    /// Create a new empty index locked to `tokenizer_hash`.
    pub fn new(tokenizer_hash: [u8; 32], config: RecallConfig) -> Self {
        Self {
            tokenizer_hash,
            config: config.normalized(),
            entries: Vec::new(),
            buckets: Vec::new(),
            payload_bytes: 0,
            tick: 1,
        }
    }

    /// SHA-256 tokenizer identity lock embedded in this index.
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

    /// Whether the index contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Exact serialized byte size of the current index.
    pub fn serialized_bytes(&self) -> usize {
        RECALL_HEADER_BYTES.saturating_add(self.payload_bytes)
    }

    /// Fetch an entry by exact n-gram key without modifying LRU order.
    pub fn get(&self, key: &[u32]) -> Option<&RecallEntry> {
        self.find_entry(key).map(|idx| &self.entries[idx])
    }

    fn next_tick(&mut self) -> u64 {
        let t = self.tick;
        self.tick = self.tick.saturating_add(1);
        t
    }

    fn find_entry(&self, key: &[u32]) -> Option<usize> {
        let len = self.buckets.len();
        if len == 0 {
            return None;
        }
        let mask = len - 1;
        let mut slot = hash_tokens(key) & mask;
        loop {
            let idx = self.buckets[slot];
            if idx == EMPTY_BUCKET {
                return None;
            }
            if self.entries[idx as usize].key == key {
                return Some(idx as usize);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn ensure_bucket_capacity(&mut self, wanted_entries: usize) {
        let cur = self.buckets.len();
        if cur > 0 && wanted_entries.saturating_mul(10) <= cur.saturating_mul(7) {
            return;
        }
        let min_buckets = wanted_entries.saturating_mul(10).div_ceil(7).max(8);
        let new_len = min_buckets.next_power_of_two();
        self.buckets.clear();
        self.buckets.resize(new_len, EMPTY_BUCKET);
        let mask = new_len - 1;
        for (i, entry) in self.entries.iter().enumerate() {
            let mut slot = hash_tokens(&entry.key) & mask;
            while self.buckets[slot] != EMPTY_BUCKET {
                slot = (slot + 1) & mask;
            }
            self.buckets[slot] = i as u32;
        }
    }

    fn insert_bucket(&mut self, entry_idx: usize) {
        let mask = self.buckets.len() - 1;
        let mut slot = hash_tokens(&self.entries[entry_idx].key) & mask;
        while self.buckets[slot] != EMPTY_BUCKET {
            slot = (slot + 1) & mask;
        }
        self.buckets[slot] = entry_idx as u32;
    }

    /// Remove `entry_idx` from the bucket table via backward-shift deletion
    /// without touching `self.entries`.
    fn unlink_bucket(&mut self, entry_idx: usize) {
        let len = self.buckets.len();
        let mask = len - 1;
        let mut slot = hash_tokens(&self.entries[entry_idx].key) & mask;
        while self.buckets[slot] != entry_idx as u32 {
            slot = (slot + 1) & mask;
        }
        let mut hole = slot;
        let mut cur = (hole + 1) & mask;
        loop {
            let idx = self.buckets[cur];
            if idx == EMPTY_BUCKET {
                self.buckets[hole] = EMPTY_BUCKET;
                return;
            }
            let ideal = hash_tokens(&self.entries[idx as usize].key) & mask;
            let dist_cur = cur.wrapping_sub(ideal) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            if dist_hole < dist_cur {
                self.buckets[hole] = idx;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }

    fn update_bucket_value(&mut self, key: &[u32], old_idx: u32, new_idx: u32) {
        let mask = self.buckets.len() - 1;
        let mut slot = hash_tokens(key) & mask;
        while self.buckets[slot] != old_idx {
            slot = (slot + 1) & mask;
        }
        self.buckets[slot] = new_idx;
    }

    fn find_victim(&self) -> Option<usize> {
        let min_corr = self.config.min_corroborations;
        self.entries
            .iter()
            .enumerate()
            .min_by(|(_, ea), (_, eb)| {
                let a_corr = ea.count >= min_corr;
                let b_corr = eb.count >= min_corr;
                a_corr
                    .cmp(&b_corr)
                    .then_with(|| ea.last_tick.cmp(&eb.last_tick))
                    .then_with(|| ea.count.cmp(&eb.count))
                    .then_with(|| ea.key.cmp(&eb.key))
            })
            .map(|(i, _)| i)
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
        if let Some(idx) = self.find_entry(key) {
            let existing = &mut self.entries[idx];
            let old_len = existing.serialized_len();
            if existing.continuation == cont || existing.continuation.starts_with(cont) {
                existing.count = existing.count.saturating_add(1);
                existing.last_tick = tick;
            } else if cont.starts_with(&existing.continuation) {
                existing
                    .continuation
                    .extend_from_slice(&cont[existing.continuation.len()..]);
                existing.count = existing.count.saturating_add(1);
                existing.last_tick = tick;
            } else {
                existing.continuation.clear();
                existing.continuation.extend_from_slice(cont);
                existing.count = 1;
                existing.last_tick = tick;
            }
            let new_len = existing.serialized_len();
            self.payload_bytes = self
                .payload_bytes
                .saturating_sub(old_len)
                .saturating_add(new_len);
            self.evict_to_budget();
            return true;
        }

        let must_evict = self.entries.len() >= self.config.max_entries
            || self.serialized_bytes().saturating_add(needed) > self.config.max_disk_bytes;
        if must_evict && let Some(victim) = self.find_victim() {
            let min_corr = self.config.min_corroborations;
            if self.entries[victim].count >= min_corr && min_corr > 1 {
                // Every retained entry is corroborated while this new entry has
                // count == 1, so it would be evicted immediately.
                return true;
            }
            // Reuse the victim's key and continuation buffers in place.
            self.unlink_bucket(victim);
            let slot = &mut self.entries[victim];
            let old_len = slot.serialized_len();
            slot.key.clear();
            slot.key.extend_from_slice(key);
            slot.continuation.clear();
            slot.continuation.extend_from_slice(cont);
            slot.count = 1;
            slot.last_tick = tick;
            self.payload_bytes = self
                .payload_bytes
                .saturating_sub(old_len)
                .saturating_add(needed);
            self.insert_bucket(victim);
            self.evict_to_budget();
            return true;
        }

        let new_idx = self.entries.len();
        self.ensure_bucket_capacity(new_idx + 1);
        self.entries.push(RecallEntry {
            key: key.to_vec(),
            continuation: cont.to_vec(),
            count: 1,
            last_tick: tick,
        });
        self.payload_bytes = self.payload_bytes.saturating_add(needed);
        self.insert_bucket(new_idx);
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
            if let Some(idx) = self.find_entry(suffix)
                && self.entries[idx].count >= min_corr
                && !self.entries[idx].continuation.is_empty()
            {
                let tick = self.next_tick();
                let entry = &mut self.entries[idx];
                entry.last_tick = tick;
                let take = entry.continuation.len().min(budget);
                return entry.continuation[..take].to_vec();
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
        let min_corr = self.config.min_corroborations;
        for width in (self.config.min_ngram..=max_w).rev() {
            let suffix = &context[context.len() - width..];
            if let Some(idx) = self.find_entry(suffix) {
                let entry = &self.entries[idx];
                if entry.count >= min_corr && !entry.continuation.is_empty() {
                    let take = entry.continuation.len().min(budget);
                    return entry.continuation[..take].to_vec();
                }
            }
        }
        Vec::new()
    }

    /// Evict entries until both `max_entries` and `max_disk_bytes` are satisfied.
    ///
    /// Evicts uncorroborated entries (`count < min_corroborations`) oldest-first
    /// before touching corroborated LRU entries, breaking ties deterministically.
    fn evict_to_budget(&mut self) {
        while self.entries.len() > self.config.max_entries
            || self.serialized_bytes() > self.config.max_disk_bytes
        {
            let Some(victim) = self.find_victim() else {
                break;
            };
            self.unlink_bucket(victim);
            let removed = self.entries.swap_remove(victim);
            self.payload_bytes = self.payload_bytes.saturating_sub(removed.serialized_len());
            if victim < self.entries.len() {
                let old_idx = self.entries.len() as u32;
                let key = std::mem::take(&mut self.entries[victim].key);
                self.update_bucket_value(&key, old_idx, victim as u32);
                self.entries[victim].key = key;
            }
        }
    }

    /// Serialize the index into its self-verifying `PMRC` binary representation.
    pub fn to_bytes(&self) -> Result<Vec<u8>, IndexError> {
        let total_bytes = RECALL_HEADER_BYTES.saturating_add(self.payload_bytes);
        if total_bytes > self.config.max_disk_bytes {
            return Err(IndexError::FileTooLarge {
                actual_bytes: total_bytes as u64,
                max_bytes: self.config.max_disk_bytes as u64,
            });
        }
        let entry_count = u32::try_from(self.entries.len())
            .map_err(|_| corrupt("entry count exceeds u32::MAX"))?;
        let payload_len = u32::try_from(self.payload_bytes)
            .map_err(|_| corrupt("payload length exceeds u32::MAX"))?;
        let max_ngram = u32::try_from(self.config.max_ngram).unwrap_or(u32::MAX);

        let mut order: Vec<u32> = (0..entry_count).collect();
        order.sort_unstable_by(|&a, &b| {
            self.entries[a as usize]
                .key
                .cmp(&self.entries[b as usize].key)
        });

        let mut out = Vec::with_capacity(total_bytes);
        out.extend_from_slice(&RECALL_MAGIC);
        out.extend_from_slice(&RECALL_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.tokenizer_hash);
        out.extend_from_slice(&entry_count.to_le_bytes());
        out.extend_from_slice(&max_ngram.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());

        for idx in order {
            let entry = &self.entries[idx as usize];
            let key_len = u16::try_from(entry.key.len())
                .map_err(|_| corrupt("n-gram key length exceeds u16::MAX"))?;
            let cont_len = u16::try_from(entry.continuation.len())
                .map_err(|_| corrupt("continuation length exceeds u16::MAX"))?;
            out.extend_from_slice(&key_len.to_le_bytes());
            out.extend_from_slice(&cont_len.to_le_bytes());
            out.extend_from_slice(&entry.count.to_le_bytes());
            out.extend_from_slice(&entry.last_tick.to_le_bytes());
            for &tok in &entry.key {
                out.extend_from_slice(&tok.to_le_bytes());
            }
            for &tok in &entry.continuation {
                out.extend_from_slice(&tok.to_le_bytes());
            }
        }

        let checksum = crc32_ieee_chunks(&[&out[0..52], &out[RECALL_HEADER_BYTES..]]);
        out[52..56].copy_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    /// Strictly verify and decode a `PMRC` byte image produced by
    /// [`Self::to_bytes`], enforcing the (normalized) `config` caps.
    ///
    /// Fails closed on oversize input, truncation, trailing bytes, bad
    /// magic/version, any header or payload bitflip (CRC-32), and a
    /// tokenizer-lock mismatch.
    pub fn from_bytes(
        bytes: &[u8],
        expected_tokenizer_hash: [u8; 32],
        config: RecallConfig,
    ) -> Result<Self, IndexError> {
        let config = config.normalized();
        if bytes.len() > config.max_disk_bytes {
            return Err(IndexError::FileTooLarge {
                actual_bytes: bytes.len() as u64,
                max_bytes: config.max_disk_bytes as u64,
            });
        }
        if bytes.len() < RECALL_HEADER_BYTES {
            return Err(corrupt(format!(
                "truncated header: got {} bytes, need at least {RECALL_HEADER_BYTES}",
                bytes.len()
            )));
        }

        if bytes[0..4] != RECALL_MAGIC {
            return Err(corrupt("invalid magic bytes (expected PMRC)"));
        }
        let version = read_u32_le(bytes, 4)?;
        if version != RECALL_FORMAT_VERSION {
            return Err(IndexError::UnsupportedVersion(version));
        }

        let mut file_hash = [0u8; 32];
        file_hash.copy_from_slice(&bytes[8..40]);
        let entry_count = read_u32_le(bytes, 40)? as usize;
        let _file_max_ngram = read_u32_le(bytes, 44)?;
        let payload_len = read_u32_le(bytes, 48)? as usize;
        let stored_crc = read_u32_le(bytes, 52)?;

        let expected_total = RECALL_HEADER_BYTES
            .checked_add(payload_len)
            .ok_or_else(|| corrupt("payload_len overflow"))?;
        if bytes.len() != expected_total {
            return Err(corrupt(format!(
                "length mismatch: file has {} bytes, header declares {expected_total}",
                bytes.len()
            )));
        }

        let payload = &bytes[RECALL_HEADER_BYTES..];
        let computed_crc = crc32_ieee_chunks(&[&bytes[0..52], payload]);
        if computed_crc != stored_crc {
            return Err(IndexError::ChecksumMismatch {
                expected: stored_crc,
                actual: computed_crc,
            });
        }

        if !ct_eq_32(&file_hash, &expected_tokenizer_hash) {
            return Err(IndexError::TokenizerMismatch {
                expected: expected_tokenizer_hash,
                actual: file_hash,
            });
        }

        let mut index = Self::new(expected_tokenizer_hash, config);
        let max_possible = payload.len() / (ENTRY_HEADER_BYTES + 8);
        let reserve = entry_count.min(max_possible);
        if reserve > 0 {
            index.entries.reserve(reserve);
            let min_buckets = reserve.saturating_mul(10).div_ceil(7).max(8);
            index
                .buckets
                .resize(min_buckets.next_power_of_two(), EMPTY_BUCKET);
        }

        let mut cursor = 0usize;
        let mut max_tick = 1u64;

        for idx in 0..entry_count {
            if payload.len().saturating_sub(cursor) < ENTRY_HEADER_BYTES {
                return Err(corrupt(format!("truncated entry header at record {idx}")));
            }
            let key_len = usize::from(read_u16_le(payload, cursor)?);
            let cont_len = usize::from(read_u16_le(payload, cursor + 2)?);
            let count = read_u32_le(payload, cursor + 4)?;
            let last_tick = read_u64_le(payload, cursor + 8)?;
            cursor += ENTRY_HEADER_BYTES;

            if key_len == 0 || cont_len == 0 {
                return Err(corrupt(format!(
                    "empty key or continuation at record {idx}"
                )));
            }
            let tokens_bytes = key_len
                .checked_add(cont_len)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| corrupt(format!("token length overflow at record {idx}")))?;
            if payload.len().saturating_sub(cursor) < tokens_bytes {
                return Err(corrupt(format!("truncated token payload at record {idx}")));
            }

            max_tick = max_tick.max(last_tick);

            // Enforce active runtime n-gram / continuation caps cleanly.
            if !(index.config.min_ngram..=index.config.max_ngram).contains(&key_len) {
                cursor += tokens_bytes;
                continue;
            }

            let mut key = Vec::with_capacity(key_len);
            for _ in 0..key_len {
                key.push(read_u32_le(payload, cursor)?);
                cursor += 4;
            }
            let keep_cont = cont_len.min(index.config.max_continuation_tokens);
            let mut continuation = Vec::with_capacity(keep_cont);
            for _ in 0..keep_cont {
                continuation.push(read_u32_le(payload, cursor)?);
                cursor += 4;
            }
            cursor += (cont_len - keep_cont) * 4;

            let entry = RecallEntry {
                key,
                continuation,
                count: count.max(1),
                last_tick,
            };
            let entry_bytes = entry.serialized_len();
            if let Some(existing_idx) = index.find_entry(&entry.key) {
                let old_bytes = index.entries[existing_idx].serialized_len();
                index.entries[existing_idx] = entry;
                index.payload_bytes = index
                    .payload_bytes
                    .saturating_sub(old_bytes)
                    .saturating_add(entry_bytes);
            } else {
                let new_idx = index.entries.len();
                index.ensure_bucket_capacity(new_idx + 1);
                index.entries.push(entry);
                index.payload_bytes = index.payload_bytes.saturating_add(entry_bytes);
                index.insert_bucket(new_idx);
            }
        }

        if cursor != payload.len() {
            return Err(corrupt(format!(
                "trailing unconsumed payload bytes ({} unread)",
                payload.len().saturating_sub(cursor)
            )));
        }

        index.tick = max_tick.saturating_add(1);
        index.evict_to_budget();
        Ok(index)
    }
}

fn read_u16_le(buf: &[u8], offset: usize) -> Result<u16, IndexError> {
    let slice = buf
        .get(offset..offset + 2)
        .ok_or_else(|| corrupt("unexpected EOF reading u16"))?;
    let mut arr = [0u8; 2];
    arr.copy_from_slice(slice);
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, IndexError> {
    let slice = buf
        .get(offset..offset + 4)
        .ok_or_else(|| corrupt("unexpected EOF reading u32"))?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(buf: &[u8], offset: usize) -> Result<u64, IndexError> {
    let slice = buf
        .get(offset..offset + 8)
        .ok_or_else(|| corrupt("unexpected EOF reading u64"))?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    Ok(u64::from_le_bytes(arr))
}
