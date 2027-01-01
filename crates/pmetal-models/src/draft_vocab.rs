//! Adaptive draft vocabulary shortlist.
//!
//! Tracks token usage counts (halving all counts every 1024 counted tokens)
//! alongside the active conversation's token set. The sorted shortlist contains:
//! - the top-`N` (`16_000` default) tokens with highest counts,
//! - every token whose count is at least `3/4` of the `N`-th token's count, and
//! - every token observed in the active conversation.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

/// Default shortlist size for [`AdaptiveDraftVocab`].
pub const DEFAULT_DRAFT_VOCAB_TOP_N: usize = 16_000;
/// Token count interval at which [`AdaptiveDraftVocab`] halves counts and rebuilds.
pub const DRAFT_VOCAB_HALVING_INTERVAL: u64 = 1024;

const DRAFT_VOCAB_MAGIC: [u8; 8] = *b"PMDV0001";
const DRAFT_VOCAB_HEADER_LEN: usize = 24;

/// Errors returned when loading an [`AdaptiveDraftVocab`] file.
#[derive(Debug, thiserror::Error)]
pub enum DraftVocabError {
    #[error("I/O error reading draft vocab usage file: {0}")]
    Io(#[from] io::Error),
    #[error("corrupt draft vocab header or truncated file")]
    CorruptHeader,
    #[error("draft vocab size mismatch: file has {found}, expected {expected}")]
    VocabSizeMismatch { expected: usize, found: usize },
    #[error("draft vocab checksum mismatch: computed {computed:#010x}, stored {stored:#010x}")]
    ChecksumMismatch { computed: u32, stored: u32 },
}

/// Adaptive draft vocabulary shortlist.
#[derive(Debug, Clone)]
pub struct AdaptiveDraftVocab {
    vocab_size: usize,
    top_n: usize,
    counts: Vec<u32>,
    total_counted: u64,
    active_conversation: HashSet<u32>,
    shortlist: Vec<u32>,
    rebuilds: u64,
    appended_on_miss: u64,
    picks_total: u64,
    picks_hit: u64,
}

impl AdaptiveDraftVocab {
    /// Construct a new empty tracker for `vocab_size` tokens.
    pub fn new(vocab_size: usize, top_n: usize) -> Self {
        Self {
            vocab_size,
            top_n,
            counts: vec![0u32; vocab_size],
            total_counted: 0,
            active_conversation: HashSet::new(),
            shortlist: Vec::new(),
            rebuilds: 0,
            appended_on_miss: 0,
            picks_total: 0,
            picks_hit: 0,
        }
    }

    /// Construct with the default shortlist cap (`16_000`).
    pub fn with_default_cap(vocab_size: usize) -> Self {
        Self::new(vocab_size, DEFAULT_DRAFT_VOCAB_TOP_N)
    }

    /// Vocabulary size this tracker covers.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Configured top-`N` shortlist target.
    pub fn top_n(&self) -> usize {
        self.top_n
    }

    /// Current sorted, deduplicated shortlist of token IDs.
    pub fn shortlist(&self) -> &[u32] {
        &self.shortlist
    }

    /// Current usage count for `token`, or `0` if out of range.
    pub fn count(&self, token: u32) -> u32 {
        self.counts.get(token as usize).copied().unwrap_or(0)
    }

    /// Total number of shortlist rebuilds executed.
    pub fn rebuilds(&self) -> u64 {
        self.rebuilds
    }

    /// Number of picked tokens appended immediately because they missed the shortlist.
    pub fn appended_on_miss(&self) -> u64 {
        self.appended_on_miss
    }

    /// Share of picked tokens that were already in the shortlist.
    pub fn pick_hit_rate(&self) -> f64 {
        if self.picks_total == 0 {
            0.0
        } else {
            self.picks_hit as f64 / self.picks_total as f64
        }
    }

    /// Start a new conversation (clears active conversation tokens and rebuilds).
    pub fn begin_conversation(&mut self) {
        self.active_conversation.clear();
        self.rebuild_shortlist();
    }

    /// Record a prompt or generated token, halving all counts and rebuilding
    /// every [`DRAFT_VOCAB_HALVING_INTERVAL`] (1024) counted tokens.
    pub fn record_token(&mut self, token: u32) {
        let idx = token as usize;
        if idx >= self.vocab_size {
            return;
        }
        self.counts[idx] = self.counts[idx].saturating_add(1);
        self.active_conversation.insert(token);
        self.total_counted = self.total_counted.saturating_add(1);
        if self
            .total_counted
            .is_multiple_of(DRAFT_VOCAB_HALVING_INTERVAL)
        {
            self.halve_counts();
            self.rebuild_shortlist();
        }
    }

    /// Record a picked token: updates hit-rate stats, inserts immediately into
    /// the sorted shortlist on miss, and increments its usage count.
    pub fn record_pick(&mut self, token: u32) {
        if (token as usize) >= self.vocab_size {
            return;
        }
        self.picks_total = self.picks_total.saturating_add(1);
        match self.shortlist.binary_search(&token) {
            Ok(_) => {
                self.picks_hit = self.picks_hit.saturating_add(1);
            }
            Err(pos) => {
                self.shortlist.insert(pos, token);
                self.appended_on_miss = self.appended_on_miss.saturating_add(1);
            }
        }
        self.record_token(token);
    }

    fn halve_counts(&mut self) {
        for c in &mut self.counts {
            *c >>= 1;
        }
    }

    /// Rebuild the sorted shortlist from top-`N`, the `3/4` tail threshold, and
    /// all tokens in the active conversation.
    pub fn rebuild_shortlist(&mut self) {
        self.rebuilds = self.rebuilds.saturating_add(1);
        if self.top_n == 0 || self.vocab_size == 0 {
            self.shortlist.clear();
            return;
        }
        let mut ranked: Vec<(u32, u32)> = self
            .counts
            .iter()
            .enumerate()
            .filter_map(|(id, &c)| (c > 0).then_some((id as u32, c)))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut picked =
            Vec::with_capacity(self.top_n.min(ranked.len()) + self.active_conversation.len());
        if ranked.len() <= self.top_n {
            for &(id, _) in &ranked {
                picked.push(id);
            }
        } else {
            let cutoff_count = ranked[self.top_n - 1].1;
            let threshold_rhs = u64::from(cutoff_count) * 3;
            for &(id, c) in &ranked {
                if u64::from(c) * 4 >= threshold_rhs {
                    picked.push(id);
                } else {
                    break;
                }
            }
        }
        for &tok in &self.active_conversation {
            if (tok as usize) < self.vocab_size {
                picked.push(tok);
            }
        }
        picked.sort_unstable();
        picked.dedup();
        self.shortlist = picked;
    }

    /// Atomically persist counts via `write_tmp + fsync + rename`.
    pub fn save_atomic(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = path.with_file_name(format!(
            ".{}.tmp",
            path.file_name()
                .map_or("draft_vocab".into(), |n| n.to_string_lossy())
        ));
        let mut payload = Vec::with_capacity(DRAFT_VOCAB_HEADER_LEN + self.vocab_size * 4 + 4);
        payload.extend_from_slice(&DRAFT_VOCAB_MAGIC);
        payload.extend_from_slice(&(self.vocab_size as u64).to_le_bytes());
        payload.extend_from_slice(&self.total_counted.to_le_bytes());
        for &c in &self.counts {
            payload.extend_from_slice(&c.to_le_bytes());
        }
        let crc = crate::pack_experts::rans::ieee_crc32(&payload);
        payload.extend_from_slice(&crc.to_le_bytes());

        let mut file = File::create(&tmp_path)?;
        file.write_all(&payload)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Load counts from `path`, rejecting corrupt, truncated, or mismatched-vocab files.
    pub fn load(
        path: &Path,
        expected_vocab_size: usize,
        top_n: usize,
    ) -> Result<Self, DraftVocabError> {
        let bytes = fs::read(path)?;
        if bytes.len() < DRAFT_VOCAB_HEADER_LEN + 4 || bytes[..8] != DRAFT_VOCAB_MAGIC {
            return Err(DraftVocabError::CorruptHeader);
        }
        let stored_vocab = u64::from_le_bytes(
            bytes[8..16]
                .try_into()
                .map_err(|_| DraftVocabError::CorruptHeader)?,
        );
        let total_counted = u64::from_le_bytes(
            bytes[16..24]
                .try_into()
                .map_err(|_| DraftVocabError::CorruptHeader)?,
        );
        if stored_vocab != expected_vocab_size as u64 {
            return Err(DraftVocabError::VocabSizeMismatch {
                expected: expected_vocab_size,
                found: stored_vocab as usize,
            });
        }
        let expected_len = expected_vocab_size
            .checked_mul(4)
            .and_then(|n| n.checked_add(DRAFT_VOCAB_HEADER_LEN + 4))
            .ok_or(DraftVocabError::CorruptHeader)?;
        if bytes.len() != expected_len {
            return Err(DraftVocabError::CorruptHeader);
        }
        let body = &bytes[..bytes.len() - 4];
        let stored_crc = u32::from_le_bytes(
            bytes[bytes.len() - 4..]
                .try_into()
                .map_err(|_| DraftVocabError::CorruptHeader)?,
        );
        let computed_crc = crate::pack_experts::rans::ieee_crc32(body);
        if computed_crc != stored_crc {
            return Err(DraftVocabError::ChecksumMismatch {
                computed: computed_crc,
                stored: stored_crc,
            });
        }
        let mut counts = Vec::with_capacity(expected_vocab_size);
        for chunk in body[DRAFT_VOCAB_HEADER_LEN..].as_chunks::<4>().0 {
            counts.push(u32::from_le_bytes(*chunk));
        }
        let mut vocab = Self {
            vocab_size: expected_vocab_size,
            top_n,
            counts,
            total_counted,
            active_conversation: HashSet::new(),
            shortlist: Vec::new(),
            rebuilds: 0,
            appended_on_miss: 0,
            picks_total: 0,
            picks_hit: 0,
        };
        vocab.rebuild_shortlist();
        Ok(vocab)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_vocab_halving_three_quarter_tail_and_atomic_roundtrip() {
        let mut vocab = AdaptiveDraftVocab::new(64, 2);
        for _ in 0..100 {
            vocab.record_token(10);
        }
        for _ in 0..80 {
            vocab.record_token(20);
        }
        for _ in 0..60 {
            vocab.record_token(30);
        }
        for _ in 0..59 {
            vocab.record_token(40);
        }
        vocab.begin_conversation();
        assert_eq!(vocab.shortlist(), &[10, 20, 30]);

        vocab.record_pick(45);
        assert_eq!(vocab.shortlist(), &[10, 20, 30, 45]);
        assert_eq!(vocab.appended_on_miss(), 1);

        let before = vocab.count(10);
        while vocab.rebuilds() < 2 {
            vocab.record_token(5);
        }
        assert!(vocab.count(10) <= before / 2);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vocab_usage.bin");
        vocab.save_atomic(&path).unwrap();
        let loaded = AdaptiveDraftVocab::load(&path, 64, 2).unwrap();
        assert_eq!(loaded.count(10), vocab.count(10));
        assert_eq!(loaded.count(20), vocab.count(20));

        let err_sz = AdaptiveDraftVocab::load(&path, 128, 2).unwrap_err();
        assert!(matches!(
            err_sz,
            DraftVocabError::VocabSizeMismatch {
                expected: 128,
                found: 64
            }
        ));

        let mut corrupt = fs::read(&path).unwrap();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xFF;
        let bad_path = dir.path().join("bad.bin");
        fs::write(&bad_path, &corrupt).unwrap();
        let err_crc = AdaptiveDraftVocab::load(&bad_path, 64, 2).unwrap_err();
        assert!(matches!(err_crc, DraftVocabError::ChecksumMismatch { .. }));
    }
}
