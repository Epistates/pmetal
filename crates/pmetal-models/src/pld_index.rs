//! Pure-std indexed suffix drafter and gating logic for Prompt Lookup Decoding (PLD).
//!
//! Zero external dependencies so this module compiles standalone under
//! `rustc --edition 2021`.

/// Default bounded ring-buffer capacity for [`IndexedSuffixDrafter`] (8,192 tokens).
pub const PLD_RING_CAPACITY: usize = 8_192;

/// Multi-width suffix n-gram keys searched longest-first by [`IndexedSuffixDrafter`].
pub const PLD_NGRAM_WIDTHS: [usize; 4] = [10, 5, 4, 3];

/// Minimum corroborated prior occurrences required before [`IndexedSuffixDrafter`] emits a draft.
pub const PLD_MIN_CORROBORATIONS: usize = 2;

/// Initial exponential backoff pause (rounds) after a low-yield verification window.
pub const PLD_BACKOFF_MIN_ROUNDS: usize = 2;

/// Maximum exponential backoff pause (rounds) before re-probing PLD.
pub const PLD_BACKOFF_MAX_ROUNDS: usize = 256;

/// Upper bound on linked occurrence chain traversal per width to guarantee O(1) draft latency.
const MAX_CHAIN_WALK: usize = 64;

/// Tuning parameters for [`PromptLookupDrafter`] and PLD streaming decode.
#[derive(Debug, Clone, Copy)]
pub struct PldConfig {
    /// Longest suffix n-gram length to match first.
    pub max_ngram: usize,
    /// Shortest suffix n-gram length to consider.
    pub min_ngram: usize,
    /// Upper bound on draft tokens proposed per verification round.
    pub max_draft_tokens: usize,
    /// Relative draft cost fed into adaptive draft budgeting. Host lookup is
    /// effectively free (`0.05` vs `0.4` for neural drafters).
    pub draft_cost: f32,
    /// Enable automatic prompt-time repetition gating and runtime acceptance cutoff.
    pub auto_gate: bool,
    /// Minimum prompt length before the prompt-time 3-gram repetition gate can
    /// suppress lookup on novel prompts (short prompts may repeat during decode).
    pub min_prompt_len_for_gate: usize,
    /// Minimum 3-gram repetition fraction (`0.0..=1.0`) required on long prompts
    /// when `auto_gate` is enabled.
    pub min_prompt_repetition: f32,
    /// Minimum speculative rounds before runtime break-even cutoff evaluates.
    pub warmup_rounds: usize,
    /// Minimum cumulative `accepted / drafted` ratio to keep proposing drafts
    /// after `warmup_rounds`.
    pub min_acceptance_rate: f32,
    /// Minimum corroborated prior occurrences before emitting a draft (`1` is
    /// aggressive for RAG/code verbatim recall; default is [`PLD_MIN_CORROBORATIONS`]).
    pub min_corroborations: usize,
}

impl Default for PldConfig {
    fn default() -> Self {
        Self {
            max_ngram: 4,
            min_ngram: 2,
            max_draft_tokens: 6,
            draft_cost: 0.05,
            auto_gate: true,
            min_prompt_len_for_gate: 32,
            min_prompt_repetition: 0.02,
            warmup_rounds: 4,
            min_acceptance_rate: 0.15,
            min_corroborations: PLD_MIN_CORROBORATIONS,
        }
    }
}

impl PldConfig {
    /// Construct a PLD configuration with automatic gating disabled.
    pub fn ungated(max_draft_tokens: usize) -> Self {
        Self {
            max_draft_tokens: max_draft_tokens.max(1),
            auto_gate: false,
            ..Self::default()
        }
    }

    /// Construct a PLD configuration tuned for RAG/code verbatim copying
    /// (`min_corroborations = 1`, wider n-gram search).
    pub fn for_rag(max_draft_tokens: usize) -> Self {
        Self {
            max_ngram: PLD_NGRAM_WIDTHS[0],
            min_ngram: 3,
            max_draft_tokens: max_draft_tokens.max(1),
            min_corroborations: 1,
            auto_gate: false,
            ..Self::default()
        }
    }
}

#[inline]
fn hash_3gram(a: u32, b: u32, c: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h = (h ^ u64::from(a)).wrapping_mul(0x0100_0000_01b3);
    h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    h = (h ^ u64::from(c)).wrapping_mul(0x0100_0000_01b3);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Fraction of 3-grams in `tokens` that repeat at least once (`0.0..=1.0`).
///
/// Code editing, RAG, and multi-turn agent prompts exhibit strong n-gram reuse;
/// creative writing and one-off novel prompts sit near `0.0`.
pub fn prompt_3gram_repetition_score(tokens: &[u32]) -> f32 {
    const STACK_MAX_GRAMS: usize = 1_024;
    const STACK_SLOTS: usize = 2_048;

    if tokens.len() < 4 {
        return 0.0;
    }
    let total = tokens.len() - 2;
    let mut repeated = 0usize;

    if total <= STACK_MAX_GRAMS {
        let mut table = [0u16; STACK_SLOTS];
        let mask = STACK_SLOTS - 1;
        for i in 0..total {
            let (a, b, c) = (tokens[i], tokens[i + 1], tokens[i + 2]);
            let mut slot = hash_3gram(a, b, c) as usize & mask;
            loop {
                let entry = table[slot];
                if entry == 0 {
                    table[slot] = (i + 1) as u16;
                    break;
                }
                let j = usize::from(entry - 1);
                if tokens[j] == a && tokens[j + 1] == b && tokens[j + 2] == c {
                    repeated += 1;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
    } else {
        let table_len = total.saturating_mul(2).next_power_of_two();
        let mut table = vec![0usize; table_len];
        let mask = table_len - 1;
        for i in 0..total {
            let (a, b, c) = (tokens[i], tokens[i + 1], tokens[i + 2]);
            let mut slot = hash_3gram(a, b, c) as usize & mask;
            loop {
                let entry = table[slot];
                if entry == 0 {
                    table[slot] = i + 1;
                    break;
                }
                let j = entry - 1;
                if tokens[j] == a && tokens[j + 1] == b && tokens[j + 2] == c {
                    repeated += 1;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
    }
    repeated as f32 / total as f32
}

/// Decide whether PLD should stay active for `prompt` under `config`.
pub fn should_enable_pld_for_prompt(prompt: &[u32], config: &PldConfig) -> bool {
    if !config.auto_gate || prompt.len() < config.min_prompt_len_for_gate {
        return true;
    }
    prompt_3gram_repetition_score(prompt) >= config.min_prompt_repetition
}

/// Host-side n-gram prompt lookup drafter.
///
/// Finds the most recent occurrence of the trailing `n`-gram in `context`
/// (trying `n` from `max_ngram` down to `min_ngram`) and proposes up to
/// `budget` following tokens.
#[derive(Debug, Clone, Copy)]
pub struct PromptLookupDrafter {
    min_ngram: usize,
    max_ngram: usize,
}

impl PromptLookupDrafter {
    /// Create a lookup drafter over n-gram sizes `min_ngram..=max_ngram`.
    pub fn new(min_ngram: usize, max_ngram: usize) -> Self {
        let min_n = min_ngram.max(1);
        let max_n = max_ngram.max(min_n);
        Self {
            min_ngram: min_n,
            max_ngram: max_n,
        }
    }

    /// Propose up to `budget` draft tokens continuing from the end of `context`.
    pub fn draft(&self, context: &[u32], budget: usize) -> Vec<u32> {
        if budget == 0 || context.len() <= self.min_ngram {
            return Vec::new();
        }
        let max_n = self.max_ngram.min(context.len() - 1);
        for n in (self.min_ngram..=max_n).rev() {
            let suffix = &context[context.len() - n..];
            // Search backwards so the most recent matching context wins.
            let last_start = context.len() - n;
            for start in (0..last_start).rev() {
                if &context[start..start + n] == suffix {
                    let match_end = start + n;
                    let avail = (context.len() - match_end).min(budget);
                    if avail > 0 {
                        return context[match_end..match_end + avail].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }
}

/// Deterministic 64-bit FNV-1a + SplitMix64 finalizer for n-gram hash keys.
#[inline]
fn hash_ngram_iter(tokens: impl Iterator<Item = u32>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for tok in tokens {
        h ^= u64::from(tok);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    // SplitMix64 avalanche to minimize collisions across adjacent token IDs.
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Bit-packed flat index backing [`IndexedSuffixDrafter`].
///
/// Stores entries at the exact minimum bit width (`1..=16`) inside a tight
/// byte slice when `max_value <= u16::MAX` (covering the default 8,192-slot ring
/// with 14-bit heads and 13-bit distances), falling back to `Vec<u32>` above.
#[derive(Debug, Clone)]
enum CompactLinks {
    Packed { bits: u8, mask: u32, data: Vec<u8> },
    U32(Vec<u32>),
}

impl CompactLinks {
    fn new(max_value: usize, len: usize) -> Self {
        if max_value <= u16::MAX as usize {
            let bits = (usize::BITS - max_value.max(1).leading_zeros()) as u8;
            let mask = (1u32 << bits) - 1;
            let byte_len = len.saturating_mul(usize::from(bits)).div_ceil(8);
            Self::Packed {
                bits,
                mask,
                data: vec![0; byte_len],
            }
        } else {
            Self::U32(vec![0; len])
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> usize {
        match self {
            Self::Packed { bits, mask, data } => {
                let bit = idx * usize::from(*bits);
                let byte = bit >> 3;
                let shift = (bit & 7) as u32;
                let mut word = u32::from(data[byte]);
                if shift + u32::from(*bits) > 8 {
                    word |= u32::from(data[byte + 1]) << 8;
                }
                if shift + u32::from(*bits) > 16 {
                    word |= u32::from(data[byte + 2]) << 16;
                }
                ((word >> shift) & *mask) as usize
            }
            Self::U32(v) => v[idx] as usize,
        }
    }

    #[inline]
    fn set(&mut self, idx: usize, val: usize) {
        match self {
            Self::Packed { bits, mask, data } => {
                let bit = idx * usize::from(*bits);
                let byte = bit >> 3;
                let shift = (bit & 7) as u32;
                let m = *mask << shift;
                let v = ((val as u32) & *mask) << shift;
                data[byte] = (data[byte] & !(m as u8)) | (v as u8);
                if shift + u32::from(*bits) > 8 {
                    data[byte + 1] = (data[byte + 1] & !((m >> 8) as u8)) | ((v >> 8) as u8);
                }
                if shift + u32::from(*bits) > 16 {
                    data[byte + 2] = (data[byte + 2] & !((m >> 16) as u8)) | ((v >> 16) as u8);
                }
            }
            Self::U32(v) => v[idx] = val as u32,
        }
    }
}

/// Bounded ring-buffer **Indexed Verbatim Suffix Drafter**.
///
/// Maintains only **committed** tokens in a fixed-capacity ring buffer
/// (default [`PLD_RING_CAPACITY`] = 8,192) paired with a flat, fixed-memory
/// per-width occurrence index over [`PLD_NGRAM_WIDTHS`] (`10 / 5 / 4 / 3`-grams).
/// Drafts are proposed longest-width first only when the matching n-gram is
/// corroborated by at least `min_corroborations` prior live occurrences
/// (default [`PLD_MIN_CORROBORATIONS`] = 2), isolating drafted-but-unverified
/// tokens strictly outside the index.
#[derive(Debug, Clone)]
pub struct IndexedSuffixDrafter {
    capacity: usize,
    min_corroborations: usize,
    min_ngram: usize,
    max_ngram: usize,
    ring: Vec<u32>,
    total_written: u64,
    bucket_mask: usize,
    bucket_count: usize,
    /// Flat per-width direct-mapped head table storing `slot + 1` (`0` = empty).
    heads: CompactLinks,
    /// Flat per-width ring-aligned backward distance to prior occurrence (`0` = none).
    prev: CompactLinks,
}

impl Default for IndexedSuffixDrafter {
    fn default() -> Self {
        Self::new(PLD_RING_CAPACITY)
    }
}

impl IndexedSuffixDrafter {
    /// Create a new drafter with `capacity` ring slots and default 2-occurrence corroboration.
    pub fn new(capacity: usize) -> Self {
        Self::with_params(capacity, PLD_MIN_CORROBORATIONS)
    }

    /// Create a new drafter honoring `config.min_corroborations`, `min_ngram`, and `max_ngram`.
    pub fn with_config(config: &PldConfig) -> Self {
        let mut drafter = Self::with_params(PLD_RING_CAPACITY, config.min_corroborations);
        let lo = config.min_ngram.max(1);
        let hi = config.max_ngram.max(lo);
        drafter.min_ngram = lo;
        drafter.max_ngram = hi;
        drafter
    }

    /// Create a new drafter with explicit ring capacity and corroboration threshold.
    pub fn with_params(capacity: usize, min_corroborations: usize) -> Self {
        let cap = capacity.max(PLD_NGRAM_WIDTHS[0] + 1);
        let bucket_count = cap.next_power_of_two();
        let widths = PLD_NGRAM_WIDTHS.len();
        Self {
            capacity: cap,
            min_corroborations: min_corroborations.max(1),
            min_ngram: 1,
            max_ngram: usize::MAX,
            ring: vec![0; cap],
            total_written: 0,
            bucket_mask: bucket_count - 1,
            bucket_count,
            heads: CompactLinks::new(cap, widths * bucket_count),
            prev: CompactLinks::new(cap.saturating_sub(3), widths * cap),
        }
    }

    /// Ring-buffer capacity in tokens.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Minimum number of corroborated prior live occurrences required to draft.
    #[inline]
    pub fn min_corroborations(&self) -> usize {
        self.min_corroborations
    }

    /// Total number of committed tokens ever pushed (monotonically increasing).
    #[inline]
    pub fn total_committed(&self) -> u64 {
        self.total_written
    }

    /// Number of committed tokens currently live in the ring buffer (`<= capacity`).
    #[inline]
    pub fn live_len(&self) -> usize {
        self.total_written.min(self.capacity as u64) as usize
    }

    #[inline]
    fn slot(&self, abs_pos: u64) -> usize {
        (abs_pos % self.capacity as u64) as usize
    }

    #[inline]
    fn token_at(&self, abs_pos: u64) -> u32 {
        self.ring[self.slot(abs_pos)]
    }

    /// Commit a single verified token into the ring buffer and occurrence index.
    ///
    /// Drafted-but-unverified tokens must **never** be passed to this method.
    pub fn push_committed(&mut self, token: u32) {
        let pos = self.total_written;
        let slot = self.slot(pos);
        self.ring[slot] = token;
        let end = pos + 1;
        self.total_written = end;

        let live = self.live_len();
        let cap = self.capacity;

        for (w_idx, &width) in PLD_NGRAM_WIDTHS.iter().enumerate() {
            let prev_base = w_idx * cap;
            if live < width {
                self.prev.set(prev_base + slot, 0);
                continue;
            }
            let start = end - width as u64;
            let key = hash_ngram_iter((start..end).map(|p| self.ring[(p % cap as u64) as usize]));
            let head_idx = w_idx * self.bucket_count + (key as usize & self.bucket_mask);
            let old_slot_plus_1 = self.heads.get(head_idx);
            self.heads.set(head_idx, slot + 1);
            let dist = if old_slot_plus_1 == 0 {
                0
            } else {
                let old_slot = old_slot_plus_1 - 1;
                let d = if slot >= old_slot {
                    slot - old_slot
                } else {
                    slot + cap - old_slot
                };
                if d == 0 || d > live - width { 0 } else { d }
            };
            self.prev.set(prev_base + slot, dist);
        }
    }

    /// Commit a slice of verified tokens in order.
    pub fn extend_committed(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push_committed(tok);
        }
    }

    /// Propose up to `budget` draft tokens from the **committed** ring buffer.
    ///
    /// Checks widths `[10, 5, 4, 3]` longest-first and requires at least
    /// `min_corroborations` live prior exact matches before emitting tokens.
    pub fn draft(&self, budget: usize) -> Vec<u32> {
        self.draft_with_match(budget)
            .map(|(_, tokens)| tokens)
            .unwrap_or_default()
    }

    /// Same as [`Self::draft`], additionally returning the matched n-gram width.
    pub fn draft_with_match(&self, budget: usize) -> Option<(usize, Vec<u32>)> {
        if budget == 0 {
            return None;
        }
        let end = self.total_written;
        let live = self.live_len();
        let cap = self.capacity;
        let oldest_live = end.saturating_sub(cap as u64);
        let cur_slot = self.slot(end - 1);

        for (w_idx, &width) in PLD_NGRAM_WIDTHS.iter().enumerate() {
            if width < self.min_ngram || width > self.max_ngram {
                continue;
            }
            if live <= width {
                continue;
            }
            let suffix_start = end - width as u64;
            let key = hash_ngram_iter((suffix_start..end).map(|p| self.token_at(p)));
            let head_idx = w_idx * self.bucket_count + (key as usize & self.bucket_mask);
            let head_slot_plus_1 = self.heads.get(head_idx);
            if head_slot_plus_1 == 0 {
                continue;
            }
            let head_slot = head_slot_plus_1 - 1;
            let d = if cur_slot >= head_slot {
                cur_slot - head_slot
            } else {
                cur_slot + cap - head_slot
            };
            if d >= live {
                continue;
            }
            let min_live_end = oldest_live + width as u64;
            let mut occ_end = end - d as u64;
            let prev_base = w_idx * cap;
            let mut best_end: Option<u64> = None;
            let mut matches = 0usize;

            for _ in 0..MAX_CHAIN_WALK {
                if occ_end < min_live_end || occ_end > end {
                    break;
                }
                let step = self.prev.get(prev_base + self.slot(occ_end - 1));
                if occ_end < end {
                    let occ_start = occ_end - width as u64;
                    let exact = (0..width as u64).all(|off| {
                        self.token_at(occ_start + off) == self.token_at(suffix_start + off)
                    });
                    if exact {
                        if best_end.is_none() {
                            best_end = Some(occ_end);
                        }
                        matches += 1;
                        if matches >= self.min_corroborations {
                            break;
                        }
                    }
                }
                if step == 0 || occ_end <= step as u64 {
                    break;
                }
                occ_end -= step as u64;
            }

            if matches >= self.min_corroborations
                && let Some(match_end) = best_end
            {
                let avail = (end - match_end).min(budget as u64) as usize;
                if avail > 0 {
                    let mut draft = Vec::with_capacity(avail);
                    for off in 0..avail as u64 {
                        draft.push(self.token_at(match_end + off));
                    }
                    return Some((width, draft));
                }
            }
        }
        None
    }
}

/// Exponential backoff controller (`2..=256` rounds) for low-yield PLD windows.
///
/// Replaces permanent acceptance-rate cutoff so PLD automatically re-probes
/// after skipping `2, 4, 8, ..., 256` rounds and recovers immediately once a
/// repetitive region resumes.
#[derive(Debug, Clone, Copy, Default)]
pub struct PldBackoff {
    backoff_rounds: usize,
    skip_remaining: usize,
    window_drafted: usize,
    window_accepted: usize,
    window_rounds: usize,
}

impl PldBackoff {
    /// Construct a fresh controller starting in the active (non-backed-off) state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether drafting is allowed in the current round.
    #[inline]
    pub fn should_draft(&self) -> bool {
        self.skip_remaining == 0
    }

    /// Current backoff interval in rounds (`0` when healthy, otherwise `2..=256`).
    #[inline]
    pub fn backoff_rounds(&self) -> usize {
        self.backoff_rounds
    }

    /// Remaining rounds to skip before the next probe.
    #[inline]
    pub fn skip_remaining(&self) -> usize {
        self.skip_remaining
    }

    /// Consume one skipped verification round during backoff.
    pub fn on_skipped_round(&mut self) {
        self.skip_remaining = self.skip_remaining.saturating_sub(1);
    }

    /// Record outcomes from an active drafting round and update backoff state
    /// at the end of each `warmup_rounds` window.
    pub fn observe_active(
        &mut self,
        drafted: usize,
        accepted: usize,
        warmup_rounds: usize,
        min_acceptance_rate: f32,
    ) {
        if drafted == 0 {
            return;
        }
        self.window_drafted += drafted;
        self.window_accepted += accepted;
        self.window_rounds += 1;

        let threshold_rounds = warmup_rounds.max(1);
        if self.window_rounds < threshold_rounds {
            return;
        }

        let rate = self.window_accepted as f32 / self.window_drafted as f32;
        if rate < min_acceptance_rate {
            self.backoff_rounds = if self.backoff_rounds == 0 {
                PLD_BACKOFF_MIN_ROUNDS
            } else {
                self.backoff_rounds
                    .saturating_mul(2)
                    .min(PLD_BACKOFF_MAX_ROUNDS)
            };
            self.skip_remaining = self.backoff_rounds;
        } else {
            self.backoff_rounds = 0;
            self.skip_remaining = 0;
        }

        self.window_drafted = 0;
        self.window_accepted = 0;
        self.window_rounds = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_lookup_drafter_prefers_longest_and_most_recent_ngram() {
        let drafter = PromptLookupDrafter::new(2, 4);
        // "10 20 30" appears twice with different continuations (1 -> 2 -> 3 vs 7 -> 8 -> 9);
        // most recent occurrence [10, 20, 30] -> [7, 8, 9] must win.
        let ctx = vec![10, 20, 30, 1, 2, 3, 5, 10, 20, 30, 7, 8, 9, 10, 20, 30];
        assert_eq!(drafter.draft(&ctx, 3), vec![7, 8, 9]);
        assert_eq!(drafter.draft(&ctx, 2), vec![7, 8]);
        assert!(drafter.draft(&ctx, 0).is_empty());
        assert!(drafter.draft(&[1, 2, 3, 4], 4).is_empty());
    }

    #[test]
    fn pld_3gram_gate_separates_repetitive_and_novel_prompts() {
        let novel: Vec<u32> = (0..64).collect();
        assert_eq!(prompt_3gram_repetition_score(&novel), 0.0);
        let cfg = PldConfig::default();
        assert!(!should_enable_pld_for_prompt(&novel, &cfg));

        let mut repetitive = Vec::with_capacity(64);
        for _ in 0..8 {
            repetitive.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        }
        assert!(prompt_3gram_repetition_score(&repetitive) > 0.7);
        assert!(should_enable_pld_for_prompt(&repetitive, &cfg));

        // Short novel prompts stay enabled to allow self-repetition during decode.
        assert!(should_enable_pld_for_prompt(&novel[..16], &cfg));
        // Ungated config always enables PLD.
        assert!(should_enable_pld_for_prompt(&novel, &PldConfig::ungated(6)));
    }

    #[test]
    fn indexed_suffix_drafter_enforces_2_occurrence_corroboration() {
        let mut d = IndexedSuffixDrafter::new(PLD_RING_CAPACITY);
        // Only ONE prior occurrence of [10, 20, 30] -> must NOT draft yet.
        d.extend_committed(&[10, 20, 30, 99, 98, 97, 50, 10, 20, 30]);
        assert!(d.draft(3).is_empty());

        // Add a SECOND prior occurrence [10, 20, 30] -> [7, 8, 9], then trailing [10, 20, 30].
        // Now 2 prior occurrences exist; most recent ([7, 8, 9]) must win.
        d.extend_committed(&[7, 8, 9, 60, 10, 20, 30]);
        let (width, draft) = d.draft_with_match(3).expect("corroborated 3-gram");
        assert_eq!(width, 3);
        assert_eq!(draft, vec![7, 8, 9]);
        assert_eq!(d.draft(2), vec![7, 8]);
        assert!(d.draft(0).is_empty());
    }

    #[test]
    fn indexed_suffix_drafter_prefers_longest_width_10_5_4_3() {
        // Test that a corroborated 10-gram beats a more recent corroborated 5-gram,
        // and likewise 5 beats 4, and 4 beats 3.
        let p10: Vec<u32> = (100..110).collect();
        let p5: Vec<u32> = (105..110).collect();
        let p4: Vec<u32> = (106..110).collect();
        let p3: Vec<u32> = (107..110).collect();

        // 1. 10-gram corroborated twice with [1, 2, 3]; 5-gram appears more recently with [50, 51, 52].
        let mut d = IndexedSuffixDrafter::new(PLD_RING_CAPACITY);
        d.extend_committed(&p10);
        d.extend_committed(&[11, 12, 13, 900]);
        d.extend_committed(&p10);
        d.extend_committed(&[1, 2, 3, 901]);
        // More recent 5-gram matches ending in [50, 51, 52]
        d.extend_committed(&p5);
        d.extend_committed(&[40, 41, 42, 902]);
        d.extend_committed(&p5);
        d.extend_committed(&[50, 51, 52, 903]);
        // Trailing 10-gram must pick width=10 -> [1, 2, 3]
        d.extend_committed(&p10);
        assert_eq!(d.draft_with_match(3), Some((10, vec![1, 2, 3])));

        // 2. 5-gram beats more recent 4-gram
        let mut d5 = IndexedSuffixDrafter::new(PLD_RING_CAPACITY);
        d5.extend_committed(&p5);
        d5.extend_committed(&[21, 22, 910]);
        d5.extend_committed(&p5);
        d5.extend_committed(&[31, 32, 911]);
        d5.extend_committed(&p4);
        d5.extend_committed(&[41, 42, 912]);
        d5.extend_committed(&p4);
        d5.extend_committed(&[51, 52, 913]);
        d5.extend_committed(&p5);
        assert_eq!(d5.draft_with_match(2), Some((5, vec![31, 32])));

        // 3. 4-gram beats more recent 3-gram
        let mut d4 = IndexedSuffixDrafter::new(PLD_RING_CAPACITY);
        d4.extend_committed(&p4);
        d4.extend_committed(&[61, 62, 920]);
        d4.extend_committed(&p4);
        d4.extend_committed(&[71, 72, 921]);
        d4.extend_committed(&p3);
        d4.extend_committed(&[81, 82, 922]);
        d4.extend_committed(&p3);
        d4.extend_committed(&[91, 92, 923]);
        d4.extend_committed(&p4);
        assert_eq!(d4.draft_with_match(2), Some((4, vec![71, 72])));
    }

    #[test]
    fn indexed_suffix_drafter_ring_wrap_around_evicts_stale_entries() {
        let cap = 32;
        let mut d = IndexedSuffixDrafter::new(cap);
        assert_eq!(d.capacity(), cap);

        // Two occurrences of [10, 20, 30] early in the ring.
        d.extend_committed(&[10, 20, 30, 1, 2, 10, 20, 30, 3, 4]);
        // Fill with enough unique tokens to push the FIRST occurrence out of the 32-slot ring.
        for tok in 1000..1026u32 {
            d.push_committed(tok);
        }
        assert_eq!(d.live_len(), cap);
        assert_eq!(d.total_committed(), 36);
        // Trailing [10, 20, 30]: only 1 prior occurrence remains live (the first was evicted).
        d.extend_committed(&[10, 20, 30]);
        assert!(d.draft(2).is_empty());

        // Now add a fresh live pair of [55, 66, 77] and confirm drafting works post-wrap.
        d.extend_committed(&[55, 66, 77, 8, 9, 55, 66, 77, 11, 12, 55, 66, 77]);
        assert_eq!(d.draft_with_match(2), Some((3, vec![11, 12])));
    }

    #[test]
    fn indexed_suffix_drafter_committed_only_isolation() {
        let mut d = IndexedSuffixDrafter::new(PLD_RING_CAPACITY);
        // Seed one real occurrence of [42, 43, 44].
        d.extend_committed(&[42, 43, 44, 1, 2, 3]);
        let before_committed = d.total_committed();

        // Immutable draft() cannot mutate the index or inject speculative tokens.
        assert!(d.draft(4).is_empty());
        assert_eq!(d.total_committed(), before_committed);

        // Even after a trailing [42, 43, 44], unverified draft tokens never entered the ring.
        d.extend_committed(&[42, 43, 44]);
        assert!(d.draft(4).is_empty());

        // Only once a second verified occurrence is explicitly committed does drafting trigger.
        d.extend_committed(&[4, 5, 6, 42, 43, 44]);
        assert_eq!(d.draft(3), vec![4, 5, 6]);
    }

    #[test]
    fn indexed_suffix_drafter_handles_all_same_token_without_unbounded_walk() {
        let mut d = IndexedSuffixDrafter::new(128);
        for _ in 0..512 {
            d.push_committed(7);
        }
        assert_eq!(d.live_len(), 128);
        let (width, draft) = d.draft_with_match(4).expect("repeated token matches");
        assert_eq!(width, 10);
        // Most recent prior 10-gram ends at `end - 1`, leaving 1 live continuation token.
        assert_eq!(draft, vec![7]);
    }

    #[test]
    fn pld_backoff_scales_exponentially_2_to_256_and_recovers() {
        let mut b = PldBackoff::new();
        assert!(b.should_draft());
        assert_eq!(b.backoff_rounds(), 0);

        let expected = [2, 4, 8, 16, 32, 64, 128, 256, 256];
        for want in expected {
            // Feed a low-yield window (0/4 accepted < 0.15) of warmup_rounds = 2.
            b.observe_active(2, 0, 2, 0.15);
            assert!(b.should_draft(), "still inside warmup window");
            b.observe_active(2, 0, 2, 0.15);
            assert_eq!(b.backoff_rounds(), want);
            assert_eq!(b.skip_remaining(), want);
            assert!(!b.should_draft());

            // Drain skipped rounds until re-probe activates.
            for _ in 0..want {
                assert!(!b.should_draft());
                b.on_skipped_round();
            }
            assert!(b.should_draft());
        }

        // Healthy acceptance window resets backoff immediately to 0.
        b.observe_active(4, 3, 2, 0.15);
        b.observe_active(4, 3, 2, 0.15);
        assert_eq!(b.backoff_rounds(), 0);
        assert_eq!(b.skip_remaining(), 0);
        assert!(b.should_draft());
    }

    #[test]
    fn pld_config_for_rag_honors_ngram_bounds_and_single_corroboration() {
        let cfg = PldConfig::for_rag(4);
        assert_eq!(cfg.min_corroborations, 1);
        let mut d = IndexedSuffixDrafter::with_config(&cfg);
        d.extend_committed(&[10, 20, 30, 99, 10, 20, 30]);
        assert_eq!(d.draft(2), vec![99, 10]);

        let bounded = PldConfig {
            min_ngram: 5,
            max_ngram: 5,
            min_corroborations: 1,
            ..PldConfig::default()
        };
        let mut d2 = IndexedSuffixDrafter::with_config(&bounded);
        d2.extend_committed(&[10, 20, 30, 99, 10, 20, 30]);
        assert!(
            d2.draft(2).is_empty(),
            "3-gram below min_ngram=5 must not draft"
        );
    }
}
