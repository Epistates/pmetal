//! Zero-config Prompt Lookup Decoding (PLD, Saxena 2023).
//!
//! Drafts speculative continuations by matching the trailing n-gram of the
//! current context against earlier occurrences in the prompt and generated
//! tokens, then verifies them in a single batched forward pass on the target
//! model.
//!
//! Because prompt lookup uses pure host-side token matching (zero GPU memory,
//! zero draft model weights), its per-draft cost is negligible, and on
//! retrieval, coding, summarization, or repetitive continuations it often
//! yields 1.5x–3x throughput gains with bit-identical greedy and distribution-
//! exact sampled outputs.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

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

/// Sentinel indicating no prior occurrence in the linked occurrence index.
const NO_POS: u64 = u64::MAX;

use pmetal_cache::kv_cache::{KVCache, MambaCache};
use pmetal_runtime::compat::{Array, Dtype, Exception};
use pmetal_runtime::decode::{DecodeSampler, last_token_logits, prompt_tokens_to_input};
use pmetal_runtime::inline_array::{GenerationStream, WiredLimit};

use crate::dispatcher::DynamicModel;
use crate::generation::{
    GenerationConfig, GenerationOutput, StopReason, run_cached_prefill_chunks_at,
};
use crate::speculative::{AdaptiveDraftBudget, SpeculativeDecodeMetrics};

/// Tuning parameters for [`PromptLookupDrafter`] and [`generate_pld_streaming_with`].
#[derive(Debug, Clone, Copy)]
pub struct PldConfig {
    /// Longest suffix n-gram length to match first.
    pub max_ngram: usize,
    /// Shortest suffix n-gram length to consider.
    pub min_ngram: usize,
    /// Upper bound on draft tokens proposed per verification round.
    pub max_draft_tokens: usize,
    /// Relative draft cost fed into [`AdaptiveDraftBudget`]. Host lookup is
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
}

/// Fraction of 3-grams in `tokens` that repeat at least once (`0.0..=1.0`).
///
/// Code editing, RAG, and multi-turn agent prompts exhibit strong n-gram reuse;
/// creative writing and one-off novel prompts sit near `0.0`.
pub fn prompt_3gram_repetition_score(tokens: &[u32]) -> f32 {
    if tokens.len() < 4 {
        return 0.0;
    }
    let total = tokens.len() - 2;
    let mut seen: HashSet<[u32; 3]> = HashSet::with_capacity(total);
    let mut repeated = 0usize;
    for win in tokens.windows(3) {
        let gram = [win[0], win[1], win[2]];
        if !seen.insert(gram) {
            repeated += 1;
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

/// Bounded ring-buffer **Indexed Verbatim Suffix Drafter**.
///
/// Maintains only **committed** tokens in a fixed-capacity ring buffer
/// (default [`PLD_RING_CAPACITY`] = 8,192) paired with a per-width linked
/// occurrence index over [`PLD_NGRAM_WIDTHS`] (`10 / 5 / 4 / 3`-grams).
/// Drafts are proposed longest-width first only when the matching n-gram is
/// corroborated by at least `min_corroborations` prior live occurrences
/// (default [`PLD_MIN_CORROBORATIONS`] = 2), isolating drafted-but-unverified
/// tokens strictly outside the index.
#[derive(Debug, Clone)]
pub struct IndexedSuffixDrafter {
    capacity: usize,
    min_corroborations: usize,
    ring: Vec<u32>,
    total_written: u64,
    /// Per-width map `ngram_hash -> latest exclusive end position (u64)`.
    heads: [HashMap<u64, u64>; PLD_NGRAM_WIDTHS.len()],
    /// Per-width ring-aligned linked list `prev[w_idx][slot] -> prior exclusive end pos`.
    prev: [Vec<u64>; PLD_NGRAM_WIDTHS.len()],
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

    /// Create a new drafter with explicit ring capacity and corroboration threshold.
    pub fn with_params(capacity: usize, min_corroborations: usize) -> Self {
        let cap = capacity.max(PLD_NGRAM_WIDTHS[0] + 1);
        let prev = std::array::from_fn(|_| vec![NO_POS; cap]);
        let heads = std::array::from_fn(|_| HashMap::new());
        Self {
            capacity: cap,
            min_corroborations: min_corroborations.max(1),
            ring: vec![0; cap],
            total_written: 0,
            heads,
            prev,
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
        let oldest_live = end.saturating_sub(self.capacity as u64);
        let cap_prune_limit = self.capacity.saturating_mul(2);

        for (w_idx, &width) in PLD_NGRAM_WIDTHS.iter().enumerate() {
            if live < width {
                self.prev[w_idx][slot] = NO_POS;
                continue;
            }
            let start = end - width as u64;
            let key = hash_ngram_iter(
                (start..end).map(|p| self.ring[(p % self.capacity as u64) as usize]),
            );
            let prev_end = self.heads[w_idx].insert(key, end).unwrap_or(NO_POS);
            self.prev[w_idx][slot] = prev_end;

            // Keep bucket maps strictly bounded under arbitrarily long streams.
            if self.heads[w_idx].len() > cap_prune_limit {
                let min_live_end = oldest_live + width as u64;
                self.heads[w_idx].retain(|_, &mut head_end| head_end >= min_live_end);
            }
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
        let oldest_live = end.saturating_sub(self.capacity as u64);

        for (w_idx, &width) in PLD_NGRAM_WIDTHS.iter().enumerate() {
            if live <= width {
                continue;
            }
            let suffix_start = end - width as u64;
            let key = hash_ngram_iter((suffix_start..end).map(|p| self.token_at(p)));
            let Some(&(mut occ_end)) = self.heads[w_idx].get(&key) else {
                continue;
            };
            let min_live_end = oldest_live + width as u64;
            let mut best_end: Option<u64> = None;
            let mut matches = 0usize;

            for _ in 0..MAX_CHAIN_WALK {
                if occ_end == NO_POS || occ_end < min_live_end || occ_end > end {
                    break;
                }
                let next_occ = self.prev[w_idx][self.slot(occ_end - 1)];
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
                // Guard against any corrupted/non-monotonic link.
                if next_occ >= occ_end {
                    break;
                }
                occ_end = next_occ;
            }

            if matches >= self.min_corroborations
                && let Some(match_end) = best_end
            {
                let avail = (end - match_end).min(budget as u64) as usize;
                if avail > 0 {
                    let draft: Vec<u32> = (0..avail as u64)
                        .map(|off| self.token_at(match_end + off))
                        .collect();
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

fn read_token_u32(token: &Array) -> Result<u32, Exception> {
    token
        .try_eval()
        .map_err(|e| Exception::custom(format!("PLD sampling: {e}")))?;
    Ok(token.item_u32())
}

fn read_tokens_u32(tokens: &Array) -> Result<Vec<u32>, Exception> {
    let tokens = tokens.as_dtype(Dtype::Uint32.as_i32());
    tokens
        .try_eval()
        .map_err(|e| Exception::custom(format!("PLD block sampling: {e}")))?;
    Ok(tokens.as_slice::<u32>().to_vec())
}

/// Generate tokens using zero-config Prompt Lookup Decoding on `model`.
///
/// Supports `Standard`, `Quantized`, and `TurboQuant` [`KVCache`] modes via
/// [`KVCache::rollback`], optional prefix cache hits (`prefix_hit_len` tokens
/// already present in `cache` / `mamba_cache`), and both greedy and sampled
/// verification through [`DecodeSampler::sample_block`].
#[allow(clippy::too_many_arguments)]
pub fn generate_pld_streaming_with<F>(
    model: &mut DynamicModel,
    cache: &mut KVCache,
    mamba_cache: Option<&mut MambaCache>,
    input_ids: &[u32],
    prefix_hit_len: usize,
    gen_config: &GenerationConfig,
    sampler: DecodeSampler,
    pld_config: &PldConfig,
    on_token: F,
) -> Result<GenerationOutput, Exception>
where
    F: FnMut(u32) -> bool,
{
    generate_pld_streaming_with_prefill_hook(
        model,
        cache,
        mamba_cache,
        input_ids,
        prefix_hit_len,
        gen_config,
        sampler,
        pld_config,
        None,
        on_token,
    )
}

/// Variant of [`generate_pld_streaming_with`] invoking `on_prefill` immediately
/// after prompt prefill completes and before decode begins.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn generate_pld_streaming_with_prefill_hook<F>(
    model: &mut DynamicModel,
    cache: &mut KVCache,
    mut mamba_cache: Option<&mut MambaCache>,
    input_ids: &[u32],
    prefix_hit_len: usize,
    gen_config: &GenerationConfig,
    mut sampler: DecodeSampler,
    pld_config: &PldConfig,
    on_prefill: Option<&mut dyn FnMut(&KVCache, Option<&MambaCache>)>,
    mut on_token: F,
) -> Result<GenerationOutput, Exception>
where
    F: FnMut(u32) -> bool,
{
    if input_ids.is_empty() {
        return Err(Exception::custom("PLD: input prompt is empty"));
    }
    if gen_config.max_new_tokens == 0 {
        return Ok(GenerationOutput::new(
            input_ids.to_vec(),
            0,
            StopReason::Length,
        ));
    }

    let _wired = WiredLimit::max();
    let _stream = GenerationStream::enter();

    // Ensure at least the final prompt token runs through the model so we get
    // logits for predicting the first generated token.
    let mut effective_hit = prefix_hit_len.min(input_ids.len());
    if effective_hit == input_ids.len() {
        if mamba_cache.is_none() && cache.rollback(1) == 1 {
            effective_hit -= 1;
        } else {
            cache.reset();
            if let Some(ref mut mc) = mamba_cache {
                mc.reset();
            }
            effective_hit = 0;
        }
    }

    let prefill_logits = run_cached_prefill_chunks_at(
        &input_ids[effective_hit..],
        effective_hit,
        gen_config.prefill_step_size,
        |chunk_input| {
            model.forward_with_hybrid_cache_last(
                chunk_input,
                None,
                Some(cache),
                mamba_cache.as_deref_mut(),
            )
        },
    )?;

    if let Some(hook) = on_prefill {
        prefill_logits.eval();
        hook(cache, mamba_cache.as_deref());
    }

    let first = read_token_u32(&sampler.sample(&last_token_logits(&prefill_logits)))?;
    let mut tokens = input_ids.to_vec();
    let prompt_len = tokens.len();

    if gen_config.is_stop_token(first) {
        return Ok(GenerationOutput {
            token_ids: tokens,
            num_generated: 0,
            stop_reason: StopReason::StopToken,
            decode_metrics: None,
            speculative_metrics: Some(SpeculativeDecodeMetrics::default()),
            load_time: Duration::ZERO,
            first_step_logits: None,
        });
    }

    tokens.push(first);
    if !on_token(first) {
        return Ok(GenerationOutput {
            token_ids: tokens,
            num_generated: 1,
            stop_reason: StopReason::Interrupted,
            decode_metrics: None,
            speculative_metrics: Some(SpeculativeDecodeMetrics::default()),
            load_time: Duration::ZERO,
            first_step_logits: None,
        });
    }

    if gen_config.max_new_tokens == 1 {
        return Ok(GenerationOutput {
            token_ids: tokens,
            num_generated: 1,
            stop_reason: StopReason::Length,
            decode_metrics: None,
            speculative_metrics: Some(SpeculativeDecodeMetrics::default()),
            load_time: Duration::ZERO,
            first_step_logits: None,
        });
    }

    // Indexed Verbatim Suffix Drafting: bounded 8,192-token committed-only ring
    // buffer with multi-width (10/5/4/3) linked occurrence index and 2-occurrence
    // corroboration, plus exponential backoff (2..=256 rounds) instead of a
    // permanent acceptance-rate cutoff.
    let mut drafter = IndexedSuffixDrafter::default();
    drafter.extend_committed(&tokens);
    let mut backoff = PldBackoff::new();
    let mut adaptive = AdaptiveDraftBudget::new(pld_config.max_draft_tokens, pld_config.draft_cost);
    let prompt_enabled = should_enable_pld_for_prompt(input_ids, pld_config);
    let mut metrics = SpeculativeDecodeMetrics::default();
    let mut stop_reason = StopReason::Length;
    let mut pending = first;

    loop {
        let generated_so_far = tokens.len() - prompt_len;
        if generated_so_far >= gen_config.max_new_tokens {
            break;
        }
        let remaining = gen_config.max_new_tokens - generated_so_far;
        // One verify pass always decides at least `next` beyond `pending`.
        let depth = if prompt_enabled && backoff.should_draft() {
            adaptive.next_depth(remaining.saturating_sub(1))
        } else {
            0
        };
        let drafts = if depth > 0 {
            drafter.draft(depth)
        } else {
            Vec::new()
        };

        let mamba_snapshot = mamba_cache.as_deref().map(MambaCache::snapshot);
        let mut block = Vec::with_capacity(drafts.len() + 1);
        block.push(pending);
        block.extend_from_slice(&drafts);

        let verify_logits = model.forward_with_hybrid_cache(
            &prompt_tokens_to_input(&block),
            None,
            Some(cache),
            mamba_cache.as_deref_mut(),
        )?;
        let vocab = verify_logits.dim(-1);
        let logits_2d = verify_logits.reshape(&[block.len() as i32, vocab]);

        let mut verify_sampler = sampler.fork();
        let sampled_arr = verify_sampler.sample_block(&logits_2d);
        let sampled = read_tokens_u32(&sampled_arr)?;

        let accepted = drafts
            .iter()
            .zip(sampled.iter())
            .take_while(|(d, s)| d == s)
            .count();
        let next = sampled[accepted];
        let kept = accepted + 1;
        let rejected = block.len() - kept;

        if !drafts.is_empty() {
            metrics.record_verify_step(drafts.len(), accepted);
            adaptive.observe(drafts.len(), accepted);
            if pld_config.auto_gate {
                backoff.observe_active(
                    drafts.len(),
                    accepted,
                    pld_config.warmup_rounds,
                    pld_config.min_acceptance_rate,
                );
            }
        } else if depth == 0 {
            adaptive.observe(0, 0);
            if prompt_enabled && !backoff.should_draft() {
                backoff.on_skipped_round();
            }
        }

        if rejected > 0 {
            if let (Some(snap), Some(mc)) = (mamba_snapshot, mamba_cache.as_deref_mut()) {
                for (layer_idx, entry_snap) in snap.iter().enumerate() {
                    if let Some(entry) = mc.get_mut(layer_idx) {
                        entry.restore(entry_snap);
                    }
                }
                let removed = cache.rollback(block.len());
                if removed != block.len() {
                    return Err(Exception::custom(format!(
                        "PLD hybrid rollback expected {} tokens, got {removed}",
                        block.len()
                    )));
                }
                let _ = model.forward_with_hybrid_cache_last(
                    &prompt_tokens_to_input(&block[..kept]),
                    None,
                    Some(cache),
                    Some(mc),
                )?;
            } else {
                let removed = cache.rollback(rejected);
                if removed != rejected {
                    return Err(Exception::custom(format!(
                        "PLD rollback expected {rejected} tokens, got {removed}"
                    )));
                }
            }
        }

        // Advance the live sampler across every verified position kept.
        sampler.commit(&sampled[..=accepted]);

        // Only committed (verified & accepted) tokens enter the suffix index;
        // rejected drafts remain strictly isolated outside `drafter`.
        let mut finished = false;
        for &tok in &drafts[..accepted] {
            if gen_config.is_stop_token(tok) {
                stop_reason = StopReason::StopToken;
                finished = true;
                break;
            }
            tokens.push(tok);
            drafter.push_committed(tok);
            metrics.emitted_draft_tokens += 1;
            if !on_token(tok) {
                stop_reason = StopReason::Interrupted;
                finished = true;
                break;
            }
            if tokens.len() - prompt_len >= gen_config.max_new_tokens {
                stop_reason = StopReason::Length;
                finished = true;
                break;
            }
        }
        if finished {
            break;
        }

        if gen_config.is_stop_token(next) {
            stop_reason = StopReason::StopToken;
            break;
        }
        if !drafts.is_empty() {
            if accepted == drafts.len() {
                metrics.bonus_tokens += 1;
            } else {
                metrics.correction_tokens += 1;
            }
        }
        tokens.push(next);
        drafter.push_committed(next);
        if !on_token(next) {
            stop_reason = StopReason::Interrupted;
            break;
        }
        pending = next;
    }

    Ok(GenerationOutput {
        num_generated: tokens.len() - prompt_len,
        token_ids: tokens,
        stop_reason,
        decode_metrics: None,
        speculative_metrics: Some(metrics),
        load_time: Duration::ZERO,
        first_step_logits: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::llama::{LlamaConfig, LlamaForCausalLM};
    use crate::generation::generate_cached_async_streaming;
    use pmetal_cache::kv_cache::CacheMode;
    use serial_test::serial;

    fn tiny_llama() -> DynamicModel {
        DynamicModel::Llama(
            LlamaForCausalLM::new(LlamaConfig {
                vocab_size: 64,
                hidden_size: 32,
                intermediate_size: 64,
                num_hidden_layers: 2,
                num_attention_heads: 2,
                num_key_value_heads: Some(2),
                head_dim: Some(16),
                max_position_embeddings: 256,
                ..Default::default()
            })
            .unwrap(),
        )
    }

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
    #[serial]
    fn pld_matches_plain_greedy_across_standard_and_quantized_caches() {
        let mut model = tiny_llama();
        let prompt = vec![1u32, 2, 3, 4, 5, 1, 2, 3, 4];
        let mut cfg = GenerationConfig::greedy(16);
        cfg.prefill_step_size = 0;

        let mut plain_cache = model.create_cache(64);
        let mut plain_tokens = Vec::new();
        let plain_out = generate_cached_async_streaming(
            |input, cache| model.forward_with_hybrid_cache_last(input, None, Some(cache), None),
            &prompt,
            cfg.clone(),
            &mut plain_cache,
            |tok| {
                plain_tokens.push(tok);
                true
            },
        )
        .unwrap();

        for mode in [
            CacheMode::Standard,
            CacheMode::Quantized {
                bits: 8,
                group_size: 16,
            },
        ] {
            let mut pld_cache = model.create_cache_with_mode(64, mode);
            let mut pld_tokens = Vec::new();
            let sampler = cfg.sampler(&prompt);
            let pld_out = generate_pld_streaming_with(
                &mut model,
                &mut pld_cache,
                None,
                &prompt,
                0,
                &cfg,
                sampler,
                &PldConfig::default(),
                |tok| {
                    pld_tokens.push(tok);
                    true
                },
            )
            .unwrap();
            assert_eq!(pld_tokens, plain_tokens, "mode={mode:?}");
            assert_eq!(pld_out.token_ids, plain_out.token_ids, "mode={mode:?}");
        }
    }

    #[test]
    #[serial]
    fn pld_supports_non_zero_prefix_cache_hit() {
        let mut model = tiny_llama();
        let prompt = vec![3u32, 7, 11, 13, 17, 19, 23];
        let mut cfg = GenerationConfig::greedy(8);
        cfg.prefill_step_size = 0;

        let mut ref_cache = model.create_cache(64);
        let mut ref_tokens = Vec::new();
        let ref_out = generate_cached_async_streaming(
            |input, cache| model.forward_with_hybrid_cache_last(input, None, Some(cache), None),
            &prompt,
            cfg.clone(),
            &mut ref_cache,
            |tok| {
                ref_tokens.push(tok);
                true
            },
        )
        .unwrap();
        assert_eq!(ref_out.token_ids[prompt.len()..], ref_tokens[..]);

        // Pre-populate KV cache with the first 4 tokens, then run PLD from offset 4.
        let mut hit_cache = model.create_cache(64);
        let prefix_arr = prompt_tokens_to_input(&prompt[..4]);
        let prefill_logits = model
            .forward_with_hybrid_cache_last(&prefix_arr, None, Some(&mut hit_cache), None)
            .unwrap();
        assert_eq!(prefill_logits.dim(0), 1);

        let mut pld_tokens = Vec::new();
        let sampler = cfg.sampler(&prompt);
        let pld_out = generate_pld_streaming_with(
            &mut model,
            &mut hit_cache,
            None,
            &prompt,
            4,
            &cfg,
            sampler,
            &PldConfig::default(),
            |tok| {
                pld_tokens.push(tok);
                true
            },
        )
        .unwrap();

        assert_eq!(pld_tokens, ref_tokens);
        assert_eq!(pld_out.token_ids, ref_out.token_ids);
        assert_eq!(pld_out.num_generated, ref_out.num_generated);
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
}
