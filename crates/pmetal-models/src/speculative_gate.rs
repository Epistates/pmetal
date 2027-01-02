//! Adaptive cost/value speculative gate and confidence-binned trimming, plus
//! re-exports for [`AdaptiveDraftVocab`].

#[path = "draft_vocab.rs"]
mod draft_vocab;
pub use draft_vocab::{
    AdaptiveDraftVocab, DEFAULT_DRAFT_VOCAB_TOP_N, DRAFT_VOCAB_HALVING_INTERVAL, DraftVocabError,
};

use std::collections::{BTreeMap, HashMap};

/// Default Gumbel pruning sigma for stochastic draft tree selection.
pub const DEFAULT_TREE_PRUNE_SIGMA: f32 = 1.5;

/// Target draft noise scale enforcing noise-free greedy draft trees:
///
/// A target sampling `argmax(l / T + G) = argmax(l + T * G)` adds Gumbel noise
/// scaled by `T`. A greedy target (`!do_sample || temperature <= 0.0`) adds
/// strictly `0.0` noise so greedy draft trees are 100% noise-free and deterministic.
#[inline]
#[must_use]
pub fn draft_tree_noise_scale(do_sample: bool, temperature: f32) -> f32 {
    if !do_sample || !temperature.is_finite() || temperature <= 0.0 {
        0.0
    } else {
        temperature
    }
}

/// Validate a draft tree noise scale (`>= 0.0 && is_finite()`, explicitly accepting `0.0`
/// for noise-free greedy draft trees).
#[inline]
#[must_use]
pub fn validate_tree_noise_scale(noise_scale: f32) -> bool {
    noise_scale >= 0.0 && noise_scale.is_finite()
}

/// Counter-derived SplitMix64 mixing step for deterministic per-(seed, pos, token) RNG.
#[inline]
fn splitmix64_mix(seed: u64, position: u64, token_id: u32) -> u64 {
    let mut z = seed
        .wrapping_add(position.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(u64::from(token_id).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic 24-bit uniform Gumbel(0, 1) noise generator:
///
/// Maps top 24 random bits to `(u24 + 0.5) / 2^24` strictly inside `(0, 1)` so
/// `-ln(-ln(u))` is always finite and never yields `-inf` or `NaN`.
#[inline]
#[must_use]
pub fn target_gumbel_noise(seed: u64, depth_pos: u64, token_id: u32) -> f32 {
    let bits = splitmix64_mix(seed, depth_pos, token_id);
    let u24 = (bits >> 40) as u32; // [0, 2^24 - 1]
    let u = (u24 as f32 + 0.5) * (1.0f32 / 16_777_216.0f32);
    -(-u.ln()).ln()
}

/// Noise policy governing draft-tree candidate scoring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftTreeNoisePolicy {
    /// Raw temperature noise scale (`0.0` for greedy, `> 0.0` for stochastic).
    pub noise_scale: f32,
    /// Optional divisor `sigma > 0` tempering tree-selection noise (`Some(1.5)` default).
    pub prune_sigma: Option<f32>,
}

impl DraftTreeNoisePolicy {
    /// Strictly noise-free policy for greedy targets.
    pub const GREEDY: Self = Self {
        noise_scale: 0.0,
        prune_sigma: Some(DEFAULT_TREE_PRUNE_SIGMA),
    };

    /// Derive the exact noise policy for a target sampling configuration.
    #[must_use]
    pub fn for_sampling(do_sample: bool, temperature: f32, prune_sigma: Option<f32>) -> Self {
        let scale = draft_tree_noise_scale(do_sample, temperature);
        let sigma = prune_sigma.filter(|s| *s > 0.0 && s.is_finite());
        Self {
            noise_scale: scale,
            prune_sigma: sigma,
        }
    }

    /// Whether this policy injects strictly zero noise (greedy draft trees).
    #[inline]
    #[must_use]
    pub fn is_noise_free(&self) -> bool {
        self.noise_scale == 0.0
    }

    /// Effective multiplier applied to `target_gumbel_noise`.
    #[inline]
    #[must_use]
    pub fn effective_scale(&self) -> f32 {
        if self.noise_scale == 0.0 {
            return 0.0;
        }
        match self.prune_sigma {
            Some(sigma) if sigma > 0.0 && sigma.is_finite() => self.noise_scale / sigma,
            _ => self.noise_scale,
        }
    }

    /// Score candidate `(token_id, logit)` for draft-tree ranking.
    ///
    /// Returns `logit` verbatim when `is_noise_free()` is true.
    #[inline]
    #[must_use]
    pub fn score_candidate(&self, logit: f32, seed: u64, depth_pos: u64, token_id: u32) -> f32 {
        let eff = self.effective_scale();
        if eff == 0.0 {
            logit
        } else {
            logit + eff * target_gumbel_noise(seed, depth_pos, token_id)
        }
    }

    /// Apply this noise policy in-place across a logits row.
    /// No-op when `is_noise_free()` is true (greedy target).
    pub fn apply_to_logits_row(&self, logits: &mut [f32], seed: u64, depth_pos: u64) {
        let eff = self.effective_scale();
        if eff == 0.0 {
            return;
        }
        for (tok, val) in logits.iter_mut().enumerate() {
            *val += eff * target_gumbel_noise(seed, depth_pos, tok as u32);
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// DSpark Folded INT8 Markov Head & Zero-Overhead Online Markov / N-Gram Fusion
// ────────────────────────────────────────────────────────────────────────────

/// Precomputed folded per-row symmetric INT8 Markov head (`lm_head @ hidden_out`),
/// quantized via two-pass per-row symmetric scaling.
///
/// Stores `fold_w_i8[vocab, rank]` with per-row `fold_scale[vocab]` and
/// `fold_bias[vocab]` so each sequential Markov step computes:
/// `score[v] = base_logits[v] + fold_bias[v] + fold_scale[v] * dot(fold_w_i8[v], latent)`
/// with 4× smaller weight bandwidth than FP32 and zero per-step allocations.
#[derive(Debug, Clone)]
pub struct FoldedInt8MarkovHead {
    vocab: usize,
    rank: usize,
    fold_w_i8: Vec<i8>,
    fold_scale: Vec<f32>,
    fold_bias: Vec<f32>,
}

impl FoldedInt8MarkovHead {
    /// Quantize pre-multiplied FP32 folded weights `[vocab, rank]` and `bias[vocab]`
    /// into symmetric per-row INT8 (`scale = amax / 127.0`, clamping to `[-127, 127]`).
    pub fn from_f32_weights(
        vocab: usize,
        rank: usize,
        folded_w_f32: &[f32],
        folded_bias: &[f32],
    ) -> Result<Self, String> {
        if vocab == 0 || rank == 0 {
            return Err("FoldedInt8MarkovHead requires non-zero vocab and rank".to_string());
        }
        let expected = vocab
            .checked_mul(rank)
            .ok_or_else(|| "FoldedInt8MarkovHead shape overflow".to_string())?;
        if folded_w_f32.len() != expected {
            return Err(format!(
                "folded_w_f32 length {} != vocab*rank ({expected})",
                folded_w_f32.len()
            ));
        }
        if folded_bias.len() != vocab {
            return Err(format!(
                "folded_bias length {} != vocab ({vocab})",
                folded_bias.len()
            ));
        }

        let mut fold_w_i8 = vec![0i8; expected];
        let mut fold_scale = vec![1.0f32; vocab];

        for v in 0..vocab {
            let row = &folded_w_f32[v * rank..(v + 1) * rank];
            let mut amax = 0.0f32;
            for &x in row {
                let a = x.abs();
                if a > amax {
                    amax = a;
                }
            }
            let (scale, inv_scale) = if amax > 0.0 {
                (amax / 127.0, 127.0 / amax)
            } else {
                (1.0, 0.0)
            };
            fold_scale[v] = scale;
            let dst = &mut fold_w_i8[v * rank..(v + 1) * rank];
            for (d, &x) in dst.iter_mut().zip(row) {
                *d = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
            }
        }

        Ok(Self {
            vocab,
            rank,
            fold_w_i8,
            fold_scale,
            fold_bias: folded_bias.to_vec(),
        })
    }

    /// Vocabulary width.
    #[inline]
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Markov latent rank.
    #[inline]
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Memory footprint of quantized weights, scales, and biases in bytes.
    #[inline]
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.fold_w_i8.len()
            + self.fold_scale.len() * std::mem::size_of::<f32>()
            + self.fold_bias.len() * std::mem::size_of::<f32>()
    }

    /// Compute `out[v] = base_logits[v] + fold_bias[v] + fold_scale[v] * dot(fold_w_i8[v], latent)`
    /// into caller-provided scratch `out` (zero heap allocation).
    pub fn score_latent_into(
        &self,
        latent: &[f32],
        base_logits: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if latent.len() != self.rank {
            return Err(format!("latent len {} != rank {}", latent.len(), self.rank));
        }
        if base_logits.len() < self.vocab || out.len() < self.vocab {
            return Err(format!(
                "base_logits/out len must be >= vocab {}",
                self.vocab
            ));
        }
        let rank = self.rank;
        let chunks4 = rank / 4;
        for v in 0..self.vocab {
            let w_row = &self.fold_w_i8[v * rank..(v + 1) * rank];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            for c in 0..chunks4 {
                let i = c * 4;
                acc0 += f32::from(w_row[i]) * latent[i];
                acc1 += f32::from(w_row[i + 1]) * latent[i + 1];
                acc2 += f32::from(w_row[i + 2]) * latent[i + 2];
                acc3 += f32::from(w_row[i + 3]) * latent[i + 3];
            }
            let mut dot = (acc0 + acc1) + (acc2 + acc3);
            for i in (chunks4 * 4)..rank {
                dot += f32::from(w_row[i]) * latent[i];
            }
            out[v] = base_logits[v] + self.fold_bias[v] + self.fold_scale[v] * dot;
        }
        Ok(())
    }

    /// Zero-allocation argmax over `base_logits + folded_int8_markov(latent)`.
    pub fn argmax_with_base(
        &self,
        latent: &[f32],
        base_logits: &[f32],
    ) -> Result<(u32, f32), String> {
        if latent.len() != self.rank {
            return Err(format!("latent len {} != rank {}", latent.len(), self.rank));
        }
        if base_logits.len() < self.vocab {
            return Err(format!(
                "base_logits len {} < vocab {}",
                base_logits.len(),
                self.vocab
            ));
        }
        let rank = self.rank;
        let chunks4 = rank / 4;
        let mut best_tok = 0u32;
        let mut best_score = f32::NEG_INFINITY;
        for v in 0..self.vocab {
            let w_row = &self.fold_w_i8[v * rank..(v + 1) * rank];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            for c in 0..chunks4 {
                let i = c * 4;
                acc0 += f32::from(w_row[i]) * latent[i];
                acc1 += f32::from(w_row[i + 1]) * latent[i + 1];
                acc2 += f32::from(w_row[i + 2]) * latent[i + 2];
                acc3 += f32::from(w_row[i + 3]) * latent[i + 3];
            }
            let mut dot = (acc0 + acc1) + (acc2 + acc3);
            for i in (chunks4 * 4)..rank {
                dot += f32::from(w_row[i]) * latent[i];
            }
            let score = base_logits[v] + self.fold_bias[v] + self.fold_scale[v] * dot;
            if score > best_score {
                best_score = score;
                best_tok = v as u32;
            }
        }
        Ok((best_tok, best_score))
    }
}

/// Compact quantized transition bucket for one Markov state.
#[derive(Debug, Clone)]
struct QuantizedStateRow {
    /// `(next_token, raw_count, folded_i8_log_odds)` sorted by descending count.
    entries: Vec<(u32, u16, i8)>,
    total_count: u32,
    scale: f32,
}

impl QuantizedStateRow {
    const MAX_FANOUT: usize = 8;

    fn new() -> Self {
        Self {
            entries: Vec::new(),
            total_count: 0,
            scale: 1.0,
        }
    }

    fn record(&mut self, next_tok: u32) {
        self.total_count = self.total_count.saturating_add(1);
        if let Some(slot) = self.entries.iter_mut().find(|(t, _, _)| *t == next_tok) {
            slot.1 = slot.1.saturating_add(1);
        } else if self.entries.len() < Self::MAX_FANOUT {
            self.entries.push((next_tok, 1, 0));
        } else if let Some(min_slot) = self.entries.iter_mut().min_by_key(|(_, c, _)| *c) {
            if min_slot.1 <= 1 {
                *min_slot = (next_tok, 1, 0);
            }
        }
        self.requantize();
    }

    fn requantize(&mut self) {
        self.entries
            .sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let total = self.total_count.max(1) as f32;
        let mut raw_scores = [0.0f32; Self::MAX_FANOUT];
        let mut amax = 0.0f32;
        for (i, &(_, count, _)) in self.entries.iter().enumerate() {
            // Smoothed empirical log-probability bonus relative to uniform prior.
            let p = (f32::from(count) + 0.5) / (total + 1.0);
            let score = (p / (1.0 - p).max(1e-3)).ln().max(0.0);
            raw_scores[i] = score;
            if score > amax {
                amax = score;
            }
        }
        let (scale, inv) = if amax > 0.0 {
            (amax / 127.0, 127.0 / amax)
        } else {
            (1.0, 0.0)
        };
        self.scale = scale;
        for (i, slot) in self.entries.iter_mut().enumerate() {
            slot.2 = (raw_scores[i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }

    fn top_transitions(&self, top_k: usize) -> Vec<(u32, f32, f32)> {
        let total = self.total_count.max(1) as f32;
        self.entries
            .iter()
            .take(top_k)
            .map(|&(tok, count, q)| {
                let bias = f32::from(q) * self.scale;
                let prob = (f32::from(count) / total).clamp(0.0, 1.0);
                (tok, bias, prob)
            })
            .collect()
    }
}

/// Ultra-low-latency zero-weight folded INT8 Markov + n-gram drafter.
///
/// Observes the prompt and accepted token stream incrementally in O(1),
/// quantizes bigram/trigram transitions into compact `i8` rows, and:
/// - Proposes continuation chains directly (zero GPU dispatch overhead)
/// - Fuses with DFlash / DFlash2 / DSpark draft proposals to build noise-free
///   multi-branch candidate trees for `crate::ddtree::compile_tree`!
#[derive(Debug, Clone)]
pub struct OnlineMarkovNgramDrafter {
    max_ngram: usize,
    max_states: usize,
    bigram: HashMap<u32, QuantizedStateRow>,
    trigram: HashMap<(u32, u32), QuantizedStateRow>,
    history: Vec<u32>,
}

impl Default for OnlineMarkovNgramDrafter {
    fn default() -> Self {
        Self::new(4, 4096)
    }
}

impl OnlineMarkovNgramDrafter {
    /// Create a fresh online folded INT8 Markov + n-gram drafter.
    #[must_use]
    pub fn new(max_ngram: usize, max_states: usize) -> Self {
        Self {
            max_ngram: max_ngram.clamp(2, 8),
            max_states: max_states.max(64),
            bigram: HashMap::new(),
            trigram: HashMap::new(),
            history: Vec::new(),
        }
    }

    /// Clear all learned transitions and history for a fresh sequence.
    pub fn clear(&mut self) {
        self.bigram.clear();
        self.trigram.clear();
        self.history.clear();
    }

    /// Ingest newly observed prompt or accepted target tokens into the folded INT8 tables.
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            let n = self.history.len();
            if n >= 1 {
                let prev = self.history[n - 1];
                if self.bigram.contains_key(&prev) || self.bigram.len() < self.max_states {
                    self.bigram
                        .entry(prev)
                        .or_insert_with(QuantizedStateRow::new)
                        .record(tok);
                }
            }
            if n >= 2 {
                let key = (self.history[n - 2], self.history[n - 1]);
                if self.trigram.contains_key(&key) || self.trigram.len() < self.max_states {
                    self.trigram
                        .entry(key)
                        .or_insert_with(QuantizedStateRow::new)
                        .record(tok);
                }
            }
            self.history.push(tok);
        }
    }

    /// Query top-`k` folded INT8 Markov `(next_token, log_bias, probability)` transitions
    /// preferring exact trigram state `(prev2, prev1)` with bigram backoff on `prev1`.
    #[must_use]
    pub fn next_transitions(
        &self,
        prev2: Option<u32>,
        prev1: u32,
        top_k: usize,
    ) -> Vec<(u32, f32, f32)> {
        if top_k == 0 {
            return Vec::new();
        }
        if let Some(p2) = prev2
            && let Some(row) = self.trigram.get(&(p2, prev1))
            && row.total_count >= 1
        {
            return row.top_transitions(top_k);
        }
        self.bigram
            .get(&prev1)
            .map(|r| r.top_transitions(top_k))
            .unwrap_or_default()
    }

    /// Longest suffix n-gram continuation match over observed `history` (most recent match wins).
    fn match_suffix_ngram(&self, context: &[u32], max_tokens: usize) -> Option<Vec<u32>> {
        if context.len() < 2 || self.history.len() < 3 || max_tokens == 0 {
            return None;
        }
        let max_n = self.max_ngram.min(context.len());
        for n in (2..=max_n).rev() {
            let needle = &context[context.len() - n..];
            // Search backwards for the most recent exact occurrence strictly before the tail.
            let search_end = self.history.len().saturating_sub(n + 1);
            for pos in (0..search_end).rev() {
                if &self.history[pos..pos + n] == needle {
                    let start = pos + n;
                    let end = (start + max_tokens).min(self.history.len());
                    if start < end {
                        return Some(self.history[start..end].to_vec());
                    }
                }
            }
        }
        None
    }

    /// Propose up to `max_tokens` continuation tokens plus calibrated per-token
    /// confidence scores in `[0, 1]`, combining exact suffix n-gram matches with
    /// folded INT8 Markov continuation backoff.
    #[must_use]
    pub fn propose_chain(&self, context: &[u32], max_tokens: usize) -> (Vec<u32>, Vec<f32>) {
        if context.is_empty() || max_tokens == 0 {
            return (Vec::new(), Vec::new());
        }
        if let Some(matched) = self.match_suffix_ngram(context, max_tokens) {
            let confs: Vec<f32> = matched
                .iter()
                .enumerate()
                .map(|(i, _)| (0.90 - 0.05 * i as f32).clamp(0.45, 0.95))
                .collect();
            return (matched, confs);
        }

        let mut tokens = Vec::with_capacity(max_tokens);
        let mut confs = Vec::with_capacity(max_tokens);
        let mut prev2 = (context.len() >= 2).then(|| context[context.len() - 2]);
        let mut prev1 = context[context.len() - 1];
        for _ in 0..max_tokens {
            let cands = self.next_transitions(prev2, prev1, 1);
            let Some(&(tok, _bias, prob)) = cands.first() else {
                break;
            };
            if prob < 0.25 {
                break;
            }
            tokens.push(tok);
            confs.push(prob.clamp(0.25, 0.95));
            prev2 = Some(prev1);
            prev1 = tok;
        }
        (tokens, confs)
    }

    /// Fuse folded INT8 Markov transition biases into a single draft logits row
    /// and apply `noise_policy` (strictly zero noise when `noise_policy.is_noise_free()`).
    #[allow(clippy::too_many_arguments)]
    pub fn fuse_logits_row(
        &self,
        prev2: Option<u32>,
        prev1: u32,
        logits: &mut [f32],
        boost: f32,
        noise_policy: &DraftTreeNoisePolicy,
        seed: u64,
        depth_pos: u64,
    ) {
        if boost.is_finite() && boost > 0.0 {
            for (tok, bias, _prob) in self.next_transitions(prev2, prev1, 8) {
                if let Some(slot) = logits.get_mut(tok as usize) {
                    *slot += boost * bias;
                }
            }
        }
        noise_policy.apply_to_logits_row(logits, seed, depth_pos);
    }

    /// Fuse a linear DFlash2 / DSpark / MTP draft chain `linear_draft` with folded
    /// INT8 Markov sibling continuations to build a budget-bounded [`crate::ddtree::TreeBuildResult`].
    ///
    /// - The primary spine (`linear_draft[0..k]`) always occupies the leading depth chain.
    /// - Remaining `budget - spine_len` slots attach top-ranked folded INT8 Markov
    ///   siblings at each depth (ranked with `noise_policy`, strictly noise-free when greedy!).
    /// - Compatible directly with [`crate::ddtree::compile_tree`] and
    ///   [`crate::ddtree::follow_verified_tree`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn build_fused_markov_tree(
        &self,
        prev_before_anchor: Option<u32>,
        anchor: u32,
        linear_draft: &[u32],
        budget: usize,
        noise_policy: &DraftTreeNoisePolicy,
        seed: u64,
        root_pos: u64,
    ) -> crate::ddtree::TreeBuildResult {
        if budget == 0 || linear_draft.is_empty() {
            return crate::ddtree::TreeBuildResult {
                node_token_ids: Vec::new(),
                node_depths: Vec::new(),
                parents: vec![-1],
                child_maps: vec![BTreeMap::new()],
                visibility: vec![vec![true]],
            };
        }

        let spine_len = linear_draft.len().min(budget);
        let mut node_token_ids = Vec::with_capacity(budget);
        let mut node_depths = Vec::with_capacity(budget);
        let mut parents = Vec::with_capacity(budget + 1);
        parents.push(-1);
        let mut child_maps: Vec<BTreeMap<i32, usize>> = Vec::with_capacity(budget + 1);
        child_maps.push(BTreeMap::new());

        // 1. Insert the primary spine: root (0) -> 1 -> 2 -> ... -> spine_len.
        for (idx, &tok) in linear_draft.iter().take(spine_len).enumerate() {
            let node_idx = idx + 1;
            let parent = idx;
            node_token_ids.push(tok as i32);
            node_depths.push(node_idx as i32);
            parents.push(parent as i32);
            child_maps.push(BTreeMap::new());
            child_maps[parent].insert(tok as i32, node_idx);
        }

        // 2. Attach top folded INT8 Markov sibling branches along the spine up to `budget`.
        if node_token_ids.len() < budget {
            let mut candidates: Vec<(f32, usize, i32, u32)> = Vec::new();
            for depth_idx in 0..spine_len {
                let parent = depth_idx; // 0 = root (anchor), 1 = linear_draft[0], ...
                let (p2, p1) = match depth_idx {
                    0 => (prev_before_anchor, anchor),
                    1 => (Some(anchor), linear_draft[0]),
                    d => (Some(linear_draft[d - 2]), linear_draft[d - 1]),
                };
                for (sib_tok, bias, prob) in self.next_transitions(p2, p1, 4) {
                    if child_maps[parent].contains_key(&(sib_tok as i32)) {
                        continue;
                    }
                    let base_score = bias + prob.max(1e-4).ln() - 0.15 * depth_idx as f32;
                    let ranked = noise_policy.score_candidate(
                        base_score,
                        seed,
                        root_pos.saturating_add(depth_idx as u64),
                        sib_tok,
                    );
                    candidates.push((ranked, parent, (depth_idx + 1) as i32, sib_tok));
                }
            }
            // Deterministic descending score, ties broken by (depth, token_id).
            candidates.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| a.3.cmp(&b.3))
            });

            for (_score, parent, depth, tok) in candidates {
                if node_token_ids.len() >= budget {
                    break;
                }
                if child_maps[parent].contains_key(&(tok as i32)) {
                    continue;
                }
                let node_idx = node_token_ids.len() + 1;
                node_token_ids.push(tok as i32);
                node_depths.push(depth);
                parents.push(parent as i32);
                child_maps.push(BTreeMap::new());
                child_maps[parent].insert(tok as i32, node_idx);
            }
        }

        let total = node_token_ids.len() + 1;
        let mut visibility = vec![vec![false; total]; total];
        visibility[0][0] = true;
        for i in 1..total {
            let parent = parents[i] as usize;
            let (head, tail) = visibility.split_at_mut(i);
            tail[0][..i].copy_from_slice(&head[parent][..i]);
            visibility[i][i] = true;
        }

        crate::ddtree::TreeBuildResult {
            node_token_ids,
            node_depths,
            parents,
            child_maps,
            visibility,
        }
    }
}

/// Maximum draft positions tracked by [`AdaptiveSpecGate`].
pub const SPEC_MAX_DRAFTS: usize = 8;
/// Default probe cadence (in picks) to explore one draft deeper than the optimum.
pub const SPEC_PROBE: u64 = 16;
/// Faster probe cadence while the deeper verify row count has fewer than 3 samples.
pub const SPEC_PROBE_NEW: u64 = 4;
/// Maximum consecutive multi-row forwards before forcing a plain 1-row step to refresh `T(1)`.
pub const SPEC_REFRESH: u64 = 64;
/// Prior marginal cost per extra verify row (relative to a 1-row decode step).
pub const SPEC_RHO0: f64 = 0.5;
/// EMA memory (in verifies) for per-position acceptance probabilities.
pub const SPEC_ACC_W: f64 = 16.0;
/// EMA memory (in forwards) for forward timing and `rho`.
pub const SPEC_T_W: f64 = 8.0;
/// Number of confidence calibration bins spanning `[0.0, 1.0]`.
pub const SPEC_PBINS: usize = 10;
/// EMA memory (in judged drafts) for each confidence bin.
pub const SPEC_P_W: f64 = 64.0;

/// Draft proposal source tracked independently by [`AdaptiveSpecGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum SpecSource {
    /// Model's MTP / DFlash / DSpark draft head.
    Mtp = 0,
    /// Context prompt-lookup n-gram drafter.
    Lookup = 1,
}

impl SpecSource {
    const COUNT: usize = 2;

    #[inline]
    const fn idx(self) -> usize {
        self as usize
    }
}

#[inline]
fn ema_update(x: &mut f64, w: &mut f64, value: f64, memory: f64) {
    if *w < memory {
        *w += 1.0;
    }
    *x += (value - *x) / *w;
}

/// Map a draft confidence estimate `p` in `[0, 1]` to bin `0..SPEC_PBINS`.
/// NaN and negative values clamp to `0`; values `>= 1.0` clamp to `SPEC_PBINS - 1`.
#[inline]
pub fn confidence_bin(p: f32) -> usize {
    if p.is_nan() || p < 0.0 {
        return 0;
    }
    let b = (p * SPEC_PBINS as f32) as usize;
    b.min(SPEC_PBINS - 1)
}

/// Cost/value adaptive speculative gate.
#[derive(Debug, Clone)]
pub struct AdaptiveSpecGate {
    acc: [[f64; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
    acc_w: [[f64; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
    t: [f64; SPEC_MAX_DRAFTS + 2],
    t_w: [f64; SPEC_MAX_DRAFTS + 2],
    rho: f64,
    rho_w: f64,
    d: [f64; SpecSource::COUNT],
    d_w: [f64; SpecSource::COUNT],
    picks: [u64; SpecSource::COUNT],
    since_plain: u64,
    enabled: bool,
    pb: [[f64; SPEC_PBINS]; SpecSource::COUNT],
    pb_w: [[f64; SPEC_PBINS]; SpecSource::COUNT],
    prop: [[u64; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
    hit: [[u64; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
    verifies: [u64; SpecSource::COUNT],
    probes: [u64; SpecSource::COUNT],
    declined: [u64; SpecSource::COUNT],
}

impl Default for AdaptiveSpecGate {
    fn default() -> Self {
        Self::new(true)
    }
}

impl AdaptiveSpecGate {
    /// Create a gate (`enabled = false` drafts every proposal in full).
    pub fn new(enabled: bool) -> Self {
        let mut acc = [[0.5; SPEC_MAX_DRAFTS]; SpecSource::COUNT];
        for (j, slot) in acc[SpecSource::Mtp.idx()].iter_mut().enumerate() {
            *slot = match j {
                0 => 0.8,
                1 => 0.6,
                _ => 0.5,
            };
        }
        let mut pb = [[0.0; SPEC_PBINS]; SpecSource::COUNT];
        for row in &mut pb {
            for (b, slot) in row.iter_mut().enumerate() {
                *slot = (b as f64 + 0.5) / SPEC_PBINS as f64;
            }
        }
        Self {
            acc,
            acc_w: [[2.0; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
            t: [0.0; SPEC_MAX_DRAFTS + 2],
            t_w: [0.0; SPEC_MAX_DRAFTS + 2],
            rho: SPEC_RHO0,
            rho_w: 1.0,
            d: [0.0; SpecSource::COUNT],
            d_w: [0.0; SpecSource::COUNT],
            picks: [0; SpecSource::COUNT],
            since_plain: 0,
            enabled,
            pb,
            pb_w: [[2.0; SPEC_PBINS]; SpecSource::COUNT],
            prop: [[0; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
            hit: [[0; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
            verifies: [0; SpecSource::COUNT],
            probes: [0; SpecSource::COUNT],
            declined: [0; SpecSource::COUNT],
        }
    }

    /// Whether adaptive gating is active.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Number of consecutive multi-row forwards since the last plain step.
    pub fn since_plain(&self) -> u64 {
        self.since_plain
    }

    /// Current fitted marginal cost per extra verify row.
    pub fn rho(&self) -> f64 {
        self.rho
    }

    /// Total probe picks triggered for `source`.
    pub fn probes(&self, source: SpecSource) -> u64 {
        self.probes[source.idx()]
    }

    /// Total proposals declined (`0` drafts) for `source`.
    pub fn declined(&self, source: SpecSource) -> u64 {
        self.declined[source.idx()]
    }

    /// Total settled verifies observed for `source`.
    pub fn verifies(&self, source: SpecSource) -> u64 {
        self.verifies[source.idx()]
    }

    /// Carry forward measured timing and confidence calibration from a previous
    /// request (capped at weight `max_weight` so the new request adapts quickly).
    pub fn carry_from(&mut self, from: &Self, max_weight: f64) {
        if !self.enabled || !from.enabled || max_weight.is_nan() || max_weight <= 0.0 {
            return;
        }
        for n in 0..(SPEC_MAX_DRAFTS + 2) {
            if from.t_w[n] > 0.0 && from.t[n] > 0.0 {
                self.t[n] = from.t[n];
                self.t_w[n] = from.t_w[n].min(max_weight);
            }
        }
        if from.rho_w > 1.0 {
            self.rho = from.rho;
            self.rho_w = from.rho_w.min(max_weight);
        }
        for src in 0..SpecSource::COUNT {
            if from.d_w[src] > 0.0 {
                self.d[src] = from.d[src];
                self.d_w[src] = from.d_w[src].min(max_weight);
            }
            for b in 0..SPEC_PBINS {
                if from.pb_w[src][b] > 2.0 {
                    self.pb[src][b] = from.pb[src][b];
                    self.pb_w[src][b] = from.pb_w[src][b].min(4.0 * max_weight);
                }
            }
        }
    }

    /// Record the wall time (in seconds) of a forward pass over `rows` rows.
    pub fn record_forward(&mut self, rows: usize, seconds: f64) {
        if !(1..=SPEC_MAX_DRAFTS + 1).contains(&rows) || !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        ema_update(&mut self.t[rows], &mut self.t_w[rows], seconds, SPEC_T_W);
        if rows == 1 {
            self.since_plain = 0;
            return;
        }
        self.since_plain = self.since_plain.saturating_add(1);
        if self.t_w[1] > 0.0 && self.t[1] > 0.0 {
            let r = ((seconds / self.t[1] - 1.0) / (rows - 1) as f64).clamp(0.0, 4.0);
            ema_update(&mut self.rho, &mut self.rho_w, r, SPEC_T_W);
        }
    }

    /// Record extra per-draft generation latency (seconds) past the first draft.
    pub fn record_draft_cost(&mut self, source: SpecSource, seconds: f64) {
        if !(seconds >= 0.0 && seconds.is_finite()) {
            return;
        }
        let s = source.idx();
        ema_update(&mut self.d[s], &mut self.d_w[s], seconds, SPEC_T_W);
    }

    /// Record verify results: `accepted` drafts stood out of `judged` evaluated.
    pub fn record_result(&mut self, source: SpecSource, judged: usize, accepted: usize) {
        if judged == 0 {
            return;
        }
        let s = source.idx();
        let judged = judged.min(SPEC_MAX_DRAFTS);
        let accepted = accepted.min(judged);
        self.verifies[s] = self.verifies[s].saturating_add(1);
        for j in 0..judged {
            self.prop[s][j] = self.prop[s][j].saturating_add(1);
            let target = if j < accepted {
                self.hit[s][j] = self.hit[s][j].saturating_add(1);
                1.0
            } else {
                0.0
            };
            ema_update(
                &mut self.acc[s][j],
                &mut self.acc_w[s][j],
                target,
                SPEC_ACC_W,
            );
        }
    }

    /// Record verify results together with the per-draft confidence estimates `p_j`.
    pub fn record_result_with_confidence(
        &mut self,
        source: SpecSource,
        judged: usize,
        accepted: usize,
        confidences: &[f32],
    ) {
        self.record_result(source, judged, accepted);
        if judged == 0 || confidences.is_empty() {
            return;
        }
        let s = source.idx();
        let limit = judged.min(SPEC_MAX_DRAFTS).min(confidences.len());
        let accepted = accepted.min(limit);
        for (j, &conf) in confidences.iter().enumerate().take(limit) {
            let b = confidence_bin(conf);
            let target = if j < accepted { 1.0 } else { 0.0 };
            ema_update(&mut self.pb[s][b], &mut self.pb_w[s][b], target, SPEC_P_W);
        }
    }

    /// Estimated cost of a forward with `rows` rows in units of `T(1)`.
    pub fn rows_cost(&self, rows: usize) -> f64 {
        if rows <= 1 {
            return 1.0;
        }
        if rows <= SPEC_MAX_DRAFTS + 1
            && self.t_w[rows] > 0.0
            && self.t_w[1] > 0.0
            && self.t[1] > 0.0
        {
            return self.t[rows] / self.t[1];
        }
        1.0 + (rows - 1) as f64 * self.rho
    }

    /// Calibrated acceptance rate learned for confidence `p` on `source`.
    pub fn confidence_rate(&self, source: SpecSource, p: f32) -> f64 {
        self.pb[source.idx()][confidence_bin(p)]
    }

    /// Expected value `(E(k) / cost(k), E(k))` for proposing `k` drafts.
    pub fn value(&self, source: SpecSource, k: usize) -> (f64, f64) {
        let s = source.idx();
        let mut expected = 1.0;
        let mut surv = 1.0;
        for &acc in self.acc[s].iter().take(k.min(SPEC_MAX_DRAFTS)) {
            surv *= acc;
            expected += surv;
        }
        let mut cost = self.rows_cost(k + 1);
        if k > 1 && self.d_w[s] > 0.0 && self.t_w[1] > 0.0 && self.t[1] > 0.0 {
            cost += (k - 1) as f64 * self.d[s] / self.t[1];
        }
        let val = if k > 0 && cost > 0.0 {
            expected / cost
        } else {
            1.0
        };
        (val, expected)
    }

    fn value_with_rates(&self, k: usize, rates: &[f64]) -> f64 {
        if k == 0 {
            return 1.0;
        }
        let mut expected = 1.0;
        let mut surv = 1.0;
        for &r in rates.iter().take(k.min(SPEC_MAX_DRAFTS)) {
            surv *= r;
            expected += surv;
        }
        let cost = self.rows_cost(k + 1);
        if cost > 0.0 { expected / cost } else { 1.0 }
    }

    /// Pick draft depth `0..=min(proposed, SPEC_MAX_DRAFTS)` maximizing
    /// `E(k) / cost(k)` (returning `0` when no depth beats `1.0`).
    pub fn pick_depth(&mut self, source: SpecSource, proposed: usize) -> (usize, f64) {
        if proposed == 0 {
            return (0, 1.0);
        }
        let max_k = proposed.min(SPEC_MAX_DRAFTS);
        let s = source.idx();
        if !self.enabled {
            return (max_k, self.value(source, max_k).0);
        }
        if self.since_plain >= SPEC_REFRESH {
            self.declined[s] = self.declined[s].saturating_add(1);
            return (0, 1.0);
        }
        let mut best_k = 0usize;
        let mut best_v = 1.0f64;
        for k in 1..=max_k {
            let v = self.value(source, k).0;
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        let every = if best_k < max_k && self.t_w[best_k + 2] < 3.0 {
            SPEC_PROBE_NEW
        } else {
            SPEC_PROBE
        };
        self.picks[s] = self.picks[s].saturating_add(1);
        if self.picks[s].is_multiple_of(every) && best_k < max_k {
            best_k += 1;
            best_v = self.value(source, best_k).0;
            self.probes[s] = self.probes[s].saturating_add(1);
        }
        if best_k == 0 {
            self.declined[s] = self.declined[s].saturating_add(1);
        }
        (best_k, best_v)
    }

    /// Pick verify depth for already-generated drafts using 10-bin calibrated
    /// confidence estimates (excludes draft generation latency `d`).
    pub fn pick_depth_with_confidence(
        &mut self,
        source: SpecSource,
        max_k: usize,
        confidences: &[f32],
    ) -> (usize, f64) {
        if max_k == 0 {
            return (0, 1.0);
        }
        let max_k = max_k.min(SPEC_MAX_DRAFTS).min(confidences.len());
        if max_k == 0 {
            return (0, 1.0);
        }
        let s = source.idx();
        if !self.enabled {
            return (max_k, 1.0);
        }
        if self.since_plain >= SPEC_REFRESH {
            self.declined[s] = self.declined[s].saturating_add(1);
            return (0, 1.0);
        }
        let mut rates = [0.0f64; SPEC_MAX_DRAFTS];
        for (j, &p) in confidences.iter().enumerate().take(max_k) {
            rates[j] = self.confidence_rate(source, p);
        }
        let mut best_k = 0usize;
        let mut best_v = 1.0f64;
        for k in 1..=max_k {
            let v = self.value_with_rates(k, &rates[..max_k]);
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        let every = if best_k < max_k && self.t_w[best_k + 2] < 3.0 {
            SPEC_PROBE_NEW
        } else {
            SPEC_PROBE
        };
        self.picks[s] = self.picks[s].saturating_add(1);
        if self.picks[s].is_multiple_of(every) && best_k < max_k {
            best_k += 1;
            best_v = self.value_with_rates(best_k, &rates[..max_k]);
            self.probes[s] = self.probes[s].saturating_add(1);
        }
        if best_k == 0 {
            self.declined[s] = self.declined[s].saturating_add(1);
        }
        (best_k, best_v)
    }

    /// Return whether generating draft `n + 1` past `confidences[..n]` could
    /// improve value above both a plain step (`1.0`) and `n` drafts, using the
    /// highest calibrated bin rate for the hypothetical next draft.
    pub fn should_draft_deeper_with_confidence(
        &self,
        source: SpecSource,
        confidences: &[f32],
    ) -> bool {
        if !self.enabled || confidences.is_empty() {
            return true;
        }
        let n = confidences.len();
        if n >= SPEC_MAX_DRAFTS {
            return false;
        }
        let s = source.idx();
        let mut rates = [0.0f64; SPEC_MAX_DRAFTS];
        for (j, &p) in confidences.iter().enumerate() {
            if p < 0.0 {
                return true;
            }
            rates[j] = self.confidence_rate(source, p);
        }
        let vn = self.value_with_rates(n, &rates[..n]);
        for k in 1..n {
            if self.value_with_rates(k, &rates[..n]) > vn {
                return false;
            }
        }
        rates[n] = self.pb[s].iter().copied().fold(0.0f64, f64::max);
        let v_next = self.value_with_rates(n + 1, &rates[..=n]);
        v_next > 1.0 && v_next > vn
    }

    /// Human-readable gate summary.
    pub fn describe(&self, source: SpecSource) -> String {
        let s = source.idx();
        let t1_ms = if self.t_w[1] > 0.0 {
            1e3 * self.t[1]
        } else {
            0.0
        };
        let mut out = format!("T(1) {t1_ms:.1} ms, rows");
        for n in 2..=(SPEC_MAX_DRAFTS + 1) {
            if self.t_w[n] > 0.0 {
                out.push_str(&format!(" {n}:{:.2}", self.rows_cost(n)));
            }
        }
        out.push_str(&format!(", rho {:.2}", self.rho));
        if self.d_w[s] > 0.0 {
            out.push_str(&format!(", {:.1} ms per extra draft", 1e3 * self.d[s]));
        }
        out.push_str(", acceptance by position");
        let mut positions = 5;
        for (j, &prop) in self.prop[s].iter().enumerate().skip(5) {
            if prop > 0 {
                positions = j + 1;
            }
        }
        for &acc in self.acc[s].iter().take(positions) {
            out.push_str(&format!(" {acc:.2}"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_spec_gate_value_probe_refresh_and_carry() {
        let mut gate = AdaptiveSpecGate::new(true);
        gate.record_forward(1, 0.010);
        gate.record_forward(2, 0.012);
        gate.record_forward(3, 0.015);
        assert!(gate.rho() >= 0.0 && gate.rho() <= 4.0);

        let (k0, v0) = gate.pick_depth(SpecSource::Mtp, 3);
        assert!(k0 >= 1 && v0 > 1.0);

        for _ in 0..24 {
            gate.record_result(SpecSource::Lookup, 4, 0);
        }
        let mut saw_zero = false;
        let mut saw_probe = false;
        for _ in 0..SPEC_PROBE {
            let (k, _) = gate.pick_depth(SpecSource::Lookup, 4);
            if k == 0 {
                saw_zero = true;
            } else {
                saw_probe = true;
            }
        }
        assert!(saw_zero && saw_probe);
        assert!(gate.probes(SpecSource::Lookup) >= 1);
        assert!(gate.declined(SpecSource::Lookup) >= 1);

        for _ in 0..SPEC_REFRESH {
            gate.record_forward(2, 0.012);
        }
        assert_eq!(gate.pick_depth(SpecSource::Mtp, 3), (0, 1.0));
        gate.record_forward(1, 0.010);
        assert!(gate.pick_depth(SpecSource::Mtp, 3).0 >= 1);

        let mut next = AdaptiveSpecGate::new(true);
        next.carry_from(&gate, 2.0);
        assert!(next.rows_cost(2) > 1.0);
        assert!(next.describe(SpecSource::Mtp).contains("T(1) 10.0 ms"));
    }

    #[test]
    fn confidence_bins_trim_and_stop_deeper_drafts() {
        let mut gate = AdaptiveSpecGate::new(true);
        gate.record_forward(1, 0.010);
        gate.record_forward(2, 0.013);
        gate.record_forward(3, 0.018);
        gate.record_forward(4, 0.025);

        for _ in 0..30 {
            gate.record_result_with_confidence(SpecSource::Mtp, 1, 0, &[0.12]);
            gate.record_result_with_confidence(SpecSource::Mtp, 1, 1, &[0.95]);
        }
        assert!(gate.confidence_rate(SpecSource::Mtp, 0.12) < 0.15);
        assert!(gate.confidence_rate(SpecSource::Mtp, 0.95) > 0.90);

        let (depth_sure, _) =
            gate.pick_depth_with_confidence(SpecSource::Mtp, 3, &[0.95, 0.95, 0.95]);
        let (depth_doubt, _) =
            gate.pick_depth_with_confidence(SpecSource::Mtp, 3, &[0.12, 0.12, 0.12]);
        assert!(depth_sure > depth_doubt);
        assert!(gate.should_draft_deeper_with_confidence(SpecSource::Mtp, &[0.95]));
        assert!(!gate.should_draft_deeper_with_confidence(SpecSource::Mtp, &[0.95, 0.12]));
    }

    #[test]
    fn greedy_draft_tree_policy_injects_zero_noise() {
        assert_eq!(draft_tree_noise_scale(false, 1.0), 0.0);
        assert_eq!(draft_tree_noise_scale(true, 0.0), 0.0);
        assert_eq!(draft_tree_noise_scale(true, -0.5), 0.0);
        assert_eq!(draft_tree_noise_scale(true, 0.7), 0.7);
        assert!(validate_tree_noise_scale(0.0));
        assert!(validate_tree_noise_scale(0.8));
        assert!(!validate_tree_noise_scale(-0.1));
        assert!(!validate_tree_noise_scale(f32::NAN));

        let greedy = DraftTreeNoisePolicy::for_sampling(false, 0.9, Some(1.5));
        assert!(greedy.is_noise_free());
        assert_eq!(greedy.effective_scale(), 0.0);

        let base = vec![1.0f32, 2.5, -0.3, 4.2, 4.19];
        let mut row_a = base.clone();
        let mut row_b = base.clone();
        greedy.apply_to_logits_row(&mut row_a, 12345, 7);
        greedy.apply_to_logits_row(&mut row_b, 99999, 42);
        assert_eq!(row_a, base);
        assert_eq!(row_b, base);

        // Stochastic policy injects finite, seed-dependent Gumbel noise.
        let stoch = DraftTreeNoisePolicy::for_sampling(true, 0.8, Some(1.5));
        assert!(!stoch.is_noise_free());
        let mut s_a = base.clone();
        let mut s_b = base.clone();
        stoch.apply_to_logits_row(&mut s_a, 12345, 7);
        stoch.apply_to_logits_row(&mut s_b, 99999, 7);
        assert!(s_a.iter().all(|v| v.is_finite()));
        assert_ne!(s_a, base);
        assert_ne!(s_a, s_b);
    }

    #[test]
    fn folded_int8_markov_head_matches_fp32_reference_and_argmax() {
        let vocab = 64usize;
        let rank = 16usize;
        let mut w_f32 = vec![0.0f32; vocab * rank];
        let mut bias = vec![0.0f32; vocab];
        for v in 0..vocab {
            bias[v] = ((v as f32) * 0.07).sin() * 0.5;
            for r in 0..rank {
                w_f32[v * rank + r] = (((v * 13 + r * 7) as f32) * 0.13).cos() * 2.0;
            }
        }
        let head = FoldedInt8MarkovHead::from_f32_weights(vocab, rank, &w_f32, &bias).unwrap();
        assert_eq!(head.vocab(), vocab);
        assert_eq!(head.rank(), rank);
        assert!(head.memory_bytes() < vocab * rank * 4);

        let latent: Vec<f32> = (0..rank).map(|r| (r as f32 - 7.5) * 0.25).collect();
        let base_logits: Vec<f32> = (0..vocab)
            .map(|v| if v == 29 { 8.0 } else { (v as f32) * 0.02 })
            .collect();
        let mut quant_out = vec![0.0f32; vocab];
        head.score_latent_into(&latent, &base_logits, &mut quant_out)
            .unwrap();

        let mut max_err = 0.0f32;
        let mut ref_best = (0u32, f32::NEG_INFINITY);
        for v in 0..vocab {
            let dot: f32 = (0..rank).map(|r| w_f32[v * rank + r] * latent[r]).sum();
            let expected = base_logits[v] + bias[v] + dot;
            max_err = max_err.max((quant_out[v] - expected).abs());
            if expected > ref_best.1 {
                ref_best = (v as u32, expected);
            }
        }
        assert!(max_err < 0.25, "folded INT8 max error too large: {max_err}");
        let (q_tok, _) = head.argmax_with_base(&latent, &base_logits).unwrap();
        assert_eq!(q_tok, ref_best.0);
    }

    #[test]
    fn online_markov_drafter_proposes_and_fuses_noise_free_tree() {
        let mut drafter = OnlineMarkovNgramDrafter::default();
        // Repeated coding pattern: 10 -> 20 -> 30 -> 40 and alternate branch 10 -> 21.
        drafter.observe_tokens(&[10, 20, 30, 40, 10, 20, 30, 40, 10, 21, 31]);

        let (chain, confs) = drafter.propose_chain(&[10, 20], 3);
        assert_eq!(chain, vec![30, 40, 10]);
        assert_eq!(confs.len(), 3);

        // Fuse a DFlash2 linear proposal [20, 30] with Markov sibling 21 at root depth.
        let tree_a = drafter.build_fused_markov_tree(
            None,
            10,
            &[20, 30],
            6,
            &DraftTreeNoisePolicy::GREEDY,
            111,
            5,
        );
        let tree_b = drafter.build_fused_markov_tree(
            None,
            10,
            &[20, 30],
            6,
            &DraftTreeNoisePolicy::GREEDY,
            999,
            5,
        );
        assert_eq!(tree_a.node_token_ids, tree_b.node_token_ids);
        assert_eq!(tree_a.parents, tree_b.parents);
        // Root (index 0) should have both primary spine child 20 and Markov sibling 21!
        assert!(tree_a.child_maps[0].contains_key(&20));
        assert!(tree_a.child_maps[0].contains_key(&21));
    }
}
