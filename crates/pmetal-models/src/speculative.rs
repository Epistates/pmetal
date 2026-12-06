//! What every speculative decoder shares: the random draws of its tests, the
//! rejection-sampling correction, and its accounting.
//!
//! A speculative decoder proposes a block of tokens cheaply and has the target
//! check the whole block in one forward. For the output to be the target's own,
//! each draft token is kept with probability `min(1, p / q)` (`p` the target's
//! probability of it, `q` the draft's) and the first one rejected is replaced
//! by a draw from the residual `norm(max(0, p - q))`, which together draw every
//! token from exactly `p` (Leviathan et al., arXiv 2211.17192; Chen et al.,
//! arXiv 2302.01318). Greedy decoding is the special case of point-mass
//! distributions: a draft is kept when it is the target's argmax.
//!
//! A draft that is deterministic (DFlash's per-position argmax, a prompt
//! lookup) is a point mass `q`, for which the test reduces to "keep the draft
//! if the target's own draw is the draft": the decoder draws the target's
//! token at each position of the block, in order, and keeps the draft while
//! they agree. That draws the same tokens, from the same keys, as plain
//! sampling does, so a seeded speculative decode equals the seeded plain one.
//! The loops themselves live in [`crate::mtp`] (a draft head sampling from its
//! own distribution) and [`crate::dflash_decoder`] (deterministic drafts).

use pmetal_runtime::compat::ops::take_along_axis;
use pmetal_runtime::compat::{Array, Exception};

/// Acceptance and accounting counters for speculative decoding.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct SpeculativeDecodeMetrics {
    /// Number of draft/assistant tokens proposed to the target verifier.
    pub drafted_tokens: usize,
    /// Number of drafted tokens accepted by the target verifier.
    pub accepted_draft_tokens: usize,
    /// Number of accepted draft tokens actually emitted to the caller.
    pub emitted_draft_tokens: usize,
    /// Target bonus tokens emitted after fully accepted draft blocks.
    pub bonus_tokens: usize,
    /// Target correction tokens emitted after partial or zero-token accept.
    pub correction_tokens: usize,
    /// Number of target verification passes.
    pub verify_steps: usize,
    /// Verification passes where every drafted token was accepted.
    pub full_accept_steps: usize,
    /// Verification passes where some but not all drafted tokens were accepted.
    pub partial_accept_steps: usize,
    /// Verification passes where no drafted token was accepted.
    pub zero_accept_steps: usize,
    /// Largest draft block attempted in one speculative step.
    pub max_draft_tokens: usize,
}

impl SpeculativeDecodeMetrics {
    pub fn acceptance_rate(&self) -> f32 {
        if self.drafted_tokens == 0 {
            0.0
        } else {
            self.accepted_draft_tokens as f32 / self.drafted_tokens as f32
        }
    }

    pub fn avg_accepted_per_verify(&self) -> f32 {
        if self.verify_steps == 0 {
            0.0
        } else {
            self.accepted_draft_tokens as f32 / self.verify_steps as f32
        }
    }

    pub fn record_verify_step(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let accepted = accepted.min(drafted);
        self.drafted_tokens += drafted;
        self.accepted_draft_tokens += accepted;
        self.verify_steps += 1;
        self.max_draft_tokens = self.max_draft_tokens.max(drafted);
        if accepted == drafted {
            self.full_accept_steps += 1;
        } else if accepted == 0 {
            self.zero_accept_steps += 1;
        } else {
            self.partial_accept_steps += 1;
        }
    }
}

/// The random draws of one speculative generation: the tokens it samples
/// (drafts, corrections, bonus tokens) and the uniforms its acceptance tests
/// compare against.
///
/// Seeded, the `n`-th draw of either kind comes from
/// [`pmetal_runtime::decode::draw_key`]`(seed, n)` (or its bits, for a
/// uniform), as the plain sampler's tokens do: no random state is shared
/// with the thread or with another generation, so a seeded speculative
/// decode picks the same tokens whichever thread runs it and whatever else
/// draws meanwhile. Unseeded, tokens take the thread's MLX key and uniforms
/// a SplitMix64 stream started from the clock.
#[derive(Debug)]
pub struct SpeculativeDraws {
    seed: Option<u64>,
    /// The seed, or the clock when unseeded: where the uniforms come from.
    uniform_seed: u64,
    next: u64,
}

impl SpeculativeDraws {
    /// The draws of a generation with this seed (`None`: unseeded).
    pub fn new(seed: Option<u64>) -> Self {
        let uniform_seed = seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0x1234_5678_9abc_def0, |d| d.as_nanos() as u64)
        });
        Self {
            seed,
            uniform_seed,
            next: 0,
        }
    }

    fn advance(&mut self) -> u64 {
        let draw = self.next;
        self.next += 1;
        draw
    }

    /// Sample a token from normalized log-probabilities.
    pub fn sample(&mut self, log_probs: &Array) -> Result<u32, Exception> {
        let draw = self.advance();
        let key = self
            .seed
            .map(|seed| pmetal_runtime::decode::draw_key(seed, draw));
        let token = pmetal_runtime::compat::random::categorical(log_probs, -1, key.as_ref());
        token.eval();
        pmetal_runtime::check_unobserved_error()
            .map_err(|e| Exception::custom(format!("speculative sample: {e}")))?;
        Ok(token.item::<u32>())
    }

    /// A uniform in `[0, 1)`, with 24 random bits.
    pub fn uniform(&mut self) -> f32 {
        let draw = self.advance();
        let bits = pmetal_runtime::decode::draw_bits(self.uniform_seed, draw);
        (bits >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// The log-probabilities a speculative decoder samples its correction token
/// from after rejecting a draft token: the residual `norm(max(0, p − q))` of
/// the target's probabilities `p` over the draft's `q`. A residual with no
/// mass (the draft agreeing with the target) leaves the target's
/// distribution.
pub fn correction_log_probs(
    target_log_probs: &Array,
    draft_log_probs: &Array,
) -> Result<Array, Exception> {
    let residual = target_log_probs
        .exp()
        .subtract(&draft_log_probs.exp())
        .maximum(&Array::from_f32(0.0));
    let total = residual.sum_axis(-1, true);
    let total_value = total.item::<f32>();
    pmetal_runtime::check_unobserved_error()
        .map_err(|e| Exception::custom(format!("speculative correction distribution: {e}")))?;
    if !total_value.is_finite() || total_value <= 1e-20 {
        return Ok(target_log_probs.clone());
    }
    Ok(residual.divide(&total).log())
}

/// Return `exp(log_probs[token])`, validating the token against the vocabulary.
pub fn token_probability_from_log_probs(log_probs: &Array, token: u32) -> Result<f32, Exception> {
    let vocab_size = log_probs.dim(-1);
    if token as i32 >= vocab_size {
        return Err(Exception::custom(format!(
            "token_probability_from_log_probs: token {token} out of range for vocab {vocab_size}"
        )));
    }
    let row = if log_probs.ndim() == 1 {
        log_probs.reshape(&[1, vocab_size])
    } else {
        log_probs.reshape(&[-1, vocab_size])
    };
    if row.dim(0) != 1 {
        return Err(Exception::custom(format!(
            "token_probability_from_log_probs expects one distribution row, got {}",
            row.dim(0)
        )));
    }
    let token_index = Array::from_slice(&[token as i32], &[1, 1]);
    let log_prob = take_along_axis(&row, &token_index, -1);
    Ok(log_prob.item::<f32>().exp())
}

/// Cost-model EMA controller that chooses how many draft tokens `d` to propose
/// on each speculative round, inspired by Mote's adaptive draft depth.
///
/// For each position `i in 0..max_draft`, maintains an exponential moving average
/// `comes[i]` of the probability that position `i` is accepted (initialized
/// optimistically to `1.0`). At each step, selects `d <= cap` maximizing the
/// expected tokens-per-unit-cost ratio:
///
/// `(1.0 + sum_{i < d} comes[i]) / (1.0 + d * draft_cost)`
///
/// When drafting would not beat plain 1-token verification (`rate <= 1.0`), it
/// returns `0` until the periodic exploration interval (`runs % probe_interval == 0`)
/// probes full depth to re-adapt when output becomes predictable again.
#[derive(Debug, Clone)]
pub struct AdaptiveDraftBudget {
    max_draft: usize,
    draft_cost: f32,
    alpha: f32,
    probe_interval: usize,
    comes: Vec<f32>,
    runs: usize,
}

impl AdaptiveDraftBudget {
    /// Create a controller with upper draft depth `max_draft` and relative
    /// per-draft-token cost `draft_cost` (compared to `1.0` for one target
    /// verify step; e.g. `0.4` for MTP/lightweight heads, `0.05` for lookup).
    pub fn new(max_draft: usize, draft_cost: f32) -> Self {
        Self {
            max_draft,
            draft_cost: draft_cost.max(0.0),
            alpha: 0.2,
            probe_interval: 16,
            comes: vec![1.0; max_draft],
            runs: 0,
        }
    }

    /// Choose the draft depth for this round, bounded by `cap`.
    pub fn next_depth(&self, cap: usize) -> usize {
        let limit = self.max_draft.min(cap);
        if limit == 0 {
            return 0;
        }
        if self.runs > 0 && self.runs.is_multiple_of(self.probe_interval) {
            return limit;
        }

        let mut best_d = 0usize;
        let mut best_rate = 1.0f32;
        let mut expected_bonus = 0.0f32;
        for (idx, &p) in self.comes.iter().take(limit).enumerate() {
            let d = idx + 1;
            expected_bonus += p;
            let cost = 1.0 + (d as f32) * self.draft_cost;
            let rate = (1.0 + expected_bonus) / cost;
            if rate > best_rate {
                best_rate = rate;
                best_d = d;
            }
        }
        best_d
    }

    /// Record the outcome of one verify round where `proposed` draft tokens
    /// were verified and `accepted` prefix tokens were accepted.
    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        if self.max_draft == 0 {
            self.runs = self.runs.saturating_add(1);
            return;
        }
        if proposed > 0 {
            let capped_proposed = proposed.min(self.max_draft);
            // If verification stopped before exhausting `proposed`, decay the
            // remaining suffix as well and enforce prefix monotonicity so later
            // depths never hold higher expected acceptance than earlier depths.
            let decay_end = if accepted < proposed {
                self.max_draft
            } else {
                capped_proposed
            };
            for i in 0..decay_end {
                let hit = if i < accepted { 1.0 } else { 0.0 };
                self.comes[i] = (1.0 - self.alpha) * self.comes[i] + self.alpha * hit;
            }
            for i in 1..self.max_draft {
                self.comes[i] = self.comes[i].min(self.comes[i - 1]);
            }
        }
        self.runs = self.runs.saturating_add(1);
    }

    /// Number of verify rounds observed so far.
    pub fn runs(&self) -> usize {
        self.runs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The correction distribution is the clipped, renormalized residual of
    /// the target over the draft, and the target when there is none.
    #[test]
    fn the_correction_samples_the_residual_of_target_over_draft() {
        let log = |p: &[f32]| {
            Array::from_slice(
                &p.iter().map(|p| p.ln()).collect::<Vec<_>>(),
                &[1, p.len() as i32],
            )
        };
        let probs = |a: Array| {
            let a = a.exp();
            a.eval();
            a.as_slice::<f32>().to_vec()
        };
        let target = [0.5f32, 0.3, 0.2];
        // Residual (0.3, 0, 0.1) over 0.4.
        let got = probs(correction_log_probs(&log(&target), &log(&[0.2, 0.6, 0.1])).unwrap());
        for (g, w) in got.iter().zip([0.75f32, 0.0, 0.25]) {
            assert!((g - w).abs() < 1e-6, "{got:?}");
        }
        // A draft equal to the target leaves no residual: the target.
        let got = probs(correction_log_probs(&log(&target), &log(&target)).unwrap());
        for (g, w) in got.iter().zip(target) {
            assert!((g - w).abs() < 1e-6, "{got:?}");
        }
        pmetal_runtime::check_unobserved_error().expect("no runtime op failed");
    }

    #[test]
    fn test_speculative_decode_metrics_accumulate_verify_steps() {
        let mut metrics = SpeculativeDecodeMetrics::default();

        metrics.record_verify_step(3, 3);
        metrics.record_verify_step(3, 1);
        metrics.record_verify_step(2, 0);
        metrics.record_verify_step(0, 0);
        metrics.record_verify_step(2, 5);

        assert_eq!(metrics.drafted_tokens, 10);
        assert_eq!(metrics.accepted_draft_tokens, 6);
        assert_eq!(metrics.verify_steps, 4);
        assert_eq!(metrics.full_accept_steps, 2);
        assert_eq!(metrics.partial_accept_steps, 1);
        assert_eq!(metrics.zero_accept_steps, 1);
        assert_eq!(metrics.max_draft_tokens, 3);
        assert!((metrics.acceptance_rate() - 0.6).abs() < f32::EPSILON);
        assert!((metrics.avg_accepted_per_verify() - 1.5).abs() < f32::EPSILON);
    }

    #[test]
    fn token_probability_reads_one_row_and_rejects_out_of_range_tokens() {
        let log_probs = Array::from_slice(&[0.25f32.ln(), 0.75f32.ln()], &[2]);
        let p = token_probability_from_log_probs(&log_probs, 1).unwrap();
        assert!((p - 0.75).abs() < 1e-6);
        assert!(token_probability_from_log_probs(&log_probs, 2).is_err());
    }

    #[test]
    fn adaptive_draft_budget_tracks_acceptance_and_probes_periodically() {
        let mut budget = AdaptiveDraftBudget::new(4, 0.4);
        assert_eq!(budget.next_depth(4), 4);
        assert_eq!(budget.next_depth(2), 2);
        assert_eq!(budget.next_depth(0), 0);

        // Sustained 100% acceptance keeps depth at max_draft.
        for _ in 0..8 {
            budget.observe(4, 4);
        }
        assert_eq!(budget.next_depth(4), 4);

        // Sustained 0% acceptance shrinks depth down to 0 (skip useless drafting).
        for _ in 0..12 {
            let d = budget.next_depth(4);
            if d > 0 {
                budget.observe(d, 0);
            } else {
                budget.observe(0, 0);
            }
        }
        assert!(budget.next_depth(4) <= 1);

        // Advance until probe_interval (16) and confirm exploration probes max_draft.
        while budget.runs() % 16 != 0 {
            budget.observe(0, 0);
        }
        assert_eq!(budget.next_depth(4), 4);
        assert_eq!(budget.next_depth(3), 3);

        // Zero-acceptance rounds enforce monotonicity and decay tail depths.
        let mut mono = AdaptiveDraftBudget::new(6, 0.4);
        for _ in 0..10 {
            mono.observe(1, 0);
        }
        assert_eq!(mono.next_depth(6), 0);
        for pair in mono.comes.windows(2) {
            assert!(pair[0] >= pair[1], "non-monotonic comes: {:?}", mono.comes);
        }
    }
}
