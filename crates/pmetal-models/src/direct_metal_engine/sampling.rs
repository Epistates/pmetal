//! GPU-assisted ordered-key greedy & top-k/top-p/min-p sampling for [`DirectMetalDecoder`].

use std::sync::Arc;

use pmetal_metal::arena::DirectMetalCommandBuffer;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::{
    SAMPLE_MAX_K, cpu_merge_sample_tiles, cpu_reduce_greedy_tiles, logit_key_u32,
};

use super::DirectMetalDecoder;

/// Per-request sampling settings for [`DirectMetalDecoder::decode_token_sampled`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectSampleConfig {
    /// Softmax temperature (`<= 0.0` forces exact greedy decoding via GPU `greedy_tiles`).
    pub temperature: f32,
    /// Top-`k` candidate cutoff (`1..=64` uses GPU `sample_tiles`; `0` or `> 64`
    /// falls back to deterministic CPU sampling over full logits).
    pub top_k: usize,
    /// Nucleus sampling mass threshold in `[0.0, 1.0]` (`1.0` disables).
    pub top_p: f32,
    /// Minimum probability relative to the top token in `[0.0, 1.0]` (`0.0` disables).
    pub min_p: f32,
    /// Optional deterministic RNG seed (`None` uses a fixed fallback seed `0`).
    pub seed: Option<u64>,
}

impl DirectSampleConfig {
    /// Exact greedy decoding configuration (`temperature = 0.0`).
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        seed: None,
    };
}

impl Default for DirectSampleConfig {
    fn default() -> Self {
        Self::GREEDY
    }
}

/// SplitMix64 stateless step producing a uniform `f64` in `[0, 1)`.
fn splitmix_unit(seed: u64, step: u64) -> f64 {
    let mut z = seed.wrapping_add(step.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Apply temperature, `top_k`, `min_p`, and `top_p` to finite `(logit_bits, token_id)`
/// candidates and draw one token deterministically at `unit in [0, 1)`.
fn draw_from_candidates(
    mut candidates: Vec<(u32, u32)>,
    config: &DirectSampleConfig,
    unit: f64,
) -> Result<u32> {
    if candidates.is_empty() {
        return Err(MetalError::InvalidConfig(
            "empty sampling candidate set".into(),
        ));
    }
    for &(bits, _) in &candidates {
        if !f32::from_bits(bits).is_finite() {
            return Err(MetalError::InvalidConfig(
                "non-finite logit detected during sampling".into(),
            ));
        }
    }
    candidates.sort_by(|&(ba, ta), &(bb, tb)| {
        logit_key_u32(bb)
            .cmp(&logit_key_u32(ba))
            .then_with(|| ta.cmp(&tb))
    });
    if config.top_k > 0 && config.top_k < candidates.len() {
        candidates.truncate(config.top_k);
    }
    let max_logit = f32::from_bits(candidates[0].0) as f64;
    let inv_t = (config.temperature as f64).recip();
    let min_p = (config.min_p.clamp(0.0, 1.0)) as f64;
    let top_p = (config.top_p.clamp(0.0, 1.0)) as f64;

    if top_p == 0.0 || candidates.len() == 1 {
        return Ok(candidates[0].1);
    }

    let mut weights = Vec::with_capacity(candidates.len());
    let mut sum = 0.0f64;
    for &(bits, tok) in &candidates {
        let val = f32::from_bits(bits) as f64;
        let w = ((val - max_logit) * inv_t).exp();
        if w < min_p {
            break;
        }
        weights.push((tok, w));
        sum += w;
    }
    if weights.is_empty() || !sum.is_finite() || sum <= 0.0 {
        return Ok(candidates[0].1);
    }

    // Apply nucleus (top_p) cutoff on normalized sorted probabilities.
    let mut kept_sum = 0.0f64;
    let mut keep = weights.len();
    for (i, &(_, w)) in weights.iter().enumerate() {
        kept_sum += w / sum;
        if kept_sum >= top_p {
            keep = i + 1;
            break;
        }
    }
    weights.truncate(keep.max(1));
    let final_sum: f64 = weights.iter().map(|&(_, w)| w).sum();
    let target = unit * final_sum;
    let mut cdf = 0.0f64;
    for &(tok, w) in &weights {
        cdf += w;
        if target < cdf {
            return Ok(tok);
        }
    }
    Ok(weights[weights.len() - 1].0)
}

impl DirectMetalDecoder {
    /// Select one token from a host logits slice using the same deterministic
    /// ordered-key greedy or `temperature`/`top_k`/`top_p`/`min_p` sampling path
    /// as [`Self::decode_token_sampled`] (used for prefill's first emitted token).
    pub fn sample_logits_slice(
        &mut self,
        logits: &[f32],
        config: &DirectSampleConfig,
    ) -> Result<u32> {
        if config.temperature <= 0.0 {
            let mut best_key = 0u32;
            let mut best_tok = 0u32;
            for (id, &val) in logits.iter().enumerate() {
                let key = logit_key_u32(val.to_bits());
                if key == u32::MAX {
                    return Err(MetalError::InvalidConfig(
                        "non-finite logit detected during greedy selection".into(),
                    ));
                }
                if key > best_key || (id == 0) {
                    best_key = key;
                    best_tok = id as u32;
                }
            }
            if logits.is_empty() {
                return Err(MetalError::InvalidConfig("empty logits slice".into()));
            }
            self.sample_step = self.sample_step.wrapping_add(1);
            return Ok(best_tok);
        }
        let seed = config.seed.unwrap_or(0);
        let unit = splitmix_unit(seed, self.sample_step);
        self.sample_step = self.sample_step.wrapping_add(1);
        let candidates: Vec<(u32, u32)> = logits
            .iter()
            .enumerate()
            .map(|(id, &val)| (val.to_bits(), id as u32))
            .collect();
        draw_from_candidates(candidates, config, unit)
    }

    /// Decode a single token and select the next token according to `config`:
    /// - `temperature <= 0.0`: GPU `greedy_tiles` ordered-key argmax (rejects NaN/Inf)
    /// - `0 < top_k <= 64`: GPU `sample_tiles` top-`k` reduction + deterministic draw
    /// - `top_k == 0 || top_k > 64`: full-logits deterministic RNG fallback
    pub fn decode_token_sampled(
        &mut self,
        token_id: u32,
        config: &DirectSampleConfig,
    ) -> Result<u32> {
        self.arena
            .write_slice_at(self.scratch.token_in, &[token_id])?;
        self.execute_decode_replayed(false)?;
        let vocab = self.config.vocab_size;

        if config.temperature <= 0.0 {
            let mut cmd = DirectMetalCommandBuffer::new(Arc::clone(&self.ctx))?;
            let num_tiles = self.sample_pipelines.encode_greedy_tiles(
                &mut cmd,
                &self.arena,
                self.scratch.logits,
                vocab,
                &self.sample_tiles_buf,
            )?;
            cmd.execute()?;
            let raw = self.sample_tiles_buf.to_vec()?;
            let pairs: Vec<(u32, u32)> = (0..num_tiles)
                .map(|t| (raw[t * 2], raw[t * 2 + 1]))
                .collect();
            self.sample_step = self.sample_step.wrapping_add(1);
            return cpu_reduce_greedy_tiles(&pairs);
        }

        let seed = config.seed.unwrap_or(0);
        let unit = splitmix_unit(seed, self.sample_step);
        self.sample_step = self.sample_step.wrapping_add(1);

        if config.top_k > 0 && config.top_k <= SAMPLE_MAX_K {
            let mut cmd = DirectMetalCommandBuffer::new(Arc::clone(&self.ctx))?;
            let num_tiles = self.sample_pipelines.encode_sample_tiles(
                &mut cmd,
                &self.arena,
                self.scratch.logits,
                vocab,
                config.top_k,
                &self.sample_tiles_buf,
            )?;
            cmd.execute()?;
            let raw = self.sample_tiles_buf.to_vec()?;
            let total_pairs = num_tiles * config.top_k;
            let pairs: Vec<(u32, u32)> = (0..total_pairs)
                .map(|i| (raw[i * 2], raw[i * 2 + 1]))
                .collect();
            let top = cpu_merge_sample_tiles(&pairs, config.top_k)?;
            return draw_from_candidates(top, config, unit);
        }

        // Deterministic fallback over full vocabulary logits when top_k == 0 or top_k > 64.
        let logits: Vec<f32> = self.arena.read_vec_at(self.scratch.logits, vocab)?;
        let candidates: Vec<(u32, u32)> = logits
            .iter()
            .enumerate()
            .map(|(id, &val)| (val.to_bits(), id as u32))
            .collect();
        draw_from_candidates(candidates, config, unit)
    }
}
