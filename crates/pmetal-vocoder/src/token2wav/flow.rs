//! `CausalConditionalCFM` + `CausalMaskedDiffWithXvec` flow-matching mel generator.
//!
//! Matches `mlx_audio/codec/models/stepaudio2/flow.py` and `flow_matching.py`.

use std::collections::HashMap;
use std::path::Path;

use pmetal_runtime::compat::{Array, Dtype, Param, nn, ops};

use crate::checkpoint::load_torch;
use crate::error::{Result, VocoderError};
use crate::token2wav::dit::DiT;
use crate::token2wav::encoder::UpsampleConformerEncoderV2;

const MAX_NOISE_FRAMES: usize = 50 * 600; // 10 minutes at 50 Hz
const MEL_CHANNELS: usize = 80;
const CFG_RATE: f32 = 0.7;

/// Default ODE step count for low-latency causal streaming Token2Wav synthesis.
pub const DEFAULT_CAUSAL_FLOW_STEPS: usize = 5;
/// Default ODE step count for offline simplex Token2Wav synthesis.
pub const DEFAULT_SIMPLEX_FLOW_STEPS: usize = 10;

/// Compute precision for the Token2Wav flow encoder and 16-layer DiT.
///
/// Euler ODE state accumulation and the HiFT vocoder always remain in `Float32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Token2WavPrecision {
    /// Half-range BF16 weights/activations (Apple Silicon default, ~2× faster & half RAM).
    #[default]
    BFloat16,
    /// Full FP32 precision (reference parity / debugging).
    Float32,
}

impl Token2WavPrecision {
    fn as_dtype(self) -> Dtype {
        match self {
            Self::BFloat16 => Dtype::Bfloat16,
            Self::Float32 => Dtype::Float32,
        }
    }
}

/// Deterministic Box-Muller Gaussian table `[1, 80, max_frames]` seeded from 0
/// so output is reproducible and independent of global MLX RNG state.
fn deterministic_noise(channels: usize, frames: usize, seed: u64) -> Array {
    let n = channels * frames;
    let mut out = Vec::with_capacity(n);
    let mut state = seed;
    let mut next_u01 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    };
    while out.len() < n {
        let u1 = next_u01().max(1e-12);
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < n {
            out.push((r * theta.sin()) as f32);
        }
    }
    Array::from_f32_slice(&out, &[1, channels as i32, frames as i32])
}

/// Conditional flow-matching Euler solver with classifier-free guidance (`0.7`).
#[derive(Debug)]
pub struct CausalConditionalCfm {
    estimator: DiT,
    cfg_rate: f32,
    rand_noise: Array,
}

impl CausalConditionalCfm {
    fn solve(
        &self,
        mu: &Array,
        mask: &Array,
        spks: &Array,
        cond: &Array,
        n_timesteps: usize,
        temperature: f32,
    ) -> Array {
        let steps = n_timesteps.max(1);
        let t_len = mu.dim(2) as usize;
        let base_noise = if t_len <= self.rand_noise.dim(2) as usize {
            ops::slice_axis(&self.rand_noise, 2, 0, t_len as i32)
        } else {
            deterministic_noise(MEL_CHANNELS, t_len, 0)
        };
        let mut x = base_noise.multiply(&Array::from_f32(temperature));

        // Cosine schedule: t_i = 1 - cos(i / steps * pi / 2)
        let t_span: Vec<f32> = (0..=steps)
            .map(|i| {
                let u = i as f32 / steps as f32;
                1.0 - (u * 0.5 * std::f32::consts::PI).cos()
            })
            .collect();

        let mask_in = ops::concatenate_axis(&[mask, mask], 0);
        let mu_in = ops::concatenate_axis(&[mu, &ops::zeros_like(mu)], 0);
        let spks_in = ops::concatenate_axis(&[spks, &ops::zeros_like(spks)], 0);
        let cond_in = ops::concatenate_axis(&[cond, &ops::zeros_like(cond)], 0);

        let _stream = pmetal_runtime::inline_array::GenerationStream::enter();
        for i in 0..steps {
            let t_val = t_span[i];
            let dt = t_span[i + 1] - t_val;
            let x_in = ops::concatenate_axis(&[&x, &x], 0);
            let t_in = Array::from_f32_slice(&[t_val, t_val], &[2]);
            let dphi_both = self
                .estimator
                .forward(&x_in, &mask_in, &mu_in, &t_in, &spks_in, &cond_in);
            let parts = ops::split(&dphi_both, 2, 0);
            let dphi = parts[0]
                .multiply(&Array::from_f32(1.0 + self.cfg_rate))
                .subtract(&parts[1].multiply(&Array::from_f32(self.cfg_rate)));
            x = x.add(&dphi.multiply(&Array::from_f32(dt)));
            if (i + 1) % 5 == 0 || i + 1 == steps {
                x.eval();
            }
        }
        x
    }
}

/// Complete `CausalMaskedDiffWithXvec` flow model loaded from `flow.pt`.
#[derive(Debug)]
pub struct CausalMaskedDiffWithXvec {
    input_embedding: nn::Embedding,
    spk_embed_affine_layer: nn::Linear,
    encoder: UpsampleConformerEncoderV2,
    encoder_proj: nn::Linear,
    decoder: CausalConditionalCfm,
    /// Number of S3 tokens per second (`25`).
    pub vocab_size: usize,
    /// Ratio of mel frames to S3 tokens (`2`).
    pub token_mel_ratio: usize,
    /// Pre-lookahead token count (`3`).
    pub pre_lookahead_len: usize,
}

impl CausalMaskedDiffWithXvec {
    /// Load `flow.pt` directly via `pmetal_hub::torch::TorchArchive` in default
    /// [`Token2WavPrecision::BFloat16`] precision.
    pub fn load_pt(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_pt_with_precision(path, Token2WavPrecision::default())
    }

    /// Load `flow.pt` with explicit [`Token2WavPrecision`] for the encoder and DiT.
    pub fn load_pt_with_precision(
        path: impl AsRef<Path>,
        precision: Token2WavPrecision,
    ) -> Result<Self> {
        let sd = load_torch(path.as_ref(), None)?;
        let mut map: HashMap<String, Array> = sd
            .keys()
            .filter_map(|k| sd.get(k).map(|v| (k.clone(), v.clone())))
            .collect();
        Self::from_weights(&mut map, precision.as_dtype())
    }

    fn from_weights(map: &mut HashMap<String, Array>, compute_dtype: Dtype) -> Result<Self> {
        let take = |m: &mut HashMap<String, Array>, k: &str| -> Result<Array> {
            let a = m
                .remove(k)
                .ok_or_else(|| VocoderError::WeightLoad(format!("flow missing `{k}`")))?;
            let a = if a.dtype() == compute_dtype {
                a
            } else {
                a.as_dtype(compute_dtype)
            };
            a.eval();
            Ok(a)
        };
        let emb_w = take(map, "input_embedding.weight")?;
        let vocab_size = emb_w.dim(0) as usize;
        let input_embedding = nn::Embedding {
            weight: Param::new(emb_w),
            neftune_alpha: None,
            quant: None,
        };
        let spk_w = take(map, "spk_embed_affine_layer.weight")?;
        let spk_b = take(map, "spk_embed_affine_layer.bias")?;
        let spk_embed_affine_layer = nn::Linear::from_weight(spk_w, Some(spk_b));

        let encoder = UpsampleConformerEncoderV2::from_weights_dtype(map, compute_dtype)?;
        let pre_lookahead_len = encoder.pre_lookahead_len;
        let token_mel_ratio = encoder.up_stride;

        let ep_w = take(map, "encoder_proj.weight")?;
        let ep_b = take(map, "encoder_proj.bias")?;
        let encoder_proj = nn::Linear::from_weight(ep_w, Some(ep_b));

        let estimator = DiT::from_weights_dtype(map, compute_dtype)?;
        let rand_noise = deterministic_noise(MEL_CHANNELS, MAX_NOISE_FRAMES, 0);
        rand_noise.eval();

        Ok(Self {
            input_embedding,
            spk_embed_affine_layer,
            encoder,
            encoder_proj,
            decoder: CausalConditionalCfm {
                estimator,
                cfg_rate: CFG_RATE,
                rand_noise,
            },
            vocab_size,
            token_mel_ratio,
            pre_lookahead_len,
        })
    }

    /// Generate 50 Hz 80-bin mel features `[1, 80, speech_tokens.len() * 2]` conditioned
    /// on voice prompt tokens, prompt mel `[1, T_p, 80]`, and speaker embedding `[1, 192]`.
    pub fn inference(
        &self,
        speech_tokens: &[u32],
        prompt_token: &Array,
        prompt_feat: &Array,
        embedding: &Array,
        n_timesteps: usize,
    ) -> Result<Array> {
        self.inference_inner(
            speech_tokens,
            prompt_token,
            prompt_feat,
            embedding,
            n_timesteps,
            true,
            false,
        )
    }

    /// Streaming-aware variant supporting chunked `pre_lookahead_len` trimming.
    #[allow(clippy::too_many_arguments)]
    pub fn inference_streaming_chunk(
        &self,
        speech_tokens: &[u32],
        prompt_token: &Array,
        prompt_feat: &Array,
        embedding: &Array,
        n_timesteps: usize,
        finalize: bool,
    ) -> Result<Array> {
        self.inference_inner(
            speech_tokens,
            prompt_token,
            prompt_feat,
            embedding,
            n_timesteps,
            finalize,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn inference_inner(
        &self,
        speech_tokens: &[u32],
        prompt_token: &Array,
        prompt_feat: &Array,
        embedding: &Array,
        n_timesteps: usize,
        finalize: bool,
        streaming: bool,
    ) -> Result<Array> {
        if speech_tokens.is_empty() {
            return Err(VocoderError::Audio(
                "flow inference requires at least one speech token".into(),
            ));
        }
        let max_tok = (self.vocab_size.saturating_sub(1)) as i32;
        let tok_i32: Vec<i32> = speech_tokens
            .iter()
            .map(|&t| (t as i32).clamp(0, max_tok))
            .collect();
        let tok_arr = Array::from_i32_slice_shaped(&tok_i32, &[1, tok_i32.len() as i32]);
        let prompt_tok = ops::clip(
            &prompt_token.as_dtype(Dtype::Int32),
            Some(&Array::from_i32(0)),
            Some(&Array::from_i32(max_tok)),
        );
        let full_tok = ops::concatenate_axis(&[&prompt_tok, &tok_arr], 1);

        // L2-normalize speaker embedding then project 192 -> 80.
        let compute_dtype = self.spk_embed_affine_layer.weight.value.dtype();
        let emb_f32 = embedding.as_dtype(Dtype::Float32);
        let norm = emb_f32
            .square()
            .sum_axis(1, true)
            .sqrt()
            .add(&Array::from_f32(1e-8));
        let spks = self
            .spk_embed_affine_layer
            .forward(&emb_f32.divide(&norm).as_dtype(compute_dtype))
            .as_dtype(Dtype::Float32);

        let token_emb = self.input_embedding.forward(&full_tok);
        let chunk_size = streaming.then_some(25usize);
        let mut h = self.encoder.forward(&token_emb, None, chunk_size);
        if !finalize {
            let trim = (self.pre_lookahead_len * self.token_mel_ratio) as i32;
            if h.dim(1) > trim {
                h = ops::slice_axis(&h, 1, 0, h.dim(1) - trim);
            }
        }
        let h = self.encoder_proj.forward(&h).as_dtype(Dtype::Float32); // [1, T_total, 80]

        let mel_len1 = prompt_feat.dim(1);
        let total_len = h.dim(1);
        if total_len <= mel_len1 {
            return Err(VocoderError::Audio(format!(
                "flow output length {total_len} <= prompt mel length {mel_len1}"
            )));
        }
        let mel_len2 = total_len - mel_len1;
        let cond_zeros = ops::zeros(&[1, mel_len2, MEL_CHANNELS as i32], Dtype::Float32);
        let conds = ops::concatenate_axis(&[&prompt_feat.as_dtype(Dtype::Float32), &cond_zeros], 1)
            .transpose_axes(&[0, 2, 1]); // [1, 80, total_len]
        let mu = h.transpose_axes(&[0, 2, 1]);
        let mask = ops::ones(&[1, 1, total_len], Dtype::Float32);

        let full_mel = self
            .decoder
            .solve(&mu, &mask, &spks, &conds, n_timesteps, 1.0);
        let out = ops::slice_axis(&full_mel, 2, mel_len1, total_len);
        out.eval();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_noise_is_reproducible_and_unit_normal() {
        let a = deterministic_noise(8, 100, 0);
        let b = deterministic_noise(8, 100, 0);
        a.eval();
        b.eval();
        assert_eq!(a.as_slice::<f32>(), b.as_slice::<f32>());
        let vals = a.as_slice::<f32>();
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / vals.len() as f32;
        assert!(mean.abs() < 0.15, "mean={mean}");
        assert!((var - 1.0).abs() < 0.2, "var={var}");
    }
}
