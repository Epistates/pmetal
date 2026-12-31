//! LFM3 hybrid short-convolution and sliding/full-attention architecture (`lfm3`, `Lfm3ForCausalLM`).
//!
//! Implements Liquid AI LFM3 (e.g., `LiquidAI/LFM3-1.7B`):
//! - Per-layer operator schedule (`conv`, `sliding_attention`, `full_attention`)
//! - Width-`conv_L_cache` (7) gated depthwise causal short convolutions (`B, C, x`)
//! - GQA attention with QK RMSNorm, per-head sigmoid output gate (`gate_proj`),
//!   and optional sliding window (`sliding_window`)
//! - Zero-tail partial float32 RoPE (`Lfm3RotaryEmbedding`) per attention type
//! - Sandwich RMSNorm (`operator_norm` + `post_operator_norm`, `ffn_norm` + `post_ffn_norm`)
//! - SwiGLU feed-forward (`w1`, `w3`, `w2`) and final `embedding_norm`.

use std::collections::HashMap;
use std::path::Path;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache, MambaCacheEntry};
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{Array, Exception, Module, nn, ops};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{
    AttentionMaskType, FusedAttentionConfig, fused_sdpa,
    rope::{RopePositions, rope_with_periods},
};
use serde::{Deserialize, Serialize};

use crate::checkpointing::checkpointed_layer;
use crate::common::{build_lm_head, project_lm_head, windowed_mask};
use crate::loader::{LoadError, LoadPolicy, load_prepared};
use crate::{impl_causal_lm_model, impl_model_config};

/// LFM3 model configuration (`model_type: "lfm3"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Lfm3Config {
    /// Model type identifier.
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Hidden dimension.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// SwiGLU feed-forward intermediate dimension.
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    /// Number of decoder layers.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    /// Number of query attention heads.
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    /// Number of key/value attention heads.
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    /// Attention head dimension (defaults to `hidden_size / num_attention_heads`).
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Maximum position embeddings.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    /// RMSNorm epsilon.
    #[serde(default = "default_norm_eps", alias = "rms_norm_eps")]
    pub norm_eps: f32,
    /// Whether `lm_head` ties `model.embed_tokens`.
    #[serde(default = "default_true", alias = "tie_embedding")]
    pub tie_word_embeddings: bool,
    /// Whether `Lfm3ShortConv` uses bias on `conv`, `in_proj`, and `out_proj`.
    #[serde(default)]
    pub conv_bias: bool,
    /// Depthwise causal conv kernel width (`conv_L_cache`).
    #[serde(
        rename = "conv_L_cache",
        alias = "conv_l_cache",
        default = "default_conv_l_cache"
    )]
    pub conv_l_cache: i32,
    /// Per-layer operator types (`"conv"`, `"sliding_attention"`, or `"full_attention"`).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// Sliding-window size for `"sliding_attention"` layers.
    #[serde(default = "default_sliding_window")]
    pub sliding_window: Option<i32>,
    /// Whether layers apply `post_operator_norm` and `post_ffn_norm` before residual adds.
    #[serde(default = "default_true")]
    pub use_sandwich_norm: bool,
    /// Per-attention-type RoPE parameters (`"full_attention"`, `"sliding_attention"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
    /// Optional fallback scalar RoPE base if absent from `rope_parameters`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f32>,
}

fn default_model_type() -> String {
    "lfm3".to_string()
}
fn default_vocab_size() -> i32 {
    128_000
}
fn default_hidden_size() -> i32 {
    2048
}
fn default_intermediate_size() -> i32 {
    7680
}
fn default_num_hidden_layers() -> i32 {
    24
}
fn default_num_attention_heads() -> i32 {
    16
}
fn default_max_position_embeddings() -> i32 {
    128_000
}
fn default_norm_eps() -> f32 {
    1e-5
}
fn default_true() -> bool {
    true
}
fn default_conv_l_cache() -> i32 {
    7
}
fn default_sliding_window() -> Option<i32> {
    Some(256)
}

impl Default for Lfm3Config {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: Some(4),
            head_dim: Some(128),
            max_position_embeddings: default_max_position_embeddings(),
            norm_eps: default_norm_eps(),
            tie_word_embeddings: true,
            conv_bias: false,
            conv_l_cache: default_conv_l_cache(),
            layer_types: None,
            sliding_window: default_sliding_window(),
            use_sandwich_norm: true,
            rope_parameters: None,
            rope_theta: None,
        }
    }
}

impl Lfm3Config {
    /// Number of key/value heads (defaults to `num_attention_heads`).
    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Attention head dimension.
    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Effective per-layer operator schedule matching `Lfm3Config.__post_init__`.
    pub fn effective_layer_types(&self) -> Vec<String> {
        if let Some(ref types) = self.layer_types {
            return types.clone();
        }
        (0..self.num_hidden_layers.max(0))
            .map(|i| {
                if i % 4 == 2 {
                    "full_attention".to_string()
                } else if i % 4 == 0 && i > 0 {
                    "sliding_attention".to_string()
                } else {
                    "conv".to_string()
                }
            })
            .collect()
    }

    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<(), Exception> {
        if self.num_hidden_layers <= 0 {
            return Err(Exception::custom(format!(
                "LFM3: num_hidden_layers must be > 0, got {}",
                self.num_hidden_layers
            )));
        }
        if self.conv_l_cache < 1 {
            return Err(Exception::custom(format!(
                "LFM3: conv_L_cache must be >= 1, got {}",
                self.conv_l_cache
            )));
        }
        let layer_types = self.effective_layer_types();
        if layer_types.len() != self.num_hidden_layers as usize {
            return Err(Exception::custom(format!(
                "LFM3: layer_types has {} entries but num_hidden_layers is {}",
                layer_types.len(),
                self.num_hidden_layers
            )));
        }
        for ty in &layer_types {
            if !matches!(ty.as_str(), "conv" | "sliding_attention" | "full_attention") {
                return Err(Exception::custom(format!(
                    "LFM3: unsupported layer_type {ty:?}"
                )));
            }
        }
        if layer_types.iter().any(|t| t == "sliding_attention") && self.sliding_window.is_none() {
            return Err(Exception::custom(
                "LFM3: layer_types includes sliding_attention but sliding_window is None",
            ));
        }
        Ok(())
    }

    /// Extract the full RoPE specification for `layer_type`.
    pub fn rope_spec_for(&self, layer_type: &str) -> Result<Lfm3RopeSpec, Exception> {
        let default_theta = if layer_type == "full_attention" {
            self.rope_theta.map(f64::from).unwrap_or(1_000_000.0)
        } else {
            self.rope_theta.map(f64::from).unwrap_or(10_000.0)
        };
        let default_partial = if layer_type == "full_attention" {
            0.5
        } else {
            1.0
        };

        let Some(entry) = self.rope_parameters.as_ref().and_then(|rp| {
            rp.get(layer_type)
                .or_else(|| rp.get("rope_type").map(|_| rp))
        }) else {
            return Ok(Lfm3RopeSpec {
                theta: default_theta,
                partial_rotary_factor: default_partial,
                linear_scale: 1.0,
                frequency_factors: None,
            });
        };

        let rope_type = entry
            .get("rope_type")
            .or_else(|| entry.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("default");
        let theta = entry
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .unwrap_or(default_theta);
        let (partial_rotary_factor, linear_scale, frequency_factors) = match rope_type {
            "default" => (
                entry
                    .get("partial_rotary_factor")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(default_partial),
                1.0,
                None,
            ),
            "linear" => {
                let factor = entry
                    .get("factor")
                    .and_then(|v| v.as_f64())
                    .filter(|&f| f > 0.0)
                    .ok_or_else(|| {
                        Exception::custom(format!(
                            "LFM3: linear RoPE on {layer_type} requires positive factor"
                        ))
                    })?;
                (
                    entry
                        .get("partial_rotary_factor")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(default_partial),
                    factor,
                    None,
                )
            }
            "frequency_factors" => {
                let raw = entry
                    .get("factors")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        Exception::custom(format!(
                            "LFM3: frequency_factors RoPE on {layer_type} requires `factors` array"
                        ))
                    })?;
                let half_dim = (self.get_head_dim() / 2).max(0) as usize;
                if raw.len() != half_dim {
                    return Err(Exception::custom(format!(
                        "LFM3: frequency_factors on {layer_type} has {} entries; expected {half_dim}",
                        raw.len()
                    )));
                }
                let mut factors = Vec::with_capacity(raw.len());
                for val in raw {
                    let f = val.as_f64().filter(|f| f.is_finite() && *f > 0.0).ok_or_else(
                        || {
                            Exception::custom(format!(
                                "LFM3: frequency_factors on {layer_type} must be positive finite numbers"
                            ))
                        },
                    )?;
                    factors.push(f);
                }
                let rotated = factors.iter().take_while(|f| **f < 1e20).count();
                let partial = if half_dim > 0 {
                    rotated as f64 / half_dim as f64
                } else {
                    1.0
                };
                (partial, 1.0, Some(factors))
            }
            other => {
                return Err(Exception::custom(format!(
                    "LFM3: unsupported rope_type {other:?} on {layer_type}"
                )));
            }
        };
        Ok(Lfm3RopeSpec {
            theta,
            partial_rotary_factor,
            linear_scale,
            frequency_factors,
        })
    }

    /// Extract `(rope_theta, partial_rotary_factor, linear_scale)` for `layer_type`.
    pub fn rope_params_for(&self, layer_type: &str) -> Result<(f64, f64, f64), Exception> {
        let spec = self.rope_spec_for(layer_type)?;
        Ok((spec.theta, spec.partial_rotary_factor, spec.linear_scale))
    }

    /// Representative full-attention `rope_theta` for `ModelConfig::rope_theta`.
    pub fn primary_rope_theta(&self) -> f32 {
        self.rope_params_for("full_attention")
            .map(|(theta, _, _)| theta as f32)
            .unwrap_or_else(|_| self.rope_theta.unwrap_or(1_000_000.0))
    }
}

impl_model_config!(Lfm3Config {
    num_kv_heads: |s| s.num_kv_heads(),
    head_dim: |s| s.get_head_dim(),
    norm_eps: |s| s.norm_eps,
    rope_theta: |s| s.primary_rope_theta(),
    tie_word_embeddings: |s| s.tie_word_embeddings,
});

// ============================================================================
// Zero-tail float32 RoPE
// ============================================================================

/// Resolved per-attention-type RoPE configuration for LFM3.
#[derive(Debug, Clone)]
pub struct Lfm3RopeSpec {
    pub theta: f64,
    pub partial_rotary_factor: f64,
    pub linear_scale: f64,
    pub frequency_factors: Option<Vec<f64>>,
}

/// LFM3 per-layer rotary embedding with zero-tail partial rotation in float32.
///
/// The first `rope_angles = floor(partial_rotary_factor * head_dim) / 2` frequencies
/// follow the full `head_dim` progression `1 / base^(2i / head_dim)`, while the
/// remaining `head_dim / 2 - rope_angles` entries are zero so those tail pairs stay
/// unrotated under full-width `rotate_half`.
#[derive(Debug, Clone)]
pub struct Lfm3RotaryEmbedding {
    /// Precomputed inverse frequencies `[head_dim / 2]` in `Float32`.
    pub inv_freq: Array,
    /// Precomputed periods `[head_dim / 2]` in `Float32` for fused `rope_with_periods`.
    /// Unrotated tail entries are `f32::INFINITY` (`1 / inf == 0`).
    pub periods: Array,
    /// Linear position scaling divisor (`1.0` for default RoPE).
    pub linear_scale: f32,
    pub head_dim: i32,
}

impl Lfm3RotaryEmbedding {
    pub fn new(head_dim: i32, theta: f64, partial_rotary_factor: f64, linear_scale: f64) -> Self {
        let half_dim = (head_dim / 2).max(0) as usize;
        let rotated_dims =
            ((partial_rotary_factor * head_dim as f64).floor() as usize).min(head_dim as usize);
        let rope_angles = (rotated_dims / 2).min(half_dim);

        let mut freqs = vec![0.0f32; half_dim];
        let mut periods = vec![f32::INFINITY; half_dim];
        for i in 0..rope_angles {
            let exp = (2 * i) as f64 / head_dim as f64;
            let p = theta.powf(exp);
            freqs[i] = (1.0f64 / p) as f32;
            periods[i] = p as f32;
        }
        Self {
            inv_freq: Array::from_f32_slice(&freqs, &[half_dim as i32]),
            periods: Array::from_f32_slice(&periods, &[half_dim as i32]),
            linear_scale: linear_scale as f32,
            head_dim,
        }
    }

    /// Construct from a resolved [`Lfm3RopeSpec`], honoring explicit per-frequency
    /// divisors (`rope_freqs.weight`, where values `>= 1e20` suppress rotation).
    pub fn from_spec(head_dim: i32, spec: &Lfm3RopeSpec) -> Result<Self, Exception> {
        let Some(ref factors) = spec.frequency_factors else {
            return Ok(Self::new(
                head_dim,
                spec.theta,
                spec.partial_rotary_factor,
                spec.linear_scale,
            ));
        };
        let half_dim = (head_dim / 2).max(0) as usize;
        if factors.len() != half_dim {
            return Err(Exception::custom(format!(
                "LFM3: frequency_factors length {} does not match head_dim / 2 ({half_dim})",
                factors.len()
            )));
        }
        let mut freqs = vec![0.0f32; half_dim];
        let mut periods = vec![f32::INFINITY; half_dim];
        for (i, &factor) in factors.iter().enumerate() {
            if !factor.is_finite() || factor <= 0.0 {
                return Err(Exception::custom(format!(
                    "LFM3: frequency factor at index {i} must be positive and finite, got {factor}"
                )));
            }
            if factor < 1e20 {
                let exp = (2 * i) as f64 / head_dim as f64;
                let p = spec.theta.powf(exp) * factor;
                freqs[i] = (1.0f64 / p) as f32;
                periods[i] = p as f32;
            }
        }
        Ok(Self {
            inv_freq: Array::from_f32_slice(&freqs, &[half_dim as i32]),
            periods: Array::from_f32_slice(&periods, &[half_dim as i32]),
            linear_scale: spec.linear_scale as f32,
            head_dim,
        })
    }

    /// Apply zero-tail RoPE via fused `rope_with_periods`, preserving the
    /// full-width `rotate_half` pairing and original activation dtype.
    pub fn apply(
        &self,
        q: &Array,
        k: &Array,
        positions: &Array,
    ) -> Result<(Array, Array), Exception> {
        let scale = if (self.linear_scale - 1.0).abs() > f32::EPSILON {
            self.linear_scale.recip()
        } else {
            1.0
        };
        let rope_pos = RopePositions::Explicit(positions);
        let q_rot = rope_with_periods(q, rope_pos, &self.periods, self.head_dim, false, scale)?;
        let k_rot = rope_with_periods(k, rope_pos, &self.periods, self.head_dim, false, scale)?;
        Ok((q_rot, k_rot))
    }

    /// Fast fused path for contiguous positions starting at `offset`.
    pub fn apply_with_offset(
        &self,
        q: &Array,
        k: &Array,
        offset: i32,
    ) -> Result<(Array, Array), Exception> {
        let scale = if (self.linear_scale - 1.0).abs() > f32::EPSILON {
            self.linear_scale.recip()
        } else {
            1.0
        };
        let rope_pos = RopePositions::Offset(offset);
        let q_rot = rope_with_periods(q, rope_pos, &self.periods, self.head_dim, false, scale)?;
        let k_rot = rope_with_periods(k, rope_pos, &self.periods, self.head_dim, false, scale)?;
        Ok((q_rot, k_rot))
    }
}

// ============================================================================
// Layers
// ============================================================================

/// LFM3 gated depthwise short convolution (`model.layers.{i}.conv`).
#[derive(Debug, Clone)]
pub struct Lfm3ShortConv {
    pub conv: nn::Conv1d,
    pub in_proj: nn::Linear,
    pub out_proj: nn::Linear,
    pub conv_kernel_size: i32,
    pub hidden_size: i32,
}
impl_module_params!(Lfm3ShortConv; conv, in_proj, out_proj);

impl Lfm3ShortConv {
    pub fn new(config: &Lfm3Config) -> Result<Self, Exception> {
        let hidden = config.hidden_size;
        let kernel = config.conv_l_cache;
        let conv = nn::Conv1dBuilder::new(hidden, hidden, kernel)
            .bias(config.conv_bias)
            .groups(hidden)
            .padding(0)
            .build()?;
        let in_proj = nn::LinearBuilder::new(hidden, 3 * hidden)
            .bias(config.conv_bias)
            .build()?;
        let out_proj = nn::LinearBuilder::new(hidden, hidden)
            .bias(config.conv_bias)
            .build()?;
        Ok(Self {
            conv,
            in_proj,
            out_proj,
            conv_kernel_size: kernel,
            hidden_size: hidden,
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        cache_entry: Option<&mut MambaCacheEntry>,
    ) -> Result<Array, Exception> {
        let batch = x.dim(0);
        let hidden = self.hidden_size;
        let bcx = Module::forward(&mut self.in_proj, x)?;
        let b_gate = ops::slice_axis(&bcx, -1, 0, hidden);
        let c_gate = ops::slice_axis(&bcx, -1, hidden, 2 * hidden);
        let x_val = ops::slice_axis(&bcx, -1, 2 * hidden, 3 * hidden);

        let bx = b_gate.multiply(&x_val);
        let padded = match cache_entry {
            Some(entry) => entry.update_conv_state(&bx, self.conv_kernel_size)?,
            None => {
                let pad_len = self.conv_kernel_size - 1;
                if pad_len > 0 {
                    let zeros = ops::zeros(&[batch, pad_len, hidden], bx.dtype());
                    ops::concatenate_axis(&[&zeros, &bx], 1)
                } else {
                    bx
                }
            }
        };
        let conv_out = Module::forward(&mut self.conv, &padded)?;
        let gated = c_gate.multiply(&conv_out);
        Module::forward(&mut self.out_proj, &gated)
    }
}

/// LFM3 gated GQA attention with QK RMSNorm and optional sliding window.
#[derive(Debug, Clone)]
pub struct Lfm3Attention {
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub o_proj: nn::Linear,
    pub q_norm: nn::RmsNorm,
    pub k_norm: nn::RmsNorm,
    pub gate_proj: nn::Linear,
    pub rotary: Lfm3RotaryEmbedding,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub sliding_window: Option<i32>,
}
impl_module_params!(Lfm3Attention; q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, gate_proj);

impl Lfm3Attention {
    pub fn new(config: &Lfm3Config, layer_type: &str) -> Result<Self, Exception> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.get_head_dim();
        let hidden = config.hidden_size;

        let q_proj = nn::LinearBuilder::new(hidden, n_heads * head_dim)
            .bias(false)
            .build()?;
        let k_proj = nn::LinearBuilder::new(hidden, n_kv_heads * head_dim)
            .bias(false)
            .build()?;
        let v_proj = nn::LinearBuilder::new(hidden, n_kv_heads * head_dim)
            .bias(false)
            .build()?;
        let o_proj = nn::LinearBuilder::new(n_heads * head_dim, hidden)
            .bias(false)
            .build()?;
        let q_norm = nn::RmsNormBuilder::new(head_dim)
            .eps(config.norm_eps)
            .build()?;
        let k_norm = nn::RmsNormBuilder::new(head_dim)
            .eps(config.norm_eps)
            .build()?;
        let gate_proj = nn::LinearBuilder::new(hidden, n_heads)
            .bias(false)
            .build()?;

        let rope_spec = config.rope_spec_for(layer_type)?;
        let rotary = Lfm3RotaryEmbedding::from_spec(head_dim, &rope_spec)?;
        let sliding_window = if layer_type == "sliding_attention" {
            config.sliding_window
        } else {
            None
        };

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            gate_proj,
            rotary,
            n_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            sliding_window,
        })
    }

    fn attention_mask_type(
        &self,
        query_len: i32,
        key_len: i32,
        mask: Option<&Array>,
    ) -> AttentionMaskType {
        if mask.is_some() {
            AttentionMaskType::None
        } else if let Some(w) = self.sliding_window {
            if query_len == 1 && key_len <= w {
                AttentionMaskType::None
            } else {
                AttentionMaskType::SlidingWindow(w)
            }
        } else if query_len == 1 {
            AttentionMaskType::None
        } else {
            AttentionMaskType::Causal
        }
    }

    pub fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        mut cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let (batch, seq_len) = (x.dim(0), x.dim(1));
        let q = Module::forward(&mut self.q_proj, x)?.reshape(&[
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
        ]);
        let k = Module::forward(&mut self.k_proj, x)?.reshape(&[
            batch,
            seq_len,
            self.n_kv_heads,
            self.head_dim,
        ]);
        let v = Module::forward(&mut self.v_proj, x)?
            .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        let q = Module::forward(&mut self.q_norm, &q)?.transpose_axes(&[0, 2, 1, 3]);
        let k = Module::forward(&mut self.k_norm, &k)?.transpose_axes(&[0, 2, 1, 3]);

        let offset = cache
            .as_ref()
            .map_or(0, |(c, layer)| c.rope_offset_for(*layer));
        let (q, k) = match positions {
            Some(p) => self.rotary.apply(&q, &k, p)?,
            None => self.rotary.apply_with_offset(&q, &k, offset)?,
        };

        if mask.is_none()
            && let Some((c, layer_idx)) = cache.as_mut()
        {
            let mask_type = match self.sliding_window {
                Some(w) => AttentionMaskType::SlidingWindow(w),
                None => AttentionMaskType::Causal,
            };
            let two_seg_cfg =
                FusedAttentionConfig::new(self.n_heads, self.n_kv_heads, self.head_dim)
                    .with_scale(self.scale)
                    .with_mask_type(mask_type);
            if let Some(attn_out) =
                (*c).try_two_segment_attention(*layer_idx, &q, &k, &v, &two_seg_cfg, mask)?
            {
                let attn_out = attn_out.transpose_axes(&[0, 2, 1, 3]);
                let gate = nn::sigmoid(&Module::forward(&mut self.gate_proj, x)?).reshape(&[
                    batch,
                    seq_len,
                    self.n_heads,
                    1,
                ]);
                let gated = attn_out.multiply(&gate).reshape(&[
                    batch,
                    seq_len,
                    self.n_heads * self.head_dim,
                ]);
                return Module::forward(&mut self.o_proj, &gated);
            }
        }

        let (k, v) = if let Some((c, layer_idx)) = cache {
            c.update_and_fetch(layer_idx, &k, &v)?
        } else {
            (k, v)
        };

        let key_len = k.dim(2);
        // Intersect sliding_window with any caller-provided mask (e.g. packed block-diagonal).
        let windowed = windowed_mask(mask, self.sliding_window, seq_len, key_len)?;
        let effective_mask = windowed.as_ref().or(mask);
        let attn_config = FusedAttentionConfig::new(self.n_heads, self.n_kv_heads, self.head_dim)
            .with_scale(self.scale)
            .with_mask_type(self.attention_mask_type(seq_len, key_len, effective_mask));
        let attn_out =
            fused_sdpa(&q, &k, &v, &attn_config, effective_mask)?.transpose_axes(&[0, 2, 1, 3]);

        let gate = nn::sigmoid(&Module::forward(&mut self.gate_proj, x)?).reshape(&[
            batch,
            seq_len,
            self.n_heads,
            1,
        ]);
        let gated =
            attn_out
                .multiply(&gate)
                .reshape(&[batch, seq_len, self.n_heads * self.head_dim]);
        Module::forward(&mut self.o_proj, &gated)
    }
}

/// LFM3 SwiGLU MLP (`w1`, `w3`, `w2` matching `LiquidAI/LFM3-*` checkpoints).
#[derive(Debug, Clone)]
pub struct Lfm3MLP {
    pub w1: nn::Linear,
    pub w3: nn::Linear,
    pub w2: nn::Linear,
}
impl_module_params!(Lfm3MLP; w1, w3, w2);

impl Lfm3MLP {
    pub fn new(config: &Lfm3Config) -> Result<Self, Exception> {
        let w1 = nn::LinearBuilder::new(config.hidden_size, config.intermediate_size)
            .bias(false)
            .build()?;
        let w3 = nn::LinearBuilder::new(config.hidden_size, config.intermediate_size)
            .bias(false)
            .build()?;
        let w2 = nn::LinearBuilder::new(config.intermediate_size, config.hidden_size)
            .bias(false)
            .build()?;
        Ok(Self { w1, w3, w2 })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let gate = nn::silu(&Module::forward(&mut self.w1, x)?);
        let up = Module::forward(&mut self.w3, x)?;
        Module::forward(&mut self.w2, &gate.multiply(&up))
    }
}

/// LFM3 hybrid decoder layer (`conv` or `self_attn` + SwiGLU `feed_forward`).
#[derive(Debug, Clone)]
pub struct Lfm3DecoderLayer {
    pub self_attn: Option<Lfm3Attention>,
    pub conv: Option<Lfm3ShortConv>,
    pub feed_forward: Lfm3MLP,
    pub operator_norm: nn::RmsNorm,
    pub ffn_norm: nn::RmsNorm,
    pub post_operator_norm: Option<nn::RmsNorm>,
    pub post_ffn_norm: Option<nn::RmsNorm>,
}
impl_module_params!(
    Lfm3DecoderLayer;
    self_attn,
    conv,
    feed_forward,
    operator_norm,
    ffn_norm,
    post_operator_norm,
    post_ffn_norm
);

impl Lfm3DecoderLayer {
    pub fn new(config: &Lfm3Config, layer_type: &str) -> Result<Self, Exception> {
        let (self_attn, conv) = match layer_type {
            "conv" => (None, Some(Lfm3ShortConv::new(config)?)),
            "full_attention" | "sliding_attention" => {
                (Some(Lfm3Attention::new(config, layer_type)?), None)
            }
            other => {
                return Err(Exception::custom(format!(
                    "LFM3: unknown layer_type {other:?}"
                )));
            }
        };
        let norm = || {
            nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.norm_eps)
                .build()
        };
        let (post_operator_norm, post_ffn_norm) = if config.use_sandwich_norm {
            (Some(norm()?), Some(norm()?))
        } else {
            (None, None)
        };
        Ok(Self {
            self_attn,
            conv,
            feed_forward: Lfm3MLP::new(config)?,
            operator_norm: norm()?,
            ffn_norm: norm()?,
            post_operator_norm,
            post_ffn_norm,
        })
    }

    pub fn forward_with_caches(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        kv_cache: Option<(&mut KVCache, usize)>,
        conv_entry: Option<&mut MambaCacheEntry>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let normed = self.operator_norm.forward(x);
        let mut op_out = if let Some(ref mut attn) = self.self_attn {
            attn.forward_with_cache(&normed, mask, kv_cache, positions)?
        } else if let Some(ref mut conv) = self.conv {
            conv.forward(&normed, conv_entry)?
        } else {
            return Err(Exception::custom(
                "Lfm3DecoderLayer has neither self_attn nor conv",
            ));
        };
        if let Some(ref mut post_norm) = self.post_operator_norm {
            op_out = Module::forward(post_norm, &op_out)?;
        }
        let h = x.add(&op_out);

        let ffn_in = self.ffn_norm.forward(&h);
        let mut ffn_out = self.feed_forward.forward(&ffn_in)?;
        if let Some(ref mut post_norm) = self.post_ffn_norm {
            ffn_out = Module::forward(post_norm, &ffn_out)?;
        }
        Ok(h.add(&ffn_out))
    }
}

/// Base LFM3 transformer model.
#[derive(Debug, Clone)]
pub struct Lfm3Model {
    pub config: Lfm3Config,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<Lfm3DecoderLayer>,
    pub embedding_norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(Lfm3Model; embed_tokens, layers, embedding_norm);

impl Lfm3Model {
    pub fn new(config: Lfm3Config) -> Result<Self, Exception> {
        config.validate()?;
        let layer_types = config.effective_layer_types();
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = layer_types
            .iter()
            .map(|ty| Lfm3DecoderLayer::new(&config, ty))
            .collect::<Result<Vec<_>, _>>()?;
        let embedding_norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.norm_eps)
            .build()?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            embedding_norm,
            grad_checkpoint: false,
        })
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None, None, None, None)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None, None, positions, None)
    }

    pub fn forward_with_caches(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        mut kv_cache: Option<&mut KVCache>,
        mut mamba_cache: Option<&mut MambaCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        let mut hidden = Module::forward(&mut self.embed_tokens, input_ids)?;
        let use_ckpt = self.grad_checkpoint && kv_cache.is_none() && mamba_cache.is_none();

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let layer_kv = kv_cache.as_deref_mut().map(|c| (c, layer_idx));
            let layer_conv = mamba_cache
                .as_deref_mut()
                .and_then(|mc| mc.get_mut(layer_idx));
            hidden = if use_ckpt {
                checkpointed_layer(layer, &hidden, mask, positions, |l, x, m, p| {
                    l.forward_with_caches(x, m, None, None, p)
                })?
            } else {
                layer.forward_with_caches(&hidden, mask, layer_kv, layer_conv, positions)?
            };
            if let Some(buf) = capture.as_deref_mut()
                && buf.wants_hidden_for(layer_idx)
            {
                buf.record_hidden(layer_idx, hidden.clone());
            }
        }
        Module::forward(&mut self.embedding_norm, &hidden)
    }
}

/// LFM3 causal language model.
#[derive(Debug, Clone)]
pub struct Lfm3ForCausalLM {
    pub model: Lfm3Model,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(Lfm3ForCausalLM; model, lm_head);

impl Lfm3ForCausalLM {
    pub fn new(config: Lfm3Config) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = Lfm3Model::new(config)?;
        Ok(Self { model, lm_head })
    }

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(input_ids, mask, None, None)
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_caches(input_ids, mask, kv_cache, mamba_cache, None, None)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_caches(input_ids, mask, kv_cache, mamba_cache, None, None)?;
        let last = last_token_hidden(&hidden);
        self.lm_head_forward(&last)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_positions(input_ids, mask, positions)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward_with_caches(
            input_ids,
            mask,
            kv_cache,
            mamba_cache,
            None,
            Some(capture),
        )?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_hidden(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        self.model
            .forward_with_caches(input_ids, mask, kv_cache, mamba_cache, None, None)
    }

    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        self.lm_head_forward(hidden_states)
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        KVCache::new(KVCacheConfig::new(
            self.model.config.num_hidden_layers as usize,
            max_seq_len,
            self.model.config.num_kv_heads() as usize,
            self.model.config.get_head_dim() as usize,
        ))
    }

    pub fn create_mamba_cache(&self) -> MambaCache {
        MambaCache::new(self.model.config.num_hidden_layers as usize)
    }

    pub fn config(&self) -> &Lfm3Config {
        &self.model.config
    }

    pub fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.grad_checkpoint = true;
    }

    pub fn disable_gradient_checkpointing(&mut self) {
        self.model.grad_checkpoint = false;
    }
}

impl_causal_lm_model!(Lfm3ForCausalLM, Lfm3Config);

/// Load an LFM3 checkpoint (PyTorch `[C, 1, K]` or MLX `[C, K, 1]` conv weights)
/// under `policy`.
pub fn load_lfm3_weights(
    model: &mut Lfm3ForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
) -> Result<(), LoadError> {
    let conv_kernel = model.config().conv_l_cache;
    load_prepared(model, model_dir, policy, |weights, _| {
        Ok(prepare_lfm3_weights(weights, conv_kernel))
    })
}

pub(crate) fn prepare_lfm3_weights(
    weights: HashMap<String, Array>,
    conv_kernel: i32,
) -> HashMap<String, Array> {
    weights
        .into_iter()
        .map(|(k, v)| {
            let v = if k.ends_with(".conv.conv.weight") {
                if v.ndim() == 3 && v.dim(1) == 1 && v.dim(2) == conv_kernel && conv_kernel != 1 {
                    v.swap_axes(1, 2)
                } else if v.ndim() == 2 && v.dim(1) == conv_kernel {
                    v.reshape(&[v.dim(0), conv_kernel, 1])
                } else {
                    v
                }
            } else {
                v
            };
            (k, v)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::ModuleParametersExt;

    fn tiny_lfm3_config() -> Lfm3Config {
        Lfm3Config {
            model_type: "lfm3".to_string(),
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            max_position_embeddings: 64,
            norm_eps: 1e-5,
            tie_word_embeddings: true,
            conv_bias: false,
            conv_l_cache: 7,
            layer_types: Some(vec![
                "conv".to_string(),
                "sliding_attention".to_string(),
                "full_attention".to_string(),
            ]),
            sliding_window: Some(3),
            use_sandwich_norm: true,
            rope_parameters: Some(serde_json::json!({
                "full_attention": {
                    "partial_rotary_factor": 0.5,
                    "rope_theta": 1000000.0,
                    "rope_type": "default"
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default"
                }
            })),
            rope_theta: None,
        }
    }

    #[test]
    fn parses_real_lfm3_1_7b_config() {
        let json = r#"{
          "architectures": ["Lfm3ForCausalLM"],
          "conv_L_cache": 7,
          "conv_bias": false,
          "head_dim": 128,
          "hidden_size": 2048,
          "intermediate_size": 7680,
          "layer_types": [
            "conv", "conv", "full_attention", "conv", "sliding_attention", "conv",
            "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
            "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
            "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv"
          ],
          "max_position_embeddings": 262144,
          "model_type": "lfm3",
          "norm_eps": 1e-05,
          "num_attention_heads": 16,
          "num_hidden_layers": 24,
          "num_key_value_heads": 4,
          "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
          },
          "sliding_window": 256,
          "tie_word_embeddings": true,
          "use_sandwich_norm": true,
          "vocab_size": 128000
        }"#;
        let cfg: Lfm3Config = json5::from_str(json).unwrap();
        cfg.validate().unwrap();
        let types = cfg.effective_layer_types();
        assert_eq!(types.iter().filter(|t| *t == "conv").count(), 13);
        assert_eq!(types.iter().filter(|t| *t == "full_attention").count(), 6);
        assert_eq!(
            types.iter().filter(|t| *t == "sliding_attention").count(),
            5
        );
        assert_eq!(cfg.conv_l_cache, 7);
        assert_eq!(cfg.sliding_window, Some(256));
        assert!(cfg.use_sandwich_norm);
        assert_eq!(
            cfg.rope_params_for("full_attention").unwrap(),
            (1_000_000.0, 0.5, 1.0)
        );
        assert_eq!(
            cfg.rope_params_for("sliding_attention").unwrap(),
            (10_000.0, 1.0, 1.0)
        );
    }

    #[test]
    fn zero_tail_partial_rope_leaves_unrotated_pairs_unchanged() {
        let head_dim = 8;
        let rotary = Lfm3RotaryEmbedding::new(head_dim, 10_000.0, 0.5, 1.0);
        rotary.inv_freq.eval();
        let inv = rotary.inv_freq.as_slice::<f32>();
        // half_dim = 4, partial_rotary_factor = 0.5 -> first 2 frequencies non-zero, tail 2 are 0.
        assert!(inv[0] > 0.0 && inv[1] > 0.0);
        assert_eq!(inv[2], 0.0);
        assert_eq!(inv[3], 0.0);

        let data: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let q = Array::from_f32_slice(&data, &[1, 1, 2, 8]);
        let k = q.clone();
        let pos = Array::from_i32_slice(&[0, 5]);
        let (q_rot, _k_rot) = rotary.apply(&q, &k, &pos).unwrap();
        q_rot.eval();
        let orig = data.as_slice();
        let rot = q_rot.as_slice::<f32>();

        // Token at pos=5 (offset 8): rotated halves [0..2] and [4..6] change; tail [2..4] and [6..8] stay identical.
        for d in [2usize, 3, 6, 7] {
            assert!(
                (orig[8 + d] - rot[8 + d]).abs() < 1e-6,
                "unrotated tail dim {d} changed: {} -> {}",
                orig[8 + d],
                rot[8 + d]
            );
        }
        assert!((orig[8] - rot[8]).abs() > 1e-3);
    }

    #[test]
    fn cached_hybrid_decode_exceeding_sliding_window_matches_uncached() {
        let cfg = tiny_lfm3_config();
        let mut model = Lfm3ForCausalLM::new(cfg).unwrap();
        model.eval().unwrap();

        // Sequence of length 6 > sliding_window (3) exercises conv + sliding + full attention.
        let ids = Array::from_i32_slice(&[1, 4, 7, 10, 13, 16]).reshape(&[1, 6]);
        let full = model.forward(&ids, None).unwrap();
        full.eval();

        let mut kv = model.create_cache(16);
        let mut mamba = model.create_mamba_cache();
        let prefill = Array::from_i32_slice(&[1, 4, 7, 10]).reshape(&[1, 4]);
        let _ = model
            .forward_with_cache(&prefill, None, Some(&mut kv), Some(&mut mamba))
            .unwrap();
        let step5 = model
            .forward_with_cache_last(
                &Array::from_i32_slice(&[13]).reshape(&[1, 1]),
                None,
                Some(&mut kv),
                Some(&mut mamba),
            )
            .unwrap();
        let step6 = model
            .forward_with_cache_last(
                &Array::from_i32_slice(&[16]).reshape(&[1, 1]),
                None,
                Some(&mut kv),
                Some(&mut mamba),
            )
            .unwrap();
        step5.eval();
        step6.eval();

        assert_eq!(kv.seq_len(), 6);
        let vocab = 32usize;
        let last_uncached = &full.as_slice::<f32>()[5 * vocab..6 * vocab];
        let last_cached = step6.as_slice::<f32>();
        let max_diff = last_uncached
            .iter()
            .zip(last_cached.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "LFM3 cached vs uncached diff {max_diff}");
    }

    #[test]
    fn load_lfm3_weights_transposes_hf_conv_and_preserves_mlx_conv() {
        let temp = tempfile::tempdir().unwrap();
        let cfg = Lfm3Config {
            model_type: "lfm3".to_string(),
            vocab_size: 16,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: Some(1),
            head_dim: Some(4),
            max_position_embeddings: 32,
            norm_eps: 1e-5,
            tie_word_embeddings: true,
            conv_bias: false,
            conv_l_cache: 7,
            layer_types: Some(vec!["conv".to_string()]),
            sliding_window: None,
            use_sandwich_norm: true,
            rope_parameters: None,
            rope_theta: None,
        };
        let mut model = Lfm3ForCausalLM::new(cfg.clone()).unwrap();
        let mut weights = HashMap::new();
        weights.insert(
            "model.embed_tokens.weight".to_string(),
            Array::ones_f32(&[16, 8]),
        );
        weights.insert(
            "model.embedding_norm.weight".to_string(),
            Array::ones_f32(&[8]),
        );
        weights.insert(
            "model.layers.0.operator_norm.weight".to_string(),
            Array::ones_f32(&[8]),
        );
        weights.insert(
            "model.layers.0.post_operator_norm.weight".to_string(),
            Array::ones_f32(&[8]),
        );
        weights.insert(
            "model.layers.0.ffn_norm.weight".to_string(),
            Array::ones_f32(&[8]),
        );
        weights.insert(
            "model.layers.0.post_ffn_norm.weight".to_string(),
            Array::ones_f32(&[8]),
        );
        // PyTorch [C, 1, K] conv layout
        weights.insert(
            "model.layers.0.conv.conv.weight".to_string(),
            Array::ones_f32(&[8, 1, 7]),
        );
        weights.insert(
            "model.layers.0.conv.in_proj.weight".to_string(),
            Array::ones_f32(&[24, 8]),
        );
        weights.insert(
            "model.layers.0.conv.out_proj.weight".to_string(),
            Array::ones_f32(&[8, 8]),
        );
        weights.insert(
            "model.layers.0.feed_forward.w1.weight".to_string(),
            Array::ones_f32(&[16, 8]),
        );
        weights.insert(
            "model.layers.0.feed_forward.w2.weight".to_string(),
            Array::ones_f32(&[8, 16]),
        );
        weights.insert(
            "model.layers.0.feed_forward.w3.weight".to_string(),
            Array::ones_f32(&[16, 8]),
        );
        let refs: Vec<(&str, &Array)> = weights.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(
            temp.path()
                .join("model.safetensors")
                .to_string_lossy()
                .as_ref(),
            &refs,
        )
        .unwrap();
        std::fs::write(
            temp.path().join("config.json"),
            serde_json::to_string(&cfg).unwrap(),
        )
        .unwrap();

        load_lfm3_weights(&mut model, temp.path(), &LoadPolicy::strict())
            .expect("HF [C, 1, 7] conv layout should load strictly");
        assert_eq!(
            model.model.layers[0]
                .conv
                .as_ref()
                .unwrap()
                .conv
                .weight
                .shape(),
            &[8, 7, 1]
        );

        // Now verify MLX [C, 7, 1] layout also passes strict loading.
        weights.insert(
            "model.layers.0.conv.conv.weight".to_string(),
            Array::ones_f32(&[8, 7, 1]),
        );
        let refs: Vec<(&str, &Array)> = weights.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(
            temp.path()
                .join("model.safetensors")
                .to_string_lossy()
                .as_ref(),
            &refs,
        )
        .unwrap();
        let mut model2 = Lfm3ForCausalLM::new(cfg).unwrap();
        load_lfm3_weights(&mut model2, temp.path(), &LoadPolicy::strict())
            .expect("MLX [C, 7, 1] conv layout should load strictly");
        assert_eq!(
            model2.model.layers[0]
                .conv
                .as_ref()
                .unwrap()
                .conv
                .weight
                .shape(),
            &[8, 7, 1]
        );
    }

    #[test]
    fn frequency_factors_rope_matches_zero_tail_and_rejects_invalid_factors() {
        let mut cfg = tiny_lfm3_config();
        cfg.head_dim = Some(8);
        cfg.rope_parameters = Some(serde_json::json!({
            "full_attention": {
                "rope_type": "frequency_factors",
                "rope_theta": 10_000.0,
                "factors": [1.0, 1.0, 1e30, 1e30]
            }
        }));
        let spec = cfg.rope_spec_for("full_attention").unwrap();
        let from_factors = Lfm3RotaryEmbedding::from_spec(8, &spec).unwrap();
        let zero_tail = Lfm3RotaryEmbedding::new(8, 10_000.0, 0.5, 1.0);
        from_factors.inv_freq.eval();
        zero_tail.inv_freq.eval();
        from_factors.periods.eval();
        zero_tail.periods.eval();
        assert_eq!(
            from_factors.inv_freq.as_slice::<f32>(),
            zero_tail.inv_freq.as_slice::<f32>()
        );
        assert_eq!(
            from_factors.periods.as_slice::<f32>(),
            zero_tail.periods.as_slice::<f32>()
        );

        let data: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let q = Array::from_f32_slice(&data, &[1, 1, 2, 8]);
        let (qf, _) = from_factors.apply_with_offset(&q, &q, 0).unwrap();
        let (qz, _) = zero_tail.apply_with_offset(&q, &q, 0).unwrap();
        qf.eval();
        qz.eval();
        let max_err = qf
            .as_slice::<f32>()
            .iter()
            .zip(qz.as_slice::<f32>().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "max_err={max_err}");

        // Reject wrong length and non-positive factor
        cfg.rope_parameters = Some(serde_json::json!({
            "full_attention": {
                "rope_type": "frequency_factors",
                "factors": [1.0, 1.0]
            }
        }));
        assert!(cfg.rope_spec_for("full_attention").is_err());

        cfg.rope_parameters = Some(serde_json::json!({
            "full_attention": {
                "rope_type": "frequency_factors",
                "factors": [1.0, 0.0, 1e30, 1e30]
            }
        }));
        assert!(cfg.rope_spec_for("full_attention").is_err());
    }
}
