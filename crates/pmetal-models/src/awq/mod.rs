//! Streaming Activation-aware Weight Quantization (AWQ) with `FoldGroup` folding.
//!
//! Adapted from BaseRT's `base-awq` design with zero new dependencies:
//! - Streams weights one row at a time from `f32`, little-endian `f16`, or
//!   little-endian `bf16` slices (safe directly over memory-mapped shards without
//!   materializing whole-matrix `f32` copies).
//! - Sweeps a configurable `alpha` grid minimizing activation-weighted output
//!   reconstruction error `sum_j w_j * (Q(W * s)_ij / s_j - W_ij)^2`, where
//!   `s_j = max(absmax_j, eps)^alpha / geomean` and `w_j = E[x_j^2]` (falling
//!   back to `absmax_j^2`).
//! - Folds inverse scales `1 / s` directly into upstream RMSNorm gains or
//!   producer rows/biases ([`FoldGroup`]), yielding **zero runtime kernel
//!   overhead** for Q2–Q4 quantization perplexity improvements.
//! - Supports fused 3-D MoE expert stacks via per-expert calibration vectors
//!   (`per_expert_absmax` / `per_expert_meansq` / `per_expert_rows`) and
//!   [`MemberData::slice`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

mod fold;
mod search;
#[cfg(test)]
mod tests;

pub use fold::{
    AwqFoldReport, activation_weights, activation_weights_from, apply_awq_fold_groups_to_model,
    awq_apply, collapse_inverse_for_tile, expand_inverse_for_tile, fold_group_apply_f32,
    merge_absmax, rtn_reconstruction_mse, scale_columns_in_place, scale_rows_in_place,
    scale_vec_in_place,
};
use search::rtn_quant_dequant_row;
use search::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, normalize_mean_one};

/// Scale element dtype modeled during AWQ RTN search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AwqScaleDtype {
    /// IEEE bfloat16 group scales (default for MLX affine packs).
    #[default]
    Bf16,
    /// IEEE float16 group scales.
    F16,
}

impl AwqScaleDtype {
    #[inline]
    fn round_scale(self, value: f32) -> f32 {
        match self {
            Self::Bf16 => bf16_to_f32(f32_to_bf16(value)),
            Self::F16 => f16_to_f32(f32_to_f16(value)),
        }
    }
}

/// Per-layer activation statistics consumed by AWQ alpha search.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct AwqProfile {
    /// Optional model/tokenizer fingerprint guarding against mismatched profiles.
    pub source_fingerprint: Option<String>,
    /// Number of calibration tokens used to gather the profile.
    pub calib_tokens: usize,
    /// Per-tensor input-channel activation absmax (`len == in_features`).
    pub per_tensor_absmax: BTreeMap<String, Vec<f32>>,
    /// Optional per-tensor mean squared activation `E[x_j^2]` (`len == in_features`).
    #[serde(default)]
    pub per_tensor_meansq: BTreeMap<String, Vec<f32>>,
    /// Per-expert input-channel absmax `[E][K]` for fused 3-D MoE tensors.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_expert_absmax: BTreeMap<String, Vec<Vec<f32>>>,
    /// Per-expert `E[x_j^2]` `[E][K]` for fused 3-D MoE tensors.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_expert_meansq: BTreeMap<String, Vec<Vec<f32>>>,
    /// Routed `(token, slot)` row count per expert `[E]`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_expert_rows: BTreeMap<String, Vec<u64>>,
}

impl AwqProfile {
    /// Build a profile directly from a collected [`pmetal_gguf::imatrix::IMatrix`],
    /// deriving per-channel `E[x_j^2]` and `sqrt(E[x_j^2])` as the absmax proxy.
    pub fn from_imatrix(imatrix: &pmetal_gguf::imatrix::IMatrix, calib_tokens: usize) -> Self {
        let mut per_tensor_absmax = BTreeMap::new();
        let mut per_tensor_meansq = BTreeMap::new();
        for (name, values) in &imatrix.data {
            if values.is_empty() {
                continue;
            }
            let ncall = imatrix.ncalls.get(name).copied().unwrap_or(1).max(1) as f32;
            let inv = 1.0 / ncall;
            let meansq: Vec<f32> = values
                .iter()
                .map(|&v| {
                    let m = v * inv;
                    if m.is_finite() && m > 0.0 { m } else { 0.0 }
                })
                .collect();
            let rms_proxy: Vec<f32> = meansq.iter().map(|&m| m.sqrt()).collect();
            per_tensor_absmax.insert(name.clone(), rms_proxy);
            per_tensor_meansq.insert(name.clone(), meansq);
        }
        Self {
            source_fingerprint: None,
            calib_tokens,
            per_tensor_absmax,
            per_tensor_meansq,
            per_expert_absmax: BTreeMap::new(),
            per_expert_meansq: BTreeMap::new(),
            per_expert_rows: BTreeMap::new(),
        }
    }

    /// Look up `(absmax, optional meansq)` for `tensor_key`, also checking the
    /// mapped GGUF name if the HF key is absent.
    pub fn stats_for(&self, tensor_key: &str) -> Option<(&[f32], Option<&[f32]>)> {
        if let Some(abs) = self.per_tensor_absmax.get(tensor_key) {
            return Some((
                abs,
                self.per_tensor_meansq.get(tensor_key).map(Vec::as_slice),
            ));
        }
        let gguf_key = crate::weight_format::WeightLoader::hf_to_gguf_name(tensor_key);
        let abs = self.per_tensor_absmax.get(&gguf_key)?;
        Some((
            abs,
            self.per_tensor_meansq.get(&gguf_key).map(Vec::as_slice),
        ))
    }
}

/// Configuration for streaming AWQ alpha search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AwqConfig {
    /// Expected calibration token count (for reporting/sanity checks).
    pub calib_tokens: usize,
    /// Candidate `alpha` exponents in `[0, 1]` (default: 21-point grid `0.00..=1.00`).
    pub alpha_grid: Vec<f32>,
    /// Candidate clipping ratios in `[0.50, 1.00]` for optional post-search clipping.
    pub clip_grid: Vec<f32>,
    /// Number of evenly strided rows sampled during alpha search (`0` = all rows).
    #[serde(default)]
    pub search_rows: usize,
}

impl Default for AwqConfig {
    fn default() -> Self {
        Self {
            calib_tokens: 512,
            alpha_grid: (0..=20).map(|i| i as f32 / 20.0).collect(),
            clip_grid: (50..=100).map(|i| i as f32 / 100.0).collect(),
            search_rows: 0,
        }
    }
}

/// Chosen AWQ scaling plan for a single projection or shared [`FoldGroup`].
#[derive(Debug, Clone)]
pub struct AwqPlan {
    /// Selected exponent `alpha`.
    pub alpha: f32,
    /// Per-input-channel forward scale `s = max(absmax, eps)^alpha / geomean`.
    pub scales: Vec<f32>,
    /// Per-input-channel inverse scale `1 / s` folded upstream.
    pub inverse_scales: Vec<f32>,
    /// Weighted reconstruction MSE at `alpha` (`NaN` for `plan_for_alpha` / `lite`).
    pub mse: f32,
}

/// Row-streamed read-only view over a `[out, in]` weight matrix (zero full-matrix copy).
#[derive(Debug, Clone, Copy)]
pub enum MemberData<'a> {
    /// Native `f32` row-major elements.
    F32(&'a [f32]),
    /// Little-endian IEEE `f16` bytes, row-major `[out, in]`.
    F16(&'a [u8]),
    /// Little-endian IEEE `bf16` bytes, row-major `[out, in]`.
    Bf16(&'a [u8]),
}

impl<'a> MemberData<'a> {
    /// Total element count.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(w) => w.len(),
            Self::F16(b) | Self::Bf16(b) => b.len() / 2,
        }
    }

    /// Returns `true` when there are zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Decode row `row_idx` of a `[out, in_features]` matrix into `out`.
    pub fn row_into(&self, row_idx: usize, in_features: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), in_features);
        let start = row_idx * in_features;
        let end = start + in_features;
        match self {
            Self::F32(w) => out.copy_from_slice(&w[start..end]),
            Self::F16(bytes) => {
                for (dst, chunk) in out
                    .iter_mut()
                    .zip(bytes[start * 2..end * 2].as_chunks::<2>().0)
                {
                    *dst = f16_to_f32(u16::from_le_bytes(*chunk));
                }
            }
            Self::Bf16(bytes) => {
                for (dst, chunk) in out
                    .iter_mut()
                    .zip(bytes[start * 2..end * 2].as_chunks::<2>().0)
                {
                    *dst = bf16_to_f32(u16::from_le_bytes(*chunk));
                }
            }
        }
    }

    /// Slice element range `[start, start + len)` (for one expert of `[E, N, K]`).
    pub fn slice(&self, start: usize, len: usize) -> MemberData<'a> {
        match *self {
            Self::F32(w) => Self::F32(&w[start..start + len]),
            Self::F16(b) => Self::F16(&b[start * 2..(start + len) * 2]),
            Self::Bf16(b) => Self::Bf16(&b[start * 2..(start + len) * 2]),
        }
    }
}

/// One consumer weight matrix inside a [`FoldGroup`] search.
#[derive(Debug, Clone, Copy)]
pub struct GroupMember<'a> {
    /// Streaming row-major `[out, in_features]` weights.
    pub weights: MemberData<'a>,
    /// Shared input feature dimension across the fold group.
    pub in_features: usize,
    /// Target quantization bit width (`2..=8`).
    pub bits: u32,
    /// Target quantization group size.
    pub group_size: u32,
    /// Symmetric (`[-q_max, q_max]`) vs affine asymmetric (`[0, 2^b - 1]`).
    pub symmetric: bool,
    /// Scale dtype modeled in the RTN error curve.
    pub scale_dtype: AwqScaleDtype,
}

/// How an AWQ inverse scale `1 / s` is folded into its upstream producer tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoldKind {
    /// Elementwise multiply into an upstream RMSNorm gain vector (`gamma *= inv`).
    Gamma,
    /// Rowwise multiply into an upstream linear weight (`W_up[i, :] *= inv[i]`),
    /// optionally also multiplying its bias vector (`b_up[i] *= inv[i]`).
    Rows,
}

/// Which output rows of an upstream projection receive the folded `1 / s`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpstreamRows {
    /// Every row of the upstream projection (e.g., `up_proj`, `v_proj`).
    #[default]
    All,
    /// Second half of a fused `[gate; up]` projection.
    SecondHalf,
}

/// Tile mapping between consumer input channels and upstream output channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum FoldTile {
    /// 1-to-1 channel correspondence (`upstream.len() == consumer_in`).
    #[default]
    Identity,
    /// GQA attention: `repeat` query heads share one KV head of `v_proj`.
    Gqa { repeat: usize },
    /// Periodic tiling of `period` channels across `consumer_in`.
    Period { period: usize },
}

/// Declarative specification of one AWQ fold group (mirrors BaseRT's `FoldGroup`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldGroup {
    /// Human-readable group identifier (e.g. `"layers.0.attn_in"`).
    pub name: String,
    /// Downstream linear projection paths sharing the same input activation.
    pub consumer_paths: Vec<String>,
    /// Upstream producer tensor path receiving `1 / s` (`input_layernorm`, `up_proj`, `v_proj`, ...).
    pub upstream_path: String,
    /// Optional upstream bias path receiving `1 / s` when `kind == FoldKind::Rows`.
    pub upstream_bias_path: Option<String>,
    /// Whether `upstream_path` is a norm gamma vector or a linear weight matrix.
    pub kind: FoldKind,
    /// Which upstream rows receive the fold (relevant for fused `gate_up_proj`).
    pub upstream_rows: UpstreamRows,
    /// Channel mapping between `consumer_paths` inputs and `upstream_path` outputs.
    pub tile: FoldTile,
}

/// Standard transformer decoder fold groups for `num_layers` layers:
/// 1. `input_layernorm` -> `{q_proj, k_proj, v_proj}` (`FoldKind::Gamma`)
/// 2. `post_attention_layernorm` -> `{gate_proj, up_proj}` (`FoldKind::Gamma`)
/// 3. `up_proj` (+ optional bias) -> `{down_proj}` (`FoldKind::Rows`)
/// 4. `v_proj` (+ optional bias) -> `{o_proj}` (`FoldKind::Rows`, with GQA repeat if `n_heads > n_kv_heads`)
pub fn default_decoder_fold_groups(
    num_layers: usize,
    num_attention_heads: usize,
    num_kv_heads: usize,
) -> Vec<FoldGroup> {
    let v_tile = if num_kv_heads > 0
        && num_attention_heads > num_kv_heads
        && num_attention_heads.is_multiple_of(num_kv_heads)
    {
        FoldTile::Gqa {
            repeat: num_attention_heads / num_kv_heads,
        }
    } else {
        FoldTile::Identity
    };
    let mut groups = Vec::with_capacity(num_layers * 4);
    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        groups.push(FoldGroup {
            name: format!("{p}.attn_norm_qkv"),
            consumer_paths: vec![
                format!("{p}.self_attn.q_proj"),
                format!("{p}.self_attn.k_proj"),
                format!("{p}.self_attn.v_proj"),
            ],
            upstream_path: format!("{p}.input_layernorm.weight"),
            upstream_bias_path: None,
            kind: FoldKind::Gamma,
            upstream_rows: UpstreamRows::All,
            tile: FoldTile::Identity,
        });
        groups.push(FoldGroup {
            name: format!("{p}.ffn_norm_gate_up"),
            consumer_paths: vec![format!("{p}.mlp.gate_proj"), format!("{p}.mlp.up_proj")],
            upstream_path: format!("{p}.post_attention_layernorm.weight"),
            upstream_bias_path: None,
            kind: FoldKind::Gamma,
            upstream_rows: UpstreamRows::All,
            tile: FoldTile::Identity,
        });
        groups.push(FoldGroup {
            name: format!("{p}.ffn_up_down"),
            consumer_paths: vec![format!("{p}.mlp.down_proj")],
            upstream_path: format!("{p}.mlp.up_proj.weight"),
            upstream_bias_path: Some(format!("{p}.mlp.up_proj.bias")),
            kind: FoldKind::Rows,
            upstream_rows: UpstreamRows::All,
            tile: FoldTile::Identity,
        });
        groups.push(FoldGroup {
            name: format!("{p}.attn_v_o"),
            consumer_paths: vec![format!("{p}.self_attn.o_proj")],
            upstream_path: format!("{p}.self_attn.v_proj.weight"),
            upstream_bias_path: Some(format!("{p}.self_attn.v_proj.bias")),
            kind: FoldKind::Rows,
            upstream_rows: UpstreamRows::All,
            tile: v_tile,
        });
    }
    groups
}
