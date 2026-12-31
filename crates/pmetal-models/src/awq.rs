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

impl AwqConfig {
    /// Single-matrix AWQ alpha search using `absmax^2` error weights.
    pub fn search(
        &self,
        weights: &[f32],
        in_features: usize,
        absmax_per_input_channel: &[f32],
        bits: u32,
        group_size: u32,
        symmetric: bool,
    ) -> AwqPlan {
        let col_weight = activation_weights(absmax_per_input_channel);
        self.search_weighted(
            weights,
            in_features,
            absmax_per_input_channel,
            &col_weight,
            bits,
            group_size,
            symmetric,
        )
    }

    /// Single-matrix AWQ alpha search with caller-supplied per-channel weights.
    #[allow(clippy::too_many_arguments)]
    pub fn search_weighted(
        &self,
        weights: &[f32],
        in_features: usize,
        absmax_per_input_channel: &[f32],
        col_weight: &[f32],
        bits: u32,
        group_size: u32,
        symmetric: bool,
    ) -> AwqPlan {
        assert!(in_features > 0 && weights.len().is_multiple_of(in_features));
        let member = [GroupMember {
            weights: MemberData::F32(weights),
            in_features,
            bits,
            group_size,
            symmetric,
            scale_dtype: AwqScaleDtype::Bf16,
        }];
        self.search_group_weighted_curve(&member, absmax_per_input_channel, col_weight)
            .0
    }

    /// Build a fast `alpha = 0.5` plan without sweeping weights.
    pub fn lite(absmax: &[f32]) -> AwqPlan {
        Self::plan_for_alpha(absmax, 0.5)
    }

    /// Build an explicit-alpha plan using the exact `absmax^alpha / geomean` formula.
    pub fn plan_for_alpha(absmax: &[f32], alpha: f32) -> AwqPlan {
        assert!((0.0..=1.0).contains(&alpha), "alpha {alpha} out of 0..=1");
        let scales = absmax_to_scales(absmax, alpha);
        let inverse_scales: Vec<f32> = scales.iter().map(|&s| 1.0 / s).collect();
        AwqPlan {
            alpha,
            scales,
            inverse_scales,
            mse: f32::NAN,
        }
    }

    /// Streaming multi-alpha search over a [`FoldGroup`] using `absmax^2` weights.
    pub fn search_group(&self, members: &[GroupMember<'_>], absmax: &[f32]) -> AwqPlan {
        let col_weight = activation_weights(absmax);
        self.search_group_weighted(members, absmax, &col_weight)
    }

    /// Streaming multi-alpha search over a [`FoldGroup`] with explicit error weights.
    pub fn search_group_weighted(
        &self,
        members: &[GroupMember<'_>],
        absmax: &[f32],
        col_weight: &[f32],
    ) -> AwqPlan {
        self.search_group_weighted_curve(members, absmax, col_weight)
            .0
    }

    /// Streaming row-parallel multi-alpha search returning `(best_plan, curve)`.
    ///
    /// Allocates only `O(in_features + alpha_grid.len())` per worker thread —
    /// never allocates whole-matrix rotated copies.
    pub fn search_group_weighted_curve(
        &self,
        members: &[GroupMember<'_>],
        absmax: &[f32],
        col_weight: &[f32],
    ) -> (AwqPlan, Vec<(f32, f32)>) {
        assert!(
            !members.is_empty(),
            "search_group needs at least one member"
        );
        let in_features = members[0].in_features;
        assert!(in_features > 0);
        assert_eq!(absmax.len(), in_features);
        assert_eq!(col_weight.len(), in_features);
        for m in members {
            assert_eq!(
                m.in_features, in_features,
                "fold group members must share in_features"
            );
            assert!(m.weights.len().is_multiple_of(in_features));
        }
        let total_n: f64 = members.iter().map(|m| m.weights.len() as f64).sum();
        if total_n == 0.0 || self.alpha_grid.is_empty() {
            return (
                AwqPlan {
                    alpha: 0.0,
                    scales: vec![1.0; in_features],
                    inverse_scales: vec![1.0; in_features],
                    mse: 0.0,
                },
                Vec::new(),
            );
        }

        let grid: Vec<(f32, Vec<f32>, Vec<f32>)> = self
            .alpha_grid
            .iter()
            .map(|&alpha| {
                let scales = absmax_to_scales(absmax, alpha);
                let inverse: Vec<f32> = scales.iter().map(|&s| 1.0 / s).collect();
                (alpha, scales, inverse)
            })
            .collect();
        let n_alpha = grid.len();
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(8);

        let mut sse_per_alpha = vec![0.0_f64; n_alpha];
        for m in members {
            let out_features = m.weights.len() / in_features;
            if out_features == 0 {
                continue;
            }
            let step = if self.search_rows > 0 && out_features > self.search_rows {
                (out_features / self.search_rows).max(1)
            } else {
                1
            };
            let rows: Vec<usize> = (0..out_features).step_by(step).collect();
            let worker_count = threads.min(rows.len()).max(1);

            let acc = if worker_count == 1 || rows.len() < 16 {
                score_rows(m, &rows, &grid, col_weight)
            } else {
                let chunk_size = rows.len().div_ceil(worker_count);
                let partials = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(worker_count);
                    for chunk in rows.chunks(chunk_size) {
                        let grid_ref = &grid;
                        handles
                            .push(scope.spawn(move || score_rows(m, chunk, grid_ref, col_weight)));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|_| vec![0.0_f64; n_alpha]))
                        .collect::<Vec<_>>()
                });
                let mut sum = vec![0.0_f64; n_alpha];
                for part in partials {
                    for (dst, val) in sum.iter_mut().zip(part) {
                        *dst += val;
                    }
                }
                sum
            };

            let seen = (rows.len() * in_features) as f64;
            let size = m.weights.len() as f64;
            for (total, part) in sse_per_alpha.iter_mut().zip(acc) {
                *total += (part / seen) * size;
            }
        }

        let evaluated: Vec<(f32, f32)> = grid
            .iter()
            .zip(&sse_per_alpha)
            .map(|((alpha, _, _), &sse)| (*alpha, (sse / total_n) as f32))
            .collect();

        let mut best = AwqPlan {
            alpha: 0.0,
            scales: vec![1.0; in_features],
            inverse_scales: vec![1.0; in_features],
            mse: f32::INFINITY,
        };
        for (k, &(alpha, mse)) in evaluated.iter().enumerate() {
            // Strict `<` retains the smallest alpha on ties (identity `0.0` first).
            if mse < best.mse {
                best = AwqPlan {
                    alpha,
                    scales: grid[k].1.clone(),
                    inverse_scales: grid[k].2.clone(),
                    mse,
                };
            }
        }
        (best, evaluated)
    }
}

fn score_rows(
    member: &GroupMember<'_>,
    rows: &[usize],
    grid: &[(f32, Vec<f32>, Vec<f32>)],
    col_weight: &[f32],
) -> Vec<f64> {
    let in_features = member.in_features;
    let mut row = vec![0.0_f32; in_features];
    let mut rot = vec![0.0_f32; in_features];
    let mut dequant = vec![0.0_f32; in_features];
    let mut acc = vec![0.0_f64; grid.len()];
    for &r in rows {
        member.weights.row_into(r, in_features, &mut row);
        for (k, (_, scales, inverse)) in grid.iter().enumerate() {
            for j in 0..in_features {
                rot[j] = row[j] * scales[j];
            }
            rtn_quant_dequant_row(
                &rot,
                &mut dequant,
                member.bits,
                member.group_size,
                member.symmetric,
                member.scale_dtype,
            );
            let mut err_sum = 0.0_f64;
            for j in 0..in_features {
                let err = (dequant[j] * inverse[j] - row[j]) as f64;
                err_sum += err * err * col_weight[j] as f64;
            }
            acc[k] += err_sum;
        }
    }
    acc
}

/// Group-wise RTN quantize + dequantize one row in place, honoring `bits`,
/// `group_size`, `symmetric`, and `scale_dtype` (`Bf16`/`F16`).
fn rtn_quant_dequant_row(
    src: &[f32],
    dst: &mut [f32],
    bits: u32,
    group_size: u32,
    symmetric: bool,
    scale_dtype: AwqScaleDtype,
) {
    let bits = bits.clamp(1, 8);
    let gs = (group_size as usize).max(1);
    let levels = (1u32 << bits) as f32;
    let max_q = levels - 1.0;
    let half_q = (1u32 << (bits - 1)) as f32;

    for (s_grp, d_grp) in src.chunks(gs).zip(dst.chunks_mut(gs)) {
        if symmetric {
            let max_abs = s_grp.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            let raw_scale = (max_abs / half_q.max(1.0)).max(1e-12);
            let scale = scale_dtype.round_scale(raw_scale);
            let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            let q_min = -half_q;
            let q_max = half_q - 1.0;
            for (&w, out) in s_grp.iter().zip(d_grp.iter_mut()) {
                let q = (w * inv_scale).round().clamp(q_min, q_max);
                *out = q * scale;
            }
        } else {
            let mut w_min = f32::INFINITY;
            let mut w_max = f32::NEG_INFINITY;
            for &w in s_grp {
                if w < w_min {
                    w_min = w;
                }
                if w > w_max {
                    w_max = w;
                }
            }
            if !w_min.is_finite() || !w_max.is_finite() {
                d_grp.fill(0.0);
                continue;
            }
            if w_min == w_max {
                d_grp.fill(w_min);
                continue;
            }
            let scale = scale_dtype.round_scale((w_max - w_min) / max_q);
            let bias = scale_dtype.round_scale(w_min);
            let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            for (&w, out) in s_grp.iter().zip(d_grp.iter_mut()) {
                let q = ((w - bias) * inv_scale).round().clamp(0.0, max_q);
                *out = q * scale + bias;
            }
        }
    }
}

/// Apply forward AWQ scales to a copy of row-major `[out, in_features]` weights.
pub fn awq_apply(weights: &[f32], in_features: usize, scales: &[f32]) -> Vec<f32> {
    let mut out = weights.to_vec();
    scale_columns_in_place(&mut out, in_features, scales);
    out
}

/// `W[i, j] *= s[j]` for a row-major `[out, in_features]` matrix.
pub fn scale_columns_in_place(weights: &mut [f32], in_features: usize, scales: &[f32]) {
    assert_eq!(scales.len(), in_features);
    assert!(weights.len().is_multiple_of(in_features));
    for row in weights.chunks_mut(in_features) {
        for (v, &sj) in row.iter_mut().zip(scales) {
            *v *= sj;
        }
    }
}

/// `W[i, j] *= r[i]` for a row-major `[out, in_features]` matrix.
pub fn scale_rows_in_place(weights: &mut [f32], in_features: usize, row_scales: &[f32]) {
    assert!(weights.len().is_multiple_of(in_features));
    assert_eq!(row_scales.len(), weights.len() / in_features);
    for (row, &ri) in weights.chunks_mut(in_features).zip(row_scales) {
        for v in row.iter_mut() {
            *v *= ri;
        }
    }
}

/// `gamma[j] *= inv[j]` (RMSNorm gain or linear bias folding).
pub fn scale_vec_in_place(vec: &mut [f32], inv: &[f32]) {
    assert_eq!(vec.len(), inv.len());
    for (g, &i) in vec.iter_mut().zip(inv) {
        *g *= i;
    }
}

/// Collapse a consumer-length `inverse_scales` vector onto an upstream channel
/// vector according to `tile` (for `FoldTile::Gqa`, verifies/averages each KV
/// group; for `FoldTile::Identity`, returns `inverse_scales` directly).
pub fn collapse_inverse_for_tile(inverse_scales: &[f32], tile: FoldTile) -> Vec<f32> {
    match tile {
        FoldTile::Identity => inverse_scales.to_vec(),
        FoldTile::Gqa { repeat } => {
            let r = repeat.max(1);
            assert!(
                inverse_scales.len().is_multiple_of(r),
                "GQA inverse_scales len {} not divisible by repeat {r}",
                inverse_scales.len()
            );
            let kv_dim = inverse_scales.len() / r;
            let mut out = vec![0.0_f32; kv_dim];
            // Geometric mean across head-group replicas keeps products balanced.
            for k in 0..kv_dim {
                let mut log_sum = 0.0_f64;
                for h in 0..r {
                    log_sum += (inverse_scales[h * kv_dim + k].max(1e-12) as f64).ln();
                }
                out[k] = (log_sum / r as f64).exp() as f32;
            }
            out
        }
        FoldTile::Period { period } => {
            let p = period.max(1);
            assert!(
                inverse_scales.len().is_multiple_of(p),
                "Period inverse_scales len {} not divisible by period {p}",
                inverse_scales.len()
            );
            let reps = inverse_scales.len() / p;
            let mut out = vec![0.0_f32; p];
            for j in 0..p {
                let mut log_sum = 0.0_f64;
                for r in 0..reps {
                    log_sum += (inverse_scales[r * p + j].max(1e-12) as f64).ln();
                }
                out[j] = (log_sum / reps as f64).exp() as f32;
            }
            out
        }
    }
}

/// Expand an upstream-folded `inv` vector back to consumer length matching `tile`.
pub fn expand_inverse_for_tile(upstream_inv: &[f32], tile: FoldTile) -> Vec<f32> {
    match tile {
        FoldTile::Identity => upstream_inv.to_vec(),
        FoldTile::Gqa { repeat } | FoldTile::Period { period: repeat } => {
            let r = repeat.max(1);
            let mut out = Vec::with_capacity(upstream_inv.len() * r);
            for _ in 0..r {
                out.extend_from_slice(upstream_inv);
            }
            out
        }
    }
}

/// Apply an [`AwqPlan`] to a [`FoldGroup`] in plain `f32` buffers (scaling
/// consumers by `s` and folding `1/s` into the upstream gamma or rows/bias).
pub fn fold_group_apply_f32(
    group: &FoldGroup,
    plan: &AwqPlan,
    consumers: &mut [&mut [f32]],
    upstream: &mut [f32],
    upstream_bias: Option<&mut [f32]>,
    in_features: usize,
    upstream_in_features: usize,
) {
    let eff_inv = collapse_inverse_for_tile(&plan.inverse_scales, group.tile);
    let expanded_inv = expand_inverse_for_tile(&eff_inv, group.tile);
    let eff_scales: Vec<f32> = expanded_inv.iter().map(|&inv| 1.0 / inv).collect();

    for c in consumers.iter_mut() {
        scale_columns_in_place(c, in_features, &eff_scales);
    }
    match group.kind {
        FoldKind::Gamma => scale_vec_in_place(upstream, &eff_inv),
        FoldKind::Rows => {
            let total_rows = upstream.len() / upstream_in_features.max(1);
            let row_start = match group.upstream_rows {
                UpstreamRows::All => 0,
                UpstreamRows::SecondHalf => total_rows / 2,
            };
            let slice_start = row_start * upstream_in_features;
            let slice_end = slice_start + eff_inv.len() * upstream_in_features;
            scale_rows_in_place(
                &mut upstream[slice_start..slice_end],
                upstream_in_features,
                &eff_inv,
            );
            if let Some(bias) = upstream_bias {
                scale_vec_in_place(&mut bias[row_start..row_start + eff_inv.len()], &eff_inv);
            }
        }
    }
}

/// Merge per-channel absmax vectors across tensors consuming the same activation.
/// Returns `(elementwise_max, all_within_rel_tol)`.
pub fn merge_absmax(vectors: &[&[f32]], rel_tol: f32) -> (Vec<f32>, bool) {
    assert!(!vectors.is_empty());
    let n = vectors[0].len();
    let mut out = vec![0.0_f32; n];
    for v in vectors {
        assert_eq!(v.len(), n, "fold-group absmax vectors must share length");
        for (dst, &x) in out.iter_mut().zip(v.iter()) {
            if x > *dst {
                *dst = x;
            }
        }
    }
    let mut agree = true;
    for v in vectors {
        for (&o, &x) in out.iter().zip(v.iter()) {
            if (o - x).abs() > rel_tol * o.abs().max(1e-6) {
                agree = false;
            }
        }
    }
    (out, agree)
}

/// Error weights `absmax_j^2` normalized to mean `1.0`.
pub fn activation_weights(absmax: &[f32]) -> Vec<f32> {
    let eps = 1e-5_f32;
    let raw: Vec<f32> = absmax
        .iter()
        .map(|&a| {
            let v = a.max(eps);
            v * v
        })
        .collect();
    normalize_mean_one(raw)
}

/// Best available error weights: `E[x_j^2]` when present, else `absmax_j^2`.
pub fn activation_weights_from(meansq: Option<&[f32]>, absmax: &[f32]) -> Vec<f32> {
    match meansq {
        Some(m) if m.len() == absmax.len() => {
            let eps = 1e-10_f32;
            normalize_mean_one(m.iter().map(|&v| v.max(eps)).collect())
        }
        _ => activation_weights(absmax),
    }
}

/// Whole-matrix reference reconstruction MSE for tests and validation.
#[allow(clippy::too_many_arguments)]
pub fn rtn_reconstruction_mse(
    original: &[f32],
    rotated: &[f32],
    in_features: usize,
    out_features: usize,
    inverse_scales: &[f32],
    col_weight: &[f32],
    bits: u32,
    group_size: u32,
    symmetric: bool,
    scale_dtype: AwqScaleDtype,
) -> f32 {
    let mut dequant = vec![0.0_f32; in_features];
    let mut sse = 0.0_f64;
    let mut n = 0usize;
    for i in 0..out_features {
        let start = i * in_features;
        let rot_row = &rotated[start..start + in_features];
        let orig_row = &original[start..start + in_features];
        rtn_quant_dequant_row(
            rot_row,
            &mut dequant,
            bits,
            group_size,
            symmetric,
            scale_dtype,
        );
        for j in 0..in_features {
            let err = (dequant[j] * inverse_scales[j] - orig_row[j]) as f64;
            sse += err * err * col_weight[j] as f64;
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { (sse / n as f64) as f32 }
}

/// Summary of AWQ folding applied to a [`crate::dispatcher::DynamicModel`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AwqFoldReport {
    /// Fold groups evaluated and folded with `alpha > 0`.
    pub folded_groups: usize,
    /// Fold groups skipped due to missing calibration stats or non-dense weights.
    pub skipped_groups: usize,
    /// Total consumer projection tensors scaled in place.
    pub scaled_consumers: usize,
}

/// Run streaming AWQ alpha search + exact `FoldGroup` weight folding in place
/// on a [`crate::dispatcher::DynamicModel`] prior to quantization.
pub fn apply_awq_fold_groups_to_model(
    model: &mut crate::dispatcher::DynamicModel,
    profile: &AwqProfile,
    config: &AwqConfig,
    bits: u32,
    group_size: u32,
    groups: &[FoldGroup],
) -> Result<AwqFoldReport, pmetal_runtime::compat::Exception> {
    use pmetal_runtime::compat::{Array, ModuleParametersExt};

    let mut report = AwqFoldReport::default();
    let mut params = model.flatten_params_mut();

    for group in groups {
        let Some(upstream_arr) = params.get(&group.upstream_path).map(|a| (**a).clone()) else {
            report.skipped_groups += 1;
            continue;
        };
        let mut consumer_weight_keys = Vec::with_capacity(group.consumer_paths.len());
        let mut consumer_vecs = Vec::with_capacity(group.consumer_paths.len());
        let mut consumer_shapes = Vec::with_capacity(group.consumer_paths.len());
        let mut consumer_dtypes = Vec::with_capacity(group.consumer_paths.len());
        let mut abs_vecs: Vec<Vec<f32>> = Vec::new();
        let mut ms_vecs: Vec<Vec<f32>> = Vec::new();
        let mut valid = true;
        let mut shared_in = 0usize;

        for cp in &group.consumer_paths {
            let key = format!("{cp}.weight");
            let Some(arr) = params.get(&key) else {
                valid = false;
                break;
            };
            if arr.ndim() != 2 {
                valid = false;
                break;
            }
            let in_dim = arr.dim(1) as usize;
            if shared_in == 0 {
                shared_in = in_dim;
            } else if shared_in != in_dim {
                valid = false;
                break;
            }
            if let Some((abs, ms)) = profile.stats_for(&key)
                && abs.len() == in_dim
            {
                abs_vecs.push(abs.to_vec());
                if let Some(m) = ms
                    && m.len() == in_dim
                {
                    ms_vecs.push(m.to_vec());
                }
            }
            let mut f32_arr = arr.as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32());
            f32_arr.eval();
            let Some(vec) = f32_arr.to_f32_vec(f32_arr.size()) else {
                valid = false;
                break;
            };
            consumer_dtypes.push(arr.dtype());
            consumer_shapes.push(arr.shape().to_vec());
            consumer_vecs.push(vec);
            consumer_weight_keys.push(key);
        }
        if !valid || consumer_vecs.is_empty() || abs_vecs.is_empty() {
            report.skipped_groups += 1;
            continue;
        }
        let abs_refs: Vec<&[f32]> = abs_vecs.iter().map(Vec::as_slice).collect();
        let (absmax, _) = merge_absmax(&abs_refs, 0.25);
        let meansq_opt = if ms_vecs.len() == abs_vecs.len() {
            let ms_refs: Vec<&[f32]> = ms_vecs.iter().map(Vec::as_slice).collect();
            Some(merge_absmax(&ms_refs, 0.25).0)
        } else {
            None
        };
        let col_weight = activation_weights_from(meansq_opt.as_deref(), &absmax);
        let members: Vec<GroupMember<'_>> = consumer_vecs
            .iter()
            .map(|w| GroupMember {
                weights: MemberData::F32(w),
                in_features: shared_in,
                bits,
                group_size,
                symmetric: false,
                scale_dtype: AwqScaleDtype::Bf16,
            })
            .collect();
        let plan = config.search_group_weighted(&members, &absmax, &col_weight);
        if plan.alpha == 0.0 {
            continue;
        }

        let up_dtype = upstream_arr.dtype();
        let up_shape = upstream_arr.shape().to_vec();
        let mut up_f32_arr = upstream_arr.as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32());
        up_f32_arr.eval();
        let Some(mut up_vec) = up_f32_arr.to_f32_vec(up_f32_arr.size()) else {
            report.skipped_groups += 1;
            continue;
        };
        let up_in = if up_shape.len() == 2 {
            up_shape[1] as usize
        } else {
            1
        };
        let expected_up_len = match group.kind {
            FoldKind::Gamma => up_vec.len(),
            FoldKind::Rows => up_vec.len() / up_in.max(1),
        };
        let collapsed_len = match group.tile {
            FoldTile::Identity => plan.inverse_scales.len(),
            FoldTile::Gqa { repeat } => plan.inverse_scales.len() / repeat.max(1),
            FoldTile::Period { period } => period.max(1),
        };
        if (group.kind == FoldKind::Gamma && expected_up_len != collapsed_len)
            || (group.kind == FoldKind::Rows
                && match group.upstream_rows {
                    UpstreamRows::All => expected_up_len != collapsed_len,
                    UpstreamRows::SecondHalf => expected_up_len < collapsed_len * 2,
                })
        {
            report.skipped_groups += 1;
            continue;
        }

        let mut bias_bundle = group.upstream_bias_path.as_ref().and_then(|bp| {
            let arr = params.get(bp)?;
            let dt = arr.dtype();
            let sh = arr.shape().to_vec();
            let mut f32_arr = arr.as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32());
            f32_arr.eval();
            let vec = f32_arr.to_f32_vec(f32_arr.size())?;
            Some((bp.clone(), dt, sh, vec))
        });

        let mut c_refs: Vec<&mut [f32]> = consumer_vecs.iter_mut().map(Vec::as_mut_slice).collect();
        fold_group_apply_f32(
            group,
            &plan,
            &mut c_refs,
            &mut up_vec,
            bias_bundle.as_mut().map(|(_, _, _, v)| v.as_mut_slice()),
            shared_in,
            up_in,
        );

        let mut eval_list: Vec<Array> = Vec::new();
        for ((key, vec), (shape, dt)) in consumer_weight_keys
            .into_iter()
            .zip(consumer_vecs)
            .zip(consumer_shapes.into_iter().zip(consumer_dtypes))
        {
            let arr = Array::from_f32_slice(&vec, &shape).as_dtype(dt.as_i32());
            eval_list.push(arr.clone());
            if let Some(slot) = params.get_mut(&key) {
                **slot = arr;
                report.scaled_consumers += 1;
            }
        }
        let up_new = Array::from_f32_slice(&up_vec, &up_shape).as_dtype(up_dtype.as_i32());
        eval_list.push(up_new.clone());
        if let Some(slot) = params.get_mut(&group.upstream_path) {
            **slot = up_new;
        }
        if let Some((bp, b_dt, b_sh, b_vec)) = bias_bundle {
            let b_new = Array::from_f32_slice(&b_vec, &b_sh).as_dtype(b_dt.as_i32());
            eval_list.push(b_new.clone());
            if let Some(slot) = params.get_mut(&bp) {
                **slot = b_new;
            }
        }
        pmetal_runtime::compat::transforms::eval(eval_list.iter())?;
        report.folded_groups += 1;
    }

    Ok(report)
}

// ---------------------------------------------------------------------------
// Internal scaling & IEEE float16/bfloat16 helpers (zero extra dependencies)
// ---------------------------------------------------------------------------

fn absmax_to_scales(absmax: &[f32], alpha: f32) -> Vec<f32> {
    let eps = 1e-5_f32;
    let raw: Vec<f32> = absmax.iter().map(|&x| x.max(eps).powf(alpha)).collect();
    let log_mean: f64 = raw.iter().map(|&x| (x as f64).ln()).sum::<f64>() / raw.len().max(1) as f64;
    let geo_mean = log_mean.exp() as f32;
    let denom = geo_mean.max(eps);
    raw.into_iter().map(|s| s / denom).collect()
}

fn normalize_mean_one(raw: Vec<f32>) -> Vec<f32> {
    let eps = 1e-10_f32;
    let mean = raw.iter().sum::<f32>() / raw.len().max(1) as f32;
    let denom = mean.max(eps);
    raw.into_iter().map(|w| w / denom).collect()
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x03ff;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -1i32;
        let mut f = frac as u32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03ff;
        let f_exp = ((127 - 15 + 1 + e) as u32) << 23;
        f32::from_bits(sign | f_exp | (f << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | ((frac as u32) << 13))
    } else {
        let f_exp = ((exp as i32 - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | ((frac as u32) << 13))
    }
}

#[inline]
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 31 {
        return sign | 0x7c00;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let shift = (1 - h_exp) as u32;
        let mant = (frac | 0x0080_0000) >> (shift + 13);
        return sign | (mant as u16);
    }
    sign | ((h_exp as u16) << 10) | ((frac >> 13) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((*seed >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }

    fn rmsnorm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        x.iter().zip(gamma).map(|(v, g)| v * inv * g).collect()
    }

    fn matvec(w: &[f32], in_features: usize, x: &[f32]) -> Vec<f32> {
        w.chunks(in_features)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    fn max_rel_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs() / x.abs().max(1e-3))
            .fold(0.0, f32::max)
    }

    #[test]
    fn awq_search_never_worse_than_plain_rtn() {
        let (n_in, n_out) = (64, 16);
        let mut seed = 0xdead_beef_u32;
        let weights: Vec<f32> = (0..n_out * n_in).map(|_| lcg(&mut seed)).collect();
        let absmax = vec![1.0_f32; n_in];
        let cw = activation_weights(&absmax);
        let plan = AwqConfig::default().search(&weights, n_in, &absmax, 4, 64, false);
        let id = vec![1.0_f32; n_in];
        let plain = rtn_reconstruction_mse(
            &weights,
            &weights,
            n_in,
            n_out,
            &id,
            &cw,
            4,
            64,
            false,
            AwqScaleDtype::Bf16,
        );
        assert!(plan.mse <= plain * 1.0001);
    }

    #[test]
    fn awq_helps_salient_channel_at_q2() {
        let n_in = 32;
        let mut weights = vec![10.0_f32; n_in];
        weights[31] = 0.001;
        let mut absmax = vec![0.01_f32; n_in];
        absmax[31] = 100.0;
        let plan = AwqConfig::default().search(&weights, n_in, &absmax, 2, 32, false);
        let cw = activation_weights(&absmax);
        let id = vec![1.0_f32; n_in];
        let plain = rtn_reconstruction_mse(
            &weights,
            &weights,
            n_in,
            1,
            &id,
            &cw,
            2,
            32,
            false,
            AwqScaleDtype::Bf16,
        );
        assert!(plan.mse < plain, "awq={} vs plain={plain}", plan.mse);
    }

    #[test]
    fn streaming_bf16_and_f16_match_f32_and_row_subsample() {
        let (n_in, n_out) = (64, 32);
        let mut seed = 17_u32;
        let raw_vals: Vec<f32> = (0..n_out * n_in).map(|_| lcg(&mut seed)).collect();
        let bf16_vals: Vec<f32> = raw_vals
            .iter()
            .map(|&v| bf16_to_f32(f32_to_bf16(v)))
            .collect();
        let bf16_bytes: Vec<u8> = bf16_vals
            .iter()
            .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
            .collect();
        let f16_vals: Vec<f32> = raw_vals
            .iter()
            .map(|&v| f16_to_f32(f32_to_f16(v)))
            .collect();
        let f16_bytes: Vec<u8> = f16_vals
            .iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect();
        let absmax: Vec<f32> = (0..n_in)
            .map(|j| if j % 8 == 0 { 20.0 } else { 0.5 })
            .collect();
        let cw = activation_weights(&absmax);
        let cfg = AwqConfig::default();

        let (p_f32, c_f32) = cfg.search_group_weighted_curve(
            &[GroupMember {
                weights: MemberData::F32(&bf16_vals),
                in_features: n_in,
                bits: 3,
                group_size: 32,
                symmetric: false,
                scale_dtype: AwqScaleDtype::Bf16,
            }],
            &absmax,
            &cw,
        );
        let (p_bf16, c_bf16) = cfg.search_group_weighted_curve(
            &[GroupMember {
                weights: MemberData::Bf16(&bf16_bytes),
                in_features: n_in,
                bits: 3,
                group_size: 32,
                symmetric: false,
                scale_dtype: AwqScaleDtype::Bf16,
            }],
            &absmax,
            &cw,
        );
        assert_eq!(p_f32.alpha, p_bf16.alpha);
        assert_eq!(c_f32, c_bf16);

        let (p_f16_ref, c_f16_ref) = cfg.search_group_weighted_curve(
            &[GroupMember {
                weights: MemberData::F32(&f16_vals),
                in_features: n_in,
                bits: 4,
                group_size: 32,
                symmetric: false,
                scale_dtype: AwqScaleDtype::F16,
            }],
            &absmax,
            &cw,
        );
        let (p_f16, c_f16) = cfg.search_group_weighted_curve(
            &[GroupMember {
                weights: MemberData::F16(&f16_bytes),
                in_features: n_in,
                bits: 4,
                group_size: 32,
                symmetric: false,
                scale_dtype: AwqScaleDtype::F16,
            }],
            &absmax,
            &cw,
        );
        assert_eq!(p_f16_ref.alpha, p_f16.alpha);
        assert_eq!(c_f16_ref, c_f16);
    }

    #[test]
    fn fold_group_norm_and_biased_down_up_are_fp_exact() {
        let (hidden, inter) = (32, 64);
        let mut seed = 42_u32;
        let gamma: Vec<f32> = (0..hidden).map(|_| 1.0 + 0.3 * lcg(&mut seed)).collect();
        let gate: Vec<f32> = (0..inter * hidden).map(|_| lcg(&mut seed)).collect();
        let up: Vec<f32> = (0..inter * hidden).map(|_| lcg(&mut seed)).collect();
        let b_up: Vec<f32> = (0..inter).map(|_| 0.4 * lcg(&mut seed)).collect();
        let down: Vec<f32> = (0..hidden * inter).map(|_| lcg(&mut seed)).collect();
        let x: Vec<f32> = (0..hidden).map(|_| lcg(&mut seed) * 2.0).collect();

        // 1) Norm -> {gate, up}
        let abs_in: Vec<f32> = (0..hidden)
            .map(|j| if j % 4 == 0 { 12.0 } else { 0.8 })
            .collect();
        let norm_plan = AwqConfig::default().search_group(
            &[
                GroupMember {
                    weights: MemberData::F32(&gate),
                    in_features: hidden,
                    bits: 4,
                    group_size: 32,
                    symmetric: false,
                    scale_dtype: AwqScaleDtype::Bf16,
                },
                GroupMember {
                    weights: MemberData::F32(&up),
                    in_features: hidden,
                    bits: 4,
                    group_size: 32,
                    symmetric: false,
                    scale_dtype: AwqScaleDtype::Bf16,
                },
            ],
            &abs_in,
        );
        let y_ref = rmsnorm(&x, &gamma, 1e-6);
        let g_ref = matvec(&gate, hidden, &y_ref);
        let u_ref = matvec(&up, hidden, &y_ref);

        let (mut g2, mut u2, mut gamma2) = (gate.clone(), up.clone(), gamma.clone());
        let norm_group = FoldGroup {
            name: "norm".into(),
            consumer_paths: vec!["gate".into(), "up".into()],
            upstream_path: "norm.weight".into(),
            upstream_bias_path: None,
            kind: FoldKind::Gamma,
            upstream_rows: UpstreamRows::All,
            tile: FoldTile::Identity,
        };
        fold_group_apply_f32(
            &norm_group,
            &norm_plan,
            &mut [&mut g2, &mut u2],
            &mut gamma2,
            None,
            hidden,
            1,
        );
        let y2 = rmsnorm(&x, &gamma2, 1e-6);
        assert!(max_rel_err(&g_ref, &matvec(&g2, hidden, &y2)) < 1e-4);
        assert!(max_rel_err(&u_ref, &matvec(&u2, hidden, &y2)) < 1e-4);

        // 2) Biased up -> down
        let abs_mid: Vec<f32> = (0..inter)
            .map(|j| if j % 8 == 0 { 16.0 } else { 0.5 })
            .collect();
        let down_plan = AwqConfig::default().search(&down, inter, &abs_mid, 4, 64, false);
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let run_mlp = |uw: &[f32], ub: &[f32], dw: &[f32]| -> Vec<f32> {
            let h: Vec<f32> = matvec(&gate, hidden, &x)
                .iter()
                .zip(matvec(uw, hidden, &x))
                .zip(ub)
                .map(|((g, u), b)| silu(*g) * (u + b))
                .collect();
            matvec(dw, inter, &h)
        };
        let out_ref = run_mlp(&up, &b_up, &down);
        let (mut up_f, mut b_f, mut down_f) = (up.clone(), b_up.clone(), down.clone());
        let down_group = FoldGroup {
            name: "down".into(),
            consumer_paths: vec!["down".into()],
            upstream_path: "up.weight".into(),
            upstream_bias_path: Some("up.bias".into()),
            kind: FoldKind::Rows,
            upstream_rows: UpstreamRows::All,
            tile: FoldTile::Identity,
        };
        fold_group_apply_f32(
            &down_group,
            &down_plan,
            &mut [&mut down_f],
            &mut up_f,
            Some(&mut b_f),
            inter,
            hidden,
        );
        let out_folded = run_mlp(&up_f, &b_f, &down_f);
        assert!(max_rel_err(&out_ref, &out_folded) < 1e-4);
    }

    #[test]
    fn member_data_slice_and_imatrix_profile_conversion() {
        let data: Vec<f32> = (0..2 * 4 * 8).map(|i| i as f32).collect();
        let md = MemberData::F32(&data);
        let expert1 = md.slice(32, 32);
        let mut row = vec![0.0_f32; 8];
        expert1.row_into(1, 8, &mut row);
        assert_eq!(row, vec![40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0]);

        let mut im = pmetal_gguf::imatrix::IMatrix::new();
        im.data
            .insert("blk.0.attn_q.weight".to_string(), vec![1.0, 4.0, 9.0, 16.0]);
        im.ncalls.insert("blk.0.attn_q.weight".to_string(), 1);
        let prof = AwqProfile::from_imatrix(&im, 128);
        let (abs, ms) = prof
            .stats_for("model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        assert_eq!(abs, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(ms.unwrap(), &[1.0, 4.0, 9.0, 16.0]);
    }
}
