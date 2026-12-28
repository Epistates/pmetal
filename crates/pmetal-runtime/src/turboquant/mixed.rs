//! Mixed-precision TurboQuant: a wider code for the channels that carry the
//! most energy and a narrower one for the rest (the outlier-aware schemes of
//! arXiv:2504.19874, "2.5-bit" and "3.5-bit" caches).
//!
//! # Construction
//!
//! The channels of a vector are split into two groups: the outlier channels at
//! `outlier_bits` and the regular channels at `regular_bits`. Uncompressed
//! tokens (attention sinks and the recent ring) live in one unified
//! [`DenseStore`] in split `[outliers | regular]` channel order, while older
//! tokens are compressed into two [`ColdStore`]s (`cold_outlier` and
//! `cold_regular`), each with its own rotation, codebook, and [`KeyFrame`].
//!
//! # Which channels are outliers
//!
//! Chosen per KV head from the first tokens appended, by the spread of each
//! channel: its variance about the head's mean for keys that are centred
//! (the mean is taken off before quantizing, so it costs the code nothing),
//! its energy otherwise and for values. The channels are put in the order
//! `[outliers | rest]` before the split and back in the original order when
//! the cache is read, so the permutation is invisible outside this type.
//!
//! # Fused Attention
//!
//! [`MixedQuantizedKvCache::compute_attention`] scores both outlier and regular
//! cold groups directly in one fused Metal pass
//! (`turboquant_mixed_attention_partials` + `turboquant_mixed_attention_merge`)
//! without materializing full dequantized KV tensors, falling back cleanly to
//! dense dequantization when a dtype or head geometry exceeds the fused
//! kernel's threadgroup-memory limits.

use std::mem::MaybeUninit;
use std::sync::Arc;

use crate::InlineArray;
use crate::compat::Dtype;
use crate::error::check_last_error;
use crate::inline_array::RawBuf;
use crate::{RuntimeError, RuntimeResult};

use super::attention::plan_blocks;
use super::config::{
    ENCODE_PIECE_TOKENS, FRAME_MIN_TOKENS, TurboQuantConfig, TurboQuantTensorConfig,
};
use super::kernels::param;
use super::state::TurboQuantState;
use super::store::{ColdStore, DenseStore, KeyFrame};

/// Tokens the channel ranking needs to be a spread and not one token's
/// values.
const RANKING_MIN_TOKENS: usize = 16;

/// Metal threadgroup memory budget (32 KiB on Apple Silicon).
const THREADGROUP_MEMORY: usize = 32 * 1024;
/// Per-lane register budget for GQA group sizing.
const REGISTER_BUDGET: usize = 128;
/// Upper bound on query heads per KV head handled in a single kernel launch.
const MAX_GROUPS: usize = 16;
/// Number of int32 entries in the mixed kernel `params` buffer
/// (`params[15]` is `cap_cold_reg`, `params[16]` is `has_batch_meta`).
const MIXED_PARAM_COLD_REG_CAPACITY: usize = 15;
const MIXED_PARAM_HAS_BATCH_META: usize = 16;
const MIXED_PARAM_COUNT: usize = 17;

mod ffi {
    #![allow(unsafe_code)]

    use super::*;

    bridge_extern! {
        pub(super) fn mlx_inline_turboquant_mixed_attention_partials(
            out_acc: *mut RawBuf,
            out_m: *mut RawBuf,
            out_l: *mut RawBuf,
            out_row_shift: *mut RawBuf,
            q: *const RawBuf,
            q_rot: *const RawBuf,
            k_packed_out: *const RawBuf,
            k_scale_out: *const RawBuf,
            k_packed_reg: *const RawBuf,
            k_scale_reg: *const RawBuf,
            v_packed_out: *const RawBuf,
            v_scale_out: *const RawBuf,
            v_packed_reg: *const RawBuf,
            v_scale_reg: *const RawBuf,
            cb_k_out: *const RawBuf,
            cb_k_reg: *const RawBuf,
            cb_v_out: *const RawBuf,
            cb_v_reg: *const RawBuf,
            dense_k: *const RawBuf,
            dense_v: *const RawBuf,
            params: *const RawBuf,
            center: *const RawBuf,
            dim_out: u32,
            dim_reg: u32,
            value_dim_out: u32,
            value_dim_reg: u32,
            key_bits_out: u32,
            key_bits_reg: u32,
            value_bits_out: u32,
            value_bits_reg: u32,
            kv_heads: u32,
            groups: u32,
            n_rows: u32,
            n_kv_rows: u32,
            n_blocks: u32,
        ) -> i32;

        pub(super) fn mlx_inline_turboquant_mixed_attention_partials_batched(
            out_acc: *mut RawBuf,
            out_m: *mut RawBuf,
            out_l: *mut RawBuf,
            out_row_shift: *mut RawBuf,
            q: *const RawBuf,
            q_rot: *const RawBuf,
            k_packed_out: *const RawBuf,
            k_scale_out: *const RawBuf,
            k_packed_reg: *const RawBuf,
            k_scale_reg: *const RawBuf,
            v_packed_out: *const RawBuf,
            v_scale_out: *const RawBuf,
            v_packed_reg: *const RawBuf,
            v_scale_reg: *const RawBuf,
            cb_k_out: *const RawBuf,
            cb_k_reg: *const RawBuf,
            cb_v_out: *const RawBuf,
            cb_v_reg: *const RawBuf,
            dense_k: *const RawBuf,
            dense_v: *const RawBuf,
            params: *const RawBuf,
            center: *const RawBuf,
            batch_meta: *const RawBuf,
            dim_out: u32,
            dim_reg: u32,
            value_dim_out: u32,
            value_dim_reg: u32,
            key_bits_out: u32,
            key_bits_reg: u32,
            value_bits_out: u32,
            value_bits_reg: u32,
            kv_heads: u32,
            groups: u32,
            n_rows: u32,
            n_kv_rows: u32,
            n_blocks: u32,
        ) -> i32;

        pub(super) fn mlx_inline_turboquant_mixed_attention_merge(
            out: *mut RawBuf,
            part_acc: *const RawBuf,
            part_m: *const RawBuf,
            part_l: *const RawBuf,
            inv_rot_out: *const RawBuf,
            inv_rot_reg: *const RawBuf,
            sinks: *const RawBuf,
            row_shift: *const RawBuf,
            params: *const RawBuf,
            value_dim_out: u32,
            value_dim_reg: u32,
            q_heads: u32,
            n_rows: u32,
            n_blocks: u32,
            out_dtype: i32,
        ) -> i32;
    }

    pub(super) struct MixedPartials {
        pub(super) acc: InlineArray,
        pub(super) m: InlineArray,
        pub(super) l: InlineArray,
        pub(super) row_shift: InlineArray,
    }

    pub(super) struct MixedPartialsArgs<'a> {
        pub(super) q: &'a InlineArray,
        pub(super) q_rot: &'a InlineArray,
        pub(super) k_packed_out: &'a InlineArray,
        pub(super) k_scale_out: &'a InlineArray,
        pub(super) k_packed_reg: &'a InlineArray,
        pub(super) k_scale_reg: &'a InlineArray,
        pub(super) v_packed_out: &'a InlineArray,
        pub(super) v_scale_out: &'a InlineArray,
        pub(super) v_packed_reg: &'a InlineArray,
        pub(super) v_scale_reg: &'a InlineArray,
        pub(super) cb_k_out: &'a InlineArray,
        pub(super) cb_k_reg: &'a InlineArray,
        pub(super) cb_v_out: &'a InlineArray,
        pub(super) cb_v_reg: &'a InlineArray,
        pub(super) dense_k: &'a InlineArray,
        pub(super) dense_v: &'a InlineArray,
        pub(super) params: &'a InlineArray,
        pub(super) center: &'a InlineArray,
        pub(super) dim_out: usize,
        pub(super) dim_reg: usize,
        pub(super) value_dim_out: usize,
        pub(super) value_dim_reg: usize,
        pub(super) key_bits_out: u8,
        pub(super) key_bits_reg: u8,
        pub(super) value_bits_out: u8,
        pub(super) value_bits_reg: u8,
        pub(super) kv_heads: usize,
        pub(super) groups: usize,
        pub(super) n_rows: usize,
        pub(super) n_kv_rows: usize,
        pub(super) n_blocks: usize,
    }

    pub(super) fn mixed_attention_partials(
        a: &MixedPartialsArgs<'_>,
    ) -> RuntimeResult<MixedPartials> {
        let mut acc = MaybeUninit::<RawBuf>::uninit();
        let mut m = MaybeUninit::<RawBuf>::uninit();
        let mut l = MaybeUninit::<RawBuf>::uninit();
        let mut row_shift = MaybeUninit::<RawBuf>::uninit();
        // SAFETY: Every input reference points to a live `InlineArray::raw` buffer
        // initialized by MLX, and the C++ bridge always placement-news a valid
        // `mlx::core::array` (or placeholder on error) into each `out_*` slot
        // before returning.
        unsafe {
            mlx_inline_turboquant_mixed_attention_partials(
                acc.as_mut_ptr(),
                m.as_mut_ptr(),
                l.as_mut_ptr(),
                row_shift.as_mut_ptr(),
                &a.q.raw,
                &a.q_rot.raw,
                &a.k_packed_out.raw,
                &a.k_scale_out.raw,
                &a.k_packed_reg.raw,
                &a.k_scale_reg.raw,
                &a.v_packed_out.raw,
                &a.v_scale_out.raw,
                &a.v_packed_reg.raw,
                &a.v_scale_reg.raw,
                &a.cb_k_out.raw,
                &a.cb_k_reg.raw,
                &a.cb_v_out.raw,
                &a.cb_v_reg.raw,
                &a.dense_k.raw,
                &a.dense_v.raw,
                &a.params.raw,
                &a.center.raw,
                a.dim_out as u32,
                a.dim_reg as u32,
                a.value_dim_out as u32,
                a.value_dim_reg as u32,
                u32::from(a.key_bits_out),
                u32::from(a.key_bits_reg),
                u32::from(a.value_bits_out),
                u32::from(a.value_bits_reg),
                a.kv_heads as u32,
                a.groups as u32,
                a.n_rows as u32,
                a.n_kv_rows as u32,
                a.n_blocks as u32,
            );
            let out = MixedPartials {
                acc: InlineArray {
                    raw: acc.assume_init(),
                },
                m: InlineArray {
                    raw: m.assume_init(),
                },
                l: InlineArray {
                    raw: l.assume_init(),
                },
                row_shift: InlineArray {
                    raw: row_shift.assume_init(),
                },
            };
            check_last_error()?;
            Ok(out)
        }
    }

    pub(super) fn mixed_attention_partials_batched(
        a: &MixedPartialsArgs<'_>,
        batch_meta: &InlineArray,
    ) -> RuntimeResult<MixedPartials> {
        let mut acc = MaybeUninit::<RawBuf>::uninit();
        let mut m = MaybeUninit::<RawBuf>::uninit();
        let mut l = MaybeUninit::<RawBuf>::uninit();
        let mut row_shift = MaybeUninit::<RawBuf>::uninit();
        // SAFETY: Same invariants as `mixed_attention_partials`; all inputs
        // are live MLX arrays and the C++ bridge always initializes all four
        // output buffers before returning.
        unsafe {
            mlx_inline_turboquant_mixed_attention_partials_batched(
                acc.as_mut_ptr(),
                m.as_mut_ptr(),
                l.as_mut_ptr(),
                row_shift.as_mut_ptr(),
                &a.q.raw,
                &a.q_rot.raw,
                &a.k_packed_out.raw,
                &a.k_scale_out.raw,
                &a.k_packed_reg.raw,
                &a.k_scale_reg.raw,
                &a.v_packed_out.raw,
                &a.v_scale_out.raw,
                &a.v_packed_reg.raw,
                &a.v_scale_reg.raw,
                &a.cb_k_out.raw,
                &a.cb_k_reg.raw,
                &a.cb_v_out.raw,
                &a.cb_v_reg.raw,
                &a.dense_k.raw,
                &a.dense_v.raw,
                &a.params.raw,
                &a.center.raw,
                &batch_meta.raw,
                a.dim_out as u32,
                a.dim_reg as u32,
                a.value_dim_out as u32,
                a.value_dim_reg as u32,
                u32::from(a.key_bits_out),
                u32::from(a.key_bits_reg),
                u32::from(a.value_bits_out),
                u32::from(a.value_bits_reg),
                a.kv_heads as u32,
                a.groups as u32,
                a.n_rows as u32,
                a.n_kv_rows as u32,
                a.n_blocks as u32,
            );
            let out = MixedPartials {
                acc: InlineArray {
                    raw: acc.assume_init(),
                },
                m: InlineArray {
                    raw: m.assume_init(),
                },
                l: InlineArray {
                    raw: l.assume_init(),
                },
                row_shift: InlineArray {
                    raw: row_shift.assume_init(),
                },
            };
            check_last_error()?;
            Ok(out)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixed_attention_merge(
        partials: &MixedPartials,
        inv_rot_out: &InlineArray,
        inv_rot_reg: &InlineArray,
        sinks: &InlineArray,
        params: &InlineArray,
        value_dim_out: usize,
        value_dim_reg: usize,
        q_heads: usize,
        n_rows: usize,
        n_blocks: usize,
        out_dtype: i32,
    ) -> RuntimeResult<InlineArray> {
        let mut out = MaybeUninit::<RawBuf>::uninit();
        // SAFETY: Same invariants as `mixed_attention_partials`; all input
        // buffers are valid live MLX arrays and `out` is always placement-new'd
        // (or filled with a placeholder on error) by the bridge.
        unsafe {
            mlx_inline_turboquant_mixed_attention_merge(
                out.as_mut_ptr(),
                &partials.acc.raw,
                &partials.m.raw,
                &partials.l.raw,
                &inv_rot_out.raw,
                &inv_rot_reg.raw,
                &sinks.raw,
                &partials.row_shift.raw,
                &params.raw,
                value_dim_out as u32,
                value_dim_reg as u32,
                q_heads as u32,
                n_rows as u32,
                n_blocks as u32,
                out_dtype,
            );
            let out = InlineArray {
                raw: out.assume_init(),
            };
            check_last_error()?;
            Ok(out)
        }
    }
}

/// How one tensor's channels split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Split {
    dim: usize,
    outliers: usize,
    regular_bits: u8,
    outlier_bits: u8,
}

impl Split {
    /// The split of a `dim`-wide tensor. Both groups are a multiple of
    /// `multiple` wide (the kernels read keys four channels at a time) and at
    /// least two channels wide. A uniform tensor splits a quarter off at the
    /// same width: equivalent to leaving it whole, and what lets one
    /// tensor be mixed while the other is not.
    fn resolve(
        what: &str,
        dim: usize,
        config: TurboQuantTensorConfig,
        multiple: usize,
    ) -> RuntimeResult<Self> {
        let floor = multiple.max(2);
        if dim < 2 * floor {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: a {dim}-wide {what} cannot be split into two groups of {floor} or more"
            )));
        }
        let (regular_bits, outlier_bits, wanted) = match config {
            TurboQuantTensorConfig::Uniform { bits } => (bits, bits, dim / 4),
            TurboQuantTensorConfig::Mixed {
                regular_bits,
                outlier_bits,
                outlier_count,
            } => (regular_bits, outlier_bits, outlier_count),
        };
        for bits in [regular_bits, outlier_bits] {
            if !(1..=8).contains(&bits) {
                return Err(RuntimeError::Config(format!(
                    "TurboQuant {what} bits must be in 1..=8, got {bits}"
                )));
            }
        }
        let outliers = (wanted.div_ceil(multiple) * multiple).clamp(floor, dim - floor);
        let outliers = outliers / multiple * multiple;
        if (dim - outliers) % multiple != 0 || dim % multiple != 0 {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: the {what} dimension {dim} must be a multiple of {multiple}"
            )));
        }
        Ok(Self {
            dim,
            outliers,
            regular_bits,
            outlier_bits,
        })
    }

    fn regular(&self) -> usize {
        self.dim - self.outliers
    }
}

/// Both tensors' splits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Plan {
    keys: Split,
    values: Split,
}

impl Plan {
    fn resolve(key_dim: usize, value_dim: usize, config: &TurboQuantConfig) -> RuntimeResult<Self> {
        if matches!(
            (config.keys, config.values),
            (
                TurboQuantTensorConfig::Uniform { .. },
                TurboQuantTensorConfig::Uniform { .. }
            )
        ) {
            return Err(RuntimeError::Config(
                "TurboQuant: a mixed-precision cache needs a mixed key or value configuration"
                    .to_string(),
            ));
        }
        Ok(Self {
            keys: Split::resolve("key", key_dim, config.keys, 4)?,
            values: Split::resolve("value", value_dim, config.values, 1)?,
        })
    }

    /// The configuration of the group of regular (`false`) or outlier
    /// (`true`) channels.
    fn group_config(&self, config: &TurboQuantConfig, outlier: bool) -> TurboQuantConfig {
        let bits = |split: &Split| {
            TurboQuantTensorConfig::uniform(if outlier {
                split.outlier_bits
            } else {
                split.regular_bits
            })
        };
        TurboQuantConfig {
            keys: bits(&self.keys),
            values: bits(&self.values),
            ..*config
        }
    }
}

/// The quantizers of a mixed cache: one [`TurboQuantState`] per channel
/// group. Built once for a model and shared by its layers.
#[derive(Debug, Clone)]
pub struct MixedTurboQuantState {
    plan: Plan,
    regular: Arc<TurboQuantState>,
    outlier: Arc<TurboQuantState>,
}

impl MixedTurboQuantState {
    /// The state for `key_dim`-wide keys and `value_dim`-wide values.
    pub fn new(key_dim: usize, value_dim: usize, config: TurboQuantConfig) -> RuntimeResult<Self> {
        let plan = Plan::resolve(key_dim, value_dim, &config)?;
        let group = |outlier: bool| -> RuntimeResult<Arc<TurboQuantState>> {
            let (k, v) = if outlier {
                (plan.keys.outliers, plan.values.outliers)
            } else {
                (plan.keys.regular(), plan.values.regular())
            };
            Ok(Arc::new(TurboQuantState::new(
                k,
                v,
                plan.group_config(&config, outlier),
            )?))
        };
        Ok(Self {
            plan,
            regular: group(false)?,
            outlier: group(true)?,
        })
    }

    /// Quantizers for the regular-precision channel group.
    pub fn regular(&self) -> &Arc<TurboQuantState> {
        &self.regular
    }

    /// Quantizers for the outlier (higher-precision) channel group.
    pub fn outlier(&self) -> &Arc<TurboQuantState> {
        &self.outlier
    }

    /// Number of key outlier channels.
    pub fn key_outlier_count(&self) -> usize {
        self.plan.keys.outliers
    }

    /// Number of value outlier channels.
    pub fn value_outlier_count(&self) -> usize {
        self.plan.values.outliers
    }
}

/// Where one tensor's channels go: for each KV head, the outliers first.
#[derive(Debug, Clone)]
struct Channels {
    /// `[1, H, 1, D]` int32: `to_split[..., j]` is the channel placed at `j`.
    to_split: InlineArray,
    /// `[1, H, 1, D]` int32: where channel `i` was placed.
    to_original: InlineArray,
}

impl Channels {
    /// Rank the channels of `x` `[B, H, S, D]` by their spread and make the
    /// `outliers` widest of each head the first ones.
    fn rank(x: &InlineArray, outliers: usize, centred: bool) -> RuntimeResult<Self> {
        let (b, h, s, d) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
        let tokens = (b * s) as usize;
        let x = x
            .as_dtype(Dtype::Float32.as_i32())
            .transpose_axes(&[1, 0, 2, 3])
            .reshape(&[h, b * s, d]);
        let energy = x.square().mean_axis(1, false);
        let spread = if centred && tokens >= RANKING_MIN_TOKENS {
            let mean = x.mean_axis(1, false);
            energy.subtract(&mean.multiply(&mean))
        } else {
            energy
        };
        let mut spread = spread;
        let spread = spread.to_f32_vec((h * d) as usize).ok_or_else(|| {
            RuntimeError::Config("TurboQuant: failed to read channel spreads".to_string())
        })?;
        let (h, d) = (h as usize, d as usize);

        let mut to_split = Vec::with_capacity(h * d);
        let mut to_original = vec![0i32; h * d];
        for head in 0..h {
            let row = &spread[head * d..(head + 1) * d];
            let mut order: Vec<usize> = (0..d).collect();
            // Widest first; ties (and NaNs) by index, so the choice is a
            // function of the data alone.
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            let mut chosen = order[..outliers].to_vec();
            let mut rest = order[outliers..].to_vec();
            chosen.sort_unstable();
            rest.sort_unstable();
            for (placed, channel) in chosen.into_iter().chain(rest).enumerate() {
                to_split.push(channel as i32);
                to_original[head * d + channel] = placed as i32;
            }
        }
        let shape = [1, h as i32, 1, d as i32];
        Ok(Self {
            to_split: InlineArray::from_i32_slice_shaped(&to_split, &shape),
            to_original: InlineArray::from_i32_slice_shaped(&to_original, &shape),
        })
    }

    fn gather(index: &InlineArray, x: &InlineArray) -> InlineArray {
        let shape = [x.dim(0), x.dim(1), x.dim(2), x.dim(3)];
        x.take_along_axis(&index.broadcast_to(&shape), 3)
    }

    /// Gather channels of `[B, Hq, 1, D]` where every `groups = Hq / Hkv` query
    /// heads share one KV head's permutation (`index` is `[1, Hkv, 1, D]`).
    fn gather_gqa(index: &InlineArray, x: &InlineArray, kv_heads: usize) -> InlineArray {
        let b = x.dim(0);
        let q_heads = x.dim(1) as usize;
        let groups = q_heads / kv_heads;
        let d = x.dim(3);
        if groups == 1 {
            return Self::gather(index, x);
        }
        let grouped = x.reshape(&[b, kv_heads as i32, groups as i32, d]);
        let idx = index.broadcast_to(&[b, kv_heads as i32, groups as i32, d]);
        grouped
            .take_along_axis(&idx, 3)
            .reshape(&[b, q_heads as i32, 1, d])
    }

    /// `x` with its channels in the order `[outliers | rest]`.
    fn split_order(&self, x: &InlineArray) -> InlineArray {
        Self::gather(&self.to_split, x)
    }

    /// The inverse of [`Self::split_order`].
    fn original_order(&self, x: &InlineArray) -> InlineArray {
        Self::gather(&self.to_original, x)
    }

    /// Permute `[B, Hq, 1, D]` queries into split order under GQA.
    fn split_order_gqa(&self, x: &InlineArray, kv_heads: usize) -> InlineArray {
        Self::gather_gqa(&self.to_split, x, kv_heads)
    }

    /// Permute `[B, Hq, 1, Dv]` attention outputs back to original order under GQA.
    fn original_order_gqa(&self, x: &InlineArray, kv_heads: usize) -> InlineArray {
        Self::gather_gqa(&self.to_original, x, kv_heads)
    }
}

/// Geometry of a populated [`MixedQuantizedKvCache`], fixed by the first append.
#[derive(Debug, Clone, Copy)]
struct MixedLayout {
    batch: usize,
    heads: usize,
    dim: usize,
    value_dim: usize,
    dtype: i32,
}

impl MixedLayout {
    fn kv_rows(&self) -> usize {
        self.batch * self.heads
    }
}

fn cold_nbytes(cold: &ColdStore) -> usize {
    cold.k.packed.nbytes()
        + cold.k.scales.nbytes()
        + cold.v.packed.nbytes()
        + cold.v.scales.nbytes()
        + cold.frame.as_ref().map_or(0, |f| {
            f.center.nbytes() + f.scale.as_ref().map_or(0, InlineArray::nbytes)
        })
}

fn slice_tokens_3d(
    a: &InlineArray,
    kv_rows: usize,
    lo: usize,
    hi: usize,
    width: usize,
) -> InlineArray {
    a.slice(
        &[0, lo as i32, 0],
        &[kv_rows as i32, hi as i32, width as i32],
    )
}

fn split_channels_3d(
    a: &InlineArray,
    kv_rows: usize,
    tokens: usize,
    outliers: usize,
    dim: usize,
) -> (InlineArray, InlineArray) {
    let kv = kv_rows as i32;
    let t = tokens as i32;
    let at = outliers as i32;
    (
        a.slice(&[0, 0, 0], &[kv, t, at]),
        a.slice(&[0, 0, at], &[kv, t, dim as i32]),
    )
}

fn is_kernel_float_dtype(raw: i32) -> bool {
    raw == Dtype::Float32.as_i32()
        || raw == Dtype::Float16.as_i32()
        || raw == Dtype::Bfloat16.as_i32()
}

fn first_visible(
    first_token: usize,
    sink_len: usize,
    cold_len: usize,
    dense_len: usize,
) -> (usize, usize) {
    let cold_first = first_token.saturating_sub(sink_len).min(cold_len);
    let dense_first = if first_token < sink_len {
        first_token
    } else {
        sink_len + first_token.saturating_sub(sink_len + cold_len)
    };
    (cold_first, dense_first.min(dense_len))
}

fn max_mixed_groups(
    dim: usize,
    value_dim: usize,
    key_bits_out: u8,
    key_bits_reg: u8,
    value_bits_out: u8,
    value_bits_reg: u8,
) -> usize {
    let cb_bytes = 4usize
        * ((1usize << key_bits_out)
            + (1usize << key_bits_reg)
            + (1usize << value_bits_out)
            + (1usize << value_bits_reg));
    let avail = THREADGROUP_MEMORY.saturating_sub(cb_bytes);
    let by_memory = avail / (2 * dim.max(1));
    let by_registers = REGISTER_BUDGET / (value_dim.div_ceil(32) + 5);
    by_memory.min(by_registers).min(MAX_GROUPS)
}

/// Mixed-precision compressed KV cache of one attention layer; see the
/// module docs.
#[derive(Debug, Clone)]
pub struct MixedQuantizedKvCache {
    offset: usize,
    config: TurboQuantConfig,
    state: Option<Arc<MixedTurboQuantState>>,
    layout: Option<MixedLayout>,
    channels: Option<(Channels, Channels)>,
    dense: Option<DenseStore>,
    cold_outlier: Option<ColdStore>,
    cold_regular: Option<ColdStore>,
}

impl MixedQuantizedKvCache {
    /// An empty cache that builds its quantizers on the first append.
    ///
    /// The configuration must have a mixed key or value tensor; a uniform one
    /// is a [`QuantizedKvCache`](super::QuantizedKvCache).
    pub fn new(config: TurboQuantConfig) -> Self {
        Self {
            offset: 0,
            config,
            state: None,
            layout: None,
            channels: None,
            dense: None,
            cold_outlier: None,
            cold_regular: None,
        }
    }

    /// An empty cache that uses a state built once for the model.
    pub fn with_state(config: TurboQuantConfig, state: Arc<MixedTurboQuantState>) -> Self {
        let mut cache = Self::new(config);
        cache.state = Some(state);
        cache
    }

    /// Tokens cached.
    pub fn len(&self) -> usize {
        self.offset
    }

    /// True when nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.offset == 0
    }

    /// Tokens held uncompressed: the sinks and the recent ring.
    pub fn hot_len(&self) -> usize {
        self.dense.as_ref().map_or(0, DenseStore::tokens)
    }

    /// Tokens held quantized.
    pub fn cold_len(&self) -> usize {
        self.cold_regular.as_ref().map_or(0, |c| c.len)
    }

    /// Bytes of device memory the cached tokens occupy.
    pub fn nbytes(&self) -> usize {
        let cold_out = self.cold_outlier.as_ref().map_or(0, cold_nbytes);
        let cold_reg = self.cold_regular.as_ref().map_or(0, cold_nbytes);
        let dense = self
            .dense
            .as_ref()
            .map_or(0, |d| d.keys.nbytes() + d.values.nbytes());
        cold_out + cold_reg + dense
    }

    /// Dtype of the uncompressed tokens, once something has been appended.
    pub fn dtype(&self) -> Option<Dtype> {
        self.layout.map(|l| Dtype::from_raw(l.dtype))
    }

    /// Forget every cached token, keeping the configuration and the state.
    pub fn reset(&mut self) {
        self.offset = 0;
        self.layout = None;
        self.channels = None;
        self.dense = None;
        self.cold_outlier = None;
        self.cold_regular = None;
    }

    /// An independent copy that shares storage with this cache until either
    /// side appends.
    pub fn fork(&self) -> Self {
        self.clone()
    }

    /// Append mutable references to every live GPU array backing this cache so
    /// a multi-layer model can evaluate and detach all layers in one batch.
    pub fn collect_gpu_state_mut<'a>(&'a mut self, out: &mut Vec<&'a mut InlineArray>) {
        if let Some(cold) = self.cold_outlier.as_mut() {
            out.extend(cold.arrays_mut());
        }
        if let Some(cold) = self.cold_regular.as_mut() {
            out.extend(cold.arrays_mut());
        }
        if let Some(dense) = self.dense.as_mut() {
            out.extend(dense.arrays_mut());
        }
    }

    /// Cut the lazy graph behind the cached arrays by evaluating them.
    pub fn eval_and_detach_gpu_state(&mut self) {
        let mut pending: Vec<&mut InlineArray> = Vec::new();
        self.collect_gpu_state_mut(&mut pending);
        if !pending.is_empty() {
            crate::inline_array::eval_and_detach_many(&mut pending);
        }
    }

    /// Take back the newest `n` tokens; see [`QuantizedKvCache::truncate`](super::QuantizedKvCache::truncate).
    pub fn truncate(&mut self, n: usize) -> usize {
        let n = n.min(self.offset);
        if n == self.offset {
            self.reset();
            return n;
        }
        let mut left = n;
        if let Some(dense) = self.dense.as_mut() {
            left -= dense.drop_newest_ring(left);
        }
        if let (Some(cold_out), Some(cold_reg)) =
            (self.cold_outlier.as_mut(), self.cold_regular.as_mut())
        {
            let dropped_out = cold_out.drop_newest(left);
            let dropped_reg = cold_reg.drop_newest(left);
            debug_assert_eq!(dropped_out, dropped_reg);
            left -= dropped_reg;
        }
        if let Some(dense) = self.dense.as_mut() {
            left -= dense.drop_newest_sinks(left);
        }
        debug_assert_eq!(left, 0, "{n} tokens taken back from {} cached", self.offset);
        self.offset -= n;
        n
    }

    /// Whether the fused 2-group Metal attention kernels can serve `queries`
    /// over this cache without full KV dequantization.
    pub fn supports_fused_attention(&self, queries: &InlineArray) -> bool {
        let (Some(layout), Some(state), Some(dense)) =
            (self.layout, self.state.as_ref(), self.dense.as_ref())
        else {
            return false;
        };
        if self.channels.is_none() {
            return false;
        }
        let plan = state.plan;
        if plan.keys.outliers == 0
            || plan.keys.regular() == 0
            || !plan.keys.outliers.is_multiple_of(4)
            || !plan.keys.regular().is_multiple_of(4)
            || plan.values.outliers == 0
            || plan.values.regular() == 0
        {
            return false;
        }
        if !is_kernel_float_dtype(queries.dtype_raw())
            || !is_kernel_float_dtype(dense.keys.dtype_raw())
            || !is_kernel_float_dtype(dense.values.dtype_raw())
        {
            return false;
        }
        if 8 * layout.value_dim + 16 > THREADGROUP_MEMORY {
            return false;
        }
        max_mixed_groups(
            layout.dim,
            layout.value_dim,
            state.outlier.keys.bits(),
            state.regular.keys.bits(),
            state.outlier.values.bits(),
            state.regular.values.bits(),
        ) >= 1
    }

    /// Append `[B, H, S, D]` keys and `[B, H, S, Dv]` values.
    pub fn append(&mut self, keys: &InlineArray, values: &InlineArray) -> RuntimeResult<()> {
        if keys.ndim() != 4 || values.ndim() != 4 {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: expected [B, H, S, D] keys and values, got {} and {} dimensions",
                keys.ndim(),
                values.ndim()
            )));
        }
        let (key_dim, value_dim) = (keys.dim(3) as usize, values.dim(3) as usize);
        if self.state.is_none() {
            let state = MixedTurboQuantState::new(key_dim, value_dim, self.config)?;
            self.state = Some(Arc::new(state));
        }
        let state = Arc::clone(self.state.as_ref().ok_or_else(|| {
            RuntimeError::Config("TurboQuant: mixed state missing after initialization".to_string())
        })?);
        let plan = state.plan;
        if (plan.keys.dim, plan.values.dim) != (key_dim, value_dim) {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: the shared state splits {}-wide keys and {}-wide values, \
             the cache is being given {key_dim} and {value_dim}",
                plan.keys.dim, plan.values.dim
            )));
        }
        if keys.dim(2) == 0 {
            return Ok(());
        }
        if keys.dim(1) != values.dim(1)
            || keys.dim(0) != values.dim(0)
            || keys.dim(2) != values.dim(2)
        {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: keys {:?} and values {:?} disagree on batch, heads or length",
                keys.shape(),
                values.shape()
            )));
        }

        let seen = (
            keys.dim(0) as usize,
            keys.dim(1) as usize,
            key_dim,
            value_dim,
        );
        let layout = if let Some(layout) = self.layout {
            if layout.heads != seen.1 {
                return Err(RuntimeError::Config(format!(
                    "TurboQuant: the cache holds {} KV heads, cannot append {:?} keys",
                    layout.heads,
                    keys.shape()
                )));
            }
            if (layout.batch, layout.heads, layout.dim, layout.value_dim) != seen {
                return Err(RuntimeError::Config(format!(
                    "TurboQuant: the cache holds [{}, {}, *, {}] keys and [.., {}] values, \
                 cannot append [{}, {}, *, {}] keys and [.., {}] values",
                    layout.batch,
                    layout.heads,
                    layout.dim,
                    layout.value_dim,
                    seen.0,
                    seen.1,
                    seen.2,
                    seen.3
                )));
            }
            layout
        } else {
            let layout = MixedLayout {
                batch: seen.0,
                heads: seen.1,
                dim: seen.2,
                value_dim: seen.3,
                dtype: keys.dtype_raw(),
            };
            let key_channels = Channels::rank(keys, plan.keys.outliers, self.config.center_keys)?;
            let value_channels = Channels::rank(values, plan.values.outliers, false)?;
            let ring_capacity = self.config.ring_capacity()?;
            self.dense = Some(DenseStore::new(
                layout.kv_rows(),
                layout.dim,
                layout.value_dim,
                layout.dtype,
                self.config.sink_tokens,
                ring_capacity,
            ));
            self.cold_outlier = Some(ColdStore::empty(
                layout.kv_rows(),
                &state.outlier.keys,
                &state.outlier.values,
            ));
            self.cold_regular = Some(ColdStore::empty(
                layout.kv_rows(),
                &state.regular.keys,
                &state.regular.values,
            ));
            self.channels = Some((key_channels, value_channels));
            self.layout = Some(layout);
            layout
        };

        let (keys_split, values_split) = {
            let (key_channels, value_channels) = self.channels.as_ref().ok_or_else(|| {
                RuntimeError::Config("TurboQuant: channel ranking missing".to_string())
            })?;
            let seq = keys.dim(2);
            let kv_rows = layout.kv_rows() as i32;
            let k = key_channels
                .split_order(keys)
                .as_dtype(layout.dtype)
                .reshape(&[kv_rows, seq, layout.dim as i32]);
            let v = value_channels
                .split_order(values)
                .as_dtype(layout.dtype)
                .reshape(&[kv_rows, seq, layout.value_dim as i32]);
            (k, v)
        };

        let seq = keys.dim(2) as usize;
        let kv_rows = layout.kv_rows();
        let (sink_room, ring_capacity, ring_len, window) = {
            let dense = self.dense.as_ref().ok_or_else(|| {
                RuntimeError::Config("TurboQuant: dense store missing".to_string())
            })?;
            (
                dense.sink_room(),
                dense.ring_capacity,
                dense.ring_len,
                self.config.recent_window,
            )
        };

        let to_sink = seq.min(sink_room);
        if to_sink > 0 {
            let dense = self.dense.as_mut().ok_or_else(|| {
                RuntimeError::Config("TurboQuant: dense store missing".to_string())
            })?;
            dense.push(
                &slice_tokens_3d(&keys_split, kv_rows, 0, to_sink, layout.dim),
                &slice_tokens_3d(&values_split, kv_rows, 0, to_sink, layout.value_dim),
                to_sink,
            );
        }

        let rest = seq - to_sink;
        if rest > 0 {
            let rest_k = slice_tokens_3d(&keys_split, kv_rows, to_sink, seq, layout.dim);
            let rest_v = slice_tokens_3d(&values_split, kv_rows, to_sink, seq, layout.value_dim);
            match window {
                None => {
                    let conditioned = self.config.conditions_keys();
                    let need_frame = conditioned
                        && self
                            .cold_regular
                            .as_ref()
                            .is_some_and(|c| c.frame.is_none());
                    if need_frame && ring_len + rest < FRAME_MIN_TOKENS {
                        self.push_ring(&rest_k, &rest_v, rest)?;
                    } else if need_frame && ring_len > 0 {
                        let (prev_k, prev_v) = self
                            .dense
                            .as_mut()
                            .ok_or_else(|| {
                                RuntimeError::Config("TurboQuant: dense store missing".to_string())
                            })?
                            .evict(ring_len);
                        let all_k = prev_k.concatenate_2(&rest_k, 1);
                        let all_v = prev_v.concatenate_2(&rest_v, 1);
                        self.compress(&all_k, &all_v, ring_len + rest)?;
                    } else {
                        self.compress(&rest_k, &rest_v, rest)?;
                    }
                }
                Some(window) => {
                    if ring_len + rest > ring_capacity {
                        if rest >= window {
                            self.evict_ring(ring_len)?;
                            let direct = rest - window;
                            if direct > 0 {
                                self.compress(
                                    &slice_tokens_3d(&rest_k, kv_rows, 0, direct, layout.dim),
                                    &slice_tokens_3d(&rest_v, kv_rows, 0, direct, layout.value_dim),
                                    direct,
                                )?;
                            }
                            self.push_ring(
                                &slice_tokens_3d(&rest_k, kv_rows, direct, rest, layout.dim),
                                &slice_tokens_3d(&rest_v, kv_rows, direct, rest, layout.value_dim),
                                window,
                            )?;
                        } else {
                            self.evict_ring(ring_len + rest - window)?;
                            self.push_ring(&rest_k, &rest_v, rest)?;
                        }
                    } else {
                        self.push_ring(&rest_k, &rest_v, rest)?;
                    }
                }
            }
        }
        self.offset += seq;
        Ok(())
    }

    fn push_ring(
        &mut self,
        keys: &InlineArray,
        values: &InlineArray,
        n: usize,
    ) -> RuntimeResult<()> {
        let dense = self
            .dense
            .as_mut()
            .ok_or_else(|| RuntimeError::Config("TurboQuant: dense store missing".to_string()))?;
        dense.push(keys, values, n);
        Ok(())
    }

    fn evict_ring(&mut self, n: usize) -> RuntimeResult<()> {
        if n == 0 {
            return Ok(());
        }
        let (keys, values) = self
            .dense
            .as_mut()
            .ok_or_else(|| RuntimeError::Config("TurboQuant: dense store missing".to_string()))?
            .evict(n);
        self.compress(&keys, &values, n)
    }

    fn compress(
        &mut self,
        keys_split: &InlineArray,
        values_split: &InlineArray,
        n: usize,
    ) -> RuntimeResult<()> {
        let layout = self.layout.ok_or_else(|| {
            RuntimeError::Config("TurboQuant: layout missing during compress".to_string())
        })?;
        let state = Arc::clone(self.state.as_ref().ok_or_else(|| {
            RuntimeError::Config("TurboQuant: state missing during compress".to_string())
        })?);
        let plan = state.plan;
        let kv_rows = layout.kv_rows();
        let (cold_out, cold_reg) = match (self.cold_outlier.as_mut(), self.cold_regular.as_mut()) {
            (Some(o), Some(r)) => (o, r),
            _ => {
                return Err(RuntimeError::Config(
                    "TurboQuant: cold stores missing during compress".to_string(),
                ));
            }
        };

        cold_out.reserve(&state.outlier.keys, &state.outlier.values, n);
        cold_reg.reserve(&state.regular.keys, &state.regular.values, n);

        let conditioned = self.config.conditions_keys();
        if conditioned && (cold_out.frame.is_none() || cold_reg.frame.is_none()) {
            if n < FRAME_MIN_TOKENS {
                if cold_out.frame.is_none() {
                    cold_out.frame = Some(KeyFrame::calibrate(
                        &InlineArray::zeros(
                            &[kv_rows as i32, 1, plan.keys.outliers as i32],
                            Dtype::Float32.as_i32(),
                        ),
                        false,
                        false,
                    ));
                }
                if cold_reg.frame.is_none() {
                    cold_reg.frame = Some(KeyFrame::calibrate(
                        &InlineArray::zeros(
                            &[kv_rows as i32, 1, plan.keys.regular() as i32],
                            Dtype::Float32.as_i32(),
                        ),
                        false,
                        false,
                    ));
                }
            } else {
                let first = n.min(ENCODE_PIECE_TOKENS);
                let head = slice_tokens_3d(keys_split, kv_rows, 0, first, layout.dim);
                let (head_out, head_reg) =
                    split_channels_3d(&head, kv_rows, first, plan.keys.outliers, layout.dim);
                if cold_out.frame.is_none() {
                    cold_out.frame = Some(KeyFrame::calibrate(
                        &head_out,
                        self.config.center_keys,
                        self.config.scale_key_channels,
                    ));
                }
                if cold_reg.frame.is_none() {
                    cold_reg.frame = Some(KeyFrame::calibrate(
                        &head_reg,
                        self.config.center_keys,
                        self.config.scale_key_channels,
                    ));
                }
            }
        }

        let mut done = 0;
        while done < n {
            let piece = (n - done).min(ENCODE_PIECE_TOKENS);
            let rows = (kv_rows * piece) as i32;
            let k_piece = slice_tokens_3d(keys_split, kv_rows, done, done + piece, layout.dim);
            let v_piece =
                slice_tokens_3d(values_split, kv_rows, done, done + piece, layout.value_dim);
            let (k_out_raw, k_reg_raw) =
                split_channels_3d(&k_piece, kv_rows, piece, plan.keys.outliers, layout.dim);
            let (v_out_raw, v_reg_raw) = split_channels_3d(
                &v_piece,
                kv_rows,
                piece,
                plan.values.outliers,
                layout.value_dim,
            );

            let k_out_in = match &cold_out.frame {
                Some(frame) => frame.apply(&k_out_raw),
                None => k_out_raw,
            }
            .reshape(&[rows, plan.keys.outliers as i32]);
            let k_reg_in = match &cold_reg.frame {
                Some(frame) => frame.apply(&k_reg_raw),
                None => k_reg_raw,
            }
            .reshape(&[rows, plan.keys.regular() as i32]);
            let v_out_in = v_out_raw.reshape(&[rows, plan.values.outliers as i32]);
            let v_reg_in = v_reg_raw.reshape(&[rows, plan.values.regular() as i32]);

            let enc_k_out = state.outlier.keys.encode(&k_out_in)?;
            let enc_v_out = state.outlier.values.encode(&v_out_in)?;
            let enc_k_reg = state.regular.keys.encode(&k_reg_in)?;
            let enc_v_reg = state.regular.values.encode(&v_reg_in)?;

            cold_out.append(
                &state.outlier.keys,
                &state.outlier.values,
                &enc_k_out,
                &enc_v_out,
                piece,
            );
            cold_reg.append(
                &state.regular.keys,
                &state.regular.values,
                &enc_k_reg,
                &enc_v_reg,
                piece,
            );
            if n > ENCODE_PIECE_TOKENS {
                let mut pending = cold_out.arrays_mut();
                pending.extend(cold_reg.arrays_mut());
                crate::inline_array::eval_and_detach_many(&mut pending);
            }
            done += piece;
        }
        Ok(())
    }

    /// Append one token and return the attention output of `queries` over the
    /// whole cache, `[B, Hq, 1, Dv]`. `keys` and `values` are `[B, H, 1, D]`.
    pub fn append_and_compute_attention(
        &mut self,
        queries: &InlineArray,
        keys: &InlineArray,
        values: &InlineArray,
        scale: f32,
    ) -> RuntimeResult<InlineArray> {
        if keys.ndim() != 4 || keys.dim(2) != 1 || values.dim(2) != 1 || queries.dim(2) != 1 {
            return Err(RuntimeError::Config(
                "TurboQuant direct attention requires [B, H, 1, D] single-token decode inputs"
                    .to_string(),
            ));
        }
        self.append(keys, values)?;
        self.compute_attention(queries, scale, 0, None)
    }

    /// Fused 2-group decode attention of `queries` `[B, Hq, 1, D]` over cached
    /// tokens at absolute positions `first_token..` without dequantizing the
    /// packed cold stores (falling back to dense dequantization only when the
    /// configuration or dtype is outside the fused kernel's limits).
    pub fn compute_attention(
        &self,
        queries: &InlineArray,
        scale: f32,
        first_token: usize,
        sink_logits: Option<&InlineArray>,
    ) -> RuntimeResult<InlineArray> {
        let layout = self.layout.ok_or_else(|| {
            RuntimeError::Config("TurboQuant: attention over an empty cache".to_string())
        })?;
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| RuntimeError::Config("TurboQuant: no state".to_string()))?;
        let (key_channels, value_channels) = self
            .channels
            .as_ref()
            .ok_or_else(|| RuntimeError::Config("TurboQuant: no channel plan".to_string()))?;
        if queries.ndim() != 4 || queries.dim(2) != 1 {
            return Err(RuntimeError::Config(format!(
                "TurboQuant decode attention takes [B, Hq, 1, D] queries, got {:?}",
                queries.shape()
            )));
        }
        if queries.dim(0) as usize != layout.batch || queries.dim(3) as usize != layout.dim {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: queries {:?} do not fit a cache of [{}, {}, *, {}]",
                queries.shape(),
                layout.batch,
                layout.heads,
                layout.dim
            )));
        }
        let q_heads = queries.dim(1) as usize;
        if q_heads == 0 || !q_heads.is_multiple_of(layout.heads) {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: {q_heads} query heads is not a multiple of {} KV heads",
                layout.heads
            )));
        }
        let dense = self
            .dense
            .as_ref()
            .ok_or_else(|| RuntimeError::Config("TurboQuant: dense store missing".to_string()))?;

        // Fast path when nothing is quantized yet and nothing is masked:
        // attend directly over the contiguous split-order dense store via MLX SDPA.
        if self.cold_len() == 0 && first_token == 0 && dense.tokens() > 0 {
            let q_split = key_channels.split_order_gqa(queries, layout.heads);
            let out_split =
                self.dense_only_attention(&q_split, scale, sink_logits, layout, dense)?;
            return Ok(value_channels.original_order_gqa(&out_split, layout.heads));
        }

        if !self.supports_fused_attention(queries) {
            return self.dequantize_attention_fallback(queries, scale, first_token, sink_logits);
        }

        let q_split = key_channels.split_order_gqa(queries, layout.heads);
        let out_split = self.fused_decode_attention(
            &q_split,
            scale,
            first_token,
            sink_logits,
            layout,
            state,
            dense,
        )?;
        Ok(value_channels.original_order_gqa(&out_split, layout.heads))
    }

    fn dense_only_attention(
        &self,
        queries_split: &InlineArray,
        scale: f32,
        sink_logits: Option<&InlineArray>,
        layout: MixedLayout,
        dense: &DenseStore,
    ) -> RuntimeResult<InlineArray> {
        let tokens = dense.tokens() as i32;
        let view = |store: &InlineArray, width: usize| -> InlineArray {
            let used = store
                .slice(&[0, 0, 0], &[layout.kv_rows() as i32, tokens, width as i32])
                .reshape(&[
                    layout.batch as i32,
                    layout.heads as i32,
                    tokens,
                    width as i32,
                ]);
            if used.dtype_raw() == queries_split.dtype_raw() {
                used
            } else {
                used.as_dtype(queries_split.dtype_raw())
            }
        };
        let keys = view(&dense.keys, layout.dim);
        let values = view(&dense.values, layout.value_dim);
        let out = match sink_logits {
            None => queries_split.sdpa(&keys, &values, scale, ""),
            Some(sinks) => queries_split.sdpa_with_sinks(
                &keys,
                &values,
                scale,
                "",
                None,
                &sinks.as_dtype(queries_split.dtype_raw()),
            ),
        };
        check_last_error()?;
        Ok(out)
    }

    /// Clean fallback when dims/dtype fall outside the fused Metal kernel limits.
    pub(crate) fn dequantize_attention_fallback(
        &self,
        queries: &InlineArray,
        scale: f32,
        first_token: usize,
        sink_logits: Option<&InlineArray>,
    ) -> RuntimeResult<InlineArray> {
        let total = self.len();
        if first_token >= total {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: no cached token to attend to ({total} cached, attending from position {first_token})"
            )));
        }
        let mut keys = self.dequantize_keys().ok_or_else(|| {
            RuntimeError::Config("TurboQuant: failed to dequantize keys".to_string())
        })?;
        let mut values = self.dequantize_values().ok_or_else(|| {
            RuntimeError::Config("TurboQuant: failed to dequantize values".to_string())
        })?;
        if first_token > 0 {
            let b = keys.dim(0);
            let h = keys.dim(1);
            let t = keys.dim(2);
            keys = keys.slice(&[0, 0, first_token as i32, 0], &[b, h, t, keys.dim(3)]);
            values = values.slice(&[0, 0, first_token as i32, 0], &[b, h, t, values.dim(3)]);
        }
        if keys.dtype_raw() != queries.dtype_raw() {
            keys = keys.as_dtype(queries.dtype_raw());
        }
        if values.dtype_raw() != queries.dtype_raw() {
            values = values.as_dtype(queries.dtype_raw());
        }
        let out = match sink_logits {
            None => queries.sdpa(&keys, &values, scale, ""),
            Some(sinks) => queries.sdpa_with_sinks(
                &keys,
                &values,
                scale,
                "",
                None,
                &sinks.as_dtype(queries.dtype_raw()),
            ),
        };
        check_last_error()?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn fused_decode_attention(
        &self,
        queries_split: &InlineArray,
        scale: f32,
        first_token: usize,
        sink_logits: Option<&InlineArray>,
        layout: MixedLayout,
        state: &MixedTurboQuantState,
        dense: &DenseStore,
    ) -> RuntimeResult<InlineArray> {
        let q_heads = queries_split.dim(1) as usize;
        let groups = q_heads / layout.heads;
        let cap = max_mixed_groups(
            layout.dim,
            layout.value_dim,
            state.outlier.keys.bits(),
            state.regular.keys.bits(),
            state.outlier.values.bits(),
            state.regular.values.bits(),
        );
        if groups <= cap {
            return self.fused_decode_attention_launch(
                queries_split,
                scale,
                first_token,
                sink_logits,
                layout,
                q_heads,
                state,
                dense,
            );
        }

        // Split query heads into equal GQA chunks that fit in LDS and registers.
        let per_launch = (1..=cap)
            .rev()
            .find(|g| groups.is_multiple_of(*g))
            .unwrap_or(1);
        let grouped_queries = queries_split.reshape(&[
            layout.batch as i32,
            layout.heads as i32,
            groups as i32,
            layout.dim as i32,
        ]);
        let mut outputs: Option<InlineArray> = None;
        for part in 0..groups / per_launch {
            let lo = (part * per_launch) as i32;
            let hi = ((part + 1) * per_launch) as i32;
            let sub_q = grouped_queries
                .slice(
                    &[0, 0, lo, 0],
                    &[
                        layout.batch as i32,
                        layout.heads as i32,
                        hi,
                        layout.dim as i32,
                    ],
                )
                .reshape(&[
                    layout.batch as i32,
                    (layout.heads * per_launch) as i32,
                    1,
                    layout.dim as i32,
                ]);
            let sub_sinks = sink_logits.map(|s| {
                s.reshape(&[layout.heads as i32, groups as i32])
                    .slice(&[0, lo], &[layout.heads as i32, hi])
                    .reshape(&[(layout.heads * per_launch) as i32])
            });
            let out = self
                .fused_decode_attention_launch(
                    &sub_q,
                    scale,
                    first_token,
                    sub_sinks.as_ref(),
                    layout,
                    layout.heads * per_launch,
                    state,
                    dense,
                )?
                .reshape(&[
                    layout.batch as i32,
                    layout.heads as i32,
                    per_launch as i32,
                    layout.value_dim as i32,
                ]);
            outputs = Some(match outputs {
                None => out,
                Some(so_far) => so_far.concatenate_2(&out, 2),
            });
        }
        let merged = outputs.ok_or_else(|| {
            RuntimeError::Config("TurboQuant: mixed GQA chunking produced no outputs".to_string())
        })?;
        Ok(merged.reshape(&[
            layout.batch as i32,
            q_heads as i32,
            1,
            layout.value_dim as i32,
        ]))
    }

    #[allow(clippy::too_many_arguments)]
    fn fused_decode_attention_launch(
        &self,
        queries_split: &InlineArray,
        scale: f32,
        first_token: usize,
        sink_logits: Option<&InlineArray>,
        layout: MixedLayout,
        q_heads: usize,
        state: &MixedTurboQuantState,
        dense: &DenseStore,
    ) -> RuntimeResult<InlineArray> {
        let groups = q_heads / layout.heads;
        let n_rows = layout.batch * q_heads;
        let n_kv_rows = layout.kv_rows();
        let cold_out = self.cold_outlier.as_ref().filter(|c| c.len > 0);
        let cold_reg = self.cold_regular.as_ref().filter(|c| c.len > 0);
        let cold_tokens = cold_reg.map_or(0, |c| c.len);
        let dense_tokens = dense.tokens();
        let (cold_first, dense_first) =
            first_visible(first_token, dense.sink_len, cold_tokens, dense_tokens);
        let visible_cold = cold_tokens - cold_first;
        let visible_dense = dense_tokens - dense_first;
        if visible_cold + visible_dense == 0 {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: no cached token to attend to ({} cached, attending from position {first_token})",
                cold_tokens + dense_tokens
            )));
        }
        let block_plan = plan_blocks(visible_cold, visible_dense, n_kv_rows);
        let split_plan = state.plan;
        let dim_out = split_plan.keys.outliers;
        let dim_reg = split_plan.keys.regular();
        let vdim_out = split_plan.values.outliers;
        let vdim_reg = split_plan.values.regular();

        let q_rows = queries_split.reshape(&[n_rows as i32, layout.dim as i32]);
        let q_out = q_rows.slice(&[0, 0], &[n_rows as i32, dim_out as i32]);
        let q_reg = q_rows.slice(&[0, dim_out as i32], &[n_rows as i32, layout.dim as i32]);

        let scale_group_q =
            |q_grp: &InlineArray, grp_dim: usize, cold: Option<&ColdStore>| match cold
                .and_then(|c| c.frame.as_ref())
                .and_then(|f| f.scale.as_ref())
            {
                Some(s) => q_grp
                    .as_dtype(Dtype::Float32.as_i32())
                    .reshape(&[n_kv_rows as i32, groups as i32, grp_dim as i32])
                    .multiply(&s.expand_dims(1))
                    .reshape(&[n_rows as i32, grp_dim as i32]),
                None => q_grp.clone(),
            };
        let q_cold_out = scale_group_q(&q_out, dim_out, cold_out);
        let q_cold_reg = scale_group_q(&q_reg, dim_reg, cold_reg);
        let q_rot_out = state.outlier.keys.rotate(&q_cold_out);
        let q_rot_reg = state.regular.keys.rotate(&q_cold_reg);
        let q_rot = q_rot_out.concatenate_2(&q_rot_reg, 1);

        let placeholder_out;
        let cold_out_arrays = match cold_out {
            Some(c) => c,
            None => {
                placeholder_out =
                    ColdStore::empty(n_kv_rows, &state.outlier.keys, &state.outlier.values);
                &placeholder_out
            }
        };
        let placeholder_reg;
        let cold_reg_arrays = match cold_reg {
            Some(c) => c,
            None => {
                placeholder_reg =
                    ColdStore::empty(n_kv_rows, &state.regular.keys, &state.regular.values);
                &placeholder_reg
            }
        };

        let combined_center = match (
            cold_out.and_then(|c| c.frame.as_ref()),
            cold_reg.and_then(|c| c.frame.as_ref()),
        ) {
            (Some(fo), Some(fr)) => Some(fo.center.concatenate_2(&fr.center, 1)),
            _ => None,
        };

        let mut params = [0i32; MIXED_PARAM_COUNT];
        params[param::COLD_TOKENS] = cold_tokens as i32;
        params[param::SINK_TOKENS] = dense.sink_len as i32;
        params[param::RING_CAPACITY] = dense.ring_capacity.max(1) as i32;
        params[param::RING_START] = dense.ring_start as i32;
        params[param::RING_LENGTH] = dense.ring_len as i32;
        params[param::TOKENS_PER_BLOCK] = block_plan.tokens_per_block as i32;
        params[param::COLD_BLOCKS] = block_plan.cold_blocks as i32;
        params[param::SCALE_BITS] = (scale * std::f32::consts::LOG2_E).to_bits() as i32;
        params[param::COLD_CAPACITY] = cold_out_arrays.capacity as i32;
        params[param::DENSE_CAPACITY] = dense.capacity as i32;
        params[param::TOTAL_BLOCKS] = block_plan.total_blocks as i32;
        params[param::HAS_SINK_LOGITS] = i32::from(sink_logits.is_some());
        params[param::COLD_FIRST] = cold_first as i32;
        params[param::DENSE_FIRST] = dense_first as i32;
        params[param::HAS_CENTER] = i32::from(combined_center.is_some());
        params[MIXED_PARAM_COLD_REG_CAPACITY] = cold_reg_arrays.capacity as i32;
        let params = InlineArray::from_i32_slice(&params);

        let no_center;
        let center_arr = match combined_center.as_ref() {
            Some(c) => c,
            None => {
                no_center = InlineArray::zeros(&[1], Dtype::Float32.as_i32());
                &no_center
            }
        };
        let sink_f32;
        let no_sinks;
        let sinks_arr = match sink_logits {
            Some(s) => {
                sink_f32 = s.as_dtype(Dtype::Float32.as_i32());
                &sink_f32
            }
            None => {
                no_sinks = InlineArray::zeros(&[1], Dtype::Float32.as_i32());
                &no_sinks
            }
        };

        let partials = ffi::mixed_attention_partials(&ffi::MixedPartialsArgs {
            q: &q_rows,
            q_rot: &q_rot,
            k_packed_out: &cold_out_arrays.k.packed,
            k_scale_out: &cold_out_arrays.k.scales,
            k_packed_reg: &cold_reg_arrays.k.packed,
            k_scale_reg: &cold_reg_arrays.k.scales,
            v_packed_out: &cold_out_arrays.v.packed,
            v_scale_out: &cold_out_arrays.v.scales,
            v_packed_reg: &cold_reg_arrays.v.packed,
            v_scale_reg: &cold_reg_arrays.v.scales,
            cb_k_out: state.outlier.keys.codebook_array(),
            cb_k_reg: state.regular.keys.codebook_array(),
            cb_v_out: state.outlier.values.codebook_array(),
            cb_v_reg: state.regular.values.codebook_array(),
            dense_k: &dense.keys,
            dense_v: &dense.values,
            params: &params,
            center: center_arr,
            dim_out,
            dim_reg,
            value_dim_out: vdim_out,
            value_dim_reg: vdim_reg,
            key_bits_out: state.outlier.keys.bits(),
            key_bits_reg: state.regular.keys.bits(),
            value_bits_out: state.outlier.values.bits(),
            value_bits_reg: state.regular.values.bits(),
            kv_heads: layout.heads,
            groups,
            n_rows,
            n_kv_rows,
            n_blocks: block_plan.total_blocks,
        })?;

        let out = ffi::mixed_attention_merge(
            &partials,
            state.outlier.values.rotation_array(),
            state.regular.values.rotation_array(),
            sinks_arr,
            &params,
            vdim_out,
            vdim_reg,
            q_heads,
            n_rows,
            block_plan.total_blocks,
            queries_split.dtype_raw(),
        )?;
        Ok(out.reshape(&[
            layout.batch as i32,
            q_heads as i32,
            1,
            layout.value_dim as i32,
        ]))
    }

    /// Every cached key as `[B, H, T, D]`, in the dtype the keys were appended
    /// in: the sinks and recent tokens exact, the rest dequantized.
    pub fn dequantize_keys(&self) -> Option<InlineArray> {
        self.dequantized(true)
    }

    /// Every cached value as `[B, H, T, Dv]`; see [`Self::dequantize_keys`].
    pub fn dequantize_values(&self) -> Option<InlineArray> {
        self.dequantized(false)
    }

    /// Export zero-copy packed/dense/frame/channel-order arrays and ring
    /// metadata for loading into a batched mixed TurboQuant cache.
    pub fn export_snapshot(&self) -> Option<MixedTurboSnapshot> {
        let layout = self.layout?;
        let state = Arc::clone(self.state.as_ref()?);
        let (k_ch, v_ch) = self.channels.as_ref()?;
        let dense = self.dense.as_ref()?;
        let cold_out = self.cold_outlier.as_ref()?;
        let cold_reg = self.cold_regular.as_ref()?;
        let frame_out = cold_out.frame.as_ref();
        let frame_reg = cold_reg.frame.as_ref();
        Some(MixedTurboSnapshot {
            batch: layout.batch,
            heads: layout.heads,
            dim: layout.dim,
            value_dim: layout.value_dim,
            dtype: layout.dtype,
            offset: self.offset,
            state,
            k_to_split: k_ch.to_split.clone(),
            k_to_original: k_ch.to_original.clone(),
            v_to_split: v_ch.to_split.clone(),
            v_to_original: v_ch.to_original.clone(),
            k_packed_out: cold_out.k.packed.clone(),
            k_scale_out: cold_out.k.scales.clone(),
            v_packed_out: cold_out.v.packed.clone(),
            v_scale_out: cold_out.v.scales.clone(),
            cold_len_out: cold_out.len,
            cold_capacity_out: cold_out.capacity,
            frame_center_out: frame_out.map(|f| f.center.clone()),
            frame_scale_out: frame_out.and_then(|f| f.scale.clone()),
            k_packed_reg: cold_reg.k.packed.clone(),
            k_scale_reg: cold_reg.k.scales.clone(),
            v_packed_reg: cold_reg.v.packed.clone(),
            v_scale_reg: cold_reg.v.scales.clone(),
            cold_len_reg: cold_reg.len,
            cold_capacity_reg: cold_reg.capacity,
            frame_center_reg: frame_reg.map(|f| f.center.clone()),
            frame_scale_reg: frame_reg.and_then(|f| f.scale.clone()),
            dense_keys: dense.keys.clone(),
            dense_values: dense.values.clone(),
            dense_capacity: dense.capacity,
            sink_capacity: dense.sink_capacity,
            sink_len: dense.sink_len,
            ring_capacity: dense.ring_capacity,
            ring_start: dense.ring_start,
            ring_len: dense.ring_len,
        })
    }

    fn dequantized(&self, is_keys: bool) -> Option<InlineArray> {
        if self.offset == 0 {
            return None;
        }
        let layout = self.layout?;
        let state = self.state.as_ref()?;
        let (key_channels, value_channels) = self.channels.as_ref()?;
        let dense = self.dense.as_ref()?;

        let cold_part = match (
            self.cold_outlier.as_ref().filter(|c| c.len > 0),
            self.cold_regular.as_ref().filter(|c| c.len > 0),
        ) {
            (Some(co), Some(cr)) => {
                let (ko, vo) = co
                    .dequantize(&state.outlier.keys, &state.outlier.values)
                    .ok()?;
                let (kr, vr) = cr
                    .dequantize(&state.regular.keys, &state.regular.values)
                    .ok()?;
                let joined = if is_keys {
                    ko.concatenate_2(&kr, 2)
                } else {
                    vo.concatenate_2(&vr, 2)
                };
                Some(joined.as_dtype(layout.dtype))
            }
            _ => None,
        };

        let ordered = dense.ordered().map(|(k, v)| if is_keys { k } else { v });
        let sinks = dense.sink_len;
        let width = if is_keys {
            layout.dim
        } else {
            layout.value_dim
        };
        let kv = layout.kv_rows() as i32;
        let parts: Vec<InlineArray> = match (ordered, cold_part) {
            (Some(all), Some(cold)) => {
                let total = dense.tokens() as i32;
                let sink = all.slice(&[0, 0, 0], &[kv, sinks as i32, width as i32]);
                let ring = all.slice(&[0, sinks as i32, 0], &[kv, total, width as i32]);
                let mut parts = Vec::new();
                if sinks > 0 {
                    parts.push(sink);
                }
                parts.push(cold);
                if total as usize > sinks {
                    parts.push(ring);
                }
                parts
            }
            (Some(all), None) => vec![all],
            (None, Some(cold)) => vec![cold],
            (None, None) => return None,
        };

        let refs: Vec<&InlineArray> = parts.iter().collect();
        let combined = if refs.len() == 1 {
            parts.into_iter().next()?
        } else {
            crate::compat::ops::concatenate_axis(&refs, 1)
        };
        let shaped = combined.reshape(&[
            layout.batch as i32,
            layout.heads as i32,
            self.offset as i32,
            width as i32,
        ]);
        let channels = if is_keys {
            key_channels
        } else {
            value_channels
        };
        Some(channels.original_order(&shaped))
    }
}

/// Zero-copy snapshot of a populated [`MixedQuantizedKvCache`].
#[derive(Debug, Clone)]
pub struct MixedTurboSnapshot {
    pub batch: usize,
    pub heads: usize,
    pub dim: usize,
    pub value_dim: usize,
    pub dtype: i32,
    pub offset: usize,
    pub state: Arc<MixedTurboQuantState>,
    pub k_to_split: InlineArray,
    pub k_to_original: InlineArray,
    pub v_to_split: InlineArray,
    pub v_to_original: InlineArray,
    pub k_packed_out: InlineArray,
    pub k_scale_out: InlineArray,
    pub v_packed_out: InlineArray,
    pub v_scale_out: InlineArray,
    pub cold_len_out: usize,
    pub cold_capacity_out: usize,
    pub frame_center_out: Option<InlineArray>,
    pub frame_scale_out: Option<InlineArray>,
    pub k_packed_reg: InlineArray,
    pub k_scale_reg: InlineArray,
    pub v_packed_reg: InlineArray,
    pub v_scale_reg: InlineArray,
    pub cold_len_reg: usize,
    pub cold_capacity_reg: usize,
    pub frame_center_reg: Option<InlineArray>,
    pub frame_scale_reg: Option<InlineArray>,
    pub dense_keys: InlineArray,
    pub dense_values: InlineArray,
    pub dense_capacity: usize,
    pub sink_capacity: usize,
    pub sink_len: usize,
    pub ring_capacity: usize,
    pub ring_start: usize,
    pub ring_len: usize,
}

/// Raw operand bundle for [`batched_decode_attention_mixed`].
///
/// `queries_split` must already be permuted into `[outliers | regular]` channel
/// order per batch row and KV head.
pub struct MixedBatchedDecodeArgs<'a> {
    pub queries_split: &'a InlineArray,
    pub scale: f32,
    pub state: &'a MixedTurboQuantState,
    pub k_packed_out: &'a InlineArray,
    pub k_scale_out: &'a InlineArray,
    pub v_packed_out: &'a InlineArray,
    pub v_scale_out: &'a InlineArray,
    pub k_packed_reg: &'a InlineArray,
    pub k_scale_reg: &'a InlineArray,
    pub v_packed_reg: &'a InlineArray,
    pub v_scale_reg: &'a InlineArray,
    pub dense_k: &'a InlineArray,
    pub dense_v: &'a InlineArray,
    pub cold_capacity_out: usize,
    pub cold_capacity_reg: usize,
    pub dense_capacity: usize,
    pub ring_capacity: usize,
    pub batch_rows: &'a [super::TurboQuantBatchRow],
    pub center_out: Option<&'a InlineArray>,
    pub center_reg: Option<&'a InlineArray>,
    pub key_scale_out: Option<&'a InlineArray>,
    pub key_scale_reg: Option<&'a InlineArray>,
    pub sink_logits: Option<&'a InlineArray>,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub value_dim: usize,
}

/// Batched decode attention over ragged per-row mixed-precision TurboQuant KV
/// slots using `mlx_inline_turboquant_mixed_attention_partials_batched`.
///
/// Returns `[B, q_heads, 1, value_dim]` in split `[outliers | regular]` channel
/// order; callers scatter back per row using each slot's `v_to_original`.
pub fn batched_decode_attention_mixed(
    args: &MixedBatchedDecodeArgs<'_>,
) -> RuntimeResult<InlineArray> {
    let batch = args.batch_rows.len();
    if batch == 0 {
        return Ok(InlineArray::zeros(
            &[0, args.q_heads as i32, 1, args.value_dim as i32],
            args.queries_split.dtype_raw(),
        ));
    }
    if args.kv_heads == 0 || !args.q_heads.is_multiple_of(args.kv_heads) {
        return Err(RuntimeError::Config(format!(
            "TurboQuant mixed batched: {} query heads is not a multiple of {} KV heads",
            args.q_heads, args.kv_heads
        )));
    }
    let groups = args.q_heads / args.kv_heads;
    let n_rows = batch * args.q_heads;
    let n_kv_rows = batch * args.kv_heads;

    let max_cold = args
        .batch_rows
        .iter()
        .map(|r| (r.n_cold - r.cold_first).max(0) as usize)
        .max()
        .unwrap_or(0);
    let max_dense = args
        .batch_rows
        .iter()
        .map(|r| (r.n_sink + r.ring_len - r.dense_first).max(0) as usize)
        .max()
        .unwrap_or(0);
    let block_plan = plan_blocks(max_cold, max_dense, n_kv_rows);
    let total_blocks = block_plan.total_blocks.max(1);

    let split_plan = args.state.plan;
    let dim_out = split_plan.keys.outliers;
    let dim_reg = split_plan.keys.regular();
    let vdim_out = split_plan.values.outliers;
    let vdim_reg = split_plan.values.regular();

    let q_rows = args
        .queries_split
        .reshape(&[n_rows as i32, args.dim as i32]);
    let q_out = q_rows.slice(&[0, 0], &[n_rows as i32, dim_out as i32]);
    let q_reg = q_rows.slice(&[0, dim_out as i32], &[n_rows as i32, args.dim as i32]);

    let scale_group_q = |q_grp: &InlineArray, grp_dim: usize, key_scale: Option<&InlineArray>| {
        match key_scale {
            Some(s) => q_grp
                .as_dtype(Dtype::Float32.as_i32())
                .reshape(&[n_kv_rows as i32, groups as i32, grp_dim as i32])
                .multiply(&s.expand_dims(1))
                .reshape(&[n_rows as i32, grp_dim as i32]),
            None => q_grp.clone(),
        }
    };
    let q_cold_out = scale_group_q(&q_out, dim_out, args.key_scale_out);
    let q_cold_reg = scale_group_q(&q_reg, dim_reg, args.key_scale_reg);
    let q_rot_out = args.state.outlier.keys.rotate(&q_cold_out);
    let q_rot_reg = args.state.regular.keys.rotate(&q_cold_reg);
    let q_rot = q_rot_out.concatenate_2(&q_rot_reg, 1);

    let combined_center = match (args.center_out, args.center_reg) {
        (Some(co), Some(cr)) => Some(co.concatenate_2(cr, 1)),
        _ => None,
    };
    let batch_meta = super::TurboQuantBatchRow::pack(args.batch_rows);

    let mut params = [0i32; MIXED_PARAM_COUNT];
    params[param::COLD_TOKENS] = max_cold as i32;
    params[param::SINK_TOKENS] = 0;
    params[param::RING_CAPACITY] = args.ring_capacity.max(1) as i32;
    params[param::RING_START] = 0;
    params[param::RING_LENGTH] = max_dense as i32;
    params[param::TOKENS_PER_BLOCK] = block_plan.tokens_per_block as i32;
    params[param::COLD_BLOCKS] = block_plan.cold_blocks as i32;
    params[param::SCALE_BITS] = (args.scale * std::f32::consts::LOG2_E).to_bits() as i32;
    params[param::COLD_CAPACITY] = args.cold_capacity_out as i32;
    params[param::DENSE_CAPACITY] = args.dense_capacity as i32;
    params[param::TOTAL_BLOCKS] = total_blocks as i32;
    params[param::HAS_SINK_LOGITS] = i32::from(args.sink_logits.is_some());
    params[param::COLD_FIRST] = 0;
    params[param::DENSE_FIRST] = 0;
    params[param::HAS_CENTER] = i32::from(combined_center.is_some());
    params[MIXED_PARAM_COLD_REG_CAPACITY] = args.cold_capacity_reg as i32;
    params[MIXED_PARAM_HAS_BATCH_META] = 1;
    let params = InlineArray::from_i32_slice(&params);

    let no_center;
    let center_arr = match combined_center.as_ref() {
        Some(c) => c,
        None => {
            no_center = InlineArray::zeros(&[1], Dtype::Float32.as_i32());
            &no_center
        }
    };
    let sink_f32;
    let no_sinks;
    let sinks_arr = match args.sink_logits {
        Some(s) => {
            sink_f32 = s.as_dtype(Dtype::Float32.as_i32());
            &sink_f32
        }
        None => {
            no_sinks = InlineArray::zeros(&[1], Dtype::Float32.as_i32());
            &no_sinks
        }
    };

    let partials = ffi::mixed_attention_partials_batched(
        &ffi::MixedPartialsArgs {
            q: &q_rows,
            q_rot: &q_rot,
            k_packed_out: args.k_packed_out,
            k_scale_out: args.k_scale_out,
            k_packed_reg: args.k_packed_reg,
            k_scale_reg: args.k_scale_reg,
            v_packed_out: args.v_packed_out,
            v_scale_out: args.v_scale_out,
            v_packed_reg: args.v_packed_reg,
            v_scale_reg: args.v_scale_reg,
            cb_k_out: args.state.outlier.keys.codebook_array(),
            cb_k_reg: args.state.regular.keys.codebook_array(),
            cb_v_out: args.state.outlier.values.codebook_array(),
            cb_v_reg: args.state.regular.values.codebook_array(),
            dense_k: args.dense_k,
            dense_v: args.dense_v,
            params: &params,
            center: center_arr,
            dim_out,
            dim_reg,
            value_dim_out: vdim_out,
            value_dim_reg: vdim_reg,
            key_bits_out: args.state.outlier.keys.bits(),
            key_bits_reg: args.state.regular.keys.bits(),
            value_bits_out: args.state.outlier.values.bits(),
            value_bits_reg: args.state.regular.values.bits(),
            kv_heads: args.kv_heads,
            groups,
            n_rows,
            n_kv_rows,
            n_blocks: total_blocks,
        },
        &batch_meta,
    )?;

    let out = ffi::mixed_attention_merge(
        &partials,
        args.state.outlier.values.rotation_array(),
        args.state.regular.values.rotation_array(),
        sinks_arr,
        &params,
        vdim_out,
        vdim_reg,
        args.q_heads,
        n_rows,
        total_blocks,
        args.queries_split.dtype_raw(),
    )?;
    Ok(out.reshape(&[batch as i32, args.q_heads as i32, 1, args.value_dim as i32]))
}

#[cfg(test)]
mod fused_attention_tests {
    use super::*;
    use crate::turboquant::reference_tests::{Workload, relative_error, to_host};

    fn dense_sdpa_reference(
        cache: &MixedQuantizedKvCache,
        queries: &InlineArray,
        scale: f32,
        first_token: usize,
        sink_logits: Option<&InlineArray>,
    ) -> Vec<f64> {
        let out = cache
            .dequantize_attention_fallback(queries, scale, first_token, sink_logits)
            .expect("reference dequantized attention");
        to_host(&out).into_iter().map(f64::from).collect()
    }

    #[test]
    fn fused_mixed_q2_5_and_q3_5_match_dequantized_reference() {
        let (batch, q_heads, kv_heads, seq, dim) = (2usize, 8usize, 2usize, 320usize, 64usize);
        let w = Workload::lopsided(batch, q_heads, kv_heads, seq, dim, 901);
        let queries = w.queries_array();
        let scale = w.scale();

        for (name, cfg) in [
            (
                "Q2.5",
                TurboQuantConfig::preset_q2_5(dim)
                    .with_recent_window(Some(32))
                    .with_sink_tokens(4),
            ),
            (
                "Q3.5",
                TurboQuantConfig::preset_q3_5(dim)
                    .with_recent_window(Some(32))
                    .with_sink_tokens(4),
            ),
            (
                "Q2.5_unconditioned",
                TurboQuantConfig::preset_q2_5(dim)
                    .with_recent_window(Some(16))
                    .with_sink_tokens(4)
                    .with_center_keys(false)
                    .with_scale_key_channels(false),
            ),
        ] {
            let mut cache = MixedQuantizedKvCache::new(cfg);
            cache
                .append(
                    &w.kv_slice(false, 0, seq - 1),
                    &w.kv_slice(true, 0, seq - 1),
                )
                .unwrap();
            assert!(cache.cold_len() > 0, "{name}: expected cold tokens");
            assert!(
                cache.supports_fused_attention(&queries),
                "{name}: should use fused kernel"
            );

            let fused = cache
                .append_and_compute_attention(
                    &queries,
                    &w.kv_slice(false, seq - 1, seq),
                    &w.kv_slice(true, seq - 1, seq),
                    scale,
                )
                .expect("fused append_and_compute_attention");
            assert_eq!(
                fused.shape(),
                &[batch as i32, q_heads as i32, 1, dim as i32]
            );
            let got = to_host(&fused);
            let want = dense_sdpa_reference(&cache, &queries, scale, 0, None);
            let err = relative_error(&got, &want);
            assert!(
                err < 5e-3,
                "{name}: fused mixed decode attention drifted from dequantized reference (rel err {err:.6})"
            );
        }
        crate::check_unobserved_error().unwrap();
    }

    #[test]
    fn fused_mixed_handles_window_sinks_asymmetric_dims_and_bf16() {
        let (batch, q_heads, kv_heads, seq, k_dim, v_dim) =
            (1usize, 6usize, 2usize, 220usize, 64usize, 48usize);
        let w = Workload::lopsided(batch, q_heads, kv_heads, seq, k_dim, 902);
        let k_all = w.kv_slice(false, 0, seq).as_dtype(Dtype::Bfloat16.as_i32());
        let v_full = w.kv_slice(true, 0, seq);
        let v_all = v_full
            .slice(
                &[0, 0, 0, 0],
                &[batch as i32, kv_heads as i32, seq as i32, v_dim as i32],
            )
            .as_dtype(Dtype::Bfloat16.as_i32());
        let queries = w.queries_array().as_dtype(Dtype::Bfloat16.as_i32());
        let scale = w.scale();

        let cfg = TurboQuantConfig::mixed(2, 4, 16, 3, 5, 12)
            .with_recent_window(Some(24))
            .with_sink_tokens(4);
        let mut cache = MixedQuantizedKvCache::new(cfg);
        cache.append(&k_all, &v_all).unwrap();
        assert!(cache.cold_len() > 0);
        assert!(cache.supports_fused_attention(&queries));

        let sink_logits =
            InlineArray::from_f32_slice(&[0.5, -0.25, 1.25, 0.0, -0.75, 0.4], &[q_heads as i32]);
        for first_token in [0usize, 2, 4, 80, seq - 10] {
            let fused = cache
                .compute_attention(&queries, scale, first_token, Some(&sink_logits))
                .expect("fused mixed attention with window + sinks");
            assert_eq!(fused.dtype_raw(), Dtype::Bfloat16.as_i32());
            assert_eq!(
                fused.shape(),
                &[batch as i32, q_heads as i32, 1, v_dim as i32]
            );
            let got = to_host(&fused);
            let want =
                dense_sdpa_reference(&cache, &queries, scale, first_token, Some(&sink_logits));
            let err = relative_error(&got, &want);
            assert!(
                err < 2e-2,
                "first_token={first_token}: fused bf16 asymmetric mixed attention rel err {err:.6}"
            );
        }
        crate::check_unobserved_error().unwrap();
    }

    #[test]
    fn mixed_dense_only_fast_path_matches_reference() {
        let (batch, q_heads, kv_heads, seq, dim) = (1usize, 4usize, 2usize, 20usize, 64usize);
        let w = Workload::lopsided(batch, q_heads, kv_heads, seq, dim, 903);
        let cfg = TurboQuantConfig::preset_q3_5(dim)
            .with_recent_window(Some(64))
            .with_sink_tokens(4);
        let mut cache = MixedQuantizedKvCache::new(cfg);
        cache
            .append(&w.kv_slice(false, 0, seq), &w.kv_slice(true, 0, seq))
            .unwrap();
        assert_eq!(cache.cold_len(), 0);
        let queries = w.queries_array();
        let scale = w.scale();
        let fast = cache.compute_attention(&queries, scale, 0, None).unwrap();
        let want = dense_sdpa_reference(&cache, &queries, scale, 0, None);
        let err = relative_error(&to_host(&fast), &want);
        assert!(err < 1e-5, "dense-only fast path rel err {err:.6}");
        crate::check_unobserved_error().unwrap();
    }
}
