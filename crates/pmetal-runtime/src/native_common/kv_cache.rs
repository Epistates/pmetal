//! KV cache allocation and growth primitives shared by the native
//! architectures.
//!
//! ## Growth policy
//!
//! Every native architecture grew its KV cache slightly differently before
//! this module landed:
//!
//! * `qwen3_native` rounded `next` up to the next 256-token chunk and grew
//!   to that target in a single `kv_cache_append`.
//! * `gpt_oss_native`, `llama4_native`, and `deepseek_native` grew by a
//!   *fixed* 256-token chunk per call, which silently undersized the buffer
//!   when a single forward pass needed more than 256 new tokens (e.g. a
//!   long-context prefill following a short warmup).
//!
//! The shared policy implemented here:
//!
//! 1. Round `next` up to the nearest [`CHUNK_TOKENS`]-token chunk to amortise
//!    MLX graph-node bookkeeping over multi-token prefills and steady-state
//!    decode.
//! 2. On growth, take `max(allocated * 2, round_up(next))` so a long prefill
//!    triggers at most `O(log(N))` `kv_cache_append` calls instead of `O(N)`
//!    — a measurable wall-clock win on llama4 / gpt_oss long-context prefill
//!    and a structural fix for the 256-cap bug above.
//!
//! All helpers operate on `Option<InlineArray>` slots in place; callers never
//! see the intermediate `take`/replace dance.

use std::sync::Arc;

use crate::InlineArray;
use crate::inline_array as bridge;
use crate::turboquant::{QuantizedKvCache, TurboQuantConfig, TurboQuantState};

/// Capacity-rounding chunk in tokens. Matches the historical qwen3 alloc
/// stride. Exported so call sites can audit the rounding decision and so the
/// constant has exactly one source of truth.
pub const CHUNK_TOKENS: i32 = 256;

/// Round a token count up to the nearest [`CHUNK_TOKENS`]-token boundary.
#[inline]
pub fn round_up_to_chunk(n: i32) -> i32 {
    debug_assert!(n >= 0, "round_up_to_chunk: negative token count");
    // A final partial chunk may extend past the backend's dimension limit.
    // Saturate the result, never the input to the division (which rounds down).
    let chunk = i64::from(CHUNK_TOKENS);
    let rounded = ((i64::from(n) + chunk - 1) / chunk) * chunk;
    rounded.min(i64::from(i32::MAX)) as i32
}

/// Growth strategy for [`next_capacity`] / [`alloc_or_grow_kv`].
///
/// The native architectures use two distinct call patterns:
///
/// * **AmortizedChunked** — incremental append from inside an attention
///   forward pass. Called many times during a decode/prefill loop; rounding
///   up and doubling on growth keeps `kv_cache_append` count in `O(log N)`.
/// * **Exact** — one-shot reservation when the final size is known up front
///   (e.g. `NativeCache::reserve_decode_inputs` before a bounded generation
///   run). Allocates exactly what was asked for so we don't burn memory on
///   short generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrowthPolicy {
    /// Exact target capacity with no rounding or doubling.
    Exact,
    /// Round `next` up to [`CHUNK_TOKENS`], at least double on growth.
    AmortizedChunked,
}

/// Compute the target capacity for a cache that must hold `next` tokens given
/// `allocated` already in place. See [`GrowthPolicy`] for behaviour.
#[inline]
pub fn next_capacity(policy: GrowthPolicy, allocated: Option<i32>, next: i32) -> Option<i32> {
    match policy {
        GrowthPolicy::Exact => match allocated {
            None => Some(next),
            Some(alloc) if next > alloc => Some(next),
            Some(_) => None,
        },
        GrowthPolicy::AmortizedChunked => {
            let target = round_up_to_chunk(next);
            match allocated {
                None => Some(target),
                Some(alloc) if next > alloc => Some(alloc.saturating_mul(2).max(target)),
                Some(_) => None,
            }
        }
    }
}

/// Mixed-bit configuration for TurboQuant v2 presets (Q2.5, Q3.5).
///
/// Splits head dimensions into outlier channels (top 25% by magnitude) and
/// regular channels, quantizing each at different bit widths. The channel
/// permutation is absorbed into projection weights at load time for zero
/// runtime overhead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixedBitConfig {
    /// Number of outlier channels per head (quantized at higher bits).
    pub outlier_count: i32,
    /// Bit width for outlier channels (e.g., 3 for Q2.5, 4 for Q3.5).
    pub outlier_bits: u8,
    /// Bit width for regular channels (e.g., 2 for Q2.5, 3 for Q3.5).
    pub regular_bits: u8,
}

/// Configuration for zero-overhead affine KV cache quantization shared across
/// native inference engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantCacheConfig {
    pub bits: u8,
    pub group_size: i32,
    /// Mixed-bit mode (TurboQuant v2). When set, `bits` is ignored and the
    /// outlier/regular split is used instead. Channel permutation must be
    /// applied to projection weights at load time via `apply_outlier_permutation`.
    pub mixed_bit: Option<MixedBitConfig>,
    /// QJL residual correction for keys at Q2-Q3.
    ///
    /// When true, the uniform quantized path computes a 1-bit sign vector on
    /// the quantization residual and stores it in `KvLayerCache::qjl_signs`.
    /// At SDPA time, a correction term is added to attention scores to make
    /// the inner product estimate unbiased. Only active for bits <= 3 and
    /// uniform quantization (not mixed-bit).
    pub qjl: bool,
}

/// Unified KV-cache storage configuration shared across native engines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SharedKvConfig {
    /// Standard dense model-dtype pre-allocated KV buffers.
    #[default]
    Dense,
    /// Zero-overhead affine group quantization (uniform or mixed-bit).
    Affine(QuantCacheConfig),
    /// Rotation-based TurboQuant KV compression.
    TurboQuant(TurboQuantConfig),
}

impl SharedKvConfig {
    /// Standard dense model-dtype cache configuration.
    #[inline]
    pub const fn dense() -> Self {
        Self::Dense
    }

    /// Affine quantized cache configuration.
    #[inline]
    pub const fn affine(config: QuantCacheConfig) -> Self {
        Self::Affine(config)
    }

    /// TurboQuant compressed cache configuration.
    #[inline]
    pub const fn turboquant(config: TurboQuantConfig) -> Self {
        Self::TurboQuant(config)
    }

    /// Return the affine quantization configuration when in [`Self::Affine`] mode.
    #[inline]
    pub const fn quant_config(self) -> Option<QuantCacheConfig> {
        match self {
            Self::Affine(cfg) => Some(cfg),
            Self::Dense | Self::TurboQuant(_) => None,
        }
    }

    /// Return the TurboQuant configuration when in [`Self::TurboQuant`] mode.
    #[inline]
    pub const fn turboquant_config(self) -> Option<TurboQuantConfig> {
        match self {
            Self::TurboQuant(cfg) => Some(cfg),
            Self::Dense | Self::Affine(_) => None,
        }
    }
}

/// Allocate or grow a paired `[B, H, T, head_dim]` KV buffer set in place.
///
/// On first call (both `keys` and `values` are `None`) this allocates fresh
/// zero-initialised buffers sized according to [`next_capacity`]. On
/// subsequent calls it grows the buffers in place via `kv_cache_append`
/// along the time axis. No-op if the existing capacity already covers `next`.
///
/// `head_count` is the cache head count (`n_kv_heads` for GQA-aware caches),
/// `head_dim` is the per-head feature dim. `dtype` is the MLX integer dtype
/// code (`crate::compat::Dtype::*.as_i32()`).
#[allow(clippy::too_many_arguments)]
pub fn alloc_or_grow_kv(
    policy: GrowthPolicy,
    keys: &mut Option<InlineArray>,
    values: &mut Option<InlineArray>,
    batch: i32,
    head_count: i32,
    next: i32,
    head_dim: i32,
    dtype: i32,
) {
    alloc_or_grow_kv_asymmetric(
        policy, keys, values, batch, head_count, next, head_dim, head_dim, dtype,
    );
}

/// Allocate or grow a paired `[B, H, T, hd_k]` / `[B, H, T, hd_v]` KV buffer
/// set in place, supporting distinct key and value head dimensions.
#[allow(clippy::too_many_arguments)]
pub fn alloc_or_grow_kv_asymmetric(
    policy: GrowthPolicy,
    keys: &mut Option<InlineArray>,
    values: &mut Option<InlineArray>,
    batch: i32,
    head_count: i32,
    next: i32,
    head_dim_k: i32,
    head_dim_v: i32,
    dtype: i32,
) {
    alloc_or_grow_buffer(policy, keys, next, 2, dtype, |cap| {
        [batch, head_count, cap, head_dim_k]
    });
    alloc_or_grow_buffer(policy, values, next, 2, dtype, |cap| {
        [batch, head_count, cap, head_dim_v]
    });
}

/// Reserve room for `additional_tokens` on an already-initialized dense
/// `(keys, values)` layer pair using [`GrowthPolicy::Exact`], preserving
/// distinct key (`hd_k`) and value (`hd_v`) head dimensions.
///
/// Returns `true` when either buffer actually grew (indicating the caller
/// should re-evaluate/detach before entering compiled decode), or `false` when
/// uninitialized or already large enough.
pub fn reserve_dense_kv_layer(
    keys: &mut Option<InlineArray>,
    values: &mut Option<InlineArray>,
    offset: i32,
    additional_tokens: i32,
    dtype: i32,
) -> bool {
    if additional_tokens <= 0 {
        return false;
    }
    let (batch, head_count, pre_k_cap, hd_k, pre_v_cap, hd_v) =
        match (keys.as_ref(), values.as_ref()) {
            (Some(k), Some(v)) => (k.dim(0), k.dim(1), k.dim(2), k.dim(3), v.dim(2), v.dim(3)),
            _ => return false,
        };
    let target = offset.saturating_add(additional_tokens);
    alloc_or_grow_kv_asymmetric(
        GrowthPolicy::Exact,
        keys,
        values,
        batch,
        head_count,
        target,
        hd_k,
        hd_v,
        dtype,
    );
    let post_k_cap = keys.as_ref().map_or(0, |k| k.dim(2));
    let post_v_cap = values.as_ref().map_or(0, |v| v.dim(2));
    post_k_cap != pre_k_cap || post_v_cap != pre_v_cap
}

/// Allocate or grow a single 4-D buffer along its time axis. `shape_for_cap`
/// returns the full tensor shape given a time-axis capacity (lets callers vary
/// the last dim — e.g. DeepSeek MLA stores `kv_latent` and `k_pe` with
/// different last dims but the same time axis).
pub fn alloc_or_grow_buffer(
    policy: GrowthPolicy,
    buf: &mut Option<InlineArray>,
    next: i32,
    time_axis: i32,
    dtype: i32,
    shape_for_cap: impl Fn(i32) -> [i32; 4],
) {
    let allocated = buf.as_ref().map(|b| b.dim(time_axis));
    let Some(target) = next_capacity(policy, allocated, next) else {
        return;
    };
    match allocated {
        None => {
            *buf = Some(InlineArray::zeros(&shape_for_cap(target), dtype));
        }
        Some(alloc) => {
            let extend = target - alloc;
            if let Some(old) = buf.take() {
                let ext = InlineArray::zeros(&shape_for_cap(extend), dtype);
                *buf = Some(old.kv_cache_append(&ext, time_axis));
            }
        }
    }
}

/// Quantized-tuple-aware allocator used by the qwen3 mixed-bit cache. Allocates
/// or grows the (packed, scales, biases) trio that backs an affine-quantized
/// `[B, H, T, last_dim]` buffer. Re-uses [`alloc_or_grow_buffer`] for each leg.
#[allow(clippy::too_many_arguments)]
pub fn alloc_or_grow_quantized_tuple(
    policy: GrowthPolicy,
    packed: &mut Option<InlineArray>,
    scales: &mut Option<InlineArray>,
    biases: &mut Option<InlineArray>,
    batch: i32,
    head_count: i32,
    next: i32,
    packed_last_dim: i32,
    scales_last_dim: i32,
    packed_dtype: i32,
    scales_dtype: i32,
) {
    alloc_or_grow_buffer(policy, packed, next, 2, packed_dtype, |cap| {
        [batch, head_count, cap, packed_last_dim]
    });
    alloc_or_grow_buffer(policy, scales, next, 2, scales_dtype, |cap| {
        [batch, head_count, cap, scales_last_dim]
    });
    alloc_or_grow_buffer(policy, biases, next, 2, scales_dtype, |cap| {
        [batch, head_count, cap, scales_last_dim]
    });
}

/// Affine-quantized KV cache tuple: `(packed_uint32, scales, biases)`.
///
/// Shared storage layout for MLX's fused `quantized_matmul` / `quantized_sdpa`
/// kernels across both `pmetal-cache` and the native inference engines.
#[derive(Clone)]
pub struct QuantizedTuple {
    /// Packed `uint32` codes of shape `[B, H, T, D_packed]`.
    pub packed: InlineArray,
    /// Per-group scales of shape `[B, H, T, D/group_size]`.
    pub scales: InlineArray,
    /// Per-group biases of shape `[B, H, T, D/group_size]`.
    pub biases: InlineArray,
}

impl QuantizedTuple {
    /// Push all three backing tensors (`packed`, `scales`, `biases`) onto `out`
    /// for batched evaluation/detachment.
    #[inline]
    pub fn collect_mut<'a>(&'a mut self, out: &mut Vec<&'a mut InlineArray>) {
        out.push(&mut self.packed);
        out.push(&mut self.scales);
        out.push(&mut self.biases);
    }

    /// Allocate or grow this packed/scales/biases trio along the time axis.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_capacity(
        slot: &mut Option<Self>,
        policy: GrowthPolicy,
        batch: i32,
        head_count: i32,
        next: i32,
        packed_last_dim: i32,
        scales_last_dim: i32,
        packed_dtype: i32,
        scales_dtype: i32,
    ) {
        let (mut packed, mut scales, mut biases) = match slot.take() {
            Some(tuple) => (Some(tuple.packed), Some(tuple.scales), Some(tuple.biases)),
            None => (None, None, None),
        };
        alloc_or_grow_quantized_tuple(
            policy,
            &mut packed,
            &mut scales,
            &mut biases,
            batch,
            head_count,
            next,
            packed_last_dim,
            scales_last_dim,
            packed_dtype,
            scales_dtype,
        );
        if let (Some(packed), Some(scales), Some(biases)) = (packed, scales, biases) {
            *slot = Some(Self {
                packed,
                scales,
                biases,
            });
        }
    }
}

/// Trim a `[B, H, T_alloc, D]` cache tensor along axis 2 down to `offset` valid
/// tokens when over-allocated, then push a mutable reference into `out` for
/// batched evaluation/detachment.
#[inline]
pub fn trim_to_offset_and_collect<'a>(
    slot: &'a mut Option<InlineArray>,
    offset: i32,
    out: &mut Vec<&'a mut InlineArray>,
) {
    if let Some(arr) = slot.take() {
        let trimmed = if offset > 0 && offset < arr.dim(2) {
            arr.slice(&[0, 0, 0, 0], &[arr.dim(0), arr.dim(1), offset, arr.dim(3)])
        } else {
            arr
        };
        *slot = Some(trimmed);
    }
    if let Some(ref mut arr) = *slot {
        out.push(arr);
    }
}

/// Trim and collect a paired `(keys, values)` (or `(kv_latent, k_pe)`) cache
/// buffer pair along axis 2 down to `offset` valid tokens.
#[inline]
pub fn trim_pair_and_collect<'a>(
    first: &'a mut Option<InlineArray>,
    second: &'a mut Option<InlineArray>,
    offset: i32,
    out: &mut Vec<&'a mut InlineArray>,
) {
    trim_to_offset_and_collect(first, offset, out);
    trim_to_offset_and_collect(second, offset, out);
}

/// Trim a full or sliding-window `(keys, values)` pair down to the last
/// `min(filled, window)` tokens (or `filled` for full attention), collect both
/// mutable buffers into `out`, and return the number of leading tokens dropped
/// so the caller can advance its sliding `base` offset.
pub fn trim_window_pair_and_collect<'a>(
    keys: &'a mut Option<InlineArray>,
    values: &'a mut Option<InlineArray>,
    filled: i32,
    window: Option<i32>,
    out: &mut Vec<&'a mut InlineArray>,
) -> usize {
    if filled <= 0 {
        return 0;
    }
    let keep = window.map_or(filled, |w| filled.min(w));
    let dropped = filled - keep;
    let trim = |a: InlineArray| {
        if dropped > 0 || filled < a.dim(2) {
            a.slice(&[0, 0, dropped, 0], &[a.dim(0), a.dim(1), filled, a.dim(3)])
        } else {
            a
        }
    };
    *keys = keys.take().map(trim);
    *values = values.take().map(trim);
    if let Some(ref mut k) = *keys {
        out.push(k);
    }
    if let Some(ref mut v) = *values {
        out.push(v);
    }
    dropped as usize
}

/// Construct one process-shared [`TurboQuantState`] (`Arc`) for a native
/// engine's attention layers so rotation matrices and codebooks are never
/// duplicated per layer.
#[inline]
pub fn build_shared_turboquant_state(
    key_head_dim: usize,
    value_head_dim: usize,
    config: TurboQuantConfig,
) -> Arc<TurboQuantState> {
    crate::turboquant::build_state(key_head_dim, value_head_dim, config)
}

/// Construct a per-layer [`QuantizedKvCache`] sharing `shared_state`.
#[inline]
pub fn new_turboquant_layer_cache(
    config: TurboQuantConfig,
    shared_state: &Arc<TurboQuantState>,
) -> QuantizedKvCache {
    crate::turboquant::new_cache_with_state(config, Arc::clone(shared_state))
}

/// Collect all GPU state arrays owned by an iterator of TurboQuant layer caches
/// into `out` for a single batched `eval_and_detach_many` submission.
#[inline]
pub fn collect_turboquant_states<'a, I>(caches: I, out: &mut Vec<&'a mut InlineArray>)
where
    I: IntoIterator<Item = &'a mut QuantizedKvCache>,
{
    for tq in caches {
        tq.collect_gpu_state_mut(out);
    }
}

/// Evaluate and detach all GPU state arrays across an iterator of TurboQuant
/// layer caches in a single batched GPU submission.
pub fn detach_all_turboquant<'a, I>(caches: I)
where
    I: IntoIterator<Item = &'a mut QuantizedKvCache>,
{
    let mut to_eval: Vec<&mut InlineArray> = Vec::new();
    collect_turboquant_states(caches, &mut to_eval);
    bridge::eval_and_detach_many(&mut to_eval);
}

/// Collect a native KV layer's dense, affine-quantized, and TurboQuant GPU
/// arrays into `out` for batched evaluation and graph detachment.
///
/// When `trim_dense` is `true`, dense `(keys, values)` buffers are trimmed to
/// `offset` valid tokens before collection; when `false` (e.g. a fixed-size
/// sliding ring), all slots are preserved.
pub fn collect_kv_layer_state<'a, Q>(
    keys: &'a mut Option<InlineArray>,
    values: &'a mut Option<InlineArray>,
    offset: i32,
    trim_dense: bool,
    quantized: Q,
    turboquant: Option<&'a mut QuantizedKvCache>,
    out: &mut Vec<&'a mut InlineArray>,
) where
    Q: IntoIterator<Item = &'a mut QuantizedTuple>,
{
    if trim_dense {
        trim_pair_and_collect(keys, values, offset, out);
    } else {
        if let Some(ref mut k) = *keys {
            out.push(k);
        }
        if let Some(ref mut v) = *values {
            out.push(v);
        }
    }
    for qt in quantized {
        qt.collect_mut(out);
    }
    if let Some(tq) = turboquant {
        tq.collect_gpu_state_mut(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amortized_initial_round_up() {
        let p = GrowthPolicy::AmortizedChunked;
        assert_eq!(next_capacity(p, None, 0), Some(0));
        assert_eq!(next_capacity(p, None, i32::MAX), Some(i32::MAX));
        assert_eq!(next_capacity(p, Some(i32::MAX), i32::MAX), None);
        assert_eq!(round_up_to_chunk(i32::MAX - 255), i32::MAX - 255);
        assert_eq!(round_up_to_chunk(i32::MAX - 254), i32::MAX);
        assert_eq!(next_capacity(p, None, 1), Some(CHUNK_TOKENS));
        assert_eq!(next_capacity(p, None, CHUNK_TOKENS), Some(CHUNK_TOKENS));
        assert_eq!(
            next_capacity(p, None, CHUNK_TOKENS + 1),
            Some(2 * CHUNK_TOKENS)
        );
    }

    #[test]
    fn amortized_no_growth_needed() {
        let p = GrowthPolicy::AmortizedChunked;
        assert_eq!(next_capacity(p, Some(CHUNK_TOKENS), CHUNK_TOKENS), None);
        assert_eq!(next_capacity(p, Some(1024), 999), None);
    }

    #[test]
    fn amortized_doubles_on_growth() {
        // Existing 1024, need 1025 → max(1024*2, ceil(1025)) = 2048.
        assert_eq!(
            next_capacity(GrowthPolicy::AmortizedChunked, Some(1024), 1025),
            Some(2048)
        );
    }

    #[test]
    fn amortized_jumps_past_double_when_needed() {
        // Existing 256, need 4097 → max(256*2, ceil(4097)) = max(512, 4352) = 4352.
        assert_eq!(
            next_capacity(GrowthPolicy::AmortizedChunked, Some(256), 4097),
            Some(4352)
        );
    }

    #[test]
    fn exact_grows_to_target_no_rounding() {
        let p = GrowthPolicy::Exact;
        assert_eq!(next_capacity(p, None, 17), Some(17));
        assert_eq!(next_capacity(p, Some(16), 17), Some(17));
        assert_eq!(next_capacity(p, Some(17), 17), None);
        assert_eq!(next_capacity(p, Some(20), 17), None);
    }

    #[test]
    fn asymmetric_alloc_and_reserve_preserve_distinct_head_dims() {
        let f32_dt = crate::compat::Dtype::Float32.as_i32();
        let mut keys = None;
        let mut values = None;

        alloc_or_grow_kv_asymmetric(
            GrowthPolicy::Exact,
            &mut keys,
            &mut values,
            1,
            2,
            12,
            16,
            8,
            f32_dt,
        );
        assert_eq!(keys.as_ref().unwrap().shape(), &[1, 2, 12, 16]);
        assert_eq!(values.as_ref().unwrap().shape(), &[1, 2, 12, 8]);

        // Already fits 10 + 2 = 12 -> no growth.
        assert!(!reserve_dense_kv_layer(
            &mut keys,
            &mut values,
            10,
            2,
            f32_dt
        ));
        assert_eq!(keys.as_ref().unwrap().shape(), &[1, 2, 12, 16]);

        // Needs 10 + 5 = 15 -> exact growth preserving hd_k=16 and hd_v=8.
        assert!(reserve_dense_kv_layer(
            &mut keys,
            &mut values,
            10,
            5,
            f32_dt
        ));
        assert_eq!(keys.as_ref().unwrap().shape(), &[1, 2, 15, 16]);
        assert_eq!(values.as_ref().unwrap().shape(), &[1, 2, 15, 8]);
        crate::check_unobserved_error().unwrap();
    }

    #[test]
    fn shared_turboquant_helpers_share_state_arc_and_detach_in_batch() {
        let f32_dt = crate::compat::Dtype::Float32.as_i32();
        let cfg = TurboQuantConfig::uniform(4, 4)
            .with_recent_window(Some(16))
            .with_sink_tokens(2);
        let shared_cfg = SharedKvConfig::turboquant(cfg);
        assert_eq!(shared_cfg.turboquant_config(), Some(cfg));
        assert!(shared_cfg.quant_config().is_none());

        let state = build_shared_turboquant_state(64, 64, cfg);
        let mut c0 = new_turboquant_layer_cache(cfg, &state);
        let mut c1 = new_turboquant_layer_cache(cfg, &state);
        assert!(Arc::ptr_eq(&state, c0.state.as_ref().unwrap()));
        assert!(Arc::ptr_eq(&state, c1.state.as_ref().unwrap()));

        let k = InlineArray::zeros(&[1, 2, 6, 64], f32_dt);
        let v = InlineArray::zeros(&[1, 2, 6, 64], f32_dt);
        c0.append(&k, &v).unwrap();
        c1.append(&k, &v).unwrap();
        detach_all_turboquant([&mut c0, &mut c1]);
        assert_eq!(c0.len(), 6);
        assert_eq!(c1.len(), 6);
        crate::check_unobserved_error().unwrap();
    }

    #[test]
    fn trim_window_pair_drops_leading_slots_and_returns_base_advance() {
        let f32_dt = crate::compat::Dtype::Float32.as_i32();
        let mut keys = Some(InlineArray::zeros(&[1, 2, 16, 8], f32_dt));
        let mut values = Some(InlineArray::zeros(&[1, 2, 16, 4], f32_dt));
        let mut to_eval = Vec::new();
        let dropped =
            trim_window_pair_and_collect(&mut keys, &mut values, 10, Some(4), &mut to_eval);
        assert_eq!(dropped, 6);
        assert_eq!(to_eval.len(), 2);
        bridge::eval_and_detach_many(&mut to_eval);
        assert_eq!(keys.as_ref().unwrap().shape(), &[1, 2, 4, 8]);
        assert_eq!(values.as_ref().unwrap().shape(), &[1, 2, 4, 4]);
        crate::check_unobserved_error().unwrap();
    }
}
