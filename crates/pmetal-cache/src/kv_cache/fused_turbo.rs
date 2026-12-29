//! Batched TurboQuant layer storage for [`FusedBatchKVCache`](super::FusedBatchKVCache).
//!
//! Stores `[rows * kv_heads, ...]` cold packed buffers, dense sink+ring buffers,
//! per-head key-frame conditioning arrays, and (for mixed-precision presets)
//! per-slot channel-order permutation tables. Supports zero-copy `load_slot`
//! from single-request [`QuantizedKvCache`] / [`MixedQuantizedKvCache`]
//! snapshots, amortized ring eviction, and ragged batched decode attention via
//! `pmetal_runtime::turboquant::{batched_decode_attention_with_key_scale,
//! batched_decode_attention_mixed}`.

use std::sync::Arc;

use pmetal_runtime::compat::{Array, Dtype, Exception, ops};
use pmetal_runtime::turboquant::{
    BatchedDecodeArgs, Encoded, MixedBatchedDecodeArgs, MixedTurboQuantState, MixedTurboSnapshot,
    Quantizer, TurboQuantBatchRow, TurboQuantConfig, TurboQuantState, UniformTurboSnapshot,
    batched_decode_attention_mixed, batched_decode_attention_with_key_scale, first_visible,
};

/// Minimum sample count used when calibrating a per-head `KeyFrame` (matches
/// `pmetal_runtime::turboquant::config::FRAME_MIN_TOKENS`).
const FRAME_MIN_TOKENS: usize = 16;

/// Growth granularity for cold packed stores.
const COLD_GROWTH_STEP: usize = 256;

/// Matches `pmetal_runtime::turboquant::store::SCALE_RATIO_LIMIT`.
const SCALE_RATIO_LIMIT: f32 = 16.0;

fn round_up(n: usize, step: usize) -> usize {
    n.div_ceil(step) * step
}

fn eviction_chunk(window: usize) -> usize {
    window.clamp(16, 1024)
}

pub(super) fn turbo_ring_capacity(config: &TurboQuantConfig) -> usize {
    match config.recent_window {
        Some(window) => window.saturating_add(eviction_chunk(window)),
        None if config.center_keys || config.scale_key_channels => FRAME_MIN_TOKENS,
        None => 0,
    }
}

fn rt_err(err: pmetal_runtime::RuntimeError) -> Exception {
    Exception::custom(err.to_string())
}

fn conditions_keys(config: &TurboQuantConfig) -> bool {
    config.center_keys || config.scale_key_channels
}

/// Per-batch-row metadata tracked alongside the flattened `[rows * Hkv, ...]`
/// buffers. Matches `TurboQuantBatchRow` with `cold_first`/`dense_first`
/// computed per step from `sliding_window`.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct TurboSlotMeta {
    pub(super) n_cold: usize,
    pub(super) n_sink: usize,
    pub(super) ring_start: usize,
    pub(super) ring_len: usize,
    pub(super) has_frame: bool,
    pub(super) total_tokens: usize,
}

impl TurboSlotMeta {
    fn to_batch_row(self, sliding_window: Option<usize>) -> TurboQuantBatchRow {
        let first_token = sliding_window.map_or(0, |w| self.total_tokens.saturating_sub(w.max(1)));
        let (cold_first, dense_first) = first_visible(
            first_token,
            self.n_sink,
            self.n_cold,
            self.n_sink + self.ring_len,
        );
        TurboQuantBatchRow {
            n_cold: self.n_cold as i32,
            n_sink: self.n_sink as i32,
            ring_start: self.ring_start as i32,
            ring_len: self.ring_len as i32,
            cold_first: cold_first as i32,
            dense_first: dense_first as i32,
        }
    }
}

/// One packed cold group (`[rows * Hkv, cold_cap, words]`) plus per-KV-row
/// key-frame conditioning arrays (`[rows * Hkv, grp_dim]`).
#[derive(Debug)]
struct BatchedColdGroup {
    k_packed: Array,
    k_scale: Array,
    v_packed: Array,
    v_scale: Array,
    frame_center: Array,
    frame_scale: Array,
    capacity: usize,
    k_words: usize,
    v_words: usize,
    dim: usize,
    value_dim: usize,
}

impl BatchedColdGroup {
    fn new(
        kv_rows: usize,
        cold_cap: usize,
        k_words: usize,
        v_words: usize,
        dim: usize,
        value_dim: usize,
    ) -> Self {
        let cap = cold_cap.max(1);
        let u32_dt = Dtype::Uint32;
        let f32_dt = Dtype::Float32;
        Self {
            k_packed: ops::zeros(&[kv_rows as i32, cap as i32, k_words as i32], u32_dt),
            k_scale: ops::zeros(&[kv_rows as i32, cap as i32], f32_dt),
            v_packed: ops::zeros(&[kv_rows as i32, cap as i32, v_words as i32], u32_dt),
            v_scale: ops::zeros(&[kv_rows as i32, cap as i32], f32_dt),
            frame_center: ops::zeros(&[kv_rows as i32, dim as i32], f32_dt),
            frame_scale: ops::ones(&[kv_rows as i32, dim as i32], f32_dt),
            capacity: cap,
            k_words,
            v_words,
            dim,
            value_dim,
        }
    }

    fn nbytes(&self) -> usize {
        self.k_packed.nbytes()
            + self.k_scale.nbytes()
            + self.v_packed.nbytes()
            + self.v_scale.nbytes()
            + self.frame_center.nbytes()
            + self.frame_scale.nbytes()
    }

    fn fit(&mut self, kv_rows: usize, min_cap: usize) {
        let target_cap = if min_cap > self.capacity {
            round_up(
                min_cap.max(self.capacity + self.capacity / 2),
                COLD_GROWTH_STEP,
            )
        } else {
            self.capacity
        };
        let have_rows = self.k_packed.dim(0) as usize;
        if target_cap > self.capacity {
            let extra = (target_cap - self.capacity) as i32;
            let r = have_rows as i32;
            let kp_pad = ops::zeros(&[r, extra, self.k_words as i32], Dtype::Uint32);
            let ks_pad = ops::zeros(&[r, extra], Dtype::Float32);
            let vp_pad = ops::zeros(&[r, extra, self.v_words as i32], Dtype::Uint32);
            let vs_pad = ops::zeros(&[r, extra], Dtype::Float32);
            self.k_packed = self.k_packed.concatenate_2(&kp_pad, 1);
            self.k_scale = self.k_scale.concatenate_2(&ks_pad, 1);
            self.v_packed = self.v_packed.concatenate_2(&vp_pad, 1);
            self.v_scale = self.v_scale.concatenate_2(&vs_pad, 1);
            self.capacity = target_cap;
        }
        if kv_rows > have_rows {
            let extra_r = (kv_rows - have_rows) as i32;
            let cap = self.capacity as i32;
            let kp_pad = ops::zeros(&[extra_r, cap, self.k_words as i32], Dtype::Uint32);
            let ks_pad = ops::zeros(&[extra_r, cap], Dtype::Float32);
            let vp_pad = ops::zeros(&[extra_r, cap, self.v_words as i32], Dtype::Uint32);
            let vs_pad = ops::zeros(&[extra_r, cap], Dtype::Float32);
            let fc_pad = ops::zeros(&[extra_r, self.dim as i32], Dtype::Float32);
            let fs_pad = ops::ones(&[extra_r, self.dim as i32], Dtype::Float32);
            self.k_packed = self.k_packed.concatenate_2(&kp_pad, 0);
            self.k_scale = self.k_scale.concatenate_2(&ks_pad, 0);
            self.v_packed = self.v_packed.concatenate_2(&vp_pad, 0);
            self.v_scale = self.v_scale.concatenate_2(&vs_pad, 0);
            self.frame_center = self.frame_center.concatenate_2(&fc_pad, 0);
            self.frame_scale = self.frame_scale.concatenate_2(&fs_pad, 0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_slot_from_snapshot(
        &mut self,
        kv_lo: i32,
        kv_hi: i32,
        len: usize,
        k_packed: &Array,
        k_scale: &Array,
        v_packed: &Array,
        v_scale: &Array,
        frame_center: Option<&Array>,
        frame_scale: Option<&Array>,
    ) {
        if len > 0 {
            let l = len as i32;
            let kp = k_packed.slice(&[0, 0, 0], &[kv_hi - kv_lo, l, self.k_words as i32]);
            let ks = k_scale.slice(&[0, 0], &[kv_hi - kv_lo, l]);
            let vp = v_packed.slice(&[0, 0, 0], &[kv_hi - kv_lo, l, self.v_words as i32]);
            let vs = v_scale.slice(&[0, 0], &[kv_hi - kv_lo, l]);
            self.k_packed =
                self.k_packed
                    .slice_set(&kp, &[kv_lo, 0, 0], &[kv_hi, l, self.k_words as i32]);
            self.k_scale = self.k_scale.slice_set(&ks, &[kv_lo, 0], &[kv_hi, l]);
            self.v_packed =
                self.v_packed
                    .slice_set(&vp, &[kv_lo, 0, 0], &[kv_hi, l, self.v_words as i32]);
            self.v_scale = self.v_scale.slice_set(&vs, &[kv_lo, 0], &[kv_hi, l]);
        }
        let d = self.dim as i32;
        let center = match frame_center {
            Some(c) => c.clone(),
            None => ops::zeros(&[kv_hi - kv_lo, d], Dtype::Float32),
        };
        let scale = match frame_scale {
            Some(s) => s.clone(),
            None => ops::ones(&[kv_hi - kv_lo, d], Dtype::Float32),
        };
        self.frame_center = self
            .frame_center
            .slice_set(&center, &[kv_lo, 0], &[kv_hi, d]);
        self.frame_scale = self.frame_scale.slice_set(&scale, &[kv_lo, 0], &[kv_hi, d]);
    }

    fn reset_slot_frame(&mut self, kv_lo: i32, kv_hi: i32) {
        let d = self.dim as i32;
        let z = ops::zeros(&[kv_hi - kv_lo, d], Dtype::Float32);
        let o = ops::ones(&[kv_hi - kv_lo, d], Dtype::Float32);
        self.frame_center = self.frame_center.slice_set(&z, &[kv_lo, 0], &[kv_hi, d]);
        self.frame_scale = self.frame_scale.slice_set(&o, &[kv_lo, 0], &[kv_hi, d]);
    }

    /// Compress `tokens` rows (`[kv_heads, tokens, dim]` / `[kv_heads, tokens, value_dim]`)
    /// into batch slot `[kv_lo..kv_hi]` starting at cold position `at`.
    #[allow(clippy::too_many_arguments)]
    fn compress_slot(
        &mut self,
        config: &TurboQuantConfig,
        keys_q: &Quantizer,
        values_q: &Quantizer,
        kv_lo: i32,
        kv_hi: i32,
        at: usize,
        has_frame: bool,
        keys: &Array,
        values: &Array,
    ) -> Result<bool, Exception> {
        let kv_heads = (kv_hi - kv_lo) as usize;
        let tokens = keys.dim(1) as usize;
        if tokens == 0 {
            return Ok(has_frame);
        }
        let rows_total = self.k_packed.dim(0) as usize;
        self.fit(rows_total, at + tokens);

        let mut now_has_frame = has_frame;
        if conditions_keys(config) && !has_frame {
            let (center, scale) = if tokens < FRAME_MIN_TOKENS {
                (
                    ops::zeros(&[kv_heads as i32, self.dim as i32], Dtype::Float32),
                    ops::ones(&[kv_heads as i32, self.dim as i32], Dtype::Float32),
                )
            } else {
                calibrate_key_frame(keys, config.center_keys, config.scale_key_channels)
            };
            let d = self.dim as i32;
            self.frame_center = self
                .frame_center
                .slice_set(&center, &[kv_lo, 0], &[kv_hi, d]);
            self.frame_scale = self.frame_scale.slice_set(&scale, &[kv_lo, 0], &[kv_hi, d]);
            now_has_frame = true;
        }

        let k_f32 = if now_has_frame && conditions_keys(config) {
            let d = self.dim as i32;
            let center = self.frame_center.slice(&[kv_lo, 0], &[kv_hi, d]);
            let shifted = keys
                .as_dtype(Dtype::Float32.as_i32())
                .subtract(&center.expand_dims(1));
            if config.scale_key_channels {
                let scale = self.frame_scale.slice(&[kv_lo, 0], &[kv_hi, d]);
                shifted.divide(&scale.expand_dims(1))
            } else {
                shifted
            }
        } else {
            keys.as_dtype(Dtype::Float32.as_i32())
        };
        let v_f32 = values.as_dtype(Dtype::Float32.as_i32());

        let n_flat = (kv_heads * tokens) as i32;
        let k_enc: Encoded = keys_q
            .encode(&k_f32.reshape(&[n_flat, self.dim as i32]))
            .map_err(rt_err)?;
        let v_enc: Encoded = values_q
            .encode(&v_f32.reshape(&[n_flat, self.value_dim as i32]))
            .map_err(rt_err)?;

        let k_p = k_enc
            .packed
            .reshape(&[kv_heads as i32, tokens as i32, self.k_words as i32]);
        let k_s = k_enc.scales.reshape(&[kv_heads as i32, tokens as i32]);
        let v_p = v_enc
            .packed
            .reshape(&[kv_heads as i32, tokens as i32, self.v_words as i32]);
        let v_s = v_enc.scales.reshape(&[kv_heads as i32, tokens as i32]);

        let at_i = at as i32;
        let end_i = (at + tokens) as i32;
        self.k_packed = self.k_packed.slice_set(
            &k_p,
            &[kv_lo, at_i, 0],
            &[kv_hi, end_i, self.k_words as i32],
        );
        self.k_scale = self
            .k_scale
            .slice_set(&k_s, &[kv_lo, at_i], &[kv_hi, end_i]);
        self.v_packed = self.v_packed.slice_set(
            &v_p,
            &[kv_lo, at_i, 0],
            &[kv_hi, end_i, self.v_words as i32],
        );
        self.v_scale = self
            .v_scale
            .slice_set(&v_s, &[kv_lo, at_i], &[kv_hi, end_i]);
        Ok(now_has_frame)
    }

    fn gather_active(
        &self,
        kv_gather: Option<&Array>,
        first_kv: i32,
        n_active_kv: i32,
    ) -> (Array, Array, Array, Array, Array, Array) {
        let take_3d = |a: &Array, w: usize| match kv_gather {
            Some(idx) => a.take_axis(idx, 0),
            None => a.slice(
                &[first_kv, 0, 0],
                &[first_kv + n_active_kv, self.capacity as i32, w as i32],
            ),
        };
        let take_2d = |a: &Array, w: i32| match kv_gather {
            Some(idx) => a.take_axis(idx, 0),
            None => a.slice(&[first_kv, 0], &[first_kv + n_active_kv, w]),
        };
        (
            take_3d(&self.k_packed, self.k_words),
            take_2d(&self.k_scale, self.capacity as i32),
            take_3d(&self.v_packed, self.v_words),
            take_2d(&self.v_scale, self.capacity as i32),
            take_2d(&self.frame_center, self.dim as i32),
            take_2d(&self.frame_scale, self.dim as i32),
        )
    }
}

fn calibrate_key_frame(keys: &Array, center: bool, scale: bool) -> (Array, Array) {
    let x = keys.as_dtype(Dtype::Float32.as_i32());
    let kv_rows = x.dim(0);
    let dim = x.dim(2);
    let mean = if center {
        x.mean_axis(1, false)
    } else {
        ops::zeros(&[kv_rows, dim], Dtype::Float32)
    };
    let scale_arr = if scale {
        let about = x.subtract(&mean.expand_dims(1));
        let variance = about.multiply(&about).mean_axis(1, false);
        let typical = variance.mean_axis(-1, true).sqrt();
        let ratio = variance
            .sqrt()
            .divide(&typical.add_scalar(f32::MIN_POSITIVE));
        let lo = Array::scalar_like(1.0 / SCALE_RATIO_LIMIT, &ratio);
        let hi = Array::scalar_like(SCALE_RATIO_LIMIT, &ratio);
        ratio.clip(Some(&lo), Some(&hi))
    } else {
        ops::ones(&[kv_rows, dim], Dtype::Float32)
    };
    mean.async_eval_ref();
    scale_arr.async_eval_ref();
    (mean, scale_arr)
}

#[derive(Debug)]
struct MixedChannelTables {
    k_to_split: Array,
    k_to_original: Array,
    v_to_split: Array,
    v_to_original: Array,
}

impl MixedChannelTables {
    fn identity(rows: usize, kv_heads: usize, dim: usize, value_dim: usize) -> Self {
        let k_flat: Vec<i32> = (0..rows * kv_heads).flat_map(|_| 0..dim as i32).collect();
        let v_flat: Vec<i32> = (0..rows * kv_heads)
            .flat_map(|_| 0..value_dim as i32)
            .collect();
        let k_idx =
            Array::from_i32_slice_shaped(&k_flat, &[rows as i32, kv_heads as i32, 1, dim as i32]);
        let v_idx = Array::from_i32_slice_shaped(
            &v_flat,
            &[rows as i32, kv_heads as i32, 1, value_dim as i32],
        );
        Self {
            k_to_split: k_idx.clone(),
            k_to_original: k_idx,
            v_to_split: v_idx.clone(),
            v_to_original: v_idx,
        }
    }

    fn fit(&mut self, rows: usize, kv_heads: usize, dim: usize, value_dim: usize) {
        let have = self.k_to_split.dim(0) as usize;
        if rows <= have {
            return;
        }
        let extra = rows - have;
        let pad = Self::identity(extra, kv_heads, dim, value_dim);
        self.k_to_split = self.k_to_split.concatenate_2(&pad.k_to_split, 0);
        self.k_to_original = self.k_to_original.concatenate_2(&pad.k_to_original, 0);
        self.v_to_split = self.v_to_split.concatenate_2(&pad.v_to_split, 0);
        self.v_to_original = self.v_to_original.concatenate_2(&pad.v_to_original, 0);
    }

    #[allow(clippy::too_many_arguments)]
    fn write_slot(
        &mut self,
        slot: i32,
        kv_heads: i32,
        dim: i32,
        value_dim: i32,
        k_to_split: &Array,
        k_to_original: &Array,
        v_to_split: &Array,
        v_to_original: &Array,
    ) {
        self.k_to_split =
            self.k_to_split
                .slice_set(k_to_split, &[slot, 0, 0, 0], &[slot + 1, kv_heads, 1, dim]);
        self.k_to_original = self.k_to_original.slice_set(
            k_to_original,
            &[slot, 0, 0, 0],
            &[slot + 1, kv_heads, 1, dim],
        );
        self.v_to_split = self.v_to_split.slice_set(
            v_to_split,
            &[slot, 0, 0, 0],
            &[slot + 1, kv_heads, 1, value_dim],
        );
        self.v_to_original = self.v_to_original.slice_set(
            v_to_original,
            &[slot, 0, 0, 0],
            &[slot + 1, kv_heads, 1, value_dim],
        );
    }

    fn nbytes(&self) -> usize {
        self.k_to_split.nbytes()
            + self.k_to_original.nbytes()
            + self.v_to_split.nbytes()
            + self.v_to_original.nbytes()
    }
}

fn gather_gqa(index: &Array, x: &Array, kv_heads: usize) -> Array {
    // index: [B, kv_heads, 1, D], x: [B, q_heads, 1, D]
    let b = x.dim(0);
    let q_heads = x.dim(1) as usize;
    let groups = q_heads / kv_heads;
    let d = x.dim(3);
    if groups == 1 {
        return x.take_along_axis(index, 3);
    }
    let grouped = x.reshape(&[b, kv_heads as i32, groups as i32, d]);
    let idx = index.reshape(&[b, kv_heads as i32, 1, d]).broadcast_to(&[
        b,
        kv_heads as i32,
        groups as i32,
        d,
    ]);
    grouped
        .take_along_axis(&idx, 3)
        .reshape(&[b, q_heads as i32, 1, d])
}

#[derive(Debug)]
enum TurboModeState {
    Uniform {
        state: Arc<TurboQuantState>,
        cold: Box<BatchedColdGroup>,
    },
    Mixed {
        state: Arc<MixedTurboQuantState>,
        cold_out: Box<BatchedColdGroup>,
        cold_reg: Box<BatchedColdGroup>,
        channels: Box<MixedChannelTables>,
    },
}

#[derive(Debug)]
pub(super) struct BatchedTurboLayer {
    config: TurboQuantConfig,
    kv_heads: usize,
    dim: usize,
    value_dim: usize,
    dtype: i32,
    sink_capacity: usize,
    ring_capacity: usize,
    dense_capacity: usize,
    dense_k: Option<Array>,
    dense_v: Option<Array>,
    mode: Option<TurboModeState>,
    slots: Vec<TurboSlotMeta>,
}

impl BatchedTurboLayer {
    pub(super) fn new(
        config: TurboQuantConfig,
        kv_heads: usize,
        dim: usize,
        value_dim: usize,
        dtype: Dtype,
        max_slots: usize,
    ) -> Self {
        let sink_capacity = config.sink_tokens;
        let ring_capacity = turbo_ring_capacity(&config);
        let dense_capacity = (sink_capacity + ring_capacity).max(1);
        Self {
            config,
            kv_heads,
            dim,
            value_dim,
            dtype: dtype.as_i32(),
            sink_capacity,
            ring_capacity,
            dense_capacity,
            dense_k: None,
            dense_v: None,
            mode: None,
            slots: vec![TurboSlotMeta::default(); max_slots],
        }
    }

    pub(super) fn nbytes(&self) -> usize {
        let dense = self.dense_k.as_ref().map_or(0, Array::nbytes)
            + self.dense_v.as_ref().map_or(0, Array::nbytes);
        let cold = match &self.mode {
            None => 0,
            Some(TurboModeState::Uniform { cold, .. }) => cold.nbytes(),
            Some(TurboModeState::Mixed {
                cold_out,
                cold_reg,
                channels,
                ..
            }) => cold_out.nbytes() + cold_reg.nbytes() + channels.nbytes(),
        };
        dense + cold
    }

    pub(super) fn release_slot(&mut self, batch_idx: usize) {
        if let Some(slot) = self.slots.get_mut(batch_idx) {
            *slot = TurboSlotMeta::default();
        }
        if let Some(mode) = &mut self.mode {
            let kv_lo = (batch_idx * self.kv_heads) as i32;
            let kv_hi = ((batch_idx + 1) * self.kv_heads) as i32;
            match mode {
                TurboModeState::Uniform { cold, .. } => {
                    if kv_hi <= cold.frame_center.dim(0) {
                        cold.reset_slot_frame(kv_lo, kv_hi);
                    }
                }
                TurboModeState::Mixed {
                    cold_out, cold_reg, ..
                } => {
                    if kv_hi <= cold_out.frame_center.dim(0) {
                        cold_out.reset_slot_frame(kv_lo, kv_hi);
                        cold_reg.reset_slot_frame(kv_lo, kv_hi);
                    }
                }
            }
        }
    }

    pub(super) fn clear(&mut self) {
        self.dense_k = None;
        self.dense_v = None;
        self.mode = None;
        self.slots.fill(TurboSlotMeta::default());
    }

    fn ensure_dense(&mut self, rows: usize) {
        let kv_rows = (rows * self.kv_heads) as i32;
        let cap = self.dense_capacity as i32;
        let dk = self.dim as i32;
        let dv = self.value_dim as i32;
        let dtype = Dtype::from_raw(self.dtype);
        match (&mut self.dense_k, &mut self.dense_v) {
            (Some(k), Some(v)) => {
                let have = k.dim(0);
                if kv_rows > have {
                    let extra = kv_rows - have;
                    let pad_k = ops::zeros(&[extra, cap, dk], dtype);
                    let pad_v = ops::zeros(&[extra, cap, dv], dtype);
                    *k = k.concatenate_2(&pad_k, 0);
                    *v = v.concatenate_2(&pad_v, 0);
                }
            }
            _ => {
                self.dense_k = Some(ops::zeros(&[kv_rows, cap, dk], dtype));
                self.dense_v = Some(ops::zeros(&[kv_rows, cap, dv], dtype));
            }
        }
    }

    fn ensure_uniform_mode(
        &mut self,
        rows: usize,
        min_cold_cap: usize,
        state: Option<Arc<TurboQuantState>>,
    ) -> Result<(), Exception> {
        let kv_rows = rows * self.kv_heads;
        match &mut self.mode {
            None => {
                let state = match state {
                    Some(s) => s,
                    None => Arc::new(
                        TurboQuantState::new(self.dim, self.value_dim, self.config)
                            .map_err(rt_err)?,
                    ),
                };
                let cold = Box::new(BatchedColdGroup::new(
                    kv_rows,
                    min_cold_cap,
                    state.keys().words(),
                    state.values().words(),
                    self.dim,
                    self.value_dim,
                ));
                self.mode = Some(TurboModeState::Uniform { state, cold });
            }
            Some(TurboModeState::Uniform { cold, .. }) => {
                cold.fit(kv_rows, min_cold_cap);
            }
            Some(TurboModeState::Mixed { .. }) => {
                return Err(Exception::custom(
                    "FusedBatchKVCache: cannot mix uniform and mixed TurboQuant slots",
                ));
            }
        }
        Ok(())
    }

    fn ensure_mixed_mode(
        &mut self,
        rows: usize,
        min_cold_out_cap: usize,
        min_cold_reg_cap: usize,
        state: Option<Arc<MixedTurboQuantState>>,
    ) -> Result<(), Exception> {
        let kv_rows = rows * self.kv_heads;
        match &mut self.mode {
            None => {
                let state = match state {
                    Some(s) => s,
                    None => Arc::new(
                        MixedTurboQuantState::new(self.dim, self.value_dim, self.config)
                            .map_err(rt_err)?,
                    ),
                };
                let out_s = state.outlier();
                let reg_s = state.regular();
                let cold_out = Box::new(BatchedColdGroup::new(
                    kv_rows,
                    min_cold_out_cap,
                    out_s.keys().words(),
                    out_s.values().words(),
                    out_s.keys().dim(),
                    out_s.values().dim(),
                ));
                let cold_reg = Box::new(BatchedColdGroup::new(
                    kv_rows,
                    min_cold_reg_cap,
                    reg_s.keys().words(),
                    reg_s.values().words(),
                    reg_s.keys().dim(),
                    reg_s.values().dim(),
                ));
                let channels = Box::new(MixedChannelTables::identity(
                    rows,
                    self.kv_heads,
                    self.dim,
                    self.value_dim,
                ));
                self.mode = Some(TurboModeState::Mixed {
                    state,
                    cold_out,
                    cold_reg,
                    channels,
                });
            }
            Some(TurboModeState::Mixed {
                cold_out,
                cold_reg,
                channels,
                ..
            }) => {
                cold_out.fit(kv_rows, min_cold_out_cap);
                cold_reg.fit(kv_rows, min_cold_reg_cap);
                channels.fit(rows, self.kv_heads, self.dim, self.value_dim);
            }
            Some(TurboModeState::Uniform { .. }) => {
                return Err(Exception::custom(
                    "FusedBatchKVCache: cannot mix uniform and mixed TurboQuant slots",
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_dense_from_snapshot(
        &mut self,
        kv_lo: i32,
        kv_hi: i32,
        src_k: &Array,
        src_v: &Array,
        src_sink_capacity: usize,
        src_sink_len: usize,
        src_ring_capacity: usize,
        src_ring_start: usize,
        src_ring_len: usize,
    ) -> (usize, usize) {
        let hkv = kv_hi - kv_lo;
        let dk = self.dim as i32;
        let dv = self.value_dim as i32;
        let dst_k = self.dense_k.as_mut().expect("dense_k allocated");
        let dst_v = self.dense_v.as_mut().expect("dense_v allocated");
        let src_k = src_k.as_dtype(self.dtype);
        let src_v = src_v.as_dtype(self.dtype);

        if src_sink_len > 0 {
            let sl = src_sink_len as i32;
            let sk = src_k.slice(&[0, 0, 0], &[hkv, sl, dk]);
            let sv = src_v.slice(&[0, 0, 0], &[hkv, sl, dv]);
            *dst_k = dst_k.slice_set(&sk, &[kv_lo, 0, 0], &[kv_hi, sl, dk]);
            *dst_v = dst_v.slice_set(&sv, &[kv_lo, 0, 0], &[kv_hi, sl, dv]);
        }

        if src_ring_len == 0 {
            return (0, 0);
        }

        let src_slots = src_k.dim(1) as usize;
        let dst_ring_base = self.sink_capacity as i32;
        if src_ring_capacity == self.ring_capacity && src_sink_capacity == self.sink_capacity {
            let avail = src_slots
                .saturating_sub(src_sink_capacity)
                .min(self.ring_capacity);
            if avail > 0 {
                let s0 = src_sink_capacity as i32;
                let s1 = (src_sink_capacity + avail) as i32;
                let rk = src_k.slice(&[0, s0, 0], &[hkv, s1, dk]);
                let rv = src_v.slice(&[0, s0, 0], &[hkv, s1, dv]);
                *dst_k = dst_k.slice_set(
                    &rk,
                    &[kv_lo, dst_ring_base, 0],
                    &[kv_hi, dst_ring_base + avail as i32, dk],
                );
                *dst_v = dst_v.slice_set(
                    &rv,
                    &[kv_lo, dst_ring_base, 0],
                    &[kv_hi, dst_ring_base + avail as i32, dv],
                );
            }
            (src_ring_start, src_ring_len)
        } else {
            // Unwrap ring linearly into slot 0..src_ring_len.
            let first = src_ring_len.min(src_ring_capacity.saturating_sub(src_ring_start));
            let s0 = (src_sink_capacity + src_ring_start) as i32;
            let k1 = src_k.slice(&[0, s0, 0], &[hkv, s0 + first as i32, dk]);
            let v1 = src_v.slice(&[0, s0, 0], &[hkv, s0 + first as i32, dv]);
            *dst_k = dst_k.slice_set(
                &k1,
                &[kv_lo, dst_ring_base, 0],
                &[kv_hi, dst_ring_base + first as i32, dk],
            );
            *dst_v = dst_v.slice_set(
                &v1,
                &[kv_lo, dst_ring_base, 0],
                &[kv_hi, dst_ring_base + first as i32, dv],
            );
            if first < src_ring_len {
                let rem = (src_ring_len - first) as i32;
                let r0 = src_sink_capacity as i32;
                let k2 = src_k.slice(&[0, r0, 0], &[hkv, r0 + rem, dk]);
                let v2 = src_v.slice(&[0, r0, 0], &[hkv, r0 + rem, dv]);
                let d0 = dst_ring_base + first as i32;
                *dst_k = dst_k.slice_set(&k2, &[kv_lo, d0, 0], &[kv_hi, d0 + rem, dk]);
                *dst_v = dst_v.slice_set(&v2, &[kv_lo, d0, 0], &[kv_hi, d0 + rem, dv]);
            }
            (0, src_ring_len)
        }
    }

    pub(super) fn load_uniform_slot(
        &mut self,
        batch_idx: usize,
        rows: usize,
        snap: UniformTurboSnapshot,
    ) -> Result<usize, Exception> {
        if snap.batch != 1
            || snap.heads != self.kv_heads
            || snap.dim != self.dim
            || snap.value_dim != self.value_dim
        {
            return Err(Exception::custom(format!(
                "FusedBatchKVCache::load_slot: TurboQuant geometry mismatch \
                 (got batch={} heads={} dim={} vdim={}; expected 1/{}/{}/{})",
                snap.batch,
                snap.heads,
                snap.dim,
                snap.value_dim,
                self.kv_heads,
                self.dim,
                self.value_dim
            )));
        }
        // Align storage dtype to the loaded snapshot while empty.
        if self.dense_k.is_none() {
            self.dtype = snap.dtype;
        }
        self.ensure_dense(rows);
        self.ensure_uniform_mode(rows, snap.cold_len.max(1), Some(snap.state))?;

        let kv_lo = (batch_idx * self.kv_heads) as i32;
        let kv_hi = ((batch_idx + 1) * self.kv_heads) as i32;
        let (ring_start, ring_len) = self.copy_dense_from_snapshot(
            kv_lo,
            kv_hi,
            &snap.dense_keys,
            &snap.dense_values,
            snap.sink_capacity,
            snap.sink_len,
            snap.ring_capacity,
            snap.ring_start,
            snap.ring_len,
        );
        if let Some(TurboModeState::Uniform { cold, .. }) = &mut self.mode {
            cold.copy_slot_from_snapshot(
                kv_lo,
                kv_hi,
                snap.cold_len,
                &snap.k_packed,
                &snap.k_scale,
                &snap.v_packed,
                &snap.v_scale,
                snap.frame_center.as_ref(),
                snap.frame_scale.as_ref(),
            );
        }
        self.slots[batch_idx] = TurboSlotMeta {
            n_cold: snap.cold_len,
            n_sink: snap.sink_len,
            ring_start,
            ring_len,
            has_frame: snap.frame_center.is_some(),
            total_tokens: snap.offset,
        };
        Ok(snap.offset)
    }

    pub(super) fn load_mixed_slot(
        &mut self,
        batch_idx: usize,
        rows: usize,
        snap: MixedTurboSnapshot,
    ) -> Result<usize, Exception> {
        if snap.batch != 1
            || snap.heads != self.kv_heads
            || snap.dim != self.dim
            || snap.value_dim != self.value_dim
        {
            return Err(Exception::custom(format!(
                "FusedBatchKVCache::load_slot: mixed TurboQuant geometry mismatch \
                 (got batch={} heads={} dim={} vdim={}; expected 1/{}/{}/{})",
                snap.batch,
                snap.heads,
                snap.dim,
                snap.value_dim,
                self.kv_heads,
                self.dim,
                self.value_dim
            )));
        }
        if self.dense_k.is_none() {
            self.dtype = snap.dtype;
        }
        self.ensure_dense(rows);
        self.ensure_mixed_mode(
            rows,
            snap.cold_len_out.max(1),
            snap.cold_len_reg.max(1),
            Some(snap.state),
        )?;

        let kv_lo = (batch_idx * self.kv_heads) as i32;
        let kv_hi = ((batch_idx + 1) * self.kv_heads) as i32;
        let (ring_start, ring_len) = self.copy_dense_from_snapshot(
            kv_lo,
            kv_hi,
            &snap.dense_keys,
            &snap.dense_values,
            snap.sink_capacity,
            snap.sink_len,
            snap.ring_capacity,
            snap.ring_start,
            snap.ring_len,
        );
        if let Some(TurboModeState::Mixed {
            cold_out,
            cold_reg,
            channels,
            ..
        }) = &mut self.mode
        {
            cold_out.copy_slot_from_snapshot(
                kv_lo,
                kv_hi,
                snap.cold_len_out,
                &snap.k_packed_out,
                &snap.k_scale_out,
                &snap.v_packed_out,
                &snap.v_scale_out,
                snap.frame_center_out.as_ref(),
                snap.frame_scale_out.as_ref(),
            );
            cold_reg.copy_slot_from_snapshot(
                kv_lo,
                kv_hi,
                snap.cold_len_reg,
                &snap.k_packed_reg,
                &snap.k_scale_reg,
                &snap.v_packed_reg,
                &snap.v_scale_reg,
                snap.frame_center_reg.as_ref(),
                snap.frame_scale_reg.as_ref(),
            );
            channels.write_slot(
                batch_idx as i32,
                self.kv_heads as i32,
                self.dim as i32,
                self.value_dim as i32,
                &snap.k_to_split,
                &snap.k_to_original,
                &snap.v_to_split,
                &snap.v_to_original,
            );
        }
        self.slots[batch_idx] = TurboSlotMeta {
            n_cold: snap.cold_len_reg,
            n_sink: snap.sink_len,
            ring_start,
            ring_len,
            has_frame: snap.frame_center_reg.is_some(),
            total_tokens: snap.offset,
        };
        Ok(snap.offset)
    }

    fn write_dense_slot(&mut self, kv_lo: i32, kv_hi: i32, phys: usize, k: &Array, v: &Array) {
        let dk = self.dim as i32;
        let dv = self.value_dim as i32;
        let p = phys as i32;
        let dst_k = self.dense_k.as_mut().expect("dense_k allocated");
        let dst_v = self.dense_v.as_mut().expect("dense_v allocated");
        let k = k.as_dtype(self.dtype);
        let v = v.as_dtype(self.dtype);
        *dst_k = dst_k.slice_set(&k, &[kv_lo, p, 0], &[kv_hi, p + 1, dk]);
        *dst_v = dst_v.slice_set(&v, &[kv_lo, p, 0], &[kv_hi, p + 1, dv]);
    }

    fn read_ring_range(&self, kv_lo: i32, kv_hi: i32, start: usize, len: usize) -> (Array, Array) {
        let hkv = kv_hi - kv_lo;
        let dk = self.dim as i32;
        let dv = self.value_dim as i32;
        let src_k = self.dense_k.as_ref().expect("dense_k allocated");
        let src_v = self.dense_v.as_ref().expect("dense_v allocated");
        let first = len.min(self.ring_capacity.saturating_sub(start));
        let take = |src: &Array, w: i32| {
            let s0 = (self.sink_capacity + start) as i32;
            let a = src.slice(&[kv_lo, s0, 0], &[kv_hi, s0 + first as i32, w]);
            if first == len {
                a
            } else {
                let r0 = self.sink_capacity as i32;
                let rem = (len - first) as i32;
                let b = src.slice(&[kv_lo, r0, 0], &[kv_hi, r0 + rem, w]);
                debug_assert_eq!(a.dim(0), hkv);
                a.concatenate_2(&b, 1)
            }
        };
        (take(src_k, dk), take(src_v, dv))
    }

    fn compress_slot_tokens(
        &mut self,
        slot_idx: usize,
        keys: &Array,
        values: &Array,
    ) -> Result<(), Exception> {
        let kv_lo = (slot_idx * self.kv_heads) as i32;
        let kv_hi = ((slot_idx + 1) * self.kv_heads) as i32;
        let meta = self.slots[slot_idx];
        let tokens = keys.dim(1) as usize;
        let has_frame = match self.mode.as_mut().expect("turbo mode initialized") {
            TurboModeState::Uniform { state, cold } => cold.compress_slot(
                &self.config,
                state.keys(),
                state.values(),
                kv_lo,
                kv_hi,
                meta.n_cold,
                meta.has_frame,
                keys,
                values,
            )?,
            TurboModeState::Mixed {
                state,
                cold_out,
                cold_reg,
                ..
            } => {
                let dim_out = state.key_outlier_count() as i32;
                let vdim_out = state.value_outlier_count() as i32;
                let k_out = keys.slice(&[0, 0, 0], &[kv_hi - kv_lo, tokens as i32, dim_out]);
                let k_reg = keys.slice(
                    &[0, 0, dim_out],
                    &[kv_hi - kv_lo, tokens as i32, self.dim as i32],
                );
                let v_out = values.slice(&[0, 0, 0], &[kv_hi - kv_lo, tokens as i32, vdim_out]);
                let v_reg = values.slice(
                    &[0, 0, vdim_out],
                    &[kv_hi - kv_lo, tokens as i32, self.value_dim as i32],
                );
                let f_out = cold_out.compress_slot(
                    &self.config,
                    state.outlier().keys(),
                    state.outlier().values(),
                    kv_lo,
                    kv_hi,
                    meta.n_cold,
                    meta.has_frame,
                    &k_out,
                    &v_out,
                )?;
                let f_reg = cold_reg.compress_slot(
                    &self.config,
                    state.regular().keys(),
                    state.regular().values(),
                    kv_lo,
                    kv_hi,
                    meta.n_cold,
                    meta.has_frame,
                    &k_reg,
                    &v_reg,
                )?;
                f_out || f_reg
            }
        };
        let slot = &mut self.slots[slot_idx];
        slot.n_cold += tokens;
        slot.has_frame = has_frame;
        Ok(())
    }

    fn append_single_slot(
        &mut self,
        slot_idx: usize,
        new_k_row: &Array,
        new_v_row: &Array,
    ) -> Result<(), Exception> {
        let kv_lo = (slot_idx * self.kv_heads) as i32;
        let kv_hi = ((slot_idx + 1) * self.kv_heads) as i32;
        let (k_row, v_row) = match &self.mode {
            Some(TurboModeState::Mixed { channels, .. }) => {
                let s = slot_idx as i32;
                let hkv = self.kv_heads as i32;
                let k_idx = channels
                    .k_to_split
                    .slice(&[s, 0, 0, 0], &[s + 1, hkv, 1, self.dim as i32])
                    .reshape(&[hkv, 1, self.dim as i32]);
                let v_idx = channels
                    .v_to_split
                    .slice(&[s, 0, 0, 0], &[s + 1, hkv, 1, self.value_dim as i32])
                    .reshape(&[hkv, 1, self.value_dim as i32]);
                (
                    new_k_row.take_along_axis(&k_idx, 2),
                    new_v_row.take_along_axis(&v_idx, 2),
                )
            }
            _ => (new_k_row.clone(), new_v_row.clone()),
        };

        let meta = self.slots[slot_idx];
        if meta.n_sink < self.sink_capacity {
            let phys = meta.n_sink;
            self.write_dense_slot(kv_lo, kv_hi, phys, &k_row, &v_row);
            self.slots[slot_idx].n_sink += 1;
        } else if let Some(window) = self.config.recent_window {
            if meta.ring_len + 1 > self.ring_capacity {
                let evict_n = meta.ring_len + 1 - window;
                let (ev_k, ev_v) = self.read_ring_range(kv_lo, kv_hi, meta.ring_start, evict_n);
                {
                    let slot = &mut self.slots[slot_idx];
                    slot.ring_start = (slot.ring_start + evict_n) % self.ring_capacity;
                    slot.ring_len -= evict_n;
                }
                self.compress_slot_tokens(slot_idx, &ev_k, &ev_v)?;
            }
            let updated = self.slots[slot_idx];
            let at = (updated.ring_start + updated.ring_len) % self.ring_capacity;
            self.write_dense_slot(kv_lo, kv_hi, self.sink_capacity + at, &k_row, &v_row);
            self.slots[slot_idx].ring_len += 1;
        } else if conditions_keys(&self.config) && !meta.has_frame {
            if meta.ring_len + 1 < FRAME_MIN_TOKENS {
                let at = (meta.ring_start + meta.ring_len) % self.ring_capacity.max(1);
                self.write_dense_slot(kv_lo, kv_hi, self.sink_capacity + at, &k_row, &v_row);
                self.slots[slot_idx].ring_len += 1;
            } else {
                let (prev_k, prev_v) =
                    self.read_ring_range(kv_lo, kv_hi, meta.ring_start, meta.ring_len);
                self.slots[slot_idx].ring_start = 0;
                self.slots[slot_idx].ring_len = 0;
                let all_k = prev_k.concatenate_2(&k_row, 1);
                let all_v = prev_v.concatenate_2(&v_row, 1);
                self.compress_slot_tokens(slot_idx, &all_k, &all_v)?;
            }
        } else {
            self.compress_slot_tokens(slot_idx, &k_row, &v_row)?;
        }
        self.slots[slot_idx].total_tokens += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_batched(
        &mut self,
        rows: usize,
        active_indices: &[usize],
        queries: &Array,
        new_k: &Array,
        new_v: &Array,
        scale: f32,
        sliding_window: Option<usize>,
    ) -> Result<Array, Exception> {
        if self.dense_k.is_none() {
            self.dtype = new_k.dtype_raw();
        }
        self.ensure_dense(rows);
        if self.mode.is_none() {
            if self.config.is_mixed() {
                self.ensure_mixed_mode(rows, 1, 1, None)?;
            } else {
                self.ensure_uniform_mode(rows, 1, None)?;
            }
        }

        let hkv = self.kv_heads as i32;
        let dk = self.dim as i32;
        let dv = self.value_dim as i32;
        for (n, &slot_idx) in active_indices.iter().enumerate() {
            let n_i = n as i32;
            let k_row = new_k
                .slice(&[n_i, 0, 0, 0], &[n_i + 1, hkv, 1, dk])
                .reshape(&[hkv, 1, dk]);
            let v_row = new_v
                .slice(&[n_i, 0, 0, 0], &[n_i + 1, hkv, 1, dv])
                .reshape(&[hkv, 1, dv]);
            self.append_single_slot(slot_idx, &k_row, &v_row)?;
        }

        let n_active = active_indices.len();
        let q_heads = queries.dim(1) as usize;
        let first = active_indices[0];
        let consecutive = active_indices
            .iter()
            .enumerate()
            .all(|(i, &slot)| slot == first + i);
        let first_kv = (first * self.kv_heads) as i32;
        let n_active_kv = (n_active * self.kv_heads) as i32;
        let kv_gather = (!consecutive).then(|| {
            let mut idx = Vec::with_capacity(n_active * self.kv_heads);
            for &slot in active_indices {
                let base = slot * self.kv_heads;
                for h in 0..self.kv_heads {
                    idx.push((base + h) as i32);
                }
            }
            Array::from_i32_slice(&idx)
        });
        let row_gather = (!consecutive).then(|| {
            let idx: Vec<i32> = active_indices.iter().map(|&s| s as i32).collect();
            Array::from_i32_slice(&idx)
        });

        let dense_k_all = self.dense_k.as_ref().expect("dense_k allocated");
        let dense_v_all = self.dense_v.as_ref().expect("dense_v allocated");
        let dense_k = match &kv_gather {
            Some(idx) => dense_k_all.take_axis(idx, 0),
            None => dense_k_all.slice(
                &[first_kv, 0, 0],
                &[first_kv + n_active_kv, self.dense_capacity as i32, dk],
            ),
        };
        let dense_v = match &kv_gather {
            Some(idx) => dense_v_all.take_axis(idx, 0),
            None => dense_v_all.slice(
                &[first_kv, 0, 0],
                &[first_kv + n_active_kv, self.dense_capacity as i32, dv],
            ),
        };

        let batch_rows: Vec<TurboQuantBatchRow> = active_indices
            .iter()
            .map(|&slot| self.slots[slot].to_batch_row(sliding_window))
            .collect();
        let any_frame = active_indices
            .iter()
            .any(|&slot| self.slots[slot].has_frame);

        match self.mode.as_ref().expect("turbo mode initialized") {
            TurboModeState::Uniform { state, cold } => {
                let (kp, ks, vp, vs, center, key_scale) =
                    cold.gather_active(kv_gather.as_ref(), first_kv, n_active_kv);
                let use_center = any_frame && self.config.center_keys;
                let use_scale = any_frame && self.config.scale_key_channels;
                batched_decode_attention_with_key_scale(
                    &BatchedDecodeArgs {
                        queries,
                        scale,
                        k_packed: &kp,
                        k_scale: &ks,
                        v_packed: &vp,
                        v_scale: &vs,
                        dense_k: &dense_k,
                        dense_v: &dense_v,
                        keys: state.keys(),
                        values: state.values(),
                        cold_capacity: cold.capacity,
                        dense_capacity: self.dense_capacity,
                        ring_capacity: self.ring_capacity,
                        batch_rows: &batch_rows,
                        center: use_center.then_some(&center),
                        sink_logits: None,
                        q_heads,
                        kv_heads: self.kv_heads,
                        dim: self.dim,
                        value_dim: self.value_dim,
                    },
                    use_scale.then_some(&key_scale),
                )
                .map_err(rt_err)
            }
            TurboModeState::Mixed {
                state,
                cold_out,
                cold_reg,
                channels,
            } => {
                let (kpo, kso, vpo, vso, co, fso) =
                    cold_out.gather_active(kv_gather.as_ref(), first_kv, n_active_kv);
                let (kpr, ksr, vpr, vsr, cr, fsr) =
                    cold_reg.gather_active(kv_gather.as_ref(), first_kv, n_active_kv);
                let take_row = |a: &Array, w: i32| match &row_gather {
                    Some(idx) => a.take_axis(idx, 0),
                    None => a.slice(
                        &[first as i32, 0, 0, 0],
                        &[(first + n_active) as i32, hkv, 1, w],
                    ),
                };
                let k_to_split = take_row(&channels.k_to_split, dk);
                let v_to_original = take_row(&channels.v_to_original, dv);
                let q_split = gather_gqa(&k_to_split, queries, self.kv_heads);

                let use_center = any_frame && self.config.center_keys;
                let use_scale = any_frame && self.config.scale_key_channels;
                let out_split = batched_decode_attention_mixed(&MixedBatchedDecodeArgs {
                    queries_split: &q_split,
                    scale,
                    state,
                    k_packed_out: &kpo,
                    k_scale_out: &kso,
                    v_packed_out: &vpo,
                    v_scale_out: &vso,
                    k_packed_reg: &kpr,
                    k_scale_reg: &ksr,
                    v_packed_reg: &vpr,
                    v_scale_reg: &vsr,
                    dense_k: &dense_k,
                    dense_v: &dense_v,
                    cold_capacity_out: cold_out.capacity,
                    cold_capacity_reg: cold_reg.capacity,
                    dense_capacity: self.dense_capacity,
                    ring_capacity: self.ring_capacity,
                    batch_rows: &batch_rows,
                    center_out: use_center.then_some(&co),
                    center_reg: use_center.then_some(&cr),
                    key_scale_out: use_scale.then_some(&fso),
                    key_scale_reg: use_scale.then_some(&fsr),
                    sink_logits: None,
                    q_heads,
                    kv_heads: self.kv_heads,
                    dim: self.dim,
                    value_dim: self.value_dim,
                })
                .map_err(rt_err)?;
                Ok(gather_gqa(&v_to_original, &out_split, self.kv_heads))
            }
        }
    }
}
