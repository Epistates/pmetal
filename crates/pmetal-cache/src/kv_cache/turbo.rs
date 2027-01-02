//! One layer of the TurboQuant KV cache: the runtime's compressed caches
//! behind the shape the shared path's [`KVCache`](super::KVCache) needs.
//!
//! The quantizer, the packed format, the key frame, the sinks and recent ring
//! and the attention kernels are `pmetal_runtime::turboquant`'s, the same
//! ones the native engines run. A configuration with mixed-precision tensors
//! (the 2.5- and 3.5-bit presets) is held by a
//! [`MixedQuantizedKvCache`]; every other one by a [`QuantizedKvCache`].
//!
//! Restored layers deserialized from persistent `PMKV0001` SSD snapshots keep
//! their packed 2–4 bit codes, per-token scales, key-conditioning frame,
//! dense sink+ring tokens, and (for mixed presets) outlier channel permutation
//! tables directly without dequantizing or re-quantizing, and run the exact
//! same packed Metal attention kernels (`batched_decode_attention_with_key_scale`
//! / `batched_decode_attention_mixed`).

use std::collections::HashMap;
use std::sync::Arc;

use pmetal_runtime::compat::{Array, Dtype, Exception, ops};
use pmetal_runtime::turboquant::{
    BatchedDecodeArgs, Encoded, MixedBatchedDecodeArgs, MixedQuantizedKvCache,
    MixedTurboQuantState, MixedTurboSnapshot, QuantizedKvCache, Quantizer, TurboQuantBatchRow,
    TurboQuantConfig, TurboQuantState, TurboQuantTensorConfig, UniformTurboSnapshot,
    batched_decode_attention_mixed, batched_decode_attention_with_key_scale, first_visible,
    words_per_row,
};

use super::ExportedLayerMeta;

/// Deterministic Haar-orthogonal rotation seed shared with `pmetal-runtime`.
pub(crate) const TURBOQUANT_ROTATION_SEED: u64 = 0x5442_5155_414e_544d;

/// Rotation family identifier stored in `PMKV0001` fingerprints.
pub(crate) const TURBOQUANT_ROTATION_KIND: &str = "haar_orthogonal_v1";

/// Minimum sample count used when calibrating a per-head `KeyFrame`.
const FRAME_MIN_TOKENS: usize = 16;

/// Growth granularity for restored cold stores.
const COLD_GROWTH_STEP: usize = 256;

/// Matches `pmetal_runtime::turboquant::store::SCALE_RATIO_LIMIT`.
const SCALE_RATIO_LIMIT: f32 = 16.0;

fn round_up(n: usize, step: usize) -> usize {
    n.div_ceil(step) * step
}

fn conditions_keys(config: &TurboQuantConfig) -> bool {
    config.center_keys || config.scale_key_channels
}

fn failure(err: pmetal_runtime::RuntimeError) -> Exception {
    Exception::custom(err.to_string())
}

fn calibrate_key_frame(keys: &Array, center: bool, scale: bool) -> (Array, Option<Array>) {
    let x = keys.as_dtype(Dtype::Float32.as_i32());
    let kv_rows = x.dim(0);
    let dim = x.dim(2);
    let mean = if center {
        x.mean_axis(1, false)
    } else {
        ops::zeros(&[kv_rows, dim], Dtype::Float32)
    };
    let scale_arr = scale.then(|| {
        let about = x.subtract(&mean.expand_dims(1));
        let variance = about.multiply(&about).mean_axis(1, false);
        let typical = variance.mean_axis(-1, true).sqrt();
        let ratio = variance
            .sqrt()
            .divide(&typical.add_scalar(f32::MIN_POSITIVE));
        let lo = Array::scalar_like(1.0 / SCALE_RATIO_LIMIT, &ratio);
        let hi = Array::scalar_like(SCALE_RATIO_LIMIT, &ratio);
        ratio.clip(Some(&lo), Some(&hi))
    });
    mean.async_eval_ref();
    if let Some(ref s) = scale_arr {
        s.async_eval_ref();
    }
    (mean, scale_arr)
}

/// Unwrap the active circular ring segment `[ring_start..ring_start+ring_len]`
/// from `[kv_rows, sink_capacity + ring_capacity, width]` into a contiguous
/// `[kv_rows, ring_len, width]` tensor.
fn unwrap_ring_slice(
    dense: &Array,
    kv_rows: usize,
    sink_capacity: usize,
    ring_capacity: usize,
    ring_start: usize,
    ring_len: usize,
    width: usize,
) -> Array {
    let kv = kv_rows as i32;
    let w = width as i32;
    let first = ring_len.min(ring_capacity.saturating_sub(ring_start));
    let s0 = (sink_capacity + ring_start) as i32;
    let head = dense.slice(&[0, s0, 0], &[kv, s0 + first as i32, w]);
    if first == ring_len {
        head
    } else {
        let rem = (ring_len - first) as i32;
        let r0 = sink_capacity as i32;
        let tail = dense.slice(&[0, r0, 0], &[kv, r0 + rem, w]);
        head.concatenate_2(&tail, 1)
    }
}

/// Permute `[B, q_heads, 1, D]` queries or attention outputs along axis 3 using
/// per-KV-head index table `[B, kv_heads, 1, D]`.
fn gather_gqa(index: &Array, x: &Array, kv_heads: usize) -> Array {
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

/// Packed cold group (`[kv_rows, capacity, words]` u32 + `[kv_rows, capacity]` f32)
/// with optional key-conditioning frame for restored TurboQuant caches.
#[derive(Debug, Clone)]
struct RestoredColdGroup {
    k_packed: Array,
    k_scale: Array,
    v_packed: Array,
    v_scale: Array,
    len: usize,
    capacity: usize,
    k_words: usize,
    v_words: usize,
    dim: usize,
    value_dim: usize,
    frame_center: Option<Array>,
    frame_scale: Option<Array>,
}

impl RestoredColdGroup {
    #[allow(clippy::too_many_arguments)]
    fn from_active(
        kv_rows: usize,
        dim: usize,
        value_dim: usize,
        k_words: usize,
        v_words: usize,
        cold_len: usize,
        k_packed: Option<Array>,
        k_scale: Option<Array>,
        v_packed: Option<Array>,
        v_scale: Option<Array>,
        frame_center: Option<Array>,
        frame_scale: Option<Array>,
    ) -> Self {
        if cold_len == 0 {
            Self {
                k_packed: ops::zeros(&[kv_rows as i32, 1, k_words as i32], Dtype::Uint32),
                k_scale: ops::zeros(&[kv_rows as i32, 1], Dtype::Float32),
                v_packed: ops::zeros(&[kv_rows as i32, 1, v_words as i32], Dtype::Uint32),
                v_scale: ops::zeros(&[kv_rows as i32, 1], Dtype::Float32),
                len: 0,
                capacity: 1,
                k_words,
                v_words,
                dim,
                value_dim,
                frame_center,
                frame_scale,
            }
        } else {
            let kp = k_packed.unwrap_or_else(|| {
                ops::zeros(
                    &[kv_rows as i32, cold_len as i32, k_words as i32],
                    Dtype::Uint32,
                )
            });
            let ks = k_scale
                .unwrap_or_else(|| ops::zeros(&[kv_rows as i32, cold_len as i32], Dtype::Float32));
            let vp = v_packed.unwrap_or_else(|| {
                ops::zeros(
                    &[kv_rows as i32, cold_len as i32, v_words as i32],
                    Dtype::Uint32,
                )
            });
            let vs = v_scale
                .unwrap_or_else(|| ops::zeros(&[kv_rows as i32, cold_len as i32], Dtype::Float32));
            Self {
                k_packed: kp,
                k_scale: ks,
                v_packed: vp,
                v_scale: vs,
                len: cold_len,
                capacity: cold_len,
                k_words,
                v_words,
                dim,
                value_dim,
                frame_center,
                frame_scale,
            }
        }
    }

    fn nbytes(&self) -> usize {
        self.k_packed.nbytes()
            + self.k_scale.nbytes()
            + self.v_packed.nbytes()
            + self.v_scale.nbytes()
            + self.frame_center.as_ref().map_or(0, Array::nbytes)
            + self.frame_scale.as_ref().map_or(0, Array::nbytes)
    }

    fn eval(&self) {
        self.k_packed.eval();
        self.k_scale.eval();
        self.v_packed.eval();
        self.v_scale.eval();
        if let Some(ref c) = self.frame_center {
            c.eval();
        }
        if let Some(ref s) = self.frame_scale {
            s.eval();
        }
    }

    fn ensure_capacity(&mut self, kv_rows: usize, needed: usize) {
        if needed <= self.capacity {
            return;
        }
        let target = round_up(
            needed.max(self.capacity + self.capacity / 2),
            COLD_GROWTH_STEP,
        );
        let extra = (target - self.capacity) as i32;
        let r = kv_rows as i32;
        self.k_packed = self.k_packed.concatenate_2(
            &ops::zeros(&[r, extra, self.k_words as i32], Dtype::Uint32),
            1,
        );
        self.k_scale = self
            .k_scale
            .concatenate_2(&ops::zeros(&[r, extra], Dtype::Float32), 1);
        self.v_packed = self.v_packed.concatenate_2(
            &ops::zeros(&[r, extra, self.v_words as i32], Dtype::Uint32),
            1,
        );
        self.v_scale = self
            .v_scale
            .concatenate_2(&ops::zeros(&[r, extra], Dtype::Float32), 1);
        self.capacity = target;
    }

    fn compress_append(
        &mut self,
        config: &TurboQuantConfig,
        keys_q: &Quantizer,
        values_q: &Quantizer,
        kv_rows: usize,
        keys: &Array,
        values: &Array,
    ) -> Result<(), Exception> {
        let tokens = keys.dim(1) as usize;
        if tokens == 0 {
            return Ok(());
        }
        if conditions_keys(config) && self.frame_center.is_none() {
            if tokens < FRAME_MIN_TOKENS {
                self.frame_center = Some(ops::zeros(
                    &[kv_rows as i32, self.dim as i32],
                    Dtype::Float32,
                ));
                self.frame_scale = config
                    .scale_key_channels
                    .then(|| ops::ones(&[kv_rows as i32, self.dim as i32], Dtype::Float32));
            } else {
                let (center, scale) =
                    calibrate_key_frame(keys, config.center_keys, config.scale_key_channels);
                self.frame_center = Some(center);
                self.frame_scale = scale;
            }
        }
        let k_f32 = if let Some(ref center) = self.frame_center {
            let shifted = keys
                .as_dtype(Dtype::Float32.as_i32())
                .subtract(&center.expand_dims(1));
            if let Some(ref scale) = self.frame_scale {
                shifted.divide(&scale.expand_dims(1))
            } else {
                shifted
            }
        } else {
            keys.as_dtype(Dtype::Float32.as_i32())
        };
        let v_f32 = values.as_dtype(Dtype::Float32.as_i32());
        let n_flat = (kv_rows * tokens) as i32;
        let k_enc = keys_q
            .encode(&k_f32.reshape(&[n_flat, self.dim as i32]))
            .map_err(failure)?;
        let v_enc = values_q
            .encode(&v_f32.reshape(&[n_flat, self.value_dim as i32]))
            .map_err(failure)?;

        let at = self.len;
        self.ensure_capacity(kv_rows, at + tokens);
        let r = kv_rows as i32;
        let a = at as i32;
        let e = (at + tokens) as i32;
        let kp = k_enc
            .packed
            .reshape(&[r, tokens as i32, self.k_words as i32]);
        let ks = k_enc.scales.reshape(&[r, tokens as i32]);
        let vp = v_enc
            .packed
            .reshape(&[r, tokens as i32, self.v_words as i32]);
        let vs = v_enc.scales.reshape(&[r, tokens as i32]);
        self.k_packed = self
            .k_packed
            .slice_set(&kp, &[0, a, 0], &[r, e, self.k_words as i32]);
        self.k_scale = self.k_scale.slice_set(&ks, &[0, a], &[r, e]);
        self.v_packed = self
            .v_packed
            .slice_set(&vp, &[0, a, 0], &[r, e, self.v_words as i32]);
        self.v_scale = self.v_scale.slice_set(&vs, &[0, a], &[r, e]);
        self.len += tokens;
        Ok(())
    }

    fn dequantize(
        &self,
        keys_q: &Quantizer,
        values_q: &Quantizer,
        kv_rows: usize,
    ) -> Result<(Array, Array), Exception> {
        let decode_one = |packed: &Array,
                          scale: &Array,
                          q: &Quantizer,
                          words: usize|
         -> Result<Array, Exception> {
            let enc = Encoded {
                packed: packed
                    .slice(&[0, 0, 0], &[kv_rows as i32, self.len as i32, words as i32])
                    .reshape(&[(kv_rows * self.len) as i32, words as i32]),
                scales: scale
                    .slice(&[0, 0], &[kv_rows as i32, self.len as i32])
                    .reshape(&[(kv_rows * self.len) as i32]),
            };
            Ok(q.decode(&enc).map_err(failure)?.reshape(&[
                kv_rows as i32,
                self.len as i32,
                q.dim() as i32,
            ]))
        };
        let mut k = decode_one(&self.k_packed, &self.k_scale, keys_q, self.k_words)?;
        if let Some(ref center) = self.frame_center {
            if let Some(ref scale) = self.frame_scale {
                k = k.multiply(&scale.expand_dims(1));
            }
            k = k.add(&center.expand_dims(1));
        }
        let v = decode_one(&self.v_packed, &self.v_scale, values_q, self.v_words)?;
        Ok((k, v))
    }

    fn drop_newest(&mut self, n: usize) -> usize {
        let dropped = n.min(self.len);
        self.len -= dropped;
        if self.len == 0 {
            self.frame_center = None;
            self.frame_scale = None;
        }
        dropped
    }
}

/// Restored dense sink + circular ring storage (`[kv_rows, dense_cap, width]`).
#[derive(Debug, Clone)]
struct RestoredDenseStore {
    keys: Array,
    values: Array,
    kv_rows: usize,
    dim: usize,
    value_dim: usize,
    dtype_raw: i32,
    sink_capacity: usize,
    sink_len: usize,
    ring_capacity: usize,
    ring_start: usize,
    ring_len: usize,
    dense_capacity: usize,
}

impl RestoredDenseStore {
    #[allow(clippy::too_many_arguments)]
    fn from_active(
        kv_rows: usize,
        dim: usize,
        value_dim: usize,
        dtype_raw: i32,
        sink_capacity: usize,
        sink_len: usize,
        ring_capacity: usize,
        ring_len: usize,
        sink_k: Option<Array>,
        sink_v: Option<Array>,
        ring_k: Option<Array>,
        ring_v: Option<Array>,
    ) -> Self {
        let dense_capacity = (sink_capacity + ring_capacity).max(1);
        let dt = Dtype::from_raw(dtype_raw);
        let mut keys = ops::zeros(&[kv_rows as i32, dense_capacity as i32, dim as i32], dt);
        let mut values = ops::zeros(
            &[kv_rows as i32, dense_capacity as i32, value_dim as i32],
            dt,
        );
        let kv = kv_rows as i32;
        if sink_len > 0
            && let (Some(sk), Some(sv)) = (sink_k, sink_v)
        {
            let sl = sink_len as i32;
            keys = keys.slice_set(&sk, &[0, 0, 0], &[kv, sl, dim as i32]);
            values = values.slice_set(&sv, &[0, 0, 0], &[kv, sl, value_dim as i32]);
        }
        if ring_len > 0
            && let (Some(rk), Some(rv)) = (ring_k, ring_v)
        {
            let r0 = sink_capacity as i32;
            let r1 = (sink_capacity + ring_len) as i32;
            keys = keys.slice_set(&rk, &[0, r0, 0], &[kv, r1, dim as i32]);
            values = values.slice_set(&rv, &[0, r0, 0], &[kv, r1, value_dim as i32]);
        }
        Self {
            keys,
            values,
            kv_rows,
            dim,
            value_dim,
            dtype_raw,
            sink_capacity,
            sink_len,
            ring_capacity,
            ring_start: 0,
            ring_len,
            dense_capacity,
        }
    }

    fn nbytes(&self) -> usize {
        self.keys.nbytes() + self.values.nbytes()
    }

    fn eval(&self) {
        self.keys.eval();
        self.values.eval();
    }

    fn write_slot(&mut self, phys: usize, k: &Array, v: &Array) {
        let kv = self.kv_rows as i32;
        let p = phys as i32;
        let k_cast = k.as_dtype(self.dtype_raw);
        let v_cast = v.as_dtype(self.dtype_raw);
        self.keys = self
            .keys
            .slice_set(&k_cast, &[0, p, 0], &[kv, p + 1, self.dim as i32]);
        self.values =
            self.values
                .slice_set(&v_cast, &[0, p, 0], &[kv, p + 1, self.value_dim as i32]);
    }

    fn read_ring_range(&self, start: usize, len: usize) -> (Array, Array) {
        (
            unwrap_ring_slice(
                &self.keys,
                self.kv_rows,
                self.sink_capacity,
                self.ring_capacity,
                start,
                len,
                self.dim,
            ),
            unwrap_ring_slice(
                &self.values,
                self.kv_rows,
                self.sink_capacity,
                self.ring_capacity,
                start,
                len,
                self.value_dim,
            ),
        )
    }

    fn ordered_parts(&self, is_keys: bool) -> (Option<Array>, Option<Array>) {
        let src = if is_keys { &self.keys } else { &self.values };
        let width = if is_keys { self.dim } else { self.value_dim };
        let sink = (self.sink_len > 0).then(|| {
            src.slice(
                &[0, 0, 0],
                &[self.kv_rows as i32, self.sink_len as i32, width as i32],
            )
        });
        let ring = (self.ring_len > 0).then(|| {
            unwrap_ring_slice(
                src,
                self.kv_rows,
                self.sink_capacity,
                self.ring_capacity,
                self.ring_start,
                self.ring_len,
                width,
            )
        });
        (sink, ring)
    }
}

/// Uniform TurboQuant cache restored directly from a `PMKV0001` snapshot
/// without dequantizing/re-quantizing its compressed codes.
#[derive(Debug, Clone)]
struct RestoredUniformTurbo {
    config: TurboQuantConfig,
    batch: usize,
    heads: usize,
    dim: usize,
    value_dim: usize,
    dtype_raw: i32,
    offset: usize,
    state: Arc<TurboQuantState>,
    cold: RestoredColdGroup,
    dense: RestoredDenseStore,
}

impl RestoredUniformTurbo {
    fn kv_rows(&self) -> usize {
        self.batch * self.heads
    }

    fn len(&self) -> usize {
        self.offset
    }

    fn cold_len(&self) -> usize {
        self.cold.len
    }

    fn nbytes(&self) -> usize {
        self.cold.nbytes() + self.dense.nbytes()
    }

    fn eval(&self) {
        self.cold.eval();
        self.dense.eval();
    }

    fn reset(&mut self) {
        self.offset = 0;
        self.cold.len = 0;
        self.cold.frame_center = None;
        self.cold.frame_scale = None;
        self.dense.sink_len = 0;
        self.dense.ring_start = 0;
        self.dense.ring_len = 0;
    }

    fn truncate(&mut self, n: usize) -> usize {
        let drop = n.min(self.offset);
        if drop == 0 {
            return 0;
        }
        let mut rem = drop;
        let from_ring = rem.min(self.dense.ring_len);
        self.dense.ring_len -= from_ring;
        if self.dense.ring_len == 0 {
            self.dense.ring_start = 0;
        }
        rem -= from_ring;

        let from_cold = self.cold.drop_newest(rem);
        rem -= from_cold;

        let from_sink = rem.min(self.dense.sink_len);
        self.dense.sink_len -= from_sink;

        self.offset -= drop;
        drop
    }

    fn append(&mut self, keys: &Array, values: &Array) -> Result<(), Exception> {
        let seq = keys.dim(2) as usize;
        if seq == 0 {
            return Ok(());
        }
        let kv = self.kv_rows() as i32;
        let dk = self.dim as i32;
        let dv = self.value_dim as i32;
        let k_flat = keys.reshape(&[kv, seq as i32, dk]);
        let v_flat = values.reshape(&[kv, seq as i32, dv]);
        for t in 0..seq {
            let ti = t as i32;
            let k_tok = k_flat.slice(&[0, ti, 0], &[kv, ti + 1, dk]);
            let v_tok = v_flat.slice(&[0, ti, 0], &[kv, ti + 1, dv]);
            self.append_one(&k_tok, &v_tok)?;
        }
        Ok(())
    }

    fn append_one(&mut self, k_tok: &Array, v_tok: &Array) -> Result<(), Exception> {
        let kv_rows = self.kv_rows();
        if self.dense.sink_len < self.dense.sink_capacity {
            let phys = self.dense.sink_len;
            self.dense.write_slot(phys, k_tok, v_tok);
            self.dense.sink_len += 1;
        } else if let Some(window) = self.config.recent_window {
            if self.dense.ring_len + 1 > self.dense.ring_capacity {
                let evict_n = self.dense.ring_len + 1 - window;
                let (ev_k, ev_v) = self.dense.read_ring_range(self.dense.ring_start, evict_n);
                self.dense.ring_start =
                    (self.dense.ring_start + evict_n) % self.dense.ring_capacity;
                self.dense.ring_len -= evict_n;
                self.cold.compress_append(
                    &self.config,
                    self.state.keys(),
                    self.state.values(),
                    kv_rows,
                    &ev_k,
                    &ev_v,
                )?;
            }
            let at = (self.dense.ring_start + self.dense.ring_len) % self.dense.ring_capacity;
            self.dense
                .write_slot(self.dense.sink_capacity + at, k_tok, v_tok);
            self.dense.ring_len += 1;
        } else if conditions_keys(&self.config) && self.cold.frame_center.is_none() {
            if self.dense.ring_len + 1 < FRAME_MIN_TOKENS {
                let at =
                    (self.dense.ring_start + self.dense.ring_len) % self.dense.ring_capacity.max(1);
                self.dense
                    .write_slot(self.dense.sink_capacity + at, k_tok, v_tok);
                self.dense.ring_len += 1;
            } else {
                let (prev_k, prev_v) = self
                    .dense
                    .read_ring_range(self.dense.ring_start, self.dense.ring_len);
                self.dense.ring_start = 0;
                self.dense.ring_len = 0;
                let all_k = prev_k.concatenate_2(k_tok, 1);
                let all_v = prev_v.concatenate_2(v_tok, 1);
                self.cold.compress_append(
                    &self.config,
                    self.state.keys(),
                    self.state.values(),
                    kv_rows,
                    &all_k,
                    &all_v,
                )?;
            }
        } else {
            self.cold.compress_append(
                &self.config,
                self.state.keys(),
                self.state.values(),
                kv_rows,
                k_tok,
                v_tok,
            )?;
        }
        self.offset += 1;
        Ok(())
    }

    fn dequantize(&self, is_keys: bool) -> Option<Array> {
        if self.offset == 0 {
            return None;
        }
        let width = if is_keys { self.dim } else { self.value_dim };
        let (sink, ring) = self.dense.ordered_parts(is_keys);
        let cold = (self.cold.len > 0)
            .then(|| {
                let (ck, cv) = self
                    .cold
                    .dequantize(self.state.keys(), self.state.values(), self.kv_rows())
                    .ok()?;
                Some(if is_keys { ck } else { cv }.as_dtype(self.dtype_raw))
            })
            .flatten();
        let mut parts = Vec::with_capacity(3);
        if let Some(s) = sink {
            parts.push(s);
        }
        if let Some(c) = cold {
            parts.push(c);
        }
        if let Some(r) = ring {
            parts.push(r);
        }
        let mut iter = parts.into_iter();
        let mut out = iter.next()?;
        for p in iter {
            out = out.concatenate_2(&p, 1);
        }
        Some(out.reshape(&[
            self.batch as i32,
            self.heads as i32,
            self.offset as i32,
            width as i32,
        ]))
    }

    fn compute_attention(
        &self,
        queries: &Array,
        scale: f32,
        first_token: usize,
        sink_logits: Option<&Array>,
    ) -> Result<Array, Exception> {
        if self.batch != 1 {
            return Err(Exception::custom(
                "RestoredUniformTurbo packed attention requires batch size 1",
            ));
        }
        let (cold_first, dense_first) = first_visible(
            first_token,
            self.dense.sink_len,
            self.cold.len,
            self.dense.sink_len + self.dense.ring_len,
        );
        let row = TurboQuantBatchRow {
            n_cold: self.cold.len as i32,
            n_sink: self.dense.sink_len as i32,
            ring_start: self.dense.ring_start as i32,
            ring_len: self.dense.ring_len as i32,
            cold_first: cold_first as i32,
            dense_first: dense_first as i32,
        };
        let q_heads = queries.dim(1) as usize;
        batched_decode_attention_with_key_scale(
            &BatchedDecodeArgs {
                queries,
                scale,
                k_packed: &self.cold.k_packed,
                k_scale: &self.cold.k_scale,
                v_packed: &self.cold.v_packed,
                v_scale: &self.cold.v_scale,
                dense_k: &self.dense.keys,
                dense_v: &self.dense.values,
                keys: self.state.keys(),
                values: self.state.values(),
                cold_capacity: self.cold.capacity,
                dense_capacity: self.dense.dense_capacity,
                ring_capacity: self.dense.ring_capacity,
                batch_rows: &[row],
                center: self
                    .config
                    .center_keys
                    .then_some(self.cold.frame_center.as_ref())
                    .flatten(),
                sink_logits,
                q_heads,
                kv_heads: self.heads,
                dim: self.dim,
                value_dim: self.value_dim,
            },
            self.config
                .scale_key_channels
                .then_some(self.cold.frame_scale.as_ref())
                .flatten(),
        )
        .map_err(failure)
    }

    fn export_snapshot(&self) -> Option<UniformTurboSnapshot> {
        Some(UniformTurboSnapshot {
            batch: self.batch,
            heads: self.heads,
            dim: self.dim,
            value_dim: self.value_dim,
            dtype: self.dtype_raw,
            offset: self.offset,
            state: Arc::clone(&self.state),
            k_packed: self.cold.k_packed.clone(),
            k_scale: self.cold.k_scale.clone(),
            v_packed: self.cold.v_packed.clone(),
            v_scale: self.cold.v_scale.clone(),
            cold_len: self.cold.len,
            cold_capacity: self.cold.capacity,
            frame_center: self.cold.frame_center.clone(),
            frame_scale: self.cold.frame_scale.clone(),
            dense_keys: self.dense.keys.clone(),
            dense_values: self.dense.values.clone(),
            dense_capacity: self.dense.dense_capacity,
            sink_capacity: self.dense.sink_capacity,
            sink_len: self.dense.sink_len,
            ring_capacity: self.dense.ring_capacity,
            ring_start: self.dense.ring_start,
            ring_len: self.dense.ring_len,
        })
    }
}

/// Mixed-precision (2.5/3.5-bit outlier-split) TurboQuant cache restored
/// directly from a `PMKV0001` snapshot.
#[derive(Debug, Clone)]
struct RestoredMixedTurbo {
    config: TurboQuantConfig,
    batch: usize,
    heads: usize,
    dim: usize,
    value_dim: usize,
    dtype_raw: i32,
    offset: usize,
    state: Arc<MixedTurboQuantState>,
    k_to_split: Array,
    k_to_original: Array,
    v_to_split: Array,
    v_to_original: Array,
    cold_out: RestoredColdGroup,
    cold_reg: RestoredColdGroup,
    dense: RestoredDenseStore,
}

impl RestoredMixedTurbo {
    fn kv_rows(&self) -> usize {
        self.batch * self.heads
    }

    fn len(&self) -> usize {
        self.offset
    }

    fn cold_len(&self) -> usize {
        self.cold_reg.len
    }

    fn nbytes(&self) -> usize {
        self.cold_out.nbytes()
            + self.cold_reg.nbytes()
            + self.dense.nbytes()
            + self.k_to_split.nbytes()
            + self.k_to_original.nbytes()
            + self.v_to_split.nbytes()
            + self.v_to_original.nbytes()
    }

    fn eval(&self) {
        self.cold_out.eval();
        self.cold_reg.eval();
        self.dense.eval();
        self.k_to_split.eval();
        self.k_to_original.eval();
        self.v_to_split.eval();
        self.v_to_original.eval();
    }

    fn reset(&mut self) {
        self.offset = 0;
        self.cold_out.len = 0;
        self.cold_out.frame_center = None;
        self.cold_out.frame_scale = None;
        self.cold_reg.len = 0;
        self.cold_reg.frame_center = None;
        self.cold_reg.frame_scale = None;
        self.dense.sink_len = 0;
        self.dense.ring_start = 0;
        self.dense.ring_len = 0;
    }

    fn truncate(&mut self, n: usize) -> usize {
        let drop = n.min(self.offset);
        if drop == 0 {
            return 0;
        }
        let mut rem = drop;
        let from_ring = rem.min(self.dense.ring_len);
        self.dense.ring_len -= from_ring;
        if self.dense.ring_len == 0 {
            self.dense.ring_start = 0;
        }
        rem -= from_ring;

        let from_cold = self.cold_out.drop_newest(rem);
        let _ = self.cold_reg.drop_newest(from_cold);
        rem -= from_cold;

        let from_sink = rem.min(self.dense.sink_len);
        self.dense.sink_len -= from_sink;

        self.offset -= drop;
        drop
    }

    fn compress_split(&mut self, keys: &Array, values: &Array) -> Result<(), Exception> {
        let kv_rows = self.kv_rows();
        let kv = kv_rows as i32;
        let tokens = keys.dim(1);
        let dim_out = self.state.key_outlier_count() as i32;
        let vdim_out = self.state.value_outlier_count() as i32;
        let k_out = keys.slice(&[0, 0, 0], &[kv, tokens, dim_out]);
        let k_reg = keys.slice(&[0, 0, dim_out], &[kv, tokens, self.dim as i32]);
        let v_out = values.slice(&[0, 0, 0], &[kv, tokens, vdim_out]);
        let v_reg = values.slice(&[0, 0, vdim_out], &[kv, tokens, self.value_dim as i32]);
        self.cold_out.compress_append(
            &self.config,
            self.state.outlier().keys(),
            self.state.outlier().values(),
            kv_rows,
            &k_out,
            &v_out,
        )?;
        self.cold_reg.compress_append(
            &self.config,
            self.state.regular().keys(),
            self.state.regular().values(),
            kv_rows,
            &k_reg,
            &v_reg,
        )?;
        Ok(())
    }

    fn append(&mut self, keys: &Array, values: &Array) -> Result<(), Exception> {
        let seq = keys.dim(2) as usize;
        if seq == 0 {
            return Ok(());
        }
        let k_split = keys.take_along_axis(&self.k_to_split, 3);
        let v_split = values.take_along_axis(&self.v_to_split, 3);
        let kv = self.kv_rows() as i32;
        let dk = self.dim as i32;
        let dv = self.value_dim as i32;
        let k_flat = k_split.reshape(&[kv, seq as i32, dk]);
        let v_flat = v_split.reshape(&[kv, seq as i32, dv]);
        for t in 0..seq {
            let ti = t as i32;
            let k_tok = k_flat.slice(&[0, ti, 0], &[kv, ti + 1, dk]);
            let v_tok = v_flat.slice(&[0, ti, 0], &[kv, ti + 1, dv]);
            self.append_one_split(&k_tok, &v_tok)?;
        }
        Ok(())
    }

    fn append_one_split(&mut self, k_tok: &Array, v_tok: &Array) -> Result<(), Exception> {
        if self.dense.sink_len < self.dense.sink_capacity {
            let phys = self.dense.sink_len;
            self.dense.write_slot(phys, k_tok, v_tok);
            self.dense.sink_len += 1;
        } else if let Some(window) = self.config.recent_window {
            if self.dense.ring_len + 1 > self.dense.ring_capacity {
                let evict_n = self.dense.ring_len + 1 - window;
                let (ev_k, ev_v) = self.dense.read_ring_range(self.dense.ring_start, evict_n);
                self.dense.ring_start =
                    (self.dense.ring_start + evict_n) % self.dense.ring_capacity;
                self.dense.ring_len -= evict_n;
                self.compress_split(&ev_k, &ev_v)?;
            }
            let at = (self.dense.ring_start + self.dense.ring_len) % self.dense.ring_capacity;
            self.dense
                .write_slot(self.dense.sink_capacity + at, k_tok, v_tok);
            self.dense.ring_len += 1;
        } else if conditions_keys(&self.config) && self.cold_reg.frame_center.is_none() {
            if self.dense.ring_len + 1 < FRAME_MIN_TOKENS {
                let at =
                    (self.dense.ring_start + self.dense.ring_len) % self.dense.ring_capacity.max(1);
                self.dense
                    .write_slot(self.dense.sink_capacity + at, k_tok, v_tok);
                self.dense.ring_len += 1;
            } else {
                let (prev_k, prev_v) = self
                    .dense
                    .read_ring_range(self.dense.ring_start, self.dense.ring_len);
                self.dense.ring_start = 0;
                self.dense.ring_len = 0;
                let all_k = prev_k.concatenate_2(k_tok, 1);
                let all_v = prev_v.concatenate_2(v_tok, 1);
                self.compress_split(&all_k, &all_v)?;
            }
        } else {
            self.compress_split(k_tok, v_tok)?;
        }
        self.offset += 1;
        Ok(())
    }

    fn dequantize(&self, is_keys: bool) -> Option<Array> {
        if self.offset == 0 {
            return None;
        }
        let width = if is_keys { self.dim } else { self.value_dim };
        let (sink, ring) = self.dense.ordered_parts(is_keys);
        let cold = (self.cold_out.len > 0 && self.cold_reg.len > 0)
            .then(|| {
                let (ko, vo) = self
                    .cold_out
                    .dequantize(
                        self.state.outlier().keys(),
                        self.state.outlier().values(),
                        self.kv_rows(),
                    )
                    .ok()?;
                let (kr, vr) = self
                    .cold_reg
                    .dequantize(
                        self.state.regular().keys(),
                        self.state.regular().values(),
                        self.kv_rows(),
                    )
                    .ok()?;
                let joined = if is_keys {
                    ko.concatenate_2(&kr, 2)
                } else {
                    vo.concatenate_2(&vr, 2)
                };
                Some(joined.as_dtype(self.dtype_raw))
            })
            .flatten();
        let mut parts = Vec::with_capacity(3);
        if let Some(s) = sink {
            parts.push(s);
        }
        if let Some(c) = cold {
            parts.push(c);
        }
        if let Some(r) = ring {
            parts.push(r);
        }
        let mut iter = parts.into_iter();
        let mut combined = iter.next()?;
        for p in iter {
            combined = combined.concatenate_2(&p, 1);
        }
        let shaped = combined.reshape(&[
            self.batch as i32,
            self.heads as i32,
            self.offset as i32,
            width as i32,
        ]);
        let to_orig = if is_keys {
            &self.k_to_original
        } else {
            &self.v_to_original
        };
        Some(shaped.take_along_axis(to_orig, 3))
    }

    fn compute_attention(
        &self,
        queries: &Array,
        scale: f32,
        first_token: usize,
        sink_logits: Option<&Array>,
    ) -> Result<Array, Exception> {
        if self.batch != 1 {
            return Err(Exception::custom(
                "RestoredMixedTurbo packed attention requires batch size 1",
            ));
        }
        let (cold_first, dense_first) = first_visible(
            first_token,
            self.dense.sink_len,
            self.cold_reg.len,
            self.dense.sink_len + self.dense.ring_len,
        );
        let row = TurboQuantBatchRow {
            n_cold: self.cold_reg.len as i32,
            n_sink: self.dense.sink_len as i32,
            ring_start: self.dense.ring_start as i32,
            ring_len: self.dense.ring_len as i32,
            cold_first: cold_first as i32,
            dense_first: dense_first as i32,
        };
        let q_heads = queries.dim(1) as usize;
        let q_split = gather_gqa(&self.k_to_split, queries, self.heads);
        let out_split = batched_decode_attention_mixed(&MixedBatchedDecodeArgs {
            queries_split: &q_split,
            scale,
            state: &self.state,
            k_packed_out: &self.cold_out.k_packed,
            k_scale_out: &self.cold_out.k_scale,
            v_packed_out: &self.cold_out.v_packed,
            v_scale_out: &self.cold_out.v_scale,
            k_packed_reg: &self.cold_reg.k_packed,
            k_scale_reg: &self.cold_reg.k_scale,
            v_packed_reg: &self.cold_reg.v_packed,
            v_scale_reg: &self.cold_reg.v_scale,
            dense_k: &self.dense.keys,
            dense_v: &self.dense.values,
            cold_capacity_out: self.cold_out.capacity,
            cold_capacity_reg: self.cold_reg.capacity,
            dense_capacity: self.dense.dense_capacity,
            ring_capacity: self.dense.ring_capacity,
            batch_rows: &[row],
            center_out: self
                .config
                .center_keys
                .then_some(self.cold_out.frame_center.as_ref())
                .flatten(),
            center_reg: self
                .config
                .center_keys
                .then_some(self.cold_reg.frame_center.as_ref())
                .flatten(),
            key_scale_out: self
                .config
                .scale_key_channels
                .then_some(self.cold_out.frame_scale.as_ref())
                .flatten(),
            key_scale_reg: self
                .config
                .scale_key_channels
                .then_some(self.cold_reg.frame_scale.as_ref())
                .flatten(),
            sink_logits,
            q_heads,
            kv_heads: self.heads,
            dim: self.dim,
            value_dim: self.value_dim,
        })
        .map_err(failure)?;
        Ok(gather_gqa(&self.v_to_original, &out_split, self.heads))
    }

    fn export_snapshot(&self) -> Option<MixedTurboSnapshot> {
        Some(MixedTurboSnapshot {
            batch: self.batch,
            heads: self.heads,
            dim: self.dim,
            value_dim: self.value_dim,
            dtype: self.dtype_raw,
            offset: self.offset,
            state: Arc::clone(&self.state),
            k_to_split: self.k_to_split.clone(),
            k_to_original: self.k_to_original.clone(),
            v_to_split: self.v_to_split.clone(),
            v_to_original: self.v_to_original.clone(),
            k_packed_out: self.cold_out.k_packed.clone(),
            k_scale_out: self.cold_out.k_scale.clone(),
            v_packed_out: self.cold_out.v_packed.clone(),
            v_scale_out: self.cold_out.v_scale.clone(),
            cold_len_out: self.cold_out.len,
            cold_capacity_out: self.cold_out.capacity,
            frame_center_out: self.cold_out.frame_center.clone(),
            frame_scale_out: self.cold_out.frame_scale.clone(),
            k_packed_reg: self.cold_reg.k_packed.clone(),
            k_scale_reg: self.cold_reg.k_scale.clone(),
            v_packed_reg: self.cold_reg.v_packed.clone(),
            v_scale_reg: self.cold_reg.v_scale.clone(),
            cold_len_reg: self.cold_reg.len,
            cold_capacity_reg: self.cold_reg.capacity,
            frame_center_reg: self.cold_reg.frame_center.clone(),
            frame_scale_reg: self.cold_reg.frame_scale.clone(),
            dense_keys: self.dense.keys.clone(),
            dense_values: self.dense.values.clone(),
            dense_capacity: self.dense.dense_capacity,
            sink_capacity: self.dense.sink_capacity,
            sink_len: self.dense.sink_len,
            ring_capacity: self.dense.ring_capacity,
            ring_start: self.dense.ring_start,
            ring_len: self.dense.ring_len,
        })
    }
}

/// The quantizers a model's layers share, built for one head geometry.
#[derive(Debug, Clone)]
pub(super) struct TurboShared {
    /// The key and value head dimensions the quantizers were built for.
    dims: (usize, usize),
    state: SharedState,
}

#[derive(Debug, Clone)]
enum SharedState {
    Uniform(Arc<TurboQuantState>),
    Mixed(Arc<MixedTurboQuantState>),
    /// The configuration cannot be built; every append says why.
    Refused,
}

impl TurboShared {
    pub(super) fn new(key_dim: usize, value_dim: usize, config: TurboQuantConfig) -> Self {
        let state = if config.is_mixed() {
            MixedTurboQuantState::new(key_dim, value_dim, config)
                .map_or(SharedState::Refused, |s| SharedState::Mixed(Arc::new(s)))
        } else {
            TurboQuantState::new(key_dim, value_dim, config)
                .map_or(SharedState::Refused, |s| SharedState::Uniform(Arc::new(s)))
        };
        Self {
            dims: (key_dim, value_dim),
            state,
        }
    }

    pub(super) fn uniform_state(&self) -> Option<Arc<TurboQuantState>> {
        match &self.state {
            SharedState::Uniform(s) => Some(Arc::clone(s)),
            _ => None,
        }
    }

    pub(super) fn mixed_state(&self) -> Option<Arc<MixedTurboQuantState>> {
        match &self.state {
            SharedState::Mixed(s) => Some(Arc::clone(s)),
            _ => None,
        }
    }
}

/// The cache behind a layer.
#[derive(Debug, Clone)]
enum Cache {
    Uniform(Box<QuantizedKvCache>),
    Mixed(Box<MixedQuantizedKvCache>),
    RestoredUniform(Box<RestoredUniformTurbo>),
    RestoredMixed(Box<RestoredMixedTurbo>),
}

impl Cache {
    /// A cache that builds its own quantizers on the first append.
    fn unshared(config: TurboQuantConfig) -> Self {
        if config.is_mixed() {
            Self::Mixed(Box::new(MixedQuantizedKvCache::new(config)))
        } else {
            Self::Uniform(Box::new(QuantizedKvCache::new(config)))
        }
    }
}

/// One layer's compressed keys and values.
#[derive(Debug, Clone)]
pub(super) struct TurboLayer {
    config: TurboQuantConfig,
    /// The head dimensions the shared quantizers fit, `None` once the layer
    /// has built its own.
    shared_dims: Option<(usize, usize)>,
    cache: Cache,
}

impl TurboLayer {
    pub(super) fn new(config: TurboQuantConfig, shared: &TurboShared) -> Self {
        let cache =
            match &shared.state {
                SharedState::Uniform(state) => Cache::Uniform(Box::new(
                    QuantizedKvCache::with_state(config, Arc::clone(state)),
                )),
                SharedState::Mixed(state) => Cache::Mixed(Box::new(
                    MixedQuantizedKvCache::with_state(config, Arc::clone(state)),
                )),
                // Built on the first append, which reports what is wrong.
                SharedState::Refused => Cache::unshared(config),
            };
        Self {
            config,
            shared_dims: Some(shared.dims),
            cache,
        }
    }

    pub(super) fn len(&self) -> usize {
        match &self.cache {
            Cache::Uniform(c) => c.len(),
            Cache::Mixed(c) => c.len(),
            Cache::RestoredUniform(c) => c.len(),
            Cache::RestoredMixed(c) => c.len(),
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Tokens held quantized.
    pub(super) fn cold_len(&self) -> usize {
        match &self.cache {
            Cache::Uniform(c) => c.cold_len(),
            Cache::Mixed(c) => c.cold_len(),
            Cache::RestoredUniform(c) => c.cold_len(),
            Cache::RestoredMixed(c) => c.cold_len(),
        }
    }

    pub(super) fn nbytes(&self) -> usize {
        match &self.cache {
            Cache::Uniform(c) => c.nbytes(),
            Cache::Mixed(c) => c.nbytes(),
            Cache::RestoredUniform(c) => c.nbytes(),
            Cache::RestoredMixed(c) => c.nbytes(),
        }
    }

    pub(super) fn reset(&mut self) {
        match &mut self.cache {
            Cache::Uniform(c) => c.reset(),
            Cache::Mixed(c) => c.reset(),
            Cache::RestoredUniform(c) => c.reset(),
            Cache::RestoredMixed(c) => c.reset(),
        }
    }

    pub(super) fn truncate(&mut self, n: usize) -> usize {
        match &mut self.cache {
            Cache::Uniform(c) => c.truncate(n),
            Cache::Mixed(c) => c.truncate(n),
            Cache::RestoredUniform(c) => c.truncate(n),
            Cache::RestoredMixed(c) => c.truncate(n),
        }
    }

    pub(super) fn eval_arrays(&self) {
        match &self.cache {
            Cache::Uniform(c) => {
                if let Some(s) = c.export_snapshot() {
                    s.k_packed.eval();
                    s.k_scale.eval();
                    s.v_packed.eval();
                    s.v_scale.eval();
                    s.dense_keys.eval();
                    s.dense_values.eval();
                    if let Some(ref fc) = s.frame_center {
                        fc.eval();
                    }
                    if let Some(ref fs) = s.frame_scale {
                        fs.eval();
                    }
                }
            }
            Cache::Mixed(c) => {
                if let Some(s) = c.export_snapshot() {
                    s.k_to_split.eval();
                    s.k_to_original.eval();
                    s.v_to_split.eval();
                    s.v_to_original.eval();
                    s.k_packed_out.eval();
                    s.k_scale_out.eval();
                    s.v_packed_out.eval();
                    s.v_scale_out.eval();
                    s.k_packed_reg.eval();
                    s.k_scale_reg.eval();
                    s.v_packed_reg.eval();
                    s.v_scale_reg.eval();
                    s.dense_keys.eval();
                    s.dense_values.eval();
                    for arr in [
                        &s.frame_center_out,
                        &s.frame_scale_out,
                        &s.frame_center_reg,
                        &s.frame_scale_reg,
                    ]
                    .into_iter()
                    .flatten()
                    {
                        arr.eval();
                    }
                }
            }
            Cache::RestoredUniform(c) => c.eval(),
            Cache::RestoredMixed(c) => c.eval(),
        }
    }

    /// A layer whose head geometry differs from the one the model's shared
    /// quantizers were built for (a model with global and local attention
    /// layers of different head dimensions) builds quantizers of its own.
    fn fit_geometry(&mut self, keys: &Array, values: &Array) {
        let Some(dims) = self.shared_dims else {
            return;
        };
        if keys.ndim() != 4 || values.ndim() != 4 {
            return;
        }
        let given = (keys.dim(3) as usize, values.dim(3) as usize);
        if self.is_empty() && given != dims {
            self.cache = Cache::unshared(self.config);
            self.shared_dims = None;
        }
    }

    fn append(&mut self, keys: &Array, values: &Array) -> Result<(), Exception> {
        self.fit_geometry(keys, values);
        match &mut self.cache {
            Cache::Uniform(c) => c.append(keys, values).map_err(failure),
            Cache::Mixed(c) => c.append(keys, values).map_err(failure),
            Cache::RestoredUniform(c) => c.append(keys, values),
            Cache::RestoredMixed(c) => c.append(keys, values),
        }
    }

    /// Store the new tokens and return every key and value dequantized: the
    /// sinks and the recent tokens exact, the history within the code's error.
    pub(super) fn update(
        &mut self,
        keys: &Array,
        values: &Array,
    ) -> Result<(Array, Array), Exception> {
        self.append(keys, values)?;
        self.current()
            .ok_or_else(|| Exception::custom("TurboQuant: nothing cached after an append"))
    }

    /// Every key and value now cached, dequantized; `None` while empty.
    pub(super) fn current(&self) -> Option<(Array, Array)> {
        match &self.cache {
            Cache::Uniform(c) => c.dequantize_keys().zip(c.dequantize_values()),
            Cache::Mixed(c) => c.dequantize_keys().zip(c.dequantize_values()),
            Cache::RestoredUniform(c) => c.dequantize(true).zip(c.dequantize(false)),
            Cache::RestoredMixed(c) => c.dequantize(true).zip(c.dequantize(false)),
        }
    }

    /// Whether [`Self::attend`] serves this layer: both uniform and
    /// mixed-precision (live or restored) TurboQuant layers execute packed
    /// decode attention without full KV dequantization.
    pub(super) fn attends_packed(&self) -> bool {
        true
    }

    pub(super) fn export_uniform_snapshot(&self) -> Option<UniformTurboSnapshot> {
        match &self.cache {
            Cache::Uniform(c) => c.export_snapshot(),
            Cache::RestoredUniform(c) => c.export_snapshot(),
            Cache::Mixed(_) | Cache::RestoredMixed(_) => None,
        }
    }

    pub(super) fn export_mixed_snapshot(&self) -> Option<MixedTurboSnapshot> {
        match &self.cache {
            Cache::Mixed(c) => c.export_snapshot(),
            Cache::RestoredMixed(c) => c.export_snapshot(),
            Cache::Uniform(_) | Cache::RestoredUniform(_) => None,
        }
    }

    /// Export active TurboQuant packed codes, scales, key frames, outlier
    /// channel tables, and exact sink+ring tokens for `PMKV0001` persistence
    /// (trimmed strictly to active token counts with zero capacity padding).
    pub(super) fn export_active(
        &self,
        layer_idx: usize,
    ) -> Option<(Vec<(String, Array)>, ExportedLayerMeta)> {
        if self.is_empty() {
            return None;
        }
        if let Some(snap) = self.export_uniform_snapshot() {
            let (
                TurboQuantTensorConfig::Uniform { bits: key_bits },
                TurboQuantTensorConfig::Uniform { bits: value_bits },
            ) = (self.config.keys, self.config.values)
            else {
                return None;
            };
            let kv_rows = snap.batch * snap.heads;
            let kv = kv_rows as i32;
            let k_words = snap.state.keys().words() as i32;
            let v_words = snap.state.values().words() as i32;
            let mut tensors = Vec::new();
            let push = |tensors: &mut Vec<(String, Array)>, suffix: &str, arr: Array| {
                arr.eval();
                tensors.push((format!("kv.l{layer_idx}.tq.{suffix}"), arr));
            };
            if snap.cold_len > 0 {
                let cl = snap.cold_len as i32;
                push(
                    &mut tensors,
                    "k_packed",
                    snap.k_packed.slice(&[0, 0, 0], &[kv, cl, k_words]),
                );
                push(
                    &mut tensors,
                    "k_scale",
                    snap.k_scale.slice(&[0, 0], &[kv, cl]),
                );
                push(
                    &mut tensors,
                    "v_packed",
                    snap.v_packed.slice(&[0, 0, 0], &[kv, cl, v_words]),
                );
                push(
                    &mut tensors,
                    "v_scale",
                    snap.v_scale.slice(&[0, 0], &[kv, cl]),
                );
            }
            let has_frame_center = snap.frame_center.is_some();
            let has_frame_scale = snap.frame_scale.is_some();
            if let Some(fc) = snap.frame_center {
                push(&mut tensors, "frame_center", fc);
            }
            if let Some(fs) = snap.frame_scale {
                push(&mut tensors, "frame_scale", fs);
            }
            if snap.sink_len > 0 {
                let sl = snap.sink_len as i32;
                push(
                    &mut tensors,
                    "sink_k",
                    snap.dense_keys
                        .slice(&[0, 0, 0], &[kv, sl, snap.dim as i32]),
                );
                push(
                    &mut tensors,
                    "sink_v",
                    snap.dense_values
                        .slice(&[0, 0, 0], &[kv, sl, snap.value_dim as i32]),
                );
            }
            if snap.ring_len > 0 {
                let rk = unwrap_ring_slice(
                    &snap.dense_keys,
                    kv_rows,
                    snap.sink_capacity,
                    snap.ring_capacity,
                    snap.ring_start,
                    snap.ring_len,
                    snap.dim,
                );
                let rv = unwrap_ring_slice(
                    &snap.dense_values,
                    kv_rows,
                    snap.sink_capacity,
                    snap.ring_capacity,
                    snap.ring_start,
                    snap.ring_len,
                    snap.value_dim,
                );
                push(&mut tensors, "ring_k", rk);
                push(&mut tensors, "ring_v", rv);
            }
            let meta = ExportedLayerMeta::TurboUniform {
                batch: snap.batch,
                heads: snap.heads,
                dim: snap.dim,
                value_dim: snap.value_dim,
                dtype_raw: snap.dtype,
                offset: snap.offset,
                cold_len: snap.cold_len,
                sink_capacity: snap.sink_capacity,
                sink_len: snap.sink_len,
                ring_capacity: snap.ring_capacity,
                ring_len: snap.ring_len,
                has_frame_center,
                has_frame_scale,
                rotation_seed: TURBOQUANT_ROTATION_SEED,
                key_bits,
                value_bits,
            };
            return Some((tensors, meta));
        }

        if let Some(snap) = self.export_mixed_snapshot() {
            let (key_regular_bits, key_outlier_bits, key_outlier_count) = match self.config.keys {
                TurboQuantTensorConfig::Mixed {
                    regular_bits,
                    outlier_bits,
                    outlier_count,
                } => (regular_bits, outlier_bits, outlier_count),
                TurboQuantTensorConfig::Uniform { bits } => (bits, bits, 0),
            };
            let (value_regular_bits, value_outlier_bits, value_outlier_count) =
                match self.config.values {
                    TurboQuantTensorConfig::Mixed {
                        regular_bits,
                        outlier_bits,
                        outlier_count,
                    } => (regular_bits, outlier_bits, outlier_count),
                    TurboQuantTensorConfig::Uniform { bits } => (bits, bits, 0),
                };
            let kv_rows = snap.batch * snap.heads;
            let kv = kv_rows as i32;
            let k_words_out = snap.state.outlier().keys().words() as i32;
            let v_words_out = snap.state.outlier().values().words() as i32;
            let k_words_reg = snap.state.regular().keys().words() as i32;
            let v_words_reg = snap.state.regular().values().words() as i32;
            let mut tensors = Vec::new();
            let push = |tensors: &mut Vec<(String, Array)>, suffix: &str, arr: Array| {
                arr.eval();
                tensors.push((format!("kv.l{layer_idx}.tq.{suffix}"), arr));
            };
            push(&mut tensors, "k_to_split", snap.k_to_split);
            push(&mut tensors, "k_to_original", snap.k_to_original);
            push(&mut tensors, "v_to_split", snap.v_to_split);
            push(&mut tensors, "v_to_original", snap.v_to_original);
            if snap.cold_len_out > 0 {
                let cl = snap.cold_len_out as i32;
                push(
                    &mut tensors,
                    "k_packed_out",
                    snap.k_packed_out.slice(&[0, 0, 0], &[kv, cl, k_words_out]),
                );
                push(
                    &mut tensors,
                    "k_scale_out",
                    snap.k_scale_out.slice(&[0, 0], &[kv, cl]),
                );
                push(
                    &mut tensors,
                    "v_packed_out",
                    snap.v_packed_out.slice(&[0, 0, 0], &[kv, cl, v_words_out]),
                );
                push(
                    &mut tensors,
                    "v_scale_out",
                    snap.v_scale_out.slice(&[0, 0], &[kv, cl]),
                );
            }
            if snap.cold_len_reg > 0 {
                let cl = snap.cold_len_reg as i32;
                push(
                    &mut tensors,
                    "k_packed_reg",
                    snap.k_packed_reg.slice(&[0, 0, 0], &[kv, cl, k_words_reg]),
                );
                push(
                    &mut tensors,
                    "k_scale_reg",
                    snap.k_scale_reg.slice(&[0, 0], &[kv, cl]),
                );
                push(
                    &mut tensors,
                    "v_packed_reg",
                    snap.v_packed_reg.slice(&[0, 0, 0], &[kv, cl, v_words_reg]),
                );
                push(
                    &mut tensors,
                    "v_scale_reg",
                    snap.v_scale_reg.slice(&[0, 0], &[kv, cl]),
                );
            }
            let has_frame_center_out = snap.frame_center_out.is_some();
            let has_frame_scale_out = snap.frame_scale_out.is_some();
            let has_frame_center_reg = snap.frame_center_reg.is_some();
            let has_frame_scale_reg = snap.frame_scale_reg.is_some();
            if let Some(fc) = snap.frame_center_out {
                push(&mut tensors, "frame_center_out", fc);
            }
            if let Some(fs) = snap.frame_scale_out {
                push(&mut tensors, "frame_scale_out", fs);
            }
            if let Some(fc) = snap.frame_center_reg {
                push(&mut tensors, "frame_center_reg", fc);
            }
            if let Some(fs) = snap.frame_scale_reg {
                push(&mut tensors, "frame_scale_reg", fs);
            }
            if snap.sink_len > 0 {
                let sl = snap.sink_len as i32;
                push(
                    &mut tensors,
                    "sink_k",
                    snap.dense_keys
                        .slice(&[0, 0, 0], &[kv, sl, snap.dim as i32]),
                );
                push(
                    &mut tensors,
                    "sink_v",
                    snap.dense_values
                        .slice(&[0, 0, 0], &[kv, sl, snap.value_dim as i32]),
                );
            }
            if snap.ring_len > 0 {
                let rk = unwrap_ring_slice(
                    &snap.dense_keys,
                    kv_rows,
                    snap.sink_capacity,
                    snap.ring_capacity,
                    snap.ring_start,
                    snap.ring_len,
                    snap.dim,
                );
                let rv = unwrap_ring_slice(
                    &snap.dense_values,
                    kv_rows,
                    snap.sink_capacity,
                    snap.ring_capacity,
                    snap.ring_start,
                    snap.ring_len,
                    snap.value_dim,
                );
                push(&mut tensors, "ring_k", rk);
                push(&mut tensors, "ring_v", rv);
            }
            let meta = ExportedLayerMeta::TurboMixed {
                batch: snap.batch,
                heads: snap.heads,
                dim: snap.dim,
                value_dim: snap.value_dim,
                dtype_raw: snap.dtype,
                offset: snap.offset,
                cold_len_out: snap.cold_len_out,
                cold_len_reg: snap.cold_len_reg,
                sink_capacity: snap.sink_capacity,
                sink_len: snap.sink_len,
                ring_capacity: snap.ring_capacity,
                ring_len: snap.ring_len,
                has_frame_center_out,
                has_frame_scale_out,
                has_frame_center_reg,
                has_frame_scale_reg,
                rotation_seed: TURBOQUANT_ROTATION_SEED,
                key_regular_bits,
                key_outlier_bits,
                key_outlier_count,
                value_regular_bits,
                value_outlier_bits,
                value_outlier_count,
            };
            return Some((tensors, meta));
        }
        None
    }

    /// Reconstruct a uniform TurboQuant layer from exported `PMKV0001` tensors
    /// with strict bounds, dtype, rotation-seed, and bit-width validation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_exported_uniform(
        layer_idx: usize,
        config: TurboQuantConfig,
        expected_heads: usize,
        expected_dim: usize,
        expected_value_dim: usize,
        max_seq_len: usize,
        meta: &ExportedLayerMeta,
        tensors: &HashMap<String, Array>,
        shared_state: Option<Arc<TurboQuantState>>,
    ) -> Result<Self, Exception> {
        let ExportedLayerMeta::TurboUniform {
            batch,
            heads,
            dim,
            value_dim,
            dtype_raw,
            offset,
            cold_len,
            sink_capacity,
            sink_len,
            ring_capacity,
            ring_len,
            has_frame_center,
            has_frame_scale,
            rotation_seed,
            key_bits,
            value_bits,
        } = *meta
        else {
            return Err(Exception::custom(
                "TurboQuant import: expected TurboUniform layer metadata",
            ));
        };
        if rotation_seed != TURBOQUANT_ROTATION_SEED {
            return Err(Exception::custom(format!(
                "TurboQuant import: rotation seed mismatch ({rotation_seed:#x} != {TURBOQUANT_ROTATION_SEED:#x})"
            )));
        }
        let expected_bits = match (config.keys, config.values) {
            (
                TurboQuantTensorConfig::Uniform { bits: kb },
                TurboQuantTensorConfig::Uniform { bits: vb },
            ) => (kb, vb),
            _ => {
                return Err(Exception::custom(
                    "TurboQuant import: uniform metadata for mixed TurboQuant config",
                ));
            }
        };
        if (key_bits, value_bits) != expected_bits {
            return Err(Exception::custom(format!(
                "TurboQuant import: bit width mismatch (got K@{key_bits},V@{value_bits}; expected K@{},V@{})",
                expected_bits.0, expected_bits.1
            )));
        }
        if batch != 1
            || heads != expected_heads
            || dim != expected_dim
            || value_dim != expected_value_dim
            || offset > max_seq_len
            || sink_len > sink_capacity
            || ring_len > ring_capacity
            || sink_len.saturating_add(cold_len).saturating_add(ring_len) != offset
        {
            return Err(Exception::custom(format!(
                "TurboQuant import: invalid uniform geometry/bounds at layer {layer_idx}"
            )));
        }
        let dense_dtype = crate::pmkv::dtype_from_raw_strict(dtype_raw).ok_or_else(|| {
            Exception::custom(format!("TurboQuant import: invalid dtype_raw {dtype_raw}"))
        })?;
        let state = match shared_state {
            Some(s) if s.keys().dim() == dim && s.values().dim() == value_dim => s,
            _ => Arc::new(TurboQuantState::new(dim, value_dim, config).map_err(failure)?),
        };
        let kv_rows = batch * heads;
        let k_words = words_per_row(dim, key_bits);
        let v_words = words_per_row(value_dim, value_bits);
        let req = |suffix: &str, shape: &[i32], dt: Dtype| -> Result<Array, Exception> {
            let name = format!("kv.l{layer_idx}.tq.{suffix}");
            let arr = tensors
                .get(&name)
                .cloned()
                .ok_or_else(|| Exception::custom(format!("TurboQuant import: missing {name}")))?;
            if arr.shape() != shape || arr.dtype() != dt {
                return Err(Exception::custom(format!(
                    "TurboQuant import: invalid {name} shape={:?} dtype={:?} (expected {shape:?} {dt:?})",
                    arr.shape(),
                    arr.dtype()
                )));
            }
            Ok(arr)
        };
        let kv = kv_rows as i32;
        let (k_packed, k_scale, v_packed, v_scale) = if cold_len > 0 {
            let cl = cold_len as i32;
            (
                Some(req("k_packed", &[kv, cl, k_words as i32], Dtype::Uint32)?),
                Some(req("k_scale", &[kv, cl], Dtype::Float32)?),
                Some(req("v_packed", &[kv, cl, v_words as i32], Dtype::Uint32)?),
                Some(req("v_scale", &[kv, cl], Dtype::Float32)?),
            )
        } else {
            (None, None, None, None)
        };
        let frame_center = has_frame_center
            .then(|| req("frame_center", &[kv, dim as i32], Dtype::Float32))
            .transpose()?;
        let frame_scale = has_frame_scale
            .then(|| req("frame_scale", &[kv, dim as i32], Dtype::Float32))
            .transpose()?;
        let (sink_k, sink_v) = if sink_len > 0 {
            let sl = sink_len as i32;
            (
                Some(req("sink_k", &[kv, sl, dim as i32], dense_dtype)?),
                Some(req("sink_v", &[kv, sl, value_dim as i32], dense_dtype)?),
            )
        } else {
            (None, None)
        };
        let (ring_k, ring_v) = if ring_len > 0 {
            let rl = ring_len as i32;
            (
                Some(req("ring_k", &[kv, rl, dim as i32], dense_dtype)?),
                Some(req("ring_v", &[kv, rl, value_dim as i32], dense_dtype)?),
            )
        } else {
            (None, None)
        };

        let cold = RestoredColdGroup::from_active(
            kv_rows,
            dim,
            value_dim,
            k_words,
            v_words,
            cold_len,
            k_packed,
            k_scale,
            v_packed,
            v_scale,
            frame_center,
            frame_scale,
        );
        let dense = RestoredDenseStore::from_active(
            kv_rows,
            dim,
            value_dim,
            dtype_raw,
            sink_capacity,
            sink_len,
            ring_capacity,
            ring_len,
            sink_k,
            sink_v,
            ring_k,
            ring_v,
        );
        Ok(Self {
            config,
            shared_dims: None,
            cache: Cache::RestoredUniform(Box::new(RestoredUniformTurbo {
                config,
                batch,
                heads,
                dim,
                value_dim,
                dtype_raw,
                offset,
                state,
                cold,
                dense,
            })),
        })
    }

    /// Reconstruct a mixed-precision TurboQuant layer from exported `PMKV0001`
    /// tensors, restoring outlier channel permutation indices, packed regular
    /// & outlier codes/scales, key frames, and exact dense sink+ring tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_exported_mixed(
        layer_idx: usize,
        config: TurboQuantConfig,
        expected_heads: usize,
        expected_dim: usize,
        expected_value_dim: usize,
        max_seq_len: usize,
        meta: &ExportedLayerMeta,
        tensors: &HashMap<String, Array>,
        shared_state: Option<Arc<MixedTurboQuantState>>,
    ) -> Result<Self, Exception> {
        let ExportedLayerMeta::TurboMixed {
            batch,
            heads,
            dim,
            value_dim,
            dtype_raw,
            offset,
            cold_len_out,
            cold_len_reg,
            sink_capacity,
            sink_len,
            ring_capacity,
            ring_len,
            has_frame_center_out,
            has_frame_scale_out,
            has_frame_center_reg,
            has_frame_scale_reg,
            rotation_seed,
            key_regular_bits,
            key_outlier_bits,
            key_outlier_count,
            value_regular_bits,
            value_outlier_bits,
            value_outlier_count,
        } = *meta
        else {
            return Err(Exception::custom(
                "TurboQuant import: expected TurboMixed layer metadata",
            ));
        };
        if rotation_seed != TURBOQUANT_ROTATION_SEED {
            return Err(Exception::custom(format!(
                "TurboQuant import: rotation seed mismatch ({rotation_seed:#x} != {TURBOQUANT_ROTATION_SEED:#x})"
            )));
        }
        if !config.is_mixed() {
            return Err(Exception::custom(
                "TurboQuant import: mixed metadata for uniform TurboQuant config",
            ));
        }
        let expected_k = match config.keys {
            TurboQuantTensorConfig::Mixed {
                regular_bits,
                outlier_bits,
                outlier_count,
            } => (regular_bits, outlier_bits, outlier_count),
            TurboQuantTensorConfig::Uniform { bits } => (bits, bits, 0),
        };
        let expected_v = match config.values {
            TurboQuantTensorConfig::Mixed {
                regular_bits,
                outlier_bits,
                outlier_count,
            } => (regular_bits, outlier_bits, outlier_count),
            TurboQuantTensorConfig::Uniform { bits } => (bits, bits, 0),
        };
        if (key_regular_bits, key_outlier_bits, key_outlier_count) != expected_k
            || (value_regular_bits, value_outlier_bits, value_outlier_count) != expected_v
        {
            return Err(Exception::custom(
                "TurboQuant import: mixed bit-width/outlier-count mismatch",
            ));
        }
        if batch != 1
            || heads != expected_heads
            || dim != expected_dim
            || value_dim != expected_value_dim
            || cold_len_out != cold_len_reg
            || offset > max_seq_len
            || sink_len > sink_capacity
            || ring_len > ring_capacity
            || sink_len
                .saturating_add(cold_len_reg)
                .saturating_add(ring_len)
                != offset
        {
            return Err(Exception::custom(format!(
                "TurboQuant import: invalid mixed geometry/bounds at layer {layer_idx}"
            )));
        }
        let dense_dtype = crate::pmkv::dtype_from_raw_strict(dtype_raw).ok_or_else(|| {
            Exception::custom(format!("TurboQuant import: invalid dtype_raw {dtype_raw}"))
        })?;
        let state = match shared_state {
            Some(s)
                if s.outlier().keys().dim() + s.regular().keys().dim() == dim
                    && s.outlier().values().dim() + s.regular().values().dim() == value_dim =>
            {
                s
            }
            _ => Arc::new(MixedTurboQuantState::new(dim, value_dim, config).map_err(failure)?),
        };
        let kv_rows = batch * heads;
        let kv = kv_rows as i32;
        let out_k_dim = state.outlier().keys().dim();
        let out_v_dim = state.outlier().values().dim();
        let reg_k_dim = state.regular().keys().dim();
        let reg_v_dim = state.regular().values().dim();
        let k_words_out = state.outlier().keys().words();
        let v_words_out = state.outlier().values().words();
        let k_words_reg = state.regular().keys().words();
        let v_words_reg = state.regular().values().words();

        let req = |suffix: &str, shape: &[i32], dt: Dtype| -> Result<Array, Exception> {
            let name = format!("kv.l{layer_idx}.tq.{suffix}");
            let arr = tensors
                .get(&name)
                .cloned()
                .ok_or_else(|| Exception::custom(format!("TurboQuant import: missing {name}")))?;
            if arr.shape() != shape || arr.dtype() != dt {
                return Err(Exception::custom(format!(
                    "TurboQuant import: invalid {name} shape={:?} dtype={:?} (expected {shape:?} {dt:?})",
                    arr.shape(),
                    arr.dtype()
                )));
            }
            Ok(arr)
        };
        let k_to_split = req(
            "k_to_split",
            &[batch as i32, heads as i32, 1, dim as i32],
            Dtype::Int32,
        )?;
        let k_to_original = req(
            "k_to_original",
            &[batch as i32, heads as i32, 1, dim as i32],
            Dtype::Int32,
        )?;
        let v_to_split = req(
            "v_to_split",
            &[batch as i32, heads as i32, 1, value_dim as i32],
            Dtype::Int32,
        )?;
        let v_to_original = req(
            "v_to_original",
            &[batch as i32, heads as i32, 1, value_dim as i32],
            Dtype::Int32,
        )?;

        let (kpo, kso, vpo, vso) = if cold_len_out > 0 {
            let cl = cold_len_out as i32;
            (
                Some(req(
                    "k_packed_out",
                    &[kv, cl, k_words_out as i32],
                    Dtype::Uint32,
                )?),
                Some(req("k_scale_out", &[kv, cl], Dtype::Float32)?),
                Some(req(
                    "v_packed_out",
                    &[kv, cl, v_words_out as i32],
                    Dtype::Uint32,
                )?),
                Some(req("v_scale_out", &[kv, cl], Dtype::Float32)?),
            )
        } else {
            (None, None, None, None)
        };
        let (kpr, ksr, vpr, vsr) = if cold_len_reg > 0 {
            let cl = cold_len_reg as i32;
            (
                Some(req(
                    "k_packed_reg",
                    &[kv, cl, k_words_reg as i32],
                    Dtype::Uint32,
                )?),
                Some(req("k_scale_reg", &[kv, cl], Dtype::Float32)?),
                Some(req(
                    "v_packed_reg",
                    &[kv, cl, v_words_reg as i32],
                    Dtype::Uint32,
                )?),
                Some(req("v_scale_reg", &[kv, cl], Dtype::Float32)?),
            )
        } else {
            (None, None, None, None)
        };

        let frame_center_out = has_frame_center_out
            .then(|| req("frame_center_out", &[kv, out_k_dim as i32], Dtype::Float32))
            .transpose()?;
        let frame_scale_out = has_frame_scale_out
            .then(|| req("frame_scale_out", &[kv, out_k_dim as i32], Dtype::Float32))
            .transpose()?;
        let frame_center_reg = has_frame_center_reg
            .then(|| req("frame_center_reg", &[kv, reg_k_dim as i32], Dtype::Float32))
            .transpose()?;
        let frame_scale_reg = has_frame_scale_reg
            .then(|| req("frame_scale_reg", &[kv, reg_k_dim as i32], Dtype::Float32))
            .transpose()?;

        let (sink_k, sink_v) = if sink_len > 0 {
            let sl = sink_len as i32;
            (
                Some(req("sink_k", &[kv, sl, dim as i32], dense_dtype)?),
                Some(req("sink_v", &[kv, sl, value_dim as i32], dense_dtype)?),
            )
        } else {
            (None, None)
        };
        let (ring_k, ring_v) = if ring_len > 0 {
            let rl = ring_len as i32;
            (
                Some(req("ring_k", &[kv, rl, dim as i32], dense_dtype)?),
                Some(req("ring_v", &[kv, rl, value_dim as i32], dense_dtype)?),
            )
        } else {
            (None, None)
        };

        let cold_out = RestoredColdGroup::from_active(
            kv_rows,
            out_k_dim,
            out_v_dim,
            k_words_out,
            v_words_out,
            cold_len_out,
            kpo,
            kso,
            vpo,
            vso,
            frame_center_out,
            frame_scale_out,
        );
        let cold_reg = RestoredColdGroup::from_active(
            kv_rows,
            reg_k_dim,
            reg_v_dim,
            k_words_reg,
            v_words_reg,
            cold_len_reg,
            kpr,
            ksr,
            vpr,
            vsr,
            frame_center_reg,
            frame_scale_reg,
        );
        let dense = RestoredDenseStore::from_active(
            kv_rows,
            dim,
            value_dim,
            dtype_raw,
            sink_capacity,
            sink_len,
            ring_capacity,
            ring_len,
            sink_k,
            sink_v,
            ring_k,
            ring_v,
        );

        Ok(Self {
            config,
            shared_dims: None,
            cache: Cache::RestoredMixed(Box::new(RestoredMixedTurbo {
                config,
                batch,
                heads,
                dim,
                value_dim,
                dtype_raw,
                offset,
                state,
                k_to_split,
                k_to_original,
                v_to_split,
                v_to_original,
                cold_out,
                cold_reg,
                dense,
            })),
        })
    }

    /// Store one new token and attend `queries` `[B, Hq, 1, D]` to the whole
    /// cache without dequantizing it. `window` limits the keys to the newest
    /// ones.
    pub(super) fn attend(
        &mut self,
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        window: Option<usize>,
    ) -> Result<Array, Exception> {
        self.fit_geometry(keys, values);
        match &mut self.cache {
            Cache::Uniform(cache) => {
                let prev_len = cache.len();
                cache.append(keys, values).map_err(failure)?;
                let first_token = window.map_or(0, |w| cache.len().saturating_sub(w));
                match cache.compute_attention(queries, scale, first_token, None) {
                    Ok(out) => Ok(out),
                    Err(e) => {
                        let added = cache.len().saturating_sub(prev_len);
                        if added > 0 {
                            cache.truncate(added);
                        }
                        Err(failure(e))
                    }
                }
            }
            Cache::Mixed(cache) => {
                let prev_len = cache.len();
                cache.append(keys, values).map_err(failure)?;
                let first_token = window.map_or(0, |w| cache.len().saturating_sub(w));
                match cache.compute_attention(queries, scale, first_token, None) {
                    Ok(out) => Ok(out),
                    Err(e) => {
                        let added = cache.len().saturating_sub(prev_len);
                        if added > 0 {
                            cache.truncate(added);
                        }
                        Err(failure(e))
                    }
                }
            }
            Cache::RestoredUniform(cache) => {
                let prev_len = cache.len();
                cache.append(keys, values)?;
                let first_token = window.map_or(0, |w| cache.len().saturating_sub(w));
                match cache.compute_attention(queries, scale, first_token, None) {
                    Ok(out) => Ok(out),
                    Err(e) => {
                        let added = cache.len().saturating_sub(prev_len);
                        if added > 0 {
                            cache.truncate(added);
                        }
                        Err(e)
                    }
                }
            }
            Cache::RestoredMixed(cache) => {
                let prev_len = cache.len();
                cache.append(keys, values)?;
                let first_token = window.map_or(0, |w| cache.len().saturating_sub(w));
                match cache.compute_attention(queries, scale, first_token, None) {
                    Ok(out) => Ok(out),
                    Err(e) => {
                        let added = cache.len().saturating_sub(prev_len);
                        if added > 0 {
                            cache.truncate(added);
                        }
                        Err(e)
                    }
                }
            }
        }
    }
}
