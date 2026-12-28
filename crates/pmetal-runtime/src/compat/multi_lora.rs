//! Batched multi-LoRA serving data plane.
//!
//! Attaches multiple independent LoRA/rsLoRA/DoRA adapters to a single frozen
//! [`Linear`](super::Linear) without mutating the base weight:
//!
//! - [`LoraBatchKind::AllBase`]: zero-op skip (returns base product + bias).
//! - [`LoraBatchKind::Homogeneous`]: standard single-adapter matmul.
//! - [`LoraBatchKind::Heterogeneous`]:
//!   - **Tier 1 (`gather_mm`)**: MLX `gather_mm` with `[N, 1, S, in]` broadcast
//!     axis when all attached adapters share the same rank and every batch row
//!     uses an active adapter (or when running on CPU / under autograd).
//!   - **Tier 2 (Punica BGMV)**: `pmetal_bgmv_shrink` + `pmetal_bgmv_expand_add`
//!     over ragged weight slabs when heterogeneous ranks or base-slot mixes
//!     occur on Metal inference.

use std::cell::RefCell;
use std::collections::HashMap;

use super::lora::LoraAdapter;
use super::{Array, Dtype, Exception, ops};

/// Classification of the active multi-LoRA batch on the current thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraBatchKind {
    /// Every request in the batch uses the unmodified base model (`None`).
    AllBase,
    /// Every request in the batch shares the same adapter id.
    Homogeneous(u32),
    /// Requests use a mix of adapters and/or base model slots.
    Heterogeneous,
}

/// Thread-local active adapter assignment for the current forward pass.
#[derive(Debug, Clone)]
pub struct ActiveLoraBatch {
    /// Per-batch-row adapter id (`None` = base model).
    pub adapter_ids: Vec<Option<u32>>,
    /// Pre-classified dispatch mode.
    pub kind: LoraBatchKind,
    /// Optional prebuilt `[B]` `Int32` tensor (`None -> -1`).
    pub token_adapter_ids: Option<Array>,
}

impl ActiveLoraBatch {
    /// Construct an [`ActiveLoraBatch`] from per-request optional adapter ids.
    pub fn new(adapter_ids: Vec<Option<u32>>) -> Self {
        let kind = classify_adapter_ids(&adapter_ids);
        let token_adapter_ids = if matches!(kind, LoraBatchKind::Heterogeneous) {
            let raw: Vec<i32> = adapter_ids
                .iter()
                .map(|id| id.map_or(-1, |v| v as i32))
                .collect();
            Some(Array::from_i32_slice(&raw))
        } else {
            None
        };
        Self {
            adapter_ids,
            kind,
            token_adapter_ids,
        }
    }

    /// Construct an all-base batch of size `batch_size`.
    pub fn all_base(batch_size: usize) -> Self {
        Self {
            adapter_ids: vec![None; batch_size],
            kind: LoraBatchKind::AllBase,
            token_adapter_ids: None,
        }
    }

    /// Construct a homogeneous batch sharing `adapter_id`.
    pub fn homogeneous(batch_size: usize, adapter_id: u32) -> Self {
        Self {
            adapter_ids: vec![Some(adapter_id); batch_size],
            kind: LoraBatchKind::Homogeneous(adapter_id),
            token_adapter_ids: None,
        }
    }
}

fn classify_adapter_ids(ids: &[Option<u32>]) -> LoraBatchKind {
    let mut first: Option<Option<u32>> = None;
    for &id in ids {
        match first {
            None => first = Some(id),
            Some(prev) if prev == id => {}
            Some(_) => return LoraBatchKind::Heterogeneous,
        }
    }
    match first {
        None | Some(None) => LoraBatchKind::AllBase,
        Some(Some(id)) => LoraBatchKind::Homogeneous(id),
    }
}

thread_local! {
    static ACTIVE_LORA_BATCH: RefCell<Option<ActiveLoraBatch>> = const { RefCell::new(None) };
}

/// Run `f` with `batch` installed as the thread-local active multi-LoRA batch,
/// restoring the previous batch on exit (including errors and panics).
pub fn with_lora_batch<T>(
    batch: &ActiveLoraBatch,
    f: impl FnOnce() -> Result<T, Exception>,
) -> Result<T, Exception> {
    struct Restore(Option<ActiveLoraBatch>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_LORA_BATCH.with(|slot| {
                *slot.borrow_mut() = self.0.take();
            });
        }
    }
    let prev = ACTIVE_LORA_BATCH.with(|slot| slot.borrow_mut().replace(batch.clone()));
    let _restore = Restore(prev);
    f()
}

/// Inspect the current thread's active multi-LoRA batch without cloning it.
pub fn with_active_lora_batch<R>(f: impl FnOnce(Option<&ActiveLoraBatch>) -> R) -> R {
    ACTIVE_LORA_BATCH.with(|slot| {
        let guard = slot.borrow();
        f(guard.as_ref())
    })
}

/// Single adapter entry packed inside a [`MultiLoraProjection`].
#[derive(Debug, Clone)]
pub struct MultiLoraSlot {
    pub adapter_id: u32,
    /// Down-projection `[rank, in_features]`.
    pub a: Array,
    /// Up-projection `[out_features, rank]`.
    pub b: Array,
    /// Effective LoRA scaling (`alpha / rank` or `alpha / sqrt(rank)` for rsLoRA).
    pub scale: f32,
    pub rank: i32,
    /// Optional static precomputed DoRA row scale `m / (||W + s*B*A|| + eps)` `[out_features]`.
    pub dora_scales: Option<Array>,
}

impl MultiLoraSlot {
    /// Build a [`MultiLoraSlot`] from a [`LoraAdapter`] and the layer's base weight.
    ///
    /// For DoRA adapters, precomputes the static row scale vector `m / (||W + s*B*A|| + eps)`
    /// once so serving never materializes or re-norms the full weight matrix.
    pub fn from_adapter(adapter_id: u32, adapter: &LoraAdapter, base_weight: &Array) -> Self {
        let dora_scales = adapter.magnitude.as_ref().map(|mag| {
            let f32_ = Dtype::Float32.as_i32();
            let combined = base_weight.as_dtype(f32_).add(&adapter.delta().as_dtype(f32_));
            let norms = combined
                .square()
                .sum_axis(1, true)
                .sqrt()
                .add_scalar(1e-6);
            mag.as_dtype(f32_)
                .divide(&norms)
                .squeeze_axes(&[-1])
        });
        Self {
            adapter_id,
            a: adapter.a.clone(),
            b: adapter.b.clone(),
            scale: adapter.scale,
            rank: adapter.rank,
            dora_scales,
        }
    }
}

/// Pre-packed multi-adapter state attached to a frozen [`Linear`](super::Linear).
#[derive(Debug, Clone)]
pub struct MultiLoraProjection {
    pub in_features: i32,
    pub out_features: i32,
    /// Map from user `adapter_id` to dense slot index `0..num_slots`.
    slot_map: HashMap<u32, i32>,
    /// Per-slot raw data for homogeneous single-adapter fast path.
    slots: Vec<MultiLoraSlot>,
    /// Uniform-rank Tier 1 (`gather_mm`) buffers, present when all slots share a rank.
    uniform_a_t: Option<Array>,     // [S, in, r]
    uniform_b_t: Option<Array>,     // [S, r, out]
    uniform_scales: Option<Array>,  // [S] f32
    /// Tier 2 Punica BGMV ragged slabs (always populated for non-empty projections).
    a_slab: Array,                  // [sum(r_i * in)] f32
    b_t_slab: Array,                // [sum(r_i * out)] f32
    a_offsets: Array,               // [S] i32
    b_offsets: Array,               // [S] i32
    ranks: Array,                   // [S] i32
    scales: Array,                  // [S] f32
    dora_scales: Array,             // [S, out] f32
    has_dora: Array,                // [S] i32
    max_rank: i32,
    has_any_dora: bool,
    has_heterogeneous_ranks: bool,
}

impl MultiLoraProjection {
    /// Pack a set of adapters for a linear layer of shape `[out_features, in_features]`.
    pub fn new(
        in_features: i32,
        out_features: i32,
        slots: Vec<MultiLoraSlot>,
    ) -> Result<Self, Exception> {
        if in_features <= 0 || out_features <= 0 {
            return Err(Exception::custom(
                "MultiLoraProjection: in_features and out_features must be positive",
            ));
        }
        if slots.is_empty() {
            return Err(Exception::custom(
                "MultiLoraProjection: at least one adapter slot is required",
            ));
        }

        let mut slot_map = HashMap::with_capacity(slots.len());
        let first_rank = slots[0].rank;
        let mut max_rank = 0i32;
        let mut has_heterogeneous_ranks = false;
        let mut has_any_dora = false;

        let mut a_flat_parts = Vec::with_capacity(slots.len());
        let mut bt_flat_parts = Vec::with_capacity(slots.len());
        let mut a_offsets = Vec::with_capacity(slots.len());
        let mut b_offsets = Vec::with_capacity(slots.len());
        let mut ranks = Vec::with_capacity(slots.len());
        let mut scales = Vec::with_capacity(slots.len());
        let mut dora_rows = Vec::with_capacity(slots.len());
        let mut has_dora = Vec::with_capacity(slots.len());

        let mut a_cur_off = 0i32;
        let mut b_cur_off = 0i32;
        let f32_ = Dtype::Float32.as_i32();

        for (idx, slot) in slots.iter().enumerate() {
            if slot.rank <= 0 {
                return Err(Exception::custom(format!(
                    "MultiLoraProjection: rank must be positive, got {}",
                    slot.rank
                )));
            }
            if slot.a.shape() != [slot.rank, in_features] {
                return Err(Exception::custom(format!(
                    "MultiLoraProjection: adapter {} A shape {:?} != [{}, {}]",
                    slot.adapter_id,
                    slot.a.shape(),
                    slot.rank,
                    in_features
                )));
            }
            if slot.b.shape() != [out_features, slot.rank] {
                return Err(Exception::custom(format!(
                    "MultiLoraProjection: adapter {} B shape {:?} != [{}, {}]",
                    slot.adapter_id,
                    slot.b.shape(),
                    out_features,
                    slot.rank
                )));
            }
            if slot_map.insert(slot.adapter_id, idx as i32).is_some() {
                return Err(Exception::custom(format!(
                    "MultiLoraProjection: duplicate adapter_id {}",
                    slot.adapter_id
                )));
            }
            if slot.rank != first_rank {
                has_heterogeneous_ranks = true;
            }
            max_rank = max_rank.max(slot.rank);

            a_offsets.push(a_cur_off);
            b_offsets.push(b_cur_off);
            a_cur_off += slot.rank * in_features;
            b_cur_off += slot.rank * out_features;

            ranks.push(slot.rank);
            scales.push(slot.scale);

            let a_f32 = slot.a.as_dtype(f32_);
            let bt_f32 = slot.b.as_dtype(f32_).transpose_axes(&[1, 0]);
            a_flat_parts.push(a_f32.reshape(&[slot.rank * in_features]));
            bt_flat_parts.push(bt_f32.reshape(&[slot.rank * out_features]));

            match &slot.dora_scales {
                Some(ds) => {
                    if ds.shape() != [out_features] {
                        return Err(Exception::custom(format!(
                            "MultiLoraProjection: adapter {} dora_scales shape {:?} != [{out_features}]",
                            slot.adapter_id,
                            ds.shape()
                        )));
                    }
                    has_any_dora = true;
                    has_dora.push(1i32);
                    dora_rows.push(ds.as_dtype(f32_));
                }
                None => {
                    has_dora.push(0i32);
                    dora_rows.push(ops::ones(&[out_features], Dtype::Float32));
                }
            }
        }

        let (uniform_a_t, uniform_b_t, uniform_scales) = if !has_heterogeneous_ranks {
            let a_ts: Vec<Array> = slots
                .iter()
                .map(|s| s.a.as_dtype(f32_).transpose_axes(&[1, 0]))
                .collect();
            let b_ts: Vec<Array> = slots
                .iter()
                .map(|s| s.b.as_dtype(f32_).transpose_axes(&[1, 0]))
                .collect();
            (
                Some(ops::stack_axis(&a_ts, 0)),
                Some(ops::stack_axis(&b_ts, 0)),
                Some(Array::from_f32_slice(&scales, &[slots.len() as i32])),
            )
        } else {
            (None, None, None)
        };

        let a_slab = ops::concatenate_owned_axis(&a_flat_parts, 0);
        let b_t_slab = ops::concatenate_owned_axis(&bt_flat_parts, 0);
        let dora_scales = ops::stack_axis(&dora_rows, 0);

        Ok(Self {
            in_features,
            out_features,
            slot_map,
            slots,
            uniform_a_t,
            uniform_b_t,
            uniform_scales,
            a_slab,
            b_t_slab,
            a_offsets: Array::from_i32_slice(&a_offsets),
            b_offsets: Array::from_i32_slice(&b_offsets),
            ranks: Array::from_i32_slice(&ranks),
            scales: Array::from_f32_slice(&scales, &[a_offsets.len() as i32]),
            dora_scales,
            has_dora: Array::from_i32_slice(&has_dora),
            max_rank,
            has_any_dora,
            has_heterogeneous_ranks,
        })
    }

    /// Number of adapters packed in this projection.
    pub fn num_adapters(&self) -> usize {
        self.slots.len()
    }

    /// Whether packed adapters have differing ranks (forces Tier 2 BGMV).
    pub fn has_heterogeneous_ranks(&self) -> bool {
        self.has_heterogeneous_ranks
    }

    /// Apply the active multi-LoRA batch on top of the base product `y = x @ W^T`.
    pub fn apply(
        &self,
        x: &Array,
        y: Array,
        bias: Option<&Array>,
        batch: &ActiveLoraBatch,
    ) -> Array {
        match batch.kind {
            LoraBatchKind::AllBase => add_bias(y, bias),
            LoraBatchKind::Homogeneous(adapter_id) => {
                let Some(&slot_idx) = self.slot_map.get(&adapter_id) else {
                    return add_bias(y, bias);
                };
                let slot = &self.slots[slot_idx as usize];
                let out_dtype = y.dtype_raw();
                let delta = x.lora_delta_fused(&slot.a, &slot.b, slot.scale);
                let mut combined = y.add(&delta);
                if let Some(ds) = &slot.dora_scales {
                    combined = combined.multiply(&ds.as_dtype(combined.dtype_raw()));
                }
                let combined = if combined.dtype_raw() == out_dtype {
                    combined
                } else {
                    combined.as_dtype(out_dtype)
                };
                add_bias(combined, bias)
            }
            LoraBatchKind::Heterogeneous => {
                let n_batch = batch.adapter_ids.len() as i32;
                let mut slot_ids = Vec::with_capacity(batch.adapter_ids.len());
                let mut has_base_or_missing = false;
                for aid in &batch.adapter_ids {
                    match aid.and_then(|id| self.slot_map.get(&id).copied()) {
                        Some(s) => slot_ids.push(s),
                        None => {
                            has_base_or_missing = true;
                            slot_ids.push(-1);
                        }
                    }
                }

                let out_shape = y.shape().to_vec();
                let x_ndim = x.ndim();
                if x_ndim < 2 || x.dim(0) != n_batch {
                    return add_bias(y, bias);
                }
                let seq_tokens: i32 = x.shape()[1..(x_ndim as usize) - 1].iter().product();
                let total_rows = n_batch * seq_tokens;

                let use_bgmv = crate::inline_array::metal_available()
                    && !x.is_tracer()
                    && !y.is_tracer()
                    && (self.has_heterogeneous_ranks
                        || has_base_or_missing
                        || self.uniform_a_t.is_none());

                if use_bgmv {
                    let mut expanded_ids = Vec::with_capacity(total_rows as usize);
                    for &sid in &slot_ids {
                        for _ in 0..seq_tokens {
                            expanded_ids.push(sid);
                        }
                    }
                    let token_adapter = Array::from_i32_slice(&expanded_ids);
                    let x2 = x.reshape(&[total_rows, self.in_features]);
                    let y2 = y.reshape(&[total_rows, self.out_features]);
                    if let Ok(out2) = crate::lora_bgmv_kernel::bgmv_lora_add(
                        &x2,
                        &y2,
                        &self.a_slab,
                        &self.b_t_slab,
                        &token_adapter,
                        &self.a_offsets,
                        &self.b_offsets,
                        &self.ranks,
                        &self.scales,
                        &self.dora_scales,
                        &self.has_dora,
                        self.max_rank,
                        self.has_any_dora,
                    ) {
                        return add_bias(out2.reshape(&out_shape), bias);
                    }
                }

                // Tier 1: MLX `gather_mm` with `[N, 1, S, in]` broadcast axis.
                let (Some(a_t), Some(b_t), Some(scales_arr)) = (
                    self.uniform_a_t.as_ref(),
                    self.uniform_b_t.as_ref(),
                    self.uniform_scales.as_ref(),
                ) else {
                    // Fallback when ranks differ and Metal is unavailable: per-row apply.
                    let mut rows = Vec::with_capacity(n_batch as usize);
                    let f32_ = Dtype::Float32.as_i32();
                    let out_dtype = y.dtype_raw();
                    let x3 = x.reshape(&[n_batch, seq_tokens, self.in_features]);
                    let y3 = y.reshape(&[n_batch, seq_tokens, self.out_features]);
                    for (bi, &sid) in slot_ids.iter().enumerate() {
                        let bi_i = bi as i32;
                        let yr = y3.slice(
                            &[bi_i, 0, 0],
                            &[bi_i + 1, seq_tokens, self.out_features],
                        );
                        if sid < 0 {
                            rows.push(yr);
                            continue;
                        }
                        let xr = x3.slice(
                            &[bi_i, 0, 0],
                            &[bi_i + 1, seq_tokens, self.in_features],
                        );
                        let slot = &self.slots[sid as usize];
                        let delta = xr.lora_delta_fused(&slot.a, &slot.b, slot.scale);
                        let mut cr = yr.as_dtype(f32_).add(&delta.as_dtype(f32_));
                        if let Some(ds) = &slot.dora_scales {
                            cr = cr.multiply(ds);
                        }
                        rows.push(cr.as_dtype(out_dtype));
                    }
                    return add_bias(ops::concatenate_owned_axis(&rows, 0).reshape(&out_shape), bias);
                };

                let out_dtype = y.dtype_raw();
                let f32_ = Dtype::Float32.as_i32();
                let safe_ids: Vec<i32> = slot_ids.iter().map(|&s| s.max(0)).collect();
                let rhs_1d = Array::from_i32_slice(&safe_ids);
                let rhs_indices = rhs_1d.reshape(&[n_batch, 1]);
                let x4 = x.as_dtype(f32_).reshape(&[n_batch, 1, seq_tokens, self.in_features]);
                let h = x4.gather_mm(a_t, None, Some(&rhs_indices), false);
                let mut delta = h
                    .gather_mm(b_t, None, Some(&rhs_indices), false)
                    .squeeze(1); // [N, S, out]
                let row_scales = scales_arr
                    .take_axis(&rhs_1d, 0)
                    .reshape(&[n_batch, 1, 1]);
                delta = delta.multiply(&row_scales);
                if has_base_or_missing {
                    let mask_vals: Vec<f32> = slot_ids
                        .iter()
                        .map(|&s| if s >= 0 { 1.0 } else { 0.0 })
                        .collect();
                    let mask = Array::from_f32_slice(&mask_vals, &[n_batch, 1, 1]);
                    delta = delta.multiply(&mask);
                }
                let mut combined = y
                    .as_dtype(f32_)
                    .reshape(&[n_batch, seq_tokens, self.out_features])
                    .add(&delta);
                if self.has_any_dora {
                    let ds = self
                        .dora_scales
                        .take_axis(&rhs_1d, 0)
                        .reshape(&[n_batch, 1, self.out_features]);
                    combined = combined.multiply(&ds);
                }
                let out = combined.reshape(&out_shape).as_dtype(out_dtype);
                add_bias(out, bias)
            }
        }
    }
}

fn add_bias(y: Array, bias: Option<&Array>) -> Array {
    match bias {
        Some(b) => y.add(b),
        None => y,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::{Linear, random};

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        let diff = a
            .as_dtype(Dtype::Float32.as_i32())
            .subtract(&b.as_dtype(Dtype::Float32.as_i32()))
            .abs()
            .max(None);
        diff.eval();
        diff.item::<f32>()
    }

    #[allow(clippy::too_many_arguments)]
    fn make_nonzero_adapter(
        in_f: i32,
        out_f: i32,
        rank: i32,
        alpha: f32,
        rslora: bool,
        dora: bool,
        base_w: &Array,
        seed: u64,
    ) -> LoraAdapter {
        random::seed(seed);
        let mut adapter = LoraAdapter::new(in_f, out_f, rank, alpha, rslora).unwrap();
        adapter.b = random::uniform_range(-0.2, 0.2, &[out_f, rank], Dtype::Float32);
        if dora {
            adapter.set_dora(base_w);
            if let Some(m) = adapter.magnitude.as_mut() {
                *m = m.multiply(&random::uniform_range(0.8, 1.2, &[out_f, 1], Dtype::Float32));
            }
        }
        adapter
    }

    #[test]
    fn multi_lora_matches_merged_lora_rslora_dora_and_all_base() {
        random::seed(42);
        let (in_f, out_f) = (64, 48);
        let mut linear = Linear::new(in_f, out_f, true).unwrap();
        let base_w = linear.weight.value.clone();
        let bias = linear.bias.value.clone().unwrap();

        let ad0 = make_nonzero_adapter(in_f, out_f, 8, 16.0, false, false, &base_w, 101);
        let ad1 = make_nonzero_adapter(in_f, out_f, 8, 16.0, true, false, &base_w, 202);
        let ad2 = make_nonzero_adapter(in_f, out_f, 8, 16.0, false, true, &base_w, 303);

        // Compute ground-truth merged weights for each adapter.
        let w0 = ad0.merged_weight(&base_w);
        let w1 = ad1.merged_weight(&base_w);
        let w2 = ad2.merged_weight(&base_w);

        let proj = std::sync::Arc::new(
            MultiLoraProjection::new(
                in_f,
                out_f,
                vec![
                    MultiLoraSlot::from_adapter(0, &ad0, &base_w),
                    MultiLoraSlot::from_adapter(1, &ad1, &base_w),
                    MultiLoraSlot::from_adapter(2, &ad2, &base_w),
                ],
            )
            .unwrap(),
        );
        linear.multi_adapter = Some(proj);

        // 1. AllBase batch matches plain linear (zero-op skip).
        let x_base = random::normal(&[4, 5, in_f], Dtype::Float32);
        let expected_base = x_base.matmul(&base_w.t()).add(&bias);
        let got_base = with_lora_batch(&ActiveLoraBatch::all_base(4), || Ok(linear.forward(&x_base)))
            .unwrap();
        assert!(max_abs_diff(&got_base, &expected_base) < 1e-5);

        // 2. Homogeneous batch for each adapter (LoRA, rsLoRA, DoRA).
        for (aid, w_merged) in [(0, &w0), (1, &w1), (2, &w2)] {
            let want = x_base.matmul(&w_merged.t()).add(&bias);
            let got = with_lora_batch(&ActiveLoraBatch::homogeneous(4, aid), || {
                Ok(linear.forward(&x_base))
            })
            .unwrap();
            assert!(
                max_abs_diff(&got, &want) < 2e-4,
                "homogeneous aid={aid} diff={}",
                max_abs_diff(&got, &want)
            );
        }

        // 3. Heterogeneous uniform-rank Tier 1 (gather_mm): [0, 1, 2, 0]
        let batch_t1 = ActiveLoraBatch::new(vec![Some(0), Some(1), Some(2), Some(0)]);
        let got_t1 = with_lora_batch(&batch_t1, || Ok(linear.forward(&x_base))).unwrap();
        let weights = [&w0, &w1, &w2, &w0];
        for (i, w) in weights.iter().enumerate() {
            let ii = i as i32;
            let xi = x_base.slice(&[ii, 0, 0], &[ii + 1, 5, in_f]);
            let want = xi.matmul(&w.t()).add(&bias);
            let gi = got_t1.slice(&[ii, 0, 0], &[ii + 1, 5, out_f]);
            assert!(
                max_abs_diff(&gi, &want) < 2e-4,
                "tier1 row={i} diff={}",
                max_abs_diff(&gi, &want)
            );
        }

        // 4. Heterogeneous base-slot mix Tier 2 (Punica BGMV): [0, None, 2, 1]
        let batch_t2 = ActiveLoraBatch::new(vec![Some(0), None, Some(2), Some(1)]);
        let got_t2 = with_lora_batch(&batch_t2, || Ok(linear.forward(&x_base))).unwrap();
        let weights_mix = [&w0, &base_w, &w2, &w1];
        for (i, w) in weights_mix.iter().enumerate() {
            let ii = i as i32;
            let xi = x_base.slice(&[ii, 0, 0], &[ii + 1, 5, in_f]);
            let want = xi.matmul(&w.t()).add(&bias);
            let gi = got_t2.slice(&[ii, 0, 0], &[ii + 1, 5, out_f]);
            assert!(
                max_abs_diff(&gi, &want) < 2e-4,
                "tier2 mix row={i} diff={}",
                max_abs_diff(&gi, &want)
            );
        }
    }

    #[test]
    fn multi_lora_tier2_heterogeneous_ranks_bgmv_parity() {
        random::seed(77);
        let (in_f, out_f) = (96, 64);
        let mut linear = Linear::new(in_f, out_f, false).unwrap();
        let base_w = linear.weight.value.clone();

        let ad0 = make_nonzero_adapter(in_f, out_f, 4, 8.0, false, false, &base_w, 11);
        let ad1 = make_nonzero_adapter(in_f, out_f, 16, 16.0, true, false, &base_w, 22);
        let ad2 = make_nonzero_adapter(in_f, out_f, 8, 12.0, false, true, &base_w, 33);
        let w0 = ad0.merged_weight(&base_w);
        let w1 = ad1.merged_weight(&base_w);
        let w2 = ad2.merged_weight(&base_w);

        let proj = std::sync::Arc::new(
            MultiLoraProjection::new(
                in_f,
                out_f,
                vec![
                    MultiLoraSlot::from_adapter(10, &ad0, &base_w),
                    MultiLoraSlot::from_adapter(20, &ad1, &base_w),
                    MultiLoraSlot::from_adapter(30, &ad2, &base_w),
                ],
            )
            .unwrap(),
        );
        assert!(proj.has_heterogeneous_ranks());
        linear.multi_adapter = Some(proj);

        let x = random::normal(&[4, 3, in_f], Dtype::Float32);
        let batch = ActiveLoraBatch::new(vec![Some(10), None, Some(20), Some(30)]);
        let got = with_lora_batch(&batch, || Ok(linear.forward(&x))).unwrap();
        for (i, w) in [&w0, &base_w, &w1, &w2].iter().enumerate() {
            let ii = i as i32;
            let xi = x.slice(&[ii, 0, 0], &[ii + 1, 3, in_f]);
            let want = xi.matmul(&w.t());
            let gi = got.slice(&[ii, 0, 0], &[ii + 1, 3, out_f]);
            assert!(
                max_abs_diff(&gi, &want) < 2e-4,
                "hetero-rank row={i} diff={}",
                max_abs_diff(&gi, &want)
            );
        }
    }
}
