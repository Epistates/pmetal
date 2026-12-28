//! Decode-step attention over the compressed cold store plus the dense tail.
//!
//! This builds the launch for the two kernels in
//! `cpp/bridge_turboquant_attention.cpp`; see that file for the algorithm and
//! the meaning of every `params` field.

use crate::InlineArray;
use crate::compat::Dtype;
use crate::{RuntimeError, RuntimeResult};

use super::kernels::{self, PartialsArgs, param};
use super::quantizer::Quantizer;
use super::store::{ColdStore, DenseStore};

/// Tokens per block are rounded to a multiple of this (one simdgroup tile).
const TILE: usize = 32;
/// Fewest and most tokens one block covers.
const MIN_TOKENS_PER_BLOCK: usize = 128;
const MAX_TOKENS_PER_BLOCK: usize = 2048;
/// Aim for this many blocks over all KV heads, so the GPU stays busy at
/// moderate context without drowning the merge at long context.
const TARGET_BLOCKS: usize = 1024;

/// How the tokens are divided among threadgroups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BlockPlan {
    pub(super) tokens_per_block: usize,
    pub(super) cold_blocks: usize,
    pub(super) total_blocks: usize,
}

/// Divide `cold` compressed and `dense` uncompressed tokens of `kv_rows` KV
/// heads into blocks. Both segments use the same block length, and the cold
/// blocks come first.
pub(super) fn plan_blocks(cold: usize, dense: usize, kv_rows: usize) -> BlockPlan {
    let total = cold + dense;
    let wanted = total.div_ceil((TARGET_BLOCKS / kv_rows.max(1)).max(1));
    let tokens_per_block = wanted
        .clamp(MIN_TOKENS_PER_BLOCK, MAX_TOKENS_PER_BLOCK)
        .div_ceil(TILE)
        * TILE;
    let cold_blocks = cold.div_ceil(tokens_per_block);
    BlockPlan {
        tokens_per_block,
        cold_blocks,
        total_blocks: cold_blocks + dense.div_ceil(tokens_per_block),
    }
}

/// Everything one decode-step attention needs besides the cache arrays.
#[derive(Debug, Clone, Copy)]
pub(super) struct DecodeShape {
    pub(super) batch: usize,
    pub(super) q_heads: usize,
    pub(super) kv_heads: usize,
    pub(super) dim: usize,
    pub(super) value_dim: usize,
}

/// Which tokens a decode step attends to, and what joins the softmax besides.
#[derive(Debug, Clone, Copy)]
pub(super) struct Visibility<'a> {
    /// Absolute position of the first token attended to; everything before it
    /// is masked (a sliding window, a chunk).
    pub(super) first_token: usize,
    /// One logit per query head that joins the softmax normaliser without
    /// contributing a value (gpt-oss attention sinks).
    pub(super) sink_logits: Option<&'a InlineArray>,
}

/// The first cold token and the first dense token a step attends to, given
/// that the sequence is `sinks`, then `cold`, then the ring, and that
/// everything before absolute position `first_token` is masked.
pub fn first_visible(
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

/// Threadgroup memory a kernel launch may use.
const THREADGROUP_MEMORY: usize = 32 * 1024;
/// Query heads one launch serves per KV head: a lane keeps `groups` running
/// accumulators of `ceil(Dv / 32)` values, and the registers of a lane cap how
/// many before the compiler spills.
const REGISTER_BUDGET: usize = 128;
const MAX_GROUPS: usize = 16;

/// The most query heads per KV head one launch can serve for these shapes.
pub(super) fn max_groups(dim: usize, value_dim: usize, key_bits: u8, value_bits: u8) -> usize {
    let codebooks = (1usize << key_bits) + (1usize << value_bits);
    let by_memory = (THREADGROUP_MEMORY / 4).saturating_sub(codebooks) / dim;
    let by_registers = REGISTER_BUDGET / (value_dim.div_ceil(32) + 4);
    by_memory.min(by_registers).clamp(1, MAX_GROUPS)
}

/// Attention of one query token per row over `cold` and `dense`.
///
/// `queries` is `[B, Hq, 1, D]` in any float dtype; the result is
/// `[B, Hq, 1, Dv]` in the same dtype. When a KV head serves more query heads
/// than a launch can (many query heads per KV head at a wide head dimension),
/// the query heads are split into equal groups, one launch each: the cache is
/// read once per group.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_attention(
    queries: &InlineArray,
    scale: f32,
    visibility: Visibility<'_>,
    shape: &DecodeShape,
    keys: &Quantizer,
    values: &Quantizer,
    cold: Option<&ColdStore>,
    dense: &DenseStore,
) -> RuntimeResult<InlineArray> {
    let DecodeShape {
        batch,
        q_heads,
        kv_heads,
        dim,
        value_dim,
    } = *shape;
    if kv_heads == 0 || q_heads % kv_heads != 0 {
        return Err(RuntimeError::Config(format!(
            "TurboQuant: {q_heads} query heads is not a multiple of {kv_heads} KV heads"
        )));
    }
    let groups = q_heads / kv_heads;
    let cap = max_groups(dim, value_dim, keys.bits(), values.bits());
    if groups <= cap {
        return decode_attention_launch(
            queries, scale, visibility, shape, keys, values, cold, dense,
        );
    }
    // The largest divisor of `groups` that fits.
    let per_launch = (1..=cap).rev().find(|g| groups % g == 0).unwrap_or(1);
    let sub_shape = DecodeShape {
        q_heads: kv_heads * per_launch,
        ..*shape
    };
    let grouped_queries =
        queries.reshape(&[batch as i32, kv_heads as i32, groups as i32, dim as i32]);
    let mut outputs: Option<InlineArray> = None;
    for part in 0..groups / per_launch {
        let lo = (part * per_launch) as i32;
        let hi = ((part + 1) * per_launch) as i32;
        let sub_queries = grouped_queries
            .slice(
                &[0, 0, lo, 0],
                &[batch as i32, kv_heads as i32, hi, dim as i32],
            )
            .reshape(&[batch as i32, (kv_heads * per_launch) as i32, 1, dim as i32]);
        let sub_sinks = visibility.sink_logits.map(|s| {
            s.reshape(&[kv_heads as i32, groups as i32])
                .slice(&[0, lo], &[kv_heads as i32, hi])
                .reshape(&[(kv_heads * per_launch) as i32])
        });
        let out = decode_attention_launch(
            &sub_queries,
            scale,
            Visibility {
                first_token: visibility.first_token,
                sink_logits: sub_sinks.as_ref(),
            },
            &sub_shape,
            keys,
            values,
            cold,
            dense,
        )?
        .reshape(&[
            batch as i32,
            kv_heads as i32,
            per_launch as i32,
            value_dim as i32,
        ]);
        outputs = Some(match outputs {
            None => out,
            Some(so_far) => so_far.concatenate_2(&out, 2),
        });
    }
    Ok(outputs.expect("at least one launch").reshape(&[
        batch as i32,
        q_heads as i32,
        1,
        value_dim as i32,
    ]))
}

/// One launch: `Hq / Hkv` must not exceed [`max_groups`].
#[allow(clippy::too_many_arguments)]
fn decode_attention_launch(
    queries: &InlineArray,
    scale: f32,
    visibility: Visibility<'_>,
    shape: &DecodeShape,
    keys: &Quantizer,
    values: &Quantizer,
    cold: Option<&ColdStore>,
    dense: &DenseStore,
) -> RuntimeResult<InlineArray> {
    let Visibility {
        first_token,
        sink_logits: sinks,
    } = visibility;
    let DecodeShape {
        batch,
        q_heads,
        kv_heads,
        dim,
        value_dim,
    } = *shape;
    if kv_heads == 0 || q_heads % kv_heads != 0 {
        return Err(RuntimeError::Config(format!(
            "TurboQuant: {q_heads} query heads is not a multiple of {kv_heads} KV heads"
        )));
    }
    let groups = q_heads / kv_heads;
    let n_rows = batch * q_heads;
    let n_kv_rows = batch * kv_heads;
    let cold_tokens = cold.map_or(0, |c| c.len);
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
    let plan = plan_blocks(visible_cold, visible_dense, n_kv_rows);

    let q_rows = queries.reshape(&[n_rows as i32, dim as i32]);
    // Cold keys were divided channel by channel by `scale`; multiplying the
    // query by it leaves every logit as it was.
    let q_cold = match cold
        .and_then(|c| c.frame.as_ref())
        .and_then(|f| f.scale.as_ref())
    {
        Some(scale) => q_rows
            .as_dtype(Dtype::Float32.as_i32())
            .reshape(&[n_kv_rows as i32, groups as i32, dim as i32])
            .multiply(&scale.expand_dims(1))
            .reshape(&[n_rows as i32, dim as i32]),
        None => q_rows.clone(),
    };
    let q_rot = keys.rotate(&q_cold);

    let placeholder;
    let cold_arrays = match cold {
        Some(c) => c,
        None => {
            placeholder = ColdStore::empty(n_kv_rows, keys, values);
            &placeholder
        }
    };

    let mut params = [0i32; param::COUNT];
    params[param::COLD_TOKENS] = cold_tokens as i32;
    params[param::SINK_TOKENS] = dense.sink_len as i32;
    params[param::RING_CAPACITY] = dense.ring_capacity.max(1) as i32;
    params[param::RING_START] = dense.ring_start as i32;
    params[param::RING_LENGTH] = dense.ring_len as i32;
    params[param::TOKENS_PER_BLOCK] = plan.tokens_per_block as i32;
    params[param::COLD_BLOCKS] = plan.cold_blocks as i32;
    params[param::SCALE_BITS] = (scale * std::f32::consts::LOG2_E).to_bits() as i32;
    params[param::COLD_CAPACITY] = cold_arrays.capacity as i32;
    params[param::DENSE_CAPACITY] = dense.capacity as i32;
    params[param::TOTAL_BLOCKS] = plan.total_blocks as i32;
    params[param::HAS_SINK_LOGITS] = i32::from(sinks.is_some());
    params[param::COLD_FIRST] = cold_first as i32;
    params[param::DENSE_FIRST] = dense_first as i32;
    // The centre the cold keys were stored with. A cold store that has one
    // always has it set before it holds a token.
    let frame = cold.and_then(|c| c.frame.as_ref());
    let centre = frame.map(|f| &f.center);
    params[param::HAS_CENTER] = i32::from(centre.is_some());
    let params = InlineArray::from_i32_slice(&params);
    let no_centre;
    let centre = match centre {
        Some(c) => c,
        None => {
            no_centre = InlineArray::zeros(&[1], Dtype::Float32.as_i32());
            &no_centre
        }
    };

    let no_sinks;
    let sink_logits = match sinks {
        Some(s) => s,
        None => {
            no_sinks = InlineArray::zeros(&[1], Dtype::Float32.as_i32());
            &no_sinks
        }
    };

    let partials = kernels::attention_partials(&PartialsArgs {
        q: &q_rows,
        q_rot: &q_rot,
        k_packed: &cold_arrays.k.packed,
        k_scale: &cold_arrays.k.scales,
        v_packed: &cold_arrays.v.packed,
        v_scale: &cold_arrays.v.scales,
        cb_k: keys.codebook_array(),
        cb_v: values.codebook_array(),
        dense_k: &dense.keys,
        dense_v: &dense.values,
        params: &params,
        center: centre,
        dim,
        value_dim,
        key_bits: keys.bits(),
        value_bits: values.bits(),
        kv_heads,
        groups,
        n_rows,
        n_kv_rows,
        n_blocks: plan.total_blocks,
    })?;

    let out = kernels::attention_merge(
        &partials,
        values.rotation_array(),
        sink_logits,
        &params,
        value_dim,
        q_heads,
        n_rows,
        plan.total_blocks,
        queries.dtype_raw(),
    )?;
    Ok(out.reshape(&[batch as i32, q_heads as i32, 1, value_dim as i32]))
}

/// Per-batch-row metadata for ragged batched TurboQuant decode attention.
///
/// Matches the `batch_meta [B, 6] i32` layout consumed by
/// `turboquant_attention_partials` when `params[15] = HAS_BATCH_META != 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurboQuantBatchRow {
    pub n_cold: i32,
    pub n_sink: i32,
    pub ring_start: i32,
    pub ring_len: i32,
    pub cold_first: i32,
    pub dense_first: i32,
}

impl TurboQuantBatchRow {
    /// Convert rows into a contiguous `[B, 6]` `Int32` tensor.
    pub fn pack(rows: &[Self]) -> InlineArray {
        let mut flat = Vec::with_capacity(rows.len() * 6);
        for r in rows {
            flat.extend_from_slice(&[
                r.n_cold,
                r.n_sink,
                r.ring_start,
                r.ring_len,
                r.cold_first,
                r.dense_first,
            ]);
        }
        InlineArray::from_i32_slice_shaped(&flat, &[rows.len() as i32, 6])
    }
}

/// Raw operand bundle for [`batched_decode_attention`].
pub struct BatchedDecodeArgs<'a> {
    pub queries: &'a InlineArray,
    pub scale: f32,
    pub k_packed: &'a InlineArray,
    pub k_scale: &'a InlineArray,
    pub v_packed: &'a InlineArray,
    pub v_scale: &'a InlineArray,
    pub dense_k: &'a InlineArray,
    pub dense_v: &'a InlineArray,
    pub keys: &'a Quantizer,
    pub values: &'a Quantizer,
    pub cold_capacity: usize,
    pub dense_capacity: usize,
    pub ring_capacity: usize,
    pub batch_rows: &'a [TurboQuantBatchRow],
    pub center: Option<&'a InlineArray>,
    pub sink_logits: Option<&'a InlineArray>,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub value_dim: usize,
}

/// Batched decode attention over ragged per-row TurboQuant KV slots.
///
/// Launches `turboquant_attention_partials` with `params[15] = 1` and
/// `batch_meta [B, 6] i32`, emitting neutral `(-INFINITY, 0, 0)` partials for
/// any block where a row's `t_begin >= t_end`.
pub fn batched_decode_attention(args: &BatchedDecodeArgs<'_>) -> RuntimeResult<InlineArray> {
    batched_decode_attention_with_key_scale(args, None)
}

/// [`batched_decode_attention`] with optional per-KV-row channel equalization
/// scales (`[B * kv_heads, dim]` f32) applied to queries before rotation.
pub fn batched_decode_attention_with_key_scale(
    args: &BatchedDecodeArgs<'_>,
    key_scale: Option<&InlineArray>,
) -> RuntimeResult<InlineArray> {
    let batch = args.batch_rows.len();
    if batch == 0 {
        return Ok(InlineArray::zeros(
            &[0, args.q_heads as i32, 1, args.value_dim as i32],
            args.queries.dtype_raw(),
        ));
    }
    if args.kv_heads == 0 || args.q_heads % args.kv_heads != 0 {
        return Err(RuntimeError::Config(format!(
            "TurboQuant batched: {} query heads is not a multiple of {} KV heads",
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
    let plan = plan_blocks(max_cold, max_dense, n_kv_rows);
    let total_blocks = plan.total_blocks.max(1);

    let q_rows = args.queries.reshape(&[n_rows as i32, args.dim as i32]);
    let q_cold = match key_scale {
        Some(scale) => q_rows
            .as_dtype(Dtype::Float32.as_i32())
            .reshape(&[n_kv_rows as i32, groups as i32, args.dim as i32])
            .multiply(&scale.expand_dims(1))
            .reshape(&[n_rows as i32, args.dim as i32]),
        None => q_rows.clone(),
    };
    let q_rot = args.keys.rotate(&q_cold);
    let batch_meta = TurboQuantBatchRow::pack(args.batch_rows);

    let mut params = [0i32; param::COUNT];
    params[param::COLD_TOKENS] = max_cold as i32;
    params[param::SINK_TOKENS] = 0;
    params[param::RING_CAPACITY] = args.ring_capacity.max(1) as i32;
    params[param::RING_START] = 0;
    params[param::RING_LENGTH] = max_dense as i32;
    params[param::TOKENS_PER_BLOCK] = plan.tokens_per_block as i32;
    params[param::COLD_BLOCKS] = plan.cold_blocks as i32;
    params[param::SCALE_BITS] = (args.scale * std::f32::consts::LOG2_E).to_bits() as i32;
    params[param::COLD_CAPACITY] = args.cold_capacity as i32;
    params[param::DENSE_CAPACITY] = args.dense_capacity as i32;
    params[param::TOTAL_BLOCKS] = total_blocks as i32;
    params[param::HAS_SINK_LOGITS] = i32::from(args.sink_logits.is_some());
    params[param::COLD_FIRST] = 0;
    params[param::DENSE_FIRST] = 0;
    params[param::HAS_CENTER] = i32::from(args.center.is_some());
    params[param::HAS_BATCH_META] = 1;
    let params = InlineArray::from_i32_slice(&params);

    let no_centre;
    let centre = match args.center {
        Some(c) => c,
        None => {
            no_centre = InlineArray::zeros(&[1], Dtype::Float32.as_i32());
            &no_centre
        }
    };
    let no_sinks;
    let sink_logits = match args.sink_logits {
        Some(s) => s,
        None => {
            no_sinks = InlineArray::zeros(&[1], Dtype::Float32.as_i32());
            &no_sinks
        }
    };

    let partials = kernels::attention_partials_batched(
        &PartialsArgs {
            q: &q_rows,
            q_rot: &q_rot,
            k_packed: args.k_packed,
            k_scale: args.k_scale,
            v_packed: args.v_packed,
            v_scale: args.v_scale,
            cb_k: args.keys.codebook_array(),
            cb_v: args.values.codebook_array(),
            dense_k: args.dense_k,
            dense_v: args.dense_v,
            params: &params,
            center: centre,
            dim: args.dim,
            value_dim: args.value_dim,
            key_bits: args.keys.bits(),
            value_bits: args.values.bits(),
            kv_heads: args.kv_heads,
            groups,
            n_rows,
            n_kv_rows,
            n_blocks: total_blocks,
        },
        &batch_meta,
    )?;

    let out = kernels::attention_merge(
        &partials,
        args.values.rotation_array(),
        sink_logits,
        &params,
        args.value_dim,
        args.q_heads,
        n_rows,
        total_blocks,
        args.queries.dtype_raw(),
    )?;
    Ok(out.reshape(&[batch as i32, args.q_heads as i32, 1, args.value_dim as i32]))
}

#[cfg(test)]
mod batched_tests {
    use super::*;

    #[test]
    fn batched_decode_matches_per_row_ragged_cold_and_dense() {
        let (dim, vdim, kv_heads, q_heads) = (32usize, 32usize, 2usize, 4usize);
        let scale = (dim as f32).sqrt().recip();
        let keys = Quantizer::new(dim, 4);
        let values = Quantizer::new(vdim, 4);

        // Batch of 3 rows with ragged cold + dense lengths (row 1 has 0 cold tokens).
        let rows = [
            TurboQuantBatchRow {
                n_cold: 24,
                n_sink: 2,
                ring_start: 1,
                ring_len: 5,
                cold_first: 0,
                dense_first: 0,
            },
            TurboQuantBatchRow {
                n_cold: 0,
                n_sink: 2,
                ring_start: 0,
                ring_len: 4,
                cold_first: 0,
                dense_first: 0,
            },
            TurboQuantBatchRow {
                n_cold: 16,
                n_sink: 2,
                ring_start: 3,
                ring_len: 7,
                cold_first: 4,
                dense_first: 1,
            },
        ];
        let b = rows.len();
        let cold_cap = 32usize;
        let ring_cap = 16usize;
        let dense_cap = 2 + ring_cap;
        let words_k = super::super::quantizer::words_per_row(dim, keys.bits());
        let words_v = super::super::quantizer::words_per_row(vdim, values.bits());

        let synth = |n: usize, seed: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as f32 * 0.19 + seed).sin()) * 0.4)
                .collect()
        };

        let raw_k = InlineArray::from_slice(
            &synth(b * kv_heads * cold_cap * dim, 0.3),
            &[(b * kv_heads * cold_cap) as i32, dim as i32],
        );
        let raw_v = InlineArray::from_slice(
            &synth(b * kv_heads * cold_cap * vdim, 0.7),
            &[(b * kv_heads * cold_cap) as i32, vdim as i32],
        );
        let ek = keys.encode(&raw_k).unwrap();
        let ev = values.encode(&raw_v).unwrap();
        let k_packed = ek
            .packed
            .reshape(&[(b * kv_heads) as i32, cold_cap as i32, words_k as i32]);
        let k_scale = ek.scales.reshape(&[(b * kv_heads) as i32, cold_cap as i32]);
        let v_packed = ev
            .packed
            .reshape(&[(b * kv_heads) as i32, cold_cap as i32, words_v as i32]);
        let v_scale = ev.scales.reshape(&[(b * kv_heads) as i32, cold_cap as i32]);

        let dense_k = InlineArray::from_slice(
            &synth(b * kv_heads * dense_cap * dim, 1.1),
            &[(b * kv_heads) as i32, dense_cap as i32, dim as i32],
        );
        let dense_v = InlineArray::from_slice(
            &synth(b * kv_heads * dense_cap * vdim, 1.5),
            &[(b * kv_heads) as i32, dense_cap as i32, vdim as i32],
        );
        let queries = InlineArray::from_slice(
            &synth(b * q_heads * dim, 2.1),
            &[b as i32, q_heads as i32, 1, dim as i32],
        );

        let batched = batched_decode_attention(&BatchedDecodeArgs {
            queries: &queries,
            scale,
            k_packed: &k_packed,
            k_scale: &k_scale,
            v_packed: &v_packed,
            v_scale: &v_scale,
            dense_k: &dense_k,
            dense_v: &dense_v,
            keys: &keys,
            values: &values,
            cold_capacity: cold_cap,
            dense_capacity: dense_cap,
            ring_capacity: ring_cap,
            batch_rows: &rows,
            center: None,
            sink_logits: None,
            q_heads,
            kv_heads,
            dim,
            value_dim: vdim,
        })
        .unwrap();
        batched.eval();
        assert_eq!(batched.shape(), [b as i32, q_heads as i32, 1, vdim as i32]);

        // Compare each row against launching that row solo with HAS_BATCH_META=0.
        for (bi, row) in rows.iter().enumerate() {
            let kv_lo = (bi * kv_heads) as i32;
            let kv_hi = ((bi + 1) * kv_heads) as i32;
            let q_i = queries.slice(
                &[bi as i32, 0, 0, 0],
                &[(bi + 1) as i32, q_heads as i32, 1, dim as i32],
            );
            let kp_i = k_packed.slice(&[kv_lo, 0, 0], &[kv_hi, cold_cap as i32, words_k as i32]);
            let ks_i = k_scale.slice(&[kv_lo, 0], &[kv_hi, cold_cap as i32]);
            let vp_i = v_packed.slice(&[kv_lo, 0, 0], &[kv_hi, cold_cap as i32, words_v as i32]);
            let vs_i = v_scale.slice(&[kv_lo, 0], &[kv_hi, cold_cap as i32]);
            let dk_i = dense_k.slice(&[kv_lo, 0, 0], &[kv_hi, dense_cap as i32, dim as i32]);
            let dv_i = dense_v.slice(&[kv_lo, 0, 0], &[kv_hi, dense_cap as i32, vdim as i32]);

            let solo = batched_decode_attention(&BatchedDecodeArgs {
                queries: &q_i,
                scale,
                k_packed: &kp_i,
                k_scale: &ks_i,
                v_packed: &vp_i,
                v_scale: &vs_i,
                dense_k: &dk_i,
                dense_v: &dv_i,
                keys: &keys,
                values: &values,
                cold_capacity: cold_cap,
                dense_capacity: dense_cap,
                ring_capacity: ring_cap,
                batch_rows: &[*row],
                center: None,
                sink_logits: None,
                q_heads,
                kv_heads,
                dim,
                value_dim: vdim,
            })
            .unwrap();
            let got_i = batched.slice(
                &[bi as i32, 0, 0, 0],
                &[(bi + 1) as i32, q_heads as i32, 1, vdim as i32],
            );
            let diff = got_i.subtract(&solo).abs().max(None);
            diff.eval();
            assert!(
                diff.item::<f32>() < 1e-5,
                "row {bi} mismatch: {}",
                diff.item::<f32>()
            );
        }
    }
}
