//! MiniMax M3.1 groups query heads by KV head. A separate single-key-head
//! indexer ranks causal blocks for each group. Its history lives in the same
//! cache transaction as attention so prefix reuse and rollback stay aligned.

use super::MiniMaxM3Config;
use crate::common::{GqaAttention, build_rms_norm_pair};
use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, Dtype, Exception, Module, nn, ops};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{RopePositions, rope_embedding};
use pmetal_runtime::rope::RotaryEmbedding;

// A centered scale stores the residual relative to one.
pub(super) fn init_centered(norm: &mut nn::RmsNorm) {
    norm.weight.value = Array::zeros_f32(norm.weight.as_ref().shape());
}

pub(super) fn centered(norm: &nn::RmsNorm, x: &Array) -> Array {
    x.rms_norm(Some(&norm.weight.as_ref().add_scalar(1.)), norm.eps)
}

#[derive(Debug, Clone)]
pub struct BlockIndexer {
    pub index_q_proj: nn::Linear,
    pub index_k_proj: nn::Linear,
    pub index_q_norm: nn::RmsNorm,
    pub index_k_norm: nn::RmsNorm,
    heads: i32,
    dim: i32,
    block: i32,
    budget: i32,
    slot: usize,
}
impl_module_params!(BlockIndexer; index_q_proj,index_k_proj,index_q_norm,index_k_norm);

fn project(
    linear: &mut nn::Linear,
    norm: &nn::RmsNorm,
    x: &Array,
    heads: i32,
    dim: i32,
    pos: RopePositions<'_>,
    rope: &RotaryEmbedding,
) -> Result<Array, Exception> {
    let y = Module::forward(linear, x)?.reshape(&[x.dim(0), x.dim(1), heads, dim]);
    Ok(rope_embedding(
        &centered(norm, &y).transpose_axes(&[0, 2, 1, 3]),
        pos,
        rope,
    ))
}

impl BlockIndexer {
    pub(super) fn new(c: &MiniMaxM3Config, layer: usize) -> Result<Option<Self>, Exception> {
        let Some(s) = &c.sparse_attention_config else {
            return Ok(None);
        };
        let dim = s.sparse_index_dim;
        let heads = s.sparse_num_index_heads;
        let linear = |out| {
            nn::LinearBuilder::new(c.hidden_size, out)
                .bias(false)
                .build()
        };
        let (mut index_q_norm, mut index_k_norm) = build_rms_norm_pair(dim, c.rms_norm_eps)?;
        init_centered(&mut index_q_norm);
        init_centered(&mut index_k_norm);
        Ok(Some(Self {
            index_q_proj: linear(heads * dim)?,
            index_k_proj: linear(dim)?,
            index_q_norm,
            index_k_norm,
            heads,
            dim,
            block: s.sparse_block_size,
            budget: s.sparse_topk_blocks,
            slot: c.num_hidden_layers as usize + layer,
        }))
    }

    // Mask future keys before max pooling. The current block is always
    // included in the budget, including when the last block is incomplete.
    fn select(&self, q: &Array, k: &Array, start: i32) -> (Array, Array) {
        let (b, h, l, s) = (q.dim(0), self.heads, q.dim(2), k.dim(2));
        let qpos = ops::arange_from(start, start + l).reshape(&[l, 1]);
        let causal = ops::less_equal(&ops::arange_n(s), &qpos);
        let scores = q
            .as_type::<f32>()
            .matmul(&k.as_type::<f32>().transpose_axes(&[0, 1, 3, 2]));
        let scores = ops::where_fn(&causal, &scores, &Array::from_f32(f32::NEG_INFINITY));
        let n = s / self.block;
        let end = n * self.block;
        let full = scores
            .slice(&[0, 0, 0, 0], &[b, h, l, end])
            .reshape(&[b, h, l, n, self.block])
            .max_axis(-1, false);
        let pooled = if end < s {
            let tail = scores
                .slice(&[0, 0, 0, end], &[b, h, l, s])
                .max_axis(-1, true);
            ops::concatenate_axis(&[&full, &tail], -1)
        } else {
            full
        };
        let blocks = pooled.dim(3);
        let first = ops::arange_n(blocks).multiply(&Array::from_i32(self.block));
        let local = ops::logical_and(
            &ops::greater_equal(&qpos, &first),
            &ops::less(&qpos, &first.add(&Array::from_i32(self.block))),
        );
        let ranks = ops::where_fn(
            &local,
            &Array::from_f32(f32::NEG_INFINITY),
            &ops::negative(&pooled),
        );
        let ids = ranks
            .argpartition(self.budget - 1, -1)
            .slice(&[0, 0, 0, 0], &[b, h, l, self.budget])
            .stop_gradient()
            .as_type::<i32>();
        (ids, causal)
    }

    fn attend(&self, q: &Array, k: &Array, v: &Array, iq: &Array, ik: &Array, scale: f32) -> Array {
        let (b, h, l, d, s) = (q.dim(0), self.heads, q.dim(2), q.dim(3), k.dim(2));
        let groups = q.dim(1) / h;
        let width = self.budget * self.block;
        let mut out = Vec::new();
        // Bound the index scores and avoid repeating a full mask for
        // every query head. Each KV group becomes a batch row for SDPA.
        let step = (4_194_304i64 / (b as i64 * h as i64 * s as i64)).clamp(1, 256) as i32;
        let mut i = 0;
        while i < l {
            let len = step.min(l - i);
            let start = s - l + i;
            let end = start + len;
            let rows = |x: &Array| x.slice(&[0, 0, i, 0], &[b, x.dim(1), i + len, x.dim(3)]);
            let prefix = |x: &Array| x.slice(&[0, 0, 0, 0], &[b, x.dim(1), end, x.dim(3)]);
            let query = rows(q).reshape(&[b * h, groups, len, d]);
            let keys = prefix(k).reshape(&[b * h, 1, end, d]);
            let values = prefix(v).reshape(&[b * h, 1, end, d]);
            let y = if end <= width {
                query.sdpa(&keys, &values, scale, if len == 1 { "" } else { "causal" })
            } else {
                let (ids, causal) = self.select(&rows(iq), &prefix(ik), start);
                if len == 1 {
                    // Gather selected keys only. Out-of-range tail slots
                    // are redirected to a safe key and hidden from softmax.
                    let offsets = ids
                        .reshape(&[b * h, self.budget, 1])
                        .multiply(&Array::from_i32(self.block))
                        .add(&ops::arange_n(self.block))
                        .reshape(&[b * h, 1, 1, width]);
                    let valid = ops::less(&offsets, &Array::from_i32(end));
                    let safe = ops::where_fn(&valid, &offsets, &Array::from_i32(0)).reshape(&[
                        b * h,
                        1,
                        width,
                        1,
                    ]);
                    let gather = |x: &Array| ops::take_along_axis(x, &safe, 2);
                    query.sdpa_with_mask(&gather(&keys), &gather(&values), scale, Some(&valid))
                } else {
                    let n = (end - 1) / self.block + 1;
                    let keep = ops::put_along_axis(
                        &ops::zeros(&[b, h, len, n], Dtype::Bool),
                        &ids,
                        &ops::ones(ids.shape(), Dtype::Bool),
                        -1,
                    );
                    let keep = ops::repeat_axis(keep, self.block, -1)
                        .slice(&[0, 0, 0, 0], &[b, h, len, end]);
                    let mask = ops::logical_and(&keep, &causal).reshape(&[b * h, 1, len, end]);
                    query.sdpa_with_mask(&keys, &values, scale, Some(&mask))
                }
            };
            out.push(y.reshape(&[b, h * groups, len, d]));
            i += len;
        }
        ops::concatenate_owned_axis(&out, 2)
    }

    pub(super) fn forward(
        &mut self,
        a: &mut GqaAttention,
        x: &Array,
        mut cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let offset = cache.as_ref().map_or(0, |(c, i)| c.rope_offset_for(*i));
        if let Some((c, _)) = &cache
            && (c.config().num_layers <= self.slot
                || c.rope_offset_for(self.slot) != offset
                || c.config().mode != pmetal_cache::kv_cache::CacheMode::Standard)
        {
            return Err(Exception::custom(
                "MiniMax sparse attention requires aligned dense attention and index cache slots",
            ));
        }
        let pos = RopePositions::resolve(positions, offset);
        let (b, l) = (x.dim(0), x.dim(1));
        let mut ik = project(
            &mut self.index_k_proj,
            &self.index_k_norm,
            x,
            1,
            self.dim,
            pos,
            &a.rotary,
        )?;
        if let Some((c, _)) = cache.as_mut() {
            let pad = ops::zeros(&[b, 1, l, 1], ik.dtype());
            let (keys, values) = c.update_and_fetch(self.slot, &ik, &pad)?;
            ik = keys.depends_on(&values);
        }
        let q = project(
            &mut a.q_proj,
            a.q_norm
                .as_ref()
                .ok_or_else(|| Exception::custom("missing query norm"))?,
            x,
            a.n_heads,
            a.head_dim,
            pos,
            &a.rotary,
        )?;
        let k = project(
            &mut a.k_proj,
            a.k_norm
                .as_ref()
                .ok_or_else(|| Exception::custom("missing key norm"))?,
            x,
            self.heads,
            a.head_dim,
            pos,
            &a.rotary,
        )?;
        let v = Module::forward(&mut a.v_proj, x)?
            .reshape(&[b, l, self.heads, a.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let (k, v) = if let Some((c, i)) = cache {
            c.update_and_fetch(i, &k, &v)?
        } else {
            (k, v)
        };
        let y = if k.dim(2) <= self.budget * self.block {
            // Still materialize index keys for subsequent generation steps.
            q.sdpa(&k, &v, a.scale, if l == 1 { "" } else { "causal" })
                .depends_on(&ik)
        } else {
            let iq = project(
                &mut self.index_q_proj,
                &self.index_q_norm,
                x,
                self.heads,
                self.dim,
                pos,
                &a.rotary,
            )?;
            self.attend(&q, &k, &v, &iq, &ik, a.scale)
        };
        Module::forward(
            &mut a.o_proj,
            &y.transpose_axes(&[0, 2, 1, 3]).reshape(&[b, l, -1]),
        )
    }
}
