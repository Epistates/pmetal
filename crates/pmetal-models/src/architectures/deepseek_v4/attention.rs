//! DeepSeek-V4 & DeepSeek-V4.1 Flash hybrid attention layer.
//!
//! Dispatches per layer via [`DeepSeekV4LayerKind`]:
//! - `sliding_attention`: sliding-window causal attention with shared `K=V` MQA
//!   or GQA, partial interleaved RoPE, and optional low-rank Q/O projections.
//! - `compressed_sparse_attention` / `mla_sparse`: pooled KV compression
//!   (`pool_size`) or latent MLA (`kv_lora_rank`) paired with
//!   [`crate::architectures::deepseek::DeepseekSparseIndexer`].
//! - `heavily_compressed_attention`: coarse pooled KV (`heavy_pool_size`).
//! - `full_attention` / `mla`: full MLA (with absorbed single-token decode) or
//!   full shared-KV MQA / GQA.
//!
//! Also supports cross-layer compressed KV & index sharing
//! (`kv_shared_source_layer`): follower layers read the donor layer's cached
//! latent KV and sparse-indexer mask/keys directly without re-projecting or
//! duplicating cache slots.

use pmetal_cache::kv_cache::KVCache;
use pmetal_native_models::deepseek_native::{ScoringFunc, TopkMethod};
use pmetal_runtime::compat::{Array, Dtype, Exception, nn, ops};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{
    AttentionMaskType, FusedAttentionConfig, create_sliding_window_mask, fused_sdpa,
    rope::{RopePositions, rope_embedding},
};
use pmetal_runtime::rope::RotaryEmbedding;

use crate::architectures::deepseek::{DeepSeekConfig, DeepseekSparseIndexer};

use super::config::{DeepSeekV4Config, DeepSeekV4LayerKind};

/// Output of running a layer's attention block, exposing KV and optional
/// sparse-indexer mask so subsequent shared-KV followers can reuse them
/// directly during uncached prefill without recomputing or duplicating state.
#[derive(Debug, Clone)]
pub struct AttentionOutputs {
    pub hidden: Array,
    /// `(k, v)` written by a donor layer (`(k_pe, c_kv)` for MLA).
    pub produced_kv: Option<(Array, Array)>,
    /// Additive sparse mask produced by a donor layer's indexer.
    pub produced_sparse_mask: Option<Array>,
}

/// Build a proxy [`DeepSeekConfig`] so we can reuse [`DeepseekSparseIndexer`]
/// directly without duplicating its projection or masking logic.
fn proxy_deepseek_config(config: &DeepSeekV4Config) -> DeepSeekConfig {
    DeepSeekConfig {
        model_type: config.model_type.clone(),
        vocab_size: config.vocab_size,
        hidden_size: config.hidden_size,
        intermediate_size: config.intermediate_size,
        moe_intermediate_size: config.moe_intermediate_size,
        num_hidden_layers: config.num_hidden_layers,
        num_attention_heads: config.num_attention_heads,
        num_key_value_heads: Some(config.num_kv_heads()),
        n_shared_experts: config.n_shared_experts,
        n_routed_experts: config.n_routed_experts,
        routed_scaling_factor: config.routed_scaling_factor,
        kv_lora_rank: config.kv_lora_rank,
        q_lora_rank: config.q_lora_rank,
        qk_rope_head_dim: config.qk_rope_head_dim,
        v_head_dim: config.v_head_dim,
        qk_nope_head_dim: config.qk_nope_head_dim,
        topk_method: Some(config.topk_method),
        scoring_func: Some(
            config
                .scoring_func
                .as_native()
                .unwrap_or(ScoringFunc::Sigmoid),
        ),
        norm_topk_prob: config.norm_topk_prob,
        n_group: config.n_group,
        topk_group: config.topk_group,
        num_experts_per_tok: config.num_experts_per_tok,
        moe_layer_freq: config.moe_layer_freq,
        first_k_dense_replace: config.first_k_dense_replace,
        max_position_embeddings: config.max_position_embeddings,
        rms_norm_eps: config.rms_norm_eps,
        rope_theta: config.rope_theta,
        rope_scaling: config.rope_scaling.clone(),
        attention_bias: config.attention_bias,
        tie_word_embeddings: config.tie_word_embeddings,
        thinking_mode: false,
        max_thinking_tokens: None,
        thinking_start_token_id: None,
        thinking_end_token_id: None,
        use_mtp: config.use_mtp,
        num_nextn_predict_layers: config.num_nextn_predict_layers,
        mtp_hidden_size: config.mtp_hidden_size.unwrap_or(config.hidden_size),
        mtp_loss_weight: config.mtp_loss_weight,
        index_topk: config.index_topk,
        index_n_heads: config.index_n_heads,
        index_head_dim: config.index_head_dim,
    }
}

/// DeepSeek-V4 / V4.1 attention supporting shared-KV MQA, GQA, MLA, sliding
/// windows, pooled KV compression, sparse indexing, and cross-layer sharing.
#[derive(Debug, Clone)]
pub struct DeepSeekV4Attention {
    pub layer_id: usize,
    pub num_layers: usize,
    pub kind: DeepSeekV4LayerKind,
    pub use_mla: bool,
    pub shared_kv_mqa: bool,
    pub kv_shared_source_layer: Option<usize>,
    pub share_index_with_kv: bool,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub q_head_dim: i32,
    pub qk_nope_head_dim: i32,
    pub qk_rope_head_dim: i32,
    pub v_head_dim: i32,
    pub kv_lora_rank: i32,
    pub pool_size: i32,
    pub sliding_window: Option<i32>,
    pub scale: f32,

    // Query projections (direct or low-rank q_a -> norm -> q_b)
    pub q_proj: Option<nn::Linear>,
    pub q_a_proj: Option<nn::Linear>,
    pub q_a_layernorm: Option<nn::RmsNorm>,
    pub q_b_proj: Option<nn::Linear>,

    // KV projections (None on shared-KV followers)
    /// MLA latent projection `[hidden -> kv_lora_rank + qk_rope_head_dim]`.
    pub kv_a_proj_with_mqa: Option<nn::Linear>,
    pub kv_a_layernorm: Option<nn::RmsNorm>,
    /// MLA expansion projection `[kv_lora_rank -> n_heads * (qk_nope + v)]`.
    pub kv_b_proj: Option<nn::Linear>,
    /// Shared `K=V` MQA projection `[hidden -> head_dim]`.
    pub kv_proj: Option<nn::Linear>,
    /// Standard GQA key/value projections.
    pub k_proj: Option<nn::Linear>,
    pub v_proj: Option<nn::Linear>,

    // Optional Q/K RMS norms (non-MLA)
    pub q_norm: Option<nn::RmsNorm>,
    pub k_norm: Option<nn::RmsNorm>,

    // Output projection (direct or low-rank o_a -> o_b)
    pub o_proj: Option<nn::Linear>,
    pub o_a_proj: Option<nn::Linear>,
    pub o_b_proj: Option<nn::Linear>,

    // Sparse indexer (reused from `crate::architectures::deepseek`)
    pub indexer: Option<DeepseekSparseIndexer>,

    rotary: Option<RotaryEmbedding>,
}

impl_module_params!(
    DeepSeekV4Attention;
    q_proj, q_a_proj, q_a_layernorm, q_b_proj,
    kv_a_proj_with_mqa, kv_a_layernorm, kv_b_proj,
    kv_proj, k_proj, v_proj,
    q_norm, k_norm,
    o_proj, o_a_proj, o_b_proj,
    indexer
);

impl DeepSeekV4Attention {
    pub fn new(config: &DeepSeekV4Config, layer_id: usize) -> Result<Self, Exception> {
        let kind = config.layer_kind(layer_id)?;
        let use_mla = config.layer_uses_mla(layer_id)?;
        let kv_shared_source_layer = config.kv_shared_source_layer(layer_id);
        let is_follower = kv_shared_source_layer.is_some();
        let share_index_with_kv = config.share_index_with_kv;
        let shared_kv_mqa = !use_mla && config.shared_kv_mqa;

        let hidden = config.hidden_size;
        let n_heads = config.num_attention_heads;
        let n_kv_heads = if use_mla || shared_kv_mqa {
            1
        } else {
            config.num_kv_heads()
        };
        let q_head_dim = config.q_head_dim();
        let rope_dim = config.qk_rope_head_dim.min(q_head_dim);
        let nope_dim = q_head_dim - rope_dim;
        let v_head_dim = if use_mla {
            config.v_head_dim
        } else {
            q_head_dim
        };
        let pool_size = match kind {
            DeepSeekV4LayerKind::CompressedSparseAttention => config.pool_size.max(1),
            DeepSeekV4LayerKind::HeavilyCompressedAttention => config.heavy_pool_size.max(1),
            _ => 1,
        };
        let sliding_window = kind.is_sliding().then_some(config.sliding_window).flatten();

        let rotary = if rope_dim > 0 {
            Some(config.rotary_with_dims(rope_dim, true)?)
        } else {
            None
        };
        let scale = (q_head_dim as f32).powf(-0.5)
            * rotary
                .as_ref()
                .map_or(1.0, |r| r.rotary().scaling.mla_softmax_mscale() as f32);

        let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) = if let Some(q_rank) = config.q_lora_rank {
            (
                None,
                Some(
                    nn::LinearBuilder::new(hidden, q_rank)
                        .bias(config.attention_bias)
                        .build()?,
                ),
                Some(
                    nn::RmsNormBuilder::new(q_rank)
                        .eps(config.rms_norm_eps)
                        .build()?,
                ),
                Some(
                    nn::LinearBuilder::new(q_rank, n_heads * q_head_dim)
                        .bias(false)
                        .build()?,
                ),
            )
        } else {
            (
                Some(
                    nn::LinearBuilder::new(hidden, n_heads * q_head_dim)
                        .bias(config.attention_bias)
                        .build()?,
                ),
                None,
                None,
                None,
            )
        };

        // Shared-KV followers skip building KV projection weights entirely
        // (except MLA `kv_b_proj`, which expands shared latent `c_kv` into this
        // layer's own head space).
        let (kv_a_proj_with_mqa, kv_a_layernorm, kv_b_proj, kv_proj, k_proj, v_proj) = if use_mla {
            let kv_b = Some(
                nn::LinearBuilder::new(config.kv_lora_rank, n_heads * (nope_dim + v_head_dim))
                    .bias(false)
                    .build()?,
            );
            if is_follower {
                (None, None, kv_b, None, None, None)
            } else {
                (
                    Some(
                        nn::LinearBuilder::new(hidden, config.kv_lora_rank + rope_dim)
                            .bias(config.attention_bias)
                            .build()?,
                    ),
                    Some(
                        nn::RmsNormBuilder::new(config.kv_lora_rank)
                            .eps(config.rms_norm_eps)
                            .build()?,
                    ),
                    kv_b,
                    None,
                    None,
                    None,
                )
            }
        } else if is_follower {
            (None, None, None, None, None, None)
        } else if shared_kv_mqa {
            (
                None,
                None,
                None,
                Some(
                    nn::LinearBuilder::new(hidden, q_head_dim)
                        .bias(config.attention_bias)
                        .build()?,
                ),
                None,
                None,
            )
        } else {
            (
                None,
                None,
                None,
                None,
                Some(
                    nn::LinearBuilder::new(hidden, n_kv_heads * q_head_dim)
                        .bias(config.attention_bias)
                        .build()?,
                ),
                Some(
                    nn::LinearBuilder::new(hidden, n_kv_heads * v_head_dim)
                        .bias(config.attention_bias)
                        .build()?,
                ),
            )
        };

        let (q_norm, k_norm) = if !use_mla && config.use_qk_norm {
            (
                Some(
                    nn::RmsNormBuilder::new(q_head_dim)
                        .eps(config.rms_norm_eps)
                        .build()?,
                ),
                (!is_follower)
                    .then(|| {
                        nn::RmsNormBuilder::new(q_head_dim)
                            .eps(config.rms_norm_eps)
                            .build()
                    })
                    .transpose()?,
            )
        } else {
            (None, None)
        };

        let attn_out_dim = n_heads * v_head_dim;
        let (o_proj, o_a_proj, o_b_proj) = if let Some(o_rank) = config.o_lora_rank {
            (
                None,
                Some(
                    nn::LinearBuilder::new(attn_out_dim, o_rank)
                        .bias(false)
                        .build()?,
                ),
                Some(
                    nn::LinearBuilder::new(o_rank, hidden)
                        .bias(config.attention_bias)
                        .build()?,
                ),
            )
        } else {
            (
                Some(
                    nn::LinearBuilder::new(attn_out_dim, hidden)
                        .bias(config.attention_bias)
                        .build()?,
                ),
                None,
                None,
            )
        };

        let wants_indexer = kind.uses_sparse_indexer() && !(is_follower && share_index_with_kv);
        let indexer = if wants_indexer && let Some(topk) = config.index_topk {
            let proxy = proxy_deepseek_config(config);
            Some(DeepseekSparseIndexer::new(&proxy, topk)?)
        } else {
            None
        };

        Ok(Self {
            layer_id,
            num_layers: config.num_hidden_layers.max(0) as usize,
            kind,
            use_mla,
            shared_kv_mqa,
            kv_shared_source_layer,
            share_index_with_kv,
            n_heads,
            n_kv_heads,
            q_head_dim,
            qk_nope_head_dim: nope_dim,
            qk_rope_head_dim: rope_dim,
            v_head_dim,
            kv_lora_rank: config.kv_lora_rank,
            pool_size,
            sliding_window,
            scale,
            q_proj,
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            kv_proj,
            k_proj,
            v_proj,
            q_norm,
            k_norm,
            o_proj,
            o_a_proj,
            o_b_proj,
            indexer,
            rotary,
        })
    }

    /// Lightweight placeholder constructor for checkpoint loading.
    pub fn new_for_loading(config: &DeepSeekV4Config, layer_id: usize) -> Result<Self, Exception> {
        let kind = config.layer_kind(layer_id)?;
        let use_mla = config.layer_uses_mla(layer_id)?;
        let kv_shared_source_layer = config.kv_shared_source_layer(layer_id);
        let is_follower = kv_shared_source_layer.is_some();
        let share_index_with_kv = config.share_index_with_kv;
        let shared_kv_mqa = !use_mla && config.shared_kv_mqa;

        let n_heads = config.num_attention_heads;
        let n_kv_heads = if use_mla || shared_kv_mqa {
            1
        } else {
            config.num_kv_heads()
        };
        let q_head_dim = config.q_head_dim();
        let rope_dim = config.qk_rope_head_dim.min(q_head_dim);
        let nope_dim = q_head_dim - rope_dim;
        let v_head_dim = if use_mla {
            config.v_head_dim
        } else {
            q_head_dim
        };
        let pool_size = match kind {
            DeepSeekV4LayerKind::CompressedSparseAttention => config.pool_size.max(1),
            DeepSeekV4LayerKind::HeavilyCompressedAttention => config.heavy_pool_size.max(1),
            _ => 1,
        };
        let sliding_window = kind.is_sliding().then_some(config.sliding_window).flatten();
        let rotary = if rope_dim > 0 {
            Some(config.rotary_with_dims(rope_dim, true)?)
        } else {
            None
        };
        let scale = (q_head_dim as f32).powf(-0.5)
            * rotary
                .as_ref()
                .map_or(1.0, |r| r.rotary().scaling.mla_softmax_mscale() as f32);

        let ph_lin = nn::Linear::placeholder;
        let ph_norm = || crate::common::placeholder_rms_norm(config.rms_norm_eps);

        let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) = if config.q_lora_rank.is_some() {
            (None, Some(ph_lin()), Some(ph_norm()), Some(ph_lin()))
        } else {
            (Some(ph_lin()), None, None, None)
        };
        let (kv_a_proj_with_mqa, kv_a_layernorm, kv_b_proj, kv_proj, k_proj, v_proj) = if use_mla {
            if is_follower {
                (None, None, Some(ph_lin()), None, None, None)
            } else {
                (
                    Some(ph_lin()),
                    Some(ph_norm()),
                    Some(ph_lin()),
                    None,
                    None,
                    None,
                )
            }
        } else if is_follower {
            (None, None, None, None, None, None)
        } else if shared_kv_mqa {
            (None, None, None, Some(ph_lin()), None, None)
        } else {
            (None, None, None, None, Some(ph_lin()), Some(ph_lin()))
        };
        let (q_norm, k_norm) = if !use_mla && config.use_qk_norm {
            (Some(ph_norm()), (!is_follower).then(ph_norm))
        } else {
            (None, None)
        };
        let (o_proj, o_a_proj, o_b_proj) = if config.o_lora_rank.is_some() {
            (None, Some(ph_lin()), Some(ph_lin()))
        } else {
            (Some(ph_lin()), None, None)
        };
        let wants_indexer = kind.uses_sparse_indexer() && !(is_follower && share_index_with_kv);
        let indexer = if wants_indexer && let Some(topk) = config.index_topk {
            let proxy = proxy_deepseek_config(config);
            Some(DeepseekSparseIndexer::new(&proxy, topk)?)
        } else {
            None
        };

        Ok(Self {
            layer_id,
            num_layers: config.num_hidden_layers.max(0) as usize,
            kind,
            use_mla,
            shared_kv_mqa,
            kv_shared_source_layer,
            share_index_with_kv,
            n_heads,
            n_kv_heads,
            q_head_dim,
            qk_nope_head_dim: nope_dim,
            qk_rope_head_dim: rope_dim,
            v_head_dim,
            kv_lora_rank: config.kv_lora_rank,
            pool_size,
            sliding_window,
            scale,
            q_proj,
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            kv_proj,
            k_proj,
            v_proj,
            q_norm,
            k_norm,
            o_proj,
            o_a_proj,
            o_b_proj,
            indexer,
            rotary,
        })
    }

    pub fn indexer_slot(&self) -> usize {
        self.num_layers + self.layer_id
    }

    fn apply_partial_rope(&self, x: &Array, positions: RopePositions<'_>) -> Array {
        let Some(ref rotary) = self.rotary else {
            return x.clone();
        };
        if self.qk_rope_head_dim <= 0 {
            return x.clone();
        }
        if self.qk_nope_head_dim <= 0 {
            return rope_embedding(x, positions, rotary);
        }
        let parts = ops::split_sections(x, &[self.qk_nope_head_dim], -1);
        let pe = rope_embedding(&parts[1], positions, rotary);
        ops::concatenate_axis(&[&parts[0], &pe], -1)
    }

    fn project_q_and_source(&self, x: &Array) -> Result<(Array, Array), Exception> {
        if let (Some(qa), Some(qa_norm), Some(qb)) =
            (&self.q_a_proj, &self.q_a_layernorm, &self.q_b_proj)
        {
            let q_latent = qa_norm.forward(&qa.forward(x));
            let q = qb.forward(&q_latent);
            Ok((q, q_latent))
        } else if let Some(qp) = &self.q_proj {
            Ok((qp.forward(x), x.clone()))
        } else {
            Err(Exception::custom("deepseek_v4: missing query projection"))
        }
    }

    fn project_o(&self, attn_out: &Array) -> Result<Array, Exception> {
        if let (Some(oa), Some(ob)) = (&self.o_a_proj, &self.o_b_proj) {
            Ok(ob.forward(&oa.forward(attn_out)))
        } else if let Some(op) = &self.o_proj {
            Ok(op.forward(attn_out))
        } else {
            Err(Exception::custom("deepseek_v4: missing output projection"))
        }
    }

    /// Forward pass returning attention output plus any donor KV / sparse mask
    /// for downstream cross-layer sharing.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        shared_kv: Option<(&Array, &Array)>,
        shared_sparse_mask: Option<&Array>,
    ) -> Result<AttentionOutputs, Exception> {
        if self.use_mla {
            self.forward_mla(x, mask, cache, positions, shared_kv, shared_sparse_mask)
        } else {
            self.forward_standard(x, mask, cache, positions, shared_kv, shared_sparse_mask)
        }
    }

    fn resolve_rope_offset(&self, cache: Option<&KVCache>, seq_len: i32) -> (i32, Option<usize>) {
        if let Some(donor) = self.kv_shared_source_layer {
            // Donor has already appended this chunk's `seq_len` tokens.
            let off = cache.map_or(0, |c| (c.rope_offset_for(donor) - seq_len).max(0));
            (off, Some(donor))
        } else {
            let off = cache.map_or(0, |c| c.rope_offset_for(self.layer_id));
            (off, None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn select_sparse_mask(
        &self,
        x: &Array,
        q_source: &Array,
        prev_offset: i32,
        rope_positions: RopePositions<'_>,
        cache: Option<&mut KVCache>,
        shared_sparse_mask: Option<&Array>,
    ) -> Result<Option<Array>, Exception> {
        if let Some(donor) = self.kv_shared_source_layer
            && self.share_index_with_kv
        {
            if let Some(m) = shared_sparse_mask {
                return Ok(Some(m.clone()));
            }
            // If no explicit mask was supplied, still allow no sparse mask when
            // sequence length <= topk.
            let _ = donor;
            return Ok(None);
        }
        let Some(ref indexer) = self.indexer else {
            return Ok(None);
        };
        let slot = self.indexer_slot();
        if let Some(donor) = self.kv_shared_source_layer {
            // Follower with its own indexer queries the donor's cached keys
            // without duplicating or mutating the donor's slot.
            let donor_slot = self.num_layers + donor;
            if let Some(c) = cache
                && let Some((donor_k, _)) = c.get(donor_slot)
            {
                return select_mask_from_keys(
                    indexer,
                    x,
                    q_source,
                    &donor_k,
                    prev_offset,
                    rope_positions,
                    self.rotary.as_ref(),
                );
            }
            return indexer.select_mask(x, q_source, prev_offset, rope_positions, None);
        }
        indexer.select_mask(
            x,
            q_source,
            prev_offset,
            rope_positions,
            cache.map(|c| (c, slot)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_mla(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        mut cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        shared_kv: Option<(&Array, &Array)>,
        shared_sparse_mask: Option<&Array>,
    ) -> Result<AttentionOutputs, Exception> {
        let batch = x.dim(0);
        let seq_len = x.dim(1);
        let n_heads = self.n_heads;
        let nope_dim = self.qk_nope_head_dim;
        let rope_dim = self.qk_rope_head_dim;
        let v_dim = self.v_head_dim;
        let lora_rank = self.kv_lora_rank;

        let (prev_offset, donor_opt) = self.resolve_rope_offset(cache.as_deref(), seq_len);
        let rope_positions = RopePositions::resolve(positions, prev_offset);

        let (q_raw, q_source) = self.project_q_and_source(x)?;
        let q = q_raw
            .reshape(&[batch, seq_len, n_heads, self.q_head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let (q_nope, q_pe) = if rope_dim > 0 {
            let parts = ops::split_sections(&q, &[nope_dim], -1);
            let rotary = self
                .rotary
                .as_ref()
                .ok_or_else(|| Exception::custom("deepseek_v4: missing MLA rotary embedding"))?;
            (
                parts[0].clone(),
                rope_embedding(&parts[1], rope_positions, rotary),
            )
        } else {
            (
                q,
                ops::zeros_dtype(&[batch, n_heads, seq_len, 0], x.dtype()),
            )
        };

        let (all_k_pe, all_c_kv, produced_kv) = if let Some(donor) = donor_opt {
            if let Some(c) = cache.as_deref() {
                let (k_pe, c_kv) = c.get(donor).ok_or_else(|| {
                    Exception::custom(format!(
                        "deepseek_v4 layer {} missing donor layer {donor} MLA cache",
                        self.layer_id
                    ))
                })?;
                (k_pe, c_kv, None)
            } else if let Some((k_pe, c_kv)) = shared_kv {
                (k_pe.clone(), c_kv.clone(), None)
            } else {
                return Err(Exception::custom(format!(
                    "deepseek_v4 layer {} missing shared MLA KV from donor {donor}",
                    self.layer_id
                )));
            }
        } else {
            let kv_a = self
                .kv_a_proj_with_mqa
                .as_ref()
                .ok_or_else(|| Exception::custom("deepseek_v4: missing kv_a_proj_with_mqa"))?
                .forward(x);
            let kv_norm = self
                .kv_a_layernorm
                .as_ref()
                .ok_or_else(|| Exception::custom("deepseek_v4: missing kv_a_layernorm"))?;
            let kv_parts = ops::split_sections(&kv_a, &[lora_rank], -1);
            let c_kv = kv_norm
                .forward(&kv_parts[0])
                .reshape(&[batch, 1, seq_len, lora_rank]);
            let k_pe = if rope_dim > 0 {
                let rotary = self.rotary.as_ref().ok_or_else(|| {
                    Exception::custom("deepseek_v4: missing MLA rotary embedding")
                })?;
                let raw_pe = kv_parts[1]
                    .reshape(&[batch, seq_len, 1, rope_dim])
                    .transpose_axes(&[0, 2, 1, 3]);
                rope_embedding(&raw_pe, rope_positions, rotary)
            } else {
                ops::zeros_dtype(&[batch, 1, seq_len, 0], x.dtype())
            };
            let (all_k, all_v) = if let Some(c) = cache.as_deref_mut() {
                c.update_and_fetch(self.layer_id, &k_pe, &c_kv)?
            } else {
                (k_pe, c_kv)
            };
            (all_k.clone(), all_v.clone(), Some((all_k, all_v)))
        };

        let sparse_mask = self.select_sparse_mask(
            x,
            &q_source,
            prev_offset,
            rope_positions,
            cache,
            shared_sparse_mask,
        )?;
        let produced_sparse_mask = if donor_opt.is_none() {
            sparse_mask.clone()
        } else {
            None
        };

        let combined_mask = combine_additive_masks(mask, sparse_mask.as_ref());
        let total_len = all_c_kv.dim(2);

        let kv_b_proj = self
            .kv_b_proj
            .as_ref()
            .ok_or_else(|| Exception::custom("deepseek_v4: missing kv_b_proj"))?;
        let can_absorb = seq_len == 1 && kv_b_proj.adapter.is_none() && rope_dim > 0;

        let attn_out = if can_absorb {
            let kv_b_raw =
                if kv_b_proj.quant.is_some() || kv_b_proj.weight.value.dtype() == Dtype::Uint8 {
                    kv_b_proj.dense_weight()
                } else {
                    kv_b_proj.weight.value.clone()
                };
            let kv_b_w = kv_b_raw.as_dtype(q_nope.dtype().as_i32()).reshape(&[
                n_heads,
                nope_dim + v_dim,
                lora_rank,
            ]);
            let w_parts = ops::split_sections(&kv_b_w, &[nope_dim], 1);
            let w_uk = &w_parts[0]; // [H, nope, lora]
            let w_uv = &w_parts[1]; // [H, v_dim, lora]

            let q_nope_latent = q_nope.matmul(w_uk); // [B, H, 1, lora]
            let scale_arr = pmetal_runtime::decode::scalar_f32_like(self.scale, &q_pe);
            let pe_scores = q_pe
                .multiply(&scale_arr)
                .matmul(&all_k_pe.transpose_axes(&[0, 1, 3, 2])); // [B, H, 1, T]
            let bias = match combined_mask.as_ref() {
                Some(m) => pe_scores.add(&m.as_dtype(pe_scores.dtype().as_i32())),
                None => pe_scores,
            };
            let out_latent =
                q_nope_latent.sdpa_with_mask(&all_c_kv, &all_c_kv, self.scale, Some(&bias));
            out_latent.matmul(&w_uv.transpose_axes(&[0, 2, 1]))
        } else {
            let c_kv_3d = all_c_kv.squeeze_axes(&[1]); // [B, T, lora]
            let kv = kv_b_proj
                .forward(&c_kv_3d)
                .reshape(&[batch, total_len, n_heads, nope_dim + v_dim])
                .transpose_axes(&[0, 2, 1, 3]);
            let kv_split = ops::split_sections(&kv, &[nope_dim], -1);
            let k_nope = &kv_split[0];
            let values = &kv_split[1];
            let keys = if rope_dim > 0 {
                let k_pe_rep = ops::broadcast_to(&all_k_pe, &[batch, n_heads, total_len, rope_dim]);
                ops::concatenate_axis(&[k_nope, &k_pe_rep], -1)
            } else {
                k_nope.clone()
            };
            let queries = if rope_dim > 0 {
                ops::concatenate_axis(&[&q_nope, &q_pe], -1)
            } else {
                q_nope
            };
            let attn_config = FusedAttentionConfig::new(n_heads, n_heads, self.q_head_dim)
                .with_scale(self.scale)
                .with_mask_type(if combined_mask.is_some() {
                    AttentionMaskType::None
                } else {
                    AttentionMaskType::Causal
                });
            fused_sdpa(
                &queries,
                &keys,
                values,
                &attn_config,
                combined_mask.as_ref(),
            )?
        };

        let hidden = self.project_o(
            &attn_out
                .transpose_axes(&[0, 2, 1, 3])
                .reshape(&[batch, seq_len, -1]),
        )?;
        Ok(AttentionOutputs {
            hidden,
            produced_kv,
            produced_sparse_mask,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_standard(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        mut cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        shared_kv: Option<(&Array, &Array)>,
        shared_sparse_mask: Option<&Array>,
    ) -> Result<AttentionOutputs, Exception> {
        let batch = x.dim(0);
        let seq_len = x.dim(1);

        let (prev_offset, donor_opt) = self.resolve_rope_offset(cache.as_deref(), seq_len);
        let rope_positions = RopePositions::resolve(positions, prev_offset);

        let (q_raw, q_source) = self.project_q_and_source(x)?;
        let mut queries = q_raw
            .reshape(&[batch, seq_len, self.n_heads, self.q_head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        if let Some(ref qn) = self.q_norm {
            queries = qn.forward(&queries);
        }
        queries = self.apply_partial_rope(&queries, rope_positions);

        let (all_k, all_v, produced_kv) = if let Some(donor) = donor_opt {
            if let Some(c) = cache.as_deref() {
                let (k, v) = c.get(donor).ok_or_else(|| {
                    Exception::custom(format!(
                        "deepseek_v4 layer {} missing donor layer {donor} KV cache",
                        self.layer_id
                    ))
                })?;
                (k, v, None)
            } else if let Some((k, v)) = shared_kv {
                (k.clone(), v.clone(), None)
            } else {
                return Err(Exception::custom(format!(
                    "deepseek_v4 layer {} missing shared KV from donor {donor}",
                    self.layer_id
                )));
            }
        } else {
            let (mut keys, values) = if self.shared_kv_mqa {
                let kv_raw = self
                    .kv_proj
                    .as_ref()
                    .ok_or_else(|| Exception::custom("deepseek_v4: missing shared kv_proj"))?
                    .forward(x)
                    .reshape(&[batch, seq_len, 1, self.q_head_dim])
                    .transpose_axes(&[0, 2, 1, 3]);
                // Shared K=V MQA: values reuse the unrotated projection; keys apply RoPE.
                (kv_raw.clone(), kv_raw)
            } else {
                let k = self
                    .k_proj
                    .as_ref()
                    .ok_or_else(|| Exception::custom("deepseek_v4: missing k_proj"))?
                    .forward(x)
                    .reshape(&[batch, seq_len, self.n_kv_heads, self.q_head_dim])
                    .transpose_axes(&[0, 2, 1, 3]);
                let v = self
                    .v_proj
                    .as_ref()
                    .ok_or_else(|| Exception::custom("deepseek_v4: missing v_proj"))?
                    .forward(x)
                    .reshape(&[batch, seq_len, self.n_kv_heads, self.v_head_dim])
                    .transpose_axes(&[0, 2, 1, 3]);
                (k, v)
            };
            if let Some(ref kn) = self.k_norm {
                keys = kn.forward(&keys);
            }
            keys = self.apply_partial_rope(&keys, rope_positions);
            let (k_cat, v_cat) = if let Some(c) = cache.as_deref_mut() {
                c.update_and_fetch(self.layer_id, &keys, &values)?
            } else {
                (keys, values)
            };
            (k_cat.clone(), v_cat.clone(), Some((k_cat, v_cat)))
        };

        let sparse_mask = self.select_sparse_mask(
            x,
            &q_source,
            prev_offset,
            rope_positions,
            cache,
            shared_sparse_mask,
        )?;
        let produced_sparse_mask = if donor_opt.is_none() {
            sparse_mask.clone()
        } else {
            None
        };

        let total_len = all_k.dim(2);

        // Apply causal block pooling for CSA / HCA when `pool_size > 1`.
        let (eff_k, eff_v, pool_mask, mask_type) =
            if self.kind.is_pooled() && self.pool_size > 1 && total_len >= self.pool_size {
                let (pk, pv, pm) = causal_pool_kv(
                    &all_k,
                    &all_v,
                    self.pool_size,
                    seq_len,
                    prev_offset,
                    total_len,
                    sparse_mask.as_ref(),
                )?;
                (pk, pv, pm, AttentionMaskType::None)
            } else {
                let sliding_mask = if let Some(window) = self.sliding_window
                    && window > 0
                    && total_len > window
                {
                    Some(create_sliding_window_mask(seq_len, total_len, window)?)
                } else {
                    None
                };
                let combined = combine_additive_masks(
                    combine_additive_masks(mask, sliding_mask.as_ref()).as_ref(),
                    sparse_mask.as_ref(),
                );
                let mt = if combined.is_some() {
                    AttentionMaskType::None
                } else {
                    AttentionMaskType::Causal
                };
                (all_k, all_v, combined, mt)
            };

        let attn_config = FusedAttentionConfig::new(self.n_heads, self.n_kv_heads, self.q_head_dim)
            .with_scale(self.scale)
            .with_mask_type(mask_type);
        let attn_out = fused_sdpa(&queries, &eff_k, &eff_v, &attn_config, pool_mask.as_ref())?;
        let hidden = self.project_o(
            &attn_out
                .transpose_axes(&[0, 2, 1, 3])
                .reshape(&[batch, seq_len, -1]),
        )?;
        Ok(AttentionOutputs {
            hidden,
            produced_kv,
            produced_sparse_mask,
        })
    }
}

/// Combine two optional additive masks (`0` = keep, `-inf` = mask).
fn combine_additive_masks(a: Option<&Array>, b: Option<&Array>) -> Option<Array> {
    match (a, b) {
        (Some(ma), Some(mb)) => Some(ma.add(&mb.as_dtype(ma.dtype().as_i32()))),
        (Some(ma), None) => Some(ma.clone()),
        (None, Some(mb)) => Some(mb.clone()),
        (None, None) => None,
    }
}

/// Causal block-pooled KV compression with exact prefill-vs-decode parity.
///
/// For any query at absolute position `q_pos`:
/// - Completed blocks `b` (`(b + 1) * P - 1 <= q_pos`) are represented by the
///   mean-pooled KV of block `b`.
/// - The open partial block tokens `t` (`((q_pos + 1) / P) * P <= t <= q_pos`)
///   remain uncompressed.
///
/// On single-token decode (`seq_len == 1`), only the `n_blocks` pooled entries
/// plus the `total_len % P` tail tokens are materialized.
fn causal_pool_kv(
    all_k: &Array,
    all_v: &Array,
    pool_size: i32,
    seq_len: i32,
    prev_offset: i32,
    total_len: i32,
    sparse_mask: Option<&Array>,
) -> Result<(Array, Array, Option<Array>), Exception> {
    let b = all_k.dim(0);
    let h_kv = all_k.dim(1);
    let k_dim = all_k.dim(3);
    let v_dim = all_v.dim(3);
    let p = pool_size;
    let n_blocks = total_len / p;
    let full_len = n_blocks * p;

    let k_full = ops::slice_axis(all_k, 2, 0, full_len);
    let v_full = ops::slice_axis(all_v, 2, 0, full_len);
    let k_pool = k_full
        .reshape(&[b, h_kv, n_blocks, p, k_dim])
        .mean_axis(3, false);
    let v_pool = v_full
        .reshape(&[b, h_kv, n_blocks, p, v_dim])
        .mean_axis(3, false);

    if seq_len == 1 {
        let tail_len = total_len - full_len;
        let (eff_k, eff_v) = if tail_len > 0 {
            let k_tail = ops::slice_axis(all_k, 2, full_len, total_len);
            let v_tail = ops::slice_axis(all_v, 2, full_len, total_len);
            (
                ops::concatenate_axis(&[&k_pool, &k_tail], 2),
                ops::concatenate_axis(&[&v_pool, &v_tail], 2),
            )
        } else {
            (k_pool, v_pool)
        };
        let eff_mask = sparse_mask.map(|sm| {
            let sm_full = ops::slice_axis(sm, 3, 0, full_len);
            let pool_sm = sm_full.reshape(&[b, 1, 1, n_blocks, p]).max_axis(4, false);
            if tail_len > 0 {
                let tail_sm = ops::slice_axis(sm, 3, full_len, total_len);
                ops::concatenate_axis(&[&pool_sm, &tail_sm], 3)
            } else {
                pool_sm
            }
        });
        return Ok((eff_k, eff_v, eff_mask));
    }

    let eff_k = ops::concatenate_axis(&[&k_pool, all_k], 2);
    let eff_v = ops::concatenate_axis(&[&v_pool, all_v], 2);

    // Build exact additive causal pooling mask `[1, 1, seq_len, n_blocks + total_len]`.
    let key_len = (n_blocks + total_len) as usize;
    let mut mask_vals = vec![f32::NEG_INFINITY; (seq_len as usize) * key_len];
    for qi in 0..seq_len as usize {
        let q_pos = prev_offset + qi as i32;
        let completed_blocks = (q_pos + 1) / p;
        let tail_start = completed_blocks * p;
        let row = qi * key_len;
        for blk in 0..completed_blocks.min(n_blocks) as usize {
            mask_vals[row + blk] = 0.0;
        }
        let t_end = (q_pos + 1).min(total_len);
        for t in tail_start..t_end {
            if t >= 0 {
                mask_vals[row + n_blocks as usize + t as usize] = 0.0;
            }
        }
    }
    let pool_mask = Array::from_f32_slice(&mask_vals, &[1, 1, seq_len, key_len as i32]);
    let eff_mask = match sparse_mask {
        Some(sm) => {
            let sm_full = ops::slice_axis(sm, 3, 0, full_len);
            let pool_sm = sm_full
                .reshape(&[b, 1, seq_len, n_blocks, p])
                .max_axis(4, false);
            let cat_sm = ops::concatenate_axis(&[&pool_sm, sm], 3);
            pool_mask.add(&cat_sm.as_dtype(Dtype::Float32.as_i32()))
        }
        None => pool_mask,
    };
    Ok((eff_k, eff_v, Some(eff_mask)))
}

/// Score follower queries against already-cached donor indexer keys `[B, 1, T, D]`
/// without writing to or duplicating the donor's cache slot.
fn select_mask_from_keys(
    indexer: &DeepseekSparseIndexer,
    x: &Array,
    q_source: &Array,
    donor_keys_4d: &Array,
    offset: i32,
    rope_positions: RopePositions<'_>,
    rotary: Option<&RotaryEmbedding>,
) -> Result<Option<Array>, Exception> {
    let b = x.dim(0);
    let l = x.dim(1);
    let total = donor_keys_4d.dim(2);
    if total <= indexer.topk {
        return Ok(None);
    }
    let all_k = donor_keys_4d
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[b, total, indexer.head_dim])
        .cast(Dtype::Float32);
    let q_raw = indexer
        .wq_b
        .forward(q_source)
        .reshape(&[b, l, indexer.n_heads, indexer.head_dim])
        .transpose_axes(&[0, 2, 1, 3]);
    let q_rot = if indexer.rope_dims > 0
        && let Some(rot) = rotary
    {
        let q_split = ops::split_sections(&q_raw, &[indexer.rope_dims], -1);
        let q_pe = rope_embedding(&q_split[0], rope_positions, rot);
        if q_split.len() > 1 {
            ops::concatenate_axis(&[&q_pe, &q_split[1]], -1)
        } else {
            q_pe
        }
    } else {
        q_raw
    }
    .cast(Dtype::Float32);
    let w = indexer
        .weights_proj
        .forward(x)
        .transpose_axes(&[0, 2, 1])
        .reshape(&[b, indexer.n_heads, l, 1])
        .cast(Dtype::Float32);
    let k_t = all_k
        .reshape(&[b, 1, total, indexer.head_dim])
        .transpose_axes(&[0, 1, 3, 2]);
    let scale = (indexer.head_dim as f32).sqrt().recip();
    let scores = ops::matmul(&q_rot, &k_t)
        .relu()
        .multiply(&w)
        .sum_axis(1, false)
        .multiply(&Array::from_f32(scale));

    let q_pos: Vec<i32> = (0..l).map(|i| offset + i).collect();
    let tok_ids = Array::from_i32_slice_shaped(&(0..total).collect::<Vec<_>>(), &[1, total]);
    let causal = tok_ids.less_equal(&Array::from_i32_slice_shaped(&q_pos, &[l, 1]));
    let neg_inf = Array::scalar_with_dtype(f32::NEG_INFINITY, Dtype::Float32.as_i32());
    let masked = ops::r#where(&causal, &scores, &neg_inf);
    let k_sel = indexer.topk.min(total);
    let order = ops::argpartition_axis(&masked.negative(), k_sel - 1, -1);
    let top = ops::slice_axis(&order, -1, 0, k_sel);
    let chosen = ops::put_along_axis(
        &Array::zeros_f32(&[b, l, total]),
        &top,
        &Array::ones_f32(&[b, l, k_sel]),
        -1,
    );
    let keep = ops::logical_and(&chosen.greater(&Array::from_f32(0.0)), &causal);
    let zero = Array::scalar_with_dtype(0.0, Dtype::Float32.as_i32());
    Ok(Some(
        ops::r#where(&keep, &zero, &neg_inf).reshape(&[b, 1, l, total]),
    ))
}

#[allow(dead_code)]
fn _assert_topk_method_used(_: TopkMethod) {}
