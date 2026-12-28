//! DeepSeek V2 / V3 (and R1) model architecture.
//!
//! Implements:
//! - Multi-Latent Attention (MLA): LoRA-style Q/K/V compression for 28x KV cache reduction
//! - Mixture of Experts (MoE) with shared experts and aux-free load balancing
//! - Multi-Token Prediction (MTP) for densified training signals
//! - Multi-token prediction lookahead modules
//! - DeepSeek-V3.2 / V4 / GLM-5 sparse-attention indexer (`index_topk`) via
//!   [`DeepseekSparseIndexer`] (`wq_b`, `wk`, `k_norm`, and `weights_proj`)

// ModuleParameters derive via impl_module_params!
use super::moonvit_vision::{MoonViTConfig, MoonViTProjector, MoonViTVisionModel, sanitize_moonvit_key};
use super::utils::LoadReport;
use crate::checkpointing::checkpointed_layer;
use crate::common::switch_mlp::SwitchMlp;
use crate::decoder_layer::{AttentionModule, DecoderLayer, MlpModule, std_pre_norm_forward};
use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{
    Array, Buffer, Dtype, Exception, ModuleParamMut, ModuleParamRef, ModuleParameters,
    VisitLinears, nn, ops,
};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_native_models::deepseek_native::{DeepseekRouting, ScoringFunc, TopkMethod};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{
    AttentionMaskType, FusedAttentionConfig, fused_sdpa,
    rope::{RopePositions, rope_embedding},
};
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

/// Result type for DeepSeek operations.
pub type Result<T, E = Exception> = std::result::Result<T, E>;

/// DeepSeek model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepSeekConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub moe_intermediate_size: i32,
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: Option<i32>,
    pub n_shared_experts: Option<i32>,
    pub n_routed_experts: Option<i32>,
    pub routed_scaling_factor: f32,
    pub kv_lora_rank: i32,
    pub q_lora_rank: Option<i32>,
    pub qk_rope_head_dim: i32,
    pub v_head_dim: i32,
    pub qk_nope_head_dim: i32,
    /// How the router picks experts. Absent: the model type's (V2 `greedy`,
    /// V3 `noaux_tc`).
    #[serde(default)]
    pub topk_method: Option<TopkMethod>,
    /// How the router scores them. Absent: the model type's (V2 `softmax`,
    /// V3 `sigmoid`).
    #[serde(default)]
    pub scoring_func: Option<ScoringFunc>,
    pub norm_topk_prob: bool,
    /// Expert groups of the group-limited methods; absent or `null` is 1.
    #[serde(default = "default_one", deserialize_with = "one_if_null")]
    pub n_group: i32,
    /// Groups those methods keep; absent or `null` is 1.
    #[serde(default = "default_one", deserialize_with = "one_if_null")]
    pub topk_group: i32,
    pub num_experts_per_tok: i32,
    pub moe_layer_freq: i32,
    pub first_k_dense_replace: i32,
    pub max_position_embeddings: i32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_scaling: Option<serde_json::Value>,
    pub attention_bias: bool,
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub thinking_mode: bool,
    #[serde(default)]
    pub max_thinking_tokens: Option<i32>,
    #[serde(default)]
    pub thinking_start_token_id: Option<i32>,
    #[serde(default)]
    pub thinking_end_token_id: Option<i32>,
    #[serde(default)]
    pub use_mtp: bool,
    #[serde(default = "default_num_nextn_predict_layers")]
    pub num_nextn_predict_layers: i32,
    #[serde(default = "default_hidden_size")]
    pub mtp_hidden_size: i32,
    #[serde(default = "default_mtp_loss_weight")]
    pub mtp_loss_weight: f32,
    /// DeepSeek-V3.2 / V4 / GLM-5 sparse attention top-k token budget.
    #[serde(default)]
    pub index_topk: Option<i32>,
    /// Number of sparse indexer heads (defaults to 64).
    #[serde(default)]
    pub index_n_heads: Option<i32>,
    /// Head dimension of the sparse indexer (defaults to 128).
    #[serde(default)]
    pub index_head_dim: Option<i32>,
}

impl DeepSeekConfig {
    /// Read both the original DeepSeek schema and Transformers' nested
    /// rotary parameters, used by GLM-5. Keep scaling metadata for YaRN.
    pub fn from_config_json(content: &str) -> Result<Self> {
        let root = crate::dispatcher::config_value(content)?;
        let mut value = if let Some(tc) = root.get("text_config").filter(|v| v.is_object()) {
            let mut inner = tc.clone();
            if let Some(obj) = inner.as_object_mut() {
                if let Some(tie) = root.get("tie_word_embeddings") {
                    obj.entry("tie_word_embeddings")
                        .or_insert_with(|| tie.clone());
                }
                if let Some(mt) = root.get("model_type") {
                    obj.entry("model_type").or_insert_with(|| mt.clone());
                }
            }
            inner
        } else {
            root
        };
        if let Some(params) = value
            .get("rope_parameters")
            .filter(|v| !v.is_null())
            .cloned()
        {
            let fields = params
                .as_object()
                .ok_or_else(|| Exception::custom("expected a rope_parameters object"))?;
            if let Some(theta) = fields.get("rope_theta") {
                let base = theta
                    .as_f64()
                    .filter(|x| x.is_finite() && *x > 0.0 && *x <= f32::MAX as f64)
                    .ok_or_else(|| Exception::custom("invalid rope_parameters.rope_theta"))?;
                if !value["rope_theta"].is_null() && value["rope_theta"].as_f64() != Some(base) {
                    return Err(Exception::custom("conflicting DeepSeek rotary bases"));
                }
                value["rope_theta"] = theta.clone();
            }
            if !value["rope_scaling"].is_null() && value["rope_scaling"] != params {
                return Err(Exception::custom(
                    "conflicting DeepSeek rotary scaling configurations",
                ));
            }
            value["rope_scaling"] = params;
        }
        serde_json::from_value(value).map_err(|e| Exception::custom(e.to_string()))
    }

    pub fn q_head_dim(&self) -> i32 {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// The rotary embedding of the `qk_rope_head_dim` channels, YaRN as
    /// `rope_scaling` gives it (frequencies and attention factor); an unknown
    /// `rope_type` is an error naming it. MLA pairs them interleaved
    /// (`traditional`).
    pub fn rotary(&self, traditional: bool) -> Result<RotaryEmbedding> {
        self.rotary_with_dims(self.qk_rope_head_dim, traditional)
    }

    pub(crate) fn rotary_with_dims(&self, dims: i32, traditional: bool) -> Result<RotaryEmbedding> {
        crate::common::rotary_embedding(
            "deepseek",
            dims,
            RopeConfig {
                rope_scaling: self.rope_scaling.as_ref(),
                rope_theta: Some(self.rope_theta as f64),
                max_position_embeddings: Some(self.max_position_embeddings as f64),
                ..RopeConfig::default()
            },
            1.0,
            traditional,
        )
    }
    /// The router's settings: the config's `topk_method`, `scoring_func`,
    /// `n_group`, `topk_group`, `num_experts_per_tok`, `routed_scaling_factor`
    /// and `norm_topk_prob`, with the model type's defaults filled in.
    pub fn routing(&self) -> DeepseekRouting {
        DeepseekRouting {
            scoring: self
                .scoring_func
                .unwrap_or_else(|| ScoringFunc::default_for(&self.model_type)),
            method: self
                .topk_method
                .unwrap_or_else(|| TopkMethod::default_for(&self.model_type)),
            n_group: self.n_group,
            topk_group: self.topk_group,
            top_k: self.num_experts_per_tok,
            routed_scaling_factor: self.routed_scaling_factor,
            norm_topk_prob: self.norm_topk_prob,
        }
    }
    pub fn is_moe_layer(&self, layer_id: i32) -> bool {
        if layer_id < self.first_k_dense_replace {
            return false;
        }
        layer_id % self.moe_layer_freq == 0
    }
}

impl Default for DeepSeekConfig {
    fn default() -> Self {
        Self {
            model_type: "deepseek_v3".to_string(),
            vocab_size: 102400,
            hidden_size: 4096,
            intermediate_size: 11008,
            moe_intermediate_size: 1407,
            num_hidden_layers: 30,
            num_attention_heads: 32,
            num_key_value_heads: Some(32),
            n_shared_experts: None,
            n_routed_experts: None,
            routed_scaling_factor: 1.0,
            kv_lora_rank: 512,
            q_lora_rank: Some(1536),
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            qk_nope_head_dim: 128,
            topk_method: None,
            scoring_func: None,
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
            num_experts_per_tok: 1,
            moe_layer_freq: 1,
            first_k_dense_replace: 0,
            max_position_embeddings: 2048,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: None,
            attention_bias: false,
            tie_word_embeddings: false,
            thinking_mode: false,
            max_thinking_tokens: None,
            thinking_start_token_id: None,
            thinking_end_token_id: None,
            use_mtp: false,
            num_nextn_predict_layers: 1,
            mtp_hidden_size: 4096,
            mtp_loss_weight: 0.3,
            index_topk: None,
            index_n_heads: None,
            index_head_dim: None,
        }
    }
}

fn default_num_nextn_predict_layers() -> i32 {
    1
}
fn default_mtp_loss_weight() -> f32 {
    0.3
}
fn default_model_type() -> String {
    "deepseek_v3".to_string()
}
fn default_vocab_size() -> i32 {
    102400
}
fn default_hidden_size() -> i32 {
    4096
}
fn default_one() -> i32 {
    1
}
/// A `null` count is the default one, as transformers reads it.
fn one_if_null<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<i32, D::Error> {
    Ok(Option::<i32>::deserialize(deserializer)?.unwrap_or(1))
}

/// DeepSeek-V3.2 / V4 / GLM-5 Lightning Indexer (`self_attn.indexer.*`).
///
/// Computes per-query top-`index_topk` sparse attention selection over causal
/// keys using normalized rotated keys `wk(x)`, queries `wq_b(q_a_norm_or_x)`,
/// and per-head weights `weights_proj(x)`.
#[derive(Debug, Clone)]
pub struct DeepseekSparseIndexer {
    pub wq_b: nn::Linear,
    pub wk: nn::Linear,
    pub k_norm: nn::LayerNorm,
    pub weights_proj: nn::Linear,
    pub n_heads: i32,
    pub head_dim: i32,
    pub topk: i32,
    pub rope_dims: i32,
    rotary: RotaryEmbedding,
}
impl_module_params!(DeepseekSparseIndexer; wq_b, wk, k_norm, weights_proj);

impl DeepseekSparseIndexer {
    pub fn new(config: &DeepSeekConfig, topk: i32) -> Result<Self> {
        let n_heads = config.index_n_heads.unwrap_or(64).max(1);
        let head_dim = config.index_head_dim.unwrap_or(128).max(2);
        let q_in = config.q_lora_rank.unwrap_or(config.hidden_size);
        let rope_dims = (config.qk_rope_head_dim.min(head_dim) / 2) * 2;
        let rotary = config.rotary_with_dims(rope_dims.max(2), true)?;
        Ok(Self {
            wq_b: nn::LinearBuilder::new(q_in, n_heads * head_dim)
                .bias(false)
                .build()?,
            wk: nn::LinearBuilder::new(config.hidden_size, head_dim)
                .bias(false)
                .build()?,
            k_norm: nn::LayerNormBuilder::new(head_dim)
                .eps(config.rms_norm_eps)
                .build()?,
            weights_proj: nn::LinearBuilder::new(config.hidden_size, n_heads)
                .bias(false)
                .build()?,
            n_heads,
            head_dim,
            topk: topk.max(1),
            rope_dims,
            rotary,
        })
    }

    /// Return `true` when `cache` carries a dedicated indexer key slot at
    /// `indexer_slot` matching `(1, self.head_dim, 1)`.
    fn cache_has_indexer_slot(&self, cache: &KVCache, indexer_slot: usize) -> bool {
        let cfg = cache.config();
        indexer_slot < cfg.num_layers
            && cfg.layer_shape(indexer_slot) == (1, self.head_dim as usize, 1)
    }

    /// Compute an additive causal+top-k mask `[B, 1, seq_len, total_len]` when
    /// `total_len > self.topk`, else `None`.
    ///
    /// Indexer keys live strictly inside the caller's `KVCache` transaction at
    /// slot `indexer_slot` (never on `self`), so concurrent requests, prefix
    /// forks, and rollbacks stay isolated and aligned with attention KV state.
    pub fn select_mask(
        &self,
        x: &Array,
        q_source: &Array,
        offset: i32,
        rope_positions: RopePositions<'_>,
        mut cache: Option<(&mut KVCache, usize)>,
    ) -> Result<Option<Array>> {
        let b = x.dim(0);
        let l = x.dim(1);
        let k_new = self.k_norm.forward(&self.wk.forward(x));
        let k_rot = if self.rope_dims > 0 {
            let k_4d = k_new
                .reshape(&[b, l, 1, self.head_dim])
                .transpose_axes(&[0, 2, 1, 3]);
            let k_split = ops::split_sections(&k_4d, &[self.rope_dims], -1);
            let k_pe = rope_embedding(&k_split[0], rope_positions, &self.rotary);
            if k_split.len() > 1 {
                ops::concatenate_axis(&[&k_pe, &k_split[1]], -1)
                    .transpose_axes(&[0, 2, 1, 3])
                    .reshape(&[b, l, self.head_dim])
            } else {
                k_pe.transpose_axes(&[0, 2, 1, 3])
                    .reshape(&[b, l, self.head_dim])
            }
        } else {
            k_new
        };

        let all_k = if let Some((cache_ref, indexer_slot)) = cache.as_mut()
            && self.cache_has_indexer_slot(cache_ref, *indexer_slot)
        {
            let k_4d = k_rot.reshape(&[b, 1, l, self.head_dim]);
            let pad = ops::zeros(&[b, 1, l, 1], k_rot.dtype());
            let (keys, values) = cache_ref.update_and_fetch(*indexer_slot, &k_4d, &pad)?;
            keys.depends_on(&values)
                .transpose_axes(&[0, 2, 1, 3])
                .reshape(&[b, -1, self.head_dim])
        } else {
            k_rot
        };

        let total = all_k.dim(1);
        if total <= self.topk {
            return Ok(None);
        }

        let q_raw = self
            .wq_b
            .forward(q_source)
            .reshape(&[b, l, self.n_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let q_rot = if self.rope_dims > 0 {
            let q_split = ops::split_sections(&q_raw, &[self.rope_dims], -1);
            let q_pe = rope_embedding(&q_split[0], rope_positions, &self.rotary);
            if q_split.len() > 1 {
                ops::concatenate_axis(&[&q_pe, &q_split[1]], -1)
            } else {
                q_pe
            }
        } else {
            q_raw
        };

        let w = self
            .weights_proj
            .forward(x)
            .transpose_axes(&[0, 2, 1])
            .reshape(&[b, self.n_heads, l, 1])
            .cast(Dtype::Float32);
        let k_t = all_k
            .cast(Dtype::Float32)
            .reshape(&[b, 1, total, self.head_dim])
            .transpose_axes(&[0, 1, 3, 2]);
        let scale = (self.head_dim as f32).sqrt().recip();
        let scores = ops::matmul(&q_rot.cast(Dtype::Float32), &k_t)
            .relu()
            .multiply(&w)
            .sum_axis(1, false)
            .multiply(&Array::from_f32(scale)); // [B, L, total]

        let q_pos: Vec<i32> = (0..l).map(|i| offset + i).collect();
        let tok_ids = Array::from_i32_slice_shaped(&(0..total).collect::<Vec<_>>(), &[1, total]);
        let causal = tok_ids.less_equal(&Array::from_i32_slice_shaped(&q_pos, &[l, 1]));
        let neg_inf = Array::scalar_with_dtype(f32::NEG_INFINITY, Dtype::Float32.as_i32());
        let masked_scores = ops::r#where(&causal, &scores, &neg_inf);

        let k_sel = self.topk.min(total);
        let order = ops::argpartition_axis(&masked_scores.negative(), k_sel - 1, -1);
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
}

/// Cross-layer shared MLA KV state and optional sparse indexer mask.
#[derive(Debug, Clone)]
pub(crate) struct SharedMlaKv {
    pub k: Array,
    pub v: Array,
    /// Source layer's `kv_b_proj` weight so latent-cached sharing layers
    /// expand/absorb identical K/V tensors to the uncached path.
    pub kv_b_weight: Option<Array>,
    pub sparse_mask: Option<Array>,
    pub prev_offset: i32,
}

#[derive(Debug, Clone)]
pub struct DeepSeekAttention {
    pub config: DeepSeekConfig,
    pub n_heads: i32,
    pub scale: f32,
    pub layer_id: usize,
    pub q_a_proj: Option<nn::Linear>,
    pub q_a_layernorm: Option<nn::RmsNorm>,
    pub q_b_proj: Option<nn::Linear>,
    pub q_proj: Option<nn::Linear>,
    pub kv_a_proj_with_mqa: nn::Linear,
    pub kv_a_layernorm: nn::RmsNorm,
    pub kv_b_proj: nn::Linear,
    pub o_proj: nn::Linear,
    pub indexer: Option<DeepseekSparseIndexer>,
    /// The interleaved rotary embedding of `q_pe` / `k_pe`, YaRN included.
    rotary: RotaryEmbedding,
}
impl_module_params!(DeepSeekAttention; q_a_proj, q_a_layernorm, q_b_proj, q_proj, kv_a_proj_with_mqa, kv_a_layernorm, kv_b_proj, o_proj, indexer);

/// The softmax scale and rotary embedding an MLA layer runs with.
///
/// These are one decision, not two: a scaled RoPE folds
/// `get_mscale(factor, mscale_all_dim)²` into the softmax scale (transformers'
/// `deepseek_v3` `yarn_apply_mscale`) on top of the YaRN frequencies and
/// attention factor the rotation carries. Returning them together is what
/// stops a caller taking the rotation and forgetting the scale.
///
/// Public because `pmetal-lora` builds the same attention and needs the same
/// answer.
pub fn mla_scale_and_rotary(config: &DeepSeekConfig) -> Result<(f32, RotaryEmbedding)> {
    let rotary = config.rotary(true)?;
    let scale = (config.q_head_dim() as f32).powf(-0.5)
        * rotary.rotary().scaling.mla_softmax_mscale() as f32;
    Ok((scale, rotary))
}

impl DeepSeekAttention {
    pub fn new(config: &DeepSeekConfig, layer_id: usize) -> Result<Self> {
        let hidden_size = config.hidden_size;
        let n_heads = config.num_attention_heads;
        let q_head_dim = config.q_head_dim();
        let (scale, rotary) = mla_scale_and_rotary(config)?;
        let (q_a_proj, q_a_layernorm, q_b_proj, q_proj) =
            if let Some(q_lora_rank) = config.q_lora_rank {
                let q_a = nn::LinearBuilder::new(hidden_size, q_lora_rank)
                    .bias(config.attention_bias)
                    .build()?;
                let q_a_norm = nn::RmsNormBuilder::new(q_lora_rank)
                    .eps(config.rms_norm_eps)
                    .build()?;
                let q_b = nn::LinearBuilder::new(q_lora_rank, n_heads * q_head_dim)
                    .bias(false)
                    .build()?;
                (Some(q_a), Some(q_a_norm), Some(q_b), None)
            } else {
                let q = nn::LinearBuilder::new(hidden_size, n_heads * q_head_dim)
                    .bias(false)
                    .build()?;
                (None, None, None, Some(q))
            };
        let kv_a_proj_with_mqa =
            nn::LinearBuilder::new(hidden_size, config.kv_lora_rank + config.qk_rope_head_dim)
                .bias(config.attention_bias)
                .build()?;
        let kv_a_layernorm = nn::RmsNormBuilder::new(config.kv_lora_rank)
            .eps(config.rms_norm_eps)
            .build()?;
        let kv_b_proj = nn::LinearBuilder::new(
            config.kv_lora_rank,
            n_heads * (config.qk_nope_head_dim + config.v_head_dim),
        )
        .bias(false)
        .build()?;
        let o_proj = nn::LinearBuilder::new(n_heads * config.v_head_dim, hidden_size)
            .bias(config.attention_bias)
            .build()?;
        let indexer = config
            .index_topk
            .map(|topk| DeepseekSparseIndexer::new(config, topk))
            .transpose()?;
        Ok(Self {
            config: config.clone(),
            n_heads,
            scale,
            layer_id,
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            q_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            o_proj,
            indexer,
            rotary,
        })
    }
    /// Compute `(q, q_source)` once so MLA and the sparse indexer never run
    /// `q_a_proj` + `q_a_layernorm` twice.
    fn project_q_and_source(&self, x: &Array) -> Result<(Array, Array)> {
        if let Some(ref q_a) = self.q_a_proj {
            let q_a_out = q_a.forward(x);
            let q_a_norm = self
                .q_a_layernorm
                .as_ref()
                .ok_or_else(|| Exception::custom("DeepSeek MLA missing q_a_layernorm"))?
                .forward(&q_a_out);
            let q = self
                .q_b_proj
                .as_ref()
                .ok_or_else(|| Exception::custom("DeepSeek MLA missing q_b_proj"))?
                .forward(&q_a_norm);
            Ok((q, q_a_norm))
        } else {
            let q = self
                .q_proj
                .as_ref()
                .ok_or_else(|| Exception::custom("DeepSeek MLA missing q_proj"))?
                .forward(x);
            Ok((q, x.clone()))
        }
    }

    fn project_qkv_uncached_with_q(
        &mut self,
        x: &Array,
        q: Array,
        rope_positions: RopePositions<'_>,
    ) -> Result<(Array, Array, Array)> {
        let shape = x.shape();
        let batch = shape[0];
        let seq_len = shape[1];
        let q_head_dim = self.config.q_head_dim();
        let q = q
            .reshape(&[batch, seq_len, self.n_heads, q_head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let q_parts = ops::split_sections(&q, &[self.config.qk_nope_head_dim], -1);
        let q_nope = &q_parts[0];
        let q_pe = &q_parts[1];
        let compressed_kv = self.kv_a_proj_with_mqa.forward(x);
        let kv_parts = ops::split_sections(&compressed_kv, &[self.config.kv_lora_rank], -1);
        let compressed_latent = &kv_parts[0];
        let k_pe = &kv_parts[1]
            .reshape(&[batch, seq_len, 1, self.config.qk_rope_head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let kv_normalized = self.kv_a_layernorm.forward(compressed_latent);
        let kv = self.kv_b_proj.forward(&kv_normalized);
        let kv_dim = self.config.qk_nope_head_dim + self.config.v_head_dim;
        let kv = kv
            .reshape(&[batch, seq_len, self.n_heads, kv_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let kv_split = ops::split_sections(&kv, &[self.config.qk_nope_head_dim], -1);
        let k_nope = &kv_split[0];
        let values = &kv_split[1];
        // DeepSeek MLA rotates `q_pe` / `k_pe` interleaved (traditional),
        // with YaRN's frequencies and attention factor when configured.
        let q_pe = rope_embedding(q_pe, rope_positions, &self.rotary);
        let k_pe = rope_embedding(k_pe, rope_positions, &self.rotary);
        let k_pe_repeated = pmetal_runtime::compat::ops::broadcast_to(
            &k_pe,
            &[batch, self.n_heads, seq_len, self.config.qk_rope_head_dim],
        );
        let keys = pmetal_runtime::compat::ops::concatenate_axis(&[k_nope, &k_pe_repeated], -1);
        let queries = pmetal_runtime::compat::ops::concatenate_axis(&[q_nope, &q_pe], -1);
        Ok((queries, keys, values.clone()))
    }

    fn project_qkv_uncached(
        &mut self,
        x: &Array,
        rope_positions: RopePositions<'_>,
    ) -> Result<(Array, Array, Array)> {
        let (q, _) = self.project_q_and_source(x)?;
        self.project_qkv_uncached_with_q(x, q, rope_positions)
    }

    pub fn project_qkv(
        &mut self,
        x: &Array,
        mut cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<(Array, Array, Array)> {
        let rope_positions = RopePositions::resolve(
            positions,
            cache
                .as_ref()
                .map_or(0, |(c, layer)| c.rope_offset_for(*layer)),
        );
        let (queries, keys, values) = self.project_qkv_uncached(x, rope_positions)?;
        let (keys, values) = if let Some((ref mut cache, layer_idx)) = cache {
            cache.update_and_fetch(layer_idx, &keys, &values)?
        } else {
            (keys, values)
        };
        Ok((queries, keys, values))
    }

    /// Whether `cache` uses MLA's compressed latent layout (`num_kv_heads == 1`,
    /// `head_dim == qk_rope_head_dim` for `k_pe`, `value_head_dim == kv_lora_rank`
    /// for `c_kv`) — 56–71x smaller than caching expanded multi-head K/V.
    fn uses_latent_cache(&self, cache: &KVCache, layer_idx: usize) -> bool {
        let cfg = cache.config();
        layer_idx < cfg.num_layers
            && cfg.layer_shape(layer_idx)
                == (
                    1,
                    self.config.qk_rope_head_dim as usize,
                    self.config.kv_lora_rank as usize,
                )
    }

    fn indexer_slot(&self) -> usize {
        self.config.num_hidden_layers.max(0) as usize + self.layer_id
    }

    /// Shared latent or expanded KV + optional sparse indexer mask passed
    /// between layers for cross-layer KV/index sharing (Mistral-Large-4).
    ///
    /// Keeps `DeepSeekAttention::forward` completely unchanged for DeepSeek/Kimi-K2.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_mla_with_options(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
        q_temp_scale: Option<&Array>,
        shared_in: Option<&SharedMlaKv>,
    ) -> Result<(Array, SharedMlaKv)> {
        let mut cache = cache;
        let rope_positions = RopePositions::resolve(
            positions,
            shared_in.map_or_else(
                || {
                    cache
                        .as_ref()
                        .map_or(0, |(c, layer)| c.rope_offset_for(*layer))
                },
                |s| s.prev_offset,
            ),
        );
        if let Some((cache_ref, layer_idx)) = cache.as_mut()
            && self.uses_latent_cache(cache_ref, *layer_idx)
        {
            return self.forward_latent_cached_inner(
                x,
                mask,
                cache_ref,
                *layer_idx,
                rope_positions,
                q_temp_scale,
                shared_in,
            );
        }
        let shape = x.shape();
        let batch = shape[0];
        let seq_len = shape[1];
        let (q, q_source) = self.project_q_and_source(x)?;
        let (mut queries, keys_own, values_own) =
            self.project_qkv_uncached_with_q(x, q, rope_positions)?;
        if let Some(ts) = q_temp_scale {
            queries = queries.multiply(&ts.as_dtype(queries.dtype_raw()));
        }
        let prev_offset = shared_in.map_or_else(
            || {
                cache
                    .as_ref()
                    .map_or(0, |(c, layer)| c.rope_offset_for(*layer))
            },
            |s| s.prev_offset,
        );
        let indexer_slot = self.indexer_slot();
        let sparse_mask = if let Some(s) = shared_in {
            s.sparse_mask.clone()
        } else if let Some(ref indexer) = self.indexer {
            let idx_cache = cache.as_mut().map(|(c, _)| (&mut **c, indexer_slot));
            indexer.select_mask(x, &q_source, prev_offset, rope_positions, idx_cache)?
        } else {
            None
        };
        let combined_mask = match (mask, sparse_mask.as_ref()) {
            (Some(m), Some(s)) => Some(m.add(&s.as_dtype(m.dtype().as_i32()))),
            (Some(m), None) => Some(m.clone()),
            (None, Some(s)) => Some(s.clone()),
            (None, None) => None,
        };
        let attn_config =
            FusedAttentionConfig::new(self.n_heads, self.n_heads, self.config.q_head_dim())
                .with_scale(self.scale)
                .with_mask_type(if combined_mask.is_some() {
                    AttentionMaskType::None
                } else {
                    AttentionMaskType::Causal
                });
        let (keys, values) = if let Some(s) = shared_in {
            (s.k.clone(), s.v.clone())
        } else if let Some((ref mut cache_ref, layer_idx)) = cache {
            cache_ref.update_and_fetch(layer_idx, &keys_own, &values_own)?
        } else {
            (keys_own, values_own)
        };
        let output = fused_sdpa(
            &queries,
            &keys,
            &values,
            &attn_config,
            combined_mask.as_ref(),
        )?
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[batch, seq_len, -1]);
        Ok((
            self.o_proj.forward(&output),
            SharedMlaKv {
                k: keys,
                v: values,
                kv_b_weight: None,
                sparse_mask,
                prev_offset,
            },
        ))
    }

    /// Compressed-latent MLA forward pass (inference with MLA `KVCache`).
    ///
    /// Caches only `(k_pe [B, 1, T, rope_dim], c_kv [B, 1, T, kv_lora_rank])`
    /// instead of expanded `[B, H, T, nope+rope]` / `[B, H, T, v_dim]`.
    /// On single-token decode (`seq_len == 1`) with dense unadapted `kv_b_proj`,
    /// absorbs `W_UK` into `q_nope` and `W_UV` after SDPA so full K/V are never
    /// materialized.
    fn forward_latent_cached(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: &mut KVCache,
        layer_idx: usize,
        rope_positions: RopePositions<'_>,
    ) -> Result<Array> {
        let (out, _) = self.forward_latent_cached_inner(
            x,
            mask,
            cache,
            layer_idx,
            rope_positions,
            None,
            None,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_latent_cached_inner(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: &mut KVCache,
        layer_idx: usize,
        rope_positions: RopePositions<'_>,
        q_temp_scale: Option<&Array>,
        shared_in: Option<&SharedMlaKv>,
    ) -> Result<(Array, SharedMlaKv)> {
        let shape = x.shape();
        let batch = shape[0];
        let seq_len = shape[1];
        let n_heads = self.n_heads;
        let nope_dim = self.config.qk_nope_head_dim;
        let rope_dim = self.config.qk_rope_head_dim;
        let v_dim = self.config.v_head_dim;
        let lora_rank = self.config.kv_lora_rank;

        let (q, q_source) = self.project_q_and_source(x)?;
        let q = q
            .reshape(&[batch, seq_len, n_heads, self.config.q_head_dim()])
            .transpose_axes(&[0, 2, 1, 3]);
        let q_parts = ops::split_sections(&q, &[nope_dim], -1);
        let q_nope_raw = &q_parts[0]; // [B, H, S, nope]
        let q_pe_raw = rope_embedding(&q_parts[1], rope_positions, &self.rotary); // [B, H, S, rope]
        let (q_nope_owned, q_pe_owned);
        let (q_nope, q_pe) = if let Some(ts) = q_temp_scale {
            let t = ts.as_dtype(q.dtype_raw());
            q_nope_owned = q_nope_raw.multiply(&t);
            q_pe_owned = q_pe_raw.multiply(&t);
            (&q_nope_owned, &q_pe_owned)
        } else {
            (q_nope_raw, &q_pe_raw)
        };

        let prev_offset = shared_in.map_or_else(|| cache.rope_offset_for(layer_idx), |s| s.prev_offset);
        let (all_k_pe, all_c_kv) = if let Some(s) = shared_in {
            (s.k.clone(), s.v.clone())
        } else {
            let compressed_kv = self.kv_a_proj_with_mqa.forward(x);
            let kv_parts = ops::split_sections(&compressed_kv, &[lora_rank], -1);
            let c_kv = self
                .kv_a_layernorm
                .forward(&kv_parts[0])
                .reshape(&[batch, 1, seq_len, lora_rank]);
            let k_pe_raw = kv_parts[1]
                .reshape(&[batch, seq_len, 1, rope_dim])
                .transpose_axes(&[0, 2, 1, 3]);
            let k_pe = rope_embedding(&k_pe_raw, rope_positions, &self.rotary);
            // Cache stores K = k_pe [B, 1, T, rope_dim], V = c_kv [B, 1, T, lora_rank].
            cache.update_and_fetch(layer_idx, &k_pe, &c_kv)?
        };
        let total_len = all_c_kv.dim(2);

        let indexer_slot = self.indexer_slot();
        let sparse_mask = if let Some(s) = shared_in {
            s.sparse_mask.clone()
        } else if let Some(ref indexer) = self.indexer {
            indexer.select_mask(
                x,
                &q_source,
                prev_offset,
                rope_positions,
                Some((cache, indexer_slot)),
            )?
        } else {
            None
        };
        let combined_mask = match (mask, sparse_mask.as_ref()) {
            (Some(m), Some(s)) => Some(m.add(&s.as_dtype(m.dtype().as_i32()))),
            (Some(m), None) => Some(m.clone()),
            (None, Some(s)) => Some(s.clone()),
            (None, None) => None,
        };

        // Resolve the `kv_b_proj` weight to expand/absorb from: when sharing
        // latent KV from an earlier layer, use the source layer's `kv_b_proj`
        // so cached latent sharing matches uncached expanded sharing exactly.
        let shared_kv_b_w = shared_in.and_then(|s| s.kv_b_weight.as_ref());
        let can_absorb =
            seq_len == 1 && (shared_kv_b_w.is_some() || self.kv_b_proj.adapter.is_none());

        let kv_b_dense = || -> Array {
            if let Some(w) = shared_kv_b_w {
                w.clone()
            } else if self.kv_b_proj.quant.is_some()
                || self.kv_b_proj.weight.value.dtype() == Dtype::Uint8
            {
                self.kv_b_proj.dense_weight()
            } else {
                self.kv_b_proj.weight.value.clone()
            }
        };

        let output = if can_absorb {
            // Absorbed decode path: project q_nope into latent space, run SDPA
            // directly against cached latent c_kv, then project back via W_UV.
            let kv_b_raw = kv_b_dense();
            let kv_b_w = kv_b_raw.as_dtype(q_nope.dtype().as_i32()).reshape(&[
                n_heads,
                nope_dim + v_dim,
                lora_rank,
            ]);
            let w_parts = ops::split_sections(&kv_b_w, &[nope_dim], 1);
            let w_uk = &w_parts[0]; // [H, nope, lora]
            let w_uv = &w_parts[1]; // [H, v_dim, lora]

            let q_nope_latent = q_nope.matmul(w_uk); // [B, H, 1, lora]
            let scale_arr = pmetal_runtime::decode::scalar_f32_like(self.scale, q_pe);
            let pe_scores = q_pe
                .multiply(&scale_arr)
                .matmul(&all_k_pe.transpose_axes(&[0, 1, 3, 2])); // [B, H, 1, T]
            let attn_bias = match combined_mask.as_ref() {
                Some(m) => pe_scores.add(&m.as_dtype(pe_scores.dtype().as_i32())),
                None => pe_scores,
            };
            let out_latent =
                q_nope_latent.sdpa_with_mask(&all_c_kv, &all_c_kv, self.scale, Some(&attn_bias));
            out_latent.matmul(&w_uv.transpose_axes(&[0, 2, 1])) // [B, H, 1, v_dim]
        } else {
            // Prefill / quantized / adapted / sparse-indexed path: expand K and V from cached latent.
            let c_kv_3d = all_c_kv.squeeze_axes(&[1]); // [B, T, lora]
            let kv = if let Some(w) = shared_kv_b_w {
                c_kv_3d.matmul(&w.as_dtype(c_kv_3d.dtype().as_i32()).t())
            } else {
                self.kv_b_proj.forward(&c_kv_3d)
            };
            let kv_dim = nope_dim + v_dim;
            let kv = kv
                .reshape(&[batch, total_len, n_heads, kv_dim])
                .transpose_axes(&[0, 2, 1, 3]);
            let kv_split = ops::split_sections(&kv, &[nope_dim], -1);
            let k_nope = &kv_split[0];
            let values = &kv_split[1];
            let k_pe_rep = ops::broadcast_to(&all_k_pe, &[batch, n_heads, total_len, rope_dim]);
            let keys = ops::concatenate_axis(&[k_nope, &k_pe_rep], -1);
            let queries = ops::concatenate_axis(&[q_nope, q_pe], -1);
            let attn_config = FusedAttentionConfig::new(n_heads, n_heads, self.config.q_head_dim())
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

        let produced_kv_b_w = if let Some(s) = shared_in {
            s.kv_b_weight.clone()
        } else {
            Some(kv_b_dense())
        };
        let output = output
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, -1]);
        Ok((
            self.o_proj.forward(&output),
            SharedMlaKv {
                k: all_k_pe,
                v: all_c_kv,
                kv_b_weight: produced_kv_b_w,
                sparse_mask,
                prev_offset,
            },
        ))
    }

    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array> {
        let mut cache = cache;
        let rope_positions = RopePositions::resolve(
            positions,
            cache
                .as_ref()
                .map_or(0, |(c, layer)| c.rope_offset_for(*layer)),
        );
        if let Some((cache_ref, layer_idx)) = cache.as_mut()
            && self.uses_latent_cache(cache_ref, *layer_idx)
        {
            return self.forward_latent_cached(x, mask, cache_ref, *layer_idx, rope_positions);
        }
        // Compute q and q_source once so q_a_proj + q_a_layernorm never run twice.
        let (q, q_source) = self.project_q_and_source(x)?;
        let (queries, keys, values) = self.project_qkv_uncached_with_q(x, q, rope_positions)?;
        let batch = queries.shape()[0];
        let seq_len = queries.shape()[2];
        let prev_offset = cache
            .as_ref()
            .map_or(0, |(c, layer)| c.rope_offset_for(*layer));
        let indexer_slot = self.indexer_slot();
        let sparse_mask = if let Some(ref indexer) = self.indexer {
            let idx_cache = cache.as_mut().map(|(c, _)| (&mut **c, indexer_slot));
            indexer.select_mask(x, &q_source, prev_offset, rope_positions, idx_cache)?
        } else {
            None
        };
        let combined_mask = match (mask, sparse_mask) {
            (Some(m), Some(s)) => Some(m.add(&s.as_dtype(m.dtype().as_i32()))),
            (Some(m), None) => Some(m.clone()),
            (None, Some(s)) => Some(s),
            (None, None) => None,
        };
        let attn_config =
            FusedAttentionConfig::new(self.n_heads, self.n_heads, self.config.q_head_dim())
                .with_scale(self.scale)
                .with_mask_type(if combined_mask.is_some() {
                    AttentionMaskType::None
                } else {
                    AttentionMaskType::Causal
                });

        if combined_mask.is_none() {
            if let Some((cache_ref, layer_idx)) = cache.as_mut() {
                if let Some(output) = (*cache_ref).try_compressed_attention(
                    *layer_idx,
                    &queries,
                    &keys,
                    &values,
                    &attn_config,
                )? {
                    let output = output
                        .transpose_axes(&[0, 2, 1, 3])
                        .reshape(&[batch, seq_len, -1]);
                    return Ok(self.o_proj.forward(&output));
                }
            }
        }

        let (keys, values) = if let Some((ref mut cache, layer_idx)) = cache {
            cache.update_and_fetch(layer_idx, &keys, &values)?
        } else {
            (keys, values)
        };

        let output = fused_sdpa(
            &queries,
            &keys,
            &values,
            &attn_config,
            combined_mask.as_ref(),
        )?
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[batch, seq_len, -1]);
        Ok(self.o_proj.forward(&output))
    }
}

#[derive(Debug, Clone)]
pub struct DeepSeekMLP {
    pub gate_proj: nn::Linear,
    pub up_proj: nn::Linear,
    pub down_proj: nn::Linear,
}
impl_module_params!(DeepSeekMLP; gate_proj, up_proj, down_proj);

impl DeepSeekMLP {
    pub fn new(hidden_size: i32, intermediate_size: i32) -> Result<Self> {
        Ok(Self {
            gate_proj: nn::LinearBuilder::new(hidden_size, intermediate_size)
                .bias(false)
                .build()?,
            up_proj: nn::LinearBuilder::new(hidden_size, intermediate_size)
                .bias(false)
                .build()?,
            down_proj: nn::LinearBuilder::new(intermediate_size, hidden_size)
                .bias(false)
                .build()?,
        })
    }
    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        Ok(self.down_proj.forward(&nn::silu(&gate).multiply(&up)))
    }
}

/// DeepSeek's router: the gate matrix, V3's load-balancing bias, and the
/// settings of the top-k ([`DeepseekRouting`], shared with the native engine).
///
/// The gate is a bare matrix and not a `Linear`, so its parameter paths are the
/// checkpoint's (`mlp.gate.weight`, `mlp.gate.e_score_correction_bias`) and no
/// adapter can attach to it: a router's argmax picks which computation runs.
#[derive(Debug, Clone)]
pub struct DeepSeekMoEGate {
    /// `[num_experts, hidden]`.
    pub weight: Array,
    /// `[num_experts]`, V3's `e_score_correction_bias`. A buffer, not a
    /// weight: the checkpoint carries it and the choice of experts reads it, but
    /// no gradient reaches it. A model that left it at zero would pick other
    /// experts than the checkpoint was trained with.
    pub e_score_correction_bias: Buffer,
    /// How scores, the top-k and the weights are computed.
    pub routing: DeepseekRouting,
}
impl_module_params!(DeepSeekMoEGate; weight, e_score_correction_bias);

impl DeepSeekMoEGate {
    pub fn new(config: &DeepSeekConfig) -> Result<Self> {
        let num_experts = config.n_routed_experts.unwrap_or(8);
        let routing = config.routing();
        routing
            .validate(num_experts)
            .map_err(|e| Exception::custom(format!("deepseek config: {e}")))?;
        let bound = (config.hidden_size as f32).sqrt().recip();
        Ok(Self {
            weight: pmetal_runtime::compat::random::uniform_range(
                -bound,
                bound,
                &[num_experts, config.hidden_size],
                Dtype::Float32,
            ),
            e_score_correction_bias: Buffer(Array::zeros_f32(&[num_experts])),
            routing,
        })
    }

    /// `[.., hidden]` to each token's experts, `[tokens, top_k]` indices, and
    /// their weights, `[tokens, top_k]` `f32`.
    ///
    /// The logits are computed in `f32` from an `f32` hidden state and gate,
    /// as transformers does (`F.linear(x.float(), W.float())`), so the
    /// near-ties the choice of experts turns on resolve as they do there.
    pub fn forward(&self, x: &Array) -> Result<(Array, Array)> {
        let shape = x.shape();
        let hidden_size = *shape.last().unwrap_or(&0);
        let token_count: i32 = shape[..shape.len().saturating_sub(1)].iter().product();
        let f32 = Dtype::Float32.as_i32();
        let hidden_flat = x.reshape(&[token_count, hidden_size]).as_dtype(f32);
        let logits = hidden_flat.matmul(&self.weight.as_dtype(f32).t());
        Ok(self
            .routing
            .route(&logits, Some(&self.e_score_correction_bias.as_dtype(f32))))
    }
}

#[derive(Debug, Clone)]
pub struct DeepSeekMoE {
    pub gate: DeepSeekMoEGate,
    pub switch_mlp: SwitchMlp,
    pub shared_experts: Option<DeepSeekMLP>,
}
// The layout of a checkpoint after `loader::experts::stack_experts`: `gate.weight`,
// `gate.e_score_correction_bias`, `switch_mlp.{gate,up,down}_proj.weight`,
// `shared_experts.*`.
impl_module_params!(DeepSeekMoE; gate, switch_mlp, shared_experts);

impl DeepSeekMoE {
    pub fn new(config: &DeepSeekConfig) -> Result<Self> {
        let shared_experts = if let Some(n_shared) = config.n_shared_experts {
            Some(DeepSeekMLP::new(
                config.hidden_size,
                config.moe_intermediate_size * n_shared,
            )?)
        } else {
            None
        };
        Ok(Self {
            gate: DeepSeekMoEGate::new(config)?,
            switch_mlp: SwitchMlp::new(
                config.n_routed_experts.unwrap_or(8),
                config.hidden_size,
                config.moe_intermediate_size,
                config.num_experts_per_tok.max(1) as usize,
            ),
            shared_experts,
        })
    }

    /// Every expert over every token, each weighted by the gate's weight for
    /// it where the gate picked it and zero elsewhere: the routed sum written
    /// out densely, from primitives.
    #[cfg(test)]
    fn forward_reference(&mut self, x: &Array) -> Result<Array> {
        let shape = x.shape().to_vec();
        let hidden = shape[shape.len() - 1];
        let flat = x.reshape(&[-1, hidden]);
        let (expert_indices, expert_weights) = self.gate.forward(&flat)?;
        let mut routed = ops::zeros_dtype(&[flat.dim(0), hidden], flat.dtype());
        let expert = |linear: &pmetal_runtime::nn::moe::Linear, e: i32| {
            ops::slice_axis(&linear.weight, 0, e, e + 1).squeeze(0)
        };
        for e in 0..self.switch_mlp.gate_proj.weight.dim(0) {
            let picked = expert_indices
                .equal(&Array::from_int(e))
                .as_dtype(expert_weights.dtype().as_i32());
            let weight = picked.multiply(&expert_weights).sum_axis(-1, true);
            let hidden_act = nn::silu(&flat.matmul(&expert(&self.switch_mlp.gate_proj, e).t()))
                .multiply(&flat.matmul(&expert(&self.switch_mlp.up_proj, e).t()));
            let out = hidden_act.matmul(&expert(&self.switch_mlp.down_proj, e).t());
            routed = routed.add(&out.multiply(&weight));
        }
        let moe_out = routed.reshape(&shape);
        if let Some(ref mut shared) = self.shared_experts {
            Ok(moe_out.add(&shared.forward(x)?))
        } else {
            Ok(moe_out)
        }
    }

    /// The routed experts through grouped gather matmuls
    /// ([`SwitchMlp::forward`], the `switch_glu` the native engine runs too),
    /// plus the shared expert.
    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let shape = x.shape().to_vec();
        let hidden_size = shape[shape.len() - 1];
        let hidden_flat = x.reshape(&[-1, hidden_size]);
        let (expert_indices, expert_weights) = self.gate.forward(&hidden_flat)?;
        let routed = self.switch_mlp.forward(
            &hidden_flat,
            &expert_indices,
            &expert_weights.as_dtype(hidden_flat.dtype().as_i32()),
        )?;
        let moe_out = routed.reshape(&shape);

        if let Some(ref mut shared) = self.shared_experts {
            Ok(moe_out.add(&shared.forward(x)?))
        } else {
            Ok(moe_out)
        }
    }
}

#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per layer, never moved; boxing would add an indirection to every forward"
)]
pub enum DeepSeekMLPType {
    Dense(DeepSeekMLP),
    MoE(DeepSeekMoE),
}
impl VisitLinears for DeepSeekMLPType {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        match self {
            Self::Dense(mlp) => mlp.visit_linears_mut(prefix, f),
            Self::MoE(moe) => moe.visit_linears_mut(prefix, f),
        }
    }

    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut pmetal_runtime::nn::moe::Linear),
    ) {
        match self {
            Self::Dense(mlp) => mlp.visit_experts_mut(prefix, top_k, f),
            Self::MoE(moe) => moe.visit_experts_mut(prefix, top_k, f),
        }
    }
}

impl ModuleParameters for DeepSeekMLPType {
    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Dense(m) => m.parameters(),
            Self::MoE(m) => m.parameters(),
        }
    }
    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Dense(m) => m.trainable_parameters(),
            Self::MoE(m) => m.trainable_parameters(),
        }
    }
    fn num_parameters(&self) -> usize {
        match self {
            Self::Dense(m) => m.num_parameters(),
            Self::MoE(m) => m.num_parameters(),
        }
    }
    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Dense(m) => m.parameters_mut(),
            Self::MoE(m) => m.parameters_mut(),
        }
    }
    fn freeze_parameters(&mut self, recurse: bool) {
        match self {
            Self::Dense(m) => m.freeze_parameters(recurse),
            Self::MoE(m) => m.freeze_parameters(recurse),
        }
    }
    fn unfreeze_parameters(&mut self, recurse: bool) {
        match self {
            Self::Dense(m) => m.unfreeze_parameters(recurse),
            Self::MoE(m) => m.unfreeze_parameters(recurse),
        }
    }
    fn all_frozen(&self) -> Option<bool> {
        match self {
            Self::Dense(m) => m.all_frozen(),
            Self::MoE(m) => m.all_frozen(),
        }
    }
    fn any_frozen(&self) -> Option<bool> {
        match self {
            Self::Dense(m) => m.any_frozen(),
            Self::MoE(m) => m.any_frozen(),
        }
    }
}
impl DeepSeekMLPType {
    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        match self {
            DeepSeekMLPType::Dense(mlp) => mlp.forward(x),
            DeepSeekMLPType::MoE(moe) => moe.forward(x),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeepSeekDecoderLayer {
    pub layer_id: usize,
    pub self_attn: DeepSeekAttention,
    pub input_layernorm: nn::RmsNorm,
    pub post_attention_layernorm: nn::RmsNorm,
    pub mlp: DeepSeekMLPType,
}
impl_module_params!(DeepSeekDecoderLayer; self_attn, input_layernorm, post_attention_layernorm, mlp);

impl DeepSeekDecoderLayer {
    pub fn new(config: &DeepSeekConfig, layer_id: usize) -> Result<Self> {
        let self_attn = DeepSeekAttention::new(config, layer_id)?;
        let input_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let post_attention_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let mlp = if config.is_moe_layer(layer_id as i32) {
            DeepSeekMLPType::MoE(DeepSeekMoE::new(config)?)
        } else {
            DeepSeekMLPType::Dense(DeepSeekMLP::new(
                config.hidden_size,
                config.intermediate_size,
            )?)
        };
        Ok(Self {
            layer_id,
            self_attn,
            input_layernorm,
            post_attention_layernorm,
            mlp,
        })
    }
    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array> {
        std_pre_norm_forward(
            &mut self.input_layernorm,
            &mut self.self_attn,
            &mut self.post_attention_layernorm,
            &mut self.mlp,
            x,
            mask,
            cache,
            positions,
        )
    }
}

impl AttentionModule for DeepSeekAttention {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        DeepSeekAttention::forward(self, x, mask, cache, positions)
    }
}

impl MlpModule for DeepSeekMLPType {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        DeepSeekMLPType::forward(self, x)
    }
}

impl DecoderLayer for DeepSeekDecoderLayer {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        DeepSeekDecoderLayer::forward(self, x, mask, cache, positions)
    }
}

#[derive(Debug, Clone)]
pub struct DeepSeekModel {
    pub config: DeepSeekConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<DeepSeekDecoderLayer>,
    pub norm: nn::RmsNorm,
    /// Recompute each layer's activations during the backward pass instead of
    /// holding them. Training only; see `crate::checkpointing`.
    pub grad_checkpoint: bool,
}
impl_module_params!(DeepSeekModel; embed_tokens, layers, norm);

impl DeepSeekModel {
    pub fn new(config: DeepSeekConfig) -> Result<Self> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| DeepSeekDecoderLayer::new(&config, i))
            .collect::<Result<Vec<_>>>()?;
        let norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
        })
    }
    pub fn forward(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array> {
        self.forward_with_capture(input_ids, mask, cache, None, None)
    }

    /// Forward pass with one rotary position per token, `[seq_len]`.
    ///
    /// Packed training concatenates several sequences into one row, so the
    /// positions have to restart at each boundary instead of running through
    /// it. The block-diagonal mask keeps the content apart; this keeps the
    /// positions apart.
    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array> {
        self.forward_with_capture(input_ids, mask, None, positions, None)
    }

    /// Forward pass taking pre-computed token embeddings `[B, S, hidden]`
    /// (used by multimodal wrappers such as `kimi_k25` / `kimi_vl`).
    pub fn forward_embeddings_with_caches(
        &mut self,
        embeddings: &Array,
        mask: Option<&Array>,
        mut cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array> {
        let mut h = embeddings.clone();
        // Hoisted: the loop below borrows `self.layers` mutably.
        let grad_checkpoint = self.grad_checkpoint;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let layer_cache = cache.as_mut().map(|c| (&mut **c, i));
            // A cache means generation, which has no backward pass for the
            // recompute to pay for.
            h = if grad_checkpoint && layer_cache.is_none() {
                checkpointed_layer(layer, &h, mask, positions, |layer, h, mask, positions| {
                    layer.forward(h, mask, None, positions)
                })?
            } else {
                layer.forward(&h, mask, layer_cache, positions)?
            };
            if let Some(buf) = capture.as_deref_mut()
                && buf.wants_hidden_for(i)
            {
                buf.record_hidden(i, h.clone());
            }
        }
        Ok(self.norm.forward(&h))
    }

    /// Forward pass with optional hidden-state capture for DFlash
    /// speculative decoding.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array> {
        let h = self.embed_tokens.forward(input_ids);
        self.forward_embeddings_with_caches(&h, mask, cache, positions, capture)
    }

    pub fn forward_with_hidden(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
    ) -> Result<(Array, Vec<Array>)> {
        let mut h = self.embed_tokens.forward(input_ids);
        let mut all_hidden = Vec::with_capacity(self.layers.len());
        for layer in self.layers.iter_mut() {
            h = layer.forward(&h, mask, None, None)?;
            all_hidden.push(h.clone());
        }
        let out = self.norm.forward(&h);
        Ok((out, all_hidden))
    }
}

#[derive(Debug, Clone)]
pub struct DeepSeekMTPModule {
    pub eh_proj: nn::Linear,
    pub enorm: nn::RmsNorm,
    pub hnorm: nn::RmsNorm,
    pub layer: DeepSeekDecoderLayer,
}
impl_module_params!(DeepSeekMTPModule; eh_proj, enorm, hnorm, layer);

impl DeepSeekMTPModule {
    pub fn new(config: &DeepSeekConfig, layer_idx: usize) -> Result<Self> {
        Ok(Self {
            eh_proj: nn::LinearBuilder::new(config.hidden_size * 2, config.hidden_size)
                .bias(false)
                .build()?,
            enorm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
            hnorm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
            layer: DeepSeekDecoderLayer::new(config, layer_idx)?,
        })
    }
    pub fn forward(
        &mut self,
        h_prev: &Array,
        e_curr: &Array,
        mask: Option<&Array>,
    ) -> Result<Array> {
        let hn = self.hnorm.forward(h_prev);
        let en = self.enorm.forward(e_curr);
        let cat = pmetal_runtime::compat::ops::concatenate_axis(&[&hn, &en], -1);
        self.layer
            .forward(&self.eh_proj.forward(&cat), mask, None, None)
    }
}

#[derive(Debug, Clone)]
pub struct DeepSeek {
    pub config: DeepSeekConfig,
    pub model: DeepSeekModel,
    /// `None` when `tie_word_embeddings` ties the head to the token
    /// embedding.
    pub lm_head: Option<nn::Linear>,
    pub mtp_modules: Vec<DeepSeekMTPModule>,
    /// Optional lazily-attached MoonViT vision tower (`kimi_vl`, `kimi_k25`).
    pub vision_tower: Option<MoonViTVisionModel>,
    /// Optional lazily-attached MoonViT multimodal projector (`mm_projector.*`
    /// / `multi_modal_projector.*`).
    pub mm_projector: Option<MoonViTProjector>,
}
impl_module_params!(DeepSeek; model, lm_head, mtp_modules, vision_tower, mm_projector);

/// Key sanitizer for DeepSeek / Kimi-VL / Kimi-K2.5 checkpoints.
///
/// Drops `vision_tower.*`, `mm_projector.*`, and `multi_modal_projector.*`
/// tensors and strips `language_model.` prefix for text weights so strict
/// text-only loading stays unchanged.
pub fn sanitize_deepseek_key(key: &str) -> Option<String> {
    sanitize_moonvit_key(key)
}

impl DeepSeek {
    pub fn new(config: DeepSeekConfig) -> Result<Self> {
        let mut mtp_modules = Vec::new();
        if config.use_mtp {
            for i in 0..config.num_nextn_predict_layers {
                mtp_modules.push(DeepSeekMTPModule::new(
                    &config,
                    config.num_hidden_layers as usize + i as usize,
                )?);
            }
        }
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(
                nn::LinearBuilder::new(config.hidden_size, config.vocab_size)
                    .bias(false)
                    .build()?,
            )
        };
        let config_clone = config.clone();
        Ok(Self {
            config,
            model: DeepSeekModel::new(config_clone)?,
            lm_head,
            mtp_modules,
            vision_tower: None,
            mm_projector: None,
        })
    }

    /// Construct a text-only shell for strict `LoadPolicy::strict()` loading;
    /// attach a MoonViT vision tower lazily afterward with [`Self::attach_vision`].
    pub fn new_for_loading(config: DeepSeekConfig) -> Result<Self> {
        Self::new(config)
    }

    /// Whether both a MoonViT vision tower and multimodal projector are attached.
    pub fn has_vision(&self) -> bool {
        self.vision_tower.is_some() && self.mm_projector.is_some()
    }

    /// Lazily attach a MoonViT vision tower and projector (e.g. post-`LoadPolicy::strict()`
    /// for `kimi_k25` / `kimi_vl`).
    pub fn attach_vision(&mut self, vision_config: MoonViTConfig) -> Result<()> {
        vision_config.validate()?;
        let tower = MoonViTVisionModel::new(vision_config.clone())?;
        let projector = MoonViTProjector::new(&vision_config, self.config.hidden_size)?;
        self.vision_tower = Some(tower);
        self.mm_projector = Some(projector);
        Ok(())
    }

    /// Load MoonViT vision tower and projector weights (`vision_tower.*`,
    /// `mm_projector.*`, or `multi_modal_projector.*`).
    pub fn load_vision_weights(
        &mut self,
        weights: &std::collections::HashMap<String, Array>,
    ) -> Result<LoadReport> {
        let tower = self
            .vision_tower
            .as_mut()
            .ok_or_else(|| Exception::custom("DeepSeek: no MoonViT vision_tower attached"))?;
        let projector = self
            .mm_projector
            .as_mut()
            .ok_or_else(|| Exception::custom("DeepSeek: no MoonViT mm_projector attached"))?;
        let mut report = tower.load_weights(weights)?;
        report += projector.load_weights(weights)?;
        Ok(report)
    }

    /// Multimodal forward pass for `kimi_k25` / `kimi_vl`: encodes variable-aspect-ratio
    /// images (or video clips) through MoonViT + projector, merges them at
    /// `image_token_id` placeholders, and runs the DeepSeek MLA/MoE trunk.
    pub fn forward_multimodal(
        &mut self,
        input_ids: &Array,
        images: &[Array],
        image_token_id: i32,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array> {
        let tower = self
            .vision_tower
            .as_mut()
            .ok_or_else(|| Exception::custom("DeepSeek: no MoonViT vision_tower attached"))?;
        let projector = self
            .mm_projector
            .as_mut()
            .ok_or_else(|| Exception::custom("DeepSeek: no MoonViT mm_projector attached"))?;
        let (feats, grids) = tower.forward_media(images)?;
        let projected = projector.forward_images(&feats, &grids)?;
        let text_embeds = self.model.embed_tokens.forward(input_ids);
        let merged = super::llama4_vision::merge_image_features(
            &text_embeds,
            input_ids,
            &projected,
            image_token_id,
        )?;
        let hidden = self
            .model
            .forward_embeddings_with_caches(&merged, mask, cache, None, None)?;
        Ok(self.lm_head_forward(&hidden))
    }

    /// Replace routed expert stacks with `[1, 1, 1]` placeholders before
    /// loading a checkpoint with `prefer_expert_offload = true`.
    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let DeepSeekMLPType::MoE(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.switch_mlp.top_k);
            }
        }
    }

    /// Project hidden states to vocabulary logits, through the LM head when
    /// the checkpoint has one and the tied embedding otherwise.
    pub fn lm_head_forward(&self, hidden: &Array) -> Array {
        Self::project(&self.lm_head, &self.model.embed_tokens, hidden)
    }

    /// [`Self::lm_head_forward`] over the fields it reads, for callers that
    /// hold another field of the model mutably.
    fn project(
        lm_head: &Option<nn::Linear>,
        embed_tokens: &nn::Embedding,
        hidden: &Array,
    ) -> Array {
        match lm_head {
            Some(lm_head) => lm_head.forward(hidden),
            None => embed_tokens.as_linear(hidden),
        }
    }

    pub fn forward_mtp(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Vec<Array>> {
        let (hidden_final, _) = self.model.forward_with_hidden(input_ids, mask)?;
        let mut all_logits = vec![self.lm_head_forward(&hidden_final)];
        if !self.config.use_mtp {
            return Ok(all_logits);
        }
        let mut h_prev = hidden_final;
        let embeddings = self.model.embed_tokens.forward(input_ids);
        let seq_len = embeddings.dim(1);
        let emb_dtype = embeddings.dtype();
        for (depth_idx, mtp_module) in self.mtp_modules.iter_mut().enumerate() {
            let shift = (depth_idx as i32 + 1).min(seq_len);
            let e_curr = pmetal_runtime::compat::ops::slice_axis_from(&embeddings, 1, shift);
            let pad = pmetal_runtime::compat::ops::zeros_dtype(
                &[embeddings.dim(0), shift, self.config.hidden_size],
                emb_dtype,
            );
            let e_curr_padded = pmetal_runtime::compat::ops::concatenate_axis(&[&e_curr, &pad], 1);
            h_prev = mtp_module.forward(&h_prev, &e_curr_padded, mask)?;
            let normed = self.model.norm.forward(&h_prev);
            all_logits.push(Self::project(
                &self.lm_head,
                &self.model.embed_tokens,
                &normed,
            ));
        }
        Ok(all_logits)
    }
    /// Forward pass returning logits, with an optional KV cache.
    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array> {
        let hidden = self.model.forward(input_ids, mask, cache)?;
        Ok(self.lm_head_forward(&hidden))
    }

    /// [`forward_with_cache`](Self::forward_with_cache) returning the last
    /// position's logits, `[B, 1, vocab]`: the LM head runs on one hidden state
    /// per sequence instead of every prompt token's, for a caller that samples
    /// from the last position alone (a prefill, a decode step).
    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array> {
        let hidden = self.model.forward(input_ids, mask, cache)?;
        Ok(self.lm_head_forward(&last_token_hidden(&hidden)))
    }

    /// [`forward_with_cache`](Self::forward_with_cache) under the name the
    /// cacheless callers know it by.
    pub fn forward(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array> {
        self.forward_with_cache(input_ids, mask, cache)
    }

    /// Forward pass with one rotary position per token; see
    /// [`DeepSeekModel::forward_with_positions`].
    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array> {
        let hidden = self
            .model
            .forward_with_positions(input_ids, mask, positions)?;
        Ok(self.lm_head_forward(&hidden))
    }

    /// Forward pass that records hidden states into a DFlash capture
    /// buffer for every requested layer index.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        capture: &mut pmetal_cache::speculative::SpecCapture,
    ) -> Result<Array> {
        let hidden =
            self.model
                .forward_with_capture(input_ids, mask, cache, None, Some(capture))?;
        Ok(self.lm_head_forward(&hidden))
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        // MLA compressed latent cache: stores only 1 head of k_pe (head_dim =
        // qk_rope_head_dim) and c_kv (value_head_dim = kv_lora_rank) per layer,
        // achieving a 56–71x KV memory reduction over expanded multi-head K/V.
        // When the sparse indexer is enabled, allocate a matching second half
        // of cache slots `[n..2n]` so indexer keys stay inside the same cache
        // transaction as attention K/V (safe for concurrency, forks, rollbacks).
        let n = self.config.num_hidden_layers as usize;
        let rope_dim = self.config.qk_rope_head_dim as usize;
        let lora_rank = self.config.kv_lora_rank as usize;
        let cfg = if self.config.index_topk.is_some() {
            let idx_dim = self.config.index_head_dim.unwrap_or(128).max(2) as usize;
            pmetal_cache::kv_cache::KVCacheConfig::new(2 * n, max_seq_len, 1, rope_dim)
                .with_value_head_dim(lora_rank)
                .with_layer_shapes(move |slot| {
                    if slot < n {
                        (1, rope_dim, lora_rank)
                    } else {
                        (1, idx_dim, 1)
                    }
                })
        } else {
            pmetal_cache::kv_cache::KVCacheConfig::new(n, max_seq_len, 1, rope_dim)
                .with_value_head_dim(lora_rank)
        };
        KVCache::new(cfg)
    }
}

crate::impl_moe_offloadable!(
    DeepSeek,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, DeepSeekMLPType::MoE(b) if b.switch_mlp.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.mlp {
        DeepSeekMLPType::MoE(b) => b.switch_mlp.offloaded_experts(),
        DeepSeekMLPType::Dense(_) => None,
    }),
    attach: |this, experts_dir, options| {
        let expected = this.config.n_routed_experts.unwrap_or(0) as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            this.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    DeepSeekMLPType::MoE(b) => Some((i, &mut b.switch_mlp)),
                    DeepSeekMLPType::Dense(_) => None,
                }),
        )
    },
);

#[cfg(test)]
mod tests {
    use super::*;

    use serial_test::serial;

    fn tiny_deepseek_moe_config() -> DeepSeekConfig {
        // All attention dimensions are proportional to hidden_size=16 so that
        // projection shapes are consistent when the full model is constructed.
        // Without these overrides the inherited defaults (kv_lora_rank=512,
        // q_lora_rank=1536, qk_nope_head_dim=128, v_head_dim=128) produce
        // cache sizes that don't match the actual tensor shapes, causing SIGSEGV
        // in the turboquant Metal kernels.
        DeepSeekConfig {
            vocab_size: 512,
            hidden_size: 16,
            intermediate_size: 32,
            moe_intermediate_size: 24,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(4),
            n_shared_experts: Some(1),
            n_routed_experts: Some(4),
            num_experts_per_tok: 2,
            moe_layer_freq: 1,
            first_k_dense_replace: 0,
            // Attention dimensions: q_head_dim = qk_nope_head_dim + qk_rope_head_dim = 32+32=64.
            // cache head_dim = 64, value_head_dim = 32.
            kv_lora_rank: 8,
            q_lora_rank: Some(16),
            qk_nope_head_dim: 32,
            qk_rope_head_dim: 32,
            v_head_dim: 32,
            ..DeepSeekConfig::default()
        }
    }

    /// A random router bias (zero until a checkpoint loads it), so the
    /// choice of experts below depends on it.
    fn randomize_bias(moe: &mut DeepSeekMoE) {
        let experts = moe.switch_mlp.gate_proj.weight.dim(0);
        moe.gate.e_score_correction_bias = Buffer(pmetal_runtime::compat::random::uniform_range(
            -0.5,
            0.5,
            &[experts],
            Dtype::Float32,
        ));
    }

    fn max_diff(a: &Array, b: &Array) -> f32 {
        let diff = a.subtract(b).abs().max(None);
        diff.eval();
        diff.item::<f32>()
    }

    #[test]
    #[serial]
    fn test_deepseek_moe_matches_reference() {
        let config = tiny_deepseek_moe_config();
        let mut moe = DeepSeekMoE::new(&config).unwrap();
        randomize_bias(&mut moe);
        // 80 tokens x 2 experts: past the point where the dispatch groups the
        // (token, expert) pairs by expert; the parity fixtures (12 tokens) run
        // the router-order path.
        let x = pmetal_runtime::compat::random::uniform_range(
            -1.0,
            1.0,
            &[2, 40, config.hidden_size],
            Dtype::Float32,
        );

        let reference = moe.forward_reference(&x).unwrap();
        let fast = moe.forward(&x).unwrap();
        pmetal_runtime::check_unobserved_error().expect("runtime error");
        assert!(
            max_diff(&fast, &reference) < 1e-4,
            "deepseek MoE drifted from reference"
        );
    }

    /// The experts are the parameters, with nothing derived from them: a
    /// replaced weight is what the next forward runs.
    #[test]
    #[serial]
    fn test_deepseek_moe_runs_the_weights_it_holds() {
        let config = tiny_deepseek_moe_config();
        let mut moe = DeepSeekMoE::new(&config).unwrap();
        let x = pmetal_runtime::compat::random::uniform_range(
            -1.0,
            1.0,
            &[1, 4, config.hidden_size],
            Dtype::Float32,
        );

        let before = moe.forward(&x).unwrap();
        moe.switch_mlp.gate_proj.weight = Array::zeros_f32(&[
            config.n_routed_experts.unwrap(),
            config.moe_intermediate_size,
            config.hidden_size,
        ]);
        let reference = moe.forward_reference(&x).unwrap();
        let after = moe.forward(&x).unwrap();
        assert!(max_diff(&after, &reference) < 1e-4);
        assert!(
            max_diff(&after, &before) > 1e-3,
            "zeroing every gate projection changed nothing"
        );
    }

    /// A config that ties the head to the embedding builds no head, and the
    /// logits are the hidden states against the embedding table: a model that
    /// built one anyway would answer with a head no checkpoint fills.
    #[test]
    #[serial]
    fn test_deepseek_tied_head_projects_through_the_embedding() {
        let mut model = DeepSeek::new(DeepSeekConfig {
            tie_word_embeddings: true,
            ..tiny_deepseek_moe_config()
        })
        .unwrap();
        assert!(model.lm_head.is_none());
        let ids = Array::from_slice(&[1i32, 2, 3], &[1, 3]);
        let hidden = model.model.forward(&ids, None, None).unwrap();
        let want = hidden.matmul(&model.model.embed_tokens.weight.value.t());
        let got = model.forward(&ids, None, None).unwrap();
        let diff = got.subtract(&want).abs().max(None);
        diff.eval();
        assert!(diff.item::<f32>() < 1e-5);
    }

    #[test]
    fn test_deepseek_cache_uses_asymmetric_value_head_dim() {
        let config = DeepSeekConfig::default();
        let model = DeepSeek::new(config.clone()).unwrap();
        let cache = model.create_cache(128);

        assert_eq!(cache.config().num_kv_heads, 1);
        assert_eq!(cache.config().head_dim, config.qk_rope_head_dim as usize);
        assert_eq!(cache.config().value_head_dim, config.kv_lora_rank as usize);
    }

    #[test]
    #[serial]
    fn test_deepseek_latent_cache_matches_uncached_forward() {
        let config = tiny_deepseek_moe_config();
        let mut model = DeepSeek::new(config).unwrap();
        let ids = Array::from_slice(&[1i32, 2, 3, 4], &[1, 4]);
        let full = model.forward(&ids, None, None).unwrap();

        let mut cache = model.create_cache(16);
        let prefill = model
            .forward(
                &Array::from_slice(&[1i32, 2, 3], &[1, 3]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        let decode = model
            .forward(&Array::from_slice(&[4i32], &[1, 1]), None, Some(&mut cache))
            .unwrap();
        let combined = ops::concatenate_axis(&[&prefill, &decode], 1);
        assert!(
            max_diff(&full, &combined) < 1e-4,
            "MLA latent cached prefill+absorbed-decode drifted from uncached forward"
        );
    }

    #[test]
    #[serial]
    fn test_deepseek_forward_with_turboquant_cache_handles_asymmetric_kv_dims() {
        let config = tiny_deepseek_moe_config();
        let mut model = DeepSeek::new(config).unwrap();
        let base_cache = model.create_cache(16);
        let mut cache = KVCache::new(base_cache.config().clone().with_turboquant(4, 3));

        let first = Array::from_slice(&[1i32], &[1, 1]);
        let second = Array::from_slice(&[2i32], &[1, 1]);

        let first_logits = model.forward(&first, None, Some(&mut cache)).unwrap();
        let second_logits = model.forward(&second, None, Some(&mut cache)).unwrap();
        first_logits.eval().unwrap();
        second_logits.eval().unwrap();
        pmetal_runtime::check_unobserved_error().expect("no runtime error");

        assert_eq!(cache.seq_len(), 2);
        assert_eq!(cache.config().num_kv_heads, 1);
        assert_eq!(
            cache.config().head_dim,
            model.config.qk_rope_head_dim as usize
        );
        assert_eq!(
            cache.config().value_head_dim,
            model.config.kv_lora_rank as usize
        );
        assert_eq!(first_logits.dim(0), 1);
        assert_eq!(second_logits.dim(0), 1);
        for (label, t) in [("first", &first_logits), ("second", &second_logits)] {
            let vals = t.as_slice::<f32>().to_vec();
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "{label} logits non-finite"
            );
            assert!(vals.iter().any(|&v| v != 0.0), "{label} logits all zero");
        }
    }

    #[test]
    #[serial]
    fn test_deepseek_sparse_indexer_selects_causal_topk_and_matches_cache() {
        let mut cfg = tiny_deepseek_moe_config();
        cfg.model_type = "deepseek_v32".to_string();
        cfg.index_topk = Some(3);
        cfg.index_n_heads = Some(2);
        cfg.index_head_dim = Some(8);
        let vocab = cfg.vocab_size;
        let mut model = DeepSeek::new(cfg).unwrap();
        let ids = Array::from_slice(&[1i32, 2, 3, 4, 5, 6], &[1, 6]);
        let full = model.forward(&ids, None, None).unwrap();
        full.eval();
        assert_eq!(full.shape(), &[1, 6, vocab]);

        let mut cache = model.create_cache(16);
        let pre = model
            .forward(
                &Array::from_slice(&[1i32, 2, 3, 4, 5], &[1, 5]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        let dec = model
            .forward(&Array::from_slice(&[6i32], &[1, 1]), None, Some(&mut cache))
            .unwrap();
        let combined = ops::concatenate_axis(&[&pre, &dec], 1);
        assert!(
            max_diff(&full, &combined) < 1e-4,
            "DeepSeek sparse indexer prefill+decode drifted from uncached forward"
        );
    }

    #[test]
    #[serial]
    fn test_deepseek_indexer_isolation_across_concurrent_caches_and_rollback() {
        let mut cfg = tiny_deepseek_moe_config();
        cfg.model_type = "deepseek_v32".to_string();
        cfg.index_topk = Some(2);
        cfg.index_n_heads = Some(2);
        cfg.index_head_dim = Some(8);
        let mut model = DeepSeek::new(cfg).unwrap();

        // Interleave two completely independent requests A and B on the same model.
        let mut cache_a = model.create_cache(16);
        let mut cache_b = model.create_cache(16);
        let _ = model
            .forward(
                &Array::from_slice(&[1i32, 2, 3, 4], &[1, 4]),
                None,
                Some(&mut cache_a),
            )
            .unwrap();
        let _ = model
            .forward(
                &Array::from_slice(&[10i32, 11, 12, 13], &[1, 4]),
                None,
                Some(&mut cache_b),
            )
            .unwrap();
        let out_a = model
            .forward(
                &Array::from_slice(&[5i32], &[1, 1]),
                None,
                Some(&mut cache_a),
            )
            .unwrap();

        // Reference: fresh cache running only sequence A.
        let mut ref_cache = model.create_cache(16);
        let _ = model
            .forward(
                &Array::from_slice(&[1i32, 2, 3, 4], &[1, 4]),
                None,
                Some(&mut ref_cache),
            )
            .unwrap();
        let ref_a = model
            .forward(
                &Array::from_slice(&[5i32], &[1, 1]),
                None,
                Some(&mut ref_cache),
            )
            .unwrap();
        assert!(
            max_diff(&out_a, &ref_a) < 1e-4,
            "interleaved request B corrupted request A indexer state"
        );
    }

    #[test]
    #[serial]
    fn test_deepseek_quantized_kv_b_proj_absorbed_mla_decode() {
        let mut cfg = tiny_deepseek_moe_config();
        cfg.kv_lora_rank = 32;
        cfg.qk_nope_head_dim = 32;
        cfg.qk_rope_head_dim = 32;
        cfg.v_head_dim = 32;
        let mut model = DeepSeek::new(cfg).unwrap();
        for layer in &mut model.model.layers {
            layer
                .self_attn
                .kv_b_proj
                .quantize(pmetal_runtime::native_weight::QuantParams {
                    group_size: 32,
                    bits: 8,
                    mode: pmetal_runtime::QuantizedMode::Affine,
                })
                .unwrap();
        }
        let mut cache = model.create_cache(16);
        let pre = model
            .forward(
                &Array::from_slice(&[1i32, 2, 3], &[1, 3]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        let dec = model
            .forward(&Array::from_slice(&[4i32], &[1, 1]), None, Some(&mut cache))
            .unwrap();
        pre.eval();
        dec.eval();
        assert_eq!(dec.shape(), &[1, 1, 512]);
        assert!(dec.as_slice::<f32>().iter().all(|v| v.is_finite()));
    }

    #[test]
    #[serial]
    fn test_kimi_k2_config_routing_rope_and_forward() {
        let json = r#"{
            "model_type": "kimi_k2",
            "vocab_size": 512,
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "n_shared_experts": 1,
            "n_routed_experts": 4,
            "routed_scaling_factor": 2.827,
            "kv_lora_rank": 32,
            "q_lora_rank": 32,
            "qk_rope_head_dim": 16,
            "v_head_dim": 16,
            "qk_nope_head_dim": 16,
            "norm_topk_prob": true,
            "n_group": 1,
            "topk_group": 1,
            "num_experts_per_tok": 2,
            "moe_layer_freq": 1,
            "first_k_dense_replace": 1,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-5,
            "rope_theta": 50000.0,
            "rope_scaling": {
                "type": "yarn",
                "factor": 32.0,
                "original_max_position_embeddings": 4096,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0
            },
            "attention_bias": false,
            "tie_word_embeddings": false
        }"#;
        let cfg = DeepSeekConfig::from_config_json(json).unwrap();
        assert_eq!(cfg.model_type, "kimi_k2");
        let routing = cfg.routing();
        assert_eq!(routing.scoring, ScoringFunc::Sigmoid);
        assert_eq!(routing.method, TopkMethod::NoauxTc);
        assert_eq!(routing.top_k, 2);
        assert!(!cfg.is_moe_layer(0));
        assert!(cfg.is_moe_layer(1));
        assert!(cfg.rotary(true).is_ok());

        let mut model = DeepSeek::new(cfg).unwrap();
        let ids = Array::from_slice(&[1i32, 2, 3, 4], &[1, 4]);
        let logits = model.forward(&ids, None, None).unwrap();
        logits.eval();
        assert_eq!(logits.shape(), &[1, 4, 512]);
        assert!(logits.as_slice::<f32>().iter().all(|v| v.is_finite()));
    }

    #[test]
    #[serial]
    fn test_kimi_vl_and_k25_multimodal_forward_and_kv_decode() {
        let mut cfg = tiny_deepseek_moe_config();
        cfg.model_type = "kimi_k25".to_string();
        let mut model = DeepSeek::new_for_loading(cfg).unwrap();
        assert!(!model.has_vision());

        let vcfg = MoonViTConfig {
            patch_size: 4,
            init_pos_emb_height: 4,
            init_pos_emb_width: 4,
            init_pos_emb_time: Some(4),
            num_attention_heads: 4,
            num_hidden_layers: 1,
            hidden_size: 16,
            intermediate_size: 32,
            in_channels: 3,
            merge_kernel_size: [2, 2],
            rope_theta: 10_000.0,
            layer_norm_eps: 1e-5,
            text_hidden_size: model.config.hidden_size,
        };
        model.attach_vision(vcfg).unwrap();
        assert!(model.has_vision());

        // 8x8 image -> 2x2 patches -> 2x2 merge -> 1 visual token.
        let image = pmetal_runtime::compat::random::normal(&[1, 3, 8, 8], Dtype::Float32);
        let img_tok = 99i32;
        let prefill_ids = Array::from_slice(&[1i32, img_tok, 2, 3], &[1, 4]);
        let next_id = Array::from_slice(&[4i32], &[1, 1]);
        let full_ids = Array::from_slice(&[1i32, img_tok, 2, 3, 4], &[1, 5]);

        let full = model
            .forward_multimodal(&full_ids, std::slice::from_ref(&image), img_tok, None, None)
            .unwrap();
        let mut cache = model.create_cache(16);
        let prefill = model
            .forward_multimodal(&prefill_ids, &[image], img_tok, None, Some(&mut cache))
            .unwrap();
        let decode = model
            .forward(&next_id, None, Some(&mut cache))
            .unwrap();
        let combined = ops::concatenate_axis(&[&prefill, &decode], 1);
        assert!(
            max_diff(&full, &combined) < 1e-4,
            "kimi_k25 multimodal prefill + text KV decode drifted from full multimodal forward"
        );

        assert_eq!(
            sanitize_deepseek_key("language_model.model.layers.0.self_attn.o_proj.weight"),
            Some("model.layers.0.self_attn.o_proj.weight".to_string())
        );
        assert_eq!(
            sanitize_deepseek_key("vision_tower.patch_embed.proj.weight"),
            None
        );
        assert_eq!(sanitize_deepseek_key("mm_projector.linear_1.weight"), None);
        assert_eq!(
            sanitize_deepseek_key("multi_modal_projector.linear_1.weight"),
            None
        );
    }
}
