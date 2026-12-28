//! Configuration for DeepSeek-V4 and DeepSeek-V4.1 Flash architectures.
//!
//! Supports both:
//! - **DeepSeek-V4**: Manifold-Constrained Hyper-Connections (mHC), mixed
//!   `sliding_attention` / `compressed_sparse_attention` /
//!   `heavily_compressed_attention` layers, shared `K=V` MQA, optional
//!   low-rank `q_a_proj`/`q_b_proj` and `o_a_proj`/`o_b_proj`.
//! - **DeepSeek-V4.1 Flash**: Multi-Latent Attention (MLA) with sparse
//!   indexer (`mla_sparse` / `mla`), cross-layer compressed KV & index
//!   sharing (`kv_shared_source_layer`), `sqrtsoftplus` expert scoring,
//!   hashed n-gram Engram tables, `hash_moe` bootstrap routing, and MTP.

use pmetal_native_models::deepseek_native::{ScoringFunc, TopkMethod};
use pmetal_runtime::compat::Exception;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::common::rotary::rotary_embedding;
use crate::traits::ModelConfig;

/// Attention variant assigned to a decoder layer via `layer_types`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeepSeekV4LayerKind {
    /// Sliding-window attention with shared `K=V` MQA or standard GQA.
    SlidingAttention,
    /// Compressed sparse attention (pooled KV or MLA latent + `DeepseekSparseIndexer`).
    CompressedSparseAttention,
    /// MLA sparse attention (latent KV + `DeepseekSparseIndexer`).
    MlaSparse,
    /// Heavily compressed attention (coarse pooled KV with `heavy_pool_size`).
    HeavilyCompressedAttention,
    /// Full unpooled attention (MLA when `use_mla`, else shared-KV MQA or GQA).
    FullAttention,
    /// Explicit full MLA layer.
    Mla,
}

impl DeepSeekV4LayerKind {
    /// Parse a string entry from `config.layer_types`.
    pub fn parse(raw: &str) -> Result<Self, Exception> {
        match raw {
            "sliding_attention" => Ok(Self::SlidingAttention),
            "compressed_sparse_attention" => Ok(Self::CompressedSparseAttention),
            "mla_sparse" => Ok(Self::MlaSparse),
            "heavily_compressed_attention" => Ok(Self::HeavilyCompressedAttention),
            "full_attention" => Ok(Self::FullAttention),
            "mla" => Ok(Self::Mla),
            other => Err(Exception::custom(format!(
                "deepseek_v4: unsupported layer_type '{other}'"
            ))),
        }
    }

    /// True if this layer uses latent MLA compression (`kv_a_proj_with_mqa` / `kv_b_proj`).
    pub fn forces_mla(self) -> bool {
        matches!(self, Self::MlaSparse | Self::Mla)
    }

    /// True if this layer uses `DeepseekSparseIndexer` when `index_topk` is configured.
    pub fn uses_sparse_indexer(self) -> bool {
        matches!(self, Self::CompressedSparseAttention | Self::MlaSparse)
    }

    /// True if this layer pools KV entries into blocks.
    pub fn is_pooled(self) -> bool {
        matches!(
            self,
            Self::CompressedSparseAttention | Self::HeavilyCompressedAttention
        )
    }

    /// True if this layer is a sliding-window local attention layer.
    pub fn is_sliding(self) -> bool {
        matches!(self, Self::SlidingAttention)
    }
}

/// Expert scoring function for DeepSeek-V4 / V4.1 routers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeepSeekV4ScoringFunc {
    /// DeepSeek-V4.1 Flash: `sqrt(softplus(x))` computed in float32.
    Sqrtsoftplus,
    /// DeepSeek-V3: independent sigmoid per expert.
    Sigmoid,
    /// DeepSeek-V2: softmax over all experts.
    Softmax,
}

impl DeepSeekV4ScoringFunc {
    /// Convert to [`ScoringFunc`] when delegating sigmoid/softmax routing to
    /// [`pmetal_native_models::deepseek_native::DeepseekRouting`].
    pub fn as_native(self) -> Option<ScoringFunc> {
        match self {
            Self::Sigmoid => Some(ScoringFunc::Sigmoid),
            Self::Softmax => Some(ScoringFunc::Softmax),
            Self::Sqrtsoftplus => None,
        }
    }
}

/// DeepSeek-V4 / DeepSeek-V4.1 Flash model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepSeekV4Config {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    #[serde(default = "default_moe_intermediate_size")]
    pub moe_intermediate_size: i32,
    #[serde(default = "default_num_layers")]
    pub num_hidden_layers: i32,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: i32,
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    #[serde(default)]
    pub head_dim: Option<i32>,

    // ---- Attention geometry (shared K=V MQA / GQA / MLA) ----
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub shared_kv_mqa: bool,
    #[serde(default)]
    pub use_mla: bool,
    #[serde(default)]
    pub use_qk_norm: bool,
    #[serde(default = "default_kv_lora_rank")]
    pub kv_lora_rank: i32,
    #[serde(default)]
    pub q_lora_rank: Option<i32>,
    #[serde(default)]
    pub o_lora_rank: Option<i32>,
    #[serde(default = "default_qk_nope_head_dim")]
    pub qk_nope_head_dim: i32,
    #[serde(default = "default_qk_rope_head_dim")]
    pub qk_rope_head_dim: i32,
    #[serde(default = "default_v_head_dim")]
    pub v_head_dim: i32,

    // ---- Hybrid layer schedule & KV pooling ----
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "default_pool_size")]
    pub pool_size: i32,
    #[serde(default = "default_heavy_pool_size")]
    pub heavy_pool_size: i32,
    #[serde(default)]
    pub sliding_window: Option<i32>,

    // ---- Sparse attention indexer ----
    #[serde(default)]
    pub index_topk: Option<i32>,
    #[serde(default)]
    pub index_n_heads: Option<i32>,
    #[serde(default)]
    pub index_head_dim: Option<i32>,

    // ---- Cross-layer compressed KV & index sharing ----
    /// Explicit per-layer donor index (`kv_shared_source_layers[i] = Some(donor)`).
    #[serde(default)]
    pub kv_shared_source_layers: Option<Vec<Option<usize>>>,
    /// Trailing count of layers that share KV/index state from earlier donor layers
    /// (Gemma 4 convention: last `num_kv_shared_layers` reuse the latest matching-type donor).
    #[serde(default)]
    pub num_kv_shared_layers: usize,
    /// When true, shared-KV followers also reuse the donor's sparse indexer state.
    #[serde(default = "default_true")]
    pub share_index_with_kv: bool,

    // ---- Manifold-Constrained Hyper-Connections (mHC) ----
    /// Number of parallel residual streams (`M`). Set to `1` to disable multi-stream expansion.
    #[serde(default = "default_hc_mult")]
    pub hc_mult: i32,
    /// Sinkhorn-Knopp normalization iterations for doubly-stochastic `h_res`.
    #[serde(default = "default_hc_sinkhorn_iters")]
    pub hc_sinkhorn_iters: usize,
    /// Numerical stability epsilon for Sinkhorn-Knopp.
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f32,

    // ---- MoE & Routing ----
    #[serde(default)]
    pub n_routed_experts: Option<i32>,
    #[serde(default)]
    pub n_shared_experts: Option<i32>,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_scoring_func")]
    pub scoring_func: DeepSeekV4ScoringFunc,
    #[serde(default = "default_topk_method")]
    pub topk_method: TopkMethod,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_one")]
    pub n_group: i32,
    #[serde(default = "default_one")]
    pub topk_group: i32,
    #[serde(default = "default_one")]
    pub moe_layer_freq: i32,
    #[serde(default)]
    pub first_k_dense_replace: i32,
    /// Layers using deterministic `tid2eid` hash routing (`hash_moe`).
    #[serde(default)]
    pub hash_moe_layers: Vec<usize>,
    #[serde(default)]
    pub use_hash_moe: bool,

    // ---- Engram hashed n-gram memory tables ----
    #[serde(default)]
    pub engram_layers: Vec<usize>,
    #[serde(default = "default_engram_ngram_size")]
    pub engram_ngram_size: i32,
    #[serde(default = "default_engram_heads_per_ngram")]
    pub engram_heads_per_ngram: i32,
    #[serde(default)]
    pub engram_embed_dim: Option<i32>,
    #[serde(default = "default_engram_vocab_base")]
    pub engram_vocab_size_base: i64,
    #[serde(default)]
    pub engram_vocab_sizes: Option<Vec<i64>>,
    #[serde(default = "default_engram_divisible_by")]
    pub engram_vocab_size_divisible_by: i64,
    #[serde(default = "default_engram_conv_kernel")]
    pub engram_conv_kernel_size: i32,
    #[serde(default)]
    pub engram_seed: i64,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,

    // ---- Embeddings, Norms, RoPE ----
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // ---- Multi-Token Prediction (MTP) ----
    #[serde(default)]
    pub use_mtp: bool,
    #[serde(default)]
    pub num_nextn_predict_layers: i32,
    #[serde(default)]
    pub mtp_hidden_size: Option<i32>,
    #[serde(default = "default_mtp_loss_weight")]
    pub mtp_loss_weight: f32,
}

fn default_model_type() -> String {
    "deepseek_v4".to_string()
}
fn default_vocab_size() -> i32 {
    129_280
}
fn default_hidden_size() -> i32 {
    4096
}
fn default_intermediate_size() -> i32 {
    11_008
}
fn default_moe_intermediate_size() -> i32 {
    2048
}
fn default_num_layers() -> i32 {
    32
}
fn default_num_heads() -> i32 {
    32
}
fn default_kv_lora_rank() -> i32 {
    512
}
fn default_qk_nope_head_dim() -> i32 {
    128
}
fn default_qk_rope_head_dim() -> i32 {
    64
}
fn default_v_head_dim() -> i32 {
    128
}
fn default_pool_size() -> i32 {
    4
}
fn default_heavy_pool_size() -> i32 {
    128
}
fn default_hc_mult() -> i32 {
    4
}
fn default_hc_sinkhorn_iters() -> usize {
    20
}
fn default_hc_eps() -> f32 {
    1e-6
}
fn default_num_experts_per_tok() -> i32 {
    6
}
fn default_routed_scaling_factor() -> f32 {
    1.0
}
fn default_scoring_func() -> DeepSeekV4ScoringFunc {
    DeepSeekV4ScoringFunc::Sqrtsoftplus
}
fn default_topk_method() -> TopkMethod {
    TopkMethod::NoauxTc
}
fn default_engram_ngram_size() -> i32 {
    3
}
fn default_engram_heads_per_ngram() -> i32 {
    4
}
fn default_engram_vocab_base() -> i64 {
    65_536
}
fn default_engram_divisible_by() -> i64 {
    64
}
fn default_engram_conv_kernel() -> i32 {
    4
}
fn default_max_position_embeddings() -> i32 {
    131_072
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_mtp_loss_weight() -> f32 {
    0.1
}
fn default_one() -> i32 {
    1
}
fn default_true() -> bool {
    true
}

impl Default for DeepSeekV4Config {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            moe_intermediate_size: default_moe_intermediate_size(),
            num_hidden_layers: default_num_layers(),
            num_attention_heads: default_num_heads(),
            num_key_value_heads: Some(1),
            head_dim: None,
            attention_bias: false,
            shared_kv_mqa: true,
            use_mla: false,
            use_qk_norm: false,
            kv_lora_rank: default_kv_lora_rank(),
            q_lora_rank: None,
            o_lora_rank: None,
            qk_nope_head_dim: default_qk_nope_head_dim(),
            qk_rope_head_dim: default_qk_rope_head_dim(),
            v_head_dim: default_v_head_dim(),
            layer_types: Vec::new(),
            pool_size: default_pool_size(),
            heavy_pool_size: default_heavy_pool_size(),
            sliding_window: None,
            index_topk: None,
            index_n_heads: None,
            index_head_dim: None,
            kv_shared_source_layers: None,
            num_kv_shared_layers: 0,
            share_index_with_kv: true,
            hc_mult: default_hc_mult(),
            hc_sinkhorn_iters: default_hc_sinkhorn_iters(),
            hc_eps: default_hc_eps(),
            n_routed_experts: Some(8),
            n_shared_experts: Some(1),
            num_experts_per_tok: 2,
            routed_scaling_factor: default_routed_scaling_factor(),
            scoring_func: default_scoring_func(),
            topk_method: default_topk_method(),
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
            moe_layer_freq: 1,
            first_k_dense_replace: 0,
            hash_moe_layers: Vec::new(),
            use_hash_moe: false,
            engram_layers: Vec::new(),
            engram_ngram_size: default_engram_ngram_size(),
            engram_heads_per_ngram: default_engram_heads_per_ngram(),
            engram_embed_dim: None,
            engram_vocab_size_base: default_engram_vocab_base(),
            engram_vocab_sizes: None,
            engram_vocab_size_divisible_by: default_engram_divisible_by(),
            engram_conv_kernel_size: default_engram_conv_kernel(),
            engram_seed: 0,
            eos_token_id: None,
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            rope_scaling: None,
            rope_parameters: None,
            tie_word_embeddings: false,
            use_mtp: false,
            num_nextn_predict_layers: 0,
            mtp_hidden_size: None,
            mtp_loss_weight: default_mtp_loss_weight(),
        }
    }
}

impl DeepSeekV4Config {
    /// Parse a checkpoint `config.json`, unwrapping nested `text_config` and
    /// `rope_parameters` cleanly.
    pub fn from_config_json(content: &str) -> Result<Self, Exception> {
        let mut value = crate::dispatcher::config_value(content)
            .map_err(|e| Exception::custom(format!("deepseek_v4 config JSON error: {e}")))?;

        if let Some(text_cfg) = value
            .get("text_config")
            .and_then(|v| v.as_object())
            .cloned()
        {
            let mut merged = serde_json::Map::new();
            if let Some(root) = value.as_object() {
                for (k, v) in root {
                    if k != "text_config" {
                        merged.insert(k.clone(), v.clone());
                    }
                }
            }
            for (k, v) in text_cfg {
                merged.insert(k, v);
            }
            value = serde_json::Value::Object(merged);
        }

        if let Some(params) = value
            .get("rope_parameters")
            .and_then(|v| v.as_object())
            .cloned()
            && let Some(obj) = value.as_object_mut()
        {
            if !obj.contains_key("rope_theta")
                && let Some(theta) = params.get("rope_theta")
            {
                obj.insert("rope_theta".to_string(), theta.clone());
            }
            if !obj.contains_key("rope_scaling") && params.contains_key("rope_type") {
                obj.insert(
                    "rope_scaling".to_string(),
                    serde_json::Value::Object(params),
                );
            }
        }

        let cfg: Self = serde_json::from_value(value)
            .map_err(|e| Exception::custom(format!("deepseek_v4 config decode error: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Query head dimension (`qk_nope_head_dim + qk_rope_head_dim` for MLA, or `head_dim`).
    pub fn q_head_dim(&self) -> i32 {
        if self.use_mla {
            self.qk_nope_head_dim + self.qk_rope_head_dim
        } else {
            self.head_dim
                .unwrap_or(self.qk_nope_head_dim + self.qk_rope_head_dim)
        }
    }

    /// Value head dimension.
    pub fn value_head_dim(&self) -> i32 {
        if self.use_mla {
            self.v_head_dim
        } else {
            self.q_head_dim()
        }
    }

    /// Number of KV heads for non-MLA, non-shared-MQA layers.
    pub fn num_kv_heads(&self) -> i32 {
        if self.shared_kv_mqa {
            1
        } else {
            self.num_key_value_heads.unwrap_or(self.num_attention_heads)
        }
    }

    /// Resolve the attention kind for `layer_idx`.
    pub fn layer_kind(&self, layer_idx: usize) -> Result<DeepSeekV4LayerKind, Exception> {
        if let Some(raw) = self.layer_types.get(layer_idx) {
            DeepSeekV4LayerKind::parse(raw)
        } else if self.use_mla {
            if self.index_topk.is_some() {
                Ok(DeepSeekV4LayerKind::MlaSparse)
            } else {
                Ok(DeepSeekV4LayerKind::Mla)
            }
        } else {
            Ok(DeepSeekV4LayerKind::FullAttention)
        }
    }

    /// Whether `layer_idx` uses latent MLA compression.
    pub fn layer_uses_mla(&self, layer_idx: usize) -> Result<bool, Exception> {
        let kind = self.layer_kind(layer_idx)?;
        Ok(self.use_mla || kind.forces_mla())
    }

    /// Whether `layer_idx` is a shared-KV consumer, returning its donor layer index.
    pub fn kv_shared_source_layer(&self, layer_idx: usize) -> Option<usize> {
        if let Some(explicit) = &self.kv_shared_source_layers {
            return explicit.get(layer_idx).copied().flatten();
        }
        let n_layers = self.num_hidden_layers.max(0) as usize;
        if self.num_kv_shared_layers == 0 || self.num_kv_shared_layers >= n_layers {
            return None;
        }
        let first_shared = n_layers - self.num_kv_shared_layers;
        if layer_idx < first_shared {
            return None;
        }
        let target_kind = self.layer_kind(layer_idx).ok()?;
        (0..first_shared)
            .rev()
            .find(|&candidate| self.layer_kind(candidate).ok() == Some(target_kind))
    }

    /// Whether `layer_idx` should use a routed MoE block rather than a dense SwiGLU MLP.
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        let n_experts = self.n_routed_experts.unwrap_or(0);
        n_experts > 0
            && self.moe_layer_freq > 0
            && (layer_idx as i32) >= self.first_k_dense_replace
            && (layer_idx as i32) % self.moe_layer_freq == 0
    }

    /// Whether `layer_idx` uses deterministic `tid2eid` hash-MoE routing.
    pub fn is_hash_moe_layer(&self, layer_idx: usize) -> bool {
        self.use_hash_moe && self.hash_moe_layers.contains(&layer_idx)
    }

    /// Whether `layer_idx` carries an Engram n-gram memory module.
    pub fn has_engram_layer(&self, layer_idx: usize) -> bool {
        self.engram_layers.contains(&layer_idx)
    }

    /// Index of `layer_idx` within `engram_layers` (for distinct per-layer hash seeds).
    pub fn engram_index_of(&self, layer_idx: usize) -> Option<usize> {
        self.engram_layers.iter().position(|&l| l == layer_idx)
    }

    /// Number of Engram hash heads across orders `2..=engram_ngram_size`.
    pub fn engram_heads(&self) -> i32 {
        (self.engram_ngram_size - 1).max(0) * self.engram_heads_per_ngram.max(0)
    }

    /// Total projected embedding width for Engram layers.
    pub fn engram_embed_dim(&self) -> i32 {
        self.engram_embed_dim.unwrap_or(self.hidden_size)
    }

    /// Extract the primary EOS token id from JSON scalar or array form.
    pub fn eos_id(&self) -> Option<i64> {
        match self.eos_token_id.as_ref()? {
            serde_json::Value::Number(n) => n.as_i64(),
            serde_json::Value::Array(arr) => arr.first().and_then(|v| v.as_i64()),
            _ => None,
        }
    }

    /// Build the interleaved rotary embedding for `dims` rotary dimensions.
    pub fn rotary_with_dims(
        &self,
        dims: i32,
        traditional: bool,
    ) -> Result<RotaryEmbedding, Exception> {
        let dims = dims.max(2);
        rotary_embedding(
            &self.model_type,
            dims,
            RopeConfig {
                rope_theta: Some(self.rope_theta as f64),
                rope_scaling: self.rope_scaling.as_ref(),
                rope_parameters: self.rope_parameters.as_ref(),
                partial_rotary_factor: None,
                max_position_embeddings: Some(self.max_position_embeddings as f64),
                original_max_position_embeddings: None,
            },
            1.0,
            traditional,
        )
    }

    /// Validate structural invariants before constructing layers.
    pub fn validate(&self) -> Result<(), Exception> {
        if self.vocab_size <= 0 {
            return Err(Exception::custom("deepseek_v4: vocab_size must be > 0"));
        }
        if self.hidden_size <= 0 {
            return Err(Exception::custom("deepseek_v4: hidden_size must be > 0"));
        }
        if self.num_hidden_layers <= 0 {
            return Err(Exception::custom(
                "deepseek_v4: num_hidden_layers must be > 0",
            ));
        }
        if self.num_attention_heads <= 0 {
            return Err(Exception::custom(
                "deepseek_v4: num_attention_heads must be > 0",
            ));
        }
        if self.hc_mult <= 0 {
            return Err(Exception::custom("deepseek_v4: hc_mult must be >= 1"));
        }
        if self.hc_sinkhorn_iters == 0 {
            return Err(Exception::custom(
                "deepseek_v4: hc_sinkhorn_iters must be >= 1",
            ));
        }
        if !self.hc_eps.is_finite() || self.hc_eps <= 0.0 {
            return Err(Exception::custom(
                "deepseek_v4: hc_eps must be finite and > 0",
            ));
        }
        if self.pool_size <= 0 || self.heavy_pool_size <= 0 {
            return Err(Exception::custom(
                "deepseek_v4: pool_size and heavy_pool_size must be >= 1",
            ));
        }
        if self.qk_rope_head_dim < 0 || self.qk_rope_head_dim % 2 != 0 {
            return Err(Exception::custom(
                "deepseek_v4: qk_rope_head_dim must be non-negative and even",
            ));
        }
        let n_layers = self.num_hidden_layers as usize;
        if !self.layer_types.is_empty() && self.layer_types.len() != n_layers {
            return Err(Exception::custom(format!(
                "deepseek_v4: layer_types len {} != num_hidden_layers {n_layers}",
                self.layer_types.len()
            )));
        }
        for (i, raw) in self.layer_types.iter().enumerate() {
            DeepSeekV4LayerKind::parse(raw).map_err(|_| {
                Exception::custom(format!("deepseek_v4: invalid layer_types[{i}] = '{raw}'"))
            })?;
        }
        if self.q_head_dim() <= 0 || self.qk_rope_head_dim > self.q_head_dim() {
            return Err(Exception::custom(
                "deepseek_v4: qk_rope_head_dim must be <= q_head_dim",
            ));
        }
        if self.use_mla && self.kv_lora_rank <= 0 {
            return Err(Exception::custom(
                "deepseek_v4: kv_lora_rank must be > 0 when use_mla is true",
            ));
        }
        if !self.shared_kv_mqa && self.num_attention_heads % self.num_kv_heads().max(1) != 0 {
            return Err(Exception::custom(
                "deepseek_v4: num_attention_heads must be divisible by num_key_value_heads",
            ));
        }
        if let Some(explicit) = &self.kv_shared_source_layers {
            if explicit.len() != n_layers {
                return Err(Exception::custom(format!(
                    "deepseek_v4: kv_shared_source_layers len {} != num_hidden_layers {n_layers}",
                    explicit.len()
                )));
            }
            for (i, src) in explicit.iter().enumerate() {
                if let Some(donor) = *src {
                    if donor >= i {
                        return Err(Exception::custom(format!(
                            "deepseek_v4: layer {i} cannot share KV from layer {donor} (must be < {i})"
                        )));
                    }
                    if explicit.get(donor).copied().flatten().is_some() {
                        return Err(Exception::custom(format!(
                            "deepseek_v4: layer {i} cannot chain KV sharing through follower layer {donor}"
                        )));
                    }
                }
            }
        }
        if self.num_kv_shared_layers >= n_layers {
            return Err(Exception::custom(format!(
                "deepseek_v4: num_kv_shared_layers ({}) must be < num_hidden_layers ({n_layers})",
                self.num_kv_shared_layers
            )));
        }
        if let Some(n_experts) = self.n_routed_experts
            && n_experts > 0
        {
            if self.num_experts_per_tok <= 0 || self.num_experts_per_tok > n_experts {
                return Err(Exception::custom(format!(
                    "deepseek_v4: num_experts_per_tok ({}) must be in 1..={n_experts}",
                    self.num_experts_per_tok
                )));
            }
            if self.topk_method != TopkMethod::Greedy {
                if self.n_group <= 0 || n_experts % self.n_group != 0 {
                    return Err(Exception::custom(format!(
                        "deepseek_v4: n_routed_experts ({n_experts}) not divisible by n_group ({})",
                        self.n_group
                    )));
                }
                if self.topk_group <= 0 || self.topk_group > self.n_group {
                    return Err(Exception::custom(format!(
                        "deepseek_v4: topk_group ({}) must be in 1..={}",
                        self.topk_group, self.n_group
                    )));
                }
                let max_sel = self.topk_group * (n_experts / self.n_group);
                if self.num_experts_per_tok > max_sel {
                    return Err(Exception::custom(format!(
                        "deepseek_v4: num_experts_per_tok ({}) exceeds kept group capacity ({max_sel})",
                        self.num_experts_per_tok
                    )));
                }
            }
        }
        if !self.engram_layers.is_empty() {
            if self.engram_ngram_size < 2 || self.engram_heads_per_ngram <= 0 {
                return Err(Exception::custom(
                    "deepseek_v4: engram_ngram_size must be >= 2 and engram_heads_per_ngram >= 1",
                ));
            }
            if self.engram_conv_kernel_size <= 0 {
                return Err(Exception::custom(
                    "deepseek_v4: engram_conv_kernel_size must be >= 1",
                ));
            }
            let heads = self.engram_heads();
            if self.engram_embed_dim() % heads.max(1) != 0 {
                return Err(Exception::custom(
                    "deepseek_v4: engram_embed_dim must be divisible by total engram heads",
                ));
            }
        }
        Ok(())
    }
}

impl ModelConfig for DeepSeekV4Config {
    fn model_type(&self) -> &str {
        &self.model_type
    }
    fn vocab_size(&self) -> i32 {
        self.vocab_size
    }
    fn hidden_size(&self) -> i32 {
        self.hidden_size
    }
    fn intermediate_size(&self) -> i32 {
        self.intermediate_size
    }
    fn num_hidden_layers(&self) -> i32 {
        self.num_hidden_layers
    }
    fn num_attention_heads(&self) -> i32 {
        self.num_attention_heads
    }
    fn num_kv_heads(&self) -> i32 {
        self.num_kv_heads()
    }
    fn head_dim(&self) -> i32 {
        self.q_head_dim()
    }
    fn max_position_embeddings(&self) -> i32 {
        self.max_position_embeddings
    }
    fn norm_eps(&self) -> f32 {
        self.rms_norm_eps
    }
    fn rope_theta(&self) -> f32 {
        self.rope_theta
    }
    fn tie_word_embeddings(&self) -> bool {
        self.tie_word_embeddings
    }
}
