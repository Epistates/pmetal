//! Configuration for Kimi-Linear (`kimi_linear`) and Kimi-K3 (`kimi_k3`, `kimi_k31`)
//! hybrid KDA + MLA + MoE models (with optional Block AttnRes and MoonViT).

use pmetal_runtime::compat::Exception;
use pmetal_native_models::deepseek_native::{ScoringFunc, TopkMethod};
use serde::{Deserialize, Serialize};

use crate::architectures::deepseek::DeepSeekConfig;
use crate::architectures::moonvit_vision::MoonViTConfig;
use crate::traits::ModelConfig;

fn default_model_type() -> String {
    "kimi_linear".to_string()
}
fn default_vocab_size() -> i32 {
    163_840
}
fn default_hidden_size() -> i32 {
    2304
}
fn default_intermediate_size() -> i32 {
    9216
}
fn default_moe_intermediate_size() -> i32 {
    1024
}
fn default_num_hidden_layers() -> i32 {
    27
}
fn default_num_attention_heads() -> i32 {
    32
}
fn default_max_position_embeddings() -> i32 {
    1_048_576
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_conv_kernel_size() -> i32 {
    4
}
fn default_full_attention_interval() -> usize {
    4
}
fn default_attn_res_block_size() -> usize {
    8
}
fn default_one_i32() -> i32 {
    1
}
fn default_true() -> bool {
    true
}
fn default_routed_scaling() -> f32 {
    2.446
}

/// Nested `linear_attn_config` object from Hugging Face Kimi-Linear / Kimi-K3 configs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KimiLinearAttnConfig {
    /// Number of KDA heads (`Hv == Hk`).
    #[serde(default)]
    pub num_heads: Option<i32>,
    /// Per-head KDA dimension (`Dk == Dv`).
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Depthwise causal short convolution kernel size.
    #[serde(default = "default_conv_kernel_size")]
    pub short_conv_kernel_size: i32,
    /// Optional 1-indexed list of layers using full MLA instead of KDA
    /// (matches `moonshotai/Kimi-Linear-48B-A3B-Instruct`).
    #[serde(default)]
    pub full_attn_layers: Vec<usize>,
    /// Optional explicit list of layers using KDA (1-indexed if any value equals
    /// `num_hidden_layers`, otherwise 0-indexed).
    #[serde(default)]
    pub kda_layers: Vec<usize>,
    /// Low-rank bottleneck dimension for `f_a_proj`/`f_b_proj` and
    /// `g_a_proj`/`g_b_proj`. Defaults to `head_dim`.
    #[serde(default)]
    pub low_rank_dim: Option<i32>,
    /// Optional decay gate lower bound (for numerical stability).
    #[serde(default)]
    pub gate_lower_bound: Option<f32>,
    /// Use full-rank `g_proj` instead of low-rank `g_a_proj -> g_b_proj` (Kimi-K3).
    #[serde(default)]
    pub use_full_rank_gate: bool,
}

impl Default for KimiLinearAttnConfig {
    fn default() -> Self {
        Self {
            num_heads: None,
            head_dim: None,
            short_conv_kernel_size: default_conv_kernel_size(),
            full_attn_layers: Vec::new(),
            kda_layers: Vec::new(),
            low_rank_dim: None,
            gate_lower_bound: None,
            use_full_rank_gate: false,
        }
    }
}

/// Configuration for `KimiLinearForCausalLM` (`kimi_linear`, `kimi_k3`, `kimi_k31`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KimiLinearConfig {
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
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // --- KDA hybrid linear attention ---
    #[serde(default)]
    pub linear_attn_config: Option<KimiLinearAttnConfig>,
    /// Flat fallback KDA head count when `linear_attn_config` is omitted.
    #[serde(default)]
    pub num_kda_heads: Option<i32>,
    /// Flat fallback KDA head dimension when `linear_attn_config` is omitted.
    #[serde(default)]
    pub kda_head_dim: Option<i32>,
    /// Flat fallback KDA short conv kernel size.
    #[serde(default = "default_conv_kernel_size")]
    pub kda_conv_kernel_size: i32,
    /// Flat fallback low-rank bottleneck dimension for decay/output gates.
    #[serde(default)]
    pub kda_low_rank_dim: Option<i32>,
    /// Use full-rank `g_proj` for KDA output gating (Kimi-K3).
    #[serde(default)]
    pub kda_full_rank_gate: bool,
    /// Every Nth layer (1-indexed) is full MLA when `full_attn_layers` is empty.
    #[serde(default = "default_full_attention_interval")]
    pub full_attention_interval: usize,

    // --- MLA attention ---
    #[serde(default = "default_kv_lora_rank")]
    pub kv_lora_rank: i32,
    #[serde(default)]
    pub q_lora_rank: Option<i32>,
    #[serde(default = "default_qk_nope_head_dim")]
    pub qk_nope_head_dim: i32,
    #[serde(default = "default_qk_rope_head_dim")]
    pub qk_rope_head_dim: i32,
    #[serde(default = "default_v_head_dim")]
    pub v_head_dim: i32,
    /// When `true` (default in Kimi-Linear), MLA omits RoPE (NoPE MLA).
    #[serde(default = "default_true")]
    pub mla_use_nope: bool,
    /// When `true` (Kimi-K3 Gated MLA), adds sigmoid `g_proj` output gate.
    #[serde(default)]
    pub mla_output_gate: bool,
    /// Optional sparse indexer budget for MLA layers.
    #[serde(default)]
    pub index_topk: Option<i32>,
    #[serde(default)]
    pub index_n_heads: Option<i32>,
    #[serde(default)]
    pub index_head_dim: Option<i32>,

    // --- MoE ---
    #[serde(default)]
    pub n_routed_experts: Option<i32>,
    #[serde(default)]
    pub n_shared_experts: Option<i32>,
    #[serde(default = "default_one_i32")]
    pub num_experts_per_tok: i32,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_one_i32")]
    pub n_group: i32,
    #[serde(default = "default_one_i32")]
    pub topk_group: i32,
    #[serde(default)]
    pub topk_method: Option<TopkMethod>,
    #[serde(default)]
    pub scoring_func: Option<ScoringFunc>,
    #[serde(default = "default_one_i32")]
    pub moe_layer_freq: i32,
    #[serde(default)]
    pub first_k_dense_replace: i32,

    // --- Block Attention Residuals (Kimi-K3) ---
    #[serde(default)]
    pub use_attn_res: bool,
    #[serde(default = "default_attn_res_block_size")]
    pub attn_res_block_size: usize,

    // --- Optional MoonViT multimodal tower (Kimi-K3 / Kimi-K3.1) ---
    #[serde(default)]
    pub vision_config: Option<MoonViTConfig>,
    #[serde(alias = "image_token_index", default)]
    pub image_token_id: Option<i32>,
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

impl Default for KimiLinearConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            moe_intermediate_size: default_moe_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: None,
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            rope_scaling: None,
            attention_bias: false,
            tie_word_embeddings: false,
            linear_attn_config: None,
            num_kda_heads: None,
            kda_head_dim: None,
            kda_conv_kernel_size: default_conv_kernel_size(),
            kda_low_rank_dim: None,
            kda_full_rank_gate: false,
            full_attention_interval: default_full_attention_interval(),
            kv_lora_rank: default_kv_lora_rank(),
            q_lora_rank: None,
            qk_nope_head_dim: default_qk_nope_head_dim(),
            qk_rope_head_dim: default_qk_rope_head_dim(),
            v_head_dim: default_v_head_dim(),
            mla_use_nope: true,
            mla_output_gate: false,
            index_topk: None,
            index_n_heads: None,
            index_head_dim: None,
            n_routed_experts: Some(8),
            n_shared_experts: Some(1),
            num_experts_per_tok: 2,
            routed_scaling_factor: default_routed_scaling(),
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
            topk_method: None,
            scoring_func: None,
            moe_layer_freq: 1,
            first_k_dense_replace: 1,
            use_attn_res: false,
            attn_res_block_size: default_attn_res_block_size(),
            vision_config: None,
            image_token_id: None,
        }
    }
}

impl KimiLinearConfig {
    /// Parse a flat or multimodal-wrapped (`text_config` + `vision_config`) `config.json`.
    pub fn from_config_json(content: &str) -> Result<Self, Exception> {
        let value = crate::dispatcher::config_value(content)?;
        Self::from_config_value(&value)
    }

    pub fn from_config_value(value: &serde_json::Value) -> Result<Self, Exception> {
        let (mut text_val, outer_vision, outer_img_tok) =
            if let Some(tc) = value.get("text_config").filter(|v| v.is_object()) {
                (
                    tc.clone(),
                    value.get("vision_config").cloned(),
                    value
                        .get("image_token_index")
                        .or_else(|| value.get("image_token_id"))
                        .and_then(|v| v.as_i64())
                        .map(|v| v as i32),
                )
            } else {
                (value.clone(), None, None)
            };
        if let Some(obj) = text_val.as_object_mut() {
            if !obj.contains_key("model_type")
                && let Some(mt) = value.get("model_type")
            {
                obj.insert("model_type".to_string(), mt.clone());
            }
            if !obj.contains_key("vision_config")
                && let Some(vc) = outer_vision
            {
                obj.insert("vision_config".to_string(), vc);
            }
            if !obj.contains_key("image_token_id")
                && !obj.contains_key("image_token_index")
                && let Some(it) = outer_img_tok
            {
                obj.insert("image_token_id".to_string(), serde_json::json!(it));
            }
        }
        let mut cfg: Self = serde_json::from_value(text_val)
            .map_err(|e| Exception::custom(format!("KimiLinearConfig: {e}")))?;
        if let Some(ref mut vc) = cfg.vision_config {
            vc.text_hidden_size = cfg.hidden_size;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn kda_num_heads(&self) -> i32 {
        self.linear_attn_config
            .as_ref()
            .and_then(|c| c.num_heads)
            .or(self.num_kda_heads)
            .unwrap_or(self.num_attention_heads)
    }

    pub fn kda_head_dim(&self) -> i32 {
        self.linear_attn_config
            .as_ref()
            .and_then(|c| c.head_dim)
            .or(self.kda_head_dim)
            .unwrap_or(self.hidden_size / self.kda_num_heads())
    }

    pub fn kda_conv_kernel_size(&self) -> i32 {
        self.linear_attn_config
            .as_ref()
            .map(|c| c.short_conv_kernel_size)
            .unwrap_or(self.kda_conv_kernel_size)
            .max(1)
    }

    pub fn kda_low_rank_dim(&self) -> i32 {
        self.linear_attn_config
            .as_ref()
            .and_then(|c| c.low_rank_dim)
            .or(self.kda_low_rank_dim)
            .unwrap_or_else(|| self.kda_head_dim())
            .max(1)
    }

    pub fn kda_uses_full_rank_gate(&self) -> bool {
        self.kda_full_rank_gate
            || self
                .linear_attn_config
                .as_ref()
                .is_some_and(|c| c.use_full_rank_gate)
    }

    /// Whether layer `layer_idx` (0-indexed) uses full MLA attention instead of KDA.
    pub fn is_full_attn_layer(&self, layer_idx: usize) -> bool {
        if let Some(ref lac) = self.linear_attn_config {
            if !lac.full_attn_layers.is_empty() {
                // HF Kimi-Linear uses 1-indexed `full_attn_layers`.
                return lac.full_attn_layers.contains(&(layer_idx + 1));
            }
            if !lac.kda_layers.is_empty() {
                let one_indexed = lac
                    .kda_layers
                    .contains(&(self.num_hidden_layers as usize));
                let needle = if one_indexed {
                    layer_idx + 1
                } else {
                    layer_idx
                };
                return !lac.kda_layers.contains(&needle);
            }
        }
        let interval = self.full_attention_interval.max(1);
        (layer_idx + 1).is_multiple_of(interval)
    }

    /// Whether layer `layer_idx` (0-indexed) uses sparse MoE instead of dense MLP.
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        if self.n_routed_experts.unwrap_or(0) <= 0 {
            return false;
        }
        if (layer_idx as i32) < self.first_k_dense_replace {
            return false;
        }
        let freq = self.moe_layer_freq.max(1) as usize;
        layer_idx.is_multiple_of(freq)
    }

    /// Effective rope head dim for cache allocation (minimum 1 when `mla_use_nope`
    /// and `qk_rope_head_dim == 0`).
    pub fn cache_rope_dim(&self) -> i32 {
        if self.mla_use_nope {
            self.qk_rope_head_dim.max(1)
        } else {
            self.qk_rope_head_dim
        }
    }

    /// Build a matching [`DeepSeekConfig`] for MLA attention and MoE blocks.
    pub fn to_deepseek_config(&self) -> DeepSeekConfig {
        DeepSeekConfig {
            model_type: self.model_type.clone(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            moe_intermediate_size: self.moe_intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            n_shared_experts: self.n_shared_experts,
            n_routed_experts: self.n_routed_experts,
            routed_scaling_factor: self.routed_scaling_factor,
            kv_lora_rank: self.kv_lora_rank,
            q_lora_rank: self.q_lora_rank,
            qk_rope_head_dim: self.qk_rope_head_dim,
            v_head_dim: self.v_head_dim,
            qk_nope_head_dim: self.qk_nope_head_dim,
            topk_method: self.topk_method.or(Some(TopkMethod::NoauxTc)),
            scoring_func: self.scoring_func.or(Some(ScoringFunc::Sigmoid)),
            norm_topk_prob: self.norm_topk_prob,
            n_group: self.n_group.max(1),
            topk_group: self.topk_group.max(1),
            num_experts_per_tok: self.num_experts_per_tok.max(1),
            moe_layer_freq: self.moe_layer_freq.max(1),
            first_k_dense_replace: self.first_k_dense_replace,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            rope_scaling: self.rope_scaling.clone(),
            attention_bias: self.attention_bias,
            tie_word_embeddings: self.tie_word_embeddings,
            index_topk: self.index_topk,
            index_n_heads: self.index_n_heads,
            index_head_dim: self.index_head_dim,
            ..DeepSeekConfig::default()
        }
    }

    pub fn validate(&self) -> Result<(), Exception> {
        if self.hidden_size <= 0 || self.num_hidden_layers <= 0 || self.num_attention_heads <= 0 {
            return Err(Exception::custom(
                "KimiLinearConfig: hidden_size, num_hidden_layers, and num_attention_heads must be positive",
            ));
        }
        if self.kda_num_heads() <= 0 || self.kda_head_dim() <= 0 {
            return Err(Exception::custom(
                "KimiLinearConfig: KDA num_heads and head_dim must be positive",
            ));
        }
        if self.kv_lora_rank <= 0 || self.qk_nope_head_dim <= 0 || self.v_head_dim <= 0 {
            return Err(Exception::custom(
                "KimiLinearConfig: MLA kv_lora_rank, qk_nope_head_dim, and v_head_dim must be positive",
            ));
        }
        if let Some(ref vc) = self.vision_config {
            vc.validate()?;
        }
        Ok(())
    }
}

impl ModelConfig for KimiLinearConfig {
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
        1
    }
    fn head_dim(&self) -> i32 {
        self.cache_rope_dim()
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
