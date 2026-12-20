use pmetal_runtime::compat::Exception;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::impl_model_config;

/// Flint 40B-A2.5B model configuration (`model_type: "flint"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlintConfig {
    /// Model type identifier (`"flint"` or `"flint_moe"`).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Hidden dimension.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// Dense MLP intermediate size.
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    /// Routed expert intermediate size (defaults to `intermediate_size`).
    #[serde(default)]
    pub moe_intermediate_size: Option<i32>,
    /// Shared expert intermediate size (defaults to `moe_intermediate_size * n_shared_experts`).
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<i32>,
    /// Number of transformer layers.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    /// Number of query attention heads.
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    /// Number of key/value attention heads.
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    /// Attention head dimension (defaults to `hidden_size / num_attention_heads`).
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Maximum position embeddings.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Fraction of `head_dim` rotated by RoPE (`1.0` = full RoPE).
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    /// Enable bias on Q/K/V projections.
    #[serde(default)]
    pub attention_bias: bool,
    /// Apply per-head Q/K RMSNorm before RoPE.
    #[serde(default = "default_true", alias = "use_qk_norm")]
    pub qk_norm: bool,
    /// Total routed experts per sparse MoE layer.
    #[serde(
        default = "default_num_experts",
        alias = "n_routed_experts",
        alias = "num_local_experts"
    )]
    pub num_experts: i32,
    /// Active routed experts selected per token.
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    /// Number of always-active shared experts (`0` disables shared experts).
    #[serde(default = "default_n_shared_experts")]
    pub n_shared_experts: i32,
    /// Leading dense layers before sparse MoE begins.
    #[serde(default = "default_first_k_dense_replace")]
    pub first_k_dense_replace: i32,
    /// Stride between sparse MoE layers (`1` = every layer after dense prefix).
    #[serde(default = "default_decoder_sparse_step")]
    pub decoder_sparse_step: i32,
    /// Explicit dense-only layer indices.
    #[serde(default)]
    pub mlp_only_layers: Vec<i32>,
    /// Normalize top-k routing weights to sum to 1.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// Scaling factor applied to routed expert output.
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    /// Router activation (`"softmax"` or `"sigmoid"`).
    #[serde(default = "default_router_activation")]
    pub router_activation: String,
    /// Optional load-balancing bias buffer on the router (`e_score_correction_bias`).
    #[serde(default)]
    pub use_expert_bias: bool,
    /// Whether `lm_head` shares weights with `model.embed_tokens`.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Optional RoPE scaling configuration.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Optional transformers v5 `rope_parameters`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
}

fn default_model_type() -> String {
    "flint".to_string()
}
fn default_vocab_size() -> i32 {
    131_072
}
fn default_hidden_size() -> i32 {
    3072
}
fn default_intermediate_size() -> i32 {
    8192
}
fn default_num_hidden_layers() -> i32 {
    40
}
fn default_num_attention_heads() -> i32 {
    24
}
fn default_max_position_embeddings() -> i32 {
    131_072
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_partial_rotary_factor() -> f32 {
    1.0
}
fn default_num_experts() -> i32 {
    64
}
fn default_num_experts_per_tok() -> i32 {
    4
}
fn default_n_shared_experts() -> i32 {
    1
}
fn default_first_k_dense_replace() -> i32 {
    1
}
fn default_decoder_sparse_step() -> i32 {
    1
}
fn default_routed_scaling_factor() -> f32 {
    1.0
}
fn default_router_activation() -> String {
    "softmax".to_string()
}
fn default_true() -> bool {
    true
}

impl Default for FlintConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            moe_intermediate_size: Some(1024),
            shared_expert_intermediate_size: None,
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: Some(4),
            head_dim: Some(128),
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary_factor(),
            attention_bias: false,
            qk_norm: true,
            num_experts: default_num_experts(),
            num_experts_per_tok: default_num_experts_per_tok(),
            n_shared_experts: default_n_shared_experts(),
            first_k_dense_replace: default_first_k_dense_replace(),
            decoder_sparse_step: default_decoder_sparse_step(),
            mlp_only_layers: Vec::new(),
            norm_topk_prob: true,
            routed_scaling_factor: default_routed_scaling_factor(),
            router_activation: default_router_activation(),
            use_expert_bias: false,
            tie_word_embeddings: false,
            rope_scaling: None,
            rope_parameters: None,
        }
    }
}

impl FlintConfig {
    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    pub fn get_moe_intermediate_size(&self) -> i32 {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }

    pub fn get_shared_expert_intermediate_size(&self) -> Option<i32> {
        if let Some(sz) = self.shared_expert_intermediate_size {
            return (sz > 0).then_some(sz);
        }
        if self.n_shared_experts > 0 {
            Some(self.get_moe_intermediate_size() * self.n_shared_experts)
        } else {
            None
        }
    }

    pub fn rotary_dim(&self) -> i32 {
        let factor = if self.partial_rotary_factor <= 0.0 || self.partial_rotary_factor > 1.0 {
            1.0
        } else {
            self.partial_rotary_factor
        };
        let dim = ((self.head_dim() as f32) * factor).round() as i32;
        (dim & !1).max(2)
    }

    pub fn use_moe_at(&self, layer_idx: usize) -> bool {
        let idx = layer_idx as i32;
        let step = self.decoder_sparse_step.max(1);
        self.num_experts > 0
            && idx >= self.first_k_dense_replace
            && !self.mlp_only_layers.contains(&idx)
            && (idx - self.first_k_dense_replace) % step == 0
    }

    pub fn validate(&self) -> Result<(), Exception> {
        if self.num_hidden_layers <= 0 {
            return Err(Exception::custom(format!(
                "flint: num_hidden_layers must be > 0, got {}",
                self.num_hidden_layers
            )));
        }
        if self.num_attention_heads <= 0 {
            return Err(Exception::custom(format!(
                "flint: num_attention_heads must be > 0, got {}",
                self.num_attention_heads
            )));
        }
        if !matches!(self.router_activation.as_str(), "softmax" | "sigmoid") {
            return Err(Exception::custom(format!(
                "flint: unsupported router_activation {:?} (expected \"softmax\" or \"sigmoid\")",
                self.router_activation
            )));
        }
        let has_moe = (0..self.num_hidden_layers as usize).any(|i| self.use_moe_at(i));
        if has_moe && (self.num_experts_per_tok < 1 || self.num_experts_per_tok > self.num_experts)
        {
            return Err(Exception::custom(format!(
                "flint: num_experts_per_tok {} must be within 1..={}",
                self.num_experts_per_tok, self.num_experts
            )));
        }
        Ok(())
    }

    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        crate::common::rotary_embedding(
            &self.model_type,
            self.rotary_dim(),
            RopeConfig {
                rope_scaling: self.rope_scaling.as_ref(),
                rope_parameters: self.rope_parameters.as_ref(),
                rope_theta: Some(f64::from(self.rope_theta)),
                max_position_embeddings: Some(f64::from(self.max_position_embeddings)),
                ..RopeConfig::default()
            },
            1.0,
            false,
        )
    }
}

impl_model_config!(FlintConfig {
    num_kv_heads: |s| s.num_kv_heads(),
    head_dim: |s| s.head_dim(),
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});
