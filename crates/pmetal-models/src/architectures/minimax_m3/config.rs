use pmetal_runtime::compat::Exception;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::impl_model_config;

/// MiniMax-M3 / MiniMax-M3.1-Flash model configuration (`model_type: "minimax_m3"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiniMaxM3Config {
    /// Model type identifier (`"minimax_m3"`, `"minimax_m3_flash"`).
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
    /// Fraction of `head_dim` rotated by RoPE on full-attention layers.
    #[serde(default = "default_partial_rotary_factor", alias = "rotary_pct")]
    pub partial_rotary_factor: f32,
    /// Whether attention projections carry additive biases.
    #[serde(default)]
    pub attention_bias: bool,
    /// Apply per-head Q/K RMSNorm (default `true` in MiniMax-M3.1-Flash).
    #[serde(default = "default_true", alias = "qk_norm")]
    pub use_qk_norm: bool,
    /// Explicit per-layer attention schedule (`"lightning_attention"` or `"full_attention"`).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// Alternative MiniMax HF schedule (`0` = lightning attention, `1` = full softmax attention).
    #[serde(default)]
    pub attn_type_list: Option<Vec<i32>>,
    /// Default full-attention interval when neither `layer_types` nor `attn_type_list` is provided
    /// (`8` = 7 lightning layers followed by 1 full-attention layer).
    #[serde(default = "default_lightning_interval")]
    pub lightning_interval: i32,
    /// Total routed experts per sparse layer.
    #[serde(
        default = "default_num_local_experts",
        alias = "num_experts",
        alias = "n_routed_experts"
    )]
    pub num_local_experts: i32,
    /// Active routed experts selected per token.
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    /// Number of always-active shared experts (`0` disables shared experts).
    #[serde(default = "default_n_shared_experts")]
    pub n_shared_experts: i32,
    /// Number of leading dense layers before sparse MoE layers begin.
    #[serde(default)]
    pub first_k_dense_replace: i32,
    /// Explicit dense-only layer indices.
    #[serde(default)]
    pub mlp_only_layers: Vec<i32>,
    /// Renormalize top-k routing probabilities to sum to 1.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// Multiplier applied to routed expert outputs.
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    /// Router activation (`"sigmoid"` or `"softmax"`).
    #[serde(default = "default_router_activation")]
    pub router_activation: String,
    /// Whether router carries a load-balancing bias buffer (`e_score_correction_bias`).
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
    "minimax_m3".to_string()
}
fn default_vocab_size() -> i32 {
    200_064
}
fn default_hidden_size() -> i32 {
    4096
}
fn default_intermediate_size() -> i32 {
    9216
}
fn default_num_hidden_layers() -> i32 {
    48
}
fn default_num_attention_heads() -> i32 {
    32
}
fn default_max_position_embeddings() -> i32 {
    262_144
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_partial_rotary_factor() -> f32 {
    0.5
}
fn default_lightning_interval() -> i32 {
    8
}
fn default_num_local_experts() -> i32 {
    64
}
fn default_num_experts_per_tok() -> i32 {
    4
}
fn default_n_shared_experts() -> i32 {
    1
}
fn default_routed_scaling_factor() -> f32 {
    1.0
}
fn default_router_activation() -> String {
    "sigmoid".to_string()
}
fn default_true() -> bool {
    true
}

impl Default for MiniMaxM3Config {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            moe_intermediate_size: Some(1536),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: Some(8),
            head_dim: Some(128),
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary_factor(),
            attention_bias: false,
            use_qk_norm: true,
            layer_types: None,
            attn_type_list: None,
            lightning_interval: default_lightning_interval(),
            num_local_experts: default_num_local_experts(),
            num_experts_per_tok: default_num_experts_per_tok(),
            n_shared_experts: default_n_shared_experts(),
            first_k_dense_replace: 0,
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

impl MiniMaxM3Config {
    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    pub fn get_moe_intermediate_size(&self) -> i32 {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }

    pub fn rotary_dim(&self) -> i32 {
        let factor = if self.partial_rotary_factor <= 0.0 || self.partial_rotary_factor > 1.0 {
            1.0
        } else {
            self.partial_rotary_factor
        };
        let dim = ((self.get_head_dim() as f32) * factor).round() as i32;
        (dim & !1).max(2)
    }

    /// Resolve the per-layer attention schedule (`"lightning_attention"` or `"full_attention"`).
    pub fn effective_layer_types(&self) -> Vec<String> {
        if let Some(ref types) = self.layer_types {
            return types.clone();
        }
        if let Some(ref list) = self.attn_type_list {
            return list
                .iter()
                .map(|&code| {
                    if code == 0 {
                        "lightning_attention".to_string()
                    } else {
                        "full_attention".to_string()
                    }
                })
                .collect();
        }
        let interval = self.lightning_interval.max(1);
        (0..self.num_hidden_layers.max(0))
            .map(|i| {
                if (i + 1) % interval == 0 {
                    "full_attention".to_string()
                } else {
                    "lightning_attention".to_string()
                }
            })
            .collect()
    }

    /// Whether any decoder layer uses recurrent lightning attention.
    pub fn has_lightning_layers(&self) -> bool {
        self.effective_layer_types()
            .iter()
            .any(|ty| ty == "lightning_attention")
    }

    /// Whether `layer_idx` uses sparse MoE instead of dense MLP.
    pub fn use_moe_at(&self, layer_idx: usize) -> bool {
        let idx = layer_idx as i32;
        self.num_local_experts > 0
            && idx >= self.first_k_dense_replace
            && !self.mlp_only_layers.contains(&idx)
    }

    pub fn validate(&self) -> Result<(), Exception> {
        if self.num_hidden_layers <= 0 {
            return Err(Exception::custom(format!(
                "minimax_m3: num_hidden_layers must be > 0, got {}",
                self.num_hidden_layers
            )));
        }
        if self.num_attention_heads <= 0 {
            return Err(Exception::custom(format!(
                "minimax_m3: num_attention_heads must be > 0, got {}",
                self.num_attention_heads
            )));
        }
        let kv_heads = self.num_kv_heads();
        if kv_heads <= 0 || self.num_attention_heads % kv_heads != 0 {
            return Err(Exception::custom(format!(
                "minimax_m3: num_attention_heads ({}) must be a positive multiple of num_key_value_heads ({kv_heads})",
                self.num_attention_heads
            )));
        }
        if !matches!(self.router_activation.as_str(), "sigmoid" | "softmax") {
            return Err(Exception::custom(format!(
                "minimax_m3: unsupported router_activation {:?} (expected \"sigmoid\" or \"softmax\")",
                self.router_activation
            )));
        }
        let types = self.effective_layer_types();
        if types.len() != self.num_hidden_layers as usize {
            return Err(Exception::custom(format!(
                "minimax_m3: layer_types length {} does not match num_hidden_layers {}",
                types.len(),
                self.num_hidden_layers
            )));
        }
        for ty in &types {
            if !matches!(ty.as_str(), "lightning_attention" | "full_attention") {
                return Err(Exception::custom(format!(
                    "minimax_m3: unsupported layer_type {ty:?}"
                )));
            }
        }
        let has_moe = (0..self.num_hidden_layers as usize).any(|i| self.use_moe_at(i));
        if has_moe
            && (self.num_experts_per_tok < 1 || self.num_experts_per_tok > self.num_local_experts)
        {
            return Err(Exception::custom(format!(
                "minimax_m3: num_experts_per_tok {} must be within 1..={}",
                self.num_experts_per_tok, self.num_local_experts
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

impl_model_config!(MiniMaxM3Config {
    num_kv_heads: |s| s.num_kv_heads(),
    head_dim: |s| s.get_head_dim(),
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});
