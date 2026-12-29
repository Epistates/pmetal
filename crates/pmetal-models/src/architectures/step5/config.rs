use std::collections::HashSet;

use pmetal_runtime::compat::Exception;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::impl_model_config;

/// Step-5-Preview model configuration (`model_type: "step5"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step5Config {
    /// Model type identifier (`"step5"`, `"step5_text"`).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Hidden dimension.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// Dense SwiGLU intermediate size.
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
    /// Optional per-layer RoPE base frequencies (`Step-5-Preview`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_thetas: Option<Vec<f32>>,
    /// Fraction of `head_dim` rotated by RoPE (`1.0` = full RoPE).
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    /// Optional per-layer partial rotary fractions (`Step-5-Preview`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_rotary_factors: Option<Vec<f32>>,
    /// Enable additive biases on Q/K/V projections.
    #[serde(default)]
    pub attention_bias: bool,
    /// Apply per-head Q/K RMSNorm before RoPE.
    #[serde(default = "default_true", alias = "qk_norm")]
    pub use_qk_norm: bool,
    /// Enable per-head sigmoid attention output gating (`gate_proj`).
    #[serde(default, alias = "gated_attention")]
    pub use_head_wise_attn_gate: bool,
    /// Optional SwiGLU clamp limit for Step-5-Preview experts/MLPs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swiglu_limit: Option<f32>,
    /// Optional SwiGLU alpha slope when clipped SwiGLU is enabled (defaults to `1.702`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swiglu_alpha: Option<f32>,
    /// Whether the MoE router uses sigmoid scoring + `e_score_correction_bias`.
    #[serde(default)]
    pub use_expert_bias: bool,
    /// Router activation (`"softmax"` or `"sigmoid"`).
    #[serde(default = "default_router_activation")]
    pub router_activation: String,
    /// Optional sliding window size for local attention layers.
    #[serde(default)]
    pub sliding_window: Option<i32>,
    /// Optional interleave period `P`: layers where `(i + 1) % P == 0` use full
    /// causal attention while others use `sliding_window`. When `None` and
    /// `layer_types` is `None`, all layers share `sliding_window`.
    #[serde(default)]
    pub sliding_window_pattern: Option<i32>,
    /// Optional explicit per-layer attention types (`"sliding_attention"` or `"full_attention"`).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// Total routed experts per sparse layer.
    #[serde(
        default = "default_num_experts",
        alias = "moe_num_experts",
        alias = "n_routed_experts",
        alias = "num_local_experts"
    )]
    pub num_experts: i32,
    /// Active routed experts selected per token.
    #[serde(default = "default_num_experts_per_tok", alias = "moe_top_k")]
    pub num_experts_per_tok: i32,
    /// Number of always-active shared experts (`0` disables shared experts).
    #[serde(default = "default_n_shared_experts")]
    pub n_shared_experts: i32,
    /// Leading dense layers before MoE layers begin.
    #[serde(default = "default_first_k_dense_replace", alias = "moe_layers_start")]
    pub first_k_dense_replace: i32,
    /// Optional comma-separated list of explicit MoE layer indices (StepFun HF convention).
    #[serde(default)]
    pub moe_layers_enum: Option<String>,
    /// Explicit dense-only layer indices.
    #[serde(default)]
    pub mlp_only_layers: Vec<i32>,
    /// Normalize top-k router weights to sum to 1.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// Multiplier applied to routed expert output.
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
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
    "step5".to_string()
}
fn default_vocab_size() -> i32 {
    128_896
}
fn default_hidden_size() -> i32 {
    4096
}
fn default_intermediate_size() -> i32 {
    11_264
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
    1e-5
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
    6
}
fn default_n_shared_experts() -> i32 {
    1
}
fn default_first_k_dense_replace() -> i32 {
    2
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

impl Default for Step5Config {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            moe_intermediate_size: Some(1408),
            shared_expert_intermediate_size: None,
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: Some(8),
            head_dim: Some(128),
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            rope_thetas: None,
            partial_rotary_factor: default_partial_rotary_factor(),
            partial_rotary_factors: None,
            attention_bias: false,
            use_qk_norm: true,
            use_head_wise_attn_gate: false,
            swiglu_limit: None,
            swiglu_alpha: None,
            use_expert_bias: false,
            router_activation: default_router_activation(),
            sliding_window: None,
            sliding_window_pattern: None,
            layer_types: None,
            num_experts: default_num_experts(),
            num_experts_per_tok: default_num_experts_per_tok(),
            n_shared_experts: default_n_shared_experts(),
            first_k_dense_replace: default_first_k_dense_replace(),
            moe_layers_enum: None,
            mlp_only_layers: Vec::new(),
            norm_topk_prob: true,
            routed_scaling_factor: default_routed_scaling_factor(),
            tie_word_embeddings: false,
            rope_scaling: None,
            rope_parameters: None,
        }
    }
}

impl Step5Config {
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
        self.rotary_dim_for(0)
    }

    pub fn partial_rotary_factor_for(&self, layer_idx: usize) -> f32 {
        if let Some(ref factors) = self.partial_rotary_factors
            && let Some(&f) = factors.get(layer_idx)
        {
            return f;
        }
        let kind = if self.sliding_window_for(layer_idx).is_some() {
            "sliding_attention"
        } else {
            "full_attention"
        };
        if let Some(f) = self
            .rope_parameters
            .as_ref()
            .and_then(|rp| rp.get(kind))
            .and_then(|e| e.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
        {
            return f as f32;
        }
        self.partial_rotary_factor
    }

    pub fn rope_theta_for(&self, layer_idx: usize) -> f64 {
        if let Some(ref thetas) = self.rope_thetas
            && let Some(&t) = thetas.get(layer_idx)
        {
            return f64::from(t);
        }
        let kind = if self.sliding_window_for(layer_idx).is_some() {
            "sliding_attention"
        } else {
            "full_attention"
        };
        if let Some(t) = self
            .rope_parameters
            .as_ref()
            .and_then(|rp| rp.get(kind))
            .and_then(|e| e.get("rope_theta"))
            .and_then(|v| v.as_f64())
        {
            return t;
        }
        f64::from(self.rope_theta)
    }

    pub fn rotary_dim_for(&self, layer_idx: usize) -> i32 {
        let raw = self.partial_rotary_factor_for(layer_idx);
        let factor = if raw <= 0.0 || raw > 1.0 { 1.0 } else { raw };
        let dim = ((self.head_dim() as f32) * factor).round() as i32;
        (dim & !1).max(2)
    }

    /// Optional `(alpha, limit)` parameters when clipped SwiGLU is configured.
    pub fn clipped_swiglu(&self) -> Option<(f32, f32)> {
        self.swiglu_limit
            .filter(|&l| l > 0.0)
            .map(|limit| (self.swiglu_alpha.unwrap_or(1.702), limit))
    }

    /// Effective sliding-window size for `layer_idx` (`None` = full causal attention).
    pub fn sliding_window_for(&self, layer_idx: usize) -> Option<i32> {
        if let Some(ref types) = self.layer_types {
            return match types.get(layer_idx).map(String::as_str) {
                Some("sliding_attention") => self.sliding_window,
                _ => None,
            };
        }
        let window = self.sliding_window?;
        if let Some(pattern) = self.sliding_window_pattern
            && pattern > 0
            && (layer_idx as i32 + 1) % pattern == 0
        {
            return None;
        }
        Some(window)
    }

    /// Whether every layer shares the exact same sliding window (enabling ring-buffer KV eviction).
    pub fn uniform_sliding_window(&self) -> Option<i32> {
        let n = self.num_hidden_layers.max(0) as usize;
        if n == 0 {
            return None;
        }
        let first = self.sliding_window_for(0)?;
        (1..n)
            .all(|i| self.sliding_window_for(i) == Some(first))
            .then_some(first)
    }

    /// Parse explicit `moe_layers_enum` if present (e.g. `"2,3,4,5"`).
    fn parsed_moe_layer_set(&self) -> Result<Option<HashSet<i32>>, Exception> {
        let Some(ref raw) = self.moe_layers_enum else {
            return Ok(None);
        };
        let mut set = HashSet::new();
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let idx = tok.parse::<i32>().map_err(|e| {
                Exception::custom(format!("step5: invalid moe_layers_enum entry {tok:?}: {e}"))
            })?;
            set.insert(idx);
        }
        Ok(Some(set))
    }

    /// Whether `layer_idx` uses sparse MoE, surfacing `moe_layers_enum` parse errors.
    pub fn try_use_moe_at(&self, layer_idx: usize) -> Result<bool, Exception> {
        let layers = self.parsed_moe_layer_set()?;
        let idx = i32::try_from(layer_idx)
            .map_err(|_| Exception::custom("step5: layer index overflow"))?;
        Ok(self.is_moe_layer(idx, layers.as_ref()))
    }

    fn is_moe_layer(&self, idx: i32, explicit: Option<&HashSet<i32>>) -> bool {
        self.num_experts > 0
            && !self.mlp_only_layers.contains(&idx)
            && explicit.map_or(idx >= self.first_k_dense_replace, |set| set.contains(&idx))
    }

    pub fn validate(&self) -> Result<(), Exception> {
        if self.num_hidden_layers <= 0 {
            return Err(Exception::custom(format!(
                "step5: num_hidden_layers must be > 0, got {}",
                self.num_hidden_layers
            )));
        }
        if self.num_attention_heads <= 0 {
            return Err(Exception::custom(format!(
                "step5: num_attention_heads must be > 0, got {}",
                self.num_attention_heads
            )));
        }
        let moe_layers = self.parsed_moe_layer_set()?;
        if let Some(ref types) = self.layer_types {
            if types.len() != self.num_hidden_layers as usize {
                return Err(Exception::custom(format!(
                    "step5: layer_types length {} does not match num_hidden_layers {}",
                    types.len(),
                    self.num_hidden_layers
                )));
            }
            for ty in types {
                if !matches!(ty.as_str(), "sliding_attention" | "full_attention") {
                    return Err(Exception::custom(format!(
                        "step5: unsupported layer_type {ty:?}"
                    )));
                }
            }
            if types.iter().any(|t| t == "sliding_attention") && self.sliding_window.is_none() {
                return Err(Exception::custom(
                    "step5: sliding_attention layer requires sliding_window to be set",
                ));
            }
        }
        if let Some(w) = self.sliding_window
            && w <= 0
        {
            return Err(Exception::custom(format!(
                "step5: sliding_window must be > 0, got {w}"
            )));
        }
        let has_moe = self.num_experts > 0
            && (0..self.num_hidden_layers).any(|i| self.is_moe_layer(i, moe_layers.as_ref()));
        if has_moe && (self.num_experts_per_tok < 1 || self.num_experts_per_tok > self.num_experts)
        {
            return Err(Exception::custom(format!(
                "step5: num_experts_per_tok {} must be within 1..={}",
                self.num_experts_per_tok, self.num_experts
            )));
        }
        Ok(())
    }

    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        self.rotary_for(0)
    }

    pub fn rotary_for(&self, layer_idx: usize) -> Result<RotaryEmbedding, Exception> {
        let kind = if self.sliding_window_for(layer_idx).is_some() {
            "sliding_attention"
        } else {
            "full_attention"
        };
        let per_type_params = self.rope_parameters.as_ref().and_then(|rp| rp.get(kind));
        crate::common::rotary_embedding(
            &self.model_type,
            self.rotary_dim_for(layer_idx),
            RopeConfig {
                rope_scaling: self.rope_scaling.as_ref(),
                rope_parameters: per_type_params.or(self.rope_parameters.as_ref()),
                rope_theta: Some(self.rope_theta_for(layer_idx)),
                max_position_embeddings: Some(f64::from(self.max_position_embeddings)),
                ..RopeConfig::default()
            },
            1.0,
            false,
        )
    }
}

impl_model_config!(Step5Config {
    num_kv_heads: |s| s.num_kv_heads(),
    head_dim: |s| s.head_dim(),
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});
