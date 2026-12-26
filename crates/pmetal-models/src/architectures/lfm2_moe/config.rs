use pmetal_runtime::compat::Exception;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::impl_model_config;

/// LFM2-MoE / LFM2.5-24B-A2B model configuration (`model_type: "lfm2_moe"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Lfm2MoeConfig {
    /// Model type identifier (`"lfm2_moe"`, `"lfm2_5_moe"`).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Hidden dimension.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// Dense SwiGLU feed-forward intermediate dimension.
    #[serde(default = "default_intermediate_size", alias = "block_ff_dim")]
    pub intermediate_size: i32,
    /// Routed expert SwiGLU intermediate dimension.
    #[serde(default = "default_moe_intermediate_size")]
    pub moe_intermediate_size: i32,
    /// Number of decoder layers.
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
    #[serde(default = "default_norm_eps", alias = "rms_norm_eps")]
    pub norm_eps: f32,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Optional RoPE scaling configuration.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Optional transformers v5 `rope_parameters`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
    /// Whether short-conv projections use additive bias.
    #[serde(default)]
    pub conv_bias: bool,
    /// Depthwise causal short-convolution kernel width (`conv_L_cache`).
    #[serde(
        rename = "conv_L_cache",
        alias = "conv_l_cache",
        default = "default_conv_l_cache"
    )]
    pub conv_l_cache: i32,
    /// Explicit per-layer operator schedule (`"conv"`, `"full_attention"`, `"sliding_attention"`).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// Alternative HF LFM2-MoE schedule listing full-attention layer indices (all others are `"conv"`).
    #[serde(default)]
    pub full_attn_idxs: Option<Vec<i32>>,
    /// Optional sliding window for `"sliding_attention"` layers.
    #[serde(default)]
    pub sliding_window: Option<i32>,
    /// Total routed experts per sparse layer.
    #[serde(
        default = "default_num_experts",
        alias = "n_routed_experts",
        alias = "num_local_experts"
    )]
    pub num_experts: i32,
    /// Active routed experts selected per token.
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    /// Number of leading dense layers before MoE layers begin.
    #[serde(default = "default_num_dense_layers", alias = "first_k_dense_replace")]
    pub num_dense_layers: i32,
    /// Whether to use sigmoid + expert bias routing (`true` in LFM2.5-24B-A2B) vs softmax routing.
    #[serde(default = "default_true")]
    pub use_expert_bias: bool,
    /// Whether top-k routing probabilities are renormalized to sum to 1.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// Multiplier applied to routed expert outputs.
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    /// Whether attention applies per-head Q/K RMSNorm before RoPE.
    #[serde(default = "default_true", alias = "qk_norm")]
    pub use_qk_norm: bool,
    /// Whether `lm_head` shares weights with `model.embed_tokens`.
    #[serde(default = "default_true", alias = "tie_embedding")]
    pub tie_word_embeddings: bool,
}

fn default_model_type() -> String {
    "lfm2_moe".to_string()
}
fn default_vocab_size() -> i32 {
    65_536
}
fn default_hidden_size() -> i32 {
    2048
}
fn default_intermediate_size() -> i32 {
    7168
}
fn default_moe_intermediate_size() -> i32 {
    1792
}
fn default_num_hidden_layers() -> i32 {
    32
}
fn default_num_attention_heads() -> i32 {
    32
}
fn default_max_position_embeddings() -> i32 {
    128_000
}
fn default_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_conv_l_cache() -> i32 {
    3
}
fn default_num_experts() -> i32 {
    32
}
fn default_num_experts_per_tok() -> i32 {
    4
}
fn default_num_dense_layers() -> i32 {
    2
}
fn default_routed_scaling_factor() -> f32 {
    1.0
}
fn default_true() -> bool {
    true
}

impl Default for Lfm2MoeConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            moe_intermediate_size: default_moe_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: Some(8),
            head_dim: Some(64),
            max_position_embeddings: default_max_position_embeddings(),
            norm_eps: default_norm_eps(),
            rope_theta: default_rope_theta(),
            rope_scaling: None,
            rope_parameters: None,
            conv_bias: false,
            conv_l_cache: default_conv_l_cache(),
            layer_types: None,
            full_attn_idxs: None,
            sliding_window: None,
            num_experts: default_num_experts(),
            num_experts_per_tok: default_num_experts_per_tok(),
            num_dense_layers: default_num_dense_layers(),
            use_expert_bias: true,
            norm_topk_prob: true,
            routed_scaling_factor: default_routed_scaling_factor(),
            use_qk_norm: true,
            tie_word_embeddings: true,
        }
    }
}

impl Lfm2MoeConfig {
    /// Normalize Liquid's dense LFM2 and LFM2.5 schema before constructing
    /// the shared conv/GQA stack. HF stores the pre-SwiGLU width under two
    /// names. MoE checkpoints already store the effective width.
    pub fn from_dense_json(content: &str) -> Result<Self, Exception> {
        #[derive(Deserialize)]
        struct Dense {
            #[serde(default = "default_true")]
            block_auto_adjust_ff_dim: bool,
            block_ffn_dim_multiplier: Option<f64>,
            block_multiple_of: Option<i32>,
            block_use_swiglu: Option<bool>,
            use_pos_enc: Option<bool>,
            conv_dim: Option<i32>,
        }
        let mut value: serde_json::Value =
            json5::from_str(content).map_err(|e| Exception::custom(e.to_string()))?;
        let dense: Dense =
            serde_json::from_value(value.clone()).map_err(|e| Exception::custom(e.to_string()))?;
        let fields = value
            .as_object_mut()
            .ok_or_else(|| Exception::custom("lfm2: expected object"))?;
        for (legacy, canonical) in [
            ("block_ff_dim", "intermediate_size"),
            ("tie_embedding", "tie_word_embeddings"),
            ("block_norm_eps", "norm_eps"),
            ("num_heads", "num_attention_heads"),
            ("block_dim", "hidden_size"),
        ] {
            if let Some(v) = fields.remove(legacy) {
                if fields.get(canonical).is_some_and(|other| other != &v) {
                    return Err(Exception::custom(format!(
                        "lfm2: conflicting {legacy} and {canonical}"
                    )));
                }
                fields.insert(canonical.to_owned(), v);
            }
        }
        if !fields.contains_key("intermediate_size")
            || dense.block_use_swiglu == Some(false)
            || dense.use_pos_enc == Some(false)
            || ["num_experts", "n_routed_experts", "num_local_experts"]
                .iter()
                .any(|&k| fields.get(k).is_some_and(|v| v.as_i64() != Some(0)))
        {
            return Err(Exception::custom(
                "lfm2: expected dense SwiGLU width and rotary attention",
            ));
        }
        fields.remove("num_local_experts");
        fields.remove("n_routed_experts");
        fields.insert("num_experts".into(), 0.into());
        fields.insert("model_type".into(), "lfm2".into());
        let mut c: Self =
            serde_json::from_value(value).map_err(|e| Exception::custom(e.to_string()))?;
        c.num_dense_layers = c.num_hidden_layers;
        c.num_experts_per_tok = 0;
        c.use_expert_bias = false;
        if c.hidden_size <= 0
            || c.num_attention_heads <= 0
            || c.num_kv_heads() <= 0
            || c.hidden_size % c.num_attention_heads != 0
            || c.num_attention_heads % c.num_kv_heads() != 0
            || c.get_head_dim() != c.hidden_size / c.num_attention_heads
            || c.get_head_dim() % 2 != 0
            || c.intermediate_size <= 0
            || c.num_hidden_layers <= 0
            || c.vocab_size <= 0
            || dense.conv_dim.is_some_and(|dim| dim != c.hidden_size)
        {
            return Err(Exception::custom(
                "lfm2: invalid head, convolution or feed-forward geometry",
            ));
        }
        if dense.block_auto_adjust_ff_dim {
            let multiple = i64::from(dense.block_multiple_of.unwrap_or(256));
            let scaled = (i64::from(c.intermediate_size) * 2 / 3) as f64
                * dense.block_ffn_dim_multiplier.unwrap_or(1.0);
            if multiple <= 0 || !(1.0..=i32::MAX as f64).contains(&scaled) {
                return Err(Exception::custom(
                    "lfm2: invalid adjusted feed-forward width",
                ));
            }
            c.intermediate_size = i32::try_from(
                (scaled as i64 + multiple - 1) / multiple * multiple,
            )
            .map_err(|_| Exception::custom("lfm2: adjusted feed-forward width overflows"))?;
        }
        if let Some(indices) = &c.full_attn_idxs {
            if indices
                .iter()
                .any(|&i| !(0..c.num_hidden_layers).contains(&i))
            {
                return Err(Exception::custom("lfm2: attention index out of bounds"));
            }
        }
        c.validate()?;
        Ok(c)
    }

    /// Effective number of key/value heads.
    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Effective attention head dimension.
    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    /// Resolve the per-layer operator schedule (`"conv"`, `"full_attention"`, `"sliding_attention"`).
    pub fn effective_layer_types(&self) -> Vec<String> {
        if let Some(ref types) = self.layer_types {
            return types.clone();
        }
        if let Some(ref full_idxs) = self.full_attn_idxs {
            return (0..self.num_hidden_layers.max(0))
                .map(|i| {
                    if full_idxs.contains(&i) {
                        "full_attention".to_string()
                    } else {
                        "conv".to_string()
                    }
                })
                .collect();
        }
        (0..self.num_hidden_layers.max(0))
            .map(|i| {
                if self.model_type == "lfm2" || i % 4 == 2 {
                    "full_attention".to_string()
                } else {
                    "conv".to_string()
                }
            })
            .collect()
    }

    /// Whether `layer_idx` uses sparse routed MoE rather than a dense SwiGLU MLP.
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.num_experts > 0 && (layer_idx as i32) >= self.num_dense_layers
    }

    /// Validate structural configuration invariants.
    pub fn validate(&self) -> Result<(), Exception> {
        if self.num_hidden_layers <= 0 {
            return Err(Exception::custom(format!(
                "lfm2_moe: num_hidden_layers must be > 0, got {}",
                self.num_hidden_layers
            )));
        }
        if self.num_attention_heads <= 0 {
            return Err(Exception::custom(format!(
                "lfm2_moe: num_attention_heads must be > 0, got {}",
                self.num_attention_heads
            )));
        }
        if self.conv_l_cache < 1 {
            return Err(Exception::custom(format!(
                "lfm2_moe: conv_L_cache must be >= 1, got {}",
                self.conv_l_cache
            )));
        }
        // Only explicit layouts can contain invalid names or lengths. Avoid
        // materializing potentially enormous implicit schedules during inspection.
        if let Some(types) = &self.layer_types {
            if types.len() != self.num_hidden_layers as usize {
                return Err(Exception::custom(format!(
                    "lfm2_moe: layer_types length {} does not match num_hidden_layers {}",
                    types.len(),
                    self.num_hidden_layers
                )));
            }
            for ty in types {
                if !matches!(ty.as_str(), "conv" | "full_attention" | "sliding_attention") {
                    return Err(Exception::custom(format!(
                        "lfm2_moe: unsupported layer_type {ty:?}"
                    )));
                }
            }
            if types.iter().any(|t| t == "sliding_attention") && self.sliding_window.is_none() {
                return Err(Exception::custom(
                    "lfm2_moe: sliding_attention requires sliding_window to be set",
                ));
            }
        }
        let has_moe = self.num_experts > 0 && self.num_dense_layers < self.num_hidden_layers;
        if has_moe && (self.num_experts_per_tok < 1 || self.num_experts_per_tok > self.num_experts)
        {
            return Err(Exception::custom(format!(
                "lfm2_moe: num_experts_per_tok {} must be within 1..={}",
                self.num_experts_per_tok, self.num_experts
            )));
        }
        Ok(())
    }

    /// Construct the rotary embedding for attention layers.
    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        crate::common::rotary_embedding(
            &self.model_type,
            self.get_head_dim(),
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

impl_model_config!(Lfm2MoeConfig {
    num_kv_heads: |s| s.num_kv_heads(),
    head_dim: |s| s.get_head_dim(),
    norm_eps: |s| s.norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});
