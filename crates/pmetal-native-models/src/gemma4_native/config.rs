use super::attention::{Gemma4LayerRope, gemma4_layer_rope};
use crate::{RuntimeError, RuntimeResult};
use serde::Deserialize;

pub(super) fn default_rms_norm_eps() -> f32 {
    1e-6
}
pub(super) fn default_rope_theta_global() -> f32 {
    1_000_000.0
}
pub(super) fn default_rope_theta_sliding() -> f32 {
    10_000.0
}
pub(super) fn default_partial_rotary_factor() -> f32 {
    1.0
}
/// `Gemma4TextConfig.sliding_window`.
pub(super) fn default_sliding_window() -> i32 {
    512
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct Gemma4RopeLayerConfig {
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub rope_type: Option<String>,
    /// Proportional RoPE's frequency divisor; Gemma 4 releases set none.
    #[serde(default)]
    pub factor: Option<f32>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct Gemma4RopeConfig {
    #[serde(default)]
    pub full_attention: Gemma4RopeLayerConfig,
    #[serde(default)]
    pub sliding_attention: Gemma4RopeLayerConfig,
}

/// Minimal, serde-deserializable Gemma 4 text config. Unknown keys are
/// silently ignored so multimodal wrappers (`model.language_model.*`) can
/// share the same struct.
#[derive(Debug, Clone, Deserialize)]
pub struct Gemma4Config {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub num_hidden_layers: i32,
    #[serde(default)]
    pub intermediate_size: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    #[serde(default)]
    pub head_dim: i32,
    /// Per-layer-type `head_dim` used by full-attention layers. `None`
    /// reuses `head_dim`.
    #[serde(default)]
    pub global_head_dim: Option<i32>,
    /// Number of KV heads used by full-attention layers when
    /// `attention_k_eq_v` is set.
    #[serde(default)]
    pub num_global_key_value_heads: Option<i32>,

    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub attention_k_eq_v: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: i32,
    /// `None` (the transformers default) applies no softcap.
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
    /// Per-layer `"sliding_attention"` / `"full_attention"`. Parsing fills in
    /// `Gemma4TextConfig`'s default (every sixth layer full) when the config
    /// has none, and makes the last layer full as it does.
    #[serde(default)]
    pub layer_types: Vec<String>,
    /// `"all"` makes every layer attend bidirectionally; `"vision"` only
    /// opens attention among a prompt's image tokens, which leaves a text
    /// prompt causal. Only the unset and `"vision"` cases run.
    #[serde(default)]
    pub use_bidirectional_attention: Option<String>,
    /// Biases on the attention projections, which the engine does not load.
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub rope_parameters: Option<Gemma4RopeConfig>,

    // Unsupported-today blocks. Gemma 4 31B-it has `num_kv_shared_layers=0`,
    // no MoE — all remaining unsupported features are still strictly checked.
    #[serde(default)]
    pub hidden_size_per_layer_input: Option<i32>,
    #[serde(default)]
    pub vocab_size_per_layer_input: Option<i32>,
    #[serde(default)]
    pub hidden_activation: Option<String>,
    #[serde(default)]
    pub num_kv_shared_layers: Option<i32>,
    #[serde(default)]
    pub use_double_wide_mlp: Option<bool>,
    #[serde(default)]
    pub enable_moe_block: Option<bool>,
    /// Routed experts per layer, when `enable_moe_block` is set.
    #[serde(default)]
    pub num_experts: Option<i32>,
    /// Experts each token is routed to.
    #[serde(default)]
    pub top_k_experts: Option<i32>,
    /// Each expert's hidden width. Only the fused `gate_up_proj` layout needs
    /// it, to find where gate ends and up begins.
    #[serde(default)]
    pub moe_intermediate_size: Option<i32>,
}

pub(super) fn default_true() -> bool {
    true
}

impl Gemma4Config {
    pub fn is_full_attention(&self, layer_idx: usize) -> bool {
        self.layer_types
            .get(layer_idx)
            .map(|s| s == "full_attention")
            .unwrap_or(false)
    }

    pub fn layer_head_dim(&self, layer_idx: usize) -> i32 {
        if self.is_full_attention(layer_idx) {
            self.global_head_dim.unwrap_or(self.head_dim)
        } else {
            self.head_dim
        }
    }

    pub fn layer_num_kv_heads(&self, layer_idx: usize) -> i32 {
        if self.is_full_attention(layer_idx) && self.attention_k_eq_v {
            if let Some(h) = self.num_global_key_value_heads {
                return h;
            }
        }
        self.num_key_value_heads
    }

    pub fn layer_uses_k_eq_v(&self, layer_idx: usize) -> bool {
        self.attention_k_eq_v && self.is_full_attention(layer_idx)
    }

    /// Layer `layer_idx`'s rotation; see [`gemma4_layer_rope`].
    pub fn layer_rope(&self, layer_idx: usize) -> RuntimeResult<Gemma4LayerRope> {
        let is_full = self.is_full_attention(layer_idx);
        let head_dim = self.layer_head_dim(layer_idx);
        let (default_base, default_frac) = if is_full {
            (default_rope_theta_global(), 0.25)
        } else {
            (default_rope_theta_sliding(), 1.0)
        };
        let cfg = self.rope_parameters.as_ref().map(|rp| {
            if is_full {
                &rp.full_attention
            } else {
                &rp.sliding_attention
            }
        });
        gemma4_layer_rope(
            head_dim,
            cfg.and_then(|c| c.rope_type.as_deref()),
            cfg.and_then(|c| c.rope_theta).unwrap_or(default_base),
            cfg.map_or(default_frac, |c| c.partial_rotary_factor),
            cfg.and_then(|c| c.factor),
            is_full,
        )
    }

    pub fn embed_scale(&self) -> f32 {
        (self.hidden_size as f32).sqrt()
    }

    pub fn uses_per_layer_inputs(&self) -> bool {
        self.hidden_size_per_layer_input.unwrap_or(0) > 0
    }

    pub fn per_layer_input_dim(&self) -> i32 {
        self.hidden_size_per_layer_input.unwrap_or(0)
    }

    pub fn per_layer_input_vocab_size(&self) -> i32 {
        self.vocab_size_per_layer_input.unwrap_or(self.vocab_size)
    }

    /// Whether every layer runs a routed-experts branch beside its dense MLP.
    pub fn uses_moe(&self) -> bool {
        self.enable_moe_block.unwrap_or(false)
    }

    pub fn num_kv_shared_layers(&self) -> usize {
        self.num_kv_shared_layers.unwrap_or(0).max(0) as usize
    }

    pub fn first_kv_shared_layer_idx(&self) -> usize {
        let total = self.num_hidden_layers.max(0) as usize;
        total.saturating_sub(self.num_kv_shared_layers())
    }

    pub fn kv_shared_source_layer(&self, layer_idx: usize) -> Option<usize> {
        let first_shared = self.first_kv_shared_layer_idx();
        if layer_idx < first_shared || first_shared == 0 {
            return None;
        }
        let is_full = self.is_full_attention(layer_idx);
        (0..first_shared)
            .rev()
            .find(|&src| self.is_full_attention(src) == is_full)
    }

    fn validate_supported(&self) -> RuntimeResult<()> {
        // Both the MLP's activation and the per-layer-input gate's.
        if let Some(ref act) = self.hidden_activation
            && !matches!(act.as_str(), "gelu" | "gelu_pytorch_tanh" | "gelu_tanh")
        {
            return Err(RuntimeError::Config(format!(
                "Gemma 4 native: unsupported hidden_activation {act:?}; the MLP and the \
             per-layer-input gate are tanh-approximate GELU"
            )));
        }
        match self.use_bidirectional_attention.as_deref() {
            None | Some("vision") => {}
            Some(other) => {
                return Err(RuntimeError::Config(format!(
                    "Gemma 4 native: use_bidirectional_attention {other:?} is not supported; \
                 the engine's attention is causal"
                )));
            }
        }
        if self.attention_bias {
            return Err(RuntimeError::Config(
                "Gemma 4 native: attention_bias is not supported; the projections load no biases"
                    .to_string(),
            ));
        }
        if self.uses_moe()
            && (self.num_experts.is_none()
                || self.top_k_experts.is_none()
                || self.moe_intermediate_size.is_none())
        {
            return Err(RuntimeError::Config("Gemma 4 native: MoE block needs num_experts, top_k_experts and moe_intermediate_size".to_string()));
        }
        if self.use_double_wide_mlp.unwrap_or(false) {
            return Err(RuntimeError::Config(
                "Gemma 4 native: double-wide MLP is not ported yet".to_string(),
            ));
        }
        Ok(())
    }
}

pub fn load_config(model_dir: &std::path::Path) -> RuntimeResult<Gemma4Config> {
    let text = pmetal_runtime::native_loader::read_config_json(model_dir)?;
    parse_config_text(&text)
}

pub(super) fn parse_config_text(text: &str) -> RuntimeResult<Gemma4Config> {
    let json: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| RuntimeError::Config(format!("failed to parse config.json: {e}")))?;

    // Multimodal Gemma 4 nests text params under `text_config`.
    let config_str = if json.get("text_config").is_some() {
        serde_json::to_string(&json["text_config"])
            .map_err(|e| RuntimeError::Config(e.to_string()))?
    } else {
        text.to_owned()
    };

    let mut cfg: Gemma4Config = serde_json::from_str(&config_str)
        .map_err(|e| RuntimeError::Config(format!("failed to parse gemma4 config: {e}")))?;
    cfg.validate_supported()?;
    // `Gemma4TextConfig.__post_init__`: every sixth layer is full attention
    // unless the config says otherwise, and the last one always is.
    if cfg.layer_types.is_empty() {
        cfg.layer_types = (0..cfg.num_hidden_layers)
            .map(|i| {
                if (i + 1) % 6 == 0 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .map(str::to_string)
            .collect();
    }
    if let Some(last) = cfg.layer_types.last_mut() {
        *last = "full_attention".to_string();
    }
    Ok(cfg)
}
