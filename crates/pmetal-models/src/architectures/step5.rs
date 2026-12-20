//! StepFun Step-5-Preview GQA + sparse MoE + optional sliding-window architecture
//! (`step5`, `Step5ForCausalLM`).
//!
//! Built cleanly on PMetal's shared Wave 2 decoder builders:
//! - [`GqaAttention`] with optional per-layer or global `sliding_window`
//!   (`layer_types` or `sliding_window_pattern`), QK RMSNorm, and partial/full RoPE
//! - Dense [`SwiGluMlp`] prefix layers (`first_k_dense_replace`, `moe_layers_enum`,
//!   `mlp_only_layers`) + sparse routed [`SwitchMlp`] MoE layers with optional
//!   always-active shared experts
//! - [`PreNormDecoderLayer`] + [`run_decoder_layers`] + [`crate::common::MoeOffloadable`].

use std::collections::{HashMap, HashSet};
use std::path::Path;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{
    Array, Dtype, Exception, ModuleParamMut, ModuleParamRef, ModuleParameters, VisitLinears, nn,
};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::common::switch_mlp::SwitchMlp;
use crate::common::{
    GqaAttention, GqaAttentionConfig, PreNormDecoderLayer, SwiGluMlp, build_lm_head,
    build_rms_norm, project_lm_head, run_decoder_layers,
};
use crate::decoder_layer::MlpModule;
use crate::loader::experts::stack_experts;
use crate::loader::{LoadError, LoadPolicy};
use crate::moe_routing::MoeRoutingOverride;
use crate::{
    impl_causal_lm_forwards, impl_causal_lm_model, impl_model_config, impl_model_forwards,
};

/// Step-5-Preview model configuration (`model_type: "step5"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step5Config {
    /// Model type identifier (`"step5"`, `"step5_text"`, `"step5_preview"`).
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
    /// Fraction of `head_dim` rotated by RoPE (`1.0` = full RoPE).
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    /// Enable additive biases on Q/K/V projections.
    #[serde(default)]
    pub attention_bias: bool,
    /// Apply per-head Q/K RMSNorm before RoPE.
    #[serde(default = "default_true", alias = "qk_norm")]
    pub use_qk_norm: bool,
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
            partial_rotary_factor: default_partial_rotary_factor(),
            attention_bias: false,
            use_qk_norm: true,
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
        let factor = if self.partial_rotary_factor <= 0.0 || self.partial_rotary_factor > 1.0 {
            1.0
        } else {
            self.partial_rotary_factor
        };
        let dim = ((self.head_dim() as f32) * factor).round() as i32;
        (dim & !1).max(2)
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

    /// Whether `layer_idx` uses sparse MoE.
    pub fn use_moe_at(&self, layer_idx: usize) -> bool {
        if self.num_experts <= 0 {
            return false;
        }
        let idx = layer_idx as i32;
        if self.mlp_only_layers.contains(&idx) {
            return false;
        }
        if let Ok(Some(set)) = self.parsed_moe_layer_set() {
            return set.contains(&idx);
        }
        idx >= self.first_k_dense_replace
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
        let _ = self.parsed_moe_layer_set()?;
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
        let has_moe = (0..self.num_hidden_layers as usize).any(|i| self.use_moe_at(i));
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

impl_model_config!(Step5Config {
    num_kv_heads: |s| s.num_kv_heads(),
    head_dim: |s| s.head_dim(),
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});

// ============================================================================
// Attention & MoE
// ============================================================================

/// Step-5 GQA attention layer (with optional sliding window and QK-norm).
pub type Step5Attention = GqaAttention;

fn build_step5_attention(
    config: &Step5Config,
    layer_idx: usize,
) -> Result<Step5Attention, Exception> {
    let window = config.sliding_window_for(layer_idx);
    GqaAttentionConfig::new(
        config.hidden_size,
        config.num_attention_heads,
        config.num_kv_heads(),
        config.head_dim(),
    )
    .with_qkv_bias(config.attention_bias)
    .with_qk_norm(config.use_qk_norm, config.rms_norm_eps)
    .with_sliding_window(window, window.is_some())
    .build(config.rotary()?)
}

/// Step-5 sparse MoE router (`mlp.gate.weight`).
#[derive(Debug, Clone)]
pub struct Step5Router {
    pub weight: Array,
}
impl_module_params!(Step5Router; weight);

impl Step5Router {
    pub fn new(hidden_size: i32, num_experts: i32) -> Self {
        let bound = (hidden_size as f32).sqrt().recip();
        Self {
            weight: pmetal_runtime::compat::random::uniform_range(
                -bound,
                bound,
                &[num_experts, hidden_size],
                Dtype::Float32,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        x_flat: &Array,
        resident_mask: Option<&Array>,
        top_k: i32,
        train_top_k: i32,
        norm_topk_prob: bool,
        norm_rescale: bool,
        residency_bias: f32,
    ) -> (Array, Array) {
        let logits = x_flat.matmul(&self.weight.as_dtype(x_flat.dtype_raw()).t());
        pmetal_runtime::native_moe::route_top_k_residency(
            &logits,
            resident_mask,
            top_k,
            train_top_k,
            norm_topk_prob,
            norm_rescale,
            residency_bias,
            x_flat.dtype_raw(),
        )
    }
}

/// Step-5 sparse MoE block (`mlp.gate`, `mlp.switch_mlp`, optional `mlp.shared_experts`).
#[derive(Debug, Clone)]
pub struct Step5MoeBlock {
    pub top_k: usize,
    pub train_top_k: usize,
    pub norm_topk_prob: bool,
    pub norm_rescale: bool,
    pub residency_bias: f32,
    pub routed_scaling_factor: f32,
    pub gate: Step5Router,
    pub switch_mlp: SwitchMlp,
    pub shared_experts: Option<SwiGluMlp>,
}
impl_module_params!(Step5MoeBlock; gate, switch_mlp, shared_experts);

impl Step5MoeBlock {
    pub fn new(config: &Step5Config) -> Result<Self, Exception> {
        let num_experts = config.num_experts;
        let shared_experts = match config.get_shared_expert_intermediate_size() {
            Some(inter) => Some(SwiGluMlp::new_dims(config.hidden_size, inter, false)?),
            None => None,
        };
        Ok(Self {
            top_k: config.num_experts_per_tok as usize,
            train_top_k: config.num_experts_per_tok as usize,
            norm_topk_prob: config.norm_topk_prob,
            norm_rescale: false,
            residency_bias: 0.0,
            routed_scaling_factor: config.routed_scaling_factor,
            gate: Step5Router::new(config.hidden_size, num_experts),
            switch_mlp: SwitchMlp::new(
                num_experts,
                config.hidden_size,
                config.get_moe_intermediate_size(),
                config.num_experts_per_tok as usize,
            ),
            shared_experts,
        })
    }

    pub fn set_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        if let Some(k) = override_cfg.top_k {
            let num_experts = self.gate.weight.dim(0);
            if k <= 0 || k > num_experts {
                return Err(Exception::custom(format!(
                    "step5: moe_top_k {k} must be within 1..={num_experts}"
                )));
            }
            self.top_k = k as usize;
            self.switch_mlp.top_k = k as usize;
        }
        self.norm_rescale = override_cfg.norm_rescale;
        self.residency_bias = override_cfg.residency_bias.max(0.0);
        Ok(())
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let shape = x.shape().to_vec();
        let hidden = *shape
            .last()
            .ok_or_else(|| Exception::custom("step5: empty input shape"))?;
        let flat = x.reshape(&[-1, hidden]);
        let resident_mask = if self.residency_bias > 0.0 {
            let layer_idx = self.switch_mlp.offload_layer_index();
            let num_experts = self.gate.weight.dim(0) as usize;
            layer_idx.and_then(|li| {
                self.switch_mlp
                    .offloaded_experts()
                    .and_then(|o| o.resident_expert_array(li, num_experts))
            })
        } else {
            None
        };
        let (indices, weights) = self.gate.route(
            &flat,
            resident_mask.as_ref(),
            self.top_k as i32,
            self.train_top_k as i32,
            self.norm_topk_prob,
            self.norm_rescale,
            self.residency_bias,
        );
        let mut routed = self
            .switch_mlp
            .forward(&flat, &indices, &weights)?
            .reshape(&shape);
        if (self.routed_scaling_factor - 1.0).abs() > 1e-6 {
            let scale = Array::from_f32(self.routed_scaling_factor).as_dtype(routed.dtype_raw());
            routed = routed.multiply(&scale);
        }
        if let Some(ref mut shared) = self.shared_experts {
            routed = routed.add(&shared.forward(x)?);
        }
        Ok(routed)
    }
}

/// Per-layer Step-5 feed-forward block.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Step5FeedForward {
    Dense(SwiGluMlp),
    MoE(Step5MoeBlock),
}

impl VisitLinears for Step5FeedForward {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        match self {
            Self::Dense(m) => m.visit_linears_mut(prefix, f),
            Self::MoE(m) => m.visit_linears_mut(prefix, f),
        }
    }

    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut pmetal_runtime::nn::moe::Linear),
    ) {
        match self {
            Self::Dense(m) => m.visit_experts_mut(prefix, top_k, f),
            Self::MoE(m) => m.visit_experts_mut(prefix, top_k, f),
        }
    }
}

impl ModuleParameters for Step5FeedForward {
    fn num_parameters(&self) -> usize {
        match self {
            Self::Dense(m) => m.num_parameters(),
            Self::MoE(m) => m.num_parameters(),
        }
    }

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

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Dense(m) => m.parameters_mut(),
            Self::MoE(m) => m.parameters_mut(),
        }
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Dense(m) => m.freeze_parameters(recursive),
            Self::MoE(m) => m.freeze_parameters(recursive),
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Dense(m) => m.unfreeze_parameters(recursive),
            Self::MoE(m) => m.unfreeze_parameters(recursive),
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

impl Step5FeedForward {
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        match self {
            Self::Dense(m) => m.forward(x),
            Self::MoE(m) => m.forward(x),
        }
    }
}

impl MlpModule for Step5FeedForward {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        Step5FeedForward::forward(self, x)
    }
}

/// Step-5 pre-norm decoder layer composed via [`PreNormDecoderLayer`].
pub type Step5DecoderLayer = PreNormDecoderLayer<Step5Attention, Step5FeedForward>;

fn build_step5_layer(
    config: &Step5Config,
    layer_idx: usize,
) -> Result<Step5DecoderLayer, Exception> {
    let attn = build_step5_attention(config, layer_idx)?;
    let mlp = if config.use_moe_at(layer_idx) {
        Step5FeedForward::MoE(Step5MoeBlock::new(config)?)
    } else {
        Step5FeedForward::Dense(SwiGluMlp::new_dims(
            config.hidden_size,
            config.intermediate_size,
            false,
        )?)
    };
    PreNormDecoderLayer::new_rms_norm(attn, mlp, config.hidden_size, config.rms_norm_eps)
}

/// Base Step-5 transformer model trunk.
#[derive(Debug, Clone)]
pub struct Step5Model {
    pub config: Step5Config,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<Step5DecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(Step5Model; embed_tokens, layers, norm);

impl Step5Model {
    pub fn new(config: Step5Config) -> Result<Self, Exception> {
        config.validate()?;
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| build_step5_layer(&config, i))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = build_rms_norm(config.hidden_size, config.rms_norm_eps)?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
        })
    }

    impl_model_forwards!();

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        let h = self.embed_tokens.forward(input_ids);
        let h = run_decoder_layers(
            &mut self.layers,
            h,
            mask,
            cache,
            positions,
            self.grad_checkpoint,
            capture,
        )?;
        Ok(self.norm.forward(&h))
    }
}

/// Full Step-5-Preview causal language model.
#[derive(Debug, Clone)]
pub struct Step5ForCausalLM {
    pub model: Step5Model,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(Step5ForCausalLM; model, lm_head);

impl Step5ForCausalLM {
    pub fn new(config: Step5Config) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = Step5Model::new(config)?;
        Ok(Self { model, lm_head })
    }

    impl_causal_lm_forwards!(lm_head_forward);

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
    }

    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        self.lm_head_forward(hidden_states)
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        let mut cfg = KVCacheConfig::new(
            self.model.config.num_hidden_layers as usize,
            max_seq_len,
            self.model.config.num_kv_heads() as usize,
            self.model.config.head_dim() as usize,
        );
        if let Some(window) = self.model.config.uniform_sliding_window() {
            cfg = cfg.with_sliding_window(window as usize);
        }
        KVCache::new(cfg)
    }

    pub fn config(&self) -> &Step5Config {
        &self.model.config
    }

    pub fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.grad_checkpoint = true;
    }

    pub fn disable_gradient_checkpointing(&mut self) {
        self.model.grad_checkpoint = false;
    }

    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let Step5FeedForward::MoE(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.top_k);
            }
        }
    }

    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        for layer in &mut self.model.layers {
            if let Step5FeedForward::MoE(block) = &mut layer.mlp {
                block.set_routing_override(override_cfg)?;
            }
        }
        Ok(())
    }
}

crate::impl_moe_offloadable!(
    Step5ForCausalLM,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, Step5FeedForward::MoE(b) if b.switch_mlp.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.mlp {
        Step5FeedForward::MoE(b) => b.switch_mlp.offloaded_experts(),
        Step5FeedForward::Dense(_) => None,
    }),
    attach: |this, experts_dir, options| {
        let expected = this.model.config.num_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            this.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    Step5FeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    Step5FeedForward::Dense(_) => None,
                }),
        )
    },
);

impl_causal_lm_model!(Step5ForCausalLM, Step5Config);

// ============================================================================
// Weight Sanitization & Loader
// ============================================================================

fn canonicalize_step5_key(key: &str) -> String {
    let mut k = key.to_string();
    if k.contains(".moe.") {
        k = k.replace(".moe.", ".mlp.");
    }
    if k.contains(".mlp.share_expert.") {
        k = k.replace(".mlp.share_expert.", ".mlp.shared_experts.");
    }
    k
}

/// Sanitize a Step-5 checkpoint (`moe.` -> `mlp.`, `share_expert.` -> `shared_experts.`,
/// and stack routed experts into `mlp.switch_mlp.*`).
pub fn sanitize_step5_weights(
    weights: HashMap<String, Array>,
) -> Result<HashMap<String, Array>, Exception> {
    let remapped: HashMap<String, Array> = weights
        .into_iter()
        .map(|(k, v)| (canonicalize_step5_key(&k), v))
        .collect();
    stack_experts("step5", remapped)
}

/// Load a Step-5 checkpoint under `policy` with optional routed-expert skip for SSD offload.
pub fn load_step5_weights_with_options(
    model: &mut Step5ForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
    skip_routed_experts: bool,
) -> Result<(), LoadError> {
    crate::loader::load_prepared_filtered(
        model,
        model_dir,
        policy,
        &[],
        |key| {
            !(skip_routed_experts
                && (key.contains(".mlp.experts.")
                    || key.contains(".mlp.switch_mlp.")
                    || key.contains(".moe.experts.")
                    || key.contains(".moe.switch_mlp.")))
        },
        |weights, packed| {
            packed.rename(canonicalize_step5_key);
            sanitize_step5_weights(weights).map_err(|e| LoadError::SafeTensors(e.to_string()))
        },
    )
}

/// Load a Step-5 checkpoint under `policy`.
pub fn load_step5_weights(
    model: &mut Step5ForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
) -> Result<(), LoadError> {
    load_step5_weights_with_options(model, model_dir, policy, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::ModuleParametersExt;

    fn tiny_step5_config() -> Step5Config {
        Step5Config {
            model_type: "step5".to_string(),
            vocab_size: 48,
            hidden_size: 16,
            intermediate_size: 32,
            moe_intermediate_size: Some(16),
            shared_expert_intermediate_size: Some(16),
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 1.0,
            attention_bias: false,
            use_qk_norm: true,
            sliding_window: Some(3),
            sliding_window_pattern: Some(2),
            layer_types: None,
            num_experts: 4,
            num_experts_per_tok: 2,
            n_shared_experts: 1,
            first_k_dense_replace: 1,
            moe_layers_enum: None,
            mlp_only_layers: Vec::new(),
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            tie_word_embeddings: true,
            rope_scaling: None,
            rope_parameters: None,
        }
    }

    #[test]
    fn parses_step5_preview_config_with_sliding_window_and_moe_layers_enum() {
        let json = r#"{
            "architectures": ["Step5ForCausalLM"],
            "model_type": "step5",
            "vocab_size": 128896,
            "hidden_size": 4096,
            "intermediate_size": 11264,
            "moe_intermediate_size": 1408,
            "num_hidden_layers": 6,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window": 4096,
            "sliding_window_pattern": 3,
            "moe_num_experts": 64,
            "moe_top_k": 6,
            "moe_layers_enum": "2,3,4,5"
        }"#;
        let cfg: Step5Config = json5::from_str(json).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.num_experts, 64);
        assert_eq!(cfg.num_experts_per_tok, 6);
        assert!(!cfg.use_moe_at(0));
        assert!(!cfg.use_moe_at(1));
        assert!(cfg.use_moe_at(2));
        assert_eq!(cfg.sliding_window_for(0), Some(4096));
        assert_eq!(cfg.sliding_window_for(1), Some(4096));
        assert_eq!(cfg.sliding_window_for(2), None); // (2 + 1) % 3 == 0 -> full attention
    }

    #[test]
    #[serial_test::serial]
    fn step5_sliding_window_cached_decode_matches_uncached() {
        let cfg = tiny_step5_config();
        let mut model = Step5ForCausalLM::new(cfg.clone()).unwrap();
        model.eval().unwrap();

        // Sequence length 6 > sliding_window (3) exercises sliding + full attention + MoE.
        let ids = Array::from_i32_slice(&[1, 3, 5, 7, 9, 11]).reshape(&[1, 6]);
        let full = model.forward(&ids, None).unwrap();
        full.eval();

        let mut cache = model.create_cache(16);
        let prefill = Array::from_i32_slice(&[1, 3, 5, 7]).reshape(&[1, 4]);
        let _ = model
            .forward_with_cache(&prefill, None, Some(&mut cache))
            .unwrap();
        let step5 = model
            .forward_with_cache_last(
                &Array::from_i32_slice(&[9]).reshape(&[1, 1]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        let step6 = model
            .forward_with_cache_last(
                &Array::from_i32_slice(&[11]).reshape(&[1, 1]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        step5.eval();
        step6.eval();

        assert_eq!(cache.seq_len(), 6);
        let vocab = cfg.vocab_size as usize;
        let want = &full.as_slice::<f32>()[5 * vocab..6 * vocab];
        let got = step6.as_slice::<f32>();
        let max_diff = want
            .iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "Step-5 cached vs uncached diff {max_diff}");
    }

    #[test]
    #[serial_test::serial]
    fn step5_sanitize_and_placeholder_offload() {
        let mut raw = HashMap::new();
        raw.insert(
            "model.layers.1.moe.share_expert.gate_proj.weight".to_string(),
            Array::ones_f32(&[16, 16]),
        );
        for e in 0..2 {
            raw.insert(
                format!("model.layers.1.moe.experts.{e}.gate_proj.weight"),
                Array::ones_f32(&[16, 16]),
            );
            raw.insert(
                format!("model.layers.1.moe.experts.{e}.up_proj.weight"),
                Array::ones_f32(&[16, 16]),
            );
            raw.insert(
                format!("model.layers.1.moe.experts.{e}.down_proj.weight"),
                Array::ones_f32(&[16, 16]),
            );
        }
        let clean = sanitize_step5_weights(raw).unwrap();
        assert!(clean.contains_key("model.layers.1.mlp.shared_experts.gate_proj.weight"));
        assert_eq!(
            clean["model.layers.1.mlp.switch_mlp.gate_proj.weight"].shape(),
            &[2, 16, 16]
        );

        let mut model = Step5ForCausalLM::new(tiny_step5_config()).unwrap();
        assert!(!model.requires_expert_offloading());
        model.use_placeholder_experts();
        assert!(model.requires_expert_offloading());
    }
}
