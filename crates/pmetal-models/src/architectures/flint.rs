//! Flint 40B-A2.5B sparse Mixture-of-Experts + GQA architecture
//! (`flint`, `FlintForCausalLM`).
//!
//! Built directly on PMetal's shared Wave 2 decoder builders:
//! - [`GqaAttention`] with optional QK RMSNorm, QKV bias, and partial/full RoPE
//! - Dense [`SwiGluMlp`] prefix layers (`first_k_dense_replace`, `mlp_only_layers`,
//!   `decoder_sparse_step`) + sparse routed [`SwitchMlp`] MoE layers with optional
//!   always-active shared experts
//! - Softmax or sigmoid router with runtime [`MoeRoutingOverride`] (`top_k`,
//!   `norm_rescale`, `residency_bias`)
//! - [`PreNormDecoderLayer`] + [`run_decoder_layers`] + [`crate::common::MoeOffloadable`].

use std::collections::HashMap;
use std::path::Path;

use pmetal_cache::kv_cache::KVCache;
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{
    Array, Dtype, Exception, ModuleParamMut, ModuleParamRef, ModuleParameters, Param, VisitLinears,
    nn,
};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::common::switch_mlp::SwitchMlp;
use crate::common::{
    GqaAttention, GqaAttentionConfig, PreNormDecoderLayer, SwiGluMlp, build_lm_head,
    build_rms_norm, create_kv_cache, project_lm_head, run_decoder_layers,
};
use crate::decoder_layer::MlpModule;
use crate::loader::experts::stack_experts;
use crate::loader::{LoadError, LoadPolicy};
use crate::moe_routing::{MoeRoutingOverride, topk_normalize_residency};
use crate::{
    impl_causal_lm_forwards, impl_causal_lm_model, impl_model_config, impl_model_forwards,
};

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

// ============================================================================
// Attention & MoE
// ============================================================================

/// Flint GQA attention layer.
pub type FlintAttention = GqaAttention;

fn build_flint_attention(config: &FlintConfig) -> Result<FlintAttention, Exception> {
    GqaAttentionConfig::new(
        config.hidden_size,
        config.num_attention_heads,
        config.num_kv_heads(),
        config.head_dim(),
    )
    .with_qkv_bias(config.attention_bias)
    .with_qk_norm(config.qk_norm, config.rms_norm_eps)
    .build(config.rotary()?)
}

/// Flint sparse MoE router (`mlp.gate.weight`).
#[derive(Debug, Clone)]
pub struct FlintRouter {
    pub weight: Array,
    pub e_score_correction_bias: Param<Option<Array>>,
    pub use_sigmoid: bool,
}
impl_module_params!(FlintRouter; weight, e_score_correction_bias);

impl FlintRouter {
    pub fn new(hidden_size: i32, num_experts: i32, use_sigmoid: bool, use_bias: bool) -> Self {
        let bound = (hidden_size as f32).sqrt().recip();
        let weight = pmetal_runtime::compat::random::uniform_range(
            -bound,
            bound,
            &[num_experts, hidden_size],
            Dtype::Float32,
        );
        let mut e_score_correction_bias =
            Param::new(use_bias.then(|| Array::zeros_f32(&[num_experts])));
        e_score_correction_bias.freeze();
        Self {
            weight,
            e_score_correction_bias,
            use_sigmoid,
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
    ) -> Result<(Array, Array), Exception> {
        let out_dtype = x_flat.dtype_raw();
        let f32_dtype = Dtype::Float32.as_i32();
        let logits = x_flat
            .as_dtype(f32_dtype)
            .matmul(&self.weight.as_dtype(f32_dtype).t());

        if self.use_sigmoid {
            let scores = nn::sigmoid(&logits);
            let selection = match &self.e_score_correction_bias.value {
                Some(b) => scores.add(&b.as_dtype(f32_dtype)),
                None => scores.clone(),
            };
            let (inds, weights) = if residency_bias > 0.0 && resident_mask.is_some() {
                topk_normalize_residency(
                    &scores,
                    Some(&selection),
                    resident_mask,
                    top_k,
                    train_top_k,
                    norm_topk_prob,
                    norm_rescale,
                    residency_bias,
                )?
            } else {
                let (inds, weights) = pmetal_runtime::native_moe::top_k_scores_residency(
                    &scores,
                    &selection,
                    top_k,
                    train_top_k,
                    norm_topk_prob,
                    norm_rescale,
                );
                (inds.as_type::<i32>(), weights)
            };
            Ok((inds, weights.as_dtype(out_dtype)))
        } else {
            Ok(pmetal_runtime::native_moe::route_top_k_residency(
                &logits,
                resident_mask,
                top_k,
                train_top_k,
                norm_topk_prob,
                norm_rescale,
                residency_bias,
                out_dtype,
            ))
        }
    }
}

/// Flint sparse MoE block (`mlp.gate`, `mlp.switch_mlp`, optional `mlp.shared_experts`).
#[derive(Debug, Clone)]
pub struct FlintMoeBlock {
    pub top_k: usize,
    pub train_top_k: usize,
    pub norm_topk_prob: bool,
    pub norm_rescale: bool,
    pub residency_bias: f32,
    pub routed_scaling_factor: f32,
    pub gate: FlintRouter,
    pub switch_mlp: SwitchMlp,
    pub shared_experts: Option<SwiGluMlp>,
}
impl_module_params!(FlintMoeBlock; gate, switch_mlp, shared_experts);

impl FlintMoeBlock {
    pub fn new(config: &FlintConfig) -> Result<Self, Exception> {
        let num_experts = config.num_experts;
        if num_experts <= 0
            || config.num_experts_per_tok < 1
            || config.num_experts_per_tok > num_experts
        {
            return Err(Exception::custom(format!(
                "flint: num_experts_per_tok {} not within 1..={num_experts}",
                config.num_experts_per_tok
            )));
        }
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
            gate: FlintRouter::new(
                config.hidden_size,
                num_experts,
                config.router_activation == "sigmoid",
                config.use_expert_bias,
            ),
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
                    "flint: moe_top_k {k} must be within 1..={num_experts}"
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
            .ok_or_else(|| Exception::custom("flint: empty input shape"))?;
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
        )?;
        let mut routed = self
            .switch_mlp
            .forward(&flat, &indices, &weights)?
            .reshape(&shape);
        if (self.routed_scaling_factor - 1.0).abs() > 1e-6 {
            let scale = Array::from_f32(self.routed_scaling_factor).as_dtype(routed.dtype_raw());
            routed = routed.multiply(&scale);
        }
        if let Some(ref mut shared) = self.shared_experts {
            let shared_out = shared.forward(x)?;
            routed = routed.add(&shared_out);
        }
        Ok(routed)
    }
}

/// Flint feed-forward block: dense SwiGLU or sparse MoE.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FlintFeedForward {
    Dense(SwiGluMlp),
    MoE(FlintMoeBlock),
}

impl VisitLinears for FlintFeedForward {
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

impl ModuleParameters for FlintFeedForward {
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

impl FlintFeedForward {
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        match self {
            Self::Dense(m) => m.forward(x),
            Self::MoE(m) => m.forward(x),
        }
    }
}

impl MlpModule for FlintFeedForward {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        FlintFeedForward::forward(self, x)
    }
}

/// Flint pre-norm decoder layer composed via [`PreNormDecoderLayer`].
pub type FlintDecoderLayer = PreNormDecoderLayer<FlintAttention, FlintFeedForward>;

fn build_flint_layer(
    config: &FlintConfig,
    layer_idx: usize,
) -> Result<FlintDecoderLayer, Exception> {
    let attn = build_flint_attention(config)?;
    let mlp = if config.use_moe_at(layer_idx) {
        FlintFeedForward::MoE(FlintMoeBlock::new(config)?)
    } else {
        FlintFeedForward::Dense(SwiGluMlp::new_dims(
            config.hidden_size,
            config.intermediate_size,
            false,
        )?)
    };
    PreNormDecoderLayer::new_rms_norm(attn, mlp, config.hidden_size, config.rms_norm_eps)
}

/// Flint base transformer trunk.
#[derive(Debug, Clone)]
pub struct FlintModel {
    pub config: FlintConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<FlintDecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(FlintModel; embed_tokens, layers, norm);

impl FlintModel {
    pub fn new(config: FlintConfig) -> Result<Self, Exception> {
        config.validate()?;
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| build_flint_layer(&config, i))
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

/// Full Flint 40B-A2.5B causal language model.
#[derive(Debug, Clone)]
pub struct FlintForCausalLM {
    pub model: FlintModel,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(FlintForCausalLM; model, lm_head);

impl FlintForCausalLM {
    pub fn new(config: FlintConfig) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = FlintModel::new(config)?;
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
        create_kv_cache(&self.model.config, max_seq_len)
    }

    pub fn config(&self) -> &FlintConfig {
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
            if let FlintFeedForward::MoE(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.top_k);
            }
        }
    }

    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        for layer in &mut self.model.layers {
            if let FlintFeedForward::MoE(block) = &mut layer.mlp {
                block.set_routing_override(override_cfg)?;
            }
        }
        Ok(())
    }
}

crate::impl_moe_offloadable!(
    FlintForCausalLM,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, FlintFeedForward::MoE(b) if b.switch_mlp.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.mlp {
        FlintFeedForward::MoE(b) => b.switch_mlp.offloaded_experts(),
        FlintFeedForward::Dense(_) => None,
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
                    FlintFeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    FlintFeedForward::Dense(_) => None,
                }),
        )
    },
);

impl_causal_lm_model!(FlintForCausalLM, FlintConfig);

/// Canonicalize Flint checkpoint weight keys and stack routed experts.
pub fn sanitize_flint_weights(
    weights: HashMap<String, Array>,
) -> Result<HashMap<String, Array>, Exception> {
    let remapped: HashMap<String, Array> = weights
        .into_iter()
        .map(|(k, v)| {
            let nk = if k.contains(".mlp.router.") {
                k.replace(".mlp.router.", ".mlp.gate.")
            } else {
                k
            };
            (nk, v)
        })
        .collect();
    stack_experts("flint", remapped)
}

/// Load a Flint checkpoint under `policy` with optional routed-expert skip for SSD offload.
pub fn load_flint_weights_with_options(
    model: &mut FlintForCausalLM,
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
                && (key.contains(".mlp.experts.") || key.contains(".mlp.switch_mlp.")))
        },
        |weights, packed| {
            packed.rename(|name| {
                if name.contains(".mlp.router") {
                    name.replace(".mlp.router", ".mlp.gate")
                } else {
                    name.to_string()
                }
            });
            sanitize_flint_weights(weights).map_err(|e| LoadError::SafeTensors(e.to_string()))
        },
    )
}

/// Load a Flint checkpoint under `policy`.
pub fn load_flint_weights(
    model: &mut FlintForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
) -> Result<(), LoadError> {
    load_flint_weights_with_options(model, model_dir, policy, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::ModuleParametersExt;

    fn tiny_flint_config() -> FlintConfig {
        FlintConfig {
            model_type: "flint".to_string(),
            vocab_size: 48,
            hidden_size: 16,
            intermediate_size: 32,
            moe_intermediate_size: Some(16),
            shared_expert_intermediate_size: Some(16),
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            max_position_embeddings: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 1.0,
            attention_bias: false,
            qk_norm: true,
            num_experts: 4,
            num_experts_per_tok: 2,
            n_shared_experts: 1,
            first_k_dense_replace: 1,
            decoder_sparse_step: 1,
            mlp_only_layers: Vec::new(),
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            router_activation: "softmax".to_string(),
            use_expert_bias: false,
            tie_word_embeddings: true,
            rope_scaling: None,
            rope_parameters: None,
        }
    }

    #[test]
    fn parses_flint_40b_a2_5b_config() {
        let json = r#"{
            "architectures": ["FlintForCausalLM"],
            "model_type": "flint",
            "vocab_size": 131072,
            "hidden_size": 3072,
            "intermediate_size": 8192,
            "moe_intermediate_size": 1024,
            "num_hidden_layers": 40,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": 64,
            "num_experts_per_tok": 4,
            "n_shared_experts": 1,
            "first_k_dense_replace": 1,
            "qk_norm": true
        }"#;
        let cfg: FlintConfig = json5::from_str(json).unwrap();
        cfg.validate().unwrap();
        assert!(!cfg.use_moe_at(0));
        assert!(cfg.use_moe_at(1));
        assert_eq!(cfg.num_experts, 64);
        assert_eq!(cfg.num_experts_per_tok, 4);
        assert_eq!(cfg.get_shared_expert_intermediate_size(), Some(1024));
    }

    #[test]
    #[serial_test::serial]
    fn flint_kv_cached_decode_matches_uncached_and_supports_routing_override() {
        let cfg = tiny_flint_config();
        let mut model = FlintForCausalLM::new(cfg.clone()).unwrap();
        model.eval().unwrap();

        let ids = Array::from_i32_slice(&[2, 6, 10, 14, 18]).reshape(&[1, 5]);
        let full = model.forward(&ids, None).unwrap();
        full.eval();

        let mut cache = model.create_cache(16);
        let prefill = Array::from_i32_slice(&[2, 6, 10]).reshape(&[1, 3]);
        let _ = model
            .forward_with_cache(&prefill, None, Some(&mut cache))
            .unwrap();
        let step4 = model
            .forward_with_cache_last(
                &Array::from_i32_slice(&[14]).reshape(&[1, 1]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        let step5 = model
            .forward_with_cache_last(
                &Array::from_i32_slice(&[18]).reshape(&[1, 1]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        step4.eval();
        step5.eval();

        assert_eq!(cache.seq_len(), 5);
        let vocab = cfg.vocab_size as usize;
        let want = &full.as_slice::<f32>()[4 * vocab..5 * vocab];
        let got = step5.as_slice::<f32>();
        let max_diff = want
            .iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "Flint cached vs uncached diff {max_diff}");

        model
            .set_moe_routing_override(MoeRoutingOverride {
                top_k: Some(1),
                norm_rescale: true,
                residency_bias: 0.25,
            })
            .unwrap();
        let out_override = model.forward(&ids, None).unwrap();
        out_override.eval();
        assert_eq!(out_override.shape(), &[1, 5, cfg.vocab_size]);
    }

    #[test]
    #[serial_test::serial]
    fn flint_sanitize_and_placeholder_offload() {
        let mut raw = HashMap::new();
        raw.insert(
            "model.layers.1.mlp.router.weight".to_string(),
            Array::ones_f32(&[2, 16]),
        );
        for e in 0..2 {
            raw.insert(
                format!("model.layers.1.mlp.experts.{e}.gate_proj.weight"),
                Array::ones_f32(&[16, 16]),
            );
            raw.insert(
                format!("model.layers.1.mlp.experts.{e}.up_proj.weight"),
                Array::ones_f32(&[16, 16]),
            );
            raw.insert(
                format!("model.layers.1.mlp.experts.{e}.down_proj.weight"),
                Array::ones_f32(&[16, 16]),
            );
        }
        let clean = sanitize_flint_weights(raw).unwrap();
        assert!(clean.contains_key("model.layers.1.mlp.gate.weight"));
        assert_eq!(
            clean["model.layers.1.mlp.switch_mlp.gate_proj.weight"].shape(),
            &[2, 16, 16]
        );

        let mut model = FlintForCausalLM::new(tiny_flint_config()).unwrap();
        assert!(!model.requires_expert_offloading());
        model.use_placeholder_experts();
        assert!(model.requires_expert_offloading());
    }
}
