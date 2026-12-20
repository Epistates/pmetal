//! Liquid AI LFM2 MoE / LFM2.5-24B-A2B hybrid short-convolution, GQA attention,
//! and sparse Mixture-of-Experts architecture (`lfm2_moe`, `Lfm2MoeForCausalLM`).
//!
//! Implements the LFM2-MoE / LFM2.5-24B-A2B family:
//! - Per-layer hybrid operator schedule (`conv`, `full_attention`, optional `sliding_attention`)
//! - Gated depthwise causal short convolution (`B, C, x`) with cached `MambaCache` decode state
//! - Grouped-query attention with QK RMSNorm and RoPE (via [`GqaAttention`])
//! - Dense SwiGLU prefix layers (`layer_idx < num_dense_layers`) followed by sparse MoE layers
//! - Sigmoid + bias-corrected (`expert_bias` / `e_score_correction_bias`) or softmax top-k routing
//!   with runtime [`MoeRoutingOverride`] (`top_k`, `norm_rescale`, `residency_bias`)
//! - Stacked [`SwitchMlp`] routed experts + full [`crate::common::MoeOffloadable`] SSD/NVMe expert offload.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache, MambaCacheEntry};
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{
    Array, Dtype, Exception, Module, ModuleParamMut, ModuleParamRef, ModuleParameters, Param,
    VisitLinears, nn, ops,
};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::checkpointing::checkpointed_layer;
use crate::common::switch_mlp::SwitchMlp;
use crate::common::{
    GqaAttention, GqaAttentionConfig, SwiGluMlp, build_lm_head, build_rms_norm, project_lm_head,
};
use crate::loader::{LoadError, LoadPolicy};
use crate::moe_routing::{MoeRoutingOverride, topk_normalize_residency};
use crate::{impl_causal_lm_model, impl_model_config};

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
                if i % 4 == 2 {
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
        let types = self.effective_layer_types();
        if types.len() != self.num_hidden_layers as usize {
            return Err(Exception::custom(format!(
                "lfm2_moe: layer_types length {} does not match num_hidden_layers {}",
                types.len(),
                self.num_hidden_layers
            )));
        }
        for ty in &types {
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
        let has_moe = (0..self.num_hidden_layers as usize).any(|i| self.is_moe_layer(i));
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

// ============================================================================
// Short Convolution & Attention
// ============================================================================

/// LFM2-MoE gated depthwise causal short convolution (`model.layers.{i}.conv`).
#[derive(Debug, Clone)]
pub struct Lfm2MoeShortConv {
    pub conv: nn::Conv1d,
    pub in_proj: nn::Linear,
    pub out_proj: nn::Linear,
    pub conv_kernel_size: i32,
    pub hidden_size: i32,
}
impl_module_params!(Lfm2MoeShortConv; conv, in_proj, out_proj);

impl Lfm2MoeShortConv {
    pub fn new(config: &Lfm2MoeConfig) -> Result<Self, Exception> {
        let hidden = config.hidden_size;
        let kernel = config.conv_l_cache;
        let conv = nn::Conv1dBuilder::new(hidden, hidden, kernel)
            .bias(config.conv_bias)
            .groups(hidden)
            .padding(0)
            .build()?;
        let in_proj = nn::LinearBuilder::new(hidden, 3 * hidden)
            .bias(config.conv_bias)
            .build()?;
        let out_proj = nn::LinearBuilder::new(hidden, hidden)
            .bias(config.conv_bias)
            .build()?;
        Ok(Self {
            conv,
            in_proj,
            out_proj,
            conv_kernel_size: kernel,
            hidden_size: hidden,
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        cache_entry: Option<&mut MambaCacheEntry>,
    ) -> Result<Array, Exception> {
        let batch = x.dim(0);
        let hidden = self.hidden_size;
        let bcx = Module::forward(&mut self.in_proj, x)?;
        let b_gate = ops::slice_axis(&bcx, -1, 0, hidden);
        let c_gate = ops::slice_axis(&bcx, -1, hidden, 2 * hidden);
        let x_val = ops::slice_axis(&bcx, -1, 2 * hidden, 3 * hidden);

        let bx = b_gate.multiply(&x_val);
        let padded = match cache_entry {
            Some(entry) => entry.update_conv_state(&bx, self.conv_kernel_size)?,
            None => {
                let pad_len = self.conv_kernel_size - 1;
                if pad_len > 0 {
                    let zeros = ops::zeros(&[batch, pad_len, hidden], bx.dtype());
                    ops::concatenate_axis(&[&zeros, &bx], 1)
                } else {
                    bx
                }
            }
        };
        let conv_out = Module::forward(&mut self.conv, &padded)?;
        let gated = c_gate.multiply(&conv_out);
        Module::forward(&mut self.out_proj, &gated)
    }
}

/// LFM2-MoE attention layer (shared [`GqaAttention`] with QK-norm and optional sliding window).
pub type Lfm2MoeAttention = GqaAttention;

fn build_lfm2_moe_attention(
    config: &Lfm2MoeConfig,
    layer_type: &str,
) -> Result<Lfm2MoeAttention, Exception> {
    let window = if layer_type == "sliding_attention" {
        config.sliding_window
    } else {
        None
    };
    GqaAttentionConfig::new(
        config.hidden_size,
        config.num_attention_heads,
        config.num_kv_heads(),
        config.get_head_dim(),
    )
    .with_qk_norm(config.use_qk_norm, config.norm_eps)
    .with_sliding_window(window, window.is_some())
    .build(config.rotary()?)
}

// ============================================================================
// Router & Sparse MoE Block
// ============================================================================

/// LFM2-MoE router (`feed_forward.gate.weight` + optional `e_score_correction_bias`).
#[derive(Debug, Clone)]
pub struct Lfm2MoeRouter {
    /// `[num_experts, hidden_size]`
    pub weight: Array,
    /// Optional load-balancing bias `[num_experts]` used with sigmoid routing.
    pub e_score_correction_bias: Param<Option<Array>>,
    pub use_expert_bias: bool,
}
impl_module_params!(Lfm2MoeRouter; weight, e_score_correction_bias);

impl Lfm2MoeRouter {
    pub fn new(hidden_size: i32, num_experts: i32, use_expert_bias: bool) -> Self {
        let bound = (hidden_size as f32).sqrt().recip();
        let weight = pmetal_runtime::compat::random::uniform_range(
            -bound,
            bound,
            &[num_experts, hidden_size],
            Dtype::Float32,
        );
        let mut e_score_correction_bias =
            Param::new(use_expert_bias.then(|| Array::zeros_f32(&[num_experts])));
        e_score_correction_bias.freeze();
        Self {
            weight,
            e_score_correction_bias,
            use_expert_bias,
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

        if self.use_expert_bias {
            let scores = nn::sigmoid(&logits);
            let selection = match &self.e_score_correction_bias.value {
                Some(bias) => scores.add(&bias.as_dtype(f32_dtype)),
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

/// LFM2-MoE sparse routed block (`feed_forward.gate`, `feed_forward.switch_mlp`).
#[derive(Debug, Clone)]
pub struct Lfm2MoeSparseBlock {
    pub top_k: usize,
    pub train_top_k: usize,
    pub norm_topk_prob: bool,
    pub norm_rescale: bool,
    pub residency_bias: f32,
    pub routed_scaling_factor: f32,
    pub gate: Lfm2MoeRouter,
    pub switch_mlp: SwitchMlp,
}
impl_module_params!(Lfm2MoeSparseBlock; gate, switch_mlp);

impl Lfm2MoeSparseBlock {
    pub fn new(config: &Lfm2MoeConfig) -> Result<Self, Exception> {
        let num_experts = config.num_experts;
        if num_experts <= 0
            || config.num_experts_per_tok < 1
            || config.num_experts_per_tok > num_experts
        {
            return Err(Exception::custom(format!(
                "lfm2_moe: num_experts_per_tok {} not within 1..={num_experts}",
                config.num_experts_per_tok
            )));
        }
        Ok(Self {
            top_k: config.num_experts_per_tok as usize,
            train_top_k: config.num_experts_per_tok as usize,
            norm_topk_prob: config.norm_topk_prob,
            norm_rescale: false,
            residency_bias: 0.0,
            routed_scaling_factor: config.routed_scaling_factor,
            gate: Lfm2MoeRouter::new(config.hidden_size, num_experts, config.use_expert_bias),
            switch_mlp: SwitchMlp::new(
                num_experts,
                config.hidden_size,
                config.moe_intermediate_size,
                config.num_experts_per_tok as usize,
            ),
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
                    "lfm2_moe: moe_top_k {k} must be within 1..={num_experts}"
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
            .ok_or_else(|| Exception::custom("lfm2_moe: empty input shape"))?;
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
        Ok(routed)
    }
}

/// Per-layer LFM2-MoE feed-forward block (dense SwiGLU prefix or sparse routed MoE).
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Lfm2MoeFeedForward {
    Dense(SwiGluMlp),
    MoE(Lfm2MoeSparseBlock),
}

impl VisitLinears for Lfm2MoeFeedForward {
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

impl ModuleParameters for Lfm2MoeFeedForward {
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

impl Lfm2MoeFeedForward {
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        match self {
            Self::Dense(m) => m.forward(x),
            Self::MoE(m) => m.forward(x),
        }
    }
}

// ============================================================================
// Decoder Layer, Model & Causal LM
// ============================================================================

/// LFM2-MoE hybrid decoder layer (`conv` or `self_attn` + dense/MoE `feed_forward`).
#[derive(Debug, Clone)]
pub struct Lfm2MoeDecoderLayer {
    pub self_attn: Option<Lfm2MoeAttention>,
    pub conv: Option<Lfm2MoeShortConv>,
    pub feed_forward: Lfm2MoeFeedForward,
    pub operator_norm: nn::RmsNorm,
    pub ffn_norm: nn::RmsNorm,
}
impl_module_params!(
    Lfm2MoeDecoderLayer;
    self_attn,
    conv,
    feed_forward,
    operator_norm,
    ffn_norm
);

impl Lfm2MoeDecoderLayer {
    pub fn new(
        config: &Lfm2MoeConfig,
        layer_idx: usize,
        layer_type: &str,
    ) -> Result<Self, Exception> {
        let (self_attn, conv) = match layer_type {
            "conv" => (None, Some(Lfm2MoeShortConv::new(config)?)),
            "full_attention" | "sliding_attention" => {
                (Some(build_lfm2_moe_attention(config, layer_type)?), None)
            }
            other => {
                return Err(Exception::custom(format!(
                    "lfm2_moe: unknown layer_type {other:?}"
                )));
            }
        };
        let feed_forward = if config.is_moe_layer(layer_idx) {
            Lfm2MoeFeedForward::MoE(Lfm2MoeSparseBlock::new(config)?)
        } else {
            Lfm2MoeFeedForward::Dense(SwiGluMlp::new_dims(
                config.hidden_size,
                config.intermediate_size,
                false,
            )?)
        };
        Ok(Self {
            self_attn,
            conv,
            feed_forward,
            operator_norm: build_rms_norm(config.hidden_size, config.norm_eps)?,
            ffn_norm: build_rms_norm(config.hidden_size, config.norm_eps)?,
        })
    }

    pub fn forward_with_caches(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        kv_cache: Option<(&mut KVCache, usize)>,
        conv_entry: Option<&mut MambaCacheEntry>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let normed = self.operator_norm.forward(x);
        let op_out = if let Some(ref mut attn) = self.self_attn {
            attn.forward_with_cache(&normed, mask, kv_cache, positions)?
        } else if let Some(ref mut conv) = self.conv {
            conv.forward(&normed, conv_entry)?
        } else {
            return Err(Exception::custom(
                "Lfm2MoeDecoderLayer has neither self_attn nor conv",
            ));
        };
        let h = x.add(&op_out);
        let ffn_in = self.ffn_norm.forward(&h);
        let ffn_out = self.feed_forward.forward(&ffn_in)?;
        Ok(h.add(&ffn_out))
    }
}

/// Base LFM2-MoE hybrid transformer model trunk.
#[derive(Debug, Clone)]
pub struct Lfm2MoeModel {
    pub config: Lfm2MoeConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<Lfm2MoeDecoderLayer>,
    pub embedding_norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(Lfm2MoeModel; embed_tokens, layers, embedding_norm);

impl Lfm2MoeModel {
    pub fn new(config: Lfm2MoeConfig) -> Result<Self, Exception> {
        config.validate()?;
        let layer_types = config.effective_layer_types();
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = layer_types
            .iter()
            .enumerate()
            .map(|(i, ty)| Lfm2MoeDecoderLayer::new(&config, i, ty))
            .collect::<Result<Vec<_>, _>>()?;
        let embedding_norm = build_rms_norm(config.hidden_size, config.norm_eps)?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            embedding_norm,
            grad_checkpoint: false,
        })
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None, None, None, None)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None, None, positions, None)
    }

    pub fn forward_with_caches(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        mut kv_cache: Option<&mut KVCache>,
        mut mamba_cache: Option<&mut MambaCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        let mut hidden = Module::forward(&mut self.embed_tokens, input_ids)?;
        let use_ckpt = self.grad_checkpoint && kv_cache.is_none() && mamba_cache.is_none();

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let layer_kv = kv_cache.as_deref_mut().map(|c| (c, layer_idx));
            let layer_conv = mamba_cache
                .as_deref_mut()
                .and_then(|mc| mc.get_mut(layer_idx));
            hidden = if use_ckpt && layer.self_attn.is_some() {
                checkpointed_layer(layer, &hidden, mask, positions, |l, x, m, p| {
                    l.forward_with_caches(x, m, None, None, p)
                })?
            } else {
                layer.forward_with_caches(&hidden, mask, layer_kv, layer_conv, positions)?
            };
            if let Some(buf) = capture.as_deref_mut()
                && buf.wants_hidden_for(layer_idx)
            {
                buf.record_hidden(layer_idx, hidden.clone());
            }
        }
        Module::forward(&mut self.embedding_norm, &hidden)
    }
}

/// Full LFM2-MoE / LFM2.5-24B-A2B causal language model.
#[derive(Debug, Clone)]
pub struct Lfm2MoeForCausalLM {
    pub model: Lfm2MoeModel,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(Lfm2MoeForCausalLM; model, lm_head);

impl Lfm2MoeForCausalLM {
    pub fn new(config: Lfm2MoeConfig) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = Lfm2MoeModel::new(config)?;
        Ok(Self { model, lm_head })
    }

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(input_ids, mask, None, None)
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_caches(input_ids, mask, kv_cache, mamba_cache, None, None)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_caches(input_ids, mask, kv_cache, mamba_cache, None, None)?;
        let last = last_token_hidden(&hidden);
        self.lm_head_forward(&last)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_positions(input_ids, mask, positions)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward_with_caches(
            input_ids,
            mask,
            kv_cache,
            mamba_cache,
            None,
            Some(capture),
        )?;
        self.lm_head_forward(&hidden)
    }

    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        self.lm_head_forward(hidden_states)
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        KVCache::new(KVCacheConfig::new(
            self.model.config.num_hidden_layers as usize,
            max_seq_len,
            self.model.config.num_kv_heads() as usize,
            self.model.config.get_head_dim() as usize,
        ))
    }

    pub fn create_mamba_cache(&self) -> MambaCache {
        MambaCache::new(self.model.config.num_hidden_layers as usize)
    }

    pub fn config(&self) -> &Lfm2MoeConfig {
        &self.model.config
    }

    pub fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.grad_checkpoint = true;
    }

    pub fn disable_gradient_checkpointing(&mut self) {
        self.model.grad_checkpoint = false;
    }

    /// Replace routed expert stacks with `[1, 1, 1]` placeholders before SSD-offloaded load.
    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let Lfm2MoeFeedForward::MoE(block) = &mut layer.feed_forward {
                block.switch_mlp = SwitchMlp::new_placeholder(block.top_k);
            }
        }
    }

    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        for layer in &mut self.model.layers {
            if let Lfm2MoeFeedForward::MoE(block) = &mut layer.feed_forward {
                block.set_routing_override(override_cfg)?;
            }
        }
        Ok(())
    }
}

crate::impl_moe_offloadable!(
    Lfm2MoeForCausalLM,
    requires: |this| this.model.layers.iter().any(|l| matches!(
        &l.feed_forward,
        Lfm2MoeFeedForward::MoE(b) if b.switch_mlp.is_placeholder()
    )),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.feed_forward {
        Lfm2MoeFeedForward::MoE(b) => b.switch_mlp.offloaded_experts(),
        Lfm2MoeFeedForward::Dense(_) => None,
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
                .filter_map(|(i, l)| match &mut l.feed_forward {
                    Lfm2MoeFeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    Lfm2MoeFeedForward::Dense(_) => None,
                }),
        )
    },
);

impl_causal_lm_model!(Lfm2MoeForCausalLM, Lfm2MoeConfig);

// ============================================================================
// Weight Sanitization & Loader
// ============================================================================

/// Canonicalize a single LFM2-MoE module or parameter key from HF/TensorFold/MLX
/// conventions into PMetal's parameter tree (`feed_forward.*`, `operator_norm`,
/// `ffn_norm`, `embedding_norm`).
fn canonicalize_lfm2_moe_key(key: &str) -> String {
    let mut k = key.to_string();
    if k == "model.norm.weight" {
        return "model.embedding_norm.weight".to_string();
    }
    if k.contains(".input_layernorm.") {
        k = k.replace(".input_layernorm.", ".operator_norm.");
    }
    if k.contains(".post_attention_layernorm.") {
        k = k.replace(".post_attention_layernorm.", ".ffn_norm.");
    }
    if k.contains(".mlp.") {
        k = k.replace(".mlp.", ".feed_forward.");
    }
    if k.ends_with(".feed_forward.expert_bias") {
        k = k.replace(
            ".feed_forward.expert_bias",
            ".feed_forward.gate.e_score_correction_bias",
        );
    }
    // Dense SwiGLU projection aliases (`w1` -> `gate_proj`, `w3` -> `up_proj`, `w2` -> `down_proj`).
    for (src, dst) in [
        (".feed_forward.w1.", ".feed_forward.gate_proj."),
        (".feed_forward.w3.", ".feed_forward.up_proj."),
        (".feed_forward.w2.", ".feed_forward.down_proj."),
    ] {
        if k.contains(src) {
            k = k.replace(src, dst);
        }
    }
    // Packed/quantized module name form without trailing `.weight`.
    for (src, dst) in [
        (".feed_forward.w1", ".feed_forward.gate_proj"),
        (".feed_forward.w3", ".feed_forward.up_proj"),
        (".feed_forward.w2", ".feed_forward.down_proj"),
    ] {
        if k.ends_with(src) {
            k = format!("{}{dst}", &k[..k.len() - src.len()]);
        }
    }
    k
}

/// Sanitize an LFM2-MoE checkpoint weight map:
/// - Transposes PyTorch `[C, 1, K]` depthwise conv weights into MLX `[C, K, 1]`
/// - Normalizes `w1`/`w3`/`w2`, `mlp`, `expert_bias`, and norm names
/// - Stacks per-expert `feed_forward.experts.{e}.{w1,w3,w2,gate_proj,up_proj,down_proj}`
///   and fused `feed_forward.experts.{gate_up_proj,down_proj}` into `feed_forward.switch_mlp.*`.
pub fn sanitize_lfm2_moe_weights(
    weights: HashMap<String, Array>,
    conv_kernel: i32,
) -> Result<HashMap<String, Array>, Exception> {
    let mut per_expert: HashMap<(String, String), BTreeMap<usize, Array>> = HashMap::new();
    let mut out = HashMap::with_capacity(weights.len());

    let put = |out: &mut HashMap<String, Array>, key: String, value: Array| match out
        .insert(key.clone(), value)
    {
        None => Ok(()),
        Some(_) => Err(Exception::custom(format!(
            "lfm2_moe: duplicate tensor key {key} across checkpoint layouts"
        ))),
    };

    for (raw_key, raw_val) in weights {
        let key = canonicalize_lfm2_moe_key(&raw_key);
        let value = if key.ends_with(".conv.conv.weight")
            && raw_val.ndim() == 3
            && raw_val.dim(1) == 1
            && raw_val.dim(2) == conv_kernel
            && conv_kernel != 1
        {
            raw_val.swap_axes(1, 2)
        } else {
            raw_val
        };

        if let Some(layer) = key.strip_suffix(".feed_forward.experts.gate_up_proj") {
            if value.ndim() != 3 || value.dim(1) % 2 != 0 {
                return Err(Exception::custom(format!(
                    "lfm2_moe: {key} has invalid shape {:?} for fused gate_up_proj",
                    value.shape()
                )));
            }
            let half = value.dim(1) / 2;
            let dst = format!("{layer}.feed_forward.switch_mlp");
            put(
                &mut out,
                format!("{dst}.gate_proj.weight"),
                ops::slice_axis(&value, 1, 0, half),
            )?;
            put(
                &mut out,
                format!("{dst}.up_proj.weight"),
                ops::slice_axis(&value, 1, half, 2 * half),
            )?;
            continue;
        }
        if let Some(layer) = key.strip_suffix(".feed_forward.experts.down_proj") {
            put(
                &mut out,
                format!("{layer}.feed_forward.switch_mlp.down_proj.weight"),
                value,
            )?;
            continue;
        }
        if let Some((layer, rest)) = key.split_once(".feed_forward.experts.")
            && let Some((idx_str, member)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
            && let Some(raw_proj) = member.strip_suffix(".weight")
        {
            let proj = match raw_proj {
                "w1" | "gate_proj" => Some("gate_proj"),
                "w3" | "up_proj" => Some("up_proj"),
                "w2" | "down_proj" => Some("down_proj"),
                _ => None,
            };
            if let Some(proj) = proj {
                per_expert
                    .entry((format!("{layer}.feed_forward"), proj.to_string()))
                    .or_default()
                    .insert(idx, value);
                continue;
            }
        }
        put(&mut out, key, value)?;
    }

    for ((layer, proj), by_index) in per_expert {
        let count = by_index.len();
        if let Some(missing) = (0..count).find(|e| !by_index.contains_key(e)) {
            return Err(Exception::custom(format!(
                "lfm2_moe: {layer}.experts.{missing}.{proj}.weight is missing from {count} experts"
            )));
        }
        let ordered: Vec<Array> = by_index.into_values().collect();
        put(
            &mut out,
            format!("{layer}.switch_mlp.{proj}.weight"),
            ops::stack_axis(&ordered, 0),
        )?;
    }

    Ok(out)
}

/// Load an LFM2-MoE checkpoint under `policy` with optional routed-expert skip for SSD offload.
pub fn load_lfm2_moe_weights_with_options(
    model: &mut Lfm2MoeForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
    skip_routed_experts: bool,
) -> Result<(), LoadError> {
    let conv_kernel = model.config().conv_l_cache;
    crate::loader::load_prepared_filtered(
        model,
        model_dir,
        policy,
        &[],
        |key| {
            !(skip_routed_experts
                && (key.contains(".feed_forward.experts.")
                    || key.contains(".feed_forward.switch_mlp.")
                    || key.contains(".mlp.experts.")
                    || key.contains(".mlp.switch_mlp.")))
        },
        |weights, packed| {
            packed.rename(canonicalize_lfm2_moe_key);
            sanitize_lfm2_moe_weights(weights, conv_kernel)
                .map_err(|e| LoadError::SafeTensors(e.to_string()))
        },
    )
}

/// Load an LFM2-MoE checkpoint under `policy`.
pub fn load_lfm2_moe_weights(
    model: &mut Lfm2MoeForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
) -> Result<(), LoadError> {
    load_lfm2_moe_weights_with_options(model, model_dir, policy, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::ModuleParametersExt;

    fn tiny_lfm2_moe_config() -> Lfm2MoeConfig {
        Lfm2MoeConfig {
            model_type: "lfm2_moe".to_string(),
            vocab_size: 48,
            hidden_size: 16,
            intermediate_size: 32,
            moe_intermediate_size: 16,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            max_position_embeddings: 64,
            norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            rope_scaling: None,
            rope_parameters: None,
            conv_bias: false,
            conv_l_cache: 3,
            layer_types: Some(vec![
                "conv".to_string(),
                "full_attention".to_string(),
                "conv".to_string(),
            ]),
            full_attn_idxs: None,
            sliding_window: None,
            num_experts: 4,
            num_experts_per_tok: 2,
            num_dense_layers: 1,
            use_expert_bias: true,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            use_qk_norm: true,
            tie_word_embeddings: true,
        }
    }

    #[test]
    fn parses_real_lfm25_24b_a2b_config_and_full_attn_idxs() {
        let json = r#"{
            "architectures": ["Lfm2MoeForCausalLM"],
            "model_type": "lfm2_moe",
            "vocab_size": 65536,
            "hidden_size": 2048,
            "intermediate_size": 7168,
            "moe_intermediate_size": 1792,
            "num_hidden_layers": 6,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "conv_L_cache": 3,
            "full_attn_idxs": [2, 5],
            "num_experts": 32,
            "num_experts_per_tok": 4,
            "num_dense_layers": 2,
            "use_expert_bias": true,
            "norm_topk_prob": true,
            "tie_word_embeddings": true
        }"#;
        let cfg: Lfm2MoeConfig = json5::from_str(json).unwrap();
        cfg.validate().unwrap();
        assert_eq!(
            cfg.effective_layer_types(),
            vec![
                "conv",
                "conv",
                "full_attention",
                "conv",
                "conv",
                "full_attention"
            ]
        );
        assert!(!cfg.is_moe_layer(0));
        assert!(!cfg.is_moe_layer(1));
        assert!(cfg.is_moe_layer(2));
        assert_eq!(cfg.conv_l_cache, 3);
    }

    #[test]
    #[serial_test::serial]
    fn lfm2_moe_hybrid_kv_and_conv_cached_decode_matches_uncached() {
        let cfg = tiny_lfm2_moe_config();
        let mut model = Lfm2MoeForCausalLM::new(cfg.clone()).unwrap();
        model.eval().unwrap();

        let ids = Array::from_i32_slice(&[1, 5, 9, 13, 17]).reshape(&[1, 5]);
        let full = model.forward(&ids, None).unwrap();
        full.eval();

        let mut kv = model.create_cache(16);
        let mut mamba = model.create_mamba_cache();
        let prefill = Array::from_i32_slice(&[1, 5, 9]).reshape(&[1, 3]);
        let _ = model
            .forward_with_cache(&prefill, None, Some(&mut kv), Some(&mut mamba))
            .unwrap();
        let step4 = model
            .forward_with_cache_last(
                &Array::from_i32_slice(&[13]).reshape(&[1, 1]),
                None,
                Some(&mut kv),
                Some(&mut mamba),
            )
            .unwrap();
        let step5 = model
            .forward_with_cache_last(
                &Array::from_i32_slice(&[17]).reshape(&[1, 1]),
                None,
                Some(&mut kv),
                Some(&mut mamba),
            )
            .unwrap();
        step4.eval();
        step5.eval();

        assert_eq!(kv.seq_len(), 5);
        let vocab = cfg.vocab_size as usize;
        let want = &full.as_slice::<f32>()[4 * vocab..5 * vocab];
        let got = step5.as_slice::<f32>();
        let max_diff = want
            .iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "LFM2-MoE cached vs uncached diff {max_diff}"
        );
    }

    #[test]
    #[serial_test::serial]
    fn sanitize_lfm2_moe_weights_stacks_hf_w123_and_transposes_conv() {
        let mut raw = HashMap::new();
        raw.insert(
            "model.layers.0.conv.conv.weight".to_string(),
            Array::ones_f32(&[16, 1, 3]),
        );
        raw.insert(
            "model.layers.0.feed_forward.w1.weight".to_string(),
            Array::ones_f32(&[32, 16]),
        );
        raw.insert(
            "model.layers.1.feed_forward.expert_bias".to_string(),
            Array::zeros_f32(&[2]),
        );
        for e in 0..2 {
            raw.insert(
                format!("model.layers.1.feed_forward.experts.{e}.w1.weight"),
                Array::ones_f32(&[16, 16]),
            );
            raw.insert(
                format!("model.layers.1.feed_forward.experts.{e}.w3.weight"),
                Array::ones_f32(&[16, 16]),
            );
            raw.insert(
                format!("model.layers.1.feed_forward.experts.{e}.w2.weight"),
                Array::ones_f32(&[16, 16]),
            );
        }
        let clean = sanitize_lfm2_moe_weights(raw, 3).unwrap();
        assert_eq!(
            clean["model.layers.0.conv.conv.weight"].shape(),
            &[16, 3, 1]
        );
        assert!(clean.contains_key("model.layers.0.feed_forward.gate_proj.weight"));
        assert!(clean.contains_key("model.layers.1.feed_forward.gate.e_score_correction_bias"));
        assert_eq!(
            clean["model.layers.1.feed_forward.switch_mlp.gate_proj.weight"].shape(),
            &[2, 16, 16]
        );
    }

    #[test]
    #[serial_test::serial]
    fn lfm2_moe_placeholder_offload_contract() {
        let mut model = Lfm2MoeForCausalLM::new(tiny_lfm2_moe_config()).unwrap();
        assert!(!model.requires_expert_offloading());
        model.use_placeholder_experts();
        assert!(model.requires_expert_offloading());
        assert!(model.offloaded_experts().is_none());
    }
}
