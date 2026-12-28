//! Mistral 4 architecture (`Mistral4ForCausalLM`).
//!
//! Covers Mistral-Small-4-119B-style (MLA + DSA sparse indexer + SwitchMlp MoE)
//! and Mistral-Large-4-style (cross-layer KV/index sharing + Pixtral vision):
//! - Unwraps `text_config` + `vision_config` (`PixtralVisionConfig`) +
//!   `spatial_merge_size` + `image_token_index` + `projector_hidden_act`
//! - Uses [`DeepSeekAttention`] (MLA + optional [`crate::architectures::deepseek::DeepseekSparseIndexer`] +
//!   optional cross-layer KV/index sharing + YaRN / `llama_4_scaling_beta`
//!   attention temperature scaling), or [`GqaAttention`] fallback when
//!   `kv_lora_rank` is absent
//! - Uses [`DeepSeekMoE`] (`SwitchMlp`, `impl_moe_offloadable!`) + optional
//!   dense prefix layers
//! - Lazily attaches [`PixtralVisionModel`] and [`Mistral3MultiModalProjector`]
//!   reused directly from `pixtral_vision.rs`.

use std::collections::HashMap;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_native_models::deepseek_native::{ScoringFunc, TopkMethod};
use pmetal_runtime::compat::{
    Array, Exception, ModuleParamMut, ModuleParamRef, ModuleParameters, VisitLinears, nn,
};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::RopeConfig;
use serde::{Deserialize, Serialize};

use super::deepseek::{DeepSeekAttention, DeepSeekConfig, DeepSeekMLP, DeepSeekMoE, SharedMlaKv};
use super::pixtral_vision::{
    Mistral3MultiModalProjector, PixtralVisionConfig, PixtralVisionModel, sanitize_mistral3_key,
};
use super::utils::LoadReport;
use crate::common::switch_mlp::SwitchMlp;
use crate::common::{
    GqaAttention, GqaAttentionConfig, build_lm_head, project_lm_head, rotary_embedding,
};
use crate::impl_causal_lm_model;
use crate::traits::ModelConfig;

fn default_model_type() -> String {
    "mistral4".to_string()
}
fn default_vocab_size() -> i32 {
    131_072
}
fn default_hidden_size() -> i32 {
    4096
}
fn default_intermediate_size() -> i32 {
    14_336
}
fn default_moe_intermediate_size() -> i32 {
    2048
}
fn default_num_hidden_layers() -> i32 {
    32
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
fn default_one_i32() -> i32 {
    1
}
fn default_true() -> bool {
    true
}
fn default_projector_hidden_act() -> String {
    "gelu".to_string()
}
fn default_spatial_merge_size() -> i32 {
    2
}

/// Configuration for `Mistral4ForCausalLM` (flat or nested `text_config`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mistral4Config {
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
    #[serde(default)]
    pub head_dim: Option<i32>,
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

    // --- MLA + DSA sparse indexer (absent => GQA fallback) ---
    #[serde(default)]
    pub kv_lora_rank: Option<i32>,
    #[serde(default)]
    pub q_lora_rank: Option<i32>,
    #[serde(default)]
    pub qk_nope_head_dim: Option<i32>,
    #[serde(default)]
    pub qk_rope_head_dim: Option<i32>,
    #[serde(default)]
    pub v_head_dim: Option<i32>,
    #[serde(default)]
    pub index_topk: Option<i32>,
    #[serde(default)]
    pub index_n_heads: Option<i32>,
    #[serde(default)]
    pub index_head_dim: Option<i32>,

    // --- Attention temperature scaling (Llama-4 / Mistral-4 log-position beta) ---
    #[serde(default)]
    pub llama_4_scaling_beta: Option<f32>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<i32>,

    // --- Cross-layer KV / indexer sharing (Mistral-Large-4) ---
    /// Explicit per-layer source index (`kv_source_layers[i] = Some(src)` means
    /// layer `i` reuses layer `src`'s KV cache and sparse indexer selection).
    #[serde(default)]
    pub kv_source_layers: Option<Vec<Option<usize>>>,
    /// Trailing `num_kv_shared_layers` layers share KV/index from the last
    /// non-shared layer (Gemma-3n / Mistral-Large-4 convenience field).
    #[serde(default)]
    pub num_kv_shared_layers: Option<usize>,

    // --- MoE ---
    #[serde(default)]
    pub n_routed_experts: Option<i32>,
    #[serde(default)]
    pub n_shared_experts: Option<i32>,
    #[serde(default = "default_one_i32")]
    pub num_experts_per_tok: i32,
    #[serde(default = "default_one_f32")]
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

    // --- Multimodal Pixtral wrapper fields ---
    #[serde(default)]
    pub vision_config: Option<PixtralVisionConfig>,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: i32,
    #[serde(default)]
    pub image_token_index: Option<i32>,
    #[serde(default = "default_projector_hidden_act")]
    pub projector_hidden_act: String,
}

fn default_one_f32() -> f32 {
    1.0
}

impl Default for Mistral4Config {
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
            head_dim: Some(128),
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            rope_scaling: None,
            attention_bias: false,
            tie_word_embeddings: false,
            kv_lora_rank: None,
            q_lora_rank: None,
            qk_nope_head_dim: None,
            qk_rope_head_dim: None,
            v_head_dim: None,
            index_topk: None,
            index_n_heads: None,
            index_head_dim: None,
            llama_4_scaling_beta: None,
            original_max_position_embeddings: None,
            kv_source_layers: None,
            num_kv_shared_layers: None,
            n_routed_experts: Some(8),
            n_shared_experts: Some(1),
            num_experts_per_tok: 2,
            routed_scaling_factor: 1.0,
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
            topk_method: None,
            scoring_func: None,
            moe_layer_freq: 1,
            first_k_dense_replace: 0,
            vision_config: None,
            spatial_merge_size: default_spatial_merge_size(),
            image_token_index: None,
            projector_hidden_act: default_projector_hidden_act(),
        }
    }
}

impl Mistral4Config {
    /// Parse a flat or multimodal-wrapped (`text_config` + `vision_config`) `config.json`.
    pub fn from_config_json(content: &str) -> Result<Self, Exception> {
        let value = crate::dispatcher::config_value(content)?;
        Self::from_config_value(&value)
    }

    pub fn from_config_value(value: &serde_json::Value) -> Result<Self, Exception> {
        let mut text_val = if let Some(tc) = value.get("text_config").filter(|v| v.is_object()) {
            tc.clone()
        } else {
            value.clone()
        };
        if let Some(obj) = text_val.as_object_mut() {
            for key in [
                "model_type",
                "vision_config",
                "spatial_merge_size",
                "image_token_index",
                "projector_hidden_act",
            ] {
                if !obj.contains_key(key)
                    && let Some(v) = value.get(key)
                {
                    obj.insert(key.to_string(), v.clone());
                }
            }
            if !obj.contains_key("rope_scaling")
                && let Some(rp) = obj.get("rope_parameters").cloned()
            {
                if let Some(theta) = rp.get("rope_theta").cloned() {
                    obj.entry("rope_theta".to_string()).or_insert(theta);
                }
                obj.insert("rope_scaling".to_string(), rp);
            }
        }
        let mut cfg: Self = serde_json::from_value(text_val)
            .map_err(|e| Exception::custom(format!("Mistral4Config: {e}")))?;
        if let Some(ref mut vc) = cfg.vision_config {
            vc.spatial_merge_size = cfg.spatial_merge_size;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn uses_mla(&self) -> bool {
        self.kv_lora_rank.is_some()
    }

    pub fn gqa_num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn gqa_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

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

    /// Resolve which earlier layer (if any) supplies cross-layer KV and sparse
    /// indexer masks for `layer_idx`.
    pub fn kv_source_for_layer(&self, layer_idx: usize) -> Option<usize> {
        if let Some(ref map) = self.kv_source_layers {
            return map
                .get(layer_idx)
                .copied()
                .flatten()
                .filter(|&src| src < layer_idx);
        }
        if let Some(shared_count) = self.num_kv_shared_layers
            && shared_count > 0
        {
            let total = self.num_hidden_layers as usize;
            let first_shared = total.saturating_sub(shared_count);
            if layer_idx >= first_shared && first_shared > 0 {
                return Some(first_shared - 1);
            }
        }
        None
    }

    pub fn to_deepseek_config(&self) -> DeepSeekConfig {
        let kv_lora_rank = self.kv_lora_rank.unwrap_or(512);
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
            kv_lora_rank,
            q_lora_rank: self.q_lora_rank,
            qk_rope_head_dim: self.qk_rope_head_dim.unwrap_or(64),
            v_head_dim: self.v_head_dim.unwrap_or(128),
            qk_nope_head_dim: self.qk_nope_head_dim.unwrap_or(128),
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
                "Mistral4Config: hidden_size, num_hidden_layers, and num_attention_heads must be positive",
            ));
        }
        if let Some(ref vc) = self.vision_config {
            vc.validate()?;
        }
        Ok(())
    }
}

impl ModelConfig for Mistral4Config {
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
        if self.uses_mla() {
            1
        } else {
            self.gqa_num_kv_heads()
        }
    }
    fn head_dim(&self) -> i32 {
        if self.uses_mla() {
            self.qk_rope_head_dim.unwrap_or(64)
        } else {
            self.gqa_head_dim()
        }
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

/// Compute optional Llama-4 / Mistral-4 log-position attention temperature scale
/// `[1, 1, seq_len, 1]`: `1.0 + beta * ln(1.0 + max(0, pos) / orig_max_pos)`.
fn llama4_temp_scale(
    beta: Option<f32>,
    orig_max_pos: i32,
    offset: i32,
    seq_len: i32,
) -> Option<Array> {
    let b = beta?;
    if b == 0.0 || orig_max_pos <= 0 {
        return None;
    }
    let denom = orig_max_pos as f32;
    let scales: Vec<f32> = (0..seq_len)
        .map(|i| {
            let pos = (offset + i).max(0) as f32;
            1.0 + b * (1.0 + pos / denom).ln()
        })
        .collect();
    Some(Array::from_f32_slice(&scales, &[1, 1, seq_len, 1]))
}

/// Per-layer attention variant: MLA (+ optional DSA + cross-layer KV sharing)
/// or GQA fallback when `kv_lora_rank` is absent.
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per layer; avoids heap indirection on every forward"
)]
pub enum Mistral4AttentionType {
    Mla(DeepSeekAttention),
    Gqa(GqaAttention),
}

impl VisitLinears for Mistral4AttentionType {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        match self {
            Self::Mla(m) => m.visit_linears_mut(prefix, f),
            Self::Gqa(g) => g.visit_linears_mut(prefix, f),
        }
    }
}

impl ModuleParameters for Mistral4AttentionType {
    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Mla(m) => m.parameters(),
            Self::Gqa(g) => g.parameters(),
        }
    }
    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Mla(m) => m.trainable_parameters(),
            Self::Gqa(g) => g.trainable_parameters(),
        }
    }
    fn num_parameters(&self) -> usize {
        match self {
            Self::Mla(m) => m.num_parameters(),
            Self::Gqa(g) => g.num_parameters(),
        }
    }
    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Mla(m) => m.parameters_mut(),
            Self::Gqa(g) => g.parameters_mut(),
        }
    }
    fn freeze_parameters(&mut self, recurse: bool) {
        match self {
            Self::Mla(m) => m.freeze_parameters(recurse),
            Self::Gqa(g) => g.freeze_parameters(recurse),
        }
    }
    fn unfreeze_parameters(&mut self, recurse: bool) {
        match self {
            Self::Mla(m) => m.unfreeze_parameters(recurse),
            Self::Gqa(g) => g.unfreeze_parameters(recurse),
        }
    }
    fn all_frozen(&self) -> Option<bool> {
        match self {
            Self::Mla(m) => m.all_frozen(),
            Self::Gqa(g) => g.all_frozen(),
        }
    }
    fn any_frozen(&self) -> Option<bool> {
        match self {
            Self::Mla(m) => m.any_frozen(),
            Self::Gqa(g) => g.any_frozen(),
        }
    }
}

/// Per-layer feed-forward variant (dense SwiGLU or SwitchMlp MoE).
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per layer; avoids heap indirection on every forward"
)]
pub enum Mistral4MlpType {
    Dense(DeepSeekMLP),
    MoE(DeepSeekMoE),
}

impl Mistral4MlpType {
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        match self {
            Self::Dense(m) => m.forward(x),
            Self::MoE(m) => m.forward(x),
        }
    }
}

impl VisitLinears for Mistral4MlpType {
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

impl ModuleParameters for Mistral4MlpType {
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
    fn num_parameters(&self) -> usize {
        match self {
            Self::Dense(m) => m.num_parameters(),
            Self::MoE(m) => m.num_parameters(),
        }
    }
    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Dense(m) => m.parameters_mut(),
            Self::MoE(m) => m.parameters_mut(),
        }
    }
    fn freeze_parameters(&mut self, recurse: bool) {
        match self {
            Self::Dense(m) => m.freeze_parameters(recurse),
            Self::MoE(m) => m.freeze_parameters(recurse),
        }
    }
    fn unfreeze_parameters(&mut self, recurse: bool) {
        match self {
            Self::Dense(m) => m.unfreeze_parameters(recurse),
            Self::MoE(m) => m.unfreeze_parameters(recurse),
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

/// Mistral 4 decoder layer.
#[derive(Debug, Clone)]
pub struct Mistral4DecoderLayer {
    pub layer_idx: usize,
    pub kv_source_layer: Option<usize>,
    pub llama_4_scaling_beta: Option<f32>,
    pub original_max_position_embeddings: i32,
    pub input_layernorm: nn::RmsNorm,
    pub self_attn: Mistral4AttentionType,
    pub post_attention_layernorm: nn::RmsNorm,
    pub mlp: Mistral4MlpType,
}
impl_module_params!(
    Mistral4DecoderLayer;
    input_layernorm,
    self_attn,
    post_attention_layernorm,
    mlp,
);

impl Mistral4DecoderLayer {
    pub fn new(config: &Mistral4Config, layer_idx: usize) -> Result<Self, Exception> {
        let norm = || {
            nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()
        };
        let ds_cfg = config.to_deepseek_config();
        let self_attn = if config.uses_mla() {
            Mistral4AttentionType::Mla(DeepSeekAttention::new(&ds_cfg, layer_idx)?)
        } else {
            let rotary = rotary_embedding(
                &config.model_type,
                config.gqa_head_dim(),
                RopeConfig {
                    rope_scaling: config.rope_scaling.as_ref(),
                    rope_theta: Some(config.rope_theta as f64),
                    max_position_embeddings: Some(config.max_position_embeddings as f64),
                    ..RopeConfig::default()
                },
                1.0,
                false,
            )?;
            let attn_cfg = GqaAttentionConfig::new(
                config.hidden_size,
                config.num_attention_heads,
                config.gqa_num_kv_heads(),
                config.gqa_head_dim(),
            )
            .with_qkv_bias(config.attention_bias)
            .with_o_bias(config.attention_bias);
            Mistral4AttentionType::Gqa(GqaAttention::new(attn_cfg, rotary)?)
        };
        let mlp = if config.is_moe_layer(layer_idx) {
            Mistral4MlpType::MoE(DeepSeekMoE::new(&ds_cfg)?)
        } else {
            Mistral4MlpType::Dense(DeepSeekMLP::new(
                config.hidden_size,
                config.intermediate_size,
            )?)
        };
        Ok(Self {
            layer_idx,
            kv_source_layer: config.kv_source_for_layer(layer_idx),
            llama_4_scaling_beta: config.llama_4_scaling_beta,
            original_max_position_embeddings: config
                .original_max_position_embeddings
                .unwrap_or(config.max_position_embeddings),
            input_layernorm: norm()?,
            self_attn,
            post_attention_layernorm: norm()?,
            mlp,
        })
    }

    pub(crate) fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
        shared_in: Option<&SharedMlaKv>,
    ) -> Result<(Array, Option<SharedMlaKv>), Exception> {
        let h = self.input_layernorm.forward(x);
        let offset = shared_in.map_or_else(
            || {
                cache
                    .as_ref()
                    .map_or(0, |(c, slot)| c.rope_offset_for(*slot))
            },
            |s| s.prev_offset,
        );
        let temp_scale = llama4_temp_scale(
            self.llama_4_scaling_beta,
            self.original_max_position_embeddings,
            offset,
            h.dim(1),
        );
        let (attn_out, produced_shared) = match &mut self.self_attn {
            Mistral4AttentionType::Mla(mla) => {
                let (out, shared) = mla.forward_mla_with_options(
                    &h,
                    mask,
                    cache,
                    positions,
                    temp_scale.as_ref(),
                    shared_in,
                )?;
                (out, Some(shared))
            }
            Mistral4AttentionType::Gqa(gqa) => {
                let out = gqa.forward_with_cache(&h, mask, cache, positions)?;
                (out, None)
            }
        };
        let r = x.add(&attn_out);
        let mlp_out = self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&r))?;
        Ok((r.add(&mlp_out), produced_shared))
    }
}

/// Mistral 4 transformer trunk.
#[derive(Debug, Clone)]
pub struct Mistral4Model {
    pub config: Mistral4Config,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<Mistral4DecoderLayer>,
    pub norm: nn::RmsNorm,
}
impl_module_params!(Mistral4Model; embed_tokens, layers, norm);

impl Mistral4Model {
    pub fn new(config: Mistral4Config) -> Result<Self, Exception> {
        config.validate()?;
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| Mistral4DecoderLayer::new(&config, i))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
        })
    }

    pub fn forward_embeddings_with_caches(
        &mut self,
        embeddings: &Array,
        mask: Option<&Array>,
        mut cache: Option<&mut KVCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let mut h = embeddings.clone();
        let mut shared_table: Vec<Option<SharedMlaKv>> = vec![None; self.layers.len()];
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let shared_in = layer
                .kv_source_layer
                .and_then(|src| shared_table.get(src).and_then(|s| s.as_ref()));
            let layer_cache = cache.as_mut().map(|c| (&mut **c, i));
            let (next_h, produced) = layer.forward(&h, mask, layer_cache, positions, shared_in)?;
            h = next_h;
            shared_table[i] = produced;
        }
        Ok(self.norm.forward(&h))
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let emb = self.embed_tokens.forward(input_ids);
        self.forward_embeddings_with_caches(&emb, mask, cache, positions)
    }
}

/// Full Mistral 4 causal language model with lazy Pixtral vision attachment.
#[derive(Debug, Clone)]
pub struct Mistral4ForCausalLM {
    pub model: Mistral4Model,
    pub lm_head: Option<nn::Linear>,
    pub vision_tower: Option<Box<PixtralVisionModel>>,
    pub multi_modal_projector: Option<Box<Mistral3MultiModalProjector>>,
}
impl_module_params!(Mistral4ForCausalLM; model, lm_head, vision_tower, multi_modal_projector);

/// Key sanitizer for Mistral 4 multimodal checkpoints (delegates to
/// [`sanitize_mistral3_key`]).
pub fn sanitize_mistral4_key(key: &str) -> Option<String> {
    sanitize_mistral3_key(key)
}

impl Mistral4ForCausalLM {
    pub fn new(config: Mistral4Config) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = Mistral4Model::new(config)?;
        Ok(Self {
            model,
            lm_head,
            vision_tower: None,
            multi_modal_projector: None,
        })
    }

    /// Construct a text-only shell for strict loading; attach Pixtral lazily
    /// afterward via [`Self::attach_vision`].
    pub fn new_for_loading(config: Mistral4Config) -> Result<Self, Exception> {
        Self::new(config)
    }

    pub fn has_vision(&self) -> bool {
        self.vision_tower.is_some() && self.multi_modal_projector.is_some()
    }

    pub fn attach_vision(&mut self, vision_config: PixtralVisionConfig) -> Result<(), Exception> {
        let merge = vision_config.spatial_merge_size;
        let v_hidden = vision_config.hidden_size;
        let tower = PixtralVisionModel::new(vision_config)?;
        let projector = Mistral3MultiModalProjector::new(
            v_hidden,
            self.model.config.hidden_size,
            merge,
            self.model.config.rms_norm_eps,
        )?;
        self.vision_tower = Some(Box::new(tower));
        self.multi_modal_projector = Some(Box::new(projector));
        Ok(())
    }

    pub fn load_vision_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let tower = self
            .vision_tower
            .as_mut()
            .ok_or_else(|| Exception::custom("Mistral4: no PixtralVisionModel attached"))?;
        let projector = self.multi_modal_projector.as_mut().ok_or_else(|| {
            Exception::custom("Mistral4: no Mistral3MultiModalProjector attached")
        })?;
        let mut report = tower.load_weights(weights)?;
        report += projector.load_weights(weights)?;
        Ok(report)
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(input_ids, mask, None)
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_cache(input_ids, mask, cache, None)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_multimodal(
        &mut self,
        input_ids: &Array,
        images: &[Array],
        image_token_id: i32,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let tower = self
            .vision_tower
            .as_mut()
            .ok_or_else(|| Exception::custom("Mistral4: no PixtralVisionModel attached"))?;
        let projector = self.multi_modal_projector.as_mut().ok_or_else(|| {
            Exception::custom("Mistral4: no Mistral3MultiModalProjector attached")
        })?;
        let (feats, grids) = tower.forward_images(images)?;
        let projected = projector.forward_images(&feats, &grids)?;
        let text_embeds = self.model.embed_tokens.forward(input_ids);
        let merged = super::llama4_vision::merge_image_features(
            &text_embeds,
            input_ids,
            &projected,
            image_token_id,
        )?;
        let hidden = self
            .model
            .forward_embeddings_with_caches(&merged, mask, cache, None)?;
        self.lm_head_forward(&hidden)
    }

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        let cfg = &self.model.config;
        let n = cfg.num_hidden_layers as usize;
        if cfg.uses_mla() {
            let rope_dim = cfg.qk_rope_head_dim.unwrap_or(64) as usize;
            let lora_rank = cfg.kv_lora_rank.unwrap_or(512) as usize;
            let cache_cfg = if cfg.index_topk.is_some() {
                let idx_dim = cfg.index_head_dim.unwrap_or(128).max(2) as usize;
                KVCacheConfig::new(2 * n, max_seq_len, 1, rope_dim)
                    .with_value_head_dim(lora_rank)
                    .with_layer_shapes(move |slot| {
                        if slot < n {
                            (1, rope_dim, lora_rank)
                        } else {
                            (1, idx_dim, 1)
                        }
                    })
            } else {
                KVCacheConfig::new(n, max_seq_len, 1, rope_dim).with_value_head_dim(lora_rank)
            };
            KVCache::new(cache_cfg)
        } else {
            KVCache::new(KVCacheConfig::new(
                n,
                max_seq_len,
                cfg.gqa_num_kv_heads() as usize,
                cfg.gqa_head_dim() as usize,
            ))
        }
    }

    pub fn config(&self) -> &Mistral4Config {
        &self.model.config
    }

    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let Mistral4MlpType::MoE(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.switch_mlp.top_k);
            }
        }
    }
}

crate::impl_moe_offloadable!(
    Mistral4ForCausalLM,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, Mistral4MlpType::MoE(b) if b.switch_mlp.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.mlp {
        Mistral4MlpType::MoE(b) => b.switch_mlp.offloaded_experts(),
        Mistral4MlpType::Dense(_) => None,
    }),
    attach: |this, experts_dir, options| {
        let expected = this.model.config.n_routed_experts.unwrap_or(0) as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            this.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    Mistral4MlpType::MoE(b) => Some((i, &mut b.switch_mlp)),
                    Mistral4MlpType::Dense(_) => None,
                }),
        )
    },
);

impl_causal_lm_model!(Mistral4ForCausalLM, Mistral4Config);

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::{Dtype, ops, random};
    use serial_test::serial;

    fn tiny_mistral4_mla_config() -> Mistral4Config {
        Mistral4Config {
            model_type: "mistral4".to_string(),
            vocab_size: 256,
            hidden_size: 32,
            intermediate_size: 64,
            moe_intermediate_size: 24,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: Some(4),
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            kv_lora_rank: Some(8),
            q_lora_rank: Some(16),
            qk_nope_head_dim: Some(8),
            qk_rope_head_dim: Some(8),
            v_head_dim: Some(8),
            index_topk: Some(3),
            index_n_heads: Some(2),
            index_head_dim: Some(8),
            llama_4_scaling_beta: Some(0.1),
            original_max_position_embeddings: Some(4),
            n_routed_experts: Some(4),
            n_shared_experts: Some(1),
            num_experts_per_tok: 2,
            first_k_dense_replace: 1,
            ..Mistral4Config::default()
        }
    }

    fn max_diff(a: &Array, b: &Array) -> f32 {
        let d = a.subtract(b).abs().max(None);
        d.eval();
        d.item::<f32>()
    }

    #[test]
    #[serial]
    fn test_mistral4_small_mla_dsa_moe_and_kv_decode_parity() {
        let cfg = tiny_mistral4_mla_config();
        let mut model = Mistral4ForCausalLM::new(cfg).unwrap();

        let ids = Array::from_slice(&[1i32, 2, 3, 4, 5, 6], &[1, 6]);
        let full = model.forward(&ids, None).unwrap();
        full.eval();
        assert_eq!(full.shape(), &[1, 6, 256]);
        assert!(full.as_slice::<f32>().iter().all(|v| v.is_finite()));

        let mut cache = model.create_cache(16);
        let pre = model
            .forward_with_cache(
                &Array::from_slice(&[1i32, 2, 3, 4, 5], &[1, 5]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        let dec = model
            .forward_with_cache(&Array::from_slice(&[6i32], &[1, 1]), None, Some(&mut cache))
            .unwrap();
        let combined = ops::concatenate_axis(&[&pre, &dec], 1);
        assert!(
            max_diff(&full, &combined) < 1e-4,
            "Mistral-Small-4 MLA+DSA+MoE incremental KV decode drifted"
        );
    }

    #[test]
    #[serial]
    fn test_mistral4_large_cross_layer_sharing_and_pixtral_vision() {
        let mut cfg = tiny_mistral4_mla_config();
        // Layers 2 and 3 share KV + sparse indexer selection from layer 1.
        cfg.num_kv_shared_layers = Some(2);
        assert_eq!(cfg.kv_source_for_layer(0), None);
        assert_eq!(cfg.kv_source_for_layer(1), None);
        assert_eq!(cfg.kv_source_for_layer(2), Some(1));
        assert_eq!(cfg.kv_source_for_layer(3), Some(1));

        let mut model = Mistral4ForCausalLM::new_for_loading(cfg).unwrap();
        assert!(!model.has_vision());

        let vcfg = PixtralVisionConfig {
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_channels: 3,
            image_size: 16,
            patch_size: 4,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            spatial_merge_size: 2,
        };
        model.attach_vision(vcfg).unwrap();
        assert!(model.has_vision());

        // 8x8 image -> 2x2 patches -> spatial_merge_size=2 -> 1 visual token.
        let image = random::normal(&[1, 3, 8, 8], Dtype::Float32);
        let img_tok = 55i32;
        let full_ids = Array::from_slice(&[1i32, img_tok, 2, 3, 4, 5], &[1, 6]);
        let pre_ids = Array::from_slice(&[1i32, img_tok, 2, 3, 4], &[1, 5]);
        let dec_ids = Array::from_slice(&[5i32], &[1, 1]);

        let full = model
            .forward_multimodal(&full_ids, std::slice::from_ref(&image), img_tok, None, None)
            .unwrap();
        let mut cache = model.create_cache(16);
        let pre = model
            .forward_multimodal(&pre_ids, &[image], img_tok, None, Some(&mut cache))
            .unwrap();
        let dec = model
            .forward_with_cache(&dec_ids, None, Some(&mut cache))
            .unwrap();
        let combined = ops::concatenate_axis(&[&pre, &dec], 1);
        assert!(
            max_diff(&full, &combined) < 1e-4,
            "Mistral-Large-4 cross-layer sharing + Pixtral multimodal decode drifted"
        );
    }

    #[test]
    #[serial]
    fn test_mistral4_gqa_fallback_and_config_unwrap() {
        let json = r#"{
            "model_type": "mistral4",
            "spatial_merge_size": 2,
            "image_token_index": 10,
            "projector_hidden_act": "gelu",
            "text_config": {
                "vocab_size": 256,
                "hidden_size": 32,
                "intermediate_size": 64,
                "moe_intermediate_size": 24,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "n_routed_experts": 4,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2
            },
            "vision_config": {
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "patch_size": 4
            }
        }"#;
        let cfg = Mistral4Config::from_config_json(json).unwrap();
        assert!(!cfg.uses_mla());
        assert_eq!(cfg.image_token_index, Some(10));
        assert_eq!(cfg.projector_hidden_act, "gelu");
        assert_eq!(cfg.vision_config.as_ref().unwrap().spatial_merge_size, 2);

        let mut model = Mistral4ForCausalLM::new(cfg).unwrap();
        let full_ids = Array::from_slice(&[1i32, 2, 3, 4], &[1, 4]);
        let full = model.forward(&full_ids, None).unwrap();

        let mut cache = model.create_cache(16);
        let pre = model
            .forward_with_cache(
                &Array::from_slice(&[1i32, 2, 3], &[1, 3]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        let dec = model
            .forward_with_cache(&Array::from_slice(&[4i32], &[1, 1]), None, Some(&mut cache))
            .unwrap();
        let combined = ops::concatenate_axis(&[&pre, &dec], 1);
        assert!(
            max_diff(&full, &combined) < 1e-4,
            "Mistral4 GQA fallback incremental KV decode drifted"
        );
    }
}
