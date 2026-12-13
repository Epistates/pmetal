//! MiniCPM5 MoE model architecture (`minicpm5_moe`, `MiniCPM5MoEForCausalLM`).
//!
//! Implements OpenBMB MiniCPM5-15B-A2.5B (`openbmb/MiniCPM5-15B-A2.5B` and
//! `openbmb/MiniCPM5-15B-A2.5B-MLX`):
//! - GQA self-attention with fused `[query | gate]` projection (`2 * n_heads * head_dim`)
//!   applying `sigmoid(gate)` to the attention output before `o_proj`
//! - Dense SwiGLU layers for the first `first_k_dense_replace` layers (or `"dense"`
//!   entries in `mlp_layer_types`), and sparse MoE layers thereafter
//! - DeepSeek-V3-style FP32 sigmoid router (`gate.weight`, `gate.e_score_correction_bias`,
//!   `n_group`, `topk_group`, `norm_topk_prob`, `routed_scaling_factor`)
//! - Stacked `SwitchMlp` experts plus always-active SwiGLU `shared_experts`.

use std::collections::HashMap;
use std::path::Path;

use pmetal_cache::kv_cache::KVCache;
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{
    Array, Buffer, Dtype, Exception, Module, ModuleParamMut, ModuleParamRef, ModuleParameters,
    VisitLinears, nn, ops,
};
use pmetal_runtime::deepseek_native::{DeepseekRouting, ScoringFunc, TopkMethod};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{
    AttentionMaskType, FusedAttentionConfig, RopePositions, fused_sdpa, rope_embedding,
};
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::checkpointing::checkpointed_layer;
use crate::common::{
    SwiGluMlp, build_lm_head, create_kv_cache, project_lm_head, resolve_causal_mask,
    switch_mlp::SwitchMlp,
};
use crate::loader::experts::stack_experts;
use crate::loader::{LoadError, LoadPolicy};
use crate::{
    impl_causal_lm_forwards, impl_causal_lm_model, impl_model_config, impl_model_forwards,
};

/// MiniCPM5 MoE configuration (`model_type: "minicpm5_moe"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiniCpm5MoeConfig {
    /// Model type identifier.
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
    /// Per-expert MoE intermediate size.
    #[serde(default = "default_moe_intermediate_size")]
    pub moe_intermediate_size: i32,
    /// Number of transformer layers.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    /// Number of query attention heads.
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    /// Number of key/value attention heads.
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    /// Per-head dimension (defaults to `hidden_size / num_attention_heads`).
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Hidden activation function (must be `"silu"`).
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Maximum position embeddings.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Optional RoPE scaling configuration.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Optional transformers v5 `rope_parameters` configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
    /// Whether attention projections use bias.
    #[serde(default)]
    pub attention_bias: bool,
    /// Whether output LM head shares embedding weights.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Total number of routed experts.
    #[serde(alias = "num_local_experts", default = "default_n_routed_experts")]
    pub n_routed_experts: i32,
    /// Number of shared experts per sparse MoE layer.
    #[serde(default = "default_n_shared_experts")]
    pub n_shared_experts: i32,
    /// Active routed experts selected per token.
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    /// Number of leading dense layers before sparse MoE layers.
    #[serde(default = "default_first_k_dense_replace")]
    pub first_k_dense_replace: i32,
    /// Optional explicit per-layer FFN types (`"dense"` or `"sparse"`).
    #[serde(default)]
    pub mlp_layer_types: Option<Vec<String>>,
    /// Multiplier applied to top-k expert routing weights.
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    /// Number of expert groups for grouped top-k routing.
    #[serde(default = "default_one")]
    pub n_group: i32,
    /// Number of top groups retained during routing.
    #[serde(default = "default_one")]
    pub topk_group: i32,
    /// Whether selected top-k weights are normalized to sum to 1 before scaling.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// MiniCPM5-MoE requires gated attention (`true`).
    #[serde(default = "default_true")]
    pub use_gated_attention: bool,
}

fn default_model_type() -> String {
    "minicpm5_moe".to_string()
}
fn default_vocab_size() -> i32 {
    130_560
}
fn default_hidden_size() -> i32 {
    2048
}
fn default_intermediate_size() -> i32 {
    8192
}
fn default_moe_intermediate_size() -> i32 {
    512
}
fn default_num_hidden_layers() -> i32 {
    28
}
fn default_num_attention_heads() -> i32 {
    32
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_max_position_embeddings() -> i32 {
    524_288
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    5_000_000.0
}
fn default_n_routed_experts() -> i32 {
    160
}
fn default_n_shared_experts() -> i32 {
    1
}
fn default_num_experts_per_tok() -> i32 {
    16
}
fn default_first_k_dense_replace() -> i32 {
    1
}
fn default_routed_scaling_factor() -> f32 {
    3.66
}
fn default_one() -> i32 {
    1
}
fn default_true() -> bool {
    true
}

impl Default for MiniCpm5MoeConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            moe_intermediate_size: default_moe_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: Some(2),
            head_dim: Some(128),
            hidden_act: default_hidden_act(),
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            rope_scaling: None,
            rope_parameters: None,
            attention_bias: false,
            tie_word_embeddings: false,
            n_routed_experts: default_n_routed_experts(),
            n_shared_experts: default_n_shared_experts(),
            num_experts_per_tok: default_num_experts_per_tok(),
            first_k_dense_replace: default_first_k_dense_replace(),
            mlp_layer_types: None,
            routed_scaling_factor: default_routed_scaling_factor(),
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            use_gated_attention: true,
        }
    }
}

impl MiniCpm5MoeConfig {
    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        if let Some(ref types) = self.mlp_layer_types {
            types.get(layer_idx).is_some_and(|ty| ty == "sparse")
        } else {
            layer_idx >= self.first_k_dense_replace.max(0) as usize
        }
    }

    pub fn routing(&self) -> DeepseekRouting {
        DeepseekRouting {
            scoring: ScoringFunc::Sigmoid,
            method: TopkMethod::NoauxTc,
            n_group: self.n_group,
            topk_group: self.topk_group,
            top_k: self.num_experts_per_tok,
            routed_scaling_factor: self.routed_scaling_factor,
            norm_topk_prob: self.norm_topk_prob,
        }
    }

    pub fn validate(&self) -> Result<(), Exception> {
        if !self.use_gated_attention {
            return Err(Exception::custom(
                "MiniCPM5-MoE requires use_gated_attention = true",
            ));
        }
        if self.hidden_act != "silu" {
            return Err(Exception::custom(format!(
                "MiniCPM5-MoE: unsupported hidden_act {:?} (expected \"silu\")",
                self.hidden_act
            )));
        }
        if self.num_hidden_layers <= 0 {
            return Err(Exception::custom(format!(
                "MiniCPM5-MoE: num_hidden_layers must be > 0, got {}",
                self.num_hidden_layers
            )));
        }
        if let Some(ref types) = self.mlp_layer_types {
            if types.len() != self.num_hidden_layers as usize {
                return Err(Exception::custom(format!(
                    "MiniCPM5-MoE: mlp_layer_types length {} does not match num_hidden_layers {}",
                    types.len(),
                    self.num_hidden_layers
                )));
            }
            for ty in types {
                if !matches!(ty.as_str(), "dense" | "sparse") {
                    return Err(Exception::custom(format!(
                        "MiniCPM5-MoE: unsupported mlp_layer_types entry {ty:?}"
                    )));
                }
            }
        }
        let has_sparse = (0..self.num_hidden_layers as usize).any(|i| self.is_moe_layer(i));
        if has_sparse {
            self.routing()
                .validate(self.n_routed_experts)
                .map_err(|e| Exception::custom(format!("MiniCPM5-MoE routing config: {e}")))?;
        }
        Ok(())
    }

    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        crate::common::rotary_embedding(
            &self.model_type,
            self.get_head_dim(),
            RopeConfig {
                rope_scaling: self.rope_scaling.as_ref(),
                rope_parameters: self.rope_parameters.as_ref(),
                rope_theta: Some(self.rope_theta as f64),
                max_position_embeddings: Some(self.max_position_embeddings as f64),
                ..RopeConfig::default()
            },
            1.0,
            false,
        )
    }
}

impl_model_config!(MiniCpm5MoeConfig {
    num_kv_heads: |s| s.num_kv_heads(),
    head_dim: |s| s.get_head_dim(),
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});

// ============================================================================
// Attention
// ============================================================================

/// MiniCPM5-MoE gated attention (`q_proj` projects `[query | gate]` to `2 * n_heads * head_dim`).
#[derive(Debug, Clone)]
pub struct MiniCpm5MoeAttention {
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub o_proj: nn::Linear,
    pub rotary: RotaryEmbedding,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
}
impl_module_params!(MiniCpm5MoeAttention; q_proj, k_proj, v_proj, o_proj);

impl MiniCpm5MoeAttention {
    pub fn new(config: &MiniCpm5MoeConfig) -> Result<Self, Exception> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.get_head_dim();
        let hidden = config.hidden_size;

        let q_proj = nn::LinearBuilder::new(hidden, 2 * n_heads * head_dim)
            .bias(config.attention_bias)
            .build()?;
        let k_proj = nn::LinearBuilder::new(hidden, n_kv_heads * head_dim)
            .bias(config.attention_bias)
            .build()?;
        let v_proj = nn::LinearBuilder::new(hidden, n_kv_heads * head_dim)
            .bias(config.attention_bias)
            .build()?;
        let o_proj = nn::LinearBuilder::new(n_heads * head_dim, hidden)
            .bias(config.attention_bias)
            .build()?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            rotary: config.rotary()?,
            n_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    pub fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        mut cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let (batch, seq_len) = (x.dim(0), x.dim(1));
        let q_gate = Module::forward(&mut self.q_proj, x)?.reshape(&[
            batch,
            seq_len,
            self.n_heads,
            2 * self.head_dim,
        ]);
        let q = ops::slice_axis(&q_gate, -1, 0, self.head_dim).transpose_axes(&[0, 2, 1, 3]);
        let gate = ops::slice_axis(&q_gate, -1, self.head_dim, 2 * self.head_dim).reshape(&[
            batch,
            seq_len,
            self.n_heads * self.head_dim,
        ]);

        let k = Module::forward(&mut self.k_proj, x)?
            .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = Module::forward(&mut self.v_proj, x)?
            .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        let rope_positions = RopePositions::resolve(
            positions,
            cache
                .as_ref()
                .map_or(0, |(c, layer)| c.rope_offset_for(*layer)),
        );
        let q = rope_embedding(&q, rope_positions, &self.rotary);
        let k = rope_embedding(&k, rope_positions, &self.rotary);

        if mask.is_none()
            && let Some((c, layer_idx)) = cache.as_mut()
        {
            let two_seg_cfg =
                FusedAttentionConfig::new(self.n_heads, self.n_kv_heads, self.head_dim)
                    .with_scale(self.scale)
                    .with_mask_type(AttentionMaskType::Causal);
            if let Some(attn_out) = (*c).try_two_segment_attention(
                *layer_idx,
                &q,
                &k,
                &v,
                &two_seg_cfg,
                mask,
            )? {
                let attn_out = attn_out
                    .transpose_axes(&[0, 2, 1, 3])
                    .reshape(&[batch, seq_len, self.n_heads * self.head_dim]);
                let gate = nn::sigmoid(&gate).as_dtype(attn_out.dtype_raw());
                let gated = attn_out.multiply(&gate);
                return Module::forward(&mut self.o_proj, &gated);
            }
        }

        let (k, v) = if let Some((c, layer_idx)) = cache {
            c.update_and_fetch(layer_idx, &k, &v)?
        } else {
            (k, v)
        };

        let attn_config = FusedAttentionConfig::new(self.n_heads, self.n_kv_heads, self.head_dim)
            .with_scale(self.scale)
            .with_mask_type(if mask.is_some() || seq_len == 1 {
                AttentionMaskType::None
            } else {
                AttentionMaskType::Causal
            });
        let attn_out = fused_sdpa(&q, &k, &v, &attn_config, mask)?
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, self.n_heads * self.head_dim]);
        let gate = nn::sigmoid(&gate).as_dtype(attn_out.dtype_raw());
        let gated = attn_out.multiply(&gate);
        Module::forward(&mut self.o_proj, &gated)
    }
}

// ============================================================================
// MLP / MoE
// ============================================================================

/// MiniCPM5-MoE dense or shared SwiGLU MLP.
pub type MiniCpm5MoeMlp = SwiGluMlp;

/// MiniCPM5-MoE FP32 sigmoid router with bias correction (`gate.weight`, `gate.e_score_correction_bias`).
#[derive(Debug, Clone)]
pub struct MiniCpm5MoeRouter {
    /// `[n_routed_experts, hidden_size]`
    pub weight: Array,
    /// `[n_routed_experts]`
    pub e_score_correction_bias: Buffer,
    pub routing: DeepseekRouting,
}
impl_module_params!(MiniCpm5MoeRouter; weight, e_score_correction_bias);

impl MiniCpm5MoeRouter {
    pub fn new(
        hidden_size: i32,
        experts: i32,
        routing: DeepseekRouting,
    ) -> Result<Self, Exception> {
        let bound = (hidden_size as f32).sqrt().recip();
        Ok(Self {
            weight: pmetal_runtime::compat::random::uniform_range(
                -bound,
                bound,
                &[experts, hidden_size],
                Dtype::Float32,
            ),
            e_score_correction_bias: Buffer(Array::zeros_f32(&[experts])),
            routing,
        })
    }

    /// Route `[tokens, hidden]` to `(expert_indices, expert_weights)` in `Float32`.
    pub fn route(&self, x_flat: &Array) -> (Array, Array) {
        let f32_dtype = Dtype::Float32.as_i32();
        let logits = x_flat
            .as_dtype(f32_dtype)
            .matmul(&self.weight.as_dtype(f32_dtype).t());
        self.routing.route(
            &logits,
            Some(&self.e_score_correction_bias.as_dtype(f32_dtype)),
        )
    }
}

/// Sparse MoE block: router + stacked `SwitchMlp` experts + optional shared experts.
#[derive(Debug, Clone)]
pub struct MiniCpm5MoeSparseBlock {
    pub gate: MiniCpm5MoeRouter,
    pub switch_mlp: SwitchMlp,
    pub shared_experts: Option<MiniCpm5MoeMlp>,
}
impl_module_params!(MiniCpm5MoeSparseBlock; gate, switch_mlp, shared_experts);

impl MiniCpm5MoeSparseBlock {
    pub fn new(config: &MiniCpm5MoeConfig) -> Result<Self, Exception> {
        let shared_experts = if config.n_shared_experts > 0 {
            Some(SwiGluMlp::new_dims(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
                false,
            )?)
        } else {
            None
        };
        Ok(Self {
            gate: MiniCpm5MoeRouter::new(
                config.hidden_size,
                config.n_routed_experts,
                config.routing(),
            )?,
            switch_mlp: SwitchMlp::new(
                config.n_routed_experts,
                config.hidden_size,
                config.moe_intermediate_size,
                config.num_experts_per_tok.max(1) as usize,
            ),
            shared_experts,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let shape = x.shape().to_vec();
        let hidden = *shape.last().expect("rank >= 1");
        let x_flat = x.reshape(&[-1, hidden]);
        let (indices, weights) = self.gate.route(&x_flat);
        let routed = self
            .switch_mlp
            .forward(&x_flat, &indices, &weights.as_dtype(x_flat.dtype_raw()))?
            .reshape(&shape);
        if let Some(ref mut shared) = self.shared_experts {
            Ok(routed.add(&shared.forward(x)?))
        } else {
            Ok(routed)
        }
    }
}

/// Per-layer feed-forward block: either dense SwiGLU (`first_k_dense_replace`) or sparse MoE.
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per layer; avoids pointer indirection on every layer forward"
)]
pub enum MiniCpm5MoeFfn {
    Dense(MiniCpm5MoeMlp),
    Sparse(MiniCpm5MoeSparseBlock),
}

impl VisitLinears for MiniCpm5MoeFfn {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        match self {
            Self::Dense(mlp) => mlp.visit_linears_mut(prefix, f),
            Self::Sparse(moe) => moe.visit_linears_mut(prefix, f),
        }
    }

    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut pmetal_runtime::nn::moe::Linear),
    ) {
        match self {
            Self::Dense(mlp) => mlp.visit_experts_mut(prefix, top_k, f),
            Self::Sparse(moe) => moe.visit_experts_mut(prefix, top_k, f),
        }
    }
}

impl ModuleParameters for MiniCpm5MoeFfn {
    fn num_parameters(&self) -> usize {
        match self {
            Self::Dense(m) => m.num_parameters(),
            Self::Sparse(m) => m.num_parameters(),
        }
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Dense(m) => m.parameters(),
            Self::Sparse(m) => m.parameters(),
        }
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Dense(m) => m.trainable_parameters(),
            Self::Sparse(m) => m.trainable_parameters(),
        }
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Dense(m) => m.parameters_mut(),
            Self::Sparse(m) => m.parameters_mut(),
        }
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Dense(m) => m.freeze_parameters(recursive),
            Self::Sparse(m) => m.freeze_parameters(recursive),
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Dense(m) => m.unfreeze_parameters(recursive),
            Self::Sparse(m) => m.unfreeze_parameters(recursive),
        }
    }

    fn all_frozen(&self) -> Option<bool> {
        match self {
            Self::Dense(m) => m.all_frozen(),
            Self::Sparse(m) => m.all_frozen(),
        }
    }

    fn any_frozen(&self) -> Option<bool> {
        match self {
            Self::Dense(m) => m.any_frozen(),
            Self::Sparse(m) => m.any_frozen(),
        }
    }
}

impl MiniCpm5MoeFfn {
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        match self {
            Self::Dense(m) => m.forward(x),
            Self::Sparse(m) => m.forward(x),
        }
    }
}

// ============================================================================
// Decoder & Causal LM
// ============================================================================

/// MiniCPM5-MoE pre-norm decoder layer.
#[derive(Debug, Clone)]
pub struct MiniCpm5MoeDecoderLayer {
    pub self_attn: MiniCpm5MoeAttention,
    pub mlp: MiniCpm5MoeFfn,
    pub input_layernorm: nn::RmsNorm,
    pub post_attention_layernorm: nn::RmsNorm,
}
impl_module_params!(
    MiniCpm5MoeDecoderLayer;
    self_attn,
    mlp,
    input_layernorm,
    post_attention_layernorm
);

impl MiniCpm5MoeDecoderLayer {
    pub fn new(config: &MiniCpm5MoeConfig, layer_idx: usize) -> Result<Self, Exception> {
        let mlp = if config.is_moe_layer(layer_idx) {
            MiniCpm5MoeFfn::Sparse(MiniCpm5MoeSparseBlock::new(config)?)
        } else {
            MiniCpm5MoeFfn::Dense(SwiGluMlp::new(config)?)
        };
        Ok(Self {
            self_attn: MiniCpm5MoeAttention::new(config)?,
            mlp,
            input_layernorm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
            post_attention_layernorm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
        })
    }

    pub fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let normed = self.input_layernorm.forward(x);
        let attn = self
            .self_attn
            .forward_with_cache(&normed, mask, cache, positions)?;
        let h = x.add(&attn);
        let post = self.post_attention_layernorm.forward(&h);
        let mlp_out = self.mlp.forward(&post)?;
        Ok(h.add(&mlp_out))
    }
}

impl crate::decoder_layer::DecoderLayer for MiniCpm5MoeDecoderLayer {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        Self::forward_with_cache(self, x, mask, cache, positions)
    }
}

/// Base MiniCPM5-MoE transformer model.
#[derive(Debug, Clone)]
pub struct MiniCpm5MoeModel {
    pub config: MiniCpm5MoeConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<MiniCpm5MoeDecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(MiniCpm5MoeModel; embed_tokens, layers, norm);

impl MiniCpm5MoeModel {
    pub fn new(config: MiniCpm5MoeConfig) -> Result<Self, Exception> {
        config.validate()?;
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| MiniCpm5MoeDecoderLayer::new(&config, i))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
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
        mut cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        let mut hidden = Module::forward(&mut self.embed_tokens, input_ids)?;
        let causal_mask =
            resolve_causal_mask(mask.is_some(), cache.is_some(), true, input_ids.dim(1))?;
        let effective_mask = causal_mask.as_ref().or(mask);
        let use_ckpt = self.grad_checkpoint && cache.is_none();

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let layer_cache = cache.as_deref_mut().map(|c| (c, layer_idx));
            hidden = if use_ckpt {
                checkpointed_layer(layer, &hidden, effective_mask, positions, |l, x, m, p| {
                    l.forward_with_cache(x, m, None, p)
                })?
            } else {
                layer.forward_with_cache(&hidden, effective_mask, layer_cache, positions)?
            };
            if let Some(buf) = capture.as_deref_mut()
                && buf.wants_hidden_for(layer_idx)
            {
                buf.record_hidden(layer_idx, hidden.clone());
            }
        }
        Module::forward(&mut self.norm, &hidden)
    }
}

/// MiniCPM5-MoE causal language model.
#[derive(Debug, Clone)]
pub struct MiniCpm5MoeForCausalLM {
    pub model: MiniCpm5MoeModel,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(MiniCpm5MoeForCausalLM; model, lm_head);

impl MiniCpm5MoeForCausalLM {
    pub fn new(config: MiniCpm5MoeConfig) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = MiniCpm5MoeModel::new(config)?;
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

    pub fn forward_hidden(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.model.forward_with_cache(input_ids, mask, cache)
    }

    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        self.lm_head_forward(hidden_states)
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        create_kv_cache(&self.model.config, max_seq_len)
    }

    pub fn config(&self) -> &MiniCpm5MoeConfig {
        &self.model.config
    }

    pub fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.grad_checkpoint = true;
    }

    pub fn disable_gradient_checkpointing(&mut self) {
        self.model.grad_checkpoint = false;
    }

    /// Replace routed expert stacks with `[1, 1, 1]` placeholders before
    /// loading a checkpoint with `prefer_expert_offload = true`.
    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let MiniCpm5MoeFfn::Sparse(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.switch_mlp.top_k);
            }
        }
    }

    /// Whether any MoE layer holds placeholder routed experts awaiting offload.
    pub fn requires_expert_offloading(&self) -> bool {
        self.model
            .layers
            .iter()
            .any(|l| matches!(&l.mlp, MiniCpm5MoeFfn::Sparse(b) if b.switch_mlp.is_placeholder()))
    }

    /// The shared SSD/NVMe expert reader, once [`Self::enable_expert_offloading`] has run.
    pub fn offloaded_experts(
        &self,
    ) -> Option<&std::sync::Arc<crate::expert_offload::OffloadedExperts>> {
        self.model.layers.iter().find_map(|l| match &l.mlp {
            MiniCpm5MoeFfn::Sparse(b) => b.switch_mlp.offloaded_experts(),
            MiniCpm5MoeFfn::Dense(_) => None,
        })
    }

    /// Serve routed experts from `experts_dir` on SSD/NVMe instead of RAM.
    pub fn enable_expert_offloading(&mut self, experts_dir: &Path) -> Result<(), Exception> {
        self.enable_expert_offloading_inner(experts_dir, None)
    }

    /// Serve routed experts from `experts_dir` with an explicit slab budget in bytes.
    pub fn enable_expert_offloading_with_slab_bytes(
        &mut self,
        experts_dir: &Path,
        slab_bytes: usize,
    ) -> Result<(), Exception> {
        self.enable_expert_offloading_inner(experts_dir, Some(slab_bytes))
    }

    /// Serve routed experts from `experts_dir` with explicit slab and LRU cache options.
    pub fn enable_expert_offloading_with_options(
        &mut self,
        experts_dir: &Path,
        options: crate::expert_offload::ExpertOffloadOptions,
    ) -> Result<(), Exception> {
        let expected = self.model.config.n_routed_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            self.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    MiniCpm5MoeFfn::Sparse(b) => Some((i, &mut b.switch_mlp)),
                    MiniCpm5MoeFfn::Dense(_) => None,
                }),
        )
    }

    fn enable_expert_offloading_inner(
        &mut self,
        experts_dir: &Path,
        slab_bytes: Option<usize>,
    ) -> Result<(), Exception> {
        let expected = self.model.config.n_routed_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload(
            experts_dir,
            slab_bytes,
            expected,
            self.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    MiniCpm5MoeFfn::Sparse(b) => Some((i, &mut b.switch_mlp)),
                    MiniCpm5MoeFfn::Dense(_) => None,
                }),
        )
    }
}

impl_causal_lm_model!(MiniCpm5MoeForCausalLM, MiniCpm5MoeConfig);

/// Load a MiniCPM5-MoE checkpoint across Hugging Face (`experts.{e}.*`, `q_proj`),
/// transformers v5 (`experts.{gate_up,down}_proj`, `q_gate_proj`), and MLX
/// quantized (`switch_mlp.*`, `q_proj`) layouts under `policy`.
pub fn load_minicpm5_moe_weights(
    model: &mut MiniCpm5MoeForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
) -> Result<(), LoadError> {
    load_minicpm5_moe_weights_with_options(model, model_dir, policy, false)
}

/// [`load_minicpm5_moe_weights`] with optional routed-expert skip for SSD offload.
pub fn load_minicpm5_moe_weights_with_options(
    model: &mut MiniCpm5MoeForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
    skip_routed_experts: bool,
) -> Result<(), LoadError> {
    let extra_q_gate_paths: Vec<String> = (0..model.model.layers.len())
        .map(|i| format!("model.layers.{i}.self_attn.q_gate_proj"))
        .collect();
    crate::loader::load_prepared_filtered(
        model,
        model_dir,
        policy,
        &extra_q_gate_paths,
        |key| {
            !(skip_routed_experts
                && (key.contains(".mlp.experts.") || key.contains(".mlp.switch_mlp.")))
        },
        |weights, packed| {
            let remap_q_gate = |name: &str| {
                if let Some((prefix, suffix)) = name.split_once(".self_attn.q_gate_proj") {
                    format!("{prefix}.self_attn.q_proj{suffix}")
                } else {
                    name.to_string()
                }
            };
            packed.rename(remap_q_gate);
            let remapped: HashMap<String, Array> = weights
                .into_iter()
                .map(|(k, v)| (remap_q_gate(&k), v))
                .collect();
            stack_experts("minicpm5_moe", remapped)
                .map_err(|e| LoadError::SafeTensors(e.to_string()))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::ModuleParametersExt;

    fn tiny_minicpm5_config() -> MiniCpm5MoeConfig {
        MiniCpm5MoeConfig {
            model_type: "minicpm5_moe".to_string(),
            vocab_size: 64,
            hidden_size: 128,
            intermediate_size: 256,
            moe_intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(32),
            hidden_act: "silu".to_string(),
            max_position_embeddings: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            rope_scaling: None,
            rope_parameters: None,
            attention_bias: false,
            tie_word_embeddings: false,
            n_routed_experts: 8,
            n_shared_experts: 1,
            num_experts_per_tok: 2,
            first_k_dense_replace: 1,
            mlp_layer_types: None,
            routed_scaling_factor: 3.66,
            n_group: 2,
            topk_group: 1,
            norm_topk_prob: true,
            use_gated_attention: true,
        }
    }

    #[test]
    fn parses_real_minicpm5_15b_hf_and_mlx_configs() {
        let hf_json = r#"{
          "architectures": ["MiniCPM5MoEForCausalLM"],
          "bos_token_id": 0,
          "eos_token_id": [1, 130073],
          "pad_token_id": 1,
          "hidden_act": "silu",
          "hidden_size": 2048,
          "intermediate_size": 8192,
          "max_position_embeddings": 524288,
          "model_type": "minicpm5_moe",
          "num_attention_heads": 32,
          "num_hidden_layers": 28,
          "num_key_value_heads": 2,
          "rms_norm_eps": 1e-06,
          "rope_scaling": null,
          "rope_theta": 5000000,
          "tie_word_embeddings": false,
          "vocab_size": 130560,
          "head_dim": 128,
          "moe_intermediate_size": 512,
          "n_routed_experts": 160,
          "n_shared_experts": 1,
          "num_experts_per_tok": 16,
          "first_k_dense_replace": 1,
          "routed_scaling_factor": 3.66,
          "use_gated_attention": true
        }"#;
        let cfg: MiniCpm5MoeConfig = json5::from_str(hf_json).unwrap();
        cfg.validate().unwrap();
        assert!(!cfg.is_moe_layer(0));
        assert!(cfg.is_moe_layer(1));
        assert_eq!(cfg.n_routed_experts, 160);
        assert_eq!(cfg.num_experts_per_tok, 16);
        assert_eq!(cfg.get_head_dim(), 128);
        assert_eq!(cfg.num_kv_heads(), 2);

        let mlx_json = hf_json.replace(
            r#""use_gated_attention": true"#,
            r#""use_gated_attention": true, "quantization": {"bits": 4, "group_size": 128, "mode": "affine"}"#,
        );
        let cfg_mlx: MiniCpm5MoeConfig = json5::from_str(&mlx_json).unwrap();
        cfg_mlx.validate().unwrap();
    }

    #[test]
    fn cached_moe_decode_matches_uncached_forward_with_bias_correction() {
        let cfg = tiny_minicpm5_config();
        let mut model = MiniCpm5MoeForCausalLM::new(cfg).unwrap();
        if let MiniCpm5MoeFfn::Sparse(ref mut sparse) = model.model.layers[1].mlp {
            sparse.gate.e_score_correction_bias = Buffer(Array::from_f32_slice(
                &[0.5, -0.3, 0.2, -0.1, 0.4, 0.0, -0.2, 0.1],
                &[8],
            ));
        }
        model.eval().unwrap();

        let ids = Array::from_i32_slice(&[3, 7, 11, 15, 19]).reshape(&[1, 5]);
        let full = model.forward(&ids, None).unwrap();
        full.eval();

        let mut cache = model.create_cache(16);
        let prefill = Array::from_i32_slice(&[3, 7, 11]).reshape(&[1, 3]);
        let _ = model
            .forward_with_cache(&prefill, None, Some(&mut cache))
            .unwrap();
        let step4 = model
            .forward_with_cache_last(
                &Array::from_i32_slice(&[15]).reshape(&[1, 1]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        let step5 = model
            .forward_with_cache_last(
                &Array::from_i32_slice(&[19]).reshape(&[1, 1]),
                None,
                Some(&mut cache),
            )
            .unwrap();
        step4.eval();
        step5.eval();

        assert_eq!(cache.seq_len(), 5);
        let vocab = 64usize;
        let last_uncached = &full.as_slice::<f32>()[4 * vocab..5 * vocab];
        let last_cached = step5.as_slice::<f32>();
        let max_diff = last_uncached
            .iter()
            .zip(last_cached.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "MiniCPM5-MoE cached vs uncached diff {max_diff}"
        );
    }

    fn base_test_weights(cfg: &MiniCpm5MoeConfig, q_name: &str) -> HashMap<String, Array> {
        let mut w = HashMap::new();
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;
        let inter = cfg.intermediate_size;
        let q_out = 2 * cfg.num_attention_heads * cfg.get_head_dim();
        let kv_out = cfg.num_kv_heads() * cfg.get_head_dim();
        let attn_out = cfg.num_attention_heads * cfg.get_head_dim();

        w.insert(
            "model.embed_tokens.weight".to_string(),
            Array::ones_f32(&[v, h]),
        );
        w.insert("lm_head.weight".to_string(), Array::ones_f32(&[v, h]));
        w.insert("model.norm.weight".to_string(), Array::ones_f32(&[h]));

        for i in 0..cfg.num_hidden_layers {
            w.insert(
                format!("model.layers.{i}.input_layernorm.weight"),
                Array::ones_f32(&[h]),
            );
            w.insert(
                format!("model.layers.{i}.post_attention_layernorm.weight"),
                Array::ones_f32(&[h]),
            );
            w.insert(
                format!("model.layers.{i}.self_attn.{q_name}.weight"),
                Array::ones_f32(&[q_out, h]),
            );
            w.insert(
                format!("model.layers.{i}.self_attn.k_proj.weight"),
                Array::ones_f32(&[kv_out, h]),
            );
            w.insert(
                format!("model.layers.{i}.self_attn.v_proj.weight"),
                Array::ones_f32(&[kv_out, h]),
            );
            w.insert(
                format!("model.layers.{i}.self_attn.o_proj.weight"),
                Array::ones_f32(&[h, attn_out]),
            );
        }
        w.insert(
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            Array::ones_f32(&[inter, h]),
        );
        w.insert(
            "model.layers.0.mlp.up_proj.weight".to_string(),
            Array::ones_f32(&[inter, h]),
        );
        w.insert(
            "model.layers.0.mlp.down_proj.weight".to_string(),
            Array::ones_f32(&[h, inter]),
        );
        w.insert(
            "model.layers.1.mlp.gate.weight".to_string(),
            Array::ones_f32(&[cfg.n_routed_experts, h]),
        );
        w.insert(
            "model.layers.1.mlp.gate.e_score_correction_bias".to_string(),
            Array::zeros_f32(&[cfg.n_routed_experts]),
        );
        let shared_inter = cfg.moe_intermediate_size * cfg.n_shared_experts;
        w.insert(
            "model.layers.1.mlp.shared_experts.gate_proj.weight".to_string(),
            Array::ones_f32(&[shared_inter, h]),
        );
        w.insert(
            "model.layers.1.mlp.shared_experts.up_proj.weight".to_string(),
            Array::ones_f32(&[shared_inter, h]),
        );
        w.insert(
            "model.layers.1.mlp.shared_experts.down_proj.weight".to_string(),
            Array::ones_f32(&[h, shared_inter]),
        );
        w
    }

    #[test]
    fn loads_hf_per_expert_transformers_fused_and_mlx_quantized_layouts() {
        let cfg = tiny_minicpm5_config();
        let h = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        let e = cfg.n_routed_experts;

        // 1) HF per-expert layout (`experts.{e}.*` + `q_proj`).
        {
            let dir = tempfile::tempdir().unwrap();
            let mut w = base_test_weights(&cfg, "q_proj");
            for idx in 0..e {
                w.insert(
                    format!("model.layers.1.mlp.experts.{idx}.gate_proj.weight"),
                    Array::ones_f32(&[mi, h]),
                );
                w.insert(
                    format!("model.layers.1.mlp.experts.{idx}.up_proj.weight"),
                    Array::ones_f32(&[mi, h]),
                );
                w.insert(
                    format!("model.layers.1.mlp.experts.{idx}.down_proj.weight"),
                    Array::ones_f32(&[h, mi]),
                );
            }
            let refs: Vec<(&str, &Array)> = w.iter().map(|(k, v)| (k.as_str(), v)).collect();
            Array::save_safetensors(
                dir.path()
                    .join("model.safetensors")
                    .to_string_lossy()
                    .as_ref(),
                &refs,
            )
            .unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::to_string(&cfg).unwrap(),
            )
            .unwrap();

            let mut model = MiniCpm5MoeForCausalLM::new(cfg.clone()).unwrap();
            load_minicpm5_moe_weights(&mut model, dir.path(), &LoadPolicy::strict())
                .expect("HF per-expert layout should load strictly");
        }

        // 2) Transformers v5 fused layout (`experts.{gate_up,down}_proj` + `q_gate_proj`).
        {
            let dir = tempfile::tempdir().unwrap();
            let mut w = base_test_weights(&cfg, "q_gate_proj");
            w.insert(
                "model.layers.1.mlp.experts.gate_up_proj".to_string(),
                Array::ones_f32(&[e, 2 * mi, h]),
            );
            w.insert(
                "model.layers.1.mlp.experts.down_proj".to_string(),
                Array::ones_f32(&[e, h, mi]),
            );
            let refs: Vec<(&str, &Array)> = w.iter().map(|(k, v)| (k.as_str(), v)).collect();
            Array::save_safetensors(
                dir.path()
                    .join("model.safetensors")
                    .to_string_lossy()
                    .as_ref(),
                &refs,
            )
            .unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::to_string(&cfg).unwrap(),
            )
            .unwrap();

            let mut model = MiniCpm5MoeForCausalLM::new(cfg.clone()).unwrap();
            load_minicpm5_moe_weights(&mut model, dir.path(), &LoadPolicy::strict())
                .expect("transformers v5 fused layout should load strictly");
        }

        // 3) MLX 4-bit quantized layout (`switch_mlp.*` + `q_proj` + keep_quantized).
        {
            let dir = tempfile::tempdir().unwrap();
            let base = base_test_weights(&cfg, "q_proj");
            let mut qw = HashMap::new();
            for (k, v) in base {
                let keep_dense = k == "model.embed_tokens.weight"
                    || k == "lm_head.weight"
                    || k.contains("layernorm")
                    || k == "model.norm.weight"
                    || k.contains(".mlp.gate.");
                if keep_dense {
                    qw.insert(k, v);
                } else {
                    let prefix = k.strip_suffix(".weight").unwrap();
                    let (packed, scales, biases) = v.quantize_weights(64, 4);
                    qw.insert(format!("{prefix}.weight"), packed);
                    qw.insert(format!("{prefix}.scales"), scales);
                    qw.insert(format!("{prefix}.biases"), biases);
                }
            }
            for (proj, shape) in [
                ("gate_proj", [e, mi, h]),
                ("up_proj", [e, mi, h]),
                ("down_proj", [e, h, mi]),
            ] {
                let dense = Array::ones_f32(&shape);
                let (packed, scales, biases) = dense.quantize_weights(64, 4);
                let prefix = format!("model.layers.1.mlp.switch_mlp.{proj}");
                qw.insert(format!("{prefix}.weight"), packed);
                qw.insert(format!("{prefix}.scales"), scales);
                qw.insert(format!("{prefix}.biases"), biases);
            }
            let refs: Vec<(&str, &Array)> = qw.iter().map(|(k, v)| (k.as_str(), v)).collect();
            Array::save_safetensors(
                dir.path()
                    .join("model.safetensors")
                    .to_string_lossy()
                    .as_ref(),
                &refs,
            )
            .unwrap();
            let mut cfg_val = serde_json::to_value(&cfg).unwrap();
            cfg_val["quantization"] =
                serde_json::json!({"bits": 4, "group_size": 64, "mode": "affine"});
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::to_string(&cfg_val).unwrap(),
            )
            .unwrap();

            let mut model = MiniCpm5MoeForCausalLM::new(cfg).unwrap();
            let policy = LoadPolicy::strict().keeping_quantized(true);
            load_minicpm5_moe_weights(&mut model, dir.path(), &policy)
                .expect("MLX 4-bit layout should load with keep_quantized");

            let MiniCpm5MoeFfn::Sparse(ref sparse) = model.model.layers[1].mlp else {
                panic!("layer 1 must be sparse");
            };
            assert!(sparse.switch_mlp.gate_proj.quant.is_some());
            assert!(model.model.layers[1].self_attn.q_proj.quant.is_some());

            let out = model
                .forward(&Array::from_i32_slice(&[1, 2, 3]).reshape(&[1, 3]), None)
                .unwrap();
            out.eval();
            assert_eq!(out.shape(), &[1, 3, 64]);
        }
    }
}
