//! GLM-4.5 / GLM-4.6 / GLM-4.7 Mixture-of-Experts architecture.
//!
//! Implements `glm4_moe` and `glm4_moe_lite` (`Glm4MoeForCausalLM` /
//! `Glm4MoeLiteForCausalLM`) with:
//! - Dense SwiGLU prefix layers (`layer_idx < first_k_dense_replace` or `mlp_only_layers`)
//! - Optional partial RoPE (`partial_rotary_factor`) and Q/K RMSNorm (`use_qk_norm`)
//! - Attention QKV bias support (`attention_bias`)
//! - Routed `SwitchMlp` experts + optional `shared_experts` dense MLP
//! - SSD/NVMe `OffloadedExperts` and `MoeRoutingOverride` (`residency_bias`) support

use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{
    Array, Exception, ModuleParamMut, ModuleParamRef, ModuleParameters, VisitLinears, nn,
};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{
    AttentionMaskType, FusedAttentionConfig, fused_sdpa,
    rope::{RopePositions, rope_embedding},
};
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::checkpointing::checkpointed_layer;
use crate::common::switch_mlp::SwitchMlp;
use crate::decoder_layer::{AttentionModule, DecoderLayer, MlpModule, std_pre_norm_forward};

/// GLM-4.5 MoE model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Glm4MoeConfig {
    /// Model type identifier (`"glm4_moe"` or `"glm4_moe_lite"`).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Hidden size.
    pub hidden_size: i32,
    /// Dense MLP intermediate size.
    pub intermediate_size: i32,
    /// Routed expert intermediate size (defaults to `intermediate_size`).
    #[serde(default)]
    pub moe_intermediate_size: Option<i32>,
    /// Number of decoder layers.
    pub num_hidden_layers: i32,
    /// Number of query attention heads.
    pub num_attention_heads: i32,
    /// Number of key-value heads.
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    /// Head dimension (defaults to `hidden_size / num_attention_heads`).
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Maximum sequence length.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE theta.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Fraction of `head_dim` rotated by RoPE (`0.5` for GLM-4.5 MoE).
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    /// Enable bias on Q/K/V projections.
    #[serde(default)]
    pub attention_bias: bool,
    /// Apply RMSNorm to Q and K heads prior to RoPE.
    #[serde(default)]
    pub use_qk_norm: bool,
    /// Routed expert count (`n_routed_experts` or `num_experts`).
    #[serde(default, alias = "num_experts")]
    pub n_routed_experts: Option<i32>,
    /// Active routed experts per token.
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    /// Number of always-active shared experts (`0` or `None` disables shared experts).
    #[serde(default)]
    pub n_shared_experts: Option<i32>,
    /// Number of initial layers that use a dense MLP instead of MoE.
    #[serde(default = "default_first_k_dense_replace")]
    pub first_k_dense_replace: i32,
    /// Explicit dense-only layer indices.
    #[serde(default)]
    pub mlp_only_layers: Vec<i32>,
    /// Normalize top-k router weights.
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    /// Scaling factor applied to routed expert output.
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    /// Tie output head to embeddings.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// RoPE scaling metadata.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Transformers v5 RoPE parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
}

fn default_model_type() -> String {
    "glm4_moe".to_string()
}
fn default_vocab_size() -> i32 {
    151552
}
fn default_max_position_embeddings() -> i32 {
    131072
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_partial_rotary_factor() -> f32 {
    0.5
}
fn default_num_experts_per_tok() -> i32 {
    8
}
fn default_first_k_dense_replace() -> i32 {
    1
}
fn default_norm_topk_prob() -> bool {
    true
}
fn default_routed_scaling_factor() -> f32 {
    1.0
}

impl Default for Glm4MoeConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: 4096,
            intermediate_size: 10944,
            moe_intermediate_size: Some(1408),
            num_hidden_layers: 46,
            num_attention_heads: 96,
            num_key_value_heads: Some(8),
            head_dim: Some(128),
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary_factor(),
            attention_bias: true,
            use_qk_norm: true,
            n_routed_experts: Some(128),
            num_experts_per_tok: default_num_experts_per_tok(),
            n_shared_experts: Some(1),
            first_k_dense_replace: default_first_k_dense_replace(),
            mlp_only_layers: Vec::new(),
            norm_topk_prob: default_norm_topk_prob(),
            routed_scaling_factor: default_routed_scaling_factor(),
            tie_word_embeddings: false,
            rope_scaling: None,
            rope_parameters: None,
        }
    }
}

impl Glm4MoeConfig {
    pub fn head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn num_experts(&self) -> i32 {
        self.n_routed_experts.unwrap_or(0)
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
        let dim = ((self.head_dim() as f32) * factor).round() as i32;
        (dim & !1).max(2)
    }

    pub fn use_moe_at(&self, layer_idx: usize) -> bool {
        let idx = layer_idx as i32;
        self.num_experts() > 0
            && idx >= self.first_k_dense_replace
            && !self.mlp_only_layers.contains(&idx)
    }

    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        crate::common::rotary_embedding(
            &self.model_type,
            self.rotary_dim(),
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

/// GLM-4.5 MoE attention layer.
#[derive(Debug, Clone)]
pub struct Glm4MoeAttention {
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    pub rotary: RotaryEmbedding,
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub o_proj: nn::Linear,
    pub q_norm: Option<nn::RmsNorm>,
    pub k_norm: Option<nn::RmsNorm>,
}
impl_module_params!(Glm4MoeAttention; q_proj, k_proj, v_proj, o_proj, q_norm, k_norm);

impl Glm4MoeAttention {
    pub fn new(config: &Glm4MoeConfig) -> Result<Self, Exception> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.head_dim();
        let hidden_size = config.hidden_size;
        let scale = (head_dim as f32).powf(-0.5);
        let rotary = config.rotary()?;

        let q_proj = nn::LinearBuilder::new(hidden_size, n_heads * head_dim)
            .bias(config.attention_bias)
            .build()?;
        let k_proj = nn::LinearBuilder::new(hidden_size, n_kv_heads * head_dim)
            .bias(config.attention_bias)
            .build()?;
        let v_proj = nn::LinearBuilder::new(hidden_size, n_kv_heads * head_dim)
            .bias(config.attention_bias)
            .build()?;
        let o_proj = nn::LinearBuilder::new(n_heads * head_dim, hidden_size)
            .bias(false)
            .build()?;
        let (q_norm, k_norm) = if config.use_qk_norm {
            (
                Some(
                    nn::RmsNormBuilder::new(head_dim)
                        .eps(config.rms_norm_eps)
                        .build()?,
                ),
                Some(
                    nn::RmsNormBuilder::new(head_dim)
                        .eps(config.rms_norm_eps)
                        .build()?,
                ),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            rotary,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let shape = x.shape();
        let batch = shape[0];
        let seq_len = shape[1];

        let mut q = self
            .q_proj
            .forward(x)
            .reshape(&[batch, seq_len, self.n_heads, self.head_dim]);
        let mut k =
            self.k_proj
                .forward(x)
                .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim]);
        let v = self
            .v_proj
            .forward(x)
            .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        if let Some(ref mut qn) = self.q_norm {
            q = qn.forward(&q);
        }
        if let Some(ref mut kn) = self.k_norm {
            k = kn.forward(&k);
        }
        let q = q.transpose_axes(&[0, 2, 1, 3]);
        let k = k.transpose_axes(&[0, 2, 1, 3]);

        let rope_positions = RopePositions::resolve(
            positions,
            cache
                .as_ref()
                .map_or(0, |(c, layer)| c.rope_offset_for(*layer)),
        );
        let q = rope_embedding(&q, rope_positions, &self.rotary);
        let k = rope_embedding(&k, rope_positions, &self.rotary);

        let (k, v) = if let Some((cache, layer_idx)) = cache {
            cache.update_and_fetch(layer_idx, &k, &v)?
        } else {
            (k, v)
        };

        let attn_config = FusedAttentionConfig::new(self.n_heads, self.n_kv_heads, self.head_dim)
            .with_scale(self.scale)
            .with_mask_type(if mask.is_some() {
                AttentionMaskType::None
            } else {
                AttentionMaskType::Causal
            });
        let out = fused_sdpa(&q, &k, &v, &attn_config, mask)?;
        let out = out.transpose_axes(&[0, 2, 1, 3]).reshape(&[
            batch,
            seq_len,
            self.n_heads * self.head_dim,
        ]);
        Ok(self.o_proj.forward(&out))
    }
}

impl AttentionModule for Glm4MoeAttention {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        Glm4MoeAttention::forward(self, x, mask, cache, positions)
    }
}

/// Dense SwiGLU MLP used for prefix dense layers and always-active shared experts.
#[derive(Debug, Clone)]
pub struct Glm4MoeDenseMlp {
    pub gate_proj: nn::Linear,
    pub up_proj: nn::Linear,
    pub down_proj: nn::Linear,
}
impl_module_params!(Glm4MoeDenseMlp; gate_proj, up_proj, down_proj);

impl Glm4MoeDenseMlp {
    pub fn new(hidden_size: i32, intermediate_size: i32) -> Result<Self, Exception> {
        Ok(Self {
            gate_proj: nn::LinearBuilder::new(hidden_size, intermediate_size)
                .bias(false)
                .build()?,
            up_proj: nn::LinearBuilder::new(hidden_size, intermediate_size)
                .bias(false)
                .build()?,
            down_proj: nn::LinearBuilder::new(intermediate_size, hidden_size)
                .bias(false)
                .build()?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let gate = nn::silu(&self.gate_proj.forward(x));
        let up = self.up_proj.forward(x);
        Ok(self.down_proj.forward(&gate.multiply(&up)))
    }
}

/// GLM-4.5 MoE router projection (`mlp.gate.weight`).
#[derive(Debug, Clone)]
pub struct Glm4MoeRouter {
    pub weight: Array,
}
impl_module_params!(Glm4MoeRouter; weight);

impl Glm4MoeRouter {
    fn new(hidden_size: i32, num_experts: i32) -> Self {
        let bound = (hidden_size as f32).sqrt().recip();
        Self {
            weight: pmetal_runtime::compat::random::uniform_range(
                -bound,
                bound,
                &[num_experts, hidden_size],
                pmetal_runtime::compat::Dtype::Float32,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn route(
        &self,
        x: &Array,
        resident_mask: Option<&Array>,
        top_k: i32,
        train_top_k: i32,
        norm_topk_prob: bool,
        norm_rescale: bool,
        residency_bias: f32,
    ) -> (Array, Array) {
        let logits = x.matmul(&self.weight.as_dtype(x.dtype().as_i32()).t());
        pmetal_runtime::native_moe::route_top_k_residency(
            &logits,
            resident_mask,
            top_k,
            train_top_k,
            norm_topk_prob,
            norm_rescale,
            residency_bias,
            x.dtype().as_i32(),
        )
    }
}

/// GLM-4.5 MoE routed + shared experts block.
#[derive(Debug, Clone)]
pub struct Glm4MoeBlock {
    pub top_k: usize,
    pub train_top_k: usize,
    pub norm_topk_prob: bool,
    pub norm_rescale: bool,
    pub residency_bias: f32,
    pub routed_scaling_factor: f32,
    pub gate: Glm4MoeRouter,
    pub switch_mlp: SwitchMlp,
    pub shared_experts: Option<Glm4MoeDenseMlp>,
}
impl_module_params!(Glm4MoeBlock; gate, switch_mlp, shared_experts);

impl Glm4MoeBlock {
    pub fn new(config: &Glm4MoeConfig) -> Result<Self, Exception> {
        let num_experts = config.num_experts();
        if num_experts <= 0
            || config.num_experts_per_tok < 1
            || config.num_experts_per_tok > num_experts
        {
            return Err(Exception::custom(format!(
                "glm4_moe config: num_experts_per_tok {} is not within 1..={num_experts}",
                config.num_experts_per_tok
            )));
        }
        let shared_experts = match config.n_shared_experts {
            Some(n) if n > 0 => Some(Glm4MoeDenseMlp::new(
                config.hidden_size,
                config.get_moe_intermediate_size() * n,
            )?),
            _ => None,
        };
        Ok(Self {
            top_k: config.num_experts_per_tok as usize,
            train_top_k: config.num_experts_per_tok as usize,
            norm_topk_prob: config.norm_topk_prob,
            norm_rescale: false,
            residency_bias: 0.0,
            routed_scaling_factor: config.routed_scaling_factor,
            gate: Glm4MoeRouter::new(config.hidden_size, num_experts),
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
        override_cfg: crate::moe_routing::MoeRoutingOverride,
    ) -> Result<(), Exception> {
        if let Some(k) = override_cfg.top_k {
            let num_experts = self.gate.weight.dim(0);
            if k <= 0 || k > num_experts {
                return Err(Exception::custom(format!(
                    "moe_top_k {k} must be within 1..={num_experts}"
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
        let hidden = shape[shape.len() - 1];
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
            routed = routed.multiply(&Array::from_f32(self.routed_scaling_factor));
        }
        if let Some(ref mut shared) = self.shared_experts {
            let shared_out = shared.forward(x)?;
            routed = routed.add(&shared_out);
        }
        Ok(routed)
    }
}

/// GLM-4.5 MoE feed-forward block (dense prefix or MoE).
#[derive(Debug, Clone)]
#[expect(clippy::large_enum_variant, reason = "one per layer, never moved")]
pub enum Glm4MoeFeedForward {
    Dense(Glm4MoeDenseMlp),
    MoE(Glm4MoeBlock),
}

impl VisitLinears for Glm4MoeFeedForward {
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

impl ModuleParameters for Glm4MoeFeedForward {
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

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Dense(m) => m.parameters_mut(),
            Self::MoE(m) => m.parameters_mut(),
        }
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Dense(m) => m.trainable_parameters(),
            Self::MoE(m) => m.trainable_parameters(),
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

impl Glm4MoeFeedForward {
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        match self {
            Self::Dense(m) => m.forward(x),
            Self::MoE(m) => m.forward(x),
        }
    }
}

impl MlpModule for Glm4MoeFeedForward {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        Glm4MoeFeedForward::forward(self, x)
    }
}

/// GLM-4.5 MoE decoder layer.
#[derive(Debug, Clone)]
pub struct Glm4MoeDecoderLayer {
    pub config: Glm4MoeConfig,
    pub self_attn: Glm4MoeAttention,
    pub input_layernorm: nn::RmsNorm,
    pub post_attention_layernorm: nn::RmsNorm,
    pub mlp: Glm4MoeFeedForward,
}
impl_module_params!(
    Glm4MoeDecoderLayer;
    self_attn,
    input_layernorm,
    post_attention_layernorm,
    mlp
);

impl Glm4MoeDecoderLayer {
    pub fn new(config: Glm4MoeConfig, layer_idx: usize) -> Result<Self, Exception> {
        let self_attn = Glm4MoeAttention::new(&config)?;
        let input_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let post_attention_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let mlp = if config.use_moe_at(layer_idx) {
            Glm4MoeFeedForward::MoE(Glm4MoeBlock::new(&config)?)
        } else {
            Glm4MoeFeedForward::Dense(Glm4MoeDenseMlp::new(
                config.hidden_size,
                config.intermediate_size,
            )?)
        };
        Ok(Self {
            config,
            self_attn,
            input_layernorm,
            post_attention_layernorm,
            mlp,
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        std_pre_norm_forward(
            &mut self.input_layernorm,
            &mut self.self_attn,
            &mut self.post_attention_layernorm,
            &mut self.mlp,
            x,
            mask,
            cache,
            positions,
        )
    }
}

impl DecoderLayer for Glm4MoeDecoderLayer {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        Glm4MoeDecoderLayer::forward(self, x, mask, cache, positions)
    }
}

/// GLM-4.5 MoE base trunk (without LM head).
#[derive(Debug, Clone)]
pub struct Glm4MoeModel {
    pub config: Glm4MoeConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<Glm4MoeDecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(Glm4MoeModel; embed_tokens, layers, norm);

impl Glm4MoeModel {
    pub fn new(config: Glm4MoeConfig) -> Result<Self, Exception> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers as usize);
        for layer_idx in 0..config.num_hidden_layers as usize {
            layers.push(Glm4MoeDecoderLayer::new(config.clone(), layer_idx)?);
        }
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

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
        let mut h = self.embed_tokens.forward(input_ids);
        match cache {
            Some(cache) => {
                for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
                    h = layer.forward(&h, mask, Some((cache, layer_idx)), positions)?;
                    if let Some(buf) = capture.as_deref_mut()
                        && buf.wants_hidden_for(layer_idx)
                    {
                        buf.record_hidden(layer_idx, h.clone());
                    }
                }
            }
            None => {
                let grad_checkpoint = self.grad_checkpoint;
                for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
                    h = if grad_checkpoint {
                        checkpointed_layer(
                            layer,
                            &h,
                            mask,
                            positions,
                            |layer, h, mask, positions| layer.forward(h, mask, None, positions),
                        )?
                    } else {
                        layer.forward(&h, mask, None, positions)?
                    };
                    if let Some(buf) = capture.as_deref_mut()
                        && buf.wants_hidden_for(layer_idx)
                    {
                        buf.record_hidden(layer_idx, h.clone());
                    }
                }
            }
        }
        Ok(self.norm.forward(&h))
    }
}

/// Full GLM-4.5 / 4.6 / 4.7 MoE causal language model.
#[derive(Debug, Clone)]
pub struct Glm4MoeForCausalLM {
    pub config: Glm4MoeConfig,
    pub model: Glm4MoeModel,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(Glm4MoeForCausalLM; model, lm_head);

impl Glm4MoeForCausalLM {
    pub fn new(config: Glm4MoeConfig) -> Result<Self, Exception> {
        let model = Glm4MoeModel::new(config.clone())?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(
                nn::LinearBuilder::new(config.hidden_size, config.vocab_size)
                    .bias(false)
                    .build()?,
            )
        };
        Ok(Self {
            config,
            model,
            lm_head,
        })
    }

    pub fn config(&self) -> &Glm4MoeConfig {
        &self.config
    }

    pub fn has_scalar_rope(&self) -> bool {
        self.model
            .layers
            .first()
            .is_some_and(|layer| layer.self_attn.rotary.scalar().is_some())
    }

    pub fn supports_gradient_checkpointing(&self) -> bool {
        true
    }

    pub fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.grad_checkpoint = true;
    }

    pub fn disable_gradient_checkpointing(&mut self) {
        self.model.grad_checkpoint = false;
    }

    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let Glm4MoeFeedForward::MoE(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.top_k);
            }
        }
    }

    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: crate::moe_routing::MoeRoutingOverride,
    ) -> Result<(), Exception> {
        for layer in &mut self.model.layers {
            if let Glm4MoeFeedForward::MoE(block) = &mut layer.mlp {
                block.set_routing_override(override_cfg)?;
            }
        }
        Ok(())
    }

    pub fn requires_expert_offloading(&self) -> bool {
        self.model
            .layers
            .iter()
            .any(|l| matches!(&l.mlp, Glm4MoeFeedForward::MoE(b) if b.switch_mlp.is_placeholder()))
    }

    pub fn offloaded_experts(
        &self,
    ) -> Option<&std::sync::Arc<crate::expert_offload::OffloadedExperts>> {
        self.model.layers.iter().find_map(|l| match &l.mlp {
            Glm4MoeFeedForward::MoE(b) => b.switch_mlp.offloaded_experts(),
            Glm4MoeFeedForward::Dense(_) => None,
        })
    }

    pub fn enable_expert_offloading(
        &mut self,
        experts_dir: &std::path::Path,
    ) -> Result<(), Exception> {
        let expected = self.config.num_experts() as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload(
            experts_dir,
            None,
            expected,
            self.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    Glm4MoeFeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    Glm4MoeFeedForward::Dense(_) => None,
                }),
        )
    }

    pub fn enable_expert_offloading_with_slab_bytes(
        &mut self,
        experts_dir: &std::path::Path,
        slab_bytes: usize,
    ) -> Result<(), Exception> {
        let expected = self.config.num_experts() as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload(
            experts_dir,
            Some(slab_bytes),
            expected,
            self.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    Glm4MoeFeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    Glm4MoeFeedForward::Dense(_) => None,
                }),
        )
    }

    pub fn enable_expert_offloading_with_options(
        &mut self,
        experts_dir: &std::path::Path,
        options: crate::expert_offload::ExpertOffloadOptions,
    ) -> Result<(), Exception> {
        let expected = self.config.num_experts() as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            self.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    Glm4MoeFeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    Glm4MoeFeedForward::Dense(_) => None,
                }),
        )
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_capture(input_ids, mask, cache, None, None)?;
        self.project_logits(&hidden)
    }

    pub fn forward(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.forward_with_cache(input_ids, mask, cache)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_capture(input_ids, mask, None, positions, None)?;
        self.project_logits(&hidden)
    }

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        capture: &mut pmetal_cache::speculative::SpecCapture,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_capture(input_ids, mask, cache, None, Some(capture))?;
        self.project_logits(&hidden)
    }

    pub fn forward_hidden(&mut self, hidden_states: &Array) -> Array {
        self.project_logits(hidden_states)
            .expect("glm4_moe logits projection")
    }

    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        if let Some(ref mut head) = self.lm_head {
            Ok(head.forward(hidden_states))
        } else {
            let embed_weight = self.model.embed_tokens.weight.value.as_ref();
            Ok(hidden_states.matmul(&embed_weight.t()))
        }
    }

    pub fn forward_last_token(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_capture(input_ids, mask, cache, None, None)?;
        self.project_logits(&last_token_hidden(&hidden))
    }

    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.forward_last_token(input_ids, mask, cache)
    }

    pub fn eval(&self) -> Result<(), Exception> {
        pmetal_runtime::compat::ModuleParametersExt::eval(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    fn tiny_glm4_moe_config() -> Glm4MoeConfig {
        Glm4MoeConfig {
            model_type: "glm4_moe".to_string(),
            vocab_size: 128,
            hidden_size: 32,
            intermediate_size: 48,
            moe_intermediate_size: Some(24),
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            max_position_embeddings: 256,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            partial_rotary_factor: 0.5,
            attention_bias: true,
            use_qk_norm: true,
            n_routed_experts: Some(4),
            num_experts_per_tok: 2,
            n_shared_experts: Some(1),
            first_k_dense_replace: 1,
            mlp_only_layers: Vec::new(),
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            tie_word_embeddings: false,
            rope_scaling: None,
            rope_parameters: None,
        }
    }

    #[test]
    fn test_glm4_moe_dense_prefix_and_lite_parse() {
        let cfg: Glm4MoeConfig = json5::from_str(
            r#"{
                "model_type": "glm4_moe_lite",
                "hidden_size": 2048,
                "intermediate_size": 10240,
                "moe_intermediate_size": 1536,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "n_routed_experts": 64,
                "num_experts_per_tok": 4,
                "n_shared_experts": 1,
                "first_k_dense_replace": 1
            }"#,
        )
        .unwrap();
        assert!(!cfg.use_moe_at(0));
        assert!(cfg.use_moe_at(1));
        assert_eq!(cfg.num_experts(), 64);
        assert_eq!(cfg.rotary_dim(), 64);
    }

    #[test]
    #[serial]
    fn test_glm4_moe_forward_shape_and_routing_override() {
        let cfg = tiny_glm4_moe_config();
        let mut model = Glm4MoeForCausalLM::new(cfg.clone()).unwrap();
        assert!(matches!(
            model.model.layers[0].mlp,
            Glm4MoeFeedForward::Dense(_)
        ));
        assert!(matches!(
            model.model.layers[1].mlp,
            Glm4MoeFeedForward::MoE(_)
        ));

        model
            .set_moe_routing_override(crate::moe_routing::MoeRoutingOverride {
                top_k: Some(1),
                norm_rescale: false,
                residency_bias: 0.35,
            })
            .unwrap();
        if let Glm4MoeFeedForward::MoE(ref b) = model.model.layers[1].mlp {
            assert_eq!(b.top_k, 1);
            assert!((b.residency_bias - 0.35).abs() < 1e-6);
        } else {
            panic!("layer 1 should be MoE");
        }

        let input_ids = Array::from_slice(&[1i32, 3, 7, 11], &[1, 4]);
        let logits = model.forward(&input_ids, None, None).unwrap();
        logits.eval();
        assert_eq!(logits.shape(), &[1, 4, cfg.vocab_size]);
    }
}
