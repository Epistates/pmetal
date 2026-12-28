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
use pmetal_runtime::compat::{Array, Exception, nn};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_native_models::deepseek_native::ScoringFunc;
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use super::moe_common::{
    MoeRouterHelper, impl_dense_or_moe_params, resident_expert_mask, scale_routed_output,
};
use crate::common::switch_mlp::SwitchMlp;
use crate::common::{
    GqaAttention, GqaAttentionConfig, build_gated_mlp_linears, build_lm_head, build_rms_norm,
    build_rms_norm_pair, gated_mlp_forward, project_lm_head, run_decoder_layers,
};
use crate::decoder_layer::{DecoderLayer, MlpModule, std_pre_norm_forward};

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
    /// Router scoring function (HF GLM-4.5/4.6/4.7 default: `sigmoid`).
    #[serde(default)]
    pub scoring_func: Option<ScoringFunc>,
    /// Number of expert groups for grouped top-k routing (`1` disables grouping).
    #[serde(default = "default_one")]
    pub n_group: i32,
    /// Number of top groups retained when `n_group > 1`.
    #[serde(default = "default_one")]
    pub topk_group: i32,
    /// Whether the router carries an `e_score_correction_bias` buffer (defaults to `true` for sigmoid).
    #[serde(default)]
    pub use_expert_bias: Option<bool>,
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
fn default_one() -> i32 {
    1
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
            scoring_func: None,
            n_group: default_one(),
            topk_group: default_one(),
            use_expert_bias: None,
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

    pub fn use_sigmoid_routing(&self) -> bool {
        !matches!(self.scoring_func, Some(ScoringFunc::Softmax))
    }

    pub fn uses_expert_bias(&self) -> bool {
        self.use_expert_bias
            .unwrap_or_else(|| self.use_sigmoid_routing())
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
pub type Glm4MoeAttention = GqaAttention;

fn build_glm4_moe_attention(config: &Glm4MoeConfig) -> Result<Glm4MoeAttention, Exception> {
    GqaAttentionConfig::new(
        config.hidden_size,
        config.num_attention_heads,
        config.num_kv_heads(),
        config.head_dim(),
    )
    .with_qkv_bias(config.attention_bias)
    .with_qk_norm(config.use_qk_norm, config.rms_norm_eps)
    .build(config.rotary()?)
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
        let (gate_proj, up_proj, down_proj) =
            build_gated_mlp_linears(hidden_size, intermediate_size, false)?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        gated_mlp_forward(
            &mut self.gate_proj,
            &mut self.up_proj,
            &mut self.down_proj,
            x,
            nn::silu,
        )
    }
}

/// GLM-4.5 / 4.6 / 4.7 MoE router (`mlp.gate.weight` + `mlp.gate.e_score_correction_bias`).
pub type Glm4MoeRouter = MoeRouterHelper;

/// GLM-4.5 / 4.6 / 4.7 MoE routed + shared experts block.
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
        let use_sigmoid = config.use_sigmoid_routing();
        let n_group = config.n_group.max(1);
        let topk_group = config.topk_group.max(1);
        if use_sigmoid && n_group > 1 {
            if num_experts % n_group != 0 {
                return Err(Exception::custom(format!(
                    "glm4_moe config: n_routed_experts {num_experts} does not divide into n_group {n_group}"
                )));
            }
            if topk_group > n_group
                || config.num_experts_per_tok > topk_group * (num_experts / n_group)
            {
                return Err(Exception::custom(format!(
                    "glm4_moe config: topk_group {topk_group} / n_group {n_group} cannot hold top_k {}",
                    config.num_experts_per_tok
                )));
            }
        }
        let shared_experts = match config.n_shared_experts {
            Some(n) if n > 0 => Some(Glm4MoeDenseMlp::new(
                config.hidden_size,
                config.get_moe_intermediate_size() * n,
            )?),
            _ => None,
        };
        let gate = MoeRouterHelper::new(
            config.hidden_size,
            num_experts,
            use_sigmoid,
            config.uses_expert_bias(),
        )
        .with_grouping(n_group, topk_group);
        Ok(Self {
            top_k: config.num_experts_per_tok as usize,
            train_top_k: config.num_experts_per_tok as usize,
            norm_topk_prob: config.norm_topk_prob,
            norm_rescale: false,
            residency_bias: 0.0,
            routed_scaling_factor: config.routed_scaling_factor,
            gate,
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
        super::moe_common::apply_routing_override(
            "glm4_moe",
            self.gate.weight.dim(0),
            &mut self.top_k,
            &mut self.norm_rescale,
            &mut self.residency_bias,
            &mut self.switch_mlp,
            override_cfg,
        )
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let shape = x.shape().to_vec();
        let hidden = *shape
            .last()
            .ok_or_else(|| Exception::custom("glm4_moe: empty input shape"))?;
        let flat = x.reshape(&[-1, hidden]);
        let resident_mask = resident_expert_mask(
            &self.switch_mlp,
            self.gate.weight.dim(0) as usize,
            self.residency_bias,
        );
        let (indices, weights) = self.gate.route(
            &flat,
            resident_mask.as_ref(),
            self.top_k as i32,
            self.train_top_k as i32,
            self.norm_topk_prob,
            self.norm_rescale,
            self.residency_bias,
        )?;
        let mut routed = scale_routed_output(
            self.switch_mlp
                .forward(&flat, &indices, &weights)?
                .reshape(&shape),
            self.routed_scaling_factor,
        );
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
impl_dense_or_moe_params!(Glm4MoeFeedForward; Dense, MoE);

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
        let self_attn = build_glm4_moe_attention(&config)?;
        let (input_layernorm, post_attention_layernorm) =
            build_rms_norm_pair(config.hidden_size, config.rms_norm_eps)?;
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
        let norm = build_rms_norm(config.hidden_size, config.rms_norm_eps)?;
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
        capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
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
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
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
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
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

crate::impl_moe_offloadable!(
    Glm4MoeForCausalLM,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, Glm4MoeFeedForward::MoE(b) if b.switch_mlp.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.mlp {
        Glm4MoeFeedForward::MoE(b) => b.switch_mlp.offloaded_experts(),
        Glm4MoeFeedForward::Dense(_) => None,
    }),
    attach: |this, experts_dir, options| {
        let expected = this.config.num_experts() as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            this.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    Glm4MoeFeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    Glm4MoeFeedForward::Dense(_) => None,
                }),
        )
    },
);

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
            scoring_func: None,
            n_group: 1,
            topk_group: 1,
            use_expert_bias: None,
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

    #[test]
    #[serial]
    fn test_glm4_moe_sigmoid_bias_and_grouped_topk_and_dtype_preservation() {
        let mut cfg = tiny_glm4_moe_config();
        cfg.n_routed_experts = Some(8);
        cfg.num_experts_per_tok = 2;
        cfg.n_group = 2;
        cfg.topk_group = 1;
        cfg.routed_scaling_factor = 2.5;
        cfg.scoring_func = Some(ScoringFunc::Sigmoid);
        let mut block = Glm4MoeBlock::new(&cfg).unwrap();
        assert!(block.gate.use_sigmoid);
        assert!(block.gate.e_score_correction_bias.value.is_some());
        // Verify huge bias steers expert selection into group 1 (experts 4..8)
        let bias = Array::from_f32_slice(&[0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 0.0, 0.0], &[8]);
        block.gate.e_score_correction_bias.value = Some(bias);
        let x = Array::zeros(
            &[2, cfg.hidden_size],
            pmetal_runtime::compat::Dtype::Bfloat16.as_i32(),
        );
        let (inds, weights) = block.gate.route(&x, None, 2, 2, true, false, 0.0).unwrap();
        inds.eval();
        weights.eval();
        assert_eq!(weights.dtype(), pmetal_runtime::compat::Dtype::Bfloat16);
        let chosen = inds.as_slice::<i32>();
        assert!(chosen.iter().all(|&e| e == 4 || e == 5), "got {chosen:?}");
        // Verify routed_scaling_factor preserves Bfloat16 residual dtype (no f32 promotion)
        let bf16 = pmetal_runtime::compat::Dtype::Bfloat16.as_i32();
        for (_, p) in pmetal_runtime::compat::ModuleParametersExt::flatten_params_mut(&mut block) {
            *p = p.as_dtype(bf16);
        }
        let out = block.forward(&x).unwrap();
        out.eval();
        assert_eq!(out.dtype(), pmetal_runtime::compat::Dtype::Bfloat16);
    }
}
