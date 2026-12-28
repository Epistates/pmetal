use pmetal_runtime::compat::{Array, Exception};

use crate::architectures::moe_common::{
    MoeRouterHelper, UnifiedMoeBlock, impl_dense_or_moe_params,
};
use crate::common::{GqaAttention, GqaAttentionConfig, PreNormDecoderLayer, SwiGluMlp};
use crate::decoder_layer::MlpModule;
use crate::moe_routing::MoeRoutingOverride;

use super::config::FlintConfig;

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

/// Flint sparse MoE router (`mlp.gate.weight` + optional `e_score_correction_bias`).
pub type FlintRouter = MoeRouterHelper;

/// Flint sparse MoE block (`mlp.gate`, `mlp.switch_mlp`, optional `mlp.shared_experts`).
#[derive(Debug, Clone)]
pub struct FlintMoeBlock {
    pub inner: UnifiedMoeBlock,
}
crate::architectures::moe_common::impl_unified_moe_wrapper!(FlintMoeBlock);

impl FlintMoeBlock {
    pub fn new(config: &FlintConfig) -> Result<Self, Exception> {
        let num_experts = config.num_experts;
        let shared_experts = match config.get_shared_expert_intermediate_size() {
            Some(inter) => Some(SwiGluMlp::new_dims(config.hidden_size, inter, false)?),
            None => None,
        };
        let gate = MoeRouterHelper::new(
            config.hidden_size,
            num_experts,
            config.router_activation == "sigmoid",
            config.use_expert_bias,
        );
        Ok(Self {
            inner: UnifiedMoeBlock::new(
                "flint",
                config.hidden_size,
                config.get_moe_intermediate_size(),
                num_experts,
                config.num_experts_per_tok,
                config.norm_topk_prob,
                config.routed_scaling_factor,
                gate,
                shared_experts,
            )?,
        })
    }

    pub fn set_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        self.inner.set_routing_override("flint", override_cfg)
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        self.inner.forward("flint", x)
    }
}

/// Flint feed-forward block: dense SwiGLU or sparse MoE.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FlintFeedForward {
    Dense(SwiGluMlp),
    MoE(FlintMoeBlock),
}
impl_dense_or_moe_params!(FlintFeedForward; Dense, MoE);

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

pub(super) fn build_flint_layer(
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
