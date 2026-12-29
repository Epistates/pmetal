use pmetal_cache::kv_cache::{KVCache, MambaCacheEntry};
use pmetal_runtime::compat::{Array, Exception, Module, nn};
use pmetal_runtime::impl_module_params;

use crate::architectures::moe_common::{
    MoeRouterHelper, UnifiedMoeBlock, impl_dense_or_moe_params,
};
use crate::common::{GqaAttentionConfig, SwiGluMlp, build_rms_norm_pair};
use crate::moe_routing::MoeRoutingOverride;

use super::attention::{MiniMaxM3Attention, MiniMaxM3LightningAttention};
use super::config::MiniMaxM3Config;
use super::sparse::{BlockIndexer, centered, init_centered};
use pmetal_native_models::gpt_oss_native::glu;

fn dense(m: &mut SwiGluMlp, x: &Array, act: Option<(f32, f32)>) -> Result<Array, Exception> {
    let Some((alpha, limit)) = act else {
        return m.forward(x);
    };
    let gate = Module::forward(&mut m.gate_proj, x)?;
    let up = Module::forward(&mut m.up_proj, x)?;
    Module::forward(&mut m.down_proj, &glu(&gate, &up, alpha, limit))
}

/// MiniMax-M3 sparse MoE router (`mlp.gate.weight` + optional `e_score_correction_bias`).
pub type MiniMaxM3Router = MoeRouterHelper;

/// MiniMax-M3 sparse MoE block (`mlp.gate`, `mlp.switch_mlp`, optional `mlp.shared_experts`).
#[derive(Debug, Clone)]
pub struct MiniMaxM3MoeBlock {
    pub inner: UnifiedMoeBlock,
    activation: Option<(f32, f32)>,
}
impl std::ops::Deref for MiniMaxM3MoeBlock {
    type Target = UnifiedMoeBlock;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}
impl std::ops::DerefMut for MiniMaxM3MoeBlock {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}
impl pmetal_runtime::compat::VisitLinears for MiniMaxM3MoeBlock {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        self.inner.visit_linears_mut(prefix, f);
    }

    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut pmetal_runtime::nn::moe::Linear),
    ) {
        self.inner.visit_experts_mut(prefix, top_k, f);
    }
}
impl pmetal_runtime::compat::ModuleParameters for MiniMaxM3MoeBlock {
    fn num_parameters(&self) -> usize {
        self.inner.num_parameters()
    }
    fn parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
        self.inner.parameters()
    }
    fn trainable_parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
        self.inner.trainable_parameters()
    }
    fn parameters_mut(&mut self) -> pmetal_runtime::compat::ModuleParamMut<'_> {
        self.inner.parameters_mut()
    }
    fn freeze_parameters(&mut self, recursive: bool) {
        self.inner.freeze_parameters(recursive);
    }
    fn unfreeze_parameters(&mut self, recursive: bool) {
        self.inner.unfreeze_parameters(recursive);
    }
    fn all_frozen(&self) -> Option<bool> {
        self.inner.all_frozen()
    }
    fn any_frozen(&self) -> Option<bool> {
        self.inner.any_frozen()
    }
}

impl MiniMaxM3MoeBlock {
    pub fn new(config: &MiniMaxM3Config) -> Result<Self, Exception> {
        let num_experts = config.num_local_experts;
        let shared_experts = if config.n_shared_experts > 0 {
            Some(SwiGluMlp::new_dims(
                config.hidden_size,
                config
                    .shared_intermediate_size
                    .unwrap_or(config.get_moe_intermediate_size() * config.n_shared_experts),
                false,
            )?)
        } else {
            None
        };
        let gate = MoeRouterHelper::new(
            config.hidden_size,
            num_experts,
            config.router_activation == "sigmoid",
            config.use_expert_bias,
        )
        .with_input_precision(config.sparse_attention_config.is_some());
        let inner = UnifiedMoeBlock::new(
            "minimax_m3",
            config.hidden_size,
            config.get_moe_intermediate_size(),
            num_experts,
            config.num_experts_per_tok,
            config.norm_topk_prob,
            config.routed_scaling_factor,
            gate,
            shared_experts,
        )?;
        Ok(Self {
            inner,
            activation: config
                .sparse_attention_config
                .as_ref()
                .and(config.swiglu_alpha.zip(config.swiglu_limit)),
        })
    }

    pub fn set_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        self.inner.set_routing_override("minimax_m3", override_cfg)
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        if let Some((alpha, limit)) = self.activation {
            self.inner
                .forward_with_activation("minimax_m3", x, |g, u| glu(g, u, alpha, limit))
        } else {
            self.inner.forward("minimax_m3", x)
        }
    }
}

/// Per-layer MiniMax-M3 feed-forward block.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum MiniMaxM3FeedForward {
    Dense(SwiGluMlp),
    MoE(MiniMaxM3MoeBlock),
}
impl_dense_or_moe_params!(MiniMaxM3FeedForward; Dense, MoE);

impl MiniMaxM3FeedForward {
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

/// MiniMax-M3 hybrid decoder layer.
#[derive(Debug, Clone)]
pub struct MiniMaxM3DecoderLayer {
    pub self_attn: MiniMaxM3Attention,
    pub indexer: Option<BlockIndexer>,
    activation: Option<(f32, f32)>,
    pub mlp: MiniMaxM3FeedForward,
    pub input_layernorm: nn::RmsNorm,
    pub post_attention_layernorm: nn::RmsNorm,
}
impl_module_params!(
    MiniMaxM3DecoderLayer;
    self_attn,
    indexer,
    mlp,
    input_layernorm,
    post_attention_layernorm
);

impl MiniMaxM3DecoderLayer {
    pub fn new(
        config: &MiniMaxM3Config,
        layer_idx: usize,
        layer_type: &str,
    ) -> Result<Self, Exception> {
        let mut self_attn = match layer_type {
            "lightning_attention" => {
                MiniMaxM3Attention::Lightning(MiniMaxM3LightningAttention::new(config, layer_idx)?)
            }
            "full_attention" => MiniMaxM3Attention::Full(
                GqaAttentionConfig::new(
                    config.hidden_size,
                    config.num_attention_heads,
                    config.num_kv_heads(),
                    config.get_head_dim(),
                )
                .with_qkv_bias(config.attention_bias)
                .with_o_bias(config.attention_bias)
                .with_qk_norm(config.use_qk_norm, config.rms_norm_eps)
                .build(config.rotary()?)?,
            ),
            other => {
                return Err(Exception::custom(format!(
                    "minimax_m3: unknown layer_type {other:?}"
                )));
            }
        };
        let mlp = if config.use_moe_at(layer_idx) {
            MiniMaxM3FeedForward::MoE(MiniMaxM3MoeBlock::new(config)?)
        } else {
            MiniMaxM3FeedForward::Dense(SwiGluMlp::new_dims(
                config.hidden_size,
                config
                    .dense_intermediate_size
                    .unwrap_or(config.intermediate_size),
                false,
            )?)
        };
        let (mut input_layernorm, mut post_attention_layernorm) =
            build_rms_norm_pair(config.hidden_size, config.rms_norm_eps)?;
        if config.use_gemma_norm
            && let MiniMaxM3Attention::Full(a) = &mut self_attn
        {
            init_centered(&mut input_layernorm);
            init_centered(&mut post_attention_layernorm);
            for norm in [&mut a.q_norm, &mut a.k_norm].into_iter().flatten() {
                init_centered(norm);
            }
        }
        Ok(Self {
            self_attn,
            indexer: BlockIndexer::new(config, layer_idx)?,
            activation: config
                .sparse_attention_config
                .as_ref()
                .and(config.swiglu_alpha.zip(config.swiglu_limit)),
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    pub fn forward_with_caches(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        kv_cache: Option<(&mut KVCache, usize)>,
        ssm_entry: Option<&mut MambaCacheEntry>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        if let Some(indexer) = &mut self.indexer {
            let MiniMaxM3Attention::Full(attn) = &mut self.self_attn else {
                return Err(Exception::custom("MiniMax indexer requires GQA"));
            };
            let normed = centered(&self.input_layernorm, x);
            let h = x.add(&indexer.forward(attn, &normed, mask, kv_cache, positions)?);
            let post = centered(&self.post_attention_layernorm, &h);
            let y = match &mut self.mlp {
                MiniMaxM3FeedForward::Dense(m) => dense(m, &post, self.activation)?,
                MiniMaxM3FeedForward::MoE(m) => m.forward(&post)?,
            };
            return Ok(h.add(&y));
        }
        let normed = self.input_layernorm.forward(x);
        let attn_out = match &mut self.self_attn {
            MiniMaxM3Attention::Lightning(attn) => attn.forward(&normed, ssm_entry)?,
            MiniMaxM3Attention::Full(attn) => {
                attn.forward_with_cache(&normed, mask, kv_cache, positions)?
            }
        };
        let h = x.add(&attn_out);
        let post = self.post_attention_layernorm.forward(&h);
        let mlp_out = self.mlp.forward(&post)?;
        Ok(h.add(&mlp_out))
    }
}
