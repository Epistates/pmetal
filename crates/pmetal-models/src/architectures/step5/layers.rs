use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, Exception, Module, nn};
use pmetal_native_models::gpt_oss_native::glu;
use pmetal_runtime::impl_module_params;

use crate::architectures::moe_common::{
    MoeRouterHelper, UnifiedMoeBlock, impl_dense_or_moe_params,
};
use crate::common::{GqaAttention, GqaAttentionConfig, PreNormDecoderLayer, SwiGluMlp};
use crate::decoder_layer::{AttentionModule, MlpModule};
use crate::moe_routing::MoeRoutingOverride;

use super::config::Step5Config;

/// Step-5 GQA attention layer with per-layer RoPE, optional sliding window,
/// QK-norm, and optional head-wise sigmoid output gating (`gate_proj`).
#[derive(Debug, Clone)]
pub struct Step5Attention {
    pub inner: GqaAttention,
    pub gate_proj: Option<nn::Linear>,
    pub n_heads: i32,
    pub head_dim: i32,
}
impl_module_params!(Step5Attention; inner, gate_proj);

impl Step5Attention {
    pub fn new(config: &Step5Config, layer_idx: usize) -> Result<Self, Exception> {
        let window = config.sliding_window_for(layer_idx);
        let inner = GqaAttentionConfig::new(
            config.hidden_size,
            config.num_attention_heads,
            config.num_kv_heads(),
            config.head_dim(),
        )
        .with_qkv_bias(config.attention_bias)
        .with_qk_norm(config.use_qk_norm, config.rms_norm_eps)
        .with_sliding_window(window, window.is_some())
        .build(config.rotary_for(layer_idx)?)?;
        let gate_proj = if config.use_head_wise_attn_gate {
            Some(
                nn::LinearBuilder::new(config.hidden_size, config.num_attention_heads)
                    .bias(false)
                    .build()?,
            )
        } else {
            None
        };
        Ok(Self {
            inner,
            gate_proj,
            n_heads: config.num_attention_heads,
            head_dim: config.head_dim(),
        })
    }

    pub fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        if let Some(ref mut gate_proj) = self.gate_proj {
            let (batch, seq_len) = (x.dim(0), x.dim(1));
            let n_heads = self.n_heads;
            let head_dim = self.head_dim;
            let inner = &mut self.inner;
            let q_norm = inner.q_norm.as_ref();
            let k_norm = inner.k_norm.as_ref();
            let gate =
                nn::sigmoid(&Module::forward(gate_proj, x)?).reshape(&[batch, seq_len, n_heads, 1]);
            let o_proj = &mut inner.o_proj;
            return crate::common::attention::gqa_sdpa_with_output(
                x,
                &mut inner.q_proj,
                &mut inner.k_proj,
                &mut inner.v_proj,
                crate::common::attention::GqaAttnParams {
                    n_heads: inner.n_heads,
                    n_kv_heads: inner.n_kv_heads,
                    head_dim: inner.head_dim,
                    scale: inner.scale,
                    rope: crate::common::attention::RopeMode::Embedding(&inner.rotary),
                    sliding_window: inner.sliding_window,
                    logit_softcap: None,
                    allow_compressed: inner.allow_compressed,
                    skip_compressed_in_training: inner.skip_compressed_in_training,
                    apply_windowed_mask: inner.apply_windowed_mask,
                },
                mask,
                cache,
                positions,
                |q, k| {
                    let q = match q_norm {
                        Some(n) => n.forward(&q),
                        None => q,
                    };
                    let k = match k_norm {
                        Some(n) => n.forward(&k),
                        None => k,
                    };
                    Ok((q, k))
                },
                |attn_raw| {
                    let attn_4d = attn_raw.reshape(&[batch, seq_len, n_heads, head_dim]);
                    let g = gate.as_dtype(attn_4d.dtype_raw());
                    let gated = attn_4d
                        .multiply(&g)
                        .reshape(&[batch, seq_len, n_heads * head_dim]);
                    Module::forward(o_proj, &gated)
                },
            );
        }
        self.inner.forward_with_cache(x, mask, cache, positions)
    }
}

impl AttentionModule for Step5Attention {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        Step5Attention::forward_with_cache(self, x, mask, cache, positions)
    }
}

/// Step-5 sparse MoE router (`mlp.gate.weight` + optional `e_score_correction_bias`).
/// Always routes in `Float32` via [`MoeRouterHelper`].
pub type Step5Router = MoeRouterHelper;

/// Step-5 sparse MoE block (`mlp.gate`, `mlp.switch_mlp`, optional `mlp.shared_experts`).
#[derive(Debug, Clone)]
pub struct Step5MoeBlock {
    pub inner: UnifiedMoeBlock,
    activation: Option<(f32, f32)>,
}
impl std::ops::Deref for Step5MoeBlock {
    type Target = UnifiedMoeBlock;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}
impl std::ops::DerefMut for Step5MoeBlock {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}
impl pmetal_runtime::compat::VisitLinears for Step5MoeBlock {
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
impl pmetal_runtime::compat::ModuleParameters for Step5MoeBlock {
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

impl Step5MoeBlock {
    pub fn new(config: &Step5Config) -> Result<Self, Exception> {
        let num_experts = config.num_experts;
        let shared_experts = match config.get_shared_expert_intermediate_size() {
            Some(inter) => Some(SwiGluMlp::new_dims(config.hidden_size, inter, false)?),
            None => None,
        };
        let use_sigmoid = config.router_activation == "sigmoid" || config.use_expert_bias;
        let gate = MoeRouterHelper::new(
            config.hidden_size,
            num_experts,
            use_sigmoid,
            config.use_expert_bias,
        );
        let inner = UnifiedMoeBlock::new(
            "step5",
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
            activation: config.clipped_swiglu(),
        })
    }

    pub fn set_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        self.inner.set_routing_override("step5", override_cfg)
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        if let Some((alpha, limit)) = self.activation {
            self.inner
                .forward_with_activation("step5", x, |g, u| glu(g, u, alpha, limit))
        } else {
            self.inner.forward("step5", x)
        }
    }
}

/// Dense Step-5 SwiGLU MLP with optional clipped QuickGLU support.
#[derive(Debug, Clone)]
pub struct Step5DenseMlp {
    pub inner: SwiGluMlp,
    activation: Option<(f32, f32)>,
}
impl_module_params!(Step5DenseMlp; inner);

impl Step5DenseMlp {
    pub fn new(config: &Step5Config) -> Result<Self, Exception> {
        Ok(Self {
            inner: SwiGluMlp::new_dims(config.hidden_size, config.intermediate_size, false)?,
            activation: config.clipped_swiglu(),
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        if let Some((alpha, limit)) = self.activation {
            let g = Module::forward(&mut self.inner.gate_proj, x)?;
            let u = Module::forward(&mut self.inner.up_proj, x)?;
            Module::forward(&mut self.inner.down_proj, &glu(&g, &u, alpha, limit))
        } else {
            self.inner.forward(x)
        }
    }
}

/// Per-layer Step-5 feed-forward block.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Step5FeedForward {
    Dense(Step5DenseMlp),
    MoE(Step5MoeBlock),
}
impl_dense_or_moe_params!(Step5FeedForward; Dense, MoE);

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

pub(super) fn build_step5_layer(
    config: &Step5Config,
    layer_idx: usize,
) -> Result<Step5DecoderLayer, Exception> {
    let attn = Step5Attention::new(config, layer_idx)?;
    let mlp = if config.try_use_moe_at(layer_idx)? {
        Step5FeedForward::MoE(Step5MoeBlock::new(config)?)
    } else {
        Step5FeedForward::Dense(Step5DenseMlp::new(config)?)
    };
    PreNormDecoderLayer::new_rms_norm(attn, mlp, config.hidden_size, config.rms_norm_eps)
}
