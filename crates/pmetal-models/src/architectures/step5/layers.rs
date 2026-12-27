use pmetal_runtime::compat::{
    Array, Dtype, Exception, ModuleParamMut, ModuleParamRef, ModuleParameters, VisitLinears, nn,
};
use pmetal_runtime::impl_module_params;

use crate::common::switch_mlp::SwitchMlp;
use crate::common::{GqaAttention, GqaAttentionConfig, PreNormDecoderLayer, SwiGluMlp};
use crate::decoder_layer::MlpModule;
use crate::moe_routing::MoeRoutingOverride;

use super::config::Step5Config;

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

pub(super) fn build_step5_layer(
    config: &Step5Config,
    layer_idx: usize,
) -> Result<Step5DecoderLayer, Exception> {
    let attn = build_step5_attention(config, layer_idx)?;
    let mlp = if config.try_use_moe_at(layer_idx)? {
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
