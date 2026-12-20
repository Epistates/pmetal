use pmetal_cache::kv_cache::{KVCache, MambaCacheEntry};
use pmetal_runtime::compat::{
    Array, Dtype, Exception, Module, ModuleParamMut, ModuleParamRef, ModuleParameters, Param,
    VisitLinears, nn, ops,
};
use pmetal_runtime::impl_module_params;

use crate::common::switch_mlp::SwitchMlp;
use crate::common::{GqaAttention, GqaAttentionConfig, SwiGluMlp, build_rms_norm};
use crate::moe_routing::{MoeRoutingOverride, topk_normalize_residency};

use super::config::Lfm2MoeConfig;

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
