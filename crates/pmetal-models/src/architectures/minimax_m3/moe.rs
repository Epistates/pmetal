use pmetal_cache::kv_cache::{KVCache, MambaCacheEntry};
use pmetal_runtime::compat::{
    Array, Dtype, Exception, Module, ModuleParamMut, ModuleParamRef, ModuleParameters, Param,
    VisitLinears, nn,
};
use pmetal_runtime::impl_module_params;

use crate::common::switch_mlp::SwitchMlp;
use crate::common::{GqaAttentionConfig, SwiGluMlp, build_rms_norm_pair};
use crate::moe_routing::{MoeRoutingOverride, topk_normalize_residency};

use super::attention::{MiniMaxM3Attention, MiniMaxM3LightningAttention};
use super::config::MiniMaxM3Config;
use super::sparse::{BlockIndexer, centered, init_centered};
use pmetal_runtime::gpt_oss_native::glu;

fn dense(m: &mut SwiGluMlp, x: &Array, act: Option<(f32, f32)>) -> Result<Array, Exception> {
    let Some((alpha, limit)) = act else {
        return m.forward(x);
    };
    let gate = Module::forward(&mut m.gate_proj, x)?;
    let up = Module::forward(&mut m.up_proj, x)?;
    Module::forward(&mut m.down_proj, &glu(&gate, &up, alpha, limit))
}

/// MiniMax-M3 sparse MoE router (`mlp.gate.weight`).
#[derive(Debug, Clone)]
pub struct MiniMaxM3Router {
    pub weight: Array,
    pub e_score_correction_bias: Param<Option<Array>>,
    pub use_sigmoid: bool,
    input_precision: bool,
}
impl_module_params!(MiniMaxM3Router; weight, e_score_correction_bias);

impl MiniMaxM3Router {
    pub fn new(hidden_size: i32, num_experts: i32, use_sigmoid: bool, use_bias: bool) -> Self {
        let bound = (hidden_size as f32).sqrt().recip();
        let weight = pmetal_runtime::compat::random::uniform_range(
            -bound,
            bound,
            &[num_experts, hidden_size],
            Dtype::Float32,
        );
        let mut e_score_correction_bias =
            Param::new(use_bias.then(|| Array::zeros_f32(&[num_experts])));
        e_score_correction_bias.freeze();
        Self {
            weight,
            e_score_correction_bias,
            use_sigmoid,
            input_precision: false,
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
        let logits = if self.input_precision {
            x_flat.matmul(&self.weight.t()).as_dtype(f32_dtype)
        } else {
            x_flat
                .as_dtype(f32_dtype)
                .matmul(&self.weight.as_dtype(f32_dtype).t())
        };
        if self.use_sigmoid {
            let scores = nn::sigmoid(&logits);
            let selection = match &self.e_score_correction_bias.value {
                Some(b) => scores.add(&b.as_dtype(f32_dtype)),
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
            } else if self.input_precision && norm_topk_prob && !norm_rescale {
                // Match the sparse tower's tie breaking and its denominator
                // for very small sigmoid scores. Bias only affects selection.
                let inds = pmetal_runtime::compat::ops::negative(&selection)
                    .argpartition(top_k - 1, -1)
                    .slice(&[0, 0], &[scores.dim(0), top_k])
                    .stop_gradient()
                    .as_type::<i32>();
                let chosen = scores.take_along_axis(&inds, -1);
                let denom = chosen.sum_axis(-1, true).add_scalar(1e-20);
                (inds, chosen.divide(&denom))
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
            Ok((
                inds,
                if self.input_precision {
                    weights
                } else {
                    weights.as_dtype(out_dtype)
                },
            ))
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

/// MiniMax-M3 sparse MoE block (`mlp.gate`, `mlp.switch_mlp`, optional `mlp.shared_experts`).
#[derive(Debug, Clone)]
pub struct MiniMaxM3MoeBlock {
    pub top_k: usize,
    pub train_top_k: usize,
    pub norm_topk_prob: bool,
    pub norm_rescale: bool,
    pub residency_bias: f32,
    pub routed_scaling_factor: f32,
    pub gate: MiniMaxM3Router,
    pub switch_mlp: SwitchMlp,
    pub shared_experts: Option<SwiGluMlp>,
    activation: Option<(f32, f32)>,
}
impl_module_params!(MiniMaxM3MoeBlock; gate, switch_mlp, shared_experts);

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
        Ok(Self {
            top_k: config.num_experts_per_tok as usize,
            train_top_k: config.num_experts_per_tok as usize,
            norm_topk_prob: config.norm_topk_prob,
            norm_rescale: false,
            residency_bias: 0.0,
            routed_scaling_factor: config.routed_scaling_factor,
            activation: config
                .sparse_attention_config
                .as_ref()
                .and(config.swiglu_alpha.zip(config.swiglu_limit)),
            gate: {
                let mut gate = MiniMaxM3Router::new(
                    config.hidden_size,
                    num_experts,
                    config.router_activation == "sigmoid",
                    config.use_expert_bias,
                );
                gate.input_precision = config.sparse_attention_config.is_some();
                gate
            },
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
                    "minimax_m3: moe_top_k {k} must be within 1..={num_experts}"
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
            .ok_or_else(|| Exception::custom("minimax_m3: empty input shape"))?;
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
        let mut routed = if let Some((alpha, limit)) = self.activation {
            let weights = weights
                .multiply(&Array::from_f32(self.routed_scaling_factor))
                .as_dtype(flat.dtype_raw());
            self.switch_mlp
                .forward_with_activation(&flat, &indices, &weights, |g, u| {
                    glu(g, u, alpha, limit)
                })?
        } else {
            self.switch_mlp.forward(&flat, &indices, &weights)?
        }
        .reshape(&shape);
        if self.activation.is_none() && (self.routed_scaling_factor - 1.0).abs() > 1e-6 {
            let scale = Array::from_f32(self.routed_scaling_factor).as_dtype(routed.dtype_raw());
            routed = routed.multiply(&scale);
        }
        if let Some(ref mut shared) = self.shared_experts {
            routed = routed.add(&dense(shared, x, self.activation)?);
        }
        Ok(routed)
    }
}

/// Per-layer MiniMax-M3 feed-forward block.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum MiniMaxM3FeedForward {
    Dense(SwiGluMlp),
    MoE(MiniMaxM3MoeBlock),
}

impl VisitLinears for MiniMaxM3FeedForward {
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

impl ModuleParameters for MiniMaxM3FeedForward {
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
            let h = x.add(&indexer.forward(attn, &normed, kv_cache, positions)?);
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
