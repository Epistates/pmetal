//! Shared Mixture-of-Experts router, block, and parameter-delegation utilities.
//!
//! Unifies routing overrides (`top_k`, `norm_rescale`, `residency_bias`),
//! `e_score_correction_bias` support, sigmoid / grouped top-k (`n_group`,
//! `topk_group`) delegation to [`pmetal_native_models::deepseek_native::DeepseekRouting`],
//! dtype-safe `routed_scaling_factor`, and `Dense`/`MoE` enum parameter traits
//! across `step5`, `flint`, `minimax_m3`, `minicpm5_moe`, `glm4_moe`, and
//! `lfm2_moe`.

use pmetal_native_models::deepseek_native::{DeepseekRouting, ScoringFunc, TopkMethod};
use pmetal_runtime::compat::{Array, Dtype, Exception, Param, nn};
use pmetal_runtime::impl_module_params;

use crate::common::SwiGluMlp;
use crate::common::switch_mlp::SwitchMlp;
use crate::moe_routing::{MoeRoutingOverride, topk_normalize_residency};

/// Generate `VisitLinears` and `ModuleParameters` for a two-variant
/// `Dense` / `MoE` feed-forward enum.
macro_rules! impl_dense_or_moe_params {
    ($enum_ty:ident; $dense:ident, $moe:ident) => {
        impl pmetal_runtime::compat::VisitLinears for $enum_ty {
            fn visit_linears_mut(
                &mut self,
                prefix: &str,
                f: &mut dyn FnMut(&str, &mut pmetal_runtime::compat::nn::Linear),
            ) {
                match self {
                    Self::$dense(m) => m.visit_linears_mut(prefix, f),
                    Self::$moe(m) => m.visit_linears_mut(prefix, f),
                }
            }

            fn visit_experts_mut(
                &mut self,
                prefix: &str,
                top_k: usize,
                f: &mut dyn FnMut(&str, usize, &mut pmetal_runtime::nn::moe::Linear),
            ) {
                match self {
                    Self::$dense(m) => m.visit_experts_mut(prefix, top_k, f),
                    Self::$moe(m) => m.visit_experts_mut(prefix, top_k, f),
                }
            }
        }

        impl pmetal_runtime::compat::ModuleParameters for $enum_ty {
            fn num_parameters(&self) -> usize {
                match self {
                    Self::$dense(m) => m.num_parameters(),
                    Self::$moe(m) => m.num_parameters(),
                }
            }

            fn parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
                match self {
                    Self::$dense(m) => m.parameters(),
                    Self::$moe(m) => m.parameters(),
                }
            }

            fn trainable_parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
                match self {
                    Self::$dense(m) => m.trainable_parameters(),
                    Self::$moe(m) => m.trainable_parameters(),
                }
            }

            fn parameters_mut(&mut self) -> pmetal_runtime::compat::ModuleParamMut<'_> {
                match self {
                    Self::$dense(m) => m.parameters_mut(),
                    Self::$moe(m) => m.parameters_mut(),
                }
            }

            fn freeze_parameters(&mut self, recursive: bool) {
                match self {
                    Self::$dense(m) => m.freeze_parameters(recursive),
                    Self::$moe(m) => m.freeze_parameters(recursive),
                }
            }

            fn unfreeze_parameters(&mut self, recursive: bool) {
                match self {
                    Self::$dense(m) => m.unfreeze_parameters(recursive),
                    Self::$moe(m) => m.unfreeze_parameters(recursive),
                }
            }

            fn all_frozen(&self) -> Option<bool> {
                match self {
                    Self::$dense(m) => m.all_frozen(),
                    Self::$moe(m) => m.all_frozen(),
                }
            }

            fn any_frozen(&self) -> Option<bool> {
                match self {
                    Self::$dense(m) => m.any_frozen(),
                    Self::$moe(m) => m.any_frozen(),
                }
            }
        }
    };
}
pub(crate) use impl_dense_or_moe_params;

/// Generate `Deref`, `DerefMut`, `VisitLinears`, and `ModuleParameters` for a
/// newtype struct wrapping `pub inner: UnifiedMoeBlock`.
macro_rules! impl_unified_moe_wrapper {
    ($wrapper:ident) => {
        impl std::ops::Deref for $wrapper {
            type Target = crate::architectures::moe_common::UnifiedMoeBlock;
            fn deref(&self) -> &Self::Target {
                &self.inner
            }
        }
        impl std::ops::DerefMut for $wrapper {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.inner
            }
        }
        impl pmetal_runtime::compat::VisitLinears for $wrapper {
            fn visit_linears_mut(
                &mut self,
                prefix: &str,
                f: &mut dyn FnMut(&str, &mut pmetal_runtime::compat::nn::Linear),
            ) {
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
        impl pmetal_runtime::compat::ModuleParameters for $wrapper {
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
    };
}
pub(crate) use impl_unified_moe_wrapper;

/// Shared sparse MoE router (`gate.weight` + optional frozen `gate.e_score_correction_bias`).
///
/// Computes router logits in `Float32` (unless `input_precision` is enabled to
/// match a checkpoint tower that multiplies in activation dtype), then dispatches
/// to either:
/// - [`DeepseekRouting::route`] for grouped sigmoid routing (`n_group > 1`)
/// - [`topk_normalize_residency`] when `residency_bias > 0` with a residency mask
/// - MiniMax M3.1 sparse tie-breaking (`1e-20` denominator) when `input_precision` is set
/// - [`pmetal_runtime::native_moe::top_k_scores_residency`] for ungrouped sigmoid
/// - [`pmetal_runtime::native_moe::route_top_k_residency`] for softmax
#[derive(Debug, Clone)]
pub struct MoeRouterHelper {
    /// Router projection weight `[num_experts, hidden_size]`.
    pub weight: Array,
    /// Optional frozen load-balancing bias `[num_experts]` (`e_score_correction_bias`).
    pub e_score_correction_bias: Param<Option<Array>>,
    /// When `true`, score experts with `sigmoid(logits)`; otherwise `softmax(logits)`.
    pub use_sigmoid: bool,
    /// Number of expert groups for grouped top-k routing (`1` disables grouping).
    pub n_group: i32,
    /// Number of top groups retained when `n_group > 1`.
    pub topk_group: i32,
    /// Compute router matmul in activation dtype and keep output weights in `Float32`.
    pub input_precision: bool,
}
impl_module_params!(MoeRouterHelper; weight, e_score_correction_bias);

impl MoeRouterHelper {
    /// Build a new router with uniform `[-1/sqrt(hidden), 1/sqrt(hidden)]` initialization.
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
            n_group: 1,
            topk_group: 1,
            input_precision: false,
        }
    }

    /// Enable grouped top-k routing (`n_group`, `topk_group`) matching HF DeepSeek-V3 / GLM-4.5+.
    pub fn with_grouping(mut self, n_group: i32, topk_group: i32) -> Self {
        self.n_group = n_group.max(1);
        self.topk_group = topk_group.max(1);
        self
    }

    /// Match checkpoints that compute router logits in activation dtype and return `Float32` weights.
    pub fn with_input_precision(mut self, enabled: bool) -> Self {
        self.input_precision = enabled;
        self
    }

    /// Route flattened tokens `[tokens, hidden]` to `(expert_indices_i32, expert_weights)`.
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
            let bias_f32 = self
                .e_score_correction_bias
                .value
                .as_ref()
                .map(|b| b.as_dtype(f32_dtype));

            // Grouped sigmoid routing (GLM-4.5/4.6/4.7, DeepSeek V3, MiniCPM5-MoE)
            // shares `pmetal_native_models::deepseek_native::DeepseekRouting` directly.
            let has_residency = residency_bias > 0.0 && resident_mask.is_some();
            if self.n_group > 1 && !has_residency {
                let routing = DeepseekRouting {
                    scoring: ScoringFunc::Sigmoid,
                    method: TopkMethod::NoauxTc,
                    n_group: self.n_group,
                    topk_group: self.topk_group,
                    top_k,
                    routed_scaling_factor: 1.0,
                    norm_topk_prob,
                };
                let (inds, mut weights) = routing.route(&logits, bias_f32.as_ref());
                if norm_rescale && train_top_k > 0 && top_k != train_top_k {
                    let ratio = (top_k as f32) / (train_top_k as f32);
                    weights = weights.multiply(&Array::from_f32(ratio).as_dtype(f32_dtype));
                }
                let final_weights = if self.input_precision {
                    weights
                } else {
                    weights.as_dtype(out_dtype)
                };
                return Ok((inds.as_type::<i32>(), final_weights));
            }

            let scores = nn::sigmoid(&logits);
            let selection = match bias_f32.as_ref() {
                Some(b) => scores.add(b),
                None => scores.clone(),
            };
            let (inds, weights) = if has_residency {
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
                // Match sparse tower tie breaking and its 1e-20 denominator.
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
        } else if crate::cache_route::global_cache_route_enabled()
            && let Some(mask) = resident_mask
        {
            let mut m = mask.as_dtype(f32_dtype);
            let n = m.size();
            let host_mask = m.to_f32_vec(n).unwrap_or_default();
            let probs = nn::softmax(&logits, -1);
            let cfg = crate::cache_route::CacheRouteConfig {
                enabled: true,
                ..crate::cache_route::CacheRouteConfig::default()
            };
            let (inds, weights, _) = crate::moe_routing::topk_normalize_cache_route(
                &probs,
                top_k,
                norm_topk_prob,
                |e| u8::from(host_mask.get(e).copied().unwrap_or(0.0) > 0.5),
                &cfg,
            )?;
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

/// Look up the SSD-offload expert residency bitmask when `residency_bias > 0.0`.
pub fn resident_expert_mask(
    switch_mlp: &SwitchMlp,
    num_experts: usize,
    residency_bias: f32,
) -> Option<Array> {
    if residency_bias <= 0.0 {
        return None;
    }
    let layer_idx = switch_mlp.offload_layer_index()?;
    switch_mlp
        .offloaded_experts()
        .and_then(|o| o.resident_expert_array(layer_idx, num_experts))
}

/// Validate and apply a runtime [`MoeRoutingOverride`] to a sparse MoE block.
pub fn apply_routing_override(
    family: &str,
    num_experts: i32,
    top_k: &mut usize,
    norm_rescale: &mut bool,
    residency_bias: &mut f32,
    switch_mlp: &mut SwitchMlp,
    override_cfg: MoeRoutingOverride,
) -> Result<(), Exception> {
    if let Some(k) = override_cfg.top_k {
        if k <= 0 || k > num_experts {
            return Err(Exception::custom(format!(
                "{family}: moe_top_k {k} must be within 1..={num_experts}"
            )));
        }
        *top_k = k as usize;
        switch_mlp.top_k = k as usize;
    }
    *norm_rescale = override_cfg.norm_rescale;
    *residency_bias = override_cfg.residency_bias.max(0.0);
    Ok(())
}

/// Multiply `routed` by `routed_scaling_factor` cast to `routed`'s dtype
/// (never promoting `bf16`/`f16` residuals to `f32`).
#[inline]
pub fn scale_routed_output(routed: Array, routed_scaling_factor: f32) -> Array {
    if (routed_scaling_factor - 1.0).abs() > 1e-6 {
        let scale = Array::from_f32(routed_scaling_factor).as_dtype(routed.dtype_raw());
        routed.multiply(&scale)
    } else {
        routed
    }
}

/// Shared sparse MoE block (`gate`, `switch_mlp`, optional `shared_experts`)
/// unifying routing overrides, residency bias, `norm_rescale`, `top_k`, and
/// `train_top_k` across architecture families.
#[derive(Debug, Clone)]
pub struct UnifiedMoeBlock {
    pub top_k: usize,
    pub train_top_k: usize,
    pub norm_topk_prob: bool,
    pub norm_rescale: bool,
    pub residency_bias: f32,
    pub routed_scaling_factor: f32,
    pub gate: MoeRouterHelper,
    pub switch_mlp: SwitchMlp,
    pub shared_experts: Option<SwiGluMlp>,
}
impl_module_params!(UnifiedMoeBlock; gate, switch_mlp, shared_experts);

impl UnifiedMoeBlock {
    /// Construct a validated sparse MoE block.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        family: &str,
        hidden_size: i32,
        moe_intermediate_size: i32,
        num_experts: i32,
        num_experts_per_tok: i32,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        gate: MoeRouterHelper,
        shared_experts: Option<SwiGluMlp>,
    ) -> Result<Self, Exception> {
        if num_experts <= 0 || num_experts_per_tok < 1 || num_experts_per_tok > num_experts {
            return Err(Exception::custom(format!(
                "{family}: num_experts_per_tok {num_experts_per_tok} is not within 1..={num_experts}"
            )));
        }
        Ok(Self {
            top_k: num_experts_per_tok as usize,
            train_top_k: num_experts_per_tok as usize,
            norm_topk_prob,
            norm_rescale: false,
            residency_bias: 0.0,
            routed_scaling_factor,
            gate,
            switch_mlp: SwitchMlp::new(
                num_experts,
                hidden_size,
                moe_intermediate_size,
                num_experts_per_tok as usize,
            ),
            shared_experts,
        })
    }

    /// Apply dynamic MoE routing overrides.
    pub fn set_routing_override(
        &mut self,
        family: &str,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        apply_routing_override(
            family,
            self.gate.weight.dim(0),
            &mut self.top_k,
            &mut self.norm_rescale,
            &mut self.residency_bias,
            &mut self.switch_mlp,
            override_cfg,
        )
    }

    /// Run routed experts (standard SiLU SwiGLU) plus optional shared experts.
    pub fn forward(&mut self, family: &str, x: &Array) -> Result<Array, Exception> {
        let shape = x.shape().to_vec();
        let hidden = *shape
            .last()
            .ok_or_else(|| Exception::custom(format!("{family}: empty input shape")))?;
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
            routed = routed.add(&shared.forward(x)?);
        }
        Ok(routed)
    }

    /// Run routed experts with a custom GLU activation (e.g. clipped QuickGLU)
    /// plus optional shared experts using the same activation.
    pub fn forward_with_activation<F>(
        &mut self,
        family: &str,
        x: &Array,
        act: F,
    ) -> Result<Array, Exception>
    where
        F: Fn(&Array, &Array) -> Array,
    {
        let shape = x.shape().to_vec();
        let hidden = *shape
            .last()
            .ok_or_else(|| Exception::custom(format!("{family}: empty input shape")))?;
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
        let scaled_weights = weights
            .multiply(&Array::from_f32(self.routed_scaling_factor).as_dtype(weights.dtype_raw()))
            .as_dtype(flat.dtype_raw());
        let mut routed = self
            .switch_mlp
            .forward_with_activation(&flat, &indices, &scaled_weights, &act)?
            .reshape(&shape);
        if let Some(ref mut shared) = self.shared_experts {
            let g = pmetal_runtime::compat::Module::forward(&mut shared.gate_proj, x)?;
            let u = pmetal_runtime::compat::Module::forward(&mut shared.up_proj, x)?;
            let shared_out =
                pmetal_runtime::compat::Module::forward(&mut shared.down_proj, &act(&g, &u))?;
            routed = routed.add(&shared_out);
        }
        Ok(routed)
    }
}
