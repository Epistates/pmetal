//! Model-level Quantization-Aware Training (QAT) over [`DynamicModel`].
//!
//! Attaches any [`QuantScheme`] (built-in `int4`, `int4-sym`, `int8`, `nf4`,
//! `nvfp4`, `mxfp4`, or a custom Apple-Silicon format) to every eligible
//! [`Linear`] projection of a model via [`VisitLinears`].
//!
//! Works uniformly across all 20 architectures in [`DynamicModel`] for:
//! - **Full-model QAT** (`FullFineTune` + QAT),
//! - **LoRA-QAT** (dense BF16 base + LoRA adapters trained through STE fake quantization),
//! - **QLoRA-QAT** (packed base + LoRA adapters compensating for target export rounding),
//! - **Delayed QAT** (`enabled = false` during warmup, flipped to `true` for the
//!   final recovery phase via [`set_model_qat_enabled`]).

use std::sync::Arc;

use pmetal_models::DynamicModel;
use pmetal_runtime::compat::{Linear, QuantScheme, VisitLinears, builtin_quant_scheme};

use crate::LoraError;

/// Configuration for Quantization-Aware Training (QAT).
#[derive(Debug, Clone)]
pub struct QatConfig {
    /// Target quantization scheme simulated during forward passes via STE.
    pub scheme: Arc<dyn QuantScheme>,
    /// Fraction of total training steps to run *without* fake quantization
    /// before enabling QAT (in `[0.0, 0.95]`). `0.0` enables QAT from step 1;
    /// `0.8` runs standard training for the first 80% of steps and QAT recovery
    /// for the final 20%.
    pub delay_fraction: f32,
    /// Whether to apply QAT to the untied output projection (`lm_head`).
    /// Defaults to `false` (keeping `lm_head` at full precision matches GGUF
    /// and MLX quantization defaults).
    pub include_lm_head: bool,
}

impl QatConfig {
    /// Build a QAT config from a built-in scheme name (`int4`, `int4-sym`,
    /// `int8`, `nf4`, `nf4-dq`, `nvfp4`, `mxfp4`) and block group size.
    pub fn from_name(
        scheme_name: &str,
        group_size: i32,
        delay_fraction: f32,
    ) -> Result<Self, LoraError> {
        let scheme = builtin_quant_scheme(scheme_name, group_size).map_err(LoraError::Mlx)?;
        let cfg = Self {
            scheme,
            delay_fraction,
            include_lm_head: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Build a QAT config from any custom [`QuantScheme`] implementation.
    pub fn custom(scheme: Arc<dyn QuantScheme>, delay_fraction: f32) -> Result<Self, LoraError> {
        let cfg = Self {
            scheme,
            delay_fraction,
            include_lm_head: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate delay fraction and scheme parameters.
    pub fn validate(&self) -> Result<(), LoraError> {
        if !(self.delay_fraction.is_finite() && (0.0..=0.95).contains(&self.delay_fraction)) {
            return Err(LoraError::InvalidState(format!(
                "QAT delay_fraction must be in [0.0, 0.95], got {}",
                self.delay_fraction
            )));
        }
        if self.scheme.group_size() <= 0 {
            return Err(LoraError::InvalidState(format!(
                "QAT scheme `{}` has invalid group_size {}",
                self.scheme.name(),
                self.scheme.group_size()
            )));
        }
        Ok(())
    }

    /// The 0-based step at which QAT activates given `total_steps`.
    pub fn activation_step(&self, total_steps: usize) -> usize {
        if self.delay_fraction <= 0.0 || total_steps == 0 {
            0
        } else {
            ((total_steps as f64) * f64::from(self.delay_fraction)).floor() as usize
        }
    }
}

/// Summary returned by [`attach_qat_to_model`].
#[derive(Debug, Clone, PartialEq)]
pub struct QatReport {
    /// Scheme name attached.
    pub scheme_name: String,
    /// Effective average bits per weight of the target scheme.
    pub bits_per_weight: f32,
    /// Number of [`Linear`] layers with QAT attached.
    pub attached_layers: usize,
    /// Number of [`Linear`] layers skipped (routers, `lm_head`, or width not
    /// divisible by the scheme's `group_size`).
    pub skipped_layers: usize,
    /// Whether QAT was enabled immediately (`false` for delayed QAT).
    pub enabled: bool,
}

fn should_skip_for_qat(
    path: &str,
    linear: &Linear,
    output_path: Option<&str>,
    group_size: i32,
    include_lm_head: bool,
) -> bool {
    if !include_lm_head && output_path == Some(path) {
        return true;
    }
    if pmetal_models::moe_routing::is_router_path(path) {
        return true;
    }
    let (_, in_features) = linear.shape();
    in_features <= 0 || in_features % group_size != 0
}

/// Attach a QAT scheme to every eligible [`Linear`] layer of `model`.
///
/// Automatically skips MoE routers, layers whose `in_features` is not divisible
/// by the scheme's `group_size`, and (unless `config.include_lm_head` is true)
/// the untied output head.
pub fn attach_qat_to_model(
    model: &mut DynamicModel,
    config: &QatConfig,
    start_enabled: bool,
) -> QatReport {
    let output_path = model.output_projection_path();
    let group_size = config.scheme.group_size();
    let mut attached = 0usize;
    let mut skipped = 0usize;
    let mut packed_attached = 0usize;

    model.visit_linears_mut("", &mut |path, linear| {
        if should_skip_for_qat(
            path,
            linear,
            output_path.as_deref(),
            group_size,
            config.include_lm_head,
        ) {
            skipped += 1;
            return;
        }
        if linear.quant.is_some() {
            packed_attached += 1;
        }
        linear.attach_qat(Arc::clone(&config.scheme), start_enabled);
        attached += 1;
    });

    model.visit_experts_mut("", 0, &mut |_path, _top_k, experts| {
        if let Some((_, _, in_features)) = experts.stack_shape()
            && in_features > 0
            && in_features % group_size == 0
        {
            if experts.quant.is_some() {
                packed_attached += 1;
            }
            experts.attach_qat(Arc::clone(&config.scheme), start_enabled);
            attached += 1;
        } else {
            skipped += 1;
        }
    });

    if packed_attached > 0 {
        tracing::warn!(
            packed_attached,
            "QAT attached to packed/QLoRA projections: when QAT STE is active, each forward step \
             dequantizes the base weight for fake-quantization. Enable gradient checkpointing on \
             large models to keep peak memory bounded."
        );
    }

    QatReport {
        scheme_name: config.scheme.name().to_string(),
        bits_per_weight: config.scheme.bits_per_weight(),
        attached_layers: attached,
        skipped_layers: skipped,
        enabled: start_enabled,
    }
}

/// Toggle QAT fake quantization on or off across every layer that has QAT
/// attached. Returns the number of layers updated.
pub fn set_model_qat_enabled(model: &mut DynamicModel, enabled: bool) -> usize {
    let mut count = 0usize;
    model.visit_linears_mut("", &mut |_path, linear| {
        if linear.qat.is_some() {
            linear.set_qat_enabled(enabled);
            count += 1;
        }
    });
    model.visit_experts_mut("", 0, &mut |_path, _top_k, experts| {
        if experts.qat.is_some() {
            experts.set_qat_enabled(enabled);
            count += 1;
        }
    });
    count
}

/// Detach QAT state from every layer of `model`. Returns the number of layers
/// detached.
pub fn detach_qat_from_model(model: &mut DynamicModel) -> usize {
    let mut count = 0usize;
    model.visit_linears_mut("", &mut |_path, linear| {
        if linear.detach_qat().is_some() {
            count += 1;
        }
    });
    model.visit_experts_mut("", 0, &mut |_path, _top_k, experts| {
        if experts.detach_qat().is_some() {
            count += 1;
        }
    });
    count
}
