//! In-situ quantization (ISQ) and dynamic layer-sensitivity profiles.
//!
//! Converts dense loaded weights of a [`DynamicModel`] into MLX-packed
//! quantized projections in place, without requiring a separate pre-quantized
//! checkpoint on disk.
//!
//! Dynamic profiles (`DynamicQ4`, `DynamicQ8`) follow the Unsloth-style
//! sensitivity heuristic:
//! - [`LayerSensitivity::Protected`] layers (`lm_head`, `embed_tokens`, MoE
//!   routers/gates, norms, scorers, indexers) stay unquantized.
//! - [`LayerSensitivity::Sensitive`] layers (`o_proj`, `down_proj`, `w2`, `wo`
//!   in the first and last decoder layers) stay at 8-bit affine under
//!   `DynamicQ4`.
//! - [`LayerSensitivity::Interior`] layers receive the target bit width.
//!
//! Uniform modes (`Q4`, `Q6`, `Q8`, `Mxfp4`, `Nvfp4`) also protect the
//! [`LayerSensitivity::Protected`] paths so embeddings, output heads, norms,
//! and MoE routers are never corrupted by quantization.

use std::fmt;
use std::str::FromStr;

use pmetal_runtime::QuantizedMode;
use pmetal_runtime::compat::{
    Array, Exception, ModuleParameters, ModuleParametersExt, NestedValue, VisitLinears,
};
use pmetal_runtime::native_weight::QuantParams;
use serde::{Deserialize, Serialize};

use crate::dispatcher::DynamicModel;
use crate::moe_routing::is_router_path;

/// Default group size for affine in-situ quantization.
pub const DEFAULT_ISQ_GROUP_SIZE: i32 = 64;

/// Number of quantized layers processed between lazy graph evaluations.
///
/// Periodic evaluation caps peak unified memory during in-place packing,
/// which keeps 8 GB Apple Silicon machines from accumulating full-model
/// quantization graphs in RAM.
const EVAL_INTERVAL_LAYERS: usize = 16;

/// Requested in-situ quantization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum IsqMode {
    /// Leave weights untouched.
    #[default]
    Off,
    /// Uniform 4-bit affine quantization (`group_size = 64`).
    Q4,
    /// Uniform 6-bit affine quantization (`group_size = 64`).
    Q6,
    /// Uniform 8-bit affine quantization (`group_size = 64`).
    Q8,
    /// Uniform 4-bit MXFP4 block-scaled float quantization (`group_size = 32`).
    Mxfp4,
    /// Uniform 4-bit NVFP4 two-level block-scaled float quantization (`group_size = 16`).
    Nvfp4,
    /// Mixed 4-bit/8-bit affine profile protecting sensitive boundary projections.
    DynamicQ4,
    /// 8-bit affine profile keeping protected layers unquantized.
    DynamicQ8,
    /// Choose `Off`, `DynamicQ8`, or `DynamicQ4` from model bytes vs. Metal working set.
    Auto,
}

impl IsqMode {
    /// Whether this mode requests quantization (including [`Self::Auto`]).
    #[inline]
    pub fn is_active(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Canonical kebab-case CLI name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Q4 => "q4",
            Self::Q6 => "q6",
            Self::Q8 => "q8",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
            Self::DynamicQ4 => "dynamic-q4",
            Self::DynamicQ8 => "dynamic-q8",
            Self::Auto => "auto",
        }
    }
}

impl fmt::Display for IsqMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for IsqMode {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let normalized = raw.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "off" | "none" => Ok(Self::Off),
            "q4" | "4bit" | "int4" => Ok(Self::Q4),
            "q6" | "6bit" | "int6" => Ok(Self::Q6),
            "q8" | "8bit" | "int8" => Ok(Self::Q8),
            "mxfp4" => Ok(Self::Mxfp4),
            "nvfp4" => Ok(Self::Nvfp4),
            "dynamic-q4" | "dynamic_q4" | "dq4" => Ok(Self::DynamicQ4),
            "dynamic-q8" | "dynamic_q8" | "dq8" => Ok(Self::DynamicQ8),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "unknown ISQ mode '{other}'; expected off, q4, q6, q8, mxfp4, nvfp4, \
                 dynamic-q4, dynamic-q8, or auto"
            )),
        }
    }
}

/// Sensitivity tier assigned to a linear projection path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerSensitivity {
    /// Never quantized: embeddings, output head, MoE routers/gates, norms, scorers, indexers.
    Protected,
    /// Boundary output projections (`o_proj`, `down_proj`, `w2`, `wo` in first/last layer).
    Sensitive,
    /// All other linear projections.
    Interior,
}

/// Unsloth-style layer-sensitivity quantization policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicQuantPolicy {
    num_layers: usize,
    output_projection_path: Option<String>,
}

impl DynamicQuantPolicy {
    /// Build a policy for a model with `num_layers` transformer layers and an
    /// optional separate output projection path (from
    /// [`DynamicModel::output_projection_path`]).
    pub fn new(num_layers: usize, output_projection_path: Option<String>) -> Self {
        Self {
            num_layers,
            output_projection_path,
        }
    }

    /// Number of decoder layers configured for boundary sensitivity detection.
    #[inline]
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Classify a linear projection path returned by `visit_linears_mut`.
    pub fn classify(&self, path: &str) -> LayerSensitivity {
        if self.output_projection_path.as_deref() == Some(path) || is_protected_path(path) {
            return LayerSensitivity::Protected;
        }
        if self.num_layers > 0
            && is_sensitive_projection(path)
            && let Some(layer_idx) = extract_layer_index(path)
            && (layer_idx == 0 || layer_idx + 1 == self.num_layers)
        {
            return LayerSensitivity::Sensitive;
        }
        LayerSensitivity::Interior
    }

    /// Return the quantization parameters for `path` under `mode`, or `None`
    /// if the projection must remain unquantized.
    ///
    /// [`IsqMode::Auto`] must be resolved via [`resolve_auto_isq`] before
    /// querying this policy.
    pub fn params_for(&self, mode: IsqMode, path: &str) -> Option<QuantParams> {
        let sensitivity = self.classify(path);
        match (mode, sensitivity) {
            (_, LayerSensitivity::Protected) | (IsqMode::Off | IsqMode::Auto, _) => None,
            (IsqMode::DynamicQ4, LayerSensitivity::Sensitive)
            | (IsqMode::DynamicQ8 | IsqMode::Q8, _) => Some(affine_params(8)),
            (IsqMode::DynamicQ4, LayerSensitivity::Interior) | (IsqMode::Q4, _) => {
                Some(affine_params(4))
            }
            (IsqMode::Q6, _) => Some(affine_params(6)),
            (IsqMode::Mxfp4, _) => Some(QuantParams::defaults_for(QuantizedMode::Mxfp4)),
            (IsqMode::Nvfp4, _) => Some(QuantParams::defaults_for(QuantizedMode::Nvfp4)),
        }
    }
}

/// Choose an automatic ISQ mode from estimated model bytes and Metal working set size.
///
/// - `model_bytes <= 55% * working_set_bytes` -> [`IsqMode::Off`]
/// - `model_bytes <= 110% * working_set_bytes` -> [`IsqMode::DynamicQ8`]
/// - otherwise -> [`IsqMode::DynamicQ4`]
///
/// Returns [`IsqMode::Off`] if `working_set_bytes == 0`. Uses `u128` arithmetic
/// to avoid overflow across the full `u64` range.
pub fn resolve_auto_isq(model_bytes: u64, working_set_bytes: u64) -> IsqMode {
    if working_set_bytes == 0 {
        return IsqMode::Off;
    }
    let model = u128::from(model_bytes);
    let working_set = u128::from(working_set_bytes);
    let scaled_model = model.saturating_mul(100);
    if scaled_model <= working_set.saturating_mul(55) {
        IsqMode::Off
    } else if scaled_model <= working_set.saturating_mul(110) {
        IsqMode::DynamicQ8
    } else {
        IsqMode::DynamicQ4
    }
}

/// Summary returned by [`apply_isq`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IsqReport {
    /// Mode requested by the caller (may be [`IsqMode::Auto`]).
    pub requested_mode: IsqMode,
    /// Concrete mode applied after auto-resolution.
    pub resolved_mode: IsqMode,
    /// Number of linear projections quantized in place.
    pub quantized_layers: usize,
    /// Number of linear projections intentionally kept dense by policy.
    pub protected_layers: usize,
    /// Number of linear projections skipped (already quantized or ineligible shape).
    pub skipped_layers: usize,
    /// Total parameter bytes measured before quantization.
    pub bytes_before: u64,
    /// Total parameter bytes measured after quantization.
    pub bytes_after: u64,
}

impl IsqReport {
    /// Compression ratio `bytes_before / bytes_after`, or `1.0` when `bytes_after == 0`.
    pub fn compression_ratio(&self) -> f64 {
        if self.bytes_after == 0 {
            1.0
        } else {
            self.bytes_before as f64 / self.bytes_after as f64
        }
    }
}

/// Estimate total parameter bytes currently held by `model`.
///
/// Includes dense weights, biases, embeddings, norms, and packed quantization
/// metadata (`scales`, `biases`, `tensor_scale`, codebooks).
pub fn estimate_model_weight_bytes(model: &mut DynamicModel) -> u64 {
    model
        .flatten_params()
        .values()
        .fold(0u64, |acc, arr| acc.saturating_add(arr.nbytes() as u64))
}

/// Quantize eligible linear projections of `model` in place according to `mode`.
///
/// When `mode` is [`IsqMode::Auto`], `working_set_bytes` selects the budget;
/// `None` queries the global Metal device's `recommended_working_set_size`.
///
/// Already-quantized layers and layers with zero dimensions, non-2D weights,
/// or input dimensions not divisible by `params.group_size` are skipped.
/// Pending lazy arrays are evaluated every 16 quantized layers to cap peak
/// unified memory.
pub fn apply_isq(
    model: &mut DynamicModel,
    mode: IsqMode,
    working_set_bytes: Option<u64>,
) -> Result<IsqReport, Exception> {
    apply_isq_with_imatrix(model, mode, working_set_bytes, None)
}

/// Variant of [`apply_isq`] that optionally applies streaming AWQ `FoldGroup`
/// scaling ([`crate::awq::apply_awq_fold_groups_to_model`]) before quantizing,
/// folding inverse scales `1 / s` into upstream RMSNorm gains / producer rows
/// for zero-runtime-overhead Q2–Q4 perplexity improvements.
pub fn apply_isq_with_awq(
    model: &mut DynamicModel,
    mode: IsqMode,
    working_set_bytes: Option<u64>,
    imatrix: Option<&pmetal_gguf::imatrix::IMatrix>,
    awq_profile: Option<&crate::awq::AwqProfile>,
    awq_config: Option<&crate::awq::AwqConfig>,
) -> Result<(IsqReport, Option<crate::awq::AwqFoldReport>), Exception> {
    let bytes_before = estimate_model_weight_bytes(model);
    let resolved_mode = if mode == IsqMode::Auto {
        let ws = working_set_bytes
            .or_else(default_working_set_bytes)
            .unwrap_or(0);
        resolve_auto_isq(bytes_before, ws)
    } else {
        mode
    };
    let fold_report = if resolved_mode.is_active() {
        let derived_profile = awq_profile
            .is_none()
            .then(|| imatrix.map(|im| crate::awq::AwqProfile::from_imatrix(im, 0)))
            .flatten();
        if let Some(profile) = awq_profile.or(derived_profile.as_ref()) {
            let num_layers = detect_num_layers(model);
            let cfg = awq_config.cloned().unwrap_or_default();
            let bits = match resolved_mode {
                IsqMode::Q6 => 6,
                IsqMode::Q8 | IsqMode::DynamicQ8 => 8,
                _ => 4,
            };
            let groups = crate::awq::default_decoder_fold_groups(num_layers, 1, 1);
            Some(crate::awq::apply_awq_fold_groups_to_model(
                model,
                profile,
                &cfg,
                bits,
                DEFAULT_ISQ_GROUP_SIZE as u32,
                &groups,
            )?)
        } else {
            None
        }
    } else {
        None
    };
    let report = apply_isq_with_imatrix(model, resolved_mode, working_set_bytes, imatrix)?;
    Ok((report, fold_report))
}

/// Variant of [`apply_isq`] that optionally incorporates calibration importance
/// statistics from [`crate::calibration::collect_imatrix`] to keep high-energy
/// layers at higher precision (`8`-bit) when quantizing below `8` bits.
pub fn apply_isq_with_imatrix(
    model: &mut DynamicModel,
    mode: IsqMode,
    working_set_bytes: Option<u64>,
    imatrix: Option<&pmetal_gguf::imatrix::IMatrix>,
) -> Result<IsqReport, Exception> {
    let bytes_before = estimate_model_weight_bytes(model);
    if !mode.is_active() {
        return Ok(unchanged_report(mode, mode, bytes_before));
    }

    let resolved_mode = if mode == IsqMode::Auto {
        let ws = working_set_bytes
            .or_else(default_working_set_bytes)
            .unwrap_or(0);
        resolve_auto_isq(bytes_before, ws)
    } else {
        mode
    };

    if !resolved_mode.is_active() {
        return Ok(unchanged_report(mode, resolved_mode, bytes_before));
    }

    let output_path = model.output_projection_path();
    let num_layers = detect_num_layers(model);
    let policy = DynamicQuantPolicy::new(num_layers, output_path);

    // Precompute p90 mean-squared activation energy across measured tensors
    // when calibration statistics are supplied so outlier-heavy layers promote
    // to 8-bit affine precision instead of losing accuracy at 4-bit.
    let high_importance_threshold = imatrix.and_then(|im| {
        let mut energies: Vec<f64> = im
            .data
            .keys()
            .filter_map(|name| {
                let mean = im.mean_importance(name)? as f64;
                mean.is_finite().then_some(mean)
            })
            .collect();
        if energies.is_empty() {
            return None;
        }
        energies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p90_idx = (energies.len() * 9 / 10).min(energies.len() - 1);
        Some(energies[p90_idx])
    });

    let mut quantized_layers = 0usize;
    let mut protected_layers = 0usize;
    let mut skipped_layers = 0usize;
    let mut since_eval = 0usize;
    let mut pending_eval: Vec<Array> = Vec::new();
    let mut quant_err: Option<Exception> = None;

    model.visit_linears_mut("", &mut |proj_path, linear| {
        if quant_err.is_some() {
            return;
        }
        if linear.quant.is_some() {
            skipped_layers += 1;
            return;
        }
        let Some(mut params) = policy.params_for(resolved_mode, proj_path) else {
            protected_layers += 1;
            return;
        };
        if let (Some(im), Some(threshold)) = (imatrix, high_importance_threshold)
            && params.bits < 8
        {
            let gguf_key =
                crate::weight_format::WeightLoader::hf_to_gguf_name(&format!("{proj_path}.weight"));
            if let Some(mean) = im.mean_importance(&gguf_key)
                && (mean as f64) >= threshold
            {
                params = affine_params(8);
            }
        }
        if linear.weight.value.ndim() != 2 {
            skipped_layers += 1;
            return;
        }
        let (out_dim, in_dim) = linear.shape();
        if out_dim <= 0 || in_dim <= 0 || params.group_size <= 0 || in_dim % params.group_size != 0
        {
            skipped_layers += 1;
            return;
        }
        match linear.quantize(params) {
            Ok(()) => {
                quantized_layers += 1;
                since_eval += 1;
                for value in linear.parameters().into_values() {
                    if let NestedValue::Value(arr) = value {
                        pending_eval.push(arr.clone());
                    }
                }
                if since_eval >= EVAL_INTERVAL_LAYERS {
                    if let Err(err) = pmetal_runtime::compat::transforms::eval(pending_eval.iter())
                    {
                        quant_err = Some(err);
                    }
                    pending_eval.clear();
                    since_eval = 0;
                }
            }
            Err(err) => {
                quant_err = Some(err);
            }
        }
    });

    // Quantize routed MoE expert stacks via `visit_experts_mut` so MoE models
    // do not leave their dominant parameters dense under ISQ.
    if quant_err.is_none() {
        model.visit_experts_mut("", 1, &mut |expert_path, _, expert| {
            if quant_err.is_some() {
                return;
            }
            if expert.quant.is_some() {
                skipped_layers += 1;
                return;
            }
            let Some(params) = policy.params_for(resolved_mode, expert_path) else {
                protected_layers += 1;
                return;
            };
            let Some((_, out_dim, in_dim)) = expert.stack_shape() else {
                skipped_layers += 1;
                return;
            };
            if out_dim <= 0
                || in_dim <= 0
                || params.group_size <= 0
                || in_dim % params.group_size != 0
            {
                skipped_layers += 1;
                return;
            }
            let orig_dtype = expert.weight.dtype();
            let mut batch_eval = Vec::new();
            let (packed, scales, biases) = match params.mode {
                QuantizedMode::Affine => {
                    let (w, s, b) = expert
                        .weight
                        .quantize_weights(params.group_size, params.bits);
                    (w, s, Some(b))
                }
                mode => {
                    let (w, s) =
                        expert
                            .weight
                            .quantize_weights_mode(params.group_size, params.bits, mode);
                    (w, s, None)
                }
            };
            batch_eval.push(packed.clone());
            batch_eval.push(scales.clone());
            if let Some(ref b) = biases {
                batch_eval.push(b.clone());
            }
            if let Err(err) = pmetal_runtime::compat::transforms::eval(batch_eval.iter()) {
                quant_err = Some(err);
                return;
            }
            expert.weight = packed;
            expert.quant = Some(Box::new(pmetal_runtime::compat::LinearQuant {
                scales,
                biases,
                params,
                dtype: orig_dtype,
                tensor_scale: None,
                codebook: None,
            }));
            quantized_layers += 1;
        });
    }

    if let Some(err) = quant_err {
        return Err(err);
    }
    if !pending_eval.is_empty() {
        pmetal_runtime::compat::transforms::eval(pending_eval.iter())?;
    }

    let bytes_after = estimate_model_weight_bytes(model);
    Ok(IsqReport {
        requested_mode: mode,
        resolved_mode,
        quantized_layers,
        protected_layers,
        skipped_layers,
        bytes_before,
        bytes_after,
    })
}

/// Incremental streaming ISQ state used to quantize linear weights as they
/// arrive during checkpoint loading, avoiding full dense OOM peaks.
#[derive(Debug, Clone)]
pub struct StreamingIsqQuantizer {
    requested: IsqMode,
    mode: IsqMode,
    policy: DynamicQuantPolicy,
    quantized: usize,
    protected: usize,
    skipped: usize,
    bytes_before: u64,
    bytes_after: u64,
}

impl StreamingIsqQuantizer {
    /// Create a streaming quantizer for a checkpoint with `num_layers` layers
    /// and estimated total dense weight size `estimated_dense_bytes`.
    pub fn new(
        requested: IsqMode,
        num_layers: usize,
        estimated_dense_bytes: u64,
        working_set_bytes: Option<u64>,
        output_projection_path: Option<String>,
    ) -> Self {
        let mode = if requested == IsqMode::Auto {
            let ws = working_set_bytes
                .or_else(default_working_set_bytes)
                .unwrap_or(0);
            resolve_auto_isq(estimated_dense_bytes, ws)
        } else {
            requested
        };
        Self {
            requested,
            mode,
            policy: DynamicQuantPolicy::new(num_layers, output_projection_path),
            quantized: 0,
            protected: 0,
            skipped: 0,
            bytes_before: 0,
            bytes_after: 0,
        }
    }

    /// Resolved quantization mode after `IsqMode::Auto` selection.
    pub fn resolved_mode(&self) -> IsqMode {
        self.mode
    }

    /// Quantize a single linear in-place and immediately evaluate its packed
    /// buffers so the source dense tensor can be dropped.
    pub fn quantize_linear_in_place(
        &mut self,
        proj_path: &str,
        linear: &mut pmetal_runtime::compat::nn::Linear,
    ) -> Result<bool, Exception> {
        let before = linear
            .parameters()
            .into_values()
            .fold(0u64, |acc, v| match v {
                NestedValue::Value(a) => acc.saturating_add(a.nbytes() as u64),
                _ => acc,
            });
        if !self.mode.is_active() || linear.quant.is_some() {
            self.skipped += 1;
            self.bytes_before = self.bytes_before.saturating_add(before);
            self.bytes_after = self.bytes_after.saturating_add(before);
            return Ok(false);
        }
        let Some(params) = self.policy.params_for(self.mode, proj_path) else {
            self.protected += 1;
            self.bytes_before = self.bytes_before.saturating_add(before);
            self.bytes_after = self.bytes_after.saturating_add(before);
            return Ok(false);
        };
        let (out_dim, in_dim) = linear.shape();
        if linear.weight.value.ndim() != 2
            || out_dim <= 0
            || in_dim <= 0
            || params.group_size <= 0
            || in_dim % params.group_size != 0
        {
            self.skipped += 1;
            self.bytes_before = self.bytes_before.saturating_add(before);
            self.bytes_after = self.bytes_after.saturating_add(before);
            return Ok(false);
        }
        linear.quantize(params)?;
        let arrays: Vec<Array> = linear
            .parameters()
            .into_values()
            .filter_map(|v| match v {
                NestedValue::Value(a) => Some(a.clone()),
                _ => None,
            })
            .collect();
        pmetal_runtime::compat::transforms::eval(arrays.iter())?;
        let after = arrays
            .iter()
            .fold(0u64, |acc, a| acc.saturating_add(a.nbytes() as u64));
        self.bytes_before = self.bytes_before.saturating_add(before);
        self.bytes_after = self.bytes_after.saturating_add(after);
        self.quantized += 1;
        Ok(true)
    }

    /// Quantize a single stacked MoE expert projection in-place and evaluate
    /// its packed buffers immediately.
    pub fn quantize_expert_in_place(
        &mut self,
        expert_path: &str,
        expert: &mut pmetal_runtime::nn::moe::Linear,
    ) -> Result<bool, Exception> {
        let before = (expert.weight.nbytes() as u64).saturating_add(expert.quant.as_ref().map_or(
            0u64,
            |q| {
                (q.scales.nbytes() as u64)
                    .saturating_add(q.biases.as_ref().map_or(0, |b| b.nbytes() as u64))
            },
        ));
        if !self.mode.is_active() || expert.quant.is_some() {
            self.skipped += 1;
            self.bytes_before = self.bytes_before.saturating_add(before);
            self.bytes_after = self.bytes_after.saturating_add(before);
            return Ok(false);
        }
        let Some(params) = self.policy.params_for(self.mode, expert_path) else {
            self.protected += 1;
            self.bytes_before = self.bytes_before.saturating_add(before);
            self.bytes_after = self.bytes_after.saturating_add(before);
            return Ok(false);
        };
        let Some((_, out_dim, in_dim)) = expert.stack_shape() else {
            self.skipped += 1;
            self.bytes_before = self.bytes_before.saturating_add(before);
            self.bytes_after = self.bytes_after.saturating_add(before);
            return Ok(false);
        };
        if out_dim <= 0 || in_dim <= 0 || params.group_size <= 0 || in_dim % params.group_size != 0
        {
            self.skipped += 1;
            self.bytes_before = self.bytes_before.saturating_add(before);
            self.bytes_after = self.bytes_after.saturating_add(before);
            return Ok(false);
        }
        let orig_dtype = expert.weight.dtype();
        let (packed, scales, biases) = match params.mode {
            QuantizedMode::Affine => {
                let (w, s, b) = expert
                    .weight
                    .quantize_weights(params.group_size, params.bits);
                (w, s, Some(b))
            }
            mode => {
                let (w, s) =
                    expert
                        .weight
                        .quantize_weights_mode(params.group_size, params.bits, mode);
                (w, s, None)
            }
        };
        let mut batch_eval = vec![packed.clone(), scales.clone()];
        if let Some(ref b) = biases {
            batch_eval.push(b.clone());
        }
        pmetal_runtime::compat::transforms::eval(batch_eval.iter())?;
        let after = batch_eval
            .iter()
            .fold(0u64, |acc, a| acc.saturating_add(a.nbytes() as u64));
        expert.weight = packed;
        expert.quant = Some(Box::new(pmetal_runtime::compat::LinearQuant {
            scales,
            biases,
            params,
            dtype: orig_dtype,
            tensor_scale: None,
            codebook: None,
        }));
        self.bytes_before = self.bytes_before.saturating_add(before);
        self.bytes_after = self.bytes_after.saturating_add(after);
        self.quantized += 1;
        Ok(true)
    }

    /// Summary counts accumulated across streamed linears: `(quantized, protected, skipped)`.
    pub fn counts(&self) -> (usize, usize, usize) {
        (self.quantized, self.protected, self.skipped)
    }

    /// Consume the quantizer and produce an [`IsqReport`] covering all streamed layers.
    pub fn into_report(self) -> IsqReport {
        IsqReport {
            requested_mode: self.requested,
            resolved_mode: self.mode,
            quantized_layers: self.quantized,
            protected_layers: self.protected,
            skipped_layers: self.skipped,
            bytes_before: self.bytes_before,
            bytes_after: self.bytes_after,
        }
    }
}

fn unchanged_report(requested_mode: IsqMode, resolved_mode: IsqMode, bytes: u64) -> IsqReport {
    IsqReport {
        requested_mode,
        resolved_mode,
        quantized_layers: 0,
        protected_layers: 0,
        skipped_layers: 0,
        bytes_before: bytes,
        bytes_after: bytes,
    }
}

fn affine_params(bits: i32) -> QuantParams {
    QuantParams {
        group_size: DEFAULT_ISQ_GROUP_SIZE,
        bits,
        mode: QuantizedMode::Affine,
    }
}

fn default_working_set_bytes() -> Option<u64> {
    pmetal_metal::context::MetalContext::global()
        .ok()
        .map(|ctx| ctx.properties().recommended_working_set_size)
}

fn detect_num_layers(model: &mut DynamicModel) -> usize {
    let mut max_layer: Option<usize> = None;
    model.visit_linears_mut("", &mut |proj_path, _| {
        if let Some(idx) = extract_layer_index(proj_path) {
            max_layer = Some(max_layer.map_or(idx, |cur| cur.max(idx)));
        }
    });
    max_layer.map_or(0, |idx| idx.saturating_add(1))
}

fn is_protected_path(path: &str) -> bool {
    if is_router_path(path) {
        return true;
    }
    path.split('.').any(|segment| {
        let lower = segment.to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "lm_head"
                | "embed_tokens"
                | "embed"
                | "embedding"
                | "token_embedding"
                | "word_embeddings"
        ) || lower.contains("norm")
            || lower.contains("layernorm")
            || lower.starts_with("score")
            || lower.starts_with("indexer")
    })
}

fn is_sensitive_projection(path: &str) -> bool {
    let Some(last) = path.rsplit('.').next() else {
        return false;
    };
    matches!(
        last.to_ascii_lowercase().as_str(),
        "o_proj" | "down_proj" | "w2" | "wo"
    )
}

fn extract_layer_index(path: &str) -> Option<usize> {
    let mut segments = path.split('.');
    while let Some(seg) = segments.next() {
        if matches!(seg, "layers" | "blocks" | "h")
            && let Some(next) = segments.next()
            && let Ok(idx) = next.parse::<usize>()
        {
            return Some(idx);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::llama::{LlamaConfig, LlamaForCausalLM};
    use pmetal_runtime::compat::{Dtype, random, transforms};

    #[test]
    fn isq_mode_parses_canonical_names_and_aliases_and_round_trips() {
        let cases = [
            ("off", IsqMode::Off),
            ("none", IsqMode::Off),
            ("OFF", IsqMode::Off),
            ("q4", IsqMode::Q4),
            ("4bit", IsqMode::Q4),
            ("int4", IsqMode::Q4),
            ("q6", IsqMode::Q6),
            ("6bit", IsqMode::Q6),
            ("int6", IsqMode::Q6),
            ("q8", IsqMode::Q8),
            ("8bit", IsqMode::Q8),
            ("int8", IsqMode::Q8),
            ("mxfp4", IsqMode::Mxfp4),
            ("nvfp4", IsqMode::Nvfp4),
            ("dynamic-q4", IsqMode::DynamicQ4),
            ("dynamic_q4", IsqMode::DynamicQ4),
            ("dq4", IsqMode::DynamicQ4),
            ("dynamic-q8", IsqMode::DynamicQ8),
            ("dynamic_q8", IsqMode::DynamicQ8),
            ("dq8", IsqMode::DynamicQ8),
            ("auto", IsqMode::Auto),
            ("  Auto  ", IsqMode::Auto),
        ];
        for (input, expected) in cases {
            let parsed: IsqMode = input.parse().unwrap();
            assert_eq!(parsed, expected, "input={input}");
            assert_eq!(parsed.to_string().parse::<IsqMode>().unwrap(), expected);
        }
        assert!("q3".parse::<IsqMode>().is_err());
        assert!(!IsqMode::Off.is_active());
        assert!(IsqMode::Auto.is_active());
        assert!(IsqMode::DynamicQ4.is_active());
    }

    #[test]
    fn dynamic_policy_classifies_protected_sensitive_and_interior_paths() {
        let policy = DynamicQuantPolicy::new(4, Some("lm_head".to_string()));
        for path in [
            "lm_head",
            "model.embed_tokens",
            "model.layers.1.mlp.gate",
            "model.layers.2.mlp.router",
            "model.layers.2.mlp.router.layer",
            "model.layers.2.mlp.shared_expert_gate",
            "model.norm",
            "model.layers.0.input_layernorm",
            "model.layers.1.self_attn.q_norm",
            "model.layers.1.score_proj",
            "model.layers.1.indexer.wq_b",
        ] {
            assert_eq!(
                policy.classify(path),
                LayerSensitivity::Protected,
                "path={path}"
            );
            assert_eq!(policy.params_for(IsqMode::DynamicQ4, path), None);
            assert_eq!(policy.params_for(IsqMode::DynamicQ8, path), None);
            assert_eq!(policy.params_for(IsqMode::Q4, path), None);
        }
        for path in [
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.3.mlp.w2",
            "model.layers.3.self_attn.wo",
        ] {
            assert_eq!(
                policy.classify(path),
                LayerSensitivity::Sensitive,
                "path={path}"
            );
            assert_eq!(
                policy.params_for(IsqMode::DynamicQ4, path),
                Some(affine_params(8))
            );
            assert_eq!(
                policy.params_for(IsqMode::DynamicQ8, path),
                Some(affine_params(8))
            );
        }
        for path in [
            "model.layers.0.self_attn.q_proj",
            "model.layers.1.mlp.gate_proj",
            "model.layers.1.self_attn.o_proj",
            "model.layers.2.mlp.down_proj",
            "model.layers.3.mlp.up_proj",
        ] {
            assert_eq!(
                policy.classify(path),
                LayerSensitivity::Interior,
                "path={path}"
            );
            assert_eq!(
                policy.params_for(IsqMode::DynamicQ4, path),
                Some(affine_params(4))
            );
            assert_eq!(policy.params_for(IsqMode::Q6, path), Some(affine_params(6)));
            assert_eq!(
                policy.params_for(IsqMode::Mxfp4, path),
                Some(QuantParams::defaults_for(QuantizedMode::Mxfp4))
            );
            assert_eq!(
                policy.params_for(IsqMode::Nvfp4, path),
                Some(QuantParams::defaults_for(QuantizedMode::Nvfp4))
            );
        }
    }

    #[test]
    fn resolve_auto_isq_handles_m1_8gb_m4_128gb_zero_and_max() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let m1_ws = 6 * GIB; // typical 8 GB M1 recommended working set
        let m4_ws = 96 * GIB; // typical 128 GB M4 Max recommended working set

        // M1 8 GB: 2 GiB fits (<= 55%), 5 GiB uses Q8 (<= 110%), 8 GiB uses Q4 (> 110%)
        assert_eq!(resolve_auto_isq(2 * GIB, m1_ws), IsqMode::Off);
        assert_eq!(resolve_auto_isq(5 * GIB, m1_ws), IsqMode::DynamicQ8);
        assert_eq!(resolve_auto_isq(8 * GIB, m1_ws), IsqMode::DynamicQ4);

        // M4 128 GB: 30 GiB fits, 70 GiB uses Q8, 120 GiB uses Q4
        assert_eq!(resolve_auto_isq(30 * GIB, m4_ws), IsqMode::Off);
        assert_eq!(resolve_auto_isq(70 * GIB, m4_ws), IsqMode::DynamicQ8);
        assert_eq!(resolve_auto_isq(120 * GIB, m4_ws), IsqMode::DynamicQ4);

        // Zero working set and overflow edge cases
        assert_eq!(resolve_auto_isq(4 * GIB, 0), IsqMode::Off);
        assert_eq!(resolve_auto_isq(0, 0), IsqMode::Off);
        assert_eq!(resolve_auto_isq(u64::MAX, u64::MAX), IsqMode::DynamicQ8);
        assert_eq!(resolve_auto_isq(u64::MAX, 1), IsqMode::DynamicQ4);
        assert_eq!(resolve_auto_isq(0, u64::MAX), IsqMode::Off);
    }

    #[test]
    fn apply_isq_dynamic_q4_shrinks_synthetic_llama_and_preserves_logits() {
        let config = LlamaConfig {
            model_type: "llama".to_string(),
            vocab_size: 128,
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(32),
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            rope_parameters: None,
            hidden_act: "silu".to_string(),
            tie_word_embeddings: false,
        };
        let mut model = DynamicModel::Llama(LlamaForCausalLM::new(config).unwrap());
        random::seed(7);
        for (_, param) in model.flatten_params_mut() {
            *param = random::uniform_range(-0.1, 0.1, param.shape(), Dtype::Float32)
                .as_dtype(Dtype::Float16.as_i32());
        }
        let initial_params = model.flatten_params();
        transforms::eval(initial_params.values()).unwrap();
        drop(initial_params);

        let ids = Array::from_slice(&[1_i32, 5, 9, 13], &[1, 4]);
        let ref_logits = model.forward(&ids, None).unwrap();
        let mut ref_f32 = ref_logits.as_dtype(Dtype::Float32.as_i32());
        ref_f32.eval();
        let ref_vec = ref_f32.to_f32_vec(ref_f32.size()).unwrap();

        let off_report = apply_isq(&mut model, IsqMode::Off, None).unwrap();
        assert_eq!(off_report.quantized_layers, 0);
        assert_eq!(off_report.bytes_before, off_report.bytes_after);

        let report = apply_isq(&mut model, IsqMode::DynamicQ4, None).unwrap();
        assert_eq!(report.requested_mode, IsqMode::DynamicQ4);
        assert_eq!(report.resolved_mode, IsqMode::DynamicQ4);
        assert!(
            report.protected_layers > 0,
            "expected lm_head to stay protected"
        );
        assert_eq!(report.quantized_layers, 3 * 7);
        assert_eq!(report.skipped_layers, 0);
        assert!(
            report.bytes_after < report.bytes_before,
            "expected shrinkage: {} -> {}",
            report.bytes_before,
            report.bytes_after
        );

        let mut seen_lm_head = false;
        model.visit_linears_mut("", &mut |path, linear| {
            if path.ends_with("lm_head") {
                seen_lm_head = true;
                assert!(linear.quant.is_none(), "lm_head must remain dense");
            } else if (path.starts_with("model.layers.0.") || path.starts_with("model.layers.2."))
                && (path.ends_with(".o_proj") || path.ends_with(".down_proj"))
            {
                assert_eq!(
                    linear.quant.as_ref().map(|q| q.params.bits),
                    Some(8),
                    "{path} should be 8-bit"
                );
            } else if path.starts_with("model.layers.1.") {
                assert_eq!(
                    linear.quant.as_ref().map(|q| q.params.bits),
                    Some(4),
                    "{path} should be 4-bit"
                );
            }
        });
        assert!(seen_lm_head);

        let q_logits = model.forward(&ids, None).unwrap();
        let mut q_f32 = q_logits.as_dtype(Dtype::Float32.as_i32());
        q_f32.eval();
        let q_vec = q_f32.to_f32_vec(q_f32.size()).unwrap();
        assert_eq!(q_vec.len(), ref_vec.len());

        let mean_abs_err = ref_vec
            .iter()
            .zip(&q_vec)
            .map(|(a, b)| {
                assert!(b.is_finite(), "non-finite quantized logit");
                (a - b).abs()
            })
            .sum::<f32>()
            / ref_vec.len() as f32;
        assert!(
            mean_abs_err < 0.25,
            "mean_abs_err too large: {mean_abs_err}"
        );
    }

    #[test]
    fn apply_isq_with_awq_folds_norm_and_quantizes_model() {
        let config = LlamaConfig {
            model_type: "llama".to_string(),
            vocab_size: 64,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(4),
            head_dim: Some(16),
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            rope_parameters: None,
            hidden_act: "silu".to_string(),
            tie_word_embeddings: false,
        };
        let mut model = DynamicModel::Llama(LlamaForCausalLM::new(config).unwrap());
        random::seed(19);
        for (_, param) in model.flatten_params_mut() {
            *param = random::uniform_range(-0.2, 0.2, param.shape(), Dtype::Float32)
                .as_dtype(Dtype::Float16.as_i32());
        }
        let init = model.flatten_params();
        transforms::eval(init.values()).unwrap();
        drop(init);

        let mut profile = crate::awq::AwqProfile::default();
        let abs_h: Vec<f32> = (0..64)
            .map(|j| if j % 8 == 0 { 16.0 } else { 0.5 })
            .collect();
        profile.per_tensor_absmax.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            abs_h.clone(),
        );
        profile
            .per_tensor_absmax
            .insert("model.layers.0.mlp.gate_proj.weight".to_string(), abs_h);

        let (report, fold_report) = apply_isq_with_awq(
            &mut model,
            IsqMode::Q4,
            None,
            None,
            Some(&profile),
            Some(&crate::awq::AwqConfig {
                search_rows: 16,
                ..Default::default()
            }),
        )
        .unwrap();
        assert_eq!(report.quantized_layers, 2 * 7);
        let fr = fold_report.expect("AWQ fold report");
        assert!(fr.folded_groups >= 1 || fr.skipped_groups > 0);
    }
}
