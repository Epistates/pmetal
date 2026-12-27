//! FP16 overflow preflight and zero-runtime-overhead weight scaling for ANE.
//!
//! Apple Neural Engine executes transformer layers in FP16 (max finite value
//! `65_504.0`). Models trained in BF16 (such as Gemma 3/4 and certain Qwen
//! checkpoints) can accumulate residual stream activations past FP16 range,
//! producing `NaN`/`Inf` outputs on ANE even when individual sub-layers look
//! benign.
//!
//! This module solves that natively in Rust without Python or offline CoreML
//! conversion scripts:
//!
//! 1. [`analyze_fp16_compatibility`] inspects weight tensors and (optionally)
//!    observed residual-stream peak magnitudes to flag overflow risk and
//!    compute an optimal scaling factor `alpha`.
//! 2. [`apply_gemma_weight_scaling`] and [`apply_rmsnorm_weight_scaling`] fold
//!    `alpha` directly into embedding and normalization/output weights with
//!    **zero runtime overhead** and algebraic invariance through every
//!    subsequent RMSNorm.

/// Maximum finite FP16 magnitude (`65504.0`).
pub const FP16_MAX: f32 = 65_504.0;

/// Conservative target peak magnitude on ANE (`75%` of [`FP16_MAX`]) leaving
/// headroom for unseen prompts.
pub const DEFAULT_FP16_SAFE_CEILING: f32 = 49_128.0;

/// RMSNorm parameterization style for weight-only scaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormStyle {
    /// Standard RMSNorm: `y = x / rms(x) * w` (Llama, Qwen, Mistral, Phi).
    Standard,
    /// Gemma-style offset RMSNorm: `y = x / rms(x) * (1 + w)` (Gemma 2/3/4).
    GemmaPlusOne,
}

/// Summary report produced by [`analyze_fp16_compatibility`].
#[derive(Debug, Clone)]
pub struct Fp16PreflightReport {
    /// Largest absolute weight value across inspected tensors.
    pub max_weight_abs: f32,
    /// Largest observed or estimated residual activation magnitude.
    pub peak_activation_abs: f32,
    /// Number of tensors containing any value exceeding [`FP16_MAX`] or non-finite.
    pub overflowing_tensors: usize,
    /// Whether weight-only residual scaling is required for safe FP16 ANE execution.
    pub needs_scaling: bool,
    /// Recommended scaling factor `alpha` in `(0.0, 1.0]` (`1.0` when safe as-is).
    pub recommended_alpha: f32,
}

/// Analyze weight slices and an optional measured residual peak magnitude for
/// FP16 ANE safety.
///
/// `peak_activation_abs` may come from a calibration forward pass in f32/bf16;
/// when `None`, only weight magnitudes are checked.
pub fn analyze_fp16_compatibility(
    weight_tensors: &[&[f32]],
    peak_activation_abs: Option<f32>,
    safe_ceiling: f32,
) -> Fp16PreflightReport {
    let ceiling = safe_ceiling.clamp(1.0, FP16_MAX);
    let mut max_weight_abs = 0.0f32;
    let mut overflowing_tensors = 0usize;

    for tensor in weight_tensors {
        let mut tensor_max = 0.0f32;
        let mut bad = false;
        for &v in *tensor {
            if !v.is_finite() {
                bad = true;
            } else {
                let a = v.abs();
                if a > tensor_max {
                    tensor_max = a;
                }
                if a > FP16_MAX {
                    bad = true;
                }
            }
        }
        if tensor_max > max_weight_abs {
            max_weight_abs = tensor_max;
        }
        if bad {
            overflowing_tensors += 1;
        }
    }

    let peak_act = peak_activation_abs.unwrap_or(max_weight_abs);
    let dominant = peak_act.max(max_weight_abs);
    let needs_scaling = overflowing_tensors > 0 || dominant > ceiling;
    let recommended_alpha = if needs_scaling && dominant > 0.0 && dominant.is_finite() {
        // Snap downward slightly to a clean binary fraction friendly to fp16.
        let raw = (ceiling / dominant).min(1.0);
        quantize_alpha_fp16_friendly(raw)
    } else {
        1.0
    };

    Fp16PreflightReport {
        max_weight_abs,
        peak_activation_abs: peak_act,
        overflowing_tensors,
        needs_scaling,
        recommended_alpha,
    }
}

/// Round `alpha` downward to an FP16-friendly binary fraction in `(0, 1]`.
///
/// For `raw >= 1/64`, snaps down to the nearest `1/64` step. For smaller
/// values (extreme peaks), rounds down to an exact binary power `2^-k` down to
/// the FP16 normal minimum `2^-14`, stepping further down if needed to preserve
/// `peak * alpha <= safe_ceiling`.
fn quantize_alpha_fp16_friendly(raw: f32) -> f32 {
    if raw >= 1.0 / 64.0 {
        let clamped = raw.min(1.0);
        let steps = (clamped * 64.0).floor().max(1.0);
        return (steps / 64.0).min(1.0);
    }
    if !raw.is_finite() || raw <= 0.0 {
        return 2.0f32.powi(-14);
    }
    let exp = raw.log2().floor() as i32;
    let mut alpha = 2.0f32.powi(exp.min(-7));
    while alpha > raw && alpha > f32::MIN_POSITIVE {
        alpha *= 0.5;
    }
    alpha
}

/// Apply Gemma-style zero-overhead residual scaling in place:
///
/// - `embed_tokens *= alpha`
/// - for each layer's post-attention and post-feedforward norm weight `w`:
///   `w_new = alpha * (1.0 + w) - 1.0`
///
/// Because every downstream input RMSNorm is scale-invariant (`RMSNorm(alpha * x)
/// == RMSNorm(x)` for `alpha > 0`), scaling embeddings and every residual branch
/// output by the exact same `alpha` preserves layer outputs identically while
/// dividing residual-stream magnitudes by `1 / alpha`.
pub fn apply_gemma_weight_scaling(
    embed_weights: &mut [f32],
    post_norm_weights: &mut [&mut [f32]],
    alpha: f32,
) {
    assert!(
        alpha > 0.0 && alpha <= 1.0 && alpha.is_finite(),
        "alpha must be in (0.0, 1.0], got {alpha}"
    );
    for v in embed_weights.iter_mut() {
        *v *= alpha;
    }
    for norm in post_norm_weights.iter_mut() {
        for w in norm.iter_mut() {
            *w = alpha * (1.0 + *w) - 1.0;
        }
    }
}

/// Apply standard-RMSNorm zero-overhead residual scaling in place:
///
/// - `embed_tokens *= alpha`
/// - every residual-writing projection (`wo`, `w_down`) is multiplied by `alpha`
///
/// Every subsequent RMSNorm divides out the common positive factor `alpha`
/// (up to the tiny `eps` term, which should be scaled by `alpha^2` if exact
/// bit-level equivalence is required at very small `alpha`).
pub fn apply_rmsnorm_weight_scaling(
    embed_weights: &mut [f32],
    residual_projections: &mut [&mut [f32]],
    alpha: f32,
) {
    assert!(
        alpha > 0.0 && alpha <= 1.0 && alpha.is_finite(),
        "alpha must be in (0.0, 1.0], got {alpha}"
    );
    for v in embed_weights.iter_mut() {
        *v *= alpha;
    }
    for proj in residual_projections.iter_mut() {
        for w in proj.iter_mut() {
            *w *= alpha;
        }
    }
}

/// Compute the RMSNorm epsilon compensated for residual scaling `alpha`:
/// `eps_scaled = eps * alpha^2`, preserving exact `RMSNorm(alpha * x; eps * alpha^2) == RMSNorm(x; eps)`.
#[inline]
pub fn scaled_rms_eps(eps: f32, alpha: f32) -> f32 {
    eps * alpha * alpha
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rmsnorm_gemma(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        x.iter()
            .zip(w)
            .map(|(&xi, &wi)| xi * inv * (1.0 + wi))
            .collect()
    }

    #[test]
    fn preflight_detects_gemma3_scale_overflow_and_computes_safe_alpha() {
        let w1 = [0.25f32, -1.5, 4.0];
        let report = analyze_fp16_compatibility(
            &[&w1],
            Some(292_969.0), // Measured Gemma-3-4B peak activation
            DEFAULT_FP16_SAFE_CEILING,
        );
        assert!(report.needs_scaling);
        assert!(
            report.recommended_alpha > 0.14 && report.recommended_alpha <= 0.1875,
            "unexpected alpha: {}",
            report.recommended_alpha
        );
        assert!(report.peak_activation_abs * report.recommended_alpha <= DEFAULT_FP16_SAFE_CEILING);
    }

    #[test]
    fn gemma_weight_scaling_is_algebraically_invariant_through_rmsnorm() {
        let alpha = 0.1875f32; // 3/16
        let eps = 1e-6f32;
        let embed_orig = vec![1200.0f32, -800.0, 2400.0, -1600.0];
        let post_norm_orig = vec![0.2f32, -0.1, 0.5, 0.05];
        let next_norm_w = vec![0.3f32, 0.1, -0.2, 0.4];
        let sublayer_out = vec![3000.0f32, -1500.0, 900.0, -2100.0];

        // Unscaled forward: h = embed + rmsnorm_gemma(sublayer_out, post_norm)
        // next_in = rmsnorm_gemma(h, next_norm)
        let branch_orig = rmsnorm_gemma(&sublayer_out, &post_norm_orig, eps);
        let h_orig: Vec<f32> = embed_orig
            .iter()
            .zip(&branch_orig)
            .map(|(a, b)| a + b)
            .collect();
        let next_orig = rmsnorm_gemma(&h_orig, &next_norm_w, eps);

        // Scaled forward with alpha = 3/16
        let mut embed_scaled = embed_orig.clone();
        let mut post_norm_scaled = post_norm_orig.clone();
        let mut slices = [post_norm_scaled.as_mut_slice()];
        apply_gemma_weight_scaling(&mut embed_scaled, &mut slices, alpha);

        let branch_scaled = rmsnorm_gemma(&sublayer_out, &post_norm_scaled, eps);
        let h_scaled: Vec<f32> = embed_scaled
            .iter()
            .zip(&branch_scaled)
            .map(|(a, b)| a + b)
            .collect();
        let next_scaled = rmsnorm_gemma(&h_scaled, &next_norm_w, scaled_rms_eps(eps, alpha));

        // Residual magnitudes drop by 1/alpha, yet downstream normalized activations match identically!
        for (&ho, &hs) in h_orig.iter().zip(&h_scaled) {
            assert!((hs - ho * alpha).abs() < 1e-3);
        }
        for (&no, &ns) in next_orig.iter().zip(&next_scaled) {
            assert!((no - ns).abs() < 1e-5, "mismatch: orig={no}, scaled={ns}");
        }
    }

    #[test]
    fn standard_rmsnorm_scaling_reduces_residual_and_preserves_normalized_output() {
        let alpha = 0.25f32;
        let eps = 1e-5f32;
        let mut embed = vec![400.0f32, -600.0, 800.0, -200.0];
        let mut wo = vec![0.5f32, -0.25, 0.75, 0.125];
        let orig_embed = embed.clone();
        let orig_wo = wo.clone();

        let mut projs = [wo.as_mut_slice()];
        apply_rmsnorm_weight_scaling(&mut embed, &mut projs, alpha);

        let h_orig: Vec<f32> = orig_embed
            .iter()
            .zip(&orig_wo)
            .map(|(e, w)| e + w * 100.0)
            .collect();
        let h_scaled: Vec<f32> = embed.iter().zip(&wo).map(|(e, w)| e + w * 100.0).collect();

        let norm = |v: &[f32], e: f32| -> Vec<f32> {
            let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32 + e).sqrt();
            v.iter().map(|&x| x * inv).collect()
        };
        let n_orig = norm(&h_orig, eps);
        let n_scaled = norm(&h_scaled, scaled_rms_eps(eps, alpha));
        for (&a, &b) in n_orig.iter().zip(&n_scaled) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    trait Pow2Scale {
        fn has_power_of_two_scale(self) -> bool;
    }

    impl Pow2Scale for f32 {
        fn has_power_of_two_scale(self) -> bool {
            // Normal finite IEEE-754 f32 with zero mantissa bits is an exact 2^k.
            self.is_normal() && (self.to_bits() & 0x007f_ffff) == 0
        }
    }

    #[test]
    fn extreme_peaks_round_down_to_power_of_two_preserving_safe_ceiling() {
        let w = [1.0f32];
        for peak in [5_000_000.0f32, 50_000_000.0, 1_000_000_000.0] {
            let report = analyze_fp16_compatibility(&[&w], Some(peak), DEFAULT_FP16_SAFE_CEILING);
            assert!(report.needs_scaling);
            assert!(report.recommended_alpha > 0.0 && report.recommended_alpha < 1.0 / 64.0);
            assert!(
                report.recommended_alpha.has_power_of_two_scale(),
                "expected exact binary power for peak={peak}, got {}",
                report.recommended_alpha
            );
            assert!(
                peak * report.recommended_alpha <= DEFAULT_FP16_SAFE_CEILING,
                "peak={peak} * alpha={} exceeds safe ceiling {}",
                report.recommended_alpha,
                DEFAULT_FP16_SAFE_CEILING
            );
            // Must not over-shrink by more than 2x vs exact ratio.
            let exact = DEFAULT_FP16_SAFE_CEILING / peak;
            assert!(
                report.recommended_alpha * 2.0 > exact,
                "alpha={} too small for exact={exact}",
                report.recommended_alpha
            );
        }
    }
}
