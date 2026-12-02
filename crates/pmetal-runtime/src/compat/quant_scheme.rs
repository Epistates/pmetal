//! Pluggable weight quantization schemes and Quantization-Aware Training (QAT).
//!
//! Every quantization format in PMetal — MLX affine (`int4`, `int8`), symmetric
//! integer (`int4-sym`, matching GGUF `Q4_0`/`Q4_K` and TorchAO QAT),
//! NormalFloat (`nf4`), NVIDIA `nvfp4`, OCP `mxfp4`, and custom Apple-Silicon
//! codebook/block formats — implements [`QuantScheme`].
//!
//! A [`QuantScheme`] provides two halves behind one contract:
//! - **Packing** ([`QuantScheme::pack_linear`]): compresses a [`Linear`] layer's
//!   weight in place for packed inference or QLoRA.
//! - **Fake quantization with Straight-Through Estimation**
//!   ([`QuantScheme::fake_quant`] / [`QuantScheme::fake_quant_ste`]): simulates
//!   the exact rounding error of the target format during forward passes while
//!   passing gradients straight through (`∂w_q / ∂w = I`) during backprop, so
//!   weights and LoRA adapters adapt to the quantization grid before export.
//!
//! Because [`QuantScheme::fake_quant_ste`] detaches the input passed to
//! [`QuantScheme::fake_quant`] via `stop_gradient`, custom formats do **not**
//! need to write a custom VJP: any quantization or dequantization pipeline
//! (packed MLX kernels, codebooks, Hadamard rotations, custom Metal shaders)
//! automatically supports QAT out of the box.

use std::sync::Arc;

use crate::QuantizedMode;
use crate::native_weight::QuantParams;

use super::{Array, Dtype, Exception, Linear, ops};

/// NF4's sixteen quantile values of $\mathcal{N}(0, 1)$, normalized to $[-1, 1]$
/// (Dettmers et al., 2023, Appendix E).
pub const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_036,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

/// Pluggable weight quantization format supporting both packed storage and
/// Straight-Through Estimator (STE) Quantization-Aware Training.
pub trait QuantScheme: Send + Sync + std::fmt::Debug {
    /// Canonical scheme identifier (e.g. `"int4"`, `"int4-sym"`, `"nf4"`, `"nvfp4"`, `"mxfp4"`).
    fn name(&self) -> &str;

    /// Effective average bits per weight (including block scales, biases, and metadata).
    fn bits_per_weight(&self) -> f32;

    /// Input feature divisibility required by this format's quantization blocks.
    fn group_size(&self) -> i32;

    /// Pack a dense `[out, in]` [`Linear`] layer's weight into this format in place.
    fn pack_linear(&self, linear: &mut Linear) -> Result<(), Exception>;

    /// Quantize then dequantize a dense `[out, in]` weight array, returning an
    /// array of the same shape and dtype containing the format's quantized values.
    ///
    /// Called on a detached (`stop_gradient`) tensor by [`fake_quant_ste`](Self::fake_quant_ste),
    /// so implementations may freely use non-differentiable rounding, packing,
    /// lookup tables, or custom Metal kernels.
    fn fake_quant(&self, weight: &Array) -> Array;

    /// Straight-Through Estimator (STE) fake quantization:
    ///
    /// - **Forward**: evaluates identically to `fake_quant(weight)`.
    /// - **Backward**: `∂(w + stop_gradient(fake_quant(w) - w)) / ∂w = I`,
    ///   routing gradients straight through to `weight` (or the attached LoRA
    ///   parameters that formed `weight`).
    fn fake_quant_ste(&self, weight: &Array) -> Array {
        let detached = weight.stop_gradient();
        let quantized = self.fake_quant(&detached).stop_gradient();
        let delta = quantized.subtract(&detached);
        weight.add(&delta)
    }
}

/// Quantization-Aware Training (QAT) state attached to a [`Linear`] layer.
///
/// Holding `enabled` separately from `scheme` allows delayed QAT schedules
/// (e.g. standard BF16/LoRA warmup for the first 80% of steps, then enabling
/// fake quantization for the final 20% recovery phase) without re-walking or
/// reallocating scheme state.
#[derive(Debug, Clone)]
pub struct QatState {
    pub scheme: Arc<dyn QuantScheme>,
    pub enabled: bool,
}

impl QatState {
    /// Create a new QAT state for `scheme`.
    pub fn new(scheme: Arc<dyn QuantScheme>, enabled: bool) -> Self {
        Self { scheme, enabled }
    }
}

// ── Built-in QuantScheme Implementations ─────────────────────────────────────

/// MLX asymmetric affine group quantization (`2`, `3`, `4`, `6`, or `8` bits).
///
/// Matches `mlx.nn.quantize` / `Linear::quantize(QuantParams { mode: Affine, .. })`
/// bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffineQuantScheme {
    pub bits: i32,
    pub group_size: i32,
}

impl AffineQuantScheme {
    pub fn new(bits: i32, group_size: i32) -> Result<Self, Exception> {
        if ![2, 3, 4, 6, 8].contains(&bits) {
            return Err(Exception::custom(format!(
                "AffineQuantScheme: unsupported bit width {bits} (expected 2, 3, 4, 6, or 8)"
            )));
        }
        if ![32, 64, 128].contains(&group_size) {
            return Err(Exception::custom(format!(
                "AffineQuantScheme: unsupported group size {group_size} (expected 32, 64, or 128)"
            )));
        }
        Ok(Self { bits, group_size })
    }
}

impl QuantScheme for AffineQuantScheme {
    fn name(&self) -> &str {
        match self.bits {
            2 => "int2",
            3 => "int3",
            4 => "int4",
            6 => "int6",
            8 => "int8",
            _ => "affine",
        }
    }

    fn bits_per_weight(&self) -> f32 {
        // Each group stores one 16-bit scale and one 16-bit bias (32 bits total).
        self.bits as f32 + 32.0 / self.group_size as f32
    }

    fn group_size(&self) -> i32 {
        self.group_size
    }

    fn pack_linear(&self, linear: &mut Linear) -> Result<(), Exception> {
        linear.quantize(QuantParams {
            group_size: self.group_size,
            bits: self.bits,
            mode: QuantizedMode::Affine,
        })
    }

    fn fake_quant(&self, weight: &Array) -> Array {
        let dtype = weight.dtype();
        let (packed, scales, biases) = weight.quantize_weights(self.group_size, self.bits);
        let deq = packed.dequantize(&scales, &biases, self.group_size, self.bits);
        cast_if_needed(deq, dtype)
    }
}

/// Symmetric per-group Int4 quantization (`[-8, 7]` signed levels, zero-point 0).
///
/// Matches GGUF `Q4_0` / `Q4_K` symmetric block rounding and TorchAO Int4 QAT
/// (the standard QAT target before exporting to GGUF or symmetric Int4 runtimes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Int4SymmetricScheme {
    pub group_size: i32,
}

impl Int4SymmetricScheme {
    pub fn new(group_size: i32) -> Result<Self, Exception> {
        if ![32, 64, 128].contains(&group_size) {
            return Err(Exception::custom(format!(
                "Int4SymmetricScheme: unsupported group size {group_size} (expected 32, 64, or 128)"
            )));
        }
        Ok(Self { group_size })
    }
}

impl QuantScheme for Int4SymmetricScheme {
    fn name(&self) -> &str {
        "int4-sym"
    }

    fn bits_per_weight(&self) -> f32 {
        // 4 bits per weight + one 16-bit scale per group (no zero-point bias).
        4.0 + 16.0 / self.group_size as f32
    }

    fn group_size(&self) -> i32 {
        self.group_size
    }

    fn pack_linear(&self, linear: &mut Linear) -> Result<(), Exception> {
        // Pack into MLX's 4-bit affine kernel for fast runtime execution.
        linear.quantize(QuantParams {
            group_size: self.group_size,
            bits: 4,
            mode: QuantizedMode::Affine,
        })
    }

    fn fake_quant(&self, weight: &Array) -> Array {
        let orig_dtype = weight.dtype();
        let (out, inp) = (weight.dim(0), weight.dim(1));
        let groups = inp / self.group_size;
        let w = weight
            .as_dtype(Dtype::Float32.as_i32())
            .reshape(&[out, groups, self.group_size]);
        // Symmetric 4-bit range [-8, 7] with scale = max(|w|) / 7.
        let scale = w
            .abs()
            .max_axis(-1, true)
            .divide(&Array::from_f32(7.0))
            .maximum(&Array::from_f32(f32::MIN_POSITIVE));
        let q = w
            .divide(&scale)
            .round()
            .maximum(&Array::from_f32(-8.0))
            .minimum(&Array::from_f32(7.0));
        let deq = q.multiply(&scale).reshape(&[out, inp]);
        cast_if_needed(deq, orig_dtype)
    }
}

/// 4-bit NormalFloat (NF4) quantization (Dettmers et al., 2023) with optional
/// double quantization of the per-group absmax scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nf4QuantScheme {
    pub group_size: i32,
    pub double_quant: bool,
}

impl Nf4QuantScheme {
    pub fn new(group_size: i32, double_quant: bool) -> Result<Self, Exception> {
        if ![32, 64, 128].contains(&group_size) {
            return Err(Exception::custom(format!(
                "Nf4QuantScheme: unsupported group size {group_size} (expected 32, 64, or 128)"
            )));
        }
        Ok(Self {
            group_size,
            double_quant,
        })
    }
}

impl QuantScheme for Nf4QuantScheme {
    fn name(&self) -> &str {
        if self.double_quant { "nf4-dq" } else { "nf4" }
    }

    fn bits_per_weight(&self) -> f32 {
        let scale_bits = if self.double_quant { 8.5 } else { 16.0 };
        4.0 + scale_bits / self.group_size as f32
    }

    fn group_size(&self) -> i32 {
        self.group_size
    }

    fn pack_linear(&self, linear: &mut Linear) -> Result<(), Exception> {
        linear.quantize_codebook(&NF4_CODEBOOK, self.group_size, self.double_quant)
    }

    fn fake_quant(&self, weight: &Array) -> Array {
        codebook_fake_quant(weight, &NF4_CODEBOOK, self.group_size)
    }
}

/// NVIDIA FP4 (NVFP4): E2M1 values, E4M3 block scale per 16 weights, FP32
/// per-tensor scale. Matches `QuantizedMode::Nvfp4` in [`Linear::quantize`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Nvfp4QuantScheme;

impl QuantScheme for Nvfp4QuantScheme {
    fn name(&self) -> &str {
        "nvfp4"
    }

    fn bits_per_weight(&self) -> f32 {
        4.5
    }

    fn group_size(&self) -> i32 {
        16
    }

    fn pack_linear(&self, linear: &mut Linear) -> Result<(), Exception> {
        linear.quantize(QuantParams {
            group_size: 16,
            bits: 4,
            mode: QuantizedMode::Nvfp4,
        })
    }

    fn fake_quant(&self, weight: &Array) -> Array {
        let dtype = weight.dtype();
        let tensor_scale = weight
            .as_dtype(Dtype::Float32.as_i32())
            .abs()
            .max(None)
            .maximum(&Array::from_f32(f32::MIN_POSITIVE))
            .divide(&Array::from_f32(448.0 * 6.0));
        let scaled = weight
            .as_dtype(Dtype::Float32.as_i32())
            .divide(&tensor_scale)
            .as_dtype(dtype.as_i32());
        let (packed, scales) = scaled.quantize_weights_mode(16, 4, QuantizedMode::Nvfp4);
        let deq = packed
            .dequantize_mode(&scales, None, 16, 4, QuantizedMode::Nvfp4)
            .as_dtype(Dtype::Float32.as_i32())
            .multiply(&tensor_scale);
        cast_if_needed(deq, dtype)
    }
}

/// OCP Microscaling FP4 (MXFP4): E2M1 values with an E8M0 shared exponent per
/// 32 weights. Matches `QuantizedMode::Mxfp4` in [`Linear::quantize`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mxfp4QuantScheme;

impl QuantScheme for Mxfp4QuantScheme {
    fn name(&self) -> &str {
        "mxfp4"
    }

    fn bits_per_weight(&self) -> f32 {
        4.25
    }

    fn group_size(&self) -> i32 {
        32
    }

    fn pack_linear(&self, linear: &mut Linear) -> Result<(), Exception> {
        linear.quantize(QuantParams {
            group_size: 32,
            bits: 4,
            mode: QuantizedMode::Mxfp4,
        })
    }

    fn fake_quant(&self, weight: &Array) -> Array {
        let dtype = weight.dtype();
        let (packed, scales) = weight.quantize_weights_mode(32, 4, QuantizedMode::Mxfp4);
        let deq = packed.dequantize_mode(&scales, None, 32, 4, QuantizedMode::Mxfp4);
        cast_if_needed(deq, dtype)
    }
}

/// Custom 16-level 4-bit codebook quantization scheme (e.g. Lloyd-Max,
/// Laplace-optimal, or custom Apple-Silicon codebook formats).
#[derive(Debug, Clone)]
pub struct CodebookQuantScheme {
    pub name: String,
    pub codebook: [f32; 16],
    pub group_size: i32,
    pub double_quant: bool,
}

impl CodebookQuantScheme {
    pub fn new(
        name: impl Into<String>,
        codebook: [f32; 16],
        group_size: i32,
        double_quant: bool,
    ) -> Result<Self, Exception> {
        if codebook.windows(2).any(|w| w[0] > w[1]) {
            return Err(Exception::custom(
                "CodebookQuantScheme: codebook must be in non-decreasing order",
            ));
        }
        if ![32, 64, 128].contains(&group_size) {
            return Err(Exception::custom(format!(
                "CodebookQuantScheme: unsupported group size {group_size} (expected 32, 64, or 128)"
            )));
        }
        Ok(Self {
            name: name.into(),
            codebook,
            group_size,
            double_quant,
        })
    }
}

impl QuantScheme for CodebookQuantScheme {
    fn name(&self) -> &str {
        &self.name
    }

    fn bits_per_weight(&self) -> f32 {
        let scale_bits = if self.double_quant { 8.5 } else { 16.0 };
        4.0 + scale_bits / self.group_size as f32
    }

    fn group_size(&self) -> i32 {
        self.group_size
    }

    fn pack_linear(&self, linear: &mut Linear) -> Result<(), Exception> {
        linear.quantize_codebook(&self.codebook, self.group_size, self.double_quant)
    }

    fn fake_quant(&self, weight: &Array) -> Array {
        codebook_fake_quant(weight, &self.codebook, self.group_size)
    }
}

/// Resolve a built-in quantization scheme by its canonical CLI/config name.
///
/// Supported names:
/// - `"int4"` — 4-bit MLX affine (default group size 64)
/// - `"int4-sym"` — 4-bit symmetric `[-8, 7]` (GGUF/TorchAO QAT target)
/// - `"int8"` — 8-bit MLX affine
/// - `"nf4"` — 4-bit NormalFloat
/// - `"nf4-dq"` — 4-bit NormalFloat with 8-bit double quantization
/// - `"nvfp4"` / `"fp4"` — NVIDIA E2M1 + E4M3(16) + FP32 tensor scale
/// - `"mxfp4"` — OCP Microscaling E2M1 + E8M0(32)
pub fn builtin_quant_scheme(
    name: &str,
    group_size: i32,
) -> Result<Arc<dyn QuantScheme>, Exception> {
    match name.to_ascii_lowercase().as_str() {
        "int4" | "affine4" => Ok(Arc::new(AffineQuantScheme::new(4, group_size)?)),
        "int4-sym" | "int4_sym" | "q4_0" => Ok(Arc::new(Int4SymmetricScheme::new(group_size)?)),
        "int8" | "affine8" => Ok(Arc::new(AffineQuantScheme::new(8, group_size)?)),
        "nf4" => Ok(Arc::new(Nf4QuantScheme::new(group_size, false)?)),
        "nf4-dq" | "nf4_dq" => Ok(Arc::new(Nf4QuantScheme::new(group_size, true)?)),
        "nvfp4" | "fp4" => Ok(Arc::new(Nvfp4QuantScheme)),
        "mxfp4" => Ok(Arc::new(Mxfp4QuantScheme)),
        other => Err(Exception::custom(format!(
            "unknown quantization scheme `{other}`; expected one of: \
             int4, int4-sym, int8, nf4, nf4-dq, nvfp4, mxfp4"
        ))),
    }
}

// ── Internal helpers ─────────────────────────────────────────────────────────

#[inline]
fn cast_if_needed(arr: Array, target: Dtype) -> Array {
    if arr.dtype() == target {
        arr
    } else {
        arr.as_dtype(target.as_i32())
    }
}

/// Vectorized 16-level codebook fake quantization on GPU without bit-packing overhead.
fn codebook_fake_quant(weight: &Array, codebook: &[f32; 16], group_size: i32) -> Array {
    let orig_dtype = weight.dtype();
    let (out, inp) = (weight.dim(0), weight.dim(1));
    let groups = inp / group_size;
    let w = weight
        .as_dtype(Dtype::Float32.as_i32())
        .reshape(&[out, groups, group_size]);
    let absmax = w
        .abs()
        .max_axis(-1, true)
        .maximum(&Array::from_f32(f32::MIN_POSITIVE));
    let normalized = w.divide(&absmax);
    let mut codes = ops::zeros(&[out, groups, group_size], Dtype::Uint32);
    let u32_ = Dtype::Uint32.as_i32();
    for pair in codebook.windows(2) {
        let midpoint = Array::from_f32((pair[0] + pair[1]) / 2.0);
        codes = codes.add(&normalized.greater(&midpoint).as_dtype(u32_));
    }
    let table = Array::from_f32_slice(codebook, &[16]);
    let deq = table
        .take_axis(&codes, 0)
        .multiply(&absmax)
        .reshape(&[out, inp]);
    cast_if_needed(deq, orig_dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::{nn, random};

    fn test_weight() -> Array {
        random::normal(&[64, 64], Dtype::Float32).multiply(&Array::from_f32(0.25))
    }

    #[test]
    fn all_builtin_schemes_fake_quant_matches_packing_and_stays_finite() {
        let mut w = test_weight();
        w.eval();
        let w_vec = w.to_f32_vec(64 * 64).unwrap();

        for name in [
            "int4", "int4-sym", "int8", "nf4", "nf4-dq", "nvfp4", "mxfp4",
        ] {
            let scheme = builtin_quant_scheme(name, 64).expect(name);
            let mut wq = scheme.fake_quant(&w);
            wq.eval();
            crate::check_unobserved_error().expect(name);
            assert_eq!(wq.shape(), w.shape(), "{name}: shape mismatch");
            assert_eq!(wq.dtype(), w.dtype(), "{name}: dtype mismatch");

            let q_vec = wq.to_f32_vec(64 * 64).unwrap();
            assert!(
                q_vec.iter().all(|v| v.is_finite()),
                "{name}: non-finite fake_quant value"
            );
            let max_err = w_vec
                .iter()
                .zip(&q_vec)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err > 1e-6 && max_err < 0.35,
                "{name}: unexpected quantization error {max_err}"
            );
        }
    }

    #[test]
    fn linear_qat_ste_produces_quantized_forward_and_valid_full_gradients() {
        let mut linear = Linear::new(64, 32, false).unwrap();
        let scheme = builtin_quant_scheme("int4-sym", 64).unwrap();
        let x = random::normal(&[4, 64], Dtype::Float32);
        x.eval();

        // Capture unquantized output and explicit quantized-weight reference output.
        let y_dense = linear.forward(&x);
        let w_q = scheme.fake_quant(&linear.weight.value);
        let y_ref = x.matmul(&w_q.t());
        y_dense.eval();
        y_ref.eval();

        // Attach QAT (enabled) and verify forward matches fake_quant exactly.
        linear.attach_qat(scheme.clone(), true);
        assert!(linear.is_qat_active());
        assert!(
            linear.plain_weight().is_none(),
            "plain_weight must be None when QAT is active"
        );
        let y_qat = linear.forward(&x);
        y_qat.eval();
        let max_diff = y_qat.subtract(&y_ref).abs().max(None).item_f32();
        assert!(
            max_diff < 1e-5,
            "QAT forward must match fake_quant: diff={max_diff}"
        );

        // Verify gradients flow straight through via STE into `linear.weight`.
        let mut vg = nn::value_and_grad(|m: &mut Linear, inp: &Array| {
            let out = m.forward(inp);
            Ok(out.square().mean(None))
        });
        let (loss, mut grads) = vg(&mut linear, &x).unwrap();
        loss.eval();
        let g = grads.get_mut("weight").expect("weight gradient must exist");
        g.eval();
        crate::check_unobserved_error().unwrap();

        let g_vec = g.to_f32_vec(32 * 64).unwrap();
        assert!(
            g_vec.iter().all(|v| v.is_finite()),
            "STE grad must be finite"
        );
        let g_norm: f32 = g_vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(g_norm > 1e-4, "STE grad must be non-zero, got {g_norm}");

        // Toggling QAT off (delayed QAT warmup mode) restores exact unquantized forward.
        linear.set_qat_enabled(false);
        assert!(!linear.is_qat_active());
        let y_off = linear.forward(&x);
        y_off.eval();
        let off_diff = y_off.subtract(&y_dense).abs().max(None).item_f32();
        assert!(
            off_diff < 1e-6,
            "disabling QAT must restore dense forward: diff={off_diff}"
        );
    }

    #[test]
    fn linear_lora_qat_ste_flows_gradients_to_lora_a_and_lora_b() {
        let mut linear = Linear::new(64, 32, false).unwrap();
        linear.attach_lora(8, 16.0, false).unwrap();
        // Give B a tiny non-zero value so A also receives non-zero gradient on step 1.
        if let Some(adapter) = linear.adapter.as_mut() {
            adapter.b = random::normal(&[32, 8], Dtype::Float32).multiply(&Array::from_f32(0.05));
        }
        let scheme = builtin_quant_scheme("nvfp4", 16).unwrap();
        linear.attach_qat(scheme, true);

        let x = random::normal(&[4, 64], Dtype::Float32);
        let mut vg = nn::value_and_grad(|m: &mut Linear, inp: &Array| {
            let out = m.forward(inp);
            Ok(out.square().mean(None))
        });
        let (loss, mut grads) = vg(&mut linear, &x).unwrap();
        loss.eval();
        let mut ga = grads.remove("lora_a").expect("lora_a grad");
        let mut gb = grads.remove("lora_b").expect("lora_b grad");
        ga.eval();
        gb.eval();
        crate::check_unobserved_error().unwrap();

        let ga_norm: f32 = ga
            .to_f32_vec(8 * 64)
            .unwrap()
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        let gb_norm: f32 = gb
            .to_f32_vec(32 * 8)
            .unwrap()
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        assert!(
            ga_norm.is_finite() && ga_norm > 1e-4,
            "lora_a STE grad={ga_norm}"
        );
        assert!(
            gb_norm.is_finite() && gb_norm > 1e-4,
            "lora_b STE grad={gb_norm}"
        );
    }
}
