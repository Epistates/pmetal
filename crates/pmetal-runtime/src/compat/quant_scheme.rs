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

/// Apple Silicon virtual-memory page alignment (16 KiB) required for
/// zero-copy `Array::from_external` / Metal buffer mapping.
pub const APPLE_SILICON_PAGE_BYTES: usize = 16_384;

/// Metadata descriptor for a tensor stored inside a [`WeightContainer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightTensorInfo {
    /// Canonical tensor name (e.g. `"model.layers.0.self_attn.q_proj.weight"`).
    pub name: String,
    /// Tensor dimensions.
    pub shape: Vec<i32>,
    /// Absolute byte offset inside the underlying backing file/blob.
    pub byte_offset: u64,
    /// Payload size in bytes.
    pub byte_len: usize,
    /// Byte alignment guaranteed for this tensor's payload start.
    pub alignment: usize,
}

/// Canonical container abstraction unifying Safetensors shards, GGUF archives,
/// and 16 KB page-aligned packed expert slabs (`APPLE_SILICON_PAGE_BYTES`).
pub trait WeightContainer: Send + Sync {
    /// Human-readable container format identifier (e.g. `"safetensors"`, `"gguf"`, `"pmetal-experts"`).
    fn format_name(&self) -> &'static str;

    /// Base data alignment guarantee in bytes.
    fn alignment(&self) -> usize;

    /// Returns `true` when tensor payloads meet Apple Silicon 16 KB page alignment
    /// for zero-copy Metal / `Array::from_external` attachment.
    fn is_page_aligned(&self) -> bool {
        let align = self.alignment();
        align >= APPLE_SILICON_PAGE_BYTES && align.is_multiple_of(APPLE_SILICON_PAGE_BYTES)
    }

    /// Look up tensor storage metadata by name.
    fn tensor_info(&self, name: &str) -> Option<&WeightTensorInfo>;

    /// List all indexed tensor names in deterministic order.
    fn tensor_names(&self) -> Vec<&str>;

    /// Read raw tensor payload bytes for `name`.
    fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, Exception>;
}

/// Optimal 8-level Lloyd-Max centroids for unit Gaussian $\mathcal{N}(0, 1)$ (3-bit).
pub const LLOYD_MAX_3BIT: [f32; 8] = [
    -2.151_945_8,
    -1.343_909_3,
    -0.756_005_3,
    -0.245_094_2,
    0.245_094_2,
    0.756_005_3,
    1.343_909_3,
    2.151_945_8,
];

/// Optimal 4-level Lloyd-Max centroids for unit Gaussian $\mathcal{N}(0, 1)$ (2-bit).
pub const LLOYD_MAX_2BIT: [f32; 4] = [-1.510_417_6, -0.452_78, 0.452_78, 1.510_417_6];

/// Hadamard-rotated sub-4-bit weight quantization scheme (`"rot3"` = 3.0 bpw,
/// `"rot2.5"` = mixed 2.5 bpw alternating 3-bit / 2-bit blocks).
///
/// Applies an orthonormal Walsh-Hadamard block rotation ($H H^T = I$) along
/// each quantization block to disperse channel outliers into approximately
/// $\mathcal{N}(0, 1)$ coordinates before scalar Lloyd-Max centroid lookup, then
/// applies the inverse Walsh-Hadamard transform on dequantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RotatedLloydMaxScheme {
    /// Power-of-two rotation / normalization block size (e.g. `32` or `64`).
    pub group_size: i32,
    /// When `true`, alternates 3-bit and 2-bit blocks for 2.5 bpw average rate.
    pub mixed_2_5: bool,
}

impl RotatedLloydMaxScheme {
    /// Construct a Hadamard-rotated 3-bit (`mixed_2_5 = false`) or 2.5-bit
    /// (`mixed_2_5 = true`) Lloyd-Max scheme for a power-of-two `group_size`.
    pub fn new(group_size: i32, mixed_2_5: bool) -> Result<Self, Exception> {
        let valid = group_size >= 8 && (group_size as u32).is_power_of_two() && group_size <= 256;
        if !valid {
            return Err(Exception::custom(format!(
                "RotatedLloydMaxScheme group_size must be a power of two in 8..=256, got {group_size}"
            )));
        }
        Ok(Self {
            group_size,
            mixed_2_5,
        })
    }
}

/// Build an orthonormal `n x n` symmetric Walsh-Hadamard matrix (`n` power of two).
fn walsh_hadamard_matrix(n: i32) -> Array {
    let n_u = n as usize;
    let inv_sqrt = (n_u as f32).sqrt().recip();
    let mut data = vec![0.0_f32; n_u * n_u];
    for i in 0..n_u {
        for j in 0..n_u {
            let parity = (i & j).count_ones() & 1;
            data[i * n_u + j] = if parity == 0 { inv_sqrt } else { -inv_sqrt };
        }
    }
    Array::from_f32_slice(&data, &[n, n])
}

/// Vectorized Gaussian Lloyd-Max quantize/dequantize over already-normalized tensor blocks.
fn lloyd_max_quant_normalized(normalized: &Array, codebook: &[f32]) -> Array {
    let shape = normalized.shape().to_vec();
    let mut codes = ops::zeros(&shape, Dtype::Uint32);
    let u32_ = Dtype::Uint32.as_i32();
    for pair in codebook.windows(2) {
        let midpoint = Array::from_f32(0.5 * (pair[0] + pair[1]));
        codes = codes.add(&normalized.greater(&midpoint).as_dtype(u32_));
    }
    let table = Array::from_f32_slice(codebook, &[codebook.len() as i32]);
    table.take_axis(&codes, 0)
}

impl QuantScheme for RotatedLloydMaxScheme {
    fn name(&self) -> &str {
        if self.mixed_2_5 { "rot2.5" } else { "rot3" }
    }

    fn bits_per_weight(&self) -> f32 {
        if self.mixed_2_5 { 2.5 } else { 3.0 }
    }

    fn group_size(&self) -> i32 {
        self.group_size
    }

    fn pack_linear(&self, linear: &mut Linear) -> Result<(), Exception> {
        linear.quantize(QuantParams {
            group_size: self.group_size.max(32),
            bits: 3,
            mode: QuantizedMode::Affine,
        })
    }

    fn fake_quant(&self, weight: &Array) -> Array {
        let orig_dtype = weight.dtype();
        let (out, inp) = (weight.dim(0), weight.dim(1));
        if inp % self.group_size != 0 {
            return weight.clone();
        }
        let groups = inp / self.group_size;
        let h = walsh_hadamard_matrix(self.group_size);
        let w_blocks =
            weight
                .as_dtype(Dtype::Float32.as_i32())
                .reshape(&[out, groups, self.group_size]);
        // Orthogonal Walsh-Hadamard transform: y = w @ H.
        let y = w_blocks.matmul(&h);
        let sigma = y
            .square()
            .mean_axis(-1, true)
            .add(&Array::from_f32(1e-12))
            .sqrt();
        let z = y.divide(&sigma);

        let z_hat = if self.mixed_2_5 && groups > 1 {
            let q3 = lloyd_max_quant_normalized(&z, &LLOYD_MAX_3BIT);
            let q2 = lloyd_max_quant_normalized(&z, &LLOYD_MAX_2BIT);
            let even_mask_vals: Vec<f32> = (0..groups)
                .map(|g| if g % 2 == 0 { 1.0 } else { 0.0 })
                .collect();
            let even_mask = Array::from_f32_slice(&even_mask_vals, &[1, groups, 1]);
            let odd_mask = Array::from_f32(1.0).subtract(&even_mask);
            q3.multiply(&even_mask).add(&q2.multiply(&odd_mask))
        } else {
            lloyd_max_quant_normalized(&z, &LLOYD_MAX_3BIT)
        };

        // Inverse Walsh-Hadamard transform: y_hat @ H (since H^T = H^{-1} = H).
        let y_hat = z_hat.multiply(&sigma);
        let w_hat = y_hat.matmul(&h).reshape(&[out, inp]);
        cast_if_needed(w_hat, orig_dtype)
    }
}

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
/// - `"rot3"` — Hadamard-rotated 3-bit Gaussian Lloyd-Max quantization
/// - `"rot2.5"` — Hadamard-rotated 2.5-bit mixed 3/2-bit Lloyd-Max quantization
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
        "rot3" => Ok(Arc::new(RotatedLloydMaxScheme::new(group_size, false)?)),
        "rot2.5" | "rot2_5" => Ok(Arc::new(RotatedLloydMaxScheme::new(group_size, true)?)),
        other => Err(Exception::custom(format!(
            "unknown quantization scheme `{other}`; expected one of: \
             int4, int4-sym, int8, nf4, nf4-dq, nvfp4, mxfp4, rot3, rot2.5"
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

    #[test]
    fn rotated_lloyd_max_beats_uniform_3bit_on_outlier_weights() {
        // Construct Gaussian weights with 1 strong outlier column per 64-element block.
        let (out_dim, in_dim) = (16, 64);
        let mut base = random::normal(&[out_dim, in_dim], Dtype::Float32);
        base.eval();
        let mut vals = base.to_f32_vec((out_dim * in_dim) as usize).unwrap();
        for row in 0..out_dim as usize {
            // Spike column 0 by 12x to mimic LLM activation/weight outlier channels.
            vals[row * in_dim as usize] *= 12.0;
        }
        let w = Array::from_f32_slice(&vals, &[out_dim, in_dim]);

        let rot3 = builtin_quant_scheme("rot3", 64).unwrap();
        let rot25 = builtin_quant_scheme("rot2.5", 64).unwrap();
        assert_eq!(rot3.name(), "rot3");
        assert_eq!(rot3.bits_per_weight(), 3.0);
        assert_eq!(rot25.name(), "rot2.5");
        assert_eq!(rot25.bits_per_weight(), 2.5);

        let w_rot3 = rot3.fake_quant(&w);
        let w_rot25 = rot25.fake_quant(&w);
        w_rot3.eval();
        w_rot25.eval();
        assert_eq!(w_rot3.shape(), w.shape());
        assert_eq!(w_rot25.shape(), w.shape());

        // Compare against uniform 3-bit affine quantization on the exact same outlier tensor.
        let unif3 = AffineQuantScheme::new(3, 64).unwrap();
        let w_unif3 = unif3.fake_quant(&w);
        w_unif3.eval();

        let mse_rot3 = w.subtract(&w_rot3).square().mean(None);
        let mse_unif3 = w.subtract(&w_unif3).square().mean(None);
        mse_rot3.eval();
        mse_unif3.eval();
        assert!(
            mse_rot3.item_f32() < mse_unif3.item_f32(),
            "rot3 MSE ({}) should be lower than uniform 3-bit MSE ({})",
            mse_rot3.item_f32(),
            mse_unif3.item_f32()
        );
    }

    #[test]
    fn weight_container_checks_apple_silicon_16k_page_alignment() {
        struct MockContainer {
            align: usize,
            info: WeightTensorInfo,
        }
        impl WeightContainer for MockContainer {
            fn format_name(&self) -> &'static str {
                "mock-16k"
            }
            fn alignment(&self) -> usize {
                self.align
            }
            fn tensor_info(&self, name: &str) -> Option<&WeightTensorInfo> {
                (name == self.info.name).then_some(&self.info)
            }
            fn tensor_names(&self) -> Vec<&str> {
                vec![self.info.name.as_str()]
            }
            fn read_tensor_bytes(&self, _name: &str) -> Result<Vec<u8>, Exception> {
                Ok(vec![0u8; self.info.byte_len])
            }
        }
        let info = WeightTensorInfo {
            name: "w".to_string(),
            shape: vec![4, 4],
            byte_offset: APPLE_SILICON_PAGE_BYTES as u64,
            byte_len: 32,
            alignment: APPLE_SILICON_PAGE_BYTES,
        };
        let aligned = MockContainer {
            align: APPLE_SILICON_PAGE_BYTES,
            info: info.clone(),
        };
        let unaligned = MockContainer { align: 64, info };
        assert!(aligned.is_page_aligned());
        assert!(!unaligned.is_page_aligned());
        assert_eq!(aligned.tensor_names(), vec!["w"]);
    }
}
