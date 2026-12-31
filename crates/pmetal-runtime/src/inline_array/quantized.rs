#![allow(unsafe_code)]

//! Quantization primitives on [`InlineArray`].
//!
//! - `quantize_weights` / `dequantize`: per-group int4 / int8 quantization.
//! - `quantized_matmul` / `gather_qmm`: dense and MoE-routed quantized matmul.

use std::mem::MaybeUninit;

use super::InlineArray;
use super::RawBuf;
use super::ffi::*;

/// Quantized matmul/quantize mode understood by MLX.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum QuantizedMode {
    Affine = 0,
    Mxfp8 = 1,
    Mxfp4 = 2,
    Nvfp4 = 3,
    /// Blockwise FP8 (`[128, 128]` tiles, float scales) for `quantized_matmul` /
    /// `gather_qmm`; requires MLX >= 0.34.0.
    Fp8 = 4,
}

/// Numeric version (`100000 * major + 1000 * minor + patch`) of the linked MLX library.
pub fn mlx_version_numeric() -> i32 {
    // SAFETY: pure constant getter returning the compiled `MLX_VERSION_NUMERIC`.
    unsafe { pmetal_runtime_mlx_version_numeric() }
}

/// Whether the linked MLX library supports blockwise FP8 (`QuantizedMode::Fp8`,
/// introduced in MLX v0.34.0).
pub fn supports_fp8_quantization() -> bool {
    mlx_version_numeric() >= 34_000
}

impl QuantizedMode {
    #[inline]
    pub(crate) fn as_i32(self) -> i32 {
        self as i32
    }

    /// The spelling a checkpoint's `quantization` block uses, as accepted by
    /// `mx.quantize(..., mode=)`. Unknown names return `None` so a caller can
    /// reject the file rather than silently decode it as affine.
    pub fn from_config_name(name: &str) -> Option<Self> {
        match name {
            "affine" => Some(Self::Affine),
            "mxfp8" => Some(Self::Mxfp8),
            "mxfp4" => Some(Self::Mxfp4),
            "nvfp4" => Some(Self::Nvfp4),
            "fp8" => Some(Self::Fp8),
            _ => None,
        }
    }
}

impl InlineArray {
    // ── Dequantize ──────────────────────────────────────────────────────

    /// Dequantize packed integer weights using per-group scales and biases.
    pub fn dequantize(&self, scales: &Self, biases: &Self, group_size: i32, bits: i32) -> Self {
        self.dequantize_mode(
            scales,
            Some(biases),
            group_size,
            bits,
            QuantizedMode::Affine,
        )
    }

    /// Dequantize in a specific MLX quantization mode.
    ///
    /// `biases` is optional because only affine mode has them: mxfp4, nvfp4
    /// and mxfp8 store a scale per group and nothing else. Passing a bias array
    /// for one of those is an error rather than a no-op, so the `Option` is
    /// load-bearing.
    #[inline]
    pub fn dequantize_mode(
        &self,
        scales: &Self,
        biases: Option<&Self>,
        group_size: i32,
        bits: i32,
        mode: QuantizedMode,
    ) -> Self {
        self.dequantize_two_level(scales, biases, None, group_size, bits, mode)
    }

    /// Dequantize with MLX's nvfp4 `global_scale`.
    ///
    /// ⚠️ MLX's convention: `global_scale` is the tensor's amax, and the kernel
    /// multiplies by `global_scale / (448 × 6)`. NVIDIA ModelOpt's
    /// `weight_scale_2` is that quotient already, so it goes in multiplied by
    /// 2688 or every weight comes out 2688 times too small. The native engines
    /// avoid the question by scaling the product instead: see `tensor_scale`
    /// on `LayerWeight::Quantized`.
    #[inline]
    pub fn dequantize_two_level(
        &self,
        scales: &Self,
        biases: Option<&Self>,
        global_scale: Option<&Self>,
        group_size: i32,
        bits: i32,
        mode: QuantizedMode,
    ) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        let b_ptr = biases
            .map(|b| &b.raw as *const RawBuf)
            .unwrap_or(std::ptr::null());
        let g_ptr = global_scale
            .map(|g| &g.raw as *const RawBuf)
            .unwrap_or(std::ptr::null());
        unsafe {
            mlx_inline_dequantize(
                dst.as_mut_ptr(),
                &self.raw,
                &scales.raw,
                b_ptr,
                group_size,
                bits,
                mode.as_i32(),
                g_ptr,
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    // ── Quantized matmul ──────────────────────────────────────────────────

    /// Quantized matmul: `x @ dequantize(w, scales, biases)`.
    #[inline]
    pub fn quantized_matmul(
        &self,
        w: &Self,
        scales: &Self,
        biases: Option<&Self>,
        transpose: bool,
        group_size: i32,
        bits: i32,
    ) -> Self {
        self.quantized_matmul_mode(
            w,
            scales,
            biases,
            transpose,
            group_size,
            bits,
            QuantizedMode::Affine,
        )
    }

    /// Quantized matmul in a specific MLX quantization mode.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn quantized_matmul_mode(
        &self,
        w: &Self,
        scales: &Self,
        biases: Option<&Self>,
        transpose: bool,
        group_size: i32,
        bits: i32,
        mode: QuantizedMode,
    ) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        let b_ptr = biases
            .map(|b| &b.raw as *const RawBuf)
            .unwrap_or(std::ptr::null());
        unsafe {
            mlx_inline_quantized_matmul(
                dst.as_mut_ptr(),
                &self.raw,
                &w.raw,
                &scales.raw,
                b_ptr,
                transpose,
                group_size,
                bits,
                mode.as_i32(),
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Gather quantized matmul (MoE expert routing).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmm(
        &self,
        w: &Self,
        scales: &Self,
        biases: Option<&Self>,
        lhs_indices: Option<&Self>,
        rhs_indices: Option<&Self>,
        transpose: bool,
        group_size: i32,
        bits: i32,
        sorted: bool,
    ) -> Self {
        self.gather_qmm_mode(
            w,
            scales,
            biases,
            lhs_indices,
            rhs_indices,
            transpose,
            group_size,
            bits,
            sorted,
            QuantizedMode::Affine,
        )
    }

    /// Gather quantized matmul in a specific MLX quantization mode.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmm_mode(
        &self,
        w: &Self,
        scales: &Self,
        biases: Option<&Self>,
        lhs_indices: Option<&Self>,
        rhs_indices: Option<&Self>,
        transpose: bool,
        group_size: i32,
        bits: i32,
        sorted: bool,
        mode: QuantizedMode,
    ) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        let b_ptr = biases
            .map(|b| &b.raw as *const RawBuf)
            .unwrap_or(std::ptr::null());
        let l_ptr = lhs_indices
            .map(|l| &l.raw as *const RawBuf)
            .unwrap_or(std::ptr::null());
        let r_ptr = rhs_indices
            .map(|r| &r.raw as *const RawBuf)
            .unwrap_or(std::ptr::null());
        unsafe {
            mlx_inline_gather_qmm(
                dst.as_mut_ptr(),
                &self.raw,
                &w.raw,
                &scales.raw,
                b_ptr,
                l_ptr,
                r_ptr,
                transpose,
                group_size,
                bits,
                sorted,
                mode.as_i32(),
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    // ── Quantize ──────────────────────────────────────────────────────

    /// Quantize: returns (packed_weights, scales, biases).
    pub fn quantize_weights(&self, group_size: i32, bits: i32) -> (Self, Self, Self) {
        let mut w = MaybeUninit::<RawBuf>::uninit();
        let mut s = MaybeUninit::<RawBuf>::uninit();
        let mut b = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_quantize(
                w.as_mut_ptr(),
                s.as_mut_ptr(),
                b.as_mut_ptr(),
                &self.raw,
                group_size,
                bits,
            );
            (
                Self {
                    raw: w.assume_init(),
                },
                Self {
                    raw: s.assume_init(),
                },
                Self {
                    raw: b.assume_init(),
                },
            )
        }
    }

    /// Quantize in an MLX floating-point quantization mode such as mxfp8.
    ///
    /// These modes do not have affine biases, so the return value is only
    /// `(packed_weights, scales)`.
    pub fn quantize_weights_mode(
        &self,
        group_size: i32,
        bits: i32,
        mode: QuantizedMode,
    ) -> (Self, Self) {
        let mut w = MaybeUninit::<RawBuf>::uninit();
        let mut s = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_quantize_mode(
                w.as_mut_ptr(),
                s.as_mut_ptr(),
                &self.raw,
                group_size,
                bits,
                mode.as_i32(),
            );
            (
                Self {
                    raw: w.assume_init(),
                },
                Self {
                    raw: s.assume_init(),
                },
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype;

    /// Pins MLX's convention for the nvfp4 global scale: the kernel multiplies
    /// by `global_scale / (448 × 6)`, so it is the tensor's amax and NVIDIA's
    /// `weight_scale_2` is that divided by 2688.
    ///
    /// ⚠️ An earlier version of this test only checked that the scale changed
    /// the answer. Treating `weight_scale_2` as MLX's global scale passes that
    /// check and leaves every weight 2688 times too small, which is the bug
    /// this exists to catch.
    #[test]
    fn the_nvfp4_global_scale_is_divided_by_2688() {
        let rows = 4;
        let cols = 64;
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 17) as f32 - 8.0) / 8.0)
            .collect();
        let w = InlineArray::from_f32_slice(&values, &[rows, cols]);

        let (packed, scales) = w.quantize_weights_mode(16, 4, QuantizedMode::Nvfp4);
        crate::check_unobserved_error().expect("nvfp4 quantize");

        let plain = packed.dequantize_two_level(&scales, None, None, 16, 4, QuantizedMode::Nvfp4);
        crate::check_unobserved_error().expect("dequantize without a global scale");

        // What ModelOpt would store as `weight_scale_2`.
        let weight_scale_2 = 0.37f32;
        let global =
            InlineArray::from_f32_slice(&[weight_scale_2 * 448.0 * 6.0], &[1]).as_dtype(dtype::F32);
        let scaled =
            packed.dequantize_two_level(&scales, None, Some(&global), 16, 4, QuantizedMode::Nvfp4);
        crate::check_unobserved_error().expect("dequantize with a global scale");

        let n = (rows * cols) as usize;
        let mut plain = plain;
        let mut scaled = scaled;
        let a = plain.to_f32_vec(n).expect("read plain");
        let b = scaled.to_f32_vec(n).expect("read scaled");

        // Relative to one bfloat16 ulp, the dtype fp-mode `dequantize` returns.
        // A wrong convention is off by 2688x, not by a rounding step.
        let worst = a
            .iter()
            .zip(b.iter())
            .map(|(p, q)| (p * weight_scale_2 - q).abs() / (q.abs() + f32::EPSILON))
            .fold(0.0f32, f32::max);
        assert!(
            worst <= 2f32.powi(-8),
            "dequantize(global = s × 2688) should equal dequantize() × s: worst relative error {worst}"
        );
    }

    #[test]
    fn fp8_mode_parses_and_respects_linked_mlx_version() {
        assert_eq!(
            QuantizedMode::from_config_name("fp8"),
            Some(QuantizedMode::Fp8)
        );
        let values: Vec<f32> = (0..128 * 128)
            .map(|i| ((i % 31) as f32 - 15.0) / 16.0)
            .collect();
        let w = InlineArray::from_f32_slice(&values, &[128, 128]);
        if supports_fp8_quantization() {
            assert!(mlx_version_numeric() >= 34_000);
            let x_vals: Vec<f32> = (0..4 * 128)
                .map(|i| ((i % 19) as f32 - 9.0) / 16.0)
                .collect();
            let x = InlineArray::from_f32_slice(&x_vals, &[4, 128]);
            let w_fp8 = w.to_fp8();
            let w_packed = w_fp8.view(dtype::U32);
            let scales = InlineArray::from_f32_slice(&[0.5], &[1, 1]);
            let mut got =
                x.quantized_matmul_mode(&w_packed, &scales, None, true, 128, 8, QuantizedMode::Fp8);
            crate::check_unobserved_error().expect("fp8 quantized_matmul on MLX >= 0.34.0");
            assert_eq!(got.shape(), &[4, 128]);

            let mut want = x.matmul(&w_fp8.from_fp8(dtype::F32).multiply(&scales).t());
            crate::check_unobserved_error().expect("fp8 reference matmul");
            let a = got.to_f32_vec(4 * 128).expect("read fp8 qmm output");
            let b = want.to_f32_vec(4 * 128).expect("read fp8 ref output");
            let worst = a
                .iter()
                .zip(b.iter())
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst < 1e-2,
                "fp8 quantized_matmul mismatch vs reference: max|diff| = {worst}"
            );
        } else {
            let err = crate::expect_runtime_errors(|| {
                let _ = w.quantize_weights_mode(128, 8, QuantizedMode::Fp8);
                crate::check_unobserved_error()
            })
            .expect_err("MLX < 0.34.0 should reject QuantizedMode::Fp8");
            assert!(
                err.to_string().contains("0.34"),
                "expected version message, got {err}"
            );
        }
    }
}
