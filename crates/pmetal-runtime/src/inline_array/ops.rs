#![allow(unsafe_code)]

//! Binary, unary, and element-wise math on [`InlineArray`].
//!
//! Includes all `binop!` / `unop!` macro expansions plus a grab-bag of
//! simple element-wise / scalar methods that don't naturally belong in the
//! fast, gather, or shape modules: softmax, norm_l2, FFT, leaky_relu,
//! aliases (`eq`/`ne`/`gt`/`lt`), layout queries (`size`/`nbytes`/`id`).

use std::mem::MaybeUninit;

use super::dtype::{AsDtype, IntoDtype};
use super::ffi::*;
use super::{InlineArray, RawBuf, binop, unop};

impl InlineArray {
    // ── Binary ops (macros) ──────────────────────────────────────────────

    binop!(matmul, mlx_inline_matmul);
    binop!(add, mlx_inline_add);
    binop!(multiply, mlx_inline_multiply);
    binop!(subtract, mlx_inline_subtract);
    binop!(divide, mlx_inline_divide);
    binop!(maximum, mlx_inline_maximum);
    binop!(minimum, mlx_inline_minimum);
    binop!(pow, mlx_inline_pow);
    binop!(equal, mlx_inline_equal);
    binop!(not_equal, mlx_inline_not_equal);
    binop!(greater, mlx_inline_greater);
    binop!(less, mlx_inline_less);
    binop!(greater_equal, mlx_inline_greater_equal);
    binop!(less_equal, mlx_inline_less_equal);

    // ── Unary ops (macros) ───────────────────────────────────────────────

    unop!(negative, mlx_inline_negative);
    unop!(exp, mlx_inline_exp);
    unop!(sigmoid, mlx_inline_sigmoid);
    unop!(silu, mlx_inline_silu);
    unop!(sqrt, mlx_inline_sqrt);
    unop!(t, mlx_inline_transpose);
    unop!(softplus, mlx_inline_softplus);
    unop!(log, mlx_inline_log);
    unop!(sign, mlx_inline_sign);
    unop!(reciprocal, mlx_inline_reciprocal);
    unop!(sin, mlx_inline_sin);
    unop!(cos, mlx_inline_cos);
    unop!(rsqrt, mlx_inline_rsqrt);
    unop!(zeros_like, mlx_inline_zeros_like);
    unop!(ones_like, mlx_inline_ones_like);
    unop!(square, mlx_inline_square);
    unop!(relu, mlx_inline_relu);
    // The three GELUs (exact erf, tanh approximation, sigmoid approximation),
    // named as in MLX's `nn` module. Evaluated in f32.
    unop!(gelu, mlx_inline_gelu);
    unop!(gelu_approx, mlx_inline_gelu_tanh);
    unop!(gelu_fast_approx, mlx_inline_gelu_fast_approx);
    unop!(erf, mlx_inline_erf);
    unop!(stop_gradient, mlx_inline_stop_gradient);
    // MLX's primitives: the input dtype is kept (bf16 stays bf16), values
    // past the i32 range and NaN/inf come through exactly, `round` breaks
    // ties to even, and `log1p`/`tanh` stay accurate for tiny arguments.
    unop!(floor, mlx_inline_floor);
    unop!(ceil, mlx_inline_ceil);
    unop!(round, mlx_inline_round);
    unop!(tanh, mlx_inline_tanh);
    unop!(log1p, mlx_inline_log1p);
    unop!(isnan, mlx_inline_isnan);
    unop!(isinf, mlx_inline_isinf);
    unop!(logical_not, mlx_inline_logical_not);
    binop!(logaddexp, mlx_inline_logaddexp);
    binop!(logical_and, mlx_inline_logical_and);
    binop!(logical_or, mlx_inline_logical_or);

    // ── Softmax / norm / reshape / sum_axis ──────────────────────────────

    pub fn norm_l2(&self, axis: i32, keepdims: bool) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_norm_l2(dst.as_mut_ptr(), &self.raw, axis, keepdims);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    pub fn softmax(&self, axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_softmax(dst.as_mut_ptr(), &self.raw, axis);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    pub fn softmax_precise(&self, axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_softmax_precise(dst.as_mut_ptr(), &self.raw, axis);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    pub fn reshape(&self, shape: &[i32]) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_reshape(
                dst.as_mut_ptr(),
                &self.raw,
                shape.as_ptr(),
                shape.len() as i32,
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    pub fn sum_axis(&self, axis: i32, keepdims: bool) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_sum_axis(dst.as_mut_ptr(), &self.raw, axis, keepdims);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Cast to `dtype`: a [`crate::compat::Dtype`] or its raw code.
    pub fn as_dtype(&self, dtype: impl IntoDtype) -> Self {
        let dtype = dtype.dtype_code();
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_astype(dst.as_mut_ptr(), &self.raw, dtype);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Reinterpret the same bytes as another dtype, like `numpy.ndarray.view`.
    ///
    /// No values are converted. The last axis rescales by the ratio of the
    /// two element sizes, so `[out, n]` `uint8` viewed as `uint32` is
    /// `[out, n / 4]`.
    pub fn view(&self, dtype: impl IntoDtype) -> Self {
        let dtype = dtype.dtype_code();
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_view(dst.as_mut_ptr(), &self.raw, dtype);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Convert a floating-point matrix to MLX's native E4M3 FP8 representation.
    ///
    /// MLX stores FP8 payloads in `uint8` arrays and expects callers to use
    /// `from_fp8` before arithmetic that does not consume FP8 directly.
    pub fn to_fp8(&self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_to_fp8(dst.as_mut_ptr(), &self.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Dequantize an MLX E4M3 FP8 payload into a floating-point dtype.
    pub fn from_fp8(&self, dtype: impl IntoDtype) -> Self {
        let dtype = dtype.dtype_code();
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_from_fp8(dst.as_mut_ptr(), &self.raw, dtype);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Cast to the MLX dtype of the Rust primitive type `T`.
    ///
    /// Uses the [`AsDtype`] sealed trait to map Rust types to MLX dtypes.
    #[inline]
    pub fn as_type<T: AsDtype>(&self) -> Self {
        self.as_dtype(T::DTYPE_ID)
    }

    // ── Misc element-wise aliases and layout queries ────────────────────

    pub fn power(&self, other: &Self) -> Self {
        self.pow(other)
    }

    /// Short comparison aliases (`eq`, `ne`, `gt`, `lt`, `ge`, `le`).
    pub fn eq(&self, other: &Self) -> Self {
        self.equal(other)
    }
    pub fn ne(&self, other: &Self) -> Self {
        self.not_equal(other)
    }
    pub fn gt(&self, other: &Self) -> Self {
        self.greater(other)
    }
    pub fn lt(&self, other: &Self) -> Self {
        self.less(other)
    }
    /// Swap two axes (negative ones count from the end), as `mx.swapaxes`.
    /// An axis out of range is an MLX error on the error channel, like any
    /// other op's, rather than a panic here.
    pub fn swap_axes(&self, a: i32, b: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_swapaxes(dst.as_mut_ptr(), &self.raw, a, b);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Total element count.
    pub fn size(&self) -> usize {
        unsafe { mlx_inline_size(&self.raw) }
    }

    /// Total byte count.
    pub fn nbytes(&self) -> usize {
        unsafe { mlx_inline_nbytes(&self.raw) }
    }

    /// Raw pointer to the array's `size()` elements, flat and row-major.
    ///
    /// Evaluates the array if needed and, if it is a strided view (transpose,
    /// inner-axis or stepped slice, broadcast), materializes it into a
    /// row-contiguous buffer in place first, so the pointer is always valid
    /// for a flat read of the logical array while `self` lives. Null for an
    /// empty array, or on failure (the error is on
    /// [`check_last_error`](crate::check_last_error)).
    pub fn data_ptr(&self) -> *const std::ffi::c_void {
        let mut ptr: *const std::ffi::c_void = std::ptr::null();
        unsafe { mlx_inline_data_ptr(&self.raw, &mut ptr) };
        ptr
    }

    /// [`data_ptr`](Self::data_ptr), returning the bridge error on failure.
    /// A success leaves the thread's error channel untouched, so an earlier
    /// op's unchecked error is still there for its own check.
    pub fn try_data_ptr(&self) -> crate::error::RuntimeResult<*const std::ffi::c_void> {
        crate::expect_runtime_errors(|| {
            let mut ptr: *const std::ffi::c_void = std::ptr::null();
            // SAFETY: `self.raw` is a live array handle; `ptr` is a valid out-pointer.
            if unsafe { mlx_inline_data_ptr(&self.raw, &mut ptr) } == 0 {
                Ok(ptr)
            } else {
                crate::error::check_last_error()?;
                Err(crate::error::RuntimeError::Unknown(
                    "data_ptr failed".into(),
                ))
            }
        })
    }

    /// Stable identity of the underlying MLX array desc.
    ///
    /// Returns `uintptr_t(array_desc_.get())` from MLX — unique per array
    /// over its lifetime, cheap, and — critically — valid on unevaluated
    /// (lazy) arrays. Use this as a change-detection handle for caches
    /// keyed on weight tensors; **do not** dereference it.
    #[inline]
    pub fn id(&self) -> usize {
        unsafe { mlx_inline_array_id(&self.raw) }
    }

    // ── FFT ──────────────────────────────────────────────────────────────

    pub fn rfft(&self, n_fft: i32, axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_rfft(dst.as_mut_ptr(), &self.raw, n_fft, axis);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Inverse real-valued FFT along `axis`. Pass `n_fft = -1` to infer from input.
    #[inline]
    pub fn irfft(&self, n_fft: i32, axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_irfft(dst.as_mut_ptr(), &self.raw, n_fft, axis);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    // ── Activations / trivial reshape ───────────────────────────────────

    pub fn leaky_relu(&self, neg_slope: f32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_leaky_relu(dst.as_mut_ptr(), &self.raw, neg_slope);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    // ── squeeze all ───────────────────────────────────────────────────────

    /// Remove all size-1 dimensions.
    #[inline]
    pub fn squeeze_all(&self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_squeeze_all(dst.as_mut_ptr(), &self.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }
}
