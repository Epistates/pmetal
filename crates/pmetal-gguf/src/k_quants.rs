//! K-quant block formats (Q2_K to Q8_K).
//!
//! The K-quants store 256 weights per block in sub-blocks of 16 or 32, each
//! with its own small integer scale (and, for Q2_K, Q4_K and Q5_K, minimum),
//! which are in turn scaled by one or two `f16` super-block factors.
//!
//! Layouts, as defined by the ggml reference (`ggml-common.h`):
//!
//! | Type | Bytes | Layout                                                        |
//! |------|-------|---------------------------------------------------------------|
//! | Q2_K | 84    | `scales[16]` (4-bit scale, 4-bit min), `qs[64]`, `d`, `dmin`   |
//! | Q3_K | 110   | `hmask[32]`, `qs[64]`, `scales[12]` (6-bit, packed), `d`       |
//! | Q4_K | 144   | `d`, `dmin`, `scales[12]` (6-bit scale + min, packed), `qs[128]` |
//! | Q5_K | 176   | `d`, `dmin`, `scales[12]`, `qh[32]`, `qs[128]`                 |
//! | Q6_K | 210   | `ql[128]`, `qh[64]`, `scales[16]` (i8), `d`                    |
//! | Q8_K | 292   | `d: f32`, `qs[256]` (i8), `bsums[16]` (i16)                    |

use crate::k_quant_quantize as kqq;

pub use crate::k_quant_dequant::{K_SCALE_SIZE, QK_K, get_scale_min_k4};
#[cfg(any(not(target_arch = "aarch64"), test))]
pub(crate) use crate::k_quant_dequant::{
    dequantize_block_q2_k, dequantize_block_q3_k, dequantize_block_q4_k, dequantize_block_q5_k,
    dequantize_block_q6_k, dequantize_block_q8_k,
};

// =============================================================================
// Quantization
// =============================================================================
//
// Each `quantize_*` below quantizes whole blocks of one row: `x` holds the
// values, `qw` (when present) the importance of the same columns, `out` the
// bytes. The block quantizers themselves live in the pure-`std`
// `k_quant_quantize` module; these wrappers give them the per-row signature
// of `quantize::quantize_tensor` (the K-quants do not use the row-wide
// `sigma2`).

/// Quantize to Q4_K.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn quantize_q4_k(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    kqq::quantize_q4_k(x, qw, out);
}

/// Quantize to Q5_K.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn quantize_q5_k(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    kqq::quantize_q5_k(x, qw, out);
}

/// Quantize to Q6_K.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn quantize_q6_k(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    kqq::quantize_q6_k(x, qw, out);
}

/// Quantize to Q8_K.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn quantize_q8_k(x: &[f32], _qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    kqq::quantize_q8_k(x, out);
}

/// Quantize to Q3_K.
pub(crate) fn quantize_q3_k(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    kqq::quantize_q3_k(x, qw, out);
}

/// Quantize to Q2_K.
pub(crate) fn quantize_q2_k(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    kqq::quantize_q2_k(x, qw, out);
}
