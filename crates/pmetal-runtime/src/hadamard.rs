//! Fused Metal 3.1 Fast Walsh-Hadamard Transform (FWHT) and block-diagonal
//! random Hadamard rotations for outlier smoothing before low-bit quantization.
//!
//! Because `H` is symmetric and orthogonal (`H^2 = I`), a block-diagonal
//! Hadamard transform `H_B` preserves vector norms and matrix products
//! `(W @ R^T) @ (x @ R^T)^T = W @ x^T` while spreading extreme channel outliers
//! evenly across each block of `B ∈ {32, 64, 128}` elements.

use crate::InlineArray;
use crate::compat::Dtype;
use crate::error::{RuntimeError, RuntimeResult};
use crate::{MetalKernel, TemplateArg};
use std::sync::OnceLock;

const HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

const FWHT_SOURCE: &str = r#"
    threadgroup float tg[128];
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint Rows = uint(x_shape[0]);
    if (row >= Rows || tid >= uint(B)) {
        return;
    }

    ulong base = ulong(row) * ulong(B);
    float val = static_cast<float>(x[base + ulong(tid)]);

    // First 5 butterfly stages (strides 1, 2, 4, 8, 16) execute purely in
    // 32-lane SIMD registers via `simd_shuffle_xor`.
    for (uint s = 1u; s < min(uint(B), 32u); s <<= 1u) {
        float partner = simd_shuffle_xor(val, ushort(s));
        val = ((tid & s) != 0u) ? (partner - val) : (val + partner);
    }

    // Stages 32 and 64 cross SIMD groups via threadgroup SRAM.
    for (uint s = 32u; s < uint(B); s <<= 1u) {
        tg[tid] = val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float partner = tg[tid ^ s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        val = ((tid & s) != 0u) ? (partner - val) : (val + partner);
    }

    float inv_sqrt_b = rsqrt(static_cast<float>(B));
    out[base + ulong(tid)] = static_cast<T>(val * inv_sqrt_b);
"#;

fn fwht_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new("pmetal_fwht", &["x"], &["out"], FWHT_SOURCE, HEADER)
            .expect("pmetal_fwht kernel source has no NUL byte")
    })
}

/// Apply the normalized block-diagonal Walsh-Hadamard transform along the last
/// axis of `x` (`block_size ∈ {32, 64, 128}`).
///
/// Orthogonal & self-inverse (`hadamard_transform(&hadamard_transform(x, b)?, b)? ≈ x`).
pub fn hadamard_transform(x: &InlineArray, block_size: i32) -> RuntimeResult<InlineArray> {
    if !matches!(block_size, 32 | 64 | 128) {
        return Err(RuntimeError::CxxException(format!(
            "hadamard_transform block_size must be 32, 64, or 128, got {block_size}"
        )));
    }
    if x.ndim() < 1 {
        return Err(RuntimeError::CxxException(
            "hadamard_transform requires ndim >= 1".to_string(),
        ));
    }
    let last = x.dim(-1);
    if last <= 0 || last % block_size != 0 {
        return Err(RuntimeError::CxxException(format!(
            "hadamard_transform last dim ({last}) must be a positive multiple of block_size ({block_size})"
        )));
    }

    if x.is_tracer() {
        return Err(RuntimeError::CxxException(
            "hadamard_transform Metal kernel does not support autograd tracers".to_string(),
        ));
    }
    let dtype = x.dtype();
    if !matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
        return Err(RuntimeError::CxxException(format!(
            "hadamard_transform requires a floating-point dtype, got {dtype:?}"
        )));
    }
    let orig_shape = x.shape().to_vec();
    let total_elems: usize = orig_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
        .ok_or_else(|| {
            RuntimeError::CxxException("hadamard_transform element count overflow".to_string())
        })?;
    if total_elems == 0 {
        return Ok(InlineArray::zeros(&orig_shape, dtype.as_i32()));
    }
    let n_blocks = i32::try_from(total_elems / (block_size as usize)).map_err(|_| {
        RuntimeError::CxxException("hadamard_transform block count overflow".to_string())
    })?;
    let grid_x = block_size.checked_mul(n_blocks).ok_or_else(|| {
        RuntimeError::CxxException("hadamard_transform grid dimension overflow".to_string())
    })?;

    let flat = x.reshape(&[n_blocks, block_size]);
    let mut outputs = fwht_kernel().call(
        &[&flat],
        &[(&[n_blocks, block_size], dtype)],
        [grid_x, 1, 1],
        [block_size, 1, 1],
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("B", TemplateArg::Int(block_size)),
        ],
    )?;
    let out = outputs.pop().ok_or_else(|| {
        RuntimeError::CxxException("hadamard_transform missing output".to_string())
    })?;
    Ok(out.reshape(&orig_shape))
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn rademacher_signs(len: usize, seed: u64, dtype: Dtype) -> InlineArray {
    let vals: Vec<f32> = (0..len)
        .map(|i| {
            let h = splitmix64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            if (h & 1) == 0 { 1.0 } else { -1.0 }
        })
        .collect();
    let arr = InlineArray::from_slice(&vals, &[len as i32]);
    if dtype == Dtype::Float32 {
        arr
    } else {
        arr.as_dtype(dtype.as_i32())
    }
}

/// Apply a deterministic orthogonal randomized Hadamard rotation `H_B @ diag(s)`
/// along the last axis of `x` (`y = hadamard_transform(x * s, block_size)`).
pub fn random_hadamard_rotate(
    x: &InlineArray,
    block_size: i32,
    seed: u64,
) -> RuntimeResult<InlineArray> {
    let last = x.dim(-1).max(0) as usize;
    let signs = rademacher_signs(last, seed, x.dtype());
    let signed = x.multiply(&signs);
    hadamard_transform(&signed, block_size)
}

/// Invert [`random_hadamard_rotate`] using `diag(s) @ H_B`:
/// `random_hadamard_unrotate(random_hadamard_rotate(x, b, seed), b, seed) ≈ x`.
pub fn random_hadamard_unrotate(
    x: &InlineArray,
    block_size: i32,
    seed: u64,
) -> RuntimeResult<InlineArray> {
    let last = x.dim(-1).max(0) as usize;
    let signs = rademacher_signs(last, seed, x.dtype());
    let transformed = hadamard_transform(x, block_size)?;
    Ok(transformed.multiply(&signs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_is_orthogonal_involution_for_32_64_128() {
        for block_size in [32, 64, 128] {
            let cols = block_size * 2;
            let rows = 5;
            let data: Vec<f32> = (0..(rows * cols) as usize)
                .map(|i| ((i as f32 * 0.37).sin()) * 3.0)
                .collect();
            let x = InlineArray::from_slice(&data, &[rows, cols]);

            let h = hadamard_transform(&x, block_size).unwrap();
            let hh = hadamard_transform(&h, block_size).unwrap();
            let diff = hh.subtract(&x).abs().max_axis(0, false).max_axis(0, false);
            let norm_in = x.square().sum_all();
            let norm_h = h.square().sum_all();
            diff.eval();
            norm_in.eval();
            norm_h.eval();

            assert!(
                diff.item::<f32>() < 1e-4,
                "involution error too high for block_size={block_size}"
            );
            assert!(
                (norm_in.item::<f32>() - norm_h.item::<f32>()).abs() < 1e-2,
                "norm not preserved for block_size={block_size}"
            );
        }
    }

    #[test]
    fn random_hadamard_rotate_unrotate_roundtrip_and_outlier_smoothing() {
        // Construct a [16, 128] matrix with bipolar channel outliers (+80 and -80)
        // in each group of 64 alongside small entries (~0.2). Plain per-group
        // affine 4-bit quantization stretches the group scale across [-80, +80],
        // whereas orthogonal Hadamard rotation spreads energy evenly and slashes RMSE.
        let (rows, cols) = (16usize, 128usize);
        let mut data = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                data[r * cols + c] = if c % 64 == 5 {
                    80.0
                } else if c % 64 == 17 {
                    -80.0
                } else {
                    ((r * cols + c) as f32 * 0.29).sin() * 0.2
                };
            }
        }
        let w = InlineArray::from_slice(&data, &[rows as i32, cols as i32]);
        let seed = 0x5EED_CAFE_1234_5678u64;
        let block_size = 64;

        let rotated = random_hadamard_rotate(&w, block_size, seed).unwrap();
        let unrotated = random_hadamard_unrotate(&rotated, block_size, seed).unwrap();
        let rt_err = unrotated
            .subtract(&w)
            .abs()
            .max_axis(0, false)
            .max_axis(0, false);
        rt_err.eval();
        assert!(rt_err.item::<f32>() < 1e-4);

        // Quantize-dequantize at 4-bit and 2-bit: Hadamard rotation should reduce RMSE.
        let (p_plain, s_plain, b_plain) = w.quantize_weights(64, 4);
        let recon_plain = p_plain.dequantize(&s_plain, &b_plain, 64, 4);
        let rmse_plain = recon_plain.subtract(&w).square().mean_all().sqrt();

        let (p_rot, s_rot, b_rot) = rotated.quantize_weights(64, 4);
        let deq_rot = p_rot.dequantize(&s_rot, &b_rot, 64, 4);
        let recon_rot = random_hadamard_unrotate(&deq_rot, block_size, seed).unwrap();
        let rmse_rot = recon_rot.subtract(&w).square().mean_all().sqrt();

        rmse_plain.eval();
        rmse_rot.eval();
        let rp = rmse_plain.item::<f32>();
        let rr = rmse_rot.item::<f32>();
        assert!(
            rr < rp,
            "expected random Hadamard rotation to reduce 4-bit outlier RMSE: plain={rp}, rot={rr}"
        );
    }

    #[test]
    fn hadamard_handles_empty_rows_and_rejects_scalar_or_int() {
        let empty = InlineArray::zeros(&[0, 64], Dtype::Float32.as_i32());
        let out_empty = hadamard_transform(&empty, 64).unwrap();
        assert_eq!(out_empty.shape(), &[0, 64]);

        let scalar = InlineArray::from_f32(1.0);
        assert!(hadamard_transform(&scalar, 32).is_err());

        let ints = InlineArray::from_i32_slice_shaped(&[1; 32], &[1, 32]);
        assert!(hadamard_transform(&ints, 32).is_err());
    }
}
