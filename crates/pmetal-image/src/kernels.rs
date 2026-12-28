//! Custom safe Metal kernels for `pmetal-image` (`AutoencoderKL` & DiT).
//!
//! Built on [`pmetal_runtime::inline_array::MetalKernel`] so there is zero
//! `unsafe` code in this crate.

use std::sync::OnceLock;

use pmetal_runtime::compat::{Array, Dtype, nn};
use pmetal_runtime::inline_array::{MetalKernel, TemplateArg};

use crate::error::{ImageError, Result};

const TG_SIZE: i32 = 256;

const GN_NHWC_HEADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
"#;

const GN_NHWC_PLAIN_SRC: &str = r#"
    constexpr uint TG = 256;
    uint gid = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    size_t B = size_t(x_shape[0]);
    size_t H = size_t(x_shape[1]);
    size_t W = size_t(x_shape[2]);
    size_t C = size_t(x_shape[3]);
    size_t spatial = H * W;
    size_t cpg = C / size_t(GROUPS);

    size_t b = size_t(gid) / size_t(GROUPS);
    size_t g = size_t(gid) % size_t(GROUPS);
    if (b >= B) return;

    size_t count = spatial * cpg;
    if (count == 0) return;
    size_t base_b = b * spatial * C + g * cpg;
    // Shifted two-pass centered variance eliminates catastrophic f32 cancellation
    // for high-mean inputs (e.g. mean >> std).
    float ref = static_cast<float>(x[base_b]);
    float sum = 0.0f;
    for (size_t i = tid; i < count; i += TG) {
        size_t s = i / cpg;
        size_t c = i - s * cpg;
        float v = static_cast<float>(x[base_b + s * C + c]);
        sum += (v - ref);
    }

    sum = simd_sum(sum);

    threadgroup float sh_sum[8];
    threadgroup float sh_sq[8];
    if (lane == 0) {
        sh_sum[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sum = (tid < 8) ? sh_sum[tid] : 0.0f;
    if (sg == 0) {
        tot_sum = simd_sum(tot_sum);
        if (tid == 0) {
            sh_sum[0] = ref + tot_sum / float(count);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = sh_sum[0];

    float sum_sq = 0.0f;
    for (size_t i = tid; i < count; i += TG) {
        size_t s = i / cpg;
        size_t c = i - s * cpg;
        float d = static_cast<float>(x[base_b + s * C + c]) - mean;
        sum_sq += d * d;
    }

    sum_sq = simd_sum(sum_sq);
    if (lane == 0) {
        sh_sq[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq = (tid < 8) ? sh_sq[tid] : 0.0f;
    if (sg == 0) {
        tot_sq = simd_sum(tot_sq);
        if (tid == 0) {
            float var = max(tot_sq / float(count), 0.0f);
            float eps = as_type<float>(uint(EPS_BITS));
            sh_sq[0] = rsqrt(var + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_std = sh_sq[0];

    for (size_t i = tid; i < count; i += TG) {
        size_t s = i / cpg;
        size_t c = i - s * cpg;
        size_t idx = base_b + s * C + c;
        float v = (static_cast<float>(x[idx]) - mean) * inv_std;
        if (APPLY_SILU != 0) {
            v = v / (1.0f + exp(-v));
        }
        out[idx] = static_cast<T>(v);
    }
"#;

const GN_NHWC_AFFINE_SRC: &str = r#"
    constexpr uint TG = 256;
    uint gid = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    size_t B = size_t(x_shape[0]);
    size_t H = size_t(x_shape[1]);
    size_t W = size_t(x_shape[2]);
    size_t C = size_t(x_shape[3]);
    size_t spatial = H * W;
    size_t cpg = C / size_t(GROUPS);

    size_t b = size_t(gid) / size_t(GROUPS);
    size_t g = size_t(gid) % size_t(GROUPS);
    if (b >= B) return;

    size_t count = spatial * cpg;
    if (count == 0) return;
    size_t base_c = g * cpg;
    size_t base_b = b * spatial * C + base_c;
    // Shifted two-pass centered variance eliminates catastrophic f32 cancellation
    // for high-mean inputs (e.g. mean >> std).
    float ref = static_cast<float>(x[base_b]);
    float sum = 0.0f;
    for (size_t i = tid; i < count; i += TG) {
        size_t s = i / cpg;
        size_t c = i - s * cpg;
        float v = static_cast<float>(x[base_b + s * C + c]);
        sum += (v - ref);
    }

    sum = simd_sum(sum);

    threadgroup float sh_sum[8];
    threadgroup float sh_sq[8];
    if (lane == 0) {
        sh_sum[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sum = (tid < 8) ? sh_sum[tid] : 0.0f;
    if (sg == 0) {
        tot_sum = simd_sum(tot_sum);
        if (tid == 0) {
            sh_sum[0] = ref + tot_sum / float(count);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = sh_sum[0];

    float sum_sq = 0.0f;
    for (size_t i = tid; i < count; i += TG) {
        size_t s = i / cpg;
        size_t c = i - s * cpg;
        float d = static_cast<float>(x[base_b + s * C + c]) - mean;
        sum_sq += d * d;
    }

    sum_sq = simd_sum(sum_sq);
    if (lane == 0) {
        sh_sq[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq = (tid < 8) ? sh_sq[tid] : 0.0f;
    if (sg == 0) {
        tot_sq = simd_sum(tot_sq);
        if (tid == 0) {
            float var = max(tot_sq / float(count), 0.0f);
            float eps = as_type<float>(uint(EPS_BITS));
            sh_sq[0] = rsqrt(var + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_std = sh_sq[0];

    for (size_t i = tid; i < count; i += TG) {
        size_t s = i / cpg;
        size_t c = i - s * cpg;
        size_t ch = base_c + c;
        size_t idx = base_b + s * C + c;
        float v = (static_cast<float>(x[idx]) - mean) * inv_std;
        v = v * static_cast<float>(w[ch]) + static_cast<float>(b_bias[ch]);
        if (APPLY_SILU != 0) {
            v = v / (1.0f + exp(-v));
        }
        out[idx] = static_cast<T>(v);
    }
"#;

const ROPE_3D_BNHD_TO_BHND_SRC: &str = r#"
    uint tid = thread_position_in_grid.x;
    uint B = x_shape[0];
    uint N = x_shape[1];
    uint H = x_shape[2];
    uint D = x_shape[3];
    uint half_d = D >> 1;
    uint total = B * H * N * half_d;
    if (tid >= total) return;

    uint p = tid % half_d;
    uint rem = tid / half_d;
    uint n = rem % N;
    rem = rem / N;
    uint h = rem % H;
    uint b = rem / H;

    uint in_idx = (((b * N + n) * H + h) * D) + (p << 1);
    uint rope_idx = n * half_d + p;
    uint out_idx = (((b * H + h) * N + n) * D) + (p << 1);

    float xe = static_cast<float>(x[in_idx]);
    float xo = static_cast<float>(x[in_idx + 1]);
    float c = cos_t[rope_idx];
    float s = sin_t[rope_idx];

    out[out_idx] = static_cast<T>(xe * c - xo * s);
    out[out_idx + 1] = static_cast<T>(xe * s + xo * c);
"#;

fn gn_plain_kernel() -> Result<&'static MetalKernel> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() {
        return Ok(k);
    }
    let created = MetalKernel::new(
        "pmetal_img_gn_nhwc_plain_v1",
        &["x"],
        &["out"],
        GN_NHWC_PLAIN_SRC,
        GN_NHWC_HEADER,
    )
    .map_err(|e| {
        ImageError::InvalidInput(format!("failed to create plain GroupNorm kernel: {e}"))
    })?;
    Ok(K.get_or_init(|| created))
}

fn gn_affine_kernel() -> Result<&'static MetalKernel> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() {
        return Ok(k);
    }
    let created = MetalKernel::new(
        "pmetal_img_gn_nhwc_affine_v1",
        &["x", "w", "b_bias"],
        &["out"],
        GN_NHWC_AFFINE_SRC,
        GN_NHWC_HEADER,
    )
    .map_err(|e| {
        ImageError::InvalidInput(format!("failed to create affine GroupNorm kernel: {e}"))
    })?;
    Ok(K.get_or_init(|| created))
}

fn rope_3d_kernel() -> Result<&'static MetalKernel> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() {
        return Ok(k);
    }
    let created = MetalKernel::new(
        "pmetal_img_rope_3d_bnhd_to_bhnd_v1",
        &["x", "cos_t", "sin_t"],
        &["out"],
        ROPE_3D_BNHD_TO_BHND_SRC,
        GN_NHWC_HEADER,
    )
    .map_err(|e| ImageError::InvalidInput(format!("failed to create 3D RoPE kernel: {e}")))?;
    Ok(K.get_or_init(|| created))
}

/// Native NHWC GroupNorm `[B, H, W, C]` without 4D transposes, optionally fused with `SiLU`.
pub fn group_norm_nhwc(
    x: &Array,
    weight: Option<&Array>,
    bias: Option<&Array>,
    groups: i32,
    eps: f32,
    apply_silu: bool,
) -> Result<Array> {
    let shape = x.shape();
    if shape.len() != 4 || groups <= 0 || shape[3] <= 0 || shape[3] % groups != 0 {
        let mut gn = nn::GroupNorm::new(groups, shape.last().copied().unwrap_or(1), eps, false);
        gn.weight.value = weight.cloned();
        gn.bias.value = bias.cloned();
        let normed = gn.forward(x);
        return Ok(if apply_silu {
            normed.fused_silu()
        } else {
            normed
        });
    }

    let dt = x.dtype();
    if !matches!(dt, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
        let mut gn = nn::GroupNorm::new(groups, shape[3], eps, false);
        gn.weight.value = weight.cloned();
        gn.bias.value = bias.cloned();
        let normed = gn.forward(x);
        return Ok(if apply_silu {
            normed.fused_silu()
        } else {
            normed
        });
    }

    let batch = shape[0];
    let eps_bits = eps.to_bits() as i32;
    let silu_flag = i32::from(apply_silu);
    let grid = [TG_SIZE * batch * groups, 1, 1];
    let tg = [TG_SIZE, 1, 1];

    match (weight, bias) {
        (Some(w), Some(b)) => {
            let k = gn_affine_kernel()?;
            let mut outputs = k
                .call(
                    &[x, w, b],
                    &[(shape, dt)],
                    grid,
                    tg,
                    &[
                        ("T", TemplateArg::Dtype(dt)),
                        ("GROUPS", TemplateArg::Int(groups)),
                        ("APPLY_SILU", TemplateArg::Int(silu_flag)),
                        ("EPS_BITS", TemplateArg::Int(eps_bits)),
                    ],
                )
                .map_err(|e| ImageError::InvalidInput(format!("GroupNorm kernel failed: {e}")))?;
            Ok(outputs.remove(0))
        }
        (None, None) => {
            let k = gn_plain_kernel()?;
            let mut outputs = k
                .call(
                    &[x],
                    &[(shape, dt)],
                    grid,
                    tg,
                    &[
                        ("T", TemplateArg::Dtype(dt)),
                        ("GROUPS", TemplateArg::Int(groups)),
                        ("APPLY_SILU", TemplateArg::Int(silu_flag)),
                        ("EPS_BITS", TemplateArg::Int(eps_bits)),
                    ],
                )
                .map_err(|e| ImageError::InvalidInput(format!("GroupNorm kernel failed: {e}")))?;
            Ok(outputs.remove(0))
        }
        _ => {
            let mut gn = nn::GroupNorm::new(groups, shape[3], eps, false);
            gn.weight.value = weight.cloned();
            gn.bias.value = bias.cloned();
            let normed = gn.forward(x);
            Ok(if apply_silu {
                normed.fused_silu()
            } else {
                normed
            })
        }
    }
}

/// Apply interleaved 3D RoPE directly from `[B, N, H, D]` (e.g. F32 out of QK-norm)
/// into `[B, H, N, D]` in `out_dtype`, fusing layout transpose + rotation + cast.
pub fn rope_3d_interleaved_bhnd(
    x_bnhd: &Array,
    cos_nd2: &Array,
    sin_nd2: &Array,
    out_dtype: Dtype,
) -> Result<Array> {
    let shape = x_bnhd.shape();
    if shape.len() != 4 || shape[3] % 2 != 0 {
        return Err(ImageError::InvalidInput(format!(
            "rope_3d expected [B, N, H, D] with even D, got {shape:?}"
        )));
    }
    let b = shape[0];
    let n = shape[1];
    let h = shape[2];
    let d = shape[3];
    let half_d = d / 2;

    if cos_nd2.shape() != [n, half_d] || sin_nd2.shape() != [n, half_d] {
        return Err(ImageError::InvalidInput(format!(
            "rope cos/sin expected [{n}, {half_d}], got {:?} / {:?}",
            cos_nd2.shape(),
            sin_nd2.shape()
        )));
    }

    let cos_f32 = if cos_nd2.dtype() == Dtype::Float32 {
        cos_nd2.clone()
    } else {
        cos_nd2.as_dtype(Dtype::Float32.as_i32())
    };
    let sin_f32 = if sin_nd2.dtype() == Dtype::Float32 {
        sin_nd2.clone()
    } else {
        sin_nd2.as_dtype(Dtype::Float32.as_i32())
    };

    let total = b * h * n * half_d;
    let tg = [TG_SIZE, 1, 1];
    let grid_x = ((total + TG_SIZE - 1) / TG_SIZE) * TG_SIZE;
    let grid = [grid_x, 1, 1];
    let k = rope_3d_kernel()?;
    let mut outputs = k
        .call(
            &[x_bnhd, &cos_f32, &sin_f32],
            &[(&[b, h, n, d], out_dtype)],
            grid,
            tg,
            &[("T", TemplateArg::Dtype(out_dtype))],
        )
        .map_err(|e| ImageError::InvalidInput(format!("3D RoPE kernel failed: {e}")))?;
    Ok(outputs.remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::ops;

    #[test]
    fn group_norm_nhwc_matches_reference_f32_and_bf16() {
        for (b, h, w, c, g) in [(1, 8, 8, 32, 8), (2, 7, 9, 64, 32)] {
            let len = (b * h * w * c) as usize;
            let data: Vec<f32> = (0..len).map(|i| ((i % 37) as f32 - 18.0) * 0.13).collect();
            let w_vec: Vec<f32> = (0..c as usize)
                .map(|i| 0.5 + (i % 7) as f32 * 0.1)
                .collect();
            let b_vec: Vec<f32> = (0..c as usize)
                .map(|i| -0.3 + (i % 5) as f32 * 0.12)
                .collect();

            let x = Array::from_f32_slice(&data, &[b, h, w, c]);
            let weight = Array::from_f32_slice(&w_vec, &[c]);
            let bias = Array::from_f32_slice(&b_vec, &[c]);

            let mut gn = nn::GroupNorm::new(g, c, 1e-6, false);
            gn.weight.value = Some(weight.clone());
            gn.bias.value = Some(bias.clone());

            for apply_silu in [false, true] {
                let mut want = gn.forward(&x);
                if apply_silu {
                    want = nn::silu(&want);
                }
                let got =
                    group_norm_nhwc(&x, Some(&weight), Some(&bias), g, 1e-6, apply_silu).unwrap();
                want.eval();
                got.eval();
                let max_err = want
                    .as_slice::<f32>()
                    .iter()
                    .zip(got.as_slice::<f32>().iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "F32 GroupNorm mismatch (silu={apply_silu}): max_err={max_err}"
                );

                let x_bf = x.as_dtype(Dtype::Bfloat16.as_i32());
                let w_bf = weight.as_dtype(Dtype::Bfloat16.as_i32());
                let b_bf = bias.as_dtype(Dtype::Bfloat16.as_i32());
                let mut want_bf = gn.forward(&x_bf);
                if apply_silu {
                    want_bf = want_bf.fused_silu();
                }
                let got_bf =
                    group_norm_nhwc(&x_bf, Some(&w_bf), Some(&b_bf), g, 1e-6, apply_silu).unwrap();
                assert_eq!(got_bf.dtype(), Dtype::Bfloat16);
                let want_bf32 = want_bf.as_dtype(Dtype::Float32.as_i32());
                let got_bf32 = got_bf.as_dtype(Dtype::Float32.as_i32());
                want_bf32.eval();
                got_bf32.eval();
                let max_err_bf = want_bf32
                    .as_slice::<f32>()
                    .iter()
                    .zip(got_bf32.as_slice::<f32>().iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err_bf < 3e-2,
                    "BF16 GroupNorm mismatch (silu={apply_silu}): max_err={max_err_bf}"
                );
            }
        }
    }

    #[test]
    fn group_norm_nhwc_high_mean_avoids_cancellation() {
        let (b, h, w, c, g) = (1, 16, 16, 16, 4);
        let len = (b * h * w * c) as usize;
        let mean_shift = 10_000.0f32;
        let data: Vec<f32> = (0..len)
            .map(|i| mean_shift + (((i % 11) as f32) - 5.0) * 0.1)
            .collect();
        let x = Array::from_f32_slice(&data, &[b, h, w, c]);
        let weight = Array::ones_f32(&[c]);
        let bias = Array::zeros_f32(&[c]);

        // Exact f64 reference per group
        let cpg = (c / g) as usize;
        let spatial = (h * w) as usize;
        let mut expected = vec![0.0f32; len];
        for gr in 0..g as usize {
            let mut sum = 0.0f64;
            let count = (spatial * cpg) as f64;
            for s in 0..spatial {
                for ch in 0..cpg {
                    sum += f64::from(data[s * c as usize + gr * cpg + ch]);
                }
            }
            let mean = sum / count;
            let mut var = 0.0f64;
            for s in 0..spatial {
                for ch in 0..cpg {
                    let d = f64::from(data[s * c as usize + gr * cpg + ch]) - mean;
                    var += d * d;
                }
            }
            let inv_std = 1.0 / ((var / count) + 1e-6).sqrt();
            for s in 0..spatial {
                for ch in 0..cpg {
                    let idx = s * c as usize + gr * cpg + ch;
                    expected[idx] = ((f64::from(data[idx]) - mean) * inv_std) as f32;
                }
            }
        }

        let got_plain = group_norm_nhwc(&x, None, None, g, 1e-6, false).unwrap();
        let got_affine = group_norm_nhwc(&x, Some(&weight), Some(&bias), g, 1e-6, false).unwrap();
        got_plain.eval();
        got_affine.eval();

        for (label, got) in [("plain", &got_plain), ("affine", &got_affine)] {
            let vals = got.as_slice::<f32>();
            let max_err = vals
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-2,
                "high-mean {label} GroupNorm suffered catastrophic cancellation: max_err={max_err}"
            );
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "high-mean {label} GroupNorm produced non-finite values"
            );
        }
    }

    #[test]
    fn rope_3d_interleaved_matches_reference() {
        let (b, n, h, d) = (1, 12, 4, 16);
        let half = d / 2;
        let x_data: Vec<f32> = (0..(b * n * h * d) as usize)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.11)
            .collect();
        let cos_data: Vec<f32> = (0..(n * half) as usize)
            .map(|i| (i as f32 * 0.17).cos())
            .collect();
        let sin_data: Vec<f32> = (0..(n * half) as usize)
            .map(|i| (i as f32 * 0.17).sin())
            .collect();

        let x_bnhd = Array::from_f32_slice(&x_data, &[b, n, h, d]);
        let cos = Array::from_f32_slice(&cos_data, &[n, half]);
        let sin = Array::from_f32_slice(&sin_data, &[n, half]);

        let x_bhnd = x_bnhd.transpose_axes(&[0, 2, 1, 3]);
        let x_pair = x_bhnd.reshape(&[b, h, n, half, 2]);
        let parts = ops::split(&x_pair, 2, -1);
        let xe = parts[0].squeeze(-1);
        let xo = parts[1].squeeze(-1);
        let cos4 = cos.reshape(&[1, 1, n, half]);
        let sin4 = sin.reshape(&[1, 1, n, half]);
        let ref_bhnd = ops::stack_axis(
            &[
                xe.multiply(&cos4).subtract(&xo.multiply(&sin4)),
                xe.multiply(&sin4).add(&xo.multiply(&cos4)),
            ],
            -1,
        )
        .reshape(&[b, h, n, d]);

        let got_f32 = rope_3d_interleaved_bhnd(&x_bnhd, &cos, &sin, Dtype::Float32).unwrap();
        ref_bhnd.eval();
        got_f32.eval();
        assert_eq!(got_f32.shape(), &[b, h, n, d]);
        let max_err = ref_bhnd
            .as_slice::<f32>()
            .iter()
            .zip(got_f32.as_slice::<f32>().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "F32 RoPE mismatch: {max_err}");

        let got_bf = rope_3d_interleaved_bhnd(&x_bnhd, &cos, &sin, Dtype::Bfloat16).unwrap();
        assert_eq!(got_bf.dtype(), Dtype::Bfloat16);
        let got_bf32 = got_bf.as_dtype(Dtype::Float32.as_i32());
        got_bf32.eval();
        let max_err_bf = ref_bhnd
            .as_slice::<f32>()
            .iter()
            .zip(got_bf32.as_slice::<f32>().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_bf < 2e-2, "BF16 RoPE mismatch: {max_err_bf}");
    }
}
