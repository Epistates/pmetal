//! Fused Metal varlen packed scaled dot-product attention and trainable per-segment SDPA.
//!
//! Computes block-diagonal causal (and optional sliding-window) attention across
//! packed variable-length sequences delimited by `cu_seqlens` without ever
//! materializing an `O(T_total²)` attention mask or score matrix:
//!
//! - [`varlen_sdpa_packed`]: custom online-softmax Metal kernel over `[1, H, T_total, D]`
//!   packed tensors (with safe per-segment fallback for non-standard head dims,
//!   batch > 1, or traced autograd arrays).
//! - [`varlen_sdpa_trainable`]: per-segment MLX fused SDPA sliced by `cu_seqlens`
//!   and concatenated along the sequence axis, preserving full MLX VJP autograd
//!   with zero cross-segment `[T_total, T_total]` allocation.

use crate::compat::{Array, Dtype, Exception, ops};
use crate::nn::{AttentionMaskType, FusedAttentionConfig, any_traced, fused_sdpa};
use crate::{MetalKernel, TemplateArg};
use std::sync::OnceLock;

const HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

const VARLEN_SDPA_SOURCE: &str = r#"
    constexpr int n_per_t = D / 32;
    uint lane = thread_position_in_threadgroup.x;
    int t_q = int(thread_position_in_grid.y);
    uint h = thread_position_in_grid.z;

    uint H = uint(q_shape[1]);
    int t_total = q_shape[2];
    uint Hk = uint(k_shape[1]);
    if (h >= H || t_q < 0 || t_q >= t_total) {
        return;
    }

    ulong out_base = (ulong(h) * ulong(t_total) + ulong(t_q)) * ulong(D);

    int n_cu = cu_seqlens_shape[0];
    int n_seq = n_cu - 1;
    int64_t cu_stride = cu_seqlens_strides[0];
    int first_off = (n_cu > 0) ? cu_seqlens[0] : 0;
    int total_active = (n_seq >= 0) ? min(cu_seqlens[int64_t(n_seq) * cu_stride], t_total) : 0;

    if (n_seq <= 0 || t_q < first_off || t_q >= total_active) {
        for (int i = 0; i < n_per_t; ++i) {
            out[out_base + ulong(int(lane) + i * 32)] = static_cast<T>(0.0f);
        }
        return;
    }

    // Binary search for segment idx in [0, n_seq) with cu[idx] <= t_q < cu[idx + 1].
    // Empty/zero-length segments (cu[i] == cu[i + 1]) are skipped automatically.
    int lo = 0;
    int hi = n_seq;
    while (lo + 1 < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (cu_seqlens[int64_t(mid) * cu_stride] <= t_q) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    int seg_start = clamp(cu_seqlens[int64_t(lo) * cu_stride], 0, t_total);
    int seg_end = clamp(cu_seqlens[int64_t(lo + 1) * cu_stride], seg_start, t_total);
    int window = iparams[0];
    int k_start = (window > 0) ? max(seg_start, t_q - window + 1) : seg_start;
    int k_end = min(seg_end, t_q + 1);
    if (t_q < seg_start || t_q >= seg_end || k_start >= k_end) {
        for (int i = 0; i < n_per_t; ++i) {
            out[out_base + ulong(int(lane) + i * 32)] = static_cast<T>(0.0f);
        }
        return;
    }

    float scale = fparams[0];
    uint hk = h / (H / Hk);

    int64_t q_base = int64_t(h) * q_strides[1] + int64_t(t_q) * q_strides[2];
    int64_t q_d_stride = q_strides[3];
    int64_t k_head_base = int64_t(hk) * k_strides[1];
    int64_t k_t_stride = k_strides[2];
    int64_t k_d_stride = k_strides[3];
    int64_t v_head_base = int64_t(hk) * v_strides[1];
    int64_t v_t_stride = v_strides[2];
    int64_t v_d_stride = v_strides[3];

    float q_reg[n_per_t];
    float acc[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        int d_idx = int(lane) + i * 32;
        q_reg[i] = static_cast<float>(q[q_base + int64_t(d_idx) * q_d_stride]);
        acc[i] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (int t_k = k_start; t_k < k_end; ++t_k) {
        int64_t k_base = k_head_base + int64_t(t_k) * k_t_stride;
        float partial = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            int d_idx = int(lane) + i * 32;
            partial += q_reg[i] * static_cast<float>(k[k_base + int64_t(d_idx) * k_d_stride]);
        }
        float score = simd_sum(partial) * scale;
        float m_new = max(m, score);
        float alpha = (t_k == k_start || m == -INFINITY) ? 0.0f : exp(m - m_new);
        float p = exp(score - m_new);
        l = l * alpha + p;

        int64_t v_base = v_head_base + int64_t(t_k) * v_t_stride;
        for (int i = 0; i < n_per_t; ++i) {
            int d_idx = int(lane) + i * 32;
            acc[i] = acc[i] * alpha + p * static_cast<float>(v[v_base + int64_t(d_idx) * v_d_stride]);
        }
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int i = 0; i < n_per_t; ++i) {
        int d_idx = int(lane) + i * 32;
        out[out_base + ulong(d_idx)] = static_cast<T>(acc[i] * inv_l);
    }
"#;

fn varlen_sdpa_metal_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_varlen_sdpa_packed",
            &["q", "k", "v", "cu_seqlens", "iparams", "fparams"],
            &["out"],
            VARLEN_SDPA_SOURCE,
            HEADER,
        )
        .expect("pmetal_varlen_sdpa_packed MetalKernel definition")
        .allow_strided_inputs()
    })
}

fn is_supported_dtype(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32)
}

fn is_standard_head_dim(d: i32) -> bool {
    matches!(d, 32 | 64 | 96 | 128 | 256)
}

struct ValidatedShapes {
    b: i32,
    h: i32,
    hk: i32,
    t_total: i32,
    d: i32,
    dtype: Dtype,
}

fn validate_qkv_and_params(
    fn_name: &str,
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    window_size: Option<usize>,
) -> Result<ValidatedShapes, Exception> {
    if !(scale.is_finite() && scale > 0.0) {
        return Err(Exception::custom(format!(
            "{fn_name}: scale must be finite and positive, got {scale}"
        )));
    }
    if window_size == Some(0) {
        return Err(Exception::custom(format!(
            "{fn_name}: window_size must be >= 1 when specified"
        )));
    }
    if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 {
        return Err(Exception::custom(format!(
            "{fn_name}: q, k, v must be 4D [B, H, T_total, D], got {:?}, {:?}, {:?}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    let dtype = q.dtype();
    if !is_supported_dtype(dtype) {
        return Err(Exception::custom(format!(
            "{fn_name}: unsupported dtype {dtype:?} (expected Float16, Bfloat16, or Float32)"
        )));
    }
    if k.dtype() != dtype || v.dtype() != dtype {
        return Err(Exception::custom(format!(
            "{fn_name}: dtype mismatch q={dtype:?}, k={:?}, v={:?}",
            k.dtype(),
            v.dtype()
        )));
    }

    let (b, h, t_total, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3));
    let (bk, hk, tk, dk) = (k.dim(0), k.dim(1), k.dim(2), k.dim(3));
    let (bv, hv, tv, dv) = (v.dim(0), v.dim(1), v.dim(2), v.dim(3));

    if b <= 0 || h <= 0 || hk <= 0 || t_total <= 0 || d <= 0 {
        return Err(Exception::custom(format!(
            "{fn_name}: all tensor dimensions must be positive, got q={:?}, k={:?}, v={:?}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    if bk != b || bv != b || hv != hk || tk != t_total || tv != t_total || dk != d || dv != d {
        return Err(Exception::custom(format!(
            "{fn_name}: incompatible q/k/v shapes q={:?}, k={:?}, v={:?}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    if h < hk || h % hk != 0 {
        return Err(Exception::custom(format!(
            "{fn_name}: query heads H={h} must be divisible by KV heads Hk={hk}"
        )));
    }

    Ok(ValidatedShapes {
        b,
        h,
        hk,
        t_total,
        d,
        dtype,
    })
}

/// Validate host-side cumulative segment offsets `cu_seqlens` against `total_tokens`.
///
/// Requires `cu_seqlens` to be non-empty, start at `0`, be monotonically
/// non-decreasing, and end at `last <= total_tokens`. Returns `last`.
pub fn validate_cu_seqlens(cu_seqlens: &[i32], total_tokens: i32) -> Result<i32, Exception> {
    let Some(&first) = cu_seqlens.first() else {
        return Err(Exception::custom("cu_seqlens must not be empty"));
    };
    if first != 0 {
        return Err(Exception::custom(format!(
            "cu_seqlens[0] must be 0, got {first}"
        )));
    }
    for (idx, w) in cu_seqlens.windows(2).enumerate() {
        if w[1] < w[0] {
            return Err(Exception::custom(format!(
                "cu_seqlens must be monotonically non-decreasing: cu_seqlens[{idx}]={} > cu_seqlens[{}]={}",
                w[0],
                idx + 1,
                w[1]
            )));
        }
    }
    let last = cu_seqlens.last().copied().unwrap_or(0);
    if last > total_tokens {
        return Err(Exception::custom(format!(
            "cu_seqlens final offset {last} exceeds T_total={total_tokens}"
        )));
    }
    Ok(last)
}

/// Fused Metal online-softmax causal varlen attention over packed sequences.
///
/// Dispatches directly to the custom online-softmax Metal kernel for `B == 1`,
/// standard head dimensions (`32, 64, 96, 128, 256`), and non-traced arrays with
/// zero `O(T²)` mask allocation. Positions at or beyond `cu_seqlens[N_seq]`
/// (padding tail) output zeros cleanly. Falls back to [`varlen_sdpa_trainable`]
/// for non-standard head dimensions, `B > 1`, or traced autograd inputs.
pub fn varlen_sdpa_packed(
    q: &Array,
    k: &Array,
    v: &Array,
    cu_seqlens: &Array,
    scale: f32,
    window_size: Option<usize>,
) -> Result<Array, Exception> {
    let shapes = validate_qkv_and_params("varlen_sdpa_packed", q, k, v, scale, window_size)?;

    if cu_seqlens.ndim() != 1 || cu_seqlens.dim(0) < 1 {
        return Err(Exception::custom(format!(
            "varlen_sdpa_packed: cu_seqlens must be 1D with len >= 1, got {:?}",
            cu_seqlens.shape()
        )));
    }
    if cu_seqlens.dtype() != Dtype::Int32 {
        return Err(Exception::custom(format!(
            "varlen_sdpa_packed: cu_seqlens must have dtype Int32, got {:?}",
            cu_seqlens.dtype()
        )));
    }

    if shapes.b == 1 && is_standard_head_dim(shapes.d) && !any_traced(&[q, k, v, cu_seqlens]) {
        let window_arg = match window_size {
            Some(w) if w < shapes.t_total as usize => w as i32,
            _ => 0,
        };
        let iparams = Array::from_i32_slice(&[window_arg]);
        let fparams = Array::from_slice(&[scale], &[1]);
        let out_shape = [1, shapes.h, shapes.t_total, shapes.d];

        let mut outputs = varlen_sdpa_metal_kernel()
            .call(
                &[q, k, v, cu_seqlens, &iparams, &fparams],
                &[(&out_shape[..], shapes.dtype)],
                [32, shapes.t_total, shapes.h],
                [32, 1, 1],
                &[
                    ("T", TemplateArg::Dtype(shapes.dtype)),
                    ("D", TemplateArg::Int(shapes.d)),
                ],
            )
            .map_err(|e| Exception::custom(e.to_string()))?;

        return outputs.pop().ok_or_else(|| {
            Exception::custom("pmetal_varlen_sdpa_packed kernel returned no output")
        });
    }

    if cu_seqlens.is_tracer() {
        return Err(Exception::custom(
            "varlen_sdpa_packed: cu_seqlens cannot be traced; call varlen_sdpa_trainable with &[i32]",
        ));
    }
    cu_seqlens.try_eval().map_err(|e| {
        Exception::custom(format!("varlen_sdpa_packed: cu_seqlens eval failed: {e}"))
    })?;
    let cu_host = cu_seqlens.as_slice::<i32>().to_vec();
    varlen_sdpa_trainable(q, k, v, &cu_host, scale, window_size)
}

/// Differentiable per-segment varlen causal SDPA with full MLX autograd VJP support.
///
/// Slices `q`, `k`, `v` along sequence axis `2` for each non-empty segment
/// `[cu_seqlens[i], cu_seqlens[i + 1])`, runs MLX's fused SDPA per segment
/// (never allocating a cross-segment `[T_total, T_total]` matrix), appends a
/// zero-padding tail when `cu_seqlens.last() < T_total`, and concatenates along
/// axis `2`.
pub fn varlen_sdpa_trainable(
    q: &Array,
    k: &Array,
    v: &Array,
    cu_seqlens: &[i32],
    scale: f32,
    window_size: Option<usize>,
) -> Result<Array, Exception> {
    varlen_sdpa_trainable_with_softcap(q, k, v, cu_seqlens, scale, window_size, None)
}

/// [`varlen_sdpa_trainable`] with optional Gemma-style logit softcapping.
///
/// Clears any active thread-local `cu_seqlens` before invoking per-segment
/// [`fused_sdpa`] so nested dispatch cannot recurse.
pub fn varlen_sdpa_trainable_with_softcap(
    q: &Array,
    k: &Array,
    v: &Array,
    cu_seqlens: &[i32],
    scale: f32,
    window_size: Option<usize>,
    logit_softcapping: Option<f32>,
) -> Result<Array, Exception> {
    let shapes = validate_qkv_and_params("varlen_sdpa_trainable", q, k, v, scale, window_size)?;
    let last = validate_cu_seqlens(cu_seqlens, shapes.t_total)?;

    crate::nn::without_packed_cu_seqlens(|| {
        let mut pieces: Vec<Array> = Vec::with_capacity(cu_seqlens.len());
        for pair in cu_seqlens.windows(2) {
            let (start, end) = (pair[0], pair[1]);
            if start == end {
                continue;
            }
            let seg_len = end - start;
            let qs = q.slice(&[0, 0, start, 0], &[shapes.b, shapes.h, end, shapes.d]);
            let ks = k.slice(&[0, 0, start, 0], &[shapes.b, shapes.hk, end, shapes.d]);
            let vs = v.slice(&[0, 0, start, 0], &[shapes.b, shapes.hk, end, shapes.d]);

            let mask_type = match window_size {
                Some(w) if w < seg_len as usize => AttentionMaskType::SlidingWindow(w as i32),
                _ => AttentionMaskType::Causal,
            };
            let mut cfg = FusedAttentionConfig::new(shapes.h, shapes.hk, shapes.d)
                .with_scale(scale)
                .with_mask_type(mask_type);
            if let Some(cap) = logit_softcapping {
                cfg = cfg.with_logit_softcapping(cap);
            }
            pieces.push(fused_sdpa(&qs, &ks, &vs, &cfg, None)?);
        }

        if last < shapes.t_total {
            pieces.push(ops::zeros(
                &[shapes.b, shapes.h, shapes.t_total - last, shapes.d],
                shapes.dtype,
            ));
        }
        if pieces.is_empty() {
            return Ok(ops::zeros(
                &[shapes.b, shapes.h, shapes.t_total, shapes.d],
                shapes.dtype,
            ));
        }
        Ok(ops::concatenate_owned_axis(&pieces, 2))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::nn::value_and_grad_explicit;

    fn synth(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                ((i as f32 * 0.17 + seed).sin()) * 0.45 + ((i as f32 * 0.07 - seed).cos()) * 0.25
            })
            .collect()
    }

    fn make_qkv(b: i32, h: i32, hk: i32, t: i32, d: i32, dtype: Dtype) -> (Array, Array, Array) {
        let dt = dtype.as_i32();
        let q = Array::from_f32_slice(&synth((b * h * t * d) as usize, 0.3), &[b, h, t, d])
            .as_dtype(dt);
        let k = Array::from_f32_slice(&synth((b * hk * t * d) as usize, 1.1), &[b, hk, t, d])
            .as_dtype(dt);
        let v = Array::from_f32_slice(&synth((b * hk * t * d) as usize, 2.7), &[b, hk, t, d])
            .as_dtype(dt);
        (q, k, v)
    }

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        let diff = a
            .as_dtype(Dtype::Float32.as_i32())
            .subtract(&b.as_dtype(Dtype::Float32.as_i32()))
            .abs()
            .max(None);
        diff.eval();
        crate::check_unobserved_error().expect("no unobserved runtime error");
        diff.item::<f32>()
    }

    fn dense_varlen_reference(
        q: &Array,
        k: &Array,
        v: &Array,
        cu_seqlens: &[i32],
        scale: f32,
        window_size: Option<usize>,
    ) -> Array {
        let (b, h, t_total, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3));
        let hk = k.dim(1);
        let group = h / hk;
        let t = t_total as usize;
        let active_end = cu_seqlens.last().copied().unwrap_or(0) as usize;

        let mut mask_vals = vec![f32::NEG_INFINITY; t * t];
        let mut active_rows = vec![0.0f32; t];
        for pair in cu_seqlens.windows(2) {
            let (s, e) = (pair[0] as usize, pair[1] as usize);
            for qi in s..e {
                active_rows[qi] = 1.0;
                let k_lo = window_size.map_or(s, |w| (qi + 1).saturating_sub(w).max(s));
                for ki in k_lo..=qi {
                    mask_vals[qi * t + ki] = 0.0;
                }
            }
        }
        for qi in active_end..t {
            mask_vals[qi * t + qi] = 0.0;
        }

        let mask = Array::from_f32_slice(&mask_vals, &[1, 1, 1, t_total, t_total]);
        let row_gate = Array::from_f32_slice(&active_rows, &[1, 1, t_total, 1]);
        let f32_ = Dtype::Float32.as_i32();
        let qf = q.as_dtype(f32_).reshape(&[b, hk, group, t_total, d]);
        let kf = k
            .as_dtype(f32_)
            .reshape(&[b, hk, 1, t_total, d])
            .transpose_axes(&[0, 1, 2, 4, 3]);
        let vf = v.as_dtype(f32_).reshape(&[b, hk, 1, t_total, d]);
        let scores = qf.matmul(&kf).multiply(&Array::from_f32(scale)).add(&mask);
        ops::softmax_axis(&scores, -1)
            .matmul(&vf)
            .reshape(&[b, h, t_total, d])
            .multiply(&row_gate)
            .as_dtype(q.dtype().as_i32())
    }

    #[test]
    fn varlen_sdpa_matches_dense_reference_uneven_gqa_and_padding() {
        let cu = [0i32, 5, 19, 20, 37];
        let cu_arr = Array::from_i32_slice(&cu);
        let (t_total, h, hk) = (42, 8, 2);

        for d in [32, 64, 96, 128, 256] {
            let scale = 1.0 / (d as f32).sqrt();
            for (dtype, tol) in [
                (Dtype::Float32, 1e-4f32),
                (Dtype::Float16, 1e-3f32),
                (Dtype::Bfloat16, 2e-2f32),
            ] {
                let (q, k, v) = make_qkv(1, h, hk, t_total, d, dtype);
                let ref_out = dense_varlen_reference(&q, &k, &v, &cu, scale, None);
                let packed_out = varlen_sdpa_packed(&q, &k, &v, &cu_arr, scale, None).unwrap();
                let train_out = varlen_sdpa_trainable(&q, &k, &v, &cu, scale, None).unwrap();

                assert_eq!(packed_out.shape(), [1, h, t_total, d]);
                assert_eq!(packed_out.dtype(), dtype);
                assert_eq!(train_out.shape(), [1, h, t_total, d]);
                assert!(max_abs_diff(&packed_out, &ref_out) < tol, "D={d} {dtype:?}");
                assert!(max_abs_diff(&train_out, &ref_out) < tol, "D={d} {dtype:?}");
                assert!(
                    max_abs_diff(&packed_out, &train_out) < tol,
                    "D={d} {dtype:?}"
                );

                let zeros = ops::zeros(&[1, h, t_total - 37, d], dtype);
                assert_eq!(
                    max_abs_diff(
                        &packed_out.slice(&[0, 0, 37, 0], &[1, h, t_total, d]),
                        &zeros
                    ),
                    0.0
                );
                assert_eq!(
                    max_abs_diff(
                        &train_out.slice(&[0, 0, 37, 0], &[1, h, t_total, d]),
                        &zeros
                    ),
                    0.0
                );
            }
        }
    }

    #[test]
    fn varlen_sdpa_sliding_window_and_empty_segments() {
        let cu = [0i32, 0, 5, 5, 19, 20, 20, 37];
        let cu_arr = Array::from_i32_slice(&cu);
        let (t_total, h, hk, d) = (40, 8, 2, 64);
        let scale = 1.0 / (d as f32).sqrt();

        for window in [Some(1), Some(4), Some(16)] {
            for (dtype, tol) in [(Dtype::Float32, 1e-4f32), (Dtype::Float16, 1e-3f32)] {
                let (q, k, v) = make_qkv(1, h, hk, t_total, d, dtype);
                let ref_out = dense_varlen_reference(&q, &k, &v, &cu, scale, window);
                let packed_out = varlen_sdpa_packed(&q, &k, &v, &cu_arr, scale, window).unwrap();
                let train_out = varlen_sdpa_trainable(&q, &k, &v, &cu, scale, window).unwrap();
                assert!(max_abs_diff(&packed_out, &ref_out) < tol);
                assert!(max_abs_diff(&train_out, &ref_out) < tol);
            }
        }
    }

    #[test]
    fn varlen_sdpa_fallback_for_nonstandard_head_dim_and_batch() {
        let cu = [0i32, 4, 11, 15];
        let cu_arr = Array::from_i32_slice(&cu);
        let (b, h, hk, t_total, d) = (2, 6, 2, 18, 48);
        let scale = 1.0 / (d as f32).sqrt();
        let (q, k, v) = make_qkv(b, h, hk, t_total, d, Dtype::Float32);
        let ref_out = dense_varlen_reference(&q, &k, &v, &cu, scale, Some(5));
        let packed_out = varlen_sdpa_packed(&q, &k, &v, &cu_arr, scale, Some(5)).unwrap();
        assert_eq!(packed_out.shape(), [b, h, t_total, d]);
        assert!(max_abs_diff(&packed_out, &ref_out) < 1e-4);
    }

    #[test]
    fn varlen_sdpa_trainable_gradient_parity() {
        let cu = [0i32, 5, 11, 12, 19];
        let (t_total, h, hk, d) = (22, 4, 2, 32);
        let scale = 1.0 / (d as f32).sqrt();
        let (q, k, v) = make_qkv(1, h, hk, t_total, d, Dtype::Float32);
        let weight =
            Array::from_f32_slice(&synth((h * t_total * d) as usize, 4.2), &[1, h, t_total, d]);

        for window in [None, Some(4)] {
            let (loss_v, grads_v) = value_and_grad_explicit(
                |p| {
                    varlen_sdpa_trainable(&p[0], &p[1], &p[2], &cu, scale, window)
                        .expect("varlen_sdpa_trainable in autograd")
                        .multiply(&weight)
                        .sum(None)
                },
                &[q.clone(), k.clone(), v.clone()],
                &[],
            )
            .unwrap();
            let (loss_r, grads_r) = value_and_grad_explicit(
                |p| {
                    dense_varlen_reference(&p[0], &p[1], &p[2], &cu, scale, window)
                        .multiply(&weight)
                        .sum(None)
                },
                &[q.clone(), k.clone(), v.clone()],
                &[],
            )
            .unwrap();

            assert!(max_abs_diff(&loss_v, &loss_r) < 1e-3);
            for (name, (gv, gr)) in ["dq", "dk", "dv"].iter().zip(grads_v.iter().zip(&grads_r)) {
                let diff = max_abs_diff(gv, gr);
                assert!(diff < 1e-4, "{name} window={window:?}: {diff}");
            }
            let dq_tail = grads_v[0].slice(&[0, 0, 19, 0], &[1, h, t_total, d]);
            let zeros = ops::zeros(&[1, h, t_total - 19, d], Dtype::Float32);
            assert_eq!(max_abs_diff(&dq_tail, &zeros), 0.0);
        }
    }

    #[test]
    fn varlen_sdpa_validation_fails_closed() {
        let (q, k, v) = make_qkv(1, 8, 2, 16, 64, Dtype::Float32);
        let cu_ok = Array::from_i32_slice(&[0i32, 6, 16]);
        let scale = 1.0 / 8.0;

        let cu_f32 = Array::from_f32_slice(&[0.0, 6.0, 16.0], &[3]);
        assert!(varlen_sdpa_packed(&q, &k, &v, &cu_f32, scale, None).is_err());

        let cu_2d = Array::from_i32_slice_shaped(&[0, 6, 16], &[1, 3]);
        assert!(varlen_sdpa_packed(&q, &k, &v, &cu_2d, scale, None).is_err());

        let (q7, k2, v2) = make_qkv(1, 7, 2, 16, 64, Dtype::Float32);
        assert!(varlen_sdpa_packed(&q7, &k2, &v2, &cu_ok, scale, None).is_err());

        let q_i32 = Array::from_i32_slice_shaped(&[1; 4 * 4 * 32], &[1, 4, 4, 32]);
        let k_i32 = Array::from_i32_slice_shaped(&[1; 2 * 4 * 32], &[1, 2, 4, 32]);
        let cu_small = Array::from_i32_slice(&[0i32, 4]);
        assert!(varlen_sdpa_packed(&q_i32, &k_i32, &k_i32, &cu_small, scale, None).is_err());

        let k_f16 = k.as_dtype(Dtype::Float16.as_i32());
        assert!(varlen_sdpa_packed(&q, &k_f16, &v, &cu_ok, scale, None).is_err());

        assert!(varlen_sdpa_packed(&q, &k, &v, &cu_ok, 0.0, None).is_err());
        assert!(varlen_sdpa_packed(&q, &k, &v, &cu_ok, f32::NAN, None).is_err());
        assert!(varlen_sdpa_packed(&q, &k, &v, &cu_ok, scale, Some(0)).is_err());

        assert!(varlen_sdpa_trainable(&q, &k, &v, &[], scale, None).is_err());
        assert!(varlen_sdpa_trainable(&q, &k, &v, &[1, 16], scale, None).is_err());
        assert!(varlen_sdpa_trainable(&q, &k, &v, &[0, 8, 4, 16], scale, None).is_err());
        assert!(varlen_sdpa_trainable(&q, &k, &v, &[0, 8, 20], scale, None).is_err());

        crate::check_unobserved_error().expect("no unobserved runtime error");
    }
}
