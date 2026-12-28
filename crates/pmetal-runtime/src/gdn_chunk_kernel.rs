//! Fused block-chunkwise WY Gated Delta Net (GDN) prefill Metal 3.1 kernel.
//!
//! Eliminates `O(T)` MLX graph nodes and sequential step-by-step recurrence
//! launches during prompt prefill (`T >= 64, Dk == 128, Dv == 128`) by computing
//! 32-token WY chunk factorizations (`I + A`), forward substitution (`T_inv`)
//! via 32-lane SIMD barriers, intra-chunk attention, and fused state updates in
//! a single Metal dispatch while keeping the `[Hv, Dv, Dk]` state tile pinned
//! in SIMD registers across all chunks.

use crate::InlineArray;
use crate::error::{RuntimeError, RuntimeResult};
use crate::{MetalKernel, TemplateArg};
use std::sync::OnceLock;

const HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

const GDN_CHUNK_SCAN_SOURCE: &str = r#"
    constexpr int CHUNK = 32;
    uint B = uint(q_shape[0]);
    int T = q_shape[1];
    uint Hk = uint(q_shape[2]);
    uint Hv = uint(v_shape[2]);
    uint Dv = uint(v_shape[3]);
    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    uint tid = sg * 32u + lane;
    uint tile_idx = threadgroup_position_in_grid.y;
    uint bhv = threadgroup_position_in_grid.z;
    if (tile_idx >= (Dv / 16u) || bhv >= (B * Hv)) {
        return;
    }

    uint b = bhv / Hv;
    uint hv = bhv % Hv;
    uint hk = hv / (Hv / Hk);
    uint dv_base = tile_idx * 16u;

    // 28,928 bytes total (< 32 KiB per-threadgroup SRAM limit).
    threadgroup float K_buf[CHUNK][128];
    threadgroup float A_mat[CHUNK][CHUNK];
    threadgroup float T_inv[CHUNK][CHUNK];
    threadgroup float rhs_buf[CHUNK][16];
    threadgroup float delta_buf[CHUNK][16];
    threadgroup float g_cum[CHUNK];
    threadgroup float beta_buf[CHUNK];

    // Load initial [16, 128] tile of S[dv, dk] into registers.
    float S[4][4];
    for (int r = 0; r < 4; ++r) {
        uint dv = dv_base + sg * 4u + uint(r);
        ulong s_row = (ulong(bhv) * ulong(Dv) + ulong(dv)) * 128ul;
        for (int c = 0; c < 4; ++c) {
            uint dk = lane * 4u + uint(c);
            S[r][c] = static_cast<float>(state_in[s_row + ulong(dk)]);
        }
    }

    for (int t0 = 0; t0 < T; t0 += CHUNK) {
        int len = min(CHUNK, T - t0);

        // 1. Load K[t0..t0+len], beta[t0..t0+len], and log(g) into SRAM.
        for (int i = 0; i < len; ++i) {
            ulong k_base = ((ulong(b) * ulong(T) + ulong(t0 + i)) * ulong(Hk) + ulong(hk)) * 128ul;
            K_buf[i][tid] = static_cast<float>(k[k_base + ulong(tid)]);
        }
        if (tid < uint(len)) {
            ulong g_idx = (ulong(b) * ulong(T) + ulong(t0) + ulong(tid)) * ulong(Hv) + ulong(hv);
            beta_buf[tid] = static_cast<float>(beta[g_idx]);
            float g_val = max(static_cast<float>(g[g_idx]), 1e-30f);
            g_cum[tid] = max(log(g_val), -30.0f);
        }
        for (uint idx = tid; idx < uint(CHUNK * CHUNK); idx += 128u) {
            A_mat[idx / uint(CHUNK)][idx % uint(CHUNK)] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Inclusive prefix sum over log(g) inside chunk.
        if (sg == 0u) {
            float lg = (lane < uint(len)) ? g_cum[lane] : 0.0f;
            float cs = simd_prefix_exclusive_sum(lg) + lg;
            if (lane < uint(len)) {
                g_cum[lane] = cs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Strictly lower-triangular A_mat[i][j] = beta[i] * exp(g_cum[i]-g_cum[j]) * (K_i . K_j).
        for (int i = int(sg); i < len; i += 4) {
            float ki_reg[4];
            for (int c = 0; c < 4; ++c) {
                ki_reg[c] = K_buf[i][int(lane) * 4 + c];
            }
            float bi = beta_buf[i];
            float gi = g_cum[i];
            for (int j = 0; j < i; ++j) {
                float dot = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    dot = fma(ki_reg[c], K_buf[j][int(lane) * 4 + c], dot);
                }
                dot = simd_sum(dot);
                if (lane == 0u) {
                    A_mat[i][j] = bi * exp(gi - g_cum[j]) * dot;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Forward substitution T_inv = (I + A_mat)^{-1} (1 column per lane in sg 0).
        if (sg == 0u) {
            for (int i = 0; i < len; ++i) {
                if (int(lane) < i) {
                    float acc = 0.0f;
                    for (int m = int(lane); m < i; ++m) {
                        acc = fma(A_mat[i][m], T_inv[m][lane], acc);
                    }
                    T_inv[i][lane] = -acc;
                } else {
                    T_inv[i][lane] = (int(lane) == i) ? 1.0f : 0.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. rhs_buf[i][dv] = beta[i] * (v[i] - exp(g_cum[i]) * (K_i . S_old[dv])).
        for (int i = 0; i < len; ++i) {
            float k_reg[4];
            for (int c = 0; c < 4; ++c) {
                k_reg[c] = K_buf[i][int(lane) * 4 + c];
            }
            float gi_exp = exp(g_cum[i]);
            float bi = beta_buf[i];
            ulong v_base = ((ulong(b) * ulong(T) + ulong(t0 + i)) * ulong(Hv) + ulong(hv)) * ulong(Dv);
            for (int r = 0; r < 4; ++r) {
                float dot = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    dot = fma(k_reg[c], S[r][c], dot);
                }
                dot = simd_sum(dot) * gi_exp;
                if (lane == 0u) {
                    uint dvl = sg * 4u + uint(r);
                    float vv = static_cast<float>(v[v_base + ulong(dv_base + dvl)]);
                    rhs_buf[i][dvl] = bi * (vv - dot);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. delta_buf = T_inv @ rhs_buf.
        for (uint idx = tid; idx < uint(len * 16); idx += 128u) {
            uint i = idx / 16u;
            uint dvl = idx % 16u;
            float acc = 0.0f;
            for (uint j = 0u; j <= i; ++j) {
                acc = fma(T_inv[i][j], rhs_buf[j][dvl], acc);
            }
            delta_buf[i][dvl] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6a. Inter-chunk output (rhs_buf reuse) and QK_decay (A_mat reuse) BEFORE overwriting S.
        for (int i = 0; i < len; ++i) {
            ulong q_base = ((ulong(b) * ulong(T) + ulong(t0 + i)) * ulong(Hk) + ulong(hk)) * 128ul;
            float q_reg[4];
            for (int c = 0; c < 4; ++c) {
                q_reg[c] = static_cast<float>(q[q_base + ulong(lane) * 4ul + ulong(c)]);
            }
            float gi = g_cum[i];
            float gi_exp = exp(gi);
            for (int r = 0; r < 4; ++r) {
                float dot = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    dot = fma(q_reg[c], S[r][c], dot);
                }
                dot = simd_sum(dot) * gi_exp;
                if (lane == 0u) {
                    rhs_buf[i][sg * 4u + uint(r)] = dot;
                }
            }
            for (int j = int(sg); j <= i; j += 4) {
                float dot = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    dot = fma(q_reg[c], K_buf[j][int(lane) * 4 + c], dot);
                }
                dot = simd_sum(dot);
                if (lane == 0u) {
                    A_mat[i][j] = exp(gi - g_cum[j]) * dot;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6b. Write y[t0..t0+len] = y_inter + QK_decay @ delta_buf.
        for (uint idx = tid; idx < uint(len * 16); idx += 128u) {
            uint i = idx / 16u;
            uint dvl = idx % 16u;
            float acc = rhs_buf[i][dvl];
            for (uint j = 0u; j <= i; ++j) {
                acc = fma(A_mat[i][j], delta_buf[j][dvl], acc);
            }
            ulong y_base = ((ulong(b) * ulong(T) + ulong(t0 + int(i))) * ulong(Hv) + ulong(hv)) * ulong(Dv);
            y[y_base + ulong(dv_base + dvl)] = static_cast<InT>(acc);
        }

        // 7. State update: S = exp(g_end) * S + sum_{i < len} (exp(g_end - g_cum[i]) * delta[i]) * K[i].
        float g_end = g_cum[len - 1];
        float g_end_exp = exp(g_end);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                S[r][c] *= g_end_exp;
            }
        }
        for (int i = 0; i < len; ++i) {
            float g_tail = exp(g_end - g_cum[i]);
            float k_scaled[4];
            for (int c = 0; c < 4; ++c) {
                k_scaled[c] = K_buf[i][int(lane) * 4 + c] * g_tail;
            }
            for (int r = 0; r < 4; ++r) {
                float d = delta_buf[i][sg * 4u + uint(r)];
                for (int c = 0; c < 4; ++c) {
                    S[r][c] = fma(d, k_scaled[c], S[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 8. Store final state [B, Hv, Dv, Dk].
    for (int r = 0; r < 4; ++r) {
        uint dv = dv_base + sg * 4u + uint(r);
        ulong s_row = (ulong(bhv) * ulong(Dv) + ulong(dv)) * 128ul;
        for (int c = 0; c < 4; ++c) {
            uint dk = lane * 4u + uint(c);
            state_out[s_row + ulong(dk)] = static_cast<StateT>(S[r][c]);
        }
    }
"#;

fn gdn_chunk_scan_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_gdn_chunk_scan",
            &["q", "k", "v", "g", "beta", "state_in"],
            &["y", "state_out"],
            GDN_CHUNK_SCAN_SOURCE,
            HEADER,
        )
        .expect("pmetal_gdn_chunk_scan kernel source has no NUL byte")
    })
}

/// Fused block-32 WY chunkwise GDN prefill kernel.
///
/// Matches [`crate::nn::gated_delta::gated_delta_with_gates`] shapes:
/// * `q`, `k`: `[B, T, Hk, Dk]` (`Dk == 128`)
/// * `v`: `[B, T, Hv, Dv]` (`Dv == 128`)
/// * `g`, `beta`: `[B, T, Hv]` (`g` in positive `exp(log_g)` space)
/// * `state`: `[B, Hv, Dv, Dk]`
pub fn gdn_chunk_prefill(
    q: &InlineArray,
    k: &InlineArray,
    v: &InlineArray,
    g: &InlineArray,
    beta: &InlineArray,
    state: &InlineArray,
) -> RuntimeResult<(InlineArray, InlineArray)> {
    if q.ndim() != 4
        || k.ndim() != 4
        || v.ndim() != 4
        || g.ndim() != 3
        || beta.ndim() != 3
        || state.ndim() != 4
    {
        return Err(RuntimeError::CxxException(
            "gdn_chunk_prefill expects q/k/v/state 4D and g/beta 3D".to_string(),
        ));
    }
    let b = q.dim(0);
    let t = q.dim(1);
    let hk = q.dim(2);
    let dk = q.dim(3);
    let hv = v.dim(2);
    let dv = v.dim(3);
    if dk != 128 || dv != 128 {
        return Err(RuntimeError::CxxException(format!(
            "gdn_chunk_prefill requires Dk == 128 and Dv == 128, got Dk={dk}, Dv={dv}"
        )));
    }
    if hk <= 0 || hv <= 0 || hv % hk != 0 {
        return Err(RuntimeError::CxxException(format!(
            "gdn_chunk_prefill requires Hv ({hv}) > 0 divisible by Hk ({hk}) > 0"
        )));
    }
    if k.shape() != [b, t, hk, dk]
        || v.shape() != [b, t, hv, dv]
        || g.shape() != [b, t, hv]
        || beta.shape() != [b, t, hv]
        || state.shape() != [b, hv, dv, dk]
    {
        return Err(RuntimeError::CxxException(format!(
            "gdn_chunk_prefill shape mismatch: q={:?}, k={:?}, v={:?}, g={:?}, beta={:?}, state={:?}",
            q.shape(),
            k.shape(),
            v.shape(),
            g.shape(),
            beta.shape(),
            state.shape()
        )));
    }
    let in_dtype = q.dtype();
    if b <= 0 || t <= 0 {
        return Ok((
            InlineArray::zeros(&[b.max(0), t.max(0), hv, dv], in_dtype.as_i32()),
            state.clone(),
        ));
    }

    if q.is_tracer()
        || k.is_tracer()
        || v.is_tracer()
        || g.is_tracer()
        || beta.is_tracer()
        || state.is_tracer()
    {
        return Err(RuntimeError::CxxException(
            "gdn_chunk_prefill does not support autograd tracers; use gated_delta_ops fallback"
                .to_string(),
        ));
    }

    let state_dtype = state.dtype();
    let k = if k.dtype() == in_dtype {
        k.clone()
    } else {
        k.as_dtype(in_dtype.as_i32())
    };
    let v = if v.dtype() == in_dtype {
        v.clone()
    } else {
        v.as_dtype(in_dtype.as_i32())
    };
    let n_dv_tiles = dv / 16;

    let mut outputs = gdn_chunk_scan_kernel().call(
        &[q, &k, &v, g, beta, state],
        &[(&[b, t, hv, dv], in_dtype), (&[b, hv, dv, dk], state_dtype)],
        [32, 4 * n_dv_tiles, b * hv],
        [32, 4, 1],
        &[
            ("InT", TemplateArg::Dtype(in_dtype)),
            ("StateT", TemplateArg::Dtype(state_dtype)),
        ],
    )?;
    if outputs.len() != 2 {
        return Err(RuntimeError::CxxException(
            "gdn_chunk_prefill expected 2 outputs".to_string(),
        ));
    }
    let state_out = outputs.pop().ok_or_else(|| {
        RuntimeError::CxxException("gdn_chunk_prefill missing state output".to_string())
    })?;
    let y = outputs.pop().ok_or_else(|| {
        RuntimeError::CxxException("gdn_chunk_prefill missing y output".to_string())
    })?;
    Ok((y, state_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::Dtype;
    use crate::nn::gated_delta::gated_delta_ops;

    fn make_test_inputs(
        b: i32,
        t: i32,
        hk: i32,
        hv: i32,
        d: i32,
        dtype: Dtype,
    ) -> (
        InlineArray,
        InlineArray,
        InlineArray,
        InlineArray,
        InlineArray,
        InlineArray,
    ) {
        let q_len = (b * t * hk * d) as usize;
        let v_len = (b * t * hv * d) as usize;
        let g_len = (b * t * hv) as usize;
        let s_len = (b * hv * d * d) as usize;

        let q_data: Vec<f32> = (0..q_len)
            .map(|i| ((i as f32 * 0.13).sin()) * 0.08)
            .collect();
        let k_data: Vec<f32> = (0..q_len)
            .map(|i| ((i as f32 * 0.17).cos()) * 0.08)
            .collect();
        let v_data: Vec<f32> = (0..v_len)
            .map(|i| ((i as f32 * 0.11).sin()) * 0.25)
            .collect();
        let g_data: Vec<f32> = (0..g_len)
            .map(|i| 0.85 + 0.14 * ((i as f32 * 0.19).cos()).abs())
            .collect();
        let beta_data: Vec<f32> = (0..g_len)
            .map(|i| 0.1 + 0.4 * ((i as f32 * 0.23).sin()).abs())
            .collect();
        let s_data: Vec<f32> = (0..s_len)
            .map(|i| ((i as f32 * 0.07).sin()) * 0.05)
            .collect();

        (
            InlineArray::from_slice(&q_data, &[b, t, hk, d]).as_dtype(dtype.as_i32()),
            InlineArray::from_slice(&k_data, &[b, t, hk, d]).as_dtype(dtype.as_i32()),
            InlineArray::from_slice(&v_data, &[b, t, hv, d]).as_dtype(dtype.as_i32()),
            InlineArray::from_slice(&g_data, &[b, t, hv]).as_dtype(Dtype::Float32.as_i32()),
            InlineArray::from_slice(&beta_data, &[b, t, hv]).as_dtype(Dtype::Float32.as_i32()),
            InlineArray::from_slice(&s_data, &[b, hv, d, d]).as_dtype(Dtype::Float32.as_i32()),
        )
    }

    #[test]
    fn packed_gdn_matches_metal_output_and_recurrent_state() {
        if !crate::inline_array::metal_available() {
            return;
        }
        for dtype in [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            for (b, t, hk, hv) in [(2, 65, 1, 4), (1, 257, 2, 2), (1, 2048, 2, 4)] {
                let (q, k, v, g, beta, state) = make_test_inputs(b, t, hk, hv, 128, dtype);
                let beta = beta.as_dtype(dtype.as_i32());
                let (y, s) = crate::gdn_packed::prefill(&q, &k, &v, &g, &beta, &state).unwrap();
                let (yr, sr) = InlineArray::gdn_metal_step(&q, &k, &v, &g, &beta, &state, t);
                for (name, mut got, mut reference) in [("y", y, yr), ("state", s, sr)] {
                    assert_eq!(got.shape(), reference.shape());
                    assert_eq!(got.dtype(), reference.dtype());
                    let a = got.to_f32_vec(got.size()).unwrap();
                    let r = reference.to_f32_vec(reference.size()).unwrap();
                    for (i, (x, expected)) in a.iter().zip(&r).enumerate() {
                        assert!(
                            x.is_finite() && x.to_bits() == expected.to_bits(),
                            "{name}[{i}] {dtype:?} T={t} got {x}, expected {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gdn_chunk_prefill_matches_reference_across_chunk_boundaries_and_gqa() {
        for &(b, t, hk, hv) in &[(1, 64, 2, 4), (1, 97, 2, 4), (2, 160, 1, 2)] {
            let (q, k, v, g, beta, state) = make_test_inputs(b, t, hk, hv, 128, Dtype::Float32);

            let (y_chunk, s_chunk) = gdn_chunk_prefill(&q, &k, &v, &g, &beta, &state).unwrap();
            let (y_ref, s_ref) =
                gated_delta_ops(&q, &k, &v, &g, &beta, Some(&state), None).unwrap();

            let y_diff = y_chunk
                .subtract(&y_ref)
                .abs()
                .max_axis(0, false)
                .max_axis(0, false)
                .max_axis(0, false)
                .max_axis(0, false);
            let s_diff = s_chunk
                .subtract(&s_ref)
                .abs()
                .max_axis(0, false)
                .max_axis(0, false)
                .max_axis(0, false)
                .max_axis(0, false);
            y_diff.eval();
            s_diff.eval();

            let y_err = y_diff.item::<f32>();
            let s_err = s_diff.item::<f32>();
            assert!(
                y_err < 1e-4,
                "y parity failed for (b={b}, t={t}, hk={hk}, hv={hv}): max_err={y_err}"
            );
            assert!(
                s_err < 1e-4,
                "state parity failed for (b={b}, t={t}, hk={hk}, hv={hv}): max_err={s_err}"
            );
        }
    }

    #[test]
    #[ignore = "GPU microbenchmark; run explicitly with --ignored --nocapture"]
    fn gdn_chunk_prefill_vs_metal_step_benchmark() {
        let iters = 10;
        for &t in &[64i32, 256, 1024, 4096] {
            let (q, k, v, g, beta, state) = make_test_inputs(1, t, 4, 16, 128, Dtype::Float16);

            // Warmup both kernels.
            let (yc, sc) = gdn_chunk_prefill(&q, &k, &v, &g, &beta, &state).unwrap();
            yc.eval();
            sc.eval();
            let (ym, sm) = InlineArray::gdn_metal_step(&q, &k, &v, &g, &beta, &state, t);
            ym.eval();
            sm.eval();

            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let (yc, sc) = gdn_chunk_prefill(&q, &k, &v, &g, &beta, &state).unwrap();
                yc.eval();
                sc.eval();
            }
            let chunk_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                let (ym, sm) = InlineArray::gdn_metal_step(&q, &k, &v, &g, &beta, &state, t);
                ym.eval();
                sm.eval();
            }
            let step_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            eprintln!(
                "[GDN BENCH T={t:4}] gdn_chunk_prefill={chunk_ms:.3} ms | gdn_metal_step={step_ms:.3} ms"
            );
        }
    }
}
