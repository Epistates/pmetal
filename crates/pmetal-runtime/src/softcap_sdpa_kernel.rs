//! Fused online-softmax softcapped attention Metal kernels.
//!
//! Computes decode (`Lq == 1`, including two-pass Split-K FlashDecoding for
//! `effective_len >= 512`) and tiled prefill (`Lq > 1`) grouped-query
//! attention with logit softcapping (`cap * tanh((Q · K^T * scale) / cap)`)
//! directly over strided `[B, Hk, 0..Lk, D]` KV tensors without copying or
//! materializing `[B, H, Lq, Lk]` score matrices.

use crate::compat::{Array, Dtype, Exception};
use crate::{MetalKernel, TemplateArg};
use std::sync::OnceLock;

const HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

const PREFILL_HEADER: &str = r#"
#pragma METAL fp contract(off)
#include <metal_simdgroup_matrix>
"#;

const SOFTCAP_SDPA_DECODE_SOURCE: &str = r#"
    constexpr int n_per_t = D / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint h = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;
    uint H = uint(Hk) * uint(Group);
    if (h >= H) {
        return;
    }
    uint hk = h / uint(Group);
    int lk = k_shape[2];
    if (lk <= 0) {
        return;
    }

    float scale = params[0];
    float cap = params[1];

    int64_t q_base = int64_t(b) * q_strides[0] + int64_t(h) * q_strides[1];
    int64_t q_d_stride = q_strides[3];
    int64_t k_head_base = int64_t(b) * k_strides[0] + int64_t(hk) * k_strides[1];
    int64_t k_t_stride = k_strides[2];
    int64_t k_d_stride = k_strides[3];
    int64_t v_head_base = int64_t(b) * v_strides[0] + int64_t(hk) * v_strides[1];
    int64_t v_t_stride = v_strides[2];
    int64_t v_d_stride = v_strides[3];

    float q_reg[n_per_t];
    float acc[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        int s_idx = n_per_t * int(lane) + i;
        q_reg[i] = static_cast<float>(q[q_base + int64_t(s_idx) * q_d_stride]);
        acc[i] = 0.0f;
    }

    int start_t = 0;
    if (Window > 0 && lk > Window) {
        start_t = lk - Window;
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (int t = start_t; t < lk; ++t) {
        int64_t k_base = k_head_base + int64_t(t) * k_t_stride;
        float partial = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            int s_idx = n_per_t * int(lane) + i;
            partial += q_reg[i] * static_cast<float>(k[k_base + int64_t(s_idx) * k_d_stride]);
        }
        float dot = simd_sum(partial) * scale;
        float score = cap * tanh(dot / cap);
        float m_new = max(m, score);
        float alpha = (t == start_t) ? 0.0f : exp(m - m_new);
        float p = exp(score - m_new);
        l = l * alpha + p;
        int64_t v_base = v_head_base + int64_t(t) * v_t_stride;
        for (int i = 0; i < n_per_t; ++i) {
            int s_idx = n_per_t * int(lane) + i;
            acc[i] = acc[i] * alpha + p * static_cast<float>(v[v_base + int64_t(s_idx) * v_d_stride]);
        }
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint out_base = (b * H + h) * uint(D);
    for (int i = 0; i < n_per_t; ++i) {
        int s_idx = n_per_t * int(lane) + i;
        out[out_base + uint(s_idx)] = static_cast<T>(acc[i] * inv_l);
    }
"#;

const SOFTCAP_SDPA_SPLIT_SOURCE: &str = r#"
    constexpr int n_per_t = D / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint h = thread_position_in_grid.y;
    uint bz = thread_position_in_grid.z;
    uint H = uint(Hk) * uint(Group);
    if (h >= H) {
        return;
    }
    uint b = bz / uint(Splits);
    uint split_idx = bz % uint(Splits);
    uint hk = h / uint(Group);
    int lk = k_shape[2];

    int window_start = (Window > 0 && lk > Window) ? (lk - Window) : 0;
    int len = max(0, lk - window_start);
    int chunk = (len + Splits - 1) / Splits;
    int start_t = window_start + int(split_idx) * chunk;
    int end_t = min(lk, start_t + chunk);

    uint ml_idx = (b * H + h) * uint(Splits) + split_idx;
    uint po_base = ml_idx * uint(D);

    if (start_t >= end_t) {
        if (lane == 0) {
            partial_m[ml_idx] = -INFINITY;
            partial_l[ml_idx] = 0.0f;
        }
        for (int i = 0; i < n_per_t; ++i) {
            int s_idx = n_per_t * int(lane) + i;
            partial_out[po_base + uint(s_idx)] = 0.0f;
        }
        return;
    }

    float scale = params[0];
    float cap = params[1];

    int64_t q_base = int64_t(b) * q_strides[0] + int64_t(h) * q_strides[1];
    int64_t q_d_stride = q_strides[3];
    int64_t k_head_base = int64_t(b) * k_strides[0] + int64_t(hk) * k_strides[1];
    int64_t k_t_stride = k_strides[2];
    int64_t k_d_stride = k_strides[3];
    int64_t v_head_base = int64_t(b) * v_strides[0] + int64_t(hk) * v_strides[1];
    int64_t v_t_stride = v_strides[2];
    int64_t v_d_stride = v_strides[3];

    float q_reg[n_per_t];
    float acc[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        int s_idx = n_per_t * int(lane) + i;
        q_reg[i] = static_cast<float>(q[q_base + int64_t(s_idx) * q_d_stride]);
        acc[i] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (int t = start_t; t < end_t; ++t) {
        int64_t k_base = k_head_base + int64_t(t) * k_t_stride;
        float partial = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            int s_idx = n_per_t * int(lane) + i;
            partial += q_reg[i] * static_cast<float>(k[k_base + int64_t(s_idx) * k_d_stride]);
        }
        float dot = simd_sum(partial) * scale;
        float score = cap * tanh(dot / cap);
        float m_new = max(m, score);
        float alpha = (t == start_t) ? 0.0f : exp(m - m_new);
        float p = exp(score - m_new);
        l = l * alpha + p;
        int64_t v_base = v_head_base + int64_t(t) * v_t_stride;
        for (int i = 0; i < n_per_t; ++i) {
            int s_idx = n_per_t * int(lane) + i;
            acc[i] = acc[i] * alpha + p * static_cast<float>(v[v_base + int64_t(s_idx) * v_d_stride]);
        }
        m = m_new;
    }

    if (lane == 0) {
        partial_m[ml_idx] = m;
        partial_l[ml_idx] = l;
    }
    for (int i = 0; i < n_per_t; ++i) {
        int s_idx = n_per_t * int(lane) + i;
        partial_out[po_base + uint(s_idx)] = acc[i];
    }
"#;

const SOFTCAP_SDPA_REDUCE_SOURCE: &str = r#"
    constexpr int n_per_t = D / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint h = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;
    uint H = uint(Hk) * uint(Group);
    if (h >= H) {
        return;
    }

    uint ml_base = (b * H + h) * uint(Splits);

    float m_global = -INFINITY;
    for (int s = 0; s < Splits; ++s) {
        if (partial_l[ml_base + uint(s)] > 0.0f) {
            m_global = max(m_global, partial_m[ml_base + uint(s)]);
        }
    }

    float l_global = 0.0f;
    float acc[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        acc[i] = 0.0f;
    }

    for (int s = 0; s < Splits; ++s) {
        uint ml_idx = ml_base + uint(s);
        float ls = partial_l[ml_idx];
        if (ls > 0.0f) {
            float w = exp(partial_m[ml_idx] - m_global);
            l_global += w * ls;
            uint po_base = ml_idx * uint(D);
            for (int i = 0; i < n_per_t; ++i) {
                int s_idx = n_per_t * int(lane) + i;
                acc[i] += w * partial_out[po_base + uint(s_idx)];
            }
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    uint out_base = (b * H + h) * uint(D);
    for (int i = 0; i < n_per_t; ++i) {
        int s_idx = n_per_t * int(lane) + i;
        out[out_base + uint(s_idx)] = static_cast<T>(acc[i] * inv_l);
    }
"#;

const SOFTCAP_SDPA_PREFILL_SOURCE: &str = r#"
    constexpr int BQ = 16;
    constexpr int BK = (D <= 128) ? 16 : 8;
    constexpr int n_per_t = D / 32;

    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    int q_block_start = int(threadgroup_position_in_grid.y) * BQ;
    int sg_q_start = q_block_start + int(sg) * 8;
    uint bh = thread_position_in_grid.z;
    uint H = uint(Hk) * uint(Group);

    int b_count = q_shape[0];
    int lq = q_shape[2];
    int lk = k_shape[2];
    if (bh >= uint(b_count) * H || lk <= 0) {
        return;
    }
    uint b = bh / H;
    uint h = bh % H;
    uint hk = h / uint(Group);

    float scale = params[0];
    float cap = params[1];

    int64_t q_head_base = int64_t(b) * q_strides[0] + int64_t(h) * q_strides[1];
    int64_t q_t_stride = q_strides[2];
    int64_t q_d_stride = q_strides[3];
    int64_t k_head_base = int64_t(b) * k_strides[0] + int64_t(hk) * k_strides[1];
    int64_t k_t_stride = k_strides[2];
    int64_t k_d_stride = k_strides[3];
    int64_t v_head_base = int64_t(b) * v_strides[0] + int64_t(hk) * v_strides[1];
    int64_t v_t_stride = v_strides[2];
    int64_t v_d_stride = v_strides[3];

    threadgroup float q_tile[BQ][D];
    threadgroup float kv_tile[BK][D];
    threadgroup float s_tile[BQ][BK];
    threadgroup float o_scratch[2][8][8];
    threadgroup float row_m_sg[2][8];
    threadgroup float row_l_sg[2][8];
    threadgroup float row_alpha_sg[2][8];

    for (int r = int(sg); r < BQ; r += 2) {
        int qr = q_block_start + r;
        int64_t q_base = q_head_base + int64_t(qr) * q_t_stride;
        for (int i = 0; i < n_per_t; ++i) {
            int c = n_per_t * int(lane) + i;
            q_tile[r][c] = (qr < lq) ? static_cast<float>(q[q_base + int64_t(c) * q_d_stride]) : 0.0f;
        }
    }
    if (lane < 8) {
        row_m_sg[sg][lane] = -INFINITY;
        row_l_sg[sg][lane] = 0.0f;
        row_alpha_sg[sg][lane] = 1.0f;
    }

    simdgroup_float8x8 o_frag[D / 8];
    for (int d8 = 0; d8 < (D / 8); ++d8) {
        o_frag[d8] = simdgroup_float8x8(0);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int offset = lk - lq;
    int q_block_first = min(q_block_start, lq - 1);
    int q_block_last = min(q_block_start + BQ - 1, lq - 1);
    int block_end_t = (Causal != 0 || Window > 0) ? min(lk, max(0, offset + q_block_last + 1)) : lk;
    int block_start_t = (Window > 0) ? max(0, offset + q_block_first + 1 - Window) : 0;

    for (int t_tile = block_start_t; t_tile < block_end_t; t_tile += BK) {
        int tile_len = min(BK, block_end_t - t_tile);
        for (int r = int(sg); r < BK; r += 2) {
            if (r < tile_len) {
                int64_t k_base = k_head_base + int64_t(t_tile + r) * k_t_stride;
                for (int i = 0; i < n_per_t; ++i) {
                    int c = n_per_t * int(lane) + i;
                    kv_tile[r][c] = static_cast<float>(k[k_base + int64_t(c) * k_d_stride]);
                }
            } else {
                for (int i = 0; i < n_per_t; ++i) {
                    int c = n_per_t * int(lane) + i;
                    kv_tile[r][c] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k8 = 0; k8 < (BK / 8); ++k8) {
            simdgroup_float8x8 s_frag(0);
            for (int d8 = 0; d8 < (D / 8); ++d8) {
                simdgroup_float8x8 q_frag;
                simdgroup_float8x8 k_frag;
                simdgroup_load(q_frag, &q_tile[int(sg) * 8][d8 * 8], D);
                simdgroup_load(k_frag, &kv_tile[k8 * 8][d8 * 8], D, ulong2(0), true);
                simdgroup_multiply_accumulate(s_frag, q_frag, k_frag, s_frag);
            }
            simdgroup_store(s_frag, &s_tile[int(sg) * 8][k8 * 8], BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 8) {
            int r = int(lane);
            int qr = sg_q_start + r;
            int q_end_t = (Causal != 0 || Window > 0) ? min(lk, max(0, offset + qr + 1)) : lk;
            int q_start_t = (Window > 0) ? max(0, offset + qr + 1 - Window) : 0;

            float tile_m = -INFINITY;
            float row_scores[BK];
            for (int j = 0; j < BK; ++j) {
                int t = t_tile + j;
                bool valid = (qr < lq) && (j < tile_len) && (t >= q_start_t) && (t < q_end_t);
                if (valid) {
                    float sc = cap * tanh((s_tile[int(sg) * 8 + r][j] * scale) / cap);
                    row_scores[j] = sc;
                    tile_m = max(tile_m, sc);
                } else {
                    row_scores[j] = -INFINITY;
                }
            }

            float prev_m = row_m_sg[sg][r];
            float prev_l = row_l_sg[sg][r];
            bool has_valid = (tile_m > -INFINITY);
            float m_new = has_valid ? max(prev_m, tile_m) : prev_m;
            float alpha = (has_valid && prev_m > -INFINITY) ? exp(prev_m - m_new) : 1.0f;

            float tile_l = 0.0f;
            for (int j = 0; j < BK; ++j) {
                float sc = row_scores[j];
                float pj = (sc > -INFINITY) ? exp(sc - m_new) : 0.0f;
                s_tile[int(sg) * 8 + r][j] = pj;
                tile_l += pj;
            }
            row_m_sg[sg][r] = m_new;
            row_l_sg[sg][r] = prev_l * alpha + tile_l;
            row_alpha_sg[sg][r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = int(sg); r < BK; r += 2) {
            if (r < tile_len) {
                int64_t v_base = v_head_base + int64_t(t_tile + r) * v_t_stride;
                for (int i = 0; i < n_per_t; ++i) {
                    int c = n_per_t * int(lane) + i;
                    kv_tile[r][c] = static_cast<float>(v[v_base + int64_t(c) * v_d_stride]);
                }
            } else {
                for (int i = 0; i < n_per_t; ++i) {
                    int c = n_per_t * int(lane) + i;
                    kv_tile[r][c] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool needs_rescale = false;
        for (int r = 0; r < 8; ++r) {
            if (row_alpha_sg[sg][r] != 1.0f) {
                needs_rescale = true;
            }
        }

        for (int d8 = 0; d8 < (D / 8); ++d8) {
            if (needs_rescale) {
                simdgroup_store(o_frag[d8], &o_scratch[sg][0][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                int r0 = int(lane) >> 3;
                int c0 = int(lane) & 7;
                o_scratch[sg][r0][c0] *= row_alpha_sg[sg][r0];
                o_scratch[sg][r0 + 4][c0] *= row_alpha_sg[sg][r0 + 4];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(o_frag[d8], &o_scratch[sg][0][0], 8);
            }
            for (int k8 = 0; k8 < (BK / 8); ++k8) {
                simdgroup_float8x8 p_frag;
                simdgroup_float8x8 v_frag;
                simdgroup_load(p_frag, &s_tile[int(sg) * 8][k8 * 8], BK);
                simdgroup_load(v_frag, &kv_tile[k8 * 8][d8 * 8], D);
                simdgroup_multiply_accumulate(o_frag[d8], p_frag, v_frag, o_frag[d8]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int d8 = 0; d8 < (D / 8); ++d8) {
        simdgroup_store(o_frag[d8], &o_scratch[sg][0][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int pass = 0; pass < 2; ++pass) {
            int r = (pass * 4) + (int(lane) >> 3);
            int c = int(lane) & 7;
            int qr = sg_q_start + r;
            if (qr < lq) {
                float rl = row_l_sg[sg][r];
                float inv_l = (rl > 0.0f) ? (1.0f / rl) : 0.0f;
                uint out_base = (bh * uint(lq) + uint(qr)) * uint(D);
                out[out_base + uint(d8 * 8 + c)] = static_cast<T>(o_scratch[sg][r][c] * inv_l);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"#;

const PREFILL_BQ: i32 = 16;

/// Effective attended sequence length at which two-pass Split-K FlashDecoding
/// engages instead of the single-pass kernel.
const SPLIT_K_THRESHOLD: i32 = 512;

fn softcap_sdpa_decode_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_sdpa_softcap_decode_strided",
            &["q", "k", "v", "params"],
            &["out"],
            SOFTCAP_SDPA_DECODE_SOURCE,
            HEADER,
        )
        .expect("pmetal_sdpa_softcap_decode_strided MetalKernel definition")
        .allow_strided_inputs()
    })
}

fn softcap_sdpa_split_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_sdpa_softcap_decode_split",
            &["q", "k", "v", "params"],
            &["partial_out", "partial_m", "partial_l"],
            SOFTCAP_SDPA_SPLIT_SOURCE,
            HEADER,
        )
        .expect("pmetal_sdpa_softcap_decode_split MetalKernel definition")
        .allow_strided_inputs()
    })
}

fn softcap_sdpa_reduce_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_sdpa_softcap_decode_reduce",
            &["partial_out", "partial_m", "partial_l"],
            &["out"],
            SOFTCAP_SDPA_REDUCE_SOURCE,
            HEADER,
        )
        .expect("pmetal_sdpa_softcap_decode_reduce MetalKernel definition")
    })
}

fn softcap_sdpa_prefill_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_sdpa_softcap_prefill",
            &["q", "k", "v", "params"],
            &["out"],
            SOFTCAP_SDPA_PREFILL_SOURCE,
            PREFILL_HEADER,
        )
        .expect("pmetal_sdpa_softcap_prefill MetalKernel definition")
        .allow_strided_inputs()
    })
}

fn is_supported_dtype(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16)
}

fn common_shapes_valid(queries: &Array, keys: &Array, values: &Array, cap: f32) -> bool {
    if !(cap > 0.0 && cap.is_finite()) {
        return false;
    }
    if queries.is_tracer() || keys.is_tracer() || values.is_tracer() {
        return false;
    }
    if queries.ndim() != 4 || keys.ndim() != 4 || values.ndim() != 4 {
        return false;
    }
    let dtype = queries.dtype();
    if !is_supported_dtype(dtype) || keys.dtype() != dtype || values.dtype() != dtype {
        return false;
    }

    let b = queries.dim(0);
    let h = queries.dim(1);
    let d = queries.dim(3);
    let hk = keys.dim(1);
    let lk = keys.dim(2);

    if b <= 0 || h <= 0 || lk <= 0 {
        return false;
    }
    if d <= 0 || d > 256 || d % 32 != 0 {
        return false;
    }
    if hk <= 0 || h < hk || h % hk != 0 {
        return false;
    }
    values.dim(0) == b
        && keys.dim(0) == b
        && values.dim(1) == hk
        && values.dim(2) == lk
        && keys.dim(3) == d
        && values.dim(3) == d
}

/// Returns `true` when `queries`, `keys`, and `values` satisfy the fused
/// softcapped decode attention kernel constraints (`[B, H, 1, D]`, GQA, `D`
/// multiple of 32 up to 256, non-tracer float arrays, positive finite `cap`).
pub(crate) fn can_use(queries: &Array, keys: &Array, values: &Array, cap: f32) -> bool {
    common_shapes_valid(queries, keys, values, cap) && queries.dim(2) == 1
}

/// Returns `true` when `queries`, `keys`, and `values` satisfy the fused
/// softcapped prefill attention kernel constraints (`Lq > 1`, `Lk >= Lq` when
/// causal/windowed, GQA, `D` multiple of 32 up to 256, non-tracer floats).
pub(crate) fn can_use_prefill(
    queries: &Array,
    keys: &Array,
    values: &Array,
    cap: f32,
    causal: bool,
    window: Option<i32>,
) -> bool {
    if !common_shapes_valid(queries, keys, values, cap) {
        return false;
    }
    let lq = queries.dim(2);
    let lk = keys.dim(2);
    if lq <= 1 {
        return false;
    }
    if window.is_some_and(|w| w <= 0) {
        return false;
    }
    if (causal || window.is_some()) && lk < lq {
        return false;
    }
    true
}

/// Fused online-softmax softcapped decode SDPA for `Lq == 1`.
///
/// `window = None` attends to all `0..Lk` keys; `window = Some(w)` (with
/// `w > 0`) attends to `[max(0, Lk - w), Lk)`. Automatically selects zero-copy
/// strided single-pass decode or two-pass Split-K FlashDecoding for long
/// histories (`effective_len >= 512`).
pub(crate) fn sdpa_softcap_decode(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    cap: f32,
    window: Option<i32>,
) -> Result<Array, Exception> {
    if !can_use(queries, keys, values, cap) {
        return Err(Exception::custom(
            "sdpa_softcap_decode called with unsupported shapes, dtypes, or softcap",
        ));
    }

    let b = queries.dim(0);
    let h = queries.dim(1);
    let d = queries.dim(3);
    let hk = keys.dim(1);
    let lk = keys.dim(2);
    let group = h / hk;
    let dtype = queries.dtype();
    let window_arg = window.filter(|&w| w > 0).unwrap_or(0);
    let effective_len = if window_arg > 0 {
        lk.min(window_arg)
    } else {
        lk
    };
    let params = Array::from_slice(&[scale, cap], &[2]);
    let out_shape = [b, h, 1, d];

    if effective_len >= SPLIT_K_THRESHOLD {
        let splits = ((effective_len + 255) / 256).clamp(2, 32);
        let partial_out_shape = [b, h, splits, d];
        let partial_ml_shape = [b, h, splits];
        let split_outputs = softcap_sdpa_split_kernel()
            .call(
                &[queries, keys, values, &params],
                &[
                    (&partial_out_shape[..], Dtype::Float32),
                    (&partial_ml_shape[..], Dtype::Float32),
                    (&partial_ml_shape[..], Dtype::Float32),
                ],
                [32, h, b * splits],
                [32, 1, 1],
                &[
                    ("T", TemplateArg::Dtype(dtype)),
                    ("D", TemplateArg::Int(d)),
                    ("Hk", TemplateArg::Int(hk)),
                    ("Group", TemplateArg::Int(group)),
                    ("Window", TemplateArg::Int(window_arg)),
                    ("Splits", TemplateArg::Int(splits)),
                ],
            )
            .map_err(|e| Exception::custom(e.to_string()))?;

        let mut reduce_outputs = softcap_sdpa_reduce_kernel()
            .call(
                &[&split_outputs[0], &split_outputs[1], &split_outputs[2]],
                &[(&out_shape[..], dtype)],
                [32, h, b],
                [32, 1, 1],
                &[
                    ("T", TemplateArg::Dtype(dtype)),
                    ("D", TemplateArg::Int(d)),
                    ("Hk", TemplateArg::Int(hk)),
                    ("Group", TemplateArg::Int(group)),
                    ("Splits", TemplateArg::Int(splits)),
                ],
            )
            .map_err(|e| Exception::custom(e.to_string()))?;

        return Ok(reduce_outputs
            .pop()
            .expect("pmetal_sdpa_softcap_decode_reduce returns one output"));
    }

    let mut outputs = softcap_sdpa_decode_kernel()
        .call(
            &[queries, keys, values, &params],
            &[(&out_shape[..], dtype)],
            [32, h, b],
            [32, 1, 1],
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("D", TemplateArg::Int(d)),
                ("Hk", TemplateArg::Int(hk)),
                ("Group", TemplateArg::Int(group)),
                ("Window", TemplateArg::Int(window_arg)),
            ],
        )
        .map_err(|e| Exception::custom(e.to_string()))?;

    Ok(outputs
        .pop()
        .expect("pmetal_sdpa_softcap_decode_strided returns one output"))
}

/// Fused tiled online-softmax softcapped prefill SDPA for `Lq > 1`.
///
/// `causal` applies bottom-right causal masking (`offset = Lk - Lq`), and
/// `window = Some(w)` restricts each query position `q` to keys in
/// `[max(0, offset + q + 1 - w), offset + q + 1)`. Accepts strided KV cache
/// views directly without allocating `[B, H, Lq, Lk]` score matrices.
pub(crate) fn sdpa_softcap_prefill(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    cap: f32,
    causal: bool,
    window: Option<i32>,
) -> Result<Array, Exception> {
    if !can_use_prefill(queries, keys, values, cap, causal, window) {
        return Err(Exception::custom(
            "sdpa_softcap_prefill called with unsupported shapes, dtypes, mask, or softcap",
        ));
    }

    let b = queries.dim(0);
    let h = queries.dim(1);
    let lq = queries.dim(2);
    let d = queries.dim(3);
    let hk = keys.dim(1);
    let group = h / hk;
    let dtype = queries.dtype();
    let window_arg = window.unwrap_or(0);
    let causal_arg = i32::from(causal || window_arg > 0);
    let params = Array::from_slice(&[scale, cap], &[2]);
    let out_shape = [b, h, lq, d];
    let n_q_blocks = (lq + PREFILL_BQ - 1) / PREFILL_BQ;

    let mut outputs = softcap_sdpa_prefill_kernel()
        .call(
            &[queries, keys, values, &params],
            &[(&out_shape[..], dtype)],
            [32, n_q_blocks * 2, b * h],
            [32, 2, 1],
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("D", TemplateArg::Int(d)),
                ("Hk", TemplateArg::Int(hk)),
                ("Group", TemplateArg::Int(group)),
                ("Causal", TemplateArg::Int(causal_arg)),
                ("Window", TemplateArg::Int(window_arg)),
            ],
        )
        .map_err(|e| Exception::custom(e.to_string()))?;

    Ok(outputs
        .pop()
        .expect("pmetal_sdpa_softcap_prefill returns one output"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::{nn, ops, random};
    use crate::nn::{
        AttentionMaskType, FusedAttentionConfig, create_sliding_window_mask, fused_sdpa,
    };

    fn reference_softcap_sdpa(
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        cap: f32,
        window: Option<i32>,
    ) -> Array {
        let b = queries.dim(0);
        let h = queries.dim(1);
        let lq = queries.dim(2);
        let d = queries.dim(3);
        let hk = keys.dim(1);
        let lk = keys.dim(2);
        let group = h / hk;

        let q = queries.reshape(&[b, hk, group, lq, d]);
        let k = keys.reshape(&[b, hk, 1, lk, d]);
        let v = values.reshape(&[b, hk, 1, lk, d]);

        let mut scores = q
            .as_dtype(Dtype::Float32.as_i32())
            .matmul(
                &k.as_dtype(Dtype::Float32.as_i32())
                    .transpose_axes(&[0, 1, 2, 4, 3]),
            )
            .multiply(&Array::from_f32(scale));
        scores = scores
            .divide(&Array::from_f32(cap))
            .tanh()
            .multiply(&Array::from_f32(cap));

        if let Some(w) = window {
            let mask = create_sliding_window_mask(lq, lk, w)
                .unwrap()
                .reshape(&[1, 1, 1, lq, lk]);
            scores = scores.add(&mask);
        }

        let probs = nn::softmax(&scores, -1);
        probs
            .matmul(&v.as_dtype(Dtype::Float32.as_i32()))
            .reshape(&[b, h, lq, d])
            .as_dtype(queries.dtype().as_i32())
    }

    #[test]
    fn softcap_decode_matches_reference_across_dtypes_dims_and_windows() {
        random::seed(7);
        let b = 2;
        let h = 8;
        let hk = 2;
        let cap = 30.0f32;

        for dtype in [Dtype::Float32, Dtype::Bfloat16] {
            let tol = match dtype {
                Dtype::Float32 => 2e-5,
                Dtype::Bfloat16 => 2e-2,
                _ => unreachable!(),
            };
            for d in [64, 128, 256] {
                let scale = (d as f32).sqrt().recip();
                for lk in [1, 17, 128, 512, 2048] {
                    let q = random::normal(&[b, h, 1, d], Dtype::Float32).as_dtype(dtype.as_i32());
                    let k =
                        random::normal(&[b, hk, lk, d], Dtype::Float32).as_dtype(dtype.as_i32());
                    let v =
                        random::normal(&[b, hk, lk, d], Dtype::Float32).as_dtype(dtype.as_i32());

                    let windows = if lk >= 1024 {
                        vec![None, Some(64), Some(640)]
                    } else {
                        vec![None, Some(64)]
                    };
                    for window in windows {
                        let got = sdpa_softcap_decode(&q, &k, &v, scale, cap, window).unwrap();
                        let want = reference_softcap_sdpa(&q, &k, &v, scale, cap, window);
                        got.eval();
                        want.eval();

                        let diff = got
                            .as_dtype(Dtype::Float32.as_i32())
                            .subtract(&want.as_dtype(Dtype::Float32.as_i32()))
                            .abs()
                            .max(None)
                            .item_f32();
                        assert!(
                            diff <= tol,
                            "dtype={dtype:?} d={d} lk={lk} window={window:?}: max diff {diff} > {tol}"
                        );

                        let mask_type = match window {
                            Some(w) => AttentionMaskType::SlidingWindow(w),
                            None => AttentionMaskType::Causal,
                        };
                        let cfg = FusedAttentionConfig {
                            num_heads: h,
                            num_kv_heads: hk,
                            head_dim: d,
                            scale,
                            mask_type,
                            logit_softcapping: Some(cap),
                        };
                        let fused = fused_sdpa(&q, &k, &v, &cfg, None).unwrap();
                        fused.eval();
                        let fused_diff = fused
                            .as_dtype(Dtype::Float32.as_i32())
                            .subtract(&got.as_dtype(Dtype::Float32.as_i32()))
                            .abs()
                            .max(None)
                            .item_f32();
                        assert_eq!(
                            fused_diff, 0.0,
                            "fused_sdpa should dispatch softcap decode kernel identically"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn softcap_decode_handles_strided_kv_cache_slices() {
        random::seed(23);
        let b = 2;
        let h = 8;
        let hk = 2;
        let capacity = 1024;
        let d = 128;
        let scale = (d as f32).sqrt().recip();
        let cap = 50.0f32;

        for dtype in [Dtype::Float32, Dtype::Bfloat16] {
            let tol = match dtype {
                Dtype::Float32 => 2e-5,
                Dtype::Bfloat16 => 2e-2,
                _ => unreachable!(),
            };
            let q = random::normal(&[b, h, 1, d], Dtype::Float32).as_dtype(dtype.as_i32());
            let k_buf =
                random::normal(&[b, hk, capacity, d], Dtype::Float32).as_dtype(dtype.as_i32());
            let v_buf =
                random::normal(&[b, hk, capacity, d], Dtype::Float32).as_dtype(dtype.as_i32());
            q.eval();
            k_buf.eval();
            v_buf.eval();

            // Slice pre-allocated KV buffers along axis 2 so stride[1] = capacity * d != lk * d.
            for lk in [37, 640] {
                let k_slice = k_buf.slice(&[0, 0, 0, 0], &[b, hk, lk, d]);
                let v_slice = v_buf.slice(&[0, 0, 0, 0], &[b, hk, lk, d]);
                for window in [None, Some(128)] {
                    let got =
                        sdpa_softcap_decode(&q, &k_slice, &v_slice, scale, cap, window).unwrap();
                    let want = reference_softcap_sdpa(&q, &k_slice, &v_slice, scale, cap, window);
                    got.eval();
                    want.eval();
                    let diff = got
                        .as_dtype(Dtype::Float32.as_i32())
                        .subtract(&want.as_dtype(Dtype::Float32.as_i32()))
                        .abs()
                        .max(None)
                        .item_f32();
                    assert!(
                        diff <= tol,
                        "strided KV slice dtype={dtype:?} lk={lk} window={window:?}: max diff {diff} > {tol}"
                    );
                }
            }
        }
    }

    #[test]
    fn can_use_validates_constraints() {
        let q = ops::zeros(&[1, 8, 1, 128], Dtype::Float32);
        let k = ops::zeros(&[1, 2, 16, 128], Dtype::Float32);
        let v = ops::zeros(&[1, 2, 16, 128], Dtype::Float32);
        assert!(can_use(&q, &k, &v, 30.0));
        assert!(!can_use(&q, &k, &v, 0.0));
        assert!(!can_use(&q, &k, &v, f32::NAN));

        // Lq != 1 rejected
        let q_prefill = ops::zeros(&[1, 8, 4, 128], Dtype::Float32);
        assert!(!can_use(&q_prefill, &k, &v, 30.0));

        // D not multiple of 32 or > 256 rejected
        let q_d40 = ops::zeros(&[1, 8, 1, 40], Dtype::Float32);
        let k_d40 = ops::zeros(&[1, 2, 16, 40], Dtype::Float32);
        let v_d40 = ops::zeros(&[1, 2, 16, 40], Dtype::Float32);
        assert!(!can_use(&q_d40, &k_d40, &v_d40, 30.0));

        let q_d512 = ops::zeros(&[1, 8, 1, 512], Dtype::Float32);
        let k_d512 = ops::zeros(&[1, 2, 16, 512], Dtype::Float32);
        let v_d512 = ops::zeros(&[1, 2, 16, 512], Dtype::Float32);
        assert!(!can_use(&q_d512, &k_d512, &v_d512, 30.0));
    }

    #[test]
    fn softcap_prefill_matches_reference_across_dtypes_dims_and_masks() {
        random::seed(99);
        let b = 2;
        let h = 8;
        let hk = 2;
        let cap = 30.0f32;

        for dtype in [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            let tol = match dtype {
                Dtype::Float32 => 1e-4,
                Dtype::Float16 => 5e-3,
                Dtype::Bfloat16 => 2e-2,
                _ => unreachable!(),
            };
            for d in [32, 64, 128, 256] {
                let scale = (d as f32).sqrt().recip();
                for (lq, lk) in [(17, 17), (64, 64), (129, 192)] {
                    let q = random::normal(&[b, h, lq, d], Dtype::Float32).as_dtype(dtype.as_i32());
                    let k =
                        random::normal(&[b, hk, lk, d], Dtype::Float32).as_dtype(dtype.as_i32());
                    let v =
                        random::normal(&[b, hk, lk, d], Dtype::Float32).as_dtype(dtype.as_i32());

                    for mask_type in [
                        AttentionMaskType::None,
                        AttentionMaskType::Causal,
                        AttentionMaskType::SlidingWindow(32),
                    ] {
                        let (causal, window) = match mask_type {
                            AttentionMaskType::None => (false, None),
                            AttentionMaskType::Causal => (true, None),
                            AttentionMaskType::SlidingWindow(w) => (true, Some(w)),
                        };
                        let got =
                            sdpa_softcap_prefill(&q, &k, &v, scale, cap, causal, window).unwrap();

                        // Compute eager reference for None / Causal / SlidingWindow
                        let q_g =
                            q.as_dtype(Dtype::Float32.as_i32())
                                .reshape(&[b, hk, h / hk, lq, d]);
                        let k_g = k
                            .as_dtype(Dtype::Float32.as_i32())
                            .reshape(&[b, hk, 1, lk, d])
                            .transpose_axes(&[0, 1, 2, 4, 3]);
                        let mut scores = q_g.matmul(&k_g).multiply(&Array::from_f32(scale));
                        scores = scores
                            .divide(&Array::from_f32(cap))
                            .tanh()
                            .multiply(&Array::from_f32(cap));
                        if let Some(w) = window {
                            let m = create_sliding_window_mask(lq, lk, w)
                                .unwrap()
                                .reshape(&[1, 1, 1, lq, lk]);
                            scores = scores.add(&m);
                        } else if causal {
                            // create causal bottom-right mask via window = lk
                            let m = create_causal_mask_for_test(lq, lk).reshape(&[1, 1, 1, lq, lk]);
                            scores = scores.add(&m);
                        }
                        let want = nn::softmax(&scores, -1)
                            .matmul(
                                &v.as_dtype(Dtype::Float32.as_i32())
                                    .reshape(&[b, hk, 1, lk, d]),
                            )
                            .reshape(&[b, h, lq, d])
                            .as_dtype(dtype.as_i32());

                        got.eval();
                        want.eval();
                        let diff = got
                            .as_dtype(Dtype::Float32.as_i32())
                            .subtract(&want.as_dtype(Dtype::Float32.as_i32()))
                            .abs()
                            .max(None)
                            .item_f32();
                        assert!(
                            diff <= tol,
                            "prefill dtype={dtype:?} d={d} lq={lq} lk={lk} mask={mask_type:?}: diff {diff} > {tol}"
                        );

                        let cfg = FusedAttentionConfig {
                            num_heads: h,
                            num_kv_heads: hk,
                            head_dim: d,
                            scale,
                            mask_type,
                            logit_softcapping: Some(cap),
                        };
                        let fused = fused_sdpa(&q, &k, &v, &cfg, None).unwrap();
                        fused.eval();
                        let fused_diff = fused
                            .as_dtype(Dtype::Float32.as_i32())
                            .subtract(&got.as_dtype(Dtype::Float32.as_i32()))
                            .abs()
                            .max(None)
                            .item_f32();
                        assert_eq!(
                            fused_diff, 0.0,
                            "fused_sdpa should dispatch softcap prefill kernel identically"
                        );
                    }
                }
            }
        }
    }

    fn create_causal_mask_for_test(lq: i32, lk: i32) -> Array {
        create_sliding_window_mask(lq, lk, lk + 1).unwrap()
    }

    #[test]
    fn softcap_prefill_handles_strided_kv_and_tracer_autograd_fallback() {
        use crate::inline_array::value_and_grad;

        random::seed(111);
        let b = 2;
        let h = 4;
        let hk = 2;
        let lq = 19;
        let lk = 35;
        let capacity = 64;
        let d = 64;
        let scale = (d as f32).sqrt().recip();
        let cap = 50.0f32;

        let q = random::normal(&[b, h, lq, d], Dtype::Float32);
        let k_buf = random::normal(&[b, hk, capacity, d], Dtype::Float32);
        let v_buf = random::normal(&[b, hk, capacity, d], Dtype::Float32);
        let k_slice = k_buf.slice(&[0, 0, 0, 0], &[b, hk, lk, d]);
        let v_slice = v_buf.slice(&[0, 0, 0, 0], &[b, hk, lk, d]);
        q.eval();
        k_slice.eval();
        v_slice.eval();

        let got = sdpa_softcap_prefill(&q, &k_slice, &v_slice, scale, cap, true, Some(16)).unwrap();
        let want = reference_softcap_sdpa(&q, &k_slice, &v_slice, scale, cap, Some(16));
        got.eval();
        want.eval();
        let diff = got.subtract(&want).abs().max(None).item_f32();
        assert!(diff < 1e-4, "strided prefill diff {diff}");

        // Traced tensors during training must fall back cleanly and propagate gradients
        let cfg = FusedAttentionConfig::new(h, hk, d)
            .with_scale(scale)
            .with_mask_type(AttentionMaskType::Causal)
            .with_logit_softcapping(cap);
        let (loss, grads) = value_and_grad(
            |inputs: &[Array]| {
                fused_sdpa(&inputs[0], &inputs[1], &inputs[2], &cfg, None)
                    .unwrap()
                    .square()
                    .sum_all()
            },
            &[q, k_slice, v_slice],
            &[],
        );
        loss.eval();
        for g in &grads {
            g.eval();
        }
        assert!(loss.item_f32().is_finite());
        assert!(grads.iter().all(|g| g.abs().max(None).item_f32() > 0.0));
    }
}
