//  quant_gemv_metal4.metal
//  Metal 4.0+ affine 4-bit and 8-bit quantized GEMV kernels for decode (M=1..8)
//  on Apple M5+ GPUs (templatized over `half` and `bfloat`).
//
//  Computes: Y = X @ dequant(W)^T
//    where dequant(w_q) = float(w_q) * float(scale) + float(bias)
//
//  Optimizations:
//    - Vectorized `uint4` packed weight loads (32 Q4 nibbles or 16 Q8 bytes
//      per thread per iteration) when aligned and in bounds.
//    - Power-of-2 group-size bit-shift indexing (`ctz(group_size)`) eliminating
//      runtime integer division per word.
//    - Group-hoisted scale & bias accumulation: accumulates `dot(x, q)` and
//      `sum(x)` per group and applies `scale * dot_q + bias * sum_x` once per
//      group transition (zero per-element dequant FMA overhead).
//
//  Layout:
//    - X:      [M, K] row-major T (`half` or `bfloat`)
//    - W:      [N, ceil(K / W_PER_WORD)] row-major packed uint32_t
//              (Q4: 8 unsigned 4-bit nibbles/word; Q8: 4 unsigned bytes/word)
//    - scales: [N, ceil(K / group_size)] row-major T
//    - biases: [N, ceil(K / group_size)] row-major T
//    - Y:      [M, N] row-major T
//
//  Execution mapping:
//    - 4 simdgroups (128 threads) per threadgroup; each simdgroup owns 1 output
//      row (`row = tg_id.x * 4 + sg`) and reduces across `K` via `simd_sum`.
//    - Up to `MAX_M_TILE = 8` decode rows (`m_base = tg_id.y * 8`) share every
//      streamed weight vector in registers to amortize memory bandwidth.
//    - Dispatch grid: width = ceil(N / 4), height = ceil(M / 8), depth = 1.
//    - Uses zero threadgroup shared memory.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct QuantGemvMetal4Params {
    uint M;
    uint N;
    uint K;
    uint group_size;
};

constant uint QGEMV_SIMDGROUPS = 4u;
constant uint QGEMV_SIMD_WIDTH = 32u;
constant uint QGEMV_MAX_M_TILE = 8u;

template <typename T>
inline float4 load_vec4_safe(device const T* xp, bool vec_x) {
    if (vec_x) {
        return float4(*reinterpret_cast<device const vec<T, 4>*>(xp));
    }
    return float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
}

template <typename T>
inline void q4_word_group_accum(
    uint32_t packed,
    device const T* X,
    uint K,
    uint m_base,
    uint m_count,
    uint col_base,
    bool vec_x,
    thread float (&dot_q)[QGEMV_MAX_M_TILE],
    thread float (&sum_x)[QGEMV_MAX_M_TILE]
) {
    const float4 q_lo = float4(
        float((packed >>  0u) & 0xFu),
        float((packed >>  4u) & 0xFu),
        float((packed >>  8u) & 0xFu),
        float((packed >> 12u) & 0xFu));
    const float4 q_hi = float4(
        float((packed >> 16u) & 0xFu),
        float((packed >> 20u) & 0xFu),
        float((packed >> 24u) & 0xFu),
        float((packed >> 28u) & 0xFu));
    const float4 ones = float4(1.0f);

    for (uint mi = 0u; mi < m_count; ++mi) {
        const device T* xp = X + int64_t(m_base + mi) * int64_t(K) + int64_t(col_base);
        const float4 x_lo = load_vec4_safe<T>(xp, vec_x);
        const float4 x_hi = load_vec4_safe<T>(xp + 4, vec_x);
        dot_q[mi] += dot(x_lo, q_lo) + dot(x_hi, q_hi);
        sum_x[mi] += dot(x_lo + x_hi, ones);
    }
}

template <typename T>
inline void q8_word_group_accum(
    uint32_t packed,
    device const T* X,
    uint K,
    uint m_base,
    uint m_count,
    uint col_base,
    bool vec_x,
    thread float (&dot_q)[QGEMV_MAX_M_TILE],
    thread float (&sum_x)[QGEMV_MAX_M_TILE]
) {
    const float4 qv = float4(
        float((packed >>  0u) & 0xFFu),
        float((packed >>  8u) & 0xFFu),
        float((packed >> 16u) & 0xFFu),
        float((packed >> 24u) & 0xFFu));
    const float4 ones = float4(1.0f);

    for (uint mi = 0u; mi < m_count; ++mi) {
        const device T* xp = X + int64_t(m_base + mi) * int64_t(K) + int64_t(col_base);
        const float4 xv = load_vec4_safe<T>(xp, vec_x);
        dot_q[mi] += dot(xv, qv);
        sum_x[mi] += dot(xv, ones);
    }
}

inline void flush_group(
    float scale,
    float bias,
    uint m_count,
    thread float (&dot_q)[QGEMV_MAX_M_TILE],
    thread float (&sum_x)[QGEMV_MAX_M_TILE],
    thread float (&acc)[QGEMV_MAX_M_TILE]
) {
    for (uint mi = 0u; mi < m_count; ++mi) {
        acc[mi] = fma(scale, dot_q[mi], fma(bias, sum_x[mi], acc[mi]));
        dot_q[mi] = 0.0f;
        sum_x[mi] = 0.0f;
    }
}

template <typename T>
inline void quant_gemv_q4_metal4_impl(
    device const T*                 X,
    device const uint32_t*          W,
    device const T*                 scales,
    device const T*                 biases,
    device T*                       Y,
    constant QuantGemvMetal4Params& params,
    uint2  tg_id,
    ushort sg,
    ushort lane
) {
    const uint M = params.M;
    const uint N = params.N;
    const uint K = params.K;
    const uint group_size = params.group_size;

    const uint row = tg_id.x * QGEMV_SIMDGROUPS + uint(sg);
    const uint m_base = tg_id.y * QGEMV_MAX_M_TILE;
    if (row >= N || m_base >= M || group_size == 0u) {
        return;
    }

    const uint m_count = min(QGEMV_MAX_M_TILE, M - m_base);
    const uint packed_k = (K == 0u) ? 0u : ((K - 1u) / 8u) + 1u;
    const uint num_groups = (K == 0u) ? 0u : ((K - 1u) / group_size) + 1u;
    const bool vec_x = (K & 3u) == 0u;
    const bool pow2_gs = (group_size & (group_size - 1u)) == 0u;
    const uint gs_shift = pow2_gs ? ctz(group_size) : 0u;

    const device uint32_t* w_row = W + int64_t(row) * int64_t(packed_k);
    const device T* s_row = scales + int64_t(row) * int64_t(num_groups);
    const device T* b_row = biases + int64_t(row) * int64_t(num_groups);

    float acc[QGEMV_MAX_M_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float dot_q[QGEMV_MAX_M_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum_x[QGEMV_MAX_M_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Fast path: power-of-2 group_size >= 32 and K a multiple of 32 (so every
    // uint4 = 32 Q4 weights is strictly in-bounds and inside one group with
    // zero runtime integer division). Checking `(K & 31u) == 0u` prevents OOB
    // row reads when `K % 32` is in `25..31` (where `packed_k` is divisible by 4).
    const bool w_aligned = (reinterpret_cast<ulong>(w_row) & 15ul) == 0ul;
    if (pow2_gs && group_size >= 32u && (K & 31u) == 0u && w_aligned) {
        const uint vec_k = packed_k >> 2u;
        const device uint4* w_vec = reinterpret_cast<const device uint4*>(w_row);
        uint active_group = 0xFFFFFFFFu;

        for (uint vi = uint(lane); vi < vec_k; vi += QGEMV_SIMD_WIDTH) {
            const uint col_base = vi << 5u; // 32 elements per uint4
            const uint g = col_base >> gs_shift;
            if (g != active_group) {
                if (active_group != 0xFFFFFFFFu) {
                    flush_group(float(s_row[active_group]), float(b_row[active_group]), m_count, dot_q, sum_x, acc);
                }
                active_group = g;
            }
            const uint4 pv = w_vec[vi];
            q4_word_group_accum<T>(pv.x, X, K, m_base, m_count, col_base +  0u, vec_x, dot_q, sum_x);
            q4_word_group_accum<T>(pv.y, X, K, m_base, m_count, col_base +  8u, vec_x, dot_q, sum_x);
            q4_word_group_accum<T>(pv.z, X, K, m_base, m_count, col_base + 16u, vec_x, dot_q, sum_x);
            q4_word_group_accum<T>(pv.w, X, K, m_base, m_count, col_base + 24u, vec_x, dot_q, sum_x);
        }
        if (active_group != 0xFFFFFFFFu) {
            flush_group(float(s_row[active_group]), float(b_row[active_group]), m_count, dot_q, sum_x, acc);
        }
    } else {
        uint active_group = 0xFFFFFFFFu;
        for (uint word_idx = uint(lane); word_idx < packed_k; word_idx += QGEMV_SIMD_WIDTH) {
            const uint32_t packed = w_row[word_idx];
            const uint col_base = word_idx << 3u;
            const uint g0 = pow2_gs ? (col_base >> gs_shift) : (col_base / group_size);
            const uint g7 = pow2_gs ? ((col_base + 7u) >> gs_shift) : ((col_base + 7u) / group_size);

            if (K - col_base >= 8u && g0 == g7) {
                if (g0 != active_group) {
                    if (active_group != 0xFFFFFFFFu) {
                        flush_group(float(s_row[active_group]), float(b_row[active_group]), m_count, dot_q, sum_x, acc);
                    }
                    active_group = g0;
                }
                q4_word_group_accum<T>(packed, X, K, m_base, m_count, col_base, vec_x, dot_q, sum_x);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    const uint col = col_base + j;
                    if (col < K) {
                        const uint g = pow2_gs ? (col >> gs_shift) : (col / group_size);
                        const float scale = float(s_row[g]);
                        const float bias = float(b_row[g]);
                        const float q = float((packed >> (j * 4u)) & 0xFu);
                        const float w = fma(q, scale, bias);
                        for (uint mi = 0u; mi < m_count; ++mi) {
                            const float xv = float(X[int64_t(m_base + mi) * int64_t(K) + int64_t(col)]);
                            acc[mi] = fma(xv, w, acc[mi]);
                        }
                    }
                }
            }
        }
        if (active_group != 0xFFFFFFFFu) {
            flush_group(float(s_row[active_group]), float(b_row[active_group]), m_count, dot_q, sum_x, acc);
        }
    }

    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            Y[int64_t(m_base + mi) * int64_t(N) + int64_t(row)] = static_cast<T>(sum);
        }
    }
}

template <typename T>
inline void quant_gemv_q8_metal4_impl(
    device const T*                 X,
    device const uint32_t*          W,
    device const T*                 scales,
    device const T*                 biases,
    device T*                       Y,
    constant QuantGemvMetal4Params& params,
    uint2  tg_id,
    ushort sg,
    ushort lane
) {
    const uint M = params.M;
    const uint N = params.N;
    const uint K = params.K;
    const uint group_size = params.group_size;

    const uint row = tg_id.x * QGEMV_SIMDGROUPS + uint(sg);
    const uint m_base = tg_id.y * QGEMV_MAX_M_TILE;
    if (row >= N || m_base >= M || group_size == 0u) {
        return;
    }

    const uint m_count = min(QGEMV_MAX_M_TILE, M - m_base);
    const uint packed_k = (K == 0u) ? 0u : ((K - 1u) / 4u) + 1u;
    const uint num_groups = (K == 0u) ? 0u : ((K - 1u) / group_size) + 1u;
    const bool vec_x = (K & 3u) == 0u;
    const bool pow2_gs = (group_size & (group_size - 1u)) == 0u;
    const uint gs_shift = pow2_gs ? ctz(group_size) : 0u;

    const device uint32_t* w_row = W + int64_t(row) * int64_t(packed_k);
    const device T* s_row = scales + int64_t(row) * int64_t(num_groups);
    const device T* b_row = biases + int64_t(row) * int64_t(num_groups);

    float acc[QGEMV_MAX_M_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float dot_q[QGEMV_MAX_M_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum_x[QGEMV_MAX_M_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Fast path: power-of-2 group_size >= 16 and K a multiple of 16 (so every
    // uint4 = 16 Q8 weights is strictly in-bounds and inside one group with
    // zero runtime integer division). Checking `(K & 15u) == 0u` prevents OOB
    // row reads when `K % 16` is in `13..15` (where `packed_k` is divisible by 4).
    const bool w_aligned = (reinterpret_cast<ulong>(w_row) & 15ul) == 0ul;
    if (pow2_gs && group_size >= 16u && (K & 15u) == 0u && w_aligned) {
        const uint vec_k = packed_k >> 2u;
        const device uint4* w_vec = reinterpret_cast<const device uint4*>(w_row);
        uint active_group = 0xFFFFFFFFu;

        for (uint vi = uint(lane); vi < vec_k; vi += QGEMV_SIMD_WIDTH) {
            const uint col_base = vi << 4u; // 16 elements per uint4
            const uint g = col_base >> gs_shift;
            if (g != active_group) {
                if (active_group != 0xFFFFFFFFu) {
                    flush_group(float(s_row[active_group]), float(b_row[active_group]), m_count, dot_q, sum_x, acc);
                }
                active_group = g;
            }
            const uint4 pv = w_vec[vi];
            q8_word_group_accum<T>(pv.x, X, K, m_base, m_count, col_base +  0u, vec_x, dot_q, sum_x);
            q8_word_group_accum<T>(pv.y, X, K, m_base, m_count, col_base +  4u, vec_x, dot_q, sum_x);
            q8_word_group_accum<T>(pv.z, X, K, m_base, m_count, col_base +  8u, vec_x, dot_q, sum_x);
            q8_word_group_accum<T>(pv.w, X, K, m_base, m_count, col_base + 12u, vec_x, dot_q, sum_x);
        }
        if (active_group != 0xFFFFFFFFu) {
            flush_group(float(s_row[active_group]), float(b_row[active_group]), m_count, dot_q, sum_x, acc);
        }
    } else {
        uint active_group = 0xFFFFFFFFu;
        for (uint word_idx = uint(lane); word_idx < packed_k; word_idx += QGEMV_SIMD_WIDTH) {
            const uint32_t packed = w_row[word_idx];
            const uint col_base = word_idx << 2u;
            const uint g0 = pow2_gs ? (col_base >> gs_shift) : (col_base / group_size);
            const uint g3 = pow2_gs ? ((col_base + 3u) >> gs_shift) : ((col_base + 3u) / group_size);

            if (K - col_base >= 4u && g0 == g3) {
                if (g0 != active_group) {
                    if (active_group != 0xFFFFFFFFu) {
                        flush_group(float(s_row[active_group]), float(b_row[active_group]), m_count, dot_q, sum_x, acc);
                    }
                    active_group = g0;
                }
                q8_word_group_accum<T>(packed, X, K, m_base, m_count, col_base, vec_x, dot_q, sum_x);
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    const uint col = col_base + j;
                    if (col < K) {
                        const uint g = pow2_gs ? (col >> gs_shift) : (col / group_size);
                        const float scale = float(s_row[g]);
                        const float bias = float(b_row[g]);
                        const float q = float((packed >> (j * 8u)) & 0xFFu);
                        const float w = fma(q, scale, bias);
                        for (uint mi = 0u; mi < m_count; ++mi) {
                            const float xv = float(X[int64_t(m_base + mi) * int64_t(K) + int64_t(col)]);
                            acc[mi] = fma(xv, w, acc[mi]);
                        }
                    }
                }
            }
        }
        if (active_group != 0xFFFFFFFFu) {
            flush_group(float(s_row[active_group]), float(b_row[active_group]), m_count, dot_q, sum_x, acc);
        }
    }

    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            Y[int64_t(m_base + mi) * int64_t(N) + int64_t(row)] = static_cast<T>(sum);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_gemv_q4_metal4(
    device const half*              X      [[buffer(0)]],
    device const uint32_t*          W      [[buffer(1)]],
    device const half*              scales [[buffer(2)]],
    device const half*              biases [[buffer(3)]],
    device half*                    Y      [[buffer(4)]],
    constant QuantGemvMetal4Params& params [[buffer(5)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort sg    [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    quant_gemv_q4_metal4_impl<half>(X, W, scales, biases, Y, params, tg_id, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_gemv_q8_metal4(
    device const half*              X      [[buffer(0)]],
    device const uint32_t*          W      [[buffer(1)]],
    device const half*              scales [[buffer(2)]],
    device const half*              biases [[buffer(3)]],
    device half*                    Y      [[buffer(4)]],
    constant QuantGemvMetal4Params& params [[buffer(5)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort sg    [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    quant_gemv_q8_metal4_impl<half>(X, W, scales, biases, Y, params, tg_id, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_gemv_q4_bf16_metal4(
    device const bfloat*            X      [[buffer(0)]],
    device const uint32_t*          W      [[buffer(1)]],
    device const bfloat*            scales [[buffer(2)]],
    device const bfloat*            biases [[buffer(3)]],
    device bfloat*                  Y      [[buffer(4)]],
    constant QuantGemvMetal4Params& params [[buffer(5)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort sg    [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    quant_gemv_q4_metal4_impl<bfloat>(X, W, scales, biases, Y, params, tg_id, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_gemv_q8_bf16_metal4(
    device const bfloat*            X      [[buffer(0)]],
    device const uint32_t*          W      [[buffer(1)]],
    device const bfloat*            scales [[buffer(2)]],
    device const bfloat*            biases [[buffer(3)]],
    device bfloat*                  Y      [[buffer(4)]],
    constant QuantGemvMetal4Params& params [[buffer(5)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort sg    [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    quant_gemv_q8_metal4_impl<bfloat>(X, W, scales, biases, Y, params, tg_id, sg, lane);
}

// ============================================================================
// Per-Row Signed INT4 (`int4b_format`) and INT8 (`int8_t`) Decode GEMV (M=1..8)
// Shares the exact packed weight layout of M5 NAX W4A8 and W8A8 prefill GEMMs
// so small-M decode needs zero weight repacking.
// ============================================================================

struct QuantRowGemvMetal4Params {
    uint M;
    uint N;
    uint K;
    uint out_f16;
};

constant float kSignedI4Lut[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f,
    -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f
};

inline void store_row_gemv_out(device uchar* Y, int64_t idx, float val, uint out_f16) {
    if (out_f16 != 0u) {
        reinterpret_cast<device half*>(Y)[idx] = half(clamp(val, -65504.0f, 65504.0f));
    } else {
        reinterpret_cast<device float*>(Y)[idx] = val;
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_gemv_i4_row_metal4(
    device const half*                 X      [[buffer(0)]],   // [M, K]
    device const uchar*                W      [[buffer(1)]],   // [N, K / 2] signed int4 nibbles
    device const float*                scales [[buffer(2)]],   // [N] per-row FP32 scale
    device uchar*                      Y      [[buffer(3)]],   // [M, N] half or float
    constant QuantRowGemvMetal4Params& params [[buffer(4)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort sg    [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint M = params.M;
    const uint N = params.N;
    const uint K = params.K;

    const uint row = tg_id.x * QGEMV_SIMDGROUPS + uint(sg);
    const uint m_base = tg_id.y * QGEMV_MAX_M_TILE;
    if (row >= N || m_base >= M) {
        return;
    }
    const uint m_count = min(QGEMV_MAX_M_TILE, M - m_base);
    const uint row_bytes = K >> 1u;
    const device uchar* w_row = W + int64_t(row) * int64_t(row_bytes);

    float acc[QGEMV_MAX_M_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool fast_vec = ((K & 7u) == 0u) && ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);
    if (fast_vec) {
        const uint words = row_bytes >> 2u; // 8 signed int4 weights per uint32
        const device uint32_t* w32 = reinterpret_cast<const device uint32_t*>(w_row);
        for (uint wi = uint(lane); wi < words; wi += QGEMV_SIMD_WIDTH) {
            const uint32_t pk = w32[wi];
            const float4 q_lo = float4(
                kSignedI4Lut[(pk >>  0u) & 15u],
                kSignedI4Lut[(pk >>  4u) & 15u],
                kSignedI4Lut[(pk >>  8u) & 15u],
                kSignedI4Lut[(pk >> 12u) & 15u]);
            const float4 q_hi = float4(
                kSignedI4Lut[(pk >> 16u) & 15u],
                kSignedI4Lut[(pk >> 20u) & 15u],
                kSignedI4Lut[(pk >> 24u) & 15u],
                kSignedI4Lut[(pk >> 28u) & 15u]);
            const uint col = wi << 3u;
            for (uint mi = 0u; mi < m_count; ++mi) {
                const device half* xp = X + int64_t(m_base + mi) * int64_t(K) + int64_t(col);
                const float4 x_lo = float4(*reinterpret_cast<const device half4*>(xp));
                const float4 x_hi = float4(*reinterpret_cast<const device half4*>(xp + 4));
                acc[mi] += dot(x_lo, q_lo) + dot(x_hi, q_hi);
            }
        }
    } else {
        for (uint bi = uint(lane); bi < row_bytes; bi += QGEMV_SIMD_WIDTH) {
            const uchar b = w_row[bi];
            const float q0 = kSignedI4Lut[b & 15u];
            const float q1 = kSignedI4Lut[b >> 4u];
            const uint col = bi << 1u;
            for (uint mi = 0u; mi < m_count; ++mi) {
                const device half* xp = X + int64_t(m_base + mi) * int64_t(K) + int64_t(col);
                acc[mi] = fma(float(xp[0]), q0, acc[mi]);
                if (col + 1u < K) {
                    acc[mi] = fma(float(xp[1]), q1, acc[mi]);
                }
            }
        }
    }

    const float sw = scales[row];
    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]) * sw;
        if (lane == 0u) {
            store_row_gemv_out(Y, int64_t(m_base + mi) * int64_t(N) + int64_t(row), sum, params.out_f16);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_gemv_i8_row_metal4(
    device const half*                 X      [[buffer(0)]],   // [M, K]
    device const int8_t*               W      [[buffer(1)]],   // [N, K] signed int8
    device const float*                scales [[buffer(2)]],   // [N] per-row FP32 scale
    device uchar*                      Y      [[buffer(3)]],   // [M, N] half or float
    constant QuantRowGemvMetal4Params& params [[buffer(4)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort sg    [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint M = params.M;
    const uint N = params.N;
    const uint K = params.K;

    const uint row = tg_id.x * QGEMV_SIMDGROUPS + uint(sg);
    const uint m_base = tg_id.y * QGEMV_MAX_M_TILE;
    if (row >= N || m_base >= M) {
        return;
    }
    const uint m_count = min(QGEMV_MAX_M_TILE, M - m_base);
    const device int8_t* w_row = W + int64_t(row) * int64_t(K);

    float acc[QGEMV_MAX_M_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool fast_vec = ((K & 15u) == 0u) && ((reinterpret_cast<ulong>(w_row) & 15ul) == 0ul);
    if (fast_vec) {
        const uint vec16 = K >> 4u;
        const device char4* w4 = reinterpret_cast<const device char4*>(w_row);
        for (uint vi = uint(lane); vi < vec16; vi += QGEMV_SIMD_WIDTH) {
            const uint base4 = vi << 2u;
            const float4 q0 = float4(w4[base4 + 0u]);
            const float4 q1 = float4(w4[base4 + 1u]);
            const float4 q2 = float4(w4[base4 + 2u]);
            const float4 q3 = float4(w4[base4 + 3u]);
            const uint col = vi << 4u;
            for (uint mi = 0u; mi < m_count; ++mi) {
                const device half4* x4 = reinterpret_cast<const device half4*>(
                    X + int64_t(m_base + mi) * int64_t(K) + int64_t(col));
                acc[mi] += dot(float4(x4[0]), q0)
                         + dot(float4(x4[1]), q1)
                         + dot(float4(x4[2]), q2)
                         + dot(float4(x4[3]), q3);
            }
        }
    } else {
        for (uint col = uint(lane); col < K; col += QGEMV_SIMD_WIDTH) {
            const float w = float(w_row[col]);
            for (uint mi = 0u; mi < m_count; ++mi) {
                acc[mi] = fma(float(X[int64_t(m_base + mi) * int64_t(K) + int64_t(col)]), w, acc[mi]);
            }
        }
    }

    const float sw = scales[row];
    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]) * sw;
        if (lane == 0u) {
            store_row_gemv_out(Y, int64_t(m_base + mi) * int64_t(N) + int64_t(row), sum, params.out_f16);
        }
    }
}
