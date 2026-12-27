//  quant_gemv_metal4.metal
//  Metal 4.0 affine 4-bit and 8-bit quantized GEMV kernels for decode (M=1..8)
//  on Apple M5+ GPUs.
//
//  Computes: Y = X @ dequant(W)^T
//    where dequant(w_q) = float(w_q) * float(scale) + float(bias)
//
//  Layout:
//    - X:      [M, K] row-major half
//    - W:      [N, ceil(K / W_PER_WORD)] row-major packed uint32_t
//              (Q4: 8 unsigned 4-bit nibbles/word; Q8: 4 unsigned bytes/word)
//    - scales: [N, ceil(K / group_size)] row-major half
//    - biases: [N, ceil(K / group_size)] row-major half
//    - Y:      [M, N] row-major half
//
//  Execution mapping:
//    - 4 simdgroups (128 threads) per threadgroup; each simdgroup owns 1 output
//      row (`row = tg_id.x * 4 + sg`) and reduces across `K` via `simd_sum`.
//    - Up to `MAX_M_TILE = 8` decode rows (`m_base = tg_id.y * 8`) share every
//      streamed weight word in registers to amortize memory bandwidth.
//    - Dispatch grid: width = ceil(N / 4), height = ceil(M / 8), depth = 1.
//    - Uses zero threadgroup shared memory (zero shared-memory races).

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

    const device uint32_t* w_row = W + int64_t(row) * int64_t(packed_k);
    const device half* s_row = scales + int64_t(row) * int64_t(num_groups);
    const device half* b_row = biases + int64_t(row) * int64_t(num_groups);

    float acc[QGEMV_MAX_M_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint word_idx = uint(lane); word_idx < packed_k; word_idx += QGEMV_SIMD_WIDTH) {
        const uint32_t packed = w_row[word_idx];
        const uint col_base = word_idx * 8u;
        const uint g0 = col_base / group_size;
        const uint g7 = (col_base + 7u) / group_size;

        // col_base < K for each packed word. Adding the width can wrap near UINT_MAX.
        if (K - col_base >= 8u && g0 == g7) {
            const float scale = float(s_row[g0]);
            const float bias = float(b_row[g0]);
            const float4 w_lo = float4(
                fma(float((packed >>  0u) & 0xFu), scale, bias),
                fma(float((packed >>  4u) & 0xFu), scale, bias),
                fma(float((packed >>  8u) & 0xFu), scale, bias),
                fma(float((packed >> 12u) & 0xFu), scale, bias));
            const float4 w_hi = float4(
                fma(float((packed >> 16u) & 0xFu), scale, bias),
                fma(float((packed >> 20u) & 0xFu), scale, bias),
                fma(float((packed >> 24u) & 0xFu), scale, bias),
                fma(float((packed >> 28u) & 0xFu), scale, bias));

            for (uint mi = 0u; mi < m_count; ++mi) {
                const device half* xp = X + int64_t(m_base + mi) * int64_t(K) + int64_t(col_base);
                float4 x_lo;
                float4 x_hi;
                if (vec_x) {
                    x_lo = float4(*reinterpret_cast<device const half4*>(xp));
                    x_hi = float4(*reinterpret_cast<device const half4*>(xp + 4));
                } else {
                    x_lo = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
                    x_hi = float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
                }
                acc[mi] += dot(x_lo, w_lo) + dot(x_hi, w_hi);
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                const uint col = col_base + j;
                if (col < K) {
                    const uint g = col / group_size;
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

    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            Y[int64_t(m_base + mi) * int64_t(N) + int64_t(row)] = static_cast<half>(sum);
        }
    }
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

    const device uint32_t* w_row = W + int64_t(row) * int64_t(packed_k);
    const device half* s_row = scales + int64_t(row) * int64_t(num_groups);
    const device half* b_row = biases + int64_t(row) * int64_t(num_groups);

    float acc[QGEMV_MAX_M_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint word_idx = uint(lane); word_idx < packed_k; word_idx += QGEMV_SIMD_WIDTH) {
        const uint32_t packed = w_row[word_idx];
        const uint col_base = word_idx * 4u;
        const uint g0 = col_base / group_size;
        const uint g3 = (col_base + 3u) / group_size;

        // col_base < K for each packed word. Adding the width can wrap near UINT_MAX.
        if (K - col_base >= 4u && g0 == g3) {
            const float scale = float(s_row[g0]);
            const float bias = float(b_row[g0]);
            const float4 wv = float4(
                fma(float((packed >>  0u) & 0xFFu), scale, bias),
                fma(float((packed >>  8u) & 0xFFu), scale, bias),
                fma(float((packed >> 16u) & 0xFFu), scale, bias),
                fma(float((packed >> 24u) & 0xFFu), scale, bias));

            for (uint mi = 0u; mi < m_count; ++mi) {
                const device half* xp = X + int64_t(m_base + mi) * int64_t(K) + int64_t(col_base);
                float4 xv;
                if (vec_x) {
                    xv = float4(*reinterpret_cast<device const half4*>(xp));
                } else {
                    xv = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
                }
                acc[mi] += dot(xv, wv);
            }
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = col_base + j;
                if (col < K) {
                    const uint g = col / group_size;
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

    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            Y[int64_t(m_base + mi) * int64_t(N) + int64_t(row)] = static_cast<half>(sum);
        }
    }
}
