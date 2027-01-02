//  direct_llm_ops.metal
//  Direct-Metal 3.1/3.2 fused transformer decode & prefill kernels:
//    - mtl4_wake_noop            (1-thread residency priming for Metal 4)
//    - norm_fused_f32 / _f16     (optional Add + RMSNorm + optional Hadamard sign flip)
//    - rope_kv_f32 / _f16 / _q8_0 / _q4_0
//                                (optional QK-Norm + interleaved/NeoX RoPE + KV write)
//    - flash_decode_splitk_{f32,f16,q8_0,q4_0} + flash_decode_reduce_f32
//                                (GQA + causal + sliding window + softcap + sinks)
//    - flash_prefill_f32         (GQA + causal + sliding window + softcap + sinks)
//    - swiglu_fused_f32 / _f16   (optional swiglu_limit clamp + swiglu_alpha)
//    - quant_gemv_f16            (Q2/Q3/Q4/Q5/Q6/Q8 affine & symmetric, MXFP4/NVFP4/FP8, M=1..8)
//    - moe_topk_route_f32        (GPU-side Top-K routing without CPU sync)
//    - moe_indirect_gate_up_swiglu_f32
//    - moe_indirect_down_combine_f32
//    - gpu_argmax_f32            (deterministic lowest-index tie-break)
//    - gpu_topk_gumbel_f32       (stateless Gumbel-max top-k sampling)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

// ---------------------------------------------------------------------------
// Metal 4 residency wake-up no-op
// ---------------------------------------------------------------------------

kernel void mtl4_wake_noop(uint tid [[thread_position_in_grid]]) {
    // Intentionally empty: 1-thread dispatch keeps MTLResidencySet wired.
    (void)tid;
}

// ---------------------------------------------------------------------------
// Fused Add + RMSNorm + optional Hadamard sign flip
// ---------------------------------------------------------------------------

struct NormFusedParams {
    uint rows;
    uint cols;
    float eps;
    uint has_residual;
    uint has_hadamard;
    uint write_residual;
};

kernel void norm_fused_f32(
    device const float*       x        [[buffer(0)]],
    device const float*       residual [[buffer(1)]],
    device const float*       weight   [[buffer(2)]],
    device const float*       had_sign [[buffer(3)]],
    device float*             out      [[buffer(4)]],
    device float*             res_out  [[buffer(5)]],
    constant NormFusedParams& p        [[buffer(6)]],
    uint  row  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  ntg  [[threads_per_threadgroup]],
    ushort sg  [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows || p.cols == 0u) return;

    const size_t base = size_t(row) * size_t(p.cols);
    float sum_sq = 0.0f;
    for (uint c = tid; c < p.cols; c += ntg) {
        float v = x[base + c];
        if (p.has_residual != 0u) {
            v += residual[base + c];
            if (p.write_residual != 0u) {
                res_out[base + c] = v;
            }
        }
        sum_sq = fma(v, v, sum_sq);
    }

    threadgroup float sg_sums[32];
    const float partial = simd_sum(sum_sq);
    const uint num_sg = (ntg + 31u) / 32u;
    if (lane == 0u) {
        sg_sums[sg] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (sg == 0u) {
        const float v = (lane < num_sg) ? sg_sums[lane] : 0.0f;
        total = simd_sum(v);
        if (lane == 0u) {
            sg_sums[0] = rsqrt(total / float(p.cols) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    for (uint c = tid; c < p.cols; c += ntg) {
        float v = (p.has_residual != 0u && p.write_residual != 0u)
            ? res_out[base + c]
            : ((p.has_residual != 0u) ? (x[base + c] + residual[base + c]) : x[base + c]);
        float y = v * inv_rms * weight[c];
        if (p.has_hadamard != 0u) {
            y *= had_sign[c];
        }
        out[base + c] = y;
    }
}

kernel void norm_fused_f16(
    device const half*        x        [[buffer(0)]],
    device const half*        residual [[buffer(1)]],
    device const half*        weight   [[buffer(2)]],
    device const float*       had_sign [[buffer(3)]],
    device half*              out      [[buffer(4)]],
    device half*              res_out  [[buffer(5)]],
    constant NormFusedParams& p        [[buffer(6)]],
    uint  row  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  ntg  [[threads_per_threadgroup]],
    ushort sg  [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows || p.cols == 0u) return;

    const size_t base = size_t(row) * size_t(p.cols);
    float sum_sq = 0.0f;
    for (uint c = tid; c < p.cols; c += ntg) {
        float v = float(x[base + c]);
        if (p.has_residual != 0u) {
            v += float(residual[base + c]);
            if (p.write_residual != 0u) {
                res_out[base + c] = half(v);
            }
        }
        sum_sq = fma(v, v, sum_sq);
    }

    threadgroup float sg_sums[32];
    const float partial = simd_sum(sum_sq);
    const uint num_sg = (ntg + 31u) / 32u;
    if (lane == 0u) sg_sums[sg] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float v = (lane < num_sg) ? sg_sums[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrt(total / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    for (uint c = tid; c < p.cols; c += ntg) {
        float v = float(x[base + c]);
        if (p.has_residual != 0u) v += float(residual[base + c]);
        float y = v * inv_rms * float(weight[c]);
        if (p.has_hadamard != 0u) y *= had_sign[c];
        out[base + c] = half(y);
    }
}

// ---------------------------------------------------------------------------
// SIMD-vectorized Fused QK-Norm + Interleaved / NeoX RoPE + KV cache write
// (F32 / F16 / Q8_0 / Q4_0 / TurboQuant 2, 3, 4-bit rotated KV)
// Grid: (n_q_heads + n_kv_heads, seq_len, 1), threadsPerTG: (32, 1, 1)
// ---------------------------------------------------------------------------

struct RopeKvParams {
    uint seq_len;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos_offset;
    uint kv_capacity;
    float rope_base;
    float rope_scale;
    float eps;
    uint traditional;   // 1 = interleaved pairs (2i, 2i+1), 0 = NeoX split half
    uint has_qk_norm;
    uint rotary_dim;    // <= head_dim; 0 means head_dim
};

inline void apply_rope_head_simd_f32(
    threadgroup float* buf,
    device const float* src,
    device const float* norm_w,
    uint head_dim,
    uint rotary_dim,
    uint pos,
    float rope_base,
    float rope_scale,
    float eps,
    uint traditional,
    uint has_qk_norm,
    ushort lane
) {
    float sum_sq = 0.0f;
    for (uint i = uint(lane); i < head_dim; i += 32u) {
        const float v = src[i];
        buf[i] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    if (has_qk_norm != 0u) {
        const float total_sq = simd_sum(sum_sq);
        const float inv_rms = rsqrt(total_sq / float(head_dim) + eps);
        for (uint i = uint(lane); i < head_dim; i += 32u) {
            buf[i] = buf[i] * inv_rms * norm_w[i];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint rdim = (rotary_dim == 0u) ? head_dim : min(rotary_dim, head_dim);
    const uint half_r = rdim / 2u;
    const float scaled_pos = float(pos) * rope_scale;
    for (uint i = uint(lane); i < half_r; i += 32u) {
        const float freq = pow(rope_base, -float(2u * i) / float(rdim));
        const float angle = scaled_pos * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        const uint i0 = (traditional != 0u) ? (2u * i) : i;
        const uint i1 = (traditional != 0u) ? (2u * i + 1u) : (i + half_r);
        const float x0 = buf[i0];
        const float x1 = buf[i1];
        buf[i0] = x0 * c - x1 * s;
        buf[i1] = x0 * s + x1 * c;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Randomized signed Walsh-Hadamard transform (FWHT) in threadgroup memory:
// output = D_left * (H / sqrt(dim)) * D_right * input (dim power of 2 <= 256).
// Inverse transform is identical with (right_signs, left_signs) swapped.
inline void tq_signed_fwht_tg(
    threadgroup float* buf,
    device const float* left_signs,
    device const float* right_signs,
    uint dim,
    ushort lane
) {
    for (uint d = uint(lane); d < dim; d += 32u) {
        buf[d] *= right_signs[d];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_dim = dim >> 1u;
    for (uint h = 1u; h < dim; h <<= 1u) {
        for (uint idx = uint(lane); idx < half_dim; idx += 32u) {
            const uint blk = idx / h;
            const uint off = idx - blk * h;
            const uint j = blk * (h << 1u) + off;
            const float a = buf[j];
            const float b = buf[j + h];
            buf[j] = a + b;
            buf[j + h] = a - b;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_sqrt = rsqrt(float(dim));
    for (uint d = uint(lane); d < dim; d += 32u) {
        buf[d] *= left_signs[d] * inv_sqrt;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// SIMD-vectorized Q8_0 block (34 bytes = half d + int8_t qs[32]) writer.
inline void quantize_row_q8_0_simd(
    threadgroup const float* src,
    device uint8_t* dst_bytes,
    uint head_dim,
    ushort lane
) {
    const uint nblk = head_dim >> 5u;
    for (uint b = 0u; b < nblk; ++b) {
        device uint8_t* blk = dst_bytes + size_t(b) * 34u;
        const float v = src[b * 32u + uint(lane)];
        const float amax = simd_max(fabs(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        if (lane == 0u) {
            const ushort dbits = as_type<ushort>(half(d));
            blk[0] = uint8_t(dbits & 0xFFu);
            blk[1] = uint8_t(dbits >> 8);
        }
        const int q = clamp(int(rint(v * id)), -127, 127);
        blk[2u + uint(lane)] = uint8_t(int8_t(q));
    }
}

// SIMD-vectorized Q4_0 block (18 bytes = half d + uint8_t qs[16]) writer.
inline void quantize_row_q4_0_simd(
    threadgroup const float* src,
    device uint8_t* dst_bytes,
    uint head_dim,
    ushort lane
) {
    const uint nblk = head_dim >> 5u;
    for (uint b = 0u; b < nblk; ++b) {
        device uint8_t* blk = dst_bytes + size_t(b) * 18u;
        const float v = src[b * 32u + uint(lane)];
        const float av = fabs(v);
        const float amax = simd_max(av);
        const uint winner = simd_min((av == amax) ? uint(lane) : 32u);
        const float maxv = simd_broadcast(v, ushort(winner & 31u));
        const float d = maxv / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        if (lane == 0u) {
            const ushort dbits = as_type<ushort>(half(d));
            blk[0] = uint8_t(dbits & 0xFFu);
            blk[1] = uint8_t(dbits >> 8);
        }
        if (lane < 16u) {
            int q0 = clamp(int(floor(src[b * 32u + uint(lane)] * id + 8.5f)), 0, 15);
            int q1 = clamp(int(floor(src[b * 32u + uint(lane) + 16u] * id + 8.5f)), 0, 15);
            blk[2u + uint(lane)] = uint8_t(q0 | (q1 << 4));
        }
    }
}

// SIMD-vectorized TurboQuant rotated Lloyd-Max quantize & pack writer.
// tq_table layout: [0..16]=codebook, [16..32]=thresholds, [32..32+d]=left_signs, [32+d..32+2d]=right_signs.
template <uint BITS>
inline void quantize_row_turboquant_simd(
    threadgroup float* buf,
    threadgroup uint* idx_buf,
    device const float* tq_table,
    device uint8_t* dst_bytes,
    uint head_dim,
    ushort lane
) {
    device const float* codebook = tq_table;
    device const float* thresholds = tq_table + 16u;
    device const float* left_signs = tq_table + 32u;
    device const float* right_signs = tq_table + 32u + head_dim;

    tq_signed_fwht_tg(buf, left_signs, right_signs, head_dim, lane);

    float sq = 0.0f;
    for (uint d = uint(lane); d < head_dim; d += 32u) {
        sq = fma(buf[d], buf[d], sq);
    }
    const float norm = sqrt(simd_sum(sq));
    const float inv_norm = (norm > 1e-12f) ? (1.0f / norm) : 0.0f;

    const uint n_thresh = (1u << BITS) - 1u;
    float dot_yc = 0.0f;
    float dot_cc = 0.0f;
    for (uint d = uint(lane); d < head_dim; d += 32u) {
        const float u = buf[d] * inv_norm;
        uint idx = 0u;
        for (uint t = 0u; t < n_thresh; ++t) {
            idx += uint(u > thresholds[t]);
        }
        idx_buf[d] = idx;
        const float c = codebook[idx];
        dot_yc = fma(u, c, dot_yc);
        dot_cc = fma(c, c, dot_cc);
    }
    const float tot_yc = simd_sum(dot_yc);
    const float tot_cc = simd_sum(dot_cc);
    const float gain = (tot_cc > 1e-12f) ? (tot_yc / tot_cc) : 1.0f;
    const float scale = norm * gain;

    if (lane == 0u) {
        reinterpret_cast<device float*>(dst_bytes)[0] = scale;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device uint* dst_words = reinterpret_cast<device uint*>(dst_bytes + 4u);
    const uint words = (head_dim * BITS + 31u) / 32u;
    for (uint w = uint(lane); w < words; w += 32u) {
        uint word = 0u;
        if (BITS == 2u) {
            const uint base = w * 16u;
            for (uint j = 0u; j < 16u && (base + j) < head_dim; ++j) {
                word |= (idx_buf[base + j] & 3u) << (j * 2u);
            }
        } else if (BITS == 4u) {
            const uint base = w * 8u;
            for (uint j = 0u; j < 8u && (base + j) < head_dim; ++j) {
                word |= (idx_buf[base + j] & 15u) << (j * 4u);
            }
        } else {
            const uint w_bit0 = w * 32u;
            const uint i_start = w_bit0 / 3u;
            const uint i_end = min(head_dim, (w_bit0 + 31u) / 3u + 1u);
            for (uint i = i_start; i < i_end; ++i) {
                const int rel = int(i * 3u) - int(w_bit0);
                const uint v = idx_buf[i] & 7u;
                if (rel >= 0) {
                    word |= v << uint(rel);
                } else {
                    word |= v >> uint(-rel);
                }
            }
        }
        dst_words[w] = word;
    }
}

// 1 simdgroup (32 threads) per (head, seq_pos).
kernel void rope_kv_f32(
    device const float*   q_in      [[buffer(0)]],
    device const float*   k_in      [[buffer(1)]],
    device const float*   v_in      [[buffer(2)]],
    device const float*   q_norm_w  [[buffer(3)]],
    device const float*   k_norm_w  [[buffer(4)]],
    device float*         q_out     [[buffer(5)]],
    device float*         k_cache   [[buffer(6)]],
    device float*         v_cache   [[buffer(7)]],
    constant RopeKvParams& p        [[buffer(8)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint total_heads = p.n_q_heads + p.n_kv_heads;
    const uint h_idx = tgid.x;
    const uint t = tgid.y;
    if (t >= p.seq_len || h_idx >= total_heads || p.head_dim > 256u) return;

    threadgroup float buf[256];
    const uint pos = p.pos_offset + t;
    if (h_idx < p.n_q_heads) {
        const size_t off = (size_t(t) * p.n_q_heads + h_idx) * p.head_dim;
        apply_rope_head_simd_f32(
            buf, q_in + off, q_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm, lane
        );
        for (uint i = uint(lane); i < p.head_dim; i += 32u) q_out[off + i] = buf[i];
    } else {
        const uint kvh = h_idx - p.n_q_heads;
        if (pos >= p.kv_capacity) return;
        const size_t src_off = (size_t(t) * p.n_kv_heads + kvh) * p.head_dim;
        const size_t dst_off = (size_t(kvh) * p.kv_capacity + pos) * p.head_dim;
        apply_rope_head_simd_f32(
            buf, k_in + src_off, k_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm, lane
        );
        for (uint i = uint(lane); i < p.head_dim; i += 32u) {
            k_cache[dst_off + i] = buf[i];
            v_cache[dst_off + i] = v_in[src_off + i];
        }
    }
}

kernel void rope_kv_f16(
    device const float*   q_in      [[buffer(0)]],
    device const float*   k_in      [[buffer(1)]],
    device const float*   v_in      [[buffer(2)]],
    device const float*   q_norm_w  [[buffer(3)]],
    device const float*   k_norm_w  [[buffer(4)]],
    device float*         q_out     [[buffer(5)]],
    device half*          k_cache   [[buffer(6)]],
    device half*          v_cache   [[buffer(7)]],
    constant RopeKvParams& p        [[buffer(8)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint total_heads = p.n_q_heads + p.n_kv_heads;
    const uint h_idx = tgid.x;
    const uint t = tgid.y;
    if (t >= p.seq_len || h_idx >= total_heads || p.head_dim > 256u) return;

    threadgroup float buf[256];
    const uint pos = p.pos_offset + t;
    if (h_idx < p.n_q_heads) {
        const size_t off = (size_t(t) * p.n_q_heads + h_idx) * p.head_dim;
        apply_rope_head_simd_f32(
            buf, q_in + off, q_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm, lane
        );
        for (uint i = uint(lane); i < p.head_dim; i += 32u) q_out[off + i] = buf[i];
    } else {
        const uint kvh = h_idx - p.n_q_heads;
        if (pos >= p.kv_capacity) return;
        const size_t src_off = (size_t(t) * p.n_kv_heads + kvh) * p.head_dim;
        const size_t dst_off = (size_t(kvh) * p.kv_capacity + pos) * p.head_dim;
        apply_rope_head_simd_f32(
            buf, k_in + src_off, k_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm, lane
        );
        for (uint i = uint(lane); i < p.head_dim; i += 32u) {
            k_cache[dst_off + i] = half(buf[i]);
            v_cache[dst_off + i] = half(v_in[src_off + i]);
        }
    }
}

kernel void rope_kv_q8_0(
    device const float*   q_in      [[buffer(0)]],
    device const float*   k_in      [[buffer(1)]],
    device const float*   v_in      [[buffer(2)]],
    device const float*   q_norm_w  [[buffer(3)]],
    device const float*   k_norm_w  [[buffer(4)]],
    device float*         q_out     [[buffer(5)]],
    device uint8_t*       k_cache   [[buffer(6)]],
    device uint8_t*       v_cache   [[buffer(7)]],
    constant RopeKvParams& p        [[buffer(8)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint total_heads = p.n_q_heads + p.n_kv_heads;
    const uint h_idx = tgid.x;
    const uint t = tgid.y;
    if (t >= p.seq_len || h_idx >= total_heads || p.head_dim > 256u || (p.head_dim & 31u) != 0u) return;

    threadgroup float buf[256];
    const uint pos = p.pos_offset + t;
    if (h_idx < p.n_q_heads) {
        const size_t off = (size_t(t) * p.n_q_heads + h_idx) * p.head_dim;
        apply_rope_head_simd_f32(
            buf, q_in + off, q_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm, lane
        );
        for (uint i = uint(lane); i < p.head_dim; i += 32u) q_out[off + i] = buf[i];
    } else {
        const uint kvh = h_idx - p.n_q_heads;
        if (pos >= p.kv_capacity) return;
        const size_t src_off = (size_t(t) * p.n_kv_heads + kvh) * p.head_dim;
        const size_t row_bytes = (size_t(p.head_dim) / 32u) * 34u;
        const size_t dst_off = (size_t(kvh) * p.kv_capacity + pos) * row_bytes;
        apply_rope_head_simd_f32(
            buf, k_in + src_off, k_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm, lane
        );
        quantize_row_q8_0_simd(buf, k_cache + dst_off, p.head_dim, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = uint(lane); i < p.head_dim; i += 32u) buf[i] = v_in[src_off + i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        quantize_row_q8_0_simd(buf, v_cache + dst_off, p.head_dim, lane);
    }
}

kernel void rope_kv_q4_0(
    device const float*   q_in      [[buffer(0)]],
    device const float*   k_in      [[buffer(1)]],
    device const float*   v_in      [[buffer(2)]],
    device const float*   q_norm_w  [[buffer(3)]],
    device const float*   k_norm_w  [[buffer(4)]],
    device float*         q_out     [[buffer(5)]],
    device uint8_t*       k_cache   [[buffer(6)]],
    device uint8_t*       v_cache   [[buffer(7)]],
    constant RopeKvParams& p        [[buffer(8)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint total_heads = p.n_q_heads + p.n_kv_heads;
    const uint h_idx = tgid.x;
    const uint t = tgid.y;
    if (t >= p.seq_len || h_idx >= total_heads || p.head_dim > 256u || (p.head_dim & 31u) != 0u) return;

    threadgroup float buf[256];
    const uint pos = p.pos_offset + t;
    if (h_idx < p.n_q_heads) {
        const size_t off = (size_t(t) * p.n_q_heads + h_idx) * p.head_dim;
        apply_rope_head_simd_f32(
            buf, q_in + off, q_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm, lane
        );
        for (uint i = uint(lane); i < p.head_dim; i += 32u) q_out[off + i] = buf[i];
    } else {
        const uint kvh = h_idx - p.n_q_heads;
        if (pos >= p.kv_capacity) return;
        const size_t src_off = (size_t(t) * p.n_kv_heads + kvh) * p.head_dim;
        const size_t row_bytes = (size_t(p.head_dim) / 32u) * 18u;
        const size_t dst_off = (size_t(kvh) * p.kv_capacity + pos) * row_bytes;
        apply_rope_head_simd_f32(
            buf, k_in + src_off, k_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm, lane
        );
        quantize_row_q4_0_simd(buf, k_cache + dst_off, p.head_dim, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = uint(lane); i < p.head_dim; i += 32u) buf[i] = v_in[src_off + i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        quantize_row_q4_0_simd(buf, v_cache + dst_off, p.head_dim, lane);
    }
}

template <uint BITS>
inline void rope_kv_tq_impl(
    device const float*   q_in,
    device const float*   k_in,
    device const float*   v_in,
    device const float*   q_norm_w,
    device const float*   k_norm_w,
    device float*         q_out,
    device uint8_t*       k_cache,
    device uint8_t*       v_cache,
    device const float*   tq_table,
    constant RopeKvParams& p,
    threadgroup float*    buf,
    threadgroup uint*     idx_buf,
    uint2  tgid,
    ushort lane
) {
    const uint total_heads = p.n_q_heads + p.n_kv_heads;
    const uint h_idx = tgid.x;
    const uint t = tgid.y;
    if (t >= p.seq_len || h_idx >= total_heads || p.head_dim > 256u) return;

    const uint pos = p.pos_offset + t;
    if (h_idx < p.n_q_heads) {
        const size_t off = (size_t(t) * p.n_q_heads + h_idx) * p.head_dim;
        apply_rope_head_simd_f32(
            buf, q_in + off, q_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm, lane
        );
        for (uint i = uint(lane); i < p.head_dim; i += 32u) q_out[off + i] = buf[i];
    } else {
        const uint kvh = h_idx - p.n_q_heads;
        if (pos >= p.kv_capacity) return;
        const size_t src_off = (size_t(t) * p.n_kv_heads + kvh) * p.head_dim;
        const size_t row_bytes = 4u + size_t((p.head_dim * BITS + 31u) / 32u) * 4u;
        const size_t dst_off = (size_t(kvh) * p.kv_capacity + pos) * row_bytes;
        apply_rope_head_simd_f32(
            buf, k_in + src_off, k_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm, lane
        );
        quantize_row_turboquant_simd<BITS>(buf, idx_buf, tq_table, k_cache + dst_off, p.head_dim, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = uint(lane); i < p.head_dim; i += 32u) buf[i] = v_in[src_off + i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        quantize_row_turboquant_simd<BITS>(buf, idx_buf, tq_table, v_cache + dst_off, p.head_dim, lane);
    }
}

#define DEF_ROPE_KV_TQ(NAME, BITS) \
kernel void NAME( \
    device const float*   q_in      [[buffer(0)]], \
    device const float*   k_in      [[buffer(1)]], \
    device const float*   v_in      [[buffer(2)]], \
    device const float*   q_norm_w  [[buffer(3)]], \
    device const float*   k_norm_w  [[buffer(4)]], \
    device float*         q_out     [[buffer(5)]], \
    device uint8_t*       k_cache   [[buffer(6)]], \
    device uint8_t*       v_cache   [[buffer(7)]], \
    device const float*   tq_table  [[buffer(8)]], \
    constant RopeKvParams& p        [[buffer(9)]], \
    uint2  tgid [[threadgroup_position_in_grid]], \
    ushort lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float buf[256]; \
    threadgroup uint  idx_buf[256]; \
    rope_kv_tq_impl<BITS>(q_in, k_in, v_in, q_norm_w, k_norm_w, q_out, k_cache, v_cache, tq_table, p, buf, idx_buf, tgid, lane); \
}

DEF_ROPE_KV_TQ(rope_kv_tq2, 2u)
DEF_ROPE_KV_TQ(rope_kv_tq3, 3u)
DEF_ROPE_KV_TQ(rope_kv_tq4, 4u)

// ---------------------------------------------------------------------------
// SIMD-vectorized Flash Decode (Fused 1-split + Split-K + Reduce) & Flash Prefill
// (GQA + causal + sliding window + softcap + sinks + F32/F16/Q8_0/Q4_0/TurboQuant)
// 1 simdgroup (32 threads) per (head, split) or (head, q_pos).
// ---------------------------------------------------------------------------

struct FlashAttnParams {
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint q_len;
    uint kv_len;
    uint kv_capacity;
    uint q_pos_offset;
    uint n_splits;
    uint window_size;  // 0 = full causal
    float scale;
    float softcap;     // <= 0 = disabled
    uint has_sinks;    // 1 = sinks[head] logit included in softmax denom
    uint causal;       // 1 = mask k_pos > q_pos
    uint kv_mode;      // 0 = f32, 1 = f16, 2 = q8_0, 3 = q4_0, 4 = tq2, 5 = tq3, 6 = tq4
};

inline float kv_read_elem(device const uint8_t* row_bytes, uint d, uint kv_mode) {
    if (kv_mode == 0u) {
        return reinterpret_cast<device const float*>(row_bytes)[d];
    } else if (kv_mode == 1u) {
        return float(reinterpret_cast<device const half*>(row_bytes)[d]);
    } else if (kv_mode == 2u) {
        const uint b = d >> 5;
        const uint j = d & 31u;
        device const uint8_t* blk = row_bytes + size_t(b) * 34u;
        const half dh = as_type<half>(ushort(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8)));
        return float(dh) * float(int8_t(blk[2u + j]));
    } else {
        const uint b = d >> 5;
        const uint j = d & 31u;
        device const uint8_t* blk = row_bytes + size_t(b) * 18u;
        const half dh = as_type<half>(ushort(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8)));
        const uint8_t byte = blk[2u + (j & 15u)];
        const uint nib = (j < 16u) ? (byte & 0x0Fu) : (byte >> 4);
        return float(dh) * (float(nib) - 8.0f);
    }
}

inline uint tq_read_idx(device const uint* words, uint d, uint bits) {
    const uint bit_pos = d * bits;
    const uint w = bit_pos >> 5u;
    const uint shift = bit_pos & 31u;
    const uint mask = (1u << bits) - 1u;
    uint val = words[w] >> shift;
    if (shift + bits > 32u) {
        val |= words[w + 1u] << (32u - shift);
    }
    return val & mask;
}

inline size_t kv_row_stride_bytes(uint head_dim, uint kv_mode) {
    if (kv_mode == 0u) return size_t(head_dim) * 4u;
    if (kv_mode == 1u) return size_t(head_dim) * 2u;
    if (kv_mode == 2u) return (size_t(head_dim) / 32u) * 34u;
    if (kv_mode == 3u) return (size_t(head_dim) / 32u) * 18u;
    const uint bits = (kv_mode == 4u) ? 2u : ((kv_mode == 5u) ? 3u : 4u);
    return 4u + size_t((head_dim * bits + 31u) / 32u) * 4u;
}

inline float apply_softcap(float score, float softcap) {
    if (softcap > 0.0f) {
        return softcap * tanh(score / softcap);
    }
    return score;
}

// Single-pass fused Flash Decode (n_splits == 1): zero partial buffers, zero reduce dispatch!
// Grid: (n_q_heads, 1, 1), threadsPerTG: (32, 1, 1).
// Dedicated zero-stack-frame fused FlashDecode for head_dim == 128, F16/F32 KV:
// Zero local arrays -> 0 B thread-local stack spill, 32 lanes x float4 = 128 dims!
kernel void flash_decode_fused_d128(
    device const float*      q       [[buffer(0)]],
    device const uint8_t*    k_cache [[buffer(1)]],
    device const uint8_t*    v_cache [[buffer(2)]],
    device const float*      sinks   [[buffer(3)]],
    device float*            out     [[buffer(4)]],
    constant FlashAttnParams& p      [[buffer(5)]],
    uint   qh   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (qh >= p.n_q_heads) return;
    const uint group_size = max(1u, p.n_q_heads / p.n_kv_heads);
    const uint kvh = qh / group_size;
    const uint q_pos = p.q_pos_offset;
    const uint end_kv = (p.causal != 0u) ? min(p.kv_len, q_pos + 1u) : p.kv_len;
    const uint start_kv = (p.window_size > 0u && end_kv > p.window_size)
        ? (end_kv - p.window_size) : 0u;

    const size_t q_off = size_t(qh) * 128u;
    const float4 qv = reinterpret_cast<device const float4*>(q + q_off)[lane];
    float4 acc = float4(0.0f);

    const bool is_f16 = (p.kv_mode == 1u);
    const size_t row_bytes = is_f16 ? 256ul : 512ul;
    const size_t head_base = size_t(kvh) * p.kv_capacity * row_bytes;
    float m = (p.has_sinks != 0u) ? sinks[qh] : -INFINITY;
    float l = (p.has_sinks != 0u) ? 1.0f : 0.0f;

    if (is_f16) {
        device const half4* k_h4 = reinterpret_cast<device const half4*>(k_cache + head_base);
        device const half4* v_h4 = reinterpret_cast<device const half4*>(v_cache + head_base);
        for (uint t = start_kv; t < end_kv; ++t) {
            const size_t idx = size_t(t) * 32u + uint(lane);
            const float dot_qk = simd_sum(dot(qv, float4(k_h4[idx])));
            const float score = apply_softcap(dot_qk * p.scale, p.softcap);
            const float m_new = max(m, score);
            const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
            const float beta = exp(score - m_new);
            l = l * alpha + beta;
            acc = fma(float4(beta), float4(v_h4[idx]), acc * alpha);
            m = m_new;
        }
    } else {
        device const float4* k_f4 = reinterpret_cast<device const float4*>(k_cache + head_base);
        device const float4* v_f4 = reinterpret_cast<device const float4*>(v_cache + head_base);
        for (uint t = start_kv; t < end_kv; ++t) {
            const size_t idx = size_t(t) * 32u + uint(lane);
            const float dot_qk = simd_sum(dot(qv, k_f4[idx]));
            const float score = apply_softcap(dot_qk * p.scale, p.softcap);
            const float m_new = max(m, score);
            const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
            const float beta = exp(score - m_new);
            l = l * alpha + beta;
            acc = fma(float4(beta), v_f4[idx], acc * alpha);
            m = m_new;
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    reinterpret_cast<device float4*>(out + q_off)[lane] = acc * inv_l;
}

// Single-dispatch fused QK-Norm + RoPE + F32/F16 KV write + FlashDecode (`M = 1`,
// `head_dim == 128`, `kv_mode <= 1`, `n_splits == 1`, `gqa_ratio <= 7`).
// Launches `gqa + 1` simdgroups per KV head:
//   - All `gqa` Q simdgroups and the dedicated K/V simdgroup (`sgid == gqa`)
//     execute QK-Norm + RoPE CONCURRENTLY in parallel using shared `cos/sin` tables
//     computed once via `exp2` + `sincos` (zero `pow`, zero redundant trig!).
// Grid: (n_kv_heads, 1, 1), threadsPerTG: ((gqa_ratio + 1) * 32, 1, 1).
kernel void rope_kv_flash_decode_d128(
    device const float*       q_in     [[buffer(0)]],
    device const float*       k_in     [[buffer(1)]],
    device const float*       v_in     [[buffer(2)]],
    device const float*       q_norm_w [[buffer(3)]],
    device const float*       k_norm_w [[buffer(4)]],
    device uint8_t*           k_cache  [[buffer(5)]],
    device uint8_t*           v_cache  [[buffer(6)]],
    device float*             out      [[buffer(7)]],
    constant RopeKvParams&    rp       [[buffer(8)]],
    constant FlashAttnParams& fp       [[buffer(9)]],
    uint   kvh  [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (kvh >= rp.n_kv_heads) return;
    const uint gqa = max(1u, rp.n_q_heads / rp.n_kv_heads);
    if (uint(sgid) > gqa || gqa > 7u) return;

    threadgroup float rope_c[64];
    threadgroup float rope_s[64];
    threadgroup float k_buf[128];
    threadgroup float v_buf[128];
    threadgroup float q_buf[7][128];

    const uint pos = rp.pos_offset;
    const uint rdim = (rp.rotary_dim == 0u) ? 128u : min(rp.rotary_dim, 128u);
    const uint half_r = rdim >> 1u;

    // Step 1: Compute shared cos/sin table ONCE in sgid == 0 (exp2 + sincos, zero pow),
    // while every simdgroup loads & optionally QK-normalizes its vector into TG scratch.
    if (sgid == 0u) {
        const float scaled_pos = float(pos) * rp.rope_scale;
        const float neg_log2_base_over_rdim = -log2(rp.rope_base) * (2.0f / float(rdim));
        for (uint i = uint(lane); i < half_r; i += 32u) {
            const float angle = scaled_pos * exp2(float(i) * neg_log2_base_over_rdim);
            float cv;
            const float sv = sincos(angle, cv);
            rope_c[i] = cv;
            rope_s[i] = sv;
        }
    }

    const bool is_f16 = (fp.kv_mode == 1u);
    const size_t row_bytes = is_f16 ? 256ul : 512ul;
    const size_t head_base = size_t(kvh) * size_t(fp.kv_capacity) * row_bytes;

    // Load & QK-norm Q (sgid < gqa) and K (sgid == gqa) in parallel!
    if (uint(sgid) < gqa) {
        const uint qh = kvh * gqa + uint(sgid);
        const size_t q_off = size_t(qh) * 128u;
        float4 v4 = reinterpret_cast<device const float4*>(q_in + q_off)[lane];
        if (rp.has_qk_norm != 0u) {
            const float inv_rms = rsqrt(simd_sum(dot(v4, v4)) * (1.0f / 128.0f) + rp.eps);
            v4 *= inv_rms * reinterpret_cast<device const float4*>(q_norm_w)[lane];
        }
        reinterpret_cast<threadgroup float4*>(q_buf[sgid])[lane] = v4;
    } else {
        const size_t kv_src = size_t(kvh) * 128u;
        float4 k4 = reinterpret_cast<device const float4*>(k_in + kv_src)[lane];
        if (rp.has_qk_norm != 0u) {
            const float inv_rms = rsqrt(simd_sum(dot(k4, k4)) * (1.0f / 128.0f) + rp.eps);
            k4 *= inv_rms * reinterpret_cast<device const float4*>(k_norm_w)[lane];
        }
        reinterpret_cast<threadgroup float4*>(k_buf)[lane] = k4;
        float4 v4 = reinterpret_cast<device const float4*>(v_in + kv_src)[lane];
        if (pos < rp.kv_capacity) {
            if (is_f16) {
                const half4 vh = half4(v4);
                reinterpret_cast<device half4*>(v_cache + head_base + size_t(pos) * 256ul)[lane] = vh;
                v4 = float4(vh);
            } else {
                reinterpret_cast<device float4*>(v_cache + head_base + size_t(pos) * 512ul)[lane] = v4;
            }
        }
        reinterpret_cast<threadgroup float4*>(v_buf)[lane] = v4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Apply RoPE in parallel using shared rope_c/rope_s table!
    if (uint(sgid) < gqa) {
        threadgroup float* qb = q_buf[sgid];
        for (uint i = uint(lane); i < half_r; i += 32u) {
            const float c = rope_c[i];
            const float s = rope_s[i];
            const uint i0 = (rp.traditional != 0u) ? (2u * i) : i;
            const uint i1 = (rp.traditional != 0u) ? (2u * i + 1u) : (i + half_r);
            const float x0 = qb[i0];
            const float x1 = qb[i1];
            qb[i0] = fma(x0, c, -x1 * s);
            qb[i1] = fma(x0, s,  x1 * c);
        }
    } else {
        for (uint i = uint(lane); i < half_r; i += 32u) {
            const float c = rope_c[i];
            const float s = rope_s[i];
            const uint i0 = (rp.traditional != 0u) ? (2u * i) : i;
            const uint i1 = (rp.traditional != 0u) ? (2u * i + 1u) : (i + half_r);
            const float x0 = k_buf[i0];
            const float x1 = k_buf[i1];
            k_buf[i0] = fma(x0, c, -x1 * s);
            k_buf[i1] = fma(x0, s,  x1 * c);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (pos < rp.kv_capacity) {
            float4 kr = reinterpret_cast<threadgroup const float4*>(k_buf)[lane];
            if (is_f16) {
                const half4 kh = half4(kr);
                reinterpret_cast<device half4*>(k_cache + head_base + size_t(pos) * 256ul)[lane] = kh;
                reinterpret_cast<threadgroup float4*>(k_buf)[lane] = float4(kh);
            } else {
                reinterpret_cast<device float4*>(k_cache + head_base + size_t(pos) * 512ul)[lane] = kr;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (uint(sgid) >= gqa) return;

    // Step 3: Every Q simdgroup runs zero-spill online-softmax FlashDecode over start_kv..end_kv.
    const uint qh = kvh * gqa + uint(sgid);
    const size_t q_off = size_t(qh) * 128u;
    const uint end_kv = (fp.causal != 0u) ? min(fp.kv_len, fp.q_pos_offset + 1u) : fp.kv_len;
    const uint start_kv = (fp.window_size > 0u && end_kv > fp.window_size)
        ? (end_kv - fp.window_size) : 0u;
    const float4 qv = reinterpret_cast<threadgroup const float4*>(q_buf[sgid])[lane];
    float4 acc = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    if (is_f16) {
        device const half4* k_h4 = reinterpret_cast<device const half4*>(k_cache + head_base);
        device const half4* v_h4 = reinterpret_cast<device const half4*>(v_cache + head_base);
        for (uint t = start_kv; t < end_kv; ++t) {
            float4 kv_vec, vv_vec;
            if (t == pos) {
                kv_vec = reinterpret_cast<threadgroup const float4*>(k_buf)[lane];
                vv_vec = reinterpret_cast<threadgroup const float4*>(v_buf)[lane];
            } else {
                const size_t idx = size_t(t) * 32u + uint(lane);
                kv_vec = float4(k_h4[idx]);
                vv_vec = float4(v_h4[idx]);
            }
            const float dot_qk = simd_sum(dot(qv, kv_vec));
            const float score = apply_softcap(dot_qk * fp.scale, fp.softcap);
            const float m_new = max(m, score);
            const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
            const float beta = exp(score - m_new);
            l = l * alpha + beta;
            acc = fma(float4(beta), vv_vec, acc * alpha);
            m = m_new;
        }
    } else {
        device const float4* k_f4 = reinterpret_cast<device const float4*>(k_cache + head_base);
        device const float4* v_f4 = reinterpret_cast<device const float4*>(v_cache + head_base);
        for (uint t = start_kv; t < end_kv; ++t) {
            float4 kv_vec, vv_vec;
            if (t == pos) {
                kv_vec = reinterpret_cast<threadgroup const float4*>(k_buf)[lane];
                vv_vec = reinterpret_cast<threadgroup const float4*>(v_buf)[lane];
            } else {
                const size_t idx = size_t(t) * 32u + uint(lane);
                kv_vec = k_f4[idx];
                vv_vec = v_f4[idx];
            }
            const float dot_qk = simd_sum(dot(qv, kv_vec));
            const float score = apply_softcap(dot_qk * fp.scale, fp.softcap);
            const float m_new = max(m, score);
            const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
            const float beta = exp(score - m_new);
            l = l * alpha + beta;
            acc = fma(float4(beta), vv_vec, acc * alpha);
            m = m_new;
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    reinterpret_cast<device float4*>(out + q_off)[lane] = acc * inv_l;
}

kernel void flash_decode_fused(
    device const float*      q       [[buffer(0)]],
    device const uint8_t*    k_cache [[buffer(1)]],
    device const uint8_t*    v_cache [[buffer(2)]],
    device const float*      sinks   [[buffer(3)]],
    device float*            out     [[buffer(4)]],
    constant FlashAttnParams& p      [[buffer(5)]],
    uint   qh   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (qh >= p.n_q_heads || p.head_dim > 256u) return;
    const uint group_size = max(1u, p.n_q_heads / p.n_kv_heads);
    const uint kvh = qh / group_size;
    const uint q_pos = p.q_pos_offset;
    const uint end_kv = (p.causal != 0u) ? min(p.kv_len, q_pos + 1u) : p.kv_len;
    const uint start_kv = (p.window_size > 0u && end_kv > p.window_size)
        ? (end_kv - p.window_size) : 0u;

    const size_t row_bytes = kv_row_stride_bytes(p.head_dim, p.kv_mode);
    const size_t head_base = size_t(kvh) * p.kv_capacity * row_bytes;
    float m = (p.has_sinks != 0u) ? sinks[qh] : -INFINITY;
    float l = (p.has_sinks != 0u) ? 1.0f : 0.0f;

    // Zero-spill register-resident fast path for head_dim == 128 (Qwen3/Llama3/Mistral/Gemma)
    // with F32 or F16 KV cache: 32 lanes x float4 = 128 elements, 1 coalesced vector load/token!
    if (p.head_dim == 128u && p.kv_mode <= 1u) {
        const size_t q_off = size_t(qh) * 128u;
        const float4 qv = reinterpret_cast<device const float4*>(q + q_off)[lane];
        float4 acc = float4(0.0f);
        for (uint t = start_kv; t < end_kv; ++t) {
            device const uint8_t* k_row = k_cache + head_base + size_t(t) * row_bytes;
            device const uint8_t* v_row = v_cache + head_base + size_t(t) * row_bytes;
            const float4 kv = (p.kv_mode == 1u)
                ? float4(reinterpret_cast<device const half4*>(k_row)[lane])
                : reinterpret_cast<device const float4*>(k_row)[lane];
            const float dot_qk = simd_sum(dot(qv, kv));
            const float score = apply_softcap(dot_qk * p.scale, p.softcap);
            const float m_new = max(m, score);
            const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
            const float beta = exp(score - m_new);
            l = l * alpha + beta;
            const float4 vv = (p.kv_mode == 1u)
                ? float4(reinterpret_cast<device const half4*>(v_row)[lane])
                : reinterpret_cast<device const float4*>(v_row)[lane];
            acc = fma(float4(beta), vv, acc * alpha);
            m = m_new;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        reinterpret_cast<device float4*>(out + q_off)[lane] = acc * inv_l;
        return;
    }
    if (p.head_dim == 64u && p.kv_mode <= 1u) {
        const size_t q_off = size_t(qh) * 64u;
        const float2 qv = reinterpret_cast<device const float2*>(q + q_off)[lane];
        float2 acc = float2(0.0f);
        for (uint t = start_kv; t < end_kv; ++t) {
            device const uint8_t* k_row = k_cache + head_base + size_t(t) * row_bytes;
            device const uint8_t* v_row = v_cache + head_base + size_t(t) * row_bytes;
            const float2 kv = (p.kv_mode == 1u)
                ? float2(reinterpret_cast<device const half2*>(k_row)[lane])
                : reinterpret_cast<device const float2*>(k_row)[lane];
            const float dot_qk = simd_sum(dot(qv, kv));
            const float score = apply_softcap(dot_qk * p.scale, p.softcap);
            const float m_new = max(m, score);
            const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
            const float beta = exp(score - m_new);
            l = l * alpha + beta;
            const float2 vv = (p.kv_mode == 1u)
                ? float2(reinterpret_cast<device const half2*>(v_row)[lane])
                : reinterpret_cast<device const float2*>(v_row)[lane];
            acc = fma(float2(beta), vv, acc * alpha);
            m = m_new;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        reinterpret_cast<device float2*>(out + q_off)[lane] = acc * inv_l;
        return;
    }

    const uint n_elem = (p.head_dim + 31u) >> 5u;
    const size_t q_off = size_t(qh) * p.head_dim;
    float qv[8];
    float acc[8];
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        qv[j] = (d < p.head_dim) ? q[q_off + d] : 0.0f;
        acc[j] = 0.0f;
    }

    for (uint t = start_kv; t < end_kv; ++t) {
        device const uint8_t* k_row = k_cache + head_base + size_t(t) * row_bytes;
        device const uint8_t* v_row = v_cache + head_base + size_t(t) * row_bytes;
        float dot_part = 0.0f;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                dot_part = fma(qv[j], kv_read_elem(k_row, d, p.kv_mode), dot_part);
            }
        }
        const float dot_qk = simd_sum(dot_part);
        const float score = apply_softcap(dot_qk * p.scale, p.softcap);
        const float m_new = max(m, score);
        const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
        const float beta = exp(score - m_new);
        l = l * alpha + beta;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                acc[j] = fma(beta, kv_read_elem(v_row, d, p.kv_mode), acc[j] * alpha);
            }
        }
        m = m_new;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        if (d < p.head_dim) {
            out[q_off + d] = acc[j] * inv_l;
        }
    }
}

// Grid: (n_q_heads, n_splits, 1), threadsPerTG: (32, 1, 1).
kernel void flash_decode_splitk(
    device const float*      q         [[buffer(0)]],
    device const uint8_t*    k_cache   [[buffer(1)]],
    device const uint8_t*    v_cache   [[buffer(2)]],
    device const float*      sinks     [[buffer(3)]],
    device float*            partial_o [[buffer(4)]],
    device float*            partial_m [[buffer(5)]],
    device float*            partial_l [[buffer(6)]],
    constant FlashAttnParams& p        [[buffer(7)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint qh = tgid.x;
    const uint sp = tgid.y;
    if (qh >= p.n_q_heads || sp >= p.n_splits || p.head_dim > 256u) return;

    const uint group_size = max(1u, p.n_q_heads / p.n_kv_heads);
    const uint kvh = qh / group_size;
    const uint q_pos = p.q_pos_offset;
    const uint end_kv = (p.causal != 0u) ? min(p.kv_len, q_pos + 1u) : p.kv_len;
    const uint start_kv_window = (p.window_size > 0u && end_kv > p.window_size)
        ? (end_kv - p.window_size) : 0u;

    const uint chunk = (p.kv_len + p.n_splits - 1u) / p.n_splits;
    const uint sp_start = max(sp * chunk, start_kv_window);
    const uint sp_end = min((sp + 1u) * chunk, end_kv);

    const size_t ml_idx = size_t(qh) * p.n_splits + sp;
    const size_t o_base = ml_idx * p.head_dim;
    const uint n_elem = (p.head_dim + 31u) >> 5u;

    if (sp_start >= sp_end) {
        if (lane == 0u) {
            partial_m[ml_idx] = -INFINITY;
            partial_l[ml_idx] = 0.0f;
        }
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) partial_o[o_base + d] = 0.0f;
        }
        return;
    }

    const size_t row_bytes = kv_row_stride_bytes(p.head_dim, p.kv_mode);
    const size_t head_base_bytes = size_t(kvh) * p.kv_capacity * row_bytes;
    float m = -INFINITY;
    float l = 0.0f;

    if (p.head_dim == 128u && p.kv_mode <= 1u) {
        const size_t q_off = size_t(qh) * 128u;
        const float4 qv = reinterpret_cast<device const float4*>(q + q_off)[lane];
        float4 acc = float4(0.0f);
        for (uint t = sp_start; t < sp_end; ++t) {
            device const uint8_t* k_row = k_cache + head_base_bytes + size_t(t) * row_bytes;
            device const uint8_t* v_row = v_cache + head_base_bytes + size_t(t) * row_bytes;
            const float4 kv = (p.kv_mode == 1u)
                ? float4(reinterpret_cast<device const half4*>(k_row)[lane])
                : reinterpret_cast<device const float4*>(k_row)[lane];
            const float dot_qk = simd_sum(dot(qv, kv));
            const float score = apply_softcap(dot_qk * p.scale, p.softcap);
            const float m_new = max(m, score);
            const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
            const float beta = exp(score - m_new);
            l = l * alpha + beta;
            const float4 vv = (p.kv_mode == 1u)
                ? float4(reinterpret_cast<device const half4*>(v_row)[lane])
                : reinterpret_cast<device const float4*>(v_row)[lane];
            acc = fma(float4(beta), vv, acc * alpha);
            m = m_new;
        }
        if (lane == 0u) {
            partial_m[ml_idx] = m;
            partial_l[ml_idx] = l;
        }
        reinterpret_cast<device float4*>(partial_o + o_base)[lane] = acc;
        return;
    }

    float qv[8];
    float acc[8];
    const size_t q_off = size_t(qh) * p.head_dim;
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        qv[j] = (d < p.head_dim) ? q[q_off + d] : 0.0f;
        acc[j] = 0.0f;
    }
    for (uint t = sp_start; t < sp_end; ++t) {
        device const uint8_t* k_row = k_cache + head_base_bytes + size_t(t) * row_bytes;
        device const uint8_t* v_row = v_cache + head_base_bytes + size_t(t) * row_bytes;
        float dot_part = 0.0f;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                dot_part = fma(qv[j], kv_read_elem(k_row, d, p.kv_mode), dot_part);
            }
        }
        const float dot_qk = simd_sum(dot_part);
        const float score = apply_softcap(dot_qk * p.scale, p.softcap);
        const float m_new = max(m, score);
        const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
        const float beta = exp(score - m_new);
        l = l * alpha + beta;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                acc[j] = fma(beta, kv_read_elem(v_row, d, p.kv_mode), acc[j] * alpha);
            }
        }
        m = m_new;
    }

    if (lane == 0u) {
        partial_m[ml_idx] = m;
        partial_l[ml_idx] = l;
    }
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        if (d < p.head_dim) partial_o[o_base + d] = acc[j];
    }
}

// Grid: (n_q_heads, 1, 1), threadsPerTG: (32, 1, 1).
kernel void flash_decode_reduce_f32(
    device const float*      partial_o [[buffer(0)]],
    device const float*      partial_m [[buffer(1)]],
    device const float*      partial_l [[buffer(2)]],
    device const float*      sinks     [[buffer(3)]],
    device float*            out       [[buffer(4)]],
    constant FlashAttnParams& p        [[buffer(5)]],
    uint   qh   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (qh >= p.n_q_heads || p.head_dim > 256u) return;

    float m_max = (p.has_sinks != 0u) ? sinks[qh] : -INFINITY;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const float ms = partial_m[size_t(qh) * p.n_splits + sp];
        if (partial_l[size_t(qh) * p.n_splits + sp] > 0.0f) {
            m_max = max(m_max, ms);
        }
    }

    float l_tot = (p.has_sinks != 0u && isfinite(m_max)) ? exp(sinks[qh] - m_max) : 0.0f;
    const uint n_elem = (p.head_dim + 31u) >> 5u;
    float acc[8];
    for (uint j = 0u; j < n_elem; ++j) acc[j] = 0.0f;

    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const size_t ml_idx = size_t(qh) * p.n_splits + sp;
        const float ls = partial_l[ml_idx];
        if (ls <= 0.0f) continue;
        const float w = exp(partial_m[ml_idx] - m_max);
        l_tot += ls * w;
        const size_t o_base = ml_idx * p.head_dim;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                acc[j] = fma(w, partial_o[o_base + d], acc[j]);
            }
        }
    }

    const size_t out_off = size_t(qh) * p.head_dim;
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        if (d < p.head_dim) {
            out[out_off + d] = acc[j] * inv_l;
        }
    }
}

// Grid: (n_q_heads, q_len, 1), threadsPerTG: (32, 1, 1).
kernel void flash_prefill_f32(
    device const float*      q       [[buffer(0)]],
    device const uint8_t*    k_cache [[buffer(1)]],
    device const uint8_t*    v_cache [[buffer(2)]],
    device const float*      sinks   [[buffer(3)]],
    device float*            out     [[buffer(4)]],
    constant FlashAttnParams& p      [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint qh = tgid.x;
    const uint qi = tgid.y;
    if (qh >= p.n_q_heads || qi >= p.q_len || p.head_dim > 256u) return;

    const uint group_size = max(1u, p.n_q_heads / p.n_kv_heads);
    const uint kvh = qh / group_size;
    const uint q_pos = p.q_pos_offset + qi;
    const uint end_kv = (p.causal != 0u) ? min(p.kv_len, q_pos + 1u) : p.kv_len;
    const uint start_kv = (p.window_size > 0u && end_kv > p.window_size)
        ? (end_kv - p.window_size) : 0u;

    const size_t row_bytes = kv_row_stride_bytes(p.head_dim, p.kv_mode);
    const size_t head_base = size_t(kvh) * p.kv_capacity * row_bytes;
    float m = (p.has_sinks != 0u) ? sinks[qh] : -INFINITY;
    float l = (p.has_sinks != 0u) ? 1.0f : 0.0f;

    if (p.head_dim == 128u && p.kv_mode <= 1u) {
        const size_t q_off = (size_t(qi) * p.n_q_heads + qh) * 128u;
        const float4 qv = reinterpret_cast<device const float4*>(q + q_off)[lane];
        float4 acc = float4(0.0f);
        for (uint t = start_kv; t < end_kv; ++t) {
            device const uint8_t* k_row = k_cache + head_base + size_t(t) * row_bytes;
            device const uint8_t* v_row = v_cache + head_base + size_t(t) * row_bytes;
            const float4 kv = (p.kv_mode == 1u)
                ? float4(reinterpret_cast<device const half4*>(k_row)[lane])
                : reinterpret_cast<device const float4*>(k_row)[lane];
            const float dot_qk = simd_sum(dot(qv, kv));
            const float score = apply_softcap(dot_qk * p.scale, p.softcap);
            const float m_new = max(m, score);
            const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
            const float beta = exp(score - m_new);
            l = l * alpha + beta;
            const float4 vv = (p.kv_mode == 1u)
                ? float4(reinterpret_cast<device const half4*>(v_row)[lane])
                : reinterpret_cast<device const float4*>(v_row)[lane];
            acc = fma(float4(beta), vv, acc * alpha);
            m = m_new;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        reinterpret_cast<device float4*>(out + q_off)[lane] = acc * inv_l;
        return;
    }
    if (p.head_dim == 64u && p.kv_mode <= 1u) {
        const size_t q_off = (size_t(qi) * p.n_q_heads + qh) * 64u;
        const float2 qv = reinterpret_cast<device const float2*>(q + q_off)[lane];
        float2 acc = float2(0.0f);
        for (uint t = start_kv; t < end_kv; ++t) {
            device const uint8_t* k_row = k_cache + head_base + size_t(t) * row_bytes;
            device const uint8_t* v_row = v_cache + head_base + size_t(t) * row_bytes;
            const float2 kv = (p.kv_mode == 1u)
                ? float2(reinterpret_cast<device const half2*>(k_row)[lane])
                : reinterpret_cast<device const float2*>(k_row)[lane];
            const float dot_qk = simd_sum(dot(qv, kv));
            const float score = apply_softcap(dot_qk * p.scale, p.softcap);
            const float m_new = max(m, score);
            const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
            const float beta = exp(score - m_new);
            l = l * alpha + beta;
            const float2 vv = (p.kv_mode == 1u)
                ? float2(reinterpret_cast<device const half2*>(v_row)[lane])
                : reinterpret_cast<device const float2*>(v_row)[lane];
            acc = fma(float2(beta), vv, acc * alpha);
            m = m_new;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        reinterpret_cast<device float2*>(out + q_off)[lane] = acc * inv_l;
        return;
    }

    const uint n_elem = (p.head_dim + 31u) >> 5u;
    float qv[8];
    float acc[8];
    const size_t q_off = (size_t(qi) * p.n_q_heads + qh) * p.head_dim;
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        qv[j] = (d < p.head_dim) ? q[q_off + d] : 0.0f;
        acc[j] = 0.0f;
    }

    for (uint t = start_kv; t < end_kv; ++t) {
        device const uint8_t* k_row = k_cache + head_base + size_t(t) * row_bytes;
        device const uint8_t* v_row = v_cache + head_base + size_t(t) * row_bytes;
        float dot_part = 0.0f;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                dot_part = fma(qv[j], kv_read_elem(k_row, d, p.kv_mode), dot_part);
            }
        }
        const float dot_qk = simd_sum(dot_part);
        const float score = apply_softcap(dot_qk * p.scale, p.softcap);
        const float m_new = max(m, score);
        const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
        const float beta = exp(score - m_new);
        l = l * alpha + beta;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                acc[j] = fma(beta, kv_read_elem(v_row, d, p.kv_mode), acc[j] * alpha);
            }
        }
        m = m_new;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        if (d < p.head_dim) {
            out[q_off + d] = acc[j] * inv_l;
        }
    }
}

// ---------------------------------------------------------------------------
// TurboQuant 2/3/4-bit Rotated KV Attention (Fused Decode, Split-K, Reduce, Prefill)
// Forward signed-FWHT on Q once, attend directly in rotated Lloyd-Max basis,
// inverse signed-FWHT on final normalized output once!
// ---------------------------------------------------------------------------

kernel void flash_decode_fused_tq(
    device const float*      q        [[buffer(0)]],
    device const uint8_t*    k_cache  [[buffer(1)]],
    device const uint8_t*    v_cache  [[buffer(2)]],
    device const float*      sinks    [[buffer(3)]],
    device float*            out      [[buffer(4)]],
    device const float*      tq_table [[buffer(5)]],
    constant FlashAttnParams& p       [[buffer(6)]],
    uint   qh   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (qh >= p.n_q_heads || p.head_dim > 256u) return;
    const uint bits = (p.kv_mode == 4u) ? 2u : ((p.kv_mode == 5u) ? 3u : 4u);
    const uint group_size = max(1u, p.n_q_heads / p.n_kv_heads);
    const uint kvh = qh / group_size;
    const uint q_pos = p.q_pos_offset;
    const uint end_kv = (p.causal != 0u) ? min(p.kv_len, q_pos + 1u) : p.kv_len;
    const uint start_kv = (p.window_size > 0u && end_kv > p.window_size)
        ? (end_kv - p.window_size) : 0u;

    threadgroup float buf[256];
    threadgroup float cb[16];
    if (lane < 16u) cb[lane] = tq_table[lane];
    const size_t q_off = size_t(qh) * p.head_dim;
    for (uint d = uint(lane); d < p.head_dim; d += 32u) buf[d] = q[q_off + d];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const float* left_signs = tq_table + 32u;
    device const float* right_signs = tq_table + 32u + p.head_dim;
    tq_signed_fwht_tg(buf, left_signs, right_signs, p.head_dim, lane);

    const uint n_elem = (p.head_dim + 31u) >> 5u;
    float qv[8];
    float acc[8];
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        qv[j] = (d < p.head_dim) ? buf[d] : 0.0f;
        acc[j] = 0.0f;
    }

    const size_t row_bytes = kv_row_stride_bytes(p.head_dim, p.kv_mode);
    const size_t head_base = size_t(kvh) * p.kv_capacity * row_bytes;
    float m = (p.has_sinks != 0u) ? sinks[qh] : -INFINITY;
    float l = (p.has_sinks != 0u) ? 1.0f : 0.0f;

    for (uint t = start_kv; t < end_kv; ++t) {
        device const uint8_t* k_row = k_cache + head_base + size_t(t) * row_bytes;
        device const uint8_t* v_row = v_cache + head_base + size_t(t) * row_bytes;
        const float k_scale = reinterpret_cast<device const float*>(k_row)[0];
        const float v_scale = reinterpret_cast<device const float*>(v_row)[0];
        device const uint* k_words = reinterpret_cast<device const uint*>(k_row + 4u);
        device const uint* v_words = reinterpret_cast<device const uint*>(v_row + 4u);

        float dot_part = 0.0f;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                dot_part = fma(qv[j], cb[tq_read_idx(k_words, d, bits)], dot_part);
            }
        }
        const float dot_qk = k_scale * simd_sum(dot_part);
        const float score = apply_softcap(dot_qk * p.scale, p.softcap);
        const float m_new = max(m, score);
        const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
        const float beta = exp(score - m_new);
        l = l * alpha + beta;
        const float bv = beta * v_scale;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                acc[j] = fma(bv, cb[tq_read_idx(v_words, d, bits)], acc[j] * alpha);
            }
        }
        m = m_new;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        if (d < p.head_dim) buf[d] = acc[j] * inv_l;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    tq_signed_fwht_tg(buf, right_signs, left_signs, p.head_dim, lane);
    for (uint d = uint(lane); d < p.head_dim; d += 32u) out[q_off + d] = buf[d];
}

kernel void flash_decode_splitk_tq(
    device const float*      q         [[buffer(0)]],
    device const uint8_t*    k_cache   [[buffer(1)]],
    device const uint8_t*    v_cache   [[buffer(2)]],
    device const float*      sinks     [[buffer(3)]],
    device float*            partial_o [[buffer(4)]],
    device float*            partial_m [[buffer(5)]],
    device float*            partial_l [[buffer(6)]],
    device const float*      tq_table  [[buffer(7)]],
    constant FlashAttnParams& p        [[buffer(8)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint qh = tgid.x;
    const uint sp = tgid.y;
    if (qh >= p.n_q_heads || sp >= p.n_splits || p.head_dim > 256u) return;

    const uint bits = (p.kv_mode == 4u) ? 2u : ((p.kv_mode == 5u) ? 3u : 4u);
    const uint group_size = max(1u, p.n_q_heads / p.n_kv_heads);
    const uint kvh = qh / group_size;
    const uint q_pos = p.q_pos_offset;
    const uint end_kv = (p.causal != 0u) ? min(p.kv_len, q_pos + 1u) : p.kv_len;
    const uint start_kv_window = (p.window_size > 0u && end_kv > p.window_size)
        ? (end_kv - p.window_size) : 0u;
    const uint chunk = (p.kv_len + p.n_splits - 1u) / p.n_splits;
    const uint sp_start = max(sp * chunk, start_kv_window);
    const uint sp_end = min((sp + 1u) * chunk, end_kv);

    const size_t ml_idx = size_t(qh) * p.n_splits + sp;
    const size_t o_base = ml_idx * p.head_dim;
    const uint n_elem = (p.head_dim + 31u) >> 5u;

    if (sp_start >= sp_end) {
        if (lane == 0u) {
            partial_m[ml_idx] = -INFINITY;
            partial_l[ml_idx] = 0.0f;
        }
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) partial_o[o_base + d] = 0.0f;
        }
        return;
    }

    threadgroup float buf[256];
    threadgroup float cb[16];
    if (lane < 16u) cb[lane] = tq_table[lane];
    const size_t q_off = size_t(qh) * p.head_dim;
    for (uint d = uint(lane); d < p.head_dim; d += 32u) buf[d] = q[q_off + d];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const float* left_signs = tq_table + 32u;
    device const float* right_signs = tq_table + 32u + p.head_dim;
    tq_signed_fwht_tg(buf, left_signs, right_signs, p.head_dim, lane);

    float qv[8];
    float acc[8];
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        qv[j] = (d < p.head_dim) ? buf[d] : 0.0f;
        acc[j] = 0.0f;
    }

    const size_t row_bytes = kv_row_stride_bytes(p.head_dim, p.kv_mode);
    const size_t head_base = size_t(kvh) * p.kv_capacity * row_bytes;
    float m = -INFINITY;
    float l = 0.0f;

    for (uint t = sp_start; t < sp_end; ++t) {
        device const uint8_t* k_row = k_cache + head_base + size_t(t) * row_bytes;
        device const uint8_t* v_row = v_cache + head_base + size_t(t) * row_bytes;
        const float k_scale = reinterpret_cast<device const float*>(k_row)[0];
        const float v_scale = reinterpret_cast<device const float*>(v_row)[0];
        device const uint* k_words = reinterpret_cast<device const uint*>(k_row + 4u);
        device const uint* v_words = reinterpret_cast<device const uint*>(v_row + 4u);

        float dot_part = 0.0f;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                dot_part = fma(qv[j], cb[tq_read_idx(k_words, d, bits)], dot_part);
            }
        }
        const float dot_qk = k_scale * simd_sum(dot_part);
        const float score = apply_softcap(dot_qk * p.scale, p.softcap);
        const float m_new = max(m, score);
        const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
        const float beta = exp(score - m_new);
        l = l * alpha + beta;
        const float bv = beta * v_scale;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                acc[j] = fma(bv, cb[tq_read_idx(v_words, d, bits)], acc[j] * alpha);
            }
        }
        m = m_new;
    }

    if (lane == 0u) {
        partial_m[ml_idx] = m;
        partial_l[ml_idx] = l;
    }
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        if (d < p.head_dim) partial_o[o_base + d] = acc[j];
    }
}

kernel void flash_decode_reduce_tq(
    device const float*      partial_o [[buffer(0)]],
    device const float*      partial_m [[buffer(1)]],
    device const float*      partial_l [[buffer(2)]],
    device const float*      sinks     [[buffer(3)]],
    device float*            out       [[buffer(4)]],
    device const float*      tq_table  [[buffer(5)]],
    constant FlashAttnParams& p        [[buffer(6)]],
    uint   qh   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (qh >= p.n_q_heads || p.head_dim > 256u) return;

    float m_max = (p.has_sinks != 0u) ? sinks[qh] : -INFINITY;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const float ms = partial_m[size_t(qh) * p.n_splits + sp];
        if (partial_l[size_t(qh) * p.n_splits + sp] > 0.0f) {
            m_max = max(m_max, ms);
        }
    }

    float l_tot = (p.has_sinks != 0u && isfinite(m_max)) ? exp(sinks[qh] - m_max) : 0.0f;
    const uint n_elem = (p.head_dim + 31u) >> 5u;
    float acc[8];
    for (uint j = 0u; j < n_elem; ++j) acc[j] = 0.0f;

    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const size_t ml_idx = size_t(qh) * p.n_splits + sp;
        const float ls = partial_l[ml_idx];
        if (ls <= 0.0f) continue;
        const float w = exp(partial_m[ml_idx] - m_max);
        l_tot += ls * w;
        const size_t o_base = ml_idx * p.head_dim;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) acc[j] = fma(w, partial_o[o_base + d], acc[j]);
        }
    }

    threadgroup float buf[256];
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        if (d < p.head_dim) buf[d] = acc[j] * inv_l;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device const float* left_signs = tq_table + 32u;
    device const float* right_signs = tq_table + 32u + p.head_dim;
    tq_signed_fwht_tg(buf, right_signs, left_signs, p.head_dim, lane);

    const size_t out_off = size_t(qh) * p.head_dim;
    for (uint d = uint(lane); d < p.head_dim; d += 32u) out[out_off + d] = buf[d];
}

kernel void flash_prefill_tq(
    device const float*      q        [[buffer(0)]],
    device const uint8_t*    k_cache  [[buffer(1)]],
    device const uint8_t*    v_cache  [[buffer(2)]],
    device const float*      sinks    [[buffer(3)]],
    device float*            out      [[buffer(4)]],
    device const float*      tq_table [[buffer(5)]],
    constant FlashAttnParams& p       [[buffer(6)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint qh = tgid.x;
    const uint qi = tgid.y;
    if (qh >= p.n_q_heads || qi >= p.q_len || p.head_dim > 256u) return;

    const uint bits = (p.kv_mode == 4u) ? 2u : ((p.kv_mode == 5u) ? 3u : 4u);
    const uint group_size = max(1u, p.n_q_heads / p.n_kv_heads);
    const uint kvh = qh / group_size;
    const uint q_pos = p.q_pos_offset + qi;
    const uint end_kv = (p.causal != 0u) ? min(p.kv_len, q_pos + 1u) : p.kv_len;
    const uint start_kv = (p.window_size > 0u && end_kv > p.window_size)
        ? (end_kv - p.window_size) : 0u;

    threadgroup float buf[256];
    threadgroup float cb[16];
    if (lane < 16u) cb[lane] = tq_table[lane];
    const size_t q_off = (size_t(qi) * p.n_q_heads + qh) * p.head_dim;
    for (uint d = uint(lane); d < p.head_dim; d += 32u) buf[d] = q[q_off + d];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const float* left_signs = tq_table + 32u;
    device const float* right_signs = tq_table + 32u + p.head_dim;
    tq_signed_fwht_tg(buf, left_signs, right_signs, p.head_dim, lane);

    const uint n_elem = (p.head_dim + 31u) >> 5u;
    float qv[8];
    float acc[8];
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        qv[j] = (d < p.head_dim) ? buf[d] : 0.0f;
        acc[j] = 0.0f;
    }

    const size_t row_bytes = kv_row_stride_bytes(p.head_dim, p.kv_mode);
    const size_t head_base = size_t(kvh) * p.kv_capacity * row_bytes;
    float m = (p.has_sinks != 0u) ? sinks[qh] : -INFINITY;
    float l = (p.has_sinks != 0u) ? 1.0f : 0.0f;

    for (uint t = start_kv; t < end_kv; ++t) {
        device const uint8_t* k_row = k_cache + head_base + size_t(t) * row_bytes;
        device const uint8_t* v_row = v_cache + head_base + size_t(t) * row_bytes;
        const float k_scale = reinterpret_cast<device const float*>(k_row)[0];
        const float v_scale = reinterpret_cast<device const float*>(v_row)[0];
        device const uint* k_words = reinterpret_cast<device const uint*>(k_row + 4u);
        device const uint* v_words = reinterpret_cast<device const uint*>(v_row + 4u);

        float dot_part = 0.0f;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                dot_part = fma(qv[j], cb[tq_read_idx(k_words, d, bits)], dot_part);
            }
        }
        const float dot_qk = k_scale * simd_sum(dot_part);
        const float score = apply_softcap(dot_qk * p.scale, p.softcap);
        const float m_new = max(m, score);
        const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
        const float beta = exp(score - m_new);
        l = l * alpha + beta;
        const float bv = beta * v_scale;
        for (uint j = 0u; j < n_elem; ++j) {
            const uint d = uint(lane) + j * 32u;
            if (d < p.head_dim) {
                acc[j] = fma(bv, cb[tq_read_idx(v_words, d, bits)], acc[j] * alpha);
            }
        }
        m = m_new;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint j = 0u; j < n_elem; ++j) {
        const uint d = uint(lane) + j * 32u;
        if (d < p.head_dim) buf[d] = acc[j] * inv_l;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    tq_signed_fwht_tg(buf, right_signs, left_signs, p.head_dim, lane);
    for (uint d = uint(lane); d < p.head_dim; d += 32u) out[q_off + d] = buf[d];
}

// ---------------------------------------------------------------------------
// Fused SwiGLU with optional swiglu_limit clamp & swiglu_alpha (GPT-OSS/Gemma)
// ---------------------------------------------------------------------------

struct SwigluFusedParams {
    uint count;
    float alpha;       // default 1.0; if > 0 uses g / (1 + exp(-alpha * g))
    float limit;       // <= 0 disabled; else clamp gate <= limit, up in [-limit, limit]
    uint add_one_up;   // 1 = (up + 1.0) * glu (GPT-OSS style)
};

kernel void swiglu_fused_f32(
    device const float*        gate [[buffer(0)]],
    device const float*        up   [[buffer(1)]],
    device float*              out  [[buffer(2)]],
    constant SwigluFusedParams& p   [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float g = gate[tid];
    float u = up[tid];
    if (p.limit > 0.0f) {
        g = min(g, p.limit);
        u = clamp(u, -p.limit, p.limit);
    }
    const float a = (p.alpha > 0.0f) ? p.alpha : 1.0f;
    const float glu = g / (1.0f + exp(-a * g));
    out[tid] = glu * (p.add_one_up != 0u ? (u + 1.0f) : u);
}

kernel void swiglu_fused_f16(
    device const half*         gate [[buffer(0)]],
    device const half*         up   [[buffer(1)]],
    device half*               out  [[buffer(2)]],
    constant SwigluFusedParams& p   [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float g = float(gate[tid]);
    float u = float(up[tid]);
    if (p.limit > 0.0f) {
        g = min(g, p.limit);
        u = clamp(u, -p.limit, p.limit);
    }
    const float a = (p.alpha > 0.0f) ? p.alpha : 1.0f;
    const float glu = g / (1.0f + exp(-a * g));
    out[tid] = half(glu * (p.add_one_up != 0u ? (u + 1.0f) : u));
}

// ---------------------------------------------------------------------------
// Quantized GEMV (Metal 3.1/3.2): Q2/Q3/Q4/Q5/Q6/Q8 affine & symmetric,
// MXFP4, NVFP4, FP8 (E4M3/E5M2) for M = 1..8 decode batches.
// ---------------------------------------------------------------------------

struct DirectQuantGemvParams {
    uint M;
    uint N;
    uint K;
    uint group_size;
    uint bits;       // 2,3,4,5,6,8 for integer; ignored for fp4/fp8 modes
    uint mode;       // 0=affine, 1=symmetric, 2=mxfp4, 3=nvfp4, 4=fp8_e4m3, 5=fp8_e5m2
};

constant float DIRECT_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

inline float direct_e8m0_to_f32(uint8_t x) {
    return as_type<float>((x == 0u) ? 0x00400000u : (uint32_t(x) << 23));
}

inline float direct_ue4m3_to_f32(uint8_t x) {
    if (x == 0x7Fu) return 0.0f;
    const int e = (x >> 3) & 0xF;
    const int m = x & 0x7;
    return (e == 0) ? float(m) * (1.0f / 512.0f)
                    : as_type<float>(uint32_t(((e + 120) << 23) | (m << 20)));
}

inline float direct_fp8_e4m3_to_f32(uint8_t x) {
    const uint s = (x >> 7) & 1u;
    const uint e = (x >> 3) & 0xFu;
    const uint m = x & 0x7u;
    if (e == 15u && m == 7u) return NAN;
    const float mag = (e == 0u)
        ? float(m) * (1.0f / 512.0f)
        : ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
    return s != 0u ? -mag : mag;
}

inline float direct_fp8_e5m2_to_f32(uint8_t x) {
    const uint s = (x >> 7) & 1u;
    const uint e = (x >> 2) & 0x1Fu;
    const uint m = x & 0x3u;
    if (e == 31u) return (m == 0u) ? (s != 0u ? -INFINITY : INFINITY) : NAN;
    const float mag = (e == 0u)
        ? float(m) * (1.0f / 65536.0f)
        : ldexp(1.0f + float(m) * 0.25f, int(e) - 15);
    return s != 0u ? -mag : mag;
}

inline uint unpack_lsb_bits(device const uint8_t* row_bytes, uint col, uint bits) {
    const uint bit_pos = col * bits;
    const uint byte_idx = bit_pos >> 3;
    const uint shift = bit_pos & 7u;
    const uint mask = (1u << bits) - 1u;
    uint val = uint(row_bytes[byte_idx]) >> shift;
    if (shift + bits > 8u) {
        val |= uint(row_bytes[byte_idx + 1u]) << (8u - shift);
    }
    return val & mask;
}

inline float direct_quant_weight(
    device const uint8_t* w_row,
    device const float*   scales_row,
    device const float*   biases_row,
    device const uint8_t* fp_scales_row,
    uint col,
    uint group_size,
    uint bits,
    uint mode
) {
    if (mode <= 1u) {
        const uint raw = unpack_lsb_bits(w_row, col, bits);
        const uint g = col / group_size;
        const float s = scales_row[g];
        if (mode == 0u) {
            return float(raw) * s + biases_row[g];
        } else {
            const float zp = float(1u << (bits - 1u));
            return (float(raw) - zp) * s;
        }
    } else if (mode == 2u) {
        const uint byte = w_row[col >> 1];
        const uint nib = ((col & 1u) == 0u) ? (byte & 0xFu) : (byte >> 4);
        return DIRECT_E2M1_LUT[nib] * direct_e8m0_to_f32(fp_scales_row[col / 32u]);
    } else if (mode == 3u) {
        const uint byte = w_row[col >> 1];
        const uint nib = ((col & 1u) == 0u) ? (byte & 0xFu) : (byte >> 4);
        return DIRECT_E2M1_LUT[nib] * direct_ue4m3_to_f32(fp_scales_row[col / 16u]);
    } else if (mode == 4u) {
        const uint g = col / group_size;
        return direct_fp8_e4m3_to_f32(w_row[col]) * scales_row[g];
    } else {
        const uint g = col / group_size;
        return direct_fp8_e5m2_to_f32(w_row[col]) * scales_row[g];
    }
}

kernel void direct_quant_gemv_f32(
    device const float*             X         [[buffer(0)]],
    device const uint8_t*           W         [[buffer(1)]],
    device const float*             scales    [[buffer(2)]],
    device const float*             biases    [[buffer(3)]],
    device const uint8_t*           fp_scales [[buffer(4)]],
    device float*                   Y         [[buffer(5)]],
    constant DirectQuantGemvParams& p         [[buffer(6)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort sg    [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id.x * 4u + uint(sg);
    const uint m_base = tg_id.y * 8u;
    if (row >= p.N || m_base >= p.M || p.group_size == 0u) return;

    const uint m_count = min(8u, p.M - m_base);
    const size_t w_row_bytes = (p.mode <= 1u)
        ? ((size_t(p.K) * p.bits + 7u) / 8u)
        : ((p.mode <= 3u) ? ((size_t(p.K) + 1u) / 2u) : size_t(p.K));
    const size_t num_groups = (p.K + p.group_size - 1u) / p.group_size;
    const size_t fp_sc_stride = (p.mode == 2u)
        ? ((size_t(p.K) + 31u) / 32u)
        : ((p.mode == 3u) ? ((size_t(p.K) + 15u) / 16u) : 0u);

    device const uint8_t* w_row = W + size_t(row) * w_row_bytes;
    device const float* s_row = scales + size_t(row) * num_groups;
    device const float* b_row = biases + size_t(row) * num_groups;
    device const uint8_t* fs_row = fp_scales + size_t(row) * fp_sc_stride;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint col = uint(lane); col < p.K; col += 32u) {
        const float w = direct_quant_weight(
            w_row, s_row, b_row, fs_row, col, p.group_size, p.bits, p.mode
        );
        for (uint mi = 0u; mi < m_count; ++mi) {
            acc[mi] = fma(X[size_t(m_base + mi) * p.K + col], w, acc[mi]);
        }
    }
    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            Y[size_t(m_base + mi) * p.N + row] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Indirect GPU MoE: Top-K Routing + Paired GateUp/SwiGLU + Down + Combine
// (Zero CPU sync between router, expert projections, and combine)
// ---------------------------------------------------------------------------

struct MoeRouteParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint renorm;       // 1 = renormalize selected softmax weights to sum to 1
};

// 1 simdgroup (32 threads) per token for fast parallel softmax + top-K routing.
kernel void moe_topk_route_f32(
    device const float*      logits      [[buffer(0)]],
    device uint*             expert_ids  [[buffer(1)]],
    device float*            expert_wts  [[buffer(2)]],
    constant MoeRouteParams& p           [[buffer(3)]],
    uint   tok  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (tok >= p.num_tokens || p.num_experts == 0u || p.top_k == 0u) return;
    const size_t base = size_t(tok) * p.num_experts;
    const uint k = min(p.top_k, min(p.num_experts, 16u));

    float local_max = -INFINITY;
    for (uint e = uint(lane); e < p.num_experts; e += 32u) {
        local_max = max(local_max, logits[base + e]);
    }
    const float max_l = simd_max(local_max);

    float local_denom = 0.0f;
    for (uint e = uint(lane); e < p.num_experts; e += 32u) {
        local_denom += exp(logits[base + e] - max_l);
    }
    const float denom = simd_sum(local_denom);

    uint picked[16];
    float picked_w[16];
    float picked_sum = 0.0f;
    for (uint slot = 0u; slot < k; ++slot) {
        float best_v = -INFINITY;
        uint best_e = p.num_experts;
        for (uint e = uint(lane); e < p.num_experts; e += 32u) {
            bool used = false;
            for (uint j = 0u; j < slot; ++j) {
                if (picked[j] == e) { used = true; break; }
            }
            if (used) continue;
            const float v = logits[base + e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        const float global_best = simd_max(best_v);
        const uint win_e = simd_min((best_v == global_best) ? best_e : 0xffffffffu);
        picked[slot] = win_e;
        const float w = (denom > 0.0f) ? (exp(global_best - max_l) / denom) : 0.0f;
        picked_w[slot] = w;
        picked_sum += w;
    }

    if (lane == 0u) {
        const float norm = (p.renorm != 0u && picked_sum > 0.0f) ? (1.0f / picked_sum) : 1.0f;
        const size_t obase = size_t(tok) * p.top_k;
        for (uint slot = 0u; slot < k; ++slot) {
            expert_ids[obase + slot] = picked[slot];
            expert_wts[obase + slot] = picked_w[slot] * norm;
        }
    }
}

struct MoeIndirectParams {
    uint num_tokens;
    uint top_k;
    uint hidden_dim;
    uint inter_dim;
    float swiglu_alpha;
    float swiglu_limit;
    uint add_one_up;
};

// Grid: (inter_dim, num_tokens * top_k, 1)
kernel void moe_indirect_gate_up_swiglu_f32(
    device const float*         x          [[buffer(0)]], // [T, H]
    device const float*         gate_w     [[buffer(1)]], // [E, I, H]
    device const float*         up_w       [[buffer(2)]], // [E, I, H]
    device const uint*          expert_ids [[buffer(3)]], // [T, K]
    device float*               mid        [[buffer(4)]], // [T, K, I]
    constant MoeIndirectParams& p          [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint tk = gid.y;
    if (i >= p.inter_dim || tk >= p.num_tokens * p.top_k) return;

    const uint tok = tk / p.top_k;
    const uint eid = expert_ids[tk];
    device const float* x_row = x + size_t(tok) * p.hidden_dim;
    const size_t w_off = (size_t(eid) * p.inter_dim + i) * p.hidden_dim;
    device const float* gw = gate_w + w_off;
    device const float* uw = up_w + w_off;

    float g = 0.0f;
    float u = 0.0f;
    for (uint h = 0u; h < p.hidden_dim; ++h) {
        const float xv = x_row[h];
        g = fma(xv, gw[h], g);
        u = fma(xv, uw[h], u);
    }
    if (p.swiglu_limit > 0.0f) {
        g = min(g, p.swiglu_limit);
        u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
    }
    const float a = (p.swiglu_alpha > 0.0f) ? p.swiglu_alpha : 1.0f;
    const float glu = g / (1.0f + exp(-a * g));
    mid[size_t(tk) * p.inter_dim + i] = glu * (p.add_one_up != 0u ? (u + 1.0f) : u);
}

// Grid: (hidden_dim, num_tokens, 1)
kernel void moe_indirect_down_combine_f32(
    device const float*         mid        [[buffer(0)]], // [T, K, I]
    device const float*         down_w     [[buffer(1)]], // [E, H, I]
    device const uint*          expert_ids [[buffer(2)]], // [T, K]
    device const float*         expert_wts [[buffer(3)]], // [T, K]
    device float*               out        [[buffer(4)]], // [T, H]
    constant MoeIndirectParams& p          [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint h = gid.x;
    const uint tok = gid.y;
    if (h >= p.hidden_dim || tok >= p.num_tokens) return;

    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint tk = tok * p.top_k + slot;
        const uint eid = expert_ids[tk];
        const float wt = expert_wts[tk];
        device const float* m_row = mid + size_t(tk) * p.inter_dim;
        device const float* dw = down_w + (size_t(eid) * p.hidden_dim + h) * p.inter_dim;
        float acc = 0.0f;
        for (uint i = 0u; i < p.inter_dim; ++i) {
            acc = fma(m_row[i], dw[i], acc);
        }
        total = fma(wt, acc, total);
    }
    out[size_t(tok) * p.hidden_dim + h] = total;
}

// ---------------------------------------------------------------------------
// GPU Sampling: deterministic argmax + stateless Gumbel-max top-k
// ---------------------------------------------------------------------------

struct SampleParams {
    uint batch;
    uint vocab_size;
    uint top_k;
    float temperature;
    uint seed_lo;
    uint seed_hi;
};

inline float uniform_open01(uint idx, uint row, uint seed_lo, uint seed_hi) {
    ulong x = (ulong(seed_hi) << 32) | ulong(seed_lo);
    x ^= ulong(row) * 0x9E3779B97F4A7C15ul;
    x ^= ulong(idx) * 0xBF58476D1CE4E5B9ul;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ul;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBul;
    x = x ^ (x >> 31);
    const uint mant = uint((x >> 40) & 0xFFFFFFu);
    return (float(mant) + 0.5f) * (1.0f / 16777216.0f);
}

// 1 threadgroup per batch row (256 threads). Deterministic lowest-index tie-break.
kernel void gpu_argmax_f32(
    device const float*    logits [[buffer(0)]],
    device uint*           tokens [[buffer(1)]],
    constant SampleParams& p      [[buffer(2)]],
    uint  row  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  ntg  [[threads_per_threadgroup]]
) {
    if (row >= p.batch || p.vocab_size == 0u) return;
    device const float* row_ptr = logits + size_t(row) * p.vocab_size;

    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < p.vocab_size; i += ntg) {
        const float v = row_ptr[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    threadgroup float s_val[256];
    threadgroup uint  s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = ntg >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const uint oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        tokens[row] = s_idx[0];
    }
}

// Parallel 2-stage GPU argmax for large vocabularies (e.g. 151,936 on Qwen3):
// Stage 1: 64 threadgroups x 256 threads scan the vocab in parallel across all GPU cores.
kernel void gpu_argmax_part_f32(
    device const float*    logits    [[buffer(0)]],
    device float*          part_val  [[buffer(1)]],
    device uint*           part_idx  [[buffer(2)]],
    constant SampleParams& p         [[buffer(3)]],
    uint  tgid [[threadgroup_position_in_grid]],
    uint  ntgs [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  ntg  [[threads_per_threadgroup]]
) {
    const uint n = p.vocab_size;
    float best_v = -INFINITY;
    uint best_i = 0u;
    const uint stride = ntgs * ntg;
    for (uint i = tgid * ntg + tid; i < n; i += stride) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    threadgroup float s_val[256];
    threadgroup uint  s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = ntg >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            const float ov = s_val[tid + s];
            const uint oi = s_idx[tid + s];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        part_val[tgid] = s_val[0];
        part_idx[tgid] = s_idx[0];
    }
}

// Stage 2: 1 threadgroup x 64 threads reduces the 64 partial maxima with lowest-index tie-break.
kernel void gpu_argmax_final_f32(
    device const float*    part_val [[buffer(0)]],
    device const uint*     part_idx [[buffer(1)]],
    device uint*           tokens   [[buffer(2)]],
    constant SampleParams& p        [[buffer(3)]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  ntg [[threads_per_threadgroup]]
) {
    const uint n = p.top_k; // holds num_parts
    float best_v = (tid < n) ? part_val[tid] : -INFINITY;
    uint best_i = (tid < n) ? part_idx[tid] : 0xFFFFFFFFu;
    threadgroup float s_val[64];
    threadgroup uint  s_idx[64];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = ntg >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            const float ov = s_val[tid + s];
            const uint oi = s_idx[tid + s];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        tokens[0] = s_idx[0];
    }
}

// Top-k + Gumbel-max sampling (1 thread per batch row; supports top_k <= 64).
kernel void gpu_topk_gumbel_f32(
    device const float*    logits [[buffer(0)]],
    device uint*           tokens [[buffer(1)]],
    constant SampleParams& p      [[buffer(2)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= p.batch || p.vocab_size == 0u) return;
    device const float* row_ptr = logits + size_t(row) * p.vocab_size;
    const uint k = (p.top_k == 0u) ? min(p.vocab_size, 64u) : min(p.top_k, min(p.vocab_size, 64u));

    if (p.temperature <= 0.0f || k == 1u) {
        float best_v = -INFINITY;
        uint best_i = 0u;
        for (uint i = 0u; i < p.vocab_size; ++i) {
            const float v = row_ptr[i];
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        tokens[row] = best_i;
        return;
    }

    float top_v[64];
    uint  top_i[64];
    uint filled = 0u;
    for (uint i = 0u; i < p.vocab_size; ++i) {
        const float v = row_ptr[i];
        if (filled < k) {
            top_v[filled] = v;
            top_i[filled] = i;
            filled++;
        } else {
            uint min_pos = 0u;
            for (uint j = 1u; j < k; ++j) {
                if (top_v[j] < top_v[min_pos]) min_pos = j;
            }
            if (v > top_v[min_pos]) {
                top_v[min_pos] = v;
                top_i[min_pos] = i;
            }
        }
    }

    const float inv_t = 1.0f / p.temperature;
    float best_g = -INFINITY;
    uint best_tok = top_i[0];
    for (uint j = 0u; j < filled; ++j) {
        const float u = uniform_open01(top_i[j], row, p.seed_lo, p.seed_hi);
        const float gumbel = -log(-log(u));
        const float score = top_v[j] * inv_t + gumbel;
        if (score > best_g || (score == best_g && top_i[j] < best_tok)) {
            best_g = score;
            best_tok = top_i[j];
        }
    }
    tokens[row] = best_tok;
}

// ---------------------------------------------------------------------------
// Direct-Metal single-command-buffer dense decoder helpers
// ---------------------------------------------------------------------------

struct EmbedLookupParams {
    uint seq_len;
    uint hidden_dim;
    uint vocab_size;
    uint reserved;
};

kernel void embed_lookup_f32(
    device const uint*       token_ids [[buffer(0)]],
    device const float*      table     [[buffer(1)]],
    device float*            out       [[buffer(2)]],
    constant EmbedLookupParams& p      [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (t >= p.seq_len || d >= p.hidden_dim) return;
    const uint tok = token_ids[t];
    out[size_t(t) * p.hidden_dim + d] = (tok < p.vocab_size) ? table[size_t(tok) * p.hidden_dim + d] : 0.0f;
}

struct VecAddParams {
    uint count;
};

kernel void vec_add_f32(
    device const float*    a   [[buffer(0)]],
    device const float*    b   [[buffer(1)]],
    device float*          out [[buffer(2)]],
    constant VecAddParams& p   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    out[gid] = a[gid] + b[gid];
}

struct LinearF32Params {
    uint m;
    uint n;
    uint k;
    uint has_bias;
};

// Pre-M5 Apple Silicon SIMD8 packed weight unpack helpers.
// IEEE half has unit spacing at 1024.0 (0x6400) and 1/16 spacing at 64.0 (0x5400),
// so adjacent 4-bit nibbles and 8-bit bytes unpack branchlessly in F16 without
// integer-to-float conversion instructions.
inline half2 simd8_origin4(uint zp) {
    return as_type<half2>(0x64006400u | ((zp * 0x1001u) & 0x000f000fu));
}

inline half2 simd8_unpack4(uint2 packet, uint i, half2 origin) {
    const uint pair = packet[i >> 2u] >> (((i >> 1u) & 1u) * 8u);
    if ((i & 1u) != 0u) {
        return as_type<half2>((pair & 0x00f000f0u) | 0x54005400u) - (origin - half2(960.0h));
    }
    return as_type<half2>((pair & 0x000f000fu) | 0x64006400u) - origin;
}

inline half2 simd8_unpack8(uint2 packet, uint i) {
    const uint pair = (packet[i >> 1u] >> ((i & 1u) * 8u)) & 0x00ff00ffu;
    return as_type<half2>(pair | 0x64006400u) - half2(1152.0h);
}

// Computes Y[m, n] = X[m, k] @ W[n, k]^T (+ bias[n]) with simdgroup reduction.
// 4 simdgroups (128 threads) per threadgroup; each simdgroup computes 1 output row
// across up to 8 tokens simultaneously, reading W once per 8 tokens.
kernel void linear_f32(
    device const float*       x    [[buffer(0)]],
    device const float*       w    [[buffer(1)]],
    device const float*       bias [[buffer(2)]],
    device float*             y    [[buffer(3)]],
    constant LinearF32Params& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg  [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 4u + uint(sg);
    const uint m_base = tgid.y * 8u;
    if (row >= p.n || m_base >= p.m) return;
    const uint m_count = min(8u, p.m - m_base);
    device const float* wp = w + size_t(row) * p.k;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool vec_aligned = (p.k & 3u) == 0u
        && (reinterpret_cast<ulong>(wp) & 15ul) == 0ul
        && (reinterpret_cast<ulong>(x + size_t(m_base) * p.k) & 15ul) == 0ul;
    if (vec_aligned) {
        const uint k4 = p.k >> 2;
        device const float4* wp4 = (device const float4*)wp;
        for (uint j = uint(lane); j < k4; j += 32u) {
            const float4 wv = wp4[j];
            for (uint mi = 0u; mi < m_count; ++mi) {
                device const float4* xp4 = (device const float4*)(x + size_t(m_base + mi) * p.k);
                acc[mi] += dot(xp4[j], wv);
            }
        }
    } else {
        for (uint j = uint(lane); j < p.k; j += 32u) {
            const float wv = wp[j];
            for (uint mi = 0u; mi < m_count; ++mi) {
                acc[mi] = fma(x[size_t(m_base + mi) * p.k + j], wv, acc[mi]);
            }
        }
    }
    const float b = (p.has_bias != 0u) ? bias[row] : 0.0f;
    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            y[size_t(m_base + mi) * p.n + row] = sum + b;
        }
    }
}

inline float direct_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

inline float4 direct_bf16x4_to_f32x4(ushort4 bits) {
    return as_type<float4>(uint4(bits) << 16u);
}

// Vectorized F16-weight / F32-activation GEMV (M <= 8, 4 simdgroups x 8 tokens).
kernel void linear_f16w_gemv(
    device const float*       x    [[buffer(0)]],
    device const half*        w    [[buffer(1)]],
    device const float*       bias [[buffer(2)]],
    device float*             y    [[buffer(3)]],
    constant LinearF32Params& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg  [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 4u + uint(sg);
    const uint m_base = tgid.y * 8u;
    if (row >= p.n || m_base >= p.m) return;
    const uint m_count = min(8u, p.m - m_base);
    device const half* wp = w + size_t(row) * p.k;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool vec_aligned = (p.k & 3u) == 0u
        && (reinterpret_cast<ulong>(wp) & 7ul) == 0ul
        && (reinterpret_cast<ulong>(x + size_t(m_base) * p.k) & 15ul) == 0ul;
    if (vec_aligned) {
        const uint k4 = p.k >> 2;
        device const half4* wp4 = (device const half4*)wp;
        for (uint j = uint(lane); j < k4; j += 32u) {
            const float4 wv = float4(wp4[j]);
            for (uint mi = 0u; mi < m_count; ++mi) {
                device const float4* xp4 = (device const float4*)(x + size_t(m_base + mi) * p.k);
                acc[mi] += dot(xp4[j], wv);
            }
        }
    } else {
        for (uint j = uint(lane); j < p.k; j += 32u) {
            const float wv = float(wp[j]);
            for (uint mi = 0u; mi < m_count; ++mi) {
                acc[mi] = fma(x[size_t(m_base + mi) * p.k + j], wv, acc[mi]);
            }
        }
    }
    const float b = (p.has_bias != 0u) ? bias[row] : 0.0f;
    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            y[size_t(m_base + mi) * p.n + row] = sum + b;
        }
    }
}

// Vectorized BF16-weight / F32-activation GEMV (M <= 8, 4 simdgroups x 8 tokens).
kernel void linear_bf16w_gemv(
    device const float*       x    [[buffer(0)]],
    device const ushort*      w    [[buffer(1)]],
    device const float*       bias [[buffer(2)]],
    device float*             y    [[buffer(3)]],
    constant LinearF32Params& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg  [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 4u + uint(sg);
    const uint m_base = tgid.y * 8u;
    if (row >= p.n || m_base >= p.m) return;
    const uint m_count = min(8u, p.m - m_base);
    device const ushort* wp = w + size_t(row) * p.k;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool vec_aligned = (p.k & 3u) == 0u
        && (reinterpret_cast<ulong>(wp) & 7ul) == 0ul
        && (reinterpret_cast<ulong>(x + size_t(m_base) * p.k) & 15ul) == 0ul;
    if (vec_aligned) {
        const uint k4 = p.k >> 2;
        device const ushort4* wp4 = (device const ushort4*)wp;
        for (uint j = uint(lane); j < k4; j += 32u) {
            const float4 wv = direct_bf16x4_to_f32x4(wp4[j]);
            for (uint mi = 0u; mi < m_count; ++mi) {
                device const float4* xp4 = (device const float4*)(x + size_t(m_base + mi) * p.k);
                acc[mi] += dot(xp4[j], wv);
            }
        }
    } else {
        for (uint j = uint(lane); j < p.k; j += 32u) {
            const float wv = direct_bf16_to_f32(wp[j]);
            for (uint mi = 0u; mi < m_count; ++mi) {
                acc[mi] = fma(x[size_t(m_base + mi) * p.k + j], wv, acc[mi]);
            }
        }
    }
    const float b = (p.has_bias != 0u) ? bias[row] : 0.0f;
    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            y[size_t(m_base + mi) * p.n + row] = sum + b;
        }
    }
}

// Tiled 32x32x32 simdgroup_float8x8 hardware MMA GEMM for F16 weights (Y = X @ W^T).
// 4 simdgroups (128 threads) arranged 2x2; each simdgroup computes a 16x16 tile.
kernel void linear_f16w_gemm(
    device const float*       x    [[buffer(0)]],
    device const half*        w    [[buffer(1)]],
    device const float*       bias [[buffer(2)]],
    device float*             y    [[buffer(3)]],
    constant LinearF32Params& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg  [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float As[32][36];
    threadgroup float Bs[32][36];

    const uint m_tile = tgid.y * 32u;
    const uint n_tile = tgid.x * 32u;
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint sg_m = (uint(sg) >> 1) * 16u;
    const uint sg_n = (uint(sg) & 1u) * 16u;

    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_tile = 0u; k_tile < p.k; k_tile += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            As[r][c] = (m_tile + r < p.m && k_tile + c < p.k)
                ? x[size_t(m_tile + r) * p.k + (k_tile + c)]
                : 0.0f;
            Bs[c][r] = (n_tile + r < p.n && k_tile + c < p.k)
                ? float(w[size_t(n_tile + r) * p.k + (k_tile + c)])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 A0, A1, B0, B1;
            simdgroup_load(A0, &As[sg_m + 0u][kk], 36u);
            simdgroup_load(A1, &As[sg_m + 8u][kk], 36u);
            simdgroup_load(B0, &Bs[kk][sg_n + 0u], 36u);
            simdgroup_load(B1, &Bs[kk][sg_n + 8u], 36u);
            simdgroup_multiply_accumulate(C00, A0, B0, C00);
            simdgroup_multiply_accumulate(C01, A0, B1, C01);
            simdgroup_multiply_accumulate(C10, A1, B0, C10);
            simdgroup_multiply_accumulate(C11, A1, B1, C11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse As as bounds-safe output staging tile (zero extra threadgroup RAM).
    simdgroup_store(C00, &As[sg_m + 0u][sg_n + 0u], 36u);
    simdgroup_store(C01, &As[sg_m + 0u][sg_n + 8u], 36u);
    simdgroup_store(C10, &As[sg_m + 8u][sg_n + 0u], 36u);
    simdgroup_store(C11, &As[sg_m + 8u][sg_n + 8u], 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gm = m_tile + r;
        const uint gn = n_tile + c;
        if (gm < p.m && gn < p.n) {
            const float val = As[r][c];
            y[size_t(gm) * p.n + gn] = (p.has_bias != 0u) ? (val + bias[gn]) : val;
        }
    }
}

// ---------------------------------------------------------------------------
// DirectWeight::{AffineQuant, Mxfp4, Fp8E4m3} linear & embedding kernels
// (Strict F32 accumulation; F16/BF16 scales/biases; UE8M0 & F32 FP8 scales)
// ---------------------------------------------------------------------------

struct QuantLinearParams {
    uint m;
    uint n;
    uint k;
    uint group_size;
    uint bits;           // AffineQuant: 2, 3, 4, 5, 6, 8
    uint mode;           // 0 = AffineQuant, 1 = Mxfp4, 2 = Fp8E4m3
    uint is_bf16_scales; // AffineQuant: 0 = F16, 1 = BF16
    uint scale_is_ue8m0; // Fp8E4m3: 1 = UE8M0 byte/block, 0 = LE float32/block
};

inline float decode_u16_scale(ushort bits, uint is_bf16) {
    return (is_bf16 != 0u) ? direct_bf16_to_f32(bits) : float(as_type<half>(bits));
}

inline size_t quant_weight_row_bytes(uint k, uint bits, uint mode) {
    if (mode == 0u) {
        const uint words = (k * bits + 31u) / 32u;
        return size_t(words) * 4u;
    } else if (mode == 1u) {
        return size_t((k + 1u) / 2u);
    }
    return size_t(k);
}

inline float dequant_direct_weight(
    device const uint8_t* w_row,
    device const uint8_t* scales_row,
    device const uint8_t* biases_row,
    uint col,
    uint group_size,
    uint bits,
    uint mode,
    uint is_bf16_scales,
    uint scale_is_ue8m0
) {
    if (mode == 0u) {
        const uint raw = unpack_lsb_bits(w_row, col, bits);
        const uint g = col / group_size;
        device const ushort* s16 = reinterpret_cast<device const ushort*>(scales_row);
        device const ushort* b16 = reinterpret_cast<device const ushort*>(biases_row);
        const float s = decode_u16_scale(s16[g], is_bf16_scales);
        const float b = decode_u16_scale(b16[g], is_bf16_scales);
        return fma(float(raw), s, b);
    } else if (mode == 1u) {
        const uint byte = w_row[col >> 1];
        const uint nib = ((col & 1u) == 0u) ? (byte & 0xFu) : (byte >> 4);
        return DIRECT_E2M1_LUT[nib] * direct_e8m0_to_f32(scales_row[col >> 5]);
    }
    const uint bs = max(1u, group_size);
    const uint g = col / bs;
    const float w = direct_fp8_e4m3_to_f32(w_row[col]);
    const float s = (scale_is_ue8m0 != 0u)
        ? direct_e8m0_to_f32(scales_row[g])
        : reinterpret_cast<device const float*>(scales_row)[g];
    return w * s;
}

inline size_t quant_scale_row_bytes(uint k, uint group_size, uint mode, uint scale_is_ue8m0) {
    if (mode == 0u) {
        return size_t((k + group_size - 1u) / group_size) * 2u;
    } else if (mode == 1u) {
        return size_t((k + 31u) / 32u);
    }
    const uint bs = max(1u, group_size);
    const size_t ng = size_t((k + bs - 1u) / bs);
    return (scale_is_ue8m0 != 0u) ? ng : (ng * 4u);
}

// Strict F32-accumulator quantized GEMV (M <= 8, F32 activations/output).
kernel void quant_gemv_f32(
    device const float*         x      [[buffer(0)]],
    device const uint8_t*       w      [[buffer(1)]],
    device const uint8_t*       scales [[buffer(2)]],
    device const uint8_t*       biases [[buffer(3)]],
    device float*               y      [[buffer(4)]],
    constant QuantLinearParams& p      [[buffer(5)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort sg    [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id.x * 4u + uint(sg);
    const uint m_base = tg_id.y * 8u;
    if (row >= p.n || m_base >= p.m || p.k == 0u) return;

    const uint gs = max(1u, p.group_size);
    const uint m_count = min(8u, p.m - m_base);
    const size_t w_stride = quant_weight_row_bytes(p.k, p.bits, p.mode);
    const size_t s_stride = quant_scale_row_bytes(p.k, gs, p.mode, p.scale_is_ue8m0);
    const size_t b_stride = (p.mode == 0u) ? s_stride : 0u;

    device const uint8_t* w_row = w + size_t(row) * w_stride;
    device const uint8_t* s_row = scales + size_t(row) * s_stride;
    device const uint8_t* b_row = biases + size_t(row) * b_stride;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = uint(lane); col < p.k; col += 32u) {
        const float wv = dequant_direct_weight(
            w_row, s_row, b_row, col, gs, p.bits, p.mode, p.is_bf16_scales, p.scale_is_ue8m0
        );
        for (uint mi = 0u; mi < m_count; ++mi) {
            acc[mi] = fma(x[size_t(m_base + mi) * p.k + col], wv, acc[mi]);
        }
    }
    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            y[size_t(m_base + mi) * p.n + row] = sum;
        }
    }
}

// Strict F32-accumulator quantized GEMV (M <= 8, F16 activations/output).
kernel void quant_gemv_f16(
    device const half*          x      [[buffer(0)]],
    device const uint8_t*       w      [[buffer(1)]],
    device const uint8_t*       scales [[buffer(2)]],
    device const uint8_t*       biases [[buffer(3)]],
    device half*                y      [[buffer(4)]],
    constant QuantLinearParams& p      [[buffer(5)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort sg    [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id.x * 4u + uint(sg);
    const uint m_base = tg_id.y * 8u;
    if (row >= p.n || m_base >= p.m || p.k == 0u) return;

    const uint gs = max(1u, p.group_size);
    const uint m_count = min(8u, p.m - m_base);
    const size_t w_stride = quant_weight_row_bytes(p.k, p.bits, p.mode);
    const size_t s_stride = quant_scale_row_bytes(p.k, gs, p.mode, p.scale_is_ue8m0);
    const size_t b_stride = (p.mode == 0u) ? s_stride : 0u;

    device const uint8_t* w_row = w + size_t(row) * w_stride;
    device const uint8_t* s_row = scales + size_t(row) * s_stride;
    device const uint8_t* b_row = biases + size_t(row) * b_stride;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = uint(lane); col < p.k; col += 32u) {
        const float wv = dequant_direct_weight(
            w_row, s_row, b_row, col, gs, p.bits, p.mode, p.is_bf16_scales, p.scale_is_ue8m0
        );
        for (uint mi = 0u; mi < m_count; ++mi) {
            acc[mi] = fma(float(x[size_t(m_base + mi) * p.k + col]), wv, acc[mi]);
        }
    }
    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            y[size_t(m_base + mi) * p.n + row] = half(sum);
        }
    }
}

// Tiled 16x16x32 strict F32-accumulator quantized GEMM (M > 8).
kernel void quant_gemm_f32(
    device const float*         x      [[buffer(0)]],
    device const uint8_t*       w      [[buffer(1)]],
    device const uint8_t*       scales [[buffer(2)]],
    device const uint8_t*       biases [[buffer(3)]],
    device float*               y      [[buffer(4)]],
    constant QuantLinearParams& p      [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid   [[thread_position_in_threadgroup]]
) {
    const uint m_idx = tg_id.y * 16u + tid.y;
    const uint n_idx = tg_id.x * 16u + tid.x;
    const uint gs = max(1u, p.group_size);
    const size_t w_stride = quant_weight_row_bytes(p.k, p.bits, p.mode);
    const size_t s_stride = quant_scale_row_bytes(p.k, gs, p.mode, p.scale_is_ue8m0);
    const size_t b_stride = (p.mode == 0u) ? s_stride : 0u;

    threadgroup float sX[16][32];
    threadgroup float sW[16][32];

    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        const uint k_a = k0 + tid.x;
        const uint k_b = k0 + tid.x + 16u;
        sX[tid.y][tid.x]       = (m_idx < p.m && k_a < p.k) ? x[size_t(m_idx) * p.k + k_a] : 0.0f;
        sX[tid.y][tid.x + 16u] = (m_idx < p.m && k_b < p.k) ? x[size_t(m_idx) * p.k + k_b] : 0.0f;

        const uint w_row_idx = tg_id.x * 16u + tid.y;
        float wa = 0.0f;
        float wb = 0.0f;
        if (w_row_idx < p.n) {
            device const uint8_t* w_row = w + size_t(w_row_idx) * w_stride;
            device const uint8_t* s_row = scales + size_t(w_row_idx) * s_stride;
            device const uint8_t* b_row = biases + size_t(w_row_idx) * b_stride;
            if (k_a < p.k) {
                wa = dequant_direct_weight(
                    w_row, s_row, b_row, k_a, gs, p.bits, p.mode, p.is_bf16_scales, p.scale_is_ue8m0
                );
            }
            if (k_b < p.k) {
                wb = dequant_direct_weight(
                    w_row, s_row, b_row, k_b, gs, p.bits, p.mode, p.is_bf16_scales, p.scale_is_ue8m0
                );
            }
        }
        sW[tid.y][tid.x]       = wa;
        sW[tid.y][tid.x + 16u] = wb;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; ++kk) {
            acc = fma(sX[tid.y][kk], sW[tid.x][kk], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m_idx < p.m && n_idx < p.n) {
        y[size_t(m_idx) * p.n + n_idx] = acc;
    }
}

kernel void embed_lookup_f16w(
    device const uint*          token_ids [[buffer(0)]],
    device const half*          table     [[buffer(1)]],
    device float*               out       [[buffer(2)]],
    constant EmbedLookupParams& p         [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (t >= p.seq_len || d >= p.hidden_dim) return;
    const uint tok = token_ids[t];
    out[size_t(t) * p.hidden_dim + d] = (tok < p.vocab_size) ? float(table[size_t(tok) * p.hidden_dim + d]) : 0.0f;
}

kernel void embed_lookup_bf16w(
    device const uint*          token_ids [[buffer(0)]],
    device const ushort*        table     [[buffer(1)]],
    device float*               out       [[buffer(2)]],
    constant EmbedLookupParams& p         [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (t >= p.seq_len || d >= p.hidden_dim) return;
    const uint tok = token_ids[t];
    out[size_t(t) * p.hidden_dim + d] = (tok < p.vocab_size) ? direct_bf16_to_f32(table[size_t(tok) * p.hidden_dim + d]) : 0.0f;
}

kernel void embed_lookup_quant_f32(
    device const uint*          token_ids [[buffer(0)]],
    device const uint8_t*       w         [[buffer(1)]],
    device const uint8_t*       scales    [[buffer(2)]],
    device const uint8_t*       biases    [[buffer(3)]],
    device float*               out       [[buffer(4)]],
    constant QuantLinearParams& p         [[buffer(5)]], // m=seq_len, n=vocab_size, k=hidden_dim
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (t >= p.m || d >= p.k) return;
    const uint tok = token_ids[t];
    if (tok >= p.n) {
        out[size_t(t) * p.k + d] = 0.0f;
        return;
    }
    const uint gs = max(1u, p.group_size);
    const size_t w_stride = quant_weight_row_bytes(p.k, p.bits, p.mode);
    const size_t s_stride = quant_scale_row_bytes(p.k, gs, p.mode, p.scale_is_ue8m0);
    const size_t b_stride = (p.mode == 0u) ? s_stride : 0u;
    out[size_t(t) * p.k + d] = dequant_direct_weight(
        w + size_t(tok) * w_stride,
        scales + size_t(tok) * s_stride,
        biases + size_t(tok) * b_stride,
        d, gs, p.bits, p.mode, p.is_bf16_scales, p.scale_is_ue8m0
    );
}

kernel void f32_to_f16_vec(
    device const float*    src [[buffer(0)]],
    device half*           dst [[buffer(1)]],
    constant VecAddParams& p   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.count) dst[gid] = half(src[gid]);
}

kernel void f16_to_f32_vec(
    device const half*     src [[buffer(0)]],
    device float*          dst [[buffer(1)]],
    constant VecAddParams& p   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.count) dst[gid] = float(src[gid]);
}

// Tiled 32x32x32 simdgroup_float8x8 hardware MMA GEMM for BF16 weights (Y = X @ W^T).
kernel void linear_bf16w_gemm(
    device const float*       x    [[buffer(0)]],
    device const ushort*      w    [[buffer(1)]],
    device const float*       bias [[buffer(2)]],
    device float*             y    [[buffer(3)]],
    constant LinearF32Params& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg  [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float As[32][36];
    threadgroup float Bs[32][36];

    const uint m_tile = tgid.y * 32u;
    const uint n_tile = tgid.x * 32u;
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint sg_m = (uint(sg) >> 1) * 16u;
    const uint sg_n = (uint(sg) & 1u) * 16u;

    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_tile = 0u; k_tile < p.k; k_tile += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            As[r][c] = (m_tile + r < p.m && k_tile + c < p.k)
                ? x[size_t(m_tile + r) * p.k + (k_tile + c)]
                : 0.0f;
            Bs[c][r] = (n_tile + r < p.n && k_tile + c < p.k)
                ? direct_bf16_to_f32(w[size_t(n_tile + r) * p.k + (k_tile + c)])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 A0, A1, B0, B1;
            simdgroup_load(A0, &As[sg_m + 0u][kk], 36u);
            simdgroup_load(A1, &As[sg_m + 8u][kk], 36u);
            simdgroup_load(B0, &Bs[kk][sg_n + 0u], 36u);
            simdgroup_load(B1, &Bs[kk][sg_n + 8u], 36u);
            simdgroup_multiply_accumulate(C00, A0, B0, C00);
            simdgroup_multiply_accumulate(C01, A0, B1, C01);
            simdgroup_multiply_accumulate(C10, A1, B0, C10);
            simdgroup_multiply_accumulate(C11, A1, B1, C11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C00, &As[sg_m + 0u][sg_n + 0u], 36u);
    simdgroup_store(C01, &As[sg_m + 0u][sg_n + 8u], 36u);
    simdgroup_store(C10, &As[sg_m + 8u][sg_n + 0u], 36u);
    simdgroup_store(C11, &As[sg_m + 8u][sg_n + 8u], 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gm = m_tile + r;
        const uint gn = n_tile + c;
        if (gm < p.m && gn < p.n) {
            const float val = As[r][c];
            y[size_t(gm) * p.n + gn] = (p.has_bias != 0u) ? (val + bias[gn]) : val;
        }
    }
}


// ===========================================================================
// DirectMetal 2.0 SOTA Kernels:
//   - L0 constant LUTs: kQuantFp8E4M3[256] (512 B) + kQuantFp4Pair[256] (1024 B)
//   - Branchless QUANT_X_F16 & QUANT_M_TILE function-constant specialization
//   - In-encoder device copies (ops_copy_f32 / ops_copy_u8), scale, softcap, GeGLU
//   - 4-row-per-SIMD 16-elem/lane coalesced GEMV (v2_q512_*)
//   - 4-SIMD-per-row narrow-row parallel K-reduction GEMV (v2_k4_*)
//   - Fused 3-target Q+K+V multi-projection SIMT GEMV (v2_multi3_*) + inline RMSNorm
//   - Fused Gate+Up+SwiGLU/GeGLU SIMT (v2_swiglu_simt_*) + inline RMSNorm
//   - M1-M4 simdgroup_half8x8 tiled GEMM (64x64 16 KB, 16x64 10 KB)
//     & fused 16x64 Gate+Up+SwiGLU/GeGLU (10 KB)
//   - SIMD-vectorized GPU-indirect MoE (F32/F16/BF16/AffineQuant/MXFP4/FP8/GGUF)
// ===========================================================================

#ifdef PMETAL_OFFLINE_TT_CONSTANTS
constant uint QUANT_M_TILE = 1u;
constant bool QUANT_X_F16  = false;
#else
constant uint QUANT_M_TILE [[function_constant(2)]];
constant bool QUANT_X_F16  [[function_constant(3)]];
#endif

// 512-byte L0 constant table for exact OCP FP8 E4M3FN -> half (1 load vs 9 ALU ops).
constant half kQuantFp8E4M3[256] = {
    half(0.0f), half(0.001953125f), half(0.00390625f), half(0.005859375f), half(0.0078125f), half(0.009765625f), half(0.01171875f), half(0.013671875f),
    half(0.015625f), half(0.017578125f), half(0.01953125f), half(0.021484375f), half(0.0234375f), half(0.025390625f), half(0.02734375f), half(0.029296875f),
    half(0.03125f), half(0.03515625f), half(0.0390625f), half(0.04296875f), half(0.046875f), half(0.05078125f), half(0.0546875f), half(0.05859375f),
    half(0.0625f), half(0.0703125f), half(0.078125f), half(0.0859375f), half(0.09375f), half(0.1015625f), half(0.109375f), half(0.1171875f),
    half(0.125f), half(0.140625f), half(0.15625f), half(0.171875f), half(0.1875f), half(0.203125f), half(0.21875f), half(0.234375f),
    half(0.25f), half(0.28125f), half(0.3125f), half(0.34375f), half(0.375f), half(0.40625f), half(0.4375f), half(0.46875f),
    half(0.5f), half(0.5625f), half(0.625f), half(0.6875f), half(0.75f), half(0.8125f), half(0.875f), half(0.9375f),
    half(1.0f), half(1.125f), half(1.25f), half(1.375f), half(1.5f), half(1.625f), half(1.75f), half(1.875f),
    half(2.0f), half(2.25f), half(2.5f), half(2.75f), half(3.0f), half(3.25f), half(3.5f), half(3.75f),
    half(4.0f), half(4.5f), half(5.0f), half(5.5f), half(6.0f), half(6.5f), half(7.0f), half(7.5f),
    half(8.0f), half(9.0f), half(10.0f), half(11.0f), half(12.0f), half(13.0f), half(14.0f), half(15.0f),
    half(16.0f), half(18.0f), half(20.0f), half(22.0f), half(24.0f), half(26.0f), half(28.0f), half(30.0f),
    half(32.0f), half(36.0f), half(40.0f), half(44.0f), half(48.0f), half(52.0f), half(56.0f), half(60.0f),
    half(64.0f), half(72.0f), half(80.0f), half(88.0f), half(96.0f), half(104.0f), half(112.0f), half(120.0f),
    half(128.0f), half(144.0f), half(160.0f), half(176.0f), half(192.0f), half(208.0f), half(224.0f), half(240.0f),
    half(256.0f), half(288.0f), half(320.0f), half(352.0f), half(384.0f), half(416.0f), half(448.0f), half(448.0f),
    half(-0.0f), half(-0.001953125f), half(-0.00390625f), half(-0.005859375f), half(-0.0078125f), half(-0.009765625f), half(-0.01171875f), half(-0.013671875f),
    half(-0.015625f), half(-0.017578125f), half(-0.01953125f), half(-0.021484375f), half(-0.0234375f), half(-0.025390625f), half(-0.02734375f), half(-0.029296875f),
    half(-0.03125f), half(-0.03515625f), half(-0.0390625f), half(-0.04296875f), half(-0.046875f), half(-0.05078125f), half(-0.0546875f), half(-0.05859375f),
    half(-0.0625f), half(-0.0703125f), half(-0.078125f), half(-0.0859375f), half(-0.09375f), half(-0.1015625f), half(-0.109375f), half(-0.1171875f),
    half(-0.125f), half(-0.140625f), half(-0.15625f), half(-0.171875f), half(-0.1875f), half(-0.203125f), half(-0.21875f), half(-0.234375f),
    half(-0.25f), half(-0.28125f), half(-0.3125f), half(-0.34375f), half(-0.375f), half(-0.40625f), half(-0.4375f), half(-0.46875f),
    half(-0.5f), half(-0.5625f), half(-0.625f), half(-0.6875f), half(-0.75f), half(-0.8125f), half(-0.875f), half(-0.9375f),
    half(-1.0f), half(-1.125f), half(-1.25f), half(-1.375f), half(-1.5f), half(-1.625f), half(-1.75f), half(-1.875f),
    half(-2.0f), half(-2.25f), half(-2.5f), half(-2.75f), half(-3.0f), half(-3.25f), half(-3.5f), half(-3.75f),
    half(-4.0f), half(-4.5f), half(-5.0f), half(-5.5f), half(-6.0f), half(-6.5f), half(-7.0f), half(-7.5f),
    half(-8.0f), half(-9.0f), half(-10.0f), half(-11.0f), half(-12.0f), half(-13.0f), half(-14.0f), half(-15.0f),
    half(-16.0f), half(-18.0f), half(-20.0f), half(-22.0f), half(-24.0f), half(-26.0f), half(-28.0f), half(-30.0f),
    half(-32.0f), half(-36.0f), half(-40.0f), half(-44.0f), half(-48.0f), half(-52.0f), half(-56.0f), half(-60.0f),
    half(-64.0f), half(-72.0f), half(-80.0f), half(-88.0f), half(-96.0f), half(-104.0f), half(-112.0f), half(-120.0f),
    half(-128.0f), half(-144.0f), half(-160.0f), half(-176.0f), half(-192.0f), half(-208.0f), half(-224.0f), half(-240.0f),
    half(-256.0f), half(-288.0f), half(-320.0f), half(-352.0f), half(-384.0f), half(-416.0f), half(-448.0f), half(-448.0f)
};

// 1024-byte L0 constant table mapping any byte (lo_nibble, hi_nibble) -> half2 FP4 E2M1 pair.
constant half2 kQuantFp4Pair[256] = {
    half2(0.0h, 0.0h), half2(0.5h, 0.0h), half2(1.0h, 0.0h), half2(1.5h, 0.0h), half2(2.0h, 0.0h), half2(3.0h, 0.0h), half2(4.0h, 0.0h), half2(6.0h, 0.0h), half2(-0.0h, 0.0h), half2(-0.5h, 0.0h), half2(-1.0h, 0.0h), half2(-1.5h, 0.0h), half2(-2.0h, 0.0h), half2(-3.0h, 0.0h), half2(-4.0h, 0.0h), half2(-6.0h, 0.0h),
    half2(0.0h, 0.5h), half2(0.5h, 0.5h), half2(1.0h, 0.5h), half2(1.5h, 0.5h), half2(2.0h, 0.5h), half2(3.0h, 0.5h), half2(4.0h, 0.5h), half2(6.0h, 0.5h), half2(-0.0h, 0.5h), half2(-0.5h, 0.5h), half2(-1.0h, 0.5h), half2(-1.5h, 0.5h), half2(-2.0h, 0.5h), half2(-3.0h, 0.5h), half2(-4.0h, 0.5h), half2(-6.0h, 0.5h),
    half2(0.0h, 1.0h), half2(0.5h, 1.0h), half2(1.0h, 1.0h), half2(1.5h, 1.0h), half2(2.0h, 1.0h), half2(3.0h, 1.0h), half2(4.0h, 1.0h), half2(6.0h, 1.0h), half2(-0.0h, 1.0h), half2(-0.5h, 1.0h), half2(-1.0h, 1.0h), half2(-1.5h, 1.0h), half2(-2.0h, 1.0h), half2(-3.0h, 1.0h), half2(-4.0h, 1.0h), half2(-6.0h, 1.0h),
    half2(0.0h, 1.5h), half2(0.5h, 1.5h), half2(1.0h, 1.5h), half2(1.5h, 1.5h), half2(2.0h, 1.5h), half2(3.0h, 1.5h), half2(4.0h, 1.5h), half2(6.0h, 1.5h), half2(-0.0h, 1.5h), half2(-0.5h, 1.5h), half2(-1.0h, 1.5h), half2(-1.5h, 1.5h), half2(-2.0h, 1.5h), half2(-3.0h, 1.5h), half2(-4.0h, 1.5h), half2(-6.0h, 1.5h),
    half2(0.0h, 2.0h), half2(0.5h, 2.0h), half2(1.0h, 2.0h), half2(1.5h, 2.0h), half2(2.0h, 2.0h), half2(3.0h, 2.0h), half2(4.0h, 2.0h), half2(6.0h, 2.0h), half2(-0.0h, 2.0h), half2(-0.5h, 2.0h), half2(-1.0h, 2.0h), half2(-1.5h, 2.0h), half2(-2.0h, 2.0h), half2(-3.0h, 2.0h), half2(-4.0h, 2.0h), half2(-6.0h, 2.0h),
    half2(0.0h, 3.0h), half2(0.5h, 3.0h), half2(1.0h, 3.0h), half2(1.5h, 3.0h), half2(2.0h, 3.0h), half2(3.0h, 3.0h), half2(4.0h, 3.0h), half2(6.0h, 3.0h), half2(-0.0h, 3.0h), half2(-0.5h, 3.0h), half2(-1.0h, 3.0h), half2(-1.5h, 3.0h), half2(-2.0h, 3.0h), half2(-3.0h, 3.0h), half2(-4.0h, 3.0h), half2(-6.0h, 3.0h),
    half2(0.0h, 4.0h), half2(0.5h, 4.0h), half2(1.0h, 4.0h), half2(1.5h, 4.0h), half2(2.0h, 4.0h), half2(3.0h, 4.0h), half2(4.0h, 4.0h), half2(6.0h, 4.0h), half2(-0.0h, 4.0h), half2(-0.5h, 4.0h), half2(-1.0h, 4.0h), half2(-1.5h, 4.0h), half2(-2.0h, 4.0h), half2(-3.0h, 4.0h), half2(-4.0h, 4.0h), half2(-6.0h, 4.0h),
    half2(0.0h, 6.0h), half2(0.5h, 6.0h), half2(1.0h, 6.0h), half2(1.5h, 6.0h), half2(2.0h, 6.0h), half2(3.0h, 6.0h), half2(4.0h, 6.0h), half2(6.0h, 6.0h), half2(-0.0h, 6.0h), half2(-0.5h, 6.0h), half2(-1.0h, 6.0h), half2(-1.5h, 6.0h), half2(-2.0h, 6.0h), half2(-3.0h, 6.0h), half2(-4.0h, 6.0h), half2(-6.0h, 6.0h),
    half2(0.0h, -0.0h), half2(0.5h, -0.0h), half2(1.0h, -0.0h), half2(1.5h, -0.0h), half2(2.0h, -0.0h), half2(3.0h, -0.0h), half2(4.0h, -0.0h), half2(6.0h, -0.0h), half2(-0.0h, -0.0h), half2(-0.5h, -0.0h), half2(-1.0h, -0.0h), half2(-1.5h, -0.0h), half2(-2.0h, -0.0h), half2(-3.0h, -0.0h), half2(-4.0h, -0.0h), half2(-6.0h, -0.0h),
    half2(0.0h, -0.5h), half2(0.5h, -0.5h), half2(1.0h, -0.5h), half2(1.5h, -0.5h), half2(2.0h, -0.5h), half2(3.0h, -0.5h), half2(4.0h, -0.5h), half2(6.0h, -0.5h), half2(-0.0h, -0.5h), half2(-0.5h, -0.5h), half2(-1.0h, -0.5h), half2(-1.5h, -0.5h), half2(-2.0h, -0.5h), half2(-3.0h, -0.5h), half2(-4.0h, -0.5h), half2(-6.0h, -0.5h),
    half2(0.0h, -1.0h), half2(0.5h, -1.0h), half2(1.0h, -1.0h), half2(1.5h, -1.0h), half2(2.0h, -1.0h), half2(3.0h, -1.0h), half2(4.0h, -1.0h), half2(6.0h, -1.0h), half2(-0.0h, -1.0h), half2(-0.5h, -1.0h), half2(-1.0h, -1.0h), half2(-1.5h, -1.0h), half2(-2.0h, -1.0h), half2(-3.0h, -1.0h), half2(-4.0h, -1.0h), half2(-6.0h, -1.0h),
    half2(0.0h, -1.5h), half2(0.5h, -1.5h), half2(1.0h, -1.5h), half2(1.5h, -1.5h), half2(2.0h, -1.5h), half2(3.0h, -1.5h), half2(4.0h, -1.5h), half2(6.0h, -1.5h), half2(-0.0h, -1.5h), half2(-0.5h, -1.5h), half2(-1.0h, -1.5h), half2(-1.5h, -1.5h), half2(-2.0h, -1.5h), half2(-3.0h, -1.5h), half2(-4.0h, -1.5h), half2(-6.0h, -1.5h),
    half2(0.0h, -2.0h), half2(0.5h, -2.0h), half2(1.0h, -2.0h), half2(1.5h, -2.0h), half2(2.0h, -2.0h), half2(3.0h, -2.0h), half2(4.0h, -2.0h), half2(6.0h, -2.0h), half2(-0.0h, -2.0h), half2(-0.5h, -2.0h), half2(-1.0h, -2.0h), half2(-1.5h, -2.0h), half2(-2.0h, -2.0h), half2(-3.0h, -2.0h), half2(-4.0h, -2.0h), half2(-6.0h, -2.0h),
    half2(0.0h, -3.0h), half2(0.5h, -3.0h), half2(1.0h, -3.0h), half2(1.5h, -3.0h), half2(2.0h, -3.0h), half2(3.0h, -3.0h), half2(4.0h, -3.0h), half2(6.0h, -3.0h), half2(-0.0h, -3.0h), half2(-0.5h, -3.0h), half2(-1.0h, -3.0h), half2(-1.5h, -3.0h), half2(-2.0h, -3.0h), half2(-3.0h, -3.0h), half2(-4.0h, -3.0h), half2(-6.0h, -3.0h),
    half2(0.0h, -4.0h), half2(0.5h, -4.0h), half2(1.0h, -4.0h), half2(1.5h, -4.0h), half2(2.0h, -4.0h), half2(3.0h, -4.0h), half2(4.0h, -4.0h), half2(6.0h, -4.0h), half2(-0.0h, -4.0h), half2(-0.5h, -4.0h), half2(-1.0h, -4.0h), half2(-1.5h, -4.0h), half2(-2.0h, -4.0h), half2(-3.0h, -4.0h), half2(-4.0h, -4.0h), half2(-6.0h, -4.0h),
    half2(0.0h, -6.0h), half2(0.5h, -6.0h), half2(1.0h, -6.0h), half2(1.5h, -6.0h), half2(2.0h, -6.0h), half2(3.0h, -6.0h), half2(4.0h, -6.0h), half2(6.0h, -6.0h), half2(-0.0h, -6.0h), half2(-0.5h, -6.0h), half2(-1.0h, -6.0h), half2(-1.5h, -6.0h), half2(-2.0h, -6.0h), half2(-3.0h, -6.0h), half2(-4.0h, -6.0h), half2(-6.0h, -6.0h)
};

struct DirectV2LinearParams {
    ulong stop_addr;
    uint  m;
    uint  n;
    uint  k;
    uint  group_size;
    uint  out_f16;
    uint  is_bf16_scales;
    uint  scale_is_ue8m0;
    uint  add_residual;
    uint  has_inline_norm;
    float norm_eps;
    float tensor_scale;
    float tensor_scale_b;
    float act_limit;
    uint  act_flags;
};

struct DirectMulti3Params {
    ulong stop_addr;
    uint  m;
    uint  k;
    uint  n0;
    uint  n1;
    uint  n2;
    uint  y0_byte_off;
    uint  y1_byte_off;
    uint  y2_byte_off;
    uint  group_size;
    uint  out_f16;
    uint  is_bf16_scales;
    uint  scale_is_ue8m0;
    uint  has_inline_norm;
    float norm_eps;
};

struct DirectCopyScaleParams {
    ulong stop_addr;
    uint  count;
    float value;
};

struct DirectMoeQuantParams {
    ulong stop_addr;
    uint  num_tokens;
    uint  top_k;
    uint  num_experts;
    uint  hidden_dim;
    uint  inter_dim;
    uint  group_size;
    uint  bits;
    uint  fmt;
    uint  flags;
    float swiglu_limit;
};

inline bool v2_stopped(ulong stop_addr) {
    return stop_addr != 0ul && *reinterpret_cast<device const uint*>(stop_addr) != 0u;
}

inline half4 v2_decode_fp4_u16(ushort packed) {
    return half4(kQuantFp4Pair[packed & 255u], kQuantFp4Pair[packed >> 8u]);
}

inline half4 v2_decode_u4_u16(ushort packed) {
    return half4(half(packed & 15u), half((packed >> 4u) & 15u),
                 half((packed >> 8u) & 15u), half((packed >> 12u) & 15u));
}

inline float4 v2_decode_u4_f32(uint packed) {
    return float4(float(packed & 15u), float((packed >> 4u) & 15u),
                  float((packed >> 8u) & 15u), float((packed >> 12u) & 15u));
}

// MLX-style zero-shift 4-bit QDOT over 16 packed nibbles (`uint2`).
// Caller pre-scales `xa..xd` ONCE per lane by `{1, 1/16, 1/256, 1/4096}`,
// eliminating all 16 nibble shifts and 16 float4 unpack temporaries across 4 rows!
inline float v2_qdot16_u4(uint2 pk, float4 xas, float4 xbs, float4 xcs, float4 xds) {
    const ushort u0 = ushort(pk.x);
    const ushort u1 = ushort(pk.x >> 16u);
    const ushort u2 = ushort(pk.y);
    const ushort u3 = ushort(pk.y >> 16u);
    float d = fma(float(u0 & 0x000Fu), xas.x,
              fma(float(u0 & 0x00F0u), xas.y,
              fma(float(u0 & 0x0F00u), xas.z, float(u0 & 0xF000u) * xas.w)));
    d = fma(float(u1 & 0x000Fu), xbs.x,
        fma(float(u1 & 0x00F0u), xbs.y,
        fma(float(u1 & 0x0F00u), xbs.z,
        fma(float(u1 & 0xF000u), xbs.w, d))));
    d = fma(float(u2 & 0x000Fu), xcs.x,
        fma(float(u2 & 0x00F0u), xcs.y,
        fma(float(u2 & 0x0F00u), xcs.z,
        fma(float(u2 & 0xF000u), xcs.w, d))));
    d = fma(float(u3 & 0x000Fu), xds.x,
        fma(float(u3 & 0x00F0u), xds.y,
        fma(float(u3 & 0x0F00u), xds.z,
        fma(float(u3 & 0xF000u), xds.w, d))));
    return d;
}

inline half4 v2_decode_fp8_u32(uint packed) {
    return half4(kQuantFp8E4M3[packed & 255u],
                 kQuantFp8E4M3[(packed >> 8u) & 255u],
                 kQuantFp8E4M3[(packed >> 16u) & 255u],
                 kQuantFp8E4M3[packed >> 24u]);
}

inline float4 v2_load_x_f4(device const uchar* A, ulong elem_off) {
    if (QUANT_X_F16) {
        return float4(*reinterpret_cast<device const half4*>(
            reinterpret_cast<device const half*>(A) + elem_off));
    }
    return *reinterpret_cast<device const float4*>(
        reinterpret_cast<device const float*>(A) + elem_off);
}

inline half4 v2_load_x_h4(device const uchar* A, ulong elem_off) {
    if (QUANT_X_F16) {
        return *reinterpret_cast<device const half4*>(
            reinterpret_cast<device const half*>(A) + elem_off);
    }
    return half4(*reinterpret_cast<device const float4*>(
        reinterpret_cast<device const float*>(A) + elem_off));
}

inline float v2_read_res(device const uchar* R, ulong elem_off, uint out_f16) {
    if (out_f16 != 0u) {
        return float(reinterpret_cast<device const half*>(R)[elem_off]);
    }
    return reinterpret_cast<device const float*>(R)[elem_off];
}

inline void v2_store_y(device uchar* C, ulong elem_off, float v, uint out_f16) {
    if (out_f16 != 0u) {
        reinterpret_cast<device half*>(C)[elem_off] = half(clamp(v, -65504.0f, 65504.0f));
    } else {
        reinterpret_cast<device float*>(C)[elem_off] = v;
    }
}

inline float v2_gelu_tanh(float x) {
    const float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(inner));
}

inline float v2_apply_glu(float g, float u, float limit, uint act_flags) {
    if (limit > 0.0f) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    const float act = ((act_flags & 1u) != 0u)
        ? v2_gelu_tanh(g)
        : (g / (1.0f + exp(-g)));
    return act * (((act_flags & 2u) != 0u) ? (u + 1.0f) : u);
}

// ---------------------------------------------------------------------------
// In-encoder device copies (zero blit switches), scale, softcap, GeGLU
// ---------------------------------------------------------------------------

kernel void ops_copy_f32(
    device const float*             src [[buffer(0)]],
    device float*                   dst [[buffer(1)]],
    constant DirectCopyScaleParams& p   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (v2_stopped(p.stop_addr)) return;
    const uint base = gid * 4u;
    if (base >= p.count) return;
    if (base + 4u <= p.count
        && (reinterpret_cast<ulong>(src) & 15ul) == 0ul
        && (reinterpret_cast<ulong>(dst) & 15ul) == 0ul) {
        reinterpret_cast<device float4*>(dst)[gid] =
            reinterpret_cast<device const float4*>(src)[gid];
    } else {
        for (uint i = 0u; i < 4u && (base + i) < p.count; ++i) {
            dst[base + i] = src[base + i];
        }
    }
}

kernel void ops_copy_u8(
    device const uchar*             src [[buffer(0)]],
    device uchar*                   dst [[buffer(1)]],
    constant DirectCopyScaleParams& p   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count || v2_stopped(p.stop_addr)) return;
    dst[gid] = src[gid];
}

kernel void ops_scale_f32(
    device float*                   buf [[buffer(0)]],
    constant DirectCopyScaleParams& p   [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count || v2_stopped(p.stop_addr)) return;
    buf[gid] *= p.value;
}

kernel void ops_softcap_f32(
    device float*                   buf [[buffer(0)]],
    constant DirectCopyScaleParams& p   [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count || v2_stopped(p.stop_addr)) return;
    if (p.value > 0.0f) {
        buf[gid] = p.value * tanh(buf[gid] / p.value);
    }
}

kernel void geglu_fused_f32(
    device const float*             gate [[buffer(0)]],
    device const float*             up   [[buffer(1)]],
    device float*                   out  [[buffer(2)]],
    constant DirectCopyScaleParams& p    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count || v2_stopped(p.stop_addr)) return;
    out[gid] = v2_gelu_tanh(gate[gid]) * up[gid];
}

// ---------------------------------------------------------------------------
// Unified V2 Weight Strides & 16-element Coalesced Unpack Helpers
// V2_FMT: 0=F32, 1=F16, 2=BF16, 3=Affine4, 4=Affine8, 5=Mxfp4, 6=Nvfp4, 7=Fp8E4m3
// ---------------------------------------------------------------------------

template <int FMT>
inline ulong v2_w_row_stride(uint K) {
    if (FMT == 0) return ulong(K) * 4ul;
    else if (FMT == 1 || FMT == 2) return ulong(K) * 2ul;
    else if (FMT == 3) return ulong((K * 4u + 31u) / 32u) * 4ul;
    else if (FMT == 5 || FMT == 6) return ulong((K + 1u) >> 1u);
    else return ulong(K);
}

template <int FMT>
inline ulong v2_s_row_stride(uint K, uint gs, uint scale_is_ue8m0) {
    if (FMT == 3 || FMT == 4) {
        return ulong((K + gs - 1u) / gs) * 2ul;
    } else if (FMT == 5) {
        return ulong((K + 31u) >> 5u);
    } else if (FMT == 6) {
        return ulong((K + 15u) >> 4u);
    } else if (FMT == 7) {
        const ulong ng = ulong((K + gs - 1u) / gs);
        return (scale_is_ue8m0 != 0u) ? ng : (ng * 4ul);
    } else {
        return 0ul;
    }
}

// Decode 16 elements starting at col_base (multiple of 16) from a weight row.
// For Affine4/Affine8/Mxfp4/Nvfp4/Fp8E4m3, all 16 elements lie in one group when gs >= 16.
template <int FMT>
inline void v2_unpack16_f32(
    device const uchar* w_row,
    device const uchar* s_row,
    device const uchar* b_row,
    uint col_base,
    uint gs,
    uint is_bf16_scales,
    uint scale_is_ue8m0,
    thread float4& w0,
    thread float4& w1,
    thread float4& w2,
    thread float4& w3,
    thread float& sc,
    thread float& bi
) {
    sc = 1.0f;
    bi = 0.0f;
    if (FMT == 0) {
        device const float4* wf = reinterpret_cast<device const float4*>(w_row) + (col_base >> 2u);
        w0 = wf[0]; w1 = wf[1]; w2 = wf[2]; w3 = wf[3];
    } else if (FMT == 1) {
        device const half4* wh = reinterpret_cast<device const half4*>(w_row) + (col_base >> 2u);
        w0 = float4(wh[0]); w1 = float4(wh[1]); w2 = float4(wh[2]); w3 = float4(wh[3]);
    } else if (FMT == 2) {
        device const ushort4* wb = reinterpret_cast<device const ushort4*>(w_row) + (col_base >> 2u);
        w0 = direct_bf16x4_to_f32x4(wb[0]);
        w1 = direct_bf16x4_to_f32x4(wb[1]);
        w2 = direct_bf16x4_to_f32x4(wb[2]);
        w3 = direct_bf16x4_to_f32x4(wb[3]);
    } else if (FMT == 3) {
        const uint2 pk = reinterpret_cast<device const uint2*>(w_row)[col_base >> 4u];
        w0 = v2_decode_u4_f32(pk.x);
        w1 = v2_decode_u4_f32(pk.x >> 16u);
        w2 = v2_decode_u4_f32(pk.y);
        w3 = v2_decode_u4_f32(pk.y >> 16u);
        const uint gi = ((gs & (gs - 1u)) == 0u) ? (col_base >> ctz(gs)) : (col_base / gs);
        sc = decode_u16_scale(reinterpret_cast<device const ushort*>(s_row)[gi], is_bf16_scales);
        bi = decode_u16_scale(reinterpret_cast<device const ushort*>(b_row)[gi], is_bf16_scales);
    } else if (FMT == 4) {
        const uint4 pk = reinterpret_cast<device const uint4*>(w_row)[col_base >> 4u];
        w0 = float4(as_type<uchar4>(pk.x));
        w1 = float4(as_type<uchar4>(pk.y));
        w2 = float4(as_type<uchar4>(pk.z));
        w3 = float4(as_type<uchar4>(pk.w));
        const uint gi = ((gs & (gs - 1u)) == 0u) ? (col_base >> ctz(gs)) : (col_base / gs);
        sc = decode_u16_scale(reinterpret_cast<device const ushort*>(s_row)[gi], is_bf16_scales);
        bi = decode_u16_scale(reinterpret_cast<device const ushort*>(b_row)[gi], is_bf16_scales);
    } else if (FMT == 5) {
        const uint2 pk = reinterpret_cast<device const uint2*>(w_row)[col_base >> 4u];
        w0 = float4(v2_decode_fp4_u16(ushort(pk.x)));
        w1 = float4(v2_decode_fp4_u16(ushort(pk.x >> 16u)));
        w2 = float4(v2_decode_fp4_u16(ushort(pk.y)));
        w3 = float4(v2_decode_fp4_u16(ushort(pk.y >> 16u)));
        sc = direct_e8m0_to_f32(s_row[col_base >> 5u]);
    } else if (FMT == 6) {
        const uint2 pk = reinterpret_cast<device const uint2*>(w_row)[col_base >> 4u];
        w0 = float4(v2_decode_fp4_u16(ushort(pk.x)));
        w1 = float4(v2_decode_fp4_u16(ushort(pk.x >> 16u)));
        w2 = float4(v2_decode_fp4_u16(ushort(pk.y)));
        w3 = float4(v2_decode_fp4_u16(ushort(pk.y >> 16u)));
        sc = float(kQuantFp8E4M3[s_row[col_base >> 4u]]);
    } else {
        const uint4 pk = reinterpret_cast<device const uint4*>(w_row)[col_base >> 4u];
        w0 = float4(v2_decode_fp8_u32(pk.x));
        w1 = float4(v2_decode_fp8_u32(pk.y));
        w2 = float4(v2_decode_fp8_u32(pk.z));
        w3 = float4(v2_decode_fp8_u32(pk.w));
        const uint gi = ((gs & (gs - 1u)) == 0u) ? (col_base >> ctz(gs)) : (col_base / gs);
        sc = (scale_is_ue8m0 != 0u)
            ? direct_e8m0_to_f32(s_row[gi])
            : reinterpret_cast<device const float*>(s_row)[gi];
    }
}

// ===========================================================================
// 1. 4-ROW-PER-SIMD, 16-ELEM/LANE (512 COLS/ITER) COALESCED GEMV (v2_q512_*)
//    - Exact 256B (4-bit) / 512B (8-bit) / 1024B (16-bit) warp coalescing
//    - Zero duplicate scale loads; full FP32 dot across M=1..4 (no FP16 overflow)
//    - Optional fused residual add (o_proj/down_proj) or inline RMSNorm
// ===========================================================================

template <int FMT>
inline void v2_q512_impl(
    device const uchar*             A,
    device const uchar*             W,
    device const uchar*             S,
    device const uchar*             B,
    device uchar*                   C,
    device const uchar*             aux,
    constant DirectV2LinearParams&  p,
    uint2 tgid, uint sgid, uint nsgs, uint lane
) {
    const uint row0 = (tgid.x * nsgs + sgid) * 4u;
    const uint m0 = tgid.y * QUANT_M_TILE;
    if (v2_stopped(p.stop_addr) || row0 >= p.n || m0 >= p.m) return;

    const uint K = p.k;
    const uint gs = max(1u, p.group_size);
    const ulong w_stride = v2_w_row_stride<FMT>(K);
    const ulong s_stride = v2_s_row_stride<FMT>(K, gs, p.scale_is_ue8m0);
    const uint n_last = p.n - 1u;
    const uint r1_off = (row0 + 1u <= n_last) ? 1u : 0u;
    const uint r2_off = (row0 + 2u <= n_last) ? 2u : 0u;
    const uint r3_off = (row0 + 3u <= n_last) ? 3u : 0u;
    device const uchar* W0 = W + ulong(row0) * w_stride;
    device const uchar* S0 = S + ulong(row0) * s_stride;
    device const uchar* B0 = B + ulong(row0) * s_stride;
    device const float4* gamma4 = (p.has_inline_norm != 0u)
        ? reinterpret_cast<device const float4*>(aux) : nullptr;
    const float post_t = (FMT == 6) ? p.tensor_scale : 1.0f;

    if (QUANT_M_TILE == 1u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float sq0 = 0.0f;
        const ulong row_a_base = ulong(m0) * K;
        if (FMT == 3) {
            // Register-lean Affine4 path: hoisted gs_shift (0 runtime div), 4-row upfront
            // uint2 DRAM prefetch (4x MLP), in-place x pre-scaling (saves 16 regs), and
            // zero-shift MLX v2_qdot16_u4!
            const uint gs_shift = ctz(gs);
            const bool gs_pow2 = ((gs & (gs - 1u)) == 0u);
            const bool bf16_s = (p.is_bf16_scales != 0u);
            const ulong w_s1 = ulong(r1_off) * (w_stride >> 3u);
            const ulong w_s2 = ulong(r2_off) * (w_stride >> 3u);
            const ulong w_s3 = ulong(r3_off) * (w_stride >> 3u);
            const ulong s_s1 = ulong(r1_off) * (s_stride >> 1u);
            const ulong s_s2 = ulong(r2_off) * (s_stride >> 1u);
            const ulong s_s3 = ulong(r3_off) * (s_stride >> 1u);
            device const uint2* w0 = reinterpret_cast<device const uint2*>(W0);
            device const ushort* s0 = reinterpret_cast<device const ushort*>(S0);
            device const ushort* b0 = reinterpret_cast<device const ushort*>(B0);
            const float4 pscale = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
            for (uint col = 0u; col < K; col += 512u) {
                const uint k_off = col + lane * 16u;
                if (k_off < K) {
                    const uint wi = k_off >> 4u;
                    const uint gi = gs_pow2 ? (k_off >> gs_shift) : (k_off / gs);
                    // Issue all 4 weight loads concurrently before ALU.
                    const uint2 p0 = w0[wi];
                    const uint2 p1 = w0[w_s1 + wi];
                    const uint2 p2 = w0[w_s2 + wi];
                    const uint2 p3 = w0[w_s3 + wi];
                    const ulong ao = row_a_base + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        const uint g4 = k_off >> 2u;
                        sq0 += dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(xd, xd);
                        xa *= gamma4[g4 + 0u];
                        xb *= gamma4[g4 + 1u];
                        xc *= gamma4[g4 + 2u];
                        xd *= gamma4[g4 + 3u];
                    }
                    const float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                                   + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
                    xa *= pscale; xb *= pscale; xc *= pscale; xd *= pscale;
                    const float sc0 = bf16_s ? direct_bf16_to_f32(s0[gi])        : float(as_type<half>(s0[gi]));
                    const float bi0 = bf16_s ? direct_bf16_to_f32(b0[gi])        : float(as_type<half>(b0[gi]));
                    a0 = fma(v2_qdot16_u4(p0, xa, xb, xc, xd), sc0, fma(sx, bi0, a0));
                    const float sc1 = bf16_s ? direct_bf16_to_f32(s0[s_s1 + gi]) : float(as_type<half>(s0[s_s1 + gi]));
                    const float bi1 = bf16_s ? direct_bf16_to_f32(b0[s_s1 + gi]) : float(as_type<half>(b0[s_s1 + gi]));
                    a1 = fma(v2_qdot16_u4(p1, xa, xb, xc, xd), sc1, fma(sx, bi1, a1));
                    const float sc2 = bf16_s ? direct_bf16_to_f32(s0[s_s2 + gi]) : float(as_type<half>(s0[s_s2 + gi]));
                    const float bi2 = bf16_s ? direct_bf16_to_f32(b0[s_s2 + gi]) : float(as_type<half>(b0[s_s2 + gi]));
                    a2 = fma(v2_qdot16_u4(p2, xa, xb, xc, xd), sc2, fma(sx, bi2, a2));
                    const float sc3 = bf16_s ? direct_bf16_to_f32(s0[s_s3 + gi]) : float(as_type<half>(s0[s_s3 + gi]));
                    const float bi3 = bf16_s ? direct_bf16_to_f32(b0[s_s3 + gi]) : float(as_type<half>(b0[s_s3 + gi]));
                    a3 = fma(v2_qdot16_u4(p3, xa, xb, xc, xd), sc3, fma(sx, bi3, a3));
                }
            }
        } else {
            for (uint col = 0u; col < K; col += 512u) {
                const uint k_off = col + lane * 16u;
                if (k_off < K) {
                    const ulong ao = row_a_base + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        const uint g4 = k_off >> 2u;
                        sq0 += dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(xd, xd);
                        xa *= gamma4[g4 + 0u];
                        xb *= gamma4[g4 + 1u];
                        xc *= gamma4[g4 + 2u];
                        xd *= gamma4[g4 + 3u];
                    }
                    float sx = 0.0f;
                    if (FMT == 4) {
                        sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                           + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
                    }
                    const uint roffs[4] = {0u, r1_off, r2_off, r3_off};
                    float4 wa, wb, wc, wd;
                    float sc, bi;
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        const ulong ro = ulong(roffs[r]);
                        v2_unpack16_f32<FMT>(
                            W0 + ro * w_stride, S0 + ro * s_stride, B0 + ro * s_stride,
                            k_off, gs, p.is_bf16_scales, p.scale_is_ue8m0, wa, wb, wc, wd, sc, bi);
                        const float d = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
                        float term;
                        if (FMT == 4) term = fma(d, sc, sx * bi);
                        else if (FMT == 5 || FMT == 6 || FMT == 7) term = d * sc;
                        else term = d;
                        if (r == 0u) a0 += term;
                        else if (r == 1u) a1 += term;
                        else if (r == 2u) a2 += term;
                        else a3 += term;
                    }
                }
            }
        }
        float scale_row = post_t;
        if (p.has_inline_norm != 0u) {
            scale_row *= rsqrt(simd_sum(sq0) / float(K) + p.norm_eps);
        }
        const float y0 = simd_sum(a0) * scale_row;
        const float y1 = simd_sum(a1) * scale_row;
        const float y2 = simd_sum(a2) * scale_row;
        const float y3 = simd_sum(a3) * scale_row;
        if (lane == 0u) {
            const ulong base = ulong(m0) * p.n + row0;
            const float ys[4] = {y0, y1, y2, y3};
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                if (row0 + r < p.n) {
                    float val = ys[r];
                    if (p.add_residual != 0u) {
                        val += v2_read_res(aux, base + r, p.out_f16);
                    }
                    v2_store_y(C, base + r, val, p.out_f16);
                }
            }
        }
        return;
    }

    float acc[4][4];
    float sq[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < QUANT_M_TILE; ++i) {
        acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f;
        sq[i] = 0.0f;
    }

    for (uint col = 0u; col < K; col += 512u) {
        const uint k_off = col + lane * 16u;
        if (k_off < K) {
            float4 ga = float4(1.0f), gb = float4(1.0f), gc = float4(1.0f), gd = float4(1.0f);
            if (p.has_inline_norm != 0u) {
                const uint g4 = k_off >> 2u;
                ga = gamma4[g4 + 0u]; gb = gamma4[g4 + 1u];
                gc = gamma4[g4 + 2u]; gd = gamma4[g4 + 3u];
            }
            float sx[4];
            if (p.has_inline_norm != 0u || FMT == 3 || FMT == 4) {
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < QUANT_M_TILE; ++i) {
                    const uint mr = min(m0 + i, p.m - 1u);
                    const ulong ao = ulong(mr) * K + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        sq[i] += dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(xd, xd);
                        xa *= ga; xb *= gb; xc *= gc; xd *= gd;
                    }
                    sx[i] = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                          + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
                }
            }
            const uint roffs[4] = {0u, r1_off, r2_off, r3_off};
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const ulong ro = ulong(roffs[r]);
                float4 wa, wb, wc, wd;
                float sc, bi;
                v2_unpack16_f32<FMT>(
                    W0 + ro * w_stride, S0 + ro * s_stride, B0 + ro * s_stride,
                    k_off, gs, p.is_bf16_scales, p.scale_is_ue8m0, wa, wb, wc, wd, sc, bi);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < QUANT_M_TILE; ++i) {
                    const uint mr = min(m0 + i, p.m - 1u);
                    const ulong ao = ulong(mr) * K + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        xa *= ga; xb *= gb; xc *= gc; xd *= gd;
                    }
                    const float d = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
                    if (FMT == 3 || FMT == 4) {
                        acc[i][r] = fma(d, sc, fma(sx[i], bi, acc[i][r]));
                    } else if (FMT == 5 || FMT == 6 || FMT == 7) {
                        acc[i][r] = fma(d, sc, acc[i][r]);
                    } else {
                        acc[i][r] += d;
                    }
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < QUANT_M_TILE; ++i) {
        float scale_row = post_t;
        if (p.has_inline_norm != 0u) {
            const float tot_sq = simd_sum(sq[i]);
            scale_row *= rsqrt(tot_sq / float(K) + p.norm_eps);
        }
        const float y0 = simd_sum(acc[i][0]) * scale_row;
        const float y1 = simd_sum(acc[i][1]) * scale_row;
        const float y2 = simd_sum(acc[i][2]) * scale_row;
        const float y3 = simd_sum(acc[i][3]) * scale_row;
        if (lane == 0u && m0 + i < p.m) {
            const ulong base = ulong(m0 + i) * p.n + row0;
            const float ys[4] = {y0, y1, y2, y3};
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                if (row0 + r < p.n) {
                    float val = ys[r];
                    if (p.add_residual != 0u) {
                        val += v2_read_res(aux, base + r, p.out_f16);
                    }
                    v2_store_y(C, base + r, val, p.out_f16);
                }
            }
        }
    }
}

#define DEF_V2_Q512(NAME, FMT) \
kernel void NAME( \
    device const uchar*             A   [[buffer(0)]], \
    device const uchar*             W   [[buffer(1)]], \
    device const uchar*             S   [[buffer(2)]], \
    device const uchar*             B   [[buffer(3)]], \
    device uchar*                   C   [[buffer(4)]], \
    device const uchar*             aux [[buffer(5)]], \
    constant DirectV2LinearParams&  p   [[buffer(6)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint  sgid [[simdgroup_index_in_threadgroup]], \
    uint  nsgs [[simdgroups_per_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]] \
) { \
    v2_q512_impl<FMT>(A, W, S, B, C, aux, p, tgid, sgid, nsgs, lane); \
}

DEF_V2_Q512(v2_q512_f32,      0)
DEF_V2_Q512(v2_q512_f16,      1)
DEF_V2_Q512(v2_q512_bf16,     2)
DEF_V2_Q512(v2_q512_affine4,  3)
DEF_V2_Q512(v2_q512_affine8,  4)
DEF_V2_Q512(v2_q512_mxfp4,    5)
DEF_V2_Q512(v2_q512_nvfp4,    6)
DEF_V2_Q512(v2_q512_fp8_e4m3, 7)

// ===========================================================================
// 2. 4-SIMD-PER-ROW PARALLEL K-REDUCTION GEMV (v2_k4_*) FOR NARROW MATRICES
//    (e.g., MoE router N <= 512, K >= 512: 4x core saturation, 0 Split-K writes)
// ===========================================================================

template <int FMT>
inline void v2_k4_impl(
    device const uchar*             A,
    device const uchar*             W,
    device const uchar*             S,
    device const uchar*             B,
    device uchar*                   C,
    device const uchar*             aux,
    constant DirectV2LinearParams&  p,
    uint2 tgid, uint sgid, uint lane,
    threadgroup float (*part)[4],
    threadgroup float (*part_sq)[4]
) {
    const uint row = tgid.x;
    const uint m0 = tgid.y * QUANT_M_TILE;
    if (v2_stopped(p.stop_addr) || row >= p.n || m0 >= p.m) return;

    const uint K = p.k;
    const uint gs = max(1u, p.group_size);
    const uint chunks16 = K >> 4u;
    const uint per_sg = (chunks16 + 3u) >> 2u;
    const uint c_start = sgid * per_sg;
    const uint c_end = min(chunks16, c_start + per_sg);

    const ulong w_stride = v2_w_row_stride<FMT>(K);
    const ulong s_stride = v2_s_row_stride<FMT>(K, gs, p.scale_is_ue8m0);
    device const uchar* w_row = W + ulong(row) * w_stride;
    device const uchar* s_row = S + ulong(row) * s_stride;
    device const uchar* b_row = B + ulong(row) * s_stride;
    device const float4* gamma4 = (p.has_inline_norm != 0u)
        ? reinterpret_cast<device const float4*>(aux) : nullptr;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (FMT == 3 && QUANT_M_TILE == 1u) {
        const uint gs_shift = ctz(gs);
        const bool gs_pow2 = ((gs & (gs - 1u)) == 0u);
        const bool bf16_s = (p.is_bf16_scales != 0u);
        device const uint2* w2 = reinterpret_cast<device const uint2*>(w_row);
        device const ushort* s16 = reinterpret_cast<device const ushort*>(s_row);
        device const ushort* b16 = reinterpret_cast<device const ushort*>(b_row);
        const float4 pscale = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
        const ulong row_a_base = ulong(m0) * K;
        float a0 = 0.0f;
        float s0 = 0.0f;
        for (uint ci = c_start + lane; ci < c_end; ci += 32u) {
            const uint k_off = ci * 16u;
            const uint gi = gs_pow2 ? (k_off >> gs_shift) : (k_off / gs);
            const uint2 pk = w2[ci];
            const ulong ao = row_a_base + k_off;
            float4 xa = v2_load_x_f4(A, ao + 0u);
            float4 xb = v2_load_x_f4(A, ao + 4u);
            float4 xc = v2_load_x_f4(A, ao + 8u);
            float4 xd = v2_load_x_f4(A, ao + 12u);
            if (p.has_inline_norm != 0u) {
                const uint g4 = k_off >> 2u;
                s0 += dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(xd, xd);
                xa *= gamma4[g4 + 0u];
                xb *= gamma4[g4 + 1u];
                xc *= gamma4[g4 + 2u];
                xd *= gamma4[g4 + 3u];
            }
            const float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                           + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
            xa *= pscale; xb *= pscale; xc *= pscale; xd *= pscale;
            const float sc = bf16_s ? direct_bf16_to_f32(s16[gi]) : float(as_type<half>(s16[gi]));
            const float bi = bf16_s ? direct_bf16_to_f32(b16[gi]) : float(as_type<half>(b16[gi]));
            a0 = fma(v2_qdot16_u4(pk, xa, xb, xc, xd), sc, fma(sx, bi, a0));
        }
        acc[0] = a0;
        sq[0] = s0;
    } else {
        for (uint ci = c_start + lane; ci < c_end; ci += 32u) {
            const uint k_off = ci * 16u;
            float4 wa, wb, wc, wd;
            float sc, bi;
            v2_unpack16_f32<FMT>(w_row, s_row, b_row, k_off, gs, p.is_bf16_scales, p.scale_is_ue8m0, wa, wb, wc, wd, sc, bi);
            float4 ga = float4(1.0f), gb = float4(1.0f), gc = float4(1.0f), gd = float4(1.0f);
            if (p.has_inline_norm != 0u) {
                const uint g4 = k_off >> 2u;
                ga = gamma4[g4 + 0u]; gb = gamma4[g4 + 1u];
                gc = gamma4[g4 + 2u]; gd = gamma4[g4 + 3u];
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < QUANT_M_TILE; ++i) {
                const uint mr = min(m0 + i, p.m - 1u);
                const ulong ao = ulong(mr) * K + k_off;
                float4 xa = v2_load_x_f4(A, ao + 0u);
                float4 xb = v2_load_x_f4(A, ao + 4u);
                float4 xc = v2_load_x_f4(A, ao + 8u);
                float4 xd = v2_load_x_f4(A, ao + 12u);
                if (p.has_inline_norm != 0u) {
                    sq[i] += dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(xd, xd);
                    xa *= ga; xb *= gb; xc *= gc; xd *= gd;
                }
                const float d = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
                if (FMT == 3 || FMT == 4) {
                    const float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                                   + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
                    acc[i] = fma(d, sc, fma(sx, bi, acc[i]));
                } else if (FMT == 5 || FMT == 6 || FMT == 7) {
                    acc[i] = fma(d, sc, acc[i]);
                } else {
                    acc[i] += d;
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < QUANT_M_TILE; ++i) {
        const float va = simd_sum(acc[i]);
        const float vs = (p.has_inline_norm != 0u) ? simd_sum(sq[i]) : 0.0f;
        if (lane == 0u) {
            part[sgid][i] = va;
            part_sq[sgid][i] = vs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u && lane < QUANT_M_TILE && m0 + lane < p.m) {
        float tot = (part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane]);
        if (FMT == 6) tot *= p.tensor_scale;
        if (p.has_inline_norm != 0u) {
            const float tot_sq = (part_sq[0][lane] + part_sq[1][lane]) + (part_sq[2][lane] + part_sq[3][lane]);
            tot *= rsqrt(tot_sq / float(K) + p.norm_eps);
        }
        const ulong out_idx = ulong(m0 + lane) * p.n + row;
        if (p.add_residual != 0u) {
            tot += v2_read_res(aux, out_idx, p.out_f16);
        }
        v2_store_y(C, out_idx, tot, p.out_f16);
    }
}

#define DEF_V2_K4(NAME, FMT) \
kernel void NAME( \
    device const uchar*             A   [[buffer(0)]], \
    device const uchar*             W   [[buffer(1)]], \
    device const uchar*             S   [[buffer(2)]], \
    device const uchar*             B   [[buffer(3)]], \
    device uchar*                   C   [[buffer(4)]], \
    device const uchar*             aux [[buffer(5)]], \
    constant DirectV2LinearParams&  p   [[buffer(6)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint  sgid [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float part[4][4]; \
    threadgroup float part_sq[4][4]; \
    v2_k4_impl<FMT>(A, W, S, B, C, aux, p, tgid, sgid, lane, part, part_sq); \
}

DEF_V2_K4(v2_k4_f32,      0)
DEF_V2_K4(v2_k4_f16,      1)
DEF_V2_K4(v2_k4_bf16,     2)
DEF_V2_K4(v2_k4_affine4,  3)
DEF_V2_K4(v2_k4_affine8,  4)
DEF_V2_K4(v2_k4_mxfp4,    5)
DEF_V2_K4(v2_k4_nvfp4,    6)
DEF_V2_K4(v2_k4_fp8_e4m3, 7)

// ===========================================================================
// 3. FUSED 3-TARGET MULTI-PROJECTION SIMT GEMV (Q + K + V IN ONE DISPATCH!)
//    Shares X in registers/L1 + optional inline RMSNorm via dot linearity.
// ===========================================================================

template <int FMT>
inline void v2_multi3_exec(
    device const uchar*           A,
    device const uchar*           W,
    device const uchar*           S,
    device const uchar*           B,
    device uchar*                 ct,
    device const float*           gamma,
    constant DirectMulti3Params&  p,
    uint local_row, uint n_tgt, uint m0, uint lane
) {
    const uint K = p.k;
    const uint gs = max(1u, p.group_size);
    const ulong w_stride = v2_w_row_stride<FMT>(K);
    const ulong s_stride = v2_s_row_stride<FMT>(K, gs, p.scale_is_ue8m0);
    const uint n_last = n_tgt - 1u;
    const uint r1_off = (local_row + 1u <= n_last) ? 1u : 0u;
    const uint r2_off = (local_row + 2u <= n_last) ? 2u : 0u;
    const uint r3_off = (local_row + 3u <= n_last) ? 3u : 0u;
    device const uchar* Wb = W + ulong(local_row) * w_stride;
    device const uchar* Sb = S + ulong(local_row) * s_stride;
    device const uchar* Bb = B + ulong(local_row) * s_stride;
    device const float4* gamma4 = (p.has_inline_norm != 0u)
        ? reinterpret_cast<device const float4*>(gamma) : nullptr;

    if (QUANT_M_TILE == 1u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float sq0 = 0.0f;
        const ulong row_a_base = ulong(m0) * K;
        if (FMT == 3) {
            const uint gs_shift = ctz(gs);
            const bool gs_pow2 = ((gs & (gs - 1u)) == 0u);
            const bool bf16_s = (p.is_bf16_scales != 0u);
            const ulong w_s1 = ulong(r1_off) * (w_stride >> 3u);
            const ulong w_s2 = ulong(r2_off) * (w_stride >> 3u);
            const ulong w_s3 = ulong(r3_off) * (w_stride >> 3u);
            const ulong s_s1 = ulong(r1_off) * (s_stride >> 1u);
            const ulong s_s2 = ulong(r2_off) * (s_stride >> 1u);
            const ulong s_s3 = ulong(r3_off) * (s_stride >> 1u);
            device const uint2* w0 = reinterpret_cast<device const uint2*>(Wb);
            device const ushort* s0 = reinterpret_cast<device const ushort*>(Sb);
            device const ushort* b0 = reinterpret_cast<device const ushort*>(Bb);
            const float4 pscale = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
            for (uint col = 0u; col < K; col += 512u) {
                const uint k_off = col + lane * 16u;
                if (k_off < K) {
                    const uint wi = k_off >> 4u;
                    const uint gi = gs_pow2 ? (k_off >> gs_shift) : (k_off / gs);
                    const uint2 p0 = w0[wi];
                    const uint2 p1 = w0[w_s1 + wi];
                    const uint2 p2 = w0[w_s2 + wi];
                    const uint2 p3 = w0[w_s3 + wi];
                    const ulong ao = row_a_base + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        const uint g4 = k_off >> 2u;
                        sq0 += dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(xd, xd);
                        xa *= gamma4[g4 + 0u];
                        xb *= gamma4[g4 + 1u];
                        xc *= gamma4[g4 + 2u];
                        xd *= gamma4[g4 + 3u];
                    }
                    const float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                                   + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
                    xa *= pscale; xb *= pscale; xc *= pscale; xd *= pscale;
                    const float sc0 = bf16_s ? direct_bf16_to_f32(s0[gi])        : float(as_type<half>(s0[gi]));
                    const float bi0 = bf16_s ? direct_bf16_to_f32(b0[gi])        : float(as_type<half>(b0[gi]));
                    a0 = fma(v2_qdot16_u4(p0, xa, xb, xc, xd), sc0, fma(sx, bi0, a0));
                    const float sc1 = bf16_s ? direct_bf16_to_f32(s0[s_s1 + gi]) : float(as_type<half>(s0[s_s1 + gi]));
                    const float bi1 = bf16_s ? direct_bf16_to_f32(b0[s_s1 + gi]) : float(as_type<half>(b0[s_s1 + gi]));
                    a1 = fma(v2_qdot16_u4(p1, xa, xb, xc, xd), sc1, fma(sx, bi1, a1));
                    const float sc2 = bf16_s ? direct_bf16_to_f32(s0[s_s2 + gi]) : float(as_type<half>(s0[s_s2 + gi]));
                    const float bi2 = bf16_s ? direct_bf16_to_f32(b0[s_s2 + gi]) : float(as_type<half>(b0[s_s2 + gi]));
                    a2 = fma(v2_qdot16_u4(p2, xa, xb, xc, xd), sc2, fma(sx, bi2, a2));
                    const float sc3 = bf16_s ? direct_bf16_to_f32(s0[s_s3 + gi]) : float(as_type<half>(s0[s_s3 + gi]));
                    const float bi3 = bf16_s ? direct_bf16_to_f32(b0[s_s3 + gi]) : float(as_type<half>(b0[s_s3 + gi]));
                    a3 = fma(v2_qdot16_u4(p3, xa, xb, xc, xd), sc3, fma(sx, bi3, a3));
                }
            }
        } else {
            for (uint col = 0u; col < K; col += 512u) {
                const uint k_off = col + lane * 16u;
                if (k_off < K) {
                    const ulong ao = row_a_base + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        const uint g4 = k_off >> 2u;
                        sq0 += dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(xd, xd);
                        xa *= gamma4[g4 + 0u];
                        xb *= gamma4[g4 + 1u];
                        xc *= gamma4[g4 + 2u];
                        xd *= gamma4[g4 + 3u];
                    }
                    float sx = 0.0f;
                    if (FMT == 4) {
                        sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                           + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
                    }
                    const uint roffs[4] = {0u, r1_off, r2_off, r3_off};
                    float4 wa, wb, wc, wd;
                    float sc, bi;
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        const ulong ro = ulong(roffs[r]);
                        v2_unpack16_f32<FMT>(
                            Wb + ro * w_stride, Sb + ro * s_stride, Bb + ro * s_stride,
                            k_off, gs, p.is_bf16_scales, p.scale_is_ue8m0, wa, wb, wc, wd, sc, bi);
                        const float d = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
                        float term;
                        if (FMT == 4) term = fma(d, sc, sx * bi);
                        else if (FMT == 5 || FMT == 6 || FMT == 7) term = d * sc;
                        else term = d;
                        if (r == 0u) a0 += term;
                        else if (r == 1u) a1 += term;
                        else if (r == 2u) a2 += term;
                        else a3 += term;
                    }
                }
            }
        }
        float scale_row = 1.0f;
        if (p.has_inline_norm != 0u) {
            scale_row = rsqrt(simd_sum(sq0) / float(K) + p.norm_eps);
        }
        const float ys[4] = {
            simd_sum(a0) * scale_row,
            simd_sum(a1) * scale_row,
            simd_sum(a2) * scale_row,
            simd_sum(a3) * scale_row
        };
        if (lane == 0u) {
            const ulong base = ulong(m0) * n_tgt + local_row;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                if (local_row + r < n_tgt) {
                    v2_store_y(ct, base + r, ys[r], p.out_f16);
                }
            }
        }
        return;
    }

    float acc[4][4];
    float sq[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < QUANT_M_TILE; ++i) {
        acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f;
        sq[i] = 0.0f;
    }

    for (uint col = 0u; col < K; col += 512u) {
        const uint k_off = col + lane * 16u;
        if (k_off < K) {
            float4 ga = float4(1.0f), gb = float4(1.0f), gc = float4(1.0f), gd = float4(1.0f);
            if (p.has_inline_norm != 0u) {
                const uint g4 = k_off >> 2u;
                ga = gamma4[g4 + 0u]; gb = gamma4[g4 + 1u];
                gc = gamma4[g4 + 2u]; gd = gamma4[g4 + 3u];
            }
            float sx[4];
            if (p.has_inline_norm != 0u || FMT == 3 || FMT == 4) {
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < QUANT_M_TILE; ++i) {
                    const uint mr = min(m0 + i, p.m - 1u);
                    const ulong ao = ulong(mr) * K + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        sq[i] += dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(xd, xd);
                        xa *= ga; xb *= gb; xc *= gc; xd *= gd;
                    }
                    sx[i] = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                          + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
                }
            }
            const uint roffs[4] = {0u, r1_off, r2_off, r3_off};
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const ulong ro = ulong(roffs[r]);
                float4 wa, wb, wc, wd;
                float sc, bi;
                v2_unpack16_f32<FMT>(
                    Wb + ro * w_stride, Sb + ro * s_stride, Bb + ro * s_stride,
                    k_off, gs, p.is_bf16_scales, p.scale_is_ue8m0, wa, wb, wc, wd, sc, bi);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < QUANT_M_TILE; ++i) {
                    const uint mr = min(m0 + i, p.m - 1u);
                    const ulong ao = ulong(mr) * K + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        xa *= ga; xb *= gb; xc *= gc; xd *= gd;
                    }
                    const float d = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
                    if (FMT == 3 || FMT == 4) {
                        acc[i][r] = fma(d, sc, fma(sx[i], bi, acc[i][r]));
                    } else if (FMT == 5 || FMT == 6 || FMT == 7) {
                        acc[i][r] = fma(d, sc, acc[i][r]);
                    } else {
                        acc[i][r] += d;
                    }
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < QUANT_M_TILE; ++i) {
        float scale_row = 1.0f;
        if (p.has_inline_norm != 0u) {
            const float tot_sq = simd_sum(sq[i]);
            scale_row = rsqrt(tot_sq / float(K) + p.norm_eps);
        }
        const float ys[4] = {
            simd_sum(acc[i][0]) * scale_row,
            simd_sum(acc[i][1]) * scale_row,
            simd_sum(acc[i][2]) * scale_row,
            simd_sum(acc[i][3]) * scale_row
        };
        if (lane == 0u && m0 + i < p.m) {
            const ulong base = ulong(m0 + i) * n_tgt + local_row;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                if (local_row + r < n_tgt) {
                    v2_store_y(ct, base + r, ys[r], p.out_f16);
                }
            }
        }
    }
}

template <int FMT>
inline void v2_multi3_impl(
    device const uchar*           A,
    device const uchar*           W0, device const uchar* S0, device const uchar* B0,
    device const uchar*           W1, device const uchar* S1, device const uchar* B1,
    device const uchar*           W2, device const uchar* S2, device const uchar* B2,
    device uchar*                 Y_base,
    device const float*           gamma,
    constant DirectMulti3Params&  p,
    uint2 tgid, uint sgid, uint nsgs, uint lane
) {
    if (v2_stopped(p.stop_addr)) return;
    const uint n0_p = (p.n0 + 3u) & ~3u;
    const uint n1_p = (p.n1 + 3u) & ~3u;
    const uint n2_p = (p.n2 + 3u) & ~3u;
    const uint g_row = (tgid.x * nsgs + sgid) * 4u;
    const uint m0 = tgid.y * QUANT_M_TILE;
    if (g_row >= n0_p + n1_p + n2_p || m0 >= p.m) return;

    if (g_row < n0_p) {
        if (g_row < p.n0) {
            v2_multi3_exec<FMT>(A, W0, S0, B0, Y_base + p.y0_byte_off, gamma, p, g_row, p.n0, m0, lane);
        }
    } else if (g_row < n0_p + n1_p) {
        const uint lr = g_row - n0_p;
        if (lr < p.n1) {
            v2_multi3_exec<FMT>(A, W1, S1, B1, Y_base + p.y1_byte_off, gamma, p, lr, p.n1, m0, lane);
        }
    } else {
        const uint lr = g_row - n0_p - n1_p;
        if (lr < p.n2) {
            v2_multi3_exec<FMT>(A, W2, S2, B2, Y_base + p.y2_byte_off, gamma, p, lr, p.n2, m0, lane);
        }
    }
}

#define DEF_V2_MULTI3(NAME, FMT) \
kernel void NAME( \
    device const uchar*           A      [[buffer(0)]], \
    device const uchar*           W0     [[buffer(1)]], \
    device const uchar*           S0     [[buffer(2)]], \
    device const uchar*           B0     [[buffer(3)]], \
    device const uchar*           W1     [[buffer(4)]], \
    device const uchar*           S1     [[buffer(5)]], \
    device const uchar*           B1     [[buffer(6)]], \
    device const uchar*           W2     [[buffer(7)]], \
    device const uchar*           S2     [[buffer(8)]], \
    device const uchar*           B2     [[buffer(9)]], \
    device uchar*                 Y_base [[buffer(10)]], \
    device const float*           gamma  [[buffer(11)]], \
    constant DirectMulti3Params&  p      [[buffer(12)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint  sgid [[simdgroup_index_in_threadgroup]], \
    uint  nsgs [[simdgroups_per_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]] \
) { \
    v2_multi3_impl<FMT>(A, W0, S0, B0, W1, S1, B1, W2, S2, B2, Y_base, gamma, p, tgid, sgid, nsgs, lane); \
}

DEF_V2_MULTI3(v2_multi3_f32,      0)
DEF_V2_MULTI3(v2_multi3_f16,      1)
DEF_V2_MULTI3(v2_multi3_bf16,     2)
DEF_V2_MULTI3(v2_multi3_affine4,  3)
DEF_V2_MULTI3(v2_multi3_affine8,  4)
DEF_V2_MULTI3(v2_multi3_mxfp4,    5)
DEF_V2_MULTI3(v2_multi3_nvfp4,    6)
DEF_V2_MULTI3(v2_multi3_fp8_e4m3, 7)

// ===========================================================================
// 4. FUSED GATE + UP + SwiGLU / GeGLU SIMT GEMV (M = 1..4) + INLINE RMSNORM
//    2 output rows per simdgroup (4 weight rows total per X load!).
// ===========================================================================

template <int FMT>
inline void v2_swiglu_simt_impl(
    device const uchar*             A,
    device const uchar*             WG, device const uchar* SG, device const uchar* BG,
    device const uchar*             WU, device const uchar* SU, device const uchar* BU,
    device uchar*                   Y,
    device const float*             gamma,
    constant DirectV2LinearParams&  p,
    uint2 tgid, uint sgid, uint nsgs, uint lane
) {
    const uint row0 = (tgid.x * nsgs + sgid) * 2u;
    const uint m0 = tgid.y * QUANT_M_TILE;
    if (v2_stopped(p.stop_addr) || row0 >= p.n || m0 >= p.m) return;

    const uint K = p.k;
    const uint gs = max(1u, p.group_size);
    const ulong w_stride = v2_w_row_stride<FMT>(K);
    const ulong s_stride = v2_s_row_stride<FMT>(K, gs, p.scale_is_ue8m0);
    const bool has_r1 = (row0 + 1u < p.n);
    const ulong r1_w = has_r1 ? w_stride : 0ul;
    const ulong r1_s = has_r1 ? s_stride : 0ul;

    device const uchar* wg0 = WG + ulong(row0) * w_stride;
    device const uchar* sg0 = SG + ulong(row0) * s_stride;
    device const uchar* bg0 = BG + ulong(row0) * s_stride;
    device const uchar* wu0 = WU + ulong(row0) * w_stride;
    device const uchar* su0 = SU + ulong(row0) * s_stride;
    device const uchar* bu0 = BU + ulong(row0) * s_stride;
    device const float4* gamma4 = (p.has_inline_norm != 0u)
        ? reinterpret_cast<device const float4*>(gamma) : nullptr;
    const float g_t = (FMT == 6) ? p.tensor_scale : 1.0f;
    const float u_t = (FMT == 6) ? p.tensor_scale_b : 1.0f;

    if (QUANT_M_TILE == 1u) {
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, sq0 = 0.0f;
        const ulong row_a_base = ulong(m0) * K;
        if (FMT == 3) {
            const uint gs_shift = ctz(gs);
            const bool gs_pow2 = ((gs & (gs - 1u)) == 0u);
            const bool bf16_s = (p.is_bf16_scales != 0u);
            const ulong w_s1 = r1_w >> 3u;
            const ulong s_s1 = r1_s >> 1u;
            device const uint2* w_g0 = reinterpret_cast<device const uint2*>(wg0);
            device const uint2* w_u0 = reinterpret_cast<device const uint2*>(wu0);
            device const ushort* s_g0 = reinterpret_cast<device const ushort*>(sg0);
            device const ushort* s_u0 = reinterpret_cast<device const ushort*>(su0);
            device const ushort* b_g0 = reinterpret_cast<device const ushort*>(bg0);
            device const ushort* b_u0 = reinterpret_cast<device const ushort*>(bu0);
            const float4 pscale = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
            for (uint col = 0u; col < K; col += 512u) {
                const uint k_off = col + lane * 16u;
                if (k_off < K) {
                    const uint wi = k_off >> 4u;
                    const uint gi = gs_pow2 ? (k_off >> gs_shift) : (k_off / gs);
                    const uint2 pg0 = w_g0[wi];
                    const uint2 pu0 = w_u0[wi];
                    const uint2 pg1 = w_g0[w_s1 + wi];
                    const uint2 pu1 = w_u0[w_s1 + wi];
                    const ulong ao = row_a_base + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        const uint g4 = k_off >> 2u;
                        sq0 += dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(xd, xd);
                        xa *= gamma4[g4 + 0u];
                        xb *= gamma4[g4 + 1u];
                        xc *= gamma4[g4 + 2u];
                        xd *= gamma4[g4 + 3u];
                    }
                    const float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                                   + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
                    xa *= pscale; xb *= pscale; xc *= pscale; xd *= pscale;
                    const float scg0 = bf16_s ? direct_bf16_to_f32(s_g0[gi])        : float(as_type<half>(s_g0[gi]));
                    const float big0 = bf16_s ? direct_bf16_to_f32(b_g0[gi])        : float(as_type<half>(b_g0[gi]));
                    g0 = fma(v2_qdot16_u4(pg0, xa, xb, xc, xd), scg0, fma(sx, big0, g0));
                    const float scu0 = bf16_s ? direct_bf16_to_f32(s_u0[gi])        : float(as_type<half>(s_u0[gi]));
                    const float biu0 = bf16_s ? direct_bf16_to_f32(b_u0[gi])        : float(as_type<half>(b_u0[gi]));
                    u0 = fma(v2_qdot16_u4(pu0, xa, xb, xc, xd), scu0, fma(sx, biu0, u0));
                    const float scg1 = bf16_s ? direct_bf16_to_f32(s_g0[s_s1 + gi]) : float(as_type<half>(s_g0[s_s1 + gi]));
                    const float big1 = bf16_s ? direct_bf16_to_f32(b_g0[s_s1 + gi]) : float(as_type<half>(b_g0[s_s1 + gi]));
                    g1 = fma(v2_qdot16_u4(pg1, xa, xb, xc, xd), scg1, fma(sx, big1, g1));
                    const float scu1 = bf16_s ? direct_bf16_to_f32(s_u0[s_s1 + gi]) : float(as_type<half>(s_u0[s_s1 + gi]));
                    const float biu1 = bf16_s ? direct_bf16_to_f32(b_u0[s_s1 + gi]) : float(as_type<half>(b_u0[s_s1 + gi]));
                    u1 = fma(v2_qdot16_u4(pu1, xa, xb, xc, xd), scu1, fma(sx, biu1, u1));
                }
            }
        } else {
            for (uint col = 0u; col < K; col += 512u) {
                const uint k_off = col + lane * 16u;
                if (k_off < K) {
                    const ulong ao = row_a_base + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        const uint g4 = k_off >> 2u;
                        sq0 += dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(xd, xd);
                        xa *= gamma4[g4 + 0u];
                        xb *= gamma4[g4 + 1u];
                        xc *= gamma4[g4 + 2u];
                        xd *= gamma4[g4 + 3u];
                    }
                    float sx = 0.0f;
                    if (FMT == 4) {
                        sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                           + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
                    }
                    float4 wa, wb, wc, wd;
                    float sc, bi;
                    // Row 0 Gate + Up
                    v2_unpack16_f32<FMT>(wg0, sg0, bg0, k_off, gs, p.is_bf16_scales, p.scale_is_ue8m0, wa, wb, wc, wd, sc, bi);
                    const float dg0 = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
                    if (FMT == 4) g0 = fma(dg0, sc, fma(sx, bi, g0));
                    else if (FMT == 5 || FMT == 6 || FMT == 7) g0 = fma(dg0, sc, g0);
                    else g0 += dg0;

                    v2_unpack16_f32<FMT>(wu0, su0, bu0, k_off, gs, p.is_bf16_scales, p.scale_is_ue8m0, wa, wb, wc, wd, sc, bi);
                    const float du0 = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
                    if (FMT == 4) u0 = fma(du0, sc, fma(sx, bi, u0));
                    else if (FMT == 5 || FMT == 6 || FMT == 7) u0 = fma(du0, sc, u0);
                    else u0 += du0;

                    // Row 1 Gate + Up
                    v2_unpack16_f32<FMT>(wg0 + r1_w, sg0 + r1_s, bg0 + r1_s, k_off, gs, p.is_bf16_scales, p.scale_is_ue8m0, wa, wb, wc, wd, sc, bi);
                    const float dg1 = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
                    if (FMT == 4) g1 = fma(dg1, sc, fma(sx, bi, g1));
                    else if (FMT == 5 || FMT == 6 || FMT == 7) g1 = fma(dg1, sc, g1);
                    else g1 += dg1;

                    v2_unpack16_f32<FMT>(wu0 + r1_w, su0 + r1_s, bu0 + r1_s, k_off, gs, p.is_bf16_scales, p.scale_is_ue8m0, wa, wb, wc, wd, sc, bi);
                    const float du1 = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
                    if (FMT == 4) u1 = fma(du1, sc, fma(sx, bi, u1));
                    else if (FMT == 5 || FMT == 6 || FMT == 7) u1 = fma(du1, sc, u1);
                    else u1 += du1;
                }
            }
        }
        float inv_rms = 1.0f;
        if (p.has_inline_norm != 0u) {
            inv_rms = rsqrt(simd_sum(sq0) / float(K) + p.norm_eps);
        }
        const float gv0 = simd_sum(g0) * g_t * inv_rms;
        const float uv0 = simd_sum(u0) * u_t * inv_rms;
        const float gv1 = simd_sum(g1) * g_t * inv_rms;
        const float uv1 = simd_sum(u1) * u_t * inv_rms;
        if (lane == 0u) {
            const ulong base = ulong(m0) * p.n + row0;
            v2_store_y(Y, base, v2_apply_glu(gv0, uv0, p.act_limit, p.act_flags), p.out_f16);
            if (has_r1) {
                v2_store_y(Y, base + 1ul, v2_apply_glu(gv1, uv1, p.act_limit, p.act_flags), p.out_f16);
            }
        }
        return;
    }

    float g_acc[4][2];
    float u_acc[4][2];
    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < QUANT_M_TILE; ++i) {
        g_acc[i][0] = 0.0f; g_acc[i][1] = 0.0f;
        u_acc[i][0] = 0.0f; u_acc[i][1] = 0.0f;
    }

    for (uint col = 0u; col < K; col += 512u) {
        const uint k_off = col + lane * 16u;
        if (k_off < K) {
            float4 ga = float4(1.0f), gb = float4(1.0f), gc = float4(1.0f), gd = float4(1.0f);
            if (p.has_inline_norm != 0u) {
                const uint g4 = k_off >> 2u;
                ga = gamma4[g4 + 0u]; gb = gamma4[g4 + 1u];
                gc = gamma4[g4 + 2u]; gd = gamma4[g4 + 3u];
            }
            float sx[4];
            if (p.has_inline_norm != 0u || FMT == 3 || FMT == 4) {
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < QUANT_M_TILE; ++i) {
                    const uint mr = min(m0 + i, p.m - 1u);
                    const ulong ao = ulong(mr) * K + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        sq[i] += dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(xd, xd);
                        xa *= ga; xb *= gb; xc *= gc; xd *= gd;
                    }
                    sx[i] = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                          + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
                }
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const ulong rw = (r == 0u) ? 0ul : r1_w;
                const ulong rs = (r == 0u) ? 0ul : r1_s;
                float4 wga, wgb, wgc, wgd, wua, wub, wuc, wud;
                float scg, big, scu, biu;
                v2_unpack16_f32<FMT>(wg0 + rw, sg0 + rs, bg0 + rs, k_off, gs, p.is_bf16_scales, p.scale_is_ue8m0, wga, wgb, wgc, wgd, scg, big);
                v2_unpack16_f32<FMT>(wu0 + rw, su0 + rs, bu0 + rs, k_off, gs, p.is_bf16_scales, p.scale_is_ue8m0, wua, wub, wuc, wud, scu, biu);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < QUANT_M_TILE; ++i) {
                    const uint mr = min(m0 + i, p.m - 1u);
                    const ulong ao = ulong(mr) * K + k_off;
                    float4 xa = v2_load_x_f4(A, ao + 0u);
                    float4 xb = v2_load_x_f4(A, ao + 4u);
                    float4 xc = v2_load_x_f4(A, ao + 8u);
                    float4 xd = v2_load_x_f4(A, ao + 12u);
                    if (p.has_inline_norm != 0u) {
                        xa *= ga; xb *= gb; xc *= gc; xd *= gd;
                    }
                    const float dg = dot(wga, xa) + dot(wgb, xb) + dot(wgc, xc) + dot(wgd, xd);
                    const float du = dot(wua, xa) + dot(wub, xb) + dot(wuc, xc) + dot(wud, xd);
                    if (FMT == 3 || FMT == 4) {
                        g_acc[i][r] = fma(dg, scg, fma(sx[i], big, g_acc[i][r]));
                        u_acc[i][r] = fma(du, scu, fma(sx[i], biu, u_acc[i][r]));
                    } else if (FMT == 5 || FMT == 6 || FMT == 7) {
                        g_acc[i][r] = fma(dg, scg, g_acc[i][r]);
                        u_acc[i][r] = fma(du, scu, u_acc[i][r]);
                    } else {
                        g_acc[i][r] += dg;
                        u_acc[i][r] += du;
                    }
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < QUANT_M_TILE; ++i) {
        float inv_rms = 1.0f;
        if (p.has_inline_norm != 0u) {
            inv_rms = rsqrt(simd_sum(sq[i]) / float(K) + p.norm_eps);
        }
        const float gv0 = simd_sum(g_acc[i][0]) * g_t * inv_rms;
        const float uv0 = simd_sum(u_acc[i][0]) * u_t * inv_rms;
        const float gv1 = simd_sum(g_acc[i][1]) * g_t * inv_rms;
        const float uv1 = simd_sum(u_acc[i][1]) * u_t * inv_rms;
        if (lane == 0u && m0 + i < p.m) {
            const ulong base = ulong(m0 + i) * p.n + row0;
            v2_store_y(Y, base, v2_apply_glu(gv0, uv0, p.act_limit, p.act_flags), p.out_f16);
            if (has_r1) {
                v2_store_y(Y, base + 1ul, v2_apply_glu(gv1, uv1, p.act_limit, p.act_flags), p.out_f16);
            }
        }
    }
}

#define DEF_V2_SWIGLU_SIMT(NAME, FMT) \
kernel void NAME( \
    device const uchar*             A     [[buffer(0)]], \
    device const uchar*             WG    [[buffer(1)]], \
    device const uchar*             SG    [[buffer(2)]], \
    device const uchar*             BG    [[buffer(3)]], \
    device const uchar*             WU    [[buffer(4)]], \
    device const uchar*             SU    [[buffer(5)]], \
    device const uchar*             BU    [[buffer(6)]], \
    device uchar*                   Y     [[buffer(7)]], \
    device const float*             gamma [[buffer(8)]], \
    constant DirectV2LinearParams&  p     [[buffer(9)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint  sgid [[simdgroup_index_in_threadgroup]], \
    uint  nsgs [[simdgroups_per_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]] \
) { \
    v2_swiglu_simt_impl<FMT>(A, WG, SG, BG, WU, SU, BU, Y, gamma, p, tgid, sgid, nsgs, lane); \
}

DEF_V2_SWIGLU_SIMT(v2_swiglu_simt_f32,      0)
DEF_V2_SWIGLU_SIMT(v2_swiglu_simt_f16,      1)
DEF_V2_SWIGLU_SIMT(v2_swiglu_simt_bf16,     2)
DEF_V2_SWIGLU_SIMT(v2_swiglu_simt_affine4,  3)
DEF_V2_SWIGLU_SIMT(v2_swiglu_simt_affine8,  4)
DEF_V2_SWIGLU_SIMT(v2_swiglu_simt_mxfp4,    5)
DEF_V2_SWIGLU_SIMT(v2_swiglu_simt_nvfp4,    6)
DEF_V2_SWIGLU_SIMT(v2_swiglu_simt_fp8_e4m3, 7)

// ===========================================================================
// 5. M1-M4 HARDWARE simdgroup_half8x8 TILED GEMM (64x64 16KB & 16x64 10KB)
//    + FUSED 16x64 GATE+UP SwiGLU/GeGLU (10 KB SRAM)
//    Zero F32<->F16 cast dispatches: reads F32 or F16 activations directly
//    via QUANT_X_F16 and writes F32 or F16 outputs directly!
// ===========================================================================

template <int FMT>
inline void v2_m3_load_w64x64(
    device const uchar* W,
    device const uchar* S,
    device const uchar* B,
    threadgroup half* W_tg,
    uint n0, uint n_rem, uint k, uint gs,
    uint is_bf16_scales, uint scale_is_ue8m0,
    ulong w_stride, ulong s_stride,
    uint tid
) {
    const uint rbase = tid >> 2u; // 0..31
    const uint c16 = tid & 3u;    // 0..3 -> 16-elem chunk in [0..63]
    const uint col_base = k + c16 * 16u;
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint r = rbase + pass * 32u;
        threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(W_tg + r * 64u + c16 * 16u);
        if (r < n_rem) {
            const uint row = n0 + r;
            device const uchar* wr = W + ulong(row) * w_stride;
            device const uchar* sr = S + ulong(row) * s_stride;
            device const uchar* br = B + ulong(row) * s_stride;
            float4 w0, w1, w2, w3;
            float sc, bi;
            v2_unpack16_f32<FMT>(wr, sr, br, col_base, gs, is_bf16_scales, scale_is_ue8m0, w0, w1, w2, w3, sc, bi);
            if (FMT == 3 || FMT == 4) {
                wdst[0] = half4(fma(w0, sc, bi));
                wdst[1] = half4(fma(w1, sc, bi));
                wdst[2] = half4(fma(w2, sc, bi));
                wdst[3] = half4(fma(w3, sc, bi));
            } else if (FMT == 5 || FMT == 6 || FMT == 7) {
                wdst[0] = half4(w0 * sc);
                wdst[1] = half4(w1 * sc);
                wdst[2] = half4(w2 * sc);
                wdst[3] = half4(w3 * sc);
            } else {
                wdst[0] = half4(w0);
                wdst[1] = half4(w1);
                wdst[2] = half4(w2);
                wdst[3] = half4(w3);
            }
        } else {
            wdst[0] = half4(0.0h); wdst[1] = half4(0.0h);
            wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
        }
    }
}

template <int FMT>
inline void v2_m3_gemm_64x64_impl(
    device const uchar*             A,
    device const uchar*             W,
    device const uchar*             S,
    device const uchar*             B,
    device uchar*                   C,
    device const uchar*             aux,
    constant DirectV2LinearParams&  p,
    threadgroup half*               smem,
    uint2 tgid, uint tid
) {
    if (v2_stopped(p.stop_addr)) return;
    const uint m0 = tgid.y * 64u;
    const uint n0 = tgid.x * 64u;
    if (m0 >= p.m || n0 >= p.n) return;
    const uint m_rem = min(64u, p.m - m0);
    const uint n_rem = min(64u, p.n - n0);
    const uint K = p.k;
    const uint gs = max(1u, p.group_size);

    threadgroup half* A_tg = smem;
    threadgroup half* W_tg = smem + 4096u;

    const uint sg = tid >> 5u;
    const uint sg_m = (sg >> 1u) * 32u;
    const uint sg_n = (sg & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0u; in < 4u; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint a_rbase = tid >> 2u;
    const uint a_chunk = tid & 3u;
    const ulong w_stride = v2_w_row_stride<FMT>(K);
    const ulong s_stride = v2_s_row_stride<FMT>(K, gs, p.scale_is_ue8m0);

    for (uint k = 0u; k < K; k += 64u) {
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint r = a_rbase + pass * 32u;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(A_tg + r * 64u + a_chunk * 16u);
            if (r < m_rem) {
                const ulong a_off = ulong(m0 + r) * K + k + a_chunk * 16u;
                dst[0] = v2_load_x_h4(A, a_off + 0u);
                dst[1] = v2_load_x_h4(A, a_off + 4u);
                dst[2] = v2_load_x_h4(A, a_off + 8u);
                dst[3] = v2_load_x_h4(A, a_off + 12u);
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        v2_m3_load_w64x64<FMT>(W, S, B, W_tg, n0, n_rem, k, gs, p.is_bf16_scales, p.scale_is_ue8m0, w_stride, s_stride, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) {
                simdgroup_load(a[im], A_tg + (sg_m + im * 8u) * 64u + kk, 64u);
            }
            #pragma clang loop unroll(full)
            for (uint in = 0u; in < 4u; ++in) {
                simdgroup_load(b[in], W_tg + (sg_n + in * 8u) * 64u + kk, 64u, ulong2(0, 0), true);
            }
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) {
                #pragma clang loop unroll(full)
                for (uint in = 0u; in < 4u; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* C_tg = reinterpret_cast<threadgroup float*>(smem);
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0u; in < 4u; ++in) {
            simdgroup_store(acc[im][in], C_tg + (sg_m + im * 8u) * 64u + (sg_n + in * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 4096u; idx += 128u) {
        const uint r = idx >> 6u;
        const uint c = idx & 63u;
        if (r < m_rem && c < n_rem) {
            const uint col = n0 + c;
            float v = C_tg[idx];
            if (FMT == 6) v *= p.tensor_scale;
            const ulong out_idx = ulong(m0 + r) * p.n + col;
            if (p.add_residual != 0u) v += v2_read_res(aux, out_idx, p.out_f16);
            v2_store_y(C, out_idx, v, p.out_f16);
        }
    }
}

template <int FMT>
inline void v2_m3_gemm_16x64_impl(
    device const uchar*             A,
    device const uchar*             W,
    device const uchar*             S,
    device const uchar*             B,
    device uchar*                   C,
    device const uchar*             aux,
    constant DirectV2LinearParams&  p,
    threadgroup half*               smem,
    uint2 tgid, uint tid
) {
    if (v2_stopped(p.stop_addr)) return;
    const uint m0 = tgid.y * 16u;
    const uint n0 = tgid.x * 64u;
    if (m0 >= p.m || n0 >= p.n) return;
    const uint m_rem = min(16u, p.m - m0);
    const uint n_rem = min(64u, p.n - n0);
    const uint K = p.k;
    const uint gs = max(1u, p.group_size);

    threadgroup half* A_tg = smem;
    threadgroup half* W_tg = smem + 1024u;

    const uint sg = tid >> 5u;
    const uint sg_n = sg * 16u;

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 2u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0u; in < 2u; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint a_r = tid >> 3u;
    const uint a_c = tid & 7u;
    const ulong w_stride = v2_w_row_stride<FMT>(K);
    const ulong s_stride = v2_s_row_stride<FMT>(K, gs, p.scale_is_ue8m0);

    for (uint k = 0u; k < K; k += 64u) {
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(A_tg + a_r * 64u + a_c * 8u);
        if (a_r < m_rem) {
            const ulong a_off = ulong(m0 + a_r) * K + k + a_c * 8u;
            dst[0] = v2_load_x_h4(A, a_off + 0u);
            dst[1] = v2_load_x_h4(A, a_off + 4u);
        } else {
            dst[0] = half4(0.0h); dst[1] = half4(0.0h);
        }
        v2_m3_load_w64x64<FMT>(W, S, B, W_tg, n0, n_rem, k, gs, p.is_bf16_scales, p.scale_is_ue8m0, w_stride, s_stride, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a[2], b[2];
            simdgroup_load(a[0], A_tg + kk, 64u);
            simdgroup_load(a[1], A_tg + 8u * 64u + kk, 64u);
            simdgroup_load(b[0], W_tg + sg_n * 64u + kk, 64u, ulong2(0, 0), true);
            simdgroup_load(b[1], W_tg + (sg_n + 8u) * 64u + kk, 64u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a[0], b[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a[0], b[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a[1], b[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a[1], b[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* C_tg = reinterpret_cast<threadgroup float*>(smem);
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 2u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0u; in < 2u; ++in) {
            simdgroup_store(acc[im][in], C_tg + (im * 8u) * 64u + (sg_n + in * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 6u;
        const uint c = idx & 63u;
        if (r < m_rem && c < n_rem) {
            const uint col = n0 + c;
            float v = C_tg[idx];
            if (FMT == 6) v *= p.tensor_scale;
            const ulong out_idx = ulong(m0 + r) * p.n + col;
            if (p.add_residual != 0u) v += v2_read_res(aux, out_idx, p.out_f16);
            v2_store_y(C, out_idx, v, p.out_f16);
        }
    }
}

template <int FMT>
inline void v2_m3_swiglu_16x64_impl(
    device const uchar*             A,
    device const uchar*             WG, device const uchar* SG, device const uchar* BG,
    device const uchar*             WU, device const uchar* SU, device const uchar* BU,
    device uchar*                   Y,
    constant DirectV2LinearParams&  p,
    threadgroup half*               smem,
    uint2 tgid, uint tid
) {
    if (v2_stopped(p.stop_addr)) return;
    const uint m0 = tgid.y * 16u;
    const uint n0 = tgid.x * 64u;
    if (m0 >= p.m || n0 >= p.n) return;
    const uint m_rem = min(16u, p.m - m0);
    const uint n_rem = min(64u, p.n - n0);
    const uint K = p.k;
    const uint gs = max(1u, p.group_size);

    threadgroup half* A_tg = smem;
    threadgroup half* W_tg = smem + 1024u;

    const uint sg = tid >> 5u;
    const uint sg_n = sg * 16u;

    simdgroup_float8x8 acc_g[2][2], acc_u[2][2];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 2u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0u; in < 2u; ++in) {
            acc_g[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint a_r = tid >> 3u;
    const uint a_c = tid & 7u;
    const ulong w_stride = v2_w_row_stride<FMT>(K);
    const ulong s_stride = v2_s_row_stride<FMT>(K, gs, p.scale_is_ue8m0);

    for (uint k = 0u; k < K; k += 64u) {
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(A_tg + a_r * 64u + a_c * 8u);
        if (a_r < m_rem) {
            const ulong a_off = ulong(m0 + a_r) * K + k + a_c * 8u;
            dst[0] = v2_load_x_h4(A, a_off + 0u);
            dst[1] = v2_load_x_h4(A, a_off + 4u);
        } else {
            dst[0] = half4(0.0h); dst[1] = half4(0.0h);
        }

        v2_m3_load_w64x64<FMT>(WG, SG, BG, W_tg, n0, n_rem, k, gs, p.is_bf16_scales, p.scale_is_ue8m0, w_stride, s_stride, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a[2], b[2];
            simdgroup_load(a[0], A_tg + kk, 64u);
            simdgroup_load(a[1], A_tg + 8u * 64u + kk, 64u);
            simdgroup_load(b[0], W_tg + sg_n * 64u + kk, 64u, ulong2(0, 0), true);
            simdgroup_load(b[1], W_tg + (sg_n + 8u) * 64u + kk, 64u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g[0][0], a[0], b[0], acc_g[0][0]);
            simdgroup_multiply_accumulate(acc_g[0][1], a[0], b[1], acc_g[0][1]);
            simdgroup_multiply_accumulate(acc_g[1][0], a[1], b[0], acc_g[1][0]);
            simdgroup_multiply_accumulate(acc_g[1][1], a[1], b[1], acc_g[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        v2_m3_load_w64x64<FMT>(WU, SU, BU, W_tg, n0, n_rem, k, gs, p.is_bf16_scales, p.scale_is_ue8m0, w_stride, s_stride, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a[2], b[2];
            simdgroup_load(a[0], A_tg + kk, 64u);
            simdgroup_load(a[1], A_tg + 8u * 64u + kk, 64u);
            simdgroup_load(b[0], W_tg + sg_n * 64u + kk, 64u, ulong2(0, 0), true);
            simdgroup_load(b[1], W_tg + (sg_n + 8u) * 64u + kk, 64u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_u[0][0], a[0], b[0], acc_u[0][0]);
            simdgroup_multiply_accumulate(acc_u[0][1], a[0], b[1], acc_u[0][1]);
            simdgroup_multiply_accumulate(acc_u[1][0], a[1], b[0], acc_u[1][0]);
            simdgroup_multiply_accumulate(acc_u[1][1], a[1], b[1], acc_u[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* G_tg = reinterpret_cast<threadgroup float*>(smem);
    threadgroup float* U_tg = G_tg + 1024u;
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 2u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0u; in < 2u; ++in) {
            simdgroup_store(acc_g[im][in], G_tg + (im * 8u) * 64u + (sg_n + in * 8u), 64u);
            simdgroup_store(acc_u[im][in], U_tg + (im * 8u) * 64u + (sg_n + in * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 6u;
        const uint c = idx & 63u;
        if (r < m_rem && c < n_rem) {
            const uint col = n0 + c;
            float gv = G_tg[idx];
            float uv = U_tg[idx];
            if (FMT == 6) {
                gv *= p.tensor_scale;
                uv *= p.tensor_scale_b;
            }
            v2_store_y(Y, ulong(m0 + r) * p.n + col, v2_apply_glu(gv, uv, p.act_limit, p.act_flags), p.out_f16);
        }
    }
}

#define DEF_V2_M3_GEMM(SUF, FMT) \
kernel void v2_m3_64x64_##SUF( \
    device const uchar*             A   [[buffer(0)]], \
    device const uchar*             W   [[buffer(1)]], \
    device const uchar*             S   [[buffer(2)]], \
    device const uchar*             B   [[buffer(3)]], \
    device uchar*                   C   [[buffer(4)]], \
    device const uchar*             aux [[buffer(5)]], \
    constant DirectV2LinearParams&  p   [[buffer(6)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint  tid  [[thread_index_in_threadgroup]] \
) { \
    threadgroup half smem[8192]; \
    v2_m3_gemm_64x64_impl<FMT>(A, W, S, B, C, aux, p, smem, tgid, tid); \
} \
kernel void v2_m3_16x64_##SUF( \
    device const uchar*             A   [[buffer(0)]], \
    device const uchar*             W   [[buffer(1)]], \
    device const uchar*             S   [[buffer(2)]], \
    device const uchar*             B   [[buffer(3)]], \
    device uchar*                   C   [[buffer(4)]], \
    device const uchar*             aux [[buffer(5)]], \
    constant DirectV2LinearParams&  p   [[buffer(6)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint  tid  [[thread_index_in_threadgroup]] \
) { \
    threadgroup half smem[5120]; \
    v2_m3_gemm_16x64_impl<FMT>(A, W, S, B, C, aux, p, smem, tgid, tid); \
} \
kernel void v2_m3_swiglu_16x64_##SUF( \
    device const uchar*             A     [[buffer(0)]], \
    device const uchar*             WG    [[buffer(1)]], \
    device const uchar*             SG    [[buffer(2)]], \
    device const uchar*             BG    [[buffer(3)]], \
    device const uchar*             WU    [[buffer(4)]], \
    device const uchar*             SU    [[buffer(5)]], \
    device const uchar*             BU    [[buffer(6)]], \
    device uchar*                   Y     [[buffer(7)]], \
    device const float*             gamma [[buffer(8)]], \
    constant DirectV2LinearParams&  p     [[buffer(9)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint  tid  [[thread_index_in_threadgroup]] \
) { \
    (void)gamma; \
    threadgroup half smem[5120]; \
    v2_m3_swiglu_16x64_impl<FMT>(A, WG, SG, BG, WU, SU, BU, Y, p, smem, tgid, tid); \
}

DEF_V2_M3_GEMM(f16,      1)
DEF_V2_M3_GEMM(bf16,     2)
DEF_V2_M3_GEMM(affine4,  3)
DEF_V2_M3_GEMM(affine8,  4)
DEF_V2_M3_GEMM(mxfp4,    5)
DEF_V2_M3_GEMM(nvfp4,    6)
DEF_V2_M3_GEMM(fp8_e4m3, 7)

// ===========================================================================
// 6. SIMD-VECTORIZED GPU-INDIRECT MoE (F32/F16/BF16/AffineQuant/MXFP4/FP8/GGUF)
//    Zero CPU sync between router, expert projections, and weighted combine.
// ===========================================================================

inline size_t moe_v2_w_row_bytes(uint k, uint bits, uint fmt) {
    if (fmt == 0u) return size_t(k) * 4u;
    if (fmt == 1u || fmt == 2u) return size_t(k) * 2u;
    if (fmt == 3u) return size_t((k * bits + 31u) / 32u) * 4u;
    if (fmt == 4u) return size_t((k + 1u) >> 1u);
    return size_t(k);
}

inline size_t moe_v2_s_row_bytes(uint k, uint gs, uint fmt, uint flags) {
    if (fmt == 3u) return size_t((k + gs - 1u) / gs) * 2u;
    if (fmt == 4u) return size_t((k + 31u) >> 5u);
    if (fmt == 5u) {
        const size_t ng = size_t((k + gs - 1u) / gs);
        return ((flags & 2u) != 0u) ? ng : (ng * 4u);
    }
    return 0u;
}

inline float moe_v2_dequant(
    device const uint8_t* w_row,
    device const uint8_t* s_row,
    device const uint8_t* b_row,
    uint col, uint gs, uint bits, uint fmt, uint flags
) {
    if (fmt == 0u) {
        return reinterpret_cast<device const float*>(w_row)[col];
    } else if (fmt == 1u) {
        return float(reinterpret_cast<device const half*>(w_row)[col]);
    } else if (fmt == 2u) {
        return direct_bf16_to_f32(reinterpret_cast<device const ushort*>(w_row)[col]);
    } else if (fmt == 3u) {
        const uint raw = unpack_lsb_bits(w_row, col, bits);
        const uint g = col / gs;
        const uint is_bf16 = flags & 1u;
        const float sc = decode_u16_scale(reinterpret_cast<device const ushort*>(s_row)[g], is_bf16);
        const float bi = decode_u16_scale(reinterpret_cast<device const ushort*>(b_row)[g], is_bf16);
        return fma(float(raw), sc, bi);
    } else if (fmt == 4u) {
        const uint8_t byte = w_row[col >> 1u];
        const half2 pair = kQuantFp4Pair[byte];
        const float v = ((col & 1u) == 0u) ? float(pair.x) : float(pair.y);
        return v * direct_e8m0_to_f32(s_row[col >> 5u]);
    } else {
        const uint g = col / gs;
        const float w = float(kQuantFp8E4M3[w_row[col]]);
        const float sc = ((flags & 2u) != 0u)
            ? direct_e8m0_to_f32(s_row[g])
            : reinterpret_cast<device const float*>(s_row)[g];
        return w * sc;
    }
}

// Grid: (ceil(inter_dim / 4), num_tokens * top_k, 1), threadsPerTG: (128, 1, 1)
kernel void moe_indirect_gate_up_swiglu_v2(
    device const float*            x          [[buffer(0)]],
    device const uint8_t*          gw         [[buffer(1)]],
    device const uint8_t*          gs_buf     [[buffer(2)]],
    device const uint8_t*          gb_buf     [[buffer(3)]],
    device const uint8_t*          uw         [[buffer(4)]],
    device const uint8_t*          us_buf     [[buffer(5)]],
    device const uint8_t*          ub_buf     [[buffer(6)]],
    device const uint*             expert_ids [[buffer(7)]],
    device float*                  mid        [[buffer(8)]],
    constant DirectMoeQuantParams& p          [[buffer(9)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (v2_stopped(p.stop_addr)) return;
    const uint row = tgid.x * 4u + uint(sg);
    const uint tk = tgid.y;
    if (row >= p.inter_dim || tk >= p.num_tokens * p.top_k) return;

    const uint tok = tk / p.top_k;
    const uint eid = expert_ids[tk];
    if (eid >= p.num_experts) {
        if (lane == 0u) mid[size_t(tk) * p.inter_dim + row] = 0.0f;
        return;
    }

    const uint gs = max(1u, p.group_size);
    const size_t w_row_b = moe_v2_w_row_bytes(p.hidden_dim, p.bits, p.fmt);
    const size_t s_row_b = moe_v2_s_row_bytes(p.hidden_dim, gs, p.fmt, p.flags);
    const size_t b_row_b = (p.fmt == 3u) ? s_row_b : 0u;
    const size_t row_idx = size_t(eid) * p.inter_dim + row;

    device const float* x_row = x + size_t(tok) * p.hidden_dim;
    device const uint8_t* gw_row = gw + row_idx * w_row_b;
    device const uint8_t* gs_row = gs_buf + row_idx * s_row_b;
    device const uint8_t* gb_row = gb_buf + row_idx * b_row_b;
    device const uint8_t* uw_row = uw + row_idx * w_row_b;
    device const uint8_t* us_row = us_buf + row_idx * s_row_b;
    device const uint8_t* ub_row = ub_buf + row_idx * b_row_b;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint h = uint(lane); h < p.hidden_dim; h += 32u) {
        const float xv = x_row[h];
        const float wg_v = moe_v2_dequant(gw_row, gs_row, gb_row, h, gs, p.bits, p.fmt, p.flags);
        const float wu_v = moe_v2_dequant(uw_row, us_row, ub_row, h, gs, p.bits, p.fmt, p.flags);
        acc_g = fma(xv, wg_v, acc_g);
        acc_u = fma(xv, wu_v, acc_u);
    }
    const float gv = simd_sum(acc_g);
    const float uv = simd_sum(acc_u);
    if (lane == 0u) {
        const uint act_flags = ((p.flags & 4u) != 0u ? 1u : 0u) | ((p.flags & 8u) != 0u ? 2u : 0u);
        mid[size_t(tk) * p.inter_dim + row] = v2_apply_glu(gv, uv, p.swiglu_limit, act_flags);
    }
}

// Grid: (ceil(hidden_dim / 4), num_tokens, 1), threadsPerTG: (128, 1, 1)
kernel void moe_indirect_down_combine_v2(
    device const float*            mid        [[buffer(0)]],
    device const uint8_t*          dw         [[buffer(1)]],
    device const uint8_t*          ds_buf     [[buffer(2)]],
    device const uint8_t*          db_buf     [[buffer(3)]],
    device const uint*             expert_ids [[buffer(4)]],
    device const float*            expert_wts [[buffer(5)]],
    device float*                  out        [[buffer(6)]],
    constant DirectMoeQuantParams& p          [[buffer(7)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (v2_stopped(p.stop_addr)) return;
    const uint h = tgid.x * 4u + uint(sg);
    const uint tok = tgid.y;
    if (h >= p.hidden_dim || tok >= p.num_tokens) return;

    const uint gs = max(1u, p.group_size);
    const size_t w_row_b = moe_v2_w_row_bytes(p.inter_dim, p.bits, p.fmt);
    const size_t s_row_b = moe_v2_s_row_bytes(p.inter_dim, gs, p.fmt, p.flags);
    const size_t b_row_b = (p.fmt == 3u) ? s_row_b : 0u;

    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint tk = tok * p.top_k + slot;
        const uint eid = expert_ids[tk];
        if (eid >= p.num_experts) continue;
        const float wt = expert_wts[tk];
        device const float* m_row = mid + size_t(tk) * p.inter_dim;
        const size_t row_idx = size_t(eid) * p.hidden_dim + h;
        device const uint8_t* dw_row = dw + row_idx * w_row_b;
        device const uint8_t* ds_row = ds_buf + row_idx * s_row_b;
        device const uint8_t* db_row = db_buf + row_idx * b_row_b;
        float acc = 0.0f;
        for (uint i = uint(lane); i < p.inter_dim; i += 32u) {
            const float wv = moe_v2_dequant(dw_row, ds_row, db_row, i, gs, p.bits, p.fmt, p.flags);
            acc = fma(m_row[i], wv, acc);
        }
        total = fma(wt, simd_sum(acc), total);
    }
    if (lane == 0u) {
        out[size_t(tok) * p.hidden_dim + h] = total;
    }
}

// Weighted combine over [T, top_k, H] expert outputs (used after gguf_mul_mv_id_f32 Down).
kernel void moe_weighted_combine_f32(
    device const float*            expert_out [[buffer(0)]],
    device const float*            expert_wts [[buffer(1)]],
    device float*                  out        [[buffer(2)]],
    constant DirectMoeQuantParams& p          [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (v2_stopped(p.stop_addr)) return;
    const uint total_elems = p.num_tokens * p.hidden_dim;
    if (gid >= total_elems) return;
    const uint tok = gid / p.hidden_dim;
    const uint h = gid - tok * p.hidden_dim;
    float sum = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint tk = tok * p.top_k + slot;
        sum = fma(expert_wts[tk], expert_out[size_t(tk) * p.hidden_dim + h], sum);
    }
    out[gid] = sum;
}

// Row-broadcast bias add in place: y[m, n] += bias[n] (unlocks Qwen2/Qwen2.5/Phi4 biases).
kernel void ops_add_bias_f32(
    device float*                   y    [[buffer(0)]],
    device const float*             bias [[buffer(1)]],
    constant DirectCopyScaleParams& p    [[buffer(2)]], // count = M * N, as_type<uint>(value) = N
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count || v2_stopped(p.stop_addr)) return;
    const uint n = as_type<uint>(p.value);
    if (n == 0u) return;
    y[gid] += bias[gid % n];
}
