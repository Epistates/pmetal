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
        float v = x[base + c];
        if (p.has_residual != 0u) {
            v += residual[base + c];
        }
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
// Fused QK-Norm + Interleaved / NeoX RoPE + KV cache write (F32/F16/Q8_0/Q4_0)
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

inline float compute_inv_rms_head(device const float* ptr, uint dim, float eps) {
    float sum_sq = 0.0f;
    for (uint i = 0u; i < dim; ++i) {
        float v = ptr[i];
        sum_sq = fma(v, v, sum_sq);
    }
    return rsqrt(sum_sq / float(dim) + eps);
}

inline void apply_rope_head_f32(
    thread float* dst,
    device const float* src,
    device const float* norm_w,
    uint head_dim,
    uint rotary_dim,
    uint pos,
    float rope_base,
    float rope_scale,
    float eps,
    uint traditional,
    uint has_qk_norm
) {
    const float inv_rms = (has_qk_norm != 0u) ? compute_inv_rms_head(src, head_dim, eps) : 1.0f;
    for (uint i = 0u; i < head_dim; ++i) {
        dst[i] = (has_qk_norm != 0u) ? (src[i] * inv_rms * norm_w[i]) : src[i];
    }
    const uint rdim = (rotary_dim == 0u) ? head_dim : min(rotary_dim, head_dim);
    const uint half_r = rdim / 2u;
    const float scaled_pos = float(pos) * rope_scale;
    for (uint i = 0u; i < half_r; ++i) {
        const float freq = pow(rope_base, -float(2u * i) / float(rdim));
        const float angle = scaled_pos * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        const uint i0 = (traditional != 0u) ? (2u * i) : i;
        const uint i1 = (traditional != 0u) ? (2u * i + 1u) : (i + half_r);
        const float x0 = dst[i0];
        const float x1 = dst[i1];
        dst[i0] = x0 * c - x1 * s;
        dst[i1] = x0 * s + x1 * c;
    }
}

// One thread per (seq_pos, head). Maximum head_dim supported on thread stack = 256.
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
    uint2 gid [[thread_position_in_grid]]
) {
    const uint total_heads = p.n_q_heads + p.n_kv_heads;
    const uint h_idx = gid.x;
    const uint t = gid.y;
    if (t >= p.seq_len || h_idx >= total_heads || p.head_dim > 256u) return;

    const uint pos = p.pos_offset + t;
    float buf[256];
    if (h_idx < p.n_q_heads) {
        const size_t off = (size_t(t) * p.n_q_heads + h_idx) * p.head_dim;
        apply_rope_head_f32(
            buf, q_in + off, q_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm
        );
        for (uint i = 0u; i < p.head_dim; ++i) q_out[off + i] = buf[i];
    } else {
        const uint kvh = h_idx - p.n_q_heads;
        if (pos >= p.kv_capacity) return;
        const size_t src_off = (size_t(t) * p.n_kv_heads + kvh) * p.head_dim;
        const size_t dst_off = (size_t(kvh) * p.kv_capacity + pos) * p.head_dim;
        apply_rope_head_f32(
            buf, k_in + src_off, k_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm
        );
        for (uint i = 0u; i < p.head_dim; ++i) {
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
    uint2 gid [[thread_position_in_grid]]
) {
    const uint total_heads = p.n_q_heads + p.n_kv_heads;
    const uint h_idx = gid.x;
    const uint t = gid.y;
    if (t >= p.seq_len || h_idx >= total_heads || p.head_dim > 256u) return;

    const uint pos = p.pos_offset + t;
    float buf[256];
    if (h_idx < p.n_q_heads) {
        const size_t off = (size_t(t) * p.n_q_heads + h_idx) * p.head_dim;
        apply_rope_head_f32(
            buf, q_in + off, q_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm
        );
        for (uint i = 0u; i < p.head_dim; ++i) q_out[off + i] = buf[i];
    } else {
        const uint kvh = h_idx - p.n_q_heads;
        if (pos >= p.kv_capacity) return;
        const size_t src_off = (size_t(t) * p.n_kv_heads + kvh) * p.head_dim;
        const size_t dst_off = (size_t(kvh) * p.kv_capacity + pos) * p.head_dim;
        apply_rope_head_f32(
            buf, k_in + src_off, k_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm
        );
        for (uint i = 0u; i < p.head_dim; ++i) {
            k_cache[dst_off + i] = half(buf[i]);
            v_cache[dst_off + i] = half(v_in[src_off + i]);
        }
    }
}

// Q8_0 block (34 bytes = half d + int8_t qs[32]) writer
inline void quantize_row_q8_0(thread const float* src, device uint8_t* dst_bytes, uint head_dim) {
    const uint nblk = head_dim / 32u;
    for (uint b = 0u; b < nblk; ++b) {
        device uint8_t* blk = dst_bytes + size_t(b) * 34u;
        float amax = 0.0f;
        for (uint j = 0u; j < 32u; ++j) amax = max(amax, fabs(src[b * 32u + j]));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const half dh = half(d);
        const ushort dbits = as_type<ushort>(dh);
        blk[0] = uint8_t(dbits & 0xFFu);
        blk[1] = uint8_t(dbits >> 8);
        for (uint j = 0u; j < 32u; ++j) {
            int q = int(rint(src[b * 32u + j] * id));
            q = clamp(q, -127, 127);
            blk[2u + j] = uint8_t(int8_t(q));
        }
    }
}

// Q4_0 block (18 bytes = half d + uint8_t qs[16]) writer
inline void quantize_row_q4_0(thread const float* src, device uint8_t* dst_bytes, uint head_dim) {
    const uint nblk = head_dim / 32u;
    for (uint b = 0u; b < nblk; ++b) {
        device uint8_t* blk = dst_bytes + size_t(b) * 18u;
        float maxv = 0.0f;
        float amax = 0.0f;
        for (uint j = 0u; j < 32u; ++j) {
            const float v = src[b * 32u + j];
            if (fabs(v) > amax) {
                amax = fabs(v);
                maxv = v;
            }
        }
        const float d = maxv / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        const ushort dbits = as_type<ushort>(half(d));
        blk[0] = uint8_t(dbits & 0xFFu);
        blk[1] = uint8_t(dbits >> 8);
        for (uint j = 0u; j < 16u; ++j) {
            int q0 = int(floor(src[b * 32u + j] * id + 8.5f));
            int q1 = int(floor(src[b * 32u + j + 16u] * id + 8.5f));
            q0 = clamp(q0, 0, 15);
            q1 = clamp(q1, 0, 15);
            blk[2u + j] = uint8_t(q0 | (q1 << 4));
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
    uint2 gid [[thread_position_in_grid]]
) {
    const uint total_heads = p.n_q_heads + p.n_kv_heads;
    const uint h_idx = gid.x;
    const uint t = gid.y;
    if (t >= p.seq_len || h_idx >= total_heads || p.head_dim > 256u || (p.head_dim & 31u) != 0u) return;
    const uint pos = p.pos_offset + t;
    float buf[256];
    if (h_idx < p.n_q_heads) {
        const size_t off = (size_t(t) * p.n_q_heads + h_idx) * p.head_dim;
        apply_rope_head_f32(
            buf, q_in + off, q_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm
        );
        for (uint i = 0u; i < p.head_dim; ++i) q_out[off + i] = buf[i];
    } else {
        const uint kvh = h_idx - p.n_q_heads;
        if (pos >= p.kv_capacity) return;
        const size_t src_off = (size_t(t) * p.n_kv_heads + kvh) * p.head_dim;
        const size_t row_bytes = (size_t(p.head_dim) / 32u) * 34u;
        const size_t dst_off = (size_t(kvh) * p.kv_capacity + pos) * row_bytes;
        apply_rope_head_f32(
            buf, k_in + src_off, k_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm
        );
        quantize_row_q8_0(buf, k_cache + dst_off, p.head_dim);
        for (uint i = 0u; i < p.head_dim; ++i) buf[i] = v_in[src_off + i];
        quantize_row_q8_0(buf, v_cache + dst_off, p.head_dim);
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
    uint2 gid [[thread_position_in_grid]]
) {
    const uint total_heads = p.n_q_heads + p.n_kv_heads;
    const uint h_idx = gid.x;
    const uint t = gid.y;
    if (t >= p.seq_len || h_idx >= total_heads || p.head_dim > 256u || (p.head_dim & 31u) != 0u) return;
    const uint pos = p.pos_offset + t;
    float buf[256];
    if (h_idx < p.n_q_heads) {
        const size_t off = (size_t(t) * p.n_q_heads + h_idx) * p.head_dim;
        apply_rope_head_f32(
            buf, q_in + off, q_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm
        );
        for (uint i = 0u; i < p.head_dim; ++i) q_out[off + i] = buf[i];
    } else {
        const uint kvh = h_idx - p.n_q_heads;
        if (pos >= p.kv_capacity) return;
        const size_t src_off = (size_t(t) * p.n_kv_heads + kvh) * p.head_dim;
        const size_t row_bytes = (size_t(p.head_dim) / 32u) * 18u;
        const size_t dst_off = (size_t(kvh) * p.kv_capacity + pos) * row_bytes;
        apply_rope_head_f32(
            buf, k_in + src_off, k_norm_w, p.head_dim, p.rotary_dim, pos,
            p.rope_base, p.rope_scale, p.eps, p.traditional, p.has_qk_norm
        );
        quantize_row_q4_0(buf, k_cache + dst_off, p.head_dim);
        for (uint i = 0u; i < p.head_dim; ++i) buf[i] = v_in[src_off + i];
        quantize_row_q4_0(buf, v_cache + dst_off, p.head_dim);
    }
}

// ---------------------------------------------------------------------------
// Flash Decode Split-K + Reduce & Flash Prefill SDPA
// (GQA + causal + sliding window + softcap + sinks + F32/F16/Q8_0/Q4_0 KV)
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
    uint kv_mode;      // 0 = f32, 1 = f16, 2 = q8_0, 3 = q4_0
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

inline size_t kv_row_stride_bytes(uint head_dim, uint kv_mode) {
    if (kv_mode == 0u) return size_t(head_dim) * 4u;
    if (kv_mode == 1u) return size_t(head_dim) * 2u;
    if (kv_mode == 2u) return (size_t(head_dim) / 32u) * 34u;
    return (size_t(head_dim) / 32u) * 18u;
}

inline float apply_softcap(float score, float softcap) {
    if (softcap > 0.0f) {
        return softcap * tanh(score / softcap);
    }
    return score;
}

// Grid: (n_q_heads, n_splits, 1), threadsPerTG: 1 thread per head-split (simple & deterministic)
// Wait: parallel over head_dim? Each split handles a tile of kv tokens and writes
// partial_o[head, split, d], partial_m[head, split], partial_l[head, split].
kernel void flash_decode_splitk(
    device const float*      q         [[buffer(0)]],
    device const uint8_t*    k_cache   [[buffer(1)]],
    device const uint8_t*    v_cache   [[buffer(2)]],
    device const float*      sinks     [[buffer(3)]],
    device float*            partial_o [[buffer(4)]],
    device float*            partial_m [[buffer(5)]],
    device float*            partial_l [[buffer(6)]],
    constant FlashAttnParams& p        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint qh = gid.x;
    const uint sp = gid.y;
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

    if (sp_start >= sp_end) {
        partial_m[ml_idx] = -INFINITY;
        partial_l[ml_idx] = 0.0f;
        for (uint d = 0u; d < p.head_dim; ++d) partial_o[o_base + d] = 0.0f;
        return;
    }

    float qv[256];
    const size_t q_off = size_t(qh) * p.head_dim;
    for (uint d = 0u; d < p.head_dim; ++d) qv[d] = q[q_off + d];

    float acc[256];
    for (uint d = 0u; d < p.head_dim; ++d) acc[d] = 0.0f;

    const size_t row_bytes = kv_row_stride_bytes(p.head_dim, p.kv_mode);
    const size_t head_base_bytes = size_t(kvh) * p.kv_capacity * row_bytes;

    float m = -INFINITY;
    float l = 0.0f;
    for (uint t = sp_start; t < sp_end; ++t) {
        device const uint8_t* k_row = k_cache + head_base_bytes + size_t(t) * row_bytes;
        device const uint8_t* v_row = v_cache + head_base_bytes + size_t(t) * row_bytes;
        float dot_qk = 0.0f;
        for (uint d = 0u; d < p.head_dim; ++d) {
            dot_qk = fma(qv[d], kv_read_elem(k_row, d, p.kv_mode), dot_qk);
        }
        const float score = apply_softcap(dot_qk * p.scale, p.softcap);
        const float m_new = max(m, score);
        const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
        const float beta = exp(score - m_new);
        l = l * alpha + beta;
        for (uint d = 0u; d < p.head_dim; ++d) {
            acc[d] = fma(beta, kv_read_elem(v_row, d, p.kv_mode), acc[d] * alpha);
        }
        m = m_new;
    }

    partial_m[ml_idx] = m;
    partial_l[ml_idx] = l;
    for (uint d = 0u; d < p.head_dim; ++d) partial_o[o_base + d] = acc[d];
}

kernel void flash_decode_reduce_f32(
    device const float*      partial_o [[buffer(0)]],
    device const float*      partial_m [[buffer(1)]],
    device const float*      partial_l [[buffer(2)]],
    device const float*      sinks     [[buffer(3)]],
    device float*            out       [[buffer(4)]],
    constant FlashAttnParams& p        [[buffer(5)]],
    uint qh [[thread_position_in_grid]]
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
    float acc[256];
    for (uint d = 0u; d < p.head_dim; ++d) acc[d] = 0.0f;

    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const size_t ml_idx = size_t(qh) * p.n_splits + sp;
        const float ls = partial_l[ml_idx];
        if (ls <= 0.0f) continue;
        const float w = exp(partial_m[ml_idx] - m_max);
        l_tot += ls * w;
        const size_t o_base = ml_idx * p.head_dim;
        for (uint d = 0u; d < p.head_dim; ++d) {
            acc[d] = fma(w, partial_o[o_base + d], acc[d]);
        }
    }

    const size_t out_off = size_t(qh) * p.head_dim;
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    for (uint d = 0u; d < p.head_dim; ++d) {
        out[out_off + d] = acc[d] * inv_l;
    }
}

kernel void flash_prefill_f32(
    device const float*      q       [[buffer(0)]],
    device const uint8_t*    k_cache [[buffer(1)]],
    device const uint8_t*    v_cache [[buffer(2)]],
    device const float*      sinks   [[buffer(3)]],
    device float*            out     [[buffer(4)]],
    constant FlashAttnParams& p      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint qh = gid.x;
    const uint qi = gid.y;
    if (qh >= p.n_q_heads || qi >= p.q_len || p.head_dim > 256u) return;

    const uint group_size = max(1u, p.n_q_heads / p.n_kv_heads);
    const uint kvh = qh / group_size;
    const uint q_pos = p.q_pos_offset + qi;
    const uint end_kv = (p.causal != 0u) ? min(p.kv_len, q_pos + 1u) : p.kv_len;
    const uint start_kv = (p.window_size > 0u && end_kv > p.window_size)
        ? (end_kv - p.window_size) : 0u;

    float qv[256];
    float acc[256];
    const size_t q_off = (size_t(qi) * p.n_q_heads + qh) * p.head_dim;
    for (uint d = 0u; d < p.head_dim; ++d) {
        qv[d] = q[q_off + d];
        acc[d] = 0.0f;
    }

    const size_t row_bytes = kv_row_stride_bytes(p.head_dim, p.kv_mode);
    const size_t head_base = size_t(kvh) * p.kv_capacity * row_bytes;

    float m = (p.has_sinks != 0u) ? sinks[qh] : -INFINITY;
    float l = (p.has_sinks != 0u) ? 1.0f : 0.0f;

    for (uint t = start_kv; t < end_kv; ++t) {
        device const uint8_t* k_row = k_cache + head_base + size_t(t) * row_bytes;
        device const uint8_t* v_row = v_cache + head_base + size_t(t) * row_bytes;
        float dot_qk = 0.0f;
        for (uint d = 0u; d < p.head_dim; ++d) {
            dot_qk = fma(qv[d], kv_read_elem(k_row, d, p.kv_mode), dot_qk);
        }
        const float score = apply_softcap(dot_qk * p.scale, p.softcap);
        const float m_new = max(m, score);
        const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
        const float beta = exp(score - m_new);
        l = l * alpha + beta;
        for (uint d = 0u; d < p.head_dim; ++d) {
            acc[d] = fma(beta, kv_read_elem(v_row, d, p.kv_mode), acc[d] * alpha);
        }
        m = m_new;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint d = 0u; d < p.head_dim; ++d) {
        out[q_off + d] = acc[d] * inv_l;
    }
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

kernel void moe_topk_route_f32(
    device const float*      logits      [[buffer(0)]],
    device uint*             expert_ids  [[buffer(1)]],
    device float*            expert_wts  [[buffer(2)]],
    constant MoeRouteParams& p           [[buffer(3)]],
    uint tok [[thread_position_in_grid]]
) {
    if (tok >= p.num_tokens || p.num_experts == 0u || p.top_k == 0u) return;
    const size_t base = size_t(tok) * p.num_experts;
    const uint k = min(p.top_k, min(p.num_experts, 16u));

    float max_l = -INFINITY;
    for (uint e = 0u; e < p.num_experts; ++e) max_l = max(max_l, logits[base + e]);
    float denom = 0.0f;
    for (uint e = 0u; e < p.num_experts; ++e) denom += exp(logits[base + e] - max_l);

    uint picked[16];
    float picked_w[16];
    float picked_sum = 0.0f;
    for (uint slot = 0u; slot < k; ++slot) {
        float best_val = -INFINITY;
        uint best_e = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            bool used = false;
            for (uint j = 0u; j < slot; ++j) {
                if (picked[j] == e) { used = true; break; }
            }
            if (used) continue;
            const float v = logits[base + e];
            if (v > best_val) {
                best_val = v;
                best_e = e;
            }
        }
        picked[slot] = best_e;
        const float w = exp(best_val - max_l) / denom;
        picked_w[slot] = w;
        picked_sum += w;
    }

    const float norm = (p.renorm != 0u && picked_sum > 0.0f) ? (1.0f / picked_sum) : 1.0f;
    const size_t obase = size_t(tok) * p.top_k;
    for (uint slot = 0u; slot < k; ++slot) {
        expert_ids[obase + slot] = picked[slot];
        expert_wts[obase + slot] = picked_w[slot] * norm;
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
