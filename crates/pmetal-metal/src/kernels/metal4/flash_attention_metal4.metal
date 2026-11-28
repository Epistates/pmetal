//  flash_attention_metal4.metal
//  Metal 4.0 streaming online-softmax GQA decode attention kernel.
//  Computes out[h_q, d] = softmax(q[h_q] @ K[h_kv]^T * scale) @ V[h_kv]
//  in registers without materializing the [H_q, seq_len] attention score matrix.

#include <metal_stdlib>
using namespace metal;

struct FlashDecodeParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint seq_len;
    uint head_dim;   // <= 256 (max 8 elements per lane across a 32-lane simdgroup)
    float scale;
};

// One simdgroup (32 threads) per query head.
// Each lane holds up to 8 head-dim elements in registers for zero-spill accumulation.
[[kernel, max_total_threads_per_threadgroup(32)]]
void flash_attention_decode_metal4(
    device const float* q       [[buffer(0)]],   // [H_q, D]
    device const float* k_cache [[buffer(1)]],   // [H_kv, S, D]
    device const float* v_cache [[buffer(2)]],   // [H_kv, S, D]
    device float*       out     [[buffer(3)]],   // [H_q, D]
    constant FlashDecodeParams& p [[buffer(4)]],
    uint head_idx               [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (head_idx >= p.num_q_heads || p.seq_len == 0) {
        return;
    }

    const uint D = p.head_dim;
    const uint group_size = max(1u, p.num_q_heads / p.num_kv_heads);
    const uint kv_head = head_idx / group_size;

    device const float* q_ptr = q + ulong(head_idx) * D;
    device const float* k_head = k_cache + ulong(kv_head) * p.seq_len * D;
    device const float* v_head = v_cache + ulong(kv_head) * p.seq_len * D;
    device float* out_ptr = out + ulong(head_idx) * D;

    // Load Q into registers once (up to 8 elements per lane => head_dim <= 256).
    float q_reg[8];
    float acc[8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        const uint d = lane + i * 32;
        q_reg[i] = (d < D) ? q_ptr[d] : 0.0f;
        acc[i] = 0.0f;
    }

    // Avoid -INFINITY arithmetic under -ffast-math by initializing on t == 0.
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (uint t = 0; t < p.seq_len; ++t) {
        device const float* k_t = k_head + ulong(t) * D;
        device const float* v_t = v_head + ulong(t) * D;

        float partial_qk = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            const uint d = lane + i * 32;
            if (d < D) {
                partial_qk = fma(q_reg[i], k_t[d], partial_qk);
            }
        }
        const float score = simd_sum(partial_qk) * p.scale;

        const float m_new = (t == 0) ? score : max(m_i, score);
        const float alpha = (t == 0) ? 0.0f : exp(clamp(m_i - m_new, -80.0f, 0.0f));
        const float prob = exp(clamp(score - m_new, -80.0f, 0.0f));
        l_i = l_i * alpha + prob;
        m_i = m_new;

        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            const uint d = lane + i * 32;
            if (d < D) {
                acc[i] = fma(prob, v_t[d], acc[i] * alpha);
            }
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        const uint d = lane + i * 32;
        if (d < D) {
            out_ptr[d] = acc[i] * inv_l;
        }
    }
}
