//  quant_gemv_metal4.metal
//  Metal 4.0 register-dequantized Q4_0 and Q8_0 GEMV kernels for low-latency
//  single-token LLM decode on Apple Silicon unified memory.

#include <metal_stdlib>
using namespace metal;

struct QuantGemvParams {
    uint out_rows;
    uint in_cols;   // multiple of 32
    uint blocks_per_row;
};

// Standard GGML Q4_0 block (18 bytes = 2-byte fp16 scale + 16 packed nibble bytes).
// Low nibbles hold elements 0..15, high nibbles hold elements 16..31 (offset -8).
struct BlockQ4_0 {
    half d;
    uchar qs[16];
};

// Standard GGML Q8_0 block (34 bytes = 2-byte fp16 scale + 32 signed int8 weights).
struct BlockQ8_0 {
    half d;
    char qs[32];
};

// 1 threadgroup (128 threads = 4 simdgroups) computes 4 output rows (1 simdgroup per row).
[[kernel, max_total_threads_per_threadgroup(128)]]
void q4_0_gemv_metal4(
    device const BlockQ4_0* weights [[buffer(0)]],
    device const float*     x       [[buffer(1)]],
    device float*           y       [[buffer(2)]],
    constant QuantGemvParams& p     [[buffer(3)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id * 4 + sg_id;
    if (row >= p.out_rows) {
        return;
    }

    device const BlockQ4_0* row_blocks = weights + ulong(row) * p.blocks_per_row;
    float acc = 0.0f;

    for (uint b = lane; b < p.blocks_per_row; b += 32) {
        const BlockQ4_0 blk = row_blocks[b];
        const float scale = float(blk.d);
        device const float* x_blk = x + ulong(b) * 32;

        float block_dot = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 16; ++j) {
            const uchar packed = blk.qs[j];
            const float q_lo = float(int(packed & 0x0Fu) - 8);
            const float q_hi = float(int(packed >> 4) - 8);
            block_dot = fma(q_lo, x_blk[j], block_dot);
            block_dot = fma(q_hi, x_blk[j + 16], block_dot);
        }
        acc = fma(scale, block_dot, acc);
    }

    const float sum = simd_sum(acc);
    if (lane == 0) {
        y[row] = sum;
    }
}

// 1 threadgroup (128 threads = 4 simdgroups) computes 4 output rows (1 simdgroup per row).
[[kernel, max_total_threads_per_threadgroup(128)]]
void q8_0_gemv_metal4(
    device const BlockQ8_0* weights [[buffer(0)]],
    device const float*     x       [[buffer(1)]],
    device float*           y       [[buffer(2)]],
    constant QuantGemvParams& p     [[buffer(3)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id * 4 + sg_id;
    if (row >= p.out_rows) {
        return;
    }

    device const BlockQ8_0* row_blocks = weights + ulong(row) * p.blocks_per_row;
    float acc = 0.0f;

    for (uint b = lane; b < p.blocks_per_row; b += 32) {
        const BlockQ8_0 blk = row_blocks[b];
        const float scale = float(blk.d);
        device const float* x_blk = x + ulong(b) * 32;

        float block_dot = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 32; ++j) {
            block_dot = fma(float(blk.qs[j]), x_blk[j], block_dot);
        }
        acc = fma(scale, block_dot, acc);
    }

    const float sum = simd_sum(acc);
    if (lane == 0) {
        y[row] = sum;
    }
}
