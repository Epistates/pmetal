//  direct_llm_metal4.metal
//  Metal 4.0 / 4.1 fused decode & prefill transformer kernels.
//  Complements `direct_llm_ops.metal` with MSL 4.x builds.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

#if __METAL_VERSION__ >= 400

struct NormFusedM4Params {
    uint rows;
    uint cols;
    float eps;
    uint has_residual;
    uint has_hadamard;
};

kernel void norm_fused_metal4(
    device const float*         x        [[buffer(0)]],
    device const float*         residual [[buffer(1)]],
    device const float*         weight   [[buffer(2)]],
    device const float*         had_sign [[buffer(3)]],
    device float*               out      [[buffer(4)]],
    constant NormFusedM4Params& p        [[buffer(5)]],
    uint   row  [[threadgroup_position_in_grid]],
    uint   tid  [[thread_index_in_threadgroup]],
    uint   ntg  [[threads_per_threadgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows || p.cols == 0u) return;
    const size_t base = size_t(row) * p.cols;
    float sum_sq = 0.0f;
    for (uint c = tid; c < p.cols; c += ntg) {
        float v = x[base + c] + (p.has_residual != 0u ? residual[base + c] : 0.0f);
        sum_sq = fma(v, v, sum_sq);
    }
    threadgroup float sg_sums[32];
    const float partial = simd_sum(sum_sq);
    const uint num_sg = (ntg + 31u) / 32u;
    if (lane == 0u) sg_sums[sg] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum((lane < num_sg) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) sg_sums[0] = rsqrt(tot / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];
    for (uint c = tid; c < p.cols; c += ntg) {
        float v = x[base + c] + (p.has_residual != 0u ? residual[base + c] : 0.0f);
        float y = v * inv_rms * weight[c];
        if (p.has_hadamard != 0u) y *= had_sign[c];
        out[base + c] = y;
    }
}

struct SwigluFusedM4Params {
    uint count;
    float alpha;
    float limit;
    uint add_one_up;
};

kernel void swiglu_fused_metal4(
    device const float*           gate [[buffer(0)]],
    device const float*           up   [[buffer(1)]],
    device float*                 out  [[buffer(2)]],
    constant SwigluFusedM4Params& p    [[buffer(3)]],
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

#endif // __METAL_VERSION__ >= 400
