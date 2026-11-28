//  fused_rmsnorm_swiglu_metal4.metal
//  Metal 4.0 simdgroup-cooperative RMSNorm and fused SwiGLU kernels for Apple Silicon.

#include <metal_stdlib>
using namespace metal;

struct RmsNormParams {
    uint rows;
    uint cols;
    float eps;
};

// One threadgroup (256 threads = 8 simdgroups) per row.
// Computes y[r, c] = x[r, c] * rsqrt(mean(x[r, :]^2) + eps) * weight[c].
[[kernel, max_total_threads_per_threadgroup(256)]]
void rmsnorm_f32_metal4(
    device const float* x         [[buffer(0)]],
    device const float* weight    [[buffer(1)]],
    device float*       y         [[buffer(2)]],
    constant RmsNormParams& p     [[buffer(3)]],
    uint  tg_id                   [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]],
    uint  sg_id                   [[simdgroup_index_in_threadgroup]]
) {
    if (tg_id >= p.rows) {
        return;
    }

    const uint cols = p.cols;
    device const float* x_row = x + ulong(tg_id) * cols;
    device float* y_row = y + ulong(tg_id) * cols;

    float partial = 0.0f;
    // Only use float4 vectorized loads/stores when rows are 16-byte aligned.
    if ((cols & 3u) == 0u) {
        const uint vec_cols = cols >> 2;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x_row);
        for (uint i = tid; i < vec_cols; i += 256) {
            float4 v = x_vec[i];
            partial += dot(v, v);
        }
    } else {
        for (uint i = tid; i < cols; i += 256) {
            float v = x_row[i];
            partial += v * v;
        }
    }

    float sg_sum = simd_sum(partial);
    threadgroup float shared[8];
    if (lane == 0) {
        shared[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (sg_id == 0) {
        float val = (lane < 8) ? shared[lane] : 0.0f;
        total = simd_sum(val);
        if (lane == 0) {
            shared[0] = rsqrt(total / float(cols) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = shared[0];
    if ((cols & 3u) == 0u) {
        const uint vec_cols = cols >> 2;
        device const float4* x_vec = reinterpret_cast<device const float4*>(x_row);
        device const float4* w_vec = reinterpret_cast<device const float4*>(weight);
        device float4* y_vec = reinterpret_cast<device float4*>(y_row);
        for (uint i = tid; i < vec_cols; i += 256) {
            y_vec[i] = (x_vec[i] * inv_rms) * w_vec[i];
        }
    } else {
        for (uint i = tid; i < cols; i += 256) {
            y_row[i] = (x_row[i] * inv_rms) * weight[i];
        }
    }
}

struct SwiGluParams {
    uint count;
};

// Overflow-safe SiLU under -ffast-math: clamp -g <= 80 so exp(-g) stays finite.
static inline float safe_silu(float g) {
    float neg_g = clamp(-g, -80.0f, 80.0f);
    return g / (1.0f + exp(neg_g));
}

// Fused SwiGLU: out[i] = silu(gate[i]) * up[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i].
[[kernel, max_total_threads_per_threadgroup(256)]]
void fused_swiglu_metal4(
    device const float* gate     [[buffer(0)]],
    device const float* up       [[buffer(1)]],
    device float*       out      [[buffer(2)]],
    constant SwiGluParams& p     [[buffer(3)]],
    uint gid                     [[thread_position_in_grid]]
) {
    const uint idx4 = gid * 4;
    if (idx4 + 4 <= p.count) {
        float4 g = *reinterpret_cast<device const float4*>(gate + idx4);
        float4 u = *reinterpret_cast<device const float4*>(up + idx4);
        float4 neg_g = clamp(-g, float4(-80.0f), float4(80.0f));
        float4 silu = g / (1.0f + exp(neg_g));
        *reinterpret_cast<device float4*>(out + idx4) = silu * u;
    } else if (idx4 < p.count) {
        for (uint i = idx4; i < p.count; ++i) {
            out[i] = safe_silu(gate[i]) * up[i];
        }
    }
}
