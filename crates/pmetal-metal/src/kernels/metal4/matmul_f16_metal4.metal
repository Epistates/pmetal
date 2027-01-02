//  matmul_f16_metal4.metal
//  Metal 4.0+ / MPP NAX-accelerated FP16 and BF16 cooperative GEMM for Apple M5+
//  (Apple10 / Neural Accelerators in GPU cores) prefill and linear projections.
//
//  Computes: C = alpha * A @ B^T + beta * C
//
//  Uses Apple's Metal Performance Primitives (`mpp::tensor_ops::matmul2d`) with
//  a 64 x 64 output tile executed cooperatively across 4 simdgroups (128
//  threads). Accumulates in FP32 inside 16 KiB on-chip `threadgroup float` SRAM
//  (preventing catastrophic FP16 rounding drift on large K >= 2048), followed
//  by a coalesced vectorized epilogue casting to `half` / `bfloat`.
//  When `beta == 0.0f`, `C` is never read (safe even if `C` contains NaN or
//  uninitialized data). Also provides Split-K (`tgid.z`) entry points for
//  small-M / narrow-N projections that saturate all 40 M5 Max cores.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

struct MatmulMetal4Params {
    uint M;
    uint N;
    uint K;
    float alpha;
    float beta;
};

struct MatmulSplitKMetal4Params {
    uint M;
    uint N;
    uint K;
    uint splits;
};

template <typename T, typename MatA, typename MatB>
inline void matmul_nt_metal4_tile(
    MatA mA,
    MatB mB,
    device T* C_tile,
    threadgroup float* C_tg,
    int rows,
    int cols,
    int N,
    int K,
    float alpha,
    float beta,
    uint tid
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    if (K == 0) {
        const uint total = uint(rows) * uint(cols);
        for (uint idx = tid; idx < total; idx += 128u) {
            const uint r = idx / uint(cols);
            const uint c = idx % uint(cols);
            device T* dst = C_tile + int64_t(r) * N + int64_t(c);
            *dst = (beta != 0.0f) ? static_cast<T>(beta * static_cast<float>(*dst)) : static_cast<T>(0.0f);
        }
        return;
    }

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    auto mC_tg = metal::tensor<threadgroup float, dyn_ext_t, metal::tensor_inline>(
        C_tg,
        dyn_ext_t(cols, rows),
        strides_t{1, BN});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    op.run(mA, mB, mC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced vectorized `float4 -> vec<T, 4>` store when 4-element aligned.
    const bool vec4_ok = ((N & 3) == 0) && ((cols & 3) == 0)
        && ((reinterpret_cast<ulong>(C_tile) & 7ul) == 0ul);
    if (vec4_ok) {
        const uint cols4 = uint(cols) >> 2u;
        const uint total4 = uint(rows) * cols4;
        for (uint idx = tid; idx < total4; idx += 128u) {
            const uint r = idx / cols4;
            const uint c4 = (idx % cols4) << 2u;
            const float4 v = *reinterpret_cast<threadgroup const float4*>(C_tg + r * BN + c4);
            device vec<T, 4>* dst =
                reinterpret_cast<device vec<T, 4>*>(C_tile + int64_t(r) * N + int64_t(c4));
            if (beta != 0.0f) {
                const float4 prev = float4(*dst);
                *dst = vec<T, 4>(fma(float4(alpha), v, float4(beta) * prev));
            } else if (alpha != 1.0f) {
                *dst = vec<T, 4>(alpha * v);
            } else {
                *dst = vec<T, 4>(v);
            }
        }
    } else {
        const uint total = uint(rows) * uint(cols);
        for (uint idx = tid; idx < total; idx += 128u) {
            const uint r = idx / uint(cols);
            const uint c = idx % uint(cols);
            const float v = C_tg[r * BN + c];
            device T* dst = C_tile + int64_t(r) * N + int64_t(c);
            if (beta != 0.0f) {
                *dst = static_cast<T>(fma(alpha, v, beta * static_cast<float>(*dst)));
            } else if (alpha != 1.0f) {
                *dst = static_cast<T>(alpha * v);
            } else {
                *dst = static_cast<T>(v);
            }
        }
    }
}

template <typename T>
inline void matmul_nt_metal4_impl(
    device const T* A,
    device const T* B,
    device T*       C,
    constant MatmulMetal4Params& params,
    threadgroup float* C_tg,
    uint2 tg_id,
    uint  tid
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using static_ab_ext_t = metal::extents<int32_t, metal::dynamic_extent, BM>;
    using dyn_tensor_t = metal::tensor<device T, dyn_ext_t, metal::tensor_inline>;
    using static_ab_tensor_t = metal::tensor<device T, static_ab_ext_t, metal::tensor_inline>;

    if (int64_t(tg_id.y) * BM >= int64_t(params.M) || int64_t(tg_id.x) * BN >= int64_t(params.N)) {
        return;
    }

    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);

    const int tile_row = static_cast<int>(tg_id.y) * BM;
    const int tile_col = static_cast<int>(tg_id.x) * BN;

    device T* C_tile = C + int64_t(tile_row) * N + tile_col;

    if (tile_row + BM <= M && tile_col + BN <= N) {
        static_ab_tensor_t mA(
            const_cast<device T*>(A) + int64_t(tile_row) * K,
            static_ab_ext_t(K),
            strides_t{1, K});
        static_ab_tensor_t mB(
            const_cast<device T*>(B) + int64_t(tile_col) * K,
            static_ab_ext_t(K),
            strides_t{1, K});
        matmul_nt_metal4_tile<T>(
            mA, mB, C_tile, C_tg, BM, BN, N, K, params.alpha, params.beta, tid);
        return;
    }

    const int rows = min(BM, M - tile_row);
    const int cols = min(BN, N - tile_col);

    dyn_tensor_t mA(
        const_cast<device T*>(A) + int64_t(tile_row) * K,
        dyn_ext_t(K, rows),
        strides_t{1, K});
    dyn_tensor_t mB(
        const_cast<device T*>(B) + int64_t(tile_col) * K,
        dyn_ext_t(K, cols),
        strides_t{1, K});
    matmul_nt_metal4_tile<T>(
        mA, mB, C_tile, C_tg, rows, cols, N, K, params.alpha, params.beta, tid);
}

template <typename T, int BM, int BN>
inline void matmul_splitk_metal4_impl(
    device const T* A,
    device const T* B,
    device float*   Part,
    constant MatmulSplitKMetal4Params& params,
    uint3 tg_id
) {
    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);
    const int splits = max(1, static_cast<int>(params.splits));
    const int sidx = static_cast<int>(tg_id.z);
    const int tile_row = static_cast<int>(tg_id.y) * BM;
    const int tile_col = static_cast<int>(tg_id.x) * BN;
    const int rows = min(BM, M - tile_row);
    const int cols = min(BN, N - tile_col);
    if (rows <= 0 || cols <= 0 || sidx >= splits) {
        return;
    }

    const int k_chunk = K / splits;
    const int k0 = sidx * k_chunk;
    if (k_chunk <= 0) {
        return;
    }

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    auto mA = metal::tensor<device T, dyn_ext_t, metal::tensor_inline>(
        const_cast<device T*>(A) + int64_t(tile_row) * K + k0,
        dyn_ext_t(k_chunk, rows),
        strides_t{1, K});
    auto mB = metal::tensor<device T, dyn_ext_t, metal::tensor_inline>(
        const_cast<device T*>(B) + int64_t(tile_col) * K + k0,
        dyn_ext_t(k_chunk, cols),
        strides_t{1, K});
    device float* dst = Part + int64_t(sidx) * int64_t(M) * int64_t(N);
    auto mC = metal::tensor<device float, dyn_ext_t, metal::tensor_inline>(
        dst + int64_t(tile_row) * N + tile_col,
        dyn_ext_t(cols, rows),
        strides_t{1, N});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    op.run(mA, mB, mC);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void matmul_f16_metal4(
    device const half* A                [[buffer(0)]],   // [M, K] row-major
    device const half* B                [[buffer(1)]],   // [N, K] row-major (transposed on read)
    device half*       C                [[buffer(2)]],   // [M, N] row-major, read-modify-write
    constant MatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    matmul_nt_metal4_impl<half>(A, B, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void matmul_bf16_metal4(
    device const bfloat* A              [[buffer(0)]],   // [M, K] row-major
    device const bfloat* B              [[buffer(1)]],   // [N, K] row-major (transposed on read)
    device bfloat*       C              [[buffer(2)]],   // [M, N] row-major, read-modify-write
    constant MatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    matmul_nt_metal4_impl<bfloat>(A, B, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void matmul_f16_splitk_16x64_metal4(
    device const half* A                     [[buffer(0)]],
    device const half* B                     [[buffer(1)]],
    device float*      Part                  [[buffer(2)]],
    constant MatmulSplitKMetal4Params& params [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]]
) {
    matmul_splitk_metal4_impl<half, 16, 64>(A, B, Part, params, tg_id);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void matmul_bf16_splitk_16x64_metal4(
    device const bfloat* A                   [[buffer(0)]],
    device const bfloat* B                   [[buffer(1)]],
    device float*        Part                [[buffer(2)]],
    constant MatmulSplitKMetal4Params& params [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]]
) {
    matmul_splitk_metal4_impl<bfloat, 16, 64>(A, B, Part, params, tg_id);
}
