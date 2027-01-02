//  dw_gemm_metal4.metal
//  Metal 4.0+ / MPP NAX-accelerated fp32 SGEMM for weight gradient accumulation
//  in ANE training on Apple M5+ (Apple10 / Neural Accelerators in GPU cores).
//
//  Computes: C = alpha * A @ B^T + beta * C
//
//  Uses Apple's Metal Performance Primitives (`mpp::tensor_ops::matmul2d`) with
//  a 64 x 64 output tile executed cooperatively across 4 simdgroups (128
//  threads). Fast paths (`alpha == 1 && beta == 0` and `alpha == 1 && beta == 1`)
//  write directly to device memory with zero threadgroup SRAM; general
//  `(alpha, beta)` stages through 16 KiB `threadgroup float C_tg[64 * 64]` with
//  a coalesced `float4` epilogue so every kernel lowers cleanly offline via
//  `metal-tt` to both Apple9 (M4) and Apple10 (M5) machine code.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

struct DwGemmParams {
    uint M;
    uint N;
    uint K;
    float alpha;
    float beta;
};

template <typename MatA, typename MatB, typename MatC>
inline void dw_gemm_accum_tile(
    MatA mA,
    MatB mB,
    MatC mC,
    device float* C_tile,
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

    // Fast path 1: pure gradient accumulation `C += A @ B^T`.
    if (alpha == 1.0f && beta == 1.0f) {
        if (K == 0) {
            return;
        }
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            BM,
            BN,
            static_cast<int>(metal::dynamic_extent),
            /*transpose_left=*/false,
            /*transpose_right=*/true,
            /*relaxed_precision=*/false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mac, metal::execution_simdgroups<4>> op_mac;
        op_mac.run(mA, mB, mC);
        return;
    }

    // Fast path 2: overwrite `C = A @ B^T` without reading C.
    if (alpha == 1.0f && beta == 0.0f && K > 0) {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            BM,
            BN,
            static_cast<int>(metal::dynamic_extent),
            /*transpose_left=*/false,
            /*transpose_right=*/true,
            /*relaxed_precision=*/false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        mpp::tensor_ops::matmul2d<desc_mul, metal::execution_simdgroups<4>> op_mul;
        op_mul.run(mA, mB, mC);
        return;
    }

    // General `(alpha, beta)` or `K == 0`: compute tile into on-chip
    // `threadgroup float C_tg[BM * BN]` (16 KiB) and apply coalesced epilogue.
    if (K == 0) {
        for (uint idx = tid; idx < uint(rows * cols); idx += 128u) {
            uint r = idx / uint(cols);
            uint c = idx % uint(cols);
            device float* dst = C_tile + int64_t(r) * N + int64_t(c);
            *dst = (beta != 0.0f) ? (beta * (*dst)) : 0.0f;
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

    const bool vec4_ok = ((N & 3) == 0) && ((cols & 3) == 0);
    if (vec4_ok) {
        const uint cols4 = uint(cols) >> 2u;
        const uint total4 = uint(rows) * cols4;
        for (uint idx = tid; idx < total4; idx += 128u) {
            const uint r = idx / cols4;
            const uint c4 = (idx % cols4) << 2u;
            const float4 v = *reinterpret_cast<threadgroup const float4*>(C_tg + r * BN + c4);
            device float4* dst = reinterpret_cast<device float4*>(C_tile + int64_t(r) * N + int64_t(c4));
            if (beta != 0.0f) {
                *dst = fma(float4(alpha), v, float4(beta) * (*dst));
            } else {
                *dst = alpha * v;
            }
        }
    } else {
        const uint total = uint(rows) * uint(cols);
        for (uint idx = tid; idx < total; idx += 128u) {
            const uint r = idx / uint(cols);
            const uint c = idx % uint(cols);
            const float v = C_tg[r * BN + c];
            device float* dst = C_tile + int64_t(r) * N + int64_t(c);
            *dst = (beta != 0.0f) ? fma(alpha, v, beta * (*dst)) : (alpha * v);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void dw_gemm_accum_metal4(
    device const float* A         [[buffer(0)]],   // [M, K] row-major
    device const float* B         [[buffer(1)]],   // [N, K] row-major (transposed on read)
    device float*       C         [[buffer(2)]],   // [M, N] row-major, read-modify-write
    constant DwGemmParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using static_ab_ext_t = metal::extents<int32_t, metal::dynamic_extent, BM>;
    using static_c_ext_t = metal::extents<int32_t, BN, BM>;
    using dyn_tensor_t = metal::tensor<device float, dyn_ext_t, metal::tensor_inline>;
    using static_ab_tensor_t = metal::tensor<device float, static_ab_ext_t, metal::tensor_inline>;
    using static_c_tensor_t = metal::tensor<device float, static_c_ext_t, metal::tensor_inline>;

    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);

    const int tile_row = static_cast<int>(tg_id.y) * BM;
    const int tile_col = static_cast<int>(tg_id.x) * BN;
    if (tile_row >= M || tile_col >= N) {
        return;
    }

    threadgroup float C_tg[BM * BN];
    device float* C_tile = C + int64_t(tile_row) * N + tile_col;

    if (tile_row + BM <= M && tile_col + BN <= N) {
        static_ab_tensor_t mA(
            const_cast<device float*>(A) + int64_t(tile_row) * K,
            static_ab_ext_t(K),
            strides_t{1, K});
        static_ab_tensor_t mB(
            const_cast<device float*>(B) + int64_t(tile_col) * K,
            static_ab_ext_t(K),
            strides_t{1, K});
        static_c_tensor_t mC(
            C_tile,
            static_c_ext_t(),
            strides_t{1, N});
        dw_gemm_accum_tile(
            mA, mB, mC, C_tile, C_tg, BM, BN, N, K, params.alpha, params.beta, tid);
        return;
    }

    const int rows = min(BM, M - tile_row);
    const int cols = min(BN, N - tile_col);

    dyn_tensor_t mA(
        const_cast<device float*>(A) + int64_t(tile_row) * K,
        dyn_ext_t(K, rows),
        strides_t{1, K});
    dyn_tensor_t mB(
        const_cast<device float*>(B) + int64_t(tile_col) * K,
        dyn_ext_t(K, cols),
        strides_t{1, K});
    dyn_tensor_t mC(
        C_tile,
        dyn_ext_t(cols, rows),
        strides_t{1, N});
    dw_gemm_accum_tile(
        mA, mB, mC, C_tile, C_tg, rows, cols, N, K, params.alpha, params.beta, tid);
}
