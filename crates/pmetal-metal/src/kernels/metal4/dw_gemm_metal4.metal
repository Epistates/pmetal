//  dw_gemm_metal4.metal
//  Metal 4.0+ / MPP NAX-accelerated fp32 SGEMM for weight gradient accumulation
//  in ANE training on Apple M5+ (Apple10 / Neural Accelerators in GPU cores).
//
//  Computes: C = alpha * A @ B^T + beta * C
//
//  Uses Apple's Metal Performance Primitives (`mpp::tensor_ops::matmul2d`) with
//  a 64 x 64 output tile executed cooperatively across 4 simdgroups (128
//  threads). Interior tiles use static outer extents to eliminate per-K bounds
//  checking. When `beta == 0.0f`, `C` is never read, matching the Metal 3
//  kernel contract.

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
    int K,
    float alpha,
    float beta
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    // Fast path for gradient accumulation (`C += A @ B^T`): use hardware
    // `mode::multiply_accumulate` to eliminate the second 64x64 FP32 `prevT`
    // cooperative tensor and halve accumulator register pressure.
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
        auto cT = op_mac.template get_destination_cooperative_tensor<MatA, MatB, float>();
        cT.load(mC);
        op_mac.run(mA, mB, cT);
        cT.store(mC);
        return;
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    auto cT = op.template get_destination_cooperative_tensor<MatA, MatB, float>();
    if (K == 0) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }
    } else {
        op.run(mA, mB, cT);
    }

    if (beta != 0.0f) {
        auto prevT = op.template get_destination_cooperative_tensor<MatA, MatB, float>();
        prevT.load(mC);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = alpha * cT[i] + beta * prevT[i];
            }
        }
    } else if (alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = alpha * cT[i];
            }
        }
    }

    cT.store(mC);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void dw_gemm_accum_metal4(
    device const float* A         [[buffer(0)]],   // [M, K] row-major
    device const float* B         [[buffer(1)]],   // [N, K] row-major (transposed on read)
    device float*       C         [[buffer(2)]],   // [M, N] row-major, read-modify-write
    constant DwGemmParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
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

    // Fast path for interior tiles: static outer extents eliminate per-K bounds checking.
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
            C + int64_t(tile_row) * N + tile_col,
            static_c_ext_t(),
            strides_t{1, N});
        dw_gemm_accum_tile(mA, mB, mC, K, params.alpha, params.beta);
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
        C + int64_t(tile_row) * N + tile_col,
        dyn_ext_t(cols, rows),
        strides_t{1, N});
    dw_gemm_accum_tile(mA, mB, mC, K, params.alpha, params.beta);
}
