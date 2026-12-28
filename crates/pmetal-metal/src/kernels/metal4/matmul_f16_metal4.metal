//  matmul_f16_metal4.metal
//  Metal 4.0+ / MPP NAX-accelerated FP16 and BF16 cooperative GEMM for Apple M5+
//  (Apple10 / Neural Accelerators in GPU cores) prefill and linear projections.
//
//  Computes: C = alpha * A @ B^T + beta * C
//
//  Uses Apple's Metal Performance Primitives (`mpp::tensor_ops::matmul2d`) with
//  a 64 x 64 output tile executed cooperatively across 4 simdgroups (128
//  threads). Interior tiles use static outer extents to eliminate per-K bounds
//  checking, and `alpha == 1.0f && beta == 1.0f` uses `mode::multiply_accumulate`.
//  When `beta == 0.0f`, `C` is never read (safe even if `C` contains NaN or
//  uninitialized data).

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

template <typename T, typename MatA, typename MatB, typename MatC>
inline void matmul_nt_metal4_tile(
    MatA mA,
    MatB mB,
    MatC mC,
    int K,
    float alpha,
    float beta
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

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
        auto outT = op_mac.template get_destination_cooperative_tensor<MatA, MatB, T>();
        outT.load(mC);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = static_cast<float>(outT[i]);
            }
        }
        op_mac.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                outT[i] = static_cast<T>(cT[i]);
            }
        }
        outT.store(mC);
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

    // Accumulate in FP32 to prevent catastrophic rounding drift on large K
    // (e.g. K >= 2048), then cast to T on store.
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

    auto outT = op.template get_destination_cooperative_tensor<MatA, MatB, T>();
    if (beta != 0.0f) {
        outT.load(mC);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                outT[i] = static_cast<T>(alpha * cT[i] + beta * static_cast<float>(outT[i]));
            }
        }
    } else if (alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                outT[i] = static_cast<T>(alpha * cT[i]);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                outT[i] = static_cast<T>(cT[i]);
            }
        }
    }

    outT.store(mC);
}

template <typename T>
inline void matmul_nt_metal4_impl(
    device const T* A,
    device const T* B,
    device T*       C,
    constant MatmulMetal4Params& params,
    uint2 tg_id
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using static_ab_ext_t = metal::extents<int32_t, metal::dynamic_extent, BM>;
    using static_c_ext_t = metal::extents<int32_t, BN, BM>;
    using dyn_tensor_t = metal::tensor<device T, dyn_ext_t, metal::tensor_inline>;
    using static_ab_tensor_t = metal::tensor<device T, static_ab_ext_t, metal::tensor_inline>;
    using static_c_tensor_t = metal::tensor<device T, static_c_ext_t, metal::tensor_inline>;

    if (int64_t(tg_id.y) * BM >= int64_t(params.M) || int64_t(tg_id.x) * BN >= int64_t(params.N)) {
        return;
    }

    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);

    const int tile_row = static_cast<int>(tg_id.y) * BM;
    const int tile_col = static_cast<int>(tg_id.x) * BN;

    // Fast path for interior tiles: static outer extents eliminate per-K bounds checking.
    if (tile_row + BM <= M && tile_col + BN <= N) {
        static_ab_tensor_t mA(
            const_cast<device T*>(A) + int64_t(tile_row) * K,
            static_ab_ext_t(K),
            strides_t{1, K});
        static_ab_tensor_t mB(
            const_cast<device T*>(B) + int64_t(tile_col) * K,
            static_ab_ext_t(K),
            strides_t{1, K});
        static_c_tensor_t mC(
            C + int64_t(tile_row) * N + tile_col,
            static_c_ext_t(),
            strides_t{1, N});
        matmul_nt_metal4_tile<T>(mA, mB, mC, K, params.alpha, params.beta);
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
    dyn_tensor_t mC(
        C + int64_t(tile_row) * N + tile_col,
        dyn_ext_t(cols, rows),
        strides_t{1, N});
    matmul_nt_metal4_tile<T>(mA, mB, mC, K, params.alpha, params.beta);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void matmul_f16_metal4(
    device const half* A                [[buffer(0)]],   // [M, K] row-major
    device const half* B                [[buffer(1)]],   // [N, K] row-major (transposed on read)
    device half*       C                [[buffer(2)]],   // [M, N] row-major, read-modify-write
    constant MatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    matmul_nt_metal4_impl<half>(A, B, C, params, tg_id);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void matmul_bf16_metal4(
    device const bfloat* A              [[buffer(0)]],   // [M, K] row-major
    device const bfloat* B              [[buffer(1)]],   // [N, K] row-major (transposed on read)
    device bfloat*       C              [[buffer(2)]],   // [M, N] row-major, read-modify-write
    constant MatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    matmul_nt_metal4_impl<bfloat>(A, B, C, params, tg_id);
}
