//  matmul_f16_metal4.metal
//  Metal 4.0 / MPP NAX-accelerated FP16 and BF16 cooperative GEMM for Apple M5+
//  (Apple10 / Neural Accelerators in GPU cores) prefill and linear projections.
//
//  Computes: C = alpha * A @ B^T + beta * C
//
//  Uses Apple's Metal Performance Primitives (`mpp::tensor_ops::matmul2d`) with
//  a 64 x 64 output tile executed cooperatively across 4 simdgroups (128
//  threads). Follows the exact descriptor, `metal::tensor_inline`, and edge
//  bounds-guard conventions of `dw_gemm_metal4.metal`. When `beta == 0.0f`,
//  `C` is never read (safe even if `C` contains NaN or uninitialized data).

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

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using tensor_t = metal::tensor<device T, extents_t, metal::tensor_inline>;

    if (int64_t(tg_id.y) * BM >= int64_t(params.M) || int64_t(tg_id.x) * BN >= int64_t(params.N)) {
        return;
    }

    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);

    const int tile_row = static_cast<int>(tg_id.y) * BM;
    const int tile_col = static_cast<int>(tg_id.x) * BN;

    const int rows = min(BM, M - tile_row);
    const int cols = min(BN, N - tile_col);

    tensor_t mC(
        C + int64_t(tile_row) * N + tile_col,
        extents_t(cols, rows),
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

    // Accumulate in FP32 to prevent catastrophic rounding drift on large K
    // (e.g. K >= 2048), then cast to T on store.
    auto cT = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, float>();
    if (K == 0) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }
    } else {
        tensor_t mA(
            const_cast<device T*>(A) + int64_t(tile_row) * K,
            extents_t(K, rows),
            strides_t{1, K});
        tensor_t mB(
            const_cast<device T*>(B) + int64_t(tile_col) * K,
            extents_t(K, cols),
            strides_t{1, K});
        op.run(mA, mB, cT);
    }

    auto outT = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, T>();
    const float alpha = params.alpha;
    const float beta = params.beta;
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
