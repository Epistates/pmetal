//  lora_backward_metal4.metal
//  Metal 4.0 / MPP NAX-accelerated fp32 GEMM kernels for fused LoRA backward:
//
//    1. H  = X @ A^T               (lora_gemm_nt_metal4: A=[N, D_in],  B=[R, D_in],  C=[N, R])
//    2. dH = scale * dY @ B        (lora_gemm_nn_metal4: A=[N, D_out], B=[D_out, R], C=[N, R])
//    3. dB = scale * dY^T @ H + β  (lora_gemm_tn_metal4: A=[N, D_out], B=[N, R],     C=[D_out, R])
//    4. dA = dH^T @ X + β          (lora_gemm_tn_metal4: A=[N, R],     B=[N, D_in],  C=[R, D_in])
//
//  All three variants execute 64 x 64 cooperative tiles on Apple Silicon's
//  Metal Performance Primitives (`mpp::tensor_ops::matmul2d`) across 4
//  simdgroups (128 threads), encoding cleanly into a single BatchedCommandBuffer
//  with zero host synchronization between ops.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

struct LoraGemmParams {
    uint M;
    uint N;
    uint K;
    float alpha;
    float beta;
};

/// C[M, N] = alpha * A[M, K] @ B[K, N] + beta * C[M, N]
[[kernel, max_total_threads_per_threadgroup(128)]]
void lora_gemm_nn_metal4(
    device const float* A           [[buffer(0)]],
    device const float* B           [[buffer(1)]],
    device float*       C           [[buffer(2)]],
    constant LoraGemmParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;

    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);

    const int tile_row = static_cast<int>(tg_id.y) * BM;
    const int tile_col = static_cast<int>(tg_id.x) * BN;
    if (tile_row >= M || tile_col >= N) {
        return;
    }

    const int rows = min(BM, M - tile_row);
    const int cols = min(BN, N - tile_col);

    // A: [M, K] row-major -> fast dim = K (stride 1), slow dim = rows (stride K)
    tensor_t mA(
        const_cast<device float*>(A) + int64_t(tile_row) * K,
        extents_t(K, rows),
        strides_t{1, K});
    // B: [K, N] row-major -> fast dim = cols (stride 1), slow dim = K (stride N)
    tensor_t mB(
        const_cast<device float*>(B) + tile_col,
        extents_t(cols, K),
        strides_t{1, N});
    // C: [M, N] row-major -> fast dim = cols (stride 1), slow dim = rows (stride N)
    tensor_t mC(
        C + int64_t(tile_row) * N + tile_col,
        extents_t(cols, rows),
        strides_t{1, N});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/false,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    auto cT = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, float>();
    op.run(mA, mB, cT);

    const float alpha = params.alpha;
    const float beta = params.beta;
    if (beta != 0.0f) {
        auto prevT = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, float>();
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

/// C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
[[kernel, max_total_threads_per_threadgroup(128)]]
void lora_gemm_nt_metal4(
    device const float* A           [[buffer(0)]],
    device const float* B           [[buffer(1)]],
    device float*       C           [[buffer(2)]],
    constant LoraGemmParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;

    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);

    const int tile_row = static_cast<int>(tg_id.y) * BM;
    const int tile_col = static_cast<int>(tg_id.x) * BN;
    if (tile_row >= M || tile_col >= N) {
        return;
    }

    const int rows = min(BM, M - tile_row);
    const int cols = min(BN, N - tile_col);

    tensor_t mA(
        const_cast<device float*>(A) + int64_t(tile_row) * K,
        extents_t(K, rows),
        strides_t{1, K});
    tensor_t mB(
        const_cast<device float*>(B) + int64_t(tile_col) * K,
        extents_t(K, cols),
        strides_t{1, K});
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

    auto cT = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, float>();
    op.run(mA, mB, cT);

    const float alpha = params.alpha;
    const float beta = params.beta;
    if (beta != 0.0f) {
        auto prevT = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, float>();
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

/// C[M, N] = alpha * A[K, M]^T @ B[K, N] + beta * C[M, N]
[[kernel, max_total_threads_per_threadgroup(128)]]
void lora_gemm_tn_metal4(
    device const float* A           [[buffer(0)]],
    device const float* B           [[buffer(1)]],
    device float*       C           [[buffer(2)]],
    constant LoraGemmParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;

    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);

    const int tile_row = static_cast<int>(tg_id.y) * BM;
    const int tile_col = static_cast<int>(tg_id.x) * BN;
    if (tile_row >= M || tile_col >= N) {
        return;
    }

    const int rows = min(BM, M - tile_row);
    const int cols = min(BN, N - tile_col);

    // A: [K, M] row-major, transposed on read -> fast dim = rows (stride 1), slow dim = K (stride M)
    tensor_t mA(
        const_cast<device float*>(A) + tile_row,
        extents_t(rows, K),
        strides_t{1, M});
    // B: [K, N] row-major -> fast dim = cols (stride 1), slow dim = K (stride N)
    tensor_t mB(
        const_cast<device float*>(B) + tile_col,
        extents_t(cols, K),
        strides_t{1, N});
    // C: [M, N] row-major -> fast dim = cols (stride 1), slow dim = rows (stride N)
    tensor_t mC(
        C + int64_t(tile_row) * N + tile_col,
        extents_t(cols, rows),
        strides_t{1, N});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/true,
        /*transpose_right=*/false,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    auto cT = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, float>();
    op.run(mA, mB, cT);

    const float alpha = params.alpha;
    const float beta = params.beta;
    if (beta != 0.0f) {
        auto prevT = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, float>();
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
