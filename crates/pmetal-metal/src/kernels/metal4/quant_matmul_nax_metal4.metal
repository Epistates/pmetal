//  quant_matmul_nax_metal4.metal
//  Metal 4.0 / 4.1 MPP NAX-accelerated quantized prefill GEMM kernels for
//  Apple M5+ (Apple10 / Neural Accelerators in GPU cores).
//
//  Computes: C = alpha * A @ B^T + beta * C
//    - A: [M, K] row-major activation matrix (`half` or `bfloat`)
//    - B: [N, K] row-major packed quantized weights (transposed on read)
//         with row stride `b_stride_elems` (>= K)
//    - C: [M, N] row-major output matrix (`half` or `bfloat`)
//
//  Hardware support:
//    - MSL 4.0+: native `uint4b_format` and `int4b_format`
//                with left=`half`|`bfloat`, accumulator=`float`, `K % 32 == 0`.
//    - MSL 4.1+: native `uint2b_format` and `int2b_format`,
//                native MXFP4 (`metal_fp4_e2m1_format` +
//                `tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>`,
//                requiring `K % 32 == 0` and 128-byte row stride),
//                and native FP8 (`metal_fp8_e4m3_format`, `metal_fp8_e5m2_format`,
//                left=`half` only per MPP type table).
//
//  All kernels use `mpp::tensor_ops::matmul2d` over `64 x 64` output tiles
//  executed cooperatively across `execution_simdgroups<4>` (128 threads),
//  accumulating in FP32 and casting to `OutT` on store.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

struct QuantMatmulMetal4Params {
    uint M;
    uint N;
    uint K;
    uint b_stride_elems;
    float alpha;
    float beta;
};

template <typename ActT, typename MatA, typename MatB, typename MatC>
inline void quant_matmul_epilogue(
    MatA mA,
    MatB mB,
    MatC mC,
    int K,
    float alpha,
    float beta
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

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

    auto outT = op.template get_destination_cooperative_tensor<MatA, MatB, ActT>();
    if (beta != 0.0f) {
        outT.load(mC);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                outT[i] = static_cast<ActT>(alpha * cT[i] + beta * static_cast<float>(outT[i]));
            }
        }
    } else if (alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                outT[i] = static_cast<ActT>(alpha * cT[i]);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                outT[i] = static_cast<ActT>(cT[i]);
            }
        }
    }

    outT.store(mC);
}

template <typename ActT, typename WeightFmt, int BitsPerElem>
inline void quant_matmul_singleplane_impl(
    device const ActT*                 A,
    device const uchar*                B,
    device ActT*                       C,
    constant QuantMatmulMetal4Params&  params,
    uint2 tg_id
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    if (int64_t(tg_id.y) * BM >= int64_t(params.M) || int64_t(tg_id.x) * BN >= int64_t(params.N)) {
        return;
    }

    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);
    const int b_stride_elems = static_cast<int>(params.b_stride_elems);
    const int64_t b_stride_bytes = (int64_t(b_stride_elems) * BitsPerElem) / 8;

    const int tile_row = static_cast<int>(tg_id.y) * BM;
    const int tile_col = static_cast<int>(tg_id.x) * BN;

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using static_ab_ext_t = metal::extents<int32_t, metal::dynamic_extent, BM>;
    using static_c_ext_t = metal::extents<int32_t, BN, BM>;

    using dyn_a_t = metal::tensor<device ActT, dyn_ext_t, metal::tensor_inline>;
    using dyn_b_t = metal::tensor<device WeightFmt, dyn_ext_t, metal::tensor_inline>;
    using dyn_c_t = metal::tensor<device ActT, dyn_ext_t, metal::tensor_inline>;
    using static_a_t = metal::tensor<device ActT, static_ab_ext_t, metal::tensor_inline>;
    using static_b_t = metal::tensor<device WeightFmt, static_ab_ext_t, metal::tensor_inline>;
    using static_c_t = metal::tensor<device ActT, static_c_ext_t, metal::tensor_inline>;

    device uchar* b_tile_ptr = const_cast<device uchar*>(B) + int64_t(tile_col) * b_stride_bytes;

    if (tile_row + BM <= M && tile_col + BN <= N) {
        static_a_t mA(
            const_cast<device ActT*>(A) + int64_t(tile_row) * K,
            static_ab_ext_t(K),
            strides_t{1, K});
        static_b_t mB(
            b_tile_ptr,
            static_ab_ext_t(K),
            strides_t{1, b_stride_elems});
        static_c_t mC(
            C + int64_t(tile_row) * N + tile_col,
            static_c_ext_t(),
            strides_t{1, N});
        quant_matmul_epilogue<ActT>(mA, mB, mC, K, params.alpha, params.beta);
        return;
    }

    const int rows = min(BM, M - tile_row);
    const int cols = min(BN, N - tile_col);

    dyn_a_t mA(
        const_cast<device ActT*>(A) + int64_t(tile_row) * K,
        dyn_ext_t(K, rows),
        strides_t{1, K});
    dyn_b_t mB(
        b_tile_ptr,
        dyn_ext_t(K, cols),
        strides_t{1, b_stride_elems});
    dyn_c_t mC(
        C + int64_t(tile_row) * N + tile_col,
        dyn_ext_t(cols, rows),
        strides_t{1, N});
    quant_matmul_epilogue<ActT>(mA, mB, mC, K, params.alpha, params.beta);
}

// ============================================================================
// MSL 4.0+: native INT4 / UINT4 matmul2d
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_u4_f16_metal4(
    device const half*                A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device half*                      C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_singleplane_impl<half, uint4b_format, 4>(A, B, C, params, tg_id);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_i4_f16_metal4(
    device const half*                A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device half*                      C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_singleplane_impl<half, int4b_format, 4>(A, B, C, params, tg_id);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_u4_bf16_metal4(
    device const bfloat*              A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device bfloat*                    C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_singleplane_impl<bfloat, uint4b_format, 4>(A, B, C, params, tg_id);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_i4_bf16_metal4(
    device const bfloat*              A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device bfloat*                    C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_singleplane_impl<bfloat, int4b_format, 4>(A, B, C, params, tg_id);
}

// ============================================================================
// MSL 4.1+: native INT2 / UINT2, MXFP4 (multiplane UE8M0), and FP8 matmul2d
// ============================================================================
#if __METAL_VERSION__ >= 410

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_u2_f16_metal4(
    device const half*                A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device half*                      C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_singleplane_impl<half, uint2b_format, 2>(A, B, C, params, tg_id);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_i2_f16_metal4(
    device const half*                A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device half*                      C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_singleplane_impl<half, int2b_format, 2>(A, B, C, params, tg_id);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_u2_bf16_metal4(
    device const bfloat*              A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device bfloat*                    C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_singleplane_impl<bfloat, uint2b_format, 2>(A, B, C, params, tg_id);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_i2_bf16_metal4(
    device const bfloat*              A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device bfloat*                    C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_singleplane_impl<bfloat, int2b_format, 2>(A, B, C, params, tg_id);
}

// MXFP4 (E2M1 data + UE8M0 blockwise scale plane with block size 32 along K).
// Left operand MUST be `half` (not `bfloat`) per MPP matmul2d type rules.
// Host must ensure `K % 32 == 0` and `(b_stride_elems / 2) % 128 == 0` (i.e. 128-byte row stride).
[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_mxfp4_f16_metal4(
    device const half*                A        [[buffer(0)]],
    device const uchar*               B_data   [[buffer(1)]],
    device const uchar*               B_scales [[buffer(2)]],
    device half*                      C        [[buffer(3)]],
    constant QuantMatmulMetal4Params& params   [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    if (int64_t(tg_id.y) * BM >= int64_t(params.M) || int64_t(tg_id.x) * BN >= int64_t(params.N)) {
        return;
    }

    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);
    const int b_stride_elems = static_cast<int>(params.b_stride_elems);
    const int64_t b_data_stride_bytes = int64_t(b_stride_elems) / 2;
    const int64_t b_scale_stride_bytes = int64_t(b_stride_elems) / 32;

    const int tile_row = static_cast<int>(tg_id.y) * BM;
    const int tile_col = static_cast<int>(tg_id.x) * BN;

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using static_ab_ext_t = metal::extents<int32_t, metal::dynamic_extent, BM>;
    using static_c_ext_t = metal::extents<int32_t, BN, BM>;
    using scale_plane_t = metal::tensor_blockwise<
        metal::tensor_plane_scales,
        device metal_fp8_ue8m0_format,
        32,
        1>;

    device uchar* b_data_tile = const_cast<device uchar*>(B_data) + int64_t(tile_col) * b_data_stride_bytes;
    device uchar* b_scale_tile = const_cast<device uchar*>(B_scales) + int64_t(tile_col) * b_scale_stride_bytes;
    scale_plane_t scale_plane(b_scale_tile);

    if (tile_row + BM <= M && tile_col + BN <= N) {
        using static_a_t = metal::tensor<device half, static_ab_ext_t, metal::tensor_inline>;
        using static_b_t = metal::tensor<
            device metal_fp4_e2m1_format,
            static_ab_ext_t,
            metal::tensor_inline,
            scale_plane_t>;
        using static_c_t = metal::tensor<device half, static_c_ext_t, metal::tensor_inline>;

        static_a_t mA(
            const_cast<device half*>(A) + int64_t(tile_row) * K,
            static_ab_ext_t(K),
            strides_t{1, K});
        static_b_t mB(
            b_data_tile,
            static_ab_ext_t(K),
            strides_t{1, b_stride_elems},
            scale_plane);
        static_c_t mC(
            C + int64_t(tile_row) * N + tile_col,
            static_c_ext_t(),
            strides_t{1, N});
        quant_matmul_epilogue<half>(mA, mB, mC, K, params.alpha, params.beta);
        return;
    }

    const int rows = min(BM, M - tile_row);
    const int cols = min(BN, N - tile_col);

    using dyn_a_t = metal::tensor<device half, dyn_ext_t, metal::tensor_inline>;
    using dyn_b_t = metal::tensor<
        device metal_fp4_e2m1_format,
        dyn_ext_t,
        metal::tensor_inline,
        scale_plane_t>;
    using dyn_c_t = metal::tensor<device half, dyn_ext_t, metal::tensor_inline>;

    dyn_a_t mA(
        const_cast<device half*>(A) + int64_t(tile_row) * K,
        dyn_ext_t(K, rows),
        strides_t{1, K});
    dyn_b_t mB(
        b_data_tile,
        dyn_ext_t(K, cols),
        strides_t{1, b_stride_elems},
        scale_plane);
    dyn_c_t mC(
        C + int64_t(tile_row) * N + tile_col,
        dyn_ext_t(cols, rows),
        strides_t{1, N});
    quant_matmul_epilogue<half>(mA, mB, mC, K, params.alpha, params.beta);
}

// Native FP8 (E4M3 / E5M2). Left operand MUST be `half` (not `bfloat`).
[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_fp8_e4m3_f16_metal4(
    device const half*                A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device half*                      C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_singleplane_impl<half, metal_fp8_e4m3_format, 8>(A, B, C, params, tg_id);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_fp8_e5m2_f16_metal4(
    device const half*                A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device half*                      C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_singleplane_impl<half, metal_fp8_e5m2_format, 8>(A, B, C, params, tg_id);
}

#endif // __METAL_VERSION__ >= 410
