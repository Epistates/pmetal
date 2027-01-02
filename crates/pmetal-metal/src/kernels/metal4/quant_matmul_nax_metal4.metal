//  quant_matmul_nax_metal4.metal
//  Metal 4.0 / 4.1 MPP NAX Powerhouse Quantized Prefill, Split-K, SmoothQuant,
//  and Fused SwiGLU Kernels for Apple M5+ (Apple10 / Neural Accelerators).
//
//  Complete SOTA coverage:
//    1. MSL 4.0+: native `uint4b_format` & `int4b_format` W4A16 GEMMs (`half` / `bfloat`).
//    2. MSL 4.1+:
//       - Native `uint2b_format`, `int2b_format`, `MXFP4` (E2M1 + UE8M0 scale plane),
//         and `FP8` (`metal_fp8_e4m3_format`, `metal_fp8_e5m2_format`) W{2,4,8}A16 GEMMs.
//       - Dynamic activation quantization & online SmoothQuant (`alpha = 0.45`):
//         `quant_act_i8_metal4`, `quant_act_smooth_scales_metal4`,
//         `quant_act_fp8_e4m3_metal4`, `quant_act_mxfp4_metal4`.
//       - 120-TOPS `W8A8` (`int8_t x int8_t -> int32_t`) + Split-K (`tgid.z`)
//         in 64x64 and 16x64 tiles.
//       - 90-TOPS `W4A8` (`int8_t x int4b_format -> int32_t`) + Split-K (`tgid.z`)
//         in 64x64 and 16x64 tiles.
//       - 120-TOPS SmoothQuant `W4I8` (double-buffered affine U4 + channel scale
//         folding -> `int8_t x int8_t -> int32_t`) + Split-K (`tgid.z`) in 64x64
//         and 16x64 tiles.
//       - `W8A8 FP8xFP8` (`metal_fp8_e4m3_format x metal_fp8_e4m3_format -> float`)
//         and native `MXFP4xMXFP4` (dual UE8M0 blockwise scale planes) + Split-K.
//       - Split-K partial-sum reductions (`quant_reduce_splitk_metal4`,
//         `quant_reduce_splitk_swiglu_metal4`).
//       - Fused NAX SwiGLU (`quant_matmul_nax_swiglu_*`): computes Gate and Up
//         tiles on-chip and writes `silu(gate) * up` in a single pass with zero
//         intermediate global-memory round-trip (F16, BF16, MXFP4, FP8xFP8,
//         W8A8 INT8, W4A8 INT8xINT4, plus Split-K parallel Gate+Up!).
//
//  Every `matmul2d` kernel targets concrete on-chip `threadgroup` or `device`
//  tensors so 100% of kernels lower cleanly offline via `metal-tt` to Apple9
//  (M4) and Apple10 (M5 / `applegpu_g17*`) machine code with zero `Max Unstruct ID`
//  warnings.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#if __METAL_VERSION__ >= 410 && defined(__HAVE_PACKED_NUMERIC__)
#include <metal_packed_numeric>
#endif

using namespace metal;

// Legacy single-plane / MXFP4 W4A16 parameter struct (ABI preserved).
struct QuantMatmulMetal4Params {
    uint M;
    uint N;
    uint K;
    uint b_stride_elems;
    float alpha;
    float beta;
};

// Dynamic activation quantization & online SmoothQuant calibration parameters.
struct QuantActMetal4Params {
    uint M;
    uint K;
    uint x_f16;
    uint use_smooth;
    uint group_size;
    float smooth_alpha;
};

// Unified Metal 4.1 NAX GEMM / Split-K / Fused SwiGLU parameters.
struct QuantMatmulNaxParams {
    uint M;
    uint N;
    uint K;
    uint b_stride_elems;
    uint splits;
    uint out_f16;
    float alpha;
    float beta;
};

// SmoothQuant W4I8 (affine U4 + channel smoothing -> 120-TOPS INT8xINT8 NAX) parameters.
struct SmoothW4I8Params {
    uint M;
    uint N;
    uint K;
    uint group_size;
    uint splits;
    uint out_f16;
    uint scales_bf16;
    float alpha;
};

// Split-K partial-sum reduction parameters (standard GEMM & fused SwiGLU).
struct SplitKReduceParams {
    uint M;
    uint N;
    uint splits;
    uint out_f16;
    uint has_sa;
    uint has_sw;
    float alpha;
    float beta;
};

// ============================================================================
// Common On-Chip Helpers (SiLU, FP8 E4M3FN, FP4 E2M1, UE8M0, Output Stores)
// ============================================================================

inline float nax_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline void nax_store_scalar(device uchar* C, int64_t idx, float v, uint out_f16) {
    if (out_f16 != 0u) {
        reinterpret_cast<device half*>(C)[idx] = half(clamp(v, -65504.0f, 65504.0f));
    } else {
        reinterpret_cast<device float*>(C)[idx] = v;
    }
}

inline void nax_store_vec4(device uchar* C, int64_t elem_off, float4 v, uint out_f16) {
    if (out_f16 != 0u) {
        *reinterpret_cast<device half4*>(reinterpret_cast<device half*>(C) + elem_off) =
            half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
    } else {
        *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(C) + elem_off) = v;
    }
}

inline float4 nax_load_vec4(device const uchar* C, int64_t elem_off, uint is_f16) {
    if (is_f16 != 0u) {
        return float4(*reinterpret_cast<device const half4*>(
            reinterpret_cast<device const half*>(C) + elem_off));
    }
    return *reinterpret_cast<device const float4*>(
        reinterpret_cast<device const float*>(C) + elem_off);
}

inline float nax_load_scalar(device const uchar* C, int64_t elem_off, uint is_f16) {
    if (is_f16 != 0u) {
        return float(reinterpret_cast<device const half*>(C)[elem_off]);
    }
    return reinterpret_cast<device const float*>(C)[elem_off];
}

// Convert FP32 -> OCP UE8M0 scale exponent byte (ceiling power of two).
inline uchar nax_f32_to_ue8m0_ceil(float v) {
    if (!(v > 0.0f)) {
        return 0u;
    }
    uint bits = as_type<uint>(v);
    uint exp = (bits >> 23u) & 0xFFu;
    uint mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) {
        exp += 1u;
    }
    return uchar(min(exp, 254u));
}

inline float nax_ue8m0_to_float(uchar e) {
    return (e == 0u) ? 5.87747175e-39f : as_type<float>(uint(e) << 23u);
}

// Exact OCP FP8 E4M3FN encoder (range [-448, +448], bias 7, no inf, 0x7F/0xFF=NaN).
inline uchar nax_encode_fp8_e4m3(float x) {
    uint sign = (as_type<uint>(x) >> 24u) & 0x80u;
    float ax = fabs(x);
    if (ax >= 448.0f) {
        return uchar(sign | 0x7Eu);
    }
    if (ax < 0.0009765625f) { // < 2^-10 (half of min subnormal 2^-9)
        return uchar(sign);
    }
    if (ax < 0.015625f) { // subnormal (< 2^-6): steps of 2^-9
        uint m = uint(clamp(rint(ax * 512.0f), 0.0f, 7.0f));
        return uchar(sign | m);
    }
    uint fbits = as_type<uint>(ax);
    int exp = int((fbits >> 23u) & 0xFFu) - 127 + 7;
    uint mant = fbits & 0x7FFFFFu;
    // Round to nearest-even on top 3 mantissa bits.
    uint round_bit = (mant >> 19u) & 1u;
    uint sticky = ((mant & 0x7FFFFu) != 0u) ? 1u : 0u;
    uint m3 = mant >> 20u;
    if (round_bit != 0u && ((m3 & 1u) != 0u || sticky != 0u)) {
        m3 += 1u;
        if (m3 == 8u) {
            m3 = 0u;
            exp += 1;
        }
    }
    if (exp >= 15 && m3 >= 7u) {
        return uchar(sign | 0x7Eu); // saturate to max finite 448.0
    }
    if (exp <= 0) {
        return uchar(sign);
    }
    return uchar(sign | (uint(exp) << 3u) | (m3 & 7u));
}

// Exact OCP FP4 E2M1 encoder ({0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} with sign bit 3).
inline uchar nax_encode_fp4_e2m1(float x) {
    uchar sign = (as_type<uint>(x) >> 28u) & 8u;
    float ax = fabs(x);
    uchar mag;
    if      (ax < 0.25f) mag = 0u; // 0.0
    else if (ax < 0.75f) mag = 1u; // 0.5
    else if (ax < 1.25f) mag = 2u; // 1.0
    else if (ax < 1.75f) mag = 3u; // 1.5
    else if (ax < 2.50f) mag = 4u; // 2.0
    else if (ax < 3.50f) mag = 5u; // 3.0
    else if (ax < 5.00f) mag = 6u; // 4.0
    else                 mag = 7u; // 6.0
    return sign | mag;
}

inline float nax_unpack_scale_bias(ushort bits, uint is_bf16) {
    if (is_bf16 != 0u) {
        return as_type<float>(uint(bits) << 16u);
    }
    return float(as_type<half>(bits));
}

// ============================================================================
// Coalesced On-Chip Epilogue for Existing Single-Plane & MXFP4 W{2,4,8}A16 GEMMs
// ============================================================================

template <typename ActT, typename MatA, typename MatB>
inline void quant_matmul_epilogue(
    MatA mA,
    MatB mB,
    device ActT* C_tile,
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
            device ActT* dst = C_tile + int64_t(r) * N + int64_t(c);
            *dst = (beta != 0.0f) ? static_cast<ActT>(beta * static_cast<float>(*dst)) : static_cast<ActT>(0.0f);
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

    const bool vec4_ok = ((N & 3) == 0) && ((cols & 3) == 0)
        && ((reinterpret_cast<ulong>(C_tile) & 7ul) == 0ul);
    if (vec4_ok) {
        const uint cols4 = uint(cols) >> 2u;
        const uint total4 = uint(rows) * cols4;
        for (uint idx = tid; idx < total4; idx += 128u) {
            const uint r = idx / cols4;
            const uint c4 = (idx % cols4) << 2u;
            const float4 v = *reinterpret_cast<threadgroup const float4*>(C_tg + r * BN + c4);
            device vec<ActT, 4>* dst =
                reinterpret_cast<device vec<ActT, 4>*>(C_tile + int64_t(r) * N + int64_t(c4));
            if (beta != 0.0f) {
                *dst = vec<ActT, 4>(fma(float4(alpha), v, float4(beta) * float4(*dst)));
            } else if (alpha != 1.0f) {
                *dst = vec<ActT, 4>(alpha * v);
            } else {
                *dst = vec<ActT, 4>(v);
            }
        }
    } else {
        const uint total = uint(rows) * uint(cols);
        for (uint idx = tid; idx < total; idx += 128u) {
            const uint r = idx / uint(cols);
            const uint c = idx % uint(cols);
            const float v = C_tg[r * BN + c];
            device ActT* dst = C_tile + int64_t(r) * N + int64_t(c);
            if (beta != 0.0f) {
                *dst = static_cast<ActT>(fma(alpha, v, beta * static_cast<float>(*dst)));
            } else if (alpha != 1.0f) {
                *dst = static_cast<ActT>(alpha * v);
            } else {
                *dst = static_cast<ActT>(v);
            }
        }
    }
}

template <typename ActT, typename WeightFmt, int BitsPerElem>
inline void quant_matmul_singleplane_impl(
    device const ActT*                 A,
    device const uchar*                B,
    device ActT*                       C,
    constant QuantMatmulMetal4Params&  params,
    threadgroup float*                 C_tg,
    uint2 tg_id,
    uint  tid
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

    using dyn_a_t = metal::tensor<device ActT, dyn_ext_t, metal::tensor_inline>;
    using dyn_b_t = metal::tensor<device WeightFmt, dyn_ext_t, metal::tensor_inline>;
    using static_a_t = metal::tensor<device ActT, static_ab_ext_t, metal::tensor_inline>;
    using static_b_t = metal::tensor<device WeightFmt, static_ab_ext_t, metal::tensor_inline>;

    device uchar* b_tile_ptr = const_cast<device uchar*>(B) + int64_t(tile_col) * b_stride_bytes;
    device ActT* C_tile = C + int64_t(tile_row) * N + tile_col;

    if (tile_row + BM <= M && tile_col + BN <= N) {
        static_a_t mA(
            const_cast<device ActT*>(A) + int64_t(tile_row) * K,
            static_ab_ext_t(K),
            strides_t{1, K});
        static_b_t mB(
            b_tile_ptr,
            static_ab_ext_t(K),
            strides_t{1, b_stride_elems});
        quant_matmul_epilogue<ActT>(mA, mB, C_tile, C_tg, BM, BN, N, K, params.alpha, params.beta, tid);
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
    quant_matmul_epilogue<ActT>(mA, mB, C_tile, C_tg, rows, cols, N, K, params.alpha, params.beta, tid);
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
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_singleplane_impl<half, uint4b_format, 4>(A, B, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_i4_f16_metal4(
    device const half*                A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device half*                      C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_singleplane_impl<half, int4b_format, 4>(A, B, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_u4_bf16_metal4(
    device const bfloat*              A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device bfloat*                    C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_singleplane_impl<bfloat, uint4b_format, 4>(A, B, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_i4_bf16_metal4(
    device const bfloat*              A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device bfloat*                    C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_singleplane_impl<bfloat, int4b_format, 4>(A, B, C, params, C_tg, tg_id, tid);
}

// ============================================================================
// Dynamic Activation Quantization & Online SmoothQuant Calibration (MSL 4.0+)
// ============================================================================

// Dynamic per-row symmetric INT8 activation quantizer with optional SmoothQuant
// inverse channel scaling (`x_q[m, k] = round(x[m, k] * inv_col_s[k] / S_a[m])`).
// Dispatch: grid = (M, 1, 1), threadgroup = (128, 1, 1) (4 simdgroups per row).
[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_act_i8_metal4(
    device const uchar*            A         [[buffer(0)]], // [M, K] half or float
    device const half*             inv_col_s [[buffer(1)]], // [K] SmoothQuant 1/s_k (unused if use_smooth==0)
    device int8_t*                 AQ        [[buffer(2)]], // [M, K] quantized int8 activations
    device float*                  AS        [[buffer(3)]], // [M] per-row dequant scale
    constant QuantActMetal4Params& params    [[buffer(4)]],
    uint   row  [[threadgroup_position_in_grid]],
    uint   tid  [[thread_index_in_threadgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (row >= params.M) {
        return;
    }
    const uint K = params.K;
    const bool smooth = (params.use_smooth != 0u);
    const float qmax = smooth ? 126.5f : 127.0f;

    threadgroup float sm[4];
    float amax = 0.0f;

    if ((K & 3u) == 0u) {
        const uint k4 = K >> 2u;
        const int64_t row_off = int64_t(row) * int64_t(K);
        const device half4* inv4 = reinterpret_cast<const device half4*>(inv_col_s);
        for (uint j = tid; j < k4; j += 128u) {
            float4 v = nax_load_vec4(A, row_off + int64_t(j << 2u), params.x_f16);
            if (smooth) {
                v *= float4(inv4[j]);
            }
            amax = max(amax, max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
        }
    } else {
        const int64_t row_off = int64_t(row) * int64_t(K);
        for (uint k = tid; k < K; k += 128u) {
            float v = nax_load_scalar(A, row_off + int64_t(k), params.x_f16);
            if (smooth) {
                v *= float(inv_col_s[k]);
            }
            amax = max(amax, fabs(v));
        }
    }

    amax = simd_max(amax);
    if (lane == 0u) {
        sm[sg] = amax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float a = (lane < 4u) ? sm[lane] : 0.0f;
        a = simd_max(a);
        if (lane == 0u) {
            sm[0] = a;
            AS[row] = (a > 1e-12f) ? (a / qmax) : 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float row_max = sm[0];
    const float inv_s = (row_max > 1e-12f) ? (qmax / row_max) : 0.0f;
    device int8_t* dst = AQ + int64_t(row) * int64_t(K);

    if ((K & 3u) == 0u) {
        const uint k4 = K >> 2u;
        const int64_t row_off = int64_t(row) * int64_t(K);
        const device half4* inv4 = reinterpret_cast<const device half4*>(inv_col_s);
        device char4* dst4 = reinterpret_cast<device char4*>(dst);
        for (uint j = tid; j < k4; j += 128u) {
            float4 v = nax_load_vec4(A, row_off + int64_t(j << 2u), params.x_f16);
            if (smooth) {
                v *= float4(inv4[j]);
            }
            dst4[j] = char4(int4(clamp(rint(v * inv_s), -127.0f, 127.0f)));
        }
    } else {
        const int64_t row_off = int64_t(row) * int64_t(K);
        for (uint k = tid; k < K; k += 128u) {
            float v = nax_load_scalar(A, row_off + int64_t(k), params.x_f16);
            if (smooth) {
                v *= float(inv_col_s[k]);
            }
            dst[k] = int8_t(int(clamp(rint(v * inv_s), -127.0f, 127.0f)));
        }
    }
}

// Online SmoothQuant per-channel scale calibration (default alpha = 0.45):
//   col_s[k] = clamp(pow(max_m |X[m, k]|, alpha), 1/64, 64)
//   inv_col_s[k] = 1 / col_s[k]
//   col_gmax[g] = max_{k in group g} col_s[k]
// Dispatch: grid = (ceil(K / group_size), 1, 1), threadgroup = (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_act_smooth_scales_metal4(
    device const uchar*            A         [[buffer(0)]], // [M, K] half or float
    device half*                   col_s     [[buffer(1)]], // [K]
    device half*                   inv_col_s [[buffer(2)]], // [K]
    device float*                  col_gmax  [[buffer(3)]], // [ceil(K / group_size)]
    constant QuantActMetal4Params& params    [[buffer(4)]],
    uint   tgid [[threadgroup_position_in_grid]],
    uint   tid  [[thread_index_in_threadgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint M = params.M;
    const uint K = params.K;
    const uint gs = max(1u, params.group_size);
    const uint k_base = tgid * gs;
    if (k_base >= K) {
        return;
    }
    const uint k_end = min(K, k_base + gs);
    const float alpha = (params.smooth_alpha > 0.0f) ? params.smooth_alpha : 0.45f;

    float local_gmax = 0.0f;
    for (uint k = k_base + tid; k < k_end; k += 128u) {
        float cmax = 0.0f;
        for (uint m = 0u; m < M; ++m) {
            cmax = max(cmax, fabs(nax_load_scalar(A, int64_t(m) * int64_t(K) + int64_t(k), params.x_f16)));
        }
        float cs = 1.0f;
        if (cmax > 1e-6f) {
            cs = clamp(pow(cmax, alpha), 1.0f / 64.0f, 64.0f);
        }
        col_s[k] = half(cs);
        inv_col_s[k] = half(1.0f / cs);
        local_gmax = max(local_gmax, cs);
    }

    threadgroup float sm[4];
    local_gmax = simd_max(local_gmax);
    if (lane == 0u) {
        sm[sg] = local_gmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = (lane < 4u) ? sm[lane] : 0.0f;
        gm = simd_max(gm);
        if (lane == 0u) {
            col_gmax[tgid] = (gm > 0.0f) ? gm : 1.0f;
        }
    }
}

// Dynamic per-row OCP FP8 E4M3FN activation quantizer (`amax / 448.0f`).
// Dispatch: grid = (M, 1, 1), threadgroup = (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_act_fp8_e4m3_metal4(
    device const uchar*            A      [[buffer(0)]], // [M, K] half or float
    device uchar*                  AQ     [[buffer(1)]], // [M, K] fp8_e4m3 bytes
    device float*                  AS     [[buffer(2)]], // [M] per-row FP32 scale
    constant QuantActMetal4Params& params [[buffer(3)]],
    uint   row  [[threadgroup_position_in_grid]],
    uint   tid  [[thread_index_in_threadgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (row >= params.M) {
        return;
    }
    const uint K = params.K;
    const int64_t row_off = int64_t(row) * int64_t(K);
    threadgroup float sm[4];

    float amax = 0.0f;
    for (uint k = tid; k < K; k += 128u) {
        amax = max(amax, fabs(nax_load_scalar(A, row_off + int64_t(k), params.x_f16)));
    }
    amax = simd_max(amax);
    if (lane == 0u) {
        sm[sg] = amax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float a = (lane < 4u) ? sm[lane] : 0.0f;
        a = simd_max(a);
        if (lane == 0u) {
            sm[0] = a;
            AS[row] = (a > 1e-12f) ? (a / 448.0f) : 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float row_max = sm[0];
    const float inv_s = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
    device uchar* dst = AQ + row_off;
    for (uint k = tid; k < K; k += 128u) {
        dst[k] = nax_encode_fp8_e4m3(nax_load_scalar(A, row_off + int64_t(k), params.x_f16) * inv_s);
    }
}

// Dynamic OCP MXFP4 (group-32 UE8M0 + E2M1) activation quantizer.
// 1 simdgroup (32 threads) owns 1 block of 32 elements.
// Dispatch: grid = (K / 32, M, 1), threadgroup = (32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]]
void quant_act_mxfp4_metal4(
    device const uchar*            A      [[buffer(0)]], // [M, K] half or float
    device uchar*                  AQ     [[buffer(1)]], // [M, K / 2] E2M1 packed nibbles
    device uchar*                  AS     [[buffer(2)]], // [M, K / 32] UE8M0 scale bytes
    constant QuantActMetal4Params& params [[buffer(3)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y;
    const uint groups = params.K >> 5u;
    if (row >= params.M || g >= groups) {
        return;
    }
    const int64_t elem = int64_t(row) * int64_t(params.K) + int64_t(g) * 32 + int64_t(lane);
    const float v = nax_load_scalar(A, elem, params.x_f16);
    const float amax = simd_max(fabs(v));
    const uchar e = nax_f32_to_ue8m0_ceil(amax / 6.0f);
    if (lane == 0u) {
        AS[int64_t(row) * int64_t(groups) + int64_t(g)] = e;
    }
    const float inv_s = (e != 0u) ? (1.0f / nax_ue8m0_to_float(e)) : 0.0f;
    const uchar q = nax_encode_fp4_e2m1(v * inv_s);
    const uchar q_hi = simd_shuffle_down(q, 1);
    if ((lane & 1u) == 0u) {
        AQ[int64_t(row) * int64_t(params.K >> 1u) + int64_t(g) * 16 + int64_t(lane >> 1u)] =
            q | (q_hi << 4u);
    }
}

// ============================================================================
// Split-K Partial-Sum Reduction Kernels (Standard GEMM & Fused SwiGLU)
// ============================================================================

// Reduces `Part[0..splits, M, N]` FP32 partials into `C[M, N]` (`float` or `half`),
// applying optional per-row `S_a[row]`, optional per-col `S_w[col]`, `alpha`, and `beta * C`.
[[kernel, max_total_threads_per_threadgroup(256)]]
void quant_reduce_splitk_metal4(
    device const float*           Part   [[buffer(0)]],
    device const float*           S_a    [[buffer(1)]], // [M] (unused if has_sa == 0)
    device const float*           S_w    [[buffer(2)]], // [N] (unused if has_sw == 0)
    device uchar*                 C      [[buffer(3)]], // [M, N] float or half
    constant SplitKReduceParams&  params [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = params.M * params.N;
    if (gid >= total) {
        return;
    }
    float acc = 0.0f;
    const uint splits = max(1u, params.splits);
    for (uint s = 0u; s < splits; ++s) {
        acc += Part[int64_t(s) * int64_t(total) + int64_t(gid)];
    }
    float scale = params.alpha;
    if (params.has_sa != 0u) {
        scale *= S_a[gid / params.N];
    }
    if (params.has_sw != 0u) {
        scale *= S_w[gid % params.N];
    }
    float out_v = acc * scale;
    if (params.beta != 0.0f) {
        out_v = fma(params.beta, nax_load_scalar(C, int64_t(gid), params.out_f16), out_v);
    }
    nax_store_scalar(C, int64_t(gid), out_v, params.out_f16);
}

// Reduces Split-K Parallel Gate+Up partials `Part[0..2*splits, M, N]` directly
// into `Y[M, N] = silu(gate) * up * alpha` (`float` or `half`).
[[kernel, max_total_threads_per_threadgroup(256)]]
void quant_reduce_splitk_swiglu_metal4(
    device const float*           Part   [[buffer(0)]],
    device const float*           S_a    [[buffer(1)]], // [M] (unused if has_sa == 0)
    device const float*           S_g    [[buffer(2)]], // [N] (unused if has_sw == 0)
    device const float*           S_u    [[buffer(3)]], // [N] (unused if has_sw == 0)
    device uchar*                 Y      [[buffer(4)]], // [M, N] float or half
    constant SplitKReduceParams&  params [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = params.M * params.N;
    if (gid >= total) {
        return;
    }
    const uint splits = max(1u, params.splits);
    float g = 0.0f;
    float u = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        g += Part[int64_t(s) * int64_t(total) + int64_t(gid)];
        u += Part[int64_t(s + splits) * int64_t(total) + int64_t(gid)];
    }
    if (params.has_sa != 0u) {
        const float sa = S_a[gid / params.N];
        g *= sa;
        u *= sa;
    }
    if (params.has_sw != 0u) {
        const uint col = gid % params.N;
        g *= S_g[col];
        u *= S_u[col];
    }
    nax_store_scalar(Y, int64_t(gid), nax_silu(g) * u * params.alpha, params.out_f16);
}

// ============================================================================
// MSL 4.1+: Native INT2/UINT2, MXFP4, FP8, 120-TOPS W8A8, 90-TOPS W4A8,
//           120-TOPS SmoothQuant W4I8, FP8xFP8, MXFP4xMXFP4, Split-K & SwiGLU
// ============================================================================
#if __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR__) && defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__HAVE_PACKED_NUMERIC__)

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_u2_f16_metal4(
    device const half*                A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device half*                      C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_singleplane_impl<half, uint2b_format, 2>(A, B, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_i2_f16_metal4(
    device const half*                A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device half*                      C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_singleplane_impl<half, int2b_format, 2>(A, B, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_u2_bf16_metal4(
    device const bfloat*              A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device bfloat*                    C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_singleplane_impl<bfloat, uint2b_format, 2>(A, B, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_i2_bf16_metal4(
    device const bfloat*              A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device bfloat*                    C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_singleplane_impl<bfloat, int2b_format, 2>(A, B, C, params, C_tg, tg_id, tid);
}

// MXFP4 (E2M1 data + UE8M0 blockwise scale plane with block size 32 along K).
[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_mxfp4_f16_metal4(
    device const half*                A        [[buffer(0)]],
    device const uchar*               B_data   [[buffer(1)]],
    device const uchar*               B_scales [[buffer(2)]],
    device half*                      C        [[buffer(3)]],
    constant QuantMatmulMetal4Params& params   [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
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
    using scale_plane_t = metal::tensor_blockwise<
        metal::tensor_plane_scales,
        device metal_fp8_ue8m0_format,
        32,
        1>;

    device uchar* b_data_tile = const_cast<device uchar*>(B_data) + int64_t(tile_col) * b_data_stride_bytes;
    device uchar* b_scale_tile = const_cast<device uchar*>(B_scales) + int64_t(tile_col) * b_scale_stride_bytes;
    scale_plane_t scale_plane(b_scale_tile);
    device half* C_tile = C + int64_t(tile_row) * N + tile_col;
    threadgroup float C_tg[BM * BN];

    if (tile_row + BM <= M && tile_col + BN <= N) {
        using static_a_t = metal::tensor<device half, static_ab_ext_t, metal::tensor_inline>;
        using static_b_t = metal::tensor<
            device metal_fp4_e2m1_format,
            static_ab_ext_t,
            metal::tensor_inline,
            scale_plane_t>;

        static_a_t mA(
            const_cast<device half*>(A) + int64_t(tile_row) * K,
            static_ab_ext_t(K),
            strides_t{1, K});
        static_b_t mB(
            b_data_tile,
            static_ab_ext_t(K),
            strides_t{1, b_stride_elems},
            scale_plane);
        quant_matmul_epilogue<half>(mA, mB, C_tile, C_tg, BM, BN, N, K, params.alpha, params.beta, tid);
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

    dyn_a_t mA(
        const_cast<device half*>(A) + int64_t(tile_row) * K,
        dyn_ext_t(K, rows),
        strides_t{1, K});
    dyn_b_t mB(
        b_data_tile,
        dyn_ext_t(K, cols),
        strides_t{1, b_stride_elems},
        scale_plane);
    quant_matmul_epilogue<half>(mA, mB, C_tile, C_tg, rows, cols, N, K, params.alpha, params.beta, tid);
}

// Native FP8 (E4M3 / E5M2) W8A16. Left operand MUST be `half` (not `bfloat`).
[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_fp8_e4m3_f16_metal4(
    device const half*                A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device half*                      C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_singleplane_impl<half, metal_fp8_e4m3_format, 8>(A, B, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_fp8_e5m2_f16_metal4(
    device const half*                A      [[buffer(0)]],
    device const uchar*               B      [[buffer(1)]],
    device half*                      C      [[buffer(2)]],
    constant QuantMatmulMetal4Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_singleplane_impl<half, metal_fp8_e5m2_format, 8>(A, B, C, params, C_tg, tg_id, tid);
}

// ============================================================================
// 1. 120-TOPS W8A8 (int8_t x int8_t -> int32_t) NAX GEMM with Split-K (tgid.z)
// ============================================================================

template <int BM, int BN>
inline void quant_matmul_w8a8_i8_impl(
    device const int8_t*          A,
    device const float*           S_a,
    device const int8_t*          W,
    device const float*           S_w,
    device uchar*                 C,
    constant QuantMatmulNaxParams& p,
    threadgroup int32_t*          C_tg,
    uint3 tg_id,
    uint  tid
) {
    const int M = static_cast<int>(p.M);
    const int N = static_cast<int>(p.N);
    const int K = static_cast<int>(p.K);
    const int b_stride = max(K, static_cast<int>(p.b_stride_elems));
    const int splits = max(1, static_cast<int>(p.splits));
    const int sidx = static_cast<int>(tg_id.z);
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0 || sidx >= splits) {
        return;
    }

    const int k_chunk = K / splits;
    const int k0 = sidx * k_chunk;

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    auto tA = metal::tensor<device int8_t, dyn_ext_t, metal::tensor_inline>(
        const_cast<device int8_t*>(A) + int64_t(m0) * K + k0,
        dyn_ext_t(k_chunk, m_rem),
        strides_t{1, K});
    auto tB = metal::tensor<device int8_t, dyn_ext_t, metal::tensor_inline>(
        const_cast<device int8_t*>(W) + int64_t(n0) * b_stride + k0,
        dyn_ext_t(k_chunk, n_rem),
        strides_t{1, b_stride});
    auto tC_tg = metal::tensor<threadgroup int32_t, dyn_ext_t, metal::tensor_inline>(
        C_tg,
        dyn_ext_t(n_rem, m_rem),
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
    op.run(tA, tB, tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (splits > 1) {
        // Store raw FP32 partial sums; `quant_reduce_splitk_metal4` sums and applies S_a * S_w once.
        device float* part_dst = reinterpret_cast<device float*>(C)
            + int64_t(sidx) * int64_t(M) * int64_t(N);
        const uint total = uint(m_rem) * uint(n_rem);
        for (uint idx = tid; idx < total; idx += 128u) {
            const uint r = idx / uint(n_rem);
            const uint c = idx % uint(n_rem);
            part_dst[int64_t(m0 + int(r)) * N + (n0 + int(c))] = float(C_tg[r * BN + c]);
        }
        return;
    }

    const uint total_v4 = uint(m_rem) * (BN / 4u);
    const bool c_aligned4 = ((N & 3) == 0);
    for (uint idx = tid; idx < total_v4; idx += 128u) {
        const uint r = idx / (BN / 4u);
        const uint c4 = (idx % (BN / 4u)) * 4u;
        const float row_scale = S_a[m0 + int(r)] * p.alpha;
        if (c_aligned4 && int(c4) + 3 < n_rem) {
            const int4 iv = *reinterpret_cast<threadgroup const int4*>(C_tg + r * BN + c4);
            const float4 sw = *reinterpret_cast<device const float4*>(S_w + n0 + c4);
            const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c4));
            float4 out_v = float4(iv) * (row_scale * sw);
            if (p.beta != 0.0f) {
                out_v = fma(float4(p.beta), nax_load_vec4(C, out_off, p.out_f16), out_v);
            }
            nax_store_vec4(C, out_off, out_v, p.out_f16);
        } else {
            for (uint j = 0u; j < 4u && int(c4 + j) < n_rem; ++j) {
                const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c4 + j));
                float out_v = float(C_tg[r * BN + c4 + j]) * (row_scale * S_w[n0 + int(c4 + j)]);
                if (p.beta != 0.0f) {
                    out_v = fma(p.beta, nax_load_scalar(C, out_off, p.out_f16), out_v);
                }
                nax_store_scalar(C, out_off, out_v, p.out_f16);
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_w8a8_i8_64x64_metal4(
    device const int8_t*           A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const int8_t*           W      [[buffer(2)]],
    device const float*            S_w    [[buffer(3)]],
    device uchar*                  C      [[buffer(4)]],
    constant QuantMatmulNaxParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup int32_t C_tg[64 * 64];
    quant_matmul_w8a8_i8_impl<64, 64>(A, S_a, W, S_w, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_w8a8_i8_16x64_metal4(
    device const int8_t*           A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const int8_t*           W      [[buffer(2)]],
    device const float*            S_w    [[buffer(3)]],
    device uchar*                  C      [[buffer(4)]],
    constant QuantMatmulNaxParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup int32_t C_tg[16 * 64];
    quant_matmul_w8a8_i8_impl<16, 64>(A, S_a, W, S_w, C, params, C_tg, tg_id, tid);
}

// ============================================================================
// 2. 90-TOPS W4A8 (int8_t x int4b_format -> int32_t) NAX GEMM with Split-K
// ============================================================================

template <int BM, int BN>
inline void quant_matmul_w4a8_i8_i4_impl(
    device const int8_t*           A,
    device const float*            S_a,
    device const uchar*            W,
    device const float*            S_w,
    device uchar*                  C,
    constant QuantMatmulNaxParams& p,
    threadgroup int32_t*           C_tg,
    uint3 tg_id,
    uint  tid
) {
    const int M = static_cast<int>(p.M);
    const int N = static_cast<int>(p.N);
    const int K = static_cast<int>(p.K);
    const int b_stride = max(K, static_cast<int>(p.b_stride_elems));
    const int splits = max(1, static_cast<int>(p.splits));
    const int sidx = static_cast<int>(tg_id.z);
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0 || sidx >= splits) {
        return;
    }

    const int k_chunk = K / splits;
    const int k0 = sidx * k_chunk;

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    auto tA = metal::tensor<device int8_t, dyn_ext_t, metal::tensor_inline>(
        const_cast<device int8_t*>(A) + int64_t(m0) * K + k0,
        dyn_ext_t(k_chunk, m_rem),
        strides_t{1, K});
    using BPtr = typename metal::tensor<device int4b_format, dyn_ext_t, metal::tensor_inline>::data_handle_type;
    auto tB = metal::tensor<device int4b_format, dyn_ext_t, metal::tensor_inline>(
        reinterpret_cast<BPtr>(const_cast<device uchar*>(W) + int64_t(n0) * (b_stride >> 1) + (k0 >> 1)),
        dyn_ext_t(k_chunk, n_rem),
        strides_t{1, b_stride});
    auto tC_tg = metal::tensor<threadgroup int32_t, dyn_ext_t, metal::tensor_inline>(
        C_tg,
        dyn_ext_t(n_rem, m_rem),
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
    op.run(tA, tB, tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (splits > 1) {
        device float* part_dst = reinterpret_cast<device float*>(C)
            + int64_t(sidx) * int64_t(M) * int64_t(N);
        const uint total = uint(m_rem) * uint(n_rem);
        for (uint idx = tid; idx < total; idx += 128u) {
            const uint r = idx / uint(n_rem);
            const uint c = idx % uint(n_rem);
            part_dst[int64_t(m0 + int(r)) * N + (n0 + int(c))] = float(C_tg[r * BN + c]);
        }
        return;
    }

    const uint total_v4 = uint(m_rem) * (BN / 4u);
    const bool c_aligned4 = ((N & 3) == 0);
    for (uint idx = tid; idx < total_v4; idx += 128u) {
        const uint r = idx / (BN / 4u);
        const uint c4 = (idx % (BN / 4u)) * 4u;
        const float row_scale = S_a[m0 + int(r)] * p.alpha;
        if (c_aligned4 && int(c4) + 3 < n_rem) {
            const int4 iv = *reinterpret_cast<threadgroup const int4*>(C_tg + r * BN + c4);
            const float4 sw = *reinterpret_cast<device const float4*>(S_w + n0 + c4);
            const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c4));
            float4 out_v = float4(iv) * (row_scale * sw);
            if (p.beta != 0.0f) {
                out_v = fma(float4(p.beta), nax_load_vec4(C, out_off, p.out_f16), out_v);
            }
            nax_store_vec4(C, out_off, out_v, p.out_f16);
        } else {
            for (uint j = 0u; j < 4u && int(c4 + j) < n_rem; ++j) {
                const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c4 + j));
                float out_v = float(C_tg[r * BN + c4 + j]) * (row_scale * S_w[n0 + int(c4 + j)]);
                if (p.beta != 0.0f) {
                    out_v = fma(p.beta, nax_load_scalar(C, out_off, p.out_f16), out_v);
                }
                nax_store_scalar(C, out_off, out_v, p.out_f16);
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_w4a8_i8_i4_64x64_metal4(
    device const int8_t*           A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const uchar*            W      [[buffer(2)]],
    device const float*            S_w    [[buffer(3)]],
    device uchar*                  C      [[buffer(4)]],
    constant QuantMatmulNaxParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup int32_t C_tg[64 * 64];
    quant_matmul_w4a8_i8_i4_impl<64, 64>(A, S_a, W, S_w, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_w4a8_i8_i4_16x64_metal4(
    device const int8_t*           A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const uchar*            W      [[buffer(2)]],
    device const float*            S_w    [[buffer(3)]],
    device uchar*                  C      [[buffer(4)]],
    constant QuantMatmulNaxParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup int32_t C_tg[16 * 64];
    quant_matmul_w4a8_i8_i4_impl<16, 64>(A, S_a, W, S_w, C, params, C_tg, tg_id, tid);
}

// ============================================================================
// 3. 120-TOPS SmoothQuant W4I8 (Affine U4 + Channel Scale Folding -> INT8xINT8)
//    Double-buffered BK=64 into W_tg[2][64 * 64] (8 KiB) + C_tg[BM * 64] (<=16 KiB)
//    with hardware `mode::multiply_accumulate` and Split-K (`tgid.z`).
// ============================================================================

inline void smooth_w4i8_load_tile_64x64(
    device const uchar*  W_u4,
    device const ushort* scales,
    device const ushort* biases,
    device const half*   col_s,
    threadgroup int8_t*  W_tg,
    threadgroup const float* inv_w_tg,
    uint n0,
    uint k0,
    uint N,
    uint K,
    uint gs_shift,
    uint num_groups,
    uint is_bf16,
    uint tid
) {
    // 128 threads load 64 rows x 64 elems = 4096 elems (32 elems = 16 bytes per thread).
    const uint r_loc = tid >> 1u;     // 0..63
    const uint half_chunk = tid & 1u; // 0 => k0 + 0..31, 1 => k0 + 32..63
    const uint rg = min(n0 + r_loc, N - 1u);
    const uint col_base = k0 + (half_chunk << 5u);
    const uint g = col_base >> gs_shift;
    const int64_t soff = int64_t(rg) * int64_t(num_groups) + int64_t(g);
    const float inv_w = inv_w_tg[r_loc];
    const half sm = half(nax_unpack_scale_bias(scales[soff], is_bf16) * inv_w);
    const half bm = half(nax_unpack_scale_bias(biases[soff], is_bf16) * inv_w);

    const device ushort4* wp = reinterpret_cast<const device ushort4*>(
        W_u4 + int64_t(rg) * int64_t(K >> 1u) + int64_t(col_base >> 1u));
    const ushort4 pk0 = wp[0];
    const ushort4 pk1 = wp[1];
    const device half4* cs4 = reinterpret_cast<const device half4*>(col_s + col_base);
    threadgroup char4* dst4 = reinterpret_cast<threadgroup char4*>(W_tg + r_loc * 64u + (half_chunk << 5u));
    constexpr ushort4 kMask15 = ushort4(15u);

    dst4[0] = char4(clamp(rint(fma(half4(ushort4(pk0.x, pk0.x >> 4, pk0.x >> 8, pk0.x >> 12) & kMask15), sm, bm) * cs4[0]), half4(-127.0h), half4(127.0h)));
    dst4[1] = char4(clamp(rint(fma(half4(ushort4(pk0.y, pk0.y >> 4, pk0.y >> 8, pk0.y >> 12) & kMask15), sm, bm) * cs4[1]), half4(-127.0h), half4(127.0h)));
    dst4[2] = char4(clamp(rint(fma(half4(ushort4(pk0.z, pk0.z >> 4, pk0.z >> 8, pk0.z >> 12) & kMask15), sm, bm) * cs4[2]), half4(-127.0h), half4(127.0h)));
    dst4[3] = char4(clamp(rint(fma(half4(ushort4(pk0.w, pk0.w >> 4, pk0.w >> 8, pk0.w >> 12) & kMask15), sm, bm) * cs4[3]), half4(-127.0h), half4(127.0h)));
    dst4[4] = char4(clamp(rint(fma(half4(ushort4(pk1.x, pk1.x >> 4, pk1.x >> 8, pk1.x >> 12) & kMask15), sm, bm) * cs4[4]), half4(-127.0h), half4(127.0h)));
    dst4[5] = char4(clamp(rint(fma(half4(ushort4(pk1.y, pk1.y >> 4, pk1.y >> 8, pk1.y >> 12) & kMask15), sm, bm) * cs4[5]), half4(-127.0h), half4(127.0h)));
    dst4[6] = char4(clamp(rint(fma(half4(ushort4(pk1.z, pk1.z >> 4, pk1.z >> 8, pk1.z >> 12) & kMask15), sm, bm) * cs4[6]), half4(-127.0h), half4(127.0h)));
    dst4[7] = char4(clamp(rint(fma(half4(ushort4(pk1.w, pk1.w >> 4, pk1.w >> 8, pk1.w >> 12) & kMask15), sm, bm) * cs4[7]), half4(-127.0h), half4(127.0h)));
}

template <int BM>
inline void quant_matmul_smooth_w4i8_impl(
    device const int8_t*      x_i8,
    device const float*       x_sa,
    device const half*        col_s,
    device const float*       col_gmax,
    device const uchar*       w_u4,
    device const ushort*      scales,
    device const ushort*      biases,
    device uchar*             C,
    constant SmoothW4I8Params& p,
    threadgroup int8_t        (*W_tg)[64 * 64],
    threadgroup int32_t*      C_tg,
    threadgroup float*        ws_tg,
    threadgroup float*        inv_w_tg,
    uint3 tg_id,
    uint  tid
) {
    constexpr int BN = 64;
    constexpr int BK = 64;

    const int M = static_cast<int>(p.M);
    const int N = static_cast<int>(p.N);
    const int K = static_cast<int>(p.K);
    const int splits = max(1, static_cast<int>(p.splits));
    const int sidx = static_cast<int>(tg_id.z);
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0 || sidx >= splits || p.group_size == 0u) {
        return;
    }

    const uint gs_shift = ctz(p.group_size);
    const uint num_groups = p.K >> gs_shift;
    const int k_chunk = K / splits;
    const int k0_start = sidx * k_chunk;
    const int k_end = k0_start + k_chunk;

    // Prologue: compute exact full-row smoothed weight bound `wmax[n]` across
    // all K groups so `ws[n]` is identical across Split-K partitions and never clips.

    const uint r_loc = tid >> 1u; // 0..63
    const uint half_lane = tid & 1u;
    const uint rg = min(uint(n0) + r_loc, p.N - 1u);
    float mx = 0.0f;
    for (uint g = half_lane; g < num_groups; g += 2u) {
        const int64_t soff = int64_t(rg) * int64_t(num_groups) + int64_t(g);
        const float sc = nax_unpack_scale_bias(scales[soff], p.scales_bf16);
        const float bi = nax_unpack_scale_bias(biases[soff], p.scales_bf16);
        const float row_bound = max(fabs(bi), fabs(fma(15.0f, sc, bi)));
        mx = max(mx, row_bound * col_gmax[g]);
    }
    mx = max(mx, simd_shuffle_xor(mx, 1u));
    if (half_lane == 0u) {
        ws_tg[r_loc] = mx * (1.0f / 126.5f);
        inv_w_tg[r_loc] = (mx > 1e-12f) ? (126.5f / mx) : 0.0f;
    }

    // Zero on-chip INT32 accumulator tile before `multiply_accumulate` K-loop.
    for (uint i = tid; i < uint(BM * BN); i += 128u) {
        C_tg[i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Preload first BK=64 smoothed weight tile into W_tg[0].
    smooth_w4i8_load_tile_64x64(
        w_u4, scales, biases, col_s, W_tg[0], inv_w_tg,
        uint(n0), uint(k0_start), p.N, p.K, gs_shift, num_groups, p.scales_bf16, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    auto tW0 = metal::tensor<threadgroup int8_t, dyn_ext_t, metal::tensor_inline>(
        W_tg[0], dyn_ext_t(BK, n_rem), strides_t{1, BK});
    auto tW1 = metal::tensor<threadgroup int8_t, dyn_ext_t, metal::tensor_inline>(
        W_tg[1], dyn_ext_t(BK, n_rem), strides_t{1, BK});
    auto tC_tg = metal::tensor<threadgroup int32_t, dyn_ext_t, metal::tensor_inline>(
        C_tg, dyn_ext_t(n_rem, m_rem), strides_t{1, BN});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        BK,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    int buf = 0;
    for (int k = k0_start; k < k_end; k += BK) {
        const int next_k = k + BK;
        if (next_k < k_end) {
            smooth_w4i8_load_tile_64x64(
                w_u4, scales, biases, col_s, W_tg[buf ^ 1], inv_w_tg,
                uint(n0), uint(next_k), p.N, p.K, gs_shift, num_groups, p.scales_bf16, tid);
        }
        auto tA = metal::tensor<device int8_t, dyn_ext_t, metal::tensor_inline>(
            const_cast<device int8_t*>(x_i8) + int64_t(m0) * K + k,
            dyn_ext_t(BK, m_rem),
            strides_t{1, K});
        if (buf == 0) {
            op.run(tA, tW0, tC_tg);
        } else {
            op.run(tA, tW1, tC_tg);
        }
        if (next_k < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (splits > 1) {
        // Apply per-row `x_sa` and per-col `ws_tg` here so `quant_reduce_splitk_metal4`
        // only needs to sum the FP32 partials with zero extra scale buffers.
        device float* part_dst = reinterpret_cast<device float*>(C)
            + int64_t(sidx) * int64_t(M) * int64_t(N);
        const uint total = uint(m_rem) * uint(n_rem);
        for (uint idx = tid; idx < total; idx += 128u) {
            const uint r = idx / uint(n_rem);
            const uint c = idx % uint(n_rem);
            part_dst[int64_t(m0 + int(r)) * N + (n0 + int(c))] =
                float(C_tg[r * BN + c]) * (x_sa[m0 + int(r)] * ws_tg[c]);
        }
        return;
    }

    const uint total_v4 = uint(m_rem) * (BN / 4u);
    const bool c_aligned4 = ((N & 3) == 0);
    for (uint idx = tid; idx < total_v4; idx += 128u) {
        const uint r = idx / (BN / 4u);
        const uint c4 = (idx % (BN / 4u)) * 4u;
        const float row_scale = x_sa[m0 + int(r)] * p.alpha;
        if (c_aligned4 && int(c4) + 3 < n_rem) {
            const int4 iv = *reinterpret_cast<threadgroup const int4*>(C_tg + r * BN + c4);
            const float4 ws = *reinterpret_cast<threadgroup const float4*>(ws_tg + c4);
            const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c4));
            nax_store_vec4(C, out_off, float4(iv) * (row_scale * ws), p.out_f16);
        } else {
            for (uint j = 0u; j < 4u && int(c4 + j) < n_rem; ++j) {
                const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c4 + j));
                const float out_v = float(C_tg[r * BN + c4 + j]) * (row_scale * ws_tg[c4 + j]);
                nax_store_scalar(C, out_off, out_v, p.out_f16);
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_smooth_w4i8_64x64_metal4(
    device const int8_t*       x_i8     [[buffer(0)]],
    device const float*        x_sa     [[buffer(1)]],
    device const half*         col_s    [[buffer(2)]],
    device const float*        col_gmax [[buffer(3)]],
    device const uchar*        w_u4     [[buffer(4)]],
    device const ushort*       scales   [[buffer(5)]],
    device const ushort*       biases   [[buffer(6)]],
    device uchar*              C        [[buffer(7)]],
    constant SmoothW4I8Params& params   [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup int8_t W_tg[2][64 * 64]; // 8 KiB double-buffered
    threadgroup int32_t C_tg[64 * 64];   // 16 KiB
    threadgroup float ws_tg[64];         // 256 B
    threadgroup float inv_w_tg[64];      // 256 B -> 24.5 KiB total (< 32 KiB limit)
    quant_matmul_smooth_w4i8_impl<64>(
        x_i8, x_sa, col_s, col_gmax, w_u4, scales, biases, C, params, W_tg, C_tg, ws_tg, inv_w_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_smooth_w4i8_16x64_metal4(
    device const int8_t*       x_i8     [[buffer(0)]],
    device const float*        x_sa     [[buffer(1)]],
    device const half*         col_s    [[buffer(2)]],
    device const float*        col_gmax [[buffer(3)]],
    device const uchar*        w_u4     [[buffer(4)]],
    device const ushort*       scales   [[buffer(5)]],
    device const ushort*       biases   [[buffer(6)]],
    device uchar*              C        [[buffer(7)]],
    constant SmoothW4I8Params& params   [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup int8_t W_tg[2][64 * 64]; // 8 KiB
    threadgroup int32_t C_tg[16 * 64];   // 4 KiB
    threadgroup float ws_tg[64];         // 256 B
    threadgroup float inv_w_tg[64];      // 256 B -> 12.5 KiB total (high occupancy!)
    quant_matmul_smooth_w4i8_impl<16>(
        x_i8, x_sa, col_s, col_gmax, w_u4, scales, biases, C, params, W_tg, C_tg, ws_tg, inv_w_tg, tg_id, tid);
}

// ============================================================================
// 4. W8A8 FP8 x FP8 (`metal_fp8_e4m3_format`) NAX GEMM with Split-K (`tgid.z`)
// ============================================================================

template <int BM, int BN>
inline void quant_matmul_fp8_fp8_impl(
    device const uchar*            A,
    device const float*            S_a,
    device const uchar*            W,
    device const float*            S_w,
    device uchar*                  C,
    constant QuantMatmulNaxParams& p,
    threadgroup float*             C_tg,
    uint3 tg_id,
    uint  tid
) {
    const int M = static_cast<int>(p.M);
    const int N = static_cast<int>(p.N);
    const int K = static_cast<int>(p.K);
    const int b_stride = max(K, static_cast<int>(p.b_stride_elems));
    const int splits = max(1, static_cast<int>(p.splits));
    const int sidx = static_cast<int>(tg_id.z);
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0 || sidx >= splits) {
        return;
    }

    const int k_chunk = K / splits;
    const int k0 = sidx * k_chunk;

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using FPtr = typename metal::tensor<device metal_fp8_e4m3_format, dyn_ext_t, metal::tensor_inline>::data_handle_type;

    auto tA = metal::tensor<device metal_fp8_e4m3_format, dyn_ext_t, metal::tensor_inline>(
        reinterpret_cast<FPtr>(const_cast<device uchar*>(A) + int64_t(m0) * K + k0),
        dyn_ext_t(k_chunk, m_rem),
        strides_t{1, K});
    auto tB = metal::tensor<device metal_fp8_e4m3_format, dyn_ext_t, metal::tensor_inline>(
        reinterpret_cast<FPtr>(const_cast<device uchar*>(W) + int64_t(n0) * b_stride + k0),
        dyn_ext_t(k_chunk, n_rem),
        strides_t{1, b_stride});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    if (splits > 1) {
        device float* part_dst = reinterpret_cast<device float*>(C)
            + int64_t(sidx) * int64_t(M) * int64_t(N);
        auto tC = metal::tensor<device float, dyn_ext_t, metal::tensor_inline>(
            part_dst + int64_t(m0) * N + n0,
            dyn_ext_t(n_rem, m_rem),
            strides_t{1, N});
        op.run(tA, tB, tC);
        return;
    }

    auto tC_tg = metal::tensor<threadgroup float, dyn_ext_t, metal::tensor_inline>(
        C_tg,
        dyn_ext_t(n_rem, m_rem),
        strides_t{1, BN});
    op.run(tA, tB, tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_v4 = uint(m_rem) * (BN / 4u);
    const bool c_aligned4 = ((N & 3) == 0);
    for (uint idx = tid; idx < total_v4; idx += 128u) {
        const uint r = idx / (BN / 4u);
        const uint c4 = (idx % (BN / 4u)) * 4u;
        const float row_scale = S_a[m0 + int(r)] * p.alpha;
        if (c_aligned4 && int(c4) + 3 < n_rem) {
            const float4 v = *reinterpret_cast<threadgroup const float4*>(C_tg + r * BN + c4);
            const float4 sw = *reinterpret_cast<device const float4*>(S_w + n0 + c4);
            const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c4));
            float4 out_v = v * (row_scale * sw);
            if (p.beta != 0.0f) {
                out_v = fma(float4(p.beta), nax_load_vec4(C, out_off, p.out_f16), out_v);
            }
            nax_store_vec4(C, out_off, out_v, p.out_f16);
        } else {
            for (uint j = 0u; j < 4u && int(c4 + j) < n_rem; ++j) {
                const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c4 + j));
                float out_v = C_tg[r * BN + c4 + j] * (row_scale * S_w[n0 + int(c4 + j)]);
                if (p.beta != 0.0f) {
                    out_v = fma(p.beta, nax_load_scalar(C, out_off, p.out_f16), out_v);
                }
                nax_store_scalar(C, out_off, out_v, p.out_f16);
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_fp8_fp8_64x64_metal4(
    device const uchar*            A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const uchar*            W      [[buffer(2)]],
    device const float*            S_w    [[buffer(3)]],
    device uchar*                  C      [[buffer(4)]],
    constant QuantMatmulNaxParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_fp8_fp8_impl<64, 64>(A, S_a, W, S_w, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_fp8_fp8_16x64_metal4(
    device const uchar*            A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const uchar*            W      [[buffer(2)]],
    device const float*            S_w    [[buffer(3)]],
    device uchar*                  C      [[buffer(4)]],
    constant QuantMatmulNaxParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[16 * 64];
    quant_matmul_fp8_fp8_impl<16, 64>(A, S_a, W, S_w, C, params, C_tg, tg_id, tid);
}

// ============================================================================
// 5. Native MXFP4 x MXFP4 (Dual Blockwise UE8M0 + E2M1) NAX GEMM with Split-K
// ============================================================================

template <int BM, int BN>
inline void quant_matmul_mxfp4_mxfp4_impl(
    device const uchar*            A_data,
    device const uchar*            A_scales,
    device const uchar*            B_data,
    device const uchar*            B_scales,
    device uchar*                  C,
    constant QuantMatmulNaxParams& p,
    threadgroup float*             C_tg,
    uint3 tg_id,
    uint  tid
) {
    const int M = static_cast<int>(p.M);
    const int N = static_cast<int>(p.N);
    const int K = static_cast<int>(p.K);
    const int b_stride = max(K, static_cast<int>(p.b_stride_elems));
    const int splits = max(1, static_cast<int>(p.splits));
    const int sidx = static_cast<int>(tg_id.z);
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0 || sidx >= splits) {
        return;
    }

    const int k_chunk = K / splits;
    const int k0 = sidx * k_chunk;

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using scale_plane_t = metal::tensor_blockwise<
        metal::tensor_plane_scales,
        device metal_fp8_ue8m0_format,
        32,
        1>;
    using TPtr = typename metal::tensor<
        device metal_fp4_e2m1_format,
        dyn_ext_t,
        metal::tensor_inline,
        scale_plane_t>::data_handle_type;

    scale_plane_t a_sc(const_cast<device uchar*>(A_scales) + int64_t(m0) * (K >> 5) + (k0 >> 5));
    scale_plane_t b_sc(const_cast<device uchar*>(B_scales) + int64_t(n0) * (b_stride >> 5) + (k0 >> 5));

    auto tA = metal::tensor<device metal_fp4_e2m1_format, dyn_ext_t, metal::tensor_inline, scale_plane_t>(
        reinterpret_cast<TPtr>(const_cast<device uchar*>(A_data) + int64_t(m0) * (K >> 1) + (k0 >> 1)),
        dyn_ext_t(k_chunk, m_rem),
        strides_t{1, K},
        a_sc);
    auto tB = metal::tensor<device metal_fp4_e2m1_format, dyn_ext_t, metal::tensor_inline, scale_plane_t>(
        reinterpret_cast<TPtr>(const_cast<device uchar*>(B_data) + int64_t(n0) * (b_stride >> 1) + (k0 >> 1)),
        dyn_ext_t(k_chunk, n_rem),
        strides_t{1, b_stride},
        b_sc);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    if (splits > 1) {
        device float* part_dst = reinterpret_cast<device float*>(C)
            + int64_t(sidx) * int64_t(M) * int64_t(N);
        auto tC = metal::tensor<device float, dyn_ext_t, metal::tensor_inline>(
            part_dst + int64_t(m0) * N + n0,
            dyn_ext_t(n_rem, m_rem),
            strides_t{1, N});
        op.run(tA, tB, tC);
        return;
    }

    if (p.out_f16 == 0u && p.alpha == 1.0f && p.beta == 0.0f) {
        auto tC = metal::tensor<device float, dyn_ext_t, metal::tensor_inline>(
            reinterpret_cast<device float*>(C) + int64_t(m0) * N + n0,
            dyn_ext_t(n_rem, m_rem),
            strides_t{1, N});
        op.run(tA, tB, tC);
        return;
    }

    auto tC_tg = metal::tensor<threadgroup float, dyn_ext_t, metal::tensor_inline>(
        C_tg,
        dyn_ext_t(n_rem, m_rem),
        strides_t{1, BN});
    op.run(tA, tB, tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = uint(m_rem) * uint(n_rem);
    for (uint idx = tid; idx < total; idx += 128u) {
        const uint r = idx / uint(n_rem);
        const uint c = idx % uint(n_rem);
        const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c));
        float out_v = C_tg[r * BN + c] * p.alpha;
        if (p.beta != 0.0f) {
            out_v = fma(p.beta, nax_load_scalar(C, out_off, p.out_f16), out_v);
        }
        nax_store_scalar(C, out_off, out_v, p.out_f16);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_mxfp4_mxfp4_64x64_metal4(
    device const uchar*            A_data   [[buffer(0)]],
    device const uchar*            A_scales [[buffer(1)]],
    device const uchar*            B_data   [[buffer(2)]],
    device const uchar*            B_scales [[buffer(3)]],
    device uchar*                  C        [[buffer(4)]],
    constant QuantMatmulNaxParams& params   [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[64 * 64];
    quant_matmul_mxfp4_mxfp4_impl<64, 64>(A_data, A_scales, B_data, B_scales, C, params, C_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_mxfp4_mxfp4_16x64_metal4(
    device const uchar*            A_data   [[buffer(0)]],
    device const uchar*            A_scales [[buffer(1)]],
    device const uchar*            B_data   [[buffer(2)]],
    device const uchar*            B_scales [[buffer(3)]],
    device uchar*                  C        [[buffer(4)]],
    constant QuantMatmulNaxParams& params   [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float C_tg[16 * 64];
    quant_matmul_mxfp4_mxfp4_impl<16, 64>(A_data, A_scales, B_data, B_scales, C, params, C_tg, tg_id, tid);
}

// Split-K MXFP4 W4A16 (`half` A x MXFP4 B -> FP32 partials via `tgid.z`).
template <int BM, int BN>
inline void quant_matmul_mxfp4_w4a16_sk_impl(
    device const half*             A,
    device const uchar*            B_data,
    device const uchar*            B_scales,
    device float*                  Part,
    constant QuantMatmulNaxParams& p,
    uint3 tg_id
) {
    const int M = static_cast<int>(p.M);
    const int N = static_cast<int>(p.N);
    const int K = static_cast<int>(p.K);
    const int b_stride = max(K, static_cast<int>(p.b_stride_elems));
    const int splits = max(1, static_cast<int>(p.splits));
    const int sidx = static_cast<int>(tg_id.z);
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0 || sidx >= splits) {
        return;
    }

    const int k_chunk = K / splits;
    const int k0 = sidx * k_chunk;

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using scale_plane_t = metal::tensor_blockwise<
        metal::tensor_plane_scales,
        device metal_fp8_ue8m0_format,
        32,
        1>;
    using BPtr = typename metal::tensor<
        device metal_fp4_e2m1_format,
        dyn_ext_t,
        metal::tensor_inline,
        scale_plane_t>::data_handle_type;

    scale_plane_t b_sc(const_cast<device uchar*>(B_scales) + int64_t(n0) * (b_stride >> 5) + (k0 >> 5));
    auto tA = metal::tensor<device half, dyn_ext_t, metal::tensor_inline>(
        const_cast<device half*>(A) + int64_t(m0) * K + k0,
        dyn_ext_t(k_chunk, m_rem),
        strides_t{1, K});
    auto tB = metal::tensor<device metal_fp4_e2m1_format, dyn_ext_t, metal::tensor_inline, scale_plane_t>(
        reinterpret_cast<BPtr>(const_cast<device uchar*>(B_data) + int64_t(n0) * (b_stride >> 1) + (k0 >> 1)),
        dyn_ext_t(k_chunk, n_rem),
        strides_t{1, b_stride},
        b_sc);
    device float* dst = Part + int64_t(sidx) * int64_t(M) * int64_t(N);
    auto tC = metal::tensor<device float, dyn_ext_t, metal::tensor_inline>(
        dst + int64_t(m0) * N + n0,
        dyn_ext_t(n_rem, m_rem),
        strides_t{1, N});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_mxfp4_w4a16_sk_64x64_metal4(
    device const half*             A        [[buffer(0)]],
    device const uchar*            B_data   [[buffer(1)]],
    device const uchar*            B_scales [[buffer(2)]],
    device float*                  Part     [[buffer(3)]],
    constant QuantMatmulNaxParams& params   [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_mxfp4_w4a16_sk_impl<64, 64>(A, B_data, B_scales, Part, params, tg_id);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_mxfp4_w4a16_sk_16x64_metal4(
    device const half*             A        [[buffer(0)]],
    device const uchar*            B_data   [[buffer(1)]],
    device const uchar*            B_scales [[buffer(2)]],
    device float*                  Part     [[buffer(3)]],
    constant QuantMatmulNaxParams& params   [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]]
) {
    quant_matmul_mxfp4_w4a16_sk_impl<16, 64>(A, B_data, B_scales, Part, params, tg_id);
}

// ============================================================================
// 6. Fused NAX SwiGLU (`silu(A @ W_gate^T) * (A @ W_up^T)`)
//    Zero intermediate global-memory round-trip! Both Gate and Up execute via
//    NAX `matmul2d` sharing activation tile `tA` on-chip and fusing `silu(g)*u`
//    in a single coalesced pass.
// ============================================================================

template <typename T, int BM, int BN>
inline void quant_matmul_nax_swiglu_dense_impl(
    device const T*                A,
    device const T*                WG,
    device const T*                WU,
    device uchar*                  Y,
    constant QuantMatmulNaxParams& p,
    threadgroup float*             G_tg,
    threadgroup float*             U_tg,
    uint2 tg_id,
    uint  tid
) {
    const int M = static_cast<int>(p.M);
    const int N = static_cast<int>(p.N);
    const int K = static_cast<int>(p.K);
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0) {
        return;
    }

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    auto tA = metal::tensor<device T, dyn_ext_t, metal::tensor_inline>(
        const_cast<device T*>(A) + int64_t(m0) * K, dyn_ext_t(K, m_rem), strides_t{1, K});
    auto tG = metal::tensor<device T, dyn_ext_t, metal::tensor_inline>(
        const_cast<device T*>(WG) + int64_t(n0) * K, dyn_ext_t(K, n_rem), strides_t{1, K});
    auto tU = metal::tensor<device T, dyn_ext_t, metal::tensor_inline>(
        const_cast<device T*>(WU) + int64_t(n0) * K, dyn_ext_t(K, n_rem), strides_t{1, K});
    auto mG = metal::tensor<threadgroup float, dyn_ext_t, metal::tensor_inline>(
        G_tg, dyn_ext_t(n_rem, m_rem), strides_t{1, BN});
    auto mU = metal::tensor<threadgroup float, dyn_ext_t, metal::tensor_inline>(
        U_tg, dyn_ext_t(n_rem, m_rem), strides_t{1, BN});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    op.run(tA, tG, mG);
    op.run(tA, tU, mU);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = uint(m_rem) * uint(n_rem);
    for (uint idx = tid; idx < total; idx += 128u) {
        const uint r = idx / uint(n_rem);
        const uint c = idx % uint(n_rem);
        const float g = G_tg[r * BN + c];
        const float u = U_tg[r * BN + c];
        const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c));
        nax_store_scalar(Y, out_off, nax_silu(g) * u * p.alpha, p.out_f16);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_f16_64x64_metal4(
    device const half*             A      [[buffer(0)]],
    device const half*             WG     [[buffer(1)]],
    device const half*             WU     [[buffer(2)]],
    device uchar*                  Y      [[buffer(3)]],
    constant QuantMatmulNaxParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float G_tg[64 * 64];
    threadgroup float U_tg[64 * 64];
    quant_matmul_nax_swiglu_dense_impl<half, 64, 64>(A, WG, WU, Y, params, G_tg, U_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_f16_16x64_metal4(
    device const half*             A      [[buffer(0)]],
    device const half*             WG     [[buffer(1)]],
    device const half*             WU     [[buffer(2)]],
    device uchar*                  Y      [[buffer(3)]],
    constant QuantMatmulNaxParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float G_tg[16 * 64];
    threadgroup float U_tg[16 * 64];
    quant_matmul_nax_swiglu_dense_impl<half, 16, 64>(A, WG, WU, Y, params, G_tg, U_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_bf16_64x64_metal4(
    device const bfloat*           A      [[buffer(0)]],
    device const bfloat*           WG     [[buffer(1)]],
    device const bfloat*           WU     [[buffer(2)]],
    device uchar*                  Y      [[buffer(3)]],
    constant QuantMatmulNaxParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float G_tg[64 * 64];
    threadgroup float U_tg[64 * 64];
    quant_matmul_nax_swiglu_dense_impl<bfloat, 64, 64>(A, WG, WU, Y, params, G_tg, U_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_bf16_16x64_metal4(
    device const bfloat*           A      [[buffer(0)]],
    device const bfloat*           WG     [[buffer(1)]],
    device const bfloat*           WU     [[buffer(2)]],
    device uchar*                  Y      [[buffer(3)]],
    constant QuantMatmulNaxParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float G_tg[16 * 64];
    threadgroup float U_tg[16 * 64];
    quant_matmul_nax_swiglu_dense_impl<bfloat, 16, 64>(A, WG, WU, Y, params, G_tg, U_tg, tg_id, tid);
}

// Fused MXFP4 (E2M1 + UE8M0) NAX SwiGLU
template <int BM, int BN>
inline void quant_matmul_nax_swiglu_mxfp4_impl(
    device const half*             A,
    device const uchar*            WG,
    device const uchar*            SG,
    device const uchar*            WU,
    device const uchar*            SU,
    device uchar*                  Y,
    constant QuantMatmulNaxParams& p,
    threadgroup float*             G_tg,
    threadgroup float*             U_tg,
    uint2 tg_id,
    uint  tid
) {
    const int M = static_cast<int>(p.M);
    const int N = static_cast<int>(p.N);
    const int K = static_cast<int>(p.K);
    const int b_stride = max(K, static_cast<int>(p.b_stride_elems));
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0) {
        return;
    }

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using scale_plane_t = metal::tensor_blockwise<
        metal::tensor_plane_scales,
        device metal_fp8_ue8m0_format,
        32,
        1>;
    using WPtr = typename metal::tensor<
        device metal_fp4_e2m1_format,
        dyn_ext_t,
        metal::tensor_inline,
        scale_plane_t>::data_handle_type;

    scale_plane_t sg_sc(const_cast<device uchar*>(SG) + int64_t(n0) * (b_stride >> 5));
    scale_plane_t su_sc(const_cast<device uchar*>(SU) + int64_t(n0) * (b_stride >> 5));
    auto tA = metal::tensor<device half, dyn_ext_t, metal::tensor_inline>(
        const_cast<device half*>(A) + int64_t(m0) * K, dyn_ext_t(K, m_rem), strides_t{1, K});
    auto tG = metal::tensor<device metal_fp4_e2m1_format, dyn_ext_t, metal::tensor_inline, scale_plane_t>(
        reinterpret_cast<WPtr>(const_cast<device uchar*>(WG) + int64_t(n0) * (b_stride >> 1)),
        dyn_ext_t(K, n_rem), strides_t{1, b_stride}, sg_sc);
    auto tU = metal::tensor<device metal_fp4_e2m1_format, dyn_ext_t, metal::tensor_inline, scale_plane_t>(
        reinterpret_cast<WPtr>(const_cast<device uchar*>(WU) + int64_t(n0) * (b_stride >> 1)),
        dyn_ext_t(K, n_rem), strides_t{1, b_stride}, su_sc);
    auto mG = metal::tensor<threadgroup float, dyn_ext_t, metal::tensor_inline>(
        G_tg, dyn_ext_t(n_rem, m_rem), strides_t{1, BN});
    auto mU = metal::tensor<threadgroup float, dyn_ext_t, metal::tensor_inline>(
        U_tg, dyn_ext_t(n_rem, m_rem), strides_t{1, BN});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    op.run(tA, tG, mG);
    op.run(tA, tU, mU);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = uint(m_rem) * uint(n_rem);
    for (uint idx = tid; idx < total; idx += 128u) {
        const uint r = idx / uint(n_rem);
        const uint c = idx % uint(n_rem);
        const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c));
        nax_store_scalar(Y, out_off, nax_silu(G_tg[r * BN + c]) * U_tg[r * BN + c] * p.alpha, p.out_f16);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_mxfp4_64x64_metal4(
    device const half*             A      [[buffer(0)]],
    device const uchar*            WG     [[buffer(1)]],
    device const uchar*            SG     [[buffer(2)]],
    device const uchar*            WU     [[buffer(3)]],
    device const uchar*            SU     [[buffer(4)]],
    device uchar*                  Y      [[buffer(5)]],
    constant QuantMatmulNaxParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float G_tg[64 * 64];
    threadgroup float U_tg[64 * 64];
    quant_matmul_nax_swiglu_mxfp4_impl<64, 64>(A, WG, SG, WU, SU, Y, params, G_tg, U_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_mxfp4_16x64_metal4(
    device const half*             A      [[buffer(0)]],
    device const uchar*            WG     [[buffer(1)]],
    device const uchar*            SG     [[buffer(2)]],
    device const uchar*            WU     [[buffer(3)]],
    device const uchar*            SU     [[buffer(4)]],
    device uchar*                  Y      [[buffer(5)]],
    constant QuantMatmulNaxParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float G_tg[16 * 64];
    threadgroup float U_tg[16 * 64];
    quant_matmul_nax_swiglu_mxfp4_impl<16, 64>(A, WG, SG, WU, SU, Y, params, G_tg, U_tg, tg_id, tid);
}

// Fused FP8 E4M3 x FP8 E4M3 NAX SwiGLU
template <int BM, int BN>
inline void quant_matmul_nax_swiglu_fp8_impl(
    device const uchar*            A,
    device const float*            S_a,
    device const uchar*            WG,
    device const float*            S_g,
    device const uchar*            WU,
    device const float*            S_u,
    device uchar*                  Y,
    constant QuantMatmulNaxParams& p,
    threadgroup float*             G_tg,
    threadgroup float*             U_tg,
    uint2 tg_id,
    uint  tid
) {
    const int M = static_cast<int>(p.M);
    const int N = static_cast<int>(p.N);
    const int K = static_cast<int>(p.K);
    const int b_stride = max(K, static_cast<int>(p.b_stride_elems));
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0) {
        return;
    }

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using FPtr = typename metal::tensor<device metal_fp8_e4m3_format, dyn_ext_t, metal::tensor_inline>::data_handle_type;

    auto tA = metal::tensor<device metal_fp8_e4m3_format, dyn_ext_t, metal::tensor_inline>(
        reinterpret_cast<FPtr>(const_cast<device uchar*>(A) + int64_t(m0) * K),
        dyn_ext_t(K, m_rem), strides_t{1, K});
    auto tG = metal::tensor<device metal_fp8_e4m3_format, dyn_ext_t, metal::tensor_inline>(
        reinterpret_cast<FPtr>(const_cast<device uchar*>(WG) + int64_t(n0) * b_stride),
        dyn_ext_t(K, n_rem), strides_t{1, b_stride});
    auto tU = metal::tensor<device metal_fp8_e4m3_format, dyn_ext_t, metal::tensor_inline>(
        reinterpret_cast<FPtr>(const_cast<device uchar*>(WU) + int64_t(n0) * b_stride),
        dyn_ext_t(K, n_rem), strides_t{1, b_stride});
    auto mG = metal::tensor<threadgroup float, dyn_ext_t, metal::tensor_inline>(
        G_tg, dyn_ext_t(n_rem, m_rem), strides_t{1, BN});
    auto mU = metal::tensor<threadgroup float, dyn_ext_t, metal::tensor_inline>(
        U_tg, dyn_ext_t(n_rem, m_rem), strides_t{1, BN});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    op.run(tA, tG, mG);
    op.run(tA, tU, mU);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = uint(m_rem) * uint(n_rem);
    for (uint idx = tid; idx < total; idx += 128u) {
        const uint r = idx / uint(n_rem);
        const uint c = idx % uint(n_rem);
        const float sa = S_a[m0 + int(r)];
        const float g = G_tg[r * BN + c] * (sa * S_g[n0 + int(c)]);
        const float u = U_tg[r * BN + c] * (sa * S_u[n0 + int(c)]);
        const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c));
        nax_store_scalar(Y, out_off, nax_silu(g) * u * p.alpha, p.out_f16);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_fp8_e4m3_64x64_metal4(
    device const uchar*            A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const uchar*            WG     [[buffer(2)]],
    device const float*            S_g    [[buffer(3)]],
    device const uchar*            WU     [[buffer(4)]],
    device const float*            S_u    [[buffer(5)]],
    device uchar*                  Y      [[buffer(6)]],
    constant QuantMatmulNaxParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float G_tg[64 * 64];
    threadgroup float U_tg[64 * 64];
    quant_matmul_nax_swiglu_fp8_impl<64, 64>(A, S_a, WG, S_g, WU, S_u, Y, params, G_tg, U_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_fp8_e4m3_16x64_metal4(
    device const uchar*            A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const uchar*            WG     [[buffer(2)]],
    device const float*            S_g    [[buffer(3)]],
    device const uchar*            WU     [[buffer(4)]],
    device const float*            S_u    [[buffer(5)]],
    device uchar*                  Y      [[buffer(6)]],
    constant QuantMatmulNaxParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float G_tg[16 * 64];
    threadgroup float U_tg[16 * 64];
    quant_matmul_nax_swiglu_fp8_impl<16, 64>(A, S_a, WG, S_g, WU, S_u, Y, params, G_tg, U_tg, tg_id, tid);
}

// Fused 120-TOPS W8A8 (int8 x int8 -> int32) and 90-TOPS W4A8 (int8 x int4 -> int32) SwiGLU
template <typename WType, int WBits, int BM, int BN>
inline void quant_matmul_nax_swiglu_i32_impl(
    device const int8_t*           A,
    device const float*            S_a,
    device const uchar*            WG,
    device const float*            S_g,
    device const uchar*            WU,
    device const float*            S_u,
    device uchar*                  Y,
    constant QuantMatmulNaxParams& p,
    threadgroup int32_t*           G_tg,
    threadgroup int32_t*           U_tg,
    uint2 tg_id,
    uint  tid
) {
    const int M = static_cast<int>(p.M);
    const int N = static_cast<int>(p.N);
    const int K = static_cast<int>(p.K);
    const int b_stride = max(K, static_cast<int>(p.b_stride_elems));
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0) {
        return;
    }

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using WPtr = typename metal::tensor<device WType, dyn_ext_t, metal::tensor_inline>::data_handle_type;
    const int64_t row_bytes = (WBits == 4) ? int64_t(b_stride >> 1) : int64_t(b_stride);

    auto tA = metal::tensor<device int8_t, dyn_ext_t, metal::tensor_inline>(
        const_cast<device int8_t*>(A) + int64_t(m0) * K, dyn_ext_t(K, m_rem), strides_t{1, K});
    auto tG = metal::tensor<device WType, dyn_ext_t, metal::tensor_inline>(
        reinterpret_cast<WPtr>(const_cast<device uchar*>(WG) + int64_t(n0) * row_bytes),
        dyn_ext_t(K, n_rem), strides_t{1, b_stride});
    auto tU = metal::tensor<device WType, dyn_ext_t, metal::tensor_inline>(
        reinterpret_cast<WPtr>(const_cast<device uchar*>(WU) + int64_t(n0) * row_bytes),
        dyn_ext_t(K, n_rem), strides_t{1, b_stride});
    auto mG = metal::tensor<threadgroup int32_t, dyn_ext_t, metal::tensor_inline>(
        G_tg, dyn_ext_t(n_rem, m_rem), strides_t{1, BN});
    auto mU = metal::tensor<threadgroup int32_t, dyn_ext_t, metal::tensor_inline>(
        U_tg, dyn_ext_t(n_rem, m_rem), strides_t{1, BN});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    op.run(tA, tG, mG);
    op.run(tA, tU, mU);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = uint(m_rem) * uint(n_rem);
    for (uint idx = tid; idx < total; idx += 128u) {
        const uint r = idx / uint(n_rem);
        const uint c = idx % uint(n_rem);
        const float sa = S_a[m0 + int(r)];
        const float g = float(G_tg[r * BN + c]) * (sa * S_g[n0 + int(c)]);
        const float u = float(U_tg[r * BN + c]) * (sa * S_u[n0 + int(c)]);
        const int64_t out_off = int64_t(m0 + int(r)) * N + int64_t(n0 + int(c));
        nax_store_scalar(Y, out_off, nax_silu(g) * u * p.alpha, p.out_f16);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_w8a8_i8_64x64_metal4(
    device const int8_t*           A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const uchar*            WG     [[buffer(2)]],
    device const float*            S_g    [[buffer(3)]],
    device const uchar*            WU     [[buffer(4)]],
    device const float*            S_u    [[buffer(5)]],
    device uchar*                  Y      [[buffer(6)]],
    constant QuantMatmulNaxParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup int32_t G_tg[64 * 64];
    threadgroup int32_t U_tg[64 * 64];
    quant_matmul_nax_swiglu_i32_impl<int8_t, 8, 64, 64>(A, S_a, WG, S_g, WU, S_u, Y, params, G_tg, U_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_w8a8_i8_16x64_metal4(
    device const int8_t*           A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const uchar*            WG     [[buffer(2)]],
    device const float*            S_g    [[buffer(3)]],
    device const uchar*            WU     [[buffer(4)]],
    device const float*            S_u    [[buffer(5)]],
    device uchar*                  Y      [[buffer(6)]],
    constant QuantMatmulNaxParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup int32_t G_tg[16 * 64];
    threadgroup int32_t U_tg[16 * 64];
    quant_matmul_nax_swiglu_i32_impl<int8_t, 8, 16, 64>(A, S_a, WG, S_g, WU, S_u, Y, params, G_tg, U_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_w4a8_i8_i4_64x64_metal4(
    device const int8_t*           A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const uchar*            WG     [[buffer(2)]],
    device const float*            S_g    [[buffer(3)]],
    device const uchar*            WU     [[buffer(4)]],
    device const float*            S_u    [[buffer(5)]],
    device uchar*                  Y      [[buffer(6)]],
    constant QuantMatmulNaxParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup int32_t G_tg[64 * 64];
    threadgroup int32_t U_tg[64 * 64];
    quant_matmul_nax_swiglu_i32_impl<int4b_format, 4, 64, 64>(A, S_a, WG, S_g, WU, S_u, Y, params, G_tg, U_tg, tg_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_w4a8_i8_i4_16x64_metal4(
    device const int8_t*           A      [[buffer(0)]],
    device const float*            S_a    [[buffer(1)]],
    device const uchar*            WG     [[buffer(2)]],
    device const float*            S_g    [[buffer(3)]],
    device const uchar*            WU     [[buffer(4)]],
    device const float*            S_u    [[buffer(5)]],
    device uchar*                  Y      [[buffer(6)]],
    constant QuantMatmulNaxParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    threadgroup int32_t G_tg[16 * 64];
    threadgroup int32_t U_tg[16 * 64];
    quant_matmul_nax_swiglu_i32_impl<int4b_format, 4, 16, 64>(A, S_a, WG, S_g, WU, S_u, Y, params, G_tg, U_tg, tg_id, tid);
}

// ============================================================================
// 7. Split-K Parallel Gate+Up Hardware NAX (`tgid.z < splits` = Gate,
//    `tgid.z >= splits` = Up in ONE dispatch -> saturates all 40 M5 Max cores!)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_mxfp4_sk_16x64_metal4(
    device const half*             A      [[buffer(0)]],
    device const uchar*            WG     [[buffer(1)]],
    device const uchar*            SG     [[buffer(2)]],
    device const uchar*            WU     [[buffer(3)]],
    device const uchar*            SU     [[buffer(4)]],
    device float*                  Part   [[buffer(5)]], // [2 * splits, M, N]
    constant QuantMatmulNaxParams& params [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 16;
    constexpr int BN = 64;
    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);
    const int b_stride = max(K, static_cast<int>(params.b_stride_elems));
    const int splits = max(1, static_cast<int>(params.splits));
    const int z = static_cast<int>(tg_id.z);
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0 || z >= 2 * splits) {
        return;
    }

    const bool is_up = (z >= splits);
    const int sidx = is_up ? (z - splits) : z;
    const int k_chunk = K / splits;
    const int k0 = sidx * k_chunk;

    device const uchar* W = is_up ? WU : WG;
    device const uchar* S = is_up ? SU : SG;

    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    using scale_plane_t = metal::tensor_blockwise<
        metal::tensor_plane_scales,
        device metal_fp8_ue8m0_format,
        32,
        1>;
    using WPtr = typename metal::tensor<
        device metal_fp4_e2m1_format,
        dyn_ext_t,
        metal::tensor_inline,
        scale_plane_t>::data_handle_type;

    scale_plane_t sc(const_cast<device uchar*>(S) + int64_t(n0) * (b_stride >> 5) + (k0 >> 5));
    auto tA = metal::tensor<device half, dyn_ext_t, metal::tensor_inline>(
        const_cast<device half*>(A) + int64_t(m0) * K + k0,
        dyn_ext_t(k_chunk, m_rem), strides_t{1, K});
    auto tB = metal::tensor<device metal_fp4_e2m1_format, dyn_ext_t, metal::tensor_inline, scale_plane_t>(
        reinterpret_cast<WPtr>(const_cast<device uchar*>(W) + int64_t(n0) * (b_stride >> 1) + (k0 >> 1)),
        dyn_ext_t(k_chunk, n_rem), strides_t{1, b_stride}, sc);
    device float* dst = Part + int64_t(z) * int64_t(M) * int64_t(N);
    auto tC = metal::tensor<device float, dyn_ext_t, metal::tensor_inline>(
        dst + int64_t(m0) * N + n0,
        dyn_ext_t(n_rem, m_rem), strides_t{1, N});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void quant_matmul_nax_swiglu_w8a8_sk_16x64_metal4(
    device const int8_t*           A      [[buffer(0)]],
    device const int8_t*           WG     [[buffer(1)]],
    device const int8_t*           WU     [[buffer(2)]],
    device float*                  Part   [[buffer(3)]], // [2 * splits, M, N] unscaled int32->float partials
    constant QuantMatmulNaxParams& params [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 16;
    constexpr int BN = 64;
    const int M = static_cast<int>(params.M);
    const int N = static_cast<int>(params.N);
    const int K = static_cast<int>(params.K);
    const int b_stride = max(K, static_cast<int>(params.b_stride_elems));
    const int splits = max(1, static_cast<int>(params.splits));
    const int z = static_cast<int>(tg_id.z);
    const int m0 = static_cast<int>(tg_id.y) * BM;
    const int n0 = static_cast<int>(tg_id.x) * BN;
    const int m_rem = min(BM, M - m0);
    const int n_rem = min(BN, N - n0);
    if (m_rem <= 0 || n_rem <= 0 || z >= 2 * splits) {
        return;
    }

    const bool is_up = (z >= splits);
    const int sidx = is_up ? (z - splits) : z;
    const int k_chunk = K / splits;
    const int k0 = sidx * k_chunk;
    device const int8_t* W = is_up ? WU : WG;

    threadgroup int32_t C_tg[BM * BN];
    using strides_t = metal::array<int32_t, 2>;
    using dyn_ext_t = metal::dextents<int32_t, 2>;
    auto tA = metal::tensor<device int8_t, dyn_ext_t, metal::tensor_inline>(
        const_cast<device int8_t*>(A) + int64_t(m0) * K + k0,
        dyn_ext_t(k_chunk, m_rem), strides_t{1, K});
    auto tB = metal::tensor<device int8_t, dyn_ext_t, metal::tensor_inline>(
        const_cast<device int8_t*>(W) + int64_t(n0) * b_stride + k0,
        dyn_ext_t(k_chunk, n_rem), strides_t{1, b_stride});
    auto tC_tg = metal::tensor<threadgroup int32_t, dyn_ext_t, metal::tensor_inline>(
        C_tg, dyn_ext_t(n_rem, m_rem), strides_t{1, BN});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    op.run(tA, tB, tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = Part + int64_t(z) * int64_t(M) * int64_t(N);
    const uint total = uint(m_rem) * uint(n_rem);
    for (uint idx = tid; idx < total; idx += 128u) {
        const uint r = idx / uint(n_rem);
        const uint c = idx % uint(n_rem);
        dst[int64_t(m0 + int(r)) * N + (n0 + int(c))] = float(C_tg[r * BN + c]);
    }
}

#endif // __METAL_VERSION__ >= 410 && __HAVE_TENSOR__ && __HAVE_TENSOR_MULTIPLANE__ && __HAVE_PACKED_NUMERIC__
