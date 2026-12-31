//  gguf_quant.metal
//  Zero-dequant GGML block GPU kernels operating directly on mmap'd raw bytes
//  (`newBufferWithBytesNoCopy`), verified bit-for-bit against
//  `llama.cpp/ggml/src/ggml-metal/kernels/dequantize.h`.
//
//  Supported formats (quant_type IDs match `GgufQuantType` in gguf_quant.rs):
//    0  = Q4_0     (qk=32,  18 B)     12 = IQ3_XXS  (qk=256,  98 B)
//    1  = Q4_1     (qk=32,  20 B)     13 = IQ3_S    (qk=256, 110 B)
//    2  = Q5_0     (qk=32,  22 B)     14 = IQ2_XXS  (qk=256,  66 B)
//    3  = Q5_1     (qk=32,  24 B)     15 = IQ2_XS   (qk=256,  74 B)
//    4  = Q8_0     (qk=32,  34 B)     16 = IQ2_S    (qk=256,  82 B)
//    5  = Q2_K     (qk=256, 84 B)     17 = IQ1_S    (qk=256,  50 B)
//    6  = Q3_K     (qk=256,110 B)     18 = IQ1_M    (qk=256,  56 B)
//    7  = Q4_K     (qk=256,144 B)     19 = MXFP4    (qk=32,   17 B)
//    8  = Q5_K     (qk=256,176 B)     20 = NVFP4    (qk=64,   36 B)
//    9  = Q6_K     (qk=256,210 B)     21 = TQ1_0    (qk=256,  54 B)
//   10  = IQ4_XS   (qk=256,136 B)     22 = TQ2_0    (qk=256,  66 B)
//   11  = IQ4_NL   (qk=32,  18 B)
//
//  Entrypoints:
//    - gguf_mul_mv_f32     (GEMV, M=1..8 shared weights in registers)
//    - gguf_mul_mm_f32     (tiled GEMM for prefill)
//    - gguf_mul_mv_id_f32  (MoE indexed GEMV without CPU sync/repack)

#include <metal_stdlib>
#include <metal_simdgroup>
#include "gguf_tables.h"

using namespace metal;

struct GgufMatmulParams {
    uint M;
    uint N;
    uint K;
    uint quant_type;
    uint top_k;        // used by mul_mv_id
    uint num_experts;  // used by mul_mv_id
    uint shared_x;     // 1 = X is [M, K], 0 = X is [M, top_k, K]
    uint reserved;
};

static inline float gguf_half_at(device const uint8_t* p) {
    const ushort bits = ushort(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
    return float(as_type<half>(bits));
}

static inline uchar2 gguf_scale_min_k4(int j, int k, device const uint8_t* q) {
    return (j < 4)
        ? uchar2(uint8_t(q[j + k] & 63u), uint8_t(q[j + 4 + k] & 63u))
        : uchar2(
            uint8_t((q[j + 4 + k] & 0x0Fu) | ((q[j - 4 + k] & 0xC0u) >> 2)),
            uint8_t((q[j + 4 + k] >> 4) | ((q[j + k] & 0xC0u) >> 2)));
}

static inline uint gguf_block_elems(uint qt) {
    if (qt <= 4u || qt == 11u || qt == 19u) return 32u;
    if (qt == 20u) return 64u;
    return 256u;
}

static inline uint gguf_block_bytes(uint qt) {
    switch (qt) {
        case 0u:  return 18u;  // Q4_0
        case 1u:  return 20u;  // Q4_1
        case 2u:  return 22u;  // Q5_0
        case 3u:  return 24u;  // Q5_1
        case 4u:  return 34u;  // Q8_0
        case 5u:  return 84u;  // Q2_K
        case 6u:  return 110u; // Q3_K
        case 7u:  return 144u; // Q4_K
        case 8u:  return 176u; // Q5_K
        case 9u:  return 210u; // Q6_K
        case 10u: return 136u; // IQ4_XS
        case 11u: return 18u;  // IQ4_NL
        case 12u: return 98u;  // IQ3_XXS
        case 13u: return 110u; // IQ3_S
        case 14u: return 66u;  // IQ2_XXS
        case 15u: return 74u;  // IQ2_XS
        case 16u: return 82u;  // IQ2_S
        case 17u: return 50u;  // IQ1_S
        case 18u: return 56u;  // IQ1_M
        case 19u: return 17u;  // MXFP4
        case 20u: return 36u;  // NVFP4
        case 21u: return 54u;  // TQ1_0
        case 22u: return 66u;  // TQ2_0
        default:  return 0u;
    }
}

// Exact element-level dequantization matching llama.cpp `dequantize.h`.
static inline float gguf_dequant_in_block(uint qt, device const uint8_t* blk, uint idx) {
    switch (qt) {
        case 0u: { // Q4_0
            const float d = gguf_half_at(blk);
            const uint8_t b = blk[2u + (idx & 15u)];
            const uint q = (idx < 16u) ? (b & 0x0Fu) : (b >> 4);
            return d * (float(q) - 8.0f);
        }
        case 1u: { // Q4_1
            const float d = gguf_half_at(blk);
            const float m = gguf_half_at(blk + 2u);
            const uint8_t b = blk[4u + (idx & 15u)];
            const uint q = (idx < 16u) ? (b & 0x0Fu) : (b >> 4);
            return d * float(q) + m;
        }
        case 2u: { // Q5_0
            const float d = gguf_half_at(blk);
            const uint32_t qh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8)
                              | (uint32_t(blk[4]) << 16) | (uint32_t(blk[5]) << 24);
            const uint8_t b = blk[6u + (idx & 15u)];
            const uint lo = (idx < 16u) ? (b & 0x0Fu) : (b >> 4);
            const uint hi = ((qh >> idx) & 1u) << 4;
            return d * (float(lo | hi) - 16.0f);
        }
        case 3u: { // Q5_1
            const float d = gguf_half_at(blk);
            const float m = gguf_half_at(blk + 2u);
            const uint32_t qh = uint32_t(blk[4]) | (uint32_t(blk[5]) << 8)
                              | (uint32_t(blk[6]) << 16) | (uint32_t(blk[7]) << 24);
            const uint8_t b = blk[8u + (idx & 15u)];
            const uint lo = (idx < 16u) ? (b & 0x0Fu) : (b >> 4);
            const uint hi = ((qh >> idx) & 1u) << 4;
            return d * float(lo | hi) + m;
        }
        case 4u: { // Q8_0
            const float d = gguf_half_at(blk);
            return d * float(int8_t(blk[2u + idx]));
        }
        case 5u: { // Q2_K
            const uint il = idx >> 4;
            const uint i = idx & 15u;
            const uint8_t sc = blk[il];
            const device uint8_t* qs = blk + 16u;
            const float d = gguf_half_at(blk + 80u);
            const float dmin = gguf_half_at(blk + 82u);
            const uint q_off = 32u * (il / 8u) + 16u * (il & 1u) + i;
            const uint sh = 2u * ((il / 2u) & 3u);
            const uint q = (qs[q_off] >> sh) & 3u;
            return d * float(sc & 0x0Fu) * float(q) - dmin * float(sc >> 4);
        }
        case 6u: { // Q3_K
            const uint il = idx >> 4;
            const uint i = idx & 15u;
            device const uint8_t* hmask = blk;
            device const uint8_t* qs = blk + 32u;
            device const uint8_t* scales = blk + 96u;
            const float d_all = gguf_half_at(blk + 108u);
            const uint q_off = 32u * (il / 8u) + 16u * (il & 1u) + i;
            const uint h_off = 16u * (il & 1u) + i;
            const uint8_t m = uint8_t(1u << (il / 2u));
            const uint kmask1 = ((il / 4u) > 1u) ? (((il / 4u) > 2u) ? 192u : 48u)
                              : (((il / 4u) > 0u) ? 12u : 3u);
            const uint kmask2 = (il / 8u) != 0u ? 0xF0u : 0x0Fu;
            const uint s2 = uint(scales[il & 7u]);
            const uint s1 = uint(scales[8u + (il & 3u)]);
            const uint dl_int = (((il / 4u) & 1u) != 0u)
                ? ((s2 & kmask2) | ((s1 & kmask1) << 2))
                : ((s2 & kmask2) | ((s1 & kmask1) << 4));
            const float dl = (il < 8u)
                ? (d_all * (float(dl_int) - 32.0f))
                : (d_all * (float(dl_int) / 16.0f - 32.0f));
            const uint sh = 2u * ((il / 2u) & 3u);
            const float q = float((qs[q_off] >> sh) & 3u);
            const float sub = (hmask[h_off] & m) != 0u ? 0.0f : 4.0f;
            return dl * (q - sub);
        }
        case 7u: { // Q4_K
            const uint il = idx >> 4;
            const uint i = idx & 15u;
            const float d = gguf_half_at(blk);
            const float dmin = gguf_half_at(blk + 2u);
            device const uint8_t* scales = blk + 4u;
            device const uint8_t* qs = blk + 16u;
            const int is = int(il / 4u) * 2;
            const uint sub = il & 3u;
            const uchar2 sc = gguf_scale_min_k4(is, int(sub / 2u), scales);
            const uint q_off = 32u * (il / 4u) + 16u * (il & 1u) + i;
            const uint q = (sub < 2u) ? (qs[q_off] & 0x0Fu) : (qs[q_off] >> 4);
            return d * float(sc.x) * float(q) - dmin * float(sc.y);
        }
        case 8u: { // Q5_K
            const uint il = idx >> 4;
            const uint i = idx & 15u;
            const float d = gguf_half_at(blk);
            const float dmin = gguf_half_at(blk + 2u);
            device const uint8_t* scales = blk + 4u;
            device const uint8_t* qh = blk + 16u;
            device const uint8_t* qs = blk + 48u;
            const int is = int(il / 4u) * 2;
            const uint8_t ul = uint8_t(1u << (il / 2u));
            const uint sub = il & 3u;
            const uchar2 sc = gguf_scale_min_k4(is, int(sub / 2u), scales);
            const uint q_off = 32u * (il / 4u) + 16u * (il & 1u) + i;
            const uint h_off = 16u * (il & 1u) + i;
            const uint lo = (sub < 2u) ? (qs[q_off] & 0x0Fu) : (qs[q_off] >> 4);
            const uint hi = (qh[h_off] & ul) != 0u ? 16u : 0u;
            return d * float(sc.x) * float(lo + hi) - dmin * float(sc.y);
        }
        case 9u: { // Q6_K
            const uint il = idx >> 4;
            const uint i = idx & 15u;
            device const uint8_t* ql = blk;
            device const uint8_t* qh = blk + 128u;
            device const int8_t* scales = reinterpret_cast<device const int8_t*>(blk + 192u);
            const float d_all = gguf_half_at(blk + 208u);
            const uint ql_off = 64u * (il / 8u) + 32u * ((il / 2u) & 1u) + 16u * (il & 1u) + i;
            const uint qh_off = 32u * (il / 8u) + 16u * (il & 1u) + i;
            const float sc = float(scales[(il & 1u) + 2u * (il / 2u)]);
            const uint sub = (il / 2u) & 3u;
            const uint low = (sub > 1u) ? (ql[ql_off] >> 4) : (ql[ql_off] & 0x0Fu);
            const uint high = ((qh[qh_off] >> (2u * sub)) & 3u) << 4;
            return d_all * sc * (float(low | high) - 32.0f);
        }
        case 10u: { // IQ4_XS
            const float d = gguf_half_at(blk);
            const uint16_t scales_h = uint16_t(blk[2]) | (uint16_t(blk[3]) << 8);
            device const uint8_t* scales_l = blk + 4u;
            device const uint8_t* qs = blk + 8u;
            const uint ib32 = idx >> 5;
            const uint rem = idx & 31u;
            const int ls = int(((scales_l[ib32 / 2u] >> (4u * (ib32 & 1u))) & 0x0Fu)
                             | (((scales_h >> (2u * ib32)) & 3u) << 4));
            const float dl = d * float(ls - 32);
            const uint8_t b = qs[16u * ib32 + (rem & 15u)];
            const uint nib = (rem < 16u) ? (b & 0x0Fu) : (b >> 4);
            return dl * gguf_kvalues_iq4nl[nib];
        }
        case 11u: { // IQ4_NL
            const float d = gguf_half_at(blk);
            const uint8_t b = blk[2u + (idx & 15u)];
            const uint nib = (idx < 16u) ? (b & 0x0Fu) : (b >> 4);
            return d * gguf_kvalues_iq4nl[nib];
        }
        case 12u: { // IQ3_XXS
            const float d = gguf_half_at(blk);
            const uint ib32 = idx >> 5;
            const uint rem = idx & 31u;
            const uint il = rem >> 4;
            const uint j = rem & 15u;
            device const uint8_t* q3 = blk + 2u + 8u * ib32;
            device const uint8_t* gas = blk + 2u + 64u + 4u * ib32;
            const uint32_t aux32 = uint32_t(gas[0]) | (uint32_t(gas[1]) << 8)
                                 | (uint32_t(gas[2]) << 16) | (uint32_t(gas[3]) << 24);
            const float dl = d * (0.5f + float(aux32 >> 28)) * 0.5f;
            const uint g_idx = q3[4u * il + (j >> 2)];
            const uint k = j & 3u;
            const uint32_t gword = gguf_iq3xxs_grid[g_idx];
            const float gv = float((gword >> (8u * k)) & 0xFFu);
            const uint s_idx = (aux32 >> (14u * il + 7u * (j >> 3))) & 127u;
            const uint8_t signs = gguf_ksigns_iq2xs[s_idx];
            const float sgn = (signs & gguf_kmask_iq2xs[j & 7u]) != 0u ? -1.0f : 1.0f;
            return dl * gv * sgn;
        }
        case 13u: { // IQ3_S
            const float d = gguf_half_at(blk);
            const uint ib32 = idx >> 5;
            const uint rem = idx & 31u;
            const uint il = rem >> 4;
            const uint j = rem & 15u;
            device const uint8_t* qs = blk + 2u + 8u * ib32;
            device const uint8_t* qh_ptr = blk + 2u + 64u;
            device const uint8_t* signs_ptr = blk + 2u + 72u + 4u * ib32 + 2u * il;
            device const uint8_t* scales_ptr = blk + 2u + 104u;
            const uint8_t qh = qh_ptr[ib32] >> (4u * il);
            const float dl = d * float(1 + 2 * int((scales_ptr[ib32 / 2u] >> (4u * (ib32 & 1u))) & 0x0Fu));
            const uint grp = j >> 2;
            const uint k = j & 3u;
            const uint grid_idx = uint(qs[4u * il + grp]) | ((uint(qh) << (8u - grp)) & 256u);
            const uint32_t gword = gguf_iq3s_grid[grid_idx];
            const float gv = float((gword >> (8u * k)) & 0xFFu);
            const uint8_t sb = signs_ptr[j >> 3];
            const float sgn = (sb & gguf_kmask_iq2xs[j & 7u]) != 0u ? -1.0f : 1.0f;
            return dl * gv * sgn;
        }
        case 14u: { // IQ2_XXS
            const float d = gguf_half_at(blk);
            const uint ib32 = idx >> 5;
            const uint rem = idx & 31u;
            const uint il = rem >> 4;
            const uint j = rem & 15u;
            device const uint8_t* q2 = blk + 2u + 8u * ib32;
            const uint32_t aux_s = uint32_t(q2[4]) | (uint32_t(q2[5]) << 8)
                                 | (uint32_t(q2[6]) << 16) | (uint32_t(q2[7]) << 24);
            const float dl = d * (0.5f + float(aux_s >> 28)) * 0.25f;
            const uint grp = j >> 3;
            const uint k = j & 7u;
            const ulong gword = gguf_iq2xxs_grid[q2[2u * il + grp]];
            const float gv = float((gword >> (8u * k)) & 0xFFul);
            const uint s_idx = (aux_s >> (14u * il + 7u * grp)) & 127u;
            const float sgn = (gguf_ksigns_iq2xs[s_idx] & gguf_kmask_iq2xs[k]) != 0u ? -1.0f : 1.0f;
            return dl * gv * sgn;
        }
        case 15u: { // IQ2_XS
            const float d = gguf_half_at(blk);
            const uint ib32 = idx >> 5;
            const uint rem = idx & 31u;
            const uint il = rem >> 4;
            const uint j = rem & 15u;
            device const uint8_t* q2_b = blk + 2u + 8u * ib32;
            device const uint8_t* scales_ptr = blk + 2u + 64u;
            const float dl = d * (0.5f + float((scales_ptr[ib32] >> (4u * il)) & 0x0Fu)) * 0.25f;
            const uint grp = j >> 3;
            const uint k = j & 7u;
            const uint slot = 2u * il + grp;
            const uint16_t qw = uint16_t(q2_b[2u * slot]) | (uint16_t(q2_b[2u * slot + 1u]) << 8);
            const ulong gword = gguf_iq2xs_grid[qw & 511u];
            const float gv = float((gword >> (8u * k)) & 0xFFul);
            const float sgn = (gguf_ksigns_iq2xs[qw >> 9] & gguf_kmask_iq2xs[k]) != 0u ? -1.0f : 1.0f;
            return dl * gv * sgn;
        }
        case 16u: { // IQ2_S
            const float d = gguf_half_at(blk);
            const uint ib32 = idx >> 5;
            const uint rem = idx & 31u;
            const uint il = rem >> 4;
            const uint j = rem & 15u;
            device const uint8_t* qs = blk + 2u + 4u * ib32 + 2u * il;
            device const uint8_t* signs_ptr = qs + 32u;
            device const uint8_t* qh_ptr = blk + 2u + 64u;
            device const uint8_t* scales_ptr = blk + 2u + 72u;
            const uint8_t qh = qh_ptr[ib32] >> (4u * il);
            const float dl = d * (0.5f + float((scales_ptr[ib32] >> (4u * il)) & 0x0Fu)) * 0.25f;
            const uint grp = j >> 3;
            const uint k = j & 7u;
            const uint grid_idx = uint(qs[grp]) | ((uint(qh) << (8u - 2u * grp)) & 0x300u);
            const ulong gword = gguf_iq2s_grid[grid_idx];
            const float gv = float((gword >> (8u * k)) & 0xFFul);
            const float sgn = (signs_ptr[grp] & gguf_kmask_iq2xs[k]) != 0u ? -1.0f : 1.0f;
            return dl * gv * sgn;
        }
        case 17u: { // IQ1_S
            const float d = gguf_half_at(blk);
            const uint ib32 = idx >> 5;
            const uint rem = idx & 31u;
            const uint il = rem >> 4;
            const uint j = rem & 15u;
            device const uint8_t* qs = blk + 2u + 4u * ib32 + 2u * il;
            device const uint8_t* qh_b = blk + 2u + 32u + 2u * ib32;
            const uint16_t qh = uint16_t(qh_b[0]) | (uint16_t(qh_b[1]) << 8);
            const float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
            const float ml = dl * ((qh & 0x8000u) != 0u ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA));
            const uint16_t h = qh >> (6u * il);
            const uint grp = j >> 3;
            const uint k = j & 7u;
            const uint grid_idx = uint(qs[grp]) | ((uint(h) << (8u - 3u * grp)) & 0x700u);
            const uint32_t gword = gguf_iq1s_grid_gpu[grid_idx];
            const uint byte = (gword >> (8u * (k & 3u))) & 0xFFu;
            const float gv = float((k < 4u) ? (byte & 0x0Fu) : (byte >> 4));
            return dl * gv + ml;
        }
        case 18u: { // IQ1_M
            const uint ib32 = idx >> 5;
            const uint rem = idx & 31u;
            const uint il = rem >> 4;
            const uint j = rem & 15u;
            device const uint8_t* qs = blk + 4u * ib32 + 2u * il;
            device const uint8_t* qh = blk + 32u + 2u * ib32 + il;
            device const uint8_t* sc_b = blk + 48u;
            const uint16_t sc0 = uint16_t(sc_b[0]) | (uint16_t(sc_b[1]) << 8);
            const uint16_t sc1 = uint16_t(sc_b[2]) | (uint16_t(sc_b[3]) << 8);
            const uint16_t sc2 = uint16_t(sc_b[4]) | (uint16_t(sc_b[5]) << 8);
            const uint16_t sc3 = uint16_t(sc_b[6]) | (uint16_t(sc_b[7]) << 8);
            const uint16_t scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u)
                                     | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
            const float d = float(as_type<half>(scale_u16));
            const uint16_t sc_pair = ((ib32 >> 1) == 0u) ? sc0
                                   : (((ib32 >> 1) == 1u) ? sc1
                                   : (((ib32 >> 1) == 2u) ? sc2 : sc3));
            const float dl = d * float(2u * ((sc_pair >> (6u * (ib32 & 1u) + 3u * il)) & 7u) + 1u);
            const uint grp = j >> 3;
            const uint k = j & 7u;
            const bool sign_bit = (grp == 0u) ? ((qh[0] & 0x08u) != 0u) : ((qh[0] & 0x80u) != 0u);
            const float ml = dl * (sign_bit ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
            const uint grid_idx = uint(qs[grp]) | ((uint(qh[0]) << (8u - 4u * grp)) & 0x700u);
            const uint32_t gword = gguf_iq1s_grid_gpu[grid_idx];
            const uint byte = (gword >> (8u * (k & 3u))) & 0xFFu;
            const float gv = float((k < 4u) ? (byte & 0x0Fu) : (byte >> 4));
            return dl * gv + ml;
        }
        case 19u: { // MXFP4
            const float d = gguf_e8m0_to_fp32(blk[0]);
            const uint8_t b = blk[1u + (idx & 15u)];
            const uint nib = (idx < 16u) ? (b & 0x0Fu) : (b >> 4);
            return d * gguf_kvalues_mxfp4[nib];
        }
        case 20u: { // NVFP4
            const uint s = idx >> 4;
            const uint off = idx & 15u;
            const float d = gguf_ue4m3_to_fp32(blk[s]);
            const uint8_t b = blk[4u + 8u * s + (off & 7u)];
            const uint nib = (off < 8u) ? (b & 0x0Fu) : (b >> 4);
            return d * gguf_kvalues_mxfp4[nib];
        }
        case 21u: { // TQ1_0
            const float d = gguf_half_at(blk + 52u);
            const int pow3[5] = {1, 3, 9, 27, 81};
            int trit;
            if (idx < 160u) {
                const uint n = idx >> 5;
                const uint j = idx & 31u;
                const uint8_t q = uint8_t(int(blk[j]) * pow3[n]);
                trit = ((int(q) * 3) >> 8) - 1;
            } else if (idx < 240u) {
                const uint s = idx - 160u;
                const uint n = s >> 4;
                const uint j = s & 15u;
                const uint8_t q = uint8_t(int(blk[32u + j]) * pow3[n]);
                trit = ((int(q) * 3) >> 8) - 1;
            } else {
                const uint s = idx - 240u;
                const uint n = s >> 2;
                const uint j = s & 3u;
                const uint8_t q = uint8_t(int(blk[48u + j]) * pow3[n]);
                trit = ((int(q) * 3) >> 8) - 1;
            }
            return d * float(trit);
        }
        case 22u: { // TQ2_0
            const float d = gguf_half_at(blk + 64u);
            const uint byte = ((idx >> 7) & 1u) * 32u + (idx & 31u);
            const uint l = (idx >> 5) & 3u;
            const int v = int((blk[byte] >> (2u * l)) & 3u) - 1;
            return d * float(v);
        }
        default:
            return 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Zero-dequant GEMV: Y[M, N] = X[M, K] @ dequant(W[N, K])^T
// 4 simdgroups (128 threads) per threadgroup; 1 output row per simdgroup;
// up to 8 M rows share every streamed raw GGML block in registers.
// Grid: (ceil(N/4), ceil(M/8), 1), threadsPerTG: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void gguf_mul_mv_f32(
    device const float*        X [[buffer(0)]],
    device const uint8_t*      W [[buffer(1)]],
    device float*              Y [[buffer(2)]],
    constant GgufMatmulParams& p [[buffer(3)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort sg    [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id.x * 4u + uint(sg);
    const uint m_base = tg_id.y * 8u;
    const uint qk = gguf_block_elems(p.quant_type);
    const uint bb = gguf_block_bytes(p.quant_type);
    if (row >= p.N || m_base >= p.M || bb == 0u || (p.K % qk) != 0u) return;

    const uint m_count = min(8u, p.M - m_base);
    const uint blocks_per_row = p.K / qk;
    device const uint8_t* w_row = W + size_t(row) * blocks_per_row * bb;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint col = uint(lane); col < p.K; col += 32u) {
        const uint bi = col / qk;
        const uint idx = col - bi * qk;
        const float w = gguf_dequant_in_block(p.quant_type, w_row + size_t(bi) * bb, idx);
        for (uint mi = 0u; mi < m_count; ++mi) {
            acc[mi] = fma(X[size_t(m_base + mi) * p.K + col], w, acc[mi]);
        }
    }
    for (uint mi = 0u; mi < m_count; ++mi) {
        const float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            Y[size_t(m_base + mi) * p.N + row] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-dequant tiled GEMM for prefill: Y[M, N] = X[M, K] @ dequant(W[N, K])^T
// Tile: 16 rows (M) x 16 cols (N) x 32 K-step with threadgroup X/W staging.
// Grid: (ceil(N/16), ceil(M/16), 1), threadsPerTG: (16, 16, 1)
// ---------------------------------------------------------------------------
kernel void gguf_mul_mm_f32(
    device const float*        X [[buffer(0)]],
    device const uint8_t*      W [[buffer(1)]],
    device float*              Y [[buffer(2)]],
    constant GgufMatmulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid   [[thread_position_in_threadgroup]]
) {
    const uint m_idx = tg_id.y * 16u + tid.y;
    const uint n_idx = tg_id.x * 16u + tid.x;
    const uint qk = gguf_block_elems(p.quant_type);
    const uint bb = gguf_block_bytes(p.quant_type);
    if (bb == 0u || (p.K % qk) != 0u) return;

    const uint blocks_per_row = p.K / qk;
    threadgroup float sX[16][32];
    threadgroup float sW[16][32];

    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        // Cooperatively load X[m_base + tid.y, k0 + tid.x + {0, 16}]
        const uint k_a = k0 + tid.x;
        const uint k_b = k0 + tid.x + 16u;
        sX[tid.y][tid.x]       = (m_idx < p.M && k_a < p.K) ? X[size_t(m_idx) * p.K + k_a] : 0.0f;
        sX[tid.y][tid.x + 16u] = (m_idx < p.M && k_b < p.K) ? X[size_t(m_idx) * p.K + k_b] : 0.0f;

        // Cooperatively dequant W[n_base + tid.y, k0 + tid.x + {0, 16}]
        const uint w_row_idx = tg_id.x * 16u + tid.y;
        float wa = 0.0f;
        float wb = 0.0f;
        if (w_row_idx < p.N) {
            device const uint8_t* w_row = W + size_t(w_row_idx) * blocks_per_row * bb;
            if (k_a < p.K) {
                const uint bi = k_a / qk;
                wa = gguf_dequant_in_block(p.quant_type, w_row + size_t(bi) * bb, k_a - bi * qk);
            }
            if (k_b < p.K) {
                const uint bi = k_b / qk;
                wb = gguf_dequant_in_block(p.quant_type, w_row + size_t(bi) * bb, k_b - bi * qk);
            }
        }
        sW[tid.y][tid.x]       = wa;
        sW[tid.y][tid.x + 16u] = wb;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; ++kk) {
            acc = fma(sX[tid.y][kk], sW[tid.x][kk], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m_idx < p.M && n_idx < p.N) {
        Y[size_t(m_idx) * p.N + n_idx] = acc;
    }
}

// ---------------------------------------------------------------------------
// Zero-dequant MoE indexed GEMV (mul_mv_id):
// Y[m, slot, row] = X[shared_x ? m : (m*top_k + slot), :] @ dequant(W[ids[m,slot], row, :])^T
// Grid: (ceil(N/4), M * top_k, 1), threadsPerTG: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void gguf_mul_mv_id_f32(
    device const float*        X          [[buffer(0)]],
    device const uint8_t*      W          [[buffer(1)]],
    device const uint*         expert_ids [[buffer(2)]],
    device float*              Y          [[buffer(3)]],
    constant GgufMatmulParams& p          [[buffer(4)]],
    uint2  tg_id [[threadgroup_position_in_grid]],
    ushort sg    [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id.x * 4u + uint(sg);
    const uint mk = tg_id.y;
    const uint qk = gguf_block_elems(p.quant_type);
    const uint bb = gguf_block_bytes(p.quant_type);
    if (row >= p.N || mk >= p.M * p.top_k || bb == 0u || (p.K % qk) != 0u) return;

    const uint eid = expert_ids[mk];
    if (eid >= p.num_experts) return;

    const uint tok = mk / p.top_k;
    const uint x_row_idx = (p.shared_x != 0u) ? tok : mk;
    device const float* x_row = X + size_t(x_row_idx) * p.K;

    const uint blocks_per_row = p.K / qk;
    const size_t expert_stride = size_t(p.N) * blocks_per_row * bb;
    device const uint8_t* w_row = W + size_t(eid) * expert_stride + size_t(row) * blocks_per_row * bb;

    float acc = 0.0f;
    for (uint col = uint(lane); col < p.K; col += 32u) {
        const uint bi = col / qk;
        const uint idx = col - bi * qk;
        const float w = gguf_dequant_in_block(p.quant_type, w_row + size_t(bi) * bb, idx);
        acc = fma(x_row[col], w, acc);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[size_t(mk) * p.N + row] = sum;
    }
}
