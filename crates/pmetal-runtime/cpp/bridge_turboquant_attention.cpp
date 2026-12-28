// TurboQuant decode attention: one query token per row, over the compressed
// cold store plus an uncompressed tail, in two kernels.
//
// What the cache holds
//   cold    packed keys and values: per token, `ceil(D * bits / 32)` words of a
//           bitstream of Lloyd-Max centroid indices (the layout of
//           `bridge_turboquant_quant.cpp`) and one f32 scale (its norm times
//           the gain of its reconstruction). Keys and values are stored in
//           the *rotated* basis: a stored row is `Π x / |x|`.
//   dense   the first few tokens (attention sinks) and the most recent ones,
//           uncompressed, in the model's dtype and the original basis. The
//           recent ones live in a ring.
//
// The score of a cold token is `scale_k * <Π q, ĉ_k>` (ĉ the codebook entries
// its indices name) and the value it adds is `scale_v * ĉ_v` in the rotated
// basis, so the queries are rotated once per step and no key or value is ever
// rotated back. The accumulator of the cold blocks stays in the rotated basis
// and is rotated back once, after the merge.
//
// The block pass reads each key row 16 bytes at a time into registers and
// holds the queries in threadgroup memory as halves (a lane reads every query
// head's query for every token it scores, so those bytes bound the pass); the
// rounding is at most 5e-4 relative per element. A lookup table of centroids
// is a 16-entry threadgroup array: tables of 256 pairs bank-conflicted, and
// lookups by simd shuffle were slower still.
//
// Pass 1 (`attention_partials`)
//   One threadgroup is one simdgroup: it owns one run of `tokens_per_block`
//   tokens of one KV head, and attends to them for every query head that
//   shares the KV head (GQA), so a token is read and unpacked once for all of
//   them. A tile is 32 tokens. Scoring puts a token on each lane: the lane
//   unpacks its key row and accumulates one dot product per query head. The
//   tile's weights are then broadcast and the values accumulated with a
//   dimension slice on each lane, the way MLX's own vector SDPA does. Softmax
//   is online, in base 2: the query is pre-multiplied by `scale * log2(e)`.
//   Output: per (query row, block) the unnormalised accumulator, the running
//   max and the running sum.
//
// Pass 2 (`attention_merge`)
//   One threadgroup per query row merges that row's blocks with the usual
//   log-sum-exp rescale, rotates the cold part of the accumulator back with
//   `Π`, adds the dense part, divides by the normaliser (which includes an
//   optional per-head sink logit, as gpt-oss uses) and writes the output.
//
// Everything that changes from step to step is in the int32 `params` array,
// never in a template argument: a template argument is compiled into the
// kernel, and a value that moves every decode step would compile a new Metal
// library for each token.
//
//   params[0]  cold tokens            params[6]  blocks over the cold store
//   params[1]  sink tokens            params[7]  attention scale * log2(e), f32 bits
//   params[2]  ring capacity          params[8]  cold store capacity (tokens)
//   params[3]  ring start             params[9]  dense store capacity (tokens)
//   params[4]  ring length            params[10] total blocks
//   params[5]  tokens per block       params[11] 1 when the merge has sink logits
//                                     params[12] first cold token attended to
//                                     params[13] first dense token attended to
//                                     params[14] 1 when the cold keys are centred
//
// Centred keys. A real model's keys share a large component from token to
// token (a few channels sit far from zero in every token), and the error of
// a rotation-based quantizer is proportional to a vector's whole norm, so the
// part that carries the information, how a key differs from the others, is
// swamped. The cache therefore stores cold keys with a fixed per-head vector
// `mu` taken off. The softmax over a head's tokens is unchanged when the same
// constant is taken off every logit, so cold logits are `q . (k - mu)` and
// dense logits are shifted by `q . mu`, which this kernel computes (in the
// log-2 domain, as `row_shift`) for the dense blocks and the merge.
//
// The last two let a layer attend to a suffix of the sequence (a sliding
// window, a chunk of chunked attention) with no change in how the blocks are
// laid out: a segment's blocks tile `[first, count)`.
//
// Dense slot of logical dense token j: j < sinks ? j : sinks + (start + j - sinks) % cap.

#include "bridge_internal.h"

#include <map>
#include <mutex>
#include <string>

static const char* TURBOQUANT_ATTENTION_PARTIALS_SOURCE = R"(
    constexpr uint kD = (uint)DIM;
    constexpr uint kD4 = kD / 4u;
    constexpr uint kDv = (uint)VDIM;
    constexpr uint kBk = (uint)KBITS;
    constexpr uint kBv = (uint)VBITS;
    constexpr uint kG = (uint)GROUPS;
    constexpr uint kHkv = (uint)KV_HEADS;
    constexpr uint kWk = (kD * kBk + 31u) / 32u;
    constexpr uint kWv = (kDv * kBv + 31u) / 32u;
    constexpr uint kVpl = (kDv + 31u) / 32u;
    constexpr uint kMaskK = (1u << kBk) - 1u;
    constexpr uint kMaskV = (1u << kBv) - 1u;

    // The queries live in threadgroup memory as halves: every lane reads all of them
    // for each token, so the bytes read (not the precision, 1e-3 relative on a
    // logit next to a quantization error of 1e-1) are what the key pass pays for.
    threadgroup half4 lds_q[kG * kD4];
    threadgroup float lds_cbk[1u << kBk];
    threadgroup float lds_cbv[1u << kBv];

    const int n_cold_default = params[0];
    const int n_sink_default = params[1];
    const int ring_cap = params[2];
    const int ring_start_default = params[3];
    const int ring_len_default = params[4];
    const int tokens_per_block = params[5];
    const int blocks_cold = params[6];
    const float qscale = as_type<float>(params[7]);
    const uint cap_cold = (uint)params[8];
    const uint cap_dense = (uint)params[9];
    const uint n_blocks = (uint)params[10];
    const bool has_batch_meta = params[15] != 0;

    const uint blk = threadgroup_position_in_grid.x;
    const uint kv = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint batch = kv / kHkv;
    const uint hk = kv % kHkv;
    const uint r0 = batch * (kHkv * kG) + hk * kG;

    const int n_cold = has_batch_meta ? batch_meta[(ulong)batch * 6u + 0u] : n_cold_default;
    const int n_sink = has_batch_meta ? batch_meta[(ulong)batch * 6u + 1u] : n_sink_default;
    const int ring_start = has_batch_meta ? batch_meta[(ulong)batch * 6u + 2u] : ring_start_default;
    const int ring_len = has_batch_meta ? batch_meta[(ulong)batch * 6u + 3u] : ring_len_default;
    const int cold_first = has_batch_meta ? batch_meta[(ulong)batch * 6u + 4u] : params[12];
    const int dense_first = has_batch_meta ? batch_meta[(ulong)batch * 6u + 5u] : params[13];

    const bool cold = (int)blk < blocks_cold;
    const int n_dense = n_sink + ring_len;
    const int seg_blk = cold ? (int)blk : (int)blk - blocks_cold;
    const int t_begin = (cold ? cold_first : dense_first) + seg_blk * tokens_per_block;
    const int t_end = min(t_begin + tokens_per_block, cold ? n_cold : n_dense);

    if (cold) {
        const device float4* q4 = (const device float4*)(q_rot + (ulong)r0 * kD);
        for (uint i = lane; i < kG * kD4; i += 32u) {
            lds_q[i] = half4(clamp(q4[i] * qscale, -65504.0f, 65504.0f));
        }
        for (uint i = lane; i < (1u << kBk); i += 32u) {
            lds_cbk[i] = cb_k[i];
        }
        for (uint i = lane; i < (1u << kBv); i += 32u) {
            lds_cbv[i] = cb_v[i];
        }
    } else {
        for (uint i = lane; i < kG * kD4; i += 32u) {
            const ulong b = (ulong)r0 * kD + (ulong)i * 4u;
            lds_q[i] = half4(clamp(float4(float(q[b]), float(q[b + 1u]), float(q[b + 2u]), float(q[b + 3u])) * qscale, -65504.0f, 65504.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Cold keys are stored with the per-head centre `mu` taken off, so every
    // cold logit is `q . (k - mu)`. Dense keys are stored whole, and give their
    // logit back shifted by the same `q . mu`; the softmax over a head's
    // tokens does not care which constant is taken off all of them.
    // Cold Split-K blocks with `blk > 0` never read `shift[g]` (only dense
    // blocks subtract it and only `blk == 0` publishes `row_shift` for merge),
    // so skip the device reads of `q` and `center` for those blocks.
    float shift[kG];
    for (uint g = 0u; g < kG; ++g) {
        shift[g] = 0.0f;
    }
    if (params[14] != 0 && (!cold || blk == 0u)) {
        // MLX may bind a small `center` in the constant address space, so it
        // is indexed, not aliased through a `device` pointer.
        for (uint g = 0u; g < kG; ++g) {
            float part = 0.0f;
            for (uint d = lane; d < kD; d += 32u) {
                part += float(q[(ulong)(r0 + g) * kD + d]) * center[(ulong)kv * kD + d];
            }
            shift[g] = simd_sum(part) * qscale;
        }
    }
    if (blk == 0u && lane == 0u) {
        for (uint g = 0u; g < kG; ++g) {
            row_shift[r0 + g] = shift[g];
        }
    }

    if (t_begin >= t_end) {
        for (uint g = 0u; g < kG; ++g) {
            const ulong cell = (ulong)(r0 + g) * n_blocks + blk;
            if (lane == 0u) {
                part_m[cell] = -INFINITY;
                part_l[cell] = 0.0f;
            }
            for (uint i = 0u; i < kVpl; ++i) {
                const uint d = lane * kVpl + i;
                if (d < kDv) {
                    part_acc[cell * kDv + d] = 0.0f;
                }
            }
        }
        return;
    }

    float m[kG];
    float l[kG];
    float acc[kG][kVpl];
    for (uint g = 0u; g < kG; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        for (uint i = 0u; i < kVpl; ++i) {
            acc[g][i] = 0.0f;
        }
    }

    for (int t0 = t_begin; t0 < t_end; t0 += 32) {
        const int t = t0 + (int)lane;
        const bool valid = t < t_end;

        // Score one token per lane, for every query head of the KV head.
        float s[kG];
        for (uint g = 0u; g < kG; ++g) {
            s[g] = 0.0f;
        }
        float vscale = 1.0f;
        if (valid) {
            if (cold) {
                const ulong tok = (ulong)kv * cap_cold + (uint)t;
                const device uint* row = k_packed + tok * kWk;
                // The row's words in registers, loaded 16 bytes at a time; the
                // loops below have compile-time bounds, so every index into
                // them is static after unrolling.
                uint wv[kWk];
                const device packed_uint4* row4 = (const device packed_uint4*)row;
                #pragma clang loop unroll(full)
                for (uint w = 0u; w + 4u <= kWk; w += 4u) {
                    const packed_uint4 v4 = row4[w / 4u];
                    wv[w] = v4[0];
                    wv[w + 1u] = v4[1];
                    wv[w + 2u] = v4[2];
                    wv[w + 3u] = v4[3];
                }
                #pragma clang loop unroll(full)
                for (uint w = (kWk / 4u) * 4u; w < kWk; ++w) {
                    wv[w] = row[w];
                }
                #pragma clang loop unroll(full)
                for (uint i4 = 0u; i4 < kD4; ++i4) {
                    float c[4];
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 4u; ++k) {
                        const uint bit = (i4 * 4u + k) * kBk;
                        const uint wi = bit >> 5u;
                        const uint off = bit & 31u;
                        uint x = wv[wi] >> off;
                        if (off + kBk > 32u) {
                            x |= wv[wi + 1u] << (32u - off);
                        }
                        c[k] = lds_cbk[x & kMaskK];
                    }
                    const float4 cv = float4(c[0], c[1], c[2], c[3]);
                    for (uint g = 0u; g < kG; ++g) {
                        s[g] += dot(float4(lds_q[g * kD4 + i4]), cv);
                    }
                }
                const float kn = k_scale[tok];
                for (uint g = 0u; g < kG; ++g) {
                    s[g] *= kn;
                }
                vscale = v_scale[tok];
            } else {
                const uint slot = t < n_sink
                    ? (uint)t
                    : (uint)n_sink + (uint)((ring_start + (t - n_sink)) % ring_cap);
                auto kr = dense_k + ((ulong)kv * cap_dense + slot) * kD;
                for (uint i4 = 0u; i4 < kD4; ++i4) {
                    const float4 cv = float4(
                        float(kr[i4 * 4u]), float(kr[i4 * 4u + 1u]),
                        float(kr[i4 * 4u + 2u]), float(kr[i4 * 4u + 3u]));
                    for (uint g = 0u; g < kG; ++g) {
                        s[g] += dot(float4(lds_q[g * kD4 + i4]), cv);
                    }
                }
                for (uint g = 0u; g < kG; ++g) {
                    s[g] -= shift[g];
                }
            }
        }

        // Online softmax over the tile, in base 2.
        float pv[kG];
        for (uint g = 0u; g < kG; ++g) {
            const float sv = valid ? s[g] : -INFINITY;
            const float new_m = max(m[g], simd_max(sv));
            const float alpha = (new_m == -INFINITY) ? 1.0f : exp2(m[g] - new_m);
            const float p = (valid && new_m != -INFINITY) ? exp2(sv - new_m) : 0.0f;
            l[g] = l[g] * alpha + simd_sum(p);
            m[g] = new_m;
            for (uint i = 0u; i < kVpl; ++i) {
                acc[g][i] *= alpha;
            }
            pv[g] = p * vscale;
        }

        // Accumulate the tile's values, a slice of the dimensions per lane.
        const int tile = min(32, t_end - t0);
        for (int j = 0; j < tile; ++j) {
            float p[kG];
            for (uint g = 0u; g < kG; ++g) {
                p[g] = simd_broadcast(pv[g], (ushort)j);
            }
            const int tj = t0 + j;
            if (cold) {
                const ulong tok = (ulong)kv * cap_cold + (uint)tj;
                const device uint* vrow = v_packed + tok * kWv;
                for (uint i = 0u; i < kVpl; ++i) {
                    const uint d = lane * kVpl + i;
                    if (d < kDv) {
                        const uint bit = d * kBv;
                        const uint wi = bit >> 5u;
                        const uint off = bit & 31u;
                        uint x = vrow[wi] >> off;
                        if (off + kBv > 32u) {
                            x |= vrow[wi + 1u] << (32u - off);
                        }
                        const float c = lds_cbv[x & kMaskV];
                        for (uint g = 0u; g < kG; ++g) {
                            acc[g][i] = fma(p[g], c, acc[g][i]);
                        }
                    }
                }
            } else {
                const uint slot = tj < n_sink
                    ? (uint)tj
                    : (uint)n_sink + (uint)((ring_start + (tj - n_sink)) % ring_cap);
                auto vr = dense_v + ((ulong)kv * cap_dense + slot) * kDv;
                for (uint i = 0u; i < kVpl; ++i) {
                    const uint d = lane * kVpl + i;
                    if (d < kDv) {
                        const float c = float(vr[d]);
                        for (uint g = 0u; g < kG; ++g) {
                            acc[g][i] = fma(p[g], c, acc[g][i]);
                        }
                    }
                }
            }
        }
    }

    for (uint g = 0u; g < kG; ++g) {
        const ulong cell = (ulong)(r0 + g) * n_blocks + blk;
        if (lane == 0u) {
            part_m[cell] = m[g];
            part_l[cell] = l[g];
        }
        for (uint i = 0u; i < kVpl; ++i) {
            const uint d = lane * kVpl + i;
            if (d < kDv) {
                part_acc[cell * kDv + d] = acc[g][i];
            }
        }
    }
)";

static const char* TURBOQUANT_ATTENTION_MERGE_SOURCE = R"(
    constexpr uint kDv = (uint)VDIM;
    constexpr uint kHq = (uint)Q_HEADS;
    constexpr uint kThreads = 128u;

    threadgroup float lds_cold[kDv];
    threadgroup float lds_dense[kDv];
    threadgroup float lds_max[kThreads / 32u];

    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint simd_id = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n_blocks = (uint)params[10];
    const uint blocks_cold = (uint)params[6];
    const bool has_sink = params[11] != 0;
    const float log2e = 1.4426950408889634f;

    float mx = -INFINITY;
    for (uint b = tid; b < n_blocks; b += kThreads) {
        mx = max(mx, part_m[(ulong)row * n_blocks + b]);
    }
    float sink_l2 = -INFINITY;
    if (has_sink) {
        sink_l2 = sinks[row % kHq] * log2e - row_shift[row];
    }
    mx = simd_max(mx);
    if (lane == 0u) {
        lds_max[simd_id] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_all = sink_l2;
    for (uint i = 0u; i < kThreads / 32u; ++i) {
        m_all = max(m_all, lds_max[i]);
    }

    // Normaliser. Every thread computes it; it is a handful of blocks.
    float denom = 0.0f;
    if (m_all != -INFINITY) {
        for (uint b = 0u; b < n_blocks; ++b) {
            const ulong cell = (ulong)row * n_blocks + b;
            denom += exp2(part_m[cell] - m_all) * part_l[cell];
        }
        if (has_sink) {
            denom += exp2(sink_l2 - m_all);
        }
    }

    for (uint d = tid; d < kDv; d += kThreads) {
        float cold_acc = 0.0f;
        float dense_acc = 0.0f;
        if (m_all != -INFINITY) {
            for (uint b = 0u; b < n_blocks; ++b) {
                const ulong cell = (ulong)row * n_blocks + b;
                const float w = exp2(part_m[cell] - m_all);
                const float a = part_acc[cell * kDv + d];
                if (b < blocks_cold) {
                    cold_acc = fma(w, a, cold_acc);
                } else {
                    dense_acc = fma(w, a, dense_acc);
                }
            }
        }
        lds_cold[d] = cold_acc;
        lds_dense[d] = dense_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < kDv; d += kThreads) {
        float rotated_back = 0.0f;
        if (blocks_cold > 0u) {
            for (uint j = 0u; j < kDv; ++j) {
                rotated_back = fma(lds_cold[j], inv_rot[(ulong)j * kDv + d], rotated_back);
            }
        }
        tq_store(out + (ulong)row * kDv + d,
                 denom > 0.0f ? (rotated_back + lds_dense[d]) / denom : 0.0f);
    }
)";

// The merge writes in the queries' dtype, which is not known to the source.
static const char* TURBOQUANT_ATTENTION_HEADER = R"(
    template <typename T, typename U>
    METAL_FUNC void tq_store(device T* destination, U value) {
        *destination = static_cast<T>(value);
    }
)";

static std::string dtype_tag(mlx::core::Dtype dt) {
    using namespace mlx::core;
    if (dt == float32) return "f32";
    if (dt == float16) return "f16";
    if (dt == bfloat16) return "bf16";
    throw std::invalid_argument("[turboquant_attention] only f32, f16 and bf16 inputs are supported");
}


// Heap-allocate and intentionally leak MLX CustomKernelFunction caches and
// their mutexes to avoid cross-DSO __cxa_atexit teardown races with
// libmlx.dylib.
static mlx::core::fast::CustomKernelFunction& get_attention_partials_kernel(const std::string& tag) {
    static auto* mutex = new std::mutex();
    static auto* kernels = new std::map<std::string, mlx::core::fast::CustomKernelFunction>();
    std::lock_guard<std::mutex> lock(*mutex);
    auto it = kernels->find(tag);
    if (it == kernels->end()) {
        it = kernels->emplace(tag, mlx::core::fast::metal_kernel(
            "turboquant_attention_partials_" + tag,
            {"q", "q_rot", "k_packed", "k_scale", "v_packed", "v_scale",
             "cb_k", "cb_v", "dense_k", "dense_v", "params", "center", "batch_meta"},
            {"part_acc", "part_m", "part_l", "row_shift"},
            TURBOQUANT_ATTENTION_PARTIALS_SOURCE,
            "",
            true,
            false)).first;
    }
    return it->second;
}

static mlx::core::fast::CustomKernelFunction& get_attention_merge_kernel() {
    static auto* kernel = new mlx::core::fast::CustomKernelFunction(
        mlx::core::fast::metal_kernel(
            "turboquant_attention_merge",
            {"part_acc", "part_m", "part_l", "inv_rot", "sinks", "row_shift", "params"},
            {"out"},
            TURBOQUANT_ATTENTION_MERGE_SOURCE,
            TURBOQUANT_ATTENTION_HEADER,
            true,
            false));
    return *kernel;
}

// ---------------------------------------------------------------------------
// Fused 2-group mixed-precision TurboQuant decode attention (Q2.5 / Q3.5)
// ---------------------------------------------------------------------------
//
// Scores outlier channels [0..DIM_OUT) at KBITS_OUT and regular channels
// [DIM_OUT..DIM_OUT+DIM_REG) at KBITS_REG directly against packed cold stores
// in a single pass, combining their logits into one online softmax weight and
// accumulating outlier [0..VDIM_OUT) and regular [VDIM_OUT..VDIM) value
// channels without materializing full dequantized KV tensors.
//
// `params[0..14]` follow the uniform layout; `params[15]` is `cap_cold_reg`.
// Queries `q`, `dense_k`, `dense_v`, and `center` are in split channel order
// `[outlier | regular]`; `q_rot` is `[q_rot_out | q_rot_reg]` in f32.
static const char* TURBOQUANT_MIXED_ATTENTION_PARTIALS_SOURCE = R"(
    constexpr uint kDOut = (uint)DIM_OUT;
    constexpr uint kDReg = (uint)DIM_REG;
    constexpr uint kD = kDOut + kDReg;
    constexpr uint kDOut4 = kDOut / 4u;
    constexpr uint kDReg4 = kDReg / 4u;
    constexpr uint kD4 = kD / 4u;
    constexpr uint kDvOut = (uint)VDIM_OUT;
    constexpr uint kDvReg = (uint)VDIM_REG;
    constexpr uint kDv = kDvOut + kDvReg;
    constexpr uint kBkOut = (uint)KBITS_OUT;
    constexpr uint kBkReg = (uint)KBITS_REG;
    constexpr uint kBvOut = (uint)VBITS_OUT;
    constexpr uint kBvReg = (uint)VBITS_REG;
    constexpr uint kG = (uint)GROUPS;
    constexpr uint kHkv = (uint)KV_HEADS;
    constexpr uint kWkOut = (kDOut * kBkOut + 31u) / 32u;
    constexpr uint kWkReg = (kDReg * kBkReg + 31u) / 32u;
    constexpr uint kWvOut = (kDvOut * kBvOut + 31u) / 32u;
    constexpr uint kWvReg = (kDvReg * kBvReg + 31u) / 32u;
    constexpr uint kVpl = (kDv + 31u) / 32u;
    constexpr uint kMaskKOut = (1u << kBkOut) - 1u;
    constexpr uint kMaskKReg = (1u << kBkReg) - 1u;
    constexpr uint kMaskVOut = (1u << kBvOut) - 1u;
    constexpr uint kMaskVReg = (1u << kBvReg) - 1u;

    threadgroup half4 lds_q[kG * kD4];
    threadgroup float lds_cbk_out[1u << kBkOut];
    threadgroup float lds_cbk_reg[1u << kBkReg];
    threadgroup float lds_cbv_out[1u << kBvOut];
    threadgroup float lds_cbv_reg[1u << kBvReg];

    const int n_cold_default = params[0];
    const int n_sink_default = params[1];
    const int ring_cap = params[2];
    const int ring_start_default = params[3];
    const int ring_len_default = params[4];
    const int tokens_per_block = params[5];
    const int blocks_cold = params[6];
    const float qscale = as_type<float>(params[7]);
    const uint cap_cold_out = (uint)params[8];
    const uint cap_dense = (uint)params[9];
    const uint n_blocks = (uint)params[10];
    const uint cap_cold_reg = (uint)params[15];
    const bool has_batch_meta = params[16] != 0;

    const uint blk = threadgroup_position_in_grid.x;
    const uint kv = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint batch = kv / kHkv;
    const uint hk = kv % kHkv;
    const uint r0 = batch * (kHkv * kG) + hk * kG;

    const int n_cold = has_batch_meta ? batch_meta[(ulong)batch * 6u + 0u] : n_cold_default;
    const int n_sink = has_batch_meta ? batch_meta[(ulong)batch * 6u + 1u] : n_sink_default;
    const int ring_start = has_batch_meta ? batch_meta[(ulong)batch * 6u + 2u] : ring_start_default;
    const int ring_len = has_batch_meta ? batch_meta[(ulong)batch * 6u + 3u] : ring_len_default;
    const int cold_first = has_batch_meta ? batch_meta[(ulong)batch * 6u + 4u] : params[12];
    const int dense_first = has_batch_meta ? batch_meta[(ulong)batch * 6u + 5u] : params[13];

    const bool cold = (int)blk < blocks_cold;
    const int n_dense = n_sink + ring_len;
    const int seg_blk = cold ? (int)blk : (int)blk - blocks_cold;
    const int t_begin = (cold ? cold_first : dense_first) + seg_blk * tokens_per_block;
    const int t_end = min(t_begin + tokens_per_block, cold ? n_cold : n_dense);

    if (cold) {
        const device float4* q4 = (const device float4*)(q_rot + (ulong)r0 * kD);
        for (uint i = lane; i < kG * kD4; i += 32u) {
            lds_q[i] = half4(clamp(q4[i] * qscale, -65504.0f, 65504.0f));
        }
        for (uint i = lane; i < (1u << kBkOut); i += 32u) {
            lds_cbk_out[i] = cb_k_out[i];
        }
        for (uint i = lane; i < (1u << kBkReg); i += 32u) {
            lds_cbk_reg[i] = cb_k_reg[i];
        }
        for (uint i = lane; i < (1u << kBvOut); i += 32u) {
            lds_cbv_out[i] = cb_v_out[i];
        }
        for (uint i = lane; i < (1u << kBvReg); i += 32u) {
            lds_cbv_reg[i] = cb_v_reg[i];
        }
    } else {
        for (uint i = lane; i < kG * kD4; i += 32u) {
            const ulong b = (ulong)r0 * kD + (ulong)i * 4u;
            lds_q[i] = half4(clamp(
                float4(float(q[b]), float(q[b + 1u]), float(q[b + 2u]), float(q[b + 3u])) * qscale,
                -65504.0f, 65504.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float shift[kG];
    for (uint g = 0u; g < kG; ++g) {
        shift[g] = 0.0f;
    }
    if (params[14] != 0 && (!cold || blk == 0u)) {
        for (uint g = 0u; g < kG; ++g) {
            float part = 0.0f;
            for (uint d = lane; d < kD; d += 32u) {
                part += float(q[(ulong)(r0 + g) * kD + d]) * center[(ulong)kv * kD + d];
            }
            shift[g] = simd_sum(part) * qscale;
        }
    }
    if (blk == 0u && lane == 0u) {
        for (uint g = 0u; g < kG; ++g) {
            row_shift[r0 + g] = shift[g];
        }
    }

    if (t_begin >= t_end) {
        for (uint g = 0u; g < kG; ++g) {
            const ulong cell = (ulong)(r0 + g) * n_blocks + blk;
            if (lane == 0u) {
                part_m[cell] = -INFINITY;
                part_l[cell] = 0.0f;
            }
            for (uint i = 0u; i < kVpl; ++i) {
                const uint d = lane * kVpl + i;
                if (d < kDv) {
                    part_acc[cell * kDv + d] = 0.0f;
                }
            }
        }
        return;
    }

    float m[kG];
    float l[kG];
    float acc[kG][kVpl];
    for (uint g = 0u; g < kG; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        for (uint i = 0u; i < kVpl; ++i) {
            acc[g][i] = 0.0f;
        }
    }

    for (int t0 = t_begin; t0 < t_end; t0 += 32) {
        const int t = t0 + (int)lane;
        const bool valid = t < t_end;

        float s[kG];
        for (uint g = 0u; g < kG; ++g) {
            s[g] = 0.0f;
        }
        float vscale_out = 1.0f;
        float vscale_reg = 1.0f;

        if (valid) {
            if (cold) {
                const ulong tok_out = (ulong)kv * cap_cold_out + (uint)t;
                const ulong tok_reg = (ulong)kv * cap_cold_reg + (uint)t;
                float s_out[kG];
                float s_reg[kG];
                for (uint g = 0u; g < kG; ++g) {
                    s_out[g] = 0.0f;
                    s_reg[g] = 0.0f;
                }

                // Outlier key channels [0 .. kDOut).
                {
                    const device uint* row = k_packed_out + tok_out * kWkOut;
                    uint wv[kWkOut];
                    const device packed_uint4* row4 = (const device packed_uint4*)row;
                    #pragma clang loop unroll(full)
                    for (uint w = 0u; w + 4u <= kWkOut; w += 4u) {
                        const packed_uint4 v4 = row4[w / 4u];
                        wv[w] = v4[0];
                        wv[w + 1u] = v4[1];
                        wv[w + 2u] = v4[2];
                        wv[w + 3u] = v4[3];
                    }
                    #pragma clang loop unroll(full)
                    for (uint w = (kWkOut / 4u) * 4u; w < kWkOut; ++w) {
                        wv[w] = row[w];
                    }
                    #pragma clang loop unroll(full)
                    for (uint i4 = 0u; i4 < kDOut4; ++i4) {
                        float c[4];
                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < 4u; ++k) {
                            const uint bit = (i4 * 4u + k) * kBkOut;
                            const uint wi = bit >> 5u;
                            const uint off = bit & 31u;
                            uint x = wv[wi] >> off;
                            if (off + kBkOut > 32u) {
                                x |= wv[wi + 1u] << (32u - off);
                            }
                            c[k] = lds_cbk_out[x & kMaskKOut];
                        }
                        const float4 cv = float4(c[0], c[1], c[2], c[3]);
                        for (uint g = 0u; g < kG; ++g) {
                            s_out[g] += dot(float4(lds_q[g * kD4 + i4]), cv);
                        }
                    }
                }

                // Regular key channels [kDOut .. kD).
                {
                    const device uint* row = k_packed_reg + tok_reg * kWkReg;
                    uint wv[kWkReg];
                    const device packed_uint4* row4 = (const device packed_uint4*)row;
                    #pragma clang loop unroll(full)
                    for (uint w = 0u; w + 4u <= kWkReg; w += 4u) {
                        const packed_uint4 v4 = row4[w / 4u];
                        wv[w] = v4[0];
                        wv[w + 1u] = v4[1];
                        wv[w + 2u] = v4[2];
                        wv[w + 3u] = v4[3];
                    }
                    #pragma clang loop unroll(full)
                    for (uint w = (kWkReg / 4u) * 4u; w < kWkReg; ++w) {
                        wv[w] = row[w];
                    }
                    #pragma clang loop unroll(full)
                    for (uint i4 = 0u; i4 < kDReg4; ++i4) {
                        float c[4];
                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < 4u; ++k) {
                            const uint bit = (i4 * 4u + k) * kBkReg;
                            const uint wi = bit >> 5u;
                            const uint off = bit & 31u;
                            uint x = wv[wi] >> off;
                            if (off + kBkReg > 32u) {
                                x |= wv[wi + 1u] << (32u - off);
                            }
                            c[k] = lds_cbk_reg[x & kMaskKReg];
                        }
                        const float4 cv = float4(c[0], c[1], c[2], c[3]);
                        for (uint g = 0u; g < kG; ++g) {
                            s_reg[g] += dot(float4(lds_q[g * kD4 + kDOut4 + i4]), cv);
                        }
                    }
                }

                const float kn_out = k_scale_out[tok_out];
                const float kn_reg = k_scale_reg[tok_reg];
                for (uint g = 0u; g < kG; ++g) {
                    s[g] = fma(s_out[g], kn_out, s_reg[g] * kn_reg);
                }
                vscale_out = v_scale_out[tok_out];
                vscale_reg = v_scale_reg[tok_reg];
            } else {
                const uint slot = t < n_sink
                    ? (uint)t
                    : (uint)n_sink + (uint)((ring_start + (t - n_sink)) % ring_cap);
                auto kr = dense_k + ((ulong)kv * cap_dense + slot) * kD;
                for (uint i4 = 0u; i4 < kD4; ++i4) {
                    const float4 cv = float4(
                        float(kr[i4 * 4u]), float(kr[i4 * 4u + 1u]),
                        float(kr[i4 * 4u + 2u]), float(kr[i4 * 4u + 3u]));
                    for (uint g = 0u; g < kG; ++g) {
                        s[g] += dot(float4(lds_q[g * kD4 + i4]), cv);
                    }
                }
                for (uint g = 0u; g < kG; ++g) {
                    s[g] -= shift[g];
                }
            }
        }

        // Online softmax over the tile, in base 2.
        float pv_out[kG];
        float pv_reg[kG];
        for (uint g = 0u; g < kG; ++g) {
            const float sv = valid ? s[g] : -INFINITY;
            const float new_m = max(m[g], simd_max(sv));
            const float alpha = (new_m == -INFINITY) ? 1.0f : exp2(m[g] - new_m);
            const float p = (valid && new_m != -INFINITY) ? exp2(sv - new_m) : 0.0f;
            l[g] = l[g] * alpha + simd_sum(p);
            m[g] = new_m;
            for (uint i = 0u; i < kVpl; ++i) {
                acc[g][i] *= alpha;
            }
            pv_out[g] = p * vscale_out;
            pv_reg[g] = p * vscale_reg;
        }

        const int tile = min(32, t_end - t0);
        for (int j = 0; j < tile; ++j) {
            float p_out[kG];
            float p_reg[kG];
            for (uint g = 0u; g < kG; ++g) {
                p_out[g] = simd_broadcast(pv_out[g], (ushort)j);
                p_reg[g] = simd_broadcast(pv_reg[g], (ushort)j);
            }
            const int tj = t0 + j;
            if (cold) {
                const ulong tok_out = (ulong)kv * cap_cold_out + (uint)tj;
                const ulong tok_reg = (ulong)kv * cap_cold_reg + (uint)tj;
                const device uint* vrow_out = v_packed_out + tok_out * kWvOut;
                const device uint* vrow_reg = v_packed_reg + tok_reg * kWvReg;
                for (uint i = 0u; i < kVpl; ++i) {
                    const uint d = lane * kVpl + i;
                    if (d < kDvOut) {
                        const uint bit = d * kBvOut;
                        const uint wi = bit >> 5u;
                        const uint off = bit & 31u;
                        uint x = vrow_out[wi] >> off;
                        if (off + kBvOut > 32u) {
                            x |= vrow_out[wi + 1u] << (32u - off);
                        }
                        const float c = lds_cbv_out[x & kMaskVOut];
                        for (uint g = 0u; g < kG; ++g) {
                            acc[g][i] = fma(p_out[g], c, acc[g][i]);
                        }
                    } else if (d < kDv) {
                        const uint dr = d - kDvOut;
                        const uint bit = dr * kBvReg;
                        const uint wi = bit >> 5u;
                        const uint off = bit & 31u;
                        uint x = vrow_reg[wi] >> off;
                        if (off + kBvReg > 32u) {
                            x |= vrow_reg[wi + 1u] << (32u - off);
                        }
                        const float c = lds_cbv_reg[x & kMaskVReg];
                        for (uint g = 0u; g < kG; ++g) {
                            acc[g][i] = fma(p_reg[g], c, acc[g][i]);
                        }
                    }
                }
            } else {
                const uint slot = tj < n_sink
                    ? (uint)tj
                    : (uint)n_sink + (uint)((ring_start + (tj - n_sink)) % ring_cap);
                auto vr = dense_v + ((ulong)kv * cap_dense + slot) * kDv;
                for (uint i = 0u; i < kVpl; ++i) {
                    const uint d = lane * kVpl + i;
                    if (d < kDv) {
                        const float c = float(vr[d]);
                        for (uint g = 0u; g < kG; ++g) {
                            acc[g][i] = fma(p_out[g], c, acc[g][i]);
                        }
                    }
                }
            }
        }
    }

    for (uint g = 0u; g < kG; ++g) {
        const ulong cell = (ulong)(r0 + g) * n_blocks + blk;
        if (lane == 0u) {
            part_m[cell] = m[g];
            part_l[cell] = l[g];
        }
        for (uint i = 0u; i < kVpl; ++i) {
            const uint d = lane * kVpl + i;
            if (d < kDv) {
                part_acc[cell * kDv + d] = acc[g][i];
            }
        }
    }
)";

static const char* TURBOQUANT_MIXED_ATTENTION_MERGE_SOURCE = R"(
    constexpr uint kDvOut = (uint)VDIM_OUT;
    constexpr uint kDvReg = (uint)VDIM_REG;
    constexpr uint kDv = kDvOut + kDvReg;
    constexpr uint kHq = (uint)Q_HEADS;
    constexpr uint kThreads = 128u;

    threadgroup float lds_cold[kDv];
    threadgroup float lds_dense[kDv];
    threadgroup float lds_max[kThreads / 32u];

    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint simd_id = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n_blocks = (uint)params[10];
    const uint blocks_cold = (uint)params[6];
    const bool has_sink = params[11] != 0;
    const float log2e = 1.4426950408889634f;

    float mx = -INFINITY;
    for (uint b = tid; b < n_blocks; b += kThreads) {
        mx = max(mx, part_m[(ulong)row * n_blocks + b]);
    }
    float sink_l2 = -INFINITY;
    if (has_sink) {
        sink_l2 = sinks[row % kHq] * log2e - row_shift[row];
    }
    mx = simd_max(mx);
    if (lane == 0u) {
        lds_max[simd_id] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_all = sink_l2;
    for (uint i = 0u; i < kThreads / 32u; ++i) {
        m_all = max(m_all, lds_max[i]);
    }

    float denom = 0.0f;
    if (m_all != -INFINITY) {
        for (uint b = 0u; b < n_blocks; ++b) {
            const ulong cell = (ulong)row * n_blocks + b;
            denom += exp2(part_m[cell] - m_all) * part_l[cell];
        }
        if (has_sink) {
            denom += exp2(sink_l2 - m_all);
        }
    }

    for (uint d = tid; d < kDv; d += kThreads) {
        float cold_acc = 0.0f;
        float dense_acc = 0.0f;
        if (m_all != -INFINITY) {
            for (uint b = 0u; b < n_blocks; ++b) {
                const ulong cell = (ulong)row * n_blocks + b;
                const float w = exp2(part_m[cell] - m_all);
                const float a = part_acc[cell * kDv + d];
                if (b < blocks_cold) {
                    cold_acc = fma(w, a, cold_acc);
                } else {
                    dense_acc = fma(w, a, dense_acc);
                }
            }
        }
        lds_cold[d] = cold_acc;
        lds_dense[d] = dense_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = tid; d < kDv; d += kThreads) {
        float rotated_back = 0.0f;
        if (blocks_cold > 0u) {
            if (d < kDvOut) {
                for (uint j = 0u; j < kDvOut; ++j) {
                    rotated_back = fma(lds_cold[j], inv_rot_out[(ulong)j * kDvOut + d], rotated_back);
                }
            } else {
                const uint dr = d - kDvOut;
                for (uint j = 0u; j < kDvReg; ++j) {
                    rotated_back = fma(lds_cold[kDvOut + j], inv_rot_reg[(ulong)j * kDvReg + dr], rotated_back);
                }
            }
        }
        tq_store(out + (ulong)row * kDv + d,
                 denom > 0.0f ? (rotated_back + lds_dense[d]) / denom : 0.0f);
    }
)";

static mlx::core::fast::CustomKernelFunction& get_mixed_attention_partials_kernel(const std::string& tag) {
    static auto* mutex = new std::mutex();
    static auto* kernels = new std::map<std::string, mlx::core::fast::CustomKernelFunction>();
    std::lock_guard<std::mutex> lock(*mutex);
    auto it = kernels->find(tag);
    if (it == kernels->end()) {
        it = kernels->emplace(tag, mlx::core::fast::metal_kernel(
            "turboquant_mixed_attention_partials_" + tag,
            {"q", "q_rot",
             "k_packed_out", "k_scale_out", "k_packed_reg", "k_scale_reg",
             "v_packed_out", "v_scale_out", "v_packed_reg", "v_scale_reg",
             "cb_k_out", "cb_k_reg", "cb_v_out", "cb_v_reg",
             "dense_k", "dense_v", "params", "center", "batch_meta"},
            {"part_acc", "part_m", "part_l", "row_shift"},
            TURBOQUANT_MIXED_ATTENTION_PARTIALS_SOURCE,
            "",
            true,
            false)).first;
    }
    return it->second;
}

static mlx::core::fast::CustomKernelFunction& get_mixed_attention_merge_kernel() {
    static auto* kernel = new mlx::core::fast::CustomKernelFunction(
        mlx::core::fast::metal_kernel(
            "turboquant_mixed_attention_merge",
            {"part_acc", "part_m", "part_l", "inv_rot_out", "inv_rot_reg",
             "sinks", "row_shift", "params"},
            {"out"},
            TURBOQUANT_MIXED_ATTENTION_MERGE_SOURCE,
            TURBOQUANT_ATTENTION_HEADER,
            true,
            false));
    return *kernel;
}

extern "C" {

int mlx_inline_turboquant_attention_partials_batched(
    mlx_inline_array*       out_acc,
    mlx_inline_array*       out_m,
    mlx_inline_array*       out_l,
    mlx_inline_array*       out_row_shift,
    const mlx_inline_array* q,
    const mlx_inline_array* q_rot,
    const mlx_inline_array* k_packed,
    const mlx_inline_array* k_scale,
    const mlx_inline_array* v_packed,
    const mlx_inline_array* v_scale,
    const mlx_inline_array* cb_k,
    const mlx_inline_array* cb_v,
    const mlx_inline_array* dense_k,
    const mlx_inline_array* dense_v,
    const mlx_inline_array* params,
    const mlx_inline_array* center,
    const mlx_inline_array* batch_meta,
    uint32_t                dim,
    uint32_t                value_dim,
    uint32_t                key_bits,
    uint32_t                value_bits,
    uint32_t                kv_heads,
    uint32_t                groups,
    uint32_t                n_rows,
    uint32_t                n_kv_rows,
    uint32_t                n_blocks)
{
    using namespace mlx::core;
    try {
        if (dim == 0 || value_dim == 0 || key_bits == 0 || key_bits > 8 || value_bits == 0 ||
            value_bits > 8 || kv_heads == 0 || groups == 0 || n_rows == 0 || n_kv_rows == 0 ||
            n_blocks == 0) {
            throw std::invalid_argument("[turboquant_attention_partials] a size is zero or out of range");
        }
        if (n_rows != n_kv_rows / kv_heads * kv_heads * groups || n_kv_rows % kv_heads != 0) {
            throw std::invalid_argument("[turboquant_attention_partials] row counts disagree with heads");
        }
        if (dim % 4 != 0) {
            throw std::invalid_argument("[turboquant_attention_partials] the key dimension must be a multiple of 4");
        }
        // `threadgroup half4 lds_q[kG * kD4]` uses 2 bytes/elem (`half`),
        // while `lds_cbk` and `lds_cbv` use 4 bytes/elem (`float`).
        const size_t cb_bytes =
            4 * (((size_t)1 << key_bits) + ((size_t)1 << value_bits));
        const bool q_overflow =
            (size_t)dim > (32 * 1024) / 2
            || (size_t)groups > ((32 * 1024) / 2) / (size_t)dim;
        const size_t lds_bytes =
            q_overflow ? (size_t)-1 : (2 * (size_t)groups * (size_t)dim + cb_bytes);
        if (lds_bytes > 32 * 1024) {
            throw std::invalid_argument(
                "[turboquant_attention_partials] the queries of one KV head do not fit in threadgroup memory");
        }
        const array& qa = as_arr(q);
        const array& da = as_arr(dense_k);
        const array& pa = as_arr(params);
        const array params_padded = pa.size() >= 16
            ? pa
            : concatenate({pa, zeros({16 - (int)pa.size()}, int32)}, 0);
        const array meta = batch_meta != nullptr
            ? as_arr(batch_meta)
            : zeros({1, 6}, int32);
        const std::string tag = dtype_tag(qa.dtype()) + "_" + dtype_tag(da.dtype()) + "_" +
                                dtype_tag(as_arr(dense_v).dtype());
        auto outputs = get_attention_partials_kernel(tag)(
            {qa, as_arr(q_rot), as_arr(k_packed), as_arr(k_scale), as_arr(v_packed), as_arr(v_scale),
             as_arr(cb_k), as_arr(cb_v), da, as_arr(dense_v), params_padded, as_arr(center), meta},
            {{(int)n_rows, (int)n_blocks, (int)value_dim}, {(int)n_rows, (int)n_blocks},
             {(int)n_rows, (int)n_blocks}, {(int)n_rows}},
            {float32, float32, float32, float32},
            {32 * (int)n_blocks, (int)n_kv_rows, 1},
            {32, 1, 1},
            {{"DIM", (int)dim}, {"VDIM", (int)value_dim}, {"KBITS", (int)key_bits},
             {"VBITS", (int)value_bits}, {"GROUPS", (int)groups}, {"KV_HEADS", (int)kv_heads}},
            std::nullopt, false, {});
        new (out_acc->buf) array(outputs[0]);
        new (out_m->buf) array(outputs[1]);
        new (out_l->buf) array(outputs[2]);
        new (out_row_shift->buf) array(outputs[3]);
        pmetal_runtime_clear_error_internal();
        return 0;
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("turboquant_attention_partials", e.what());
    } catch (...) {
        pmetal_runtime_set_last_error("turboquant_attention_partials", "unknown C++ exception");
    }
    bridge_placeholder(out_acc);
    bridge_placeholder(out_m);
    bridge_placeholder(out_l);
    bridge_placeholder(out_row_shift);
    return 1;
}

int mlx_inline_turboquant_attention_partials(
    mlx_inline_array*       out_acc,
    mlx_inline_array*       out_m,
    mlx_inline_array*       out_l,
    mlx_inline_array*       out_row_shift,
    const mlx_inline_array* q,
    const mlx_inline_array* q_rot,
    const mlx_inline_array* k_packed,
    const mlx_inline_array* k_scale,
    const mlx_inline_array* v_packed,
    const mlx_inline_array* v_scale,
    const mlx_inline_array* cb_k,
    const mlx_inline_array* cb_v,
    const mlx_inline_array* dense_k,
    const mlx_inline_array* dense_v,
    const mlx_inline_array* params,
    const mlx_inline_array* center,
    uint32_t                dim,
    uint32_t                value_dim,
    uint32_t                key_bits,
    uint32_t                value_bits,
    uint32_t                kv_heads,
    uint32_t                groups,
    uint32_t                n_rows,
    uint32_t                n_kv_rows,
    uint32_t                n_blocks)
{
    return mlx_inline_turboquant_attention_partials_batched(
        out_acc, out_m, out_l, out_row_shift,
        q, q_rot, k_packed, k_scale, v_packed, v_scale,
        cb_k, cb_v, dense_k, dense_v, params, center, nullptr,
        dim, value_dim, key_bits, value_bits, kv_heads, groups,
        n_rows, n_kv_rows, n_blocks);
}

int mlx_inline_turboquant_attention_merge(
    mlx_inline_array*       out,
    const mlx_inline_array* part_acc,
    const mlx_inline_array* part_m,
    const mlx_inline_array* part_l,
    const mlx_inline_array* inv_rot,
    const mlx_inline_array* sinks,
    const mlx_inline_array* row_shift,
    const mlx_inline_array* params,
    uint32_t                value_dim,
    uint32_t                q_heads,
    uint32_t                n_rows,
    uint32_t                n_blocks,
    int                     out_dtype)
{
    using namespace mlx::core;
    try {
        if (value_dim == 0 || q_heads == 0 || n_rows == 0 || n_blocks == 0) {
            throw std::invalid_argument("[turboquant_attention_merge] a size is zero");
        }
        const Dtype dt = dtype_from_int(out_dtype);
        (void)dtype_tag(dt);
        auto outputs = get_attention_merge_kernel()(
            {as_arr(part_acc), as_arr(part_m), as_arr(part_l), as_arr(inv_rot), as_arr(sinks), as_arr(row_shift), as_arr(params)},
            {{(int)n_rows, (int)value_dim}},
            {dt},
            {128 * (int)n_rows, 1, 1},
            {128, 1, 1},
            {{"VDIM", (int)value_dim}, {"Q_HEADS", (int)q_heads}},
            std::nullopt, false, {});
        new (out->buf) array(outputs[0]);
        pmetal_runtime_clear_error_internal();
        return 0;
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("turboquant_attention_merge", e.what());
    } catch (...) {
        pmetal_runtime_set_last_error("turboquant_attention_merge", "unknown C++ exception");
    }
    bridge_placeholder(out);
    return 1;
}

int mlx_inline_turboquant_mixed_attention_partials_batched(
    mlx_inline_array*       out_acc,
    mlx_inline_array*       out_m,
    mlx_inline_array*       out_l,
    mlx_inline_array*       out_row_shift,
    const mlx_inline_array* q,
    const mlx_inline_array* q_rot,
    const mlx_inline_array* k_packed_out,
    const mlx_inline_array* k_scale_out,
    const mlx_inline_array* k_packed_reg,
    const mlx_inline_array* k_scale_reg,
    const mlx_inline_array* v_packed_out,
    const mlx_inline_array* v_scale_out,
    const mlx_inline_array* v_packed_reg,
    const mlx_inline_array* v_scale_reg,
    const mlx_inline_array* cb_k_out,
    const mlx_inline_array* cb_k_reg,
    const mlx_inline_array* cb_v_out,
    const mlx_inline_array* cb_v_reg,
    const mlx_inline_array* dense_k,
    const mlx_inline_array* dense_v,
    const mlx_inline_array* params,
    const mlx_inline_array* center,
    const mlx_inline_array* batch_meta,
    uint32_t                dim_out,
    uint32_t                dim_reg,
    uint32_t                value_dim_out,
    uint32_t                value_dim_reg,
    uint32_t                key_bits_out,
    uint32_t                key_bits_reg,
    uint32_t                value_bits_out,
    uint32_t                value_bits_reg,
    uint32_t                kv_heads,
    uint32_t                groups,
    uint32_t                n_rows,
    uint32_t                n_kv_rows,
    uint32_t                n_blocks)
{
    using namespace mlx::core;
    try {
        if (dim_out == 0 || dim_reg == 0 || value_dim_out == 0 || value_dim_reg == 0 ||
            key_bits_out == 0 || key_bits_out > 8 || key_bits_reg == 0 || key_bits_reg > 8 ||
            value_bits_out == 0 || value_bits_out > 8 || value_bits_reg == 0 || value_bits_reg > 8 ||
            kv_heads == 0 || groups == 0 || n_rows == 0 || n_kv_rows == 0 || n_blocks == 0) {
            throw std::invalid_argument(
                "[turboquant_mixed_attention_partials] a size is zero or out of range");
        }
        if (n_rows != n_kv_rows / kv_heads * kv_heads * groups || n_kv_rows % kv_heads != 0) {
            throw std::invalid_argument(
                "[turboquant_mixed_attention_partials] row counts disagree with heads");
        }
        if (dim_out % 4 != 0 || dim_reg % 4 != 0) {
            throw std::invalid_argument(
                "[turboquant_mixed_attention_partials] key group dimensions must be multiples of 4");
        }
        const size_t dim = (size_t)dim_out + (size_t)dim_reg;
        const size_t value_dim = (size_t)value_dim_out + (size_t)value_dim_reg;
        const size_t cb_bytes =
            4 * (((size_t)1 << key_bits_out) + ((size_t)1 << key_bits_reg) +
                 ((size_t)1 << value_bits_out) + ((size_t)1 << value_bits_reg));
        const bool q_overflow =
            dim > (32 * 1024) / 2 || (size_t)groups > ((32 * 1024) / 2) / dim;
        const size_t lds_bytes =
            q_overflow ? (size_t)-1 : (2 * (size_t)groups * dim + cb_bytes);
        if (lds_bytes > 32 * 1024) {
            throw std::invalid_argument(
                "[turboquant_mixed_attention_partials] the queries of one KV head do not fit in threadgroup memory");
        }
        const array& qa = as_arr(q);
        const array& da = as_arr(dense_k);
        const array& pa = as_arr(params);
        const array params_padded = pa.size() >= 17
            ? pa
            : concatenate({pa, zeros({17 - (int)pa.size()}, int32)}, 0);
        const array meta = batch_meta != nullptr
            ? as_arr(batch_meta)
            : zeros({1, 6}, int32);
        const std::string tag = dtype_tag(qa.dtype()) + "_" + dtype_tag(da.dtype()) + "_" +
                                dtype_tag(as_arr(dense_v).dtype());
        auto outputs = get_mixed_attention_partials_kernel(tag)(
            {qa, as_arr(q_rot),
             as_arr(k_packed_out), as_arr(k_scale_out), as_arr(k_packed_reg), as_arr(k_scale_reg),
             as_arr(v_packed_out), as_arr(v_scale_out), as_arr(v_packed_reg), as_arr(v_scale_reg),
             as_arr(cb_k_out), as_arr(cb_k_reg), as_arr(cb_v_out), as_arr(cb_v_reg),
             da, as_arr(dense_v), params_padded, as_arr(center), meta},
            {{(int)n_rows, (int)n_blocks, (int)value_dim}, {(int)n_rows, (int)n_blocks},
             {(int)n_rows, (int)n_blocks}, {(int)n_rows}},
            {float32, float32, float32, float32},
            {32 * (int)n_blocks, (int)n_kv_rows, 1},
            {32, 1, 1},
            {{"DIM_OUT", (int)dim_out}, {"DIM_REG", (int)dim_reg},
             {"VDIM_OUT", (int)value_dim_out}, {"VDIM_REG", (int)value_dim_reg},
             {"KBITS_OUT", (int)key_bits_out}, {"KBITS_REG", (int)key_bits_reg},
             {"VBITS_OUT", (int)value_bits_out}, {"VBITS_REG", (int)value_bits_reg},
             {"GROUPS", (int)groups}, {"KV_HEADS", (int)kv_heads}},
            std::nullopt, false, {});
        new (out_acc->buf) array(outputs[0]);
        new (out_m->buf) array(outputs[1]);
        new (out_l->buf) array(outputs[2]);
        new (out_row_shift->buf) array(outputs[3]);
        pmetal_runtime_clear_error_internal();
        return 0;
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("turboquant_mixed_attention_partials", e.what());
    } catch (...) {
        pmetal_runtime_set_last_error("turboquant_mixed_attention_partials", "unknown C++ exception");
    }
    bridge_placeholder(out_acc);
    bridge_placeholder(out_m);
    bridge_placeholder(out_l);
    bridge_placeholder(out_row_shift);
    return 1;
}

int mlx_inline_turboquant_mixed_attention_partials(
    mlx_inline_array*       out_acc,
    mlx_inline_array*       out_m,
    mlx_inline_array*       out_l,
    mlx_inline_array*       out_row_shift,
    const mlx_inline_array* q,
    const mlx_inline_array* q_rot,
    const mlx_inline_array* k_packed_out,
    const mlx_inline_array* k_scale_out,
    const mlx_inline_array* k_packed_reg,
    const mlx_inline_array* k_scale_reg,
    const mlx_inline_array* v_packed_out,
    const mlx_inline_array* v_scale_out,
    const mlx_inline_array* v_packed_reg,
    const mlx_inline_array* v_scale_reg,
    const mlx_inline_array* cb_k_out,
    const mlx_inline_array* cb_k_reg,
    const mlx_inline_array* cb_v_out,
    const mlx_inline_array* cb_v_reg,
    const mlx_inline_array* dense_k,
    const mlx_inline_array* dense_v,
    const mlx_inline_array* params,
    const mlx_inline_array* center,
    uint32_t                dim_out,
    uint32_t                dim_reg,
    uint32_t                value_dim_out,
    uint32_t                value_dim_reg,
    uint32_t                key_bits_out,
    uint32_t                key_bits_reg,
    uint32_t                value_bits_out,
    uint32_t                value_bits_reg,
    uint32_t                kv_heads,
    uint32_t                groups,
    uint32_t                n_rows,
    uint32_t                n_kv_rows,
    uint32_t                n_blocks)
{
    return mlx_inline_turboquant_mixed_attention_partials_batched(
        out_acc, out_m, out_l, out_row_shift,
        q, q_rot,
        k_packed_out, k_scale_out, k_packed_reg, k_scale_reg,
        v_packed_out, v_scale_out, v_packed_reg, v_scale_reg,
        cb_k_out, cb_k_reg, cb_v_out, cb_v_reg,
        dense_k, dense_v, params, center, nullptr,
        dim_out, dim_reg, value_dim_out, value_dim_reg,
        key_bits_out, key_bits_reg, value_bits_out, value_bits_reg,
        kv_heads, groups, n_rows, n_kv_rows, n_blocks);
}

int mlx_inline_turboquant_mixed_attention_merge(
    mlx_inline_array*       out,
    const mlx_inline_array* part_acc,
    const mlx_inline_array* part_m,
    const mlx_inline_array* part_l,
    const mlx_inline_array* inv_rot_out,
    const mlx_inline_array* inv_rot_reg,
    const mlx_inline_array* sinks,
    const mlx_inline_array* row_shift,
    const mlx_inline_array* params,
    uint32_t                value_dim_out,
    uint32_t                value_dim_reg,
    uint32_t                q_heads,
    uint32_t                n_rows,
    uint32_t                n_blocks,
    int                     out_dtype)
{
    using namespace mlx::core;
    try {
        if (value_dim_out == 0 || value_dim_reg == 0 || q_heads == 0 || n_rows == 0 ||
            n_blocks == 0) {
            throw std::invalid_argument("[turboquant_mixed_attention_merge] a size is zero");
        }
        const size_t value_dim = (size_t)value_dim_out + (size_t)value_dim_reg;
        // `lds_cold[kDv]` + `lds_dense[kDv]` + `lds_max[4]`.
        if (8 * value_dim + 16 > 32 * 1024) {
            throw std::invalid_argument(
                "[turboquant_mixed_attention_merge] value_dim exceeds threadgroup memory budget");
        }
        const Dtype dt = dtype_from_int(out_dtype);
        (void)dtype_tag(dt);
        auto outputs = get_mixed_attention_merge_kernel()(
            {as_arr(part_acc), as_arr(part_m), as_arr(part_l),
             as_arr(inv_rot_out), as_arr(inv_rot_reg),
             as_arr(sinks), as_arr(row_shift), as_arr(params)},
            {{(int)n_rows, (int)value_dim}},
            {dt},
            {128 * (int)n_rows, 1, 1},
            {128, 1, 1},
            {{"VDIM_OUT", (int)value_dim_out}, {"VDIM_REG", (int)value_dim_reg},
             {"Q_HEADS", (int)q_heads}},
            std::nullopt, false, {});
        new (out->buf) array(outputs[0]);
        pmetal_runtime_clear_error_internal();
        return 0;
    } catch (const std::exception& e) {
        pmetal_runtime_set_last_error("turboquant_mixed_attention_merge", e.what());
    } catch (...) {
        pmetal_runtime_set_last_error("turboquant_mixed_attention_merge", "unknown C++ exception");
    }
    bridge_placeholder(out);
    return 1;
}

} // extern "C"
