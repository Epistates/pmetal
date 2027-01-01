//  direct_llm_sample.metal
//  Ordered-key GPU greedy argmax and top-k tile reduction kernels.
//
//  Total-order uint32 logit encoding (`logit_key`):
//    - Padding uses key `0u` (strictly below every finite float).
//    - Negative finite floats invert all bits (`~bits`), strictly increasing
//      from `-FLT_MAX -> 0x00800000` to negative subnormal -> `0x7ffffffe`.
//    - Both `+0.0` (`0x00000000`) and `-0.0` (`0x80000000`) map to `0x80000000u`
//      (exact tie, resolved to the lowest token ID).
//    - Positive finite floats map to `bits | 0x80000000u`, preserving subnormals.
//    - Any NaN, +Inf, or -Inf maps to `0xffffffffu` so the host rejects the row.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

inline uint logit_key(uint bits) {
    const uint absbits = bits & 0x7fffffffu;
    return absbits >= 0x7f800000u
        ? 0xffffffffu
        : (bits > 0x80000000u ? ~bits : (absbits | 0x80000000u));
}

// One SIMD group (32 threads) per 512 vocabulary entries.
// Output per tile: `uint2(max_key, winner_token_id)`.
kernel void greedy_tiles(
    device const uint* logits [[buffer(0)]],
    device uint2*      tiles  [[buffer(1)]],
    constant uint&     vocab  [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 grid  [[threadgroups_per_grid]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    uint best = 0u;
    uint token = vocab;
    const uint start = group.x * 512u;
    const uint limit = min(start + 512u, vocab);
    const ulong row_base = ulong(group.y) * ulong(vocab);
    for (uint id = start + lane; id < limit; id += 32u) {
        const uint key = logit_key(logits[row_base + id]);
        if (key > best) {
            best = key;
            token = id;
        }
    }
    const uint peak = simd_max(best);
    const uint winner = simd_min(best == peak ? token : 0xffffffffu);
    if (lane == 0u) {
        tiles[ulong(group.y) * ulong(grid.x) + ulong(group.x)] = uint2(peak, winner);
    }
}

// One SIMD group (32 threads) per 256 vocabulary entries, holding all 8 keys
// per lane in registers until selected (`k <= 64`).
// Output per tile (length `k`): `uint2(original_logit_bits, token_id)`.
// Padding slots (when a tile holds fewer than `k` entries) emit `uint2(0u, 0xffffffffu)`.
kernel void sample_tiles(
    device const uint* logits [[buffer(0)]],
    device uint2*      out    [[buffer(1)]],
    constant uint2&    shape  [[buffer(2)]], // (vocab, k)
    uint2 group [[threadgroup_position_in_grid]],
    uint2 grid  [[threadgroups_per_grid]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint vocab = shape.x;
    const uint k = min(shape.y, 64u);
    const uint start = group.x * 256u + lane;
    logits += ulong(group.y) * ulong(vocab);
    out += (ulong(group.y) * ulong(grid.x) + ulong(group.x)) * ulong(k);

    uint keys[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint id = start + 32u * j;
        keys[j] = (id < vocab) ? logit_key(logits[id]) : 0u;
    }

    for (uint rank = 0u; rank < k; ++rank) {
        uint best = 0u;
        uint token = 0xffffffffu;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (keys[j] > best) {
                best = keys[j];
                token = start + 32u * j;
            }
        }
        const uint peak = simd_max(best);
        const uint winner = simd_min((best == peak) ? token : 0xffffffffu);
        if (lane == 0u) {
            out[rank] = (peak != 0u) ? uint2(logits[winner], winner) : uint2(0u, 0xffffffffu);
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (start + 32u * j == winner) {
                keys[j] = 0u;
            }
        }
    }
}
