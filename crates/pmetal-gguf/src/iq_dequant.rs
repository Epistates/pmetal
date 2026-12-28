//! Pure-`std` IQ block dequantizers (IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS)
//! and IEEE-754 `f16` decoding.
//!
//! Every decoder operates on raw little-endian block bytes (layouts documented
//! in `iq_quants.rs`) so it depends neither on struct layout nor on tensor
//! buffer alignment. All multiplications are formed in the same order as the
//! ggml reference so that the f32 results match to the last bit. The codebook
//! grids live in `iq_grids.rs`.

// The decoders follow the reference algorithms index for index; rewriting their
// loops as iterator chains over several parallel arrays would obscure that.
#![allow(clippy::needless_range_loop)]

use super::iq_grids::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};

/// Block size for the K-quant style IQ types (256 elements per block).
const QK_K: usize = 256;

/// Non-linear value table shared by IQ4_NL and IQ4_XS.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Pre-converted `f32` form of [`KVALUES_IQ4NL`] to avoid per-element `sitofp`.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
static KVALUES_IQ4NL_F32: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

/// Offset added to every IQ1 grid point; the sign of the block's delta bit
/// selects `+` or `-`.
pub const IQ1S_DELTA: f32 = 0.125;

/// Sign patterns for IQ2/IQ3: a 7-bit index maps to an 8-bit mask whose top
/// bit is the parity of the index, so every pattern has an even number of
/// negative signs.
pub const KSIGNS_IQ2XS: [u8; 128] = ksigns_table();

const fn ksigns_table() -> [u8; 128] {
    let mut table = [0u8; 128];
    let mut i = 0;
    while i < 128 {
        let parity = (i as u32).count_ones() & 1;
        table[i] = (i as u8) | ((parity as u8) << 7);
        i += 1;
    }
    table
}

const fn f16_to_f32_bits(bits: u16) -> u32 {
    let sign = (bits as u32 & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let man = (bits & 0x03ff) as u32;
    if exp == 0 {
        if man == 0 {
            sign
        } else {
            // Subnormal: shift the leading one up to the implicit bit position.
            let shift = man.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | (((man << shift) & 0x03ff) << 13)
        }
    } else if exp == 0x1f {
        if man == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (man << 13)
        }
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    }
}

/// Convert an IEEE-754 binary16 bit pattern to `f32`, matching
/// `half::f16::to_f32()` bit-for-bit across all 65,536 `u16` values
/// (including signed zeros, subnormals, infinities, and NaN payloads, which
/// keep their payload and gain the quiet bit).
#[inline]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    f32::from_bits(f16_to_f32_bits(bits))
}

#[inline(always)]
fn read_f16(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Decode 32 IQ4_NL values from 16 packed nibble bytes.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn decode_iq4_32(d: f32, qs: &[u8; 16], y: &mut [f32; 32]) {
    let (lo, hi) = y.split_at_mut(16);
    for ((&q, l), h) in qs.iter().zip(lo.iter_mut()).zip(hi.iter_mut()) {
        *l = d * KVALUES_IQ4NL_F32[usize::from(q & 0x0f)];
        *h = d * KVALUES_IQ4NL_F32[usize::from(q >> 4)];
    }
}

/// Decode 32 unsigned byte grid entries in 4 groups of 8 (each half of a
/// group uses `dl0` for the first 16 values and `dl1` for the last 16) with
/// per-bit signs.
fn decode_signed32(dl0: f32, dl1: f32, grids: [u64; 4], signs: [u8; 4], out: &mut [f32; 32]) {
    let out_chunks = out.as_chunks_mut::<8>().0;
    for (l, ((&grid, &s), dst)) in grids
        .iter()
        .zip(&signs)
        .zip(out_chunks.iter_mut())
        .enumerate()
    {
        let dl = if l < 2 { dl0 } else { dl1 };
        let mut g = grid;
        let mut m = s;
        for slot in dst.iter_mut() {
            let v = dl * f32::from(g as u8);
            *slot = f32::from_bits(v.to_bits() ^ (u32::from(m & 1) << 31));
            g >>= 8;
            m >>= 1;
        }
    }
}

/// Unpack the four 7-bit `KSIGNS_IQ2XS` indices carried in bits `0..28` of an
/// IQ2_XXS / IQ3_XXS `aux32` word.
#[inline(always)]
fn unpack_ksigns4(aux32: u32) -> [u8; 4] {
    [
        KSIGNS_IQ2XS[(aux32 & 127) as usize],
        KSIGNS_IQ2XS[((aux32 >> 7) & 127) as usize],
        KSIGNS_IQ2XS[((aux32 >> 14) & 127) as usize],
        KSIGNS_IQ2XS[((aux32 >> 21) & 127) as usize],
    ]
}

/// Read the two 4-bit sub-block scales shared by IQ2_XS and IQ2_S.
#[inline(always)]
fn iq2_scales(d: f32, sc: u8) -> (f32, f32) {
    (
        d * (0.5 + f32::from(sc & 0x0f)) * 0.25,
        d * (0.5 + f32::from(sc >> 4)) * 0.25,
    )
}

/// Sign-delta constant selector for IQ1_S / IQ1_M (`+0.125` or `-0.125`).
#[inline(always)]
fn iq1_delta(bit_set: bool) -> f32 {
    if bit_set { -IQ1S_DELTA } else { IQ1S_DELTA }
}

/// Decode 32 signed byte IQ1 grid entries in 4 groups of 8 (`dl * (gv + delta)`).
fn decode_iq1_32(dl0: f32, dl1: f32, grids: [u64; 4], deltas: [f32; 4], out: &mut [f32; 32]) {
    for l in 0..4 {
        let dl = if l < 2 { dl0 } else { dl1 };
        let delta = deltas[l];
        let g = grids[l].to_le_bytes();
        let dst = &mut out[8 * l..8 * l + 8];
        for (slot, &gv) in dst.iter_mut().zip(&g) {
            *slot = dl * (f32::from(gv as i8) + delta);
        }
    }
}

#[inline(always)]
fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

#[inline(always)]
fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Decode one IQ4_NL block.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn dequantize_block_iq4_nl(block: &[u8; 18], y: &mut [f32; 32]) {
    let d = read_f16(block);
    let qs: &[u8; 16] = block[2..18].try_into().expect("slice length matches");
    decode_iq4_32(d, qs, y);
}

/// Decode one IQ4_XS block.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn dequantize_block_iq4_xs(block: &[u8; 136], y: &mut [f32; 256]) {
    let d = read_f16(block);
    let scales_h = read_u16(block, 2);
    let scales_l = &block[4..8];
    let qs = &block[8..136];
    for ib in 0..QK_K / 32 {
        let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f)
            | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls - 32) as f32;
        let q: &[u8; 16] = qs[16 * ib..16 * ib + 16]
            .try_into()
            .expect("slice length matches");
        let out: &mut [f32; 32] = (&mut y[32 * ib..32 * ib + 32])
            .try_into()
            .expect("slice length matches");
        decode_iq4_32(dl, q, out);
    }
}

/// Decode one IQ2_XXS block.
pub(crate) fn dequantize_block_iq2_xxs(block: &[u8; 66], y: &mut [f32; 256]) {
    let d = read_f16(block);
    let qs = &block[2..];
    for ib32 in 0..QK_K / 32 {
        let group = &qs[8 * ib32..8 * ib32 + 8];
        let aux32 = read_u32(group, 4);
        let db = d * (0.5 + (aux32 >> 28) as f32) * 0.25;
        let grids = [
            IQ2XXS_GRID[usize::from(group[0])],
            IQ2XXS_GRID[usize::from(group[1])],
            IQ2XXS_GRID[usize::from(group[2])],
            IQ2XXS_GRID[usize::from(group[3])],
        ];
        let signs = unpack_ksigns4(aux32);
        let out: &mut [f32; 32] = (&mut y[32 * ib32..32 * ib32 + 32])
            .try_into()
            .expect("slice length matches");
        decode_signed32(db, db, grids, signs, out);
    }
}

/// Decode one IQ2_XS block.
pub(crate) fn dequantize_block_iq2_xs(block: &[u8; 74], y: &mut [f32; 256]) {
    let d = read_f16(block);
    let qs = &block[2..66];
    let scales = &block[66..74];
    for ib32 in 0..QK_K / 32 {
        let (dl0, dl1) = iq2_scales(d, scales[ib32]);
        let base = 8 * ib32;
        let q0 = read_u16(qs, base);
        let q1 = read_u16(qs, base + 2);
        let q2 = read_u16(qs, base + 4);
        let q3 = read_u16(qs, base + 6);
        let grids = [
            IQ2XS_GRID[usize::from(q0 & 511)],
            IQ2XS_GRID[usize::from(q1 & 511)],
            IQ2XS_GRID[usize::from(q2 & 511)],
            IQ2XS_GRID[usize::from(q3 & 511)],
        ];
        let signs = [
            KSIGNS_IQ2XS[usize::from(q0 >> 9)],
            KSIGNS_IQ2XS[usize::from(q1 >> 9)],
            KSIGNS_IQ2XS[usize::from(q2 >> 9)],
            KSIGNS_IQ2XS[usize::from(q3 >> 9)],
        ];
        let out: &mut [f32; 32] = (&mut y[32 * ib32..32 * ib32 + 32])
            .try_into()
            .expect("slice length matches");
        decode_signed32(dl0, dl1, grids, signs, out);
    }
}

/// Decode one IQ2_S block.
pub(crate) fn dequantize_block_iq2_s(block: &[u8; 82], y: &mut [f32; 256]) {
    let d = read_f16(block);
    let qs = &block[2..34];
    let signs_buf = &block[34..66];
    let qh = &block[66..74];
    let scales = &block[74..82];
    for ib32 in 0..QK_K / 32 {
        let (dl0, dl1) = iq2_scales(d, scales[ib32]);
        let h = usize::from(qh[ib32]);
        let base = 4 * ib32;
        let grids = [
            IQ2S_GRID[usize::from(qs[base]) | ((h << 8) & 0x300)],
            IQ2S_GRID[usize::from(qs[base + 1]) | ((h << 6) & 0x300)],
            IQ2S_GRID[usize::from(qs[base + 2]) | ((h << 4) & 0x300)],
            IQ2S_GRID[usize::from(qs[base + 3]) | ((h << 2) & 0x300)],
        ];
        let signs: [u8; 4] = signs_buf[base..base + 4]
            .try_into()
            .expect("slice length matches");
        let out: &mut [f32; 32] = (&mut y[32 * ib32..32 * ib32 + 32])
            .try_into()
            .expect("slice length matches");
        decode_signed32(dl0, dl1, grids, signs, out);
    }
}

/// Decode one IQ3_XXS block.
pub(crate) fn dequantize_block_iq3_xxs(block: &[u8; 98], y: &mut [f32; 256]) {
    let d = read_f16(block);
    let qs = &block[2..66];
    let scales_and_signs = &block[66..98];
    for ib32 in 0..QK_K / 32 {
        let aux32 = read_u32(scales_and_signs, 4 * ib32);
        let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
        let base = 8 * ib32;
        let mut grids = [0u64; 4];
        for (l, dst) in grids.iter_mut().enumerate() {
            let g1 = u64::from(IQ3XXS_GRID[usize::from(qs[base + 2 * l])]);
            let g2 = u64::from(IQ3XXS_GRID[usize::from(qs[base + 2 * l + 1])]);
            *dst = g1 | (g2 << 32);
        }
        let signs = unpack_ksigns4(aux32);
        let out: &mut [f32; 32] = (&mut y[32 * ib32..32 * ib32 + 32])
            .try_into()
            .expect("slice length matches");
        decode_signed32(db, db, grids, signs, out);
    }
}

/// Decode one IQ3_S block.
pub(crate) fn dequantize_block_iq3_s(block: &[u8; 110], y: &mut [f32; 256]) {
    let d = read_f16(block);
    let qs = &block[2..66];
    let qh = &block[66..74];
    let signs_buf = &block[74..106];
    let scales = &block[106..110];
    for ib32 in 0..QK_K / 32 {
        let db = d * (1 + 2 * i32::from((scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0x0f)) as f32;
        let h = usize::from(qh[ib32]);
        let base = 8 * ib32;
        let mut grids = [0u64; 4];
        for (l, dst) in grids.iter_mut().enumerate() {
            let hi1 = (h << (8 - 2 * l)) & 256;
            let hi2 = (h << (7 - 2 * l)) & 256;
            let g1 = u64::from(IQ3S_GRID[usize::from(qs[base + 2 * l]) | hi1]);
            let g2 = u64::from(IQ3S_GRID[usize::from(qs[base + 2 * l + 1]) | hi2]);
            *dst = g1 | (g2 << 32);
        }
        let signs: [u8; 4] = signs_buf[4 * ib32..4 * ib32 + 4]
            .try_into()
            .expect("slice length matches");
        let out: &mut [f32; 32] = (&mut y[32 * ib32..32 * ib32 + 32])
            .try_into()
            .expect("slice length matches");
        decode_signed32(db, db, grids, signs, out);
    }
}

/// Decode one IQ1_S block.
pub(crate) fn dequantize_block_iq1_s(block: &[u8; 50], y: &mut [f32; 256]) {
    let d = read_f16(block);
    let qs = &block[2..34];
    let qh = &block[34..50];
    for ib in 0..QK_K / 32 {
        let h = read_u16(qh, 2 * ib);
        let dl = d * (2 * i32::from((h >> 12) & 7) + 1) as f32;
        let delta = iq1_delta(h & 0x8000 != 0);
        let base = 4 * ib;
        let grids = [
            IQ1S_GRID[usize::from(qs[base]) | (usize::from(h & 7) << 8)],
            IQ1S_GRID[usize::from(qs[base + 1]) | (usize::from((h >> 3) & 7) << 8)],
            IQ1S_GRID[usize::from(qs[base + 2]) | (usize::from((h >> 6) & 7) << 8)],
            IQ1S_GRID[usize::from(qs[base + 3]) | (usize::from((h >> 9) & 7) << 8)],
        ];
        let out: &mut [f32; 32] = (&mut y[32 * ib..32 * ib + 32])
            .try_into()
            .expect("slice length matches");
        decode_iq1_32(dl, dl, grids, [delta; 4], out);
    }
}

/// Decode one IQ1_M block.
pub(crate) fn dequantize_block_iq1_m(block: &[u8; 56], y: &mut [f32; 256]) {
    let qs = &block[0..32];
    let qh = &block[32..48];
    let sc = [
        read_u16(block, 48),
        read_u16(block, 50),
        read_u16(block, 52),
        read_u16(block, 54),
    ];
    // The f16 super-scale is spread over the top nibble of the four scale words.
    let scale_bits =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = f16_to_f32(scale_bits);
    for ib in 0..QK_K / 32 {
        let word = sc[ib / 2];
        let shift = 6 * (ib % 2);
        let dl0 = d * (2 * i32::from((word >> shift) & 7) + 1) as f32;
        let dl1 = d * (2 * i32::from((word >> (shift + 3)) & 7) + 1) as f32;
        let h0 = qh[2 * ib];
        let h1 = qh[2 * ib + 1];
        let base = 4 * ib;
        let grids = [
            IQ1S_GRID[usize::from(qs[base]) | ((usize::from(h0) << 8) & 0x700)],
            IQ1S_GRID[usize::from(qs[base + 1]) | ((usize::from(h0) << 4) & 0x700)],
            IQ1S_GRID[usize::from(qs[base + 2]) | ((usize::from(h1) << 8) & 0x700)],
            IQ1S_GRID[usize::from(qs[base + 3]) | ((usize::from(h1) << 4) & 0x700)],
        ];
        let deltas = [
            iq1_delta(h0 & 0x08 != 0),
            iq1_delta(h0 & 0x80 != 0),
            iq1_delta(h1 & 0x08 != 0),
            iq1_delta(h1 & 0x80 != 0),
        ];
        let out: &mut [f32; 32] = (&mut y[32 * ib..32 * ib + 32])
            .try_into()
            .expect("slice length matches");
        decode_iq1_32(dl0, dl1, grids, deltas, out);
    }
}
