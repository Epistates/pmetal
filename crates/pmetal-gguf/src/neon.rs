//! AArch64 NEON SIMD fast paths for GGUF block dequantization.
//!
//! Every kernel computes the exact same IEEE-754 operations in the same order
//! as the scalar reference decoders so outputs match bit-for-bit.

// NEON intrinsics are `unsafe` in Rust even though NEON is mandatory on all
// AArch64 targets. Every `unsafe` block carries an explicit invariant proof.
#![allow(unsafe_code)]

use core::arch::aarch64::{
    int8x16_t, uint8x16_t, vandq_u8, vcvtq_f32_s32, vdupq_n_f32, vdupq_n_s32, vdupq_n_u8,
    vget_high_s8, vget_high_s16, vget_high_u8, vget_high_u16, vget_low_s8, vget_low_s16,
    vget_low_u8, vget_low_u16, vld1q_s8, vld1q_u8, vmovl_s8, vmovl_s16, vmovl_u8, vmovl_u16,
    vmulq_f32, vorrq_u8, vqtbl1q_s8, vreinterpretq_s32_u32, vshlq_n_u8, vshrq_n_u8, vst1q_f32,
    vsubq_f32, vsubq_s32,
};

use crate::fp4::{KVALUES_MXFP4, e8m0_to_fp32_half};
use crate::iq_quants::KVALUES_IQ4NL;
use crate::k_quants::{QK_K, get_scale_min_k4};

#[inline(always)]
fn read_f16(block: &[u8], at: usize) -> f32 {
    half::f16::from_le_bytes([block[at], block[at + 1]]).to_f32()
}

/// Store 16 signed `i8` values scaled by `d` into `out[0..16]`.
///
/// # Safety
/// Caller must ensure `out` is a valid `&mut [f32; 16]` (guaranteed by type).
#[inline(always)]
unsafe fn store_i8x16_scaled(q: int8x16_t, d: f32, out: &mut [f32; 16]) {
    // SAFETY: NEON is part of the baseline AArch64 ABI; `out` has exactly 16 f32 elements.
    unsafe {
        let vd = vdupq_n_f32(d);
        let lo16 = vmovl_s8(vget_low_s8(q));
        let hi16 = vmovl_s8(vget_high_s8(q));
        let p = out.as_mut_ptr();
        vst1q_f32(
            p,
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vd),
        );
        vst1q_f32(
            p.add(4),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vd),
        );
        vst1q_f32(
            p.add(8),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vd),
        );
        vst1q_f32(
            p.add(12),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vd),
        );
    }
}

/// Store 16 unsigned `u8` values as `dl * q - ml` (unfused mul then sub for
/// bit-exact parity with scalar decoders) into `out[0..16]`.
#[inline(always)]
unsafe fn store_u8x16_affine(q: uint8x16_t, dl: f32, ml: f32, out: &mut [f32; 16]) {
    // SAFETY: NEON is part of the baseline AArch64 ABI; `out` has exactly 16 f32 elements.
    unsafe {
        let vdl = vdupq_n_f32(dl);
        let vml = vdupq_n_f32(ml);
        let lo16 = vmovl_u8(vget_low_u8(q));
        let hi16 = vmovl_u8(vget_high_u8(q));
        let p = out.as_mut_ptr();
        let f0 = vcvtq_f32_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo16))));
        let f1 = vcvtq_f32_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo16))));
        let f2 = vcvtq_f32_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi16))));
        let f3 = vcvtq_f32_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi16))));
        vst1q_f32(p, vsubq_f32(vmulq_f32(vdl, f0), vml));
        vst1q_f32(p.add(4), vsubq_f32(vmulq_f32(vdl, f1), vml));
        vst1q_f32(p.add(8), vsubq_f32(vmulq_f32(vdl, f2), vml));
        vst1q_f32(p.add(12), vsubq_f32(vmulq_f32(vdl, f3), vml));
    }
}

/// Store 16 unsigned `u8` values as `(q as i32 - bias) as f32 * d`.
#[inline(always)]
unsafe fn store_u8x16_biased_scaled(q: uint8x16_t, bias: i32, d: f32, out: &mut [f32; 16]) {
    // SAFETY: NEON is part of the baseline AArch64 ABI; `out` has exactly 16 f32 elements.
    unsafe {
        let vd = vdupq_n_f32(d);
        let vbias = vdupq_n_s32(bias);
        let lo16 = vmovl_u8(vget_low_u8(q));
        let hi16 = vmovl_u8(vget_high_u8(q));
        let p = out.as_mut_ptr();
        let i0 = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo16))), vbias);
        let i1 = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo16))), vbias);
        let i2 = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi16))), vbias);
        let i3 = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi16))), vbias);
        vst1q_f32(p, vmulq_f32(vcvtq_f32_s32(i0), vd));
        vst1q_f32(p.add(4), vmulq_f32(vcvtq_f32_s32(i1), vd));
        vst1q_f32(p.add(8), vmulq_f32(vcvtq_f32_s32(i2), vd));
        vst1q_f32(p.add(12), vmulq_f32(vcvtq_f32_s32(i3), vd));
    }
}

/// Q4_0 NEON decoder (bit-exact with scalar `dequantize_block_q4_0`).
pub(crate) fn dequantize_block_q4_0(block: &[u8; 18], y: &mut [f32; 32]) {
    let d = read_f16(block, 0);
    // SAFETY: `block[2..18]` has exactly 16 bytes; `y` splits into two `[f32; 16]` halves.
    unsafe {
        let bytes = vld1q_u8(block.as_ptr().add(2));
        let mask = vdupq_n_u8(0x0f);
        let lo = vandq_u8(bytes, mask);
        let hi = vshrq_n_u8(bytes, 4);
        let (y_lo, y_hi) = y.as_chunks_mut::<16>().0.split_at_mut(1);
        store_u8x16_biased_scaled(lo, 8, d, &mut y_lo[0]);
        store_u8x16_biased_scaled(hi, 8, d, &mut y_hi[0]);
    }
}

/// Q8_0 NEON decoder (bit-exact with scalar `dequantize_block_q8_0`).
pub(crate) fn dequantize_block_q8_0(block: &[u8; 34], y: &mut [f32; 32]) {
    let d = read_f16(block, 0);
    // SAFETY: `block[2..34]` has 32 bytes; `y` splits into two `[f32; 16]` halves.
    unsafe {
        let q0 = vld1q_s8(block.as_ptr().add(2).cast::<i8>());
        let q1 = vld1q_s8(block.as_ptr().add(18).cast::<i8>());
        let (y0, y1) = y.as_chunks_mut::<16>().0.split_at_mut(1);
        store_i8x16_scaled(q0, d, &mut y0[0]);
        store_i8x16_scaled(q1, d, &mut y1[0]);
    }
}

/// Q4_K NEON decoder (bit-exact with scalar `dequantize_block_q4_k`).
pub(crate) fn dequantize_block_q4_k(block: &[u8; 144], y: &mut [f32; QK_K]) {
    let d = read_f16(block, 0);
    let min = read_f16(block, 2);
    let scales = &block[4..16];
    let out_chunks = y.as_chunks_mut::<16>().0;
    // SAFETY: for `sub_idx in 0..16`, `q_base = 16 + ((sub_idx >> 2) << 5) + ((sub_idx & 1) << 4)`
    // is in `16..=128`, so `q_base + 16 <= 144 == block.len()`.
    unsafe {
        let mask = vdupq_n_u8(0x0f);
        for (sub_idx, out) in out_chunks.iter_mut().enumerate() {
            let (sc, mn) = get_scale_min_k4(sub_idx >> 1, scales);
            let dl = d * f32::from(sc);
            let ml = min * f32::from(mn);
            let q_base = 16 + ((sub_idx >> 2) << 5) + ((sub_idx & 1) << 4);
            let bytes = vld1q_u8(block.as_ptr().add(q_base));
            let nibbles = if (sub_idx & 2) == 0 {
                vandq_u8(bytes, mask)
            } else {
                vshrq_n_u8(bytes, 4)
            };
            store_u8x16_affine(nibbles, dl, ml, out);
        }
    }
}

/// Q5_K NEON decoder (bit-exact with scalar `dequantize_block_q5_k`).
pub(crate) fn dequantize_block_q5_k(block: &[u8; 176], y: &mut [f32; QK_K]) {
    let d = read_f16(block, 0);
    let min = read_f16(block, 2);
    let scales = &block[4..16];
    let out_chunks = y.as_chunks_mut::<32>().0;
    // SAFETY: `qh` lives at `block[16..48]` (32 bytes); for `sub_idx in 0..8`,
    // `q_base = 48 + ((sub_idx >> 1) << 5)` is in `48..=144`, so `q_base + 32 <= 176`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0f);
        let mask_hi = vdupq_n_u8(0x10);
        let qh0 = vld1q_u8(block.as_ptr().add(16));
        let qh1 = vld1q_u8(block.as_ptr().add(32));
        let mut bit0 = qh0;
        let mut bit1 = qh1;
        for (sub_idx, out) in out_chunks.iter_mut().enumerate() {
            let (sc, mn) = get_scale_min_k4(sub_idx, scales);
            let dl = d * f32::from(sc);
            let ml = min * f32::from(mn);
            let q_base = 48 + ((sub_idx >> 1) << 5);
            let b0 = vld1q_u8(block.as_ptr().add(q_base));
            let b1 = vld1q_u8(block.as_ptr().add(q_base + 16));
            let (n0, n1) = if (sub_idx & 1) == 0 {
                (vandq_u8(b0, mask_lo), vandq_u8(b1, mask_lo))
            } else {
                (vshrq_n_u8(b0, 4), vshrq_n_u8(b1, 4))
            };
            // `((h >> sub_idx) << 4) & 16`: shift `bit` left by 4 and mask 0x10,
            // then shift `bit` right by 1 for the next sub-block.
            let h0 = vandq_u8(vshlq_n_u8(bit0, 4), mask_hi);
            let h1 = vandq_u8(vshlq_n_u8(bit1, 4), mask_hi);
            bit0 = vshrq_n_u8(bit0, 1);
            bit1 = vshrq_n_u8(bit1, 1);
            let (o0, o1) = out.as_chunks_mut::<16>().0.split_at_mut(1);
            store_u8x16_affine(vorrq_u8(n0, h0), dl, ml, &mut o0[0]);
            store_u8x16_affine(vorrq_u8(n1, h1), dl, ml, &mut o1[0]);
        }
    }
}

/// Q6_K NEON decoder (bit-exact with scalar `dequantize_block_q6_k`).
pub(crate) fn dequantize_block_q6_k(block: &[u8; 210], y: &mut [f32; QK_K]) {
    let d = read_f16(block, 208);
    let out_chunks = y.as_chunks_mut::<16>().0;
    // SAFETY: for `sub_idx in 0..16`, `ql_base <= 112` (`ql_base + 16 <= 128`),
    // `qh_base <= 176` (`qh_base + 16 <= 192`), and `192 + idx <= 207 < 210`.
    unsafe {
        let mask_4 = vdupq_n_u8(0x0f);
        let mask_2 = vdupq_n_u8(0x03);
        for (sub_idx, out) in out_chunks.iter_mut().enumerate() {
            let half = sub_idx >> 3;
            let grp = (sub_idx >> 1) & 3;
            let is_hi = sub_idx & 1;
            let ql_base = (half << 6) + ((grp & 1) << 5) + (is_hi << 4);
            let qh_base = 128 + (half << 5) + (is_hi << 4);
            let dl = d * f32::from(block[192 + (half << 3) + (grp << 1) + is_hi] as i8);
            let ql_v = vld1q_u8(block.as_ptr().add(ql_base));
            let qh_v = vld1q_u8(block.as_ptr().add(qh_base));
            let lo4 = if (grp >> 1) == 0 {
                vandq_u8(ql_v, mask_4)
            } else {
                vshrq_n_u8(ql_v, 4)
            };
            let hi2 = match grp {
                0 => vandq_u8(qh_v, mask_2),
                1 => vandq_u8(vshrq_n_u8(qh_v, 2), mask_2),
                2 => vandq_u8(vshrq_n_u8(qh_v, 4), mask_2),
                _ => vshrq_n_u8(qh_v, 6),
            };
            let q = vorrq_u8(lo4, vshlq_n_u8(hi2, 4));
            store_u8x16_biased_scaled(q, 32, dl, out);
        }
    }
}

/// Decode 32 nibble-indexed values via a 16-entry `i8` lookup table using NEON `vtbl`.
#[inline(always)]
unsafe fn decode_lut4_32(d: f32, qs: &[u8; 16], lut: &[i8; 16], y: &mut [f32; 32]) {
    // SAFETY: `lut` has exactly 16 entries, `qs` has 16 bytes, `y` has 32 f32s.
    unsafe {
        let table = vld1q_s8(lut.as_ptr());
        let bytes = vld1q_u8(qs.as_ptr());
        let mask = vdupq_n_u8(0x0f);
        let lo_idx = vandq_u8(bytes, mask);
        let hi_idx = vshrq_n_u8(bytes, 4);
        let lo_vals = vqtbl1q_s8(table, lo_idx);
        let hi_vals = vqtbl1q_s8(table, hi_idx);
        let (y_lo, y_hi) = y.as_chunks_mut::<16>().0.split_at_mut(1);
        store_i8x16_scaled(lo_vals, d, &mut y_lo[0]);
        store_i8x16_scaled(hi_vals, d, &mut y_hi[0]);
    }
}

/// IQ4_NL NEON decoder (bit-exact with scalar `dequantize_block_iq4_nl`).
pub(crate) fn dequantize_block_iq4_nl(block: &[u8; 18], y: &mut [f32; 32]) {
    let d = read_f16(block, 0);
    let qs: &[u8; 16] = block[2..18]
        .as_chunks::<16>()
        .0
        .first()
        .unwrap_or(&[0u8; 16]);
    // SAFETY: `qs` is a 16-byte array and `KVALUES_IQ4NL` is a 16-byte table.
    unsafe {
        decode_lut4_32(d, qs, &KVALUES_IQ4NL, y);
    }
}

/// IQ4_XS NEON decoder (bit-exact with scalar `dequantize_block_iq4_xs`).
pub(crate) fn dequantize_block_iq4_xs(block: &[u8; 136], y: &mut [f32; QK_K]) {
    let d = read_f16(block, 0);
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs_chunks = block[8..136].as_chunks::<16>().0;
    let out_chunks = y.as_chunks_mut::<32>().0;
    for (ib, (q, out)) in qs_chunks.iter().zip(out_chunks.iter_mut()).enumerate() {
        let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f)
            | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls - 32) as f32;
        // SAFETY: `q` is `[u8; 16]`, `out` is `[f32; 32]`, `KVALUES_IQ4NL` is `[i8; 16]`.
        unsafe {
            decode_lut4_32(dl, q, &KVALUES_IQ4NL, out);
        }
    }
}

/// MXFP4 NEON decoder (bit-exact with scalar `dequantize_block_mxfp4`).
pub(crate) fn dequantize_block_mxfp4(block: &[u8; 17], y: &mut [f32; 32]) {
    let d = e8m0_to_fp32_half(block[0]);
    let qs: &[u8; 16] = block[1..17]
        .as_chunks::<16>()
        .0
        .first()
        .unwrap_or(&[0u8; 16]);
    // SAFETY: `qs` is a 16-byte array and `KVALUES_MXFP4` is a 16-byte table.
    unsafe {
        decode_lut4_32(d, qs, &KVALUES_MXFP4, y);
    }
}
