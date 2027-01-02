//! AArch64 NEON SIMD fast paths for GGUF dequantization, quantization,
//! bulk FP16/BF16 conversion, and 4-accumulator `SDOT`/`FMLA` dot products.
//!
//! Every dequantizer and legacy quantizer computes the exact IEEE-754
//! operations in the same order as the scalar reference codecs so outputs
//! match bit-for-bit.

// NEON intrinsics and inline assembly are `unsafe` in Rust even though NEON is
// mandatory on all AArch64 targets. Every `unsafe` block documents its exact
// slice/length invariant.
#![allow(unsafe_code)]

use core::arch::aarch64::{
    float32x4_t, int8x16_t, int32x4_t, uint8x16_t, uint16x8_t, uint32x4_t, vabsq_f32, vaddlvq_s8,
    vaddq_f32, vaddq_s32, vaddq_u16, vaddq_u32, vaddvq_f32, vaddvq_s32, vandq_u8, vandq_u16,
    vandq_u32, vbslq_u32, vcgtq_u16, vcgtq_u32, vcombine_s8, vcombine_s16, vcombine_u8,
    vcombine_u16, vcvtaq_s32_f32, vcvtnq_s32_f32, vcvtq_f32_s32, vcvtq_s32_f32, vdupq_n_f32,
    vdupq_n_s8, vdupq_n_s32, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vfmaq_f32, vget_high_s8,
    vget_high_s16, vget_high_u8, vget_high_u16, vget_low_s8, vget_low_s16, vget_low_u8,
    vget_low_u16, vld1_u16, vld1q_f32, vld1q_s8, vld1q_u8, vld1q_u16, vld2q_u16, vmaxnmq_f32,
    vmaxnmvq_f32, vmaxq_s32, vmaxq_u16, vmaxvq_u16, vminnmq_f32, vminnmvq_f32, vminq_s32, vmlal_s8,
    vmovl_s8, vmovl_s16, vmovl_u8, vmovl_u16, vmull_s8, vmulq_f32, vorrq_u8, vorrq_u32,
    vpadalq_s16, vqmovn_s16, vqmovn_s32, vqmovn_u16, vqmovun_s32, vqtbl1q_s8,
    vreinterpretq_f32_u32, vreinterpretq_s8_u8, vreinterpretq_s32_u32, vreinterpretq_u32_f32,
    vshll_n_u16, vshlq_n_u8, vshrn_n_u32, vshrq_n_u8, vshrq_n_u32, vst1_u16, vst1q_f32, vst1q_s8,
    vst1q_u8, vst1q_u16, vsubq_f32, vsubq_s8, vsubq_s32, vsubq_u16,
};

use crate::fp4::{KVALUES_MXFP4, e8m0_to_fp32_half, ue4m3_to_fp32};
use crate::iq_quants::KVALUES_IQ4NL;
use crate::k_quants::{QK_K, get_scale_min_k4};

#[inline(always)]
fn f16_bits_to_f32_hw(bits: u16) -> f32 {
    let out: f32;
    // SAFETY: `fmov` + `fcvt s, h` are baseline AArch64 instructions valid on all 16-bit patterns.
    unsafe {
        core::arch::asm!(
            "fmov {out:s}, {bits:w}",
            "fcvt {out:s}, {out:h}",
            bits = in(reg) u32::from(bits),
            out = lateout(vreg) out,
            options(pure, nomem, nostack),
        );
    }
    out
}

#[inline(always)]
fn f32_to_f16_bits_hw(v: f32) -> u16 {
    let bits: u32;
    // SAFETY: `fcvt h, s` + `fmov` are baseline AArch64 instructions valid on all f32 values.
    unsafe {
        core::arch::asm!(
            "fcvt {tmp:h}, {v:s}",
            "fmov {bits:w}, {tmp:s}",
            v = in(vreg) v,
            tmp = out(vreg) _,
            bits = lateout(reg) bits,
            options(pure, nomem, nostack),
        );
    }
    bits as u16
}

#[inline(always)]
fn read_f16(block: &[u8], at: usize) -> f32 {
    f16_bits_to_f32_hw(u16::from_le_bytes([block[at], block[at + 1]]))
}

#[inline(always)]
fn put_f16(out: &mut [u8], at: usize, v: f32) {
    out[at..at + 2].copy_from_slice(&f32_to_f16_bits_hw(v).to_le_bytes());
}

// =============================================================================
// Bulk 4x-unrolled F16 / BF16 <-> F32 NEON conversions (for raw byte slices)
// =============================================================================

/// Bulk-decode little-endian `f16` bytes into `f32` using 4-stream (32-elem)
/// unrolled NEON `fcvtl`/`fcvtl2` instructions.
///
/// # Panics
/// Panics if `src.len() != dst.len() * 2`.
pub fn f16_le_bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len() * 2,
        "src byte length must be 2 * dst.len()"
    );
    let n = dst.len();
    let mut i = 0usize;

    // 4-stream unrolled loop: 32 f16 (64 B) -> 32 f32 (128 B) per iteration.
    let n32 = n & !31;
    if n32 > 0 {
        // SAFETY: `i < n32 <= n`, so `src` has at least `n32 * 2` bytes and
        // `dst` has at least `n32` f32s. `fcvtl`/`fcvtl2` are valid on all bit patterns.
        unsafe {
            let sptr = src.as_ptr();
            let dptr = dst.as_mut_ptr();
            let rem = n32 / 32;
            core::arch::asm!(
                "1:",
                "ld1 {{v0.8h, v1.8h, v2.8h, v3.8h}}, [{sptr}], #64",
                "fcvtl  v4.4s, v0.4h",
                "fcvtl2 v5.4s, v0.8h",
                "fcvtl  v6.4s, v1.4h",
                "fcvtl2 v7.4s, v1.8h",
                "st1 {{v4.4s, v5.4s, v6.4s, v7.4s}}, [{dptr}], #64",
                "fcvtl  v4.4s, v2.4h",
                "fcvtl2 v5.4s, v2.8h",
                "fcvtl  v6.4s, v3.4h",
                "fcvtl2 v7.4s, v3.8h",
                "st1 {{v4.4s, v5.4s, v6.4s, v7.4s}}, [{dptr}], #64",
                "subs {rem}, {rem}, #1",
                "b.ne 1b",
                sptr = inout(reg) sptr => _,
                dptr = inout(reg) dptr => _,
                rem = inout(reg) rem => _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                out("v5") _,
                out("v6") _,
                out("v7") _,
                options(nostack),
            );
        }
        i = n32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let sptr = src.as_ptr().add(i * 2);
            let dptr = dst.as_mut_ptr().add(i);
            core::arch::asm!(
                "ld1 {{v0.8h}}, [{sptr}]",
                "fcvtl  v1.4s, v0.4h",
                "fcvtl2 v2.4s, v0.8h",
                "st1 {{v1.4s, v2.4s}}, [{dptr}]",
                sptr = in(reg) sptr,
                dptr = in(reg) dptr,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                options(nostack),
            );
        }
        i += 8;
    }

    while i < n {
        dst[i] = half::f16::from_le_bytes([src[2 * i], src[2 * i + 1]]).to_f32();
        i += 1;
    }
}

/// Bulk-encode `f32` values into little-endian `f16` bytes using 4-stream
/// (32-elem) unrolled NEON `fcvtn`/`fcvtn2` instructions (IEEE round-to-nearest-even).
///
/// # Panics
/// Panics if `dst.len() != src.len() * 2`.
pub fn f32_to_f16_le_bytes(src: &[f32], dst: &mut [u8]) {
    assert_eq!(
        dst.len(),
        src.len() * 2,
        "dst byte length must be 2 * src.len()"
    );
    let n = src.len();
    let mut i = 0usize;

    let n32 = n & !31;
    if n32 > 0 {
        // SAFETY: `n32 <= n`, so `src` holds at least `n32` f32s and `dst` at least `n32 * 2` bytes.
        unsafe {
            let sptr = src.as_ptr();
            let dptr = dst.as_mut_ptr();
            let rem = n32 / 32;
            core::arch::asm!(
                "1:",
                "ld1 {{v0.4s, v1.4s, v2.4s, v3.4s}}, [{sptr}], #64",
                "fcvtn  v16.4h, v0.4s",
                "fcvtn2 v16.8h, v1.4s",
                "fcvtn  v17.4h, v2.4s",
                "fcvtn2 v17.8h, v3.4s",
                "ld1 {{v4.4s, v5.4s, v6.4s, v7.4s}}, [{sptr}], #64",
                "fcvtn  v18.4h, v4.4s",
                "fcvtn2 v18.8h, v5.4s",
                "fcvtn  v19.4h, v6.4s",
                "fcvtn2 v19.8h, v7.4s",
                "st1 {{v16.8h, v17.8h, v18.8h, v19.8h}}, [{dptr}], #64",
                "subs {rem}, {rem}, #1",
                "b.ne 1b",
                sptr = inout(reg) sptr => _,
                dptr = inout(reg) dptr => _,
                rem = inout(reg) rem => _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                out("v5") _,
                out("v6") _,
                out("v7") _,
                out("v16") _,
                out("v17") _,
                out("v18") _,
                out("v19") _,
                options(nostack),
            );
        }
        i = n32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let sptr = src.as_ptr().add(i);
            let dptr = dst.as_mut_ptr().add(i * 2);
            core::arch::asm!(
                "ld1 {{v0.4s, v1.4s}}, [{sptr}]",
                "fcvtn  v2.4h, v0.4s",
                "fcvtn2 v2.8h, v1.4s",
                "st1 {{v2.8h}}, [{dptr}]",
                sptr = in(reg) sptr,
                dptr = in(reg) dptr,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                options(nostack),
            );
        }
        i += 8;
    }

    while i < n {
        let b = half::f16::from_f32(src[i]).to_le_bytes();
        dst[2 * i] = b[0];
        dst[2 * i + 1] = b[1];
        i += 1;
    }
}

/// Bulk-decode little-endian `bf16` bytes into `f32` using 4-stream (32-elem)
/// unrolled NEON `vshll_n_u16::<16>`.
///
/// Matches `half::bf16::to_f32()` bit-for-bit across all 65,536 bit patterns.
///
/// # Panics
/// Panics if `src.len() != dst.len() * 2`.
pub fn bf16_le_bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len() * 2,
        "src byte length must be 2 * dst.len()"
    );
    let n = dst.len();
    let mut i = 0usize;

    // SAFETY: Every pointer advance stays strictly within `src` (`n*2` bytes) and `dst` (`n` f32s).
    // `vld1q_u16` / `vst1q_f32` support unaligned AArch64 accesses.
    unsafe {
        let sptr = src.as_ptr();
        let dptr = dst.as_mut_ptr();
        while i + 32 <= n {
            let p = sptr.add(i * 2).cast::<u16>();
            let h0 = vld1q_u16(p);
            let h1 = vld1q_u16(p.add(8));
            let h2 = vld1q_u16(p.add(16));
            let h3 = vld1q_u16(p.add(24));

            let out = dptr.add(i);
            vst1q_f32(
                out,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h0))),
            );
            vst1q_f32(
                out.add(4),
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h0))),
            );
            vst1q_f32(
                out.add(8),
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h1))),
            );
            vst1q_f32(
                out.add(12),
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h1))),
            );
            vst1q_f32(
                out.add(16),
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h2))),
            );
            vst1q_f32(
                out.add(20),
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h2))),
            );
            vst1q_f32(
                out.add(24),
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h3))),
            );
            vst1q_f32(
                out.add(28),
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h3))),
            );
            i += 32;
        }
        while i + 8 <= n {
            let h = vld1q_u16(sptr.add(i * 2).cast::<u16>());
            let out = dptr.add(i);
            vst1q_f32(
                out,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h))),
            );
            vst1q_f32(
                out.add(4),
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h))),
            );
            i += 8;
        }
        if i + 4 <= n {
            let h = vld1_u16(sptr.add(i * 2).cast::<u16>());
            vst1q_f32(dptr.add(i), vreinterpretq_f32_u32(vshll_n_u16::<16>(h)));
            i += 4;
        }
    }

    while i < n {
        dst[i] = half::bf16::from_le_bytes([src[2 * i], src[2 * i + 1]]).to_f32();
        i += 1;
    }
}

/// Convert 4 `f32` values to `bf16` (in the upper 16 bits of each `u32` lane)
/// with exact IEEE round-to-nearest-even and quiet-NaN preservation.
#[inline(always)]
unsafe fn f32x4_to_bf16_shifted(
    v: float32x4_t,
    v_abs_mask: uint32x4_t,
    v_inf: uint32x4_t,
    v_bias: uint32x4_t,
    v_one: uint32x4_t,
    v_qnan: uint32x4_t,
) -> uint32x4_t {
    // SAFETY: baseline AArch64 NEON intrinsics over register values.
    unsafe {
        let u = vreinterpretq_u32_f32(v);
        let is_nan = vcgtq_u32(vandq_u32(u, v_abs_mask), v_inf);
        let lsb = vandq_u32(vshrq_n_u32::<16>(u), v_one);
        let rounded = vaddq_u32(u, vaddq_u32(v_bias, lsb));
        let nan_val = vorrq_u32(u, v_qnan);
        vbslq_u32(is_nan, nan_val, rounded)
    }
}

/// Round 8 `f32` values split into `(lo, hi)` `uint16x8_t` halves to `bf16`
/// using exact round-to-nearest-even (valid for all finite `f32` inputs).
#[inline(always)]
unsafe fn bf16_round_u16x8(
    lo: uint16x8_t,
    hi: uint16x8_t,
    v_one: uint16x8_t,
    v_8000: uint16x8_t,
) -> uint16x8_t {
    // SAFETY: baseline AArch64 NEON integer operations.
    unsafe {
        let thresh = vsubq_u16(v_8000, vandq_u16(hi, v_one));
        let round_up = vcgtq_u16(lo, thresh);
        vsubq_u16(hi, round_up)
    }
}

/// Bulk-encode `f32` values into little-endian `bf16` bytes using 4-stream
/// (32-elem) `vld2q_u16` 16-bit lane rounding with exact NaN/Inf preservation.
///
/// Matches `half::bf16::from_f32()` bit-for-bit across normals, subnormals,
/// infinities, ties-to-even, and quiet/signaling NaNs.
///
/// # Panics
/// Panics if `dst.len() != src.len() * 2`.
pub fn f32_to_bf16_le_bytes(src: &[f32], dst: &mut [u8]) {
    assert_eq!(
        dst.len(),
        src.len() * 2,
        "dst byte length must be 2 * src.len()"
    );
    let n = src.len();
    let mut i = 0usize;

    // SAFETY: Every pointer advance stays strictly within `src` (`n` f32s) and `dst` (`n*2` bytes).
    unsafe {
        let v_one16 = vdupq_n_u16(1);
        let v_8000 = vdupq_n_u16(0x8000);
        let v_abs_mask = vdupq_n_u32(0x7FFF_FFFF);
        let v_inf = vdupq_n_u32(0x7F80_0000);
        let v_bias = vdupq_n_u32(0x0000_7FFF);
        let v_one = vdupq_n_u32(1);
        let v_qnan = vdupq_n_u32(0x0040_0000);

        let sptr = src.as_ptr();
        let sptr16 = sptr.cast::<u16>();
        let dptr = dst.as_mut_ptr();

        if cfg!(target_endian = "little") {
            while i + 32 <= n {
                let p = sptr16.add(i * 2);
                let p0 = vld2q_u16(p);
                let p1 = vld2q_u16(p.add(16));
                let p2 = vld2q_u16(p.add(32));
                let p3 = vld2q_u16(p.add(48));

                let r0 = bf16_round_u16x8(p0.0, p0.1, v_one16, v_8000);
                let r1 = bf16_round_u16x8(p1.0, p1.1, v_one16, v_8000);
                let r2 = bf16_round_u16x8(p2.0, p2.1, v_one16, v_8000);
                let r3 = bf16_round_u16x8(p3.0, p3.1, v_one16, v_8000);

                let out = dptr.add(i * 2).cast::<u16>();
                vst1q_u16(out, r0);
                vst1q_u16(out.add(8), r1);
                vst1q_u16(out.add(16), r2);
                vst1q_u16(out.add(24), r3);

                let e0 = vaddq_u16(p0.1, p0.1);
                let e1 = vaddq_u16(p1.1, p1.1);
                let e2 = vaddq_u16(p2.1, p2.1);
                let e3 = vaddq_u16(p3.1, p3.1);
                let max_exp = vmaxvq_u16(vmaxq_u16(vmaxq_u16(e0, e1), vmaxq_u16(e2, e3)));
                if max_exp >= 0xFF00 {
                    for j in i..i + 32 {
                        let b = half::bf16::from_f32(*sptr.add(j)).to_le_bytes();
                        *dptr.add(2 * j) = b[0];
                        *dptr.add(2 * j + 1) = b[1];
                    }
                }
                i += 32;
            }
        }
        while i + 8 <= n {
            let p = sptr.add(i);
            let r0 = f32x4_to_bf16_shifted(vld1q_f32(p), v_abs_mask, v_inf, v_bias, v_one, v_qnan);
            let r1 = f32x4_to_bf16_shifted(
                vld1q_f32(p.add(4)),
                v_abs_mask,
                v_inf,
                v_bias,
                v_one,
                v_qnan,
            );
            let out = dptr.add(i * 2).cast::<u16>();
            vst1q_u16(
                out,
                vcombine_u16(vshrn_n_u32::<16>(r0), vshrn_n_u32::<16>(r1)),
            );
            i += 8;
        }
        if i + 4 <= n {
            let r0 = f32x4_to_bf16_shifted(
                vld1q_f32(sptr.add(i)),
                v_abs_mask,
                v_inf,
                v_bias,
                v_one,
                v_qnan,
            );
            vst1_u16(dptr.add(i * 2).cast::<u16>(), vshrn_n_u32::<16>(r0));
            i += 4;
        }
    }

    while i < n {
        let b = half::bf16::from_f32(src[i]).to_le_bytes();
        dst[2 * i] = b[0];
        dst[2 * i + 1] = b[1];
        i += 1;
    }
}

// =============================================================================
// Dequantization helpers & block decoders (bit-exact with scalar decoders)
// =============================================================================

/// Store 16 signed `i8` values scaled by `d` into `out[0..16]`.
#[inline(always)]
unsafe fn store_i8x16_scaled(q: int8x16_t, d: f32, out: &mut [f32; 16]) {
    // SAFETY: NEON is baseline AArch64; `out` holds exactly 16 f32s.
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

/// Store 16 unsigned `u8` values as `dl * q - ml` (unfused for bit-exact parity).
#[inline(always)]
unsafe fn store_u8x16_affine(q: uint8x16_t, dl: f32, ml: f32, out: &mut [f32; 16]) {
    // SAFETY: NEON is baseline AArch64; `out` holds exactly 16 f32s.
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

/// Store 16 unsigned `u8` values as `q * d + m` (unfused for bit-exact parity).
#[inline(always)]
unsafe fn store_u8x16_affine_add(q: uint8x16_t, d: f32, m: f32, out: &mut [f32; 16]) {
    // SAFETY: NEON is baseline AArch64; `out` holds exactly 16 f32s.
    unsafe {
        let vd = vdupq_n_f32(d);
        let vm = vdupq_n_f32(m);
        let lo16 = vmovl_u8(vget_low_u8(q));
        let hi16 = vmovl_u8(vget_high_u8(q));
        let p = out.as_mut_ptr();
        let f0 = vcvtq_f32_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo16))));
        let f1 = vcvtq_f32_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo16))));
        let f2 = vcvtq_f32_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi16))));
        let f3 = vcvtq_f32_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi16))));
        vst1q_f32(p, vaddq_f32(vmulq_f32(f0, vd), vm));
        vst1q_f32(p.add(4), vaddq_f32(vmulq_f32(f1, vd), vm));
        vst1q_f32(p.add(8), vaddq_f32(vmulq_f32(f2, vd), vm));
        vst1q_f32(p.add(12), vaddq_f32(vmulq_f32(f3, vd), vm));
    }
}

/// Store 16 unsigned `u8` values as `(q as i32 - bias) as f32 * d`.
#[inline(always)]
unsafe fn store_u8x16_biased_scaled(q: uint8x16_t, bias: i32, d: f32, out: &mut [f32; 16]) {
    // SAFETY: NEON is baseline AArch64; `out` holds exactly 16 f32s.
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

/// Expand a 16-bit mask into 16 bytes where byte `j` is `0x10` if bit `j` is 1, else `0`.
#[inline(always)]
unsafe fn expand_u16_bits_to_bit4(bits: u16) -> uint8x16_t {
    // SAFETY: pure register NEON operations.
    unsafe {
        let lo_byte = (bits & 0xFF) as u8;
        let hi_byte = (bits >> 8) as u8;
        let arr: [u8; 16] = [
            lo_byte, lo_byte, lo_byte, lo_byte, lo_byte, lo_byte, lo_byte, lo_byte, hi_byte,
            hi_byte, hi_byte, hi_byte, hi_byte, hi_byte, hi_byte, hi_byte,
        ];
        let bit_masks: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let v = vld1q_u8(arr.as_ptr());
        let m = vld1q_u8(bit_masks.as_ptr());
        let masked = vandq_u8(v, m);
        // Non-zero lanes become 0xFF via `vcgtq_u8(masked, 0)` (or `vtstq_u8`), then `& 0x10`.
        let set = core::arch::aarch64::vtstq_u8(masked, m);
        vandq_u8(set, vdupq_n_u8(0x10))
    }
}

/// Q4_0 NEON decoder (bit-exact with scalar `dequantize_block_q4_0`).
pub(crate) fn dequantize_block_q4_0(block: &[u8; 18], y: &mut [f32; 32]) {
    let d = read_f16(block, 0);
    // SAFETY: `block[2..18]` has 16 bytes; `y` splits into two `[f32; 16]`.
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

/// Q4_1 NEON decoder (bit-exact with scalar `dequantize_block_q4_1`).
pub(crate) fn dequantize_block_q4_1(block: &[u8; 20], y: &mut [f32; 32]) {
    let d = read_f16(block, 0);
    let m = read_f16(block, 2);
    // SAFETY: `block[4..20]` has 16 bytes; `y` splits into two `[f32; 16]`.
    unsafe {
        let bytes = vld1q_u8(block.as_ptr().add(4));
        let mask = vdupq_n_u8(0x0f);
        let lo = vandq_u8(bytes, mask);
        let hi = vshrq_n_u8(bytes, 4);
        let (y_lo, y_hi) = y.as_chunks_mut::<16>().0.split_at_mut(1);
        store_u8x16_affine_add(lo, d, m, &mut y_lo[0]);
        store_u8x16_affine_add(hi, d, m, &mut y_hi[0]);
    }
}

/// Q5_0 NEON decoder (bit-exact with scalar `dequantize_block_q5_0`).
pub(crate) fn dequantize_block_q5_0(block: &[u8; 22], y: &mut [f32; 32]) {
    let d = read_f16(block, 0);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    // SAFETY: `block[6..22]` has 16 bytes; `y` splits into two `[f32; 16]`.
    unsafe {
        let bytes = vld1q_u8(block.as_ptr().add(6));
        let mask = vdupq_n_u8(0x0f);
        let lo = vorrq_u8(
            vandq_u8(bytes, mask),
            expand_u16_bits_to_bit4((qh & 0xFFFF) as u16),
        );
        let hi = vorrq_u8(
            vshrq_n_u8(bytes, 4),
            expand_u16_bits_to_bit4((qh >> 16) as u16),
        );
        let (y_lo, y_hi) = y.as_chunks_mut::<16>().0.split_at_mut(1);
        store_u8x16_biased_scaled(lo, 16, d, &mut y_lo[0]);
        store_u8x16_biased_scaled(hi, 16, d, &mut y_hi[0]);
    }
}

/// Q5_1 NEON decoder (bit-exact with scalar `dequantize_block_q5_1`).
pub(crate) fn dequantize_block_q5_1(block: &[u8; 24], y: &mut [f32; 32]) {
    let d = read_f16(block, 0);
    let m = read_f16(block, 2);
    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    // SAFETY: `block[8..24]` has 16 bytes; `y` splits into two `[f32; 16]`.
    unsafe {
        let bytes = vld1q_u8(block.as_ptr().add(8));
        let mask = vdupq_n_u8(0x0f);
        let lo = vorrq_u8(
            vandq_u8(bytes, mask),
            expand_u16_bits_to_bit4((qh & 0xFFFF) as u16),
        );
        let hi = vorrq_u8(
            vshrq_n_u8(bytes, 4),
            expand_u16_bits_to_bit4((qh >> 16) as u16),
        );
        let (y_lo, y_hi) = y.as_chunks_mut::<16>().0.split_at_mut(1);
        store_u8x16_affine_add(lo, d, m, &mut y_lo[0]);
        store_u8x16_affine_add(hi, d, m, &mut y_hi[0]);
    }
}

/// Q8_0 NEON decoder (bit-exact with scalar `dequantize_block_q8_0`).
pub(crate) fn dequantize_block_q8_0(block: &[u8; 34], y: &mut [f32; 32]) {
    let d = read_f16(block, 0);
    // SAFETY: `block[2..34]` has 32 bytes; `y` splits into two `[f32; 16]`.
    unsafe {
        let q0 = vld1q_s8(block.as_ptr().add(2).cast::<i8>());
        let q1 = vld1q_s8(block.as_ptr().add(18).cast::<i8>());
        let (y0, y1) = y.as_chunks_mut::<16>().0.split_at_mut(1);
        store_i8x16_scaled(q0, d, &mut y0[0]);
        store_i8x16_scaled(q1, d, &mut y1[0]);
    }
}

/// Q8_1 NEON decoder (bit-exact with scalar `dequantize_block_q8_1`).
pub(crate) fn dequantize_block_q8_1(block: &[u8; 36], y: &mut [f32; 32]) {
    let d = read_f16(block, 0);
    // SAFETY: `block[4..36]` has 32 bytes; `y` splits into two `[f32; 16]`.
    unsafe {
        let q0 = vld1q_s8(block.as_ptr().add(4).cast::<i8>());
        let q1 = vld1q_s8(block.as_ptr().add(20).cast::<i8>());
        let (y0, y1) = y.as_chunks_mut::<16>().0.split_at_mut(1);
        store_i8x16_scaled(q0, d, &mut y0[0]);
        store_i8x16_scaled(q1, d, &mut y1[0]);
    }
}

/// Q8_K NEON decoder (bit-exact with scalar `dequantize_block_q8_k`).
pub(crate) fn dequantize_block_q8_k(block: &[u8; 292], y: &mut [f32; QK_K]) {
    let d = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    let out_chunks = y.as_chunks_mut::<16>().0;
    // SAFETY: `block[4..260]` holds 16 chunks of 16 signed bytes.
    unsafe {
        let base = block.as_ptr().add(4).cast::<i8>();
        for (idx, out) in out_chunks.iter_mut().enumerate() {
            let q = vld1q_s8(base.add(idx * 16));
            store_i8x16_scaled(q, d, out);
        }
    }
}

/// Q2_K NEON decoder (bit-exact with scalar `dequantize_block_q2_k`).
pub(crate) fn dequantize_block_q2_k(block: &[u8; 84], y: &mut [f32; QK_K]) {
    let d = read_f16(block, 80);
    let min = read_f16(block, 82);
    let out_chunks = y.as_chunks_mut::<16>().0;
    // SAFETY: `q_base <= 16 + 32 + 16 = 64`, so `q_base + 16 <= 80 < 84`.
    unsafe {
        let mask = vdupq_n_u8(0x03);
        for (sub_idx, out) in out_chunks.iter_mut().enumerate() {
            let sc = block[sub_idx];
            let dl = d * f32::from(sc & 0x0f);
            let ml = min * f32::from(sc >> 4);
            let q_base = 16 + ((sub_idx >> 3) << 5) + ((sub_idx & 1) << 4);
            let bytes = vld1q_u8(block.as_ptr().add(q_base));
            let crumbs = match sub_idx & 6 {
                0 => vandq_u8(bytes, mask),
                2 => vandq_u8(vshrq_n_u8(bytes, 2), mask),
                4 => vandq_u8(vshrq_n_u8(bytes, 4), mask),
                _ => vshrq_n_u8(bytes, 6),
            };
            store_u8x16_affine(crumbs, dl, ml, out);
        }
    }
}

/// Q3_K NEON decoder (bit-exact with scalar `dequantize_block_q3_k`).
pub(crate) fn dequantize_block_q3_k(block: &[u8; 110], y: &mut [f32; QK_K]) {
    let d_all = read_f16(block, 108);
    let out_chunks = y.as_chunks_mut::<16>().0;
    // SAFETY: `q_base <= 80` (`+16 <= 96`), `hm_base <= 16` (`+16 <= 32`).
    unsafe {
        let mask2 = vdupq_n_u8(0x03);
        let mask_hm = vdupq_n_u8(0x04);
        let hm_lo = vld1q_u8(block.as_ptr());
        let hm_hi = vld1q_u8(block.as_ptr().add(16));
        for (sub_idx, out) in out_chunks.iter_mut().enumerate() {
            let low_sc = (block[96 + (sub_idx & 7)] >> ((sub_idx >> 3) << 2)) & 0x0f;
            let high_sc = (block[104 + (sub_idx & 3)] >> ((sub_idx >> 1) & 6)) & 3;
            let dl = d_all * (i32::from(low_sc | (high_sc << 4)) - 32) as f32;

            let q_base = 32 + ((sub_idx >> 3) << 5) + ((sub_idx & 1) << 4);
            let bytes = vld1q_u8(block.as_ptr().add(q_base));
            let low = match sub_idx & 6 {
                0 => vandq_u8(bytes, mask2),
                2 => vandq_u8(vshrq_n_u8(bytes, 2), mask2),
                4 => vandq_u8(vshrq_n_u8(bytes, 4), mask2),
                _ => vshrq_n_u8(bytes, 6),
            };
            let hm_v = if (sub_idx & 1) == 0 { hm_lo } else { hm_hi };
            let hm_shift = (sub_idx >> 1) as u32;
            let hm_bit = match hm_shift {
                0 => vandq_u8(vshlq_n_u8(hm_v, 2), mask_hm),
                1 => vandq_u8(vshlq_n_u8(hm_v, 1), mask_hm),
                2 => vandq_u8(hm_v, mask_hm),
                3 => vandq_u8(vshrq_n_u8(hm_v, 1), mask_hm),
                4 => vandq_u8(vshrq_n_u8(hm_v, 2), mask_hm),
                5 => vandq_u8(vshrq_n_u8(hm_v, 3), mask_hm),
                6 => vandq_u8(vshrq_n_u8(hm_v, 4), mask_hm),
                _ => vandq_u8(vshrq_n_u8(hm_v, 5), mask_hm),
            };
            // `low + ((hm_bit_01 - 1) << 2) == (low | hm_bit_04) - 4`.
            let q = vorrq_u8(low, hm_bit);
            store_u8x16_biased_scaled(q, 4, dl, out);
        }
    }
}

/// Q4_K NEON decoder (bit-exact with scalar `dequantize_block_q4_k`).
pub(crate) fn dequantize_block_q4_k(block: &[u8; 144], y: &mut [f32; QK_K]) {
    let d = read_f16(block, 0);
    let min = read_f16(block, 2);
    let scales = &block[4..16];
    let out_chunks = y.as_chunks_mut::<16>().0;
    // SAFETY: `q_base` in `16..=128`, so `q_base + 16 <= 144`.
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
    // SAFETY: `qh` at `block[16..48]`, `q_base` in `48..=144` (`+32 <= 176`).
    unsafe {
        let mask_lo = vdupq_n_u8(0x0f);
        let mask_hi = vdupq_n_u8(0x10);
        let mut bit0 = vld1q_u8(block.as_ptr().add(16));
        let mut bit1 = vld1q_u8(block.as_ptr().add(32));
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
    // SAFETY: `ql_base <= 112` (`+16 <= 128`), `qh_base <= 176` (`+16 <= 192`).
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
    // SAFETY: `lut` has 16 entries, `qs` has 16 bytes, `y` has 32 f32s.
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
    // SAFETY: `qs` is 16 bytes, `KVALUES_IQ4NL` is 16 bytes.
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
    // SAFETY: `qs` is 16 bytes, `KVALUES_MXFP4` is 16 bytes.
    unsafe {
        decode_lut4_32(d, qs, &KVALUES_MXFP4, y);
    }
}

/// NVFP4 NEON decoder (bit-exact with scalar `dequantize_block_nvfp4`).
pub(crate) fn dequantize_block_nvfp4(block: &[u8; 36], y: &mut [f32; 64]) {
    let out_chunks = y.as_chunks_mut::<16>().0;
    // SAFETY: `block[4..36]` has 4 sub-blocks of 8 bytes (16 nibbles each);
    // `KVALUES_MXFP4` has 16 entries.
    unsafe {
        let table = vld1q_s8(KVALUES_MXFP4.as_ptr());
        let mask = vdupq_n_u8(0x0f);
        for (sub, out) in out_chunks.iter_mut().enumerate() {
            let d = ue4m3_to_fp32(block[sub]);
            let q8 = core::arch::aarch64::vld1_u8(block.as_ptr().add(4 + 8 * sub));
            let lo8 = core::arch::aarch64::vand_u8(q8, vget_low_u8(mask));
            let hi8 = core::arch::aarch64::vshr_n_u8::<4>(q8);
            let idx = vcombine_u8(lo8, hi8);
            let vals = vqtbl1q_s8(table, idx);
            store_i8x16_scaled(vals, d, out);
        }
    }
}

// =============================================================================
// NEON Quantizers (bit-exact with scalar legacy & K-quant encoders)
// =============================================================================

/// Find the first element in `xb` whose magnitude achieves `amax` (exact
/// left-to-right tie-breaking matching `if amax < v.abs() { amax = v.abs(); max = v; }`).
/// Only invoked on the rare exact tie `pos_max == -neg_min && pos_max > 0.0`.
#[cold]
#[inline(never)]
fn signed_first_amax(xb: &[f32], amax: f32) -> f32 {
    for &v in xb {
        if v.abs() == amax {
            return v;
        }
    }
    0.0
}

/// Branchless-common-case `(amax, signed_max)` across 32 floats already in NEON
/// registers, bit-exact with scalar left-to-right `if amax < v.abs()`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn signed_amax_x32(
    v0: float32x4_t,
    v1: float32x4_t,
    v2: float32x4_t,
    v3: float32x4_t,
    v4: float32x4_t,
    v5: float32x4_t,
    v6: float32x4_t,
    v7: float32x4_t,
    xb: &[f32],
) -> (f32, f32) {
    // SAFETY: baseline AArch64 NEON min/max reductions.
    unsafe {
        let hi0 = vmaxnmq_f32(vmaxnmq_f32(v0, v1), vmaxnmq_f32(v2, v3));
        let hi1 = vmaxnmq_f32(vmaxnmq_f32(v4, v5), vmaxnmq_f32(v6, v7));
        let pos_max = vmaxnmvq_f32(vmaxnmq_f32(hi0, hi1));

        let lo0 = vminnmq_f32(vminnmq_f32(v0, v1), vminnmq_f32(v2, v3));
        let lo1 = vminnmq_f32(vminnmq_f32(v4, v5), vminnmq_f32(v6, v7));
        let neg_min = vminnmvq_f32(vminnmq_f32(lo0, lo1));

        let pos = pos_max.max(0.0);
        let neg = (-neg_min).max(0.0);
        if pos > neg {
            (pos, pos_max)
        } else if neg > pos {
            (neg, neg_min)
        } else if pos > 0.0 {
            (pos, signed_first_amax(xb, pos))
        } else {
            (0.0, 0.0)
        }
    }
}

/// Branchless-common-case `(amax, signed_max)` across 16 floats already in NEON
/// registers, bit-exact with scalar left-to-right `if amax < v.abs()`.
#[inline(always)]
unsafe fn signed_amax_x16(
    v0: float32x4_t,
    v1: float32x4_t,
    v2: float32x4_t,
    v3: float32x4_t,
    xb: &[f32],
) -> (f32, f32) {
    // SAFETY: baseline AArch64 NEON min/max reductions.
    unsafe {
        let pos_max = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(v0, v1), vmaxnmq_f32(v2, v3)));
        let neg_min = vminnmvq_f32(vminnmq_f32(vminnmq_f32(v0, v1), vminnmq_f32(v2, v3)));

        let pos = pos_max.max(0.0);
        let neg = (-neg_min).max(0.0);
        if pos > neg {
            (pos, pos_max)
        } else if neg > pos {
            (neg, neg_min)
        } else if pos > 0.0 {
            (pos, signed_first_amax(xb, pos))
        } else {
            (0.0, 0.0)
        }
    }
}

/// Narrow four `int32x4_t` vectors (already clamped to `[-128, 127]`) to one `int8x16_t`.
#[inline(always)]
unsafe fn pack_s32x16_to_s8(
    q0: int32x4_t,
    q1: int32x4_t,
    q2: int32x4_t,
    q3: int32x4_t,
) -> int8x16_t {
    // SAFETY: baseline AArch64 NEON narrowing intrinsics.
    unsafe {
        let s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        let s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23))
    }
}

/// Narrow four `int32x4_t` vectors (already clamped to `[0, 255]`) to one `uint8x16_t`.
#[inline(always)]
unsafe fn pack_s32x16_to_u8(
    q0: int32x4_t,
    q1: int32x4_t,
    q2: int32x4_t,
    q3: int32x4_t,
) -> uint8x16_t {
    // SAFETY: baseline AArch64 NEON narrowing intrinsics.
    unsafe {
        let u01 = vcombine_u16(vqmovun_s32(q0), vqmovun_s32(q1));
        let u23 = vcombine_u16(vqmovun_s32(q2), vqmovun_s32(q3));
        vcombine_u8(vqmovn_u16(u01), vqmovn_u16(u23))
    }
}

/// Q8_0 NEON quantizer (bit-exact with scalar `quantize_q8_0`, using `fcvtas`
/// + `vqmovn` + `vst1q_s8` vectorized narrow stores).
pub(crate) fn quantize_q8_0(x: &[f32], out: &mut [u8]) {
    // SAFETY: `xb` is `[f32; 32]`, `ob` is `[u8; 34]` with `ob[2..34]` holding 32 `i8`s.
    unsafe {
        let v_lo = vdupq_n_s32(-127);
        let v_hi = vdupq_n_s32(127);
        let v_zero = vdupq_n_f32(0.0);

        for (xb, ob) in x
            .as_chunks::<32>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<34>().0.iter_mut())
        {
            let xp = xb.as_ptr();
            let v0 = vld1q_f32(xp);
            let v1 = vld1q_f32(xp.add(4));
            let v2 = vld1q_f32(xp.add(8));
            let v3 = vld1q_f32(xp.add(12));
            let v4 = vld1q_f32(xp.add(16));
            let v5 = vld1q_f32(xp.add(20));
            let v6 = vld1q_f32(xp.add(24));
            let v7 = vld1q_f32(xp.add(28));

            let m01 = vmaxnmq_f32(vabsq_f32(v0), vabsq_f32(v1));
            let m23 = vmaxnmq_f32(vabsq_f32(v2), vabsq_f32(v3));
            let m45 = vmaxnmq_f32(vabsq_f32(v4), vabsq_f32(v5));
            let m67 = vmaxnmq_f32(vabsq_f32(v6), vabsq_f32(v7));
            let m03 = vmaxnmq_f32(m01, m23);
            let m47 = vmaxnmq_f32(m45, m67);
            let amax = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m03, m47), v_zero));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            put_f16(ob, 0, d);

            let vid = vdupq_n_f32(id);
            let q0 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v0, vid)), v_lo), v_hi);
            let q1 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v1, vid)), v_lo), v_hi);
            let q2 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v2, vid)), v_lo), v_hi);
            let q3 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v3, vid)), v_lo), v_hi);
            let q4 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v4, vid)), v_lo), v_hi);
            let q5 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v5, vid)), v_lo), v_hi);
            let q6 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v6, vid)), v_lo), v_hi);
            let q7 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v7, vid)), v_lo), v_hi);

            let op = ob.as_mut_ptr().add(2).cast::<i8>();
            vst1q_s8(op, pack_s32x16_to_s8(q0, q1, q2, q3));
            vst1q_s8(op.add(16), pack_s32x16_to_s8(q4, q5, q6, q7));
        }
    }
}

/// Q8_1 NEON quantizer (bit-exact with scalar `quantize_q8_1`).
pub(crate) fn quantize_q8_1(x: &[f32], out: &mut [u8]) {
    // SAFETY: `xb` is `[f32; 32]`, `ob` is `[u8; 36]` with `ob[4..36]` holding 32 `i8`s.
    unsafe {
        let v_lo = vdupq_n_s32(-127);
        let v_hi = vdupq_n_s32(127);
        let v_zero = vdupq_n_f32(0.0);

        for (xb, ob) in x
            .as_chunks::<32>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<36>().0.iter_mut())
        {
            let xp = xb.as_ptr();
            let v0 = vld1q_f32(xp);
            let v1 = vld1q_f32(xp.add(4));
            let v2 = vld1q_f32(xp.add(8));
            let v3 = vld1q_f32(xp.add(12));
            let v4 = vld1q_f32(xp.add(16));
            let v5 = vld1q_f32(xp.add(20));
            let v6 = vld1q_f32(xp.add(24));
            let v7 = vld1q_f32(xp.add(28));

            let m01 = vmaxnmq_f32(vabsq_f32(v0), vabsq_f32(v1));
            let m23 = vmaxnmq_f32(vabsq_f32(v2), vabsq_f32(v3));
            let m45 = vmaxnmq_f32(vabsq_f32(v4), vabsq_f32(v5));
            let m67 = vmaxnmq_f32(vabsq_f32(v6), vabsq_f32(v7));
            let amax = vmaxnmvq_f32(vmaxnmq_f32(
                vmaxnmq_f32(vmaxnmq_f32(m01, m23), vmaxnmq_f32(m45, m67)),
                v_zero,
            ));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            put_f16(ob, 0, d);

            let vid = vdupq_n_f32(id);
            let q0 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v0, vid)), v_lo), v_hi);
            let q1 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v1, vid)), v_lo), v_hi);
            let q2 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v2, vid)), v_lo), v_hi);
            let q3 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v3, vid)), v_lo), v_hi);
            let q4 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v4, vid)), v_lo), v_hi);
            let q5 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v5, vid)), v_lo), v_hi);
            let q6 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v6, vid)), v_lo), v_hi);
            let q7 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v7, vid)), v_lo), v_hi);

            let s01 = vaddq_s32(q0, q1);
            let s23 = vaddq_s32(q2, q3);
            let s45 = vaddq_s32(q4, q5);
            let s67 = vaddq_s32(q6, q7);
            let sum = vaddvq_s32(vaddq_s32(vaddq_s32(s01, s23), vaddq_s32(s45, s67)));
            put_f16(ob, 2, sum as f32 * d);

            let op = ob.as_mut_ptr().add(4).cast::<i8>();
            vst1q_s8(op, pack_s32x16_to_s8(q0, q1, q2, q3));
            vst1q_s8(op.add(16), pack_s32x16_to_s8(q4, q5, q6, q7));
        }
    }
}

/// Q4_0 NEON quantizer (unweighted fast path; bit-exact with scalar `quantize_q4_0`).
pub(crate) fn quantize_q4_0(x: &[f32], out: &mut [u8]) {
    // SAFETY: `xb` is `[f32; 32]`, `ob` is `[u8; 18]` with `ob[2..18]` holding 16 nibble bytes.
    unsafe {
        let v_bias = vdupq_n_f32(8.5);
        let v_zero_i = vdupq_n_s32(0);
        let v_max_i = vdupq_n_s32(15);

        for (xb, ob) in x
            .as_chunks::<32>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<18>().0.iter_mut())
        {
            let xp = xb.as_ptr();
            let v0 = vld1q_f32(xp);
            let v1 = vld1q_f32(xp.add(4));
            let v2 = vld1q_f32(xp.add(8));
            let v3 = vld1q_f32(xp.add(12));
            let v4 = vld1q_f32(xp.add(16));
            let v5 = vld1q_f32(xp.add(20));
            let v6 = vld1q_f32(xp.add(24));
            let v7 = vld1q_f32(xp.add(28));

            let (_, max) = signed_amax_x32(v0, v1, v2, v3, v4, v5, v6, v7, xb);
            let d = max / -8.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            put_f16(ob, 0, d);

            let vid = vdupq_n_f32(id);
            let q0 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v0, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q1 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v1, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q2 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v2, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q3 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v3, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q4 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v4, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q5 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v5, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q6 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v6, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q7 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v7, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );

            let lo = pack_s32x16_to_u8(q0, q1, q2, q3);
            let hi = pack_s32x16_to_u8(q4, q5, q6, q7);
            vst1q_u8(ob.as_mut_ptr().add(2), vorrq_u8(lo, vshlq_n_u8(hi, 4)));
        }
    }
}

/// Q4_1 NEON quantizer (unweighted fast path; bit-exact with scalar `quantize_q4_1`).
pub(crate) fn quantize_q4_1(x: &[f32], out: &mut [u8]) {
    // SAFETY: `xb` is `[f32; 32]`, `ob` is `[u8; 20]` with `ob[4..20]` holding 16 nibble bytes.
    unsafe {
        let v_fmax = vdupq_n_f32(f32::MAX);
        let v_fmin = vdupq_n_f32(f32::MIN);
        let v_half = vdupq_n_f32(0.5);
        let v_zero_i = vdupq_n_s32(0);
        let v_max_i = vdupq_n_s32(15);

        for (xb, ob) in x
            .as_chunks::<32>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<20>().0.iter_mut())
        {
            let xp = xb.as_ptr();
            let v0 = vld1q_f32(xp);
            let v1 = vld1q_f32(xp.add(4));
            let v2 = vld1q_f32(xp.add(8));
            let v3 = vld1q_f32(xp.add(12));
            let v4 = vld1q_f32(xp.add(16));
            let v5 = vld1q_f32(xp.add(20));
            let v6 = vld1q_f32(xp.add(24));
            let v7 = vld1q_f32(xp.add(28));

            let mn0 = vminnmq_f32(vminnmq_f32(v0, v1), vminnmq_f32(v2, v3));
            let mn1 = vminnmq_f32(vminnmq_f32(v4, v5), vminnmq_f32(v6, v7));
            let min = vminnmvq_f32(vminnmq_f32(vminnmq_f32(mn0, mn1), v_fmax));

            let mx0 = vmaxnmq_f32(vmaxnmq_f32(v0, v1), vmaxnmq_f32(v2, v3));
            let mx1 = vmaxnmq_f32(vmaxnmq_f32(v4, v5), vmaxnmq_f32(v6, v7));
            let max = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(mx0, mx1), v_fmin));

            let d = (max - min) / 15.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            put_f16(ob, 0, d);
            put_f16(ob, 2, min);

            let vmin = vdupq_n_f32(min);
            let vid = vdupq_n_f32(id);
            let q0 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v0, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q1 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v1, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q2 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v2, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q3 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v3, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q4 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v4, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q5 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v5, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q6 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v6, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q7 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v7, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );

            let lo = pack_s32x16_to_u8(q0, q1, q2, q3);
            let hi = pack_s32x16_to_u8(q4, q5, q6, q7);
            vst1q_u8(ob.as_mut_ptr().add(4), vorrq_u8(lo, vshlq_n_u8(hi, 4)));
        }
    }
}

/// Extract bit 4 (`0x10`) from each of 16 bytes into a 16-bit mask.
#[inline(always)]
unsafe fn pack_bit4_to_u16(v: uint8x16_t) -> u16 {
    // SAFETY: baseline AArch64 NEON register ops.
    unsafe {
        let weights: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let w = vld1q_u8(weights.as_ptr());
        let mask = core::arch::aarch64::vtstq_u8(v, vdupq_n_u8(0x10));
        let bits = vandq_u8(mask, w);
        let lo = core::arch::aarch64::vaddv_u8(vget_low_u8(bits));
        let hi = core::arch::aarch64::vaddv_u8(vget_high_u8(bits));
        u16::from(lo) | (u16::from(hi) << 8)
    }
}

/// Q5_0 NEON quantizer (unweighted fast path; bit-exact with scalar `quantize_q5_0`).
pub(crate) fn quantize_q5_0(x: &[f32], out: &mut [u8]) {
    // SAFETY: `xb` is `[f32; 32]`, `ob` is `[u8; 22]`.
    unsafe {
        let v_bias = vdupq_n_f32(16.5);
        let v_zero_i = vdupq_n_s32(0);
        let v_max_i = vdupq_n_s32(31);
        let v_mask4 = vdupq_n_u8(0x0f);

        for (xb, ob) in x
            .as_chunks::<32>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<22>().0.iter_mut())
        {
            let xp = xb.as_ptr();
            let v0 = vld1q_f32(xp);
            let v1 = vld1q_f32(xp.add(4));
            let v2 = vld1q_f32(xp.add(8));
            let v3 = vld1q_f32(xp.add(12));
            let v4 = vld1q_f32(xp.add(16));
            let v5 = vld1q_f32(xp.add(20));
            let v6 = vld1q_f32(xp.add(24));
            let v7 = vld1q_f32(xp.add(28));

            let (_, max) = signed_amax_x32(v0, v1, v2, v3, v4, v5, v6, v7, xb);
            let d = max / -16.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            put_f16(ob, 0, d);

            let vid = vdupq_n_f32(id);
            let q0 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v0, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q1 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v1, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q2 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v2, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q3 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v3, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q4 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v4, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q5 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v5, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q6 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v6, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q7 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(v7, vid), v_bias)),
                    v_zero_i,
                ),
                v_max_i,
            );

            let lo = pack_s32x16_to_u8(q0, q1, q2, q3);
            let hi = pack_s32x16_to_u8(q4, q5, q6, q7);
            let qh = u32::from(pack_bit4_to_u16(lo)) | (u32::from(pack_bit4_to_u16(hi)) << 16);
            ob[2..6].copy_from_slice(&qh.to_le_bytes());
            vst1q_u8(
                ob.as_mut_ptr().add(6),
                vorrq_u8(vandq_u8(lo, v_mask4), vshlq_n_u8(vandq_u8(hi, v_mask4), 4)),
            );
        }
    }
}

/// Q5_1 NEON quantizer (unweighted fast path; bit-exact with scalar `quantize_q5_1`).
pub(crate) fn quantize_q5_1(x: &[f32], out: &mut [u8]) {
    // SAFETY: `xb` is `[f32; 32]`, `ob` is `[u8; 24]`.
    unsafe {
        let v_fmax = vdupq_n_f32(f32::MAX);
        let v_fmin = vdupq_n_f32(f32::MIN);
        let v_half = vdupq_n_f32(0.5);
        let v_zero_i = vdupq_n_s32(0);
        let v_max_i = vdupq_n_s32(31);
        let v_mask4 = vdupq_n_u8(0x0f);

        for (xb, ob) in x
            .as_chunks::<32>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<24>().0.iter_mut())
        {
            let xp = xb.as_ptr();
            let v0 = vld1q_f32(xp);
            let v1 = vld1q_f32(xp.add(4));
            let v2 = vld1q_f32(xp.add(8));
            let v3 = vld1q_f32(xp.add(12));
            let v4 = vld1q_f32(xp.add(16));
            let v5 = vld1q_f32(xp.add(20));
            let v6 = vld1q_f32(xp.add(24));
            let v7 = vld1q_f32(xp.add(28));

            let mn0 = vminnmq_f32(vminnmq_f32(v0, v1), vminnmq_f32(v2, v3));
            let mn1 = vminnmq_f32(vminnmq_f32(v4, v5), vminnmq_f32(v6, v7));
            let min = vminnmvq_f32(vminnmq_f32(vminnmq_f32(mn0, mn1), v_fmax));

            let mx0 = vmaxnmq_f32(vmaxnmq_f32(v0, v1), vmaxnmq_f32(v2, v3));
            let mx1 = vmaxnmq_f32(vmaxnmq_f32(v4, v5), vmaxnmq_f32(v6, v7));
            let max = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(mx0, mx1), v_fmin));

            let d = (max - min) / 31.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            put_f16(ob, 0, d);
            put_f16(ob, 2, min);

            let vmin = vdupq_n_f32(min);
            let vid = vdupq_n_f32(id);
            let q0 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v0, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q1 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v1, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q2 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v2, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q3 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v3, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q4 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v4, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q5 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v5, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q6 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v6, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );
            let q7 = vminq_s32(
                vmaxq_s32(
                    vcvtq_s32_f32(vaddq_f32(vmulq_f32(vsubq_f32(v7, vmin), vid), v_half)),
                    v_zero_i,
                ),
                v_max_i,
            );

            let lo = pack_s32x16_to_u8(q0, q1, q2, q3);
            let hi = pack_s32x16_to_u8(q4, q5, q6, q7);
            let qh = u32::from(pack_bit4_to_u16(lo)) | (u32::from(pack_bit4_to_u16(hi)) << 16);
            ob[4..8].copy_from_slice(&qh.to_le_bytes());
            vst1q_u8(
                ob.as_mut_ptr().add(8),
                vorrq_u8(vandq_u8(lo, v_mask4), vshlq_n_u8(vandq_u8(hi, v_mask4), 4)),
            );
        }
    }
}

/// Q8_K NEON quantizer (bit-exact with scalar `quantize_q8_k`, using `fcvtns`
/// + `saddlv` for 16-element `bsums`).
pub(crate) fn quantize_q8_k(x: &[f32], out: &mut [u8]) {
    // SAFETY: `xb` is `[f32; 256]`, `ob` is `[u8; 292]`.
    unsafe {
        let v_lo = vdupq_n_s32(-128);
        let v_hi = vdupq_n_s32(127);
        let v_zero = vdupq_n_f32(0.0);

        for (xb, ob) in x
            .as_chunks::<QK_K>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<292>().0.iter_mut())
        {
            let xp = xb.as_ptr();
            let mut hi0 = v_zero;
            let mut hi1 = v_zero;
            let mut hi2 = v_zero;
            let mut hi3 = v_zero;
            let mut lo0 = v_zero;
            let mut lo1 = v_zero;
            let mut lo2 = v_zero;
            let mut lo3 = v_zero;
            let mut k = 0usize;
            while k < QK_K {
                let a0 = vld1q_f32(xp.add(k));
                let a1 = vld1q_f32(xp.add(k + 4));
                let a2 = vld1q_f32(xp.add(k + 8));
                let a3 = vld1q_f32(xp.add(k + 12));
                hi0 = vmaxnmq_f32(hi0, a0);
                hi1 = vmaxnmq_f32(hi1, a1);
                hi2 = vmaxnmq_f32(hi2, a2);
                hi3 = vmaxnmq_f32(hi3, a3);
                lo0 = vminnmq_f32(lo0, a0);
                lo1 = vminnmq_f32(lo1, a1);
                lo2 = vminnmq_f32(lo2, a2);
                lo3 = vminnmq_f32(lo3, a3);
                k += 16;
            }
            let pos = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(hi0, hi1), vmaxnmq_f32(hi2, hi3)));
            let neg_min = vminnmvq_f32(vminnmq_f32(vminnmq_f32(lo0, lo1), vminnmq_f32(lo2, lo3)));
            let neg = -neg_min;
            let max = if pos > neg {
                pos
            } else if neg > pos {
                neg_min
            } else if pos > 0.0 {
                signed_first_amax(xb, pos)
            } else {
                ob.fill(0);
                continue;
            };
            let iscale = -127.0 / max;
            ob[0..4].copy_from_slice(&(1.0 / iscale).to_le_bytes());

            let vis = vdupq_n_f32(iscale);
            let op = ob.as_mut_ptr().add(4).cast::<i8>();
            for j in 0..16 {
                let p = xp.add(16 * j);
                let q0 = vminq_s32(
                    vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p), vis)), v_lo),
                    v_hi,
                );
                let q1 = vminq_s32(
                    vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(4)), vis)), v_lo),
                    v_hi,
                );
                let q2 = vminq_s32(
                    vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(8)), vis)), v_lo),
                    v_hi,
                );
                let q3 = vminq_s32(
                    vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(12)), vis)), v_lo),
                    v_hi,
                );
                let packed = pack_s32x16_to_s8(q0, q1, q2, q3);
                vst1q_s8(op.add(16 * j), packed);
                let bsum = vaddlvq_s8(packed);
                ob[260 + 2 * j..262 + 2 * j].copy_from_slice(&bsum.to_le_bytes());
            }
        }
    }
}

/// Register-resident NEON 32-element weighted scale/minimum search for Q4_K / Q5_K.
///
/// Keeps all 32 input floats and weights live in NEON registers across all
/// `nstep + 1` candidate scales (eliminating `laux` memory round-trips and
/// vectorizing `fcvtns` + 4-wide `FMLA` accumulations).
#[inline]
unsafe fn make_qkx2_quants_32_neon(
    nmax: i32,
    x: &[f32; 32],
    weights: &[f32; 32],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
) -> (f32, f32) {
    // SAFETY: `x` and `weights` each have exactly 32 floats; pure NEON register math.
    unsafe {
        let xp = x.as_ptr();
        let wp = weights.as_ptr();
        let x0 = vld1q_f32(xp);
        let x1 = vld1q_f32(xp.add(4));
        let x2 = vld1q_f32(xp.add(8));
        let x3 = vld1q_f32(xp.add(12));
        let x4 = vld1q_f32(xp.add(16));
        let x5 = vld1q_f32(xp.add(20));
        let x6 = vld1q_f32(xp.add(24));
        let x7 = vld1q_f32(xp.add(28));

        let w0 = vld1q_f32(wp);
        let w1 = vld1q_f32(wp.add(4));
        let w2 = vld1q_f32(wp.add(8));
        let w3 = vld1q_f32(wp.add(12));
        let w4 = vld1q_f32(wp.add(16));
        let w5 = vld1q_f32(wp.add(20));
        let w6 = vld1q_f32(wp.add(24));
        let w7 = vld1q_f32(wp.add(28));

        let mut min = vminnmvq_f32(vminnmq_f32(
            vminnmq_f32(vminnmq_f32(x0, x1), vminnmq_f32(x2, x3)),
            vminnmq_f32(vminnmq_f32(x4, x5), vminnmq_f32(x6, x7)),
        ));
        let max = vmaxnmvq_f32(vmaxnmq_f32(
            vmaxnmq_f32(vmaxnmq_f32(x0, x1), vmaxnmq_f32(x2, x3)),
            vmaxnmq_f32(vmaxnmq_f32(x4, x5), vmaxnmq_f32(x6, x7)),
        ));
        if min > 0.0 {
            min = 0.0;
        }
        if max <= min || !min.is_finite() || !max.is_finite() {
            return (0.0, (-min).max(0.0));
        }

        let sw0 = vaddq_f32(vaddq_f32(w0, w1), vaddq_f32(w2, w3));
        let sw1 = vaddq_f32(vaddq_f32(w4, w5), vaddq_f32(w6, w7));
        let sum_w = vaddvq_f32(vaddq_f32(sw0, sw1));

        let wx0 = vmulq_f32(w0, x0);
        let wx1 = vmulq_f32(w1, x1);
        let wx2 = vmulq_f32(w2, x2);
        let wx3 = vmulq_f32(w3, x3);
        let wx4 = vmulq_f32(w4, x4);
        let wx5 = vmulq_f32(w5, x5);
        let wx6 = vmulq_f32(w6, x6);
        let wx7 = vmulq_f32(w7, x7);
        let sum_x = vaddvq_f32(vaddq_f32(
            vaddq_f32(vaddq_f32(wx0, wx1), vaddq_f32(wx2, wx3)),
            vaddq_f32(vaddq_f32(wx4, wx5), vaddq_f32(wx6, wx7)),
        ));

        let mut vmin = vdupq_n_f32(min);
        let mut dx0 = vsubq_f32(x0, vmin);
        let mut dx1 = vsubq_f32(x1, vmin);
        let mut dx2 = vsubq_f32(x2, vmin);
        let mut dx3 = vsubq_f32(x3, vmin);
        let mut dx4 = vsubq_f32(x4, vmin);
        let mut dx5 = vsubq_f32(x5, vmin);
        let mut dx6 = vsubq_f32(x6, vmin);
        let mut dx7 = vsubq_f32(x7, vmin);

        let v_zero = vdupq_n_s32(0);
        let v_nmax = vdupq_n_s32(nmax);

        let mut range = max - min;
        let iscale0 = nmax as f32 / range;
        let mut scale = 1.0 / iscale0;

        // Initial candidate error.
        let vis0 = vdupq_n_f32(iscale0);
        let vsc0 = vdupq_n_f32(scale);
        let mut err0 = vdupq_n_f32(0.0);
        let mut err1 = vdupq_n_f32(0.0);
        macro_rules! eval_init_err {
            ($dx:expr, $x:expr, $w:expr, $acc:expr) => {{
                let q = vcvtq_f32_s32(vminq_s32(
                    vmaxq_s32(vcvtnq_s32_f32(vmulq_f32($dx, vis0)), v_zero),
                    v_nmax,
                ));
                let d = vsubq_f32(vaddq_f32(vmulq_f32(vsc0, q), vmin), $x);
                $acc = vfmaq_f32($acc, $w, vmulq_f32(d, d));
            }};
        }
        eval_init_err!(dx0, x0, w0, err0);
        eval_init_err!(dx1, x1, w1, err1);
        eval_init_err!(dx2, x2, w2, err0);
        eval_init_err!(dx3, x3, w3, err1);
        eval_init_err!(dx4, x4, w4, err0);
        eval_init_err!(dx5, x5, w5, err1);
        eval_init_err!(dx6, x6, w6, err0);
        eval_init_err!(dx7, x7, w7, err1);
        let mut best_err = vaddvq_f32(vaddq_f32(err0, err1));

        for is in 0..=nstep {
            let iscale = (rmin + rdelta * is as f32 + nmax as f32) / range;
            let vis = vdupq_n_f32(iscale);

            let q0 = vcvtq_f32_s32(vminq_s32(
                vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(dx0, vis)), v_zero),
                v_nmax,
            ));
            let q1 = vcvtq_f32_s32(vminq_s32(
                vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(dx1, vis)), v_zero),
                v_nmax,
            ));
            let q2 = vcvtq_f32_s32(vminq_s32(
                vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(dx2, vis)), v_zero),
                v_nmax,
            ));
            let q3 = vcvtq_f32_s32(vminq_s32(
                vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(dx3, vis)), v_zero),
                v_nmax,
            ));
            let q4 = vcvtq_f32_s32(vminq_s32(
                vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(dx4, vis)), v_zero),
                v_nmax,
            ));
            let q5 = vcvtq_f32_s32(vminq_s32(
                vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(dx5, vis)), v_zero),
                v_nmax,
            ));
            let q6 = vcvtq_f32_s32(vminq_s32(
                vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(dx6, vis)), v_zero),
                v_nmax,
            ));
            let q7 = vcvtq_f32_s32(vminq_s32(
                vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(dx7, vis)), v_zero),
                v_nmax,
            ));

            let wq0 = vmulq_f32(w0, q0);
            let wq1 = vmulq_f32(w1, q1);
            let wq2 = vmulq_f32(w2, q2);
            let wq3 = vmulq_f32(w3, q3);
            let wq4 = vmulq_f32(w4, q4);
            let wq5 = vmulq_f32(w5, q5);
            let wq6 = vmulq_f32(w6, q6);
            let wq7 = vmulq_f32(w7, q7);

            let sum_l = vaddvq_f32(vaddq_f32(
                vaddq_f32(vaddq_f32(wq0, wq1), vaddq_f32(wq2, wq3)),
                vaddq_f32(vaddq_f32(wq4, wq5), vaddq_f32(wq6, wq7)),
            ));

            let mut sl2_0 = vmulq_f32(wq0, q0);
            let mut sl2_1 = vmulq_f32(wq1, q1);
            sl2_0 = vfmaq_f32(sl2_0, wq2, q2);
            sl2_1 = vfmaq_f32(sl2_1, wq3, q3);
            sl2_0 = vfmaq_f32(sl2_0, wq4, q4);
            sl2_1 = vfmaq_f32(sl2_1, wq5, q5);
            sl2_0 = vfmaq_f32(sl2_0, wq6, q6);
            sl2_1 = vfmaq_f32(sl2_1, wq7, q7);
            let sum_l2 = vaddvq_f32(vaddq_f32(sl2_0, sl2_1));

            let mut sxl_0 = vmulq_f32(wx0, q0);
            let mut sxl_1 = vmulq_f32(wx1, q1);
            sxl_0 = vfmaq_f32(sxl_0, wx2, q2);
            sxl_1 = vfmaq_f32(sxl_1, wx3, q3);
            sxl_0 = vfmaq_f32(sxl_0, wx4, q4);
            sxl_1 = vfmaq_f32(sxl_1, wx5, q5);
            sxl_0 = vfmaq_f32(sxl_0, wx6, q6);
            sxl_1 = vfmaq_f32(sxl_1, wx7, q7);
            let sum_xl = vaddvq_f32(vaddq_f32(sxl_0, sxl_1));

            let d = sum_w * sum_l2 - sum_l * sum_l;
            if d > 0.0 {
                let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
                let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
                if this_min > 0.0 {
                    this_min = 0.0;
                    this_scale = if sum_l2 > 0.0 { sum_xl / sum_l2 } else { 0.0 };
                }
                if this_scale < 0.0 {
                    this_scale = 0.0;
                }
                let vts = vdupq_n_f32(this_scale);
                let vtm = vdupq_n_f32(this_min);
                let mut e0 = vdupq_n_f32(0.0);
                let mut e1 = vdupq_n_f32(0.0);
                macro_rules! eval_cand_err {
                    ($q:expr, $x:expr, $w:expr, $acc:expr) => {{
                        let diff = vsubq_f32(vfmaq_f32(vtm, vts, $q), $x);
                        $acc = vfmaq_f32($acc, $w, vmulq_f32(diff, diff));
                    }};
                }
                eval_cand_err!(q0, x0, w0, e0);
                eval_cand_err!(q1, x1, w1, e1);
                eval_cand_err!(q2, x2, w2, e0);
                eval_cand_err!(q3, x3, w3, e1);
                eval_cand_err!(q4, x4, w4, e0);
                eval_cand_err!(q5, x5, w5, e1);
                eval_cand_err!(q6, x6, w6, e0);
                eval_cand_err!(q7, x7, w7, e1);
                let mad = vaddvq_f32(vaddq_f32(e0, e1));
                if mad < best_err {
                    best_err = mad;
                    scale = this_scale;
                    min = this_min;
                    range = max - min;
                    if range <= 0.0 {
                        break;
                    }
                    vmin = vdupq_n_f32(min);
                    dx0 = vsubq_f32(x0, vmin);
                    dx1 = vsubq_f32(x1, vmin);
                    dx2 = vsubq_f32(x2, vmin);
                    dx3 = vsubq_f32(x3, vmin);
                    dx4 = vsubq_f32(x4, vmin);
                    dx5 = vsubq_f32(x5, vmin);
                    dx6 = vsubq_f32(x6, vmin);
                    dx7 = vsubq_f32(x7, vmin);
                }
            }
        }
        (scale.max(0.0), (-min).max(0.0))
    }
}

/// Fit the eight 32-element sub-blocks of Q4_K (`nmax = 15`) or Q5_K (`nmax = 31`)
/// using register-resident NEON scale search and NEON final quantization.
fn fit_k_block_45_neon(
    x: &[f32; QK_K],
    qw: Option<&[f32]>,
    nmax: i32,
) -> ([u8; QK_K], u16, u16, [u8; 12]) {
    let mut scales = [0.0f32; 8];
    let mut mins = [0.0f32; 8];
    let mut ls = [0u8; 8];
    let mut lm = [0u8; 8];
    let mut packed = [0u8; 12];

    let x_chunks = x.as_chunks::<32>().0;
    let (d_h, dmin_h);
    if let Some(qw) = qw {
        let sigma2 = 2.0 * x.iter().map(|v| v * v).sum::<f32>() / QK_K as f32;
        let mut sw = [0.0f32; 8];
        for j in 0..8 {
            let mut weights = [0.0f32; 32];
            let mut w_sum = 0.0f32;
            let qws = &qw[32 * j..32 * j + 32];
            for i in 0..32 {
                let v = x_chunks[j][i];
                let w = qws[i] * (sigma2 + v * v).sqrt();
                weights[i] = w;
                w_sum += w;
            }
            sw[j] = w_sum;
            // SAFETY: `&x_chunks[j]` and `&weights` are `[f32; 32]`.
            (scales[j], mins[j]) =
                unsafe { make_qkx2_quants_32_neon(nmax, &x_chunks[j], &weights, -0.9, 0.05, 36) };
        }
        let d_block = crate::k_quant_quantize::make_qp_quants(63, &scales, &mut ls, &sw);
        let m_block = crate::k_quant_quantize::make_qp_quants(63, &mins, &mut lm, &sw);
        d_h = half::f16::from_f32(d_block).to_bits();
        dmin_h = half::f16::from_f32(m_block).to_bits();
    } else {
        let (rmin, nstep) = if nmax == 15 { (-1.0, 20) } else { (-0.5, 15) };
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for j in 0..8 {
            let xs = &x_chunks[j];
            let mut sum_sq = 0.0f32;
            for &v in xs {
                sum_sq += v * v;
            }
            let av_x = (sum_sq / 32.0).sqrt();
            let mut weights = [0.0f32; 32];
            for i in 0..32 {
                weights[i] = av_x + xs[i].abs();
            }
            // SAFETY: `xs` and `&weights` are `[f32; 32]`.
            (scales[j], mins[j]) =
                unsafe { make_qkx2_quants_32_neon(nmax, xs, &weights, rmin, 0.1, nstep) };
            max_scale = max_scale.max(scales[j]);
            max_min = max_min.max(mins[j]);
        }
        let inv_scale = if max_scale > 0.0 {
            63.0 / max_scale
        } else {
            0.0
        };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        for j in 0..8 {
            ls[j] = (inv_scale * scales[j]).round_ties_even().clamp(0.0, 63.0) as u8;
            lm[j] = (inv_min * mins[j]).round_ties_even().clamp(0.0, 63.0) as u8;
        }
        d_h = half::f16::from_f32(max_scale / 63.0).to_bits();
        dmin_h = half::f16::from_f32(max_min / 63.0).to_bits();
    }

    for j in 0..8 {
        let s = ls[j] & 0x3f;
        let m = lm[j] & 0x3f;
        if j < 4 {
            packed[j] = s;
            packed[j + 4] = m;
        } else {
            packed[j + 4] = (s & 0x0f) | ((m & 0x0f) << 4);
            packed[j - 4] |= (s >> 4) << 6;
            packed[j] |= (m >> 4) << 6;
        }
    }

    let mut l = [0u8; QK_K];
    let d = half::f16::from_bits(d_h).to_f32();
    let dmin = half::f16::from_bits(dmin_h).to_f32();

    // SAFETY: Each sub-block reads 32 f32s from `x[32*j..32*j+32]` and writes 32 u8s to `l`.
    unsafe {
        let v_zero = vdupq_n_s32(0);
        let v_nmax = vdupq_n_s32(nmax);
        for j in 0..8 {
            let (sc, m) = get_scale_min_k4(j, &packed);
            let dl = d * f32::from(sc);
            if dl == 0.0 {
                continue;
            }
            let dm = dmin * f32::from(m);
            let inv_dl = 1.0 / dl;
            let vdm = vdupq_n_f32(dm);
            let vidl = vdupq_n_f32(inv_dl);
            let xp = x.as_ptr().add(32 * j);
            let lp = l.as_mut_ptr().add(32 * j);
            let q0 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vaddq_f32(vld1q_f32(xp), vdm), vidl)),
                    v_zero,
                ),
                v_nmax,
            );
            let q1 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vaddq_f32(vld1q_f32(xp.add(4)), vdm), vidl)),
                    v_zero,
                ),
                v_nmax,
            );
            let q2 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vaddq_f32(vld1q_f32(xp.add(8)), vdm), vidl)),
                    v_zero,
                ),
                v_nmax,
            );
            let q3 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vaddq_f32(vld1q_f32(xp.add(12)), vdm), vidl)),
                    v_zero,
                ),
                v_nmax,
            );
            let q4 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vaddq_f32(vld1q_f32(xp.add(16)), vdm), vidl)),
                    v_zero,
                ),
                v_nmax,
            );
            let q5 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vaddq_f32(vld1q_f32(xp.add(20)), vdm), vidl)),
                    v_zero,
                ),
                v_nmax,
            );
            let q6 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vaddq_f32(vld1q_f32(xp.add(24)), vdm), vidl)),
                    v_zero,
                ),
                v_nmax,
            );
            let q7 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vaddq_f32(vld1q_f32(xp.add(28)), vdm), vidl)),
                    v_zero,
                ),
                v_nmax,
            );
            vst1q_u8(lp, pack_s32x16_to_u8(q0, q1, q2, q3));
            vst1q_u8(lp.add(16), pack_s32x16_to_u8(q4, q5, q6, q7));
        }
    }

    (l, d_h, dmin_h, packed)
}

/// Q4_K NEON-accelerated block quantizer.
pub(crate) fn quantize_q4_k(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    for (b, (xb, ob)) in x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<144>().0.iter_mut())
        .enumerate()
    {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let (l, d, dmin, packed) = fit_k_block_45_neon(xb, qwb, 15);
        ob[0..2].copy_from_slice(&d.to_le_bytes());
        ob[2..4].copy_from_slice(&dmin.to_le_bytes());
        ob[4..16].copy_from_slice(&packed);
        // SAFETY: `l` has 256 bytes; `ob[16..144]` has 128 bytes (4 × 32 bytes).
        unsafe {
            let lp = l.as_ptr();
            let op = ob.as_mut_ptr().add(16);
            for j in 0..4 {
                let lo0 = vld1q_u8(lp.add(64 * j));
                let hi0 = vld1q_u8(lp.add(64 * j + 32));
                let lo1 = vld1q_u8(lp.add(64 * j + 16));
                let hi1 = vld1q_u8(lp.add(64 * j + 48));
                vst1q_u8(op.add(32 * j), vorrq_u8(lo0, vshlq_n_u8(hi0, 4)));
                vst1q_u8(op.add(32 * j + 16), vorrq_u8(lo1, vshlq_n_u8(hi1, 4)));
            }
        }
    }
}

/// Q5_K NEON-accelerated block quantizer.
pub(crate) fn quantize_q5_k(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    for (b, (xb, ob)) in x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<176>().0.iter_mut())
        .enumerate()
    {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let (l, d, dmin, packed) = fit_k_block_45_neon(xb, qwb, 31);
        ob[0..2].copy_from_slice(&d.to_le_bytes());
        ob[2..4].copy_from_slice(&dmin.to_le_bytes());
        ob[4..16].copy_from_slice(&packed);
        ob[16..48].fill(0);
        let (mut m1, mut m2) = (1u8, 2u8);
        for n in 0..4 {
            for j in 0..32 {
                let mut l1 = l[64 * n + j];
                if l1 > 15 {
                    l1 -= 16;
                    ob[16 + j] |= m1;
                }
                let mut l2 = l[64 * n + j + 32];
                if l2 > 15 {
                    l2 -= 16;
                    ob[16 + j] |= m2;
                }
                ob[48 + 32 * n + j] = l1 | (l2 << 4);
            }
            m1 <<= 2;
            m2 <<= 2;
        }
    }
}

/// Register-resident NEON 16-element symmetric scale search for Q6_K (`nmax = 32`).
#[inline]
unsafe fn make_qx_quants_16_neon(x: &[f32; 16], qw: Option<&[f32]>, l_out: &mut [i8; 16]) -> f32 {
    // SAFETY: `x` has 16 f32s; `qw` when `Some` has at least 16 f32s.
    unsafe {
        let xp = x.as_ptr();
        let x0 = vld1q_f32(xp);
        let x1 = vld1q_f32(xp.add(4));
        let x2 = vld1q_f32(xp.add(8));
        let x3 = vld1q_f32(xp.add(12));

        let (amax, max) = signed_amax_x16(x0, x1, x2, x3, x);
        if amax < crate::quantize::GROUP_MAX_EPS || !amax.is_finite() {
            l_out.fill(0);
            return 0.0;
        }

        let (w0, w1, w2, w3) = if let Some(qw) = qw {
            let wp = qw.as_ptr();
            (
                vld1q_f32(wp),
                vld1q_f32(wp.add(4)),
                vld1q_f32(wp.add(8)),
                vld1q_f32(wp.add(12)),
            )
        } else {
            (
                vmulq_f32(x0, x0),
                vmulq_f32(x1, x1),
                vmulq_f32(x2, x2),
                vmulq_f32(x3, x3),
            )
        };
        let wx0 = vmulq_f32(w0, x0);
        let wx1 = vmulq_f32(w1, x1);
        let wx2 = vmulq_f32(w2, x2);
        let wx3 = vmulq_f32(w3, x3);

        let v_lo = vdupq_n_s32(-32);
        let v_hi = vdupq_n_s32(31);
        let v_bias = vdupq_n_s32(32);

        let eval = |iscale: f32| -> (f32, f32, int32x4_t, int32x4_t, int32x4_t, int32x4_t) {
            let vis = vdupq_n_f32(iscale);
            let q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(x0, vis)), v_lo), v_hi);
            let q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(x1, vis)), v_lo), v_hi);
            let q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(x2, vis)), v_lo), v_hi);
            let q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(x3, vis)), v_lo), v_hi);
            let f0 = vcvtq_f32_s32(q0);
            let f1 = vcvtq_f32_s32(q1);
            let f2 = vcvtq_f32_s32(q2);
            let f3 = vcvtq_f32_s32(q3);

            let slx = vaddvq_f32(vaddq_f32(
                vfmaq_f32(vmulq_f32(wx0, f0), wx1, f1),
                vfmaq_f32(vmulq_f32(wx2, f2), wx3, f3),
            ));
            let sl2 = vaddvq_f32(vaddq_f32(
                vfmaq_f32(vmulq_f32(w0, vmulq_f32(f0, f0)), w1, vmulq_f32(f1, f1)),
                vfmaq_f32(vmulq_f32(w2, vmulq_f32(f2, f2)), w3, vmulq_f32(f3, f3)),
            ));
            (slx, sl2, q0, q1, q2, q3)
        };

        let (sumlx0, suml2_0, mut bq0, mut bq1, mut bq2, mut bq3) = eval(-32.0 / max);
        let mut scale = if suml2_0 != 0.0 {
            sumlx0 / suml2_0
        } else {
            0.0
        };
        let mut best = scale * sumlx0;

        for is in -9..=9 {
            if is == 0 {
                continue;
            }
            let iscale = -(32.0 + 0.1 * is as f32) / max;
            let (slx, sl2, q0, q1, q2, q3) = eval(iscale);
            if sl2 > 0.0 && slx * slx > best * sl2 {
                bq0 = q0;
                bq1 = q1;
                bq2 = q2;
                bq3 = q3;
                scale = slx / sl2;
                best = scale * slx;
            }
        }

        let packed = pack_s32x16_to_s8(
            vaddq_s32(bq0, v_bias),
            vaddq_s32(bq1, v_bias),
            vaddq_s32(bq2, v_bias),
            vaddq_s32(bq3, v_bias),
        );
        vst1q_s8(l_out.as_mut_ptr(), packed);
        scale
    }
}

/// Q6_K NEON-accelerated block quantizer.
pub(crate) fn quantize_q6_k(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    // SAFETY: `xb` is `[f32; 256]`, `ob` is `[u8; 210]`.
    unsafe {
        let v_lo = vdupq_n_s32(-32);
        let v_hi = vdupq_n_s32(31);
        let v_bias = vdupq_n_s32(32);

        for (b, (xb, ob)) in x
            .as_chunks::<QK_K>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<210>().0.iter_mut())
            .enumerate()
        {
            let mut l = [0i8; QK_K];
            let mut scales = [0.0f32; 16];
            let mut max_scale = 0.0f32;
            let mut max_abs_scale = 0.0f32;

            let x_subs = xb.as_chunks::<16>().0;
            let l_subs = l.as_chunks_mut::<16>().0;
            for ib in 0..16 {
                let qwb = qw.map(|w| &w[QK_K * b + 16 * ib..QK_K * b + 16 * ib + 16]);
                let scale = make_qx_quants_16_neon(&x_subs[ib], qwb, &mut l_subs[ib]);
                scales[ib] = scale;
                if scale.abs() > max_abs_scale {
                    max_abs_scale = scale.abs();
                    max_scale = scale;
                }
            }
            if max_abs_scale < crate::quantize::GROUP_MAX_EPS {
                ob.fill(0);
                continue;
            }
            let iscale = -128.0 / max_scale;
            let d_h = half::f16::from_f32(1.0 / iscale);
            ob[208..210].copy_from_slice(&d_h.to_le_bytes());
            let d = d_h.to_f32();
            for ib in 0..16 {
                ob[192 + ib] =
                    (iscale * scales[ib]).round_ties_even().clamp(-128.0, 127.0) as i8 as u8;
            }
            for j in 0..16 {
                let dl = d * f32::from(ob[192 + j] as i8);
                if dl == 0.0 {
                    continue;
                }
                let vidl = vdupq_n_f32(1.0 / dl);
                let xp = xb.as_ptr().add(16 * j);
                let q0 = vaddq_s32(
                    vminq_s32(
                        vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp), vidl)), v_lo),
                        v_hi,
                    ),
                    v_bias,
                );
                let q1 = vaddq_s32(
                    vminq_s32(
                        vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(4)), vidl)), v_lo),
                        v_hi,
                    ),
                    v_bias,
                );
                let q2 = vaddq_s32(
                    vminq_s32(
                        vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(8)), vidl)), v_lo),
                        v_hi,
                    ),
                    v_bias,
                );
                let q3 = vaddq_s32(
                    vminq_s32(
                        vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(12)), vidl)), v_lo),
                        v_hi,
                    ),
                    v_bias,
                );
                vst1q_s8(
                    l.as_mut_ptr().add(16 * j),
                    pack_s32x16_to_s8(q0, q1, q2, q3),
                );
            }
            for half in 0..2 {
                for i in 0..32 {
                    let at = 128 * half + i;
                    let q1 = (l[at] & 0xF) as u8;
                    let q2 = (l[at + 32] & 0xF) as u8;
                    let q3 = (l[at + 64] & 0xF) as u8;
                    let q4 = (l[at + 96] & 0xF) as u8;
                    ob[64 * half + i] = q1 | (q3 << 4);
                    ob[64 * half + i + 32] = q2 | (q4 << 4);
                    ob[128 + 32 * half + i] = ((l[at] >> 4) as u8)
                        | (((l[at + 32] >> 4) as u8) << 2)
                        | (((l[at + 64] >> 4) as u8) << 4)
                        | (((l[at + 96] >> 4) as u8) << 6);
                }
            }
        }
    }
}

/// Exact midpoints between consecutive entries of `KVALUES_IQ4NL`.
/// `best_index_int8(KVALUES_IQ4NL, x) == count(m in 0..15 where x >= IQ4NL_MIDPOINTS[m])`.
const IQ4NL_MIDPOINTS: [f32; 15] = [
    -115.5, -93.5, -74.0, -56.5, -41.5, -28.5, -16.5, -4.5, 6.5, 18.0, 30.5, 44.5, 60.5, 79.0,
    101.0,
];

/// Branchless 4-wide NEON nearest-index lookup into `KVALUES_IQ4NL` (`0..=15`),
/// bit-exact with `best_index_int8(&KVALUES_IQ4NL, x)`.
#[inline(always)]
unsafe fn iq4nl_index_x4(v: float32x4_t) -> int32x4_t {
    // SAFETY: baseline AArch64 NEON register compares and subtracts.
    unsafe {
        let mut idx = vdupq_n_s32(0);
        for &mid in &IQ4NL_MIDPOINTS {
            let cmp = vreinterpretq_s32_u32(core::arch::aarch64::vcgeq_f32(v, vdupq_n_f32(mid)));
            idx = vsubq_s32(idx, cmp);
        }
        idx
    }
}

/// Quantize a 32-element (IQ4_NL) or 256-element (IQ4_XS) block using branchless
/// NEON nearest-table lookup and register-resident scale trials.
fn quantize_iq4_block_neon(
    sb: usize,
    x: &[f32],
    qw: Option<&[f32]>,
    q4: &mut [u8],
) -> (half::f16, u16, [u8; 4]) {
    let mut scales_h = 0u16;
    let mut scales_l = [0u8; 4];
    let sigma2 = 2.0 * x.iter().map(|v| v * v).sum::<f32>() / sb as f32;
    let nb = sb / 32;
    let mut l = [0u8; QK_K];
    let mut scales = [0.0f32; QK_K / 32];
    let mut max_scale = 0.0f32;
    let mut amax_scale = 0.0f32;
    let v0 = f32::from(KVALUES_IQ4NL[0]);

    // SAFETY: `x` has `sb = nb * 32` floats, `KVALUES_IQ4NL` has 16 entries, `q4` has `sb / 2` bytes.
    unsafe {
        let lut_s8 = vld1q_s8(KVALUES_IQ4NL.as_ptr());

        for ib in 0..nb {
            let xb = &x[ib * 32..(ib + 1) * 32];
            let mut weights = [0.0f32; 32];
            match qw {
                Some(qw) => {
                    let qws = &qw[ib * 32..(ib + 1) * 32];
                    for j in 0..32 {
                        weights[j] = qws[j] * (sigma2 + xb[j] * xb[j]).sqrt();
                    }
                }
                None => {
                    for j in 0..32 {
                        weights[j] = xb[j] * xb[j];
                    }
                }
            }

            let xp = xb.as_ptr();
            let wp = weights.as_ptr();
            let x0 = vld1q_f32(xp);
            let x1 = vld1q_f32(xp.add(4));
            let x2 = vld1q_f32(xp.add(8));
            let x3 = vld1q_f32(xp.add(12));
            let x4 = vld1q_f32(xp.add(16));
            let x5 = vld1q_f32(xp.add(20));
            let x6 = vld1q_f32(xp.add(24));
            let x7 = vld1q_f32(xp.add(28));

            let (amax, max) = signed_amax_x32(x0, x1, x2, x3, x4, x5, x6, x7, xb);
            if amax < crate::quantize::GROUP_MAX_EPS || !amax.is_finite() {
                scales[ib] = 0.0;
                continue;
            }

            let w0 = vld1q_f32(wp);
            let w1 = vld1q_f32(wp.add(4));
            let w2 = vld1q_f32(wp.add(8));
            let w3 = vld1q_f32(wp.add(12));
            let w4 = vld1q_f32(wp.add(16));
            let w5 = vld1q_f32(wp.add(20));
            let w6 = vld1q_f32(wp.add(24));
            let w7 = vld1q_f32(wp.add(28));

            let wx0 = vmulq_f32(w0, x0);
            let wx1 = vmulq_f32(w1, x1);
            let wx2 = vmulq_f32(w2, x2);
            let wx3 = vmulq_f32(w3, x3);
            let wx4 = vmulq_f32(w4, x4);
            let wx5 = vmulq_f32(w5, x5);
            let wx6 = vmulq_f32(w6, x6);
            let wx7 = vmulq_f32(w7, x7);

            let eval_id = |id: f32| -> (f32, f32) {
                let vid = vdupq_n_f32(id);
                let idx_lo = pack_s32x16_to_u8(
                    iq4nl_index_x4(vmulq_f32(x0, vid)),
                    iq4nl_index_x4(vmulq_f32(x1, vid)),
                    iq4nl_index_x4(vmulq_f32(x2, vid)),
                    iq4nl_index_x4(vmulq_f32(x3, vid)),
                );
                let idx_hi = pack_s32x16_to_u8(
                    iq4nl_index_x4(vmulq_f32(x4, vid)),
                    iq4nl_index_x4(vmulq_f32(x5, vid)),
                    iq4nl_index_x4(vmulq_f32(x6, vid)),
                    iq4nl_index_x4(vmulq_f32(x7, vid)),
                );
                let q_lo = vqtbl1q_s8(lut_s8, idx_lo);
                let q_hi = vqtbl1q_s8(lut_s8, idx_hi);

                let lo16a = vmovl_s8(vget_low_s8(q_lo));
                let lo16b = vmovl_s8(vget_high_s8(q_lo));
                let hi16a = vmovl_s8(vget_low_s8(q_hi));
                let hi16b = vmovl_s8(vget_high_s8(q_hi));

                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16a)));
                let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16a)));
                let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16b)));
                let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16b)));
                let f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16a)));
                let f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16a)));
                let f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16b)));
                let f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16b)));

                let mut sqx0 = vmulq_f32(wx0, f0);
                let mut sqx1 = vmulq_f32(wx1, f1);
                sqx0 = vfmaq_f32(sqx0, wx2, f2);
                sqx1 = vfmaq_f32(sqx1, wx3, f3);
                sqx0 = vfmaq_f32(sqx0, wx4, f4);
                sqx1 = vfmaq_f32(sqx1, wx5, f5);
                sqx0 = vfmaq_f32(sqx0, wx6, f6);
                sqx1 = vfmaq_f32(sqx1, wx7, f7);
                let sumqx = vaddvq_f32(vaddq_f32(sqx0, sqx1));

                let mut sq2_0 = vmulq_f32(w0, vmulq_f32(f0, f0));
                let mut sq2_1 = vmulq_f32(w1, vmulq_f32(f1, f1));
                sq2_0 = vfmaq_f32(sq2_0, w2, vmulq_f32(f2, f2));
                sq2_1 = vfmaq_f32(sq2_1, w3, vmulq_f32(f3, f3));
                sq2_0 = vfmaq_f32(sq2_0, w4, vmulq_f32(f4, f4));
                sq2_1 = vfmaq_f32(sq2_1, w5, vmulq_f32(f5, f5));
                sq2_0 = vfmaq_f32(sq2_0, w6, vmulq_f32(f6, f6));
                sq2_1 = vfmaq_f32(sq2_1, w7, vmulq_f32(f7, f7));
                let sumq2 = vaddvq_f32(vaddq_f32(sq2_0, sq2_1));
                (sumqx, sumq2)
            };

            let (sqx0, sq2_0) = eval_id(-v0 / max);
            let mut d = if sq2_0 > 0.0 { sqx0 / sq2_0 } else { 0.0 };
            let mut best = d * sqx0;

            for itry in -7..=7 {
                let id = (itry as f32 + v0) / max;
                let (sumqx, sumq2) = eval_id(id);
                if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
                    d = sumqx / sumq2;
                    best = d * sumqx;
                }
            }
            scales[ib] = d;
            if d.abs() > amax_scale {
                amax_scale = d.abs();
                max_scale = d;
            }
        }

        let assign_sub = |xp: *const f32, idl: f32, dst: *mut u8| {
            let vid = vdupq_n_f32(idl);
            let lo = pack_s32x16_to_u8(
                iq4nl_index_x4(vmulq_f32(vld1q_f32(xp), vid)),
                iq4nl_index_x4(vmulq_f32(vld1q_f32(xp.add(4)), vid)),
                iq4nl_index_x4(vmulq_f32(vld1q_f32(xp.add(8)), vid)),
                iq4nl_index_x4(vmulq_f32(vld1q_f32(xp.add(12)), vid)),
            );
            let hi = pack_s32x16_to_u8(
                iq4nl_index_x4(vmulq_f32(vld1q_f32(xp.add(16)), vid)),
                iq4nl_index_x4(vmulq_f32(vld1q_f32(xp.add(20)), vid)),
                iq4nl_index_x4(vmulq_f32(vld1q_f32(xp.add(24)), vid)),
                iq4nl_index_x4(vmulq_f32(vld1q_f32(xp.add(28)), vid)),
            );
            vst1q_u8(dst, lo);
            vst1q_u8(dst.add(16), hi);
        };

        let dh;
        if nb > 1 {
            let d = -max_scale / 32.0;
            dh = d;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            for ib in 0..nb {
                let q = (id * scales[ib]).round_ties_even().clamp(-32.0, 31.0) as i32;
                let dl = d * q as f32;
                let idl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
                assign_sub(x.as_ptr().add(ib * 32), idl, l.as_mut_ptr().add(ib * 32));
                let biased = (q + 32) as u8;
                if ib % 2 == 0 {
                    scales_l[ib / 2] = biased & 0xf;
                } else {
                    scales_l[ib / 2] |= (biased & 0xf) << 4;
                }
                scales_h |= u16::from(biased >> 4) << (2 * (ib % 8));
            }
        } else {
            dh = scales[0];
            let id = if scales[0] != 0.0 {
                1.0 / scales[0]
            } else {
                0.0
            };
            assign_sub(x.as_ptr(), id, l.as_mut_ptr());
        }

        let lp = l.as_ptr();
        let qp = q4.as_mut_ptr();
        for i in 0..nb {
            let lo = vld1q_u8(lp.add(32 * i));
            let hi = vld1q_u8(lp.add(32 * i + 16));
            vst1q_u8(qp.add(16 * i), vorrq_u8(lo, vshlq_n_u8(hi, 4)));
        }
        (half::f16::from_f32(dh), scales_h, scales_l)
    }
}

/// IQ4_NL NEON-accelerated block quantizer.
pub(crate) fn quantize_iq4_nl(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    for (b, (xb, ob)) in x
        .as_chunks::<32>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<18>().0.iter_mut())
        .enumerate()
    {
        let qwb = qw.map(|w| &w[32 * b..32 * b + 32]);
        let (d, _, _) = quantize_iq4_block_neon(32, xb, qwb, &mut ob[2..]);
        ob[0..2].copy_from_slice(&d.to_le_bytes());
    }
}

/// IQ4_XS NEON-accelerated block quantizer.
pub(crate) fn quantize_iq4_xs(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    for (b, (xb, ob)) in x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<136>().0.iter_mut())
        .enumerate()
    {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let (d, scales_h, scales_l) = quantize_iq4_block_neon(QK_K, xb, qwb, &mut ob[8..]);
        ob[0..2].copy_from_slice(&d.to_le_bytes());
        ob[2..4].copy_from_slice(&scales_h.to_le_bytes());
        ob[4..8].copy_from_slice(&scales_l);
    }
}

// =============================================================================
// 4-Accumulator ARM64 SDOT / FMLA Quantized Dot Products
// =============================================================================

/// Hardware ARMv8.2-A `sdot` (`int8x16_t × int8x16_t -> int32x4_t` accumulate).
/// Uses inline asm so the crate stays 100% MSRV 1.95.0 compatible (without
/// requiring `std::arch::aarch64::vdotq_s32`, stabilized in 1.98.0).
#[inline(always)]
#[target_feature(enable = "dotprod")]
unsafe fn sdot_s32(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: Caller has verified runtime `dotprod` support and holds `#[target_feature(enable = "dotprod")]`.
    unsafe {
        core::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// Signed 8-bit 16-lane dot-product accumulate helper (fallback when `+dotprod`
/// is unavailable; on Apple M1–M5 the `#[target_feature(enable = "dotprod")]`
/// `sdot` path runs directly).
#[inline(always)]
unsafe fn dot_s8x16_fallback(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: baseline AArch64 NEON intrinsics.
    unsafe {
        let p_lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
        let p_hi = vmlal_s8(p_lo, vget_high_s8(a), vget_high_s8(b));
        vpadalq_s16(acc, p_hi)
    }
}

/// 4-accumulator unrolled FP32 dot product (`FMLA`, 16 elements per iteration).
///
/// # Panics
/// Panics if `a.len() != b.len()`.
pub fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot product inputs must match in length");
    let n = a.len();
    let mut i = 0usize;
    let mut total = unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);

        while i + 16 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            s2 = vfmaq_f32(s2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
            s3 = vfmaq_f32(s3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
            i += 16;
        }
        while i + 4 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            i += 4;
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
    };
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q8_0_q8_0_sdot(a_blocks: &[[u8; 34]], b_blocks: &[[u8; 34]]) -> f32 {
    let nb = a_blocks.len();
    let mut ib = 0usize;
    let zero_i = vdupq_n_s32(0);
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;

    // 4-block unrolled SDOT loop: saturates all 4 Apple Silicon NEON pipes.
    while ib + 4 <= nb {
        // SAFETY: `ib + 3 < nb`; each block has 32 signed bytes at offset 2..34.
        unsafe {
            let a0 = &a_blocks[ib];
            let a1 = &a_blocks[ib + 1];
            let a2 = &a_blocks[ib + 2];
            let a3 = &a_blocks[ib + 3];
            let b0 = &b_blocks[ib];
            let b1 = &b_blocks[ib + 1];
            let b2 = &b_blocks[ib + 2];
            let b3 = &b_blocks[ib + 3];

            let p0 = sdot_s32(
                sdot_s32(
                    zero_i,
                    vld1q_s8(a0.as_ptr().add(2).cast::<i8>()),
                    vld1q_s8(b0.as_ptr().add(2).cast::<i8>()),
                ),
                vld1q_s8(a0.as_ptr().add(18).cast::<i8>()),
                vld1q_s8(b0.as_ptr().add(18).cast::<i8>()),
            );
            let p1 = sdot_s32(
                sdot_s32(
                    zero_i,
                    vld1q_s8(a1.as_ptr().add(2).cast::<i8>()),
                    vld1q_s8(b1.as_ptr().add(2).cast::<i8>()),
                ),
                vld1q_s8(a1.as_ptr().add(18).cast::<i8>()),
                vld1q_s8(b1.as_ptr().add(18).cast::<i8>()),
            );
            let p2 = sdot_s32(
                sdot_s32(
                    zero_i,
                    vld1q_s8(a2.as_ptr().add(2).cast::<i8>()),
                    vld1q_s8(b2.as_ptr().add(2).cast::<i8>()),
                ),
                vld1q_s8(a2.as_ptr().add(18).cast::<i8>()),
                vld1q_s8(b2.as_ptr().add(18).cast::<i8>()),
            );
            let p3 = sdot_s32(
                sdot_s32(
                    zero_i,
                    vld1q_s8(a3.as_ptr().add(2).cast::<i8>()),
                    vld1q_s8(b3.as_ptr().add(2).cast::<i8>()),
                ),
                vld1q_s8(a3.as_ptr().add(18).cast::<i8>()),
                vld1q_s8(b3.as_ptr().add(18).cast::<i8>()),
            );

            sum0 += (vaddvq_s32(p0) as f32) * (read_f16(a0, 0) * read_f16(b0, 0));
            sum1 += (vaddvq_s32(p1) as f32) * (read_f16(a1, 0) * read_f16(b1, 0));
            sum2 += (vaddvq_s32(p2) as f32) * (read_f16(a2, 0) * read_f16(b2, 0));
            sum3 += (vaddvq_s32(p3) as f32) * (read_f16(a3, 0) * read_f16(b3, 0));
        }
        ib += 4;
    }

    let mut total = (sum0 + sum1) + (sum2 + sum3);
    while ib < nb {
        // SAFETY: `ib < nb`.
        unsafe {
            let a = &a_blocks[ib];
            let b = &b_blocks[ib];
            let p = sdot_s32(
                sdot_s32(
                    zero_i,
                    vld1q_s8(a.as_ptr().add(2).cast::<i8>()),
                    vld1q_s8(b.as_ptr().add(2).cast::<i8>()),
                ),
                vld1q_s8(a.as_ptr().add(18).cast::<i8>()),
                vld1q_s8(b.as_ptr().add(18).cast::<i8>()),
            );
            total += (vaddvq_s32(p) as f32) * (read_f16(a, 0) * read_f16(b, 0));
        }
        ib += 1;
    }
    total
}

/// 4-accumulator `SDOT` dot product of `Q8_0 × Q8_0` raw GGUF block buffers.
///
/// # Panics
/// Panics if `a` and `b` have different lengths or are not multiples of 34 bytes.
pub fn vec_dot_q8_0_q8_0(a: &[u8], b: &[u8]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "Q8_0 buffers must have identical byte length"
    );
    assert_eq!(
        a.len() % 34,
        0,
        "Q8_0 buffer length must be a multiple of 34 bytes"
    );
    let a_blocks = a.as_chunks::<34>().0;
    let b_blocks = b.as_chunks::<34>().0;

    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: runtime feature check confirmed ARMv8.2-A `dotprod` support.
        return unsafe { vec_dot_q8_0_q8_0_sdot(a_blocks, b_blocks) };
    }

    let mut total = 0.0f32;
    // SAFETY: baseline AArch64 NEON fallback.
    unsafe {
        let zero_i = vdupq_n_s32(0);
        for (ab, bb) in a_blocks.iter().zip(b_blocks.iter()) {
            let p = dot_s8x16_fallback(
                dot_s8x16_fallback(
                    zero_i,
                    vld1q_s8(ab.as_ptr().add(2).cast::<i8>()),
                    vld1q_s8(bb.as_ptr().add(2).cast::<i8>()),
                ),
                vld1q_s8(ab.as_ptr().add(18).cast::<i8>()),
                vld1q_s8(bb.as_ptr().add(18).cast::<i8>()),
            );
            total += (vaddvq_s32(p) as f32) * (read_f16(ab, 0) * read_f16(bb, 0));
        }
    }
    total
}

#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q4_0_q8_0_sdot(a_blocks: &[[u8; 18]], b_blocks: &[[u8; 34]]) -> f32 {
    let nb = a_blocks.len();
    let mut ib = 0usize;
    let zero_i = vdupq_n_s32(0);
    let m4b = vdupq_n_u8(0x0f);
    let s8b = vdupq_n_s8(8);
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;

    while ib + 4 <= nb {
        // SAFETY: `ib + 3 < nb`; `a` blocks hold 16 nibble bytes at `[2..18]`, `b` blocks hold 32 i8s at `[2..34]`.
        unsafe {
            macro_rules! block_sdot {
                ($idx:expr) => {{
                    let a = &a_blocks[$idx];
                    let b = &b_blocks[$idx];
                    let q4 = vld1q_u8(a.as_ptr().add(2));
                    let al = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, m4b)), s8b);
                    let ah = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), s8b);
                    let bl = vld1q_s8(b.as_ptr().add(2).cast::<i8>());
                    let bh = vld1q_s8(b.as_ptr().add(18).cast::<i8>());
                    let p = sdot_s32(sdot_s32(zero_i, al, bl), ah, bh);
                    (vaddvq_s32(p) as f32) * (read_f16(a, 0) * read_f16(b, 0))
                }};
            }
            sum0 += block_sdot!(ib);
            sum1 += block_sdot!(ib + 1);
            sum2 += block_sdot!(ib + 2);
            sum3 += block_sdot!(ib + 3);
        }
        ib += 4;
    }

    let mut total = (sum0 + sum1) + (sum2 + sum3);
    while ib < nb {
        // SAFETY: `ib < nb`.
        unsafe {
            let a = &a_blocks[ib];
            let b = &b_blocks[ib];
            let q4 = vld1q_u8(a.as_ptr().add(2));
            let al = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, m4b)), s8b);
            let ah = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), s8b);
            let bl = vld1q_s8(b.as_ptr().add(2).cast::<i8>());
            let bh = vld1q_s8(b.as_ptr().add(18).cast::<i8>());
            let p = sdot_s32(sdot_s32(zero_i, al, bl), ah, bh);
            total += (vaddvq_s32(p) as f32) * (read_f16(a, 0) * read_f16(b, 0));
        }
        ib += 1;
    }
    total
}

/// 4-accumulator `SDOT` dot product of `Q4_0 × Q8_0` raw GGUF block buffers.
///
/// # Panics
/// Panics if block counts disagree or buffer lengths are not whole blocks.
pub fn vec_dot_q4_0_q8_0(q4_bytes: &[u8], q8_bytes: &[u8]) -> f32 {
    assert_eq!(
        q4_bytes.len() % 18,
        0,
        "Q4_0 buffer must be a multiple of 18 bytes"
    );
    assert_eq!(
        q8_bytes.len() % 34,
        0,
        "Q8_0 buffer must be a multiple of 34 bytes"
    );
    let a_blocks = q4_bytes.as_chunks::<18>().0;
    let b_blocks = q8_bytes.as_chunks::<34>().0;
    assert_eq!(
        a_blocks.len(),
        b_blocks.len(),
        "Q4_0 and Q8_0 block counts must match"
    );

    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: runtime feature check confirmed ARMv8.2-A `dotprod` support.
        return unsafe { vec_dot_q4_0_q8_0_sdot(a_blocks, b_blocks) };
    }

    let mut total = 0.0f32;
    // SAFETY: baseline AArch64 NEON fallback.
    unsafe {
        let zero_i = vdupq_n_s32(0);
        let m4b = vdupq_n_u8(0x0f);
        let s8b = vdupq_n_s8(8);
        for (a, b) in a_blocks.iter().zip(b_blocks.iter()) {
            let q4 = vld1q_u8(a.as_ptr().add(2));
            let al = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, m4b)), s8b);
            let ah = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), s8b);
            let bl = vld1q_s8(b.as_ptr().add(2).cast::<i8>());
            let bh = vld1q_s8(b.as_ptr().add(18).cast::<i8>());
            let p = dot_s8x16_fallback(dot_s8x16_fallback(zero_i, al, bl), ah, bh);
            total += (vaddvq_s32(p) as f32) * (read_f16(a, 0) * read_f16(b, 0));
        }
    }
    total
}

#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q4_k_q8_k_sdot(a_blocks: &[[u8; 144]], b_blocks: &[[u8; 292]]) -> f32 {
    let m4b = vdupq_n_u8(0x0f);
    let zero_i = vdupq_n_s32(0);
    let mut sumf = 0.0f32;

    for (a, b) in a_blocks.iter().zip(b_blocks.iter()) {
        let d4 = read_f16(a, 0);
        let dmin4 = read_f16(a, 2);
        let d8 = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let scales = &a[4..16];

        let mut sum_min = 0i32;
        let mut sum_q = 0i32;

        // SAFETY: `a[16..144]` holds 4 × 32 nibble bytes; `b[4..260]` holds 256 i8s;
        // `b[260..292]` holds 16 little-endian i16 `bsums`.
        unsafe {
            let qa_base = a.as_ptr().add(16);
            let qb_base = b.as_ptr().add(4).cast::<i8>();

            for j in 0..4 {
                let (sc_lo, mn_lo) = get_scale_min_k4(2 * j, scales);
                let (sc_hi, mn_hi) = get_scale_min_k4(2 * j + 1, scales);

                let bs0 = i32::from(i16::from_le_bytes([b[260 + 8 * j], b[261 + 8 * j]]));
                let bs1 = i32::from(i16::from_le_bytes([b[262 + 8 * j], b[263 + 8 * j]]));
                let bs2 = i32::from(i16::from_le_bytes([b[264 + 8 * j], b[265 + 8 * j]]));
                let bs3 = i32::from(i16::from_le_bytes([b[266 + 8 * j], b[267 + 8 * j]]));
                sum_min += i32::from(mn_lo) * (bs0 + bs1) + i32::from(mn_hi) * (bs2 + bs3);

                let q4_0 = vld1q_u8(qa_base.add(32 * j));
                let q4_1 = vld1q_u8(qa_base.add(32 * j + 16));
                let q8_0 = vld1q_s8(qb_base.add(64 * j));
                let q8_1 = vld1q_s8(qb_base.add(64 * j + 16));
                let q8_2 = vld1q_s8(qb_base.add(64 * j + 32));
                let q8_3 = vld1q_s8(qb_base.add(64 * j + 48));

                // 4 independent SDOT accumulators per 64-element chunk.
                let p0 = sdot_s32(zero_i, vreinterpretq_s8_u8(vandq_u8(q4_0, m4b)), q8_0);
                let p1 = sdot_s32(zero_i, vreinterpretq_s8_u8(vandq_u8(q4_1, m4b)), q8_1);
                let p2 = sdot_s32(zero_i, vreinterpretq_s8_u8(vshrq_n_u8(q4_0, 4)), q8_2);
                let p3 = sdot_s32(zero_i, vreinterpretq_s8_u8(vshrq_n_u8(q4_1, 4)), q8_3);

                let dot_lo = vaddvq_s32(vaddq_s32(p0, p1));
                let dot_hi = vaddvq_s32(vaddq_s32(p2, p3));
                sum_q += i32::from(sc_lo) * dot_lo + i32::from(sc_hi) * dot_hi;
            }
        }
        sumf += d8 * (d4 * (sum_q as f32) - dmin4 * (sum_min as f32));
    }
    sumf
}

/// 4-accumulator `SDOT` dot product of `Q4_K × Q8_K` raw GGUF super-block buffers.
///
/// # Panics
/// Panics if block counts disagree or buffer lengths are not whole super-blocks.
pub fn vec_dot_q4_k_q8_k(q4k_bytes: &[u8], q8k_bytes: &[u8]) -> f32 {
    assert_eq!(
        q4k_bytes.len() % 144,
        0,
        "Q4_K buffer must be a multiple of 144 bytes"
    );
    assert_eq!(
        q8k_bytes.len() % 292,
        0,
        "Q8_K buffer must be a multiple of 292 bytes"
    );
    let a_blocks = q4k_bytes.as_chunks::<144>().0;
    let b_blocks = q8k_bytes.as_chunks::<292>().0;
    assert_eq!(
        a_blocks.len(),
        b_blocks.len(),
        "Q4_K and Q8_K block counts must match"
    );

    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: runtime feature check confirmed ARMv8.2-A `dotprod` support.
        return unsafe { vec_dot_q4_k_q8_k_sdot(a_blocks, b_blocks) };
    }

    let mut sumf = 0.0f32;
    let mut tmp_a = [0.0f32; QK_K];
    let mut tmp_b = [0.0f32; QK_K];
    for (a, b) in a_blocks.iter().zip(b_blocks.iter()) {
        dequantize_block_q4_k(a, &mut tmp_a);
        dequantize_block_q8_k(b, &mut tmp_b);
        sumf += vec_dot_f32(&tmp_a, &tmp_b);
    }
    sumf
}

#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q6_k_q8_k_sdot(a_blocks: &[[u8; 210]], b_blocks: &[[u8; 292]]) -> f32 {
    let m4 = vdupq_n_u8(0x0f);
    let m2 = vdupq_n_u8(0x03);
    let bias32 = vdupq_n_s8(32);
    let zero_i = vdupq_n_s32(0);
    let mut sumf = 0.0f32;

    for (a, b) in a_blocks.iter().zip(b_blocks.iter()) {
        let d6 = read_f16(a, 208);
        let d8 = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let mut isum = 0i32;

        // SAFETY: `a` has 210 bytes (`ql[0..128]`, `qh[128..192]`, `scales[192..208]`),
        // `b[4..260]` has 256 signed bytes.
        unsafe {
            let qb_base = b.as_ptr().add(4).cast::<i8>();
            for half in 0..2 {
                let ql0 = a.as_ptr().add(half << 6);
                let qh0 = a.as_ptr().add(128 + (half << 5));
                let sc0 = &a[192 + (half << 3)..192 + (half << 3) + 8];
                let y0 = qb_base.add(half << 7);

                // Two 16-element strips (is_hi = 0, 1) × 4 groups = 8 sub-blocks per half.
                for is_hi in 0..2 {
                    let ql_a = vld1q_u8(ql0.add(is_hi << 4));
                    let ql_b = vld1q_u8(ql0.add(32 + (is_hi << 4)));
                    let qh_v = vld1q_u8(qh0.add(is_hi << 4));

                    let q0 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(ql_a, m4),
                            vshlq_n_u8(vandq_u8(qh_v, m2), 4),
                        )),
                        bias32,
                    );
                    let q1 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(ql_b, m4),
                            vshlq_n_u8(vandq_u8(vshrq_n_u8(qh_v, 2), m2), 4),
                        )),
                        bias32,
                    );
                    let q2 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8(ql_a, 4),
                            vshlq_n_u8(vandq_u8(vshrq_n_u8(qh_v, 4), m2), 4),
                        )),
                        bias32,
                    );
                    let q3 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8(ql_b, 4),
                            vshlq_n_u8(vshrq_n_u8(qh_v, 6), 4),
                        )),
                        bias32,
                    );

                    // 4 independent SDOT accumulators across all 4 groups simultaneously.
                    let p0 = sdot_s32(zero_i, q0, vld1q_s8(y0.add(is_hi << 4)));
                    let p1 = sdot_s32(zero_i, q1, vld1q_s8(y0.add(32 + (is_hi << 4))));
                    let p2 = sdot_s32(zero_i, q2, vld1q_s8(y0.add(64 + (is_hi << 4))));
                    let p3 = sdot_s32(zero_i, q3, vld1q_s8(y0.add(96 + (is_hi << 4))));

                    isum += i32::from(sc0[is_hi] as i8) * vaddvq_s32(p0)
                        + i32::from(sc0[2 + is_hi] as i8) * vaddvq_s32(p1)
                        + i32::from(sc0[4 + is_hi] as i8) * vaddvq_s32(p2)
                        + i32::from(sc0[6 + is_hi] as i8) * vaddvq_s32(p3);
                }
            }
        }
        sumf += d6 * d8 * (isum as f32);
    }
    sumf
}

/// 4-accumulator `SDOT` dot product of `Q6_K × Q8_K` raw GGUF super-block buffers.
///
/// # Panics
/// Panics if block counts disagree or buffer lengths are not whole super-blocks.
pub fn vec_dot_q6_k_q8_k(q6k_bytes: &[u8], q8k_bytes: &[u8]) -> f32 {
    assert_eq!(
        q6k_bytes.len() % 210,
        0,
        "Q6_K buffer must be a multiple of 210 bytes"
    );
    assert_eq!(
        q8k_bytes.len() % 292,
        0,
        "Q8_K buffer must be a multiple of 292 bytes"
    );
    let a_blocks = q6k_bytes.as_chunks::<210>().0;
    let b_blocks = q8k_bytes.as_chunks::<292>().0;
    assert_eq!(
        a_blocks.len(),
        b_blocks.len(),
        "Q6_K and Q8_K block counts must match"
    );

    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: runtime feature check confirmed ARMv8.2-A `dotprod` support.
        return unsafe { vec_dot_q6_k_q8_k_sdot(a_blocks, b_blocks) };
    }

    let mut sumf = 0.0f32;
    let mut tmp_a = [0.0f32; QK_K];
    let mut tmp_b = [0.0f32; QK_K];
    for (a, b) in a_blocks.iter().zip(b_blocks.iter()) {
        dequantize_block_q6_k(a, &mut tmp_a);
        dequantize_block_q8_k(b, &mut tmp_b);
        sumf += vec_dot_f32(&tmp_a, &tmp_b);
    }
    sumf
}

// =============================================================================
// 5-Gate Numerical Parity Tests (Finiteness, FP64 Parity, Edge Cases,
// Determinism, Planted-Fault Sensitivity)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GgmlType, dequant, quantize};

    fn test_signal(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
                (u - 0.5) * 4.0
            })
            .collect()
    }

    fn fp64_dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum()
    }

    /// Verify all 5 numerical gates for quantized SDOT & FMLA dot products.
    #[test]
    fn five_gate_parity_sdot_and_fmla_kernels() {
        // Gate 3: cover odd/tail lengths & block counts (0, 1, 2, 3, 4, 5, 7, 17, 65).
        for len in [
            0usize, 1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257,
        ] {
            let a = test_signal(len, 0x1111_2222);
            let b = test_signal(len, 0x3333_4444);
            let got = vec_dot_f32(&a, &b);
            let ref64 = fp64_dot(&a, &b);
            // Gate 1: Finiteness
            assert!(got.is_finite(), "vec_dot_f32 non-finite at len={len}");
            // Gate 2: FP64 reference parity
            let tol = 1e-4 * (len as f64).max(1.0);
            assert!(
                (f64::from(got) - ref64).abs() <= tol,
                "vec_dot_f32 parity len={len}: got={got}, ref={ref64}"
            );
            // Gate 4: Determinism (0 ULP)
            assert_eq!(got.to_bits(), vec_dot_f32(&a, &b).to_bits());
        }

        // Quantized block counts covering odd tails after 4-block unrolling: 0, 1, 2, 3, 4, 5, 7, 13.
        for nb32 in [0usize, 1, 2, 3, 4, 5, 7, 13] {
            let n = nb32 * 32;
            let a = test_signal(n, 0xAAAA_BBBB);
            let b = test_signal(n, 0xCCCC_DDDD);

            let qa8 = quantize::quantize_tensor(&a, GgmlType::Q8_0, n.max(32), None).unwrap();
            let qb8 = quantize::quantize_tensor(&b, GgmlType::Q8_0, n.max(32), None).unwrap();
            let da8 = dequant::dequantize(&qa8, GgmlType::Q8_0, &[n as i32]).unwrap();
            let db8 = dequant::dequantize(&qb8, GgmlType::Q8_0, &[n as i32]).unwrap();
            let ref8 = fp64_dot(&da8, &db8);
            let got8 = vec_dot_q8_0_q8_0(&qa8, &qb8);
            assert!(got8.is_finite());
            assert!(
                (f64::from(got8) - ref8).abs() <= 1e-3 * (nb32 as f64).max(1.0),
                "q8_0×q8_0 nb={nb32}: got={got8} ref={ref8}"
            );
            assert_eq!(got8.to_bits(), vec_dot_q8_0_q8_0(&qa8, &qb8).to_bits());

            let qa4 = quantize::quantize_tensor(&a, GgmlType::Q4_0, n.max(32), None).unwrap();
            let da4 = dequant::dequantize(&qa4, GgmlType::Q4_0, &[n as i32]).unwrap();
            let ref4 = fp64_dot(&da4, &db8);
            let got4 = vec_dot_q4_0_q8_0(&qa4, &qb8);
            assert!(got4.is_finite());
            assert!(
                (f64::from(got4) - ref4).abs() <= 1e-3 * (nb32 as f64).max(1.0),
                "q4_0×q8_0 nb={nb32}: got={got4} ref={ref4}"
            );
            assert_eq!(got4.to_bits(), vec_dot_q4_0_q8_0(&qa4, &qb8).to_bits());
        }

        // K-quant super-blocks: 0, 1, 2, 3, 5 super-blocks (up to 1280 elements).
        for nbk in [0usize, 1, 2, 3, 5] {
            let n = nbk * QK_K;
            let a = test_signal(n, 0x5555_6666);
            let b = test_signal(n, 0x7777_8888);
            let qb8k = quantize::quantize_tensor(&b, GgmlType::Q8K, n.max(QK_K), None).unwrap();
            let db8k = dequant::dequantize(&qb8k, GgmlType::Q8K, &[n as i32]).unwrap();

            let qa4k = quantize::quantize_tensor(&a, GgmlType::Q4K, n.max(QK_K), None).unwrap();
            let da4k = dequant::dequantize(&qa4k, GgmlType::Q4K, &[n as i32]).unwrap();
            let ref4k = fp64_dot(&da4k, &db8k);
            let got4k = vec_dot_q4_k_q8_k(&qa4k, &qb8k);
            assert!(got4k.is_finite());
            assert!(
                (f64::from(got4k) - ref4k).abs() <= 5e-3 * (nbk as f64).max(1.0),
                "q4_k×q8_k nbk={nbk}: got={got4k} ref={ref4k}"
            );
            assert_eq!(got4k.to_bits(), vec_dot_q4_k_q8_k(&qa4k, &qb8k).to_bits());

            let qa6k = quantize::quantize_tensor(&a, GgmlType::Q6K, n.max(QK_K), None).unwrap();
            let da6k = dequant::dequantize(&qa6k, GgmlType::Q6K, &[n as i32]).unwrap();
            let ref6k = fp64_dot(&da6k, &db8k);
            let got6k = vec_dot_q6_k_q8_k(&qa6k, &qb8k);
            assert!(got6k.is_finite());
            assert!(
                (f64::from(got6k) - ref6k).abs() <= 5e-3 * (nbk as f64).max(1.0),
                "q6_k×q8_k nbk={nbk}: got={got6k} ref={ref6k}"
            );
            assert_eq!(got6k.to_bits(), vec_dot_q6_k_q8_k(&qa6k, &qb8k).to_bits());
        }

        // Gate 5: Planted-fault sensitivity — flipping a single nibble or weight
        // MUST trigger a detectable parity divergence.
        let a = test_signal(256, 0xDEAD_BEEF);
        let b = test_signal(256, 0xCAFE_BABE);
        let mut qa4k = quantize::quantize_tensor(&a, GgmlType::Q4K, 256, None).unwrap();
        let qb8k = quantize::quantize_tensor(&b, GgmlType::Q8K, 256, None).unwrap();
        let clean = vec_dot_q4_k_q8_k(&qa4k, &qb8k);
        qa4k[20] ^= 0x0F; // flip 1 low nibble
        let faulted = vec_dot_q4_k_q8_k(&qa4k, &qb8k);
        assert_ne!(
            clean.to_bits(),
            faulted.to_bits(),
            "planted 1-nibble fault was not detected by Q4_K×Q8_K SDOT"
        );
    }

    /// Exhaustive F16 & BF16 bulk byte conversion parity across all 65,536
    /// 16-bit bit patterns and all odd/tail lengths `0..=67`.
    #[test]
    fn five_gate_parity_f16_and_bf16_bulk_bytes() {
        // Every 16-bit pattern for F16->F32 and BF16->F32.
        let raw_all: Vec<u8> = (0u16..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let mut f16_out = vec![0.0f32; 65_536];
        let mut bf16_out = vec![0.0f32; 65_536];
        f16_le_bytes_to_f32(&raw_all, &mut f16_out);
        bf16_le_bytes_to_f32(&raw_all, &mut bf16_out);

        for bits in 0u16..=u16::MAX {
            let idx = usize::from(bits);
            let want_f16 = half::f16::from_bits(bits).to_f32();
            if want_f16.is_nan() {
                assert!(f16_out[idx].is_nan(), "f16 NaN {bits:#06x}");
            } else {
                assert_eq!(
                    f16_out[idx].to_bits(),
                    want_f16.to_bits(),
                    "f16 {bits:#06x}"
                );
            }

            let want_bf16 = half::bf16::from_bits(bits).to_f32();
            if want_bf16.is_nan() {
                assert!(bf16_out[idx].is_nan(), "bf16 NaN {bits:#06x}");
            } else {
                assert_eq!(
                    bf16_out[idx].to_bits(),
                    want_bf16.to_bits(),
                    "bf16 {bits:#06x}"
                );
            }
        }

        // Odd/tail lengths 0..=67 including exact ties-to-even, subnormals, inf, NaN.
        let mut special = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7F80_0001), // sNaN
            f32::from_bits(0x3F80_8000), // exact bf16 tie to even (LSB=0)
            f32::from_bits(0x3F81_8000), // exact bf16 tie to even (LSB=1)
            f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(1), // smallest f32 subnormal
        ];
        special.extend(test_signal(60, 0x1234_5678));

        for len in 0..=67 {
            let slice = &special[..len];
            let mut b_f16 = vec![0u8; len * 2];
            let mut b_bf16 = vec![0u8; len * 2];
            f32_to_f16_le_bytes(slice, &mut b_f16);
            f32_to_bf16_le_bytes(slice, &mut b_bf16);

            for (j, &v) in slice.iter().enumerate() {
                let got16 = u16::from_le_bytes([b_f16[2 * j], b_f16[2 * j + 1]]);
                let want16 = half::f16::from_f32(v).to_bits();
                if v.is_nan() {
                    assert!(half::f16::from_bits(got16).is_nan());
                } else {
                    assert_eq!(got16, want16, "f32->f16 len={len} j={j}");
                }

                let gotb = u16::from_le_bytes([b_bf16[2 * j], b_bf16[2 * j + 1]]);
                let wantb = half::bf16::from_f32(v).to_bits();
                if v.is_nan() {
                    assert!(half::bf16::from_bits(gotb).is_nan());
                } else {
                    assert_eq!(
                        gotb,
                        wantb,
                        "f32->bf16 len={len} j={j} v={:#010x}",
                        v.to_bits()
                    );
                }
            }
        }
    }

    /// Ignored microbenchmark measuring 4-accumulator ARM64 SDOT & FMLA dot
    /// product throughput across Q8_0×Q8_0, Q4_0×Q8_0, Q4_K×Q8_K, Q6_K×Q8_K, F32.
    #[test]
    #[ignore = "benchmark"]
    fn bench_sdot_and_fmla_throughput() {
        use std::hint::black_box;
        use std::time::Instant;

        let n = 1_048_576usize; // 1M elements (4 MB f32, fits L2/SLC)
        let a = test_signal(n, 0x1234_5678);
        let b = test_signal(n, 0x9ABC_DEF0);
        let qa8 = quantize::quantize_tensor(&a, GgmlType::Q8_0, n, None).unwrap();
        let qb8 = quantize::quantize_tensor(&b, GgmlType::Q8_0, n, None).unwrap();
        let qa4 = quantize::quantize_tensor(&a, GgmlType::Q4_0, n, None).unwrap();
        let qb8k = quantize::quantize_tensor(&b, GgmlType::Q8K, n, None).unwrap();
        let qa4k = quantize::quantize_tensor(&a, GgmlType::Q4K, n, None).unwrap();
        let qa6k = quantize::quantize_tensor(&a, GgmlType::Q6K, n, None).unwrap();

        fn bench_gelem(n: usize, mut f: impl FnMut() -> f32) -> f64 {
            let _ = black_box(f());
            let mut best = f64::MAX;
            for _ in 0..20 {
                let t = Instant::now();
                let _ = black_box(f());
                best = best.min(t.elapsed().as_secs_f64());
            }
            (n as f64) / best / 1e9
        }

        let g_f32 = bench_gelem(n, || vec_dot_f32(&a, &b));
        let g_q8 = bench_gelem(n, || vec_dot_q8_0_q8_0(&qa8, &qb8));
        let g_q4 = bench_gelem(n, || vec_dot_q4_0_q8_0(&qa4, &qb8));
        let g_q4k = bench_gelem(n, || vec_dot_q4_k_q8_k(&qa4k, &qb8k));
        let g_q6k = bench_gelem(n, || vec_dot_q6_k_q8_k(&qa6k, &qb8k));

        println!(
            "neon vec_dot (1M elems, single-thread): f32={g_f32:.2} | q8_0×q8_0={g_q8:.2} | q4_0×q8_0={g_q4:.2} | q4_k×q8_k={g_q4k:.2} | q6_k×q8_k={g_q6k:.2} Gelem/s"
        );
    }
}
