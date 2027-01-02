#![allow(unsafe_code)]

//! NEON-accelerated bulk `f16` ↔ `f32`, `bf16` ↔ `f32`, and fused `bf16` ↔ `f16`
//! conversion kernels for Apple Silicon.
//!
//! On `aarch64`, primary loops are 4-stream unrolled (32 elements per iteration)
//! using caller-saved SIMD registers (`v0..v7`, `v16..v19`) so all four Apple
//! Silicon NEON pipes execute concurrently without callee-saved spills:
//!
//! - **`f32` ↔ `f16`**: `fcvtn`/`fcvtn2` and `fcvtl`/`fcvtl2` (stable inline asm,
//!   since `stdarch_neon_f16` remains unstable under rust-lang/rust#136306).
//! - **`bf16` → `f32`**: `vshll_n_u16::<16>` exact widening shift.
//! - **`f32` → `bf16`**: integer round-to-nearest-even (`0x7FFF + ((u >> 16) & 1)`)
//!   with quiet-NaN preservation — bit-exact with `half::bf16::from_f32` across
//!   normals, subnormals, infinities, ties-to-even, and NaNs.
//! - **`bf16` ↔ `f16`**: fused in-register conversion with zero intermediate
//!   `f32` memory round-trip.
//!
//! Also provides [`ConversionScratch`] for zero-allocation buffer reuse across
//! repeated ANE / Metal / GGUF host staging calls.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    float32x4_t, uint16x8_t, uint32x4_t, vaddq_u16, vaddq_u32, vandq_u16, vandq_u32, vbslq_u32,
    vcgtq_u16, vcgtq_u32, vcombine_u16, vdupq_n_u16, vdupq_n_u32, vget_high_u16, vget_low_u16,
    vld1_u16, vld1q_f32, vld1q_u16, vld2q_u16, vmaxq_u16, vmaxvq_u16, vorrq_u32,
    vreinterpretq_f32_u32, vreinterpretq_u16_f32, vreinterpretq_u32_f32, vshll_n_u16, vshrn_n_u32,
    vshrq_n_u32, vst1_u16, vst1q_f32, vst1q_u16, vsubq_u16, vuzp1q_u16, vuzp2q_u16,
};

/// Convert a slice of `f32` values to `f16` (stored as `u16` bits) using 4-stream NEON.
///
/// # Panics
///
/// If `dst` and `src` differ in length.
pub fn f32_to_f16_bulk(src: &[f32], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "src and dst must have the same length"
    );

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: lengths are asserted equal above; pointers are valid for
        // their respective slice extents; `fcvtn`/`fcvtn2` are defined on every
        // f32 bit pattern (NaN, Inf, subnormals) and match IEEE round-to-nearest-even.
        unsafe { f32_to_f16_neon(src, dst) }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        f32_to_f16_scalar(src, dst);
    }
}

/// Convert a slice of `f16` values (stored as `u16` bits) to `f32` using 4-stream NEON.
///
/// # Panics
///
/// If `dst` and `src` differ in length.
pub fn f16_to_f32_bulk(src: &[u16], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "src and dst must have the same length"
    );

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: lengths are asserted equal above; pointers are valid for
        // their respective slice extents; `fcvtl`/`fcvtl2` are defined on all u16 bits.
        unsafe { f16_to_f32_neon(src, dst) }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        f16_to_f32_scalar(src, dst);
    }
}

/// Convert a slice of `bf16` values (stored as `u16` bits) to `f32` using 4-stream NEON.
///
/// Bit-exact with `half::bf16::from_bits(b).to_f32()` across all 65,536 `u16` patterns.
///
/// # Panics
///
/// If `dst` and `src` differ in length.
pub fn bf16_to_f32_bulk(src: &[u16], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "src and dst must have the same length"
    );

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: lengths are asserted equal above; `vshll_n_u16::<16>` is exact on all bits.
        unsafe { bf16_to_f32_neon(src, dst) }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        bf16_to_f32_scalar(src, dst);
    }
}

/// Convert a slice of `f32` values to `bf16` (stored as `u16` bits) using 4-stream NEON
/// round-to-nearest-even with quiet-NaN preservation.
///
/// Bit-exact with `half::bf16::from_f32(x).to_bits()` across normals, subnormals,
/// infinities, ties-to-even, and NaNs.
///
/// # Panics
///
/// If `dst` and `src` differ in length.
pub fn f32_to_bf16_bulk(src: &[f32], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "src and dst must have the same length"
    );

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: lengths are asserted equal above; pure NEON integer bit arithmetic.
        unsafe { f32_to_bf16_neon(src, dst) }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        f32_to_bf16_scalar(src, dst);
    }
}

/// Fused in-register `bf16` → `f16` conversion using 4-stream NEON (zero
/// intermediate `f32` memory round-trip).
///
/// # Panics
///
/// If `dst` and `src` differ in length.
pub fn bf16_to_f16_bulk(src: &[u16], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "src and dst must have the same length"
    );

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: lengths are asserted equal above.
        unsafe { bf16_to_f16_neon(src, dst) }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for (&s, d) in src.iter().zip(dst.iter_mut()) {
            *d = half::f16::from_f32(half::bf16::from_bits(s).to_f32()).to_bits();
        }
    }
}

/// Fused in-register `f16` → `bf16` conversion using 4-stream NEON (zero
/// intermediate `f32` memory round-trip).
///
/// # Panics
///
/// If `dst` and `src` differ in length.
pub fn f16_to_bf16_bulk(src: &[u16], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "src and dst must have the same length"
    );

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: lengths are asserted equal above.
        unsafe { f16_to_bf16_neon(src, dst) }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for (&s, d) in src.iter().zip(dst.iter_mut()) {
            *d = half::bf16::from_f32(half::f16::from_bits(s).to_f32()).to_bits();
        }
    }
}

/// Reusable host scratch buffers that eliminate repeated heap allocations
/// across bulk CPU ↔ GPU / ANE dtype conversions.
#[derive(Debug, Default, Clone)]
pub struct ConversionScratch {
    u16_buf: Vec<u16>,
    f32_buf: Vec<f32>,
}

impl ConversionScratch {
    /// Create empty scratch buffers (allocate lazily on first conversion).
    pub const fn new() -> Self {
        Self {
            u16_buf: Vec::new(),
            f32_buf: Vec::new(),
        }
    }

    /// Pre-allocate capacity for `elements` 16-bit and 32-bit items.
    pub fn with_capacity(elements: usize) -> Self {
        Self {
            u16_buf: Vec::with_capacity(elements),
            f32_buf: Vec::with_capacity(elements),
        }
    }

    /// Convert `src` (`f32`) into the reusable `u16` (`f16` bits) scratch buffer.
    pub fn f32_to_f16(&mut self, src: &[f32]) -> &[u16] {
        self.u16_buf.resize(src.len(), 0);
        f32_to_f16_bulk(src, &mut self.u16_buf);
        &self.u16_buf
    }

    /// Convert `src` (`f16` bits) into the reusable `f32` scratch buffer.
    pub fn f16_to_f32(&mut self, src: &[u16]) -> &[f32] {
        self.f32_buf.resize(src.len(), 0.0);
        f16_to_f32_bulk(src, &mut self.f32_buf);
        &self.f32_buf
    }

    /// Convert `src` (`f32`) into the reusable `u16` (`bf16` bits) scratch buffer.
    pub fn f32_to_bf16(&mut self, src: &[f32]) -> &[u16] {
        self.u16_buf.resize(src.len(), 0);
        f32_to_bf16_bulk(src, &mut self.u16_buf);
        &self.u16_buf
    }

    /// Convert `src` (`bf16` bits) into the reusable `f32` scratch buffer.
    pub fn bf16_to_f32(&mut self, src: &[u16]) -> &[f32] {
        self.f32_buf.resize(src.len(), 0.0);
        bf16_to_f32_bulk(src, &mut self.f32_buf);
        &self.f32_buf
    }

    /// Fused `bf16` → `f16` conversion into the reusable `u16` scratch buffer.
    pub fn bf16_to_f16(&mut self, src: &[u16]) -> &[u16] {
        self.u16_buf.resize(src.len(), 0);
        bf16_to_f16_bulk(src, &mut self.u16_buf);
        &self.u16_buf
    }

    /// Fused `f16` → `bf16` conversion into the reusable `u16` scratch buffer.
    pub fn f16_to_bf16(&mut self, src: &[u16]) -> &[u16] {
        self.u16_buf.resize(src.len(), 0);
        f16_to_bf16_bulk(src, &mut self.u16_buf);
        &self.u16_buf
    }

    /// Current retained capacity (in elements) of the `u16` scratch buffer.
    pub fn u16_capacity(&self) -> usize {
        self.u16_buf.capacity()
    }

    /// Current retained capacity (in elements) of the `f32` scratch buffer.
    pub fn f32_capacity(&self) -> usize {
        self.f32_buf.capacity()
    }
}

// =============================================================================
// AArch64 4-stream (32-element) unrolled NEON kernels
// =============================================================================

/// Convert 32 `f32` values to `f16` per iteration using 4 independent streams
/// (`v16..v19`, zero callee-saved spills) and post-increment addressing.
#[cfg(target_arch = "aarch64")]
unsafe fn f32_to_f16_neon(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    let mut i = 0usize;

    let n32 = n & !31;
    if n32 > 0 {
        // SAFETY: `n32 <= n`, so `src` has at least `n32` f32s and `dst` at least `n32` u16s.
        unsafe {
            let sptr = src.as_ptr();
            let dptr = dst.as_mut_ptr();
            let rem = n32 / 32;
            std::arch::asm!(
                "1:",
                "ld1 {{v0.4s, v1.4s, v2.4s, v3.4s}}, [{src}], #64",
                "fcvtn  v16.4h, v0.4s",
                "fcvtn2 v16.8h, v1.4s",
                "fcvtn  v17.4h, v2.4s",
                "fcvtn2 v17.8h, v3.4s",
                "ld1 {{v4.4s, v5.4s, v6.4s, v7.4s}}, [{src}], #64",
                "fcvtn  v18.4h, v4.4s",
                "fcvtn2 v18.8h, v5.4s",
                "fcvtn  v19.4h, v6.4s",
                "fcvtn2 v19.8h, v7.4s",
                "st1 {{v16.8h, v17.8h, v18.8h, v19.8h}}, [{dst}], #64",
                "subs {rem}, {rem}, #1",
                "b.ne 1b",
                src = inout(reg) sptr => _,
                dst = inout(reg) dptr => _,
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

    // 8-wide tail
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let src_ptr = src.as_ptr().add(i);
            let dst_ptr = dst.as_mut_ptr().add(i);
            std::arch::asm!(
                "ld1 {{v0.4s, v1.4s}}, [{src}]",
                "fcvtn  v2.4h, v0.4s",
                "fcvtn2 v2.8h, v1.4s",
                "st1 {{v2.8h}}, [{dst}]",
                src = in(reg) src_ptr,
                dst = in(reg) dst_ptr,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                options(nostack),
            );
        }
        i += 8;
    }

    // 4-wide tail
    if i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let src_ptr = src.as_ptr().add(i);
            let dst_ptr = dst.as_mut_ptr().add(i);
            std::arch::asm!(
                "ld1 {{v0.4s}}, [{src}]",
                "fcvtn v1.4h, v0.4s",
                "st1 {{v1.4h}}, [{dst}]",
                src = in(reg) src_ptr,
                dst = in(reg) dst_ptr,
                out("v0") _,
                out("v1") _,
                options(nostack),
            );
        }
        i += 4;
    }

    // Scalar tail (1-3 elements)
    for j in i..n {
        dst[j] = half::f16::from_f32(src[j]).to_bits();
    }
}

/// Convert 32 `f16` values to `f32` per iteration using 4 independent streams
/// and post-increment addressing.
#[cfg(target_arch = "aarch64")]
unsafe fn f16_to_f32_neon(src: &[u16], dst: &mut [f32]) {
    let n = src.len();
    let mut i = 0usize;

    let n32 = n & !31;
    if n32 > 0 {
        // SAFETY: `n32 <= n`, so `src` has at least `n32` u16s and `dst` at least `n32` f32s.
        unsafe {
            let sptr = src.as_ptr();
            let dptr = dst.as_mut_ptr();
            let rem = n32 / 32;
            std::arch::asm!(
                "1:",
                "ld1 {{v0.8h, v1.8h, v2.8h, v3.8h}}, [{src}], #64",
                "fcvtl  v4.4s, v0.4h",
                "fcvtl2 v5.4s, v0.8h",
                "fcvtl  v6.4s, v1.4h",
                "fcvtl2 v7.4s, v1.8h",
                "st1 {{v4.4s, v5.4s, v6.4s, v7.4s}}, [{dst}], #64",
                "fcvtl  v16.4s, v2.4h",
                "fcvtl2 v17.4s, v2.8h",
                "fcvtl  v18.4s, v3.4h",
                "fcvtl2 v19.4s, v3.8h",
                "st1 {{v16.4s, v17.4s, v18.4s, v19.4s}}, [{dst}], #64",
                "subs {rem}, {rem}, #1",
                "b.ne 1b",
                src = inout(reg) sptr => _,
                dst = inout(reg) dptr => _,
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

    // 8-wide tail
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let src_ptr = src.as_ptr().add(i);
            let dst_ptr = dst.as_mut_ptr().add(i);
            std::arch::asm!(
                "ld1 {{v0.8h}}, [{src}]",
                "fcvtl  v1.4s, v0.4h",
                "fcvtl2 v2.4s, v0.8h",
                "st1 {{v1.4s, v2.4s}}, [{dst}]",
                src = in(reg) src_ptr,
                dst = in(reg) dst_ptr,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                options(nostack),
            );
        }
        i += 8;
    }

    // 4-wide tail
    if i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let src_ptr = src.as_ptr().add(i);
            let dst_ptr = dst.as_mut_ptr().add(i);
            std::arch::asm!(
                "ld1 {{v0.4h}}, [{src}]",
                "fcvtl v1.4s, v0.4h",
                "st1 {{v1.4s}}, [{dst}]",
                src = in(reg) src_ptr,
                dst = in(reg) dst_ptr,
                out("v0") _,
                out("v1") _,
                options(nostack),
            );
        }
        i += 4;
    }

    // Scalar tail (1-3 elements)
    for j in i..n {
        dst[j] = half::f16::from_bits(src[j]).to_f32();
    }
}

/// Convert 32 `bf16` values to `f32` per iteration via `vshll_n_u16::<16>`.
#[cfg(target_arch = "aarch64")]
unsafe fn bf16_to_f32_neon(src: &[u16], dst: &mut [f32]) {
    let n = src.len();
    let mut i = 0usize;

    // SAFETY: all loads/stores remain strictly inside `src[0..n]` and `dst[0..n]`.
    unsafe {
        let sptr = src.as_ptr();
        let dptr = dst.as_mut_ptr();
        while i + 32 <= n {
            let p = sptr.add(i);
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
            let h = vld1q_u16(sptr.add(i));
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
            let h = vld1_u16(sptr.add(i));
            vst1q_f32(dptr.add(i), vreinterpretq_f32_u32(vshll_n_u16::<16>(h)));
            i += 4;
        }
    }

    for j in i..n {
        dst[j] = half::bf16::from_bits(src[j]).to_f32();
    }
}

/// Round 4 `f32` lanes to `bf16` (stored in upper 16 bits of each `u32` lane)
/// with exact IEEE round-to-nearest-even and quiet-NaN preservation.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f32x4_to_bf16_shifted(
    v: float32x4_t,
    v_abs_mask: uint32x4_t,
    v_inf: uint32x4_t,
    v_bias: uint32x4_t,
    v_one: uint32x4_t,
    v_qnan: uint32x4_t,
) -> uint32x4_t {
    // SAFETY: pure register NEON operations.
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
#[cfg(target_arch = "aarch64")]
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

/// Convert 32 `f32` values to `bf16` per iteration using 4-stream `vld2q_u16`
/// 16-bit lane rounding with exact NaN/Inf preservation.
#[cfg(target_arch = "aarch64")]
unsafe fn f32_to_bf16_neon(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    let mut i = 0usize;

    // SAFETY: all loads/stores stay strictly within `src[0..n]` and `dst[0..n]`.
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

                let out = dptr.add(i);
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
                        *dptr.add(j) = half::bf16::from_f32(*sptr.add(j)).to_bits();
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
            vst1q_u16(
                dptr.add(i),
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
            vst1_u16(dptr.add(i), vshrn_n_u32::<16>(r0));
            i += 4;
        }
    }

    for j in i..n {
        dst[j] = half::bf16::from_f32(src[j]).to_bits();
    }
}

/// Fused 4-stream (32-element) `bf16` → `f16` conversion with zero `f32` memory traffic.
#[cfg(target_arch = "aarch64")]
unsafe fn bf16_to_f16_neon(src: &[u16], dst: &mut [u16]) {
    let n = src.len();
    let mut i = 0usize;

    let n32 = n & !31;
    if n32 > 0 {
        // SAFETY: `n32 <= n`, so both `src` and `dst` have at least `n32` u16 elements.
        unsafe {
            let sptr = src.as_ptr();
            let dptr = dst.as_mut_ptr();
            let rem = n32 / 32;
            std::arch::asm!(
                "1:",
                "ld1 {{v0.8h, v1.8h, v2.8h, v3.8h}}, [{src}], #64",
                "shll   v4.4s, v0.4h, #16",
                "shll2  v5.4s, v0.8h, #16",
                "fcvtn  v16.4h, v4.4s",
                "fcvtn2 v16.8h, v5.4s",
                "shll   v6.4s, v1.4h, #16",
                "shll2  v7.4s, v1.8h, #16",
                "fcvtn  v17.4h, v6.4s",
                "fcvtn2 v17.8h, v7.4s",
                "shll   v4.4s, v2.4h, #16",
                "shll2  v5.4s, v2.8h, #16",
                "fcvtn  v18.4h, v4.4s",
                "fcvtn2 v18.8h, v5.4s",
                "shll   v6.4s, v3.4h, #16",
                "shll2  v7.4s, v3.8h, #16",
                "fcvtn  v19.4h, v6.4s",
                "fcvtn2 v19.8h, v7.4s",
                "st1 {{v16.8h, v17.8h, v18.8h, v19.8h}}, [{dst}], #64",
                "subs {rem}, {rem}, #1",
                "b.ne 1b",
                src = inout(reg) sptr => _,
                dst = inout(reg) dptr => _,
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
            let src_ptr = src.as_ptr().add(i);
            let dst_ptr = dst.as_mut_ptr().add(i);
            std::arch::asm!(
                "ld1 {{v0.8h}}, [{src}]",
                "shll   v1.4s, v0.4h, #16",
                "shll2  v2.4s, v0.8h, #16",
                "fcvtn  v3.4h, v1.4s",
                "fcvtn2 v3.8h, v2.4s",
                "st1 {{v3.8h}}, [{dst}]",
                src = in(reg) src_ptr,
                dst = in(reg) dst_ptr,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                options(nostack),
            );
        }
        i += 8;
    }

    for j in i..n {
        dst[j] = half::f16::from_f32(half::bf16::from_bits(src[j]).to_f32()).to_bits();
    }
}

/// Widen 8 `f16` lanes in registers to two `float32x4_t` vectors via `fcvtl`/`fcvtl2`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f16x8_to_f32x8(h: uint16x8_t) -> (float32x4_t, float32x4_t) {
    let lo: float32x4_t;
    let hi: float32x4_t;
    // SAFETY: `fcvtl`/`fcvtl2` are baseline AArch64 instructions valid on all bit patterns.
    // `lo` uses `out` (not `lateout`) so it cannot alias `h` before `fcvtl2` reads `h`.
    unsafe {
        std::arch::asm!(
            "fcvtl  {lo:v}.4s, {h:v}.4h",
            "fcvtl2 {hi:v}.4s, {h:v}.8h",
            h = in(vreg) h,
            lo = out(vreg) lo,
            hi = lateout(vreg) hi,
            options(pure, nomem, nostack),
        );
    }
    (lo, hi)
}

/// Fused 4-stream (32-element) `f16` → `bf16` conversion with zero `f32` memory traffic.
#[cfg(target_arch = "aarch64")]
unsafe fn f16_to_bf16_neon(src: &[u16], dst: &mut [u16]) {
    let n = src.len();
    let mut i = 0usize;

    // SAFETY: all loads/stores stay strictly inside `src[0..n]` and `dst[0..n]`.
    unsafe {
        let v_one16 = vdupq_n_u16(1);
        let v_8000 = vdupq_n_u16(0x8000);
        let v_abs_mask = vdupq_n_u32(0x7FFF_FFFF);
        let v_inf = vdupq_n_u32(0x7F80_0000);
        let v_bias = vdupq_n_u32(0x0000_7FFF);
        let v_one = vdupq_n_u32(1);
        let v_qnan = vdupq_n_u32(0x0040_0000);

        let sptr = src.as_ptr();
        let dptr = dst.as_mut_ptr();

        if cfg!(target_endian = "little") {
            while i + 32 <= n {
                let p = sptr.add(i);
                let (f0, f1) = f16x8_to_f32x8(vld1q_u16(p));
                let (f2, f3) = f16x8_to_f32x8(vld1q_u16(p.add(8)));
                let (f4, f5) = f16x8_to_f32x8(vld1q_u16(p.add(16)));
                let (f6, f7) = f16x8_to_f32x8(vld1q_u16(p.add(24)));

                let lo0 = vuzp1q_u16(vreinterpretq_u16_f32(f0), vreinterpretq_u16_f32(f1));
                let hi0 = vuzp2q_u16(vreinterpretq_u16_f32(f0), vreinterpretq_u16_f32(f1));
                let lo1 = vuzp1q_u16(vreinterpretq_u16_f32(f2), vreinterpretq_u16_f32(f3));
                let hi1 = vuzp2q_u16(vreinterpretq_u16_f32(f2), vreinterpretq_u16_f32(f3));
                let lo2 = vuzp1q_u16(vreinterpretq_u16_f32(f4), vreinterpretq_u16_f32(f5));
                let hi2 = vuzp2q_u16(vreinterpretq_u16_f32(f4), vreinterpretq_u16_f32(f5));
                let lo3 = vuzp1q_u16(vreinterpretq_u16_f32(f6), vreinterpretq_u16_f32(f7));
                let hi3 = vuzp2q_u16(vreinterpretq_u16_f32(f6), vreinterpretq_u16_f32(f7));

                let r0 = bf16_round_u16x8(lo0, hi0, v_one16, v_8000);
                let r1 = bf16_round_u16x8(lo1, hi1, v_one16, v_8000);
                let r2 = bf16_round_u16x8(lo2, hi2, v_one16, v_8000);
                let r3 = bf16_round_u16x8(lo3, hi3, v_one16, v_8000);

                let out = dptr.add(i);
                vst1q_u16(out, r0);
                vst1q_u16(out.add(8), r1);
                vst1q_u16(out.add(16), r2);
                vst1q_u16(out.add(24), r3);

                let e0 = vaddq_u16(hi0, hi0);
                let e1 = vaddq_u16(hi1, hi1);
                let e2 = vaddq_u16(hi2, hi2);
                let e3 = vaddq_u16(hi3, hi3);
                let max_exp = vmaxvq_u16(vmaxq_u16(vmaxq_u16(e0, e1), vmaxq_u16(e2, e3)));
                if max_exp >= 0xFF00 {
                    for j in i..i + 32 {
                        *dptr.add(j) =
                            half::bf16::from_f32(half::f16::from_bits(*sptr.add(j)).to_f32())
                                .to_bits();
                    }
                }
                i += 32;
            }
        }
        while i + 8 <= n {
            let (f0, f1) = f16x8_to_f32x8(vld1q_u16(sptr.add(i)));
            let r0 = f32x4_to_bf16_shifted(f0, v_abs_mask, v_inf, v_bias, v_one, v_qnan);
            let r1 = f32x4_to_bf16_shifted(f1, v_abs_mask, v_inf, v_bias, v_one, v_qnan);
            vst1q_u16(
                dptr.add(i),
                vcombine_u16(vshrn_n_u32::<16>(r0), vshrn_n_u32::<16>(r1)),
            );
            i += 8;
        }
    }

    for j in i..n {
        dst[j] = half::bf16::from_f32(half::f16::from_bits(src[j]).to_f32()).to_bits();
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn f32_to_f16_scalar(src: &[f32], dst: &mut [u16]) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = half::f16::from_f32(*s).to_bits();
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn f16_to_f32_scalar(src: &[u16], dst: &mut [f32]) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = half::f16::from_bits(*s).to_f32();
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn bf16_to_f32_scalar(src: &[u16], dst: &mut [f32]) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = half::bf16::from_bits(*s).to_f32();
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn f32_to_bf16_scalar(src: &[f32], dst: &mut [u16]) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = half::bf16::from_f32(*s).to_bits();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every fp16 bit pattern widens to the f32 the `half` crate produces
    /// (NaNs compare as NaNs, since their payloads may differ).
    #[test]
    fn widening_matches_the_reference_for_every_fp16_pattern() {
        let src: Vec<u16> = (0..=u16::MAX).collect();
        let mut dst = vec![0f32; src.len()];
        f16_to_f32_bulk(&src, &mut dst);
        for (&bits, &got) in src.iter().zip(&dst) {
            let want = half::f16::from_bits(bits).to_f32();
            if want.is_nan() {
                assert!(got.is_nan(), "{bits:#06x}");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "{bits:#06x}");
            }
        }
    }

    /// Narrowing rounds to nearest-even exactly as the reference does, across
    /// the whole f32 range: normals, subnormals, overflow to infinity and ties.
    #[test]
    fn narrowing_matches_the_reference_across_the_f32_range() {
        let mut src: Vec<f32> = (0..=u32::MAX).step_by(257).map(f32::from_bits).collect();
        for bits in 0..=u16::MAX {
            let exact = half::f16::from_bits(bits).to_f32();
            if exact.is_finite() {
                let b = exact.to_bits();
                for delta in [-1i64, 0, 1] {
                    src.push(f32::from_bits((i64::from(b) + delta) as u32));
                }
                let next = half::f16::from_bits(bits.wrapping_add(1)).to_f32();
                if next.is_finite() {
                    let tie = f32::from_bits((exact.to_bits() / 2) + (next.to_bits() / 2));
                    for delta in [-1i64, 0, 1] {
                        src.push(f32::from_bits((i64::from(tie.to_bits()) + delta) as u32));
                    }
                }
            }
        }
        // Length not a multiple of 32/8/4, so every tail path executes.
        src.truncate(src.len() - src.len() % 32 + 11);
        let mut dst = vec![0u16; src.len()];
        f32_to_f16_bulk(&src, &mut dst);
        for (&value, &bits) in src.iter().zip(&dst) {
            let want = half::f16::from_f32(value);
            if value.is_nan() {
                assert!(half::f16::from_bits(bits).is_nan(), "{value:e}");
            } else {
                assert_eq!(bits, want.to_bits(), "{:#010x}", value.to_bits());
            }
        }
    }

    /// 5-Gate Numerical Parity for BF16↔F32 and fused BF16↔F16:
    /// (1) Finiteness, (2) Exhaustive 65,536-pattern & FP64 reference parity,
    /// (3) All odd/tail lengths 0..=67, (4) 0-ULP determinism, (5) Planted-fault detection.
    #[test]
    fn five_gate_parity_bf16_f16_f32_all_patterns_and_tails() {
        let all_u16: Vec<u16> = (0..=u16::MAX).collect();

        // Gate 2 (exhaustive): every bf16 bit pattern -> f32 and -> f16.
        let mut bf16_f32 = vec![0.0f32; all_u16.len()];
        let mut bf16_f16 = vec![0u16; all_u16.len()];
        let mut f16_bf16 = vec![0u16; all_u16.len()];
        bf16_to_f32_bulk(&all_u16, &mut bf16_f32);
        bf16_to_f16_bulk(&all_u16, &mut bf16_f16);
        f16_to_bf16_bulk(&all_u16, &mut f16_bf16);

        for &bits in &all_u16 {
            let idx = usize::from(bits);
            // BF16 -> F32
            let want_f32 = half::bf16::from_bits(bits).to_f32();
            if want_f32.is_nan() {
                assert!(bf16_f32[idx].is_nan(), "bf16->f32 NaN {bits:#06x}");
            } else {
                assert_eq!(
                    bf16_f32[idx].to_bits(),
                    want_f32.to_bits(),
                    "bf16->f32 {bits:#06x}"
                );
            }
            // Fused BF16 -> F16
            let want_f16 = half::f16::from_f32(want_f32);
            if want_f16.is_nan() {
                assert!(
                    half::f16::from_bits(bf16_f16[idx]).is_nan(),
                    "bf16->f16 NaN {bits:#06x}"
                );
            } else {
                assert_eq!(bf16_f16[idx], want_f16.to_bits(), "bf16->f16 {bits:#06x}");
            }
            // Fused F16 -> BF16
            let want_bf16 = half::bf16::from_f32(half::f16::from_bits(bits).to_f32());
            if want_bf16.is_nan() {
                assert!(
                    half::bf16::from_bits(f16_bf16[idx]).is_nan(),
                    "f16->bf16 NaN {bits:#06x}"
                );
            } else {
                assert_eq!(f16_bf16[idx], want_bf16.to_bits(), "f16->bf16 {bits:#06x}");
            }
        }

        // Gate 1, 2, 3, 4: F32 -> BF16 across exact ties-to-even, subnormals,
        // infinities, NaNs, and every odd/tail length 0..=67.
        let mut src = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7F80_0001), // signaling NaN
            f32::from_bits(0x3F80_8000), // exact tie, even LSB -> rounds down
            f32::from_bits(0x3F81_8000), // exact tie, odd LSB -> rounds up
            f32::from_bits(0x3F80_8001), // just above tie -> rounds up
            f32::from_bits(0x3F80_7FFF), // just below tie -> rounds down
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
        ];
        for k in 0..64 {
            src.push(((k as f32) - 31.5) * 0.137_5);
        }

        let mut scratch = ConversionScratch::with_capacity(68);
        let init_u16_cap = scratch.u16_capacity();
        let init_f32_cap = scratch.f32_capacity();

        for len in 0..=67 {
            let s = &src[..len];
            let mut b1 = vec![0u16; len];
            let mut b2 = vec![0u16; len];
            f32_to_bf16_bulk(s, &mut b1);
            f32_to_bf16_bulk(s, &mut b2);
            // Gate 4: 0-ULP determinism
            assert_eq!(b1, b2, "non-deterministic f32->bf16 at len={len}");
            // Zero-alloc scratch parity
            assert_eq!(scratch.f32_to_bf16(s), b1.as_slice());

            for (j, (&val, &got)) in s.iter().zip(&b1).enumerate() {
                let want = half::bf16::from_f32(val);
                if val.is_nan() {
                    assert!(half::bf16::from_bits(got).is_nan());
                } else {
                    assert_eq!(
                        got,
                        want.to_bits(),
                        "len={len} j={j} val={:#010x}",
                        val.to_bits()
                    );
                    // Gate 1: finite input that doesn't overflow stays finite
                    if val.abs() < 3.38e38 {
                        assert!(half::bf16::from_bits(got).to_f32().is_finite());
                    }
                }
            }

            // Round-trip finite scratch check + FP64 error bound
            let mut f32_rt = vec![0.0f32; len];
            bf16_to_f32_bulk(&b1, &mut f32_rt);
            for (&a, &b) in scratch.bf16_to_f32(&b1).iter().zip(&f32_rt) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (&orig, &rt) in s.iter().zip(&f32_rt) {
                if orig.is_finite() && orig.abs() < 1e30 {
                    let rel =
                        (f64::from(orig) - f64::from(rt)).abs() / f64::from(orig.abs()).max(1e-30);
                    assert!(
                        rel <= 0.004,
                        "bf16 roundtrip rel error {rel} too large for {orig}"
                    );
                }
            }
        }
        // Scratch buffers never reallocated.
        assert_eq!(scratch.u16_capacity(), init_u16_cap);
        assert_eq!(scratch.f32_capacity(), init_f32_cap);

        // Gate 5: Planted-fault sensitivity — a 1-ULP fault in output MUST be caught.
        let finite_in: Vec<f32> = (0..37).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let mut clean = vec![0u16; finite_in.len()];
        f32_to_bf16_bulk(&finite_in, &mut clean);
        let mut faulted = clean.clone();
        faulted[19] ^= 1; // 1-ULP planted fault
        let mismatch = finite_in
            .iter()
            .zip(&faulted)
            .position(|(&v, &b)| b != half::bf16::from_f32(v).to_bits());
        assert_eq!(mismatch, Some(19), "planted 1-ULP fault was not caught");
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn mismatched_lengths_are_rejected() {
        f32_to_f16_bulk(&[1.0, 2.0], &mut [0u16; 3]);
    }

    #[test]
    fn test_f32_to_f16_roundtrip() {
        let src = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 0.5, -1.0, 0.0, 100.0];
        let mut f16_buf = vec![0u16; src.len()];
        let mut f32_buf = vec![0f32; src.len()];

        f32_to_f16_bulk(&src, &mut f16_buf);
        f16_to_f32_bulk(&f16_buf, &mut f32_buf);

        for (orig, converted) in src.iter().zip(f32_buf.iter()) {
            let expected = half::f16::from_f32(*orig).to_f32();
            assert!(
                (converted - expected).abs() < 1e-3,
                "Mismatch: orig={}, converted={}, expected={}",
                orig,
                converted,
                expected
            );
        }
    }

    #[test]
    fn test_f32_to_f16_remainder() {
        let src = vec![1.0f32, 2.0, 3.0];
        let mut dst = vec![0u16; 3];
        f32_to_f16_bulk(&src, &mut dst);

        for (s, d) in src.iter().zip(dst.iter()) {
            let expected = half::f16::from_f32(*s).to_bits();
            assert_eq!(*d, expected);
        }
    }

    #[test]
    fn test_empty_slices() {
        let src: Vec<f32> = vec![];
        let mut dst: Vec<u16> = vec![];
        f32_to_f16_bulk(&src, &mut dst);
        f32_to_bf16_bulk(&src, &mut dst);
        assert!(dst.is_empty());

        let mut f32_dst: Vec<f32> = vec![];
        f16_to_f32_bulk(&dst, &mut f32_dst);
        bf16_to_f32_bulk(&dst, &mut f32_dst);
        assert!(f32_dst.is_empty());

        let mut u16_dst: Vec<u16> = vec![];
        bf16_to_f16_bulk(&dst, &mut u16_dst);
        f16_to_bf16_bulk(&dst, &mut u16_dst);
        assert!(u16_dst.is_empty());
    }

    #[test]
    fn test_f16_to_f32_remainder() {
        let src_f32 = [0.25f32, -0.5, 1.5];
        let f16_bits: Vec<u16> = src_f32
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let mut dst = vec![0f32; src_f32.len()];
        f16_to_f32_bulk(&f16_bits, &mut dst);

        for (orig, converted) in src_f32.iter().zip(dst.iter()) {
            let expected = half::f16::from_f32(*orig).to_f32();
            assert!(
                (converted - expected).abs() < 1e-3,
                "Mismatch: orig={}, converted={}, expected={}",
                orig,
                converted,
                expected
            );
        }
    }

    #[test]
    fn test_special_float_values() {
        let src = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0_f32,
            6.0e-8_f32,
        ];
        let mut f16_buf = vec![0u16; src.len()];
        let mut f32_buf = vec![0f32; src.len()];

        f32_to_f16_bulk(&src, &mut f16_buf);
        f16_to_f32_bulk(&f16_buf, &mut f32_buf);

        assert!(f32_buf[0].is_nan(), "NaN should roundtrip as NaN");
        assert_eq!(f32_buf[1], f32::INFINITY, "+Inf should roundtrip");
        assert_eq!(f32_buf[2], f32::NEG_INFINITY, "-Inf should roundtrip");
        assert!(
            f32_buf[3].is_sign_negative() && f32_buf[3] == 0.0,
            "-0.0 should roundtrip"
        );
        let expected_subnormal = half::f16::from_f32(src[4]).to_f32();
        assert_eq!(
            f32_buf[4], expected_subnormal,
            "subnormal mismatch: got={}, expected={expected_subnormal}",
            f32_buf[4]
        );
    }

    #[test]
    fn test_exact_4_element_alignment() {
        let src = vec![1.0f32, -2.0, 3.5, -4.25];
        let mut f16_buf = vec![0u16; 4];
        let mut f32_buf = vec![0f32; 4];

        f32_to_f16_bulk(&src, &mut f16_buf);
        f16_to_f32_bulk(&f16_buf, &mut f32_buf);

        for (orig, converted) in src.iter().zip(f32_buf.iter()) {
            let expected = half::f16::from_f32(*orig).to_f32();
            assert!(
                (converted - expected).abs() < 1e-3,
                "Mismatch: orig={}, converted={}, expected={}",
                orig,
                converted,
                expected
            );
        }
    }

    #[test]
    fn test_large_array() {
        let n = 1_048_576;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.001) - 500.0).collect();
        let mut f16_buf = vec![0u16; n];
        let mut f32_buf = vec![0f32; n];

        f32_to_f16_bulk(&src, &mut f16_buf);
        f16_to_f32_bulk(&f16_buf, &mut f32_buf);

        for &idx in &[0, 1, n / 2, n - 2, n - 1] {
            let expected = half::f16::from_f32(src[idx]).to_f32();
            assert!(
                (f32_buf[idx] - expected).abs() < 1e-2,
                "Mismatch at index {}: orig={}, converted={}, expected={}",
                idx,
                src[idx],
                f32_buf[idx],
                expected
            );
        }
    }

    /// Ignored release throughput microbenchmark measuring scalar vs 4-stream NEON
    /// across F32↔F16, F32↔BF16, and fused BF16↔F16 on 16M elements.
    #[test]
    #[ignore = "benchmark"]
    fn bench_neon_convert_throughput() {
        use std::time::Instant;
        let n = 16_777_216usize; // 16M elements (64 MB f32 / 32 MB f16/bf16)
        let src_f32: Vec<f32> = (0..n).map(|i| ((i & 1023) as f32 - 512.0) * 0.01).collect();
        let mut dst_u16 = vec![0u16; n];
        let mut dst_f32 = vec![0.0f32; n];
        let mut dst_u16_b = vec![0u16; n];

        fn time_ms(mut f: impl FnMut()) -> f64 {
            f();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = Instant::now();
                f();
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            best
        }

        let t_f32_f16_scalar = time_ms(|| {
            for (s, d) in src_f32.iter().zip(dst_u16.iter_mut()) {
                *d = half::f16::from_f32(*s).to_bits();
            }
        });
        let t_f32_f16_neon = time_ms(|| f32_to_f16_bulk(&src_f32, &mut dst_u16));
        let t_f16_f32_neon = time_ms(|| f16_to_f32_bulk(&dst_u16, &mut dst_f32));

        let t_f32_bf16_scalar = time_ms(|| {
            for (s, d) in src_f32.iter().zip(dst_u16.iter_mut()) {
                *d = half::bf16::from_f32(*s).to_bits();
            }
        });
        let t_f32_bf16_neon = time_ms(|| f32_to_bf16_bulk(&src_f32, &mut dst_u16));
        let t_bf16_f32_neon = time_ms(|| bf16_to_f32_bulk(&dst_u16, &mut dst_f32));
        let t_bf16_f16_neon = time_ms(|| bf16_to_f16_bulk(&dst_u16, &mut dst_u16_b));
        let t_f16_bf16_neon = time_ms(|| f16_to_bf16_bulk(&dst_u16_b, &mut dst_u16));

        let gelem = |ms: f64| (n as f64) / (ms * 1e-3) / 1e9;
        println!(
            "neon_convert (16M elems): f32->f16 scalar {:.2} Gelem/s vs NEON {:.2} Gelem/s ({:.1}x)",
            gelem(t_f32_f16_scalar),
            gelem(t_f32_f16_neon),
            t_f32_f16_scalar / t_f32_f16_neon
        );
        println!(
            "neon_convert (16M elems): f16->f32 NEON {:.2} Gelem/s ({:.1} GB/s)",
            gelem(t_f16_f32_neon),
            (n * 6) as f64 / (t_f16_f32_neon * 1e-3) / 1e9
        );
        println!(
            "neon_convert (16M elems): f32->bf16 scalar {:.2} Gelem/s vs NEON {:.2} Gelem/s ({:.1}x)",
            gelem(t_f32_bf16_scalar),
            gelem(t_f32_bf16_neon),
            t_f32_bf16_scalar / t_f32_bf16_neon
        );
        println!(
            "neon_convert (16M elems): bf16->f32 NEON {:.2} Gelem/s | bf16->f16 {:.2} Gelem/s | f16->bf16 {:.2} Gelem/s",
            gelem(t_bf16_f32_neon),
            gelem(t_bf16_f16_neon),
            gelem(t_f16_bf16_neon)
        );
    }
}
