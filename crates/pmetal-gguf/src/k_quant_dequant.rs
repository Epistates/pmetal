//! Pure-`std` K-quant block dequantizers (Q2_K to Q8_K) and IEEE-754 `f16` decoding.
//!
//! Every decoder operates on raw little-endian block bytes so it depends neither
//! on struct layout nor on tensor buffer alignment. Arithmetic is formed in the
//! same order as the ggml reference so outputs match bit-for-bit.

/// Block size for all K-quants (256 elements per block).
pub const QK_K: usize = 256;

/// Size of scale encoding for Q4K/Q5K (12 bytes for 8 scales).
pub const K_SCALE_SIZE: usize = 12;

/// Convert an IEEE-754 binary16 bit pattern to `f32`, matching
/// `half::f16::to_f32()` bit-for-bit across all 65,536 `u16` values
/// (including signed zeros, subnormals, infinities, and NaN payloads).
#[inline]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let mag = u32::from(bits & 0x7fff);
    let out = if mag == 0 {
        0
    } else if mag < 0x0400 {
        let e = (mag as u16).leading_zeros() - 6;
        let exp = (127 - 15 - e) << 23;
        let man = (mag << (14 + e)) & 0x007f_ffff;
        exp | man
    } else if mag >= 0x7c00 {
        // Preserve NaN payload while setting the quiet bit; leave Inf untouched.
        let quiet = if mag > 0x7c00 { 0x0040_0000 } else { 0 };
        0x7f80_0000 | quiet | (mag << 13)
    } else {
        (mag << 13) + (112 << 23)
    };
    f32::from_bits(sign | out)
}

/// Extract the 6-bit scale and minimum of sub-block `j` (0..8) from the 12
/// packed bytes of a Q4_K or Q5_K block.
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    let k = j & 3;
    let q0 = q[k];
    let q1 = q[k + 4];
    if j < 4 {
        (q0 & 63, q1 & 63)
    } else {
        let q2 = q[k + 8];
        (
            (q2 & 0x0f) | ((q0 >> 2) & 0x30),
            (q2 >> 4) | ((q1 >> 2) & 0x30),
        )
    }
}

#[inline]
fn read_f16(bytes: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

fn decode_affine_16(out: &mut [f32; 16], q: &[u8], dl: f32, ml: f32, shift: u32, mask: u8) {
    for (o, &b) in out.iter_mut().zip(&q[..16]) {
        *o = dl * f32::from((b >> shift) & mask) - ml;
    }
}

/// Decode one Q2_K block (84 bytes: `scales[16]`, `qs[64]`, `d`, `dmin`).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn dequantize_block_q2_k(block: &[u8; 84], y: &mut [f32; QK_K]) {
    let d = read_f16(block, 80);
    let min = read_f16(block, 82);

    for (sub_idx, out) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let sc = block[sub_idx];
        let dl = d * f32::from(sc & 0x0f);
        let ml = min * f32::from(sc >> 4);
        let q_base = 16 + ((sub_idx >> 3) << 5) + ((sub_idx & 1) << 4);
        let shift = (sub_idx & 6) as u32;
        decode_affine_16(out, &block[q_base..q_base + 16], dl, ml, shift, 3);
    }
}

/// Decode one Q3_K block (110 bytes: `hmask[32]`, `qs[64]`, `scales[12]`, `d`).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn dequantize_block_q3_k(block: &[u8; 110], y: &mut [f32; QK_K]) {
    let d_all = read_f16(block, 108);

    for (sub_idx, out) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let low_sc = (block[96 + (sub_idx & 7)] >> ((sub_idx >> 3) << 2)) & 0x0f;
        let high_sc = (block[104 + (sub_idx & 3)] >> ((sub_idx >> 1) & 6)) & 3;
        let dl = d_all * (i32::from(low_sc | (high_sc << 4)) - 32) as f32;

        let q_base = 32 + ((sub_idx >> 3) << 5) + ((sub_idx & 1) << 4);
        let hm_base = (sub_idx & 1) << 4;
        let shift = (sub_idx & 6) as u32;
        let hm_bit = (sub_idx >> 1) as u32;
        for ((o, &q), &hm) in out
            .iter_mut()
            .zip(&block[q_base..q_base + 16])
            .zip(&block[hm_base..hm_base + 16])
        {
            let low = i32::from((q >> shift) & 3);
            let high_adj = (i32::from((hm >> hm_bit) & 1) - 1) << 2;
            *o = dl * (low + high_adj) as f32;
        }
    }
}

/// Decode one Q4_K block (144 bytes: `d`, `dmin`, `scales[12]`, `qs[128]`).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn dequantize_block_q4_k(block: &[u8; 144], y: &mut [f32; QK_K]) {
    let d = read_f16(block, 0);
    let min = read_f16(block, 2);
    let scales = &block[4..16];

    for (sub_idx, out) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let (sc, mn) = get_scale_min_k4(sub_idx >> 1, scales);
        let dl = d * f32::from(sc);
        let ml = min * f32::from(mn);
        let q_base = 16 + ((sub_idx >> 2) << 5) + ((sub_idx & 1) << 4);
        let shift = ((sub_idx & 2) << 1) as u32;
        decode_affine_16(out, &block[q_base..q_base + 16], dl, ml, shift, 0x0f);
    }
}

/// Decode one Q5_K block (176 bytes: `d`, `dmin`, `scales[12]`, `qh[32]`, `qs[128]`).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn dequantize_block_q5_k(block: &[u8; 176], y: &mut [f32; QK_K]) {
    let d = read_f16(block, 0);
    let min = read_f16(block, 2);
    let scales = &block[4..16];
    let qh = &block[16..48];

    for (sub_idx, out) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let (sc, mn) = get_scale_min_k4(sub_idx, scales);
        let dl = d * f32::from(sc);
        let ml = min * f32::from(mn);
        let q_base = 48 + ((sub_idx >> 1) << 5);
        let shift = ((sub_idx & 1) << 2) as u32;
        for ((o, &b), &h) in out.iter_mut().zip(&block[q_base..q_base + 32]).zip(qh) {
            let hi = ((h >> sub_idx) << 4) & 16;
            *o = dl * f32::from(((b >> shift) & 0x0f) | hi) - ml;
        }
    }
}

/// Decode one Q6_K block (210 bytes: `ql[128]`, `qh[64]`, `scales[16]`, `d`).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn dequantize_block_q6_k(block: &[u8; 210], y: &mut [f32; QK_K]) {
    let d = read_f16(block, 208);

    for (sub_idx, out) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let half = sub_idx >> 3;
        let grp = (sub_idx >> 1) & 3;
        let is_hi = sub_idx & 1;
        let ql_base = (half << 6) + ((grp & 1) << 5) + (is_hi << 4);
        let ql_shift = ((grp >> 1) << 2) as u32;
        let qh_base = 128 + (half << 5) + (is_hi << 4);
        let qh_shift = (grp << 1) as u32;
        let dl = d * f32::from(block[192 + (half << 3) + (grp << 1) + is_hi] as i8);
        for ((o, &ql), &qh) in out
            .iter_mut()
            .zip(&block[ql_base..ql_base + 16])
            .zip(&block[qh_base..qh_base + 16])
        {
            let q = i32::from(((ql >> ql_shift) & 0x0f) | (((qh >> qh_shift) & 3) << 4)) - 32;
            *o = dl * q as f32;
        }
    }
}

/// Decode one Q8_K block (292 bytes: `d: f32`, `qs[256]`, `bsums[16]`).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn dequantize_block_q8_k(block: &[u8; 292], y: &mut [f32; QK_K]) {
    let d = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    for (o, &q) in y.iter_mut().zip(&block[4..260]) {
        *o = d * f32::from(q as i8);
    }
}
