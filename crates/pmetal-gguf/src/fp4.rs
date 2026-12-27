pub(crate) const KVALUES_MXFP4: [i8; 16] =
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Exact IEEE-754 bit patterns for `e8m0_to_fp32_half(x)`.
const E8M0_HALF_BITS: [u32; 256] = {
    let mut table = [0u32; 256];
    table[0] = 0x0020_0000;
    table[1] = 0x0040_0000;
    let mut x = 2usize;
    while x < 256 {
        table[x] = ((x as u32) - 1) << 23;
        x += 1;
    }
    table
};

/// Exact IEEE-754 bit patterns for `ue4m3_to_fp32(x)`, mirrored across bit 7
/// so indexing needs no mask.
///
/// `0x00` and `0x7f` (E4M3FN NaN) decode to `0.0`. Every other code is exact
/// `raw * 0.5` where `raw` is the unsigned E4M3FN value.
const UE4M3_HALF_BITS: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut v = 1usize;
    while v < 127 {
        let exp = (v >> 3) & 0x0f;
        let man = (v & 0x07) as u32;
        let bits = if exp == 0 {
            // subnormal: man * 2^-9 * 0.5 = man * 2^-10
            let shift = 31 - man.leading_zeros(); // highest set bit (0..=2)
            let fp32_exp = (127 - 10 + shift) << 23;
            let fp32_man = (man ^ (1u32 << shift)) << (23 - shift);
            fp32_exp | fp32_man
        } else {
            // normal: (1 + man/8) * 2^(exp - 7) * 0.5 = (1 + man/8) * 2^(exp - 8)
            let fp32_exp = ((127 + exp as i32 - 8) as u32) << 23;
            let fp32_man = man << 20;
            fp32_exp | fp32_man
        };
        table[v] = bits;
        table[v | 0x80] = bits;
        v += 1;
    }
    table
};

/// Exact UE4M3 codes indexed by `(bits - 0x3a80_0000) >> 19`, clamped to slot
/// 299 (`0x7e` for finite values >= 432.0).
const FP32_TO_UE4M3_LUT: [u8; 300] = {
    let mut table = [0u8; 300];
    let mut i = 0usize;
    while i < 299 {
        let bits = 0x3a80_0000u32 + ((i as u32) << 19);
        if bits < 0x3c80_0000 {
            table[i] = if bits >= 0x3c70_0000 {
                8
            } else if bits >= 0x3c50_0000 {
                7
            } else if bits >= 0x3c30_0000 {
                6
            } else if bits >= 0x3c10_0000 {
                5
            } else if bits >= 0x3be0_0000 {
                4
            } else if bits >= 0x3ba0_0000 {
                3
            } else if bits >= 0x3b40_0000 {
                2
            } else {
                1
            };
        } else {
            table[i] = ((bits.wrapping_sub(120 << 23).wrapping_add(1 << 19)) >> 20) as u8;
        }
        i += 1;
    }
    table[299] = 0x7e;
    table
};

#[inline]
pub(crate) fn e8m0_to_fp32_half(x: u8) -> f32 {
    f32::from_bits(E8M0_HALF_BITS[x as usize])
}

#[inline]
pub(crate) fn ue4m3_to_fp32(x: u8) -> f32 {
    // E4M3FN unsigned scale: bit 7 is unused/sign in signed E4M3FN; 0x00 and
    // 0x7f (NaN) decode to 0.0.
    f32::from_bits(UE4M3_HALF_BITS[x as usize])
}

#[inline]
pub(crate) fn fp32_to_ue4m3(x: f32) -> u8 {
    let bits = x.to_bits();
    let idx = bits.wrapping_sub(0x3a80_0000);
    let slot = (idx >> 19).min(299) as usize;
    let code = FP32_TO_UE4M3_LUT[slot];
    // 0x3a7f_ffff * 512.0 + 0.5 rounds to 1.0 under round-to-nearest-even.
    if bits == 0x3a7f_ffff {
        1
    } else if idx >= 0x4500_0000 {
        0
    } else {
        code
    }
}

#[inline]
pub(crate) fn best_index_mxfp4(value: f32, scale: f32) -> u8 {
    const POS_Q: [f32; 7] = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];
    // Negating both `value` and `scale` leaves `|q * scale - value|` bit-identical,
    // and flipping `value` picks the negative half (`index | 8`).
    let neg = ((value.to_bits() ^ scale.to_bits()) >> 31) as u8;
    let s = scale.abs();
    let v = value.abs();
    let mut best_index = 0u8;
    let mut best_error = v;

    let mut i = 0usize;
    while i < 7 {
        let error = (POS_Q[i] * s - v).abs();
        if error < best_error {
            best_index = (i as u8) + 1;
            best_error = error;
        }
        i += 1;
    }

    if best_index == 0 {
        0
    } else {
        best_index | (neg << 3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ue4m3_exp15_octave_does_not_clamp_below_448() {
        // E4M3FN exp=15 holds 256, 288, 320, 352, 384, 416, 448 (man 0..=6).
        // ue4m3_to_fp32 divides by 2 (MX/NVFP4 scale factor convention).
        for &(val, expected_code) in &[
            (256.0f32, 0x78u8),
            (288.0, 0x79),
            (320.0, 0x7a),
            (352.0, 0x7b),
            (384.0, 0x7c),
            (416.0, 0x7d),
            (448.0, 0x7e),
        ] {
            let code = fp32_to_ue4m3(val);
            assert_eq!(code, expected_code, "val={val}");
            assert!((ue4m3_to_fp32(code) * 2.0 - val).abs() < 1e-4);
        }
        // Values above 448 clamp to 0x7e (never 0x7f NaN).
        assert_eq!(fp32_to_ue4m3(1000.0), 0x7e);
        // Bit 7 set is masked cleanly.
        assert_eq!(ue4m3_to_fp32(0xff), 0.0);
    }
}
