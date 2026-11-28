pub(crate) const KVALUES_MXFP4: [i8; 16] =
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[inline]
pub(crate) fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000u32 << x
    } else {
        (u32::from(x) - 1) << 23
    };
    f32::from_bits(bits)
}

#[inline]
pub(crate) fn ue4m3_to_fp32(x: u8) -> f32 {
    // E4M3FN unsigned scale: bit 7 is unused/sign in signed E4M3FN; 0x00 and
    // 0x7f (NaN) decode to 0.0.
    let v = x & 0x7f;
    if v == 0 || v == 0x7f {
        return 0.0;
    }

    let exp = ((v >> 3) & 0x0f) as i32;
    let man = (v & 0x07) as i32;
    let raw = if exp == 0 {
        man as f32 * 2.0f32.powi(-9)
    } else {
        (1.0 + man as f32 / 8.0) * 2.0f32.powi(exp - 7)
    };
    raw * 0.5
}

#[inline]
pub(crate) fn fp32_to_ue4m3(mut x: f32) -> u8 {
    if x <= 0.0 || !x.is_finite() {
        return 0;
    }
    if x > 448.0 {
        x = 448.0;
    }

    let bits = x.to_bits();
    let fp32_exp = ((bits >> 23) & 0xff) as i32 - 127;
    let fp32_man = ((bits >> 20) & 0x07) as i32;
    let mut ue4m3_exp = fp32_exp + 7;

    if ue4m3_exp <= 0 {
        let man = (x * 512.0 + 0.5) as i32;
        if man > 7 {
            // Rounds up to smallest normal (exp = 1, man = 0)
            return 1 << 3;
        }
        if man < 1 {
            return 0;
        }
        return man as u8;
    }
    if ue4m3_exp > 15 {
        return 0x7e;
    }

    let round_bit = ((bits >> 19) & 1) as i32;
    let mut ue4m3_man = fp32_man + round_bit;
    if ue4m3_man > 7 {
        ue4m3_man = 0;
        ue4m3_exp += 1;
    }
    // E4M3FN reserves exp=15, man=7 (0x7f) for NaN; max finite value is 0x7e (448.0).
    if ue4m3_exp > 15 || (ue4m3_exp == 15 && ue4m3_man >= 7) {
        return 0x7e;
    }

    ((ue4m3_exp << 3) | ue4m3_man) as u8
}

#[inline]
pub(crate) fn best_index_mxfp4(value: f32, scale: f32) -> u8 {
    let mut best_index = 0usize;
    let mut best_error = (KVALUES_MXFP4[0] as f32 * scale - value).abs();

    for (index, quant) in KVALUES_MXFP4.iter().enumerate().skip(1) {
        let error = (*quant as f32 * scale - value).abs();
        if error < best_error {
            best_index = index;
            best_error = error;
        }
    }

    best_index as u8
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
