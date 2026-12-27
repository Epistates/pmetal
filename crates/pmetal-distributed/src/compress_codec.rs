//! Pure-`std` gradient compression, decompression, and error-feedback codec.
//!
//! Provides IEEE-754 `f16`/`bf16` round-to-nearest-even conversions,
//! TopK/Random/FP16/BF16/INT8/OneBit compression and additive decompression,
//! and error-feedback residual updates with zero external dependencies.

use std::borrow::Cow;

/// Largest finite IEEE-754 binary16 value (`0x7BFF`).
pub const F16_MAX_F32: f32 = 65_504.0;

/// Clamp a sparsification ratio or probability into `(0, 1]`.
///
/// Non-finite values map to `1.0` ("keep everything") so invalid settings
/// can only cost bandwidth, never drop the whole gradient.
#[inline]
pub fn clamp_fraction(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(f32::MIN_POSITIVE, 1.0)
    } else {
        1.0
    }
}

/// Convert `f32` to IEEE-754 binary16 (`u16` bits) using round-to-nearest-even,
/// matching `half::f16::from_f32` bit-for-bit.
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let x = value.to_bits();
    let sign = x & 0x8000_0000u32;
    let exp = x & 0x7F80_0000u32;
    let man = x & 0x007F_FFFFu32;

    if exp == 0x7F80_0000u32 {
        let nan_bit = if man == 0 { 0 } else { 0x0200u32 };
        return ((sign >> 16) | 0x7C00u32 | nan_bit | (man >> 13)) as u16;
    }

    let half_sign = sign >> 16;
    let unbiased_exp = ((exp >> 23) as i32) - 127;
    let half_exp = unbiased_exp + 15;

    if half_exp >= 0x1F {
        return (half_sign | 0x7C00u32) as u16;
    }

    if half_exp <= 0 {
        if 14 - half_exp > 24 {
            return half_sign as u16;
        }
        let man = man | 0x0080_0000u32;
        let mut half_man = man >> (14 - half_exp);
        let round_bit = 1u32 << (13 - half_exp);
        if (man & round_bit) != 0 && (man & (3 * round_bit - 1)) != 0 {
            half_man += 1;
        }
        return (half_sign | half_man) as u16;
    }

    let half_exp = (half_exp as u32) << 10;
    let half_man = man >> 13;
    let round_bit = 0x0000_1000u32;
    if (man & round_bit) != 0 && (man & (3 * round_bit - 1)) != 0 {
        ((half_sign | half_exp | half_man) + 1) as u16
    } else {
        (half_sign | half_exp | half_man) as u16
    }
}

/// Convert IEEE-754 binary16 (`u16` bits) to `f32`, matching
/// `half::f16::to_f32` bit-for-bit.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    if bits & 0x7FFFu16 == 0 {
        return f32::from_bits((bits as u32) << 16);
    }

    let half_sign = (bits & 0x8000u16) as u32;
    let half_exp = (bits & 0x7C00u16) as u32;
    let half_man = (bits & 0x03FFu16) as u32;

    if half_exp == 0x7C00u32 {
        return if half_man == 0 {
            f32::from_bits((half_sign << 16) | 0x7F80_0000u32)
        } else {
            f32::from_bits((half_sign << 16) | 0x7FC0_0000u32 | (half_man << 13))
        };
    }

    let sign = half_sign << 16;
    let unbiased_exp = ((half_exp as i32) >> 10) - 15;

    if half_exp == 0 {
        let e = (half_man as u16).leading_zeros() - 6;
        let exp = (127 - 15 - e) << 23;
        let man = (half_man << (14 + e)) & 0x007F_FFFFu32;
        return f32::from_bits(sign | exp | man);
    }

    let exp = ((unbiased_exp + 127) as u32) << 23;
    let man = (half_man & 0x03FFu32) << 13;
    f32::from_bits(sign | exp | man)
}

/// Convert `f32` to brain float16 (`u16` bits) using round-to-nearest-even,
/// matching `half::bf16::from_f32` bit-for-bit.
#[inline]
pub fn f32_to_bf16(value: f32) -> u16 {
    let x = value.to_bits();
    if x & 0x7FFF_FFFFu32 > 0x7F80_0000u32 {
        return ((x >> 16) | 0x0040u32) as u16;
    }

    let round_bit = 0x0000_8000u32;
    if (x & round_bit) != 0 && (x & (3 * round_bit - 1)) != 0 {
        (x >> 16) as u16 + 1
    } else {
        (x >> 16) as u16
    }
}

/// Convert brain float16 (`u16` bits) to `f32`, matching
/// `half::bf16::to_f32` bit-for-bit.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    if bits & 0x7FFFu16 > 0x7F80u16 {
        f32::from_bits(((bits as u32) | 0x0040u32) << 16)
    } else {
        f32::from_bits((bits as u32) << 16)
    }
}

/// SplitMix64: a small, well-distributed generator so masks are reproducible
/// from a seed and differ between ranks given different seeds.
#[derive(Clone, Copy)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Create a generator matching `GradientCompressor::with_seed`.
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x5DEE_CE66_D1CE_4E5B)
    }

    /// Next 64-bit pseudorandom word.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

const STACK_SCRATCH_ELEMS: usize = 2048;

/// Top-K sparsification: the `k` largest magnitudes, ties going to the
/// lower index, in O(n) expected time.
pub fn compress_topk(gradients: &[f32], ratio: f32) -> (Vec<u32>, Vec<f32>) {
    let n = gradients.len();
    let k = ((n as f64 * f64::from(ratio)) as usize).max(1).min(n);
    if k == n {
        return ((0..n as u32).collect(), gradients.to_vec());
    }
    let by_magnitude = |a: &u32, b: &u32| {
        let (x, y) = (gradients[*a as usize].abs(), gradients[*b as usize].abs());
        // Larger first; NaN counts as largest so a poisoned gradient is
        // sent, not silently dropped; equal magnitudes go lower index first.
        y.total_cmp(&x).then(a.cmp(b))
    };
    if n <= STACK_SCRATCH_ELEMS {
        let mut order = [0u32; STACK_SCRATCH_ELEMS];
        for (i, slot) in order[..n].iter_mut().enumerate() {
            *slot = i as u32;
        }
        let slice = &mut order[..n];
        slice.select_nth_unstable_by(k - 1, by_magnitude);
        let top = &mut slice[..k];
        top.sort_unstable();
        let mut indices = Vec::with_capacity(k);
        let mut values = Vec::with_capacity(k);
        for &idx in top.iter() {
            indices.push(idx);
            values.push(gradients[idx as usize]);
        }
        return (indices, values);
    }
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.select_nth_unstable_by(k - 1, by_magnitude);
    let top = &mut order[..k];
    top.sort_unstable();
    let mut indices = Vec::with_capacity(k);
    let mut values = Vec::with_capacity(k);
    for &idx in top.iter() {
        indices.push(idx);
        values.push(gradients[idx as usize]);
    }
    (indices, values)
}

/// Random sparsification. `rescale` makes the kept values `1/p` times
/// larger so the expectation is the input; with error feedback the
/// residual already restores what was skipped, so it is off.
pub fn compress_random(
    gradients: &[f32],
    probability: f32,
    rescale: bool,
    rng: &mut SplitMix64,
) -> (Vec<u32>, Vec<f32>) {
    let p = f64::from(probability);
    let factor = if rescale { (1.0 / p) as f32 } else { 1.0 };
    let saved = *rng;
    let mut kept = 0usize;
    for &val in gradients {
        if rng.next_unit() < p || !val.is_finite() {
            kept += 1;
        }
    }
    if kept == 0 {
        return (Vec::new(), Vec::new());
    }
    *rng = saved;
    let mut indices = Vec::with_capacity(kept);
    let mut values = Vec::with_capacity(kept);
    for (i, &val) in gradients.iter().enumerate() {
        if rng.next_unit() < p || !val.is_finite() {
            indices.push(i as u32);
            values.push(val * factor);
        }
    }
    (indices, values)
}

/// FP16 quantization, saturating finite values to `[-F16_MAX_F32, F16_MAX_F32]`.
pub fn compress_fp16(gradients: &[f32]) -> Vec<u16> {
    gradients
        .iter()
        .map(|&x| {
            let clamped = if x.is_finite() {
                x.clamp(-F16_MAX_F32, F16_MAX_F32)
            } else {
                x
            };
            f32_to_f16(clamped)
        })
        .collect()
}

/// BF16 quantization.
pub fn compress_bf16(gradients: &[f32]) -> Vec<u16> {
    gradients.iter().map(|&x| f32_to_bf16(x)).collect()
}

/// INT8 quantization with a single tensor-wide scale.
///
/// Any non-finite element poisons the scale to `NaN` so it reaches receivers.
pub fn compress_int8(gradients: &[f32]) -> (Vec<i8>, f32) {
    let max_abs = gradients.iter().fold(0.0f32, |a, x| a.max(x.abs()));
    let poisoned = gradients.iter().any(|x| !x.is_finite());
    let scale = if poisoned {
        f32::NAN
    } else if max_abs == 0.0 {
        1.0
    } else {
        max_abs / 127.0
    };
    let data = gradients
        .iter()
        .map(|&x| (x / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (data, scale)
}

/// 1-bit sign quantization with mean-magnitude scale.
///
/// Any non-finite element poisons the scale to `NaN` and clears the sign bits.
pub fn compress_onebit(gradients: &[f32]) -> (Vec<u8>, f32) {
    let poisoned = gradients.iter().any(|x| !x.is_finite());
    let mut signs = vec![0u8; gradients.len().div_ceil(8)];
    let scale = if poisoned {
        f32::NAN
    } else {
        for (i, &val) in gradients.iter().enumerate() {
            if val > 0.0 {
                signs[i / 8] |= 1 << (i % 8);
            }
        }
        // Accumulate in f64 to avoid overflow on large finite gradients.
        (gradients.iter().map(|x| f64::from(x.abs())).sum::<f64>() / gradients.len().max(1) as f64)
            as f32
    };
    (signs, scale)
}

/// Add full-precision values into `out`.
pub fn add_full_to(values: &[f32], out: &mut [f32]) {
    out.iter_mut().zip(values).for_each(|(o, x)| *o += x);
}

/// Add sparse values into `out`, ignoring indices past `out.len()`.
pub fn add_sparse_to(indices: &[u32], values: &[f32], out: &mut [f32]) {
    for (&idx, &val) in indices.iter().zip(values) {
        if let Some(slot) = out.get_mut(idx as usize) {
            *slot += val;
        }
    }
}

/// Add FP16-quantized values into `out`.
pub fn add_fp16_to(values: &[u16], out: &mut [f32]) {
    out.iter_mut()
        .zip(values)
        .for_each(|(o, &x)| *o += f16_to_f32(x));
}

/// Add BF16-quantized values into `out`.
pub fn add_bf16_to(values: &[u16], out: &mut [f32]) {
    out.iter_mut()
        .zip(values)
        .for_each(|(o, &x)| *o += bf16_to_f32(x));
}

/// Add INT8-quantized values into `out`.
pub fn add_int8_to(data: &[i8], scale: f32, out: &mut [f32]) {
    out.iter_mut()
        .zip(data)
        .for_each(|(o, &x)| *o += f32::from(x) * scale);
}

/// Add 1-bit quantized values into `out`.
pub fn add_onebit_to(signs: &[u8], scale: f32, out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        let positive = signs.get(i / 8).is_some_and(|b| (b >> (i % 8)) & 1 == 1);
        *o += if positive { scale } else { -scale };
    }
}

/// Fold a previous error-feedback residual into `gradients`.
///
/// If the previous residual has a different length it is discarded and its
/// `(old_len, new_len)` pair is returned so the caller can log a warning.
pub fn fold_error_feedback<'a>(
    gradients: &'a [f32],
    previous: Option<Vec<f32>>,
) -> (Cow<'a, [f32]>, Option<(usize, usize)>) {
    let Some(mut error) = previous else {
        return (Cow::Borrowed(gradients), None);
    };
    if error.len() == gradients.len() {
        error.iter_mut().zip(gradients).for_each(|(e, g)| *e += g);
        (Cow::Owned(error), None)
    } else {
        let mismatch = (error.len(), gradients.len());
        (Cow::Borrowed(gradients), Some(mismatch))
    }
}

/// Compute the next error-feedback residual: `working - reconstructed`.
pub fn update_error_feedback<F>(working: Cow<'_, [f32]>, add_sent: F) -> Vec<f32>
where
    F: FnOnce(&mut [f32]),
{
    let mut residual = working.into_owned();
    let n = residual.len();
    if n <= STACK_SCRATCH_ELEMS {
        let mut sent = [0.0f32; STACK_SCRATCH_ELEMS];
        let buf = &mut sent[..n];
        add_sent(buf);
        residual
            .iter_mut()
            .zip(buf.iter())
            .for_each(|(r, s)| *r -= s);
    } else {
        let mut sent = vec![0.0f32; n];
        add_sent(&mut sent);
        residual.iter_mut().zip(&sent).for_each(|(r, s)| *r -= s);
    }
    residual
}
