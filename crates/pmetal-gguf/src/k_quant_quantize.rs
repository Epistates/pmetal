//! Pure-`std` K-quant block quantizers (Q2_K to Q8_K), the reference scale
//! searches they are built from, and IEEE-754 `f32` to `f16` encoding.
//!
//! Every quantizer writes raw little-endian block bytes, so it depends neither
//! on struct layout nor on buffer alignment. The algorithms follow the ggml
//! reference quantizers index for index, and `f32_to_f16` rounds to nearest,
//! ties to even, exactly like `half::f16::from_f32`, so the emitted bytes are
//! identical to the reference.
//!
//! Each `quantize_*` quantizes whole blocks of one row: `x` holds the values,
//! `qw` (when present) the importance of the same columns, `out` the bytes.
//! Without importance the sub-block scales are fitted to the plain (lightly
//! self-weighted) squared error; with it, to the importance-weighted error,
//! and the sub-block scales are then jointly re-quantized under the importance
//! of each sub-block.

// The quantizers follow the reference algorithms index for index; rewriting their
// loops as iterator chains over several parallel arrays would obscure that.
#![allow(clippy::needless_range_loop)]

/// Block size for all K-quants (256 elements per block).
const QK_K: usize = 256;

/// Size of the packed scale encoding of Q4_K and Q5_K (8 scales, 8 minimums).
const K_SCALE_SIZE: usize = 12;

/// Smallest magnitude treated as non-zero when scaling a group.
pub(crate) const GROUP_MAX_EPS: f32 = 1e-15;

// =============================================================================
// IEEE-754 binary16 conversion
// =============================================================================

/// Convert `f32` to the bits of the nearest IEEE-754 binary16 value, rounding
/// ties to even, matching `half::f16::from_f32` bit for bit: overflow goes to
/// a signed infinity, underflow to a signed subnormal or zero, and a NaN keeps
/// its sign and top payload bits with the quiet bit set.
pub(crate) fn f32_to_f16(value: f32) -> u16 {
    let x = value.to_bits();
    let sign = (x & 0x8000_0000) >> 16;
    let exp = x & 0x7F80_0000;
    let man = x & 0x007F_FFFF;

    if exp == 0x7F80_0000 {
        let nan_bit = if man == 0 { 0 } else { 0x0200 };
        return (sign | 0x7C00 | nan_bit | (man >> 13)) as u16;
    }

    let half_exp = (exp >> 23) as i32 - 127 + 15;
    if half_exp >= 0x1F {
        return (sign | 0x7C00) as u16;
    }

    if half_exp <= 0 {
        if 14 - half_exp > 24 {
            return sign as u16;
        }
        let man = man | 0x0080_0000;
        let mut half_man = man >> (14 - half_exp);
        let round_bit = 1u32 << (13 - half_exp);
        if (man & round_bit) != 0 && (man & (3 * round_bit - 1)) != 0 {
            half_man += 1;
        }
        return (sign | half_man) as u16;
    }

    let half_exp = (half_exp as u32) << 10;
    let half_man = man >> 13;
    let round_bit = 0x0000_1000u32;
    if (man & round_bit) != 0 && (man & (3 * round_bit - 1)) != 0 {
        // A carry out of the mantissa correctly bumps the exponent (or
        // overflows to infinity).
        ((sign | half_exp | half_man) + 1) as u16
    } else {
        (sign | half_exp | half_man) as u16
    }
}

const fn f16_to_f32_bits(bits: u16) -> u32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let mag = (bits & 0x7FFF) as u32;
    let out = if mag == 0 {
        0
    } else if mag < 0x0400 {
        let e = (mag as u16).leading_zeros() - 6;
        ((127 - 15 - e) << 23) | ((mag << (14 + e)) & 0x007F_FFFF)
    } else if mag >= 0x7C00 {
        let quiet = if mag > 0x7C00 { 0x0040_0000 } else { 0 };
        0x7F80_0000 | quiet | (mag << 13)
    } else {
        (mag << 13) + (112 << 23)
    };
    sign | out
}

/// Convert IEEE-754 binary16 bits to `f32` exactly, matching
/// `half::f16::to_f32` (NaNs keep their payload with the quiet bit set).
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    f32::from_bits(f16_to_f32_bits(bits))
}

// =============================================================================
// Shared numeric helpers (the reference quantizers' building blocks)
// =============================================================================

/// Round to nearest, ties to even (the reference's `nearest_int`).
#[inline(always)]
pub(crate) fn nearest_int(v: f32) -> i32 {
    v.round_ties_even() as i32
}

/// Scale for a symmetric quantization with levels `-nmax..nmax-1` (stored
/// biased by `nmax` in `l`), found by weighted least squares over a small
/// neighbourhood of candidate scales.
///
/// `rmse_type` selects the weights when `qw` is `None`: 1 is `x^2`, 2 is
/// uniform, 3 is `|x|`, anything else `sqrt(|x|)`; a negative value returns
/// early with a blend of the two scale estimates. 0 skips the search.
pub(crate) fn make_qx_quants(
    nmax: i32,
    x: &[f32],
    l: &mut [i8],
    rmse_type: i32,
    qw: Option<&[f32]>,
) -> f32 {
    let n = x.len();
    let mut max = 0.0f32;
    let mut amax = 0.0f32;
    for &v in x {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    if amax < GROUP_MAX_EPS {
        l[..n].fill(0);
        return 0.0;
    }
    let mut iscale = -(nmax as f32) / max;
    if rmse_type == 0 {
        for i in 0..n {
            let q = nearest_int(iscale * x[i]);
            l[i] = (nmax + q.clamp(-nmax, nmax - 1)) as i8;
        }
        return 1.0 / iscale;
    }
    let (rmse_type, return_early) = if rmse_type < 0 {
        (-rmse_type, true)
    } else {
        (rmse_type, false)
    };
    let weight = |i: usize| -> f32 {
        if let Some(qw) = qw {
            qw[i]
        } else {
            match rmse_type {
                1 => x[i] * x[i],
                2 => 1.0,
                3 => x[i].abs(),
                _ => x[i].abs().sqrt(),
            }
        }
    };
    let mut sumlx = 0.0f32;
    let mut suml2 = 0.0f32;
    for i in 0..n {
        let q = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
        l[i] = (q + nmax) as i8;
        let w = weight(i);
        sumlx += w * x[i] * q as f32;
        suml2 += w * (q * q) as f32;
    }
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    if return_early {
        return if suml2 > 0.0 {
            0.5 * (scale + 1.0 / iscale)
        } else {
            1.0 / iscale
        };
    }
    let mut best = scale * sumlx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(nmax as f32 + 0.1 * is as f32) / max;
        sumlx = 0.0;
        suml2 = 0.0;
        for i in 0..n {
            let q = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
            let w = weight(i);
            sumlx += w * x[i] * q as f32;
            suml2 += w * (q * q) as f32;
        }
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for i in 0..n {
                let q = nearest_int(iscale * x[i]);
                l[i] = (nmax + q.clamp(-nmax, nmax - 1)) as i8;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

/// Scale for Q3_K's 3-bit sub-blocks (`l` is stored biased by `nmax`).
pub(crate) fn make_q3_quants(nmax: i32, x: &[f32], l: &mut [i8], do_rmse: bool) -> f32 {
    let n = x.len();
    let mut max = 0.0f32;
    let mut amax = 0.0f32;
    for &v in x {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    if amax < GROUP_MAX_EPS {
        l[..n].fill(0);
        return 0.0;
    }
    let iscale = -(nmax as f32) / max;
    if do_rmse {
        let mut sumlx = 0.0f32;
        let mut suml2 = 0.0f32;
        for i in 0..n {
            let q = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
            l[i] = q as i8;
            let w = x[i] * x[i];
            sumlx += w * x[i] * q as f32;
            suml2 += w * (q * q) as f32;
        }
        for _ in 0..5 {
            let mut n_changed = 0;
            for i in 0..n {
                let w = x[i] * x[i];
                let li = i32::from(l[i]);
                let mut slx = sumlx - w * x[i] * li as f32;
                if slx > 0.0 {
                    let mut sl2 = suml2 - w * (li * li) as f32;
                    let new_l = nearest_int(x[i] * sl2 / slx).clamp(-nmax, nmax - 1);
                    if new_l != li {
                        slx += w * x[i] * new_l as f32;
                        sl2 += w * (new_l * new_l) as f32;
                        if sl2 > 0.0 && slx * slx * suml2 > sumlx * sumlx * sl2 {
                            l[i] = new_l as i8;
                            sumlx = slx;
                            suml2 = sl2;
                            n_changed += 1;
                        }
                    }
                }
            }
            if n_changed == 0 {
                break;
            }
        }
        for v in l[..n].iter_mut() {
            *v += nmax as i8;
        }
        return sumlx / suml2;
    }
    for i in 0..n {
        let q = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
        l[i] = (q + nmax) as i8;
    }
    1.0 / iscale
}

/// How [`make_qkx2_quants`] searches for the best scale: `nstep + 1`
/// candidates `(rmin + rdelta * k + nmax) / range`, scored by squared error
/// or, with `use_mad`, absolute error.
#[derive(Clone, Copy)]
pub(crate) struct ScaleSearch {
    pub rmin: f32,
    pub rdelta: f32,
    pub nstep: i32,
    pub use_mad: bool,
}

impl ScaleSearch {
    /// The finer search the reference uses when an importance vector is given.
    pub const IMPORTANCE: Self = Self {
        rmin: -0.9,
        rdelta: 0.05,
        nstep: 36,
        use_mad: false,
    };
}

/// Scale and minimum for an unsigned `0..=nmax` quantization with an offset:
/// `x ~ scale * l - min_out`. Searches `nstep + 1` candidate scales from
/// `rmin` in steps of `rdelta` (relative to `nmax`) and keeps the one with the
/// least weighted error (squared, or absolute with `use_mad`).
///
/// Returns `(scale, min_out)`; `l` receives the quantized values and `laux`
/// is scratch of the same length.
/// Weighted error of `scale * q + min` against `x` (absolute if `use_mad`,
/// squared otherwise).
fn weighted_error(
    x: &[f32],
    weights: &[f32],
    l: &[u8],
    scale: f32,
    min: f32,
    use_mad: bool,
) -> f32 {
    let mut total = 0.0f32;
    for i in 0..x.len() {
        let diff = scale * f32::from(l[i]) + min - x[i];
        let e = if use_mad { diff.abs() } else { diff * diff };
        total += weights[i] * e;
    }
    total
}

/// Fill `weights` with `qw * sqrt(sigma2 + x^2)` and return their sum.
fn fill_importance_weights(x: &[f32], qw: &[f32], sigma2: f32, weights: &mut [f32]) -> f32 {
    let n = weights.len();
    let x = &x[..n];
    let qw = &qw[..n];
    let mut sum = 0.0f32;
    for i in 0..n {
        let v = x[i];
        let w = qw[i] * (sigma2 + v * v).sqrt();
        weights[i] = w;
        sum += w;
    }
    sum
}

/// Quantize `x` using an importance-weighted search for scale and minimum.
pub(crate) fn make_qkx2_quants(
    nmax: i32,
    x: &[f32],
    weights: &[f32],
    l: &mut [u8],
    laux: &mut [u8],
    search: ScaleSearch,
) -> (f32, f32) {
    let ScaleSearch {
        rmin,
        rdelta,
        nstep,
        use_mad,
    } = search;
    let n = x.len();
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        let xi = x[i];
        if xi < min {
            min = xi;
        }
        if xi > max {
            max = xi;
        }
        sum_w += weights[i];
        sum_x += weights[i] * xi;
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max <= min {
        l[..n].fill(0);
        return (0.0, -min);
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    for i in 0..n {
        l[i] = nearest_int(iscale * (x[i] - min)).clamp(0, nmax) as u8;
    }
    let mut best_mad = weighted_error(x, weights, &l[..n], scale, min, use_mad);
    if nstep < 1 {
        return (scale, -min);
    }
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let mut sum_l = 0.0f32;
        let mut sum_l2 = 0.0f32;
        let mut sum_xl = 0.0f32;
        for i in 0..n {
            let q = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            laux[i] = q as u8;
            let w = weights[i];
            let qf = q as f32;
            sum_l += w * qf;
            sum_l2 += w * (q * q) as f32;
            sum_xl += w * qf * x[i];
        }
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
            let mad = weighted_error(x, weights, &laux[..n], this_scale, this_min, use_mad);
            if mad < best_mad {
                l[..n].copy_from_slice(&laux[..n]);
                best_mad = mad;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale.max(0.0), (-min).max(0.0))
}

/// Quantize non-negative values `x` (the sub-block scales or minimums of a
/// K-quant super-block) to `0..=nmax` with a shared scale, weighting each
/// by `quant_weights`; returns the scale.
/// Weighted squared error of quantizing `x` with inverse scale `iscale_is`
/// clamped to `nmax`.
fn qp_mse(x: &[f32], quant_weights: &[f32], iscale_is: f32, nmax: i32) -> f32 {
    let scale_is = 1.0 / iscale_is;
    let mut mse = 0.0f32;
    for i in 0..x.len() {
        let q = nearest_int(iscale_is * x[i]).clamp(0, nmax);
        let diff = x[i] - scale_is * q as f32;
        mse += quant_weights[i] * diff * diff;
    }
    mse
}

pub(crate) fn make_qp_quants(nmax: i32, x: &[f32], l: &mut [u8], quant_weights: &[f32]) -> f32 {
    let n = x.len();
    let l = &mut l[..n];
    let quant_weights = &quant_weights[..n];
    let max = x.iter().fold(0.0f32, |m, &v| m.max(v));
    if max == 0.0 {
        l.fill(0);
        return 0.0;
    }
    let mut iscale = nmax as f32 / max;
    let init_scale = 1.0 / iscale;
    let mut best_mse = f32::INFINITY;
    for is in -4..=4 {
        let iscale_is = (0.1 * is as f32 + nmax as f32) / max;
        let mse = qp_mse(x, quant_weights, iscale_is, nmax);
        if mse < best_mse {
            best_mse = mse;
            iscale = iscale_is;
        }
    }
    let mut sumlx = 0.0f32;
    let mut suml2 = 0.0f32;
    for i in 0..n {
        let q = nearest_int(iscale * x[i]).clamp(0, nmax);
        l[i] = q as u8;
        let wi = quant_weights[i];
        sumlx += wi * x[i] * q as f32;
        suml2 += wi * (q * q) as f32;
    }
    for _ in 0..5 {
        let mut n_changed = 0;
        for i in 0..n {
            let wi = quant_weights[i];
            let xi = x[i];
            let li = i32::from(l[i]);
            let mut slx = sumlx - wi * xi * li as f32;
            let mut sl2 = suml2 - wi * (li * li) as f32;
            if slx > 0.0 && sl2 > 0.0 {
                let new_l = nearest_int(xi * sl2 / slx).clamp(0, nmax);
                if new_l != li {
                    slx += wi * xi * new_l as f32;
                    sl2 += wi * (new_l * new_l) as f32;
                    if slx * slx * suml2 > sumlx * sumlx * sl2 {
                        l[i] = new_l as u8;
                        sumlx = slx;
                        suml2 = sl2;
                        n_changed += 1;
                    }
                }
            }
        }
        if n_changed == 0 {
            break;
        }
    }
    if suml2 > 0.0 {
        sumlx / suml2
    } else {
        init_scale
    }
}

// =============================================================================
// K-quant block quantizers
// =============================================================================

/// Extract the 6-bit scale and minimum of sub-block `j` (0..8) from the 12
/// packed bytes of a Q4_K or Q5_K block.
#[inline]
fn scale_min_k4(j: usize, q: &[u8; K_SCALE_SIZE]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Pack eight 6-bit scales and eight 6-bit minimums into the 12-byte layout
/// of Q4_K and Q5_K.
fn pack_scales_k4(ls: &[u8; 8], lm: &[u8; 8], out: &mut [u8; K_SCALE_SIZE]) {
    for j in 0..8 {
        let s = ls[j] & 0x3f;
        let m = lm[j] & 0x3f;
        if j < 4 {
            out[j] = s;
            out[j + 4] = m;
        } else {
            out[j + 4] = (s & 0x0f) | ((m & 0x0f) << 4);
            out[j - 4] |= (s >> 4) << 6;
            out[j] |= (m >> 4) << 6;
        }
    }
}

/// Fit the eight 32-element sub-blocks of a Q4_K / Q5_K block (`nmax` = 15 or
/// 31). Returns the quantized values, the `f16` bits of `d` and `dmin`, and
/// the packed scales.
fn fit_k_block_45(
    x: &[f32],
    qw: Option<&[f32]>,
    nmax: i32,
) -> ([u8; QK_K], u16, u16, [u8; K_SCALE_SIZE]) {
    let mut l = [0u8; QK_K];
    let mut laux = [0u8; 32];
    let mut scales = [0.0f32; 8];
    let mut mins = [0.0f32; 8];
    let mut packed = [0u8; K_SCALE_SIZE];
    let (mut ls, mut lm) = ([0u8; 8], [0u8; 8]);
    let (d_h, dmin_h);

    let x_chunks = x.as_chunks::<32>().0;
    let l_chunks = l.as_chunks_mut::<32>().0;
    if let Some(qw) = qw {
        let sigma2 = 2.0 * x.iter().map(|v| v * v).sum::<f32>() / QK_K as f32;
        let mut sw = [0.0f32; 8];
        for j in 0..8 {
            let mut weights = [0.0f32; 32];
            sw[j] = fill_importance_weights(
                &x_chunks[j],
                &qw[32 * j..32 * j + 32],
                sigma2,
                &mut weights,
            );
            (scales[j], mins[j]) = make_qkx2_quants(
                nmax,
                &x_chunks[j],
                &weights,
                &mut l_chunks[j],
                &mut laux,
                ScaleSearch::IMPORTANCE,
            );
        }
        let d_block = make_qp_quants(63, &scales, &mut ls, &sw);
        let m_block = make_qp_quants(63, &mins, &mut lm, &sw);
        d_h = f32_to_f16(d_block);
        dmin_h = f32_to_f16(m_block);
    } else {
        let (rmin, nstep) = if nmax == 15 { (-1.0, 20) } else { (-0.5, 15) };
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for j in 0..8 {
            let xs = &x_chunks[j];
            let av_x = (xs.iter().map(|v| v * v).sum::<f32>() / 32.0).sqrt();
            let mut weights = [0.0f32; 32];
            for i in 0..32 {
                weights[i] = av_x + xs[i].abs();
            }
            (scales[j], mins[j]) = make_qkx2_quants(
                nmax,
                xs,
                &weights,
                &mut l_chunks[j],
                &mut laux,
                ScaleSearch {
                    rmin,
                    rdelta: 0.1,
                    nstep,
                    use_mad: false,
                },
            );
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
            ls[j] = nearest_int(inv_scale * scales[j]).clamp(0, 63) as u8;
            lm[j] = nearest_int(inv_min * mins[j]).clamp(0, 63) as u8;
        }
        d_h = f32_to_f16(max_scale / 63.0);
        dmin_h = f32_to_f16(max_min / 63.0);
    }
    pack_scales_k4(&ls, &lm, &mut packed);

    // Re-quantize the values with the scales as they will be stored.
    let d = f16_to_f32(d_h);
    let dmin = f16_to_f32(dmin_h);
    for j in 0..8 {
        let (sc, m) = scale_min_k4(j, &packed);
        let dl = d * f32::from(sc);
        if dl == 0.0 {
            continue;
        }
        let dm = dmin * f32::from(m);
        for i in 0..32 {
            l[32 * j + i] = nearest_int((x[32 * j + i] + dm) / dl).clamp(0, nmax) as u8;
        }
    }
    (l, d_h, dmin_h, packed)
}

/// Quantize whole 256-value blocks to Q4_K (144 bytes per block).
pub(crate) fn quantize_q4_k(x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    for (b, (xb, ob)) in x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<144>().0.iter_mut())
        .enumerate()
    {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let (l, d, dmin, packed) = fit_k_block_45(xb, qwb, 15);
        ob[0..2].copy_from_slice(&d.to_le_bytes());
        ob[2..4].copy_from_slice(&dmin.to_le_bytes());
        ob[4..16].copy_from_slice(&packed);
        for j in 0..4 {
            for i in 0..32 {
                ob[16 + 32 * j + i] = l[64 * j + i] | (l[64 * j + i + 32] << 4);
            }
        }
    }
}

/// Quantize whole 256-value blocks to Q5_K (176 bytes per block).
pub(crate) fn quantize_q5_k(x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    for (b, (xb, ob)) in x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<176>().0.iter_mut())
        .enumerate()
    {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let (l, d, dmin, packed) = fit_k_block_45(xb, qwb, 31);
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

/// Quantize whole 256-value blocks to Q6_K (210 bytes per block).
pub(crate) fn quantize_q6_k(x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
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
        for ib in 0..16 {
            let qwb = qw.map(|w| &w[QK_K * b + 16 * ib..QK_K * b + 16 * ib + 16]);
            let scale = make_qx_quants(
                32,
                &xb[16 * ib..16 * ib + 16],
                &mut l[16 * ib..16 * ib + 16],
                1,
                qwb,
            );
            scales[ib] = scale;
            if scale.abs() > max_abs_scale {
                max_abs_scale = scale.abs();
                max_scale = scale;
            }
        }
        if max_abs_scale < GROUP_MAX_EPS {
            ob.fill(0);
            continue;
        }
        let iscale = -128.0 / max_scale;
        let d_h = f32_to_f16(1.0 / iscale);
        ob[208..210].copy_from_slice(&d_h.to_le_bytes());
        let d = f16_to_f32(d_h);
        for ib in 0..16 {
            ob[192 + ib] = nearest_int(iscale * scales[ib]).clamp(-128, 127) as i8 as u8;
        }
        for j in 0..16 {
            let dl = d * f32::from(ob[192 + j] as i8);
            if dl == 0.0 {
                continue;
            }
            for i in 0..16 {
                let q = nearest_int(xb[16 * j + i] / dl).clamp(-32, 31);
                l[16 * j + i] = (q + 32) as i8;
            }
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

/// Quantize whole 256-value blocks to Q8_K (292 bytes per block). Q8_K takes
/// no importance.
pub(crate) fn quantize_q8_k(x: &[f32], out: &mut [u8]) {
    for (xb, ob) in x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<292>().0.iter_mut())
    {
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in xb {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax == 0.0 {
            ob.fill(0);
            continue;
        }
        // -127 rather than -128 keeps the quants symmetric.
        let iscale = -127.0 / max;
        let mut qs = [0i8; QK_K];
        for (q, &v) in qs.iter_mut().zip(xb) {
            *q = nearest_int(iscale * v).clamp(-128, 127) as i8;
        }
        ob[0..4].copy_from_slice(&(1.0 / iscale).to_le_bytes());
        for (i, &q) in qs.iter().enumerate() {
            ob[4 + i] = q as u8;
        }
        for j in 0..QK_K / 16 {
            let sum: i32 = qs[16 * j..16 * j + 16].iter().map(|&q| i32::from(q)).sum();
            ob[260 + 2 * j..262 + 2 * j].copy_from_slice(&(sum as i16).to_le_bytes());
        }
    }
}

/// Store a 6-bit scale index `l` (already biased by 32) for sub-block `j` of
/// a Q3_K block in its 12-byte packed form.
fn pack_scale_q3(scales: &mut [u8; 12], j: usize, l: u8) {
    if j < 8 {
        scales[j] = l & 0xF;
    } else {
        scales[j - 8] |= (l & 0xF) << 4;
    }
    scales[j % 4 + 8] |= (l >> 4) << (2 * (j / 4));
}

/// Read back the signed scale of sub-block `j` from a packed Q3_K block.
fn unpack_scale_q3(scales: &[u8; 12], j: usize) -> i32 {
    let low = if j < 8 {
        scales[j] & 0xF
    } else {
        scales[j - 8] >> 4
    };
    i32::from(low | (((scales[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32
}

/// Quantize whole 256-value blocks to Q3_K (110 bytes per block).
pub(crate) fn quantize_q3_k(x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    for (b, (xb, ob)) in x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<110>().0.iter_mut())
        .enumerate()
    {
        let mut l = [0i8; QK_K];
        let mut scales = [0.0f32; 16];
        let mut packed = [0u8; 12];
        let d_h;

        if let Some(qw) = qw {
            let sigma2 = 2.0 * xb.iter().map(|v| v * v).sum::<f32>() / QK_K as f32;
            let mut sw = [0.0f32; 16];
            for j in 0..16 {
                let mut weight = [0.0f32; 16];
                sw[j] = fill_importance_weights(
                    &xb[16 * j..16 * j + 16],
                    &qw[QK_K * b + 16 * j..QK_K * b + 16 * j + 16],
                    sigma2,
                    &mut weight,
                );
                scales[j] = make_qx_quants(
                    4,
                    &xb[16 * j..16 * j + 16],
                    &mut l[16 * j..16 * j + 16],
                    1,
                    Some(&weight),
                );
            }
            let mut ls = [0i8; 16];
            let d_block = make_qx_quants(32, &scales, &mut ls, 1, Some(&sw));
            for j in 0..16 {
                pack_scale_q3(&mut packed, j, ls[j] as u8);
            }
            d_h = f32_to_f16(d_block);
        } else {
            let mut max_scale = 0.0f32;
            let mut amax = 0.0f32;
            for j in 0..16 {
                scales[j] = make_q3_quants(
                    4,
                    &xb[16 * j..16 * j + 16],
                    &mut l[16 * j..16 * j + 16],
                    true,
                );
                if scales[j].abs() > amax {
                    amax = scales[j].abs();
                    max_scale = scales[j];
                }
            }
            if max_scale != 0.0 {
                let iscale = -32.0 / max_scale;
                for j in 0..16 {
                    let q = nearest_int(iscale * scales[j]).clamp(-32, 31) + 32;
                    pack_scale_q3(&mut packed, j, q as u8);
                }
                d_h = f32_to_f16(1.0 / iscale);
            } else {
                d_h = f32_to_f16(0.0);
            }
        }

        // Re-quantize the values with the scales as they will be stored.
        let d = f16_to_f32(d_h);
        for j in 0..16 {
            let dl = d * unpack_scale_q3(&packed, j) as f32;
            if dl == 0.0 {
                continue;
            }
            for i in 0..16 {
                let q = nearest_int(xb[16 * j + i] / dl).clamp(-4, 3);
                l[16 * j + i] = (q + 4) as i8;
            }
        }

        // High bits: the first 8 values' go in bit 0 of each hmask byte, and so on.
        ob[..32].fill(0);
        let (mut m, mut hm) = (0usize, 1u8);
        for v in l.iter_mut() {
            if *v > 3 {
                ob[m] |= hm;
                *v -= 4;
            }
            m += 1;
            if m == QK_K / 8 {
                m = 0;
                hm <<= 1;
            }
        }
        for half in 0..2 {
            for i in 0..32 {
                let at = 128 * half + i;
                ob[32 + 32 * half + i] =
                    (l[at] | (l[at + 32] << 2) | (l[at + 64] << 4) | (l[at + 96] << 6)) as u8;
            }
        }
        ob[96..108].copy_from_slice(&packed);
        ob[108..110].copy_from_slice(&d_h.to_le_bytes());
    }
}

/// Quantize whole 256-value blocks to Q2_K (84 bytes per block).
pub(crate) fn quantize_q2_k(x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    for (b, (xb, ob)) in x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<84>().0.iter_mut())
        .enumerate()
    {
        let mut l = [0u8; QK_K];
        let mut laux = [0u8; 16];
        let mut scales = [0.0f32; 16];
        let mut mins = [0.0f32; 16];
        let mut packed = [0u8; 16];
        let (d_h, dmin_h);

        if let Some(qw) = qw {
            let sigma2 = xb.iter().map(|v| v * v).sum::<f32>() / QK_K as f32;
            let mut sw = [0.0f32; 16];
            for j in 0..16 {
                let mut weight = [0.0f32; 16];
                sw[j] = fill_importance_weights(
                    &xb[16 * j..16 * j + 16],
                    &qw[QK_K * b + 16 * j..QK_K * b + 16 * j + 16],
                    sigma2,
                    &mut weight,
                );
                (scales[j], mins[j]) = make_qkx2_quants(
                    3,
                    &xb[16 * j..16 * j + 16],
                    &weight,
                    &mut l[16 * j..16 * j + 16],
                    &mut laux,
                    ScaleSearch::IMPORTANCE,
                );
            }
            let (mut ls, mut lm) = ([0u8; 16], [0u8; 16]);
            let dm = make_qp_quants(15, &scales, &mut ls, &sw);
            let mm = make_qp_quants(15, &mins, &mut lm, &sw);
            d_h = f32_to_f16(dm);
            dmin_h = f32_to_f16(mm);
            for j in 0..16 {
                packed[j] = (ls[j] & 0x0f) | ((lm[j] & 0x0f) << 4);
            }
        } else {
            const Q4SCALE: f32 = 15.0;
            let mut max_scale = 0.0f32;
            let mut max_min = 0.0f32;
            for j in 0..16 {
                let xs = &xb[16 * j..16 * j + 16];
                let mut weight = [0.0f32; 16];
                for i in 0..16 {
                    weight[i] = xs[i].abs();
                }
                (scales[j], mins[j]) = make_qkx2_quants(
                    3,
                    xs,
                    &weight,
                    &mut l[16 * j..16 * j + 16],
                    &mut laux,
                    ScaleSearch {
                        rmin: -0.5,
                        rdelta: 0.1,
                        nstep: 15,
                        use_mad: true,
                    },
                );
                max_scale = max_scale.max(scales[j]);
                max_min = max_min.max(mins[j]);
            }
            if max_scale > 0.0 {
                let iscale = Q4SCALE / max_scale;
                for j in 0..16 {
                    packed[j] = nearest_int(iscale * scales[j]).clamp(0, 15) as u8;
                }
                d_h = f32_to_f16(max_scale / Q4SCALE);
            } else {
                d_h = f32_to_f16(0.0);
            }
            if max_min > 0.0 {
                let iscale = Q4SCALE / max_min;
                for j in 0..16 {
                    packed[j] |= (nearest_int(iscale * mins[j]).clamp(0, 15) as u8) << 4;
                }
                dmin_h = f32_to_f16(max_min / Q4SCALE);
            } else {
                dmin_h = f32_to_f16(0.0);
            }
        }

        let d = f16_to_f32(d_h);
        let dmin = f16_to_f32(dmin_h);
        for j in 0..16 {
            let dl = d * f32::from(packed[j] & 0xF);
            if dl == 0.0 {
                continue;
            }
            let dm = dmin * f32::from(packed[j] >> 4);
            for i in 0..16 {
                l[16 * j + i] = nearest_int((xb[16 * j + i] + dm) / dl).clamp(0, 3) as u8;
            }
        }
        ob[..16].copy_from_slice(&packed);
        for half in 0..2 {
            for i in 0..32 {
                let at = 128 * half + i;
                ob[16 + 32 * half + i] =
                    l[at] | (l[at + 32] << 2) | (l[at + 64] << 4) | (l[at + 96] << 6);
            }
        }
        ob[80..82].copy_from_slice(&d_h.to_le_bytes());
        ob[82..84].copy_from_slice(&dmin_h.to_le_bytes());
    }
}
