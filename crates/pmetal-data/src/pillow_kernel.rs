//! Pure-`std` kernel of the Pillow-exact (and torchvision-exact) RGB8 resampler.
//!
//! This module owns every byte of arithmetic behind
//! [`crate::pillow_resample`]: filter definitions, tap precomputation, the
//! 22-bit (Pillow) or `int16` (torch) fixed-point quantisation, and the two
//! separable passes. It has no dependency outside `std`, so it can be compiled,
//! probed and optimised in isolation; `pillow_resample` adds the `image`,
//! `rayon` and `serde` wrappers around it.
//!
//! The pipeline is, in order:
//!
//!   1. horizontal pass, then vertical (never the reverse),
//!   2. **22-bit fixed-point** taps and accumulation, not floating point,
//!   3. clamp to `[0, 255]` *between* the passes, not only at the end.
//!
//! [`resize_rgb8_slice`] and [`resize_rgb8_torchvision_slice`] run the whole
//! pipeline single-threaded over a raw interleaved RGB8 buffer. The row
//! functions ([`horizontal_row`], [`vertical_row`]) are the unit of work the
//! `rayon` wrapper distributes; both paths execute identical integer
//! arithmetic, so threading never changes a byte.

/// Bits of fractional precision in the fixed-point accumulator.
///
/// Pillow's `PRECISION_BITS = 32 - 8 - 2`: eight bits for the sample and two of
/// headroom for a cubic filter's overshoot, inside a 32-bit accumulator. We
/// accumulate in `i64` — the wider type cannot change the result, since Pillow's
/// budget already rules out overflow, but it removes any chance of a debug-build
/// panic if a future filter has fatter lobes.
pub const PRECISION_BITS: u32 = 32 - 8 - 2;

/// How the normalised taps become integers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapQuantization {
    /// Pillow: [`PRECISION_BITS`] fractional bits, whatever the taps.
    Pillow,
    /// torch's `_compute_index_ranges_int16_weights`: `int16` taps, at the
    /// largest precision for which twice the axis's biggest tap still rounds
    /// below `2^15`.
    TorchInt16,
}

impl TapQuantization {
    /// Fractional bits for an axis whose largest normalised tap is `max_tap`.
    pub fn precision(self, max_tap: f64) -> u32 {
        match self {
            Self::Pillow => PRECISION_BITS,
            Self::TorchInt16 => {
                // The loop torch runs, including its exit at 22.
                let mut bits = 0;
                while bits < 22 {
                    let next = (0.5 + max_tap * (1u64 << (bits + 1)) as f64) as i64;
                    if next >= 1 << 15 {
                        break;
                    }
                    bits += 1;
                }
                bits
            }
        }
    }
}

/// Resampling filters, defined exactly as Pillow defines them.
///
/// Deserializes from the *integer* `PIL.Image.Resampling` code, because that is
/// what a checkpoint's `preprocessor_config.json` stores in its `resample`
/// field — `2` for bilinear, `3` for bicubic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResampleFilter {
    /// Three-lobe windowed sinc used for Muse Glimmer images.
    Lanczos,
    /// Triangle / linear interpolation. `PIL.Image.BILINEAR`, code `2`.
    Bilinear,
    /// Cubic convolution with `a = -0.5` — the Catmull-Rom spline.
    /// `PIL.Image.BICUBIC`, code `3`, and what every Gemma / SigLIP / CLIP
    /// processor uses.
    Bicubic,
}

impl ResampleFilter {
    /// Map a `PIL.Image.Resampling` code to a filter.
    ///
    pub fn from_pil_code(code: u64) -> Option<Self> {
        match code {
            1 => Some(Self::Lanczos),
            2 => Some(Self::Bilinear),
            3 => Some(Self::Bicubic),
            _ => None,
        }
    }

    /// The `PIL.Image.Resampling` code for this filter.
    pub fn pil_code(self) -> u64 {
        match self {
            Self::Lanczos => 1,
            Self::Bilinear => 2,
            Self::Bicubic => 3,
        }
    }

    /// Kernel half-width in input pixels, before downscale stretching.
    pub fn support(self) -> f64 {
        match self {
            Self::Lanczos => 3.0,
            Self::Bilinear => 1.0,
            Self::Bicubic => 2.0,
        }
    }

    /// Filter weight at `x` (in units of the stretched kernel).
    pub fn kernel(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Self::Lanczos => {
                if x == 0.0 {
                    return 1.0;
                }
                if x >= 3.0 {
                    return 0.0;
                }
                let t = x * std::f64::consts::PI;
                (t.sin() / t) * ((t / 3.0).sin() / (t / 3.0))
            }
            Self::Bilinear => {
                if x < 1.0 {
                    1.0 - x
                } else {
                    0.0
                }
            }
            Self::Bicubic => {
                // Pillow's `bicubic_filter`, written in the same Horner form so
                // the floating-point rounding matches term for term.
                const A: f64 = -0.5;
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
        }
    }
}

/// Precomputed filter taps for one axis: Pillow's `precompute_coeffs`.
pub struct AxisCoeffs {
    /// `(first input index, tap count)` per output pixel.
    pub bounds: Vec<(usize, usize)>,
    /// Fixed-point taps, `ksize` per output pixel (unused slots stay zero).
    pub taps: Vec<i64>,
    /// Stride into `taps`.
    pub ksize: usize,
    /// Fractional bits of `taps`.
    pub precision: u32,
}

impl AxisCoeffs {
    /// Taps for output pixel `out`.
    pub fn taps_for(&self, out: usize) -> (usize, &[i64]) {
        let (start, count) = self.bounds[out];
        let base = out * self.ksize;
        (start, &self.taps[base..base + count])
    }

    /// Half an output unit, added before the shift so the truncation rounds.
    pub fn round_bias(&self) -> i64 {
        1 << (self.precision - 1)
    }

    /// Shift the fixed-point accumulator back down and clamp, as Pillow's
    /// `clip8`.
    ///
    /// Pillow spells the clamp as a lookup table sized for the maximum
    /// overshoot a cubic filter can produce; the arithmetic is a plain
    /// saturating shift.
    pub fn clip8(&self, acc: i64) -> u8 {
        (acc >> self.precision).clamp(0, 255) as u8
    }
}

/// Build one axis' filter taps.
///
/// Pillow maps output pixel centres to input coordinates as
/// `center = (out + 0.5) · scale`, stretches the kernel by `max(1, scale)` when
/// downscaling (so the filter averages rather than aliases), normalises the taps
/// to sum to 1, and only then quantises to fixed point — rounding away from
/// zero, which is why the sign test below is on the normalised weight. torch's
/// port computes the same normalised taps and differs only in `quantization`.
pub fn precompute_coeffs(
    in_size: usize,
    out_size: usize,
    filter: ResampleFilter,
    quantization: TapQuantization,
) -> AxisCoeffs {
    let scale = in_size as f64 / out_size as f64;
    let filter_scale = scale.max(1.0);
    let support = filter.support() * filter_scale;
    let ksize = support.ceil() as usize * 2 + 1;
    let inv_scale = 1.0 / filter_scale;

    let mut bounds = Vec::with_capacity(out_size);
    let mut normalised = vec![0f64; out_size * ksize];
    let mut max_tap = 0f64;

    for out in 0..out_size {
        let center = (out as f64 + 0.5) * scale;
        // C's `(int)` truncates toward zero. Both bounds are clamped into range
        // immediately after, which makes truncation and floor agree here.
        let first = ((center - support + 0.5) as isize).clamp(0, in_size as isize) as usize;
        let last = ((center + support + 0.5) as isize).clamp(0, in_size as isize) as usize;
        let count = last.saturating_sub(first).min(ksize);
        let base = out * ksize;

        let mut sum = 0.0;
        for (i, slot) in normalised[base..base + count].iter_mut().enumerate() {
            let w = filter.kernel(((first + i) as f64 - center + 0.5) * inv_scale);
            *slot = w;
            sum += w;
        }

        for slot in &mut normalised[base..base + count] {
            let tap = if sum != 0.0 { *slot / sum } else { 0.0 };
            max_tap = max_tap.max(tap);
            *slot = tap;
        }
        bounds.push((first, count));
    }

    let precision = quantization.precision(max_tap);
    let taps = normalised
        .into_iter()
        .map(|tap| {
            let scaled = tap * (1i64 << precision) as f64;
            // Round half away from zero, as Pillow's `normalize_coeffs_8bpc`
            // and torch's int16 conversion both do.
            (if tap < 0.0 {
                scaled - 0.5
            } else {
                scaled + 0.5
            }) as i64
        })
        .collect();

    AxisCoeffs {
        bounds,
        taps,
        ksize,
        precision,
    }
}

/// Resample one row along x: `[src_w, 3]` → `[out_w, 3]`, interleaved RGB.
///
/// `dst_row` holds `out_w * 3` bytes, where `out_w` is the number of output
/// pixels `c` was built for.
pub fn horizontal_row(row: &[u8], c: &AxisCoeffs, dst_row: &mut [u8]) {
    let out_w = dst_row.len() / 3;
    for x in 0..out_w {
        let (first, taps) = c.taps_for(x);
        for ch in 0..3 {
            let mut acc = c.round_bias();
            for (i, &tap) in taps.iter().enumerate() {
                acc += row[(first + i) * 3 + ch] as i64 * tap;
            }
            dst_row[x * 3 + ch] = c.clip8(acc);
        }
    }
}

/// Resample one output row `y` along y: `[src_h, width, 3]` → `[width, 3]`.
///
/// Inverts the loop order to sweep each source row sequentially in chunks of
/// 192 bytes (64 RGB pixels) using stack-resident `i64` accumulators so LLVM
/// auto-vectorizes the inner multiply-accumulate loop cleanly to NEON on
/// `aarch64` with zero heap allocation and bit-exact integer arithmetic.
pub fn vertical_row(src: &[u8], width: usize, y: usize, c: &AxisCoeffs, dst_row: &mut [u8]) {
    const CHUNK_BYTES: usize = 192;
    let (first, taps) = c.taps_for(y);
    let stride = width * 3;
    let bias = c.round_bias();
    let precision = c.precision;
    let mut accs = [0i64; CHUNK_BYTES];

    let mut col = 0usize;
    while col < stride {
        let len = (stride - col).min(CHUNK_BYTES);
        let acc_chunk = &mut accs[..len];
        acc_chunk.fill(bias);
        for (i, &tap) in taps.iter().enumerate() {
            let row_start = (first + i) * stride + col;
            let src_chunk = &src[row_start..row_start + len];
            for (acc, &px) in acc_chunk.iter_mut().zip(src_chunk) {
                *acc += px as i64 * tap;
            }
        }
        let dst_chunk = &mut dst_row[col..col + len];
        for (dst, &acc) in dst_chunk.iter_mut().zip(acc_chunk.iter()) {
            *dst = (acc >> precision).clamp(0, 255) as u8;
        }
        col += len;
    }
}

/// Resample along x: `[src_h, src_w, 3]` → `[src_h, out_w, 3]`, single-threaded.
#[allow(dead_code)] // single-threaded; production drives the row functions via rayon
pub fn horizontal_pass(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    c: &AxisCoeffs,
) -> Vec<u8> {
    let mut out = vec![0u8; out_w * src_h * 3];
    for (dst_row, row) in out
        .chunks_exact_mut(out_w * 3)
        .zip(src.chunks_exact(src_w * 3))
    {
        horizontal_row(row, c, dst_row);
    }
    out
}

/// Resample along y: `[src_h, width, 3]` → `[out_h, width, 3]`, single-threaded.
#[allow(dead_code)] // single-threaded; production drives the row functions via rayon
pub fn vertical_pass(src: &[u8], width: usize, out_h: usize, c: &AxisCoeffs) -> Vec<u8> {
    let mut out = vec![0u8; width * out_h * 3];
    for (y, dst_row) in out.chunks_exact_mut(width * 3).enumerate() {
        vertical_row(src, width, y, c, dst_row);
    }
    out
}

/// Resize a raw interleaved RGB8 buffer, bit-exactly reproducing
/// `PIL.Image.resize((out_w, out_h), resample=filter)`.
///
/// `src` holds `src_w * src_h * 3` bytes. Each axis whose size is unchanged is
/// skipped, as Pillow does — the taps for a 1:1 axis are an identity kernel, so
/// this is a shortcut rather than a behavioural difference.
#[allow(dead_code)] // single-threaded; production drives the row functions via rayon
pub fn resize_rgb8_slice(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    filter: ResampleFilter,
) -> Vec<u8> {
    resize_rgb8_slice_quantized(
        src,
        src_w,
        src_h,
        out_w,
        out_h,
        filter,
        TapQuantization::Pillow,
    )
}

/// Resize a raw interleaved RGB8 buffer, bit-exactly reproducing torchvision's
/// `resize(antialias=True)` on a CPU `uint8` tensor.
///
/// Same two passes, order and clamping as [`resize_rgb8_slice`]; only the tap
/// precision differs.
#[allow(dead_code)] // single-threaded; production drives the row functions via rayon
pub fn resize_rgb8_torchvision_slice(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    filter: ResampleFilter,
) -> Vec<u8> {
    resize_rgb8_slice_quantized(
        src,
        src_w,
        src_h,
        out_w,
        out_h,
        filter,
        TapQuantization::TorchInt16,
    )
}

#[allow(dead_code)] // single-threaded; production drives the row functions via rayon
fn resize_rgb8_slice_quantized(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    filter: ResampleFilter,
    quantization: TapQuantization,
) -> Vec<u8> {
    assert_eq!(
        src.len(),
        src_w * src_h * 3,
        "source buffer must hold src_w * src_h RGB pixels"
    );
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return vec![0u8; out_w * out_h * 3];
    }
    if (out_w, out_h) == (src_w, src_h) {
        return src.to_vec();
    }

    // The first pass reads the source in place; a copy of it is made only if
    // neither axis changes size, which returned above.
    let horizontal = (out_w != src_w).then(|| {
        let coeffs = precompute_coeffs(src_w, out_w, filter, quantization);
        horizontal_pass(src, src_w, src_h, out_w, &coeffs)
    });
    let after_horizontal: &[u8] = horizontal.as_deref().unwrap_or(src);
    if out_h != src_h {
        let coeffs = precompute_coeffs(src_h, out_h, filter, quantization);
        vertical_pass(after_horizontal, out_w, out_h, &coeffs)
    } else {
        after_horizontal.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Taps must sum to one within fixed-point rounding, or the image gains or
    /// loses brightness. Checked at a downscale (stretched kernel) and an
    /// upscale (kernel at unit width).
    #[test]
    fn taps_are_normalised() {
        for quantization in [TapQuantization::Pillow, TapQuantization::TorchInt16] {
            for (in_size, out_size) in [(100, 37), (37, 100), (16, 16)] {
                let coeffs =
                    precompute_coeffs(in_size, out_size, ResampleFilter::Bicubic, quantization);
                for out in 0..out_size {
                    let (_, taps) = coeffs.taps_for(out);
                    let sum: i64 = taps.iter().sum();
                    let one = 1i64 << coeffs.precision;
                    assert!(
                        (sum - one).abs() <= taps.len() as i64,
                        "{quantization:?} {in_size}->{out_size} out {out}: taps sum to {sum}, \
                         want {one}"
                    );
                }
            }
        }
    }

    /// torch's taps must fit `int16`, and use as much of it as they can: the
    /// largest tap lands in `[2^14, 2^15)`.
    #[test]
    fn torch_taps_fill_int16() {
        for (in_size, out_size) in [(100, 37), (37, 100), (1000, 64), (5, 1344)] {
            let coeffs = precompute_coeffs(
                in_size,
                out_size,
                ResampleFilter::Bicubic,
                TapQuantization::TorchInt16,
            );
            let max = coeffs.taps.iter().copied().max().unwrap();
            assert!(
                (1 << 14..1 << 15).contains(&max),
                "{in_size}->{out_size}: largest tap {max} at {} bits",
                coeffs.precision
            );
        }
    }

    /// The slice entry points agree with the row functions the threaded
    /// wrapper drives.
    #[test]
    fn slice_resize_matches_flat_field() {
        let src: Vec<u8> = (0..23 * 17).flat_map(|_| [200, 100, 37]).collect();
        for (w, h) in [(7, 5), (61, 43), (23, 5), (7, 17)] {
            for filter in [ResampleFilter::Bilinear, ResampleFilter::Bicubic] {
                let out = resize_rgb8_slice(&src, 23, 17, w, h, filter);
                assert_eq!(out.len(), w * h * 3);
                for px in out.as_chunks::<3>().0 {
                    assert_eq!(*px, [200, 100, 37], "{w}x{h} {filter:?}");
                }
            }
        }
    }
}
