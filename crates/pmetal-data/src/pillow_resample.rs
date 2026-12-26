//! Pillow-exact image resampling, and its torchvision twin.
//!
//! HuggingFace image processors resample through Pillow, or, on the
//! torchvision backend, through torch's CPU `uint8` antialiased kernel, which is
//! a port of Pillow's. A released VLM's pixel input *is* whichever of the two
//! its processor runs. Matching it is not a nicety: a vision tower sees
//! whatever the resampler produced, and a systematically different resize is a
//! silent, permanent distribution shift on every image the model ever sees.
//!
//! The port is not bit-identical to Pillow, so both are here
//! ([`resize_rgb8`], [`resize_rgb8_torchvision`]). They share every step but
//! one: Pillow quantises its taps to a fixed 22 fractional bits, torch to
//! `int16` at the largest precision the axis's biggest tap fits in, which
//! moves 0.2 to 1% of the output bytes by one or two levels.
//!
//! The `image` crate's `imageops::resize` gets the kernel, the half-pixel
//! alignment, and the downscale support scaling right, but still differs from
//! Pillow by up to 14/255 at hard edges, because it samples
//! vertical-before-horizontal through an *unclamped* f32 intermediate where
//! Pillow goes horizontal-first through a clamped 8-bit one. Bicubic overshoot
//! at an edge therefore survives one implementation's first pass and is clipped
//! in the other's. `fast_image_resize` measures no closer (15/255). The gap is
//! structural, so this module reproduces Pillow's pipeline instead:
//!
//!   1. horizontal pass, then vertical (never the reverse),
//!   2. **22-bit fixed-point** taps and accumulation, not floating point,
//!   3. clamp to `[0, 255]` *between* the passes, not only at the end.
//!
//! The result is bit-exact against Pillow.
//! `crates/pmetal-data/tests/pillow_resample_parity.rs` asserts that by byte
//! comparison over both filters and a grid of scale ratios — up, down,
//! single-axis, >20x, and coprime sizes where no output centre lands on an input
//! centre.

use image::RgbImage;
use rayon::prelude::*;

/// Bits of fractional precision in the fixed-point accumulator.
///
/// Pillow's `PRECISION_BITS = 32 - 8 - 2`: eight bits for the sample and two of
/// headroom for a cubic filter's overshoot, inside a 32-bit accumulator. We
/// accumulate in `i64` — the wider type cannot change the result, since Pillow's
/// budget already rules out overflow, but it removes any chance of a debug-build
/// panic if a future filter has fatter lobes.
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// How the normalised taps become integers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TapQuantization {
    /// Pillow: [`PRECISION_BITS`] fractional bits, whatever the taps.
    Pillow,
    /// torch's `_compute_index_ranges_int16_weights`: `int16` taps, at the
    /// largest precision for which twice the axis's biggest tap still rounds
    /// below `2^15`.
    TorchInt16,
}

impl TapQuantization {
    /// Fractional bits for an axis whose largest normalised tap is `max_tap`.
    fn precision(self, max_tap: f64) -> u32 {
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
}

impl<'de> serde::Deserialize<'de> for ResampleFilter {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let code = u64::deserialize(deserializer)?;
        Self::from_pil_code(code).ok_or_else(|| {
            serde::de::Error::custom(format!(
                "unsupported PIL resample code {code}; pmetal implements 1 (Lanczos), 2 (bilinear) and \
                 3 (bicubic)"
            ))
        })
    }
}

impl ResampleFilter {
    /// Kernel half-width in input pixels, before downscale stretching.
    fn support(self) -> f64 {
        match self {
            Self::Lanczos => 3.0,
            Self::Bilinear => 1.0,
            Self::Bicubic => 2.0,
        }
    }

    /// Filter weight at `x` (in units of the stretched kernel).
    fn kernel(self, x: f64) -> f64 {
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
struct AxisCoeffs {
    /// `(first input index, tap count)` per output pixel.
    bounds: Vec<(usize, usize)>,
    /// Fixed-point taps, `ksize` per output pixel (unused slots stay zero).
    taps: Vec<i64>,
    /// Stride into `taps`.
    ksize: usize,
    /// Fractional bits of `taps`.
    precision: u32,
}

impl AxisCoeffs {
    /// Taps for output pixel `out`.
    fn taps_for(&self, out: usize) -> (usize, &[i64]) {
        let (start, count) = self.bounds[out];
        let base = out * self.ksize;
        (start, &self.taps[base..base + count])
    }

    /// Half an output unit, added before the shift so the truncation rounds.
    fn round_bias(&self) -> i64 {
        1 << (self.precision - 1)
    }

    /// Shift the fixed-point accumulator back down and clamp, as Pillow's
    /// `clip8`.
    ///
    /// Pillow spells the clamp as a lookup table sized for the maximum
    /// overshoot a cubic filter can produce; the arithmetic is a plain
    /// saturating shift.
    fn clip8(&self, acc: i64) -> u8 {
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
fn precompute_coeffs(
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
    let mut weights = vec![0f64; ksize];
    let mut max_tap = 0f64;

    for out in 0..out_size {
        let center = (out as f64 + 0.5) * scale;
        // C's `(int)` truncates toward zero. Both bounds are clamped into range
        // immediately after, which makes truncation and floor agree here.
        let first = ((center - support + 0.5) as isize).clamp(0, in_size as isize) as usize;
        let last = ((center + support + 0.5) as isize).clamp(0, in_size as isize) as usize;
        let count = last.saturating_sub(first).min(ksize);

        let mut sum = 0.0;
        for (i, weight) in weights.iter_mut().take(count).enumerate() {
            *weight = filter.kernel(((first + i) as f64 - center + 0.5) * inv_scale);
            sum += *weight;
        }

        let base = out * ksize;
        for (i, &weight) in weights.iter().take(count).enumerate() {
            let tap = if sum != 0.0 { weight / sum } else { 0.0 };
            max_tap = max_tap.max(tap);
            normalised[base + i] = tap;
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

/// Resample along x: `[src_h, src_w, 3]` → `[src_h, out_w, 3]`, interleaved RGB.
fn horizontal_pass(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    c: &AxisCoeffs,
) -> Vec<u8> {
    let mut out = vec![0u8; out_w * src_h * 3];
    // Rows are independent and the arithmetic is integer, so splitting them
    // across threads changes nothing in the result.
    out.par_chunks_mut(out_w * 3)
        .zip(src.par_chunks(src_w * 3))
        .for_each(|(dst_row, row)| {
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
        });
    out
}

/// Resample along y: `[src_h, width, 3]` → `[out_h, width, 3]`, interleaved RGB.
fn vertical_pass(src: &[u8], width: usize, out_h: usize, c: &AxisCoeffs) -> Vec<u8> {
    let mut out = vec![0u8; width * out_h * 3];
    out.par_chunks_mut(width * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let (first, taps) = c.taps_for(y);
            for x in 0..width {
                for ch in 0..3 {
                    let mut acc = c.round_bias();
                    for (i, &tap) in taps.iter().enumerate() {
                        acc += src[((first + i) * width + x) * 3 + ch] as i64 * tap;
                    }
                    dst_row[x * 3 + ch] = c.clip8(acc);
                }
            }
        });
    out
}

/// Resize an RGB8 image, bit-exactly reproducing
/// `PIL.Image.resize((width, height), resample=filter)`.
///
/// Each axis whose size is unchanged is skipped, as Pillow does — the taps for a
/// 1:1 axis are an identity kernel, so this is a shortcut rather than a
/// behavioural difference.
pub fn resize_rgb8(src: &RgbImage, width: u32, height: u32, filter: ResampleFilter) -> RgbImage {
    resize_rgb8_quantized(src, width, height, filter, TapQuantization::Pillow)
}

/// Resize an RGB8 image, bit-exactly reproducing torchvision's
/// `resize(antialias=True)` on a CPU `uint8` tensor, the resize a HuggingFace
/// processor's torchvision backend runs.
///
/// Same two passes, order and clamping as [`resize_rgb8`]; only the tap
/// precision differs (see the module docs).
pub fn resize_rgb8_torchvision(
    src: &RgbImage,
    width: u32,
    height: u32,
    filter: ResampleFilter,
) -> RgbImage {
    resize_rgb8_quantized(src, width, height, filter, TapQuantization::TorchInt16)
}

fn resize_rgb8_quantized(
    src: &RgbImage,
    width: u32,
    height: u32,
    filter: ResampleFilter,
    quantization: TapQuantization,
) -> RgbImage {
    let (src_w, src_h) = (src.width() as usize, src.height() as usize);
    let (out_w, out_h) = (width as usize, height as usize);
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return RgbImage::new(width, height);
    }
    if (out_w, out_h) == (src_w, src_h) {
        return src.clone();
    }

    // The first pass reads the source in place; a copy of it is made only if
    // neither axis changes size, which returned above.
    let horizontal = (out_w != src_w).then(|| {
        let coeffs = precompute_coeffs(src_w, out_w, filter, quantization);
        horizontal_pass(src.as_raw(), src_w, src_h, out_w, &coeffs)
    });
    let after_horizontal: &[u8] = horizontal.as_deref().unwrap_or(src.as_raw());
    let buffer = if out_h != src_h {
        let coeffs = precompute_coeffs(src_h, out_h, filter, quantization);
        vertical_pass(after_horizontal, out_w, out_h, &coeffs)
    } else {
        after_horizontal.to_vec()
    };

    RgbImage::from_raw(width, height, buffer).expect("resampled buffer matches the output size")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(width: u32, height: u32) -> RgbImage {
        RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x * 7) as u8, (y * 11) as u8, (x * 3 + y * 5) as u8])
        })
    }

    #[test]
    fn identity_size_is_a_passthrough() {
        let src = ramp(9, 5);
        let out = resize_rgb8(&src, 9, 5, ResampleFilter::Bicubic);
        assert_eq!(out.as_raw(), src.as_raw());
    }

    /// A one-axis resize must leave the other axis untouched, which is what the
    /// per-axis skip buys — and a cheap check that the passes are not transposed.
    #[test]
    fn single_axis_resize_preserves_the_other_axis() {
        let src = ramp(12, 6);
        let out = resize_rgb8(&src, 4, 6, ResampleFilter::Bilinear);
        assert_eq!((out.width(), out.height()), (4, 6));
        let out = resize_rgb8(&src, 12, 3, ResampleFilter::Bilinear);
        assert_eq!((out.width(), out.height()), (12, 3));
    }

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

    /// A constant image must survive any resize unchanged: the taps sum to one,
    /// so every output sample is the same constant. Catches sign errors and
    /// bound off-by-ones that a smooth-ramp test would hide.
    #[test]
    fn flat_field_is_preserved() {
        let src = RgbImage::from_pixel(23, 17, image::Rgb([200, 100, 37]));
        for (w, h) in [(7, 5), (61, 43), (23, 5), (7, 17)] {
            for filter in [ResampleFilter::Bilinear, ResampleFilter::Bicubic] {
                let out = resize_rgb8(&src, w, h, filter);
                for px in out.pixels() {
                    assert_eq!(px.0, [200, 100, 37], "{w}x{h} {filter:?}");
                }
            }
        }
    }

    /// Bicubic overshoot at a hard edge must clamp rather than wrap: the whole
    /// reason this module exists is that the clamp lands between the passes.
    #[test]
    fn hard_edge_overshoot_stays_in_range() {
        let src = RgbImage::from_fn(32, 32, |x, y| {
            if x < 16 && y < 16 {
                image::Rgb([0, 0, 0])
            } else {
                image::Rgb([255, 255, 255])
            }
        });
        let out = resize_rgb8(&src, 12, 12, ResampleFilter::Bicubic);
        // `u8` cannot represent an out-of-range value, so the assertion that
        // matters is that the extremes are still present and untouched.
        assert!(out.pixels().any(|p| p.0 == [0, 0, 0]));
        assert!(out.pixels().any(|p| p.0 == [255, 255, 255]));
    }
}
