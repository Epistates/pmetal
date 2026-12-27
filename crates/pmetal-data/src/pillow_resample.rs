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
//!
//! The pure-`std` arithmetic (filters, taps, fixed-point passes) lives in
//! `crate::pillow_kernel`; this module adds the `image` types, the `rayon`
//! row parallelism and the `serde` decoding around it.

use crate::pillow_kernel::{
    AxisCoeffs, TapQuantization, horizontal_row, precompute_coeffs, vertical_row,
};
use image::RgbImage;
use rayon::prelude::*;

pub use crate::pillow_kernel::ResampleFilter;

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
        .for_each(|(dst_row, row)| horizontal_row(row, c, dst_row));
    out
}

/// Resample along y: `[src_h, width, 3]` → `[out_h, width, 3]`, interleaved RGB.
fn vertical_pass(src: &[u8], width: usize, out_h: usize, c: &AxisCoeffs) -> Vec<u8> {
    let mut out = vec![0u8; width * out_h * 3];
    out.par_chunks_mut(width * 3)
        .enumerate()
        .for_each(|(y, dst_row)| vertical_row(src, width, y, c, dst_row));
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
