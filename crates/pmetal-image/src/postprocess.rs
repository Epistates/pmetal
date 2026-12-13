//! Post-processing: color correction (AdaIN / Wavelet), 8/16-bit depth,
//! RGBA alpha preservation, target resizing, and ICC-aware image encoding.

use std::io::Cursor;
use std::path::Path;

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::tiff::TiffEncoder;
use image::codecs::webp::WebPEncoder;
use image::{ColorType, DynamicImage, ImageEncoder, ImageFormat, Rgb, RgbImage, RgbaImage};
use rayon::prelude::*;

use crate::error::{ImageError, Result};

/// Color-shift correction algorithm matching upscaled output tones to the bicubic input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorFix {
    /// Do not modify output color statistics.
    #[default]
    None,
    /// Match per-channel global mean and standard deviation (AdaIN) to the reference image.
    Adain,
    /// Preserve output high frequencies while replacing low-frequency base colors from reference.
    Wavelet,
}

impl ColorFix {
    /// Return canonical CLI / API string identifier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Adain => "adain",
            Self::Wavelet => "wavelet",
        }
    }
}

impl std::fmt::Display for ColorFix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ColorFix {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(Self::None),
            "adain" => Ok(Self::Adain),
            "wavelet" => Ok(Self::Wavelet),
            other => Err(format!(
                "unsupported color-fix mode '{other}' (expected none, adain, or wavelet)"
            )),
        }
    }
}

/// Output pixel bit depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BitDepth {
    /// Standard 8 bits per channel (`u8`).
    #[default]
    Bits8,
    /// High-precision 16 bits per channel (`u16`, supported for PNG/TIFF).
    Bits16,
}

impl BitDepth {
    /// Construct from integer (`8` or `16`).
    pub fn from_u8(bits: u8) -> Result<Self> {
        match bits {
            8 => Ok(Self::Bits8),
            16 => Ok(Self::Bits16),
            _ => Err(ImageError::InvalidInput(format!(
                "unsupported bit depth {bits} (expected 8 or 16)"
            ))),
        }
    }

    /// Return bit width (`8` or `16`).
    pub fn as_u8(&self) -> u8 {
        match self {
            Self::Bits8 => 8,
            Self::Bits16 => 16,
        }
    }
}

/// Resolve concrete `(out_w, out_h)` keeping aspect ratio when only one dimension is specified.
pub fn resolve_target_dimensions(
    base_w: u32,
    base_h: u32,
    target_w: Option<u32>,
    target_h: Option<u32>,
) -> Result<(u32, u32)> {
    match (target_w, target_h) {
        (Some(0), _) | (_, Some(0)) => Err(ImageError::InvalidInput(
            "target width/height must be positive".to_string(),
        )),
        (Some(w), Some(h)) => Ok((w, h)),
        (Some(w), None) => {
            let h = ((u64::from(base_h) * u64::from(w) + u64::from(base_w) / 2) / u64::from(base_w))
                .max(1) as u32;
            Ok((w, h))
        }
        (None, Some(h)) => {
            let w = ((u64::from(base_w) * u64::from(h) + u64::from(base_h) / 2) / u64::from(base_h))
                .max(1) as u32;
            Ok((w, h))
        }
        (None, None) => Ok((base_w, base_h)),
    }
}

/// Apply AdaIN or Wavelet color fix in-place on `target_rgb` (`[H * W * 3]` in `[0, 1]`)
/// given `ref_rgb` of the exact same dimensions.
pub fn apply_color_fix(
    target_rgb: &mut [f32],
    ref_rgb: &[f32],
    width: usize,
    height: usize,
    mode: ColorFix,
) {
    assert_eq!(target_rgb.len(), width * height * 3);
    assert_eq!(ref_rgb.len(), width * height * 3);
    match mode {
        ColorFix::None => {}
        ColorFix::Adain => apply_adain_rgb(target_rgb, ref_rgb),
        ColorFix::Wavelet => apply_wavelet_rgb(target_rgb, ref_rgb, width, height),
    }
}

fn channel_mean_std(rgb: &[f32]) -> ([f64; 3], [f64; 3]) {
    let n = (rgb.len() / 3).max(1) as f64;
    let mut sum = [0.0f64; 3];
    for px in rgb.as_chunks::<3>().0 {
        sum[0] += f64::from(px[0]);
        sum[1] += f64::from(px[1]);
        sum[2] += f64::from(px[2]);
    }
    let mean = [sum[0] / n, sum[1] / n, sum[2] / n];
    let mut var = [0.0f64; 3];
    for px in rgb.as_chunks::<3>().0 {
        for c in 0..3 {
            let d = f64::from(px[c]) - mean[c];
            var[c] += d * d;
        }
    }
    let std = [
        (var[0] / n).sqrt().max(1e-6),
        (var[1] / n).sqrt().max(1e-6),
        (var[2] / n).sqrt().max(1e-6),
    ];
    (mean, std)
}

fn apply_adain_rgb(target_rgb: &mut [f32], ref_rgb: &[f32]) {
    let (t_mean, t_std) = channel_mean_std(target_rgb);
    let (r_mean, r_std) = channel_mean_std(ref_rgb);
    let scale = [
        (r_std[0] / t_std[0]) as f32,
        (r_std[1] / t_std[1]) as f32,
        (r_std[2] / t_std[2]) as f32,
    ];
    let tm = [t_mean[0] as f32, t_mean[1] as f32, t_mean[2] as f32];
    let rm = [r_mean[0] as f32, r_mean[1] as f32, r_mean[2] as f32];

    target_rgb.par_chunks_exact_mut(3).for_each(|px| {
        for c in 0..3 {
            px[c] = ((px[c] - tm[c]) * scale[c] + rm[c]).clamp(0.0, 1.0);
        }
    });
}

/// 5-level à trous separable `[1, 4, 6, 4, 1] / 16` blur pass matching SD/Wavelet color fix.
fn wavelet_blur_step(img: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let offsets = [
        -(2 * radius as isize),
        -(radius as isize),
        0,
        radius as isize,
        2 * radius as isize,
    ];
    let row_len = width * 3;
    let max_x = (width - 1) as isize;
    let max_y = (height - 1) as isize;

    let mut horiz = vec![0.0f32; img.len()];
    horiz
        .par_chunks_exact_mut(row_len)
        .enumerate()
        .for_each(|(r, dst)| {
            let src = &img[r * row_len..(r + 1) * row_len];
            for c in 0..width {
                let mut acc = [0.0f32; 3];
                for (&off, &wt) in offsets.iter().zip(K.iter()) {
                    let sx = (c as isize + off).clamp(0, max_x) as usize * 3;
                    acc[0] += src[sx] * wt;
                    acc[1] += src[sx + 1] * wt;
                    acc[2] += src[sx + 2] * wt;
                }
                let d = c * 3;
                dst[d..d + 3].copy_from_slice(&acc);
            }
        });

    let mut vert = vec![0.0f32; img.len()];
    vert.par_chunks_exact_mut(row_len)
        .enumerate()
        .for_each(|(r, dst)| {
            for c in 0..width {
                let mut acc = [0.0f32; 3];
                for (&off, &wt) in offsets.iter().zip(K.iter()) {
                    let sy = (r as isize + off).clamp(0, max_y) as usize;
                    let sx = sy * row_len + c * 3;
                    acc[0] += horiz[sx] * wt;
                    acc[1] += horiz[sx + 1] * wt;
                    acc[2] += horiz[sx + 2] * wt;
                }
                let d = c * 3;
                dst[d..d + 3].copy_from_slice(&acc);
            }
        });
    vert
}

fn wavelet_low_freq(src: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut cur = src.to_vec();
    for level in 0..5 {
        let radius = 1usize << level;
        cur = wavelet_blur_step(&cur, width, height, radius);
    }
    cur
}

fn apply_wavelet_rgb(target_rgb: &mut [f32], ref_rgb: &[f32], width: usize, height: usize) {
    let target_low = wavelet_low_freq(target_rgb, width, height);
    let ref_low = wavelet_low_freq(ref_rgb, width, height);
    target_rgb
        .par_iter_mut()
        .zip(target_low.par_iter().zip(ref_low.par_iter()))
        .for_each(|(t, (&tl, &rl))| {
            *t = (*t - tl + rl).clamp(0.0, 1.0);
        });
}

/// Convert float32 `[0, 1]` RGB (+ optional alpha plane) into a [`DynamicImage`] at `bit_depth`.
pub fn assemble_dynamic_image(
    rgb_f32: &[f32],
    alpha_f32: Option<&[f32]>,
    width: u32,
    height: u32,
    bit_depth: BitDepth,
) -> Result<DynamicImage> {
    let npix = width as usize * height as usize;
    assert_eq!(rgb_f32.len(), npix * 3);
    if let Some(a) = alpha_f32 {
        assert_eq!(a.len(), npix);
    }

    match (alpha_f32, bit_depth) {
        (None, BitDepth::Bits8) => {
            let mut raw = Vec::with_capacity(npix * 3);
            for &v in rgb_f32 {
                raw.push((v * 255.0).round().clamp(0.0, 255.0) as u8);
            }
            RgbImage::from_raw(width, height, raw)
                .map(DynamicImage::ImageRgb8)
                .ok_or_else(|| ImageError::InvalidInput("failed to assemble Rgb8".to_string()))
        }
        (Some(alpha), BitDepth::Bits8) => {
            let mut raw = Vec::with_capacity(npix * 4);
            for (px, &a) in rgb_f32.as_chunks::<3>().0.iter().zip(alpha.iter()) {
                raw.push((px[0] * 255.0).round().clamp(0.0, 255.0) as u8);
                raw.push((px[1] * 255.0).round().clamp(0.0, 255.0) as u8);
                raw.push((px[2] * 255.0).round().clamp(0.0, 255.0) as u8);
                raw.push((a * 255.0).round().clamp(0.0, 255.0) as u8);
            }
            RgbaImage::from_raw(width, height, raw)
                .map(DynamicImage::ImageRgba8)
                .ok_or_else(|| ImageError::InvalidInput("failed to assemble Rgba8".to_string()))
        }
        (None, BitDepth::Bits16) => {
            let mut raw = Vec::with_capacity(npix * 3);
            for &v in rgb_f32 {
                raw.push((v * 65535.0).round().clamp(0.0, 65535.0) as u16);
            }
            image::ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width, height, raw)
                .map(DynamicImage::ImageRgb16)
                .ok_or_else(|| ImageError::InvalidInput("failed to assemble Rgb16".to_string()))
        }
        (Some(alpha), BitDepth::Bits16) => {
            let mut raw = Vec::with_capacity(npix * 4);
            for (px, &a) in rgb_f32.as_chunks::<3>().0.iter().zip(alpha.iter()) {
                raw.push((px[0] * 65535.0).round().clamp(0.0, 65535.0) as u16);
                raw.push((px[1] * 65535.0).round().clamp(0.0, 65535.0) as u16);
                raw.push((px[2] * 65535.0).round().clamp(0.0, 65535.0) as u16);
                raw.push((a * 65535.0).round().clamp(0.0, 65535.0) as u16);
            }
            image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::from_raw(width, height, raw)
                .map(DynamicImage::ImageRgba16)
                .ok_or_else(|| ImageError::InvalidInput("failed to assemble Rgba16".to_string()))
        }
    }
}

/// Encode `img` into `format` bytes preserving `icc_profile` where the encoder supports it
/// and honoring `quality` (`1..=100`) for JPEG.
pub fn encode_image_bytes(
    img: &DynamicImage,
    format: ImageFormat,
    quality: u8,
    icc_profile: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    match format {
        ImageFormat::Png => {
            let mut encoder = PngEncoder::new(&mut buf);
            if let Some(icc) = icc_profile {
                let _ = encoder.set_icc_profile(icc.to_vec());
            }
            img.write_with_encoder(encoder)?;
        }
        ImageFormat::Jpeg => {
            let q = quality.clamp(1, 100);
            let mut encoder = JpegEncoder::new_with_quality(&mut buf, q);
            if let Some(icc) = icc_profile {
                let _ = encoder.set_icc_profile(icc.to_vec());
            }
            // JPEG has no alpha channel; flatten cleanly to RGB8.
            let rgb = img.to_rgb8();
            encoder.encode(
                rgb.as_raw(),
                rgb.width(),
                rgb.height(),
                ColorType::Rgb8.into(),
            )?;
        }
        ImageFormat::Tiff => {
            let mut encoder = TiffEncoder::new(&mut buf);
            if let Some(icc) = icc_profile {
                let _ = encoder.set_icc_profile(icc.to_vec());
            }
            img.write_with_encoder(encoder)?;
        }
        ImageFormat::WebP => {
            let encoder = WebPEncoder::new_lossless(&mut buf);
            let img8 = match img {
                DynamicImage::ImageRgb8(_) | DynamicImage::ImageRgba8(_) => img.clone(),
                other => DynamicImage::ImageRgba8(other.to_rgba8()),
            };
            img8.write_with_encoder(encoder)?;
        }
        other => {
            img.write_to(&mut buf, other)?;
        }
    }
    Ok(buf.into_inner())
}

/// Write `img` to `output`, preserving ICC profile and respecting `quality` for JPEG.
pub fn save_dynamic_image(
    img: &DynamicImage,
    output: &Path,
    quality: u8,
    icc_profile: Option<&[u8]>,
) -> Result<()> {
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let format = ImageFormat::from_path(output).unwrap_or(ImageFormat::Png);
    let bytes = encode_image_bytes(img, format, quality, icc_profile)?;
    std::fs::write(output, bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adain_matches_reference_channel_statistics() {
        let mut target = vec![0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.2, 0.5, 0.9, 0.3, 0.4, 0.5];
        let reference = vec![0.5, 0.1, 0.2, 0.9, 0.4, 0.6, 0.6, 0.3, 0.5, 0.7, 0.2, 0.4];
        apply_color_fix(&mut target, &reference, 2, 2, ColorFix::Adain);
        let (tm, ts) = channel_mean_std(&target);
        let (rm, rs) = channel_mean_std(&reference);
        for c in 0..3 {
            assert!((tm[c] - rm[c]).abs() < 1e-4, "mean mismatch c={c}");
            assert!((ts[c] - rs[c]).abs() < 1e-4, "std mismatch c={c}");
        }
    }

    #[test]
    fn wavelet_preserves_high_frequency_and_shifts_base_tone() {
        // Uniform low-freq shift between ref (+0.2) and target
        let mut target = vec![0.3f32; 16 * 16 * 3];
        target[0] = 0.6; // high-freq impulse on pixel 0
        target[1] = 0.6;
        target[2] = 0.6;
        let reference = vec![0.5f32; 16 * 16 * 3];
        apply_color_fix(&mut target, &reference, 16, 16, ColorFix::Wavelet);
        // Far from impulse, pixels should shift closely to 0.5.
        assert!((target[(12 * 16 + 12) * 3] - 0.5).abs() < 1e-2);
        // High-frequency spike at pixel 0 should stay well above background.
        assert!(target[0] > target[(12 * 16 + 12) * 3] + 0.15);
    }

    #[test]
    fn resolves_aspect_ratio_and_encodes_16bit_rgba() {
        assert_eq!(
            resolve_target_dimensions(100, 50, Some(200), None).unwrap(),
            (200, 100)
        );
        assert_eq!(
            resolve_target_dimensions(100, 50, None, Some(25)).unwrap(),
            (50, 25)
        );
        let rgb = vec![0.5f32; 4 * 4 * 3];
        let alpha = vec![0.25f32; 4 * 4];
        let img = assemble_dynamic_image(&rgb, Some(&alpha), 4, 4, BitDepth::Bits16).unwrap();
        assert!(matches!(img, DynamicImage::ImageRgba16(_)));
        let png = encode_image_bytes(&img, ImageFormat::Png, 92, None).unwrap();
        assert!(png.starts_with(b"\x89PNG"));
    }

    #[test]
    fn color_fix_none_preserves_pixels_and_jpeg_tiff_webp_encode() {
        let orig = vec![
            0.1, 0.4, 0.7, 0.2, 0.5, 0.8, 0.3, 0.6, 0.9, 0.15, 0.25, 0.35,
        ];
        let mut target = orig.clone();
        let reference = vec![0.9; orig.len()];
        apply_color_fix(&mut target, &reference, 2, 2, ColorFix::None);
        assert_eq!(target, orig);

        let rgb = assemble_dynamic_image(&orig, None, 2, 2, BitDepth::Bits8).unwrap();
        let jpg = encode_image_bytes(&rgb, ImageFormat::Jpeg, 85, None).unwrap();
        assert!(jpg.starts_with(&[0xFF, 0xD8, 0xFF]));
        let tiff = encode_image_bytes(&rgb, ImageFormat::Tiff, 90, None).unwrap();
        assert!(!tiff.is_empty());
        let webp = encode_image_bytes(&rgb, ImageFormat::WebP, 90, None).unwrap();
        assert!(webp.starts_with(b"RIFF"));
    }
}
