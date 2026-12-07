//! Tile grid scheduling, replicate padding, PyTorch-compatible float bicubic
//! resampling, and boundary-aware Hanning blending windows.

use std::borrow::Cow;
use std::f32::consts::PI;

use rayon::prelude::*;

/// Compute top/left tile start coordinates covering `length` with `tile` and `stride`,
/// snapping the final tile flush to `length - tile` when needed.
pub fn tile_positions(length: usize, tile: usize, stride: usize) -> Vec<usize> {
    assert!(tile > 0, "tile size must be positive");
    assert!(stride > 0, "tile stride must be positive");
    if length <= tile {
        return vec![0];
    }
    let mut positions: Vec<usize> = (0..(length - tile)).step_by(stride).collect();
    if positions.last().copied().unwrap_or(0) + tile < length {
        positions.push(length - tile);
    }
    positions
}

/// Replicate-pad an HWC `[H, W, 3]` RGB buffer on the bottom and right edges so both
/// spatial dimensions are at least `min_tile`, borrowing `rgb` without copying when
/// padding is unnecessary.
///
/// Returns `(padded_rgb, padded_h, padded_w)`.
pub fn pad_to_min_tile_rgb<'a>(
    rgb: &'a [f32],
    height: usize,
    width: usize,
    min_tile: usize,
) -> (Cow<'a, [f32]>, usize, usize) {
    assert_eq!(rgb.len(), height * width * 3);
    assert!(height > 0 && width > 0, "image dimensions must be positive");
    let padded_h = height.max(min_tile);
    let padded_w = width.max(min_tile);
    if padded_h == height && padded_w == width {
        return (Cow::Borrowed(rgb), height, width);
    }
    let mut out = vec![0.0f32; padded_h * padded_w * 3];
    for r in 0..padded_h {
        let sr = r.min(height - 1);
        for c in 0..padded_w {
            let sc = c.min(width - 1);
            let src_idx = (sr * width + sc) * 3;
            let dst_idx = (r * padded_w + c) * 3;
            out[dst_idx..dst_idx + 3].copy_from_slice(&rgb[src_idx..src_idx + 3]);
        }
    }
    (Cow::Owned(out), padded_h, padded_w)
}

#[inline]
fn cubic_conv1(x: f64) -> f64 {
    const A: f64 = -0.75;
    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
}

#[inline]
fn cubic_conv2(x: f64) -> f64 {
    const A: f64 = -0.75;
    ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
}

struct BicubicAxisPlan {
    indices: Vec<[usize; 4]>,
    weights: Vec<[f32; 4]>,
}

fn plan_bicubic_axis(src_len: usize, dst_len: usize) -> BicubicAxisPlan {
    let scale = src_len as f64 / dst_len as f64;
    let max_idx = (src_len - 1) as isize;
    let mut indices = Vec::with_capacity(dst_len);
    let mut weights = Vec::with_capacity(dst_len);

    for dst in 0..dst_len {
        let real = scale * (dst as f64 + 0.5) - 0.5;
        let base = real.floor() as isize;
        let t = real - base as f64;

        let i0 = (base - 1).clamp(0, max_idx) as usize;
        let i1 = base.clamp(0, max_idx) as usize;
        let i2 = (base + 1).clamp(0, max_idx) as usize;
        let i3 = (base + 2).clamp(0, max_idx) as usize;

        let w0 = cubic_conv2(t + 1.0) as f32;
        let w1 = cubic_conv1(t) as f32;
        let w2 = cubic_conv1(1.0 - t) as f32;
        let w3 = cubic_conv2(2.0 - t) as f32;

        indices.push([i0, i1, i2, i3]);
        weights.push([w0, w1, w2, w3]);
    }

    BicubicAxisPlan { indices, weights }
}

/// Resize an HWC `[src_h, src_w, CHANNELS]` float32 buffer to `[dst_h, dst_w, CHANNELS]`,
/// matching PyTorch `F.interpolate(..., mode="bicubic", align_corners=False).clamp(0.0, 1.0)`.
pub fn bicubic_resize_channels_f32<const CHANNELS: usize>(
    src: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    assert!(CHANNELS > 0);
    assert_eq!(src.len(), src_h * src_w * CHANNELS);
    assert!(src_h > 0 && src_w > 0 && dst_h > 0 && dst_w > 0);
    if src_h == dst_h && src_w == dst_w {
        return src.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    }

    let x_plan = plan_bicubic_axis(src_w, dst_w);
    let y_plan = plan_bicubic_axis(src_h, dst_h);

    // Horizontal pass: [src_h, src_w, C] -> [src_h, dst_w, C] (unclamped intermediate).
    let mut horiz = vec![0.0f32; src_h * dst_w * CHANNELS];
    horiz
        .par_chunks_exact_mut(dst_w * CHANNELS)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let src_row = &src[r * src_w * CHANNELS..(r + 1) * src_w * CHANNELS];
            for (c, (idx, w)) in x_plan.indices.iter().zip(x_plan.weights.iter()).enumerate() {
                let o0 = idx[0] * CHANNELS;
                let o1 = idx[1] * CHANNELS;
                let o2 = idx[2] * CHANNELS;
                let o3 = idx[3] * CHANNELS;
                let d = c * CHANNELS;
                for ch in 0..CHANNELS {
                    dst_row[d + ch] = src_row[o0 + ch] * w[0]
                        + src_row[o1 + ch] * w[1]
                        + src_row[o2 + ch] * w[2]
                        + src_row[o3 + ch] * w[3];
                }
            }
        });

    // Vertical pass: [src_h, dst_w, C] -> [dst_h, dst_w, C], clamped to [0, 1].
    let mut out = vec![0.0f32; dst_h * dst_w * CHANNELS];
    let row_elems = dst_w * CHANNELS;
    out.par_chunks_exact_mut(row_elems)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let idx = y_plan.indices[r];
            let w = y_plan.weights[r];
            let r0 = &horiz[idx[0] * row_elems..(idx[0] + 1) * row_elems];
            let r1 = &horiz[idx[1] * row_elems..(idx[1] + 1) * row_elems];
            let r2 = &horiz[idx[2] * row_elems..(idx[2] + 1) * row_elems];
            let r3 = &horiz[idx[3] * row_elems..(idx[3] + 1) * row_elems];
            for k in 0..row_elems {
                let v = r0[k] * w[0] + r1[k] * w[1] + r2[k] * w[2] + r3[k] * w[3];
                dst_row[k] = v.clamp(0.0, 1.0);
            }
        });

    out
}

/// Resize an HWC `[src_h, src_w, 3]` float32 RGB image to `[dst_h, dst_w, 3]`,
/// matching PyTorch `F.interpolate(..., mode="bicubic", align_corners=False).clamp(0.0, 1.0)`.
pub fn bicubic_resize_rgb_f32(
    src: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    bicubic_resize_channels_f32::<3>(src, src_h, src_w, dst_h, dst_w)
}

/// Resize a single-channel `[src_h, src_w]` float32 plane (e.g. RGBA alpha) to `[dst_h, dst_w]`.
pub fn bicubic_resize_plane_f32(
    src: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    bicubic_resize_channels_f32::<1>(src, src_h, src_w, dst_h, dst_w)
}

/// Boundary-aware Hanning blend weights shaped `[height * width]` (row-major).
///
/// Outer image boundaries keep weight `1.0` over the half-window toward the edge, matching
/// `kandinsky_image_sr.tiling.boundary_aware_window`.
pub fn boundary_aware_window(
    height: usize,
    width: usize,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
) -> Vec<f32> {
    let mut wy: Vec<f32> = (0..height)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / height as f32).cos())
        .collect();
    let mut wx: Vec<f32> = (0..width)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / width as f32).cos())
        .collect();

    if top {
        wy[..height / 2].fill(1.0);
    }
    if bottom {
        wy[height / 2..].fill(1.0);
    }
    if left {
        wx[..width / 2].fill(1.0);
    }
    if right {
        wx[width / 2..].fill(1.0);
    }

    let mut window = Vec::with_capacity(height * width);
    for &y in &wy {
        for &x in &wx {
            window.push(y * x);
        }
    }
    window
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_positions_snap_last_tile_to_edge() {
        assert_eq!(tile_positions(100, 128, 64), vec![0]);
        assert_eq!(tile_positions(256, 128, 96), vec![0, 96, 128]);
        assert_eq!(tile_positions(256, 128, 128), vec![0, 128]);
    }

    #[test]
    fn pad_to_min_tile_borrows_unpadded_and_replicates_edges() {
        let large = vec![0.5f32; 4 * 4 * 3];
        let (borrowed, lh, lw) = pad_to_min_tile_rgb(&large, 4, 4, 4);
        assert_eq!((lh, lw), (4, 4));
        assert!(matches!(borrowed, Cow::Borrowed(_)));

        let src = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]; // 1x2
        let (padded, ph, pw) = pad_to_min_tile_rgb(&src, 1, 2, 3);
        assert_eq!((ph, pw), (3, 3));
        assert!(matches!(padded, Cow::Owned(_)));
        let idx = (2 * 3 + 2) * 3;
        assert_eq!(&padded[idx..idx + 3], &[0.4, 0.5, 0.6]);
    }

    #[test]
    fn boundary_window_keeps_outer_edges_at_one() {
        let w = boundary_aware_window(8, 8, true, true, true, true);
        assert!(w.iter().all(|&v| (v - 1.0).abs() < 1e-6));

        let inner = boundary_aware_window(8, 8, false, false, false, false);
        assert!(inner[0].abs() < 1e-6);
        assert!((inner[4 * 8 + 4] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn bicubic_preserves_constant_and_identity_rgb_and_plane() {
        let constant = vec![0.42f32; 8 * 10 * 3];
        let resized = bicubic_resize_rgb_f32(&constant, 8, 10, 24, 30);
        assert_eq!(resized.len(), 24 * 30 * 3);
        for &v in &resized {
            assert!((v - 0.42).abs() < 1e-5, "got {v}");
        }

        let ident: Vec<f32> = (0..(6 * 6 * 3)).map(|i| (i as f32) / 150.0).collect();
        let same = bicubic_resize_rgb_f32(&ident, 6, 6, 6, 6);
        assert_eq!(ident, same);

        let alpha = vec![0.73f32; 4 * 5];
        let alpha_up = bicubic_resize_plane_f32(&alpha, 4, 5, 16, 20);
        assert_eq!(alpha_up.len(), 16 * 20);
        for &v in &alpha_up {
            assert!((v - 0.73).abs() < 1e-5, "got {v}");
        }
    }
}
