//! Pure-`std` tile geometry, replicate padding, single-threaded PyTorch-compatible
//! float bicubic resampling, and boundary-aware Hanning blending windows.
//!
//! This module has no dependencies beyond `std`, so it can be compiled and measured in
//! isolation. [`crate::tiling`] re-exports these operations and adds the `rayon`-parallel
//! bicubic wrapper on top of the same per-row kernels defined here.

use std::borrow::Cow;

/// Compute top/left tile start coordinates covering `length` with `tile` and `stride`,
/// snapping the final tile flush to `length - tile` when needed.
pub(crate) fn tile_positions(length: usize, tile: usize, stride: usize) -> Vec<usize> {
    assert!(tile > 0, "tile size must be positive");
    assert!(stride > 0, "tile stride must be positive");
    if length <= tile {
        return vec![0];
    }
    let span = length - tile;
    let count = span.div_ceil(stride);
    let mut positions = vec![0usize; count + 1];
    for (k, slot) in positions[..count].iter_mut().enumerate() {
        *slot = k * stride;
    }
    positions[count] = span;
    positions
}

/// Replicate-pad an HWC `[H, W, 3]` RGB buffer on the bottom and right edges so both
/// spatial dimensions are at least `min_tile`, borrowing `rgb` without copying when
/// padding is unnecessary.
///
/// Returns `(padded_rgb, padded_h, padded_w)`.
pub(crate) fn pad_to_min_tile_rgb<'a>(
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
    let src_stride = width * 3;
    let dst_stride = padded_w * 3;
    let mut out = vec![0.0f32; padded_h * dst_stride];
    for (src_row, dst_row) in rgb
        .chunks_exact(src_stride)
        .zip(out.chunks_exact_mut(dst_stride))
    {
        dst_row[..src_stride].copy_from_slice(src_row);
        let edge = [
            src_row[src_stride - 3],
            src_row[src_stride - 2],
            src_row[src_stride - 1],
        ];
        for px in dst_row[src_stride..].as_chunks_mut::<3>().0 {
            *px = edge;
        }
    }
    let (filled, tail) = out.split_at_mut(height * dst_stride);
    let last_row = &filled[(height - 1) * dst_stride..];
    for dst_row in tail.chunks_exact_mut(dst_stride) {
        dst_row.copy_from_slice(last_row);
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

/// Per-output-coordinate source taps and weights for one resampled axis.
pub(crate) struct BicubicAxisPlan {
    pub(crate) indices: Vec<[usize; 4]>,
    pub(crate) weights: Vec<[f32; 4]>,
}

pub(crate) fn plan_bicubic_axis(src_len: usize, dst_len: usize) -> BicubicAxisPlan {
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

/// Horizontal pass for one source row: `[src_w, C] -> [dst_w, C]` (unclamped).
#[inline]
pub(crate) fn bicubic_horizontal_row<const CHANNELS: usize>(
    src_row: &[f32],
    dst_row: &mut [f32],
    x_plan: &BicubicAxisPlan,
) {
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
}

/// Vertical pass for one output row over the horizontally resized `horiz` buffer,
/// clamped to `[0, 1]`.
#[inline]
pub(crate) fn bicubic_vertical_row(
    horiz: &[f32],
    row_elems: usize,
    dst_row: &mut [f32],
    idx: [usize; 4],
    w: [f32; 4],
) {
    let r0 = &horiz[idx[0] * row_elems..(idx[0] + 1) * row_elems];
    let r1 = &horiz[idx[1] * row_elems..(idx[1] + 1) * row_elems];
    let r2 = &horiz[idx[2] * row_elems..(idx[2] + 1) * row_elems];
    let r3 = &horiz[idx[3] * row_elems..(idx[3] + 1) * row_elems];
    for k in 0..row_elems {
        let v = r0[k] * w[0] + r1[k] * w[1] + r2[k] * w[2] + r3[k] * w[3];
        dst_row[k] = v.clamp(0.0, 1.0);
    }
}

/// Single-threaded resize of an HWC `[src_h, src_w, CHANNELS]` float32 buffer to
/// `[dst_h, dst_w, CHANNELS]`, matching PyTorch
/// `F.interpolate(..., mode="bicubic", align_corners=False).clamp(0.0, 1.0)`.
#[allow(dead_code)] // The shipping path is the rayon wrapper in `tiling.rs`.
pub(crate) fn bicubic_resize_channels_f32_seq<const CHANNELS: usize>(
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

    let mut horiz = vec![0.0f32; src_h * dst_w * CHANNELS];
    for (r, dst_row) in horiz.chunks_exact_mut(dst_w * CHANNELS).enumerate() {
        let src_row = &src[r * src_w * CHANNELS..(r + 1) * src_w * CHANNELS];
        bicubic_horizontal_row::<CHANNELS>(src_row, dst_row, &x_plan);
    }

    let mut out = vec![0.0f32; dst_h * dst_w * CHANNELS];
    let row_elems = dst_w * CHANNELS;
    for (r, dst_row) in out.chunks_exact_mut(row_elems).enumerate() {
        bicubic_vertical_row(
            &horiz,
            row_elems,
            dst_row,
            y_plan.indices[r],
            y_plan.weights[r],
        );
    }

    out
}

fn hann_step(n: usize) -> (f64, f64) {
    let angle = 2.0 * std::f64::consts::PI / n as f64;
    (angle.cos(), angle.sin())
}

/// Boundary-aware Hanning blend weights shaped `[height * width]` (row-major).
///
/// Outer image boundaries keep weight `1.0` over the half-window toward the edge, matching
/// `kandinsky_image_sr.tiling.boundary_aware_window`.
pub(crate) fn boundary_aware_window(
    height: usize,
    width: usize,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
) -> Vec<f32> {
    if height == 0 || width == 0 {
        return Vec::new();
    }
    let (dy_c, dy_s) = hann_step(height);
    let (dx_c, dx_s) = hann_step(width);
    let half_h = height / 2;
    let half_w = width / 2;
    let mut window = vec![0.0f32; height * width];
    let (mut yc, mut ys) = (1.0f64, 0.0f64);
    for (y, row) in window.chunks_exact_mut(width).enumerate() {
        let wy = if (top && y < half_h) || (bottom && y >= half_h) {
            1.0f32
        } else {
            (0.5 - 0.5 * yc) as f32
        };
        let (mut xc, mut xs) = (1.0f64, 0.0f64);
        for (x, slot) in row.iter_mut().enumerate() {
            let wx = if (left && x < half_w) || (right && x >= half_w) {
                1.0f32
            } else {
                (0.5 - 0.5 * xc) as f32
            };
            *slot = wy * wx;
            let next_xc = xc * dx_c - xs * dx_s;
            let next_xs = xs * dx_c + xc * dx_s;
            xc = next_xc;
            xs = next_xs;
        }
        let next_yc = yc * dy_c - ys * dy_s;
        let next_ys = ys * dy_c + yc * dy_s;
        yc = next_yc;
        ys = next_ys;
    }
    window
}
