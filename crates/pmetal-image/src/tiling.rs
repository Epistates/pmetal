//! Tile grid scheduling, replicate padding, PyTorch-compatible float bicubic
//! resampling, and boundary-aware Hanning blending windows.

use std::borrow::Cow;

use rayon::prelude::*;

use crate::tiling_math;

/// Compute top/left tile start coordinates covering `length` with `tile` and `stride`,
/// snapping the final tile flush to `length - tile` when needed.
pub fn tile_positions(length: usize, tile: usize, stride: usize) -> Vec<usize> {
    tiling_math::tile_positions(length, tile, stride)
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
    tiling_math::pad_to_min_tile_rgb(rgb, height, width, min_tile)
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

    let x_plan = tiling_math::plan_bicubic_axis(src_w, dst_w);
    let y_plan = tiling_math::plan_bicubic_axis(src_h, dst_h);

    // Horizontal pass: [src_h, src_w, C] -> [src_h, dst_w, C] (unclamped intermediate).
    let mut horiz = vec![0.0f32; src_h * dst_w * CHANNELS];
    horiz
        .par_chunks_exact_mut(dst_w * CHANNELS)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let src_row = &src[r * src_w * CHANNELS..(r + 1) * src_w * CHANNELS];
            tiling_math::bicubic_horizontal_row::<CHANNELS>(src_row, dst_row, &x_plan);
        });

    // Vertical pass: [src_h, dst_w, C] -> [dst_h, dst_w, C], clamped to [0, 1].
    let mut out = vec![0.0f32; dst_h * dst_w * CHANNELS];
    let row_elems = dst_w * CHANNELS;
    out.par_chunks_exact_mut(row_elems)
        .enumerate()
        .for_each(|(r, dst_row)| {
            tiling_math::bicubic_vertical_row(
                &horiz,
                row_elems,
                dst_row,
                y_plan.indices[r],
                y_plan.weights[r],
            );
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
    tiling_math::boundary_aware_window(height, width, top, bottom, left, right)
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

    #[test]
    fn parallel_bicubic_matches_sequential_bit_for_bit() {
        let src: Vec<f32> = (0..(7 * 9 * 3))
            .map(|i| ((i * 37 + 11) % 101) as f32 / 100.0)
            .collect();
        for (dh, dw) in [(21, 27), (3, 4), (7, 9), (14, 5)] {
            let par = bicubic_resize_channels_f32::<3>(&src, 7, 9, dh, dw);
            let seq = tiling_math::bicubic_resize_channels_f32_seq::<3>(&src, 7, 9, dh, dw);
            assert_eq!(par.len(), seq.len());
            assert!(
                par.iter()
                    .zip(&seq)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
}
