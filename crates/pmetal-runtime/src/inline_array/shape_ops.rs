#![allow(unsafe_code)]

//! Shape queries and shape-changing operations on [`InlineArray`].
//!
//! Covers layout queries (ndim, dim, shape, dtype), indexing/slicing
//! (concatenate_2, slice, slice_set, squeeze, expand_dims, transpose_axes,
//! cumsum, tril, index), broadcast / flatten, and scatter/put/tile helpers.

use std::mem::MaybeUninit;

use super::ffi::*;
use super::{InlineArray, RawBuf};

impl InlineArray {
    // ── Shape / dtype query ─────────────────────────────────────────────

    pub fn ndim(&self) -> i32 {
        unsafe { mlx_inline_ndim(&self.raw) }
    }

    /// Size of one axis; negative axes count from the end.
    ///
    /// # Panics
    /// If `axis` is outside `-ndim..ndim`, as slice indexing would.
    pub fn dim(&self, axis: i32) -> i32 {
        let shape = self.shape();
        let ndim = shape.len() as i32;
        let index = if axis < 0 { axis + ndim } else { axis };
        match usize::try_from(index).ok().and_then(|i| shape.get(i)) {
            Some(&len) => len,
            None => panic!("axis {axis} is out of range for an array with {ndim} dimensions"),
        }
    }

    /// The shape, borrowed from the array.
    pub fn shape(&self) -> &[i32] {
        let mut ndim = 0;
        // SAFETY: the pointer addresses `ndim` ints in the array's own shape
        // vector, which lives as long as `self` and which no `&self` method
        // changes. A 0-d array's pointer may be null or dangling, so it is
        // never turned into a slice.
        unsafe {
            let ptr = mlx_inline_shape(&self.raw, &mut ndim);
            if ndim <= 0 {
                &[]
            } else {
                std::slice::from_raw_parts(ptr, ndim as usize)
            }
        }
    }

    pub fn dtype_raw(&self) -> i32 {
        unsafe { mlx_inline_dtype(&self.raw) }
    }

    /// Returns the dtype as a [`crate::compat::Dtype`] enum.
    #[inline]
    pub fn dtype(&self) -> crate::compat::Dtype {
        crate::compat::Dtype::from_raw(self.dtype_raw())
    }

    // ── Indexing / slicing ──────────────────────────────────────────────

    #[inline]
    pub fn concatenate_2(&self, other: &Self, axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_concatenate_2(dst.as_mut_ptr(), &self.raw, &other.raw, axis);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    #[inline]
    pub fn where_cond(&self, a: &Self, b: &Self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_where(dst.as_mut_ptr(), &self.raw, &a.raw, &b.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// `self[start..stop]` along every axis, stride 1.
    ///
    /// # Panics
    /// If `start` and `stop` differ in length.
    #[inline]
    #[track_caller]
    pub fn slice(&self, start: &[i32], stop: &[i32]) -> Self {
        assert_eq!(
            start.len(),
            stop.len(),
            "slice: start and stop must name the same number of axes"
        );
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_slice(
                dst.as_mut_ptr(),
                &self.raw,
                start.as_ptr(),
                stop.as_ptr(),
                start.len() as i32,
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// A copy of `self` with `value` written into `[start..stop]`. When the
    /// caller drops its handle to `self` afterwards (`x = x.slice_set(..)`)
    /// MLX sees a sole owner and updates the buffer in place, with no
    /// allocation. Matches Python's `self.keys[..., prev:offset, :] = keys`.
    ///
    /// # Panics
    /// If `start` and `stop` differ in length.
    #[inline]
    #[track_caller]
    pub fn slice_set(&self, value: &Self, start: &[i32], stop: &[i32]) -> Self {
        assert_eq!(
            start.len(),
            stop.len(),
            "slice_set: start and stop must name the same number of axes"
        );
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_slice_set(
                dst.as_mut_ptr(),
                &self.raw,
                &value.raw,
                start.as_ptr(),
                stop.as_ptr(),
                start.len() as i32,
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    #[inline]
    pub fn repeat(&self, repeats: i32, axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_repeat(dst.as_mut_ptr(), &self.raw, repeats, axis);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    #[inline]
    pub fn squeeze(&self, axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_squeeze(dst.as_mut_ptr(), &self.raw, axis);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Remove the listed size-1 axes, like `mx.squeeze(a, axes)`.
    ///
    /// The axes name axes of `self`, negative ones counted from the end, in
    /// any order.
    #[inline]
    pub fn squeeze_axes(&self, axes: &[i32]) -> Self {
        if axes.is_empty() {
            return self.clone();
        }
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_squeeze_axes(
                dst.as_mut_ptr(),
                &self.raw,
                axes.as_ptr(),
                axes.len() as i32,
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    #[inline]
    pub fn expand_dims(&self, axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_expand_dims(dst.as_mut_ptr(), &self.raw, axis);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Insert a size-1 axis at each listed position, like
    /// `mx.expand_dims(a, axes)`.
    ///
    /// The axes are positions in the *output*, negative ones counted from
    /// its end, in any order: `[3]` with `[-2, -1]` is `[3, 1, 1]`.
    #[inline]
    pub fn expand_dims_axes(&self, axes: &[i32]) -> Self {
        if axes.is_empty() {
            return self.clone();
        }
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_expand_dims_axes(
                dst.as_mut_ptr(),
                &self.raw,
                axes.as_ptr(),
                axes.len() as i32,
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    #[inline]
    pub fn transpose_axes(&self, axes: &[i32]) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_transpose_axes(
                dst.as_mut_ptr(),
                &self.raw,
                axes.as_ptr(),
                axes.len() as i32,
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    #[inline]
    pub fn cumsum(&self, axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_cumsum(dst.as_mut_ptr(), &self.raw, axis);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    #[inline]
    pub fn tril(&self, k: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_tril(dst.as_mut_ptr(), &self.raw, k);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    #[inline]
    pub(crate) fn index_array(&self, indices: &Self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_index(dst.as_mut_ptr(), &self.raw, &indices.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Index or slice this array using the compatibility bridge.
    ///
    /// Supports gather indexing with an index array as well as
    /// integer and tuple/range slicing via `compat::indexing::IndexOp`.
    #[inline]
    pub fn index<Idx>(&self, idx: Idx) -> Self
    where
        Self: crate::compat::indexing::IndexOp<Idx>,
    {
        <Self as crate::compat::indexing::IndexOp<Idx>>::index(self, idx)
    }

    // ── Broadcast / flatten ─────────────────────────────────────────────

    pub fn broadcast_to(&self, shape: &[i32]) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_broadcast_to(
                dst.as_mut_ptr(),
                &self.raw,
                shape.as_ptr(),
                shape.len() as i32,
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    pub fn flatten(&self, start_axis: i32, end_axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_flatten(dst.as_mut_ptr(), &self.raw, start_axis, end_axis);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    // ── Tile / split / scatter / put ────────────────────────────────────

    pub fn tile(&self, reps: &[i32]) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_tile(
                dst.as_mut_ptr(),
                &self.raw,
                reps.as_ptr(),
                reps.len() as i32,
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Return a row-contiguous array (`mx.contiguous`), sharing storage when
    /// already compact (buffer <= `nbytes + 16 KiB`) and copying otherwise so
    /// small slices do not pin large prompt buffers.
    #[inline]
    pub fn contiguous(&self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        // SAFETY: `self.raw` is a live `mlx::core::array` and `dst` receives
        // one initialized output array from `mlx_inline_contiguous`.
        unsafe {
            mlx_inline_contiguous(dst.as_mut_ptr(), &self.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }
    /// Split into `sections` equal pieces along `axis`, like
    /// `mx.split(a, sections, axis)`. The axis must divide evenly; otherwise
    /// MLX's error is on the error channel and the result is empty.
    pub fn split_sections(&self, sections: i32, axis: i32) -> Vec<Self> {
        // One output slot per section, and a valid split has at most one
        // section per element of the axis. A count outside that is an error
        // MLX reports (one slot is enough for it to write nothing to), and
        // must not size the allocation: `sections` is the caller's.
        let axis_len = {
            let shape = self.shape();
            let index = if axis < 0 {
                axis + shape.len() as i32
            } else {
                axis
            };
            usize::try_from(index)
                .ok()
                .and_then(|i| shape.get(i))
                .copied()
                .unwrap_or(0)
        };
        let slots = match usize::try_from(sections) {
            Ok(n) if (1..=axis_len.max(1) as usize).contains(&n) => n,
            _ => 1,
        };
        let mut buf: Vec<MaybeUninit<RawBuf>> = (0..slots).map(|_| MaybeUninit::uninit()).collect();
        let mut out_count: i32 = 0;
        unsafe {
            mlx_inline_split_sections(
                buf[0].as_mut_ptr(),
                &self.raw,
                sections,
                axis,
                &mut out_count,
            );
        }
        debug_assert!(out_count as usize <= slots);
        (0..out_count as usize)
            .map(|i| unsafe {
                Self {
                    raw: buf[i].assume_init(),
                }
            })
            .collect()
    }

    /// Scatter-add: `self[indices] += updates` along `axis`.
    pub fn scatter_add_axis(&self, indices: &Self, updates: &Self, axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_scatter_add(
                dst.as_mut_ptr(),
                &self.raw,
                &indices.raw,
                &updates.raw,
                axis,
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }
    /// Put values at `indices` along `axis` (in-place scatter).
    pub fn put_along_axis_op(&self, indices: &Self, values: &Self, axis: i32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_put_along_axis(dst.as_mut_ptr(), &self.raw, &indices.raw, &values.raw, axis);
            Self {
                raw: dst.assume_init(),
            }
        }
    }
}
