//! Crate-internal raw pointer access and safe-bounded zero-copy external
//! buffer interop (`ExternalBufferView`).
//!
//! `as_raw_ptr` exposes the inline buffer to other modules in this crate that
//! dispatch to the C++ bridge directly. [`InlineArray::external_buffer_view`]
//! exposes the evaluated, row-contiguous backing Metal buffer handle and
//! unified-memory pointer without copying.

use std::ffi::c_void;

use super::InlineArray;
use super::RawBuf;
use super::ffi::mlx_inline_metal_buffer_info;

/// Zero-copy view of an evaluated, row-contiguous [`InlineArray`]'s backing
/// buffer for bridging with `MetalBuffer` / `IoSurface` without CPU copies.
///
/// The pointers are only valid while the source [`InlineArray`] (or another
/// reference sharing its backing buffer) remains alive and unmutated.
#[derive(Debug, Clone, Copy)]
pub struct ExternalBufferView {
    /// Backend buffer handle (`MTL::Buffer*` when Metal is active, otherwise null).
    pub mtl_buffer: *mut c_void,
    /// Base unified-memory pointer of the backing allocation.
    pub data_ptr: *const c_void,
    /// Byte offset from `data_ptr` / `mtl_buffer` to element 0 of this array.
    pub byte_offset: usize,
    /// Logical byte length (`self.nbytes()`).
    pub nbytes: usize,
}

impl ExternalBufferView {
    /// Return a bounds-checked byte slice view into unified memory.
    ///
    /// # Safety
    /// Caller must ensure the backing [`InlineArray`] is still alive, no GPU
    /// command is currently mutating the buffer, and `data_ptr + byte_offset`
    /// is readable on the host (true for Apple Silicon unified memory).
    #[inline]
    pub unsafe fn as_bytes(&self) -> &[u8] {
        // SAFETY: invariant documented on this unsafe method; caller guarantees
        // liveness and non-aliasing for the returned lifetime.
        unsafe {
            let start = (self.data_ptr as *const u8).add(self.byte_offset);
            std::slice::from_raw_parts(start, self.nbytes)
        }
    }
}

impl InlineArray {
    /// Return a const raw pointer to the inline buffer (for C++ bridge calls).
    #[inline]
    pub(crate) fn as_raw_ptr(&self) -> *const RawBuf {
        &self.raw
    }

    /// Return a zero-copy [`ExternalBufferView`] when this array is already
    /// evaluated (`is_available()`), row-contiguous, and backed by a buffer.
    ///
    /// Does NOT trigger evaluation — returns `None` for lazy/unevaluated or
    /// non-contiguous views so callers control synchronization explicitly.
    #[inline]
    pub fn external_buffer_view(&self) -> Option<ExternalBufferView> {
        let mut mtl_buffer: *mut c_void = std::ptr::null_mut();
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        let mut byte_offset: usize = 0;
        let mut nbytes: usize = 0;
        // SAFETY: `&self.raw` is a live initialized array; out-pointers point
        // to initialized stack locals that outlive the call.
        let rc = unsafe {
            mlx_inline_metal_buffer_info(
                &self.raw,
                &mut mtl_buffer,
                &mut host_ptr,
                &mut byte_offset,
                &mut nbytes,
            )
        };
        if rc != 0 || host_ptr.is_null() {
            return None;
        }
        Some(ExternalBufferView {
            mtl_buffer,
            data_ptr: host_ptr as *const c_void,
            byte_offset,
            nbytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_buffer_view_exposes_evaluated_contiguous_bytes() {
        let data = [1.5f32, -2.25, 3.0, 4.5];
        let arr = InlineArray::from_f32_slice(&data, &[2, 2]);
        arr.eval();
        let view = arr
            .external_buffer_view()
            .expect("evaluated contiguous array should expose ExternalBufferView");
        assert_eq!(view.nbytes, std::mem::size_of_val(&data));
        // SAFETY: `arr` is alive, evaluated, and unmutated.
        let bytes = unsafe { view.as_bytes() };
        let got: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(got, data);

        // Non-contiguous transpose must return None rather than exposing wrong strides.
        let transposed = arr.transpose_axes(&[1, 0]);
        transposed.eval();
        assert!(transposed.external_buffer_view().is_none());
    }
}
