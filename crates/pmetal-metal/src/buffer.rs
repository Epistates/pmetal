#![allow(unsafe_code)]

//! GPU buffer management with type safety.
//!
//! This module provides typed GPU buffers that work with Metal's unified memory,
//! enabling zero-copy interop with MLX and CPU code.

use half::f16;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLDevice,
    MTLResourceOptions,
};
use std::marker::PhantomData;
use std::mem;
use std::ptr::NonNull;
use std::slice;
use std::sync::Arc;
use zerocopy::{FromBytes, IntoBytes};

use crate::context::{CommandQueueExt, MetalContext};
use crate::error::{MetalError, Result};

/// The fewest bytes Metal will allocate for a buffer.
const MIN_ALLOCATION: usize = 16;

/// Trait for types that provide access to a Metal buffer.
pub trait AsMetalBuffer {
    /// Get the underlying Metal buffer.
    fn as_metal_buffer(&self) -> &ProtocolObject<dyn MTLBuffer>;

    /// Get the number of elements in the buffer.
    fn len(&self) -> usize;

    /// Check if the buffer is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Buffer usage flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferUsage {
    /// Read by the GPU, written by the CPU. Allocated exactly as [`Shared`](Self::Shared).
    GpuReadOnly,
    /// Written by the GPU, read by the CPU. Allocated exactly as [`Shared`](Self::Shared).
    GpuWriteOnly,
    /// Read-write from both CPU and GPU (default for unified memory).
    Shared,
    /// GPU private storage (fastest, but no CPU access).
    Private,
}

impl BufferUsage {
    /// Convert to Metal resource options.
    fn to_metal_options(self) -> MTLResourceOptions {
        match self {
            BufferUsage::GpuReadOnly | BufferUsage::Shared | BufferUsage::GpuWriteOnly => {
                // Shared mode for unified memory - both CPU and GPU can access
                MTLResourceOptions::StorageModeShared
                    | MTLResourceOptions::HazardTrackingModeTracked
            }
            BufferUsage::Private => {
                // Private mode - GPU only, fastest
                MTLResourceOptions::StorageModePrivate
                    | MTLResourceOptions::HazardTrackingModeTracked
            }
        }
    }
}

/// A typed GPU buffer.
///
/// This wrapper provides type-safe access to Metal buffers with unified memory support.
/// On Apple Silicon, the buffer can be accessed from both CPU and GPU without explicit
/// copies.
pub struct MetalBuffer<T: Copy + FromBytes + IntoBytes> {
    /// The underlying Metal buffer.
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Number of elements in the buffer.
    len: usize,
    /// Buffer usage mode.
    usage: BufferUsage,
    /// Reference-counted ownership token shared across `Clone` and `reinterpret`
    /// handles so safe mutable slice accessors (`as_mut_slice`, `copy_from_slice`)
    /// can enforce unique CPU ownership at runtime and prevent `&mut` aliasing UB.
    owner: Arc<()>,
    /// Phantom data for type safety.
    _phantom: PhantomData<T>,
}

/// Cloning a buffer clones the GPU handle, not the underlying memory: both
/// values refer to the same `MTLBuffer` allocation (as does [`MetalBuffer::reinterpret`]).
///
/// While multiple handles exist (`Arc::strong_count > 1`), read-only access
/// (`as_slice`, `copy_to_slice`, `to_vec`) remains allowed, whereas safe mutable
/// CPU access (`as_mut_slice`, `copy_from_slice`) refuses aliasing to uphold
/// Rust's `&mut` exclusivity invariant.
impl<T: Copy + FromBytes + IntoBytes> Clone for MetalBuffer<T> {
    fn clone(&self) -> Self {
        Self {
            buffer: self.buffer.clone(),
            len: self.len,
            usage: self.usage,
            owner: Arc::clone(&self.owner),
            _phantom: PhantomData,
        }
    }
}

impl<T: Copy + FromBytes + IntoBytes> AsMetalBuffer for MetalBuffer<T> {
    fn as_metal_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buffer
    }

    fn len(&self) -> usize {
        self.len
    }
}

impl<T: Copy + FromBytes + IntoBytes> MetalBuffer<T> {
    /// Create a new buffer with uninitialized contents.
    ///
    /// # Arguments
    ///
    /// * `ctx` - Metal context
    /// * `len` - Number of elements
    /// * `usage` - Buffer usage mode
    ///
    /// # Errors
    ///
    /// Returns an error if buffer creation fails (e.g., out of memory).
    pub fn new(ctx: &MetalContext, len: usize, usage: BufferUsage) -> Result<Self> {
        let size =
            len.checked_mul(mem::size_of::<T>())
                .ok_or_else(|| MetalError::BufferCreation {
                    size: usize::MAX,
                    reason: format!(
                        "Buffer size overflow: {} elements * {} bytes/element",
                        len,
                        mem::size_of::<T>()
                    ),
                })?;
        let options = usage.to_metal_options();

        // Metal cannot allocate zero bytes; an empty tensor holds the minimum.
        let allocation = size.max(MIN_ALLOCATION);
        let buffer = ctx
            .device()
            .newBufferWithLength_options(allocation, options)
            .ok_or_else(|| MetalError::BufferCreation {
                size,
                reason: "Device returned null".to_string(),
            })?;

        Ok(Self {
            buffer,
            len,
            usage,
            owner: Arc::new(()),
            _phantom: PhantomData,
        })
    }

    /// Create a new buffer initialized with zeros.
    ///
    /// A private buffer has no CPU access, so the GPU clears it.
    pub fn zeros(ctx: &MetalContext, len: usize, usage: BufferUsage) -> Result<Self> {
        let mut buffer = Self::new(ctx, len, usage)?;

        if usage == BufferUsage::Private {
            buffer.clear_on_gpu(ctx)?;
        } else {
            // Zero the buffer contents
            buffer.as_mut_slice().fill(T::new_zeroed());
        }

        Ok(buffer)
    }

    /// Fill the whole allocation with zero bytes on the GPU and wait for it.
    fn clear_on_gpu(&self, ctx: &MetalContext) -> Result<()> {
        let command_buffer = ctx.command_queue().new_command_buffer()?;
        let encoder = command_buffer
            .blitCommandEncoder()
            .ok_or(MetalError::EncoderCreation)?;
        encoder.fillBuffer_range_value(&self.buffer, (0..self.buffer.length()).into(), 0);
        encoder.endEncoding();
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        match command_buffer.error() {
            Some(error) => Err(MetalError::ExecutionFailed(error.to_string())),
            None => Ok(()),
        }
    }

    /// Create a new buffer from existing data.
    ///
    /// # Arguments
    ///
    /// * `ctx` - Metal context
    /// * `data` - Source data to copy
    /// * `usage` - Buffer usage mode
    pub fn from_slice(ctx: &MetalContext, data: &[T], usage: BufferUsage) -> Result<Self> {
        if usage == BufferUsage::Private {
            return Err(MetalError::InvalidConfig(
                "Cannot create Private buffer from slice (no CPU access)".to_string(),
            ));
        }

        if data.is_empty() {
            return Self::new(ctx, 0, usage);
        }

        let size = std::mem::size_of_val(data);
        let options = usage.to_metal_options();

        // Create buffer with data
        let data_ptr = NonNull::new(data.as_ptr() as *mut std::ffi::c_void).ok_or_else(|| {
            MetalError::BufferCreation {
                size,
                reason: "Null data pointer".to_string(),
            }
        })?;

        // SAFETY:
        // 1. data_ptr is a NonNull pointer obtained from a valid slice, so it's non-null
        //    and properly aligned for T
        // 2. The size is computed from data.len() * size_of::<T>(), matching the slice's memory
        // 3. Metal's newBufferWithBytes_length_options copies the data into the buffer,
        //    so the source slice can be safely dropped after this call
        // 4. The Copy + FromBytes + IntoBytes bounds on T ensure the data is safely transmutable
        let buffer = unsafe {
            ctx.device()
                .newBufferWithBytes_length_options(data_ptr, size, options)
        }
        .ok_or_else(|| MetalError::BufferCreation {
            size,
            reason: "Device returned null".to_string(),
        })?;

        Ok(Self {
            buffer,
            len: data.len(),
            usage,
            owner: Arc::new(()),
            _phantom: PhantomData,
        })
    }

    /// Get the number of elements in the buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if the buffer is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Get the size in bytes.
    #[inline]
    pub fn size_bytes(&self) -> usize {
        // Safe: len was validated in new(), but use saturating_mul defensively
        self.len.saturating_mul(mem::size_of::<T>())
    }

    /// Get the buffer usage mode.
    #[inline]
    pub fn usage(&self) -> BufferUsage {
        self.usage
    }

    /// Get a reference to the underlying Metal buffer.
    #[inline]
    pub fn metal_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buffer
    }

    /// Get a retained clone of the underlying Metal buffer.
    pub fn as_retained(&self) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        self.buffer.clone()
    }

    /// Reinterpret this buffer as a `MetalBuffer<U>` without copying.
    ///
    /// `T` and `U` must have the same size (checked at compile time via a
    /// `const` assert). The underlying `MTLBuffer` allocation is shared —
    /// both the original and the returned buffer point to the same GPU memory.
    /// This mirrors C's type-punning of a raw pointer: the bytes are identical,
    /// only the Rust element type changes.
    ///
    /// # Use case
    ///
    /// Metal does not distinguish `half` from `uint16_t` at the buffer level;
    /// both are 2-byte values. Use this to adapt a `MetalBuffer<f16>` into a
    /// `MetalBuffer<u16>` (or vice-versa) when a kernel struct requires the
    /// opposite type but the memory layout is identical.
    ///
    /// # Panics
    ///
    /// Panics at compile time if `size_of::<T>() != size_of::<U>()`.
    pub fn reinterpret<U: Copy + FromBytes + IntoBytes>(&self) -> MetalBuffer<U> {
        const {
            assert!(
                mem::size_of::<T>() == mem::size_of::<U>(),
                "reinterpret requires equal element sizes"
            );
            assert!(
                mem::align_of::<U>() <= mem::align_of::<T>(),
                "reinterpret target alignment must not exceed source alignment"
            );
        };
        if self.usage != BufferUsage::Private && self.len > 0 {
            let ptr = self.buffer.contents().as_ptr() as usize;
            assert!(
                ptr.is_multiple_of(mem::align_of::<U>()),
                "reinterpret buffer pointer is not aligned for target type"
            );
        }
        MetalBuffer {
            buffer: self.buffer.clone(),
            len: self.len,
            usage: self.usage,
            owner: Arc::clone(&self.owner),
            _phantom: PhantomData,
        }
    }

    /// Get a raw pointer to the buffer contents.
    ///
    /// Returns `None` for private buffers (no CPU access).
    pub fn as_ptr(&self) -> Option<*const T> {
        if self.usage == BufferUsage::Private {
            return None;
        }

        let contents = self.buffer.contents();
        Some(contents.as_ptr() as *const T)
    }

    /// Get a mutable raw pointer to the buffer contents.
    ///
    /// Returns `None` for private buffers (no CPU access).
    pub fn as_mut_ptr(&self) -> Option<*mut T> {
        if self.usage == BufferUsage::Private {
            return None;
        }

        let contents = self.buffer.contents();
        Some(contents.as_ptr() as *mut T)
    }

    /// Get the raw underlying pointer (returns null for `BufferUsage::Private`
    /// without invoking `MTLBuffer::contents()` UB).
    pub fn contents_ptr(&self) -> *mut std::ffi::c_void {
        if self.usage == BufferUsage::Private {
            return std::ptr::null_mut();
        }
        self.buffer.contents().as_ptr()
    }

    /// Get the buffer contents as a slice.
    ///
    /// # Panics
    ///
    /// Panics if the buffer is private (no CPU access).
    pub fn as_slice(&self) -> &[T] {
        assert!(
            self.usage != BufferUsage::Private,
            "Cannot get slice of private buffer"
        );
        self.as_slice_unchecked()
    }

    /// Get the buffer contents as a mutable slice.
    ///
    /// # Panics
    ///
    /// Panics if the buffer is private (no CPU access) or if another handle
    /// aliases this allocation (via `Clone` or `reinterpret`).
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        assert!(
            self.usage != BufferUsage::Private,
            "Cannot get mutable slice of private buffer"
        );
        assert!(
            Arc::get_mut(&mut self.owner).is_some(),
            "Cannot get mutable slice of aliased MetalBuffer (drop cloned/reinterpreted handles first)"
        );
        // SAFETY: `self.usage != Private` and `Arc::get_mut` proves this handle
        // is the unique Rust reference to the underlying allocation.
        unsafe { self.as_mut_slice_unchecked() }
    }

    /// Get the buffer contents as a slice without checking usage.
    #[inline]
    fn as_slice_unchecked(&self) -> &[T] {
        // SAFETY:
        // 1. buffer.contents() returns a NonNull pointer to the buffer's memory
        // 2. The memory is valid for self.len elements of type T
        // 3. T: Copy + FromBytes + IntoBytes ensures safe transmutation from raw bytes
        // 4. The buffer's StorageModeShared ensures CPU-accessible unified memory
        unsafe {
            let ptr = self.buffer.contents().as_ptr() as *const T;
            slice::from_raw_parts(ptr, self.len)
        }
    }

    /// Get the buffer contents as a mutable slice without checking usage or aliasing.
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// - The buffer is not `BufferUsage::Private`
    /// - No other CPU reference (including cloned/reinterpreted `MetalBuffer` handles)
    ///   or concurrent GPU command is reading or writing this allocation
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn as_mut_slice_unchecked(&self) -> &mut [T] {
        unsafe {
            let ptr = self.buffer.contents().as_ptr() as *mut T;
            slice::from_raw_parts_mut(ptr, self.len)
        }
    }

    /// Copy data from a slice into the buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The buffer is private
    /// - The slice length doesn't match the buffer length
    /// - Another handle aliases this buffer
    pub fn copy_from_slice(&mut self, data: &[T]) -> Result<()> {
        if self.usage == BufferUsage::Private {
            return Err(MetalError::InvalidConfig(
                "Cannot copy to private buffer".to_string(),
            ));
        }

        if data.len() != self.len {
            return Err(MetalError::BufferSizeMismatch {
                expected: self.len,
                actual: data.len(),
            });
        }

        if Arc::get_mut(&mut self.owner).is_none() {
            return Err(MetalError::InvalidConfig(
                "Cannot copy into aliased MetalBuffer".to_string(),
            ));
        }

        // SAFETY: checked non-private, exact length, and unique ownership via Arc::get_mut.
        let dst = unsafe { self.as_mut_slice_unchecked() };
        dst.copy_from_slice(data);

        Ok(())
    }

    /// Copy data from the buffer to a slice.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The buffer is private
    /// - The slice length doesn't match the buffer length
    pub fn copy_to_slice(&self, data: &mut [T]) -> Result<()> {
        if self.usage == BufferUsage::Private {
            return Err(MetalError::InvalidConfig(
                "Cannot copy from private buffer".to_string(),
            ));
        }

        if data.len() != self.len {
            return Err(MetalError::BufferSizeMismatch {
                expected: self.len,
                actual: data.len(),
            });
        }

        let src = self.as_slice_unchecked();
        data.copy_from_slice(src);

        Ok(())
    }

    /// Convert to a Vec, consuming the buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer is private.
    pub fn to_vec(&self) -> Result<Vec<T>> {
        if self.usage == BufferUsage::Private {
            return Err(MetalError::InvalidConfig(
                "Cannot convert private buffer to vec".to_string(),
            ));
        }

        Ok(self.as_slice_unchecked().to_vec())
    }
}

// SAFETY: MetalBuffer can be sent between threads when `T: Send`.
// Retained<ProtocolObject<dyn MTLBuffer>> and Arc<()> are thread-safe, and
// safe mutable access requires unique ownership (`Arc::get_mut`).
unsafe impl<T: Copy + FromBytes + IntoBytes + Send> Send for MetalBuffer<T> {}

// SAFETY: MetalBuffer can be shared between threads when `T: Sync`.
// Shared references only allow read-only CPU access; mutable CPU access
// requires `&mut self` AND unique ownership (`Arc::get_mut`), so safe Rust
// cannot race or alias mutable slices across threads or clones.
unsafe impl<T: Copy + FromBytes + IntoBytes + Sync> Sync for MetalBuffer<T> {}

impl<T: Copy + FromBytes + IntoBytes> std::fmt::Debug for MetalBuffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("len", &self.len)
            .field("size_bytes", &self.size_bytes())
            .field("usage", &self.usage)
            .field("type", &std::any::type_name::<T>())
            .finish()
    }
}

/// Type alias for half-precision float buffers.
pub type MetalBufferF16 = MetalBuffer<f16>;

/// Type alias for single-precision float buffers.
pub type MetalBufferF32 = MetalBuffer<f32>;

/// Type alias for 32-bit integer buffers.
pub type MetalBufferI32 = MetalBuffer<i32>;

/// Type alias for 32-bit unsigned integer buffers.
pub type MetalBufferU32 = MetalBuffer<u32>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buffer_creation() {
        let ctx = MetalContext::new().unwrap();

        let buffer: MetalBuffer<f32> = MetalBuffer::new(&ctx, 1024, BufferUsage::Shared).unwrap();
        assert_eq!(buffer.len(), 1024);
        assert_eq!(buffer.size_bytes(), 1024 * 4);
    }

    #[test]
    fn test_buffer_from_slice() {
        let ctx = MetalContext::new().unwrap();

        let data: Vec<f32> = (0..1024).map(|i| i as f32).collect();
        let buffer = MetalBuffer::from_slice(&ctx, &data, BufferUsage::Shared).unwrap();

        assert_eq!(buffer.len(), 1024);
        assert_eq!(buffer.as_slice(), &data);
    }

    #[test]
    fn test_buffer_copy() {
        let ctx = MetalContext::new().unwrap();

        let mut buffer: MetalBuffer<f32> =
            MetalBuffer::zeros(&ctx, 1024, BufferUsage::Shared).unwrap();

        let data: Vec<f32> = (0..1024).map(|i| i as f32).collect();
        buffer.copy_from_slice(&data).unwrap();

        let mut output = vec![0.0f32; 1024];
        buffer.copy_to_slice(&mut output).unwrap();

        assert_eq!(output, data);
    }

    /// A tensor with no elements is a valid thing to hold; Metal itself cannot
    /// allocate zero bytes, so the buffer must not ask it to.
    #[test]
    fn an_empty_buffer_is_valid() {
        let ctx = MetalContext::new().unwrap();

        let fresh: MetalBuffer<f32> = MetalBuffer::new(&ctx, 0, BufferUsage::Shared).unwrap();
        assert!(fresh.is_empty());
        assert_eq!(fresh.size_bytes(), 0);
        assert!(fresh.as_slice().is_empty());

        let zeroed: MetalBuffer<f32> = MetalBuffer::zeros(&ctx, 0, BufferUsage::Shared).unwrap();
        assert!(zeroed.to_vec().unwrap().is_empty());

        let copied = MetalBuffer::<f32>::from_slice(&ctx, &[], BufferUsage::Shared).unwrap();
        assert!(copied.is_empty());
        assert!(copied.as_slice().is_empty());
    }

    /// `zeros` on a private buffer clears it too; it cannot be read from the CPU,
    /// so the GPU copies it out to look.
    #[test]
    fn a_private_zeros_buffer_reads_back_as_zeros() {
        let ctx = MetalContext::new().unwrap();
        let len = 1 << 16;
        let private: MetalBuffer<f32> =
            MetalBuffer::zeros(&ctx, len, BufferUsage::Private).unwrap();
        let readback: MetalBuffer<f32> =
            MetalBuffer::from_slice(&ctx, &vec![f32::NAN; len], BufferUsage::Shared).unwrap();

        let command_buffer = ctx.command_queue().new_command_buffer().unwrap();
        let blit = command_buffer.blitCommandEncoder().unwrap();
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                private.metal_buffer(),
                0,
                readback.metal_buffer(),
                0,
                len * 4,
            );
        }
        blit.endEncoding();
        command_buffer.commit();
        command_buffer.waitUntilCompleted();

        assert!(readback.as_slice().iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_buffer_f16() {
        let ctx = MetalContext::new().unwrap();

        let data: Vec<f16> = (0..1024).map(|i| f16::from_f32(i as f32)).collect();
        let buffer = MetalBuffer::from_slice(&ctx, &data, BufferUsage::Shared).unwrap();

        assert_eq!(buffer.len(), 1024);
        assert_eq!(buffer.size_bytes(), 1024 * 2);
    }
}
