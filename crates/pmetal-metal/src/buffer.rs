#![allow(unsafe_code)]

//! GPU buffer management with type safety.
//!
//! This module provides typed GPU buffers that work with Metal's unified memory,
//! enabling zero-copy interop with MLX and CPU code.

use block2::RcBlock;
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

use crate::context::{CommandQueueExt, MetalContext, ResidencyTicket};
use crate::error::{MetalError, Result};

/// The fewest bytes Metal will allocate for a buffer.
const MIN_ALLOCATION: usize = 16;

/// Pin buffers >= 1 MiB into `MetalContext`'s `MTLResidencySet`.
const RESIDENCY_THRESHOLD_BYTES: usize = 1024 * 1024;

/// Apple Silicon unified memory page size required by Metal's
/// `newBufferWithBytesNoCopy` (16 KiB).
pub const APPLE_PAGE_SIZE: usize = 16_384;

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
    /// Keeps `buffer` pinned in `MetalContext`'s residency set until all handles drop.
    ///
    /// Drop the residency ticket before releasing the Metal allocation.
    residency: Option<Arc<ResidencyTicket>>,
    /// Metal holds the backing owner of a zero-copy buffer via its deallocator.
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Number of elements in the buffer.
    len: usize,
    /// Buffer usage mode.
    usage: BufferUsage,
    /// Shared by clones and reinterpretations for unique CPU access checks.
    handles: Arc<()>,
    /// Whether CPU mutable views are disallowed (e.g. read-only mmap zero-copy).
    read_only: bool,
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
            residency: self.residency.clone(),
            buffer: self.buffer.clone(),
            len: self.len,
            usage: self.usage,
            handles: Arc::clone(&self.handles),
            read_only: self.read_only,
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
    fn wrap_buffer(
        ctx: &MetalContext,
        buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        len: usize,
        usage: BufferUsage,
        read_only: bool,
    ) -> Self {
        let residency = if buffer.length() >= RESIDENCY_THRESHOLD_BYTES {
            ctx.track_resident_buffer(buffer.clone())
        } else {
            None
        };
        Self {
            residency,
            buffer,
            len,
            usage,
            handles: Arc::new(()),
            read_only,
            _phantom: PhantomData,
        }
    }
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

        Ok(Self::wrap_buffer(ctx, buffer, len, usage, false))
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

        Ok(Self::wrap_buffer(ctx, buffer, data.len(), usage, false))
    }

    /// Wrap an existing page-aligned unified-memory allocation as a zero-copy
    /// Metal buffer (`newBufferWithBytesNoCopy`).
    ///
    /// Both `ptr` and `len * size_of::<T>()` must be non-zero multiples of
    /// [`APPLE_PAGE_SIZE`] (16 KiB) on Apple Silicon. `backing` is retained by
    /// Metal until the last native reference is released, even when a command
    /// buffer outlives the Rust wrapper. Writable buffers require an exclusive
    /// owner (no other strong or weak references at construction).
    ///
    /// # Safety
    /// - `ptr` must point to at least `len * size_of::<T>()` valid initialized
    ///   bytes for `T` for the entire lifetime of `backing`.
    /// - The backing memory must remain valid and race-free while the GPU reads
    ///   from it; when `read_only` is `false`, no external code may mutate or
    ///   alias the memory while `MetalBuffer` holds mutable access.
    pub unsafe fn from_ptr_no_copy<B: Send + Sync + 'static>(
        ctx: &MetalContext,
        ptr: NonNull<T>,
        len: usize,
        mut backing: Arc<B>,
        read_only: bool,
    ) -> Result<Self> {
        if len == 0 {
            return Err(MetalError::InvalidConfig(
                "from_ptr_no_copy requires a non-empty buffer".to_string(),
            ));
        }
        let size_bytes =
            len.checked_mul(mem::size_of::<T>())
                .ok_or_else(|| MetalError::BufferCreation {
                    size: usize::MAX,
                    reason: format!(
                        "Zero-copy buffer size overflow: {} elements * {} bytes/element",
                        len,
                        mem::size_of::<T>()
                    ),
                })?;
        if size_bytes == 0 {
            return Err(MetalError::InvalidConfig(
                "from_ptr_no_copy requires a non-zero-sized element type and byte length"
                    .to_string(),
            ));
        }
        let addr = ptr.as_ptr() as usize;
        if !addr.is_multiple_of(APPLE_PAGE_SIZE) {
            return Err(MetalError::InvalidConfig(format!(
                "Zero-copy Metal buffer pointer 0x{addr:x} is not {APPLE_PAGE_SIZE}-byte page aligned"
            )));
        }
        if !size_bytes.is_multiple_of(APPLE_PAGE_SIZE) {
            return Err(MetalError::InvalidConfig(format!(
                "Zero-copy Metal buffer byte length {size_bytes} is not a multiple of {APPLE_PAGE_SIZE}"
            )));
        }
        let usage = if read_only {
            BufferUsage::GpuReadOnly
        } else {
            BufferUsage::Shared
        };
        let options = usage.to_metal_options();

        if !read_only && Arc::get_mut(&mut backing).is_none() {
            return Err(MetalError::InvalidConfig(
                "Writable zero-copy Metal buffers require exclusive backing ownership".into(),
            ));
        }

        // A retained MTLBuffer or in-flight command may outlive every Rust
        // handle. Metal copies the block and releases it after the final use.
        let release = RcBlock::new(move |_: NonNull<std::ffi::c_void>, _: usize| {
            let _keep_alive = &backing;
        });
        // SAFETY: the caller guarantees initialized storage for the lifetime
        // of the captured owner. Address and length are page-aligned above.
        let buffer = unsafe {
            ctx.device()
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    ptr.cast(),
                    size_bytes,
                    options,
                    Some(&release),
                )
        }
        .ok_or_else(|| MetalError::BufferCreation {
            size: size_bytes,
            reason: "Device returned null for newBufferWithBytesNoCopy".to_string(),
        })?;

        Ok(Self::wrap_buffer(ctx, buffer, len, usage, read_only))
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
            residency: self.residency.clone(),
            buffer: self.buffer.clone(),
            len: self.len,
            usage: self.usage,
            handles: Arc::clone(&self.handles),
            read_only: self.read_only,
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
    /// Returns `None` for private or read-only buffers.
    pub fn as_mut_ptr(&self) -> Option<*mut T> {
        if self.usage == BufferUsage::Private || self.read_only {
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

    /// Returns `true` when this handle is the sole Rust reference to its
    /// underlying allocation (no clones or reinterpretations exist).
    #[inline]
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.handles) == 1
    }

    /// Get the buffer contents as a slice.
    ///
    /// # Panics
    ///
    /// Panics if the buffer is private (no CPU access) or if `align_of::<T>() > 16`
    /// or the underlying pointer is not aligned for `T`.
    pub fn as_slice(&self) -> &[T] {
        assert!(
            self.usage != BufferUsage::Private,
            "Cannot get slice of private buffer"
        );
        assert!(
            mem::align_of::<T>() <= 16,
            "MetalBuffer::as_slice requires align_of::<T>() <= 16, got {}",
            mem::align_of::<T>()
        );
        if self.len > 0 {
            let ptr = self.buffer.contents().as_ptr() as usize;
            assert!(
                ptr.is_multiple_of(mem::align_of::<T>()),
                "MetalBuffer::as_slice pointer 0x{ptr:x} is not aligned for {} (align {})",
                std::any::type_name::<T>(),
                mem::align_of::<T>()
            );
        }
        self.as_slice_unchecked()
    }

    /// Get the buffer contents as a mutable slice.
    ///
    /// # Panics
    ///
    /// Panics if the buffer is private (no CPU access), read-only,
    /// `align_of::<T>() > 16`, pointer-misaligned, or if another handle
    /// aliases this allocation (via `Clone` or `reinterpret`).
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        assert!(
            self.usage != BufferUsage::Private,
            "Cannot get mutable slice of private buffer"
        );
        assert!(
            !self.read_only,
            "Cannot get mutable slice of read-only MetalBuffer"
        );
        assert!(
            mem::align_of::<T>() <= 16,
            "MetalBuffer::as_mut_slice requires align_of::<T>() <= 16, got {}",
            mem::align_of::<T>()
        );
        if self.len > 0 {
            let ptr = self.buffer.contents().as_ptr() as usize;
            assert!(
                ptr.is_multiple_of(mem::align_of::<T>()),
                "MetalBuffer::as_mut_slice pointer 0x{ptr:x} is not aligned for {} (align {})",
                std::any::type_name::<T>(),
                mem::align_of::<T>()
            );
        }
        assert!(
            Arc::get_mut(&mut self.handles).is_some(),
            "Cannot get mutable slice of aliased MetalBuffer (drop cloned/reinterpreted handles first)"
        );
        // SAFETY: `self.usage != Private`, `!self.read_only`, alignment verified,
        // and `Arc::get_mut` proves this handle is the unique Rust reference to
        // the underlying allocation.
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

        if self.read_only {
            return Err(MetalError::InvalidConfig(
                "Cannot copy into read-only MetalBuffer".to_string(),
            ));
        }

        if Arc::get_mut(&mut self.handles).is_none() {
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

    struct PageAlignedBacking {
        ptr: NonNull<u8>,
        layout: std::alloc::Layout,
    }

    // SAFETY: `PageAlignedBacking` owns an exclusively allocated heap block that is
    // immutable while shared and freed on drop.
    unsafe impl Send for PageAlignedBacking {}
    unsafe impl Sync for PageAlignedBacking {}

    impl PageAlignedBacking {
        fn new_f32(elems: usize, mut fill: impl FnMut(usize) -> f32) -> (Arc<Self>, NonNull<f32>) {
            let byte_len = elems * mem::size_of::<f32>();
            let layout = std::alloc::Layout::from_size_align(byte_len, APPLE_PAGE_SIZE).unwrap();
            // SAFETY: non-zero page-aligned layout, initialized immediately below.
            let raw = unsafe { std::alloc::alloc_zeroed(layout) };
            let ptr = NonNull::new(raw).expect("page-aligned allocation failed");
            // SAFETY: `raw` is page-aligned and valid for `elems` f32 values.
            unsafe {
                let slice = slice::from_raw_parts_mut(ptr.as_ptr() as *mut f32, elems);
                for (i, slot) in slice.iter_mut().enumerate() {
                    *slot = fill(i);
                }
            }
            let backing = Arc::new(Self { ptr, layout });
            (backing, ptr.cast())
        }
    }

    impl Drop for PageAlignedBacking {
        fn drop(&mut self) {
            // SAFETY: `ptr` was allocated with `self.layout` in `new_f32`.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }

    #[test]
    fn from_ptr_no_copy_wraps_page_aligned_memory_with_zero_copy_and_gpu_visibility() {
        let ctx = MetalContext::new().unwrap();
        let elems = APPLE_PAGE_SIZE / mem::size_of::<f32>(); // 4096 f32s = 16 KiB
        let (backing, ptr) = PageAlignedBacking::new_f32(elems, |i| (i as f32) * 0.25 + 1.0);

        // SAFETY: `ptr` points to `elems` initialized f32 values owned by `backing`
        // and both pointer & byte length are 16 KiB page-aligned.
        let mut no_copy =
            unsafe { MetalBuffer::from_ptr_no_copy(&ctx, ptr, elems, backing, true) }.unwrap();

        // Zero copy: Metal buffer contents resolve to the exact backing address.
        assert_eq!(no_copy.as_slice().as_ptr(), ptr.as_ptr());
        assert_eq!(no_copy.as_slice()[0], 1.0);
        assert_eq!(
            no_copy.as_slice()[elems - 1],
            ((elems - 1) as f32) * 0.25 + 1.0
        );

        // Read-only guard refuses CPU mutation.
        assert!(no_copy.as_mut_ptr().is_none());
        assert!(no_copy.copy_from_slice(&vec![0.0f32; elems]).is_err());

        // GPU blit reads the exact backing bytes.
        let gpu_copy: MetalBuffer<f32> =
            MetalBuffer::zeros(&ctx, elems, BufferUsage::Shared).unwrap();
        let cmd = ctx.command_queue().new_command_buffer().unwrap();
        let blit = cmd.blitCommandEncoder().unwrap();
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                no_copy.metal_buffer(),
                0,
                gpu_copy.metal_buffer(),
                0,
                elems * mem::size_of::<f32>(),
            );
        }
        blit.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(gpu_copy.as_slice(), no_copy.as_slice());
    }

    #[test]
    fn retained_native_buffer_keeps_zero_copy_storage_alive() {
        let ctx = MetalContext::new().unwrap();
        let elems = APPLE_PAGE_SIZE / mem::size_of::<f32>();
        let (backing, ptr) = PageAlignedBacking::new_f32(elems, |_| 1.0);
        let weak = Arc::downgrade(&backing);
        // SAFETY: the owner keeps this page of initialized floats alive.
        let buffer =
            unsafe { MetalBuffer::from_ptr_no_copy(&ctx, ptr, elems, backing, true) }.unwrap();
        let retained = buffer.as_retained();
        drop(buffer);
        assert!(weak.upgrade().is_some());
        drop(retained);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn writable_zero_copy_buffers_require_unique_access() {
        let ctx = MetalContext::new().unwrap();
        let elems = APPLE_PAGE_SIZE / mem::size_of::<f32>();
        let (backing, ptr) = PageAlignedBacking::new_f32(elems, |_| 1.0);
        // SAFETY: no external reads or writes to this initialized page.
        let aliased =
            unsafe { MetalBuffer::from_ptr_no_copy(&ctx, ptr, elems, backing.clone(), false) };
        assert!(aliased.is_err());
        let mut buffer =
            unsafe { MetalBuffer::from_ptr_no_copy(&ctx, ptr, elems, backing, false) }.unwrap();
        let clone = buffer.clone();
        assert!(buffer.copy_from_slice(&vec![2.0; elems]).is_err());
        drop(clone);
        buffer.as_mut_slice()[0] = 3.0;
        assert_eq!(buffer.as_slice()[0], 3.0);
    }

    #[test]
    fn from_ptr_no_copy_rejects_misaligned_or_non_page_multiple_inputs() {
        let ctx = MetalContext::new().unwrap();
        let elems = APPLE_PAGE_SIZE / mem::size_of::<f32>();
        let (backing, ptr) = PageAlignedBacking::new_f32(elems, |i| i as f32);

        // Non-page-multiple length must be rejected.
        let bad_len = unsafe {
            MetalBuffer::from_ptr_no_copy(&ctx, ptr, elems - 1, Arc::clone(&backing), true)
        };
        assert!(matches!(bad_len, Err(MetalError::InvalidConfig(_))));

        // Misaligned pointer (offset by +1 f32 = +4 bytes) must be rejected.
        let misaligned = NonNull::new(unsafe { ptr.as_ptr().add(1) }).unwrap();
        let bad_ptr =
            unsafe { MetalBuffer::from_ptr_no_copy(&ctx, misaligned, elems - 1, backing, true) };
        assert!(matches!(bad_ptr, Err(MetalError::InvalidConfig(_))));
    }

    #[test]
    fn from_ptr_no_copy_drops_residency_before_backing_and_rejects_zst() {
        struct DropOrderBacking {
            ctx: Arc<MetalContext>,
            backing: PageAlignedBacking,
            saw_zero_resident: Arc<std::sync::atomic::AtomicBool>,
        }
        impl Drop for DropOrderBacking {
            fn drop(&mut self) {
                self.saw_zero_resident.store(
                    self.ctx.resident_allocated_bytes() == 0,
                    std::sync::atomic::Ordering::SeqCst,
                );
                let _ = &self.backing;
            }
        }

        let ctx = Arc::new(MetalContext::new().unwrap());
        let elems = (2 * 1024 * 1024) / mem::size_of::<f32>(); // 2 MiB >= RESIDENCY_THRESHOLD_BYTES
        let (inner_backing, ptr) = PageAlignedBacking::new_f32(elems, |i| i as f32);
        let saw_zero_resident = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let wrapped_backing = Arc::new(DropOrderBacking {
            ctx: Arc::clone(&ctx),
            backing: Arc::try_unwrap(inner_backing).unwrap_or_else(|_| unreachable!()),
            saw_zero_resident: Arc::clone(&saw_zero_resident),
        });

        let buf = unsafe { MetalBuffer::from_ptr_no_copy(&ctx, ptr, elems, wrapped_backing, true) }
            .unwrap();
        if ctx.residency_set_active() {
            assert!(ctx.resident_allocated_bytes() >= 2 * 1024 * 1024);
        }
        drop(buf);
        assert!(
            saw_zero_resident.load(std::sync::atomic::Ordering::SeqCst),
            "MTLResidencySet ticket must drop before zero-copy backing memory"
        );

        // Zero-sized element types must be rejected instead of passing length 0 to Metal.
        let zst_ptr = NonNull::<()>::dangling();
        let bad_zst =
            unsafe { MetalBuffer::from_ptr_no_copy(&ctx, zst_ptr, 1, Arc::new(()), true) };
        assert!(matches!(bad_zst, Err(MetalError::InvalidConfig(_))));
    }
}
