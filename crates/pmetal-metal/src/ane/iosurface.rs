#![allow(unsafe_code)]

//! IOSurface zero-copy data transfer for ANE.
//!
//! IOSurfaces serve as the shared-memory interface between CPU and ANE.
//! All surfaces use a flat 1D layout with channel-first `[C, S]` data.
//! Data is stored as fp16 on the surface, with NEON-accelerated conversion
//! to/from f32 during read/write operations.

use std::ffi::c_void;

use crate::error::{MetalError, Result};
use crate::neon_convert::{f16_to_f32_bulk, f32_to_f16_bulk};

// IOSurface.framework FFI (linked at build time when ane feature is active)
mod ffi {
    use std::ffi::c_void;

    // IOSurface lock flags
    pub const K_IO_SURFACE_LOCK_READ_ONLY: u32 = 1;

    // CoreFoundation string constants (resolved at runtime via CFString)
    // We use the raw symbol names from IOSurface.framework
    unsafe extern "C" {
        // IOSurface creation and management
        pub fn IOSurfaceCreate(properties: *const c_void) -> *mut c_void;
        pub fn IOSurfaceLock(surface: *mut c_void, options: u32, seed: *mut u32) -> i32;
        pub fn IOSurfaceUnlock(surface: *mut c_void, options: u32, seed: *mut u32) -> i32;
        pub fn IOSurfaceGetBaseAddress(surface: *mut c_void) -> *mut c_void;
        pub fn IOSurfaceGetAllocSize(surface: *mut c_void) -> usize;
        pub fn IOSurfaceGetBytesPerRow(surface: *mut c_void) -> usize;
        pub fn IOSurfaceGetHeight(surface: *mut c_void) -> usize;

        // CoreFoundation
        pub fn CFRetain(cf: *const c_void) -> *const c_void;
        pub fn CFRelease(cf: *const c_void);
    }
}

/// An IOSurface for ANE data transfer.
///
/// Wraps an `IOSurfaceRef` with RAII cleanup. Data is stored as fp16 on the
/// surface with NEON-accelerated f32↔fp16 conversion during read/write.
pub struct IoSurface {
    /// The underlying IOSurfaceRef (CFRetained).
    surface: *mut c_void,
    /// Total size in bytes.
    size_bytes: usize,
    /// Rust-level mutual exclusion for CPU slice/write access.
    /// `IOSurfaceLock` only ensures kernel cache coherency and purgeability —
    /// it does NOT prevent concurrent threads or re-entrant closures from
    /// creating aliasing `&mut` slices over the same backing memory.
    access: std::sync::RwLock<()>,
}

// SAFETY: IOSurface is a kernel-backed shared memory object, and every CPU
// access is serialized through `self.access` (`RwLock`) + RAII `IOSurfaceLock`.
unsafe impl Send for IoSurface {}
unsafe impl Sync for IoSurface {}

/// Retained `IOSurfaceRef` backing kept alive (and locked) until a zero-copy
/// `MTLBuffer` is dropped.
struct IoSurfaceBacking {
    lock: Option<SurfaceLockGuard>,
    surface: *mut c_void,
}

// SAFETY: `IOSurface` is kernel reference-counted shared memory (`CFRetain` /
// `CFRelease` are thread-safe) and `SurfaceLockGuard` releases the kernel lock
// in `Drop` before `CFRelease`.
unsafe impl Send for IoSurfaceBacking {}
unsafe impl Sync for IoSurfaceBacking {}

impl Drop for IoSurfaceBacking {
    fn drop(&mut self) {
        // Unlock strictly BEFORE releasing the CoreFoundation reference.
        if let Some(lock) = self.lock.take() {
            drop(lock);
        }
        if !self.surface.is_null() {
            unsafe {
                ffi::CFRelease(self.surface as *const c_void);
            }
        }
    }
}

/// Safe read-only guard pairing an `IoSurface` `RwLockReadGuard` with a
/// zero-copy [`MetalBuffer`](crate::buffer::MetalBuffer).
///
/// While this guard is alive, CPU writers on the parent [`IoSurface`]
/// (`write_*`, `with_fp16_mut`) are blocked by the `RwLock`, preventing data
/// races against the GPU buffer view.
pub struct IoSurfaceMetalGuard<'a, T: Copy + zerocopy::FromBytes + zerocopy::IntoBytes> {
    // Declared before `_access_guard` so the MetalBuffer (and its IOSurface
    // lock + CFRetain) drop before releasing the RwLock read guard.
    buffer: crate::buffer::MetalBuffer<T>,
    _access_guard: std::sync::RwLockReadGuard<'a, ()>,
}

impl<T: Copy + zerocopy::FromBytes + zerocopy::IntoBytes> std::ops::Deref
    for IoSurfaceMetalGuard<'_, T>
{
    type Target = crate::buffer::MetalBuffer<T>;

    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

impl<T: Copy + zerocopy::FromBytes + zerocopy::IntoBytes> IoSurfaceMetalGuard<'_, T> {
    /// Borrow the underlying read-only zero-copy `MetalBuffer`.
    #[inline]
    pub fn buffer(&self) -> &crate::buffer::MetalBuffer<T> {
        &self.buffer
    }
}

/// RAII guard for `IOSurfaceLock` / `IOSurfaceUnlock` so panics can never leak
/// a kernel lock, checking `IOReturn == 0` and non-null base pointer.
struct SurfaceLockGuard {
    surface: *mut c_void,
    options: u32,
    base: *mut u8,
}

// SAFETY: IOSurface kernel lock/unlock operates on the kernel-backed surface
// handle and may be paired across threads when released by `IoSurfaceBacking`.
unsafe impl Send for SurfaceLockGuard {}
unsafe impl Sync for SurfaceLockGuard {}

impl SurfaceLockGuard {
    unsafe fn lock_raw(surface: *mut c_void, options: u32, require_non_null: bool) -> Self {
        let rc = unsafe { ffi::IOSurfaceLock(surface, options, std::ptr::null_mut()) };
        assert_eq!(rc, 0, "IOSurfaceLock failed with IOReturn {rc}");
        let base = unsafe { ffi::IOSurfaceGetBaseAddress(surface) } as *mut u8;
        if require_non_null {
            assert!(
                !base.is_null(),
                "IOSurfaceGetBaseAddress returned NULL for non-empty surface"
            );
        }
        Self {
            surface,
            options,
            base,
        }
    }
}

impl Drop for SurfaceLockGuard {
    fn drop(&mut self) {
        unsafe {
            ffi::IOSurfaceUnlock(self.surface, self.options, std::ptr::null_mut());
        }
    }
}

#[inline]
fn checked_elem_range(
    ch_offset: usize,
    channels: usize,
    spatial: usize,
    elem_bytes: usize,
    size_bytes: usize,
) -> (usize, usize) {
    let n = channels
        .checked_mul(spatial)
        .expect("IoSurface element count overflow");
    let offset = ch_offset
        .checked_mul(spatial)
        .expect("IoSurface channel offset overflow");
    let end_elems = offset
        .checked_add(n)
        .expect("IoSurface end element overflow");
    let end_bytes = end_elems
        .checked_mul(elem_bytes)
        .expect("IoSurface byte range overflow");
    assert!(
        end_bytes <= size_bytes,
        "IoSurface out of bounds: need {end_bytes} bytes, surface has {size_bytes}"
    );
    (offset, n)
}

impl IoSurface {
    /// Create a new IOSurface with the given size in bytes.
    ///
    /// Uses a flat 1D layout: width=bytes, height=1, bytesPerElement=1, pixelFormat=0.
    pub fn new(size_bytes: usize) -> Result<Self> {
        let surface = unsafe { create_surface(size_bytes, size_bytes) };
        if surface.is_null() {
            return Err(MetalError::IoSurfaceCreation {
                size: size_bytes,
                reason: "IOSurfaceCreate returned NULL".into(),
            });
        }
        Ok(Self {
            surface,
            size_bytes,
            access: std::sync::RwLock::new(()),
        })
    }

    /// Create an IOSurface holding at least `size_bytes` logical bytes whose
    /// kernel allocation is rounded up to a multiple of [`APPLE_PAGE_SIZE`](crate::buffer::APPLE_PAGE_SIZE),
    /// so even sub-16 KiB tensors can wrap into [`as_metal_buffer_no_copy`](Self::as_metal_buffer_no_copy).
    pub fn new_page_aligned(size_bytes: usize) -> Result<Self> {
        let page = crate::buffer::APPLE_PAGE_SIZE;
        let alloc_bytes = size_bytes
            .max(1)
            .div_ceil(page)
            .checked_mul(page)
            .ok_or_else(|| MetalError::IoSurfaceCreation {
                size: usize::MAX,
                reason: "page-aligned IOSurface byte size overflow".into(),
            })?;
        let surface = unsafe { create_surface(size_bytes, alloc_bytes) };
        if surface.is_null() {
            return Err(MetalError::IoSurfaceCreation {
                size: alloc_bytes,
                reason: "IOSurfaceCreate returned NULL".into(),
            });
        }
        Ok(Self {
            surface,
            size_bytes,
            access: std::sync::RwLock::new(()),
        })
    }

    /// Create an IOSurface sized for `channels * spatial` fp16 elements.
    pub fn for_tensor(channels: usize, spatial: usize) -> Result<Self> {
        let bytes = channels
            .checked_mul(spatial)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| MetalError::IoSurfaceCreation {
                size: usize::MAX,
                reason: "fp16 tensor byte size overflow".into(),
            })?;
        Self::new(bytes)
    }

    /// Create an IOSurface sized for `channels * spatial` fp32 elements.
    ///
    /// Used by the dynamic weight pipeline where activations and weights are
    /// packed as fp32 in the spatial dimension (MIL handles fp32→fp16 cast).
    pub fn for_tensor_f32(channels: usize, spatial: usize) -> Result<Self> {
        let bytes = channels
            .checked_mul(spatial)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| MetalError::IoSurfaceCreation {
                size: usize::MAX,
                reason: "fp32 tensor byte size overflow".into(),
            })?;
        Self::new(bytes)
    }

    /// Get the raw IOSurfaceRef pointer (for use with ANE APIs).
    pub fn as_ptr(&self) -> *mut c_void {
        self.surface
    }

    /// Size of this surface in bytes.
    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }

    /// Safely borrow this IOSurface's unified-memory backing as a read-only
    /// zero-copy [`MetalBuffer`](crate::buffer::MetalBuffer).
    ///
    /// Holds both the `IoSurface` `RwLockReadGuard` and the kernel
    /// `IOSurfaceLock(kIOSurfaceLockReadOnly)` across `newBufferWithBytesNoCopy`
    /// and for the entire lifetime of the returned guard.
    pub fn borrow_metal_buffer_read_only<T: Copy + zerocopy::FromBytes + zerocopy::IntoBytes>(
        &self,
        ctx: &crate::context::MetalContext,
    ) -> Result<IoSurfaceMetalGuard<'_, T>> {
        let access_guard = self.access.read().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `access_guard` prevents concurrent CPU writers through
        // `IoSurface` for the lifetime of the guard, and `read_only = true`
        // prevents mutable access through `MetalBuffer`.
        let buffer = unsafe { self.as_metal_buffer_no_copy::<T>(ctx, true)? };
        Ok(IoSurfaceMetalGuard {
            buffer,
            _access_guard: access_guard,
        })
    }

    /// Wrap this IOSurface's unified-memory backing as a zero-copy
    /// [`MetalBuffer`](crate::buffer::MetalBuffer) (`newBufferWithBytesNoCopy`).
    ///
    /// The returned buffer retains the underlying `IOSurfaceRef` independently
    /// of `self` via `CFRetain` and keeps the `IOSurfaceLock` held across
    /// `newBufferWithBytesNoCopy` and for the entire lifetime of the `MTLBuffer`,
    /// unlocking strictly before `CFRelease` when the buffer drops.
    /// `buf.len()` spans the full page-aligned `IOSurface` allocation
    /// (`IOSurfaceGetAllocSize / size_of::<T>()`), while logical tensor elements
    /// occupy the first `self.size_bytes() / size_of::<T>()` entries.
    ///
    /// For safe, guard-backed read-only access prefer
    /// [`borrow_metal_buffer_read_only`](Self::borrow_metal_buffer_read_only).
    ///
    /// # Safety
    ///
    /// Because the returned [`crate::buffer::MetalBuffer`] outlives `&self` without holding
    /// `self.access`, callers must ensure:
    /// - No conflicting mutable CPU access occurs through `IoSurface` accessors
    ///   (`write_*`, `with_fp16_mut`) while the returned buffer is read or
    ///   mutated via `MetalBuffer`.
    /// - All in-flight GPU command buffers referencing the buffer are
    ///   synchronized before reading or writing through `IoSurface` CPU
    ///   accessors or ANE evaluations.
    pub unsafe fn as_metal_buffer_no_copy<T: Copy + zerocopy::FromBytes + zerocopy::IntoBytes>(
        &self,
        ctx: &crate::context::MetalContext,
        read_only: bool,
    ) -> Result<crate::buffer::MetalBuffer<T>> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return Err(MetalError::InvalidConfig(
                "as_metal_buffer_no_copy does not support zero-sized types".to_string(),
            ));
        }
        let alloc_size = unsafe { ffi::IOSurfaceGetAllocSize(self.surface) };
        if alloc_size == 0 || alloc_size < self.size_bytes {
            return Err(MetalError::InvalidConfig(format!(
                "IOSurfaceGetAllocSize ({alloc_size}) is smaller than declared surface size ({})",
                self.size_bytes
            )));
        }
        if !alloc_size.is_multiple_of(crate::buffer::APPLE_PAGE_SIZE) {
            return Err(MetalError::InvalidConfig(format!(
                "IOSurface allocation size {alloc_size} is not a multiple of {}-byte page size",
                crate::buffer::APPLE_PAGE_SIZE
            )));
        }
        if !alloc_size.is_multiple_of(elem_size) {
            return Err(MetalError::InvalidConfig(format!(
                "IOSurface allocation size {alloc_size} is not a multiple of element size {elem_size}"
            )));
        }
        let len = alloc_size / elem_size;
        let lock_opts = if read_only {
            ffi::K_IO_SURFACE_LOCK_READ_ONLY
        } else {
            0
        };
        // Keep the IOSurface locked across `newBufferWithBytesNoCopy` AND for
        // the entire lifetime of the returned MTLBuffer (unlocked in
        // `IoSurfaceBacking::drop` strictly before `CFRelease`).
        let lock_guard = unsafe { SurfaceLockGuard::lock_raw(self.surface, lock_opts, true) };
        let ptr = match std::ptr::NonNull::new(lock_guard.base.cast::<T>()) {
            Some(ptr) => ptr,
            None => {
                drop(lock_guard);
                return Err(MetalError::InvalidConfig(
                    "IOSurfaceGetBaseAddress returned null".to_string(),
                ));
            }
        };
        let retained = unsafe { ffi::CFRetain(self.surface as *const c_void) };
        if retained.is_null() {
            drop(lock_guard);
            return Err(MetalError::InvalidConfig(
                "CFRetain on IOSurface returned null".to_string(),
            ));
        }
        let backing = std::sync::Arc::new(IoSurfaceBacking {
            lock: Some(lock_guard),
            surface: self.surface,
        });
        // SAFETY: `ptr` points to the locked, page-aligned IOSurface allocation
        // of `alloc_size` bytes kept alive and locked by `backing` until
        // `MTLBuffer` drops.
        unsafe { crate::buffer::MetalBuffer::from_ptr_no_copy(ctx, ptr, len, backing, read_only) }
    }

    /// The declared size of a raw surface (bytes per row × height), which is
    /// what the ANE compares against a model's tensor layout. The allocation
    /// itself can be rounded up to a page and isn't a usable measure.
    ///
    /// # Safety
    /// `surface` must be a valid IOSurfaceRef.
    pub(crate) unsafe fn declared_bytes(surface: *mut c_void) -> usize {
        unsafe { ffi::IOSurfaceGetBytesPerRow(surface) * ffi::IOSurfaceGetHeight(surface) }
    }

    /// Copy `rows` rows of `row_bytes` from `src` to `dst`, row `r` going from
    /// byte `src_at(r)` to byte `dst_at(r)`. Restrides between the packed
    /// layout pmetal writes and a padded one a model expects.
    ///
    /// # Safety
    /// Both must be valid, distinct IOSurfaceRefs, and every row must fit
    /// inside each surface at the offsets given.
    pub(crate) unsafe fn copy_rows(
        src: *mut c_void,
        dst: *mut c_void,
        rows: usize,
        row_bytes: usize,
        src_at: impl Fn(usize) -> usize,
        dst_at: impl Fn(usize) -> usize,
    ) {
        if rows == 0 || row_bytes == 0 {
            return;
        }
        unsafe {
            let src_guard = SurfaceLockGuard::lock_raw(src, ffi::K_IO_SURFACE_LOCK_READ_ONLY, true);
            let dst_guard = SurfaceLockGuard::lock_raw(dst, 0, true);
            for r in 0..rows {
                std::ptr::copy_nonoverlapping(
                    src_guard.base.add(src_at(r)),
                    dst_guard.base.add(dst_at(r)),
                    row_bytes,
                );
            }
        }
    }

    /// Run `f` on the surface's contents as fp16 bits, locked for writing.
    ///
    /// Panics if the surface is already locked for reading or writing on this
    /// thread (preventing re-entrant `&mut` aliasing).
    pub fn with_fp16_mut<R>(&self, f: impl FnOnce(&mut [u16]) -> R) -> R {
        let _write_guard = self
            .access
            .try_write()
            .expect("IoSurface::with_fp16_mut: surface is already borrowed (aliasing prevented)");
        let len = self.size_bytes / 2;
        if len == 0 {
            return f(&mut []);
        }
        // SAFETY: `_write_guard` guarantees exclusive CPU access; `lock_guard`
        // unlocks on drop even if `f` panics and verified `base` is non-null.
        unsafe {
            let lock_guard = SurfaceLockGuard::lock_raw(self.surface, 0, true);
            let base = lock_guard.base as *mut u16;
            f(std::slice::from_raw_parts_mut(base, len))
        }
    }

    /// Run `f` on the surface's contents as fp16 bits, locked for reading.
    pub fn with_fp16<R>(&self, f: impl FnOnce(&[u16]) -> R) -> R {
        let _read_guard = self.access.read().unwrap_or_else(|e| e.into_inner());
        let len = self.size_bytes / 2;
        if len == 0 {
            return f(&[]);
        }
        // SAFETY: `_read_guard` prevents concurrent CPU writers; `lock_guard`
        // unlocks on drop even if `f` panics.
        unsafe {
            let lock_guard =
                SurfaceLockGuard::lock_raw(self.surface, ffi::K_IO_SURFACE_LOCK_READ_ONLY, true);
            let base = lock_guard.base as *const u16;
            f(std::slice::from_raw_parts(base, len))
        }
    }

    /// Write f32 data as fp16 to the surface.
    ///
    /// Converts `data` (f32, channel-first `[C, S]`) to fp16 and writes to the surface.
    /// Uses NEON 8-wide vectorized conversion.
    pub fn write_f32_as_fp16(&self, data: &[f32], channels: usize, spatial: usize) {
        let (_, n) = checked_elem_range(0, channels, spatial, 2, self.size_bytes);
        assert!(
            data.len() >= n,
            "input data shorter than channels * spatial"
        );
        if n == 0 {
            return;
        }
        let _write_guard = self.access.write().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let lock_guard = SurfaceLockGuard::lock_raw(self.surface, 0, true);
            let base = lock_guard.base as *mut u16;
            let dst = std::slice::from_raw_parts_mut(base, n);
            f32_to_f16_bulk(&data[..n], dst);
        }
    }

    /// Write f32 data as fp16 at a channel offset within the surface.
    ///
    /// Writes starting at `ch_offset * spatial` elements into the surface.
    pub fn write_f32_as_fp16_at(
        &self,
        ch_offset: usize,
        data: &[f32],
        channels: usize,
        spatial: usize,
    ) {
        let (offset, n) = checked_elem_range(ch_offset, channels, spatial, 2, self.size_bytes);
        assert!(
            data.len() >= n,
            "input data shorter than channels * spatial"
        );
        if n == 0 {
            return;
        }
        let _write_guard = self.access.write().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let lock_guard = SurfaceLockGuard::lock_raw(self.surface, 0, true);
            let base = lock_guard.base as *mut u16;
            let dst = std::slice::from_raw_parts_mut(base.add(offset), n);
            f32_to_f16_bulk(&data[..n], dst);
        }
    }

    /// Read fp16 data from the surface as f32.
    ///
    /// Reads `channels * spatial` elements starting at `ch_offset` channels.
    /// Uses NEON 8-wide vectorized conversion.
    pub fn read_fp16_as_f32(
        &self,
        dst: &mut [f32],
        ch_offset: usize,
        channels: usize,
        spatial: usize,
    ) {
        let (offset, n) = checked_elem_range(ch_offset, channels, spatial, 2, self.size_bytes);
        assert_eq!(dst.len(), n);
        if n == 0 {
            return;
        }
        let _read_guard = self.access.read().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let lock_guard =
                SurfaceLockGuard::lock_raw(self.surface, ffi::K_IO_SURFACE_LOCK_READ_ONLY, true);
            let base = lock_guard.base as *const u16;
            let src = std::slice::from_raw_parts(base.add(offset), n);
            f16_to_f32_bulk(src, dst);
        }
    }

    /// Write f32 data at a channel offset within an fp32 IOSurface.
    ///
    /// Writes `channels * spatial` f32 elements starting at `ch_offset * spatial`.
    /// No dtype conversion — used for writing activations into fp32 surfaces
    /// (e.g. concatenating Q, K, V for the attention kernel).
    pub fn write_f32_at(&self, ch_offset: usize, data: &[f32], channels: usize, spatial: usize) {
        let (offset, n) = checked_elem_range(ch_offset, channels, spatial, 4, self.size_bytes);
        assert_eq!(data.len(), n);
        if n == 0 {
            return;
        }
        let _write_guard = self.access.write().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let lock_guard = SurfaceLockGuard::lock_raw(self.surface, 0, true);
            let base = lock_guard.base as *mut f32;
            std::ptr::copy_nonoverlapping(data.as_ptr(), base.add(offset), n);
        }
    }

    /// Write `[channels, act_cols]` f32 data into a surface with a larger spatial stride.
    ///
    /// The surface has `sp = stride_sp` total spatial columns per channel.
    /// This writes `data[ch * act_cols .. (ch+1) * act_cols]` into
    /// `surface[ch_offset + ch][0 .. act_cols]`, leaving the remaining
    /// `stride_sp - act_cols` columns in each row **unchanged**.
    ///
    /// Used when a single channel block needs its activation columns filled while
    /// weight columns in the same row are written separately (e.g., `sdpa_bwd1`
    /// where `Q, K, V` blocks have only activation data and `dy` block has both
    /// activation data and weight columns for the `Wo^T` matmul).
    pub fn write_f32_strided_at(
        &self,
        ch_offset: usize,
        data: &[f32],
        channels: usize,
        act_cols: usize,
        stride_sp: usize,
    ) {
        let expected_data = channels
            .checked_mul(act_cols)
            .expect("write_f32_strided_at overflow");
        assert_eq!(data.len(), expected_data);
        assert!(act_cols <= stride_sp);
        let _ = checked_elem_range(ch_offset, channels, stride_sp, 4, self.size_bytes);
        if expected_data == 0 {
            return;
        }
        let _write_guard = self.access.write().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let lock_guard = SurfaceLockGuard::lock_raw(self.surface, 0, true);
            let base = lock_guard.base as *mut f32;
            for ch in 0..channels {
                let src = data.as_ptr().add(ch * act_cols);
                let dst = base.add((ch_offset + ch) * stride_sp);
                std::ptr::copy_nonoverlapping(src, dst, act_cols);
            }
        }
    }

    /// Write `[channels, data_cols]` f32 data at a specific channel AND column offset.
    ///
    /// Writes `data[ch * data_cols .. (ch+1) * data_cols]` into
    /// `surface[ch_offset + ch][col_offset .. col_offset + data_cols]`
    /// for each `ch` in `0..channels`, leaving other columns unchanged.
    ///
    /// Used to write weight rows (e.g., Wo^T) into the spatial weight columns of
    /// a packed IOSurface where activation columns start at 0 and weight columns
    /// start at `col_offset = seq_len`.
    pub fn write_f32_at_col_offset(
        &self,
        ch_offset: usize,
        data: &[f32],
        channels: usize,
        data_cols: usize,
        col_offset: usize,
        stride_sp: usize,
    ) {
        let expected_data = channels
            .checked_mul(data_cols)
            .expect("write_f32_at_col_offset overflow");
        assert_eq!(data.len(), expected_data);
        let col_end = col_offset
            .checked_add(data_cols)
            .expect("col_offset + data_cols overflow");
        assert!(col_end <= stride_sp);
        let _ = checked_elem_range(ch_offset, channels, stride_sp, 4, self.size_bytes);
        if expected_data == 0 {
            return;
        }
        let _write_guard = self.access.write().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let lock_guard = SurfaceLockGuard::lock_raw(self.surface, 0, true);
            let base = lock_guard.base as *mut f32;
            for ch in 0..channels {
                let src = data.as_ptr().add(ch * data_cols);
                let dst = base.add((ch_offset + ch) * stride_sp + col_offset);
                std::ptr::copy_nonoverlapping(src, dst, data_cols);
            }
        }
    }

    /// Zero-fill a channel range within an fp32 IOSurface.
    ///
    /// Zeroes `channels * stride_sp` f32 elements starting at `ch_offset`.
    /// Used to clear padding columns before writing activation data with
    /// `write_f32_strided_at`.
    pub fn zero_channel_range_f32(&self, ch_offset: usize, channels: usize, stride_sp: usize) {
        let (offset, n) = checked_elem_range(ch_offset, channels, stride_sp, 4, self.size_bytes);
        if n == 0 {
            return;
        }
        let _write_guard = self.access.write().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let lock_guard = SurfaceLockGuard::lock_raw(self.surface, 0, true);
            let base = lock_guard.base as *mut f32;
            std::ptr::write_bytes(base.add(offset), 0, n);
        }
    }

    /// Write packed fp32 data for the dynamic weight pipeline.
    ///
    /// Packs activations and weight columns into a single IOSurface using
    /// per-channel interleaved layout: `surface[ch][0:seq] = act[ch][0:seq]`,
    /// then `surface[ch][seq:seq+wc] = weight_row[ch][0:wc]` for each weight.
    ///
    /// Layout: `[1, IC, 1, SEQ + total_weight_cols]` fp32
    /// - `sp[0:seq]` = activations `[ic, seq]`
    /// - `sp[seq:seq+w0_cols]` = weight0 row per channel
    /// - `sp[seq+w0_cols:seq+w0_cols+w1_cols]` = weight1 row per channel
    /// - etc.
    ///
    /// `weights` is a slice of `(data, cols)` pairs. Each weight matrix is
    /// `[ic, cols]` row-major f32.
    pub fn write_packed_f32(
        &self,
        act: &[f32],
        weights: &[(&[f32], usize)],
        ic: usize,
        seq: usize,
    ) {
        let mut total_weight_cols: usize = 0;
        for &(w_data, w_cols) in weights {
            let expected = ic.checked_mul(w_cols).expect("weight size overflow");
            assert_eq!(w_data.len(), expected);
            total_weight_cols = total_weight_cols
                .checked_add(w_cols)
                .expect("weight cols overflow");
        }
        let sp = seq
            .checked_add(total_weight_cols)
            .expect("packed spatial overflow");
        let _ = checked_elem_range(0, ic, sp, 4, self.size_bytes);
        assert_eq!(act.len(), ic.checked_mul(seq).expect("act size overflow"));
        if ic == 0 || sp == 0 {
            return;
        }
        let _write_guard = self.access.write().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let lock_guard = SurfaceLockGuard::lock_raw(self.surface, 0, true);
            let base = lock_guard.base as *mut f32;

            for ch in 0..ic {
                std::ptr::copy_nonoverlapping(act.as_ptr().add(ch * seq), base.add(ch * sp), seq);
                let mut w_off = seq;
                for &(w_data, w_cols) in weights {
                    std::ptr::copy_nonoverlapping(
                        w_data.as_ptr().add(ch * w_cols),
                        base.add(ch * sp + w_off),
                        w_cols,
                    );
                    w_off += w_cols;
                }
            }
        }
    }

    /// Write packed fp32 data with multiple activation streams.
    ///
    /// Like `write_packed_f32` but supports multiple activation buffers packed
    /// sequentially in the spatial dimension before the weight columns.
    ///
    /// Layout: `[1, IC, 1, act0_cols + act1_cols + ... + total_weight_cols]`
    /// `acts` is `[(data, cols)]`, `weights` is `[(data, cols)]`.
    pub fn write_packed_f32_multi(
        &self,
        acts: &[(&[f32], usize)],
        weights: &[(&[f32], usize)],
        ic: usize,
    ) {
        let mut total_act_cols: usize = 0;
        for &(a_data, a_cols) in acts {
            let expected = ic.checked_mul(a_cols).expect("act size overflow");
            assert_eq!(a_data.len(), expected);
            total_act_cols = total_act_cols
                .checked_add(a_cols)
                .expect("act cols overflow");
        }
        let mut total_weight_cols: usize = 0;
        for &(w_data, w_cols) in weights {
            let expected = ic.checked_mul(w_cols).expect("weight size overflow");
            assert_eq!(w_data.len(), expected);
            total_weight_cols = total_weight_cols
                .checked_add(w_cols)
                .expect("weight cols overflow");
        }
        let sp = total_act_cols
            .checked_add(total_weight_cols)
            .expect("packed spatial overflow");
        let _ = checked_elem_range(0, ic, sp, 4, self.size_bytes);
        if ic == 0 || sp == 0 {
            return;
        }
        let _write_guard = self.access.write().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let lock_guard = SurfaceLockGuard::lock_raw(self.surface, 0, true);
            let base = lock_guard.base as *mut f32;

            for ch in 0..ic {
                let mut off = 0;
                for &(a_data, a_cols) in acts {
                    std::ptr::copy_nonoverlapping(
                        a_data.as_ptr().add(ch * a_cols),
                        base.add(ch * sp + off),
                        a_cols,
                    );
                    off += a_cols;
                }
                for &(w_data, w_cols) in weights {
                    std::ptr::copy_nonoverlapping(
                        w_data.as_ptr().add(ch * w_cols),
                        base.add(ch * sp + off),
                        w_cols,
                    );
                    off += w_cols;
                }
            }
        }
    }

    /// Read fp32 data directly from an fp32 IOSurface.
    ///
    /// Reads `channels * spatial` fp32 elements starting at `ch_offset`.
    /// No dtype conversion — used with dynamic pipeline fp32 output surfaces.
    pub fn read_f32(&self, dst: &mut [f32], ch_offset: usize, channels: usize, spatial: usize) {
        let (offset, n) = checked_elem_range(ch_offset, channels, spatial, 4, self.size_bytes);
        assert_eq!(dst.len(), n);
        if n == 0 {
            return;
        }
        let _read_guard = self.access.read().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let lock_guard =
                SurfaceLockGuard::lock_raw(self.surface, ffi::K_IO_SURFACE_LOCK_READ_ONLY, true);
            let base = lock_guard.base as *const f32;
            std::ptr::copy_nonoverlapping(base.add(offset), dst.as_mut_ptr(), n);
        }
    }

    /// Copy fp16 data directly between IOSurfaces (avoids f32 round-trip).
    ///
    /// Copies `channels * spatial` fp16 elements from `src` (at `src_ch_offset`)
    /// to `self` (at `dst_ch_offset`). Safe even when `self` and `src` alias.
    pub fn copy_from(
        &self,
        dst_ch_offset: usize,
        src: &IoSurface,
        src_ch_offset: usize,
        channels: usize,
        spatial: usize,
    ) {
        let (dst_off, n) = checked_elem_range(dst_ch_offset, channels, spatial, 2, self.size_bytes);
        let (src_off, _) = checked_elem_range(src_ch_offset, channels, spatial, 2, src.size_bytes);
        let bytes = n.checked_mul(2).expect("copy_from byte count overflow");
        if bytes == 0 {
            return;
        }

        if std::ptr::eq(self.surface, src.surface) {
            let _write_guard = self.access.write().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let guard = SurfaceLockGuard::lock_raw(self.surface, 0, true);
                std::ptr::copy(
                    guard.base.add(src_off * 2),
                    guard.base.add(dst_off * 2),
                    bytes,
                );
            }
            return;
        }

        // Lock in deterministic address order to prevent AB-BA deadlocks.
        let (first_w, _second_r);
        let (_first_r, second_w);
        if (self as *const IoSurface as usize) < (src as *const IoSurface as usize) {
            first_w = self.access.write().unwrap_or_else(|e| e.into_inner());
            _second_r = src.access.read().unwrap_or_else(|e| e.into_inner());
            let _ = &first_w;
        } else {
            _first_r = src.access.read().unwrap_or_else(|e| e.into_inner());
            second_w = self.access.write().unwrap_or_else(|e| e.into_inner());
            let _ = &second_w;
        }

        unsafe {
            let dst_guard = SurfaceLockGuard::lock_raw(self.surface, 0, true);
            let src_guard =
                SurfaceLockGuard::lock_raw(src.surface, ffi::K_IO_SURFACE_LOCK_READ_ONLY, true);
            std::ptr::copy_nonoverlapping(
                src_guard.base.add(src_off * 2),
                dst_guard.base.add(dst_off * 2),
                bytes,
            );
        }
    }
}

impl Drop for IoSurface {
    fn drop(&mut self) {
        if !self.surface.is_null() {
            unsafe {
                ffi::CFRelease(self.surface as *const c_void);
            }
        }
    }
}

/// Create an IOSurface with flat 1D layout via CoreFoundation dictionary.
unsafe fn create_surface(size_bytes: usize, alloc_bytes: usize) -> *mut c_void {
    use objc2_foundation::{NSDictionary, NSNumber, NSString};

    // The IOSurface property keys, as strings.
    let keys = [
        NSString::from_str("IOSurfaceWidth"),
        NSString::from_str("IOSurfaceHeight"),
        NSString::from_str("IOSurfaceBytesPerElement"),
        NSString::from_str("IOSurfaceBytesPerRow"),
        NSString::from_str("IOSurfaceAllocSize"),
        NSString::from_str("IOSurfacePixelFormat"),
    ];
    let values = vec![
        NSNumber::new_usize(size_bytes),
        NSNumber::new_usize(1),
        NSNumber::new_usize(1),
        NSNumber::new_usize(size_bytes),
        NSNumber::new_usize(alloc_bytes),
        NSNumber::new_usize(0),
    ];
    // Owned, and released here once IOSurfaceCreate has copied what it
    // needs. (The dictionary used to be a raw `new` that nothing released.)
    let properties = NSDictionary::from_retained_objects(&keys.each_ref().map(|k| &**k), &values);
    unsafe { ffi::IOSurfaceCreate(std::ptr::from_ref(&*properties).cast()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_iosurface_create() {
        let surface = IoSurface::new(1024).expect("IOSurface creation failed");
        assert_eq!(surface.size_bytes(), 1024);
        assert!(!surface.as_ptr().is_null());
    }

    #[test]
    fn test_iosurface_write_read_roundtrip() {
        let channels = 4;
        let spatial = 8;
        let surface = IoSurface::for_tensor(channels, spatial).expect("IOSurface creation failed");

        // Write known data
        let data: Vec<f32> = (0..channels * spatial).map(|i| i as f32 * 0.1).collect();
        surface.write_f32_as_fp16(&data, channels, spatial);

        // Read it back
        let mut out = vec![0.0f32; channels * spatial];
        surface.read_fp16_as_f32(&mut out, 0, channels, spatial);

        // Verify exact fp16 roundtrip equality
        for (i, (orig, read)) in data.iter().zip(out.iter()).enumerate() {
            let expected = half::f16::from_f32(*orig).to_f32();
            assert_eq!(
                *read, expected,
                "Mismatch at {i}: orig={orig}, read={read}, expected={expected}"
            );
        }
    }

    /// The accessors build slices over the surface's memory, so a shape that
    /// doesn't fit has to stop them in release builds too, not overrun.
    #[test]
    fn a_shape_past_the_surface_is_refused() {
        let surface = IoSurface::for_tensor(4, 8).unwrap();
        let refused =
            |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err();
        assert!(refused(&|| surface.write_f32_as_fp16(&[0.0; 5 * 8], 5, 8)));
        assert!(refused(&|| surface.write_f32_as_fp16_at(
            1,
            &[0.0; 4 * 8],
            4,
            8
        )));
        assert!(refused(&|| surface.read_fp16_as_f32(
            &mut [0.0; 5 * 8],
            0,
            5,
            8
        )));
        assert!(refused(&|| {
            let other = IoSurface::for_tensor(2, 8).unwrap();
            surface.copy_from(0, &other, 0, 4, 8);
        }));
        assert!(!refused(&|| surface.write_f32_as_fp16(&[0.0; 4 * 8], 4, 8)));
    }

    #[test]
    fn test_iosurface_f32_write_read() {
        let channels = 4;
        let spatial = 8;
        let surface =
            IoSurface::for_tensor_f32(channels, spatial).expect("IOSurface creation failed");

        // Write known f32 data using packed write (no weights)
        let data: Vec<f32> = (0..channels * spatial).map(|i| i as f32 * 0.5).collect();
        surface.write_packed_f32(&data, &[], channels, spatial);

        // Read it back
        let mut out = vec![0.0f32; channels * spatial];
        surface.read_f32(&mut out, 0, channels, spatial);

        for (i, (orig, read)) in data.iter().zip(out.iter()).enumerate() {
            assert!(
                (read - orig).abs() < 1e-6,
                "Mismatch at {i}: orig={orig}, read={read}"
            );
        }
    }

    #[test]
    fn test_iosurface_packed_f32_with_weights() {
        let ic = 4;
        let seq = 8;
        let oc = 3;
        let sp = seq + oc;
        let surface = IoSurface::for_tensor_f32(ic, sp).expect("IOSurface creation failed");

        let act: Vec<f32> = (0..ic * seq).map(|i| i as f32).collect();
        let weight: Vec<f32> = (0..ic * oc).map(|i| 100.0 + i as f32).collect();

        surface.write_packed_f32(&act, &[(&weight, oc)], ic, seq);

        // Read back the full spatial extent and verify layout
        let mut out = vec![0.0f32; ic * sp];
        surface.read_f32(&mut out, 0, ic, sp);

        // Verify per-channel: out[ch*sp .. ch*sp+seq] == act, out[ch*sp+seq .. ch*sp+sp] == weight
        for ch in 0..ic {
            for t in 0..seq {
                assert!(
                    (out[ch * sp + t] - act[ch * seq + t]).abs() < 1e-6,
                    "Act mismatch at ch={ch}, t={t}"
                );
            }
            for w in 0..oc {
                assert!(
                    (out[ch * sp + seq + w] - weight[ch * oc + w]).abs() < 1e-6,
                    "Weight mismatch at ch={ch}, w={w}"
                );
            }
        }
    }

    #[test]
    fn test_iosurface_copy() {
        let channels = 4;
        let spatial = 8;
        let src = IoSurface::for_tensor(channels, spatial).expect("src IOSurface creation failed");
        let dst = IoSurface::for_tensor(channels, spatial).expect("dst IOSurface creation failed");

        let data: Vec<f32> = (0..channels * spatial).map(|i| i as f32).collect();
        src.write_f32_as_fp16(&data, channels, spatial);

        // Copy src → dst
        dst.copy_from(0, &src, 0, channels, spatial);

        // Read from dst
        let mut out = vec![0.0f32; channels * spatial];
        dst.read_fp16_as_f32(&mut out, 0, channels, spatial);

        for (i, (orig, read)) in data.iter().zip(out.iter()).enumerate() {
            let expected = half::f16::from_f32(*orig).to_f32();
            assert_eq!(
                *read, expected,
                "Mismatch at {i}: orig={orig}, read={read}, expected={expected}"
            );
        }
    }

    #[test]
    fn test_iosurface_zero_copy_metal_buffer_interop() {
        let ctx = crate::context::MetalContext::global().expect("MetalContext initialization");
        let channels = 8;
        let spatial = 512; // 8 * 512 * 4 = 16384 bytes = 1 Apple Silicon page
        let surface = IoSurface::for_tensor_f32(channels, spatial).unwrap();

        let data: Vec<f32> = (0..channels * spatial)
            .map(|i| (i as f32) * 0.25 - 3.0)
            .collect();
        surface.write_f32_at(0, &data, channels, spatial);

        // SAFETY: no concurrent CPU or GPU access occurs during this test.
        let mut buf = unsafe {
            surface
                .as_metal_buffer_no_copy::<f32>(&ctx, false)
                .expect("zero-copy MTLBuffer from IOSurface")
        };
        assert!(buf.len() >= channels * spatial);

        // Pointer identity proves zero-copy unified memory sharing
        let surface_ptr = surface.with_fp16(|s| s.as_ptr().cast::<f32>());
        assert_eq!(buf.as_slice().as_ptr(), surface_ptr);
        assert_eq!(&buf.as_slice()[..channels * spatial], &data[..]);

        // Mutate through MetalBuffer and verify visibility via IoSurface::read_f32
        buf.as_mut_slice()[7] = 1234.5;
        buf.as_mut_slice()[channels * spatial - 1] = -9876.25;
        let mut roundtrip = vec![0.0f32; channels * spatial];
        surface.read_f32(&mut roundtrip, 0, channels, spatial);
        assert_eq!(roundtrip[7], 1234.5);
        assert_eq!(roundtrip[channels * spatial - 1], -9876.25);

        // Drop IoSurface while MetalBuffer remains alive (CFRetain guarantees backing outlives surface)
        drop(surface);
        assert_eq!(buf.as_slice()[7], 1234.5);
        assert_eq!(buf.as_slice()[channels * spatial - 1], -9876.25);
        drop(buf);
    }

    #[test]
    fn test_iosurface_sub_page_aligned_zero_copy_metal_buffer() {
        let ctx = crate::context::MetalContext::global().expect("MetalContext initialization");
        let surface = IoSurface::new_page_aligned(128).unwrap();
        assert_eq!(surface.size_bytes(), 128);
        let data: Vec<f32> = (0..32).map(|i| i as f32 * 0.5).collect();
        surface.write_f32_at(0, &data, 4, 8);

        let buf = surface.borrow_metal_buffer_read_only::<f32>(&ctx).unwrap();
        assert!(buf.len() >= crate::buffer::APPLE_PAGE_SIZE / 4);
        assert_eq!(&buf.as_slice()[..32], &data[..]);
        // Confirm `IoSurface::with_fp16` (shared read) works while read-only guard lives.
        let surface_ptr = surface.with_fp16(|s| s.as_ptr().cast::<f32>());
        assert_eq!(buf.as_slice().as_ptr(), surface_ptr);
    }
}
