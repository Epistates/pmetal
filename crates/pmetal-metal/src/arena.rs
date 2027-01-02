#![allow(unsafe_code)]

//! Metal 3.2 zero-allocation reusable workspace arena and baked `DispatchTable`
//! replay engine (`DirectMetalCommandBuffer`).
//!
//! Designed for steady-state decode on Apple7–Apple11 (M1–M5+):
//! - [`MetalWorkspaceArena`] owns one pre-allocated `MTLBuffer` and bump-allocates
//!   aligned scratch slices with zero heap/Metal allocations per token.
//! - [`DispatchTable`] records a static sequence of compute dispatches
//!   (pipeline, buffer bindings, inline constant bytes, grid/threadgroup sizes,
//!   barrier flags) for sub-microsecond replay on every decode tick.
//! - [`DirectMetalCommandBuffer`] encodes into a single Metal 3 compute encoder
//!   with automatic [`HazardTracker`] RAW/WAR/WAW `memoryBarrierWithScope:`
//!   emission, honoring [`MetalContext`]'s timeout and sticky fault latch.

use std::ptr::NonNull;
use std::sync::Arc;
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{msg_send, sel};
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLDispatchType, MTLResourceOptions, MTLSize,
};

use crate::buffer::BufferUsage;
use crate::context::{CommandQueueExt, MetalContext};
use crate::error::{MetalError, Result};
use crate::metal4_encoder::{BufferAccess, HazardTracker};

/// Default alignment for arena scratch slices (256 B covers constant-buffer
/// and vectorized load alignments across Apple Silicon GPUs).
pub const ARENA_DEFAULT_ALIGN: usize = 256;

/// Sub-allocated slice inside a [`MetalWorkspaceArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaSlice {
    /// Byte offset from the start of the backing `MTLBuffer`.
    pub offset: usize,
    /// Usable byte length requested by the caller.
    pub len: usize,
}

/// Rotating 32-bit sentinel patterns used by Gate 6 poisoned-arena verification:
/// quiet NaN (`0x7FC01234`), `0xDEADBEEF`, alternating bit pattern `0xA5A5A5A5`,
/// and signaling-NaN-like payload (`0x7FA01234`).
pub const GATE6_POISON_PATTERNS: [u32; 4] = [0x7FC0_1234, 0xDEAD_BEEF, 0xA5A5_A5A5, 0x7FA0_1234];

/// Pre-allocated, reusable bump-allocated GPU scratch arena.
pub struct MetalWorkspaceArena {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    capacity: usize,
    cursor: usize,
    active_bytes: usize,
    peak_used: usize,
    reset_count: u64,
    usage: BufferUsage,
}

// SAFETY: `MTLBuffer` is safe to send; mutations require `&mut self`.
unsafe impl Send for MetalWorkspaceArena {}
// SAFETY: `&MetalWorkspaceArena` performs no interior mutation.
unsafe impl Sync for MetalWorkspaceArena {}

impl MetalWorkspaceArena {
    /// Allocate a new reusable workspace arena of `capacity_bytes`.
    pub fn new(ctx: &MetalContext, capacity_bytes: usize, usage: BufferUsage) -> Result<Self> {
        let cap = capacity_bytes.max(ARENA_DEFAULT_ALIGN);
        let options = match usage {
            BufferUsage::Private => {
                MTLResourceOptions::StorageModePrivate
                    | MTLResourceOptions::HazardTrackingModeTracked
            }
            BufferUsage::Shared | BufferUsage::GpuReadOnly | BufferUsage::GpuWriteOnly => {
                MTLResourceOptions::StorageModeShared
                    | MTLResourceOptions::HazardTrackingModeTracked
            }
        };
        let buffer = ctx
            .device()
            .newBufferWithLength_options(cap, options)
            .ok_or_else(|| MetalError::BufferCreation {
                size: cap,
                reason: "MetalWorkspaceArena allocation failed".to_string(),
            })?;
        ctx.register_resident_buffer(&buffer);
        Ok(Self {
            buffer,
            capacity: cap,
            cursor: 0,
            active_bytes: 0,
            peak_used: 0,
            reset_count: 0,
            usage,
        })
    }

    /// Backing `MTLBuffer` handle.
    #[inline]
    pub fn metal_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buffer
    }

    /// GPU virtual address at `offset` bytes inside this resident arena buffer
    /// (used for `stop_addr` GPU early-exit checks with guaranteed residency).
    #[inline]
    pub fn gpu_address_at(&self, offset: usize) -> u64 {
        self.buffer.gpuAddress().wrapping_add(offset as u64)
    }

    /// Total capacity in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Bytes currently allocated since the last [`reset`](Self::reset).
    #[inline]
    pub fn used(&self) -> usize {
        self.cursor
    }

    /// Live scratch bytes active for the current submission (for serving telemetry).
    #[inline]
    pub fn arena_active_bytes(&self) -> usize {
        self.active_bytes.max(self.cursor)
    }

    /// Total retained backing GPU buffer capacity in bytes.
    #[inline]
    pub fn arena_retained_bytes(&self) -> usize {
        self.capacity
    }

    /// Lifetime high-water mark of scratch bytes observed on this arena.
    #[inline]
    pub fn scratch_high_water_bytes(&self) -> usize {
        self.peak_used
    }

    /// Record explicit live scratch usage for static-offset engines (such as
    /// `DirectMetalDecoder`) so [`arena_active_bytes`](Self::arena_active_bytes)
    /// and [`scratch_high_water_bytes`](Self::scratch_high_water_bytes) accurately
    /// separate live tick memory from retained peak capacity.
    #[inline]
    pub fn record_active_bytes(&mut self, bytes: usize) {
        let clamped = bytes.min(self.capacity);
        self.active_bytes = clamped;
        if clamped > self.peak_used {
            self.peak_used = clamped;
        }
    }

    /// Remaining bytes available before [`reset`](Self::reset).
    #[inline]
    pub fn remaining(&self) -> usize {
        self.capacity.saturating_sub(self.cursor)
    }

    /// Lifetime high-water mark in bytes.
    #[inline]
    pub fn peak_used(&self) -> usize {
        self.peak_used
    }

    /// Number of times [`reset`](Self::reset) has been called.
    #[inline]
    pub fn reset_count(&self) -> u64 {
        self.reset_count
    }

    /// Backing storage usage mode.
    #[inline]
    pub fn usage(&self) -> BufferUsage {
        self.usage
    }

    /// Bump-allocate `len` bytes aligned to `align` (power of two, >= 1).
    pub fn alloc_aligned(&mut self, len: usize, align: usize) -> Result<ArenaSlice> {
        let align = align.max(1);
        if !align.is_power_of_two() {
            return Err(MetalError::InvalidConfig(format!(
                "arena alignment must be a power of two, got {align}"
            )));
        }
        let aligned_start = self
            .cursor
            .checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .ok_or_else(|| MetalError::InvalidConfig("arena offset overflow".to_string()))?;
        let end = aligned_start
            .checked_add(len)
            .ok_or_else(|| MetalError::InvalidConfig("arena size overflow".to_string()))?;
        if end > self.capacity {
            return Err(MetalError::BufferCreation {
                size: len,
                reason: format!(
                    "MetalWorkspaceArena exhausted (used={}, requested={len}, cap={})",
                    self.cursor, self.capacity
                ),
            });
        }
        self.cursor = end;
        if end > self.active_bytes {
            self.active_bytes = end;
        }
        if end > self.peak_used {
            self.peak_used = end;
        }
        Ok(ArenaSlice {
            offset: aligned_start,
            len,
        })
    }

    /// Bump-allocate `len` bytes with [`ARENA_DEFAULT_ALIGN`] (256 B).
    #[inline]
    pub fn alloc_bytes(&mut self, len: usize) -> Result<ArenaSlice> {
        self.alloc_aligned(len, ARENA_DEFAULT_ALIGN)
    }

    /// Bump-allocate space for `count` elements of `T` aligned to at least
    /// `align_of::<T>().max(16)`.
    pub fn alloc_typed<T: Copy>(&mut self, count: usize) -> Result<ArenaSlice> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| MetalError::InvalidConfig("arena typed alloc overflow".to_string()))?;
        let align = std::mem::align_of::<T>().max(16);
        self.alloc_aligned(bytes, align)
    }

    /// Reset bump cursor to `0` for reuse on the next decode tick.
    ///
    /// Callers must ensure prior GPU submissions referencing this arena have
    /// completed before reusing overlapping slices.
    #[inline]
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.active_bytes = 0;
        self.reset_count += 1;
    }

    /// Fill `[offset .. offset + len)` in a `Shared` arena with repeating 32-bit
    /// sentinel `pattern` (used by Gate 6 poisoned-arena barrier verification).
    pub fn poison_range(&self, offset: usize, len: usize, pattern: u32) -> Result<()> {
        if self.usage == BufferUsage::Private {
            return Err(MetalError::InvalidConfig(
                "cannot CPU-poison a Private MetalWorkspaceArena".to_string(),
            ));
        }
        let end = offset
            .checked_add(len)
            .ok_or_else(|| MetalError::InvalidConfig("arena poison range overflow".to_string()))?;
        if end > self.capacity {
            return Err(MetalError::BufferSizeMismatch {
                expected: end,
                actual: self.capacity,
            });
        }
        if len == 0 {
            return Ok(());
        }
        let pat_bytes = pattern.to_le_bytes();
        let base = self.buffer.contents();
        // SAFETY: `self.buffer` is `StorageModeShared` and `offset + len <= self.capacity`.
        unsafe {
            let dst = base.as_ptr().cast::<u8>().add(offset);
            let mut i = 0usize;
            while i + 4 <= len {
                std::ptr::copy_nonoverlapping(pat_bytes.as_ptr(), dst.add(i), 4);
                i += 4;
            }
            while i < len {
                *dst.add(i) = pat_bytes[i & 3];
                i += 1;
            }
        }
        Ok(())
    }

    /// Fill the entire arena capacity with repeating 32-bit sentinel `pattern`.
    #[inline]
    pub fn poison_all(&self, pattern: u32) -> Result<()> {
        self.poison_range(0, self.capacity, pattern)
    }

    /// Fill all currently unused/reclaimed bytes `[arena_active_bytes() .. capacity)`
    /// with repeating 32-bit sentinel `pattern`.
    #[inline]
    pub fn poison_unused(&self, pattern: u32) -> Result<()> {
        let start = self.arena_active_bytes();
        self.poison_range(start, self.capacity.saturating_sub(start), pattern)
    }

    /// Copy `data` into a freshly bump-allocated slice inside a `Shared` arena.
    pub fn upload_bytes(&mut self, data: &[u8]) -> Result<ArenaSlice> {
        if self.usage == BufferUsage::Private {
            return Err(MetalError::InvalidConfig(
                "cannot CPU-upload into a Private MetalWorkspaceArena".to_string(),
            ));
        }
        let slice = self.alloc_aligned(data.len(), 16)?;
        if !data.is_empty() {
            let base: NonNull<std::ffi::c_void> = self.buffer.contents();
            // SAFETY: `self.buffer` is `StorageModeShared` and `slice.offset + data.len() <= self.capacity`.
            unsafe {
                let dst = base.as_ptr().cast::<u8>().add(slice.offset);
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            }
        }
        Ok(slice)
    }

    /// Write `values` into a `Shared` arena at `offset` (bounds- and alignment-checked).
    pub fn write_slice_at<T: Copy>(&self, offset: usize, values: &[T]) -> Result<()> {
        if self.usage == BufferUsage::Private {
            return Err(MetalError::InvalidConfig(
                "cannot CPU-write into a Private MetalWorkspaceArena".to_string(),
            ));
        }
        let align = std::mem::align_of::<T>().max(1);
        if !offset.is_multiple_of(align) {
            return Err(MetalError::InvalidConfig(format!(
                "arena write offset {offset} not aligned to {align}"
            )));
        }
        let bytes = std::mem::size_of_val(values);
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| MetalError::InvalidConfig("arena write overflow".to_string()))?;
        if end > self.capacity {
            return Err(MetalError::BufferSizeMismatch {
                expected: end,
                actual: self.capacity,
            });
        }
        if bytes > 0 {
            let base = self.buffer.contents();
            // SAFETY: `self.buffer` is `StorageModeShared`, offset is aligned to `T`,
            // and `offset + bytes <= self.capacity`.
            unsafe {
                let dst = base.as_ptr().cast::<u8>().add(offset).cast::<T>();
                std::ptr::copy_nonoverlapping(values.as_ptr(), dst, values.len());
            }
        }
        Ok(())
    }

    /// Read a single `T` from a `Shared` arena at `offset` (bounds- and alignment-checked).
    pub fn read_scalar_at<T: Copy>(&self, offset: usize) -> Result<T> {
        if self.usage == BufferUsage::Private {
            return Err(MetalError::InvalidConfig(
                "cannot CPU-read from a Private MetalWorkspaceArena".to_string(),
            ));
        }
        let align = std::mem::align_of::<T>().max(1);
        if !offset.is_multiple_of(align) {
            return Err(MetalError::InvalidConfig(format!(
                "arena read offset {offset} not aligned to {align}"
            )));
        }
        let end = offset
            .checked_add(std::mem::size_of::<T>())
            .ok_or_else(|| MetalError::InvalidConfig("arena read overflow".to_string()))?;
        if end > self.capacity {
            return Err(MetalError::BufferSizeMismatch {
                expected: end,
                actual: self.capacity,
            });
        }
        let base = self.buffer.contents();
        // SAFETY: `self.buffer` is `StorageModeShared`, aligned to `T`, and in bounds.
        Ok(unsafe { std::ptr::read(base.as_ptr().cast::<u8>().add(offset).cast::<T>()) })
    }

    /// Read `count` elements of `T` from a `Shared` arena at `offset`.
    pub fn read_vec_at<T: Copy + Default>(&self, offset: usize, count: usize) -> Result<Vec<T>> {
        if self.usage == BufferUsage::Private {
            return Err(MetalError::InvalidConfig(
                "cannot CPU-read from a Private MetalWorkspaceArena".to_string(),
            ));
        }
        let align = std::mem::align_of::<T>().max(1);
        if !offset.is_multiple_of(align) {
            return Err(MetalError::InvalidConfig(format!(
                "arena read offset {offset} not aligned to {align}"
            )));
        }
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| MetalError::InvalidConfig("arena read overflow".to_string()))?;
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| MetalError::InvalidConfig("arena read overflow".to_string()))?;
        if end > self.capacity {
            return Err(MetalError::BufferSizeMismatch {
                expected: end,
                actual: self.capacity,
            });
        }
        let mut out = vec![T::default(); count];
        if bytes > 0 {
            let base = self.buffer.contents();
            // SAFETY: `self.buffer` is `StorageModeShared`, aligned to `T`, and in bounds.
            unsafe {
                let src = base.as_ptr().cast::<u8>().add(offset).cast::<T>();
                std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), count);
            }
        }
        Ok(out)
    }
}

/// One buffer binding inside a [`BakedDispatch`].
#[derive(Clone)]
pub struct BakedBufferBinding {
    /// Argument buffer index (`[[buffer(index)]]`).
    pub index: usize,
    /// Bound `MTLBuffer` handle (retained).
    pub buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Offset in bytes within `buffer`.
    pub offset: usize,
    /// Byte length accessed by this dispatch (for hazard tracking).
    pub len: usize,
    /// Whether this dispatch writes to the range.
    pub write: bool,
}

/// One inline parameter (`setBytes:`) binding inside a [`BakedDispatch`].
#[derive(Clone)]
pub struct BakedBytesBinding {
    /// Argument buffer index (`[[buffer(index)]]`).
    pub index: usize,
    /// Small inline constant payload (<= 4 KiB).
    pub bytes: Vec<u8>,
}

/// Single baked compute dispatch entry for zero-allocation replay.
#[derive(Clone)]
pub struct BakedDispatch {
    /// Precompiled compute pipeline state.
    pub pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// Retained buffer bindings.
    pub buffers: Vec<BakedBufferBinding>,
    /// Inline constant byte bindings.
    pub inline_bytes: Vec<BakedBytesBinding>,
    /// Threadgroup grid dimensions.
    pub grid: MTLSize,
    /// Threads per threadgroup.
    pub threads_per_threadgroup: MTLSize,
    /// Whether a `MTLBarrierScopeBuffers` barrier must precede this dispatch.
    pub barrier_before: bool,
}

/// Pre-baked sequence of compute dispatches with precomputed RAW/WAR/WAW
/// barriers for zero-allocation steady-state decode replay.
#[derive(Clone, Default)]
pub struct DispatchTable {
    dispatches: Vec<BakedDispatch>,
    hazards: HazardTracker,
}

impl DispatchTable {
    /// Create an empty dispatch table.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a dispatch entry, automatically computing `barrier_before` from
    /// RAW/WAR/WAW overlap with earlier entries via [`HazardTracker`].
    pub fn push(
        &mut self,
        pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        buffers: Vec<BakedBufferBinding>,
        inline_bytes: Vec<BakedBytesBinding>,
        grid: MTLSize,
        threads_per_threadgroup: MTLSize,
    ) -> bool {
        let accesses: Vec<BufferAccess> = buffers
            .iter()
            .map(|b| {
                if b.write {
                    BufferAccess::write_buffer(&b.buffer, b.offset, b.len)
                } else {
                    BufferAccess::read_buffer(&b.buffer, b.offset, b.len)
                }
            })
            .collect();
        let barrier_before = self.hazards.record(&accesses);
        self.dispatches.push(BakedDispatch {
            pipeline,
            buffers,
            inline_bytes,
            grid,
            threads_per_threadgroup,
            barrier_before,
        });
        barrier_before
    }

    /// Number of baked dispatches.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.dispatches.len()
    }

    /// Whether the dispatch table is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dispatches.is_empty()
    }

    /// Total precomputed intra-encoder barriers in this table.
    #[inline]
    #[must_use]
    pub fn barriers_count(&self) -> usize {
        self.hazards.barriers_emitted()
    }

    /// Borrow all baked dispatches.
    #[inline]
    pub fn dispatches(&self) -> &[BakedDispatch] {
        &self.dispatches
    }

    /// Overwrite an existing inline-bytes (`setBytes:`) binding payload in place
    /// with zero heap allocation.
    ///
    /// Fails if `dispatch_idx` is out of bounds, no binding matches
    /// `binding_idx`, or `bytes.len()` differs from the recorded slice length.
    pub fn update_inline_bytes(
        &mut self,
        dispatch_idx: usize,
        binding_idx: usize,
        bytes: &[u8],
    ) -> Result<()> {
        let dispatch_len = self.dispatches.len();
        let dispatch = self.dispatches.get_mut(dispatch_idx).ok_or_else(|| {
            MetalError::InvalidConfig(format!(
                "DispatchTable dispatch_idx {dispatch_idx} out of bounds (len {dispatch_len})"
            ))
        })?;
        let slot = dispatch
            .inline_bytes
            .iter_mut()
            .find(|b| b.index == binding_idx)
            .ok_or_else(|| {
                MetalError::InvalidConfig(format!(
                    "DispatchTable dispatch {dispatch_idx} has no inline binding {binding_idx}"
                ))
            })?;
        if slot.bytes.len() != bytes.len() {
            return Err(MetalError::BufferSizeMismatch {
                expected: slot.bytes.len(),
                actual: bytes.len(),
            });
        }
        slot.bytes.copy_from_slice(bytes);
        Ok(())
    }

    /// Clear all baked dispatches and reset hazard state.
    pub fn clear(&mut self) {
        self.dispatches.clear();
        self.hazards.reset();
    }
}

/// Metal 3.2 single-command-buffer direct execution engine supporting live
/// hazard-tracked dispatches, offline recording into a [`DispatchTable`], and
/// zero-allocation [`DispatchTable`] replay.
pub struct DirectMetalCommandBuffer {
    ctx: Arc<MetalContext>,
    command_buffer: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    recording: Option<DispatchTable>,
    hazards: HazardTracker,
    dispatch_count: usize,
    /// `true` when backed by `MTLDispatchTypeConcurrent` (requires explicit
    /// `memoryBarrierWithScope:`); `false` for `MTLDispatchTypeSerial` (hardware
    /// already guarantees tracked-buffer coherence without redundant L2 flushes).
    concurrent: bool,
}

/// Tuple describing one live buffer binding for
/// [`DirectMetalCommandBuffer::encode_dispatch`]:
/// `(index, buffer, offset, len, write)`.
pub type LiveBufferBinding<'a> = (usize, &'a ProtocolObject<dyn MTLBuffer>, usize, usize, bool);

impl DirectMetalCommandBuffer {
    /// Open a new single-encoder serial direct command buffer on `ctx`.
    ///
    /// Metal's `MTLDispatchTypeSerial` encoder enforces tracked-buffer RAW/WAR/WAW
    /// coherence in hardware without emitting redundant `memoryBarrierWithScope:` L2 flushes.
    pub fn new(ctx: Arc<MetalContext>) -> Result<Self> {
        let command_buffer = ctx.command_queue().new_command_buffer()?;
        let encoder = command_buffer
            .computeCommandEncoder()
            .ok_or(MetalError::EncoderCreation)?;
        Ok(Self {
            ctx,
            command_buffer: Some(command_buffer),
            encoder: Some(encoder),
            recording: None,
            hazards: HazardTracker::new(),
            dispatch_count: 0,
            concurrent: false,
        })
    }

    /// Open a new single-encoder serial direct command buffer backed by
    /// `commandBufferWithUnretainedReferences` for synchronous [`DispatchTable`] replay.
    ///
    /// Eliminates Metal's retained-reference tracking across ~1,500 buffer bindings/token;
    /// callers MUST hold strong references to the replayed `DispatchTable` and every
    /// bound buffer until [`Self::execute`] returns.
    pub fn new_for_sync_replay(ctx: Arc<MetalContext>) -> Result<Self> {
        let command_buffer = ctx.command_queue().new_command_buffer_unretained()?;
        let encoder = objc2::rc::autoreleasepool(|_| command_buffer.computeCommandEncoder())
            .ok_or(MetalError::EncoderCreation)?;
        Ok(Self {
            ctx,
            command_buffer: Some(command_buffer),
            encoder: Some(encoder),
            recording: None,
            hazards: HazardTracker::new(),
            dispatch_count: 0,
            concurrent: false,
        })
    }

    /// Open a new single-encoder concurrent direct command buffer (`MTLDispatchTypeConcurrent`)
    /// relying strictly on [`HazardTracker`]-placed `memoryBarrierWithScope:` barriers.
    pub fn new_concurrent(ctx: Arc<MetalContext>) -> Result<Self> {
        let command_buffer = ctx.command_queue().new_command_buffer()?;
        let encoder = command_buffer
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .ok_or(MetalError::EncoderCreation)?;
        Ok(Self {
            ctx,
            command_buffer: Some(command_buffer),
            encoder: Some(encoder),
            recording: None,
            hazards: HazardTracker::new(),
            dispatch_count: 0,
            concurrent: true,
        })
    }

    /// Open a recorder that captures subsequent `encode_dispatch` calls into a
    /// reusable [`DispatchTable`] without creating a GPU command buffer.
    #[inline]
    #[must_use]
    pub fn new_recorder(ctx: Arc<MetalContext>) -> Self {
        Self {
            ctx,
            command_buffer: None,
            encoder: None,
            recording: Some(DispatchTable::new()),
            hazards: HazardTracker::new(),
            dispatch_count: 0,
            concurrent: false,
        }
    }

    /// Finish recording and return the populated [`DispatchTable`].
    pub fn into_dispatch_table(mut self) -> Result<DispatchTable> {
        self.recording.take().ok_or_else(|| {
            MetalError::InvalidConfig(
                "DirectMetalCommandBuffer is not in DispatchTable recording mode".into(),
            )
        })
    }

    /// Borrow the owning [`MetalContext`].
    #[inline]
    pub fn context(&self) -> &Arc<MetalContext> {
        &self.ctx
    }

    /// Total dispatches encoded so far.
    #[inline]
    pub fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    /// Total `memoryBarrierWithScope:` barriers emitted so far.
    #[inline]
    pub fn barriers_emitted(&self) -> usize {
        self.hazards.barriers_emitted()
    }

    /// Emit a buffer-scope memory barrier inside the active compute encoder.
    pub fn memory_barrier_buffers(&self) -> Result<()> {
        let enc = self
            .encoder
            .as_ref()
            .ok_or(MetalError::CommandBufferCreation)?;
        // SAFETY: `memoryBarrierWithScope:` is standard macOS 10.14+ Metal API.
        unsafe {
            let has_sel: objc2::runtime::Bool =
                msg_send![&**enc, respondsToSelector: sel!(memoryBarrierWithScope:)];
            if has_sel.as_bool() {
                let scope = MTLBarrierScope::Buffers;
                let _: () = msg_send![&**enc, memoryBarrierWithScope: scope];
            }
        }
        Ok(())
    }

    /// Replay a pre-baked [`DispatchTable`] inside this single encoder with
    /// zero per-dispatch allocations.
    pub fn replay_dispatch_table(&mut self, table: &DispatchTable) -> Result<()> {
        let enc = self
            .encoder
            .as_ref()
            .ok_or(MetalError::CommandBufferCreation)?;
        let concurrent = self.concurrent;
        objc2::rc::autoreleasepool(|_| {
            let mut last_pso: usize = 0;
            for d in table.dispatches() {
                if concurrent && d.barrier_before {
                    // SAFETY: `enc` is active between creation and `endEncoding`; macOS 10.14+
                    // always implements `memoryBarrierWithScope:`.
                    unsafe {
                        let _: () = msg_send![
                            &**enc,
                            memoryBarrierWithScope: MTLBarrierScope::Buffers
                        ];
                    }
                }
                let pso_ptr = std::ptr::from_ref(&*d.pipeline) as *const () as usize;
                if pso_ptr != last_pso {
                    enc.setComputePipelineState(&d.pipeline);
                    last_pso = pso_ptr;
                }
                for b in &d.buffers {
                    // SAFETY: caller validated buffer bounds when constructing `DispatchTable`.
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&b.buffer), b.offset, b.index);
                    }
                }
                for ib in &d.inline_bytes {
                    if !ib.bytes.is_empty() {
                        let ptr = NonNull::from(ib.bytes.as_slice()).cast::<std::ffi::c_void>();
                        // SAFETY: Metal copies `ib.bytes` immediately during `setBytes:length:atIndex:`.
                        unsafe {
                            enc.setBytes_length_atIndex(ptr, ib.bytes.len(), ib.index);
                        }
                    }
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(d.grid, d.threads_per_threadgroup);
                self.dispatch_count += 1;
            }
        });
        Ok(())
    }

    /// Record one live dispatch with automatic RAW/WAR/WAW hazard tracking.
    pub fn encode_dispatch(
        &mut self,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[LiveBufferBinding<'_>],
        inline_bytes: &[(usize, &[u8])],
        grid: MTLSize,
        threads_per_threadgroup: MTLSize,
    ) -> Result<bool> {
        if let Some(ref mut table) = self.recording {
            let baked_buffers: Vec<BakedBufferBinding> = buffers
                .iter()
                .map(|&(index, buf, offset, len, write)| BakedBufferBinding {
                    index,
                    buffer: Retained::from(buf),
                    offset,
                    len,
                    write,
                })
                .collect();
            let baked_bytes: Vec<BakedBytesBinding> = inline_bytes
                .iter()
                .map(|&(index, bytes)| BakedBytesBinding {
                    index,
                    bytes: bytes.to_vec(),
                })
                .collect();
            let emitted = table.push(
                Retained::from(pipeline),
                baked_buffers,
                baked_bytes,
                grid,
                threads_per_threadgroup,
            );
            self.dispatch_count += 1;
            return Ok(emitted);
        }
        let accesses: Vec<BufferAccess> = buffers
            .iter()
            .map(|&(_, buf, off, len, write)| {
                if write {
                    BufferAccess::write_buffer(buf, off, len)
                } else {
                    BufferAccess::read_buffer(buf, off, len)
                }
            })
            .collect();
        let emitted = self.hazards.record(&accesses);
        if emitted && self.concurrent {
            self.memory_barrier_buffers()?;
        }
        let enc = self
            .encoder
            .as_ref()
            .ok_or(MetalError::CommandBufferCreation)?;
        enc.setComputePipelineState(pipeline);
        for &(index, buf, off, _, _) in buffers {
            // SAFETY: caller supplies valid `off <= buf.length()` bindings.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(buf), off, index);
            }
        }
        for &(index, bytes) in inline_bytes {
            if !bytes.is_empty() {
                let ptr = NonNull::from(bytes).cast::<std::ffi::c_void>();
                // SAFETY: Metal copies `bytes` immediately during the call.
                unsafe {
                    enc.setBytes_length_atIndex(ptr, bytes.len(), index);
                }
            }
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid, threads_per_threadgroup);
        self.dispatch_count += 1;
        Ok(emitted)
    }

    /// Execute all queued dispatches, wait for completion, and return `(gpu_exec_ms, commit_wait_ms)`.
    pub fn execute_timed(mut self) -> Result<(f64, f64)> {
        if let Some(encoder) = self.encoder.take() {
            encoder.endEncoding();
        }
        let cb = self
            .command_buffer
            .take()
            .ok_or(MetalError::CommandBufferCreation)?;
        let t0 = Instant::now();
        cb.commit();
        cb.waitUntilCompleted();
        let wait_ms = t0.elapsed().as_secs_f64() * 1e3;
        if let Some(error) = cb.error() {
            let msg = error.to_string();
            self.ctx.record_gpu_error(msg.clone());
            return Err(MetalError::ExecutionFailed(msg));
        }
        let gpu_start = cb.GPUStartTime();
        let gpu_end = cb.GPUEndTime();
        let gpu_ms = if gpu_end > gpu_start {
            (gpu_end - gpu_start) * 1e3
        } else {
            0.0
        };
        Ok((gpu_ms, wait_ms))
    }

    /// Execute all queued dispatches and wait up to `ctx.gpu_wait_timeout()`.
    /// Latches sticky GPU errors on [`MetalContext`] on failure or timeout.
    pub fn execute(self) -> Result<()> {
        let timeout = self.ctx.gpu_wait_timeout();
        self.execute_with_timeout(timeout)
    }

    /// Execute all queued dispatches with an explicit timeout.
    pub fn execute_with_timeout(mut self, timeout: Duration) -> Result<()> {
        if let Some(encoder) = self.encoder.take() {
            encoder.endEncoding();
        }
        let cb = self
            .command_buffer
            .take()
            .ok_or(MetalError::CommandBufferCreation)?;
        cb.commit();

        let deadline = Instant::now() + timeout;
        // Wait with a blocking completion poll so timeouts actually return
        // instead of hanging forever.
        if timeout >= Duration::from_secs(60) {
            cb.waitUntilCompleted();
        } else {
            while Instant::now() < deadline {
                let status = cb.status();
                if status == objc2_metal::MTLCommandBufferStatus::Completed
                    || status == objc2_metal::MTLCommandBufferStatus::Error
                {
                    break;
                }
                std::thread::sleep(Duration::from_micros(100));
            }
            let status = cb.status();
            if status != objc2_metal::MTLCommandBufferStatus::Completed
                && status != objc2_metal::MTLCommandBufferStatus::Error
            {
                let err = MetalError::GpuTimeout {
                    operation_id: 0,
                    timeout,
                };
                self.ctx.record_gpu_error(err.to_string());
                return Err(err);
            }
        }

        if let Some(error) = cb.error() {
            let msg = error.to_string();
            self.ctx.record_gpu_error(msg.clone());
            return Err(MetalError::ExecutionFailed(msg));
        }
        Ok(())
    }

    /// Gate 6 reference schedule: execute each dispatch in `table` inside its own
    /// separate `MTLCommandBuffer` and `waitUntilCompleted()` before starting the
    /// next dispatch.
    ///
    /// Eliminates all intra-encoder concurrency so any missing
    /// `memoryBarrierWithScope:` or race in single-CB [`DispatchTable`] replay
    /// manifests immediately under bit-exact comparison.
    pub fn execute_dispatch_table_per_dispatch_sync(
        ctx: Arc<MetalContext>,
        table: &DispatchTable,
    ) -> Result<()> {
        for d in table.dispatches() {
            let cb = ctx.command_queue().new_command_buffer()?;
            {
                let enc = cb
                    .computeCommandEncoder()
                    .ok_or(MetalError::EncoderCreation)?;
                enc.setComputePipelineState(&d.pipeline);
                for b in &d.buffers {
                    // SAFETY: buffer bindings were validated when constructing `DispatchTable`.
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&b.buffer), b.offset, b.index);
                    }
                }
                for ib in &d.inline_bytes {
                    if !ib.bytes.is_empty() {
                        let ptr = NonNull::from(ib.bytes.as_slice()).cast::<std::ffi::c_void>();
                        // SAFETY: Metal copies `ib.bytes` immediately during `setBytes:length:atIndex:`.
                        unsafe {
                            enc.setBytes_length_atIndex(ptr, ib.bytes.len(), ib.index);
                        }
                    }
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(d.grid, d.threads_per_threadgroup);
                enc.endEncoding();
            }
            cb.commit();
            cb.waitUntilCompleted();
            if let Some(error) = cb.error() {
                let msg = error.to_string();
                ctx.record_gpu_error(msg.clone());
                return Err(MetalError::ExecutionFailed(msg));
            }
        }
        Ok(())
    }
}

impl Drop for DirectMetalCommandBuffer {
    fn drop(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            encoder.endEncoding();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_bump_allocates_aligns_and_reuses_without_reallocation() {
        let ctx = MetalContext::global().expect("MetalContext initialization");
        let mut arena = MetalWorkspaceArena::new(&ctx, 4096, BufferUsage::Shared).unwrap();
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.remaining(), 4096);

        let a = arena.alloc_bytes(17).unwrap();
        assert_eq!(a.offset, 0);
        assert_eq!(a.len, 17);

        let b = arena.alloc_bytes(64).unwrap();
        assert_eq!(b.offset, ARENA_DEFAULT_ALIGN);
        assert_eq!(arena.used(), ARENA_DEFAULT_ALIGN + 64);

        let u = arena.upload_bytes(&[1, 2, 3, 4]).unwrap();
        assert_eq!(u.offset % 16, 0);
        assert!(arena.peak_used() >= u.offset + 4);

        // Exhaustion returns explicit error.
        assert!(arena.alloc_bytes(16 * 1024).is_err());

        arena.reset();
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.arena_active_bytes(), 0);
        assert_eq!(arena.arena_retained_bytes(), 4096);
        assert!(arena.scratch_high_water_bytes() >= u.offset + 4);
        assert_eq!(arena.reset_count(), 1);
        let c = arena.alloc_bytes(32).unwrap();
        assert_eq!(c.offset, 0);

        // Gate 6 poisoning fills unused slices without clobbering active region.
        arena.write_slice_at(0, &[0x1122_3344u32; 8]).unwrap();
        arena.poison_unused(GATE6_POISON_PATTERNS[0]).unwrap();
        let active_vals: Vec<u32> = arena.read_vec_at(0, 8).unwrap();
        assert_eq!(active_vals, vec![0x1122_3344u32; 8]);
        let poisoned_tail: Vec<u32> = arena.read_vec_at(32, 8).unwrap();
        assert_eq!(poisoned_tail, vec![GATE6_POISON_PATTERNS[0]; 8]);

        // Static-offset active-bytes accounting tracks live vs retained peak.
        arena.reset();
        arena.record_active_bytes(1024);
        assert_eq!(arena.arena_active_bytes(), 1024);
        assert_eq!(arena.arena_retained_bytes(), 4096);
        assert!(arena.scratch_high_water_bytes() >= 1024);
    }
}
