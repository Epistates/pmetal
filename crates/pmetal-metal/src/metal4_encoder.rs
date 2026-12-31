#![allow(unsafe_code)]

//! Dynamic Metal 4 command encoding (`MTL4CommandQueue`, `MTL4CommandAllocator`,
//! `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`).
//!
//! Resolves all macOS 26+ Metal 4 classes and selectors strictly at runtime via
//! `AnyClass::get` and `respondsToSelector:` so the crate remains binary
//! compatible with macOS 14–15 (zero hard-linked macOS 26 symbols).
//!
//! Features:
//! - Double-buffered `alloc[2]` / `cb[2]` submission slots so command buffer N+1
//!   can be encoded while N executes on the GPU.
//! - 2 MiB `16 B`-aligned parameter staging ring (two 1 MiB halves matching the
//!   double-buffered slots) replacing Metal 3 `setBytes:`.
//! - Optional `wake_pso` (`mtl4_wake_noop`) residency priming to eliminate
//!   round-1 decode stalls after Metal 3 prefill.
//! - Hybrid completion wait: brief `20 ms` yield-poll avoiding Mach interrupt
//!   jitter followed by blocking `MTLSharedEvent::waitUntilSignaledValue:timeoutMS:`
//!   (no 30 s CPU spin burn), wired to [`MetalContext`]'s sticky fault latch.
//! - Automatic intra-encoder [`ByteRangeSet`] RAW/WAR/WAW hazard tracking:
//!   emits `barrierAfterEncoderStages:MTLStageDispatch
//!   beforeEncoderStages:MTLStageDispatch
//!   visibilityOptions:MTL4VisibilityOptionDevice` **only** when actual byte
//!   ranges overlap.
//! - Correct `MTLStages` bitmasks from `Metal/MTLCommandEncoder.h`:
//!   `MTLStageResourceState = 1 << 26`, `MTLStageDispatch = 1 << 27`,
//!   `MTLStageBlit = 1 << 28`.

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Bool, ProtocolObject};
use objc2::{msg_send, sel};
use objc2_foundation::{NSError, NSObjectProtocol};
use objc2_metal::{
    MTLBuffer, MTLComputePipelineState, MTLDevice, MTLResidencySet, MTLResourceOptions,
    MTLSharedEvent, MTLSize,
};

use crate::context::MetalContext;
use crate::error::{MetalError, Result};
use crate::timeline::counter_heap::Metal4CounterHeap;

/// `MTLStageResourceState` bitmask from `Metal/MTLCommandEncoder.h`.
pub const MTL_STAGE_RESOURCE_STATE: usize = 1 << 26;

/// `MTLStageDispatch` bitmask from `Metal/MTLCommandEncoder.h`.
pub const MTL_STAGE_DISPATCH: usize = 1 << 27;

/// `MTLStageBlit` bitmask from `Metal/MTLCommandEncoder.h`.
pub const MTL_STAGE_BLIT: usize = 1 << 28;

/// `MTL4VisibilityOptionDevice` bitmask from `Metal/MTL4CommandEncoder.h`.
pub const MTL4_VISIBILITY_OPTION_DEVICE: usize = 1 << 0;

/// Total capacity of the shared parameter staging ring buffer (2 MiB, split
/// into two 1 MiB halves for double-buffered submission slots).
pub const STAGING_RING_BYTES: usize = 2 * 1024 * 1024;
/// Per-slot staging ring slice capacity (1 MiB).
pub const STAGING_SLOT_BYTES: usize = STAGING_RING_BYTES / 2;
/// Slot alignment for staged parameter structs (16 B, Inferrax convention).
pub const STAGING_ALIGN: usize = 16;
/// Maximum buffer-binding slots configured on the `MTL4ArgumentTable` (API max is 31).
pub const MAX_BUFFER_BIND_COUNT: usize = 31;
/// Duration spent in low-latency `yield_now()` polling before falling back to
/// blocking `waitUntilSignaledValue:timeoutMS:`.
const YIELD_POLL_WINDOW: Duration = Duration::from_millis(20);

/// Number of double-buffered Metal 4 command slots.
const NUM_SLOTS: usize = 2;

/// Coalescing sorted set of half-open `[start, end)` `u64` intervals used for
/// intra-encoder RAW/WAR/WAW hazard tracking and sparse heap free-page maps
/// (zero external dependencies).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ByteRangeSet {
    /// Sorted, non-overlapping, non-adjacent half-open `(start, end)` intervals
    /// with `start < end`.
    ranges: Vec<(u64, u64)>,
}

impl ByteRangeSet {
    /// Create an empty interval set.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self { ranges: Vec::new() }
    }

    /// Clear all intervals while retaining allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.ranges.clear();
    }

    /// Whether the set contains no intervals.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Number of coalesced intervals currently stored.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Return the first coalesced interval, if any.
    #[inline]
    #[must_use]
    pub fn first(&self) -> Option<(u64, u64)> {
        self.ranges.first().copied()
    }

    /// Iterate over coalesced `(start, end)` intervals in ascending order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.ranges.iter().copied()
    }

    /// Return `true` if `[start, end)` overlaps any stored interval.
    /// Empty intervals (`start >= end`) never overlap.
    #[inline]
    #[must_use]
    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        if start >= end || self.ranges.is_empty() {
            return false;
        }
        // First interval whose `end > start`.
        let idx = self.ranges.partition_point(|&(_, r_end)| r_end <= start);
        if let Some(&(r_start, _)) = self.ranges.get(idx) {
            r_start < end
        } else {
            false
        }
    }

    /// Insert `[start, end)` and coalesce overlapping or adjacent intervals.
    pub fn insert(&mut self, mut start: u64, mut end: u64) {
        if start >= end {
            return;
        }
        // Find first interval with `r_end >= start` (adjacent or overlapping).
        let lo = self.ranges.partition_point(|&(_, r_end)| r_end < start);
        let mut hi = lo;
        while hi < self.ranges.len() && self.ranges[hi].0 <= end {
            start = start.min(self.ranges[hi].0);
            end = end.max(self.ranges[hi].1);
            hi += 1;
        }
        if lo == hi {
            self.ranges.insert(lo, (start, end));
        } else {
            self.ranges[lo] = (start, end);
            if hi > lo + 1 {
                self.ranges.drain((lo + 1)..hi);
            }
        }
    }

    /// Remove `[start, end)`, splitting any covering interval cleanly.
    pub fn remove(&mut self, start: u64, end: u64) {
        if start >= end || self.ranges.is_empty() {
            return;
        }
        let lo = self.ranges.partition_point(|&(_, r_end)| r_end <= start);
        let mut hi = lo;
        while hi < self.ranges.len() && self.ranges[hi].0 < end {
            hi += 1;
        }
        if lo == hi {
            return;
        }
        let first = self.ranges[lo];
        let last = self.ranges[hi - 1];
        let mut replacement = [(0u64, 0u64); 2];
        let mut count = 0usize;
        if first.0 < start {
            replacement[count] = (first.0, start);
            count += 1;
        }
        if last.1 > end {
            replacement[count] = (end, last.1);
            count += 1;
        }
        self.ranges
            .splice(lo..hi, replacement[..count].iter().copied());
    }
}

/// GPU virtual byte-range access descriptor for automatic intra-encoder
/// RAW/WAR/WAW hazard tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferAccess {
    /// Inclusive GPU virtual address or buffer-keyed byte start.
    pub start: u64,
    /// Exclusive GPU virtual address or buffer-keyed byte end.
    pub end: u64,
    /// `true` if the dispatch writes to `[start, end)`; `false` for read-only.
    pub write: bool,
}

impl BufferAccess {
    /// Create a read-only access covering `offset..offset+len` in `buffer`.
    #[inline]
    pub fn read_buffer(buffer: &ProtocolObject<dyn MTLBuffer>, offset: usize, len: usize) -> Self {
        let base = buffer.gpuAddress().wrapping_add(offset as u64);
        Self {
            start: base,
            end: base.saturating_add(len as u64),
            write: false,
        }
    }

    /// Create a write access covering `offset..offset+len` in `buffer`.
    #[inline]
    pub fn write_buffer(buffer: &ProtocolObject<dyn MTLBuffer>, offset: usize, len: usize) -> Self {
        let base = buffer.gpuAddress().wrapping_add(offset as u64);
        Self {
            start: base,
            end: base.saturating_add(len as u64),
            write: true,
        }
    }
}

/// Intra-encoder RAW/WAR/WAW hazard tracker mirroring `uzu`'s `RangeSet` logic.
#[derive(Debug, Clone, Default)]
pub struct HazardTracker {
    reads: ByteRangeSet,
    writes: ByteRangeSet,
    write_rows: Option<(u64, u64)>,
    barriers_emitted: usize,
}

impl HazardTracker {
    /// Create an empty hazard tracker.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Total barriers emitted since creation or last [`reset`](Self::reset).
    #[inline]
    #[must_use]
    pub fn barriers_emitted(&self) -> usize {
        self.barriers_emitted
    }

    /// Reset tracked read/write sets (does not reset `barriers_emitted`).
    #[inline]
    pub fn clear_ranges(&mut self) {
        self.reads.clear();
        self.writes.clear();
    }

    /// Full reset including barrier counter.
    #[inline]
    pub fn reset(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.write_rows = None;
        self.barriers_emitted = 0;
    }

    /// Scope strided row writes `(row_bytes, stride)` for partial-row hazard
    /// tracking (mirrors `uzu`'s `with_write_rows`).
    pub fn set_write_rows(&mut self, rows: Option<(u64, u64)>) {
        self.write_rows = rows;
    }

    /// Evaluate `accesses` against prior reads/writes. Returns `true` if a
    /// dispatch barrier is required (RAW, WAR, or WAW overlap detected), clears
    /// prior sets when triggered, and records the new accesses.
    pub fn record(&mut self, accesses: &[BufferAccess]) -> bool {
        let expanded: Vec<(u64, u64, bool)> = if let Some((row_bytes, stride)) = self.write_rows
            && stride > 0
            && row_bytes > 0
        {
            let mut v = Vec::with_capacity(accesses.len());
            for access in accesses {
                if access.write && access.end > access.start {
                    let mut cursor = access.start;
                    while cursor < access.end {
                        let r_end = cursor.saturating_add(row_bytes).min(access.end);
                        v.push((cursor, r_end, true));
                        match cursor.checked_add(stride) {
                            Some(next) if next > cursor => cursor = next,
                            _ => break,
                        }
                    }
                } else {
                    let end = access.end.max(access.start.saturating_add(1));
                    v.push((access.start, end, access.write));
                }
            }
            v
        } else {
            accesses
                .iter()
                .map(|a| (a.start, a.end.max(a.start.saturating_add(1)), a.write))
                .collect()
        };

        let needs_barrier = expanded.iter().any(|&(start, end, is_write)| {
            self.writes.overlaps(start, end) || (is_write && self.reads.overlaps(start, end))
        });
        if needs_barrier {
            self.reads.clear();
            self.writes.clear();
            self.barriers_emitted += 1;
        }
        for (start, end, is_write) in expanded {
            if is_write {
                self.writes.insert(start, end);
            } else {
                self.reads.insert(start, end);
            }
        }
        needs_barrier
    }
}

/// Granularity hint for Metal 4 timestamp counter sampling.
///
/// Mirrors `MTL4TimestampGranularity` from `Metal/MTL4Counters.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(isize)]
pub enum Metal4TimestampGranularity {
    /// Minimally invasive timestamp (e.g., command encoder boundaries).
    Relaxed = 0,
    /// As precise as possible (may split command encoders).
    Precise = 1,
}

/// Reusable double-buffered Metal 4 command submission context.
pub struct Metal4CommandContext {
    ctx: Arc<MetalContext>,
    queue: Retained<AnyObject>,
    allocators: [Retained<AnyObject>; NUM_SLOTS],
    command_buffers: [Retained<AnyObject>; NUM_SLOTS],
    slot_in_flight: [u64; NUM_SLOTS],
    slot_cursor: usize,
    argument_table: Retained<AnyObject>,
    residency_set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    staging_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    staging_offset: usize,
    wake_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    next_signal_value: AtomicU64,
    last_barriers_emitted: usize,
    last_submitted_value: u64,
}

// SAFETY: Metal 4 command recording objects are accessed exclusively through
// `&mut self` (or atomic signal counter); retained Metal resources are safe
// to send across threads.
unsafe impl Send for Metal4CommandContext {}

impl Metal4CommandContext {
    /// Attempt to create a [`Metal4CommandContext`] on `ctx`.
    ///
    /// Returns `Ok(None)` cleanly if the device does not report Metal 4 support
    /// or the runtime lacks the required `MTL4*` classes/selectors.
    pub fn try_new(ctx: Arc<MetalContext>) -> Result<Option<Self>> {
        if !ctx.supports_metal4() {
            return Ok(None);
        }
        let device = ctx.device();
        if !device.respondsToSelector(sel!(newMTL4CommandQueue))
            || !device.respondsToSelector(sel!(newCommandAllocator))
            || !device.respondsToSelector(sel!(newCommandBuffer))
            || !device.respondsToSelector(sel!(newArgumentTableWithDescriptor:error:))
        {
            return Ok(None);
        }
        let Some(arg_desc_cls) = AnyClass::get(c"MTL4ArgumentTableDescriptor") else {
            return Ok(None);
        };

        let event = device
            .newSharedEvent()
            .ok_or(MetalError::CommandQueueCreation)?;

        let staging_buffer = device
            .newBufferWithLength_options(STAGING_RING_BYTES, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| MetalError::BufferCreation {
                size: STAGING_RING_BYTES,
                reason: "Metal4CommandContext 2 MiB parameter staging ring".to_string(),
            })?;

        struct Metal4Objects {
            queue: Retained<AnyObject>,
            allocators: [Retained<AnyObject>; NUM_SLOTS],
            command_buffers: [Retained<AnyObject>; NUM_SLOTS],
            argument_table: Retained<AnyObject>,
        }
        let objs = objc2::rc::autoreleasepool(|_| -> Result<Option<Metal4Objects>> {
            // SAFETY: Every selector checked above before `msg_send!`.
            unsafe {
                let queue: Option<Retained<AnyObject>> = msg_send![device, newMTL4CommandQueue];
                let Some(queue) = queue else {
                    return Ok(None);
                };
                let alloc0: Option<Retained<AnyObject>> = msg_send![device, newCommandAllocator];
                let alloc1: Option<Retained<AnyObject>> = msg_send![device, newCommandAllocator];
                let (Some(alloc0), Some(alloc1)) = (alloc0, alloc1) else {
                    return Ok(None);
                };
                let cb0: Option<Retained<AnyObject>> = msg_send![device, newCommandBuffer];
                let cb1: Option<Retained<AnyObject>> = msg_send![device, newCommandBuffer];
                let (Some(cb0), Some(cb1)) = (cb0, cb1) else {
                    return Ok(None);
                };
                let desc: Option<Retained<AnyObject>> = msg_send![arg_desc_cls, new];
                let Some(desc) = desc else {
                    return Ok(None);
                };
                let _: () = msg_send![&*desc, setMaxBufferBindCount: MAX_BUFFER_BIND_COUNT];
                let mut error: *mut NSError = std::ptr::null_mut();
                let argument_table: Option<Retained<AnyObject>> = msg_send![
                    device,
                    newArgumentTableWithDescriptor: &*desc,
                    error: &mut error
                ];
                let Some(argument_table) = argument_table else {
                    if !error.is_null() {
                        let msg: Retained<objc2_foundation::NSString> =
                            msg_send![error, localizedDescription];
                        return Err(MetalError::ExecutionFailed(format!(
                            "newArgumentTableWithDescriptor failed: {msg}"
                        )));
                    }
                    return Ok(None);
                };
                Ok(Some(Metal4Objects {
                    queue,
                    allocators: [alloc0, alloc1],
                    command_buffers: [cb0, cb1],
                    argument_table,
                }))
            }
        })?;

        let Some(Metal4Objects {
            queue,
            allocators,
            command_buffers,
            argument_table,
        }) = objs
        else {
            return Ok(None);
        };

        let residency_set = ctx.residency_set();
        if let Some(ref set) = residency_set {
            objc2::rc::autoreleasepool(|_| {
                // SAFETY: selector verified with `respondsToSelector:`.
                unsafe {
                    let has_add: Bool =
                        msg_send![&*queue, respondsToSelector: sel!(addResidencySet:)];
                    if has_add.as_bool() {
                        let _: () = msg_send![&*queue, addResidencySet: &**set];
                    }
                }
            });
        }

        // Optional `mtl4_wake_noop` residency-priming pipeline.
        let wake_pso = ctx
            .pipeline_cache_mut()
            .get_or_create_pipeline(device, "mtl4_wake_noop", None)
            .ok();

        ctx.register_resident_buffer(&staging_buffer);
        ctx.flush_residency();

        Ok(Some(Self {
            ctx,
            queue,
            allocators,
            command_buffers,
            slot_in_flight: [0; NUM_SLOTS],
            slot_cursor: 0,
            argument_table,
            residency_set,
            staging_buffer,
            staging_offset: 0,
            wake_pso,
            event,
            next_signal_value: AtomicU64::new(1),
            last_barriers_emitted: 0,
            last_submitted_value: 0,
        }))
    }

    /// Borrow the owning [`MetalContext`].
    #[inline]
    pub fn context(&self) -> &Arc<MetalContext> {
        &self.ctx
    }

    /// Number of double-buffered command slots (`2`).
    #[inline]
    pub const fn slot_count(&self) -> usize {
        NUM_SLOTS
    }

    /// Currently active double-buffer slot index (`0` or `1`).
    #[inline]
    pub fn active_slot(&self) -> usize {
        self.slot_cursor
    }

    /// Number of intra-encoder dispatch barriers emitted by the most recently
    /// dropped compute encoder.
    #[inline]
    pub fn last_barriers_emitted(&self) -> usize {
        self.last_barriers_emitted
    }

    /// Whether the 1-thread residency-priming pipeline (`mtl4_wake_noop`) loaded.
    #[inline]
    pub fn has_wake_pipeline(&self) -> bool {
        self.wake_pso.is_some()
    }

    /// Submit a 1-thread no-op dispatch (`mtl4_wake_noop`) on the Metal 4 queue
    /// so residency sets remain wired while Metal 3 prefill runs (eliminates
    /// round-1 decode stalls). Returns `Ok(false)` if the kernel is unavailable.
    pub fn prime_residency(&mut self) -> Result<bool> {
        let Some(pso) = self.wake_pso.clone() else {
            return Ok(false);
        };
        self.begin()?;
        let mut enc = self.compute_encoder()?;
        enc.set_pipeline_state(&pso);
        enc.dispatch_threadgroups(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        enc.end_encoding();
        let _ = self.commit()?;
        Ok(true)
    }

    /// Advance to the next double-buffered slot, waiting only if *that* slot is
    /// still executing on the GPU, then reset its allocator and staging half.
    pub fn begin(&mut self) -> Result<()> {
        let slot = self.slot_cursor;
        let pending = self.slot_in_flight[slot];
        if pending != 0 {
            let timeout = self.ctx.gpu_wait_timeout();
            self.wait_for_value(pending, timeout)?;
            self.slot_in_flight[slot] = 0;
        }
        self.ctx.flush_residency();
        self.staging_offset = slot * STAGING_SLOT_BYTES;
        self.last_barriers_emitted = 0;
        let alloc = &self.allocators[slot];
        let cb = &self.command_buffers[slot];
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: slot allocator and command buffer are idle after waiting.
            unsafe {
                let _: () = msg_send![&**alloc, reset];
                let _: () = msg_send![
                    &**cb,
                    beginCommandBufferWithAllocator: &**alloc
                ];
                if let Some(ref set) = self.residency_set {
                    let has_use: Bool =
                        msg_send![&**cb, respondsToSelector: sel!(useResidencySet:)];
                    if has_use.as_bool() {
                        let _: () = msg_send![&**cb, useResidencySet: &**set];
                    }
                }
            }
        });
        Ok(())
    }

    /// Create a Metal 4 compute command encoder on the active command buffer
    /// with automatic intra-encoder [`ByteRangeSet`] RAW/WAR/WAW tracking.
    pub fn compute_encoder(&mut self) -> Result<Metal4ComputeEncoder<'_>> {
        let slot = self.slot_cursor;
        let cb = &self.command_buffers[slot];
        let raw = objc2::rc::autoreleasepool(|_| -> Result<Retained<AnyObject>> {
            // SAFETY: `cb` is actively recording between `begin()` and `end()`.
            unsafe {
                let enc: Option<Retained<AnyObject>> = msg_send![&**cb, computeCommandEncoder];
                let enc = enc.ok_or(MetalError::EncoderCreation)?;
                let has_table: Bool = msg_send![&*enc, respondsToSelector: sel!(setArgumentTable:)];
                if has_table.as_bool() {
                    let _: () = msg_send![&*enc, setArgumentTable: &*self.argument_table];
                }
                let has_q_barrier: Bool = msg_send![
                    &*enc,
                    respondsToSelector: sel!(barrierAfterQueueStages:beforeStages:visibilityOptions:)
                ];
                if has_q_barrier.as_bool() {
                    let _: () = msg_send![
                        &*enc,
                        barrierAfterQueueStages: MTL_STAGE_DISPATCH | MTL_STAGE_BLIT | MTL_STAGE_RESOURCE_STATE,
                        beforeStages: MTL_STAGE_DISPATCH,
                        visibilityOptions: MTL4_VISIBILITY_OPTION_DEVICE
                    ];
                }
                Ok(enc)
            }
        })?;
        let staging_limit = (slot + 1) * STAGING_SLOT_BYTES;
        Ok(Metal4ComputeEncoder {
            encoder: raw,
            argument_table: &self.argument_table,
            staging_buffer: &self.staging_buffer,
            staging_offset: &mut self.staging_offset,
            staging_limit,
            hazards: HazardTracker::new(),
            pending_accesses: Vec::new(),
            barriers_out: &mut self.last_barriers_emitted,
            ended: false,
        })
    }

    /// Write a GPU timestamp into `heap` at `slot` on the active command buffer.
    pub fn write_timestamp_into_heap(&self, heap: &Metal4CounterHeap, slot: usize) -> Result<()> {
        if slot >= heap.capacity() {
            return Err(MetalError::InvalidConfig(format!(
                "timestamp slot {slot} out of bounds for heap capacity {}",
                heap.capacity()
            )));
        }
        let cb = &self.command_buffers[self.slot_cursor];
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: verifies selector before calling `writeTimestampIntoHeap:atIndex:`.
            unsafe {
                let has_sel: Bool =
                    msg_send![&**cb, respondsToSelector: sel!(writeTimestampIntoHeap:atIndex:)];
                if !has_sel.as_bool() {
                    return Err(MetalError::ExecutionFailed(
                        "MTL4CommandBuffer does not respond to writeTimestampIntoHeap:atIndex:"
                            .to_string(),
                    ));
                }
                let _: () = msg_send![
                    &**cb,
                    writeTimestampIntoHeap: heap.as_objc_object(),
                    atIndex: slot
                ];
                Ok(())
            }
        })
    }

    /// End recording, submit the active command buffer to the `MTL4CommandQueue`,
    /// signal the internal `MTLSharedEvent`, and flip to the alternate slot.
    pub fn commit(&mut self) -> Result<u64> {
        let slot = self.slot_cursor;
        let cb = &self.command_buffers[slot];
        let signal_val = self.next_signal_value.fetch_add(1, Ordering::Relaxed);
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: `cb` is ended before committing `[cb_ptr]` and signaling `event`.
            unsafe {
                let _: () = msg_send![&**cb, endCommandBuffer];
                let cb_ptr: *const AnyObject = &**cb;
                let _: () = msg_send![&*self.queue, commit: &cb_ptr, count: 1usize];
                let ev_obj: &ProtocolObject<dyn MTLSharedEvent> = &self.event;
                let _: () = msg_send![&*self.queue, signalEvent: ev_obj, value: signal_val];
            }
        });
        self.slot_in_flight[slot] = signal_val;
        self.last_submitted_value = signal_val;
        self.slot_cursor = (slot + 1) % NUM_SLOTS;
        Ok(signal_val)
    }

    /// End recording, commit, and wait until the GPU completes execution.
    pub fn commit_and_wait(&mut self) -> Result<()> {
        let slot = self.slot_cursor;
        let value = self.commit()?;
        let timeout = self.ctx.gpu_wait_timeout();
        let res = self.wait_for_value(value, timeout);
        if res.is_ok() {
            self.slot_in_flight[slot] = 0;
        }
        res
    }

    /// Wait until the internal `MTLSharedEvent` reaches at least `value` or
    /// `timeout` expires.
    ///
    /// Uses a short 20 ms `yield_now()` poll first (avoiding ~75 us Mach
    /// wakeup jitter on fast decode ticks), then switches to the blocking
    /// `MTLSharedEvent::waitUntilSignaledValue:timeoutMS:` selector so long
    /// prefills do not burn a CPU core. Records a sticky fault on
    /// [`MetalContext`] if `timeout` expires.
    pub fn wait_for_value(&self, value: u64, timeout: Duration) -> Result<()> {
        if self.event.signaledValue() >= value {
            return Ok(());
        }
        let start = Instant::now();
        let deadline = start + timeout;
        let poll_until = start + timeout.min(YIELD_POLL_WINDOW);

        while Instant::now() < poll_until {
            if self.event.signaledValue() >= value {
                return Ok(());
            }
            std::thread::yield_now();
        }
        if self.event.signaledValue() >= value {
            return Ok(());
        }

        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            let err = MetalError::GpuTimeout {
                operation_id: value,
                timeout,
            };
            self.ctx.record_gpu_error(err.to_string());
            return Err(err);
        }

        let ev: &ProtocolObject<dyn MTLSharedEvent> = &self.event;
        // SAFETY: `MTLSharedEvent` supports `waitUntilSignaledValue:timeoutMS:`
        // on macOS 12+; guarded by `respondsToSelector:` for safety.
        let has_blocking_wait: bool =
            unsafe { msg_send![ev, respondsToSelector: sel!(waitUntilSignaledValue:timeoutMS:)] };
        if has_blocking_wait {
            let timeout_ms = remaining.as_millis().clamp(1, u64::MAX as u128) as u64;
            let reached: Bool =
                unsafe { msg_send![ev, waitUntilSignaledValue: value, timeoutMS: timeout_ms] };
            if reached.as_bool() || self.event.signaledValue() >= value {
                return Ok(());
            }
            let err = MetalError::GpuTimeout {
                operation_id: value,
                timeout,
            };
            self.ctx.record_gpu_error(err.to_string());
            return Err(err);
        }

        // Rare fallback if selector missing: low-CPU sleep poll.
        loop {
            if self.event.signaledValue() >= value {
                return Ok(());
            }
            if Instant::now() >= deadline {
                let err = MetalError::GpuTimeout {
                    operation_id: value,
                    timeout,
                };
                self.ctx.record_gpu_error(err.to_string());
                return Err(err);
            }
            std::thread::sleep(Duration::from_micros(250));
        }
    }
}

impl Drop for Metal4CommandContext {
    fn drop(&mut self) {
        for &val in &self.slot_in_flight {
            if val != 0 {
                let _ = self.wait_for_value(val, Duration::from_secs(5));
            }
        }
        self.ctx.unregister_resident_buffer(&self.staging_buffer);
        if let Some(ref set) = self.residency_set {
            objc2::rc::autoreleasepool(|_| {
                // SAFETY: selector verified before removing residency set.
                unsafe {
                    let has_rem: Bool =
                        msg_send![&*self.queue, respondsToSelector: sel!(removeResidencySet:)];
                    if has_rem.as_bool() {
                        let _: () = msg_send![&*self.queue, removeResidencySet: &**set];
                    }
                }
            });
        }
    }
}

/// Active Metal 4 compute command encoder with automatic intra-encoder
/// [`ByteRangeSet`] RAW/WAR/WAW hazard tracking.
pub struct Metal4ComputeEncoder<'a> {
    encoder: Retained<AnyObject>,
    argument_table: &'a AnyObject,
    staging_buffer: &'a ProtocolObject<dyn MTLBuffer>,
    staging_offset: &'a mut usize,
    staging_limit: usize,
    hazards: HazardTracker,
    pending_accesses: Vec<BufferAccess>,
    barriers_out: &'a mut usize,
    ended: bool,
}

impl Metal4ComputeEncoder<'_> {
    /// Set the active compute pipeline state.
    pub fn set_pipeline_state(&self, pipeline: &ProtocolObject<dyn MTLComputePipelineState>) {
        // SAFETY: `encoder` is live and `pipeline` is a valid compute PSO.
        unsafe {
            let _: () = msg_send![&*self.encoder, setComputePipelineState: pipeline];
        }
    }

    /// Bind a Metal buffer slice at `index` by GPU virtual address without
    /// registering a hazard range.
    pub fn set_buffer(
        &self,
        buffer: &ProtocolObject<dyn MTLBuffer>,
        offset: usize,
        index: usize,
    ) -> Result<()> {
        if index >= MAX_BUFFER_BIND_COUNT {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4 buffer binding index {index} >= max {MAX_BUFFER_BIND_COUNT}"
            )));
        }
        if offset > buffer.length() {
            return Err(MetalError::BufferSizeMismatch {
                expected: offset,
                actual: buffer.length(),
            });
        }
        let addr = buffer.gpuAddress().wrapping_add(offset as u64);
        // SAFETY: `addr` lies within `buffer` and `index < MAX_BUFFER_BIND_COUNT`.
        unsafe {
            let _: () = msg_send![self.argument_table, setAddress: addr, atIndex: index];
        }
        Ok(())
    }

    /// Bind a buffer slice at `index` AND record its `[offset, offset + len)`
    /// read/write access for automatic RAW/WAR/WAW barrier emission on the next
    /// dispatch.
    pub fn set_buffer_tracked(
        &mut self,
        buffer: &ProtocolObject<dyn MTLBuffer>,
        offset: usize,
        len: usize,
        index: usize,
        write: bool,
    ) -> Result<()> {
        self.set_buffer(buffer, offset, index)?;
        let access = if write {
            BufferAccess::write_buffer(buffer, offset, len)
        } else {
            BufferAccess::read_buffer(buffer, offset, len)
        };
        self.pending_accesses.push(access);
        Ok(())
    }

    /// Explicitly check and record buffer accesses, emitting a dispatch barrier
    /// only if a RAW/WAR/WAW overlap exists. Returns `true` if a barrier ran.
    pub fn record_accesses(&mut self, accesses: &[BufferAccess]) -> bool {
        if self.hazards.record(accesses) {
            self.emit_raw_barrier();
            true
        } else {
            false
        }
    }

    /// Scope strided row writes `(row_bytes, stride)` for partial-row hazard
    /// tracking (mirrors `uzu`'s `with_write_rows`).
    pub fn with_write_rows<R>(
        &mut self,
        rows: Option<(u64, u64)>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.hazards.set_write_rows(rows);
        let res = f(self);
        self.hazards.set_write_rows(None);
        res
    }

    /// Total intra-encoder barriers emitted so far on this encoder.
    #[inline]
    #[must_use]
    pub fn barriers_emitted(&self) -> usize {
        self.hazards.barriers_emitted()
    }

    /// Copy small parameter bytes into the active slot's 1 MiB staging half
    /// (`16 B`-aligned) and bind its GPU address at `index`.
    pub fn set_bytes(&mut self, bytes: &[u8], index: usize) -> Result<()> {
        if index >= MAX_BUFFER_BIND_COUNT {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4 buffer binding index {index} >= max {MAX_BUFFER_BIND_COUNT}"
            )));
        }
        let aligned_len = bytes.len().max(1).next_multiple_of(STAGING_ALIGN);
        if *self.staging_offset + aligned_len > self.staging_limit {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4 staging ring slot exhausted (requested {aligned_len} B, remaining {} B)",
                self.staging_limit.saturating_sub(*self.staging_offset)
            )));
        }
        let slot_offset = *self.staging_offset;
        *self.staging_offset += aligned_len;

        let base_ptr: NonNull<std::ffi::c_void> = self.staging_buffer.contents();
        // SAFETY: `staging_buffer` is `StorageModeShared`, `slot_offset + bytes.len() <= STAGING_RING_BYTES`,
        // and double-buffered slot waits guarantee the GPU has finished reading this slot.
        unsafe {
            let dst = base_ptr.as_ptr().cast::<u8>().add(slot_offset);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            let addr = self.staging_buffer.gpuAddress() + slot_offset as u64;
            let _: () = msg_send![self.argument_table, setAddress: addr, atIndex: index];
        }
        Ok(())
    }

    fn emit_raw_barrier(&self) {
        // SAFETY: matches `MTL4CommandEncoder::barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:`.
        unsafe {
            let _: () = msg_send![
                &*self.encoder,
                barrierAfterEncoderStages: MTL_STAGE_DISPATCH,
                beforeEncoderStages: MTL_STAGE_DISPATCH,
                visibilityOptions: MTL4_VISIBILITY_OPTION_DEVICE
            ];
        }
    }

    /// Encode an unconditional compute-to-compute device-visible dispatch
    /// barrier and clear tracked RAW/WAR/WAW ranges.
    pub fn dispatch_barrier(&mut self) {
        self.emit_raw_barrier();
        self.hazards.clear_ranges();
    }

    /// Dispatch compute threadgroups, automatically emitting a barrier first if
    /// any pending tracked accesses overlap earlier dispatches.
    pub fn dispatch_threadgroups(&mut self, grid: MTLSize, threads_per_threadgroup: MTLSize) {
        if !self.pending_accesses.is_empty() {
            let pending = std::mem::take(&mut self.pending_accesses);
            if self.hazards.record(&pending) {
                self.emit_raw_barrier();
            }
        }
        // SAFETY: matches `MTL4ComputeCommandEncoder::dispatchThreadgroups:threadsPerThreadgroup:`.
        unsafe {
            let _: () = msg_send![
                &*self.encoder,
                dispatchThreadgroups: grid,
                threadsPerThreadgroup: threads_per_threadgroup
            ];
        }
    }

    /// Record a GPU timestamp into `heap` at `slot`.
    pub fn write_timestamp(
        &self,
        granularity: Metal4TimestampGranularity,
        heap: &Metal4CounterHeap,
        slot: usize,
    ) -> Result<()> {
        if slot >= heap.capacity() {
            return Err(MetalError::InvalidConfig(format!(
                "timestamp slot {slot} out of bounds for heap capacity {}",
                heap.capacity()
            )));
        }
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: verifies selector before invoking `writeTimestampWithGranularity:intoHeap:atIndex:`.
            unsafe {
                let has_sel: Bool = msg_send![
                    &*self.encoder,
                    respondsToSelector: sel!(writeTimestampWithGranularity:intoHeap:atIndex:)
                ];
                if !has_sel.as_bool() {
                    return Err(MetalError::ExecutionFailed(
                        "MTL4ComputeCommandEncoder does not respond to writeTimestampWithGranularity:intoHeap:atIndex:"
                            .to_string(),
                    ));
                }
                let _: () = msg_send![
                    &*self.encoder,
                    writeTimestampWithGranularity: granularity as isize,
                    intoHeap: heap.as_objc_object(),
                    atIndex: slot
                ];
                Ok(())
            }
        })
    }

    fn finish(&mut self) {
        if !self.ended {
            self.ended = true;
            *self.barriers_out = self.hazards.barriers_emitted();
            // SAFETY: producer barrier before queue stages when supported, then `endEncoding`.
            unsafe {
                let has_q_barrier: Bool = msg_send![
                    &*self.encoder,
                    respondsToSelector: sel!(barrierAfterStages:beforeQueueStages:visibilityOptions:)
                ];
                if has_q_barrier.as_bool() {
                    let _: () = msg_send![
                        &*self.encoder,
                        barrierAfterStages: MTL_STAGE_DISPATCH,
                        beforeQueueStages: MTL_STAGE_DISPATCH | MTL_STAGE_BLIT | MTL_STAGE_RESOURCE_STATE,
                        visibilityOptions: MTL4_VISIBILITY_OPTION_DEVICE
                    ];
                }
                let _: () = msg_send![&*self.encoder, endEncoding];
            }
        }
    }

    /// End encoding on this compute encoder.
    pub fn end_encoding(mut self) {
        self.finish();
    }
}

impl Drop for Metal4ComputeEncoder<'_> {
    fn drop(&mut self) {
        self.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_range_set_coalesces_splits_and_detects_overlaps() {
        let mut s = ByteRangeSet::new();
        assert!(s.is_empty());
        assert!(!s.overlaps(0, 100));

        s.insert(10, 20);
        s.insert(20, 30); // adjacent -> merges into [10, 30)
        assert_eq!(s.len(), 1);
        assert_eq!(s.first(), Some((10, 30)));
        assert!(s.overlaps(5, 11));
        assert!(s.overlaps(29, 40));
        assert!(!s.overlaps(0, 10));
        assert!(!s.overlaps(30, 50));

        s.remove(15, 25); // splits into [10, 15) and [25, 30)
        assert_eq!(s.len(), 2);
        assert!(!s.overlaps(15, 25));
        assert!(s.overlaps(14, 16));
        assert!(s.overlaps(24, 26));
    }

    #[test]
    fn hazard_tracker_catches_raw_war_waw_and_skips_disjoint() {
        let mut t = HazardTracker::new();
        // Dispatch 1 writes [0, 64), reads [100, 164).
        assert!(!t.record(&[
            BufferAccess {
                start: 0,
                end: 64,
                write: true
            },
            BufferAccess {
                start: 100,
                end: 164,
                write: false
            },
        ]));
        // Dispatch 2 reads [100, 164) and writes [200, 264) -> RAR + disjoint: NO barrier.
        assert!(!t.record(&[
            BufferAccess {
                start: 100,
                end: 164,
                write: false
            },
            BufferAccess {
                start: 200,
                end: 264,
                write: true
            },
        ]));
        // Dispatch 3 reads [32, 48) -> RAW overlap with [0, 64): BARRIER.
        assert!(t.record(&[BufferAccess {
            start: 32,
            end: 48,
            write: false
        },]));
        // Dispatch 4 writes [32, 48) -> WAR overlap with Dispatch 3 read: BARRIER.
        assert!(t.record(&[BufferAccess {
            start: 32,
            end: 48,
            write: true
        },]));
        // Dispatch 5 writes [40, 80) -> WAW overlap with Dispatch 4 write: BARRIER.
        assert!(t.record(&[BufferAccess {
            start: 40,
            end: 80,
            write: true
        },]));
        assert_eq!(t.barriers_emitted(), 3);
    }

    #[test]
    fn hazard_tracker_row_stride_avoids_false_positive_on_disjoint_rows() {
        let mut t = HazardTracker::new();
        t.set_write_rows(Some((16, 64)));
        assert!(!t.record(&[BufferAccess {
            start: 0,
            end: 128,
            write: true
        }]));
        // Reading gap bytes [16, 64) does not overlap written rows [0, 16) or [64, 80).
        assert!(!t.record(&[BufferAccess {
            start: 16,
            end: 64,
            write: false
        }]));
        // Reading [64, 72) overlaps second written row -> barrier.
        assert!(t.record(&[BufferAccess {
            start: 64,
            end: 72,
            write: false
        }]));
    }

    #[test]
    fn mtl_stage_constants_match_metal_sdk_header() {
        assert_eq!(MTL_STAGE_RESOURCE_STATE, 1 << 26);
        assert_eq!(MTL_STAGE_DISPATCH, 1 << 27);
        assert_eq!(MTL_STAGE_BLIT, 1 << 28);
        assert_eq!(MTL4_VISIBILITY_OPTION_DEVICE, 1 << 0);
    }
}
