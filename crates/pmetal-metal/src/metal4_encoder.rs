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
//! - GPU progress sentinel marks ([`Metal4Sentinel`]) bracketing every checked
//!   command buffer to detect silent skips (`MetalError::SubmissionSkipped`) and
//!   partial faults (`MetalError::PartialExecution` + sticky `gpu_error`).
//! - Passive-wait SoC power discipline: bounded `yield_now()` poll
//!   (`<= 250 us`, configurable via `PMETAL_METAL_SPIN_US`, default `200`,
//!   `0` = immediate blocking `waitUntilSignaledValue:timeoutMS:`).
//! - Automatic intra-encoder [`ByteRangeSet`] RAW/WAR/WAW hazard tracking.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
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
pub use crate::hazard_tracker::{BufferAccess, ByteRangeSet, HazardTracker};
pub use crate::metal4_compute_encoder::Metal4ComputeEncoder;
use crate::metal4_sentinel::{Metal4Sentinel, SubmissionOutcome};
use crate::timeline::counter_heap::Metal4CounterHeap;

/// `MTLStageResourceState` bitmask from `Metal/MTLCommandEncoder.h`.
pub const MTL_STAGE_RESOURCE_STATE: usize = 1 << 26;
/// `MTLStageDispatch` bitmask from `Metal/MTLCommandEncoder.h`.
pub const MTL_STAGE_DISPATCH: usize = 1 << 27;
/// `MTLStageBlit` bitmask from `Metal/MTLCommandEncoder.h`.
pub const MTL_STAGE_BLIT: usize = 1 << 28;
/// `MTL4VisibilityOptionDevice` bitmask from `Metal/MTL4CommandEncoder.h`.
pub const MTL4_VISIBILITY_OPTION_DEVICE: usize = 1 << 0;

/// Total capacity of the shared parameter staging ring buffer (2 MiB).
pub const STAGING_RING_BYTES: usize = 2 * 1024 * 1024;
/// Per-slot staging ring slice capacity (1 MiB).
pub const STAGING_SLOT_BYTES: usize = STAGING_RING_BYTES / 2;
/// Slot alignment for staged parameter structs (16 B).
pub const STAGING_ALIGN: usize = 16;
/// Maximum buffer-binding slots configured on the `MTL4ArgumentTable`.
pub const MAX_BUFFER_BIND_COUNT: usize = 31;

/// Environment variable tuning the pre-sleep yield-poll window in microseconds.
pub const SPIN_US_ENV: &str = "PMETAL_METAL_SPIN_US";
/// Default pre-sleep yield-poll window (`200 us`).
pub const DEFAULT_SPIN_US: u64 = 200;
/// Hard upper bound for the pre-sleep yield-poll window (`250 us`) so CPU
/// polling never steals SoC power budget from the GPU.
pub const MAX_SPIN_US: u64 = 250;

/// Number of double-buffered Metal 4 command slots.
const NUM_SLOTS: usize = 2;

/// Parse a `PMETAL_METAL_SPIN_US` value into a bounded [`Duration`] (`<= 250 us`).
/// `Some("0")` disables polling for immediate blocking `waitUntilSignaledValue`.
#[must_use]
pub fn parse_spin_window_us(raw: Option<&str>) -> Duration {
    let us = match raw.map(str::trim) {
        Some(s) if !s.is_empty() => s.parse::<u64>().unwrap_or(DEFAULT_SPIN_US),
        _ => DEFAULT_SPIN_US,
    };
    Duration::from_micros(us.min(MAX_SPIN_US))
}

/// Resolved process-wide yield-poll window (`<= 250 us`).
#[must_use]
pub fn yield_poll_window() -> Duration {
    static WINDOW: OnceLock<Duration> = OnceLock::new();
    *WINDOW.get_or_init(|| {
        let raw = std::env::var(SPIN_US_ENV).ok();
        parse_spin_window_us(raw.as_deref())
    })
}

/// Granularity hint for Metal 4 timestamp counter sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(isize)]
pub enum Metal4TimestampGranularity {
    /// Minimally invasive timestamp (e.g., command encoder boundaries).
    Relaxed = 0,
    /// As precise as possible (may split command encoders).
    Precise = 1,
}

/// Reusable double-buffered Metal 4 command submission context with GPU
/// sentinel skip/fault detection.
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
    sentinel: Metal4Sentinel,
    next_signal_value: AtomicU64,
    last_barriers_emitted: usize,
    last_submitted_value: u64,
    last_outcome: SubmissionOutcome,
}

// SAFETY: Metal 4 command recording objects are accessed exclusively through
// `&mut self` (or atomic counters); retained Metal resources are `Send`.
unsafe impl Send for Metal4CommandContext {}

impl Metal4CommandContext {
    /// Attempt to create a [`Metal4CommandContext`] on `ctx`.
    ///
    /// Returns `Ok(None)` cleanly if the device does not report Metal 4 support
    /// or lacks required runtime `MTL4*` classes/selectors.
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
            // SAFETY: Every selector verified above before `msg_send!`.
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

        let sentinel = Metal4Sentinel::try_new(Arc::clone(&ctx))?;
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
            sentinel,
            next_signal_value: AtomicU64::new(1),
            last_barriers_emitted: 0,
            last_submitted_value: 0,
            last_outcome: SubmissionOutcome::Completed,
        }))
    }

    /// Borrow the owning [`MetalContext`].
    #[inline]
    pub fn context(&self) -> &Arc<MetalContext> {
        &self.ctx
    }

    /// Borrow the attached [`Metal4Sentinel`].
    #[inline]
    pub fn sentinel(&self) -> &Metal4Sentinel {
        &self.sentinel
    }

    /// Fault-injection hook forwarding to [`Metal4Sentinel::inject_drop_slot`].
    pub fn inject_drop_slot(&self, slot: usize, partial: bool) -> bool {
        self.sentinel.inject_drop_slot(slot, partial)
    }

    /// Outcome of the most recent waited submission.
    #[inline]
    pub fn last_outcome(&self) -> SubmissionOutcome {
        self.last_outcome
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

    /// Number of intra-encoder dispatch barriers emitted by the last encoder.
    #[inline]
    pub fn last_barriers_emitted(&self) -> usize {
        self.last_barriers_emitted
    }

    /// Whether `mtl4_wake_noop` loaded for residency priming.
    #[inline]
    pub fn has_wake_pipeline(&self) -> bool {
        self.wake_pso.is_some()
    }

    /// Submit a 1-thread no-op dispatch to keep residency sets wired.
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

    /// Advance to the next double-buffered slot, waiting if it is still in
    /// flight, verifying and clearing its sentinel marks, then resetting its
    /// allocator and staging half.
    pub fn begin(&mut self) -> Result<()> {
        let slot = self.slot_cursor;
        let pending = self.slot_in_flight[slot];
        if pending != 0 {
            let timeout = self.ctx.gpu_wait_timeout();
            self.wait_for_value(pending, timeout)?;
            self.slot_in_flight[slot] = 0;
            let outcome = self.sentinel.inspect_slot(slot, pending);
            self.last_outcome = outcome;
            self.sentinel
                .finish_slot(&self.ctx, slot, pending, outcome)?;
        }
        self.sentinel.arm_slot(slot);
        self.ctx.flush_residency();
        self.staging_offset = slot * STAGING_SLOT_BYTES;
        self.last_barriers_emitted = 0;
        let alloc = &self.allocators[slot];
        let cb = &self.command_buffers[slot];
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: slot allocator and command buffer are idle after waiting.
            unsafe {
                let _: () = msg_send![&**alloc, reset];
                let _: () = msg_send![&**cb, beginCommandBufferWithAllocator: &**alloc];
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

    /// Create a Metal 4 compute command encoder bracketed by GPU sentinel marks
    /// and automatic intra-encoder RAW/WAR/WAW hazard tracking.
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
                        beforeStages: MTL_STAGE_DISPATCH | MTL_STAGE_BLIT,
                        visibilityOptions: MTL4_VISIBILITY_OPTION_DEVICE
                    ];
                }
                Ok(enc)
            }
        })?;
        self.sentinel.encode_start_mark(&raw, slot);
        let staging_limit = (slot + 1) * STAGING_SLOT_BYTES;
        Ok(Metal4ComputeEncoder {
            encoder: raw,
            argument_table: &self.argument_table,
            staging_buffer: &self.staging_buffer,
            staging_offset: &mut self.staging_offset,
            staging_limit,
            sentinel: &self.sentinel,
            slot,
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
            // SAFETY: verifies selector before invoking `writeTimestampIntoHeap:atIndex:`.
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

    /// End recording, submit the active command buffer (unless fault injection
    /// drops it), signal the internal `MTLSharedEvent`, and flip slots.
    pub fn commit(&mut self) -> Result<u64> {
        let slot = self.slot_cursor;
        let cb = &self.command_buffers[slot];
        let signal_val = self.next_signal_value.fetch_add(1, Ordering::Relaxed);
        self.sentinel.record_submission(slot, signal_val);
        let drop_commit = self.sentinel.should_drop_commit(slot);
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: `cb` is ended before committing `[cb_ptr]` and signaling `event`.
            unsafe {
                let _: () = msg_send![&**cb, endCommandBuffer];
                if !drop_commit {
                    let cb_ptr: *const AnyObject = &**cb;
                    let _: () = msg_send![&*self.queue, commit: &cb_ptr, count: 1usize];
                }
                let ev_obj: &ProtocolObject<dyn MTLSharedEvent> = &self.event;
                let _: () = msg_send![&*self.queue, signalEvent: ev_obj, value: signal_val];
            }
        });
        self.slot_in_flight[slot] = signal_val;
        self.last_submitted_value = signal_val;
        self.slot_cursor = (slot + 1) % NUM_SLOTS;
        Ok(signal_val)
    }

    /// End recording, commit, wait for completion, and verify sentinel marks.
    ///
    /// Returns [`MetalError::SubmissionSkipped`] when no GPU work ran and
    /// [`MetalError::PartialExecution`] (latching sticky `gpu_error`) when only
    /// part of the submission ran.
    pub fn commit_and_wait(&mut self) -> Result<()> {
        let slot = self.slot_cursor;
        let value = self.commit()?;
        let timeout = self.ctx.gpu_wait_timeout();
        self.wait_for_value(value, timeout)?;
        self.slot_in_flight[slot] = 0;
        let outcome = self.sentinel.inspect_slot(slot, value);
        self.last_outcome = outcome;
        self.sentinel.finish_slot(&self.ctx, slot, value, outcome)
    }

    /// Wait until the internal `MTLSharedEvent` reaches at least `value` or
    /// `timeout` expires, using at most [`MAX_SPIN_US`] (`250 us`) of
    /// `yield_now()` polling before blocking via `waitUntilSignaledValue:timeoutMS:`.
    pub fn wait_for_value(&self, value: u64, timeout: Duration) -> Result<()> {
        if self.event.signaledValue() >= value {
            return Ok(());
        }
        let start = Instant::now();
        let deadline = start + timeout;
        let spin_window = yield_poll_window();
        if !spin_window.is_zero() {
            let poll_until = start + timeout.min(spin_window);
            while Instant::now() < poll_until {
                if self.event.signaledValue() >= value {
                    return Ok(());
                }
                std::thread::yield_now();
            }
            if self.event.signaledValue() >= value {
                return Ok(());
            }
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
        // SAFETY: guarded by `respondsToSelector:` for OS compatibility.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_window_is_bounded_and_zero_disables_polling() {
        assert_eq!(parse_spin_window_us(None), Duration::from_micros(200));
        assert_eq!(parse_spin_window_us(Some("")), Duration::from_micros(200));
        assert_eq!(parse_spin_window_us(Some("0")), Duration::ZERO);
        assert_eq!(
            parse_spin_window_us(Some("120")),
            Duration::from_micros(120)
        );
        assert_eq!(
            parse_spin_window_us(Some("20000")),
            Duration::from_micros(MAX_SPIN_US)
        );
        const { assert!(MAX_SPIN_US <= 250) };
    }

    #[test]
    fn mtl_stage_constants_match_metal_sdk_header() {
        assert_eq!(MTL_STAGE_RESOURCE_STATE, 1 << 26);
        assert_eq!(MTL_STAGE_DISPATCH, 1 << 27);
        assert_eq!(MTL_STAGE_BLIT, 1 << 28);
        assert_eq!(MTL4_VISIBILITY_OPTION_DEVICE, 1 << 0);
    }

    #[test]
    fn metal4_context_sentinel_fault_injection_when_supported() {
        let ctx = MetalContext::global().expect("MetalContext");
        ctx.clear_gpu_error();
        let Some(mut m4) = Metal4CommandContext::try_new(Arc::clone(&ctx)).expect("try_new") else {
            return;
        };
        assert!(m4.prime_residency().is_ok());

        // Normal submission completes with both marks written.
        m4.begin().expect("begin ok");
        let enc = m4.compute_encoder().expect("enc ok");
        enc.end_encoding();
        m4.commit_and_wait().expect("commit_and_wait ok");
        assert_eq!(m4.last_outcome(), SubmissionOutcome::Completed);

        // Simulated skipped submission returns SubmissionSkipped without latching error.
        let slot = m4.active_slot();
        m4.begin().expect("begin skip");
        assert!(m4.inject_drop_slot(slot, false));
        let enc = m4.compute_encoder().expect("enc skip");
        enc.end_encoding();
        let err = m4.commit_and_wait().expect_err("skipped error");
        assert!(matches!(err, MetalError::SubmissionSkipped { .. }));
        assert_eq!(m4.last_outcome(), SubmissionOutcome::SkippedNotStarted);
        assert!(!ctx.has_gpu_error());

        // Simulated partial execution returns PartialExecution and latches sticky error.
        let slot = m4.active_slot();
        m4.begin().expect("begin partial");
        assert!(m4.inject_drop_slot(slot, true));
        let enc = m4.compute_encoder().expect("enc partial");
        enc.end_encoding();
        let err = m4.commit_and_wait().expect_err("partial error");
        assert!(matches!(err, MetalError::PartialExecution { .. }));
        assert_eq!(m4.last_outcome(), SubmissionOutcome::PartialFault);
        assert!(ctx.has_gpu_error());
        ctx.clear_gpu_error();
    }
}
