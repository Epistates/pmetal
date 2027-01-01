#![allow(unsafe_code)]

//! Metal 4 silent-skip GPU progress sentinel marks.
//!
//! A Metal 4 command queue can signal its `MTLSharedEvent` even when a
//! submitted command buffer never ran or terminated partway through. To keep
//! stale output buffers from being mistaken for fresh results, every checked
//! command buffer is bracketed with GPU `fillBuffer` (`value = 1`) marks and
//! device-visible stage barriers (`MTLStageDispatch | MTLStageBlit` <->
//! `MTLStageBlit`, `MTL4VisibilityOptionDevice`) at start and finish:
//!
//! - `offset + 0`: start mark `u32`
//! - `offset + 4`: finish mark `u32`
//!
//! After `wait_for_value`, [`Metal4Sentinel::inspect_slot`] classifies the slot
//! as [`SubmissionOutcome::Completed`], [`SubmissionOutcome::SkippedNotStarted`]
//! (retryable once on the Metal 3 fallback path via
//! [`execute_with_metal3_retry`]), or [`SubmissionOutcome::PartialFault`]
//! (non-retryable; latches a sticky error on [`MetalContext`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::sel;
use objc2_foundation::NSRange;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::context::MetalContext;
use crate::error::{MetalError, Result};
use crate::metal4_encoder::{MTL_STAGE_BLIT, MTL_STAGE_DISPATCH, MTL4_VISIBILITY_OPTION_DEVICE};

/// Number of sentinel slots (two ordinary double-buffered slots + repair slot).
pub const SLOT_COUNT: usize = 3;
/// Slot reserved for background state repairs.
pub const REPAIR_SLOT: usize = 2;
/// Byte stride between adjacent sentinel slots (`+0`: start `u32`, `+4`: finish `u32`).
pub const MARK_STRIDE: usize = 16;
/// Byte value written by `fillBuffer:range:value:` for sentinel marks.
pub const MARK_FILL_VALUE: u8 = 1;
/// Total sentinel buffer capacity in bytes (`SLOT_COUNT * MARK_STRIDE`).
pub const SENTINEL_BUFFER_BYTES: usize = SLOT_COUNT * MARK_STRIDE;

/// Classification of a waited Metal 4 command buffer submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubmissionOutcome {
    /// Both start and finish GPU sentinel marks were observed.
    Completed,
    /// Neither start nor finish mark was written; submission never ran and may
    /// be retried once on the Metal 3 fallback path.
    SkippedNotStarted,
    /// Start mark was written without its matching finish mark (or marks are
    /// otherwise inconsistent); output cannot be trusted and must not be retried.
    PartialFault,
}

/// Pure classification helper for raw `(start_mark, finish_mark)` `u32` words.
///
/// GPU `fillBuffer(..., length = 4, value = 1)` writes `0x0101_0101`; unit tests
/// may also write `1u32`. Any non-zero word counts as marked.
#[inline]
#[must_use]
pub const fn classify_marks(start: u32, finish: u32) -> SubmissionOutcome {
    match (start != 0, finish != 0) {
        (true, true) => SubmissionOutcome::Completed,
        (false, false) => SubmissionOutcome::SkippedNotStarted,
        (true, false) | (false, true) => SubmissionOutcome::PartialFault,
    }
}

/// Retry helper for Metal 4 submissions guarded by [`Metal4Sentinel`].
///
/// Retries **once** on `run_m3_fallback` if and only if `run_m4` returns
/// [`MetalError::SubmissionSkipped`]. [`MetalError::PartialExecution`] and all
/// other errors propagate immediately without retry.
pub fn execute_with_metal3_retry<T>(
    mut run_m4: impl FnMut() -> Result<T>,
    mut run_m3_fallback: impl FnMut() -> Result<T>,
) -> Result<T> {
    match run_m4() {
        Err(MetalError::SubmissionSkipped { .. }) => run_m3_fallback(),
        other => other,
    }
}

/// Shared GPU progress-mark buffer and fault-tracking state for Metal 4 queues.
pub struct Metal4Sentinel {
    ctx: Arc<MetalContext>,
    marks: Retained<ProtocolObject<dyn MTLBuffer>>,
    pending_ev: [u64; SLOT_COUNT],
    fault_mask: u32,
    last_fault_mask: u32,
    /// Test fault-injection hook: `+(slot + 1)` drops the entire commit (skipped);
    /// `-(slot + 1)` omits only the finish mark (partial execution).
    drop_slot: AtomicI32,
}

// SAFETY: `marks` is a shared `MTLBuffer` owned by this sentinel; mutating
// operations require `&mut self`, and fault injection uses `AtomicI32`.
unsafe impl Send for Metal4Sentinel {}

impl Metal4Sentinel {
    /// Allocate and zero a shared [`SENTINEL_BUFFER_BYTES`] progress-mark buffer
    /// registered with `ctx`'s residency set.
    pub fn try_new(ctx: Arc<MetalContext>) -> Result<Self> {
        let marks = ctx
            .device()
            .newBufferWithLength_options(
                SENTINEL_BUFFER_BYTES,
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or_else(|| MetalError::BufferCreation {
                size: SENTINEL_BUFFER_BYTES,
                reason: "Metal4Sentinel progress-mark buffer allocation failed".to_string(),
            })?;
        // SAFETY: newly allocated `StorageModeShared` buffer is exclusively owned.
        unsafe {
            std::ptr::write_bytes(
                marks.contents().as_ptr().cast::<u8>(),
                0,
                SENTINEL_BUFFER_BYTES,
            );
        }
        ctx.register_resident_buffer(&marks);
        Ok(Self {
            ctx,
            marks,
            pending_ev: [0; SLOT_COUNT],
            fault_mask: 0,
            last_fault_mask: 0,
            drop_slot: AtomicI32::new(0),
        })
    }

    /// Underlying shared `MTLBuffer` holding sentinel marks.
    #[inline]
    pub fn buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.marks
    }

    /// Bitmask of slots with unacknowledged faults.
    #[inline]
    #[must_use]
    pub fn fault_mask(&self) -> u32 {
        self.fault_mask
    }

    /// Bitmask of slots involved in the most recent fault.
    #[inline]
    #[must_use]
    pub fn last_fault_mask(&self) -> u32 {
        self.last_fault_mask
    }

    /// Clear recorded fault bits after reporting.
    #[inline]
    pub fn take_fault_mask(&mut self) -> u32 {
        let mask = self.fault_mask;
        self.fault_mask = 0;
        mask
    }

    /// Fault-injection hook for tests: simulate dropping the next submission on
    /// `slot` (`partial = false` => [`SubmissionOutcome::SkippedNotStarted`]) or
    /// omitting only its finish mark (`partial = true` =>
    /// [`SubmissionOutcome::PartialFault`]). Returns `false` if `slot >= SLOT_COUNT`.
    pub fn inject_drop_slot(&self, slot: usize, partial: bool) -> bool {
        if slot >= SLOT_COUNT {
            return false;
        }
        let code = (slot as i32) + 1;
        self.drop_slot
            .store(if partial { -code } else { code }, Ordering::Release);
        true
    }

    /// Consume a pending full-submission drop fault for `slot`, if armed.
    pub fn should_drop_commit(&self, slot: usize) -> bool {
        if slot >= SLOT_COUNT {
            return false;
        }
        let expected = (slot as i32) + 1;
        self.drop_slot
            .compare_exchange(expected, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Consume a pending partial finish-mark drop fault for `slot`, if armed.
    pub fn should_drop_finish_mark(&self, slot: usize) -> bool {
        if slot >= SLOT_COUNT {
            return false;
        }
        let expected = -((slot as i32) + 1);
        self.drop_slot
            .compare_exchange(expected, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Zero both `u32` marks (`+0` start, `+4` finish) before reusing `slot`.
    pub fn arm_slot(&mut self, slot: usize) {
        if slot >= SLOT_COUNT {
            return;
        }
        self.pending_ev[slot] = 0;
        let offset = slot * MARK_STRIDE;
        // SAFETY: `offset + 8 <= SENTINEL_BUFFER_BYTES` and slot is idle before arming.
        unsafe {
            let base = self.marks.contents().as_ptr().cast::<u8>().add(offset);
            std::ptr::write_volatile(base.cast::<u32>(), 0);
            std::ptr::write_volatile(base.add(4).cast::<u32>(), 0);
        }
    }

    /// Record the event value that covers the submission encoded in `slot`.
    pub fn record_submission(&mut self, slot: usize, event_value: u64) {
        if slot < SLOT_COUNT {
            self.pending_ev[slot] = event_value;
        }
    }

    /// Read raw `(start_mark, finish_mark)` `u32` words for `slot`.
    #[must_use]
    pub fn read_marks(&self, slot: usize) -> (u32, u32) {
        if slot >= SLOT_COUNT {
            return (0, 0);
        }
        let offset = slot * MARK_STRIDE;
        // SAFETY: `offset + 8 <= SENTINEL_BUFFER_BYTES`, 4-byte aligned, shared memory.
        unsafe {
            let base = self.marks.contents().as_ptr().cast::<u8>().add(offset);
            let start = std::ptr::read_volatile(base.cast::<u32>());
            let finish = std::ptr::read_volatile(base.add(4).cast::<u32>());
            (start, finish)
        }
    }

    /// Write raw `(start_mark, finish_mark)` words directly (for deterministic
    /// unit tests without requiring a Metal 4 command queue).
    #[cfg(test)]
    pub(crate) fn write_marks_for_test(&self, slot: usize, start: u32, finish: u32) {
        if slot >= SLOT_COUNT {
            return;
        }
        let offset = slot * MARK_STRIDE;
        // SAFETY: bounds checked above and buffer is `StorageModeShared`.
        unsafe {
            let base = self.marks.contents().as_ptr().cast::<u8>().add(offset);
            std::ptr::write_volatile(base.cast::<u32>(), start);
            std::ptr::write_volatile(base.add(4).cast::<u32>(), finish);
        }
    }

    /// Encode the start sentinel `fillBuffer` (`value = 1`) followed by a
    /// `MTLStageBlit -> (MTLStageDispatch | MTLStageBlit)` device-visible barrier.
    pub fn encode_start_mark(&self, encoder: &AnyObject, slot: usize) {
        if slot >= SLOT_COUNT {
            return;
        }
        let range = NSRange::new(slot * MARK_STRIDE, 4);
        let stages = MTL_STAGE_DISPATCH | MTL_STAGE_BLIT;
        let marks_ref: &ProtocolObject<dyn MTLBuffer> = &self.marks;
        // SAFETY: selectors verified with `respondsToSelector:` prior to `msg_send!`.
        unsafe {
            let has_fill: Bool =
                msg_send![encoder, respondsToSelector: sel!(fillBuffer:range:value:)];
            if has_fill.as_bool() {
                let _: () = msg_send![
                    encoder,
                    fillBuffer: marks_ref,
                    range: range,
                    value: MARK_FILL_VALUE
                ];
            }
            let has_barrier: Bool = msg_send![
                encoder,
                respondsToSelector: sel!(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:)
            ];
            if has_barrier.as_bool() {
                let _: () = msg_send![
                    encoder,
                    barrierAfterEncoderStages: MTL_STAGE_BLIT,
                    beforeEncoderStages: stages,
                    visibilityOptions: MTL4_VISIBILITY_OPTION_DEVICE
                ];
            }
        }
    }

    /// Encode the finish sentinel `(MTLStageDispatch | MTLStageBlit) -> MTLStageBlit`
    /// barrier followed by `fillBuffer` (`value = 1`) at `slot * MARK_STRIDE + 4`.
    ///
    /// If partial fault injection was armed for `slot`, omits the finish mark
    /// so the subsequent inspection returns [`SubmissionOutcome::PartialFault`].
    pub fn encode_finish_mark(&self, encoder: &AnyObject, slot: usize) {
        if slot >= SLOT_COUNT || self.should_drop_finish_mark(slot) {
            return;
        }
        let range = NSRange::new(slot * MARK_STRIDE + 4, 4);
        let stages = MTL_STAGE_DISPATCH | MTL_STAGE_BLIT;
        let marks_ref: &ProtocolObject<dyn MTLBuffer> = &self.marks;
        // SAFETY: selectors verified with `respondsToSelector:` prior to `msg_send!`.
        unsafe {
            let has_barrier: Bool = msg_send![
                encoder,
                respondsToSelector: sel!(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:)
            ];
            if has_barrier.as_bool() {
                let _: () = msg_send![
                    encoder,
                    barrierAfterEncoderStages: stages,
                    beforeEncoderStages: MTL_STAGE_BLIT,
                    visibilityOptions: MTL4_VISIBILITY_OPTION_DEVICE
                ];
            }
            let has_fill: Bool =
                msg_send![encoder, respondsToSelector: sel!(fillBuffer:range:value:)];
            if has_fill.as_bool() {
                let _: () = msg_send![
                    encoder,
                    fillBuffer: marks_ref,
                    range: range,
                    value: MARK_FILL_VALUE
                ];
            }
        }
    }

    /// Inspect `slot` after `through_value` has been signaled and classify the
    /// submission outcome.
    pub fn inspect_slot(&mut self, slot: usize, through_value: u64) -> SubmissionOutcome {
        if slot >= SLOT_COUNT {
            return SubmissionOutcome::PartialFault;
        }
        if self.pending_ev[slot] != 0 && self.pending_ev[slot] <= through_value {
            self.pending_ev[slot] = 0;
        }
        let (start, finish) = self.read_marks(slot);
        let outcome = classify_marks(start, finish);
        if outcome != SubmissionOutcome::Completed {
            self.fault_mask |= 1u32 << slot;
            self.last_fault_mask = self.fault_mask;
        }
        outcome
    }

    /// Convert a [`SubmissionOutcome`] into a typed [`Result`], latching a
    /// sticky GPU fault on `ctx` when `outcome == SubmissionOutcome::PartialFault`.
    pub fn finish_slot(
        &self,
        ctx: &MetalContext,
        slot: usize,
        value: u64,
        outcome: SubmissionOutcome,
    ) -> Result<()> {
        match outcome {
            SubmissionOutcome::Completed => Ok(()),
            SubmissionOutcome::SkippedNotStarted => {
                Err(MetalError::SubmissionSkipped { slot, value })
            }
            SubmissionOutcome::PartialFault => {
                let (start, finish) = self.read_marks(slot);
                let reason = format!(
                    "Metal 4 slot {slot} signaled event {value} with incomplete sentinel marks (start={start:#x}, finish={finish:#x})"
                );
                ctx.record_gpu_error(reason.clone());
                Err(MetalError::PartialExecution {
                    slot,
                    value,
                    reason,
                })
            }
        }
    }
}

impl Drop for Metal4Sentinel {
    fn drop(&mut self) {
        self.ctx.unregister_resident_buffer(&self.marks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn classify_marks_covers_completed_skipped_and_partial() {
        assert_eq!(classify_marks(0, 0), SubmissionOutcome::SkippedNotStarted);
        assert_eq!(classify_marks(1, 0), SubmissionOutcome::PartialFault);
        assert_eq!(
            classify_marks(0x0101_0101, 0),
            SubmissionOutcome::PartialFault
        );
        assert_eq!(classify_marks(0, 1), SubmissionOutcome::PartialFault);
        assert_eq!(classify_marks(1, 1), SubmissionOutcome::Completed);
        assert_eq!(
            classify_marks(0x0101_0101, 0x0101_0101),
            SubmissionOutcome::Completed
        );
    }

    #[test]
    fn sentinel_detects_skipped_and_partial_and_latches_gpu_error_on_partial() {
        let ctx = MetalContext::global().expect("MetalContext");
        ctx.clear_gpu_error();
        let mut sentinel = Metal4Sentinel::try_new(Arc::clone(&ctx)).expect("sentinel");

        // Completed submission
        sentinel.arm_slot(0);
        sentinel.record_submission(0, 1);
        sentinel.write_marks_for_test(0, 0x0101_0101, 0x0101_0101);
        let ok_outcome = sentinel.inspect_slot(0, 1);
        assert_eq!(ok_outcome, SubmissionOutcome::Completed);
        assert!(sentinel.finish_slot(&ctx, 0, 1, ok_outcome).is_ok());
        assert!(!ctx.has_gpu_error());

        // Simulated skipped submission -> retryable SubmissionSkipped, NO sticky gpu_error
        sentinel.arm_slot(0);
        assert!(sentinel.inject_drop_slot(0, false));
        assert!(sentinel.should_drop_commit(0));
        assert!(!sentinel.should_drop_commit(0)); // one-shot
        sentinel.record_submission(0, 2);
        let skip_outcome = sentinel.inspect_slot(0, 2);
        assert_eq!(skip_outcome, SubmissionOutcome::SkippedNotStarted);
        let skip_err = sentinel
            .finish_slot(&ctx, 0, 2, skip_outcome)
            .expect_err("skipped error");
        assert!(matches!(
            skip_err,
            MetalError::SubmissionSkipped { slot: 0, value: 2 }
        ));
        assert!(!ctx.has_gpu_error());

        // Retry helper executes fallback exactly once on SubmissionSkipped
        let fallback_calls = AtomicUsize::new(0);
        let recovered = execute_with_metal3_retry(
            || Err(MetalError::SubmissionSkipped { slot: 0, value: 2 }),
            || {
                fallback_calls.fetch_add(1, Ordering::Relaxed);
                Ok(42usize)
            },
        )
        .expect("retry succeeds");
        assert_eq!(recovered, 42);
        assert_eq!(fallback_calls.load(Ordering::Relaxed), 1);

        // Simulated partial execution -> non-retryable PartialExecution + sticky gpu_error
        sentinel.arm_slot(1);
        assert!(sentinel.inject_drop_slot(1, true));
        assert!(sentinel.should_drop_finish_mark(1));
        assert!(!sentinel.should_drop_finish_mark(1)); // one-shot
        sentinel.record_submission(1, 3);
        sentinel.write_marks_for_test(1, 0x0101_0101, 0);
        let partial_outcome = sentinel.inspect_slot(1, 3);
        assert_eq!(partial_outcome, SubmissionOutcome::PartialFault);
        assert_ne!(sentinel.fault_mask() & (1 << 1), 0);
        let partial_err = sentinel
            .finish_slot(&ctx, 1, 3, partial_outcome)
            .expect_err("partial error");
        assert!(matches!(
            partial_err,
            MetalError::PartialExecution {
                slot: 1,
                value: 3,
                ..
            }
        ));
        assert!(ctx.has_gpu_error());
        assert!(
            ctx.gpu_error()
                .is_some_and(|m| m.contains("incomplete sentinel marks"))
        );

        // Retry helper must NOT retry PartialExecution
        let fallback_calls2 = AtomicUsize::new(0);
        let no_retry = execute_with_metal3_retry(
            || {
                Err(MetalError::PartialExecution {
                    slot: 1,
                    value: 3,
                    reason: "partial".into(),
                })
            },
            || {
                fallback_calls2.fetch_add(1, Ordering::Relaxed);
                Ok(99usize)
            },
        );
        assert!(matches!(no_retry, Err(MetalError::PartialExecution { .. })));
        assert_eq!(fallback_calls2.load(Ordering::Relaxed), 0);
        ctx.clear_gpu_error();
    }
}
