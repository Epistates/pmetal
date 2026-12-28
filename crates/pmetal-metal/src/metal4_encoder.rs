#![allow(unsafe_code)]

//! Dynamic Metal 4 command encoding (`MTL4CommandQueue`, `MTL4CommandAllocator`,
//! `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`).
//!
//! Resolves all macOS 26+ Metal 4 classes and selectors strictly at runtime via
//! `AnyClass::get` and `respondsToSelector:` so the crate remains binary
//! compatible with macOS 14–15 (zero hard-linked macOS 26 symbols).
//!
//! Key differences from Metal 3 command encoding handled here:
//! - Buffers bind by GPU virtual address via `MTL4ArgumentTable::setAddress:atIndex:`.
//! - Metal 4 has no `setBytes:` API; small `params` structs are staged into an
//!   internal shared ring `MTLBuffer` and bound by GPU address.
//! - Dispatch barriers use `barrierAfterEncoderStages:MTLStageDispatch
//!   beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice`.
//! - Completion synchronizes via `MTLSharedEvent` (`signalEvent:value:`).
//! - Hardware timestamps record into [`Metal4CounterHeap`] via
//!   `writeTimestampWithGranularity:intoHeap:atIndex:` on compute encoders and
//!   `writeTimestampIntoHeap:atIndex:` on command buffers.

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

/// `MTLStageDispatch` bitmask from `Metal/MTLStageInputOutputDescriptor.h` / `MTLTypes.h`.
pub const MTL_STAGE_DISPATCH: usize = 1 << 0;

/// `MTL4VisibilityOptionDevice` bitmask from `Metal/MTL4CommandEncoder.h`.
pub const MTL4_VISIBILITY_OPTION_DEVICE: usize = 1 << 0;

/// Default capacity of the shared parameter staging ring buffer (64 KiB).
const STAGING_RING_BYTES: usize = 64 * 1024;
/// Slot alignment for staged parameter structs (covers constant-buffer alignment).
const STAGING_ALIGN: usize = 256;
/// Maximum buffer-binding slots configured on the `MTL4ArgumentTable` (API max is 31).
const MAX_BUFFER_BIND_COUNT: usize = 31;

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

/// Reusable Metal 4 command submission context wrapping a dynamically resolved
/// `MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4CommandBuffer`,
/// `MTL4ArgumentTable`, shared parameter staging ring buffer, and
/// `MTLSharedEvent` synchronization primitive.
pub struct Metal4CommandContext {
    ctx: Arc<MetalContext>,
    queue: Retained<AnyObject>,
    allocator: Retained<AnyObject>,
    command_buffer: Retained<AnyObject>,
    argument_table: Retained<AnyObject>,
    residency_set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    staging_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    staging_offset: usize,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    next_signal_value: AtomicU64,
    in_flight_value: u64,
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
            .newBufferWithLength_options(
                STAGING_RING_BYTES,
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or_else(|| MetalError::BufferCreation {
                size: STAGING_RING_BYTES,
                reason: "Metal4CommandContext parameter staging ring".to_string(),
            })?;

        struct Metal4Objects {
            queue: Retained<AnyObject>,
            allocator: Retained<AnyObject>,
            command_buffer: Retained<AnyObject>,
            argument_table: Retained<AnyObject>,
        }
        let objs = objc2::rc::autoreleasepool(|_| -> Result<Option<Metal4Objects>> {
            // SAFETY: Every selector checked above before `msg_send!`.
            unsafe {
                let queue: Option<Retained<AnyObject>> = msg_send![device, newMTL4CommandQueue];
                let Some(queue) = queue else {
                    return Ok(None);
                };
                let allocator: Option<Retained<AnyObject>> =
                    msg_send![device, newCommandAllocator];
                let Some(allocator) = allocator else {
                    return Ok(None);
                };
                let command_buffer: Option<Retained<AnyObject>> =
                    msg_send![device, newCommandBuffer];
                let Some(command_buffer) = command_buffer else {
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
                    allocator,
                    command_buffer,
                    argument_table,
                }))
            }
        })?;

        let Some(Metal4Objects {
            queue,
            allocator,
            command_buffer,
            argument_table,
        }) = objs
        else {
            return Ok(None);
        };

        // Attach the context's `MTLResidencySet` to the Metal 4 command queue so
        // resident buffers are kept mapped during Metal 4 submissions.
        let residency_set = ctx.residency_set();
        if let Some(ref set) = residency_set {
            objc2::rc::autoreleasepool(|_| {
                // SAFETY: selector verified with `respondsToSelector:`.
                unsafe {
                    let has_add: Bool = msg_send![&*queue, respondsToSelector: sel!(addResidencySet:)];
                    if has_add.as_bool() {
                        let _: () = msg_send![&*queue, addResidencySet: &**set];
                    }
                }
            });
        }

        // Register the staging ring buffer with the context's residency set and flush
        // so it is guaranteed resident before the first Metal 4 submission.
        ctx.register_resident_buffer(&staging_buffer);
        ctx.flush_residency();

        Ok(Some(Self {
            ctx,
            queue,
            allocator,
            command_buffer,
            argument_table,
            residency_set,
            staging_buffer,
            staging_offset: 0,
            event,
            next_signal_value: AtomicU64::new(1),
            in_flight_value: 0,
        }))
    }

    /// Borrow the owning [`MetalContext`].
    #[inline]
    pub fn context(&self) -> &Arc<MetalContext> {
        &self.ctx
    }

    /// Begin a fresh Metal 4 command buffer backed by this context's allocator.
    ///
    /// Automatically waits for any previous in-flight submission on this
    /// context before resetting the command allocator and staging ring cursor.
    pub fn begin(&mut self) -> Result<()> {
        if self.in_flight_value != 0 {
            self.wait_for_value(self.in_flight_value, Duration::from_secs(30))?;
            self.in_flight_value = 0;
        }
        self.ctx.flush_residency();
        self.staging_offset = 0;
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: allocator and command_buffer are valid Metal 4 objects
            // idle after `wait_for_value`.
            unsafe {
                let _: () = msg_send![&*self.allocator, reset];
                let _: () = msg_send![
                    &*self.command_buffer,
                    beginCommandBufferWithAllocator: &*self.allocator
                ];
                if let Some(ref set) = self.residency_set {
                    let has_use: Bool =
                        msg_send![&*self.command_buffer, respondsToSelector: sel!(useResidencySet:)];
                    if has_use.as_bool() {
                        let _: () = msg_send![&*self.command_buffer, useResidencySet: &**set];
                    }
                }
            }
        });
        Ok(())
    }

    /// Create a Metal 4 compute command encoder on the active command buffer.
    ///
    /// Attaches this context's `MTL4ArgumentTable` automatically.
    pub fn compute_encoder(&mut self) -> Result<Metal4ComputeEncoder<'_>> {
        let raw = objc2::rc::autoreleasepool(|_| -> Result<Retained<AnyObject>> {
            // SAFETY: `command_buffer` is actively recording between `begin()` and `end()`.
            unsafe {
                let enc: Option<Retained<AnyObject>> =
                    msg_send![&*self.command_buffer, computeCommandEncoder];
                let enc = enc.ok_or(MetalError::EncoderCreation)?;
                let has_table: Bool =
                    msg_send![&*enc, respondsToSelector: sel!(setArgumentTable:)];
                if has_table.as_bool() {
                    let _: () = msg_send![&*enc, setArgumentTable: &*self.argument_table];
                }
                Ok(enc)
            }
        })?;
        Ok(Metal4ComputeEncoder {
            encoder: raw,
            argument_table: &self.argument_table,
            staging_buffer: &self.staging_buffer,
            staging_offset: &mut self.staging_offset,
            ended: false,
        })
    }

    /// Write a GPU timestamp into `heap` at `slot` on the command buffer
    /// timeline (`writeTimestampIntoHeap:atIndex:`).
    pub fn write_timestamp_into_heap(&self, heap: &Metal4CounterHeap, slot: usize) -> Result<()> {
        if slot >= heap.capacity() {
            return Err(MetalError::InvalidConfig(format!(
                "timestamp slot {slot} out of bounds for heap capacity {}",
                heap.capacity()
            )));
        }
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: verifies selector before calling `writeTimestampIntoHeap:atIndex:`.
            unsafe {
                let has_sel: Bool = msg_send![
                    &*self.command_buffer,
                    respondsToSelector: sel!(writeTimestampIntoHeap:atIndex:)
                ];
                if !has_sel.as_bool() {
                    return Err(MetalError::ExecutionFailed(
                        "MTL4CommandBuffer does not respond to writeTimestampIntoHeap:atIndex:"
                            .to_string(),
                    ));
                }
                let _: () = msg_send![
                    &*self.command_buffer,
                    writeTimestampIntoHeap: heap.as_objc_object(),
                    atIndex: slot
                ];
                Ok(())
            }
        })
    }

    /// End recording, submit the command buffer to the `MTL4CommandQueue`, and
    /// signal the internal `MTLSharedEvent` with a monotonically increasing
    /// value. Returns that signal value.
    pub fn commit(&mut self) -> Result<u64> {
        let signal_val = self.next_signal_value.fetch_add(1, Ordering::Relaxed);
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: `command_buffer` is ended before committing a 1-element
            // array pointer `[cb_ptr]` to `MTL4CommandQueue::commit:count:`,
            // followed by `signalEvent:value:` on the same queue.
            unsafe {
                let _: () = msg_send![&*self.command_buffer, endCommandBuffer];
                let cb_ptr: *const AnyObject = &*self.command_buffer;
                let _: () = msg_send![&*self.queue, commit: &cb_ptr, count: 1usize];
                let ev_obj: &ProtocolObject<dyn MTLSharedEvent> = &self.event;
                let _: () = msg_send![&*self.queue, signalEvent: ev_obj, value: signal_val];
            }
        });
        self.in_flight_value = signal_val;
        Ok(signal_val)
    }

    /// End recording, commit, and synchronously wait until the GPU completes
    /// execution (via `MTLSharedEvent`).
    pub fn commit_and_wait(&mut self) -> Result<()> {
        let value = self.commit()?;
        self.wait_for_value(value, Duration::from_secs(30))?;
        self.in_flight_value = 0;
        Ok(())
    }

    /// Wait until the internal `MTLSharedEvent` reaches at least `value` or
    /// `timeout` expires.
    pub fn wait_for_value(&self, value: u64, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            if self.event.signaledValue() >= value {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(MetalError::GpuTimeout {
                    operation_id: value,
                    timeout,
                });
            }
            std::thread::yield_now();
        }
    }
}

impl Drop for Metal4CommandContext {
    fn drop(&mut self) {
        if self.in_flight_value != 0 {
            let _ = self.wait_for_value(self.in_flight_value, Duration::from_secs(5));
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

/// Active Metal 4 compute command encoder bound to a [`Metal4CommandContext`]'s
/// `MTL4ArgumentTable` and shared parameter staging ring.
pub struct Metal4ComputeEncoder<'a> {
    encoder: Retained<AnyObject>,
    argument_table: &'a AnyObject,
    staging_buffer: &'a ProtocolObject<dyn MTLBuffer>,
    staging_offset: &'a mut usize,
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

    /// Bind a Metal buffer slice at `index` by GPU virtual address
    /// (`setAddress:atIndex:`).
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

    /// Copy small parameter bytes into the internal shared staging ring buffer
    /// and bind its GPU address at `index` (Metal 4 has no `setBytes:` API).
    pub fn set_bytes(&mut self, bytes: &[u8], index: usize) -> Result<()> {
        if index >= MAX_BUFFER_BIND_COUNT {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4 buffer binding index {index} >= max {MAX_BUFFER_BIND_COUNT}"
            )));
        }
        let aligned_len = bytes.len().max(1).next_multiple_of(STAGING_ALIGN);
        if aligned_len > STAGING_RING_BYTES {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4 set_bytes payload ({} B) exceeds staging ring ({STAGING_RING_BYTES} B)",
                bytes.len()
            )));
        }
        if *self.staging_offset + aligned_len > STAGING_RING_BYTES {
            return Err(MetalError::InvalidConfig(
                "Metal4 staging ring exhausted within a single command buffer".to_string(),
            ));
        }
        let slot_offset = *self.staging_offset;
        *self.staging_offset += aligned_len;

        let base_ptr: NonNull<std::ffi::c_void> = self.staging_buffer.contents();
        // SAFETY: `staging_buffer` is `StorageModeShared`, `slot_offset + bytes.len() <= STAGING_RING_BYTES`,
        // and the caller waits for command completion before `begin()` resets `staging_offset`.
        unsafe {
            let dst = base_ptr.as_ptr().cast::<u8>().add(slot_offset);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            let addr = self.staging_buffer.gpuAddress() + slot_offset as u64;
            let _: () = msg_send![self.argument_table, setAddress: addr, atIndex: index];
        }
        Ok(())
    }

    /// Encode a compute-to-compute device-visible dispatch barrier
    /// (`barrierAfterEncoderStages:MTLStageDispatch
    /// beforeEncoderStages:MTLStageDispatch
    /// visibilityOptions:MTL4VisibilityOptionDevice`).
    pub fn dispatch_barrier(&self) {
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

    /// Dispatch compute threadgroups.
    pub fn dispatch_threadgroups(&self, grid: MTLSize, threads_per_threadgroup: MTLSize) {
        // SAFETY: matches `MTL4ComputeCommandEncoder::dispatchThreadgroups:threadsPerThreadgroup:`.
        unsafe {
            let _: () = msg_send![
                &*self.encoder,
                dispatchThreadgroups: grid,
                threadsPerThreadgroup: threads_per_threadgroup
            ];
        }
    }

    /// Record a GPU timestamp into `heap` at `slot` using
    /// `writeTimestampWithGranularity:intoHeap:atIndex:`.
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

    /// End encoding on this compute encoder. Called automatically on drop if
    /// not invoked explicitly.
    pub fn end_encoding(mut self) {
        if !self.ended {
            self.ended = true;
            // SAFETY: `endEncoding` is called at most once.
            unsafe {
                let _: () = msg_send![&*self.encoder, endEncoding];
            }
        }
    }
}

impl Drop for Metal4ComputeEncoder<'_> {
    fn drop(&mut self) {
        if !self.ended {
            self.ended = true;
            // SAFETY: `endEncoding` is called at most once.
            unsafe {
                let _: () = msg_send![&*self.encoder, endEncoding];
            }
        }
    }
}
