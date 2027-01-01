#![allow(unsafe_code)]

//! Active Metal 4 compute command encoder wrapper split from [`crate::metal4_encoder`].

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{msg_send, sel};
use objc2_metal::{MTLBuffer, MTLComputePipelineState, MTLSize};

use crate::error::{MetalError, Result};
use crate::hazard_tracker::{BufferAccess, HazardTracker};
use crate::metal4_encoder::{
    MAX_BUFFER_BIND_COUNT, MTL_STAGE_BLIT, MTL_STAGE_DISPATCH, MTL_STAGE_RESOURCE_STATE,
    MTL4_VISIBILITY_OPTION_DEVICE, Metal4TimestampGranularity, STAGING_ALIGN,
};
use crate::metal4_sentinel::Metal4Sentinel;
use crate::timeline::counter_heap::Metal4CounterHeap;

/// Active Metal 4 compute command encoder with GPU sentinel finish mark and
/// automatic intra-encoder [`crate::hazard_tracker::ByteRangeSet`] RAW/WAR/WAW hazard tracking.
pub struct Metal4ComputeEncoder<'a> {
    pub(crate) encoder: Retained<AnyObject>,
    pub(crate) argument_table: &'a AnyObject,
    pub(crate) staging_buffer: &'a ProtocolObject<dyn MTLBuffer>,
    pub(crate) staging_offset: &'a mut usize,
    pub(crate) staging_limit: usize,
    pub(crate) sentinel: &'a Metal4Sentinel,
    pub(crate) slot: usize,
    pub(crate) hazards: HazardTracker,
    pub(crate) pending_accesses: Vec<BufferAccess>,
    pub(crate) barriers_out: &'a mut usize,
    pub(crate) ended: bool,
}

impl Metal4ComputeEncoder<'_> {
    /// Set the active compute pipeline state.
    pub fn set_pipeline_state(&self, pipeline: &ProtocolObject<dyn MTLComputePipelineState>) {
        // SAFETY: `encoder` is live and `pipeline` is a valid compute PSO.
        unsafe {
            let _: () = msg_send![&*self.encoder, setComputePipelineState: pipeline];
        }
    }

    /// Bind a Metal buffer slice at `index` by GPU virtual address.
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

    /// Bind a buffer slice at `index` and record its access for hazard tracking.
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

    /// Check and record buffer accesses, emitting a barrier only on overlap.
    pub fn record_accesses(&mut self, accesses: &[BufferAccess]) -> bool {
        if self.hazards.record(accesses) {
            self.emit_raw_barrier();
            true
        } else {
            false
        }
    }

    /// Scope strided row writes `(row_bytes, stride)` for partial-row hazard tracking.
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

    /// Copy small parameter bytes into the staging half (`16 B`-aligned).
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
        // SAFETY: slot wait guarantees GPU finished reading this staging half.
        unsafe {
            let dst = base_ptr.as_ptr().cast::<u8>().add(slot_offset);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            let addr = self.staging_buffer.gpuAddress() + slot_offset as u64;
            let _: () = msg_send![self.argument_table, setAddress: addr, atIndex: index];
        }
        Ok(())
    }

    fn emit_raw_barrier(&self) {
        // SAFETY: matches `MTL4CommandEncoder::barrierAfterEncoderStages:...`.
        unsafe {
            let _: () = msg_send![
                &*self.encoder,
                barrierAfterEncoderStages: MTL_STAGE_DISPATCH,
                beforeEncoderStages: MTL_STAGE_DISPATCH,
                visibilityOptions: MTL4_VISIBILITY_OPTION_DEVICE
            ];
        }
    }

    /// Encode an unconditional compute-to-compute dispatch barrier.
    pub fn dispatch_barrier(&mut self) {
        self.emit_raw_barrier();
        self.hazards.clear_ranges();
    }

    /// Dispatch compute threadgroups with automatic hazard barrier emission.
    pub fn dispatch_threadgroups(&mut self, grid: MTLSize, threads_per_threadgroup: MTLSize) {
        if !self.pending_accesses.is_empty() {
            let pending = std::mem::take(&mut self.pending_accesses);
            if self.hazards.record(&pending) {
                self.emit_raw_barrier();
            }
        }
        // SAFETY: matches `MTL4ComputeCommandEncoder::dispatchThreadgroups:...`.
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
            // SAFETY: verifies selector before invoking timestamp write.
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
            self.sentinel.encode_finish_mark(&self.encoder, self.slot);
            // SAFETY: producer barrier before queue stages when supported, then `endEncoding`.
            unsafe {
                let has_q_barrier: Bool = msg_send![
                    &*self.encoder,
                    respondsToSelector: sel!(barrierAfterStages:beforeQueueStages:visibilityOptions:)
                ];
                if has_q_barrier.as_bool() {
                    let _: () = msg_send![
                        &*self.encoder,
                        barrierAfterStages: MTL_STAGE_DISPATCH | MTL_STAGE_BLIT,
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
