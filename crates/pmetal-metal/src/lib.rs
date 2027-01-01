//! Metal GPU compute kernels and Apple Neural Engine programming for PMetal.
//!
//! This crate holds the Apple-Silicon pieces the tensor runtime
//! (`pmetal-runtime`) has no op for:
//!
//! - **Training kernels** ([`kernels`]): [`DwGemm`](kernels::DwGemm), the f32
//!   weight-gradient GEMM the ANE trainer batches into one
//!   [`BatchedCommandBuffer`](kernels::BatchedCommandBuffer)
//! - **Apple Neural Engine** ([`ane`], feature `ane`, on by default): MIL
//!   program generation, IOSurface transfer, a compile-once training loop and
//!   an inference engine, through the private `AppleNeuralEngine.framework`
//! - **CPU helpers**: [`accelerate`] (vDSP and cblas wrappers for RMSNorm,
//!   softmax, cross-entropy and GEMM) and [`neon_convert`] (bulk
//!   f16 and f32 conversion)
//! - **Device management and buffers**: a thread-safe [`MetalContext`] with a
//!   pipeline cache and type-safe [`MetalBuffer`]s over unified memory
//!
//! Dense attention, RoPE, SwiGLU, LoRA and GEMM are deliberately absent: the
//! runtime runs them in its lazy graph, with autodiff, faster than the
//! hand-written kernels this crate used to carry for them.
//!
//! The whole crate is `cfg(target_os = "macos")`.
//!
//! # Architecture
//!
//! The crate is designed to work alongside the runtime, sharing unified memory:
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │                    Unified Memory                           │
//! │                                                             │
//! │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
//! │  │   Runtime   │◄──►│ Metal Buffer│◄──►│ CPU Access  │     │
//! │  │    Array    │    │             │    │             │     │
//! │  └─────────────┘    └─────────────┘    └─────────────┘     │
//! │                                                             │
//! └─────────────────────────────────────────────────────────────┘
//! ```

#![warn(missing_docs)]
#![cfg(target_os = "macos")]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
pub mod accelerate;
#[cfg(feature = "ane")]
pub mod ane;
pub mod arena;
pub mod buffer;
pub(crate) mod chip;
pub mod context;
pub mod error;
pub(crate) mod hazard_tracker;
pub mod heaps;
pub mod kernels;
pub mod memory_lock;
pub(crate) mod metal4_compute_encoder;
pub mod metal4_encoder;
pub mod metal4_sentinel;
pub(crate) mod msl_layout;
pub mod neon_convert;
pub mod pipeline;
pub mod timeline;

pub use arena::{
    ARENA_DEFAULT_ALIGN, ArenaSlice, BakedBufferBinding, BakedBytesBinding, BakedDispatch,
    DirectMetalCommandBuffer, DispatchTable, MetalWorkspaceArena,
};
pub use buffer::{AsMetalBuffer, BufferUsage, MetalBuffer};
pub use context::{
    DEFAULT_GPU_WAIT_TIMEOUT_MS, DEFAULT_RESIDENCY_BUDGET_FRACTION, LatencyGuard,
    MAX_RESIDENCY_BUDGET_FRACTION, MIN_RESIDENCY_BUDGET_FRACTION, MetalContext, PurgeableState,
    PurgeableStats, RESIDENCY_BUDGET_BYTES_ENV, RESIDENCY_FRACTION_ENV, ResidencyPressure,
    ResidencyStats, RestoreReport, SheddingReport,
};
pub use error::{MetalError, Result};
pub use heaps::{
    DEFAULT_PAGES_PER_HEAP, HeapPageLease, MTL_HEAP_TYPE_PLACEMENT, MTL_SPARSE_PAGE_SIZE_256,
    MTL_STORAGE_MODE_PRIVATE, PlacementSparseHeap, SPARSE_PAGE_BYTES_256K,
};
pub use memory_lock::{
    LockedStatus, PinnedPageRange, active_locked_ranges, align_range_to_pages, os_page_size,
    total_lock_calls, total_unlock_calls,
};
pub use metal4_encoder::{
    BufferAccess, ByteRangeSet, DEFAULT_SPIN_US, HazardTracker, MAX_SPIN_US, MTL_STAGE_BLIT,
    MTL_STAGE_DISPATCH, MTL_STAGE_RESOURCE_STATE, MTL4_VISIBILITY_OPTION_DEVICE,
    Metal4CommandContext, Metal4ComputeEncoder, Metal4TimestampGranularity, SPIN_US_ENV,
    STAGING_ALIGN, STAGING_RING_BYTES, STAGING_SLOT_BYTES,
};
pub use metal4_sentinel::{
    MARK_FILL_VALUE, MARK_STRIDE, Metal4Sentinel, REPAIR_SLOT, SENTINEL_BUFFER_BYTES, SLOT_COUNT,
    SubmissionOutcome, classify_marks, execute_with_metal3_retry,
};
pub use pipeline::{FunctionConstant, MathMode, PipelineCache};
pub use timeline::{
    StageSummary, StageTimer, TIMELINE_ENV_VAR, TimelineProfiler, TimelineSpan, TimelineSummary,
    TimingSource,
};

/// Prelude for convenient imports.
pub mod prelude {
    pub use crate::buffer::{BufferUsage, MetalBuffer};
    pub use crate::context::MetalContext;
    pub use crate::error::{MetalError, Result};
    pub use crate::pipeline::PipelineCache;
}

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
