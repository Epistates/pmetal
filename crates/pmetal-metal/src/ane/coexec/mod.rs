//! Concurrent ANE + Metal GPU column-sliced co-execution (`AneGpuCoExecutor`).
//!
//! Orchestrates column-sliced prefill workloads concurrently across the Apple
//! Neural Engine (ANE) and Metal GPU over zero-copy unified-memory
//! [`crate::ane::iosurface::IoSurface`] / [`crate::buffer::MetalBuffer`] mappings
//! (`IoSurface::as_metal_buffer_no_copy`), with synchronized handoff via
//! `MTLSharedEvent` when available on the device or a safe command-buffer / CPU
//! fence fallback.
//!
//! # Column-Sliced Layout
//!
//! Matrices are laid out as `[total_cols, inner_dim]` in `f32` (matching
//! [`crate::ane::iosurface::IoSurface`]'s channel-first `[C, S]` layout where `C = total_cols` and
//! `S = inner_dim`). Every [`ColumnSlice`] covering `start..end` maps to a
//! single contiguous element range `[start * inner_dim .. end * inner_dim]` in
//! both the `IoSurface` and its zero-copy `MetalBuffer<f32>`, allowing ANE and
//! Metal GPU to execute disjoint slices simultaneously without host copies.

mod executor;
mod parallel_drafter;
mod plan;
mod power_controller;
mod prefill_split;
mod sync;

pub use executor::{AneGpuCoExecutor, CoExecReport};
pub use parallel_drafter::{
    AneDraftOutcome, AneDraftRequest, AneDraftRunner, AneParallelDraftConfig,
    AneParallelDraftScheduler, AneParallelDraftStats,
};
pub use plan::{
    CoExecBackend, CoExecConfig, ColumnSlice, SplitPlan, SyncMode, SyncPreference, split_columns,
};
pub use power_controller::{
    DEFAULT_MIN_AMX_PREFILL_TOKENS, DEFAULT_MIN_AMX_WIDTH, DEFAULT_THERMAL_POLL_INTERVAL,
    PowerAwarePrefillController, PowerControllerStats, ThermalState, TriProcessorBackend,
    TriProcessorSlice, TriProcessorSplitConfig, TriProcessorSplitPlan,
};
pub use prefill_split::{
    AnePrefillConfig, AnePrefillSplitter, AnePrefillState, AnePrefillStats,
    DEFAULT_MIN_PREFILL_TOKENS, NO_ANE_ENV, PrefillSplitDecision, TriProcessorPrefillDecision,
};
pub use sync::{CoExecFence, CoExecSurface};

use std::time::Duration;

/// Default column slice width (128 rows/columns), tuned for ANE spatial tiling.
pub const DEFAULT_SLICE_WIDTH: usize = 128;

/// Apple Silicon L1/L2 cache-line size in bytes (128 B).
pub const CACHE_LINE_BYTES: usize = 128;

/// Default column alignment for the ANE/GPU split boundary (32 `f32` columns =
/// 128-byte Apple Silicon cache-line alignment regardless of `inner_dim`).
pub const DEFAULT_SPLIT_ALIGNMENT: usize = CACHE_LINE_BYTES / std::mem::size_of::<f32>();

/// Default minimum total columns before splitting across ANE and GPU.
pub const DEFAULT_MIN_ANE_WIDTH: usize = 32;

/// Default timeout for synchronized GPU/ANE fence handoffs.
pub const DEFAULT_HANDOFF_TIMEOUT: Duration = Duration::from_secs(30);

#[cfg(test)]
mod tests;
