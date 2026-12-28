use std::ops::Range;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::{MetalError, Result};

use super::{
    DEFAULT_HANDOFF_TIMEOUT, DEFAULT_MIN_ANE_WIDTH, DEFAULT_SLICE_WIDTH, DEFAULT_SPLIT_ALIGNMENT,
};

/// Accelerator targeted by a [`ColumnSlice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoExecBackend {
    /// Apple Neural Engine slice (operates via `IoSurface`).
    Ane,
    /// Metal GPU slice (operates via zero-copy `MetalBuffer`).
    Gpu,
}

/// Preferred synchronization mechanism for ANE ↔ GPU handoffs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncPreference {
    /// Use `MTLSharedEvent` when the Metal device supports it, falling back to
    /// command-buffer / CPU fences otherwise.
    #[default]
    Auto,
    /// Force the safe command-buffer / CPU fence fallback path (useful for
    /// parity verification or devices without shared-event support).
    ForceCpuFence,
}

/// Active synchronization mechanism resolved for a [`super::CoExecFence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncMode {
    /// Hardware-synchronized `MTLSharedEvent` signaling on command buffers.
    SharedEvent,
    /// Safe command-buffer completion + host condvar fence fallback.
    CpuFence,
}

/// Configuration controlling column-sliced ANE + GPU partitioning and sync.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoExecConfig {
    /// Maximum columns processed per slice (default: [`DEFAULT_SLICE_WIDTH`] = 128).
    pub slice_width: usize,
    /// Target fraction of columns routed to ANE in `[0.0, 1.0]` (default: `0.5`).
    pub ane_fraction: f32,
    /// Minimum total columns required before engaging ANE co-execution
    /// (workloads narrower than this execute wholly on GPU without splitting).
    pub min_ane_width: usize,
    /// Preferred multiple for the ANE/GPU split boundary (clamped safely when
    /// `total_cols` is small so zero columns are ever dropped).
    pub split_alignment: usize,
    /// Synchronization mode preference (`MTLSharedEvent` vs CPU fence fallback).
    pub sync_preference: SyncPreference,
    /// Timeout applied to fence handoff waits.
    pub handoff_timeout: Duration,
}

impl Default for CoExecConfig {
    fn default() -> Self {
        Self {
            slice_width: DEFAULT_SLICE_WIDTH,
            ane_fraction: 0.5,
            min_ane_width: DEFAULT_MIN_ANE_WIDTH,
            split_alignment: DEFAULT_SPLIT_ALIGNMENT,
            sync_preference: SyncPreference::Auto,
            handoff_timeout: DEFAULT_HANDOFF_TIMEOUT,
        }
    }
}

impl CoExecConfig {
    /// Tune slice width and ANE fraction heuristically for a `[total_cols, inner_dim]` shape.
    ///
    /// - Very wide projections (`total_cols >= 2048` with moderate `inner_dim <= 1024`)
    ///   widen slices to 256 to amortize dispatch overhead.
    /// - Very narrow workloads (`total_cols < DEFAULT_MIN_ANE_WIDTH`) stay on GPU.
    /// - Standard transformer prefill shapes use [`DEFAULT_SLICE_WIDTH`] (128).
    #[must_use]
    pub fn tuned_for_shape(total_cols: usize, inner_dim: usize) -> Self {
        let mut cfg = Self::default();
        if total_cols >= 2048 && inner_dim <= 1024 {
            cfg.slice_width = 256;
        } else if total_cols > 0 && total_cols < DEFAULT_SLICE_WIDTH {
            cfg.slice_width = DEFAULT_SLICE_WIDTH;
        }
        // When the inner dimension is very large, bias slightly more columns to GPU
        // where unified memory bandwidth dominates over ANE SRAM staging.
        if inner_dim >= 4096 {
            cfg.ane_fraction = 0.35;
        }
        cfg
    }
}

/// One contiguous column slice assigned to either ANE or Metal GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnSlice {
    /// Zero-based sequential index in the parent [`SplitPlan`].
    pub slice_index: usize,
    /// Starting column index (inclusive).
    pub start: usize,
    /// Number of columns covered by this slice (`>= 1`).
    pub len: usize,
    /// Target accelerator for this slice.
    pub target: CoExecBackend,
}

impl ColumnSlice {
    /// Exclusive ending column index (`start + len`).
    #[inline]
    #[must_use]
    pub fn end(&self) -> usize {
        self.start + self.len
    }

    /// Column index range `start..end`.
    #[inline]
    #[must_use]
    pub fn range(&self) -> Range<usize> {
        self.start..self.end()
    }

    /// Starting element offset in a `[total_cols, inner_dim]` flat buffer.
    #[inline]
    #[must_use]
    pub fn element_offset(&self, inner_dim: usize) -> usize {
        self.start * inner_dim
    }

    /// Number of scalar elements covered by this slice.
    #[inline]
    #[must_use]
    pub fn element_len(&self, inner_dim: usize) -> usize {
        self.len * inner_dim
    }

    /// Starting byte offset in an `f32` buffer of shape `[total_cols, inner_dim]`.
    #[inline]
    #[must_use]
    pub fn byte_offset_f32(&self, inner_dim: usize) -> usize {
        self.element_offset(inner_dim) * std::mem::size_of::<f32>()
    }

    /// Byte length of this slice in an `f32` buffer of shape `[total_cols, inner_dim]`.
    #[inline]
    #[must_use]
    pub fn byte_len_f32(&self, inner_dim: usize) -> usize {
        self.element_len(inner_dim) * std::mem::size_of::<f32>()
    }

    /// Starting byte offset in an `f16`/`u16` buffer of shape `[total_cols, inner_dim]`.
    #[inline]
    #[must_use]
    pub fn byte_offset_f16(&self, inner_dim: usize) -> usize {
        self.element_offset(inner_dim) * std::mem::size_of::<u16>()
    }

    /// Byte length of this slice in an `f16`/`u16` buffer of shape `[total_cols, inner_dim]`.
    #[inline]
    #[must_use]
    pub fn byte_len_f16(&self, inner_dim: usize) -> usize {
        self.element_len(inner_dim) * std::mem::size_of::<u16>()
    }
}

/// Deterministic, gap-free partition of `0..total_cols` across ANE and GPU slices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitPlan {
    /// Total columns partitioned.
    pub total_cols: usize,
    /// Effective maximum slice width used to chunk both partitions.
    pub slice_width: usize,
    /// Total columns assigned to ANE.
    pub ane_cols: usize,
    /// Total columns assigned to Metal GPU.
    pub gpu_cols: usize,
    /// Ordered, contiguous, non-overlapping slices covering `0..total_cols`.
    pub slices: Vec<ColumnSlice>,
}

impl SplitPlan {
    /// Iterator over slices routed to ANE.
    pub fn ane_slices(&self) -> impl Iterator<Item = &ColumnSlice> {
        self.slices
            .iter()
            .filter(|s| s.target == CoExecBackend::Ane)
    }

    /// Iterator over slices routed to Metal GPU.
    pub fn gpu_slices(&self) -> impl Iterator<Item = &ColumnSlice> {
        self.slices
            .iter()
            .filter(|s| s.target == CoExecBackend::Gpu)
    }

    /// Verify that slices form an exact, contiguous, overlap-free partition of
    /// `0..self.total_cols` with every slice bounded by `1..=self.slice_width`.
    pub fn validate(&self) -> Result<()> {
        let mut cursor = 0usize;
        let mut ane_sum = 0usize;
        let mut gpu_sum = 0usize;
        for (idx, slice) in self.slices.iter().enumerate() {
            if slice.slice_index != idx {
                return Err(MetalError::InvalidConfig(format!(
                    "coexec split plan slice_index mismatch: expected {idx}, got {}",
                    slice.slice_index
                )));
            }
            if slice.len == 0 || slice.len > self.slice_width {
                return Err(MetalError::InvalidConfig(format!(
                    "coexec slice {idx} has invalid len {} (slice_width={})",
                    slice.len, self.slice_width
                )));
            }
            if slice.start != cursor {
                return Err(MetalError::InvalidConfig(format!(
                    "coexec split plan gap/overlap at slice {idx}: expected start {cursor}, got {}",
                    slice.start
                )));
            }
            cursor = cursor.checked_add(slice.len).ok_or_else(|| {
                MetalError::InvalidConfig("coexec split plan column offset overflow".to_string())
            })?;
            match slice.target {
                CoExecBackend::Ane => ane_sum += slice.len,
                CoExecBackend::Gpu => gpu_sum += slice.len,
            }
        }
        if cursor != self.total_cols || ane_sum != self.ane_cols || gpu_sum != self.gpu_cols {
            return Err(MetalError::InvalidConfig(format!(
                "coexec split plan column mismatch: covered={cursor}, total={}, ane={ane_sum}/{}, gpu={gpu_sum}/{}",
                self.total_cols, self.ane_cols, self.gpu_cols
            )));
        }
        Ok(())
    }
}

/// Compute a contiguous, zero-drop column split plan partitioning `0..total_cols`
/// across ANE and Metal GPU slices of width `<= config.slice_width`.
///
/// Guarantees:
/// - `plan.ane_cols + plan.gpu_cols == total_cols` for every width (`0`, `1`,
///   `127`, `128`, `129`, odd widths, etc.).
/// - Every slice satisfies `1 <= slice.len <= config.slice_width.max(1)`.
/// - Slices tile `0..total_cols` contiguously with zero gaps or overlaps.
#[must_use]
pub fn split_columns(total_cols: usize, config: &CoExecConfig) -> SplitPlan {
    let slice_width = config.slice_width.max(1);
    if total_cols == 0 {
        return SplitPlan {
            total_cols: 0,
            slice_width,
            ane_cols: 0,
            gpu_cols: 0,
            slices: Vec::new(),
        };
    }

    let frac = if config.ane_fraction.is_finite() {
        config.ane_fraction.clamp(0.0, 1.0)
    } else {
        0.5
    };

    let ane_cols = if frac <= 0.0 || total_cols < config.min_ane_width {
        0
    } else if frac >= 1.0 {
        total_cols
    } else {
        let desired = ((total_cols as f64) * (frac as f64)).round() as usize;
        let align = config.split_alignment.max(1);
        if align > 1 && total_cols >= align * 2 {
            // Round to nearest alignment multiple while preserving non-empty
            // ANE and GPU partitions whenever possible.
            let rounded = ((desired + align / 2) / align) * align;
            rounded.clamp(align, total_cols - 1)
        } else if total_cols >= 2 {
            desired.clamp(1, total_cols - 1)
        } else {
            // Single column with min_ane_width <= 1 and fractional split: assign to GPU.
            0
        }
    };
    let gpu_cols = total_cols - ane_cols;

    let mut slices =
        Vec::with_capacity(ane_cols.div_ceil(slice_width) + gpu_cols.div_ceil(slice_width));
    let mut start = 0usize;
    let mut slice_index = 0usize;

    let mut push_region = |mut remaining: usize, target: CoExecBackend| {
        while remaining > 0 {
            let len = remaining.min(slice_width);
            slices.push(ColumnSlice {
                slice_index,
                start,
                len,
                target,
            });
            start += len;
            remaining -= len;
            slice_index += 1;
        }
    };

    push_region(ane_cols, CoExecBackend::Ane);
    push_region(gpu_cols, CoExecBackend::Gpu);

    SplitPlan {
        total_cols,
        slice_width,
        ane_cols,
        gpu_cols,
        slices,
    }
}
