use std::sync::Arc;
use std::time::{Duration, Instant};

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLCommandBuffer;

use crate::ane::iosurface::IoSurface;
use crate::buffer::MetalBuffer;
use crate::context::{CommandQueueExt, MetalContext};
use crate::error::{MetalError, Result};

use super::plan::{CoExecConfig, ColumnSlice, SplitPlan, SyncMode, split_columns};
use super::sync::{CoExecFence, CoExecSurface};

/// Telemetry returned by a completed co-execution pass.
#[derive(Debug, Clone)]
pub struct CoExecReport {
    /// Column split plan executed across ANE and Metal GPU.
    pub plan: SplitPlan,
    /// Synchronization mode used for the handoff.
    pub sync_mode: SyncMode,
    /// Monotonic fence ticket signaled on completion (`0` when no work ran).
    pub handoff_ticket: u64,
    /// Wall-clock duration spent on the ANE slice worker.
    pub ane_duration: Duration,
    /// Wall-clock duration spent encoding, executing, and synchronizing the GPU slices.
    pub gpu_duration: Duration,
    /// End-to-end wall-clock duration of the concurrent co-execution pass.
    pub total_duration: Duration,
}

/// Concurrent ANE + Metal GPU column-sliced prefill co-executor.
pub struct AneGpuCoExecutor {
    ctx: Arc<MetalContext>,
    config: CoExecConfig,
    fence: CoExecFence,
}

impl std::fmt::Debug for AneGpuCoExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AneGpuCoExecutor")
            .field("config", &self.config)
            .field("sync_mode", &self.fence.mode())
            .finish()
    }
}

impl AneGpuCoExecutor {
    /// Create a co-executor bound to `ctx` with explicit `config`.
    #[must_use]
    pub fn new(ctx: Arc<MetalContext>, config: CoExecConfig) -> Self {
        let fence = CoExecFence::new(&ctx, config.sync_preference);
        Self { ctx, config, fence }
    }

    /// Create a co-executor with [`CoExecConfig::default()`].
    #[must_use]
    pub fn with_default_config(ctx: Arc<MetalContext>) -> Self {
        Self::new(ctx, CoExecConfig::default())
    }

    /// Borrow the underlying [`MetalContext`].
    #[inline]
    #[must_use]
    pub fn context(&self) -> &Arc<MetalContext> {
        &self.ctx
    }

    /// Borrow the active [`CoExecConfig`].
    #[inline]
    #[must_use]
    pub fn config(&self) -> &CoExecConfig {
        &self.config
    }

    /// Resolved synchronization mode (`SharedEvent` or `CpuFence`).
    #[inline]
    #[must_use]
    pub fn sync_mode(&self) -> SyncMode {
        self.fence.mode()
    }

    /// Borrow the synchronized handoff fence.
    #[inline]
    #[must_use]
    pub fn fence(&self) -> &CoExecFence {
        &self.fence
    }

    /// Compute the deterministic column split plan for `total_cols`.
    #[must_use]
    pub fn split_columns(&self, total_cols: usize) -> SplitPlan {
        split_columns(total_cols, &self.config)
    }

    /// Allocate a zero-copy page-aligned `[cols, inner_dim]` `f32` shared surface.
    pub fn alloc_shared_surface(
        &self,
        cols: usize,
        inner_dim: usize,
        read_only: bool,
    ) -> Result<CoExecSurface> {
        CoExecSurface::new_f32(&self.ctx, cols, inner_dim, read_only)
    }

    /// Allocate a zero-copy 16-KiB page-aligned `[cols, inner_dim]` `f16` shared surface.
    pub fn alloc_shared_surface_f16(
        &self,
        cols: usize,
        inner_dim: usize,
        read_only: bool,
    ) -> Result<CoExecSurface> {
        CoExecSurface::new_f16(&self.ctx, cols, inner_dim, read_only)
    }

    /// Wrap an existing page-aligned [`IoSurface`] as a zero-copy `MetalBuffer<f32>`.
    ///
    /// # Safety
    /// Same preconditions as [`IoSurface::as_metal_buffer_no_copy`].
    #[allow(unsafe_code)]
    pub unsafe fn wrap_iosurface_no_copy(
        &self,
        surface: &IoSurface,
        read_only: bool,
    ) -> Result<MetalBuffer<f32>> {
        // SAFETY: caller upholds `IoSurface::as_metal_buffer_no_copy` contract.
        unsafe { surface.as_metal_buffer_no_copy::<f32>(&self.ctx, read_only) }
    }

    /// Execute column-sliced prefill concurrently across ANE and Metal GPU over
    /// zero-copy shared `f32` surfaces (`input` and `output`) with matching shapes.
    ///
    /// - `ane_fn` executes every [`super::CoExecBackend::Ane`] slice using `input.surface()`
    ///   and `output.surface()`.
    /// - `gpu_fn` encodes Metal commands for every [`super::CoExecBackend::Gpu`] slice
    ///   into the supplied `MTLCommandBuffer` against `input.metal_buffer()` and
    ///   `output.metal_buffer()` (and must end its encoder without committing `cb`;
    ///   this method encodes the [`CoExecFence`] signal, commits `cb`, and awaits
    ///   synchronized handoff).
    pub fn execute_column_sliced<AneFn, GpuFn>(
        &self,
        input: &CoExecSurface,
        output: &CoExecSurface,
        ane_fn: AneFn,
        gpu_fn: GpuFn,
    ) -> Result<CoExecReport>
    where
        AneFn: FnOnce(&CoExecSurface, &CoExecSurface, &[ColumnSlice]) -> Result<()> + Send,
        GpuFn: FnOnce(
                &MetalContext,
                &ProtocolObject<dyn MTLCommandBuffer>,
                &MetalBuffer<f32>,
                &MetalBuffer<f32>,
                &[ColumnSlice],
            ) -> Result<()>
            + Send,
    {
        if input.cols() != output.cols() || input.inner_dim() != output.inner_dim() {
            return Err(MetalError::InvalidConfig(format!(
                "coexec input [{}, {}] and output [{}, {}] shapes must match",
                input.cols(),
                input.inner_dim(),
                output.cols(),
                output.inner_dim()
            )));
        }
        let in_buf = input.metal_buffer_f32().ok_or_else(|| {
            MetalError::UnsupportedDtype(
                "execute_column_sliced requires f32 input CoExecSurface".to_string(),
            )
        })?;
        let out_buf = output.metal_buffer_f32().ok_or_else(|| {
            MetalError::UnsupportedDtype(
                "execute_column_sliced requires f32 output CoExecSurface".to_string(),
            )
        })?;

        self.execute_output_sliced(input, output, ane_fn, |ctx, cb, _inp, _out, gpu_slices| {
            gpu_fn(ctx, cb, in_buf, out_buf, gpu_slices)
        })
    }

    /// Execute a rectangular output-sliced projection
    /// `[input_cols, inner_dim] -> [output_cols, inner_dim]` concurrently across
    /// ANE and Metal GPU over zero-copy shared (`f32` or `f16`) surfaces.
    ///
    /// Validates `input.inner_dim() == output.inner_dim()` and that neither
    /// surface is poisoned, then partitions `output.cols()` across ANE and GPU.
    ///
    /// - `ane_fn` executes every [`super::CoExecBackend::Ane`] slice of `output`.
    /// - `gpu_fn` encodes Metal commands for every [`super::CoExecBackend::Gpu`]
    ///   slice of `output` into the supplied `MTLCommandBuffer` (using
    ///   `input.raw_metal_buffer()` / `output.raw_metal_buffer()` or typed
    ///   accessors) without committing `cb`.
    pub fn execute_output_sliced<AneFn, GpuFn>(
        &self,
        input: &CoExecSurface,
        output: &CoExecSurface,
        ane_fn: AneFn,
        gpu_fn: GpuFn,
    ) -> Result<CoExecReport>
    where
        AneFn: FnOnce(&CoExecSurface, &CoExecSurface, &[ColumnSlice]) -> Result<()> + Send,
        GpuFn: FnOnce(
                &MetalContext,
                &ProtocolObject<dyn MTLCommandBuffer>,
                &CoExecSurface,
                &CoExecSurface,
                &[ColumnSlice],
            ) -> Result<()>
            + Send,
    {
        if input.inner_dim() != output.inner_dim() {
            return Err(MetalError::InvalidConfig(format!(
                "coexec input inner_dim {} and output inner_dim {} must match",
                input.inner_dim(),
                output.inner_dim()
            )));
        }
        if input.is_poisoned() || output.is_poisoned() {
            return Err(MetalError::ExecutionFailed(
                "CoExecSurface quarantined after GPU handoff timeout".to_string(),
            ));
        }

        let total_start = Instant::now();
        let total_cols = output.cols();
        let plan = self.split_columns(total_cols);
        plan.validate()?;

        if total_cols == 0 || output.inner_dim() == 0 {
            return Ok(CoExecReport {
                plan,
                sync_mode: self.sync_mode(),
                handoff_ticket: 0,
                ane_duration: Duration::ZERO,
                gpu_duration: Duration::ZERO,
                total_duration: total_start.elapsed(),
            });
        }

        let ane_slices: Vec<ColumnSlice> = plan.ane_slices().copied().collect();
        let gpu_slices: Vec<ColumnSlice> = plan.gpu_slices().copied().collect();
        let ticket = self.fence.next_ticket();
        let timeout = self.config.handoff_timeout;

        let (ane_res, gpu_res): (Result<Duration>, Result<Duration>) =
            std::thread::scope(|scope| {
                let gpu_handle = (!gpu_slices.is_empty()).then(|| {
                    let ctx = &*self.ctx;
                    let fence = &self.fence;
                    let gpu_slices_ref = &gpu_slices;
                    scope.spawn(move || -> Result<Duration> {
                        let t0 = Instant::now();
                        let cb = ctx.command_queue().new_command_buffer()?;
                        gpu_fn(ctx, &cb, input, output, gpu_slices_ref)?;
                        let encoded_event = fence.encode_signal_on_command_buffer(&cb, ticket);
                        cb.commit();
                        fence.wait_for_handoff(ticket, timeout, Some(&cb), encoded_event)?;
                        Ok(t0.elapsed())
                    })
                });

                let ane_out = if ane_slices.is_empty() {
                    Ok(Duration::ZERO)
                } else {
                    let t0 = Instant::now();
                    ane_fn(input, output, &ane_slices).map(|()| t0.elapsed())
                };

                let gpu_out = match gpu_handle {
                    Some(handle) => match handle.join() {
                        Ok(res) => res,
                        Err(_) => Err(MetalError::ExecutionFailed(
                            "coexec GPU worker thread panicked".to_string(),
                        )),
                    },
                    None => {
                        // ANE-only pass: still advance the handoff ticket cleanly.
                        if ane_out.is_ok() {
                            self.fence.signal_host(ticket);
                        }
                        Ok(Duration::ZERO)
                    }
                };

                (ane_out, gpu_out)
            });

        if matches!(gpu_res, Err(MetalError::GpuTimeout { .. })) {
            input.mark_poisoned();
            output.mark_poisoned();
        }
        let ane_duration = ane_res?;
        let gpu_duration = gpu_res?;

        Ok(CoExecReport {
            plan,
            sync_mode: self.sync_mode(),
            handoff_ticket: ticket,
            ane_duration,
            gpu_duration,
            total_duration: total_start.elapsed(),
        })
    }
}
