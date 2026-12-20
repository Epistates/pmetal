//! Concurrent ANE + Metal GPU column-sliced co-execution (`AneGpuCoExecutor`).
//!
//! Orchestrates column-sliced prefill workloads concurrently across the Apple
//! Neural Engine (ANE) and Metal GPU over zero-copy unified-memory
//! [`IoSurface`](crate::ane::iosurface::IoSurface) / [`MetalBuffer`] mappings
//! (`IoSurface::as_metal_buffer_no_copy`), with synchronized handoff via
//! `MTLSharedEvent` when available on the device or a safe command-buffer / CPU
//! fence fallback.
//!
//! # Column-Sliced Layout
//!
//! Matrices are laid out as `[total_cols, inner_dim]` in `f32` (matching
//! [`IoSurface`]'s channel-first `[C, S]` layout where `C = total_cols` and
//! `S = inner_dim`). Every [`ColumnSlice`] covering `start..end` maps to a
//! single contiguous element range `[start * inner_dim .. end * inner_dim]` in
//! both the `IoSurface` and its zero-copy `MetalBuffer<f32>`, allowing ANE and
//! Metal GPU to execute disjoint slices simultaneously without host copies.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{msg_send, sel};
use objc2_metal::{MTLCommandBuffer, MTLDevice};
use serde::{Deserialize, Serialize};

use crate::ane::iosurface::IoSurface;
use crate::buffer::MetalBuffer;
use crate::context::{CommandQueueExt, MetalContext};
use crate::error::{MetalError, Result};

/// Default column slice width (128 rows/columns), tuned for ANE spatial tiling.
pub const DEFAULT_SLICE_WIDTH: usize = 128;

/// Default column alignment for the ANE/GPU split boundary (16 columns).
pub const DEFAULT_SPLIT_ALIGNMENT: usize = 16;

/// Default minimum total columns before splitting across ANE and GPU.
pub const DEFAULT_MIN_ANE_WIDTH: usize = 32;

/// Default timeout for synchronized GPU/ANE fence handoffs.
pub const DEFAULT_HANDOFF_TIMEOUT: Duration = Duration::from_secs(30);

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

/// Active synchronization mechanism resolved for a [`CoExecFence`].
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

/// Zero-copy unified-memory matrix shared between ANE ([`IoSurface`]) and Metal
/// GPU ([`MetalBuffer<f32>`]).
///
/// The backing allocation is page-aligned (`APPLE_PAGE_SIZE`, 16 KiB) so even
/// small or odd matrix dimensions (`total_cols = 1`, `127`, `129`, etc.) wrap
/// cleanly via [`IoSurface::as_metal_buffer_no_copy`] with identical virtual
/// addresses on both sides.
pub struct CoExecSurface {
    /// Zero-copy `MetalBuffer<f32>` wrapping `surface`.
    /// Declared before `surface` so Metal releases its handle first on drop.
    buffer: MetalBuffer<f32>,
    /// Underlying page-aligned `IOSurface` passed to ANE kernels.
    surface: IoSurface,
    /// Number of columns (channel axis `C` of `[C, S]`).
    cols: usize,
    /// Number of elements per column (spatial axis `S` of `[C, S]`).
    inner_dim: usize,
}

impl CoExecSurface {
    /// Allocate a zero-copy page-aligned `[cols, inner_dim]` `f32` shared surface.
    pub fn new_f32(
        ctx: &MetalContext,
        cols: usize,
        inner_dim: usize,
        read_only: bool,
    ) -> Result<Self> {
        let logical_elems = cols.checked_mul(inner_dim).ok_or_else(|| {
            MetalError::InvalidConfig(format!(
                "CoExecSurface shape overflow: {cols} x {inner_dim}"
            ))
        })?;
        let logical_bytes = logical_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                MetalError::InvalidConfig(format!(
                    "CoExecSurface byte size overflow: {logical_elems} f32 elements"
                ))
            })?;
        let surface = IoSurface::new_page_aligned(logical_bytes.max(std::mem::size_of::<f32>()))?;
        let buffer = surface.as_metal_buffer_no_copy::<f32>(ctx, read_only)?;
        Ok(Self {
            buffer,
            surface,
            cols,
            inner_dim,
        })
    }

    /// Number of logical columns (`C`).
    #[inline]
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of logical elements per column (`S`).
    #[inline]
    #[must_use]
    pub fn inner_dim(&self) -> usize {
        self.inner_dim
    }

    /// Total logical `f32` elements (`cols * inner_dim`).
    #[inline]
    #[must_use]
    pub fn logical_len(&self) -> usize {
        self.cols * self.inner_dim
    }

    /// Borrow the underlying `IoSurface` for ANE dispatch or slice I/O.
    #[inline]
    #[must_use]
    pub fn surface(&self) -> &IoSurface {
        &self.surface
    }

    /// Borrow the zero-copy `MetalBuffer<f32>` sharing the exact same memory.
    #[inline]
    #[must_use]
    pub fn metal_buffer(&self) -> &MetalBuffer<f32> {
        &self.buffer
    }

    /// Write full `[cols, inner_dim]` `f32` matrix into the shared surface.
    pub fn write_all_f32(&self, data: &[f32]) -> Result<()> {
        let expected = self.logical_len();
        if data.len() != expected {
            return Err(MetalError::BufferSizeMismatch {
                expected,
                actual: data.len(),
            });
        }
        if expected > 0 {
            self.surface
                .write_f32_at(0, data, self.cols, self.inner_dim);
        }
        Ok(())
    }

    /// Read full `[cols, inner_dim]` `f32` matrix out of the shared surface.
    pub fn read_all_f32(&self) -> Vec<f32> {
        let expected = self.logical_len();
        let mut out = vec![0.0f32; expected];
        if expected > 0 {
            self.surface
                .read_f32(&mut out, 0, self.cols, self.inner_dim);
        }
        out
    }

    /// Read a single [`ColumnSlice`] of `[slice.len, inner_dim]` `f32` elements.
    pub fn read_slice_f32(&self, slice: &ColumnSlice, dst: &mut [f32]) -> Result<()> {
        if slice.end() > self.cols {
            return Err(MetalError::InvalidConfig(format!(
                "slice {:?} exceeds CoExecSurface cols {}",
                slice.range(),
                self.cols
            )));
        }
        let expected = slice.element_len(self.inner_dim);
        if dst.len() != expected {
            return Err(MetalError::BufferSizeMismatch {
                expected,
                actual: dst.len(),
            });
        }
        if expected > 0 {
            self.surface
                .read_f32(dst, slice.start, slice.len, self.inner_dim);
        }
        Ok(())
    }

    /// Write a single [`ColumnSlice`] of `[slice.len, inner_dim]` `f32` elements.
    pub fn write_slice_f32(&self, slice: &ColumnSlice, data: &[f32]) -> Result<()> {
        if slice.end() > self.cols {
            return Err(MetalError::InvalidConfig(format!(
                "slice {:?} exceeds CoExecSurface cols {}",
                slice.range(),
                self.cols
            )));
        }
        let expected = slice.element_len(self.inner_dim);
        if data.len() != expected {
            return Err(MetalError::BufferSizeMismatch {
                expected,
                actual: data.len(),
            });
        }
        if expected > 0 {
            self.surface
                .write_f32_at(slice.start, data, slice.len, self.inner_dim);
        }
        Ok(())
    }
}

/// Owned Objective-C `MTLSharedEvent` handle bound dynamically via `objc2`
/// (avoiding extra feature flags on `objc2-metal`).
struct SharedEventHandle {
    raw: Retained<AnyObject>,
    supports_timed_wait: bool,
}

#[allow(unsafe_code)]
// SAFETY: Apple documents `MTLSharedEvent` as thread-safe for signaling,
// querying `signaledValue`, encoding on command buffers, and waiting across threads.
unsafe impl Send for SharedEventHandle {}
#[allow(unsafe_code)]
// SAFETY: see above.
unsafe impl Sync for SharedEventHandle {}

impl SharedEventHandle {
    fn try_new(device: &ProtocolObject<dyn MTLDevice>) -> Option<Self> {
        #[allow(unsafe_code)]
        // SAFETY: `MTLDevice` inherits `NSObjectProtocol`; querying selector support is read-only.
        let supports_new: Bool =
            unsafe { msg_send![device, respondsToSelector: sel!(newSharedEvent)] };
        if !supports_new.as_bool() {
            return None;
        }
        let raw: Option<Retained<AnyObject>> = objc2::rc::autoreleasepool(|_| {
            #[allow(unsafe_code)]
            // SAFETY: `device` confirmed `respondsToSelector:newSharedEvent`, which returns a
            // +1 owned `id<MTLSharedEvent>` or `nil`; `msg_send!` adopts it into `Retained`.
            unsafe {
                msg_send![device, newSharedEvent]
            }
        });
        let raw = raw?;
        #[allow(unsafe_code)]
        // SAFETY: `raw` is a live `MTLSharedEvent` implementing `NSObjectProtocol`.
        let supports_timed_wait: Bool = unsafe {
            msg_send![&*raw, respondsToSelector: sel!(waitUntilSignaledValue:timeoutMS:)]
        };
        Some(Self {
            raw,
            supports_timed_wait: supports_timed_wait.as_bool(),
        })
    }

    fn signaled_value(&self) -> u64 {
        #[allow(unsafe_code)]
        // SAFETY: `self.raw` is a live `MTLSharedEvent` with `@property uint64_t signaledValue`.
        unsafe {
            msg_send![&*self.raw, signaledValue]
        }
    }

    fn set_signaled_value(&self, value: u64) {
        #[allow(unsafe_code)]
        // SAFETY: `self.raw` is a live `MTLSharedEvent` with `setSignaledValue:(uint64_t)`.
        unsafe {
            let _: () = msg_send![&*self.raw, setSignaledValue: value];
        }
    }

    fn encode_signal(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>, value: u64) -> bool {
        #[allow(unsafe_code)]
        // SAFETY: `cb` is a live `MTLCommandBuffer`; checking `respondsToSelector:` ensures
        // `encodeSignalEvent:value:` is supported before passing live `MTLSharedEvent` `&*self.raw`.
        unsafe {
            let responds: Bool = msg_send![cb, respondsToSelector: sel!(encodeSignalEvent:value:)];
            if !responds.as_bool() {
                return false;
            }
            let _: () = msg_send![cb, encodeSignalEvent: &*self.raw, value: value];
            true
        }
    }

    fn encode_wait(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>, value: u64) -> bool {
        #[allow(unsafe_code)]
        // SAFETY: `cb` is a live `MTLCommandBuffer`; checking `respondsToSelector:` ensures
        // `encodeWaitForEvent:value:` is supported before passing live `MTLSharedEvent` `&*self.raw`.
        unsafe {
            let responds: Bool = msg_send![cb, respondsToSelector: sel!(encodeWaitForEvent:value:)];
            if !responds.as_bool() {
                return false;
            }
            let _: () = msg_send![cb, encodeWaitForEvent: &*self.raw, value: value];
            true
        }
    }

    fn wait_until_signaled(&self, value: u64, timeout: Duration) -> bool {
        if self.signaled_value() >= value {
            return true;
        }
        if self.supports_timed_wait {
            let timeout_ms = timeout.as_millis().min(u64::MAX as u128) as u64;
            #[allow(unsafe_code)]
            // SAFETY: `self.raw` confirmed `respondsToSelector:waitUntilSignaledValue:timeoutMS:`
            // at creation; selector takes `(uint64_t, uint64_t)` and returns `BOOL`.
            let ok: Bool = unsafe {
                msg_send![&*self.raw, waitUntilSignaledValue: value, timeoutMS: timeout_ms]
            };
            return ok.as_bool();
        }
        // Fallback polling for macOS < 15 where `waitUntilSignaledValue:timeoutMS:` is absent.
        let deadline = Instant::now() + timeout;
        while self.signaled_value() < value {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }
}

/// Synchronized handoff fence between ANE and Metal GPU.
///
/// Uses `MTLSharedEvent` when available and permitted by [`SyncPreference`],
/// transparently falling back to command-buffer completion + host condvar
/// synchronization otherwise.
pub struct CoExecFence {
    shared_event: Option<SharedEventHandle>,
    next_ticket: AtomicU64,
    cpu_state: (Mutex<u64>, Condvar),
}

impl std::fmt::Debug for CoExecFence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoExecFence")
            .field("mode", &self.mode())
            .field("signaled_value", &self.signaled_value())
            .finish()
    }
}

impl CoExecFence {
    /// Construct a fence for `ctx`, respecting `preference`.
    #[must_use]
    pub fn new(ctx: &MetalContext, preference: SyncPreference) -> Self {
        let shared_event = match preference {
            SyncPreference::Auto => SharedEventHandle::try_new(ctx.device()),
            SyncPreference::ForceCpuFence => None,
        };
        Self {
            shared_event,
            next_ticket: AtomicU64::new(1),
            cpu_state: (Mutex::new(0), Condvar::new()),
        }
    }

    /// Resolved synchronization mode for this fence.
    #[inline]
    #[must_use]
    pub fn mode(&self) -> SyncMode {
        if self.shared_event.is_some() {
            SyncMode::SharedEvent
        } else {
            SyncMode::CpuFence
        }
    }

    /// Allocate the next monotonically increasing handoff ticket (`>= 1`).
    #[inline]
    #[must_use]
    pub fn next_ticket(&self) -> u64 {
        self.next_ticket.fetch_add(1, Ordering::Relaxed)
    }

    /// Current signaled ticket value observed on this fence.
    #[must_use]
    pub fn signaled_value(&self) -> u64 {
        let cpu_val = *self.cpu_state.0.lock().unwrap_or_else(|e| e.into_inner());
        match &self.shared_event {
            Some(ev) => ev.signaled_value().max(cpu_val),
            None => cpu_val,
        }
    }

    /// Encode a GPU-side signal for `ticket` on `cb` (must be called after all
    /// command encoders on `cb` have ended and before `cb.commit()`).
    ///
    /// Returns `true` if a hardware `MTLSharedEvent` signal was encoded, or
    /// `false` if the caller should rely on the CPU/command-buffer fallback.
    pub fn encode_signal_on_command_buffer(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        ticket: u64,
    ) -> bool {
        match &self.shared_event {
            Some(ev) => ev.encode_signal(cb, ticket),
            None => false,
        }
    }

    /// Encode a GPU-side wait for `ticket` on `cb` (e.g. waiting for an ANE
    /// host-signaled stage before the GPU reads shared output).
    pub fn encode_wait_on_command_buffer(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        ticket: u64,
    ) -> bool {
        match &self.shared_event {
            Some(ev) => ev.encode_wait(cb, ticket),
            None => false,
        }
    }

    /// Signal `ticket` from the host / ANE thread.
    pub fn signal_host(&self, ticket: u64) {
        if let Some(ref ev) = self.shared_event {
            if ev.signaled_value() < ticket {
                ev.set_signaled_value(ticket);
            }
        }
        let (lock, cvar) = &self.cpu_state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if *guard < ticket {
            *guard = ticket;
            cvar.notify_all();
        }
    }

    /// Wait until `ticket` is signaled, using `MTLSharedEvent` when encoded on
    /// `cb`, or falling back safely to `cb.waitUntilCompleted()` / host condvar.
    pub fn wait_for_handoff(
        &self,
        ticket: u64,
        timeout: Duration,
        cb: Option<&ProtocolObject<dyn MTLCommandBuffer>>,
        gpu_event_encoded: bool,
    ) -> Result<()> {
        if gpu_event_encoded && let Some(ref ev) = self.shared_event {
            if !ev.wait_until_signaled(ticket, timeout) {
                return Err(MetalError::GpuTimeout {
                    operation_id: ticket,
                    timeout,
                });
            }
            if let Some(cb) = cb {
                cb.waitUntilCompleted();
                if let Some(error) = cb.error() {
                    return Err(MetalError::ExecutionFailed(error.to_string()));
                }
            }
            self.signal_host(ticket);
            return Ok(());
        }

        if let Some(cb) = cb {
            cb.waitUntilCompleted();
            if let Some(error) = cb.error() {
                return Err(MetalError::ExecutionFailed(error.to_string()));
            }
            self.signal_host(ticket);
            return Ok(());
        }

        let (lock, cvar) = &self.cpu_state;
        let deadline = Instant::now() + timeout;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *guard < ticket {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return Err(MetalError::GpuTimeout {
                    operation_id: ticket,
                    timeout,
                });
            };
            let (next_guard, wait_res) = cvar
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if wait_res.timed_out() && *guard < ticket {
                return Err(MetalError::GpuTimeout {
                    operation_id: ticket,
                    timeout,
                });
            }
        }
        Ok(())
    }
}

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

    /// Wrap an existing page-aligned [`IoSurface`] as a zero-copy `MetalBuffer<f32>`.
    pub fn wrap_iosurface_no_copy(
        &self,
        surface: &IoSurface,
        read_only: bool,
    ) -> Result<MetalBuffer<f32>> {
        surface.as_metal_buffer_no_copy::<f32>(&self.ctx, read_only)
    }

    /// Execute column-sliced prefill concurrently across ANE and Metal GPU over
    /// zero-copy shared surfaces (`input` and `output`).
    ///
    /// - `ane_fn` executes every [`CoExecBackend::Ane`] slice using `input.surface()`
    ///   and `output.surface()`.
    /// - `gpu_fn` encodes Metal commands for every [`CoExecBackend::Gpu`] slice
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

        let total_start = Instant::now();
        let total_cols = input.cols();
        let plan = self.split_columns(total_cols);
        plan.validate()?;

        if total_cols == 0 || input.inner_dim() == 0 {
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
                        gpu_fn(
                            ctx,
                            &cb,
                            input.metal_buffer(),
                            output.metal_buffer(),
                            gpu_slices_ref,
                        )?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLBlitCommandEncoder, MTLCommandEncoder};

    #[test]
    fn split_columns_zero_drop_across_edge_sizes_and_odd_widths() {
        let widths = [
            0usize, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
            383, 513, 1025,
        ];
        let slice_widths = [1usize, 16, 64, 128, 256];
        let fractions = [0.0f32, 0.25, 0.5, 0.75, 1.0];

        for &total_cols in &widths {
            for &slice_width in &slice_widths {
                for &ane_fraction in &fractions {
                    let cfg = CoExecConfig {
                        slice_width,
                        ane_fraction,
                        min_ane_width: DEFAULT_MIN_ANE_WIDTH,
                        split_alignment: DEFAULT_SPLIT_ALIGNMENT,
                        ..CoExecConfig::default()
                    };
                    let plan = split_columns(total_cols, &cfg);
                    plan.validate().unwrap_or_else(|e| {
                        panic!(
                            "invalid plan for total_cols={total_cols}, slice_width={slice_width}, ane_fraction={ane_fraction}: {e}"
                        )
                    });
                    assert_eq!(plan.ane_cols + plan.gpu_cols, total_cols);

                    // Verify every single column index appears exactly once.
                    let mut seen = vec![0u8; total_cols];
                    for slice in &plan.slices {
                        assert!(slice.len >= 1 && slice.len <= slice_width);
                        for col in slice.range() {
                            seen[col] += 1;
                        }
                    }
                    assert!(
                        seen.iter().all(|&c| c == 1),
                        "column drop or duplicate for total_cols={total_cols}, slice_width={slice_width}, frac={ane_fraction}"
                    );
                }
            }
        }
    }

    #[test]
    fn split_columns_default_128_and_tuned_shape_behavior() {
        assert_eq!(CoExecConfig::default().slice_width, 128);

        let tuned_wide = CoExecConfig::tuned_for_shape(4096, 512);
        assert_eq!(tuned_wide.slice_width, 256);

        let tuned_deep = CoExecConfig::tuned_for_shape(1024, 4096);
        assert_eq!(tuned_deep.slice_width, 128);
        assert!(tuned_deep.ane_fraction < 0.5);

        // 129 columns with slice_width=128 splits across ANE & GPU cleanly with zero drop.
        let plan_129 = split_columns(129, &CoExecConfig::default());
        plan_129.validate().unwrap();
        assert_eq!(plan_129.ane_cols + plan_129.gpu_cols, 129);
        assert!(plan_129.ane_cols > 0);
        assert!(plan_129.gpu_cols > 0);
        assert!(plan_129.slices.iter().all(|s| s.len <= 128));

        // 1 column routes entirely to GPU (< min_ane_width) without dropping.
        let plan_1 = split_columns(1, &CoExecConfig::default());
        plan_1.validate().unwrap();
        assert_eq!(plan_1.ane_cols, 0);
        assert_eq!(plan_1.gpu_cols, 1);
        assert_eq!(plan_1.slices.len(), 1);
        assert_eq!(plan_1.slices[0].target, CoExecBackend::Gpu);
    }

    #[test]
    fn zero_copy_coexec_surface_shares_unified_memory_pointer() {
        let ctx = MetalContext::global().expect("MetalContext initialization");
        let exec = AneGpuCoExecutor::with_default_config(ctx);

        let surface = exec.alloc_shared_surface(129, 32, false).unwrap();
        let iosurface_ptr = surface.surface().with_fp16(|s| s.as_ptr().cast::<f32>());
        assert_eq!(surface.metal_buffer().as_slice().as_ptr(), iosurface_ptr);

        let data: Vec<f32> = (0..129 * 32).map(|i| (i as f32) * 0.125 - 10.0).collect();
        surface.write_all_f32(&data).unwrap();
        assert_eq!(&surface.metal_buffer().as_slice()[..data.len()], &data[..]);
        assert_eq!(surface.read_all_f32(), data);
    }

    #[test]
    fn concurrent_coexec_shared_event_and_cpu_fence_fallback_parity() {
        let ctx = MetalContext::global().expect("MetalContext initialization");
        // inner_dim = 32 f32s = 128 bytes per column so every column boundary
        // aligns cleanly to Apple Silicon's 128-byte cache line even for odd widths.
        let inner_dim = 32usize;

        for &total_cols in &[1usize, 127, 128, 129, 257] {
            let input_data: Vec<f32> = (0..total_cols * inner_dim)
                .map(|i| ((i as f32) * 0.03125).sin() * 4.0 + 1.0)
                .collect();

            let mut outputs: Vec<(SyncMode, Vec<f32>)> = Vec::new();
            for pref in [SyncPreference::Auto, SyncPreference::ForceCpuFence] {
                let cfg = CoExecConfig {
                    slice_width: 128,
                    ane_fraction: 0.5,
                    min_ane_width: 32,
                    split_alignment: 16,
                    sync_preference: pref,
                    handoff_timeout: Duration::from_secs(10),
                };
                let exec = AneGpuCoExecutor::new(Arc::clone(&ctx), cfg);
                if pref == SyncPreference::ForceCpuFence {
                    assert_eq!(exec.sync_mode(), SyncMode::CpuFence);
                }

                let input = exec
                    .alloc_shared_surface(total_cols, inner_dim, true)
                    .unwrap();
                let output = exec
                    .alloc_shared_surface(total_cols, inner_dim, false)
                    .unwrap();
                input.write_all_f32(&input_data).unwrap();
                output
                    .write_all_f32(&vec![-999.0f32; total_cols * inner_dim])
                    .unwrap();

                let report = exec
                    .execute_column_sliced(
                        &input,
                        &output,
                        |inp, out, ane_slices| {
                            let mut scratch = Vec::new();
                            for slice in ane_slices {
                                let n = slice.element_len(inner_dim);
                                scratch.resize(n, 0.0);
                                inp.read_slice_f32(slice, &mut scratch)?;
                                out.write_slice_f32(slice, &scratch)?;
                            }
                            Ok(())
                        },
                        |_ctx, cb, in_buf, out_buf, gpu_slices| {
                            let blit = cb
                                .blitCommandEncoder()
                                .ok_or(MetalError::EncoderCreation)?;
                            for slice in gpu_slices {
                                let byte_off = slice.byte_offset_f32(inner_dim);
                                let byte_len = slice.byte_len_f32(inner_dim);
                                #[allow(unsafe_code)]
                                // SAFETY: `slice` bounds were validated against `input`/`output`
                                // `[total_cols, inner_dim]` shapes; both buffers are page-aligned
                                // allocations >= `total_cols * inner_dim * 4` bytes.
                                unsafe {
                                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                                        in_buf.metal_buffer(),
                                        byte_off,
                                        out_buf.metal_buffer(),
                                        byte_off,
                                        byte_len,
                                    );
                                }
                            }
                            blit.endEncoding();
                            Ok(())
                        },
                    )
                    .unwrap();

                assert_eq!(report.plan.total_cols, total_cols);
                assert!(report.handoff_ticket >= 1);
                assert!(exec.fence().signaled_value() >= report.handoff_ticket);

                let got = output.read_all_f32();
                assert_eq!(
                    got, input_data,
                    "coexec output mismatch for total_cols={total_cols}, mode={:?}",
                    report.sync_mode
                );
                outputs.push((report.sync_mode, got));
            }

            // SharedEvent (or Auto) and ForceCpuFence must match bit-for-bit.
            assert_eq!(
                outputs[0].1, outputs[1].1,
                "Auto ({:?}) vs CpuFence parity failed for total_cols={total_cols}",
                outputs[0].0
            );
        }
    }
}
