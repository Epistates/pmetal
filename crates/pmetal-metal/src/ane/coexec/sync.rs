use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{msg_send, sel};
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLDevice};

use crate::ane::iosurface::IoSurface;
use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::error::{MetalError, Result};

use super::plan::{ColumnSlice, SyncMode, SyncPreference};

enum CoExecBuffer {
    F32(MetalBuffer<f32>),
    F16(MetalBuffer<u16>),
}

/// Zero-copy unified-memory matrix shared between ANE ([`IoSurface`]) and Metal
/// GPU ([`MetalBuffer<f32>`] or [`MetalBuffer<u16>`] for `f16` bits).
///
/// The backing allocation is page-aligned (`APPLE_PAGE_SIZE`, 16 KiB) so even
/// small or odd matrix dimensions (`total_cols = 1`, `127`, `129`, etc.) wrap
/// cleanly via [`IoSurface::as_metal_buffer_no_copy`] with identical virtual
/// addresses on both sides.
pub struct CoExecSurface {
    /// Zero-copy `MetalBuffer` wrapping `surface`.
    /// Declared before `surface` so Metal releases its handle first on drop.
    buffer: CoExecBuffer,
    /// Underlying page-aligned `IOSurface` passed to ANE kernels.
    surface: IoSurface,
    /// Number of columns (channel axis `C` of `[C, S]`).
    cols: usize,
    /// Number of elements per column (spatial axis `S` of `[C, S]`).
    inner_dim: usize,
    /// Whether the Metal buffer view was created read-only.
    read_only: bool,
    /// Set if a handoff timed out so callers cannot silently reuse this surface.
    poisoned: AtomicBool,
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
        #[allow(unsafe_code)]
        // SAFETY: `CoExecSurface` owns both `buffer` and `surface` and enforces
        // disjoint ANE/GPU column slices plus handoff synchronization and
        // poison quarantine across all callers.
        let buffer = unsafe { surface.as_metal_buffer_no_copy::<f32>(ctx, read_only)? };
        Ok(Self {
            buffer: CoExecBuffer::F32(buffer),
            surface,
            cols,
            inner_dim,
            read_only,
            poisoned: AtomicBool::new(false),
        })
    }

    /// Allocate a zero-copy 16-KiB page-aligned `[cols, inner_dim]` `f16`
    /// (backed by `MetalBuffer<u16>`) shared surface.
    pub fn new_f16(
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
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| {
                MetalError::InvalidConfig(format!(
                    "CoExecSurface byte size overflow: {logical_elems} f16 elements"
                ))
            })?;
        let surface = IoSurface::new_page_aligned(logical_bytes.max(std::mem::size_of::<u16>()))?;
        #[allow(unsafe_code)]
        // SAFETY: `CoExecSurface` owns both `buffer` and `surface` and enforces
        // disjoint ANE/GPU column slices plus handoff synchronization and
        // poison quarantine across all callers.
        let buffer = unsafe { surface.as_metal_buffer_no_copy::<u16>(ctx, read_only)? };
        Ok(Self {
            buffer: CoExecBuffer::F16(buffer),
            surface,
            cols,
            inner_dim,
            read_only,
            poisoned: AtomicBool::new(false),
        })
    }

    /// Whether this surface stores `f16`/`u16` elements.
    #[inline]
    #[must_use]
    pub fn is_f16(&self) -> bool {
        matches!(self.buffer, CoExecBuffer::F16(_))
    }

    /// Element width in bytes (`4` for `f32`, `2` for `f16`).
    #[inline]
    #[must_use]
    pub fn elem_bytes(&self) -> usize {
        match self.buffer {
            CoExecBuffer::F32(_) => std::mem::size_of::<f32>(),
            CoExecBuffer::F16(_) => std::mem::size_of::<u16>(),
        }
    }

    /// Whether this surface was quarantined after a GPU handoff timeout.
    #[inline]
    #[must_use]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub(crate) fn mark_poisoned(&self) {
        self.poisoned.store(true, Ordering::Release);
    }

    fn ensure_not_poisoned(&self) -> Result<()> {
        if self.is_poisoned() {
            return Err(MetalError::ExecutionFailed(
                "CoExecSurface quarantined after GPU handoff timeout".to_string(),
            ));
        }
        Ok(())
    }

    fn ensure_writable(&self) -> Result<()> {
        if self.read_only {
            return Err(MetalError::InvalidConfig(
                "cannot write to read-only CoExecSurface".to_string(),
            ));
        }
        Ok(())
    }

    fn ensure_f32(&self) -> Result<()> {
        if !matches!(self.buffer, CoExecBuffer::F32(_)) {
            return Err(MetalError::UnsupportedDtype(
                "CoExecSurface is f16; cannot perform f32 access".to_string(),
            ));
        }
        Ok(())
    }

    fn ensure_f16(&self) -> Result<()> {
        if !matches!(self.buffer, CoExecBuffer::F16(_)) {
            return Err(MetalError::UnsupportedDtype(
                "CoExecSurface is f32; cannot perform f16 access".to_string(),
            ));
        }
        Ok(())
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

    /// Total logical elements (`cols * inner_dim`).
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
    ///
    /// # Panics
    /// Panics if called on an `f16` surface created via [`Self::new_f16`]. Use
    /// [`Self::metal_buffer_f32`], [`Self::metal_buffer_f16`], or
    /// [`Self::raw_metal_buffer`] when the dtype is dynamic.
    #[inline]
    #[must_use]
    pub fn metal_buffer(&self) -> &MetalBuffer<f32> {
        match &self.buffer {
            CoExecBuffer::F32(buf) => buf,
            CoExecBuffer::F16(_) => {
                panic!(
                    "CoExecSurface::metal_buffer called on f16 surface; use metal_buffer_f16 or raw_metal_buffer"
                )
            }
        }
    }

    /// Borrow the zero-copy `MetalBuffer<f32>` if this is an `f32` surface.
    #[inline]
    #[must_use]
    pub fn metal_buffer_f32(&self) -> Option<&MetalBuffer<f32>> {
        match &self.buffer {
            CoExecBuffer::F32(buf) => Some(buf),
            CoExecBuffer::F16(_) => None,
        }
    }

    /// Borrow the zero-copy `MetalBuffer<u16>` if this is an `f16` surface.
    #[inline]
    #[must_use]
    pub fn metal_buffer_f16(&self) -> Option<&MetalBuffer<u16>> {
        match &self.buffer {
            CoExecBuffer::F32(_) => None,
            CoExecBuffer::F16(buf) => Some(buf),
        }
    }

    /// Borrow the underlying untyped `MTLBuffer` regardless of element dtype.
    #[inline]
    #[must_use]
    pub fn raw_metal_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        match &self.buffer {
            CoExecBuffer::F32(buf) => buf.metal_buffer(),
            CoExecBuffer::F16(buf) => buf.metal_buffer(),
        }
    }

    /// Write full `[cols, inner_dim]` `f32` matrix into the shared surface.
    pub fn write_all_f32(&self, data: &[f32]) -> Result<()> {
        self.ensure_not_poisoned()?;
        self.ensure_writable()?;
        self.ensure_f32()?;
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
    pub fn read_all_f32(&self) -> Result<Vec<f32>> {
        self.ensure_not_poisoned()?;
        self.ensure_f32()?;
        let expected = self.logical_len();
        let mut out = vec![0.0f32; expected];
        if expected > 0 {
            self.surface
                .read_f32(&mut out, 0, self.cols, self.inner_dim);
        }
        Ok(out)
    }

    /// Write full `[cols, inner_dim]` raw `f16` bits (`u16`) into the shared surface.
    pub fn write_all_f16(&self, data: &[u16]) -> Result<()> {
        self.ensure_not_poisoned()?;
        self.ensure_writable()?;
        self.ensure_f16()?;
        let expected = self.logical_len();
        if data.len() != expected {
            return Err(MetalError::BufferSizeMismatch {
                expected,
                actual: data.len(),
            });
        }
        if expected > 0 {
            self.surface.with_fp16_mut(|dst| {
                dst[..expected].copy_from_slice(data);
            });
        }
        Ok(())
    }

    /// Read full `[cols, inner_dim]` raw `f16` bits (`u16`) out of the shared surface.
    pub fn read_all_f16(&self) -> Result<Vec<u16>> {
        self.ensure_not_poisoned()?;
        self.ensure_f16()?;
        let expected = self.logical_len();
        let mut out = vec![0u16; expected];
        if expected > 0 {
            self.surface.with_fp16(|src| {
                out.copy_from_slice(&src[..expected]);
            });
        }
        Ok(out)
    }

    /// Read a single [`ColumnSlice`] of `[slice.len, inner_dim]` `f32` elements.
    pub fn read_slice_f32(&self, slice: &ColumnSlice, dst: &mut [f32]) -> Result<()> {
        self.ensure_not_poisoned()?;
        self.ensure_f32()?;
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
        self.ensure_not_poisoned()?;
        self.ensure_writable()?;
        self.ensure_f32()?;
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

    /// Read a single [`ColumnSlice`] of `[slice.len, inner_dim]` raw `f16` bits (`u16`).
    pub fn read_slice_f16(&self, slice: &ColumnSlice, dst: &mut [u16]) -> Result<()> {
        self.ensure_not_poisoned()?;
        self.ensure_f16()?;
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
            let offset = slice.element_offset(self.inner_dim);
            self.surface.with_fp16(|src| {
                dst.copy_from_slice(&src[offset..offset + expected]);
            });
        }
        Ok(())
    }

    /// Write a single [`ColumnSlice`] of `[slice.len, inner_dim]` raw `f16` bits (`u16`).
    pub fn write_slice_f16(&self, slice: &ColumnSlice, data: &[u16]) -> Result<()> {
        self.ensure_not_poisoned()?;
        self.ensure_writable()?;
        self.ensure_f16()?;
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
            let offset = slice.element_offset(self.inner_dim);
            self.surface.with_fp16_mut(|dst| {
                dst[offset..offset + expected].copy_from_slice(data);
            });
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
        // Passive exponential-backoff wait for macOS < 15 where
        // `waitUntilSignaledValue:timeoutMS:` is absent (never busy-spins).
        passive_wait_until(Instant::now() + timeout, || self.signaled_value() >= value)
    }
}

/// Passive bounded wait with exponential sleep backoff (`50 µs -> 1 ms`).
///
/// Never uses `std::thread::yield_now()` busy-spinning so the CPU never steals
/// unified SoC power or throttles Metal GPU clocks.
fn passive_wait_until(deadline: Instant, mut ready: impl FnMut() -> bool) -> bool {
    if ready() {
        return true;
    }
    let mut backoff = Duration::from_micros(50);
    const MAX_BACKOFF: Duration = Duration::from_millis(1);
    loop {
        let now = Instant::now();
        if now >= deadline {
            return ready();
        }
        let sleep_for = backoff.min(deadline.saturating_duration_since(now));
        std::thread::sleep(sleep_for);
        if ready() {
            return true;
        }
        backoff = (backoff * 2).min(MAX_BACKOFF);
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
    /// `cb`, or falling back safely to passive command-buffer / host condvar
    /// waits (zero CPU spin).
    pub fn wait_for_handoff(
        &self,
        ticket: u64,
        timeout: Duration,
        cb: Option<&ProtocolObject<dyn MTLCommandBuffer>>,
        gpu_event_encoded: bool,
    ) -> Result<()> {
        if gpu_event_encoded && let Some(ref ev) = self.shared_event {
            if !ev.wait_until_signaled(ticket, timeout) {
                // Passive bounded grace wait only — never busy-spin and never
                // call `cb.waitUntilCompleted()` indefinitely after timeout.
                // Any surface sharing this handoff is poisoned/quarantined by
                // `AneGpuCoExecutor` on `MetalError::GpuTimeout`.
                if let Some(cb) = cb
                    && matches!(
                        cb.status(),
                        MTLCommandBufferStatus::Committed | MTLCommandBufferStatus::Scheduled
                    )
                {
                    let _ = passive_wait_until(Instant::now() + Duration::from_millis(50), || {
                        !matches!(
                            cb.status(),
                            MTLCommandBufferStatus::Committed | MTLCommandBufferStatus::Scheduled
                        )
                    });
                }
                return Err(MetalError::GpuTimeout {
                    operation_id: ticket,
                    timeout,
                });
            }
            if let Some(cb) = cb {
                // Event already signaled completion; passive bounded check then error check.
                let poll_deadline = Instant::now() + timeout.max(Duration::from_millis(50));
                let completed = passive_wait_until(poll_deadline, || {
                    matches!(
                        cb.status(),
                        MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                    )
                });
                if !completed {
                    return Err(MetalError::GpuTimeout {
                        operation_id: ticket,
                        timeout,
                    });
                }
                if let Some(error) = cb.error() {
                    return Err(MetalError::ExecutionFailed(error.to_string()));
                }
            }
            self.signal_host(ticket);
            return Ok(());
        }

        if let Some(cb) = cb {
            let completed = passive_wait_until(Instant::now() + timeout, || {
                matches!(
                    cb.status(),
                    MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                )
            });
            if !completed {
                return Err(MetalError::GpuTimeout {
                    operation_id: ticket,
                    timeout,
                });
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_only_surface_rejects_writes_without_panicking() {
        let Ok(ctx) = MetalContext::global() else {
            return;
        };
        let surface = CoExecSurface::new_f32(&ctx, 2, 4, true).expect("allocate read-only surface");
        let data = vec![1.0f32; 8];
        let err = surface
            .write_all_f32(&data)
            .expect_err("write_all_f32 must reject read-only surface");
        assert!(
            matches!(err, MetalError::InvalidConfig(_)),
            "expected InvalidConfig, got {err:?}"
        );
        let slice = ColumnSlice {
            slice_index: 0,
            start: 0,
            len: 1,
            target: super::super::plan::CoExecBackend::Gpu,
        };
        let slice_err = surface
            .write_slice_f32(&slice, &data[..4])
            .expect_err("write_slice_f32 must reject read-only surface");
        assert!(
            matches!(slice_err, MetalError::InvalidConfig(_)),
            "expected InvalidConfig, got {slice_err:?}"
        );
    }
}
