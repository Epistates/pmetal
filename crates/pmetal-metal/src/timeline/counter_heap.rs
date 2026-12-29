//! Runtime-gated Metal 4 `MTL4CounterHeap` capability detection and tick conversion.
//!
//! Probes Metal 4 counter-heap availability using safe Objective-C runtime
//! selector reflection (`NSObjectProtocol::respondsToSelector`) without
//! hard-linking any macOS 26 symbols. Falls back cleanly to Metal 3
//! `MTLCommandBuffer` GPU timestamps on M1–M4 hardware and to monotonic host
//! timing when Metal is unavailable.

use std::borrow::Cow;
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Bool, ProtocolObject};
use objc2::{msg_send, sel};
use objc2_foundation::{NSError, NSObjectProtocol};
use objc2_metal::{MTLCommandQueue, MTLDevice};
use serde::{Deserialize, Serialize};

use crate::context::{CommandQueueExt, MetalContext};
use crate::error::{MetalError, Result};
use crate::timeline::TimelineProfiler;

/// Legacy minimum Apple Silicon GPU architecture generation (`applegpu_g17*`, M5).
///
/// Retained for backwards compatibility with callers inspecting the constant.
/// Runtime gating in [`detect_counter_backend_for_context`] and
/// [`Metal4CounterHeap::try_new`] now checks `ctx.supports_metal4()` directly
/// (`MTLGPUFamily::Metal4` = `5002`) so all Metal 4-capable GPUs can use
/// `MTL4CounterHeap`.
pub const METAL4_COUNTER_HEAP_MIN_GEN: u32 = 17;

/// GPU timestamp/counter backend selected at runtime for timeline profiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuCounterBackend {
    /// Metal 4 `MTL4CounterHeap` hardware timestamp counters (Apple M5+ / macOS 26+).
    Metal4CounterHeap,
    /// Metal 3 `MTLCommandBuffer::GPUStartTime` / `GPUEndTime` timestamps (M1–M4).
    MetalCommandBufferTimestamps,
    /// Host monotonic [`Instant`] fallback when GPU timestamps are unavailable.
    HostMonotonicFallback,
}

impl GpuCounterBackend {
    /// Whether this backend can supply hardware GPU timestamp deltas.
    #[inline]
    #[must_use]
    pub fn supports_gpu_timestamps(self) -> bool {
        !matches!(self, Self::HostMonotonicFallback)
    }

    /// Whether this backend uses Metal 4 `MTL4CounterHeap` sampling.
    #[inline]
    #[must_use]
    pub fn is_metal4(self) -> bool {
        matches!(self, Self::Metal4CounterHeap)
    }
}

/// Pure decision function resolving the active [`GpuCounterBackend`] from
/// `supports_metal4` (`MTLGPUFamily::Metal4` = `5002`) and runtime selector
/// capability flags.
#[must_use]
pub fn resolve_counter_backend(
    supports_metal4: bool,
    supports_metal4_counter_heap: bool,
    supports_cmd_buf_timestamps: bool,
) -> GpuCounterBackend {
    if supports_metal4 && supports_metal4_counter_heap {
        GpuCounterBackend::Metal4CounterHeap
    } else if supports_cmd_buf_timestamps {
        GpuCounterBackend::MetalCommandBufferTimestamps
    } else {
        GpuCounterBackend::HostMonotonicFallback
    }
}

/// Detect the GPU counter backend supported by an initialized [`MetalContext`].
///
/// Gates Metal 4 counter heaps on [`MetalContext::supports_metal4`] plus
/// Objective-C runtime selector reflection (`respondsToSelector:`), without
/// linking macOS 26 symbols.
#[must_use]
pub fn detect_counter_backend_for_context(ctx: &MetalContext) -> GpuCounterBackend {
    let supports_metal4_counter_heap = device_supports_metal4_counter_heap(ctx.device());
    let supports_cmd_buf_timestamps = command_queue_supports_timestamps(ctx.command_queue());
    resolve_counter_backend(
        ctx.supports_metal4(),
        supports_metal4_counter_heap,
        supports_cmd_buf_timestamps,
    )
}

/// Detect the best GPU counter backend available on the current host.
///
/// Returns [`GpuCounterBackend::Metal4CounterHeap`] on Apple M5+ GPUs running
/// a Metal 4 runtime that responds to `newCounterHeapWithDescriptor:error:`,
/// [`GpuCounterBackend::MetalCommandBufferTimestamps`] on Metal 3 (M1–M4)
/// devices, or [`GpuCounterBackend::HostMonotonicFallback`] if no Metal
/// context is available.
#[must_use]
pub fn detect_counter_backend() -> GpuCounterBackend {
    if !MetalContext::device_available() {
        return GpuCounterBackend::HostMonotonicFallback;
    }
    match MetalContext::global() {
        Ok(ctx) => detect_counter_backend_for_context(&ctx),
        Err(_) => GpuCounterBackend::HostMonotonicFallback,
    }
}

fn device_supports_metal4_counter_heap(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    device.respondsToSelector(sel!(newCounterHeapWithDescriptor:error:))
}

fn command_queue_supports_timestamps(queue: &ProtocolObject<dyn MTLCommandQueue>) -> bool {
    queue.new_command_buffer().is_ok_and(|cb| {
        cb.respondsToSelector(sel!(GPUStartTime)) && cb.respondsToSelector(sel!(GPUEndTime))
    })
}

/// Real Metal 4 `MTL4CounterHeap` wrapper created dynamically via Objective-C
/// runtime reflection (zero hard-linked macOS 26 symbols).
///
/// Falls back cleanly (returns `Ok(None)`) when running on Metal 3 (M1–M4) or
/// if the runtime lacks `MTL4CounterHeapDescriptor` / `newCounterHeapWithDescriptor:error:`.
pub struct Metal4CounterHeap {
    raw: Retained<AnyObject>,
    capacity: usize,
    entry_size: usize,
}

#[allow(unsafe_code)]
// SAFETY: `MTL4CounterHeap` is a GPU-backed counter resource whose resolved
// sample reads synchronize via the Metal runtime API.
unsafe impl Send for Metal4CounterHeap {}
#[allow(unsafe_code)]
// SAFETY: see above.
unsafe impl Sync for Metal4CounterHeap {}

impl Metal4CounterHeap {
    /// Attempt to allocate a timestamp `MTL4CounterHeap` with `capacity` slots
    /// on `ctx`. Returns `Ok(None)` when Metal 4 counter heaps are unavailable.
    pub fn try_new(ctx: &MetalContext, capacity: usize) -> Result<Option<Self>> {
        if capacity == 0
            || !ctx.supports_metal4()
            || !device_supports_metal4_counter_heap(ctx.device())
        {
            return Ok(None);
        }
        let Some(desc_cls) = AnyClass::get(c"MTL4CounterHeapDescriptor") else {
            return Ok(None);
        };
        let entry_size = Self::query_entry_size(ctx.device());
        let raw = objc2::rc::autoreleasepool(|_| -> Result<Option<Retained<AnyObject>>> {
            #[allow(unsafe_code)]
            // SAFETY: `desc_cls` is verified present via `AnyClass::get`;
            // checks selectors before invoking `setType:`, `setCount:`, and
            // `newCounterHeapWithDescriptor:error:`.
            unsafe {
                let desc: Option<Retained<AnyObject>> = msg_send![desc_cls, new];
                let Some(desc) = desc else {
                    return Ok(None);
                };
                let has_type: Bool = msg_send![&*desc, respondsToSelector: sel!(setType:)];
                let has_count: Bool = msg_send![&*desc, respondsToSelector: sel!(setCount:)];
                if !has_type.as_bool() || !has_count.as_bool() {
                    return Ok(None);
                }
                // MTL4CounterHeapTypeTimestamp = 1 (0 is MTL4CounterHeapTypeInvalid)
                let _: () = msg_send![&*desc, setType: 1isize];
                let _: () = msg_send![&*desc, setCount: capacity];
                let mut error: *mut NSError = std::ptr::null_mut();
                let heap: Option<Retained<AnyObject>> = msg_send![
                    ctx.device(),
                    newCounterHeapWithDescriptor: &*desc,
                    error: &mut error
                ];
                if let Some(heap) = heap {
                    Ok(Some(heap))
                } else if !error.is_null() {
                    let msg: Retained<objc2_foundation::NSString> =
                        msg_send![error, localizedDescription];
                    Err(MetalError::ExecutionFailed(format!(
                        "newCounterHeapWithDescriptor failed: {msg}"
                    )))
                } else {
                    Ok(None)
                }
            }
        })?;
        Ok(raw.map(|raw| Self {
            raw,
            capacity,
            entry_size,
        }))
    }

    /// Query `device.sizeOfCounterHeapEntry:(MTL4CounterHeapTypeTimestamp)` if
    /// supported, defaulting to `size_of::<u64>()` (8 bytes).
    fn query_entry_size(device: &ProtocolObject<dyn MTLDevice>) -> usize {
        if !device.respondsToSelector(sel!(sizeOfCounterHeapEntry:)) {
            return std::mem::size_of::<u64>();
        }
        #[allow(unsafe_code)]
        // SAFETY: selector verified above; `1isize` is `MTL4CounterHeapTypeTimestamp`.
        let sz: usize = unsafe { msg_send![device, sizeOfCounterHeapEntry: 1isize] };
        if sz >= std::mem::size_of::<u64>() {
            sz
        } else {
            std::mem::size_of::<u64>()
        }
    }

    /// Number of counter slots allocated in this heap.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Byte size of each timestamp entry reported by
    /// `MTLDevice::sizeOfCounterHeapEntry:`.
    #[inline]
    #[must_use]
    pub fn entry_size(&self) -> usize {
        self.entry_size
    }

    /// Invalidate counter entries in `range` immediately on the CPU timeline
    /// (`invalidateCounterRange:`). Invalidated entries resolve to `0`.
    ///
    /// Callers must ensure the heap is not currently in use on the GPU.
    pub fn invalidate_range(&self, range: std::ops::Range<usize>) {
        if range.start >= range.end || range.end > self.capacity {
            return;
        }
        let ns_range = objc2_foundation::NSRange::new(range.start, range.end - range.start);
        objc2::rc::autoreleasepool(|_| {
            #[allow(unsafe_code)]
            // SAFETY: selector presence verified before calling `invalidateCounterRange:`.
            unsafe {
                let has_inv: Bool =
                    msg_send![&*self.raw, respondsToSelector: sel!(invalidateCounterRange:)];
                if has_inv.as_bool() {
                    let _: () = msg_send![&*self.raw, invalidateCounterRange: ns_range];
                }
            }
        });
    }

    /// Raw Objective-C `MTL4CounterHeap` object pointer for command-buffer encoding.
    #[inline]
    #[must_use]
    pub fn as_objc_object(&self) -> &AnyObject {
        &self.raw
    }

    /// Resolve timestamp counter ticks in `range` from the heap into a `Vec<u64>`.
    ///
    /// Returns `None` if `range` is out of bounds or the runtime does not expose
    /// `resolveCounterRange:` returning an `NSData` payload.
    pub fn resolve_timestamps(&self, range: std::ops::Range<usize>) -> Option<Vec<u64>> {
        if range.start > range.end || range.end > self.capacity {
            return None;
        }
        let len = range.end - range.start;
        if len == 0 {
            return Some(Vec::new());
        }
        let ns_range = objc2_foundation::NSRange::new(range.start, len);
        objc2::rc::autoreleasepool(|_| {
            #[allow(unsafe_code)]
            // SAFETY: checks `respondsToSelector:` before calling
            // `resolveCounterRange:`, copies bytes out as unaligned `u64`s.
            unsafe {
                let has_resolve: Bool =
                    msg_send![&*self.raw, respondsToSelector: sel!(resolveCounterRange:)];
                if !has_resolve.as_bool() {
                    return None;
                }
                let data: *mut objc2_foundation::NSData =
                    msg_send![&*self.raw, resolveCounterRange: ns_range];
                if data.is_null() {
                    return None;
                }
                let byte_len: usize = msg_send![data, length];
                let bytes_raw: *const std::ffi::c_void = msg_send![data, bytes];
                if bytes_raw.is_null() || byte_len < len * std::mem::size_of::<u64>() {
                    return None;
                }
                let bytes_ptr = bytes_raw.cast::<u8>();
                let mut out = Vec::with_capacity(len);
                let stride = self.entry_size.max(std::mem::size_of::<u64>());
                if byte_len >= len * stride {
                    for i in 0..len {
                        let word =
                            std::ptr::read_unaligned(bytes_ptr.add(i * stride).cast::<u64>());
                        out.push(word);
                    }
                } else {
                    for i in 0..len {
                        let word = std::ptr::read_unaligned(bytes_ptr.add(i * 8).cast::<u64>());
                        out.push(word);
                    }
                }
                Some(out)
            }
        })
    }

    /// Query the GPU timestamp clock frequency (Hz) if the device reports
    /// `queryTimestampFrequency`, returning `None` on runtimes without it.
    pub fn timestamp_frequency_hz(ctx: &MetalContext) -> Option<u64> {
        #[allow(unsafe_code)]
        // SAFETY: selector presence is verified before calling.
        unsafe {
            let has_freq: Bool =
                msg_send![ctx.device(), respondsToSelector: sel!(queryTimestampFrequency)];
            if !has_freq.as_bool() {
                return None;
            }
            let freq: u64 = msg_send![ctx.device(), queryTimestampFrequency];
            (freq > 0).then_some(freq)
        }
    }
}

/// Convert raw counter ticks into microseconds (`f64`).
///
/// Uses `u128` intermediate arithmetic to avoid overflow across arbitrary `u64`
/// spans while preserving sub-microsecond fractional precision. Returns `None`
/// when `frequency_hz == 0`, when `end_ticks < start_ticks` (counter wraparound
/// or inversion), or if the converted value is not finite.
#[must_use]
pub fn ticks_to_duration_us(start_ticks: u64, end_ticks: u64, frequency_hz: u64) -> Option<f64> {
    if frequency_hz == 0 || end_ticks < start_ticks {
        return None;
    }
    let delta_ticks = u128::from(end_ticks - start_ticks);
    let freq = u128::from(frequency_hz);
    let scaled = delta_ticks.checked_mul(1_000_000u128)?;
    let whole_us = scaled / freq;
    let rem = scaled % freq;
    let us = (whole_us as f64) + (rem as f64) / (freq as f64);
    us.is_finite().then_some(us)
}

/// Active counter sampling window for a named Metal pipeline stage.
///
/// Captures a starting counter tick alongside a host monotonic [`Instant`] so
/// [`record_to_profiler`](Self::record_to_profiler) emits a GPU-timed
/// [`TimelineSpan`](crate::timeline::TimelineSpan) when counter ticks are valid
/// and falls back seamlessly to host wall-clock timing otherwise.
#[derive(Debug, Clone)]
pub struct CounterSampleWindow {
    stage: Cow<'static, str>,
    backend: GpuCounterBackend,
    start_ticks: u64,
    start_instant: Instant,
    dispatches: u64,
}

impl CounterSampleWindow {
    /// Start a new counter sample window for `stage`.
    #[must_use]
    pub fn start(
        stage: impl Into<Cow<'static, str>>,
        backend: GpuCounterBackend,
        start_ticks: u64,
    ) -> Self {
        Self {
            stage: stage.into(),
            backend,
            start_ticks,
            start_instant: Instant::now(),
            dispatches: 0,
        }
    }

    /// Set the initial dispatch count attributed to this window.
    #[inline]
    #[must_use]
    pub fn with_dispatches(mut self, dispatches: u64) -> Self {
        self.dispatches = dispatches;
        self
    }

    /// Increment the dispatch count attributed to this window by 1.
    #[inline]
    pub fn add_dispatch(&mut self) {
        self.dispatches = self.dispatches.saturating_add(1);
    }

    /// Increment the dispatch count attributed to this window by `count`.
    #[inline]
    pub fn add_dispatches(&mut self, count: u64) {
        self.dispatches = self.dispatches.saturating_add(count);
    }

    /// Stage name associated with this sampling window.
    #[inline]
    #[must_use]
    pub fn stage(&self) -> &str {
        self.stage.as_ref()
    }

    /// Active counter backend captured when this window started.
    #[inline]
    #[must_use]
    pub fn backend(&self) -> GpuCounterBackend {
        self.backend
    }

    /// Raw starting counter tick.
    #[inline]
    #[must_use]
    pub fn start_ticks(&self) -> u64 {
        self.start_ticks
    }

    /// Number of dispatches attributed to this window so far.
    #[inline]
    #[must_use]
    pub fn dispatches(&self) -> u64 {
        self.dispatches
    }

    /// Convert `(start_ticks, end_ticks, frequency_hz)` into a timeline span and
    /// record it in `profiler`.
    ///
    /// When the backend is [`GpuCounterBackend::HostMonotonicFallback`], or when
    /// `ticks_to_duration_us` cannot produce a valid duration (zero frequency,
    /// inverted ticks, or out-of-range duration), the span falls back cleanly to
    /// [`TimingSource::HostMonotonic`](crate::timeline::TimingSource::HostMonotonic).
    pub fn record_to_profiler(
        &self,
        end_ticks: u64,
        frequency_hz: u64,
        profiler: &TimelineProfiler,
    ) {
        if !profiler.is_enabled() {
            return;
        }
        let host_duration = self.start_instant.elapsed();
        let gpu_duration = if self.backend.supports_gpu_timestamps() {
            ticks_to_duration_us(self.start_ticks, end_ticks, frequency_hz)
                .and_then(|us| Duration::try_from_secs_f64(us / 1_000_000.0).ok())
        } else {
            None
        };
        profiler.record_span(
            self.stage.as_ref(),
            host_duration,
            gpu_duration,
            self.dispatches,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::TimingSource;

    #[test]
    fn resolve_counter_backend_fallback_matrix() {
        use GpuCounterBackend::{
            HostMonotonicFallback, Metal4CounterHeap, MetalCommandBufferTimestamps,
        };
        let cases: &[(bool, bool, bool, GpuCounterBackend)] = &[
            // Devices without Metal 4 support always fall back cleanly.
            (false, false, true, MetalCommandBufferTimestamps),
            (false, true, true, MetalCommandBufferTimestamps),
            (false, false, false, HostMonotonicFallback),
            (false, true, false, HostMonotonicFallback),
            // Any Metal 4 device with counter heap selector activates Metal4CounterHeap.
            (true, true, true, Metal4CounterHeap),
            (true, true, false, Metal4CounterHeap),
            (true, false, true, MetalCommandBufferTimestamps),
            (true, false, false, HostMonotonicFallback),
        ];
        for &(supports_m4, m4_sel, cb_ts, expected) in cases {
            assert_eq!(
                resolve_counter_backend(supports_m4, m4_sel, cb_ts),
                expected,
                "case (m4={supports_m4}, m4_sel={m4_sel}, cb={cb_ts})"
            );
        }
    }

    #[test]
    fn detect_counter_backend_matches_host_capabilities() {
        let backend = detect_counter_backend();
        match MetalContext::global() {
            Ok(ctx) => {
                assert_eq!(backend, detect_counter_backend_for_context(&ctx));
                if !ctx.supports_metal4() {
                    assert!(!backend.is_metal4());
                }
                assert!(backend.supports_gpu_timestamps());
            }
            Err(_) => {
                assert_eq!(backend, GpuCounterBackend::HostMonotonicFallback);
            }
        }
    }

    #[test]
    fn ticks_to_duration_us_handles_normal_edge_and_large_values() {
        // Exact 1 ms on Apple's 24 MHz counter clock.
        let one_ms = ticks_to_duration_us(1_000, 25_000, 24_000_000).expect("valid ticks");
        assert!((one_ms - 1_000.0).abs() < 1e-9);

        // Sub-microsecond fractional precision at 1 GHz (500 ns = 0.5 us).
        let half_us = ticks_to_duration_us(100, 600, 1_000_000_000).expect("valid sub-us");
        assert!((half_us - 0.5).abs() < 1e-9);

        // Zero delta is valid and produces 0.0 us.
        assert_eq!(ticks_to_duration_us(77, 77, 24_000_000), Some(0.0));

        // Zero frequency and counter inversion/wraparound return None.
        assert_eq!(ticks_to_duration_us(0, 1_000, 0), None);
        assert_eq!(ticks_to_duration_us(1_000, 999, 24_000_000), None);
        assert_eq!(ticks_to_duration_us(u64::MAX, 0, 24_000_000), None);

        // Large u64 values do not overflow.
        let high_range =
            ticks_to_duration_us(u64::MAX - 24_000, u64::MAX, 24_000_000).expect("high u64 range");
        assert!((high_range - 1_000.0).abs() < 1e-9);

        let full_u64 = ticks_to_duration_us(0, u64::MAX, u64::MAX).expect("full u64 / u64");
        assert!((full_u64 - 1_000_000.0).abs() < 1e-6);

        let huge_span = ticks_to_duration_us(0, u64::MAX, 1_000_000_000).expect("huge span");
        assert!(huge_span.is_finite());
        assert!((huge_span - (u64::MAX as f64 / 1_000.0)).abs() / huge_span < 1e-12);
    }

    #[test]
    fn counter_sample_window_integrates_with_timeline_profiler() {
        let profiler = TimelineProfiler::new(true);

        // Valid GPU counter window records MetalGpu span with converted duration.
        let mut gpu_win = CounterSampleWindow::start(
            "matmul_f16_metal4",
            GpuCounterBackend::Metal4CounterHeap,
            10_000,
        );
        gpu_win.add_dispatch();
        gpu_win.add_dispatches(3);
        assert_eq!(gpu_win.stage(), "matmul_f16_metal4");
        assert_eq!(gpu_win.backend(), GpuCounterBackend::Metal4CounterHeap);
        assert_eq!(gpu_win.start_ticks(), 10_000);
        assert_eq!(gpu_win.dispatches(), 4);
        gpu_win.record_to_profiler(34_000, 24_000_000, &profiler);

        // Host fallback backend records HostMonotonic even when ticks are non-zero.
        let host_win = CounterSampleWindow::start(
            "quant_gemv_fallback",
            GpuCounterBackend::HostMonotonicFallback,
            10_000,
        )
        .with_dispatches(2);
        host_win.record_to_profiler(34_000, 24_000_000, &profiler);

        // Invalid ticks (zero frequency or inverted) seamlessly fall back to HostMonotonic.
        let zero_freq_win = CounterSampleWindow::start(
            "zero_freq",
            GpuCounterBackend::MetalCommandBufferTimestamps,
            100,
        );
        zero_freq_win.record_to_profiler(500, 0, &profiler);

        let inverted_win =
            CounterSampleWindow::start("inverted_ticks", GpuCounterBackend::Metal4CounterHeap, 500);
        inverted_win.record_to_profiler(100, 24_000_000, &profiler);

        let summary = profiler.summary();
        assert_eq!(summary.total_spans, 4);
        assert_eq!(summary.total_dispatches, 6);

        let gpu_span = &summary.spans[0];
        assert_eq!(gpu_span.stage, "matmul_f16_metal4");
        assert_eq!(gpu_span.timing_source, TimingSource::MetalGpu);
        assert_eq!(gpu_span.dispatches, 4);
        let gpu_us = gpu_span.gpu_duration_us.expect("GPU duration present");
        assert!((gpu_us - 1_000.0).abs() < 1e-3);
        assert!((gpu_span.effective_duration_us - 1_000.0).abs() < 1e-3);

        for span in &summary.spans[1..4] {
            assert_eq!(span.timing_source, TimingSource::HostMonotonic);
            assert_eq!(span.gpu_duration_us, None);
            assert!(span.effective_duration_us >= 0.0);
        }

        // Disabled profiler ignores counter sample windows cleanly.
        let disabled = TimelineProfiler::new(false);
        gpu_win.record_to_profiler(34_000, 24_000_000, &disabled);
        assert_eq!(disabled.span_count(), 0);
    }
}
