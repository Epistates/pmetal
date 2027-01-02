#![allow(unsafe_code)]

//! Metal device and command queue management.
//!
//! This module provides thread-safe access to the Metal device and command queue,
//! using a global singleton pattern for efficiency.
//!
//! Device properties are asked of the device: the GPU family from
//! `supportsFamily`, the generation from the architecture name, the core count
//! from the IO registry. Memory bandwidth is the one figure Metal does not
//! report, so it is measured once per machine and checked against the
//! published peak for the chip.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{Message, msg_send};
use objc2_foundation::{
    NSActivityOptions, NSObjectProtocol, NSOperatingSystemVersion, NSProcessInfo, NSString,
};
use objc2_metal::{
    MTLAllocation, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLGPUFamily, MTLPurgeableState, MTLResidencySet, MTLResidencySetDescriptor,
    MTLResourceOptions, MTLSize,
};
use pmetal_core::sync::{read_locked, write_locked};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

use crate::chip;
use crate::error::{MetalError, Result};
use crate::pipeline::PipelineCache;

/// Global Metal context singleton using OnceLock for thread-safe lazy initialization.
static GLOBAL_CONTEXT: OnceLock<Result<Arc<MetalContext>>> = OnceLock::new();
static DEVICE_AVAILABLE: OnceLock<bool> = OnceLock::new();

/// Embedded Metal 3 library binary (compiled at build time).
#[cfg(not(pmetal_runtime_msl_fallback))]
const METAL_LIBRARY_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/pmetal_kernels.metallib"));

/// Embedded Metal 4 / MPP library binary (compiled at build time on macOS 26.2+).
/// Contains NAX-accelerated kernels for M5+ GPUs.
#[cfg(all(has_metal4, not(pmetal_runtime_msl_fallback)))]
pub(crate) const METAL4_LIBRARY_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/pmetal_kernels_metal4.metallib"));

/// Default residency working-set budget fraction (80% of
/// `recommendedMaxWorkingSetSize`, tunable up to [`MAX_RESIDENCY_BUDGET_FRACTION`]).
pub const DEFAULT_RESIDENCY_BUDGET_FRACTION: f64 = 0.80;

/// Minimum allowed residency working-set fraction when configured via env/API.
pub const MIN_RESIDENCY_BUDGET_FRACTION: f64 = 0.10;

/// Maximum allowed residency working-set fraction (85% pinned-weight ceiling).
pub const MAX_RESIDENCY_BUDGET_FRACTION: f64 = 0.85;

/// Default GPU command-buffer / shared-event wait timeout in milliseconds (300 seconds).
pub const DEFAULT_GPU_WAIT_TIMEOUT_MS: u64 = 300_000;

/// Environment variable overriding the residency budget fraction (`0.10..=0.85`).
pub const RESIDENCY_FRACTION_ENV: &str = "PMETAL_RESIDENCY_FRACTION";

/// Environment variable overriding the residency budget in exact bytes.
pub const RESIDENCY_BUDGET_BYTES_ENV: &str = "PMETAL_RESIDENCY_BUDGET_BYTES";

fn resolve_initial_residency_budget(recommended_working_set: u64) -> u64 {
    if let Ok(raw) = std::env::var(RESIDENCY_BUDGET_BYTES_ENV)
        && let Ok(bytes) = raw.trim().parse::<u64>()
    {
        return bytes;
    }
    let fraction = std::env::var(RESIDENCY_FRACTION_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.clamp(MIN_RESIDENCY_BUDGET_FRACTION, MAX_RESIDENCY_BUDGET_FRACTION))
        .unwrap_or(DEFAULT_RESIDENCY_BUDGET_FRACTION);
    ((recommended_working_set as f64) * fraction) as u64
}

/// RAII guard holding a macOS `NSProcessInfo` latency-critical activity
/// (`NSActivityLatencyCritical | NSActivityUserInitiated`).
///
/// Prevents macOS App Nap and CLPC power management from throttling GPU/CPU
/// clocks during Metal inference or serving bursts. Dropping the guard ends
/// the activity cleanly via `endActivity:`.
#[must_use = "the latency-critical activity remains active only while this guard lives"]
pub struct LatencyGuard {
    activity: Option<Retained<ProtocolObject<dyn NSObjectProtocol>>>,
}

// SAFETY: `NSProcessInfo` activity tokens are documented thread-safe to retain,
// pass to `endActivity:`, and release from any thread; `&LatencyGuard`
// performs no interior mutation.
unsafe impl Send for LatencyGuard {}
// SAFETY: see above.
unsafe impl Sync for LatencyGuard {}

impl std::fmt::Debug for LatencyGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LatencyGuard")
            .field("active", &self.is_active())
            .finish()
    }
}

impl LatencyGuard {
    /// Acquire a latency-critical macOS activity assertion with `reason`.
    /// Empty reasons fall back to a default PMetal description.
    pub fn acquire(reason: &str) -> Self {
        let reason = if reason.is_empty() {
            "pmetal latency-critical Metal workload"
        } else {
            reason
        };
        let activity = objc2::rc::autoreleasepool(|_| {
            let info = NSProcessInfo::processInfo();
            let ns_reason = NSString::from_str(reason);
            let options = NSActivityOptions::UserInitiated | NSActivityOptions::LatencyCritical;
            info.beginActivityWithOptions_reason(options, &ns_reason)
        });
        Self {
            activity: Some(activity),
        }
    }

    /// Whether this guard currently holds an active `NSProcessInfo` activity token.
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.activity.is_some()
    }
}

impl Drop for LatencyGuard {
    fn drop(&mut self) {
        if let Some(activity) = self.activity.take() {
            objc2::rc::autoreleasepool(|_| {
                let info = NSProcessInfo::processInfo();
                // SAFETY: `activity` was returned by
                // `NSProcessInfo::beginActivityWithOptions_reason` on the shared
                // process info singleton and is ended at most once.
                unsafe {
                    info.endActivity(&activity);
                }
            });
        }
    }
}

/// Working-set residency pressure level reported by [`ResidencyStats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResidencyPressure {
    /// Tracked resident bytes are well below the working-set budget (`< 80%`).
    Normal,
    /// Tracked resident bytes are approaching the budget (`80%..100%`).
    Elevated,
    /// Tracked resident bytes hit or exceeded the budget, or evictions/rejections occurred.
    Critical,
}

/// Snapshot of [`MetalContext`] working-set-budgeted residency telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ResidencyStats {
    /// Whether `MTLResidencySet` is active on this device/OS.
    pub active: bool,
    /// Configured working-set residency budget in bytes (`0` = unbounded).
    pub budget_bytes: u64,
    /// Exact tracked bytes currently pinned in the residency set.
    pub tracked_bytes: u64,
    /// Number of buffers currently tracked in the residency set.
    pub tracked_count: usize,
    /// High-water mark of `tracked_bytes` observed over this context's lifetime.
    pub peak_tracked_bytes: u64,
    /// Count of pressure events where registrations crossed `budget_bytes`.
    pub pressure_events: u64,
    /// Number of older buffers evicted from residency to stay within `budget_bytes`.
    pub evicted_count: u64,
    /// Cumulative bytes evicted from residency to stay within `budget_bytes`.
    pub evicted_bytes: u64,
    /// Number of single buffers larger than `budget_bytes` skipped from residency pinning.
    pub rejected_count: u64,
    /// Total batched `MTLResidencySet::commit()` calls executed.
    pub commits: u64,
}

impl ResidencyStats {
    /// Fraction of `budget_bytes` currently occupied (`0.0` when unbounded).
    #[inline]
    #[must_use]
    pub fn utilization(&self) -> f64 {
        if self.budget_bytes == 0 {
            0.0
        } else {
            self.tracked_bytes as f64 / self.budget_bytes as f64
        }
    }

    /// Current budget pressure level derived from utilization and pressure events.
    #[inline]
    #[must_use]
    pub fn pressure(&self) -> ResidencyPressure {
        if self.budget_bytes == 0 {
            return ResidencyPressure::Normal;
        }
        let util = self.utilization();
        if util >= 1.0 || self.evicted_count > 0 || self.rejected_count > 0 {
            ResidencyPressure::Critical
        } else if util >= 0.80 {
            ResidencyPressure::Elevated
        } else {
            ResidencyPressure::Normal
        }
    }
}

/// Purgeability state of a Metal buffer's physical backing memory.
///
/// Mirrors Apple's `MTLPurgeableState`: marking idle weight buffers
/// [`Volatile`](Self::Volatile) permits macOS to reclaim physical RAM pages
/// under memory pressure without deallocating the `MTLBuffer` or changing its
/// GPU/unified virtual address. Restoring them to
/// [`NonVolatile`](Self::NonVolatile) pins their pages again and reports
/// whether any pages were purged ([`Empty`](Self::Empty)) in the interim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PurgeableState {
    /// Query the current purgeable state without modifying it.
    KeepCurrent,
    /// Backing pages are required and cannot be discarded by the OS.
    NonVolatile,
    /// Backing pages may be discarded by the OS under memory pressure.
    Volatile,
    /// Backing pages have already been discarded and must be reloaded before use.
    Empty,
}

impl PurgeableState {
    #[inline]
    fn to_mtl(self) -> MTLPurgeableState {
        match self {
            Self::KeepCurrent => MTLPurgeableState::KeepCurrent,
            Self::NonVolatile => MTLPurgeableState::NonVolatile,
            Self::Volatile => MTLPurgeableState::Volatile,
            Self::Empty => MTLPurgeableState::Empty,
        }
    }

    #[inline]
    fn from_mtl(state: MTLPurgeableState) -> Self {
        if state == MTLPurgeableState::NonVolatile {
            Self::NonVolatile
        } else if state == MTLPurgeableState::Volatile {
            Self::Volatile
        } else if state == MTLPurgeableState::Empty {
            Self::Empty
        } else {
            Self::KeepCurrent
        }
    }
}

/// Outcome of marking a batch of Metal buffers volatile or empty for idle shedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SheddingReport {
    /// Number of buffers visited.
    pub buffers_processed: usize,
    /// Number of buffers newly transitioned out of `NonVolatile`.
    pub buffers_shed: usize,
    /// Bytes newly transitioned out of `NonVolatile` (eligible for reclamation).
    pub shed_bytes: u64,
    /// Bytes whose backing pages were already discarded (`Empty`) prior to this call.
    pub already_empty_bytes: u64,
}

/// Outcome of restoring a batch of Metal buffers back to `NonVolatile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RestoreReport {
    /// Number of buffers visited.
    pub buffers_processed: usize,
    /// Buffers whose contents remained intact (`NonVolatile` or unpurged `Volatile`).
    pub buffers_intact: usize,
    /// Buffers whose physical backing was reclaimed (`Empty`) and must be reloaded.
    pub buffers_purged: usize,
    /// Bytes restored intact to `NonVolatile`.
    pub restored_bytes: u64,
    /// Bytes confirmed reclaimed by the OS (`Empty -> NonVolatile`).
    pub reclaimed_bytes: u64,
}

/// Cumulative idle-shedding and page-reclamation accounting on [`MetalContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PurgeableStats {
    /// Current estimate of bytes held in `Volatile` state awaiting reuse or reclamation.
    pub current_volatile_bytes: u64,
    /// Cumulative bytes confirmed reclaimed (`Empty`) across shedding/restore cycles.
    pub reclaimed_bytes: u64,
    /// Total buffer transitions into `Volatile` or `Empty`.
    pub shed_transitions: u64,
    /// Total buffer transitions restored to `NonVolatile`.
    pub restore_transitions: u64,
    /// Number of restores that observed OS page reclamation (`Empty -> NonVolatile`).
    pub purged_restores: u64,
}

#[derive(Default)]
struct PurgeableAccounting {
    current_volatile_bytes: AtomicU64,
    reclaimed_bytes: AtomicU64,
    shed_transitions: AtomicU64,
    restore_transitions: AtomicU64,
    purged_restores: AtomicU64,
}

impl PurgeableAccounting {
    fn snapshot(&self) -> PurgeableStats {
        PurgeableStats {
            current_volatile_bytes: self.current_volatile_bytes.load(Ordering::Relaxed),
            reclaimed_bytes: self.reclaimed_bytes.load(Ordering::Relaxed),
            shed_transitions: self.shed_transitions.load(Ordering::Relaxed),
            restore_transitions: self.restore_transitions.load(Ordering::Relaxed),
            purged_restores: self.purged_restores.load(Ordering::Relaxed),
        }
    }

    fn sub_volatile_bytes(&self, bytes: u64) {
        let _ =
            self.current_volatile_bytes
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_sub(bytes))
                });
    }
}

struct SendResidencySet(Retained<ProtocolObject<dyn MTLResidencySet>>);

// SAFETY: `MTLResidencySet` operations are serialized through the outer `Mutex`
// in `ResidencyGuard`.
unsafe impl Send for SendResidencySet {}

struct ResidentEntry {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    bytes: u64,
}

// SAFETY: `ResidentEntry` is stored strictly inside `ResidencyGuard`'s `Mutex`,
// and `MTLBuffer` objects are thread-safe to retain/release on any thread.
unsafe impl Send for ResidentEntry {}

/// Number of pending `addAllocation`/`removeAllocation` mutations that trigger
/// an automatic batched `MTLResidencySet::commit()` on the mutating thread.
const RESIDENCY_COMMIT_BATCH_SIZE: usize = 16;

/// Short coalesce window used by the lazy-started background thread so burst
/// registrations collapse into a single `MTLResidencySet::commit()`.
const RESIDENCY_COALESCE_WINDOW: Duration = Duration::from_millis(5);

struct WakeState {
    stop: bool,
    dirty: bool,
}

struct LruNode<V> {
    key: usize,
    value: Option<V>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// O(1) indexed LRU map keyed by `usize` buffer identity.
///
/// `head` is the least-recently-used eviction victim; `tail` is the
/// most-recently-used entry.
struct IndexedLru<V> {
    nodes: Vec<LruNode<V>>,
    free: Vec<usize>,
    index: HashMap<usize, usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl<V> IndexedLru<V> {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
            index: HashMap::new(),
            head: None,
            tail: None,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    fn unlink(&mut self, idx: usize) {
        let prev = self.nodes[idx].prev.take();
        let next = self.nodes[idx].next.take();
        match prev {
            Some(p) => self.nodes[p].next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.nodes[n].prev = prev,
            None => self.tail = prev,
        }
    }

    fn push_tail(&mut self, idx: usize) {
        self.nodes[idx].prev = self.tail;
        self.nodes[idx].next = None;
        match self.tail {
            Some(old_tail) => self.nodes[old_tail].next = Some(idx),
            None => self.head = Some(idx),
        }
        self.tail = Some(idx);
    }

    fn touch(&mut self, key: usize) -> bool {
        let Some(&idx) = self.index.get(&key) else {
            return false;
        };
        if self.tail != Some(idx) {
            self.unlink(idx);
            self.push_tail(idx);
        }
        true
    }

    fn insert(&mut self, key: usize, value: V) {
        if let Some(&idx) = self.index.get(&key) {
            self.nodes[idx].value = Some(value);
            if self.tail != Some(idx) {
                self.unlink(idx);
                self.push_tail(idx);
            }
            return;
        }
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = LruNode {
                key,
                value: Some(value),
                prev: None,
                next: None,
            };
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(LruNode {
                key,
                value: Some(value),
                prev: None,
                next: None,
            });
            slot
        };
        self.push_tail(idx);
        self.index.insert(key, idx);
    }

    fn remove(&mut self, key: usize) -> Option<V> {
        let idx = self.index.remove(&key)?;
        self.unlink(idx);
        let value = self.nodes[idx].value.take();
        self.free.push(idx);
        value
    }

    fn pop_front(&mut self) -> Option<V> {
        let idx = self.head?;
        self.unlink(idx);
        let key = self.nodes[idx].key;
        self.index.remove(&key);
        let value = self.nodes[idx].value.take();
        self.free.push(idx);
        value
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.free.clear();
        self.index.clear();
        self.head = None;
        self.tail = None;
    }
}

struct ResidencyState {
    set: SendResidencySet,
    entries: IndexedLru<ResidentEntry>,
    /// Pointer IDs temporarily unpinned by idle volatility shedding so
    /// [`MetalContext::restore_buffers_non_volatile`] can re-pin them.
    shed_resident: HashSet<usize>,
    dirty: bool,
    resident_requested: bool,
    budget_bytes: u64,
    tracked_bytes: u64,
    peak_tracked_bytes: u64,
    pressure_events: u64,
    evicted_count: u64,
    evicted_bytes: u64,
    rejected_count: u64,
    pending_ops: usize,
    commits: u64,
}

/// Keeps registered large Metal buffers pinned in GPU memory via `MTLResidencySet`
/// (macOS 15+, Metal 3+ devices) within an enforceable working-set byte budget.
///
/// The background flush/renewal thread (`pmetal-metal-residency`) is spawned
/// lazily on the first [`register`](Self::register) call so contexts that never
/// register `pmetal-metal` buffers (such as pure MLX runs) pay zero background
/// thread or 1 Hz wakeup overhead. Additions and removals are batched rather
/// than calling `commit()` synchronously on every single buffer.
pub(crate) struct ResidencyGuard {
    state: Arc<Mutex<Option<ResidencyState>>>,
    wake: Arc<(Mutex<WakeState>, Condvar)>,
    thread: Mutex<Option<JoinHandle<()>>>,
    thread_started: AtomicBool,
}

impl ResidencyGuard {
    fn disabled() -> Self {
        Self {
            state: Arc::new(Mutex::new(None)),
            wake: Arc::new((
                Mutex::new(WakeState {
                    stop: true,
                    dirty: false,
                }),
                Condvar::new(),
            )),
            thread: Mutex::new(None),
            thread_started: AtomicBool::new(false),
        }
    }

    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        command_queue: &ProtocolObject<dyn MTLCommandQueue>,
    ) -> Self {
        if !os_at_least(15, 0) || !device.supportsFamily(MTLGPUFamily::Metal3) {
            return Self::disabled();
        }
        let desc = MTLResidencySetDescriptor::new();
        // SAFETY: `desc` is a freshly allocated descriptor and `64` is a small initial capacity hint.
        unsafe {
            desc.setInitialCapacity(64);
        }
        let budget_bytes = resolve_initial_residency_budget(device.recommendedMaxWorkingSetSize());
        match device.newResidencySetWithDescriptor_error(&desc) {
            Ok(set) => {
                objc2::rc::autoreleasepool(|_| {
                    set.commit();
                    command_queue.addResidencySet(&set);
                });
                Self {
                    state: Arc::new(Mutex::new(Some(ResidencyState {
                        set: SendResidencySet(set),
                        entries: IndexedLru::new(),
                        shed_resident: HashSet::new(),
                        dirty: false,
                        resident_requested: false,
                        budget_bytes,
                        tracked_bytes: 0,
                        peak_tracked_bytes: 0,
                        pressure_events: 0,
                        evicted_count: 0,
                        evicted_bytes: 0,
                        rejected_count: 0,
                        pending_ops: 0,
                        commits: 0,
                    }))),
                    wake: Arc::new((
                        Mutex::new(WakeState {
                            stop: false,
                            dirty: false,
                        }),
                        Condvar::new(),
                    )),
                    thread: Mutex::new(None),
                    thread_started: AtomicBool::new(false),
                }
            }
            Err(err) => {
                debug!("MTLResidencySet unavailable: {err}");
                Self::disabled()
            }
        }
    }

    fn commit_locked(st: &mut ResidencyState) {
        objc2::rc::autoreleasepool(|_| {
            st.set.0.commit();
            let allocated = st.set.0.allocatedSize();
            st.dirty = false;
            st.pending_ops = 0;
            st.commits += 1;
            if allocated > 0 && !st.resident_requested {
                st.set.0.requestResidency();
                st.resident_requested = true;
            } else if (allocated == 0 || st.entries.is_empty()) && st.resident_requested {
                st.set.0.endResidency();
                st.resident_requested = false;
            }
        });
    }

    /// Evict oldest resident entries (FIFO) until `st.tracked_bytes + needed_bytes <= st.budget_bytes`.
    /// Returns `(evicted_buffers, evicted_bytes)`.
    fn evict_to_fit_locked(st: &mut ResidencyState, needed_bytes: u64) -> (u64, u64) {
        if st.budget_bytes == 0 {
            return (0, 0);
        }
        let mut count = 0u64;
        let mut freed = 0u64;
        while st.tracked_bytes.saturating_add(needed_bytes) > st.budget_bytes {
            let Some(evicted) = st.entries.pop_front() else {
                break;
            };
            objc2::rc::autoreleasepool(|_| {
                let alloc: &ProtocolObject<dyn MTLAllocation> =
                    ProtocolObject::from_ref(&*evicted.buffer);
                st.set.0.removeAllocation(alloc);
            });
            st.tracked_bytes = st.tracked_bytes.saturating_sub(evicted.bytes);
            st.evicted_count = st.evicted_count.saturating_add(1);
            st.evicted_bytes = st.evicted_bytes.saturating_add(evicted.bytes);
            st.dirty = true;
            st.pending_ops += 1;
            count += 1;
            freed = freed.saturating_add(evicted.bytes);
        }
        // Synchronize removals immediately so `evicted.buffer` handles are never
        // dropped while the residency set still holds uncommitted removals.
        if count > 0 {
            Self::commit_locked(st);
        }
        (count, freed)
    }

    fn ensure_thread_started(&self) {
        if self.thread_started.load(Ordering::Acquire) {
            return;
        }
        let mut handle_slot = self.thread.lock().unwrap_or_else(|e| e.into_inner());
        if handle_slot.is_some() {
            return;
        }
        {
            let (lock, _) = &*self.wake;
            let wake = lock.lock().unwrap_or_else(|e| e.into_inner());
            if wake.stop {
                return;
            }
        }
        let thread_state = Arc::clone(&self.state);
        let thread_wake = Arc::clone(&self.wake);
        let handle = std::thread::Builder::new()
            .name("pmetal-metal-residency".to_string())
            .spawn(move || {
                let (lock, cvar) = &*thread_wake;
                loop {
                    let was_dirty = {
                        let mut wake = lock.lock().unwrap_or_else(|e| e.into_inner());
                        if wake.stop {
                            break;
                        }
                        if !wake.dirty {
                            let (guard, _) = cvar
                                .wait_timeout(wake, Duration::from_secs(1))
                                .unwrap_or_else(|e| e.into_inner());
                            wake = guard;
                            if wake.stop {
                                break;
                            }
                        }
                        let dirty = wake.dirty;
                        wake.dirty = false;
                        dirty
                    };
                    if was_dirty {
                        let deadline = Instant::now() + RESIDENCY_COALESCE_WINDOW;
                        let mut wake = lock.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if wake.stop {
                                break;
                            }
                            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                                break;
                            };
                            let (guard, result) = cvar
                                .wait_timeout(wake, rem)
                                .unwrap_or_else(|e| e.into_inner());
                            wake = guard;
                            if result.timed_out() {
                                break;
                            }
                        }
                        let stopping = wake.stop;
                        wake.dirty = false;
                        drop(wake);
                        if stopping {
                            let mut state_guard =
                                thread_state.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(ref mut st) = *state_guard
                                && st.dirty
                            {
                                Self::commit_locked(st);
                            }
                            return;
                        }
                    }
                    let mut state_guard = thread_state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(ref mut st) = *state_guard {
                        if st.dirty {
                            Self::commit_locked(st);
                        } else if !st.entries.is_empty() {
                            objc2::rc::autoreleasepool(|_| {
                                if st.set.0.allocatedSize() > 0 {
                                    st.set.0.requestResidency();
                                }
                            });
                        }
                    }
                }
            })
            .ok();
        if handle.is_some() {
            *handle_slot = handle;
            self.thread_started.store(true, Ordering::Release);
        }
    }

    fn notify_dirty(&self) {
        let (lock, cvar) = &*self.wake;
        let mut wake = lock.lock().unwrap_or_else(|e| e.into_inner());
        if wake.stop {
            return;
        }
        let already_dirty = wake.dirty;
        wake.dirty = true;
        if !already_dirty {
            cvar.notify_one();
        }
    }

    fn detach_from_queue(&self, command_queue: &ProtocolObject<dyn MTLCommandQueue>) {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref st) = *guard {
            objc2::rc::autoreleasepool(|_| {
                command_queue.removeResidencySet(&st.set.0);
            });
        }
    }

    fn is_active(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    fn residency_set(&self) -> Option<Retained<ProtocolObject<dyn MTLResidencySet>>> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|st| st.set.0.clone())
    }

    fn is_thread_running(&self) -> bool {
        self.thread_started.load(Ordering::Acquire)
    }

    fn flush(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut st) = *guard
            && st.dirty
        {
            Self::commit_locked(st);
        }
    }

    fn allocated_size(&self) -> u64 {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ref mut st) = *guard else {
            return 0;
        };
        if st.dirty {
            Self::commit_locked(st);
        }
        objc2::rc::autoreleasepool(|_| st.set.0.allocatedSize())
    }

    fn commit_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |st| st.commits)
    }

    fn budget_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |st| st.budget_bytes)
    }

    fn set_budget_bytes(&self, budget_bytes: u64) -> u64 {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ref mut st) = *guard else {
            return 0;
        };
        st.budget_bytes = budget_bytes;
        if budget_bytes > 0 && st.tracked_bytes > budget_bytes {
            st.pressure_events = st.pressure_events.saturating_add(1);
            let (evicted_count, evicted_bytes) = Self::evict_to_fit_locked(st, 0);
            if evicted_count > 0 {
                warn!(
                    evicted_count,
                    evicted_bytes,
                    budget_bytes,
                    tracked_bytes = st.tracked_bytes,
                    "Metal residency budget lowered; evicted oldest resident buffers"
                );
                Self::commit_locked(st);
            }
            return evicted_bytes;
        }
        0
    }

    fn stats(&self) -> ResidencyStats {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(st) => ResidencyStats {
                active: true,
                budget_bytes: st.budget_bytes,
                tracked_bytes: st.tracked_bytes,
                tracked_count: st.entries.len(),
                peak_tracked_bytes: st.peak_tracked_bytes,
                pressure_events: st.pressure_events,
                evicted_count: st.evicted_count,
                evicted_bytes: st.evicted_bytes,
                rejected_count: st.rejected_count,
                commits: st.commits,
            },
            None => ResidencyStats::default(),
        }
    }

    fn register(&self, buffer: &ProtocolObject<dyn MTLBuffer>) -> bool {
        let buf_len = buffer.length() as u64;
        let ptr_id = std::ptr::from_ref(buffer) as usize;
        let needs_notify = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref mut st) = *guard else {
                return false;
            };
            st.shed_resident.remove(&ptr_id);
            if st.entries.touch(ptr_id) {
                return true;
            }
            if st.budget_bytes > 0 && buf_len > st.budget_bytes {
                st.pressure_events = st.pressure_events.saturating_add(1);
                st.rejected_count = st.rejected_count.saturating_add(1);
                warn!(
                    buffer_bytes = buf_len,
                    budget_bytes = st.budget_bytes,
                    "Metal buffer exceeds residency working-set budget; skipping pin"
                );
                return false;
            }
            if st.budget_bytes > 0 && st.tracked_bytes.saturating_add(buf_len) > st.budget_bytes {
                st.pressure_events = st.pressure_events.saturating_add(1);
                let (evicted_count, evicted_bytes) = Self::evict_to_fit_locked(st, buf_len);
                warn!(
                    evicted_count,
                    evicted_bytes,
                    requested_bytes = buf_len,
                    budget_bytes = st.budget_bytes,
                    tracked_bytes = st.tracked_bytes,
                    "Metal residency budget pressure; evicted oldest resident buffers"
                );
            }
            objc2::rc::autoreleasepool(|_| {
                let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buffer);
                st.set.0.addAllocation(alloc);
            });
            st.entries.insert(
                ptr_id,
                ResidentEntry {
                    buffer: Message::retain(buffer),
                    bytes: buf_len,
                },
            );
            st.tracked_bytes = st.tracked_bytes.saturating_add(buf_len);
            if st.tracked_bytes > st.peak_tracked_bytes {
                st.peak_tracked_bytes = st.tracked_bytes;
            }
            st.dirty = true;
            st.pending_ops += 1;
            if st.pending_ops >= RESIDENCY_COMMIT_BATCH_SIZE {
                Self::commit_locked(st);
            }
            st.dirty
        };
        self.ensure_thread_started();
        if needs_notify {
            self.notify_dirty();
        }
        true
    }

    fn unregister(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        let ptr_id = std::ptr::from_ref(buffer) as usize;
        let needs_notify = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref mut st) = *guard else {
                return;
            };
            st.shed_resident.remove(&ptr_id);
            let Some(removed) = st.entries.remove(ptr_id) else {
                return;
            };
            let removed_bytes = removed.bytes;
            objc2::rc::autoreleasepool(|_| {
                let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buffer);
                st.set.0.removeAllocation(alloc);
            });
            st.tracked_bytes = st.tracked_bytes.saturating_sub(removed_bytes);
            st.dirty = true;
            st.pending_ops += 1;
            if st.pending_ops >= RESIDENCY_COMMIT_BATCH_SIZE || st.entries.is_empty() {
                Self::commit_locked(st);
            }
            st.dirty
        };
        if needs_notify {
            self.notify_dirty();
        }
    }

    /// Temporarily unpin a buffer from `MTLResidencySet` before marking its
    /// backing pages `Volatile` or `Empty`, remembering it so restoration can
    /// re-pin it cleanly.
    fn suspend_for_shedding(&self, buffer: &ProtocolObject<dyn MTLBuffer>) -> bool {
        let ptr_id = std::ptr::from_ref(buffer) as usize;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ref mut st) = *guard else {
            return false;
        };
        let Some(removed) = st.entries.remove(ptr_id) else {
            return false;
        };
        let removed_bytes = removed.bytes;
        objc2::rc::autoreleasepool(|_| {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buffer);
            st.set.0.removeAllocation(alloc);
        });
        st.tracked_bytes = st.tracked_bytes.saturating_sub(removed_bytes);
        st.shed_resident.insert(ptr_id);
        st.dirty = true;
        st.pending_ops += 1;
        true
    }

    /// Re-pin a buffer that was unpinned during [`suspend_for_shedding`](Self::suspend_for_shedding).
    fn resume_after_restore(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        let ptr_id = std::ptr::from_ref(buffer) as usize;
        let was_shed = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref mut st) = *guard else {
                return;
            };
            st.shed_resident.remove(&ptr_id)
        };
        if was_shed {
            let _ = self.register(buffer);
        }
    }
}

impl Drop for ResidencyGuard {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.wake;
            let mut wake = lock.lock().unwrap_or_else(|e| e.into_inner());
            wake.stop = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut st) = *guard {
            st.entries.clear();
            st.shed_resident.clear();
            objc2::rc::autoreleasepool(|_| {
                st.set.0.endResidency();
                st.set.0.removeAllAllocations();
                st.set.0.commit();
            });
            *guard = None;
        }
    }
}

/// Drop guard keeping a buffer registered in its originating context's
/// `MTLResidencySet` until all cloned/reinterpreted handles are released.
pub(crate) struct ResidencyTicket {
    guard: Arc<ResidencyGuard>,
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
}

// SAFETY: `ResidencyGuard` and `MTLBuffer` cleanup in `Drop` are serialized.
unsafe impl Send for ResidencyTicket {}
unsafe impl Sync for ResidencyTicket {}

impl Drop for ResidencyTicket {
    fn drop(&mut self) {
        self.guard.unregister(&self.buffer);
    }
}

/// Metal execution context.
///
/// Provides access to the Metal device, command queue, and pipeline cache.
/// This is designed to be created once and shared across the application.
pub struct MetalContext {
    /// The Metal device (GPU).
    device: Retained<ProtocolObject<dyn MTLDevice>>,

    /// Command queue for submitting work.
    command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,

    /// Cached compute pipelines.
    pipeline_cache: RwLock<PipelineCache>,

    /// Device properties.
    properties: DeviceProperties,

    /// Keep-resident guard for active GPU buffers.
    residency: Arc<ResidencyGuard>,

    /// Idle weight-buffer purgeability / reclamation telemetry.
    purgeable: PurgeableAccounting,

    /// Sticky GPU fault latch (`None` until a GPU error or timeout occurs).
    gpu_error: Mutex<Option<String>>,

    /// Lock-free fast-path indicator for [`gpu_error`](Self::gpu_error).
    gpu_error_flag: AtomicBool,

    /// Configurable GPU wait timeout in milliseconds (default: 300 000 ms).
    gpu_wait_timeout_ms: AtomicU64,
}

/// Apple GPU family classification.
///
/// Based on Metal GPU family enumeration, used for feature detection
/// and optimization selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum AppleGPUFamily {
    /// Unknown family (ordered first so Unknown < Apple7 < ... < Apple11).
    Unknown,
    /// Apple7: M1 series
    Apple7,
    /// Apple8: M2 series
    Apple8,
    /// Apple9: M3/M4 series (Dynamic Caching, enhanced ray tracing)
    Apple9,
    /// Apple10: M5 series (Neural Accelerators in GPU cores)
    Apple10,
    /// Apple11, as reported by the device on the 27 SDK.
    Apple11,
}

/// Device performance tier for optimization selection.
///
/// Determined by the chip variant in the device's marketing name
/// (base/Pro/Max/Ultra).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceTier {
    /// Base chips (M1/M2/M3/M4/M5): 68-153 GB/s bandwidth
    Base,
    /// Pro chips: 150-307 GB/s bandwidth
    Pro,
    /// Max chips: 300-614 GB/s bandwidth
    Max,
    /// Ultra chips: 800+ GB/s bandwidth
    Ultra,
}

/// Source of the detected memory bandwidth figure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryBandwidthSource {
    /// Measured on this machine via a GPU copy benchmark and cached on disk.
    MeasuredGpuCopy,
    /// Apple's published peak for this chip (or, for a chip the table doesn't
    /// know, a figure for its tier).
    SpecTableFallback,
}

/// Properties of the Metal device.
#[derive(Debug, Clone)]
pub struct DeviceProperties {
    /// Device name (e.g., "Apple M3 Max").
    pub name: String,

    /// Maximum threads per threadgroup.
    pub max_threads_per_threadgroup: u64,

    /// Maximum threadgroup memory length in bytes.
    pub max_threadgroup_memory_length: u64,

    /// Whether the device supports unified memory.
    pub has_unified_memory: bool,

    /// Recommended working set size in bytes.
    pub recommended_working_set_size: u64,

    /// Maximum buffer length in bytes.
    pub max_buffer_length: u64,

    /// GPU family (Apple7-Apple11), from `supportsFamily`.
    pub gpu_family: AppleGPUFamily,

    /// Device performance tier.
    pub device_tier: DeviceTier,

    /// Whether Dynamic Caching is supported (Apple9+).
    pub has_dynamic_caching: bool,

    /// Whether hardware ray tracing is supported (Apple9+).
    pub has_hardware_ray_tracing: bool,

    /// Whether mesh shaders are supported (Apple9+).
    pub has_mesh_shaders: bool,

    /// Whether Neural Accelerators (NAX) are available in GPU cores and the OS
    /// can drive them (M5+ on macOS 26.2+). Enables optimized GEMM,
    /// quantization, and attention kernels via Metal 4.0.
    pub has_nax: bool,

    /// Whether the device reports `MTLGPUFamily::Metal4` (`5002`) support.
    ///
    /// Decoupled from [`has_nax`](Self::has_nax): non-M5 Apple Silicon GPUs
    /// running macOS 26+ can support Metal 4 APIs (`MTL4CommandQueue`,
    /// `MTL4CounterHeap`, cooperative tensors) without M5 NAX accelerators.
    pub supports_metal4: bool,

    /// Architecture generation: the number in the Metal architecture name
    /// (`applegpu_g16s` is 16). 13=M1, 14=M2, 15=M3, 16=M4, 17=M5. The
    /// runtime reads the same number, 0 if the name doesn't parse.
    pub architecture_gen: u32,

    /// Memory bandwidth in GB/s: measured on this machine when a measurement
    /// is available and agrees with the chip's published peak, otherwise that
    /// peak.
    pub memory_bandwidth_gbps: f64,

    /// How `memory_bandwidth_gbps` was obtained.
    pub memory_bandwidth_source: MemoryBandwidthSource,

    /// Number of GPU cores, as the IO registry reports them (0 if unknown).
    pub gpu_core_count: u32,

    /// Number of ANE (Neural Engine) cores (16 for Pro/Max, 32 for Ultra, 0 if unknown).
    pub ane_core_count: u32,

    /// Whether this is an UltraFusion (multi-die) chip.
    pub is_ultra_fusion: bool,

    /// Number of dies. 1 for single-die, 2 for UltraFusion.
    pub die_count: u32,
}

impl DeviceProperties {
    /// Check if this device supports Apple Family 9 features (M3/M4).
    #[inline]
    pub fn is_apple9_or_newer(&self) -> bool {
        self.gpu_family >= AppleGPUFamily::Apple9
    }

    /// Check if this device supports Apple Family 10 features (M5).
    #[inline]
    pub fn is_apple10_or_newer(&self) -> bool {
        self.gpu_family >= AppleGPUFamily::Apple10
    }

    /// Check if this device supports Apple Family 11 features.
    #[inline]
    pub fn is_apple11_or_newer(&self) -> bool {
        self.gpu_family >= AppleGPUFamily::Apple11
    }

    /// Check if this device supports NAX (Neural Accelerators in GPU — M5+).
    #[inline]
    pub fn has_nax(&self) -> bool {
        self.has_nax
    }

    /// Check if this device reports `MTLGPUFamily::Metal4` (`5002`) support.
    #[inline]
    pub fn supports_metal4(&self) -> bool {
        self.supports_metal4
    }

    /// Get recommended batch size multiplier based on device tier.
    pub fn batch_size_multiplier(&self) -> usize {
        match self.device_tier {
            DeviceTier::Base => 1,
            DeviceTier::Pro => 2,
            DeviceTier::Max => 4,
            DeviceTier::Ultra => 8,
        }
    }
}

/// Creating a command buffer without leaking it.
///
/// Metal returns a command buffer autoreleased. A Rust thread has no
/// autorelease pool of its own, so `queue.commandBuffer()` called directly
/// leaves the buffer (and the encoders and resources it retains) alive until
/// the thread exits: about 1.8 KiB per dispatch, without bound. This creates
/// the buffer inside a pool and returns an owned handle, which is all the
/// caller needs.
pub trait CommandQueueExt {
    /// A new command buffer on this queue.
    ///
    /// # Errors
    ///
    /// [`MetalError::CommandBufferCreation`] if the queue declines.
    fn new_command_buffer(&self) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>>;

    /// A new unretained-references command buffer on this queue for synchronous
    /// `DispatchTable` replay where the caller strongly retains every bound buffer
    /// until `waitUntilCompleted` returns.
    ///
    /// Eliminates Metal's per-binding `objc_retain`/`objc_release` and resource-table
    /// overhead across 140+ dispatches per token.
    ///
    /// # Errors
    ///
    /// [`MetalError::CommandBufferCreation`] if the queue declines.
    fn new_command_buffer_unretained(
        &self,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>>;
}

impl CommandQueueExt for ProtocolObject<dyn MTLCommandQueue> {
    fn new_command_buffer(&self) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        objc2::rc::autoreleasepool(|_| self.commandBuffer())
            .ok_or(MetalError::CommandBufferCreation)
    }

    fn new_command_buffer_unretained(
        &self,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        objc2::rc::autoreleasepool(|_| self.commandBufferWithUnretainedReferences())
            .ok_or(MetalError::CommandBufferCreation)
    }
}

// MTLDevice.h defines MTLGPUFamilyApple11 (1011) and MTLGPUFamilyMetal4 (5002).
// objc2-metal 0.3.2 ends at Apple10 / Metal3.
const APPLE_11: MTLGPUFamily = MTLGPUFamily(1011);
const METAL4_FAMILY: MTLGPUFamily = MTLGPUFamily(5002);

/// The GPU family the device reports supporting, highest first.
fn gpu_family_of(device: &ProtocolObject<dyn MTLDevice>) -> AppleGPUFamily {
    [
        (APPLE_11, AppleGPUFamily::Apple11),
        (MTLGPUFamily::Apple10, AppleGPUFamily::Apple10),
        (MTLGPUFamily::Apple9, AppleGPUFamily::Apple9),
        (MTLGPUFamily::Apple8, AppleGPUFamily::Apple8),
        (MTLGPUFamily::Apple7, AppleGPUFamily::Apple7),
    ]
    .into_iter()
    .find(|&(family, _)| device.supportsFamily(family))
    .map_or(AppleGPUFamily::Unknown, |(_, ours)| ours)
}

/// Installed physical memory, independent of Metal device availability.
pub fn system_memory_bytes() -> u64 {
    NSProcessInfo::processInfo().physicalMemory()
}

/// Whether the OS is at least macOS `major.minor`.
fn os_at_least(major: isize, minor: isize) -> bool {
    NSProcessInfo::processInfo().isOperatingSystemAtLeastVersion(NSOperatingSystemVersion {
        majorVersion: major,
        minorVersion: minor,
        patchVersion: 0,
    })
}

/// Whether the OS is macOS 26.2 or later, where the Metal 4 tensor operations
/// the neural accelerators run are supported.
fn os_at_least_26_2() -> bool {
    os_at_least(26, 2)
}

// ─────────────────────────────────────────────────────────────────────────────
// Memory bandwidth
// ─────────────────────────────────────────────────────────────────────────────

/// Layout version of the bandwidth cache file. Bumping it ignores every entry
/// an older layout (or an older table) wrote.
const BANDWIDTH_CACHE_VERSION: u32 = 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MemoryBandwidthCacheEntry {
    bandwidth_gbps: f64,
    source: MemoryBandwidthSource,
}

fn memory_bandwidth_cache_key(
    name: &str,
    arch_gen: u32,
    tier: DeviceTier,
    gpu_cores: u32,
    die_count: u32,
) -> String {
    format!("v{BANDWIDTH_CACHE_VERSION}:{name}:g{arch_gen}:{tier:?}:{gpu_cores}:{die_count}")
}

fn memory_bandwidth_cache_path() -> Option<PathBuf> {
    dirs::cache_dir().map(|path| {
        path.join("pmetal")
            .join("context")
            .join("memory_bandwidth.json")
    })
}

fn binary_archive_cache_path(arch: &str) -> Option<PathBuf> {
    let hash = crate::pipeline::embedded_msl_hash();
    let safe_arch: String = arch
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    dirs::cache_dir().map(|path| {
        path.join("pmetal")
            .join("metal_archive")
            .join(format!("{safe_arch}_{hash:016x}.metalarchive"))
    })
}

fn load_memory_bandwidth_cache(path: &Path) -> Option<HashMap<String, MemoryBandwidthCacheEntry>> {
    let contents = fs::read_to_string(path).ok()?;
    serde_json::from_str(&contents).ok()
}

/// A measured figure is believable if it is finite and within reach of the
/// chip's peak: a copy can't beat the bus, and one far below it means the GPU
/// was busy with something else. Without a published peak, only a sanity range.
fn measured_bandwidth_is_plausible(bandwidth_gbps: f64, spec_gbps: Option<f64>) -> bool {
    if !bandwidth_gbps.is_finite() {
        return false;
    }
    match spec_gbps {
        Some(spec) => (0.25 * spec..=1.1 * spec).contains(&bandwidth_gbps),
        None => (25.0..=2_000.0).contains(&bandwidth_gbps),
    }
}

/// Only a measurement is worth keeping; a spec-table value is recomputed for free.
fn load_cached_memory_bandwidth(
    path: &Path,
    cache_key: &str,
    spec_gbps: Option<f64>,
) -> Option<MemoryBandwidthCacheEntry> {
    let entry = load_memory_bandwidth_cache(path)?.remove(cache_key)?;
    (entry.source == MemoryBandwidthSource::MeasuredGpuCopy
        && measured_bandwidth_is_plausible(entry.bandwidth_gbps, spec_gbps))
    .then_some(entry)
}

fn store_cached_memory_bandwidth(path: &Path, cache_key: &str, entry: &MemoryBandwidthCacheEntry) {
    let Some(parent) = path.parent() else {
        return;
    };
    if let Err(error) = fs::create_dir_all(parent) {
        debug!(
            "Skipping bandwidth cache write, failed to create {}: {}",
            parent.display(),
            error
        );
        return;
    }

    let mut cache = load_memory_bandwidth_cache(path).unwrap_or_default();
    cache.insert(cache_key.to_string(), entry.clone());

    // A temp file named for this process, so two processes writing at once
    // each rename a complete file.
    let tmp_path = path.with_extension(format!("json.{}.tmp", std::process::id()));
    let Ok(json) = serde_json::to_string_pretty(&cache) else {
        return;
    };
    if fs::write(&tmp_path, json).is_err() {
        return;
    }
    if fs::rename(&tmp_path, path).is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
}

fn measured_copy_buffer_size_bytes(recommended_working_set_size: u64) -> usize {
    let quarter_working_set = (recommended_working_set_size / 4) as usize;
    quarter_working_set.clamp(32 * 1024 * 1024, 128 * 1024 * 1024)
}

/// The best copy bandwidth in GB/s over a few runs of a vectorized copy,
/// timed by the GPU's own clock rather than the host's, so command-buffer
/// submission and wake-up latency don't count against the bus.
fn measure_gpu_copy_bandwidth_gbps(
    device: &ProtocolObject<dyn MTLDevice>,
    command_queue: &ProtocolObject<dyn MTLCommandQueue>,
    pipeline_cache: &mut PipelineCache,
    recommended_working_set_size: u64,
) -> Result<f64> {
    let copy_bytes = measured_copy_buffer_size_bytes(recommended_working_set_size);
    let element_count = copy_bytes
        .checked_div(std::mem::size_of::<f32>())
        .ok_or_else(|| MetalError::InvalidConfig("bandwidth probe size underflow".to_string()))?;
    let vec_count = element_count / 4;
    if vec_count == 0 {
        return Err(MetalError::InvalidConfig(
            "bandwidth probe buffer too small".to_string(),
        ));
    }

    let pipeline = pipeline_cache.get_or_create_pipeline(device, "bandwidth_probe_f32", None)?;

    let options =
        MTLResourceOptions::StorageModePrivate | MTLResourceOptions::HazardTrackingModeTracked;
    let src = device
        .newBufferWithLength_options(copy_bytes, options)
        .ok_or_else(|| MetalError::BufferCreation {
            size: copy_bytes,
            reason: "bandwidth probe src".to_string(),
        })?;
    let dst = device
        .newBufferWithLength_options(copy_bytes, options)
        .ok_or_else(|| MetalError::BufferCreation {
            size: copy_bytes,
            reason: "bandwidth probe dst".to_string(),
        })?;

    let max_threads = pipeline.maxTotalThreadsPerThreadgroup();
    let threads_per_threadgroup = max_threads.clamp(32, 256).div_ceil(32) * 32;
    let threadgroups = vec_count.div_ceil(threads_per_threadgroup);

    // One copy; returns the seconds the GPU spent on it.
    let copy = |src: &Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>,
                dst: &Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>|
     -> Result<f64> {
        let command_buffer = command_queue.new_command_buffer()?;
        let encoder = command_buffer
            .computeCommandEncoder()
            .ok_or(MetalError::EncoderCreation)?;
        encoder.setComputePipelineState(&pipeline);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(src), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(dst), 0, 1);
            let count = vec_count as u32;
            let count_ptr = NonNull::from(&count).cast();
            encoder.setBytes_length_atIndex(count_ptr, std::mem::size_of_val(&count), 2);
        }

        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: threadgroups,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: threads_per_threadgroup,
                height: 1,
                depth: 1,
            },
        );
        encoder.endEncoding();
        command_buffer.commit();
        command_buffer.waitUntilCompleted();

        if let Some(error) = command_buffer.error() {
            return Err(MetalError::ExecutionFailed(error.to_string()));
        }

        Ok(command_buffer.GPUEndTime() - command_buffer.GPUStartTime())
    };

    for _ in 0..2 {
        copy(&src, &dst)?;
        copy(&dst, &src)?;
    }

    let mut best_seconds = f64::INFINITY;
    for i in 0..6 {
        let seconds = if i % 2 == 0 {
            copy(&src, &dst)?
        } else {
            copy(&dst, &src)?
        };
        if seconds > 0.0 {
            best_seconds = best_seconds.min(seconds);
        }
    }
    if !best_seconds.is_finite() {
        return Err(MetalError::ExecutionFailed(
            "bandwidth probe reported no GPU time".to_string(),
        ));
    }

    // Each copy reads the buffer once and writes it once.
    Ok(copy_bytes as f64 * 2.0 / best_seconds / 1e9)
}

/// Memory bandwidth for a chip: the cached measurement if there is one, else a
/// new measurement, else the published peak.
///
/// Only a believable measurement is cached. A failed or implausible one (the
/// GPU was busy, the probe errored) falls back to the peak *without* being
/// stored, so the next start measures again instead of keeping the fallback.
fn resolve_memory_bandwidth_with(
    cache_path: Option<&Path>,
    cache_key: &str,
    spec_gbps: Option<f64>,
    fallback_gbps: f64,
    measure: impl FnOnce() -> Result<f64>,
) -> (f64, MemoryBandwidthSource) {
    let peak = spec_gbps.unwrap_or(fallback_gbps);

    if let Some(path) = cache_path
        && let Some(entry) = load_cached_memory_bandwidth(path, cache_key, spec_gbps)
    {
        return (entry.bandwidth_gbps, entry.source);
    }

    match measure() {
        Ok(measured) if measured_bandwidth_is_plausible(measured, spec_gbps) => {
            if let Some(path) = cache_path {
                store_cached_memory_bandwidth(
                    path,
                    cache_key,
                    &MemoryBandwidthCacheEntry {
                        bandwidth_gbps: measured,
                        source: MemoryBandwidthSource::MeasuredGpuCopy,
                    },
                );
            }
            (measured, MemoryBandwidthSource::MeasuredGpuCopy)
        }
        Ok(measured) => {
            debug!("Ignoring implausible bandwidth measurement {measured:.1} GB/s");
            (peak, MemoryBandwidthSource::SpecTableFallback)
        }
        Err(error) => {
            debug!("Bandwidth measurement failed: {error}");
            (peak, MemoryBandwidthSource::SpecTableFallback)
        }
    }
}

impl MetalContext {
    /// Probe whether a Metal device is visible to this process without
    /// constructing the full context or loading kernel libraries.
    pub fn device_available() -> bool {
        *DEVICE_AVAILABLE.get_or_init(|| MTLCreateSystemDefaultDevice().is_some())
    }

    /// Get the global Metal context, initializing it if necessary.
    ///
    /// This is the recommended way to obtain a Metal context, as it ensures
    /// only one context exists per process (which is optimal for Metal).
    ///
    /// # Errors
    ///
    /// Returns an error if no Metal device is available.
    pub fn global() -> Result<Arc<MetalContext>> {
        GLOBAL_CONTEXT
            .get_or_init(|| {
                MetalContext::new().map(Arc::new).map_err(|e| {
                    tracing::error!("Failed to initialize Metal context: {}", e);
                    e
                })
            })
            .clone()
    }

    /// Create a new Metal context.
    ///
    /// Prefer using [`MetalContext::global()`] unless you have a specific
    /// need for multiple contexts.
    pub fn new() -> Result<Self> {
        // Get the default Metal device
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;

        info!("Initialized Metal device: {}", device.name());

        // Create command queue
        let command_queue = device
            .newCommandQueue()
            .ok_or(MetalError::CommandQueueCreation)?;

        // Ask the device what it is.
        let name = device.name().to_string();
        let architecture = device.architecture().name().to_string();
        let architecture_gen = chip::architecture_gen(&architecture);
        let gpu_family = gpu_family_of(&device);
        let device_tier = chip::tier_from_name(&name);
        let gpu_core_count = chip::registry_gpu_core_count()
            .unwrap_or_else(|| chip::full_bin_gpu_cores(architecture_gen, device_tier));
        let ane_core_count = chip::ane_cores(device_tier);
        // An Ultra is two Max dies joined by UltraFusion.
        let die_count = if device_tier == DeviceTier::Ultra {
            2
        } else {
            1
        };
        let is_ultra_fusion = die_count > 1;
        let recommended_working_set_size = device.recommendedMaxWorkingSetSize();
        let has_nax = chip::has_neural_accelerators(&architecture, os_at_least_26_2());
        let supports_metal4 = device.supportsFamily(METAL4_FAMILY);

        // Apple9+ features
        let is_apple9_plus = gpu_family >= AppleGPUFamily::Apple9;

        // Create pipeline cache, attach persistent MTLBinaryArchive when writable,
        // and load compiled metallibs (or compile embedded MSL at runtime into
        // dual Safe + Fast libraries under `cfg(pmetal_runtime_msl_fallback)`).
        let mut cache = PipelineCache::new();
        if let Some(archive_path) = binary_archive_cache_path(&architecture) {
            let _ = cache.attach_binary_archive(&device, archive_path);
        }

        #[cfg(not(pmetal_runtime_msl_fallback))]
        {
            cache.load_library(&device, METAL_LIBRARY_BYTES)?;
            info!(
                "Loaded Metal library ({} bytes, {} kernels available)",
                METAL_LIBRARY_BYTES.len(),
                cache.function_count()
            );

            // Load Metal 4 / MPP library whenever the device supports Metal 4
            // (decoupled from M5+ NAX detection).
            #[cfg(has_metal4)]
            if supports_metal4 {
                match cache.load_metal4_library(&device, METAL4_LIBRARY_BYTES) {
                    Ok(()) => {
                        info!(
                            "Loaded Metal 4 / MPP library ({} bytes, {} kernels)",
                            METAL4_LIBRARY_BYTES.len(),
                            cache.metal4_function_count()
                        );
                    }
                    Err(e) => {
                        info!("Metal 4 library available but failed to load: {e}");
                    }
                }
            }
        }

        #[cfg(pmetal_runtime_msl_fallback)]
        {
            let os_ver = NSProcessInfo::processInfo().operatingSystemVersion();
            let (m3_count, m4_count) = cache.load_embedded_msl_dual(
                &device,
                supports_metal4,
                os_ver.majorVersion,
                os_ver.minorVersion,
            )?;
            info!(
                "Runtime MSL fallback compiled {} Metal 3 shader(s) (dual Safe+Fast) and {} Metal 4 shader(s)",
                m3_count, m4_count
            );
        }

        let spec_gbps = chip::spec_bandwidth_gbps(architecture_gen, device_tier, gpu_core_count);
        let (memory_bandwidth_gbps, memory_bandwidth_source) = resolve_memory_bandwidth_with(
            memory_bandwidth_cache_path().as_deref(),
            &memory_bandwidth_cache_key(
                &name,
                architecture_gen,
                device_tier,
                gpu_core_count,
                die_count,
            ),
            spec_gbps,
            chip::tier_bandwidth_gbps(device_tier),
            || {
                measure_gpu_copy_bandwidth_gbps(
                    &device,
                    &command_queue,
                    &mut cache,
                    recommended_working_set_size,
                )
            },
        );

        let properties = DeviceProperties {
            name: name.clone(),
            max_threads_per_threadgroup: device.maxThreadsPerThreadgroup().width as u64,
            max_threadgroup_memory_length: device.maxThreadgroupMemoryLength() as u64,
            has_unified_memory: device.hasUnifiedMemory(),
            recommended_working_set_size,
            max_buffer_length: device.maxBufferLength() as u64,
            gpu_family,
            device_tier,
            has_dynamic_caching: is_apple9_plus,
            has_hardware_ray_tracing: is_apple9_plus,
            has_mesh_shaders: is_apple9_plus,
            has_nax,
            supports_metal4,
            architecture_gen,
            memory_bandwidth_gbps,
            memory_bandwidth_source,
            gpu_core_count,
            ane_core_count,
            die_count,
            is_ultra_fusion,
        };

        debug!("Device properties: {:?}", properties);
        info!(
            "GPU: {} (Metal family {:?}, gen {}, tier {:?}), {} cores{}, {:.0} GB/s [{:?}], Metal4: {}, NAX: {}, ANE: {} cores",
            properties.name,
            properties.gpu_family,
            properties.architecture_gen,
            properties.device_tier,
            properties.gpu_core_count,
            if properties.is_ultra_fusion {
                format!(" ({} dies, UltraFusion)", properties.die_count)
            } else {
                String::new()
            },
            properties.memory_bandwidth_gbps,
            properties.memory_bandwidth_source,
            properties.supports_metal4,
            properties.has_nax,
            properties.ane_core_count,
        );

        let pipeline_cache = RwLock::new(cache);
        let residency = Arc::new(ResidencyGuard::new(&device, &command_queue));

        Ok(Self {
            device,
            command_queue,
            pipeline_cache,
            properties,
            residency,
            purgeable: PurgeableAccounting::default(),
            gpu_error: Mutex::new(None),
            gpu_error_flag: AtomicBool::new(false),
            gpu_wait_timeout_ms: AtomicU64::new(DEFAULT_GPU_WAIT_TIMEOUT_MS),
        })
    }

    /// Get a reference to the Metal device.
    #[inline]
    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    /// Get a reference to the command queue.
    #[inline]
    pub fn command_queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.command_queue
    }

    /// Get device properties.
    #[inline]
    pub fn properties(&self) -> &DeviceProperties {
        &self.properties
    }

    /// Get read access to the pipeline cache.
    #[inline]
    pub fn pipeline_cache(&self) -> RwLockReadGuard<'_, PipelineCache> {
        read_locked(&self.pipeline_cache)
    }

    /// Get write access to the pipeline cache.
    #[inline]
    pub fn pipeline_cache_mut(&self) -> RwLockWriteGuard<'_, PipelineCache> {
        write_locked(&self.pipeline_cache)
    }

    /// Whether the device reports `MTLGPUFamily::Metal4` (`5002`) support.
    #[inline]
    pub fn supports_metal4(&self) -> bool {
        self.properties.supports_metal4
    }

    /// Borrow the context's `MTLResidencySet` handle (if active) so Metal 4
    /// command queues/buffers can attach it via `addResidencySet:` /
    /// `useResidencySet:`.
    pub(crate) fn residency_set(&self) -> Option<Retained<ProtocolObject<dyn MTLResidencySet>>> {
        self.residency.residency_set()
    }

    /// Whether the Metal 4 / MPP kernels can run on this device: the device has
    /// neural accelerators the OS can drive and a Metal 4 library (precompiled
    /// or runtime-compiled) loaded.
    pub fn supports_mpp(&self) -> bool {
        self.properties.has_nax && self.pipeline_cache().has_metal4_library()
    }

    /// Hot-swap the primary Metal 3 `.metallib` from disk without reloading
    /// any weight buffers.
    pub fn reload_metallib(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|e| {
            MetalError::LibraryLoad(format!("failed to read {}: {e}", path.display()))
        })?;
        self.pipeline_cache_mut()
            .reload_metallib(&self.device, &bytes)
    }

    /// Hot-swap the Metal 4 / MPP `.metallib` from disk without reloading any
    /// weight buffers.
    pub fn reload_metal4_metallib(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|e| {
            MetalError::LibraryLoad(format!("failed to read {}: {e}", path.display()))
        })?;
        self.pipeline_cache_mut()
            .reload_metal4_metallib(&self.device, &bytes)
    }

    /// Flush any newly compiled pipeline binaries into the attached
    /// `MTLBinaryArchive` cache file on disk.
    pub fn flush_binary_archive(&self) -> Result<bool> {
        self.pipeline_cache_mut().flush_binary_archive()
    }

    /// Maximum recommended pinned-weight memory budget (`85%` of
    /// `recommendedMaxWorkingSetSize`).
    #[inline]
    #[must_use]
    pub fn device_memory_budget_bytes(&self) -> u64 {
        ((self.properties.recommended_working_set_size as f64) * MAX_RESIDENCY_BUDGET_FRACTION)
            as u64
    }

    /// Current residency working-set budget expressed as a fraction of
    /// `recommendedMaxWorkingSetSize` (`0.0` = unbounded or inactive).
    #[inline]
    #[must_use]
    pub fn residency_budget_fraction(&self) -> f64 {
        let ws = self.properties.recommended_working_set_size;
        if ws == 0 {
            0.0
        } else {
            self.residency.budget_bytes() as f64 / ws as f64
        }
    }

    /// Set the residency working-set budget as a fraction of
    /// `recommendedMaxWorkingSetSize` (`0.0` disables the cap; non-zero values
    /// must be in `(0.0, 0.85]`). Returns bytes evicted if lowered.
    pub fn set_residency_budget_fraction(&self, fraction: f64) -> Result<u64> {
        if !fraction.is_finite() || fraction < 0.0 || fraction > MAX_RESIDENCY_BUDGET_FRACTION {
            return Err(MetalError::InvalidConfig(format!(
                "residency budget fraction {fraction} out of allowed range [0.0, {MAX_RESIDENCY_BUDGET_FRACTION}]"
            )));
        }
        let budget = if fraction == 0.0 {
            0
        } else {
            ((self.properties.recommended_working_set_size as f64) * fraction) as u64
        };
        Ok(self.set_residency_budget_bytes(budget))
    }

    /// Latch a sticky GPU fault message if no fault is currently recorded.
    pub fn record_gpu_error(&self, message: impl Into<String>) {
        let mut slot = self.gpu_error.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            let msg = message.into();
            warn!(error = %msg, "Latched sticky GPU fault");
            *slot = Some(msg);
            self.gpu_error_flag.store(true, Ordering::Release);
        }
    }

    /// Lock-free check for whether a sticky GPU fault is latched.
    #[inline]
    #[must_use]
    pub fn has_gpu_error(&self) -> bool {
        self.gpu_error_flag.load(Ordering::Acquire)
    }

    /// Return the latched sticky GPU fault message, if any.
    #[must_use]
    pub fn gpu_error(&self) -> Option<String> {
        if !self.has_gpu_error() {
            return None;
        }
        self.gpu_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Clear the sticky GPU fault latch after recovery.
    pub fn clear_gpu_error(&self) {
        let mut slot = self.gpu_error.lock().unwrap_or_else(|e| e.into_inner());
        *slot = None;
        self.gpu_error_flag.store(false, Ordering::Release);
    }

    /// Configured GPU wait timeout in milliseconds.
    #[inline]
    #[must_use]
    pub fn gpu_wait_timeout_ms(&self) -> u64 {
        self.gpu_wait_timeout_ms.load(Ordering::Relaxed)
    }

    /// Configured GPU wait timeout as a [`Duration`].
    #[inline]
    #[must_use]
    pub fn gpu_wait_timeout(&self) -> Duration {
        Duration::from_millis(self.gpu_wait_timeout_ms())
    }

    /// Update the GPU wait timeout in milliseconds (clamped to `>= 1`).
    #[inline]
    pub fn set_gpu_wait_timeout_ms(&self, ms: u64) {
        self.gpu_wait_timeout_ms.store(ms.max(1), Ordering::Relaxed);
    }

    /// Check if this device supports the Neural Engine.
    ///
    /// When the `ane` feature is enabled, this attempts to load the private
    /// `AppleNeuralEngine.framework` at runtime. Returns `true` on M1+ hardware.
    /// Without the `ane` feature, always returns `false`.
    #[inline]
    pub fn supports_neural_engine(&self) -> bool {
        #[cfg(feature = "ane")]
        {
            crate::ane::runtime::AneRuntime::global().is_ok()
        }
        #[cfg(not(feature = "ane"))]
        {
            false
        }
    }

    /// Get the maximum recommended batch size for a given operation.
    ///
    /// This takes into account the device's memory and compute capabilities.
    pub fn recommended_batch_size(&self, bytes_per_element: usize) -> usize {
        // Use about 25% of recommended working set for a single operation
        let available = self.properties.recommended_working_set_size / 4;
        (available as usize / bytes_per_element).max(1)
    }

    /// Whether an `MTLResidencySet` keep-resident guard is active on this context.
    #[inline]
    pub fn residency_set_active(&self) -> bool {
        self.residency.is_active()
    }

    /// Whether the lazy `pmetal-metal-residency` background flush/renewal thread
    /// has been started (remains `false` until the first buffer is registered).
    #[inline]
    pub fn residency_thread_running(&self) -> bool {
        self.residency.is_thread_running()
    }

    /// Flush any pending batched residency set additions or removals via a
    /// single `MTLResidencySet::commit()`.
    #[inline]
    pub fn flush_residency(&self) {
        self.residency.flush();
    }

    /// Total number of batched `MTLResidencySet::commit()` calls executed so far.
    #[inline]
    pub fn residency_commit_count(&self) -> u64 {
        self.residency.commit_count()
    }

    /// Bytes currently committed to the context's `MTLResidencySet`.
    #[inline]
    pub fn resident_allocated_bytes(&self) -> u64 {
        self.residency.allocated_size()
    }

    /// Configured residency working-set byte budget (`0` = unbounded or inactive).
    #[inline]
    pub fn residency_budget_bytes(&self) -> u64 {
        self.residency.budget_bytes()
    }

    /// Update the residency working-set byte budget (`0` disables the cap).
    ///
    /// If the new budget is lower than currently tracked resident bytes, oldest
    /// resident buffers are evicted from the `MTLResidencySet` immediately (the
    /// `MTLBuffer` allocations themselves remain live at unchanged GPU
    /// addresses) and the total evicted bytes are returned.
    #[inline]
    pub fn set_residency_budget_bytes(&self, budget_bytes: u64) -> u64 {
        self.residency.set_budget_bytes(budget_bytes)
    }

    /// Snapshot working-set residency budget, utilization, pressure, and eviction stats.
    #[inline]
    pub fn residency_stats(&self) -> ResidencyStats {
        self.residency.stats()
    }

    /// Query a Metal buffer's current `MTLPurgeableState` without modifying it.
    pub fn buffer_purgeable_state(buffer: &ProtocolObject<dyn MTLBuffer>) -> PurgeableState {
        Self::set_buffer_purgeable_state(buffer, PurgeableState::KeepCurrent)
    }

    /// Transition a Metal buffer's `MTLPurgeableState` and return its previous state.
    ///
    /// Callers must ensure no in-flight GPU command buffers are reading or
    /// writing `buffer` when transitioning it to [`PurgeableState::Volatile`]
    /// or [`PurgeableState::Empty`].
    pub fn set_buffer_purgeable_state(
        buffer: &ProtocolObject<dyn MTLBuffer>,
        state: PurgeableState,
    ) -> PurgeableState {
        let target = state.to_mtl();
        objc2::rc::autoreleasepool(|_| {
            #[allow(unsafe_code)]
            // SAFETY: `MTLBuffer` inherits `MTLResource`, which implements
            // `-setPurgeableState:` taking and returning `MTLPurgeableState`
            // (`NSUInteger`). The buffer reference is live for the call.
            let prev: MTLPurgeableState = unsafe { msg_send![buffer, setPurgeableState: target] };
            PurgeableState::from_mtl(prev)
        })
    }

    /// Mark idle weight/cache buffers `MTLPurgeableState::Volatile` so macOS
    /// can shed their physical RAM pages under pressure without deallocating
    /// the buffers or mutating their GPU virtual addresses.
    ///
    /// Buffers currently pinned in this context's `MTLResidencySet` are
    /// temporarily unpinned so the OS can reclaim their physical pages, and are
    /// re-pinned automatically by [`restore_buffers_non_volatile`](Self::restore_buffers_non_volatile).
    pub fn mark_buffers_volatile<'a, I>(&self, buffers: I) -> SheddingReport
    where
        I: IntoIterator<Item = &'a ProtocolObject<dyn MTLBuffer>>,
    {
        let bufs: Vec<&'a ProtocolObject<dyn MTLBuffer>> = buffers.into_iter().collect();
        let mut unpinned_any = false;
        for &buffer in &bufs {
            if self.residency.suspend_for_shedding(buffer) {
                unpinned_any = true;
            }
        }
        // Commit residency-set removals strictly before marking pages volatile.
        if unpinned_any {
            self.residency.flush();
        }
        let mut report = SheddingReport::default();
        for &buffer in &bufs {
            report.buffers_processed += 1;
            let len = buffer.length() as u64;
            let prev = Self::set_buffer_purgeable_state(buffer, PurgeableState::Volatile);
            match prev {
                PurgeableState::NonVolatile => {
                    report.buffers_shed += 1;
                    report.shed_bytes = report.shed_bytes.saturating_add(len);
                    self.purgeable
                        .current_volatile_bytes
                        .fetch_add(len, Ordering::Relaxed);
                    self.purgeable
                        .shed_transitions
                        .fetch_add(1, Ordering::Relaxed);
                }
                PurgeableState::Empty => {
                    report.already_empty_bytes = report.already_empty_bytes.saturating_add(len);
                }
                PurgeableState::Volatile | PurgeableState::KeepCurrent => {}
            }
        }
        report
    }

    /// Immediately discard physical backing pages for idle buffers by setting
    /// `MTLPurgeableState::Empty` while keeping buffer handles and addresses
    /// allocated for deterministic reload.
    ///
    /// # Safety
    /// Callers must ensure no GPU command buffer is currently accessing and no
    /// live Rust slice borrows any of `buffers`, since physical backing pages
    /// are discarded immediately.
    #[allow(unsafe_code)]
    pub unsafe fn mark_buffers_empty<'a, I>(&self, buffers: I) -> SheddingReport
    where
        I: IntoIterator<Item = &'a ProtocolObject<dyn MTLBuffer>>,
    {
        let bufs: Vec<&'a ProtocolObject<dyn MTLBuffer>> = buffers.into_iter().collect();
        let mut unpinned_any = false;
        for &buffer in &bufs {
            if self.residency.suspend_for_shedding(buffer) {
                unpinned_any = true;
            }
        }
        // Commit residency-set removals strictly before discarding backing pages.
        if unpinned_any {
            self.residency.flush();
        }
        let mut report = SheddingReport::default();
        for &buffer in &bufs {
            report.buffers_processed += 1;
            let len = buffer.length() as u64;
            let prev = Self::set_buffer_purgeable_state(buffer, PurgeableState::Empty);
            match prev {
                PurgeableState::NonVolatile => {
                    report.buffers_shed += 1;
                    report.shed_bytes = report.shed_bytes.saturating_add(len);
                    self.purgeable
                        .shed_transitions
                        .fetch_add(1, Ordering::Relaxed);
                }
                PurgeableState::Volatile => {
                    report.buffers_shed += 1;
                    report.shed_bytes = report.shed_bytes.saturating_add(len);
                    self.purgeable.sub_volatile_bytes(len);
                    self.purgeable
                        .shed_transitions
                        .fetch_add(1, Ordering::Relaxed);
                }
                PurgeableState::Empty => {
                    report.already_empty_bytes = report.already_empty_bytes.saturating_add(len);
                }
                PurgeableState::KeepCurrent => {}
            }
        }
        report
    }

    /// Restore shed buffers back to `MTLPurgeableState::NonVolatile` before
    /// resuming GPU work, reporting any buffers whose pages were reclaimed by
    /// the OS (`buffers_purged > 0` / `reclaimed_bytes > 0`) and require reload.
    pub fn restore_buffers_non_volatile<'a, I>(&self, buffers: I) -> RestoreReport
    where
        I: IntoIterator<Item = &'a ProtocolObject<dyn MTLBuffer>>,
    {
        let mut report = RestoreReport::default();
        for buffer in buffers {
            report.buffers_processed += 1;
            let len = buffer.length() as u64;
            let prev = Self::set_buffer_purgeable_state(buffer, PurgeableState::NonVolatile);
            self.purgeable
                .restore_transitions
                .fetch_add(1, Ordering::Relaxed);
            match prev {
                PurgeableState::Empty => {
                    report.buffers_purged += 1;
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(len);
                    self.purgeable.sub_volatile_bytes(len);
                    self.purgeable
                        .reclaimed_bytes
                        .fetch_add(len, Ordering::Relaxed);
                    self.purgeable
                        .purged_restores
                        .fetch_add(1, Ordering::Relaxed);
                }
                PurgeableState::Volatile => {
                    report.buffers_intact += 1;
                    report.restored_bytes = report.restored_bytes.saturating_add(len);
                    self.purgeable.sub_volatile_bytes(len);
                }
                PurgeableState::NonVolatile | PurgeableState::KeepCurrent => {
                    report.buffers_intact += 1;
                    report.restored_bytes = report.restored_bytes.saturating_add(len);
                }
            }
            self.residency.resume_after_restore(buffer);
        }
        report
    }

    /// Snapshot cumulative purgeable-state shedding and reclaimed-byte telemetry.
    #[inline]
    pub fn purgeable_stats(&self) -> PurgeableStats {
        self.purgeable.snapshot()
    }

    /// Register a Metal buffer with the keep-resident set (no-op when unsupported).
    #[inline]
    pub fn register_resident_buffer(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        let _ = self.residency.register(buffer);
    }

    /// Remove a Metal buffer from the keep-resident set.
    #[inline]
    pub fn unregister_resident_buffer(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        self.residency.unregister(buffer);
    }

    /// Register `buffer` and return an RAII drop ticket that unregisters it
    /// when the last reference drops.
    pub(crate) fn track_resident_buffer(
        &self,
        buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    ) -> Option<Arc<ResidencyTicket>> {
        if !self.residency.register(&buffer) {
            return None;
        }
        Some(Arc::new(ResidencyTicket {
            guard: Arc::clone(&self.residency),
            buffer,
        }))
    }
}

impl Drop for MetalContext {
    fn drop(&mut self) {
        self.residency.detach_from_queue(&self.command_queue);
    }
}

// SAFETY: the Metal device, command queue and pipeline states a context holds
// are documented as safe to use from any thread (Apple's Metal Programming
// Guide: "Command queues, devices, libraries and pipeline states are thread
// safe"). The pipeline cache is behind a lock.
unsafe impl Send for MetalContext {}
// SAFETY: see above.
unsafe impl Sync for MetalContext {}

impl std::fmt::Debug for MetalContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalContext")
            .field("device", &self.properties.name)
            .field("unified_memory", &self.properties.has_unified_memory)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use tempfile::tempdir;

    #[test]
    fn test_context_creation() {
        let ctx = MetalContext::new();
        assert!(
            ctx.is_ok(),
            "Should be able to create Metal context on macOS"
        );

        let ctx = ctx.unwrap();
        assert!(!ctx.properties().name.is_empty());
        assert!(ctx.properties().has_unified_memory);
    }

    #[test]
    fn test_global_context() {
        let ctx1 = MetalContext::global().unwrap();
        let ctx2 = MetalContext::global().unwrap();

        // Should be the same instance
        assert!(Arc::ptr_eq(&ctx1, &ctx2));
    }

    #[test]
    fn test_unknown_family_ordering() {
        // Unknown must be less than all known families
        assert!(AppleGPUFamily::Unknown < AppleGPUFamily::Apple7);
        assert!(AppleGPUFamily::Unknown < AppleGPUFamily::Apple10);
        // Known families are ordered correctly
        assert!(AppleGPUFamily::Apple7 < AppleGPUFamily::Apple8);
        assert!(AppleGPUFamily::Apple9 < AppleGPUFamily::Apple10);
        assert!(AppleGPUFamily::Apple10 < AppleGPUFamily::Apple11);
    }

    /// Every figure on a live context is the device's own answer, and agrees
    /// with a second way of asking.
    #[test]
    fn a_live_context_reports_what_the_device_says() {
        let ctx = MetalContext::new().unwrap();
        let props = ctx.properties();
        let device = ctx.device();

        // The family is what `supportsFamily` says, not a guess from the name.
        let expected = if device.supportsFamily(APPLE_11) {
            AppleGPUFamily::Apple11
        } else if device.supportsFamily(MTLGPUFamily::Apple10) {
            AppleGPUFamily::Apple10
        } else if device.supportsFamily(MTLGPUFamily::Apple9) {
            AppleGPUFamily::Apple9
        } else if device.supportsFamily(MTLGPUFamily::Apple8) {
            AppleGPUFamily::Apple8
        } else if device.supportsFamily(MTLGPUFamily::Apple7) {
            AppleGPUFamily::Apple7
        } else {
            AppleGPUFamily::Unknown
        };
        assert_eq!(props.gpu_family, expected);
        // A virtual GPU (a hosted CI runner's) supports no Apple family and
        // has no architecture generation to check against one.
        if expected == AppleGPUFamily::Unknown {
            return;
        }

        // The generation is the architecture name's, and fits the family.
        let architecture = device.architecture().name().to_string();
        assert_eq!(
            props.architecture_gen,
            chip::architecture_gen(&architecture)
        );
        assert!(props.architecture_gen >= 13, "{architecture}");
        match props.architecture_gen {
            13 => assert_eq!(expected, AppleGPUFamily::Apple7),
            14 => assert_eq!(expected, AppleGPUFamily::Apple8),
            15 | 16 => assert_eq!(expected, AppleGPUFamily::Apple9),
            17 => assert_eq!(expected, AppleGPUFamily::Apple10),
            // Future architectures can share a family.
            _ => assert!(props.is_apple10_or_newer(), "{architecture}"),
        }
        assert_eq!(props.is_apple11_or_newer(), device.supportsFamily(APPLE_11));

        // NAX only where the generation has the accelerators.
        assert_eq!(props.supports_metal4, device.supportsFamily(METAL4_FAMILY));
        assert_eq!(ctx.supports_metal4(), props.supports_metal4);
        if props.architecture_gen < 17 {
            assert!(!props.has_nax);
            assert!(!ctx.supports_mpp());
        }

        // The core count is the registry's, and the bandwidth is of that part.
        assert_eq!(Some(props.gpu_core_count), chip::registry_gpu_core_count());
        let spec = chip::spec_bandwidth_gbps(
            props.architecture_gen,
            props.device_tier,
            props.gpu_core_count,
        );
        assert!(
            measured_bandwidth_is_plausible(props.memory_bandwidth_gbps, spec),
            "{} GB/s on {} ({} cores)",
            props.memory_bandwidth_gbps,
            props.name,
            props.gpu_core_count
        );
        assert_eq!(
            props.is_ultra_fusion,
            props.device_tier == DeviceTier::Ultra
        );
        assert_eq!(
            props.recommended_working_set_size,
            device.recommendedMaxWorkingSetSize()
        );
    }

    #[test]
    fn test_memory_bandwidth_cache_key_tracks_device_shape() {
        let key = memory_bandwidth_cache_key("Apple M4 Max", 16, DeviceTier::Max, 32, 1);
        assert_eq!(key, "v2:Apple M4 Max:g16:Max:32:1");
        // A binned part is a different machine from the full one.
        assert_ne!(
            key,
            memory_bandwidth_cache_key("Apple M4 Max", 16, DeviceTier::Max, 40, 1)
        );
    }

    #[test]
    fn test_measured_bandwidth_plausibility_filter() {
        assert!(measured_bandwidth_is_plausible(300.0, None));
        assert!(!measured_bandwidth_is_plausible(0.0, None));
        assert!(!measured_bandwidth_is_plausible(10_000.0, None));
        assert!(!measured_bandwidth_is_plausible(f64::NAN, None));
        // Against a published peak: not above it, not a fraction of it.
        assert!(measured_bandwidth_is_plausible(480.0, Some(546.0)));
        assert!(!measured_bandwidth_is_plausible(700.0, Some(546.0)));
        assert!(!measured_bandwidth_is_plausible(60.0, Some(546.0)));
    }

    #[test]
    fn test_measured_copy_buffer_size_is_clamped() {
        assert_eq!(
            measured_copy_buffer_size_bytes(8 * 1024 * 1024),
            32 * 1024 * 1024
        );
        assert_eq!(
            measured_copy_buffer_size_bytes(1024 * 1024 * 1024),
            128 * 1024 * 1024
        );
        assert_eq!(
            measured_copy_buffer_size_bytes(256 * 1024 * 1024),
            64 * 1024 * 1024
        );
    }

    #[test]
    fn test_memory_bandwidth_cache_roundtrip() {
        let tmp = tempdir().unwrap();
        let path = tmp.path().join("memory_bandwidth.json");
        let key = "v2:Apple M4 Max:g16:Max:40:1";
        let entry = MemoryBandwidthCacheEntry {
            bandwidth_gbps: 412.5,
            source: MemoryBandwidthSource::MeasuredGpuCopy,
        };

        store_cached_memory_bandwidth(&path, key, &entry);
        let cached = load_cached_memory_bandwidth(&path, key, Some(546.0)).unwrap();
        assert_eq!(cached.bandwidth_gbps, entry.bandwidth_gbps);
        assert_eq!(cached.source, entry.source);
    }

    #[test]
    fn test_memory_bandwidth_cache_rejects_implausible_values() {
        let tmp = tempdir().unwrap();
        let path = tmp.path().join("memory_bandwidth.json");
        let key = "v2:Apple M4 Max:g16:Max:40:1";
        let entry = MemoryBandwidthCacheEntry {
            bandwidth_gbps: 5_000.0,
            source: MemoryBandwidthSource::MeasuredGpuCopy,
        };

        store_cached_memory_bandwidth(&path, key, &entry);
        assert!(load_cached_memory_bandwidth(&path, key, Some(546.0)).is_none());
    }

    /// A probe that fails once must not leave a fallback figure in the cache
    /// for every later start to read back as if it were the answer.
    #[test]
    fn a_failed_measurement_is_not_cached() {
        let tmp = tempdir().unwrap();
        let path = tmp.path().join("memory_bandwidth.json");
        let key = "v2:chip";

        let (gbps, source) =
            resolve_memory_bandwidth_with(Some(&path), key, Some(546.0), 400.0, || {
                Err(MetalError::ExecutionFailed("probe failed".into()))
            });
        assert_eq!(gbps, 546.0);
        assert_eq!(source, MemoryBandwidthSource::SpecTableFallback);

        // The next start measures, and its answer is the one that sticks.
        let (gbps, source) =
            resolve_memory_bandwidth_with(Some(&path), key, Some(546.0), 400.0, || Ok(480.0));
        assert_eq!(
            (gbps, source),
            (480.0, MemoryBandwidthSource::MeasuredGpuCopy)
        );
    }

    /// An entry an older build wrote as a fallback is not a measurement.
    #[test]
    fn a_cached_fallback_is_measured_again() {
        let tmp = tempdir().unwrap();
        let path = tmp.path().join("memory_bandwidth.json");
        let key = "v2:chip";
        store_cached_memory_bandwidth(
            &path,
            key,
            &MemoryBandwidthCacheEntry {
                bandwidth_gbps: 273.0,
                source: MemoryBandwidthSource::SpecTableFallback,
            },
        );

        let (gbps, source) =
            resolve_memory_bandwidth_with(Some(&path), key, Some(546.0), 400.0, || Ok(500.0));
        assert_eq!(
            (gbps, source),
            (500.0, MemoryBandwidthSource::MeasuredGpuCopy)
        );
    }

    #[test]
    fn a_cached_measurement_is_not_measured_again() {
        let tmp = tempdir().unwrap();
        let path = tmp.path().join("memory_bandwidth.json");
        let key = "v2:chip";
        store_cached_memory_bandwidth(
            &path,
            key,
            &MemoryBandwidthCacheEntry {
                bandwidth_gbps: 490.0,
                source: MemoryBandwidthSource::MeasuredGpuCopy,
            },
        );

        let probes = Cell::new(0);
        let (gbps, source) =
            resolve_memory_bandwidth_with(Some(&path), key, Some(546.0), 400.0, || {
                probes.set(probes.get() + 1);
                Ok(1.0)
            });
        assert_eq!(
            (gbps, source),
            (490.0, MemoryBandwidthSource::MeasuredGpuCopy)
        );
        assert_eq!(probes.get(), 0);
    }

    /// A reading above the bus's published peak is a broken probe, not a fast chip.
    #[test]
    fn a_measurement_beyond_the_published_peak_is_discarded() {
        let (gbps, source) =
            resolve_memory_bandwidth_with(None, "k", Some(273.0), 200.0, || Ok(900.0));
        assert_eq!(
            (gbps, source),
            (273.0, MemoryBandwidthSource::SpecTableFallback)
        );
    }

    #[test]
    fn a_chip_with_no_published_peak_falls_back_to_its_tier() {
        let (gbps, source) = resolve_memory_bandwidth_with(None, "k", None, 400.0, || {
            Err(MetalError::ExecutionFailed("no".into()))
        });
        assert_eq!(
            (gbps, source),
            (400.0, MemoryBandwidthSource::SpecTableFallback)
        );
    }

    #[test]
    fn test_context_reports_bandwidth_source() {
        let ctx = MetalContext::new().unwrap();
        assert!(ctx.properties().memory_bandwidth_gbps > 0.0);
        assert!(matches!(
            ctx.properties().memory_bandwidth_source,
            MemoryBandwidthSource::MeasuredGpuCopy | MemoryBandwidthSource::SpecTableFallback
        ));
    }

    #[test]
    fn residency_set_pins_large_buffers_and_unregisters_on_drop() {
        use crate::buffer::{BufferUsage, MetalBuffer};

        let ctx = MetalContext::new().unwrap();
        if !ctx.residency_set_active() {
            return;
        }
        assert_eq!(ctx.resident_allocated_bytes(), 0);

        let buf = MetalBuffer::<f32>::new(&ctx, 512 * 1024, BufferUsage::Shared).unwrap();
        assert!(ctx.resident_allocated_bytes() >= 2 * 1024 * 1024);

        let cloned = buf.clone();
        drop(buf);
        assert!(ctx.resident_allocated_bytes() >= 2 * 1024 * 1024);

        drop(cloned);
        assert_eq!(ctx.resident_allocated_bytes(), 0);
    }

    #[test]
    fn residency_thread_is_not_spawned_before_first_register_and_batches_commits() {
        use crate::buffer::{BufferUsage, MetalBuffer};

        let ctx = MetalContext::new().unwrap();
        assert!(
            !ctx.residency_thread_running(),
            "MetalContext::new() must not spawn pmetal-metal-residency before first register()"
        );
        if !ctx.residency_set_active() {
            return;
        }
        assert_eq!(ctx.residency_commit_count(), 0);

        // Register 4 large buffers (>= 1 MiB threshold): thread lazy-starts on
        // the first registration and commits are batched rather than synchronous
        // on every single register().
        let bufs: Vec<MetalBuffer<f32>> = (0..4)
            .map(|_| MetalBuffer::<f32>::new(&ctx, 512 * 1024, BufferUsage::Shared).unwrap())
            .collect();
        assert!(
            ctx.residency_thread_running(),
            "residency thread must lazy-start on first register()"
        );
        assert!(
            ctx.residency_commit_count() < 4,
            "register() must batch commits rather than committing synchronously per buffer (got {} commits)",
            ctx.residency_commit_count()
        );

        ctx.flush_residency();
        assert!(ctx.resident_allocated_bytes() >= 8 * 1024 * 1024);

        drop(bufs);
        assert_eq!(ctx.resident_allocated_bytes(), 0);
    }

    #[test]
    fn latency_guard_acquire_and_drop_lifecycle() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LatencyGuard>();

        let outer = LatencyGuard::acquire("pmetal-metal unit test");
        assert!(outer.is_active());
        let inner = LatencyGuard::acquire("");
        assert!(inner.is_active());
        drop(inner);
        assert!(outer.is_active());
        drop(outer);
    }

    #[test]
    fn residency_budget_accounting_evicts_oldest_and_tracks_pressure() {
        use crate::buffer::{BufferUsage, MetalBuffer};

        let ctx = MetalContext::new().unwrap();
        if !ctx.residency_set_active() {
            return;
        }

        // Configure a 5 MiB residency budget: two 2 MiB buffers fit (4 MiB),
        // adding a third 2 MiB buffer must evict the oldest buffer so tracked
        // bytes stay within 5 MiB while GPU allocations remain valid.
        let two_mib = 2 * 1024 * 1024;
        let budget = 5 * 1024 * 1024;
        assert_eq!(ctx.set_residency_budget_bytes(budget), 0);
        assert_eq!(ctx.residency_budget_bytes(), budget);

        let b1 =
            MetalBuffer::<f32>::from_slice(&ctx, &vec![1.0f32; 512 * 1024], BufferUsage::Shared)
                .unwrap();
        let b2 =
            MetalBuffer::<f32>::from_slice(&ctx, &vec![2.0f32; 512 * 1024], BufferUsage::Shared)
                .unwrap();
        let stats_before = ctx.residency_stats();
        assert!(stats_before.active);
        assert_eq!(stats_before.tracked_count, 2);
        assert_eq!(stats_before.tracked_bytes, 2 * two_mib);
        assert_eq!(stats_before.evicted_count, 0);
        assert_eq!(stats_before.pressure(), ResidencyPressure::Elevated);

        let b3 =
            MetalBuffer::<f32>::from_slice(&ctx, &vec![3.0f32; 512 * 1024], BufferUsage::Shared)
                .unwrap();
        let stats_after = ctx.residency_stats();
        assert!(stats_after.tracked_bytes <= budget);
        assert_eq!(stats_after.tracked_count, 2);
        assert_eq!(stats_after.evicted_count, 1);
        assert_eq!(stats_after.evicted_bytes, two_mib);
        assert!(stats_after.pressure_events >= 1);
        assert_eq!(stats_after.pressure(), ResidencyPressure::Critical);

        // Evicted buffer remains completely live and readable at its original contents.
        assert_eq!(b1.as_slice()[0], 1.0);
        assert_eq!(b2.as_slice()[0], 2.0);
        assert_eq!(b3.as_slice()[0], 3.0);

        // A single buffer larger than budget is rejected from residency without failing allocation.
        let huge = MetalBuffer::<f32>::new(&ctx, 2 * 1024 * 1024, BufferUsage::Shared).unwrap();
        let stats_huge = ctx.residency_stats();
        assert_eq!(stats_huge.rejected_count, 1);
        assert_eq!(stats_huge.tracked_count, 2);

        // Lowering budget below tracked bytes evicts immediately and reports freed bytes.
        let evicted = ctx.set_residency_budget_bytes(two_mib);
        assert_eq!(evicted, two_mib);
        assert_eq!(ctx.residency_stats().tracked_count, 1);

        drop(huge);
        drop(b1);
        drop(b2);
        drop(b3);
        ctx.flush_residency();
        assert_eq!(ctx.residency_stats().tracked_count, 0);
        assert_eq!(ctx.residency_stats().tracked_bytes, 0);
    }

    #[test]
    fn indexed_lru_promotes_on_touch_and_evicts_in_o1_order() {
        let mut lru = IndexedLru::new();
        assert!(lru.is_empty());
        assert_eq!(lru.pop_front(), None);

        lru.insert(1, "a");
        lru.insert(2, "b");
        lru.insert(3, "c");
        assert_eq!(lru.len(), 3);

        // Touching head promotes it behind tail: order becomes [2, 3, 1].
        assert!(lru.touch(1));
        assert!(!lru.touch(99));

        // Remove middle node (3): order becomes [2, 1].
        assert_eq!(lru.remove(3), Some("c"));
        assert_eq!(lru.remove(3), None);
        assert_eq!(lru.len(), 2);

        // Slot reuse via free list.
        lru.insert(4, "d"); // order: [2, 1, 4]
        assert_eq!(lru.len(), 3);

        // Evict in LRU order.
        assert_eq!(lru.pop_front(), Some("b"));
        assert_eq!(lru.pop_front(), Some("a"));
        assert_eq!(lru.pop_front(), Some("d"));
        assert_eq!(lru.pop_front(), None);
        assert!(lru.is_empty());

        // Single-element remove & clear.
        lru.insert(10, "x");
        assert_eq!(lru.remove(10), Some("x"));
        assert!(lru.is_empty());
        lru.insert(11, "y");
        lru.insert(12, "z");
        lru.clear();
        assert!(lru.is_empty());
        assert_eq!(lru.pop_front(), None);
    }

    #[test]
    fn purgeable_state_transitions_preserve_address_and_track_reclaimed_bytes() {
        use crate::buffer::{BufferUsage, MetalBuffer};

        let ctx = MetalContext::new().unwrap();
        let payload: Vec<f32> = (0..16_384).map(|i| (i as f32) * 0.25 + 1.0).collect();
        let buf_small = MetalBuffer::from_slice(&ctx, &payload, BufferUsage::Shared).unwrap();
        // Large buffer (>= 1 MiB) exercises residency suspend + resume during shedding.
        let buf_large =
            MetalBuffer::<f32>::from_slice(&ctx, &vec![42.0f32; 512 * 1024], BufferUsage::Shared)
                .unwrap();

        let small_addr = buf_small.contents_ptr();
        let large_addr = buf_large.contents_ptr();
        let small_len = buf_small.metal_buffer().length() as u64;
        let large_len = buf_large.metal_buffer().length() as u64;

        assert_eq!(
            MetalContext::buffer_purgeable_state(buf_small.metal_buffer()),
            PurgeableState::NonVolatile
        );
        assert_eq!(
            MetalContext::buffer_purgeable_state(buf_large.metal_buffer()),
            PurgeableState::NonVolatile
        );

        // Mark both buffers volatile for idle shedding.
        let shed = ctx.mark_buffers_volatile([buf_small.metal_buffer(), buf_large.metal_buffer()]);
        assert_eq!(shed.buffers_processed, 2);
        assert_eq!(shed.buffers_shed, 2);
        assert_eq!(shed.shed_bytes, small_len + large_len);
        assert!(matches!(
            MetalContext::buffer_purgeable_state(buf_small.metal_buffer()),
            PurgeableState::Volatile | PurgeableState::Empty
        ));
        if ctx.residency_set_active() {
            assert_eq!(ctx.residency_stats().tracked_count, 0);
        }

        // Restoring back to NonVolatile keeps virtual addresses unchanged and re-pins large buffer.
        let restored =
            ctx.restore_buffers_non_volatile([buf_small.metal_buffer(), buf_large.metal_buffer()]);
        assert_eq!(restored.buffers_processed, 2);
        assert_eq!(restored.buffers_intact + restored.buffers_purged, 2);
        assert_eq!(buf_small.contents_ptr(), small_addr);
        assert_eq!(buf_large.contents_ptr(), large_addr);
        assert_eq!(
            MetalContext::buffer_purgeable_state(buf_small.metal_buffer()),
            PurgeableState::NonVolatile
        );
        if restored.buffers_purged == 0 {
            assert_eq!(buf_small.as_slice()[0], payload[0]);
            assert_eq!(buf_large.as_slice()[0], 42.0);
        }
        if ctx.residency_set_active() {
            assert_eq!(ctx.residency_stats().tracked_count, 1);
        }

        // Explicitly discarding physical pages (`Empty`) deterministically triggers reclaimed-byte accounting.
        // SAFETY: `buf_small` is idle with no active GPU work or live Rust slice borrows.
        let emptied = unsafe { ctx.mark_buffers_empty([buf_small.metal_buffer()]) };
        assert_eq!(emptied.buffers_shed, 1);
        assert_eq!(emptied.shed_bytes, small_len);
        assert_eq!(
            MetalContext::buffer_purgeable_state(buf_small.metal_buffer()),
            PurgeableState::Empty
        );

        let after_empty = ctx.restore_buffers_non_volatile([buf_small.metal_buffer()]);
        assert_eq!(after_empty.buffers_purged, 1);
        assert_eq!(after_empty.reclaimed_bytes, small_len);
        assert_eq!(buf_small.contents_ptr(), small_addr);

        let stats = ctx.purgeable_stats();
        assert!(stats.reclaimed_bytes >= small_len);
        assert!(stats.purged_restores >= 1);
        assert_eq!(stats.current_volatile_bytes, 0);
    }
}
