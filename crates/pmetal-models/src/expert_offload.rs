//! SSD-offloaded routed experts of a sparse layer.
//!
//! A layer's experts live in a packed file per layer (see
//! [`crate::expert_layout`]), 4- or 2-bit affine groups in MLX's layout. A
//! forward pass routes first, then reads exactly the experts its tokens chose
//! into one page-aligned region (a *slab*), and runs them on MLX's quantized
//! gather kernels over views of that region: the same `switch_glu` the resident
//! and the packed (NVFP4) experts run, so prefill gets its sorted, tiled
//! matmuls and decode its gather kernel, with no kernel of our own.
//!
//! ```text
//! route (GPU) ──► unique experts ──► pread into slab ──► gather_qmm over the slab ──► combine
//!                                    (SSD, GPU idle)      (GPU, SSD idle)
//! ```
//!
//! The order is serial on purpose. SSD DMA and GPU compute share the memory
//! controller on Apple Silicon: reading ahead while the GPU computes makes the
//! GPU's work slower by about what the read saved, and a guess at the next
//! layer's experts is wrong often enough to read what nobody uses. What is
//! read twice is served by the OS page cache, which is also why no cache of
//! the experts' own is kept (see [`crate::expert_io`]).
//!
//! The slab is memory MLX reads in place ([`Array::from_external`]): the bytes
//! `pread` leaves in it are the bytes the kernel sees, with no copy between.
//! It returns to its pool when the last array over it is gone, which is when
//! the GPU has finished with it, so a layer's slab is never overwritten while
//! the previous layer's work still reads it.

use std::alloc::{Layout, dealloc};
use std::collections::HashMap;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use pmetal_runtime::QuantizedMode;
use pmetal_runtime::compat::ops::slice_axis;
use pmetal_runtime::compat::{Array, Dtype, Exception, nn, ops};
use pmetal_runtime::native_moe::{GateUp, switch_glu, switch_glu_gated_input, switch_mlp};
use pmetal_runtime::native_weight::{LayerWeight, QuantParams};

use crate::architectures::minimax_m3::{MiniMaxM3Config, stream::ExpertStream};
use crate::expert_io::ExpertOffloadContext;
use crate::expert_layout::{ExpertComponent, ExpertPackKind, ExpertPackLayout, PackedBits};
use crate::expert_prefetch::{
    AdaptiveCacheStats, AdaptiveExpertCacheController, AsyncExpertPrefetcher,
    DEFAULT_LOOKAHEAD_DEPTH, ExpertCacheSetting, ExpertPrefetchMode, HotExpertPinner,
    MarkovExpertPredictor, PrefetchedExpertSlab, RouterLookaheadTable, adaptive_lookahead_depth,
    resolve_expert_prefetch,
};
use crate::gguf_expert_stream::{GgufExpertStreamSource, gguf_file_has_streamable_experts};
use crate::offload_plan::HardwareProfile;
use crate::pack_experts::stream::{Direct, Encoding, Order};

/// Apple Silicon's page size: slabs are aligned to it and a whole number of
/// pages long, which is what lets MLX wrap them without a copy.
pub(crate) const PAGE: usize = 16384;
pub(crate) const RETAINED_SLABS: usize = 4;

/// The most expert bytes one slab holds by default ([`SLAB_BYTES_ENV_VAR`] sets it). A pass whose routing
/// reaches more experts than fit runs in token windows, each with the experts
/// its own tokens chose; one token's experts always fit.
const DEFAULT_SLAB_BYTES: usize = 1 << 30;

/// Environment variable that sets the slab size, in bytes.
pub const SLAB_BYTES_ENV_VAR: &str = "PMETAL_EXPERT_SLAB_BYTES";

/// Environment variable that sets the in-memory expert cache budget, in MiB.
pub const EXPERT_CACHE_MB_ENV_VAR: &str = "PMETAL_EXPERT_CACHE_MB";

/// Environment variable that selects the expert cache eviction policy (`lfu` or `lru`).
pub const EXPERT_CACHE_POLICY_ENV_VAR: &str = "PMETAL_EXPERT_CACHE_POLICY";

/// Environment variable that enables `mlock` memory pinning for the expert cache (`1` / `true`).
pub const EXPERT_CACHE_PIN_ENV_VAR: &str = "PMETAL_EXPERT_CACHE_PIN";

/// Environment variable that selects the async expert prefetch mode (`auto`, `on`, or `off`).
pub const EXPERT_PREFETCH_ENV_VAR: &str = "PMETAL_EXPERT_PREFETCH";

/// Process-local default override for [`ExpertOffloadOptions::prefetch`]
/// (`0 = unset`, `1 = Auto`, `2 = On`, `3 = Off`).
static EXPERT_PREFETCH_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// RAII guard restoring the previous [`ExpertPrefetchMode`] override on drop.
#[derive(Debug)]
pub struct ExpertPrefetchOverrideGuard {
    prev: u8,
}

impl Drop for ExpertPrefetchOverrideGuard {
    fn drop(&mut self) {
        EXPERT_PREFETCH_OVERRIDE.store(self.prev, Ordering::Release);
    }
}

/// Temporarily override [`ExpertOffloadOptions::default`]'s prefetch mode without
/// mutating process environment variables.
pub fn scoped_expert_prefetch_override(mode: ExpertPrefetchMode) -> ExpertPrefetchOverrideGuard {
    let encoded = match mode {
        ExpertPrefetchMode::Auto => 1,
        ExpertPrefetchMode::On => 2,
        ExpertPrefetchMode::Off => 3,
    };
    let prev = EXPERT_PREFETCH_OVERRIDE.swap(encoded, Ordering::AcqRel);
    ExpertPrefetchOverrideGuard { prev }
}

fn current_prefetch_override() -> Option<ExpertPrefetchMode> {
    match EXPERT_PREFETCH_OVERRIDE.load(Ordering::Acquire) {
        1 => Some(ExpertPrefetchMode::Auto),
        2 => Some(ExpertPrefetchMode::On),
        3 => Some(ExpertPrefetchMode::Off),
        _ => None,
    }
}

/// Eviction policy for the host-RAM packed expert cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ExpertCachePolicy {
    /// Least Recently Used eviction.
    Lru,
    /// Bounded Least Frequently Used eviction with recency tie-breaking (default).
    #[default]
    Lfu,
}

impl std::fmt::Display for ExpertCachePolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Lru => "lru",
            Self::Lfu => "lfu",
        })
    }
}

impl std::str::FromStr for ExpertCachePolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lfu" => Ok(Self::Lfu),
            "lru" => Ok(Self::Lru),
            other => Err(format!(
                "unknown expert cache policy '{other}': expected 'lfu' or 'lru'"
            )),
        }
    }
}

/// Runtime tuning options for [`OffloadedExperts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertOffloadOptions {
    /// Maximum expert bytes per slab window (defaults to `PMETAL_EXPERT_SLAB_BYTES` or 1 GiB).
    pub slab_bytes: usize,
    /// In-memory expert cache capacity in bytes (`0` disables the RAM cache).
    pub cache_bytes: usize,
    /// Eviction policy for the in-memory expert cache (`lfu` by default).
    pub policy: ExpertCachePolicy,
    /// Pin the expert cache arena in physical RAM via `mlock` to prevent macOS swap eviction.
    pub pin_memory: bool,
    /// Background async SSD expert prefetch policy (`auto`, `on`, or `off`).
    pub prefetch: ExpertPrefetchMode,
    /// Enable dynamic memory-pressure budget tracking via [`AdaptiveExpertCacheController`].
    pub adaptive_cache: bool,
}

impl Default for ExpertOffloadOptions {
    fn default() -> Self {
        let slab_bytes = std::env::var(SLAB_BYTES_ENV_VAR)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(DEFAULT_SLAB_BYTES);
        let cache_bytes = std::env::var(EXPERT_CACHE_MB_ENV_VAR)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .unwrap_or(0);
        let policy = std::env::var(EXPERT_CACHE_POLICY_ENV_VAR)
            .ok()
            .and_then(|value| value.parse::<ExpertCachePolicy>().ok())
            .unwrap_or_default();
        let pin_memory = std::env::var(EXPERT_CACHE_PIN_ENV_VAR)
            .ok()
            .is_some_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
            });
        let prefetch = current_prefetch_override()
            .or_else(|| {
                std::env::var(EXPERT_PREFETCH_ENV_VAR)
                    .ok()
                    .and_then(|value| value.parse::<ExpertPrefetchMode>().ok())
            })
            .unwrap_or_default();
        Self {
            slab_bytes,
            cache_bytes,
            policy,
            pin_memory,
            prefetch,
            adaptive_cache: false,
        }
    }
}

/// What the expert files have been asked for since the last reset.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExpertReadStats {
    /// Experts read from disk (each miss unique expert of each window of each layer).
    pub experts: u64,
    /// Bytes read from disk.
    pub bytes: u64,
    /// Time spent reading from disk, microseconds (the GPU idles through it).
    pub read_us: u64,
    /// Expert lookups satisfied from the in-memory cache.
    pub cache_hits: u64,
    /// Expert lookups that missed the in-memory cache and read from disk.
    pub cache_misses: u64,
    /// Physical RAM bytes pinned with `mlock` for the expert cache arena (`0` if unpinned).
    pub pinned_bytes: u64,
    /// Expert lookups satisfied from a background async prefetch slab.
    pub prefetch_hits: u64,
    /// Expert lookups where a prefetch slab existed for the layer but did not contain the expert.
    pub prefetch_misses: u64,
    /// Bytes copied from ready predictions, including repeated consumers.
    pub prefetch_served_bytes: u64,
    /// Predicted bytes still pending at demand, including queued reads.
    pub prefetch_late_bytes: u64,
    /// Logical bytes in predictions accepted by the worker queue.
    pub prefetch_requested_bytes: u64,
}

impl ExpertReadStats {
    /// Read throughput in bytes per second, if anything was read.
    pub fn bytes_per_second(&self) -> Option<f64> {
        if self.read_us == 0 {
            return None;
        }
        Some(self.bytes as f64 / (self.read_us as f64 / 1e6))
    }

    /// Fraction of expert lookups served from the in-memory LRU cache.
    pub fn cache_hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            self.cache_hits as f64 / total as f64
        }
    }
}

#[derive(Debug, Default)]
struct ReadCounters {
    experts: AtomicU64,
    bytes: AtomicU64,
    read_us: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    prefetch_hits: AtomicU64,
    prefetch_misses: AtomicU64,
    prefetch_served_bytes: AtomicU64,
    prefetch_late_bytes: AtomicU64,
    prefetch_requested_bytes: AtomicU64,
}

/// Where the time of one offloaded layer went, for the profile.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct OffloadTimings {
    /// Reading the routed experts' bytes from the files.
    pub(crate) read_us: u64,
    /// Experts read (one per unique expert per window).
    pub(crate) experts_read: usize,
}

/// Page-aligned memory, returned to its pool when dropped.
struct Slab {
    ptr: NonNull<u8>,
    capacity: usize,
    pool: Arc<SlabPool>,
}

// SAFETY: plain heap memory; the pool and every array over it only read it
// once it has been filled, and it is not refilled until all of them are gone.
#[allow(unsafe_code)]
unsafe impl Send for Slab {}
#[allow(unsafe_code)]
unsafe impl Sync for Slab {}

impl Drop for Slab {
    fn drop(&mut self) {
        self.pool.give_back(RawSlab {
            ptr: self.ptr,
            capacity: self.capacity,
        });
    }
}

/// An allocation waiting in the pool.
struct RawSlab {
    ptr: NonNull<u8>,
    capacity: usize,
}

// SAFETY: as for `Slab`.
#[allow(unsafe_code)]
unsafe impl Send for RawSlab {}

impl RawSlab {
    /// Return the allocation to the system.
    fn free(self) {
        let layout = Layout::from_size_align(self.capacity, PAGE).expect("a valid slab layout");
        // SAFETY: allocated in `SlabPool::acquire` with this layout, and
        // consumed here.
        #[allow(unsafe_code)]
        unsafe {
            dealloc(self.ptr.as_ptr(), layout);
        }
    }
}

/// Slabs not in use. A layer's slab goes back once the GPU is done with it, so
/// a few slabs cycle: one being read into, one or two still being computed on.
#[derive(Default)]
struct SlabPool {
    free: Mutex<Vec<RawSlab>>,
}

impl Drop for SlabPool {
    fn drop(&mut self) {
        let free = self.free.get_mut().unwrap_or_else(|e| e.into_inner());
        for raw in free.drain(..) {
            raw.free();
        }
    }
}

impl SlabPool {
    fn give_back(&self, slab: RawSlab) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        free.push(slab);
        // A model whose layers differ in how many experts they route to would
        // otherwise keep every size it ever needed.
        if free.len() > RETAINED_SLABS {
            free.sort_by_key(|s| std::cmp::Reverse(s.capacity));
            for raw in free.split_off(RETAINED_SLABS) {
                raw.free();
            }
        }
    }

    /// A slab of at least `bytes`: the smallest free one that fits, else a new
    /// allocation.
    fn acquire(self: &Arc<Self>, bytes: usize) -> Result<Slab, Exception> {
        let capacity = bytes.max(1).div_ceil(PAGE) * PAGE;
        let reused = {
            let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
            let best = free
                .iter()
                .enumerate()
                .filter(|(_, s)| s.capacity >= capacity)
                .min_by_key(|(_, s)| s.capacity)
                .map(|(i, _)| i);
            best.map(|i| free.swap_remove(i))
        };
        let raw = match reused {
            Some(raw) => raw,
            None => {
                let layout = Layout::from_size_align(capacity, PAGE)
                    .map_err(|e| Exception::custom(format!("expert slab layout: {e}")))?;
                // SAFETY: non-zero size. Zero-initializing guarantees the slab
                // is initialized before any `&mut [u8]` slice is created over it
                // for `pread` (avoiding UB on uninitialized memory).
                #[allow(unsafe_code)]
                let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
                let ptr = NonNull::new(ptr).ok_or_else(|| {
                    Exception::custom(format!("could not allocate a {capacity} byte expert slab"))
                })?;
                RawSlab { ptr, capacity }
            }
        };
        Ok(Slab {
            ptr: raw.ptr,
            capacity: raw.capacity,
            pool: self.clone(),
        })
    }
}

#[derive(Clone, Copy)]
struct CacheNode {
    key: (usize, usize),
    prev: Option<usize>,
    next: Option<usize>,
    freq: u32,
}

const MAX_LFU_FREQ: u32 = 1024;

/// Page-aligned contiguous arena for cached experts, optionally `mlock`-pinned.
///
/// Wrapped in `Arc` so zero-copy `Array::from_external` views can safely read
/// directly from cached slots without copying through an intermediate slab.
struct RawArena {
    ptr: NonNull<u8>,
    capacity: usize,
    pinned_bytes: usize,
    slot_stride: usize,
}

// SAFETY: `RawArena` owns a disjoint heap allocation; slots are mutated only
// under the cache `Mutex` when no external view holds them.
#[allow(unsafe_code)]
unsafe impl Send for RawArena {}
// SAFETY: concurrent reads of distinct immutable slots are data-race free.
#[allow(unsafe_code)]
unsafe impl Sync for RawArena {}

impl RawArena {
    fn allocate(bytes: usize, slot_stride: usize, pin_memory: bool) -> Option<Self> {
        let capacity = bytes.max(1).div_ceil(PAGE) * PAGE;
        let layout = Layout::from_size_align(capacity, PAGE).ok()?;
        // SAFETY: `capacity > 0` and `PAGE` is a power of two. Zero-init prevents reading uninit bytes.
        #[allow(unsafe_code)]
        let ptr = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) })?;
        let mut pinned_bytes = 0usize;
        if pin_memory {
            // SAFETY: `ptr` is valid, page-aligned, and spans `capacity` allocated bytes.
            #[allow(unsafe_code)]
            let rc = unsafe { libc::mlock(ptr.as_ptr().cast(), capacity) };
            if rc == 0 {
                pinned_bytes = capacity;
            } else {
                let err = std::io::Error::last_os_error();
                tracing::warn!(
                    capacity_bytes = capacity,
                    error = %err,
                    "mlock failed for expert cache arena; continuing unpinned"
                );
            }
        }
        Some(Self {
            ptr,
            capacity,
            pinned_bytes,
            slot_stride,
        })
    }

    fn slot_slice(&self, idx: usize, expert_size: usize) -> &[u8] {
        let off = idx * self.slot_stride;
        debug_assert!(off + expert_size <= self.capacity);
        // SAFETY: `off + expert_size <= self.capacity` and `self.ptr` stays valid until `Drop`.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(self.ptr.as_ptr().add(off), expert_size)
        }
    }

    fn slot_slice_mut(&mut self, idx: usize, expert_size: usize) -> &mut [u8] {
        let off = idx * self.slot_stride;
        debug_assert!(off + expert_size <= self.capacity);
        // SAFETY: `off + expert_size <= self.capacity` and `&mut self` guarantees exclusivity.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(off), expert_size)
        }
    }

    fn copy_slot(&mut self, src_idx: usize, dst_idx: usize, expert_size: usize) {
        if src_idx == dst_idx {
            return;
        }
        let src_off = src_idx * self.slot_stride;
        let dst_off = dst_idx * self.slot_stride;
        debug_assert!(src_off + expert_size <= self.capacity);
        debug_assert!(dst_off + expert_size <= self.capacity);
        debug_assert!(src_off + expert_size <= dst_off || dst_off + expert_size <= src_off);
        // SAFETY: `src_idx != dst_idx` ensures disjoint slot ranges within the
        // exclusively owned allocation (`&mut self`).
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.ptr.as_ptr().add(src_off),
                self.ptr.as_ptr().add(dst_off),
                expert_size,
            );
        }
    }

    /// Release physical RAM backing arena pages beyond `keep_bytes` via
    /// partial `munlock` (if pinned) and `madvise(MADV_FREE)` (or `MADV_DONTNEED`).
    #[cfg(unix)]
    fn release_tail_bytes(&mut self, keep_bytes: usize) {
        let keep_aligned = keep_bytes
            .div_ceil(PAGE)
            .saturating_mul(PAGE)
            .min(self.capacity);
        let release_len = self.capacity.saturating_sub(keep_aligned);
        if release_len == 0 {
            return;
        }
        // SAFETY: `keep_aligned` and `release_len` are page-aligned and within
        // `[self.ptr, self.ptr + self.capacity)`.
        #[allow(unsafe_code)]
        unsafe {
            let tail_ptr = self.ptr.as_ptr().add(keep_aligned);
            if self.pinned_bytes > keep_aligned {
                let unlock_len = self.pinned_bytes - keep_aligned;
                if libc::munlock(tail_ptr.cast(), unlock_len) == 0 {
                    self.pinned_bytes = keep_aligned;
                }
            }
            #[cfg(target_os = "macos")]
            let advice = libc::MADV_FREE;
            #[cfg(not(target_os = "macos"))]
            let advice = libc::MADV_DONTNEED;
            let _ = libc::madvise(tail_ptr.cast(), release_len, advice);
        }
    }

    #[cfg(not(unix))]
    fn release_tail_bytes(&mut self, _keep_bytes: usize) {}
}

impl Drop for RawArena {
    fn drop(&mut self) {
        if self.pinned_bytes > 0 {
            // SAFETY: matches the successful `mlock` over `[ptr, ptr + pinned_bytes)`.
            #[allow(unsafe_code)]
            unsafe {
                let _ = libc::munlock(self.ptr.as_ptr().cast(), self.pinned_bytes);
            }
        }
        let layout = Layout::from_size_align(self.capacity, PAGE).expect("valid arena layout");
        // SAFETY: allocated by `alloc_zeroed` with the same `layout`.
        #[allow(unsafe_code)]
        unsafe {
            dealloc(self.ptr.as_ptr(), layout);
        }
    }
}

/// Shared ownership token for a single cached slot inside [`RawArena`],
/// allowing `Array::from_external` to read directly without copying.
struct ArenaSlotView {
    arena: Arc<RawArena>,
    slot_idx: usize,
    expert_size: usize,
}

/// Backing storage for expert views: either a freshly filled `Slab` or a
/// zero-copy page-aligned slot inside the resident `ExpertCache` arena.
#[derive(Clone, Copy)]
enum ExpertBacking<'a> {
    Slab(&'a Arc<Slab>),
    Arena(&'a ArenaSlotView),
}

impl<'a> ExpertBacking<'a> {
    fn clone_ref(&self) -> Self {
        *self
    }

    fn external(&self, dtype: Dtype, itemsize: usize) -> Array {
        match self {
            Self::Slab(slab) => external(slab, dtype, itemsize),
            Self::Arena(view) => view.external(dtype, itemsize),
        }
    }
}

impl ArenaSlotView {
    fn external(&self, dtype: Dtype, itemsize: usize) -> Array {
        let offset = self.slot_idx * self.arena.slot_stride;
        // SAFETY: `offset` is page-aligned (`slot_stride` is a multiple of `PAGE`),
        // `expert_size` bytes remain valid for the lifetime of `self.arena`, and
        // `Array::from_external` retains an `Arc<RawArena>` clone.
        #[allow(unsafe_code)]
        unsafe {
            Array::from_external(
                self.arena.ptr.as_ptr().add(offset),
                &[(self.expert_size / itemsize) as i32],
                dtype,
                Arc::clone(&self.arena),
            )
        }
    }
}

/// Contiguous-arena O(1) cache of hot packed expert records supporting LRU and bounded LFU.
struct ExpertCache {
    expert_size: usize,
    capacity_slots: usize,
    max_active_slots: usize,
    policy: ExpertCachePolicy,
    arena: Arc<RawArena>,
    nodes: Vec<CacheNode>,
    free_slots: Vec<usize>,
    map: HashMap<(usize, usize), usize>,
    // LRU pointers
    head: Option<usize>,
    tail: Option<usize>,
    // LFU frequency buckets: freq -> (head_mru, tail_lru)
    freq_lists: HashMap<u32, (usize, usize)>,
    min_freq: u32,
    // LES 2.0 hot decode-expert pins (capped at 25% of capacity).
    pinned: std::collections::HashSet<(usize, usize)>,
}

impl std::fmt::Debug for ExpertCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertCache")
            .field("policy", &self.policy)
            .field("expert_size", &self.expert_size)
            .field("capacity_slots", &self.capacity_slots)
            .field("max_active_slots", &self.max_active_slots)
            .field("entries", &self.map.len())
            .field("pinned_bytes", &self.arena.pinned_bytes)
            .finish()
    }
}

impl ExpertCache {
    fn new(
        expert_size: usize,
        cache_bytes: usize,
        policy: ExpertCachePolicy,
        pin_memory: bool,
    ) -> Option<Self> {
        if expert_size == 0 {
            return None;
        }
        let capacity_slots = cache_bytes / expert_size;
        if capacity_slots == 0 {
            return None;
        }
        // Keep each slot page-aligned so zero-copy `Array::from_external`
        // views satisfy Metal's 16 KB alignment requirement when possible.
        let slot_stride = expert_size.next_multiple_of(PAGE);
        let arena_bytes = capacity_slots.checked_mul(slot_stride)?;
        let arena = if arena_bytes <= cache_bytes.saturating_mul(2).max(PAGE) {
            RawArena::allocate(arena_bytes, slot_stride, pin_memory)?
        } else {
            // Very small records (e.g. unit tests) pack densely without wasting 16 KB/slot.
            RawArena::allocate(capacity_slots * expert_size, expert_size, pin_memory)?
        };
        Some(Self {
            expert_size,
            capacity_slots,
            max_active_slots: capacity_slots,
            policy,
            arena: Arc::new(arena),
            nodes: Vec::with_capacity(capacity_slots.min(1024)),
            free_slots: Vec::new(),
            map: HashMap::with_capacity(capacity_slots.min(1024)),
            head: None,
            tail: None,
            freq_lists: HashMap::new(),
            min_freq: 1,
            pinned: std::collections::HashSet::new(),
        })
    }

    fn set_pinned(&mut self, keys: &[(usize, usize)]) {
        let cap = self.capacity_slots / 4;
        self.pinned.clear();
        for &k in keys.iter().take(cap) {
            self.pinned.insert(k);
        }
    }

    #[cfg(test)]
    fn is_pinned(&self, key: &(usize, usize)) -> bool {
        self.pinned.contains(key)
    }

    fn contains(&self, layer: usize, expert: usize) -> bool {
        self.map.contains_key(&(layer, expert))
    }

    fn evict_one(&mut self) -> Option<usize> {
        let victim = match self.policy {
            ExpertCachePolicy::Lru => {
                let mut cur = self.tail;
                let mut picked = None;
                while let Some(idx) = cur {
                    if !self.pinned.contains(&self.nodes[idx].key) {
                        picked = Some(idx);
                        break;
                    }
                    cur = self.nodes[idx].prev;
                }
                let v = picked.or(self.tail)?;
                self.detach_lru(v);
                v
            }
            ExpertCachePolicy::Lfu => {
                let mut picked = None;
                let mut freqs: Vec<u32> = self.freq_lists.keys().copied().collect();
                freqs.sort_unstable();
                'outer: for freq in freqs {
                    if let Some(&(_, tail)) = self.freq_lists.get(&freq) {
                        let mut cur = Some(tail);
                        while let Some(idx) = cur {
                            if !self.pinned.contains(&self.nodes[idx].key) {
                                picked = Some(idx);
                                break 'outer;
                            }
                            cur = self.nodes[idx].prev;
                        }
                    }
                }
                let v = match picked {
                    Some(idx) => idx,
                    None => self.freq_lists.get(&self.min_freq).map(|&(_, tail)| tail)?,
                };
                let f = self.nodes[v].freq;
                self.detach_from_bucket(v, f);
                if self.freq_lists.is_empty() {
                    self.min_freq = 1;
                } else if !self.freq_lists.contains_key(&self.min_freq) {
                    self.min_freq = self.freq_lists.keys().copied().min().unwrap_or(1);
                }
                v
            }
        };
        let old_key = self.nodes[victim].key;
        self.map.remove(&old_key);
        Some(victim)
    }

    fn relocate_node_links(&mut self, from: usize, to: usize, node: CacheNode) {
        if let Some(slot) = self.map.get_mut(&node.key) {
            *slot = to;
        }
        if let Some(p) = node.prev {
            self.nodes[p].next = Some(to);
        }
        if let Some(n) = node.next {
            self.nodes[n].prev = Some(to);
        }
        match self.policy {
            ExpertCachePolicy::Lru => {
                if self.head == Some(from) {
                    self.head = Some(to);
                }
                if self.tail == Some(from) {
                    self.tail = Some(to);
                }
            }
            ExpertCachePolicy::Lfu => {
                if let Some((head, tail)) = self.freq_lists.get_mut(&node.freq) {
                    if *head == from {
                        *head = to;
                    }
                    if *tail == from {
                        *tail = to;
                    }
                }
            }
        }
        self.nodes[to] = node;
    }

    /// Compact all live slots at `idx >= self.max_active_slots` into free slots
    /// `< self.max_active_slots` and truncate `self.nodes` when the arena is
    /// exclusively owned (no external zero-copy Metal view holds a clone).
    fn compact_below_limit(&mut self) -> bool {
        if Arc::get_mut(&mut self.arena).is_none() {
            return false;
        }
        if self.nodes.len() <= self.max_active_slots {
            return true;
        }
        let limit = self.max_active_slots;
        let mut low_free = Vec::new();
        for idx in self.free_slots.drain(..) {
            if idx < limit {
                low_free.push(idx);
            }
        }
        let high_live: Vec<usize> = self
            .map
            .values()
            .copied()
            .filter(|&idx| idx >= limit)
            .collect();
        for from in high_live {
            let Some(to) = low_free.pop() else {
                // Should never happen because `self.map.len() <= limit`,
                // but keep invariants intact if called unexpectedly.
                self.free_slots = low_free;
                return false;
            };
            if let Some(arena) = Arc::get_mut(&mut self.arena) {
                arena.copy_slot(from, to, self.expert_size);
            }
            let node = self.nodes[from];
            self.relocate_node_links(from, to, node);
        }
        self.free_slots = low_free;
        self.nodes.truncate(limit);
        true
    }

    fn set_budget_bytes(&mut self, budget_bytes: usize) {
        let new_limit = (budget_bytes / self.expert_size).clamp(1, self.capacity_slots);
        self.max_active_slots = new_limit;
        while self.map.len() > self.max_active_slots {
            let Some(victim) = self.evict_one() else {
                break;
            };
            self.free_slots.push(victim);
        }
        // Compact live slots above `max_active_slots` down into free slots
        // before advising the OS to reclaim tail pages, and never release tail
        // pages while any live slot still resides at `idx >= max_active_slots`.
        if self.compact_below_limit()
            && self.map.values().all(|&idx| idx < self.max_active_slots)
            && let Some(arena) = Arc::get_mut(&mut self.arena)
        {
            let keep_bytes = self.max_active_slots.saturating_mul(arena.slot_stride);
            arena.release_tail_bytes(keep_bytes);
        }
    }

    fn pinned_bytes(&self) -> u64 {
        self.arena.pinned_bytes as u64
    }

    fn detach_lru(&mut self, idx: usize) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        match prev {
            Some(p) => self.nodes[p].next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.nodes[n].prev = prev,
            None => self.tail = prev,
        }
        self.nodes[idx].prev = None;
        self.nodes[idx].next = None;
    }

    fn attach_head_lru(&mut self, idx: usize) {
        self.nodes[idx].prev = None;
        self.nodes[idx].next = self.head;
        if let Some(old_head) = self.head {
            self.nodes[old_head].prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    fn detach_from_bucket(&mut self, idx: usize, freq: u32) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        if let Some(p) = prev {
            self.nodes[p].next = next;
        }
        if let Some(n) = next {
            self.nodes[n].prev = prev;
        }
        match (prev, next) {
            (None, None) => {
                self.freq_lists.remove(&freq);
            }
            (None, Some(new_head)) => {
                if let Some((_, tail)) = self.freq_lists.get(&freq).copied() {
                    self.freq_lists.insert(freq, (new_head, tail));
                }
            }
            (Some(new_tail), None) => {
                if let Some((head, _)) = self.freq_lists.get(&freq).copied() {
                    self.freq_lists.insert(freq, (head, new_tail));
                }
            }
            (Some(_), Some(_)) => {}
        }
        self.nodes[idx].prev = None;
        self.nodes[idx].next = None;
    }

    fn attach_head_to_bucket(&mut self, idx: usize, freq: u32) {
        self.nodes[idx].prev = None;
        if let Some((old_head, tail)) = self.freq_lists.get(&freq).copied() {
            self.nodes[idx].next = Some(old_head);
            self.nodes[old_head].prev = Some(idx);
            self.freq_lists.insert(freq, (idx, tail));
        } else {
            self.nodes[idx].next = None;
            self.freq_lists.insert(freq, (idx, idx));
        }
    }

    fn touch(&mut self, idx: usize) {
        match self.policy {
            ExpertCachePolicy::Lru => {
                if self.head != Some(idx) {
                    self.detach_lru(idx);
                    self.attach_head_lru(idx);
                }
            }
            ExpertCachePolicy::Lfu => {
                let old_freq = self.nodes[idx].freq;
                let new_freq = (old_freq + 1).min(MAX_LFU_FREQ);
                self.detach_from_bucket(idx, old_freq);
                if old_freq == self.min_freq && !self.freq_lists.contains_key(&old_freq) {
                    self.min_freq = new_freq;
                }
                self.nodes[idx].freq = new_freq;
                self.attach_head_to_bucket(idx, new_freq);
            }
        }
    }

    fn try_external_view(&mut self, layer: usize, expert: usize) -> Option<ArenaSlotView> {
        if !self.arena.slot_stride.is_multiple_of(PAGE) {
            return None;
        }
        let &idx = self.map.get(&(layer, expert))?;
        self.touch(idx);
        Some(ArenaSlotView {
            arena: Arc::clone(&self.arena),
            slot_idx: idx,
            expert_size: self.expert_size,
        })
    }

    fn try_copy_into(&mut self, layer: usize, expert: usize, dst: &mut [u8]) -> bool {
        let Some(&idx) = self.map.get(&(layer, expert)) else {
            return false;
        };
        self.touch(idx);
        dst.copy_from_slice(self.arena.slot_slice(idx, self.expert_size));
        true
    }

    fn insert(&mut self, layer: usize, expert: usize, src: &[u8]) {
        debug_assert_eq!(src.len(), self.expert_size);
        let key = (layer, expert);
        if let Some(&idx) = self.map.get(&key) {
            self.touch(idx);
            return;
        }
        // Only overwrite arena slots once no live zero-copy Metal view holds a clone.
        if Arc::get_mut(&mut self.arena).is_none() {
            return;
        }
        if self.nodes.len() > self.max_active_slots {
            self.compact_below_limit();
        }
        let idx = if self.map.len() < self.max_active_slots {
            if let Some(idx) = self.free_slots.pop() {
                self.nodes[idx].key = key;
                self.nodes[idx].prev = None;
                self.nodes[idx].next = None;
                self.nodes[idx].freq = 1;
                idx
            } else if self.nodes.len() < self.max_active_slots {
                let idx = self.nodes.len();
                self.nodes.push(CacheNode {
                    key,
                    prev: None,
                    next: None,
                    freq: 1,
                });
                idx
            } else {
                let Some(idx) = self.evict_one() else {
                    return;
                };
                self.nodes[idx].key = key;
                self.nodes[idx].freq = 1;
                idx
            }
        } else {
            let Some(idx) = self.evict_one() else {
                return;
            };
            self.nodes[idx].key = key;
            self.nodes[idx].freq = 1;
            idx
        };
        if let Some(arena) = Arc::get_mut(&mut self.arena) {
            arena
                .slot_slice_mut(idx, self.expert_size)
                .copy_from_slice(src);
        }
        match self.policy {
            ExpertCachePolicy::Lru => self.attach_head_lru(idx),
            ExpertCachePolicy::Lfu => {
                self.attach_head_to_bucket(idx, 1);
                self.min_freq = 1;
            }
        }
        self.map.insert(key, idx);
    }

    fn resident_mask_for_layer(&self, layer: usize, num_experts: usize) -> Vec<bool> {
        let mut mask = vec![false; num_experts];
        for &(l, e) in self.map.keys() {
            if l == layer && e < num_experts {
                mask[e] = true;
            }
        }
        mask
    }
}

#[derive(Debug)]
enum ShardSource {
    MiniMax(ExpertStream),
    Direct(Direct),
}

impl ShardSource {
    /// # Safety
    /// Slots must name disjoint, live writable records in dst until return.
    #[allow(unsafe_code)]
    unsafe fn read_slots(
        &self,
        layer: usize,
        slots: &[(usize, usize)],
        dst: *mut u8,
    ) -> std::io::Result<()> {
        // SAFETY: both implementations have the same record ownership contract.
        unsafe {
            match self {
                Self::MiniMax(src) => src.read_slots(layer, slots, dst),
                Self::Direct(src) => src.read_slots(layer, slots, dst),
            }
        }
    }
}

#[derive(Debug)]
enum ExpertSource {
    Packed(Box<ExpertOffloadContext>),
    Shards(Arc<ShardSource>),
    Gguf(Arc<GgufExpertStreamSource>),
}

/// The routed experts of every sparse layer, read from packed files or streamed
/// directly from GGUF as each layer routes (optionally backed by an in-memory
/// LRU/LFU cache, adaptive pressure controller, and Markov async prefetcher).
#[derive(Debug)]
pub struct OffloadedExperts {
    source: ExpertSource,
    layout: ExpertPackLayout,
    slabs: Arc<SlabPool>,
    /// Most expert bytes one slab holds; see [`DEFAULT_SLAB_BYTES`].
    slab_bytes: usize,
    params: QuantParams,
    counters: ReadCounters,
    cache: Option<Mutex<ExpertCache>>,
    adaptive_controller: Option<Mutex<AdaptiveExpertCacheController>>,
    predictor: Option<Mutex<MarkovExpertPredictor>>,
    prefetcher: Option<AsyncExpertPrefetcher>,
    router_lookahead: Mutex<RouterLookaheadTable>,
    hot_pinner: Mutex<HotExpertPinner>,
    ssd_read_gbps: Option<f64>,
    layer_ordinals: HashMap<usize, usize>,
    next_moe_layer: HashMap<usize, usize>,
}

impl std::fmt::Debug for SlabPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlabPool").finish_non_exhaustive()
    }
}

impl OffloadedExperts {
    /// Open the packed experts in `dir`, reading [`SLAB_BYTES_ENV_VAR`] and
    /// [`EXPERT_CACHE_MB_ENV_VAR`] (defaulting to `DEFAULT_SLAB_BYTES` and no RAM cache).
    pub fn open(dir: &Path) -> std::io::Result<Self> {
        Self::open_with_options(dir, ExpertOffloadOptions::default())
    }

    /// Open the packed experts in `dir` with an explicit slab budget in bytes.
    pub fn open_with_slab_bytes(dir: &Path, slab_bytes: usize) -> std::io::Result<Self> {
        Self::open_with_options(
            dir,
            ExpertOffloadOptions {
                slab_bytes,
                ..ExpertOffloadOptions::default()
            },
        )
    }

    /// Open packed experts in `dir` (or a streamable `.gguf` MoE file/dir when no
    /// `layout.json` is present) with explicit slab, cache, and prefetch options.
    pub fn open_with_options(dir: &Path, options: ExpertOffloadOptions) -> std::io::Result<Self> {
        if !dir.join("layout.json").exists()
            && !dir.join("model.safetensors").is_file()
            && !dir.join("model.safetensors.index.json").is_file()
            && gguf_file_has_streamable_experts(dir)
        {
            return Self::open_gguf(dir, options);
        }
        if !dir.join("layout.json").exists()
            && (dir.join("model.safetensors").is_file()
                || dir.join("model.safetensors.index.json").is_file())
        {
            let (source, layout, params) = Direct::open(dir).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("direct expert stream: {e:#}"),
                )
            })?;
            return Ok(Self::with_source(
                ExpertSource::Shards(Arc::new(ShardSource::Direct(source))),
                layout,
                params,
                dir,
                options,
            ));
        }
        let ctx = ExpertOffloadContext::new(dir)?;
        let layout = ctx.layout.clone();
        let params = QuantParams {
            group_size: layout.group_size as i32,
            bits: layout.bits.bit_width() as i32,
            mode: QuantizedMode::Affine,
        };
        // The record's component sizes are what the views below index by.
        let (hidden, inter) = (layout.hidden_dim, layout.intermediate_dim);
        let pack = layout.bits.pack_factor();
        if hidden % pack != 0 || inter % pack != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "packed experts: hidden {hidden} and intermediate {inter} must be multiples \
                     of the {pack} values a word holds"
                ),
            ));
        }
        Ok(Self::with_source(
            ExpertSource::Packed(Box::new(ctx)),
            layout,
            params,
            dir,
            options,
        ))
    }

    pub(crate) fn open_minimax(
        dir: &Path,
        config: &MiniMaxM3Config,
        options: ExpertOffloadOptions,
    ) -> Result<Arc<Self>, Exception> {
        let (source, layout) = ExpertStream::open(dir, config)
            .map_err(|e| Exception::custom(format!("MiniMax expert stream: {e:#}")))?;
        Ok(Arc::new(Self::with_source(
            ExpertSource::Shards(Arc::new(ShardSource::MiniMax(source))),
            layout,
            QuantParams::defaults_for(QuantizedMode::Nvfp4),
            dir,
            options,
        )))
    }

    #[allow(clippy::type_complexity)]
    fn init_runtime_components(
        layout: &ExpertPackLayout,
        dir: &Path,
        options: ExpertOffloadOptions,
    ) -> (
        Option<Mutex<ExpertCache>>,
        Option<Mutex<AdaptiveExpertCacheController>>,
        Option<Mutex<MarkovExpertPredictor>>,
        Option<AsyncExpertPrefetcher>,
        Option<f64>,
    ) {
        let hw = HardwareProfile::detect(if matches!(options.prefetch, ExpertPrefetchMode::Auto) {
            Some(dir)
        } else {
            None
        });
        // When `adaptive_cache` is requested with `cache_bytes == 0`, allocate a
        // bounded initial arena sized to at most 1/16 of the working set (or the
        // full expert footprint when smaller) so adaptive caching actually runs.
        let total_expert_bytes = layout
            .expert_size
            .saturating_mul(layout.num_experts)
            .saturating_mul(layout.moe_layer_indices.len().max(1));
        let effective_cache_bytes = if options.cache_bytes > 0 {
            options.cache_bytes
        } else if options.adaptive_cache && layout.expert_size > 0 {
            let auto_cap = (hw.working_set_bytes / 16) as usize;
            auto_cap.min(total_expert_bytes).max(layout.expert_size)
        } else {
            0
        };
        let cache = ExpertCache::new(
            layout.expert_size,
            effective_cache_bytes,
            options.policy,
            options.pin_memory,
        )
        .map(Mutex::new);
        let adaptive_controller = options.adaptive_cache.then(|| {
            let max_b = effective_cache_bytes.max(layout.expert_size) as u64;
            let min_b = (layout.expert_size as u64).min(max_b);
            Mutex::new(AdaptiveExpertCacheController::new(
                ExpertCacheSetting::Auto,
                hw.working_set_bytes,
                min_b,
                max_b,
            ))
        });
        let enable_prefetch = match options.prefetch {
            ExpertPrefetchMode::Off => false,
            ExpertPrefetchMode::On => true,
            ExpertPrefetchMode::Auto => resolve_expert_prefetch(ExpertPrefetchMode::Auto, &hw),
        };
        let prefetcher = if enable_prefetch {
            AsyncExpertPrefetcher::new().ok()
        } else {
            None
        };
        let predictor = prefetcher
            .is_some()
            .then(|| Mutex::new(MarkovExpertPredictor::new()));
        (
            cache,
            adaptive_controller,
            predictor,
            prefetcher,
            hw.ssd_read_gbps,
        )
    }

    fn with_source(
        source: ExpertSource,
        layout: ExpertPackLayout,
        params: QuantParams,
        dir: &Path,
        options: ExpertOffloadOptions,
    ) -> Self {
        let (cache, adaptive_controller, predictor, prefetcher, ssd_read_gbps) =
            Self::init_runtime_components(&layout, dir, options);
        let (layer_ordinals, next_moe_layer) = build_layer_topology(&layout.moe_layer_indices);
        Self {
            source,
            layout,
            slabs: Arc::new(SlabPool::default()),
            slab_bytes: options.slab_bytes,
            params,
            counters: ReadCounters::default(),
            cache,
            adaptive_controller,
            predictor,
            prefetcher,
            router_lookahead: Mutex::new(RouterLookaheadTable::new()),
            hot_pinner: Mutex::new(HotExpertPinner::default()),
            ssd_read_gbps,
            layer_ordinals,
            next_moe_layer,
        }
    }

    /// Open a `.gguf` MoE file (or directory containing a single `.gguf`) for
    /// zero-duplication on-demand expert streaming without repacking.
    pub fn open_gguf(path: &Path, options: ExpertOffloadOptions) -> std::io::Result<Self> {
        let source = GgufExpertStreamSource::open(path).map_err(std::io::Error::other)?;
        let Some((_, first)) = source.layers().iter().next() else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "GGUF file {} has no streamable MoE expert layers",
                    path.display()
                ),
            ));
        };
        let moe_layer_indices: Vec<usize> = source.layers().keys().copied().collect();
        let num_layers = moe_layer_indices
            .last()
            .copied()
            .map_or(0, |last| last.saturating_add(1));
        let num_experts = first.num_experts();
        let [inter_u64, hidden_u64] = first.gate.expert_dims().unwrap_or([0, 0]);
        let hidden_dim = usize::try_from(hidden_u64).unwrap_or(0);
        let intermediate_dim = usize::try_from(inter_u64).unwrap_or(0);
        let expert_size = first
            .gate
            .expert_span(first.layer, 0)
            .ok()
            .map_or(0, |s| s.byte_len)
            .saturating_add(
                first
                    .up
                    .expert_span(first.layer, 0)
                    .ok()
                    .map_or(0, |s| s.byte_len),
            )
            .saturating_add(
                first
                    .down
                    .expert_span(first.layer, 0)
                    .ok()
                    .map_or(0, |s| s.byte_len),
            )
            .max(1);
        let mut layout = ExpertPackLayout::new_with_kind(
            source.architecture().unwrap_or("gguf").to_string(),
            num_layers,
            num_experts,
            hidden_dim,
            intermediate_dim,
            64,
            PackedBits::Four,
            moe_layer_indices.clone(),
            ExpertPackKind::Gated,
        );
        layout.expert_size = expert_size;
        let probe_dir = path.parent().unwrap_or(path);
        let (cache, adaptive_controller, predictor, prefetcher, ssd_read_gbps) =
            Self::init_runtime_components(&layout, probe_dir, options);
        let predictor = predictor.or_else(|| Some(Mutex::new(MarkovExpertPredictor::new())));
        let (layer_ordinals, next_moe_layer) = build_layer_topology(&moe_layer_indices);
        Ok(Self {
            source: ExpertSource::Gguf(Arc::new(source)),
            layout,
            slabs: Arc::new(SlabPool::default()),
            slab_bytes: options.slab_bytes,
            params: QuantParams {
                group_size: 64,
                bits: 4,
                mode: QuantizedMode::Affine,
            },
            counters: ReadCounters::default(),
            cache,
            adaptive_controller,
            predictor,
            prefetcher,
            router_lookahead: Mutex::new(RouterLookaheadTable::new()),
            hot_pinner: Mutex::new(HotExpertPinner::default()),
            ssd_read_gbps,
            layer_ordinals,
            next_moe_layer,
        })
    }

    /// Register a sparse MoE layer's router projection `[num_experts, hidden_size]`
    /// for LES 2.0 CPU-side cross-layer lookahead prefetching.
    pub fn register_router_weight(&self, layer_idx: usize, weight: &Array) {
        if weight.ndim() != 2 {
            return;
        }
        let num_experts = weight.dim(0) as usize;
        let hidden_size = weight.dim(1) as usize;
        let w_f32 = weight.as_dtype(Dtype::Float32.as_i32());
        w_f32.eval();
        let vals = w_f32.as_slice::<f32>().to_vec();
        self.router_lookahead
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .register_layer(layer_idx, num_experts, hidden_size, vals);
    }

    fn submit_layer_prefetch(
        &self,
        pf: &AsyncExpertPrefetcher,
        target_layer: usize,
        predicted: Vec<usize>,
        expert_size: usize,
        read_bytes: usize,
    ) {
        if predicted.is_empty() || pf.has_layer(target_layer) {
            return;
        }
        let filtered: Vec<usize> = if let Some(cache_lock) = &self.cache {
            let cache = cache_lock.lock().unwrap_or_else(|e| e.into_inner());
            predicted
                .into_iter()
                .filter(|&e| !cache.contains(target_layer, e))
                .collect()
        } else {
            predicted
        };
        if filtered.is_empty() {
            return;
        }
        let num_experts = self.layout.num_experts;
        let requested = filtered.len().saturating_mul(read_bytes);
        let submitted = match &self.source {
            ExpertSource::Packed(ctx) => ctx
                .file_manager
                .file_for_layer(target_layer)
                .cloned()
                .is_some_and(|file| {
                    let io_pool = Arc::clone(&ctx.io_pool);
                    pf.submit_prefetch(target_layer, filtered, move |l, ex, cancelled| {
                        prefetch_packed_experts(
                            &file,
                            &io_pool,
                            l,
                            ex,
                            expert_size,
                            num_experts,
                            cancelled,
                        )
                    })
                }),
            ExpertSource::Shards(src) => {
                let src = src.clone();
                pf.submit_prefetch(
                    target_layer,
                    filtered,
                    move |layer_idx, experts, cancelled| {
                        let mut bytes = vec![0; experts.len() * expert_size];
                        for (slot, expert_idx) in experts.iter().copied().enumerate() {
                            if cancelled.load(Ordering::Acquire) {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::Interrupted,
                                    "prefetch cancelled",
                                ));
                            }
                            // SAFETY: each enumerated slot has one full writable record until read_slots returns.
                            #[allow(unsafe_code)]
                            unsafe {
                                src.read_slots(
                                    layer_idx,
                                    &[(slot, expert_idx)],
                                    bytes.as_mut_ptr(),
                                )?
                            };
                        }
                        Ok(PrefetchedExpertSlab {
                            layer_idx,
                            experts: experts.to_vec(),
                            expert_size,
                            bytes,
                        })
                    },
                )
            }
            ExpertSource::Gguf(_) => false,
        };
        if submitted {
            self.counters
                .prefetch_requested_bytes
                .fetch_add(requested as u64, Ordering::Relaxed);
        }
    }

    /// Attach a custom [`AdaptiveExpertCacheController`] for telemetry and dynamic sizing.
    pub fn with_adaptive_controller(mut self, controller: AdaptiveExpertCacheController) -> Self {
        self.adaptive_controller = Some(Mutex::new(controller));
        self
    }

    /// Current adaptive cache telemetry snapshot, if an adaptive controller is active.
    pub fn adaptive_cache_stats(&self) -> Option<AdaptiveCacheStats> {
        self.adaptive_controller
            .as_ref()
            .map(|c| c.lock().unwrap_or_else(|e| e.into_inner()).snapshot())
    }

    /// Whether background async expert prefetching is active.
    pub fn prefetch_enabled(&self) -> bool {
        self.prefetcher.is_some()
    }

    /// Direct GGUF stream source when backed by a `.gguf` file, or `None` for packed experts.
    pub fn gguf_source(&self) -> Option<&Arc<GgufExpertStreamSource>> {
        match &self.source {
            ExpertSource::Gguf(src) => Some(src),
            ExpertSource::Packed(_) | ExpertSource::Shards(_) => None,
        }
    }

    /// What has been read since the last [`reset_stats`](Self::reset_stats).
    pub fn stats(&self) -> ExpertReadStats {
        let pinned_bytes = self.cache.as_ref().map_or(0, |c| {
            c.lock().unwrap_or_else(|e| e.into_inner()).pinned_bytes()
        });
        ExpertReadStats {
            experts: self.counters.experts.load(Ordering::Relaxed),
            bytes: self.counters.bytes.load(Ordering::Relaxed),
            read_us: self.counters.read_us.load(Ordering::Relaxed),
            cache_hits: self.counters.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.counters.cache_misses.load(Ordering::Relaxed),
            pinned_bytes,
            prefetch_hits: self.counters.prefetch_hits.load(Ordering::Relaxed),
            prefetch_misses: self.counters.prefetch_misses.load(Ordering::Relaxed),
            prefetch_served_bytes: self.counters.prefetch_served_bytes.load(Ordering::Relaxed),
            prefetch_late_bytes: self.counters.prefetch_late_bytes.load(Ordering::Relaxed),
            prefetch_requested_bytes: self
                .counters
                .prefetch_requested_bytes
                .load(Ordering::Relaxed),
        }
    }

    /// Boolean residency mask for `layer` across `0..num_experts`, when the RAM
    /// cache is active. Used by residency-bias MoE routing.
    pub fn resident_expert_mask(&self, layer: usize, num_experts: usize) -> Option<Vec<bool>> {
        let cache = self
            .cache
            .as_ref()?
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Some(cache.resident_mask_for_layer(layer, num_experts))
    }

    /// `[num_experts]` float32 array (`1.0` where expert is cached in RAM,
    /// `0.0` otherwise), or `None` when the cache is disabled.
    pub fn resident_expert_array(&self, layer: usize, num_experts: usize) -> Option<Array> {
        let mask = self.resident_expert_mask(layer, num_experts)?;
        let vals: Vec<f32> = mask
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect();
        Some(Array::from_slice(&vals, &[num_experts as i32]))
    }

    /// Zero the read counters.
    pub fn reset_stats(&self) {
        self.counters.experts.store(0, Ordering::Relaxed);
        self.counters.bytes.store(0, Ordering::Relaxed);
        self.counters.read_us.store(0, Ordering::Relaxed);
        self.counters.cache_hits.store(0, Ordering::Relaxed);
        self.counters.cache_misses.store(0, Ordering::Relaxed);
        self.counters.prefetch_hits.store(0, Ordering::Relaxed);
        self.counters.prefetch_misses.store(0, Ordering::Relaxed);
        self.counters
            .prefetch_served_bytes
            .store(0, Ordering::Relaxed);
        self.counters
            .prefetch_late_bytes
            .store(0, Ordering::Relaxed);
        self.counters
            .prefetch_requested_bytes
            .store(0, Ordering::Relaxed);
    }

    /// The layout of the packed files.
    pub fn layout(&self) -> &ExpertPackLayout {
        &self.layout
    }

    /// Open packed experts from `dir` with explicit [`ExpertOffloadOptions`].
    pub(crate) fn open_shared_with_options(
        dir: &Path,
        options: ExpertOffloadOptions,
    ) -> Result<Arc<Self>, Exception> {
        let experts = Self::open_with_options(dir, options)
            .map_err(|e| Exception::custom(format!("expert offload init: {e}")))?;
        Ok(Arc::new(experts))
    }

    /// Verify that layer `layer_idx` in `dir` matches `expected_experts` and
    /// `expected_kind`.
    pub(crate) fn validate_layer(
        &self,
        layer_idx: usize,
        expected_experts: usize,
        expected_kind: ExpertPackKind,
        dir: &Path,
    ) -> Result<(), Exception> {
        if self.layout.kind != expected_kind {
            return Err(Exception::custom(format!(
                "packed experts in {} have kind {:?}, model expects {:?}",
                dir.display(),
                self.layout.kind,
                expected_kind
            )));
        }
        if !self.layout.moe_layer_indices.contains(&layer_idx) {
            return Err(Exception::custom(format!(
                "layer {layer_idx} is a sparse layer, but packed experts in {} have none for it",
                dir.display()
            )));
        }
        if self.layout.num_experts != expected_experts {
            return Err(Exception::custom(format!(
                "packed experts in {} hold {} experts per layer, model has {}",
                dir.display(),
                self.layout.num_experts,
                expected_experts
            )));
        }
        Ok(())
    }

    /// `Σ_k weights[s, k] · down(silu(gate(x_s)) · up(x_s))` over each token's
    /// routed experts of layer `layer_idx`: `x_flat` is `[S, hidden]`, `inds`
    /// and `weights` are `[S, top_k]`. The result is `[S, hidden]`, lazy.
    pub(crate) fn routed(
        &self,
        layer_idx: usize,
        x_flat: &Array,
        inds: &Array,
        weights: &Array,
    ) -> Result<(Array, OffloadTimings), Exception> {
        self.routed_with(layer_idx, x_flat, inds, weights, |g, u| {
            nn::silu(g).multiply(u)
        })
    }

    /// Gated-MLP routed forward with a custom `(gate, up) -> hidden` activation
    /// (e.g. Gemma 4 GeGLU or Inkling 2 softcapped SwiGLU).
    pub(crate) fn routed_with<F>(
        &self,
        layer_idx: usize,
        x_flat: &Array,
        inds: &Array,
        weights: &Array,
        activate: F,
    ) -> Result<(Array, OffloadTimings), Exception>
    where
        F: Fn(&Array, &Array) -> Array,
    {
        if self.layout.kind != ExpertPackKind::Gated {
            return Err(Exception::custom(
                "routed_with requires a gated 3-projection expert pack (kind = Gated)",
            ));
        }
        if let ExpertSource::Gguf(gguf) = &self.source {
            let started = Instant::now();
            let (out, active, bytes) =
                gguf.routed_with(layer_idx, x_flat, inds, weights, x_flat.dtype(), activate)?;
            let read_us = started.elapsed().as_micros() as u64;
            self.record_gguf_route(layer_idx, &active, bytes, read_us);
            return Ok((
                out,
                OffloadTimings {
                    read_us,
                    experts_read: active.len(),
                },
            ));
        }
        self.run_windows(
            layer_idx,
            x_flat,
            inds,
            weights,
            |backing, n, x_w, slots, w_w| {
                let (gate, up, down) = self.views(backing, n);
                switch_glu(x_w, &gate, &up, &down, slots, w_w, &activate)
            },
        )
    }

    /// Input-gated routed forward (`experts(x * score)`), as Llama 4 uses.
    pub(crate) fn routed_gated_input_with<F>(
        &self,
        layer_idx: usize,
        x_flat: &Array,
        inds: &Array,
        weights: &Array,
        activate: F,
    ) -> Result<(Array, OffloadTimings), Exception>
    where
        F: Fn(&Array, &Array) -> Array,
    {
        if self.layout.kind != ExpertPackKind::Gated {
            return Err(Exception::custom(
                "routed_gated_input_with requires a gated 3-projection expert pack (kind = Gated)",
            ));
        }
        if let ExpertSource::Gguf(gguf) = &self.source {
            let started = Instant::now();
            let (out, active, bytes) = gguf.routed_gated_input_with(
                layer_idx,
                x_flat,
                inds,
                weights,
                x_flat.dtype(),
                activate,
            )?;
            let read_us = started.elapsed().as_micros() as u64;
            self.record_gguf_route(layer_idx, &active, bytes, read_us);
            return Ok((
                out,
                OffloadTimings {
                    read_us,
                    experts_read: active.len(),
                },
            ));
        }
        self.run_windows(
            layer_idx,
            x_flat,
            inds,
            weights,
            |backing, n, x_w, slots, w_w| {
                let (gate, up, down) = self.views(backing, n);
                switch_glu_gated_input(
                    x_w,
                    GateUp::Split {
                        gate: &gate,
                        up: &up,
                    },
                    &down,
                    slots,
                    w_w,
                    &activate,
                )
            },
        )
    }

    /// Plain 2-projection (`fc1 -> act -> fc2`) routed forward, as Nemotron-H uses.
    pub(crate) fn routed_plain_with<F>(
        &self,
        layer_idx: usize,
        x_flat: &Array,
        inds: &Array,
        weights: &Array,
        activate: F,
    ) -> Result<(Array, OffloadTimings), Exception>
    where
        F: Fn(&Array) -> Array,
    {
        if self.layout.kind != ExpertPackKind::Plain {
            return Err(Exception::custom(
                "routed_plain_with requires a plain 2-projection expert pack (kind = Plain); repack with updated pmetal pack-experts",
            ));
        }
        self.run_windows(
            layer_idx,
            x_flat,
            inds,
            weights,
            |backing, n, x_w, slots, w_w| {
                let (fc1, fc2) = self.views_plain(backing, n);
                switch_mlp(x_w, &fc1, &fc2, slots, w_w, &activate)
            },
        )
    }

    fn record_gguf_route(&self, layer_idx: usize, active: &[usize], bytes: u64, read_us: u64) {
        self.counters
            .experts
            .fetch_add(active.len() as u64, Ordering::Relaxed);
        self.counters.bytes.fetch_add(bytes, Ordering::Relaxed);
        self.counters.read_us.fetch_add(read_us, Ordering::Relaxed);
        if let Some(pred) = &self.predictor
            && let Some(&ordinal) = self.layer_ordinals.get(&layer_idx)
        {
            pred.lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_route(ordinal, active);
        }
    }

    fn run_windows(
        &self,
        layer_idx: usize,
        x_flat: &Array,
        inds: &Array,
        weights: &Array,
        mut eval_window: impl FnMut(ExpertBacking<'_>, usize, &Array, &Array, &Array) -> Array,
    ) -> Result<(Array, OffloadTimings), Exception> {
        if matches!(self.source, ExpertSource::Gguf(_)) {
            return Err(Exception::custom(
                "packed expert slab path invoked on a GGUF stream source",
            ));
        };
        if x_flat.ndim() != 2
            || inds.ndim() != 2
            || inds.shape() != weights.shape()
            || x_flat.dim(0) != inds.dim(0)
            || x_flat.dim(1) as usize != self.layout().hidden_dim
        {
            return Err(Exception::custom(format!(
                "expert layer {layer_idx} expects hidden width {} and matching routes, got input {:?}, ids {:?}, weights {:?}",
                self.layout().hidden_dim,
                x_flat.shape(),
                inds.shape(),
                weights.shape()
            )));
        }
        let (tokens, top_k) = (x_flat.dim(0) as usize, inds.dim(1) as usize);
        let inds_u32 = inds.as_dtype(Dtype::Uint32.as_i32());
        inds_u32.eval();
        let chosen: Vec<u32> = inds_u32.as_slice::<u32>().to_vec();
        if chosen.len() != tokens * top_k {
            return Err(Exception::custom(format!(
                "routing has {} entries for {tokens} tokens of {top_k} experts",
                chosen.len()
            )));
        }

        let expert_size = self.layout.expert_size;
        // NVFP4 global factors were read once at open, not on each miss.
        let read_bytes = if matches!(&self.source, ExpertSource::Shards(src) if matches!(src.as_ref(),ShardSource::MiniMax(_)))
        {
            expert_size - 3 * size_of::<f32>()
        } else {
            expert_size
        };
        let max_slots = (self.slab_bytes.min(i32::MAX as usize - PAGE) / expert_size).max(top_k);
        if max_slots > (i32::MAX as usize - PAGE) / expert_size {
            return Err(Exception::custom("expert route exceeds MLX slab limit"));
        }
        let mut timings = OffloadTimings::default();
        let mut outputs = Vec::new();
        if let Some(pf) = &self.prefetcher {
            pf.evict_passed_layers(layer_idx);
        }
        let (prefetched, late) = self
            .prefetcher
            .as_ref()
            .map_or((None, 0), |pf| pf.take_at_demand(layer_idx));
        if late > 0 {
            self.counters
                .prefetch_late_bytes
                .fetch_add(late.saturating_mul(read_bytes) as u64, Ordering::Relaxed);
        }
        let mut observed_experts: Vec<usize> = Vec::new();
        for (start, end) in token_windows(&chosen, top_k, max_slots) {
            let window = &chosen[start * top_k..end * top_k];
            let (experts, slot_of) = unique_in_order(window);
            for &e in &experts {
                let e_usize = e as usize;
                if !observed_experts.contains(&e_usize) {
                    observed_experts.push(e_usize);
                }
            }

            let slab = Arc::new(self.slabs.acquire(experts.len() * expert_size)?);
            let read_start = Instant::now();
            let mut pf_hits = 0usize;
            let mut pf_misses = 0usize;
            let (hits, misses_len) = if self.cache.is_some() || prefetched.is_some() {
                // Zero-copy fast path: single-expert cache hits on packed affine/NVFP4
                // sources can be wrapped directly over `RawArena` via `Array::from_external`,
                // eliminating slab allocation and `copy_from_slice` amplification.
                if experts.len() == 1
                    && matches!(&self.source, ExpertSource::Packed(_))
                    && let Some(cache_lock) = &self.cache
                    && let Some(view) = cache_lock
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .try_external_view(layer_idx, experts[0] as usize)
                {
                    let read_us = read_start.elapsed().as_micros() as u64;
                    timings.read_us += read_us;
                    self.counters.read_us.fetch_add(read_us, Ordering::Relaxed);
                    self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
                    let slots: Vec<u32> = window.iter().map(|e| slot_of[e]).collect();
                    let slots = Array::from_slice(&slots, &[(end - start) as i32, top_k as i32]);
                    let (x_w, w_w) = if end - start == tokens {
                        (x_flat.clone(), weights.clone())
                    } else {
                        (
                            slice_axis(x_flat, 0, start as i32, end as i32),
                            slice_axis(weights, 0, start as i32, end as i32),
                        )
                    };
                    let output = eval_window(ExpertBacking::Arena(&view), 1, &x_w, &slots, &w_w);
                    if end < tokens {
                        output.eval();
                    }
                    outputs.push(output);
                    continue;
                }
                let mut misses: Vec<(usize, usize)> = Vec::new();
                let mut hit_count = 0usize;
                {
                    let mut cache_guard = self
                        .cache
                        .as_ref()
                        .map(|c| c.lock().unwrap_or_else(|e| e.into_inner()));
                    for (slot, &expert) in experts.iter().enumerate() {
                        // SAFETY: `slab` holds `experts.len() * expert_size` bytes and is unaliased.
                        #[allow(unsafe_code)]
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                slab.ptr.as_ptr().add(slot * expert_size),
                                expert_size,
                            )
                        };
                        let expert_usize = expert as usize;
                        if cache_guard
                            .as_mut()
                            .is_some_and(|cache| cache.try_copy_into(layer_idx, expert_usize, dst))
                        {
                            hit_count += 1;
                        } else if let Some(slice) = prefetched
                            .as_ref()
                            .and_then(|pf| pf.expert_slice(expert_usize))
                            .filter(|s| s.len() == expert_size)
                        {
                            dst.copy_from_slice(slice);
                            pf_hits += 1;
                            if let Some(cache) = cache_guard.as_mut() {
                                cache.insert(layer_idx, expert_usize, slice);
                            }
                        } else {
                            if prefetched.is_some() {
                                pf_misses += 1;
                            }
                            misses.push((slot, expert_usize));
                        }
                    }
                }
                if !misses.is_empty() {
                    // SAFETY: `slab` holds `experts.len() * expert_size` bytes, every miss slot is
                    // distinct and within bounds, and nothing else reads `slab` yet.
                    #[allow(unsafe_code)]
                    unsafe {
                        match &self.source {
                            ExpertSource::Packed(ctx) => {
                                ctx.read_experts_into_slots(layer_idx, &misses, slab.ptr.as_ptr())
                            }
                            ExpertSource::Shards(src) => {
                                src.read_slots(layer_idx, &misses, slab.ptr.as_ptr())
                            }
                            ExpertSource::Gguf(_) => unreachable!(),
                        }
                    }
                    .map_err(|e| {
                        Exception::custom(format!("expert pread layer {layer_idx}: {e}"))
                    })?;

                    if let Some(cache_lock) = &self.cache {
                        let mut cache = cache_lock.lock().unwrap_or_else(|e| e.into_inner());
                        let insert_cap = cache.max_active_slots.min(misses.len());
                        for &(slot, expert_idx) in misses.iter().take(insert_cap) {
                            // SAFETY: `read_experts_into_slots` just filled this slot.
                            #[allow(unsafe_code)]
                            let src = unsafe {
                                std::slice::from_raw_parts(
                                    slab.ptr.as_ptr().add(slot * expert_size),
                                    expert_size,
                                )
                            };
                            cache.insert(layer_idx, expert_idx, src);
                        }
                    }
                }
                (hit_count, misses.len())
            } else {
                let experts_usize: Vec<usize> = experts.iter().map(|&e| e as usize).collect();
                // SAFETY: the slab holds `experts.len() * expert_size` bytes, and
                // nothing else has it until the arrays below are built.
                #[allow(unsafe_code)]
                unsafe {
                    match &self.source {
                        ExpertSource::Packed(ctx) => {
                            ctx.read_experts_into(layer_idx, &experts_usize, slab.ptr.as_ptr())
                        }
                        ExpertSource::Shards(src) => src.read_slots(
                            layer_idx,
                            &experts_usize.into_iter().enumerate().collect::<Vec<_>>(),
                            slab.ptr.as_ptr(),
                        ),
                        ExpertSource::Gguf(_) => unreachable!(),
                    }
                }
                .map_err(|e| Exception::custom(format!("expert pread layer {layer_idx}: {e}")))?;
                (0, experts.len())
            };

            let read_us = read_start.elapsed().as_micros() as u64;
            timings.read_us += read_us;
            timings.experts_read += misses_len;
            self.counters
                .experts
                .fetch_add(misses_len as u64, Ordering::Relaxed);
            self.counters
                .bytes
                .fetch_add((misses_len * read_bytes) as u64, Ordering::Relaxed);
            self.counters.read_us.fetch_add(read_us, Ordering::Relaxed);
            self.counters
                .cache_hits
                .fetch_add(hits as u64, Ordering::Relaxed);
            self.counters
                .cache_misses
                .fetch_add(misses_len as u64, Ordering::Relaxed);
            if pf_hits > 0 {
                self.counters
                    .prefetch_served_bytes
                    .fetch_add((pf_hits * read_bytes) as u64, Ordering::Relaxed);
                self.counters
                    .prefetch_hits
                    .fetch_add(pf_hits as u64, Ordering::Relaxed);
            }
            if pf_misses > 0 {
                self.counters
                    .prefetch_misses
                    .fetch_add(pf_misses as u64, Ordering::Relaxed);
            }
            if let Some(ctrl_lock) = &self.adaptive_controller {
                let mut ctrl = ctrl_lock.lock().unwrap_or_else(|e| e.into_inner());
                for _ in 0..hits {
                    ctrl.record_access(true, 0);
                }
                for _ in 0..misses_len {
                    ctrl.record_access(false, read_bytes as u64);
                }
                let budget = ctrl.recommended_budget_bytes();
                drop(ctrl);
                if let Some(cache_lock) = &self.cache {
                    cache_lock
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .set_budget_bytes(usize::try_from(budget).unwrap_or(usize::MAX));
                }
            }

            let slots: Vec<u32> = window.iter().map(|e| slot_of[e]).collect();
            let slots = Array::from_slice(&slots, &[(end - start) as i32, top_k as i32]);
            let (x_w, w_w) = if end - start == tokens {
                (x_flat.clone(), weights.clone())
            } else {
                (
                    slice_axis(x_flat, 0, start as i32, end as i32),
                    slice_axis(weights, 0, start as i32, end as i32),
                )
            };
            let output = eval_window(
                ExpertBacking::Slab(&slab),
                experts.len(),
                &x_w,
                &slots,
                &w_w,
            );
            // Lazy graphs would retain every slab until the full prompt is evaluated.
            if end < tokens {
                output.eval();
            }
            outputs.push(output);
        }

        // LES 2.0 hot decode-expert pinning + cross-layer router lookahead prefetch.
        if tokens == 1 && !observed_experts.is_empty() {
            let sync_pins = self
                .hot_pinner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_decode_experts(layer_idx, &observed_experts);
            let is_last_moe = !self.next_moe_layer.contains_key(&layer_idx);
            if (sync_pins || is_last_moe)
                && let Some(cache_lock) = &self.cache
            {
                let cap = {
                    let c = cache_lock.lock().unwrap_or_else(|e| e.into_inner());
                    c.capacity_slots / 4
                };
                if cap > 0 {
                    let pins = self
                        .hot_pinner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .desired_pins(cap, 2.5);
                    cache_lock
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .set_pinned(&pins);
                }
            }
        }

        // Update Markov routing table and schedule background prefetch (LES 2.0
        // router lookahead depth 4–8 on decode when routers are registered, else
        // single-layer Markov fallback).
        let markov_next = if let Some(pred_lock) = &self.predictor
            && let Some(&ordinal) = self.layer_ordinals.get(&layer_idx)
            && !observed_experts.is_empty()
        {
            let mut pred = pred_lock.lock().unwrap_or_else(|e| e.into_inner());
            pred.record_route(ordinal, &observed_experts);
            let next_list = pred.predict_next_layer(ordinal, top_k.max(1));
            self.next_moe_layer
                .get(&layer_idx)
                .copied()
                .map(|nl| (nl, next_list))
        } else {
            None
        };

        if let Some(pf) = &self.prefetcher {
            let lookahead_jobs = if tokens == 1
                && !self
                    .router_lookahead
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_empty()
            {
                let x_f32 = x_flat.as_dtype(Dtype::Float32.as_i32());
                x_f32.eval();
                let h_slice = x_f32.as_slice::<f32>();
                let late_b = self.counters.prefetch_late_bytes.load(Ordering::Relaxed);
                let served_b = self.counters.prefetch_served_bytes.load(Ordering::Relaxed);
                let depth = adaptive_lookahead_depth(
                    DEFAULT_LOOKAHEAD_DEPTH,
                    late_b,
                    served_b,
                    self.ssd_read_gbps,
                );
                let prior_slice = markov_next.as_ref().map(|(nl, ex)| [(*nl, ex.clone())]);
                self.router_lookahead
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .predict_lookahead(
                        layer_idx,
                        h_slice,
                        top_k.max(1),
                        depth,
                        prior_slice.as_ref().map(|a| a.as_slice()),
                    )
            } else {
                Vec::new()
            };
            if !lookahead_jobs.is_empty() {
                for (target_layer, predicted) in lookahead_jobs {
                    self.submit_layer_prefetch(
                        pf,
                        target_layer,
                        predicted,
                        expert_size,
                        read_bytes,
                    );
                }
            } else if let Some((next_layer, predicted)) = markov_next {
                self.submit_layer_prefetch(pf, next_layer, predicted, expert_size, read_bytes);
            }
        }

        let routed = match outputs.len() {
            1 => outputs.remove(0),
            _ => ops::concatenate_axis(&outputs.iter().collect::<Vec<_>>(), 0),
        };
        Ok((routed, timings))
    }

    fn projection_view(
        &self,
        slab: ExpertBacking<'_>,
        slots: usize,
        components: [&ExpertComponent; 3],
        rows: i32,
        cols: i32,
    ) -> LayerWeight {
        let [w, sc, b] = components;
        let layout = &self.layout;
        let stride = layout.expert_size;
        let pack = layout.bits.pack_factor() as i32;
        let group = layout.group_size as i32;
        let s = slots as i32;
        let words = || slab.external(Dtype::Uint32, 4);

        let part = |source: &Array, unit: usize, c: &ExpertComponent, r: i32, c_dim: i32| {
            let per_record = (stride / unit) as i32;
            let records = source
                .slice(&[0], &[s * per_record])
                .reshape(&[s, per_record]);
            let from = (c.offset / unit) as i32;
            let to = ((c.offset + c.size) / unit) as i32;
            slice_axis(&records, 1, from, to).reshape(&[s, r, c_dim])
        };
        if let ExpertSource::Shards(src) = &self.source
            && let ShardSource::Direct(source) = src.as_ref()
        {
            let (ty, order) = match source.encoding {
                Encoding::Dense(t, order) => (t, Some(order)),
                Encoding::Packed(_, t) => (t, None),
            };
            let unit = match ty {
                Dtype::Uint8 => 1,
                Dtype::Float32 => 4,
                _ => 2,
            };
            let data = slab.external(ty, unit);
            if let Some(order) = order {
                let gate_up = w.offset == layout.record.gate_weight.offset
                    || w.offset == layout.record.up_weight.offset;
                let matrix = match order {
                    Order::Transposed if gate_up => {
                        let from = if w.offset == 0 { 0 } else { rows };
                        data.slice(&[0], &[s * (stride / unit) as i32])
                            .reshape(&[s, (stride / unit) as i32])
                            .slice(&[0, 0], &[s, 2 * rows * cols])
                            .reshape(&[s, cols, 2 * rows])
                            .slice(&[0, 0, from], &[s, cols, from + rows])
                    }
                    Order::Interleaved if gate_up => {
                        let phase = i32::from(w.offset != 0);
                        data.slice(&[0], &[s * (stride / unit) as i32])
                            .reshape(&[s, (stride / unit) as i32])
                            .slice(&[0, 0], &[s, 2 * rows * cols])
                            .reshape(&[s, rows, 2, cols])
                            .slice(&[0, 0, phase, 0], &[s, rows, phase + 1, cols])
                            .reshape(&[s, rows, cols])
                            .swap_axes(-1, -2)
                    }
                    Order::Transposed => part(&data, unit, w, cols, rows),
                    _ => part(&data, unit, w, rows, cols).swap_axes(-1, -2),
                };
                return LayerWeight::Dense(matrix);
            }
            return LayerWeight::Quantized {
                weight: part(&words(), 4, w, rows, cols / pack),
                scales: part(&data, unit, sc, rows, cols / group),
                biases: (b.size > 0).then(|| part(&data, unit, b, rows, cols / group)),
                tensor_scale: None,
                params: self.params,
            };
        }
        if self.params.mode == QuantizedMode::Nvfp4 {
            let bytes = slab.external(Dtype::Uint8, 1);
            let floats = slab.external(Dtype::Float32, 4);
            return LayerWeight::Quantized {
                weight: part(&words(), 4, w, rows, cols / pack),
                scales: part(&bytes, 1, sc, rows, cols / group),
                biases: None,
                tensor_scale: Some(part(&floats, 4, b, 1, 1).reshape(&[s])),
                params: self.params,
            };
        }
        let halves = slab.external(Dtype::Bfloat16, 2);
        LayerWeight::Quantized {
            weight: part(&words(), 4, w, rows, cols / pack),
            scales: part(&halves, 2, sc, rows, cols / group),
            biases: Some(part(&halves, 2, b, rows, cols / group)),
            tensor_scale: None,
            params: self.params,
        }
    }

    /// The gate, up and down projections of the `slots` experts in `slab`, as
    /// stacked quantized weights `[slots, out, in / pack]`: views of the slab's
    /// bytes, no copy.
    fn views(
        &self,
        slab: ExpertBacking<'_>,
        slots: usize,
    ) -> (LayerWeight, LayerWeight, LayerWeight) {
        let layout = &self.layout;
        let record = &layout.record;
        let (hidden, inter) = (layout.hidden_dim as i32, layout.intermediate_dim as i32);
        (
            self.projection_view(
                ExpertBacking::clone_ref(&slab),
                slots,
                [
                    &record.gate_weight,
                    &record.gate_scales,
                    &record.gate_biases,
                ],
                inter,
                hidden,
            ),
            self.projection_view(
                ExpertBacking::clone_ref(&slab),
                slots,
                [&record.up_weight, &record.up_scales, &record.up_biases],
                inter,
                hidden,
            ),
            self.projection_view(
                slab,
                slots,
                [
                    &record.down_weight,
                    &record.down_scales,
                    &record.down_biases,
                ],
                hidden,
                inter,
            ),
        )
    }

    /// The `fc1` (up) and `fc2` (down) projections of the `slots` plain
    /// experts in `slab`, as stacked quantized weights `[slots, out, in / pack]`.
    fn views_plain(&self, slab: ExpertBacking<'_>, slots: usize) -> (LayerWeight, LayerWeight) {
        let layout = &self.layout;
        let record = &layout.record;
        let (hidden, inter) = (layout.hidden_dim as i32, layout.intermediate_dim as i32);
        (
            self.projection_view(
                ExpertBacking::clone_ref(&slab),
                slots,
                [&record.up_weight, &record.up_scales, &record.up_biases],
                inter,
                hidden,
            ),
            self.projection_view(
                slab,
                slots,
                [
                    &record.down_weight,
                    &record.down_scales,
                    &record.down_biases,
                ],
                hidden,
                inter,
            ),
        )
    }
}

fn build_layer_topology(moe_layers: &[usize]) -> (HashMap<usize, usize>, HashMap<usize, usize>) {
    let mut sorted = moe_layers.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut ordinals = HashMap::with_capacity(sorted.len());
    let mut next_layer = HashMap::with_capacity(sorted.len());
    for (ord, &layer) in sorted.iter().enumerate() {
        ordinals.insert(layer, ord);
        if let Some(&next) = sorted.get(ord + 1) {
            next_layer.insert(layer, next);
        }
    }
    (ordinals, next_layer)
}

fn prefetch_packed_experts(
    file: &Arc<std::fs::File>,
    io_pool: &crate::expert_io::ExpertIoPool,
    layer_idx: usize,
    experts: &[usize],
    expert_size: usize,
    num_experts: usize,
    cancelled: &std::sync::atomic::AtomicBool,
) -> std::io::Result<PrefetchedExpertSlab> {
    let valid: Vec<usize> = experts
        .iter()
        .copied()
        .filter(|&e| e < num_experts)
        .collect();
    if cancelled.load(Ordering::Acquire) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            "prefetch cancelled",
        ));
    }
    let total = valid.len().checked_mul(expert_size).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "prefetch size overflow")
    })?;
    let mut bytes = vec![0u8; total];
    if valid.len() > 1 && expert_size > 0 {
        let base_addr = bytes.as_mut_ptr() as usize;
        let mut requests = Vec::with_capacity(valid.len());
        for (i, &expert_idx) in valid.iter().enumerate() {
            let offset = (expert_idx as u64)
                .checked_mul(expert_size as u64)
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "prefetch offset overflow",
                    )
                })?;
            let dst_addr = i
                .checked_mul(expert_size)
                .and_then(|off| base_addr.checked_add(off))
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "prefetch destination overflow",
                    )
                })?;
            requests.push(crate::expert_io::IoReadRequest {
                file: Arc::clone(file),
                offset,
                dst_addr,
                size: expert_size,
            });
        }
        // SAFETY: each slot `[i * expert_size, (i + 1) * expert_size)` is disjoint
        // within `bytes`, and `finish()` completes before `bytes` moves into the slab.
        #[allow(unsafe_code)]
        let handle = unsafe {
            io_pool.submit_scatter_reads_with_priority(
                &requests,
                crate::expert_io::IoPriority::Prefetch,
            )
        }?;
        handle.finish()?;
    } else if let Some(&expert_idx) = valid.first() {
        let offset = (expert_idx as u64)
            .checked_mul(expert_size as u64)
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "prefetch offset overflow")
            })?;
        let dst = &mut bytes[..expert_size];
        #[cfg(unix)]
        file.read_exact_at(dst, offset)?;
        #[cfg(not(unix))]
        {
            let mut cloned = file.try_clone()?;
            cloned.seek(SeekFrom::Start(offset))?;
            cloned.read_exact(dst)?;
        }
    }
    Ok(PrefetchedExpertSlab {
        layer_idx,
        experts: valid,
        expert_size,
        bytes,
    })
}

/// A 1-D array of `dtype` over the whole of `slab`, which the array keeps alive.
fn external(slab: &Arc<Slab>, dtype: Dtype, itemsize: usize) -> Array {
    // SAFETY: the slab is `capacity` readable bytes for as long as the array's
    // owner (a clone of the `Arc`) lives, and it is not written again until the
    // pool hands it out, which is after every array over it is gone.
    #[allow(unsafe_code)]
    unsafe {
        Array::from_external(
            slab.ptr.as_ptr(),
            &[(slab.capacity / itemsize) as i32],
            dtype,
            slab.clone(),
        )
    }
}

/// The experts in `chosen`, each once, in order of first use, and the slot each
/// takes.
fn unique_in_order(chosen: &[u32]) -> (Vec<u32>, HashMap<u32, u32>) {
    let mut experts = Vec::new();
    let mut slot_of = HashMap::new();
    for &expert in chosen {
        slot_of.entry(expert).or_insert_with(|| {
            experts.push(expert);
            (experts.len() - 1) as u32
        });
    }
    (experts, slot_of)
}

/// Cut the tokens into runs, each reaching at most `max_slots` distinct
/// experts, so each run's experts fit one slab. `chosen` is `[tokens, top_k]`;
/// a token's own experts are at most `top_k`, which `max_slots` covers.
fn token_windows(chosen: &[u32], top_k: usize, max_slots: usize) -> Vec<(usize, usize)> {
    let tokens = chosen.len() / top_k.max(1);
    let mut windows = Vec::new();
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut start = 0;
    for token in 0..tokens {
        let row = &chosen[token * top_k..(token + 1) * top_k];
        let new: std::collections::HashSet<u32> =
            row.iter().copied().filter(|e| !seen.contains(e)).collect();
        if token > start && seen.len() + new.len() > max_slots {
            windows.push((start, token));
            start = token;
            seen.clear();
        }
        seen.extend(row.iter().copied());
    }
    if tokens > start || windows.is_empty() {
        windows.push((start, tokens));
    }
    windows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experts_are_numbered_in_order_of_first_use() {
        let (experts, slot_of) = unique_in_order(&[7, 3, 7, 5, 3]);
        assert_eq!(experts, vec![7, 3, 5]);
        assert_eq!(slot_of[&7], 0);
        assert_eq!(slot_of[&3], 1);
        assert_eq!(slot_of[&5], 2);
    }

    #[test]
    fn windows_cover_every_token_once_and_respect_the_slab() {
        // Six tokens, two experts each, all different: 12 experts.
        let chosen: Vec<u32> = (0..12).collect();
        for max_slots in [2, 4, 5, 6, 12, 100] {
            let windows = token_windows(&chosen, 2, max_slots);
            let mut next = 0;
            for &(start, end) in &windows {
                assert_eq!(start, next, "windows are contiguous");
                assert!(end > start);
                let (experts, _) = unique_in_order(&chosen[start * 2..end * 2]);
                assert!(
                    experts.len() <= max_slots.max(2),
                    "{max_slots}: window {start}..{end} reaches {} experts",
                    experts.len()
                );
                next = end;
            }
            assert_eq!(next, 6, "every token is in a window");
        }
    }

    #[test]
    fn tokens_that_share_experts_share_a_window() {
        // Every token routes to the same two experts.
        let chosen = [4u32, 9].repeat(50);
        assert_eq!(token_windows(&chosen, 2, 2), vec![(0, 50)]);
    }

    #[test]
    fn the_pool_reuses_a_slab_once_it_is_given_back() {
        let pool = Arc::new(SlabPool::default());
        let first = pool.acquire(100).unwrap();
        let address = first.ptr;
        let capacity = first.capacity;
        assert_eq!(capacity % PAGE, 0);
        assert_eq!(address.as_ptr() as usize % PAGE, 0, "page aligned");
        drop(first);
        let again = pool.acquire(capacity).unwrap();
        assert_eq!(again.ptr, address, "the freed slab is the one reused");
        // Still in use, so a second request allocates.
        let other = pool.acquire(10).unwrap();
        assert_ne!(other.ptr, again.ptr);
    }

    #[test]
    fn expert_lru_cache_hits_eviction_and_byte_parity() {
        let expert_size = 16usize;
        let mut cache =
            ExpertCache::new(expert_size, expert_size * 2, ExpertCachePolicy::Lru, false).unwrap();
        let e0: Vec<u8> = (0..16u8).collect();
        let e1: Vec<u8> = (16..32u8).collect();
        let e2: Vec<u8> = (32..48u8).collect();

        cache.insert(0, 0, &e0);
        cache.insert(0, 1, &e1);
        let mut buf = vec![0u8; expert_size];
        // Hit on (0, 0) promotes it to MRU, making (0, 1) the LRU victim.
        assert!(cache.try_copy_into(0, 0, &mut buf));
        assert_eq!(buf, e0);

        // Inserting (0, 2) must evict (0, 1) and keep (0, 0).
        cache.insert(0, 2, &e2);
        assert!(!cache.try_copy_into(0, 1, &mut buf));
        assert!(cache.try_copy_into(0, 0, &mut buf));
        assert_eq!(buf, e0);
        assert!(cache.try_copy_into(0, 2, &mut buf));
        assert_eq!(buf, e2);
    }

    #[test]
    fn expert_lru_cache_zero_budget_is_disabled() {
        assert!(ExpertCache::new(4096, 0, ExpertCachePolicy::Lfu, false).is_none());
        assert!(ExpertCache::new(4096, 2048, ExpertCachePolicy::Lru, false).is_none());
    }

    #[test]
    fn expert_lfu_cache_beats_lru_on_zipfian_trace() {
        let expert_size = 16usize;
        let slots = 3usize;
        let mut lfu = ExpertCache::new(
            expert_size,
            expert_size * slots,
            ExpertCachePolicy::Lfu,
            false,
        )
        .unwrap();
        let mut lru = ExpertCache::new(
            expert_size,
            expert_size * slots,
            ExpertCachePolicy::Lru,
            false,
        )
        .unwrap();

        // Hot experts 0, 1, 2 accessed repeatedly; cold experts 3, 4, 5 scan past once.
        let mut trace = Vec::new();
        for _ in 0..4 {
            trace.extend([0usize, 1, 2]);
        }
        // Scan 3 cold items then return to hot 0, 1, 2.
        for _ in 0..4 {
            trace.extend([3, 4, 5, 0, 1, 2, 0, 1, 2]);
        }

        let run_trace = |cache: &mut ExpertCache| -> usize {
            let mut hits = 0usize;
            let mut buf = vec![0u8; expert_size];
            for &e in &trace {
                if cache.try_copy_into(0, e, &mut buf) {
                    hits += 1;
                } else {
                    let payload = vec![e as u8; expert_size];
                    cache.insert(0, e, &payload);
                }
            }
            hits
        };

        let lfu_hits = run_trace(&mut lfu);
        let lru_hits = run_trace(&mut lru);
        assert!(
            lfu_hits > lru_hits,
            "LFU ({lfu_hits}) should beat LRU ({lru_hits}) on skewed Zipfian trace"
        );
    }

    #[test]
    fn expert_cache_pin_memory_and_resident_mask() {
        let expert_size = 64usize;
        let mut cache =
            ExpertCache::new(expert_size, expert_size * 4, ExpertCachePolicy::Lfu, true).unwrap();
        cache.insert(2, 1, &[1u8; 64]);
        cache.insert(2, 5, &[5u8; 64]);
        cache.insert(3, 0, &[9u8; 64]);
        let mask = cache.resident_mask_for_layer(2, 8);
        assert_eq!(
            mask,
            vec![false, true, false, false, false, true, false, false]
        );
        // Either pinned cleanly or gracefully fell back to 0 under strict RLIMIT_MEMLOCK.
        assert!(cache.pinned_bytes() == 0 || cache.pinned_bytes() >= PAGE as u64);
    }

    #[test]
    #[serial_test::serial]
    fn scoped_prefetch_override_restores_previous_mode() {
        let before = ExpertOffloadOptions::default().prefetch;
        {
            let _g1 = scoped_expert_prefetch_override(ExpertPrefetchMode::On);
            assert_eq!(
                ExpertOffloadOptions::default().prefetch,
                ExpertPrefetchMode::On
            );
            {
                let _g2 = scoped_expert_prefetch_override(ExpertPrefetchMode::Off);
                assert_eq!(
                    ExpertOffloadOptions::default().prefetch,
                    ExpertPrefetchMode::Off
                );
            }
            assert_eq!(
                ExpertOffloadOptions::default().prefetch,
                ExpertPrefetchMode::On
            );
        }
        assert_eq!(ExpertOffloadOptions::default().prefetch, before);
    }

    #[test]
    fn expert_cache_set_budget_bytes_compacts_hot_tail_slots_without_corruption() {
        let expert_size = PAGE;
        let mut cache =
            ExpertCache::new(expert_size, expert_size * 4, ExpertCachePolicy::Lru, false).unwrap();
        let payloads: Vec<Vec<u8>> = (0..4usize)
            .map(|e| {
                (0..expert_size)
                    .map(|i| ((e * 37 + i * 13) & 0xff) as u8)
                    .collect()
            })
            .collect();
        for (e, payload) in payloads.iter().enumerate() {
            cache.insert(0, e, payload);
        }
        let mut buf = vec![0u8; expert_size];
        // Touch slots 2 and 3 so they are MRU and slots 0 and 1 are evicted.
        assert!(cache.try_copy_into(0, 2, &mut buf));
        assert_eq!(buf, payloads[2]);
        assert!(cache.try_copy_into(0, 3, &mut buf));
        assert_eq!(buf, payloads[3]);

        // Shrink budget to 2 slots — slots 2 and 3 must be compacted below limit
        // and retain their exact weight bytes after tail reclamation.
        cache.set_budget_bytes(expert_size * 2);
        assert_eq!(cache.map.len(), 2);
        assert_eq!(cache.max_active_slots, 2);
        assert!(cache.map.values().all(|&idx| idx < 2));
        assert!(!cache.try_copy_into(0, 0, &mut buf));
        assert!(!cache.try_copy_into(0, 1, &mut buf));
        assert!(cache.try_copy_into(0, 2, &mut buf));
        assert_eq!(buf, payloads[2]);
        assert!(cache.try_copy_into(0, 3, &mut buf));
        assert_eq!(buf, payloads[3]);

        // Also verify free_slots are never leaked when inserting at full capacity
        // or while an external zero-copy view holds a clone of the arena.
        cache.insert(0, 4, &vec![0xaa; expert_size]);
        assert_eq!(cache.map.len(), 2);
        let free_before = cache.free_slots.len();
        let _view = cache.try_external_view(0, 4).expect("external view");
        cache.insert(0, 5, &vec![0xbb; expert_size]);
        assert_eq!(cache.free_slots.len(), free_before);
        assert!(!cache.try_copy_into(0, 5, &mut buf));
    }

    #[test]
    fn expert_cache_set_budget_bytes_evicts_and_reuses_slots() {
        let expert_size = PAGE;
        let mut cache =
            ExpertCache::new(expert_size, expert_size * 4, ExpertCachePolicy::Lru, false).unwrap();
        for e in 0..4 {
            cache.insert(0, e, &vec![e as u8 + 1; expert_size]);
        }
        assert_eq!(cache.map.len(), 4);
        // Shrink to 2 slots — oldest two (0, 1) must be actively evicted.
        cache.set_budget_bytes(expert_size * 2);
        assert_eq!(cache.map.len(), 2);
        assert_eq!(cache.max_active_slots, 2);
        let mut buf = vec![0u8; expert_size];
        assert!(!cache.try_copy_into(0, 0, &mut buf));
        assert!(!cache.try_copy_into(0, 1, &mut buf));
        assert!(cache.try_copy_into(0, 2, &mut buf));
        assert!(cache.try_copy_into(0, 3, &mut buf));
        // Growing back should reuse evicted slots cleanly.
        cache.set_budget_bytes(expert_size * 4);
        cache.insert(0, 9, &vec![99u8; expert_size]);
        assert!(cache.try_copy_into(0, 9, &mut buf));
        assert_eq!(buf[0], 99);
    }

    #[test]
    fn expert_cache_zero_copy_external_view_reads_arena_directly() {
        let expert_size = PAGE;
        let mut cache =
            ExpertCache::new(expert_size, expert_size * 2, ExpertCachePolicy::Lru, false).unwrap();
        let payload = vec![0x42u8; expert_size];
        cache.insert(1, 3, &payload);
        let view = cache
            .try_external_view(1, 3)
            .expect("page-aligned slot view");
        let arr = view.external(Dtype::Uint32, 4);
        arr.eval();
        assert_eq!(arr.nbytes(), expert_size);
        let words = arr.as_slice::<u32>();
        assert_eq!(words[0], 0x4242_4242);
        assert_eq!(words[words.len() - 1], 0x4242_4242);
    }

    #[test]
    fn open_gguf_streams_routed_experts_through_offloaded_experts() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("moe.gguf");
        let (n, h, m) = (2usize, 8usize, 4usize);
        let mut b = pmetal_gguf::GgufBuilder::with_model("qwen3moe", "tiny-gguf-offload");
        b.add_f32_tensor(
            "blk.0.ffn_gate_exps.weight",
            vec![n as u64, m as u64, h as u64],
            vec![0.5; n * m * h],
        );
        b.add_f32_tensor(
            "blk.0.ffn_up_exps.weight",
            vec![n as u64, m as u64, h as u64],
            vec![0.25; n * m * h],
        );
        b.add_f32_tensor(
            "blk.0.ffn_down_exps.weight",
            vec![n as u64, h as u64, m as u64],
            vec![0.125; n * h * m],
        );
        b.write_file(&path).unwrap();

        let offloaded = OffloadedExperts::open_with_options(
            &path,
            ExpertOffloadOptions {
                prefetch: ExpertPrefetchMode::Off,
                ..ExpertOffloadOptions::default()
            },
        )
        .unwrap();
        assert!(offloaded.gguf_source().is_some());
        assert_eq!(offloaded.layout().num_experts, n);
        assert_eq!(offloaded.layout().moe_layer_indices, vec![0]);

        let x = Array::from_slice(&vec![1.0f32; h], &[1, h as i32]);
        let inds = Array::from_slice(&[1u32], &[1, 1]);
        let weights = Array::from_slice(&[1.0f32], &[1, 1]);
        let (out, timings) = offloaded.routed(0, &x, &inds, &weights).unwrap();
        out.eval();
        assert_eq!(out.shape(), &[1, h as i32]);
        assert_eq!(timings.experts_read, 1);
        assert_eq!(offloaded.stats().experts, 1);
    }

    #[test]
    fn expert_cache_pinning_survives_cold_thrashing_and_caps_at_25_pct() {
        let mut cache =
            ExpertCache::new(4, 4 * 4, ExpertCachePolicy::Lru, false).expect("4-slot cache");
        // 4 slots -> cap is 4 / 4 = 1 pinned slot.
        cache.insert(0, 1, &[1u8; 4]);
        cache.insert(0, 2, &[2u8; 4]);
        cache.insert(0, 3, &[3u8; 4]);
        cache.insert(0, 4, &[4u8; 4]);
        cache.set_pinned(&[(0, 1), (0, 2)]);
        assert!(cache.is_pinned(&(0, 1)));
        assert!(!cache.is_pinned(&(0, 2)));

        // Thrash cache with cold experts; pinned (0, 1) must stay resident.
        for e in 10..20 {
            cache.insert(1, e, &[e as u8; 4]);
        }
        assert!(
            cache.contains(0, 1),
            "pinned expert should survive LRU thrashing"
        );
        assert!(!cache.contains(0, 2), "unpinned expert should be evicted");
    }
}
