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
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use pmetal_runtime::QuantizedMode;
use pmetal_runtime::compat::ops::slice_axis;
use pmetal_runtime::compat::{Array, Dtype, Exception, nn, ops};
use pmetal_runtime::native_moe::{GateUp, switch_glu, switch_glu_gated_input, switch_mlp};
use pmetal_runtime::native_weight::{LayerWeight, QuantParams};

use crate::expert_io::ExpertOffloadContext;
use crate::expert_layout::{ExpertComponent, ExpertPackKind, ExpertPackLayout};

/// Apple Silicon's page size: slabs are aligned to it and a whole number of
/// pages long, which is what lets MLX wrap them without a copy.
const PAGE: usize = 16384;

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
        Self {
            slab_bytes,
            cache_bytes,
            policy,
            pin_memory,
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
}

impl ExpertReadStats {
    /// Read throughput in bytes per second, if anything was read.
    pub fn bytes_per_second(&self) -> Option<f64> {
        (self.read_us > 0).then(|| self.bytes as f64 / (self.read_us as f64 / 1e6))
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
        const KEEP: usize = 4;
        if free.len() > KEEP {
            free.sort_by_key(|s| std::cmp::Reverse(s.capacity));
            for raw in free.split_off(KEEP) {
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

struct CacheNode {
    key: (usize, usize),
    prev: Option<usize>,
    next: Option<usize>,
    freq: u32,
}

const MAX_LFU_FREQ: u32 = 1024;

/// Page-aligned contiguous arena for cached experts, optionally `mlock`-pinned.
struct RawArena {
    ptr: NonNull<u8>,
    capacity: usize,
    pinned_bytes: usize,
}

// SAFETY: `RawArena` owns a disjoint heap allocation guarded by the cache `Mutex`.
#[allow(unsafe_code)]
unsafe impl Send for RawArena {}

impl RawArena {
    fn allocate(bytes: usize, pin_memory: bool) -> Option<Self> {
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
        })
    }

    fn slot_slice(&self, idx: usize, expert_size: usize) -> &[u8] {
        let off = idx * expert_size;
        debug_assert!(off + expert_size <= self.capacity);
        // SAFETY: `off + expert_size <= self.capacity` and `self.ptr` stays valid until `Drop`.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(self.ptr.as_ptr().add(off), expert_size)
        }
    }

    fn slot_slice_mut(&mut self, idx: usize, expert_size: usize) -> &mut [u8] {
        let off = idx * expert_size;
        debug_assert!(off + expert_size <= self.capacity);
        // SAFETY: `off + expert_size <= self.capacity` and `&mut self` guarantees exclusivity.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(off), expert_size)
        }
    }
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

/// Contiguous-arena O(1) cache of hot packed expert records supporting LRU and bounded LFU.
struct ExpertCache {
    expert_size: usize,
    capacity_slots: usize,
    policy: ExpertCachePolicy,
    arena: RawArena,
    nodes: Vec<CacheNode>,
    map: HashMap<(usize, usize), usize>,
    // LRU pointers
    head: Option<usize>,
    tail: Option<usize>,
    // LFU frequency buckets: freq -> (head_mru, tail_lru)
    freq_lists: HashMap<u32, (usize, usize)>,
    min_freq: u32,
}

impl std::fmt::Debug for ExpertCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertCache")
            .field("policy", &self.policy)
            .field("expert_size", &self.expert_size)
            .field("capacity_slots", &self.capacity_slots)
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
        let arena = RawArena::allocate(capacity_slots * expert_size, pin_memory)?;
        Some(Self {
            expert_size,
            capacity_slots,
            policy,
            arena,
            nodes: Vec::with_capacity(capacity_slots.min(1024)),
            map: HashMap::with_capacity(capacity_slots.min(1024)),
            head: None,
            tail: None,
            freq_lists: HashMap::new(),
            min_freq: 1,
        })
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
        if self.nodes.len() < self.capacity_slots {
            let idx = self.nodes.len();
            self.arena
                .slot_slice_mut(idx, self.expert_size)
                .copy_from_slice(src);
            self.nodes.push(CacheNode {
                key,
                prev: None,
                next: None,
                freq: 1,
            });
            match self.policy {
                ExpertCachePolicy::Lru => self.attach_head_lru(idx),
                ExpertCachePolicy::Lfu => {
                    self.attach_head_to_bucket(idx, 1);
                    self.min_freq = 1;
                }
            }
            self.map.insert(key, idx);
        } else {
            let victim = match self.policy {
                ExpertCachePolicy::Lru => self.tail,
                ExpertCachePolicy::Lfu => {
                    let v = self.freq_lists.get(&self.min_freq).map(|&(_, tail)| tail);
                    if let Some(idx) = v {
                        let f = self.nodes[idx].freq;
                        self.detach_from_bucket(idx, f);
                    }
                    v
                }
            };
            let Some(idx) = victim else {
                return;
            };
            let old_key = self.nodes[idx].key;
            self.map.remove(&old_key);
            self.nodes[idx].key = key;
            self.nodes[idx].freq = 1;
            self.arena
                .slot_slice_mut(idx, self.expert_size)
                .copy_from_slice(src);
            match self.policy {
                ExpertCachePolicy::Lru => {
                    if self.head != Some(idx) {
                        self.detach_lru(idx);
                        self.attach_head_lru(idx);
                    }
                }
                ExpertCachePolicy::Lfu => {
                    self.attach_head_to_bucket(idx, 1);
                    self.min_freq = 1;
                }
            }
            self.map.insert(key, idx);
        }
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

/// The routed experts of every sparse layer, read from their packed files as
/// each layer routes (optionally backed by an in-memory LRU/LFU cache).
#[derive(Debug)]
pub struct OffloadedExperts {
    ctx: ExpertOffloadContext,
    slabs: Arc<SlabPool>,
    /// Most expert bytes one slab holds; see [`DEFAULT_SLAB_BYTES`].
    slab_bytes: usize,
    params: QuantParams,
    counters: ReadCounters,
    cache: Option<Mutex<ExpertCache>>,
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

    /// Open the packed experts in `dir` with explicit slab and LRU cache budgets.
    pub fn open_with_options(dir: &Path, options: ExpertOffloadOptions) -> std::io::Result<Self> {
        let ctx = ExpertOffloadContext::new(dir)?;
        let layout = &ctx.layout;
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
        let cache = ExpertCache::new(
            layout.expert_size,
            options.cache_bytes,
            options.policy,
            options.pin_memory,
        )
        .map(Mutex::new);
        Ok(Self {
            ctx,
            slabs: Arc::new(SlabPool::default()),
            slab_bytes: options.slab_bytes,
            params,
            counters: ReadCounters::default(),
            cache,
        })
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
    }

    /// The layout of the packed files.
    pub fn layout(&self) -> &ExpertPackLayout {
        &self.ctx.layout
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
        if self.ctx.layout.kind != expected_kind {
            return Err(Exception::custom(format!(
                "packed experts in {} have kind {:?}, model expects {:?}",
                dir.display(),
                self.ctx.layout.kind,
                expected_kind
            )));
        }
        if !self.ctx.layout.moe_layer_indices.contains(&layer_idx) {
            return Err(Exception::custom(format!(
                "layer {layer_idx} is a sparse layer, but packed experts in {} have none for it",
                dir.display()
            )));
        }
        if self.ctx.layout.num_experts != expected_experts {
            return Err(Exception::custom(format!(
                "packed experts in {} hold {} experts per layer, model has {}",
                dir.display(),
                self.ctx.layout.num_experts,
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
        if self.ctx.layout.kind != ExpertPackKind::Gated {
            return Err(Exception::custom(
                "routed_with requires a gated 3-projection expert pack (kind = Gated)",
            ));
        }
        self.run_windows(
            layer_idx,
            x_flat,
            inds,
            weights,
            |slab, n, x_w, slots, w_w| {
                let (gate, up, down) = self.views(slab, n);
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
        if self.ctx.layout.kind != ExpertPackKind::Gated {
            return Err(Exception::custom(
                "routed_gated_input_with requires a gated 3-projection expert pack (kind = Gated)",
            ));
        }
        self.run_windows(
            layer_idx,
            x_flat,
            inds,
            weights,
            |slab, n, x_w, slots, w_w| {
                let (gate, up, down) = self.views(slab, n);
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
        if self.ctx.layout.kind != ExpertPackKind::Plain {
            return Err(Exception::custom(
                "routed_plain_with requires a plain 2-projection expert pack (kind = Plain); repack with updated pmetal pack-experts",
            ));
        }
        self.run_windows(
            layer_idx,
            x_flat,
            inds,
            weights,
            |slab, n, x_w, slots, w_w| {
                let (fc1, fc2) = self.views_plain(slab, n);
                switch_mlp(x_w, &fc1, &fc2, slots, w_w, &activate)
            },
        )
    }

    fn run_windows(
        &self,
        layer_idx: usize,
        x_flat: &Array,
        inds: &Array,
        weights: &Array,
        mut eval_window: impl FnMut(&Arc<Slab>, usize, &Array, &Array, &Array) -> Array,
    ) -> Result<(Array, OffloadTimings), Exception> {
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

        let expert_size = self.ctx.layout.expert_size;
        let max_slots = (self.slab_bytes / expert_size).max(top_k);
        let mut timings = OffloadTimings::default();
        let mut outputs = Vec::new();
        for (start, end) in token_windows(&chosen, top_k, max_slots) {
            let window = &chosen[start * top_k..end * top_k];
            let (experts, slot_of) = unique_in_order(window);

            let slab = Arc::new(self.slabs.acquire(experts.len() * expert_size)?);
            let read_start = Instant::now();
            let (hits, misses_len) = if let Some(cache_lock) = &self.cache {
                let mut misses: Vec<(usize, usize)> = Vec::new();
                let mut hit_count = 0usize;
                {
                    let mut cache = cache_lock.lock().unwrap_or_else(|e| e.into_inner());
                    for (slot, &expert) in experts.iter().enumerate() {
                        // SAFETY: `slab` holds `experts.len() * expert_size` bytes and is unaliased.
                        #[allow(unsafe_code)]
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                slab.ptr.as_ptr().add(slot * expert_size),
                                expert_size,
                            )
                        };
                        if cache.try_copy_into(layer_idx, expert as usize, dst) {
                            hit_count += 1;
                        } else {
                            misses.push((slot, expert as usize));
                        }
                    }
                }
                if !misses.is_empty() {
                    // SAFETY: `slab` holds `experts.len() * expert_size` bytes, every miss slot is
                    // distinct and within bounds, and nothing else reads `slab` yet.
                    #[allow(unsafe_code)]
                    unsafe {
                        self.ctx
                            .read_experts_into_slots(layer_idx, &misses, slab.ptr.as_ptr())
                    }
                    .map_err(|e| {
                        Exception::custom(format!("expert pread layer {layer_idx}: {e}"))
                    })?;

                    let mut cache = cache_lock.lock().unwrap_or_else(|e| e.into_inner());
                    let insert_cap = cache.capacity_slots.min(misses.len());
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
                (hit_count, misses.len())
            } else {
                let experts_usize: Vec<usize> = experts.iter().map(|&e| e as usize).collect();
                // SAFETY: the slab holds `experts.len() * expert_size` bytes, and
                // nothing else has it until the arrays below are built.
                #[allow(unsafe_code)]
                unsafe {
                    self.ctx
                        .read_experts_into(layer_idx, &experts_usize, slab.ptr.as_ptr())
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
                .fetch_add((misses_len * expert_size) as u64, Ordering::Relaxed);
            self.counters.read_us.fetch_add(read_us, Ordering::Relaxed);
            self.counters
                .cache_hits
                .fetch_add(hits as u64, Ordering::Relaxed);
            self.counters
                .cache_misses
                .fetch_add(misses_len as u64, Ordering::Relaxed);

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
            outputs.push(eval_window(&slab, experts.len(), &x_w, &slots, &w_w));
        }
        let routed = match outputs.len() {
            1 => outputs.remove(0),
            _ => ops::concatenate_axis(&outputs.iter().collect::<Vec<_>>(), 0),
        };
        Ok((routed, timings))
    }

    fn projection_view(
        &self,
        slab: &Arc<Slab>,
        slots: usize,
        components: [&ExpertComponent; 3],
        rows: i32,
        cols: i32,
    ) -> LayerWeight {
        let [w, sc, b] = components;
        let layout = &self.ctx.layout;
        let stride = layout.expert_size;
        let pack = layout.bits.pack_factor() as i32;
        let group = layout.group_size as i32;
        let s = slots as i32;
        let words = external(slab, Dtype::Uint32, 4);
        let halves = external(slab, Dtype::Bfloat16, 2);
        let part = |source: &Array, unit: usize, c: &ExpertComponent, r: i32, c_dim: i32| {
            let per_record = (stride / unit) as i32;
            let records = source
                .slice(&[0], &[s * per_record])
                .reshape(&[s, per_record]);
            let from = (c.offset / unit) as i32;
            let to = ((c.offset + c.size) / unit) as i32;
            slice_axis(&records, 1, from, to).reshape(&[s, r, c_dim])
        };
        LayerWeight::Quantized {
            weight: part(&words, 4, w, rows, cols / pack),
            scales: part(&halves, 2, sc, rows, cols / group),
            biases: Some(part(&halves, 2, b, rows, cols / group)),
            tensor_scale: None,
            params: self.params,
        }
    }

    /// The gate, up and down projections of the `slots` experts in `slab`, as
    /// stacked quantized weights `[slots, out, in / pack]`: views of the slab's
    /// bytes, no copy.
    fn views(&self, slab: &Arc<Slab>, slots: usize) -> (LayerWeight, LayerWeight, LayerWeight) {
        let layout = &self.ctx.layout;
        let record = &layout.record;
        let (hidden, inter) = (layout.hidden_dim as i32, layout.intermediate_dim as i32);
        (
            self.projection_view(
                slab,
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
                slab,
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
    fn views_plain(&self, slab: &Arc<Slab>, slots: usize) -> (LayerWeight, LayerWeight) {
        let layout = &self.ctx.layout;
        let record = &layout.record;
        let (hidden, inter) = (layout.hidden_dim as i32, layout.intermediate_dim as i32);
        (
            self.projection_view(
                slab,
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
}
