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
//! route (GPU) ──► hit/miss split ──┬──► submit missing preads (NVMe pool, async)
//!                                  └──► shared_expert + resident hits (GPU, async_eval)
//!                                          └──► wait misses ──► combine in exact k order
//! ```
//!
//! Hot experts live in a bounded host-RAM cache (`ExpertCache`) using a
//! 2-segment intrusive SLRU (probationary + protected) with 16-sample TinyLFU
//! eviction, periodic `65_536`-op right-shift decay, prefill frequency seeding,
//! 4× MTP frequency weighting, active-layer pinning, optional per-size-class
//! slabs, and macOS `host_statistics64`-driven initial dynamic budget sizing.
//! Random-access decode FDs disable read-ahead (`F_RDAHEAD=0`) while leaving
//! `F_NOCACHE=0` so clean reclaimable UBC pages act as a free L2 victim cache
//! (see [`crate::expert_io`]).
//!
//! Both slabs and page-aligned cache arena slots are wrapped directly without
//! CPU copies via [`Array::from_external`] (`ArenaSlotView` / `MultiArenaSlotView`).
//! Each backing `Arc` keeps its allocation live until every Metal array over it
//! has finished executing, while deferred miss inserts wait in a bounded queue
//! until exclusive arena ownership returns.

use std::alloc::{Layout, dealloc};
use std::collections::{HashMap, VecDeque};
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use pmetal_metal::memory_lock::{LockedStatus, PinnedPageRange};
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

/// Environment variable that selects the expert cache eviction policy
/// (`slru`, `lfu`, `lru`, or `expected_reuse`).
pub const EXPERT_CACHE_POLICY_ENV_VAR: &str = "PMETAL_EXPERT_CACHE_POLICY";

/// Decay interval (in cache access ops) for TinyLFU right-shift frequency aging.
pub(crate) const LFU_DECAY_INTERVAL: u64 = 65_536;
/// Number of probationary/protected tail candidates inspected by TinyLFU eviction.
pub(crate) const LFU_SAMPLE_WINDOW: usize = 16;
/// Bound on deferred inserts queued while zero-copy `Array::from_external` views are live.
const PENDING_INSERT_CAP: usize = 64;
/// Default reserve headroom for large unified-memory Macs (`>= 48 GiB`).
const DEFAULT_HOST_RESERVE_BYTES: u64 = 20 << 30;
/// Threshold where SLRU expands its probationary floor to `min(7.5 GiB, budget / 3)`.
const SLRU_LARGE_BUDGET_BYTES: usize = 30 << 30;
const SLRU_LARGE_PROB_FLOOR_BYTES: usize = 7_500_000_000;

/// Compute the SLRU protected-segment target byte budget.
///
/// Uses a 75% protected / 25% probationary split below 30 GiB, and expands the
/// probationary floor to `max(25%, min(7.5 GiB, budget / 3))` at `>= 30 GiB`
/// (preserving a scan-resistant probationary reserve).
pub(crate) fn slru_protected_target_bytes(budget_bytes: usize) -> usize {
    if budget_bytes >= SLRU_LARGE_BUDGET_BYTES {
        let prob_floor = (budget_bytes / 4).max(SLRU_LARGE_PROB_FLOOR_BYTES.min(budget_bytes / 3));
        budget_bytes.saturating_sub(prob_floor)
    } else {
        budget_bytes - budget_bytes / 4
    }
}

/// Query live reclaimable memory bytes on macOS via Mach `host_statistics64(HOST_VM_INFO64)`.
///
/// Combines `free + inactive + purgeable` pages, capped by `total - (wire +
/// (internal - purgeable) + compressor)` and `os_proc_available_memory()` (when
/// non-zero), so sizing responds to real memory pressure from other apps.
/// Falls back to half of reported physical RAM on non-macOS platforms.
pub fn available_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        #[allow(unsafe_code)]
        unsafe extern "C" {
            fn mach_host_self() -> u32;
            fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
            fn host_statistics64(
                host: u32,
                flavor: i32,
                host_info_out: *mut u32,
                host_info_out_cnt: *mut u32,
            ) -> i32;
            fn os_proc_available_memory() -> usize;
        }
        const HOST_VM_INFO64: i32 = 4;
        const HOST_VM_INFO64_COUNT: u32 = 104;
        // `vm_statistics64` u32 indices from Darwin `<mach/vm_statistics.h>`:
        // free=0, inactive=2, wire=3, purgeable=22, compressor=32, internal=35.
        let mut info = [0u32; HOST_VM_INFO64_COUNT as usize];
        let mut count = HOST_VM_INFO64_COUNT;
        let mut page_size: usize = 0;
        // SAFETY: `info` and `page_size` are valid stack outputs sized for HOST_VM_INFO64.
        #[allow(unsafe_code)]
        let (kr_ps, kr_vm) = unsafe {
            let host = mach_host_self();
            (
                host_page_size(host, &mut page_size),
                host_statistics64(host, HOST_VM_INFO64, info.as_mut_ptr(), &mut count),
            )
        };
        if kr_ps == 0 && kr_vm == 0 && page_size > 0 && count >= 36 {
            let ps = page_size as u64;
            let free = u64::from(info[0]);
            let inactive = u64::from(info[2]);
            let wire = u64::from(info[3]);
            let purgeable = u64::from(info[22]);
            let compressor = u64::from(info[32]);
            let internal = u64::from(info[35]);
            let reclaimable = free
                .saturating_add(inactive)
                .saturating_add(purgeable)
                .saturating_mul(ps);
            let total = pmetal_runtime::memory::get_system_memory().unwrap_or(0);
            let non_reclaimable = wire
                .saturating_add(internal.saturating_sub(purgeable))
                .saturating_add(compressor)
                .saturating_mul(ps);
            let avail = if total > 0 {
                reclaimable.min(total.saturating_sub(non_reclaimable))
            } else {
                reclaimable
            };
            // SAFETY: `os_proc_available_memory` takes no arguments and returns remaining budget.
            #[allow(unsafe_code)]
            let jetsam = unsafe { os_proc_available_memory() } as u64;
            return if jetsam > 0 { avail.min(jetsam) } else { avail };
        }
        // SAFETY: `os_proc_available_memory` takes no arguments.
        #[allow(unsafe_code)]
        let avail = unsafe { os_proc_available_memory() } as u64;
        if avail > 0 {
            return avail;
        }
    }
    pmetal_runtime::memory::get_system_memory()
        .map(|total| total / 2)
        .unwrap_or(0)
}

/// Pure budget calculation helper for [`recommended_expert_budget_bytes`].
fn recommended_expert_budget_from_avail(
    avail_bytes: u64,
    total_ram_bytes: u64,
    total_expert_bytes: u64,
    reserve_bytes: u64,
) -> u64 {
    if total_expert_bytes == 0 || avail_bytes == 0 {
        return 0;
    }
    let effective_reserve = if reserve_bytes > 0 {
        reserve_bytes
    } else if total_ram_bytes >= (48 << 30) {
        DEFAULT_HOST_RESERVE_BYTES
    } else {
        total_ram_bytes / 3
    };
    let raw = avail_bytes
        .saturating_sub(effective_reserve)
        .min(total_expert_bytes);
    raw & !((PAGE as u64) - 1)
}

/// Compute a 0-swap initial MoE expert cache budget from live `host_statistics64`
/// reclaimable memory minus `reserve_bytes` (defaults to `>= 20 GiB` on `>= 48 GiB`
/// machines and `total_ram / 3` on smaller systems when `reserve_bytes == 0`).
pub fn recommended_expert_budget_bytes(total_expert_bytes: u64, reserve_bytes: u64) -> u64 {
    let avail = available_memory_bytes();
    let total = pmetal_runtime::memory::get_system_memory().unwrap_or(0);
    recommended_expert_budget_from_avail(avail, total, total_expert_bytes, reserve_bytes)
}

/// Live macOS Mach physical memory, compressor, and swap pressure snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachMemorySnapshot {
    /// Current process physical footprint (`ri_phys_footprint` / `task_vm_info`).
    pub phys_footprint_bytes: u64,
    /// Lifetime peak process physical footprint.
    pub lifetime_max_phys_footprint_bytes: u64,
    /// Reclaimable host bytes (`free + inactive + purgeable`, bounded by Jetsam).
    pub reclaimable_bytes: u64,
    /// Host memory currently compressed by the macOS VM compressor.
    pub compressor_bytes: u64,
    /// System swap currently used (`vm.swapusage.xsu_used` on macOS, `0` otherwise).
    pub swap_used_bytes: u64,
}

/// Query current system swap bytes via macOS `sysctlbyname("vm.swapusage")`.
pub fn current_swap_used_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut usage = libc::xsw_usage {
            xsu_total: 0,
            xsu_avail: 0,
            xsu_used: 0,
            xsu_pagesize: 0,
            xsu_encrypted: 0,
        };
        let mut len = size_of::<libc::xsw_usage>();
        let name = c"vm.swapusage";
        // SAFETY: `name` is a valid NUL-terminated static CStr, `usage` is a
        // stack-allocated `xsw_usage` whose exact size is passed in `len`.
        #[allow(unsafe_code)]
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&raw mut usage).cast(),
                &raw mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len == size_of::<libc::xsw_usage>() {
            return usage.xsu_used;
        }
    }
    0
}

/// Query live Mach physical footprint, host VM reclaimable/compressor bytes,
/// and system swap usage for `0 B` swap enforcement.
pub fn query_mach_memory_snapshot() -> MachMemorySnapshot {
    let (phys_footprint_bytes, lifetime_max_phys_footprint_bytes) =
        pmetal_runtime::memory::get_process_footprint();
    let reclaimable_bytes = available_memory_bytes();
    let swap_used_bytes = current_swap_used_bytes();
    #[cfg(target_os = "macos")]
    let compressor_bytes = {
        #[allow(unsafe_code)]
        unsafe extern "C" {
            fn mach_host_self() -> u32;
            fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
            fn host_statistics64(
                host: u32,
                flavor: i32,
                host_info_out: *mut u32,
                host_info_out_cnt: *mut u32,
            ) -> i32;
        }
        const HOST_VM_INFO64: i32 = 4;
        const HOST_VM_INFO64_COUNT: u32 = 104;
        let mut info = [0u32; HOST_VM_INFO64_COUNT as usize];
        let mut count = HOST_VM_INFO64_COUNT;
        let mut page_size: usize = 0;
        // SAFETY: stack-allocated buffers matching `HOST_VM_INFO64`.
        #[allow(unsafe_code)]
        let (kr_ps, kr_vm) = unsafe {
            let host = mach_host_self();
            (
                host_page_size(host, &mut page_size),
                host_statistics64(host, HOST_VM_INFO64, info.as_mut_ptr(), &mut count),
            )
        };
        if kr_ps == 0 && kr_vm == 0 && page_size > 0 && count >= 36 {
            u64::from(info[32]).saturating_mul(page_size as u64)
        } else {
            0
        }
    };
    #[cfg(not(target_os = "macos"))]
    let compressor_bytes = 0u64;

    MachMemorySnapshot {
        phys_footprint_bytes,
        lifetime_max_phys_footprint_bytes,
        reclaimable_bytes,
        compressor_bytes,
        swap_used_bytes,
    }
}

/// Environment variable that enables `mlock` memory pinning for the expert cache (`1` / `true`).
pub const EXPERT_CACHE_PIN_ENV_VAR: &str = "PMETAL_EXPERT_CACHE_PIN";

/// Environment variable that sets a hard Mach `phys_footprint` RAM cap in MiB (`0 B` swap guard).
pub const EXPERT_RAM_CAP_MB_ENV_VAR: &str = "PMETAL_EXPERT_RAM_CAP_MB";

/// Environment variable that enables request-scoped `mlock` for active routed experts (`1` / `true`).
pub const EXPERT_REQUEST_MLOCK_ENV_VAR: &str = "PMETAL_EXPERT_REQUEST_MLOCK";

/// Environment variable that enforces deterministic synchronous expert reads (`1` / `true`),
/// disabling async background prefetch (serial vs pipelined toggle).
pub const EXPERT_SYNC_ENV_VAR: &str = "PMETAL_EXPERT_SYNC";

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
    /// Bounded Least Frequently Used eviction with recency tie-breaking.
    Lfu,
    /// Two-segment intrusive SLRU (probationary/protected) with 16-sample TinyLFU
    /// eviction, `65_536`-op right-shift decay, prefill seeding, and 4× MTP boost (default).
    #[default]
    Slru,
    /// Exponentially decayed expected-reuse eviction halving every 16 decode steps.
    ExpectedReuse,
}

impl std::fmt::Display for ExpertCachePolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Lru => "lru",
            Self::Lfu => "lfu",
            Self::Slru => "slru",
            Self::ExpectedReuse => "expected_reuse",
        })
    }
}

impl std::str::FromStr for ExpertCachePolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "slru" => Ok(Self::Slru),
            "lfu" => Ok(Self::Lfu),
            "lru" => Ok(Self::Lru),
            "expected_reuse" | "expected-reuse" => Ok(Self::ExpectedReuse),
            other => Err(format!(
                "unknown expert cache policy '{other}': expected 'slru', 'lfu', 'lru', or 'expected_reuse'"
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
    /// Eviction policy for the in-memory expert cache (`slru` by default).
    pub policy: ExpertCachePolicy,
    /// Pin the expert cache arena in physical RAM via `mlock` to prevent macOS swap eviction.
    pub pin_memory: bool,
    /// Background async SSD expert prefetch policy (`auto`, `on`, or `off`).
    pub prefetch: ExpertPrefetchMode,
    /// Enable dynamic memory-pressure budget tracking via [`AdaptiveExpertCacheController`].
    pub adaptive_cache: bool,
    /// Optional hard Mach `phys_footprint` ceiling in bytes (`0 B` swap guard).
    pub hard_ram_cap_bytes: Option<u64>,
    /// Pin only active routed experts for the duration of each layer/request via RAII `mlock`
    /// (request-scoped pinning; unlocks immediately on drop).
    pub request_scoped_mlock: bool,
    /// Deterministic synchronous toggle: disables async background prefetch
    /// and executes passive synchronous reads in strict deterministic order.
    pub deterministic_sync: bool,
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
        let hard_ram_cap_bytes = std::env::var(EXPERT_RAM_CAP_MB_ENV_VAR)
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|&mb| mb > 0)
            .map(|mb| mb.saturating_mul(1024 * 1024));
        let request_scoped_mlock = std::env::var(EXPERT_REQUEST_MLOCK_ENV_VAR)
            .ok()
            .is_some_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
            });
        let deterministic_sync = std::env::var(EXPERT_SYNC_ENV_VAR).ok().is_some_and(|v| {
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
            hard_ram_cap_bytes,
            request_scoped_mlock,
            deterministic_sync,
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
    /// Ghost-LFU hits when an evicted expert returned to the cache.
    pub ghost_hits: u64,
    /// Returning ghost-hot experts promoted directly into the SLRU protected segment.
    pub ghost_promotions: u64,
    /// Cache budget shrinks triggered by Mach `phys_footprint` cap or `0 B` swap guard.
    pub swap_guard_shrinks: u64,
    /// Number of request-scoped `mlock` acquisitions performed for active routed experts.
    pub request_mlock_acquires: u64,
    /// Cumulative page-aligned bytes temporarily pinned via request-scoped `mlock`.
    pub request_mlock_bytes: u64,
    /// Whether deterministic synchronous mode is active (async prefetch disabled).
    pub deterministic_sync: bool,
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
    swap_guard_shrinks: AtomicU64,
    request_mlock_acquires: AtomicU64,
    request_mlock_bytes: AtomicU64,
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
    /// SLRU segment (`0` = probationary, `1` = protected).
    segment: u8,
    /// Exact element payload size in bytes (used for SLRU byte accounting and size classes).
    elem_bytes: usize,
    /// Chunk and slot coordinates inside [`SizeClassPool`] when multi-class mode is enabled.
    class_chunk: usize,
    class_slot: usize,
}

const MAX_LFU_FREQ: u32 = 1024;

/// A single contiguous arena chunk serving one fixed `elem_bytes` size class.
struct BucketChunk {
    arena: Arc<RawArena>,
    capacity_slots: usize,
    next_slot: usize,
    free_slots: Vec<usize>,
}

/// Bucket of chunks holding records of a single `elem_bytes` size class.
struct SizeClassBucket {
    slot_stride: usize,
    chunks: Vec<BucketChunk>,
}

/// Segregated size-class slab pool so mixed-bit backbone records and MXFP4 MTP
/// records never fragment a single shared arena stride.
struct SizeClassPool {
    pin_memory: bool,
    buckets: HashMap<usize, SizeClassBucket>,
}

impl SizeClassPool {
    #[cfg_attr(not(test), allow(dead_code))]
    fn new(pin_memory: bool) -> Self {
        Self {
            pin_memory,
            buckets: HashMap::new(),
        }
    }

    fn slot_stride_for(elem_bytes: usize) -> usize {
        if elem_bytes >= PAGE / 2 {
            elem_bytes.next_multiple_of(PAGE)
        } else {
            elem_bytes.max(1)
        }
    }

    fn chunk_capacity_for(slot_stride: usize) -> usize {
        if slot_stride >= PAGE {
            ((64 << 20) / slot_stride).clamp(1, 64)
        } else {
            16
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn allocate(&mut self, elem_bytes: usize, src: &[u8]) -> Option<(usize, usize)> {
        let slot_stride = Self::slot_stride_for(elem_bytes);
        let bucket = self
            .buckets
            .entry(elem_bytes)
            .or_insert_with(|| SizeClassBucket {
                slot_stride,
                chunks: Vec::new(),
            });
        for (chunk_idx, chunk) in bucket.chunks.iter_mut().enumerate() {
            let Some(arena) = Arc::get_mut(&mut chunk.arena) else {
                continue;
            };
            if let Some(slot_idx) = chunk.free_slots.pop() {
                arena
                    .slot_slice_mut(slot_idx, elem_bytes)
                    .copy_from_slice(src);
                return Some((chunk_idx, slot_idx));
            }
            if chunk.next_slot < chunk.capacity_slots {
                let slot_idx = chunk.next_slot;
                chunk.next_slot += 1;
                arena
                    .slot_slice_mut(slot_idx, elem_bytes)
                    .copy_from_slice(src);
                return Some((chunk_idx, slot_idx));
            }
        }
        let capacity_slots = Self::chunk_capacity_for(bucket.slot_stride);
        let alloc_bytes = capacity_slots.checked_mul(bucket.slot_stride)?;
        let mut arena = RawArena::allocate(alloc_bytes, bucket.slot_stride, self.pin_memory)?;
        arena.slot_slice_mut(0, elem_bytes).copy_from_slice(src);
        let chunk_idx = bucket.chunks.len();
        bucket.chunks.push(BucketChunk {
            arena: Arc::new(arena),
            capacity_slots,
            next_slot: 1,
            free_slots: Vec::new(),
        });
        Some((chunk_idx, 0))
    }

    fn free(&mut self, elem_bytes: usize, chunk_idx: usize, slot_idx: usize) {
        if let Some(bucket) = self.buckets.get_mut(&elem_bytes)
            && let Some(chunk) = bucket.chunks.get_mut(chunk_idx)
        {
            chunk.free_slots.push(slot_idx);
        }
    }

    fn slot_slice(&self, elem_bytes: usize, chunk_idx: usize, slot_idx: usize) -> Option<&[u8]> {
        let bucket = self.buckets.get(&elem_bytes)?;
        let chunk = bucket.chunks.get(chunk_idx)?;
        Some(chunk.arena.slot_slice(slot_idx, elem_bytes))
    }

    fn external_view(
        &self,
        elem_bytes: usize,
        chunk_idx: usize,
        slot_idx: usize,
    ) -> Option<ArenaSlotView> {
        let bucket = self.buckets.get(&elem_bytes)?;
        let chunk = bucket.chunks.get(chunk_idx)?;
        if !chunk.arena.slot_stride.is_multiple_of(PAGE) {
            return None;
        }
        Some(ArenaSlotView {
            arena: Arc::clone(&chunk.arena),
            slot_idx,
            expert_size: elem_bytes,
        })
    }

    fn pinned_bytes(&self) -> u64 {
        self.buckets
            .values()
            .flat_map(|b| b.chunks.iter())
            .map(|c| c.arena.pinned_bytes as u64)
            .sum()
    }

    #[cfg(test)]
    fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    #[cfg(test)]
    fn slot_stride(&self, elem_bytes: usize) -> Option<usize> {
        self.buckets.get(&elem_bytes).map(|b| b.slot_stride)
    }
}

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

/// Shared ownership token for one or more cached slots inside [`RawArena`],
/// wrapping page-aligned slots directly via `Array::from_external` without
/// copying through a CPU staging slab.
struct MultiArenaSlotView {
    arena: Arc<RawArena>,
    slot_indices: Vec<usize>,
    expert_size: usize,
}

impl MultiArenaSlotView {
    fn external(&self, dtype: Dtype, itemsize: usize) -> Array {
        debug_assert!(!self.slot_indices.is_empty());
        let count = self.slot_indices.len();
        let elems_per_slot = (self.expert_size / itemsize) as i32;
        if count == 1 {
            let offset = self.slot_indices[0] * self.arena.slot_stride;
            // SAFETY: `offset` is page-aligned (`slot_stride % PAGE == 0`),
            // `expert_size` bytes remain valid for the lifetime of `self.arena`,
            // and `Array::from_external` retains an `Arc<RawArena>` clone.
            #[allow(unsafe_code)]
            return unsafe {
                Array::from_external(
                    self.arena.ptr.as_ptr().add(offset),
                    &[elems_per_slot],
                    dtype,
                    Arc::clone(&self.arena),
                )
            };
        }
        let contiguous = self.arena.slot_stride == self.expert_size
            && self.slot_indices.windows(2).all(|w| w[1] == w[0] + 1);
        if contiguous {
            let offset = self.slot_indices[0] * self.arena.slot_stride;
            // SAFETY: all `count` slots are contiguous, page-aligned, and live
            // for the lifetime of the cloned `Arc<RawArena>`.
            #[allow(unsafe_code)]
            return unsafe {
                Array::from_external(
                    self.arena.ptr.as_ptr().add(offset),
                    &[(count as i32) * elems_per_slot],
                    dtype,
                    Arc::clone(&self.arena),
                )
            };
        }
        let views: Vec<Array> = self
            .slot_indices
            .iter()
            .map(|&slot_idx| {
                let offset = slot_idx * self.arena.slot_stride;
                // SAFETY: `offset` is page-aligned (`slot_stride % PAGE == 0`) and
                // `expert_size` bytes remain live via the cloned `Arc<RawArena>`.
                #[allow(unsafe_code)]
                unsafe {
                    Array::from_external(
                        self.arena.ptr.as_ptr().add(offset),
                        &[1, elems_per_slot],
                        dtype,
                        Arc::clone(&self.arena),
                    )
                }
            })
            .collect();
        let refs: Vec<&Array> = views.iter().collect();
        ops::concatenate_axis(&refs, 0).reshape(&[(count as i32) * elems_per_slot])
    }
}

/// Backing storage for expert views: either a freshly filled `Slab` or one or
/// more zero-copy page-aligned slots inside the resident `ExpertCache` arena.
#[derive(Clone, Copy)]
enum ExpertBacking<'a> {
    Slab(&'a Arc<Slab>),
    Arena(&'a ArenaSlotView),
    MultiArena(&'a MultiArenaSlotView),
}

impl<'a> ExpertBacking<'a> {
    fn clone_ref(&self) -> Self {
        *self
    }

    fn external(&self, dtype: Dtype, itemsize: usize) -> Array {
        match self {
            Self::Slab(slab) => external(slab, dtype, itemsize),
            Self::Arena(view) => view.external(dtype, itemsize),
            Self::MultiArena(view) => view.external(dtype, itemsize),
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

/// Bounded ghost-list metadata for an evicted expert (Ghost-LFU-SLRU).
///
/// Retaining a tiny fixed-cap history of recently evicted experts' frequencies
/// and protected status lets hot Zipf working sets that get temporarily displaced
/// during burst prefill immediately reclaim protected SLRU residency on return.
#[derive(Clone, Copy, Debug)]
struct GhostEntry {
    freq: u16,
    was_protected: bool,
    seq: u64,
}

/// RAII request-scoped `mlock` guard pinning active routed experts' backing
/// memory pages for the duration of one layer/request forward pass and releasing
/// them immediately via `munlock` on drop (zero-swap pinning discipline).
struct RequestExpertPinGuard {
    #[allow(dead_code)]
    pins: Vec<PinnedPageRange>,
    locked_bytes: u64,
}

impl RequestExpertPinGuard {
    fn pin_backing(backing: ExpertBacking<'_>, active_bytes: usize) -> Self {
        let mut pins = Vec::new();
        let mut locked_bytes = 0u64;
        let mut try_pin = |ptr: *const u8, len: usize| {
            if len == 0 {
                return;
            }
            // SAFETY: `backing` points to live `Arc<Slab>` / `Arc<RawArena>`
            // pages that outlive this guard within the owning forward scope.
            #[allow(unsafe_code)]
            let guard = unsafe { PinnedPageRange::lock_region(ptr, len) };
            if matches!(guard.status(), LockedStatus::Locked { .. }) {
                locked_bytes = locked_bytes.saturating_add(guard.locked_bytes() as u64);
                pins.push(guard);
            }
        };
        match backing {
            ExpertBacking::Slab(slab) => {
                try_pin(slab.ptr.as_ptr(), active_bytes.min(slab.capacity));
            }
            ExpertBacking::Arena(view) => {
                let off = view.slot_idx * view.arena.slot_stride;
                // SAFETY: `off + expert_size <= view.arena.capacity`.
                #[allow(unsafe_code)]
                let ptr = unsafe { view.arena.ptr.as_ptr().add(off) };
                try_pin(ptr, view.expert_size);
            }
            ExpertBacking::MultiArena(view) => {
                for &slot_idx in &view.slot_indices {
                    let off = slot_idx * view.arena.slot_stride;
                    // SAFETY: `off + expert_size <= view.arena.capacity`.
                    #[allow(unsafe_code)]
                    let ptr = unsafe { view.arena.ptr.as_ptr().add(off) };
                    try_pin(ptr, view.expert_size);
                }
            }
        }
        Self { pins, locked_bytes }
    }

    fn locked_bytes(&self) -> u64 {
        self.locked_bytes
    }

    #[cfg(test)]
    fn active_pin_count(&self) -> usize {
        self.pins.len()
    }
}

/// Contiguous-arena O(1) cache of hot packed expert records supporting
/// Ghost-LFU-SLRU (2-segment probationary/protected + bounded ghost history +
/// 16-sample TinyLFU eviction & protected demotion, default), LRU, and bounded
/// LFU, plus optional multi-class slab buckets for mixed-bit / MXFP4 MTP experts.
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
    // 2-segment intrusive SLRU: [0] = probationary, [1] = protected.
    slru_heads: [Option<usize>; 2],
    slru_tails: [Option<usize>; 2],
    slru_bytes: [usize; 2],
    // TinyLFU history table with periodic right-shift decay every `LFU_DECAY_INTERVAL` ops.
    freq_history: HashMap<(usize, usize), u16>,
    freq_ops: u64,
    // Bounded Ghost-LFU eviction history for fast Zipf working-set recovery.
    ghost_map: HashMap<(usize, usize), GhostEntry>,
    ghost_fifo: VecDeque<((usize, usize), u64)>,
    ghost_capacity: usize,
    ghost_seq: u64,
    ghost_hits: u64,
    ghost_promotions: u64,
    // MTP layers receive a 4× frequency boost so draft experts stay resident.
    mtp_layers: std::collections::HashSet<usize>,
    // Active layer temporarily pinned during GPU-SSD overlap.
    pinned_layer: Option<usize>,
    // Deferred inserts queued while zero-copy Metal views hold `Arc<RawArena>`.
    pending_inserts: Vec<((usize, usize), Vec<u8>)>,
    // Optional segregated size-class slab pool for mixed-bit records.
    size_classes: Option<SizeClassPool>,
    multi_class_budget_bytes: usize,
    used_bytes: usize,
    class_bytes: HashMap<usize, usize>,
    // LES 2.0 hot decode-expert pins (capped at 25% of capacity).
    pinned: std::collections::HashSet<(usize, usize)>,
    // Expected-reuse score tracker (used when `policy == ExpectedReuse`).
    expected_reuse: crate::expert_policy_expected::ExpectedReusePolicy,
}

/// RAII guard releasing [`ExpertCache::set_pinned_layer`] on drop without
/// holding the cache mutex across NVMe I/O or GPU dispatch.
struct LayerPinGuard<'a> {
    cache: &'a Mutex<ExpertCache>,
}

impl<'a> LayerPinGuard<'a> {
    fn from_pinned(cache: &'a Mutex<ExpertCache>) -> Self {
        Self { cache }
    }
}

impl Drop for LayerPinGuard<'_> {
    fn drop(&mut self) {
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_pinned_layer(None);
    }
}

impl std::fmt::Debug for ExpertCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertCache")
            .field("policy", &self.policy)
            .field("expert_size", &self.expert_size)
            .field("capacity_slots", &self.capacity_slots)
            .field("max_active_slots", &self.max_active_slots)
            .field("entries", &self.map.len())
            .field("pending_inserts", &self.pending_inserts.len())
            .field("pinned_layer", &self.pinned_layer)
            .field("multi_class", &self.size_classes.is_some())
            .field("pinned_bytes", &self.pinned_bytes())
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
            slru_heads: [None, None],
            slru_tails: [None, None],
            slru_bytes: [0, 0],
            freq_history: HashMap::new(),
            freq_ops: 0,
            ghost_map: HashMap::new(),
            ghost_fifo: VecDeque::new(),
            ghost_capacity: capacity_slots.saturating_mul(2).clamp(64, 8192),
            ghost_seq: 0,
            ghost_hits: 0,
            ghost_promotions: 0,
            mtp_layers: std::collections::HashSet::new(),
            pinned_layer: None,
            pending_inserts: Vec::new(),
            size_classes: None,
            multi_class_budget_bytes: cache_bytes,
            used_bytes: 0,
            class_bytes: HashMap::new(),
            pinned: std::collections::HashSet::new(),
            expected_reuse: crate::expert_policy_expected::ExpectedReusePolicy::new(),
        })
    }

    /// Create a multi-size-class cache backed by segregated [`SizeClassPool`]
    /// buckets so mixed-bit backbone experts and MXFP4 MTP experts share a
    /// global byte budget without cross-class stride fragmentation.
    #[cfg_attr(not(test), allow(dead_code))]
    fn new_multi_class(
        cache_bytes: usize,
        policy: ExpertCachePolicy,
        pin_memory: bool,
    ) -> Option<Self> {
        if cache_bytes == 0 {
            return None;
        }
        let dummy = RawArena::allocate(PAGE, PAGE, false)?;
        Some(Self {
            expert_size: 0,
            capacity_slots: 0,
            max_active_slots: usize::MAX,
            policy,
            arena: Arc::new(dummy),
            nodes: Vec::new(),
            free_slots: Vec::new(),
            map: HashMap::new(),
            head: None,
            tail: None,
            freq_lists: HashMap::new(),
            min_freq: 1,
            slru_heads: [None, None],
            slru_tails: [None, None],
            slru_bytes: [0, 0],
            freq_history: HashMap::new(),
            freq_ops: 0,
            ghost_map: HashMap::new(),
            ghost_fifo: VecDeque::new(),
            ghost_capacity: 4096,
            ghost_seq: 0,
            ghost_hits: 0,
            ghost_promotions: 0,
            mtp_layers: std::collections::HashSet::new(),
            pinned_layer: None,
            pending_inserts: Vec::new(),
            size_classes: Some(SizeClassPool::new(pin_memory)),
            multi_class_budget_bytes: cache_bytes,
            used_bytes: 0,
            class_bytes: HashMap::new(),
            pinned: std::collections::HashSet::new(),
            expected_reuse: crate::expert_policy_expected::ExpectedReusePolicy::new(),
        })
    }

    fn set_mtp_layers(&mut self, layers: &[usize]) {
        self.mtp_layers.clear();
        self.mtp_layers.extend(layers.iter().copied());
    }

    fn layer_freq_weight(&self, layer: usize) -> u16 {
        if self.mtp_layers.contains(&layer) {
            4
        } else {
            1
        }
    }

    fn set_pinned_layer(&mut self, layer: Option<usize>) {
        self.pinned_layer = layer;
    }

    fn is_protected_from_eviction(&self, key: &(usize, usize)) -> bool {
        self.pinned.contains(key) || self.pinned_layer == Some(key.0)
    }

    fn protected_target_bytes(&self) -> usize {
        if self.size_classes.is_some() {
            return slru_protected_target_bytes(self.multi_class_budget_bytes);
        }
        let active_budget = self.max_active_slots.saturating_mul(self.expert_size);
        let raw = slru_protected_target_bytes(active_budget);
        if self.max_active_slots >= 2 {
            raw.clamp(self.expert_size, active_budget - self.expert_size)
        } else {
            0
        }
    }

    fn decay_frequencies(&mut self) {
        for v in self.freq_history.values_mut() {
            *v >>= 1;
        }
        self.freq_history.retain(|_, v| *v > 0);
        for g in self.ghost_map.values_mut() {
            g.freq >>= 1;
        }
        self.ghost_map.retain(|_, g| g.freq > 0 || g.was_protected);
        for node in &mut self.nodes {
            node.freq >>= 1;
        }
    }

    fn record_ghost_eviction(&mut self, key: (usize, usize), freq: u32, was_protected: bool) {
        if self.ghost_capacity == 0 {
            return;
        }
        self.ghost_seq = self.ghost_seq.wrapping_add(1);
        let seq = self.ghost_seq;
        let entry = GhostEntry {
            freq: freq.min(u32::from(u16::MAX)) as u16,
            was_protected,
            seq,
        };
        self.ghost_map.insert(key, entry);
        self.ghost_fifo.push_back((key, seq));
        while self.ghost_map.len() > self.ghost_capacity {
            let Some((old_key, old_seq)) = self.ghost_fifo.pop_front() else {
                break;
            };
            if self
                .ghost_map
                .get(&old_key)
                .is_some_and(|e| e.seq == old_seq)
            {
                self.ghost_map.remove(&old_key);
            }
        }
        if self.ghost_fifo.len() > self.ghost_capacity.saturating_mul(4) {
            self.ghost_fifo
                .retain(|&(k, s)| self.ghost_map.get(&k).is_some_and(|e| e.seq == s));
        }
    }

    fn consume_ghost_on_admit(&mut self, key: (usize, usize), base_weight: u16) -> (u32, bool) {
        if let Some(ghost) = self.ghost_map.remove(&key) {
            self.ghost_hits = self.ghost_hits.saturating_add(1);
            let hist = self.freq_history.get(&key).copied().unwrap_or(0);
            let merged = hist.max(ghost.freq).saturating_add(base_weight);
            self.freq_history.insert(key, merged);
            let promote = (ghost.was_protected || merged >= 2) && self.protected_target_bytes() > 0;
            if promote {
                self.ghost_promotions = self.ghost_promotions.saturating_add(1);
            }
            (u32::from(merged), promote)
        } else {
            let freq = self.bump_freq_key(key, base_weight);
            (freq, false)
        }
    }

    fn ghost_hits(&self) -> u64 {
        self.ghost_hits
    }

    fn ghost_promotions(&self) -> u64 {
        self.ghost_promotions
    }

    fn bump_freq_key(&mut self, key: (usize, usize), delta: u16) -> u32 {
        self.freq_ops = self.freq_ops.wrapping_add(1);
        if self.freq_ops.is_multiple_of(LFU_DECAY_INTERVAL) {
            self.decay_frequencies();
        }
        let entry = self.freq_history.entry(key).or_insert(0);
        *entry = entry.saturating_add(delta);
        u32::from(*entry)
    }

    /// Seed TinyLFU frequency counts from prefill token routing so decode
    /// knows Zipf hotness starting at token 0.
    fn record_prefill_freq(&mut self, layer: usize, experts: &[usize]) {
        if experts.is_empty() {
            return;
        }
        let w = self.layer_freq_weight(layer);
        for &expert in experts {
            let key = (layer, expert);
            let next = self.bump_freq_key(key, w);
            if let Some(&idx) = self.map.get(&key) {
                match self.policy {
                    ExpertCachePolicy::Lfu => {
                        let old_freq = self.nodes[idx].freq;
                        let clamped = next.clamp(1, MAX_LFU_FREQ);
                        if clamped != old_freq {
                            self.detach_from_bucket(idx, old_freq);
                            self.nodes[idx].freq = clamped;
                            self.attach_head_to_bucket(idx, clamped);
                            if old_freq == self.min_freq && !self.freq_lists.contains_key(&old_freq)
                            {
                                self.min_freq =
                                    self.freq_lists.keys().copied().min().unwrap_or(clamped);
                            }
                        }
                    }
                    ExpertCachePolicy::Lru | ExpertCachePolicy::Slru => {
                        self.nodes[idx].freq = next;
                    }
                    ExpertCachePolicy::ExpectedReuse => {
                        self.expected_reuse
                            .record_access(layer, expert, f64::from(w));
                        self.nodes[idx].freq = next;
                    }
                }
            }
        }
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

    #[cfg(test)]
    fn pending_len(&self) -> usize {
        self.pending_inserts.len()
    }

    fn flush_pending(&mut self) {
        if self.size_classes.is_some()
            || self.pending_inserts.is_empty()
            || Arc::get_mut(&mut self.arena).is_none()
        {
            return;
        }
        let pending = std::mem::take(&mut self.pending_inserts);
        for ((layer, expert), data) in pending {
            self.insert_direct(layer, expert, &data);
        }
    }

    fn contains(&self, layer: usize, expert: usize) -> bool {
        self.map.contains_key(&(layer, expert))
    }

    fn pick_slru_candidate(&self, seg: usize, prefer_bytes: Option<usize>) -> Option<usize> {
        let mut cur = self.slru_tails[seg];
        let mut best: Option<(usize, u32)> = None;
        let mut sampled = 0usize;
        while let Some(idx) = cur {
            let node = self.nodes[idx];
            cur = node.prev;
            if self.is_protected_from_eviction(&node.key) {
                continue;
            }
            if let Some(want) = prefer_bytes
                && node.elem_bytes != want
            {
                continue;
            }
            if best.is_none_or(|(_, bf)| node.freq < bf) {
                best = Some((idx, node.freq));
            }
            sampled += 1;
            if sampled >= LFU_SAMPLE_WINDOW || node.freq == 0 {
                break;
            }
        }
        best.map(|(idx, _)| idx)
    }

    fn evict_one_for_bytes(&mut self, prefer_bytes: Option<usize>) -> Option<usize> {
        let victim = match self.policy {
            ExpertCachePolicy::Lru => {
                let mut cur = self.tail;
                let mut picked = None;
                while let Some(idx) = cur {
                    if !self.is_protected_from_eviction(&self.nodes[idx].key) {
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
                            if !self.is_protected_from_eviction(&self.nodes[idx].key) {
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
            ExpertCachePolicy::Slru => {
                let picked = self
                    .pick_slru_candidate(0, prefer_bytes)
                    .or_else(|| self.pick_slru_candidate(1, prefer_bytes))
                    .or_else(|| {
                        if prefer_bytes.is_some() {
                            self.pick_slru_candidate(0, None)
                                .or_else(|| self.pick_slru_candidate(1, None))
                        } else {
                            None
                        }
                    })
                    .or(self.slru_tails[0])
                    .or(self.slru_tails[1])?;
                let seg = usize::from(self.nodes[picked].segment);
                self.detach_slru(picked, seg);
                picked
            }
            ExpertCachePolicy::ExpectedReuse => {
                let candidates: Vec<(usize, usize)> = self
                    .map
                    .keys()
                    .copied()
                    .filter(|k| {
                        !self.is_protected_from_eviction(k)
                            && prefer_bytes.is_none_or(|want| {
                                self.map
                                    .get(k)
                                    .is_some_and(|&idx| self.nodes[idx].elem_bytes == want)
                            })
                    })
                    .collect();
                let picked_key = self
                    .expected_reuse
                    .pick_victim(candidates)
                    .or_else(|| self.map.keys().copied().next())?;
                let v = *self.map.get(&picked_key)?;
                self.detach_lru(v);
                self.expected_reuse.remove(picked_key.0, picked_key.1);
                v
            }
        };
        let old = self.nodes[victim];
        self.map.remove(&old.key);
        if self.policy == ExpertCachePolicy::Slru {
            self.record_ghost_eviction(old.key, old.freq, old.segment == 1);
        }
        if let Some(pool) = self.size_classes.as_mut() {
            pool.free(old.elem_bytes, old.class_chunk, old.class_slot);
            self.used_bytes = self.used_bytes.saturating_sub(old.elem_bytes);
            if let Some(cb) = self.class_bytes.get_mut(&old.elem_bytes) {
                *cb = cb.saturating_sub(old.elem_bytes);
                if *cb == 0 {
                    self.class_bytes.remove(&old.elem_bytes);
                }
            }
        }
        Some(victim)
    }

    fn evict_one(&mut self) -> Option<usize> {
        self.evict_one_for_bytes(None)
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
            ExpertCachePolicy::Slru => {
                let seg = usize::from(node.segment);
                if self.slru_heads[seg] == Some(from) {
                    self.slru_heads[seg] = Some(to);
                }
                if self.slru_tails[seg] == Some(from) {
                    self.slru_tails[seg] = Some(to);
                }
            }
            ExpertCachePolicy::ExpectedReuse => {
                if self.head == Some(from) {
                    self.head = Some(to);
                }
                if self.tail == Some(from) {
                    self.tail = Some(to);
                }
            }
        }
        self.nodes[to] = node;
    }

    /// Compact all live slots at `idx >= self.max_active_slots` into free slots
    /// `< self.max_active_slots` and truncate `self.nodes` when the arena is
    /// exclusively owned (no external zero-copy Metal view holds a clone).
    fn compact_below_limit(&mut self) -> bool {
        if self.size_classes.is_some() {
            return true;
        }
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
        self.flush_pending();
        if self.size_classes.is_some() {
            self.multi_class_budget_bytes = budget_bytes;
            while self.used_bytes > self.multi_class_budget_bytes {
                let Some(victim) = self.evict_one() else {
                    break;
                };
                self.free_slots.push(victim);
            }
            if self.policy == ExpertCachePolicy::Slru {
                self.demote_protected_if_over_target();
            }
            return;
        }
        let new_limit = (budget_bytes / self.expert_size).clamp(1, self.capacity_slots);
        self.max_active_slots = new_limit;
        while self.map.len() > self.max_active_slots {
            let Some(victim) = self.evict_one() else {
                break;
            };
            self.free_slots.push(victim);
        }
        if self.policy == ExpertCachePolicy::Slru {
            self.demote_protected_if_over_target();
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
            + self
                .size_classes
                .as_ref()
                .map_or(0, SizeClassPool::pinned_bytes)
    }

    fn detach_slru(&mut self, idx: usize, seg: usize) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        match prev {
            Some(p) => self.nodes[p].next = next,
            None => self.slru_heads[seg] = next,
        }
        match next {
            Some(n) => self.nodes[n].prev = prev,
            None => self.slru_tails[seg] = prev,
        }
        self.nodes[idx].prev = None;
        self.nodes[idx].next = None;
        self.slru_bytes[seg] = self.slru_bytes[seg].saturating_sub(self.nodes[idx].elem_bytes);
    }

    fn attach_head_slru(&mut self, idx: usize, seg: usize) {
        self.nodes[idx].segment = seg as u8;
        self.nodes[idx].prev = None;
        self.nodes[idx].next = self.slru_heads[seg];
        if let Some(old_head) = self.slru_heads[seg] {
            self.nodes[old_head].prev = Some(idx);
        } else {
            self.slru_tails[seg] = Some(idx);
        }
        self.slru_heads[seg] = Some(idx);
        self.slru_bytes[seg] = self.slru_bytes[seg].saturating_add(self.nodes[idx].elem_bytes);
    }

    fn pick_slru_demote_victim(&self) -> Option<usize> {
        let head = self.slru_heads[1];
        let mut cur = self.slru_tails[1];
        let mut best: Option<(usize, u32)> = None;
        let mut sampled = 0usize;
        while let Some(idx) = cur {
            let node = self.nodes[idx];
            cur = node.prev;
            if Some(idx) == head && best.is_some() {
                break;
            }
            if best.is_none_or(|(_, bf)| node.freq < bf) {
                best = Some((idx, node.freq));
            }
            sampled += 1;
            if sampled >= LFU_SAMPLE_WINDOW || node.freq <= 1 {
                break;
            }
        }
        best.map(|(idx, _)| idx).or(self.slru_tails[1])
    }

    fn demote_protected_if_over_target(&mut self) {
        let target = self.protected_target_bytes();
        while self.slru_bytes[1] > target {
            let Some(victim) = self.pick_slru_demote_victim() else {
                break;
            };
            self.detach_slru(victim, 1);
            self.attach_head_slru(victim, 0);
        }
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
            ExpertCachePolicy::Slru => {
                let key = self.nodes[idx].key;
                let w = self.layer_freq_weight(key.0);
                let next_freq = self.bump_freq_key(key, w);
                self.nodes[idx].freq = next_freq;
                let seg = usize::from(self.nodes[idx].segment);
                if seg == 0 {
                    // Promote from probationary to protected MRU.
                    self.detach_slru(idx, 0);
                    self.attach_head_slru(idx, 1);
                    self.demote_protected_if_over_target();
                } else if self.slru_heads[1] != Some(idx) {
                    self.detach_slru(idx, 1);
                    self.attach_head_slru(idx, 1);
                }
            }
            ExpertCachePolicy::ExpectedReuse => {
                let key = self.nodes[idx].key;
                let w = f64::from(self.layer_freq_weight(key.0));
                self.expected_reuse.record_access(key.0, key.1, w);
                if self.head != Some(idx) {
                    self.detach_lru(idx);
                    self.attach_head_lru(idx);
                }
            }
        }
    }

    fn try_external_view(&mut self, layer: usize, expert: usize) -> Option<ArenaSlotView> {
        self.flush_pending();
        let &idx = self.map.get(&(layer, expert))?;
        let view = if let Some(pool) = &self.size_classes {
            let node = self.nodes[idx];
            pool.external_view(node.elem_bytes, node.class_chunk, node.class_slot)?
        } else {
            if !self.arena.slot_stride.is_multiple_of(PAGE) {
                return None;
            }
            ArenaSlotView {
                arena: Arc::clone(&self.arena),
                slot_idx: idx,
                expert_size: self.expert_size,
            }
        };
        self.touch(idx);
        Some(view)
    }

    /// Wrap multiple resident single-class slots directly over `RawArena`
    /// without CPU copying. Returns `None` if any requested expert is absent,
    /// the cache is multi-class, or slots are not page-aligned.
    fn try_external_views(
        &mut self,
        layer: usize,
        experts: &[usize],
    ) -> Option<MultiArenaSlotView> {
        self.flush_pending();
        if self.size_classes.is_some()
            || experts.is_empty()
            || !self.arena.slot_stride.is_multiple_of(PAGE)
        {
            return None;
        }
        let mut slot_indices = Vec::with_capacity(experts.len());
        for &expert in experts {
            let &idx = self.map.get(&(layer, expert))?;
            slot_indices.push(idx);
        }
        for &idx in &slot_indices {
            self.touch(idx);
        }
        Some(MultiArenaSlotView {
            arena: Arc::clone(&self.arena),
            slot_indices,
            expert_size: self.expert_size,
        })
    }

    fn try_copy_into(&mut self, layer: usize, expert: usize, dst: &mut [u8]) -> bool {
        self.flush_pending();
        let Some(&idx) = self.map.get(&(layer, expert)) else {
            return false;
        };
        let node = self.nodes[idx];
        let copied = if let Some(pool) = &self.size_classes {
            if let Some(slice) = pool.slot_slice(node.elem_bytes, node.class_chunk, node.class_slot)
                && dst.len() == slice.len()
            {
                dst.copy_from_slice(slice);
                true
            } else {
                false
            }
        } else {
            dst.copy_from_slice(self.arena.slot_slice(idx, self.expert_size));
            true
        };
        if copied {
            self.touch(idx);
        }
        copied
    }

    fn insert(&mut self, layer: usize, expert: usize, src: &[u8]) {
        if self.size_classes.is_some() {
            let _ = self.insert_sized(layer, expert, src);
            return;
        }
        debug_assert_eq!(src.len(), self.expert_size);
        self.flush_pending();
        let key = (layer, expert);
        if let Some(&idx) = self.map.get(&key) {
            self.touch(idx);
            return;
        }
        // Only overwrite arena slots once no live zero-copy Metal view holds a clone;
        // queue into a bounded pending buffer so overlapped misses aren't lost.
        if Arc::get_mut(&mut self.arena).is_none() {
            let cap = self.max_active_slots.min(PENDING_INSERT_CAP);
            if self.pending_inserts.len() < cap
                && !self.pending_inserts.iter().any(|(k, _)| *k == key)
            {
                self.pending_inserts.push((key, src.to_vec()));
            }
            return;
        }
        self.insert_direct(layer, expert, src);
    }

    fn insert_direct(&mut self, layer: usize, expert: usize, src: &[u8]) {
        let key = (layer, expert);
        if let Some(&idx) = self.map.get(&key) {
            self.touch(idx);
            return;
        }
        if Arc::get_mut(&mut self.arena).is_none() {
            return;
        }
        if self.nodes.len() > self.max_active_slots {
            self.compact_below_limit();
        }
        let (init_freq, ghost_promote) = match self.policy {
            ExpertCachePolicy::Slru => {
                let w = self.layer_freq_weight(layer);
                self.consume_ghost_on_admit(key, w)
            }
            ExpertCachePolicy::ExpectedReuse => {
                self.expected_reuse.record_access(
                    layer,
                    expert,
                    f64::from(self.layer_freq_weight(layer)),
                );
                (1, false)
            }
            ExpertCachePolicy::Lru | ExpertCachePolicy::Lfu => (1, false),
        };
        let init_seg = u8::from(ghost_promote);
        let idx = if self.map.len() < self.max_active_slots {
            if let Some(idx) = self.free_slots.pop() {
                self.nodes[idx].key = key;
                self.nodes[idx].prev = None;
                self.nodes[idx].next = None;
                self.nodes[idx].freq = init_freq;
                self.nodes[idx].segment = init_seg;
                self.nodes[idx].elem_bytes = self.expert_size;
                idx
            } else if self.nodes.len() < self.max_active_slots {
                let idx = self.nodes.len();
                self.nodes.push(CacheNode {
                    key,
                    prev: None,
                    next: None,
                    freq: init_freq,
                    segment: init_seg,
                    elem_bytes: self.expert_size,
                    class_chunk: 0,
                    class_slot: 0,
                });
                idx
            } else {
                let Some(idx) = self.evict_one() else {
                    return;
                };
                self.nodes[idx].key = key;
                self.nodes[idx].freq = init_freq;
                self.nodes[idx].segment = init_seg;
                self.nodes[idx].elem_bytes = self.expert_size;
                idx
            }
        } else {
            let Some(idx) = self.evict_one() else {
                return;
            };
            self.nodes[idx].key = key;
            self.nodes[idx].freq = init_freq;
            self.nodes[idx].segment = init_seg;
            self.nodes[idx].elem_bytes = self.expert_size;
            idx
        };
        if let Some(arena) = Arc::get_mut(&mut self.arena) {
            arena
                .slot_slice_mut(idx, self.expert_size)
                .copy_from_slice(src);
        }
        match self.policy {
            ExpertCachePolicy::Lru | ExpertCachePolicy::ExpectedReuse => self.attach_head_lru(idx),
            ExpertCachePolicy::Lfu => {
                self.attach_head_to_bucket(idx, 1);
                self.min_freq = 1;
            }
            ExpertCachePolicy::Slru => {
                self.attach_head_slru(idx, usize::from(init_seg));
                if ghost_promote {
                    self.demote_protected_if_over_target();
                }
            }
        }
        self.map.insert(key, idx);
    }

    /// Insert a variable-size expert payload into its matching [`SizeClassPool`]
    /// bucket (for mixed-bit backbone + MXFP4 MTP caches).
    fn insert_sized(&mut self, layer: usize, expert: usize, src: &[u8]) -> bool {
        let elem_bytes = src.len();
        if self.size_classes.is_none()
            || elem_bytes == 0
            || elem_bytes > self.multi_class_budget_bytes
        {
            return false;
        }
        let key = (layer, expert);
        if let Some(&idx) = self.map.get(&key) {
            self.touch(idx);
            return true;
        }
        let soft_cap = (self.multi_class_budget_bytes / 2).max(elem_bytes);
        while self.used_bytes.saturating_add(elem_bytes) > self.multi_class_budget_bytes {
            let cur_class = self.class_bytes.get(&elem_bytes).copied().unwrap_or(0);
            let prefer = (cur_class >= soft_cap).then_some(elem_bytes);
            let Some(victim) = self.evict_one_for_bytes(prefer) else {
                return false;
            };
            self.free_slots.push(victim);
        }
        let Some((class_chunk, class_slot)) = self
            .size_classes
            .as_mut()
            .and_then(|pool| pool.allocate(elem_bytes, src))
        else {
            return false;
        };
        let (init_freq, ghost_promote) = match self.policy {
            ExpertCachePolicy::Slru => {
                let w = self.layer_freq_weight(layer);
                self.consume_ghost_on_admit(key, w)
            }
            ExpertCachePolicy::ExpectedReuse => {
                self.expected_reuse.record_access(
                    layer,
                    expert,
                    f64::from(self.layer_freq_weight(layer)),
                );
                (1, false)
            }
            ExpertCachePolicy::Lru | ExpertCachePolicy::Lfu => (1, false),
        };
        let init_seg = u8::from(ghost_promote);
        let idx = if let Some(idx) = self.free_slots.pop() {
            self.nodes[idx] = CacheNode {
                key,
                prev: None,
                next: None,
                freq: init_freq,
                segment: init_seg,
                elem_bytes,
                class_chunk,
                class_slot,
            };
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(CacheNode {
                key,
                prev: None,
                next: None,
                freq: init_freq,
                segment: init_seg,
                elem_bytes,
                class_chunk,
                class_slot,
            });
            idx
        };
        self.used_bytes = self.used_bytes.saturating_add(elem_bytes);
        *self.class_bytes.entry(elem_bytes).or_insert(0) += elem_bytes;
        match self.policy {
            ExpertCachePolicy::Lru | ExpertCachePolicy::ExpectedReuse => self.attach_head_lru(idx),
            ExpertCachePolicy::Lfu => {
                self.attach_head_to_bucket(idx, 1);
                self.min_freq = 1;
            }
            ExpertCachePolicy::Slru => {
                self.attach_head_slru(idx, usize::from(init_seg));
                if ghost_promote {
                    self.demote_protected_if_over_target();
                }
            }
        }
        self.map.insert(key, idx);
        true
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
    baseline_swap_used_bytes: u64,
    request_scoped_mlock: bool,
    deterministic_sync: bool,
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
            let mach_budget = recommended_expert_budget_bytes(total_expert_bytes as u64, 0);
            let auto_cap = if mach_budget > 0 {
                usize::try_from(mach_budget).unwrap_or(total_expert_bytes)
            } else {
                (hw.working_set_bytes / 16) as usize
            };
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
        let adaptive_controller = (options.adaptive_cache || options.hard_ram_cap_bytes.is_some())
            .then(|| {
                let max_b = effective_cache_bytes.max(layout.expert_size) as u64;
                let min_b = (layout.expert_size as u64).min(max_b);
                Mutex::new(
                    AdaptiveExpertCacheController::new(
                        ExpertCacheSetting::Auto,
                        hw.working_set_bytes,
                        min_b,
                        max_b,
                    )
                    .with_hard_ram_cap(options.hard_ram_cap_bytes),
                )
            });
        let enable_prefetch = if options.deterministic_sync {
            false
        } else {
            match options.prefetch {
                ExpertPrefetchMode::Off => false,
                ExpertPrefetchMode::On => true,
                ExpertPrefetchMode::Auto => resolve_expert_prefetch(ExpertPrefetchMode::Auto, &hw),
            }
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
            baseline_swap_used_bytes: current_swap_used_bytes(),
            request_scoped_mlock: options.request_scoped_mlock,
            deterministic_sync: options.deterministic_sync,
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
            baseline_swap_used_bytes: current_swap_used_bytes(),
            request_scoped_mlock: options.request_scoped_mlock,
            deterministic_sync: options.deterministic_sync,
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
        let (pinned_bytes, ghost_hits, ghost_promotions) =
            self.cache.as_ref().map_or((0, 0, 0), |c| {
                let guard = c.lock().unwrap_or_else(|e| e.into_inner());
                (
                    guard.pinned_bytes(),
                    guard.ghost_hits(),
                    guard.ghost_promotions(),
                )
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
            ghost_hits,
            ghost_promotions,
            swap_guard_shrinks: self.counters.swap_guard_shrinks.load(Ordering::Relaxed),
            request_mlock_acquires: self.counters.request_mlock_acquires.load(Ordering::Relaxed),
            request_mlock_bytes: self.counters.request_mlock_bytes.load(Ordering::Relaxed),
            deterministic_sync: self.deterministic_sync,
        }
    }

    /// Mark MTP / draft layer indices so their experts receive a 4× TinyLFU frequency boost.
    pub fn set_mtp_layers(&self, layers: &[usize]) {
        if let Some(cache_lock) = &self.cache {
            cache_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .set_mtp_layers(layers);
        }
    }

    /// Pin (or unpin) a single active layer's cached experts during overlap.
    pub fn set_pinned_layer(&self, layer: Option<usize>) {
        if let Some(cache_lock) = &self.cache {
            cache_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .set_pinned_layer(layer);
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
        self.counters.swap_guard_shrinks.store(0, Ordering::Relaxed);
        self.counters
            .request_mlock_acquires
            .store(0, Ordering::Relaxed);
        self.counters
            .request_mlock_bytes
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
        self.routed_with_shared(
            layer_idx,
            x_flat,
            inds,
            weights,
            activate,
            None::<fn(&Array) -> Array>,
        )
    }

    /// Gated-MLP routed forward with optional GPU–SSD overlapped `shared_expert`
    /// evaluation. When a window has both resident hits and cold misses, all
    /// missing expert `pread`s are enqueued on `ExpertIoPool` before launching
    /// `shared_fn` and resident hits via `async_eval`; final outputs are gathered
    /// back in exact original `(token, k)` order for bit-exact parity.
    pub(crate) fn routed_with_shared<F, S>(
        &self,
        layer_idx: usize,
        x_flat: &Array,
        inds: &Array,
        weights: &Array,
        activate: F,
        shared_fn: Option<S>,
    ) -> Result<(Array, OffloadTimings), Exception>
    where
        F: Fn(&Array, &Array) -> Array,
        S: FnOnce(&Array) -> Array,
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
            let out = match shared_fn {
                Some(f) => ops::add(&out, &f(x_flat)),
                None => out,
            };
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
        self.run_windows_with_shared(
            layer_idx,
            x_flat,
            inds,
            weights,
            shared_fn,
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
        eval_window: impl FnMut(ExpertBacking<'_>, usize, &Array, &Array, &Array) -> Array,
    ) -> Result<(Array, OffloadTimings), Exception> {
        self.run_windows_with_shared(
            layer_idx,
            x_flat,
            inds,
            weights,
            None::<fn(&Array) -> Array>,
            eval_window,
        )
    }

    fn run_windows_with_shared<S>(
        &self,
        layer_idx: usize,
        x_flat: &Array,
        inds: &Array,
        weights: &Array,
        mut shared_fn: Option<S>,
        mut eval_window: impl FnMut(ExpertBacking<'_>, usize, &Array, &Array, &Array) -> Array,
    ) -> Result<(Array, OffloadTimings), Exception>
    where
        S: FnOnce(&Array) -> Array,
    {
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
        let mut shared_out: Option<Array> = None;
        let mut eval_with_pin =
            |backing: ExpertBacking<'_>, n: usize, x_w: &Array, slots: &Array, w_w: &Array| {
                let _pin = if self.request_scoped_mlock {
                    let guard =
                        RequestExpertPinGuard::pin_backing(backing, n.saturating_mul(expert_size));
                    self.counters
                        .request_mlock_acquires
                        .fetch_add(1, Ordering::Relaxed);
                    self.counters
                        .request_mlock_bytes
                        .fetch_add(guard.locked_bytes(), Ordering::Relaxed);
                    Some(guard)
                } else {
                    None
                };
                let out = eval_window(backing, n, x_w, slots, w_w);
                if _pin.is_some() {
                    out.eval();
                }
                out
            };

        for (start, end) in token_windows(&chosen, top_k, max_slots) {
            let window = &chosen[start * top_k..end * top_k];
            let win_tokens = end - start;
            let (experts, slot_of) = unique_in_order(window);
            if tokens > 1
                && let Some(cache_lock) = &self.cache
            {
                let window_usize: Vec<usize> = window.iter().map(|&e| e as usize).collect();
                cache_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record_prefill_freq(layer_idx, &window_usize);
            }
            for &e in &experts {
                let e_usize = e as usize;
                if !observed_experts.contains(&e_usize) {
                    observed_experts.push(e_usize);
                }
            }

            let read_start = Instant::now();
            let mut pf_hits = 0usize;
            let mut pf_misses = 0usize;
            let (x_w, w_w) = if win_tokens == tokens {
                (x_flat.clone(), weights.clone())
            } else {
                (
                    slice_axis(x_flat, 0, start as i32, end as i32),
                    slice_axis(weights, 0, start as i32, end as i32),
                )
            };

            let (hits, misses_len, output) = if self.cache.is_some() || prefetched.is_some() {
                // Classify unique window experts into cache hits, prefetch hits, and NVMe misses
                // under a single brief lock, pinning `layer_idx` if a mixed overlap split runs.
                let mut hit_experts: Vec<usize> = Vec::new();
                let mut hit_is_pf: Vec<bool> = Vec::new();
                let mut miss_experts: Vec<usize> = Vec::new();
                let mut hit_slot_of: HashMap<u32, u32> = HashMap::new();
                let mut miss_slot_of: HashMap<u32, u32> = HashMap::new();
                let mut _pin_guard: Option<LayerPinGuard<'_>> = None;
                {
                    let mut cache_guard = self
                        .cache
                        .as_ref()
                        .map(|c| c.lock().unwrap_or_else(|e| e.into_inner()));
                    if let Some(cache) = cache_guard.as_mut() {
                        cache.flush_pending();
                    }
                    for &expert in &experts {
                        let e_usize = expert as usize;
                        if cache_guard
                            .as_ref()
                            .is_some_and(|cache| cache.contains(layer_idx, e_usize))
                        {
                            let hs = hit_experts.len() as u32;
                            hit_experts.push(e_usize);
                            hit_is_pf.push(false);
                            hit_slot_of.insert(expert, hs);
                        } else if prefetched
                            .as_ref()
                            .and_then(|pf| pf.expert_slice(e_usize))
                            .is_some_and(|s| s.len() == expert_size)
                        {
                            let hs = hit_experts.len() as u32;
                            hit_experts.push(e_usize);
                            hit_is_pf.push(true);
                            hit_slot_of.insert(expert, hs);
                        } else {
                            let ms = miss_experts.len() as u32;
                            miss_experts.push(e_usize);
                            miss_slot_of.insert(expert, ms);
                        }
                    }
                    if !hit_experts.is_empty()
                        && !miss_experts.is_empty()
                        && let Some(cache) = cache_guard.as_mut()
                    {
                        cache.set_pinned_layer(Some(layer_idx));
                        drop(cache_guard);
                        if let Some(cache_lock) = &self.cache {
                            _pin_guard = Some(LayerPinGuard::from_pinned(cache_lock));
                        }
                    }
                }

                let cache_hit_count = hit_is_pf.iter().filter(|&&is_pf| !is_pf).count();
                pf_hits = hit_is_pf.len() - cache_hit_count;
                if prefetched.is_some() {
                    pf_misses = miss_experts.len();
                }

                if miss_experts.is_empty() && pf_hits == 0 {
                    // 100% cache hit: zero-copy `ArenaSlotView` for single-expert
                    // hits and `MultiArenaSlotView` for multi-expert hits!
                    let slots: Vec<u32> = window.iter().map(|e| slot_of[e]).collect();
                    let slots = Array::from_slice(&slots, &[win_tokens as i32, top_k as i32]);
                    let out = if hit_experts.len() == 1
                        && matches!(&self.source, ExpertSource::Packed(_))
                        && let Some(cache_lock) = &self.cache
                        && let Some(view) = cache_lock
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .try_external_view(layer_idx, hit_experts[0])
                    {
                        eval_with_pin(ExpertBacking::Arena(&view), 1, &x_w, &slots, &w_w)
                    } else if matches!(&self.source, ExpertSource::Packed(_))
                        && let Some(cache_lock) = &self.cache
                        && let Some(view) = cache_lock
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .try_external_views(layer_idx, &hit_experts)
                    {
                        eval_with_pin(
                            ExpertBacking::MultiArena(&view),
                            hit_experts.len(),
                            &x_w,
                            &slots,
                            &w_w,
                        )
                    } else {
                        let slab = Arc::new(self.slabs.acquire(hit_experts.len() * expert_size)?);
                        let mut cache_guard = self
                            .cache
                            .as_ref()
                            .map(|c| c.lock().unwrap_or_else(|e| e.into_inner()));
                        for (slot, &e_usize) in hit_experts.iter().enumerate() {
                            // SAFETY: `slab` holds `hit_experts.len() * expert_size` bytes and is unaliased.
                            #[allow(unsafe_code)]
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    slab.ptr.as_ptr().add(slot * expert_size),
                                    expert_size,
                                )
                            };
                            if let Some(cache) = cache_guard.as_mut() {
                                let _ = cache.try_copy_into(layer_idx, e_usize, dst);
                            }
                        }
                        drop(cache_guard);
                        eval_with_pin(
                            ExpertBacking::Slab(&slab),
                            hit_experts.len(),
                            &x_w,
                            &slots,
                            &w_w,
                        )
                    };
                    if let Some(f) = shared_fn.take() {
                        shared_out = Some(f(x_flat));
                    }
                    (cache_hit_count, 0, out)
                } else if !hit_experts.is_empty() && !miss_experts.is_empty() {
                    // Mixed hit/miss GPU–SSD overlap path:
                    // 1. Enqueue ALL missing expert preads FIRST so NVMe DMA starts immediately.
                    let miss_slab = Arc::new(self.slabs.acquire(miss_experts.len() * expert_size)?);
                    let miss_pairs: Vec<(usize, usize)> =
                        miss_experts.iter().copied().enumerate().collect();
                    let io_handle = match &self.source {
                        ExpertSource::Packed(ctx) => Some(
                            // SAFETY: `miss_slab` stays live and untouched until `handle.finish()`.
                            #[allow(unsafe_code)]
                            unsafe {
                                ctx.submit_experts_into_slots(
                                    layer_idx,
                                    &miss_pairs,
                                    miss_slab.ptr.as_ptr(),
                                )
                            }
                            .map_err(|e| {
                                Exception::custom(format!("expert pread layer {layer_idx}: {e}"))
                            })?,
                        ),
                        ExpertSource::Shards(_) => None,
                        ExpertSource::Gguf(_) => unreachable!(),
                    };

                    // 2. Prepare hit backing (zero-copy MultiArenaSlotView when all hits are
                    //    page-aligned cache hits on Packed source, else copy into a separate slab).
                    let zero_copy_hits = if pf_hits == 0
                        && matches!(&self.source, ExpertSource::Packed(_))
                        && let Some(cache_lock) = &self.cache
                    {
                        cache_lock
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .try_external_views(layer_idx, &hit_experts)
                    } else {
                        None
                    };
                    let hit_slab = if zero_copy_hits.is_none() {
                        let slab = Arc::new(self.slabs.acquire(hit_experts.len() * expert_size)?);
                        let mut cache_guard = self
                            .cache
                            .as_ref()
                            .map(|c| c.lock().unwrap_or_else(|e| e.into_inner()));
                        for (slot, (&e_usize, &is_pf)) in
                            hit_experts.iter().zip(hit_is_pf.iter()).enumerate()
                        {
                            // SAFETY: `slab` holds `hit_experts.len() * expert_size` bytes and is unaliased.
                            #[allow(unsafe_code)]
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    slab.ptr.as_ptr().add(slot * expert_size),
                                    expert_size,
                                )
                            };
                            if !is_pf
                                && cache_guard
                                    .as_mut()
                                    .is_some_and(|c| c.try_copy_into(layer_idx, e_usize, dst))
                            {
                                continue;
                            }
                            if let Some(slice) = prefetched
                                .as_ref()
                                .and_then(|pf| pf.expert_slice(e_usize))
                                .filter(|s| s.len() == expert_size)
                            {
                                dst.copy_from_slice(slice);
                                if let Some(cache) = cache_guard.as_mut() {
                                    cache.insert(layer_idx, e_usize, slice);
                                }
                            }
                        }
                        Some(slab)
                    } else {
                        None
                    };

                    // 3. Split `(token_local, k)` routing entries into hit and miss subsets,
                    //    recording `order_idx` to restore exact original `k` order.
                    let mut hit_tok_idx = Vec::new();
                    let mut hit_flat_idx = Vec::new();
                    let mut hit_slots_vec = Vec::new();
                    let mut miss_tok_idx = Vec::new();
                    let mut miss_flat_idx = Vec::new();
                    let mut miss_slots_vec = Vec::new();
                    let mut order_idx = vec![0i32; win_tokens * top_k];
                    for t in 0..win_tokens {
                        for k in 0..top_k {
                            let flat = t * top_k + k;
                            let expert = window[flat];
                            if let Some(&hs) = hit_slot_of.get(&expert) {
                                hit_tok_idx.push(t as i32);
                                hit_flat_idx.push(flat as i32);
                                hit_slots_vec.push(hs);
                                order_idx[flat] = (hit_tok_idx.len() - 1) as i32;
                            } else {
                                let ms = miss_slot_of[&expert];
                                miss_tok_idx.push(t as i32);
                                miss_flat_idx.push(flat as i32);
                                miss_slots_vec.push(ms);
                                order_idx[flat] = (miss_tok_idx.len() - 1) as i32;
                            }
                        }
                    }
                    let num_hits = hit_tok_idx.len();
                    for (flat, &expert) in window.iter().enumerate() {
                        if !hit_slot_of.contains_key(&expert) {
                            order_idx[flat] += num_hits as i32;
                        }
                    }

                    let w_flat = w_w.reshape(&[(win_tokens * top_k) as i32]);
                    let x_hit = ops::take_axis(&x_w, &Array::from_i32_slice(&hit_tok_idx), 0);
                    let w_hit = ops::take_axis(&w_flat, &Array::from_i32_slice(&hit_flat_idx), 0)
                        .reshape(&[num_hits as i32, 1]);
                    let slots_hit = Array::from_slice(&hit_slots_vec, &[num_hits as i32, 1]);

                    // 4. Launch GPU `shared_expert` + resident hits concurrently with NVMe DMA.
                    if let Some(f) = shared_fn.take() {
                        shared_out = Some(f(x_flat));
                    }
                    let hit_rows = if let Some(ref view) = zero_copy_hits {
                        eval_with_pin(
                            ExpertBacking::MultiArena(view),
                            hit_experts.len(),
                            &x_hit,
                            &slots_hit,
                            &w_hit,
                        )
                    } else if let Some(ref slab) = hit_slab {
                        eval_with_pin(
                            ExpertBacking::Slab(slab),
                            hit_experts.len(),
                            &x_hit,
                            &slots_hit,
                            &w_hit,
                        )
                    } else {
                        unreachable!()
                    };
                    if let Some(ref s_arr) = shared_out {
                        ops::async_eval([&hit_rows, s_arr]);
                    } else {
                        hit_rows.async_eval();
                    }

                    // 5. Wait for background NVMe preads, insert misses into cache (or deferred
                    //    pending buffer when zero-copy hit views still hold `Arc<RawArena>`).
                    if let Some(handle) = io_handle {
                        handle.finish().map_err(|e| {
                            Exception::custom(format!("expert pread layer {layer_idx}: {e}"))
                        })?;
                    } else if let ExpertSource::Shards(src) = &self.source {
                        // SAFETY: `miss_slab` holds distinct writable slots for `miss_pairs`.
                        #[allow(unsafe_code)]
                        unsafe { src.read_slots(layer_idx, &miss_pairs, miss_slab.ptr.as_ptr()) }
                            .map_err(|e| {
                            Exception::custom(format!("expert pread layer {layer_idx}: {e}"))
                        })?;
                    }
                    if let Some(cache_lock) = &self.cache {
                        let mut cache = cache_lock.lock().unwrap_or_else(|e| e.into_inner());
                        let insert_cap = cache.max_active_slots.min(miss_pairs.len());
                        for &(slot, expert_idx) in miss_pairs.iter().take(insert_cap) {
                            // SAFETY: `submit_experts_into_slots`/`read_slots` just filled `slot`.
                            #[allow(unsafe_code)]
                            let src = unsafe {
                                std::slice::from_raw_parts(
                                    miss_slab.ptr.as_ptr().add(slot * expert_size),
                                    expert_size,
                                )
                            };
                            cache.insert(layer_idx, expert_idx, src);
                        }
                    }
                    drop(_pin_guard);

                    // 6. Evaluate miss subset and gather back in exact original `(t, k)` order.
                    let num_misses = miss_tok_idx.len();
                    let x_miss = ops::take_axis(&x_w, &Array::from_i32_slice(&miss_tok_idx), 0);
                    let w_miss = ops::take_axis(&w_flat, &Array::from_i32_slice(&miss_flat_idx), 0)
                        .reshape(&[num_misses as i32, 1]);
                    let slots_miss = Array::from_slice(&miss_slots_vec, &[num_misses as i32, 1]);
                    let miss_rows = eval_with_pin(
                        ExpertBacking::Slab(&miss_slab),
                        miss_experts.len(),
                        &x_miss,
                        &slots_miss,
                        &w_miss,
                    );
                    let all_rows = ops::concatenate_axis(&[&hit_rows, &miss_rows], 0);
                    let ordered = ops::take_axis(&all_rows, &Array::from_i32_slice(&order_idx), 0)
                        .reshape(&[win_tokens as i32, top_k as i32, x_flat.dim(1)]);
                    let combined = ordered.sum_axis(-2, false);
                    (cache_hit_count, miss_experts.len(), combined)
                } else {
                    // Either all misses, or hits include prefetch entries with zero misses.
                    let slab = Arc::new(self.slabs.acquire(experts.len() * expert_size)?);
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
                            if cache_guard.as_mut().is_some_and(|cache| {
                                cache.try_copy_into(layer_idx, expert_usize, dst)
                            }) {
                                hit_count += 1;
                            } else if let Some(slice) = prefetched
                                .as_ref()
                                .and_then(|pf| pf.expert_slice(expert_usize))
                                .filter(|s| s.len() == expert_size)
                            {
                                dst.copy_from_slice(slice);
                                if let Some(cache) = cache_guard.as_mut() {
                                    cache.insert(layer_idx, expert_usize, slice);
                                }
                            } else {
                                misses.push((slot, expert_usize));
                            }
                        }
                    }
                    if !misses.is_empty() {
                        if let ExpertSource::Packed(ctx) = &self.source {
                            // SAFETY: `slab` holds distinct writable slots for `misses`.
                            #[allow(unsafe_code)]
                            let handle = unsafe {
                                ctx.submit_experts_into_slots(layer_idx, &misses, slab.ptr.as_ptr())
                            }
                            .map_err(|e| {
                                Exception::custom(format!("expert pread layer {layer_idx}: {e}"))
                            })?;
                            if let Some(f) = shared_fn.take() {
                                let s_arr = f(x_flat);
                                s_arr.async_eval();
                                shared_out = Some(s_arr);
                            }
                            handle.finish().map_err(|e| {
                                Exception::custom(format!("expert pread layer {layer_idx}: {e}"))
                            })?;
                        } else if let ExpertSource::Shards(src) = &self.source {
                            if let Some(f) = shared_fn.take() {
                                let s_arr = f(x_flat);
                                s_arr.async_eval();
                                shared_out = Some(s_arr);
                            }
                            // SAFETY: `slab` holds distinct writable slots for `misses`.
                            #[allow(unsafe_code)]
                            unsafe { src.read_slots(layer_idx, &misses, slab.ptr.as_ptr()) }
                                .map_err(|e| {
                                    Exception::custom(format!(
                                        "expert pread layer {layer_idx}: {e}"
                                    ))
                                })?;
                        }
                        if let Some(cache_lock) = &self.cache {
                            let mut cache = cache_lock.lock().unwrap_or_else(|e| e.into_inner());
                            let insert_cap = cache.max_active_slots.min(misses.len());
                            for &(slot, expert_idx) in misses.iter().take(insert_cap) {
                                // SAFETY: `submit_experts_into_slots`/`read_slots` just filled `slot`.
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
                    } else if let Some(f) = shared_fn.take() {
                        shared_out = Some(f(x_flat));
                    }
                    let slots: Vec<u32> = window.iter().map(|e| slot_of[e]).collect();
                    let slots = Array::from_slice(&slots, &[win_tokens as i32, top_k as i32]);
                    let out = eval_with_pin(
                        ExpertBacking::Slab(&slab),
                        experts.len(),
                        &x_w,
                        &slots,
                        &w_w,
                    );
                    (hit_count, misses.len(), out)
                }
            } else {
                let slab = Arc::new(self.slabs.acquire(experts.len() * expert_size)?);
                let experts_usize: Vec<usize> = experts.iter().map(|&e| e as usize).collect();
                match &self.source {
                    ExpertSource::Packed(ctx) => {
                        // SAFETY: `slab` holds `experts.len() * expert_size` writable bytes.
                        #[allow(unsafe_code)]
                        let handle = unsafe {
                            ctx.submit_experts_into(layer_idx, &experts_usize, slab.ptr.as_ptr())
                        }
                        .map_err(|e| {
                            Exception::custom(format!("expert pread layer {layer_idx}: {e}"))
                        })?;
                        if let Some(f) = shared_fn.take() {
                            let s_arr = f(x_flat);
                            s_arr.async_eval();
                            shared_out = Some(s_arr);
                        }
                        handle.finish().map_err(|e| {
                            Exception::custom(format!("expert pread layer {layer_idx}: {e}"))
                        })?;
                    }
                    ExpertSource::Shards(src) => {
                        if let Some(f) = shared_fn.take() {
                            let s_arr = f(x_flat);
                            s_arr.async_eval();
                            shared_out = Some(s_arr);
                        }
                        // SAFETY: `slab` holds distinct writable slots for `experts_usize`.
                        #[allow(unsafe_code)]
                        unsafe {
                            src.read_slots(
                                layer_idx,
                                &experts_usize.into_iter().enumerate().collect::<Vec<_>>(),
                                slab.ptr.as_ptr(),
                            )
                        }
                        .map_err(|e| {
                            Exception::custom(format!("expert pread layer {layer_idx}: {e}"))
                        })?;
                    }
                    ExpertSource::Gguf(_) => unreachable!(),
                }
                let slots: Vec<u32> = window.iter().map(|e| slot_of[e]).collect();
                let slots = Array::from_slice(&slots, &[win_tokens as i32, top_k as i32]);
                let out = eval_with_pin(
                    ExpertBacking::Slab(&slab),
                    experts.len(),
                    &x_w,
                    &slots,
                    &w_w,
                );
                (0, experts.len(), out)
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
                let swap_grew = current_swap_used_bytes() > self.baseline_swap_used_bytes;
                let before_guard = ctrl.snapshot().swap_guard_shrinks;
                let budget = ctrl.recommended_budget_bytes_with_swap_guard(swap_grew);
                let after_guard = ctrl.snapshot().swap_guard_shrinks;
                if after_guard > before_guard {
                    self.counters
                        .swap_guard_shrinks
                        .fetch_add(after_guard - before_guard, Ordering::Relaxed);
                }
                drop(ctrl);
                if let Some(cache_lock) = &self.cache {
                    cache_lock
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .set_budget_bytes(usize::try_from(budget).unwrap_or(usize::MAX));
                }
            }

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
        let routed = match shared_out {
            Some(s_arr) => ops::add(&routed, &s_arr),
            None => routed,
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

    #[test]
    fn slru_policy_default_parse_and_adaptive_reserve_math() {
        assert_eq!(ExpertCachePolicy::default(), ExpertCachePolicy::Slru);
        assert_eq!(
            "slru".parse::<ExpertCachePolicy>().unwrap(),
            ExpertCachePolicy::Slru
        );
        assert_eq!(
            "lfu".parse::<ExpertCachePolicy>().unwrap(),
            ExpertCachePolicy::Lfu
        );
        assert_eq!(
            "lru".parse::<ExpertCachePolicy>().unwrap(),
            ExpertCachePolicy::Lru
        );
        assert_eq!(
            "expected_reuse".parse::<ExpertCachePolicy>().unwrap(),
            ExpertCachePolicy::ExpectedReuse
        );
        assert_eq!(
            "expected-reuse".parse::<ExpertCachePolicy>().unwrap(),
            ExpertCachePolicy::ExpectedReuse
        );
        assert_eq!(ExpertCachePolicy::Slru.to_string(), "slru");
        assert_eq!(
            ExpertCachePolicy::ExpectedReuse.to_string(),
            "expected_reuse"
        );

        // < 30 GiB -> exact 75% protected / 25% probationary.
        let b24 = 24usize << 30;
        assert_eq!(slru_protected_target_bytes(b24), b24 - b24 / 4);
        // >= 30 GiB -> probationary floor max(25%, min(7.5 GiB, budget / 3)).
        let b30 = 30usize << 30;
        assert_eq!(
            slru_protected_target_bytes(b30),
            b30.saturating_sub((b30 / 4).max(7_500_000_000usize.min(b30 / 3)))
        );
        let b64 = 64usize << 30;
        assert_eq!(slru_protected_target_bytes(b64), b64 - b64 / 4);
    }

    #[test]
    fn expected_reuse_policy_evicts_coldest_after_halving() {
        let mut cache =
            ExpertCache::new(16, 16 * 2, ExpertCachePolicy::ExpectedReuse, false).unwrap();
        cache.insert(0, 1, &[1u8; 16]);
        cache.insert(0, 2, &[2u8; 16]);
        let mut tmp = [0u8; 16];
        for _ in 0..8 {
            assert!(cache.try_copy_into(0, 1, &mut tmp));
        }
        for _ in 0..32 {
            cache.expected_reuse.record_decode_step();
        }
        for _ in 0..4 {
            assert!(cache.try_copy_into(0, 2, &mut tmp));
        }
        // Expert 1 decayed from 9.0 -> 2.25; expert 2 decayed from 1.0 -> 0.25 then +4 = 4.25.
        cache.insert(0, 3, &[3u8; 16]);
        assert!(!cache.contains(0, 1));
        assert!(cache.contains(0, 2));
        assert!(cache.contains(0, 3));
    }

    #[test]
    fn slru_promotion_demotion_and_tinylfu_16_sample_eviction() {
        // 4 slots -> 75% protected = 3 slots, 25% probationary = 1 slot.
        let mut cache =
            ExpertCache::new(16, 16 * 4, ExpertCachePolicy::Slru, false).expect("4-slot SLRU");
        for e in 0..4 {
            cache.insert(0, e, &[e as u8; 16]);
        }
        // New inserts start in probationary segment (0).
        for e in 0..4 {
            let idx = cache.map[&(0, e)];
            assert_eq!(cache.nodes[idx].segment, 0);
        }
        // Touching promotes to protected segment (1).
        let mut buf = [0u8; 16];
        for e in 0..4 {
            assert!(cache.try_copy_into(0, e, &mut buf));
        }
        // Protected target is 3 slots, so promoting the 4th demotes the oldest (0) back to seg 0.
        assert_eq!(cache.slru_bytes[1], 16 * 3);
        assert_eq!(cache.slru_bytes[0], 16);
        assert_eq!(cache.nodes[cache.map[&(0, 0)]].segment, 0);
        assert_eq!(cache.nodes[cache.map[&(0, 3)]].segment, 1);

        // Build a larger probationary list to verify 16-sample TinyLFU picks the lowest freq.
        let mut tcache =
            ExpertCache::new(16, 16 * 20, ExpertCachePolicy::Slru, false).expect("20-slot SLRU");
        for e in 0..20 {
            tcache.insert(0, e, &[e as u8; 16]);
        }
        // Boost every entry except expert 5 via prefill seeding so expert 5 is coldest in tail window.
        for e in 0..20 {
            if e != 5 {
                tcache.record_prefill_freq(0, &[e, e, e]);
            }
        }
        tcache.insert(0, 99, &[99u8; 16]);
        assert!(
            !tcache.contains(0, 5),
            "TinyLFU 16-sample window should evict lowest-frequency entry 5"
        );
        assert!(
            tcache.contains(0, 0),
            "higher-frequency LRU tail entry 0 should survive"
        );
    }

    #[test]
    fn slru_decay_at_65536_ops_prefill_seed_mtp_boost_and_active_layer_pin() {
        let mut cache =
            ExpertCache::new(16, 16 * 4, ExpertCachePolicy::Slru, false).expect("4-slot SLRU");
        cache.set_mtp_layers(&[9]);
        cache.insert(0, 1, &[1u8; 16]);
        cache.insert(9, 2, &[2u8; 16]);
        let base_freq = cache.nodes[cache.map[&(0, 1)]].freq;
        let mtp_freq = cache.nodes[cache.map[&(9, 2)]].freq;
        assert_eq!(base_freq, 1);
        assert_eq!(mtp_freq, 4, "MTP layer should receive 4x frequency weight");

        // Prefill frequency seeding adds weighted counts even before residency.
        cache.record_prefill_freq(0, &[7, 7, 7]);
        assert_eq!(cache.freq_history.get(&(0, 7)).copied(), Some(3));
        cache.insert(0, 7, &[7u8; 16]);
        assert_eq!(cache.nodes[cache.map[&(0, 7)]].freq, 4);

        // Active-layer pin prevents evicting layer 0 even when thrashing with layer 1.
        cache.set_pinned_layer(Some(0));
        for e in 10..20 {
            cache.insert(1, e, &[e as u8; 16]);
        }
        assert!(cache.contains(0, 1));
        assert!(cache.contains(0, 7));
        cache.set_pinned_layer(None);

        // Right-shift decay halves frequencies and triggers automatically at LFU_DECAY_INTERVAL.
        cache.record_prefill_freq(3, &[0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(cache.freq_history.get(&(3, 0)).copied(), Some(8));
        cache.freq_ops = LFU_DECAY_INTERVAL - 1;
        let _ = cache.bump_freq_key((3, 0), 0);
        assert_eq!(
            cache.freq_history.get(&(3, 0)).copied(),
            Some(4),
            "65,536th op must right-shift decay frequency counts"
        );
        // Repeated decay drops cold entries to 0 and prunes them.
        for _ in 0..4 {
            cache.decay_frequencies();
        }
        assert!(!cache.freq_history.contains_key(&(3, 0)));
    }

    #[test]
    fn size_class_pool_segregates_mixed_bit_and_mxfp4_buckets() {
        let backbone_size = PAGE;
        let mxfp4_size = PAGE * 2;
        let mut cache = ExpertCache::new_multi_class(
            backbone_size * 2 + mxfp4_size * 2,
            ExpertCachePolicy::Slru,
            false,
        )
        .expect("multi-class cache");
        let b0 = vec![0x11u8; backbone_size];
        let b1 = vec![0x22u8; backbone_size];
        let m0 = vec![0x33u8; mxfp4_size];
        let m1 = vec![0x44u8; mxfp4_size];

        assert!(cache.insert_sized(0, 0, &b0));
        assert!(cache.insert_sized(0, 1, &b1));
        assert!(cache.insert_sized(9, 0, &m0));
        assert!(cache.insert_sized(9, 1, &m1));

        let pool = cache.size_classes.as_ref().unwrap();
        assert_eq!(pool.bucket_count(), 2);
        assert_eq!(pool.slot_stride(backbone_size), Some(backbone_size));
        assert_eq!(pool.slot_stride(mxfp4_size), Some(mxfp4_size));

        let mut dst_b = vec![0u8; backbone_size];
        let mut dst_m = vec![0u8; mxfp4_size];
        assert!(cache.try_copy_into(0, 1, &mut dst_b));
        assert_eq!(dst_b, b1);
        assert!(cache.try_copy_into(9, 0, &mut dst_m));
        assert_eq!(dst_m, m0);

        // Zero-copy external views also work from segregated size-class chunks.
        let view = cache
            .try_external_view(9, 1)
            .expect("page-aligned mxfp4 view");
        let arr = view.external(Dtype::Uint8, 1);
        arr.eval();
        assert_eq!(arr.to_raw_bytes().unwrap()[0], 0x44);

        // Inserting another MXFP4 record must evict within budget.
        assert!(cache.insert_sized(9, 2, &vec![0x55u8; mxfp4_size]));
        assert!(cache.used_bytes <= cache.multi_class_budget_bytes);
    }

    #[test]
    fn host_statistics64_budget_helper_and_deferred_pending_inserts() {
        // Pure math checks for 0-swap budget sizing.
        assert_eq!(
            recommended_expert_budget_from_avail(0, 64 << 30, 50 << 30, 0),
            0
        );
        assert_eq!(
            recommended_expert_budget_from_avail(40 << 30, 64 << 30, 50 << 30, 0),
            20 << 30
        );
        assert_eq!(
            recommended_expert_budget_from_avail(40 << 30, 64 << 30, 10 << 30, 0),
            10 << 30
        );
        assert_eq!(
            recommended_expert_budget_from_avail(16 << 30, 24 << 30, 30 << 30, 0),
            8 << 30
        );
        assert_eq!(
            recommended_expert_budget_from_avail(40 << 30, 64 << 30, 50 << 30, 25 << 30),
            15 << 30
        );

        // Live call must succeed without panicking and stay bounded.
        let live = recommended_expert_budget_bytes(1 << 30, 0);
        assert!(live <= (1 << 30));
        assert_eq!(live % (PAGE as u64), 0);

        // Deferred inserts queue while an external view holds `Arc<RawArena>`,
        // then flush automatically once the view drops.
        let mut cache =
            ExpertCache::new(PAGE, PAGE * 2, ExpertCachePolicy::Slru, false).expect("2-slot SLRU");
        cache.insert(0, 0, &vec![0x10u8; PAGE]);
        let view = cache.try_external_view(0, 0).expect("view");
        cache.insert(0, 1, &vec![0x20u8; PAGE]);
        assert_eq!(cache.pending_len(), 1);
        assert!(!cache.contains(0, 1));
        drop(view);
        let mut buf = vec![0u8; PAGE];
        assert!(cache.try_copy_into(0, 1, &mut buf));
        assert_eq!(cache.pending_len(), 0);
        assert_eq!(buf[0], 0x20);
    }

    #[test]
    fn multi_arena_slot_view_matches_contiguous_and_non_contiguous_slots() {
        let mut cache =
            ExpertCache::new(PAGE, PAGE * 4, ExpertCachePolicy::Slru, false).expect("4-slot SLRU");
        for e in 0..4usize {
            let payload: Vec<u8> = (0..PAGE).map(|i| ((e * 41 + i * 3) & 0xff) as u8).collect();
            cache.insert(0, e, &payload);
        }

        // Contiguous fast path: [0, 1, 2].
        let contig = cache
            .try_external_views(0, &[0, 1, 2])
            .expect("contig views");
        let arr_c = contig.external(Dtype::Uint8, 1);
        arr_c.eval();
        assert_eq!(arr_c.shape(), &[(PAGE * 3) as i32]);
        let bytes_c = arr_c.to_raw_bytes().unwrap();
        assert_eq!(bytes_c[0], 0);
        assert_eq!(bytes_c[PAGE], 41);
        assert_eq!(bytes_c[PAGE * 2], 82);
        drop(arr_c);
        drop(contig);

        // Non-contiguous path: [3, 0, 2].
        let scattered = cache
            .try_external_views(0, &[3, 0, 2])
            .expect("scattered views");
        let arr_s = scattered.external(Dtype::Uint8, 1);
        arr_s.eval();
        assert_eq!(arr_s.shape(), &[(PAGE * 3) as i32]);
        let bytes_s = arr_s.to_raw_bytes().unwrap();
        assert_eq!(bytes_s[0], 123);
        assert_eq!(bytes_s[PAGE], 0);
        assert_eq!(bytes_s[PAGE * 2], 82);
    }

    #[test]
    fn hit_miss_split_overlap_matches_monolithic_and_runs_shared_expert_first() {
        use std::sync::atomic::AtomicBool;
        let dir = tempfile::TempDir::new().unwrap();
        let (hidden, inter, gs, num_experts) = (64usize, 64usize, 64usize, 4usize);
        let layout = ExpertPackLayout::new(
            "overlap-test".to_string(),
            1,
            num_experts,
            hidden,
            inter,
            gs,
            PackedBits::Four,
            vec![0],
        );
        layout.save(dir.path()).unwrap();

        let path = layout.layer_file_path(dir.path(), 0);
        let mut file = std::fs::File::create(&path).unwrap();
        let write_proj = |file: &mut std::fs::File, rows: usize, cols: usize, seed: f32| {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32 * 0.17 + seed).sin()) * 0.05)
                .collect();
            let w = Array::from_f32_slice(&vals, &[rows as i32, cols as i32]);
            let (q, s, b) = w.quantize_weights(gs as i32, 4);
            let s_bf16 = s.as_dtype(Dtype::Bfloat16.as_i32());
            let b_bf16 = b.as_dtype(Dtype::Bfloat16.as_i32());
            q.eval();
            s_bf16.eval();
            b_bf16.eval();
            for &word in q.as_slice::<u32>() {
                std::io::Write::write_all(file, &word.to_le_bytes()).unwrap();
            }
            std::io::Write::write_all(file, &s_bf16.to_raw_bytes().unwrap()).unwrap();
            std::io::Write::write_all(file, &b_bf16.to_raw_bytes().unwrap()).unwrap();
        };
        for e in 0..num_experts {
            write_proj(&mut file, inter, hidden, e as f32 * 1.1);
            write_proj(&mut file, inter, hidden, e as f32 * 2.3 + 0.5);
            write_proj(&mut file, hidden, inter, e as f32 * 3.7 + 0.9);
        }
        drop(file);

        let x_vals: Vec<f32> = (0..2 * hidden)
            .map(|i| (i as f32 * 0.13).cos() * 0.25)
            .collect();
        let x = Array::from_f32_slice(&x_vals, &[2, hidden as i32]);
        // Token 0 picks [miss=2, hit=0], token 1 picks [hit=1, miss=3] -> mixed order!
        let inds = Array::from_slice(&[2u32, 0, 1, 3], &[2, 2]);
        let weights = Array::from_f32_slice(&[0.3, 0.7, 0.6, 0.4], &[2, 2]);
        let shared_bias = Array::from_f32_slice(&vec![0.125f32; 2 * hidden], &[2, hidden as i32]);

        // Monolithic baseline (no cache).
        let mono = OffloadedExperts::open_with_options(
            dir.path(),
            ExpertOffloadOptions {
                cache_bytes: 0,
                prefetch: ExpertPrefetchMode::Off,
                adaptive_cache: false,
                pin_memory: false,
                ..ExpertOffloadOptions::default()
            },
        )
        .unwrap();
        let (mono_out, _) = mono
            .routed_with(0, &x, &inds, &weights, |g, u| nn::silu(g).multiply(u))
            .unwrap();
        let mono_with_shared = ops::add(&mono_out, &shared_bias);
        mono_with_shared.eval();

        // Warm cache with experts 0 and 1, then run mixed hit/miss overlap for [2, 0, 1, 3].
        let overlap = OffloadedExperts::open_with_options(
            dir.path(),
            ExpertOffloadOptions {
                cache_bytes: layout.expert_size * 4,
                policy: ExpertCachePolicy::Slru,
                prefetch: ExpertPrefetchMode::Off,
                adaptive_cache: false,
                pin_memory: false,
                ..ExpertOffloadOptions::default()
            },
        )
        .unwrap();
        let warm_inds = Array::from_slice(&[0u32, 1], &[1, 2]);
        let warm_w = Array::from_f32_slice(&[0.5, 0.5], &[1, 2]);
        let warm_x = Array::from_f32_slice(&x_vals[..hidden], &[1, hidden as i32]);
        let (warm_out, _) = overlap.routed(0, &warm_x, &warm_inds, &warm_w).unwrap();
        warm_out.eval();
        overlap.reset_stats();

        let shared_called = AtomicBool::new(false);
        let (ov_out, _) = overlap
            .routed_with_shared(
                0,
                &x,
                &inds,
                &weights,
                |g, u| nn::silu(g).multiply(u),
                Some(|_xf: &Array| {
                    shared_called.store(true, Ordering::SeqCst);
                    shared_bias.clone()
                }),
            )
            .unwrap();
        ov_out.eval();
        assert!(
            shared_called.load(Ordering::SeqCst),
            "shared_expert closure must run"
        );
        let stats = overlap.stats();
        assert_eq!(stats.cache_hits, 2, "experts 0 and 1 should be cache hits");
        assert_eq!(
            stats.cache_misses, 2,
            "experts 2 and 3 should be NVMe misses"
        );

        let max_err = ov_out
            .subtract(&mono_with_shared)
            .abs()
            .max(None)
            .item_f32();
        assert!(
            max_err == 0.0 || max_err < 1e-6,
            "hit/miss split overlap drifted from monolithic output: max_err={max_err}"
        );
    }

    #[test]
    fn ghost_lfu_slru_promotes_returning_hot_experts_and_bounds_ghost_history() {
        // 4 slots -> 3 protected, 1 probationary; ghost capacity = 64.
        let mut cache =
            ExpertCache::new(16, 16 * 4, ExpertCachePolicy::Slru, false).expect("4-slot SLRU");
        let mut tmp = [0u8; 16];

        // Admit experts 0..4 and touch them so 1,2,3 are protected and 0 is demoted to seg 0.
        for e in 0..4 {
            cache.insert(0, e, &[e as u8; 16]);
            assert!(cache.try_copy_into(0, e, &mut tmp));
        }
        // Boost expert 0 to make sure its ghost frequency is remembered when displaced.
        for _ in 0..3 {
            cache.record_prefill_freq(0, &[0]);
        }
        // Fill probationary & force eviction of expert 0.
        cache.insert(0, 10, &[10u8; 16]);
        assert!(!cache.contains(0, 0));
        assert!(cache.ghost_map.contains_key(&(0, 0)));

        // Re-inserting expert 0 triggers a ghost hit and immediately promotes it to Protected!
        cache.insert(0, 0, &[0u8; 16]);
        assert_eq!(cache.ghost_hits(), 1);
        assert_eq!(cache.ghost_promotions(), 1);
        assert_eq!(
            cache.nodes[cache.map[&(0, 0)]].segment,
            1,
            "returning ghost-hot expert must be admitted straight to Protected segment"
        );

        // Flood with 200 distinct one-hit wonders and verify ghost table stays strictly bounded.
        for e in 100..300 {
            cache.insert(1, e, &[e as u8; 16]);
        }
        assert!(
            cache.ghost_map.len() <= cache.ghost_capacity,
            "ghost map {} exceeded cap {}",
            cache.ghost_map.len(),
            cache.ghost_capacity
        );
    }

    #[test]
    fn request_scoped_mlock_and_mach_snapshot_and_deterministic_sync() {
        let snap = query_mach_memory_snapshot();
        assert!(snap.phys_footprint_bytes > 0 || cfg!(not(target_os = "macos")));

        let before_active = pmetal_metal::memory_lock::active_locked_ranges();
        let pool = Arc::new(SlabPool::default());
        let slab = Arc::new(pool.acquire(PAGE * 2).unwrap());
        {
            let guard = RequestExpertPinGuard::pin_backing(ExpertBacking::Slab(&slab), PAGE * 2);
            // Whether locked or gracefully skipped under RLIMIT_MEMLOCK, drop must leave zero leaks.
            if guard.active_pin_count() > 0 {
                assert!(guard.locked_bytes() >= (PAGE * 2) as u64);
            }
        }
        assert_eq!(
            pmetal_metal::memory_lock::active_locked_ranges(),
            before_active,
            "request-scoped mlock must release all pinned ranges on drop"
        );

        // Deterministic sync toggle must force prefetcher OFF even when prefetch = On.
        let dir = tempfile::TempDir::new().unwrap();
        let layout = ExpertPackLayout::new(
            "sync-test".to_string(),
            1,
            2,
            64,
            64,
            64,
            PackedBits::Four,
            vec![0],
        );
        layout.save(dir.path()).unwrap();
        std::fs::write(
            layout.layer_file_path(dir.path(), 0),
            vec![0u8; layout.expert_size * 2],
        )
        .unwrap();

        let off = OffloadedExperts::open_with_options(
            dir.path(),
            ExpertOffloadOptions {
                prefetch: ExpertPrefetchMode::On,
                deterministic_sync: true,
                request_scoped_mlock: true,
                hard_ram_cap_bytes: Some(1 << 30),
                cache_bytes: layout.expert_size * 2,
                ..ExpertOffloadOptions::default()
            },
        )
        .unwrap();
        assert!(
            !off.prefetch_enabled(),
            "deterministic_sync=true must disable background async prefetch"
        );
        assert!(off.stats().deterministic_sync);
    }

    #[test]
    fn int4_row_rans256_pmex_roundtrip_with_ghost_lfu_slru_telemetry() {
        use crate::pack_experts::{
            ExpertArchiveReader, ExpertArchiveWriter, PackFormat, decode_expert_matrix,
            encode_expert_matrix,
        };

        let dir = tempfile::TempDir::new().unwrap();
        let archive_path = dir.path().join("experts_rans.pmex");
        let (rows, cols) = (32usize, 64usize);
        let mut expected_matrices = Vec::new();
        let mut writer = ExpertArchiveWriter::create(&archive_path, "rans-moe-test").unwrap();

        for e in 0..4usize {
            let weights: Vec<f32> = (0..rows * cols)
                .map(|i| (((i + e * 17) as f32 * 0.11).sin()) * 0.75)
                .collect();
            let enc = encode_expert_matrix(&weights, rows, cols, PackFormat::Int4RowRans256, None)
                .expect("Int4RowRans256 encode");
            assert_eq!(enc.format, PackFormat::Int4RowRans256);
            let name = format!("layers.0.experts.{e}.gate");
            writer
                .add_block(
                    &name,
                    0,
                    e,
                    enc.format,
                    &enc.weights,
                    &enc.scales,
                    &enc.biases,
                )
                .expect("write .pmex");
            expected_matrices.push((name, enc));
        }
        writer.finish().expect("finish .pmex");

        let reader = ExpertArchiveReader::open(&archive_path).expect("open .pmex");
        reader.verify().expect("SHA-256 verify");

        // Stream decoded Int4RowRans256 experts through a bounded 2-slot Ghost-LFU-SLRU cache.
        let mut decoded_blobs = Vec::new();
        for (idx, (name, enc)) in expected_matrices.iter().enumerate() {
            let (packed_i4, s_bytes) = reader.read_rans_entry(name).expect("read_rans_entry");
            assert_eq!(s_bytes, enc.scales);
            let decoded = decode_expert_matrix(
                PackFormat::Int4Row,
                rows,
                cols,
                &packed_i4,
                &s_bytes,
                &[],
                None,
                None,
            )
            .expect("Int4Row decode from rANS");
            assert_eq!(decoded.len(), rows * cols);
            assert!(decoded.iter().all(|v| v.is_finite()));
            let raw_f32: Vec<u8> = decoded.iter().flat_map(|f| f.to_le_bytes()).collect();
            decoded_blobs.push((idx, raw_f32));
        }

        let elem_bytes = rows * cols * 4;
        let mut cache =
            ExpertCache::new(elem_bytes, elem_bytes * 2, ExpertCachePolicy::Slru, false)
                .expect("2-slot SLRU");
        let mut out = vec![0u8; elem_bytes];

        // Warm experts 0 and 1, touch 0 so it enters Protected, then evict 0 via burst 2,3.
        cache.insert(0, 0, &decoded_blobs[0].1);
        assert!(cache.try_copy_into(0, 0, &mut out));
        assert_eq!(out, decoded_blobs[0].1);
        cache.insert(0, 1, &decoded_blobs[1].1);
        cache.insert(0, 2, &decoded_blobs[2].1);
        cache.insert(0, 3, &decoded_blobs[3].1);
        // Re-admit evicted expert -> verify Ghost-LFU-SLRU telemetry triggers!
        let evicted_id = if !cache.contains(0, 0) { 0 } else { 1 };
        cache.insert(0, evicted_id, &decoded_blobs[evicted_id].1);
        assert!(cache.ghost_hits() >= 1);
        assert!(cache.try_copy_into(0, evicted_id, &mut out));
        assert_eq!(out, decoded_blobs[evicted_id].1);
    }
}
