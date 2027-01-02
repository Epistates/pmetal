//! Adaptive cache sizing, Markov routing prediction, and bounded async SSD prefetch for MoE.

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;

use serde::{Deserialize, Serialize};

use crate::offload_plan::HardwareProfile;

/// Minimum memory bandwidth (GB/s) for `Auto` async expert prefetch.
pub const MIN_AUTO_PREFETCH_BANDWIDTH_GBPS: f64 = 200.0;
/// Minimum measured SSD read throughput (GB/s) for `Auto` async expert prefetch.
pub const MIN_AUTO_PREFETCH_SSD_GBPS: f64 = 2.5;

/// Policy governing background asynchronous SSD prefetching for MoE experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertPrefetchMode {
    #[default]
    Auto,
    On,
    Off,
}

impl fmt::Display for ExpertPrefetchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        })
    }
}

impl FromStr for ExpertPrefetchMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            other => Err(format!(
                "unknown expert prefetch mode '{other}': expected auto, on, or off"
            )),
        }
    }
}

/// Enable async prefetch on `On`, disable on `Off`, and on `Auto` enable only when
/// `bandwidth_gbps >= 200.0 && ssd_read_gbps >= 2.5` (keeps M1 8 GB strictly serial).
pub fn resolve_expert_prefetch(mode: ExpertPrefetchMode, profile: &HardwareProfile) -> bool {
    match mode {
        ExpertPrefetchMode::Off => false,
        ExpertPrefetchMode::On => true,
        ExpertPrefetchMode::Auto => {
            profile.bandwidth_gbps.is_finite()
                && profile.bandwidth_gbps >= MIN_AUTO_PREFETCH_BANDWIDTH_GBPS
                && profile
                    .ssd_read_gbps
                    .is_some_and(|g| g.is_finite() && g >= MIN_AUTO_PREFETCH_SSD_GBPS)
        }
    }
}

/// Host RAM cache sizing setting for offloaded MoE experts (`auto` or fixed MiB).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertCacheSetting {
    #[default]
    Auto,
    FixedMb(usize),
}

impl ExpertCacheSetting {
    pub fn fixed_bytes(self) -> Option<usize> {
        match self {
            Self::Auto => None,
            Self::FixedMb(mb) => Some(mb.saturating_mul(1024 * 1024)),
        }
    }
}

impl fmt::Display for ExpertCacheSetting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::FixedMb(mb) => write!(f, "{mb}"),
        }
    }
}

impl FromStr for ExpertCacheSetting {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        t.parse::<usize>().map(Self::FixedMb).map_err(|_| {
            format!("invalid expert cache setting '{s}': expected 'auto' or MiB integer")
        })
    }
}

/// Callback returning the process's current physical memory footprint in bytes.
pub type MemoryFootprintProbe = Box<dyn Fn() -> u64 + Send + Sync>;

/// Default OS physical footprint probe backed by `pmetal_runtime::memory`.
pub fn default_phys_footprint_bytes() -> u64 {
    pmetal_runtime::memory::get_process_footprint().0
}

/// Safe memory-compressor ceiling percentage (Apple Silicon unified-memory knee:
/// staying at `<= 85%` of system RAM keeps macOS memory compressor quiet and
/// prevents compressor CPU load from stealing Metal GPU clock headroom).
pub const SAFE_COMPRESSOR_CEILING_PCT: u64 = 85;

/// Telemetry snapshot for [`AdaptiveExpertCacheController`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct AdaptiveCacheStats {
    pub budget_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub hit_rate: f64,
    pub bytes_streamed: u64,
    pub shrink_events: u64,
    /// Shrinks triggered specifically by hard RAM cap or swap-growth enforcement.
    #[serde(default)]
    pub swap_guard_shrinks: u64,
    /// Most recently observed process `phys_footprint` in bytes.
    #[serde(default)]
    pub last_phys_footprint_bytes: u64,
}

/// Dynamic memory-pressure controller for the host-RAM MoE expert cache.
pub struct AdaptiveExpertCacheController {
    setting: ExpertCacheSetting,
    working_set_bytes: u64,
    min_budget_bytes: u64,
    max_budget_bytes: u64,
    hard_ram_cap_bytes: Option<u64>,
    footprint_probe: MemoryFootprintProbe,
    stats: AdaptiveCacheStats,
}

impl fmt::Debug for AdaptiveExpertCacheController {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdaptiveExpertCacheController")
            .field("setting", &self.setting)
            .field("stats", &self.stats)
            .finish()
    }
}

impl AdaptiveExpertCacheController {
    pub fn new(
        setting: ExpertCacheSetting,
        working_set_bytes: u64,
        min_budget_bytes: u64,
        max_budget_bytes: u64,
    ) -> Self {
        Self::with_footprint_probe(
            setting,
            working_set_bytes,
            min_budget_bytes,
            max_budget_bytes,
            Box::new(default_phys_footprint_bytes),
        )
    }

    pub fn with_footprint_probe(
        setting: ExpertCacheSetting,
        working_set_bytes: u64,
        min_budget_bytes: u64,
        max_budget_bytes: u64,
        footprint_probe: MemoryFootprintProbe,
    ) -> Self {
        let min_b = min_budget_bytes.min(max_budget_bytes);
        let budget_bytes = match setting {
            ExpertCacheSetting::FixedMb(mb) => fixed_clamped(mb, min_b, max_budget_bytes),
            ExpertCacheSetting::Auto if working_set_bytes == 0 || max_budget_bytes == 0 => 0,
            ExpertCacheSetting::Auto => {
                (scaled_pct(working_set_bytes, 80).saturating_sub(footprint_probe()) / 2)
                    .clamp(min_b, max_budget_bytes)
            }
        };
        Self {
            setting,
            working_set_bytes,
            min_budget_bytes: min_b,
            max_budget_bytes,
            hard_ram_cap_bytes: None,
            footprint_probe,
            stats: AdaptiveCacheStats {
                budget_bytes,
                ..AdaptiveCacheStats::default()
            },
        }
    }

    /// Enforce an explicit hard Mach `phys_footprint` cap (e.g. `23.2 GiB` or
    /// `85%` of unified RAM) so the expert cache shrinks aggressively before
    /// macOS memory compression or swap begins.
    pub fn with_hard_ram_cap(mut self, cap_bytes: Option<u64>) -> Self {
        self.hard_ram_cap_bytes = cap_bytes.filter(|&c| c > 0);
        self
    }

    /// Update the hard `phys_footprint` cap at runtime.
    pub fn set_hard_ram_cap(&mut self, cap_bytes: Option<u64>) {
        self.hard_ram_cap_bytes = cap_bytes.filter(|&c| c > 0);
    }

    /// Currently configured hard RAM cap in bytes, if any.
    pub fn hard_ram_cap_bytes(&self) -> Option<u64> {
        self.hard_ram_cap_bytes
    }

    pub fn setting(&self) -> ExpertCacheSetting {
        self.setting
    }

    /// Recompute hot-expert RAM budget from live `phys_footprint` vs working set
    /// (20% headroom floor, or tighter `hard_ram_cap_bytes` when configured) and
    /// an optional `swap_growth_detected` signal for `0 B` swap enforcement.
    pub fn recommended_budget_bytes_with_swap_guard(&mut self, swap_growth_detected: bool) -> u64 {
        let footprint = (self.footprint_probe)();
        self.stats.last_phys_footprint_bytes = footprint;

        if let ExpertCacheSetting::FixedMb(mb) = self.setting {
            let mut fixed = fixed_clamped(mb, self.min_budget_bytes, self.max_budget_bytes);
            if swap_growth_detected || self.hard_ram_cap_bytes.is_some_and(|cap| footprint > cap) {
                let overshoot = self.hard_ram_cap_bytes.map_or(fixed / 4, |cap| {
                    footprint.saturating_sub(cap).max(fixed / 4)
                });
                fixed = fixed
                    .saturating_sub(overshoot)
                    .clamp(self.min_budget_bytes, self.max_budget_bytes);
                if fixed < self.stats.budget_bytes {
                    self.stats.shrink_events = self.stats.shrink_events.saturating_add(1);
                    self.stats.swap_guard_shrinks = self.stats.swap_guard_shrinks.saturating_add(1);
                }
            }
            self.stats.budget_bytes = fixed;
            return self.stats.budget_bytes;
        }
        if self.working_set_bytes == 0 || self.max_budget_bytes == 0 {
            self.stats.budget_bytes = 0;
            return 0;
        }
        let default_ceiling = scaled_pct(self.working_set_bytes, 80);
        let safe_ceiling = match self.hard_ram_cap_bytes {
            Some(cap) => default_ceiling.min(cap),
            None => default_ceiling,
        };
        let low_pressure = scaled_pct(safe_ceiling, 81);
        let prev = self.stats.budget_bytes;
        if swap_growth_detected || footprint > safe_ceiling {
            let overshoot = footprint.saturating_sub(safe_ceiling);
            let floor_drop = if swap_growth_detected {
                (prev / 4).max(1)
            } else {
                (prev / 8).max(1)
            };
            let drop_b = overshoot.max(floor_drop);
            let next = prev
                .saturating_sub(drop_b)
                .clamp(self.min_budget_bytes, self.max_budget_bytes);
            if next < prev {
                self.stats.shrink_events = self.stats.shrink_events.saturating_add(1);
                if swap_growth_detected
                    || self.hard_ram_cap_bytes.is_some_and(|cap| footprint > cap)
                {
                    self.stats.swap_guard_shrinks = self.stats.swap_guard_shrinks.saturating_add(1);
                }
            }
            self.stats.budget_bytes = next;
        } else if footprint <= low_pressure {
            let cap = prev
                .saturating_add(safe_ceiling.saturating_sub(footprint))
                .min(self.max_budget_bytes);
            if cap > prev {
                self.stats.budget_bytes = prev
                    .saturating_add((cap - prev).div_ceil(4))
                    .min(cap)
                    .clamp(self.min_budget_bytes, self.max_budget_bytes);
            }
        }
        self.stats.budget_bytes
    }

    /// Recompute hot-expert RAM budget from live footprint vs working set (20% headroom floor).
    pub fn recommended_budget_bytes(&mut self) -> u64 {
        self.recommended_budget_bytes_with_swap_guard(false)
    }

    pub fn record_access(&mut self, hit: bool, bytes_streamed: u64) {
        if hit {
            self.stats.hits = self.stats.hits.saturating_add(1);
        } else {
            self.stats.misses = self.stats.misses.saturating_add(1);
        }
        self.stats.bytes_streamed = self.stats.bytes_streamed.saturating_add(bytes_streamed);
    }

    pub fn snapshot(&self) -> AdaptiveCacheStats {
        let total = self.stats.hits.saturating_add(self.stats.misses);
        let hit_rate = if total == 0 {
            0.0
        } else {
            self.stats.hits as f64 / total as f64
        };
        AdaptiveCacheStats {
            hit_rate,
            ..self.stats
        }
    }
}

fn fixed_clamped(mb: usize, min_b: u64, max_b: u64) -> u64 {
    if mb == 0 {
        0
    } else {
        (mb as u64).saturating_mul(1024 * 1024).clamp(min_b, max_b)
    }
}

fn scaled_pct(value: u64, pct: u64) -> u64 {
    ((u128::from(value) * u128::from(pct)) / 100) as u64
}

pub use crate::expert_markov::MarkovExpertPredictor;

/// Completed prefetched expert payload for a single MoE layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefetchedExpertSlab {
    pub layer_idx: usize,
    pub experts: Vec<usize>,
    pub expert_size: usize,
    pub bytes: Vec<u8>,
}

impl PrefetchedExpertSlab {
    pub fn expert_slice(&self, expert_idx: usize) -> Option<&[u8]> {
        let pos = self.experts.iter().position(|&e| e == expert_idx)?;
        let start = pos.checked_mul(self.expert_size)?;
        self.bytes.get(start..start.checked_add(self.expert_size)?)
    }

    pub fn contains_all(&self, needed: &[usize]) -> bool {
        needed.iter().all(|e| self.experts.contains(e))
    }

    /// Issue a safe `madvise(MADV_WILLNEED)` hint covering this slab's payload.
    pub fn advise_willneed(&self) -> bool {
        crate::expert_policy_expected::madvise_willneed_slice(&self.bytes)
    }
}

type PrefetchLoader =
    Box<dyn FnOnce(usize, &[usize], &AtomicBool) -> std::io::Result<PrefetchedExpertSlab> + Send>;

struct PrefetchJob {
    slot: usize,
    generation: u64,
    layer_idx: usize,
    experts: Vec<usize>,
    cancelled: Arc<AtomicBool>,
    loader: PrefetchLoader,
}

enum SlotState {
    Empty,
    InFlight {
        generation: u64,
        layer_idx: usize,
        expert_count: usize,
        cancelled: Arc<AtomicBool>,
    },
    Ready {
        slab: PrefetchedExpertSlab,
    },
}

/// Maximum concurrent prefetch slots in [`AsyncExpertPrefetcher`] (LES 2.0
/// cross-layer lookahead depth 4–8).
pub const MAX_PREFETCH_SLOTS: usize = 8;

/// Default cross-layer router lookahead depth for LES 2.0.
pub const DEFAULT_LOOKAHEAD_DEPTH: usize = 4;

/// Choose an adaptive lookahead depth in `[4, 8]` based on late-read ratio and
/// measured SSD bandwidth.
pub fn adaptive_lookahead_depth(
    base_depth: usize,
    late_bytes: u64,
    served_bytes: u64,
    ssd_read_gbps: Option<f64>,
) -> usize {
    let mut depth = base_depth.clamp(DEFAULT_LOOKAHEAD_DEPTH, MAX_PREFETCH_SLOTS);
    if ssd_read_gbps.is_some_and(|g| g.is_finite() && g < 4.0) {
        depth = depth.max(6);
    }
    let total = late_bytes.saturating_add(served_bytes);
    if total > 0 && (late_bytes as f64 / total as f64) > 0.25 {
        depth = depth.saturating_add(2);
    }
    depth.clamp(DEFAULT_LOOKAHEAD_DEPTH, MAX_PREFETCH_SLOTS)
}

/// CPU-side cross-layer router lookahead predictor for LES 2.0.
///
/// Stores each sparse MoE layer's router projection `[num_experts, hidden_size]`
/// in f32 so the prefetcher can score downstream layers `L+1..L+D` directly from
/// the current layer's evaluated hidden state without touching the MLX graph.
#[derive(Debug, Default)]
pub struct RouterLookaheadTable {
    layers: std::collections::BTreeMap<usize, RouterLayerWeights>,
    order: Vec<usize>,
}

#[derive(Debug, Clone)]
struct RouterLayerWeights {
    num_experts: usize,
    hidden_size: usize,
    weights_f32: Vec<f32>,
}

impl RouterLookaheadTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Register `[num_experts, hidden_size]` row-major router weights for `layer_idx`.
    pub fn register_layer(
        &mut self,
        layer_idx: usize,
        num_experts: usize,
        hidden_size: usize,
        weights_f32: Vec<f32>,
    ) {
        if num_experts == 0
            || hidden_size == 0
            || weights_f32.len() != num_experts.saturating_mul(hidden_size)
        {
            return;
        }
        self.layers.insert(
            layer_idx,
            RouterLayerWeights {
                num_experts,
                hidden_size,
                weights_f32,
            },
        );
        if !self.order.contains(&layer_idx) {
            self.order.push(layer_idx);
            self.order.sort_unstable();
        }
    }

    /// Predict top-`top_k` expert IDs for up to `depth` downstream MoE layers
    /// strictly after `current_layer`.
    pub fn predict_lookahead(
        &self,
        current_layer: usize,
        hidden_f32: &[f32],
        top_k: usize,
        depth: usize,
        markov_prior: Option<&[(usize, Vec<usize>)]>,
    ) -> Vec<(usize, Vec<usize>)> {
        if top_k == 0 || hidden_f32.is_empty() || self.order.is_empty() {
            return Vec::new();
        }
        let max_depth = depth.clamp(1, MAX_PREFETCH_SLOTS);
        let Some(pos) = self.order.iter().position(|&l| l == current_layer) else {
            return Vec::new();
        };
        let mut results = Vec::new();
        for &target_layer in self.order.iter().skip(pos + 1).take(max_depth) {
            let Some(lw) = self.layers.get(&target_layer) else {
                continue;
            };
            if hidden_f32.len() != lw.hidden_size {
                continue;
            }
            let mut scores = Vec::with_capacity(lw.num_experts);
            for e in 0..lw.num_experts {
                let row = &lw.weights_f32[e * lw.hidden_size..(e + 1) * lw.hidden_size];
                let mut acc = 0.0f32;
                for (&x, &w) in hidden_f32.iter().zip(row.iter()) {
                    acc += x * w;
                }
                scores.push(acc);
            }
            if let Some(priors) = markov_prior
                && let Some((_, prior_experts)) = priors.iter().find(|(l, _)| *l == target_layer)
                && !scores.is_empty()
            {
                let mean = scores.iter().sum::<f32>() / scores.len() as f32;
                let var = scores.iter().map(|s| (s - mean) * (s - mean)).sum::<f32>()
                    / scores.len() as f32;
                let boost = 0.15 * var.sqrt().max(1e-6);
                for &pe in prior_experts {
                    if let Some(s) = scores.get_mut(pe) {
                        *s += boost;
                    }
                }
            }
            let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
            ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let k = top_k.min(ranked.len());
            let picked: Vec<usize> = ranked.into_iter().take(k).map(|(e, _)| e).collect();
            results.push((target_layer, picked));
        }
        results
    }
}

/// Cross-frame / cross-step decode-expert pinning tracker for LES 2.0.
#[derive(Debug)]
pub struct HotExpertPinner {
    scores: std::collections::HashMap<(usize, usize), f32>,
    max_entries: usize,
    decode_steps_since_sync: usize,
}

impl Default for HotExpertPinner {
    fn default() -> Self {
        Self::new(4096)
    }
}

impl HotExpertPinner {
    const DECAY: f32 = 0.96;

    pub fn new(max_entries: usize) -> Self {
        Self {
            scores: std::collections::HashMap::new(),
            max_entries: max_entries.max(64),
            decode_steps_since_sync: 0,
        }
    }

    /// Decay existing activation scores for `layer_idx` and bump `experts` by `1.0`.
    /// Returns `true` when the caller should sync desired pins into `ExpertCache`.
    pub fn record_decode_experts(&mut self, layer_idx: usize, experts: &[usize]) -> bool {
        for (&(l, _), score) in &mut self.scores {
            if l == layer_idx {
                *score *= Self::DECAY;
            }
        }
        for &e in experts {
            let entry = self.scores.entry((layer_idx, e)).or_insert(0.0);
            *entry += 1.0;
        }
        if self.scores.len() > self.max_entries {
            self.scores.retain(|_, s| *s >= 0.05);
            if self.scores.len() > self.max_entries {
                let mut entries: Vec<((usize, usize), f32)> = self.scores.drain().collect();
                entries.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                entries.truncate(self.max_entries);
                self.scores = entries.into_iter().collect();
            }
        }
        self.decode_steps_since_sync = self.decode_steps_since_sync.saturating_add(1);
        if self.decode_steps_since_sync >= 8 {
            self.decode_steps_since_sync = 0;
            true
        } else {
            false
        }
    }

    /// Return up to `max_pins` hottest `(layer_idx, expert_idx)` pairs above `min_score`.
    pub fn desired_pins(&self, max_pins: usize, min_score: f32) -> Vec<(usize, usize)> {
        if max_pins == 0 {
            return Vec::new();
        }
        let mut ranked: Vec<((usize, usize), f32)> = self
            .scores
            .iter()
            .filter(|&(_, &score)| score >= min_score)
            .map(|(&k, &s)| (k, s))
            .collect();
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(max_pins);
        ranked.into_iter().map(|(k, _)| k).collect()
    }
}

struct PrefetchSlots {
    slots: [SlotState; MAX_PREFETCH_SLOTS],
    next_generation: u64,
    next_slot: usize,
}

/// Bounded background MoE expert prefetcher with up to 8 lookahead slots and clean `Drop`.
pub struct AsyncExpertPrefetcher {
    tx: Mutex<Option<mpsc::SyncSender<PrefetchJob>>>,
    state: Arc<(Mutex<PrefetchSlots>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl fmt::Debug for AsyncExpertPrefetcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncExpertPrefetcher")
            .field("active_worker", &self.worker.is_some())
            .finish()
    }
}

impl AsyncExpertPrefetcher {
    /// Spawn the bounded background prefetch worker thread.
    pub fn new() -> std::io::Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<PrefetchJob>(MAX_PREFETCH_SLOTS);
        let init = PrefetchSlots {
            slots: std::array::from_fn(|_| SlotState::Empty),
            next_generation: 1,
            next_slot: 0,
        };
        let state = Arc::new((Mutex::new(init), Condvar::new()));
        let w_state = Arc::clone(&state);
        let worker = std::thread::Builder::new().name("expert-prefetch".into()).spawn(move || {
            #[cfg(target_os = "macos")]
            {
                // SAFETY: Setting QOS_CLASS_UTILITY on this background prefetch thread
                // has no memory safety preconditions and keeps speculative SSD reads
                // from stealing SoC power/clock headroom from Metal GPU decode kernels
                // (passive SoC discipline).
                #[allow(unsafe_code)]
                unsafe {
                    libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0);
                }
            }
            while let Ok(job) = rx.recv() {
                let res = (!job.cancelled.load(Ordering::Acquire))
                    .then(|| {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            (job.loader)(job.layer_idx, &job.experts, &job.cancelled)
                        }))
                        .ok()
                        .and_then(Result::ok)
                        .filter(|s| s.layer_idx == job.layer_idx)
                    })
                    .flatten();
                let mut g = w_state.0.lock().unwrap_or_else(PoisonError::into_inner);
                if matches!(&g.slots[job.slot], SlotState::InFlight { generation, cancelled, .. }
                    if *generation == job.generation && !cancelled.load(Ordering::Acquire))
                {
                    g.slots[job.slot] = res.map_or(SlotState::Empty, |slab| {
                        let _ = slab.advise_willneed();
                        SlotState::Ready { slab }
                    });
                }
                w_state.1.notify_all();
            }
        })?;
        Ok(Self {
            tx: Mutex::new(Some(tx)),
            state,
            worker: Some(worker),
        })
    }

    /// Submit a non-blocking prefetch request into the ping-pong slot pair.
    pub fn submit_prefetch<F>(&self, layer_idx: usize, experts: Vec<usize>, loader: F) -> bool
    where
        F: FnOnce(usize, &[usize], &AtomicBool) -> std::io::Result<PrefetchedExpertSlab>
            + Send
            + 'static,
    {
        if experts.is_empty() {
            return false;
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        let (slot, generation) = {
            let mut g = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            let generation = g.next_generation;
            g.next_generation = generation.saturating_add(1);
            let slot = g
                .slots
                .iter()
                .position(|s| {
                    matches!(s, SlotState::InFlight { layer_idx: l, .. } if *l == layer_idx)
                        || matches!(s, SlotState::Ready { slab } if slab.layer_idx == layer_idx)
                })
                .or_else(|| g.slots.iter().position(|s| matches!(s, SlotState::Empty)))
                .unwrap_or_else(|| {
                    let s = g.next_slot % MAX_PREFETCH_SLOTS;
                    g.next_slot = g.next_slot.wrapping_add(1);
                    s
                });
            if let SlotState::InFlight {
                cancelled: ref c, ..
            } = g.slots[slot]
            {
                c.store(true, Ordering::Release);
            }
            g.slots[slot] = SlotState::InFlight {
                generation,
                layer_idx,
                expert_count: experts.len(),
                cancelled: Arc::clone(&cancelled),
            };
            self.state.1.notify_all();
            (slot, generation)
        };
        let job = PrefetchJob {
            slot,
            generation,
            layer_idx,
            experts,
            cancelled,
            loader: Box::new(loader),
        };
        let sent = self
            .tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .is_some_and(|tx| tx.try_send(job).is_ok());
        if !sent {
            let mut g = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            if matches!(&g.slots[slot], SlotState::InFlight { generation: cur, .. } if *cur == generation)
            {
                g.slots[slot] = SlotState::Empty;
                self.state.1.notify_all();
            }
        }
        sent
    }

    /// A demand read is due. Consume a completed prediction or invalidate
    /// a late one atomically. A cancelled worker cannot publish stale data
    /// into a reused slot. The loader does I/O outside this critical section.
    pub fn take_ready(&self, layer_idx: usize) -> Option<PrefetchedExpertSlab> {
        self.take_at_demand(layer_idx).0
    }

    /// Also return how many scheduled experts missed their demand deadline.
    pub(crate) fn take_at_demand(&self, layer_idx: usize) -> (Option<PrefetchedExpertSlab>, usize) {
        let mut g = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        for slot in &mut g.slots {
            match slot {
                SlotState::Ready { slab } if slab.layer_idx == layer_idx => {
                    if let SlotState::Ready { slab } = std::mem::replace(slot, SlotState::Empty) {
                        return (Some(slab), 0);
                    }
                }
                SlotState::InFlight {
                    layer_idx: l,
                    cancelled,
                    expert_count,
                    ..
                } if *l == layer_idx => {
                    let late = *expert_count;
                    cancelled.store(true, Ordering::Release);
                    *slot = SlotState::Empty;
                    self.state.1.notify_all();
                    return (None, late);
                }
                _ => {}
            }
        }
        (None, 0)
    }

    /// Take a prefetched slab for `layer_idx`, awaiting an in-flight match or returning `None`.
    pub fn take_prefetched(&self, layer_idx: usize) -> Option<PrefetchedExpertSlab> {
        let mut g = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            for slot in &mut g.slots {
                if matches!(slot, SlotState::Ready { slab } if slab.layer_idx == layer_idx)
                    && let SlotState::Ready { slab } = std::mem::replace(slot, SlotState::Empty)
                {
                    return Some(slab);
                }
            }
            let pending = g.slots.iter().any(|s| {
                matches!(s, SlotState::InFlight { layer_idx: l, cancelled, .. } if *l == layer_idx && !cancelled.load(Ordering::Acquire))
            });
            if !pending {
                return None;
            }
            g = self.state.1.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
    }

    pub fn cancel_layer(&self, layer_idx: usize) {
        self.cancel_matching(Some(layer_idx));
    }
    pub fn cancel_all(&self) {
        self.cancel_matching(None);
    }

    /// True when any slot holds a ready slab or non-cancelled in-flight job for `layer_idx`.
    pub fn has_layer(&self, layer_idx: usize) -> bool {
        let g = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        g.slots.iter().any(|slot| match slot {
            SlotState::Ready { slab } => slab.layer_idx == layer_idx,
            SlotState::InFlight {
                layer_idx: l,
                cancelled,
                ..
            } => *l == layer_idx && !cancelled.load(Ordering::Acquire),
            SlotState::Empty => false,
        })
    }

    /// Cancel and drop any prefetched slots strictly behind `current_layer`,
    /// preserving wrap-around prefetches when moving from the end back to layer 0.
    pub fn evict_passed_layers(&self, current_layer: usize) {
        if current_layer == 0 {
            return;
        }
        let mut g = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut changed = false;
        for slot in &mut g.slots {
            let stale = match slot {
                SlotState::Ready { slab } => slab.layer_idx < current_layer,
                SlotState::InFlight {
                    layer_idx,
                    cancelled,
                    ..
                } if *layer_idx < current_layer => {
                    cancelled.store(true, Ordering::Release);
                    true
                }
                _ => false,
            };
            if stale {
                *slot = SlotState::Empty;
                changed = true;
            }
        }
        if changed {
            self.state.1.notify_all();
        }
    }

    fn cancel_matching(&self, target: Option<usize>) {
        let mut g = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        for slot in &mut g.slots {
            let hit = match slot {
                SlotState::InFlight {
                    layer_idx,
                    cancelled,
                    ..
                } if target.is_none_or(|t| t == *layer_idx) => {
                    cancelled.store(true, Ordering::Release);
                    true
                }
                SlotState::Ready { slab } if target.is_none_or(|t| t == slab.layer_idx) => true,
                _ => false,
            };
            if hit {
                *slot = SlotState::Empty;
            }
        }
        self.state.1.notify_all();
    }
}

impl Drop for AsyncExpertPrefetcher {
    fn drop(&mut self) {
        self.cancel_all();
        let _ = self
            .tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Barrier, atomic::AtomicU64};

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn resolve_expert_prefetch_matrix() {
        let m1 = HardwareProfile {
            working_set_bytes: 8 * GIB,
            bandwidth_gbps: 68.25,
            ssd_read_gbps: Some(2.8),
        };
        let m4 = HardwareProfile {
            working_set_bytes: 128 * GIB,
            bandwidth_gbps: 546.0,
            ssd_read_gbps: Some(4.0),
        };
        assert!(!resolve_expert_prefetch(ExpertPrefetchMode::Auto, &m1));
        assert!(resolve_expert_prefetch(ExpertPrefetchMode::Auto, &m4));
        assert!(!resolve_expert_prefetch(
            ExpertPrefetchMode::Auto,
            &HardwareProfile {
                ssd_read_gbps: Some(1.2),
                ..m4.clone()
            }
        ));
        assert!(!resolve_expert_prefetch(
            ExpertPrefetchMode::Auto,
            &HardwareProfile {
                ssd_read_gbps: None,
                ..m4.clone()
            }
        ));
        assert!(resolve_expert_prefetch(ExpertPrefetchMode::On, &m1));
        assert!(!resolve_expert_prefetch(ExpertPrefetchMode::Off, &m4));
        assert_eq!(
            "auto".parse::<ExpertPrefetchMode>().unwrap(),
            ExpertPrefetchMode::Auto
        );
        assert_eq!(
            "2048".parse::<ExpertCacheSetting>().unwrap(),
            ExpertCacheSetting::FixedMb(2048)
        );
        assert!("bogus".parse::<ExpertPrefetchMode>().is_err());
    }

    #[test]
    fn adaptive_controller_shrinks_under_pressure_and_regrows() {
        let fp = Arc::new(AtomicU64::new(2 * GIB));
        let p = Arc::clone(&fp);
        let mut c = AdaptiveExpertCacheController::with_footprint_probe(
            ExpertCacheSetting::Auto,
            8 * GIB,
            128 * MIB,
            4 * GIB,
            Box::new(move || p.load(Ordering::Relaxed)),
        );
        let init = c.recommended_budget_bytes();
        fp.store(7 * GIB, Ordering::Relaxed);
        let s1 = c.recommended_budget_bytes();
        fp.store(8 * GIB, Ordering::Relaxed);
        let s2 = c.recommended_budget_bytes();
        assert!(init >= 128 * MIB && s1 < init && s2 <= s1 && s2 >= 128 * MIB);
        fp.store(2 * GIB, Ordering::Relaxed);
        let (g1, g2) = (c.recommended_budget_bytes(), c.recommended_budget_bytes());
        assert!(g1 > s2 && g2 >= g1 && g2 <= 4 * GIB);
        c.record_access(true, 0);
        c.record_access(true, 0);
        c.record_access(false, 4096);
        let s = c.snapshot();
        assert_eq!((s.hits, s.misses, s.bytes_streamed), (2, 1, 4096));
        assert!((s.hit_rate - 2.0 / 3.0).abs() < 1e-6 && s.shrink_events >= 1);
    }

    #[test]
    fn async_prefetcher_hit_miss_cancel_and_drop() {
        let pf = AsyncExpertPrefetcher::new().unwrap();
        assert!(pf.take_prefetched(3).is_none());
        assert!(
            pf.submit_prefetch(2, vec![4, 9], |l, ex, _| Ok(PrefetchedExpertSlab {
                layer_idx: l,
                experts: ex.to_vec(),
                expert_size: 8,
                bytes: ex.iter().flat_map(|&e| [e as u8; 8]).collect(),
            }))
        );
        assert!(pf.take_prefetched(5).is_none());
        let slab = pf.take_prefetched(2).expect("hit");
        assert_eq!(
            (slab.expert_slice(4), slab.expert_slice(9)),
            (Some(&[4u8; 8][..]), Some(&[9u8; 8][..]))
        );
        assert!(slab.contains_all(&[4, 9]) && pf.take_prefetched(2).is_none());
        let (started, release) = (Arc::new(Barrier::new(2)), Arc::new(Barrier::new(2)));
        let (s_bg, r_bg) = (Arc::clone(&started), Arc::clone(&release));
        assert!(pf.submit_prefetch(7, vec![1], move |l, ex, _| {
            s_bg.wait();
            r_bg.wait();
            Ok(PrefetchedExpertSlab {
                layer_idx: l,
                experts: ex.to_vec(),
                expert_size: 4,
                bytes: vec![7u8; 4],
            })
        }));
        started.wait();
        assert_eq!(pf.take_at_demand(7).1, 1);
        release.wait();
        assert!(pf.take_prefetched(7).is_none());
        drop(pf);
    }

    #[test]
    fn async_prefetcher_cooperatively_cancels_remaining_expert_reads() {
        let pf = AsyncExpertPrefetcher::new().unwrap();
        let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        let reads_bg = Arc::clone(&reads);
        let s_bg = Arc::clone(&started);
        let r_bg = Arc::clone(&release);
        let experts: Vec<usize> = (0..16).collect();
        assert!(
            pf.submit_prefetch(9, experts, move |layer_idx, ex, cancelled| {
                let mut bytes = Vec::with_capacity(ex.len() * 4);
                for (i, &e) in ex.iter().enumerate() {
                    if cancelled.load(Ordering::Acquire) {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::Interrupted,
                            "prefetch cancelled",
                        ));
                    }
                    reads_bg.fetch_add(1, Ordering::Relaxed);
                    bytes.extend_from_slice(&(e as u32).to_le_bytes());
                    if i == 1 {
                        s_bg.wait();
                        r_bg.wait();
                    }
                }
                Ok(PrefetchedExpertSlab {
                    layer_idx,
                    experts: ex.to_vec(),
                    expert_size: 4,
                    bytes,
                })
            })
        );

        started.wait();
        let (slab, late) = pf.take_at_demand(9);
        assert!(slab.is_none());
        assert_eq!(late, 16);
        release.wait();
        drop(pf);

        assert_eq!(reads.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn les2_eight_slots_dedup_and_evict_passed_layers() {
        let pf = AsyncExpertPrefetcher::new().unwrap();
        for l in 1..=8 {
            assert!(
                pf.submit_prefetch(l, vec![l], |layer, ex, _| Ok(PrefetchedExpertSlab {
                    layer_idx: layer,
                    experts: ex.to_vec(),
                    expert_size: 4,
                    bytes: vec![layer as u8; 4],
                }))
            );
        }
        // Wait briefly for worker to finish all 8 jobs.
        for l in 1..=8 {
            let _ = pf.has_layer(l);
        }
        assert!(pf.has_layer(1));
        assert!(pf.has_layer(8));
        pf.evict_passed_layers(5);
        for l in 1..5 {
            assert!(!pf.has_layer(l), "layer {l} should be evicted");
        }
        for l in 5..=8 {
            assert!(pf.has_layer(l), "layer {l} should remain");
        }
    }

    #[test]
    fn router_lookahead_and_adaptive_depth_and_hot_pinner() {
        let mut table = RouterLookaheadTable::new();
        // Layer 0 -> 1 -> 2, hidden_size = 2, num_experts = 4
        table.register_layer(0, 4, 2, vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0]);
        table.register_layer(1, 4, 2, vec![0.1, 0.0, 0.0, 0.2, 2.0, 0.0, 0.0, 1.0]);
        table.register_layer(2, 4, 2, vec![0.0, 3.0, 1.0, 0.0, -1.0, 0.0, 0.0, -2.0]);
        let preds = table.predict_lookahead(0, &[1.0, 0.5], 2, 4, None);
        assert_eq!(preds.len(), 2);
        assert_eq!(preds[0], (1, vec![2, 3]));
        assert_eq!(preds[1], (2, vec![0, 1]));

        assert_eq!(adaptive_lookahead_depth(4, 0, 100, Some(6.0)), 4);
        assert_eq!(adaptive_lookahead_depth(4, 0, 100, Some(2.5)), 6);
        assert_eq!(adaptive_lookahead_depth(4, 50, 100, Some(2.5)), 8);

        let mut pinner = HotExpertPinner::new(64);
        for _ in 0..4 {
            pinner.record_decode_experts(0, &[1, 3]);
        }
        pinner.record_decode_experts(0, &[2]);
        let pins = pinner.desired_pins(2, 2.0);
        assert_eq!(pins.len(), 2);
        assert!(pins.contains(&(0, 1)) && pins.contains(&(0, 3)));
    }

    #[test]
    fn adaptive_controller_enforces_hard_ram_cap_and_zero_swap_guard() {
        use std::sync::atomic::AtomicU64;
        let footprint = Arc::new(AtomicU64::new(10 << 30));
        let probe_fp = Arc::clone(&footprint);
        let mut ctrl = AdaptiveExpertCacheController::with_footprint_probe(
            ExpertCacheSetting::Auto,
            64 << 30,
            256 << 20,
            24 << 30,
            Box::new(move || probe_fp.load(Ordering::Relaxed)),
        )
        .with_hard_ram_cap(Some(23 << 30));

        assert_eq!(ctrl.hard_ram_cap_bytes(), Some(23 << 30));
        let initial = ctrl.snapshot().budget_bytes;
        assert!(initial > (1 << 30));

        // Exceeding hard RAM cap triggers swap_guard_shrinks immediately!
        footprint.store(25 << 30, Ordering::Relaxed);
        let shrunk = ctrl.recommended_budget_bytes_with_swap_guard(false);
        assert!(shrunk < initial);
        assert_eq!(ctrl.snapshot().swap_guard_shrinks, 1);
        assert_eq!(ctrl.snapshot().last_phys_footprint_bytes, 25 << 30);

        // Swap growth detected even below cap shrinks aggressively by >= 25%!
        footprint.store(18 << 30, Ordering::Relaxed);
        let shrunk2 = ctrl.recommended_budget_bytes_with_swap_guard(true);
        assert!(shrunk2 < shrunk);
        assert_eq!(ctrl.snapshot().swap_guard_shrinks, 2);
    }
}
