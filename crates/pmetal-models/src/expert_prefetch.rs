//! Adaptive cache sizing, Markov routing prediction, and bounded async SSD prefetch for MoE.

use std::collections::HashMap;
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

/// Telemetry snapshot for [`AdaptiveExpertCacheController`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct AdaptiveCacheStats {
    pub budget_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub hit_rate: f64,
    pub bytes_streamed: u64,
    pub shrink_events: u64,
}

/// Dynamic memory-pressure controller for the host-RAM MoE expert cache.
pub struct AdaptiveExpertCacheController {
    setting: ExpertCacheSetting,
    working_set_bytes: u64,
    min_budget_bytes: u64,
    max_budget_bytes: u64,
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
            footprint_probe,
            stats: AdaptiveCacheStats {
                budget_bytes,
                ..AdaptiveCacheStats::default()
            },
        }
    }

    pub fn setting(&self) -> ExpertCacheSetting {
        self.setting
    }

    /// Recompute hot-expert RAM budget from live footprint vs working set (20% headroom floor).
    pub fn recommended_budget_bytes(&mut self) -> u64 {
        if let ExpertCacheSetting::FixedMb(mb) = self.setting {
            self.stats.budget_bytes =
                fixed_clamped(mb, self.min_budget_bytes, self.max_budget_bytes);
            return self.stats.budget_bytes;
        }
        if self.working_set_bytes == 0 || self.max_budget_bytes == 0 {
            self.stats.budget_bytes = 0;
            return 0;
        }
        let (safe_ceiling, low_pressure) = (
            scaled_pct(self.working_set_bytes, 80),
            scaled_pct(self.working_set_bytes, 65),
        );
        let (footprint, prev) = ((self.footprint_probe)(), self.stats.budget_bytes);
        if footprint > safe_ceiling {
            let drop_b = (footprint - safe_ceiling).max((prev / 8).max(1));
            let next = prev
                .saturating_sub(drop_b)
                .clamp(self.min_budget_bytes, self.max_budget_bytes);
            if next < prev {
                self.stats.shrink_events = self.stats.shrink_events.saturating_add(1);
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

/// Bounded first-order Markov predictor for `layer -> layer + 1` expert co-activation.
#[derive(Debug, Clone)]
pub struct MarkovExpertPredictor {
    max_layers: usize,
    max_sources: usize,
    max_targets: usize,
    transitions: HashMap<usize, HashMap<usize, HashMap<usize, u64>>>,
    last_active: HashMap<usize, Vec<usize>>,
    last_layer: Option<usize>,
}

impl Default for MarkovExpertPredictor {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkovExpertPredictor {
    pub fn new() -> Self {
        Self::with_bounds(256, 256, 16)
    }

    pub fn with_bounds(max_layers: usize, max_sources: usize, max_targets: usize) -> Self {
        Self {
            max_layers: max_layers.max(1),
            max_sources: max_sources.max(1),
            max_targets: max_targets.max(1),
            transitions: HashMap::new(),
            last_active: HashMap::new(),
            last_layer: None,
        }
    }

    /// Record active experts at `layer_idx`, updating `layer - 1 -> layer` transitions.
    pub fn record_route(&mut self, layer_idx: usize, active_experts: &[usize]) {
        let mut unique = Vec::with_capacity(active_experts.len().min(32));
        for &e in active_experts {
            if !unique.contains(&e) {
                unique.push(e);
            }
            if unique.len() >= 32 {
                break;
            }
        }
        if unique.is_empty() {
            return;
        }
        if let Some(prev_layer) = self.last_layer
            && prev_layer.checked_add(1) == Some(layer_idx)
            && let Some(prev_experts) = self.last_active.get(&prev_layer).cloned()
        {
            self.record_transition(prev_layer, &prev_experts, &unique);
        }
        if self.last_active.contains_key(&layer_idx) || self.last_active.len() < self.max_layers {
            self.last_active.insert(layer_idx, unique);
        }
        self.last_layer = Some(layer_idx);
    }

    fn record_transition(&mut self, src_layer: usize, srcs: &[usize], dsts: &[usize]) {
        if !self.transitions.contains_key(&src_layer) && self.transitions.len() >= self.max_layers {
            return;
        }
        let table = self.transitions.entry(src_layer).or_default();
        for &src in srcs {
            if !table.contains_key(&src)
                && table.len() >= self.max_sources
                && let Some(v) = table
                    .iter()
                    .min_by_key(|&(&id, t)| (t.values().copied().sum::<u64>(), id))
                    .map(|(&id, _)| id)
            {
                table.remove(&v);
            }
            let targets = table.entry(src).or_default();
            for &dst in dsts {
                if let Some(c) = targets.get_mut(&dst) {
                    *c = c.saturating_add(1);
                } else if targets.len() < self.max_targets {
                    targets.insert(dst, 1);
                } else if let Some((&v, &vc)) = targets
                    .iter()
                    .min_by_key(|&(&id, &c)| (c, std::cmp::Reverse(id)))
                {
                    if vc <= 1 {
                        targets.remove(&v);
                        targets.insert(dst, 1);
                    } else if let Some(e) = targets.get_mut(&v) {
                        *e = e.saturating_sub(1);
                    }
                }
            }
        }
    }

    /// Predict the `top_k` most likely active experts for `layer_idx + 1`.
    pub fn predict_next_layer(&self, layer_idx: usize, top_k: usize) -> Vec<usize> {
        self.last_active.get(&layer_idx).map_or_else(Vec::new, |a| {
            self.predict_next_layer_from(layer_idx, a, top_k)
        })
    }

    /// Predict the `top_k` next-layer experts conditioned on explicit `active_experts`.
    pub fn predict_next_layer_from(
        &self,
        layer_idx: usize,
        active_experts: &[usize],
        top_k: usize,
    ) -> Vec<usize> {
        let Some(table) = (top_k > 0)
            .then(|| self.transitions.get(&layer_idx))
            .flatten()
        else {
            return Vec::new();
        };
        let mut scores: HashMap<usize, u64> = HashMap::new();
        for targets in active_experts.iter().filter_map(|s| table.get(s)) {
            add_scores(&mut scores, targets);
        }
        if scores.is_empty() {
            for targets in table.values() {
                add_scores(&mut scores, targets);
            }
        }
        let mut ranked: Vec<(usize, u64)> = scores.into_iter().collect();
        ranked.sort_by_key(|&(e, s)| (std::cmp::Reverse(s), e));
        ranked.into_iter().take(top_k).map(|(e, _)| e).collect()
    }

    pub fn tracked_sources(&self, layer_idx: usize) -> usize {
        self.transitions.get(&layer_idx).map_or(0, HashMap::len)
    }
    pub fn tracked_transitions(&self, layer_idx: usize) -> usize {
        self.transitions
            .get(&layer_idx)
            .map_or(0, |m| m.values().map(HashMap::len).sum())
    }
}

fn add_scores(scores: &mut HashMap<usize, u64>, targets: &HashMap<usize, u64>) {
    for (&dst, &c) in targets {
        let entry = scores.entry(dst).or_insert(0);
        *entry = entry.saturating_add(c);
    }
}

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
}

type PrefetchLoader =
    Box<dyn FnOnce(usize, &[usize]) -> std::io::Result<PrefetchedExpertSlab> + Send>;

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

struct PrefetchSlots {
    slots: [SlotState; 2],
    next_generation: u64,
    next_slot: usize,
}

/// Bounded background MoE expert prefetcher with ping-pong slots and clean `Drop`.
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
        let (tx, rx) = mpsc::sync_channel::<PrefetchJob>(2);
        let init = PrefetchSlots {
            slots: [SlotState::Empty, SlotState::Empty],
            next_generation: 1,
            next_slot: 0,
        };
        let state = Arc::new((Mutex::new(init), Condvar::new()));
        let w_state = Arc::clone(&state);
        let worker = std::thread::Builder::new().name("expert-prefetch".into()).spawn(move || {
            while let Ok(job) = rx.recv() {
                let res = (!job.cancelled.load(Ordering::Acquire))
                    .then(|| {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (job.loader)(job.layer_idx, &job.experts)))
                            .ok().and_then(Result::ok).filter(|s| s.layer_idx == job.layer_idx)
                    })
                    .flatten();
                let mut g = w_state.0.lock().unwrap_or_else(PoisonError::into_inner);
                if matches!(&g.slots[job.slot], SlotState::InFlight { generation, cancelled, .. }
                    if *generation == job.generation && !cancelled.load(Ordering::Acquire))
                {
                    g.slots[job.slot] = res.map_or(SlotState::Empty, |slab| SlotState::Ready { slab });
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
        F: FnOnce(usize, &[usize]) -> std::io::Result<PrefetchedExpertSlab> + Send + 'static,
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
                    let s = g.next_slot % 2;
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
    fn markov_predictor_converges_and_bounds_memory() {
        let mut pred = MarkovExpertPredictor::with_bounds(4, 3, 2);
        for _ in 0..8 {
            pred.record_route(0, &[1, 2]);
            pred.record_route(1, &[5, 7]);
        }
        pred.record_route(0, &[1]);
        pred.record_route(1, &[9]);
        assert_eq!(pred.predict_next_layer_from(0, &[1, 2], 2), vec![5, 7]);
        assert_eq!(pred.predict_next_layer(0, 2), vec![5, 7]);
        for layer in 0..10 {
            for e in 0..32 {
                pred.record_route(layer, &[e]);
                pred.record_route(layer + 1, &[e + 100, e + 200, e + 300]);
            }
        }
        assert!(pred.transitions.len() <= 4);
        for layer in 0..10 {
            assert!(pred.tracked_sources(layer) <= 3 && pred.tracked_transitions(layer) <= 6);
        }
    }

    #[test]
    fn async_prefetcher_hit_miss_cancel_and_drop() {
        let pf = AsyncExpertPrefetcher::new().unwrap();
        assert!(pf.take_prefetched(3).is_none());
        assert!(
            pf.submit_prefetch(2, vec![4, 9], |l, ex| Ok(PrefetchedExpertSlab {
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
        assert!(pf.submit_prefetch(7, vec![1], move |l, ex| {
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
}
