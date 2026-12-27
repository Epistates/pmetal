//! Count requested heap bytes across multi-layer MoE Markov routing updates,
//! predictions, and bounded evictions with an independent transition-table oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-models/src/expert_markov.rs"]
mod expert_markov;
use expert_markov::MarkovExpertPredictor;

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

/// Independent BTreeMap-based reference transition table matching exact
/// deduplication, bounds, eviction tie-breaking, and fallback ranking rules.
struct MarkovOracle {
    max_layers: usize,
    max_sources: usize,
    max_targets: usize,
    transitions: BTreeMap<usize, BTreeMap<usize, BTreeMap<usize, u64>>>,
    last_active: BTreeMap<usize, Vec<usize>>,
    last_layer: Option<usize>,
}

impl MarkovOracle {
    fn with_bounds(max_layers: usize, max_sources: usize, max_targets: usize) -> Self {
        Self {
            max_layers: max_layers.max(1),
            max_sources: max_sources.max(1),
            max_targets: max_targets.max(1),
            transitions: BTreeMap::new(),
            last_active: BTreeMap::new(),
            last_layer: None,
        }
    }

    fn record_route(&mut self, layer_idx: usize, active_experts: &[usize]) {
        let mut unique: Vec<usize> = Vec::with_capacity(active_experts.len().min(32));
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
            if !table.contains_key(&src) && table.len() >= self.max_sources {
                if let Some(victim) = table
                    .iter()
                    .min_by_key(|&(&id, t)| (t.values().copied().sum::<u64>(), id))
                    .map(|(&id, _)| id)
                {
                    table.remove(&victim);
                }
            }
            let targets = table.entry(src).or_default();
            for &dst in dsts {
                if let Some(cnt) = targets.get_mut(&dst) {
                    *cnt = cnt.saturating_add(1);
                } else if targets.len() < self.max_targets {
                    targets.insert(dst, 1);
                } else if let Some((&victim, &vc)) = targets
                    .iter()
                    .min_by_key(|&(&id, &c)| (c, Reverse(id)))
                {
                    if vc <= 1 {
                        targets.remove(&victim);
                        targets.insert(dst, 1);
                    } else if let Some(entry) = targets.get_mut(&victim) {
                        *entry = entry.saturating_sub(1);
                    }
                }
            }
        }
    }

    fn predict_next_layer(&self, layer_idx: usize, top_k: usize) -> Vec<usize> {
        self.last_active
            .get(&layer_idx)
            .map_or_else(Vec::new, |a| self.predict_next_layer_from(layer_idx, a, top_k))
    }

    fn predict_next_layer_from(
        &self,
        layer_idx: usize,
        active_experts: &[usize],
        top_k: usize,
    ) -> Vec<usize> {
        if top_k == 0 {
            return Vec::new();
        }
        let Some(table) = self.transitions.get(&layer_idx) else {
            return Vec::new();
        };
        let mut scores: BTreeMap<usize, u64> = BTreeMap::new();
        for &s in active_experts {
            if let Some(targets) = table.get(&s) {
                for (&dst, &c) in targets {
                    let e = scores.entry(dst).or_insert(0);
                    *e = e.saturating_add(c);
                }
            }
        }
        if scores.is_empty() {
            for targets in table.values() {
                for (&dst, &c) in targets {
                    let e = scores.entry(dst).or_insert(0);
                    *e = e.saturating_add(c);
                }
            }
        }
        let mut ranked: Vec<(usize, u64)> = scores.into_iter().collect();
        ranked.sort_by_key(|&(e, s)| (Reverse(s), e));
        ranked.into_iter().take(top_k).map(|(e, _)| e).collect()
    }

    fn tracked_sources(&self, layer_idx: usize) -> usize {
        self.transitions.get(&layer_idx).map_or(0, BTreeMap::len)
    }

    fn tracked_transitions(&self, layer_idx: usize) -> usize {
        self.transitions
            .get(&layer_idx)
            .map_or(0, |m| m.values().map(BTreeMap::len).sum())
    }
}

fn check_state(pred: &MarkovExpertPredictor, oracle: &MarkovOracle, layers: usize, max_sources: usize, max_targets: usize) {
    for layer in 0..layers {
        let s = pred.tracked_sources(layer);
        let t = pred.tracked_transitions(layer);
        assert_eq!(s, oracle.tracked_sources(layer), "tracked_sources mismatch at layer {layer}");
        assert_eq!(
            t,
            oracle.tracked_transitions(layer),
            "tracked_transitions mismatch at layer {layer}"
        );
        assert!(s <= max_sources, "source bound violated at layer {layer}: {s} > {max_sources}");
        assert!(
            t <= max_sources * max_targets,
            "transition bound violated at layer {layer}: {t} > {}",
            max_sources * max_targets
        );
    }
}

fn run_edge_checks() {
    let mut pred = MarkovExpertPredictor::with_bounds(3, 2, 2);
    let mut oracle = MarkovOracle::with_bounds(3, 2, 2);

    // Empty active experts must be ignored and must not break layer adjacency.
    pred.record_route(0, &[1, 1, 2]);
    oracle.record_route(0, &[1, 1, 2]);
    pred.record_route(1, &[]);
    oracle.record_route(1, &[]);
    pred.record_route(1, &[5, 7, 5]);
    oracle.record_route(1, &[5, 7, 5]);
    assert_eq!(pred.predict_next_layer(0, 2), oracle.predict_next_layer(0, 2));
    assert_eq!(pred.predict_next_layer(0, 2), vec![5, 7]);
    assert!(pred.predict_next_layer(0, 0).is_empty());

    // Non-consecutive layer jump records no transition.
    pred.record_route(4, &[9, 10]);
    oracle.record_route(4, &[9, 10]);
    check_state(&pred, &oracle, 6, 2, 2);

    // usize::MAX layer must not overflow checked_add(1).
    pred.record_route(usize::MAX, &[1, 2]);
    oracle.record_route(usize::MAX, &[1, 2]);

    // >32 unique experts are truncated to the first 32 unique IDs.
    let wide: Vec<usize> = (0..48).collect();
    let mut p_wide = MarkovExpertPredictor::with_bounds(4, 40, 40);
    let mut o_wide = MarkovOracle::with_bounds(4, 40, 40);
    p_wide.record_route(0, &wide);
    o_wide.record_route(0, &wide);
    p_wide.record_route(1, &wide);
    o_wide.record_route(1, &wide);
    assert_eq!(p_wide.tracked_sources(0), 32);
    assert_eq!(p_wide.tracked_transitions(0), 32 * 32);
    check_state(&p_wide, &o_wide, 4, 40, 40);

    // Unseen conditioning experts fall back to full layer marginal.
    let fb = pred.predict_next_layer_from(0, &[999], 2);
    assert_eq!(fb, oracle.predict_next_layer_from(0, &[999], 2));
    assert_eq!(fb, vec![5, 7]);

    // Target eviction decrement path (victim count > 1 decrements rather than evicts).
    let mut p_ev = MarkovExpertPredictor::with_bounds(2, 2, 2);
    let mut o_ev = MarkovOracle::with_bounds(2, 2, 2);
    for _ in 0..3 {
        p_ev.record_route(0, &[1]);
        o_ev.record_route(0, &[1]);
        p_ev.record_route(1, &[10, 20]);
        o_ev.record_route(1, &[10, 20]);
    }
    // Now target 30 arrives; victim 20 (count 3, higher id than 10) decrements to 2.
    p_ev.record_route(0, &[1]);
    o_ev.record_route(0, &[1]);
    p_ev.record_route(1, &[30]);
    o_ev.record_route(1, &[30]);
    assert_eq!(p_ev.predict_next_layer(0, 3), o_ev.predict_next_layer(0, 3));
    assert_eq!(p_ev.predict_next_layer(0, 3), vec![10, 20]);

    // Default constructor smoke check.
    let mut d = MarkovExpertPredictor::new();
    d.record_route(0, &[3]);
    d.record_route(1, &[4, 5]);
    assert_eq!(d.predict_next_layer(0, 2), vec![4, 5]);
}

#[inline(never)]
fn run_regime(
    seed: u64,
    max_layers: usize,
    max_sources: usize,
    max_targets: usize,
    num_layers: usize,
    num_experts: usize,
    tokens: usize,
    active_k: usize,
) -> usize {
    let mut rng = SplitMix64(seed);
    let mut bytes = 0usize;
    let live_before = LIVE.load(Relaxed);

    {
        let mut oracle = MarkovOracle::with_bounds(max_layers, max_sources, max_targets);
        let before = BYTES.load(Relaxed);
        let mut pred = MarkovExpertPredictor::with_bounds(
            black_box(max_layers),
            black_box(max_sources),
            black_box(max_targets),
        );
        bytes += BYTES.load(Relaxed) - before;

        let mut active = Vec::with_capacity(active_k + 2);
        let mut query = Vec::with_capacity(active_k);

        for step in 0..tokens {
            for layer in 0..num_layers {
                active.clear();
                // Mix hot Zipf-like experts with occasional cold churn to drive evictions.
                let hot_bias = (step + layer) % num_experts;
                for j in 0..active_k {
                    let e = if rng.next_usize(10) < 7 {
                        (hot_bias + j * 3 + rng.next_usize(4)) % num_experts
                    } else {
                        rng.next_usize(num_experts)
                    };
                    active.push(e);
                }
                if rng.next_usize(7) == 0 && !active.is_empty() {
                    active.push(active[0]);
                }

                let before = BYTES.load(Relaxed);
                pred.record_route(black_box(layer), black_box(active.as_slice()));
                bytes += BYTES.load(Relaxed) - before;
                oracle.record_route(layer, &active);

                if layer + 1 < num_layers && (step * num_layers + layer) % 3 == 0 {
                    let top_k = 1 + rng.next_usize(6);
                    let before = BYTES.load(Relaxed);
                    let p = pred.predict_next_layer(black_box(layer), black_box(top_k));
                    bytes += BYTES.load(Relaxed) - before;
                    let exp = oracle.predict_next_layer(layer, top_k);
                    assert_eq!(p, exp, "predict_next_layer mismatch at step {step} layer {layer}");
                    black_box(p);

                    query.clear();
                    for _ in 0..2 {
                        query.push(rng.next_usize(num_experts + 8));
                    }
                    let before = BYTES.load(Relaxed);
                    let pf = pred.predict_next_layer_from(
                        black_box(layer),
                        black_box(query.as_slice()),
                        black_box(top_k),
                    );
                    bytes += BYTES.load(Relaxed) - before;
                    let exp_f = oracle.predict_next_layer_from(layer, &query, top_k);
                    assert_eq!(
                        pf, exp_f,
                        "predict_next_layer_from mismatch at step {step} layer {layer}"
                    );
                    black_box(pf);
                }
            }
            if step % 16 == 0 {
                check_state(&pred, &oracle, num_layers, max_sources, max_targets);
            }
        }
        check_state(&pred, &oracle, num_layers, max_sources, max_targets);
    }

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    // Warm up thread-local HashMap RandomState before measuring live bytes.
    let mut warmup: HashMap<usize, usize> = HashMap::new();
    warmup.insert(1, 2);
    black_box(warmup);

    run_edge_checks();

    // Two independent multi-regime passes: tight-eviction churn and wide multi-layer MoE.
    let mut bytes = run_regime(0x51a7_c0de_1234_5678, 8, 6, 4, 12, 32, 80, 4);
    bytes += run_regime(0x9e37_79b9_7f4a_7c15, 24, 32, 12, 24, 64, 64, 6);
    bytes += run_regime(0xd1b5_4a32_d192_ed03, 12, 16, 8, 16, 48, 72, 4);
    bytes += run_regime(0x2545_f491_4f6c_dd1d, 6, 4, 3, 10, 24, 96, 8);
    println!("{{\"score\":{bytes}}}");
}
