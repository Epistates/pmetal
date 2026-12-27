//! Score simulated wall-clock time (microseconds) for AdaptiveDraftController
//! across multi-regime GPU+ANE speculative acceptance traces with strict
//! invariant, telemetry-oracle, and zero-allocation checks.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

#[path = "../../crates/pmetal-metal/src/ane/heterogeneous.rs"]
mod heterogeneous;
use heterogeneous::{
    AdaptiveDraftController, HeterogeneousSpecConfig, HeterogeneousStepMetrics,
};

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

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[derive(Clone, Copy)]
struct StepSpec {
    /// Leading accepted tokens if the drafter proposes up to `max_k` tokens.
    accept_streak: usize,
    /// Per-token draft latency in microseconds.
    draft_per_tok_us: u64,
    /// Fixed draft launch overhead in microseconds.
    draft_base_us: u64,
    /// Fixed target verify latency in microseconds.
    verify_base_us: u64,
    /// Per-token target verify latency in microseconds.
    verify_per_tok_us: u64,
}

impl StepSpec {
    fn sample_streak(rng: &mut SplitMix64, accept_prob: f64, max_k: usize) -> usize {
        let mut streak = 0usize;
        for _ in 0..max_k {
            if rng.next_f64() < accept_prob {
                streak += 1;
            } else {
                break;
            }
        }
        streak
    }
}

#[derive(Clone, Copy)]
enum Regime {
    SteadyHigh,
    SuddenDrop,
    Bursty,
    Alternating,
}

fn build_trace(seed: u64, regime: Regime, max_steps: usize, max_k: usize) -> Vec<StepSpec> {
    let mut rng = SplitMix64(seed);
    let mut trace = Vec::with_capacity(max_steps);
    for t in 0..max_steps {
        let (p, draft_base_us, draft_per_tok_us, verify_base_us, verify_per_tok_us) = match regime {
            Regime::SteadyHigh => (0.91, 250, 180, 9000, 240),
            Regime::SuddenDrop => {
                let phase = t % 120;
                if phase < 40 {
                    (0.90, 250, 200, 9200, 320)
                } else if phase < 80 {
                    (0.14, 250, 420, 9200, 950)
                } else {
                    (0.86, 250, 200, 9200, 320)
                }
            }
            Regime::Bursty => {
                let phase = t % 40;
                if phase < 18 {
                    (0.94, 300, 190, 8800, 260)
                } else {
                    (0.22, 300, 380, 8800, 920)
                }
            }
            Regime::Alternating => {
                let phase = (t / 6) % 4;
                match phase {
                    0 => (0.88, 250, 180, 8500, 300),
                    1 => (0.18, 250, 450, 8500, 1050),
                    2 => (0.85, 250, 1400, 4000, 300), // High draft overhead regime
                    _ => (0.30, 250, 400, 8500, 950),
                }
            }
        };
        trace.push(StepSpec {
            accept_streak: StepSpec::sample_streak(&mut rng, p, max_k),
            draft_per_tok_us,
            draft_base_us,
            verify_base_us,
            verify_per_tok_us,
        });
    }
    trace
}

#[inline(never)]
fn verify_edge_cases() {
    let before = BYTES.load(Relaxed);
    let live_before = LIVE.load(Relaxed);

    // Config sanitization bounds check: min=0 -> 1, max < min -> min, initial clamped, alpha clamped.
    let mut sanitized = AdaptiveDraftController::new(HeterogeneousSpecConfig {
        min_draft_tokens: 0,
        max_draft_tokens: 0,
        initial_draft_tokens: 99,
        ema_alpha: 5.0,
        grow_threshold: 0.70,
        shrink_threshold: 0.30,
    });
    assert_eq!(sanitized.draft_tokens(), 1);
    let empty_summary = sanitized.summary();
    assert_eq!(empty_summary.rounds, 0);
    assert_eq!(empty_summary.tokens_per_verify(), 1.0);
    assert_eq!(empty_summary.draft_time_fraction(), 0.0);

    // Clamping of accepted > drafted and drafted == 0 (must not divide by zero or NaN).
    let next = sanitized.observe(HeterogeneousStepMetrics {
        drafted: 0,
        accepted: 5,
        draft_time: Duration::ZERO,
        verify_time: Duration::ZERO,
    });
    assert_eq!(next, 1);
    let s = sanitized.summary();
    assert_eq!(s.total_drafted, 1);
    assert_eq!(s.total_accepted, 1);
    assert!((0.0..=1.0).contains(&s.ema_acceptance) && !s.ema_acceptance.is_nan());

    let mut clamp_ctrl = AdaptiveDraftController::new(HeterogeneousSpecConfig {
        min_draft_tokens: 1,
        max_draft_tokens: 6,
        initial_draft_tokens: 3,
        ema_alpha: 0.5,
        grow_threshold: 0.75,
        shrink_threshold: 0.30,
    });
    let _ = clamp_ctrl.observe(HeterogeneousStepMetrics {
        drafted: 4,
        accepted: 10,
        draft_time: Duration::from_millis(1),
        verify_time: Duration::from_millis(10),
    });
    assert_eq!(clamp_ctrl.summary().total_drafted, 4);
    assert_eq!(clamp_ctrl.summary().total_accepted, 4);
    assert!(clamp_ctrl.summary().ema_acceptance <= 1.0);

    // Directional contract: grows on sustained high acceptance with fast draft, shrinks on low.
    let mut dir_ctrl = AdaptiveDraftController::new(HeterogeneousSpecConfig {
        min_draft_tokens: 1,
        max_draft_tokens: 6,
        initial_draft_tokens: 3,
        ema_alpha: 0.5,
        grow_threshold: 0.75,
        shrink_threshold: 0.30,
    });
    for _ in 0..8 {
        let k = dir_ctrl.draft_tokens();
        let next = dir_ctrl.observe(HeterogeneousStepMetrics {
            drafted: k,
            accepted: k,
            draft_time: Duration::from_millis(2),
            verify_time: Duration::from_millis(10),
        });
        assert!((1..=6).contains(&next));
        assert_eq!(next, dir_ctrl.draft_tokens());
    }
    assert_eq!(dir_ctrl.draft_tokens(), 6, "must expand k on sustained high acceptance");
    for _ in 0..16 {
        let k = dir_ctrl.draft_tokens();
        let next = dir_ctrl.observe(HeterogeneousStepMetrics {
            drafted: k,
            accepted: 0,
            draft_time: Duration::from_millis(2),
            verify_time: Duration::from_millis(10),
        });
        assert!((1..=6).contains(&next));
        assert_eq!(next, dir_ctrl.draft_tokens());
    }
    assert_eq!(dir_ctrl.draft_tokens(), 1, "must shrink k on sustained low acceptance");

    // Draft-overhead capping contract: high draft time must not expand k even at 100% acceptance.
    let mut cap_ctrl = AdaptiveDraftController::new(HeterogeneousSpecConfig {
        initial_draft_tokens: 3,
        max_draft_tokens: 8,
        ..Default::default()
    });
    for _ in 0..8 {
        let k = cap_ctrl.draft_tokens();
        let next = cap_ctrl.observe(HeterogeneousStepMetrics {
            drafted: k,
            accepted: k,
            draft_time: Duration::from_millis(15),
            verify_time: Duration::from_millis(10),
        });
        assert_eq!(next, cap_ctrl.draft_tokens());
    }
    assert!(
        cap_ctrl.draft_tokens() <= 3,
        "high draft overhead must cap horizon growth, got {}",
        cap_ctrl.draft_tokens()
    );

    assert_eq!(
        BYTES.load(Relaxed) - before,
        0,
        "AdaptiveDraftController edge cases must not allocate on heap"
    );
    assert!(
        LIVE.load(Relaxed) <= live_before,
        "heap leak detected in edge-case check"
    );
}

#[inline(never)]
fn run_regime(trace: &[StepSpec], config: HeterogeneousSpecConfig, target_tokens: usize) -> u64 {
    let min_k = config.min_draft_tokens.max(1);
    let max_k = config.max_draft_tokens.max(min_k);

    let live_before = LIVE.load(Relaxed);
    let bytes_before = BYTES.load(Relaxed);

    let mut ctrl = AdaptiveDraftController::new(black_box(config));
    let mut emitted = 0usize;
    let mut oracle_rounds = 0u64;
    let mut oracle_drafted = 0u64;
    let mut oracle_accepted = 0u64;
    let mut oracle_draft_us = 0u64;
    let mut oracle_verify_us = 0u64;

    while emitted < target_tokens {
        let spec = trace[(oracle_rounds as usize) % trace.len()];
        let k = ctrl.draft_tokens();
        assert!(
            k >= min_k && k <= max_k,
            "draft_tokens {k} outside [{min_k}, {max_k}]"
        );
        let accepted = spec.accept_streak.min(k);
        assert!(accepted <= k, "accepted {accepted} > drafted {k}");

        let draft_us = spec.draft_base_us + (k as u64) * spec.draft_per_tok_us;
        let verify_us = spec.verify_base_us + (k as u64) * spec.verify_per_tok_us;
        let step = HeterogeneousStepMetrics {
            drafted: k,
            accepted,
            draft_time: Duration::from_micros(draft_us),
            verify_time: Duration::from_micros(verify_us),
        };
        let next_k = ctrl.observe(black_box(step));
        assert!(
            next_k >= min_k && next_k <= max_k,
            "observe returned {next_k} outside [{min_k}, {max_k}]"
        );
        assert_eq!(next_k, ctrl.draft_tokens());

        oracle_rounds += 1;
        oracle_drafted += k as u64;
        oracle_accepted += accepted as u64;
        oracle_draft_us += draft_us;
        oracle_verify_us += verify_us;
        emitted += 1 + accepted;
    }

    let summary = black_box(ctrl.summary());
    assert_eq!(summary.rounds, oracle_rounds, "rounds mismatch");
    assert_eq!(summary.total_drafted, oracle_drafted, "total_drafted mismatch");
    assert_eq!(summary.total_accepted, oracle_accepted, "total_accepted mismatch");
    assert_eq!(summary.current_draft_tokens, ctrl.draft_tokens());
    assert!(
        (0.0..=1.0).contains(&summary.ema_acceptance) && !summary.ema_acceptance.is_nan(),
        "ema_acceptance out of range: {}",
        summary.ema_acceptance
    );

    let expected_draft_ms = oracle_draft_us as f64 / 1000.0;
    let expected_verify_ms = oracle_verify_us as f64 / 1000.0;
    assert!(
        (summary.draft_ms - expected_draft_ms).abs() <= 1e-5 * expected_draft_ms.max(1.0),
        "draft_ms mismatch: got {}, expected {expected_draft_ms}",
        summary.draft_ms
    );
    assert!(
        (summary.verify_ms - expected_verify_ms).abs() <= 1e-5 * expected_verify_ms.max(1.0),
        "verify_ms mismatch: got {}, expected {expected_verify_ms}",
        summary.verify_ms
    );

    let expected_tpv = 1.0 + (oracle_accepted as f64 / oracle_rounds as f64);
    assert!(
        (summary.tokens_per_verify() - expected_tpv).abs() <= 1e-9,
        "tokens_per_verify mismatch"
    );
    let expected_frac = expected_draft_ms / (expected_draft_ms + expected_verify_ms);
    assert!(
        (summary.draft_time_fraction() - expected_frac).abs() <= 1e-9,
        "draft_time_fraction mismatch"
    );

    let heap_bytes = BYTES.load(Relaxed) - bytes_before;
    assert_eq!(heap_bytes, 0, "AdaptiveDraftController must allocate 0 heap bytes");
    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );

    oracle_draft_us + oracle_verify_us
}

#[inline(never)]
fn run_round(seed_base: u64, target_tokens: usize) -> u64 {
    let config = HeterogeneousSpecConfig::default();
    let max_k = config.max_draft_tokens.max(config.min_draft_tokens.max(1));
    let regimes = [
        (0u64, Regime::SteadyHigh),
        (1u64, Regime::SuddenDrop),
        (2u64, Regime::Bursty),
        (3u64, Regime::Alternating),
    ];
    let mut total_us = 0u64;
    for (idx, regime) in regimes {
        let trace = build_trace(seed_base ^ (idx.wrapping_mul(0x9e37_79b9_7f4a_7c15)), regime, 2400, max_k);
        total_us += run_regime(&trace, config, target_tokens);
    }
    total_us
}

fn main() {
    verify_edge_cases();
    // Two independent deterministic rounds across all four regimes.
    let mut total_us = run_round(0x51a7_c0de_1234_5678, 2500);
    total_us += run_round(0xd1b5_4a32_d192_ed03, 2500);
    println!("{{\"score\":{total_us}}}");
}
