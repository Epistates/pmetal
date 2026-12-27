//! Verify pure LR scheduler math parity (<= 1e-12) and zero heap allocation
//! against an independent analytical f64 reference oracle across two passes.
use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::PI;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-core/src/lr_math.rs"]
mod lr_math;

use lr_math::{LrKind, ScheduleParams, WsdDecayKind, lr_at_step, warmup_steps_for_ratio};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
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

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

const ALL_KINDS: [LrKind; 6] = [
    LrKind::Constant,
    LrKind::Linear,
    LrKind::Cosine,
    LrKind::CosineWithRestarts,
    LrKind::Polynomial,
    LrKind::Wsd,
];

const ALL_WSD: [WsdDecayKind; 3] = [
    WsdDecayKind::Linear,
    WsdDecayKind::Cosine,
    WsdDecayKind::OneMinusSqrt,
];

fn ref_warmup_steps_for_ratio(total_steps: usize, ratio: f64) -> usize {
    (total_steps as f64 * ratio).ceil() as usize
}

fn ref_wsd_factor(style: WsdDecayKind, p: f64) -> f64 {
    match style {
        WsdDecayKind::Linear => 1.0 - p,
        WsdDecayKind::Cosine => 0.5 * (1.0 + (PI * p).cos()),
        WsdDecayKind::OneMinusSqrt => 1.0 - p.sqrt(),
    }
}

fn ref_lr_at_step(p: &ScheduleParams, step: usize) -> f64 {
    let span = p.base_lr - p.min_lr;
    if step < p.warmup_steps {
        let denom = if p.warmup_steps == 0 {
            1.0
        } else {
            p.warmup_steps as f64
        };
        return p.min_lr + span * (step as f64 / denom);
    }

    let decay_steps = p.total_steps.saturating_sub(p.warmup_steps);
    if decay_steps == 0 {
        return p.base_lr;
    }

    let elapsed = step - p.warmup_steps;
    let progress = if elapsed >= decay_steps {
        1.0
    } else {
        elapsed as f64 / decay_steps as f64
    };

    match p.kind {
        LrKind::Constant => p.base_lr,
        LrKind::Linear => p.min_lr + span * (1.0 - progress),
        LrKind::Cosine => p.min_lr + span * 0.5 * (1.0 + (PI * progress).cos()),
        LrKind::CosineWithRestarts => {
            if progress >= 1.0 {
                return p.min_lr;
            }
            let cycles = p.num_restarts.max(1) as f64;
            let scaled = cycles * progress;
            let cycle_progress = scaled - scaled.floor();
            p.min_lr + span * 0.5 * (1.0 + (PI * cycle_progress).cos())
        }
        LrKind::Polynomial => p.min_lr + span * (1.0 - progress).powf(p.polynomial_power),
        LrKind::Wsd => {
            let stable_steps = (decay_steps as f64 * p.stable_ratio) as usize;
            if elapsed < stable_steps {
                return p.base_lr;
            }
            let tail = decay_steps.saturating_sub(stable_steps);
            let tail_p = if tail == 0 {
                1.0
            } else {
                ((elapsed - stable_steps) as f64 / tail as f64).min(1.0)
            };
            p.min_lr + span * ref_wsd_factor(p.wsd_decay, tail_p)
        }
    }
}

fn assert_lr_close(got: f64, want: f64, params: &ScheduleParams, step: usize) {
    if want.is_nan() {
        assert!(
            got.is_nan(),
            "kind={:?} wsd={:?} total={} warmup={} restarts={} stable={} pow={} base={} min={} step={step}: got {got}, want NaN",
            params.kind,
            params.wsd_decay,
            params.total_steps,
            params.warmup_steps,
            params.num_restarts,
            params.stable_ratio,
            params.polynomial_power,
            params.base_lr,
            params.min_lr
        );
    } else if want.is_infinite() {
        assert!(
            got.is_infinite() && got.is_sign_positive() == want.is_sign_positive(),
            "kind={:?} wsd={:?} total={} warmup={} restarts={} stable={} pow={} base={} min={} step={step}: got {got}, want {want}",
            params.kind,
            params.wsd_decay,
            params.total_steps,
            params.warmup_steps,
            params.num_restarts,
            params.stable_ratio,
            params.polynomial_power,
            params.base_lr,
            params.min_lr
        );
    } else {
        assert!(
            (got - want).abs() <= 1e-12,
            "kind={:?} wsd={:?} total={} warmup={} restarts={} stable={} pow={} base={} min={} step={step}: got {got:.17e}, want {want:.17e}, err={:.3e}",
            params.kind,
            params.wsd_decay,
            params.total_steps,
            params.warmup_steps,
            params.num_restarts,
            params.stable_ratio,
            params.polynomial_power,
            params.base_lr,
            params.min_lr,
            (got - want).abs()
        );
    }
}

fn check_case(params: &ScheduleParams, step: usize) {
    let got = lr_at_step(black_box(params), black_box(step));
    let want = ref_lr_at_step(params, step);
    assert_lr_close(got, want, params, step);
}

#[inline(never)]
fn run_pass(seed: u64) {
    let mut rng = SplitMix64(seed);
    let before = BYTES.load(Relaxed);

    // Warmup ratio helper across boundary and typical values.
    for &total in &[0usize, 1, 2, 7, 10, 95, 100, 999, 1_000, 100_000] {
        for &ratio in &[0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 1.0 / 3.0, 0.5, 1.0, 1.5] {
            let got = warmup_steps_for_ratio(black_box(total), black_box(ratio));
            let want = ref_warmup_steps_for_ratio(total, ratio);
            assert_eq!(got, want, "warmup_steps_for_ratio({total}, {ratio})");
        }
    }

    // WSD decay factor directly at endpoints and interior points.
    for &style in &ALL_WSD {
        for &p in &[0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            let got = style.factor(black_box(p));
            let want = ref_wsd_factor(style, p);
            assert!(
                (got - want).abs() <= 1e-12,
                "wsd factor {style:?} p={p}: got {got:.17e}, want {want:.17e}"
            );
        }
    }

    // Exhaustive structured edge cases across all 6 schedule types.
    let total_warmup_pairs: &[(usize, usize)] = &[
        (0, 0),
        (0, 10),
        (1, 0),
        (1, 1),
        (1, 5),
        (10, 0),
        (10, 1),
        (10, 10),
        (10, 20),
        (37, 5),
        (50, 100),
        (97, 7),
        (100, 0),
        (100, 10),
        (100, 50),
        (100, 100),
        (100, 120),
    ];
    let lr_pairs: &[(f64, f64)] = &[
        (1e-4, 0.0),
        (1e-3, 1e-5),
        (2.0, 0.2),
        (1e-3, 1e-3),
        (1e-4, 5e-4),
    ];
    let poly_powers: &[f64] = &[-2.0, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
    let stable_ratios: &[f64] = &[-0.2, 0.0, 0.25, 0.5, 0.7, 0.95, 1.0, 1.5];

    for &(total_steps, warmup_steps) in total_warmup_pairs {
        let mut steps_buf = [0usize; 10];
        let mut n = 0usize;
        steps_buf[n] = 0;
        n += 1;
        steps_buf[n] = 1;
        n += 1;
        steps_buf[n] = total_steps;
        n += 1;
        steps_buf[n] = total_steps.saturating_add(1);
        n += 1;
        steps_buf[n] = total_steps.saturating_add(50);
        n += 1;
        if warmup_steps > 0 {
            steps_buf[n] = warmup_steps - 1;
            n += 1;
        }
        steps_buf[n] = warmup_steps;
        n += 1;
        steps_buf[n] = warmup_steps.saturating_add(1);
        n += 1;
        if total_steps > 1 {
            steps_buf[n] = total_steps / 2;
            n += 1;
            steps_buf[n] = total_steps - 1;
            n += 1;
        }
        let steps = &steps_buf[..n];

        for &(base_lr, min_lr) in lr_pairs {
            for &kind in &ALL_KINDS {
                match kind {
                    LrKind::Constant | LrKind::Linear | LrKind::Cosine => {
                        let params = ScheduleParams {
                            base_lr,
                            min_lr,
                            total_steps,
                            warmup_steps,
                            kind,
                            num_restarts: 1,
                            stable_ratio: 0.7,
                            wsd_decay: WsdDecayKind::Linear,
                            polynomial_power: 1.0,
                        };
                        for &step in steps {
                            check_case(&params, step);
                        }
                    }
                    LrKind::CosineWithRestarts => {
                        for num_restarts in 0..=8 {
                            let params = ScheduleParams {
                                base_lr,
                                min_lr,
                                total_steps,
                                warmup_steps,
                                kind,
                                num_restarts,
                                stable_ratio: 0.7,
                                wsd_decay: WsdDecayKind::Linear,
                                polynomial_power: 1.0,
                            };
                            for &step in steps {
                                check_case(&params, step);
                            }
                        }
                    }
                    LrKind::Polynomial => {
                        for &polynomial_power in poly_powers {
                            let params = ScheduleParams {
                                base_lr,
                                min_lr,
                                total_steps,
                                warmup_steps,
                                kind,
                                num_restarts: 1,
                                stable_ratio: 0.7,
                                wsd_decay: WsdDecayKind::Linear,
                                polynomial_power,
                            };
                            for &step in steps {
                                check_case(&params, step);
                            }
                        }
                    }
                    LrKind::Wsd => {
                        for &wsd_decay in &ALL_WSD {
                            for &stable_ratio in stable_ratios {
                                let params = ScheduleParams {
                                    base_lr,
                                    min_lr,
                                    total_steps,
                                    warmup_steps,
                                    kind,
                                    num_restarts: 1,
                                    stable_ratio,
                                    wsd_decay,
                                    polynomial_power: 1.0,
                                };
                                for &step in steps {
                                    check_case(&params, step);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Randomized stress sweep across all schedules and parameter ranges.
    for _ in 0..4_096 {
        let kind = ALL_KINDS[(rng.next_u64() as usize) % ALL_KINDS.len()];
        let wsd_decay = ALL_WSD[(rng.next_u64() as usize) % ALL_WSD.len()];
        let total_steps = (rng.next_u64() % 2000) as usize;
        let warmup_steps = (rng.next_u64() % 2200) as usize;
        let step = (rng.next_u64() % 2400) as usize;
        let num_restarts = (rng.next_u64() % 9) as usize;
        let base_lr = 1e-6 + rng.next_unit() * 1.5;
        let min_lr = rng.next_unit() * 1.5;
        let stable_ratio = -0.2 + rng.next_unit() * 1.6;
        let polynomial_power = -1.5 + rng.next_unit() * 5.0;
        let params = ScheduleParams {
            base_lr,
            min_lr,
            total_steps,
            warmup_steps,
            kind,
            num_restarts,
            stable_ratio,
            wsd_decay,
            polynomial_power,
        };
        check_case(&params, step);

        let ratio = rng.next_unit() * 1.5;
        assert_eq!(
            warmup_steps_for_ratio(black_box(total_steps), black_box(ratio)),
            ref_warmup_steps_for_ratio(total_steps, ratio)
        );
    }

    let delta = BYTES.load(Relaxed) - before;
    assert_eq!(
        delta, 0,
        "lr_math must perform zero heap allocations, got {delta}"
    );
}

fn main() {
    run_pass(0x243f_6a88_85a3_08d3);
    run_pass(0x1319_8a2e_0370_7344);
}
