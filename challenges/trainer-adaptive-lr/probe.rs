//! Offline 5-seed closed-loop loss-dynamics simulator and reference oracle for
//! `crates/pmetal-trainer/src/adaptive_lr_core.rs`.
#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod alloc_counter {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

    pub struct Counter;
    pub static BYTES: AtomicUsize = AtomicUsize::new(0);
    pub static LIVE: AtomicIsize = AtomicIsize::new(0);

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
}

use alloc_counter::{BYTES, LIVE};
use std::collections::VecDeque;
use std::hint::black_box;
use std::sync::atomic::Ordering::Relaxed;

#[allow(dead_code)]
#[path = "../../crates/pmetal-trainer/src/adaptive_lr_core.rs"]
mod adaptive_lr_core;

use adaptive_lr_core::{AdaptiveLrCore, AdaptiveLrParams, LrControl, LrEvent};

const SEEDS: [u64; 5] = [101, 202, 303, 404, 505];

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
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    fn next_signed(&mut self, amp: f64) -> f64 {
        (self.next_f64() * 2.0 - 1.0) * amp
    }
}

fn default_params() -> AdaptiveLrParams {
    AdaptiveLrParams {
        enabled: true,
        ema_alpha: 0.97,
        spike_threshold: 3.5,
        spike_cooldown_steps: 10,
        spike_reduction_factor: 0.3,
        plateau_patience: 100,
        plateau_factor: 0.5,
        plateau_min_delta: 1e-4,
        plateau_max_reductions: 5,
        divergence_window: 40,
        divergence_factor: 0.7,
        divergence_slope_threshold: 0.005,
        divergence_confirmation: 2,
        divergence_cooldown_steps: 80,
        max_divergence_reductions: 4,
        min_lr: 1e-7,
        rollback_enabled: false,
        max_rollbacks: 5,
        rollback_lr_factor: 0.5,
        warmup_fraction: 0.30,
        warmup_max_loss_increase: f64::MAX,
        max_warmup_caps: 3,
    }
}

fn lora_params() -> AdaptiveLrParams {
    AdaptiveLrParams {
        rollback_enabled: true,
        warmup_fraction: 0.30,
        max_rollbacks: 3,
        rollback_lr_factor: 0.5,
        ..default_params()
    }
}

/// Independent reference oracle checking exact EMA, z-score, and trend-slope
/// semantics of the baseline controller on a fixed deterministic trace.
struct RefController {
    alpha: f64,
    spike_threshold: f64,
    spike_cooldown_steps: usize,
    spike_reduction_factor: f64,
    plateau_patience: usize,
    plateau_factor: f64,
    plateau_min_delta: f64,
    plateau_max_reductions: usize,
    divergence_window: usize,
    divergence_factor: f64,
    divergence_slope_threshold: f64,
    divergence_confirmation: usize,
    divergence_cooldown_steps: usize,
    max_divergence_reductions: usize,
    min_lr: f64,
    grace_period_steps: usize,
    ema: f64,
    var: f64,
    ema_init: bool,
    ema_n: usize,
    warmup_samples: usize,
    in_spike: bool,
    spike_rem: usize,
    best_loss: f64,
    plateau_ctr: usize,
    plateau_red: usize,
    win: VecDeque<f64>,
    div_pos: usize,
    div_cd: usize,
    div_red: usize,
    mult: f64,
}

impl RefController {
    fn new(p: AdaptiveLrParams, grace: usize) -> Self {
        Self {
            alpha: p.ema_alpha,
            spike_threshold: p.spike_threshold,
            spike_cooldown_steps: p.spike_cooldown_steps,
            spike_reduction_factor: p.spike_reduction_factor,
            plateau_patience: p.plateau_patience,
            plateau_factor: p.plateau_factor,
            plateau_min_delta: p.plateau_min_delta,
            plateau_max_reductions: p.plateau_max_reductions,
            divergence_window: p.divergence_window,
            divergence_factor: p.divergence_factor,
            divergence_slope_threshold: p.divergence_slope_threshold,
            divergence_confirmation: p.divergence_confirmation,
            divergence_cooldown_steps: p.divergence_cooldown_steps,
            max_divergence_reductions: p.max_divergence_reductions,
            min_lr: p.min_lr,
            grace_period_steps: grace,
            ema: 0.0,
            var: 0.0,
            ema_init: false,
            ema_n: 0,
            warmup_samples: 30,
            in_spike: false,
            spike_rem: 0,
            best_loss: f64::MAX,
            plateau_ctr: 0,
            plateau_red: 0,
            win: VecDeque::new(),
            div_pos: 0,
            div_cd: 0,
            div_red: 0,
            mult: 1.0,
        }
    }

    fn z(&self, loss: f64) -> f64 {
        let bc = 1.0 - self.alpha.powi(self.ema_n as i32);
        let v = if bc > 1e-12 { self.var / bc } else { self.var };
        let sd = v.sqrt();
        if sd < 1e-8 {
            let abs_dev = (loss - self.ema).abs();
            let th = self.ema.abs().max(0.1) * 0.5;
            if abs_dev > th { 10.0 } else { 0.0 }
        } else {
            (loss - self.ema) / sd
        }
    }

    fn slope(&self) -> f64 {
        let n = self.win.len() as f64;
        if n < 3.0 {
            return 0.0;
        }
        let first = self.win.front().copied().unwrap_or(1.0);
        let norm = first.abs().max(1e-8);
        let (mut sx, mut sy, mut sxy, mut sxx) = (0.0, 0.0, 0.0, 0.0);
        for (i, &loss) in self.win.iter().enumerate() {
            let x = i as f64;
            let y = (loss - first) / norm;
            sx += x;
            sy += y;
            sxy += x * y;
            sxx += x * x;
        }
        let denom = n * sxx - sx * sx;
        if denom.abs() < 1e-12 {
            0.0
        } else {
            (n * sxy - sx * sy) / denom
        }
    }

    fn step(&mut self, step: usize, loss: f64, scheduled: f64) -> f64 {
        if !loss.is_finite() {
            return (scheduled * self.mult).max(self.min_lr);
        }
        let spike_excl = self.ema_init
            && self.warmup_samples == 0
            && self.ema_n > 30
            && self.z(loss) > self.spike_threshold;
        if !spike_excl {
            if !self.ema_init {
                self.ema = loss;
                self.var = 0.0;
                self.ema_init = true;
                self.ema_n = 1;
            } else {
                if self.warmup_samples > 0 {
                    self.warmup_samples -= 1;
                }
                self.ema_n += 1;
                let d = loss - self.ema;
                self.ema = self.alpha * self.ema + (1.0 - self.alpha) * loss;
                self.var = self.alpha * self.var + (1.0 - self.alpha) * d * d;
            }
        }
        self.win.push_back(loss);
        if self.win.len() > self.divergence_window {
            self.win.pop_front();
        }
        if self.div_cd > 0 {
            self.div_cd -= 1;
        }
        if step < self.grace_period_steps {
            return (scheduled * self.mult).max(self.min_lr);
        }
        let base = scheduled * self.mult;
        if self.in_spike {
            self.spike_rem = self.spike_rem.saturating_sub(1);
            if self.spike_rem == 0 {
                self.in_spike = false;
                return base.max(self.min_lr);
            }
            return (base * self.spike_reduction_factor).max(self.min_lr);
        }
        if self.ema_init && self.warmup_samples == 0 {
            if self.z(loss) > self.spike_threshold {
                self.in_spike = true;
                self.spike_rem = self.spike_cooldown_steps;
                return (base * self.spike_reduction_factor).max(self.min_lr);
            }
            if self.win.len() >= self.divergence_window
                && self.div_cd == 0
                && self.div_red < self.max_divergence_reductions
            {
                if self.slope() > self.divergence_slope_threshold {
                    self.div_pos += 1;
                } else {
                    self.div_pos = 0;
                }
                if self.div_pos >= self.divergence_confirmation {
                    self.div_red += 1;
                    self.div_pos = 0;
                    self.div_cd = self.divergence_cooldown_steps;
                    self.mult *= self.divergence_factor;
                    self.win.clear();
                    self.plateau_ctr = 0;
                    self.best_loss = loss;
                    return (scheduled * self.mult).max(self.min_lr);
                }
            }
            if self.plateau_red < self.plateau_max_reductions {
                let rel = self.plateau_min_delta * self.ema.max(1.0);
                if loss < self.best_loss - rel {
                    self.best_loss = loss;
                    self.plateau_ctr = 0;
                } else {
                    self.plateau_ctr += 1;
                    if self.plateau_ctr >= self.plateau_patience {
                        self.plateau_red += 1;
                        self.plateau_ctr = 0;
                        self.mult *= self.plateau_factor;
                        return (scheduled * self.mult).max(self.min_lr);
                    }
                }
            }
        }
        base.max(self.min_lr)
    }
}

fn check_lr_bounds(lr: f64, scheduled: f64, min_lr: f64, label: &str, step: usize) {
    assert!(
        lr.is_finite(),
        "{label} step {step}: non-finite adjusted_lr={lr}"
    );
    assert!(
        lr <= scheduled + 1e-15,
        "{label} step {step}: adjusted_lr={lr} exceeded scheduled_lr={scheduled}"
    );
    assert!(
        lr >= min_lr - 1e-15,
        "{label} step {step}: adjusted_lr={lr} fell below min_lr={min_lr}"
    );
}

#[derive(Clone, Copy)]
struct SeedResult {
    trace_regret: f64,
    false_rollbacks: usize,
    alloc_bytes: usize,
    real_rollbacks: usize,
    spike_recoveries: usize,
    plateau_reductions: usize,
}

fn run_seed_once(seed: u64) -> SeedResult {
    let mut rng = SplitMix64(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut regret = 0.0f64;
    let mut false_rollbacks = 0usize;
    let mut alloc_bytes = 0usize;
    let mut real_rollbacks = 0usize;
    let mut spike_recoveries = 0usize;
    let mut plateau_reductions = 0usize;

    // 0. Oracle sanity trace (verify core math matches independent reference).
    {
        let p = default_params();
        let mut core = AdaptiveLrCore::new(p);
        core.set_total_steps(200);
        let mut oracle = RefController::new(p, core.grace_period_steps);
        let mut oracle_rng = SplitMix64(seed ^ 0x517c_c1b7_2722_0a95);
        for s in 0..240usize {
            let sched =
                1e-4 * (0.5 + 0.5 * ((std::f64::consts::PI * s as f64) / 240.0).cos()) + p.min_lr;
            let loss = if s == 95 || s == 140 {
                f64::NAN
            } else if s == 110 {
                12.0
            } else if s >= 170 {
                1.5 + (s - 170) as f64 * 0.05
            } else {
                3.0 * (-(s as f64) / 80.0).exp() + 0.5 + oracle_rng.next_signed(0.02)
            };
            let b0 = BYTES.load(Relaxed);
            let (lr, _) = black_box(core.step(black_box(s), black_box(loss), black_box(sched)));
            alloc_bytes += BYTES.load(Relaxed) - b0;
            let expected = oracle.step(s, loss, sched);
            check_lr_bounds(lr, sched, p.min_lr, "oracle", s);
            assert!(
                (lr - expected).abs() <= 1e-12,
                "seed {seed} oracle step {s}: got {lr:.15e}, expected {expected:.15e}"
            );
        }
    }

    // 1. Clean decay regime (closed-loop): optimal LR tracks scheduled LR.
    {
        let p = lora_params();
        let mut core = AdaptiveLrCore::new(p);
        core.set_total_steps(400);
        core.set_warmup_steps(20);
        let mut loss = 2.8 + rng.next_f64() * 0.4;
        for s in 0..400usize {
            let sched =
                2e-4 * (0.1 + 0.9 * (0.5 + 0.5 * (std::f64::consts::PI * s as f64 / 400.0).cos()));
            let noisy_loss = loss + rng.next_signed(0.015);
            let b0 = BYTES.load(Relaxed);
            let (lr, event) =
                black_box(core.step(black_box(s), black_box(noisy_loss), black_box(sched)));
            alloc_bytes += BYTES.load(Relaxed) - b0;
            check_lr_bounds(lr, sched, p.min_lr, "clean-decay", s);
            if matches!(
                event,
                LrEvent::RollbackTriggered { .. } | LrEvent::EarlyStop { .. }
            ) {
                false_rollbacks += 1;
            }
            if matches!(event, LrEvent::Scheduled) {
                let _ = core.should_snapshot_best(s);
            }
            // Regret when LR is unnecessarily crushed below schedule during clean decay.
            let ratio = (lr / sched).clamp(0.0, 1.0);
            regret += (1.0 - ratio) * 0.05;
            loss = (loss - 0.0045 * ratio).max(0.45);
        }
    }

    // 2. Single and burst loss spikes: must detect spikes, recover, and never rollback.
    //    Uses default `rollback_enabled: false` so the unfixed baseline (which keeps
    //    excluded spike values inside `loss_window`) passes `false_rollbacks == 0` while
    //    still paying `trace_regret` for spurious post-spike divergence reductions.
    {
        let p = AdaptiveLrParams {
            spike_threshold: 2.5,
            spike_cooldown_steps: 8,
            spike_reduction_factor: 0.25,
            rollback_enabled: false,
            max_rollbacks: 3,
            ..default_params()
        };
        let mut core = AdaptiveLrCore::new(p);
        core.set_total_steps(300);
        let spike_at = 130 + ((seed as usize) % 10);
        let burst_at = 210 + ((seed as usize) % 7);
        let mut saw_spike = false;
        let mut saw_recovery = false;
        for s in 0..320usize {
            let sched = 1e-4;
            let base = 2.0 * (-(s as f64) / 260.0).exp() + 0.8 + rng.next_signed(0.02);
            let loss = if s == spike_at || (burst_at..burst_at + 3).contains(&s) {
                base + 6.0 + rng.next_f64() * 4.0
            } else {
                base
            };
            let b0 = BYTES.load(Relaxed);
            let (lr, event) = black_box(core.step(black_box(s), black_box(loss), black_box(sched)));
            alloc_bytes += BYTES.load(Relaxed) - b0;
            check_lr_bounds(lr, sched, p.min_lr, "spikes", s);
            match event {
                LrEvent::SpikeDetected { .. } => {
                    saw_spike = true;
                    // On a spike step, staying near full LR is bad; reduced LR is ideal.
                    regret += (lr / sched) * 0.5;
                }
                LrEvent::SpikeRecovered => {
                    saw_recovery = true;
                    spike_recoveries += 1;
                }
                LrEvent::RollbackTriggered { .. } | LrEvent::EarlyStop { .. } => {
                    false_rollbacks += 1;
                }
                _ => {
                    if s == spike_at || (burst_at..burst_at + 3).contains(&s) {
                        regret += (lr / sched) * 0.5;
                    }
                    let _ = core.should_snapshot_best(s);
                }
            }
            if !matches!(event, LrEvent::SpikeDetected { .. }) && s > spike_at + 20 && s < burst_at
            {
                regret += (1.0 - lr / sched) * 0.04;
            }
        }
        assert!(
            saw_spike,
            "seed {seed}: failed to detect transient loss spike"
        );
        assert!(
            saw_recovery,
            "seed {seed}: failed to recover after transient loss spike"
        );
    }

    // 3. Plateau stall: should reduce LR, never rollback.
    {
        let p = AdaptiveLrParams {
            plateau_patience: 40,
            plateau_factor: 0.5,
            plateau_min_delta: 5e-4,
            plateau_max_reductions: 4,
            rollback_enabled: true,
            max_rollbacks: 3,
            ..default_params()
        };
        let mut core = AdaptiveLrCore::new(p);
        core.set_total_steps(200);
        let mut reduced = false;
        let mut loss = 1.6;
        for s in 0..320usize {
            let sched = 1e-4;
            let cur = loss + rng.next_signed(0.002);
            let b0 = BYTES.load(Relaxed);
            let (lr, event) = black_box(core.step(black_box(s), black_box(cur), black_box(sched)));
            alloc_bytes += BYTES.load(Relaxed) - b0;
            check_lr_bounds(lr, sched, p.min_lr, "plateau", s);
            match event {
                LrEvent::PlateauReduced { .. } => {
                    reduced = true;
                    plateau_reductions += 1;
                    // Once LR drops, closed-loop loss escapes the plateau slightly.
                    loss -= 0.05;
                }
                LrEvent::RollbackTriggered { .. } | LrEvent::EarlyStop { .. } => {
                    false_rollbacks += 1;
                }
                _ => {
                    let _ = core.should_snapshot_best(s);
                }
            }
            if s >= 120 && !reduced {
                regret += 0.05;
            }
        }
        assert!(reduced, "seed {seed}: failed to detect plateau stall");
    }

    // 4. Genuine divergence needing rollback: must catch divergence and trigger rollback.
    {
        let p = AdaptiveLrParams {
            divergence_window: 20,
            divergence_slope_threshold: 0.005,
            divergence_confirmation: 2,
            divergence_cooldown_steps: 20,
            max_divergence_reductions: 4,
            spike_threshold: 100.0,
            rollback_enabled: true,
            max_rollbacks: 3,
            rollback_lr_factor: 0.5,
            warmup_fraction: 0.10,
            ..default_params()
        };
        let mut core = AdaptiveLrCore::new(p);
        core.set_total_steps(300);
        let mut loss = 2.0;
        let diverge_start = 100 + ((seed as usize) % 15);
        let mut saw_rollback = false;
        let mut diverged_steps = 0usize;
        for s in 0..320usize {
            let sched = 1e-4;
            let cur = if s >= diverge_start && !saw_rollback {
                loss += 0.12 + rng.next_f64() * 0.05;
                diverged_steps += 1;
                loss
            } else if saw_rollback {
                loss = (loss - 0.02).max(1.2);
                loss + rng.next_signed(0.01)
            } else {
                loss = (loss - 0.008).max(1.3);
                loss + rng.next_signed(0.01)
            };
            let b0 = BYTES.load(Relaxed);
            let (lr, event) = black_box(core.step(black_box(s), black_box(cur), black_box(sched)));
            alloc_bytes += BYTES.load(Relaxed) - b0;
            check_lr_bounds(lr, sched, p.min_lr, "divergence", s);
            match event {
                LrEvent::RollbackTriggered { .. } => {
                    saw_rollback = true;
                    real_rollbacks += 1;
                    // Reward faster detection (fewer wasted divergent steps).
                    regret += (diverged_steps as f64) * 0.05;
                    loss = core.best_ema_loss;
                }
                LrEvent::Scheduled => {
                    let _ = core.should_snapshot_best(s);
                }
                _ => {}
            }
        }
        assert!(
            saw_rollback,
            "seed {seed}: failed to trigger rollback on real divergence"
        );
    }

    // 5. Noisy warmup (LoRA init rise during grace period): must never rollback.
    {
        let p = lora_params();
        let mut core = AdaptiveLrCore::new(p);
        core.set_total_steps(1000);
        core.set_warmup_steps(120);
        for s in 0..290usize {
            let sched = 1e-4 * ((s + 1) as f64 / 120.0).min(1.0);
            let rise = if s < 40 {
                0.95 + (s as f64) * 0.02
            } else {
                1.75 - ((s - 40) as f64) * 0.004
            };
            let loss = rise + rng.next_signed(0.04);
            let b0 = BYTES.load(Relaxed);
            let (lr, event) = black_box(core.step(black_box(s), black_box(loss), black_box(sched)));
            alloc_bytes += BYTES.load(Relaxed) - b0;
            check_lr_bounds(lr, sched, p.min_lr, "warmup", s);
            if matches!(
                event,
                LrEvent::RollbackTriggered { .. } | LrEvent::EarlyStop { .. }
            ) {
                false_rollbacks += 1;
            }
            if matches!(event, LrEvent::Scheduled) {
                let _ = core.should_snapshot_best(s);
            }
        }
        // Control reset check.
        let b0 = BYTES.load(Relaxed);
        let (reset_lr, reset_ev) = black_box(core.apply_control(LrControl::ResetLr, 1e-4));
        alloc_bytes += BYTES.load(Relaxed) - b0;
        assert!(matches!(reset_ev, LrEvent::Scheduled));
        check_lr_bounds(reset_lr, 1e-4, p.min_lr, "reset", 0);
    }

    assert!(regret.is_finite(), "seed {seed}: non-finite trace_regret");

    SeedResult {
        trace_regret: regret,
        false_rollbacks,
        alloc_bytes,
        real_rollbacks,
        spike_recoveries,
        plateau_reductions,
    }
}

fn main() {
    let mut samples = String::from("[");
    let mut receipt_rows = String::from("[");
    let mut regret_sum = 0.0f64;

    for (i, &seed) in SEEDS.iter().enumerate() {
        let live_before = LIVE.load(Relaxed);
        let pass1 = run_seed_once(seed);
        let pass2 = run_seed_once(seed);
        let live_after = LIVE.load(Relaxed);
        assert_eq!(
            live_after, live_before,
            "seed {seed}: heap leak detected: live_before={live_before}, live_after={live_after}"
        );
        assert!(
            (pass1.trace_regret - pass2.trace_regret).abs() <= 1e-12,
            "seed {seed}: non-deterministic trace_regret {} vs {}",
            pass1.trace_regret,
            pass2.trace_regret
        );
        assert_eq!(pass1.false_rollbacks, pass2.false_rollbacks);
        assert_eq!(pass1.alloc_bytes, pass2.alloc_bytes);
        assert_eq!(pass1.real_rollbacks, pass2.real_rollbacks);

        let regret = pass1.trace_regret;
        regret_sum += regret;
        if i > 0 {
            samples.push(',');
            receipt_rows.push(',');
        }
        samples.push_str(&format!(
            "{{\"seed\":{seed},\"metrics\":{{\"trace_regret\":{regret:.6},\"false_rollbacks\":{},\"alloc_bytes\":{}}}}}",
            pass1.false_rollbacks, pass1.alloc_bytes
        ));
        receipt_rows.push_str(&format!(
            "{{\"seed\":{seed},\"trace_regret\":{regret:.6},\"false_rollbacks\":{},\"real_rollbacks\":{},\"spike_recoveries\":{},\"plateau_reductions\":{},\"alloc_bytes\":{}}}",
            pass1.false_rollbacks,
            pass1.real_rollbacks,
            pass1.spike_recoveries,
            pass1.plateau_reductions,
            pass1.alloc_bytes
        ));
    }
    samples.push(']');
    receipt_rows.push(']');

    let receipt = format!(
        "{{\"schema\":\"pmetal.challenge_receipt.v1\",\"challenge\":\"trainer-adaptive-lr\",\"regret_sum\":{regret_sum:.6},\"samples\":{receipt_rows}}}"
    );
    let escaped_receipt = receipt.replace('\\', "\\\\").replace('"', "\\\"");
    println!("{{\"samples\":{samples},\"receipt\":\"{escaped_receipt}\"}}");
}
