//! Allocation counts and f64 oracle checks for continual guard KL and gate evaluation.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-trainer/src/continual_guard/gates_math.rs"]
mod gates_math;
use gates_math::{
    AnchorInputs, AnchorSummary, AnchorThresholds, GateMathError, OffSubjectSummary,
    OffSubjectThresholds, ProbeObservation, evaluate_anchor_gate, evaluate_off_subject_gate,
    kl_divergence_from_logits, log_sum_exp,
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
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    fn next_range_f32(&mut self, lo: f64, hi: f64) -> f32 {
        (lo + (hi - lo) * self.next_f64()) as f32
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn oracle_lse(logits: &[f32]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &v in logits {
        let x = v as f64;
        if x > m {
            m = x;
        }
    }
    let mut acc = 0.0f64;
    for &v in logits {
        acc += (v as f64 - m).exp();
    }
    m + acc.ln()
}

fn oracle_kl(base: &[f32], edited: &[f32]) -> Result<f64, &'static str> {
    if base.is_empty() || base.len() != edited.len() {
        return Err("logits");
    }
    if base.iter().any(|v| !v.is_finite()) || edited.iter().any(|v| !v.is_finite()) {
        return Err("logits");
    }
    let lse_b = oracle_lse(base);
    let lse_e = oracle_lse(edited);
    let mut kl = 0.0f64;
    for (&b, &e) in base.iter().zip(edited.iter()) {
        let log_p = b as f64 - lse_b;
        let log_q = e as f64 - lse_e;
        let p = log_p.exp();
        if p > 0.0 {
            kl += p * (log_p - log_q);
        }
    }
    if !kl.is_finite() {
        return Err("kl_divergence");
    }
    Ok(kl.max(0.0))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum OracleOffSubjectError {
    InsufficientProbes {
        provided: usize,
        required: usize,
    },
    InvalidMetric(&'static str),
    AuditFailed {
        max_kl: f64,
        mean_kl: f64,
        firing_rate: f64,
        firing_drift: f64,
        fired_probes: usize,
        total_probes: usize,
    },
}

fn oracle_off_subject(
    baseline_firing_rate: f64,
    probes: &[(&str, f64, f64)],
    t: &OffSubjectThresholds,
) -> Result<OffSubjectSummary, OracleOffSubjectError> {
    let required = t.min_off_subject_probes.max(1);
    let total = probes.len();
    if total < required {
        return Err(OracleOffSubjectError::InsufficientProbes {
            provided: total,
            required,
        });
    }
    if !baseline_firing_rate.is_finite() || !(0.0..=1.0).contains(&baseline_firing_rate) {
        return Err(OracleOffSubjectError::InvalidMetric("baseline_firing_rate"));
    }
    let mut max_kl = 0.0f64;
    let mut sum_kl = 0.0f64;
    let mut fired = 0usize;
    for &(_id, kl, firing) in probes {
        if !kl.is_finite() || kl < 0.0 {
            return Err(OracleOffSubjectError::InvalidMetric("probe.kl_divergence"));
        }
        if !firing.is_finite() || firing < 0.0 {
            return Err(OracleOffSubjectError::InvalidMetric(
                "probe.firing_magnitude",
            ));
        }
        if kl > max_kl {
            max_kl = kl;
        }
        sum_kl += kl;
        if firing > t.firing_magnitude_threshold || kl > t.firing_kl_threshold {
            fired += 1;
        }
    }
    let mean_kl = sum_kl / total as f64;
    let firing_rate = fired as f64 / total as f64;
    let firing_rate_drift = (firing_rate - baseline_firing_rate).max(0.0);
    if max_kl > t.max_probe_kl
        || mean_kl > t.max_mean_kl
        || firing_rate > t.max_off_subject_firing_rate
        || firing_rate_drift > t.max_firing_rate_drift
    {
        return Err(OracleOffSubjectError::AuditFailed {
            max_kl,
            mean_kl,
            firing_rate,
            firing_drift: firing_rate_drift,
            fired_probes: fired,
            total_probes: total,
        });
    }
    Ok(OffSubjectSummary {
        total_probes: total,
        fired_probes: fired,
        firing_rate,
        firing_rate_drift,
        max_kl,
        mean_kl,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum OracleAnchorError {
    InvalidMetric(&'static str),
    Regression {
        sample_count: usize,
        loss_delta: f64,
        accuracy_drop: f64,
    },
}

fn oracle_anchor(
    m: &AnchorInputs,
    t: &AnchorThresholds,
) -> Result<AnchorSummary, OracleAnchorError> {
    for (name, v) in [
        ("baseline_loss", m.baseline_loss),
        ("post_loss", m.post_loss),
        ("baseline_accuracy", m.baseline_accuracy),
        ("post_accuracy", m.post_accuracy),
    ] {
        if !v.is_finite() {
            return Err(OracleAnchorError::InvalidMetric(name));
        }
    }
    if !(0.0..=1.0).contains(&m.baseline_accuracy) || !(0.0..=1.0).contains(&m.post_accuracy) {
        return Err(OracleAnchorError::InvalidMetric("anchor_accuracy"));
    }
    let loss_delta = m.post_loss - m.baseline_loss;
    let accuracy_drop = m.baseline_accuracy - m.post_accuracy;
    if m.sample_count < t.min_anchor_samples
        || loss_delta > t.max_anchor_loss_increase
        || accuracy_drop > t.max_anchor_accuracy_drop
    {
        return Err(OracleAnchorError::Regression {
            sample_count: m.sample_count,
            loss_delta,
            accuracy_drop,
        });
    }
    Ok(AnchorSummary {
        sample_count: m.sample_count,
        loss_delta,
        accuracy_drop,
    })
}

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        actual.is_finite(),
        "{label}: actual is non-finite ({actual})"
    );
    let tol = 1e-9 * (1.0 + expected.abs());
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.12e} expected={expected:.12e} tol={tol:.3e}"
    );
}

fn default_off_thresholds() -> OffSubjectThresholds {
    OffSubjectThresholds {
        min_off_subject_probes: 256,
        max_probe_kl: 0.05,
        max_mean_kl: 0.01,
        firing_magnitude_threshold: 0.01,
        firing_kl_threshold: 0.01,
        max_off_subject_firing_rate: 0.05,
        max_firing_rate_drift: 0.02,
    }
}

fn default_anchor_thresholds() -> AnchorThresholds {
    AnchorThresholds {
        min_anchor_samples: 1,
        max_anchor_loss_increase: 0.02,
        max_anchor_accuracy_drop: 0.005,
    }
}

fn check_kl_case(base: &[f32], edited: &[f32], label: &str) -> usize {
    let expected = oracle_kl(base, edited);
    let start = BYTES.load(Relaxed);
    let actual = black_box(kl_divergence_from_logits(
        black_box(base),
        black_box(edited),
    ));
    let cost = BYTES.load(Relaxed) - start;
    match (actual, expected) {
        (Ok(a), Ok(e)) => assert_close(a, e, label),
        (Err(GateMathError::InvalidMetric { metric, .. }), Err(exp_metric)) => {
            assert_eq!(metric, exp_metric, "{label}: metric mismatch");
        }
        (a, e) => panic!("{label}: result mismatch actual={a:?} expected={e:?}"),
    }
    cost
}

fn check_off_subject_case(
    baseline_firing_rate: f64,
    probes: &[(&str, f64, f64)],
    thresholds: &OffSubjectThresholds,
    label: &str,
) -> usize {
    let expected = oracle_off_subject(baseline_firing_rate, probes, thresholds);
    let start = BYTES.load(Relaxed);
    let iter = probes.iter().map(
        |&(probe_id, kl_divergence, firing_magnitude)| ProbeObservation {
            probe_id,
            kl_divergence,
            firing_magnitude,
        },
    );
    let actual = black_box(evaluate_off_subject_gate(
        black_box(baseline_firing_rate),
        iter,
        black_box(thresholds),
    ));
    let cost = BYTES.load(Relaxed) - start;
    match (actual, expected) {
        (Ok(a), Ok(e)) => {
            assert_eq!(a.total_probes, e.total_probes, "{label}: total_probes");
            assert_eq!(a.fired_probes, e.fired_probes, "{label}: fired_probes");
            assert_close(a.firing_rate, e.firing_rate, label);
            assert_close(a.firing_rate_drift, e.firing_rate_drift, label);
            assert_close(a.max_kl, e.max_kl, label);
            assert_close(a.mean_kl, e.mean_kl, label);
        }
        (
            Err(GateMathError::InsufficientProbes { provided, required }),
            Err(OracleOffSubjectError::InsufficientProbes {
                provided: ep,
                required: er,
            }),
        ) => {
            assert_eq!(
                (provided, required),
                (ep, er),
                "{label}: insufficient probes"
            );
        }
        (
            Err(GateMathError::InvalidMetric { metric, .. }),
            Err(OracleOffSubjectError::InvalidMetric(em)),
        ) => {
            assert_eq!(metric, em, "{label}: invalid metric");
        }
        (
            Err(GateMathError::OffSubjectAuditFailed {
                max_kl,
                max_kl_limit,
                mean_kl,
                mean_kl_limit,
                firing_rate,
                firing_rate_limit,
                firing_drift,
                firing_drift_limit,
                fired_probes,
                total_probes,
            }),
            Err(OracleOffSubjectError::AuditFailed {
                max_kl: emax,
                mean_kl: emean,
                firing_rate: erate,
                firing_drift: edrift,
                fired_probes: efired,
                total_probes: etotal,
            }),
        ) => {
            assert_close(max_kl, emax, label);
            assert_close(mean_kl, emean, label);
            assert_close(firing_rate, erate, label);
            assert_close(firing_drift, edrift, label);
            assert_eq!((fired_probes, total_probes), (efired, etotal), "{label}");
            assert_eq!(max_kl_limit, thresholds.max_probe_kl, "{label}");
            assert_eq!(mean_kl_limit, thresholds.max_mean_kl, "{label}");
            assert_eq!(
                firing_rate_limit, thresholds.max_off_subject_firing_rate,
                "{label}"
            );
            assert_eq!(
                firing_drift_limit, thresholds.max_firing_rate_drift,
                "{label}"
            );
        }
        (a, e) => panic!("{label}: result mismatch actual={a:?} expected={e:?}"),
    }
    cost
}

fn check_anchor_case(inputs: &AnchorInputs, thresholds: &AnchorThresholds, label: &str) -> usize {
    let expected = oracle_anchor(inputs, thresholds);
    let start = BYTES.load(Relaxed);
    let actual = black_box(evaluate_anchor_gate(
        black_box(inputs),
        black_box(thresholds),
    ));
    let cost = BYTES.load(Relaxed) - start;
    match (actual, expected) {
        (Ok(a), Ok(e)) => {
            assert_eq!(a.sample_count, e.sample_count, "{label}: sample_count");
            assert_close(a.loss_delta, e.loss_delta, label);
            assert_close(a.accuracy_drop, e.accuracy_drop, label);
        }
        (
            Err(GateMathError::InvalidMetric { metric, .. }),
            Err(OracleAnchorError::InvalidMetric(em)),
        ) => {
            assert_eq!(metric, em, "{label}: invalid metric");
        }
        (
            Err(GateMathError::AnchorRegression {
                sample_count,
                min_samples,
                loss_delta,
                max_loss_increase,
                accuracy_drop,
                max_accuracy_drop,
            }),
            Err(OracleAnchorError::Regression {
                sample_count: esc,
                loss_delta: eld,
                accuracy_drop: ead,
            }),
        ) => {
            assert_eq!(sample_count, esc, "{label}");
            assert_eq!(min_samples, thresholds.min_anchor_samples, "{label}");
            assert_close(loss_delta, eld, label);
            assert_close(accuracy_drop, ead, label);
            assert_eq!(
                max_loss_increase, thresholds.max_anchor_loss_increase,
                "{label}"
            );
            assert_eq!(
                max_accuracy_drop, thresholds.max_anchor_accuracy_drop,
                "{label}"
            );
        }
        (a, e) => panic!("{label}: result mismatch actual={a:?} expected={e:?}"),
    }
    cost
}

#[inline(never)]
fn run_round(seed: u64) -> usize {
    let mut rng = SplitMix64(seed);
    let probe_ids: Vec<String> = (0..320)
        .map(|i| format!("off-subject-probe-{i:03}"))
        .collect();
    let mut score = 0usize;

    let live_before = LIVE.load(Relaxed);
    {
        // 1. Extreme logit magnitudes and log_sum_exp stability checks.
        let extreme_cases: &[(&[f32], &[f32], &str)] = &[
            (
                &[1000.0, 1000.0, 1000.0],
                &[1000.0, 1000.0, 1000.0],
                "pos1000-eq",
            ),
            (
                &[-1000.0, -1000.0, -1000.0],
                &[-1000.0, -1000.0, -1000.0],
                "neg1000-eq",
            ),
            (&[1000.0, -1000.0], &[-1000.0, 1000.0], "opposite-1000"),
            (
                &[1000.0, 999.0, 998.0, -1000.0],
                &[999.5, 999.0, 997.0, -999.0],
                "mixed-1000",
            ),
            (
                &[f32::MIN_POSITIVE, -f32::MIN_POSITIVE],
                &[-f32::MIN_POSITIVE, f32::MIN_POSITIVE],
                "subnormal-pair",
            ),
            (&[1.0, 2.0, -0.5], &[1.0, 2.0, -0.5], "small-identical"),
            (&[2.0, 0.0, -1.0], &[0.0, 2.0, -1.0], "small-shifted"),
        ];
        for &(b, e, label) in extreme_cases {
            let lse_start = BYTES.load(Relaxed);
            let lse_b = black_box(log_sum_exp(black_box(b)));
            let lse_e = black_box(log_sum_exp(black_box(e)));
            score += BYTES.load(Relaxed) - lse_start;
            assert_close(lse_b, oracle_lse(b), label);
            assert_close(lse_e, oracle_lse(e), label);
            score += check_kl_case(b, e, label);
        }

        // Randomized large logit vectors spanning [-1000, 1000] and [-12, 12].
        for &len in &[64usize, 512, 2048] {
            let base_wide: Vec<f32> = (0..len)
                .map(|_| rng.next_range_f32(-1000.0, 1000.0))
                .collect();
            let edit_wide: Vec<f32> = base_wide
                .iter()
                .map(|&v| v + rng.next_range_f32(-2.0, 2.0))
                .collect();
            let lse_start = BYTES.load(Relaxed);
            let lse_val = black_box(log_sum_exp(black_box(&base_wide)));
            score += BYTES.load(Relaxed) - lse_start;
            assert_close(lse_val, oracle_lse(&base_wide), "rand-wide-lse");
            score += check_kl_case(&base_wide, &edit_wide, "rand-wide-kl");

            let base_tight: Vec<f32> = (0..len).map(|_| rng.next_range_f32(-12.0, 12.0)).collect();
            let edit_tight: Vec<f32> = base_tight
                .iter()
                .map(|&v| v + rng.next_range_f32(-0.5, 0.5))
                .collect();
            score += check_kl_case(&base_tight, &edit_tight, "rand-tight-kl");
        }

        // 2. Empty, mismatched, and NaN/Inf fail-closed KL checks.
        let invalid_kl: &[(&[f32], &[f32], &str)] = &[
            (&[], &[], "empty-both"),
            (&[1.0], &[], "empty-edited"),
            (&[], &[1.0], "empty-base"),
            (&[1.0, 2.0], &[1.0], "len-mismatch"),
            (&[f32::NAN, 1.0], &[0.0, 1.0], "nan-base-start"),
            (&[0.0, 1.0], &[1.0, f32::NAN], "nan-edit-end"),
            (&[f32::INFINITY, 0.0], &[0.0, 0.0], "pos-inf-base"),
            (&[0.0, 0.0], &[0.0, f32::NEG_INFINITY], "neg-inf-edit"),
        ];
        for &(b, e, label) in invalid_kl {
            score += check_kl_case(b, e, label);
        }

        // 3. Off-subject gate firing decisions, boundaries, and fail-closed errors.
        let t = default_off_thresholds();
        let base_probes: Vec<(&str, f64, f64)> = probe_ids
            .iter()
            .take(256)
            .map(|id| {
                let kl = 0.0005 + 0.002 * rng.next_f64();
                let firing = 0.0005 + 0.002 * rng.next_f64();
                (id.as_str(), kl, firing)
            })
            .collect();
        score += check_off_subject_case(0.0, &base_probes, &t, "off-clean-256");
        score += check_off_subject_case(0.05, &base_probes, &t, "off-negative-drift-clamped");

        // Exact equality at firing thresholds must NOT fire.
        let mut eq_probes = base_probes.clone();
        for p in eq_probes.iter_mut().take(32) {
            p.1 = t.firing_kl_threshold;
            p.2 = t.firing_magnitude_threshold;
        }
        score += check_off_subject_case(0.0, &eq_probes, &t, "off-threshold-eq-no-fire");

        // Exactly 5/256 (~1.95% <= 2% drift and <= 5% rate) firing passes.
        let mut pass_fire = base_probes.clone();
        for (i, p) in pass_fire.iter_mut().take(5).enumerate() {
            if i % 2 == 0 {
                p.2 = t.firing_magnitude_threshold + 1e-6;
            } else {
                p.1 = t.firing_kl_threshold + 1e-6;
            }
        }
        score += check_off_subject_case(0.0, &pass_fire, &t, "off-5-firing-pass");

        // Insufficient probes (255 < 256, and min=0 still enforces >= 1).
        score += check_off_subject_case(0.0, &base_probes[..255], &t, "off-255-insufficient");
        let min_zero = OffSubjectThresholds {
            min_off_subject_probes: 0,
            ..t
        };
        score += check_off_subject_case(0.0, &[], &min_zero, "off-empty-min-zero");

        // Isolated gate failures: max_kl, mean_kl, firing_rate, firing_rate_drift.
        let mut fail_max_kl = base_probes.clone();
        fail_max_kl[rng.next_usize(256)].1 = t.max_probe_kl + 1e-4;
        score += check_off_subject_case(0.0, &fail_max_kl, &t, "off-fail-max-kl");

        let mut fail_mean_kl = base_probes.clone();
        for p in &mut fail_mean_kl {
            p.1 = 0.012;
            p.2 = 0.001;
        }
        let loose_fire = OffSubjectThresholds {
            firing_kl_threshold: 0.05,
            ..t
        };
        score += check_off_subject_case(0.0, &fail_mean_kl, &loose_fire, "off-fail-mean-kl");

        let mut fail_rate = base_probes.clone();
        for p in fail_rate.iter_mut().take(14) {
            p.2 = t.firing_magnitude_threshold + 0.01;
        }
        score += check_off_subject_case(0.04, &fail_rate, &t, "off-fail-firing-rate");

        let mut fail_drift = base_probes.clone();
        for p in fail_drift.iter_mut().take(8) {
            p.2 = t.firing_magnitude_threshold + 0.01;
        }
        score += check_off_subject_case(0.0, &fail_drift, &t, "off-fail-drift");

        // Invalid baseline firing rates and invalid probe metrics (fail-closed).
        for &bad_rate in &[-1e-6, 1.0001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            score += check_off_subject_case(bad_rate, &base_probes, &t, "off-bad-baseline-rate");
        }
        for &bad_val in &[-1e-9, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad_kl = base_probes.clone();
            bad_kl[17].1 = bad_val;
            score += check_off_subject_case(0.0, &bad_kl, &t, "off-bad-probe-kl");

            let mut bad_fire = base_probes.clone();
            bad_fire[29].2 = bad_val;
            score += check_off_subject_case(0.0, &bad_fire, &t, "off-bad-probe-firing");
        }

        // 4. Anchor gate checks: pass, exact boundaries, regressions, and NaN/Inf.
        let at = default_anchor_thresholds();
        let anchor_cases = [
            (
                AnchorInputs {
                    sample_count: 64,
                    baseline_loss: 1.42,
                    post_loss: 1.425,
                    baseline_accuracy: 0.875,
                    post_accuracy: 0.875,
                },
                "anchor-pass",
            ),
            (
                AnchorInputs {
                    sample_count: 1,
                    baseline_loss: 1.0,
                    post_loss: 1.02,
                    baseline_accuracy: 0.9,
                    post_accuracy: 0.895,
                },
                "anchor-boundary-pass",
            ),
            (
                AnchorInputs {
                    sample_count: 0,
                    baseline_loss: 1.0,
                    post_loss: 1.0,
                    baseline_accuracy: 0.9,
                    post_accuracy: 0.9,
                },
                "anchor-insufficient-samples",
            ),
            (
                AnchorInputs {
                    sample_count: 64,
                    baseline_loss: 1.2,
                    post_loss: 1.23,
                    baseline_accuracy: 0.9,
                    post_accuracy: 0.9,
                },
                "anchor-loss-regression",
            ),
            (
                AnchorInputs {
                    sample_count: 64,
                    baseline_loss: 1.2,
                    post_loss: 1.2,
                    baseline_accuracy: 0.9,
                    post_accuracy: 0.89,
                },
                "anchor-accuracy-regression",
            ),
            (
                AnchorInputs {
                    sample_count: 64,
                    baseline_loss: f64::NAN,
                    post_loss: 1.2,
                    baseline_accuracy: 0.9,
                    post_accuracy: 0.9,
                },
                "anchor-nan-base-loss",
            ),
            (
                AnchorInputs {
                    sample_count: 64,
                    baseline_loss: 1.2,
                    post_loss: f64::INFINITY,
                    baseline_accuracy: 0.9,
                    post_accuracy: 0.9,
                },
                "anchor-inf-post-loss",
            ),
            (
                AnchorInputs {
                    sample_count: 64,
                    baseline_loss: 1.2,
                    post_loss: 1.2,
                    baseline_accuracy: f64::NEG_INFINITY,
                    post_accuracy: 0.9,
                },
                "anchor-neginf-base-acc",
            ),
            (
                AnchorInputs {
                    sample_count: 64,
                    baseline_loss: 1.2,
                    post_loss: 1.2,
                    baseline_accuracy: 0.9,
                    post_accuracy: f64::NAN,
                },
                "anchor-nan-post-acc",
            ),
            (
                AnchorInputs {
                    sample_count: 64,
                    baseline_loss: 1.2,
                    post_loss: 1.2,
                    baseline_accuracy: -0.01,
                    post_accuracy: 0.9,
                },
                "anchor-oob-base-acc",
            ),
            (
                AnchorInputs {
                    sample_count: 64,
                    baseline_loss: 1.2,
                    post_loss: 1.2,
                    baseline_accuracy: 0.9,
                    post_accuracy: 1.01,
                },
                "anchor-oob-post-acc",
            ),
        ];
        for (inputs, label) in &anchor_cases {
            score += check_anchor_case(inputs, &at, label);
        }
    }

    let live_after = LIVE.load(Relaxed);
    assert_eq!(
        live_after, live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    score
}

fn main() {
    let mut score = run_round(0x9e37_79b9_7f4a_7c15);
    score += run_round(0xd1b5_4a32_d192_ed03);
    println!("{{\"score\":{score}}}");
}
