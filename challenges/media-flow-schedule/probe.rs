//! Count requested heap bytes across flow-matching Euler schedule math with
//! an independent f64 analytical reference oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-image/src/flow_schedule.rs"]
mod flow_schedule;
use flow_schedule::{
    DynamicShiftParams, FlowScheduleError, build_flow_schedule, calculate_dynamic_shift,
    resolve_effective_shift,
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

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn oracle_dynamic_shift_f64(image_seq_len: usize, params: &DynamicShiftParams) -> f64 {
    let denom = params
        .max_image_seq_len
        .saturating_sub(params.base_image_seq_len)
        .max(1) as f64;
    let m = (f64::from(params.max_shift) - f64::from(params.base_shift)) / denom;
    let b = f64::from(params.base_shift) - m * (params.base_image_seq_len as f64);
    (image_seq_len as f64) * m + b
}

fn oracle_effective_shift_f64(
    static_shift: f32,
    use_dynamic: bool,
    base_shift: f32,
    mu: Option<f32>,
) -> f64 {
    if use_dynamic {
        f64::from(mu.unwrap_or(base_shift)).exp()
    } else {
        f64::from(static_shift)
    }
}

fn verify_schedule(
    steps: usize,
    train_t: usize,
    shift: f32,
    sigmas: &[f32],
    timesteps: &[f32],
) {
    assert_eq!(sigmas.len(), steps + 1, "sigmas length mismatch");
    assert_eq!(timesteps.len(), steps, "timesteps length mismatch");
    assert!(
        sigmas.iter().all(|v| v.is_finite()),
        "non-finite sigma detected"
    );
    assert!(
        timesteps.iter().all(|v| v.is_finite()),
        "non-finite timestep detected"
    );
    assert_eq!(sigmas[steps], 0.0_f32, "terminal sigma must be exactly 0.0");
    assert!(
        (f64::from(sigmas[0]) - 1.0).abs() <= 1.0e-5,
        "initial sigma must be 1.0, got {}",
        sigmas[0]
    );
    assert!(
        sigmas.windows(2).all(|w| w[0] > w[1] && w[1] >= 0.0),
        "sigmas must strictly decrease to zero"
    );

    let max_t = train_t as f64;
    let min_sigma = 1.0 / max_t;
    let s = f64::from(shift);
    for i in 0..steps {
        let frac = if steps == 1 {
            0.0
        } else {
            i as f64 / (steps - 1) as f64
        };
        let t_norm = 1.0 - frac * (1.0 - min_sigma);
        let num = s * t_norm;
        let expected_sigma = num / ((1.0 - t_norm) + num);
        let expected_ts = expected_sigma * max_t;
        assert!(
            (f64::from(sigmas[i]) - expected_sigma).abs() <= 1.0e-5,
            "sigma[{i}] mismatch for steps={steps} train_t={train_t} shift={shift}: actual={}, expected={expected_sigma}",
            sigmas[i]
        );
        assert!(
            (f64::from(timesteps[i]) - expected_ts).abs() <= 1.0e-5 * max_t,
            "timestep[{i}] mismatch for steps={steps} train_t={train_t} shift={shift}: actual={}, expected={expected_ts}",
            timesteps[i]
        );
    }
}

#[inline(never)]
fn run_pass(seed: u64) -> usize {
    let mut rng = SplitMix64(seed);
    let mut bytes = 0usize;

    let param_sets = [
        DynamicShiftParams::default(),
        DynamicShiftParams {
            base_shift: 0.35,
            max_shift: 1.45,
            base_image_seq_len: 128,
            max_image_seq_len: 8192,
        },
        // Degenerate range exercises saturating_sub(...).max(1) guard.
        DynamicShiftParams {
            base_shift: 0.5,
            max_shift: 1.15,
            base_image_seq_len: 512,
            max_image_seq_len: 256,
        },
    ];
    let seq_lens = [0usize, 64, 256, 512, 1024, 2048, 4096, 8192, 16384];
    let step_counts = [1usize, 2, 4, 8, 16, 20, 28, 30, 50, 64, 100, 128, 250, 500];
    let train_steps = [100usize, 1000, 2000];
    let static_shifts = [0.5_f32, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0];

    let live_before = LIVE.load(Relaxed);

    // 1. Dynamic shift and effective shift resolution across resolutions.
    for (param_idx, params) in param_sets.iter().enumerate() {
        for &seq_len in &seq_lens {
            let before = BYTES.load(Relaxed);
            let mu = calculate_dynamic_shift(black_box(seq_len), black_box(params));
            bytes += BYTES.load(Relaxed) - before;
            let expected_mu = oracle_dynamic_shift_f64(seq_len, params);
            assert!(mu.is_finite(), "mu must be finite");
            assert!(
                (f64::from(mu) - expected_mu).abs() <= 1.0e-4 * expected_mu.abs().max(1.0),
                "mu mismatch for seq_len={seq_len}: actual={mu}, expected={expected_mu}"
            );

            // Skip exp()/schedule build on the degenerate range test where mu overflows f32::exp.
            if param_idx == 2 {
                continue;
            }

            let before = BYTES.load(Relaxed);
            let eff_some = resolve_effective_shift(
                black_box(1.0),
                black_box(true),
                black_box(params.base_shift),
                black_box(Some(mu)),
            );
            let eff_none = resolve_effective_shift(
                black_box(1.0),
                black_box(true),
                black_box(params.base_shift),
                black_box(None),
            );
            let eff_static = resolve_effective_shift(
                black_box(3.0),
                black_box(false),
                black_box(params.base_shift),
                black_box(Some(mu)),
            );
            bytes += BYTES.load(Relaxed) - before;

            let exp_some = oracle_effective_shift_f64(1.0, true, params.base_shift, Some(mu));
            let exp_none = oracle_effective_shift_f64(1.0, true, params.base_shift, None);
            assert!(
                (f64::from(eff_some) - exp_some).abs() <= 1.0e-4 * exp_some.abs().max(1.0),
                "eff_some mismatch: {eff_some} vs {exp_some}"
            );
            assert!(
                (f64::from(eff_none) - exp_none).abs() <= 1.0e-4 * exp_none.abs().max(1.0),
                "eff_none mismatch: {eff_none} vs {exp_none}"
            );
            assert_eq!(eff_static, 3.0_f32, "static shift must pass through unchanged");

            // Pair dynamic shift with a subset of inference step counts.
            let dyn_steps = step_counts[rng.next_usize(9)]; // 1..=50
            let dyn_train = train_steps[rng.next_usize(train_steps.len())];
            let before = BYTES.load(Relaxed);
            let sched = build_flow_schedule(
                black_box(dyn_steps),
                black_box(dyn_train),
                black_box(eff_some),
            )
            .expect("dynamic schedule must succeed");
            bytes += BYTES.load(Relaxed) - before;
            verify_schedule(dyn_steps, dyn_train, eff_some, &sched.sigmas, &sched.timesteps);
        }
    }

    // 2. Static shift grid across all step counts and training timestep counts.
    for &steps in &step_counts {
        let train_t = train_steps[rng.next_usize(train_steps.len())];
        let shift = static_shifts[rng.next_usize(static_shifts.len())];
        let before = BYTES.load(Relaxed);
        let sched = build_flow_schedule(black_box(steps), black_box(train_t), black_box(shift))
            .expect("static schedule must succeed");
        bytes += BYTES.load(Relaxed) - before;
        verify_schedule(steps, train_t, shift, &sched.sigmas, &sched.timesteps);
    }

    // 3. Extra deterministic repeated medium-step builds matching diffusion loops.
    for _ in 0..8 {
        let steps = 20 + rng.next_usize(45);
        let train_t = 1000;
        let seq_len = 256 + rng.next_usize(3841);
        let params = &param_sets[0];
        let before = BYTES.load(Relaxed);
        let mu = calculate_dynamic_shift(black_box(seq_len), black_box(params));
        let eff = resolve_effective_shift(
            black_box(1.0),
            black_box(true),
            black_box(params.base_shift),
            black_box(Some(mu)),
        );
        let sched = build_flow_schedule(black_box(steps), black_box(train_t), black_box(eff))
            .expect("loop schedule must succeed");
        bytes += BYTES.load(Relaxed) - before;
        verify_schedule(steps, train_t, eff, &sched.sigmas, &sched.timesteps);
    }

    // 4. Fail-closed validation checks.
    assert_eq!(
        build_flow_schedule(black_box(0), black_box(1000), black_box(1.0)),
        Err(FlowScheduleError::ZeroInferenceSteps)
    );
    assert_eq!(
        build_flow_schedule(black_box(4), black_box(0), black_box(1.0)),
        Err(FlowScheduleError::InvalidShift)
    );
    for bad in [
        0.0_f32,
        -0.0,
        -1.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert_eq!(
            build_flow_schedule(black_box(4), black_box(1000), black_box(bad)),
            Err(FlowScheduleError::InvalidShift)
        );
    }
    assert!(matches!(
        build_flow_schedule(black_box(usize::MAX), black_box(1000), black_box(1.0)),
        Err(FlowScheduleError::AllocationFailed { .. })
    ));

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    let mut bytes = run_pass(0x2f6e_2b1f_9d43_a7c5);
    bytes += run_pass(0x8c1b_54e0_3a7f_d291);
    println!("{{\"score\":{bytes}}}");
}
