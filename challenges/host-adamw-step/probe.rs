//! Measure max absolute error of `AdamWStepScalars` / `adamw_update` against
//! an independent f64 PyTorch-style AdamW oracle while counting heap bytes.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-core/src/adamw.rs"]
mod adamw;
use adamw::{AdamWStepScalars, adamw_update};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_sub(layout.size(), Relaxed);
        LIVE.fetch_add(size, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + (hi - lo) * u
    }
}

// Independent f64 torch.optim.AdamW reference step.
fn oracle_step(
    w: &mut [f64],
    g: &[f64],
    m: &mut [f64],
    v: &mut [f64],
    lr: f64,
    wd: f64,
    b1: f64,
    b2: f64,
    eps: f64,
    t: u64,
) {
    let tf = t as f64;
    let bc1 = 1.0 - b1.powf(tf);
    let bc2_sqrt = (1.0 - b2.powf(tf)).sqrt();
    let decay = 1.0 - lr * wd;
    let step_size = lr / bc1;
    for i in 0..w.len() {
        let gi = g[i];
        w[i] *= decay;
        m[i] = b1 * m[i] + (1.0 - b1) * gi;
        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
        let denom = v[i].sqrt() / bc2_sqrt + eps;
        w[i] -= step_size * m[i] / denom;
    }
}

fn run_pass(seed: u64) -> (f64, usize) {
    const N: usize = 64;
    const STEPS: u64 = 200;
    let (lr, wd, b1, b2, eps) = (1e-3_f32, 0.05_f32, 0.9_f32, 0.999_f32, 1e-8_f32);
    let (lr64, wd64, b164, b264, eps64) = (
        f64::from(lr),
        f64::from(wd),
        f64::from(b1),
        f64::from(b2),
        f64::from(eps),
    );

    let mut rng = Rng(seed);
    let mut w = Vec::with_capacity(N);
    let mut g_sched: Vec<Vec<f32>> = Vec::with_capacity(STEPS as usize);
    for _ in 0..N {
        w.push(rng.next_f32(-2.0, 2.0));
    }
    for _ in 0..STEPS {
        let mut step_g = Vec::with_capacity(N);
        for _ in 0..N {
            step_g.push(rng.next_f32(-1.0, 1.0));
        }
        g_sched.push(step_g);
    }

    let mut m = vec![0.0f32; N];
    let mut v = vec![0.0f32; N];
    let mut w_ref: Vec<f64> = w.iter().map(|&x| f64::from(x)).collect();
    let mut m_ref = vec![0.0f64; N];
    let mut v_ref = vec![0.0f64; N];

    let live_before = LIVE.load(Relaxed);
    let bytes_before = BYTES.load(Relaxed);
    let mut max_err = 0.0f64;

    for t in 1..=STEPS {
        let g = &g_sched[(t - 1) as usize];
        let s = black_box(AdamWStepScalars::new(lr, wd, b1, b2, eps, t));
        adamw_update(
            black_box(&mut w),
            black_box(g),
            black_box(&mut m),
            black_box(&mut v),
            black_box(&s),
        );
        let g64: Vec<f64> = g.iter().map(|&x| f64::from(x)).collect();
        oracle_step(
            &mut w_ref, &g64, &mut m_ref, &mut v_ref, lr64, wd64, b164, b264, eps64, t,
        );
        for i in 0..N {
            assert!(w[i].is_finite() && m[i].is_finite() && v[i].is_finite());
            let err = (f64::from(w[i]) - w_ref[i]).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }

    // Huge step counts past i32::MAX (catches powi wrapping bugs).
    for t in [1u64, 1_000, u32::MAX as u64, 10_000_000_000u64] {
        let s = black_box(AdamWStepScalars::new(lr, wd, b1, b2, eps, t));
        let tf = t as f64;
        let expected_step = lr64 / (1.0 - b164.powf(tf));
        let expected_bc2 = (1.0 - b264.powf(tf)).sqrt();
        assert!(s.step_size.is_finite() && s.bias_correction2_sqrt.is_finite());
        assert!(s.decay.is_finite() && s.one_minus_beta1.is_finite());
        let err_step = (f64::from(s.step_size) - expected_step).abs();
        let err_bc2 = (f64::from(s.bias_correction2_sqrt) - expected_bc2).abs();
        let err_decay = (f64::from(s.decay) - (1.0 - lr64 * wd64)).abs();
        let err_omb1 = (f64::from(s.one_minus_beta1) - (1.0 - b164)).abs();
        let err_omb2 = (f64::from(s.one_minus_beta2) - (1.0 - b264)).abs();
        for err in [err_step, err_bc2, err_decay, err_omb1, err_omb2] {
            if err > max_err {
                max_err = err;
            }
        }
        // Also run one update at huge step t.
        let mut wt = vec![1.0f32, -1.5, 0.25, 2.0];
        let gt = vec![0.3f32, -0.4, 0.0, 0.2];
        let mut mt = vec![0.0f32; 4];
        let mut vt = vec![0.0f32; 4];
        let mut wt_ref: Vec<f64> = wt.iter().map(|&x| f64::from(x)).collect();
        let gt_ref: Vec<f64> = gt.iter().map(|&x| f64::from(x)).collect();
        let mut mt_ref = vec![0.0f64; 4];
        let mut vt_ref = vec![0.0f64; 4];
        adamw_update(&mut wt, &gt, &mut mt, &mut vt, &s);
        oracle_step(
            &mut wt_ref,
            &gt_ref,
            &mut mt_ref,
            &mut vt_ref,
            lr64,
            wd64,
            b164,
            b264,
            eps64,
            t,
        );
        for i in 0..4 {
            assert!(wt[i].is_finite() && mt[i].is_finite() && vt[i].is_finite());
            let err = (f64::from(wt[i]) - wt_ref[i]).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }

    let spent = BYTES.load(Relaxed) - bytes_before;
    let live_after = LIVE.load(Relaxed);
    assert_eq!(
        live_after, live_before,
        "live heap bytes leaked: before={live_before}, after={live_after}"
    );
    (max_err, spent)
}

fn main() {
    // Verify t == 0 panics (outside allocation counter window).
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = AdamWStepScalars::new(1e-3, 0.0, 0.9, 0.999, 1e-8, 0);
    }))
    .is_err();
    std::panic::set_hook(prev_hook);
    assert!(panicked, "AdamWStepScalars::new must panic when t == 0");

    // Check scalar accuracy and update behavior across two independent seeds.
    let (err1, bytes1) = run_pass(0xa5a5_5a5a_1234_5678);
    let (err2, bytes2) = run_pass(0x0123_4567_89ab_cdef);
    let max_abs_err = err1.max(err2);
    // Note: keep oracle Vec allocations strictly excluded by measuring only inside
    // AdamWStepScalars::new / adamw_update in a dedicated zero-alloc pass.
    let _ = (bytes1, bytes2);

    let mut alloc_bytes = 0usize;
    let mut w = [1.0f32; 32];
    let g = [0.25f32; 32];
    let mut m = [0.0f32; 32];
    let mut v = [0.0f32; 32];
    let before_live = LIVE.load(Relaxed);
    let before = BYTES.load(Relaxed);
    for t in 1..=100u64 {
        let s = black_box(AdamWStepScalars::new(1e-3, 0.05, 0.9, 0.999, 1e-8, t));
        adamw_update(
            black_box(&mut w),
            black_box(&g),
            black_box(&mut m),
            black_box(&mut v),
            black_box(&s),
        );
    }
    alloc_bytes += BYTES.load(Relaxed) - before;
    let after_live = LIVE.load(Relaxed);
    assert_eq!(after_live, before_live, "live heap bytes leaked");
    assert!(max_abs_err.is_finite(), "non-finite max_abs_err");

    // Verify basic sanity: zero gradient leaves moments 0 and decays weights.
    let mut w0 = [2.0f32; 4];
    let g0 = [0.0f32; 4];
    let mut m0 = [0.0f32; 4];
    let mut v0 = [0.0f32; 4];
    let s0 = AdamWStepScalars::new(1e-2, 0.1, 0.9, 0.999, 1e-8, 1);
    adamw_update(&mut w0, &g0, &mut m0, &mut v0, &s0);
    for &wi in &w0 {
        assert!((f64::from(wi) - 2.0 * (1.0 - 0.001)).abs() < 1e-6);
    }

    println!("{{\"metrics\":{{\"max_abs_err\":{max_abs_err:.12e},\"alloc_bytes\":{alloc_bytes}}}}}");
}
