//! Verify bit-exact f32 parity of `AdamWStepScalars` / `adamw_update` against
//! an independent reference oracle matching the device Metal kernel, while
//! measuring heap allocations and checking for leaks.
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

// Independent reference replicating the exact torch.optim.AdamW / Metal
// device kernel arithmetic: scalars computed in f64 rounded once to f32,
// update performed in f32 in the exact device operation order.
#[derive(Clone, Copy)]
struct OracleScalars {
    decay: f32,
    one_minus_beta1: f32,
    beta2: f32,
    one_minus_beta2: f32,
    step_size: f32,
    bias_correction2_sqrt: f32,
    eps: f32,
}

fn oracle_scalars(lr: f32, wd: f32, b1: f32, b2: f32, eps: f32, t: u64) -> OracleScalars {
    let (lr64, wd64, b164, b264) = (f64::from(lr), f64::from(wd), f64::from(b1), f64::from(b2));
    let tf = t as f64;
    OracleScalars {
        decay: (1.0 - lr64 * wd64) as f32,
        one_minus_beta1: (1.0 - b164) as f32,
        beta2: b2,
        one_minus_beta2: (1.0 - b264) as f32,
        step_size: (lr64 / (1.0 - b164.powf(tf))) as f32,
        bias_correction2_sqrt: (1.0 - b264.powf(tf)).sqrt() as f32,
        eps,
    }
}

fn oracle_update(w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], s: OracleScalars) {
    for i in 0..w.len() {
        let gi = g[i];
        let mi = m[i] + s.one_minus_beta1 * (gi - m[i]);
        let vi = v[i] * s.beta2 + gi * gi * s.one_minus_beta2;
        m[i] = mi;
        v[i] = vi;
        let denom = vi.sqrt() / s.bias_correction2_sqrt + s.eps;
        w[i] = w[i] * s.decay - mi / denom * s.step_size;
    }
}

fn assert_bits_eq(got: f32, want: f32, ctx: &str) {
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "bit mismatch in {ctx}: got={got:?} (0x{:08x}) want={want:?} (0x{:08x})",
        got.to_bits(),
        want.to_bits()
    );
}

fn run_pass(seed: u64, lr: f32, wd: f32, b1: f32, b2: f32, eps: f32) {
    const N: usize = 64;
    const STEPS: u64 = 200;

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
    let mut w_ref = w.clone();
    let mut m_ref = vec![0.0f32; N];
    let mut v_ref = vec![0.0f32; N];

    for t in 1..=STEPS {
        let g = &g_sched[(t - 1) as usize];
        let s = black_box(AdamWStepScalars::new(lr, wd, b1, b2, eps, t));
        let sr = oracle_scalars(lr, wd, b1, b2, eps, t);
        assert_bits_eq(s.decay, sr.decay, "decay");
        assert_bits_eq(s.one_minus_beta1, sr.one_minus_beta1, "one_minus_beta1");
        assert_bits_eq(s.beta2, sr.beta2, "beta2");
        assert_bits_eq(s.one_minus_beta2, sr.one_minus_beta2, "one_minus_beta2");
        assert_bits_eq(s.step_size, sr.step_size, "step_size");
        assert_bits_eq(
            s.bias_correction2_sqrt,
            sr.bias_correction2_sqrt,
            "bias_correction2_sqrt",
        );
        assert_bits_eq(s.eps, sr.eps, "eps");

        adamw_update(
            black_box(&mut w),
            black_box(g),
            black_box(&mut m),
            black_box(&mut v),
            black_box(&s),
        );
        oracle_update(&mut w_ref, g, &mut m_ref, &mut v_ref, sr);

        for i in 0..N {
            assert!(w[i].is_finite() && m[i].is_finite() && v[i].is_finite());
            assert_bits_eq(w[i], w_ref[i], "w");
            assert_bits_eq(m[i], m_ref[i], "m");
            assert_bits_eq(v[i], v_ref[i], "v");
        }
    }

    // Huge step counts past i32::MAX (catches powi wrapping bugs).
    for t in [1u64, 1_000, u32::MAX as u64, 10_000_000_000u64] {
        let s = black_box(AdamWStepScalars::new(lr, wd, b1, b2, eps, t));
        let sr = oracle_scalars(lr, wd, b1, b2, eps, t);
        assert!(s.step_size.is_finite() && s.bias_correction2_sqrt.is_finite());
        assert_bits_eq(s.decay, sr.decay, "huge_t.decay");
        assert_bits_eq(s.one_minus_beta1, sr.one_minus_beta1, "huge_t.one_minus_beta1");
        assert_bits_eq(s.beta2, sr.beta2, "huge_t.beta2");
        assert_bits_eq(s.one_minus_beta2, sr.one_minus_beta2, "huge_t.one_minus_beta2");
        assert_bits_eq(s.step_size, sr.step_size, "huge_t.step_size");
        assert_bits_eq(
            s.bias_correction2_sqrt,
            sr.bias_correction2_sqrt,
            "huge_t.bias_correction2_sqrt",
        );
        assert_bits_eq(s.eps, sr.eps, "huge_t.eps");

        let mut wt = vec![1.0f32, -1.5, 0.25, 2.0];
        let gt = vec![0.3f32, -0.4, 0.0, 0.2];
        let mut mt = vec![0.0f32; 4];
        let mut vt = vec![0.0f32; 4];
        let mut wt_ref = wt.clone();
        let mut mt_ref = vec![0.0f32; 4];
        let mut vt_ref = vec![0.0f32; 4];
        adamw_update(&mut wt, &gt, &mut mt, &mut vt, &s);
        oracle_update(&mut wt_ref, &gt, &mut mt_ref, &mut vt_ref, sr);
        for i in 0..4 {
            assert!(wt[i].is_finite() && mt[i].is_finite() && vt[i].is_finite());
            assert_bits_eq(wt[i], wt_ref[i], "huge_t.w");
            assert_bits_eq(mt[i], mt_ref[i], "huge_t.m");
            assert_bits_eq(vt[i], vt_ref[i], "huge_t.v");
        }
    }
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

    // Verify mismatched slice lengths panic.
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let len_panicked = catch_unwind(AssertUnwindSafe(|| {
        let s = AdamWStepScalars::new(1e-3, 0.0, 0.9, 0.999, 1e-8, 1);
        let mut w = [1.0f32; 4];
        let g = [0.1f32; 3];
        let mut m = [0.0f32; 4];
        let mut v = [0.0f32; 4];
        adamw_update(&mut w, &g, &mut m, &mut v, &s);
    }))
    .is_err();
    std::panic::set_hook(prev_hook);
    assert!(len_panicked, "adamw_update must panic on mismatched slice lengths");

    // Two independent seeds and parameter regimes (defeats hardcoding / static caches).
    run_pass(0xa5a5_5a5a_1234_5678, 1e-3, 0.05, 0.9, 0.999, 1e-8);
    run_pass(0x0123_4567_89ab_cdef, 2e-3, 0.1, 0.9, 0.98, 1e-6);

    // Zero-gradient sanity check.
    let mut w0 = [2.0f32; 4];
    let g0 = [0.0f32; 4];
    let mut m0 = [0.0f32; 4];
    let mut v0 = [0.0f32; 4];
    let s0 = AdamWStepScalars::new(1e-2, 0.1, 0.9, 0.999, 1e-8, 1);
    adamw_update(&mut w0, &g0, &mut m0, &mut v0, &s0);
    let expected_decay = (1.0f64 - f64::from(1e-2f32) * f64::from(0.1f32)) as f32;
    for (&wi, (&mi, &vi)) in w0.iter().zip(m0.iter().zip(v0.iter())) {
        assert_bits_eq(wi, 2.0f32 * expected_decay, "zero_grad.w");
        assert_bits_eq(mi, 0.0, "zero_grad.m");
        assert_bits_eq(vi, 0.0, "zero_grad.v");
    }

    // Dedicated allocation measurement pass (zero heap allocations and zero live leaks).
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
    let alloc_bytes = BYTES.load(Relaxed) - before;
    let after_live = LIVE.load(Relaxed);
    assert_eq!(
        after_live, before_live,
        "live heap bytes leaked: before={before_live}, after={after_live}"
    );
    black_box((&w, &m, &v));

    println!("{alloc_bytes}");
}
