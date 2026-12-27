//! Verify ANE FP16 overflow preflight invariants (including extreme peaks),
//! RMSNorm weight-scaling algebraic invariance, and zero heap allocations.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-metal/src/ane/fp16_preflight.rs"]
mod fp16_preflight;
use fp16_preflight::{
    DEFAULT_FP16_SAFE_CEILING, FP16_MAX, NormStyle, analyze_fp16_compatibility,
    apply_gemma_weight_scaling, apply_rmsnorm_weight_scaling, scaled_rms_eps,
};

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

fn rmsnorm_f64(x: &[f64], w: &[f64], eps: f64, gemma: bool) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(w)
        .map(|(&xi, &wi)| {
            let scale = if gemma { 1.0 + wi } else { wi };
            xi * inv * scale
        })
        .collect()
}

fn is_exact_pow2(x: f32) -> bool {
    x.is_normal() && (x.to_bits() & 0x007f_ffff) == 0
}

fn check_preflight_oracle(
    tensors: &[&[f32]],
    peak_act: Option<f32>,
    safe_ceiling: f32,
) -> usize {
    let mut expected_max_w = 0.0f32;
    let mut expected_overflow = 0usize;
    for t in tensors {
        let mut bad = false;
        for &v in *t {
            if !v.is_finite() {
                bad = true;
            } else {
                let a = v.abs();
                if a > expected_max_w {
                    expected_max_w = a;
                }
                if a > FP16_MAX {
                    bad = true;
                }
            }
        }
        if bad {
            expected_overflow += 1;
        }
    }
    let ceiling = safe_ceiling.clamp(1.0, FP16_MAX);
    let expected_peak = peak_act.unwrap_or(expected_max_w);
    let dominant = expected_peak.max(expected_max_w);
    let expected_needs_scaling = expected_overflow > 0 || dominant > ceiling;

    let live_before = LIVE.load(Relaxed);
    let bytes_before = BYTES.load(Relaxed);
    let report = black_box(analyze_fp16_compatibility(
        black_box(tensors),
        black_box(peak_act),
        black_box(safe_ceiling),
    ));
    let spent = BYTES.load(Relaxed) - bytes_before;
    let live_after = LIVE.load(Relaxed);
    assert_eq!(live_after, live_before, "live heap bytes leaked");

    assert_eq!(report.max_weight_abs, expected_max_w);
    assert_eq!(report.peak_activation_abs, expected_peak);
    assert_eq!(report.overflowing_tensors, expected_overflow);
    assert_eq!(report.needs_scaling, expected_needs_scaling);
    assert!(
        report.recommended_alpha.is_finite()
            && report.recommended_alpha > 0.0
            && report.recommended_alpha <= 1.0,
        "invalid alpha: {}",
        report.recommended_alpha
    );

    if expected_needs_scaling && dominant > 0.0 && dominant.is_finite() {
        assert!(
            dominant * report.recommended_alpha <= ceiling,
            "dominant={dominant} * alpha={} exceeds ceiling={ceiling}",
            report.recommended_alpha
        );
        let exact = (ceiling / dominant).min(1.0);
        if exact >= 1.0 / 64.0 {
            let scaled = report.recommended_alpha * 64.0;
            assert!(
                (scaled - scaled.round()).abs() < 1e-6,
                "expected 1/64 multiple for exact={exact}, got {}",
                report.recommended_alpha
            );
            assert!(
                report.recommended_alpha + 1.0 / 64.0 > exact + 1e-7,
                "alpha={} rounded down too aggressively for exact={exact}",
                report.recommended_alpha
            );
        } else {
            assert!(
                is_exact_pow2(report.recommended_alpha),
                "expected exact binary power for dominant={dominant}, got {}",
                report.recommended_alpha
            );
            assert!(
                report.recommended_alpha * 2.0 > exact,
                "alpha={} over-shrunk for dominant={dominant}, exact={exact}",
                report.recommended_alpha
            );
        }
    } else if !expected_needs_scaling {
        assert_eq!(report.recommended_alpha, 1.0);
    }
    spent
}

fn run_pass(seed: u64) -> (usize, f64) {
    let mut rng = Rng(seed);
    let mut alloc_bytes = 0usize;
    let mut max_rel_err = 0.0f64;

    // Confirm public constants and enum variants stay intact.
    assert_eq!(FP16_MAX, 65_504.0);
    assert_eq!(DEFAULT_FP16_SAFE_CEILING, 49_128.0);
    let _styles = black_box([NormStyle::Standard, NormStyle::GemmaPlusOne]);

    // 1. Safe tensors (no scaling needed).
    let safe_a: Vec<f32> = (0..128).map(|_| rng.next_f32(-8.0, 8.0)).collect();
    let safe_b: Vec<f32> = (0..256).map(|_| rng.next_f32(-128.0, 128.0)).collect();
    alloc_bytes += check_preflight_oracle(&[&safe_a, &safe_b], None, DEFAULT_FP16_SAFE_CEILING);
    alloc_bytes +=
        check_preflight_oracle(&[&safe_a, &safe_b], Some(12_000.0), DEFAULT_FP16_SAFE_CEILING);

    // 2. Gemma-3-4B scale peak activation (292_969.0).
    alloc_bytes += check_preflight_oracle(&[&safe_a], Some(292_969.0), DEFAULT_FP16_SAFE_CEILING);

    // 3. Extreme peak activations (must satisfy dominant * recommended_alpha <= safe_ceiling).
    for peak in [5_000_000.0f32, 50_000_000.0, 1_000_000_000.0] {
        alloc_bytes += check_preflight_oracle(&[&safe_a], Some(peak), DEFAULT_FP16_SAFE_CEILING);
    }

    // 4. NaN, +Inf, -Inf, and > FP16_MAX weight tensors.
    let nan_t = [1.0f32, f32::NAN, -2.0];
    let inf_t = [f32::INFINITY, 0.5];
    let neg_inf_t = [-1.0f32, f32::NEG_INFINITY];
    let huge_w = [70_000.0f32, -80_000.0, 100.0];
    let huge_extreme = [5_000_000.0f32, 1.0];
    alloc_bytes +=
        check_preflight_oracle(&[&safe_a, &nan_t, &inf_t, &neg_inf_t], None, DEFAULT_FP16_SAFE_CEILING);
    alloc_bytes +=
        check_preflight_oracle(&[&huge_w, &safe_b], None, DEFAULT_FP16_SAFE_CEILING);
    alloc_bytes +=
        check_preflight_oracle(&[&huge_extreme], None, DEFAULT_FP16_SAFE_CEILING);

    // 5. Empty input edge case.
    alloc_bytes += check_preflight_oracle(&[], None, DEFAULT_FP16_SAFE_CEILING);

    // 6. Gemma-style RMSNorm scaling algebraic invariance check.
    let n = 32;
    let alpha = 0.1875f32; // 3/16
    let eps = 1e-6f32;
    let embed_orig: Vec<f32> = (0..n).map(|_| rng.next_f32(-2000.0, 2000.0)).collect();
    let post_norm_orig: Vec<f32> = (0..n).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let next_norm_w: Vec<f32> = (0..n).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let sublayer_out: Vec<f32> = (0..n).map(|_| rng.next_f32(-3000.0, 3000.0)).collect();

    let embed_f64: Vec<f64> = embed_orig.iter().map(|&v| f64::from(v)).collect();
    let post_f64: Vec<f64> = post_norm_orig.iter().map(|&v| f64::from(v)).collect();
    let next_w_f64: Vec<f64> = next_norm_w.iter().map(|&v| f64::from(v)).collect();
    let sub_f64: Vec<f64> = sublayer_out.iter().map(|&v| f64::from(v)).collect();

    let branch_ref = rmsnorm_f64(&sub_f64, &post_f64, f64::from(eps), true);
    let h_ref: Vec<f64> = embed_f64.iter().zip(&branch_ref).map(|(a, b)| a + b).collect();
    let next_ref = rmsnorm_f64(&h_ref, &next_w_f64, f64::from(eps), true);

    let mut embed_scaled = embed_orig.clone();
    let mut post_scaled = post_norm_orig.clone();
    let before = BYTES.load(Relaxed);
    let live_before = LIVE.load(Relaxed);
    let mut post_slices = [post_scaled.as_mut_slice()];
    apply_gemma_weight_scaling(&mut embed_scaled, &mut post_slices, alpha);
    let eps_scaled = black_box(scaled_rms_eps(eps, alpha));
    alloc_bytes += BYTES.load(Relaxed) - before;
    assert_eq!(LIVE.load(Relaxed), live_before, "live heap bytes leaked");

    let branch_sc = rmsnorm_f64(
        &sub_f64,
        &post_scaled.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        f64::from(eps),
        true,
    );
    let h_sc: Vec<f64> = embed_scaled
        .iter()
        .zip(&branch_sc)
        .map(|(&a, b)| f64::from(a) + b)
        .collect();
    let next_sc = rmsnorm_f64(&h_sc, &next_w_f64, f64::from(eps_scaled), true);
    for (&r, &s) in next_ref.iter().zip(&next_sc) {
        let rel = (r - s).abs() / r.abs().max(1.0);
        if rel > max_rel_err {
            max_rel_err = rel;
        }
    }

    // 7. Standard RMSNorm weight scaling invariance check.
    let alpha_std = 0.25f32;
    let eps_std = 1e-5f32;
    let embed_std_orig: Vec<f32> = (0..n).map(|_| rng.next_f32(-800.0, 800.0)).collect();
    let wo_orig: Vec<f32> = (0..n).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let act: Vec<f32> = (0..n).map(|_| rng.next_f32(-200.0, 200.0)).collect();

    let h_std_ref: Vec<f64> = embed_std_orig
        .iter()
        .zip(&wo_orig)
        .zip(&act)
        .map(|((&e, &w), &a)| f64::from(e) + f64::from(w) * f64::from(a))
        .collect();
    let ones = vec![1.0f64; n];
    let norm_std_ref = rmsnorm_f64(&h_std_ref, &ones, f64::from(eps_std), false);

    let mut embed_std = embed_std_orig.clone();
    let mut wo = wo_orig.clone();
    let before2 = BYTES.load(Relaxed);
    let live_before2 = LIVE.load(Relaxed);
    let mut projs = [wo.as_mut_slice()];
    apply_rmsnorm_weight_scaling(&mut embed_std, &mut projs, alpha_std);
    let eps_std_scaled = black_box(scaled_rms_eps(eps_std, alpha_std));
    alloc_bytes += BYTES.load(Relaxed) - before2;
    assert_eq!(LIVE.load(Relaxed), live_before2, "live heap bytes leaked");

    let h_std_sc: Vec<f64> = embed_std
        .iter()
        .zip(&wo)
        .zip(&act)
        .map(|((&e, &w), &a)| f64::from(e) + f64::from(w) * f64::from(a))
        .collect();
    let norm_std_sc = rmsnorm_f64(&h_std_sc, &ones, f64::from(eps_std_scaled), false);
    for (&r, &s) in norm_std_ref.iter().zip(&norm_std_sc) {
        let rel = (r - s).abs() / r.abs().max(1.0);
        if rel > max_rel_err {
            max_rel_err = rel;
        }
    }

    (alloc_bytes, max_rel_err)
}

fn main() {
    // Reject invalid alphas (outside allocation counter window).
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    for bad_alpha in [0.0f32, -0.5, 1.5, f32::NAN, f32::INFINITY] {
        let panicked_gemma = catch_unwind(AssertUnwindSafe(|| {
            let mut e = [1.0f32];
            let mut p = [0.5f32];
            let mut slices = [p.as_mut_slice()];
            apply_gemma_weight_scaling(&mut e, &mut slices, bad_alpha);
        }))
        .is_err();
        if !panicked_gemma {
            std::panic::set_hook(prev_hook);
            panic!("expected panic for bad alpha={bad_alpha}");
        }
        let panicked_std = catch_unwind(AssertUnwindSafe(|| {
            let mut e = [1.0f32];
            let mut p = [0.5f32];
            let mut slices = [p.as_mut_slice()];
            apply_rmsnorm_weight_scaling(&mut e, &mut slices, bad_alpha);
        }))
        .is_err();
        if !panicked_std {
            std::panic::set_hook(prev_hook);
            panic!("expected panic for bad alpha={bad_alpha}");
        }
    }
    std::panic::set_hook(prev_hook);

    let (bytes1, err1) = run_pass(0xfeed_face_cafe_babe);
    let (bytes2, err2) = run_pass(0xdead_beef_8bad_f00d);
    let alloc_bytes = bytes1 + bytes2;
    let max_rel_err = err1.max(err2);
    assert!(max_rel_err.is_finite(), "non-finite max_rel_err");

    println!(
        "{{\"metrics\":{{\"alloc_bytes\":{alloc_bytes},\"max_rel_err\":{max_rel_err:.12e}}}}}"
    );
}
