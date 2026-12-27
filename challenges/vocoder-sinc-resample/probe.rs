//! Verify the polyphase windowed-sinc resampling kernel against an independent
//! f64 reference, count requested heap bytes, and check for leaks.
use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::PI;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-vocoder/src/audio/resample_kernel.rs"]
mod resample_kernel;
use resample_kernel::{
    ResampleKernel, ResampleKernelError, build_resample_kernel, resample_output_len,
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

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc_zeroed(layout) }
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

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Expected outcome class of an invalid request, derived independently.
#[derive(Debug, PartialEq, Clone, Copy)]
enum Reject {
    Invalid,
    Overflow,
    TooLarge,
}

struct Oracle {
    orig: i32,
    new: i32,
    width: i32,
    taps: usize,
    values: Vec<f64>,
}

fn euclid_gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Independent Hann-windowed sinc polyphase bank (torchaudio
/// `sinc_interp_hann` layout): phase `p` row, tap `k`, input-sample time
/// `(k - width) / orig - p / new`, with the phase offset rounded to f32 the
/// way torch builds it.
fn oracle_kernel(orig_freq: i32, new_freq: i32, lw: i32, rolloff: f64) -> Result<Oracle, Reject> {
    if orig_freq < 1
        || new_freq < 1
        || lw < 1
        || rolloff.is_nan()
        || rolloff <= 0.0
        || rolloff > 1.0
    {
        return Err(Reject::Invalid);
    }
    let g = euclid_gcd(orig_freq as u64, new_freq as u64) as i32;
    let (orig, new) = (orig_freq / g, new_freq / g);
    let cutoff = f64::from(orig.min(new)) * rolloff;
    let width = (f64::from(lw) * f64::from(orig) / cutoff).ceil();
    if !width.is_finite() || width > 536_870_911.75 {
        return Err(Reject::Overflow);
    }
    let width = width as i64;
    let taps = 2 * width + i64::from(orig);
    if i128::from(taps) * i128::from(new) > 16_777_216 {
        return Err(Reject::TooLarge);
    }
    let lwf = f64::from(lw);
    let gain = cutoff / f64::from(orig);
    let mut values = Vec::with_capacity((taps * i64::from(new)) as usize);
    for p in 0..new {
        let phase_offset = f64::from(-(p as f32) / (new as f32));
        for k in 0..taps {
            let when = phase_offset + (k - width) as f64 / f64::from(orig);
            let t = (when * cutoff).clamp(-lwf, lwf);
            let hann = 0.5 + 0.5 * (PI * t / lwf).cos();
            let sinc = if t == 0.0 {
                1.0
            } else {
                (PI * t).sin() / (PI * t)
            };
            values.push(sinc * hann * gain);
        }
    }
    Ok(Oracle {
        orig,
        new,
        width: width as i32,
        taps: taps as usize,
        values,
    })
}

fn oracle_output_len(samples: i32, orig: i32, new: i32) -> i128 {
    let n = i128::from(samples) * i128::from(new);
    let d = i128::from(orig);
    n / d + i128::from(n % d > 0)
}

fn verify_kernel(got: &ResampleKernel, want: &Oracle, lw: i32, label: &str) {
    assert_eq!(got.orig, want.orig, "{label}: reduced orig");
    assert_eq!(got.new, want.new, "{label}: reduced new");
    assert_eq!(got.width, want.width, "{label}: width");
    assert_eq!(got.taps, want.taps, "{label}: taps");
    assert_eq!(
        got.values.len(),
        want.new as usize * want.taps,
        "{label}: kernel length"
    );
    let mut worst = 0.0f64;
    for (i, (&a, &e)) in got.values.iter().zip(&want.values).enumerate() {
        assert!(a.is_finite(), "{label}: non-finite value at {i}");
        let err = (f64::from(a) - e).abs();
        worst = worst.max(err);
        assert!(
            err <= 1.0e-6,
            "{label}: mismatch at {i}: actual={a}, expected={e}"
        );
    }
    // Physical sanity: each phase is a unit-DC-gain low-pass interpolator.
    if lw >= 6 {
        for (p, row) in got.values.chunks_exact(want.taps).enumerate() {
            let sum: f64 = row.iter().map(|&v| f64::from(v)).sum();
            assert!(
                (sum - 1.0).abs() < 0.05,
                "{label}: phase {p} DC gain {sum} is not near 1"
            );
        }
    }
    assert!(worst <= 1.0e-6);
}

fn error_class(e: &ResampleKernelError) -> Reject {
    match e {
        ResampleKernelError::InvalidSettings { .. } => Reject::Invalid,
        ResampleKernelError::WidthOverflow { .. } => Reject::Overflow,
        ResampleKernelError::TooLarge { .. } => Reject::TooLarge,
    }
}

/// Build one kernel, check it against the oracle, and return the requested
/// heap bytes of the candidate call only.
fn run_case(orig: i32, new: i32, lw: i32, rolloff: f64, label: &str) -> usize {
    let want = oracle_kernel(orig, new, lw, rolloff);
    let live_before = LIVE.load(Relaxed);
    let before = BYTES.load(Relaxed);
    let got = build_resample_kernel(
        black_box(orig),
        black_box(new),
        black_box(lw),
        black_box(rolloff),
    );
    let bytes = BYTES.load(Relaxed) - before;
    let got = black_box(got);
    match (&got, &want) {
        (Ok(k), Ok(o)) => verify_kernel(k, o, lw, label),
        (Err(e), Err(r)) => assert_eq!(error_class(e), *r, "{label}: error class ({e})"),
        (Ok(_), Err(r)) => panic!("{label}: accepted a request that must fail with {r:?}"),
        (Err(e), Ok(_)) => panic!("{label}: rejected a valid request: {e}"),
    }
    if let Err(e) = &got {
        let text = e.to_string();
        assert!(
            text.contains(&format!("{orig} -> {new} Hz"))
                || matches!(e, ResampleKernelError::InvalidSettings { .. }),
            "{label}: error text lost the rates: {text}"
        );
    }
    drop(got);
    assert_eq!(
        LIVE.load(Relaxed),
        live_before,
        "{label}: heap leak after dropping the kernel"
    );
    bytes
}

fn run_pass() -> usize {
    let live_before = LIVE.load(Relaxed);
    let mut bytes = 0usize;

    // 1. Standard sample-rate ratios at torchaudio defaults.
    const STANDARD: [i32; 6] = [8000, 16000, 22050, 24000, 44100, 48000];
    for &orig in &STANDARD {
        for &new in &STANDARD {
            bytes += run_case(orig, new, 6, 0.99, &format!("standard {orig}->{new}"));
        }
    }
    for &(orig, new) in &[
        (11025, 16000),
        (32000, 24000),
        (96000, 48000),
        (48000, 96000),
        (96000, 44100),
        (12000, 16000),
        (16000, 12000),
    ] {
        bytes += run_case(orig, new, 6, 0.99, &format!("extra {orig}->{new}"));
    }

    // 2. Seeded multi-regime options: kernel widths, rolloffs, rate pairs.
    const RATES: [i32; 10] = [
        8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 96000,
    ];
    const WIDTHS: [i32; 8] = [1, 2, 3, 4, 6, 8, 10, 16];
    let mut rng = Rng(0x5eed_51c0_cafe);
    for case in 0..36 {
        let orig = RATES[rng.below(RATES.len())];
        let new = RATES[rng.below(RATES.len())];
        let lw = WIDTHS[rng.below(WIDTHS.len())];
        let rolloff = match rng.below(4) {
            0 => 1.0,
            1 => 0.9475,
            2 => 0.5 + 0.5 * rng.unit(),
            _ => 0.99,
        };
        bytes += run_case(
            orig,
            new,
            lw,
            rolloff,
            &format!("random#{case} {orig}->{new} w{lw} r{rolloff:.4}"),
        );
    }

    // 3. Fail-closed validation: invalid, overflow, and oversize requests.
    let nan = f64::NAN;
    for &(orig, new, lw, rolloff) in &[
        (0, 16000, 6, 0.99),
        (16000, 0, 6, 0.99),
        (-44100, 16000, 6, 0.99),
        (44100, -16000, 6, 0.99),
        (44100, 16000, 0, 0.99),
        (44100, 16000, -3, 0.99),
        (44100, 16000, 6, 0.0),
        (44100, 16000, 6, -0.5),
        (44100, 16000, 6, 1.0000001),
        (44100, 16000, 6, nan),
        (44100, 16000, 6, f64::INFINITY),
        (i32::MIN, 16000, 6, 0.99),
        (16000, 16000, i32::MAX, 0.99),
        (16000, 48000, i32::MAX, 1.0),
        (1, 1, i32::MAX, 1e-300),
        (999_983, 1_000_000, 6, 0.99),
        (999_983, 999_979, 6, 0.99),
        (1, 1_290_556, 6, 1.0),
        (7, 3_000_000, 6, 1.0),
        (i32::MAX, i32::MAX - 1, 6, 0.99),
    ] {
        bytes += run_case(
            orig,
            new,
            lw,
            rolloff,
            &format!("reject {orig}->{new} w{lw} r{rolloff}"),
        );
    }

    // 4. Output length: exact ceil(samples * new / orig) incl. negatives and
    // i32 boundaries wherever the result fits an i32.
    let mut rng = Rng(0x0a7_9a11);
    let mut checked = 0usize;
    for &orig_freq in &RATES {
        for &new_freq in &RATES {
            let g = euclid_gcd(orig_freq as u64, new_freq as u64) as i32;
            let (orig, new) = (orig_freq / g, new_freq / g);
            let mut samples = vec![
                0,
                1,
                -1,
                orig - 1,
                orig,
                orig + 1,
                -orig,
                -orig - 1,
                i32::MAX,
                i32::MIN,
                i32::MAX - 1,
            ];
            for _ in 0..24 {
                samples.push((rng.next_u64() >> 33) as i32 - (1 << 30) + rng.below(5) as i32);
            }
            for &s in &samples {
                let want = oracle_output_len(s, orig, new);
                if want < i128::from(i32::MIN) || want > i128::from(i32::MAX) {
                    continue;
                }
                let got = black_box(resample_output_len(
                    black_box(s),
                    black_box(orig),
                    black_box(new),
                ));
                assert_eq!(
                    i128::from(got),
                    want,
                    "output_len({s}, {orig}, {new}) mismatch"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 2000);

    assert_eq!(
        LIVE.load(Relaxed),
        live_before,
        "heap leak detected across the pass"
    );
    bytes
}

fn main() {
    // Two consecutive independent passes: a static cache would make the
    // second pass allocate less (or leak), which both checks reject.
    let first = run_pass();
    let second = run_pass();
    assert_eq!(
        first, second,
        "passes must request identical bytes (no caching across calls)"
    );
    assert!(first > 0);
    println!("{first}");
}
