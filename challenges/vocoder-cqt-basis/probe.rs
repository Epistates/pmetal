//! Verify the constant-Q transform basis against an independent f64 reference,
//! count requested heap bytes, and check for leaks.
use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::PI;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-vocoder/src/audio/cqt_basis.rs"]
mod cqt_basis;
use cqt_basis::{CqtBasis, CqtBasisError, CqtConfig, build_cqt_basis};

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
}

/// Expected outcome class of a rejected configuration.
#[derive(Debug, PartialEq, Clone, Copy)]
enum Reject {
    Invalid,
    Nyquist,
    Hop,
}

/// Independently derived per-octave plan.
struct Plan {
    q: f64,
    n_octaves: i32,
    n_filters: i32,
    fmin_top: f64,
    factor: i32,
    hop: i32,
    rate: f64,
    fft_len: usize,
}

fn ceil_log2_int(v: i32) -> i32 {
    (v as u32).next_power_of_two().trailing_zeros() as i32
}

fn oracle_plan(cfg: &CqtConfig) -> Result<Plan, Reject> {
    let bpo = cfg.bins_per_octave;
    if cfg.sample_rate < 1 || cfg.hop_length < 1 || cfg.n_bins < 1 || bpo < 1 {
        return Err(Reject::Invalid);
    }
    let per_octave = f64::from(bpo);
    // Q = scale / (2^(1/bpo) - 1), via expm1 of ln(2) / bpo.
    let q = cfg.filter_scale / (std::f64::consts::LN_2 / per_octave).exp_m1();
    let n_octaves = (cfg.n_bins + bpo - 1) / bpo;
    let n_filters = bpo.min(cfg.n_bins);
    // Number of bins that live in the top octave.
    let in_top = match cfg.n_bins % bpo {
        0 => bpo,
        r => r,
    };
    let fmin_octave = cfg.fmin * 2f64.powi(n_octaves - 1);
    let fmax_top = fmin_octave * 2f64.powf(f64::from(in_top - 1) / per_octave);
    let fmin_top = fmax_top * 2f64.powf(-f64::from(bpo - 1) / per_octave);
    let nyquist = f64::from(cfg.sample_rate) / 2.0;
    if fmax_top > nyquist {
        return Err(Reject::Nyquist);
    }

    let mut factor = 1;
    if cfg.early_downsample {
        let cutoff = fmax_top * (1.0 + 0.75 / q);
        let floor_nyquist = f64::from(cfg.sample_rate / 2);
        let by_band = ((0.85 * floor_nyquist / cutoff).log2().ceil() as i32 - 2).max(0);
        let by_hop = (ceil_log2_int(cfg.hop_length) - n_octaves + 1).max(0);
        factor = 1 << by_band.min(by_hop);
    }
    let hop = cfg.hop_length / factor;
    if hop < 1 {
        return Err(Reject::Hop);
    }
    let rate = f64::from(cfg.sample_rate) / f64::from(factor);
    let longest = (0..n_filters)
        .map(|k| (q * rate / (fmin_top * 2f64.powf(f64::from(k) / per_octave))).ceil())
        .fold(0.0, f64::max) as u64;
    Ok(Plan {
        q,
        n_octaves,
        n_filters,
        fmin_top,
        factor,
        hop,
        rate,
        fft_len: longest.next_power_of_two() as usize,
    })
}

struct Oracle {
    plan: Plan,
    /// `[2 * n_filters, fft_len]`: real rows, then negated imaginary rows.
    rows: Vec<f64>,
    lengths: Vec<f64>,
    scale: Vec<f64>,
}

fn oracle_build(cfg: &CqtConfig, plan: Plan) -> Oracle {
    let per_octave = f64::from(cfg.bins_per_octave);
    let nf = plan.n_filters as usize;
    let width = plan.fft_len;
    let mut rows = vec![0.0f64; 2 * nf * width];
    for k in 0..nf {
        let freq = plan.fmin_top * 2f64.powf(k as f64 / per_octave);
        let len = (plan.q * plan.rate / freq).ceil();
        let l = len as usize;
        // Window centred in the FFT frame, offset by integer half-difference.
        let start = (width - l) / 2;
        // The kernel's time origin is `-ceil(l / 2)` samples.
        let origin = -(l.div_ceil(2) as i64);
        let mut taps = Vec::with_capacity(l);
        let mut l1 = 0.0f64;
        for n in 0..l {
            let hann = (PI * n as f64 / len).sin().powi(2);
            let angle = 2.0 * PI * freq * (origin + n as i64) as f64 / plan.rate;
            let (re, im) = (hann * angle.cos() / len, hann * angle.sin() / len);
            l1 += (re * re + im * im).sqrt();
            taps.push((re, im));
        }
        for (n, (re, im)) in taps.into_iter().enumerate() {
            rows[k * width + start + n] = re / l1;
            rows[(nf + k) * width + start + n] = -im / l1;
        }
    }
    let lengths: Vec<f64> = (0..cfg.n_bins)
        .map(|b| (plan.q * plan.rate / (cfg.fmin * 2f64.powf(f64::from(b) / per_octave))).ceil())
        .collect();
    let scale = lengths
        .iter()
        .map(|l| l.sqrt() * f64::from(plan.factor))
        .collect();
    Oracle {
        plan,
        rows,
        lengths,
        scale,
    }
}

fn verify_basis(got: &CqtBasis, want: &Oracle, label: &str) {
    let p = &want.plan;
    assert_eq!(got.n_octaves, p.n_octaves, "{label}: n_octaves");
    assert_eq!(got.n_filters, p.n_filters, "{label}: n_filters");
    assert_eq!(got.fft_len as usize, p.fft_len, "{label}: fft_len");
    assert_eq!(got.early_factor, p.factor, "{label}: early factor");
    assert_eq!(got.hop, p.hop, "{label}: hop");

    let nf = p.n_filters as usize;
    let width = p.fft_len;
    assert_eq!(got.kernel_rows.len(), 2 * nf * width, "{label}: rows len");
    assert_eq!(
        got.kernel_matrix.len(),
        2 * nf * width,
        "{label}: matrix len"
    );
    assert_eq!(
        got.lengths.len(),
        want.lengths.len(),
        "{label}: lengths len"
    );
    assert_eq!(got.scale.len(), want.scale.len(), "{label}: scale len");

    for (b, (&a, &e)) in got.lengths.iter().zip(&want.lengths).enumerate() {
        assert!(
            (f64::from(a) - e).abs() <= 1.0e-6 * e.max(1.0),
            "{label}: length[{b}] actual={a}, expected={e}"
        );
    }
    for (b, (&a, &e)) in got.scale.iter().zip(&want.scale).enumerate() {
        assert!(
            (f64::from(a) - e).abs() <= 1.0e-6 * e.max(1.0),
            "{label}: scale[{b}] actual={a}, expected={e}"
        );
    }

    // Kernel values agree to 1e-6 of each bin's peak (so also <= 1e-6 absolute,
    // as every tap is bounded by 1).
    let outputs = 2 * nf;
    for k in 0..nf {
        let peak = (0..width)
            .flat_map(|j| [want.rows[k * width + j], want.rows[(nf + k) * width + j]])
            .fold(0.0f64, |m, v| m.max(v.abs()));
        let tol = 1.0e-6 * peak;
        let (mut l1, mut worst) = (0.0f64, 0.0f64);
        for j in 0..width {
            for o in [k, nf + k] {
                let e = want.rows[o * width + j];
                let a = got.kernel_rows[o * width + j];
                let m = got.kernel_matrix[j * outputs + o];
                assert!(a.is_finite() && m.is_finite(), "{label}: non-finite kernel");
                let err = (f64::from(a) - e).abs();
                worst = worst.max(err);
                assert!(
                    err <= tol,
                    "{label}: kernel_rows[{o}][{j}] actual={a}, expected={e}, tol={tol}"
                );
                assert_eq!(
                    m.to_bits(),
                    a.to_bits(),
                    "{label}: kernel_matrix[{j}][{o}] must be the transpose of kernel_rows"
                );
            }
            l1 += f64::from(got.kernel_rows[k * width + j])
                .hypot(f64::from(got.kernel_rows[(nf + k) * width + j]));
        }
        // Structural: every bin's complex kernel has unit L1 norm.
        assert!(
            (l1 - 1.0).abs() < 1.0e-4,
            "{label}: bin {k} L1 norm {l1} (worst err {worst})"
        );
    }
}

fn error_class(e: &CqtBasisError) -> Reject {
    match e {
        CqtBasisError::InvalidSettings => Reject::Invalid,
        CqtBasisError::AboveNyquist { .. } => Reject::Nyquist,
        CqtBasisError::HopTooSmall { .. } => Reject::Hop,
    }
}

/// Build one basis, check it against the oracle, and return the requested heap
/// bytes of the candidate call only.
fn run_case(cfg: &CqtConfig, label: &str) -> usize {
    let want = oracle_plan(cfg).map(|plan| oracle_build(cfg, plan));
    let live_before = LIVE.load(Relaxed);
    let before = BYTES.load(Relaxed);
    let got = build_cqt_basis(black_box(cfg));
    let bytes = BYTES.load(Relaxed) - before;
    let got = black_box(got);
    match (&got, &want) {
        (Ok(b), Ok(o)) => verify_basis(b, o, label),
        (Err(e), Err(r)) => assert_eq!(error_class(e), *r, "{label}: error class ({e})"),
        (Ok(_), Err(r)) => panic!("{label}: accepted a config that must fail with {r:?}"),
        (Err(e), Ok(_)) => panic!("{label}: rejected a valid config: {e}"),
    }
    if let Err(e) = &got {
        assert!(!e.to_string().is_empty(), "{label}: empty error text");
    }
    drop(got);
    assert_eq!(
        LIVE.load(Relaxed),
        live_before,
        "{label}: heap leak after dropping the basis"
    );
    bytes
}

fn config(sr: i32, hop: i32, bins: i32, bpo: i32) -> CqtConfig {
    CqtConfig::new(sr, hop, bins, bpo)
}

fn run_pass() -> usize {
    let live_before = LIVE.load(Relaxed);
    let mut bytes = 0usize;

    // 1. Named configurations: BigVGAN-v2 discriminators and music layouts.
    let named: Vec<(&str, CqtConfig)> = vec![
        ("bigvgan_24k", config(24000, 256, 84, 12)),
        ("bigvgan_24k_hop128", config(24000, 128, 84, 12)),
        ("music_44k", config(44100, 512, 84, 12)),
        ("music_44k_24bpo", config(44100, 512, 168, 24)),
        ("speech_16k", config(16000, 128, 48, 12)),
        ("speech_22k", config(22050, 256, 72, 12)),
        ("music_48k_24bpo", config(48000, 512, 96, 24)),
        ("single_octave_36bpo", config(24000, 256, 36, 36)),
        ("partial_octave", config(24000, 256, 5, 12)),
        ("single_bin", config(16000, 64, 1, 12)),
        ("seven_octaves_odd", config(32000, 256, 61, 12)),
        (
            "no_early_downsample",
            CqtConfig {
                early_downsample: false,
                ..config(24000, 256, 84, 12)
            },
        ),
        (
            "fscale_half",
            CqtConfig {
                filter_scale: 0.5,
                ..config(44100, 512, 84, 12)
            },
        ),
        (
            "fscale_two_fmin_55",
            CqtConfig {
                filter_scale: 2.0,
                fmin: 55.0,
                ..config(24000, 256, 60, 12)
            },
        ),
        (
            "fmin_a0",
            CqtConfig {
                fmin: 27.5,
                ..config(48000, 1024, 88, 12)
            },
        ),
    ];
    for (name, cfg) in &named {
        bytes += run_case(cfg, name);
    }

    // 2. Seeded multi-regime configurations (sizes capped, errors kept).
    const RATES: [i32; 6] = [16000, 22050, 24000, 32000, 44100, 48000];
    const HOPS: [i32; 8] = [32, 64, 100, 128, 256, 320, 512, 1024];
    const BPOS: [i32; 5] = [12, 24, 36, 48, 7];
    const FMINS: [f64; 4] = [32.7, 27.5, 55.0, 65.41];
    const SCALES: [f64; 4] = [1.0, 0.5, 1.5, 2.0];
    let mut rng = Rng(0xc07_5eed_0b17);
    let mut accepted = 0usize;
    let mut case = 0usize;
    while case < 40 {
        let sr = RATES[rng.below(RATES.len())];
        let bpo = BPOS[rng.below(BPOS.len())];
        let fmin = FMINS[rng.below(FMINS.len())];
        // Mostly in-range bin counts, occasionally past Nyquist.
        let max_bins = ((f64::from(sr) / 2.0 / fmin).log2() * f64::from(bpo)).floor() as i32 + 1;
        let n_bins = 1 + rng.below((max_bins + 2).max(1) as usize) as i32;
        let cfg = CqtConfig {
            fmin,
            filter_scale: SCALES[rng.below(SCALES.len())],
            early_downsample: rng.below(4) != 0,
            ..config(sr, HOPS[rng.below(HOPS.len())], n_bins, bpo)
        };
        if let Ok(plan) = oracle_plan(&cfg) {
            if 2 * plan.n_filters as usize * plan.fft_len > (1 << 20) {
                continue;
            }
            accepted += 1;
        }
        bytes += run_case(
            &cfg,
            &format!(
                "random#{case} sr{sr} hop{} bins{n_bins} bpo{bpo} fmin{fmin} fs{} early{}",
                cfg.hop_length, cfg.filter_scale, cfg.early_downsample
            ),
        );
        case += 1;
    }
    assert!(
        accepted >= 20,
        "too few accepted random configs: {accepted}"
    );

    // 3. Fail-closed validation.
    let rejects: Vec<(&str, CqtConfig)> = vec![
        ("sr_zero", config(0, 256, 84, 12)),
        ("sr_negative", config(-24000, 256, 84, 12)),
        ("hop_zero", config(24000, 0, 84, 12)),
        ("hop_negative", config(24000, -1, 84, 12)),
        ("bins_zero", config(24000, 256, 0, 12)),
        ("bins_negative", config(24000, 256, -5, 12)),
        ("bpo_zero", config(24000, 256, 84, 0)),
        ("bpo_negative", config(24000, 256, 84, -12)),
        ("above_nyquist", config(8000, 256, 120, 12)),
        ("above_nyquist_one_bin", config(100, 256, 12, 12)),
        ("hop_too_small", config(44100, 3, 12, 12)),
        ("hop_too_small_one", config(48000, 5, 24, 24)),
    ];
    for (name, cfg) in &rejects {
        bytes += run_case(cfg, name);
    }

    drop(named);
    drop(rejects);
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
    println!("{{\"score\":{first}}}");
}
