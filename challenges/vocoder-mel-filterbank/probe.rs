//! Count requested heap bytes across mel scale conversions, Hann windows, and
//! Slaney/HTK mel filterbank generation with an independent f64 oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::PI;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-vocoder/src/audio/mel_filterbank.rs"]
mod mel_filterbank;
use mel_filterbank::{
    MelConfig, MelFilterbankError, MelNorm, hann_window, hz_to_mel, mel_filterbank_values,
    mel_to_hz,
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

const SLANEY_F_SP: f64 = 200.0 / 3.0;
const SLANEY_MIN_LOG_HZ: f64 = 1000.0;
const SLANEY_MIN_LOG_MEL: f64 = SLANEY_MIN_LOG_HZ / SLANEY_F_SP;

fn oracle_hz_to_mel(freq: f64, htk: bool) -> f64 {
    if htk {
        2595.0 * (1.0 + freq / 700.0).log10()
    } else if freq >= SLANEY_MIN_LOG_HZ {
        let step = 6.4_f64.ln() / 27.0;
        SLANEY_MIN_LOG_MEL + (freq / SLANEY_MIN_LOG_HZ).ln() / step
    } else {
        freq / SLANEY_F_SP
    }
}

fn oracle_mel_to_hz(mel: f64, htk: bool) -> f64 {
    if htk {
        700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
    } else if mel >= SLANEY_MIN_LOG_MEL {
        let step = 6.4_f64.ln() / 27.0;
        SLANEY_MIN_LOG_HZ * ((mel - SLANEY_MIN_LOG_MEL) * step).exp()
    } else {
        SLANEY_F_SP * mel
    }
}

fn oracle_filterbank(cfg: &MelConfig) -> (Vec<f64>, Vec<f64>) {
    let fmin = f64::from(cfg.fmin);
    let fmax = f64::from(cfg.fmax.unwrap_or(cfg.sr as f32 / 2.0));
    let n_freqs = (cfg.n_fft / 2 + 1) as usize;
    let n_mels = cfg.n_mels as usize;

    let mel_lo = oracle_hz_to_mel(fmin, cfg.htk);
    let mel_hi = oracle_hz_to_mel(fmax, cfg.htk);
    let mut edges = Vec::with_capacity(n_mels + 2);
    for i in 0..=n_mels + 1 {
        let mel = mel_lo + (mel_hi - mel_lo) * (i as f64) / ((n_mels + 1) as f64);
        edges.push(oracle_mel_to_hz(mel, cfg.htk));
    }

    let df = f64::from(cfg.sr) / f64::from(cfg.n_fft);
    let mut fb = vec![0.0_f64; n_mels * n_freqs];
    for m in 0..n_mels {
        let lo = edges[m];
        let mid = edges[m + 1];
        let hi = edges[m + 2];
        let scale = match cfg.norm {
            MelNorm::Slaney => 2.0 / (hi - lo),
            MelNorm::None => 1.0,
        };
        for k in 0..n_freqs {
            let f = (k as f64) * df;
            let up = (f - lo) / (mid - lo);
            let down = (hi - f) / (hi - mid);
            let tri = up.min(down).max(0.0);
            fb[m * n_freqs + k] = tri * scale;
        }
    }
    (fb, edges)
}

fn verify_filterbank(cfg: &MelConfig, actual: &[f32], check_area: bool, label: &str) {
    let n_freqs = (cfg.n_fft / 2 + 1) as usize;
    let n_mels = cfg.n_mels as usize;
    assert_eq!(actual.len(), n_mels * n_freqs, "{label}: shape mismatch");

    let (expected, edges) = oracle_filterbank(cfg);
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite() && a >= 0.0, "{label}: invalid value {a} at {idx}");
        let tol = 1.0e-6 * e.abs().max(1.0);
        assert!(
            (f64::from(a) - e).abs() <= tol,
            "{label}: mismatch at {idx}: actual={a}, expected={e}"
        );
    }

    if check_area && cfg.norm == MelNorm::Slaney {
        let df = f64::from(cfg.sr) / f64::from(cfg.n_fft);
        let mut checked_bands = 0usize;
        for m in 0..n_mels {
            let (lo, mid, hi) = (edges[m], edges[m + 1], edges[m + 2]);
            if (mid - lo).min(hi - mid) >= 6.0 * df {
                let row_sum: f64 = actual[m * n_freqs..(m + 1) * n_freqs]
                    .iter()
                    .map(|&v| f64::from(v))
                    .sum();
                let area = row_sum * df;
                assert!(
                    (area - 1.0).abs() <= 0.05,
                    "{label}: Slaney area drift on band {m}: area={area}"
                );
                checked_bands += 1;
            }
        }
        assert!(
            checked_bands >= 10,
            "{label}: expected at least 10 resolved bands for area check, got {checked_bands}"
        );
    }
}

fn verify_hann(size: i32, periodic: bool, actual: &[f32]) {
    let n = size as usize;
    assert_eq!(actual.len(), n, "hann length mismatch for size={size}");
    let denom = if periodic {
        f64::from(size)
    } else {
        f64::from((size - 1).max(1))
    };
    for i in 0..n {
        let expected = 0.5 - 0.5 * (2.0 * PI * f64::from(i as i32) / denom).cos();
        assert!(
            actual[i].is_finite() && actual[i] >= -1.0e-6 && actual[i] <= 1.0 + 1.0e-6,
            "hann out of bounds at {i} for size={size}: {}",
            actual[i]
        );
        assert!(
            (f64::from(actual[i]) - expected).abs() <= 1.0e-5,
            "hann mismatch at {i} for size={size}, periodic={periodic}: {} vs {expected}",
            actual[i]
        );
    }
    if n >= 2 {
        assert!(actual[0].abs() <= 1.0e-6, "hann[0] must be 0");
        if periodic {
            for i in 1..n {
                assert!(
                    (actual[i] - actual[n - i]).abs() <= 1.0e-5,
                    "periodic hann symmetry mismatch at {i} for size={size}"
                );
            }
        } else {
            assert!(actual[n - 1].abs() <= 1.0e-6, "symmetric hann end must be 0");
            for i in 0..n {
                assert!(
                    (actual[i] - actual[n - 1 - i]).abs() <= 1.0e-5,
                    "symmetric hann symmetry mismatch at {i} for size={size}"
                );
            }
        }
    }
}

#[inline(never)]
fn run_pass(configs: &[(MelConfig, bool, &str)]) -> usize {
    let mut bytes = 0usize;
    let freqs = [
        0.0_f32, 20.0, 80.0, 200.0, 440.0, 999.0, 999.9, 1000.0, 1000.1, 1001.0, 2000.0, 4000.0,
        8000.0, 12000.0, 16000.0, 24000.0,
    ];

    let live_before = LIVE.load(Relaxed);

    // 1. Scale conversion accuracy, round-trip, and strict monotonicity.
    for &htk in &[false, true] {
        let mut prev_mel = f32::NEG_INFINITY;
        let mut prev_hz = f32::NEG_INFINITY;
        for &freq in &freqs {
            let before = BYTES.load(Relaxed);
            let mel = hz_to_mel(black_box(freq), black_box(htk));
            let back = mel_to_hz(black_box(mel), black_box(htk));
            bytes += BYTES.load(Relaxed) - before;

            let exp_mel = oracle_hz_to_mel(f64::from(freq), htk);
            let exp_back = oracle_mel_to_hz(f64::from(mel), htk);
            assert!(mel.is_finite() && back.is_finite());
            assert!(
                (f64::from(mel) - exp_mel).abs() <= 1.0e-3 * exp_mel.abs().max(1.0),
                "hz_to_mel mismatch htk={htk} freq={freq}: {mel} vs {exp_mel}"
            );
            assert!(
                (f64::from(back) - exp_back).abs() <= 1.0e-5 * exp_back.abs().max(1.0),
                "mel_to_hz mismatch htk={htk} mel={mel}: {back} vs {exp_back}"
            );
            assert!(
                (back - freq).abs() <= 2.0e-2_f32.max(1.0e-5 * freq),
                "round-trip error htk={htk} freq={freq}: back={back}"
            );
            assert!(mel > prev_mel, "hz_to_mel not strictly increasing at {freq}");
            assert!(back > prev_hz, "mel_to_hz not strictly increasing at {mel}");
            prev_mel = mel;
            prev_hz = back;
        }
        // Check exact Slaney knot at 1 kHz.
        if !htk {
            let knot = hz_to_mel(black_box(1000.0), black_box(false));
            assert!((knot - 15.0).abs() <= 1.0e-5, "Slaney 1kHz knot must be 15.0, got {knot}");
        }
    }

    // 2. Hann windows across speech and music FFT sizes.
    for &size in &[1_i32, 2, 4, 5, 16, 64, 256, 512, 1024, 2048, 4096] {
        for &periodic in &[false, true] {
            let before = BYTES.load(Relaxed);
            let win = hann_window(black_box(size), black_box(periodic))
                .expect("valid hann window must succeed");
            bytes += BYTES.load(Relaxed) - before;
            verify_hann(size, periodic, &win);
            drop(win);
        }
    }

    // 3. Mel filterbanks for speech and music configs.
    for (cfg, check_area, label) in configs {
        let before = BYTES.load(Relaxed);
        let fb = mel_filterbank_values(black_box(cfg)).expect("valid mel config must succeed");
        bytes += BYTES.load(Relaxed) - before;
        verify_filterbank(cfg, &fb, *check_area, label);
        drop(fb);
    }

    // 4. Fail-closed validation checks.
    assert!(matches!(
        mel_filterbank_values(black_box(&MelConfig {
            sr: 0,
            ..MelConfig::default()
        })),
        Err(MelFilterbankError::InvalidSettings { .. })
    ));
    assert!(matches!(
        mel_filterbank_values(black_box(&MelConfig {
            n_fft: 1,
            ..MelConfig::default()
        })),
        Err(MelFilterbankError::InvalidSettings { .. })
    ));
    assert!(matches!(
        mel_filterbank_values(black_box(&MelConfig {
            n_mels: 0,
            ..MelConfig::default()
        })),
        Err(MelFilterbankError::InvalidSettings { .. })
    ));
    assert!(matches!(
        mel_filterbank_values(black_box(&MelConfig {
            fmin: 5000.0,
            fmax: Some(1000.0),
            ..MelConfig::default()
        })),
        Err(MelFilterbankError::InvalidFrequencyRange { .. })
    ));
    assert!(matches!(
        mel_filterbank_values(black_box(&MelConfig {
            fmin: -1.0,
            ..MelConfig::default()
        })),
        Err(MelFilterbankError::InvalidFrequencyRange { .. })
    ));
    assert!(matches!(
        mel_filterbank_values(black_box(&MelConfig {
            sr: 16000,
            fmax: Some(8001.0),
            ..MelConfig::default()
        })),
        Err(MelFilterbankError::InvalidFrequencyRange { .. })
    ));
    assert_eq!(
        hann_window(black_box(0), black_box(true)),
        Err(MelFilterbankError::InvalidWindowSize)
    );
    assert_eq!(
        hann_window(black_box(-8), black_box(false)),
        Err(MelFilterbankError::InvalidWindowSize)
    );

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    let configs = vec![
        (
            MelConfig {
                sr: 16000,
                n_fft: 400,
                n_mels: 80,
                fmin: 0.0,
                fmax: Some(8000.0),
                htk: false,
                norm: MelNorm::Slaney,
            },
            false,
            "speech_16k_whisper",
        ),
        (
            MelConfig {
                sr: 16000,
                n_fft: 512,
                n_mels: 80,
                fmin: 0.0,
                fmax: Some(8000.0),
                htk: false,
                norm: MelNorm::Slaney,
            },
            false,
            "speech_16k_512",
        ),
        (
            MelConfig {
                sr: 16000,
                n_fft: 2048,
                n_mels: 40,
                fmin: 0.0,
                fmax: Some(8000.0),
                htk: false,
                norm: MelNorm::Slaney,
            },
            true,
            "speech_16k_highres_area",
        ),
        (MelConfig::default(), false, "speech_24k_default"),
        (
            MelConfig {
                sr: 22050,
                n_fft: 1024,
                n_mels: 80,
                fmin: 0.0,
                fmax: Some(8000.0),
                htk: true,
                norm: MelNorm::None,
            },
            false,
            "speech_22k_htk_none",
        ),
        (
            MelConfig {
                sr: 44100,
                n_fft: 2048,
                n_mels: 128,
                fmin: 20.0,
                fmax: Some(16000.0),
                htk: false,
                norm: MelNorm::Slaney,
            },
            false,
            "music_44k_slaney",
        ),
        (
            MelConfig {
                sr: 48000,
                n_fft: 2048,
                n_mels: 128,
                fmin: 0.0,
                fmax: None,
                htk: true,
                norm: MelNorm::Slaney,
            },
            false,
            "music_48k_htk_slaney",
        ),
    ];

    // Two consecutive independent rounds.
    let mut bytes = run_pass(&configs);
    bytes += run_pass(&configs);
    println!("{{\"score\":{bytes}}}");
}
