//! Pure-`std` mel scale conversions, librosa-compatible mel filterbank values,
//! and Hann window generation.

use std::fmt;

/// Mel filterbank configuration.
#[derive(Debug, Clone)]
pub struct MelConfig {
    /// Sampling rate in Hz.
    pub sr: i32,
    /// FFT size.
    pub n_fft: i32,
    /// Number of mel frequency bins.
    pub n_mels: i32,
    /// Minimum frequency in Hz.
    pub fmin: f32,
    /// Maximum frequency in Hz (defaults to `sr / 2`).
    pub fmax: Option<f32>,
    /// Whether to use the HTK mel formula (otherwise Slaney's).
    pub htk: bool,
    /// Normalisation of each filter.
    pub norm: MelNorm,
}

/// Mel filterbank normalisation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MelNorm {
    /// Triangles with unit peak.
    None,
    /// Slaney-style: each triangle has unit area (divided by its Hz width).
    #[default]
    Slaney,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self {
            sr: 24000,
            n_fft: 1024,
            n_mels: 100,
            fmin: 0.0,
            fmax: None,
            htk: false,
            norm: MelNorm::Slaney,
        }
    }
}

/// Errors produced by pure mel filterbank and window helpers.
#[derive(Debug, Clone, PartialEq)]
pub enum MelFilterbankError {
    /// Sampling rate, FFT size, or mel bin count was out of range.
    InvalidSettings {
        /// Sampling rate in Hz.
        sr: i32,
        /// FFT size.
        n_fft: i32,
        /// Mel bin count.
        n_mels: i32,
    },
    /// Frequency bounds violated `0 <= fmin < fmax <= sr / 2`.
    InvalidFrequencyRange {
        /// Lower frequency bound in Hz.
        fmin: f64,
        /// Upper frequency bound in Hz.
        fmax: f64,
        /// Sampling rate in Hz.
        sr: i32,
    },
    /// Requested window size was not positive.
    InvalidWindowSize,
}

impl fmt::Display for MelFilterbankError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSettings { sr, n_fft, n_mels } => {
                write!(
                    f,
                    "invalid mel settings (sr {sr}, n_fft {n_fft}, n_mels {n_mels})"
                )
            }
            Self::InvalidFrequencyRange { fmin, fmax, sr } => {
                write!(
                    f,
                    "need 0 <= fmin < fmax <= sr / 2, got fmin {fmin}, fmax {fmax}, sr {sr}"
                )
            }
            Self::InvalidWindowSize => write!(f, "window size must be positive"),
        }
    }
}

impl std::error::Error for MelFilterbankError {}

// Slaney's mel scale: linear below 1 kHz, logarithmic above.
const F_SP: f64 = 200.0 / 3.0;
const MIN_LOG_HZ: f64 = 1000.0;
const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;

fn log_step() -> f64 {
    6.4f64.ln() / 27.0
}

fn hz_to_mel_f64(freq: f64, htk: bool) -> f64 {
    if htk {
        2595.0 * (1.0 + freq / 700.0).log10()
    } else if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() / log_step()
    } else {
        freq / F_SP
    }
}

fn mel_to_hz_f64(mel: f64, htk: bool) -> f64 {
    if htk {
        700.0 * (10.0f64.powf(mel / 2595.0) - 1.0)
    } else if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * ((mel - MIN_LOG_MEL) * log_step()).exp()
    } else {
        F_SP * mel
    }
}

/// Convert frequency in Hz to the mel scale (`htk`: HTK formula, else Slaney).
pub fn hz_to_mel(freq: f32, htk: bool) -> f32 {
    hz_to_mel_f64(f64::from(freq), htk) as f32
}

/// Convert the mel scale to frequency in Hz (`htk`: HTK formula, else Slaney).
pub fn mel_to_hz(mel: f32, htk: bool) -> f32 {
    mel_to_hz_f64(f64::from(mel), htk) as f32
}

/// The triangular mel filterbank as a row-major `[n_mels, n_fft / 2 + 1]`
/// matrix of host floats (librosa's `filters.mel`, computed in double precision).
pub fn mel_filterbank_values(config: &MelConfig) -> Result<Vec<f32>, MelFilterbankError> {
    if config.sr < 1 || config.n_fft < 2 || config.n_mels < 1 {
        return Err(MelFilterbankError::InvalidSettings {
            sr: config.sr,
            n_fft: config.n_fft,
            n_mels: config.n_mels,
        });
    }
    let fmax = f64::from(config.fmax.unwrap_or(config.sr as f32 / 2.0));
    let fmin = f64::from(config.fmin);
    if !(0.0 <= fmin && fmin < fmax && fmax <= f64::from(config.sr) / 2.0 + 1e-3) {
        return Err(MelFilterbankError::InvalidFrequencyRange {
            fmin,
            fmax,
            sr: config.sr,
        });
    }
    let n_freqs = (config.n_fft / 2 + 1) as usize;
    let n_mels = config.n_mels as usize;

    let mel_min = hz_to_mel_f64(fmin, config.htk);
    let mel_max = hz_to_mel_f64(fmax, config.htk);
    let mel_span = mel_max - mel_min;
    let denom = (n_mels + 1) as f64;
    let edge_hz = |i: usize| mel_to_hz_f64(mel_min + mel_span * i as f64 / denom, config.htk);
    let df = f64::from(config.sr) / f64::from(config.n_fft);

    let mut fb = vec![0.0f32; n_mels * n_freqs];
    let mut lo = edge_hz(0);
    let mut mid = edge_hz(1);
    for m in 0..n_mels {
        let hi = edge_hz(m + 2);
        let scale = match config.norm {
            MelNorm::Slaney => 2.0 / (hi - lo),
            MelNorm::None => 1.0,
        };
        let inv_up = 1.0 / (mid - lo);
        let inv_down = 1.0 / (hi - mid);
        let row = &mut fb[m * n_freqs..(m + 1) * n_freqs];
        for (k, slot) in row.iter_mut().enumerate() {
            let f = k as f64 * df;
            let rising = (f - lo) * inv_up;
            let falling = (hi - f) * inv_down;
            let weight = rising.min(falling).max(0.0);
            *slot = (f64::from(weight as f32) * scale) as f32;
        }
        lo = mid;
        mid = hi;
    }
    Ok(fb)
}

/// A Hann window of `size` samples as host `f32` values.
///
/// `periodic` windows divide by `size` (matching `torch.hann_window`);
/// symmetric windows divide by `size - 1`.
pub fn hann_window(size: i32, periodic: bool) -> Result<Vec<f32>, MelFilterbankError> {
    if size < 1 {
        return Err(MelFilterbankError::InvalidWindowSize);
    }
    let denom = if periodic {
        f64::from(size)
    } else {
        f64::from((size - 1).max(1))
    };
    let window = (0..size)
        .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * f64::from(n) / denom).cos()) as f32)
        .collect();
    Ok(window)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hz_mel_round_trip_slaney_and_htk() {
        for htk in [false, true] {
            for freq in [0.0f32, 200.0, 1000.0, 4000.0, 12000.0] {
                let back = mel_to_hz(hz_to_mel(freq, htk), htk);
                assert!(
                    (back - freq).abs() < 1e-2,
                    "htk={htk} freq={freq} back={back}"
                );
            }
        }
    }

    #[test]
    fn filterbank_shape_non_negativity_and_validation() {
        let cfg = MelConfig {
            sr: 24000,
            n_fft: 512,
            n_mels: 40,
            ..MelConfig::default()
        };
        let fb = mel_filterbank_values(&cfg).unwrap();
        assert_eq!(fb.len(), 40 * 257);
        assert!(fb.iter().all(|&v| v >= 0.0 && v.is_finite()));

        assert!(
            mel_filterbank_values(&MelConfig {
                sr: 0,
                ..cfg.clone()
            })
            .is_err()
        );
        assert!(
            mel_filterbank_values(&MelConfig {
                fmin: 5000.0,
                fmax: Some(1000.0),
                ..cfg
            })
            .is_err()
        );
    }

    #[test]
    fn hann_window_periodic_and_symmetric() {
        assert_eq!(
            hann_window(0, true),
            Err(MelFilterbankError::InvalidWindowSize)
        );
        let sym = hann_window(5, false).unwrap();
        assert_eq!(sym.len(), 5);
        assert!(sym[0].abs() < 1e-6);
        assert!(sym[4].abs() < 1e-6);
        assert!((sym[2] - 1.0).abs() < 1e-6);

        let per = hann_window(4, true).unwrap();
        assert_eq!(per.len(), 4);
        assert!(per[0].abs() < 1e-6);
        assert!((per[2] - 1.0).abs() < 1e-6);
        assert!((per[1] - per[3]).abs() < 1e-6);
    }
}
