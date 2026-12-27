//! Pure-`std` polyphase windowed-sinc kernel generation for sample-rate
//! conversion.
//!
//! Computes the filter bank the way `torchaudio.functional.resample` does
//! (Hann-windowed sinc, `sinc_interp_hann`): the conversion `orig -> new`
//! reduces to `orig / g -> new / g` with `g = gcd`, and each of the `new`
//! output phases has its own filter of `2 * width + orig` taps.

use std::fmt;

/// Largest polyphase filter bank accepted, in `f32` elements (64 MiB), so
/// coprime untrusted sample rates cannot trigger multi-GB allocations.
pub const MAX_RESAMPLER_KERNEL_ELEMS: i64 = 16 * 1024 * 1024;

/// Errors produced while validating or generating a resampling kernel.
#[derive(Debug, Clone, PartialEq)]
pub enum ResampleKernelError {
    /// A rate, the kernel width or the rolloff was out of range.
    InvalidSettings {
        /// Input rate in Hz.
        orig_freq: i32,
        /// Output rate in Hz.
        new_freq: i32,
        /// Half-width of the kernel in zero crossings.
        lowpass_filter_width: i32,
        /// Fraction of the Nyquist band that is kept.
        rolloff: f64,
    },
    /// The kernel half-width in samples overflowed.
    WidthOverflow {
        /// Input rate in Hz.
        orig_freq: i32,
        /// Output rate in Hz.
        new_freq: i32,
    },
    /// The polyphase filter bank exceeds [`MAX_RESAMPLER_KERNEL_ELEMS`].
    TooLarge {
        /// Input rate in Hz.
        orig_freq: i32,
        /// Output rate in Hz.
        new_freq: i32,
        /// Number of output phases (reduced output rate).
        phases: i32,
        /// Taps per phase.
        taps: i64,
    },
}

impl fmt::Display for ResampleKernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSettings {
                orig_freq,
                new_freq,
                lowpass_filter_width,
                rolloff,
            } => write!(
                f,
                "invalid resampler settings ({orig_freq} -> {new_freq} Hz, width {lowpass_filter_width}, rolloff {rolloff})"
            ),
            Self::WidthOverflow {
                orig_freq,
                new_freq,
            } => write!(
                f,
                "resampler filter width overflow for {orig_freq} -> {new_freq} Hz"
            ),
            Self::TooLarge {
                orig_freq,
                new_freq,
                phases,
                taps,
            } => write!(
                f,
                "resampler filter bank too large for {orig_freq} -> {new_freq} Hz ({phases} phases x {taps} taps)"
            ),
        }
    }
}

impl std::error::Error for ResampleKernelError {}

/// A polyphase filter bank, row-major `[new, taps]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResampleKernel {
    /// Input rate over the gcd of both rates.
    pub orig: i32,
    /// Output rate over the gcd of both rates.
    pub new: i32,
    /// Zero padding on each side of the input (the kernel's half-width in samples).
    pub width: i32,
    /// Taps per phase, `2 * width + orig`.
    pub taps: usize,
    /// The filter values, `new * taps` of them: one filter per output phase.
    pub values: Vec<f32>,
}

/// Greatest common divisor.
pub fn gcd(mut a: i32, mut b: i32) -> i32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Generate the polyphase filter bank for `orig_freq -> new_freq` Hz with a
/// kernel of `lowpass_filter_width` zero crossings and the given `rolloff`.
pub fn build_resample_kernel(
    orig_freq: i32,
    new_freq: i32,
    lowpass_filter_width: i32,
    rolloff: f64,
) -> Result<ResampleKernel, ResampleKernelError> {
    if orig_freq < 1
        || new_freq < 1
        || lowpass_filter_width < 1
        || !(rolloff > 0.0 && rolloff <= 1.0)
    {
        return Err(ResampleKernelError::InvalidSettings {
            orig_freq,
            new_freq,
            lowpass_filter_width,
            rolloff,
        });
    }
    let g = gcd(orig_freq, new_freq);
    let (orig, new) = (orig_freq / g, new_freq / g);

    // Anti-aliasing cutoff, relative to the lower of the two rates.
    let base_freq = f64::from(orig.min(new)) * rolloff;
    let width_f64 = (f64::from(lowpass_filter_width) * f64::from(orig) / base_freq).ceil();
    if !width_f64.is_finite() || width_f64 < 0.0 || width_f64 > i32::MAX as f64 / 4.0 {
        return Err(ResampleKernelError::WidthOverflow {
            orig_freq,
            new_freq,
        });
    }
    let width = width_f64 as i32;
    let taps_i64 = i64::from(width) * 2 + i64::from(orig);
    let total_elems = taps_i64.checked_mul(i64::from(new)).unwrap_or(i64::MAX);
    if taps_i64 <= 0 || taps_i64 > i32::MAX as i64 || total_elems > MAX_RESAMPLER_KERNEL_ELEMS {
        return Err(ResampleKernelError::TooLarge {
            orig_freq,
            new_freq,
            phases: new,
            taps: taps_i64,
        });
    }
    let taps = taps_i64 as usize;
    let lw = f64::from(lowpass_filter_width);
    let orig_f = f64::from(orig);
    let width_f = f64::from(width);
    let inv_orig = 1.0 / orig_f;
    let scale = base_freq * inv_orig;
    let pi_over_lw = std::f64::consts::PI / lw;

    let mut values = vec![0.0f32; total_elems as usize];
    for (phase, row) in values.chunks_exact_mut(taps).enumerate() {
        // The output phase offset is rounded to float32 first, as torch
        // computes `arange(0, -new, -1) / new` in its default dtype.
        let offset = f64::from(-(phase as f32) / new as f32);
        for (k, slot) in row.iter_mut().enumerate() {
            let idx = (k as f64 - width_f) * inv_orig;
            let t = ((offset + idx) * base_freq).clamp(-lw, lw);
            let window = 0.5 + 0.5 * (t * pi_over_lw).cos();
            let t_pi = t * std::f64::consts::PI;
            let sinc = if t_pi == 0.0 { 1.0 } else { t_pi.sin() / t_pi };
            *slot = (sinc * window * scale) as f32;
        }
    }
    Ok(ResampleKernel {
        orig,
        new,
        width,
        taps,
        values,
    })
}

/// Output length for `samples` input samples at the reduced rates
/// `orig -> new`, `ceil(samples * new / orig)`.
pub fn resample_output_len(samples: i32, orig: i32, new: i32) -> i32 {
    let n = i64::from(samples) * i64::from(new) + i64::from(orig) - 1;
    let d = i64::from(orig);
    (n / d - i64::from(n % d < 0)) as i32
}
