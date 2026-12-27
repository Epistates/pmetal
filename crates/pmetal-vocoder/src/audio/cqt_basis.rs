//! Pure-`std` constant-Q transform basis synthesis.
//!
//! Instead of one enormous kernel bank covering every octave, the transform
//! (Schorkhuber and Klapuri, "Constant-Q transform toolbox for music
//! processing", 2010) builds a small bank covering only the top octave; the
//! signal is low-pass filtered and halved in rate between octaves, so the same
//! bank serves every octave. This follows the construction of `nnAudio`'s
//! `CQT2010v2` (constant zero padding, complex output).
//!
//! This module computes the host-side numbers: the per-octave plan (octave
//! count, early-downsampling factor, hop, window lengths) and the complex
//! kernel bank of the top octave.

use std::fmt;

/// Settings of a constant-Q transform. Defaults follow `nnAudio` (C0 as the
/// lowest bin).
#[derive(Debug, Clone, PartialEq)]
pub struct CqtConfig {
    /// Sampling rate of the input signal.
    pub sample_rate: i32,
    /// Hop between frames, in samples of the input signal.
    pub hop_length: i32,
    /// Frequency of the lowest bin in Hz.
    pub fmin: f64,
    /// Total number of bins.
    pub n_bins: i32,
    /// Bins per octave.
    pub bins_per_octave: i32,
    /// Scales the kernels' Q factor (1 is the standard constant-Q).
    pub filter_scale: f64,
    /// Whether to downsample up front when the highest bin allows it.
    pub early_downsample: bool,
}

impl CqtConfig {
    /// `n_bins` bins of `bins_per_octave` per octave from C0, for a signal at
    /// `sample_rate` Hz hopping by `hop_length` samples.
    pub fn new(sample_rate: i32, hop_length: i32, n_bins: i32, bins_per_octave: i32) -> Self {
        Self {
            sample_rate,
            hop_length,
            fmin: 32.70,
            n_bins,
            bins_per_octave,
            filter_scale: 1.0,
            early_downsample: true,
        }
    }
}

/// Errors produced while planning or synthesising a CQT basis.
#[derive(Debug, Clone, PartialEq)]
pub enum CqtBasisError {
    /// Sample rate, hop, bin count or bins per octave was not positive.
    InvalidSettings,
    /// The highest bin lies above the Nyquist frequency.
    AboveNyquist {
        /// Frequency of the top bin in Hz.
        fmax: f64,
    },
    /// The hop falls below one sample after early downsampling.
    HopTooSmall {
        /// The configured hop in samples.
        hop_length: i32,
    },
}

impl fmt::Display for CqtBasisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSettings => {
                write!(
                    f,
                    "sample rate, hop, bins and bins per octave must be positive"
                )
            }
            Self::AboveNyquist { fmax } => write!(
                f,
                "the top bin ({fmax} Hz) is above the Nyquist frequency; use fewer bins"
            ),
            Self::HopTooSmall { hop_length } => write!(
                f,
                "the hop ({hop_length}) is too small for this many octaves"
            ),
        }
    }
}

impl std::error::Error for CqtBasisError {}

/// The host-side constant-Q basis of a configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct CqtBasis {
    /// Number of octaves the bins span.
    pub n_octaves: i32,
    /// Kernels per octave (`min(bins_per_octave, n_bins)`).
    pub n_filters: i32,
    /// Window of the kernels, a power of two.
    pub fft_len: i32,
    /// Early downsampling factor (1 when the signal is not downsampled).
    pub early_factor: i32,
    /// Hop after early downsampling.
    pub hop: i32,
    /// The kernels row-major `[2 * n_filters, fft_len]`: the real parts, then
    /// the negated imaginary parts (the transform correlates with the
    /// conjugate).
    pub kernel_rows: Vec<f32>,
    /// The same kernels transposed to `[fft_len, 2 * n_filters]`, the matrix
    /// that frames of the signal multiply.
    pub kernel_matrix: Vec<f32>,
    /// The kernels' window lengths per bin, at the (possibly downsampled)
    /// rate, before the square root.
    pub lengths: Vec<f32>,
    /// Per-bin `sqrt(length)` normalisation times the early downsampling
    /// factor, `[n_bins]`.
    pub scale: Vec<f32>,
}

/// Exponent of the smallest power of two not below `a`.
pub fn next_pow2_exponent(a: f64) -> i32 {
    a.log2().ceil() as i32
}

/// Plan and synthesise the CQT basis for `config`.
pub fn build_cqt_basis(config: &CqtConfig) -> Result<CqtBasis, CqtBasisError> {
    if config.sample_rate < 1
        || config.hop_length < 1
        || config.n_bins < 1
        || config.bins_per_octave < 1
    {
        return Err(CqtBasisError::InvalidSettings);
    }
    let bpo = config.bins_per_octave;
    let q = config.filter_scale / (2f64.powf(1.0 / f64::from(bpo)) - 1.0);
    let n_filters = bpo.min(config.n_bins);
    let n_octaves = (f64::from(config.n_bins) / f64::from(bpo)).ceil() as i32;

    // Lowest and highest frequency of the top octave's kernels.
    let mut fmin_t = config.fmin * 2f64.powi(n_octaves - 1);
    let remainder = config.n_bins % bpo;
    let fmax_t = if remainder == 0 {
        fmin_t * 2f64.powf(f64::from(bpo - 1) / f64::from(bpo))
    } else {
        fmin_t * 2f64.powf(f64::from(remainder - 1) / f64::from(bpo))
    };
    fmin_t = fmax_t / 2f64.powf(1.0 - 1.0 / f64::from(bpo));
    if fmax_t > f64::from(config.sample_rate) / 2.0 {
        return Err(CqtBasisError::AboveNyquist { fmax: fmax_t });
    }

    // Early downsampling: drop the rate while the top bin still fits.
    let mut sr = f64::from(config.sample_rate);
    let mut hop = config.hop_length;
    let mut factor = 1;
    if config.early_downsample {
        let window_bandwidth = 1.5; // Hann
        let cutoff = fmax_t * (1.0 + 0.5 * window_bandwidth / q);
        let nyquist = f64::from(config.sample_rate / 2);
        let count1 = (((0.85 * nyquist / cutoff).log2().ceil() as i32 - 1) - 1).max(0);
        let count2 = (next_pow2_exponent(f64::from(config.hop_length)) - n_octaves + 1).max(0);
        let count = count1.min(count2);
        if count > 0 {
            factor = 1 << count;
            hop /= factor;
            sr /= f64::from(factor);
        }
    }
    if hop < 1 {
        return Err(CqtBasisError::HopTooSmall {
            hop_length: config.hop_length,
        });
    }

    // Kernels of the top octave, synthesised directly into the row and
    // transposed layouts without intermediate bank or tap allocations.
    let nf = n_filters as usize;
    let mut max_len = 0.0f64;
    for k in 0..nf {
        let freq = fmin_t * 2f64.powf(f64::from(k as i32) / f64::from(bpo));
        max_len = max_len.max((q * sr / freq).ceil());
    }
    let fft_len = 1i32 << next_pow2_exponent(f64::from(max_len as i32));
    let width = fft_len as usize;
    let outputs = 2 * nf;
    let mut kernel_rows = vec![0.0f32; outputs * width];
    let mut kernel_matrix = vec![0.0f32; outputs * width];
    let two_pi = 2.0 * std::f64::consts::PI;
    for k in 0..nf {
        let freq = fmin_t * 2f64.powf(f64::from(k as i32) / f64::from(bpo));
        let len = (q * sr / freq).ceil();
        let l = len as i64;
        let start = if l % 2 == 1 {
            (f64::from(fft_len) / 2.0 - len / 2.0).ceil() as i64 - 1
        } else {
            (f64::from(fft_len) / 2.0 - len / 2.0).ceil() as i64
        };
        // sig[n] = hann[n] * exp(2 pi i f (n - l/2) / sr) / l  for n in 0..l
        let first = (-len / 2.0).floor() as i64;
        let hann_step = two_pi / len;
        let phase_step = two_pi * freq / sr;
        let mut l1 = 0.0f64;
        for n in 0..l {
            let hann = 0.5 - 0.5 * (hann_step * n as f64).cos();
            l1 += hann / len;
        }
        // One product gives [real, -imag]: the transform correlates with the
        // conjugate of the kernel.
        let inv_norm = 1.0 / (len * l1);
        let row_re = k * width;
        let row_im = (nf + k) * width;
        let start_u = start as usize;
        for n in 0..l {
            let hann = 0.5 - 0.5 * (hann_step * n as f64).cos();
            let phase = (first + n) as f64 * phase_step;
            let mag = hann * inv_norm;
            let re = (mag * phase.cos()) as f32;
            let im = -(mag * phase.sin()) as f32;
            let col = start_u + n as usize;
            kernel_rows[row_re + col] = re;
            kernel_rows[row_im + col] = im;
            let mat = col * outputs;
            kernel_matrix[mat + k] = re;
            kernel_matrix[mat + nf + k] = im;
        }
    }

    // Normalisation as librosa: sqrt of each bin's window length, with the
    // lengths computed at the (possibly downsampled) rate for all bins.
    let lengths: Vec<f32> = (0..config.n_bins)
        .map(|b| (q * sr / (config.fmin * 2f64.powf(f64::from(b) / f64::from(bpo)))).ceil() as f32)
        .collect();
    let scale: Vec<f32> = lengths.iter().map(|l| l.sqrt() * factor as f32).collect();

    Ok(CqtBasis {
        n_octaves,
        n_filters,
        fft_len,
        early_factor: factor,
        hop,
        kernel_rows,
        kernel_matrix,
        lengths,
        scale,
    })
}
