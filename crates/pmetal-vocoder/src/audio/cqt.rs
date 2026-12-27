//! Constant-Q transform by recursive downsampling (Schorkhuber and Klapuri,
//! "Constant-Q transform toolbox for music processing", 2010).
//!
//! Instead of one enormous kernel bank covering every octave, a small bank
//! covering only the top octave is convolved with the signal, which is then
//! low-pass filtered and halved in rate; the same bank applied to the
//! halved signal is the next octave down. This follows the construction of
//! `nnAudio`'s `CQT2010v2` (constant zero padding, complex output), which the
//! BigVGAN-v2 CQT discriminator was trained against, so its spectrograms match
//! to floating-point rounding.

pub use super::cqt_basis::CqtConfig;
use super::cqt_basis::build_cqt_basis;
use crate::error::{Result, VocoderError};
use crate::nn::filter::cqt_lowpass_filter;
use crate::nn::{StateDict, join_key};
use pmetal_runtime::compat::{Array, Dtype, ops};

/// The lowpass taps used between octaves and ahead of an early downsample.
const FILTER_TAPS: usize = 256;

/// A constant-Q transform producing complex spectrograms.
#[derive(Debug)]
pub struct Cqt {
    config: CqtConfig,
    n_octaves: i32,
    n_filters: i32,
    /// Window of the kernels, a power of two.
    fft_len: i32,
    /// The kernels row-major `[2 * n_filters, fft_len]`: the real parts, then
    /// the negated imaginary parts (the transform correlates with the
    /// conjugate), kept on the host for checking checkpoint buffers.
    kernel_rows: Vec<f32>,
    /// The same kernels as a matrix `[fft_len, 2 * n_filters]` that frames of
    /// the signal multiply.
    kernel_matrix: Array,
    /// Per-bin `sqrt(length)` normalisation, `[n_bins]`, times the early
    /// downsampling factor.
    scale: Array,
    /// Octave-to-octave lowpass, `[1, taps, 1]` (MLX weight layout).
    lowpass: Array,
    /// Early downsampling filter, if any.
    early: Option<(Array, i32)>,
    /// Hop after early downsampling.
    hop: i32,
    /// The kernels' window lengths per bin (before the sqrt), for diagnostics.
    lengths: Vec<f32>,
}

impl Cqt {
    /// Build the kernel bank and filters.
    pub fn new(config: CqtConfig) -> Result<Self> {
        let basis =
            build_cqt_basis(&config).map_err(|e| VocoderError::Audio(format!("CQT: {e}")))?;
        let early = if basis.early_factor > 1 {
            let taps = cqt_lowpass_filter(1.0 / f64::from(basis.early_factor), FILTER_TAPS, 0.03)?;
            Some((
                Array::from_f32_slice(&taps, &[1, FILTER_TAPS as i32, 1]),
                basis.early_factor,
            ))
        } else {
            None
        };
        let kernel_matrix =
            Array::from_f32_slice(&basis.kernel_matrix, &[basis.fft_len, 2 * basis.n_filters]);

        let lowpass = Array::from_f32_slice(
            &cqt_lowpass_filter(0.5, FILTER_TAPS, 0.001)?,
            &[1, FILTER_TAPS as i32, 1],
        );
        Ok(Self {
            n_octaves: basis.n_octaves,
            n_filters: basis.n_filters,
            fft_len: basis.fft_len,
            kernel_rows: basis.kernel_rows,
            kernel_matrix,
            scale: Array::from_f32_slice(&basis.scale, &[config.n_bins]),
            lowpass,
            early,
            hop: basis.hop,
            lengths: basis.lengths,
            config,
        })
    }

    /// The transform's settings.
    pub fn config(&self) -> &CqtConfig {
        &self.config
    }

    /// The kernels' window lengths in samples, per bin.
    pub fn lengths(&self) -> &[f32] {
        &self.lengths
    }

    /// Check a checkpoint's derived buffers (`prefix.lenghts`,
    /// `prefix.cqt_kernels_real`, `.cqt_kernels_imag`, `.lowpass_filter`,
    /// `.early_downsample_filter`) against the ones this transform computed.
    ///
    /// They are a function of the settings, so loading them is pointless, but
    /// comparing them catches a checkpoint made for a different sampling
    /// rate, hop or bin layout, which would otherwise load into the
    /// convolutions without complaint and produce garbage. Absent buffers are
    /// skipped.
    pub fn check_buffers(&self, sd: &mut StateDict, prefix: &str) -> Result<()> {
        let half = self.kernel_rows.len() / 2;
        let (real, neg_imag) = self.kernel_rows.split_at(half);
        let imag: Vec<f32> = neg_imag.iter().map(|v| -v).collect();
        let lowpass = self.lowpass.as_slice::<f32>().to_vec();
        let early = self
            .early
            .as_ref()
            .map(|(f, _)| f.as_slice::<f32>().to_vec());
        let ours: [(&str, &[f32], bool); 5] = [
            ("lenghts", &self.lengths, true),
            ("cqt_kernels_real", real, true),
            ("cqt_kernels_imag", &imag, true),
            ("lowpass_filter", &lowpass, true),
            (
                "early_downsample_filter",
                early.as_deref().unwrap_or(&[]),
                early.is_some(),
            ),
        ];
        for (name, expected, present) in ours {
            let key = join_key(prefix, name);
            let Some(buffer) = sd.take_opt(&key) else {
                continue;
            };
            let got = buffer.as_dtype(Dtype::Float32);
            let got = got.as_slice::<f32>();
            let scale = expected
                .iter()
                .fold(0.0f32, |m, v| m.max(v.abs()))
                .max(1e-6);
            let same = present
                && got.len() == expected.len()
                && got
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() <= 1e-4 * scale);
            if !same {
                return Err(VocoderError::WeightLoad(format!(
                    "`{key}` does not match the CQT this configuration builds; the checkpoint was made for different settings"
                )));
            }
        }
        Ok(())
    }

    /// Downsample by `stride` with an FIR (`[1, taps, 1]`), zero padded to
    /// the filter's centre.
    fn decimate(&self, x: &Array, filter: &Array, stride: i32) -> Array {
        let pad = (filter.dim(1) - 1) / 2;
        x.conv1d(filter, stride, pad, 1, 1)
    }

    /// One octave: zero-pad by half a kernel and correlate with the bank,
    /// giving `[batch, frames, 2 * n_filters]` (real parts then imaginary).
    ///
    /// Done as frames times a matrix rather than a strided convolution with
    /// 512 to 4096-tap kernels: the convolution's backward pass materialises
    /// an im2col buffer thousands of times the signal's size (gigabytes for a
    /// third of a second of audio), while the gathered frames are only
    /// `fft_len / hop` times the signal.
    fn octave(&self, x: &Array, hop: i32) -> Array {
        let (batch, samples) = (x.dim(0), x.dim(1));
        let (pad, n) = (self.fft_len / 2, self.fft_len);
        let padded = ops::pad(
            &x.reshape(&[batch, samples]),
            &[(0, 0), (pad, pad)],
            None,
            None,
        );
        let frames = (samples + 2 * pad - n) / hop + 1;
        let index: Vec<i32> = (0..frames)
            .flat_map(|f| (0..n).map(move |j| f * hop + j))
            .collect();
        let index = Array::from_i32_slice_shaped(&index, &[frames, n]);
        padded.take_axis(&index, 1).matmul(&self.kernel_matrix)
    }

    /// The complex CQT of `signal` (`[batch, samples]` or `[samples]`) as
    /// `[batch, frames, n_bins, 2]` with the real and imaginary parts last.
    ///
    /// Frames run along the second axis and bins, lowest first, along the
    /// third: the layout a 2-D convolution wants. The hop halves with every
    /// octave, so it must stay an integer down to the lowest one (a hop
    /// divisible by `2^(octaves - 1)`, after early downsampling); otherwise the
    /// octaves would produce different frame counts, which is an error rather
    /// than a silently ragged result.
    pub fn forward(&self, signal: &Array) -> Result<Array> {
        let wave = if signal.ndim() == 1 {
            signal.reshape(&[1, -1])
        } else {
            signal.clone()
        };
        if wave.ndim() != 2 {
            return Err(VocoderError::ShapeMismatch {
                expected: vec![-1, -1],
                actual: signal.shape().to_vec(),
            });
        }
        let batch = wave.dim(0);
        let mut x = wave
            .as_dtype(Dtype::Float32)
            .reshape(&[batch, wave.dim(1), 1]);
        if let Some((filter, factor)) = &self.early {
            x = self.decimate(&x, filter, *factor);
        }

        let mut hop = self.hop;
        let to_bins = |o: Array| -> Array {
            // [B, frames, 2 * nf] -> [B, frames, nf, 2]
            let frames = o.dim(1);
            o.reshape(&[batch, frames, 2, self.n_filters])
                .transpose_axes(&[0, 1, 3, 2])
        };
        let mut octaves = vec![to_bins(self.octave(&x, hop))];
        for _ in 1..self.n_octaves {
            hop /= 2;
            if hop < 1 {
                return Err(VocoderError::Audio(
                    "CQT: the hop runs out before the lowest octave".into(),
                ));
            }
            x = self.decimate(&x, &self.lowpass, 2);
            octaves.push(to_bins(self.octave(&x, hop)));
        }
        let frames = octaves[0].dim(1);
        if octaves.iter().any(|o| o.dim(1) != frames) {
            return Err(VocoderError::Audio(format!(
                "CQT: octaves produce different frame counts; the hop ({}) must be divisible by 2^(octaves - 1) = {}",
                self.config.hop_length,
                1 << (self.n_octaves - 1)
            )));
        }
        // Lowest octave first, then keep the top `n_bins` bins.
        octaves.reverse();
        let refs: Vec<&Array> = octaves.iter().collect();
        let all = ops::concatenate_axis(&refs, 2);
        let total = all.dim(2);
        let kept = ops::slice_axis(&all, 2, total - self.config.n_bins, total);
        Ok(kept.multiply(&self.scale.reshape(&[1, 1, self.config.n_bins, 1])))
    }
}
