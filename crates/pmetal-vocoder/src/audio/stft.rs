//! Short-Time Fourier Transform on MLX arrays.
//!
//! Conventions follow `torch.stft` / `torch.istft` with a Hann window, so
//! spectrograms match the reference vocoder's front end bin for bin.

use crate::error::{Result, VocoderError};
use pmetal_runtime::compat::ops::{self, PadMode as MlxPad};
use pmetal_runtime::compat::{Array, Dtype, fft};
use pmetal_runtime::{MetalKernel, TemplateArg};
use std::sync::OnceLock;

/// Maximum `i32` index elements allocated per gather chunk (`4 MiB`).
const MAX_FRAME_INDEX_ELEMS: usize = 1_048_576;

const ISTFT_OLA_KERNEL_SRC: &str = r#"
// Inputs:
//   frames: [C, F, NFFT] float32 time-domain frames from irfft
//   window: [NFFT] float32 analysis/synthesis window
// Output:
//   out: [OUT_LEN, C] float32 overlap-add waveform (or [C, OUT_LEN] when TRANSPOSE_OUT != 0)
uint s = thread_position_in_grid.x;
uint ch = thread_position_in_grid.y;
uint out_len = uint(OUT_LEN);
uint C = frames_shape[0];
if (s >= out_len || ch >= C) return;

uint F = frames_shape[1];
int u = int(s) + START_OFFSET;
int k_start = (u >= NFFT) ? ((u - NFFT) / HOP + 1) : 0;
int k_end = u / HOP;
if (k_end >= int(F)) k_end = int(F) - 1;

float num = 0.0f;
float den = 0.0f;
uint ch_base = ch * F * uint(NFFT);
for (int k = k_start; k <= k_end; ++k) {
    int tau = u - k * HOP;
    if (tau >= 0 && tau < NFFT) {
        float w = window[tau];
        float y = frames[ch_base + uint(k) * uint(NFFT) + uint(tau)];
        num += y * w;
        den += w * w;
    }
}
float val = (den > 1e-11f) ? (num / den) : 0.0f;
if (TRANSPOSE_OUT != 0) {
    out[ch * out_len + s] = val;
} else {
    out[s * C + ch] = val;
}
"#;

fn istft_ola_kernel() -> Result<&'static MetalKernel> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() {
        return Ok(k);
    }
    let created = MetalKernel::new(
        "pmetal_vocoder_istft_overlap_add_v1",
        &["frames", "window"],
        &["out"],
        ISTFT_OLA_KERNEL_SRC,
        "",
    )
    .map_err(|e| VocoderError::Audio(format!("ISTFT overlap-add kernel: {e}")))?;
    Ok(K.get_or_init(|| created))
}

fn run_istft_ola(
    frames: &Array,
    window: &Array,
    nfft: i32,
    hop: i32,
    out_len: i32,
    start_offset: i32,
    transpose_out: bool,
) -> Result<Array> {
    let ch = frames.dim(0);
    let out_shape = if transpose_out {
        [ch, out_len]
    } else {
        [out_len, ch]
    };
    if out_len <= 0 || ch <= 0 {
        return Ok(ops::zeros(&out_shape, Dtype::Float32));
    }
    let frames_f32 = if frames.dtype() != Dtype::Float32 {
        frames.as_dtype(Dtype::Float32)
    } else {
        frames.clone()
    };
    let window_f32 = if window.dtype() != Dtype::Float32 {
        window.as_dtype(Dtype::Float32)
    } else {
        window.clone()
    };
    let kernel = istft_ola_kernel()?;
    let outs = kernel
        .call(
            &[&frames_f32, &window_f32],
            &[(&out_shape, Dtype::Float32)],
            [out_len, ch, 1],
            [256, 1, 1],
            &[
                ("NFFT", TemplateArg::Int(nfft)),
                ("HOP", TemplateArg::Int(hop)),
                ("OUT_LEN", TemplateArg::Int(out_len)),
                ("START_OFFSET", TemplateArg::Int(start_offset)),
                ("TRANSPOSE_OUT", TemplateArg::Int(i32::from(transpose_out))),
            ],
        )
        .map_err(|e| VocoderError::Audio(format!("ISTFT overlap-add launch: {e}")))?;
    outs.into_iter()
        .next()
        .ok_or_else(|| VocoderError::Audio("ISTFT overlap-add kernel returned no output".into()))
}

/// Fused centered Hann-window ISTFT overlap-add on Metal.
///
/// * `frames` - `[channels, num_frames, nfft]` float32 time-domain frames from `irfft`.
/// * `window` - `[nfft]` float32 synthesis window.
///
/// Returns `[out_len, channels]` float32 waveform centered at offset `nfft / 2`.
pub fn istft_overlap_add(
    frames: &Array,
    window: &Array,
    nfft: i32,
    hop: i32,
    out_len: i32,
) -> Result<Array> {
    if nfft < 1 || hop < 1 {
        return Err(VocoderError::Audio(format!(
            "invalid ISTFT overlap-add settings (nfft {nfft}, hop {hop})"
        )));
    }
    run_istft_ola(frames, window, nfft, hop, out_len, nfft / 2, false)
}

/// Cut `signal` (`[batch, samples]`) into `frames` overlapping windows of length
/// `frame_len` spaced by `hop`, returning `[batch, frames, frame_len]`.
///
/// Uses zero-index strided slices when `frame_len` is a small multiple of `hop`,
/// and chunked GPU-side `arange` offsets otherwise, avoiding large CPU `Vec<i32>`
/// gather buffers on long audio.
pub fn frame_signal(signal: &Array, frame_len: i32, hop: i32, frames: i32) -> Result<Array> {
    if signal.ndim() != 2 {
        return Err(VocoderError::Audio(format!(
            "frame_signal expects [batch, samples], got shape {:?}",
            signal.shape()
        )));
    }
    if frame_len < 1 || hop < 1 || frames < 1 {
        return Err(VocoderError::Audio(format!(
            "invalid frame_signal settings (frame_len {frame_len}, hop {hop}, frames {frames})"
        )));
    }
    let batch = signal.dim(0);
    let samples = signal.dim(1);
    let needed = (i64::from(frames) - 1) * i64::from(hop) + i64::from(frame_len);
    if needed > i64::from(samples) {
        return Err(VocoderError::Audio(format!(
            "frame_signal needs at least {needed} samples for {frames} frames (len {frame_len}, hop {hop}), got {samples}"
        )));
    }

    // Fast path: exact block-aligned framing with zero index tensor allocation.
    if frame_len % hop == 0 {
        let blocks = frame_len / hop;
        if blocks <= 32 {
            let span = frames * hop;
            let mut parts = Vec::with_capacity(blocks as usize);
            for b in 0..blocks {
                let start = b * hop;
                parts.push(
                    ops::slice_axis(signal, 1, start, start + span).reshape(&[batch, frames, hop]),
                );
            }
            if parts.len() == 1 {
                return Ok(parts.pop().unwrap_or_else(|| signal.clone()));
            }
            let refs: Vec<&Array> = parts.iter().collect();
            return Ok(ops::concatenate_axis(&refs, 2));
        }
    }

    // General path: chunked GPU-side index generation (bounded index buffer).
    let chunk_frames = (MAX_FRAME_INDEX_ELEMS / (frame_len as usize)).max(1) as i32;
    let offsets = ops::arange(frame_len, Dtype::Int32).reshape(&[1, frame_len]);
    let hop_arr = Array::from_i32(hop);
    let mut chunks = Vec::with_capacity((frames.div_euclid(chunk_frames) + 1) as usize);
    let mut start = 0i32;
    while start < frames {
        let count = chunk_frames.min(frames - start);
        let sig_start = start * hop;
        let sig_end = (start + count - 1) * hop + frame_len;
        let sig_slice = ops::slice_axis(signal, 1, sig_start, sig_end);
        let starts = ops::arange(count, Dtype::Int32)
            .multiply(&hop_arr)
            .reshape(&[count, 1]);
        let idx = starts.add(&offsets);
        chunks.push(sig_slice.take_axis(&idx, 1));
        start += count;
    }
    if chunks.len() == 1 {
        Ok(chunks
            .pop()
            .ok_or_else(|| VocoderError::Audio("frame_signal produced no chunks".into()))?)
    } else {
        let refs: Vec<&Array> = chunks.iter().collect();
        Ok(ops::concatenate_axis(&refs, 1))
    }
}

/// STFT configuration.
#[derive(Debug, Clone)]
pub struct StftConfig {
    /// FFT size.
    pub n_fft: i32,
    /// Hop size in samples.
    pub hop_length: i32,
    /// Window size (defaults to `n_fft`); the window is centred in the FFT frame.
    pub win_length: Option<i32>,
    /// Whether to pad the signal by `n_fft / 2` each side so frame `t` is
    /// centred on sample `t * hop_length` (`torch.stft`'s `center`).
    pub center: bool,
    /// Padding mode when centring.
    pub pad_mode: PadMode,
    /// Analysis window shape.
    pub window: Window,
}

/// Analysis window shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Window {
    /// Periodic Hann window (`torch.hann_window`).
    #[default]
    Hann,
    /// All ones (`torch.stft` with no window argument).
    Rectangular,
}

/// Padding modes for STFT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PadMode {
    /// Reflect padding (mirror about the edge sample).
    #[default]
    Reflect,
    /// Zero padding.
    Zeros,
    /// Replicate edge values.
    Replicate,
}

impl PadMode {
    fn to_mlx(self) -> MlxPad {
        match self {
            Self::Reflect => MlxPad::Reflect,
            Self::Zeros => MlxPad::Constant,
            Self::Replicate => MlxPad::Edge,
        }
    }
}

impl Default for StftConfig {
    fn default() -> Self {
        Self {
            n_fft: 1024,
            hop_length: 256,
            win_length: None,
            center: true,
            pad_mode: PadMode::Reflect,
            window: Window::Hann,
        }
    }
}

impl StftConfig {
    fn validate(&self) -> Result<()> {
        let win = self.win_length.unwrap_or(self.n_fft);
        if self.n_fft < 1 || self.hop_length < 1 || win < 1 || win > self.n_fft {
            return Err(VocoderError::Audio(format!(
                "invalid STFT settings (n_fft {}, hop {}, win {win})",
                self.n_fft, self.hop_length
            )));
        }
        Ok(())
    }

    /// Number of frames `stft` produces for a signal of `samples` samples.
    pub fn num_frames(&self, samples: i32) -> i32 {
        let padded = if self.center {
            samples + 2 * (self.n_fft / 2)
        } else {
            samples
        };
        self.num_frames_padded(padded)
    }

    fn num_frames_padded(&self, padded: i32) -> i32 {
        if padded < self.n_fft {
            0
        } else {
            (padded - self.n_fft) / self.hop_length + 1
        }
    }
}

/// A Hann window of `size` samples.
///
/// `periodic` windows (the `torch.hann_window` / `scipy.signal.get_window`
/// default, and the one an STFT needs) divide by `size`; symmetric windows
/// divide by `size - 1`.
pub fn hann_window(size: i32, periodic: bool) -> Result<Array> {
    if size < 1 {
        return Err(VocoderError::Audio("window size must be positive".into()));
    }
    let denom = if periodic {
        f64::from(size)
    } else {
        f64::from((size - 1).max(1))
    };
    let w: Vec<f32> = (0..size)
        .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * f64::from(n) / denom).cos()) as f32)
        .collect();
    Ok(Array::from_f32_slice(&w, &[size]))
}

/// The analysis window padded (both sides) to `n_fft`.
fn fft_window(config: &StftConfig) -> Result<Array> {
    let win_length = config.win_length.unwrap_or(config.n_fft);
    let window = match config.window {
        Window::Hann => hann_window(win_length, true)?,
        Window::Rectangular => Array::ones(&[win_length], Dtype::Float32),
    };
    if win_length == config.n_fft {
        return Ok(window);
    }
    let left = (config.n_fft - win_length) / 2;
    Ok(ops::pad(
        &window,
        &[(left, config.n_fft - win_length - left)],
        None,
        None,
    ))
}

/// Pad `[batch, time]` by `amount` on both time edges.
pub fn pad_signal(signal: &Array, amount: i32, mode: PadMode) -> Result<Array> {
    if mode == PadMode::Reflect && amount >= signal.dim(1) {
        return Err(VocoderError::Audio(format!(
            "reflect padding of {amount} needs a signal longer than {amount} samples, got {}",
            signal.dim(1)
        )));
    }
    Ok(ops::pad(
        signal,
        &[(0, 0), (amount, amount)],
        Some(mode.to_mlx()),
        None,
    ))
}

/// Pad (if centring) and cut `signal` (`[batch, samples]`) into windowed
/// frames `[batch, frames, n_fft]`.
fn windowed_frames(signal: &Array, config: &StftConfig) -> Result<Array> {
    config.validate()?;
    if signal.ndim() != 2 {
        return Err(VocoderError::Audio(format!(
            "stft expects [samples] or [batch, samples], got shape {:?}",
            signal.shape()
        )));
    }
    let signal = signal.as_dtype(Dtype::Float32);
    let signal = if config.center {
        pad_signal(&signal, config.n_fft / 2, config.pad_mode)?
    } else {
        signal
    };

    let frames = config.num_frames_padded(signal.dim(1));
    if frames < 1 {
        return Err(VocoderError::Audio(format!(
            "a signal of {} samples is shorter than n_fft {}",
            signal.dim(1),
            config.n_fft
        )));
    }

    let framed = frame_signal(&signal, config.n_fft, config.hop_length, frames)?;
    Ok(framed.multiply(&fft_window(config)?))
}

/// Compute the Short-Time Fourier Transform.
///
/// * `signal` - `[samples]` or `[batch, samples]`.
///
/// Returns the complex spectrogram `[freq, frames]` or `[batch, freq, frames]`
/// with `freq = n_fft / 2 + 1`.
pub fn stft(signal: &Array, config: &StftConfig) -> Result<Array> {
    let unbatched = signal.ndim() == 1;
    let signal = if unbatched {
        signal.reshape(&[1, -1])
    } else {
        signal.clone()
    };
    let framed = windowed_frames(&signal, config)?;
    let spectrum = fft::rfft(&framed, Some(config.n_fft), -1);
    let spectrum = spectrum.transpose_axes(&[0, 2, 1]); // [batch, freq, frames]
    Ok(if unbatched {
        spectrum.squeeze_axes(&[0])
    } else {
        spectrum
    })
}

/// The STFT as separate real and imaginary parts, each `[batch, frames, freq]`
/// (time-major, for networks that treat the spectrogram as an image).
///
/// Computed as a matrix product with the DFT basis, so both parts stay real,
/// differentiable arrays; `re + i im` equals [`stft`] up to rounding.
pub fn stft_parts(signal: &Array, config: &StftConfig) -> Result<(Array, Array)> {
    let framed = windowed_frames(signal, config)?;
    let n = config.n_fft as usize;
    let freqs = n / 2 + 1;
    let mut cos = Vec::with_capacity(n * freqs);
    let mut sin = Vec::with_capacity(n * freqs);
    for t in 0..n {
        for k in 0..freqs {
            // Reduce the phase index first so large products stay exact.
            let phase = 2.0 * std::f64::consts::PI * ((t * k) % n) as f64 / n as f64;
            cos.push(phase.cos() as f32);
            sin.push(-phase.sin() as f32);
        }
    }
    let shape = [config.n_fft, freqs as i32];
    let re = framed.matmul(&Array::from_f32_slice(&cos, &shape));
    let im = framed.matmul(&Array::from_f32_slice(&sin, &shape));
    Ok((re, im))
}

/// Inverse STFT by windowed overlap-add with squared-window normalisation
/// (`torch.istft`).
///
/// * `stft_matrix` - `[freq, frames]` or `[batch, freq, frames]`.
/// * `length` - trim or zero-pad the result to this many samples.
///
/// Returns `[samples]` or `[batch, samples]`.
pub fn istft(stft_matrix: &Array, config: &StftConfig, length: Option<i32>) -> Result<Array> {
    config.validate()?;
    if !matches!(stft_matrix.ndim(), 2 | 3) {
        return Err(VocoderError::ShapeMismatch {
            expected: vec![-1, config.n_fft / 2 + 1, -1],
            actual: stft_matrix.shape().to_vec(),
        });
    }
    if let Some(l) = length
        && l < 0
    {
        return Err(VocoderError::Config(format!(
            "istft length must be non-negative, got {l}"
        )));
    }
    let unbatched = stft_matrix.ndim() == 2;
    let spec = if unbatched {
        stft_matrix.reshape(&[1, stft_matrix.dim(0), stft_matrix.dim(1)])
    } else {
        stft_matrix.clone()
    };
    let (n, hop) = (config.n_fft, config.hop_length);
    if spec.dim(1) != n / 2 + 1 {
        return Err(VocoderError::ShapeMismatch {
            expected: vec![-1, n / 2 + 1, -1],
            actual: spec.shape().to_vec(),
        });
    }
    let (batch, frames) = (spec.dim(0), spec.dim(2));
    if frames == 0 {
        let out_len = length.unwrap_or(0);
        let zeros = ops::zeros(&[batch, out_len], Dtype::Float32);
        return Ok(if unbatched {
            zeros.squeeze_axes(&[0])
        } else {
            zeros
        });
    }
    let window = fft_window(config)?;

    let time = fft::irfft(&spec.transpose_axes(&[0, 2, 1]), Some(n), -1); // [batch, frames, n]
    let total = (frames - 1) * hop + n;
    let start_offset = if config.center { n / 2 } else { 0 };
    let out_len = match length {
        Some(l) => l,
        None if config.center => (total - 2 * (n / 2)).max(0),
        None => total,
    };
    let out = run_istft_ola(&time, &window, n, hop, out_len, start_offset, true)?;
    Ok(if unbatched {
        out.squeeze_axes(&[0])
    } else {
        out
    })
}

/// Magnitude of a complex STFT, `|z|`.
pub fn stft_magnitude(stft_matrix: &Array) -> Result<Array> {
    Ok(stft_matrix.abs_val())
}

/// Power of a complex STFT, `|z|^2`.
pub fn stft_power(stft_matrix: &Array) -> Result<Array> {
    let mag = stft_matrix.abs_val();
    Ok(mag.multiply(&mag))
}
