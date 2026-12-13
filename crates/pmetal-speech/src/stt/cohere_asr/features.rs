//! Cohere Transcribe 2.0 log-mel feature extractor and energy-based chunker.
//!
//! Matches `CohereAsrFeatureExtractor` in `transformers`:
//! - Optional preemphasis (`0.97`), without random dither at inference (matching NeMo)
//! - Zero-padded `n_fft = 512`, `win_length = 400`, `hop_length = 160`
//! - **Symmetric** Hann window (`periodic = false`), centered in `n_fft`
//! - Slaney mel filterbank (`128` bins, 0..8000 Hz)
//! - Natural log with `LOG_ZERO_GUARD_VALUE = 2^-24`
//! - Per-bin time-axis zero-mean unit-variance normalization using Bessel's
//!   correction (`N_frames - 1`)

use super::config::CohereFeatureConfig;
use crate::error::{Result, SpeechError};
use pmetal_runtime::compat::{Array, Dtype, fft, ops};
use pmetal_vocoder::audio::{MelConfig, MelNorm, hann_window, mel_filterbank, stft_power};

const EPSILON: f32 = 1e-5;
const LOG_ZERO_GUARD_VALUE: f32 = 1.0 / 16_777_216.0; // 2^-24

/// Cohere ASR v2 log-mel spectrogram extractor.
#[derive(Debug, Clone)]
pub struct CohereFeatures {
    config: CohereFeatureConfig,
    /// `[n_fft / 2 + 1, n_mels]` transposed Slaney mel filterbank.
    mel_filters_t: Array,
    /// `[n_fft]` symmetric Hann window zero-padded to `n_fft`.
    window: Array,
}

impl CohereFeatures {
    /// Build a feature extractor from `config`.
    pub fn new(config: CohereFeatureConfig) -> Result<Self> {
        if config.n_fft <= 0
            || config.hop_length <= 0
            || config.win_length <= 0
            || config.win_length > config.n_fft
        {
            return Err(SpeechError::Config(format!(
                "invalid Cohere feature config: n_fft={}, win_length={}, hop_length={}",
                config.n_fft, config.win_length, config.hop_length
            )));
        }
        let filters = mel_filterbank(&MelConfig {
            sr: config.sampling_rate,
            n_fft: config.n_fft,
            n_mels: config.feature_size,
            fmin: 0.0,
            fmax: Some(config.sampling_rate as f32 / 2.0),
            htk: false,
            norm: MelNorm::Slaney,
        })?;
        let mel_filters_t = filters.transpose_axes(&[1, 0]).as_dtype(Dtype::Float32);

        // PyTorch's `torch.hann_window(win_length, periodic=False)` centered inside `n_fft`.
        let win = hann_window(config.win_length, false)?;
        let window = if config.win_length == config.n_fft {
            win
        } else {
            let left = (config.n_fft - config.win_length) / 2;
            let right = config.n_fft - config.win_length - left;
            ops::pad(&win, &[(left, right)], None, None)
        };

        Ok(Self {
            config,
            mel_filters_t,
            window,
        })
    }

    /// Hop duration in seconds (`hop_length / sampling_rate`, i.e. 0.01 s).
    pub fn hop_duration(&self) -> f64 {
        f64::from(self.config.hop_length) / f64::from(self.config.sampling_rate)
    }

    /// Number of valid spectrogram frames for `samples.len()` audio samples:
    /// `floor((N + 2*(n_fft//2) - n_fft) / hop_length) = N / hop_length`.
    pub fn valid_frames(&self, num_samples: usize) -> usize {
        let pad = (self.config.n_fft / 2) as usize;
        let padded = num_samples + 2 * pad;
        let n_fft = self.config.n_fft as usize;
        if padded < n_fft {
            0
        } else {
            (padded - n_fft) / self.config.hop_length as usize
        }
    }

    /// Extract normalized log-mel features `[1, valid_frames, n_mels]` in Float32
    /// from mono 16 kHz `samples`.
    pub fn extract(&self, samples: &[f32]) -> Result<Array> {
        let valid_frames = self.valid_frames(samples.len());
        if valid_frames == 0 || samples.is_empty() {
            return Ok(Array::zeros(
                &[1, 0, self.config.feature_size],
                Dtype::Float32,
            ));
        }

        // Preemphasis: y[0] = x[0], y[t] = x[t] - coef * x[t - 1].
        let preemph_buf: Vec<f32>;
        let signal: &[f32] = match self.config.preemphasis {
            Some(coef) if coef != 0.0 => {
                let mut out = Vec::with_capacity(samples.len());
                out.push(samples[0]);
                for i in 1..samples.len() {
                    out.push(samples[i] - coef * samples[i - 1]);
                }
                preemph_buf = out;
                &preemph_buf
            }
            _ => samples,
        };

        // Zero-pad both sides by `n_fft / 2` and gather `valid_frames` frames.
        // Note: `torch.stft` produces `valid_frames + 1` frames (`N / hop + 1`),
        // and `CohereAsrFeatureExtractor` masks out frame `valid_frames` before
        // mean/variance normalization. Gathering `0..valid_frames` directly yields
        // identical values with zero wasted frame math.
        let pad = self.config.n_fft / 2;
        let n_fft = self.config.n_fft;
        let hop = self.config.hop_length;
        let frames_i32 = valid_frames as i32;

        let wav = Array::from_f32_slice(signal, &[signal.len() as i32]);
        let padded = ops::pad(&wav, &[(pad, pad)], None, None);

        let index: Vec<i32> = (0..frames_i32)
            .flat_map(|f| (0..n_fft).map(move |j| f * hop + j))
            .collect();
        let index = Array::from_i32_slice_shaped(&index, &[frames_i32, n_fft]);
        let framed = padded.take_axis(&index, 0).multiply(&self.window); // [valid_frames, n_fft]

        let spectrum = fft::rfft(&framed, Some(n_fft), -1);
        let power = stft_power(&spectrum)?; // [valid_frames, n_fft / 2 + 1]

        let mel = power.matmul(&self.mel_filters_t); // [valid_frames, n_mels]
        let log_mel = mel.add(&Array::from_f32(LOG_ZERO_GUARD_VALUE)).log();

        let normalized = if valid_frames > 1 {
            let mean = log_mel.mean_axis(0, true);
            let centered = log_mel.subtract(&mean);
            let var = centered
                .square()
                .sum_axis(0, true)
                .divide(&Array::from_f32((valid_frames - 1) as f32));
            let std = var.sqrt();
            centered.divide(&std.add(&Array::from_f32(EPSILON)))
        } else {
            Array::zeros(&[1, self.config.feature_size], Dtype::Float32)
        };

        Ok(normalized.reshape(&[1, frames_i32, self.config.feature_size]))
    }

    /// Split long audio into `(start_sample, end_sample)` ranges at minimum-RMS
    /// energy points, matching `CohereAsrFeatureExtractor._split_audio_chunks_energy`.
    pub fn split_audio_chunks(&self, samples: &[f32]) -> Vec<(usize, usize)> {
        let total = samples.len();
        if total == 0 {
            return Vec::new();
        }
        let sr = f64::from(self.config.sampling_rate);
        let fast_path_threshold_s =
            (self.config.max_audio_clip_s - self.config.overlap_chunk_second).max(0.0);
        let duration_s = total as f64 / sr;
        let chunk_size = (self.config.max_audio_clip_s * sr).round().max(1.0) as usize;
        if duration_s <= fast_path_threshold_s || total <= chunk_size {
            return vec![(0, total)];
        }
        let boundary_context_size =
            (self.config.overlap_chunk_second * sr).round().max(1.0) as usize;
        let win_samples = self.config.min_energy_window_samples.max(1);

        let mut chunks = Vec::new();
        let mut idx = 0;
        while idx < total {
            if idx + chunk_size >= total {
                chunks.push((idx, total));
                break;
            }
            let search_start = idx.max(idx + chunk_size.saturating_sub(boundary_context_size));
            let search_end = (idx + chunk_size).min(total);
            let split_point = if search_end <= search_start {
                idx + chunk_size
            } else {
                find_split_point_energy(samples, search_start, search_end, win_samples)
            };
            let split_point = split_point.max(idx + 1).min(total);
            chunks.push((idx, split_point));
            idx = split_point;
        }
        chunks
    }
}

fn find_split_point_energy(
    waveform: &[f32],
    start_idx: usize,
    end_idx: usize,
    win_samples: usize,
) -> usize {
    let segment = &waveform[start_idx..end_idx];
    if segment.len() <= win_samples {
        return (start_idx + end_idx) / 2;
    }
    let mut min_energy = f64::INFINITY;
    let mut quietest_idx = start_idx;
    let upper = segment.len() - win_samples;
    let mut i = 0;
    while i < upper {
        let window = &segment[i..i + win_samples];
        let sum_sq: f64 = window.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        let energy = (sum_sq / window.len() as f64).sqrt();
        if energy < min_energy {
            min_energy = energy;
            quietest_idx = start_idx + i;
        }
        i += win_samples;
    }
    quietest_idx
}
