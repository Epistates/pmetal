//! The Whisper log-mel front end, which Qwen3-ASR (and Whisper) read.
//!
//! A 16 kHz waveform becomes 128 log-mel bins every 10 ms: the power spectrum
//! of a periodic Hann window of 400 samples (centred, reflect-padded), Slaney
//! mel filters up to 8 kHz, `log10` floored at `1e-10`, the last frame
//! dropped, every value floored at 8 below the clip's maximum, then scaled by
//! `(x + 4) / 4`, as transformers' `WhisperFeatureExtractor` computes it.

use crate::error::Result;
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_vocoder::audio::{
    MelConfig, MelNorm, PadMode, StftConfig, Window, mel_filterbank, stft, stft_power,
};

/// Samples per second the front end reads.
pub const SAMPLE_RATE: i32 = 16_000;
/// Samples between frames (10 ms).
pub const HOP_LENGTH: i32 = 160;
const N_FFT: i32 = 400;

/// The Whisper log-mel front end with `n_mels` bins.
#[derive(Debug)]
pub struct LogMel {
    filters: Array,
    stft: StftConfig,
}

impl LogMel {
    /// A front end with `n_mels` bins (128 for Qwen3-ASR and Whisper large-v3).
    pub fn new(n_mels: i32) -> Result<Self> {
        let filters = mel_filterbank(&MelConfig {
            sr: SAMPLE_RATE,
            n_fft: N_FFT,
            n_mels,
            fmin: 0.0,
            fmax: Some(SAMPLE_RATE as f32 / 2.0),
            htk: false,
            norm: MelNorm::Slaney,
        })?;
        Ok(Self {
            filters,
            stft: StftConfig {
                n_fft: N_FFT,
                hop_length: HOP_LENGTH,
                win_length: None,
                center: true,
                pad_mode: PadMode::Reflect,
                window: Window::Hann,
            },
        })
    }

    /// Frames for `samples` samples: one every hop, the last dropped.
    pub fn frames(samples: usize) -> usize {
        samples / HOP_LENGTH as usize
    }

    /// Of the frames of `samples` samples, how many more audio cannot
    /// change: a frame is centred on its hop, so it is final once the audio
    /// reaches half a window past it.
    pub fn final_frames(samples: usize) -> usize {
        let half = (N_FFT / 2) as usize;
        let reach = samples
            .checked_sub(half)
            .map_or(0, |s| s / HOP_LENGTH as usize + 1);
        reach.min(Self::frames(samples))
    }

    /// The features of a mono 16 kHz waveform `[samples]`: `[n_mels, frames]`,
    /// float32.
    pub fn features(&self, waveform: &Array) -> Result<Array> {
        self.features_with_floor(waveform, None)
    }

    /// Extract `[n_mels, frames]` float32 Whisper log-mel features using either
    /// dynamic `max - 8 dB` flooring (`None`) or a fixed `log_floor_db` floor
    /// (`Some(-10.0)` for MiniCPM-o streaming chunks under 5 seconds).
    pub fn features_with_floor(
        &self,
        waveform: &Array,
        log_floor_db: Option<f32>,
    ) -> Result<Array> {
        let log = self.log_mel(waveform)?;
        Ok(match log_floor_db {
            Some(floor_db) => Self::normalize_fixed_floor(&log, floor_db),
            None => Self::normalize(&log, &log.max(None)),
        })
    }

    /// The log10 mel power of a mono 16 kHz waveform `[samples]`, before
    /// [`normalize`](Self::normalize): `[n_mels, frames]`, float32.
    pub fn log_mel(&self, waveform: &Array) -> Result<Array> {
        let power = stft_power(&stft(&waveform.as_dtype(Dtype::Float32), &self.stft)?)?;
        let mel = self.filters.matmul(&power);
        let floor = Array::from_f32(1e-10);
        let log = ops::maximum(&mel, &floor)
            .log()
            .multiply(&Array::from_f32(std::f32::consts::LOG10_E));
        let frames = log.dim(1);
        Ok(ops::slice_axis(&log, 1, 0, frames - 1))
    }

    /// Log-mel values as the model reads them, given the clip's maximum
    /// `top`: floored at 8 below it, then scaled.
    pub fn normalize(log: &Array, top: &Array) -> Array {
        let floor = top.subtract(&Array::from_f32(8.0));
        ops::maximum(log, &floor)
            .add(&Array::from_f32(4.0))
            .divide(&Array::from_f32(4.0))
    }

    /// Log-mel normalization with a fixed lower floor (`MiniCPMAAudioProcessor`),
    /// used in streaming mode before enough history is buffered for dynamic scaling.
    pub fn normalize_fixed_floor(log: &Array, log_floor_db: f32) -> Array {
        ops::maximum(log, &Array::from_f32(log_floor_db))
            .add(&Array::from_f32(4.0))
            .divide(&Array::from_f32(4.0))
    }
}

#[cfg(test)]
mod tests {
    use super::LogMel;
    use pmetal_runtime::compat::Array;

    /// A frame is centred on its hop and reaches 200 samples either side, so
    /// it is final once the audio does.
    #[test]
    fn a_frame_is_final_once_the_audio_reaches_past_it() {
        assert_eq!(LogMel::final_frames(0), 0);
        assert_eq!(LogMel::final_frames(199), 0);
        assert_eq!(LogMel::final_frames(360), 2);
        // A second: 100 frames, the last reaching to 16 040.
        assert_eq!(LogMel::frames(16_000), 100);
        assert_eq!(LogMel::final_frames(16_000), 99);
        assert_eq!(LogMel::final_frames(16_040), 100);
    }

    #[test]
    fn fixed_floor_normalization_differs_from_dynamic_floor() {
        let log = Array::from_f32_slice(&[-12.0, -9.0, -4.0], &[3]);
        let dyn_norm = LogMel::normalize(&log, &log.max(None));
        let fix_norm = LogMel::normalize_fixed_floor(&log, -10.0);
        dyn_norm.eval();
        fix_norm.eval();
        // Dynamic floor is -4 - 8 = -12 -> (-12+4)/4 = -2.0.
        assert!((dyn_norm.as_slice::<f32>()[0] - (-2.0)).abs() < 1e-5);
        // Fixed floor is -10 -> (-10+4)/4 = -1.5.
        assert!((fix_norm.as_slice::<f32>()[0] - (-1.5)).abs() < 1e-5);
        assert!((fix_norm.as_slice::<f32>()[1] - (-1.25)).abs() < 1e-5);
        assert!((fix_norm.as_slice::<f32>()[2] - 0.0).abs() < 1e-5);
    }
}
