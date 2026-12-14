//! Causal non-centered log-mel front end for `fish_omni`.
//!
//! Unlike Whisper / Qwen3-ASR's centered STFT, Fish Audio Realtime1-Mini uses
//! `mel_center = false`, right-padding the waveform to a multiple of
//! `pad_multiple` (default `640` samples = 40 ms at 16 kHz) so each arriving
//! 1-second block yields mel frames causally without future lookahead.

use super::config::FishFrontendConfig;
use crate::error::{Result, SpeechError};
use crate::stt::features::LogMel;
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_vocoder::audio::{
    MelConfig, MelNorm, PadMode, StftConfig, Window, mel_filterbank, stft, stft_power,
};

/// Non-centered causal log-mel front end (`fish_audio_frontend`).
#[derive(Debug)]
pub struct FishAudioFrontend {
    filters: Array,
    stft: StftConfig,
    cfg: FishFrontendConfig,
}

impl FishAudioFrontend {
    /// Construct the front end from `config`.
    pub fn new(config: FishFrontendConfig) -> Result<Self> {
        if config.sample_rate <= 0
            || config.n_fft <= 0
            || config.hop_length <= 0
            || config.n_mels <= 0
        {
            return Err(SpeechError::Config(
                "fish_audio_frontend: sample_rate, n_fft, hop_length, and n_mels must be positive"
                    .into(),
            ));
        }
        let filters = mel_filterbank(&MelConfig {
            sr: config.sample_rate,
            n_fft: config.n_fft,
            n_mels: config.n_mels,
            fmin: 0.0,
            fmax: Some(config.sample_rate as f32 / 2.0),
            htk: false,
            norm: MelNorm::Slaney,
        })?;
        let stft = StftConfig {
            n_fft: config.n_fft,
            hop_length: config.hop_length,
            win_length: Some(config.win_length),
            center: config.mel_center,
            pad_mode: PadMode::Zeros,
            window: Window::Hann,
        };
        Ok(Self {
            filters,
            stft,
            cfg: config,
        })
    }

    /// Underlying configuration.
    pub fn config(&self) -> &FishFrontendConfig {
        &self.cfg
    }

    /// Pad waveform `[samples]` on the right to a multiple of `pad_multiple`
    /// (at least `n_fft`), then compute normalized `[n_mels, frames]` float32 features.
    pub fn features(&self, waveform: &Array) -> Result<Array> {
        let log = self.log_mel(waveform)?;
        Ok(LogMel::normalize(&log, &log.max(None)))
    }

    /// Unnormalized log10 mel spectrogram `[n_mels, frames]` (float32).
    pub fn log_mel(&self, waveform: &Array) -> Result<Array> {
        let len = waveform.dim(0);
        let mult = self.cfg.pad_multiple.max(1);
        let min_len = self.cfg.n_fft.max(1);
        let mut padded_len = if len <= 0 {
            mult.max(min_len)
        } else {
            ((len + mult - 1) / mult) * mult
        };
        if padded_len < min_len {
            padded_len = ((min_len + mult - 1) / mult) * mult;
        }
        let pad_right = padded_len - len.max(0);
        let wav = if pad_right > 0 {
            ops::pad(
                &waveform.as_dtype(Dtype::Float32),
                &[(0, pad_right)],
                None,
                None,
            )
        } else {
            waveform.as_dtype(Dtype::Float32)
        };
        let power = stft_power(&stft(&wav, &self.stft)?)?;
        let mel = self.filters.matmul(&power);
        let floor = Array::from_f32(1e-10);
        Ok(ops::maximum(&mel, &floor)
            .log()
            .multiply(&Array::from_f32(std::f32::consts::LOG10_E)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stt::fish_omni::config::fish_audio_tokens;

    #[test]
    fn non_centered_frontend_produces_13_tokens_per_second() {
        let frontend = FishAudioFrontend::new(FishFrontendConfig::default()).expect("frontend");
        let wav_1s = Array::zeros(&[16_000], Dtype::Float32);
        let feat_1s = frontend.features(&wav_1s).expect("1s features");
        feat_1s.eval();
        assert_eq!(feat_1s.shape(), &[128, 98]);
        assert_eq!(fish_audio_tokens(feat_1s.dim(1)), 13);

        let wav_2s = Array::zeros(&[32_000], Dtype::Float32);
        let feat_2s = frontend.features(&wav_2s).expect("2s features");
        feat_2s.eval();
        assert_eq!(feat_2s.shape(), &[128, 198]);
        assert_eq!(fish_audio_tokens(feat_2s.dim(1)), 26);
    }
}
