//! Audio as the recognizer reads it: mono, 16 kHz.

use super::features::SAMPLE_RATE;
use crate::error::{Result, SpeechError};
use pmetal_runtime::compat::{Array, Dtype};
use pmetal_vocoder::audio::{Resampler, read_audio};

/// Mono `samples` at `rate` Hz, resampled to the recognizer's 16 kHz by
/// band-limited windowed-sinc interpolation (as torchaudio resamples).
pub fn to_model_rate(samples: &[f32], rate: u32) -> Result<Vec<f32>> {
    if rate == SAMPLE_RATE as u32 || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let rate = i32::try_from(rate)
        .map_err(|_| SpeechError::Request(format!("a sample rate of {rate} Hz")))?;
    let resampled = Resampler::new(rate, SAMPLE_RATE)?
        .forward(&Array::from_f32_slice(samples, &[samples.len() as i32]))?;
    Ok(resampled
        .as_dtype(Dtype::Float32)
        .as_slice::<f32>()
        .to_vec())
}

/// Generous finite upper bound (24 hours) for local file transcription where
/// the caller trusts the file on disk rather than enforcing an API quota.
pub const MAX_LOCAL_CLIP_SECONDS: f64 = 86_400.0;

/// A recording in any format macOS reads (WAV, AIFF, CAF, FLAC, MP3, AAC
/// or ALAC in M4A; any rate, any number of channels) as the recognizer
/// reads it: its channels averaged, at 16 kHz. A recording longer than
/// `max_seconds` is refused before it is all decoded.
pub fn clip_from_bytes(bytes: &[u8], max_seconds: f64) -> Result<Vec<f32>> {
    let wav = read_audio(bytes, max_seconds)?;
    to_model_rate(&wav.mono(), wav.sample_rate)
}

#[cfg(test)]
mod tests {
    use super::{clip_from_bytes, to_model_rate};

    /// A 440 Hz tone at `rate` Hz, a second long.
    fn tone(rate: u32) -> Vec<f32> {
        (0..rate)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate as f32).sin() * 0.5)
            .collect()
    }

    #[test]
    fn audio_at_16_khz_is_left_alone() {
        let audio = tone(16_000);
        assert_eq!(to_model_rate(&audio, 16_000).expect("resample"), audio);
    }

    #[test]
    fn other_rates_become_16_khz_with_the_tone_kept() {
        for rate in [8_000, 22_050, 24_000, 44_100, 48_000] {
            let resampled = to_model_rate(&tone(rate), rate).expect("resample");
            assert_eq!(resampled.len(), 16_000, "{rate} Hz");
            // Away from the edges, the 440 Hz tone at 16 kHz.
            let expected = tone(16_000);
            let diff = resampled[400..15_600]
                .iter()
                .zip(&expected[400..15_600])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 5e-3, "{rate} Hz: off by {diff}");
        }
    }

    #[test]
    fn a_stereo_wav_is_mixed_down_and_resampled() {
        // 48 kHz stereo, 16-bit: the tone on the left, silence on the right.
        let left = tone(48_000);
        let mut interleaved = Vec::with_capacity(left.len() * 2);
        for &sample in &left {
            interleaved.push((sample * 32_767.0).round() as i16);
            interleaved.push(0);
        }
        let mut bytes = Vec::new();
        let data_len = (interleaved.len() * 2) as u32;
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bytes.extend_from_slice(&2u16.to_le_bytes()); // channels
        bytes.extend_from_slice(&48_000u32.to_le_bytes());
        bytes.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
        bytes.extend_from_slice(&4u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in interleaved {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        let clip = clip_from_bytes(&bytes, 60.0).expect("decode");
        assert_eq!(clip.len(), 16_000);
        let peak = clip[400..15_600].iter().fold(0.0f32, |m, s| m.max(s.abs()));
        // Half the left channel's 0.5 amplitude.
        assert!((peak - 0.25).abs() < 5e-3, "peak {peak}");
    }
}
