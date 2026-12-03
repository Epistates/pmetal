//! Speech to text.
//!
//! - [`audio`]: a recording as the recognizer reads it, mono at 16 kHz.
//! - [`features`]: the Whisper log-mel front end.
//! - [`qwen3_asr`]: Qwen3-ASR, which takes a vocabulary hint as its context,
//!   and Qwen3-ForcedAligner, which times the words of a transcript.

pub mod audio;
pub mod features;
pub mod qwen3_asr;

pub use audio::{MAX_LOCAL_CLIP_SECONDS, clip_from_bytes, to_model_rate};
pub use features::LogMel;
pub use qwen3_asr::{
    Qwen3Asr, Qwen3ForcedAligner, StreamOptions, TranscribeOptions, TranscriptData,
    TranscriptSample, TranscriptSets, TranscriptStream, Transcription, WordTiming,
};

#[cfg(test)]
mod tests {
    use super::LogMel;
    use pmetal_runtime::compat::{Array, Dtype};

    fn fixture(key: &str) -> (Vec<i32>, Vec<f32>) {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/whisper_features.safetensors");
        let bytes = std::fs::read(&path).expect("fixture");
        let st = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
        let view = st.tensor(key).expect(key);
        let shape = view.shape().iter().map(|&d| d as i32).collect();
        let data = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        (shape, data)
    }

    #[test]
    fn log_mel_matches_whisper_feature_extractor() {
        let (wave_shape, wave) = fixture("waveform");
        let (shape, expected) = fixture("features");
        let features = LogMel::new(128)
            .expect("front end")
            .features(&Array::from_f32_slice(&wave, &wave_shape))
            .expect("features");
        assert_eq!(features.shape(), shape.as_slice());
        assert_eq!(LogMel::frames(wave.len()), shape[1] as usize);
        let got = features.as_dtype(Dtype::Float32);
        let got_slice = got.as_slice::<f32>();
        let mut max_diff = 0.0f32;
        let mut sum_diff = 0.0f64;
        for (a, b) in got_slice.iter().zip(&expected) {
            let d = (a - b).abs();
            max_diff = max_diff.max(d);
            sum_diff += f64::from(d);
        }
        let mean_diff = sum_diff / expected.len().max(1) as f64;
        // Float32 non-power-of-2 Metal FFT (`n_fft=400`) + log10 near quiet
        // bins can vary up to ~1.5e-4 across Apple GPU generations / CI runners,
        // while the mean error stays well under 1e-5.
        assert!(
            max_diff < 5e-4,
            "log-mel max diff {max_diff} exceeds tolerance (mean {mean_diff})"
        );
        assert!(
            mean_diff < 1e-5,
            "log-mel mean diff {mean_diff} exceeds tolerance (max {max_diff})"
        );
    }
}
