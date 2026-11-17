//! Speech to text.
//!
//! - [`audio`]: a recording as the recognizer reads it, mono at 16 kHz.
//! - [`features`]: the Whisper log-mel front end.
//! - [`qwen3_asr`]: Qwen3-ASR, which takes a vocabulary hint as its context,
//!   and Qwen3-ForcedAligner, which times the words of a transcript.

pub mod audio;
pub mod features;
pub mod qwen3_asr;

pub use audio::{clip_from_bytes, to_model_rate};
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
        let diff = got
            .as_slice::<f32>()
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "log-mel differs from the reference by {diff}");
    }
}
