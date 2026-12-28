//! Speech to text.
//!
//! - [`audio`]: a recording as the recognizer reads it, mono at 16 kHz.
//! - [`features`]: the Whisper log-mel front end.
//! - [`qwen3_asr`]: Qwen3-ASR, which takes a vocabulary hint as its context,
//!   and Qwen3-ForcedAligner, which times the words of a transcript.
//! - [`cohere_asr`]: Cohere Transcribe 2.0 (`cohere-transcribe-2.0` and
//!   `cohere-transcribe-2.0-nano`), with built-in 10 ms word alignment.
//! - [`fish_omni`]: Fish Audio Realtime1-Mini-Thinker (`fish_omni` /
//!   `FishOmniModel`), causal streaming audio encoder + Qwen3.5-35B-A3B MoE thinker.

pub mod audio;
pub mod cohere_asr;
pub mod features;
pub mod fish_omni;
pub mod qwen3_asr;
pub mod whisper;

pub use audio::{MAX_LOCAL_CLIP_SECONDS, clip_from_bytes, to_model_rate};
pub use cohere_asr::{
    AlignmentResult, CohereAsr, CohereTranscribeOptions, TranscriptMode, UnalignedWord,
};
pub use features::LogMel;
pub use fish_omni::{
    FishAudioEncoder, FishAudioEncoderConfig, FishAudioEncoderStream, FishAudioFrontend,
    FishFrontendConfig, FishOmniAudioSession, FishOmniConfig, FishOmniMessage, FishOmniOptions,
    FishOmniResponse, FishOmniThinker, FishToolCall, fish_audio_tokens,
};
pub use qwen3_asr::{
    Qwen3Asr, Qwen3ForcedAligner, StreamOptions, TranscribeOptions, TranscriptData,
    TranscriptSample, TranscriptSets, TranscriptStream, Transcription, WordTiming,
};
pub use whisper::{WhisperAsr, WhisperConfig};

use crate::error::{Result, SpeechError};
use pmetal_runtime::compat::Dtype;
use std::path::Path;

/// Supported speech-to-text model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrModelKind {
    /// Qwen3-ASR (`model_type: "qwen3_asr"`).
    Qwen3Asr,
    /// Cohere Transcribe 2.0 (`model_type: "cohere_asr_v2"`).
    CohereAsrV2,
    /// Fish Audio Realtime1-Mini-Thinker (`model_type: "fish_omni"`).
    FishOmni,
    /// OpenAI Whisper encoder-decoder ASR (`model_type: "whisper"`).
    Whisper,
}

/// Detect the ASR architecture from `dir/config.json`.
pub fn detect_asr_kind(dir: &Path) -> Result<AsrModelKind> {
    let config_path = dir.join("config.json");
    let raw = std::fs::read_to_string(&config_path)
        .map_err(|e| SpeechError::Config(format!("{}: {e}", config_path.display())))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| SpeechError::Config(format!("{}: {e}", config_path.display())))?;
    let model_type = val
        .get("model_type")
        .and_then(|v| v.as_str())
        .map(str::to_lowercase);
    if matches!(model_type.as_deref(), Some("cohere_asr_v2" | "cohere_asr")) {
        return Ok(AsrModelKind::CohereAsrV2);
    }
    if matches!(model_type.as_deref(), Some("fish_omni")) {
        return Ok(AsrModelKind::FishOmni);
    }
    if matches!(model_type.as_deref(), Some("whisper")) {
        return Ok(AsrModelKind::Whisper);
    }
    if let Some(archs) = val.get("architectures").and_then(|v| v.as_array()) {
        for arch in archs {
            if let Some(name) = arch.as_str() {
                if name.eq_ignore_ascii_case("CohereAsrV2ForConditionalGeneration") {
                    return Ok(AsrModelKind::CohereAsrV2);
                }
                if name.eq_ignore_ascii_case("FishOmniModel") {
                    return Ok(AsrModelKind::FishOmni);
                }
                if name.eq_ignore_ascii_case("WhisperForConditionalGeneration") {
                    return Ok(AsrModelKind::Whisper);
                }
            }
        }
    }
    Ok(AsrModelKind::Qwen3Asr)
}

/// Unified speech-to-text recognizer dispatching between Qwen3-ASR,
/// Cohere Transcribe 2.0, and Fish Audio Realtime1-Mini-Thinker.
pub enum SpeechRecognizer {
    /// Qwen3-ASR recognizer.
    Qwen3(Box<Qwen3Asr>),
    /// Cohere Transcribe 2.0 recognizer with built-in alignment heads.
    Cohere(Box<CohereAsr>),
    /// Fish Audio Realtime1-Mini-Thinker multimodal audio-to-text recognizer.
    FishOmni(Box<FishOmniThinker>),
    /// OpenAI Whisper encoder-decoder recognizer.
    Whisper(Box<WhisperAsr>),
}

impl SpeechRecognizer {
    /// Load Qwen3-ASR, Cohere Transcribe 2.0, FishOmni, or Whisper from `dir`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        match detect_asr_kind(dir)? {
            AsrModelKind::Qwen3Asr => Ok(Self::Qwen3(Box::new(Qwen3Asr::from_dir(dir)?))),
            AsrModelKind::CohereAsrV2 => Ok(Self::Cohere(Box::new(CohereAsr::from_dir(dir)?))),
            AsrModelKind::FishOmni => Ok(Self::FishOmni(Box::new(FishOmniThinker::from_dir(dir)?))),
            AsrModelKind::Whisper => Ok(Self::Whisper(Box::new(WhisperAsr::from_dir(dir)?))),
        }
    }

    /// Load Qwen3-ASR, Cohere Transcribe 2.0, FishOmni, or Whisper from `dir`, cast to `dtype` where applicable.
    pub fn from_dir_as(dir: &Path, dtype: Dtype) -> Result<Self> {
        match detect_asr_kind(dir)? {
            AsrModelKind::Qwen3Asr => Ok(Self::Qwen3(Box::new(Qwen3Asr::from_dir_as(dir, dtype)?))),
            AsrModelKind::CohereAsrV2 => {
                Ok(Self::Cohere(Box::new(CohereAsr::from_dir_as(dir, dtype)?)))
            }
            AsrModelKind::FishOmni => Ok(Self::FishOmni(Box::new(FishOmniThinker::from_dir_as(
                dir, dtype,
            )?))),
            AsrModelKind::Whisper => Ok(Self::Whisper(Box::new(WhisperAsr::from_dir_as(
                dir, dtype,
            )?))),
        }
    }

    /// Whether this model provides word-level timestamps without an external aligner.
    pub fn supports_native_alignment(&self) -> bool {
        match self {
            Self::Qwen3(_) | Self::FishOmni(_) => false,
            Self::Cohere(asr) => asr.supports_alignment(),
            Self::Whisper(_) => true,
        }
    }

    /// Transcribe mono 16 kHz `audio`.
    pub fn transcribe(
        &mut self,
        audio: &[f32],
        options: &TranscribeOptions,
    ) -> Result<Transcription> {
        match self {
            Self::Qwen3(asr) => asr.transcribe(audio, options),
            Self::Cohere(asr) => {
                let cohere_opts = cohere_options(options)?;
                asr.transcribe(audio, &cohere_opts)
            }
            Self::FishOmni(fish) => fish.transcribe(audio, options.context.as_deref()),
            Self::Whisper(whisper) => whisper.transcribe(audio, options),
        }
    }

    /// Transcribe mono 16 kHz `audio` with word-level timestamps, using the
    /// built-in alignment heads for Cohere Transcribe 2.0, Whisper's timestamp
    /// spans, or the provided `aligner` for Qwen3-ASR.
    pub fn transcribe_timed(
        &mut self,
        aligner: Option<&mut Qwen3ForcedAligner>,
        audio: &[f32],
        options: &TranscribeOptions,
    ) -> Result<(Transcription, Vec<WordTiming>)> {
        match self {
            Self::Qwen3(asr) => {
                let aligner = aligner.ok_or_else(|| {
                    SpeechError::Request(
                        "word timestamps for Qwen3-ASR require a Qwen3-ForcedAligner".to_owned(),
                    )
                })?;
                asr.transcribe_timed(aligner, audio, options)
            }
            Self::Cohere(asr) => {
                let cohere_opts = cohere_options(options)?;
                asr.transcribe_timed(audio, &cohere_opts)
            }
            Self::FishOmni(_) => Err(SpeechError::Request(
                "word timestamps are not supported for FishOmni models".to_owned(),
            )),
            Self::Whisper(whisper) => whisper.transcribe_timed(audio, options),
        }
    }
}

fn cohere_options(options: &TranscribeOptions) -> Result<CohereTranscribeOptions> {
    let mode = match options
        .mode
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
    {
        None | Some("verbatim") => cohere_asr::TranscriptMode::Verbatim,
        Some("clean") => cohere_asr::TranscriptMode::Clean,
        Some(other) => {
            return Err(SpeechError::Request(format!(
                "unknown Cohere --mode `{other}`; expected verbatim or clean"
            )));
        }
    };
    Ok(CohereTranscribeOptions {
        language: options.language.clone(),
        mode,
        punctuation: !options.no_punctuation,
    })
}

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
