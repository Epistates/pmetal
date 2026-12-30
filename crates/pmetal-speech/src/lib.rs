//! Speech for PMetal: text to speech and speech to text on Apple Silicon.
//!
//! - [`tts`]: Qwen3-TTS, named speakers (CustomVoice), voice descriptions
//!   (VoiceDesign), or voices cloned from a short reference clip (Base),
//!   streamed as audio is generated.
//! - [`stt`]: Qwen3-ASR, steered toward the words a clip is likely to hold,
//!   and its words timed by Qwen3-ForcedAligner.
//! - [`finetune`]: Qwen3-TTS speaker fine-tuning (`Qwen3Tts::finetune_speaker`)
//!   and Qwen3-ASR fine-tuning (`Qwen3Asr::finetune`).

#![warn(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
pub mod error;
pub mod finetune;
pub mod omni;
mod qwen3;
pub mod stt;
pub mod tts;

pub use error::{Result, SpeechError};
pub use finetune::{FinetuneOptions, FinetuneReport};
pub use omni::{
    Code2WavBackend, MiniCpmOAudioConfig, MiniCpmOAudioEncoder, MiniCpmOForwardOutput,
    MiniCpmOMultimodalInput, MiniCpmOPipeline, MiniCpmOTtsConfig, MiniCpmOTtsDecoder,
    MiniCpmOTtsSampling, OmniForwardInput, OmniPipelineOutput, OmniTalker, OmniTalkerConfig,
    OmniTextConfig, OmniThinker, OmniThinkerConfig, OmniThinkerOutput, Qwen3OmniConfig,
    Qwen3OmniPipeline,
};
pub use stt::{
    AlignmentResult, AsrModelKind, CohereAsr, CohereTranscribeOptions, FishAudioEncoder,
    FishAudioEncoderConfig, FishAudioEncoderStream, FishAudioFrontend, FishFrontendConfig,
    FishOmniAudioSession, FishOmniConfig, FishOmniMessage, FishOmniOptions, FishOmniResponse,
    FishOmniThinker, FishToolCall, Qwen3Asr, Qwen3ForcedAligner, SpeechRecognizer, StreamOptions,
    TranscribeOptions, TranscriptMode, TranscriptStream, Transcription, UnalignedWord, WhisperAsr,
    WhisperConfig, WordTiming, detect_asr_kind, fish_audio_tokens,
};
pub use tts::{
    AudioChunking, ClonedVoice, KokoroConfig, KokoroTts, Qwen3Tts, SpeechRequest, SpeechSampling,
    SynthesisOptions, SynthesisReport, TextInput, TtsModelKind, Voice, is_kokoro_dir,
};

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
