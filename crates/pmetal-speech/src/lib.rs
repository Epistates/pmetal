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
pub mod vad;

pub use error::{Result, SpeechError};
pub use finetune::{FinetuneOptions, FinetuneReport};
pub use omni::{
    Code2WavBackend, DuplexLlmBackend, DuplexState, DuplexTokenTable, DuplexUnitInput,
    DuplexUnitOutput, FcActor, FcClosedSpan, FcConstrainedDecoder, FcDuplexConfig, FcDuplexSession,
    FcFsmConfig, FcFunctionDef, FcInputEvent, FcPhase, FcProtocolFsm, FcSpecialTokenKey,
    FcSpokenOutput, FcStepOptions, FcSymbol, FcTokenRegistry, FcToolCall, FcToolDef, FcToolFormat,
    FcTrack, FcUnitOutput, FcWrapper, KvSlidingWindowConfig, LsDecisionKind, LsDecisionMode,
    MiniCpmOAudioConfig, MiniCpmOAudioEncoder, MiniCpmOAudioStreamCache, MiniCpmODuplexConfig,
    MiniCpmODuplexSession, MiniCpmOForwardOutput, MiniCpmOMultimodalInput, MiniCpmOPipeline,
    MiniCpmOTtsConfig, MiniCpmOTtsDecoder, MiniCpmOTtsSampling, MiniCpmOTtsSession,
    MiniCpmOTtsSessionState, OmniForwardInput, OmniPipelineOutput, OmniTalker, OmniTalkerConfig,
    OmniTextConfig, OmniThinker, OmniThinkerConfig, OmniThinkerOutput, ParsedFcToolCall,
    Qwen3OmniConfig, Qwen3OmniPipeline, SpokenStep, StreamingAudioEncodeOptions,
    StreamingMelProcessor, TtsPadProtocol,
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
    SynthesisOptions, SynthesisReport, TextInput, TtsModelKind, Voice, english_to_ipa,
    is_kokoro_dir, split_speech_chunks,
};
pub use vad::{
    AdaptiveEnergyVad, NeuralVadScorer, SILERO_STATE_LEN, SileroVadBackend, SpeechEndCallback,
    SpeechStartCallback, VAD_FRAME_MS, VAD_FRAME_SAMPLES, VAD_SAMPLE_RATE, VadConfig, VadDecision,
    VadEvent, VadProcessor, VadScorer,
};

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
