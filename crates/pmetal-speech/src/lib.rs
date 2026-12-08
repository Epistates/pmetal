//! Speech for PMetal: text to speech and speech to text on Apple Silicon.
//!
//! - [`tts`]: Qwen3-TTS, named speakers directed in plain words, streamed as
//!   it is generated.
//! - [`stt`]: Qwen3-ASR, steered toward the words a clip is likely to hold,
//!   and its words timed by Qwen3-ForcedAligner.
//! - [`finetune`]: Qwen3-TTS speaker fine-tuning (`Qwen3Tts::finetune_speaker`)
//!   and Qwen3-ASR fine-tuning (`Qwen3Asr::finetune`).

#![warn(missing_docs)]

pub mod error;
pub mod finetune;
mod qwen3;
pub mod stt;
pub mod tts;

pub use error::{Result, SpeechError};
pub use finetune::{FinetuneOptions, FinetuneReport};
pub use stt::{
    Qwen3Asr, Qwen3ForcedAligner, StreamOptions, TranscribeOptions, TranscriptStream,
    Transcription, WordTiming,
};
pub use tts::{
    AudioChunking, ClonedVoice, Qwen3Tts, SpeechRequest, SpeechSampling, SynthesisOptions,
    SynthesisReport, TextInput, TtsModelKind, Voice,
};

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
