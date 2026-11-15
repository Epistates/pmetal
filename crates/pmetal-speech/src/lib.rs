//! Speech for PMetal: text to speech and speech to text on Apple Silicon.
//!
//! - [`tts`]: Qwen3-TTS, named speakers directed in plain words, streamed as
//!   it is generated.

#![warn(missing_docs)]

pub mod error;
mod qwen3;
pub mod tts;

pub use error::{Result, SpeechError};
pub use tts::{
    AudioChunking, Qwen3Tts, SpeechRequest, SpeechSampling, SynthesisOptions, SynthesisReport,
};

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
