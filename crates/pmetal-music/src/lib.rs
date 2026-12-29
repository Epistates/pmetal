#![warn(missing_docs)]

//! Native Apple Silicon text-to-song generation for [`ACE-Music/ACE-Music-V1-Flash`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash).
//!
//! `pmetal-music` implements the full 4-component ACE-Music pipeline on MLX:
//! 1. **Looped Qwen3.5 LM + `Qwen3DSpark` Drafter** ([`lm`]): 3-stage
//!    composition (`plan` YAML metadata -> optional `abc` musical score -> 25 Hz
//!    semantic music tokens `<|00000|>`..`<|32767|>`) with `orthoinj` loop
//!    boundaries, restricted stage vocabularies, and sampled speculative decoding.
//! 2. **Bidirectional GDN Streaming DiT** ([`dit`]): dual 24-layer causal text
//!    encoders, 24-layer bidirectional GDN + refiner backbone, flow-matching
//!    ODE solvers (`midpoint`, `ab3`, `euler`), and optional APG/CFG guidance.
//! 3. **48 kHz Stereo Spectral Audio Decoder** ([`decoder`]): phase-split
//!    2D transposed convolutions, Metal `SnakeBeta2d` + phase interleave +
//!    centered Hann-window overlap-add ISTFT kernels (`hop = 480`).
//! 4. **Streaming Timeline & Pipeline** ([`timeline`], [`pipeline`]):
//!    overlapping `768`-frame streaming windows with linear latent crossfading,
//!    low-memory staged mode, and stereo 16-bit WAV export.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]
pub mod config;
pub mod contract;
pub mod decoder;
pub mod dit;
pub mod error;
pub mod lm;
pub mod pipeline;
pub mod sampling;
pub mod timeline;
pub mod window_plan;

pub use config::{
    AudioDecoderConfig, DitConfig, DitSamplerDefaults, DitSamplerKind, MusicPipelineConfig,
    MusicPrecision, MusicRequest, MusicSamplingConfig, StageSampling,
};
pub use contract::{DitCondition, MUSIC_TOKEN_RATE_HZ, MUSIC_TOKEN_VOCAB, PlanMetadata};
pub use decoder::AceMusicAudioDecoder;
pub use dit::{AceMusicDit, DitStepStats};
pub use error::{MusicError, Result};
pub use lm::{AceMusicLm, LmStage, LmStageEvent, LmStageResult};
pub use pipeline::{AceMusicPipeline, MusicEvent, MusicReport};
pub use timeline::{CHANNELS, CONTEXT, FRAME_RATE, HOP, MusicTimeline, SAMPLE_RATE, WINDOW_FRAMES};

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
