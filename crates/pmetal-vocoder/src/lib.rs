//! Neural vocoder for text-to-speech synthesis.
//!
//! This crate implements BigVGAN, a universal neural vocoder that converts
//! mel spectrograms to high-fidelity audio waveforms (Lee et al., 2023),
//! optimised for Apple Silicon using MLX. Checkpoints released with the
//! reference implementation load unchanged.
//!
//! # Architecture
//!
//! BigVGAN uses:
//! - Transposed convolutions for upsampling (256x for 24 kHz)
//! - Anti-aliased Multi-Periodicity (AMP) blocks with Snake activations
//! - Multi-period, multi-resolution, multi-band and constant-Q discriminators
//!   for adversarial training (enabled via the `train` feature)
//!
//! Inference runs the activations as one fused GPU kernel after
//! [`BigVGAN::prepare_for_inference`]; [`StreamingSynthesizer`] synthesises
//! live or very long input piece by piece with output identical to a single
//! pass.
//!
//! The crate also encodes and decodes neural codec tokens ([`codec`]): the
//! Qwen3-TTS 12 Hz codec, decoding streamed frame by frame as a text-to-speech
//! model generates them ([`codec::Qwen3TtsCodec`], [`codec::Qwen3TtsCodecStream`])
//! and encoding reference audio for voice cloning ([`codec::Qwen3TtsCodecEncoder`]).
//!
//! # Example
//!
//! ```no_run
//! use pmetal_runtime::compat::Array;
//! use pmetal_vocoder::{BigVGAN, Result};
//!
//! # async fn run(mel: &Array) -> Result<Array> {
//! // Load a released model (a Hugging Face id or a local directory).
//! let vocoder = BigVGAN::from_pretrained("nvidia/bigvgan_v2_24khz_100band_256x").await?;
//!
//! // `mel` is [batch, 100, frames]; the result is [batch, 1, frames * 256].
//! vocoder.forward(mel)
//! # }
//! ```

#![cfg_attr(not(test), deny(clippy::unwrap_used))]
pub mod audio;
pub mod checkpoint;
pub mod codec;
pub mod config;
#[cfg(feature = "train")]
pub mod discriminator;
pub mod error;
pub mod generator;
#[cfg(feature = "train")]
pub mod loss;
pub mod nn;
pub mod token2wav;
#[cfg(feature = "train")]
pub mod train;

pub use config::*;
pub use error::*;
pub use generator::{BigVGAN, StreamingSynthesizer};

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
