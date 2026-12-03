//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod common;

mod activation;
mod audio;
mod audio_decode;
#[cfg(feature = "train")]
mod cqt;
#[cfg(feature = "train")]
mod cqt_discriminator;
#[cfg(feature = "train")]
mod discriminators;
mod fused;
mod generator;
mod layers;
#[cfg(feature = "train")]
mod loss;
#[cfg(feature = "train")]
mod memory;
mod qwen3_tts_codec;
mod qwen3_tts_codec_encoder;
#[cfg(feature = "train")]
mod real_checkpoint;
#[cfg(feature = "train")]
mod train;
