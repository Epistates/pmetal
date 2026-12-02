//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod common;

mod activation;
mod audio;
mod audio_decode;
mod cqt;
mod cqt_discriminator;
mod discriminators;
mod fused;
mod generator;
mod layers;
mod loss;
mod memory;
mod qwen3_tts_codec;
mod qwen3_tts_codec_encoder;
mod real_checkpoint;
mod train;
