//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod cohere_asr_release;
mod media_release;
mod qwen3_asr_release;
mod qwen3_tts_release;
