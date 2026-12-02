//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

#[allow(dead_code)]
mod common;

mod bpe_files;
mod chat_template_audit;
mod chat_template_kwargs_parity;
mod chat_template_suite;
mod fixed_size_image_parity;
mod gemma4_image_parity;
mod gguf_tokenizer_e2e;
mod mllama_image_parity;
mod pillow_resample_parity;
mod qwen3_5_processor_parity;
mod sft_samples;
mod streaming_test;
mod throughput;
