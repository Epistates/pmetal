//! Shared building blocks for the native model architectures
//! (`qwen3`, `gemma4`, `gpt_oss`, `llama4`, `deepseek`).
//!
//! Centralises patterns that previously lived as copy-pasted blocks across each
//! engine's `attention.rs`, `cache.rs`, and `forward.rs`/`generate.rs` and
//! drifted in subtle ways. New shared native-engine helpers should land here so
//! the per-arch files stay focused on what genuinely differs.

pub mod generate;
pub mod kv_cache;
