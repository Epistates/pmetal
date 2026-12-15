//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod support;

mod adapters_http;
mod anthropic_messages;
mod api_errors;
mod batching_real_weights;
mod cancellation;
mod cluster_http;
mod completions_echo;
mod continuous_http;
mod count_tokens;
mod embeddings;
#[cfg(feature = "image")]
mod image_gen_route;
#[cfg(feature = "image")]
mod image_upscale_route;
mod media_tiny_vlm;
mod mllama_real_weights;
#[cfg(feature = "music")]
mod music_route;
mod ollama_http;
mod openai_chat;
mod prometheus_metrics;
mod real_model_api;
mod real_tool_calls;
mod responses_api;
mod speculative;
#[cfg(feature = "speech")]
mod speech_route;
mod structured_output;
#[cfg(feature = "speech")]
mod transcription_route;
#[cfg(feature = "video")]
mod video_route;
