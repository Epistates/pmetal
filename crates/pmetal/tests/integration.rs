//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

#[allow(dead_code)]
mod common;
#[allow(dead_code)]
mod tiny_model;

mod engine_ab_real_weights;
#[cfg(all(unix, feature = "speech", feature = "cli"))]
mod epichord;
mod fuse_expert_adapters;
#[path = "graceful_stop/main.rs"]
mod graceful_stop;
#[path = "infer/main.rs"]
mod infer;
mod infer_video_real_weights;
mod serve_reasoning_real_weights;
mod serve_vision_real_weights;
mod turboquant_real_weights;
