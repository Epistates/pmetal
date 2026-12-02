//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod common;

mod compression_semantics;
mod mlx_backend;
mod mlx_collectives;
mod mlx_expert_parallel;
mod mlx_ring_attention;
mod mlx_tensor_parallel;
mod pipeline_harness_smoke;
mod ring_integration;
mod ring_throughput;
