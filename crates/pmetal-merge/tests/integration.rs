//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod common;

mod conditional_parameters;
mod dtype_consistency;
mod fp8_checkpoints;
mod full_merge_pipeline;
mod loader_robustness;
mod lora_fold;
mod moe_alignment;
mod moe_permutation;
mod paper_references;
mod pipeline;
mod stochastic_methods;
