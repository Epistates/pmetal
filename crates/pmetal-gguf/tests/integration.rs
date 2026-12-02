//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod dequant_reference;
mod imatrix_test;
mod quantize_reference;
mod real_files;
mod throughput;
