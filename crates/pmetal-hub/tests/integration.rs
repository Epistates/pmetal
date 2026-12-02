//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod support;

mod download_fake_hub;
mod download_options;
mod real_hub;
mod search_fake_hub;
mod upload_fake_hub;
