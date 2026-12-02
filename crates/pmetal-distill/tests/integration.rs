//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod attention_transfer;
mod loss_contract;
mod minillm_policy_gradient;
mod offline_cache;
mod rationale;
mod sampled_kd;
mod soft_loss_gradients;
mod sota_loss_dispatch;
mod taid_paper;
