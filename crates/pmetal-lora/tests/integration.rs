//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod common;

mod adapted_decode;
mod adapter_dtype;
mod adapter_gradients;
mod adapter_modes;
mod attention_gradients;
mod base_parity;
mod default_targets;
mod encoder_adapters;
mod expert_adapters;
mod frozen_by_design;
mod full_finetune_gradients;
mod gradient_checkpointing;
mod init_methods;
mod modelopt_qlora;
mod neftune;
mod packed_positions;
mod peft_interop;
mod qat;
mod qlora;
