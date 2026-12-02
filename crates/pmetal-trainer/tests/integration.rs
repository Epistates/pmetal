//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod checkpoint_memory;
mod determinism;
mod distributed_compressed_sync;
mod distributed_smoke;
mod distributed_training;
mod eval_model;
mod full_finetune;
mod gemma4_pretrain;
mod gpt_oss_pretrain;
mod grpo_real_model;
mod optimizer_parity;
mod phi_pretrain;
mod pretrain_checkpoint;
mod pretrain_documents;
mod pretrain_smoke;
mod qwen3_moe_pretrain;
mod qwen3_next_pretrain;
mod training_e2e;
