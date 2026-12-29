//! Compiled fast-path native LLM inference engines over [`pmetal_runtime`].
//!
//! Each engine runs directly against [`pmetal_runtime::InlineArray`] and shared
//! runtime primitives (`native_common::kv_cache`, `native_loader`, `native_moe`,
//! `native_weight`) without pulling in `pmetal-models`, `pmetal-cache`,
//! `pmetal-data`, or `pmetal-gguf`.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

mod env_flag;

pub(crate) use pmetal_runtime::{
    InlineArray, QuantParams, QuantizedMode, RuntimeError, RuntimeResult,
};
#[cfg(test)]
pub(crate) use pmetal_runtime::{compat, inline_array};

pub mod deepseek_native;
pub mod gemma4_native;
pub mod generate;
pub mod gpt_oss_native;
pub mod llama4_native;
pub mod native_checkpoint;
pub mod qwen3_native;

pub use deepseek_native as deepseek;
pub use gemma4_native as gemma4;
pub use gpt_oss_native as gpt_oss;
pub use llama4_native as llama4;
pub use native_checkpoint as checkpoint;
pub use qwen3_native as qwen3;

/// Re-exports matching the legacy `pmetal_runtime::native_common` path for
/// intra-crate references inside the extracted engines.
pub mod native_common {
    pub use crate::generate;
    pub use pmetal_runtime::native_common::kv_cache;
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
