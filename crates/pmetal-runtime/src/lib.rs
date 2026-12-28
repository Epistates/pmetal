//! PMetal's tensor runtime for Apple Silicon.
//!
//! [`InlineArray`] is the array every pmetal crate computes with: a
//! stack-allocated handle with no per-op heap allocation, over MLX's lazy
//! graph today, reached through `extern "C"` calls into this crate's C++.
//! On it sit compiled graphs ([`CompiledFn`]), autodiff
//! ([`value_and_grad`](inline_array::value_and_grad)), the native inference
//! engines, the decode sampler, optimizers, the TurboQuant KV cache and
//! pmetal's own Metal kernels. MLX is an implementation detail behind this
//! API, kept where it is the best choice and replaced by our own kernels where
//! they are faster or more correct.
//!
//! The [`compat`] module builds the model-facing API on top of it (`Array`,
//! `Dtype`, `Module`, `ModuleParameters`, optimizers, layers, etc.), so model
//! code never touches the FFI directly. The [`nn`] module holds the operations
//! a model's forward and loss are built from (attention, the gated delta rule,
//! the cut cross-entropy loss, rotary embeddings at explicit positions, the
//! mixture-of-experts combine), and [`memory`] the allocator and system memory
//! figures.
//!
//! An op that fails in C++ records the error instead of aborting: see
//! [`check_unobserved_error`] and the `try_*` ops in [`try_ops`].
//!
//! The crate builds MLX from source and links it statically; the crate
//! README lists the environment variables that control that build.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

#[macro_use]
mod bridge_extern;

mod callback;
mod env_flag;
mod strict_seed;

pub mod inline_array;
pub use inline_array::{InlineArray, MetalKernel, QuantizedMode, TemplateArg};

pub mod metallib;

pub mod error;
pub use error::{
    RuntimeError, RuntimeResult, check_last_error, check_unobserved_error, checked,
    clear_last_error, error_log_mode, expect_runtime_errors, set_error_log_mode,
};

pub mod dtype;

pub mod compile;
pub use compile::CompiledFn;

pub mod activation_stats;
pub mod scalar;
pub mod try_ops;

pub mod compat;
pub mod decode;
pub mod distributed;
pub mod logits_processor;

mod adamw_kernel;
mod codebook_kernel;
pub mod exlr8_kernel;
pub mod external_linear;
pub mod gdn_chunk_kernel;
#[cfg(feature = "native-models")]
mod gdn_packed;
#[cfg(feature = "native-models")]
pub(crate) mod gdn_tree_kernel;
pub mod hadamard;
pub mod lora_bgmv_kernel;
pub mod ngram_hash_kernel;
pub mod optimizer;
pub mod qsa_kernel;
pub(crate) mod softcap_sdpa_kernel;
pub mod two_segment_sdpa;
pub mod varlen_sdpa_kernel;
pub use optimizer::{AdamW, ParamClass, ParamSet};

pub mod disk_embedding;
pub mod memory;
pub mod nn;
#[cfg(feature = "experimental-plugins")]
pub mod plugin_abi;
pub mod rope;
pub mod safetensors_header;

pub mod mlx_quant;
pub mod training;
pub mod turboquant;
pub mod turboquant_dispatch;

pub mod native_weight;
pub use native_weight::{EmbeddingWeight, LayerWeight, QuantParams};

#[cfg(feature = "native-models")]
pub mod native_checkpoint;
pub mod native_common;
pub mod native_loader;
#[cfg(feature = "native-models")]
pub mod native_moe;

#[cfg(feature = "native-models")]
pub mod deepseek_native;
#[cfg(feature = "native-models")]
pub mod gemma4_native;
#[cfg(feature = "native-models")]
pub mod gpt_oss_native;
#[cfg(feature = "native-models")]
pub mod llama4_native;
#[cfg(feature = "native-models")]
pub mod qwen3_native;

/// Unified facade grouping all compiled fast-path native inference engines and
/// shared weight/cache helpers under one namespace (`pmetal_runtime::native::*`).
#[cfg(feature = "native-models")]
pub mod native {
    pub use crate::deepseek_native as deepseek;
    pub use crate::gemma4_native as gemma4;
    pub use crate::gpt_oss_native as gpt_oss;
    pub use crate::llama4_native as llama4;
    pub use crate::native_checkpoint as checkpoint;
    pub use crate::native_common as common;
    pub use crate::native_loader as loader;
    pub use crate::native_moe as moe;
    pub use crate::native_weight as weight;
    pub use crate::qwen3_native as qwen3;
}

#[cfg(test)]
mod f64_reference;

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
