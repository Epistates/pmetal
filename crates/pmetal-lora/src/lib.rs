//! LoRA and QLoRA implementations for PMetal.
//!
//! This crate provides:
//! - LoRA (Low-Rank Adaptation), rsLoRA and DoRA adapters on any architecture
//!   the dispatcher loads ([`AdaptedModel`])
//! - QLoRA: the same, over a base packed to NF4, NVFP4 or 8-bit integers
//!   ([`quantize_base`])
//! - Quantization-Aware Training (QAT) via STE fake quantization ([`qat`])
//! - Adapters saved and read in the PEFT layout ([`peft`])
//!
//! # Architecture-Agnostic Training
//!
//! Use [`DynamicLoraModel`] to automatically detect and load the correct
//! model architecture for training:
//!
//! ```no_run
//! use pmetal_lora::DynamicLoraModel;
//! use pmetal_core::LoraConfig;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Auto-detects Llama, Qwen2, Qwen3, etc.
//! let model = DynamicLoraModel::from_pretrained("/path/to/model", LoraConfig::default())?;
//! # let _ = model;
//! # Ok(())
//! # }
//! ```

#![cfg_attr(not(test), deny(clippy::unwrap_used))]
pub mod adapted;
mod dynamic;
mod init;
mod lora;
pub mod peft;
pub mod qat;
mod qlora;
pub(crate) mod target_match;
mod trainable;

pub use adapted::{AdaptedModel, FullFineTune};
pub use dynamic::*;
pub use lora::*;
pub use peft::{
    AdapterHandle, AdapterOptions, DORA_EPS, LoraSide, dora_row_norms, dora_scale_factor,
    parse_lora_tensor_name, peft_spec_from_json, resolve_peft_param_key,
};
pub use pmetal_runtime::compat::{
    AffineQuantScheme, CodebookQuantScheme, Int4SymmetricScheme, Mxfp4QuantScheme, Nf4QuantScheme,
    Nvfp4QuantScheme, QatState, QuantScheme, builtin_quant_scheme,
};
pub use qat::{
    QatConfig, QatReport, attach_qat_to_model, detach_qat_from_model, set_model_qat_enabled,
};
pub use qlora::*;
pub use trainable::*;

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
