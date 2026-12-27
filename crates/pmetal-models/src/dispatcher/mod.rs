//! Dynamic model dispatch based on config.json model_type.
//!
//! This module provides automatic architecture detection and model loading,
//! eliminating the need for hardcoded model types in application code.

#[macro_use]
mod macros;

mod capabilities;
mod config;
mod exec;
mod gguf_load;
mod load;
mod load_helpers;
mod loss;
mod registry;
mod stream_load;

pub use config::{config_value, gemma_text_key, parse_gemma_config, with_gemma3_text_defaults};
pub use load_helpers::DynamicModelLoadOptions;
pub use loss::{CceLoss, LmHead};
pub use registry::{DynamicModel, ModelArchitecture};

#[cfg(test)]
use {
    crate::architectures::{
        DeepSeekConfig, Gemma4Config, Gemma4ForCausalLM, Llama4TextConfig, LlamaConfig,
        LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM, Qwen3NextConfig, Qwen3NextForCausalLM,
        Qwen3NextRoutedExpertMode,
    },
    config::{resolve_architecture, sanitize_non_finite},
    pmetal_runtime::compat::{Array, Dtype, VisitLinears},
    pmetal_runtime::distributed::Group,
    std::sync::Arc,
};

#[cfg(test)]
mod registry_tests;
#[cfg(test)]
pub(crate) use registry_tests::check_local_verify_cache;
#[cfg(test)]
mod tests;
