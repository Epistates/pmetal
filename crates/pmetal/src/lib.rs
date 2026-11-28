//! # PMetal
//!
//! High-performance LLM fine-tuning framework for Apple Silicon.
//!
//! This crate re-exports the PMetal sub-crates behind feature flags for
//! convenient single-dependency usage:
//!
//! ```toml
//! [dependencies]
//! pmetal = "0.7"
//! pmetal = { version = "0.7", features = ["full"] }  # all library sub-crates
//! ```
//!
//! ## Feature Flags
//!
//! | Feature | Crate | Default | Notes |
//! |---------|-------|---------|-------|
//! | `core` | `pmetal-core` | yes | Foundation types, configs, traits |
//! | `gguf` | `pmetal-gguf` | yes | GGUF format support |
//! | `metal` | `pmetal-metal` | yes | Metal GPU kernels |
//! | `hub` | `pmetal-hub` | yes | HuggingFace Hub integration + model resolution |
//! | `runtime` | `pmetal-runtime` | yes | Tensor runtime: arrays, ops, native engines |
//! | `cache` | `pmetal-cache` | yes | KV caches, prefix reuse, speculative-decoding state |
//! | `models` | `pmetal-models` | yes | LLM architectures |
//! | `lora` | `pmetal-lora` | yes | LoRA/QLoRA training |
//! | `trainer` | `pmetal-trainer` | yes | Training loops (enables `data` + `distill`) |
//! | `ane` | `pmetal-metal` | yes | Apple Neural Engine integration |
//! | `data` | `pmetal-data` | yes | Dataset loading |
//! | `distill` | `pmetal-distill` | yes | Knowledge distillation |
//! | `merge` | `pmetal-merge` | yes | Model merging strategies |
//! | `vocoder` | `pmetal-vocoder` | yes | BigVGAN neural vocoder |
//! | `speech` | `pmetal-speech` | yes | Qwen3-TTS, Qwen3-ASR, forced aligner |
//! | `distributed` | `pmetal-distributed` | yes | Distributed training & cluster discovery |
//! | `mhc` | `pmetal-mhc` | no | Manifold-Constrained Hyper-Connections |
//! | `serve` | `pmetal-serve` | no | OpenAI & Anthropic HTTP inference server |
//! | `mcp` | `pmetal-mcp` | no | Model Context Protocol server |
//! | `full` | (all) | no | All library features |
//!
//! ## Direct SDK Usage
//!
//! Use the sub-crate APIs directly for full control:
//!
//! ```rust,no_run
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! use pmetal::hub::resolve_model_path;
//! use pmetal::data::{Tokenizer, chat_templates::{detect_chat_template, Message}};
//! use pmetal::models::{DynamicModel, GenerationConfig, generate_cached_async};
//!
//! let model_path = resolve_model_path("Qwen/Qwen3-0.6B", None, None).await?;
//! let tokenizer = Tokenizer::from_model_dir(&model_path)?;
//! let template = detect_chat_template(&model_path, "Qwen/Qwen3-0.6B");
//! let formatted = template.apply(&[Message::user("What is 2+2?")]).text;
//! let input_ids = tokenizer.encode(&formatted)?; // the template wrote the BOS
//!
//! let mut model = DynamicModel::load(&model_path)?;
//! let mut cache = model.create_cache(input_ids.len() + 256);
//! let gen_config = GenerationConfig::sampling(256, 0.7);
//! let output = generate_cached_async(
//!     |input, cache| model.forward_with_hybrid_cache(input, None, Some(cache), None),
//!     &input_ids, gen_config, &mut cache,
//! )?;
//! let text = tokenizer.decode(&output.token_ids[input_ids.len()..])?;
//! # Ok(())
//! # }
//! ```

pub mod version;

/// Unified inference pipeline shared by CLI, GUI, and serve.
///
/// Requires features: `hub`, `data`, `models`.
#[cfg(all(feature = "hub", feature = "data", feature = "models"))]
pub mod inference_runner;

/// Bridge-native inference implementations shared by CLI and library callers.
#[cfg(any(feature = "models", feature = "native-only"))]
pub mod native_inference;

/// Shared parsing of assistant responses, including `<think>` handling.
pub mod response_parser;

// NOTE: `core` below shadows the Rust built-in `core` crate within this file.
// Any code added here that needs `core::fmt`, `core::mem`, etc. must use `::core::`.
#[cfg(feature = "core")]
pub use pmetal_core as core;

#[cfg(feature = "gguf")]
pub use pmetal_gguf as gguf;

#[cfg(feature = "metal")]
pub use pmetal_metal as metal;

#[cfg(feature = "hub")]
pub use pmetal_hub as hub;

#[cfg(feature = "distributed")]
pub use pmetal_distributed as distributed;

#[cfg(feature = "mhc")]
pub use pmetal_mhc as mhc;

#[cfg(feature = "runtime")]
pub use pmetal_runtime as runtime;

#[cfg(feature = "cache")]
pub use pmetal_cache as cache;

#[cfg(feature = "models")]
pub use pmetal_models as models;

#[cfg(feature = "lora")]
pub use pmetal_lora as lora;

#[cfg(feature = "data")]
pub use pmetal_data as data;

#[cfg(feature = "trainer")]
pub use pmetal_trainer as trainer;

#[cfg(feature = "distill")]
pub use pmetal_distill as distill;

#[cfg(feature = "merge")]
pub use pmetal_merge as merge;

#[cfg(feature = "vocoder")]
pub use pmetal_vocoder as vocoder;

#[cfg(feature = "speech")]
pub use pmetal_speech as speech;

#[cfg(feature = "serve")]
pub use pmetal_serve as serve;

#[cfg(feature = "mcp")]
pub use pmetal_mcp as mcp;

#[cfg(feature = "dashboard")]
pub use pmetal_supervisor as supervisor;

/// Convenience re-exports of the most commonly used types.
///
/// ```rust
/// use pmetal::prelude::*;
/// ```
pub mod prelude {
    // Core types take precedence (PMetalError, Result)
    #[cfg(feature = "core")]
    pub use pmetal_core::prelude::*;

    // Metal prelude minus Result (use metal::Result explicitly to avoid ambiguity)
    #[cfg(feature = "metal")]
    pub use pmetal_metal::prelude::{
        BufferUsage, MetalBuffer, MetalContext, MetalError, PipelineCache,
    };

    // Runtime prelude minus Dtype (use runtime::compat::Dtype explicitly to avoid ambiguity with core::Dtype)
    #[cfg(feature = "runtime")]
    pub use pmetal_runtime::compat::builder::Builder;
    #[cfg(feature = "runtime")]
    pub use pmetal_runtime::compat::{Array, Module, ModuleParameters, Param};

    #[cfg(feature = "distributed")]
    pub use pmetal_distributed::prelude::*;

    #[cfg(feature = "mhc")]
    pub use pmetal_mhc::prelude::*;

    // Trainer types
    #[cfg(feature = "trainer")]
    pub use pmetal_trainer::{
        CheckpointManager, ParamGroupOptimizerBuilder, TrainOptimizer, TrainingLoop,
        TrainingLoopConfig,
    };

    // Data types
    #[cfg(feature = "data")]
    pub use pmetal_data::{
        DataLoader, DataLoaderConfig, DatasetFormat, Tokenizer, TrainingDataset,
    };

    // Model types
    #[cfg(feature = "models")]
    pub use pmetal_models::{DynamicModel, GenerationConfig, ModelArchitecture};

    // LoRA types
    #[cfg(feature = "lora")]
    pub use pmetal_lora::{DynamicLoraModel, TrainableModel};

    // Hub functions
    #[cfg(feature = "hub")]
    pub use pmetal_hub::{download_file, download_model, resolve_model_path};

    // Callback types (defined in core, but only useful with trainer)
    #[cfg(feature = "core")]
    pub use pmetal_core::TrainingCallback;

    // Trainer callbacks
    #[cfg(feature = "trainer")]
    pub use pmetal_trainer::{LoggingCallback, MetricsJsonCallback, ProgressCallback};
}

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
