//! # PMetal
//!
//! High-performance LLM fine-tuning framework for Apple Silicon.
//!
//! This crate re-exports the PMetal sub-crates behind feature flags for
//! convenient single-dependency usage:
//!
//! ```toml
//! [dependencies]
//! pmetal = "0.14"
//! pmetal = { version = "0.14", features = ["full"] }  # all library sub-crates
//! # Slim library dependency without the CLI binary:
//! pmetal = { version = "0.14", default-features = false, features = ["hub", "data", "models"] }
//! ```
//!
//! ## Feature Flags
//!
//! | Feature | Crate | Default | Notes |
//! |---------|-------|---------|-------|
//! | `cli` | `pmetal` | yes | CLI binary and CLI-only dependencies |
//! | `dashboard` | `pmetal-supervisor` | no | TUI control center (enables `cli` and `supervisor`) |
//! | `supervisor` | `pmetal-supervisor` | no | Supervised `pmetal` subprocess runner and macOS Seatbelt sandbox |
//! | `core` | `pmetal-core` | yes* | Foundation types, configs, traits, job specs, fit, restricted PyTorch reader |
//! | `gguf` | `pmetal-gguf` | yes* | GGUF format reader, writer, 33 quantization methods (incl. IQ1–IQ3) |
//! | `metal` | `pmetal-metal` | yes* | Metal 3/4/4.1 GPU kernels, NAX ops, and counter heaps |
//! | `hub` | `pmetal-hub` | yes* | HuggingFace Hub client (re-exports `fit` and `torch` from `pmetal-core`) |
//! | `runtime` | `pmetal-runtime` | yes* | Tensor runtime: arrays, ops, MLX/NAX JIT, custom Metal kernels |
//! | `cache` | `pmetal-cache` | yes* | KV caches (incl. quantized/TurboQuant fused batch), prefix reuse, spec state |
//! | `models` | `pmetal-models` + `pmetal-native-models` | yes* | 36 LLM/VLM/omni architectures, dispatcher, streaming ISQ, native engines |
//! | `lora` | `pmetal-lora` | yes | LoRA/QLoRA/DoRA/rsLoRA/PiSSA/LoRA+ adaptation |
//! | `trainer` | `pmetal-trainer` | yes | Training loops (enables `data` + `distill`) |
//! | `ane` | `pmetal-metal` | yes | Apple Neural Engine integration (`pmetal-metal/ane` + `pmetal-core/ane`) |
//! | `data` | `pmetal-data` | yes* | Dataset loading, chat templates, tokenization |
//! | `distill` | `pmetal-distill` | yes* | Knowledge distillation (incl. TAID and chunked losses) |
//! | `merge` | `pmetal-merge` | yes | Model merging (19 strategies) & LoRA fusing |
//! | `vocoder` | `pmetal-vocoder` | no | BigVGAN neural vocoder & Qwen3-TTS codec |
//! | `speech` | `pmetal-speech` | no | Qwen3-TTS/ASR/ForcedAligner, Kokoro-82M, Whisper, Cohere Transcribe 2.0, Fish/Qwen3-Omni |
//! | `image` | `pmetal-image` | no | FLUX.1 T2I/img2img (`pmetal image`) & Kandinsky ImageSR 2.0 super-resolution (`pmetal upscale`) |
//! | `music` | `pmetal-music` | no | ACE-Music-V1-Flash text-to-song generation (`pmetal compose`) |
//! | `video` | `pmetal-video` | no | Wan2.2/Wan2.1 & LTX-Video generation (`pmetal video`) |
//! | `distributed` | `pmetal-distributed` | no | Distributed training, `tensor-parallel`, TB5 RDMA/JACCL, hybrid PP+TP cluster inference |
//! | `native-only` | `pmetal-runtime` + `pmetal-native-models` | no | Compiled native engines without `pmetal-cache` or `pmetal-models` |
//! | `serve` | `pmetal-serve` | no | OpenAI, Anthropic, Ollama & Audio/Media HTTP server |
//! | `mcp` | `pmetal-mcp` | no | Model Context Protocol server (`pmetal mcp`, 68 tools) |
//! | `product` | `full` + UI/server | no | Complete release build (`full`, `dashboard`, `serve`, `mcp`) |
//! | `experimental-plugins` | `cli` + `pmetal-runtime` | no | Native C-ABI plugin scaffolding (`pmetal plugin`) |
//! | `no-embed-metallib` | — | no | Skip gzip-embedding `mlx.metallib` inside `pmetal` (shared-MLX wheels) |
//! | `japanese-word-timings` | `pmetal-speech` | no | Embeds UniDic dictionary (~190 MB) for Japanese word timings |
//! | `korean-word-timings` | `pmetal-speech` | no | Embeds mecab-ko-dic (~80 MB) for Korean word timings |
//! | `full` | (all) | no | All core/ML library sub-crates (excludes `cli`, `dashboard`, `supervisor`, `serve`, `mcp`, `native-only`, `experimental-plugins`, `no-embed-metallib`, `japanese-word-timings`, `korean-word-timings`) |
//!
//! Entries marked `yes*` arrive transitively through the default feature set
//! (`cli`, `trainer`, `lora`, `merge`, `ane`). Library consumers who do not
//! want the CLI binary should set `default-features = false` and opt in to the
//! specific modules they need (or depend on individual `pmetal-*` crates).
//!
//! ## Direct SDK Usage
//!
//! Use the sub-crate APIs directly for full control:
//!
//! ```rust,no_run
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! use pmetal::hub::resolve_model_path;
//! use pmetal::data::{Tokenizer, chat_templates::Message};
//! use pmetal::models::{DynamicModel, GenerationConfig, generate_cached_async};
//!
//! let model_path = resolve_model_path("Qwen/Qwen3-0.6B", None, None).await?;
//! let tokenizer = Tokenizer::from_model_dir(&model_path)?;
//! let template = tokenizer.chat_template(&model_path, "Qwen/Qwen3-0.6B");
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

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod version;

/// Unified inference pipeline shared by CLI, GUI, and serve.
///
/// Requires features: `hub`, `data`, `models`.
#[cfg(all(feature = "hub", feature = "data", feature = "models"))]
pub mod inference_runner;

/// Bridge-native inference implementations shared by CLI and library callers.
#[cfg(any(feature = "models", feature = "native-only"))]
pub mod native_inference;

/// Multi-Mac pipeline-parallel and hybrid TP+PP stage executor wrapping `DynamicModel`.
#[cfg(all(feature = "distributed", feature = "models"))]
pub mod distributed_stage;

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

#[cfg(feature = "image")]
pub use pmetal_image as image;

#[cfg(feature = "music")]
pub use pmetal_music as music;

#[cfg(feature = "video")]
pub use pmetal_video as video;

#[cfg(feature = "serve")]
pub use pmetal_serve as serve;

#[cfg(feature = "mcp")]
pub use pmetal_mcp as mcp;

#[cfg(feature = "supervisor")]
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
