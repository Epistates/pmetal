//! LLM model architectures for PMetal.
//!
//! This crate provides implementations of popular LLM architectures:
//!
//! ## Causal LM (dispatched via [`DynamicModel`])
//!
//! - Llama (2, 3, 3.1, 3.2, 3.3), Llama 4, Llama 3.2 Vision (Mllama)
//! - Qwen (2, 2.5, 3, 3-MoE, 3.5 / 3.6 / 3.8 hybrids, Qwen4-Exp)
//! - DeepSeek (V2, V3)
//! - Mistral
//! - Gemma (2, 3, 4), DiffusionGemma
//! - Phi (3, 4)
//! - Cohere (Command R)
//! - Granite (3.x dense and MoE, 4.0 and 4.0-H Mamba+Attention hybrids, 4.1, 4.2)
//! - NemotronH (Mamba+Attention hybrid)
//! - GPT-OSS
//! - BERT (encoder, for embeddings)
//!
//! Checkpoints load through [`loader`], which fails unless the checkpoint and the
//! model account for each other.
//!
//! ## Diffusion
//!
//! - Flux (1-dev, 1-schnell) via [`pipelines::FluxPipeline`], with the CLIP and
//!   T5 text encoders and the VAE it loads
//!
//! ## Beyond the architectures
//!
//! - Generation ([`generation`]): greedy and sampled decoding, cached and
//!   pipelined
//! - Speculative decoding: DFlash drafters ([`dflash_drafts`]), tree
//!   verification ([`ddtree`]) and multi-token-prediction heads ([`mtp`]),
//!   sharing one rejection-sampling correction ([`speculative`])
//! - Decision models ([`decision`]), SSD-offloaded experts ([`expert_offload`]),
//!   and [`model_thread`], a thread that owns a model and its arrays
//!
//! # Architecture Support
//!
//! CausalLM architectures implement the [`CausalLMModel`] trait, enabling:
//! - Unified inference interface
//! - Dynamic model dispatch via [`DynamicModel`]
//! - Generic training pipelines
//!
//! [`CausalLMModel`]: traits::CausalLMModel
//! [`DynamicModel`]: dispatcher::DynamicModel

#[cfg(feature = "ane")]
mod ane_worker;
pub mod architectures;
pub mod cache_policy;
pub mod calibration;
pub(crate) mod checkpointing;
pub mod common;
pub mod ddtree;
pub mod decision;
pub mod decoder_layer;
pub mod dflash_decoder;
pub mod dflash_drafter;
pub mod dflash_drafts;
pub mod dflash_native_target;
pub mod dispatcher;
pub mod expert_io;
pub mod expert_layout;
pub mod expert_offload;
pub mod fp8_utils;
pub mod gemma4_mtp;
pub mod generation;
pub mod layer_stream;
pub mod loader;
pub mod model_thread;
pub mod moe_routing;
pub mod mtp;
/// Compiled fast-path native inference engines (Qwen3, Gemma 4, DeepSeek,
/// GPT-OSS, Llama 4) exposed alongside `architectures` / `DynamicModel` so
/// `pmetal-models` serves as the single canonical model-layer entry point.
pub mod native {
    pub use pmetal_runtime::native::*;
}
pub mod ollama;
pub mod pipelines;
pub mod pooling;
pub mod qwen3_next_mtp;
pub mod resolve;
pub mod rl_generation;
pub mod sampling;
pub mod shard;
pub mod speculative;
pub mod speculator;
pub mod traits;
pub mod weight_format;

// Re-exports for convenience
pub use dispatcher::{DynamicModel, ModelArchitecture};
pub use gemma4_mtp::*;
pub use generation::*;
pub use layer_stream::{
    LayerManifest, LayerResidencyPlan, LayerStreamStats, PrefetchedLayer, SafetensorsLayerStreamer,
    StreamedLayerWeights, TensorSliceSpec,
};
pub use loader::*;
pub use qwen3_next_mtp::*;
pub use resolve::UnsupportedModel;
pub use rl_generation::{
    BatchedGenerationOutput, BatchedRlConfig, BatchedRlGenerator, generate_rl_completions,
};
pub use speculative::{
    SpeculativeDecodeMetrics, SpeculativeDraws, correction_log_probs,
    token_probability_from_log_probs,
};
pub use traits::{CausalLMModel, ModelConfig};
pub use weight_format::{GgufModelConfig, WeightFormat, WeightFormatError, WeightLoader};

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
