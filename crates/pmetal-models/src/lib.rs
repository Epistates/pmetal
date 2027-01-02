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
//! - Gemma (1, 2, 3, 4), DiffusionGemma
//! - Phi (3, 4)
//! - Cohere (Command R)
//! - Granite (3.x dense and MoE, 4.0 and 4.0-H Mamba+Attention hybrids, 4.1, 4.2)
//! - NemotronH (Mamba+Attention hybrid)
//! - GPT-OSS
//! - Encoders (BERT, RoBERTa, XLM-RoBERTa, CamemBERT, DistilBERT, ModernBERT, for embeddings)
//!
//! Checkpoints load through [`loader`], which fails unless the checkpoint and the
//! model account for each other.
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

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

#[cfg(feature = "ane")]
mod ane_worker;
pub mod architectures;
pub mod awq;
mod cache_budget;
pub mod cache_policy;
pub mod cache_route;
pub mod calibration;
pub(crate) mod checkpointing;
pub mod common;
pub mod ddtree;
pub mod decision;
pub mod decoder_layer;
mod dense_stream;
pub mod dflash_decoder;
pub mod dflash_drafter;
pub mod dflash_drafts;
pub mod dflash_native_target;
pub mod direct_metal_engine;
pub mod dispatcher;
pub mod exlr8;
pub mod expert_io;
pub mod expert_layout;
pub mod expert_markov;
pub mod expert_offload;
pub mod expert_policy_expected;
pub mod expert_prefetch;
pub mod fp8_utils;
pub mod gemma4_mtp;
pub mod generation;
pub mod gguf_expert_stream;
pub mod gguf_key_map;
pub mod gguf_metal_linear;
pub mod isq;
pub mod layer_stream;
pub mod load_policy;
pub mod loader;
pub mod looped_depth;
pub mod memory_budget;
pub mod metal4_dispatch;
pub mod model_thread;
pub mod moe_routing;
pub mod mtp;
pub mod offload_plan;
/// Compiled fast-path native inference engines (Qwen3, Gemma 4, DeepSeek,
/// GPT-OSS, Llama 4) exposed alongside `architectures` / `DynamicModel` so
/// `pmetal-models` serves as the single canonical model-layer entry point.
pub mod native {
    pub use pmetal_native_models::{
        checkpoint, deepseek, gemma4, generate, gpt_oss, llama4, qwen3,
    };
    pub use pmetal_runtime::{
        native_common as common, native_loader as loader, native_moe as moe,
        native_weight as weight,
    };
}
pub mod ollama;
pub mod pack_experts;
pub mod pld;
pub mod pld_index;
pub mod pooling;
pub mod projection;
pub mod qwen3_next_mtp_engine;
/// Backwards-compatible module alias for [`qwen3_next_mtp_engine`].
pub use qwen3_next_mtp_engine as qwen3_next_mtp;
pub mod repack_cache;
pub mod resolve;
pub mod rl_generation;
pub mod speculative;
pub mod speculative_gate;
pub mod speculator;
pub mod thinking_budget;
pub mod traits;
pub mod weight_format;

// Re-exports for convenience
pub use common::MoeOffloadable;
pub use dispatcher::{DynamicModel, ModelArchitecture};
pub use expert_prefetch::{
    AdaptiveCacheStats, AdaptiveExpertCacheController, AsyncExpertPrefetcher, ExpertCacheSetting,
    ExpertPrefetchMode, MarkovExpertPredictor, PrefetchedExpertSlab, resolve_expert_prefetch,
};
pub use gemma4_mtp::*;
pub use generation::*;
pub use gguf_expert_stream::{
    ExpertStorageLayout, GgufExpertLayerIndex, GgufExpertStreamSource, GgufExpertTensorSpan,
    gguf_file_has_streamable_experts,
};
pub use isq::{
    DynamicQuantPolicy, IsqMode, IsqReport, LayerSensitivity, StreamingIsqQuantizer, apply_isq,
    apply_isq_with_awq, apply_isq_with_imatrix, estimate_model_weight_bytes, resolve_auto_isq,
};
pub use layer_stream::{
    LayerManifest, LayerResidencyPlan, LayerStreamStats, PrefetchedLayer, SafetensorsLayerStreamer,
    StreamedLayerWeights, TensorSliceSpec,
};
pub use load_policy::{ModelLoadPolicy, ModelPlacement};
pub use loader::*;
pub use looped_depth::{LoopedDepthBridge, LoopedDepthConfig, LoopedDepthRuntime};
pub use memory_budget::MemoryBudget;
pub use offload_plan::{AdaptiveOffloadPlan, HardwareProfile, plan_moe_offload};
pub use pld::{PldConfig, PromptLookupDrafter, generate_pld_streaming_with};
pub use qwen3_next_mtp_engine::*;
pub use resolve::UnsupportedModel;
pub use rl_generation::{
    BatchedGenerationOutput, BatchedRlConfig, BatchedRlGenerator, generate_rl_completions,
};
pub use speculative::{
    AdaptiveDraftBudget, SpeculativeDecodeMetrics, SpeculativeDraws, correction_log_probs,
    token_probability_from_log_probs,
};
pub use thinking_budget::ThinkingBudget;
pub use traits::{CausalLMModel, ModelConfig};
pub use weight_format::{
    GgufLoadedWeights, GgufModelConfig, GgufPackedTensor, GgufQuantKind, WeightFormat,
    WeightFormatError, WeightLoader,
};

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
