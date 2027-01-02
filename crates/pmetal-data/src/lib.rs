//! Dataset handling and preprocessing for PMetal.
//!
//! This crate provides:
//! - Dataset loading from JSONL, JSON, Parquet, Arrow and CSV, in chat,
//!   instruction, prompt/completion and text layouts ([`rows`], [`dataset`]),
//!   plus raw document ingestion ([`doc_ingest`])
//! - DataLoader for creating training batches, sharded and resumable
//!   ([`dataloader`])
//! - Sequence packing ([`packing`]) and calibration chunking ([`calibration`])
//! - Tokenizer integration, including tokenizers rebuilt from GGUF metadata
//!   ([`tokenizer`], [`gguf_tokenizer`])
//! - Chat template system with response masking, backed by each model's own
//!   Jinja template ([`chat_templates`], [`jinja_chat`]), plus stream formatting
//!   and sampling presets ([`stream_format`], [`infer_stream`], [`inference_config`])
//! - Streaming pretraining shards ([`streaming`])
//! - Image and video preprocessing for vision-language models
//!   ([`image_processing`], [`qwen_vl_processing`], [`pillow_resample`])

#![warn(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
mod bpe_files;
#[cfg(feature = "datasets")]
pub mod calibration;
pub mod chat_templates;
pub mod cpu_grid;
#[cfg(all(feature = "runtime", feature = "datasets"))]
pub mod dataloader;
#[cfg(feature = "datasets")]
pub mod dataset;
#[cfg(feature = "datasets")]
pub mod doc_ingest;
pub mod gguf_tokenizer;
#[cfg(feature = "runtime")]
pub mod glimmer_image;
#[cfg(feature = "runtime")]
pub mod image_processing;
pub mod infer_stream;
pub mod inference_config;
pub mod jinja_chat;
#[cfg(feature = "runtime")]
pub mod minicpm_image;
pub mod pack_plan;
#[cfg(all(feature = "runtime", feature = "datasets"))]
pub mod packing;
mod pillow_kernel;
pub mod pillow_resample;
#[cfg(feature = "runtime")]
pub mod qwen_vl_processing;
mod reasoning_state;
#[cfg(feature = "datasets")]
pub mod rows;
mod shuffle;
pub mod simd_scan;
pub mod stream_format;
#[cfg(feature = "datasets")]
pub mod streaming;
pub mod tokenizer;

#[cfg(all(feature = "runtime", feature = "datasets"))]
pub use dataloader::*;
#[cfg(feature = "datasets")]
pub use dataset::*;
#[cfg(feature = "runtime")]
pub use image_processing::*;
pub use pack_plan::{
    OverlongPolicy, PackPlan, PackPlanAlgorithm, PackPlanError, PackedBin, cu_seqlens, plan_bins,
    plan_bins_with_policy,
};
#[cfg(all(feature = "runtime", feature = "datasets"))]
pub use packing::*;
#[cfg(not(all(feature = "runtime", feature = "datasets")))]
pub use shuffle::shuffled_indices;
pub use tokenizer::*;

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
