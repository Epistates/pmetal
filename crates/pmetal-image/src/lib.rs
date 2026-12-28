//! Image super-resolution and latent diffusion pipelines on Apple Silicon via MLX.
//!
//! Currently implements:
//! - [`AutoencoderKl`]: FLUX / Diffusers 2D variational autoencoder in native NHWC layout
//!   with custom NHWC GroupNorm+SiLU Metal kernel and tiled encode/decode.
//! - [`KandinskyImageSrTransformer`]: Kandinsky ImageSR 2.0 3D DiT (`Kandinsky-ImageSR-2.0`,
//!   `Kandinsky-ImageSR-2.0-Diffusers`, GGUF, FP8, and pre-quantized MLX bundles) with LoRA
//!   merging, fused QKV, fused 3D RoPE Metal kernel, and compiled GELU-erf / AdaLN ops.
//! - [`KandinskyImageSrPipeline`]: tiled `×1` / `×2` / `×4` super-resolution with CPU/GPU
//!   `async_eval` overlap, rolling band accumulation, RGBA alpha, 16-bit depth, ICC profiles,
//!   and AdaIN/Wavelet color correction, plus animated GIF and streaming `ffmpeg` video
//!   upscaling ([`KandinskyImageSrPipeline::upscale_gif_file`],
//!   [`KandinskyImageSrPipeline::upscale_video_file`], [`probe_video`]).
//! - [`FluxTransformer2D`], [`FluxPipeline`], [`FlowMatchEulerDiscreteScheduler`]: FLUX.1
//!   latent diffusion primitives.

#![warn(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
pub mod common;
pub mod error;
pub mod flow_schedule;
pub mod flux_dit;
pub mod flux_pipeline;
pub mod gguf;
pub mod kandinsky_dit;
pub mod kernels;
pub mod lora;
pub mod pipeline;
pub mod postprocess;
pub mod scheduler;
pub mod text_encoders;
pub mod tiling;
mod tiling_math;
pub mod vae;
pub mod video;
pub mod weights;

pub use common::{
    deterministic_gaussian_noise, layer_norm, rms_norm, rms_norm_unit, sinusoidal_timestep,
};
pub use error::{ImageError, Result};
pub use flux_dit::{FluxStepCache, FluxTransformer2D, FluxTransformerConfig};
pub use flux_pipeline::{
    FluxGenerationOptions, FluxPipeline, FluxStepProgress, pack_latents_2x2, unpack_latents_2x2,
};
pub use kandinsky_dit::{
    KandinskyImageSrTransformer, KandinskySrTransformerConfig, QuantizationMode,
};
pub use lora::{DiffusionLora, LoraSpec};
pub use pipeline::{
    CREATIVITY_TIMESTEPS_X1, CREATIVITY_TIMESTEPS_X2, CREATIVITY_TIMESTEPS_X4,
    KandinskyImageSrPipeline, LEGACY_X1_CREATIVITY_TIMESTEPS, PipelineConfig, StageProfile,
    TileProgress, UpscaleOptions, UpscaleReport, choose_factor_for_target,
};
pub use postprocess::{BitDepth, ColorFix};
pub use scheduler::{
    FlowMatchEulerDiscreteConfig, FlowMatchEulerDiscreteScheduler, calculate_dynamic_shift,
};
pub use text_encoders::{
    ClipTextConfig, ClipTextModel, T5Config, T5EncoderModel, clean_t5_prompt,
    compute_t5_relative_position_buckets,
};
pub use vae::{AutoencoderKl, AutoencoderKlConfig};
pub use video::{
    FrameProgress, VideoPipeEncoder, VideoProbe, VideoUpscaleOptions, VideoUpscaleReport,
    is_gif_path, is_video_path, probe_video,
};
pub use weights::{SavedQuantConfig, resolve_bundle_dir_and_gguf};

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
