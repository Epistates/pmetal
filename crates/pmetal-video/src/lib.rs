#![warn(missing_docs)]

//! Native Apple Silicon video generation on MLX for the **Wan2.2** (and Wan2.1)
//! family: `Wan2.2-TI2V-5B-Diffusers`, `Wan2.2-T2V-A14B-Diffusers`, and
//! `Wan2.2-I2V-A14B-Diffusers`.
//!
//! Pipeline stages:
//! 1. **UMT5-XXL Encoder** ([`umt5`]): 24-layer bidirectional encoder with
//!    per-layer relative attention bias and quantized (`Q4`/`Q8`/`MXFP4`/`NVFP4`) loading.
//! 2. **3D Patch Diffusion Transformer** ([`transformer`]): single dense
//!    (`TI2V-5B`) or dual high/low-noise expert (`A14B` MoE via `boundary_ratio`)
//!    with 3D RoPE Metal kernels and GGUF `Q8_0` support.
//! 3. **Schedulers** ([`scheduler`]): flow-matching `UniPCMultistepScheduler`
//!    and `FlowMatchEulerDiscreteScheduler`.
//! 4. **Causal 3D VAE** ([`vae`]): both `Wan2.2-VAE` (`z_dim = 48`, `16x16x4`)
//!    and `Wan2.1-VAE` (`z_dim = 16`, `8x8x4`) with causal frame caching and
//!    optional spatial tiling.
//! 5. **Staged Pipeline & Container Export** ([`pipeline`]): sequential low-memory
//!    execution and streaming `ffmpeg` MP4 / animated GIF export.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]
pub mod config;
pub mod error;
pub mod ltx;
pub mod pipeline;
pub mod scheduler;
pub mod transformer;
pub mod umt5;
pub mod unipc_schedule;
pub mod vae;

pub use config::{
    Umt5Config, WanModelIndex, WanPipelineConfig, WanPrecision, WanRequest, WanSchedulerKind,
    WanTransformerConfig, WanVaeConfig, WanVariant, detect_wan_variant,
};
pub use error::{Result, VideoError};
pub use ltx::{
    LtxTransformer3D, LtxTransformerConfig, LtxVae3D, LtxVaeConfig, LtxVideoPipeline,
    is_ltx_video_dir,
};
pub use pipeline::{VideoEvent, VideoReport, VideoStage, WanVideoPipeline};
pub use scheduler::{UniPCMultistepConfig, UniPCMultistepScheduler, WanScheduler};
pub use transformer::WanTransformer3D;
pub use umt5::Umt5Encoder;
pub use vae::AutoencoderKLWan;

/// Compiles `README.md` code examples as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
