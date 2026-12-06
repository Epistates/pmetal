//! Image super-resolution and latent diffusion pipelines on Apple Silicon via MLX.
//!
//! Currently implements:
//! - [`AutoencoderKl`]: FLUX / Diffusers 2D variational autoencoder in native NHWC layout.
//! - [`KandinskyImageSrTransformer`]: Kandinsky ImageSR 2.0 3D DiT (`Kandinsky-ImageSR-2.0` and
//!   `Kandinsky-ImageSR-2.0-Diffusers`).
//! - [`KandinskyImageSrPipeline`]: tiled `×1` / `×2` / `×4` super-resolution with boundary-aware
//!   Hanning blending and optional Q8/Q4 transformer quantization.

#![warn(missing_docs)]

pub mod error;
pub mod kandinsky_dit;
pub mod pipeline;
pub mod tiling;
pub mod vae;
mod weights;

pub use error::{ImageError, Result};
pub use kandinsky_dit::{
    KandinskyImageSrTransformer, KandinskySrTransformerConfig, QuantizationMode,
};
pub use pipeline::{
    CREATIVITY_TIMESTEPS_X1, CREATIVITY_TIMESTEPS_X2, CREATIVITY_TIMESTEPS_X4,
    KandinskyImageSrPipeline, LEGACY_X1_CREATIVITY_TIMESTEPS, PipelineConfig, TileProgress,
    UpscaleOptions, UpscaleReport,
};
pub use vae::{AutoencoderKl, AutoencoderKlConfig};
