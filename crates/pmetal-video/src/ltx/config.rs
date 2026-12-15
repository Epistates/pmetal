//! Configuration and bundle detection for Lightricks LTX-Video Diffusers bundles.

use std::path::Path;

use serde::{Deserialize, Serialize};

fn default_in_channels() -> usize {
    128
}
fn default_out_channels() -> usize {
    128
}
fn default_heads() -> usize {
    32
}
fn default_head_dim() -> usize {
    64
}
fn default_layers() -> usize {
    28
}
fn default_caption_channels() -> usize {
    4096
}
fn default_cross_attention_dim() -> usize {
    2048
}
fn default_norm_eps() -> f32 {
    1e-6
}
fn default_vae_in_channels() -> usize {
    3
}
fn default_vae_latent_channels() -> usize {
    128
}
fn default_vae_channels() -> Vec<usize> {
    vec![128, 256, 512, 512]
}
fn default_vae_layers() -> Vec<usize> {
    vec![4, 3, 3, 3]
}
fn default_vae_patch() -> usize {
    4
}
fn default_spatio_temporal() -> Vec<bool> {
    vec![true, true, true, false]
}

/// Detect whether `dir` holds a Diffusers LTX-Video bundle (`LTXPipeline` / `LTXImageToVideoPipeline`).
pub fn is_ltx_video_dir(dir: &Path) -> bool {
    if let Ok(raw) = std::fs::read_to_string(dir.join("model_index.json"))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(class) = val.get("_class_name").and_then(|v| v.as_str())
        && class.to_ascii_lowercase().contains("ltx")
    {
        return true;
    }
    if let Ok(raw) = std::fs::read_to_string(dir.join("transformer").join("config.json"))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(class) = val.get("_class_name").and_then(|v| v.as_str())
        && class.to_ascii_lowercase().contains("ltxvideo")
    {
        return true;
    }
    false
}

/// Configuration for [`crate::ltx::LtxTransformer3D`], matching Diffusers `LTXVideoTransformer3DModel`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LtxTransformerConfig {
    /// Input latent channels (`128`).
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    /// Output latent channels (`128`).
    #[serde(default = "default_out_channels")]
    pub out_channels: usize,
    /// Attention heads (`32`).
    #[serde(default = "default_heads")]
    pub num_attention_heads: usize,
    /// Per-head attention width (`64`, giving `inner_dim = 2048`).
    #[serde(default = "default_head_dim")]
    pub attention_head_dim: usize,
    /// Number of transformer layers (`28`).
    #[serde(default = "default_layers")]
    pub num_layers: usize,
    /// T5-XXL caption embedding width (`4096`).
    #[serde(default = "default_caption_channels")]
    pub caption_channels: usize,
    /// Projected cross-attention inner width (`2048`).
    #[serde(default = "default_cross_attention_dim")]
    pub cross_attention_dim: usize,
    /// Norm epsilon (`1e-6`).
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
}

impl LtxTransformerConfig {
    /// Hidden width `num_attention_heads * attention_head_dim`.
    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }
}

/// Configuration for [`crate::ltx::LtxVae3D`], matching Diffusers `AutoencoderKLLTXVideo`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LtxVaeConfig {
    /// RGB channels (`3`).
    #[serde(default = "default_vae_in_channels")]
    pub in_channels: usize,
    /// RGB channels (`3`).
    #[serde(default = "default_vae_in_channels")]
    pub out_channels: usize,
    /// Latent channels (`128`).
    #[serde(default = "default_vae_latent_channels")]
    pub latent_channels: usize,
    /// Decoder/encoder block output widths (`[128, 256, 512, 512]`).
    #[serde(default = "default_vae_channels")]
    pub block_out_channels: Vec<usize>,
    /// Residual blocks per up/down stage.
    #[serde(default = "default_vae_layers")]
    pub layers_per_block: Vec<usize>,
    /// Spatiotemporal compression patch factor (`4` -> final pixel shuffle 4x4, 32x total spatial).
    #[serde(default = "default_vae_patch")]
    pub patch_size: usize,
    /// Which stages upsample spatially and temporally.
    #[serde(default = "default_spatio_temporal")]
    pub spatio_temporal_scaling: Vec<bool>,
    /// Per-channel latent normalization mean (`128`).
    #[serde(default)]
    pub latents_mean: Option<Vec<f32>>,
    /// Per-channel latent normalization std (`128`).
    #[serde(default)]
    pub latents_std: Option<Vec<f32>>,
    /// Norm epsilon (`1e-6`).
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
}

impl Default for LtxVaeConfig {
    fn default() -> Self {
        Self {
            in_channels: default_vae_in_channels(),
            out_channels: default_vae_in_channels(),
            latent_channels: default_vae_latent_channels(),
            block_out_channels: default_vae_channels(),
            layers_per_block: default_vae_layers(),
            patch_size: default_vae_patch(),
            spatio_temporal_scaling: default_spatio_temporal(),
            latents_mean: None,
            latents_std: None,
            norm_eps: default_norm_eps(),
        }
    }
}
