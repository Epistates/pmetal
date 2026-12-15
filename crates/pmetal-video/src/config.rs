//! Configuration, bundle metadata, and request types for Wan2.1/Wan2.2 pipelines.

use std::path::{Path, PathBuf};

use pmetal_image::QuantizationMode;
use serde::{Deserialize, Serialize};

use crate::error::{Result, VideoError};

fn default_num_layers_t5() -> usize {
    24
}
fn default_num_heads_t5() -> usize {
    64
}
fn default_d_model_t5() -> usize {
    4096
}
fn default_d_kv_t5() -> usize {
    64
}
fn default_d_ff_t5() -> usize {
    10240
}
fn default_vocab_size_t5() -> usize {
    256_384
}
fn default_rel_buckets_t5() -> usize {
    32
}
fn default_rel_max_dist_t5() -> usize {
    128
}
fn default_eps() -> f32 {
    1e-6
}
fn default_dense_act_t5() -> String {
    "gelu_new".to_string()
}

/// Configuration for [`crate::Umt5Encoder`], matching `text_encoder/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Umt5Config {
    /// Vocabulary size (`256384`).
    #[serde(default = "default_vocab_size_t5")]
    pub vocab_size: usize,
    /// Model hidden width (`4096`).
    #[serde(default = "default_d_model_t5")]
    pub d_model: usize,
    /// Per-head key/value projection dimension (`64`).
    #[serde(default = "default_d_kv_t5")]
    pub d_kv: usize,
    /// Feed-forward intermediate width (`10240`).
    #[serde(default = "default_d_ff_t5")]
    pub d_ff: usize,
    /// Number of encoder layers (`24`).
    #[serde(default = "default_num_layers_t5")]
    pub num_layers: usize,
    /// Number of attention heads (`64`).
    #[serde(default = "default_num_heads_t5")]
    pub num_heads: usize,
    /// Relative attention bucket count (`32`).
    #[serde(default = "default_rel_buckets_t5")]
    pub relative_attention_num_buckets: usize,
    /// Maximum distance in relative attention bucketing (`128`).
    #[serde(default = "default_rel_max_dist_t5")]
    pub relative_attention_max_distance: usize,
    /// RMS layer norm epsilon (`1e-6`).
    #[serde(default = "default_eps")]
    pub layer_norm_epsilon: f32,
    /// Dense FFN activation (`"gelu_new"`).
    #[serde(default = "default_dense_act_t5")]
    pub dense_act_fn: String,
    /// Whether `DenseReluDense` is gated (`wi_0` + `wi_1`).
    #[serde(default = "default_true")]
    pub is_gated_act: bool,
    /// Padding token ID (`0`).
    #[serde(default)]
    pub pad_token_id: u32,
    /// End-of-sequence token ID (`1`).
    #[serde(default = "default_eos_id")]
    pub eos_token_id: u32,
}

fn default_true() -> bool {
    true
}
fn default_eos_id() -> u32 {
    1
}

impl Default for Umt5Config {
    fn default() -> Self {
        Self {
            vocab_size: default_vocab_size_t5(),
            d_model: default_d_model_t5(),
            d_kv: default_d_kv_t5(),
            d_ff: default_d_ff_t5(),
            num_layers: default_num_layers_t5(),
            num_heads: default_num_heads_t5(),
            relative_attention_num_buckets: default_rel_buckets_t5(),
            relative_attention_max_distance: default_rel_max_dist_t5(),
            layer_norm_epsilon: default_eps(),
            dense_act_fn: default_dense_act_t5(),
            is_gated_act: true,
            pad_token_id: 0,
            eos_token_id: 1,
        }
    }
}

fn default_vae_base_dim() -> usize {
    96
}
fn default_vae_z_dim() -> usize {
    16
}
fn default_vae_dim_mult() -> Vec<usize> {
    vec![1, 2, 4, 4]
}
fn default_vae_num_res_blocks() -> usize {
    2
}
fn default_vae_temporal_down() -> Vec<bool> {
    vec![false, true, true]
}
fn default_vae_in_channels() -> usize {
    3
}
fn default_vae_out_channels() -> usize {
    3
}
fn default_vae_scale_spatial() -> usize {
    8
}
fn default_vae_scale_temporal() -> usize {
    4
}

/// Configuration for [`crate::AutoencoderKLWan`], matching `vae/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WanVaeConfig {
    /// Base channel width (`160` for Wan2.2-VAE, `96` for Wan2.1-VAE).
    #[serde(default = "default_vae_base_dim")]
    pub base_dim: usize,
    /// Optional decoder base channel width (`256` for Wan2.2-VAE, `None` -> `base_dim`).
    #[serde(default)]
    pub decoder_base_dim: Option<usize>,
    /// Latent channel count (`48` for Wan2.2-VAE, `16` for Wan2.1-VAE).
    #[serde(default = "default_vae_z_dim")]
    pub z_dim: usize,
    /// Channel multipliers per encoder/decoder stage (`[1, 2, 4, 4]`).
    #[serde(default = "default_vae_dim_mult")]
    pub dim_mult: Vec<usize>,
    /// Number of residual blocks per encoder stage (`2`).
    #[serde(default = "default_vae_num_res_blocks")]
    pub num_res_blocks: usize,
    /// Temporal downsampling schedule per stage (`[false, true, true]`).
    #[serde(default = "default_vae_temporal_down")]
    pub temperal_downsample: Vec<bool>,
    /// Whether Wan2.2 residual down/up blocks (`AvgDown3D` / `DupUp3D`) are enabled.
    #[serde(default)]
    pub is_residual: bool,
    /// Encoder input channels (`12` when `patch_size = 2`, `3` otherwise).
    #[serde(default = "default_vae_in_channels")]
    pub in_channels: usize,
    /// Decoder output channels (`12` when `patch_size = 2`, `3` otherwise).
    #[serde(default = "default_vae_out_channels")]
    pub out_channels: usize,
    /// Optional spatial pixel-unshuffle/shuffle patch size (`Some(2)` for Wan2.2-VAE).
    #[serde(default)]
    pub patch_size: Option<usize>,
    /// Total spatial downsampling factor (`16` for Wan2.2-VAE, `8` for Wan2.1-VAE).
    #[serde(default = "default_vae_scale_spatial")]
    pub scale_factor_spatial: usize,
    /// Total temporal downsampling factor (`4`).
    #[serde(default = "default_vae_scale_temporal")]
    pub scale_factor_temporal: usize,
    /// Per-channel latent mean vector of length `z_dim`.
    #[serde(default)]
    pub latents_mean: Vec<f32>,
    /// Per-channel inverse-std/std normalization vector of length `z_dim`.
    #[serde(default)]
    pub latents_std: Vec<f32>,
}

impl WanVaeConfig {
    /// Effective decoder base channel width.
    pub fn effective_decoder_base_dim(&self) -> usize {
        self.decoder_base_dim.unwrap_or(self.base_dim)
    }

    /// Spatial compression factor exposed before patchify/unpatchify.
    pub fn latent_spatial_stride(&self) -> usize {
        self.scale_factor_spatial.max(1)
    }

    /// Temporal compression factor (`4`).
    pub fn latent_temporal_stride(&self) -> usize {
        self.scale_factor_temporal.max(1)
    }

    /// Validate that channel counts and stats match `z_dim`.
    pub fn validate(&self) -> Result<()> {
        if self.dim_mult.is_empty() {
            return Err(VideoError::InvalidConfig(
                "WanVaeConfig dim_mult cannot be empty".into(),
            ));
        }
        if !self.latents_mean.is_empty() && self.latents_mean.len() != self.z_dim {
            return Err(VideoError::InvalidConfig(format!(
                "latents_mean length {} does not match z_dim {}",
                self.latents_mean.len(),
                self.z_dim
            )));
        }
        if !self.latents_std.is_empty() && self.latents_std.len() != self.z_dim {
            return Err(VideoError::InvalidConfig(format!(
                "latents_std length {} does not match z_dim {}",
                self.latents_std.len(),
                self.z_dim
            )));
        }
        Ok(())
    }
}

fn default_dit_heads() -> usize {
    24
}
fn default_dit_head_dim() -> usize {
    128
}
fn default_dit_in_channels() -> usize {
    48
}
fn default_dit_out_channels() -> usize {
    48
}
fn default_dit_text_dim() -> usize {
    4096
}
fn default_dit_freq_dim() -> usize {
    256
}
fn default_dit_ffn_dim() -> usize {
    14336
}
fn default_dit_layers() -> usize {
    30
}
fn default_dit_patch_size() -> [usize; 3] {
    [1, 2, 2]
}
fn default_rope_max_seq() -> usize {
    1024
}

/// Configuration for [`crate::WanTransformer3D`], matching `transformer/config.json`
/// (and raw `config.json` aliases).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WanTransformerConfig {
    /// Attention head count (`24` for TI2V-5B, `40` for A14B).
    #[serde(default = "default_dit_heads", alias = "num_heads")]
    pub num_attention_heads: usize,
    /// Per-head dimension (`128`).
    #[serde(default = "default_dit_head_dim")]
    pub attention_head_dim: usize,
    /// Input latent channels (`48` TI2V-5B, `16` T2V-A14B, `36` I2V-A14B).
    #[serde(default = "default_dit_in_channels", alias = "in_dim")]
    pub in_channels: usize,
    /// Output velocity/sample channels (`48` TI2V-5B, `16` A14B).
    #[serde(default = "default_dit_out_channels", alias = "out_dim")]
    pub out_channels: usize,
    /// Text encoder hidden width (`4096`).
    #[serde(default = "default_dit_text_dim")]
    pub text_dim: usize,
    /// Sinusoidal timestep projection dimension (`256`).
    #[serde(default = "default_dit_freq_dim")]
    pub freq_dim: usize,
    /// Feed-forward intermediate width (`14336` for 5B, `13824` for 14B).
    #[serde(default = "default_dit_ffn_dim")]
    pub ffn_dim: usize,
    /// Number of transformer blocks (`30` for 5B, `40` for 14B).
    #[serde(default = "default_dit_layers")]
    pub num_layers: usize,
    /// 3D patchify kernel/stride (`[1, 2, 2]`).
    #[serde(default = "default_dit_patch_size")]
    pub patch_size: [usize; 3],
    /// Whether block `norm2` has affine scale/bias (`true`).
    #[serde(default = "default_true")]
    pub cross_attn_norm: bool,
    /// RMS/LayerNorm epsilon (`1e-6`).
    #[serde(default = "default_eps")]
    pub eps: f32,
    /// Maximum per-axis sequence length precomputed for 3D RoPE (`1024`).
    #[serde(default = "default_rope_max_seq")]
    pub rope_max_seq_len: usize,
    /// Optional raw `dim` override (when `attention_head_dim` is omitted in raw configs).
    #[serde(default)]
    pub dim: Option<usize>,
    /// Optional added KV projection dim for CLIP-image cross-attention (Wan2.1 I2V).
    #[serde(default)]
    pub added_kv_proj_dim: Option<usize>,
    /// Optional CLIP image feature width (Wan2.1 I2V; `None` in Wan2.2).
    #[serde(default)]
    pub image_dim: Option<usize>,
    /// Optional saved MLX quantization config.
    #[serde(default)]
    pub pmetal_quantization: Option<pmetal_image::SavedQuantConfig>,
}

impl WanTransformerConfig {
    /// Model width (`num_attention_heads * attention_head_dim`, e.g. `3072` or `5120`).
    pub fn inner_dim(&self) -> usize {
        self.dim
            .unwrap_or(self.num_attention_heads * self.effective_head_dim())
    }

    /// Head dimension (`dim / num_attention_heads` when raw `dim` is supplied).
    pub fn effective_head_dim(&self) -> usize {
        if let Some(dim) = self.dim
            && self.num_attention_heads > 0
        {
            dim / self.num_attention_heads
        } else {
            self.attention_head_dim
        }
    }
}

/// Metadata parsed from Diffusers `model_index.json`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct WanModelIndex {
    /// Diffusers pipeline class (`WanPipeline` or `WanImageToVideoPipeline`).
    #[serde(default)]
    pub _class_name: Option<String>,
    /// Denoising boundary ratio splitting high-noise `transformer` (`t >= boundary`)
    /// and low-noise `transformer_2` (`t < boundary`).
    #[serde(default)]
    pub boundary_ratio: Option<f32>,
    /// Whether per-token frame-0 timestep expansion is used (`true` for `Wan2.2-TI2V-5B`).
    #[serde(default)]
    pub expand_timesteps: bool,
    /// Optional `transformer_2` component entry (`[null, null]` when dense single-expert).
    #[serde(default)]
    pub transformer_2: Option<Vec<Option<String>>>,
}

impl WanModelIndex {
    /// Whether this bundle uses a second low-noise expert (`transformer_2/`).
    pub fn has_second_expert(&self) -> bool {
        self.transformer_2
            .as_ref()
            .is_some_and(|v| v.first().and_then(|s| s.as_ref()).is_some())
    }
}

/// Detected Wan model family variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WanVariant {
    /// Dense 5B Text/Image-to-Video (`Wan2.2-TI2V-5B`, 48-ch Wan2.2-VAE, `expand_timesteps`).
    Ti2v5b,
    /// Dual-expert 14B MoE Text-to-Video (`Wan2.2-T2V-A14B`, 16-ch Wan2.1-VAE).
    T2vA14b,
    /// Dual-expert 14B MoE Image-to-Video (`Wan2.2-I2V-A14B`, 36->16-ch Wan2.1-VAE).
    I2vA14b,
    /// Single-expert Wan2.1 Text-to-Video (`1.3B` or `14B`, 16-ch Wan2.1-VAE).
    Wan21T2v,
    /// Single-expert Wan2.1 Image-to-Video (`36->16-ch`, 16-ch Wan2.1-VAE).
    Wan21I2v,
    /// Lightricks LTX-Video 2B/13B Rectified-Flow 3D DiT (`T5-XXL` + 3D Causal VideoVAE).
    LtxVideo,
}

impl WanVariant {
    /// Canonical variant name for logs and HTTP metadata.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ti2v5b => "wan2.2-ti2v-5b",
            Self::T2vA14b => "wan2.2-t2v-a14b",
            Self::I2vA14b => "wan2.2-i2v-a14b",
            Self::Wan21T2v => "wan2.1-t2v",
            Self::Wan21I2v => "wan2.1-i2v",
            Self::LtxVideo => "ltx-video",
        }
    }
}

/// Weight precision / on-load quantization for Wan components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WanPrecision {
    /// Keep native BF16 weights (`None`).
    Bf16,
    /// Quantize transformer + UMT5 linear projections to MLX 8-bit (`group_size=64`).
    Q8,
    /// Quantize transformer + UMT5 linear projections to MLX 4-bit (`group_size=64`).
    #[default]
    Q4,
    /// OCP MXFP4 4-bit quantization (`group_size=32`).
    Mxfp4,
    /// NVIDIA NVFP4 4-bit quantization (`group_size=16`).
    Nvfp4,
}

impl WanPrecision {
    /// Map to [`QuantizationMode`].
    pub fn to_quant_mode(self) -> QuantizationMode {
        match self {
            Self::Bf16 => QuantizationMode::None,
            Self::Q8 => QuantizationMode::Q8,
            Self::Q4 => QuantizationMode::Q4,
            Self::Mxfp4 => QuantizationMode::Mxfp4,
            Self::Nvfp4 => QuantizationMode::Nvfp4,
        }
    }

    /// Parse CLI / API precision labels (`bf16`, `q8`/`8bit`, `q4`/`4bit`, `mxfp4`, `nvfp4`).
    pub fn from_label(label: &str) -> Result<Self> {
        match label.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" | "none" | "fp16" | "f16" => Ok(Self::Bf16),
            "q8" | "8bit" | "int8" => Ok(Self::Q8),
            "q4" | "4bit" | "int4" => Ok(Self::Q4),
            "mxfp4" => Ok(Self::Mxfp4),
            "nvfp4" => Ok(Self::Nvfp4),
            other => Err(VideoError::InvalidInput(format!(
                "unsupported precision '{other}' (expected bf16, q8, q4, mxfp4, or nvfp4)"
            ))),
        }
    }
}

/// Scheduler selection for denoising.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WanSchedulerKind {
    /// Infer from `scheduler/scheduler_config.json` (defaults to UniPC).
    #[default]
    Auto,
    /// Flow-matching UniPC multistep predictor-corrector (`UniPCMultistepScheduler`).
    UniPc,
    /// Rectified-flow Euler discrete sampler (`FlowMatchEulerDiscreteScheduler`).
    Euler,
}

/// Pipeline initialization settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WanPipelineConfig {
    /// Weight precision / on-load quantization for DiT + UMT5 (`Q4` default for Mac memory fit).
    pub precision: WanPrecision,
    /// Stage UMT5 -> Transformer (`-> Transformer 2`) -> VAE sequentially and drop each
    /// component's weights after use to minimize peak unified memory footprint.
    pub staged: bool,
    /// Scheduler selection (`Auto` honors `scheduler/scheduler_config.json`).
    pub scheduler: WanSchedulerKind,
    /// Optional explicit flow-shift override (`3.0` / `5.0`).
    pub flow_shift: Option<f32>,
    /// Enable spatial tiled VAE decode for larger resolutions.
    pub vae_tiling: bool,
}

impl Default for WanPipelineConfig {
    fn default() -> Self {
        Self {
            precision: WanPrecision::Q4,
            staged: true,
            scheduler: WanSchedulerKind::Auto,
            flow_shift: None,
            vae_tiling: false,
        }
    }
}

/// Per-request video generation parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WanRequest {
    /// Positive text prompt describing scene, subject, motion, and style.
    pub prompt: String,
    /// Negative text prompt for classifier-free guidance (used when `guidance_scale > 1.0`).
    pub negative_prompt: String,
    /// Optional first-frame conditioning image path (for `TI2V-5B` and `I2V-A14B`).
    pub image_path: Option<PathBuf>,
    /// Optional last-frame conditioning image path (`I2V-A14B` / `Wan2.1` interpolation).
    pub last_image_path: Option<PathBuf>,
    /// Destination video/GIF output file path (`.mp4`, `.mov`, `.mkv`, `.webm`, `.gif`).
    pub output_path: PathBuf,
    /// Output width in pixels (must be divisible by `vae_scale_spatial * patch_w`, typically `32` for TI2V-5B or `16` for A14B).
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Output frame count (snapped/validated for `4k + 1`, e.g., `17`, `49`, `81`, `121`).
    pub num_frames: usize,
    /// Output frames per second (`24.0` for TI2V-5B, `16.0` for A14B).
    pub fps: f32,
    /// Number of denoising steps (`50` default, or `4..=20` for distilled/fast previews).
    pub num_inference_steps: usize,
    /// Classifier-free guidance scale for single-expert / high-noise stage (`5.0`).
    pub guidance_scale: f32,
    /// Optional low-noise guidance scale for dual-expert A14B (`3.0` default when `None` -> `guidance_scale`).
    pub guidance_scale_2: Option<f32>,
    /// Maximum UMT5 token sequence length (`512` max in Wan2.2).
    pub max_sequence_length: usize,
    /// Deterministic RNG seed for initial Gaussian latent noise.
    pub seed: u64,
    /// Video codec passed to `ffmpeg` (`libx264`, `h264_videotoolbox`, etc.).
    pub video_codec: String,
    /// Video CRF quality (`0..=51`, default `18`).
    pub video_crf: u8,
}

impl WanRequest {
    /// Construct a default 720x480 text-to-video request writing `./video.mp4`.
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走".to_string(),
            image_path: None,
            last_image_path: None,
            output_path: PathBuf::from("./video.mp4"),
            width: 832,
            height: 480,
            num_frames: 49,
            fps: 24.0,
            num_inference_steps: 30,
            guidance_scale: 5.0,
            guidance_scale_2: None,
            max_sequence_length: 512,
            seed: 42,
            video_codec: "libx264".to_string(),
            video_crf: 18,
        }
    }
}

/// Detect the Wan variant from a loaded Diffusers bundle directory.
pub fn detect_wan_variant(
    index: &WanModelIndex,
    dit: &WanTransformerConfig,
    vae: &WanVaeConfig,
) -> WanVariant {
    if index.expand_timesteps || (vae.is_residual && vae.z_dim == 48) {
        WanVariant::Ti2v5b
    } else if index.has_second_expert() {
        if dit.in_channels > vae.z_dim {
            WanVariant::I2vA14b
        } else {
            WanVariant::T2vA14b
        }
    } else if dit.in_channels > vae.z_dim {
        WanVariant::Wan21I2v
    } else {
        WanVariant::Wan21T2v
    }
}

/// Read JSON config file cleanly with contextual error reporting.
pub(crate) fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    let bytes = std::fs::read(path).map_err(|e| {
        VideoError::InvalidConfig(format!("failed to read {}: {e}", path.display()))
    })?;
    serde_json::from_slice(&bytes)
        .map_err(|e| VideoError::InvalidConfig(format!("failed to parse {}: {e}", path.display())))
}
