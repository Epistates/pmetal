//! FLUX / Diffusers 2D variational autoencoder (`AutoencoderKL`) in NHWC layout.
//!
//! Runs convolutions and group normalization directly in MLX's native `[B, H, W, C]`
//! layout, transposing PyTorch `OIHW` convolution weights to `OHWI` on load.

use std::collections::HashMap;
use std::path::Path;

use pmetal_runtime::compat::nn::{Conv2d, GroupNorm, Linear};
use pmetal_runtime::compat::{Array, Dtype, Param, ops};
use pmetal_runtime::inline_array::clear_cache;
use serde::{Deserialize, Serialize};

use crate::error::{ImageError, Result};
use crate::kernels::group_norm_nhwc;
use crate::weights::{
    cast_if_needed, ensure_all_consumed, expect_shape, load_component_tensors,
    load_fused_qkv_linear, load_linear_maybe_quantized, take_opt_tensor, take_tensor,
};

const VAE_GROUP_NORM_EPS: f32 = 1e-6;
const MID_ATTN_QUERY_CHUNK: i32 = 1024;

fn default_in_channels() -> usize {
    3
}
fn default_out_channels() -> usize {
    3
}
fn default_latent_channels() -> usize {
    16
}
fn default_block_out_channels() -> Vec<usize> {
    vec![128, 256, 512, 512]
}
fn default_layers_per_block() -> usize {
    2
}
fn default_norm_num_groups() -> i32 {
    32
}
fn default_scaling_factor() -> f32 {
    0.3611
}
fn default_mid_block_add_attention() -> bool {
    true
}
fn default_act_fn() -> String {
    "silu".to_string()
}

/// Subset of Diffusers `AutoencoderKL` configuration used for 2D image encoding and decoding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoencoderKlConfig {
    /// RGB input channels (typically `3`).
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    /// RGB output channels (typically `3`).
    #[serde(default = "default_out_channels")]
    pub out_channels: usize,
    /// Latent channel count (typically `16` for FLUX.1 VAE).
    #[serde(default = "default_latent_channels")]
    pub latent_channels: usize,
    /// Channel widths per encoder/decoder stage.
    #[serde(default = "default_block_out_channels")]
    pub block_out_channels: Vec<usize>,
    /// Number of residual blocks per encoder stage (`+ 1` per decoder stage).
    #[serde(default = "default_layers_per_block")]
    pub layers_per_block: usize,
    /// Group count for `GroupNorm`.
    #[serde(default = "default_norm_num_groups")]
    pub norm_num_groups: i32,
    /// Latent scaling factor applied after encoding and divided before decoding.
    #[serde(default = "default_scaling_factor")]
    pub scaling_factor: f32,
    /// Optional latent shift factor stored in FLUX configs (unused by Kandinsky ImageSR).
    #[serde(default)]
    pub shift_factor: Option<f32>,
    /// Whether the encoder and decoder mid-blocks include a single-head self-attention block.
    #[serde(default = "default_mid_block_add_attention")]
    pub mid_block_add_attention: bool,
    /// Whether `quant_conv` (`1x1` conv after encoder) is present.
    #[serde(default)]
    pub use_quant_conv: bool,
    /// Whether `post_quant_conv` (`1x1` conv before decoder) is present.
    #[serde(default)]
    pub use_post_quant_conv: bool,
    /// Activation function name (`"silu"` / `"swish"`).
    #[serde(default = "default_act_fn")]
    pub act_fn: String,
}

impl Default for AutoencoderKlConfig {
    fn default() -> Self {
        Self {
            in_channels: default_in_channels(),
            out_channels: default_out_channels(),
            latent_channels: default_latent_channels(),
            block_out_channels: default_block_out_channels(),
            layers_per_block: default_layers_per_block(),
            norm_num_groups: default_norm_num_groups(),
            scaling_factor: default_scaling_factor(),
            shift_factor: Some(0.1159),
            mid_block_add_attention: default_mid_block_add_attention(),
            use_quant_conv: false,
            use_post_quant_conv: false,
            act_fn: default_act_fn(),
        }
    }
}

impl AutoencoderKlConfig {
    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.block_out_channels.is_empty() {
            return Err(ImageError::InvalidConfig(
                "VAE block_out_channels must not be empty".to_string(),
            ));
        }
        if self.norm_num_groups <= 0 {
            return Err(ImageError::InvalidConfig(format!(
                "VAE norm_num_groups must be positive, got {}",
                self.norm_num_groups
            )));
        }
        for &ch in &self.block_out_channels {
            if ch == 0 || ch % self.norm_num_groups as usize != 0 {
                return Err(ImageError::InvalidConfig(format!(
                    "VAE channel count {ch} is not divisible by norm_num_groups {}",
                    self.norm_num_groups
                )));
            }
        }
        if !matches!(self.act_fn.as_str(), "silu" | "swish") {
            return Err(ImageError::InvalidConfig(format!(
                "unsupported VAE act_fn '{}' (expected 'silu')",
                self.act_fn
            )));
        }
        if self.scaling_factor == 0.0 || !self.scaling_factor.is_finite() {
            return Err(ImageError::InvalidConfig(format!(
                "invalid VAE scaling_factor {}",
                self.scaling_factor
            )));
        }
        Ok(())
    }

    /// Spatial compression ratio (`2^(num_blocks - 1)`, `8` for FLUX).
    pub fn spatial_scale_factor(&self) -> usize {
        1usize << self.block_out_channels.len().saturating_sub(1)
    }
}

fn load_conv2d(
    tensors: &mut HashMap<String, Array>,
    prefix: &str,
    (out_ch, in_ch): (usize, usize),
    kernel_size: usize,
    stride: i32,
    padding: i32,
    dtype: Dtype,
) -> Result<Conv2d> {
    let w_key = format!("{prefix}.weight");
    let raw_w = take_tensor(tensors, &w_key)?;
    expect_shape(
        &raw_w,
        &[
            out_ch as i32,
            in_ch as i32,
            kernel_size as i32,
            kernel_size as i32,
        ],
        &w_key,
    )?;
    // PyTorch OIHW -> MLX OHWI
    let weight = cast_if_needed(raw_w.transpose_axes(&[0, 2, 3, 1]), dtype);
    weight.eval();

    let b_key = format!("{prefix}.bias");
    let bias = match take_opt_tensor(tensors, &b_key) {
        Some(b) => {
            expect_shape(&b, &[out_ch as i32], &b_key)?;
            let b = cast_if_needed(b, dtype);
            b.eval();
            Some(b)
        }
        None => None,
    };

    Ok(Conv2d {
        weight: Param::new(weight),
        bias: Param::new(bias),
        stride: [stride, stride],
        padding: [padding, padding],
        dilation: [1, 1],
        groups: 1,
    })
}

fn load_group_norm(
    tensors: &mut HashMap<String, Array>,
    prefix: &str,
    channels: usize,
    groups: i32,
    dtype: Dtype,
) -> Result<GroupNorm> {
    let w_key = format!("{prefix}.weight");
    let b_key = format!("{prefix}.bias");
    let w = take_tensor(tensors, &w_key)?;
    let b = take_tensor(tensors, &b_key)?;
    expect_shape(&w, &[channels as i32], &w_key)?;
    expect_shape(&b, &[channels as i32], &b_key)?;
    let w = cast_if_needed(w, dtype);
    let b = cast_if_needed(b, dtype);
    w.eval();
    b.eval();
    Ok(GroupNorm {
        group_count: groups,
        dimensions: channels as i32,
        eps: VAE_GROUP_NORM_EPS,
        weight: Param::new(Some(w)),
        bias: Param::new(Some(b)),
    })
}

#[inline]
fn run_group_norm_silu(gn: &GroupNorm, x: &Array, apply_silu: bool) -> Result<Array> {
    group_norm_nhwc(
        x,
        gn.weight.value.as_ref(),
        gn.bias.value.as_ref(),
        gn.group_count,
        gn.eps,
        apply_silu,
    )
}

#[derive(Debug)]
struct ResnetBlock2D {
    norm1: GroupNorm,
    conv1: Conv2d,
    norm2: GroupNorm,
    conv2: Conv2d,
    conv_shortcut: Option<Conv2d>,
}

impl ResnetBlock2D {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        in_ch: usize,
        out_ch: usize,
        groups: i32,
        dtype: Dtype,
    ) -> Result<Self> {
        let norm1 = load_group_norm(tensors, &format!("{prefix}.norm1"), in_ch, groups, dtype)?;
        let conv1 = load_conv2d(
            tensors,
            &format!("{prefix}.conv1"),
            (out_ch, in_ch),
            3,
            1,
            1,
            dtype,
        )?;
        let norm2 = load_group_norm(tensors, &format!("{prefix}.norm2"), out_ch, groups, dtype)?;
        let conv2 = load_conv2d(
            tensors,
            &format!("{prefix}.conv2"),
            (out_ch, out_ch),
            3,
            1,
            1,
            dtype,
        )?;
        let conv_shortcut = if in_ch != out_ch {
            Some(load_conv2d(
                tensors,
                &format!("{prefix}.conv_shortcut"),
                (out_ch, in_ch),
                1,
                1,
                0,
                dtype,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = run_group_norm_silu(&self.norm1, x, true)?;
        let h = self.conv1.forward(&h);
        let h = run_group_norm_silu(&self.norm2, &h, true)?;
        let h = self.conv2.forward(&h);
        let skip = match &self.conv_shortcut {
            Some(shortcut) => shortcut.forward(x),
            None => x.clone(),
        };
        Ok(h.add(&skip))
    }
}

#[derive(Debug)]
struct Downsample2D {
    conv: Conv2d,
}

impl Downsample2D {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        channels: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        let conv = load_conv2d(
            tensors,
            &format!("{prefix}.conv"),
            (channels, channels),
            3,
            2,
            0,
            dtype,
        )?;
        Ok(Self { conv })
    }

    fn forward(&self, x: &Array) -> Array {
        // Diffusers asymmetric padding: pad bottom (+H) and right (+W) by 1 in NHWC.
        let padded = x.pad_constant(&[0, 0, 0, 1, 0, 1, 0, 0], 0.0);
        self.conv.forward(&padded)
    }
}

#[derive(Debug)]
struct Upsample2D {
    conv: Conv2d,
}

impl Upsample2D {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        channels: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        let conv = load_conv2d(
            tensors,
            &format!("{prefix}.conv"),
            (channels, channels),
            3,
            1,
            1,
            dtype,
        )?;
        Ok(Self { conv })
    }

    fn forward(&self, x: &Array) -> Array {
        // Nearest-neighbor 2x spatial upsampling in NHWC.
        let up = x.repeat(2, 1).repeat(2, 2);
        self.conv.forward(&up)
    }
}

#[derive(Debug)]
struct MidAttention2D {
    group_norm: GroupNorm,
    to_qkv: Linear,
    to_out: Linear,
}

impl MidAttention2D {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        channels: usize,
        groups: i32,
        dtype: Dtype,
    ) -> Result<Self> {
        let group_norm = load_group_norm(
            tensors,
            &format!("{prefix}.group_norm"),
            channels,
            groups,
            dtype,
        )?;
        let to_qkv = load_fused_qkv_linear(
            tensors,
            prefix,
            ("to_q", "to_k", "to_v"),
            channels,
            true,
            dtype,
            None,
        )?;
        let to_out = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.to_out.0"),
            channels,
            channels,
            false,
            dtype,
            None,
        )?;
        to_out.weight.value.eval();
        if let Some(ref b) = to_out.bias.value {
            b.eval();
        }
        Ok(Self {
            group_norm,
            to_qkv,
            to_out,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        let batch = shape[0];
        let height = shape[1];
        let width = shape[2];
        let channels = shape[3];
        let seq_len = height * width;

        let h =
            run_group_norm_silu(&self.group_norm, x, false)?.reshape(&[batch, seq_len, channels]);
        let qkv = self.to_qkv.forward(&h);
        let parts = ops::split(&qkv, 3, -1);
        let q = &parts[0];
        let k = &parts[1];
        let v = &parts[2];

        let k_t = k.transpose_axes(&[0, 2, 1]);
        let scale = Array::from_f32((channels as f32).powf(-0.5));
        let v_dtype = v.dtype_raw();

        let attn = if seq_len <= MID_ATTN_QUERY_CHUNK {
            let scores = q
                .matmul(&k_t)
                .as_dtype(Dtype::Float32.as_i32())
                .multiply(&scale);
            let probs = scores.softmax(-1).as_dtype(v_dtype);
            probs.matmul(v)
        } else {
            // Chunk over queries so 128x128 (N = 16,384) attention stays bounded in memory.
            let mut chunks = Vec::new();
            let mut start = 0;
            while start < seq_len {
                let end = (start + MID_ATTN_QUERY_CHUNK).min(seq_len);
                let q_chunk = q.slice(&[0, start, 0], &[batch, end, channels]);
                let scores = q_chunk
                    .matmul(&k_t)
                    .as_dtype(Dtype::Float32.as_i32())
                    .multiply(&scale);
                let probs = scores.softmax(-1).as_dtype(v_dtype);
                chunks.push(probs.matmul(v));
                start = end;
            }
            ops::concatenate_owned_axis(&chunks, 1)
        };

        let out = self
            .to_out
            .forward(&attn)
            .reshape(&[batch, height, width, channels]);
        Ok(x.add(&out))
    }
}

#[derive(Debug)]
struct MidBlock2D {
    resnet0: ResnetBlock2D,
    attention: Option<MidAttention2D>,
    resnet1: ResnetBlock2D,
}

impl MidBlock2D {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        channels: usize,
        groups: i32,
        add_attention: bool,
        dtype: Dtype,
    ) -> Result<Self> {
        let resnet0 = ResnetBlock2D::load(
            tensors,
            &format!("{prefix}.resnets.0"),
            channels,
            channels,
            groups,
            dtype,
        )?;
        let attention = if add_attention {
            Some(MidAttention2D::load(
                tensors,
                &format!("{prefix}.attentions.0"),
                channels,
                groups,
                dtype,
            )?)
        } else {
            None
        };
        let resnet1 = ResnetBlock2D::load(
            tensors,
            &format!("{prefix}.resnets.1"),
            channels,
            channels,
            groups,
            dtype,
        )?;
        Ok(Self {
            resnet0,
            attention,
            resnet1,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut h = self.resnet0.forward(x)?;
        if let Some(attn) = &self.attention {
            h = attn.forward(&h)?;
        }
        self.resnet1.forward(&h)
    }
}

#[derive(Debug)]
struct DownEncoderBlock2D {
    resnets: Vec<ResnetBlock2D>,
    downsample: Option<Downsample2D>,
}

impl DownEncoderBlock2D {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        (in_ch, out_ch): (usize, usize),
        layers: usize,
        add_downsample: bool,
        groups: i32,
        dtype: Dtype,
    ) -> Result<Self> {
        let mut resnets = Vec::with_capacity(layers);
        let mut cur_in = in_ch;
        for idx in 0..layers {
            resnets.push(ResnetBlock2D::load(
                tensors,
                &format!("{prefix}.resnets.{idx}"),
                cur_in,
                out_ch,
                groups,
                dtype,
            )?);
            cur_in = out_ch;
        }
        let downsample = if add_downsample {
            Some(Downsample2D::load(
                tensors,
                &format!("{prefix}.downsamplers.0"),
                out_ch,
                dtype,
            )?)
        } else {
            None
        };
        Ok(Self {
            resnets,
            downsample,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut h = x.clone();
        for resnet in &self.resnets {
            h = resnet.forward(&h)?;
        }
        if let Some(ds) = &self.downsample {
            h = ds.forward(&h);
        }
        Ok(h)
    }
}

#[derive(Debug)]
struct UpDecoderBlock2D {
    resnets: Vec<ResnetBlock2D>,
    upsample: Option<Upsample2D>,
}

impl UpDecoderBlock2D {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        (in_ch, out_ch): (usize, usize),
        layers: usize,
        add_upsample: bool,
        groups: i32,
        dtype: Dtype,
    ) -> Result<Self> {
        let mut resnets = Vec::with_capacity(layers);
        let mut cur_in = in_ch;
        for idx in 0..layers {
            resnets.push(ResnetBlock2D::load(
                tensors,
                &format!("{prefix}.resnets.{idx}"),
                cur_in,
                out_ch,
                groups,
                dtype,
            )?);
            cur_in = out_ch;
        }
        let upsample = if add_upsample {
            Some(Upsample2D::load(
                tensors,
                &format!("{prefix}.upsamplers.0"),
                out_ch,
                dtype,
            )?)
        } else {
            None
        };
        Ok(Self { resnets, upsample })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut h = x.clone();
        for resnet in &self.resnets {
            h = resnet.forward(&h)?;
        }
        if let Some(us) = &self.upsample {
            h = us.forward(&h);
        }
        Ok(h)
    }
}

#[derive(Debug)]
struct Encoder2D {
    conv_in: Conv2d,
    down_blocks: Vec<DownEncoderBlock2D>,
    mid_block: MidBlock2D,
    conv_norm_out: GroupNorm,
    conv_out: Conv2d,
}

impl Encoder2D {
    fn load(
        tensors: &mut HashMap<String, Array>,
        cfg: &AutoencoderKlConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let first_ch = cfg.block_out_channels[0];
        let conv_in = load_conv2d(
            tensors,
            "encoder.conv_in",
            (first_ch, cfg.in_channels),
            3,
            1,
            1,
            dtype,
        )?;
        let num_blocks = cfg.block_out_channels.len();
        let mut down_blocks = Vec::with_capacity(num_blocks);
        let mut prev_ch = first_ch;
        for (i, &out_ch) in cfg.block_out_channels.iter().enumerate() {
            down_blocks.push(DownEncoderBlock2D::load(
                tensors,
                &format!("encoder.down_blocks.{i}"),
                (prev_ch, out_ch),
                cfg.layers_per_block,
                i + 1 < num_blocks,
                cfg.norm_num_groups,
                dtype,
            )?);
            prev_ch = out_ch;
        }
        let mid_block = MidBlock2D::load(
            tensors,
            "encoder.mid_block",
            prev_ch,
            cfg.norm_num_groups,
            cfg.mid_block_add_attention,
            dtype,
        )?;
        let conv_norm_out = load_group_norm(
            tensors,
            "encoder.conv_norm_out",
            prev_ch,
            cfg.norm_num_groups,
            dtype,
        )?;
        let conv_out = load_conv2d(
            tensors,
            "encoder.conv_out",
            (2 * cfg.latent_channels, prev_ch),
            3,
            1,
            1,
            dtype,
        )?;
        Ok(Self {
            conv_in,
            down_blocks,
            mid_block,
            conv_norm_out,
            conv_out,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut h = self.conv_in.forward(x);
        for block in &self.down_blocks {
            h = block.forward(&h)?;
        }
        h = self.mid_block.forward(&h)?;
        h = run_group_norm_silu(&self.conv_norm_out, &h, true)?;
        Ok(self.conv_out.forward(&h))
    }
}

#[derive(Debug)]
struct Decoder2D {
    conv_in: Conv2d,
    mid_block: MidBlock2D,
    up_blocks: Vec<UpDecoderBlock2D>,
    conv_norm_out: GroupNorm,
    conv_out: Conv2d,
}

impl Decoder2D {
    fn load(
        tensors: &mut HashMap<String, Array>,
        cfg: &AutoencoderKlConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let last_ch = *cfg.block_out_channels.last().expect("validated non-empty");
        let conv_in = load_conv2d(
            tensors,
            "decoder.conv_in",
            (last_ch, cfg.latent_channels),
            3,
            1,
            1,
            dtype,
        )?;
        let mid_block = MidBlock2D::load(
            tensors,
            "decoder.mid_block",
            last_ch,
            cfg.norm_num_groups,
            cfg.mid_block_add_attention,
            dtype,
        )?;
        let num_blocks = cfg.block_out_channels.len();
        let mut up_blocks = Vec::with_capacity(num_blocks);
        let mut prev_ch = last_ch;
        for (i, &out_ch) in cfg.block_out_channels.iter().rev().enumerate() {
            up_blocks.push(UpDecoderBlock2D::load(
                tensors,
                &format!("decoder.up_blocks.{i}"),
                (prev_ch, out_ch),
                cfg.layers_per_block + 1,
                i + 1 < num_blocks,
                cfg.norm_num_groups,
                dtype,
            )?);
            prev_ch = out_ch;
        }
        let conv_norm_out = load_group_norm(
            tensors,
            "decoder.conv_norm_out",
            prev_ch,
            cfg.norm_num_groups,
            dtype,
        )?;
        let conv_out = load_conv2d(
            tensors,
            "decoder.conv_out",
            (cfg.out_channels, prev_ch),
            3,
            1,
            1,
            dtype,
        )?;
        Ok(Self {
            conv_in,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
        })
    }

    fn forward(&self, z: &Array) -> Result<Array> {
        let mut h = self.conv_in.forward(z);
        h = self.mid_block.forward(&h)?;
        for block in &self.up_blocks {
            h = block.forward(&h)?;
        }
        h = run_group_norm_silu(&self.conv_norm_out, &h, true)?;
        Ok(self.conv_out.forward(&h))
    }
}

/// Diffusers `AutoencoderKL` 2D VAE (NHWC `[B, H, W, C]`).
#[derive(Debug)]
pub struct AutoencoderKl {
    config: AutoencoderKlConfig,
    compute_dtype: Dtype,
    encoder: Encoder2D,
    decoder: Decoder2D,
    quant_conv: Option<Conv2d>,
    post_quant_conv: Option<Conv2d>,
}

impl AutoencoderKl {
    /// Load an `AutoencoderKL` from a `vae/` directory containing `config.json`
    /// and safetensors weights.
    pub fn from_dir(vae_dir: &Path, dtype: Dtype) -> Result<Self> {
        let cfg_path = vae_dir.join("config.json");
        let cfg: AutoencoderKlConfig = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
        let tensors = load_component_tensors(vae_dir, dtype)?;
        Self::from_weights(cfg, tensors, dtype)
    }

    /// Build an `AutoencoderKL` from a parsed configuration and loaded OIHW weight tensors.
    pub fn from_weights(
        config: AutoencoderKlConfig,
        mut tensors: HashMap<String, Array>,
        dtype: Dtype,
    ) -> Result<Self> {
        config.validate()?;
        let encoder = Encoder2D::load(&mut tensors, &config, dtype)?;
        let decoder = Decoder2D::load(&mut tensors, &config, dtype)?;
        let quant_conv = if config.use_quant_conv {
            Some(load_conv2d(
                &mut tensors,
                "quant_conv",
                (2 * config.latent_channels, 2 * config.latent_channels),
                1,
                1,
                0,
                dtype,
            )?)
        } else {
            None
        };
        let post_quant_conv = if config.use_post_quant_conv {
            Some(load_conv2d(
                &mut tensors,
                "post_quant_conv",
                (config.latent_channels, config.latent_channels),
                1,
                1,
                0,
                dtype,
            )?)
        } else {
            None
        };
        ensure_all_consumed(&tensors, "AutoencoderKL")?;
        clear_cache();
        Ok(Self {
            config,
            compute_dtype: dtype,
            encoder,
            decoder,
            quant_conv,
            post_quant_conv,
        })
    }

    /// Copy `config.json` and save VAE weights to `vae_dir`.
    pub fn save_to_dir(&self, vae_dir: &Path) -> Result<()> {
        std::fs::create_dir_all(vae_dir)?;
        std::fs::write(
            vae_dir.join("config.json"),
            serde_json::to_string_pretty(&self.config)?,
        )?;
        let mut out = Vec::new();
        let push_conv = |out: &mut Vec<(String, Array)>, prefix: &str, c: &Conv2d| {
            // MLX OHWI -> PyTorch OIHW
            let w_oihw = c.weight.value.transpose_axes(&[0, 3, 1, 2]);
            w_oihw.eval();
            out.push((format!("{prefix}.weight"), w_oihw));
            if let Some(b) = &c.bias.value {
                out.push((format!("{prefix}.bias"), b.clone()));
            }
        };
        let push_gn = |out: &mut Vec<(String, Array)>, prefix: &str, gn: &GroupNorm| {
            if let Some(w) = &gn.weight.value {
                out.push((format!("{prefix}.weight"), w.clone()));
            }
            if let Some(b) = &gn.bias.value {
                out.push((format!("{prefix}.bias"), b.clone()));
            }
        };
        let push_resnet = |out: &mut Vec<(String, Array)>, prefix: &str, r: &ResnetBlock2D| {
            push_gn(out, &format!("{prefix}.norm1"), &r.norm1);
            push_conv(out, &format!("{prefix}.conv1"), &r.conv1);
            push_gn(out, &format!("{prefix}.norm2"), &r.norm2);
            push_conv(out, &format!("{prefix}.conv2"), &r.conv2);
            if let Some(sc) = &r.conv_shortcut {
                push_conv(out, &format!("{prefix}.conv_shortcut"), sc);
            }
        };
        let push_mid = |out: &mut Vec<(String, Array)>, prefix: &str, m: &MidBlock2D| {
            push_resnet(out, &format!("{prefix}.resnets.0"), &m.resnet0);
            if let Some(a) = &m.attention {
                push_gn(
                    out,
                    &format!("{prefix}.attentions.0.group_norm"),
                    &a.group_norm,
                );
                crate::weights::export_linear_tensors(
                    out,
                    &format!("{prefix}.attentions.0.to_qkv"),
                    &a.to_qkv,
                );
                crate::weights::export_linear_tensors(
                    out,
                    &format!("{prefix}.attentions.0.to_out.0"),
                    &a.to_out,
                );
            }
            push_resnet(out, &format!("{prefix}.resnets.1"), &m.resnet1);
        };

        push_conv(&mut out, "encoder.conv_in", &self.encoder.conv_in);
        for (i, blk) in self.encoder.down_blocks.iter().enumerate() {
            for (j, r) in blk.resnets.iter().enumerate() {
                push_resnet(&mut out, &format!("encoder.down_blocks.{i}.resnets.{j}"), r);
            }
            if let Some(ds) = &blk.downsample {
                push_conv(
                    &mut out,
                    &format!("encoder.down_blocks.{i}.downsamplers.0.conv"),
                    &ds.conv,
                );
            }
        }
        push_mid(&mut out, "encoder.mid_block", &self.encoder.mid_block);
        push_gn(
            &mut out,
            "encoder.conv_norm_out",
            &self.encoder.conv_norm_out,
        );
        push_conv(&mut out, "encoder.conv_out", &self.encoder.conv_out);

        push_conv(&mut out, "decoder.conv_in", &self.decoder.conv_in);
        push_mid(&mut out, "decoder.mid_block", &self.decoder.mid_block);
        for (i, blk) in self.decoder.up_blocks.iter().enumerate() {
            for (j, r) in blk.resnets.iter().enumerate() {
                push_resnet(&mut out, &format!("decoder.up_blocks.{i}.resnets.{j}"), r);
            }
            if let Some(us) = &blk.upsample {
                push_conv(
                    &mut out,
                    &format!("decoder.up_blocks.{i}.upsamplers.0.conv"),
                    &us.conv,
                );
            }
        }
        push_gn(
            &mut out,
            "decoder.conv_norm_out",
            &self.decoder.conv_norm_out,
        );
        push_conv(&mut out, "decoder.conv_out", &self.decoder.conv_out);

        if let Some(qc) = &self.quant_conv {
            push_conv(&mut out, "quant_conv", qc);
        }
        if let Some(pqc) = &self.post_quant_conv {
            push_conv(&mut out, "post_quant_conv", pqc);
        }
        crate::weights::save_component_safetensors(vae_dir, &out)
    }

    /// Return the loaded VAE configuration.
    pub fn config(&self) -> &AutoencoderKlConfig {
        &self.config
    }

    /// Return the compute dtype used by VAE convolutions and norms.
    pub fn dtype(&self) -> Dtype {
        self.compute_dtype
    }

    /// Encode NHWC image tensor `[B, H, W, C]` (in `[-1, 1]`) and return the posterior mode
    /// `[B, H/8, W/8, latent_channels]`, before `scaling_factor` multiplication.
    pub fn encode_mode(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        if shape.len() != 4 || shape[3] != self.config.in_channels as i32 {
            return Err(ImageError::InvalidInput(format!(
                "VAE encode expected NHWC [B, H, W, {}], got {:?}",
                self.config.in_channels, shape
            )));
        }
        let x = cast_if_needed(x.clone(), self.compute_dtype);
        let mut moments = self.encoder.forward(&x)?;
        if let Some(qc) = &self.quant_conv {
            moments = qc.forward(&moments);
        }
        let ms = moments.shape();
        let latent_ch = self.config.latent_channels as i32;
        Ok(moments.slice(&[0, 0, 0, 0], &[ms[0], ms[1], ms[2], latent_ch]))
    }

    /// Decode unscaled NHWC latents `[B, H, W, latent_channels]` into `[B, H*8, W*8, out_channels]`.
    pub fn decode(&self, latents: &Array) -> Result<Array> {
        let shape = latents.shape();
        if shape.len() != 4 || shape[3] != self.config.latent_channels as i32 {
            return Err(ImageError::InvalidInput(format!(
                "VAE decode expected NHWC [B, H, W, {}], got {:?}",
                self.config.latent_channels, shape
            )));
        }
        let mut z = cast_if_needed(latents.clone(), self.compute_dtype);
        if let Some(pqc) = &self.post_quant_conv {
            z = pqc.forward(&z);
        }
        self.decoder.forward(&z)
    }

    /// Encode `[1, H, W, C]` in overlapping pixel tiles of size `tile_px` (aligned to VAE scale)
    /// to bound peak GPU activation memory on large or memory-constrained devices.
    ///
    /// Uses device-side weighted accumulation with boundary-aware Hanning windows so tile
    /// blending stays on the GPU without per-tile host readbacks.
    pub fn encode_mode_tiled(&self, x: &Array, tile_px: usize, overlap_px: usize) -> Result<Array> {
        let shape = x.shape();
        if shape.len() != 4 || shape[0] != 1 || shape[3] != self.config.in_channels as i32 {
            return Err(ImageError::InvalidInput(format!(
                "tiled VAE encode expected [1, H, W, {}], got {shape:?}",
                self.config.in_channels
            )));
        }
        let scale = self.config.spatial_scale_factor();
        let h = shape[1] as usize;
        let w = shape[2] as usize;
        if h <= tile_px && w <= tile_px {
            return self.encode_mode(x);
        }
        if tile_px < scale
            || tile_px % scale != 0
            || overlap_px >= tile_px
            || overlap_px % scale != 0
        {
            return Err(ImageError::InvalidInput(format!(
                "VAE tile_px ({tile_px}) and overlap_px ({overlap_px}) must be aligned to {scale} with overlap < tile"
            )));
        }
        let stride_px = tile_px - overlap_px;
        let th = tile_px.min(h);
        let tw = tile_px.min(w);
        let tops = crate::tiling::tile_positions(h, th, stride_px.max(scale));
        let lefts = crate::tiling::tile_positions(w, tw, stride_px.max(scale));
        let lth = th / scale;
        let ltw = tw / scale;

        let mut windows: HashMap<(bool, bool, bool, bool), Array> = HashMap::new();
        let mut canvas_acc: Option<(Array, usize)> = None;
        let mut canvas_w: Option<(Array, usize)> = None;

        for (ri, &top) in tops.iter().enumerate() {
            let mut row_acc: Option<(Array, usize)> = None;
            let mut row_w: Option<(Array, usize)> = None;
            for (ci, &left) in lefts.iter().enumerate() {
                let tile = x.slice(
                    &[0, top as i32, left as i32, 0],
                    &[1, (top + th) as i32, (left + tw) as i32, shape[3]],
                );
                let lat = cast_if_needed(self.encode_mode(&tile)?, Dtype::Float32);
                let bkey = (
                    ri == 0,
                    ri + 1 == tops.len(),
                    ci == 0,
                    ci + 1 == lefts.len(),
                );
                let win = windows.entry(bkey).or_insert_with(|| {
                    let wv = crate::tiling::boundary_aware_window(
                        lth, ltw, bkey.0, bkey.1, bkey.2, bkey.3,
                    );
                    Array::from_f32_slice(&wv, &[1, lth as i32, ltw as i32, 1])
                });
                let weighted = lat.multiply(win);
                let lleft = left / scale;
                row_acc = Some(accumulate_tile_strip(
                    row_acc.take(),
                    weighted,
                    lleft,
                    ltw,
                    2,
                ));
                row_w = Some(accumulate_tile_strip(
                    row_w.take(),
                    win.clone(),
                    lleft,
                    ltw,
                    2,
                ));
            }
            if let (Some((ra, _)), Some((rw, _))) = (row_acc, row_w) {
                ra.eval();
                rw.eval();
                let ltop = top / scale;
                canvas_acc = Some(accumulate_tile_strip(canvas_acc.take(), ra, ltop, lth, 1));
                canvas_w = Some(accumulate_tile_strip(canvas_w.take(), rw, ltop, lth, 1));
            }
        }
        let (acc, _) = canvas_acc
            .ok_or_else(|| ImageError::InvalidInput("empty tile grid during VAE encode".into()))?;
        let (w_sum, _) = canvas_w.ok_or_else(|| {
            ImageError::InvalidInput("empty weight grid during VAE encode".into())
        })?;
        let out = acc.divide(&ops::maximum(&w_sum, &Array::from_f32(1e-6)));
        out.eval();
        Ok(out)
    }

    /// Decode `[1, H_lat, W_lat, latent_channels]` in overlapping latent tiles (`tile_lat x tile_lat`)
    /// to bound peak GPU activation memory during decode.
    ///
    /// Uses device-side weighted accumulation with boundary-aware Hanning windows so tile
    /// blending stays on the GPU without per-tile host readbacks.
    pub fn decode_tiled(
        &self,
        latents: &Array,
        tile_lat: usize,
        overlap_lat: usize,
    ) -> Result<Array> {
        let shape = latents.shape();
        if shape.len() != 4 || shape[0] != 1 || shape[3] != self.config.latent_channels as i32 {
            return Err(ImageError::InvalidInput(format!(
                "tiled VAE decode expected [1, H, W, {}], got {shape:?}",
                self.config.latent_channels
            )));
        }
        let h = shape[1] as usize;
        let w = shape[2] as usize;
        if h <= tile_lat && w <= tile_lat {
            return self.decode(latents);
        }
        if tile_lat == 0 || overlap_lat >= tile_lat {
            return Err(ImageError::InvalidInput(format!(
                "VAE latent tile_lat ({tile_lat}) must be > overlap_lat ({overlap_lat})"
            )));
        }
        let scale = self.config.spatial_scale_factor();
        let stride_lat = tile_lat - overlap_lat;
        let th = tile_lat.min(h);
        let tw = tile_lat.min(w);
        let tops = crate::tiling::tile_positions(h, th, stride_lat.max(1));
        let lefts = crate::tiling::tile_positions(w, tw, stride_lat.max(1));
        let pth = th * scale;
        let ptw = tw * scale;

        let mut windows: HashMap<(bool, bool, bool, bool), Array> = HashMap::new();
        let mut canvas_acc: Option<(Array, usize)> = None;
        let mut canvas_w: Option<(Array, usize)> = None;

        for (ri, &top) in tops.iter().enumerate() {
            let mut row_acc: Option<(Array, usize)> = None;
            let mut row_w: Option<(Array, usize)> = None;
            for (ci, &left) in lefts.iter().enumerate() {
                let tile = latents.slice(
                    &[0, top as i32, left as i32, 0],
                    &[1, (top + th) as i32, (left + tw) as i32, shape[3]],
                );
                let img = cast_if_needed(self.decode(&tile)?, Dtype::Float32);
                let bkey = (
                    ri == 0,
                    ri + 1 == tops.len(),
                    ci == 0,
                    ci + 1 == lefts.len(),
                );
                let win = windows.entry(bkey).or_insert_with(|| {
                    let wv = crate::tiling::boundary_aware_window(
                        pth, ptw, bkey.0, bkey.1, bkey.2, bkey.3,
                    );
                    Array::from_f32_slice(&wv, &[1, pth as i32, ptw as i32, 1])
                });
                let weighted = img.multiply(win);
                let pleft = left * scale;
                row_acc = Some(accumulate_tile_strip(
                    row_acc.take(),
                    weighted,
                    pleft,
                    ptw,
                    2,
                ));
                row_w = Some(accumulate_tile_strip(
                    row_w.take(),
                    win.clone(),
                    pleft,
                    ptw,
                    2,
                ));
            }
            if let (Some((ra, _)), Some((rw, _))) = (row_acc, row_w) {
                ra.eval();
                rw.eval();
                let ptop = top * scale;
                canvas_acc = Some(accumulate_tile_strip(canvas_acc.take(), ra, ptop, pth, 1));
                canvas_w = Some(accumulate_tile_strip(canvas_w.take(), rw, ptop, pth, 1));
            }
        }
        let (acc, _) = canvas_acc
            .ok_or_else(|| ImageError::InvalidInput("empty tile grid during VAE decode".into()))?;
        let (w_sum, _) = canvas_w.ok_or_else(|| {
            ImageError::InvalidInput("empty weight grid during VAE decode".into())
        })?;
        let out = acc.divide(&ops::maximum(&w_sum, &Array::from_f32(1e-6)));
        out.eval();
        Ok(out)
    }
}

/// Accumulate an overlapping NHWC tile or row-band along `axis` (`1` = height, `2` = width)
/// directly on the GPU, handling zero-overlap, 2-tile overlap, and snapped multi-tile overlap.
fn accumulate_tile_strip(
    acc: Option<(Array, usize)>,
    tile: Array,
    start: usize,
    len: usize,
    axis: i32,
) -> (Array, usize) {
    let end = start + len;
    let Some((prev, prev_end)) = acc else {
        return (tile, end);
    };
    if start >= prev_end {
        return (ops::concatenate_owned_axis(&[prev, tile], axis), end);
    }
    let ov = prev_end - start;
    let mut parts = Vec::with_capacity(3);
    if start > 0 {
        parts.push(ops::slice_axis(&prev, axis, 0, start as i32));
    }
    let prev_ov = ops::slice_axis(&prev, axis, start as i32, prev_end as i32);
    let tile_ov = ops::slice_axis(&tile, axis, 0, ov as i32);
    parts.push(prev_ov.add(&tile_ov));
    if ov < len {
        parts.push(ops::slice_axis(&tile, axis, ov as i32, len as i32));
    }
    (ops::concatenate_owned_axis(&parts, axis), end.max(prev_end))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn patterned_f32(shape: &[i32], seed: usize, scale: f32) -> Array {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<f32> = (0..len)
            .map(|i| {
                let n = i.wrapping_mul(13).wrapping_add(seed.wrapping_mul(7)) % 29;
                (n as f32 - 14.0) * scale
            })
            .collect();
        Array::from_f32_slice(&data, shape)
    }

    fn add_conv(
        map: &mut HashMap<String, Array>,
        prefix: &str,
        out_ch: usize,
        in_ch: usize,
        k: usize,
    ) {
        let seed = prefix
            .bytes()
            .fold(17usize, |a, b| a.wrapping_mul(31).wrapping_add(b as usize));
        map.insert(
            format!("{prefix}.weight"),
            patterned_f32(
                &[out_ch as i32, in_ch as i32, k as i32, k as i32],
                seed,
                0.015,
            ),
        );
        map.insert(
            format!("{prefix}.bias"),
            patterned_f32(&[out_ch as i32], seed + 3, 0.01),
        );
    }

    fn add_norm(map: &mut HashMap<String, Array>, prefix: &str, ch: usize) {
        map.insert(format!("{prefix}.weight"), Array::ones_f32(&[ch as i32]));
        map.insert(format!("{prefix}.bias"), Array::zeros_f32(&[ch as i32]));
    }

    fn add_linear(map: &mut HashMap<String, Array>, prefix: &str, out_ch: usize, in_ch: usize) {
        let seed = prefix
            .bytes()
            .fold(23usize, |a, b| a.wrapping_mul(37).wrapping_add(b as usize));
        map.insert(
            format!("{prefix}.weight"),
            patterned_f32(&[out_ch as i32, in_ch as i32], seed, 0.02),
        );
        map.insert(
            format!("{prefix}.bias"),
            patterned_f32(&[out_ch as i32], seed + 5, 0.01),
        );
    }

    fn add_resnet(map: &mut HashMap<String, Array>, prefix: &str, in_ch: usize, out_ch: usize) {
        add_norm(map, &format!("{prefix}.norm1"), in_ch);
        add_conv(map, &format!("{prefix}.conv1"), out_ch, in_ch, 3);
        add_norm(map, &format!("{prefix}.norm2"), out_ch);
        add_conv(map, &format!("{prefix}.conv2"), out_ch, out_ch, 3);
        if in_ch != out_ch {
            add_conv(map, &format!("{prefix}.conv_shortcut"), out_ch, in_ch, 1);
        }
    }

    pub(crate) fn synthetic_tiny_vae_weights(cfg: &AutoencoderKlConfig) -> HashMap<String, Array> {
        let mut map = HashMap::new();
        let first_ch = cfg.block_out_channels[0];
        add_conv(&mut map, "encoder.conv_in", first_ch, cfg.in_channels, 3);
        let mut prev_ch = first_ch;
        let n = cfg.block_out_channels.len();
        for (i, &ch) in cfg.block_out_channels.iter().enumerate() {
            let mut cur = prev_ch;
            for j in 0..cfg.layers_per_block {
                add_resnet(
                    &mut map,
                    &format!("encoder.down_blocks.{i}.resnets.{j}"),
                    cur,
                    ch,
                );
                cur = ch;
            }
            if i + 1 < n {
                add_conv(
                    &mut map,
                    &format!("encoder.down_blocks.{i}.downsamplers.0.conv"),
                    ch,
                    ch,
                    3,
                );
            }
            prev_ch = ch;
        }
        add_resnet(&mut map, "encoder.mid_block.resnets.0", prev_ch, prev_ch);
        if cfg.mid_block_add_attention {
            add_norm(
                &mut map,
                "encoder.mid_block.attentions.0.group_norm",
                prev_ch,
            );
            add_linear(
                &mut map,
                "encoder.mid_block.attentions.0.to_q",
                prev_ch,
                prev_ch,
            );
            add_linear(
                &mut map,
                "encoder.mid_block.attentions.0.to_k",
                prev_ch,
                prev_ch,
            );
            add_linear(
                &mut map,
                "encoder.mid_block.attentions.0.to_v",
                prev_ch,
                prev_ch,
            );
            add_linear(
                &mut map,
                "encoder.mid_block.attentions.0.to_out.0",
                prev_ch,
                prev_ch,
            );
        }
        add_resnet(&mut map, "encoder.mid_block.resnets.1", prev_ch, prev_ch);
        add_norm(&mut map, "encoder.conv_norm_out", prev_ch);
        add_conv(
            &mut map,
            "encoder.conv_out",
            2 * cfg.latent_channels,
            prev_ch,
            3,
        );

        let last_ch = *cfg.block_out_channels.last().unwrap();
        add_conv(&mut map, "decoder.conv_in", last_ch, cfg.latent_channels, 3);
        add_resnet(&mut map, "decoder.mid_block.resnets.0", last_ch, last_ch);
        if cfg.mid_block_add_attention {
            add_norm(
                &mut map,
                "decoder.mid_block.attentions.0.group_norm",
                last_ch,
            );
            add_linear(
                &mut map,
                "decoder.mid_block.attentions.0.to_q",
                last_ch,
                last_ch,
            );
            add_linear(
                &mut map,
                "decoder.mid_block.attentions.0.to_k",
                last_ch,
                last_ch,
            );
            add_linear(
                &mut map,
                "decoder.mid_block.attentions.0.to_v",
                last_ch,
                last_ch,
            );
            add_linear(
                &mut map,
                "decoder.mid_block.attentions.0.to_out.0",
                last_ch,
                last_ch,
            );
        }
        add_resnet(&mut map, "decoder.mid_block.resnets.1", last_ch, last_ch);
        prev_ch = last_ch;
        for (i, &ch) in cfg.block_out_channels.iter().rev().enumerate() {
            let mut cur = prev_ch;
            for j in 0..=cfg.layers_per_block {
                add_resnet(
                    &mut map,
                    &format!("decoder.up_blocks.{i}.resnets.{j}"),
                    cur,
                    ch,
                );
                cur = ch;
            }
            if i + 1 < n {
                add_conv(
                    &mut map,
                    &format!("decoder.up_blocks.{i}.upsamplers.0.conv"),
                    ch,
                    ch,
                    3,
                );
            }
            prev_ch = ch;
        }
        add_norm(&mut map, "decoder.conv_norm_out", prev_ch);
        add_conv(&mut map, "decoder.conv_out", cfg.out_channels, prev_ch, 3);
        map
    }

    #[test]
    fn tiny_vae_encode_decode_roundtrip_and_shapes() {
        let cfg = AutoencoderKlConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![8, 16],
            layers_per_block: 1,
            norm_num_groups: 4,
            scaling_factor: 0.5,
            shift_factor: None,
            mid_block_add_attention: true,
            use_quant_conv: false,
            use_post_quant_conv: false,
            act_fn: "silu".to_string(),
        };
        let weights = synthetic_tiny_vae_weights(&cfg);
        let vae = AutoencoderKl::from_weights(cfg, weights, Dtype::Float32).unwrap();

        let input_data: Vec<f32> = (0..(16 * 16 * 3))
            .map(|i| (((i % 19) as f32) - 9.0) * 0.04)
            .collect();
        let input = Array::from_f32_slice(&input_data, &[1, 16, 16, 3]);
        let z = vae.encode_mode(&input).unwrap();
        z.eval();
        assert_eq!(z.shape(), &[1, 8, 8, 4]);
        let z_vals = z.as_slice::<f32>();
        assert!(z_vals.iter().all(|v| v.is_finite()));
        assert!(
            z_vals.iter().any(|v| v.abs() > 1e-4),
            "latent output should be non-zero"
        );

        let recon = vae.decode(&z).unwrap();
        recon.eval();
        assert_eq!(recon.shape(), &[1, 16, 16, 3]);
        let r_vals = recon.as_slice::<f32>();
        assert!(r_vals.iter().all(|v| v.is_finite()));
        assert!(
            r_vals.iter().any(|v| v.abs() > 1e-4),
            "decoded output should be non-zero"
        );

        // Quant-conv + post-quant-conv + shift_factor config path.
        let qcfg = AutoencoderKlConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![8, 16],
            layers_per_block: 1,
            norm_num_groups: 4,
            scaling_factor: 0.5,
            shift_factor: Some(0.1),
            mid_block_add_attention: true,
            use_quant_conv: true,
            use_post_quant_conv: true,
            act_fn: "silu".to_string(),
        };
        let mut qweights = synthetic_tiny_vae_weights(&qcfg);
        add_conv(&mut qweights, "quant_conv", 8, 8, 1);
        add_conv(&mut qweights, "post_quant_conv", 4, 4, 1);
        let qvae = AutoencoderKl::from_weights(qcfg, qweights, Dtype::Float32).unwrap();
        assert_eq!(qvae.config().shift_factor, Some(0.1));
        let qz = qvae.encode_mode(&input).unwrap();
        qz.eval();
        assert_eq!(qz.shape(), &[1, 8, 8, 4]);
        let qrecon = qvae.decode(&qz).unwrap();
        qrecon.eval();
        assert!(qrecon.as_slice::<f32>().iter().any(|v| v.abs() > 1e-4));
    }

    #[test]
    fn reject_missing_and_unexpected_vae_weights() {
        let cfg = AutoencoderKlConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![8, 16],
            layers_per_block: 1,
            norm_num_groups: 4,
            scaling_factor: 0.5,
            shift_factor: None,
            mid_block_add_attention: true,
            use_quant_conv: false,
            use_post_quant_conv: false,
            act_fn: "silu".to_string(),
        };
        let mut extra = synthetic_tiny_vae_weights(&cfg);
        extra.insert("stray.weight".to_string(), Array::zeros_f32(&[1]));
        let err = AutoencoderKl::from_weights(cfg.clone(), extra, Dtype::Float32).unwrap_err();
        assert!(matches!(err, ImageError::WeightLoad(_)));

        let mut missing = synthetic_tiny_vae_weights(&cfg);
        missing.remove("decoder.conv_out.weight");
        let err = AutoencoderKl::from_weights(cfg, missing, Dtype::Float32).unwrap_err();
        assert!(matches!(err, ImageError::WeightLoad(_)));
    }

    #[test]
    fn tiled_vae_and_save_reload_match_untiled() {
        let cfg = AutoencoderKlConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![8, 16],
            layers_per_block: 1,
            norm_num_groups: 4,
            scaling_factor: 0.5,
            shift_factor: None,
            mid_block_add_attention: true,
            use_quant_conv: false,
            use_post_quant_conv: false,
            act_fn: "silu".to_string(),
        };
        let weights = synthetic_tiny_vae_weights(&cfg);
        let vae = AutoencoderKl::from_weights(cfg, weights, Dtype::Float32).unwrap();

        let x_data: Vec<f32> = (0..(16 * 16 * 3))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
            .collect();
        let x = Array::from_f32_slice(&x_data, &[1, 16, 16, 3]);

        let z_full = vae.encode_mode(&x).unwrap();
        let z_single_tile = vae.encode_mode_tiled(&x, 16, 0).unwrap();
        let z_tiled = vae.encode_mode_tiled(&x, 8, 4).unwrap();
        z_full.eval();
        z_single_tile.eval();
        z_tiled.eval();
        assert_eq!(z_full.shape(), z_tiled.shape());
        assert!(z_tiled.as_slice::<f32>().iter().all(|v| v.is_finite()));
        assert!(z_tiled.as_slice::<f32>().iter().any(|v| v.abs() > 1e-4));
        let z_exact_diff = z_full
            .as_slice::<f32>()
            .iter()
            .zip(z_single_tile.as_slice::<f32>().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            z_exact_diff < 1e-4,
            "single-tile encode must match untiled encode: {z_exact_diff}"
        );

        let d_full = vae.decode(&z_full).unwrap();
        let d_single_tile = vae.decode_tiled(&z_full, 8, 0).unwrap();
        let d_tiled = vae.decode_tiled(&z_full, 4, 2).unwrap();
        d_full.eval();
        d_single_tile.eval();
        d_tiled.eval();
        assert_eq!(d_full.shape(), d_tiled.shape());
        assert!(d_tiled.as_slice::<f32>().iter().any(|v| v.abs() > 1e-4));
        let d_exact_diff = d_full
            .as_slice::<f32>()
            .iter()
            .zip(d_single_tile.as_slice::<f32>().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            d_exact_diff < 1e-4,
            "single-tile decode must match untiled decode: {d_exact_diff}"
        );

        let tmp = tempfile::tempdir().unwrap();
        vae.save_to_dir(tmp.path()).unwrap();
        let reloaded = AutoencoderKl::from_dir(tmp.path(), Dtype::Float32).unwrap();
        let d_reloaded = reloaded.decode(&z_full).unwrap();
        d_reloaded.eval();
        assert!(d_reloaded.as_slice::<f32>().iter().any(|v| v.abs() > 1e-4));
        let max_err = d_full
            .as_slice::<f32>()
            .iter()
            .zip(d_reloaded.as_slice::<f32>().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "save/reload mismatch: {max_err}");
    }
}
