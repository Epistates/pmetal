//! MoonViT / MoonViT3D vision tower and multimodal projector (Kimi-VL, Kimi-K2.5, Kimi-K3).
//!
//! Ported from Hugging Face / Moonshot `MoonViTVisionModel` and
//! `KimiVLMultiModalProjector`:
//! - **Patch embedding**: biased `Conv2d` (`kernel = stride = patch_size`)
//!   supporting arbitrary variable-aspect-ratio images and 3D video frames.
//! - **Learned positional embeddings**: 2D grid `[init_pos_emb_height,
//!   init_pos_emb_width, hidden_size]` bilinearly interpolated in float32 to
//!   each image's `(H_p, W_p)` patch grid, plus optional 1D temporal embedding
//!   `[init_pos_emb_time, hidden_size]` for MoonViT3D video clips.
//! - **Axial 2D RoPE**: row and column rotary frequencies across head quarters
//!   (`head_dim % 4 == 0`).
//! - **Encoder**: pre-LayerNorm bidirectional self-attention (block-diagonal
//!   across packed multi-image/video sequences via `grid_thw`) + GELU MLP,
//!   followed by `final_layernorm`.
//! - **Patch merger & projector**: `pre_norm -> spatial merge (merge_kernel_size)
//!   -> linear_1 -> GELU -> linear_2` projecting into `text_hidden_size`.

use std::collections::HashMap;

use pmetal_runtime::compat::{Array, Dtype, Exception, Module, Param, nn, ops};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{AttentionMaskType, FusedAttentionConfig, fused_sdpa};
use serde::{Deserialize, Serialize};

use super::siglip_vision::{ensure_nhwc, load_conv2d};
use super::utils::{LoadReport, gelu_erf, load_layer_norm, load_linear, load_param};

fn default_patch_size() -> i32 {
    14
}
fn default_init_pos_emb_height() -> i32 {
    64
}
fn default_init_pos_emb_width() -> i32 {
    64
}
fn default_num_attention_heads() -> i32 {
    16
}
fn default_num_hidden_layers() -> i32 {
    27
}
fn default_hidden_size() -> i32 {
    1152
}
fn default_intermediate_size() -> i32 {
    4304
}
fn default_in_channels() -> i32 {
    3
}
fn default_merge_kernel_size() -> [i32; 2] {
    [2, 2]
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_layer_norm_eps() -> f32 {
    1e-5
}
fn default_text_hidden_size() -> i32 {
    4096
}

/// Configuration for the MoonViT / MoonViT3D vision tower (`vision_config`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoonViTConfig {
    /// Side length of a square spatial patch in pixels.
    #[serde(default = "default_patch_size")]
    pub patch_size: i32,
    /// Height of the initial learned 2D positional embedding table.
    #[serde(default = "default_init_pos_emb_height")]
    pub init_pos_emb_height: i32,
    /// Width of the initial learned 2D positional embedding table.
    #[serde(default = "default_init_pos_emb_width")]
    pub init_pos_emb_width: i32,
    /// Optional length of the learned 1D temporal positional embedding table
    /// (enabled for MoonViT3D video inputs).
    #[serde(default)]
    pub init_pos_emb_time: Option<i32>,
    /// Number of bidirectional attention heads.
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    /// Number of encoder layers.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    /// Vision encoder hidden dimension.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// Encoder MLP intermediate dimension.
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    /// Number of input image channels (RGB = 3).
    #[serde(default = "default_in_channels")]
    pub in_channels: i32,
    /// Spatial merge kernel `[merge_h, merge_w]` in the patch merger.
    #[serde(default = "default_merge_kernel_size")]
    pub merge_kernel_size: [i32; 2],
    /// Base frequency for axial 2D RoPE.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// LayerNorm epsilon.
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f32,
    /// Output projection dimension matching the text model's `hidden_size`.
    #[serde(alias = "out_hidden_size", default = "default_text_hidden_size")]
    pub text_hidden_size: i32,
}

impl Default for MoonViTConfig {
    fn default() -> Self {
        Self {
            patch_size: default_patch_size(),
            init_pos_emb_height: default_init_pos_emb_height(),
            init_pos_emb_width: default_init_pos_emb_width(),
            init_pos_emb_time: None,
            num_attention_heads: default_num_attention_heads(),
            num_hidden_layers: default_num_hidden_layers(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            in_channels: default_in_channels(),
            merge_kernel_size: default_merge_kernel_size(),
            rope_theta: default_rope_theta(),
            layer_norm_eps: default_layer_norm_eps(),
            text_hidden_size: default_text_hidden_size(),
        }
    }
}

impl MoonViTConfig {
    /// Per-head attention dimension.
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_attention_heads
    }

    /// Product of spatial merge factors (`merge_h * merge_w`).
    pub fn merge_factor(&self) -> i32 {
        self.merge_kernel_size[0] * self.merge_kernel_size[1]
    }

    /// Parse a `MoonViTConfig` from a JSON value (optionally overriding
    /// `text_hidden_size` from the parent text config).
    pub fn from_config_value(
        value: &serde_json::Value,
        text_hidden_size: Option<i32>,
    ) -> Result<Self, Exception> {
        let mut cfg: Self = serde_json::from_value(value.clone())
            .map_err(|e| Exception::custom(format!("MoonViTConfig: {e}")))?;
        if let Some(h) = text_hidden_size {
            cfg.text_hidden_size = h;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate geometry and divisibility invariants.
    pub fn validate(&self) -> Result<(), Exception> {
        if self.patch_size <= 0 {
            return Err(Exception::custom(
                "MoonViTConfig: patch_size must be positive",
            ));
        }
        if self.init_pos_emb_height <= 0 || self.init_pos_emb_width <= 0 {
            return Err(Exception::custom(
                "MoonViTConfig: init_pos_emb_height and init_pos_emb_width must be positive",
            ));
        }
        if let Some(t) = self.init_pos_emb_time
            && t <= 0
        {
            return Err(Exception::custom(
                "MoonViTConfig: init_pos_emb_time must be positive when set",
            ));
        }
        if self.num_attention_heads <= 0
            || self.hidden_size <= 0
            || self.hidden_size % self.num_attention_heads != 0
        {
            return Err(Exception::custom(format!(
                "MoonViTConfig: hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if self.head_dim() % 4 != 0 {
            return Err(Exception::custom(format!(
                "MoonViTConfig: head_dim ({}) must be divisible by 4 for axial 2D RoPE",
                self.head_dim()
            )));
        }
        if self.merge_kernel_size[0] <= 0 || self.merge_kernel_size[1] <= 0 {
            return Err(Exception::custom(
                "MoonViTConfig: merge_kernel_size entries must be positive",
            ));
        }
        Ok(())
    }
}

/// Bilinearly resample a learned 2D position table `[src_h, src_w, C]` to
/// `[dst_h * dst_w, C]` in float32 (`align_corners = false`, border-clamped).
fn bilinear_interpolate_2d(
    table: &Array,
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Result<Array, Exception> {
    let dtype = table.dtype_raw();
    let c = table.dim(2);
    if src_h == dst_h && src_w == dst_w {
        return Ok(table.reshape(&[(dst_h * dst_w) as i32, c]));
    }
    let flat_table = table
        .as_dtype(Dtype::Float32.as_i32())
        .reshape(&[(src_h * src_w) as i32, c]);

    let axis = |idx: usize, dst_len: usize, src_len: usize| -> ([usize; 2], [f32; 2]) {
        if src_len == 1 {
            return ([0, 0], [1.0, 0.0]);
        }
        let scale = src_len as f32 / dst_len as f32;
        let coord = ((idx as f32 + 0.5) * scale - 0.5).clamp(0.0, (src_len - 1) as f32);
        let lo = coord.floor() as usize;
        let hi = (lo + 1).min(src_len - 1);
        let w_hi = coord - lo as f32;
        let w_lo = 1.0 - w_hi;
        ([lo, hi], [w_lo, w_hi])
    };

    let n = dst_h * dst_w;
    let mut i00 = Vec::with_capacity(n);
    let mut i01 = Vec::with_capacity(n);
    let mut i10 = Vec::with_capacity(n);
    let mut i11 = Vec::with_capacity(n);
    let mut w00 = Vec::with_capacity(n);
    let mut w01 = Vec::with_capacity(n);
    let mut w10 = Vec::with_capacity(n);
    let mut w11 = Vec::with_capacity(n);

    for r in 0..dst_h {
        let ([r0, r1], [wr0, wr1]) = axis(r, dst_h, src_h);
        for col in 0..dst_w {
            let ([c0, c1], [wc0, wc1]) = axis(col, dst_w, src_w);
            i00.push((r0 * src_w + c0) as i32);
            i01.push((r0 * src_w + c1) as i32);
            i10.push((r1 * src_w + c0) as i32);
            i11.push((r1 * src_w + c1) as i32);
            w00.push(wr0 * wc0);
            w01.push(wr0 * wc1);
            w10.push(wr1 * wc0);
            w11.push(wr1 * wc1);
        }
    }

    let n_i = n as i32;
    let gather = |indices: &[i32], weights: &[f32]| -> Array {
        let idx = Array::from_i32_slice_shaped(indices, &[n_i]);
        let w = Array::from_f32_slice(weights, &[n_i, 1]);
        ops::take_axis(&flat_table, &idx, 0).multiply(&w)
    };
    let out = gather(&i00, &w00)
        .add(&gather(&i01, &w01))
        .add(&gather(&i10, &w10))
        .add(&gather(&i11, &w11));
    Ok(out.as_dtype(dtype))
}

/// Linearly resample a 1D temporal embedding table `[src_t, C]` to `[dst_t, C]`.
fn linear_interpolate_1d(table: &Array, src_t: usize, dst_t: usize) -> Result<Array, Exception> {
    let dtype = table.dtype_raw();
    if dst_t <= src_t {
        return Ok(ops::slice_axis(table, 0, 0, dst_t as i32));
    }
    let tf = table.as_dtype(Dtype::Float32.as_i32());
    let mut i0 = Vec::with_capacity(dst_t);
    let mut i1 = Vec::with_capacity(dst_t);
    let mut w0 = Vec::with_capacity(dst_t);
    let mut w1 = Vec::with_capacity(dst_t);
    for t in 0..dst_t {
        let coord = if src_t <= 1 {
            0.0
        } else {
            t as f32 * (src_t - 1) as f32 / (dst_t - 1) as f32
        };
        let lo = coord.floor() as usize;
        let hi = (lo + 1).min(src_t - 1);
        let wh = coord - lo as f32;
        i0.push(lo as i32);
        i1.push(hi as i32);
        w0.push(1.0 - wh);
        w1.push(wh);
    }
    let dst_i = dst_t as i32;
    let a = ops::take_axis(&tf, &Array::from_i32_slice_shaped(&i0, &[dst_i]), 0)
        .multiply(&Array::from_f32_slice(&w0, &[dst_i, 1]));
    let b = ops::take_axis(&tf, &Array::from_i32_slice_shaped(&i1, &[dst_i]), 0)
        .multiply(&Array::from_f32_slice(&w1, &[dst_i, 1]));
    Ok(a.add(&b).as_dtype(dtype))
}

/// Compute axial 2D RoPE `(cos, sin)` tables `[1, 1, total_patches, head_dim / 2]`
/// across packed `(T, H_p, W_p)` grids.
///
/// Even quarter of complex pairs rotates by row coordinate `r`, odd quarter by
/// column coordinate `c`. All temporal frames share the spatial coordinates of
/// their frame.
fn build_moonvit_axial_rope(
    grids: &[[usize; 3]],
    head_dim: i32,
    rope_theta: f32,
) -> (Array, Array) {
    let half = (head_dim / 2) as usize;
    let quarter = half / 2;
    let total: usize = grids.iter().map(|&[t, h, w]| t * h * w).sum();
    let freqs: Vec<f32> = (0..quarter)
        .map(|i| {
            let exp = (2 * i) as f32 / half as f32;
            1.0 / rope_theta.powf(exp)
        })
        .collect();

    let mut cos_data = Vec::with_capacity(total * half);
    let mut sin_data = Vec::with_capacity(total * half);
    for &[gt, gh, gw] in grids {
        for _t in 0..gt {
            for r in 0..gh {
                for c in 0..gw {
                    for &f in &freqs {
                        let a = r as f32 * f;
                        cos_data.push(a.cos());
                        sin_data.push(a.sin());
                    }
                    for &f in &freqs {
                        let a = c as f32 * f;
                        cos_data.push(a.cos());
                        sin_data.push(a.sin());
                    }
                }
            }
        }
    }
    (
        Array::from_f32_slice(&cos_data, &[1, 1, total as i32, half as i32]),
        Array::from_f32_slice(&sin_data, &[1, 1, total as i32, half as i32]),
    )
}

/// Apply interleaved complex axial 2D RoPE to `[B, H, L, D]`.
fn apply_axial_rope(x: &Array, cos: &Array, sin: &Array) -> Array {
    let dtype = x.dtype_raw();
    let xf = x.as_dtype(Dtype::Float32.as_i32());
    let b = xf.dim(0);
    let h = xf.dim(1);
    let l = xf.dim(2);
    let d = xf.dim(3);
    let pairs = xf.reshape(&[b, h, l, d / 2, 2]);
    let x0 = ops::slice_axis(&pairs, 4, 0, 1).squeeze_axes(&[4]);
    let x1 = ops::slice_axis(&pairs, 4, 1, 2).squeeze_axes(&[4]);
    let y0 = x0.multiply(cos).subtract(&x1.multiply(sin));
    let y1 = x0.multiply(sin).add(&x1.multiply(cos));
    ops::stack_axis(&[y0, y1], 4)
        .reshape(&[b, h, l, d])
        .as_dtype(dtype)
}

/// Build an additive block-diagonal bidirectional attention mask across packed
/// multi-image / multi-video sequences described by `grid_thw`.
fn build_block_diag_mask(lengths: &[usize]) -> Option<Array> {
    if lengths.len() <= 1 {
        return None;
    }
    let total: usize = lengths.iter().sum();
    let mut mask = vec![f32::NEG_INFINITY; total * total];
    let mut offset = 0usize;
    for &len in lengths {
        for i in offset..offset + len {
            for j in offset..offset + len {
                mask[i * total + j] = 0.0;
            }
        }
        offset += len;
    }
    Some(Array::from_f32_slice(
        &mask,
        &[1, 1, total as i32, total as i32],
    ))
}

/// Learned 2D spatial + optional 1D temporal positional embeddings for MoonViT.
#[derive(Debug, Clone)]
pub struct MoonViTLearned2DPosEmbed {
    /// Spatial table of shape `[init_pos_emb_height, init_pos_emb_width, hidden_size]`.
    pub weight: Param<Array>,
    /// Optional temporal table of shape `[init_pos_emb_time, hidden_size]`.
    pub time_weight: Param<Option<Array>>,
    pub init_height: usize,
    pub init_width: usize,
    pub init_time: Option<usize>,
}
impl_module_params!(MoonViTLearned2DPosEmbed; weight, time_weight);

impl MoonViTLearned2DPosEmbed {
    pub fn new(config: &MoonViTConfig) -> Result<Self, Exception> {
        let h = config.init_pos_emb_height as usize;
        let w = config.init_pos_emb_width as usize;
        let weight = pmetal_runtime::compat::random::normal(
            &[h as i32, w as i32, config.hidden_size],
            Dtype::Float32,
        )
        .multiply(&Array::from_f32(0.02));
        let time_weight = config.init_pos_emb_time.map(|t| {
            pmetal_runtime::compat::random::normal(&[t, config.hidden_size], Dtype::Float32)
                .multiply(&Array::from_f32(0.02))
        });
        Ok(Self {
            weight: Param::new(weight),
            time_weight: Param::new(time_weight),
            init_height: h,
            init_width: w,
            init_time: config.init_pos_emb_time.map(|t| t as usize),
        })
    }

    /// Interpolate positional embeddings for a single `[gt, gh, gw]` grid,
    /// returning `[gt * gh * gw, hidden_size]`.
    pub fn forward_grid(&self, grid: [usize; 3]) -> Result<Array, Exception> {
        let [gt, gh, gw] = grid;
        let spatial = bilinear_interpolate_2d(
            self.weight.as_ref(),
            self.init_height,
            self.init_width,
            gh,
            gw,
        )?;
        if gt == 1 && self.time_weight.value.is_none() {
            return Ok(spatial);
        }
        let spatial_len = (gh * gw) as i32;
        let hidden = spatial.dim(1);
        let tiled = ops::broadcast_to(
            &spatial.reshape(&[1, spatial_len, hidden]),
            &[gt as i32, spatial_len, hidden],
        );
        let out = if let Some(ref tw) = self.time_weight.value {
            let src_t = tw.dim(0) as usize;
            let t_emb = linear_interpolate_1d(tw, src_t, gt)?
                .as_dtype(tiled.dtype_raw())
                .reshape(&[gt as i32, 1, hidden]);
            tiled.add(&t_emb)
        } else {
            tiled
        };
        Ok(out.reshape(&[(gt * gh * gw) as i32, hidden]))
    }
}

/// MoonViT patch embedding (`Conv2d` + interpolated 2D/3D positional embeddings).
#[derive(Debug, Clone)]
pub struct MoonViTPatchEmbed {
    pub proj: nn::Conv2d,
    pub pos_emb: MoonViTLearned2DPosEmbed,
    pub in_channels: i32,
    pub patch_size: i32,
}
impl_module_params!(MoonViTPatchEmbed; proj, pos_emb);

impl MoonViTPatchEmbed {
    pub fn new(config: &MoonViTConfig) -> Result<Self, Exception> {
        let proj =
            nn::Conv2dBuilder::new(config.in_channels, config.hidden_size, config.patch_size)
                .stride(config.patch_size)
                .bias(true)
                .build()?;
        let pos_emb = MoonViTLearned2DPosEmbed::new(config)?;
        Ok(Self {
            proj,
            pos_emb,
            in_channels: config.in_channels,
            patch_size: config.patch_size,
        })
    }

    /// Embed a single image (`[1, C, H, W]` / `[C, H, W]` / NHWC) or video
    /// (`[T, C, H, W]` / `[1, T, C, H, W]` / `[T, H, W, C]`), returning
    /// `([T * H_p * W_p, hidden_size], [T, H_p, W_p])`.
    pub fn forward_media(&mut self, media: &Array) -> Result<(Array, [usize; 3]), Exception> {
        let frames = match media.ndim() {
            3 => media.reshape(&[1, media.dim(0), media.dim(1), media.dim(2)]),
            4 => media.clone(),
            5 if media.dim(0) == 1 => {
                media.reshape(&[media.dim(1), media.dim(2), media.dim(3), media.dim(4)])
            }
            other => {
                return Err(Exception::custom(format!(
                    "MoonViTPatchEmbed: expected 3D/4D image or [1, T, ...] video, got {other}D shape {:?}",
                    media.shape()
                )));
            }
        };
        let nhwc = ensure_nhwc(&frames, self.in_channels)?;
        let gt = nhwc.dim(0) as usize;
        let h = nhwc.dim(1);
        let w = nhwc.dim(2);
        if h % self.patch_size != 0 || w % self.patch_size != 0 {
            return Err(Exception::custom(format!(
                "MoonViTPatchEmbed: frame {h}x{w} is not divisible by patch_size={}",
                self.patch_size
            )));
        }
        let patches = Module::forward(&mut self.proj, &nhwc)?; // [T, H_p, W_p, C]
        let gh = patches.dim(1) as usize;
        let gw = patches.dim(2) as usize;
        let c = patches.dim(3);
        let flat = patches.reshape(&[(gt * gh * gw) as i32, c]);
        let pos = self
            .pos_emb
            .forward_grid([gt, gh, gw])?
            .as_dtype(flat.dtype_raw());
        Ok((flat.add(&pos), [gt, gh, gw]))
    }
}

/// MoonViT bidirectional multi-head self-attention with fused `wqkv` and axial 2D RoPE.
#[derive(Debug, Clone)]
pub struct MoonViTAttention {
    pub wqkv: nn::Linear,
    pub wo: nn::Linear,
    pub num_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
}
impl_module_params!(MoonViTAttention; wqkv, wo);

impl MoonViTAttention {
    pub fn new(config: &MoonViTConfig) -> Result<Self, Exception> {
        let h = config.hidden_size;
        let head_dim = config.head_dim();
        Ok(Self {
            wqkv: nn::LinearBuilder::new(h, h * 3).bias(true).build()?,
            wo: nn::LinearBuilder::new(h, h).bias(true).build()?,
            num_heads: config.num_attention_heads,
            head_dim,
            scale: (head_dim as f32).sqrt().recip(),
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, Exception> {
        let b = x.dim(0);
        let l = x.dim(1);
        let h = self.num_heads;
        let d = self.head_dim;
        let qkv = Module::forward(&mut self.wqkv, x)?.reshape(&[b, l, 3, h, d]);
        let q = ops::slice_axis(&qkv, 2, 0, 1)
            .squeeze_axes(&[2])
            .transpose_axes(&[0, 2, 1, 3]);
        let k = ops::slice_axis(&qkv, 2, 1, 2)
            .squeeze_axes(&[2])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = ops::slice_axis(&qkv, 2, 2, 3)
            .squeeze_axes(&[2])
            .transpose_axes(&[0, 2, 1, 3]);
        let q = apply_axial_rope(&q, cos, sin);
        let k = apply_axial_rope(&k, cos, sin);
        let attn_cfg = FusedAttentionConfig::new(h, h, d)
            .with_scale(self.scale)
            .with_mask_type(AttentionMaskType::None);
        let out = fused_sdpa(&q, &k, &v, &attn_cfg, mask)?
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, l, h * d]);
        Module::forward(&mut self.wo, &out)
    }
}

/// MoonViT GELU feed-forward MLP (`fc0 -> GELU -> fc1`).
#[derive(Debug, Clone)]
pub struct MoonViTMLP {
    pub fc0: nn::Linear,
    pub fc1: nn::Linear,
}
impl_module_params!(MoonViTMLP; fc0, fc1);

impl MoonViTMLP {
    pub fn new(config: &MoonViTConfig) -> Result<Self, Exception> {
        Ok(Self {
            fc0: nn::LinearBuilder::new(config.hidden_size, config.intermediate_size)
                .bias(true)
                .build()?,
            fc1: nn::LinearBuilder::new(config.intermediate_size, config.hidden_size)
                .bias(true)
                .build()?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let h = gelu_erf(&Module::forward(&mut self.fc0, x)?);
        Module::forward(&mut self.fc1, &h)
    }
}

/// Single pre-LayerNorm MoonViT encoder block.
#[derive(Debug, Clone)]
pub struct MoonViTEncoderLayer {
    pub norm0: nn::LayerNorm,
    pub self_attn: MoonViTAttention,
    pub norm1: nn::LayerNorm,
    pub mlp: MoonViTMLP,
}
impl_module_params!(MoonViTEncoderLayer; norm0, self_attn, norm1, mlp);

impl MoonViTEncoderLayer {
    pub fn new(config: &MoonViTConfig) -> Result<Self, Exception> {
        let norm = || {
            nn::LayerNormBuilder::new(config.hidden_size)
                .eps(config.layer_norm_eps)
                .build()
        };
        Ok(Self {
            norm0: norm()?,
            self_attn: MoonViTAttention::new(config)?,
            norm1: norm()?,
            mlp: MoonViTMLP::new(config)?,
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, Exception> {
        let h = Module::forward(&mut self.norm0, x)?;
        let h = self.self_attn.forward(&h, cos, sin, mask)?;
        let x = x.add(&h);
        let h = Module::forward(&mut self.norm1, &x)?;
        let h = self.mlp.forward(&h)?;
        Ok(x.add(&h))
    }
}

/// Encoder container matching checkpoint path `vision_tower.encoder.*`.
#[derive(Debug, Clone)]
pub struct MoonViTEncoder {
    pub blocks: Vec<MoonViTEncoderLayer>,
    pub final_layernorm: nn::LayerNorm,
}
impl_module_params!(MoonViTEncoder; blocks, final_layernorm);

/// Variable-aspect-ratio MoonViT / MoonViT3D output: per-item token features
/// `[T * H_p * W_p, hidden_size]` and their `[T, H_p, W_p]` grids.
pub type MoonViTVisionOutput = (Vec<Array>, Vec<[usize; 3]>);

/// MoonViT / MoonViT3D vision encoder (`vision_tower.*`).
#[derive(Debug, Clone)]
pub struct MoonViTVisionModel {
    pub config: MoonViTConfig,
    pub patch_embed: MoonViTPatchEmbed,
    pub encoder: MoonViTEncoder,
}
impl_module_params!(MoonViTVisionModel; patch_embed, encoder);

impl MoonViTVisionModel {
    pub fn new(config: MoonViTConfig) -> Result<Self, Exception> {
        config.validate()?;
        let patch_embed = MoonViTPatchEmbed::new(&config)?;
        let blocks = (0..config.num_hidden_layers)
            .map(|_| MoonViTEncoderLayer::new(&config))
            .collect::<Result<Vec<_>, _>>()?;
        let final_layernorm = nn::LayerNormBuilder::new(config.hidden_size)
            .eps(config.layer_norm_eps)
            .build()?;
        Ok(Self {
            config,
            patch_embed,
            encoder: MoonViTEncoder {
                blocks,
                final_layernorm,
            },
        })
    }

    /// Encode a packed patch sequence `[total_tokens, hidden_size]` (or `[1,
    /// total_tokens, hidden_size]`) using block-diagonal attention defined by
    /// `grid_thw`.
    pub fn forward_packed_embeddings(
        &mut self,
        tokens: &Array,
        grid_thw: &[[usize; 3]],
    ) -> Result<Array, Exception> {
        let lengths: Vec<usize> = grid_thw.iter().map(|&[t, h, w]| t * h * w).collect();
        let expected: usize = lengths.iter().sum();
        let hidden = self.config.hidden_size;
        let mut x = if tokens.ndim() == 2 {
            tokens.reshape(&[1, tokens.dim(0), tokens.dim(1)])
        } else {
            tokens.clone()
        };
        if x.dim(1) as usize != expected || x.dim(2) != hidden {
            return Err(Exception::custom(format!(
                "MoonViTVisionModel: packed tokens shape {:?} does not match grid_thw sum={expected}, hidden={hidden}",
                x.shape()
            )));
        }
        let (cos, sin) =
            build_moonvit_axial_rope(grid_thw, self.config.head_dim(), self.config.rope_theta);
        let mask = build_block_diag_mask(&lengths).map(|m| m.as_dtype(x.dtype_raw()));
        for block in &mut self.encoder.blocks {
            x = block.forward(&x, &cos, &sin, mask.as_ref())?;
        }
        let x = Module::forward(&mut self.encoder.final_layernorm, &x)?;
        Ok(x.squeeze_axes(&[0]))
    }

    /// Encode a list of variable-aspect-ratio images or 3D video clips with
    /// packed block-diagonal attention across items.
    pub fn forward_media(&mut self, items: &[Array]) -> Result<MoonViTVisionOutput, Exception> {
        if items.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut embedded = Vec::with_capacity(items.len());
        let mut grids = Vec::with_capacity(items.len());
        let mut lengths = Vec::with_capacity(items.len());
        for item in items {
            let (tok, grid) = self.patch_embed.forward_media(item)?;
            let len = grid[0] * grid[1] * grid[2];
            embedded.push(tok);
            grids.push(grid);
            lengths.push(len);
        }
        let refs: Vec<&Array> = embedded.iter().collect();
        let packed = ops::concatenate_axis(&refs, 0);
        let encoded = self.forward_packed_embeddings(&packed, &grids)?;
        let mut outputs = Vec::with_capacity(lengths.len());
        let mut offset = 0i32;
        for len in lengths {
            let len_i = len as i32;
            outputs.push(ops::slice_axis(&encoded, 0, offset, offset + len_i));
            offset += len_i;
        }
        Ok((outputs, grids))
    }

    /// Encode a slice of variable-aspect-ratio images (each `[1, C, H, W]`,
    /// `[C, H, W]`, or NHWC).
    pub fn forward_images(&mut self, images: &[Array]) -> Result<MoonViTVisionOutput, Exception> {
        self.forward_media(images)
    }

    /// Encode a slice of 3D video clips (each `[T, C, H, W]` or `[1, T, C, H, W]`).
    pub fn forward_videos(&mut self, videos: &[Array]) -> Result<MoonViTVisionOutput, Exception> {
        self.forward_media(videos)
    }

    /// Encode a batched 4D image tensor `[B, C, H, W]` (or NHWC).
    pub fn forward(&mut self, pixel_values: &Array) -> Result<MoonViTVisionOutput, Exception> {
        let b = pixel_values.dim(0);
        let images: Vec<Array> = (0..b)
            .map(|i| ops::slice_axis(pixel_values, 0, i, i + 1))
            .collect();
        self.forward_images(&images)
    }

    /// Load MoonViT weights from `vision_tower.*` or `model.vision_tower.*`.
    pub fn load_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let prefix = ["vision_tower", "model.vision_tower"]
            .into_iter()
            .find(|p| weights.contains_key(&format!("{p}.patch_embed.proj.weight")))
            .ok_or_else(|| {
                Exception::custom("MoonViTVisionModel: missing patch_embed.proj.weight")
            })?;
        let mut report = LoadReport::default();
        load_conv2d(
            &mut self.patch_embed.proj,
            weights,
            &format!("{prefix}.patch_embed.proj"),
            self.config.in_channels,
            self.config.patch_size,
            &mut report,
        );
        load_param(
            &mut self.patch_embed.pos_emb.weight,
            weights,
            &format!("{prefix}.patch_embed.pos_emb.weight"),
            &mut report,
        );
        if self.patch_embed.pos_emb.time_weight.value.is_some() {
            let tkey = format!("{prefix}.patch_embed.pos_emb.time_weight");
            if let Some(w) = weights.get(&tkey) {
                self.patch_embed.pos_emb.time_weight = Param::new(Some(w.clone()));
                report.loaded += 1;
            } else {
                report.skipped.push(tkey);
            }
        }
        for (i, block) in self.encoder.blocks.iter_mut().enumerate() {
            let bp = format!("{prefix}.encoder.blocks.{i}");
            load_layer_norm(
                &mut block.norm0,
                weights,
                &format!("{bp}.norm0"),
                &mut report,
            );
            load_linear(
                &mut block.self_attn.wqkv,
                weights,
                &format!("{bp}.self_attn.wqkv"),
                &mut report,
            );
            load_linear(
                &mut block.self_attn.wo,
                weights,
                &format!("{bp}.self_attn.wo"),
                &mut report,
            );
            load_layer_norm(
                &mut block.norm1,
                weights,
                &format!("{bp}.norm1"),
                &mut report,
            );
            load_linear(
                &mut block.mlp.fc0,
                weights,
                &format!("{bp}.mlp.fc0"),
                &mut report,
            );
            load_linear(
                &mut block.mlp.fc1,
                weights,
                &format!("{bp}.mlp.fc1"),
                &mut report,
            );
        }
        load_layer_norm(
            &mut self.encoder.final_layernorm,
            weights,
            &format!("{prefix}.encoder.final_layernorm"),
            &mut report,
        );
        Ok(report)
    }
}

/// Spatial patch merger with pre-LayerNorm and 2-layer GELU MLP
/// (`merge_kernel_size = [kh, kw]` -> `[T * (H_p/kh) * (W_p/kw), text_hidden_size]`).
#[derive(Debug, Clone)]
pub struct MoonViTPatchMerger {
    pub pre_norm: nn::LayerNorm,
    pub linear_1: nn::Linear,
    pub linear_2: nn::Linear,
    pub merge_kernel_size: [i32; 2],
}
impl_module_params!(MoonViTPatchMerger; pre_norm, linear_1, linear_2);

impl MoonViTPatchMerger {
    pub fn new(
        vision_hidden_size: i32,
        text_hidden_size: i32,
        merge_kernel_size: [i32; 2],
        layer_norm_eps: f32,
    ) -> Result<Self, Exception> {
        let merged_dim = vision_hidden_size * merge_kernel_size[0] * merge_kernel_size[1];
        Ok(Self {
            pre_norm: nn::LayerNormBuilder::new(vision_hidden_size)
                .eps(layer_norm_eps)
                .build()?,
            linear_1: nn::LinearBuilder::new(merged_dim, merged_dim)
                .bias(true)
                .build()?,
            linear_2: nn::LinearBuilder::new(merged_dim, text_hidden_size)
                .bias(true)
                .build()?,
            merge_kernel_size,
        })
    }

    /// Merge and project a single item's features `[T * H_p * W_p, C]` for grid
    /// `[T, H_p, W_p]`, returning `[T * (H_p/kh) * (W_p/kw), text_hidden_size]`.
    pub fn forward(&mut self, features: &Array, grid: [usize; 3]) -> Result<Array, Exception> {
        let [gt, gh, gw] = grid;
        let kh = self.merge_kernel_size[0] as usize;
        let kw = self.merge_kernel_size[1] as usize;
        if gh % kh != 0 || gw % kw != 0 {
            return Err(Exception::custom(format!(
                "MoonViTPatchMerger: spatial grid {gh}x{gw} is not divisible by merge_kernel_size=[{kh}, {kw}]"
            )));
        }
        let c = features.dim(1);
        let normed = Module::forward(&mut self.pre_norm, features)?;
        let oh = gh / kh;
        let ow = gw / kw;
        let merged = normed
            .reshape(&[gt as i32, oh as i32, kh as i32, ow as i32, kw as i32, c])
            .transpose_axes(&[0, 1, 3, 2, 4, 5])
            .reshape(&[(gt * oh * ow) as i32, c * (kh * kw) as i32]);
        let h = gelu_erf(&Module::forward(&mut self.linear_1, &merged)?);
        Module::forward(&mut self.linear_2, &h)
    }
}

/// Multimodal projector wrapping [`MoonViTPatchMerger`] and accepting both
/// `mm_projector.*` and `multi_modal_projector.*` checkpoint prefixes.
#[derive(Debug, Clone)]
pub struct MoonViTProjector {
    pub merger: MoonViTPatchMerger,
}
impl_module_params!(MoonViTProjector; merger);

impl MoonViTProjector {
    pub fn new(config: &MoonViTConfig, text_hidden_size: i32) -> Result<Self, Exception> {
        let merger = MoonViTPatchMerger::new(
            config.hidden_size,
            text_hidden_size,
            config.merge_kernel_size,
            config.layer_norm_eps,
        )?;
        Ok(Self { merger })
    }

    /// Project a slice of per-item features and `[T, H_p, W_p]` grids into a
    /// concatenated `[total_merged_tokens, text_hidden_size]` tensor.
    pub fn forward_images(
        &mut self,
        features: &[Array],
        grids: &[[usize; 3]],
    ) -> Result<Array, Exception> {
        if features.len() != grids.len() {
            return Err(Exception::custom(format!(
                "MoonViTProjector: features count ({}) != grids count ({})",
                features.len(),
                grids.len()
            )));
        }
        if features.is_empty() {
            return Err(Exception::custom(
                "MoonViTProjector: cannot project empty feature list",
            ));
        }
        let mut out = Vec::with_capacity(features.len());
        for (feat, &grid) in features.iter().zip(grids.iter()) {
            out.push(self.merger.forward(feat, grid)?);
        }
        let refs: Vec<&Array> = out.iter().collect();
        Ok(ops::concatenate_axis(&refs, 0))
    }

    /// Load projector weights from `mm_projector.*`, `multi_modal_projector.*`,
    /// or `model.{mm_projector,multi_modal_projector}.*`.
    pub fn load_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let prefix = [
            "mm_projector",
            "multi_modal_projector",
            "model.mm_projector",
            "model.multi_modal_projector",
        ]
        .into_iter()
        .find(|p| {
            weights.contains_key(&format!("{p}.linear_1.weight"))
                || weights.contains_key(&format!("{p}.proj.0.weight"))
        })
        .ok_or_else(|| {
            Exception::custom(
                "MoonViTProjector: missing mm_projector / multi_modal_projector weights",
            )
        })?;
        let mut report = LoadReport::default();
        load_layer_norm(
            &mut self.merger.pre_norm,
            weights,
            &format!("{prefix}.pre_norm"),
            &mut report,
        );
        if weights.contains_key(&format!("{prefix}.linear_1.weight")) {
            load_linear(
                &mut self.merger.linear_1,
                weights,
                &format!("{prefix}.linear_1"),
                &mut report,
            );
            load_linear(
                &mut self.merger.linear_2,
                weights,
                &format!("{prefix}.linear_2"),
                &mut report,
            );
        } else {
            load_linear(
                &mut self.merger.linear_1,
                weights,
                &format!("{prefix}.proj.0"),
                &mut report,
            );
            load_linear(
                &mut self.merger.linear_2,
                weights,
                &format!("{prefix}.proj.2"),
                &mut report,
            );
        }
        Ok(report)
    }
}

/// Sanitize a checkpoint key for MoonViT multimodal wrappers (`kimi_vl`,
/// `kimi_k25`, `kimi_k3`): drops vision/projector tensors and strips
/// `language_model.` prefix for text weights.
pub fn sanitize_moonvit_key(key: &str) -> Option<String> {
    if key.starts_with("vision_tower.")
        || key.starts_with("model.vision_tower.")
        || key.starts_with("mm_projector.")
        || key.starts_with("model.mm_projector.")
        || key.starts_with("multi_modal_projector.")
        || key.starts_with("model.multi_modal_projector.")
    {
        return None;
    }
    if let Some(rest) = key.strip_prefix("language_model.") {
        return Some(rest.to_string());
    }
    if let Some(rest) = key.strip_prefix("model.language_model.") {
        return Some(format!("model.{rest}"));
    }
    Some(key.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::random;
    use serial_test::serial;

    fn tiny_moonvit_config(init_pos_emb_time: Option<i32>) -> MoonViTConfig {
        MoonViTConfig {
            patch_size: 4,
            init_pos_emb_height: 4,
            init_pos_emb_width: 4,
            init_pos_emb_time,
            num_attention_heads: 4,
            num_hidden_layers: 2,
            hidden_size: 32,
            intermediate_size: 64,
            in_channels: 3,
            merge_kernel_size: [2, 2],
            rope_theta: 10_000.0,
            layer_norm_eps: 1e-5,
            text_hidden_size: 48,
        }
    }

    fn max_diff(a: &Array, b: &Array) -> f32 {
        let d = a.subtract(b).abs().max(None);
        d.eval();
        d.item::<f32>()
    }

    #[test]
    #[serial]
    fn test_moonvit_single_image_and_projector() {
        let cfg = tiny_moonvit_config(None);
        let mut tower = MoonViTVisionModel::new(cfg.clone()).unwrap();
        let mut proj = MoonViTProjector::new(&cfg, cfg.text_hidden_size).unwrap();

        let img = random::normal(&[1, 3, 16, 16], Dtype::Float32);
        let (feats, grids) = tower.forward_images(&[img]).unwrap();
        assert_eq!(grids, vec![[1, 4, 4]]);
        assert_eq!(feats[0].shape(), &[16, 32]);

        let merged = proj.forward_images(&feats, &grids).unwrap();
        merged.eval();
        assert_eq!(merged.shape(), &[4, 48]);
        assert!(merged.as_slice::<f32>().iter().all(|v| v.is_finite()));
    }

    #[test]
    #[serial]
    fn test_moonvit_variable_aspect_ratio() {
        let cfg = tiny_moonvit_config(None);
        let mut tower = MoonViTVisionModel::new(cfg.clone()).unwrap();
        let mut proj = MoonViTProjector::new(&cfg, cfg.text_hidden_size).unwrap();

        // Non-square larger-than-init (6x10 patches) and smaller-than-init (2x4 patches).
        let tall = random::normal(&[1, 3, 24, 40], Dtype::Float32);
        let small = random::normal(&[1, 3, 8, 16], Dtype::Float32);

        let (feats, grids) = tower.forward_images(&[tall, small]).unwrap();
        assert_eq!(grids, vec![[1, 6, 10], [1, 2, 4]]);
        assert_eq!(feats[0].shape(), &[60, 32]);
        assert_eq!(feats[1].shape(), &[8, 32]);

        let merged = proj.forward_images(&feats, &grids).unwrap();
        merged.eval();
        // (6/2)*(10/2) + (2/2)*(4/2) = 15 + 2 = 17
        assert_eq!(merged.shape(), &[17, 48]);
        assert!(merged.as_slice::<f32>().iter().all(|v| v.is_finite()));
    }

    #[test]
    #[serial]
    fn test_moonvit_multi_image_packed_block_diagonal_isolation() {
        let cfg = tiny_moonvit_config(None);
        let mut tower = MoonViTVisionModel::new(cfg).unwrap();

        let img_a = random::normal(&[1, 3, 8, 16], Dtype::Float32);
        let img_b1 = random::normal(&[1, 3, 16, 8], Dtype::Float32);
        let img_b2 = img_b1.multiply(&Array::from_f32(-3.0));

        let (out1, _) = tower.forward_images(&[img_a.clone(), img_b1]).unwrap();
        let (out2, _) = tower.forward_images(&[img_a.clone(), img_b2]).unwrap();
        let (solo_a, _) = tower.forward_images(&[img_a]).unwrap();

        assert!(
            max_diff(&out1[0], &out2[0]) < 1e-4,
            "packed block-diagonal attention leaked image B into image A"
        );
        assert!(
            max_diff(&out1[0], &solo_a[0]) < 1e-4,
            "packed image A differed from solo forward"
        );
    }

    #[test]
    #[serial]
    fn test_moonvit_3d_video_temporal_frames() {
        let cfg = tiny_moonvit_config(Some(8));
        let mut tower = MoonViTVisionModel::new(cfg.clone()).unwrap();
        let mut proj = MoonViTProjector::new(&cfg, cfg.text_hidden_size).unwrap();

        // Identical frame repeated across T=3 temporal steps: temporal pos embed
        // must distinguish frames.
        let frame = random::normal(&[1, 3, 8, 8], Dtype::Float32);
        let video = ops::concatenate_axis(&[&frame, &frame, &frame], 0); // [3, 3, 8, 8]
        let (feats, grids) = tower.forward_videos(&[video]).unwrap();
        assert_eq!(grids, vec![[3, 2, 2]]);
        assert_eq!(feats[0].shape(), &[12, 32]);

        let f0 = ops::slice_axis(&feats[0], 0, 0, 4);
        let f1 = ops::slice_axis(&feats[0], 0, 4, 8);
        assert!(
            max_diff(&f0, &f1) > 1e-4,
            "temporal positional embedding failed to distinguish identical frames"
        );

        let merged = proj.forward_images(&feats, &grids).unwrap();
        merged.eval();
        // 3 frames * (2/2)*(2/2) = 3 tokens
        assert_eq!(merged.shape(), &[3, 48]);
        assert!(merged.as_slice::<f32>().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_moonvit_key_sanitizer_and_config_json() {
        assert_eq!(
            sanitize_moonvit_key("vision_tower.patch_embed.proj.weight"),
            None
        );
        assert_eq!(sanitize_moonvit_key("mm_projector.linear_1.weight"), None);
        assert_eq!(
            sanitize_moonvit_key("multi_modal_projector.linear_1.weight"),
            None
        );
        assert_eq!(
            sanitize_moonvit_key("language_model.model.layers.0.self_attn.o_proj.weight"),
            Some("model.layers.0.self_attn.o_proj.weight".to_string())
        );

        let json = serde_json::json!({
            "patch_size": 14,
            "init_pos_emb_height": 64,
            "init_pos_emb_width": 64,
            "init_pos_emb_time": 4,
            "num_attention_heads": 16,
            "num_hidden_layers": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "merge_kernel_size": [2, 2]
        });
        let cfg = MoonViTConfig::from_config_value(&json, Some(7168)).unwrap();
        assert_eq!(cfg.text_hidden_size, 7168);
        assert_eq!(cfg.init_pos_emb_time, Some(4));
        assert_eq!(cfg.merge_factor(), 4);
    }
}
