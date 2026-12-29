//! Pixtral vision tower (2D RoPE, variable aspect ratio) and Mistral 3
//! patch-merge multimodal projector.
//!
//! Ported from Hugging Face `transformers`' `PixtralVisionModel` and
//! `Mistral3MultiModalProjector`:
//! - **Patch embedding**: bias-free `Conv2d` (`kernel = stride = patch_size`)
//!   supporting arbitrary `(H, W)` aspect ratios.
//! - **2D RoPE**: row/column meshgrid rotary frequencies generated dynamically
//!   for each image's `(H_p, W_p)` patch grid.
//! - **Encoder**: pre-RMSNorm bidirectional self-attention (block-diagonal
//!   across multi-image batches) + SwiGLU MLP.
//! - **Mistral 3 projector**: optional `spatial_merge_size x spatial_merge_size`
//!   patch merger (`Mistral3PatchMerger`) + RMSNorm + 2-layer bias-free GELU
//!   projector (`linear_1 -> gelu -> linear_2`).

use std::collections::HashMap;

use pmetal_runtime::compat::{Array, Dtype, Exception, Module, nn, ops};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{AttentionMaskType, FusedAttentionConfig, fused_sdpa};
use serde::{Deserialize, Serialize};

use super::siglip_vision::{ensure_nhwc, load_conv2d};
use super::utils::{LoadReport, gelu_erf, load_linear, load_param};

fn default_hidden_size() -> i32 {
    1024
}
fn default_intermediate_size() -> i32 {
    4096
}
fn default_num_hidden_layers() -> i32 {
    24
}
fn default_num_attention_heads() -> i32 {
    16
}
fn default_num_channels() -> i32 {
    3
}
fn default_image_size() -> i32 {
    1024
}
fn default_patch_size() -> i32 {
    16
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_spatial_merge_size() -> i32 {
    1
}

/// Configuration for the Pixtral vision encoder (`vision_config`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PixtralVisionConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    #[serde(default = "default_num_channels")]
    pub num_channels: i32,
    #[serde(default = "default_image_size")]
    pub image_size: i32,
    #[serde(default = "default_patch_size")]
    pub patch_size: i32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Patch spatial merge factor (2 on Mistral 3 / Small 3.1/3.2, 1 on plain Pixtral).
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: i32,
}

impl Default for PixtralVisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_channels: default_num_channels(),
            image_size: default_image_size(),
            patch_size: default_patch_size(),
            rope_theta: default_rope_theta(),
            rms_norm_eps: default_rms_norm_eps(),
            spatial_merge_size: default_spatial_merge_size(),
        }
    }
}

impl PixtralVisionConfig {
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_attention_heads
    }

    pub fn validate(&self) -> Result<(), Exception> {
        if self.patch_size <= 0 {
            return Err(Exception::custom(
                "PixtralVisionConfig: patch_size must be positive",
            ));
        }
        if self.num_attention_heads <= 0
            || self.hidden_size <= 0
            || self.hidden_size % self.num_attention_heads != 0
        {
            return Err(Exception::custom(format!(
                "PixtralVisionConfig: hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if self.head_dim() % 4 != 0 {
            return Err(Exception::custom(format!(
                "PixtralVisionConfig: head_dim ({}) must be divisible by 4 for 2D RoPE",
                self.head_dim()
            )));
        }
        if self.spatial_merge_size <= 0 {
            return Err(Exception::custom(
                "PixtralVisionConfig: spatial_merge_size must be positive",
            ));
        }
        Ok(())
    }
}

/// Compute 2D RoPE `(cos, sin)` tables `[1, 1, total_patches, head_dim / 2]` for
/// a list of variable-aspect-ratio `(height_patches, width_patches)` grids.
///
/// Mirrors HF `PixtralRotaryEmbedding`: even frequency bands rotate by row
/// coordinate `h`, odd frequency bands rotate by column coordinate `w`.
fn build_pixtral_2d_rope(
    grids: &[(usize, usize)],
    head_dim: i32,
    rope_theta: f32,
) -> (Array, Array) {
    let half = (head_dim / 2) as usize;
    let total: usize = grids.iter().map(|(h, w)| h * w).sum();
    let freqs: Vec<f32> = (0..half)
        .map(|i| {
            let exp = (2 * i) as f32 / head_dim as f32;
            1.0 / rope_theta.powf(exp)
        })
        .collect();
    let mut cos_data = Vec::with_capacity(total * half);
    let mut sin_data = Vec::with_capacity(total * half);
    for &(gh, gw) in grids {
        for r in 0..gh {
            for c in 0..gw {
                for (k, &f) in freqs.iter().enumerate() {
                    let coord = if k % 2 == 0 { r as f32 } else { c as f32 };
                    let angle = coord * f;
                    cos_data.push(angle.cos());
                    sin_data.push(angle.sin());
                }
            }
        }
    }
    (
        Array::from_f32_slice(&cos_data, &[1, 1, total as i32, half as i32]),
        Array::from_f32_slice(&sin_data, &[1, 1, total as i32, half as i32]),
    )
}

/// Apply 2D interleaved complex RoPE to `[B, H, L, D]`.
fn apply_pixtral_rope(x: &Array, cos: &Array, sin: &Array) -> Array {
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

/// Block-diagonal bidirectional attention mask across concatenated images.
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

/// Pixtral multi-head self-attention with 2D RoPE (bias-free).
#[derive(Debug, Clone)]
pub struct PixtralAttention {
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub o_proj: nn::Linear,
    pub num_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
}
impl_module_params!(PixtralAttention; q_proj, k_proj, v_proj, o_proj);

impl PixtralAttention {
    pub fn new(config: &PixtralVisionConfig) -> Result<Self, Exception> {
        let h = config.hidden_size;
        let build = || nn::LinearBuilder::new(h, h).bias(false).build();
        let head_dim = config.head_dim();
        Ok(Self {
            q_proj: build()?,
            k_proj: build()?,
            v_proj: build()?,
            o_proj: build()?,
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
        let q = Module::forward(&mut self.q_proj, x)?
            .reshape(&[b, l, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let k = Module::forward(&mut self.k_proj, x)?
            .reshape(&[b, l, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = Module::forward(&mut self.v_proj, x)?
            .reshape(&[b, l, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let q = apply_pixtral_rope(&q, cos, sin);
        let k = apply_pixtral_rope(&k, cos, sin);
        let attn_cfg = FusedAttentionConfig::new(self.num_heads, self.num_heads, self.head_dim)
            .with_scale(self.scale)
            .with_mask_type(AttentionMaskType::None);
        let out = fused_sdpa(&q, &k, &v, &attn_cfg, mask)?
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, l, self.num_heads * self.head_dim]);
        Module::forward(&mut self.o_proj, &out)
    }
}

/// Pixtral SwiGLU feed-forward MLP (bias-free).
#[derive(Debug, Clone)]
pub struct PixtralMLP {
    pub gate_proj: nn::Linear,
    pub up_proj: nn::Linear,
    pub down_proj: nn::Linear,
}
impl_module_params!(PixtralMLP; gate_proj, up_proj, down_proj);

impl PixtralMLP {
    pub fn new(config: &PixtralVisionConfig) -> Result<Self, Exception> {
        Ok(Self {
            gate_proj: nn::LinearBuilder::new(config.hidden_size, config.intermediate_size)
                .bias(false)
                .build()?,
            up_proj: nn::LinearBuilder::new(config.hidden_size, config.intermediate_size)
                .bias(false)
                .build()?,
            down_proj: nn::LinearBuilder::new(config.intermediate_size, config.hidden_size)
                .bias(false)
                .build()?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let gate = nn::silu(&Module::forward(&mut self.gate_proj, x)?);
        let up = Module::forward(&mut self.up_proj, x)?;
        Module::forward(&mut self.down_proj, &gate.multiply(&up))
    }
}

/// Single Pixtral vision transformer block.
#[derive(Debug, Clone)]
pub struct PixtralAttentionLayer {
    pub attention_norm: nn::RmsNorm,
    pub attention: PixtralAttention,
    pub ffn_norm: nn::RmsNorm,
    pub feed_forward: PixtralMLP,
}
impl_module_params!(PixtralAttentionLayer; attention_norm, attention, ffn_norm, feed_forward);

impl PixtralAttentionLayer {
    pub fn new(config: &PixtralVisionConfig) -> Result<Self, Exception> {
        let norm = || {
            nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()
        };
        Ok(Self {
            attention_norm: norm()?,
            attention: PixtralAttention::new(config)?,
            ffn_norm: norm()?,
            feed_forward: PixtralMLP::new(config)?,
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, Exception> {
        let h = Module::forward(&mut self.attention_norm, x)?;
        let h = self.attention.forward(&h, cos, sin, mask)?;
        let x = x.add(&h);
        let h = Module::forward(&mut self.ffn_norm, &x)?;
        let h = self.feed_forward.forward(&h)?;
        Ok(x.add(&h))
    }
}

/// Layer container matching checkpoint path `vision_tower.transformer.layers.*`.
#[derive(Debug, Clone)]
pub struct PixtralTransformer {
    pub layers: Vec<PixtralAttentionLayer>,
}
impl_module_params!(PixtralTransformer; layers);

/// Encoded variable-aspect-ratio image features and their `(H_p, W_p)` patch grids.
pub type PixtralVisionOutput = (Vec<Array>, Vec<(usize, usize)>);

/// Variable-aspect-ratio Pixtral vision encoder (`vision_tower.*`).
#[derive(Debug, Clone)]
pub struct PixtralVisionModel {
    pub config: PixtralVisionConfig,
    pub patch_conv: nn::Conv2d,
    pub ln_pre: nn::RmsNorm,
    pub transformer: PixtralTransformer,
}
impl_module_params!(PixtralVisionModel; patch_conv, ln_pre, transformer);

impl PixtralVisionModel {
    pub fn new(config: PixtralVisionConfig) -> Result<Self, Exception> {
        config.validate()?;
        let patch_conv =
            nn::Conv2dBuilder::new(config.num_channels, config.hidden_size, config.patch_size)
                .stride(config.patch_size)
                .bias(false)
                .build()?;
        let ln_pre = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let layers = (0..config.num_hidden_layers)
            .map(|_| PixtralAttentionLayer::new(&config))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            patch_conv,
            ln_pre,
            transformer: PixtralTransformer { layers },
            config,
        })
    }

    /// Encode a slice of variable-aspect-ratio images (each `[1, C, H, W]`,
    /// `[1, H, W, C]`, or `[C, H, W]`), returning one `[H_p * W_p, hidden]`
    /// tensor per image plus its `(H_p, W_p)` patch grid size.
    pub fn forward_images(&mut self, images: &[Array]) -> Result<PixtralVisionOutput, Exception> {
        if images.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut flat_patches = Vec::with_capacity(images.len());
        let mut grids = Vec::with_capacity(images.len());
        let mut lengths = Vec::with_capacity(images.len());
        for img in images {
            let batched = if img.ndim() == 3 {
                img.reshape(&[1, img.dim(0), img.dim(1), img.dim(2)])
            } else {
                img.clone()
            };
            let nhwc = ensure_nhwc(&batched, self.config.num_channels)?;
            let h = nhwc.dim(1);
            let w = nhwc.dim(2);
            if h % self.config.patch_size != 0 || w % self.config.patch_size != 0 {
                return Err(Exception::custom(format!(
                    "PixtralVisionModel: image {h}x{w} is not divisible by patch_size={}",
                    self.config.patch_size
                )));
            }
            let p = Module::forward(&mut self.patch_conv, &nhwc)?;
            let gh = p.dim(1) as usize;
            let gw = p.dim(2) as usize;
            let c = p.dim(3);
            let len = gh * gw;
            flat_patches.push(p.reshape(&[1, len as i32, c]));
            grids.push((gh, gw));
            lengths.push(len);
        }
        let refs: Vec<&Array> = flat_patches.iter().collect();
        let mut x = ops::concatenate_axis(&refs, 1);
        x = Module::forward(&mut self.ln_pre, &x)?;
        let (cos, sin) =
            build_pixtral_2d_rope(&grids, self.config.head_dim(), self.config.rope_theta);
        let mask = build_block_diag_mask(&lengths).map(|m| m.as_dtype(x.dtype_raw()));
        for layer in &mut self.transformer.layers {
            x = layer.forward(&x, &cos, &sin, mask.as_ref())?;
        }
        let mut outputs = Vec::with_capacity(lengths.len());
        let mut offset = 0i32;
        for len in lengths {
            let len_i = len as i32;
            outputs.push(ops::slice_axis(&x, 1, offset, offset + len_i).squeeze_axes(&[0]));
            offset += len_i;
        }
        Ok((outputs, grids))
    }

    /// Encode a single batched image tensor `[B, C, H, W]` (or NHWC).
    pub fn forward(&mut self, pixel_values: &Array) -> Result<PixtralVisionOutput, Exception> {
        let b = pixel_values.dim(0);
        let images: Vec<Array> = (0..b)
            .map(|i| ops::slice_axis(pixel_values, 0, i, i + 1))
            .collect();
        self.forward_images(&images)
    }

    /// Load Pixtral weights from `vision_tower.*` or `model.vision_tower.*`.
    pub fn load_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let prefix = ["vision_tower", "model.vision_tower"]
            .into_iter()
            .find(|p| weights.contains_key(&format!("{p}.patch_conv.weight")))
            .ok_or_else(|| Exception::custom("PixtralVisionModel: missing patch_conv.weight"))?;
        let mut report = LoadReport::default();
        load_conv2d(
            &mut self.patch_conv,
            weights,
            &format!("{prefix}.patch_conv"),
            self.config.num_channels,
            self.config.patch_size,
            &mut report,
        );
        load_param(
            &mut self.ln_pre.weight,
            weights,
            &format!("{prefix}.ln_pre.weight"),
            &mut report,
        );
        for (i, layer) in self.transformer.layers.iter_mut().enumerate() {
            let lp = format!("{prefix}.transformer.layers.{i}");
            load_param(
                &mut layer.attention_norm.weight,
                weights,
                &format!("{lp}.attention_norm.weight"),
                &mut report,
            );
            load_linear(
                &mut layer.attention.q_proj,
                weights,
                &format!("{lp}.attention.q_proj"),
                &mut report,
            );
            load_linear(
                &mut layer.attention.k_proj,
                weights,
                &format!("{lp}.attention.k_proj"),
                &mut report,
            );
            load_linear(
                &mut layer.attention.v_proj,
                weights,
                &format!("{lp}.attention.v_proj"),
                &mut report,
            );
            load_linear(
                &mut layer.attention.o_proj,
                weights,
                &format!("{lp}.attention.o_proj"),
                &mut report,
            );
            load_param(
                &mut layer.ffn_norm.weight,
                weights,
                &format!("{lp}.ffn_norm.weight"),
                &mut report,
            );
            load_linear(
                &mut layer.feed_forward.gate_proj,
                weights,
                &format!("{lp}.feed_forward.gate_proj"),
                &mut report,
            );
            load_linear(
                &mut layer.feed_forward.up_proj,
                weights,
                &format!("{lp}.feed_forward.up_proj"),
                &mut report,
            );
            load_linear(
                &mut layer.feed_forward.down_proj,
                weights,
                &format!("{lp}.feed_forward.down_proj"),
                &mut report,
            );
        }
        Ok(report)
    }
}

/// Spatial patch merger used by Mistral 3 (`spatial_merge_size = 2`).
#[derive(Debug, Clone)]
pub struct Mistral3PatchMerger {
    pub merging_layer: nn::Linear,
    pub spatial_merge_size: i32,
}
impl_module_params!(Mistral3PatchMerger; merging_layer);

impl Mistral3PatchMerger {
    pub fn new(vision_hidden_size: i32, spatial_merge_size: i32) -> Result<Self, Exception> {
        let in_dim = vision_hidden_size * spatial_merge_size * spatial_merge_size;
        Ok(Self {
            merging_layer: nn::LinearBuilder::new(in_dim, vision_hidden_size)
                .bias(false)
                .build()?,
            spatial_merge_size,
        })
    }

    pub fn forward(&mut self, features: &Array, grid: (usize, usize)) -> Result<Array, Exception> {
        let (gh, gw) = grid;
        let m = self.spatial_merge_size as usize;
        if gh % m != 0 || gw % m != 0 {
            return Err(Exception::custom(format!(
                "Mistral3PatchMerger: patch grid {gh}x{gw} is not divisible by spatial_merge_size={m}"
            )));
        }
        let c = features.dim(1);
        let oh = gh / m;
        let ow = gw / m;
        let merged = features
            .reshape(&[oh as i32, m as i32, ow as i32, m as i32, c])
            .transpose_axes(&[0, 2, 1, 3, 4])
            .reshape(&[(oh * ow) as i32, c * (m * m) as i32]);
        Module::forward(&mut self.merging_layer, &merged)
    }
}

/// Mistral 3 / Pixtral multimodal projector (`norm -> optional patch_merger -> linear_1 -> gelu -> linear_2`).
#[derive(Debug, Clone)]
pub struct Mistral3MultiModalProjector {
    pub norm: nn::RmsNorm,
    pub patch_merger: Option<Mistral3PatchMerger>,
    pub linear_1: nn::Linear,
    pub linear_2: nn::Linear,
}
impl_module_params!(Mistral3MultiModalProjector; norm, patch_merger, linear_1, linear_2);

impl Mistral3MultiModalProjector {
    pub fn new(
        vision_hidden_size: i32,
        text_hidden_size: i32,
        spatial_merge_size: i32,
        rms_norm_eps: f32,
    ) -> Result<Self, Exception> {
        let patch_merger = if spatial_merge_size > 1 {
            Some(Mistral3PatchMerger::new(
                vision_hidden_size,
                spatial_merge_size,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm: nn::RmsNormBuilder::new(vision_hidden_size)
                .eps(rms_norm_eps)
                .build()?,
            patch_merger,
            linear_1: nn::LinearBuilder::new(vision_hidden_size, text_hidden_size)
                .bias(false)
                .build()?,
            linear_2: nn::LinearBuilder::new(text_hidden_size, text_hidden_size)
                .bias(false)
                .build()?,
        })
    }

    /// Project a list of per-image features and their `(H_p, W_p)` grids,
    /// returning concatenated `[total_merged_tokens, text_hidden_size]`.
    pub fn forward_images(
        &mut self,
        image_features: &[Array],
        grids: &[(usize, usize)],
    ) -> Result<Array, Exception> {
        let mut projected = Vec::with_capacity(image_features.len());
        for (feats, &grid) in image_features.iter().zip(grids.iter()) {
            let normed = Module::forward(&mut self.norm, feats)?;
            let merged = if let Some(ref mut merger) = self.patch_merger {
                merger.forward(&normed, grid)?
            } else {
                normed
            };
            let h = gelu_erf(&Module::forward(&mut self.linear_1, &merged)?);
            projected.push(Module::forward(&mut self.linear_2, &h)?);
        }
        let refs: Vec<&Array> = projected.iter().collect();
        Ok(ops::concatenate_axis(&refs, 0))
    }

    pub fn load_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let prefix = ["multi_modal_projector", "model.multi_modal_projector"]
            .into_iter()
            .find(|p| weights.contains_key(&format!("{p}.linear_1.weight")))
            .ok_or_else(|| {
                Exception::custom("Mistral3MultiModalProjector: missing linear_1.weight")
            })?;
        let mut report = LoadReport::default();
        load_param(
            &mut self.norm.weight,
            weights,
            &format!("{prefix}.norm.weight"),
            &mut report,
        );
        if let Some(ref mut merger) = self.patch_merger {
            load_linear(
                &mut merger.merging_layer,
                weights,
                &format!("{prefix}.patch_merger.merging_layer"),
                &mut report,
            );
        }
        load_linear(
            &mut self.linear_1,
            weights,
            &format!("{prefix}.linear_1"),
            &mut report,
        );
        load_linear(
            &mut self.linear_2,
            weights,
            &format!("{prefix}.linear_2"),
            &mut report,
        );
        Ok(report)
    }
}

/// Text key sanitizer for Mistral 3 / Pixtral wrappers (`language_model.*`).
pub fn sanitize_mistral3_key(key: &str) -> Option<String> {
    if key.starts_with("vision_tower.")
        || key.starts_with("model.vision_tower.")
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
