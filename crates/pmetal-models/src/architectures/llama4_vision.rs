//! Llama 4 vision tower (tiled ViT + 2D RoPE + pixel-shuffle MLP adapter)
//! and multimodal projector.
//!
//! Matches Hugging Face `transformers`' `Llama4VisionModel` and
//! `Llama4MultiModalProjector`:
//! - **Patch embed** (`Llama4UnfoldConvolution`): unfolds RGB tiles into
//!   `[N_tiles, H_p * W_p, C * p^2]` and projects via a bias-free linear layer.
//! - **Class + positional embeddings**: appends learned `class_embedding` to the
//!   patch sequence and adds `positional_embedding_vlm`.
//! - **2D Rotary embedding**: interleaved complex pairs split between X/col and
//!   Y/row patch coordinates (CLS token remains unrotated).
//! - **Encoder**: pre-LayerNorm bidirectional attention + exact-GELU MLP.
//! - **Pixel-shuffle adapter**: drops CLS token, folds `(2x2)` patch blocks into
//!   `4 * C` channels, and projects through a 2-layer bias-free GELU MLP.
//! - **Multimodal projector**: linear projection into the text hidden width.
//!
//! Preprocessing delegates directly to
//! [`pmetal_data::image_processing::Llama4ImageProcessor`].

use std::collections::HashMap;

use pmetal_data::image_processing::{
    Llama4ImageBatch, Llama4ImageProcessor, Llama4ImageProcessorConfig,
};
use pmetal_runtime::compat::{Array, Dtype, Exception, Module, Param, nn, ops, random};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{AttentionMaskType, FusedAttentionConfig, fused_sdpa};
use serde::{Deserialize, Serialize};

use super::siglip_vision::ensure_nhwc;
use super::utils::{LoadReport, gelu_erf, load_layer_norm, load_linear, load_param};

fn default_hidden_size() -> i32 {
    1408
}
fn default_intermediate_size() -> i32 {
    5632
}
fn default_num_hidden_layers() -> i32 {
    34
}
fn default_num_attention_heads() -> i32 {
    16
}
fn default_num_channels() -> i32 {
    3
}
fn default_image_size() -> i32 {
    336
}
fn default_patch_size() -> i32 {
    14
}
fn default_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_projector_input_dim() -> i32 {
    4096
}
fn default_projector_output_dim() -> i32 {
    4096
}
fn default_pixel_shuffle_ratio() -> f32 {
    0.5
}

/// Configuration for the Llama 4 vision encoder (`vision_config`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Llama4VisionConfig {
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
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_projector_input_dim")]
    pub projector_input_dim: i32,
    #[serde(default = "default_projector_output_dim")]
    pub projector_output_dim: i32,
    #[serde(default = "default_pixel_shuffle_ratio")]
    pub pixel_shuffle_ratio: f32,
    #[serde(default)]
    pub multi_modal_projector_bias: bool,
}

impl Default for Llama4VisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_channels: default_num_channels(),
            image_size: default_image_size(),
            patch_size: default_patch_size(),
            norm_eps: default_norm_eps(),
            rope_theta: default_rope_theta(),
            projector_input_dim: default_projector_input_dim(),
            projector_output_dim: default_projector_output_dim(),
            pixel_shuffle_ratio: default_pixel_shuffle_ratio(),
            multi_modal_projector_bias: false,
        }
    }
}

impl Llama4VisionConfig {
    /// Patches per tile side (`image_size / patch_size`).
    pub fn patches_per_side(&self) -> i32 {
        self.image_size / self.patch_size
    }

    /// Number of patches per tile (excluding CLS token).
    pub fn num_patches(&self) -> i32 {
        let side = self.patches_per_side();
        side * side
    }

    /// Attention head dimension.
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_attention_heads
    }

    /// Spatial downsample factor induced by `pixel_shuffle_ratio` (e.g. `0.5 -> 2`).
    pub fn shuffle_factor(&self) -> i32 {
        (1.0 / self.pixel_shuffle_ratio).round() as i32
    }

    /// Output visual tokens per tile after pixel-shuffle downsampling.
    pub fn tokens_per_tile(&self) -> i32 {
        let side = self.patches_per_side() / self.shuffle_factor();
        side * side
    }

    /// Validate geometry constraints.
    pub fn validate(&self) -> Result<(), Exception> {
        if self.patch_size <= 0 || self.image_size <= 0 || self.image_size % self.patch_size != 0 {
            return Err(Exception::custom(format!(
                "Llama4VisionConfig: image_size ({}) must be a positive multiple of patch_size ({})",
                self.image_size, self.patch_size
            )));
        }
        if self.num_attention_heads <= 0
            || self.hidden_size <= 0
            || self.hidden_size % self.num_attention_heads != 0
        {
            return Err(Exception::custom(format!(
                "Llama4VisionConfig: hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        let head_dim = self.head_dim();
        if head_dim % 4 != 0 {
            return Err(Exception::custom(format!(
                "Llama4VisionConfig: head_dim ({head_dim}) must be divisible by 4 for 2D RoPE"
            )));
        }
        let factor = self.shuffle_factor();
        let side = self.patches_per_side();
        if factor <= 0 || side % factor != 0 {
            return Err(Exception::custom(format!(
                "Llama4VisionConfig: patches_per_side ({side}) must be divisible by shuffle_factor ({factor})"
            )));
        }
        Ok(())
    }
}

/// Precompute 2D RoPE `(cos, sin)` tables `[num_patches + 1, head_dim / 2]`
/// for patch positions plus an unrotated trailing CLS token.
fn build_2d_rope_tables(patches_per_side: i32, head_dim: i32, rope_theta: f32) -> (Array, Array) {
    let half = (head_dim / 2) as usize;
    let quarter = half / 2;
    let side = patches_per_side as usize;
    let seq_len = side * side + 1;
    let mut freqs = Vec::with_capacity(quarter);
    for i in 0..quarter {
        let exp = (2 * i) as f32 / half as f32;
        freqs.push(1.0 / rope_theta.powf(exp));
    }
    let mut cos_data = vec![1.0f32; seq_len * half];
    let mut sin_data = vec![0.0f32; seq_len * half];
    for r in 0..side {
        for c in 0..side {
            let token_idx = r * side + c;
            let row_off = token_idx * half;
            for (k, &f) in freqs.iter().enumerate() {
                let ax = c as f32 * f;
                let ay = r as f32 * f;
                cos_data[row_off + k] = ax.cos();
                sin_data[row_off + k] = ax.sin();
                cos_data[row_off + quarter + k] = ay.cos();
                sin_data[row_off + quarter + k] = ay.sin();
            }
        }
    }
    let cos = Array::from_f32_slice(&cos_data, &[1, 1, seq_len as i32, half as i32]);
    let sin = Array::from_f32_slice(&sin_data, &[1, 1, seq_len as i32, half as i32]);
    (cos, sin)
}

/// Apply 2D interleaved complex RoPE to `[B, H, L, D]`.
fn apply_2d_rope(x: &Array, cos: &Array, sin: &Array) -> Array {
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
    let out = ops::stack_axis(&[y0, y1], 4).reshape(&[b, h, l, d]);
    out.as_dtype(dtype)
}

/// Patch unfold + linear embedding (`Llama4UnfoldConvolution`).
#[derive(Debug, Clone)]
pub struct Llama4UnfoldConvolution {
    pub linear: nn::Linear,
    pub patch_size: i32,
    pub num_channels: i32,
}
impl_module_params!(Llama4UnfoldConvolution; linear);

impl Llama4UnfoldConvolution {
    pub fn new(config: &Llama4VisionConfig) -> Result<Self, Exception> {
        let patch_dim = config.num_channels * config.patch_size * config.patch_size;
        Ok(Self {
            linear: nn::LinearBuilder::new(patch_dim, config.hidden_size)
                .bias(false)
                .build()?,
            patch_size: config.patch_size,
            num_channels: config.num_channels,
        })
    }

    pub fn forward(&mut self, pixel_values: &Array) -> Result<Array, Exception> {
        let nhwc = ensure_nhwc(pixel_values, self.num_channels)?;
        let n = nhwc.dim(0);
        let h = nhwc.dim(1);
        let w = nhwc.dim(2);
        let c = nhwc.dim(3);
        let p = self.patch_size;
        if h % p != 0 || w % p != 0 {
            return Err(Exception::custom(format!(
                "Llama4UnfoldConvolution: tile {h}x{w} is not divisible by patch_size={p}"
            )));
        }
        let gh = h / p;
        let gw = w / p;
        // Extract non-overlapping p x p patches in CHW order per patch to match
        // PyTorch `nn.Unfold` layout: [N, gh * gw, C * p * p].
        let patches = nhwc
            .reshape(&[n, gh, p, gw, p, c])
            .transpose_axes(&[0, 1, 3, 5, 2, 4])
            .reshape(&[n, gh * gw, c * p * p]);
        Module::forward(&mut self.linear, &patches)
    }
}

/// Bidirectional attention with 2D RoPE for Llama 4 Vision.
#[derive(Debug, Clone)]
pub struct Llama4VisionAttention {
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub o_proj: nn::Linear,
    pub num_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
}
impl_module_params!(Llama4VisionAttention; q_proj, k_proj, v_proj, o_proj);

impl Llama4VisionAttention {
    pub fn new(config: &Llama4VisionConfig) -> Result<Self, Exception> {
        let h = config.hidden_size;
        let build = || nn::LinearBuilder::new(h, h).bias(true).build();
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

    pub fn forward(&mut self, x: &Array, cos: &Array, sin: &Array) -> Result<Array, Exception> {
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
        let q = apply_2d_rope(&q, cos, sin);
        let k = apply_2d_rope(&k, cos, sin);
        let attn_cfg = FusedAttentionConfig::new(self.num_heads, self.num_heads, self.head_dim)
            .with_scale(self.scale)
            .with_mask_type(AttentionMaskType::None);
        let out = fused_sdpa(&q, &k, &v, &attn_cfg, None)?
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, l, self.num_heads * self.head_dim]);
        Module::forward(&mut self.o_proj, &out)
    }
}

/// Llama 4 vision MLP (`fc1 -> gelu -> fc2`).
#[derive(Debug, Clone)]
pub struct Llama4VisionMLP {
    pub fc1: nn::Linear,
    pub fc2: nn::Linear,
}
impl_module_params!(Llama4VisionMLP; fc1, fc2);

impl Llama4VisionMLP {
    pub fn new(hidden_size: i32, intermediate_size: i32, bias: bool) -> Result<Self, Exception> {
        Ok(Self {
            fc1: nn::LinearBuilder::new(hidden_size, intermediate_size)
                .bias(bias)
                .build()?,
            fc2: nn::LinearBuilder::new(intermediate_size, hidden_size)
                .bias(bias)
                .build()?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let h = Module::forward(&mut self.fc1, x)?;
        let h = gelu_erf(&h);
        Module::forward(&mut self.fc2, &h)
    }
}

/// Single Llama 4 vision encoder block.
#[derive(Debug, Clone)]
pub struct Llama4VisionEncoderLayer {
    pub input_layernorm: nn::LayerNorm,
    pub self_attn: Llama4VisionAttention,
    pub post_attention_layernorm: nn::LayerNorm,
    pub mlp: Llama4VisionMLP,
}
impl_module_params!(Llama4VisionEncoderLayer; input_layernorm, self_attn, post_attention_layernorm, mlp);

impl Llama4VisionEncoderLayer {
    pub fn new(config: &Llama4VisionConfig) -> Result<Self, Exception> {
        let norm = || {
            nn::LayerNormBuilder::new(config.hidden_size)
                .eps(config.norm_eps)
                .build()
        };
        Ok(Self {
            input_layernorm: norm()?,
            self_attn: Llama4VisionAttention::new(config)?,
            post_attention_layernorm: norm()?,
            mlp: Llama4VisionMLP::new(config.hidden_size, config.intermediate_size, true)?,
        })
    }

    pub fn forward(&mut self, x: &Array, cos: &Array, sin: &Array) -> Result<Array, Exception> {
        let h = Module::forward(&mut self.input_layernorm, x)?;
        let h = self.self_attn.forward(&h, cos, sin)?;
        let x = x.add(&h);
        let h = Module::forward(&mut self.post_attention_layernorm, &x)?;
        let h = self.mlp.forward(&h)?;
        Ok(x.add(&h))
    }
}

/// Encoder layer container matching checkpoint path `vision_model.model.layers.*`.
#[derive(Debug, Clone)]
pub struct Llama4VisionEncoder {
    pub layers: Vec<Llama4VisionEncoderLayer>,
}
impl_module_params!(Llama4VisionEncoder; layers);

/// Pixel-shuffle downsampling MLP adapter (`Llama4VisionPixelShuffleMLP`).
#[derive(Debug, Clone)]
pub struct Llama4VisionPixelShuffleMLP {
    pub fc1: nn::Linear,
    pub fc2: nn::Linear,
    pub patches_per_side: i32,
    pub shuffle_factor: i32,
}
impl_module_params!(Llama4VisionPixelShuffleMLP; fc1, fc2);

impl Llama4VisionPixelShuffleMLP {
    pub fn new(config: &Llama4VisionConfig) -> Result<Self, Exception> {
        let factor = config.shuffle_factor();
        let in_dim = config.hidden_size * factor * factor;
        let out_dim = config.projector_input_dim;
        Ok(Self {
            fc1: nn::LinearBuilder::new(in_dim, out_dim)
                .bias(false)
                .build()?,
            fc2: nn::LinearBuilder::new(out_dim, out_dim)
                .bias(false)
                .build()?,
            patches_per_side: config.patches_per_side(),
            shuffle_factor: factor,
        })
    }

    pub fn forward(&mut self, patch_tokens: &Array) -> Result<Array, Exception> {
        let n = patch_tokens.dim(0);
        let c = patch_tokens.dim(2);
        let side = self.patches_per_side;
        let f = self.shuffle_factor;
        let out_side = side / f;
        let shuffled = patch_tokens
            .reshape(&[n, out_side, f, out_side, f, c])
            .transpose_axes(&[0, 1, 3, 2, 4, 5])
            .reshape(&[n, out_side * out_side, c * f * f]);
        let h = gelu_erf(&Module::forward(&mut self.fc1, &shuffled)?);
        Ok(gelu_erf(&Module::forward(&mut self.fc2, &h)?))
    }
}

/// Complete Llama 4 tiled vision model (`vision_model.*`).
#[derive(Debug, Clone)]
pub struct Llama4VisionModel {
    pub config: Llama4VisionConfig,
    pub patch_embedding: Llama4UnfoldConvolution,
    pub class_embedding: Param<Array>,
    pub positional_embedding_vlm: Param<Array>,
    pub layernorm_pre: nn::LayerNorm,
    pub model: Llama4VisionEncoder,
    pub layernorm_post: nn::LayerNorm,
    pub vision_adapter: Llama4VisionPixelShuffleMLP,
    rope_cos: Array,
    rope_sin: Array,
}
impl_module_params!(
    Llama4VisionModel;
    patch_embedding,
    class_embedding,
    positional_embedding_vlm,
    layernorm_pre,
    model,
    layernorm_post,
    vision_adapter
);

impl Llama4VisionModel {
    pub fn new(config: Llama4VisionConfig) -> Result<Self, Exception> {
        config.validate()?;
        let num_tokens = config.num_patches() + 1;
        let scale = (config.hidden_size as f32).powf(-0.5);
        let class_embedding =
            Param::new(random::normal(&[config.hidden_size], Dtype::Float32).mul_scalar(scale));
        let positional_embedding_vlm = Param::new(
            random::normal(&[num_tokens, config.hidden_size], Dtype::Float32).mul_scalar(scale),
        );
        let norm = || {
            nn::LayerNormBuilder::new(config.hidden_size)
                .eps(config.norm_eps)
                .build()
        };
        let layers = (0..config.num_hidden_layers)
            .map(|_| Llama4VisionEncoderLayer::new(&config))
            .collect::<Result<Vec<_>, _>>()?;
        let (rope_cos, rope_sin) = build_2d_rope_tables(
            config.patches_per_side(),
            config.head_dim(),
            config.rope_theta,
        );
        Ok(Self {
            patch_embedding: Llama4UnfoldConvolution::new(&config)?,
            class_embedding,
            positional_embedding_vlm,
            layernorm_pre: norm()?,
            model: Llama4VisionEncoder { layers },
            layernorm_post: norm()?,
            vision_adapter: Llama4VisionPixelShuffleMLP::new(&config)?,
            rope_cos,
            rope_sin,
            config,
        })
    }

    /// Return the Wave B1 [`Llama4ImageProcessor`] configured for `config.image_size`.
    pub fn image_processor(&self) -> Result<Llama4ImageProcessor, Exception> {
        Llama4ImageProcessor::new(Llama4ImageProcessorConfig {
            tile_size: self.config.image_size as u32,
            ..Default::default()
        })
    }

    /// Encode a tile batch `[N_tiles, 3, tile, tile]` (or NHWC) into
    /// `[N_tiles, tokens_per_tile, projector_input_dim]`.
    pub fn forward(&mut self, pixel_values: &Array) -> Result<Array, Exception> {
        let patches = self.patch_embedding.forward(pixel_values)?;
        let n_tiles = patches.dim(0);
        let hidden = patches.dim(2);
        let cls = self
            .class_embedding
            .as_ref()
            .as_dtype(patches.dtype_raw())
            .reshape(&[1, 1, hidden])
            .broadcast_to(&[n_tiles, 1, hidden]);
        let mut x = ops::concatenate_axis(&[&patches, &cls], 1);
        let pos = self
            .positional_embedding_vlm
            .as_ref()
            .as_dtype(x.dtype_raw())
            .reshape(&[1, x.dim(1), hidden]);
        x = x.add(&pos);
        x = Module::forward(&mut self.layernorm_pre, &x)?;
        for layer in &mut self.model.layers {
            x = layer.forward(&x, &self.rope_cos, &self.rope_sin)?;
        }
        x = Module::forward(&mut self.layernorm_post, &x)?;
        // Drop trailing CLS token before pixel-shuffle downsampling.
        let patch_only = ops::slice_axis(&x, 1, 0, self.config.num_patches());
        self.vision_adapter.forward(&patch_only)
    }

    /// Encode a [`Llama4ImageBatch`] produced by [`Llama4ImageProcessor`].
    pub fn forward_batch(&mut self, batch: &Llama4ImageBatch) -> Result<Array, Exception> {
        self.forward(&batch.pixel_values)
    }

    /// Load Llama 4 vision weights from `vision_model.*` or `model.vision_model.*`.
    pub fn load_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let prefix = ["vision_model", "model.vision_model"]
            .into_iter()
            .find(|p| weights.contains_key(&format!("{p}.patch_embedding.linear.weight")))
            .ok_or_else(|| {
                Exception::custom("Llama4VisionModel: missing patch_embedding.linear.weight")
            })?;
        let mut report = LoadReport::default();
        load_linear(
            &mut self.patch_embedding.linear,
            weights,
            &format!("{prefix}.patch_embedding.linear"),
            &mut report,
        );
        load_param(
            &mut self.class_embedding,
            weights,
            &format!("{prefix}.class_embedding"),
            &mut report,
        );
        load_param(
            &mut self.positional_embedding_vlm,
            weights,
            &format!("{prefix}.positional_embedding_vlm"),
            &mut report,
        );
        load_layer_norm(
            &mut self.layernorm_pre,
            weights,
            &format!("{prefix}.layernorm_pre"),
            &mut report,
        );
        for (i, layer) in self.model.layers.iter_mut().enumerate() {
            let lp = format!("{prefix}.model.layers.{i}");
            load_layer_norm(
                &mut layer.input_layernorm,
                weights,
                &format!("{lp}.input_layernorm"),
                &mut report,
            );
            load_linear(
                &mut layer.self_attn.q_proj,
                weights,
                &format!("{lp}.self_attn.q_proj"),
                &mut report,
            );
            load_linear(
                &mut layer.self_attn.k_proj,
                weights,
                &format!("{lp}.self_attn.k_proj"),
                &mut report,
            );
            load_linear(
                &mut layer.self_attn.v_proj,
                weights,
                &format!("{lp}.self_attn.v_proj"),
                &mut report,
            );
            load_linear(
                &mut layer.self_attn.o_proj,
                weights,
                &format!("{lp}.self_attn.o_proj"),
                &mut report,
            );
            load_layer_norm(
                &mut layer.post_attention_layernorm,
                weights,
                &format!("{lp}.post_attention_layernorm"),
                &mut report,
            );
            load_linear(
                &mut layer.mlp.fc1,
                weights,
                &format!("{lp}.mlp.fc1"),
                &mut report,
            );
            load_linear(
                &mut layer.mlp.fc2,
                weights,
                &format!("{lp}.mlp.fc2"),
                &mut report,
            );
        }
        load_layer_norm(
            &mut self.layernorm_post,
            weights,
            &format!("{prefix}.layernorm_post"),
            &mut report,
        );
        load_linear(
            &mut self.vision_adapter.fc1,
            weights,
            &format!("{prefix}.vision_adapter.mlp.fc1"),
            &mut report,
        );
        load_linear(
            &mut self.vision_adapter.fc2,
            weights,
            &format!("{prefix}.vision_adapter.mlp.fc2"),
            &mut report,
        );
        Ok(report)
    }
}

/// Linear projector mapping Llama 4 vision adapter outputs into text hidden size.
#[derive(Debug, Clone)]
pub struct Llama4MultiModalProjector {
    pub linear_1: nn::Linear,
}
impl_module_params!(Llama4MultiModalProjector; linear_1);

impl Llama4MultiModalProjector {
    pub fn new(input_dim: i32, output_dim: i32, bias: bool) -> Result<Self, Exception> {
        Ok(Self {
            linear_1: nn::LinearBuilder::new(input_dim, output_dim)
                .bias(bias)
                .build()?,
        })
    }

    pub fn forward(&mut self, image_features: &Array) -> Result<Array, Exception> {
        Module::forward(&mut self.linear_1, image_features)
    }

    pub fn load_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let prefix = ["multi_modal_projector", "model.multi_modal_projector"]
            .into_iter()
            .find(|p| weights.contains_key(&format!("{p}.linear_1.weight")))
            .ok_or_else(|| {
                Exception::custom("Llama4MultiModalProjector: missing linear_1.weight")
            })?;
        let mut report = LoadReport::default();
        load_linear(
            &mut self.linear_1,
            weights,
            &format!("{prefix}.linear_1"),
            &mut report,
        );
        Ok(report)
    }
}

/// Merge flattened projected image features `[N_img_tokens, H]` into text token
/// embeddings `[B, S, H]` at every position where `input_ids == image_token_id`.
pub fn merge_image_features(
    inputs_embeds: &Array,
    input_ids: &Array,
    image_features: &Array,
    image_token_id: i32,
) -> Result<Array, Exception> {
    let b = inputs_embeds.dim(0) as usize;
    let s = inputs_embeds.dim(1) as usize;
    let h = inputs_embeds.dim(2) as usize;
    let ids_i32 = input_ids.as_dtype(Dtype::Int32.as_i32());
    ids_i32.eval();
    let ids = ids_i32.as_slice::<i32>();
    let n_slots = ids.iter().filter(|&&id| id == image_token_id).count();
    let flat_feats = image_features
        .as_dtype(inputs_embeds.dtype_raw())
        .reshape(&[-1, h as i32]);
    let n_feats = flat_feats.dim(0) as usize;
    if n_slots != n_feats {
        return Err(Exception::custom(format!(
            "merge_image_features: found {n_slots} image placeholder tokens (id={image_token_id}) \
             but received {n_feats} image feature vectors"
        )));
    }
    if n_slots == 0 {
        return Ok(inputs_embeds.clone());
    }
    let flat_embeds = inputs_embeds.reshape(&[(b * s) as i32, h as i32]);
    let mut rows: Vec<Array> = Vec::with_capacity(b * s);
    let mut feat_idx = 0i32;
    for (pos, &tok) in ids.iter().enumerate() {
        if tok == image_token_id {
            rows.push(ops::slice_axis(&flat_feats, 0, feat_idx, feat_idx + 1));
            feat_idx += 1;
        } else {
            let p = pos as i32;
            rows.push(ops::slice_axis(&flat_embeds, 0, p, p + 1));
        }
    }
    let refs: Vec<&Array> = rows.iter().collect();
    Ok(ops::concatenate_axis(&refs, 0).reshape(&[b as i32, s as i32, h as i32]))
}
