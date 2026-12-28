//! SigLIP vision tower and Gemma 3 multimodal projector.
//!
//! Ported from Hugging Face `transformers`' `SiglipVisionModel` and
//! `Gemma3MultiModalProjector`:
//! - **Patch embeddings**: biased `Conv2d` (`kernel_size = stride = patch_size`)
//!   over RGB pixels + learned 1D patch `position_embedding` table.
//! - **Encoder**: pre-LayerNorm bidirectional multi-head self-attention +
//!   `gelu_pytorch_tanh` MLP (`fc1` -> `gelu_tanh` -> `fc2`), followed by
//!   `post_layernorm`.
//! - **Gemma 3 projector**: 2D spatial average pool (`patches_per_side` ->
//!   `tokens_per_side`) -> `GemmaRmsNorm` (`mm_soft_emb_norm`) -> linear
//!   projection (`mm_input_projection_weight`, bias-free `[vision_dim, text_dim]`).
//!
//! Preprocessing delegates directly to
//! [`pmetal_data::image_processing::SiglipImageProcessor`].

use std::collections::HashMap;

use pmetal_data::image_processing::SiglipImageProcessor;
use pmetal_runtime::compat::{Array, Dtype, Exception, Module, Param, nn, ops, random};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{AttentionMaskType, FusedAttentionConfig, fused_sdpa};
use serde::{Deserialize, Serialize};

use super::gemma::GemmaRmsNorm;
use super::utils::{LoadReport, gelu_tanh, load_layer_norm, load_linear, load_param};

fn default_hidden_size() -> i32 {
    1152
}
fn default_intermediate_size() -> i32 {
    4304
}
fn default_num_hidden_layers() -> i32 {
    27
}
fn default_num_attention_heads() -> i32 {
    16
}
fn default_num_channels() -> i32 {
    3
}
fn default_image_size() -> i32 {
    896
}
fn default_patch_size() -> i32 {
    14
}
fn default_layer_norm_eps() -> f32 {
    1e-6
}
fn default_hidden_act() -> String {
    "gelu_pytorch_tanh".to_string()
}

/// Configuration for the SigLIP vision encoder (`vision_config` in Gemma 3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiglipVisionConfig {
    /// Vision transformer hidden dimension.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// MLP intermediate dimension.
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    /// Number of encoder layers.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    /// Number of attention heads.
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    /// Input image channels (RGB = 3).
    #[serde(default = "default_num_channels")]
    pub num_channels: i32,
    /// Square input image size in pixels (896 on Gemma 3).
    #[serde(default = "default_image_size")]
    pub image_size: i32,
    /// Square patch side in pixels (14 on Gemma 3).
    #[serde(default = "default_patch_size")]
    pub patch_size: i32,
    /// LayerNorm epsilon.
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f32,
    /// MLP activation (Gemma 3 uses `gelu_pytorch_tanh`).
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
}

impl Default for SiglipVisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_channels: default_num_channels(),
            image_size: default_image_size(),
            patch_size: default_patch_size(),
            layer_norm_eps: default_layer_norm_eps(),
            hidden_act: default_hidden_act(),
        }
    }
}

impl SiglipVisionConfig {
    /// Patches per image side (`image_size / patch_size`).
    pub fn patches_per_side(&self) -> i32 {
        self.image_size / self.patch_size
    }

    /// Total patches per image (`patches_per_side^2`).
    pub fn num_patches(&self) -> i32 {
        let side = self.patches_per_side();
        side * side
    }

    /// Attention head dimension.
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_attention_heads
    }

    /// Validate divisibility constraints.
    pub fn validate(&self) -> Result<(), Exception> {
        if self.patch_size <= 0 || self.image_size <= 0 || self.image_size % self.patch_size != 0 {
            return Err(Exception::custom(format!(
                "SiglipVisionConfig: image_size ({}) must be a positive multiple of patch_size ({})",
                self.image_size, self.patch_size
            )));
        }
        if self.num_attention_heads <= 0
            || self.hidden_size <= 0
            || self.hidden_size % self.num_attention_heads != 0
        {
            return Err(Exception::custom(format!(
                "SiglipVisionConfig: hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        Ok(())
    }
}

/// Convert NCHW `[B, C, H, W]` to NHWC `[B, H, W, C]` when input is channel-first.
pub(crate) fn ensure_nhwc(
    pixel_values: &Array,
    expected_channels: i32,
) -> Result<Array, Exception> {
    if pixel_values.ndim() != 4 {
        return Err(Exception::custom(format!(
            "expected 4D pixel_values tensor, got shape {:?}",
            pixel_values.shape()
        )));
    }
    let c_first = pixel_values.dim(1) == expected_channels;
    let c_last = pixel_values.dim(3) == expected_channels;
    if c_first && !c_last {
        Ok(pixel_values.transpose_axes(&[0, 2, 3, 1]))
    } else if c_last {
        Ok(pixel_values.clone())
    } else {
        Err(Exception::custom(format!(
            "pixel_values shape {:?} does not match num_channels={expected_channels}",
            pixel_values.shape()
        )))
    }
}

/// Load a `Conv2d` weight, converting PyTorch OIHW `[out, in, kH, kW]` to MLX
/// OHWI `[out, kH, kW, in]` when needed.
pub(crate) fn load_conv2d(
    conv: &mut nn::Conv2d,
    weights: &HashMap<String, Array>,
    prefix: &str,
    expected_in_channels: i32,
    kernel_size: i32,
    report: &mut LoadReport,
) {
    let wkey = format!("{prefix}.weight");
    if let Some(w) = weights.get(&wkey) {
        let weight = if w.ndim() == 4
            && w.dim(1) == expected_in_channels
            && w.dim(2) == kernel_size
            && w.dim(3) == kernel_size
            && w.dim(3) != expected_in_channels
        {
            w.transpose_axes(&[0, 2, 3, 1])
        } else {
            w.clone()
        };
        conv.weight = Param::new(weight);
        report.loaded += 1;
    } else {
        report.skipped.push(wkey);
    }
    if conv.bias.value.is_some() {
        let bkey = format!("{prefix}.bias");
        if let Some(b) = weights.get(&bkey) {
            conv.bias = Param::new(Some(b.clone()));
            report.loaded += 1;
        } else {
            report.skipped.push(bkey);
        }
    }
}

/// SigLIP patch + learned position embeddings.
#[derive(Debug, Clone)]
pub struct SiglipVisionEmbeddings {
    pub patch_embedding: nn::Conv2d,
    pub position_embedding: nn::Embedding,
    pub num_channels: i32,
    pub patch_size: i32,
    pub num_patches: i32,
}
impl_module_params!(SiglipVisionEmbeddings; patch_embedding, position_embedding);

impl SiglipVisionEmbeddings {
    pub fn new(config: &SiglipVisionConfig) -> Result<Self, Exception> {
        let patch_embedding =
            nn::Conv2dBuilder::new(config.num_channels, config.hidden_size, config.patch_size)
                .stride(config.patch_size)
                .bias(true)
                .build()?;
        let num_patches = config.num_patches();
        let position_embedding = nn::Embedding::new(num_patches, config.hidden_size)?;
        Ok(Self {
            patch_embedding,
            position_embedding,
            num_channels: config.num_channels,
            patch_size: config.patch_size,
            num_patches,
        })
    }

    pub fn forward(&mut self, pixel_values: &Array) -> Result<Array, Exception> {
        let x = ensure_nhwc(pixel_values, self.num_channels)?;
        let patches = Module::forward(&mut self.patch_embedding, &x)?;
        let batch = patches.dim(0);
        let hidden = patches.dim(3);
        let patches = patches.reshape(&[batch, -1, hidden]);
        let seq_len = patches.dim(1);
        if seq_len != self.num_patches {
            return Err(Exception::custom(format!(
                "SiglipVisionEmbeddings: expected {} patches, got {seq_len}",
                self.num_patches
            )));
        }
        let pos_ids = ops::arange_range(0, seq_len)
            .as_dtype(Dtype::Int32.as_i32())
            .reshape(&[1, seq_len]);
        let pos_emb = Module::forward(&mut self.position_embedding, &pos_ids)?;
        Ok(patches.add(&pos_emb.as_dtype(patches.dtype_raw())))
    }
}

/// Bidirectional multi-head self-attention for SigLIP.
#[derive(Debug, Clone)]
pub struct SiglipAttention {
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub out_proj: nn::Linear,
    pub num_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
}
impl_module_params!(SiglipAttention; q_proj, k_proj, v_proj, out_proj);

impl SiglipAttention {
    pub fn new(config: &SiglipVisionConfig) -> Result<Self, Exception> {
        let h = config.hidden_size;
        let build = || nn::LinearBuilder::new(h, h).bias(true).build();
        let head_dim = config.head_dim();
        Ok(Self {
            q_proj: build()?,
            k_proj: build()?,
            v_proj: build()?,
            out_proj: build()?,
            num_heads: config.num_attention_heads,
            head_dim,
            scale: (head_dim as f32).sqrt().recip(),
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let batch = x.dim(0);
        let seq_len = x.dim(1);
        let q = Module::forward(&mut self.q_proj, x)?
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let k = Module::forward(&mut self.k_proj, x)?
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = Module::forward(&mut self.v_proj, x)?
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let attn_cfg = FusedAttentionConfig::new(self.num_heads, self.num_heads, self.head_dim)
            .with_scale(self.scale)
            .with_mask_type(AttentionMaskType::None);
        let out = fused_sdpa(&q, &k, &v, &attn_cfg, None)?
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, self.num_heads * self.head_dim]);
        Module::forward(&mut self.out_proj, &out)
    }
}

/// SigLIP feed-forward MLP (`fc1 -> gelu_tanh -> fc2`).
#[derive(Debug, Clone)]
pub struct SiglipMLP {
    pub fc1: nn::Linear,
    pub fc2: nn::Linear,
}
impl_module_params!(SiglipMLP; fc1, fc2);

impl SiglipMLP {
    pub fn new(config: &SiglipVisionConfig) -> Result<Self, Exception> {
        Ok(Self {
            fc1: nn::LinearBuilder::new(config.hidden_size, config.intermediate_size)
                .bias(true)
                .build()?,
            fc2: nn::LinearBuilder::new(config.intermediate_size, config.hidden_size)
                .bias(true)
                .build()?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let h = Module::forward(&mut self.fc1, x)?;
        let h = gelu_tanh(&h);
        Module::forward(&mut self.fc2, &h)
    }
}

/// Single SigLIP encoder layer (pre-LayerNorm bidirectional attention + MLP).
#[derive(Debug, Clone)]
pub struct SiglipEncoderLayer {
    pub layer_norm1: nn::LayerNorm,
    pub self_attn: SiglipAttention,
    pub layer_norm2: nn::LayerNorm,
    pub mlp: SiglipMLP,
}
impl_module_params!(SiglipEncoderLayer; layer_norm1, self_attn, layer_norm2, mlp);

impl SiglipEncoderLayer {
    pub fn new(config: &SiglipVisionConfig) -> Result<Self, Exception> {
        let norm = || {
            nn::LayerNormBuilder::new(config.hidden_size)
                .eps(config.layer_norm_eps)
                .build()
        };
        Ok(Self {
            layer_norm1: norm()?,
            self_attn: SiglipAttention::new(config)?,
            layer_norm2: norm()?,
            mlp: SiglipMLP::new(config)?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let residual = x.clone();
        let h = Module::forward(&mut self.layer_norm1, x)?;
        let h = self.self_attn.forward(&h)?;
        let x = residual.add(&h);
        let residual = x.clone();
        let h = Module::forward(&mut self.layer_norm2, &x)?;
        let h = self.mlp.forward(&h)?;
        Ok(residual.add(&h))
    }
}

/// Stack of SigLIP encoder layers.
#[derive(Debug, Clone)]
pub struct SiglipEncoder {
    pub layers: Vec<SiglipEncoderLayer>,
}
impl_module_params!(SiglipEncoder; layers);

impl SiglipEncoder {
    pub fn new(config: &SiglipVisionConfig) -> Result<Self, Exception> {
        let layers = (0..config.num_hidden_layers)
            .map(|_| SiglipEncoderLayer::new(config))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { layers })
    }

    pub fn forward(&mut self, mut x: Array) -> Result<Array, Exception> {
        for layer in &mut self.layers {
            x = layer.forward(&x)?;
        }
        Ok(x)
    }
}

/// Complete SigLIP vision tower (`vision_tower.vision_model.*`).
#[derive(Debug, Clone)]
pub struct SiglipVisionModel {
    pub config: SiglipVisionConfig,
    pub embeddings: SiglipVisionEmbeddings,
    pub encoder: SiglipEncoder,
    pub post_layernorm: nn::LayerNorm,
}
impl_module_params!(SiglipVisionModel; embeddings, encoder, post_layernorm);

impl SiglipVisionModel {
    pub fn new(config: SiglipVisionConfig) -> Result<Self, Exception> {
        config.validate()?;
        Ok(Self {
            embeddings: SiglipVisionEmbeddings::new(&config)?,
            encoder: SiglipEncoder::new(&config)?,
            post_layernorm: nn::LayerNormBuilder::new(config.hidden_size)
                .eps(config.layer_norm_eps)
                .build()?,
            config,
        })
    }

    /// Return the parity-tested [`SiglipImageProcessor`] matching `config.image_size`.
    pub fn image_processor(&self) -> SiglipImageProcessor {
        let side = self.config.image_size as u32;
        SiglipImageProcessor::new((side, side))
    }

    /// Encode image tensor `[B, C, H, W]` or `[B, H, W, C]` to
    /// `[B, num_patches, hidden_size]`.
    pub fn forward(&mut self, pixel_values: &Array) -> Result<Array, Exception> {
        let hidden = self.embeddings.forward(pixel_values)?;
        let hidden = self.encoder.forward(hidden)?;
        Module::forward(&mut self.post_layernorm, &hidden)
    }

    /// Load SigLIP weights from a checkpoint map, probing both
    /// `vision_tower.vision_model.*` and `model.vision_tower.vision_model.*`.
    pub fn load_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let prefix = [
            "vision_tower.vision_model",
            "model.vision_tower.vision_model",
            "vision_tower",
            "model.vision_tower",
        ]
        .into_iter()
        .find(|p| weights.contains_key(&format!("{p}.embeddings.patch_embedding.weight")))
        .ok_or_else(|| {
            Exception::custom("SiglipVisionModel: missing embeddings.patch_embedding.weight")
        })?;

        let mut report = LoadReport::default();
        load_conv2d(
            &mut self.embeddings.patch_embedding,
            weights,
            &format!("{prefix}.embeddings.patch_embedding"),
            self.config.num_channels,
            self.config.patch_size,
            &mut report,
        );
        load_param(
            &mut self.embeddings.position_embedding.weight,
            weights,
            &format!("{prefix}.embeddings.position_embedding.weight"),
            &mut report,
        );
        for (i, layer) in self.encoder.layers.iter_mut().enumerate() {
            let lp = format!("{prefix}.encoder.layers.{i}");
            load_layer_norm(
                &mut layer.layer_norm1,
                weights,
                &format!("{lp}.layer_norm1"),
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
                &mut layer.self_attn.out_proj,
                weights,
                &format!("{lp}.self_attn.out_proj"),
                &mut report,
            );
            load_layer_norm(
                &mut layer.layer_norm2,
                weights,
                &format!("{lp}.layer_norm2"),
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
            &mut self.post_layernorm,
            weights,
            &format!("{prefix}.post_layernorm"),
            &mut report,
        );
        Ok(report)
    }
}

/// Gemma 3 multimodal projector: 2D avg-pool -> `GemmaRmsNorm` -> linear projection.
#[derive(Debug, Clone)]
pub struct Gemma3MultiModalProjector {
    pub mm_soft_emb_norm: GemmaRmsNorm,
    /// Weight of shape `[vision_hidden_size, text_hidden_size]`.
    pub mm_input_projection_weight: Param<Array>,
    pub patches_per_side: i32,
    pub tokens_per_side: i32,
}
impl_module_params!(Gemma3MultiModalProjector; mm_soft_emb_norm, mm_input_projection_weight);

impl Gemma3MultiModalProjector {
    pub fn new(
        vision_hidden_size: i32,
        text_hidden_size: i32,
        patches_per_side: i32,
        tokens_per_side: i32,
        rms_norm_eps: f32,
    ) -> Result<Self, Exception> {
        if tokens_per_side <= 0 || patches_per_side <= 0 || patches_per_side % tokens_per_side != 0
        {
            return Err(Exception::custom(format!(
                "Gemma3MultiModalProjector: patches_per_side ({patches_per_side}) must be a positive multiple of tokens_per_side ({tokens_per_side})"
            )));
        }
        let scale = (vision_hidden_size as f32).powf(-0.5);
        let proj = random::normal(&[vision_hidden_size, text_hidden_size], Dtype::Float32)
            .mul_scalar(scale);
        Ok(Self {
            mm_soft_emb_norm: GemmaRmsNorm::new(vision_hidden_size, rms_norm_eps)?,
            mm_input_projection_weight: Param::new(proj),
            patches_per_side,
            tokens_per_side,
        })
    }

    /// Pool `[B, patches_per_side^2, vision_hidden]` down to
    /// `[B, tokens_per_side^2, text_hidden]`.
    pub fn forward(&self, image_features: &Array) -> Result<Array, Exception> {
        let batch = image_features.dim(0);
        let num_patches = image_features.dim(1);
        let hidden = image_features.dim(2);
        let expected = self.patches_per_side * self.patches_per_side;
        if num_patches != expected {
            return Err(Exception::custom(format!(
                "Gemma3MultiModalProjector: expected {expected} patches, got {num_patches}"
            )));
        }
        let t = self.tokens_per_side;
        let k = self.patches_per_side / t;
        // 2D average pool via reshape + mean over kernel height/width axes.
        let pooled = if k == 1 {
            image_features.clone()
        } else {
            image_features
                .reshape(&[batch, t, k, t, k, hidden])
                .mean_axes(&[2, 4], false)
                .reshape(&[batch, t * t, hidden])
        };
        let normed = self.mm_soft_emb_norm.forward(&pooled)?;
        let weight = self
            .mm_input_projection_weight
            .as_ref()
            .as_dtype(normed.dtype_raw());
        Ok(normed.matmul(&weight))
    }

    /// Load projector weights from `multi_modal_projector.*` or
    /// `model.multi_modal_projector.*`.
    pub fn load_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let prefix = ["multi_modal_projector", "model.multi_modal_projector"]
            .into_iter()
            .find(|p| weights.contains_key(&format!("{p}.mm_input_projection_weight")))
            .ok_or_else(|| {
                Exception::custom("Gemma3MultiModalProjector: missing mm_input_projection_weight")
            })?;
        let mut report = LoadReport::default();
        load_param(
            &mut self.mm_soft_emb_norm.weight,
            weights,
            &format!("{prefix}.mm_soft_emb_norm.weight"),
            &mut report,
        );
        load_param(
            &mut self.mm_input_projection_weight,
            weights,
            &format!("{prefix}.mm_input_projection_weight"),
            &mut report,
        );
        Ok(report)
    }
}

/// Build Gemma 3's hybrid causal + bidirectional intra-image additive mask
/// `[1, 1, S, S]` (float32, `0.0` allow, `-inf` block).
///
/// Tokens outside image spans follow standard causal attention (`j <= i`).
/// Two tokens within the *same* contiguous `image_token_mask` span may attend
/// bidirectionally to each other (`j > i` allowed).
pub fn build_gemma3_image_attention_mask(image_token_mask: &[bool]) -> Array {
    let s = image_token_mask.len();
    let mut span_ids = vec![0i32; s];
    let mut cur_span = 0i32;
    let mut in_span = false;
    for (i, &is_img) in image_token_mask.iter().enumerate() {
        if is_img {
            if !in_span {
                cur_span += 1;
                in_span = true;
            }
            span_ids[i] = cur_span;
        } else {
            in_span = false;
        }
    }
    let mut mask = vec![f32::NEG_INFINITY; s * s];
    for i in 0..s {
        let si = span_ids[i];
        for j in 0..s {
            let same_image_span = si > 0 && si == span_ids[j];
            if j <= i || same_image_span {
                mask[i * s + j] = 0.0;
            }
        }
    }
    Array::from_f32_slice(&mask, &[1, 1, s as i32, s as i32])
}

/// Check whether a checkpoint key belongs to the Gemma 3 vision tower or projector.
pub fn is_gemma3_vision_key(key: &str) -> bool {
    key.starts_with("vision_tower.")
        || key.starts_with("model.vision_tower.")
        || key.starts_with("multi_modal_projector.")
        || key.starts_with("model.multi_modal_projector.")
}
