//! MiniMax-M3-VL vision tower, patch merger, and multimodal projector.
//!
//! Architecture overview:
//! - **Patch embedding** ([`MiniMaxM3VLPatchEmbed`]): bias-free `Conv3d` over
//!   non-overlapping `(C, T_p, p, p)` tubelets, flattened to a bias-free linear
//!   projection `[hidden_size, C * T_p * p * p]`. Accepts 2D flattened patches
//!   `[N_patches, C * T_p * p * p]`, 4D images `[B, C, H, W]` (repeated to
//!   `T_p` frames), or 5D videos `[B, C, T, H, W]`.
//! - **3D / 2D axial RoPE**: partitions the rotary half-head dimension across
//!   `(t, h, w)` coordinates. When `head_dim == 4` or all grids have `t == 1`,
//!   the temporal component is identity (`cos = 1, sin = 0`), reducing cleanly
//!   to 2D axial RoPE.
//! - **Vision encoder** ([`MiniMaxM3VLVisionModel`]): pre-RMSNorm bidirectional
//!   (block-diagonal across packed images/videos) self-attention + SwiGLU MLP +
//!   final RMSNorm.
//! - **Patch merger** ([`MiniMaxM3VLPatchMerger`], `patch_merge_mlp.*`):
//!   `spatial_merge_size × spatial_merge_size` spatial grouping, RMSNorm, and
//!   2-layer GELU MLP.
//! - **Multimodal projector** ([`MiniMaxM3VLMultiModalProjector`],
//!   `multi_modal_projector.*`): 2-layer GELU MLP projecting merged vision
//!   tokens to the text model's `hidden_size`.

use std::collections::HashMap;

use pmetal_runtime::compat::{Array, Dtype, Exception, Module, nn, ops};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{AttentionMaskType, FusedAttentionConfig, fused_sdpa};
use serde::{Deserialize, Serialize};

use crate::architectures::utils::{LoadReport, gelu_erf, load_linear, load_param};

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
fn default_patch_size() -> i32 {
    14
}
fn default_temporal_patch_size() -> i32 {
    2
}
fn default_in_channels() -> i32 {
    3
}
fn default_spatial_merge_size() -> i32 {
    2
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_out_hidden_size() -> i32 {
    4096
}

/// Configuration for the MiniMax-M3-VL vision encoder (`vision_config`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiniMaxM3VisionConfig {
    /// Width of the vision encoder hidden states.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// Intermediate width of the vision encoder MLP.
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    /// Number of transformer encoder blocks.
    #[serde(default = "default_num_hidden_layers", alias = "depth")]
    pub num_hidden_layers: i32,
    /// Number of self-attention heads.
    #[serde(default = "default_num_attention_heads", alias = "num_heads")]
    pub num_attention_heads: i32,
    /// Spatial patch size in pixels.
    #[serde(default = "default_patch_size")]
    pub patch_size: i32,
    /// Temporal patch size in frames.
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: i32,
    /// Number of input channels (RGB = 3).
    #[serde(default = "default_in_channels")]
    pub in_channels: i32,
    /// Spatial merge factor (`m × m` patches merged into one token).
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: i32,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Base frequency for 3D/2D axial RoPE.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Output width emitted by the patch merger into the multimodal projector.
    #[serde(default = "default_out_hidden_size")]
    pub out_hidden_size: i32,
}

impl Default for MiniMaxM3VisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            patch_size: default_patch_size(),
            temporal_patch_size: default_temporal_patch_size(),
            in_channels: default_in_channels(),
            spatial_merge_size: default_spatial_merge_size(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            out_hidden_size: default_out_hidden_size(),
        }
    }
}

impl MiniMaxM3VisionConfig {
    /// Per-head attention width.
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_attention_heads.max(1)
    }

    /// Flattened input width per tubelet patch (`C * T_p * p * p`).
    pub fn patch_dim(&self) -> i32 {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Validate dimensions, rotary divisibility, and floating-point hyperparameters.
    pub fn validate(&self) -> Result<(), Exception> {
        if self.hidden_size <= 0
            || self.intermediate_size <= 0
            || self.num_hidden_layers <= 0
            || self.num_attention_heads <= 0
        {
            return Err(Exception::custom(
                "MiniMaxM3VisionConfig: hidden_size, intermediate_size, num_hidden_layers, and num_attention_heads must be > 0",
            ));
        }
        if self.hidden_size % self.num_attention_heads != 0 {
            return Err(Exception::custom(format!(
                "MiniMaxM3VisionConfig: hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        let head_dim = self.head_dim();
        if head_dim < 4 || head_dim % 2 != 0 {
            return Err(Exception::custom(format!(
                "MiniMaxM3VisionConfig: head_dim ({head_dim}) must be even and >= 4 for axial RoPE"
            )));
        }
        if self.patch_size <= 0
            || self.temporal_patch_size <= 0
            || self.in_channels <= 0
            || self.spatial_merge_size <= 0
            || self.out_hidden_size <= 0
        {
            return Err(Exception::custom(
                "MiniMaxM3VisionConfig: patch_size, temporal_patch_size, in_channels, spatial_merge_size, and out_hidden_size must be > 0",
            ));
        }
        let checked_patch_dim = self
            .in_channels
            .checked_mul(self.temporal_patch_size)
            .and_then(|v| v.checked_mul(self.patch_size))
            .and_then(|v| v.checked_mul(self.patch_size));
        if checked_patch_dim.is_none() {
            return Err(Exception::custom(
                "MiniMaxM3VisionConfig: patch_dim overflows i32",
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Exception::custom(
                "MiniMaxM3VisionConfig: rms_norm_eps must be finite and > 0",
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Exception::custom(
                "MiniMaxM3VisionConfig: rope_theta must be finite and > 0",
            ));
        }
        Ok(())
    }
}

/// Split `head_dim / 2` frequency pairs into `(t_pairs, h_pairs, w_pairs)`.
///
/// For `half == 2` (`head_dim == 4`), returns `(0, 1, 1)` (pure 2D axial RoPE).
/// For `half >= 3`, assigns `half / 3` pairs to time and splits the remainder
/// evenly across height and width so single-frame (`t = 0`) inputs naturally
/// reduce to 2D axial RoPE.
pub fn axial_rope_axis_dims(head_dim: i32) -> (usize, usize, usize) {
    let half = (head_dim / 2) as usize;
    let d_t = half / 3;
    let d_h = (half - d_t) / 2;
    let d_w = half - d_t - d_h;
    (d_t, d_h, d_w)
}

/// Build 3D/2D axial RoPE `(cos, sin)` tables of shape `[1, 1, total_patches, head_dim / 2]`
/// for packed `[T, H, W]` patch grids.
pub fn build_3d_axial_rope(
    grid_thw: &[[usize; 3]],
    head_dim: i32,
    rope_theta: f32,
) -> Result<(Array, Array), Exception> {
    if head_dim < 4 || head_dim % 2 != 0 {
        return Err(Exception::custom(format!(
            "build_3d_axial_rope: head_dim ({head_dim}) must be even and >= 4"
        )));
    }
    let half = (head_dim / 2) as usize;
    let (d_t, d_h, d_w) = axial_rope_axis_dims(head_dim);
    let make_inv_freq = |dim: usize| -> Vec<f32> {
        (0..dim)
            .map(|i| 1.0 / rope_theta.powf(i as f32 / dim as f32))
            .collect()
    };
    let inv_t = make_inv_freq(d_t);
    let inv_h = make_inv_freq(d_h);
    let inv_w = make_inv_freq(d_w);

    let total: usize = grid_thw
        .iter()
        .try_fold(0usize, |acc, &[t, h, w]| {
            t.checked_mul(h)
                .and_then(|v| v.checked_mul(w))
                .and_then(|v| acc.checked_add(v))
        })
        .ok_or_else(|| Exception::custom("build_3d_axial_rope: grid size overflow"))?;

    let mut cos_data = Vec::with_capacity(total * half);
    let mut sin_data = Vec::with_capacity(total * half);
    for &[gt, gh, gw] in grid_thw {
        for ti in 0..gt {
            for hi in 0..gh {
                for wi in 0..gw {
                    for &f in &inv_t {
                        let a = ti as f32 * f;
                        cos_data.push(a.cos());
                        sin_data.push(a.sin());
                    }
                    for &f in &inv_h {
                        let a = hi as f32 * f;
                        cos_data.push(a.cos());
                        sin_data.push(a.sin());
                    }
                    for &f in &inv_w {
                        let a = wi as f32 * f;
                        cos_data.push(a.cos());
                        sin_data.push(a.sin());
                    }
                }
            }
        }
    }
    Ok((
        Array::from_f32_slice(&cos_data, &[1, 1, total as i32, half as i32]),
        Array::from_f32_slice(&sin_data, &[1, 1, total as i32, half as i32]),
    ))
}

/// Apply half-split axial RoPE to `[B, H, L, D]` in float32 and cast back to input dtype.
fn apply_axial_rope(x: &Array, cos: &Array, sin: &Array) -> Array {
    let dtype = x.dtype_raw();
    let xf = x.as_dtype(Dtype::Float32.as_i32());
    let half = xf.dim(3) / 2;
    let x1 = ops::slice_axis(&xf, 3, 0, half);
    let x2 = ops::slice_axis(&xf, 3, half, half * 2);
    let y1 = x1.multiply(cos).subtract(&x2.multiply(sin));
    let y2 = x1.multiply(sin).add(&x2.multiply(cos));
    ops::concatenate_axis(&[&y1, &y2], 3).as_dtype(dtype)
}

/// Block-diagonal bidirectional attention mask across packed images/videos.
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

/// Bias-free flattened Conv3d patch embedding (`[N_patches, C * T_p * p * p] -> [N_patches, H]`).
#[derive(Debug, Clone)]
pub struct MiniMaxM3VLPatchEmbed {
    pub proj: nn::Linear,
    pub in_channels: i32,
    pub temporal_patch_size: i32,
    pub patch_size: i32,
}
impl_module_params!(MiniMaxM3VLPatchEmbed; proj);

impl MiniMaxM3VLPatchEmbed {
    pub fn new(config: &MiniMaxM3VisionConfig) -> Result<Self, Exception> {
        let patch_dim = config.patch_dim();
        Ok(Self {
            proj: nn::LinearBuilder::new(patch_dim, config.hidden_size)
                .bias(false)
                .build()?,
            in_channels: config.in_channels,
            temporal_patch_size: config.temporal_patch_size,
            patch_size: config.patch_size,
        })
    }

    /// Flatten a 5D video tensor `[B, C, T, H, W]` into tubelet patches
    /// `[B * (T / T_p) * (H / p) * (W / p), C * T_p * p * p]` and return its
    /// `[t, h, w]` patch grids.
    pub fn patchify_5d(&self, x: &Array) -> Result<(Array, Vec<[usize; 3]>), Exception> {
        if x.ndim() != 5 {
            return Err(Exception::custom(format!(
                "MiniMaxM3VLPatchEmbed::patchify_5d: expected 5D [B, C, T, H, W], got shape {:?}",
                x.shape()
            )));
        }
        let (b, c, t, h, w) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4));
        let (tp, p) = (self.temporal_patch_size, self.patch_size);
        if c != self.in_channels {
            return Err(Exception::custom(format!(
                "MiniMaxM3VLPatchEmbed: expected {0} channels, got {c}",
                self.in_channels
            )));
        }
        if t % tp != 0 || h % p != 0 || w % p != 0 {
            return Err(Exception::custom(format!(
                "MiniMaxM3VLPatchEmbed: input spatial/temporal size ({t}, {h}, {w}) is not divisible by patch ({tp}, {p}, {p})"
            )));
        }
        let (gt, gh, gw) = (t / tp, h / p, w / p);
        let patches = x
            .reshape(&[b, c, gt, tp, gh, p, gw, p])
            .transpose_axes(&[0, 2, 4, 6, 1, 3, 5, 7])
            .reshape(&[b * gt * gh * gw, c * tp * p * p]);
        let grids = vec![[gt as usize, gh as usize, gw as usize]; b as usize];
        Ok((patches, grids))
    }

    /// Flatten a 4D image batch `[B, C, H, W]` by repeating each frame to
    /// `temporal_patch_size` frames before patchifying.
    pub fn patchify_4d(&self, x: &Array) -> Result<(Array, Vec<[usize; 3]>), Exception> {
        if x.ndim() != 4 {
            return Err(Exception::custom(format!(
                "MiniMaxM3VLPatchEmbed::patchify_4d: expected 4D [B, C, H, W], got shape {:?}",
                x.shape()
            )));
        }
        let expanded = ops::expand_dims(x, 2);
        let repeated = ops::repeat_axis(expanded, self.temporal_patch_size, 2);
        self.patchify_5d(&repeated)
    }

    /// Project flattened tubelet patches `[N_patches, C * T_p * p * p]`.
    pub fn forward(&mut self, patches: &Array) -> Result<Array, Exception> {
        let expected_dim =
            self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size;
        if patches.ndim() != 2 || patches.dim(1) != expected_dim {
            return Err(Exception::custom(format!(
                "MiniMaxM3VLPatchEmbed: expected [N, {expected_dim}] patches, got shape {:?}",
                patches.shape()
            )));
        }
        Module::forward(&mut self.proj, patches)
    }
}

/// Bias-free multi-head vision self-attention with 3D/2D axial RoPE.
#[derive(Debug, Clone)]
pub struct MiniMaxM3VLVisionAttention {
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub o_proj: nn::Linear,
    pub num_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
}
impl_module_params!(MiniMaxM3VLVisionAttention; q_proj, k_proj, v_proj, o_proj);

impl MiniMaxM3VLVisionAttention {
    pub fn new(config: &MiniMaxM3VisionConfig) -> Result<Self, Exception> {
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
        let reshape_qkv = |t: Array| {
            t.reshape(&[b, l, self.num_heads, self.head_dim])
                .transpose_axes(&[0, 2, 1, 3])
        };
        let q = apply_axial_rope(
            &reshape_qkv(Module::forward(&mut self.q_proj, x)?),
            cos,
            sin,
        );
        let k = apply_axial_rope(
            &reshape_qkv(Module::forward(&mut self.k_proj, x)?),
            cos,
            sin,
        );
        let v = reshape_qkv(Module::forward(&mut self.v_proj, x)?);
        let cfg = FusedAttentionConfig::new(self.num_heads, self.num_heads, self.head_dim)
            .with_scale(self.scale)
            .with_mask_type(AttentionMaskType::None);
        let out = fused_sdpa(&q, &k, &v, &cfg, mask)?
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, l, self.num_heads * self.head_dim]);
        Module::forward(&mut self.o_proj, &out)
    }
}

/// Bias-free SwiGLU MLP block used in the vision encoder.
#[derive(Debug, Clone)]
pub struct MiniMaxM3VLVisionMlp {
    pub gate_proj: nn::Linear,
    pub up_proj: nn::Linear,
    pub down_proj: nn::Linear,
}
impl_module_params!(MiniMaxM3VLVisionMlp; gate_proj, up_proj, down_proj);

impl MiniMaxM3VLVisionMlp {
    pub fn new(config: &MiniMaxM3VisionConfig) -> Result<Self, Exception> {
        let (h, m) = (config.hidden_size, config.intermediate_size);
        Ok(Self {
            gate_proj: nn::LinearBuilder::new(h, m).bias(false).build()?,
            up_proj: nn::LinearBuilder::new(h, m).bias(false).build()?,
            down_proj: nn::LinearBuilder::new(m, h).bias(false).build()?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let g = nn::silu(&Module::forward(&mut self.gate_proj, x)?);
        let u = Module::forward(&mut self.up_proj, x)?;
        Module::forward(&mut self.down_proj, &g.multiply(&u))
    }
}

/// Single pre-RMSNorm transformer encoder block.
#[derive(Debug, Clone)]
pub struct MiniMaxM3VLVisionBlock {
    pub norm1: nn::RmsNorm,
    pub attn: MiniMaxM3VLVisionAttention,
    pub norm2: nn::RmsNorm,
    pub mlp: MiniMaxM3VLVisionMlp,
}
impl_module_params!(MiniMaxM3VLVisionBlock; norm1, attn, norm2, mlp);

impl MiniMaxM3VLVisionBlock {
    pub fn new(config: &MiniMaxM3VisionConfig) -> Result<Self, Exception> {
        let norm = || {
            nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()
        };
        Ok(Self {
            norm1: norm()?,
            attn: MiniMaxM3VLVisionAttention::new(config)?,
            norm2: norm()?,
            mlp: MiniMaxM3VLVisionMlp::new(config)?,
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, Exception> {
        let normed1 = Module::forward(&mut self.norm1, x)?;
        let h = x.add(&self.attn.forward(&normed1, cos, sin, mask)?);
        let normed2 = Module::forward(&mut self.norm2, &h)?;
        Ok(h.add(&self.mlp.forward(&normed2)?))
    }
}

/// MiniMax-M3-VL vision encoder (`vision_tower.*`).
#[derive(Debug, Clone)]
pub struct MiniMaxM3VLVisionModel {
    pub config: MiniMaxM3VisionConfig,
    pub patch_embed: MiniMaxM3VLPatchEmbed,
    pub blocks: Vec<MiniMaxM3VLVisionBlock>,
    pub norm: nn::RmsNorm,
}
impl_module_params!(MiniMaxM3VLVisionModel; patch_embed, blocks, norm);

impl MiniMaxM3VLVisionModel {
    pub fn new(config: MiniMaxM3VisionConfig) -> Result<Self, Exception> {
        config.validate()?;
        let patch_embed = MiniMaxM3VLPatchEmbed::new(&config)?;
        let blocks = (0..config.num_hidden_layers)
            .map(|_| MiniMaxM3VLVisionBlock::new(&config))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        Ok(Self {
            config,
            patch_embed,
            blocks,
            norm,
        })
    }

    /// Encode flattened tubelet patches `[total_patches, C * T_p * p * p]` with
    /// explicit `[T, H, W]` patch grids. Returns `[total_patches, hidden_size]`.
    pub fn forward_patches(
        &mut self,
        patches: &Array,
        grid_thw: &[[usize; 3]],
    ) -> Result<Array, Exception> {
        if grid_thw.is_empty() {
            return Err(Exception::custom(
                "MiniMaxM3VLVisionModel: grid_thw must be non-empty",
            ));
        }
        let lengths: Vec<usize> = grid_thw.iter().map(|&[t, h, w]| t * h * w).collect();
        let total: usize = lengths.iter().sum();
        let embedded = self.patch_embed.forward(patches)?;
        if embedded.dim(0) as usize != total {
            return Err(Exception::custom(format!(
                "MiniMaxM3VLVisionModel: got {} patch rows but grid_thw sums to {total}",
                embedded.dim(0)
            )));
        }
        let mut x = ops::expand_dims(&embedded, 0);
        let (cos, sin) =
            build_3d_axial_rope(grid_thw, self.config.head_dim(), self.config.rope_theta)?;
        let mask = build_block_diag_mask(&lengths).map(|m| m.as_dtype(x.dtype_raw()));
        for block in &mut self.blocks {
            x = block.forward(&x, &cos, &sin, mask.as_ref())?;
        }
        let out = Module::forward(&mut self.norm, &x)?;
        Ok(out.reshape(&[total as i32, self.config.hidden_size]))
    }

    /// Encode 2D flattened patches (requiring `grid_thw`), 4D images
    /// `[B, C, H, W]`, or 5D videos `[B, C, T, H, W]`. Returns
    /// `(hidden_states [total_patches, hidden_size], effective_grid_thw)`.
    pub fn forward(
        &mut self,
        pixel_values: &Array,
        grid_thw: Option<&[[usize; 3]]>,
    ) -> Result<(Array, Vec<[usize; 3]>), Exception> {
        let (patches, grids) = match pixel_values.ndim() {
            2 => {
                let grids = grid_thw
                    .ok_or_else(|| {
                        Exception::custom(
                            "MiniMaxM3VLVisionModel: 2D flattened patches require explicit grid_thw",
                        )
                    })?
                    .to_vec();
                (pixel_values.clone(), grids)
            }
            4 => self.patch_embed.patchify_4d(pixel_values)?,
            5 => self.patch_embed.patchify_5d(pixel_values)?,
            d => {
                return Err(Exception::custom(format!(
                    "MiniMaxM3VLVisionModel: unsupported pixel_values rank {d} (expected 2, 4, or 5)"
                )));
            }
        };
        let hidden = self.forward_patches(&patches, &grids)?;
        Ok((hidden, grids))
    }

    /// Load weights from a sanitized map (`vision_tower.*`).
    pub fn load_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let mut report = LoadReport::default();
        let proj_key = "vision_tower.patch_embed.proj.weight";
        if let Some(w) = weights.get(proj_key) {
            let flat = flatten_conv3d_weight(w)?;
            self.patch_embed.proj.weight = pmetal_runtime::compat::Param::new(flat);
            report.loaded += 1;
        } else {
            report.skipped.push(proj_key.to_string());
        }
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let bp = format!("vision_tower.blocks.{i}");
            load_param(
                &mut block.norm1.weight,
                weights,
                &format!("{bp}.norm1.weight"),
                &mut report,
            );
            load_linear(
                &mut block.attn.q_proj,
                weights,
                &format!("{bp}.attn.q_proj"),
                &mut report,
            );
            load_linear(
                &mut block.attn.k_proj,
                weights,
                &format!("{bp}.attn.k_proj"),
                &mut report,
            );
            load_linear(
                &mut block.attn.v_proj,
                weights,
                &format!("{bp}.attn.v_proj"),
                &mut report,
            );
            load_linear(
                &mut block.attn.o_proj,
                weights,
                &format!("{bp}.attn.o_proj"),
                &mut report,
            );
            load_param(
                &mut block.norm2.weight,
                weights,
                &format!("{bp}.norm2.weight"),
                &mut report,
            );
            load_linear(
                &mut block.mlp.gate_proj,
                weights,
                &format!("{bp}.mlp.gate_proj"),
                &mut report,
            );
            load_linear(
                &mut block.mlp.up_proj,
                weights,
                &format!("{bp}.mlp.up_proj"),
                &mut report,
            );
            load_linear(
                &mut block.mlp.down_proj,
                weights,
                &format!("{bp}.mlp.down_proj"),
                &mut report,
            );
        }
        load_param(
            &mut self.norm.weight,
            weights,
            "vision_tower.norm.weight",
            &mut report,
        );
        Ok(report)
    }
}

/// Spatial patch merger (`patch_merge_mlp.*`): groups `m × m` neighboring spatial
/// patches, applies RMSNorm, and runs a 2-layer exact-GELU MLP.
#[derive(Debug, Clone)]
pub struct MiniMaxM3VLPatchMerger {
    pub norm: nn::RmsNorm,
    pub fc1: nn::Linear,
    pub fc2: nn::Linear,
    pub spatial_merge_size: i32,
}
impl_module_params!(MiniMaxM3VLPatchMerger; norm, fc1, fc2);

impl MiniMaxM3VLPatchMerger {
    pub fn new(
        vision_hidden_size: i32,
        spatial_merge_size: i32,
        out_hidden_size: i32,
        rms_norm_eps: f32,
    ) -> Result<Self, Exception> {
        if vision_hidden_size <= 0 || spatial_merge_size <= 0 || out_hidden_size <= 0 {
            return Err(Exception::custom(
                "MiniMaxM3VLPatchMerger: dimensions and spatial_merge_size must be > 0",
            ));
        }
        let merged_dim = vision_hidden_size * spatial_merge_size * spatial_merge_size;
        Ok(Self {
            norm: nn::RmsNormBuilder::new(merged_dim)
                .eps(rms_norm_eps)
                .build()?,
            fc1: nn::LinearBuilder::new(merged_dim, merged_dim)
                .bias(false)
                .build()?,
            fc2: nn::LinearBuilder::new(merged_dim, out_hidden_size)
                .bias(false)
                .build()?,
            spatial_merge_size,
        })
    }

    /// Merge `[total_patches, vision_hidden_size]` according to `grid_thw` into
    /// `[total_merged_tokens, out_hidden_size]`.
    pub fn forward(
        &mut self,
        features: &Array,
        grid_thw: &[[usize; 3]],
    ) -> Result<Array, Exception> {
        if features.ndim() != 2 {
            return Err(Exception::custom(format!(
                "MiniMaxM3VLPatchMerger: expected 2D features [N, C], got shape {:?}",
                features.shape()
            )));
        }
        let m = self.spatial_merge_size as usize;
        let c = features.dim(1);
        let total: usize = grid_thw.iter().map(|&[t, h, w]| t * h * w).sum();
        if features.dim(0) as usize != total {
            return Err(Exception::custom(format!(
                "MiniMaxM3VLPatchMerger: got {} rows but grid_thw sums to {total}",
                features.dim(0)
            )));
        }
        let mut grouped = Vec::with_capacity(grid_thw.len());
        let mut offset = 0i32;
        for &[gt, gh, gw] in grid_thw {
            if gh % m != 0 || gw % m != 0 {
                return Err(Exception::custom(format!(
                    "MiniMaxM3VLPatchMerger: grid {gt}x{gh}x{gw} is not divisible by spatial_merge_size={m}"
                )));
            }
            let len = (gt * gh * gw) as i32;
            let slice = ops::slice_axis(features, 0, offset, offset + len);
            let merged = slice
                .reshape(&[
                    gt as i32,
                    (gh / m) as i32,
                    m as i32,
                    (gw / m) as i32,
                    m as i32,
                    c,
                ])
                .transpose_axes(&[0, 1, 3, 2, 4, 5])
                .reshape(&[(gt * (gh / m) * (gw / m)) as i32, c * (m * m) as i32]);
            grouped.push(merged);
            offset += len;
        }
        let refs: Vec<&Array> = grouped.iter().collect();
        let x = ops::concatenate_axis(&refs, 0);
        let h = Module::forward(&mut self.norm, &x)?;
        let h = gelu_erf(&Module::forward(&mut self.fc1, &h)?);
        Module::forward(&mut self.fc2, &h)
    }

    /// Load weights from a sanitized map (`patch_merger.*`).
    pub fn load_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let mut report = LoadReport::default();
        load_param(
            &mut self.norm.weight,
            weights,
            "patch_merger.norm.weight",
            &mut report,
        );
        load_linear(&mut self.fc1, weights, "patch_merger.fc1", &mut report);
        load_linear(&mut self.fc2, weights, "patch_merger.fc2", &mut report);
        Ok(report)
    }
}

/// 2-layer GELU multimodal projector (`multi_modal_projector.*`) mapping merged
/// vision features into the text model's `hidden_size`.
#[derive(Debug, Clone)]
pub struct MiniMaxM3VLMultiModalProjector {
    pub linear_1: nn::Linear,
    pub linear_2: nn::Linear,
}
impl_module_params!(MiniMaxM3VLMultiModalProjector; linear_1, linear_2);

impl MiniMaxM3VLMultiModalProjector {
    pub fn new(
        in_hidden_size: i32,
        projector_hidden_size: i32,
        text_hidden_size: i32,
    ) -> Result<Self, Exception> {
        if in_hidden_size <= 0 || projector_hidden_size <= 0 || text_hidden_size <= 0 {
            return Err(Exception::custom(
                "MiniMaxM3VLMultiModalProjector: dimensions must be > 0",
            ));
        }
        Ok(Self {
            linear_1: nn::LinearBuilder::new(in_hidden_size, projector_hidden_size)
                .bias(false)
                .build()?,
            linear_2: nn::LinearBuilder::new(projector_hidden_size, text_hidden_size)
                .bias(false)
                .build()?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let h = gelu_erf(&Module::forward(&mut self.linear_1, x)?);
        Module::forward(&mut self.linear_2, &h)
    }

    /// Load weights from a sanitized map (`mm_projector.*`).
    pub fn load_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let mut report = LoadReport::default();
        load_linear(
            &mut self.linear_1,
            weights,
            "mm_projector.linear_1",
            &mut report,
        );
        load_linear(
            &mut self.linear_2,
            weights,
            "mm_projector.linear_2",
            &mut report,
        );
        Ok(report)
    }
}

// ============================================================================
// Weight Key Sanitizers
// ============================================================================

const VISION_PREFIXES: &[&str] = &[
    "vision_tower.",
    "patch_merge_mlp.",
    "multi_modal_projector.",
];

/// Returns `true` when `key` belongs to the MiniMax-M3-VL vision tower, patch
/// merger, or multimodal projector (with or without a leading `model.` prefix).
pub fn is_minimax_m3_vl_vision_key(key: &str) -> bool {
    let stripped = key.strip_prefix("model.").unwrap_or(key);
    VISION_PREFIXES.iter().any(|p| stripped.starts_with(p))
}

/// Sanitize a single MiniMax-M3-VL vision/merger/projector checkpoint key into
/// the parameter naming expected by [`MiniMaxM3ForCausalLM`](super::MiniMaxM3ForCausalLM).
/// Returns `None` for non-vision keys.
pub fn sanitize_minimax_m3_vision_key(key: &str) -> Option<String> {
    let stripped = key.strip_prefix("model.").unwrap_or(key);
    if let Some(rest) = stripped.strip_prefix("vision_tower.") {
        let mut k = format!("vision_tower.{rest}");
        k = k.replace(".layers.", ".blocks.");
        k = k.replace(".input_layernorm.", ".norm1.");
        k = k.replace(".post_attention_layernorm.", ".norm2.");
        k = k.replace(".self_attn.out_proj.", ".attn.o_proj.");
        k = k.replace(".self_attn.", ".attn.");
        return Some(k);
    }
    if let Some(rest) = stripped.strip_prefix("patch_merge_mlp.") {
        return Some(format!("patch_merger.{rest}"));
    }
    if let Some(rest) = stripped.strip_prefix("multi_modal_projector.") {
        return Some(format!("mm_projector.{rest}"));
    }
    None
}

fn flatten_conv3d_weight(w: &Array) -> Result<Array, Exception> {
    match w.ndim() {
        2 => Ok(w.clone()),
        5 => {
            let out_c = w.dim(0);
            let in_dim = w.dim(1) * w.dim(2) * w.dim(3) * w.dim(4);
            Ok(w.reshape(&[out_c, in_dim]))
        }
        d => Err(Exception::custom(format!(
            "MiniMaxM3VLPatchEmbed: expected 2D or 5D Conv3d weight, got rank {d} ({:?})",
            w.shape()
        ))),
    }
}

/// Filter and sanitize all vision/merger/projector tensors in a checkpoint map,
/// flattening any 5D Conv3d `patch_embed.proj.weight` to 2D.
pub fn sanitize_minimax_m3_vision_weights(
    weights: HashMap<String, Array>,
) -> Result<HashMap<String, Array>, Exception> {
    let mut out = HashMap::new();
    for (k, v) in weights {
        let Some(nk) = sanitize_minimax_m3_vision_key(&k) else {
            continue;
        };
        let value = if nk == "vision_tower.patch_embed.proj.weight" {
            flatten_conv3d_weight(&v)?
        } else {
            v
        };
        if out.insert(nk.clone(), value).is_some() {
            return Err(Exception::custom(format!(
                "duplicate MiniMax-M3-VL vision parameter {nk}"
            )));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::minimax_m3::{
        MiniMaxM3Config, MiniMaxM3ForCausalLM, load_minimax_m3_weights,
    };
    use crate::loader::LoadPolicy;
    use pmetal_runtime::compat::ModuleParametersExt;

    fn tiny_vision_config() -> MiniMaxM3VisionConfig {
        MiniMaxM3VisionConfig {
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2, // head_dim = 8
            patch_size: 2,
            temporal_patch_size: 2,
            in_channels: 3,
            spatial_merge_size: 2,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            out_hidden_size: 12,
        }
    }

    #[test]
    fn vision_config_defaults_and_text_config_roundtrip() {
        let vcfg = MiniMaxM3VisionConfig::default();
        assert_eq!(vcfg.patch_size, 14);
        assert_eq!(vcfg.temporal_patch_size, 2);
        assert_eq!(vcfg.in_channels, 3);
        assert_eq!(vcfg.spatial_merge_size, 2);
        vcfg.validate().unwrap();

        let text_json = r#"{
            "model_type": "minimax_m3",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "layer_types": ["full_attention"]
        }"#;
        let cfg: MiniMaxM3Config = serde_json::from_str(text_json).unwrap();
        assert!(cfg.vision_config.is_none());
        assert!(cfg.image_token_index.is_none());
        assert!(cfg.spatial_merge_size.is_none());
        assert!(cfg.projector_hidden_size.is_none());
        let serialized = serde_json::to_string(&cfg).unwrap();
        assert!(!serialized.contains("vision_config"));
        assert!(!serialized.contains("image_token_index"));
        assert!(!serialized.contains("spatial_merge_size"));
        assert!(!serialized.contains("projector_hidden_size"));

        // Alias `image_token_id` deserializes cleanly.
        let alias_json =
            r#"{ "image_token_id": 151655, "spatial_merge_size": 2, "projector_hidden_size": 24 }"#;
        let alias_cfg: MiniMaxM3Config = serde_json::from_str(alias_json).unwrap();
        assert_eq!(alias_cfg.image_token_index, Some(151655));
        assert_eq!(alias_cfg.spatial_merge_size, Some(2));
        assert_eq!(alias_cfg.projector_hidden_size, Some(24));

        // Invalid vision config is rejected.
        let mut bad = tiny_vision_config();
        bad.num_attention_heads = 3;
        assert!(bad.validate().is_err());
    }

    #[test]
    #[serial_test::serial]
    fn conv3d_patch_embed_matches_direct_5d_sum() {
        let cfg = tiny_vision_config();
        let mut embed = MiniMaxM3VLPatchEmbed::new(&cfg).unwrap();
        let (b, c, t, h, w) = (1i32, 3i32, 4i32, 4i32, 6i32);
        let (tp, p) = (cfg.temporal_patch_size, cfg.patch_size);
        let out_c = cfg.hidden_size;

        let x_data: Vec<f32> = (0..(b * c * t * h * w))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let w_data: Vec<f32> = (0..(out_c * c * tp * p * p))
            .map(|i| ((i % 11) as f32 - 5.0) * 0.07)
            .collect();
        let x = Array::from_f32_slice(&x_data, &[b, c, t, h, w]);
        let w_flat = Array::from_f32_slice(&w_data, &[out_c, c * tp * p * p]);
        embed.proj.weight = pmetal_runtime::compat::Param::new(w_flat);

        let (patches, grids) = embed.patchify_5d(&x).unwrap();
        assert_eq!(grids, vec![[2, 2, 3]]);
        let out = embed.forward(&patches).unwrap();
        out.eval();
        let got = out.as_slice::<f32>();

        // Independent scalar Conv3d loop reference.
        let (gt, gh, gw) = (t / tp, h / p, w / p);
        let mut max_diff = 0.0f32;
        for ti in 0..gt {
            for hi in 0..gh {
                for wi in 0..gw {
                    let patch_idx = ((ti * gh + hi) * gw + wi) as usize;
                    for o in 0..out_c {
                        let mut acc = 0.0f32;
                        for ci in 0..c {
                            for dt in 0..tp {
                                for dh in 0..p {
                                    for dw in 0..p {
                                        let xi = ((((ci * t + ti * tp + dt) * h + hi * p + dh) * w)
                                            + wi * p
                                            + dw)
                                            as usize;
                                        let wi_idx =
                                            ((((o * c + ci) * tp + dt) * p + dh) * p + dw) as usize;
                                        acc += x_data[xi] * w_data[wi_idx];
                                    }
                                }
                            }
                        }
                        let diff = (got[patch_idx * out_c as usize + o as usize] - acc).abs();
                        max_diff = max_diff.max(diff);
                    }
                }
            }
        }
        assert!(max_diff < 1e-5, "Conv3d patch embed diff {max_diff}");

        // 4D image matches 5D repeated frames.
        let img_data: Vec<f32> = (0..(b * c * h * w))
            .map(|i| ((i % 9) as f32 - 4.0) * 0.15)
            .collect();
        let img = Array::from_f32_slice(&img_data, &[b, c, h, w]);
        let (p4, g4) = embed.patchify_4d(&img).unwrap();
        assert_eq!(g4, vec![[1, 2, 3]]);
        assert_eq!(p4.shape(), &[6, c * tp * p * p]);
    }

    #[test]
    #[serial_test::serial]
    fn axial_3d_rope_norm_preserving_and_2d_reduction() {
        let head_dim = 8;
        let grids = [[1, 2, 2], [2, 2, 2]];
        let (cos, sin) = build_3d_axial_rope(&grids, head_dim, 10_000.0).unwrap();
        assert_eq!(cos.shape(), &[1, 1, 12, 4]);
        assert_eq!(sin.shape(), &[1, 1, 12, 4]);

        // For single-frame image [1, 2, 2], temporal pair (index 0) is identity (cos=1, sin=0).
        cos.eval();
        sin.eval();
        let c_slice = cos.as_slice::<f32>();
        let s_slice = sin.as_slice::<f32>();
        for p in 0..4 {
            assert!((c_slice[p * 4] - 1.0).abs() < 1e-6);
            assert!(s_slice[p * 4].abs() < 1e-6);
        }

        // Pure 2D reduction at head_dim = 4.
        assert_eq!(axial_rope_axis_dims(4), (0, 1, 1));
        assert_eq!(axial_rope_axis_dims(12), (2, 2, 2));

        // Orthogonal (norm-preserving) rotation.
        let x_vals: Vec<f32> = (0..(2 * 12 * 8))
            .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
            .collect();
        let x = Array::from_f32_slice(&x_vals, &[1, 2, 12, 8]);
        let rx = apply_axial_rope(&x, &cos, &sin);
        let n0 = x.multiply(&x).sum_axis(-1, false);
        let n1 = rx.multiply(&rx).sum_axis(-1, false);
        let max_err = n0.subtract(&n1).abs().max(None).item_f32();
        assert!(max_err < 1e-5, "RoPE norm drift {max_err}");
    }

    #[test]
    #[serial_test::serial]
    fn patch_merger_and_projector_shapes_and_validation() {
        let cfg = tiny_vision_config();
        let mut merger = MiniMaxM3VLPatchMerger::new(
            cfg.hidden_size,
            cfg.spatial_merge_size,
            cfg.out_hidden_size,
            cfg.rms_norm_eps,
        )
        .unwrap();
        let mut proj = MiniMaxM3VLMultiModalProjector::new(cfg.out_hidden_size, 24, 32).unwrap();

        let grids = [[1, 4, 4], [2, 2, 4]]; // 16 + 16 = 32 patches -> 4 + 4 = 8 merged
        let feats = Array::ones_f32(&[32, cfg.hidden_size]);
        let merged = merger.forward(&feats, &grids).unwrap();
        assert_eq!(merged.shape(), &[8, cfg.out_hidden_size]);
        let projected = proj.forward(&merged).unwrap();
        assert_eq!(projected.shape(), &[8, 32]);

        // Odd spatial dimension must error cleanly.
        let bad_feats = Array::ones_f32(&[9, cfg.hidden_size]);
        assert!(merger.forward(&bad_feats, &[[1, 3, 3]]).is_err());
    }

    #[test]
    #[serial_test::serial]
    fn vision_key_sanitizer_and_loader() {
        let cfg = tiny_vision_config();
        let mut raw = HashMap::new();
        raw.insert(
            "vision_tower.patch_embed.proj.weight".to_string(),
            Array::ones_f32(&[16, 3, 2, 2, 2]),
        );
        raw.insert(
            "model.vision_tower.layers.0.input_layernorm.weight".to_string(),
            Array::ones_f32(&[16]),
        );
        raw.insert(
            "vision_tower.blocks.0.self_attn.out_proj.weight".to_string(),
            Array::ones_f32(&[16, 16]),
        );
        raw.insert(
            "patch_merge_mlp.norm.weight".to_string(),
            Array::ones_f32(&[64]),
        );
        raw.insert(
            "multi_modal_projector.linear_1.weight".to_string(),
            Array::ones_f32(&[24, 12]),
        );
        raw.insert(
            "language_model.model.norm.weight".to_string(),
            Array::ones_f32(&[32]),
        );
        assert!(is_minimax_m3_vl_vision_key("vision_tower.norm.weight"));
        assert!(is_minimax_m3_vl_vision_key(
            "model.patch_merge_mlp.fc1.weight"
        ));
        assert!(!is_minimax_m3_vl_vision_key(
            "language_model.model.norm.weight"
        ));

        let clean = sanitize_minimax_m3_vision_weights(raw).unwrap();
        assert_eq!(
            clean["vision_tower.patch_embed.proj.weight"].shape(),
            &[16, 24]
        );
        assert!(clean.contains_key("vision_tower.blocks.0.norm1.weight"));
        assert!(clean.contains_key("vision_tower.blocks.0.attn.o_proj.weight"));
        assert!(clean.contains_key("patch_merger.norm.weight"));
        assert!(clean.contains_key("mm_projector.linear_1.weight"));
        assert!(!clean.contains_key("language_model.model.norm.weight"));

        let mut tower = MiniMaxM3VLVisionModel::new(cfg).unwrap();
        let report = tower.load_weights(&clean).unwrap();
        assert!(report.loaded >= 3);
    }

    #[test]
    #[serial_test::serial]
    fn multimodal_scatter_and_incremental_sparse_kv_decode() {
        let raw: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/minimax_sparse.json"))
                .unwrap();
        let mut text_cfg: MiniMaxM3Config =
            serde_json::from_value(raw["text_config"].clone()).unwrap();
        let vcfg = tiny_vision_config();
        let img_tok = 47i32;
        text_cfg.vision_config = Some(vcfg.clone());
        text_cfg.image_token_index = Some(img_tok);
        text_cfg.projector_hidden_size = Some(24);
        text_cfg.validate().unwrap();

        let mut model = MiniMaxM3ForCausalLM::new(text_cfg).unwrap();
        assert!(!model.has_vision());
        // Calling forward_multimodal before attach_vision fails loudly.
        let grids = [[1usize, 4, 4]]; // 16 patches -> merge 2x2 -> 4 image tokens
        let patches_a = Array::from_f32_slice(
            &(0..(16 * vcfg.patch_dim() as usize))
                .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
                .collect::<Vec<_>>(),
            &[16, vcfg.patch_dim()],
        );
        let patches_b = patches_a.add_scalar(0.75);
        let full_ids =
            Array::from_i32_slice(&[1, img_tok, img_tok, img_tok, img_tok, 5, 6, 7, 8, 9])
                .reshape(&[1, 10]);
        assert!(
            model
                .forward_multimodal(&full_ids, &patches_a, &grids, None, None, None, None, None)
                .is_err()
        );

        // Attach vision tower lazily post-construction.
        model.attach_vision(vcfg).unwrap();
        assert!(model.has_vision());
        model.eval().unwrap();

        // Wrong number of image placeholder tokens fails cleanly.
        let bad_ids = Array::from_i32_slice(&[1, img_tok, img_tok, 5]).reshape(&[1, 4]);
        assert!(
            model
                .forward_multimodal(&bad_ids, &patches_a, &grids, None, None, None, None, None)
                .is_err()
        );

        // Uncached reference logits over full sequence (crosses sparse block budget 2*3=6).
        let want_a = model
            .forward_multimodal(&full_ids, &patches_a, &grids, None, None, None, None, None)
            .unwrap();
        let want_b = model
            .forward_multimodal(&full_ids, &patches_b, &grids, None, None, None, None, None)
            .unwrap();
        want_a.eval();
        want_b.eval();
        let pixel_sensitivity = want_a.subtract(&want_b).abs().max(None).item_f32();
        assert!(
            pixel_sensitivity > 1e-4,
            "expected image scatter to change logits, diff={pixel_sensitivity}"
        );

        // Multimodal prefill (0..7) + incremental sparse-KV decode (7..10).
        let mut kv = model.create_cache(32);
        let prefill_ids = full_ids.slice(&[0, 0], &[1, 7]);
        let prefill_logits = model
            .forward_multimodal(
                &prefill_ids,
                &patches_a,
                &grids,
                None,
                None,
                Some(&mut kv),
                None,
                None,
            )
            .unwrap();
        prefill_logits.eval();
        let prefill_err = prefill_logits
            .subtract(&want_a.slice(&[0, 0, 0], &[1, 7, 48]))
            .abs()
            .max(None)
            .item_f32();
        assert!(prefill_err < 2e-4, "prefill err {prefill_err}");

        for step in 7..10 {
            let tok = full_ids.slice(&[0, step], &[1, step + 1]);
            let logits = model
                .forward_with_cache_last(&tok, None, Some(&mut kv))
                .unwrap();
            logits.eval();
            let err = logits
                .subtract(&want_a.slice(&[0, step, 0], &[1, step + 1, 48]))
                .abs()
                .max(None)
                .item_f32();
            assert!(err < 2e-4, "decode step {step} err {err}");
            for slot in 0..4 {
                assert_eq!(kv.rope_offset_for(slot), step + 1);
            }
        }
    }

    #[test]
    #[serial_test::serial]
    fn strict_text_only_load_skips_vision_prefixes() {
        let cfg = MiniMaxM3Config {
            vocab_size: 16,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: Some(1),
            head_dim: Some(4),
            layer_types: Some(vec!["full_attention".to_string()]),
            num_local_experts: 0,
            first_k_dense_replace: 1,
            tie_word_embeddings: true,
            ..Default::default()
        };
        let src = MiniMaxM3ForCausalLM::new(cfg.clone()).unwrap();
        src.eval().unwrap();
        let mut tensors = Vec::new();
        let mut owned = Vec::new();
        for (name, arr) in src.flatten_params() {
            arr.eval();
            let data: Vec<u8> = arr
                .as_slice::<f32>()
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect();
            let shape: Vec<usize> = arr.shape().iter().map(|&d| d as usize).collect();
            owned.push((name.to_string(), shape, data));
        }
        // Extra vision/merger/projector tensors that must be skipped on strict text load.
        for extra in [
            "vision_tower.norm.weight",
            "patch_merge_mlp.norm.weight",
            "multi_modal_projector.linear_1.weight",
        ] {
            owned.push((extra.to_string(), vec![4], vec![0u8; 16]));
        }
        for (name, shape, data) in &owned {
            tensors.push((
                name.as_str(),
                safetensors::tensor::TensorView::new(
                    safetensors::Dtype::F32,
                    shape.clone(),
                    data.as_slice(),
                )
                .unwrap(),
            ));
        }
        let dir = tempfile::tempdir().unwrap();
        safetensors::serialize_to_file(tensors, None, &dir.path().join("model.safetensors"))
            .unwrap();

        let mut dst = MiniMaxM3ForCausalLM::new_for_loading(cfg).unwrap();
        assert!(!dst.has_vision());
        load_minimax_m3_weights(&mut dst, dir.path(), &LoadPolicy::strict()).unwrap();
        assert!(!dst.has_vision());
    }
}
