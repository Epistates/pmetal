//! Vision encoder and image preprocessing for Thinking Machines Inkling 2.
//!
//! Mirrors `Inkling2ImageProcessor` (`image_processing_inkling2.py`) and
//! `Inkling2VisionModel` (`modeling_inkling2.py`), loading `model.visual.*`
//! tensors strictly from `safetensors` checkpoints.

use std::collections::HashMap;
use std::path::Path;

use pmetal_runtime::compat::ops::{concatenate_axis, cos, sin, slice_axis, take_axis};
use pmetal_runtime::compat::{Array, Dtype, Exception, ModuleParametersExt, Param, nn};
use pmetal_runtime::{check_unobserved_error, impl_module_params};

use super::config::{Inkling2Config, Inkling2VisionConfig};
use crate::architectures::utils::gelu_erf;
use crate::loader::{LoadError, load_weights_filtered_raw};

/// Preprocessed Inkling 2 image ready for encoding on the vision tower.
///
/// Stores plain Rust buffers so it can be constructed off the GPU/model thread
/// (e.g. inside HTTP request workers in `pmetal-serve`).
#[derive(Debug, Clone)]
pub struct Inkling2ProcessedImage {
    /// Patchified image tiles `[num_tokens, tile_size, tile_size, 3]` normalized to ~`[-1, 1]`.
    pixel_values_data: Vec<f32>,
    /// Grid `(temporal=1, token_rows, token_cols)` matching `image_grid_thw`.
    pub grid_thw: [i32; 3],
    /// Number of language-model image token placeholders (`rows * cols`).
    pub num_tokens: usize,
    /// Side length in pixels per image token (`patch_size * spatial_merge_size = 40`).
    pub tile_size: usize,
}

impl Inkling2ProcessedImage {
    /// Materialize the `[num_tokens, tile_size, tile_size, 3]` MLX float32 array.
    pub fn pixel_values(&self) -> Array {
        let t = self.tile_size as i32;
        Array::from_f32_slice(&self.pixel_values_data, &[self.num_tokens as i32, t, t, 3])
    }
}

/// CPU image preprocessor matching HuggingFace `Inkling2ImageProcessor`.
#[derive(Debug, Clone)]
pub struct Inkling2ImageProcessor {
    /// Side length of one image-token tile in pixels (`40`).
    pub tile_size: usize,
    /// Placeholder token string (`"<|unused_200054|>"`).
    pub image_token: String,
    /// Placeholder token ID (`200054`).
    pub image_token_id: u32,
}

impl Inkling2ImageProcessor {
    /// Construct an image processor from [`Inkling2Config`].
    pub fn from_config(config: &Inkling2Config) -> Result<Self, String> {
        let vision = config
            .vision_config
            .as_ref()
            .ok_or_else(|| "Inkling2 config has no `vision_config`".to_string())?;
        Ok(Self {
            tile_size: vision.token_tile_size() as usize,
            image_token: "<|unused_200054|>".to_string(),
            image_token_id: config.image_token_id,
        })
    }

    /// Construct from a `model_dir` containing `config.json`.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self, String> {
        let cfg_path = model_dir.as_ref().join("config.json");
        let raw = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let cfg = Inkling2Config::from_config_json(&raw)
            .map_err(|e| format!("failed to parse {}: {e}", cfg_path.display()))?;
        Self::from_config(&cfg)
    }

    /// Composite RGBA pixels over an 8x8 checkerboard (204 / 153) matching `convert_to_rgb`.
    pub fn composite_rgba_to_rgb(
        width: usize,
        height: usize,
        rgba: &[u8],
    ) -> Result<Vec<u8>, String> {
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "image dimensions overflow".to_string())?;
        if rgba.len() != expected {
            return Err(format!(
                "RGBA buffer length {} does not match {width}x{height}x4 ({expected})",
                rgba.len()
            ));
        }
        let mut rgb = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            let block_y = y / 8;
            for x in 0..width {
                let block_x = x / 8;
                let bg = if (block_y + block_x) % 2 == 0 {
                    204i32
                } else {
                    153i32
                };
                let off = (y * width + x) * 4;
                let alpha = rgba[off + 3] as i32;
                let inv_alpha = 255 - alpha;
                for c in 0..3 {
                    let ch = rgba[off + c] as i32;
                    let composited = (ch * alpha + bg * inv_alpha + 127) / 255;
                    rgb.push(composited as u8);
                }
            }
        }
        Ok(rgb)
    }

    /// Preprocess packed row-major RGB (`channels == 3`) or RGBA (`channels == 4`) bytes.
    pub fn process_pixels(
        &self,
        width: usize,
        height: usize,
        channels: usize,
        data: &[u8],
    ) -> Result<Inkling2ProcessedImage, String> {
        if width == 0 || height == 0 {
            return Err("image dimensions must be non-zero".to_string());
        }
        match channels {
            3 => self.process_rgb(width, height, data),
            4 => {
                let rgb = Self::composite_rgba_to_rgb(width, height, data)?;
                self.process_rgb(width, height, &rgb)
            }
            _ => Err(format!(
                "unsupported channel count {channels} for Inkling 2 (expected 3 or 4)"
            )),
        }
    }

    /// Preprocess row-major RGB `u8` pixels `[height, width, 3]`.
    pub fn process_rgb(
        &self,
        width: usize,
        height: usize,
        rgb: &[u8],
    ) -> Result<Inkling2ProcessedImage, String> {
        if width == 0 || height == 0 {
            return Err("image dimensions must be non-zero".to_string());
        }
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| "image dimensions overflow".to_string())?;
        if rgb.len() != expected {
            return Err(format!(
                "RGB buffer length {} does not match {width}x{height}x3 ({expected})",
                rgb.len()
            ));
        }

        let tile = self.tile_size;
        let rows = height.div_ceil(tile);
        let cols = width.div_ceil(tile);
        let num_tokens = rows * cols;
        // HF processor pads with -1.0 on the 0..255 scale BEFORE rescaling (1/255) & normalizing ((x - 0.5) / 0.5).
        let pad_norm = ((-1.0f32 / 255.0) - 0.5) / 0.5;
        let mut out = vec![pad_norm; num_tokens * tile * tile * 3];

        for rt in 0..rows {
            for ct in 0..cols {
                let tile_idx = rt * cols + ct;
                let tile_base = tile_idx * tile * tile * 3;
                for dy in 0..tile {
                    let y = rt * tile + dy;
                    if y >= height {
                        continue;
                    }
                    for dx in 0..tile {
                        let x = ct * tile + dx;
                        if x >= width {
                            continue;
                        }
                        let src_off = (y * width + x) * 3;
                        let dst_off = tile_base + (dy * tile + dx) * 3;
                        for c in 0..3 {
                            let val = (rgb[src_off + c] as f32 / 255.0 - 0.5) / 0.5;
                            out[dst_off + c] = val;
                        }
                    }
                }
            }
        }

        Ok(Inkling2ProcessedImage {
            pixel_values_data: out,
            grid_thw: [1, rows as i32, cols as i32],
            num_tokens,
            tile_size: tile,
        })
    }
}

/// Replace each occurrence of `image_token` in `text` with `token_counts[i]` copies.
pub fn expand_image_placeholders(
    text: &str,
    image_token: &str,
    token_counts: &[usize],
) -> Result<String, String> {
    if token_counts.is_empty() {
        return Ok(text.to_string());
    }
    let parts: Vec<&str> = text.split(image_token).collect();
    let found = parts.len().saturating_sub(1);
    if found != token_counts.len() {
        return Err(format!(
            "prompt contains {found} `{image_token}` placeholder(s), expected {}",
            token_counts.len()
        ));
    }
    let mut out =
        String::with_capacity(text.len() + token_counts.iter().sum::<usize>() * image_token.len());
    out.push_str(parts[0]);
    for (idx, count) in token_counts.iter().enumerate() {
        for _ in 0..*count {
            out.push_str(image_token);
        }
        out.push_str(parts[idx + 1]);
    }
    Ok(out)
}

/// Concatenate `[freq_w, freq_h]` and repeat each frequency twice (`repeat_interleave(2)`),
/// then apply pairwise `(x1, x2) -> (-x2, x1)` rotary embeddings in `Float32`.
fn apply_axial_vision_rope(
    q: &Array,      // [seq_len, num_heads, head_dim]
    k: &Array,      // [seq_len, num_heads, head_dim]
    cos_2d: &Array, // [seq_len, 1, head_dim] f32
    sin_2d: &Array, // [seq_len, 1, head_dim] f32
) -> (Array, Array) {
    let rotate_pairwise = |x: &Array| -> Array {
        let seq = x.dim(0);
        let heads = x.dim(1);
        let half = x.dim(2) / 2;
        let pair = x.reshape(&[seq, heads, half, 2]);
        let x1 = slice_axis(&pair, 3, 0, 1);
        let x2 = slice_axis(&pair, 3, 1, 2);
        let neg_x2 = x2.multiply(&Array::from_f32(-1.0));
        concatenate_axis(&[&neg_x2, &x1], 3).reshape(&[seq, heads, half * 2])
    };

    let q_dtype = q.dtype_raw();
    let k_dtype = k.dtype_raw();
    let qf = q.as_dtype(Dtype::Float32.as_i32());
    let kf = k.as_dtype(Dtype::Float32.as_i32());
    let q_rot = qf
        .multiply(cos_2d)
        .add(&rotate_pairwise(&qf).multiply(sin_2d))
        .as_dtype(q_dtype);
    let k_rot = kf
        .multiply(cos_2d)
        .add(&rotate_pairwise(&kf).multiply(sin_2d))
        .as_dtype(k_dtype);
    (q_rot, k_rot)
}

/// Compute 2D axial rotary `(cos, sin)` `[1 + N_patches, 1, head_dim]` in `Float32`.
fn build_vision_rope_cos_sin(
    rows: usize,
    cols: usize,
    merge: usize,
    head_dim: i32,
    rope_theta: f32,
) -> (Array, Array) {
    let patch_h = rows * merge;
    let patch_w = cols * merge;
    let n_patches = patch_h * patch_w;
    let seq_len = 1 + n_patches;
    let spatial_dim = head_dim / 2;
    let n_freq = (spatial_dim / 2) as usize;

    let mut inv_freq = Vec::with_capacity(n_freq);
    for i in 0..n_freq {
        inv_freq.push(1.0f32 / rope_theta.powf((2 * i) as f32 / spatial_dim as f32));
    }

    let mut h_pos = Vec::with_capacity(seq_len);
    let mut w_pos = Vec::with_capacity(seq_len);
    // Token 0 is CLS at (0, 0).
    h_pos.push(0.0f32);
    w_pos.push(0.0f32);
    for rt in 0..rows {
        for ct in 0..cols {
            for ir in 0..merge {
                for ic in 0..merge {
                    h_pos.push((rt * merge + ir + 1) as f32);
                    w_pos.push((ct * merge + ic + 1) as f32);
                }
            }
        }
    }

    let h_arr = Array::from_f32_slice(&h_pos, &[seq_len as i32, 1]);
    let w_arr = Array::from_f32_slice(&w_pos, &[seq_len as i32, 1]);
    let freq_arr = Array::from_f32_slice(&inv_freq, &[1, n_freq as i32]);

    // `recomposition_frequencies`: concat([freq_w, freq_h], -1).repeat_interleave(2, -1)
    let angles_w = w_arr.matmul(&freq_arr); // [seq, n_freq]
    let angles_h = h_arr.matmul(&freq_arr); // [seq, n_freq]
    let cos_wh = concatenate_axis(&[&cos(&angles_w), &cos(&angles_h)], -1);
    let sin_wh = concatenate_axis(&[&sin(&angles_w), &sin(&angles_h)], -1);
    let cos_rep = concatenate_axis(&[&cos_wh.expand_dims(-1), &cos_wh.expand_dims(-1)], -1)
        .reshape(&[seq_len as i32, 1, head_dim]);
    let sin_rep = concatenate_axis(&[&sin_wh.expand_dims(-1), &sin_wh.expand_dims(-1)], -1)
        .reshape(&[seq_len as i32, 1, head_dim]);
    (cos_rep, sin_rep)
}

/// Precompute bilinear (`align_corners=false`, border-clamped) gather indices & weights
/// for spatial-merge-block patch order against a `side x side` position-embedding grid.
fn build_bilinear_pos_interp(
    rows: usize,
    cols: usize,
    merge: usize,
    side: usize,
) -> (Array, Array) {
    let patch_h = rows * merge;
    let patch_w = cols * merge;
    let n_patches = patch_h * patch_w;
    let mut indices = Vec::with_capacity(n_patches * 4);
    let mut weights = Vec::with_capacity(n_patches * 4);

    let axis_taps = |idx: usize, size: usize| -> ([i32; 2], [f32; 2]) {
        let src = (idx as f32 + 0.5) * (side as f32) / (size as f32) - 0.5;
        let fl = src.floor() as i32;
        let max_idx = (side as i32) - 1;
        let t0 = fl.clamp(0, max_idx);
        let t1 = (fl + 1).clamp(0, max_idx);
        let d0 = (src - fl as f32).abs();
        let d1 = (src - (fl as f32 + 1.0)).abs();
        let w0 = (1.0 - d0).max(0.0);
        let w1 = (1.0 - d1).max(0.0);
        ([t0, t1], [w0, w1])
    };

    for rt in 0..rows {
        for ct in 0..cols {
            for ir in 0..merge {
                let row = rt * merge + ir;
                let (ht, hw) = axis_taps(row, patch_h);
                for ic in 0..merge {
                    let col = ct * merge + ic;
                    let (wt, ww) = axis_taps(col, patch_w);
                    for a in 0..2 {
                        for b in 0..2 {
                            indices.push(ht[a] * (side as i32) + wt[b]);
                            weights.push(hw[a] * ww[b]);
                        }
                    }
                }
            }
        }
    }

    (
        Array::from_slice(&indices, &[n_patches as i32, 4]),
        Array::from_f32_slice(&weights, &[n_patches as i32, 4]),
    )
}

/// Multi-head bidirectional self-attention in the Inkling 2 vision backbone.
#[derive(Debug, Clone)]
pub struct Inkling2VisionAttention {
    /// Query projection (`hidden -> hidden`, bias).
    pub q_proj: nn::Linear,
    /// Key projection (`hidden -> hidden`, bias).
    pub k_proj: nn::Linear,
    /// Value projection (`hidden -> hidden`, bias).
    pub v_proj: nn::Linear,
    /// Output projection (`hidden -> hidden`, bias).
    pub out_proj: nn::Linear,
    /// Number of attention heads (`16`).
    pub num_heads: i32,
    /// Head dimension (`64`).
    pub head_dim: i32,
    /// Attention score scale `1 / sqrt(head_dim)`.
    pub scaling: f32,
}

impl_module_params!(Inkling2VisionAttention; q_proj, k_proj, v_proj, out_proj);

impl Inkling2VisionAttention {
    /// Construct a vision self-attention layer.
    pub fn new(config: &Inkling2VisionConfig) -> Result<Self, Exception> {
        let h = config.hidden_size;
        let num_heads = config.num_attention_heads;
        let head_dim = config.head_dim();
        Ok(Self {
            q_proj: nn::LinearBuilder::new(h, h).bias(true).build()?,
            k_proj: nn::LinearBuilder::new(h, h).bias(true).build()?,
            v_proj: nn::LinearBuilder::new(h, h).bias(true).build()?,
            out_proj: nn::LinearBuilder::new(h, h).bias(true).build()?,
            num_heads,
            head_dim,
            scaling: (head_dim as f32).powf(-0.5),
        })
    }

    /// Run single-image bidirectional self-attention over `[seq_len, hidden]`.
    pub fn forward(
        &mut self,
        hidden_states: &Array,
        cos_2d: &Array,
        sin_2d: &Array,
    ) -> Result<Array, Exception> {
        let seq_len = hidden_states.dim(0);
        let q =
            self.q_proj
                .forward(hidden_states)
                .reshape(&[seq_len, self.num_heads, self.head_dim]);
        let k =
            self.k_proj
                .forward(hidden_states)
                .reshape(&[seq_len, self.num_heads, self.head_dim]);
        let v =
            self.v_proj
                .forward(hidden_states)
                .reshape(&[seq_len, self.num_heads, self.head_dim]);

        let (q_rot, k_rot) = apply_axial_vision_rope(&q, &k, cos_2d, sin_2d);
        let q_h = q_rot.transpose_axes(&[1, 0, 2]); // [H, S, D]
        let k_h = k_rot.transpose_axes(&[1, 0, 2]); // [H, S, D]
        let v_h = v.transpose_axes(&[1, 0, 2]); // [H, S, D]

        let in_dtype = q_h.dtype_raw();
        let scale = Array::from_f32(self.scaling).as_dtype(in_dtype);
        let scores = q_h.matmul(&k_h.swap_axes(-1, -2)).multiply(&scale);
        let probs = scores.softmax_precise(-1).as_dtype(in_dtype);
        let out = probs
            .matmul(&v_h)
            .transpose_axes(&[1, 0, 2])
            .reshape(&[seq_len, self.num_heads * self.head_dim]);
        Ok(self.out_proj.forward(&out))
    }
}

/// Vision transformer MLP (`fc1 -> gelu_erf -> fc2`, checkpoint `mlp.c_fc` / `mlp.c_proj`).
#[derive(Debug, Clone)]
pub struct Inkling2VisionMLP {
    /// Up-projection (`mlp.c_fc`).
    pub fc1: nn::Linear,
    /// Down-projection (`mlp.c_proj`).
    pub fc2: nn::Linear,
}

impl_module_params!(Inkling2VisionMLP; fc1, fc2);

impl Inkling2VisionMLP {
    /// Construct a vision MLP block.
    pub fn new(config: &Inkling2VisionConfig) -> Result<Self, Exception> {
        let h = config.hidden_size;
        let inter = config.mlp_intermediate_size();
        Ok(Self {
            fc1: nn::LinearBuilder::new(h, inter).bias(true).build()?,
            fc2: nn::LinearBuilder::new(inter, h).bias(true).build()?,
        })
    }

    /// Forward pass `[N, hidden] -> [N, hidden]`.
    pub fn forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        let h = gelu_erf(&self.fc1.forward(hidden_states));
        Ok(self.fc2.forward(&h))
    }
}

/// Single LayerScale encoder layer in the Inkling 2 vision backbone.
#[derive(Debug, Clone)]
pub struct Inkling2VisionEncoderLayer {
    /// Pre-attention LayerNorm (`ln_1`).
    pub ln_1: nn::LayerNorm,
    /// Bidirectional self-attention (`self_attn`).
    pub self_attn: Inkling2VisionAttention,
    /// Post-attention LayerScale vector (`ls_1.gamma`).
    pub lambda_1: Param<Array>,
    /// Pre-MLP LayerNorm (`ln_2`).
    pub ln_2: nn::LayerNorm,
    /// Pointwise MLP (`mlp`).
    pub mlp: Inkling2VisionMLP,
    /// Post-MLP LayerScale vector (`ls_2.gamma`).
    pub lambda_2: Param<Array>,
}

impl_module_params!(Inkling2VisionEncoderLayer; ln_1, self_attn, lambda_1, ln_2, mlp, lambda_2);

impl Inkling2VisionEncoderLayer {
    /// Construct a vision encoder layer.
    pub fn new(config: &Inkling2VisionConfig) -> Result<Self, Exception> {
        let h = config.hidden_size;
        let init_gamma = Array::ones(&[h], Dtype::Bfloat16.as_i32());
        Ok(Self {
            ln_1: nn::LayerNormBuilder::new(h)
                .eps(config.layer_norm_eps)
                .build()?,
            self_attn: Inkling2VisionAttention::new(config)?,
            lambda_1: Param::new(init_gamma.clone()),
            ln_2: nn::LayerNormBuilder::new(h)
                .eps(config.layer_norm_eps)
                .build()?,
            mlp: Inkling2VisionMLP::new(config)?,
            lambda_2: Param::new(init_gamma),
        })
    }

    /// Run LayerNorm + Attention/MLP with LayerScale residual connections.
    pub fn forward(
        &mut self,
        hidden_states: &Array,
        cos_2d: &Array,
        sin_2d: &Array,
    ) -> Result<Array, Exception> {
        let dtype = hidden_states.dtype_raw();
        let normed1 = self.ln_1.forward(hidden_states);
        let attn_out = self.self_attn.forward(&normed1, cos_2d, sin_2d)?;
        let l1 = if self.lambda_1.as_ref().dtype_raw() == dtype {
            self.lambda_1.as_ref().clone()
        } else {
            self.lambda_1.as_ref().as_dtype(dtype)
        };
        let x = hidden_states.add(&attn_out.multiply(&l1));

        let normed2 = self.ln_2.forward(&x);
        let mlp_out = self.mlp.forward(&normed2)?;
        let l2 = if self.lambda_2.as_ref().dtype_raw() == dtype {
            self.lambda_2.as_ref().clone()
        } else {
            self.lambda_2.as_ref().as_dtype(dtype)
        };
        Ok(x.add(&mlp_out.multiply(&l2)))
    }
}

/// Patch embedding + interpolated 2D position embedding + CLS token prepend.
#[derive(Debug, Clone)]
pub struct Inkling2VisionEmbeddings {
    /// Patch linear projection `[hidden_size, num_channels * patch_size^2]` (no bias).
    pub patch_embedding: nn::Linear,
    /// Learned `[posemb_grid_size^2, hidden_size]` 2D position table.
    pub position_embedding: Param<Array>,
    /// Learned `[hidden_size]` class token embedding.
    pub class_embedding: Param<Array>,
    /// Learned `[hidden_size]` class token position offset.
    pub cls_position_embedding: Param<Array>,
    /// Patch spatial side (`20`).
    pub patch_size: usize,
    /// Spatial merge factor (`2`).
    pub merge_size: usize,
    /// Learned position grid side (`32`).
    pub grid_size: usize,
}

impl_module_params!(
    Inkling2VisionEmbeddings;
    patch_embedding, position_embedding, class_embedding, cls_position_embedding
);

impl Inkling2VisionEmbeddings {
    /// Construct vision embeddings module.
    pub fn new(config: &Inkling2VisionConfig) -> Result<Self, Exception> {
        let patch = config.patch_size() as usize;
        let merge = config.merge_size() as usize;
        let grid_size = config.posemb_grid_size as usize;
        let h = config.hidden_size;
        let in_feat = config.num_channels * (patch * patch) as i32;
        let bf16 = Dtype::Bfloat16.as_i32();
        Ok(Self {
            patch_embedding: nn::LinearBuilder::new(in_feat, h).bias(false).build()?,
            position_embedding: Param::new(Array::zeros(
                &[(grid_size * grid_size) as i32, h],
                bf16,
            )),
            class_embedding: Param::new(Array::zeros(&[h], bf16)),
            cls_position_embedding: Param::new(Array::zeros(&[h], bf16)),
            patch_size: patch,
            merge_size: merge,
            grid_size,
        })
    }

    /// Embed one processed image `[N_tok, tile, tile, 3]` -> `[1 + N_patches, hidden]`.
    pub fn forward(&mut self, img: &Inkling2ProcessedImage) -> Result<Array, Exception> {
        let n_tok = img.num_tokens as i32;
        let merge = self.merge_size as i32;
        let patch = self.patch_size as i32;
        let channels = self.patch_embedding.shape().1 / (patch * patch);
        let target_dtype = self.patch_embedding.weight.value.dtype_raw();

        let pv = img.pixel_values().as_dtype(target_dtype);
        let patches = pv
            .reshape(&[n_tok, merge, patch, merge, patch, channels])
            .transpose_axes(&[0, 1, 3, 2, 4, 5])
            .reshape(&[n_tok * merge * merge, patch * patch * channels]);
        let patch_emb = self.patch_embedding.forward(&patches); // [N_patches, hidden]

        let rows = img.grid_thw[1] as usize;
        let cols = img.grid_thw[2] as usize;
        let (interp_idx, interp_w) =
            build_bilinear_pos_interp(rows, cols, self.merge_size, self.grid_size);
        let n_patches = interp_idx.dim(0);
        let flat_idx = interp_idx.reshape(&[n_patches * 4]);
        let gathered = take_axis(
            &self
                .position_embedding
                .as_ref()
                .as_dtype(Dtype::Float32.as_i32()),
            &flat_idx,
            0,
        )
        .reshape(&[n_patches, 4, patch_emb.dim(1)]);
        let pos_emb = gathered
            .multiply(&interp_w.expand_dims(-1))
            .sum_axis(1, false)
            .as_dtype(target_dtype);

        let patches_with_pos = patch_emb.add(&pos_emb);
        let cls = self
            .class_embedding
            .as_ref()
            .as_dtype(target_dtype)
            .add(&self.cls_position_embedding.as_ref().as_dtype(target_dtype))
            .reshape(&[1, patch_emb.dim(1)]);
        Ok(concatenate_axis(&[&cls, &patches_with_pos], 0))
    }
}

/// Complete Inkling 2 vision tower (`model.visual.*`).
#[derive(Debug, Clone)]
pub struct Inkling2VisionModel {
    /// Patch + 2D position + CLS embeddings.
    pub embeddings: Inkling2VisionEmbeddings,
    /// Pre-encoder LayerNorm (`backbone.ln_pre`).
    pub ln_pre: nn::LayerNorm,
    /// 23 transformer encoder layers (`backbone.layers.*`).
    pub layers: Vec<Inkling2VisionEncoderLayer>,
    /// First projection of spatial-merge MLP (`proj_in`).
    pub proj_in: nn::Linear,
    /// Second projection into LLM hidden dimension (`proj_out`).
    pub proj_out: nn::Linear,
    /// Vision tower configuration.
    pub config: Inkling2VisionConfig,
}

impl_module_params!(Inkling2VisionModel; embeddings, ln_pre, layers, proj_in, proj_out);

impl Inkling2VisionModel {
    /// Construct an unpopulated vision tower from `config`.
    pub fn new(config: Inkling2VisionConfig) -> Result<Self, Exception> {
        let layers = (0..config.num_hidden_layers.max(0))
            .map(|_| Inkling2VisionEncoderLayer::new(&config))
            .collect::<Result<Vec<_>, _>>()?;
        let merge_sq = config.merge_size() * config.merge_size();
        Ok(Self {
            embeddings: Inkling2VisionEmbeddings::new(&config)?,
            ln_pre: nn::LayerNormBuilder::new(config.hidden_size)
                .eps(config.layer_norm_eps)
                .build()?,
            layers,
            proj_in: nn::LinearBuilder::new(
                merge_sq * config.hidden_size,
                config.projection_hidden_dim,
            )
            .bias(config.projector_bias)
            .build()?,
            proj_out: nn::LinearBuilder::new(config.projection_hidden_dim, config.text_hidden_size)
                .bias(config.projector_bias)
                .build()?,
            config,
        })
    }

    /// Encode one or more preprocessed images into `[total_image_tokens, text_hidden_size]`.
    pub fn encode_images(&mut self, images: &[Inkling2ProcessedImage]) -> Result<Array, Exception> {
        if images.is_empty() {
            let dtype = self.proj_out.weight.value.dtype_raw();
            return Ok(Array::zeros(&[0, self.config.text_hidden_size], dtype));
        }

        let merge = self.config.merge_size() as usize;
        let head_dim = self.config.head_dim();
        let rope_theta = self.config.rope_theta();

        let mut encoded_chunks = Vec::with_capacity(images.len());
        for img in images {
            let mut hidden = self.embeddings.forward(img)?;
            hidden = self.ln_pre.forward(&hidden);
            let rows = img.grid_thw[1] as usize;
            let cols = img.grid_thw[2] as usize;
            let (cos_2d, sin_2d) =
                build_vision_rope_cos_sin(rows, cols, merge, head_dim, rope_theta);

            for layer in &mut self.layers {
                hidden = layer.forward(&hidden, &cos_2d, &sin_2d)?;
            }

            let seq_len = hidden.dim(0);
            let patch_states = slice_axis(&hidden, 0, 1, seq_len); // drop CLS at index 0
            let merged_dim = (merge * merge) as i32 * hidden.dim(1);
            let merged = patch_states.reshape(&[img.num_tokens as i32, merged_dim]);
            let proj = gelu_erf(&self.proj_in.forward(&merged));
            let out = self.proj_out.forward(&proj);
            encoded_chunks.push(out);
        }

        if encoded_chunks.len() == 1 {
            Ok(encoded_chunks.pop().expect("single chunk"))
        } else {
            let refs: Vec<&Array> = encoded_chunks.iter().collect();
            Ok(concatenate_axis(&refs, 0))
        }
    }

    /// Evaluate all vision parameters on device.
    pub fn eval(&self) -> Result<(), Exception> {
        ModuleParametersExt::eval(self)
    }

    /// Strictly load `model.visual.*` weights from `model_dir`.
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, LoadError> {
        let model_dir = model_dir.as_ref();
        let cfg_path = model_dir.join("config.json");
        let cfg_raw = std::fs::read_to_string(&cfg_path)?;
        let cfg = Inkling2Config::from_config_json(&cfg_raw)
            .map_err(|e| LoadError::SafeTensors(format!("invalid Inkling 2 config.json: {e}")))?;
        let mut vision_cfg = cfg.vision_config.ok_or_else(|| {
            LoadError::SafeTensors("Inkling 2 config.json has no `vision_config`".to_string())
        })?;
        if let Some(text_cfg) = cfg.text_config.as_ref() {
            vision_cfg.text_hidden_size = text_cfg.hidden_size;
        }

        let mut model = Self::new(vision_cfg)?;
        let mut weights =
            load_weights_filtered_raw(model_dir, |key| key.starts_with("model.visual."))?;
        if weights.is_empty() {
            return Err(LoadError::MissingWeight(
                "model.visual.backbone.embeddings.patch_embedding.weight".to_string(),
            ));
        }

        let take = |map: &mut HashMap<String, Array>, key: &str| -> Result<Array, LoadError> {
            let arr = map
                .remove(key)
                .ok_or_else(|| LoadError::MissingWeight(key.to_string()))?;
            arr.eval();
            Ok(arr)
        };
        let assign_param = |param: &mut Param<Array>,
                            map: &mut HashMap<String, Array>,
                            key: &str|
         -> Result<(), LoadError> {
            let expected = param.as_ref().shape().to_vec();
            let w = take(map, key)?;
            if w.shape() != expected.as_slice() {
                return Err(LoadError::ShapeMismatch {
                    key: key.to_string(),
                    expected,
                    actual: w.shape().to_vec(),
                });
            }
            param.value = w;
            Ok(())
        };
        let assign_linear_weight = |linear: &mut nn::Linear,
                                    map: &mut HashMap<String, Array>,
                                    key: &str|
         -> Result<(), LoadError> {
            let (out_d, in_d) = linear.shape();
            let w = take(map, key)?;
            if w.shape() != [out_d, in_d] {
                return Err(LoadError::ShapeMismatch {
                    key: key.to_string(),
                    expected: vec![out_d, in_d],
                    actual: w.shape().to_vec(),
                });
            }
            linear.weight.value = w;
            Ok(())
        };
        let assign_linear = |linear: &mut nn::Linear,
                             map: &mut HashMap<String, Array>,
                             prefix: &str|
         -> Result<(), LoadError> {
            assign_linear_weight(linear, map, &format!("{prefix}.weight"))?;
            let bk = format!("{prefix}.bias");
            let out_d = linear.shape().0;
            let b = take(map, &bk)?;
            if b.shape() != [out_d] {
                return Err(LoadError::ShapeMismatch {
                    key: bk,
                    expected: vec![out_d],
                    actual: b.shape().to_vec(),
                });
            }
            linear.bias = Param::new(Some(b));
            Ok(())
        };
        let assign_ln = |ln: &mut nn::LayerNorm,
                         map: &mut HashMap<String, Array>,
                         prefix: &str|
         -> Result<(), LoadError> {
            let wk = format!("{prefix}.weight");
            let bk = format!("{prefix}.bias");
            let w = take(map, &wk)?;
            let b = take(map, &bk)?;
            if let Some(wp) = ln.weight.as_ref() {
                if w.shape() != wp.shape() {
                    return Err(LoadError::ShapeMismatch {
                        key: wk,
                        expected: wp.shape().to_vec(),
                        actual: w.shape().to_vec(),
                    });
                }
            }
            if let Some(bp) = ln.bias.as_ref() {
                if b.shape() != bp.shape() {
                    return Err(LoadError::ShapeMismatch {
                        key: bk,
                        expected: bp.shape().to_vec(),
                        actual: b.shape().to_vec(),
                    });
                }
            }
            ln.weight = Param::new(Some(w));
            ln.bias = Param::new(Some(b));
            Ok(())
        };

        assign_param(
            &mut model.embeddings.class_embedding,
            &mut weights,
            "model.visual.backbone.embeddings.class_embedding",
        )?;
        assign_param(
            &mut model.embeddings.cls_position_embedding,
            &mut weights,
            "model.visual.backbone.embeddings.cls_position_embedding",
        )?;
        assign_linear_weight(
            &mut model.embeddings.patch_embedding,
            &mut weights,
            "model.visual.backbone.embeddings.patch_embedding.weight",
        )?;
        assign_param(
            &mut model.embeddings.position_embedding,
            &mut weights,
            "model.visual.backbone.embeddings.position_embedding",
        )?;
        assign_ln(
            &mut model.ln_pre,
            &mut weights,
            "model.visual.backbone.ln_pre",
        )?;

        for (idx, layer) in model.layers.iter_mut().enumerate() {
            let lp = format!("model.visual.backbone.layers.{idx}");
            assign_ln(&mut layer.ln_1, &mut weights, &format!("{lp}.ln_1"))?;
            assign_ln(&mut layer.ln_2, &mut weights, &format!("{lp}.ln_2"))?;
            assign_param(
                &mut layer.lambda_1,
                &mut weights,
                &format!("{lp}.ls_1.gamma"),
            )?;
            assign_param(
                &mut layer.lambda_2,
                &mut weights,
                &format!("{lp}.ls_2.gamma"),
            )?;
            assign_linear(
                &mut layer.self_attn.q_proj,
                &mut weights,
                &format!("{lp}.self_attn.q_proj"),
            )?;
            assign_linear(
                &mut layer.self_attn.k_proj,
                &mut weights,
                &format!("{lp}.self_attn.k_proj"),
            )?;
            assign_linear(
                &mut layer.self_attn.v_proj,
                &mut weights,
                &format!("{lp}.self_attn.v_proj"),
            )?;
            assign_linear(
                &mut layer.self_attn.out_proj,
                &mut weights,
                &format!("{lp}.self_attn.out_proj"),
            )?;
            assign_linear(&mut layer.mlp.fc1, &mut weights, &format!("{lp}.mlp.c_fc"))?;
            assign_linear(
                &mut layer.mlp.fc2,
                &mut weights,
                &format!("{lp}.mlp.c_proj"),
            )?;
        }

        if model.config.projector_bias {
            assign_linear(&mut model.proj_in, &mut weights, "model.visual.proj_in")?;
            assign_linear(&mut model.proj_out, &mut weights, "model.visual.proj_out")?;
        } else {
            assign_linear_weight(
                &mut model.proj_in,
                &mut weights,
                "model.visual.proj_in.weight",
            )?;
            assign_linear_weight(
                &mut model.proj_out,
                &mut weights,
                "model.visual.proj_out.weight",
            )?;
        }

        if !weights.is_empty() {
            let mut leftover: Vec<String> = weights.into_keys().collect();
            leftover.sort();
            return Err(LoadError::SafeTensors(format!(
                "Inkling2 vision weight loading left {} unconsumed tensor(s): {:?}",
                leftover.len(),
                &leftover[..leftover.len().min(10)]
            )));
        }

        model.eval()?;
        check_unobserved_error().map_err(|e| {
            LoadError::SafeTensors(format!("Inkling2 vision weight loading failed: {e}"))
        })?;
        Ok(model)
    }
}

/// Splice projected vision features `[N_img, hidden]` into `text_embeds` `[1, seq_len, hidden]`
/// at every position where `input_ids[pos] == image_token_id`.
pub fn merge_inkling2_image_features(
    text_embeds: &Array,
    input_ids: &[u32],
    image_features: &Array,
    image_token_id: u32,
) -> Result<Array, Exception> {
    if text_embeds.ndim() != 3 || text_embeds.dim(0) != 1 {
        return Err(Exception::custom(format!(
            "merge_inkling2_image_features expects [1, seq_len, hidden], got {:?}",
            text_embeds.shape()
        )));
    }
    if text_embeds.dim(1) as usize != input_ids.len() {
        return Err(Exception::custom(format!(
            "input_ids length {} does not match text_embeds seq_len {}",
            input_ids.len(),
            text_embeds.dim(1)
        )));
    }

    splice_media_embeddings(text_embeds, input_ids, image_features, image_token_id)
}

/// Interleave media rows and text spans. The text embedding table may cover
/// the full prompt or just its non-media tokens in prompt order.
pub(crate) fn splice_media_embeddings(
    text_embeds: &Array,
    input_ids: &[u32],
    image_features: &Array,
    image_token_id: u32,
) -> Result<Array, Exception> {
    if text_embeds.ndim() != 3
        || text_embeds.dim(0) != 1
        || image_features.ndim() != 2
        || image_features.dim(1) != text_embeds.dim(2)
    {
        return Err(Exception::custom(
            "incompatible text and media embedding shapes",
        ));
    }
    let n_img_tokens = input_ids.iter().filter(|&&id| id == image_token_id).count();
    let n_features = image_features.dim(0) as usize;
    if n_img_tokens != n_features {
        return Err(Exception::custom(format!(
            "image placeholder token count ({n_img_tokens}) does not match vision features ({n_features})"
        )));
    }
    let compact = text_embeds.dim(1) as usize != input_ids.len();
    if compact && text_embeds.dim(1) as usize != input_ids.len() - n_features {
        return Err(Exception::custom(
            "text embedding count differs from non-media token count",
        ));
    }
    if n_features == 0 {
        return Ok(text_embeds.clone());
    }

    let dtype = text_embeds.dtype_raw();
    let feats = if image_features.dtype_raw() == dtype {
        image_features.clone()
    } else {
        image_features.as_dtype(dtype)
    };
    let hidden = text_embeds.dim(2);

    let mut segments: Vec<Array> = Vec::new();
    let mut pos = 0usize;
    let mut feat_off = 0i32;

    while pos < input_ids.len() {
        let is_img = input_ids[pos] == image_token_id;
        let start = pos;
        while pos < input_ids.len() && (input_ids[pos] == image_token_id) == is_img {
            pos += 1;
        }
        let span = (pos - start) as i32;
        if is_img {
            let chunk =
                slice_axis(&feats, 0, feat_off, feat_off + span).reshape(&[1, span, hidden]);
            segments.push(chunk);
            feat_off += span;
        } else {
            let offset = start as i32 - if compact { feat_off } else { 0 };
            segments.push(slice_axis(text_embeds, 1, offset, offset + span));
        }
    }

    let refs: Vec<&Array> = segments.iter().collect();
    Ok(concatenate_axis(&refs, 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_processor_rgb_padding_and_rgba_checkerboard() {
        let vcfg = Inkling2VisionConfig {
            native_patch_size: 4,
            adapter_merge_size: 2, // tile_size = 8
            ..Inkling2VisionConfig::default()
        };
        let cfg = Inkling2Config {
            model_type: "inkling2_loop".to_string(),
            text_config: None,
            vision_config: Some(vcfg),
            image_token_id: 200_054,
            eos_token_id: None,
            dtype: None,
        };
        let proc = Inkling2ImageProcessor::from_config(&cfg).unwrap();
        assert_eq!(proc.tile_size, 8);

        // 10x6 RGB: rows = ceil(6/8) = 1, cols = ceil(10/8) = 2 -> 2 tokens.
        let rgb = vec![255u8; 10 * 6 * 3];
        let out = proc.process_rgb(10, 6, &rgb).unwrap();
        assert_eq!(out.num_tokens, 2);
        assert_eq!(out.grid_thw, [1, 1, 2]);
        let pv = out.pixel_values();
        pv.eval();
        assert_eq!(pv.shape(), &[2, 8, 8, 3]);
        let vals = pv.as_slice::<f32>();
        // Token 0, pixel (0, 0) -> white 255 -> +1.0
        assert!((vals[0] - 1.0).abs() < 1e-6);
        // Token 0, pixel (y=6, x=0) -> padded with -1 on 0..255 scale
        let expected_pad = ((-1.0f32 / 255.0) - 0.5) / 0.5;
        let padded_idx = (6 * 8) * 3;
        assert!((vals[padded_idx] - expected_pad).abs() < 1e-5);

        // Transparent 16x16 RGBA -> 8x8 checkerboard alternating 204 and 153
        let rgba = vec![0u8; 16 * 16 * 4];
        let comp = Inkling2ImageProcessor::composite_rgba_to_rgb(16, 16, &rgba).unwrap();
        assert_eq!(&comp[0..3], &[204, 204, 204]); // (0,0) -> block (0,0) -> 204
        assert_eq!(&comp[(8 * 3)..(8 * 3 + 3)], &[153, 153, 153]); // (0,8) -> block (0,1) -> 153
        assert_eq!(
            &comp[((8 * 16 + 8) * 3)..((8 * 16 + 8) * 3 + 3)],
            &[204, 204, 204]
        );

        let expanded =
            expand_image_placeholders("a<|unused_200054|>b", "<|unused_200054|>", &[3]).unwrap();
        assert_eq!(
            expanded,
            "a<|unused_200054|><|unused_200054|><|unused_200054|>b"
        );
    }

    #[test]
    fn tiny_vision_tower_forward_and_feature_merge() {
        let vcfg = Inkling2VisionConfig {
            model_type: "inkling2_vision".to_string(),
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_channels: 3,
            native_patch_size: 4,
            adapter_merge_size: 2,
            posemb_grid_size: 4,
            mlp_ratio: 2.0,
            intermediate_size: Some(32),
            projection_hidden_dim: 24,
            projector_bias: false,
            text_hidden_size: 12,
            layer_norm_eps: 1e-6,
            rope_parameters: None,
        };

        let cfg = Inkling2Config {
            model_type: "inkling2_loop".to_string(),
            text_config: None,
            vision_config: Some(vcfg.clone()),
            image_token_id: 200_054,
            eos_token_id: None,
            dtype: None,
        };

        let proc = Inkling2ImageProcessor::from_config(&cfg).unwrap();
        let img = proc.process_rgb(10, 12, &vec![128u8; 10 * 12 * 3]).unwrap();
        assert_eq!(img.num_tokens, 4); // ceil(12/8)*ceil(10/8) = 2*2

        let mut vision = Inkling2VisionModel::new(vcfg).unwrap();
        let f32_code = Dtype::Float32.as_i32();
        vision.embeddings.patch_embedding.weight.value = Array::full(&[16, 48], 0.05, f32_code);
        vision.embeddings.position_embedding.value = Array::full(&[16, 16], 0.01, f32_code);
        vision.embeddings.class_embedding.value = Array::full(&[16], 0.02, f32_code);
        vision.embeddings.cls_position_embedding.value = Array::full(&[16], 0.01, f32_code);
        vision.proj_in.weight.value = Array::full(&[24, 64], 0.05, f32_code);
        vision.proj_out.weight.value = Array::full(&[12, 24], 0.05, f32_code);
        vision.eval().unwrap();

        let feats = vision.encode_images(&[img]).unwrap();
        feats.eval();
        assert_eq!(feats.shape(), &[4, 12]);
        let f_slice = feats.as_slice::<f32>();
        assert!(f_slice.iter().all(|v| v.is_finite()));

        let ids = [1u32, 200054, 200054, 200054, 200054, 2];
        let text_embeds = Array::ones(&[1, 6, 12], f32_code);
        let merged = merge_inkling2_image_features(&text_embeds, &ids, &feats, 200054).unwrap();
        merged.eval();
        assert_eq!(merged.shape(), &[1, 6, 12]);
        let m_slice = merged.as_slice::<f32>();
        assert!((m_slice[0] - 1.0).abs() < 1e-6); // token 0 untouched
        assert!((m_slice[12] - f_slice[0]).abs() < 1e-6); // token 1 replaced
        assert!((m_slice[5 * 12] - 1.0).abs() < 1e-6); // token 5 untouched
    }
}
