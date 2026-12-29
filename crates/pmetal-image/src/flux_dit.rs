//! FLUX.1 MMDiT Diffusion Transformer (`FluxTransformer2DModel`).
//!
//! Supports HuggingFace `black-forest-labs/FLUX.1-schnell` and `FLUX.1-dev`
//! (both safetensors and GGUF/FP8, optional `QuantizationMode`, and `DiffusionLora`),
//! reusing [`crate::kernels::rope_3d_interleaved_bhnd`] and [`Array::fused_gelu_erf`].

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use pmetal_runtime::QuantizedMode;
use pmetal_runtime::compat::nn::Linear;
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_runtime::inline_array::clear_cache;
use pmetal_runtime::native_weight::QuantParams;
use serde::{Deserialize, Serialize};

use crate::error::{ImageError, Result};
use crate::gguf::load_gguf_tensors_with_packing;
use crate::kandinsky_dit::QuantizationMode;
use crate::kernels::rope_3d_interleaved_bhnd;
use crate::lora::{LoraSpec, apply_lora_specs};
use crate::weights::{
    SavedQuantConfig, cast_if_needed, ensure_all_consumed, expect_shape, find_gguf_file,
    load_component_tensors, load_fused_qkv_linear, load_linear_maybe_quantized,
    resolve_safetensors_files, take_opt_tensor, take_tensor,
};

const FLUX_NORM_EPS: f32 = 1e-6;
const FLUX_ROPE_THETA: f32 = 10000.0;

fn default_in_channels() -> usize {
    64
}
fn default_num_layers() -> usize {
    19
}
fn default_num_single_layers() -> usize {
    38
}
fn default_attention_head_dim() -> usize {
    128
}
fn default_num_attention_heads() -> usize {
    24
}
fn default_joint_attention_dim() -> usize {
    4096
}
fn default_pooled_projection_dim() -> usize {
    768
}
fn default_patch_size() -> usize {
    1
}
fn default_axes_dims_rope() -> [usize; 3] {
    [16, 56, 56]
}

/// Configuration for [`FluxTransformer2D`], matching Diffusers `FLUX.1` `transformer/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FluxTransformerConfig {
    /// Packed latent channels (`64` for 16ch VAE with 2x2 spatial pack).
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    /// Output latent channels (defaults to `in_channels`).
    #[serde(default)]
    pub out_channels: Option<usize>,
    /// Number of double-stream MMDiT blocks (`19`).
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    /// Number of single-stream parallel DiT blocks (`38`).
    #[serde(default = "default_num_single_layers")]
    pub num_single_layers: usize,
    /// Per-head attention dimension (`128`).
    #[serde(default = "default_attention_head_dim")]
    pub attention_head_dim: usize,
    /// Number of attention heads (`24`, giving `inner_dim = 3072`).
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    /// T5 text encoder hidden width (`4096`).
    #[serde(default = "default_joint_attention_dim")]
    pub joint_attention_dim: usize,
    /// Pooled CLIP-L hidden width (`768`).
    #[serde(default = "default_pooled_projection_dim")]
    pub pooled_projection_dim: usize,
    /// Whether classifier-free guidance distillation embedding is present (`true` for dev, `false` for schnell).
    #[serde(default)]
    pub guidance_embeds: bool,
    /// Inner patch size after 2x2 pixel-unshuffle packing (`1`).
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    /// 3D RoPE axis widths `(text/T, H, W)` summing to `attention_head_dim`.
    #[serde(default = "default_axes_dims_rope")]
    pub axes_dims_rope: [usize; 3],
    /// Optional saved quantization config.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pmetal_quantization: Option<SavedQuantConfig>,
}

impl Default for FluxTransformerConfig {
    fn default() -> Self {
        Self {
            in_channels: default_in_channels(),
            out_channels: Some(default_in_channels()),
            num_layers: default_num_layers(),
            num_single_layers: default_num_single_layers(),
            attention_head_dim: default_attention_head_dim(),
            num_attention_heads: default_num_attention_heads(),
            joint_attention_dim: default_joint_attention_dim(),
            pooled_projection_dim: default_pooled_projection_dim(),
            guidance_embeds: true,
            patch_size: default_patch_size(),
            axes_dims_rope: default_axes_dims_rope(),
            pmetal_quantization: None,
        }
    }
}

impl FluxTransformerConfig {
    /// Model inner hidden width (`num_attention_heads * attention_head_dim`).
    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Output channel width (`out_channels.unwrap_or(in_channels)`).
    pub fn resolved_out_channels(&self) -> usize {
        self.out_channels.unwrap_or(self.in_channels)
    }

    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.axes_dims_rope.iter().sum::<usize>() != self.attention_head_dim {
            return Err(ImageError::InvalidConfig(format!(
                "FLUX axes_dims_rope {:?} must sum to attention_head_dim {}",
                self.axes_dims_rope, self.attention_head_dim
            )));
        }
        for &d in &self.axes_dims_rope {
            if d == 0 || d % 2 != 0 {
                return Err(ImageError::InvalidConfig(format!(
                    "FLUX axes_dims_rope entries must be positive even, got {:?}",
                    self.axes_dims_rope
                )));
            }
        }
        Ok(())
    }
}

fn eval_lin(l: &Linear) {
    l.weight.value.eval();
    if let Some(ref b) = l.bias.value {
        b.eval();
    }
}

fn maybe_quantize_flux_linear(linear: &mut Linear, quant: QuantizationMode) -> Result<()> {
    let params = match quant {
        QuantizationMode::None => return Ok(()),
        QuantizationMode::Q8 => QuantParams {
            bits: 8,
            group_size: 64,
            mode: QuantizedMode::Affine,
        },
        QuantizationMode::Q4 => QuantParams {
            bits: 4,
            group_size: 64,
            mode: QuantizedMode::Affine,
        },
        QuantizationMode::Mxfp4 => QuantParams {
            bits: 4,
            group_size: 32,
            mode: QuantizedMode::Mxfp4,
        },
        QuantizationMode::Nvfp4 => QuantParams {
            bits: 4,
            group_size: 16,
            mode: QuantizedMode::Nvfp4,
        },
    };
    if linear.quant.is_none() {
        linear.quantize(params)?;
    }
    eval_lin(linear);
    Ok(())
}

fn flux_axis_freqs(dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let log_theta = FLUX_ROPE_THETA.ln();
    (0..half)
        .map(|k| (-log_theta * (2.0 * k as f32) / (dim as f32)).exp())
        .collect()
}

fn sinusoidal_timestep_256(t: f32) -> Array {
    let freqs = flux_axis_freqs(256);
    let mut buf = Vec::with_capacity(256);
    for &f in &freqs {
        buf.push((t * f).cos());
    }
    for &f in &freqs {
        buf.push((t * f).sin());
    }
    Array::from_f32_slice(&buf, &[1, 256])
}

#[derive(Debug, Clone)]
struct FluxRope {
    cos: Array,
    sin: Array,
}

fn compute_flux_joint_rope(
    axes_dims: [usize; 3],
    txt_len: usize,
    lat_h: usize,
    lat_w: usize,
) -> FluxRope {
    let f_t = flux_axis_freqs(axes_dims[0]);
    let f_h = flux_axis_freqs(axes_dims[1]);
    let f_w = flux_axis_freqs(axes_dims[2]);
    let half_d = f_t.len() + f_h.len() + f_w.len();
    let img_len = lat_h * lat_w;
    let total = txt_len + img_len;

    let mut cos_buf = Vec::with_capacity(total * half_d);
    let mut sin_buf = Vec::with_capacity(total * half_d);

    // Text tokens at position (0, 0, 0) -> cos = 1.0, sin = 0.0
    for _ in 0..txt_len {
        cos_buf.extend(std::iter::repeat_n(1.0f32, half_d));
        sin_buf.extend(std::iter::repeat_n(0.0f32, half_d));
    }

    // Image tokens at position (0, y, x)
    for y in 0..lat_h {
        let yf = y as f32;
        for x in 0..lat_w {
            let xf = x as f32;
            cos_buf.extend(std::iter::repeat_n(1.0f32, f_t.len()));
            sin_buf.extend(std::iter::repeat_n(0.0f32, f_t.len()));
            for &f in &f_h {
                let a = yf * f;
                cos_buf.push(a.cos());
                sin_buf.push(a.sin());
            }
            for &f in &f_w {
                let a = xf * f;
                cos_buf.push(a.cos());
                sin_buf.push(a.sin());
            }
        }
    }

    let cos = Array::from_f32_slice(&cos_buf, &[total as i32, half_d as i32]);
    let sin = Array::from_f32_slice(&sin_buf, &[total as i32, half_d as i32]);
    cos.eval();
    sin.eval();
    FluxRope { cos, sin }
}

#[derive(Debug)]
struct TimestepTextProjEmbedder {
    time_in: Linear,
    time_out: Linear,
    guidance: Option<(Linear, Linear)>,
    text_in: Linear,
    text_out: Linear,
}

impl TimestepTextProjEmbedder {
    fn load(tensors: &mut HashMap<String, Array>, cfg: &FluxTransformerConfig) -> Result<Self> {
        let dim = cfg.inner_dim();
        let time_in = load_linear_maybe_quantized(
            tensors,
            "time_text_embed.timestep_embedder.linear_1",
            dim,
            256,
            true,
            Dtype::Float32,
            None,
        )?;
        let time_out = load_linear_maybe_quantized(
            tensors,
            "time_text_embed.timestep_embedder.linear_2",
            dim,
            dim,
            true,
            Dtype::Float32,
            None,
        )?;
        let guidance = if cfg.guidance_embeds {
            let g1 = load_linear_maybe_quantized(
                tensors,
                "time_text_embed.guidance_embedder.linear_1",
                dim,
                256,
                true,
                Dtype::Float32,
                None,
            )?;
            let g2 = load_linear_maybe_quantized(
                tensors,
                "time_text_embed.guidance_embedder.linear_2",
                dim,
                dim,
                true,
                Dtype::Float32,
                None,
            )?;
            eval_lin(&g1);
            eval_lin(&g2);
            Some((g1, g2))
        } else {
            None
        };
        let text_in = load_linear_maybe_quantized(
            tensors,
            "time_text_embed.text_embedder.linear_1",
            dim,
            cfg.pooled_projection_dim,
            true,
            Dtype::Float32,
            None,
        )?;
        let text_out = load_linear_maybe_quantized(
            tensors,
            "time_text_embed.text_embedder.linear_2",
            dim,
            dim,
            true,
            Dtype::Float32,
            None,
        )?;
        eval_lin(&time_in);
        eval_lin(&time_out);
        eval_lin(&text_in);
        eval_lin(&text_out);
        Ok(Self {
            time_in,
            time_out,
            guidance,
            text_in,
            text_out,
        })
    }

    fn forward(&self, timestep: f32, guidance_scale: f32, pooled_proj: &Array) -> Array {
        let t_sin = sinusoidal_timestep_256(timestep * 1000.0);
        let mut temb = self
            .time_out
            .forward(&self.time_in.forward(&t_sin).fused_silu());
        if let Some((g1, g2)) = &self.guidance {
            let g_sin = sinusoidal_timestep_256(guidance_scale * 1000.0);
            let g_emb = g2.forward(&g1.forward(&g_sin).fused_silu());
            temb = temb.add(&g_emb);
        }
        let p_f32 = cast_if_needed(pooled_proj.clone(), Dtype::Float32);
        let txt_emb = self
            .text_out
            .forward(&self.text_in.forward(&p_f32).fused_silu());
        temb.add(&txt_emb).expand_dims(1)
    }
}

#[derive(Debug)]
struct FluxDoubleStreamBlock {
    norm1_linear: Linear,
    norm1_ctx_linear: Linear,
    img_qkv: Linear,
    img_norm_q: Array,
    img_norm_k: Array,
    img_out: Linear,
    txt_qkv: Linear,
    txt_norm_q: Array,
    txt_norm_k: Array,
    txt_out: Linear,
    ff_in: Linear,
    ff_out: Linear,
    ff_ctx_in: Linear,
    ff_ctx_out: Linear,
    num_heads: i32,
    head_dim: i32,
}

impl FluxDoubleStreamBlock {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &FluxTransformerConfig,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let dim = cfg.inner_dim();
        let hd = cfg.attention_head_dim;
        let sq = cfg.pmetal_quantization.as_ref();

        let norm1_linear = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.norm1.linear"),
            6 * dim,
            dim,
            true,
            Dtype::Float32,
            None,
        )?;
        let norm1_ctx_linear = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.norm1_context.linear"),
            6 * dim,
            dim,
            true,
            Dtype::Float32,
            None,
        )?;

        let mut img_qkv = load_fused_qkv_linear(
            tensors,
            &format!("{prefix}.attn"),
            ("to_q", "to_k", "to_v"),
            dim,
            true,
            dtype,
            sq,
        )?;
        let mut txt_qkv = load_fused_qkv_linear(
            tensors,
            &format!("{prefix}.attn"),
            ("add_q_proj", "add_k_proj", "add_v_proj"),
            dim,
            true,
            dtype,
            sq,
        )?;
        let mut img_out = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.attn.to_out.0"),
            dim,
            dim,
            true,
            dtype,
            sq,
        )?;
        let mut txt_out = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.attn.to_add_out"),
            dim,
            dim,
            true,
            dtype,
            sq,
        )?;

        let mut ff_in = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.ff.net.0.proj"),
            4 * dim,
            dim,
            true,
            dtype,
            sq,
        )?;
        let mut ff_out = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.ff.net.2"),
            dim,
            4 * dim,
            true,
            dtype,
            sq,
        )?;
        let mut ff_ctx_in = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.ff_context.net.0.proj"),
            4 * dim,
            dim,
            true,
            dtype,
            sq,
        )?;
        let mut ff_ctx_out = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.ff_context.net.2"),
            dim,
            4 * dim,
            true,
            dtype,
            sq,
        )?;

        if sq.is_none() {
            maybe_quantize_flux_linear(&mut img_qkv, quant)?;
            maybe_quantize_flux_linear(&mut txt_qkv, quant)?;
            maybe_quantize_flux_linear(&mut img_out, quant)?;
            maybe_quantize_flux_linear(&mut txt_out, quant)?;
            maybe_quantize_flux_linear(&mut ff_in, quant)?;
            maybe_quantize_flux_linear(&mut ff_out, quant)?;
            maybe_quantize_flux_linear(&mut ff_ctx_in, quant)?;
            maybe_quantize_flux_linear(&mut ff_ctx_out, quant)?;
        }
        eval_lin(&norm1_linear);
        eval_lin(&norm1_ctx_linear);

        let load_norm_w = |tensors: &mut HashMap<String, Array>, name: &str| -> Result<Array> {
            let key = format!("{prefix}.attn.{name}.weight");
            let w = take_tensor(tensors, &key)?;
            expect_shape(&w, &[hd as i32], &key)?;
            let wf = cast_if_needed(w, Dtype::Float32);
            wf.eval();
            Ok(wf)
        };

        Ok(Self {
            norm1_linear,
            norm1_ctx_linear,
            img_qkv,
            img_norm_q: load_norm_w(tensors, "norm_q")?,
            img_norm_k: load_norm_w(tensors, "norm_k")?,
            img_out,
            txt_qkv,
            txt_norm_q: load_norm_w(tensors, "norm_added_q")?,
            txt_norm_k: load_norm_w(tensors, "norm_added_k")?,
            txt_out,
            ff_in,
            ff_out,
            ff_ctx_in,
            ff_ctx_out,
            num_heads: cfg.num_attention_heads as i32,
            head_dim: hd as i32,
        })
    }

    fn forward(
        &self,
        hidden_f32: &Array,
        encoder_hidden_f32: &Array,
        temb_f32: &Array,
        rope: &FluxRope,
        compute_dtype: Dtype,
    ) -> Result<(Array, Array)> {
        let batch = hidden_f32.dim(0);
        let img_len = hidden_f32.dim(1);
        let txt_len = encoder_hidden_f32.dim(1);
        let dim = hidden_f32.dim(2);

        let temb_silu = temb_f32.fused_silu();
        let m_img = ops::split(&self.norm1_linear.forward(&temb_silu), 6, -1);
        let m_txt = ops::split(&self.norm1_ctx_linear.forward(&temb_silu), 6, -1);

        let norm_img =
            hidden_f32.fused_adaln_modulate(&m_img[0], &m_img[1], FLUX_NORM_EPS, compute_dtype);
        let norm_txt = encoder_hidden_f32.fused_adaln_modulate(
            &m_txt[0],
            &m_txt[1],
            FLUX_NORM_EPS,
            compute_dtype,
        );

        let iqkv = ops::split(&self.img_qkv.forward(&norm_img), 3, -1);
        let tqkv = ops::split(&self.txt_qkv.forward(&norm_txt), 3, -1);

        let iq = iqkv[0]
            .reshape(&[batch, img_len, self.num_heads, self.head_dim])
            .as_dtype(Dtype::Float32.as_i32())
            .rms_norm(Some(&self.img_norm_q), FLUX_NORM_EPS);
        let ik = iqkv[1]
            .reshape(&[batch, img_len, self.num_heads, self.head_dim])
            .as_dtype(Dtype::Float32.as_i32())
            .rms_norm(Some(&self.img_norm_k), FLUX_NORM_EPS);
        let iv = iqkv[2].reshape(&[batch, img_len, self.num_heads, self.head_dim]);

        let tq = tqkv[0]
            .reshape(&[batch, txt_len, self.num_heads, self.head_dim])
            .as_dtype(Dtype::Float32.as_i32())
            .rms_norm(Some(&self.txt_norm_q), FLUX_NORM_EPS);
        let tk = tqkv[1]
            .reshape(&[batch, txt_len, self.num_heads, self.head_dim])
            .as_dtype(Dtype::Float32.as_i32())
            .rms_norm(Some(&self.txt_norm_k), FLUX_NORM_EPS);
        let tv = tqkv[2].reshape(&[batch, txt_len, self.num_heads, self.head_dim]);

        let q_joint = rope_3d_interleaved_bhnd(
            &ops::concatenate_owned_axis(&[tq, iq], 1),
            &rope.cos,
            &rope.sin,
            compute_dtype,
        )?;
        let k_joint = rope_3d_interleaved_bhnd(
            &ops::concatenate_owned_axis(&[tk, ik], 1),
            &rope.cos,
            &rope.sin,
            compute_dtype,
        )?;
        let v_joint = ops::concatenate_owned_axis(&[tv, iv], 1).transpose_axes(&[0, 2, 1, 3]);

        let scale = (self.head_dim as f32).powf(-0.5);
        let total_len = txt_len + img_len;
        let attn = q_joint
            .sdpa(&k_joint, &v_joint, scale, "")
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, total_len, dim]);

        let txt_attn = attn.slice(&[0, 0, 0], &[batch, txt_len, dim]);
        let img_attn = attn.slice(&[0, txt_len, 0], &[batch, total_len, dim]);

        let img_post_attn =
            hidden_f32.fused_gated_residual(&m_img[2], &self.img_out.forward(&img_attn), None);
        let img_ff_in =
            img_post_attn.fused_adaln_modulate(&m_img[3], &m_img[4], FLUX_NORM_EPS, compute_dtype);
        let img_ff_out = self
            .ff_out
            .forward(&self.ff_in.forward(&img_ff_in).fused_gelu_erf());
        let next_img = img_post_attn.fused_gated_residual(&m_img[5], &img_ff_out, None);

        let txt_post_attn = encoder_hidden_f32.fused_gated_residual(
            &m_txt[2],
            &self.txt_out.forward(&txt_attn),
            None,
        );
        let txt_ff_in =
            txt_post_attn.fused_adaln_modulate(&m_txt[3], &m_txt[4], FLUX_NORM_EPS, compute_dtype);
        let txt_ff_out = self
            .ff_ctx_out
            .forward(&self.ff_ctx_in.forward(&txt_ff_in).fused_gelu_erf());
        let next_txt = txt_post_attn.fused_gated_residual(&m_txt[5], &txt_ff_out, None);

        Ok((next_img, next_txt))
    }
}

#[derive(Debug)]
struct FluxSingleStreamBlock {
    norm_linear: Linear,
    to_qkv: Linear,
    norm_q: Array,
    norm_k: Array,
    proj_mlp: Linear,
    proj_out: Linear,
    num_heads: i32,
    head_dim: i32,
}

impl FluxSingleStreamBlock {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &FluxTransformerConfig,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let dim = cfg.inner_dim();
        let mlp_dim = 4 * dim;
        let hd = cfg.attention_head_dim;
        let sq = cfg.pmetal_quantization.as_ref();

        let norm_linear = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.norm.linear"),
            3 * dim,
            dim,
            true,
            Dtype::Float32,
            None,
        )?;
        eval_lin(&norm_linear);

        let mut to_qkv = load_fused_qkv_linear(
            tensors,
            &format!("{prefix}.attn"),
            ("to_q", "to_k", "to_v"),
            dim,
            true,
            dtype,
            sq,
        )?;
        let mut proj_mlp = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.proj_mlp"),
            mlp_dim,
            dim,
            true,
            dtype,
            sq,
        )?;
        let mut proj_out = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.proj_out"),
            dim,
            dim + mlp_dim,
            true,
            dtype,
            sq,
        )?;

        if sq.is_none() {
            maybe_quantize_flux_linear(&mut to_qkv, quant)?;
            maybe_quantize_flux_linear(&mut proj_mlp, quant)?;
            maybe_quantize_flux_linear(&mut proj_out, quant)?;
        }

        let load_norm_w = |tensors: &mut HashMap<String, Array>, name: &str| -> Result<Array> {
            let key = format!("{prefix}.attn.{name}.weight");
            let w = take_tensor(tensors, &key)?;
            expect_shape(&w, &[hd as i32], &key)?;
            let wf = cast_if_needed(w, Dtype::Float32);
            wf.eval();
            Ok(wf)
        };

        Ok(Self {
            norm_linear,
            to_qkv,
            norm_q: load_norm_w(tensors, "norm_q")?,
            norm_k: load_norm_w(tensors, "norm_k")?,
            proj_mlp,
            proj_out,
            num_heads: cfg.num_attention_heads as i32,
            head_dim: hd as i32,
        })
    }

    fn forward(
        &self,
        hidden_f32: &Array,
        temb_f32: &Array,
        rope: &FluxRope,
        compute_dtype: Dtype,
    ) -> Result<Array> {
        let batch = hidden_f32.dim(0);
        let seq_len = hidden_f32.dim(1);
        let dim = hidden_f32.dim(2);

        let mods = ops::split(&self.norm_linear.forward(&temb_f32.fused_silu()), 3, -1);
        let norm_h =
            hidden_f32.fused_adaln_modulate(&mods[0], &mods[1], FLUX_NORM_EPS, compute_dtype);

        let qkv = ops::split(&self.to_qkv.forward(&norm_h), 3, -1);
        let q = qkv[0]
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .as_dtype(Dtype::Float32.as_i32())
            .rms_norm(Some(&self.norm_q), FLUX_NORM_EPS);
        let k = qkv[1]
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .as_dtype(Dtype::Float32.as_i32())
            .rms_norm(Some(&self.norm_k), FLUX_NORM_EPS);
        let v = qkv[2]
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        let q = rope_3d_interleaved_bhnd(&q, &rope.cos, &rope.sin, compute_dtype)?;
        let k = rope_3d_interleaved_bhnd(&k, &rope.cos, &rope.sin, compute_dtype)?;

        let scale = (self.head_dim as f32).powf(-0.5);
        let attn = q
            .sdpa(&k, &v, scale, "")
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, dim]);
        let mlp_act = self.proj_mlp.forward(&norm_h).fused_gelu_erf();
        let cat = ops::concatenate_owned_axis(&[attn, mlp_act], -1);
        let proj = self.proj_out.forward(&cat);
        Ok(hidden_f32.fused_gated_residual(&mods[2], &proj, None))
    }
}

/// Reusable per-trajectory TeaCache / first-block residual cache for [`FluxTransformer2D`].
#[derive(Debug, Default)]
pub struct FluxStepCache {
    prev_first_residual: Option<Array>,
    prev_tail_residual: Option<Array>,
    shape_key: Option<(i32, i32, i32)>,
    accumulated_rel_l1: f32,
}

impl FluxStepCache {
    /// Create an empty cache for a single denoising trajectory.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear all cached residuals and reset accumulated relative L1 drift.
    pub fn reset(&mut self) {
        self.prev_first_residual = None;
        self.prev_tail_residual = None;
        self.shape_key = None;
        self.accumulated_rel_l1 = 0.0;
    }
}

/// FLUX.1 Multi-Modal Diffusion Transformer (`FluxTransformer2DModel`).
#[derive(Debug)]
pub struct FluxTransformer2D {
    config: FluxTransformerConfig,
    compute_dtype: Dtype,
    x_embedder: Linear,
    context_embedder: Linear,
    time_text_embed: TimestepTextProjEmbedder,
    blocks: Vec<FluxDoubleStreamBlock>,
    single_blocks: Vec<FluxSingleStreamBlock>,
    norm_out_linear: Linear,
    proj_out: Linear,
    rope_cache: Mutex<HashMap<(usize, usize, usize), FluxRope>>,
}

impl FluxTransformer2D {
    /// Load a FLUX.1 transformer from a directory (`config.json` + `.safetensors` or `.gguf`),
    /// optionally applying LoRA adapters before QKV fusion / quantization.
    pub fn from_dir(
        dir: &Path,
        dtype: Dtype,
        quant: QuantizationMode,
        gguf_override: Option<&Path>,
        loras: &[LoraSpec],
    ) -> Result<Self> {
        let mut cfg: FluxTransformerConfig =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let preserve_q8_packed = quant == QuantizationMode::None
            && loras.is_empty()
            && cfg.pmetal_quantization.is_none();
        let (mut tensors, gguf_saved_quant) = match gguf_override {
            Some(p) => load_gguf_tensors_with_packing(p, dtype, preserve_q8_packed)?,
            None if resolve_safetensors_files(dir).is_err() => {
                if let Some(p) = find_gguf_file(dir)? {
                    load_gguf_tensors_with_packing(&p, dtype, preserve_q8_packed)?
                } else {
                    (load_component_tensors(dir, dtype)?, None)
                }
            }
            None => (load_component_tensors(dir, dtype)?, None),
        };
        if cfg.pmetal_quantization.is_none() {
            cfg.pmetal_quantization = gguf_saved_quant;
        }
        // Also strip optional `time_text_embed.timestep_embedder` alias or extra unused keys? No, strict!
        if !loras.is_empty() {
            apply_lora_specs(&mut tensors, loras)?;
        }
        Self::from_weights(cfg, tensors, dtype, quant)
    }

    /// Construct from parsed configuration and weight tensor map.
    pub fn from_weights(
        config: FluxTransformerConfig,
        mut tensors: HashMap<String, Array>,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        config.validate()?;
        let dim = config.inner_dim();
        let eff_quant = if config.pmetal_quantization.is_some() {
            QuantizationMode::None
        } else {
            quant
        };

        let x_embedder = load_linear_maybe_quantized(
            &mut tensors,
            "x_embedder",
            dim,
            config.in_channels,
            true,
            dtype,
            None,
        )?;
        let context_embedder = load_linear_maybe_quantized(
            &mut tensors,
            "context_embedder",
            dim,
            config.joint_attention_dim,
            true,
            dtype,
            None,
        )?;
        eval_lin(&x_embedder);
        eval_lin(&context_embedder);

        let time_text_embed = TimestepTextProjEmbedder::load(&mut tensors, &config)?;

        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            blocks.push(FluxDoubleStreamBlock::load(
                &mut tensors,
                &format!("transformer_blocks.{i}"),
                &config,
                dtype,
                eff_quant,
            )?);
            if eff_quant != QuantizationMode::None {
                clear_cache();
            }
        }

        let mut single_blocks = Vec::with_capacity(config.num_single_layers);
        for i in 0..config.num_single_layers {
            single_blocks.push(FluxSingleStreamBlock::load(
                &mut tensors,
                &format!("single_transformer_blocks.{i}"),
                &config,
                dtype,
                eff_quant,
            )?);
            if eff_quant != QuantizationMode::None {
                clear_cache();
            }
        }

        let norm_out_linear = load_linear_maybe_quantized(
            &mut tensors,
            "norm_out.linear",
            2 * dim,
            dim,
            true,
            Dtype::Float32,
            None,
        )?;
        let proj_out = load_linear_maybe_quantized(
            &mut tensors,
            "proj_out",
            config.resolved_out_channels(),
            dim,
            true,
            dtype,
            None,
        )?;
        eval_lin(&norm_out_linear);
        eval_lin(&proj_out);

        // Diffusers FLUX checkpoints sometimes store empty `pos_embed.freqs_...` buffers; drop only those if present.
        let _ = take_opt_tensor(&mut tensors, "pos_embed.freqs_cis");
        ensure_all_consumed(&tensors, "FluxTransformer2D")?;
        clear_cache();

        Ok(Self {
            config,
            compute_dtype: dtype,
            x_embedder,
            context_embedder,
            time_text_embed,
            blocks,
            single_blocks,
            norm_out_linear,
            proj_out,
            rope_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Return the loaded configuration.
    pub fn config(&self) -> &FluxTransformerConfig {
        &self.config
    }

    fn get_or_compute_rope(&self, txt_len: usize, lat_h: usize, lat_w: usize) -> FluxRope {
        let mut cache = self.rope_cache.lock().expect("flux rope cache poisoned");
        cache
            .entry((txt_len, lat_h, lat_w))
            .or_insert_with(|| {
                compute_flux_joint_rope(self.config.axes_dims_rope, txt_len, lat_h, lat_w)
            })
            .clone()
    }

    /// Forward pass predicting velocity for packed image tokens `[B, lat_h * lat_w, in_channels]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        hidden_states: &Array,
        encoder_hidden_states: &Array,
        pooled_projections: &Array,
        timestep: f32,
        guidance: f32,
        lat_h: usize,
        lat_w: usize,
    ) -> Result<Array> {
        let (out, _hit) = self.forward_with_cache(
            hidden_states,
            encoder_hidden_states,
            pooled_projections,
            timestep,
            guidance,
            lat_h,
            lat_w,
            None,
            0.0,
            false,
        )?;
        Ok(out)
    }

    /// Forward pass with optional TeaCache / first-block residual caching.
    ///
    /// When `cache` is `Some` and `threshold > 0.0` (and `allow_skip` is `true`),
    /// runs the first double block to measure relative L1 drift of its residual;
    /// if the accumulated drift stays below `threshold`, the remaining double and
    /// single blocks are skipped by reusing the previous step's tail residual.
    /// Returns `(velocity, cache_hit)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_cache(
        &self,
        hidden_states: &Array,
        encoder_hidden_states: &Array,
        pooled_projections: &Array,
        timestep: f32,
        guidance: f32,
        lat_h: usize,
        lat_w: usize,
        cache: Option<&mut FluxStepCache>,
        threshold: f32,
        allow_skip: bool,
    ) -> Result<(Array, bool)> {
        let img_len = (lat_h * lat_w) as i32;
        if hidden_states.dim(1) != img_len || hidden_states.dim(2) != self.config.in_channels as i32
        {
            return Err(ImageError::InvalidInput(format!(
                "FLUX expected hidden_states [B, {img_len}, {}], got {:?}",
                self.config.in_channels,
                hidden_states.shape()
            )));
        }
        let batch = hidden_states.dim(0);
        let txt_len = encoder_hidden_states.dim(1) as usize;
        let temb_f32 = self
            .time_text_embed
            .forward(timestep, guidance, pooled_projections);

        let img_in = cast_if_needed(hidden_states.clone(), self.compute_dtype);
        let txt_in = cast_if_needed(encoder_hidden_states.clone(), self.compute_dtype);

        let img_embed = self
            .x_embedder
            .forward(&img_in)
            .as_dtype(Dtype::Float32.as_i32());
        let txt_embed = self
            .context_embedder
            .forward(&txt_in)
            .as_dtype(Dtype::Float32.as_i32());

        let rope = self.get_or_compute_rope(txt_len, lat_h, lat_w);
        let shape_key = (batch, img_len, txt_len as i32);

        let (img_out_f32, cache_hit) = if let Some(c) = cache
            && threshold > 0.0
            && !self.blocks.is_empty()
        {
            let (first_img, first_txt) = self.blocks[0].forward(
                &img_embed,
                &txt_embed,
                &temb_f32,
                &rope,
                self.compute_dtype,
            )?;
            let first_res = first_img.subtract(&img_embed);

            let can_compare = c.shape_key == Some(shape_key)
                && c.prev_first_residual.is_some()
                && c.prev_tail_residual.is_some();

            let mut use_cached = false;
            if can_compare && allow_skip {
                let prev_first = c
                    .prev_first_residual
                    .as_ref()
                    .expect("checked is_some above");
                let num = first_res.subtract(prev_first).abs_val().mean_all();
                let den = prev_first.abs_val().mean_all();
                num.eval();
                den.eval();
                let denom = den.item_f32().max(1e-6);
                let rel_l1 = num.item_f32() / denom;
                if rel_l1.is_finite() {
                    c.accumulated_rel_l1 += rel_l1;
                    if c.accumulated_rel_l1 < threshold {
                        use_cached = true;
                    }
                }
            }

            if use_cached {
                let prev_tail = c
                    .prev_tail_residual
                    .as_ref()
                    .expect("checked is_some above");
                (img_embed.add(prev_tail), true)
            } else {
                let mut img_f32 = first_img;
                let mut txt_f32 = first_txt;
                for blk in &self.blocks[1..] {
                    (img_f32, txt_f32) =
                        blk.forward(&img_f32, &txt_f32, &temb_f32, &rope, self.compute_dtype)?;
                }
                let mut joint = ops::concatenate_owned_axis(&[txt_f32, img_f32], 1);
                for blk in &self.single_blocks {
                    joint = blk.forward(&joint, &temb_f32, &rope, self.compute_dtype)?;
                }
                let dim = joint.dim(2);
                let out_img = joint.slice(
                    &[0, txt_len as i32, 0],
                    &[batch, txt_len as i32 + img_len, dim],
                );
                let tail_res = out_img.subtract(&img_embed);
                first_res.eval();
                tail_res.eval();
                c.prev_first_residual = Some(first_res);
                c.prev_tail_residual = Some(tail_res);
                c.shape_key = Some(shape_key);
                c.accumulated_rel_l1 = 0.0;
                (out_img, false)
            }
        } else {
            let mut img_f32 = img_embed;
            let mut txt_f32 = txt_embed;
            for blk in &self.blocks {
                (img_f32, txt_f32) =
                    blk.forward(&img_f32, &txt_f32, &temb_f32, &rope, self.compute_dtype)?;
            }
            let mut joint = ops::concatenate_owned_axis(&[txt_f32, img_f32], 1);
            for blk in &self.single_blocks {
                joint = blk.forward(&joint, &temb_f32, &rope, self.compute_dtype)?;
            }
            let dim = joint.dim(2);
            (
                joint.slice(
                    &[0, txt_len as i32, 0],
                    &[batch, txt_len as i32 + img_len, dim],
                ),
                false,
            )
        };

        // Diffusers AdaLayerNormContinuous: mod yields (scale, shift)
        let mod_out = ops::split(&self.norm_out_linear.forward(&temb_f32.fused_silu()), 2, -1);
        let final_normed = img_out_f32.fused_adaln_modulate(
            &mod_out[1],
            &mod_out[0],
            FLUX_NORM_EPS,
            self.compute_dtype,
        );
        Ok((self.proj_out.forward(&final_normed), cache_hit))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn synthetic_tiny_flux_weights(
        cfg: &FluxTransformerConfig,
    ) -> HashMap<String, Array> {
        let mut map = HashMap::new();
        let dim = cfg.inner_dim() as i32;
        let hd = cfg.attention_head_dim as i32;
        let add_lin = |m: &mut HashMap<String, Array>, p: &str, o: i32, i: i32| {
            let seed = p
                .bytes()
                .fold(13usize, |a, b| a.wrapping_mul(31).wrapping_add(b as usize));
            let w: Vec<f32> = (0..(o * i) as usize)
                .map(|idx| {
                    let n = idx.wrapping_mul(11).wrapping_add(seed) % 23;
                    (n as f32 - 11.0) * 0.015
                })
                .collect();
            let b: Vec<f32> = (0..o as usize)
                .map(|idx| {
                    let n = idx.wrapping_mul(7).wrapping_add(seed) % 17;
                    (n as f32 - 8.0) * 0.01
                })
                .collect();
            m.insert(format!("{p}.weight"), Array::from_f32_slice(&w, &[o, i]));
            m.insert(format!("{p}.bias"), Array::from_f32_slice(&b, &[o]));
        };

        add_lin(&mut map, "x_embedder", dim, cfg.in_channels as i32);
        add_lin(
            &mut map,
            "context_embedder",
            dim,
            cfg.joint_attention_dim as i32,
        );
        add_lin(
            &mut map,
            "time_text_embed.timestep_embedder.linear_1",
            dim,
            256,
        );
        add_lin(
            &mut map,
            "time_text_embed.timestep_embedder.linear_2",
            dim,
            dim,
        );
        if cfg.guidance_embeds {
            add_lin(
                &mut map,
                "time_text_embed.guidance_embedder.linear_1",
                dim,
                256,
            );
            add_lin(
                &mut map,
                "time_text_embed.guidance_embedder.linear_2",
                dim,
                dim,
            );
        }
        add_lin(
            &mut map,
            "time_text_embed.text_embedder.linear_1",
            dim,
            cfg.pooled_projection_dim as i32,
        );
        add_lin(&mut map, "time_text_embed.text_embedder.linear_2", dim, dim);

        for i in 0..cfg.num_layers {
            let p = format!("transformer_blocks.{i}");
            add_lin(&mut map, &format!("{p}.norm1.linear"), 6 * dim, dim);
            add_lin(&mut map, &format!("{p}.norm1_context.linear"), 6 * dim, dim);
            for k in [
                "to_q",
                "to_k",
                "to_v",
                "add_q_proj",
                "add_k_proj",
                "add_v_proj",
                "to_out.0",
                "to_add_out",
            ] {
                add_lin(&mut map, &format!("{p}.attn.{k}"), dim, dim);
            }
            for k in ["norm_q", "norm_k", "norm_added_q", "norm_added_k"] {
                map.insert(format!("{p}.attn.{k}.weight"), Array::ones_f32(&[hd]));
            }
            add_lin(&mut map, &format!("{p}.ff.net.0.proj"), 4 * dim, dim);
            add_lin(&mut map, &format!("{p}.ff.net.2"), dim, 4 * dim);
            add_lin(
                &mut map,
                &format!("{p}.ff_context.net.0.proj"),
                4 * dim,
                dim,
            );
            add_lin(&mut map, &format!("{p}.ff_context.net.2"), dim, 4 * dim);
        }

        for i in 0..cfg.num_single_layers {
            let p = format!("single_transformer_blocks.{i}");
            add_lin(&mut map, &format!("{p}.norm.linear"), 3 * dim, dim);
            for k in ["to_q", "to_k", "to_v"] {
                add_lin(&mut map, &format!("{p}.attn.{k}"), dim, dim);
            }
            map.insert(format!("{p}.attn.norm_q.weight"), Array::ones_f32(&[hd]));
            map.insert(format!("{p}.attn.norm_k.weight"), Array::ones_f32(&[hd]));
            add_lin(&mut map, &format!("{p}.proj_mlp"), 4 * dim, dim);
            add_lin(&mut map, &format!("{p}.proj_out"), dim, 5 * dim);
        }

        add_lin(&mut map, "norm_out.linear", 2 * dim, dim);
        add_lin(
            &mut map,
            "proj_out",
            cfg.resolved_out_channels() as i32,
            dim,
        );
        map
    }

    #[test]
    fn flux_dev_and_schnell_forward_and_quantization_work() {
        for guidance in [false, true] {
            let cfg = FluxTransformerConfig {
                in_channels: 8,
                out_channels: Some(8),
                num_layers: 1,
                num_single_layers: 1,
                attention_head_dim: 16,
                num_attention_heads: 4,
                joint_attention_dim: 32,
                pooled_projection_dim: 16,
                guidance_embeds: guidance,
                patch_size: 1,
                axes_dims_rope: [4, 6, 6],
                pmetal_quantization: None,
            };
            let x = Array::from_f32_slice(
                &(0..32)
                    .map(|i| (i as f32 - 15.0) * 0.05)
                    .collect::<Vec<_>>(),
                &[1, 4, 8],
            );
            let txt = Array::from_f32_slice(
                &(0..96)
                    .map(|i| ((i % 19) as f32 - 9.0) * 0.04)
                    .collect::<Vec<_>>(),
                &[1, 3, 32],
            );
            let pool = Array::from_f32_slice(
                &(0..16).map(|i| (i as f32 - 7.5) * 0.05).collect::<Vec<_>>(),
                &[1, 16],
            );

            let base_flux = FluxTransformer2D::from_weights(
                cfg.clone(),
                synthetic_tiny_flux_weights(&cfg),
                Dtype::Bfloat16,
                QuantizationMode::None,
            )
            .unwrap();
            let base_out = base_flux.forward(&x, &txt, &pool, 0.5, 3.5, 2, 2).unwrap();
            let base_f32 = base_out.as_dtype(Dtype::Float32.as_i32());
            base_f32.eval();
            assert_eq!(base_f32.shape(), &[1, 4, 8]);
            let base_vals = base_f32.as_slice::<f32>();
            assert!(base_vals.iter().all(|v| v.is_finite()));
            assert!(
                base_vals.iter().any(|v| v.abs() > 1e-4),
                "flux output should be non-zero"
            );

            let q8_flux = FluxTransformer2D::from_weights(
                cfg.clone(),
                synthetic_tiny_flux_weights(&cfg),
                Dtype::Bfloat16,
                QuantizationMode::Q8,
            )
            .unwrap();
            let q8_out = q8_flux.forward(&x, &txt, &pool, 0.5, 3.5, 2, 2).unwrap();
            let q8_f32 = q8_out.as_dtype(Dtype::Float32.as_i32());
            q8_f32.eval();
            let q8_vals = q8_f32.as_slice::<f32>();
            assert!(q8_vals.iter().all(|v| v.is_finite()));
            let max_diff = base_vals
                .iter()
                .zip(q8_vals)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_abs = base_vals.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(
                max_diff < 0.1 * max_abs.max(1.0),
                "Q8 flux output drifted from baseline: {max_diff} (scale {max_abs})"
            );
        }
    }
}
