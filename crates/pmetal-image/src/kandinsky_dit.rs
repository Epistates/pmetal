//! Kandinsky ImageSR 2.0 3D Diffusion Transformer (`KandinskyImageSRBakedTransformer3DModel`).
//!
//! Supports both the baked-modulation release (`Kandinsky-ImageSR-2.0`), the Diffusers
//! bundle (`Kandinsky-ImageSR-2.0-Diffusers`), GGUF checkpoints, FP8 checkpoints, and
//! pre-quantized MLX bundles (`save_to_dir` / `pmetal_quantization`), auto-detecting
//! `visual_modulation_table` vs. unbaked `visual_modulation.out_layer` directly from
//! loaded tensors.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use pmetal_runtime::QuantizedMode;
use pmetal_runtime::compat::nn::Linear;
use pmetal_runtime::compat::{Array, Dtype, nn, ops};
use pmetal_runtime::inline_array::clear_cache;
use pmetal_runtime::native_weight::QuantParams;
use serde::{Deserialize, Serialize};

use crate::error::{ImageError, Result};
use crate::gguf::load_gguf_tensors_with_packing;
use crate::kernels::rope_3d_interleaved_bhnd;
use crate::lora::{LoraSpec, apply_lora_specs};
use crate::weights::{
    SavedQuantConfig, cast_if_needed, ensure_all_consumed, expect_shape, export_linear_tensors,
    find_gguf_file, load_component_tensors, load_fused_qkv_linear, load_linear_maybe_quantized,
    resolve_safetensors_files, save_component_safetensors, take_opt_tensor, take_tensor,
};

const DIT_LAYER_NORM_EPS: f32 = 1e-5;
const DIT_ROPE_MAX_PERIOD: f32 = 10000.0;
const QUANT_GROUP_SIZE_AFFINE: i32 = 64;
const QUANT_GROUP_SIZE_MXFP4: i32 = 32;
const QUANT_GROUP_SIZE_NVFP4: i32 = 16;

fn default_in_visual_dim() -> usize {
    16
}
fn default_out_visual_dim() -> usize {
    16
}
fn default_time_dim() -> usize {
    512
}
fn default_patch_size() -> [usize; 3] {
    [1, 2, 2]
}
fn default_model_dim() -> usize {
    2560
}
fn default_ff_dim() -> usize {
    10240
}
fn default_num_visual_blocks() -> usize {
    50
}
fn default_axes_dims() -> [usize; 3] {
    [32, 48, 48]
}
fn default_attention_type() -> String {
    "regular".to_string()
}

/// Optional weight quantization applied to transformer block projections on load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantizationMode {
    /// Keep BF16 transformer weights unquantized.
    #[default]
    None,
    /// MLX affine 8-bit quantization (group size 64) on the 50 transformer blocks.
    Q8,
    /// MLX affine 4-bit quantization (group size 64) on the 50 transformer blocks.
    Q4,
    /// OCP MXFP4 4-bit quantization (group size 32) on the 50 transformer blocks.
    Mxfp4,
    /// NVIDIA NVFP4 4-bit two-level quantization (group size 16) on the 50 transformer blocks.
    Nvfp4,
}

impl QuantizationMode {
    /// Return CLI / config string representation (`none`, `q8`, `q4`, `mxfp4`, `nvfp4`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
        }
    }

    fn to_quant_params(self) -> Option<QuantParams> {
        match self {
            Self::None => None,
            Self::Q8 => Some(QuantParams {
                bits: 8,
                group_size: QUANT_GROUP_SIZE_AFFINE,
                mode: QuantizedMode::Affine,
            }),
            Self::Q4 => Some(QuantParams {
                bits: 4,
                group_size: QUANT_GROUP_SIZE_AFFINE,
                mode: QuantizedMode::Affine,
            }),
            Self::Mxfp4 => Some(QuantParams {
                bits: 4,
                group_size: QUANT_GROUP_SIZE_MXFP4,
                mode: QuantizedMode::Mxfp4,
            }),
            Self::Nvfp4 => Some(QuantParams {
                bits: 4,
                group_size: QUANT_GROUP_SIZE_NVFP4,
                mode: QuantizedMode::Nvfp4,
            }),
        }
    }

    fn to_saved_config(self) -> Option<SavedQuantConfig> {
        self.to_quant_params().map(|p| SavedQuantConfig {
            bits: p.bits,
            group_size: p.group_size,
            mode: match p.mode {
                QuantizedMode::Affine => "affine",
                QuantizedMode::Mxfp4 => "mxfp4",
                QuantizedMode::Nvfp4 => "nvfp4",
                QuantizedMode::Mxfp8 => "mxfp8",
                _ => "affine",
            }
            .to_string(),
            fused_qkv: true,
        })
    }
}

impl std::fmt::Display for QuantizationMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for QuantizationMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "bf16" | "off" => Ok(Self::None),
            "q8" | "int8" | "8bit" => Ok(Self::Q8),
            "q4" | "int4" | "4bit" => Ok(Self::Q4),
            "mxfp4" => Ok(Self::Mxfp4),
            "nvfp4" => Ok(Self::Nvfp4),
            other => Err(format!(
                "unsupported quantization mode '{other}' (expected none, q8, q4, mxfp4, or nvfp4)"
            )),
        }
    }
}

/// Configuration for [`KandinskyImageSrTransformer`], matching `transformer/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KandinskySrTransformerConfig {
    /// Visual latent input channel count (`16`).
    #[serde(default = "default_in_visual_dim")]
    pub in_visual_dim: usize,
    /// Visual latent output channel count (`16`).
    #[serde(default = "default_out_visual_dim")]
    pub out_visual_dim: usize,
    /// Timestep embedding dimension (`512`).
    #[serde(default = "default_time_dim")]
    pub time_dim: usize,
    /// 3D patch size `(T, H, W)` (`[1, 2, 2]`).
    #[serde(default = "default_patch_size")]
    pub patch_size: [usize; 3],
    /// Transformer hidden dimension (`2560`).
    #[serde(default = "default_model_dim")]
    pub model_dim: usize,
    /// Feed-forward intermediate dimension (`10240`).
    #[serde(default = "default_ff_dim")]
    pub ff_dim: usize,
    /// Number of visual DiT blocks (`50`).
    #[serde(default = "default_num_visual_blocks")]
    pub num_visual_blocks: usize,
    /// 3D RoPE head dimension partition `(T, H, W)` (`[32, 48, 48]`).
    #[serde(default = "default_axes_dims")]
    pub axes_dims: [usize; 3],
    /// Whether an additional visual condition + mask concatenation is expected (`false`).
    #[serde(default)]
    pub visual_cond: bool,
    /// Attention kernel mode (`"regular"`).
    #[serde(default = "default_attention_type")]
    pub attention_type: String,
    /// Discrete timesteps stored in `time_embed_table` / `xattn_bias_table`.
    #[serde(default)]
    pub baked_timesteps: Vec<f32>,
    /// Expected spatial latent side (`128` for 1024px tiles), if constrained.
    #[serde(default)]
    pub baked_latent_size: Option<usize>,
    /// Whether `visual_modulation_table` replaced per-block modulation MLPs.
    /// When `None`, auto-detected from tensor keys.
    #[serde(default)]
    pub baked_visual_modulation: Option<bool>,
    /// Optional metadata recording pre-quantized linear weights saved by PMetal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pmetal_quantization: Option<SavedQuantConfig>,
}

impl KandinskySrTransformerConfig {
    /// Attention head dimension (`sum(axes_dims)`).
    pub fn head_dim(&self) -> usize {
        self.axes_dims.iter().sum()
    }

    /// Number of attention heads (`model_dim / head_dim`).
    pub fn num_heads(&self) -> usize {
        self.model_dim / self.head_dim()
    }

    /// Embedded input channels before patching (`2 * in_visual_dim + 1` if `visual_cond`, else `in_visual_dim`).
    pub fn visual_embed_dim(&self) -> usize {
        if self.visual_cond {
            2 * self.in_visual_dim + 1
        } else {
            self.in_visual_dim
        }
    }

    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.attention_type != "regular" {
            return Err(ImageError::InvalidConfig(format!(
                "unsupported transformer attention_type '{}' (expected 'regular')",
                self.attention_type
            )));
        }
        for &d in &self.axes_dims {
            if d == 0 || d % 2 != 0 {
                return Err(ImageError::InvalidConfig(format!(
                    "RoPE axes_dims must be positive even integers, got {:?}",
                    self.axes_dims
                )));
            }
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || self.model_dim % head_dim != 0 {
            return Err(ImageError::InvalidConfig(format!(
                "model_dim {} must be divisible by head_dim {head_dim}",
                self.model_dim
            )));
        }
        for &p in &self.patch_size {
            if p == 0 {
                return Err(ImageError::InvalidConfig(format!(
                    "patch_size entries must be positive, got {:?}",
                    self.patch_size
                )));
            }
        }
        Ok(())
    }
}

fn eval_linear(linear: &Linear) {
    linear.weight.value.eval();
    if let Some(ref b) = linear.bias.value {
        b.eval();
    }
    if let Some(ref q) = linear.quant {
        q.scales.eval();
        if let Some(ref qb) = q.biases {
            qb.eval();
        }
        if let Some(ref ts) = q.tensor_scale {
            ts.eval();
        }
    }
}

fn maybe_quantize_linear(linear: &mut Linear, quant: QuantizationMode) -> Result<()> {
    let Some(params) = quant.to_quant_params() else {
        return Ok(());
    };
    if linear.quant.is_none() {
        linear.quantize(params)?;
    }
    Ok(())
}

/// Precomputed `(cos, sin)` tables for 3D axial RoPE shaped `[N, head_dim / 2]` in F32.
#[derive(Debug, Clone)]
struct RopeCosSin {
    cos: Array,
    sin: Array,
}

type RopeCacheKey = (usize, usize, usize, [u32; 3]);

fn axis_freqs(dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let log_max = DIT_ROPE_MAX_PERIOD.ln();
    (0..half)
        .map(|k| (-log_max * (k as f32) / (half as f32)).exp())
        .collect()
}

fn compute_rope_3d(
    axes_dims: [usize; 3],
    t_len: usize,
    h_len: usize,
    w_len: usize,
    scale_factor: [f32; 3],
) -> RopeCosSin {
    let d_t = axes_dims[0] / 2;
    let d_h = axes_dims[1] / 2;
    let d_w = axes_dims[2] / 2;
    let total_half = d_t + d_h + d_w;
    let n = t_len * h_len * w_len;

    let freqs_t = axis_freqs(axes_dims[0]);
    let freqs_h = axis_freqs(axes_dims[1]);
    let freqs_w = axis_freqs(axes_dims[2]);

    let mut cos_buf = Vec::with_capacity(n * total_half);
    let mut sin_buf = Vec::with_capacity(n * total_half);

    for t in 0..t_len {
        let tf = t as f32 / scale_factor[0];
        for h in 0..h_len {
            let hf = h as f32 / scale_factor[1];
            for w in 0..w_len {
                let wf = w as f32 / scale_factor[2];
                for &f in &freqs_t {
                    let a = tf * f;
                    cos_buf.push(a.cos());
                    sin_buf.push(a.sin());
                }
                for &f in &freqs_h {
                    let a = hf * f;
                    cos_buf.push(a.cos());
                    sin_buf.push(a.sin());
                }
                for &f in &freqs_w {
                    let a = wf * f;
                    cos_buf.push(a.cos());
                    sin_buf.push(a.sin());
                }
            }
        }
    }

    let cos = Array::from_f32_slice(&cos_buf, &[n as i32, total_half as i32]);
    let sin = Array::from_f32_slice(&sin_buf, &[n as i32, total_half as i32]);
    cos.eval();
    sin.eval();
    RopeCosSin { cos, sin }
}

#[derive(Debug)]
enum TimestepEmbedder {
    BakedTable(Array),
    ContinuousMlp {
        in_layer: Box<Linear>,
        out_layer: Box<Linear>,
        in_features: usize,
    },
}

impl TimestepEmbedder {
    fn embed(&self, timestep: f32, baked_timesteps: &[f32]) -> Result<Array> {
        match self {
            Self::BakedTable(table) => {
                let idx = resolve_baked_index(timestep, baked_timesteps)? as i32;
                let width = table.dim(1);
                Ok(table.slice(&[idx, 0], &[idx + 1, width]))
            }
            Self::ContinuousMlp {
                in_layer,
                out_layer,
                in_features,
            } => {
                let half = in_features / 2;
                let freqs = axis_freqs(*in_features);
                let mut emb = Vec::with_capacity(*in_features);
                for &f in &freqs[..half] {
                    emb.push((timestep * f).cos());
                }
                for &f in &freqs[..half] {
                    emb.push((timestep * f).sin());
                }
                let t_arr = Array::from_f32_slice(&emb, &[1, *in_features as i32]);
                Ok(out_layer.forward(&in_layer.forward(&t_arr).fused_silu()))
            }
        }
    }
}

fn resolve_baked_index(timestep: f32, baked_timesteps: &[f32]) -> Result<usize> {
    if baked_timesteps.is_empty() {
        return Err(ImageError::InvalidInput(
            "transformer has no baked_timesteps configured".to_string(),
        ));
    }
    let mut best_idx = 0usize;
    let mut best_dist = f32::INFINITY;
    for (i, &t) in baked_timesteps.iter().enumerate() {
        let d = (t - timestep).abs();
        if d < best_dist {
            best_dist = d;
            best_idx = i;
        }
    }
    if best_dist > 1e-6 {
        return Err(ImageError::InvalidInput(format!(
            "timestep {timestep} is not baked; available values: {baked_timesteps:?}"
        )));
    }
    Ok(best_idx)
}

#[derive(Debug)]
enum BlockModulation {
    BakedTable(Array),
    Mlp(Box<Linear>),
}

#[derive(Debug)]
struct Kandinsky5Attention {
    num_heads: i32,
    head_dim: i32,
    to_qkv: Linear,
    query_norm_weight: Array,
    key_norm_weight: Array,
    out_layer: Linear,
}

impl Kandinsky5Attention {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        model_dim: usize,
        head_dim: usize,
        compute_dtype: Dtype,
        quant: QuantizationMode,
        saved_quant: Option<&SavedQuantConfig>,
    ) -> Result<Self> {
        let mut to_qkv = load_fused_qkv_linear(
            tensors,
            prefix,
            ("to_query", "to_key", "to_value"),
            model_dim,
            true,
            compute_dtype,
            saved_quant,
        )?;
        let mut out_layer = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.out_layer"),
            model_dim,
            model_dim,
            true,
            compute_dtype,
            saved_quant,
        )?;

        maybe_quantize_linear(&mut to_qkv, quant)?;
        maybe_quantize_linear(&mut out_layer, quant)?;
        eval_linear(&to_qkv);
        eval_linear(&out_layer);

        let qn_key = format!("{prefix}.query_norm.weight");
        let kn_key = format!("{prefix}.key_norm.weight");
        let qn = take_tensor(tensors, &qn_key)?;
        let kn = take_tensor(tensors, &kn_key)?;
        expect_shape(&qn, &[head_dim as i32], &qn_key)?;
        expect_shape(&kn, &[head_dim as i32], &kn_key)?;
        let qn_f32 = cast_if_needed(qn, Dtype::Float32);
        let kn_f32 = cast_if_needed(kn, Dtype::Float32);
        qn_f32.eval();
        kn_f32.eval();

        Ok(Self {
            num_heads: (model_dim / head_dim) as i32,
            head_dim: head_dim as i32,
            to_qkv,
            query_norm_weight: qn_f32,
            key_norm_weight: kn_f32,
            out_layer,
        })
    }

    fn forward(&self, x: &Array, rope: &RopeCosSin) -> Result<Array> {
        let shape = x.shape();
        let batch = shape[0];
        let seq_len = shape[1];
        let model_dim = shape[2];
        let out_dtype = x.dtype();

        let qkv = self.to_qkv.forward(x);
        let parts = ops::split(&qkv, 3, -1);

        // PyTorch nn.RMSNorm defaults eps to torch.finfo(x.dtype).eps == f32::EPSILON when x is fp32.
        // Keeping Q/K in F32 directly into the Metal 3D RoPE kernel eliminates 2 casts and 2 transposes.
        let q_normed = parts[0]
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .as_dtype(Dtype::Float32.as_i32())
            .rms_norm(Some(&self.query_norm_weight), f32::EPSILON);
        let k_normed = parts[1]
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .as_dtype(Dtype::Float32.as_i32())
            .rms_norm(Some(&self.key_norm_weight), f32::EPSILON);
        let v = parts[2]
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        let q = rope_3d_interleaved_bhnd(&q_normed, &rope.cos, &rope.sin, out_dtype)?;
        let k = rope_3d_interleaved_bhnd(&k_normed, &rope.cos, &rope.sin, out_dtype)?;

        let scale = (self.head_dim as f32).powf(-0.5);
        let attn = q
            .sdpa(&k, &v, scale, "")
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, model_dim]);
        Ok(self.out_layer.forward(&attn))
    }
}

#[derive(Debug)]
struct Kandinsky5FeedForward {
    in_layer: Linear,
    out_layer: Linear,
}

impl Kandinsky5FeedForward {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        model_dim: usize,
        ff_dim: usize,
        compute_dtype: Dtype,
        quant: QuantizationMode,
        saved_quant: Option<&SavedQuantConfig>,
    ) -> Result<Self> {
        let mut in_layer = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.in_layer"),
            ff_dim,
            model_dim,
            false,
            compute_dtype,
            saved_quant,
        )?;
        let mut out_layer = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.out_layer"),
            model_dim,
            ff_dim,
            false,
            compute_dtype,
            saved_quant,
        )?;
        maybe_quantize_linear(&mut in_layer, quant)?;
        maybe_quantize_linear(&mut out_layer, quant)?;
        eval_linear(&in_layer);
        eval_linear(&out_layer);
        Ok(Self {
            in_layer,
            out_layer,
        })
    }

    fn forward(&self, x: &Array) -> Array {
        self.out_layer
            .forward(&self.in_layer.forward(x).fused_gelu_erf())
    }
}

#[derive(Debug)]
struct KandinskyImageSrBlock {
    modulation: BlockModulation,
    self_attention: Kandinsky5Attention,
    feed_forward: Kandinsky5FeedForward,
    xattn_bias_table: Option<Array>,
    model_dim: i32,
}

impl KandinskyImageSrBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        model_dim: usize,
        time_dim: usize,
        ff_dim: usize,
        head_dim: usize,
        num_timesteps: usize,
        baked_visual_modulation: bool,
        compute_dtype: Dtype,
        quant: QuantizationMode,
        saved_quant: Option<&SavedQuantConfig>,
    ) -> Result<Self> {
        let modulation = if baked_visual_modulation {
            let key = format!("{prefix}.visual_modulation_table");
            let table = take_tensor(tensors, &key)?;
            expect_shape(
                &table,
                &[num_timesteps as i32, (6 * model_dim) as i32],
                &key,
            )?;
            let table_f32 = cast_if_needed(table, Dtype::Float32);
            table_f32.eval();
            BlockModulation::BakedTable(table_f32)
        } else {
            let linear = load_linear_maybe_quantized(
                tensors,
                &format!("{prefix}.visual_modulation.out_layer"),
                9 * model_dim,
                time_dim,
                true,
                Dtype::Float32,
                None,
            )?;
            eval_linear(&linear);
            BlockModulation::Mlp(Box::new(linear))
        };

        let self_attention = Kandinsky5Attention::load(
            tensors,
            &format!("{prefix}.self_attention"),
            model_dim,
            head_dim,
            compute_dtype,
            quant,
            saved_quant,
        )?;
        let feed_forward = Kandinsky5FeedForward::load(
            tensors,
            &format!("{prefix}.feed_forward"),
            model_dim,
            ff_dim,
            compute_dtype,
            quant,
            saved_quant,
        )?;

        let bias_key = format!("{prefix}.xattn_bias_table");
        let xattn_bias_table = if num_timesteps > 0 {
            if let Some(bias) = take_opt_tensor(tensors, &bias_key) {
                expect_shape(&bias, &[num_timesteps as i32, model_dim as i32], &bias_key)?;
                let b_f32 = cast_if_needed(bias, Dtype::Float32);
                b_f32.eval();
                Some(b_f32)
            } else {
                None
            }
        } else {
            take_opt_tensor(tensors, &bias_key).map(|b| {
                let f = cast_if_needed(b, Dtype::Float32);
                f.eval();
                f
            })
        };

        Ok(Self {
            modulation,
            self_attention,
            feed_forward,
            xattn_bias_table,
            model_dim: model_dim as i32,
        })
    }

    fn forward(
        &self,
        visual_embed_f32: &Array,
        time_embed_f32: &Array,
        rope: &RopeCosSin,
        t_idx: Option<usize>,
        compute_dtype: Dtype,
    ) -> Result<Array> {
        let (sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate) = match &self.modulation {
            BlockModulation::BakedTable(table) => {
                let idx = t_idx.ok_or_else(|| {
                    ImageError::InvalidInput(
                        "baked visual modulation requires baked timestep index".to_string(),
                    )
                })? as i32;
                let row = table
                    .slice(&[idx, 0], &[idx + 1, 6 * self.model_dim])
                    .expand_dims(1);
                let parts = ops::split(&row, 6, -1);
                (
                    parts[0].clone(),
                    parts[1].clone(),
                    parts[2].clone(),
                    parts[3].clone(),
                    parts[4].clone(),
                    parts[5].clone(),
                )
            }
            BlockModulation::Mlp(linear) => {
                let mod_out = linear.forward(&time_embed_f32.fused_silu()).expand_dims(1);
                let parts = ops::split(&mod_out, 9, -1);
                (
                    parts[0].clone(),
                    parts[1].clone(),
                    parts[2].clone(),
                    parts[6].clone(),
                    parts[7].clone(),
                    parts[8].clone(),
                )
            }
        };

        let attn_in = visual_embed_f32.fused_adaln_modulate(
            &sa_shift,
            &sa_scale,
            DIT_LAYER_NORM_EPS,
            compute_dtype,
        );
        let attn_out = self.self_attention.forward(&attn_in, rope)?;

        let xattn_bias = match (&self.xattn_bias_table, t_idx) {
            (Some(table), Some(i)) => {
                let idx = i as i32;
                Some(
                    table
                        .slice(&[idx, 0], &[idx + 1, self.model_dim])
                        .expand_dims(1),
                )
            }
            _ => None,
        };
        let post_attn_f32 =
            visual_embed_f32.fused_gated_residual(&sa_gate, &attn_out, xattn_bias.as_ref());

        let ff_in = post_attn_f32.fused_adaln_modulate(
            &ff_shift,
            &ff_scale,
            DIT_LAYER_NORM_EPS,
            compute_dtype,
        );
        let ff_out = self.feed_forward.forward(&ff_in);
        Ok(post_attn_f32.fused_gated_residual(&ff_gate, &ff_out, None))
    }
}

/// Kandinsky 5 ImageSR 3D Diffusion Transformer with baked or continuous timestep conditioning.
#[derive(Debug)]
pub struct KandinskyImageSrTransformer {
    config: KandinskySrTransformerConfig,
    compute_dtype: Dtype,
    quantization: QuantizationMode,
    time_embed: TimestepEmbedder,
    visual_in: Linear,
    blocks: Vec<KandinskyImageSrBlock>,
    out_mod: Linear,
    out_proj: Linear,
    rope_cache: Mutex<HashMap<RopeCacheKey, RopeCosSin>>,
}

impl KandinskyImageSrTransformer {
    /// Load from a `transformer/` directory (`config.json` + `.safetensors` or `.gguf`).
    pub fn from_dir(transformer_dir: &Path, dtype: Dtype, quant: QuantizationMode) -> Result<Self> {
        Self::from_dir_with_options(transformer_dir, dtype, quant, None, &[])
    }

    /// Load from `transformer_dir`, overriding weights with an explicit `.gguf` file and/or merging LoRA adapters.
    pub fn from_dir_with_options(
        transformer_dir: &Path,
        dtype: Dtype,
        quant: QuantizationMode,
        gguf_override: Option<&Path>,
        loras: &[LoraSpec],
    ) -> Result<Self> {
        let cfg_path = transformer_dir.join("config.json");
        let mut cfg: KandinskySrTransformerConfig =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
        let preserve_q8_packed = quant == QuantizationMode::None
            && loras.is_empty()
            && cfg.pmetal_quantization.is_none();
        let (mut tensors, gguf_saved_quant) = match gguf_override {
            Some(gguf_path) => {
                load_gguf_tensors_with_packing(gguf_path, dtype, preserve_q8_packed)?
            }
            None if resolve_safetensors_files(transformer_dir).is_err() => {
                if let Some(gguf_path) = find_gguf_file(transformer_dir)? {
                    load_gguf_tensors_with_packing(&gguf_path, dtype, preserve_q8_packed)?
                } else {
                    (load_component_tensors(transformer_dir, dtype)?, None)
                }
            }
            None => (load_component_tensors(transformer_dir, dtype)?, None),
        };
        if cfg.pmetal_quantization.is_none() {
            cfg.pmetal_quantization = gguf_saved_quant;
        }
        if !loras.is_empty() {
            if cfg.pmetal_quantization.is_some() {
                return Err(ImageError::InvalidInput(
                    "LoRA merging requires unquantized BF16/FP8/GGUF base weights (cannot merge onto pre-packed quantized checkpoint)".to_string(),
                ));
            }
            apply_lora_specs(&mut tensors, loras)?;
        }
        Self::from_weights(cfg, tensors, dtype, quant)
    }

    /// Construct from parsed configuration and loaded tensor map.
    pub fn from_weights(
        config: KandinskySrTransformerConfig,
        mut tensors: HashMap<String, Array>,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        config.validate()?;

        let saved_quant = config.pmetal_quantization.clone();
        let effective_quant = if saved_quant.is_some() {
            QuantizationMode::None
        } else {
            quant
        };

        let baked_visual_modulation = config.baked_visual_modulation.unwrap_or_else(|| {
            tensors.contains_key("visual_transformer_blocks.0.visual_modulation_table")
        });

        let num_t = config.baked_timesteps.len();
        let time_embed = if let Some(time_embed_table) =
            take_opt_tensor(&mut tensors, "time_embed_table")
        {
            expect_shape(
                &time_embed_table,
                &[num_t as i32, config.time_dim as i32],
                "time_embed_table",
            )?;
            let table = cast_if_needed(time_embed_table, Dtype::Float32);
            table.eval();
            TimestepEmbedder::BakedTable(table)
        } else if let Some(in_w) = tensors.get("time_embeddings.in_layer.weight") {
            let in_features = in_w.dim(1) as usize;
            let in_layer = load_linear_maybe_quantized(
                &mut tensors,
                "time_embeddings.in_layer",
                config.time_dim,
                in_features,
                true,
                Dtype::Float32,
                None,
            )?;
            let out_layer = load_linear_maybe_quantized(
                &mut tensors,
                "time_embeddings.out_layer",
                config.time_dim,
                config.time_dim,
                true,
                Dtype::Float32,
                None,
            )?;
            eval_linear(&in_layer);
            eval_linear(&out_layer);
            TimestepEmbedder::ContinuousMlp {
                in_layer: Box::new(in_layer),
                out_layer: Box::new(out_layer),
                in_features,
            }
        } else {
            return Err(ImageError::WeightLoad(
                "missing both 'time_embed_table' and 'time_embeddings.in_layer.weight'".to_string(),
            ));
        };

        let patch_prod: usize = config.patch_size.iter().product();
        let visual_in = load_linear_maybe_quantized(
            &mut tensors,
            "visual_embeddings.in_layer",
            config.model_dim,
            patch_prod * config.visual_embed_dim(),
            true,
            dtype,
            None,
        )?;
        eval_linear(&visual_in);

        let head_dim = config.head_dim();
        let mut blocks = Vec::with_capacity(config.num_visual_blocks);
        for i in 0..config.num_visual_blocks {
            blocks.push(KandinskyImageSrBlock::load(
                &mut tensors,
                &format!("visual_transformer_blocks.{i}"),
                config.model_dim,
                config.time_dim,
                config.ff_dim,
                head_dim,
                num_t,
                baked_visual_modulation,
                dtype,
                effective_quant,
                saved_quant.as_ref(),
            )?);
            if effective_quant != QuantizationMode::None {
                clear_cache();
            }
        }

        let out_mod = load_linear_maybe_quantized(
            &mut tensors,
            "out_layer.modulation.out_layer",
            2 * config.model_dim,
            config.time_dim,
            true,
            Dtype::Float32,
            None,
        )?;
        let out_proj = load_linear_maybe_quantized(
            &mut tensors,
            "out_layer.out_layer",
            patch_prod * config.out_visual_dim,
            config.model_dim,
            true,
            dtype,
            None,
        )?;
        eval_linear(&out_mod);
        eval_linear(&out_proj);

        ensure_all_consumed(&tensors, "KandinskyImageSrTransformer")?;
        clear_cache();

        let stored_quant = if let Some(ref sq) = saved_quant {
            match (sq.mode.as_str(), sq.bits) {
                ("affine", 8) => QuantizationMode::Q8,
                ("affine", 4) => QuantizationMode::Q4,
                ("mxfp4", 4) => QuantizationMode::Mxfp4,
                ("nvfp4", 4) => QuantizationMode::Nvfp4,
                _ => QuantizationMode::None,
            }
        } else {
            quant
        };

        Ok(Self {
            config,
            compute_dtype: dtype,
            quantization: stored_quant,
            time_embed,
            visual_in,
            blocks,
            out_mod,
            out_proj,
            rope_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Save transformer config + current (dense or quantized, QKV-fused) weights into `transformer_dir`.
    pub fn save_to_dir(&self, transformer_dir: &Path) -> Result<()> {
        std::fs::create_dir_all(transformer_dir)?;
        let mut cfg = self.config.clone();
        cfg.pmetal_quantization = self.quantization.to_saved_config().or_else(|| {
            self.blocks
                .first()
                .and_then(|b| b.self_attention.to_qkv.quant.as_ref())
                .and_then(|q| {
                    let mode = match q.params.mode {
                        QuantizedMode::Affine => "affine",
                        QuantizedMode::Mxfp4 => "mxfp4",
                        QuantizedMode::Nvfp4 => "nvfp4",
                        _ => return None,
                    };
                    Some(SavedQuantConfig {
                        bits: q.params.bits,
                        group_size: q.params.group_size,
                        mode: mode.to_string(),
                        fused_qkv: true,
                    })
                })
        });
        cfg.baked_visual_modulation = Some(matches!(
            self.blocks.first().map(|b| &b.modulation),
            Some(BlockModulation::BakedTable(_))
        ));
        std::fs::write(
            transformer_dir.join("config.json"),
            serde_json::to_string_pretty(&cfg)?,
        )?;

        let mut out = Vec::new();
        match &self.time_embed {
            TimestepEmbedder::BakedTable(t) => {
                out.push(("time_embed_table".to_string(), t.clone()));
            }
            TimestepEmbedder::ContinuousMlp {
                in_layer,
                out_layer,
                ..
            } => {
                export_linear_tensors(&mut out, "time_embeddings.in_layer", in_layer);
                export_linear_tensors(&mut out, "time_embeddings.out_layer", out_layer);
            }
        }
        export_linear_tensors(&mut out, "visual_embeddings.in_layer", &self.visual_in);

        for (i, blk) in self.blocks.iter().enumerate() {
            let p = format!("visual_transformer_blocks.{i}");
            match &blk.modulation {
                BlockModulation::BakedTable(table) => {
                    out.push((format!("{p}.visual_modulation_table"), table.clone()));
                }
                BlockModulation::Mlp(lin) => {
                    export_linear_tensors(
                        &mut out,
                        &format!("{p}.visual_modulation.out_layer"),
                        lin,
                    );
                }
            }
            export_linear_tensors(
                &mut out,
                &format!("{p}.self_attention.to_qkv"),
                &blk.self_attention.to_qkv,
            );
            out.push((
                format!("{p}.self_attention.query_norm.weight"),
                blk.self_attention.query_norm_weight.clone(),
            ));
            out.push((
                format!("{p}.self_attention.key_norm.weight"),
                blk.self_attention.key_norm_weight.clone(),
            ));
            export_linear_tensors(
                &mut out,
                &format!("{p}.self_attention.out_layer"),
                &blk.self_attention.out_layer,
            );
            export_linear_tensors(
                &mut out,
                &format!("{p}.feed_forward.in_layer"),
                &blk.feed_forward.in_layer,
            );
            export_linear_tensors(
                &mut out,
                &format!("{p}.feed_forward.out_layer"),
                &blk.feed_forward.out_layer,
            );
            if let Some(bias) = &blk.xattn_bias_table {
                out.push((format!("{p}.xattn_bias_table"), bias.clone()));
            }
        }

        export_linear_tensors(&mut out, "out_layer.modulation.out_layer", &self.out_mod);
        export_linear_tensors(&mut out, "out_layer.out_layer", &self.out_proj);

        save_component_safetensors(transformer_dir, &out)
    }

    /// Return the transformer configuration.
    pub fn config(&self) -> &KandinskySrTransformerConfig {
        &self.config
    }

    /// Return the compute dtype used by the transformer trunk.
    pub fn dtype(&self) -> Dtype {
        self.compute_dtype
    }

    /// Return active quantization mode.
    pub fn quantization(&self) -> QuantizationMode {
        self.quantization
    }

    /// Resolve a `timestep` in `(0, 1)` to its baked table index when baked timesteps exist.
    pub fn timestep_index(&self, timestep: f32) -> Result<usize> {
        resolve_baked_index(timestep, &self.config.baked_timesteps)
    }

    /// Validate whether `timestep` can be evaluated by this transformer.
    pub fn validate_timestep(&self, timestep: f32) -> Result<()> {
        if !(0.0 < timestep && timestep < 1.0) {
            return Err(ImageError::InvalidInput(format!(
                "timestep must lie in (0, 1), got {timestep}"
            )));
        }
        if matches!(self.time_embed, TimestepEmbedder::BakedTable(_))
            || !self.config.baked_timesteps.is_empty()
        {
            self.timestep_index(timestep)?;
        }
        Ok(())
    }

    fn get_or_compute_rope(
        &self,
        t_p: usize,
        h_p: usize,
        w_p: usize,
        scale_factor: [f32; 3],
    ) -> RopeCosSin {
        let key: RopeCacheKey = (t_p, h_p, w_p, scale_factor.map(f32::to_bits));
        let mut cache = self.rope_cache.lock().expect("rope cache poisoned");
        cache
            .entry(key)
            .or_insert_with(|| compute_rope_3d(self.config.axes_dims, t_p, h_p, w_p, scale_factor))
            .clone()
    }

    /// Run a forward pass on `hidden_states` shaped `[B, T, H, W, C_in]` (currently `B = 1`).
    pub fn forward(
        &self,
        hidden_states: &Array,
        timestep: f32,
        scale_factor: [f32; 3],
    ) -> Result<Array> {
        let shape = hidden_states.shape();
        if shape.len() != 5 {
            return Err(ImageError::InvalidInput(format!(
                "transformer expected 5D [B, T, H, W, C] input, got {:?}",
                shape
            )));
        }
        let batch = shape[0];
        if batch != 1 {
            return Err(ImageError::InvalidInput(format!(
                "KandinskyImageSrTransformer requires batch size 1 per call, got {batch}"
            )));
        }
        let dur = shape[1] as usize;
        let height = shape[2] as usize;
        let width = shape[3] as usize;
        let channels = shape[4] as usize;

        if channels != self.config.visual_embed_dim() {
            return Err(ImageError::InvalidInput(format!(
                "transformer expected {} visual channels, got {channels}",
                self.config.visual_embed_dim()
            )));
        }
        if let Some(baked_lat) = self.config.baked_latent_size {
            if height != baked_lat || width != baked_lat {
                return Err(ImageError::InvalidInput(format!(
                    "transformer expects {baked_lat}x{baked_lat} latents, got {height}x{width}"
                )));
            }
        }
        let [pt, ph, pw] = self.config.patch_size;
        if dur % pt != 0 || height % ph != 0 || width % pw != 0 {
            return Err(ImageError::InvalidInput(format!(
                "input spatial dims ({dur}, {height}, {width}) must be divisible by patch_size {:?}",
                self.config.patch_size
            )));
        }

        let t_idx = if self.config.baked_timesteps.is_empty() {
            None
        } else {
            Some(self.timestep_index(timestep)?)
        };
        let time_embed_f32 = self
            .time_embed
            .embed(timestep, &self.config.baked_timesteps)?;

        let t_p = dur / pt;
        let h_p = height / ph;
        let w_p = width / pw;
        let patch_flat = (pt * ph * pw * channels) as i32;
        let num_tokens = (t_p * h_p * w_p) as i32;

        // Patchify [B, T/pt, pt, H/ph, ph, W/pw, pw, C] -> [B, T/pt, H/ph, W/pw, pt*ph*pw*C]
        let x = cast_if_needed(hidden_states.clone(), self.compute_dtype);
        let patched = x
            .reshape(&[
                batch,
                t_p as i32,
                pt as i32,
                h_p as i32,
                ph as i32,
                w_p as i32,
                pw as i32,
                channels as i32,
            ])
            .transpose_axes(&[0, 1, 3, 5, 2, 4, 6, 7])
            .reshape(&[batch, num_tokens, patch_flat]);

        // Keep residual stream in F32 across all 50 blocks to avoid 100 full-tensor casts.
        let mut visual_embed_f32 = self
            .visual_in
            .forward(&patched)
            .as_dtype(Dtype::Float32.as_i32());
        let rope = self.get_or_compute_rope(t_p, h_p, w_p, scale_factor);

        for block in &self.blocks {
            visual_embed_f32 = block.forward(
                &visual_embed_f32,
                &time_embed_f32,
                &rope,
                t_idx,
                self.compute_dtype,
            )?;
        }

        // Out layer modulation & projection
        let out_mod = self
            .out_mod
            .forward(&nn::silu(&time_embed_f32))
            .expand_dims(1);
        let parts = ops::split(&out_mod, 2, -1);
        let out_in = visual_embed_f32.fused_adaln_modulate(
            &parts[0],
            &parts[1],
            DIT_LAYER_NORM_EPS,
            self.compute_dtype,
        );

        let projected = self.out_proj.forward(&out_in);

        // Kandinsky5OutLayer unpatchify puts out_visual_dim BEFORE (pt, ph, pw).
        let unpatched = projected
            .reshape(&[
                batch,
                t_p as i32,
                h_p as i32,
                w_p as i32,
                self.config.out_visual_dim as i32,
                pt as i32,
                ph as i32,
                pw as i32,
            ])
            .transpose_axes(&[0, 1, 5, 2, 6, 3, 7, 4])
            .reshape(&[
                batch,
                dur as i32,
                height as i32,
                width as i32,
                self.config.out_visual_dim as i32,
            ]);

        Ok(unpatched)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn tiny_config(baked_visual_modulation: Option<bool>) -> KandinskySrTransformerConfig {
        KandinskySrTransformerConfig {
            in_visual_dim: 2,
            out_visual_dim: 2,
            time_dim: 8,
            patch_size: [1, 2, 2],
            model_dim: 64,
            ff_dim: 128,
            num_visual_blocks: 2,
            axes_dims: [4, 6, 6],
            visual_cond: false,
            attention_type: "regular".to_string(),
            baked_timesteps: vec![0.1, 0.2],
            baked_latent_size: Some(4),
            baked_visual_modulation,
            pmetal_quantization: None,
        }
    }

    pub(crate) fn synthetic_tiny_transformer_weights(
        cfg: &KandinskySrTransformerConfig,
        include_baked_table: bool,
    ) -> HashMap<String, Array> {
        let mut map = HashMap::new();
        let num_t = cfg.baked_timesteps.len() as i32;
        let td = cfg.time_dim as i32;
        let md = cfg.model_dim as i32;
        let ff = cfg.ff_dim as i32;
        let hd = cfg.head_dim() as i32;
        let patch_prod: i32 = cfg.patch_size.iter().product::<usize>() as i32;
        let in_dim = patch_prod * cfg.visual_embed_dim() as i32;
        let out_dim = patch_prod * cfg.out_visual_dim as i32;

        let pattern = |key: &str, shape: &[i32], scale: f32| -> Array {
            let len: usize = shape.iter().map(|&d| d as usize).product();
            let seed = key
                .bytes()
                .fold(19usize, |a, b| a.wrapping_mul(31).wrapping_add(b as usize));
            let data: Vec<f32> = (0..len)
                .map(|i| {
                    let n = i.wrapping_mul(11).wrapping_add(seed) % 23;
                    (n as f32 - 11.0) * scale
                })
                .collect();
            Array::from_f32_slice(&data, shape)
        };

        if num_t > 0 {
            map.insert(
                "time_embed_table".to_string(),
                pattern("time_embed_table", &[num_t, td], 0.01),
            );
        } else {
            map.insert(
                "time_embeddings.in_layer.weight".to_string(),
                pattern("time_embeddings.in_layer.weight", &[td, 16], 0.015),
            );
            map.insert(
                "time_embeddings.in_layer.bias".to_string(),
                pattern("time_embeddings.in_layer.bias", &[td], 0.01),
            );
            map.insert(
                "time_embeddings.out_layer.weight".to_string(),
                pattern("time_embeddings.out_layer.weight", &[td, td], 0.015),
            );
            map.insert(
                "time_embeddings.out_layer.bias".to_string(),
                pattern("time_embeddings.out_layer.bias", &[td], 0.01),
            );
        }
        map.insert(
            "visual_embeddings.in_layer.weight".to_string(),
            pattern("visual_embeddings.in_layer.weight", &[md, in_dim], 0.02),
        );
        map.insert(
            "visual_embeddings.in_layer.bias".to_string(),
            pattern("visual_embeddings.in_layer.bias", &[md], 0.01),
        );

        for i in 0..cfg.num_visual_blocks {
            let p = format!("visual_transformer_blocks.{i}");
            if include_baked_table {
                map.insert(
                    format!("{p}.visual_modulation_table"),
                    pattern(
                        &format!("{p}.visual_modulation_table"),
                        &[num_t, 6 * md],
                        0.01,
                    ),
                );
            } else {
                map.insert(
                    format!("{p}.visual_modulation.out_layer.weight"),
                    pattern(
                        &format!("{p}.visual_modulation.out_layer.weight"),
                        &[9 * md, td],
                        0.015,
                    ),
                );
                map.insert(
                    format!("{p}.visual_modulation.out_layer.bias"),
                    pattern(
                        &format!("{p}.visual_modulation.out_layer.bias"),
                        &[9 * md],
                        0.01,
                    ),
                );
            }
            for proj in ["to_query", "to_key", "to_value", "out_layer"] {
                let wk = format!("{p}.self_attention.{proj}.weight");
                let bk = format!("{p}.self_attention.{proj}.bias");
                map.insert(wk.clone(), pattern(&wk, &[md, md], 0.015));
                map.insert(bk.clone(), pattern(&bk, &[md], 0.01));
            }
            map.insert(
                format!("{p}.self_attention.query_norm.weight"),
                Array::ones_f32(&[hd]),
            );
            map.insert(
                format!("{p}.self_attention.key_norm.weight"),
                Array::ones_f32(&[hd]),
            );
            let fk_in = format!("{p}.feed_forward.in_layer.weight");
            let fk_out = format!("{p}.feed_forward.out_layer.weight");
            map.insert(fk_in.clone(), pattern(&fk_in, &[ff, md], 0.015));
            map.insert(fk_out.clone(), pattern(&fk_out, &[md, ff], 0.015));
            if num_t > 0 {
                let xk = format!("{p}.xattn_bias_table");
                map.insert(xk.clone(), pattern(&xk, &[num_t, md], 0.01));
            }
        }

        map.insert(
            "out_layer.modulation.out_layer.weight".to_string(),
            pattern(
                "out_layer.modulation.out_layer.weight",
                &[2 * md, td],
                0.015,
            ),
        );
        map.insert(
            "out_layer.modulation.out_layer.bias".to_string(),
            pattern("out_layer.modulation.out_layer.bias", &[2 * md], 0.01),
        );
        map.insert(
            "out_layer.out_layer.weight".to_string(),
            pattern("out_layer.out_layer.weight", &[out_dim, md], 0.02),
        );
        map.insert(
            "out_layer.out_layer.bias".to_string(),
            pattern("out_layer.out_layer.bias", &[out_dim], 0.01),
        );
        map
    }

    #[test]
    fn forward_baked_and_unbaked_and_all_quant_modes() {
        let x_data: Vec<f32> = (0..(4 * 4 * 2))
            .map(|i| (((i % 11) as f32) - 5.0) * 0.05)
            .collect();
        let x = Array::from_f32_slice(&x_data, &[1, 1, 4, 4, 2]);
        for (baked_cfg, has_table) in [(Some(true), true), (None, true), (Some(false), false)] {
            let mut baseline: Option<Vec<f32>> = None;
            for quant in [
                QuantizationMode::None,
                QuantizationMode::Q8,
                QuantizationMode::Q4,
                QuantizationMode::Mxfp4,
                QuantizationMode::Nvfp4,
            ] {
                let cfg = tiny_config(baked_cfg);
                let weights = synthetic_tiny_transformer_weights(&cfg, has_table);
                let dit =
                    KandinskyImageSrTransformer::from_weights(cfg, weights, Dtype::Bfloat16, quant)
                        .unwrap();

                let out = dit.forward(&x, 0.2, [1.0, 1.0, 1.0]).unwrap();
                let f32_out = out.as_dtype(Dtype::Float32.as_i32());
                f32_out.eval();
                assert_eq!(f32_out.shape(), &[1, 1, 4, 4, 2]);
                let vals = f32_out.as_slice::<f32>().to_vec();
                assert!(vals.iter().all(|v| v.is_finite()));
                assert!(
                    vals.iter().any(|v| v.abs() > 1e-4),
                    "expected non-zero Kandinsky output for {quant:?}"
                );
                if let Some(ref base) = baseline {
                    let max_err = base
                        .iter()
                        .zip(&vals)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let tol = match quant {
                        QuantizationMode::Q8 => 0.15,
                        QuantizationMode::Q4 | QuantizationMode::Nvfp4 => 0.9,
                        QuantizationMode::Mxfp4 => 1.5,
                        QuantizationMode::None => 1e-5,
                    };
                    assert!(
                        max_err < tol,
                        "quantized {quant:?} diverged from unquantized baseline: {max_err} (limit {tol})"
                    );
                } else {
                    baseline = Some(vals);
                }
            }
        }
    }

    #[test]
    fn save_quantized_and_continuous_timestep_roundtrip() {
        let cfg = tiny_config(Some(true));
        let mut weights = synthetic_tiny_transformer_weights(&cfg, true);
        weights.insert(
            "visual_transformer_blocks.0.feed_forward.in_layer.weight".to_string(),
            Array::from_f32_slice(
                &(0..(128 * 64))
                    .map(|i| ((i % 17) as f32 - 8.0) * 0.02)
                    .collect::<Vec<_>>(),
                &[128, 64],
            ),
        );
        let dit = KandinskyImageSrTransformer::from_weights(
            cfg,
            weights,
            Dtype::Bfloat16,
            QuantizationMode::Q8,
        )
        .unwrap();
        let x = Array::from_f32_slice(&[0.15f32; 4 * 4 * 2], &[1, 1, 4, 4, 2]);
        let y1 = dit.forward(&x, 0.2, [1.0, 1.0, 1.0]).unwrap();
        y1.eval();

        let tmp = tempfile::tempdir().unwrap();
        dit.save_to_dir(tmp.path()).unwrap();
        let reloaded = KandinskyImageSrTransformer::from_dir(
            tmp.path(),
            Dtype::Bfloat16,
            QuantizationMode::None,
        )
        .unwrap();
        assert_eq!(reloaded.quantization(), QuantizationMode::Q8);
        let y2 = reloaded.forward(&x, 0.2, [1.0, 1.0, 1.0]).unwrap();
        y2.eval();
        let s1 = y1.as_dtype(Dtype::Float32.as_i32());
        let s2 = y2.as_dtype(Dtype::Float32.as_i32());
        s1.eval();
        s2.eval();
        assert_eq!(s1.as_slice::<f32>(), s2.as_slice::<f32>());

        // Continuous unbaked timestep check
        let mut cont_cfg = tiny_config(Some(false));
        cont_cfg.baked_timesteps.clear();
        let cont_weights = synthetic_tiny_transformer_weights(&cont_cfg, false);
        let cont_dit = KandinskyImageSrTransformer::from_weights(
            cont_cfg,
            cont_weights,
            Dtype::Float32,
            QuantizationMode::None,
        )
        .unwrap();
        let yc = cont_dit.forward(&x, 0.37, [1.0, 1.0, 1.0]).unwrap();
        yc.eval();
        assert_eq!(yc.shape(), &[1, 1, 4, 4, 2]);
    }

    #[test]
    fn rejects_unavailable_timestep_and_bad_latent_size() {
        let cfg = tiny_config(Some(true));
        let weights = synthetic_tiny_transformer_weights(&cfg, true);
        let dit = KandinskyImageSrTransformer::from_weights(
            cfg,
            weights,
            Dtype::Float32,
            QuantizationMode::None,
        )
        .unwrap();

        let x = Array::zeros_f32(&[1, 1, 4, 4, 2]);
        let err = dit.forward(&x, 0.15, [1.0, 1.0, 1.0]).unwrap_err();
        assert!(matches!(err, ImageError::InvalidInput(_)));

        let bad_x = Array::zeros_f32(&[1, 1, 6, 6, 2]);
        let err = dit.forward(&bad_x, 0.1, [1.0, 1.0, 1.0]).unwrap_err();
        assert!(matches!(err, ImageError::InvalidInput(_)));
    }

    #[test]
    fn unpatchify_preserves_patch_grid_mapping() {
        // Verify patchify + identity out_proj preserves channel-first unpatchify order.
        let cfg = KandinskySrTransformerConfig {
            in_visual_dim: 2,
            out_visual_dim: 2,
            time_dim: 4,
            patch_size: [1, 2, 2],
            model_dim: 8,
            ff_dim: 16,
            num_visual_blocks: 0,
            axes_dims: [2, 2, 4],
            visual_cond: false,
            attention_type: "regular".to_string(),
            baked_timesteps: vec![0.1],
            baked_latent_size: Some(2),
            baked_visual_modulation: Some(true),
            pmetal_quantization: None,
        };
        let mut weights = synthetic_tiny_transformer_weights(&cfg, true);
        weights.insert(
            "out_layer.out_layer.weight".to_string(),
            Array::zeros_f32(&[8, 8]),
        );
        weights.insert(
            "out_layer.out_layer.bias".to_string(),
            Array::from_f32_slice(&[0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0], &[8]),
        );
        let dit = KandinskyImageSrTransformer::from_weights(
            cfg,
            weights,
            Dtype::Float32,
            QuantizationMode::None,
        )
        .unwrap();
        let x = Array::zeros_f32(&[1, 1, 2, 2, 2]);
        let out = dit.forward(&x, 0.1, [1.0, 1.0, 1.0]).unwrap();
        out.eval();
        let got = out.as_slice::<f32>();
        assert_eq!(got, &[0.0, 10.0, 1.0, 11.0, 2.0, 12.0, 3.0, 13.0]);
    }
}
