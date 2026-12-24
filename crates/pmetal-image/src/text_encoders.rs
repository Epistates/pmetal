//! Shared CLIP-L and T5/UMT5 text encoders for diffusion pipelines (FLUX.1, LTX-Video, Wan2.x).
//!
//! Provides:
//! - [`ClipTextModel`]: OpenAI / HuggingFace `CLIPTextModel` (`text_encoder/`) producing last hidden
//!   states and EOS-pooled embeddings (`[B, 768]` for FLUX.1).
//! - [`T5EncoderModel`]: Bidirectional relative-position-bias `T5EncoderModel` & `UMT5EncoderModel`
//!   (`text_encoder_2/` for FLUX.1, `text_encoder/` for LTX-Video & Wan2.x), supporting both shared
//!   layer-0 bias (T5 v1.1) and per-layer bias (UMT5) plus gated (`wi_0`/`wi_1`) and ungated (`wi`)
//!   FFNs with optional on-load quantization.

use std::collections::HashMap;
use std::path::Path;

use pmetal_runtime::compat::nn::Linear;
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_runtime::inline_array::clear_cache;
use serde::{Deserialize, Serialize};
use tokenizers::{EncodeOptions, Encoding, PaddingParams, Tokenizer, TruncationParams};

use crate::error::{ImageError, Result};
use crate::kandinsky_dit::QuantizationMode;
use crate::weights::{
    cast_if_needed, ensure_all_consumed, expect_shape, load_component_tensors,
    load_linear_maybe_quantized, maybe_quantize_linear, take_opt_tensor, take_tensor,
};

fn load_tokenizer(path: Option<&Path>) -> Result<Option<Tokenizer>> {
    path.map(|path| {
        tokenizers::from_file(path)
            .map_err(|e| ImageError::Tokenizer(format!("failed to load {}: {e}", path.display())))
    })
    .transpose()
}

/// Override tokenizer.json's defaults for this call only. The tokenizer
/// reserves room for post-processor tokens before truncating (CLIP BOS/EOS,
/// T5 EOS), then pads on the right. Raw from_tensors callers may instead
/// choose to inherit the tokenizer's own options.
fn prompt_encoding(
    tokenizer: &Tokenizer,
    prompt: impl Into<tokenizers::Inputs>,
    length: Option<usize>,
    pad_id: u32,
    pad_token: &str,
) -> Result<Encoding> {
    let mut options = EncodeOptions::default();
    if let Some(n) = length {
        if !(1..=i32::MAX as usize).contains(&n) {
            return Err(ImageError::Tokenizer(format!("invalid prompt length {n}")));
        }
        options = options
            .with_truncation(TruncationParams::new(n))
            .with_padding(
                PaddingParams::fixed(n)
                    .with_pad_id(pad_id)
                    .with_pad_token(pad_token),
            );
    }
    let encoding = tokenizer
        .encode(prompt, &options)
        .wait()
        .map_err(|e| ImageError::Tokenizer(e.to_string()))?
        .pop()
        .ok_or_else(|| ImageError::Tokenizer("missing prompt encoding".into()))?;
    if let Some(n) = length
        && encoding.len() != n
    {
        return Err(ImageError::Tokenizer(format!(
            "prompt requires {} tokens after post-processing, expected {n}",
            encoding.len()
        )));
    }
    Ok(encoding)
}

/// Tokenizers 1.0 elides the mask when every token is valid. Never derive
/// this mask by comparing token IDs: a padding ID may also be a real EOS.
fn prompt_mask(encoding: &Encoding) -> Vec<i32> {
    match encoding.attention_mask() {
        Some(mask) => mask.iter().copied().map(i32::from).collect(),
        None => vec![1; encoding.len()],
    }
}

fn default_clip_vocab_size() -> usize {
    49408
}
fn default_clip_hidden_size() -> usize {
    768
}
fn default_clip_intermediate_size() -> usize {
    3072
}
fn default_clip_layers() -> usize {
    12
}
fn default_clip_heads() -> usize {
    12
}
fn default_clip_max_pos() -> usize {
    77
}
fn default_clip_eps() -> f32 {
    1e-5
}
fn default_clip_act() -> String {
    "quick_gelu".to_string()
}
fn default_clip_eos() -> u32 {
    49407
}

/// Configuration for [`ClipTextModel`], matching HuggingFace `CLIPTextConfig`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipTextConfig {
    /// Vocabulary size (`49408`).
    #[serde(default = "default_clip_vocab_size")]
    pub vocab_size: usize,
    /// Hidden dimension (`768` for CLIP ViT-L/14).
    #[serde(default = "default_clip_hidden_size")]
    pub hidden_size: usize,
    /// MLP intermediate dimension (`3072`).
    #[serde(default = "default_clip_intermediate_size")]
    pub intermediate_size: usize,
    /// Number of transformer layers (`12`).
    #[serde(default = "default_clip_layers")]
    pub num_hidden_layers: usize,
    /// Number of attention heads (`12`).
    #[serde(default = "default_clip_heads")]
    pub num_attention_heads: usize,
    /// Maximum token sequence length (`77`).
    #[serde(default = "default_clip_max_pos")]
    pub max_position_embeddings: usize,
    /// LayerNorm epsilon (`1e-5`).
    #[serde(default = "default_clip_eps")]
    pub layer_norm_eps: f32,
    /// Activation function (`"quick_gelu"` or `"gelu"`).
    #[serde(default = "default_clip_act")]
    pub hidden_act: String,
    /// EOS token ID (`49407`).
    #[serde(default = "default_clip_eos")]
    pub eos_token_id: u32,
    /// Pad token ID (`49407` or `0`).
    #[serde(default = "default_clip_eos")]
    pub pad_token_id: u32,
}

impl Default for ClipTextConfig {
    fn default() -> Self {
        Self {
            vocab_size: default_clip_vocab_size(),
            hidden_size: default_clip_hidden_size(),
            intermediate_size: default_clip_intermediate_size(),
            num_hidden_layers: default_clip_layers(),
            num_attention_heads: default_clip_heads(),
            max_position_embeddings: default_clip_max_pos(),
            layer_norm_eps: default_clip_eps(),
            hidden_act: default_clip_act(),
            eos_token_id: default_clip_eos(),
            pad_token_id: default_clip_eos(),
        }
    }
}

fn layer_norm_affine(x: &Array, weight: &Array, bias: &Array, eps: f32) -> Array {
    let in_dtype = x.dtype();
    let x_f32 = cast_if_needed(x.clone(), Dtype::Float32);
    let mean = x_f32.mean_axis(-1, true);
    let diff = x_f32.subtract(&mean);
    let var = diff.square().mean_axis(-1, true);
    let inv_std = var.add(&Array::from_f32(eps)).sqrt();
    let norm = cast_if_needed(diff.divide(&inv_std), in_dtype);
    norm.multiply(weight).add(bias)
}

fn quick_gelu(x: &Array) -> Array {
    let x_f32 = cast_if_needed(x.clone(), Dtype::Float32);
    let scaled = x_f32.multiply(&Array::from_f32(1.702));
    let gate = ops::sigmoid(&scaled);
    cast_if_needed(x_f32.multiply(&gate), x.dtype())
}

fn clip_causal_mask(seq_len: i32, dtype: Dtype) -> Array {
    let mut mask = vec![0.0f32; (seq_len * seq_len) as usize];
    for q in 0..seq_len as usize {
        for k in (q + 1)..seq_len as usize {
            mask[q * seq_len as usize + k] = -1e9;
        }
    }
    let arr = Array::from_f32_slice(&mask, &[1, 1, seq_len, seq_len]);
    cast_if_needed(arr, dtype)
}

struct ClipEncoderLayer {
    ln1_w: Array,
    ln1_b: Array,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    ln2_w: Array,
    ln2_b: Array,
    fc1: Linear,
    fc2: Linear,
}

impl ClipEncoderLayer {
    fn load(
        tensors: &mut HashMap<String, Array>,
        layer_idx: usize,
        cfg: &ClipTextConfig,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let p = format!("text_model.encoder.layers.{layer_idx}");
        let d = cfg.hidden_size;

        let load_vec = |map: &mut HashMap<String, Array>, key: &str| -> Result<Array> {
            let t = take_tensor(map, key)?;
            expect_shape(&t, &[d as i32], key)?;
            let t = cast_if_needed(t, dtype);
            t.eval();
            Ok(t)
        };

        let ln1_w = load_vec(tensors, &format!("{p}.layer_norm1.weight"))?;
        let ln1_b = load_vec(tensors, &format!("{p}.layer_norm1.bias"))?;
        let mut q_proj = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.self_attn.q_proj"),
            d,
            d,
            true,
            dtype,
            None,
        )?;
        let mut k_proj = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.self_attn.k_proj"),
            d,
            d,
            true,
            dtype,
            None,
        )?;
        let mut v_proj = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.self_attn.v_proj"),
            d,
            d,
            true,
            dtype,
            None,
        )?;
        let mut out_proj = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.self_attn.out_proj"),
            d,
            d,
            true,
            dtype,
            None,
        )?;
        let ln2_w = load_vec(tensors, &format!("{p}.layer_norm2.weight"))?;
        let ln2_b = load_vec(tensors, &format!("{p}.layer_norm2.bias"))?;
        let mut fc1 = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.mlp.fc1"),
            cfg.intermediate_size,
            d,
            true,
            dtype,
            None,
        )?;
        let mut fc2 = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.mlp.fc2"),
            d,
            cfg.intermediate_size,
            true,
            dtype,
            None,
        )?;

        for lin in [
            &mut q_proj,
            &mut k_proj,
            &mut v_proj,
            &mut out_proj,
            &mut fc1,
            &mut fc2,
        ] {
            maybe_quantize_linear(lin, quant)?;
        }

        Ok(Self {
            ln1_w,
            ln1_b,
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            ln2_w,
            ln2_b,
            fc1,
            fc2,
        })
    }

    fn forward(&self, hidden: &Array, causal_mask: &Array, cfg: &ClipTextConfig) -> Array {
        let b = hidden.dim(0);
        let s = hidden.dim(1);
        let h = cfg.num_attention_heads as i32;
        let hd = (cfg.hidden_size / cfg.num_attention_heads) as i32;
        let scale = 1.0 / (hd as f32).sqrt();

        let n1 = layer_norm_affine(hidden, &self.ln1_w, &self.ln1_b, cfg.layer_norm_eps);
        let q = self
            .q_proj
            .forward(&n1)
            .reshape(&[b, s, h, hd])
            .transpose_axes(&[0, 2, 1, 3]);
        let k = self
            .k_proj
            .forward(&n1)
            .reshape(&[b, s, h, hd])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .v_proj
            .forward(&n1)
            .reshape(&[b, s, h, hd])
            .transpose_axes(&[0, 2, 1, 3]);
        let attn = q
            .sdpa_with_mask(&k, &v, scale, Some(causal_mask))
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, s, h * hd]);
        let x = hidden.add(&self.out_proj.forward(&attn));

        let n2 = layer_norm_affine(&x, &self.ln2_w, &self.ln2_b, cfg.layer_norm_eps);
        let f1 = self.fc1.forward(&n2);
        let act = if cfg.hidden_act == "gelu" {
            pmetal_runtime::compat::nn::gelu(&f1)
        } else {
            quick_gelu(&f1)
        };
        x.add(&self.fc2.forward(&act))
    }
}

/// Loaded HuggingFace `CLIPTextModel` + optional tokenizer (`text_encoder/` + `tokenizer/`).
pub struct ClipTextModel {
    config: ClipTextConfig,
    tokenizer: Option<Tokenizer>,
    prompt_length: Option<usize>,
    token_embedding: Array,
    position_embedding: Array,
    layers: Vec<ClipEncoderLayer>,
    final_ln_w: Array,
    final_ln_b: Array,
}

impl std::fmt::Debug for ClipTextModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClipTextModel")
            .field("layers", &self.layers.len())
            .field("hidden_size", &self.config.hidden_size)
            .field("has_tokenizer", &self.tokenizer.is_some())
            .finish()
    }
}

impl ClipTextModel {
    /// Load CLIP text encoder weights from `text_encoder_dir` and optional `tokenizer.json`.
    pub fn from_dir(
        text_encoder_dir: &Path,
        tokenizer_json: Option<&Path>,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let cfg: ClipTextConfig = serde_json::from_str(&std::fs::read_to_string(
            text_encoder_dir.join("config.json"),
        )?)?;
        let dtype = Dtype::Bfloat16;
        let mut tensors = load_component_tensors(text_encoder_dir, dtype)?;
        let tokenizer = load_tokenizer(tokenizer_json)?;
        let prompt_length = cfg.max_position_embeddings;
        let mut model = Self::from_tensors(cfg, &mut tensors, tokenizer, dtype, quant)?;
        model.prompt_length = Some(prompt_length);
        Ok(model)
    }

    /// Construct from pre-loaded weight tensors.
    pub fn from_tensors(
        cfg: ClipTextConfig,
        tensors: &mut HashMap<String, Array>,
        tokenizer: Option<Tokenizer>,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let d = cfg.hidden_size as i32;
        let tok_key = "text_model.embeddings.token_embedding.weight";
        let token_embedding = take_tensor(tensors, tok_key)?;
        expect_shape(&token_embedding, &[cfg.vocab_size as i32, d], tok_key)?;
        let token_embedding = cast_if_needed(token_embedding, dtype);
        token_embedding.eval();

        let pos_key = "text_model.embeddings.position_embedding.weight";
        let position_embedding = take_tensor(tensors, pos_key)?;
        expect_shape(
            &position_embedding,
            &[cfg.max_position_embeddings as i32, d],
            pos_key,
        )?;
        let position_embedding = cast_if_needed(position_embedding, dtype);
        position_embedding.eval();

        // Optional unused buffer stored in older PyTorch CLIP checkpoints.
        tensors.remove("text_model.embeddings.position_ids");

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ClipEncoderLayer::load(tensors, i, &cfg, dtype, quant)?);
            if quant != QuantizationMode::None {
                clear_cache();
            }
        }

        let final_ln_w = take_tensor(tensors, "text_model.final_layer_norm.weight")?;
        expect_shape(&final_ln_w, &[d], "text_model.final_layer_norm.weight")?;
        let final_ln_w = cast_if_needed(final_ln_w, dtype);
        final_ln_w.eval();

        let final_ln_b = take_tensor(tensors, "text_model.final_layer_norm.bias")?;
        expect_shape(&final_ln_b, &[d], "text_model.final_layer_norm.bias")?;
        let final_ln_b = cast_if_needed(final_ln_b, dtype);
        final_ln_b.eval();

        ensure_all_consumed(tensors, "ClipTextModel")?;
        Ok(Self {
            config: cfg,
            tokenizer,
            prompt_length: None,
            token_embedding,
            position_embedding,
            layers,
            final_ln_w,
            final_ln_b,
        })
    }

    /// Encode tokenized `input_ids` (`[B, S]`) -> `(last_hidden_state [B, S, D], pooled [B, D])`.
    pub fn forward_ids(&self, input_ids: &Array) -> Result<(Array, Array)> {
        let b = input_ids.dim(0);
        let s = input_ids.dim(1);
        if (s as usize) > self.config.max_position_embeddings {
            return Err(ImageError::InvalidInput(format!(
                "CLIP input length {s} exceeds max_position_embeddings {}",
                self.config.max_position_embeddings
            )));
        }
        let pos_ids = Array::from_slice(&(0..s).collect::<Vec<_>>(), &[1, s]);
        let tok_emb = self.token_embedding.take_axis(input_ids, 0);
        let pos_emb = self.position_embedding.take_axis(&pos_ids, 0);
        let mut hidden = tok_emb.add(&pos_emb);
        let causal_mask = clip_causal_mask(s, hidden.dtype());

        for layer in &self.layers {
            hidden = layer.forward(&hidden, &causal_mask, &self.config);
        }
        let last_hidden = layer_norm_affine(
            &hidden,
            &self.final_ln_w,
            &self.final_ln_b,
            self.config.layer_norm_eps,
        );

        let ids_f32 = input_ids.as_dtype(Dtype::Int32.as_i32());
        ids_f32.eval();
        let ids_slice = ids_f32.as_slice::<i32>();
        let eos_id = self.config.eos_token_id as i32;
        let mut eos_indices = Vec::with_capacity(b as usize);
        for batch_idx in 0..(b as usize) {
            let row = &ids_slice[batch_idx * (s as usize)..(batch_idx + 1) * (s as usize)];
            let pos = row
                .iter()
                .position(|&t| t == eos_id)
                .unwrap_or_else(|| row.len().saturating_sub(1));
            eos_indices.push((batch_idx as i32) * s + (pos as i32));
        }
        let flat = last_hidden.reshape(&[b * s, self.config.hidden_size as i32]);
        let gather_idx = Array::from_slice(&eos_indices, &[b]);
        let pooled = flat.take_axis(&gather_idx, 0);
        Ok((last_hidden, pooled))
    }

    /// Tokenize and encode `prompt`, returning `(last_hidden_state [1, S, D], pooled [1, D])`.
    pub fn encode_prompt(&self, prompt: &str) -> Result<(Array, Array)> {
        let tok = self.tokenizer.as_ref().ok_or_else(|| {
            ImageError::Tokenizer("ClipTextModel loaded without tokenizer.json".to_string())
        })?;
        let encoding = prompt_encoding(
            tok,
            prompt,
            self.prompt_length,
            self.config.pad_token_id,
            "<|endoftext|>",
        )?;
        let ids: Vec<i32> = encoding.ids().iter().map(|&id| id as i32).collect();
        let len = ids.len() as i32;
        let ids_arr = Array::from_slice(&ids, &[1, len]);
        self.forward_ids(&ids_arr)
    }
}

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
    32128
}
fn default_rel_buckets_t5() -> usize {
    32
}
fn default_rel_max_dist_t5() -> usize {
    128
}
fn default_t5_eps() -> f32 {
    1e-6
}
fn default_dense_act_t5() -> String {
    "gelu_new".to_string()
}
fn default_t5_eos() -> u32 {
    1
}
fn default_true() -> bool {
    true
}

/// Configuration for [`T5EncoderModel`], supporting both `T5Config` (FLUX/LTX) and `UMT5Config` (Wan2.x).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct T5Config {
    /// HF `model_type` (`"t5"` or `"umt5"`).
    #[serde(default)]
    pub model_type: Option<String>,
    /// Vocabulary size (`32128` for T5-XXL, `256384` for UMT5).
    #[serde(default = "default_vocab_size_t5")]
    pub vocab_size: usize,
    /// Model hidden width (`4096`).
    #[serde(default = "default_d_model_t5")]
    pub d_model: usize,
    /// Per-head key/value dimension (`64`).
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
    #[serde(default = "default_t5_eps")]
    pub layer_norm_epsilon: f32,
    /// Dense FFN activation (`"gelu_new"`, `"gelu_pytorch_tanh"`, `"relu"`).
    #[serde(default = "default_dense_act_t5")]
    pub dense_act_fn: String,
    /// Transformers `feed_forward_proj` string (e.g. `"gated-gelu"` in T5 v1.1).
    #[serde(default)]
    pub feed_forward_proj: Option<String>,
    /// Whether `DenseReluDense` is gated (`wi_0` + `wi_1`).
    #[serde(default = "default_true")]
    pub is_gated_act: bool,
    /// Padding token ID (`0`).
    #[serde(default)]
    pub pad_token_id: u32,
    /// End-of-sequence token ID (`1`).
    #[serde(default = "default_t5_eos")]
    pub eos_token_id: u32,
}

impl T5Config {
    /// Whether every layer has its own relative-attention bias table (`true` for UMT5, `false` for T5).
    pub fn per_layer_rel_bias(&self) -> bool {
        self.model_type.as_deref() == Some("umt5")
    }

    /// Whether the FFN uses a gated (`wi_0`, `wi_1`) MLP block.
    pub fn uses_gated_act(&self) -> bool {
        self.is_gated_act
            || self
                .feed_forward_proj
                .as_deref()
                .is_some_and(|p| p.starts_with("gated-"))
    }
}

fn t5_rms_norm(x: &Array, weight: &Array, eps: f32) -> Array {
    let in_dtype = x.dtype();
    let x_f32 = cast_if_needed(x.clone(), Dtype::Float32);
    let sq_mean = x_f32.square().mean_axis(-1, true);
    let inv_rms = sq_mean.add(&Array::from_f32(eps)).sqrt();
    let norm = cast_if_needed(x_f32.divide(&inv_rms), in_dtype);
    norm.multiply(weight)
}

/// Clean repeated/irregular whitespace like `diffusers` T5/UMT5 prompt preprocessing.
pub fn clean_t5_prompt(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Compute Mesh-TensorFlow T5/UMT5 bidirectional relative position buckets `[q_len * k_len]`.
pub fn compute_t5_relative_position_buckets(
    q_len: usize,
    k_len: usize,
    num_buckets: usize,
    max_distance: usize,
) -> Vec<i32> {
    let half_buckets = (num_buckets / 2) as i32;
    let max_exact = half_buckets / 2;
    let log_denom = ((max_distance as f64) / (max_exact.max(1) as f64)).ln();
    let mut out = Vec::with_capacity(q_len * k_len);

    for q in 0..q_len {
        for k in 0..k_len {
            let rel = (k as i32) - (q as i32);
            let mut bucket = if rel > 0 { half_buckets } else { 0 };
            let abs_rel = rel.abs();
            let pos_bucket = if abs_rel < max_exact {
                abs_rel
            } else {
                let ratio = ((abs_rel as f64) / (max_exact as f64)).ln() / log_denom;
                let bin = max_exact + (ratio * ((half_buckets - max_exact) as f64)) as i32;
                bin.min(half_buckets - 1)
            };
            bucket += pos_bucket;
            out.push(bucket);
        }
    }
    out
}

enum T5Mlp {
    Gated {
        wi_0: Box<Linear>,
        wi_1: Box<Linear>,
        wo: Box<Linear>,
    },
    Plain {
        wi: Box<Linear>,
        wo: Box<Linear>,
    },
}

struct T5Block {
    attn_norm: Array,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    rel_bias_weight: Option<Array>,
    ffn_norm: Array,
    mlp: T5Mlp,
}

impl T5Block {
    fn load(
        tensors: &mut HashMap<String, Array>,
        layer_idx: usize,
        cfg: &T5Config,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let p = format!("encoder.block.{layer_idx}");
        let inner = cfg.num_heads * cfg.d_kv;
        let d_model = cfg.d_model;

        let attn_norm_key = format!("{p}.layer.0.layer_norm.weight");
        let attn_norm = take_tensor(tensors, &attn_norm_key)?;
        expect_shape(&attn_norm, &[d_model as i32], &attn_norm_key)?;
        let attn_norm = cast_if_needed(attn_norm, dtype);
        attn_norm.eval();

        let mut q = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.layer.0.SelfAttention.q"),
            inner,
            d_model,
            false,
            dtype,
            None,
        )?;
        let mut k = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.layer.0.SelfAttention.k"),
            inner,
            d_model,
            false,
            dtype,
            None,
        )?;
        let mut v = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.layer.0.SelfAttention.v"),
            inner,
            d_model,
            false,
            dtype,
            None,
        )?;
        let mut o = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.layer.0.SelfAttention.o"),
            d_model,
            inner,
            false,
            dtype,
            None,
        )?;
        maybe_quantize_linear(&mut q, quant)?;
        maybe_quantize_linear(&mut k, quant)?;
        maybe_quantize_linear(&mut v, quant)?;
        maybe_quantize_linear(&mut o, quant)?;

        let rel_key = format!("{p}.layer.0.SelfAttention.relative_attention_bias.weight");
        let rel_bias_weight = if cfg.per_layer_rel_bias() || layer_idx == 0 {
            let w = take_tensor(tensors, &rel_key)?;
            expect_shape(
                &w,
                &[
                    cfg.relative_attention_num_buckets as i32,
                    cfg.num_heads as i32,
                ],
                &rel_key,
            )?;
            let w = cast_if_needed(w, Dtype::Float32);
            w.eval();
            Some(w)
        } else {
            take_opt_tensor(tensors, &rel_key);
            None
        };

        let ffn_norm_key = format!("{p}.layer.1.layer_norm.weight");
        let ffn_norm = take_tensor(tensors, &ffn_norm_key)?;
        expect_shape(&ffn_norm, &[d_model as i32], &ffn_norm_key)?;
        let ffn_norm = cast_if_needed(ffn_norm, dtype);
        ffn_norm.eval();

        let mlp = if cfg.uses_gated_act() {
            let mut wi_0 = load_linear_maybe_quantized(
                tensors,
                &format!("{p}.layer.1.DenseReluDense.wi_0"),
                cfg.d_ff,
                d_model,
                false,
                dtype,
                None,
            )?;
            let mut wi_1 = load_linear_maybe_quantized(
                tensors,
                &format!("{p}.layer.1.DenseReluDense.wi_1"),
                cfg.d_ff,
                d_model,
                false,
                dtype,
                None,
            )?;
            let mut wo = load_linear_maybe_quantized(
                tensors,
                &format!("{p}.layer.1.DenseReluDense.wo"),
                d_model,
                cfg.d_ff,
                false,
                dtype,
                None,
            )?;
            maybe_quantize_linear(&mut wi_0, quant)?;
            maybe_quantize_linear(&mut wi_1, quant)?;
            maybe_quantize_linear(&mut wo, quant)?;
            T5Mlp::Gated {
                wi_0: Box::new(wi_0),
                wi_1: Box::new(wi_1),
                wo: Box::new(wo),
            }
        } else {
            let mut wi = load_linear_maybe_quantized(
                tensors,
                &format!("{p}.layer.1.DenseReluDense.wi"),
                cfg.d_ff,
                d_model,
                false,
                dtype,
                None,
            )?;
            let mut wo = load_linear_maybe_quantized(
                tensors,
                &format!("{p}.layer.1.DenseReluDense.wo"),
                d_model,
                cfg.d_ff,
                false,
                dtype,
                None,
            )?;
            maybe_quantize_linear(&mut wi, quant)?;
            maybe_quantize_linear(&mut wo, quant)?;
            T5Mlp::Plain {
                wi: Box::new(wi),
                wo: Box::new(wo),
            }
        };

        Ok(Self {
            attn_norm,
            q,
            k,
            v,
            o,
            rel_bias_weight,
            ffn_norm,
            mlp,
        })
    }

    fn forward(
        &self,
        hidden_states: &Array,
        buckets: &Array,
        shared_rel_bias: Option<&Array>,
        attn_mask: Option<&Array>,
        cfg: &T5Config,
    ) -> Result<(Array, Option<Array>)> {
        let b = hidden_states.dim(0);
        let s = hidden_states.dim(1);
        let h = cfg.num_heads as i32;
        let d_kv = cfg.d_kv as i32;

        let normed = t5_rms_norm(hidden_states, &self.attn_norm, cfg.layer_norm_epsilon);
        let q = self
            .q
            .forward(&normed)
            .reshape(&[b, s, h, d_kv])
            .transpose_axes(&[0, 2, 1, 3]);
        let k = self
            .k
            .forward(&normed)
            .reshape(&[b, s, h, d_kv])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .v
            .forward(&normed)
            .reshape(&[b, s, h, d_kv])
            .transpose_axes(&[0, 2, 1, 3]);

        let computed_rel_bias = self.rel_bias_weight.as_ref().map(|w| {
            w.take_axis(buckets, 0)
                .transpose_axes(&[2, 0, 1])
                .reshape(&[1, h, s, s])
        });
        let rel_bias = computed_rel_bias.as_ref().or(shared_rel_bias);

        let full_bias = match (rel_bias, attn_mask) {
            (Some(rb), Some(m)) => Some(cast_if_needed(rb.add(m), q.dtype())),
            (Some(rb), None) => Some(cast_if_needed(rb.clone(), q.dtype())),
            (None, Some(m)) => Some(cast_if_needed(m.clone(), q.dtype())),
            (None, None) => None,
        };

        // Note: both T5 and UMT5 attention omit 1/sqrt(d_kv) because rel_bias absorbs unscaled logits.
        let attn_out = q
            .sdpa_with_mask(&k, &v, 1.0, full_bias.as_ref())
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, s, h * d_kv]);
        let h_state = hidden_states.add(&self.o.forward(&attn_out));

        let ffn_in = t5_rms_norm(&h_state, &self.ffn_norm, cfg.layer_norm_epsilon);
        let ffn_out = match &self.mlp {
            T5Mlp::Gated { wi_0, wi_1, wo } => {
                let g_in = self.wi_act(&wi_0.forward(&ffn_in), cfg);
                let gate = cast_if_needed(g_in, ffn_in.dtype());
                wo.forward(&gate.multiply(&wi_1.forward(&ffn_in)))
            }
            T5Mlp::Plain { wi, wo } => {
                let act = self.wi_act(&wi.forward(&ffn_in), cfg);
                wo.forward(&cast_if_needed(act, ffn_in.dtype()))
            }
        };
        let next_shared = if cfg.per_layer_rel_bias() {
            None
        } else {
            computed_rel_bias
        };
        Ok((h_state.add(&ffn_out), next_shared))
    }

    fn wi_act(&self, x: &Array, cfg: &T5Config) -> Array {
        let act_name = cfg
            .feed_forward_proj
            .as_deref()
            .unwrap_or(&cfg.dense_act_fn);
        if act_name.contains("relu") {
            pmetal_runtime::compat::nn::relu(x)
        } else {
            pmetal_runtime::compat::nn::gelu_tanh_approximate(x)
        }
    }
}

/// Loaded HuggingFace `T5EncoderModel` or `UMT5EncoderModel` + optional `tokenizer.json`.
pub struct T5EncoderModel {
    config: T5Config,
    tokenizer: Option<Tokenizer>,
    prompt_length: Option<usize>,
    shared: Array,
    blocks: Vec<T5Block>,
    final_layer_norm: Array,
}

impl std::fmt::Debug for T5EncoderModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("T5EncoderModel")
            .field("layers", &self.blocks.len())
            .field("d_model", &self.config.d_model)
            .field("per_layer_rel_bias", &self.config.per_layer_rel_bias())
            .finish()
    }
}

impl T5EncoderModel {
    /// Load a T5/UMT5 encoder from `text_encoder_dir` and optional `tokenizer.json`.
    pub fn from_dir(
        text_encoder_dir: &Path,
        tokenizer_json: Option<&Path>,
        max_length: usize,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let cfg: T5Config = serde_json::from_str(&std::fs::read_to_string(
            text_encoder_dir.join("config.json"),
        )?)?;
        let dtype = Dtype::Bfloat16;
        let mut tensors = load_component_tensors(text_encoder_dir, dtype)?;
        let tokenizer = load_tokenizer(tokenizer_json)?;
        let prompt_length = max_length;
        let mut model = Self::from_tensors(cfg, &mut tensors, tokenizer, dtype, quant)?;
        model.prompt_length = Some(prompt_length);
        Ok(model)
    }

    /// Construct from pre-loaded weight tensors.
    pub fn from_tensors(
        cfg: T5Config,
        tensors: &mut HashMap<String, Array>,
        tokenizer: Option<Tokenizer>,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let shared = take_tensor(tensors, "shared.weight")
            .or_else(|_| take_tensor(tensors, "encoder.embed_tokens.weight"))?;
        expect_shape(
            &shared,
            &[cfg.vocab_size as i32, cfg.d_model as i32],
            "shared.weight",
        )?;
        let shared = cast_if_needed(shared, dtype);
        shared.eval();
        tensors.remove("encoder.embed_tokens.weight");

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(T5Block::load(tensors, i, &cfg, dtype, quant)?);
            if quant != QuantizationMode::None {
                clear_cache();
            }
        }

        let final_layer_norm = take_tensor(tensors, "encoder.final_layer_norm.weight")?;
        expect_shape(
            &final_layer_norm,
            &[cfg.d_model as i32],
            "encoder.final_layer_norm.weight",
        )?;
        let final_layer_norm = cast_if_needed(final_layer_norm, dtype);
        final_layer_norm.eval();

        ensure_all_consumed(tensors, "T5EncoderModel")?;
        Ok(Self {
            config: cfg,
            tokenizer,
            prompt_length: None,
            shared,
            blocks,
            final_layer_norm,
        })
    }

    /// Access model config.
    pub fn config(&self) -> &T5Config {
        &self.config
    }

    /// Forward pass from token IDs `[B, S]` and optional `[B, S]` attention mask (`1` valid, `0` pad).
    pub fn forward_ids(&self, input_ids: &Array, attention_mask: Option<&Array>) -> Result<Array> {
        let s = input_ids.dim(1) as usize;
        let buckets_vec = compute_t5_relative_position_buckets(
            s,
            s,
            self.config.relative_attention_num_buckets,
            self.config.relative_attention_max_distance,
        );
        let buckets = Array::from_slice(&buckets_vec, &[s as i32, s as i32]);

        let mask_bias = attention_mask.map(|m| {
            let b = m.dim(0);
            let m_f32 = cast_if_needed(m.clone(), Dtype::Float32).reshape(&[b, 1, 1, s as i32]);
            let ones = Array::ones(&[1, 1, 1, 1], Dtype::Float32.as_i32());
            ones.subtract(&m_f32).multiply(&Array::from_f32(-1e9))
        });

        let mut hidden = self.shared.take_axis(input_ids, 0);
        let mut shared_rel_bias: Option<Array> = None;
        for block in &self.blocks {
            let (next_h, maybe_bias) = block.forward(
                &hidden,
                &buckets,
                shared_rel_bias.as_ref(),
                mask_bias.as_ref(),
                &self.config,
            )?;
            hidden = next_h;
            if shared_rel_bias.is_none() {
                shared_rel_bias = maybe_bias;
            }
        }
        let out = t5_rms_norm(
            &hidden,
            &self.final_layer_norm,
            self.config.layer_norm_epsilon,
        );
        Ok(out)
    }

    /// Tokenize and encode `prompt` -> `(hidden_states [1, L, d_model], attention_mask [1, L])`.
    pub fn encode_prompt(&self, prompt: &str) -> Result<(Array, Array)> {
        self.encode_prompt_inner(prompt, self.prompt_length)
    }

    /// Encode a prompt at a request-specific length, including EOS and
    /// right padding. The stored tokenizer and default length are unchanged.
    pub fn encode_prompt_with_length(&self, prompt: &str, length: usize) -> Result<(Array, Array)> {
        self.encode_prompt_inner(prompt, Some(length))
    }

    fn encode_prompt_inner(&self, prompt: &str, length: Option<usize>) -> Result<(Array, Array)> {
        let tok = self.tokenizer.as_ref().ok_or_else(|| {
            ImageError::Tokenizer("T5EncoderModel loaded without tokenizer.json".to_string())
        })?;
        let encoding = prompt_encoding(
            tok,
            clean_t5_prompt(prompt),
            length,
            self.config.pad_token_id,
            "<pad>",
        )?;
        let ids: Vec<i32> = encoding.ids().iter().map(|&id| id as i32).collect();
        let mask = prompt_mask(&encoding);
        let len = ids.len() as i32;
        let ids_arr = Array::from_slice(&ids, &[1, len]);
        let mask_arr = Array::from_slice(&mask, &[1, len]);
        let hidden = self.forward_ids(&ids_arr, Some(&mask_arr))?;
        Ok((hidden, mask_arr))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn prompt_lengths_are_per_call_and_keep_real_eos_visible() {
        // A small tokenizer with a T5-style EOS postprocessor. The CLIP
        // case reuses EOS for padding, while T5 uses the separate pad ID.
        let tok = tokenizers::from_str(r#"{
            "version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},
            "post_processor":{
                "type":"TemplateProcessing",
                "single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
                "pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],
                "special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}
            },
            "decoder":null,
            "model":{"type":"WordLevel","vocab":{"<pad>":0,"</s>":1,"a":2,"b":3,"<unk>":4},"unk_token":"<unk>"}
        }"#).unwrap();
        let padded = prompt_encoding(&tok, "a", Some(4), 1, "</s>").unwrap();
        assert_eq!(padded.ids(), &[2, 1, 1, 1]);
        assert_eq!(prompt_mask(&padded), [1, 1, 0, 0]);
        let truncated = prompt_encoding(&tok, "a b a b", Some(3), 0, "<pad>").unwrap();
        assert_eq!(truncated.ids(), &[2, 3, 1]);
        assert_eq!(prompt_mask(&truncated), [1, 1, 1]);
        let empty = prompt_encoding(&tok, "", Some(3), 0, "<pad>").unwrap();
        assert_eq!(empty.ids(), &[1, 0, 0]);
        assert_eq!(prompt_mask(&empty), [1, 0, 0]);
        let original = prompt_encoding(&tok, "b", None, 0, "<pad>").unwrap();
        assert_eq!(original.ids(), &[3, 1]);
        assert!(prompt_encoding(&tok, "a", Some(0), 0, "<pad>").is_err());
        assert!(prompt_encoding(&tok, "a", Some(usize::MAX), 0, "<pad>").is_err());
    }

    fn seeded_tensor(shape: &[i32], scale: f32, offset: usize) -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<f32> = (0..n)
            .map(|i| (((i + offset) % 19) as f32 - 9.0) * scale)
            .collect();
        Array::from_f32_slice(&data, shape)
    }

    pub(crate) fn synthetic_tiny_clip(cfg: &ClipTextConfig) -> ClipTextModel {
        let d = cfg.hidden_size as i32;
        let ff = cfg.intermediate_size as i32;
        let mut t = HashMap::new();
        t.insert(
            "text_model.embeddings.token_embedding.weight".to_string(),
            seeded_tensor(&[cfg.vocab_size as i32, d], 0.05, 1),
        );
        t.insert(
            "text_model.embeddings.position_embedding.weight".to_string(),
            seeded_tensor(&[cfg.max_position_embeddings as i32, d], 0.02, 2),
        );
        for i in 0..cfg.num_hidden_layers {
            let p = format!("text_model.encoder.layers.{i}");
            t.insert(
                format!("{p}.layer_norm1.weight"),
                Array::ones(&[d], Dtype::Float32.as_i32()),
            );
            t.insert(
                format!("{p}.layer_norm1.bias"),
                Array::zeros(&[d], Dtype::Float32.as_i32()),
            );
            t.insert(
                format!("{p}.layer_norm2.weight"),
                Array::ones(&[d], Dtype::Float32.as_i32()),
            );
            t.insert(
                format!("{p}.layer_norm2.bias"),
                Array::zeros(&[d], Dtype::Float32.as_i32()),
            );
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                t.insert(
                    format!("{p}.self_attn.{proj}.weight"),
                    seeded_tensor(&[d, d], 0.03, i + 3),
                );
                t.insert(
                    format!("{p}.self_attn.{proj}.bias"),
                    Array::zeros(&[d], Dtype::Float32.as_i32()),
                );
            }
            t.insert(
                format!("{p}.mlp.fc1.weight"),
                seeded_tensor(&[ff, d], 0.03, i + 7),
            );
            t.insert(
                format!("{p}.mlp.fc1.bias"),
                Array::zeros(&[ff], Dtype::Float32.as_i32()),
            );
            t.insert(
                format!("{p}.mlp.fc2.weight"),
                seeded_tensor(&[d, ff], 0.03, i + 11),
            );
            t.insert(
                format!("{p}.mlp.fc2.bias"),
                Array::zeros(&[d], Dtype::Float32.as_i32()),
            );
        }
        t.insert(
            "text_model.final_layer_norm.weight".to_string(),
            Array::ones(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "text_model.final_layer_norm.bias".to_string(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        ClipTextModel::from_tensors(
            cfg.clone(),
            &mut t,
            None,
            Dtype::Float32,
            QuantizationMode::None,
        )
        .unwrap()
    }

    pub(crate) fn synthetic_tiny_t5(cfg: &T5Config) -> T5EncoderModel {
        let d = cfg.d_model as i32;
        let inner = (cfg.num_heads * cfg.d_kv) as i32;
        let ff = cfg.d_ff as i32;
        let mut t = HashMap::new();
        t.insert(
            "shared.weight".to_string(),
            seeded_tensor(&[cfg.vocab_size as i32, d], 0.05, 5),
        );
        for i in 0..cfg.num_layers {
            let p = format!("encoder.block.{i}");
            t.insert(
                format!("{p}.layer.0.layer_norm.weight"),
                Array::ones(&[d], Dtype::Float32.as_i32()),
            );
            for (proj, r, c) in [
                ("q", inner, d),
                ("k", inner, d),
                ("v", inner, d),
                ("o", d, inner),
            ] {
                t.insert(
                    format!("{p}.layer.0.SelfAttention.{proj}.weight"),
                    seeded_tensor(&[r, c], 0.03, i + 13),
                );
            }
            if cfg.per_layer_rel_bias() || i == 0 {
                t.insert(
                    format!("{p}.layer.0.SelfAttention.relative_attention_bias.weight"),
                    seeded_tensor(
                        &[
                            cfg.relative_attention_num_buckets as i32,
                            cfg.num_heads as i32,
                        ],
                        0.02,
                        i + 17,
                    ),
                );
            }
            t.insert(
                format!("{p}.layer.1.layer_norm.weight"),
                Array::ones(&[d], Dtype::Float32.as_i32()),
            );
            t.insert(
                format!("{p}.layer.1.DenseReluDense.wi_0.weight"),
                seeded_tensor(&[ff, d], 0.03, i + 19),
            );
            t.insert(
                format!("{p}.layer.1.DenseReluDense.wi_1.weight"),
                seeded_tensor(&[ff, d], 0.03, i + 23),
            );
            t.insert(
                format!("{p}.layer.1.DenseReluDense.wo.weight"),
                seeded_tensor(&[d, ff], 0.03, i + 29),
            );
        }
        t.insert(
            "encoder.final_layer_norm.weight".to_string(),
            Array::ones(&[d], Dtype::Float32.as_i32()),
        );
        T5EncoderModel::from_tensors(
            cfg.clone(),
            &mut t,
            None,
            Dtype::Float32,
            QuantizationMode::None,
        )
        .unwrap()
    }

    #[test]
    fn clip_and_t5_text_encoders_produce_expected_shapes() {
        let clip_cfg = ClipTextConfig {
            vocab_size: 32,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            max_position_embeddings: 8,
            layer_norm_eps: 1e-5,
            hidden_act: "quick_gelu".to_string(),
            eos_token_id: 31,
            pad_token_id: 31,
        };
        let clip = synthetic_tiny_clip(&clip_cfg);
        let clip_ids = Array::from_slice(&[1i32, 5, 9, 31], &[1, 4]);
        let (clip_hidden, clip_pooled) = clip.forward_ids(&clip_ids).unwrap();
        clip_hidden.eval();
        clip_pooled.eval();
        assert_eq!(clip_hidden.shape(), &[1, 4, 8]);
        assert_eq!(clip_pooled.shape(), &[1, 8]);

        let t5_cfg = T5Config {
            model_type: Some("t5".to_string()),
            vocab_size: 32,
            d_model: 16,
            d_kv: 4,
            d_ff: 24,
            num_layers: 2,
            num_heads: 4,
            relative_attention_num_buckets: 8,
            relative_attention_max_distance: 16,
            layer_norm_epsilon: 1e-6,
            dense_act_fn: "gelu_new".to_string(),
            feed_forward_proj: Some("gated-gelu".to_string()),
            is_gated_act: true,
            pad_token_id: 0,
            eos_token_id: 1,
        };
        let t5 = synthetic_tiny_t5(&t5_cfg);
        let t5_ids = Array::from_slice(&[3i32, 7, 1, 0], &[1, 4]);
        let t5_mask = Array::from_slice(&[1i32, 1, 1, 0], &[1, 4]);
        let t5_out = t5.forward_ids(&t5_ids, Some(&t5_mask)).unwrap();
        t5_out.eval();
        assert_eq!(t5_out.shape(), &[1, 4, 16]);
    }
}
