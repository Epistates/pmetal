//! The 12 Hz codec's encoder: 24 kHz audio to the codes the talker reads.
//!
//! A Base model clones a voice with the recording's transcript by reading
//! the recording's own codes in its prompt. The encoder is Kyutai's Mimi
//! (`MimiModel`'s encoding half, as transformers implements it): a causal
//! SEANet convolution stack down to 25 Hz, a causal transformer over a window
//! of 250 frames, a strided convolution to 12.5 Hz, and split residual vector
//! quantization, one semantic codebook then the acoustic ones, of which the
//! talker reads the first 16 in all.
//!
//! The reference's eager attention masks the transformer causally without
//! its window (only its FlashAttention path applies the window); the two
//! agree on recordings of up to 250 frames (10 s), and this follows the
//! window the model was built with.

use super::layers::{load_linear, load_vector, window_mask};
use crate::checkpoint;
use crate::error::{Result, VocoderError};
use crate::nn::{Conv1d, Conv1dConfig, StateDict, join_key};
use pmetal_runtime::compat::{Array, Dtype, Linear, fast, nn, ops};
use serde::Deserialize;
use std::path::Path;

/// Audio samples per code frame (24 kHz at 12.5 Hz).
pub const SAMPLES_PER_FRAME: usize = 1920;

/// The encoder's settings (`encoder_config` of the tokenizer's
/// `config.json`), as many as the encoder reads.
#[derive(Debug, Clone, Deserialize)]
pub struct CodecEncoderConfig {
    /// Channels of the first convolution, doubled by each downsampling.
    pub num_filters: i32,
    /// Width of the transformer and the latent.
    pub hidden_size: i32,
    /// Width of the transformer's MLP.
    pub intermediate_size: i32,
    /// Attention heads.
    pub num_attention_heads: i32,
    /// Width of one head.
    pub head_dim: i32,
    /// Transformer layers.
    pub num_hidden_layers: i32,
    /// Frames each query sees, itself included.
    pub sliding_window: i32,
    /// RoPE base.
    pub rope_theta: f32,
    /// Layer norm epsilon.
    pub norm_eps: f32,
    /// The first convolution's kernel.
    pub kernel_size: i32,
    /// The last convolution's kernel.
    pub last_kernel_size: i32,
    /// The residual blocks' kernel.
    pub residual_kernel_size: i32,
    /// How much a residual block narrows its middle.
    pub compress: i32,
    /// Downsampling strides, as the decoder's upsampling lists them.
    pub upsampling_ratios: Vec<i32>,
    /// Codebooks: one semantic, the rest acoustic.
    pub num_quantizers: i32,
    /// Semantic codebooks.
    pub num_semantic_quantizers: i32,
    /// Entries per codebook.
    pub codebook_size: i32,
    /// Width of a codebook entry.
    pub codebook_dim: i32,
    /// Residual layers per stage (one in the release).
    #[serde(default = "one")]
    pub num_residual_layers: i32,
    /// Audio samples per second.
    pub sampling_rate: i32,
    /// Code frames per second.
    #[serde(alias = "_frame_rate")]
    pub frame_rate: f64,
}

impl CodecEncoderConfig {
    /// The downsampling convolution's kernel: twice the ratio of the
    /// convolution stack's rate to the code rate, as transformers sizes it
    /// (its stride is 2 whatever the ratio).
    fn downsample_kernel(&self) -> i32 {
        let stack = self.upsampling_ratios.iter().product::<i32>();
        let stack_rate = (f64::from(self.sampling_rate) / f64::from(stack)).ceil();
        2 * (stack_rate / self.frame_rate) as i32
    }
}

fn one() -> i32 {
    1
}

/// ELU: `x` where positive, `exp(x) - 1` elsewhere.
fn elu(x: &Array) -> Array {
    let zero = Array::from_f32(0.0).as_dtype(x.dtype());
    let one = Array::from_f32(1.0).as_dtype(x.dtype());
    ops::r#where(&x.gt(&zero), x, &x.exp().subtract(&one))
}

/// A causal convolution as Mimi pads it: all of `kernel - stride` steps on
/// the left (zeros, or the first sample repeated), and on the right just
/// enough for the last frame to be whole.
#[derive(Debug)]
struct MimiConv {
    conv: Conv1d,
    kernel: i32,
    stride: i32,
    replicate: bool,
}

impl MimiConv {
    fn load(
        sd: &mut StateDict,
        prefix: &str,
        config: Conv1dConfig,
        replicate: bool,
    ) -> Result<Self> {
        let (kernel, stride) = (
            (config.kernel_size - 1) * config.dilation + 1,
            config.stride,
        );
        let mut conv = Conv1d::new(config.weight_norm(false))?;
        conv.load_state(sd, &join_key(prefix, "conv"))?;
        Ok(Self {
            conv,
            kernel,
            stride,
            replicate,
        })
    }

    /// `[batch, time, channels]`.
    fn forward(&self, x: &Array) -> Result<Array> {
        let length = x.dim(1);
        let padding = self.kernel - self.stride;
        // ceil((length - kernel + padding) / stride + 1) - 1 whole frames,
        // the last of them padded on the right to its end.
        let frames = (length - self.kernel + padding + self.stride - 1).div_euclid(self.stride) + 1;
        let extra = (frames - 1) * self.stride + self.kernel - padding - length;
        let mode = if self.replicate {
            ops::PadMode::Edge
        } else {
            ops::PadMode::Constant
        };
        let padded = ops::pad(
            x,
            &[(0, 0), (padding, extra.max(0)), (0, 0)],
            Some(mode),
            None,
        );
        self.conv.forward(&padded)
    }
}

/// SEANet's residual block: ELU, a narrowing convolution, ELU, a widening
/// one, around a residual.
#[derive(Debug)]
struct ResidualBlock {
    narrow: MimiConv,
    widen: MimiConv,
}

impl ResidualBlock {
    fn load(
        sd: &mut StateDict,
        prefix: &str,
        dim: i32,
        c: &CodecEncoderConfig,
        dilation: i32,
    ) -> Result<Self> {
        let hidden = dim / c.compress;
        Ok(Self {
            narrow: MimiConv::load(
                sd,
                &join_key(prefix, "block.1"),
                Conv1dConfig::new(dim, hidden, c.residual_kernel_size).dilation(dilation),
                false,
            )?,
            widen: MimiConv::load(
                sd,
                &join_key(prefix, "block.3"),
                Conv1dConfig::new(hidden, dim, 1),
                false,
            )?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.narrow.forward(&elu(x))?;
        Ok(x.add(&self.widen.forward(&elu(&h))?))
    }
}

/// A pre-norm transformer layer: layer norms with bias, RoPE attention over
/// the window, a GELU MLP, a learned gain on both residual branches.
#[derive(Debug)]
struct TransformerLayer {
    input_norm: (Array, Array),
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    attn_scale: Array,
    post_norm: (Array, Array),
    fc1: Linear,
    fc2: Linear,
    mlp_scale: Array,
}

impl TransformerLayer {
    fn load(sd: &mut StateDict, prefix: &str, c: &CodecEncoderConfig) -> Result<Self> {
        let key = |name: &str| join_key(prefix, name);
        let (hidden, width) = (c.hidden_size, c.num_attention_heads * c.head_dim);
        let norm = |sd: &mut StateDict, name: &str| -> Result<(Array, Array)> {
            Ok((
                load_vector(sd, &key(&format!("{name}.weight")), hidden)?,
                load_vector(sd, &key(&format!("{name}.bias")), hidden)?,
            ))
        };
        Ok(Self {
            input_norm: norm(sd, "input_layernorm")?,
            q_proj: load_linear(sd, &key("self_attn.q_proj"), hidden, width, false)?,
            k_proj: load_linear(sd, &key("self_attn.k_proj"), hidden, width, false)?,
            v_proj: load_linear(sd, &key("self_attn.v_proj"), hidden, width, false)?,
            o_proj: load_linear(sd, &key("self_attn.o_proj"), width, hidden, false)?,
            attn_scale: load_vector(sd, &key("self_attn_layer_scale.scale"), hidden)?,
            post_norm: norm(sd, "post_attention_layernorm")?,
            fc1: load_linear(sd, &key("mlp.fc1"), hidden, c.intermediate_size, false)?,
            fc2: load_linear(sd, &key("mlp.fc2"), c.intermediate_size, hidden, false)?,
            mlp_scale: load_vector(sd, &key("mlp_layer_scale.scale"), hidden)?,
        })
    }

    /// `x` `[batch, n, hidden]` at positions `0..n`, under `mask`.
    fn forward(&self, x: &Array, c: &CodecEncoderConfig, mask: &Array) -> Array {
        let (batch, n) = (x.dim(0), x.dim(1));
        let heads = c.num_attention_heads;
        let split = |t: Array| {
            t.reshape(&[batch, n, heads, c.head_dim])
                .transpose_axes(&[0, 2, 1, 3])
        };
        let rope = |t: &Array| fast::rope(t, c.head_dim, false, c.rope_theta, 1.0, 0);
        let h = x.layer_norm(
            Some(&self.input_norm.0),
            Some(&self.input_norm.1),
            c.norm_eps,
        );
        let q = rope(&split(self.q_proj.forward(&h)));
        let k = rope(&split(self.k_proj.forward(&h)));
        let v = split(self.v_proj.forward(&h));
        let scale = (c.head_dim as f32).powf(-0.5);
        let attn = fast::scaled_dot_product_attention_masked(&q, &k, &v, scale, Some(mask))
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, n, heads * c.head_dim]);
        let x = x.add(&self.o_proj.forward(&attn).multiply(&self.attn_scale));
        let h = x.layer_norm(Some(&self.post_norm.0), Some(&self.post_norm.1), c.norm_eps);
        let h = self.fc2.forward(&nn::gelu(&self.fc1.forward(&h)));
        x.add(&h.multiply(&self.mlp_scale))
    }
}

/// Residual vector quantization: a projection into the codebooks' space, then
/// each codebook in turn takes the entry nearest what the ones before it left.
#[derive(Debug)]
struct Quantizer {
    input_proj: Linear,
    /// Each codebook's entries `[size, dim]` and their squared norms `[size]`.
    codebooks: Vec<(Array, Array)>,
}

/// Floor under a codebook entry's usage count, as the reference's.
const USAGE_FLOOR: f32 = 1e-5;

impl Quantizer {
    fn load(sd: &mut StateDict, prefix: &str, books: i32, c: &CodecEncoderConfig) -> Result<Self> {
        let key = |name: &str| join_key(prefix, name);
        // A kernel-1 convolution `[dim, hidden, 1]`, as a linear map.
        let weight = sd
            .take_shaped(
                &key("input_proj.weight"),
                &[c.codebook_dim, c.hidden_size, 1],
            )?
            .reshape(&[c.codebook_dim, c.hidden_size]);
        let mut input_proj = Linear::create(c.hidden_size, c.codebook_dim, false);
        input_proj.weight.value = weight;
        let codebooks = (0..books)
            .map(|i| -> Result<(Array, Array)> {
                let book = |name: &str| key(&format!("layers.{i}.codebook.{name}"));
                let usage = sd
                    .take_shaped(&book("cluster_usage"), &[c.codebook_size])?
                    .as_dtype(Dtype::Float32)
                    .maximum(&Array::from_f32(USAGE_FLOOR));
                let sum = sd
                    .take_shaped(&book("embed_sum"), &[c.codebook_size, c.codebook_dim])?
                    .as_dtype(Dtype::Float32);
                let entries = sum.divide(&usage.reshape(&[-1, 1]));
                let norms = entries.multiply(&entries).sum_axes(&[1], false);
                let _ = sd.take_opt(&book("initialized"));
                Ok((entries, norms))
            })
            .collect::<Result<_>>()?;
        // The decoder side of the quantizer, which encoding does not use.
        let _ = sd.take_opt(&key("output_proj.weight"));
        Ok(Self {
            input_proj,
            codebooks,
        })
    }

    /// The codes `[books, frames]` of `x` (`[frames, hidden]`), at most
    /// `books` of them.
    fn encode(&self, x: &Array, books: usize) -> Vec<Array> {
        let mut residual = self.input_proj.forward(x).as_dtype(Dtype::Float32);
        let mut codes = Vec::new();
        for (entries, norms) in self.codebooks.iter().take(books) {
            // argmin |r - e|^2 = argmin |e|^2 - 2 r.e
            let scores = norms.reshape(&[1, -1]).subtract(
                &residual
                    .matmul(&entries.transpose_axes(&[1, 0]))
                    .multiply(&Array::from_f32(2.0)),
            );
            let code = ops::argmin_axis(&scores, -1);
            residual = residual.subtract(&entries.take_axis(&code, 0));
            codes.push(code);
        }
        codes
    }
}

/// The codec's encoder.
#[derive(Debug)]
pub struct Qwen3TtsCodecEncoder {
    stem: MimiConv,
    /// Each stage: its residual blocks, then its downsampling convolution.
    stages: Vec<(Vec<ResidualBlock>, MimiConv)>,
    last: MimiConv,
    transformer: Vec<TransformerLayer>,
    downsample: MimiConv,
    semantic: Quantizer,
    acoustic: Quantizer,
    config: CodecEncoderConfig,
}

impl Qwen3TtsCodecEncoder {
    /// The encoder from its config and the tokenizer's `encoder.*` tensors
    /// (`sd`, prefix removed).
    pub fn from_state_dict(config: CodecEncoderConfig, mut sd: StateDict) -> Result<Self> {
        let c = &config;
        let sd = &mut sd;
        let layer = |i: usize| format!("encoder.layers.{i}");
        let stem = MimiConv::load(
            sd,
            &layer(0),
            Conv1dConfig::new(1, c.num_filters, c.kernel_size),
            false,
        )?;
        let mut index = 1;
        let mut stages = Vec::new();
        let mut dim = c.num_filters;
        for &ratio in c.upsampling_ratios.iter().rev() {
            let blocks = (0..c.num_residual_layers)
                .map(|j| {
                    let block = ResidualBlock::load(sd, &layer(index), dim, c, 2i32.pow(j as u32));
                    index += 1;
                    block
                })
                .collect::<Result<_>>()?;
            // An ELU, then the strided convolution.
            index += 1;
            let down = MimiConv::load(
                sd,
                &layer(index),
                Conv1dConfig::new(dim, dim * 2, ratio * 2).stride(ratio),
                false,
            )?;
            index += 1;
            stages.push((blocks, down));
            dim *= 2;
        }
        index += 1;
        let last = MimiConv::load(
            sd,
            &layer(index),
            Conv1dConfig::new(dim, c.hidden_size, c.last_kernel_size),
            false,
        )?;
        let transformer = (0..c.num_hidden_layers)
            .map(|i| TransformerLayer::load(sd, &format!("encoder_transformer.layers.{i}"), c))
            .collect::<Result<_>>()?;
        let downsample = MimiConv::load(
            sd,
            "downsample",
            Conv1dConfig::new(c.hidden_size, c.hidden_size, c.downsample_kernel())
                .stride(2)
                .bias(false),
            true,
        )?;
        let semantic = Quantizer::load(
            sd,
            "quantizer.semantic_residual_vector_quantizer",
            c.num_semantic_quantizers,
            c,
        )?;
        let acoustic = Quantizer::load(
            sd,
            "quantizer.acoustic_residual_vector_quantizer",
            c.num_quantizers - c.num_semantic_quantizers,
            c,
        )?;
        Ok(Self {
            stem,
            stages,
            last,
            transformer,
            downsample,
            semantic,
            acoustic,
            config,
        })
    }

    /// The encoder of a speech tokenizer directory: `config.json`'s
    /// `encoder_config` and `model.safetensors`' `encoder.*` tensors. `None`
    /// when the tokenizer ships no encoder.
    pub fn from_dir(dir: &Path) -> Result<Option<Self>> {
        let config_path = dir.join("config.json");
        let json = std::fs::read_to_string(&config_path)
            .map_err(|e| VocoderError::Config(format!("{}: {e}", config_path.display())))?;
        let value: serde_json::Value = serde_json::from_str(&json)
            .map_err(|e| VocoderError::Config(format!("{}: {e}", config_path.display())))?;
        let Some(encoder) = value.get("encoder_config") else {
            return Ok(None);
        };
        let config: CodecEncoderConfig = serde_json::from_value(encoder.clone())
            .map_err(|e| VocoderError::Config(format!("encoder_config: {e}")))?;
        let mut all = checkpoint::load_safetensors(&dir.join("model.safetensors"))?;
        let encoder = all.split_prefix("encoder");
        Self::from_state_dict(config, encoder).map(Some)
    }

    /// The codes of mono 24 kHz `audio`: `[frames][books]`, one frame per
    /// [`SAMPLES_PER_FRAME`] samples in the release (the last frame whole),
    /// `books` of the semantic and acoustic codebooks in that order.
    pub fn encode(&self, audio: &[f32], books: usize) -> Result<Vec<Vec<u32>>> {
        let c = &self.config;
        if audio.is_empty() {
            return Ok(Vec::new());
        }
        let x = Array::from_f32_slice(audio, &[1, audio.len() as i32, 1]);
        let mut h = self.stem.forward(&x)?;
        for (blocks, down) in &self.stages {
            for block in blocks {
                h = block.forward(&h)?;
            }
            h = down.forward(&elu(&h))?;
        }
        h = self.last.forward(&elu(&h))?;
        let mask = window_mask(h.dim(1), 0, c.sliding_window).as_dtype(h.dtype());
        for layer in &self.transformer {
            h = layer.forward(&h, c, &mask);
        }
        let h = self.downsample.forward(&h)?;
        let frames = h.dim(1);
        let h = h.reshape(&[frames, c.hidden_size]);
        let semantic_books = c.num_semantic_quantizers as usize;
        let mut codes = self.semantic.encode(&h, books.min(semantic_books));
        if books > semantic_books {
            codes.extend(self.acoustic.encode(&h, books - semantic_books));
        }
        let codes = ops::stack_axis(&codes, 1).as_dtype(Dtype::Uint32);
        let flat = codes.as_slice::<u32>();
        // Samples a frame spans: the stages' strides, then the downsampling's 2.
        let per_frame = c.upsampling_ratios.iter().product::<i32>() as usize * 2;
        let kept = audio.len().div_ceil(per_frame).min(frames as usize);
        let per_frame = codes.dim(1) as usize;
        Ok(flat[..kept * per_frame]
            .chunks(per_frame)
            .map(<[u32]>::to_vec)
            .collect())
    }
}
