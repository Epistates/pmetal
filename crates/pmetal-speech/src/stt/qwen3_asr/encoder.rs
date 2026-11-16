//! Qwen3-ASR's audio encoder.
//!
//! The log-mel features are cut into chunks of 100 frames (1 s), and three
//! stride-2 convolutions turn each chunk into 13 frames, each with its own
//! sinusoidal positions. The frames of the whole clip then pass through a
//! transformer whose attention stays inside windows of 8 chunks: a frame sees
//! the frames of its window, both ways, and none of any other. A window's
//! encoding therefore depends only on its own audio. The output is projected
//! to the language model's width.

use super::config::{AudioEncoderConfig, audio_tokens};
use crate::error::Result;
use pmetal_runtime::compat::{Array, fast, nn, ops};
use pmetal_runtime::impl_module_params;

fn linear(input: i32, output: i32, bias: bool) -> Result<nn::Linear> {
    Ok(nn::LinearBuilder::new(input, output).bias(bias).build()?)
}

fn layer_norm(dims: i32) -> nn::LayerNorm {
    nn::LayerNorm::with_affine(dims, 1e-5, true)
}

/// Bidirectional attention with biased projections.
#[derive(Debug)]
pub(crate) struct AudioAttention {
    pub(crate) q_proj: nn::Linear,
    pub(crate) k_proj: nn::Linear,
    pub(crate) v_proj: nn::Linear,
    pub(crate) out_proj: nn::Linear,
}
impl_module_params!(AudioAttention; q_proj, k_proj, v_proj, out_proj);

/// A pre-norm transformer layer with a GELU MLP.
#[derive(Debug)]
pub(crate) struct EncoderLayer {
    pub(crate) self_attn: AudioAttention,
    pub(crate) self_attn_layer_norm: nn::LayerNorm,
    pub(crate) fc1: nn::Linear,
    pub(crate) fc2: nn::Linear,
    pub(crate) final_layer_norm: nn::LayerNorm,
}
impl_module_params!(EncoderLayer; self_attn, self_attn_layer_norm, fc1, fc2, final_layer_norm);

/// The audio encoder (`thinker.audio_tower`).
#[derive(Debug)]
pub(crate) struct AudioEncoder {
    pub(crate) conv2d1: nn::Conv2d,
    pub(crate) conv2d2: nn::Conv2d,
    pub(crate) conv2d3: nn::Conv2d,
    pub(crate) conv_out: nn::Linear,
    pub(crate) layers: Vec<EncoderLayer>,
    pub(crate) ln_post: nn::LayerNorm,
    pub(crate) proj1: nn::Linear,
    pub(crate) proj2: nn::Linear,
    /// Sinusoidal positions `[max_source_positions, d_model]`, float32.
    positions: Array,
    config: AudioEncoderConfig,
}
impl_module_params!(AudioEncoder; conv2d1, conv2d2, conv2d3, conv_out, layers, ln_post, proj1, proj2);

/// `[length, channels]` sinusoids: sines then cosines of geometrically spaced
/// frequencies, as Whisper's encoder positions.
fn sinusoids(length: i32, channels: i32) -> Array {
    let half = channels / 2;
    let increment = 10_000f64.ln() / f64::from(half - 1);
    let mut values = Vec::with_capacity((length * channels) as usize);
    for position in 0..length {
        let row: Vec<f64> = (0..half)
            .map(|i| f64::from(position) * (-increment * f64::from(i)).exp())
            .collect();
        values.extend(row.iter().map(|t| t.sin() as f32));
        values.extend(row.iter().map(|t| t.cos() as f32));
    }
    Array::from_f32_slice(&values, &[length, channels])
}

impl AudioEncoder {
    pub(crate) fn new(config: &AudioEncoderConfig) -> Result<Self> {
        let c = config;
        let hidden = c.downsample_hidden_size;
        let conv = |input| nn::Conv2d::new(input, hidden, 3, 2, 1, true);
        let layers = (0..c.encoder_layers)
            .map(|_| -> Result<EncoderLayer> {
                Ok(EncoderLayer {
                    self_attn: AudioAttention {
                        q_proj: linear(c.d_model, c.d_model, true)?,
                        k_proj: linear(c.d_model, c.d_model, true)?,
                        v_proj: linear(c.d_model, c.d_model, true)?,
                        out_proj: linear(c.d_model, c.d_model, true)?,
                    },
                    self_attn_layer_norm: layer_norm(c.d_model),
                    fc1: linear(c.d_model, c.encoder_ffn_dim, true)?,
                    fc2: linear(c.encoder_ffn_dim, c.d_model, true)?,
                    final_layer_norm: layer_norm(c.d_model),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            conv2d1: conv(1),
            conv2d2: conv(hidden),
            conv2d3: conv(hidden),
            conv_out: linear(hidden * c.conv_bins(), c.d_model, false)?,
            layers,
            ln_post: layer_norm(c.d_model),
            proj1: linear(c.d_model, c.d_model, true)?,
            proj2: linear(c.d_model, c.output_dim, true)?,
            positions: sinusoids(c.max_source_positions, c.d_model),
            config: c.clone(),
        })
    }

    /// Encode log-mel `features` (`[n_mels, frames]`) to the language model's
    /// embeddings, `[audio_tokens(frames), output_dim]`.
    pub(crate) fn forward(&self, features: &Array) -> Result<Array> {
        let c = &self.config;
        let dtype = self.conv_out.weight.value.dtype();
        let (n_mels, frames) = (features.dim(0), features.dim(1));
        let chunk = c.chunk_frames();
        let chunks = (frames + chunk - 1) / chunk;

        // Chunks as images: [chunks, n_mels, chunk frames, 1], zero-padded.
        let padded = ops::pad(
            features,
            &[(0, 0), (0, chunks * chunk - frames)],
            None,
            None,
        );
        let x = padded
            .reshape(&[n_mels, chunks, chunk])
            .transpose_axes(&[1, 0, 2])
            .reshape(&[chunks, n_mels, chunk, 1])
            .as_dtype(dtype);
        let x = self.conv2d1.forward(&x).gelu();
        let x = self.conv2d2.forward(&x).gelu();
        let x = self.conv2d3.forward(&x).gelu();
        // [chunks, bins, steps, channels] -> [chunks, steps, channels * bins].
        let (bins, steps, channels) = (x.dim(1), x.dim(2), x.dim(3));
        let x = x
            .transpose_axes(&[0, 2, 3, 1])
            .reshape(&[chunks, steps, channels * bins]);
        let positions = ops::slice_axis(&self.positions, 0, 0, steps).as_dtype(dtype);
        let x = self.conv_out.forward(&x).add(&positions);

        // Each chunk's own frames, the clip's tail chunk shorter.
        let tail = frames - (chunks - 1) * chunk;
        let full = ops::slice_axis(&x, 0, 0, chunks - 1).reshape(&[-1, c.d_model]);
        let last = ops::slice_axis(&x, 0, chunks - 1, chunks).reshape(&[steps, c.d_model]);
        let last = ops::slice_axis(&last, 0, 0, audio_tokens(tail));
        let tokens = ops::concatenate_axis(&[&full, &last], 0);
        let n = tokens.dim(0);
        debug_assert_eq!(n, audio_tokens(frames));

        // Windows as a batch: [windows, window, d_model], the last padded.
        // The windows are the model's: the reference's vLLM backend attends
        // within them. Its transformers encoder builds the same mask but
        // never passes it to its layers, so there every frame sees the whole
        // clip; follow the vLLM backend, not that.
        let window = c.window_tokens();
        let windows = (n + window - 1) / window;
        let tokens = ops::pad(&tokens, &[(0, windows * window - n), (0, 0)], None, None);
        let mut h = tokens.reshape(&[windows, window, c.d_model]);
        let mask = key_padding_mask(windows, window, n).as_dtype(dtype);
        for layer in &self.layers {
            h = layer.forward(&h, &mask, c.encoder_attention_heads);
        }
        let h = h.reshape(&[windows * window, c.d_model]);
        let h = ops::slice_axis(&h, 0, 0, n);
        let h = self.ln_post.forward(&h);
        Ok(self.proj2.forward(&self.proj1.forward(&h).gelu()))
    }
}

/// `[windows, 1, 1, window]` additive mask: the last window's padding is
/// never attended to.
fn key_padding_mask(windows: i32, window: i32, tokens: i32) -> Array {
    let mut mask = vec![0.0f32; (windows * window) as usize];
    for slot in mask.iter_mut().skip(tokens as usize) {
        *slot = f32::NEG_INFINITY;
    }
    Array::from_f32_slice(&mask, &[windows, 1, 1, window])
}

impl EncoderLayer {
    fn forward(&self, x: &Array, mask: &Array, heads: i32) -> Array {
        let (windows, window, width) = (x.dim(0), x.dim(1), x.dim(2));
        let head_dim = width / heads;
        let split = |t: Array| {
            t.reshape(&[windows, window, heads, head_dim])
                .transpose_axes(&[0, 2, 1, 3])
        };
        let h = self.self_attn_layer_norm.forward(x);
        let a = &self.self_attn;
        let q = split(a.q_proj.forward(&h));
        let k = split(a.k_proj.forward(&h));
        let v = split(a.v_proj.forward(&h));
        let scale = (head_dim as f32).powf(-0.5);
        let attn = fast::scaled_dot_product_attention_masked(&q, &k, &v, scale, Some(mask))
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[windows, window, width]);
        let x = x.add(&a.out_proj.forward(&attn));
        let h = self.final_layer_norm.forward(&x);
        x.add(&self.fc2.forward(&self.fc1.forward(&h).gelu()))
    }
}

/// The conv weights of a PyTorch checkpoint (`[out, in, kh, kw]`) in MLX's
/// layout (`[out, kh, kw, in]`).
pub(crate) fn conv_weight_from_torch(weight: &Array) -> Array {
    weight.transpose_axes(&[0, 2, 3, 1])
}

/// The conv weights in MLX's layout (`[out, kh, kw, in]`) in a PyTorch
/// checkpoint's (`[out, in, kh, kw]`), as the official release stores them.
pub(crate) fn conv_weight_to_torch(weight: &Array) -> Array {
    weight.transpose_axes(&[0, 3, 1, 2])
}
