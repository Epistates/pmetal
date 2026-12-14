//! Causal streaming audio encoder (`fish_qwen3_audio_encoder`).
//!
//! Converts log-mel spectrograms (`[n_mels, frames]`) through three stride-2
//! 2D convolutions (`conv2d1..conv2d3`, 13 tokens per 100 mel frames = ~1 s)
//! followed by a 32-layer Transformer with RoPE (`pe_mode = "rope"`) and a
//! past-only sliding attention window (`attention_window_size = [255, 0]`).
//!
//! Both batch full-clip encoding and true 1-second incremental streaming
//! (`FishAudioEncoderStream`) share the exact same windowed causal attention
//! and rolling `(K, V)` cache, so streaming outputs match full-clip outputs
//! without revision.

use super::config::{FishAudioEncoderConfig, fish_audio_tokens};
use crate::error::{Result, SpeechError};
use crate::stt::qwen3_asr::encoder::conv_weight_from_torch;
use pmetal_runtime::compat::{Array, ModuleParametersExt, fast, nn, ops};
use pmetal_runtime::impl_module_params;
use std::collections::HashMap;

fn linear(input: i32, output: i32, bias: bool) -> Result<nn::Linear> {
    Ok(nn::LinearBuilder::new(input, output).bias(bias).build()?)
}

fn layer_norm(dims: i32) -> nn::LayerNorm {
    nn::LayerNorm::with_affine(dims, 1e-5, true)
}

/// Self-attention with biased projections and causal RoPE.
#[derive(Debug)]
pub(crate) struct FishAudioAttention {
    pub(crate) q_proj: nn::Linear,
    pub(crate) k_proj: nn::Linear,
    pub(crate) v_proj: nn::Linear,
    pub(crate) out_proj: nn::Linear,
}
impl_module_params!(FishAudioAttention; q_proj, k_proj, v_proj, out_proj);

/// Pre-norm encoder transformer layer with GELU MLP.
#[derive(Debug)]
pub(crate) struct FishEncoderLayer {
    pub(crate) self_attn: FishAudioAttention,
    pub(crate) self_attn_layer_norm: nn::LayerNorm,
    pub(crate) fc1: nn::Linear,
    pub(crate) fc2: nn::Linear,
    pub(crate) final_layer_norm: nn::LayerNorm,
}
impl_module_params!(
    FishEncoderLayer;
    self_attn,
    self_attn_layer_norm,
    fc1,
    fc2,
    final_layer_norm
);

/// Rolling per-layer `(K, V)` state for causal sliding-window streaming.
#[derive(Debug, Clone)]
pub struct FishAudioEncoderStream {
    past_kv: Vec<Option<(Array, Array)>>,
    pos_offset: i32,
    k_start: i32,
    left_window: i32,
    right_window: i32,
    heads: i32,
    head_dim: i32,
    rope_base: f32,
}

impl FishAudioEncoderStream {
    /// Construct a fresh stream state for `config`.
    pub fn new(config: &FishAudioEncoderConfig) -> Self {
        Self {
            past_kv: vec![None; config.encoder_layers.max(0) as usize],
            pos_offset: 0,
            k_start: 0,
            left_window: config.attention_window_size[0],
            right_window: config.attention_window_size[1],
            heads: config.encoder_attention_heads,
            head_dim: config.d_model / config.encoder_attention_heads.max(1),
            rope_base: config.rope_base,
        }
    }

    /// Number of audio tokens processed so far.
    pub fn tokens_processed(&self) -> i32 {
        self.pos_offset
    }

    /// Reset all rolling KV state back to position 0.
    pub fn reset(&mut self) {
        self.past_kv.fill(None);
        self.pos_offset = 0;
        self.k_start = 0;
    }

    /// Build `[1, 1, q_len, k_len]` additive attention mask honoring
    /// `[left_window, right_window]` relative to `pos_offset` and `k_start`.
    fn window_mask(&self, q_len: i32, k_len: i32) -> Array {
        let mut mask = vec![f32::NEG_INFINITY; (q_len * k_len) as usize];
        for qi in 0..q_len {
            let abs_q = self.pos_offset + qi;
            for kj in 0..k_len {
                let abs_k = self.k_start + kj;
                let left_ok = self.left_window < 0 || abs_q - abs_k <= self.left_window;
                let right_ok = if self.right_window <= 0 {
                    abs_k <= abs_q
                } else {
                    abs_k <= abs_q + self.right_window
                };
                if left_ok && right_ok {
                    mask[(qi * k_len + kj) as usize] = 0.0;
                }
            }
        }
        Array::from_f32_slice(&mask, &[1, 1, q_len, k_len])
    }
}

/// The `audio_encoder` module of `FishOmniModel`.
#[derive(Debug)]
pub struct FishAudioEncoder {
    pub(crate) conv2d1: nn::Conv2d,
    pub(crate) conv2d2: nn::Conv2d,
    pub(crate) conv2d3: nn::Conv2d,
    pub(crate) conv_out: nn::Linear,
    pub(crate) layers: Vec<FishEncoderLayer>,
    pub(crate) ln_post: nn::LayerNorm,
    pub(crate) proj1: nn::Linear,
    pub(crate) proj2: nn::Linear,
    config: FishAudioEncoderConfig,
}
impl_module_params!(
    FishAudioEncoder;
    conv2d1,
    conv2d2,
    conv2d3,
    conv_out,
    layers,
    ln_post,
    proj1,
    proj2
);

impl FishAudioEncoder {
    /// Allocate randomly initialized layers matching `config`.
    pub fn new(config: &FishAudioEncoderConfig) -> Result<Self> {
        let hidden = config.downsample_hidden_size;
        let conv = |input| nn::Conv2d::new(input, hidden, 3, 2, 1, true);
        let layers = (0..config.encoder_layers)
            .map(|_| -> Result<FishEncoderLayer> {
                Ok(FishEncoderLayer {
                    self_attn: FishAudioAttention {
                        q_proj: linear(config.d_model, config.d_model, true)?,
                        k_proj: linear(config.d_model, config.d_model, true)?,
                        v_proj: linear(config.d_model, config.d_model, true)?,
                        out_proj: linear(config.d_model, config.d_model, true)?,
                    },
                    self_attn_layer_norm: layer_norm(config.d_model),
                    fc1: linear(config.d_model, config.encoder_ffn_dim, true)?,
                    fc2: linear(config.encoder_ffn_dim, config.d_model, true)?,
                    final_layer_norm: layer_norm(config.d_model),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            conv2d1: conv(1),
            conv2d2: conv(hidden),
            conv2d3: conv(hidden),
            conv_out: linear(hidden * config.conv_bins(), config.d_model, false)?,
            layers,
            ln_post: layer_norm(config.d_model),
            proj1: linear(config.d_model, config.d_model, true)?,
            proj2: linear(config.d_model, config.output_dim, true)?,
            config: config.clone(),
        })
    }

    /// Build `FishAudioEncoder` from tensors filtered to `audio_encoder.*`
    /// (with or without the `"audio_encoder."` prefix), converting PyTorch
    /// conv2d weights to MLX layout.
    pub fn from_tensors(
        config: &FishAudioEncoderConfig,
        tensors: HashMap<String, Array>,
    ) -> Result<Self> {
        let mut encoder = Self::new(config)?;
        let mut stripped: HashMap<String, Array> = tensors
            .into_iter()
            .map(|(k, v)| {
                let name = k.strip_prefix("audio_encoder.").unwrap_or(&k).to_owned();
                (name, v)
            })
            .collect();

        let hidden = config.downsample_hidden_size;
        for (name, in_ch) in [("conv2d1", 1), ("conv2d2", hidden), ("conv2d3", hidden)] {
            let key = format!("{name}.weight");
            let weight = stripped
                .get(&key)
                .ok_or_else(|| SpeechError::Load(format!("audio_encoder missing `{key}`")))?;
            let shape = weight.shape().to_vec();
            let converted = match shape.as_slice() {
                [_, _, _, ch] if *ch == in_ch => continue,
                [_, ch, _, _] if *ch == in_ch => conv_weight_from_torch(weight),
                _ => {
                    return Err(SpeechError::Load(format!(
                        "`{key}` has unexpected shape {shape:?} for {in_ch} input channels"
                    )));
                }
            };
            stripped.insert(key, converted);
        }

        let mut params = encoder.flatten_params_mut();
        for (key, value) in stripped {
            let Some(slot) = params.get_mut(&*key) else {
                return Err(SpeechError::Load(format!(
                    "audio_encoder unexpected tensor `{key}`"
                )));
            };
            **slot = value;
        }
        Ok(encoder)
    }

    /// Configuration reference.
    pub fn config(&self) -> &FishAudioEncoderConfig {
        &self.config
    }

    /// Run convolutional stem + `conv_out` on log-mel `features` (`[n_mels, frames]`)
    /// to obtain un-transformed `[n_tokens, d_model]` stem embeddings.
    pub fn conv_stem(&self, features: &Array) -> Result<Array> {
        let c = &self.config;
        let dtype = self.conv_out.weight.value.dtype();
        let (n_mels, frames) = (features.dim(0), features.dim(1));
        if frames <= 0 {
            return Ok(Array::zeros(&[0, c.d_model], dtype));
        }
        let chunk = c.chunk_frames();
        let total_chunks = (frames + chunk - 1) / chunk;
        let padded = ops::pad(
            features,
            &[(0, 0), (0, total_chunks * chunk - frames)],
            None,
            None,
        );
        let chunked = padded
            .reshape(&[n_mels, total_chunks, chunk])
            .transpose_axes(&[1, 0, 2])
            .reshape(&[total_chunks, n_mels, chunk, 1])
            .as_dtype(dtype);

        let batch_cap = c.conv_chunksize.max(1);
        let mut stem_parts = Vec::new();
        let mut start = 0;
        while start < total_chunks {
            let end = (start + batch_cap).min(total_chunks);
            let slice = ops::slice_axis(&chunked, 0, start, end);
            let x = self.conv2d1.forward(&slice).gelu();
            let x = self.conv2d2.forward(&x).gelu();
            let x = self.conv2d3.forward(&x).gelu();
            let (bins, steps, channels) = (x.dim(1), x.dim(2), x.dim(3));
            let x = x
                .transpose_axes(&[0, 2, 3, 1])
                .reshape(&[end - start, steps, channels * bins]);
            let x = self.conv_out.forward(&x);
            stem_parts.push(x);
            start = end;
        }
        let x = if stem_parts.len() == 1 {
            stem_parts.pop().expect("single part")
        } else {
            let refs: Vec<&Array> = stem_parts.iter().collect();
            ops::concatenate_axis(&refs, 0)
        };

        let steps = x.dim(1);
        let tail = frames - (total_chunks - 1) * chunk;
        let last_tokens = fish_audio_tokens(tail);
        let mut tokens = if total_chunks > 1 {
            let full = ops::slice_axis(&x, 0, 0, total_chunks - 1).reshape(&[-1, c.d_model]);
            let last =
                ops::slice_axis(&x, 0, total_chunks - 1, total_chunks).reshape(&[steps, c.d_model]);
            let last = ops::slice_axis(&last, 0, 0, last_tokens);
            ops::concatenate_axis(&[&full, &last], 0)
        } else {
            let only = x.reshape(&[steps, c.d_model]);
            ops::slice_axis(&only, 0, 0, last_tokens)
        };
        if c.scale_embedding {
            let scale = Array::from_f32((c.d_model as f32).sqrt()).as_dtype(dtype);
            tokens = tokens.multiply(&scale);
        }
        Ok(tokens)
    }

    /// Encode a full log-mel clip `[n_mels, frames]` -> `[n_tokens, output_dim]`.
    pub fn forward(&self, features: &Array) -> Result<Array> {
        let stem = self.conv_stem(features)?;
        let n = stem.dim(0);
        if n == 0 {
            return Ok(Array::zeros(
                &[0, self.config.output_dim],
                self.conv_out.weight.value.dtype(),
            ));
        }
        let mut stream = self.start_stream();
        let block = 256;
        let mut outs = Vec::new();
        let mut offset = 0;
        while offset < n {
            let end = (offset + block).min(n);
            let chunk = ops::slice_axis(&stem, 0, offset, end);
            outs.push(self.forward_stem_block(&chunk, &mut stream)?);
            offset = end;
        }
        if outs.len() == 1 {
            Ok(outs.pop().expect("single block"))
        } else {
            let refs: Vec<&Array> = outs.iter().collect();
            Ok(ops::concatenate_axis(&refs, 0))
        }
    }

    /// Start a causal streaming encoder state keeping `[255, 0]` past KV frames.
    pub fn start_stream(&self) -> FishAudioEncoderStream {
        FishAudioEncoderStream::new(&self.config)
    }

    /// Encode one causal mel block `[n_mels, frames]` (typically 100 frames = 1 s)
    /// into `[n_tokens, output_dim]` without revising prior tokens.
    pub fn encode_stream_block(
        &self,
        features: &Array,
        stream: &mut FishAudioEncoderStream,
    ) -> Result<Array> {
        let stem = self.conv_stem(features)?;
        if stem.dim(0) == 0 {
            return Ok(Array::zeros(
                &[0, self.config.output_dim],
                self.conv_out.weight.value.dtype(),
            ));
        }
        self.forward_stem_block(&stem, stream)
    }

    /// Run pre-convolutional stem embeddings `[q_len, d_model]` through the
    /// 32 RoPE + causal-windowed transformer layers and projector.
    pub fn forward_stem_block(
        &self,
        stem: &Array,
        stream: &mut FishAudioEncoderStream,
    ) -> Result<Array> {
        let c = &self.config;
        let q_len = stem.dim(0);
        if q_len == 0 {
            return Ok(Array::zeros(&[0, c.output_dim], stem.dtype()));
        }
        if stream.pos_offset + q_len > c.max_source_positions {
            return Err(SpeechError::Request(format!(
                "audio stream exceeded max_source_positions ({})",
                c.max_source_positions
            )));
        }

        let past_len = stream
            .past_kv
            .first()
            .and_then(|o| o.as_ref())
            .map_or(0, |(k, _)| k.dim(2));
        let k_len = past_len + q_len;
        let mask = stream.window_mask(q_len, k_len).as_dtype(stem.dtype());
        let scale = (stream.head_dim as f32).powf(-0.5);

        let mut h = stem.reshape(&[1, q_len, c.d_model]);
        let mut next_past_len = past_len + q_len;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed = layer.self_attn_layer_norm.forward(&h);
            let a = &layer.self_attn;
            let split = |t: Array| {
                t.reshape(&[1, q_len, stream.heads, stream.head_dim])
                    .transpose_axes(&[0, 2, 1, 3])
            };
            let q = fast::rope(
                &split(a.q_proj.forward(&normed)),
                stream.head_dim,
                false,
                stream.rope_base,
                1.0,
                stream.pos_offset,
            );
            let k_new = fast::rope(
                &split(a.k_proj.forward(&normed)),
                stream.head_dim,
                false,
                stream.rope_base,
                1.0,
                stream.pos_offset,
            );
            let v_new = split(a.v_proj.forward(&normed));

            let (k_all, v_all) = if let Some((k_prev, v_prev)) = &stream.past_kv[layer_idx] {
                (
                    ops::concatenate_axis(&[k_prev, &k_new], 2),
                    ops::concatenate_axis(&[v_prev, &v_new], 2),
                )
            } else {
                (k_new, v_new)
            };

            let attn =
                fast::scaled_dot_product_attention_masked(&q, &k_all, &v_all, scale, Some(&mask))
                    .transpose_axes(&[0, 2, 1, 3])
                    .reshape(&[1, q_len, c.d_model]);

            h = h.add(&a.out_proj.forward(&attn));
            let ffn_in = layer.final_layer_norm.forward(&h);
            h = h.add(&layer.fc2.forward(&layer.fc1.forward(&ffn_in).gelu()));

            // Retain only the past `left_window` frames so rolling memory is bounded.
            let total_k = k_all.dim(2);
            if stream.left_window >= 0 && total_k > stream.left_window {
                let keep_start = total_k - stream.left_window;
                next_past_len = stream.left_window;
                stream.past_kv[layer_idx] = Some((
                    ops::slice_axis(&k_all, 2, keep_start, total_k),
                    ops::slice_axis(&v_all, 2, keep_start, total_k),
                ));
            } else {
                next_past_len = total_k;
                stream.past_kv[layer_idx] = Some((k_all, v_all));
            }
        }

        stream.pos_offset += q_len;
        stream.k_start = stream.pos_offset - next_past_len;

        let out = h.reshape(&[q_len, c.d_model]);
        let out = self.ln_post.forward(&out);
        Ok(self.proj2.forward(&self.proj1.forward(&out).gelu()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::{Dtype, transforms};

    fn tiny_encoder_config() -> FishAudioEncoderConfig {
        FishAudioEncoderConfig {
            d_model: 32,
            encoder_layers: 2,
            encoder_attention_heads: 4,
            encoder_ffn_dim: 64,
            num_mel_bins: 16,
            downsample_hidden_size: 8,
            n_window: 50,
            n_window_infer: 800,
            max_source_positions: 256,
            output_dim: 24,
            activation_function: "gelu".into(),
            attention_window_size: [6, 0],
            conv_chunksize: 2,
            pe_mode: "rope".into(),
            rope_base: 10_000.0,
            scale_embedding: false,
        }
    }

    #[test]
    fn streaming_blocks_match_full_clip_exactly() {
        let cfg = tiny_encoder_config();
        let encoder = FishAudioEncoder::new(&cfg).expect("tiny encoder");
        let frames = 200; // two 100-frame blocks -> 26 audio tokens (> left_window=6)
        let data: Vec<f32> = (0..(cfg.num_mel_bins * frames) as usize)
            .map(|i| ((i as f32) * 0.037).sin() * 0.25)
            .collect();
        let mel = Array::from_f32_slice(&data, &[cfg.num_mel_bins, frames]);

        let full = encoder.forward(&mel).expect("full forward");
        full.eval();
        assert_eq!(full.shape(), &[26, cfg.output_dim]);

        let mut stream = encoder.start_stream();
        let block0 = ops::slice_axis(&mel, 1, 0, 100);
        let block1 = ops::slice_axis(&mel, 1, 100, 200);
        let out0 = encoder.encode_stream_block(&block0, &mut stream).unwrap();
        let out1 = encoder.encode_stream_block(&block1, &mut stream).unwrap();
        let streamed = ops::concatenate_axis(&[&out0, &out1], 0);
        transforms::eval([&full, &streamed]).unwrap();

        let a = full.as_dtype(Dtype::Float32).as_slice::<f32>().to_vec();
        let b = streamed.as_dtype(Dtype::Float32).as_slice::<f32>().to_vec();
        let max_diff = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "streaming 1s blocks diverged from full clip by {max_diff}"
        );
    }

    #[test]
    fn conv_stem_token_count_matches_formula() {
        let cfg = tiny_encoder_config();
        let encoder = FishAudioEncoder::new(&cfg).expect("tiny encoder");
        for frames in [1, 9, 98, 100, 198, 250] {
            let mel = Array::zeros(&[cfg.num_mel_bins, frames], Dtype::Float32);
            let stem = encoder.conv_stem(&mel).expect("conv_stem");
            stem.eval();
            assert_eq!(
                stem.shape(),
                &[fish_audio_tokens(frames), cfg.d_model],
                "frames={frames}"
            );
        }
    }
}
