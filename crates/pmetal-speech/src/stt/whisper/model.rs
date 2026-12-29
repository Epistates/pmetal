//! Native MLX Whisper encoder-decoder transformer with KV-cached autoregressive decoding.

use std::collections::HashMap;

use pmetal_runtime::compat::nn::{self, Linear};
use pmetal_runtime::compat::{Array, Dtype, ops};

use super::config::WhisperConfig;
use crate::error::{Result, SpeechError};

fn cast_if_needed(arr: Array, dtype: Dtype) -> Array {
    if arr.dtype() == dtype {
        arr
    } else {
        arr.as_dtype(dtype.as_i32())
    }
}

fn take(tensors: &mut HashMap<String, Array>, keys: &[&str]) -> Result<Array> {
    for &k in keys {
        if let Some(arr) = tensors.remove(k) {
            return Ok(arr);
        }
    }
    Err(SpeechError::Load(format!(
        "Whisper checkpoint missing tensor (tried {:?})",
        keys
    )))
}

fn take_opt(tensors: &mut HashMap<String, Array>, keys: &[&str]) -> Option<Array> {
    for &k in keys {
        if let Some(arr) = tensors.remove(k) {
            return Some(arr);
        }
    }
    None
}

fn load_linear(
    tensors: &mut HashMap<String, Array>,
    prefix: &str,
    has_bias: bool,
    dtype: Dtype,
) -> Result<Linear> {
    let model_prefix = format!("model.{prefix}");
    let w = take(
        tensors,
        &[
            &format!("{model_prefix}.weight"),
            &format!("{prefix}.weight"),
        ],
    )?;
    let w = cast_if_needed(w, dtype);
    w.eval();
    let b = if has_bias {
        let arr = take_opt(
            tensors,
            &[&format!("{model_prefix}.bias"), &format!("{prefix}.bias")],
        )
        .map(|x| {
            let x = cast_if_needed(x, dtype);
            x.eval();
            x
        });
        if arr.is_none() {
            return Err(SpeechError::Load(format!(
                "missing bias for Whisper linear '{prefix}'"
            )));
        }
        arr
    } else {
        take_opt(
            tensors,
            &[&format!("{model_prefix}.bias"), &format!("{prefix}.bias")],
        )
        .map(|x| {
            let x = cast_if_needed(x, dtype);
            x.eval();
            x
        })
    };
    Ok(Linear::from_weight(w, b))
}

fn load_conv1d_weight(w: Array, kernel: i32, dtype: Dtype) -> Array {
    let w = if w.dim(2) == kernel && w.dim(1) != kernel {
        w.transpose_axes(&[0, 2, 1])
    } else {
        w
    };
    let w = cast_if_needed(w, dtype);
    w.eval();
    w
}

fn layer_norm(x: &Array, weight: &Array, bias: &Array) -> Array {
    let in_dtype = x.dtype();
    let xf = cast_if_needed(x.clone(), Dtype::Float32);
    let mean = xf.mean_axis(-1, true);
    let diff = xf.subtract(&mean);
    let var = diff.square().mean_axis(-1, true);
    let inv = var.add(&Array::from_f32(1e-5)).sqrt();
    let norm = cast_if_needed(diff.divide(&inv), in_dtype);
    norm.multiply(weight).add(bias)
}

fn sinusoidal_positions(max_len: usize, d_model: usize, dtype: Dtype) -> Array {
    let half = d_model / 2;
    let log_timescale = (10_000.0f64).ln() / ((half.saturating_sub(1)).max(1) as f64);
    let mut data = vec![0.0f32; max_len * d_model];
    for pos in 0..max_len {
        for i in 0..half {
            let inv = (-log_timescale * (i as f64)).exp();
            let angle = (pos as f64) * inv;
            data[pos * d_model + i] = angle.sin() as f32;
            data[pos * d_model + half + i] = angle.cos() as f32;
        }
    }
    cast_if_needed(
        Array::from_f32_slice(&data, &[max_len as i32, d_model as i32]),
        dtype,
    )
}

#[derive(Debug)]
struct MultiHeadAttention {
    n_heads: i32,
    head_dim: i32,
    scale: f32,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
}

impl MultiHeadAttention {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        d_model: usize,
        n_heads: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        let head_dim = (d_model / n_heads) as i32;
        Ok(Self {
            n_heads: n_heads as i32,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            q_proj: load_linear(tensors, &format!("{prefix}.q_proj"), true, dtype)?,
            k_proj: load_linear(tensors, &format!("{prefix}.k_proj"), false, dtype)?,
            v_proj: load_linear(tensors, &format!("{prefix}.v_proj"), true, dtype)?,
            out_proj: load_linear(tensors, &format!("{prefix}.out_proj"), true, dtype)?,
        })
    }

    fn project_kv(&self, kv_src: &Array) -> (Array, Array) {
        let b = kv_src.dim(0);
        let s = kv_src.dim(1);
        let k = self
            .k_proj
            .forward(kv_src)
            .reshape(&[b, s, self.n_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .v_proj
            .forward(kv_src)
            .reshape(&[b, s, self.n_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        (k, v)
    }

    fn forward_with_kv(&self, q_src: &Array, k: &Array, v: &Array, mask: Option<&Array>) -> Array {
        let b = q_src.dim(0);
        let sq = q_src.dim(1);
        let q = self
            .q_proj
            .forward(q_src)
            .reshape(&[b, sq, self.n_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let attn = q
            .sdpa_with_mask(k, v, self.scale, mask)
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, sq, self.n_heads * self.head_dim]);
        self.out_proj.forward(&attn)
    }

    fn forward_with_kv_attn(
        &self,
        q_src: &Array,
        k: &Array,
        v: &Array,
        mask: Option<&Array>,
    ) -> (Array, Array) {
        let b = q_src.dim(0);
        let sq = q_src.dim(1);
        let q = self
            .q_proj
            .forward(q_src)
            .reshape(&[b, sq, self.n_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let scores = q
            .matmul(&k.transpose_axes(&[0, 1, 3, 2]))
            .multiply(&cast_if_needed(Array::from_f32(self.scale), q.dtype()));
        let scores = match mask {
            Some(m) => scores.add(m),
            None => scores,
        };
        let weights = nn::softmax(&cast_if_needed(scores, Dtype::Float32), -1);
        let ctx = cast_if_needed(weights.clone(), v.dtype())
            .matmul(v)
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, sq, self.n_heads * self.head_dim]);
        let head_avg = weights.mean_axis(1, false); // [B, sq, sk]
        (self.out_proj.forward(&ctx), head_avg)
    }
}

#[derive(Debug)]
struct LayerNormParams {
    weight: Array,
    bias: Array,
}

impl LayerNormParams {
    fn load(tensors: &mut HashMap<String, Array>, prefix: &str, dtype: Dtype) -> Result<Self> {
        let mp = format!("model.{prefix}");
        let weight = cast_if_needed(
            take(
                tensors,
                &[&format!("{mp}.weight"), &format!("{prefix}.weight")],
            )?,
            dtype,
        );
        let bias = cast_if_needed(
            take(tensors, &[&format!("{mp}.bias"), &format!("{prefix}.bias")])?,
            dtype,
        );
        weight.eval();
        bias.eval();
        Ok(Self { weight, bias })
    }

    fn forward(&self, x: &Array) -> Array {
        layer_norm(x, &self.weight, &self.bias)
    }
}

#[derive(Debug)]
struct EncoderLayer {
    self_attn_ln: LayerNormParams,
    self_attn: MultiHeadAttention,
    final_ln: LayerNormParams,
    fc1: Linear,
    fc2: Linear,
}

impl EncoderLayer {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &WhisperConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        Ok(Self {
            self_attn_ln: LayerNormParams::load(
                tensors,
                &format!("{prefix}.self_attn_layer_norm"),
                dtype,
            )?,
            self_attn: MultiHeadAttention::load(
                tensors,
                &format!("{prefix}.self_attn"),
                cfg.d_model,
                cfg.encoder_attention_heads,
                dtype,
            )?,
            final_ln: LayerNormParams::load(tensors, &format!("{prefix}.final_layer_norm"), dtype)?,
            fc1: load_linear(tensors, &format!("{prefix}.fc1"), true, dtype)?,
            fc2: load_linear(tensors, &format!("{prefix}.fc2"), true, dtype)?,
        })
    }

    fn forward(&self, x: &Array) -> Array {
        let n1 = self.self_attn_ln.forward(x);
        let (k, v) = self.self_attn.project_kv(&n1);
        let x = x.add(&self.self_attn.forward_with_kv(&n1, &k, &v, None));
        let n2 = self.final_ln.forward(&x);
        let h = nn::gelu(&self.fc1.forward(&n2));
        x.add(&self.fc2.forward(&h))
    }
}

#[derive(Debug)]
struct DecoderLayer {
    self_attn_ln: LayerNormParams,
    self_attn: MultiHeadAttention,
    cross_attn_ln: LayerNormParams,
    cross_attn: MultiHeadAttention,
    final_ln: LayerNormParams,
    fc1: Linear,
    fc2: Linear,
}

impl DecoderLayer {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &WhisperConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        Ok(Self {
            self_attn_ln: LayerNormParams::load(
                tensors,
                &format!("{prefix}.self_attn_layer_norm"),
                dtype,
            )?,
            self_attn: MultiHeadAttention::load(
                tensors,
                &format!("{prefix}.self_attn"),
                cfg.d_model,
                cfg.decoder_attention_heads,
                dtype,
            )?,
            cross_attn_ln: LayerNormParams::load(
                tensors,
                &format!("{prefix}.encoder_attn_layer_norm"),
                dtype,
            )?,
            cross_attn: MultiHeadAttention::load(
                tensors,
                &format!("{prefix}.encoder_attn"),
                cfg.d_model,
                cfg.decoder_attention_heads,
                dtype,
            )?,
            final_ln: LayerNormParams::load(tensors, &format!("{prefix}.final_layer_norm"), dtype)?,
            fc1: load_linear(tensors, &format!("{prefix}.fc1"), true, dtype)?,
            fc2: load_linear(tensors, &format!("{prefix}.fc2"), true, dtype)?,
        })
    }

    fn forward_step(
        &self,
        x: &Array,
        self_kv: &mut Option<(Array, Array)>,
        cross_kv: &(Array, Array),
        causal_mask: Option<&Array>,
        capture_cross_attn: bool,
    ) -> (Array, Option<Array>) {
        let n1 = self.self_attn_ln.forward(x);
        let (k_new, v_new) = self.self_attn.project_kv(&n1);
        let (k, v) = match self_kv.take() {
            Some((k_prev, v_prev)) => (
                ops::concatenate_axis(&[&k_prev, &k_new], 2),
                ops::concatenate_axis(&[&v_prev, &v_new], 2),
            ),
            None => (k_new, v_new),
        };
        let attn_out = self.self_attn.forward_with_kv(&n1, &k, &v, causal_mask);
        *self_kv = Some((k, v));
        let x = x.add(&attn_out);

        let n2 = self.cross_attn_ln.forward(&x);
        let (cross_out, cross_weights) = if capture_cross_attn {
            let (out, w) =
                self.cross_attn
                    .forward_with_kv_attn(&n2, &cross_kv.0, &cross_kv.1, None);
            (out, Some(w))
        } else {
            let out = self
                .cross_attn
                .forward_with_kv(&n2, &cross_kv.0, &cross_kv.1, None);
            (out, None)
        };
        let x = x.add(&cross_out);

        let n3 = self.final_ln.forward(&x);
        let h = nn::gelu(&self.fc1.forward(&n3));
        (x.add(&self.fc2.forward(&h)), cross_weights)
    }
}

/// Decoder KV cache holding autoregressive self-attention and precomputed encoder cross-attention keys/values.
pub(crate) struct WhisperKvCache {
    self_kv: Vec<Option<(Array, Array)>>,
    cross_kv: Vec<(Array, Array)>,
    offset: i32,
}

/// Native MLX Whisper encoder-decoder model.
#[derive(Debug)]
pub struct WhisperModel {
    pub(crate) config: WhisperConfig,
    conv1_w: Array,
    conv1_b: Option<Array>,
    conv2_w: Array,
    conv2_b: Option<Array>,
    enc_pos: Array,
    encoder_layers: Vec<EncoderLayer>,
    encoder_ln: LayerNormParams,
    embed_tokens: Array,
    dec_pos: Array,
    decoder_layers: Vec<DecoderLayer>,
    decoder_ln: LayerNormParams,
    proj_out: Option<Array>,
    dtype: Dtype,
}

impl WhisperModel {
    /// Load Whisper weights from a parsed tensor map.
    pub fn from_tensors(
        config: WhisperConfig,
        mut tensors: HashMap<String, Array>,
        dtype: Dtype,
    ) -> Result<Self> {
        let conv1_w = load_conv1d_weight(
            take(
                &mut tensors,
                &["model.encoder.conv1.weight", "encoder.conv1.weight"],
            )?,
            3,
            dtype,
        );
        let conv1_b = take_opt(
            &mut tensors,
            &["model.encoder.conv1.bias", "encoder.conv1.bias"],
        )
        .map(|b| cast_if_needed(b, dtype));
        let conv2_w = load_conv1d_weight(
            take(
                &mut tensors,
                &["model.encoder.conv2.weight", "encoder.conv2.weight"],
            )?,
            3,
            dtype,
        );
        let conv2_b = take_opt(
            &mut tensors,
            &["model.encoder.conv2.bias", "encoder.conv2.bias"],
        )
        .map(|b| cast_if_needed(b, dtype));

        let enc_pos = take_opt(
            &mut tensors,
            &[
                "model.encoder.embed_positions.weight",
                "encoder.embed_positions.weight",
            ],
        )
        .map(|w| cast_if_needed(w, dtype))
        .unwrap_or_else(|| {
            sinusoidal_positions(config.max_source_positions, config.d_model, dtype)
        });
        enc_pos.eval();

        let mut encoder_layers = Vec::with_capacity(config.encoder_layers);
        for i in 0..config.encoder_layers {
            encoder_layers.push(EncoderLayer::load(
                &mut tensors,
                &format!("encoder.layers.{i}"),
                &config,
                dtype,
            )?);
        }
        let encoder_ln = LayerNormParams::load(&mut tensors, "encoder.layer_norm", dtype)?;

        let embed_tokens = cast_if_needed(
            take(
                &mut tensors,
                &[
                    "model.decoder.embed_tokens.weight",
                    "decoder.embed_tokens.weight",
                ],
            )?,
            dtype,
        );
        embed_tokens.eval();

        let dec_pos = cast_if_needed(
            take(
                &mut tensors,
                &[
                    "model.decoder.embed_positions.weight",
                    "decoder.embed_positions.weight",
                ],
            )?,
            dtype,
        );
        dec_pos.eval();

        let mut decoder_layers = Vec::with_capacity(config.decoder_layers);
        for i in 0..config.decoder_layers {
            decoder_layers.push(DecoderLayer::load(
                &mut tensors,
                &format!("decoder.layers.{i}"),
                &config,
                dtype,
            )?);
        }
        let decoder_ln = LayerNormParams::load(&mut tensors, "decoder.layer_norm", dtype)?;

        let proj_out = take_opt(&mut tensors, &["proj_out.weight"]).map(|w| {
            let w = cast_if_needed(w, dtype);
            w.eval();
            w
        });

        Ok(Self {
            config,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            enc_pos,
            encoder_layers,
            encoder_ln,
            embed_tokens,
            dec_pos,
            decoder_layers,
            decoder_ln,
            proj_out,
            dtype,
        })
    }

    /// Encode log-mel spectrogram `[B, num_mel_bins, frames]` -> `[B, frames / 2, d_model]`.
    pub fn encode_mel(&self, mel_bct: &Array) -> Array {
        let mut x = cast_if_needed(mel_bct.transpose_axes(&[0, 2, 1]), self.dtype);
        x = ops::conv1d(&x, &self.conv1_w, 1, 1, 1, 1);
        if let Some(ref b) = self.conv1_b {
            x = x.add(b);
        }
        x = nn::gelu(&x);

        x = ops::conv1d(&x, &self.conv2_w, 2, 1, 1, 1);
        if let Some(ref b) = self.conv2_b {
            x = x.add(b);
        }
        x = nn::gelu(&x);

        let frames = x.dim(1);
        let pos = ops::slice_axis(&self.enc_pos, 0, 0, frames);
        x = x.add(&pos);
        for layer in &self.encoder_layers {
            x = layer.forward(&x);
        }
        self.encoder_ln.forward(&x)
    }

    /// Prepare decoder KV cache with encoder cross-attention keys & values.
    pub(crate) fn init_cache(&self, encoder_hidden: &Array) -> WhisperKvCache {
        let cross_kv = self
            .decoder_layers
            .iter()
            .map(|l| l.cross_attn.project_kv(encoder_hidden))
            .collect();
        WhisperKvCache {
            self_kv: vec![None; self.decoder_layers.len()],
            cross_kv,
            offset: 0,
        }
    }

    /// Run one decoder forward pass on `token_ids` (`[B, S]`) and return logits `[B, S, vocab]`.
    #[cfg(test)]
    pub(crate) fn decode_step(
        &self,
        token_ids: &Array,
        cache: &mut WhisperKvCache,
    ) -> Result<Array> {
        let (logits, _) = self.decode_step_with_attn(token_ids, cache, false)?;
        Ok(logits)
    }

    /// Run one decoder forward pass optionally returning layer-averaged
    /// cross-attention weights `[B, S, enc_frames]` for DTW word alignment.
    pub(crate) fn decode_step_with_attn(
        &self,
        token_ids: &Array,
        cache: &mut WhisperKvCache,
        capture_cross_attn: bool,
    ) -> Result<(Array, Option<Array>)> {
        let s = token_ids.dim(1);
        if cache.offset + s > self.config.max_target_positions as i32 {
            return Err(SpeechError::Request(format!(
                "Whisper decoder exceeded max_target_positions ({})",
                self.config.max_target_positions
            )));
        }
        let tok_emb = self.embed_tokens.take_axis(token_ids, 0);
        let pos = ops::slice_axis(&self.dec_pos, 0, cache.offset, cache.offset + s);
        let mut h = tok_emb.add(&pos);

        let mask = if s > 1 {
            let mut m = vec![0.0f32; (s * s) as usize];
            for q in 0..s as usize {
                for k in (q + 1)..s as usize {
                    m[q * s as usize + k] = -1e9;
                }
            }
            Some(cast_if_needed(
                Array::from_f32_slice(&m, &[1, 1, s, s]),
                self.dtype,
            ))
        } else {
            None
        };

        let mut attn_acc: Option<Array> = None;
        let mut attn_count = 0u32;
        for (i, layer) in self.decoder_layers.iter().enumerate() {
            let (next_h, cross_w) = layer.forward_step(
                &h,
                &mut cache.self_kv[i],
                &cache.cross_kv[i],
                mask.as_ref(),
                capture_cross_attn,
            );
            h = next_h;
            if let Some(w) = cross_w {
                attn_acc = Some(match attn_acc {
                    Some(acc) => acc.add(&w),
                    None => w,
                });
                attn_count += 1;
            }
        }
        cache.offset += s;

        let cross_attn_avg = attn_acc.map(|acc| acc.divide(&Array::from_f32(attn_count as f32)));
        let ln = self.decoder_ln.forward(&h);
        let head = self.proj_out.as_ref().unwrap_or(&self.embed_tokens);
        Ok((ln.matmul(&head.transpose_axes(&[1, 0])), cross_attn_avg))
    }
}
