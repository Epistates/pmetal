//! Kokoro-82M neural blocks: ALBERT text encoder, BiLSTM duration/prosody
//! predictor, AdaIN ResBlocks, and iSTFTNet harmonic-plus-noise vocoder.
//!
//! Uses channels-last [`pmetal_vocoder::nn::{Conv1d, ConvTranspose1d, StateDict, overlap_add}`]
//! so both `weight_v`/`weight_g` and fused `weight` checkpoints load identically.

use pmetal_runtime::CompiledFn;
use pmetal_runtime::compat::nn::{self, Linear};
use pmetal_runtime::compat::{Array, Dtype, ops, random};
use pmetal_vocoder::audio::{PadMode, StftConfig, Window, istft, stft};
use pmetal_vocoder::nn::{Conv1d, Conv1dConfig, ConvTranspose1d, StateDict};
use std::sync::Mutex;

use super::config::{IstftNetConfig, KokoroConfig, PlbertConfig};
use crate::error::{Result, SpeechError};

fn cast_dtype(arr: &Array, dtype: Dtype) -> Array {
    if arr.dtype() == dtype {
        arr.clone()
    } else {
        arr.as_dtype(dtype.as_i32())
    }
}

fn cast_f32(arr: &Array) -> Array {
    cast_dtype(arr, Dtype::Float32)
}

/// Take a weight preserving checkpoint precision (e.g. `Bfloat16` or `Float32`).
fn take_weight(sd: &mut StateDict, key: &str) -> Result<Array> {
    sd.take(key)
        .inspect(|a| {
            a.eval();
        })
        .map_err(|_| SpeechError::Load(format!("Kokoro checkpoint missing '{key}'")))
}

fn take_opt_weight(sd: &mut StateDict, key: &str) -> Option<Array> {
    sd.contains(key)
        .then(|| sd.take(key).ok())
        .flatten()
        .inspect(|a| {
            a.eval();
        })
}

fn load_linear(sd: &mut StateDict, prefix: &str, with_bias: bool) -> Result<Linear> {
    let w = take_weight(sd, &format!("{prefix}.weight"))?;
    let b = if with_bias {
        Some(take_weight(sd, &format!("{prefix}.bias"))?)
    } else {
        take_opt_weight(sd, &format!("{prefix}.bias"))
    };
    Ok(Linear::from_weight(w, b))
}

#[allow(clippy::too_many_arguments)]
fn load_conv1d(
    sd: &mut StateDict,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
    with_bias: bool,
) -> Result<Conv1d> {
    let mut c = Conv1d::new(
        Conv1dConfig::new(in_ch as i32, out_ch as i32, kernel as i32)
            .stride(stride as i32)
            .dilation(dilation as i32)
            .groups(groups as i32)
            .bias(with_bias)
            .weight_norm(true)
            .same_padding(),
    )?;
    c.load_state(sd, prefix)?;
    c.fuse();
    Ok(c)
}

fn layer_norm_1d(x: &Array, gamma: &Array, beta: &Array, eps: f32) -> Array {
    let out_dtype = x.dtype();
    let xf = cast_f32(x);
    let mean = xf.mean_axis(-1, true);
    let diff = xf.subtract(&mean);
    let var = diff.square().mean_axis(-1, true);
    let inv = var.add(&Array::from_f32(eps)).sqrt();
    cast_dtype(&diff.divide(&inv), out_dtype)
        .multiply(&cast_dtype(gamma, out_dtype))
        .add(&cast_dtype(beta, out_dtype))
}

fn leaky_relu(x: &Array, slope: f32) -> Array {
    let dt = x.dtype();
    let neg_one = cast_dtype(&Array::from_f32(-1.0), dt);
    let neg_slope = cast_dtype(&Array::from_f32(-slope), dt);
    let pos = nn::relu(x);
    let neg = nn::relu(&x.multiply(&neg_one)).multiply(&neg_slope);
    pos.add(&neg)
}

/// Plain InstanceNorm1d along time (`axis = 1`) for `[B, T, C]`, no affine params.
fn instance_norm_time(x: &Array, eps: f32) -> Array {
    let out_dtype = x.dtype();
    let xf = cast_f32(x);
    let mean = xf.mean_axis(1, true);
    let diff = xf.subtract(&mean);
    let var = diff.square().mean_axis(1, true);
    let inv = var.add(&Array::from_f32(eps)).sqrt();
    cast_dtype(&diff.divide(&inv), out_dtype)
}

#[derive(Debug)]
struct AdaIn1d {
    fc: Linear,
}

impl AdaIn1d {
    fn load(sd: &mut StateDict, prefix: &str) -> Result<Self> {
        Ok(Self {
            fc: load_linear(sd, &format!("{prefix}.fc"), true)?,
        })
    }

    /// `x`: `[B, T, C]`, `style`: `[B, style_dim]` -> `[B, T, C]`.
    fn forward(&self, x: &Array, style: &Array) -> Array {
        let dt = self.fc.weight.value.dtype();
        let h = self.fc.forward(&cast_dtype(style, dt));
        let c = x.dim(2);
        let gamma = ops::slice_axis(&h, 1, 0, c).reshape(&[-1, 1, c]);
        let beta = ops::slice_axis(&h, 1, c, 2 * c).reshape(&[-1, 1, c]);
        let norm = cast_dtype(&instance_norm_time(x, 1e-5), dt);
        let one = cast_dtype(&Array::from_f32(1.0), dt);
        norm.multiply(&gamma.add(&one)).add(&beta)
    }
}

#[derive(Debug)]
struct AdaLayerNorm {
    fc: Linear,
}

impl AdaLayerNorm {
    fn load(sd: &mut StateDict, prefix: &str) -> Result<Self> {
        Ok(Self {
            fc: load_linear(sd, &format!("{prefix}.fc"), true)?,
        })
    }

    fn forward(&self, x: &Array, style: &Array) -> Array {
        let dt = self.fc.weight.value.dtype();
        let h = self.fc.forward(&cast_dtype(style, dt));
        let c = x.dim(2);
        let gamma = ops::slice_axis(&h, 1, 0, c).reshape(&[-1, 1, c]);
        let beta = ops::slice_axis(&h, 1, c, 2 * c).reshape(&[-1, 1, c]);
        let xf = cast_f32(x);
        let mean = xf.mean_axis(-1, true);
        let diff = xf.subtract(&mean);
        let var = diff.square().mean_axis(-1, true);
        let inv = var.add(&Array::from_f32(1e-5)).sqrt();
        let norm = cast_dtype(&diff.divide(&inv), dt);
        let one = cast_dtype(&Array::from_f32(1.0), dt);
        norm.multiply(&gamma.add(&one)).add(&beta)
    }
}

struct LstmLayer {
    w_ih_t: Array,
    w_hh_t: Array,
    b_sum: Array,
    reverse: bool,
    step_fn: Mutex<Option<CompiledFn>>,
}

impl std::fmt::Debug for LstmLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LstmLayer")
            .field("w_ih_t", &self.w_ih_t.shape())
            .field("w_hh_t", &self.w_hh_t.shape())
            .field("reverse", &self.reverse)
            .finish()
    }
}

impl LstmLayer {
    fn load(sd: &mut StateDict, prefix: &str, layer_idx: usize, reverse: bool) -> Result<Self> {
        let suffix = if reverse { "_reverse" } else { "" };
        let w_ih = take_weight(sd, &format!("{prefix}.weight_ih_l{layer_idx}{suffix}"))?;
        let w_hh = take_weight(sd, &format!("{prefix}.weight_hh_l{layer_idx}{suffix}"))?;
        let b_ih = take_weight(sd, &format!("{prefix}.bias_ih_l{layer_idx}{suffix}"))?;
        let b_hh = take_weight(sd, &format!("{prefix}.bias_hh_l{layer_idx}{suffix}"))?;
        let w_ih_t = w_ih.transpose_axes(&[1, 0]);
        let w_hh_t = w_hh.transpose_axes(&[1, 0]);
        let b_sum = b_ih.add(&b_hh);
        w_ih_t.eval();
        w_hh_t.eval();
        b_sum.eval();
        Ok(Self {
            w_ih_t,
            w_hh_t,
            b_sum,
            reverse,
            step_fn: Mutex::new(None),
        })
    }

    fn lstm_step_eager(xt: &Array, h: &Array, c: &Array, w_hh_t: &Array) -> (Array, Array) {
        let b = xt.dim(0);
        let h_dim = w_hh_t.dim(0);
        let gates = xt.add(&h.matmul(w_hh_t));
        let i_g = ops::sigmoid(&ops::slice_axis(&gates, 1, 0, h_dim));
        let f_g = ops::sigmoid(&ops::slice_axis(&gates, 1, h_dim, 2 * h_dim));
        let g_g = ops::tanh(&ops::slice_axis(&gates, 1, 2 * h_dim, 3 * h_dim));
        let o_g = ops::sigmoid(&ops::slice_axis(&gates, 1, 3 * h_dim, 4 * h_dim));
        let new_c = f_g.multiply(c).add(&i_g.multiply(&g_g));
        let new_h = o_g.multiply(&ops::tanh(&new_c));
        let _ = b;
        (new_h, new_c)
    }

    fn forward(&self, x: &Array) -> Array {
        let dt = self.w_ih_t.dtype();
        let x = cast_dtype(x, dt);
        let b = x.dim(0);
        let t = x.dim(1);
        let h_dim = self.w_hh_t.dim(0);
        let x_proj = x.matmul(&self.w_ih_t).add(&self.b_sum);

        let mut h = Array::zeros(&[b, h_dim], dt.as_i32());
        let mut c = Array::zeros(&[b, h_dim], dt.as_i32());
        let mut seq_out = Vec::with_capacity(t as usize);

        let mut guard = self.step_fn.lock().ok();
        let mut compiled_opt = guard.as_mut().and_then(|slot| {
            if slot.is_none() {
                **slot = CompiledFn::new(2, false, |inputs| {
                    let (nh, nc) =
                        Self::lstm_step_eager(&inputs[0], &inputs[1], &inputs[2], &inputs[3]);
                    vec![nh, nc]
                })
                .ok();
            }
            slot.as_mut()
        });

        let mut step_once = |xt: &Array, h: &Array, c: &Array| -> (Array, Array) {
            if let Some(ref mut cf) = compiled_opt
                && let Ok(mut outs) = cf.call(&[xt, h, c, &self.w_hh_t])
                && outs.len() == 2
            {
                let nc = outs.pop().unwrap_or_else(|| c.clone());
                let nh = outs.pop().unwrap_or_else(|| h.clone());
                return (nh, nc);
            }
            Self::lstm_step_eager(xt, h, c, &self.w_hh_t)
        };

        if self.reverse {
            for step in (0..t).rev() {
                let xt = ops::slice_axis(&x_proj, 1, step, step + 1).reshape(&[b, 4 * h_dim]);
                let (nh, nc) = step_once(&xt, &h, &c);
                h = nh;
                c = nc;
                seq_out.push(h.reshape(&[b, 1, h_dim]));
            }
            seq_out.reverse();
        } else {
            for step in 0..t {
                let xt = ops::slice_axis(&x_proj, 1, step, step + 1).reshape(&[b, 4 * h_dim]);
                let (nh, nc) = step_once(&xt, &h, &c);
                h = nh;
                c = nc;
                seq_out.push(h.reshape(&[b, 1, h_dim]));
            }
        }
        let refs: Vec<&Array> = seq_out.iter().collect();
        ops::concatenate_axis(&refs, 1)
    }
}

#[derive(Debug)]
struct BiLstm {
    fwd: Vec<LstmLayer>,
    bwd: Vec<LstmLayer>,
}

impl BiLstm {
    fn load(sd: &mut StateDict, prefix: &str, num_layers: usize) -> Result<Self> {
        let mut fwd = Vec::with_capacity(num_layers);
        let mut bwd = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            fwd.push(LstmLayer::load(sd, prefix, i, false)?);
            bwd.push(LstmLayer::load(sd, prefix, i, true)?);
        }
        Ok(Self { fwd, bwd })
    }

    fn forward(&self, x: &Array) -> Array {
        let mut h = x.clone();
        for (f, b) in self.fwd.iter().zip(&self.bwd) {
            let yf = f.forward(&h);
            let yb = b.forward(&h);
            h = ops::concatenate_axis(&[&yf, &yb], 2);
        }
        h
    }
}

#[derive(Debug)]
struct AlbertEncoder {
    word_emb: Array,
    pos_emb: Array,
    type_emb: Array,
    emb_ln_w: Array,
    emb_ln_b: Array,
    emb_map: Linear,
    q: Linear,
    k: Linear,
    v: Linear,
    dense: Linear,
    attn_ln_w: Array,
    attn_ln_b: Array,
    ffn: Linear,
    ffn_out: Linear,
    ffn_ln_w: Array,
    ffn_ln_b: Array,
    bert_enc: Linear,
    cfg: PlbertConfig,
}

impl AlbertEncoder {
    fn load(sd: &mut StateDict, cfg: &PlbertConfig, hidden_dim: usize) -> Result<Self> {
        let _ = (hidden_dim,);
        let word_emb = take_weight(sd, "bert.embeddings.word_embeddings.weight")?;
        let pos_emb = take_weight(sd, "bert.embeddings.position_embeddings.weight")?;
        let type_emb = take_weight(sd, "bert.embeddings.token_type_embeddings.weight")?;
        let emb_ln_w = take_weight(sd, "bert.embeddings.LayerNorm.weight")?;
        let emb_ln_b = take_weight(sd, "bert.embeddings.LayerNorm.bias")?;
        let emb_map = load_linear(sd, "bert.encoder.embedding_hidden_mapping_in", true)?;
        let lp = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let q = load_linear(sd, &format!("{lp}.attention.query"), true)?;
        let k = load_linear(sd, &format!("{lp}.attention.key"), true)?;
        let v = load_linear(sd, &format!("{lp}.attention.value"), true)?;
        let dense = load_linear(sd, &format!("{lp}.attention.dense"), true)?;
        let attn_ln_w = take_weight(sd, &format!("{lp}.attention.LayerNorm.weight"))?;
        let attn_ln_b = take_weight(sd, &format!("{lp}.attention.LayerNorm.bias"))?;
        let ffn = load_linear(sd, &format!("{lp}.ffn"), true)?;
        let ffn_out = load_linear(sd, &format!("{lp}.ffn_output"), true)?;
        let ffn_ln_w = take_weight(sd, &format!("{lp}.full_layer_layer_norm.weight"))?;
        let ffn_ln_b = take_weight(sd, &format!("{lp}.full_layer_layer_norm.bias"))?;
        let bert_enc = load_linear(sd, "bert_encoder", true)?;
        Ok(Self {
            word_emb,
            pos_emb,
            type_emb,
            emb_ln_w,
            emb_ln_b,
            emb_map,
            q,
            k,
            v,
            dense,
            attn_ln_w,
            attn_ln_b,
            ffn,
            ffn_out,
            ffn_ln_w,
            ffn_ln_b,
            bert_enc,
            cfg: cfg.clone(),
        })
    }

    fn forward(&self, input_ids: &Array) -> Array {
        let b = input_ids.dim(0);
        let s = input_ids.dim(1);
        let pos_ids = Array::from_slice(&(0..s).collect::<Vec<_>>(), &[1, s]);
        let type_ids = Array::zeros(&[b, s], Dtype::Int32.as_i32());

        let emb = self
            .word_emb
            .take_axis(input_ids, 0)
            .add(&self.pos_emb.take_axis(&pos_ids, 0))
            .add(&self.type_emb.take_axis(&type_ids, 0));
        let mut h =
            self.emb_map
                .forward(&layer_norm_1d(&emb, &self.emb_ln_w, &self.emb_ln_b, 1e-12));

        let nh = self.cfg.num_attention_heads as i32;
        let hd = (self.cfg.hidden_size / self.cfg.num_attention_heads) as i32;
        let scale = 1.0 / (hd as f32).sqrt();

        for _ in 0..self.cfg.num_hidden_layers {
            let q = self
                .q
                .forward(&h)
                .reshape(&[b, s, nh, hd])
                .transpose_axes(&[0, 2, 1, 3]);
            let k = self
                .k
                .forward(&h)
                .reshape(&[b, s, nh, hd])
                .transpose_axes(&[0, 2, 1, 3]);
            let v = self
                .v
                .forward(&h)
                .reshape(&[b, s, nh, hd])
                .transpose_axes(&[0, 2, 1, 3]);
            let ctx = q
                .sdpa_with_mask(&k, &v, scale, None)
                .transpose_axes(&[0, 2, 1, 3])
                .reshape(&[b, s, nh * hd]);
            let attn = layer_norm_1d(
                &h.add(&self.dense.forward(&ctx)),
                &self.attn_ln_w,
                &self.attn_ln_b,
                1e-12,
            );
            let f = self.ffn_out.forward(&nn::gelu(&self.ffn.forward(&attn)));
            h = layer_norm_1d(&attn.add(&f), &self.ffn_ln_w, &self.ffn_ln_b, 1e-12);
        }
        self.bert_enc.forward(&h)
    }
}

#[derive(Debug)]
struct TextEncoderBlock {
    embedding: Array,
    convs: Vec<(Conv1d, Array, Array)>,
    lstm: BiLstm,
}

impl TextEncoderBlock {
    fn load(sd: &mut StateDict, cfg: &KokoroConfig) -> Result<Self> {
        let embedding = take_weight(sd, "text_encoder.embedding.weight")?;
        let mut convs = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let conv = load_conv1d(
                sd,
                &format!("text_encoder.cnn.{i}.0"),
                cfg.hidden_dim,
                cfg.hidden_dim,
                5,
                1,
                1,
                1,
                true,
            )?;
            let gamma = take_weight(sd, &format!("text_encoder.cnn.{i}.1.gamma"))?;
            let beta = take_weight(sd, &format!("text_encoder.cnn.{i}.1.beta"))?;
            convs.push((conv, gamma, beta));
        }
        let lstm = BiLstm::load(sd, "text_encoder.lstm", 1)?;
        Ok(Self {
            embedding,
            convs,
            lstm,
        })
    }

    fn forward(&self, input_ids: &Array) -> Result<Array> {
        let mut h = self.embedding.take_axis(input_ids, 0);
        for (conv, gamma, beta) in &self.convs {
            h = conv.forward(&h)?;
            h = layer_norm_1d(&h, gamma, beta, 1e-5);
            h = leaky_relu(&h, 0.2);
        }
        Ok(self.lstm.forward(&h))
    }
}

#[derive(Debug)]
struct AdainResBlk1d {
    conv1: Conv1d,
    conv2: Conv1d,
    norm1: AdaIn1d,
    norm2: AdaIn1d,
    conv1x1: Option<Conv1d>,
    upsample_factor: usize,
}

impl AdainResBlk1d {
    fn load(
        sd: &mut StateDict,
        prefix: &str,
        in_ch: usize,
        out_ch: usize,
        upsample_factor: usize,
    ) -> Result<Self> {
        let conv1 = load_conv1d(
            sd,
            &format!("{prefix}.conv1"),
            in_ch,
            out_ch,
            3,
            1,
            1,
            1,
            true,
        )?;
        let conv2 = load_conv1d(
            sd,
            &format!("{prefix}.conv2"),
            out_ch,
            out_ch,
            3,
            1,
            1,
            1,
            true,
        )?;
        let norm1 = AdaIn1d::load(sd, &format!("{prefix}.norm1"))?;
        let norm2 = AdaIn1d::load(sd, &format!("{prefix}.norm2"))?;
        let conv1x1 = if in_ch != out_ch {
            Some(load_conv1d(
                sd,
                &format!("{prefix}.conv1x1"),
                in_ch,
                out_ch,
                1,
                1,
                1,
                1,
                false,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv1,
            conv2,
            norm1,
            norm2,
            conv1x1,
            upsample_factor,
        })
    }

    fn upsample_nearest_time(x: &Array, factor: usize) -> Array {
        if factor <= 1 {
            return x.clone();
        }
        let b = x.dim(0);
        let t = x.dim(1);
        let c = x.dim(2);
        x.reshape(&[b, t, 1, c])
            .broadcast_to(&[b, t, factor as i32, c])
            .reshape(&[b, t * (factor as i32), c])
    }

    fn forward(&self, x: &Array, style: &Array) -> Result<Array> {
        let residual = {
            let r = Self::upsample_nearest_time(x, self.upsample_factor);
            match &self.conv1x1 {
                Some(c) => c.forward(&r)?,
                None => r,
            }
        };
        let mut h = leaky_relu(&self.norm1.forward(x, style), 0.2);
        h = Self::upsample_nearest_time(&h, self.upsample_factor);
        h = self.conv1.forward(&h)?;
        h = leaky_relu(&self.norm2.forward(&h, style), 0.2);
        h = self.conv2.forward(&h)?;
        Ok(h.add(&residual)
            .multiply(&Array::from_f32(std::f32::consts::FRAC_1_SQRT_2)))
    }
}

#[derive(Debug)]
struct ProsodyPredictor {
    dur_lstms: Vec<BiLstm>,
    dur_norms: Vec<AdaLayerNorm>,
    duration_proj: Linear,
    shared_lstm: BiLstm,
    f0_blocks: Vec<AdainResBlk1d>,
    n_blocks: Vec<AdainResBlk1d>,
    f0_proj: Conv1d,
    n_proj: Conv1d,
}

impl ProsodyPredictor {
    fn load(sd: &mut StateDict, cfg: &KokoroConfig, n_layers: usize) -> Result<Self> {
        let mut dur_lstms = Vec::with_capacity(n_layers);
        let mut dur_norms = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            dur_lstms.push(BiLstm::load(
                sd,
                &format!("predictor.text_encoder.lstms.{}", i * 2),
                1,
            )?);
            dur_norms.push(AdaLayerNorm::load(
                sd,
                &format!("predictor.text_encoder.lstms.{}", i * 2 + 1),
            )?);
        }
        let duration_proj = load_linear(sd, "predictor.duration_proj.linear_layer", true)?;
        let shared_lstm = BiLstm::load(sd, "predictor.lstm", 1)?;

        let hd = cfg.hidden_dim;
        let f0_blocks = vec![
            AdainResBlk1d::load(sd, "predictor.F0.0", hd, hd, 1)?,
            AdainResBlk1d::load(sd, "predictor.F0.1", hd, hd / 2, 2)?,
            AdainResBlk1d::load(sd, "predictor.F0.2", hd / 2, hd / 2, 1)?,
        ];
        let n_blocks = vec![
            AdainResBlk1d::load(sd, "predictor.N.0", hd, hd, 1)?,
            AdainResBlk1d::load(sd, "predictor.N.1", hd, hd / 2, 2)?,
            AdainResBlk1d::load(sd, "predictor.N.2", hd / 2, hd / 2, 1)?,
        ];
        let f0_proj = load_conv1d(sd, "predictor.F0_proj", hd / 2, 1, 1, 1, 1, 1, true)?;
        let n_proj = load_conv1d(sd, "predictor.N_proj", hd / 2, 1, 1, 1, 1, 1, true)?;

        Ok(Self {
            dur_lstms,
            dur_norms,
            duration_proj,
            shared_lstm,
            f0_blocks,
            n_blocks,
            f0_proj,
            n_proj,
        })
    }

    fn encode_duration(&self, d_enc: &Array, s_prosody: &Array) -> Array {
        let mut h = d_enc.clone();
        for (lstm, norm) in self.dur_lstms.iter().zip(&self.dur_norms) {
            let s_bcast = ops::broadcast_to(
                &s_prosody.reshape(&[1, 1, s_prosody.dim(-1)]),
                &[h.dim(0), h.dim(1), s_prosody.dim(-1)],
            );
            let cat = ops::concatenate_axis(&[&h, &s_bcast], 2);
            h = lstm.forward(&cat);
            h = norm.forward(&h, s_prosody);
        }
        h
    }

    fn predict_durations(&self, encoded: &Array, speed: f32) -> Vec<usize> {
        let logits = self.duration_proj.forward(encoded);
        let dur_f = ops::sigmoid(&logits).sum_axis(-1, false);
        dur_f.eval();
        let speed = speed.max(0.25);
        dur_f
            .as_slice::<f32>()
            .iter()
            .map(|&d| (d / speed).round().max(1.0) as usize)
            .collect()
    }

    fn predict_f0_and_noise(
        &self,
        aligned_enc: &Array,
        s_prosody: &Array,
    ) -> Result<(Array, Array)> {
        let mut h = self.shared_lstm.forward(aligned_enc);
        let mut f0 = h.clone();
        for blk in &self.f0_blocks {
            f0 = blk.forward(&f0, s_prosody)?;
        }
        let f0_out = self.f0_proj.forward(&f0)?.squeeze_axes(&[2]);

        for blk in &self.n_blocks {
            h = blk.forward(&h, s_prosody)?;
        }
        let n_out = self.n_proj.forward(&h)?.squeeze_axes(&[2]);
        Ok((f0_out, n_out))
    }
}

#[derive(Debug)]
struct AdaResBlock {
    convs1: Vec<Conv1d>,
    convs2: Vec<Conv1d>,
    adain1: Vec<AdaIn1d>,
    adain2: Vec<AdaIn1d>,
    alpha1: Vec<Array>,
    alpha2: Vec<Array>,
}

impl AdaResBlock {
    fn load(
        sd: &mut StateDict,
        prefix: &str,
        channels: usize,
        kernel: usize,
        dilations: &[usize],
    ) -> Result<Self> {
        let mut convs1 = Vec::with_capacity(dilations.len());
        let mut convs2 = Vec::with_capacity(dilations.len());
        let mut adain1 = Vec::with_capacity(dilations.len());
        let mut adain2 = Vec::with_capacity(dilations.len());
        let mut alpha1 = Vec::with_capacity(dilations.len());
        let mut alpha2 = Vec::with_capacity(dilations.len());
        for (i, &d) in dilations.iter().enumerate() {
            convs1.push(load_conv1d(
                sd,
                &format!("{prefix}.convs1.{i}"),
                channels,
                channels,
                kernel,
                1,
                d,
                1,
                true,
            )?);
            convs2.push(load_conv1d(
                sd,
                &format!("{prefix}.convs2.{i}"),
                channels,
                channels,
                kernel,
                1,
                1,
                1,
                true,
            )?);
            adain1.push(AdaIn1d::load(sd, &format!("{prefix}.adain1.{i}"))?);
            adain2.push(AdaIn1d::load(sd, &format!("{prefix}.adain2.{i}"))?);
            alpha1.push(
                take_weight(sd, &format!("{prefix}.alpha1.{i}"))
                    .map(|a| a.reshape(&[1, 1, channels as i32]))?,
            );
            alpha2.push(
                take_weight(sd, &format!("{prefix}.alpha2.{i}"))
                    .map(|a| a.reshape(&[1, 1, channels as i32]))?,
            );
        }
        Ok(Self {
            convs1,
            convs2,
            adain1,
            adain2,
            alpha1,
            alpha2,
        })
    }

    fn snake1d(x: &Array, alpha: &Array) -> Array {
        let sin_sq = ops::sin(&x.multiply(alpha)).square();
        x.add(&sin_sq.divide(alpha))
    }

    fn forward(&self, x: &Array, style: &Array) -> Result<Array> {
        let mut h = x.clone();
        for i in 0..self.convs1.len() {
            let xt = Self::snake1d(&self.adain1[i].forward(&h, style), &self.alpha1[i]);
            let xt = self.convs1[i].forward(&xt)?;
            let xt = Self::snake1d(&self.adain2[i].forward(&xt, style), &self.alpha2[i]);
            let xt = self.convs2[i].forward(&xt)?;
            h = h.add(&xt);
        }
        Ok(h)
    }
}

#[derive(Debug)]
struct DecoderVocoder {
    f0_conv: Conv1d,
    n_conv: Conv1d,
    asr_res: Conv1d,
    encode: AdainResBlk1d,
    decode: Vec<AdainResBlk1d>,
    source_l_linear: Linear,
    noise_convs: Vec<Conv1d>,
    noise_res: Vec<AdaResBlock>,
    ups: Vec<ConvTranspose1d>,
    resblocks: Vec<AdaResBlock>,
    conv_post: Conv1d,
    istft_cfg: IstftNetConfig,
    num_kernels: usize,
    sample_rate: usize,
    upsample_total: usize,
}

impl DecoderVocoder {
    fn load(sd: &mut StateDict, cfg: &KokoroConfig) -> Result<Self> {
        let hd = cfg.hidden_dim;
        let max_c = cfg.max_conv_dim;
        let f0_conv = load_conv1d(sd, "decoder.F0_conv", 1, 1, 3, 2, 1, 1, true)?;
        let n_conv = load_conv1d(sd, "decoder.N_conv", 1, 1, 3, 2, 1, 1, true)?;
        let asr_res = load_conv1d(sd, "decoder.asr_res.0", hd, 64, 1, 1, 1, 1, true)?;
        let encode = AdainResBlk1d::load(sd, "decoder.encode", hd + 2, max_c, 1)?;
        let decode = vec![
            AdainResBlk1d::load(sd, "decoder.decode.0", max_c + 64 + 2, max_c, 1)?,
            AdainResBlk1d::load(sd, "decoder.decode.1", max_c + 64 + 2, max_c, 1)?,
            AdainResBlk1d::load(sd, "decoder.decode.2", max_c + 64 + 2, max_c, 1)?,
            AdainResBlk1d::load(
                sd,
                "decoder.decode.3",
                max_c + 64 + 2,
                cfg.istftnet.upsample_initial_channel,
                2,
            )?,
        ];

        let ic = &cfg.istftnet;
        let source_l_linear = load_linear(sd, "decoder.generator.m_source.l_linear", true)?;

        let mut ups = Vec::with_capacity(ic.upsample_rates.len());
        let mut noise_convs = Vec::with_capacity(ic.upsample_rates.len());
        let mut noise_res = Vec::with_capacity(ic.upsample_rates.len());
        let mut resblocks = Vec::new();
        let num_kernels = ic.resblock_kernel_sizes.len();
        let post_n_fft = ic.gen_istft_n_fft;
        let upsample_total = ic.upsample_rates.iter().product::<usize>() * ic.gen_istft_hop_size;

        let mut c_cur = ic.upsample_initial_channel;
        let num_ups = ic.upsample_rates.len();
        for (i, (&rate, &kern)) in ic
            .upsample_rates
            .iter()
            .zip(&ic.upsample_kernel_sizes)
            .enumerate()
        {
            let next_c = c_cur / 2;
            let mut up = ConvTranspose1d::new(
                c_cur as i32,
                next_c as i32,
                kern as i32,
                rate as i32,
                ((kern - rate) / 2) as i32,
                true,
            )?;
            up.load_state(sd, &format!("decoder.generator.ups.{i}"))?;
            up.fuse();
            ups.push(up);

            let nc_stride = ic.upsample_rates[i + 1..].iter().product::<usize>();
            let nc_kern = if nc_stride > 1 { nc_stride * 2 } else { 1 };
            let mut nc = Conv1d::new(
                Conv1dConfig::new((post_n_fft + 2) as i32, next_c as i32, nc_kern as i32)
                    .stride(nc_stride as i32)
                    .padding(if nc_stride > 1 {
                        nc_stride.div_ceil(2)
                    } else {
                        0
                    } as i32)
                    .bias(true)
                    .weight_norm(false),
            )?;
            nc.load_state(sd, &format!("decoder.generator.noise_convs.{i}"))?;
            nc.fuse();
            noise_convs.push(nc);

            let nr_k = if i + 1 < num_ups { 7 } else { 11 };
            noise_res.push(AdaResBlock::load(
                sd,
                &format!("decoder.generator.noise_res.{i}"),
                next_c,
                nr_k,
                &[1, 3, 5],
            )?);

            for (j, (&rk, rd)) in ic
                .resblock_kernel_sizes
                .iter()
                .zip(&ic.resblock_dilation_sizes)
                .enumerate()
            {
                let rb_idx = i * num_kernels + j;
                resblocks.push(AdaResBlock::load(
                    sd,
                    &format!("decoder.generator.resblocks.{rb_idx}"),
                    next_c,
                    rk,
                    rd,
                )?);
            }
            c_cur = next_c;
        }

        let conv_post = load_conv1d(
            sd,
            "decoder.generator.conv_post",
            c_cur,
            post_n_fft + 2,
            7,
            1,
            1,
            1,
            true,
        )?;

        Ok(Self {
            f0_conv,
            n_conv,
            asr_res,
            encode,
            decode,
            source_l_linear,
            noise_convs,
            noise_res,
            ups,
            resblocks,
            conv_post,
            istft_cfg: ic.clone(),
            num_kernels,
            sample_rate: cfg.sample_rate,
            upsample_total,
        })
    }

    fn harmonic_source(&self, f0: &Array, target_len: usize) -> Array {
        let f0_eval = cast_f32(f0);
        f0_eval.eval();
        let f0_vals = f0_eval.as_slice::<f32>();
        let f0_len = f0_vals.len().max(1);
        let n_harmonics = self.source_l_linear.weight.value.dim(1) as usize;
        let sr = self.sample_rate as f64;

        let mut harmonics = vec![0.0f32; target_len * n_harmonics];
        let mut phase = vec![0.0f64; n_harmonics];
        for t in 0..target_len {
            let src_idx = (t * f0_len) / target_len.max(1);
            let freq = f0_vals[src_idx.min(f0_len - 1)].max(0.0) as f64;
            for h in 0..n_harmonics {
                let f_h = freq * ((h + 1) as f64);
                phase[h] = (phase[h] + 2.0 * std::f64::consts::PI * f_h / sr)
                    % (2.0 * std::f64::consts::PI);
                harmonics[t * n_harmonics + h] = (phase[h].sin() as f32) * 0.1;
            }
        }
        let h_arr = Array::from_f32_slice(&harmonics, &[1, target_len as i32, n_harmonics as i32]);
        let sine = ops::tanh(&self.source_l_linear.forward(&h_arr));
        let noise = random::normal(&[1, target_len as i32, 1], Dtype::Float32)
            .multiply(&Array::from_f32(0.003));
        sine.add(&noise)
    }

    fn istft_reconstruct(&self, spec_mag: &Array, spec_phase: &Array) -> Result<Array> {
        let n = self.istft_cfg.gen_istft_n_fft as i32;
        let hop = self.istft_cfg.gen_istft_hop_size as i32;
        let mag_f32 = cast_f32(spec_mag);
        let phase_f32 = cast_f32(spec_phase);
        let mag = ops::exp(&ops::minimum(&mag_f32, &Array::from_f32(11.5)));
        let phase = ops::sin(&phase_f32);
        let re = mag.multiply(&ops::cos(&phase)); // [1, frames, freqs]
        let im = mag.multiply(&phase); // [1, frames, freqs]

        let batch = re.dim(0);
        let frames = re.dim(1);
        let freqs = re.dim(2);
        // Pack [batch, freqs, frames] complex64 and reuse `pmetal_vocoder::audio::istft`
        // (fused Metal overlap-add kernel).
        let re_t = re.transpose_axes(&[0, 2, 1]);
        let im_t = im.transpose_axes(&[0, 2, 1]);
        let complex = ops::stack_axis(&[re_t, im_t], -1)
            .reshape(&[batch, freqs, frames * 2])
            .view(Dtype::Complex64);
        let stft_cfg = StftConfig {
            n_fft: n,
            hop_length: hop,
            win_length: Some(n),
            center: false,
            pad_mode: PadMode::Zeros,
            window: Window::Hann,
        };
        let out = istft(&complex, &stft_cfg, None)?;
        Ok(out.reshape(&[-1]))
    }

    fn forward(&self, asr: &Array, f0: &Array, n_amp: &Array, s_acoustic: &Array) -> Result<Array> {
        let f0_down = self.f0_conv.forward(&f0.reshape(&[1, -1, 1]))?;
        let n_down = self.n_conv.forward(&n_amp.reshape(&[1, -1, 1]))?;
        let mut x = ops::concatenate_axis(&[asr, &f0_down, &n_down], 2);
        x = self.encode.forward(&x, s_acoustic)?;
        let asr_r = self.asr_res.forward(asr)?;

        let mut f0_step = f0_down;
        let mut n_step = n_down;
        let mut res_step = asr_r;
        for (i, dec) in self.decode.iter().enumerate() {
            let cat = ops::concatenate_axis(&[&x, &res_step, &f0_step, &n_step], 2);
            x = dec.forward(&cat, s_acoustic)?;
            if dec.upsample_factor > 1 {
                f0_step = AdainResBlk1d::upsample_nearest_time(&f0_step, dec.upsample_factor);
                n_step = AdainResBlk1d::upsample_nearest_time(&n_step, dec.upsample_factor);
                res_step = AdainResBlk1d::upsample_nearest_time(&res_step, dec.upsample_factor);
            }
            if i == self.decode.len() - 1 {
                break;
            }
        }

        // Generator
        let t_enc = x.dim(1) as usize;
        let target_audio = t_enc * self.upsample_total;
        let har_source = self.harmonic_source(f0, target_audio);
        let n_bins = (self.istft_cfg.gen_istft_n_fft / 2 + 1) as i32;
        // Compute real windowed DFT/STFT magnitude & phase aligned with noise_convs[0].
        let har_frames = (target_audio / self.istft_cfg.gen_istft_hop_size.max(1)).max(1);
        let har_spec = compute_stft_mag_phase(
            &har_source,
            self.istft_cfg.gen_istft_n_fft,
            self.istft_cfg.gen_istft_hop_size,
            har_frames,
        );

        let mut gx = x;
        for i in 0..self.ups.len() {
            gx = leaky_relu(&gx, 0.1);
            gx = self.ups[i].forward(&gx)?;
            let x_src = self.noise_convs[i].forward(&har_spec)?;
            let mut xs = self.noise_res[i].forward(&x_src, s_acoustic)?;
            let min_len = gx.dim(1).min(xs.dim(1));
            if xs.dim(1) != min_len {
                xs = ops::slice_axis(&xs, 1, 0, min_len);
            }
            let gx_trim = if gx.dim(1) != min_len {
                ops::slice_axis(&gx, 1, 0, min_len)
            } else {
                gx
            };
            gx = gx_trim.add(&xs);

            let mut rb_sum: Option<Array> = None;
            for j in 0..self.num_kernels {
                let out = self.resblocks[i * self.num_kernels + j].forward(&gx, s_acoustic)?;
                rb_sum = Some(match rb_sum {
                    Some(acc) => acc.add(&out),
                    None => out,
                });
            }
            gx = rb_sum
                .expect("at least one resblock kernel")
                .divide(&Array::from_f32(self.num_kernels as f32));
        }

        gx = leaky_relu(&gx, 0.01);
        let spec_out = self.conv_post.forward(&gx)?;
        let mag = ops::slice_axis(&spec_out, 2, 0, n_bins);
        let phase = ops::slice_axis(&spec_out, 2, n_bins, 2 * n_bins);
        self.istft_reconstruct(&mag, &phase)
    }
}

/// Approximate `atan2(y, x)` in radians `[-π, π]` using pure MLX ops (max error < 1e-5 rad).
fn atan2_mlx(y: &Array, x: &Array) -> Array {
    let eps = Array::from_f32(1e-12);
    let zero = Array::from_f32(0.0);
    let pi = Array::from_f32(std::f32::consts::PI);
    let half_pi = Array::from_f32(std::f32::consts::FRAC_PI_2);

    let abs_x = ops::abs(x);
    let abs_y = ops::abs(y);
    let max_xy = ops::maximum(&ops::maximum(&abs_x, &abs_y), &eps);
    let min_xy = ops::minimum(&abs_x, &abs_y);
    let a = min_xy.divide(&max_xy);
    let s = a.square();

    // Minimax polynomial for atan(a) on [0, 1].
    let p = s
        .multiply(&Array::from_f32(-0.046_496_475))
        .add(&Array::from_f32(0.159_314_22))
        .multiply(&s)
        .add(&Array::from_f32(-0.327_622_76))
        .multiply(&s)
        .multiply(&a)
        .add(&a);

    let swapped = ops::greater(&abs_y, &abs_x);
    let r = ops::where_fn(&swapped, &half_pi.subtract(&p), &p);
    let neg_x = ops::less(x, &zero);
    let r = ops::where_fn(&neg_x, &pi.subtract(&r), &r);
    let neg_y = ops::less(y, &zero);
    ops::where_fn(&neg_y, &zero.subtract(&r), &r)
}

/// Real windowed STFT magnitude and phase `[1, target_frames, 2 * (n_fft / 2 + 1)]`,
/// reusing [`pmetal_vocoder::audio::stft`] (no CPU gather index buffers).
pub(crate) fn compute_stft_mag_phase(
    waveform: &Array,
    n_fft: usize,
    hop: usize,
    target_frames: usize,
) -> Array {
    let n = n_fft.max(2) as i32;
    let hop = hop.max(1) as i32;
    let frames = target_frames.max(1) as i32;
    let n_bins = n / 2 + 1;

    let mut flat = cast_f32(&waveform.reshape(&[-1]));
    let min_len = ((frames - 1) * hop + 1).max(n);
    if flat.dim(0) < min_len {
        flat = ops::pad(&flat, &[(0, min_len - flat.dim(0))], None, Some(0.0));
    }
    let stft_cfg = StftConfig {
        n_fft: n,
        hop_length: hop,
        win_length: Some(n),
        center: true,
        pad_mode: PadMode::Zeros,
        window: Window::Hann,
    };
    let spec = match stft(&flat, &stft_cfg) {
        Ok(s) => s,
        Err(_) => {
            return ops::zeros(&[1, frames, 2 * n_bins], Dtype::Float32);
        }
    };
    // Complex [n_bins, got_frames] -> [got_frames, n_bins, 2] float32.
    let got_frames = spec.dim(1);
    let ri = spec
        .view(Dtype::Float32)
        .reshape(&[n_bins, got_frames, 2])
        .transpose_axes(&[1, 0, 2]);
    let parts = ops::split(&ri, 2, -1);
    let re = parts[0].reshape(&[got_frames, n_bins]);
    let im = parts[1].reshape(&[got_frames, n_bins]);
    let mag = ops::sqrt(&re.square().add(&im.square()).add(&Array::from_f32(1e-12)));
    let phase = atan2_mlx(&im, &re);
    let mut combined = ops::concatenate_axis(&[&mag, &phase], 1); // [got_frames, 2 * n_bins]
    if got_frames > frames {
        combined = ops::slice_axis(&combined, 0, 0, frames);
    } else if got_frames < frames {
        combined = ops::pad(
            &combined,
            &[(0, frames - got_frames), (0, 0)],
            None,
            Some(0.0),
        );
    }
    combined.reshape(&[1, frames, 2 * n_bins])
}

/// Complete Kokoro-82M acoustic + vocoder synthesis graph.
#[derive(Debug)]
pub struct KokoroModel {
    pub(crate) config: KokoroConfig,
    bert: AlbertEncoder,
    text_encoder: TextEncoderBlock,
    predictor: ProsodyPredictor,
    decoder: DecoderVocoder,
}

impl KokoroModel {
    /// Load Kokoro weights from a flat `StateDict`.
    pub fn from_state_dict(config: KokoroConfig, mut sd: StateDict) -> Result<Self> {
        let bert = AlbertEncoder::load(&mut sd, &config.plbert, config.hidden_dim)?;
        let text_encoder = TextEncoderBlock::load(&mut sd, &config)?;
        let predictor = ProsodyPredictor::load(&mut sd, &config, config.n_layer)?;
        let decoder = DecoderVocoder::load(&mut sd, &config)?;
        Ok(Self {
            config,
            bert,
            text_encoder,
            predictor,
            decoder,
        })
    }

    /// Synthesize mono 24 kHz waveform samples from phoneme `token_ids` and a 256-d speaker `voice`.
    pub fn synthesize_ids(
        &self,
        token_ids: &[i32],
        voice_256: &[f32],
        speed: f32,
    ) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Ok(Vec::new());
        }
        let s_dim = self.config.style_dim as i32;
        if voice_256.len() < (2 * s_dim) as usize {
            return Err(SpeechError::Request(format!(
                "Kokoro voice embedding expected {} floats, got {}",
                2 * s_dim,
                voice_256.len()
            )));
        }
        let style = Array::from_f32_slice(&voice_256[..(2 * s_dim) as usize], &[1, 2 * s_dim]);
        let s_acoustic = ops::slice_axis(&style, 1, 0, s_dim);
        let s_prosody = ops::slice_axis(&style, 1, s_dim, 2 * s_dim);

        let ids = Array::from_slice(token_ids, &[1, token_ids.len() as i32]);
        let d_enc = self.bert.forward(&ids);
        let dur_hidden = self.predictor.encode_duration(&d_enc, &s_prosody);
        let durations = self.predictor.predict_durations(&dur_hidden, speed);

        let total_frames: usize = durations.iter().sum();
        let mut align_idx = Vec::with_capacity(total_frames);
        for (tok_i, &cnt) in durations.iter().enumerate() {
            for _ in 0..cnt {
                align_idx.push(tok_i as i32);
            }
        }
        let idx_arr = Array::from_slice(&align_idx, &[total_frames as i32]);

        let aligned_dur = dur_hidden.take_axis(&idx_arr, 1);
        let (f0, n_amp) = self
            .predictor
            .predict_f0_and_noise(&aligned_dur, &s_prosody)?;

        let t_enc = self.text_encoder.forward(&ids)?;
        let aligned_asr = t_enc.take_axis(&idx_arr, 1);

        let pcm = cast_f32(
            &self
                .decoder
                .forward(&aligned_asr, &f0, &n_amp, &s_acoustic)?,
        );
        pcm.eval();
        Ok(pcm.as_slice::<f32>().to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_mag_phase_peaks_at_sine_frequency_bin() {
        let n_fft = 64usize;
        let hop = 16usize;
        let target_bin = 7usize;
        let samples = 256usize;
        let wave_vec: Vec<f32> = (0..samples)
            .map(|t| {
                (2.0 * std::f64::consts::PI * (target_bin as f64) * (t as f64) / (n_fft as f64))
                    .sin() as f32
            })
            .collect();
        let wave = Array::from_f32_slice(&wave_vec, &[1, samples as i32, 1]);
        let frames = samples / hop;
        let spec = compute_stft_mag_phase(&wave, n_fft, hop, frames);
        spec.eval();
        let n_bins = n_fft / 2 + 1;
        assert_eq!(spec.shape(), &[1, frames as i32, (2 * n_bins) as i32]);

        let mid_frame = ops::slice_axis(&spec, 1, (frames / 2) as i32, (frames / 2 + 1) as i32);
        let mag = ops::slice_axis(&mid_frame, 2, 0, n_bins as i32).reshape(&[n_bins as i32]);
        let phase = ops::slice_axis(&mid_frame, 2, n_bins as i32, (2 * n_bins) as i32)
            .reshape(&[n_bins as i32]);
        mag.eval();
        phase.eval();
        let mag_vals = mag.as_slice::<f32>();
        let (peak_bin, _) = mag_vals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert_eq!(peak_bin, target_bin, "STFT peak bin should match sine tone");
        // Phase values must be finite and within [-pi, pi].
        for &p in phase.as_slice::<f32>() {
            assert!(p.is_finite() && p.abs() <= std::f32::consts::PI + 1e-4);
        }
    }

    #[test]
    fn take_weight_preserves_bf16_and_compiled_lstm_matches_eager() {
        let mut map = std::collections::HashMap::new();
        let bf16 = Array::ones(&[4, 4], Dtype::Bfloat16.as_i32());
        map.insert("w".to_string(), bf16);
        let mut sd = StateDict::new(map);
        let loaded = take_weight(&mut sd, "w").unwrap();
        assert_eq!(loaded.dtype(), Dtype::Bfloat16);

        let in_f = 4i32;
        let h_f = 3i32;
        let mut lmap = std::collections::HashMap::new();
        let w_ih = Array::from_f32_slice(
            &(0..(4 * h_f * in_f))
                .map(|i| ((i as f32) * 0.13).sin() * 0.2)
                .collect::<Vec<_>>(),
            &[4 * h_f, in_f],
        );
        let w_hh = Array::from_f32_slice(
            &(0..(4 * h_f * h_f))
                .map(|i| ((i as f32) * 0.17).cos() * 0.2)
                .collect::<Vec<_>>(),
            &[4 * h_f, h_f],
        );
        let b_ih = Array::from_f32_slice(&vec![0.05f32; (4 * h_f) as usize], &[4 * h_f]);
        let b_hh = Array::from_f32_slice(&vec![-0.02f32; (4 * h_f) as usize], &[4 * h_f]);
        lmap.insert("lstm.weight_ih_l0".into(), w_ih.clone());
        lmap.insert("lstm.weight_hh_l0".into(), w_hh.clone());
        lmap.insert("lstm.bias_ih_l0".into(), b_ih.clone());
        lmap.insert("lstm.bias_hh_l0".into(), b_hh.clone());

        let layer = LstmLayer::load(&mut StateDict::new(lmap), "lstm", 0, false).unwrap();
        let x = Array::from_f32_slice(
            &(0..(2 * 5 * in_f))
                .map(|i| ((i as f32) * 0.3).sin())
                .collect::<Vec<_>>(),
            &[2, 5, in_f],
        );
        let y_compiled = layer.forward(&x);
        y_compiled.eval();

        // Reference eager forward.
        let x_proj = x
            .matmul(&w_ih.transpose_axes(&[1, 0]))
            .add(&b_ih)
            .add(&b_hh);
        let mut h = Array::zeros(&[2, h_f], Dtype::Float32.as_i32());
        let mut c = Array::zeros(&[2, h_f], Dtype::Float32.as_i32());
        let mut outs = Vec::new();
        for t in 0..5 {
            let xt = ops::slice_axis(&x_proj, 1, t, t + 1).reshape(&[2, 4 * h_f]);
            let (nh, nc) = LstmLayer::lstm_step_eager(&xt, &h, &c, &w_hh.transpose_axes(&[1, 0]));
            h = nh;
            c = nc;
            outs.push(h.reshape(&[2, 1, h_f]));
        }
        let refs: Vec<&Array> = outs.iter().collect();
        let y_eager = ops::concatenate_axis(&refs, 1);
        y_eager.eval();
        for (&a, &b) in y_compiled
            .as_slice::<f32>()
            .iter()
            .zip(y_eager.as_slice::<f32>())
        {
            assert!((a - b).abs() < 1e-5, "compiled {a} vs eager {b}");
        }
    }
}
