//! `UpsampleConformerEncoderV2` for StepAudio2 / CosyVoice2 Token2Wav.
//!
//! Matches `mlx_audio/codec/models/stepaudio2/upsample_encoder_v2.py` and
//! `mlx_audio/tts/models/chatterbox/s3gen/transformer/*`.

use std::collections::HashMap;

use pmetal_runtime::compat::{Array, Dtype, Param, nn, ops};

use crate::error::{Result, VocoderError};

/// Precompute ESPnet bidirectional relative positional encodings `[1, 2*max_len - 1, d_model]`,
/// ordered `[+(max_len-1), ..., +1, 0, -1, ..., -(max_len-1)]`.
pub fn espnet_rel_pe(d_model: usize, max_len: usize) -> Array {
    let half = d_model / 2;
    let scale = -(10_000.0f64.ln() / d_model as f64);
    let div_term: Vec<f64> = (0..half).map(|i| ((2 * i) as f64 * scale).exp()).collect();
    let total = 2 * max_len - 1;
    let mut out = vec![0.0f32; total * d_model];
    for idx in 0..total {
        // Position offsets: +(max_len-1) down to -(max_len-1).
        let pos = (max_len as isize - 1 - idx as isize) as f64;
        let row = &mut out[idx * d_model..(idx + 1) * d_model];
        for (i, &dt) in div_term.iter().enumerate() {
            let arg = pos * dt;
            row[2 * i] = arg.sin() as f32;
            row[2 * i + 1] = arg.cos() as f32;
        }
    }
    Array::from_f32_slice(&out, &[1, total as i32, d_model as i32])
}

fn slice_rel_pe(pe: &Array, size: usize, d_model: usize) -> Array {
    let needed = 2 * size - 1;
    let pe_full = if pe.dim(1) as usize >= needed {
        pe.clone()
    } else {
        espnet_rel_pe(d_model, size)
    };
    let center = pe_full.dim(1) / 2;
    let start = center - size as i32 + 1;
    let end = center + size as i32;
    ops::slice_axis(&pe_full, 1, start, end)
}

#[derive(Debug)]
struct LinearNoSubsampling {
    linear: nn::Linear,
    norm: nn::LayerNorm,
    d_model: usize,
    xscale: f32,
    pe: Array,
}

impl LinearNoSubsampling {
    fn forward(&self, x: &Array) -> (Array, Array) {
        let t = x.dim(1) as usize;
        let h = self.norm.forward(&self.linear.forward(x));
        let h = h.multiply(&Array::from_f32(self.xscale));
        let pos_emb = slice_rel_pe(&self.pe, t, self.d_model);
        (h, pos_emb)
    }
}

#[derive(Debug)]
struct PreLookaheadLayer {
    conv1_w: Array,
    conv1_b: Array,
    conv2_w: Array,
    conv2_b: Array,
    pre_lookahead_len: i32,
}

impl PreLookaheadLayer {
    /// Input `[B, T, C]`, optional future `context` `[B, pre_lookahead_len, C]`.
    fn forward(&self, x: &Array, context: Option<&Array>) -> Array {
        let padded = match context {
            Some(ctx) if ctx.dim(1) > 0 => {
                let c = ctx.dim(1);
                let mut h = ops::concatenate_axis(&[x, ctx], 1);
                if c < self.pre_lookahead_len {
                    h = ops::pad(
                        &h,
                        &[(0, 0), (0, self.pre_lookahead_len - c), (0, 0)],
                        None,
                        None,
                    );
                }
                h
            }
            _ => ops::pad(
                x,
                &[(0, 0), (0, self.pre_lookahead_len), (0, 0)],
                None,
                None,
            ),
        };
        let h = nn::leaky_relu(
            &ops::conv1d(&padded, &self.conv1_w, 1, 0, 1, 1).add(&self.conv1_b),
            0.01,
        );
        let h = ops::pad(&h, &[(0, 0), (2, 0), (0, 0)], None, None);
        let h = ops::conv1d(&h, &self.conv2_w, 1, 0, 1, 1).add(&self.conv2_b);
        x.add(&h)
    }
}

#[derive(Debug)]
struct RelPosMha {
    linear_q: nn::Linear,
    linear_k: nn::Linear,
    linear_v: nn::Linear,
    linear_out: nn::Linear,
    linear_pos: nn::Linear,
    pos_bias_u: Array, // [h, d_k]
    pos_bias_v: Array, // [h, d_k]
    num_heads: i32,
    head_dim: i32,
    inv_sqrt_dk: f32,
}

impl RelPosMha {
    fn rel_shift(x: &Array) -> Array {
        let (b, h, t1, t2) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
        let padded = ops::pad(x, &[(0, 0), (0, 0), (0, 0), (1, 0)], None, None);
        let reshaped = padded.reshape(&[b, h, t2 + 1, t1]);
        let sliced = ops::slice_axis(&reshaped, 2, 1, t2 + 1).reshape(&[b, h, t1, t2]);
        ops::slice_axis(&sliced, 3, 0, t2 / 2 + 1)
    }

    fn forward(&self, x: &Array, pos_emb: &Array, mask: Option<&Array>) -> Array {
        let (b, t) = (x.dim(0), x.dim(1));
        let q = self
            .linear_q
            .forward(x)
            .reshape(&[b, t, self.num_heads, self.head_dim]);
        let k = self
            .linear_k
            .forward(x)
            .reshape(&[b, t, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .linear_v
            .forward(x)
            .reshape(&[b, t, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        let p = self
            .linear_pos
            .forward(pos_emb)
            .reshape(&[pos_emb.dim(0), -1, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        let qu = q.add(&self.pos_bias_u).transpose_axes(&[0, 2, 1, 3]);
        let qv = q.add(&self.pos_bias_v).transpose_axes(&[0, 2, 1, 3]);

        let ac = qu.matmul(&k.transpose_axes(&[0, 1, 3, 2]));
        let mut bd = qv.matmul(&p.transpose_axes(&[0, 1, 3, 2]));
        if ac.shape() != bd.shape() {
            bd = Self::rel_shift(&bd);
        }
        let mut scores = ac.add(&bd).multiply(&Array::from_f32(self.inv_sqrt_dk));
        if let Some(m) = mask {
            // m: [B, 1, T] or [B, T, T] boolean/float where nonzero keeps.
            let m4 = if m.ndim() == 3 {
                ops::expand_dims(m, 1)
            } else {
                m.clone()
            };
            let keep = m4.as_dtype(Dtype::Bool);
            scores = ops::where_fn(&keep, &scores, &Array::from_f32(f32::NEG_INFINITY));
        }
        let mut attn = ops::softmax_axis(&scores, -1);
        if let Some(m) = mask {
            let m4 = if m.ndim() == 3 {
                ops::expand_dims(m, 1)
            } else {
                m.clone()
            };
            let keep = m4.as_dtype(Dtype::Bool);
            attn = ops::where_fn(&keep, &attn, &Array::from_f32(0.0));
        }
        let out = attn.matmul(&v).transpose_axes(&[0, 2, 1, 3]).reshape(&[
            b,
            t,
            self.num_heads * self.head_dim,
        ]);
        self.linear_out.forward(&out)
    }
}

#[derive(Debug)]
struct ConformerBlock {
    norm_mha: nn::LayerNorm,
    attn: RelPosMha,
    norm_ff: nn::LayerNorm,
    w_1: nn::Linear,
    w_2: nn::Linear,
}

impl ConformerBlock {
    fn forward(&self, x: &Array, pos_emb: &Array, mask: Option<&Array>) -> Array {
        let x = x.add(&self.attn.forward(&self.norm_mha.forward(x), pos_emb, mask));
        let f = self.norm_ff.forward(&x);
        let f = self.w_2.forward(&nn::silu(&self.w_1.forward(&f)));
        x.add(&f)
    }
}

#[derive(Debug)]
struct Upsample1d {
    conv_w: Array,
    conv_b: Array,
    stride: i32,
}

impl Upsample1d {
    /// Input `[B, T, C]` -> output `[B, T * stride, C]`.
    fn forward(&self, x: &Array) -> Array {
        let rep = ops::repeat_axis(x.clone(), self.stride, 1);
        let padded = ops::pad(&rep, &[(0, 0), (self.stride * 2, 0), (0, 0)], None, None);
        ops::conv1d(&padded, &self.conv_w, 1, 0, 1, 1).add(&self.conv_b)
    }
}

/// 6+4 block `UpsampleConformerEncoderV2` matching `flow.pt`.
#[derive(Debug)]
pub struct UpsampleConformerEncoderV2 {
    embed: LinearNoSubsampling,
    pre_lookahead: PreLookaheadLayer,
    encoders: Vec<ConformerBlock>,
    up_layer: Upsample1d,
    up_embed: LinearNoSubsampling,
    up_encoders: Vec<ConformerBlock>,
    after_norm: nn::LayerNorm,
    /// Pre-lookahead token count (`3`).
    pub pre_lookahead_len: usize,
    /// Temporal upsampling factor (`2`).
    pub up_stride: usize,
    dtype: Dtype,
}

impl UpsampleConformerEncoderV2 {
    /// Construct from a sanitized `flow.pt` weight map in `Float32` (weights consumed).
    pub fn from_weights(map: &mut HashMap<String, Array>) -> Result<Self> {
        Self::from_weights_dtype(map, Dtype::Float32)
    }

    /// Construct from a sanitized `flow.pt` weight map cast to `dtype` (weights consumed).
    pub fn from_weights_dtype(map: &mut HashMap<String, Array>, dtype: Dtype) -> Result<Self> {
        let d_model = 512usize;
        let num_heads = 8i32;
        let head_dim = 64i32;
        let take = |m: &mut HashMap<String, Array>, k: &str| -> Result<Array> {
            let a = m
                .remove(k)
                .ok_or_else(|| VocoderError::WeightLoad(format!("flow encoder missing `{k}`")))?;
            let a = if a.dtype() == dtype {
                a
            } else {
                a.as_dtype(dtype)
            };
            a.eval();
            Ok(a)
        };
        let load_linear =
            |m: &mut HashMap<String, Array>, p: &str, bias: bool| -> Result<nn::Linear> {
                let w = take(m, &format!("{p}.weight"))?;
                let b = if bias {
                    Some(take(m, &format!("{p}.bias"))?)
                } else {
                    None
                };
                Ok(nn::Linear::from_weight(w, b))
            };
        let load_ln =
            |m: &mut HashMap<String, Array>, p: &str, eps: f32| -> Result<nn::LayerNorm> {
                let w = take(m, &format!("{p}.weight"))?;
                let b = take(m, &format!("{p}.bias"))?;
                let mut ln = nn::LayerNormBuilder::new(w.dim(0)).eps(eps).build()?;
                ln.weight = Param::new(Some(w));
                ln.bias = Param::new(Some(b));
                Ok(ln)
            };
        let load_conv = |m: &mut HashMap<String, Array>, p: &str| -> Result<(Array, Array)> {
            let w = take(m, &format!("{p}.weight"))?.transpose_axes(&[0, 2, 1]);
            w.eval();
            let b = take(m, &format!("{p}.bias"))?;
            Ok((w, b))
        };
        let load_block = |m: &mut HashMap<String, Array>, p: &str| -> Result<ConformerBlock> {
            let attn = RelPosMha {
                linear_q: load_linear(m, &format!("{p}.self_attn.linear_q"), true)?,
                linear_k: load_linear(m, &format!("{p}.self_attn.linear_k"), true)?,
                linear_v: load_linear(m, &format!("{p}.self_attn.linear_v"), true)?,
                linear_out: load_linear(m, &format!("{p}.self_attn.linear_out"), true)?,
                linear_pos: load_linear(m, &format!("{p}.self_attn.linear_pos"), false)?,
                pos_bias_u: take(m, &format!("{p}.self_attn.pos_bias_u"))?,
                pos_bias_v: take(m, &format!("{p}.self_attn.pos_bias_v"))?,
                num_heads,
                head_dim,
                inv_sqrt_dk: (head_dim as f32).powf(-0.5),
            };
            Ok(ConformerBlock {
                norm_mha: load_ln(m, &format!("{p}.norm_mha"), 1e-12)?,
                attn,
                norm_ff: load_ln(m, &format!("{p}.norm_ff"), 1e-12)?,
                w_1: load_linear(m, &format!("{p}.feed_forward.w_1"), true)?,
                w_2: load_linear(m, &format!("{p}.feed_forward.w_2"), true)?,
            })
        };

        let pe = espnet_rel_pe(d_model, 5000).as_dtype(dtype);
        pe.eval();
        let up_pe = espnet_rel_pe(d_model, 5000).as_dtype(dtype);
        up_pe.eval();

        let embed = LinearNoSubsampling {
            linear: load_linear(map, "encoder.embed.out.0", true)?,
            norm: load_ln(map, "encoder.embed.out.1", 1e-5)?,
            d_model,
            xscale: (d_model as f32).sqrt(),
            pe,
        };
        let (c1w, c1b) = load_conv(map, "encoder.pre_lookahead_layer.conv1")?;
        let (c2w, c2b) = load_conv(map, "encoder.pre_lookahead_layer.conv2")?;
        let pre_lookahead = PreLookaheadLayer {
            conv1_w: c1w,
            conv1_b: c1b,
            conv2_w: c2w,
            conv2_b: c2b,
            pre_lookahead_len: 3,
        };
        let mut encoders = Vec::with_capacity(6);
        for i in 0..6 {
            encoders.push(load_block(map, &format!("encoder.encoders.{i}"))?);
        }
        let (uw, ub) = load_conv(map, "encoder.up_layer.conv")?;
        let up_layer = Upsample1d {
            conv_w: uw,
            conv_b: ub,
            stride: 2,
        };
        let up_embed = LinearNoSubsampling {
            linear: load_linear(map, "encoder.up_embed.out.0", true)?,
            norm: load_ln(map, "encoder.up_embed.out.1", 1e-5)?,
            d_model,
            xscale: (d_model as f32).sqrt(),
            pe: up_pe,
        };
        let mut up_encoders = Vec::with_capacity(4);
        for i in 0..4 {
            up_encoders.push(load_block(map, &format!("encoder.up_encoders.{i}"))?);
        }
        let after_norm = load_ln(map, "encoder.after_norm", 1e-5)?;

        Ok(Self {
            embed,
            pre_lookahead,
            encoders,
            up_layer,
            up_embed,
            up_encoders,
            after_norm,
            pre_lookahead_len: 3,
            up_stride: 2,
            dtype,
        })
    }

    /// Forward `[B, T, 512]` -> `[B, T * 2, 512]` with optional future lookahead `context`
    /// and optional streaming `chunk_size`.
    pub fn forward(&self, xs: &Array, context: Option<&Array>, chunk_size: Option<usize>) -> Array {
        let xs = xs.as_dtype(self.dtype);
        let (mut h, pos_emb) = self.embed.forward(&xs);
        let ctx_emb = context.map(|c| self.embed.forward(&c.as_dtype(self.dtype)).0);
        h = self.pre_lookahead.forward(&h, ctx_emb.as_ref());
        let t1 = h.dim(1) as usize;
        let mask1 = chunk_size
            .filter(|&c| c > 0)
            .map(|c| chunk_mask(t1, c, self.dtype));
        for layer in &self.encoders {
            h = layer.forward(&h, &pos_emb, mask1.as_ref());
        }
        h = self.up_layer.forward(&h);
        let (mut h, up_pos_emb) = self.up_embed.forward(&h);
        let t2 = h.dim(1) as usize;
        let mask2 = chunk_size
            .filter(|&c| c > 0)
            .map(|c| chunk_mask(t2, c * self.up_stride, self.dtype));
        for layer in &self.up_encoders {
            h = layer.forward(&h, &up_pos_emb, mask2.as_ref());
        }
        self.after_norm.forward(&h)
    }
}

fn chunk_mask(size: usize, chunk_size: usize, dtype: Dtype) -> Array {
    let cs = chunk_size.max(1);
    let mut vals = vec![0.0f32; size * size];
    for i in 0..size {
        let end = ((i / cs + 1) * cs).min(size);
        for j in 0..end {
            vals[i * size + j] = 1.0;
        }
    }
    Array::from_f32_slice(&vals, &[1, size as i32, size as i32]).as_dtype(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn espnet_pe_center_symmetry() {
        let pe = espnet_rel_pe(16, 4);
        pe.eval();
        assert_eq!(pe.shape(), &[1, 7, 16]);
        let s = pe.as_slice::<f32>();
        // Center row index 3 corresponds to position 0: sin(0)=0, cos(0)=1.
        for i in 0..8 {
            assert!(s[3 * 16 + 2 * i].abs() < 1e-6);
            assert!((s[3 * 16 + 2 * i + 1] - 1.0).abs() < 1e-6);
        }
        // Anti-symmetry of sine for +1 (row 2) vs -1 (row 4).
        for i in 0..8 {
            assert!((s[2 * 16 + 2 * i] + s[4 * 16 + 2 * i]).abs() < 1e-6);
        }
    }
}
