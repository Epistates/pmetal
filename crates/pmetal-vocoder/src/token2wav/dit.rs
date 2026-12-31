//! 16-layer Causal Diffusion Transformer (`DiT`) estimator for StepAudio2 / CosyVoice2.
//!
//! Matches `mlx_audio/codec/models/stepaudio2/decoder_dit.py` verbatim:
//! - Input channel concat order: `[x (80), mu (80), spks (80), cond (80)]`.
//! - 9-way `adaLN_modulation` split order:
//!   `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, shift_conv, scale_conv, gate_conv)`.
//! - Block execution order: Attention (`norm1`) -> CausalConv (`norm3`) -> MLP (`norm2`).

use std::collections::HashMap;

use pmetal_runtime::compat::{Array, Dtype, Param, nn, ops};

use crate::error::{Result, VocoderError};

fn modulate(x: &Array, shift: &Array, scale: &Array) -> Array {
    let one = Array::from_f32(1.0).as_dtype(x.dtype());
    x.multiply(&one.add(scale)).add(shift)
}

fn mish(x: &Array) -> Array {
    x.multiply(&ops::tanh(&nn::softplus(x)))
}

#[derive(Debug)]
struct TimestepEmbedder {
    mlp_0: nn::Linear,
    mlp_2: nn::Linear,
    freq_dim: usize,
    scale: f32,
}

impl TimestepEmbedder {
    fn timestep_embedding(t: &Array, dim: usize) -> Array {
        let half = dim / 2;
        let ln_max = -(10_000.0f32.ln());
        let freqs: Vec<f32> = (0..half)
            .map(|i| (ln_max * i as f32 / half as f32).exp())
            .collect();
        let freqs_arr = Array::from_f32_slice(&freqs, &[1, half as i32]);
        let args = ops::expand_dims(&t.as_dtype(Dtype::Float32), -1).multiply(&freqs_arr);
        ops::concatenate_axis(&[&ops::cos(&args), &ops::sin(&args)], -1)
    }
}

#[derive(Debug)]
struct DitAttention {
    to_q: nn::Linear,
    to_k: nn::Linear,
    to_v: nn::Linear,
    q_norm: nn::LayerNorm,
    k_norm: nn::LayerNorm,
    proj: nn::Linear,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl DitAttention {
    fn to_heads(&self, x: &Array) -> Array {
        let (b, t) = (x.dim(0), x.dim(1));
        x.reshape(&[b, t, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3])
    }

    fn forward(&self, x: &Array, attn_mask: Option<&Array>) -> Array {
        let (b, t) = (x.dim(0), x.dim(1));
        let q = self.q_norm.forward(&self.to_heads(&self.to_q.forward(x)));
        let k = self.k_norm.forward(&self.to_heads(&self.to_k.forward(x)));
        let v = self.to_heads(&self.to_v.forward(x));
        let out = q
            .sdpa_with_mask(&k, &v, self.scale, attn_mask)
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, t, self.num_heads * self.head_dim]);
        self.proj.forward(&out)
    }
}

#[derive(Debug)]
struct CausalConvBlock {
    conv1_w: Array,
    conv1_b: Array,
    norm: nn::LayerNorm,
    conv2_w: Array,
    conv2_b: Array,
    pad_left: i32,
}

impl CausalConvBlock {
    fn forward(&self, x: &Array) -> Array {
        let h = ops::pad(x, &[(0, 0), (self.pad_left, 0), (0, 0)], None, None);
        let h = ops::conv1d(&h, &self.conv1_w, 1, 0, 1, 1).add(&self.conv1_b);
        let h = mish(&self.norm.forward(&h));
        let h = ops::pad(&h, &[(0, 0), (self.pad_left, 0), (0, 0)], None, None);
        ops::conv1d(&h, &self.conv2_w, 1, 0, 1, 1).add(&self.conv2_b)
    }
}

#[derive(Debug)]
struct DitBlock {
    attn: DitAttention,
    mlp_fc1: nn::Linear,
    mlp_fc2: nn::Linear,
    conv: CausalConvBlock,
    ada_ln: nn::Linear,
}

impl DitBlock {
    fn forward(&self, x: &Array, c: &Array, attn_mask: Option<&Array>) -> Array {
        let mod_v = self.ada_ln.forward(&nn::silu(c));
        let parts = ops::split(&mod_v, 9, -1);
        let (shift_msa, scale_msa, gate_msa) = (&parts[0], &parts[1], &parts[2]);
        let (shift_mlp, scale_mlp, gate_mlp) = (&parts[3], &parts[4], &parts[5]);
        let (shift_conv, scale_conv, gate_conv) = (&parts[6], &parts[7], &parts[8]);

        let h_attn = self.attn.forward(
            &modulate(&x.layer_norm(None, None, 1e-6), shift_msa, scale_msa),
            attn_mask,
        );
        let x = x.add(&gate_msa.multiply(&h_attn));

        let h_conv = self.conv.forward(&modulate(
            &x.layer_norm(None, None, 1e-6),
            shift_conv,
            scale_conv,
        ));
        let x = x.add(&gate_conv.multiply(&h_conv));

        let h_mlp_in = modulate(&x.layer_norm(None, None, 1e-6), shift_mlp, scale_mlp);
        let h_mlp = self
            .mlp_fc2
            .forward(&nn::gelu_tanh_approximate(&self.mlp_fc1.forward(&h_mlp_in)));
        x.add(&gate_mlp.multiply(&h_mlp))
    }
}

/// 16-layer Causal Diffusion Transformer estimator loaded from `flow.pt`.
#[derive(Debug)]
pub struct DiT {
    t_embedder: TimestepEmbedder,
    in_proj: nn::Linear,
    blocks: Vec<DitBlock>,
    final_ada_ln: nn::Linear,
    final_linear: nn::Linear,
    /// Compute dtype (`Bfloat16` or `Float32`).
    dtype: Dtype,
    /// Output mel channels (`80`).
    pub out_channels: usize,
}

impl DiT {
    /// Construct from a `flow.pt` weight map in `Float32` (weights consumed).
    pub fn from_weights(map: &mut HashMap<String, Array>) -> Result<Self> {
        Self::from_weights_dtype(map, Dtype::Float32)
    }

    /// Construct from a `flow.pt` weight map cast to `dtype` (weights consumed).
    pub fn from_weights_dtype(map: &mut HashMap<String, Array>, dtype: Dtype) -> Result<Self> {
        let take = |m: &mut HashMap<String, Array>, k: &str| -> Result<Array> {
            let a = m
                .remove(k)
                .ok_or_else(|| VocoderError::WeightLoad(format!("DiT missing `{k}`")))?;
            let a = if a.dtype() == dtype {
                a
            } else {
                a.as_dtype(dtype)
            };
            a.eval();
            Ok(a)
        };
        let load_linear = |m: &mut HashMap<String, Array>, p: &str| -> Result<nn::Linear> {
            let w = take(m, &format!("{p}.weight"))?;
            let b = take(m, &format!("{p}.bias"))?;
            Ok(nn::Linear::from_weight(w, Some(b)))
        };
        let load_ln = |m: &mut HashMap<String, Array>, p: &str| -> Result<nn::LayerNorm> {
            let w = take(m, &format!("{p}.weight"))?;
            let b = take(m, &format!("{p}.bias"))?;
            let mut ln = nn::LayerNormBuilder::new(w.dim(0)).eps(1e-5).build()?;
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

        let t_embedder = TimestepEmbedder {
            mlp_0: load_linear(map, "decoder.estimator.t_embedder.mlp.0")?,
            mlp_2: load_linear(map, "decoder.estimator.t_embedder.mlp.2")?,
            freq_dim: 256,
            scale: 1000.0,
        };
        let in_proj = load_linear(map, "decoder.estimator.in_proj")?;

        let mut blocks = Vec::with_capacity(16);
        for i in 0..16 {
            let p = format!("decoder.estimator.blocks.{i}");
            let (c1w, c1b) = load_conv(map, &format!("{p}.conv.block.1"))?;
            let (c2w, c2b) = load_conv(map, &format!("{p}.conv.block.6"))?;
            blocks.push(DitBlock {
                attn: DitAttention {
                    to_q: load_linear(map, &format!("{p}.attn.to_q"))?,
                    to_k: load_linear(map, &format!("{p}.attn.to_k"))?,
                    to_v: load_linear(map, &format!("{p}.attn.to_v"))?,
                    q_norm: load_ln(map, &format!("{p}.attn.q_norm"))?,
                    k_norm: load_ln(map, &format!("{p}.attn.k_norm"))?,
                    proj: load_linear(map, &format!("{p}.attn.proj"))?,
                    num_heads: 8,
                    head_dim: 64,
                    scale: 64.0f32.powf(-0.5),
                },
                mlp_fc1: load_linear(map, &format!("{p}.mlp.fc1"))?,
                mlp_fc2: load_linear(map, &format!("{p}.mlp.fc2"))?,
                conv: CausalConvBlock {
                    conv1_w: c1w,
                    conv1_b: c1b,
                    norm: load_ln(map, &format!("{p}.conv.block.3"))?,
                    conv2_w: c2w,
                    conv2_b: c2b,
                    pad_left: 2,
                },
                ada_ln: load_linear(map, &format!("{p}.adaLN_modulation.1"))?,
            });
        }

        let final_ada_ln = load_linear(map, "decoder.estimator.final_layer.adaLN_modulation.1")?;
        let final_linear = load_linear(map, "decoder.estimator.final_layer.linear")?;
        Ok(Self {
            t_embedder,
            in_proj,
            blocks,
            final_ada_ln,
            final_linear,
            dtype,
            out_channels: 80,
        })
    }

    /// Predict flow velocity field `[B, 80, T]` (always returned as `Float32`
    /// for accurate Euler ODE accumulation).
    ///
    /// Inputs:
    /// - `x`, `mu`, `cond`: `[B, 80, T]`
    /// - `mask`: `[B, 1, T]`
    /// - `t`: `[B]`
    /// - `spks`: `[B, 80]`
    pub fn forward(
        &self,
        x: &Array,
        mask: &Array,
        mu: &Array,
        t: &Array,
        spks: &Array,
        cond: &Array,
    ) -> Array {
        let x_d = x.as_dtype(self.dtype);
        let mu_d = mu.as_dtype(self.dtype);
        let spks_d = spks.as_dtype(self.dtype);
        let cond_d = cond.as_dtype(self.dtype);
        let t_emb_f32 = TimestepEmbedder::timestep_embedding(
            &t.multiply(&Array::from_f32(self.t_embedder.scale)),
            self.t_embedder.freq_dim,
        );
        let t_emb_in = t_emb_f32.as_dtype(self.dtype);
        let t_emb = ops::expand_dims(
            &self
                .t_embedder
                .mlp_2
                .forward(&nn::silu(&self.t_embedder.mlp_0.forward(&t_emb_in))),
            1,
        ); // [B, 1, 512]
        let seq_len = x_d.dim(2);
        let spks_b = ops::broadcast_to(
            &ops::expand_dims(&spks_d, -1),
            &[spks_d.dim(0), spks_d.dim(1), seq_len],
        );
        // Build one additive float mask shared across all 16 DiT FlashAttention layers.
        let keep = ops::expand_dims(mask, 1).as_dtype(Dtype::Bool);
        let zero = Array::from_f32(0.0).as_dtype(self.dtype);
        let neg_inf = Array::from_f32(-1e9).as_dtype(self.dtype);
        let attn_mask = ops::where_fn(&keep, &zero, &neg_inf);
        // Exact StepAudio2 concat order: [x, mu, spks, cond].
        let cat = ops::concatenate_axis(&[&x_d, &mu_d, &spks_b, &cond_d], 1);
        let mut h = self.in_proj.forward(&cat.transpose_axes(&[0, 2, 1]));
        for block in &self.blocks {
            h = block.forward(&h, &t_emb, Some(&attn_mask));
        }
        let fm = self.final_ada_ln.forward(&nn::silu(&t_emb));
        let fparts = ops::split(&fm, 2, -1);
        let out = self.final_linear.forward(&modulate(
            &h.layer_norm(None, None, 1e-6),
            &fparts[0],
            &fparts[1],
        ));
        out.transpose_axes(&[0, 2, 1]).as_dtype(Dtype::Float32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestep_embedding_shape_and_finiteness() {
        let t = Array::from_f32_slice(&[0.0, 500.0], &[2]);
        let emb = TimestepEmbedder::timestep_embedding(&t, 256);
        emb.eval();
        assert_eq!(emb.shape(), &[2, 256]);
        let vals = emb.as_slice::<f32>();
        assert!(vals.iter().all(|v| v.is_finite()));
        // At t = 0: cos(0)=1 for first 128, sin(0)=0 for next 128.
        assert!((vals[0] - 1.0).abs() < 1e-6);
        assert!(vals[128].abs() < 1e-6);
    }
}
