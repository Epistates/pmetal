//! Native MLX LTX-Video 3D RoPE DiT (`LtxTransformer3D`) and Causal 3D VideoVAE (`LtxVae3D`).

use std::collections::HashMap;
use std::path::Path;

use pmetal_image::QuantizationMode;
use pmetal_image::weights::{
    cast_if_needed, load_component_tensors, load_linear_maybe_quantized, maybe_quantize_linear,
    take_opt_tensor, take_tensor,
};
use pmetal_runtime::compat::nn::{self, Linear};
use pmetal_runtime::compat::{Array, Dtype, ops};

use super::config::{LtxTransformerConfig, LtxVaeConfig};
use crate::error::Result;

fn rms_norm_unit(x: &Array, eps: f32) -> Array {
    let in_dtype = x.dtype();
    let xf = cast_if_needed(x.clone(), Dtype::Float32);
    let sq = xf.square().mean_axis(-1, true);
    let inv = sq.add(&Array::from_f32(eps)).sqrt();
    cast_if_needed(xf.divide(&inv), in_dtype)
}

fn rms_norm_affine(x: &Array, weight: &Array, eps: f32) -> Array {
    rms_norm_unit(x, eps).multiply(weight)
}

/// Compute sinusoidal timestep embeddings `[B, dim]` matching Diffusers `get_timestep_embedding`.
fn sinusoidal_timestep(timestep: &Array, dim: usize) -> Array {
    let half = dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-(10_000.0f64.ln()) * (i as f64) / (half.max(1) as f64)).exp() as f32)
        .collect();
    let freqs_arr = Array::from_f32_slice(&freqs, &[1, half as i32]);
    let ts = cast_if_needed(timestep.reshape(&[-1, 1]), Dtype::Float32);
    let args = ts.matmul(&freqs_arr);
    ops::concatenate_axis(&[&ops::cos(&args), &ops::sin(&args)], 1)
}

/// Build 3D grid RoPE `(cos [1, 1, N, D/2], sin [1, 1, N, D/2])` for LTX video grid `[F, H, W]`.
fn build_ltx_rope_3d(
    frames: usize,
    height: usize,
    width: usize,
    dim: usize,
    dtype: Dtype,
) -> (Array, Array) {
    let seq = frames * height * width;
    let half = dim / 2;
    let split = half / 3;
    let rem = half - 2 * split;
    let mut cos_buf = vec![1.0f32; seq * half];
    let mut sin_buf = vec![0.0f32; seq * half];
    let axes_dims = [split, split, rem];
    let mut idx = 0usize;
    for t in 0..frames {
        for y in 0..height {
            for x in 0..width {
                let coords = [t as f64, y as f64, x as f64];
                let mut offset = 0usize;
                for (axis, &adim) in axes_dims.iter().enumerate() {
                    for i in 0..adim {
                        let freq = 1.0 / 10_000.0f64.powf((i as f64) / (adim.max(1) as f64));
                        let angle = coords[axis] * freq;
                        cos_buf[idx * half + offset + i] = angle.cos() as f32;
                        sin_buf[idx * half + offset + i] = angle.sin() as f32;
                    }
                    offset += adim;
                }
                idx += 1;
            }
        }
    }
    let cos = cast_if_needed(
        Array::from_f32_slice(&cos_buf, &[1, 1, seq as i32, half as i32]),
        dtype,
    );
    let sin = cast_if_needed(
        Array::from_f32_slice(&sin_buf, &[1, 1, seq as i32, half as i32]),
        dtype,
    );
    (cos, sin)
}

fn apply_rope_split_half(x_bhnd: &Array, cos: &Array, sin: &Array) -> Array {
    let b = x_bhnd.dim(0);
    let h = x_bhnd.dim(1);
    let s = x_bhnd.dim(2);
    let hd = x_bhnd.dim(3);
    let pairs = hd / 2;
    let reshaped = x_bhnd.reshape(&[b, h, s, pairs, 2]);
    let x1 = ops::slice_axis(&reshaped, 4, 0, 1).reshape(&[b, h, s, pairs]);
    let x2 = ops::slice_axis(&reshaped, 4, 1, 2).reshape(&[b, h, s, pairs]);

    let cos_p = cos
        .reshape(&[1, 1, s, pairs])
        .broadcast_to(&[b, h, s, pairs]);
    let sin_p = sin
        .reshape(&[1, 1, s, pairs])
        .broadcast_to(&[b, h, s, pairs]);
    let o1 = x1.multiply(&cos_p).subtract(&x2.multiply(&sin_p));
    let o2 = x1.multiply(&sin_p).add(&x2.multiply(&cos_p));
    ops::concatenate_axis(
        &[
            &o1.reshape(&[b, h, s, pairs, 1]),
            &o2.reshape(&[b, h, s, pairs, 1]),
        ],
        4,
    )
    .reshape(&[b, h, s, hd])
}

struct LtxAttention {
    heads: i32,
    head_dim: i32,
    inner: i32,
    scale: f32,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    norm_q_w: Option<Array>,
    norm_k_w: Option<Array>,
    eps: f32,
}

impl LtxAttention {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &LtxTransformerConfig,
        is_cross: bool,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let q_dim = cfg.inner_dim();
        let kv_dim = if is_cross {
            cfg.cross_attention_dim
        } else {
            q_dim
        };
        let heads = cfg.num_attention_heads;
        let head_dim = cfg.attention_head_dim;
        let inner = heads * head_dim;
        let eps = cfg.norm_eps;
        let mut q = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.to_q"),
            inner,
            q_dim,
            true,
            dtype,
            None,
        )?;
        let mut k = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.to_k"),
            inner,
            kv_dim,
            true,
            dtype,
            None,
        )?;
        let mut v = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.to_v"),
            inner,
            kv_dim,
            true,
            dtype,
            None,
        )?;
        let mut out = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.to_out.0"),
            q_dim,
            inner,
            true,
            dtype,
            None,
        )?;
        for lin in [&mut q, &mut k, &mut v, &mut out] {
            maybe_quantize_linear(lin, quant)?;
        }
        let norm_q_w = take_opt_tensor(tensors, &format!("{prefix}.norm_q.weight"))
            .map(|w| cast_if_needed(w, dtype));
        let norm_k_w = take_opt_tensor(tensors, &format!("{prefix}.norm_k.weight"))
            .map(|w| cast_if_needed(w, dtype));
        Ok(Self {
            heads: heads as i32,
            head_dim: head_dim as i32,
            inner: inner as i32,
            scale: 1.0 / (head_dim as f32).sqrt(),
            q,
            k,
            v,
            out,
            norm_q_w,
            norm_k_w,
            eps,
        })
    }

    fn forward(&self, q_src: &Array, kv_src: &Array, rope: Option<(&Array, &Array)>) -> Array {
        let b = q_src.dim(0);
        let sq = q_src.dim(1);
        let skv = kv_src.dim(1);
        let mut q = self.q.forward(q_src);
        let mut k = self.k.forward(kv_src);
        let v = self
            .v
            .forward(kv_src)
            .reshape(&[b, skv, self.heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        if let Some(ref w) = self.norm_q_w {
            q = rms_norm_affine(&q, w, self.eps);
        }
        if let Some(ref w) = self.norm_k_w {
            k = rms_norm_affine(&k, w, self.eps);
        }
        q = q
            .reshape(&[b, sq, self.heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        k = k
            .reshape(&[b, skv, self.heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        if let Some((cos, sin)) = rope {
            q = apply_rope_split_half(&q, cos, sin);
            k = apply_rope_split_half(&k, cos, sin);
        }
        let ctx = q
            .sdpa_with_mask(&k, &v, self.scale, None)
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, sq, self.inner]);
        self.out.forward(&ctx)
    }
}

struct LtxBlock {
    scale_shift_table: Array,
    attn1: LtxAttention,
    attn2: LtxAttention,
    ff_in: Linear,
    ff_out: Linear,
    eps: f32,
}

impl LtxBlock {
    fn load(
        tensors: &mut HashMap<String, Array>,
        layer_idx: usize,
        cfg: &LtxTransformerConfig,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let p = format!("transformer_blocks.{layer_idx}");
        let d = cfg.inner_dim();
        let table = cast_if_needed(
            take_tensor(tensors, &format!("{p}.scale_shift_table"))?,
            dtype,
        );
        let attn1 = LtxAttention::load(tensors, &format!("{p}.attn1"), cfg, false, dtype, quant)?;
        let attn2 = LtxAttention::load(tensors, &format!("{p}.attn2"), cfg, true, dtype, quant)?;
        let mut ff_in = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.ff.net.0.proj"),
            4 * d,
            d,
            true,
            dtype,
            None,
        )?;
        let mut ff_out = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.ff.net.2"),
            d,
            4 * d,
            true,
            dtype,
            None,
        )?;
        maybe_quantize_linear(&mut ff_in, quant)?;
        maybe_quantize_linear(&mut ff_out, quant)?;
        Ok(Self {
            scale_shift_table: table,
            attn1,
            attn2,
            ff_in,
            ff_out,
            eps: cfg.norm_eps,
        })
    }

    fn forward(
        &self,
        hidden: &Array,
        enc_hidden: &Array,
        temb: &Array,
        rope: (&Array, &Array),
    ) -> Array {
        let d = hidden.dim(2);
        let mod_vecs = self
            .scale_shift_table
            .reshape(&[1, 6, d])
            .add(&temb.reshape(&[hidden.dim(0), 6, d]));
        let slice_vec = |idx: i32| ops::slice_axis(&mod_vecs, 1, idx, idx + 1);
        let shift_msa = slice_vec(0);
        let scale_msa = slice_vec(1);
        let gate_msa = slice_vec(2);
        let shift_mlp = slice_vec(3);
        let scale_mlp = slice_vec(4);
        let gate_mlp = slice_vec(5);

        let n1 = rms_norm_unit(hidden, self.eps)
            .multiply(&scale_msa.add(&Array::from_f32(1.0)))
            .add(&shift_msa);
        let h = hidden.add(&self.attn1.forward(&n1, &n1, Some(rope)).multiply(&gate_msa));

        let n2 = rms_norm_unit(&h, self.eps);
        let h = h.add(&self.attn2.forward(&n2, enc_hidden, None));

        let n3 = rms_norm_unit(&h, self.eps)
            .multiply(&scale_mlp.add(&Array::from_f32(1.0)))
            .add(&shift_mlp);
        let ff = self
            .ff_out
            .forward(&nn::gelu_tanh_approximate(&self.ff_in.forward(&n3)));
        h.add(&ff.multiply(&gate_mlp))
    }
}

/// Native MLX LTX-Video 3D DiT (`LTXVideoTransformer3DModel`).
pub struct LtxTransformer3D {
    config: LtxTransformerConfig,
    proj_in: Linear,
    caption_l1: Linear,
    caption_l2: Linear,
    time_l1: Linear,
    time_l2: Linear,
    adaln_proj: Linear,
    blocks: Vec<LtxBlock>,
    scale_shift_table: Array,
    proj_out: Linear,
    dtype: Dtype,
}

impl LtxTransformer3D {
    /// Load LTX-Video transformer from `dir/transformer`.
    pub fn from_dir(dir: &Path, dtype: Dtype, quant: QuantizationMode) -> Result<Self> {
        let cfg: LtxTransformerConfig =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let mut tensors = load_component_tensors(dir, dtype)?;
        Self::from_tensors(cfg, &mut tensors, dtype, quant)
    }

    /// Construct from loaded weight tensors.
    pub fn from_tensors(
        cfg: LtxTransformerConfig,
        tensors: &mut HashMap<String, Array>,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let d = cfg.inner_dim();
        let mut proj_in =
            load_linear_maybe_quantized(tensors, "proj_in", d, cfg.in_channels, true, dtype, None)?;
        let mut caption_l1 = load_linear_maybe_quantized(
            tensors,
            "caption_projection.linear_1",
            cfg.cross_attention_dim,
            cfg.caption_channels,
            true,
            dtype,
            None,
        )?;
        let mut caption_l2 = load_linear_maybe_quantized(
            tensors,
            "caption_projection.linear_2",
            cfg.cross_attention_dim,
            cfg.cross_attention_dim,
            true,
            dtype,
            None,
        )?;
        let time_l1 = load_linear_maybe_quantized(
            tensors,
            "time_embed.emb.timestep_embedder.linear_1",
            d,
            256,
            true,
            dtype,
            None,
        )
        .or_else(|_| {
            load_linear_maybe_quantized(
                tensors,
                "adaln_single.emb.timestep_embedder.linear_1",
                d,
                256,
                true,
                dtype,
                None,
            )
        })?;
        let time_l2 = load_linear_maybe_quantized(
            tensors,
            "time_embed.emb.timestep_embedder.linear_2",
            d,
            d,
            true,
            dtype,
            None,
        )
        .or_else(|_| {
            load_linear_maybe_quantized(
                tensors,
                "adaln_single.emb.timestep_embedder.linear_2",
                d,
                d,
                true,
                dtype,
                None,
            )
        })?;
        let adaln_proj =
            load_linear_maybe_quantized(tensors, "time_embed.linear", 6 * d, d, true, dtype, None)
                .or_else(|_| {
                    load_linear_maybe_quantized(
                        tensors,
                        "adaln_single.linear",
                        6 * d,
                        d,
                        true,
                        dtype,
                        None,
                    )
                })?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(LtxBlock::load(tensors, i, &cfg, dtype, quant)?);
        }
        let scale_shift_table = cast_if_needed(take_tensor(tensors, "scale_shift_table")?, dtype);
        let mut proj_out = load_linear_maybe_quantized(
            tensors,
            "proj_out",
            cfg.out_channels,
            d,
            true,
            dtype,
            None,
        )?;

        for l in [
            &mut proj_in,
            &mut caption_l1,
            &mut caption_l2,
            &mut proj_out,
        ] {
            maybe_quantize_linear(l, quant)?;
        }

        Ok(Self {
            config: cfg,
            proj_in,
            caption_l1,
            caption_l2,
            time_l1,
            time_l2,
            adaln_proj,
            blocks,
            scale_shift_table,
            proj_out,
            dtype,
        })
    }

    /// Access model config.
    pub fn config(&self) -> &LtxTransformerConfig {
        &self.config
    }

    /// Run denoiser step on packed tokens `[B, F*H*W, in_channels]`.
    pub fn forward(
        &self,
        latent_tokens: &Array,
        encoder_hidden_states: &Array,
        timestep: &Array,
        grid_fhw: [usize; 3],
    ) -> Array {
        let d = self.config.inner_dim() as i32;
        let b = latent_tokens.dim(0);
        let mut h = self
            .proj_in
            .forward(&cast_if_needed(latent_tokens.clone(), self.dtype));
        let enc = self.caption_l2.forward(&nn::gelu_tanh_approximate(
            &self
                .caption_l1
                .forward(&cast_if_needed(encoder_hidden_states.clone(), self.dtype)),
        ));

        let ts_sin = cast_if_needed(sinusoidal_timestep(timestep, 256), self.dtype);
        let temb_mid = self
            .time_l2
            .forward(&nn::silu(&self.time_l1.forward(&ts_sin)));
        let adaln = self.adaln_proj.forward(&nn::silu(&temb_mid));

        let (rope_cos, rope_sin) = build_ltx_rope_3d(
            grid_fhw[0],
            grid_fhw[1],
            grid_fhw[2],
            self.config.attention_head_dim,
            self.dtype,
        );

        for block in &self.blocks {
            h = block.forward(&h, &enc, &adaln, (&rope_cos, &rope_sin));
        }
        let s0 = ops::slice_axis(&self.scale_shift_table, 0, 0, 1).reshape(&[1, 1, d]);
        let s1 = ops::slice_axis(&self.scale_shift_table, 0, 1, 2).reshape(&[1, 1, d]);
        let out_shift = s0.add(&temb_mid.reshape(&[b, 1, d]));
        let out_scale = s1.add(&temb_mid.reshape(&[b, 1, d]));
        let normed = rms_norm_unit(&h, self.config.norm_eps)
            .multiply(&out_scale.add(&Array::from_f32(1.0)))
            .add(&out_shift);
        self.proj_out.forward(&normed)
    }
}

struct LtxCausalConv3d {
    weight: Array,
    bias: Option<Array>,
    stride: [i32; 3],
    left_t_pad: i32,
    pad_h: i32,
    pad_w: i32,
}

impl LtxCausalConv3d {
    fn load(tensors: &mut HashMap<String, Array>, prefix: &str, dtype: Dtype) -> Result<Self> {
        let w = take_tensor(tensors, &format!("{prefix}.weight"))
            .or_else(|_| take_tensor(tensors, &format!("{prefix}.conv.weight")))?;
        // [out, in, kt, kh, kw] -> [out, kt, kh, kw, in]
        let kt = w.dim(2);
        let kh = w.dim(3);
        let kw = w.dim(4);
        let weight = cast_if_needed(w.transpose_axes(&[0, 2, 3, 4, 1]), dtype);
        weight.eval();
        let bias = take_opt_tensor(tensors, &format!("{prefix}.bias"))
            .or_else(|| take_opt_tensor(tensors, &format!("{prefix}.conv.bias")))
            .map(|b| {
                let c = b.dim(0);
                cast_if_needed(b.reshape(&[1, 1, 1, 1, c]), dtype)
            });
        Ok(Self {
            weight,
            bias,
            stride: [1, 1, 1],
            left_t_pad: kt - 1,
            pad_h: kh / 2,
            pad_w: kw / 2,
        })
    }

    fn forward(&self, x: &Array) -> Array {
        let mut h = x.clone();
        if self.left_t_pad > 0 {
            let first = ops::slice_axis(&h, 1, 0, 1);
            let mut pad_frames = vec![&first; self.left_t_pad as usize];
            pad_frames.push(&h);
            h = ops::concatenate_axis(&pad_frames, 1);
        }
        let mut y = h.conv3d(
            &self.weight,
            self.stride,
            [0, self.pad_h, self.pad_w],
            [1, 1, 1],
            1,
        );
        if let Some(ref b) = self.bias {
            y = y.add(b);
        }
        y
    }
}

struct LtxVaeResBlock3d {
    conv1: LtxCausalConv3d,
    conv2: LtxCausalConv3d,
    shortcut: Option<LtxCausalConv3d>,
    eps: f32,
}

impl LtxVaeResBlock3d {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        eps: f32,
        dtype: Dtype,
    ) -> Result<Self> {
        let conv1 = LtxCausalConv3d::load(tensors, &format!("{prefix}.conv1"), dtype)?;
        let conv2 = LtxCausalConv3d::load(tensors, &format!("{prefix}.conv2"), dtype)?;
        let shortcut = if tensors.contains_key(&format!("{prefix}.conv_shortcut.weight"))
            || tensors.contains_key(&format!("{prefix}.conv_shortcut.conv.weight"))
        {
            Some(LtxCausalConv3d::load(
                tensors,
                &format!("{prefix}.conv_shortcut"),
                dtype,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv1,
            conv2,
            shortcut,
            eps,
        })
    }

    fn forward(&self, x: &Array) -> Array {
        let res = match &self.shortcut {
            Some(sc) => sc.forward(x),
            None => x.clone(),
        };
        let mut h = nn::silu(&rms_norm_unit(x, self.eps));
        h = self.conv1.forward(&h);
        h = nn::silu(&rms_norm_unit(&h, self.eps));
        h = self.conv2.forward(&h);
        res.add(&h)
    }
}

struct LtxVaeUpBlock {
    resnets: Vec<LtxVaeResBlock3d>,
    upsample_conv: Option<LtxCausalConv3d>,
    st_scale: bool,
}

/// Causal 3D LTX-Video VAE (`AutoencoderKLLTXVideo`) supporting decode & image encode.
pub struct LtxVae3D {
    config: LtxVaeConfig,
    dec_conv_in: LtxCausalConv3d,
    dec_mid_res: Vec<LtxVaeResBlock3d>,
    dec_up_blocks: Vec<LtxVaeUpBlock>,
    dec_conv_out: LtxCausalConv3d,
    enc_conv_in: Option<LtxCausalConv3d>,
    latents_mean: Option<Array>,
    latents_std: Option<Array>,
    dtype: Dtype,
}

impl LtxVae3D {
    /// Load LTX-Video VAE from `dir/vae`.
    pub fn from_dir(dir: &Path, dtype: Dtype) -> Result<Self> {
        let cfg: LtxVaeConfig =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let mut tensors = load_component_tensors(dir, dtype)?;
        Self::from_tensors(cfg, &mut tensors, dtype)
    }

    /// Construct from weight tensors.
    pub fn from_tensors(
        cfg: LtxVaeConfig,
        tensors: &mut HashMap<String, Array>,
        dtype: Dtype,
    ) -> Result<Self> {
        let dec_conv_in = LtxCausalConv3d::load(tensors, "decoder.conv_in", dtype)?;
        let mut dec_mid_res = Vec::new();
        for i in 0..2 {
            if tensors.contains_key(&format!("decoder.mid_block.resnets.{i}.conv1.weight"))
                || tensors.contains_key(&format!("decoder.mid_block.resnets.{i}.conv1.conv.weight"))
            {
                dec_mid_res.push(LtxVaeResBlock3d::load(
                    tensors,
                    &format!("decoder.mid_block.resnets.{i}"),
                    cfg.norm_eps,
                    dtype,
                )?);
            }
        }
        let mut dec_up_blocks = Vec::new();
        for (bi, &st) in cfg.spatio_temporal_scaling.iter().rev().enumerate() {
            let mut resnets = Vec::new();
            let mut ri = 0;
            while tensors.contains_key(&format!("decoder.up_blocks.{bi}.resnets.{ri}.conv1.weight"))
                || tensors.contains_key(&format!(
                    "decoder.up_blocks.{bi}.resnets.{ri}.conv1.conv.weight"
                ))
            {
                resnets.push(LtxVaeResBlock3d::load(
                    tensors,
                    &format!("decoder.up_blocks.{bi}.resnets.{ri}"),
                    cfg.norm_eps,
                    dtype,
                )?);
                ri += 1;
            }
            let upsample_conv = if tensors
                .contains_key(&format!("decoder.up_blocks.{bi}.upsamplers.0.conv.weight"))
                || tensors.contains_key(&format!(
                    "decoder.up_blocks.{bi}.upsamplers.0.conv.conv.weight"
                )) {
                Some(LtxCausalConv3d::load(
                    tensors,
                    &format!("decoder.up_blocks.{bi}.upsamplers.0.conv"),
                    dtype,
                )?)
            } else {
                None
            };
            if resnets.is_empty() && upsample_conv.is_none() {
                break;
            }
            dec_up_blocks.push(LtxVaeUpBlock {
                resnets,
                upsample_conv,
                st_scale: st,
            });
        }
        let dec_conv_out = LtxCausalConv3d::load(tensors, "decoder.conv_out", dtype)?;
        let enc_conv_in = if tensors.contains_key("encoder.conv_in.weight")
            || tensors.contains_key("encoder.conv_in.conv.weight")
        {
            Some(LtxCausalConv3d::load(tensors, "encoder.conv_in", dtype)?)
        } else {
            None
        };
        let latents_mean = cfg.latents_mean.as_ref().map(|v| {
            cast_if_needed(
                Array::from_f32_slice(v, &[1, 1, 1, 1, v.len() as i32]),
                dtype,
            )
        });
        let latents_std = cfg.latents_std.as_ref().map(|v| {
            cast_if_needed(
                Array::from_f32_slice(v, &[1, 1, 1, 1, v.len() as i32]),
                dtype,
            )
        });

        Ok(Self {
            config: cfg,
            dec_conv_in,
            dec_mid_res,
            dec_up_blocks,
            dec_conv_out,
            enc_conv_in,
            latents_mean,
            latents_std,
            dtype,
        })
    }

    /// Access VAE configuration.
    pub fn config(&self) -> &LtxVaeConfig {
        &self.config
    }

    /// Decode `[B, F_lat, H_lat, W_lat, C_lat]` into normalized `[-1, 1]` video frames `[B, F, H, W, 3]`.
    pub fn decode(&self, latents_ndhwc: &Array) -> Result<Array> {
        let mut z = cast_if_needed(latents_ndhwc.clone(), self.dtype);
        if let (Some(mean), Some(std)) = (&self.latents_mean, &self.latents_std) {
            z = z.multiply(std).add(mean);
        }
        let mut h = self.dec_conv_in.forward(&z);
        for res in &self.dec_mid_res {
            h = res.forward(&h);
        }
        for up in &self.dec_up_blocks {
            if let Some(ref uc) = up.upsample_conv {
                let u = uc.forward(&h);
                if up.st_scale {
                    let b = u.dim(0);
                    let t = u.dim(1);
                    let hh = u.dim(2);
                    let ww = u.dim(3);
                    let cc = u.dim(4) / 8;
                    if cc > 0 {
                        h = u
                            .reshape(&[b, t, hh, ww, 2, 2, 2, cc])
                            .transpose_axes(&[0, 1, 4, 2, 5, 3, 6, 7])
                            .reshape(&[b, t * 2, hh * 2, ww * 2, cc]);
                        if t > 1 {
                            h = ops::slice_axis(&h, 1, 1, t * 2);
                        }
                    } else {
                        h = u;
                    }
                } else {
                    h = u;
                }
            }
            for res in &up.resnets {
                h = res.forward(&h);
            }
        }
        h = nn::silu(&rms_norm_unit(&h, self.config.norm_eps));
        let out = self.dec_conv_out.forward(&h);
        let p = self.config.patch_size as i32;
        if p > 1 && out.dim(4) == (self.config.out_channels as i32) * p * p {
            let b = out.dim(0);
            let t = out.dim(1);
            let hh = out.dim(2);
            let ww = out.dim(3);
            let c = self.config.out_channels as i32;
            Ok(out
                .reshape(&[b, t, hh, ww, c, p, p])
                .transpose_axes(&[0, 1, 2, 5, 3, 6, 4])
                .reshape(&[b, t, hh * p, ww * p, c]))
        } else {
            Ok(out)
        }
    }

    /// Encode a single first-frame RGB tensor `[B, 1, H, W, 3]` into latent space
    /// `[B, 1, H_lat, W_lat, C_lat]` for I2V conditioning.
    ///
    /// **Approximation:** This does *not* run the full causal 3D LTX VAE encoder.
    /// It applies only the loaded `encoder.conv_in` 3D causal convolution followed
    /// by RMS normalization and SiLU (or falls back to raw RGB pooling when encoder
    /// weights are absent), then spatially downsamples and slices/repeats channels
    /// to match `latent_channels`. Real LTX-Video I2V checkpoints therefore receive
    /// approximate rather than exact VAE-latent conditioning until a full 3D causal
    /// encoder is implemented.
    pub fn encode_first_frame_approx(&self, frame_ndhwc: &Array, lat_h: i32, lat_w: i32) -> Array {
        let b = frame_ndhwc.dim(0);
        let lat_c = (self.config.latent_channels as i32).max(1);
        let target_h = lat_h.max(1);
        let target_w = lat_w.max(1);

        let feat = match self.enc_conv_in {
            Some(ref enc) => {
                let x = cast_if_needed(frame_ndhwc.clone(), self.dtype);
                let h = enc.forward(&x);
                nn::silu(&rms_norm_unit(&h, self.config.norm_eps))
            }
            None => cast_if_needed(frame_ndhwc.clone(), self.dtype),
        };

        // Keep the first temporal slice `[B, 1, H, W, C]`.
        let feat = if feat.dim(1) > 1 {
            ops::slice_axis(&feat, 1, 0, 1)
        } else {
            feat
        };
        let hh = feat.dim(2);
        let ww = feat.dim(3);
        let c_in = feat.dim(4);

        // Spatially downsample to `[B, 1, lat_h, lat_w, c_in]`.
        let spatial = if hh == target_h && ww == target_w {
            feat
        } else if hh >= target_h && ww >= target_w && hh % target_h == 0 && ww % target_w == 0 {
            let sh = hh / target_h;
            let sw = ww / target_w;
            feat.reshape(&[b, 1, target_h, sh, target_w, sw, c_in])
                .mean_axes(&[3, 5], false)
        } else {
            let h_idx: Vec<i32> = (0..target_h)
                .map(|i| {
                    (((i as f64 + 0.5) * (hh as f64) / (target_h as f64)).floor() as i32)
                        .clamp(0, (hh - 1).max(0))
                })
                .collect();
            let w_idx: Vec<i32> = (0..target_w)
                .map(|i| {
                    (((i as f64 + 0.5) * (ww as f64) / (target_w as f64)).floor() as i32)
                        .clamp(0, (ww - 1).max(0))
                })
                .collect();
            let h_arr = Array::from_slice(&h_idx, &[target_h]);
            let w_arr = Array::from_slice(&w_idx, &[target_w]);
            let by_h = ops::take_axis(&feat, &h_arr, 2);
            ops::take_axis(&by_h, &w_arr, 3)
        };

        // Match target `latent_channels`.
        let mut z = if c_in == lat_c {
            spatial
        } else if c_in > lat_c && c_in % lat_c == 0 {
            let group = c_in / lat_c;
            spatial
                .reshape(&[b, 1, target_h, target_w, lat_c, group])
                .mean_axis(5, false)
        } else if c_in > lat_c {
            ops::slice_axis(&spatial, 4, 0, lat_c)
        } else {
            let reps = (lat_c / c_in.max(1)).max(1) as usize;
            let mut ch = ops::concatenate_axis(&vec![&spatial; reps], 4);
            let rem = lat_c - ch.dim(4);
            if rem > 0 {
                let extra = ops::slice_axis(&spatial, 4, 0, rem);
                ch = ops::concatenate_axis(&[&ch, &extra], 4);
            }
            ch
        };

        // Normalize into latent space if statistics are configured.
        if let (Some(mean), Some(std)) = (&self.latents_mean, &self.latents_std) {
            let safe_std = ops::maximum(std, &Array::from_f32(1e-6));
            z = z.subtract(mean).divide(&safe_std);
        }
        cast_if_needed(z, self.dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_first_frame_uses_enc_conv_in_weights() {
        let make_vae = |enc_val: f32| {
            let cfg = LtxVaeConfig {
                in_channels: 3,
                out_channels: 3,
                latent_channels: 4,
                block_out_channels: vec![4],
                spatio_temporal_scaling: vec![false],
                layers_per_block: vec![1],
                norm_eps: 1e-6,
                patch_size: 1,
                latents_mean: None,
                latents_std: None,
            };
            let mut t = HashMap::new();
            t.insert(
                "decoder.conv_in.weight".into(),
                Array::zeros(&[4, 4, 1, 1, 1], Dtype::Float32.as_i32()),
            );
            t.insert(
                "decoder.conv_out.weight".into(),
                Array::zeros(&[3, 4, 1, 1, 1], Dtype::Float32.as_i32()),
            );
            let enc_w = vec![enc_val; 4 * 3];
            t.insert(
                "encoder.conv_in.weight".into(),
                Array::from_f32_slice(&enc_w, &[4, 3, 1, 1, 1]),
            );
            // Bias breaks RMS-norm scale invariance so differing weights yield distinct outputs.
            let enc_b = vec![enc_val, -enc_val, enc_val * 0.5, 0.25];
            t.insert(
                "encoder.conv_in.bias".into(),
                Array::from_f32_slice(&enc_b, &[4]),
            );
            LtxVae3D::from_tensors(cfg, &mut t, Dtype::Float32).unwrap()
        };

        let frame = Array::ones(&[1, 1, 4, 4, 3], Dtype::Float32.as_i32());
        let z1 = make_vae(0.5).encode_first_frame_approx(&frame, 2, 2);
        let z2 = make_vae(2.0).encode_first_frame_approx(&frame, 2, 2);
        z1.eval();
        z2.eval();
        assert_eq!(z1.shape(), &[1, 1, 2, 2, 4]);
        assert_eq!(z2.shape(), &[1, 1, 2, 2, 4]);
        let diff = z1.subtract(&z2).abs_val().mean_all();
        diff.eval();
        assert!(diff.item_f32() > 1e-4, "enc_conv_in did not affect output");
    }
}
