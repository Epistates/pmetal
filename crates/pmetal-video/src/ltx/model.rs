//! Native MLX LTX-Video 3D RoPE DiT (`LtxTransformer3D`) and Causal 3D VideoVAE (`LtxVae3D`).

use std::collections::HashMap;
use std::path::Path;

use pmetal_image::QuantizationMode;
use pmetal_image::kernels::rope_3d_interleaved_bhnd;
use pmetal_image::weights::{
    cast_if_needed, ensure_all_consumed, load_component_tensors, load_linear_maybe_quantized,
    maybe_quantize_linear, take_opt_tensor, take_tensor,
};
use pmetal_image::{rms_norm, rms_norm_unit, sinusoidal_timestep};
use pmetal_runtime::compat::nn::{self, Linear};
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_runtime::inline_array::clear_cache;

use super::config::{LtxTransformerConfig, LtxVaeConfig};
use crate::error::{Result, VideoError};
use crate::transformer::RopeCache;
use crate::vae::blend_streamed_tile;

/// Build fractional patch-scaled `max_pos` 3D RoPE `(cos [N, D/2], sin [N, D/2])`
/// for an LTX video latent grid `[F, H, W]`, matching Diffusers `LTXVideoRotaryPosEmbed`
/// with interleaved `(x[2i], x[2i+1])` pairing.
pub(crate) fn build_ltx_rope_3d(
    frames: usize,
    height: usize,
    width: usize,
    dim: usize,
    cfg: &LtxTransformerConfig,
) -> (Array, Array) {
    let seq = frames * height * width;
    let half = dim / 2;
    let t_dim = half / 3;
    let h_dim = half / 3;
    let w_dim = half - t_dim - h_dim;
    let axes_dims = [t_dim, h_dim, w_dim];
    let patch_scales = [
        cfg.patch_size_t.max(1) as f64,
        cfg.patch_size.max(1) as f64,
        cfg.patch_size.max(1) as f64,
    ];
    let max_pos = [
        cfg.max_pos[0].max(1e-6),
        cfg.max_pos[1].max(1e-6),
        cfg.max_pos[2].max(1e-6),
    ];
    let interp_scale = cfg.rope_interpolation_scale;
    let theta = cfg.rope_theta.max(1.0);

    // Diffusers LTXVideoRotaryPosEmbed:
    //   freqs = (theta ** linspace(0, 1, axis_dim)) * (pi / 2)
    //   frac_pos = (coord * patch_size * interp_scale) / max_pos
    //   angle = (2 * frac_pos - 1) * freqs
    let axis_freqs: [Vec<f64>; 3] = std::array::from_fn(|a| {
        let ad = axes_dims[a];
        if ad == 0 {
            return Vec::new();
        }
        (0..ad)
            .map(|i| {
                let frac = if ad > 1 {
                    (i as f64) / ((ad - 1) as f64)
                } else {
                    0.0
                };
                theta.powf(frac) * std::f64::consts::FRAC_PI_2
            })
            .collect()
    });

    let mut cos_buf = vec![1.0f32; seq * half];
    let mut sin_buf = vec![0.0f32; seq * half];
    let mut idx = 0usize;
    for t in 0..frames {
        for y in 0..height {
            for x in 0..width {
                let coords = [t as f64, y as f64, x as f64];
                let mut offset = 0usize;
                for axis in 0..3 {
                    let frac_pos =
                        (coords[axis] * patch_scales[axis] * interp_scale[axis]) / max_pos[axis];
                    let centered = 2.0 * frac_pos - 1.0;
                    for (i, &freq) in axis_freqs[axis].iter().enumerate() {
                        let angle = centered * freq;
                        cos_buf[idx * half + offset + i] = angle.cos() as f32;
                        sin_buf[idx * half + offset + i] = angle.sin() as f32;
                    }
                    offset += axes_dims[axis];
                }
                idx += 1;
            }
        }
    }
    let cos = Array::from_f32_slice(&cos_buf, &[seq as i32, half as i32]);
    let sin = Array::from_f32_slice(&sin_buf, &[seq as i32, half as i32]);
    cos.eval();
    sin.eval();
    (cos, sin)
}

/// Apply interleaved 3D RoPE (`(x[2i], x[2i+1])` pairing, matching Diffusers LTX-Video
/// `apply_rotary_emb`) to `[B, S, H, D]` using the fused Metal kernel and return `[B, H, S, D]`.
fn apply_rope_interleaved_bnhd(
    x_bnhd: &Array,
    cos_nd2: &Array,
    sin_nd2: &Array,
    out_dtype: Dtype,
) -> Result<Array> {
    Ok(rope_3d_interleaved_bhnd(
        x_bnhd, cos_nd2, sin_nd2, out_dtype,
    )?)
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

    fn forward(
        &self,
        q_src: &Array,
        kv_src: &Array,
        rope: Option<(&Array, &Array)>,
    ) -> Result<Array> {
        let b = q_src.dim(0);
        let sq = q_src.dim(1);
        let skv = kv_src.dim(1);
        let out_dtype = q_src.dtype();
        let mut q = self.q.forward(q_src);
        let mut k = self.k.forward(kv_src);
        let v = self
            .v
            .forward(kv_src)
            .reshape(&[b, skv, self.heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        if let Some(ref w) = self.norm_q_w {
            q = rms_norm(&q, w, self.eps);
        }
        if let Some(ref w) = self.norm_k_w {
            k = rms_norm(&k, w, self.eps);
        }
        let q_bnhd = q.reshape(&[b, sq, self.heads, self.head_dim]);
        let k_bnhd = k.reshape(&[b, skv, self.heads, self.head_dim]);

        let (q_bhnd, k_bhnd) = if let Some((cos, sin)) = rope {
            (
                apply_rope_interleaved_bnhd(&q_bnhd, cos, sin, out_dtype)?,
                apply_rope_interleaved_bnhd(&k_bnhd, cos, sin, out_dtype)?,
            )
        } else {
            (
                q_bnhd.transpose_axes(&[0, 2, 1, 3]),
                k_bnhd.transpose_axes(&[0, 2, 1, 3]),
            )
        };
        let ctx = q_bhnd
            .sdpa_with_mask(&k_bhnd, &v, self.scale, None)
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, sq, self.inner]);
        Ok(self.out.forward(&ctx))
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
    ) -> Result<Array> {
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
        let sa = self.attn1.forward(&n1, &n1, Some(rope))?;
        let h = hidden.add(&sa.multiply(&gate_msa));

        let n2 = rms_norm_unit(&h, self.eps);
        let ca = self.attn2.forward(&n2, enc_hidden, None)?;
        let h = h.add(&ca);

        let n3 = rms_norm_unit(&h, self.eps)
            .multiply(&scale_mlp.add(&Array::from_f32(1.0)))
            .add(&shift_mlp);
        let ff = self
            .ff_out
            .forward(&nn::gelu_tanh_approximate(&self.ff_in.forward(&n3)));
        Ok(h.add(&ff.multiply(&gate_mlp)))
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
    rope_cache: RopeCache,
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

        ensure_all_consumed(tensors, "LtxTransformer3D")?;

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
            rope_cache: RopeCache::new(HashMap::new()),
        })
    }

    fn get_or_compute_rope(&self, pf: usize, ph: usize, pw: usize) -> (Array, Array) {
        let mut cache = self
            .rope_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache
            .entry((pf, ph, pw))
            .or_insert_with(|| {
                build_ltx_rope_3d(pf, ph, pw, self.config.attention_head_dim, &self.config)
            })
            .clone()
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
    ) -> Result<Array> {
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

        let (rope_cos, rope_sin) = self.get_or_compute_rope(grid_fhw[0], grid_fhw[1], grid_fhw[2]);

        for block in &self.blocks {
            h = block.forward(&h, &enc, &adaln, (&rope_cos, &rope_sin))?;
        }
        let s0 = ops::slice_axis(&self.scale_shift_table, 0, 0, 1).reshape(&[1, 1, d]);
        let s1 = ops::slice_axis(&self.scale_shift_table, 0, 1, 2).reshape(&[1, 1, d]);
        let out_shift = s0.add(&temb_mid.reshape(&[b, 1, d]));
        let out_scale = s1.add(&temb_mid.reshape(&[b, 1, d]));
        let normed = rms_norm_unit(&h, self.config.norm_eps)
            .multiply(&out_scale.add(&Array::from_f32(1.0)))
            .add(&out_shift);
        Ok(self.proj_out.forward(&normed))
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

struct LtxVaeDownBlock {
    resnets: Vec<LtxVaeResBlock3d>,
    downsample_conv: Option<LtxCausalConv3d>,
    st_scale: bool,
}

fn has_causal_conv(tensors: &HashMap<String, Array>, prefix: &str) -> bool {
    tensors.contains_key(&format!("{prefix}.weight"))
        || tensors.contains_key(&format!("{prefix}.conv.weight"))
}

fn load_resnets(
    tensors: &mut HashMap<String, Array>,
    prefix: &str,
    eps: f32,
    dtype: Dtype,
) -> Result<Vec<LtxVaeResBlock3d>> {
    let mut resnets = Vec::new();
    let mut ri = 0usize;
    while has_causal_conv(tensors, &format!("{prefix}.{ri}.conv1")) {
        resnets.push(LtxVaeResBlock3d::load(
            tensors,
            &format!("{prefix}.{ri}"),
            eps,
            dtype,
        )?);
        ri += 1;
    }
    Ok(resnets)
}

/// Causal 3D LTX-Video VAE (`AutoencoderKLLTXVideo`) supporting full 3D encode,
/// decode, and optional spatial tiled decode.
pub struct LtxVae3D {
    config: LtxVaeConfig,
    dec_conv_in: LtxCausalConv3d,
    dec_mid_res: Vec<LtxVaeResBlock3d>,
    dec_up_blocks: Vec<LtxVaeUpBlock>,
    dec_conv_out: LtxCausalConv3d,
    enc_conv_in: Option<LtxCausalConv3d>,
    enc_down_blocks: Vec<LtxVaeDownBlock>,
    enc_mid_res: Vec<LtxVaeResBlock3d>,
    enc_conv_out: Option<LtxCausalConv3d>,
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

    /// Construct from weight tensors, enforcing that every tensor is consumed.
    pub fn from_tensors(
        cfg: LtxVaeConfig,
        tensors: &mut HashMap<String, Array>,
        dtype: Dtype,
    ) -> Result<Self> {
        let dec_conv_in = LtxCausalConv3d::load(tensors, "decoder.conv_in", dtype)?;
        let dec_mid_res = load_resnets(tensors, "decoder.mid_block.resnets", cfg.norm_eps, dtype)?;

        let mut dec_up_blocks = Vec::new();
        for (bi, &st) in cfg.spatio_temporal_scaling.iter().rev().enumerate() {
            let resnets = load_resnets(
                tensors,
                &format!("decoder.up_blocks.{bi}.resnets"),
                cfg.norm_eps,
                dtype,
            )?;
            let upsample_conv = if has_causal_conv(
                tensors,
                &format!("decoder.up_blocks.{bi}.upsamplers.0.conv"),
            ) {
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

        let enc_conv_in = if has_causal_conv(tensors, "encoder.conv_in") {
            Some(LtxCausalConv3d::load(tensors, "encoder.conv_in", dtype)?)
        } else {
            None
        };
        let mut enc_down_blocks = Vec::new();
        for (bi, &st) in cfg.spatio_temporal_scaling.iter().enumerate() {
            let resnets = load_resnets(
                tensors,
                &format!("encoder.down_blocks.{bi}.resnets"),
                cfg.norm_eps,
                dtype,
            )?;
            let downsample_conv = if has_causal_conv(
                tensors,
                &format!("encoder.down_blocks.{bi}.downsamplers.0.conv"),
            ) {
                Some(LtxCausalConv3d::load(
                    tensors,
                    &format!("encoder.down_blocks.{bi}.downsamplers.0.conv"),
                    dtype,
                )?)
            } else {
                None
            };
            if resnets.is_empty() && downsample_conv.is_none() {
                break;
            }
            enc_down_blocks.push(LtxVaeDownBlock {
                resnets,
                downsample_conv,
                st_scale: st,
            });
        }
        let enc_mid_res = load_resnets(tensors, "encoder.mid_block.resnets", cfg.norm_eps, dtype)?;
        let enc_conv_out = if has_causal_conv(tensors, "encoder.conv_out") {
            Some(LtxCausalConv3d::load(tensors, "encoder.conv_out", dtype)?)
        } else {
            None
        };

        ensure_all_consumed(tensors, "LtxVae3D")?;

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
            enc_down_blocks,
            enc_mid_res,
            enc_conv_out,
            latents_mean,
            latents_std,
            dtype,
        })
    }

    /// Access VAE configuration.
    pub fn config(&self) -> &LtxVaeConfig {
        &self.config
    }

    /// Whether the full causal 3D encoder stack (`encoder.conv_in` and `encoder.conv_out`) is loaded.
    pub fn has_full_encoder(&self) -> bool {
        self.enc_conv_in.is_some() && self.enc_conv_out.is_some()
    }

    fn decode_inner(&self, latents_ndhwc: &Array) -> Result<Array> {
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

    /// Decode `[B, F_lat, H_lat, W_lat, C_lat]` into normalized `[-1, 1]` video frames `[B, F, H, W, 3]`.
    pub fn decode(&self, latents_ndhwc: &Array) -> Result<Array> {
        self.decode_with_tiling(latents_ndhwc, false)
    }

    /// Decode `[B, F_lat, H_lat, W_lat, C_lat]` with optional spatial tiling.
    pub fn decode_with_tiling(&self, latents_ndhwc: &Array, tiled: bool) -> Result<Array> {
        if tiled {
            self.decode_tiled(latents_ndhwc)
        } else {
            self.decode_inner(latents_ndhwc)
        }
    }

    /// Spatially tiled decode reusing the bilinear row-band blender from `crate::vae`.
    pub fn decode_tiled(&self, latents_ndhwc: &Array) -> Result<Array> {
        let s = latents_ndhwc.shape();
        let (b, t_lat, h_lat, w_lat, c_lat) = (s[0], s[1], s[2], s[3], s[4]);
        let spatial_stride = self.config.spatial_scale_factor() as i32;
        let tile_sample_min = 256;
        let tile_sample_stride = 192;
        let tile_lat_min = (tile_sample_min / spatial_stride).max(2);
        let tile_lat_stride = (tile_sample_stride / spatial_stride).max(1);

        if h_lat <= tile_lat_min && w_lat <= tile_lat_min {
            return self.decode_inner(latents_ndhwc);
        }

        let target_h = h_lat * spatial_stride;
        let target_w = w_lat * spatial_stride;
        let step_out = tile_lat_stride * spatial_stride;
        let blend_len = (tile_lat_min - tile_lat_stride) * spatial_stride;

        let mut prev_row_strips: Vec<Array> = Vec::new();
        let mut result_rows: Vec<Array> = Vec::new();
        let mut y = 0;
        let mut ri = 0usize;
        while y < h_lat {
            let y_end = (y + tile_lat_min).min(h_lat);
            let mut next_row_strips: Vec<Array> = Vec::new();
            let mut prev_col_strip: Option<Array> = None;
            let mut result_cols: Vec<Array> = Vec::new();
            let mut x = 0;
            let mut ci = 0usize;
            while x < w_lat {
                let x_end = (x + tile_lat_min).min(w_lat);
                let tile_z =
                    latents_ndhwc.slice(&[0, 0, y, x, 0], &[b, t_lat, y_end, x_end, c_lat]);
                let raw_tile = self.decode_inner(&tile_z)?;
                raw_tile.eval();
                let (blended, next_bottom, next_right) = blend_streamed_tile(
                    (ri > 0).then(|| &prev_row_strips[ci]),
                    prev_col_strip.as_ref(),
                    raw_tile,
                    blend_len,
                    step_out,
                    b,
                );
                blended.eval();
                next_bottom.eval();
                next_right.eval();
                next_row_strips.push(next_bottom);
                prev_col_strip = Some(next_right);
                result_cols.push(blended);
                x += tile_lat_stride;
                ci += 1;
            }
            let row_band = ops::concatenate_owned_axis(&result_cols, 3);
            row_band.eval();
            result_rows.push(row_band);
            prev_row_strips = next_row_strips;
            y += tile_lat_stride;
            ri += 1;
        }

        let out = ops::concatenate_owned_axis(&result_rows, 2);
        let cropped = out.slice(
            &[0, 0, 0, 0, 0],
            &[
                b,
                out.dim(1),
                target_h.min(out.dim(2)),
                target_w.min(out.dim(3)),
                out.dim(4),
            ],
        );
        cropped.eval();
        clear_cache();
        Ok(cropped)
    }

    /// Deterministically encode `NDHWC` video `[B, F, H, W, 3]` through the full causal
    /// 3D LTX VAE encoder stack into normalized posterior-mode latents
    /// `[B, F_lat, H_lat, W_lat, latent_channels]`.
    pub fn encode_mode(&self, video_ndhwc: &Array) -> Result<Array> {
        let enc_in = self.enc_conv_in.as_ref().ok_or_else(|| {
            VideoError::InvalidConfig(
                "LtxVae3D encoder.conv_in is not loaded; cannot run causal 3D encode".into(),
            )
        })?;
        let enc_out = self.enc_conv_out.as_ref().ok_or_else(|| {
            VideoError::InvalidConfig(
                "LtxVae3D encoder.conv_out is not loaded; cannot run causal 3D encode".into(),
            )
        })?;

        let mut h = cast_if_needed(video_ndhwc.clone(), self.dtype);
        let p = self.config.patch_size as i32;
        if p > 1 && enc_in.weight.dim(4) == h.dim(4) * p * p {
            let (b, t, hh, ww, c) = (h.dim(0), h.dim(1), h.dim(2), h.dim(3), h.dim(4));
            if hh % p != 0 || ww % p != 0 {
                return Err(VideoError::InvalidInput(format!(
                    "LTX encoder input spatial dims ({hh}x{ww}) must be divisible by patch_size {p}"
                )));
            }
            h = h
                .reshape(&[b, t, hh / p, p, ww / p, p, c])
                .transpose_axes(&[0, 1, 2, 4, 6, 3, 5])
                .reshape(&[b, t, hh / p, ww / p, c * p * p]);
        }

        h = enc_in.forward(&h);
        for down in &self.enc_down_blocks {
            for res in &down.resnets {
                h = res.forward(&h);
            }
            if let Some(ref dc) = down.downsample_conv {
                h = dc.forward(&h);
                if down.st_scale {
                    h = space_to_depth_3d_causal(&h);
                }
            }
        }
        for res in &self.enc_mid_res {
            h = res.forward(&h);
        }
        h = nn::silu(&rms_norm_unit(&h, self.config.norm_eps));
        let moments = enc_out.forward(&h);
        let lat_c = self.config.latent_channels as i32;
        let mut z = if moments.dim(4) >= 2 * lat_c {
            ops::slice_axis(&moments, 4, 0, lat_c)
        } else {
            moments
        };
        if let (Some(mean), Some(std)) = (&self.latents_mean, &self.latents_std) {
            let safe_std = ops::maximum(std, &Array::from_f32(1e-6));
            z = z.subtract(mean).divide(&safe_std);
        }
        z = cast_if_needed(z, self.dtype);
        z.eval();
        Ok(z)
    }

    /// Approximate first-frame encode for partial checkpoints that omit `encoder.conv_out`.
    ///
    /// When the full causal 3D encoder stack is loaded ([`Self::has_full_encoder`]),
    /// delegates directly to [`Self::encode_mode`].
    pub fn encode_first_frame_approx(&self, frame_ndhwc: &Array, lat_h: i32, lat_w: i32) -> Array {
        if self.has_full_encoder()
            && let Ok(encoded) = self.encode_mode(frame_ndhwc)
        {
            return encoded;
        }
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

        let feat = if feat.dim(1) > 1 {
            ops::slice_axis(&feat, 1, 0, 1)
        } else {
            feat
        };
        let hh = feat.dim(2);
        let ww = feat.dim(3);
        let c_in = feat.dim(4);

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

        if let (Some(mean), Some(std)) = (&self.latents_mean, &self.latents_std) {
            let safe_std = ops::maximum(std, &Array::from_f32(1e-6));
            z = z.subtract(mean).divide(&safe_std);
        }
        cast_if_needed(z, self.dtype)
    }
}

/// Causal 3D space-to-depth downsampling `(2, 2, 2)` mirroring the LTX decoder's
/// depth-to-space upsampler. Pads frame 0 causally when `T` is odd (including `T = 1`).
fn space_to_depth_3d_causal(x: &Array) -> Array {
    let mut h = x.clone();
    let t = h.dim(1);
    if t % 2 != 0 {
        let first = ops::slice_axis(&h, 1, 0, 1);
        h = ops::concatenate_axis(&[&first, &h], 1);
    }
    let hh = h.dim(2);
    if hh % 2 != 0 {
        let last_row = ops::slice_axis(&h, 2, hh - 1, hh);
        h = ops::concatenate_axis(&[&h, &last_row], 2);
    }
    let ww = h.dim(3);
    if ww % 2 != 0 {
        let last_col = ops::slice_axis(&h, 3, ww - 1, ww);
        h = ops::concatenate_axis(&[&h, &last_col], 3);
    }
    let (b, t2, h2, w2, c) = (h.dim(0), h.dim(1), h.dim(2), h.dim(3), h.dim(4));
    h.reshape(&[b, t2 / 2, 2, h2 / 2, 2, w2 / 2, 2, c])
        .transpose_axes(&[0, 1, 3, 5, 2, 4, 6, 7])
        .reshape(&[b, t2 / 2, h2 / 2, w2 / 2, c * 8])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ltx_real_causal_3d_encoder_roundtrip_and_strict_weights() {
        let cfg = LtxVaeConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![4],
            spatio_temporal_scaling: vec![true],
            layers_per_block: vec![1],
            norm_eps: 1e-6,
            patch_size: 2,
            latents_mean: None,
            latents_std: None,
        };
        let make_weights = || {
            let mut t = HashMap::new();
            // Decoder (minimal)
            t.insert(
                "decoder.conv_in.weight".into(),
                Array::full(&[4, 4, 1, 1, 1], 0.05, Dtype::Float32.as_i32()),
            );
            t.insert(
                "decoder.conv_out.weight".into(),
                Array::full(&[12, 4, 1, 1, 1], 0.05, Dtype::Float32.as_i32()),
            );
            // Full causal 3D encoder: patchify(2): 3 -> 12ch -> conv_in(12->4) -> res -> ds(4->1, s2d -> 8ch) -> mid -> conv_out(8->8 [mean+logvar])
            t.insert(
                "encoder.conv_in.weight".into(),
                Array::full(&[4, 12, 1, 1, 1], 0.05, Dtype::Float32.as_i32()),
            );
            t.insert(
                "encoder.conv_in.bias".into(),
                Array::from_f32_slice(&[0.1, -0.2, 0.3, -0.1], &[4]),
            );
            t.insert(
                "encoder.down_blocks.0.resnets.0.conv1.weight".into(),
                Array::full(&[4, 4, 3, 3, 3], 0.02, Dtype::Float32.as_i32()),
            );
            t.insert(
                "encoder.down_blocks.0.resnets.0.conv2.weight".into(),
                Array::full(&[4, 4, 3, 3, 3], 0.02, Dtype::Float32.as_i32()),
            );
            t.insert(
                "encoder.down_blocks.0.downsamplers.0.conv.weight".into(),
                Array::full(&[1, 4, 1, 1, 1], 0.25, Dtype::Float32.as_i32()),
            );
            t.insert(
                "encoder.mid_block.resnets.0.conv1.weight".into(),
                Array::full(&[8, 8, 1, 1, 1], 0.03, Dtype::Float32.as_i32()),
            );
            t.insert(
                "encoder.mid_block.resnets.0.conv2.weight".into(),
                Array::full(&[8, 8, 1, 1, 1], 0.03, Dtype::Float32.as_i32()),
            );
            t.insert(
                "encoder.conv_out.weight".into(),
                Array::full(&[8, 8, 1, 1, 1], 0.1, Dtype::Float32.as_i32()),
            );
            t.insert(
                "encoder.conv_out.bias".into(),
                Array::from_f32_slice(&[0.1, 0.2, -0.1, -0.2, 0.0, 0.0, 0.0, 0.0], &[8]),
            );
            t
        };

        let mut weights = make_weights();
        let vae = LtxVae3D::from_tensors(cfg.clone(), &mut weights, Dtype::Float32).unwrap();
        assert!(vae.has_full_encoder());

        // Single frame [1, 1, 8, 8, 3] -> patch(2): [1, 1, 4, 4, 12] -> s2d(2,2,2): [1, 1, 2, 2, 8] -> [1, 1, 2, 2, 4]
        let frame_vals: Vec<f32> = (0..(8 * 8 * 3))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let frame = Array::from_f32_slice(&frame_vals, &[1, 1, 8, 8, 3]);
        let z = vae.encode_mode(&frame).unwrap();
        assert_eq!(z.shape(), &[1, 1, 2, 2, 4]);
        assert!(z.as_slice::<f32>().iter().all(|v| v.is_finite()));
        assert!(z.as_slice::<f32>().iter().any(|v| v.abs() > 1e-4));

        // 5-frame causal clip -> t=5 padded to 6 -> t_lat=3
        let clip = Array::ones(&[1, 5, 8, 8, 3], Dtype::Float32.as_i32());
        let z_clip = vae.encode_mode(&clip).unwrap();
        assert_eq!(z_clip.shape(), &[1, 3, 2, 2, 4]);

        // Unexpected tensor must fail ensure_all_consumed
        let mut stray = make_weights();
        stray.insert(
            "unexpected.extra.weight".into(),
            Array::zeros(&[1], Dtype::Float32.as_i32()),
        );
        assert!(LtxVae3D::from_tensors(cfg, &mut stray, Dtype::Float32).is_err());
    }

    #[test]
    fn ltx_rope_fractional_max_pos_and_interleaved_rotation() {
        let cfg_a = LtxTransformerConfig {
            attention_head_dim: 12,
            patch_size: 1,
            patch_size_t: 1,
            max_pos: [20.0, 256.0, 256.0],
            rope_interpolation_scale: [8.0 / 24.0, 32.0, 32.0],
            ..Default::default()
        };
        let cfg_b = LtxTransformerConfig {
            patch_size: 2,
            max_pos: [20.0, 512.0, 512.0],
            ..cfg_a.clone()
        };
        let (cos_a, sin_a) = build_ltx_rope_3d(2, 2, 2, 12, &cfg_a);
        let (cos_b, sin_b) = build_ltx_rope_3d(2, 2, 2, 12, &cfg_b);
        assert_eq!(cos_a.shape(), &[8, 6]);
        assert_eq!(sin_a.shape(), &[8, 6]);
        // Doubling both patch_size and spatial max_pos leaves spatial frac_pos identical!
        let max_cos_diff = cos_a
            .as_slice::<f32>()
            .iter()
            .zip(cos_b.as_slice::<f32>().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_sin_diff = sin_a
            .as_slice::<f32>()
            .iter()
            .zip(sin_b.as_slice::<f32>().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_cos_diff < 1e-6 && max_sin_diff < 1e-6,
            "patch_size/max_pos invariance broken: cos={max_cos_diff} sin={max_sin_diff}"
        );

        // Changing max_pos alone must change fractional RoPE angles.
        let cfg_c = LtxTransformerConfig {
            max_pos: [20.0, 1024.0, 1024.0],
            ..cfg_a.clone()
        };
        let (cos_c, _) = build_ltx_rope_3d(2, 2, 2, 12, &cfg_c);
        let diff_c = cos_a.subtract(&cos_c).abs_val().mean_all();
        diff_c.eval();
        assert!(
            diff_c.item_f32() > 1e-3,
            "max_pos must scale RoPE positions"
        );

        // Verify interleaved rotation matches analytical (x_e * c - x_o * s, x_e * s + x_o * c).
        let x_data: Vec<f32> = (0..(8 * 12)).map(|i| (i as f32 - 48.0) * 0.05).collect();
        let x = Array::from_f32_slice(&x_data, &[1, 8, 1, 12]);
        let rot = apply_rope_interleaved_bnhd(&x, &cos_a, &sin_a, Dtype::Float32).unwrap();
        rot.eval();
        assert_eq!(rot.shape(), &[1, 1, 8, 12]);
        let r = rot.as_slice::<f32>();
        let ca = cos_a.as_slice::<f32>();
        let sa = sin_a.as_slice::<f32>();
        for n in 0..8 {
            for p in 0..6 {
                let xe = x_data[n * 12 + 2 * p];
                let xo = x_data[n * 12 + 2 * p + 1];
                let c = ca[n * 6 + p];
                let s = sa[n * 6 + p];
                assert!((r[n * 12 + 2 * p] - (xe * c - xo * s)).abs() < 1e-5);
                assert!((r[n * 12 + 2 * p + 1] - (xe * s + xo * c)).abs() < 1e-5);
            }
        }
    }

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
