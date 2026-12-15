//! Wan2.1 / Wan2.2 3D Patch Diffusion Transformer (`WanTransformer3DModel`).
//!
//! Supports:
//! - Dense `Wan2.2-TI2V-5B` (`in_channels = 48`, `num_layers = 30`, `dim = 3072`,
//!   per-token `temb` with `expand_timesteps`),
//! - Dual-expert `Wan2.2-T2V-A14B` / `Wan2.2-I2V-A14B` (`num_layers = 40`,
//!   `dim = 5120`, `in_channels = 16` or `36`),
//! - Diffusers keys, raw `WanModel` keys, FP8 `scale_weight`, GGUF (`Q8_0` direct
//!   repack via [`pmetal_image::gguf`]), and on-load MLX quantization.

use std::collections::HashMap;
use std::path::Path;

use pmetal_image::QuantizationMode;
use pmetal_image::gguf::load_gguf_tensors_with_packing;
use pmetal_image::kernels::rope_3d_interleaved_bhnd;
use pmetal_image::weights::{
    SavedQuantConfig, cast_if_needed, ensure_all_consumed, expect_shape, find_gguf_file,
    load_component_tensors, load_linear_maybe_quantized, take_tensor,
};
use pmetal_runtime::QuantizedMode;
use pmetal_runtime::compat::nn::Linear;
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_runtime::inline_array::clear_cache;
use pmetal_runtime::native_weight::QuantParams;

use crate::config::WanTransformerConfig;
use crate::error::{Result, VideoError};

const WAN_ROPE_THETA: f64 = 10000.0;

fn quant_params_for(quant: QuantizationMode) -> Option<QuantParams> {
    match quant {
        QuantizationMode::None => None,
        QuantizationMode::Q8 => Some(QuantParams {
            bits: 8,
            group_size: 64,
            mode: QuantizedMode::Affine,
        }),
        QuantizationMode::Q4 => Some(QuantParams {
            bits: 4,
            group_size: 64,
            mode: QuantizedMode::Affine,
        }),
        QuantizationMode::Mxfp4 => Some(QuantParams {
            bits: 4,
            group_size: 32,
            mode: QuantizedMode::Mxfp4,
        }),
        QuantizationMode::Nvfp4 => Some(QuantParams {
            bits: 4,
            group_size: 16,
            mode: QuantizedMode::Nvfp4,
        }),
    }
}

fn eval_linear(l: &Linear) {
    l.weight.value.eval();
    if let Some(ref b) = l.bias.value {
        b.eval();
    }
    if let Some(ref q) = l.quant {
        q.scales.eval();
        if let Some(ref qb) = q.biases {
            qb.eval();
        }
        if let Some(ref ts) = q.tensor_scale {
            ts.eval();
        }
    }
}

fn maybe_quantize_linear(linear: &mut Linear, quant: QuantizationMode) -> Result<()> {
    if let Some(params) = quant_params_for(quant)
        && linear.quant.is_none()
    {
        linear.quantize(params)?;
    }
    eval_linear(linear);
    Ok(())
}

/// Normalize raw `WanModel` tensor names into Diffusers `WanTransformer3DModel` names
/// while passing canonical Diffusers names through unchanged.
pub(crate) fn normalize_wan_key(raw: &str) -> String {
    let k = raw
        .strip_prefix("model.diffusion_model.")
        .or_else(|| raw.strip_prefix("diffusion_model."))
        .or_else(|| raw.strip_prefix("transformer."))
        .unwrap_or(raw);

    if let Some(rest) = k.strip_prefix("text_embedding.0.") {
        return format!("condition_embedder.text_embedder.linear_1.{rest}");
    }
    if let Some(rest) = k.strip_prefix("text_embedding.2.") {
        return format!("condition_embedder.text_embedder.linear_2.{rest}");
    }
    if let Some(rest) = k.strip_prefix("time_embedding.0.") {
        return format!("condition_embedder.time_embedder.linear_1.{rest}");
    }
    if let Some(rest) = k.strip_prefix("time_embedding.2.") {
        return format!("condition_embedder.time_embedder.linear_2.{rest}");
    }
    if let Some(rest) = k.strip_prefix("time_projection.1.") {
        return format!("condition_embedder.time_proj.{rest}");
    }
    if let Some(rest) = k.strip_prefix("head.head.") {
        return format!("proj_out.{rest}");
    }
    if k == "head.modulation" {
        return "scale_shift_table".to_string();
    }
    if let Some(rest) = k.strip_prefix("blocks.")
        && let Some((idx, tail)) = rest.split_once('.')
    {
        if let Some(r) = tail.strip_prefix("self_attn.o.") {
            return format!("blocks.{idx}.attn1.to_out.0.{r}");
        }
        if let Some(r) = tail.strip_prefix("self_attn.") {
            let mapped = if let Some(s) = r.strip_prefix("q.") {
                format!("to_q.{s}")
            } else if let Some(s) = r.strip_prefix("k.") {
                format!("to_k.{s}")
            } else if let Some(s) = r.strip_prefix("v.") {
                format!("to_v.{s}")
            } else {
                r.to_string()
            };
            return format!("blocks.{idx}.attn1.{mapped}");
        }
        if let Some(r) = tail.strip_prefix("cross_attn.o.") {
            return format!("blocks.{idx}.attn2.to_out.0.{r}");
        }
        if let Some(r) = tail.strip_prefix("cross_attn.") {
            let mapped = if let Some(s) = r.strip_prefix("q.") {
                format!("to_q.{s}")
            } else if let Some(s) = r.strip_prefix("k.") {
                format!("to_k.{s}")
            } else if let Some(s) = r.strip_prefix("v.") {
                format!("to_v.{s}")
            } else {
                r.to_string()
            };
            return format!("blocks.{idx}.attn2.{mapped}");
        }
        if let Some(r) = tail.strip_prefix("ffn.0.") {
            return format!("blocks.{idx}.ffn.net.0.proj.{r}");
        }
        if let Some(r) = tail.strip_prefix("ffn.2.") {
            return format!("blocks.{idx}.ffn.net.2.{r}");
        }
        if tail == "modulation" {
            return format!("blocks.{idx}.scale_shift_table");
        }
    }
    k.to_string()
}

fn sinusoidal_timestep_embedding(timesteps: &Array, freq_dim: usize) -> Array {
    let half = freq_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (-WAN_ROPE_THETA.ln() * (i as f64) / (half as f64)).exp() as f32)
        .collect();
    let freqs = Array::from_slice(&inv_freq, &[1, half as i32]);
    let ts = cast_if_needed(timesteps.reshape(&[-1, 1]), Dtype::Float32);
    let args = ts.multiply(&freqs);
    // flip_sin_to_cos = True -> [cos, sin]
    ops::concatenate_owned_axis(&[args.cos(), args.sin()], -1)
}

fn rms_norm_f32(x: &Array, weight: &Array, eps: f32) -> Array {
    let in_dtype = x.dtype();
    let x_f32 = cast_if_needed(x.clone(), Dtype::Float32);
    let rms = x_f32
        .square()
        .mean_axis(-1, true)
        .add(&Array::from_f32(eps))
        .sqrt();
    let normed = cast_if_needed(x_f32.divide(&rms), in_dtype);
    normed.multiply(weight)
}

fn layer_norm_f32_unaffine(x: &Array, eps: f32) -> Array {
    let x_f32 = cast_if_needed(x.clone(), Dtype::Float32);
    let mean = x_f32.mean_axis(-1, true);
    let diff = x_f32.subtract(&mean);
    let var = diff.square().mean_axis(-1, true);
    diff.divide(&var.add(&Array::from_f32(eps)).sqrt())
}

fn layer_norm_f32_affine(x: &Array, w: &Array, b: &Array, eps: f32) -> Array {
    let normed = layer_norm_f32_unaffine(x, eps);
    normed.multiply(w).add(b)
}

/// Precompute 3D Wan RoPE `(cos, sin)` tables `[N, head_dim / 2]` matching `WanRotaryPosEmbed`.
pub(crate) fn compute_wan_rope_3d(
    head_dim: usize,
    t_patches: usize,
    h_patches: usize,
    w_patches: usize,
) -> (Array, Array) {
    let h_dim = 2 * (head_dim / 6);
    let w_dim = h_dim;
    let t_dim = head_dim - h_dim - w_dim;
    let axis_tables = |axis_len: usize, dim: usize| -> (Vec<f32>, Vec<f32>) {
        let half = dim / 2;
        let inv: Vec<f64> = (0..half)
            .map(|i| 1.0 / WAN_ROPE_THETA.powf((2 * i) as f64 / (dim as f64)))
            .collect();
        let mut cos = Vec::with_capacity(axis_len * half);
        let mut sin = Vec::with_capacity(axis_len * half);
        for pos in 0..axis_len {
            let p = pos as f64;
            for &f in &inv {
                let ang = p * f;
                cos.push(ang.cos() as f32);
                sin.push(ang.sin() as f32);
            }
        }
        (cos, sin)
    };

    let (t_cos, t_sin) = axis_tables(t_patches, t_dim);
    let (h_cos, h_sin) = axis_tables(h_patches, h_dim);
    let (w_cos, w_sin) = axis_tables(w_patches, w_dim);

    let half_total = head_dim / 2;
    let (ht, hh, hw) = (t_dim / 2, h_dim / 2, w_dim / 2);
    let total_tokens = t_patches * h_patches * w_patches;
    let mut all_cos = Vec::with_capacity(total_tokens * half_total);
    let mut all_sin = Vec::with_capacity(total_tokens * half_total);

    for tf in 0..t_patches {
        let tc = &t_cos[tf * ht..(tf + 1) * ht];
        let ts = &t_sin[tf * ht..(tf + 1) * ht];
        for hf in 0..h_patches {
            let hc = &h_cos[hf * hh..(hf + 1) * hh];
            let hs = &h_sin[hf * hh..(hf + 1) * hh];
            for wf in 0..w_patches {
                let wc = &w_cos[wf * hw..(wf + 1) * hw];
                let ws = &w_sin[wf * hw..(wf + 1) * hw];
                all_cos.extend_from_slice(tc);
                all_cos.extend_from_slice(hc);
                all_cos.extend_from_slice(wc);
                all_sin.extend_from_slice(ts);
                all_sin.extend_from_slice(hs);
                all_sin.extend_from_slice(ws);
            }
        }
    }
    let cos = Array::from_slice(&all_cos, &[total_tokens as i32, half_total as i32]);
    let sin = Array::from_slice(&all_sin, &[total_tokens as i32, half_total as i32]);
    (cos, sin)
}

struct ConditionEmbedder {
    time_1: Linear,
    time_2: Linear,
    time_proj: Linear,
    text_1: Linear,
    text_2: Linear,
}

impl ConditionEmbedder {
    fn load(
        tensors: &mut HashMap<String, Array>,
        cfg: &WanTransformerConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let dim = cfg.inner_dim();
        let time_1 = load_linear_maybe_quantized(
            tensors,
            "condition_embedder.time_embedder.linear_1",
            dim,
            cfg.freq_dim,
            true,
            Dtype::Float32,
            None,
        )?;
        let time_2 = load_linear_maybe_quantized(
            tensors,
            "condition_embedder.time_embedder.linear_2",
            dim,
            dim,
            true,
            Dtype::Float32,
            None,
        )?;
        let time_proj = load_linear_maybe_quantized(
            tensors,
            "condition_embedder.time_proj",
            6 * dim,
            dim,
            true,
            Dtype::Float32,
            None,
        )?;
        let text_1 = load_linear_maybe_quantized(
            tensors,
            "condition_embedder.text_embedder.linear_1",
            dim,
            cfg.text_dim,
            true,
            dtype,
            None,
        )?;
        let text_2 = load_linear_maybe_quantized(
            tensors,
            "condition_embedder.text_embedder.linear_2",
            dim,
            dim,
            true,
            dtype,
            None,
        )?;
        Ok(Self {
            time_1,
            time_2,
            time_proj,
            text_1,
            text_2,
        })
    }

    fn forward(
        &self,
        timestep_flat: &Array,
        batch_size: i32,
        ts_seq_len: Option<i32>,
        encoder_hidden_states: &Array,
        freq_dim: usize,
        compute_dtype: Dtype,
    ) -> Result<(Array, Array, Array)> {
        let emb = sinusoidal_timestep_embedding(timestep_flat, freq_dim);
        let t_h = pmetal_runtime::compat::nn::silu(&self.time_1.forward(&emb));
        let mut temb = self.time_2.forward(&t_h);
        if let Some(seq_len) = ts_seq_len {
            let d = temb.dim(-1);
            temb = temb.reshape(&[batch_size, seq_len, d]);
        }
        let tp = self
            .time_proj
            .forward(&pmetal_runtime::compat::nn::silu(&temb));

        let enc_in = cast_if_needed(encoder_hidden_states.clone(), compute_dtype);
        let txt_h =
            pmetal_runtime::compat::nn::gelu_tanh_approximate(&self.text_1.forward(&enc_in));
        let txt_h = cast_if_needed(txt_h, compute_dtype);
        let txt = self.text_2.forward(&txt_h);
        Ok((temb, tp, txt))
    }
}

struct WanAttention {
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    norm_q: Array,
    norm_k: Array,
}

impl WanAttention {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        dim: usize,
        dtype: Dtype,
        quant: QuantizationMode,
        saved_quant: Option<&SavedQuantConfig>,
    ) -> Result<Self> {
        let mut to_q = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.to_q"),
            dim,
            dim,
            true,
            dtype,
            saved_quant,
        )?;
        let mut to_k = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.to_k"),
            dim,
            dim,
            true,
            dtype,
            saved_quant,
        )?;
        let mut to_v = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.to_v"),
            dim,
            dim,
            true,
            dtype,
            saved_quant,
        )?;
        let mut to_out = load_linear_maybe_quantized(
            tensors,
            &format!("{prefix}.to_out.0"),
            dim,
            dim,
            true,
            dtype,
            saved_quant,
        )?;
        maybe_quantize_linear(&mut to_q, quant)?;
        maybe_quantize_linear(&mut to_k, quant)?;
        maybe_quantize_linear(&mut to_v, quant)?;
        maybe_quantize_linear(&mut to_out, quant)?;

        let nq_k = format!("{prefix}.norm_q.weight");
        let nk_k = format!("{prefix}.norm_k.weight");
        let norm_q = take_tensor(tensors, &nq_k)?;
        let norm_k = take_tensor(tensors, &nk_k)?;
        expect_shape(&norm_q, &[dim as i32], &nq_k)?;
        expect_shape(&norm_k, &[dim as i32], &nk_k)?;
        let norm_q = cast_if_needed(norm_q, dtype);
        let norm_k = cast_if_needed(norm_k, dtype);
        norm_q.eval();
        norm_k.eval();

        Ok(Self {
            to_q,
            to_k,
            to_v,
            to_out,
            norm_q,
            norm_k,
        })
    }

    fn forward_self(
        &self,
        hidden: &Array,
        rope: (&Array, &Array),
        heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<Array> {
        let (b, n, dim) = (hidden.dim(0), hidden.dim(1), hidden.dim(2));
        let q = rms_norm_f32(&self.to_q.forward(hidden), &self.norm_q, eps)
            .reshape(&[b, n, heads, head_dim]);
        let k = rms_norm_f32(&self.to_k.forward(hidden), &self.norm_k, eps)
            .reshape(&[b, n, heads, head_dim]);
        let v = self
            .to_v
            .forward(hidden)
            .reshape(&[b, n, heads, head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        let q_rot = rope_3d_interleaved_bhnd(&q, rope.0, rope.1, hidden.dtype())?;
        let k_rot = rope_3d_interleaved_bhnd(&k, rope.0, rope.1, hidden.dtype())?;

        let scale = 1.0 / (head_dim as f32).sqrt();
        let out = q_rot
            .sdpa(&k_rot, &v, scale, "")
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, n, dim]);
        Ok(self.to_out.forward(&out))
    }

    fn forward_cross(
        &self,
        hidden: &Array,
        ctx: &Array,
        heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<Array> {
        let (b, n, dim) = (hidden.dim(0), hidden.dim(1), hidden.dim(2));
        let m = ctx.dim(1);
        let q = rms_norm_f32(&self.to_q.forward(hidden), &self.norm_q, eps)
            .reshape(&[b, n, heads, head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let k = rms_norm_f32(&self.to_k.forward(ctx), &self.norm_k, eps)
            .reshape(&[b, m, heads, head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .to_v
            .forward(ctx)
            .reshape(&[b, m, heads, head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        let scale = 1.0 / (head_dim as f32).sqrt();
        let out = q
            .sdpa(&k, &v, scale, "")
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, n, dim]);
        Ok(self.to_out.forward(&out))
    }
}

struct WanBlock {
    scale_shift_table: Array,
    attn1: WanAttention,
    norm2_w: Option<Array>,
    norm2_b: Option<Array>,
    attn2: WanAttention,
    ffn_in: Linear,
    ffn_out: Linear,
}

impl WanBlock {
    fn load(
        tensors: &mut HashMap<String, Array>,
        idx: usize,
        cfg: &WanTransformerConfig,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let p = format!("blocks.{idx}");
        let dim = cfg.inner_dim();
        let sq = cfg.pmetal_quantization.as_ref();

        let sst_key = format!("{p}.scale_shift_table");
        let sst = take_tensor(tensors, &sst_key)?;
        expect_shape(&sst, &[1, 6, dim as i32], &sst_key)?;
        let scale_shift_table = cast_if_needed(sst, Dtype::Float32);
        scale_shift_table.eval();

        let attn1 = WanAttention::load(tensors, &format!("{p}.attn1"), dim, dtype, quant, sq)?;
        let (norm2_w, norm2_b) = if cfg.cross_attn_norm {
            let nw = cast_if_needed(
                take_tensor(tensors, &format!("{p}.norm2.weight"))?,
                Dtype::Float32,
            );
            let nb = cast_if_needed(
                take_tensor(tensors, &format!("{p}.norm2.bias"))?,
                Dtype::Float32,
            );
            nw.eval();
            nb.eval();
            (Some(nw), Some(nb))
        } else {
            (None, None)
        };
        let attn2 = WanAttention::load(tensors, &format!("{p}.attn2"), dim, dtype, quant, sq)?;

        let mut ffn_in = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.ffn.net.0.proj"),
            cfg.ffn_dim,
            dim,
            true,
            dtype,
            sq,
        )?;
        let mut ffn_out = load_linear_maybe_quantized(
            tensors,
            &format!("{p}.ffn.net.2"),
            dim,
            cfg.ffn_dim,
            true,
            dtype,
            sq,
        )?;
        maybe_quantize_linear(&mut ffn_in, quant)?;
        maybe_quantize_linear(&mut ffn_out, quant)?;

        Ok(Self {
            scale_shift_table,
            attn1,
            norm2_w,
            norm2_b,
            attn2,
            ffn_in,
            ffn_out,
        })
    }

    fn forward(
        &self,
        hidden: &Array,
        enc_hidden: &Array,
        temb_proj: &Array,
        rope: (&Array, &Array),
        cfg: &WanTransformerConfig,
    ) -> Result<Array> {
        let heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.effective_head_dim() as i32;
        let dtype = hidden.dtype();
        let eps = cfg.eps;

        let temb_f32 = cast_if_needed(temb_proj.clone(), Dtype::Float32);
        let (mods, chunk_axis) = if temb_f32.ndim() == 4 {
            // TI2V-5B: temb [B, seq_len, 6, dim], table [1, 1, 6, dim]
            (self.scale_shift_table.expand_dims(0).add(&temb_f32), 2)
        } else {
            // A14B / Wan2.1: temb [B, 6, dim], table [1, 6, dim]
            (self.scale_shift_table.add(&temb_f32), 1)
        };
        let parts = ops::split(&mods, 6, chunk_axis);
        let unwrap_slice = |a: &Array| -> Array { a.squeeze_axes(&[chunk_axis]) };
        let shift_msa = unwrap_slice(&parts[0]);
        let scale_msa = unwrap_slice(&parts[1]);
        let gate_msa = unwrap_slice(&parts[2]);
        let c_shift_msa = unwrap_slice(&parts[3]);
        let c_scale_msa = unwrap_slice(&parts[4]);
        let c_gate_msa = unwrap_slice(&parts[5]);

        let ones = Array::from_f32(1.0);
        // 1. Self-attention
        let n1 = layer_norm_f32_unaffine(hidden, eps)
            .multiply(&ones.add(&scale_msa))
            .add(&shift_msa);
        let sa = self
            .attn1
            .forward_self(&cast_if_needed(n1, dtype), rope, heads, head_dim, eps)?;
        let h_after_sa = cast_if_needed(hidden.clone(), Dtype::Float32)
            .add(&cast_if_needed(sa, Dtype::Float32).multiply(&gate_msa));
        let h_after_sa_dt = cast_if_needed(h_after_sa.clone(), dtype);

        // 2. Cross-attention
        let n2 = match (&self.norm2_w, &self.norm2_b) {
            (Some(w), Some(b)) => layer_norm_f32_affine(&h_after_sa_dt, w, b, eps),
            _ => cast_if_needed(h_after_sa_dt.clone(), Dtype::Float32),
        };
        let ca = self.attn2.forward_cross(
            &cast_if_needed(n2, dtype),
            enc_hidden,
            heads,
            head_dim,
            eps,
        )?;
        let h_after_ca = h_after_sa_dt.add(&ca);

        // 3. Feed-forward (gelu-approximate)
        let n3 = layer_norm_f32_unaffine(&h_after_ca, eps)
            .multiply(&ones.add(&c_scale_msa))
            .add(&c_shift_msa);
        let ffn_h = pmetal_runtime::compat::nn::gelu_tanh_approximate(
            &self.ffn_in.forward(&cast_if_needed(n3, dtype)),
        );
        let ffn_out = self.ffn_out.forward(&cast_if_needed(ffn_h, dtype));
        let out = cast_if_needed(h_after_ca, Dtype::Float32)
            .add(&cast_if_needed(ffn_out, Dtype::Float32).multiply(&c_gate_msa));
        Ok(cast_if_needed(out, dtype))
    }
}

/// Wan2.1 / Wan2.2 3D patch Diffusion Transformer.
pub struct WanTransformer3D {
    /// Loaded transformer configuration.
    pub config: WanTransformerConfig,
    patch_weight: Array,
    patch_bias: Array,
    condition_embedder: ConditionEmbedder,
    blocks: Vec<WanBlock>,
    scale_shift_table: Array,
    proj_out: Linear,
    dtype: Dtype,
}

impl WanTransformer3D {
    /// Load a transformer component directory (safetensors, FP8, saved quant, or GGUF).
    pub fn from_dir(component_dir: &Path, quant: QuantizationMode) -> Result<Self> {
        let mut cfg: WanTransformerConfig =
            crate::config::read_json(&component_dir.join("config.json"))?;
        let dtype = Dtype::Bfloat16;
        let effective_quant = if cfg.pmetal_quantization.is_some() {
            QuantizationMode::None
        } else {
            quant
        };

        let raw_tensors = if let Ok(mut raw) = load_component_tensors(component_dir, dtype) {
            raw.drain()
                .map(|(k, v)| (normalize_wan_key(&k), v))
                .collect()
        } else if let Some(gguf_path) = find_gguf_file(component_dir)? {
            let (packed, maybe_sq) = load_gguf_tensors_with_packing(
                &gguf_path,
                dtype,
                cfg.pmetal_quantization.is_none(),
            )?;
            if cfg.pmetal_quantization.is_none()
                && let Some(sq) = maybe_sq
            {
                cfg.pmetal_quantization = Some(sq);
            }
            packed
                .into_iter()
                .map(|(k, v)| (normalize_wan_key(&k), v))
                .collect()
        } else {
            return Err(VideoError::WeightLoad(format!(
                "no safetensors or gguf weights found in {}",
                component_dir.display()
            )));
        };

        Self::from_tensors(cfg, raw_tensors, dtype, effective_quant)
    }

    pub(crate) fn from_tensors(
        cfg: WanTransformerConfig,
        mut tensors: HashMap<String, Array>,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let dim = cfg.inner_dim();
        let [pt, ph, pw] = cfg.patch_size;

        let pw_raw = take_tensor(&mut tensors, "patch_embedding.weight")?;
        expect_shape(
            &pw_raw,
            &[
                dim as i32,
                cfg.in_channels as i32,
                pt as i32,
                ph as i32,
                pw as i32,
            ],
            "patch_embedding.weight",
        )?;
        // OIDHW -> ODHWI for MLX conv3d
        let patch_weight = cast_if_needed(pw_raw.transpose_axes(&[0, 2, 3, 4, 1]), dtype);
        patch_weight.eval();
        let pb_raw = take_tensor(&mut tensors, "patch_embedding.bias")?;
        expect_shape(&pb_raw, &[dim as i32], "patch_embedding.bias")?;
        let patch_bias = cast_if_needed(pb_raw.reshape(&[1, 1, 1, 1, dim as i32]), dtype);
        patch_bias.eval();

        let condition_embedder = ConditionEmbedder::load(&mut tensors, &cfg, dtype)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for idx in 0..cfg.num_layers {
            blocks.push(WanBlock::load(&mut tensors, idx, &cfg, dtype, quant)?);
            if quant != QuantizationMode::None {
                clear_cache();
            }
        }

        let sst = take_tensor(&mut tensors, "scale_shift_table")?;
        expect_shape(&sst, &[1, 2, dim as i32], "scale_shift_table")?;
        let scale_shift_table = cast_if_needed(sst, Dtype::Float32);
        scale_shift_table.eval();

        let patch_vol = pt * ph * pw * cfg.out_channels;
        let proj_out = load_linear_maybe_quantized(
            &mut tensors,
            "proj_out",
            patch_vol,
            dim,
            true,
            dtype,
            cfg.pmetal_quantization.as_ref(),
        )?;

        ensure_all_consumed(&tensors, "WanTransformer3D")?;
        Ok(Self {
            config: cfg,
            patch_weight,
            patch_bias,
            condition_embedder,
            blocks,
            scale_shift_table,
            proj_out,
            dtype,
        })
    }

    /// Run a forward denoising prediction in **NDHWC** layout:
    /// - `hidden_states`: `[B, F_lat, H_lat, W_lat, in_channels]`
    /// - `timestep`: `[B]` or `[B, seq_len]` (`TI2V-5B` `expand_timesteps`)
    /// - `encoder_hidden_states`: `[B, txt_len, text_dim]`
    ///
    /// Returns `[B, F_lat, H_lat, W_lat, out_channels]`.
    pub fn forward_ndhwc(
        &self,
        hidden_states: &Array,
        timestep: &Array,
        encoder_hidden_states: &Array,
    ) -> Result<Array> {
        let s = hidden_states.shape();
        let (b, f, h, w) = (s[0], s[1], s[2], s[3]);
        let [pt, ph, pw] = [
            self.config.patch_size[0] as i32,
            self.config.patch_size[1] as i32,
            self.config.patch_size[2] as i32,
        ];
        let (pf, ph_p, pw_p) = (f / pt, h / ph, w / pw);
        let seq_len = (pf * ph_p * pw_p) as usize;

        let (rope_cos, rope_sin) = compute_wan_rope_3d(
            self.config.effective_head_dim(),
            pf as usize,
            ph_p as usize,
            pw_p as usize,
        );

        let x_in = cast_if_needed(hidden_states.clone(), self.dtype);
        let patched = x_in
            .conv3d(&self.patch_weight, [pt, ph, pw], [0, 0, 0], [1, 1, 1], 1)
            .add(&self.patch_bias);
        let dim = self.config.inner_dim() as i32;
        let mut tokens = patched.reshape(&[b, seq_len as i32, dim]);

        let (ts_flat, ts_seq) = if timestep.ndim() == 2 {
            (timestep.reshape(&[-1]), Some(timestep.dim(1)))
        } else {
            (timestep.clone(), None)
        };
        let (temb, temb_proj, txt) = self.condition_embedder.forward(
            &ts_flat,
            b,
            ts_seq,
            encoder_hidden_states,
            self.config.freq_dim,
            self.dtype,
        )?;
        let temb_proj = if let Some(s_len) = ts_seq {
            temb_proj.reshape(&[b, s_len, 6, dim])
        } else {
            temb_proj.reshape(&[b, 6, dim])
        };

        for block in &self.blocks {
            tokens = block.forward(
                &tokens,
                &txt,
                &temb_proj,
                (&rope_cos, &rope_sin),
                &self.config,
            )?;
        }

        let temb_f32 = cast_if_needed(temb, Dtype::Float32);
        let (out_mods, out_axis) = if temb_f32.ndim() == 3 {
            // [B, seq_len, 2, dim]
            (
                self.scale_shift_table
                    .expand_dims(0)
                    .add(&temb_f32.expand_dims(2)),
                2,
            )
        } else {
            // [B, 2, dim]
            (self.scale_shift_table.add(&temb_f32.expand_dims(1)), 1)
        };
        let parts = ops::split(&out_mods, 2, out_axis);
        let shift = parts[0].squeeze_axes(&[out_axis]);
        let scale = parts[1].squeeze_axes(&[out_axis]);
        let ones = Array::from_f32(1.0);
        let normed = layer_norm_f32_unaffine(&tokens, self.config.eps)
            .multiply(&ones.add(&scale))
            .add(&shift);
        let projected = self.proj_out.forward(&cast_if_needed(normed, self.dtype));

        let out_c = self.config.out_channels as i32;
        let unpatched = projected
            .reshape(&[b, pf, ph_p, pw_p, pt, ph, pw, out_c])
            .transpose_axes(&[0, 1, 4, 2, 5, 3, 6, 7])
            .reshape(&[b, f, h, w, out_c]);
        Ok(cast_if_needed(unpatched, Dtype::Float32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_raw_and_diffusers_keys_align() {
        assert_eq!(
            normalize_wan_key("model.diffusion_model.blocks.0.self_attn.q.weight"),
            "blocks.0.attn1.to_q.weight"
        );
        assert_eq!(
            normalize_wan_key("blocks.3.cross_attn.o.bias"),
            "blocks.3.attn2.to_out.0.bias"
        );
        assert_eq!(
            normalize_wan_key("blocks.2.ffn.0.weight"),
            "blocks.2.ffn.net.0.proj.weight"
        );
        assert_eq!(normalize_wan_key("head.modulation"), "scale_shift_table");
    }

    #[test]
    fn synthetic_ti2v_and_a14b_forward_shapes_match() {
        for (in_c, out_c, expand_ts) in [(48usize, 48usize, true), (36usize, 16usize, false)] {
            let cfg = WanTransformerConfig {
                num_attention_heads: 2,
                attention_head_dim: 12,
                in_channels: in_c,
                out_channels: out_c,
                text_dim: 8,
                freq_dim: 8,
                ffn_dim: 16,
                num_layers: 1,
                patch_size: [1, 2, 2],
                cross_attn_norm: true,
                eps: 1e-6,
                rope_max_seq_len: 64,
                dim: None,
                added_kv_proj_dim: None,
                image_dim: None,
                pmetal_quantization: None,
            };
            let dim = cfg.inner_dim();
            let mut t = HashMap::new();
            t.insert(
                "patch_embedding.weight".into(),
                Array::ones(
                    &[dim as i32, in_c as i32, 1, 2, 2],
                    Dtype::Bfloat16.as_i32(),
                ),
            );
            t.insert(
                "patch_embedding.bias".into(),
                Array::zeros(&[dim as i32], Dtype::Bfloat16.as_i32()),
            );
            t.insert(
                "condition_embedder.time_embedder.linear_1.weight".into(),
                Array::ones(&[dim as i32, 8], Dtype::Float32.as_i32()),
            );
            t.insert(
                "condition_embedder.time_embedder.linear_1.bias".into(),
                Array::zeros(&[dim as i32], Dtype::Float32.as_i32()),
            );
            t.insert(
                "condition_embedder.time_embedder.linear_2.weight".into(),
                Array::ones(&[dim as i32, dim as i32], Dtype::Float32.as_i32()),
            );
            t.insert(
                "condition_embedder.time_embedder.linear_2.bias".into(),
                Array::zeros(&[dim as i32], Dtype::Float32.as_i32()),
            );
            t.insert(
                "condition_embedder.time_proj.weight".into(),
                Array::ones(&[(6 * dim) as i32, dim as i32], Dtype::Float32.as_i32()),
            );
            t.insert(
                "condition_embedder.time_proj.bias".into(),
                Array::zeros(&[(6 * dim) as i32], Dtype::Float32.as_i32()),
            );
            t.insert(
                "condition_embedder.text_embedder.linear_1.weight".into(),
                Array::ones(&[dim as i32, 8], Dtype::Bfloat16.as_i32()),
            );
            t.insert(
                "condition_embedder.text_embedder.linear_1.bias".into(),
                Array::zeros(&[dim as i32], Dtype::Bfloat16.as_i32()),
            );
            t.insert(
                "condition_embedder.text_embedder.linear_2.weight".into(),
                Array::ones(&[dim as i32, dim as i32], Dtype::Bfloat16.as_i32()),
            );
            t.insert(
                "condition_embedder.text_embedder.linear_2.bias".into(),
                Array::zeros(&[dim as i32], Dtype::Bfloat16.as_i32()),
            );
            t.insert(
                "blocks.0.scale_shift_table".into(),
                Array::zeros(&[1, 6, dim as i32], Dtype::Float32.as_i32()),
            );
            for attn in ["attn1", "attn2"] {
                for p in ["to_q", "to_k", "to_v", "to_out.0"] {
                    t.insert(
                        format!("blocks.0.{attn}.{p}.weight"),
                        Array::ones(&[dim as i32, dim as i32], Dtype::Bfloat16.as_i32()),
                    );
                    t.insert(
                        format!("blocks.0.{attn}.{p}.bias"),
                        Array::zeros(&[dim as i32], Dtype::Bfloat16.as_i32()),
                    );
                }
                for n in ["norm_q", "norm_k"] {
                    t.insert(
                        format!("blocks.0.{attn}.{n}.weight"),
                        Array::ones(&[dim as i32], Dtype::Bfloat16.as_i32()),
                    );
                }
            }
            t.insert(
                "blocks.0.norm2.weight".into(),
                Array::ones(&[dim as i32], Dtype::Float32.as_i32()),
            );
            t.insert(
                "blocks.0.norm2.bias".into(),
                Array::zeros(&[dim as i32], Dtype::Float32.as_i32()),
            );
            t.insert(
                "blocks.0.ffn.net.0.proj.weight".into(),
                Array::ones(&[16, dim as i32], Dtype::Bfloat16.as_i32()),
            );
            t.insert(
                "blocks.0.ffn.net.0.proj.bias".into(),
                Array::zeros(&[16], Dtype::Bfloat16.as_i32()),
            );
            t.insert(
                "blocks.0.ffn.net.2.weight".into(),
                Array::ones(&[dim as i32, 16], Dtype::Bfloat16.as_i32()),
            );
            t.insert(
                "blocks.0.ffn.net.2.bias".into(),
                Array::zeros(&[dim as i32], Dtype::Bfloat16.as_i32()),
            );
            t.insert(
                "scale_shift_table".into(),
                Array::zeros(&[1, 2, dim as i32], Dtype::Float32.as_i32()),
            );
            t.insert(
                "proj_out.weight".into(),
                Array::ones(&[(4 * out_c) as i32, dim as i32], Dtype::Bfloat16.as_i32()),
            );
            t.insert(
                "proj_out.bias".into(),
                Array::zeros(&[(4 * out_c) as i32], Dtype::Bfloat16.as_i32()),
            );

            let dit =
                WanTransformer3D::from_tensors(cfg, t, Dtype::Bfloat16, QuantizationMode::None)
                    .unwrap();
            let lat = Array::ones(&[1, 2, 4, 4, in_c as i32], Dtype::Float32.as_i32());
            let txt = Array::ones(&[1, 5, 8], Dtype::Bfloat16.as_i32());
            let ts = if expand_ts {
                // seq_len = 2 * (4/2) * (4/2) = 8
                Array::from_slice(
                    &[0.0f32, 0.0, 0.0, 0.0, 500.0, 500.0, 500.0, 500.0],
                    &[1, 8],
                )
            } else {
                Array::from_slice(&[500.0f32], &[1])
            };
            let out = dit.forward_ndhwc(&lat, &ts, &txt).unwrap();
            out.eval();
            assert_eq!(out.shape(), &[1, 2, 4, 4, out_c as i32]);
        }
    }
}
