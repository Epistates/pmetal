//! The codec decoder's building blocks, each a causal layer with explicit
//! streaming state.
//!
//! Every layer here looks only backwards in time, so a stream that feeds the
//! input in pieces and carries each layer's state between pieces reproduces a
//! single pass exactly. A layer's state is what the reference's left padding
//! (or, for attention, its sliding window) reaches into: zeros at the start of
//! a stream, the previous piece's tail after that.
//!
//! Tensors are channels-last, `[batch, time, channels]`.

use crate::config::ActivationType;
use crate::error::{Result, VocoderError};
use crate::nn::{
    Conv1d, Conv1dConfig, ConvTranspose1d, PeriodicActivation, StateDict, join_key, overlap_add,
};
use pmetal_runtime::compat::{Array, Linear, fast, ops};

/// Weight `[out, in]` and optional bias `[out]` of a PyTorch `nn.Linear`.
pub(super) fn load_linear(
    sd: &mut StateDict,
    prefix: &str,
    in_dim: i32,
    out_dim: i32,
    bias: bool,
) -> Result<Linear> {
    let mut linear = Linear::create(in_dim, out_dim, bias);
    linear.weight.value = sd.take_shaped(&join_key(prefix, "weight"), &[out_dim, in_dim])?;
    if bias {
        linear.bias.value = Some(sd.take_shaped(&join_key(prefix, "bias"), &[out_dim])?);
    }
    Ok(linear)
}

/// A per-channel vector `[dim]`.
pub(super) fn load_vector(sd: &mut StateDict, key: &str, dim: i32) -> Result<Array> {
    sd.take_shaped(key, &[dim])
}

fn snake_beta(sd: &mut StateDict, prefix: &str, channels: i32) -> Result<PeriodicActivation> {
    let mut act = PeriodicActivation::new(ActivationType::SnakeBeta, channels, true)?;
    act.load_state(sd, prefix)?;
    Ok(act)
}

/// Keep the last `len` steps of `x` along time.
fn last_steps(x: &Array, len: i32) -> Array {
    let total = x.dim(1);
    ops::slice_axis(x, 1, total - len, total)
}

/// A convolution padded on the left only, so output `t` sees inputs `<= t`
/// (the reference's `CausalConvNet`, at stride 1).
#[derive(Debug)]
pub(super) struct CausalConv {
    conv: Conv1d,
    /// Input steps the kernel reaches back: `(kernel - 1) * dilation`.
    context: i32,
}

impl CausalConv {
    pub(super) fn load(sd: &mut StateDict, prefix: &str, config: Conv1dConfig) -> Result<Self> {
        let mut conv = Conv1d::new(config.weight_norm(false))?;
        conv.load_state(sd, &join_key(prefix, "conv"))?;
        Ok(Self {
            conv,
            context: (config.kernel_size - 1) * config.dilation,
        })
    }

    /// Apply to `x`, continuing from (and updating) `state`, the previous
    /// input's last `context` steps.
    pub(super) fn forward(&self, x: &Array, state: &mut Option<Array>) -> Result<Array> {
        if self.context == 0 {
            return self.conv.forward(x);
        }
        let past = match state.take() {
            Some(past) => past,
            None => ops::zeros(&[x.dim(0), self.context, x.dim(2)], x.dtype()),
        };
        let padded = ops::concatenate_axis(&[&past, x], 1);
        *state = Some(last_steps(&padded, self.context));
        self.conv.forward(&padded)
    }
}

/// A transposed convolution whose output is trimmed on the right only (the
/// reference's `CausalTransConvNet`), so output block `t` depends on inputs
/// `<= t`.
///
/// Each input step scatters a `kernel`-long patch at stride `stride`; the last
/// `kernel - stride` output steps still await the next input's patch, so a
/// stream holds them (without bias) until it arrives.
#[derive(Debug)]
pub(super) struct CausalTransConv {
    conv: ConvTranspose1d,
    in_channels: i32,
    out_channels: i32,
}

impl CausalTransConv {
    pub(super) fn load(
        sd: &mut StateDict,
        prefix: &str,
        in_channels: i32,
        out_channels: i32,
        kernel: i32,
        stride: i32,
    ) -> Result<Self> {
        if kernel < stride {
            return Err(VocoderError::Config(format!(
                "a causal transposed convolution needs kernel >= stride, got {kernel} < {stride}"
            )));
        }
        let mut conv = ConvTranspose1d::new(in_channels, out_channels, kernel, stride, 0, true)?;
        conv.load_state(sd, &join_key(prefix, "conv"))?;
        conv.fuse();
        Ok(Self {
            conv,
            in_channels,
            out_channels,
        })
    }

    /// Apply to `x` (`[batch, n, in]`), giving `[batch, n * stride, out]`.
    pub(super) fn forward(&self, x: &Array, state: &mut Option<Array>) -> Result<Array> {
        let (stride, kernel, _) = self.conv.geometry();
        let (batch, n) = (x.dim(0), x.dim(1));
        let weight = self
            .conv
            .weight
            .materialize()
            .as_dtype(x.dtype())
            .reshape(&[self.in_channels, kernel * self.out_channels]);
        let patches = x
            .reshape(&[batch * n, self.in_channels])
            .matmul(&weight)
            .reshape(&[batch, n, kernel, self.out_channels]);
        let mut full = overlap_add(&patches, stride);
        let pending = kernel - stride;
        if pending > 0 {
            if let Some(tail) = state.take() {
                let head = ops::slice_axis(&full, 1, 0, pending).add(&tail);
                let rest = ops::slice_axis(&full, 1, pending, full.dim(1));
                full = ops::concatenate_axis(&[&head, &rest], 1);
            }
            *state = Some(last_steps(&full, pending));
        }
        let y = ops::slice_axis(&full, 1, 0, n * stride);
        Ok(match &self.conv.bias {
            Some(b) => y.add(&b.as_dtype(x.dtype())),
            None => y,
        })
    }
}

/// ConvNeXt block: a causal depthwise convolution, LayerNorm, a GELU MLP and
/// a learned per-channel gain on the residual branch.
#[derive(Debug)]
pub(super) struct ConvNeXtBlock {
    dwconv: CausalConv,
    norm_weight: Array,
    norm_bias: Array,
    pwconv1: Linear,
    pwconv2: Linear,
    gamma: Array,
}

impl ConvNeXtBlock {
    pub(super) fn load(sd: &mut StateDict, prefix: &str, dim: i32) -> Result<Self> {
        let key = |name: &str| join_key(prefix, name);
        Ok(Self {
            dwconv: CausalConv::load(
                sd,
                &key("dwconv"),
                Conv1dConfig::new(dim, dim, 7).groups(dim),
            )?,
            norm_weight: load_vector(sd, &key("norm.weight"), dim)?,
            norm_bias: load_vector(sd, &key("norm.bias"), dim)?,
            pwconv1: load_linear(sd, &key("pwconv1"), dim, 4 * dim, true)?,
            pwconv2: load_linear(sd, &key("pwconv2"), 4 * dim, dim, true)?,
            gamma: load_vector(sd, &key("gamma"), dim)?,
        })
    }

    pub(super) fn forward(&self, x: &Array, state: &mut Option<Array>) -> Result<Array> {
        let h = self.dwconv.forward(x, state)?;
        let h = h.layer_norm(Some(&self.norm_weight), Some(&self.norm_bias), 1e-6);
        let h = self.pwconv2.forward(&self.pwconv1.forward(&h).gelu());
        Ok(x.add(&h.multiply(&self.gamma)))
    }
}

/// Residual unit: SnakeBeta, a dilated causal convolution, SnakeBeta and a
/// pointwise convolution, added to the input.
#[derive(Debug)]
struct ResidualUnit {
    act1: PeriodicActivation,
    conv1: CausalConv,
    act2: PeriodicActivation,
    conv2: CausalConv,
}

impl ResidualUnit {
    fn load(sd: &mut StateDict, prefix: &str, dim: i32, dilation: i32) -> Result<Self> {
        let key = |name: &str| join_key(prefix, name);
        Ok(Self {
            act1: snake_beta(sd, &key("act1"), dim)?,
            conv1: CausalConv::load(
                sd,
                &key("conv1"),
                Conv1dConfig::new(dim, dim, 7).dilation(dilation),
            )?,
            act2: snake_beta(sd, &key("act2"), dim)?,
            conv2: CausalConv::load(sd, &key("conv2"), Conv1dConfig::new(dim, dim, 1))?,
        })
    }

    fn forward(&self, x: &Array, state: &mut Option<Array>) -> Result<Array> {
        let h = self.conv1.forward(&self.act1.forward(x)?, state)?;
        // The pointwise convolution has no context, so it needs no state.
        let h = self.conv2.forward(&self.act2.forward(&h)?, &mut None)?;
        Ok(h.add(x))
    }
}

/// Dilations of the residual units in each decoder block.
const DILATIONS: [i32; 3] = [1, 3, 9];

/// One waveform-decoder block: SnakeBeta, a causal transposed convolution
/// that upsamples by `rate` and halves the channels, then three residual
/// units.
#[derive(Debug)]
pub(super) struct DecoderBlock {
    act: PeriodicActivation,
    upsample: CausalTransConv,
    units: Vec<ResidualUnit>,
}

/// Streaming state of a [`DecoderBlock`].
#[derive(Debug, Default)]
pub(super) struct DecoderBlockState {
    upsample: Option<Array>,
    units: [Option<Array>; 3],
}

impl DecoderBlockState {
    pub(super) fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.upsample.iter().chain(self.units.iter().flatten())
    }
}

impl DecoderBlock {
    pub(super) fn load(sd: &mut StateDict, prefix: &str, in_dim: i32, rate: i32) -> Result<Self> {
        let out_dim = in_dim / 2;
        let key = |i: usize| join_key(prefix, &format!("block.{i}"));
        let act = snake_beta(sd, &key(0), in_dim)?;
        let upsample = CausalTransConv::load(sd, &key(1), in_dim, out_dim, 2 * rate, rate)?;
        let units = DILATIONS
            .iter()
            .enumerate()
            .map(|(i, &d)| ResidualUnit::load(sd, &key(i + 2), out_dim, d))
            .collect::<Result<_>>()?;
        Ok(Self {
            act,
            upsample,
            units,
        })
    }

    pub(super) fn forward(&self, x: &Array, state: &mut DecoderBlockState) -> Result<Array> {
        let mut h = self
            .upsample
            .forward(&self.act.forward(x)?, &mut state.upsample)?;
        for (unit, unit_state) in self.units.iter().zip(&mut state.units) {
            h = unit.forward(&h, unit_state)?;
        }
        Ok(h)
    }
}

/// Keys and values a sliding-window attention layer still needs: the last
/// `window - 1` positions, RoPE already applied.
#[derive(Debug, Default)]
pub(super) struct KvWindow {
    keys: Option<Array>,
    values: Option<Array>,
}

impl KvWindow {
    pub(super) fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.keys.iter().chain(&self.values)
    }
}

/// Geometry shared by every transformer layer.
#[derive(Debug, Clone, Copy)]
pub(super) struct AttentionShape {
    pub(super) heads: i32,
    pub(super) kv_heads: i32,
    pub(super) head_dim: i32,
    pub(super) window: i32,
    pub(super) rope_theta: f32,
    pub(super) eps: f32,
}

/// A pre-norm transformer layer with sliding-window causal attention and a
/// learned per-channel gain (layer scale) on both residual branches.
#[derive(Debug)]
pub(super) struct TransformerLayer {
    input_norm: Array,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    attn_scale: Array,
    post_norm: Array,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    mlp_scale: Array,
}

impl TransformerLayer {
    pub(super) fn load(
        sd: &mut StateDict,
        prefix: &str,
        hidden: i32,
        intermediate: i32,
        shape: AttentionShape,
        bias: bool,
    ) -> Result<Self> {
        let key = |name: &str| join_key(prefix, name);
        let q_dim = shape.heads * shape.head_dim;
        let kv_dim = shape.kv_heads * shape.head_dim;
        Ok(Self {
            input_norm: load_vector(sd, &key("input_layernorm.weight"), hidden)?,
            q_proj: load_linear(sd, &key("self_attn.q_proj"), hidden, q_dim, bias)?,
            k_proj: load_linear(sd, &key("self_attn.k_proj"), hidden, kv_dim, bias)?,
            v_proj: load_linear(sd, &key("self_attn.v_proj"), hidden, kv_dim, bias)?,
            o_proj: load_linear(sd, &key("self_attn.o_proj"), q_dim, hidden, bias)?,
            attn_scale: load_vector(sd, &key("self_attn_layer_scale.scale"), hidden)?,
            post_norm: load_vector(sd, &key("post_attention_layernorm.weight"), hidden)?,
            gate_proj: load_linear(sd, &key("mlp.gate_proj"), hidden, intermediate, false)?,
            up_proj: load_linear(sd, &key("mlp.up_proj"), hidden, intermediate, false)?,
            down_proj: load_linear(sd, &key("mlp.down_proj"), intermediate, hidden, false)?,
            mlp_scale: load_vector(sd, &key("mlp_layer_scale.scale"), hidden)?,
        })
    }

    /// Apply to `x` (`[batch, n, hidden]`) at absolute positions
    /// `offset..offset + n`, attending to `cache` and updating it.
    pub(super) fn forward(
        &self,
        x: &Array,
        shape: AttentionShape,
        offset: i32,
        cache: &mut KvWindow,
    ) -> Array {
        let (batch, n) = (x.dim(0), x.dim(1));
        let split = |t: Array, heads: i32| {
            t.reshape(&[batch, n, heads, shape.head_dim])
                .transpose_axes(&[0, 2, 1, 3])
        };
        let rope = |t: &Array| fast::rope(t, shape.head_dim, false, shape.rope_theta, 1.0, offset);

        let h = fast::rms_norm(x, &self.input_norm, shape.eps);
        let q = rope(&split(self.q_proj.forward(&h), shape.heads));
        let k = rope(&split(self.k_proj.forward(&h), shape.kv_heads));
        let v = split(self.v_proj.forward(&h), shape.kv_heads);

        let (keys, values) = match (cache.keys.take(), cache.values.take()) {
            (Some(pk), Some(pv)) => (
                ops::concatenate_axis(&[&pk, &k], 2),
                ops::concatenate_axis(&[&pv, &v], 2),
            ),
            _ => (k, v),
        };
        let cached = keys.dim(2) - n;
        let mask = window_mask(n, cached, shape.window).as_dtype(x.dtype());
        let scale = (shape.head_dim as f32).powf(-0.5);
        let attn =
            fast::scaled_dot_product_attention_masked(&q, &keys, &values, scale, Some(&mask))
                .transpose_axes(&[0, 2, 1, 3])
                .reshape(&[batch, n, shape.heads * shape.head_dim]);

        let keep = (shape.window - 1).min(keys.dim(2));
        cache.keys = Some(ops::slice_axis(&keys, 2, keys.dim(2) - keep, keys.dim(2)));
        cache.values = Some(ops::slice_axis(
            &values,
            2,
            values.dim(2) - keep,
            values.dim(2),
        ));

        let x = x.add(&self.o_proj.forward(&attn).multiply(&self.attn_scale));
        let h = fast::rms_norm(&x, &self.post_norm, shape.eps);
        let h = self.down_proj.forward(
            &self
                .gate_proj
                .forward(&h)
                .silu()
                .multiply(&self.up_proj.forward(&h)),
        );
        x.add(&h.multiply(&self.mlp_scale))
    }
}

/// Additive mask `[n, cached + n]` for `n` queries following `cached` keys:
/// query `i` sees key `j` when `0 <= (cached + i) - j < window`.
pub(super) fn window_mask(n: i32, cached: i32, window: i32) -> Array {
    let keys = cached + n;
    let mut mask = Vec::with_capacity((n * keys) as usize);
    for i in 0..n {
        for j in 0..keys {
            let distance = cached + i - j;
            mask.push(if (0..window).contains(&distance) {
                0.0
            } else {
                f32::NEG_INFINITY
            });
        }
    }
    Array::from_f32_slice(&mask, &[n, keys])
}
