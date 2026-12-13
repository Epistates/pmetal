//! FastConformer acoustic encoder for Cohere Transcribe 2.0.
//!
//! Matches `CohereAsrV2Encoder` (`modeling_cohere_asr_v2.py`):
//! - Depthwise-separable Conv2d 8x subsampler with linear projection
//! - Pre-RMSNorm Macaron Conformer blocks with 0.5-scaled SwiGLU FFNs
//! - Bidirectional self-attention with per-head QK RMSNorm before NeoX RoPE
//! - Depthwise 1D convolution module with GLU gate and inference BatchNorm1d
//! - Final RMSNorm (while alignment heads read pre-final-norm block outputs)

use super::config::CohereEncoderConfig;
use crate::error::Result;
use pmetal_runtime::compat::{Array, Dtype, Param, fast, nn, ops};
use pmetal_runtime::impl_module_params;
use std::collections::HashMap;

pub(crate) fn apply_activation(x: &Array, act: &str) -> Array {
    match act {
        "gelu" | "gelu_erf" => nn::gelu(x).as_dtype(x.dtype()),
        "gelu_pytorch_tanh" | "gelu_new" => nn::gelu_tanh_approximate(x).as_dtype(x.dtype()),
        "relu" => nn::relu(x),
        _ => nn::silu(x),
    }
}

/// Inference-only 1D batch normalization over the channel dimension `[B, T, C]`.
#[derive(Debug)]
pub(crate) struct BatchNorm1d {
    pub(crate) weight: Param<Array>,
    pub(crate) bias: Param<Array>,
    pub(crate) running_mean: Param<Array>,
    pub(crate) running_var: Param<Array>,
    eps: f32,
}
impl_module_params!(BatchNorm1d; weight, bias, running_mean, running_var);

impl BatchNorm1d {
    fn new(channels: i32, eps: f32) -> Self {
        Self {
            weight: Param::new(Array::ones(&[channels], Dtype::Float32)),
            bias: Param::new(Array::zeros(&[channels], Dtype::Float32)),
            running_mean: Param::new(Array::zeros(&[channels], Dtype::Float32)),
            running_var: Param::new(Array::ones(&[channels], Dtype::Float32)),
            eps,
        }
    }

    fn forward(&self, x: &Array) -> Array {
        let dtype = x.dtype();
        let x_f32 = x.as_dtype(Dtype::Float32);
        let mean = self.running_mean.value.as_dtype(Dtype::Float32);
        let var = self.running_var.value.as_dtype(Dtype::Float32);
        let weight = self.weight.value.as_dtype(Dtype::Float32);
        let bias = self.bias.value.as_dtype(Dtype::Float32);
        let inv_std = var.add(&Array::from_f32(self.eps)).rsqrt();
        x_f32
            .subtract(&mean)
            .multiply(&inv_std)
            .multiply(&weight)
            .add(&bias)
            .as_dtype(dtype)
    }
}

/// One depthwise-separable Conv2d subsampling stage (stride 2).
#[derive(Debug)]
pub(crate) struct SubsamplingStage {
    pub(crate) dw: nn::Conv2d,
    pub(crate) pw: nn::Conv2d,
}
impl_module_params!(SubsamplingStage; dw, pw);

/// Conv2d 8x subsampler (`encoder.pre_encode`).
#[derive(Debug)]
pub(crate) struct SubsamplingConv2d {
    pub(crate) conv0: nn::Conv2d,
    pub(crate) stages: Vec<SubsamplingStage>,
    pub(crate) out: nn::Linear,
    act: String,
}
impl_module_params!(SubsamplingConv2d; conv0, stages, out);

impl SubsamplingConv2d {
    fn new(config: &CohereEncoderConfig) -> Result<Self> {
        let ch = config.subsampling_conv_channels;
        let k = config.subsampling_conv_kernel_size;
        let s = config.subsampling_conv_stride;
        let pad = (k - 1) / 2;
        let num_stages = config.subsampling_stages();

        let conv0 = nn::Conv2dBuilder::new(1, ch, k)
            .stride(s)
            .padding(pad)
            .bias(true)
            .build()?;

        let mut stages = Vec::with_capacity(num_stages.saturating_sub(1));
        for _ in 0..num_stages.saturating_sub(1) {
            // Depthwise Conv2d: groups = ch, weight shape [ch, k, k, 1].
            let dw = nn::Conv2d {
                weight: Param::new(Array::zeros(&[ch, k, k, 1], Dtype::Float32)),
                bias: Param::new(Some(Array::zeros(&[ch], Dtype::Float32))),
                stride: [s, s],
                padding: [pad, pad],
                dilation: [1, 1],
                groups: ch,
            };
            let pw = nn::Conv2dBuilder::new(ch, ch, 1)
                .stride(1)
                .padding(0)
                .bias(true)
                .build()?;
            stages.push(SubsamplingStage { dw, pw });
        }

        let out_freq = config.num_mel_bins / s.pow(num_stages as u32);
        let out = nn::LinearBuilder::new(ch * out_freq, config.hidden_size)
            .bias(true)
            .build()?;

        Ok(Self {
            conv0,
            stages,
            out,
            act: config.subsampler_hidden_act.clone(),
        })
    }

    fn forward(&self, input_features: &Array) -> Array {
        let dtype = self.out.weight.value.dtype();
        let b = input_features.dim(0);
        let t = input_features.dim(1);
        let f = input_features.dim(2);

        // NHWC: [B, T, F, 1]
        let mut x = input_features.as_dtype(dtype).reshape(&[b, t, f, 1]);
        x = apply_activation(&self.conv0.forward(&x), &self.act);
        for stage in &self.stages {
            x = stage.dw.forward(&x);
            x = stage.pw.forward(&x);
            x = apply_activation(&x, &self.act);
        }
        // PyTorch NCHW -> transpose(1, 2) -> [B, T', C, F'] -> flatten(2).
        // MLX NHWC is [B, T', F', C] -> transpose [0, 1, 3, 2] -> [B, T', C, F'] -> flatten.
        let t_out = x.dim(1);
        let x = x.transpose_axes(&[0, 1, 3, 2]).reshape(&[b, t_out, -1]);
        self.out.forward(&x)
    }
}

/// SwiGLU feed-forward block in the Conformer encoder.
#[derive(Debug)]
pub(crate) struct ConformerFeedForward {
    pub(crate) gate_proj: nn::Linear,
    pub(crate) up_proj: nn::Linear,
    pub(crate) down_proj: nn::Linear,
    act: String,
}
impl_module_params!(ConformerFeedForward; gate_proj, up_proj, down_proj);

impl ConformerFeedForward {
    fn new(config: &CohereEncoderConfig) -> Result<Self> {
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        Ok(Self {
            gate_proj: nn::LinearBuilder::new(h, inter)
                .bias(config.mlp_bias)
                .build()?,
            up_proj: nn::LinearBuilder::new(h, inter)
                .bias(config.mlp_bias)
                .build()?,
            down_proj: nn::LinearBuilder::new(inter, h)
                .bias(config.mlp_bias)
                .build()?,
            act: config.hidden_act.clone(),
        })
    }

    fn forward(&self, x: &Array) -> Array {
        let gate = apply_activation(&self.gate_proj.forward(x), &self.act);
        let up = self.up_proj.forward(x);
        self.down_proj.forward(&gate.multiply(&up))
    }
}

/// Bidirectional Conformer self-attention with per-head QK RMSNorm before RoPE.
#[derive(Debug)]
pub(crate) struct ConformerSelfAttention {
    pub(crate) linear_q: nn::Linear,
    pub(crate) linear_k: nn::Linear,
    pub(crate) linear_v: nn::Linear,
    pub(crate) linear_out: nn::Linear,
    pub(crate) q_norm: nn::RmsNorm,
    pub(crate) k_norm: nn::RmsNorm,
    n_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_theta: f32,
    qk_norm: bool,
}
impl_module_params!(ConformerSelfAttention; linear_q, linear_k, linear_v, linear_out, q_norm, k_norm);

impl ConformerSelfAttention {
    fn new(config: &CohereEncoderConfig) -> Result<Self> {
        let h = config.hidden_size;
        let n_heads = config.num_attention_heads;
        let head_dim = config.effective_head_dim();
        let proj_dim = n_heads * head_dim;
        Ok(Self {
            linear_q: nn::LinearBuilder::new(h, proj_dim)
                .bias(config.attention_bias)
                .build()?,
            linear_k: nn::LinearBuilder::new(h, proj_dim)
                .bias(config.attention_bias)
                .build()?,
            linear_v: nn::LinearBuilder::new(h, proj_dim)
                .bias(config.attention_bias)
                .build()?,
            linear_out: nn::LinearBuilder::new(proj_dim, h)
                .bias(config.attention_output_bias)
                .build()?,
            q_norm: nn::RmsNormBuilder::new(head_dim)
                .eps(config.rms_norm_eps)
                .build()?,
            k_norm: nn::RmsNormBuilder::new(head_dim)
                .eps(config.rms_norm_eps)
                .build()?,
            n_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope_theta: config.rope_theta(),
            qk_norm: config.qk_norm,
        })
    }

    fn forward(&self, x: &Array) -> Array {
        let (b, t) = (x.dim(0), x.dim(1));
        let mut q = self
            .linear_q
            .forward(x)
            .reshape(&[b, t, self.n_heads, self.head_dim]);
        let mut k = self
            .linear_k
            .forward(x)
            .reshape(&[b, t, self.n_heads, self.head_dim]);
        if self.qk_norm {
            q = self.q_norm.forward(&q);
            k = self.k_norm.forward(&k);
        }
        let q = q.transpose_axes(&[0, 2, 1, 3]);
        let k = k.transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .linear_v
            .forward(x)
            .reshape(&[b, t, self.n_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        let q = fast::rope(&q, self.head_dim, false, self.rope_theta, 1.0, 0);
        let k = fast::rope(&k, self.head_dim, false, self.rope_theta, 1.0, 0);

        let attn = fast::scaled_dot_product_attention(&q, &k, &v, self.scale, "")
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, t, self.n_heads * self.head_dim]);
        self.linear_out.forward(&attn)
    }
}

/// Depthwise 1D convolution module in the Conformer block.
#[derive(Debug)]
pub(crate) struct ConformerConvModule {
    pub(crate) pointwise_conv1: nn::Conv1d,
    pub(crate) depthwise_conv: nn::Conv1d,
    pub(crate) batch_norm: BatchNorm1d,
    pub(crate) pointwise_conv2: nn::Conv1d,
    act: String,
}
impl_module_params!(ConformerConvModule; pointwise_conv1, depthwise_conv, batch_norm, pointwise_conv2);

impl ConformerConvModule {
    fn new(config: &CohereEncoderConfig) -> Result<Self> {
        let c = config.hidden_size;
        let k = config.conv_kernel_size;
        let pad = (k - 1) / 2;
        let bias = config.convolution_bias;
        Ok(Self {
            pointwise_conv1: nn::Conv1dBuilder::new(c, 2 * c, 1).bias(bias).build()?,
            depthwise_conv: nn::Conv1dBuilder::new(c, c, k)
                .padding(pad)
                .groups(c)
                .bias(bias)
                .build()?,
            batch_norm: BatchNorm1d::new(c, 1e-5),
            pointwise_conv2: nn::Conv1dBuilder::new(c, c, 1).bias(bias).build()?,
            act: config.hidden_act.clone(),
        })
    }

    fn forward(&self, x: &Array) -> Array {
        // Input x is already MLX NLC: [B, T, C].
        let y = self.pointwise_conv1.forward(x);
        let parts = ops::split(&y, 2, -1);
        let y = parts[0].multiply(&nn::sigmoid(&parts[1]));
        let y = self.depthwise_conv.forward(&y);
        let y = self.batch_norm.forward(&y);
        let y = apply_activation(&y, &self.act);
        self.pointwise_conv2.forward(&y)
    }
}

/// Macaron Conformer block (pre-RMSNorm).
#[derive(Debug)]
pub(crate) struct ConformerBlock {
    pub(crate) norm_feed_forward1: nn::RmsNorm,
    pub(crate) feed_forward1: ConformerFeedForward,
    pub(crate) norm_self_att: nn::RmsNorm,
    pub(crate) self_attn: ConformerSelfAttention,
    pub(crate) norm_conv: nn::RmsNorm,
    pub(crate) conv: ConformerConvModule,
    pub(crate) norm_feed_forward2: nn::RmsNorm,
    pub(crate) feed_forward2: ConformerFeedForward,
    ffn_scale: f32,
}
impl_module_params!(
    ConformerBlock;
    norm_feed_forward1,
    feed_forward1,
    norm_self_att,
    self_attn,
    norm_conv,
    conv,
    norm_feed_forward2,
    feed_forward2
);

impl ConformerBlock {
    fn new(config: &CohereEncoderConfig) -> Result<Self> {
        let rms = || {
            nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()
        };
        Ok(Self {
            norm_feed_forward1: rms()?,
            feed_forward1: ConformerFeedForward::new(config)?,
            norm_self_att: rms()?,
            self_attn: ConformerSelfAttention::new(config)?,
            norm_conv: rms()?,
            conv: ConformerConvModule::new(config)?,
            norm_feed_forward2: rms()?,
            feed_forward2: ConformerFeedForward::new(config)?,
            ffn_scale: config.feed_forward_residual_scale,
        })
    }

    fn forward(&self, hidden_states: &Array) -> Array {
        let scale = Array::from_f32(self.ffn_scale).as_dtype(hidden_states.dtype());
        let h = self
            .feed_forward1
            .forward(&self.norm_feed_forward1.forward(hidden_states));
        let mut x = hidden_states.add(&h.multiply(&scale));

        let h = self.self_attn.forward(&self.norm_self_att.forward(&x));
        x = x.add(&h);

        let h = self.conv.forward(&self.norm_conv.forward(&x));
        x = x.add(&h);

        let h = self
            .feed_forward2
            .forward(&self.norm_feed_forward2.forward(&x));
        x.add(&h.multiply(&scale))
    }
}

/// Output of [`CohereEncoder::forward`], keeping requested pre-final-norm block states.
#[derive(Debug)]
pub(crate) struct EncoderOutput {
    pub(crate) last_hidden_state: Array,
    pub(crate) captured: HashMap<usize, Array>,
}

/// FastConformer acoustic encoder (`encoder`).
#[derive(Debug)]
pub(crate) struct CohereEncoder {
    pub(crate) pre_encode: SubsamplingConv2d,
    pub(crate) layers: Vec<ConformerBlock>,
    pub(crate) final_norm: nn::RmsNorm,
}
impl_module_params!(CohereEncoder; pre_encode, layers, final_norm);

impl CohereEncoder {
    pub(crate) fn new(config: &CohereEncoderConfig) -> Result<Self> {
        let layers = (0..config.num_hidden_layers)
            .map(|_| ConformerBlock::new(config))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            pre_encode: SubsamplingConv2d::new(config)?,
            layers,
            final_norm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
        })
    }

    /// Encode mel spectrogram `[B, T_mel, n_mels]` and capture pre-final-norm
    /// hidden states for the 0-indexed layers in `capture_layers`.
    pub(crate) fn forward(&self, mel: &Array, capture_layers: &[usize]) -> EncoderOutput {
        let mut x = self.pre_encode.forward(mel);
        let mut captured = HashMap::with_capacity(capture_layers.len());
        for (idx, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x);
            if capture_layers.contains(&idx) {
                captured.insert(idx, x.clone());
            }
        }
        let last_hidden_state = self.final_norm.forward(&x);
        EncoderOutput {
            last_hidden_state,
            captured,
        }
    }
}
