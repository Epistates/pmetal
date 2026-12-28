//! Neural network building blocks for Thinking Machines Inkling 2 / Inkling 2 Loop.
//!
//! Includes:
//! - T5-style [`Inkling2RmsNorm`] and unweighted fp32 RMSNorm;
//! - L2 norm clipping ([`l2_clip`], [`scaled_l2_clip`]) and context-length log scaling;
//! - Static and token-conditioned dynamic causal short convolutions
//!   ([`Inkling2ShortConvolution`], [`Inkling2DynamicShortConvolution`]);
//! - Hidden-state-conditioned relative-position bias ([`Inkling2RelativePositionBias`]);
//! - Hybrid sliding/full gated attention with learned per-token sinks ([`Inkling2Attention`]);
//! - Block attention residuals ([`Inkling2BlockAttentionResidual`]) and loop cross-pass
//!   message retrieval/gating ([`Inkling2MessageAttentionResidual`], [`Inkling2MessageGate`]);
//! - Top-8 sigmoid-routed MoE with softcapped SwiGLU ([`Inkling2SparseMoeBlock`]).

use std::sync::Arc;

use pmetal_cache::kv_cache::{KVCache, MambaCache};
use pmetal_runtime::compat::ops::{
    arange_range, concatenate_axis, maximum, minimum, rsqrt, sigmoid, slice_axis, take_along_axis,
    tanh,
};
use pmetal_runtime::compat::{
    Array, Dtype, Exception, ModuleParamMut, ModuleParamRef, ModuleParameters, NestedValue, Param,
    VisitLinears, child_path, nn, ops,
};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::native_moe;
use pmetal_runtime::native_weight::LayerWeight;

use super::config::Inkling2TextConfig;
use crate::expert_offload::OffloadedExperts;

/// Unweighted RMSNorm computed in `Float32` and cast back to the input dtype.
#[inline]
pub fn unweighted_rms_norm(x: &Array, eps: f32) -> Array {
    let in_dtype = x.dtype_raw();
    let xf = x.as_dtype(Dtype::Float32.as_i32());
    let inv_rms = rsqrt(&xf.square().mean_axis(-1, true).add(&Array::from_f32(eps)));
    let out = xf.multiply(&inv_rms);
    if in_dtype == Dtype::Float32.as_i32() {
        out
    } else {
        out.as_dtype(in_dtype)
    }
}

/// Elementwise softcapping: `tanh(x / cap) * cap`.
#[inline]
pub fn softcap(x: &Array, cap: f32) -> Array {
    let cap_arr = Array::from_f32(cap);
    tanh(&x.divide(&cap_arr)).multiply(&cap_arr)
}

/// Scale each head vector down to `threshold` when its L2 norm exceeds `threshold`.
#[inline]
pub fn l2_clip(x: &Array, threshold: f32) -> Array {
    let in_dtype = x.dtype_raw();
    let xf = x.as_dtype(Dtype::Float32.as_i32());
    let norm = xf.square().sum_axis(-1, true).sqrt();
    let factor = minimum(
        &Array::from_f32(threshold).divide(&norm.add(&Array::from_f32(1e-6))),
        &Array::from_f32(1.0),
    );
    let out = xf.multiply(&factor);
    if in_dtype == Dtype::Float32.as_i32() {
        out
    } else {
        out.as_dtype(in_dtype)
    }
}

/// Apply a learned per-head/channel scale before [`l2_clip`], matching `Inkling2LoopScaledL2Clip`.
#[inline]
pub fn scaled_l2_clip(x: &Array, scale: &Array, threshold: f32) -> Array {
    let in_dtype = x.dtype_raw();
    let xf = x
        .as_dtype(Dtype::Float32.as_i32())
        .multiply(&scale.as_dtype(Dtype::Float32.as_i32()));
    let out = l2_clip(&xf, threshold);
    if in_dtype == Dtype::Float32.as_i32() {
        out
    } else {
        out.as_dtype(in_dtype)
    }
}

/// Position-dependent logarithmic attention scaling for full-attention layers.
///
/// `tau = 1 + alpha * ln(max((position + 1) / n_floor, 1))`, applied over axes `[B, T, H, D]`.
#[inline]
pub fn apply_log_scale(x: &Array, position_ids: &Array, n_floor: i32, alpha: f32) -> Array {
    let in_dtype = x.dtype_raw();
    let pos_f = position_ids.as_dtype(Dtype::Float32.as_i32());
    let ratio = maximum(
        &pos_f
            .add(&Array::from_f32(1.0))
            .divide(&Array::from_f32(n_floor as f32)),
        &Array::from_f32(1.0),
    );
    let scale = Array::from_f32(1.0)
        .add(&ops::log(&ratio).multiply(&Array::from_f32(alpha)))
        .expand_dims(-1)
        .expand_dims(-1);
    let out = x.as_dtype(Dtype::Float32.as_i32()).multiply(&scale);
    if in_dtype == Dtype::Float32.as_i32() {
        out
    } else {
        out.as_dtype(in_dtype)
    }
}

/// T5-style weighted RMSNorm: normalizes in `Float32`, multiplies by `weight`, casts to `x` dtype.
#[derive(Debug, Clone)]
pub struct Inkling2RmsNorm {
    /// Learned gain `[hidden_size]`.
    pub weight: Param<Array>,
    /// Numerical stability epsilon.
    pub eps: f32,
}

impl_module_params!(Inkling2RmsNorm; weight);

impl Inkling2RmsNorm {
    /// Construct a unit-initialized RMSNorm of `dim`.
    pub fn new(dim: i32, eps: f32) -> Self {
        Self {
            weight: Param::new(Array::ones(&[dim], Dtype::Bfloat16.as_i32())),
            eps,
        }
    }

    /// Normalize `x` along its last axis.
    pub fn forward(&self, x: &Array) -> Array {
        let in_dtype = x.dtype_raw();
        let xf = x.as_dtype(Dtype::Float32.as_i32());
        let inv_rms = rsqrt(
            &xf.square()
                .mean_axis(-1, true)
                .add(&Array::from_f32(self.eps)),
        );
        let wf = self.weight.as_ref().as_dtype(Dtype::Float32.as_i32());
        let out = xf.multiply(&inv_rms).multiply(&wf);
        if in_dtype == Dtype::Float32.as_i32() {
            out
        } else {
            out.as_dtype(in_dtype)
        }
    }
}

/// Helper: update or initialize the `[B, K - 1, C]` causal conv state in `MambaCache`.
fn prep_conv_context(
    x_f32: &Array,
    kernel_size: i32,
    cache: Option<&mut MambaCache>,
    cache_slot: usize,
) -> Result<Array, Exception> {
    let batch = x_f32.dim(0);
    let channels = x_f32.dim(2);
    let seq_len = x_f32.dim(1);
    let state_len = kernel_size - 1;

    let prev = if let Some(c) = cache.as_deref() {
        c.get(cache_slot).and_then(|e| e.conv_state.clone())
    } else {
        None
    };

    let prefix = match prev {
        Some(st) => st.as_dtype(Dtype::Float32.as_i32()),
        None => Array::zeros(&[batch, state_len, channels], Dtype::Float32.as_i32()),
    };
    let context = concatenate_axis(&[&prefix, x_f32], 1);
    if let Some(c) = cache {
        let num_layers = c.num_layers();
        let entry = c.get_mut(cache_slot).ok_or_else(|| {
            Exception::custom(format!(
                "inkling2 conv cache slot {cache_slot} out of bounds (slots={num_layers})"
            ))
        })?;
        entry.conv_state = Some(slice_axis(&context, 1, seq_len, seq_len + state_len));
    }
    Ok(context)
}

/// Static depthwise causal short convolution with residual scaling `1 / sqrt(K + 1)`.
///
/// Checkpoint layout `[C, 1, K]` is stored squeezed as `weight: [C, K]` in `Float32`,
/// where `weight[:, 0]` weights lag `K - 1` (oldest) and `weight[:, K - 1]` weights
/// lag `0` (current token), matching `nn.Conv1d(padding=K - 1)`.
#[derive(Debug, Clone)]
pub struct Inkling2ShortConvolution {
    /// Depthwise taps `[channels, kernel_size]` stored in `Float32`.
    pub weight: Param<Array>,
    /// Convolution kernel size (`4`).
    pub kernel_size: i32,
}

impl_module_params!(Inkling2ShortConvolution; weight);

impl Inkling2ShortConvolution {
    /// Create a zero-initialized static short convolution.
    pub fn new(channels: i32, kernel_size: i32) -> Self {
        Self {
            weight: Param::new(Array::zeros_f32(&[channels, kernel_size])),
            kernel_size,
        }
    }

    /// Forward pass over `[B, T, C]`, updating `cache_slot` in `mamba_cache` when provided.
    pub fn forward(
        &self,
        x: &Array,
        mamba_cache: Option<&mut MambaCache>,
        cache_slot: usize,
    ) -> Result<Array, Exception> {
        let in_dtype = x.dtype_raw();
        let x_f32 = x.as_dtype(Dtype::Float32.as_i32());
        let channels = x_f32.dim(2);

        let context = prep_conv_context(&x_f32, self.kernel_size, mamba_cache, cache_slot)?;
        let w_f32 = self
            .weight
            .as_ref()
            .as_dtype(Dtype::Float32.as_i32())
            .reshape(&[channels, self.kernel_size, 1]);
        let conv_out = pmetal_runtime::compat::ops::conv1d(&context, &w_f32, 1, 0, 1, channels);
        let denom = Array::from_f32(((self.kernel_size + 1) as f32).sqrt());
        let out = conv_out.add(&x_f32).divide(&denom);
        if in_dtype == Dtype::Float32.as_i32() {
            Ok(out)
        } else {
            Ok(out.as_dtype(in_dtype))
        }
    }
}

/// Token-conditioned dynamic causal short convolution for K and V on full-attention layers.
///
/// Unlike [`Inkling2ShortConvolution`], the reference indexes taps by backward lag:
/// `static_weight[0]` weights the current token (`lag = 0`), `static_weight[lag]`
/// weights `t - lag`, and the residual output is scaled by `1 / sqrt(2 * K + 1)`.
#[derive(Debug, Clone)]
pub struct Inkling2DynamicShortConvolution {
    /// Static taps `[kernel_size, channels]`, `static_weight[0]` = lag 0 (current token).
    pub static_weight: Param<Array>,
    /// Per-token dynamic tap projection `hidden_size -> num_kv_heads * kernel_size`.
    pub weight_proj: nn::Linear,
    /// Number of KV heads sharing dynamic taps.
    pub num_heads: i32,
    /// Kernel size (`4`).
    pub kernel_size: i32,
}

impl_module_params!(Inkling2DynamicShortConvolution; static_weight, weight_proj);

impl Inkling2DynamicShortConvolution {
    /// Construct a dynamic short convolution.
    pub fn new(
        channels: i32,
        input_size: i32,
        num_heads: i32,
        kernel_size: i32,
    ) -> Result<Self, Exception> {
        let weight_proj = nn::LinearBuilder::new(input_size, num_heads * kernel_size)
            .bias(false)
            .build()?;
        Ok(Self {
            static_weight: Param::new(Array::zeros_f32(&[kernel_size, channels])),
            weight_proj,
            num_heads,
            kernel_size,
        })
    }

    /// Forward pass over `x` (`[B, T, C]`) conditioned on `dynamic_input` (`[B, T, D]`).
    pub fn forward(
        &mut self,
        x: &Array,
        dynamic_input: &Array,
        mamba_cache: Option<&mut MambaCache>,
        cache_slot: usize,
    ) -> Result<Array, Exception> {
        let in_dtype = x.dtype_raw();
        let batch = x.dim(0);
        let seq_len = x.dim(1);
        let channels = x.dim(2);
        let head_dim = channels / self.num_heads;

        let dyn_w = self
            .weight_proj
            .forward(dynamic_input)
            .as_dtype(Dtype::Float32.as_i32())
            .reshape(&[batch, seq_len, self.num_heads, 1, self.kernel_size]);
        let stat_w = self
            .static_weight
            .as_ref()
            .as_dtype(Dtype::Float32.as_i32())
            .t()
            .reshape(&[1, 1, self.num_heads, head_dim, self.kernel_size]);
        let weights = stat_w.add(&dyn_w);

        let x_f32 = x.as_dtype(Dtype::Float32.as_i32());
        let context = prep_conv_context(&x_f32, self.kernel_size, mamba_cache, cache_slot)?;

        let mut acc: Option<Array> = None;
        for lag in 0..self.kernel_size {
            let start = (self.kernel_size - 1) - lag;
            let ctx_lag = slice_axis(&context, 1, start, start + seq_len).reshape(&[
                batch,
                seq_len,
                self.num_heads,
                head_dim,
            ]);
            let w_lag = slice_axis(&weights, 4, lag, lag + 1).squeeze(-1);
            let term = ctx_lag.multiply(&w_lag);
            acc = Some(match acc {
                Some(sum) => sum.add(&term),
                None => term,
            });
        }
        let conv_out = acc
            .unwrap_or_else(|| {
                Array::zeros(
                    &[batch, seq_len, self.num_heads, head_dim],
                    Dtype::Float32.as_i32(),
                )
            })
            .reshape(&[batch, seq_len, channels]);
        let denom = Array::from_f32(((2 * self.kernel_size + 1) as f32).sqrt());
        let out = conv_out.add(&x_f32).divide(&denom);
        if in_dtype == Dtype::Float32.as_i32() {
            Ok(out)
        } else {
            Ok(out.as_dtype(in_dtype))
        }
    }
}

/// Key/value short-convolution enum covering sliding (static) and full (dynamic) layers.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Inkling2KVConv {
    /// Static depthwise causal short convolution (sliding layers).
    Static(Inkling2ShortConvolution),
    /// Token-conditioned dynamic causal short convolution (full-attention layers).
    Dynamic(Inkling2DynamicShortConvolution),
}

impl ModuleParameters for Inkling2KVConv {
    fn num_parameters(&self) -> usize {
        match self {
            Self::Static(c) => c.num_parameters(),
            Self::Dynamic(c) => c.num_parameters(),
        }
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Static(c) => c.parameters(),
            Self::Dynamic(c) => c.parameters(),
        }
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Static(c) => c.trainable_parameters(),
            Self::Dynamic(c) => c.trainable_parameters(),
        }
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Static(c) => c.parameters_mut(),
            Self::Dynamic(c) => c.parameters_mut(),
        }
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Static(c) => c.freeze_parameters(recursive),
            Self::Dynamic(c) => c.freeze_parameters(recursive),
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Static(c) => c.unfreeze_parameters(recursive),
            Self::Dynamic(c) => c.unfreeze_parameters(recursive),
        }
    }

    fn all_frozen(&self) -> Option<bool> {
        match self {
            Self::Static(c) => c.all_frozen(),
            Self::Dynamic(c) => c.all_frozen(),
        }
    }

    fn any_frozen(&self) -> Option<bool> {
        match self {
            Self::Static(c) => c.any_frozen(),
            Self::Dynamic(c) => c.any_frozen(),
        }
    }
}

impl VisitLinears for Inkling2KVConv {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        if let Self::Dynamic(c) = self {
            f(&child_path(prefix, "weight_proj"), &mut c.weight_proj);
        }
    }
}

impl Inkling2KVConv {
    fn forward(
        &mut self,
        x: &Array,
        dynamic_input: &Array,
        mamba_cache: Option<&mut MambaCache>,
        cache_slot: usize,
    ) -> Result<Array, Exception> {
        match self {
            Self::Static(c) => c.forward(x, mamba_cache, cache_slot),
            Self::Dynamic(c) => c.forward(x, dynamic_input, mamba_cache, cache_slot),
        }
    }
}

/// Hidden-state-conditioned relative-position bias module.
#[derive(Debug, Clone)]
pub struct Inkling2RelativePositionBias {
    /// Linear projection `hidden_size -> num_heads * d_rel` (checkpoint `wr_du.weight`).
    pub linear: nn::Linear,
    /// Per-head L2 clip scale `[num_heads, d_rel]` (checkpoint `rel_l2_clip.scale`).
    pub scale: Param<Array>,
    /// Learned bias-vs-distance basis `[d_rel, rel_extent]` (checkpoint `rel_logits_proj.proj`).
    pub proj: Param<Array>,
    /// Number of attention heads.
    pub num_heads: i32,
    /// Relative feature dimension per head (`16`).
    pub d_rel: i32,
    /// Maximum backward distance (`1024`).
    pub rel_extent: i32,
    /// Clip threshold (`8.0`).
    pub rel_l2_clip_threshold: f32,
    /// Whether to apply context-length logarithmic scaling (true on full-attention layers).
    pub log_scaling: bool,
    /// Log-scaling position floor (`8192`).
    pub log_scaling_n_floor: i32,
    /// Log-scaling alpha (`0.1`).
    pub log_scaling_alpha: f32,
}

impl_module_params!(Inkling2RelativePositionBias; linear, scale, proj);

impl Inkling2RelativePositionBias {
    /// Construct a relative position bias module.
    pub fn new(
        config: &Inkling2TextConfig,
        num_heads: i32,
        rel_extent: i32,
        log_scaling: bool,
    ) -> Result<Self, Exception> {
        let dtype = Dtype::Bfloat16.as_i32();
        let linear = nn::LinearBuilder::new(config.hidden_size, num_heads * config.d_rel)
            .bias(false)
            .build()?;
        Ok(Self {
            linear,
            scale: Param::new(Array::ones(&[num_heads, config.d_rel], dtype)),
            proj: Param::new(Array::zeros(&[config.d_rel, rel_extent], dtype)),
            num_heads,
            d_rel: config.d_rel,
            rel_extent,
            rel_l2_clip_threshold: config.rel_l2_clip_threshold,
            log_scaling,
            log_scaling_n_floor: config.log_scaling_n_floor,
            log_scaling_alpha: config.log_scaling_alpha,
        })
    }

    /// Compute `[B, num_heads, q_len, kv_len]` relative position bias.
    pub fn forward(
        &mut self,
        hidden_states: &Array,
        relative_distance: &Array,
        position_ids: &Array,
    ) -> Result<Array, Exception> {
        let batch = hidden_states.dim(0);
        let q_len = hidden_states.dim(1);
        let kv_len = relative_distance.dim(1);

        let rel =
            self.linear
                .forward(hidden_states)
                .reshape(&[batch, q_len, self.num_heads, self.d_rel]);
        let mut rel = scaled_l2_clip(&rel, self.scale.as_ref(), self.rel_l2_clip_threshold);
        if self.log_scaling {
            rel = apply_log_scale(
                &rel,
                position_ids,
                self.log_scaling_n_floor,
                self.log_scaling_alpha,
            );
        }

        let proj_matched = if self.proj.as_ref().dtype_raw() != rel.dtype_raw() {
            self.proj.as_ref().as_dtype(rel.dtype_raw())
        } else {
            self.proj.as_ref().clone()
        };
        let rel_logits = rel.matmul(&proj_matched).transpose_axes(&[0, 2, 1, 3]);

        let clamped = relative_distance
            .clip(
                Some(&Array::from_int(0)),
                Some(&Array::from_int(self.rel_extent - 1)),
            )
            .reshape(&[1, 1, q_len, kv_len])
            .broadcast_to(&[batch, self.num_heads, q_len, kv_len]);
        let bias = take_along_axis(&rel_logits, &clamped, -1);

        let dist_4d = relative_distance.reshape(&[1, 1, q_len, kv_len]);
        let in_bounds = dist_4d
            .gt(&Array::from_int(-1))
            .logical_and(&dist_4d.lt(&Array::from_int(self.rel_extent)))
            .broadcast_to(&[batch, self.num_heads, q_len, kv_len]);
        let zeros = Array::zeros_like(&bias);
        Ok(in_bounds.where_cond(&bias, &zeros))
    }
}

/// Hybrid sliding/full attention block for Inkling 2 / Inkling 2 Loop.
#[derive(Debug, Clone)]
pub struct Inkling2Attention {
    /// Query projection (`wq_du`).
    pub q_proj: nn::Linear,
    /// Query L2 clip scale `[num_heads, head_dim]` (`q_l2_clip.scale`).
    pub q_scale: Param<Array>,
    /// Key projection (`wk_dv`).
    pub k_proj: nn::Linear,
    /// Key short convolution (`k_sconv`).
    pub k_sconv: Inkling2KVConv,
    /// Value projection (`wv_dv`).
    pub v_proj: nn::Linear,
    /// Value short convolution (`v_sconv`).
    pub v_sconv: Inkling2KVConv,
    /// Attention output gate projection (`gate_attn`).
    pub gate_proj: nn::Linear,
    /// Attention output projection (`wo_ud`).
    pub o_proj: nn::Linear,
    /// Per-token attention sink projection (`attn_sink_proj`).
    pub sink_proj: nn::Linear,
    /// Hidden-state-conditioned relative-position bias (`rel_logits_proj` + `wr_du`).
    pub relative_position_bias: Inkling2RelativePositionBias,

    /// Physical layer index.
    pub layer_idx: usize,
    /// Whether this layer is sliding-window (`hybrid_sliding`).
    pub is_sliding: bool,
    /// Number of query attention heads.
    pub num_heads: i32,
    /// Number of key/value heads.
    pub num_kv_heads: i32,
    /// Per-head dimension.
    pub head_dim: i32,
    /// Attention score scaling `1 / sqrt(head_dim)`.
    pub scaling: f32,
    /// Sliding window size (`Some(1024)` for sliding layers, `None` for full layers).
    pub sliding_window: Option<i32>,
    /// L2 norm clip threshold for Q and K heads.
    pub qk_l2_clip_threshold: f32,
    /// Value unweighted RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// Log-scaling position floor (used when `!is_sliding`).
    pub log_scaling_n_floor: i32,
    /// Log-scaling alpha (used when `!is_sliding`).
    pub log_scaling_alpha: f32,
}

impl_module_params!(
    Inkling2Attention;
    q_proj, q_scale, k_proj, k_sconv, v_proj, v_sconv,
    gate_proj, o_proj, sink_proj, relative_position_bias
);

impl Inkling2Attention {
    /// Construct a sliding or full attention block for physical `layer_idx`.
    pub fn new(config: &Inkling2TextConfig, layer_idx: usize) -> Result<Self, Exception> {
        let is_sliding = config.is_sliding_layer(layer_idx);
        let (num_heads, num_kv_heads, head_dim) = config.layer_attention_dims(layer_idx);
        let sliding_window = is_sliding.then_some(config.sliding_window_size);
        let rel_extent = if is_sliding {
            config.sliding_window_size
        } else {
            config.rel_extent
        };
        let dtype = Dtype::Bfloat16.as_i32();

        let q_proj = nn::LinearBuilder::new(config.hidden_size, num_heads * head_dim)
            .bias(false)
            .build()?;
        let k_proj = nn::LinearBuilder::new(config.hidden_size, num_kv_heads * head_dim)
            .bias(false)
            .build()?;
        let v_proj = nn::LinearBuilder::new(config.hidden_size, num_kv_heads * head_dim)
            .bias(false)
            .build()?;
        let gate_proj = nn::LinearBuilder::new(config.hidden_size, num_heads * head_dim)
            .bias(false)
            .build()?;
        let o_proj = nn::LinearBuilder::new(num_heads * head_dim, config.hidden_size)
            .bias(false)
            .build()?;
        let sink_proj = nn::LinearBuilder::new(config.hidden_size, num_heads)
            .bias(false)
            .build()?;

        let kv_channels = num_kv_heads * head_dim;
        let k_sconv = if is_sliding {
            Inkling2KVConv::Static(Inkling2ShortConvolution::new(
                kv_channels,
                config.sconv_kernel_size,
            ))
        } else {
            Inkling2KVConv::Dynamic(Inkling2DynamicShortConvolution::new(
                kv_channels,
                config.hidden_size,
                num_kv_heads,
                config.sconv_kernel_size,
            )?)
        };
        let v_sconv = if is_sliding {
            Inkling2KVConv::Static(Inkling2ShortConvolution::new(
                kv_channels,
                config.sconv_kernel_size,
            ))
        } else {
            Inkling2KVConv::Dynamic(Inkling2DynamicShortConvolution::new(
                kv_channels,
                config.hidden_size,
                num_kv_heads,
                config.sconv_kernel_size,
            )?)
        };

        let relative_position_bias =
            Inkling2RelativePositionBias::new(config, num_heads, rel_extent, !is_sliding)?;

        Ok(Self {
            q_proj,
            q_scale: Param::new(Array::ones(&[num_heads, head_dim], dtype)),
            k_proj,
            k_sconv,
            v_proj,
            v_sconv,
            gate_proj,
            o_proj,
            sink_proj,
            relative_position_bias,
            layer_idx,
            is_sliding,
            num_heads,
            num_kv_heads,
            head_dim,
            scaling: (head_dim as f32).powf(-0.5),
            sliding_window,
            qk_l2_clip_threshold: config.qk_l2_clip_threshold,
            rms_norm_eps: config.rms_norm_eps,
            log_scaling_n_floor: config.log_scaling_n_floor,
            log_scaling_alpha: config.log_scaling_alpha,
        })
    }

    /// Run self-attention using `cache_layer_idx` in `kv_cache` and slots `[0, 1]` in `mamba_cache`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        q_hidden: &Array,
        k_hidden: &Array,
        v_hidden: &Array,
        position_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        cache_layer_idx: usize,
    ) -> Result<Array, Exception> {
        let batch = q_hidden.dim(0);
        let q_len = q_hidden.dim(1);

        let q =
            self.q_proj
                .forward(q_hidden)
                .reshape(&[batch, q_len, self.num_heads, self.head_dim]);
        let mut q = scaled_l2_clip(&q, self.q_scale.as_ref(), self.qk_l2_clip_threshold);
        if !self.is_sliding {
            q = apply_log_scale(
                &q,
                position_ids,
                self.log_scaling_n_floor,
                self.log_scaling_alpha,
            );
        }
        let q = q.transpose_axes(&[0, 2, 1, 3]);

        let conv_base = cache_layer_idx * 4;
        let k_lin = self.k_proj.forward(k_hidden);
        let v_lin = self.v_proj.forward(v_hidden);
        let (k_conv, v_conv) = match mamba_cache {
            Some(mc) => (
                self.k_sconv
                    .forward(&k_lin, k_hidden, Some(mc), conv_base)?,
                self.v_sconv
                    .forward(&v_lin, v_hidden, Some(mc), conv_base + 1)?,
            ),
            None => (
                self.k_sconv.forward(&k_lin, k_hidden, None, conv_base)?,
                self.v_sconv
                    .forward(&v_lin, v_hidden, None, conv_base + 1)?,
            ),
        };

        let k = l2_clip(
            &k_conv.reshape(&[batch, q_len, self.num_kv_heads, self.head_dim]),
            self.qk_l2_clip_threshold,
        )
        .transpose_axes(&[0, 2, 1, 3]);
        let v = unweighted_rms_norm(
            &v_conv.reshape(&[batch, q_len, self.num_kv_heads, self.head_dim]),
            self.rms_norm_eps,
        )
        .transpose_axes(&[0, 2, 1, 3]);

        let (q_offset, mut k_all, mut v_all) = match kv_cache {
            Some(cache) => {
                let offset = cache.rope_offset_for(cache_layer_idx);
                let (k_full, v_full) = cache.update_and_fetch(cache_layer_idx, &k, &v)?;
                (offset, k_full, v_full)
            }
            None => (0, k, v),
        };

        let mut kv_len = k_all.dim(2);
        let mut kv_offset = (q_offset + q_len - kv_len).max(0);

        // Trim sliding-window history outside the active window so long-context
        // decode stays O(sliding_window) instead of materializing [B, H, Q, total_len].
        if let Some(w) = self.sliding_window {
            let earliest = (q_offset - (w - 1)).max(kv_offset);
            if earliest > kv_offset {
                let drop_prefix = earliest - kv_offset;
                k_all = slice_axis(&k_all, 2, drop_prefix, kv_len);
                v_all = slice_axis(&v_all, 2, drop_prefix, kv_len);
                kv_offset = earliest;
                kv_len = k_all.dim(2);
            }
        }

        let q_pos = arange_range(q_offset, q_offset + q_len).expand_dims(1);
        let kv_pos = arange_range(kv_offset, kv_offset + kv_len).expand_dims(0);
        let rel_dist = q_pos.subtract(&kv_pos); // [q_len, kv_len]

        let position_bias =
            self.relative_position_bias
                .forward(q_hidden, &rel_dist, position_ids)?;
        let sinks = self
            .sink_proj
            .forward(q_hidden)
            .transpose_axes(&[0, 2, 1])
            .expand_dims(-1);

        // Apply causal (+ sliding window) mask and fold per-query sinks as a
        // zero-valued virtual KV token so attention runs inside MLX's fused
        // Metal SDPA kernel (with native GQA, no k_rep/v_rep copies).
        let mut valid = rel_dist.gt(&Array::from_int(-1));
        if let Some(w) = self.sliding_window {
            valid = valid.logical_and(&rel_dist.lt(&Array::from_int(w)));
        }
        let valid_4d = valid.reshape(&[1, 1, q_len, kv_len]).broadcast_to(&[
            batch,
            self.num_heads,
            q_len,
            kv_len,
        ]);
        let neg_inf = Array::full(
            &[batch, self.num_heads, q_len, kv_len],
            f32::NEG_INFINITY,
            Dtype::Float32.as_i32(),
        );
        let mut bias =
            valid_4d.where_cond(&position_bias.as_dtype(Dtype::Float32.as_i32()), &neg_inf);
        if let Some(ext_mask) = mask {
            let ext_tail = if ext_mask.dim(-1) > kv_len {
                let start = ext_mask.dim(-1) - kv_len;
                slice_axis(ext_mask, -1, start, ext_mask.dim(-1))
            } else {
                ext_mask.clone()
            };
            bias = bias.add(&ext_tail.as_dtype(Dtype::Float32.as_i32()));
        }

        let k_sink = Array::zeros(
            &[batch, self.num_kv_heads, 1, self.head_dim],
            k_all.dtype_raw(),
        );
        let v_sink = Array::zeros(
            &[batch, self.num_kv_heads, 1, self.head_dim],
            v_all.dtype_raw(),
        );
        let k_with_sink = concatenate_axis(&[&k_all, &k_sink], 2);
        let v_with_sink = concatenate_axis(&[&v_all, &v_sink], 2);
        let bias_with_sink =
            concatenate_axis(&[&bias, &sinks.as_dtype(Dtype::Float32.as_i32())], -1)
                .as_dtype(q.dtype_raw());
        let attn_out = q
            .sdpa_with_mask(
                &k_with_sink,
                &v_with_sink,
                self.scaling,
                Some(&bias_with_sink),
            )
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, q_len, self.num_heads * self.head_dim]);

        let gate = sigmoid(
            &self
                .gate_proj
                .forward(q_hidden)
                .as_dtype(Dtype::Float32.as_i32()),
        );
        let gated = attn_out
            .as_dtype(Dtype::Float32.as_i32())
            .multiply(&gate)
            .as_dtype(attn_out.dtype_raw());
        Ok(self.o_proj.forward(&gated))
    }
}

/// Block attention residual module aggregating prior block outputs and the partial state.
///
/// Always computes and returns in `Float32`.
#[derive(Debug, Clone)]
pub struct Inkling2BlockAttentionResidual {
    /// Learned query vectors `[num_queries, hidden_size]` stored in `Float32`.
    pub query: Param<Array>,
    /// Number of queries (`1` for sliding / MLP / final, `3` for full attention Q/K/V).
    pub num_queries: i32,
    /// Hidden size.
    pub hidden_size: i32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

impl_module_params!(Inkling2BlockAttentionResidual; query);

impl Inkling2BlockAttentionResidual {
    /// Construct a block attention residual module.
    pub fn new(hidden_size: i32, num_queries: i32, eps: f32) -> Self {
        Self {
            query: Param::new(Array::zeros_f32(&[num_queries, hidden_size])),
            num_queries,
            hidden_size,
            eps,
        }
    }

    /// Attend over `[block_states, partial]` and return `num_queries` `[B, T, D]` tensors in `Float32`.
    pub fn forward(&self, block_states: &Array, partial: &Array) -> Vec<Array> {
        let partial_exp = partial.as_dtype(Dtype::Float32.as_i32()).expand_dims(-2);
        let stacked = if block_states.dim(2) == 0 {
            partial_exp
        } else {
            concatenate_axis(
                &[
                    &block_states.as_dtype(Dtype::Float32.as_i32()),
                    &partial_exp,
                ],
                -2,
            )
        };
        let normed = unweighted_rms_norm(&stacked, self.eps); // [B, T, N, D] f32
        let batch = normed.dim(0);
        let seq_len = normed.dim(1);

        let q = self
            .query
            .as_ref()
            .as_dtype(Dtype::Float32.as_i32())
            .reshape(&[1, 1, self.num_queries, self.hidden_size])
            .broadcast_to(&[batch, seq_len, self.num_queries, self.hidden_size]);

        let scale = Array::from_f32((self.hidden_size as f32).powf(-0.5));
        let logits = q.matmul(&normed.swap_axes(-1, -2)).multiply(&scale);
        let weights = logits.softmax_precise(-1);
        let out = weights.matmul(&normed); // [B, T, Q, D] f32

        (0..self.num_queries)
            .map(|i| slice_axis(&out, -2, i, i + 1).squeeze(-2))
            .collect()
    }
}

/// Cross-pass attention residual retrieving `[Q, K, V, MLP]` messages from previous loop blocks.
#[derive(Debug, Clone)]
pub struct Inkling2MessageAttentionResidual {
    /// Merged query tensor `[num_loop_layers, 4, hidden_size]` stored in `Float32`.
    pub query: Param<Array>,
    /// Number of looped layers (`core_end - core_start`).
    pub num_loop_layers: usize,
    /// Hidden dimension.
    pub hidden_size: i32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

impl_module_params!(Inkling2MessageAttentionResidual; query);

impl Inkling2MessageAttentionResidual {
    /// Construct a message attention residual module.
    pub fn new(num_loop_layers: usize, hidden_size: i32, eps: f32) -> Self {
        Self {
            query: Param::new(Array::zeros_f32(&[num_loop_layers as i32, 4, hidden_size])),
            num_loop_layers,
            hidden_size,
            eps,
        }
    }

    /// Retrieve `[query_msg, key_msg, value_msg, mlp_msg]` for `loop_layer_idx` in `Float32`.
    pub fn forward(
        &self,
        block_states: &Array,
        partial: &Array,
        loop_layer_idx: usize,
    ) -> [Array; 4] {
        let partial_exp = partial.as_dtype(Dtype::Float32.as_i32()).expand_dims(-2);
        let stacked = if block_states.dim(2) == 0 {
            partial_exp
        } else {
            concatenate_axis(
                &[
                    &block_states.as_dtype(Dtype::Float32.as_i32()),
                    &partial_exp,
                ],
                -2,
            )
        };
        let normed = unweighted_rms_norm(&stacked, self.eps);
        let batch = normed.dim(0);
        let seq_len = normed.dim(1);

        let idx = loop_layer_idx as i32;
        let q = slice_axis(
            &self.query.as_ref().as_dtype(Dtype::Float32.as_i32()),
            0,
            idx,
            idx + 1,
        )
        .reshape(&[1, 1, 4, self.hidden_size])
        .broadcast_to(&[batch, seq_len, 4, self.hidden_size]);

        let scale = Array::from_f32((self.hidden_size as f32).powf(-0.5));
        let logits = q.matmul(&normed.swap_axes(-1, -2)).multiply(&scale);
        let weights = logits.softmax_precise(-1);
        let out = weights.matmul(&normed); // [B, T, 4, D] f32

        [
            slice_axis(&out, -2, 0, 1).squeeze(-2),
            slice_axis(&out, -2, 1, 2).squeeze(-2),
            slice_axis(&out, -2, 2, 3).squeeze(-2),
            slice_axis(&out, -2, 3, 4).squeeze(-2),
        ]
    }
}

/// Low-rank message gate mixing current hidden states with a cross-pass message:
/// `(1 - tanh(forget)) * h + tanh(gain) * message`.
#[derive(Debug, Clone)]
pub struct Inkling2MessageGate {
    /// Down-projection `2 * hidden_size -> gate_rank` (checkpoint `down_weight`, bf16).
    pub down_proj: nn::Linear,
    /// Forget gate projection `gate_rank -> hidden_size` (checkpoint `forget_weight`, f32).
    pub forget_gate_proj: nn::Linear,
    /// Gain gate projection `gate_rank -> hidden_size` (checkpoint `gain_weight`, f32).
    pub message_gate_proj: nn::Linear,
    /// RMSNorm epsilon.
    pub eps: f32,
}

impl_module_params!(Inkling2MessageGate; down_proj, forget_gate_proj, message_gate_proj);

impl Inkling2MessageGate {
    /// Construct a message gate with rank `gate_rank`.
    pub fn new(hidden_size: i32, gate_rank: usize, eps: f32) -> Result<Self, Exception> {
        let rank = gate_rank as i32;
        let down_proj = nn::LinearBuilder::new(2 * hidden_size, rank)
            .bias(false)
            .build()?;
        let forget_gate_proj =
            nn::Linear::from_weight(Array::zeros_f32(&[hidden_size, rank]), None);
        let message_gate_proj =
            nn::Linear::from_weight(Array::zeros_f32(&[hidden_size, rank]), None);
        Ok(Self {
            down_proj,
            forget_gate_proj,
            message_gate_proj,
            eps,
        })
    }

    /// Compute `(1 - forget) * h + gain * msg` in `Float32`.
    pub fn forward(&mut self, hidden_states: &Array, message: &Array) -> Result<Array, Exception> {
        let h_f32 = hidden_states.as_dtype(Dtype::Float32.as_i32());
        let m_f32 = message.as_dtype(Dtype::Float32.as_i32());

        let normed_h = unweighted_rms_norm(&h_f32, self.eps);
        let normed_m = unweighted_rms_norm(&m_f32, self.eps);
        let gate_in = concatenate_axis(&[&normed_h, &normed_m], -1)
            .as_dtype(self.down_proj.weight.value.dtype_raw());
        let gate_h = self
            .down_proj
            .forward(&gate_in)
            .as_dtype(Dtype::Float32.as_i32());

        let forget = tanh(&self.forget_gate_proj.forward(&gate_h));
        let gain = tanh(&self.message_gate_proj.forward(&gate_h));
        let one_minus_forget = Array::from_f32(1.0).subtract(&forget);
        Ok(one_minus_forget
            .multiply(&h_f32)
            .add(&gain.multiply(&m_f32)))
    }
}

/// All four message gates (Q, K, V, MLP) on one looped decoder layer.
#[derive(Debug, Clone)]
pub struct Inkling2LayerMessageGates {
    /// Query message gate (`controllers.attn`).
    pub q: Inkling2MessageGate,
    /// Key message gate (`controllers.k`).
    pub k: Inkling2MessageGate,
    /// Value message gate (`controllers.v`).
    pub v: Inkling2MessageGate,
    /// MLP message gate (`controllers.mlp`).
    pub mlp: Inkling2MessageGate,
}

impl_module_params!(Inkling2LayerMessageGates; q, k, v, mlp);

impl Inkling2LayerMessageGates {
    /// Construct Q/K/V/MLP message gates.
    pub fn new(hidden_size: i32, gate_rank: usize, eps: f32) -> Result<Self, Exception> {
        Ok(Self {
            q: Inkling2MessageGate::new(hidden_size, gate_rank, eps)?,
            k: Inkling2MessageGate::new(hidden_size, gate_rank, eps)?,
            v: Inkling2MessageGate::new(hidden_size, gate_rank, eps)?,
            mlp: Inkling2MessageGate::new(hidden_size, gate_rank, eps)?,
        })
    }
}

/// Top-k sigmoid router with correction bias, running in `Float32`.
#[derive(Debug, Clone)]
pub struct Inkling2TopKRouter {
    /// Router weight `[num_experts, hidden_size]` stored in `Float32`.
    pub weight: Param<Array>,
    /// Bias correction added solely for top-k index selection `[num_experts]` in `Float32`.
    pub e_score_correction_bias: Param<Array>,
    /// Number of total experts.
    pub num_experts: i32,
    /// Active experts per token.
    pub top_k: i32,
    /// Multiplier applied to normalized weights (`8.0`).
    pub route_scale: f32,
}

impl_module_params!(Inkling2TopKRouter; weight, e_score_correction_bias);

impl Inkling2TopKRouter {
    /// Construct a top-k router.
    pub fn new(num_experts: i32, top_k: i32, hidden_size: i32, route_scale: f32) -> Self {
        Self {
            weight: Param::new(Array::zeros_f32(&[num_experts, hidden_size])),
            e_score_correction_bias: Param::new(Array::zeros_f32(&[num_experts])),
            num_experts,
            top_k,
            route_scale,
        }
    }

    /// Route flattened hidden states `[S, hidden]` -> `(inds [S, K], weights [S, K] f32)`.
    pub fn forward(&self, x_flat: &Array) -> (Array, Array) {
        let rows = x_flat.dim(0);
        let xf = x_flat.as_dtype(Dtype::Float32.as_i32());
        let wf = self.weight.as_ref().as_dtype(Dtype::Float32.as_i32());
        let bias = self
            .e_score_correction_bias
            .as_ref()
            .as_dtype(Dtype::Float32.as_i32());

        let logits = xf.matmul(&wf.t());
        let scores = sigmoid(&logits);
        let biased = scores.add(&bias);
        let inds = biased
            .argpartition(-self.top_k, -1)
            .slice(
                &[0, self.num_experts - self.top_k],
                &[rows, self.num_experts],
            )
            .stop_gradient();
        let raw_weights = take_along_axis(&scores, &inds, -1);
        let denom = raw_weights.sum_axis(-1, true).add(&Array::from_f32(1e-20));
        let weights = raw_weights
            .divide(&denom)
            .multiply(&Array::from_f32(self.route_scale));
        (inds, weights)
    }
}

/// Stacked routed experts holding either dense `[E, in, out]` or packed NVFP4 / MXFP8 weights.
#[derive(Debug, Clone)]
pub struct Inkling2Experts {
    /// Stacked gate projection `[E, hidden, inter]` dense or `[E, inter, packed]` quantized.
    pub gate: LayerWeight,
    /// Stacked up projection `[E, hidden, inter]` dense or `[E, inter, packed]` quantized.
    pub up: LayerWeight,
    /// Stacked down projection `[E, inter, hidden]` dense or `[E, hidden, packed]` quantized.
    pub down: LayerWeight,
    /// Softcap on the linear gate factor (`4.0`).
    pub gate_softcap: f32,
    /// Softcap on the up projection (`25.0`).
    pub up_softcap: f32,
}

impl Inkling2Experts {
    /// Placeholder dense experts before weights are loaded (zero-cost until populated).
    pub fn placeholder(gate_softcap: f32, up_softcap: f32) -> Self {
        let tiny = Array::zeros(&[1, 1, 1], Dtype::Bfloat16.as_i32());
        Self {
            gate: LayerWeight::Dense(tiny.clone()),
            up: LayerWeight::Dense(tiny.clone()),
            down: LayerWeight::Dense(tiny),
            gate_softcap,
            up_softcap,
        }
    }

    /// Construct dense experts `[E, out, in]` (automatically transposed to `[E, in, out]` for gather_mm).
    pub fn from_dense(
        gate: Array,
        up: Array,
        down: Array,
        gate_softcap: f32,
        up_softcap: f32,
    ) -> Self {
        Self {
            gate: LayerWeight::Dense(gate.swap_axes(-1, -2)),
            up: LayerWeight::Dense(up.swap_axes(-1, -2)),
            down: LayerWeight::Dense(down.swap_axes(-1, -2)),
            gate_softcap,
            up_softcap,
        }
    }

    /// Queue evaluation of all expert tensors (including packed NVFP4/MXFP8 arrays and scales).
    pub fn async_eval_ref(&self) {
        self.gate.async_eval_ref();
        self.up.async_eval_ref();
        self.down.async_eval_ref();
    }

    /// Synchronously evaluate all expert tensors for this layer.
    pub fn eval(&self) -> Result<(), Exception> {
        let mut arrays: Vec<&Array> = Vec::with_capacity(9);
        for lw in [&self.gate, &self.up, &self.down] {
            match lw {
                LayerWeight::Dense(w) => arrays.push(w),
                LayerWeight::Quantized {
                    weight,
                    scales,
                    biases,
                    tensor_scale,
                    ..
                } => {
                    arrays.push(weight);
                    arrays.push(scales);
                    if let Some(b) = biases {
                        arrays.push(b);
                    }
                    if let Some(ts) = tensor_scale {
                        arrays.push(ts);
                    }
                }
            }
        }
        pmetal_runtime::compat::transforms::eval(arrays)
    }

    /// Run top-k experts with fp32 accumulation and softcapped SwiGLU activation.
    pub fn forward(&self, x_flat: &Array, inds: &Array, weights_f32: &Array) -> Array {
        let in_dtype = x_flat.dtype_raw();
        let gate_cap = self.gate_softcap;
        let up_cap = self.up_softcap;
        let out = native_moe::switch_glu_with(
            x_flat,
            &self.gate,
            &self.up,
            &self.down,
            inds,
            weights_f32,
            move |gate, up, _| {
                let g = gate.as_dtype(Dtype::Float32.as_i32());
                let u = up.as_dtype(Dtype::Float32.as_i32());
                softcap(&g, gate_cap)
                    .multiply(&sigmoid(&g))
                    .multiply(&softcap(&u, up_cap))
                    .as_dtype(in_dtype)
            },
        );
        if out.dtype_raw() == in_dtype {
            out
        } else {
            out.as_dtype(in_dtype)
        }
    }
}

fn layer_weight_params(lw: &LayerWeight) -> ModuleParamRef<'_> {
    let mut out = ModuleParamRef::new();
    match lw {
        LayerWeight::Dense(w) => {
            out.insert("weight".into(), NestedValue::Value(w));
        }
        LayerWeight::Quantized {
            weight,
            scales,
            biases,
            tensor_scale,
            ..
        } => {
            out.insert("weight".into(), NestedValue::Value(weight));
            out.insert("scales".into(), NestedValue::Value(scales));
            if let Some(b) = biases {
                out.insert("biases".into(), NestedValue::Value(b));
            }
            if let Some(ts) = tensor_scale {
                out.insert("tensor_scale".into(), NestedValue::Value(ts));
            }
        }
    }
    out
}

fn layer_weight_params_mut(lw: &mut LayerWeight) -> ModuleParamMut<'_> {
    let mut out = ModuleParamMut::new();
    match lw {
        LayerWeight::Dense(w) => {
            out.insert("weight".into(), NestedValue::Value(w));
        }
        LayerWeight::Quantized {
            weight,
            scales,
            biases,
            tensor_scale,
            ..
        } => {
            out.insert("weight".into(), NestedValue::Value(weight));
            out.insert("scales".into(), NestedValue::Value(scales));
            if let Some(b) = biases {
                out.insert("biases".into(), NestedValue::Value(b));
            }
            if let Some(ts) = tensor_scale {
                out.insert("tensor_scale".into(), NestedValue::Value(ts));
            }
        }
    }
    out
}

fn layer_weight_param_count(lw: &LayerWeight) -> usize {
    match lw {
        LayerWeight::Dense(_) => 1,
        LayerWeight::Quantized {
            biases,
            tensor_scale,
            ..
        } => 2 + usize::from(biases.is_some()) + usize::from(tensor_scale.is_some()),
    }
}

impl ModuleParameters for Inkling2Experts {
    fn num_parameters(&self) -> usize {
        layer_weight_param_count(&self.gate)
            + layer_weight_param_count(&self.up)
            + layer_weight_param_count(&self.down)
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        let mut out = ModuleParamRef::new();
        out.insert(
            "gate".into(),
            NestedValue::Map(layer_weight_params(&self.gate)),
        );
        out.insert("up".into(), NestedValue::Map(layer_weight_params(&self.up)));
        out.insert(
            "down".into(),
            NestedValue::Map(layer_weight_params(&self.down)),
        );
        out
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        // Packed/stacked experts are held as frozen `LayerWeight`s.
        ModuleParamRef::new()
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        let mut out = ModuleParamMut::new();
        out.insert(
            "gate".into(),
            NestedValue::Map(layer_weight_params_mut(&mut self.gate)),
        );
        out.insert(
            "up".into(),
            NestedValue::Map(layer_weight_params_mut(&mut self.up)),
        );
        out.insert(
            "down".into(),
            NestedValue::Map(layer_weight_params_mut(&mut self.down)),
        );
        out
    }

    fn freeze_parameters(&mut self, _recursive: bool) {}
    fn unfreeze_parameters(&mut self, _recursive: bool) {}

    fn all_frozen(&self) -> Option<bool> {
        Some(true)
    }

    fn any_frozen(&self) -> Option<bool> {
        Some(true)
    }
}

/// Sparse MoE layer pairing [`Inkling2TopKRouter`] with [`Inkling2Experts`].
#[derive(Debug, Clone)]
pub struct Inkling2SparseMoeBlock {
    /// Sigmoid top-k router (`mlp.gate`).
    pub gate: Inkling2TopKRouter,
    /// Routed experts (`mlp.experts`).
    pub experts: Inkling2Experts,
    placeholder: bool,
    offloaded: Option<(usize, Arc<OffloadedExperts>)>,
}

impl ModuleParameters for Inkling2SparseMoeBlock {
    fn num_parameters(&self) -> usize {
        self.gate.num_parameters() + self.experts.num_parameters()
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        let mut out = ModuleParamRef::new();
        out.insert("gate".into(), NestedValue::Map(self.gate.parameters()));
        out.insert(
            "experts".into(),
            NestedValue::Map(self.experts.parameters()),
        );
        out
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        let mut out = ModuleParamRef::new();
        let gate = self.gate.trainable_parameters();
        if !gate.is_empty() {
            out.insert("gate".into(), NestedValue::Map(gate));
        }
        let experts = self.experts.trainable_parameters();
        if !experts.is_empty() {
            out.insert("experts".into(), NestedValue::Map(experts));
        }
        out
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        let mut out = ModuleParamMut::new();
        out.insert("gate".into(), NestedValue::Map(self.gate.parameters_mut()));
        out.insert(
            "experts".into(),
            NestedValue::Map(self.experts.parameters_mut()),
        );
        out
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        self.gate.freeze_parameters(recursive);
        self.experts.freeze_parameters(recursive);
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        self.gate.unfreeze_parameters(recursive);
        self.experts.unfreeze_parameters(recursive);
    }

    fn all_frozen(&self) -> Option<bool> {
        match (self.gate.all_frozen(), self.experts.all_frozen()) {
            (Some(a), Some(b)) => Some(a && b),
            (a, b) => a.or(b),
        }
    }

    fn any_frozen(&self) -> Option<bool> {
        match (self.gate.any_frozen(), self.experts.any_frozen()) {
            (Some(a), Some(b)) => Some(a || b),
            (a, b) => a.or(b),
        }
    }
}

impl VisitLinears for Inkling2SparseMoeBlock {
    fn visit_linears_mut(&mut self, _prefix: &str, _f: &mut dyn FnMut(&str, &mut nn::Linear)) {}
}

impl Inkling2SparseMoeBlock {
    /// Construct a sparse MoE block from `config`.
    pub fn new(config: &Inkling2TextConfig) -> Self {
        Self {
            gate: Inkling2TopKRouter::new(
                config.n_routed_experts,
                config.num_experts_per_tok,
                config.hidden_size,
                config.route_scale,
            ),
            experts: Inkling2Experts::placeholder(config.mlp_gate_softcap, config.mlp_up_softcap),
            placeholder: false,
            offloaded: None,
        }
    }

    pub fn set_placeholder(&mut self, value: bool) {
        self.placeholder = value;
    }

    pub fn is_placeholder(&self) -> bool {
        self.placeholder && self.offloaded.is_none()
    }

    pub fn offloaded_experts(&self) -> Option<&Arc<OffloadedExperts>> {
        self.offloaded.as_ref().map(|(_, e)| e)
    }

    pub fn attach_offload(&mut self, layer_idx: usize, experts: Arc<OffloadedExperts>) {
        self.offloaded = Some((layer_idx, experts));
        self.placeholder = false;
        self.experts =
            Inkling2Experts::placeholder(self.experts.gate_softcap, self.experts.up_softcap);
    }

    /// Forward pass over `[B, T, D]`.
    pub fn forward(&self, hidden_states: &Array) -> Result<Array, Exception> {
        let batch = hidden_states.dim(0);
        let seq_len = hidden_states.dim(1);
        let hidden = hidden_states.dim(2);
        let x_flat = hidden_states.reshape(&[batch * seq_len, hidden]);
        let (inds, weights_f32) = self.gate.forward(&x_flat);
        if let Some((layer_idx, ref experts)) = self.offloaded {
            let in_dtype = x_flat.dtype_raw();
            let gate_cap = self.experts.gate_softcap;
            let up_cap = self.experts.up_softcap;
            let (out, _) =
                experts.routed_with(layer_idx, &x_flat, &inds, &weights_f32, move |gate, up| {
                    let g = gate.as_dtype(Dtype::Float32.as_i32());
                    let u = up.as_dtype(Dtype::Float32.as_i32());
                    softcap(&g, gate_cap)
                        .multiply(&sigmoid(&g))
                        .multiply(&softcap(&u, up_cap))
                        .as_dtype(in_dtype)
                })?;
            let out = if out.dtype_raw() == in_dtype {
                out
            } else {
                out.as_dtype(in_dtype)
            };
            return Ok(out.reshape(&[batch, seq_len, hidden]));
        }
        Ok(self
            .experts
            .forward(&x_flat, &inds, &weights_f32)
            .reshape(&[batch, seq_len, hidden]))
    }
}

/// Helper: build `[B, T]` sequential position IDs starting at `offset` (`Int32`).
pub fn build_position_ids(batch: i32, seq_len: i32, offset: i32) -> Array {
    arange_range(offset, offset + seq_len)
        .reshape(&[1, seq_len])
        .broadcast_to(&[batch, seq_len])
}
