//! Kimi Delta Attention (KDA) layer with per-channel log-space decay,
//! separate short causal depthwise convolutions (`q_conv1d`, `k_conv1d`,
//! `v_conv1d`), and gated RMSNorm output projection.

use pmetal_cache::kv_cache::MambaCacheEntry;
use pmetal_runtime::compat::{Array, Dtype, Exception, Module, Param, fast, nn, ops, random};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::gated_delta::kimi_delta_attention_update;

use super::config::KimiLinearConfig;

/// Gated RMSNorm for KDA outputs: `rms_norm(x, weight, eps) * sigmoid(gate)`.
#[derive(Debug, Clone)]
pub struct KimiRmsNormGated {
    pub weight: Param<Array>,
    pub eps: f32,
}
impl_module_params!(KimiRmsNormGated; weight);

impl KimiRmsNormGated {
    pub fn new(head_dim: i32, eps: f32) -> Result<Self, Exception> {
        Ok(Self {
            weight: Param::new(Array::ones_f32(&[head_dim])),
            eps,
        })
    }

    pub fn forward(&self, x: &Array, gate: &Array) -> Result<Array, Exception> {
        let dtype = x.dtype_raw();
        let normed = fast::rms_norm(x, self.weight.as_ref(), self.eps);
        let gated = normed
            .cast(Dtype::Float32)
            .multiply(&nn::sigmoid(&gate.cast(Dtype::Float32)));
        Ok(gated.as_dtype(dtype))
    }
}

/// L2-normalize along the trailing head dimension in float32.
fn l2_norm(x: &Array, eps: f32) -> Array {
    let xf = x.cast(Dtype::Float32);
    let inv = ops::rsqrt(&xf.square().sum_axis(-1, true).add(&Array::from_f32(eps)));
    xf.multiply(&inv).as_dtype(x.dtype_raw())
}

/// Numerically stable `softplus(x) = max(x, 0) + log(1 + exp(-|x|))`.
fn softplus_f32(x: &Array) -> Array {
    let zero = Array::from_f32(0.0);
    ops::maximum(x, &zero).add(&ops::log1p(&ops::exp(&x.abs().negative())))
}

/// Kimi Delta Attention (KDA) linear attention layer.
///
/// Checkpoint layout matches `moonshotai/Kimi-Linear-48B-A3B-Instruct` and
/// Kimi-K3 (`g_proj` full-rank output gate variant).
#[derive(Debug, Clone)]
pub struct KimiDeltaAttention {
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub q_conv1d: nn::Conv1d,
    pub k_conv1d: nn::Conv1d,
    pub v_conv1d: nn::Conv1d,
    pub f_a_proj: nn::Linear,
    pub f_b_proj: nn::Linear,
    /// Per-head log decay multiplier `[num_heads]`.
    pub a_log: Param<Array>,
    /// Per-head per-channel decay bias `[num_heads * head_dim]`.
    pub dt_bias: Param<Array>,
    pub b_proj: nn::Linear,
    /// Low-rank output gate (`Kimi-Linear`): `g_a_proj -> g_b_proj`.
    pub g_a_proj: Option<nn::Linear>,
    pub g_b_proj: Option<nn::Linear>,
    /// Full-rank output gate (`Kimi-K3`).
    pub g_proj: Option<nn::Linear>,
    pub o_norm: KimiRmsNormGated,
    pub o_proj: nn::Linear,

    pub num_heads: i32,
    pub head_dim: i32,
    pub conv_kernel_size: i32,
    pub q_scale: f32,
    pub gate_lower_bound: Option<f32>,
    pub norm_eps: f32,
}
impl_module_params!(
    KimiDeltaAttention;
    q_proj,
    k_proj,
    v_proj,
    q_conv1d,
    k_conv1d,
    v_conv1d,
    f_a_proj,
    f_b_proj,
    a_log,
    dt_bias,
    b_proj,
    g_a_proj,
    g_b_proj,
    g_proj,
    o_norm,
    o_proj,
);

impl KimiDeltaAttention {
    pub fn new(config: &KimiLinearConfig) -> Result<Self, Exception> {
        let hidden = config.hidden_size;
        let num_heads = config.kda_num_heads();
        let head_dim = config.kda_head_dim();
        let proj_dim = num_heads * head_dim;
        let kernel = config.kda_conv_kernel_size();
        let low_rank = config.kda_low_rank_dim();
        let full_rank_gate = config.kda_uses_full_rank_gate();

        let build_linear = |in_d: i32, out_d: i32| {
            nn::LinearBuilder::new(in_d, out_d)
                .bias(false)
                .build()
        };
        let build_conv = || {
            nn::Conv1dBuilder::new(proj_dim, proj_dim, kernel)
                .groups(proj_dim)
                .padding(0)
                .bias(false)
                .build()
        };

        let (g_a_proj, g_b_proj, g_proj) = if full_rank_gate {
            (None, None, Some(build_linear(hidden, proj_dim)?))
        } else {
            (
                Some(build_linear(hidden, low_rank)?),
                Some(build_linear(low_rank, proj_dim)?),
                None,
            )
        };

        // Initialize A_log in log-space matching Mamba/GDN/KDA conventions.
        let a_init = random::uniform_range(0.0, 1.0, &[num_heads], Dtype::Float32)
            .add(&Array::from_f32(1e-4))
            .log();
        let dt_bias = Array::zeros_f32(&[proj_dim]);

        let gate_lower_bound = config
            .linear_attn_config
            .as_ref()
            .and_then(|c| c.gate_lower_bound);

        Ok(Self {
            q_proj: build_linear(hidden, proj_dim)?,
            k_proj: build_linear(hidden, proj_dim)?,
            v_proj: build_linear(hidden, proj_dim)?,
            q_conv1d: build_conv()?,
            k_conv1d: build_conv()?,
            v_conv1d: build_conv()?,
            f_a_proj: build_linear(hidden, low_rank)?,
            f_b_proj: build_linear(low_rank, proj_dim)?,
            a_log: Param::new(a_init),
            dt_bias: Param::new(dt_bias),
            b_proj: build_linear(hidden, num_heads)?,
            g_a_proj,
            g_b_proj,
            g_proj,
            o_norm: KimiRmsNormGated::new(head_dim, config.rms_norm_eps)?,
            o_proj: build_linear(proj_dim, hidden)?,
            num_heads,
            head_dim,
            conv_kernel_size: kernel,
            q_scale: (head_dim as f32).sqrt().recip(),
            gate_lower_bound,
            norm_eps: config.rms_norm_eps.max(1e-6),
        })
    }

    /// Forward pass for KDA over `[B, T, hidden]` with optional `MambaCacheEntry`.
    ///
    /// Conv state stores concatenated `[B, kernel - 1, 3 * num_heads * head_dim]`
    /// covering `(q, k, v)` in order; recurrent state stores `[B, Hv, Dv, Dk]`.
    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        mut cache: Option<&mut MambaCacheEntry>,
    ) -> Result<Array, Exception> {
        let b = x.dim(0);
        let t = x.dim(1);
        let h = self.num_heads;
        let d = self.head_dim;
        let proj_dim = h * d;

        let mut q_raw = self.q_proj.forward(x);
        let mut k_raw = self.k_proj.forward(x);
        let mut v_raw = self.v_proj.forward(x);

        if let Some(m) = mask {
            let m3 = m.reshape(&[m.dim(0), m.dim(1), 1]);
            let zero = Array::from_f32(0.0);
            q_raw = ops::r#where(&m3, &q_raw, &zero);
            k_raw = ops::r#where(&m3, &k_raw, &zero);
            v_raw = ops::r#where(&m3, &v_raw, &zero);
        }

        let (q_in, k_in, v_in) = if self.conv_kernel_size > 1 {
            let qkv_cat = ops::concatenate_axis(&[&q_raw, &k_raw, &v_raw], -1);
            let padded = match cache.as_deref_mut() {
                Some(entry) => entry.update_conv_state(&qkv_cat, self.conv_kernel_size)?,
                None => {
                    let history = ops::zeros_dtype(
                        &[b, self.conv_kernel_size - 1, proj_dim * 3],
                        qkv_cat.dtype(),
                    );
                    ops::concatenate_axis(&[&history, &qkv_cat], 1)
                }
            };
            let parts = ops::split_sections(&padded, &[proj_dim, proj_dim * 2], -1);
            (parts[0].clone(), parts[1].clone(), parts[2].clone())
        } else {
            (q_raw, k_raw, v_raw)
        };

        let q = nn::silu(&Module::forward(&mut self.q_conv1d, &q_in)?)
            .reshape(&[b, t, h, d]);
        let k = nn::silu(&Module::forward(&mut self.k_conv1d, &k_in)?)
            .reshape(&[b, t, h, d]);
        let v = nn::silu(&Module::forward(&mut self.v_conv1d, &v_in)?)
            .reshape(&[b, t, h, d]);

        let q = l2_norm(&q, self.norm_eps).multiply(&Array::from_f32(self.q_scale));
        let k = l2_norm(&k, self.norm_eps);

        // Low-rank per-channel log-space decay gate g_log: [B, T, Hv, Dk].
        let f_mid = self.f_a_proj.forward(x);
        let f_raw = self
            .f_b_proj
            .forward(&f_mid)
            .cast(Dtype::Float32)
            .reshape(&[b, t, h, d]);
        let a_exp = self
            .a_log
            .as_ref()
            .cast(Dtype::Float32)
            .reshape(&[1, 1, h, 1])
            .exp();
        let dt_b = self
            .dt_bias
            .as_ref()
            .cast(Dtype::Float32)
            .reshape(&[1, 1, h, d]);
        let mut g_log = a_exp.negative().multiply(&softplus_f32(&f_raw.add(&dt_b)));
        if let Some(lb) = self.gate_lower_bound {
            g_log = ops::maximum(&g_log, &Array::from_f32(lb));
        }

        let beta = nn::sigmoid(&self.b_proj.forward(x).cast(Dtype::Float32));
        let prev_state = cache.as_deref().and_then(|e| e.ssm_state.clone());

        let (y, new_state) =
            kimi_delta_attention_update(&q, &k, &v, &g_log, &beta, prev_state.as_ref(), mask)?;
        if let Some(entry) = cache {
            entry.ssm_state = Some(new_state);
        }

        let gate = if let Some(ref g_proj) = self.g_proj {
            g_proj.forward(x)
        } else {
            let ga = self
                .g_a_proj
                .as_ref()
                .ok_or_else(|| Exception::custom("KimiDeltaAttention: missing g_a_proj"))?;
            let gb = self
                .g_b_proj
                .as_ref()
                .ok_or_else(|| Exception::custom("KimiDeltaAttention: missing g_b_proj"))?;
            gb.forward(&ga.forward(x))
        }
        .reshape(&[b, t, h, d]);

        let y = self
            .o_norm
            .forward(&y, &gate)?
            .reshape(&[b, t, proj_dim]);
        Ok(self.o_proj.forward(&y))
    }
}
