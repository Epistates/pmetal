//! Manifold-Constrained Hyper-Connections (mHC) for DeepSeek-V4.
//!
//! Expands the residual path into `M` parallel streams (`[B, S, M, D]`) and
//! constrains the residual stream-mixing matrix `h_res` (`[B, S, M, M]`) to
//! the Birkhoff polytope (doubly-stochastic matrices: non-negative entries
//! with all row and column sums equal to `1.0`) via log-space Sinkhorn-Knopp
//! normalization.

use pmetal_runtime::compat::{Array, Dtype, Exception, nn, ops};
use pmetal_runtime::impl_module_params;

/// Precomputed per-token hyper-connection mixing coefficients.
#[derive(Debug, Clone)]
pub struct HcCoeffs {
    /// Stream-collapse weights `[B, S, M]` feeding the sublayer branch.
    pub h_pre: Array,
    /// Stream-expansion weights `[B, S, M]` distributing the branch output.
    pub h_post: Array,
    /// Doubly-stochastic residual mixing matrix `[B, S, M, M]`.
    pub h_res: Array,
}

/// Numerically stable Sinkhorn-Knopp projection onto doubly-stochastic matrices.
///
/// Operates in `Float32` log-space using alternating row (`axis = -1`) and column
/// (`axis = -2`) `logsumexp` normalizations so arbitrary finite logits (including
/// large negative/positive values) never overflow or underflow `exp`.
///
/// # Arguments
/// * `logits` - Input tensor `[..., M, M]`.
/// * `iters` - Number of alternating row/column normalization passes (`>= 1`).
/// * `eps` - Positive floor applied before the final normalization guard.
pub fn sinkhorn_knopp(logits: &Array, iters: usize, eps: f32) -> Array {
    let orig_dtype = logits.dtype();
    let mut log_p = logits.as_dtype(Dtype::Float32.as_i32());
    let log_eps = Array::from_f32(eps.max(1e-12).ln());
    let steps = iters.max(1);
    for _ in 0..steps {
        let row_lse = ops::logsumexp(&log_p, -1, true);
        log_p = ops::maximum(&log_p.subtract(&row_lse), &log_eps);
        let col_lse = ops::logsumexp(&log_p, -2, true);
        log_p = ops::maximum(&log_p.subtract(&col_lse), &log_eps);
    }
    let p = log_p.exp();
    if orig_dtype == Dtype::Float32 {
        p
    } else {
        p.as_dtype(orig_dtype.as_i32())
    }
}

/// RMS normalization over the flattened stream axis `[B, S, M * D]` without
/// introducing extra learnable parameters beyond (`hc_base`, `hc_fn`, `hc_scale`).
fn unit_rms_norm(x: &Array, eps: f32) -> Array {
    let f32_dt = Dtype::Float32.as_i32();
    let xf = x.as_dtype(f32_dt);
    let var = xf.multiply(&xf).mean_axis(-1, true);
    let rsqrt = var.add(&Array::from_f32(eps)).rsqrt();
    xf.multiply(&rsqrt).as_dtype(x.dtype().as_i32())
}

/// Per-sublayer Manifold-Constrained Hyper-Connection.
///
/// Maps `[B, S, M, D]` streams to:
/// - `branch_in`: `[B, S, D]` via `h_pre`
/// - updated streams `[B, S, M, D] = h_res @ streams + h_post * branch_out`
#[derive(Debug, Clone)]
pub struct HyperConnection {
    /// Static bias `[M + M + M * M]` concatenated as `[pre, post, res]`.
    pub hc_base: Array,
    /// Dynamic projection `[M * D -> M + M + M * M]`.
    pub hc_fn: nn::Linear,
    /// Per-component gating scales `[3]` for `[pre, post, res]`.
    pub hc_scale: Array,
    pub hc_mult: i32,
    pub hidden_size: i32,
    pub sinkhorn_iters: usize,
    pub eps: f32,
}
impl_module_params!(HyperConnection; hc_base, hc_fn, hc_scale);

impl HyperConnection {
    /// Build an initialized `HyperConnection` whose residual map starts close
    /// to the identity across streams.
    pub fn new(
        hidden_size: i32,
        hc_mult: i32,
        sinkhorn_iters: usize,
        eps: f32,
    ) -> Result<Self, Exception> {
        let m = hc_mult.max(1);
        let total_out = m + m + m * m;
        let flat_dim = m * hidden_size;

        // Initialize hc_base:
        // - pre: uniform bias (0.0 -> sigmoid = 0.5)
        // - post: 0.0 (2 * sigmoid(0) = 1.0)
        // - res: strong diagonal so Sinkhorn starts near identity matrix
        let mut base = vec![0.0f32; total_out as usize];
        let res_off = (2 * m) as usize;
        for i in 0..m as usize {
            base[res_off + i * (m as usize) + i] = 4.0;
        }
        let hc_base = Array::from_f32_slice(&base, &[total_out]);
        let hc_fn = nn::LinearBuilder::new(flat_dim, total_out)
            .bias(false)
            .build()?;
        let hc_scale = Array::from_f32_slice(&[0.01f32, 0.01, 0.01], &[3]);

        Ok(Self {
            hc_base,
            hc_fn,
            hc_scale,
            hc_mult: m,
            hidden_size,
            sinkhorn_iters: sinkhorn_iters.max(1),
            eps: eps.max(1e-12),
        })
    }

    /// Lightweight placeholder constructor for checkpoint loading.
    pub fn new_for_loading(
        hidden_size: i32,
        hc_mult: i32,
        sinkhorn_iters: usize,
        eps: f32,
    ) -> Self {
        Self {
            hc_base: Array::zeros_f32(&[1]),
            hc_fn: nn::Linear::placeholder(),
            hc_scale: Array::zeros_f32(&[1]),
            hc_mult: hc_mult.max(1),
            hidden_size,
            sinkhorn_iters: sinkhorn_iters.max(1),
            eps: eps.max(1e-12),
        }
    }

    /// Compute `(h_pre, h_post, h_res)` and collapse `streams` (`[B, S, M, D]`)
    /// into the sublayer branch input (`[B, S, D]`).
    pub fn mix_pre(&self, streams: &Array) -> Result<(Array, HcCoeffs), Exception> {
        let b = streams.dim(0);
        let s = streams.dim(1);
        let m = self.hc_mult;
        let d = self.hidden_size;
        let orig_dtype = streams.dtype();
        let f32_dt = Dtype::Float32.as_i32();

        let flat = streams.reshape(&[b, s, m * d]);
        let normed = unit_rms_norm(&flat, self.eps);
        let raw = self.hc_fn.forward(&normed).as_dtype(f32_dt);

        let parts = ops::split_sections(&raw, &[m, 2 * m], -1);
        let base_parts = ops::split_sections(&self.hc_base.as_dtype(f32_dt), &[m, 2 * m], -1);
        let scale_f = self.hc_scale.as_dtype(f32_dt);
        let scale_pre = ops::slice_axis(&scale_f, 0, 0, 1);
        let scale_post = ops::slice_axis(&scale_f, 0, 1, 2);
        let scale_res = ops::slice_axis(&scale_f, 0, 2, 3);

        let pre_logits = parts[0].multiply(&scale_pre).add(&base_parts[0]);
        let post_logits = parts[1].multiply(&scale_post).add(&base_parts[1]);
        let res_logits = parts[2]
            .multiply(&scale_res)
            .add(&base_parts[2])
            .reshape(&[b, s, m, m]);

        let h_pre = ops::sigmoid(&pre_logits);
        let h_post = ops::sigmoid(&post_logits).multiply(&Array::from_f32(2.0));
        let h_res = sinkhorn_knopp(&res_logits, self.sinkhorn_iters, self.eps);

        let streams_f = streams.as_dtype(f32_dt);
        let branch_in = h_pre
            .expand_dims(-1)
            .multiply(&streams_f)
            .sum_axis(-2, false)
            .as_dtype(orig_dtype.as_i32());

        Ok((
            branch_in,
            HcCoeffs {
                h_pre,
                h_post,
                h_res,
            },
        ))
    }

    /// Mix the residual streams via doubly-stochastic `h_res` and distribute
    /// `branch_out` (`[B, S, D]`) back into `[B, S, M, D]` via `h_post`.
    pub fn mix_post(&self, streams: &Array, branch_out: &Array, coeffs: &HcCoeffs) -> Array {
        let orig_dtype = streams.dtype();
        let f32_dt = Dtype::Float32.as_i32();
        let streams_f = streams.as_dtype(f32_dt);
        let out_f = branch_out.as_dtype(f32_dt);

        // [B, S, M, M] @ [B, S, M, D] -> [B, S, M, D]
        let mixed_res = ops::matmul(&coeffs.h_res, &streams_f);
        // [B, S, M, 1] * [B, S, 1, D] -> [B, S, M, D]
        let distributed = coeffs
            .h_post
            .expand_dims(-1)
            .multiply(&out_f.expand_dims(-2));
        mixed_res.add(&distributed).as_dtype(orig_dtype.as_i32())
    }
}

/// Sigmoid-weighted stream collapse `[B, S, M, D] -> [B, S, D]` before final RMSNorm.
#[derive(Debug, Clone)]
pub struct HyperHead {
    pub hc_base: Array,
    pub hc_fn: nn::Linear,
    pub hc_scale: Array,
    pub hc_mult: i32,
    pub hidden_size: i32,
    pub eps: f32,
}
impl_module_params!(HyperHead; hc_base, hc_fn, hc_scale);

impl HyperHead {
    pub fn new(hidden_size: i32, hc_mult: i32, eps: f32) -> Result<Self, Exception> {
        let m = hc_mult.max(1);
        let hc_base = Array::zeros_f32(&[m]);
        let hc_fn = nn::LinearBuilder::new(m * hidden_size, m)
            .bias(false)
            .build()?;
        let hc_scale = Array::from_f32_slice(&[0.01f32], &[1]);
        Ok(Self {
            hc_base,
            hc_fn,
            hc_scale,
            hc_mult: m,
            hidden_size,
            eps: eps.max(1e-12),
        })
    }

    pub fn new_for_loading(hidden_size: i32, hc_mult: i32, eps: f32) -> Self {
        Self {
            hc_base: Array::zeros_f32(&[1]),
            hc_fn: nn::Linear::placeholder(),
            hc_scale: Array::zeros_f32(&[1]),
            hc_mult: hc_mult.max(1),
            hidden_size,
            eps: eps.max(1e-12),
        }
    }

    /// Collapse `[B, S, M, D]` streams into `[B, S, D]`.
    pub fn forward(&self, streams: &Array) -> Result<Array, Exception> {
        let b = streams.dim(0);
        let s = streams.dim(1);
        let m = self.hc_mult;
        let d = self.hidden_size;
        let orig_dtype = streams.dtype();
        let f32_dt = Dtype::Float32.as_i32();

        let flat = streams.reshape(&[b, s, m * d]);
        let normed = unit_rms_norm(&flat, self.eps);
        let logits = self
            .hc_fn
            .forward(&normed)
            .as_dtype(f32_dt)
            .multiply(&self.hc_scale.as_dtype(f32_dt))
            .add(&self.hc_base.as_dtype(f32_dt));
        let weights = ops::sigmoid(&logits); // [B, S, M]
        Ok(weights
            .expand_dims(-1)
            .multiply(&streams.as_dtype(f32_dt))
            .sum_axis(-2, false)
            .as_dtype(orig_dtype.as_i32()))
    }
}
