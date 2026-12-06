//! Cut cross-entropy: the cross-entropy of an LM head's logits without ever
//! holding all of them, forward or backward.
//!
//! Wijmans et al., "Cut Your Losses in Large-Vocabulary Language Models"
//! (arXiv 2411.09009), with the reference implementation at
//! <https://github.com/apple/ml-cross-entropy>. The loss of a token is
//! `logsumexp(logits) - logits[target]`, and both terms can be had without the
//! `[tokens, vocab]` logits.
//!
//! # The fused kernels
//!
//! On a Metal GPU the loss runs as fused kernels
//! ([`crate::inline_array::cut_cross_entropy_fused`]): the forward
//! builds 64×64 tiles of logits in the GEMM's registers and folds them into
//! each token's logsumexp and target logit as it goes. The backward uses the
//! softmax's sparsity as the paper does (gradient filtering): where the
//! softmax of a group of eight tokens stays under
//! [`CutCrossEntropyConfig::filter_eps`] across a tile of the vocabulary, that
//! group and tile are left out, and the forward records enough (each group's
//! largest logit per tile) to leave most of them out without recomputing
//! them. The rest are rebuilt and reduced into the gradients of the hidden
//! states and the head. The whole loss is one op with a custom VJP, so the
//! gradients reach the hidden states and the head, and any adapter folded
//! into the head, as through the full logits.
//!
//! # The chunked fallback
//!
//! Where the kernels can't run (no Metal GPU, a dtype other than f32, f16 or
//! bf16) the loss is built from MLX ops a vocabulary chunk at a time: a
//! chunk's logits, reduced to the chunk's `logsumexp` and the target logit if
//! the chunk holds it, dropped, and the chunks' `[tokens]` results combined.
//! Autograd would undo that by keeping every chunk's intermediates for the
//! backward pass, so each chunk runs under [`checkpoint_apply`], which keeps
//! only its inputs and outputs and rebuilds the chunk during the backward
//! pass. The fallback is taken with a warning, once per process.
//!
//! # Label smoothing and the z-loss
//!
//! Both are terms of the runtime's [`CrossEntropy`], which defines the loss of
//! a row from its statistics: `(1 − ε)(lse − z_y) + ε(lse − mean z) + λ·lse²`.
//! The z-loss needs only the `logsumexp` the kernels return. Smoothing needs
//! the mean logit, which the kernels do not produce; without a softcap it is
//! `scale · (h · mean_rows(W) + mean(b))`, computed with ordinary ops (so
//! autograd differentiates it for the hidden states, the head and the bias),
//! and with a softcap the loss takes the chunked path, which sums each chunk's
//! logits as it goes.
//!
//! # Precision
//!
//! As in the reference implementation: the logits come out of the GEMM in the
//! model's dtype (the GEMM accumulates in f32 and rounds once, which is
//! exactly the logits the model's own head produces), and everything after
//! that (bias, scale, softcap, max, exp, sum, the log) runs in f32. The target
//! logit is read out of the same tile, so the two terms of the loss see the
//! same logits.

use std::sync::Once;

use crate::compat::{Array, Dtype, Exception, ops};
use crate::inline_array::{
    FusedCceParams, LogitRowStats, checkpoint_apply, cut_cross_entropy_fused,
};
use crate::training::CrossEntropy;

/// Configuration for [`CutCrossEntropy`].
#[derive(Debug, Clone)]
pub struct CutCrossEntropyConfig {
    /// Vocabulary rows per chunk: the fused backward's logit gradients, in the
    /// head's dtype, and the fallback's logits, in f32, forward and backward,
    /// are `tokens × vocab_chunk_size` at a time.
    pub vocab_chunk_size: usize,
    /// Target id excluded from the loss.
    pub ignore_index: i32,
    /// `cap · tanh(logits / cap)` after the scale (Gemma 2, Gemma 4); 0
    /// disables it.
    pub softcap: f32,
    /// Multiplies the logits (Cohere, Granite); 1 disables it.
    pub logit_scale: f32,
    /// Label smoothing `ε` in `[0, 1)`: the target keeps `1 − ε` of its mass
    /// and `ε` goes to the uniform distribution over the vocabulary, as
    /// PyTorch's `label_smoothing` defines it. It needs the mean logit of each
    /// token, which the fused kernels do not produce. Without a softcap that
    /// mean is linear in the hidden state (`h · mean_rows(W) + mean(b)`) and
    /// costs one `[tokens, hidden] × [hidden]` product, differentiated by
    /// ordinary autograd; with a softcap the loss is computed a vocabulary
    /// chunk at a time instead.
    pub label_smoothing: f32,
    /// Weight `λ` of the auxiliary z-loss `λ · logsumexp(logits)²` (PaLM,
    /// Chowdhery et al. 2022), which keeps the softmax normalizer near 1. It
    /// is a function of the logsumexp the kernels already return, so it costs
    /// nothing on either path.
    pub z_loss: f32,
    /// Gradient filtering, which trades gradient precision for backward
    /// speed: the fused backward leaves out a tile of the vocabulary for a
    /// group of eight tokens when the softmax there is below this for each
    /// of them. A larger value leaves out more, so the backward is faster
    /// and the gradient further from f32; the loss itself is exact either
    /// way.
    ///
    /// `None` takes the head dtype's machine epsilon over 512 (2⁻¹⁶ for
    /// bf16, 2⁻¹⁹ for f16, 2⁻³² for f32), where the gradient is as close to
    /// f32 as the full logits'. `Some(2f32.powi(-12))` is the reference
    /// implementation's default for bf16 (epsilon over 32): on Qwen3-0.6B
    /// over 4,096 tokens of varied text it ran the step at the full logits'
    /// speed where the default is 16% slower, with the hidden states'
    /// gradient 1.25e-2 from f32 instead of 9.7e-3. `Some(0.0)` leaves out
    /// nothing.
    pub filter_eps: Option<f32>,
}

impl Default for CutCrossEntropyConfig {
    fn default() -> Self {
        Self {
            vocab_chunk_size: 4096,
            ignore_index: -100,
            softcap: 0.0,
            logit_scale: 1.0,
            label_smoothing: 0.0,
            z_loss: 0.0,
            filter_eps: None,
        }
    }
}

impl CutCrossEntropyConfig {
    /// The default configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the vocabulary chunk size.
    pub fn with_vocab_chunk_size(mut self, size: usize) -> Self {
        self.vocab_chunk_size = size;
        self
    }

    /// Set the ignored target id.
    pub fn with_ignore_index(mut self, index: i32) -> Self {
        self.ignore_index = index;
        self
    }

    /// Enable logit softcapping.
    pub fn with_softcap(mut self, softcap: f32) -> Self {
        self.softcap = softcap;
        self
    }

    /// Scale the logits.
    pub fn with_logit_scale(mut self, scale: f32) -> Self {
        self.logit_scale = scale;
        self
    }

    /// Smooth the target toward the uniform distribution by `epsilon`.
    ///
    /// # Panics
    /// If `epsilon` is not in `[0, 1)`.
    pub fn with_label_smoothing(mut self, epsilon: f32) -> Self {
        assert!(
            (0.0..1.0).contains(&epsilon),
            "label smoothing must be in [0, 1), got {epsilon}"
        );
        self.label_smoothing = epsilon;
        self
    }

    /// Add `weight · logsumexp²` to each token's loss.
    ///
    /// # Panics
    /// If `weight` is negative or not finite.
    pub fn with_z_loss(mut self, weight: f32) -> Self {
        assert!(
            weight.is_finite() && weight >= 0.0,
            "z-loss weight must be finite and non-negative, got {weight}"
        );
        self.z_loss = weight;
        self
    }

    /// Set the gradient filter's threshold (see
    /// [`filter_eps`](Self::filter_eps)).
    pub fn with_filter_eps(mut self, eps: f32) -> Self {
        self.filter_eps = Some(eps);
        self
    }
}

/// The default filter: the head dtype's machine epsilon over 512.
///
/// The reference implementation filters at epsilon over 32 (2⁻¹² for bf16),
/// each dropped value too small to change a sum of order one. The values a
/// token drops add up, though: on Qwen3-0.6B over 4,096 tokens of varied
/// text, filtering at 2⁻¹² left the hidden states' gradient 1.25e-2 away
/// from f32 against the bf16 full logits' 9.6e-3, and 2⁻¹⁴ still 1.06e-2.
/// At 2⁻¹⁶ it is 9.7e-3, the full logits' own precision.
fn auto_filter_eps(dtype: Dtype) -> f32 {
    let epsilon = match dtype {
        Dtype::Bfloat16 => 2f32.powi(-7),
        Dtype::Float16 => 2f32.powi(-10),
        _ => f32::EPSILON,
    };
    epsilon / 512.0
}

/// The dtype of `a · bᵀ` in MLX: the wider of the two, and f32 for a mix of
/// f16 and bf16.
fn product_dtype(a: Dtype, b: Dtype) -> Dtype {
    match (a, b) {
        (Dtype::Bfloat16, Dtype::Bfloat16) => Dtype::Bfloat16,
        (Dtype::Float16, Dtype::Float16) => Dtype::Float16,
        _ => Dtype::Float32,
    }
}

static FALLBACK: Once = Once::new();

/// Cut cross-entropy over an LM head. See the [module docs](self).
pub struct CutCrossEntropy {
    config: CutCrossEntropyConfig,
}

impl CutCrossEntropy {
    /// A loss with the given configuration.
    pub fn new(config: CutCrossEntropyConfig) -> Self {
        Self { config }
    }

    /// Mean cross-entropy over the targets that are not `ignore_index`, as an
    /// f32 scalar.
    ///
    /// * `hidden` - `[tokens, hidden]`
    /// * `weight` - the head, `[vocab, hidden]`
    /// * `targets` - `[tokens]`
    /// * `bias` - `[vocab]`, when the head has one
    pub fn forward(
        &self,
        hidden: &Array,
        weight: &Array,
        targets: &Array,
        bias: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.check_shapes(hidden, weight)?;
        let targets = Self::labels(targets);
        let stats = self.row_stats(hidden, weight, &targets, bias)?;
        Ok(self.mean(&stats, &targets, weight.dim(0)))
    }

    /// Per-token log-probabilities (`[tokens]` f32) and valid-token mask
    /// (`[tokens]` f32, `0.0` at `ignore_index`) computed without
    /// materializing the `[tokens, vocab]` logit matrix.
    ///
    /// * `hidden` - `[tokens, hidden]`
    /// * `weight` - the head, `[vocab, hidden]`
    /// * `targets` - `[tokens]`
    /// * `bias` - `[vocab]`, when the head has one
    pub fn per_token_logps(
        &self,
        hidden: &Array,
        weight: &Array,
        targets: &Array,
        bias: Option<&Array>,
    ) -> Result<(Array, Array), Exception> {
        self.check_shapes(hidden, weight)?;
        let targets = Self::labels(targets);
        let stats = self.row_stats(hidden, weight, &targets, bias)?;
        let (nll, valid) = CrossEntropy::new()
            .with_ignore_index(self.config.ignore_index)
            .per_token_from_row_stats(&stats, &targets, weight.dim(0));
        Ok((nll.negative(), valid))
    }

    /// Each token's `logsumexp` over the vocabulary (`[tokens]` f32) and the
    /// temperature-scaled student logits gathered at `indices` (`[tokens, k]`
    /// f32), computed a vocabulary chunk at a time without materializing
    /// `[tokens, vocab]`.
    ///
    /// Both `lse` and the gathered logits divide by `temperature` after any
    /// logit scaling and softcap, so temperature softening matches
    /// `softcap(logit_scale * (h W^T + b)) / temperature`.
    pub fn chunked_lse_and_gathered_logits(
        &self,
        hidden: &Array,
        weight: &Array,
        bias: Option<&Array>,
        indices: &Array,
        temperature: f32,
    ) -> Result<(Array, Array), Exception> {
        self.check_shapes(hidden, weight)?;
        if indices.ndim() != 2 || indices.dim(0) != hidden.dim(0) {
            return Err(Exception::custom(format!(
                "cut cross-entropy sparse gather: hidden {:?} and indices {:?} shape mismatch",
                hidden.shape(),
                indices.shape()
            )));
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(Exception::custom(format!(
                "cut cross-entropy sparse gather: temperature must be positive and finite, got {temperature}"
            )));
        }

        let transform = Transform {
            scale: self.config.logit_scale,
            softcap: self.config.softcap,
        };
        let vocab = weight.dim(0);
        let chunk = self.config.vocab_chunk_size.clamp(1, i32::MAX as usize) as i32;
        let bounds: Vec<i32> = (1..)
            .map(|i| i * chunk)
            .take_while(|&b| b < vocab)
            .collect();
        let split = |a: &Array| -> Vec<Array> {
            if bounds.is_empty() {
                vec![a.clone()]
            } else {
                a.split(&bounds, 0)
            }
        };
        let weights = split(weight);
        let biases = bias.map(split);

        let n = hidden.dim(0);
        let k = indices.dim(1);
        let indices_i32 = Self::labels(indices);
        let f32_ = Dtype::Float32.as_i32();
        let inv_temp = if (temperature - 1.0).abs() > 1e-8 {
            Some(1.0 / temperature)
        } else {
            None
        };

        let mut lse = Array::from_f32(f32::NEG_INFINITY).broadcast_to(&[n]);
        let mut gathered = ops::zeros(&[n, k], Dtype::Float32);
        let mut h = hidden.clone();
        let mut start = 0;

        for (i, w) in weights.into_iter().enumerate() {
            let len = w.dim(0);
            let local = indices_i32.subtract(&Array::from_i32(start));
            let inside = local
                .greater_equal(&Array::from_i32(0))
                .logical_and(&local.less(&Array::from_i32(len)))
                .as_dtype(f32_);
            let local_clamped = local
                .maximum(&Array::from_i32(0))
                .minimum(&Array::from_i32(len - 1));
            start += len;

            let mut inputs = vec![h, w, lse, gathered];
            if let Some(biases) = &biases {
                inputs.push(biases[i].clone());
            }
            let out = checkpoint_apply(&inputs, move |a| {
                let mut z = a[0].matmul(&a[1].t());
                if let Some(b) = a.get(4) {
                    z = z.add(&b.as_dtype(z.dtype().as_i32()));
                }
                let mut z = transform.apply(z);
                if let Some(inv_t) = inv_temp {
                    z = z.multiply(&Array::from_f32(inv_t));
                }
                let picked = z.take_along_axis(&local_clamped, -1);
                let lse = a[2].logaddexp(&z.logsumexp(-1, false));
                let h = a[0].add(
                    &lse.expand_dims(-1)
                        .multiply(&Array::from_f32(0.0))
                        .as_dtype(a[0].dtype().as_i32()),
                );
                vec![lse, a[3].add(&picked.multiply(&inside)), h]
            });
            crate::check_unobserved_error().map_err(|e| {
                Exception::custom(format!("cut cross-entropy sparse chunk {i}: {e}"))
            })?;
            [lse, gathered, h] = out.try_into().map_err(|_| {
                Exception::custom("cut cross-entropy sparse: a chunk returned the wrong outputs")
            })?;
        }
        Ok((lse, gathered))
    }

    /// [`forward`](Self::forward) by the chunked fallback, whatever the
    /// device: for comparing the two.
    pub fn forward_chunked(
        &self,
        hidden: &Array,
        weight: &Array,
        targets: &Array,
        bias: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.check_shapes(hidden, weight)?;
        let targets = Self::labels(targets);
        let stats = self.chunked(hidden, weight, bias, &targets)?;
        Ok(self.mean(&stats, &targets, weight.dim(0)))
    }

    /// What the loss needs of each token's row of logits: by the fused
    /// kernels where they can run, else a chunk at a time.
    fn row_stats(
        &self,
        hidden: &Array,
        weight: &Array,
        targets: &Array,
        bias: Option<&Array>,
    ) -> Result<LogitRowStats, Exception> {
        // The row sum a smoothed loss needs has no closed form through a
        // softcap, and the kernels do not produce it.
        let needs_sum = self.config.label_smoothing > 0.0;
        if !(needs_sum && self.config.softcap > 0.0)
            && let Some((lse, target_logit)) = self.fused(hidden, weight, targets, bias)?
        {
            let logit_sum = if needs_sum {
                self.linear_logit_sum(hidden, weight, bias)
            } else {
                Array::from_f32(0.0)
            };
            return Ok(LogitRowStats {
                lse,
                target_logit,
                logit_sum,
            });
        }
        self.chunked(hidden, weight, bias, targets)
    }

    /// The sum over the vocabulary of each token's logits, `[tokens]` in f32,
    /// for logits without a softcap:
    /// `V · scale · (h · mean_rows(W) + mean(b))`.
    ///
    /// Plain ops, so autograd differentiates it for the hidden states, the
    /// head and the bias. The mean row of the head is taken in the head's
    /// dtype, rounded once, as a logit is.
    fn linear_logit_sum(&self, hidden: &Array, weight: &Array, bias: Option<&Array>) -> Array {
        let f32_ = Dtype::Float32.as_i32();
        let width = weight.dim(1);
        let mean_row = weight
            .mean_axis(0, false)
            .as_dtype(f32_)
            .reshape(&[width, 1]);
        let mut mean = hidden.as_dtype(f32_).matmul(&mean_row).squeeze_axes(&[-1]);
        if let Some(bias) = bias {
            mean = mean.add(&bias.as_dtype(f32_).mean_all());
        }
        mean.mul_scalar(self.config.logit_scale * weight.dim(0) as f32)
    }

    fn check_shapes(&self, hidden: &Array, weight: &Array) -> Result<(), Exception> {
        if hidden.ndim() != 2 || weight.ndim() != 2 || hidden.dim(1) != weight.dim(1) {
            return Err(Exception::custom(format!(
                "cut cross-entropy: hidden {:?} and head {:?} don't multiply",
                hidden.shape(),
                weight.shape()
            )));
        }
        Ok(())
    }

    /// Labels must never enter the trace: MLX ≥ 0.32 refuses a gather's
    /// gradient with respect to its indices.
    fn labels(targets: &Array) -> Array {
        targets.as_dtype(Dtype::Int32.as_i32()).stop_gradient()
    }

    /// The loss's definition: the runtime's cross-entropy with this
    /// configuration's ignore index, smoothing and z-loss, so the one formula
    /// serves the dense and the fused loss.
    fn loss(&self) -> CrossEntropy {
        CrossEntropy::new()
            .with_ignore_index(self.config.ignore_index)
            .with_label_smoothing(self.config.label_smoothing)
            .with_z_loss(self.config.z_loss)
    }

    /// The mean loss over the targets that aren't ignored.
    fn mean(&self, stats: &LogitRowStats, targets: &Array, vocab: i32) -> Array {
        self.loss().mean_from_row_stats(stats, targets, vocab)
    }

    /// Each token's `logsumexp` and target logit from the fused kernels, or
    /// `None` (after saying so, once) when they can't take these inputs.
    fn fused(
        &self,
        hidden: &Array,
        weight: &Array,
        targets: &Array,
        bias: Option<&Array>,
    ) -> Result<Option<(Array, Array)>, Exception> {
        let filter_eps = self
            .config
            .filter_eps
            .unwrap_or_else(|| auto_filter_eps(product_dtype(hidden.dtype(), weight.dtype())));
        let params = FusedCceParams {
            logit_scale: self.config.logit_scale,
            softcap: self.config.softcap,
            filter_eps,
            vocab_chunk: self.config.vocab_chunk_size,
        };
        match cut_cross_entropy_fused(hidden, weight, targets, bias, params) {
            Ok(Ok(out)) => Ok(Some((out.lse, out.target_logit))),
            Ok(Err(reason)) => {
                FALLBACK.call_once(|| {
                    tracing::warn!(
                        "cut cross-entropy: the fused Metal kernels can't run here ({reason}); \
                         computing the loss a vocabulary chunk at a time instead, which is slower"
                    );
                });
                Ok(None)
            }
            Err(e) => Err(Exception::custom(format!("cut cross-entropy: {e}"))),
        }
    }

    /// Each token's `logsumexp`, target logit and (when the loss smooths its
    /// labels) logit sum, all `[tokens]` in f32, a chunk of the vocabulary at
    /// a time and each chunk rebuilt for its backward pass.
    ///
    /// The target logit is read out of the chunk that holds it, as the
    /// reference implementation's forward kernel does, rather than gathered
    /// from the head: a gather's gradient is a scatter into a zeroed copy of
    /// the whole head, a second full-size array beside the one the chunks
    /// already produce.
    fn chunked(
        &self,
        hidden: &Array,
        weight: &Array,
        bias: Option<&Array>,
        targets: &Array,
    ) -> Result<LogitRowStats, Exception> {
        let needs_sum = self.config.label_smoothing > 0.0;
        let transform = Transform {
            scale: self.config.logit_scale,
            softcap: self.config.softcap,
        };
        let vocab = weight.dim(0);
        let chunk = self.config.vocab_chunk_size.clamp(1, i32::MAX as usize) as i32;
        let bounds: Vec<i32> = (1..)
            .map(|i| i * chunk)
            .take_while(|&b| b < vocab)
            .collect();
        let split = |a: &Array| -> Vec<Array> {
            if bounds.is_empty() {
                vec![a.clone()]
            } else {
                a.split(&bounds, 0)
            }
        };
        let weights = split(weight);
        let biases = bias.map(split);

        // The running logsumexp and target logit are threaded through the
        // chunks in order, and so are the hidden states: each chunk passes
        // them on as `h + 0·lse`, which is `h` exactly, but makes the next
        // chunk's matmul wait for this chunk's forward and this chunk's
        // backward wait for the next one's. Without that the chunks are
        // independent, and MLX schedules them side by side, which peaked
        // above the full logits' memory. Chained, a 4,212-token Qwen3-0.6B
        // step peaks at 1.5 GB against the full bf16 logits' 2.6 GB.
        let n = hidden.dim(0);
        let f32_ = Dtype::Float32.as_i32();
        let mut lse = Array::from_f32(f32::NEG_INFINITY).broadcast_to(&[n]);
        let mut target = ops::zeros(&[n], Dtype::Float32);
        let mut logit_sum = ops::zeros(&[n], Dtype::Float32);
        let mut h = hidden.clone();
        let mut start = 0;
        for (i, w) in weights.into_iter().enumerate() {
            let len = w.dim(0);
            // Where each target sits in this chunk, and whether it does at
            // all. Constants, so captured rather than passed: the closure's
            // inputs are what the checkpoint differentiates.
            let local = targets.subtract(&Array::from_i32(start));
            let inside = local
                .greater_equal(&Array::from_i32(0))
                .logical_and(&local.less(&Array::from_i32(len)))
                .as_dtype(f32_);
            let local = local
                .maximum(&Array::from_i32(0))
                .minimum(&Array::from_i32(len - 1))
                .expand_dims(-1);
            start += len;

            // h, w, lse, target, logit_sum, then the chunk's bias.
            let mut inputs = vec![h, w, lse, target, logit_sum];
            if let Some(biases) = &biases {
                inputs.push(biases[i].clone());
            }
            let out = checkpoint_apply(&inputs, move |a| {
                let mut z = a[0].matmul(&a[1].t());
                if let Some(b) = a.get(5) {
                    z = z.add(&b.as_dtype(z.dtype().as_i32()));
                }
                let z = transform.apply(z);
                let picked = z.take_along_axis(&local, -1).squeeze_axes(&[-1]);
                let lse = a[2].logaddexp(&z.logsumexp(-1, false));
                let logit_sum = if needs_sum {
                    a[4].add(&z.sum_axis(-1, false))
                } else {
                    a[4].clone()
                };
                let h = a[0].add(
                    &lse.expand_dims(-1)
                        .multiply(&Array::from_f32(0.0))
                        .as_dtype(a[0].dtype().as_i32()),
                );
                vec![lse, a[3].add(&picked.multiply(&inside)), logit_sum, h]
            });
            crate::check_unobserved_error()
                .map_err(|e| Exception::custom(format!("cut cross-entropy chunk {i}: {e}")))?;
            [lse, target, logit_sum, h] = out.try_into().map_err(|_| {
                Exception::custom("cut cross-entropy: a chunk returned the wrong outputs")
            })?;
        }
        Ok(LogitRowStats {
            lse,
            target_logit: target,
            logit_sum,
        })
    }
}

/// The logit transforms after the head, applied in f32.
#[derive(Debug, Clone, Copy)]
struct Transform {
    scale: f32,
    softcap: f32,
}

impl Transform {
    fn apply(self, logits: Array) -> Array {
        let mut z = logits.as_dtype(Dtype::Float32.as_i32());
        if self.scale != 1.0 {
            z = z.multiply(&Array::from_f32(self.scale));
        }
        if self.softcap > 0.0 {
            let cap = Array::from_f32(self.softcap);
            z = ops::tanh(&z.divide(&cap)).multiply(&cap);
        }
        z
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::random;
    use crate::inline_array::value_and_grad;

    fn drain() {
        if let Err(e) = crate::check_unobserved_error() {
            panic!("a runtime op threw: {e}");
        }
    }

    fn max_abs(a: &Array) -> f32 {
        a.abs().max(None).item_f32()
    }

    fn f32_(a: &Array) -> Array {
        a.as_dtype(Dtype::Float32.as_i32())
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Path {
        Fused,
        Chunked,
    }

    /// The loss by one path. The fused one must run: a fallback here would
    /// test the chunked path twice.
    fn loss_by(
        path: Path,
        cce: &CutCrossEntropy,
        hidden: &Array,
        weight: &Array,
        targets: &Array,
        bias: Option<&Array>,
    ) -> Array {
        match path {
            Path::Fused => {
                let labels = CutCrossEntropy::labels(targets);
                // A smoothed loss through a softcap has no fused form and
                // takes the chunked path by design.
                if !(cce.config.label_smoothing > 0.0 && cce.config.softcap > 0.0) {
                    assert!(
                        cce.fused(hidden, weight, &labels, bias).unwrap().is_some(),
                        "the fused kernels run on a Metal GPU"
                    );
                }
                let stats = cce.row_stats(hidden, weight, &labels, bias).unwrap();
                cce.mean(&stats, &labels, weight.dim(0))
            }
            Path::Chunked => cce.forward_chunked(hidden, weight, targets, bias).unwrap(),
        }
    }

    /// `softcap(scale · (h·Wᵀ + b))` in the inputs' dtype up to the head's
    /// output, then f32: the logits the model's own head produces.
    fn full_logits(
        config: &CutCrossEntropyConfig,
        h: &Array,
        w: &Array,
        b: Option<&Array>,
    ) -> Array {
        let mut z = h.matmul(&w.t());
        if let Some(b) = b {
            z = z.add(&b.as_dtype(z.dtype().as_i32()));
        }
        Transform {
            scale: config.logit_scale,
            softcap: config.softcap,
        }
        .apply(z)
    }

    /// The loss and its gradients with respect to the hidden states, the head
    /// and the bias (when there is one), by `loss`.
    fn with_grads(
        loss: impl Fn(&Array, &Array, Option<&Array>) -> Array,
        hidden: &Array,
        weight: &Array,
        bias: Option<&Array>,
    ) -> (f32, Vec<Array>) {
        let mut params = vec![hidden.clone(), weight.clone()];
        params.extend(bias.cloned());
        let (value, grads) = value_and_grad(|a| loss(&a[0], &a[1], a.get(2)), &params, &[]);
        let value = value.item_f32();
        drain();
        (value, grads)
    }

    fn by_path(
        path: Path,
        config: &CutCrossEntropyConfig,
        hidden: &Array,
        weight: &Array,
        targets: &Array,
        bias: Option<&Array>,
    ) -> (f32, Vec<Array>) {
        let cce = CutCrossEntropy::new(config.clone());
        with_grads(
            |h, w, b| loss_by(path, &cce, h, w, targets, b),
            hidden,
            weight,
            bias,
        )
    }

    fn by_full_logits(
        config: &CutCrossEntropyConfig,
        hidden: &Array,
        weight: &Array,
        targets: &Array,
        bias: Option<&Array>,
    ) -> (f32, Vec<Array>) {
        with_grads(
            |h, w, b| dense_loss(config).mean(&full_logits(config, h, w, b), targets),
            hidden,
            weight,
            bias,
        )
    }

    /// The runtime's dense cross-entropy with the configuration's terms.
    fn dense_loss(config: &CutCrossEntropyConfig) -> CrossEntropy {
        CrossEntropy::new()
            .with_ignore_index(config.ignore_index)
            .with_label_smoothing(config.label_smoothing)
            .with_z_loss(config.z_loss)
    }

    /// Problems with `got` against `want`, each gradient within `tol` of the
    /// reference's largest entry.
    fn compare(
        what: &str,
        (got, got_grads): &(f32, Vec<Array>),
        (want, want_grads): &(f32, Vec<Array>),
        tol: f32,
    ) -> Vec<String> {
        let mut problems = Vec::new();
        let gap = (got - want).abs();
        if gap.is_nan() || gap > tol * want.abs().max(1.0) {
            problems.push(format!("{what}: loss {got} vs {want}"));
        }
        for (name, g, w) in ["hidden", "head", "bias"]
            .iter()
            .zip(got_grads)
            .zip(want_grads)
            .map(|((n, g), w)| (n, g, w))
        {
            let diff = max_abs(&f32_(g).subtract(&f32_(w)));
            let scale = max_abs(&f32_(w));
            if diff.is_nan() || diff > tol * scale {
                problems.push(format!(
                    "{what}: {name} gradient off by {diff} (scale {scale})"
                ));
            }
        }
        problems
    }

    struct Case {
        hidden: Array,
        weight: Array,
        bias: Array,
        targets: Array,
    }

    /// 70 tokens (a full tile and a partial one), 200 vocabulary rows (three
    /// full tiles and a partial one), a width that is no multiple of the
    /// GEMM's depth, targets on the tiles' edges, repeated and ignored.
    fn ragged_case(dtype: Dtype) -> Case {
        random::seed(11);
        let (n, h, v) = (70, 40, 200);
        let mut ids: Vec<i32> = (0..n).map(|i| (i * 37 + 5) % v).collect();
        for (i, t) in [0, 63, 64, 127, 128, 191, 192, 199, 199, 3, 3, -100, -100]
            .into_iter()
            .enumerate()
        {
            ids[i * 5] = t;
        }
        Case {
            hidden: random::normal(&[n, h], Dtype::Float32).as_dtype(dtype.as_i32()),
            weight: random::normal(&[v, h], Dtype::Float32)
                .multiply(&Array::from_f32(0.4))
                .as_dtype(dtype.as_i32()),
            bias: random::normal(&[v], Dtype::Float32).as_dtype(dtype.as_i32()),
            targets: Array::from_i32_slice(&ids),
        }
    }

    fn transforms() -> Vec<(&'static str, CutCrossEntropyConfig)> {
        let base = || CutCrossEntropyConfig::new().with_vocab_chunk_size(64);
        vec![
            ("plain", base()),
            ("scaled", base().with_logit_scale(0.7)),
            ("softcapped", base().with_logit_scale(1.3).with_softcap(5.0)),
            (
                "smoothed",
                base().with_logit_scale(0.7).with_label_smoothing(0.1),
            ),
            ("z-loss", base().with_z_loss(2e-2)),
            (
                "smoothed, z-loss",
                base().with_label_smoothing(0.2).with_z_loss(1e-2),
            ),
            (
                "smoothed, softcapped, z-loss",
                base()
                    .with_logit_scale(1.3)
                    .with_softcap(5.0)
                    .with_label_smoothing(0.15)
                    .with_z_loss(1e-2),
            ),
        ]
    }

    /// Both paths give the full logits' loss and gradients (hidden states,
    /// head, bias) in f32, with every logit transform, over ragged tiles and
    /// several backward chunks.
    #[test]
    fn both_paths_match_the_full_logits() {
        let case = ragged_case(Dtype::Float32);
        let mut problems = Vec::new();
        for (name, config) in transforms() {
            let config = config.with_filter_eps(0.0);
            for bias in [None, Some(&case.bias)] {
                let want = by_full_logits(&config, &case.hidden, &case.weight, &case.targets, bias);
                for path in [Path::Fused, Path::Chunked] {
                    let got = by_path(
                        path,
                        &config,
                        &case.hidden,
                        &case.weight,
                        &case.targets,
                        bias,
                    );
                    let what = format!("{path:?} {name} bias={}", bias.is_some());
                    problems.extend(compare(&what, &got, &want, 2e-5));
                }
            }
        }
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    /// The fused path's gradients against a central finite difference of its
    /// own loss, along each gradient: the loss changes at the rate `|g|` along
    /// `g / |g|` exactly when the gradient is the loss's. Richardson over
    /// `H`, `H / 2` and `H / 4` cancels the difference's `h²` error.
    #[test]
    fn fused_gradients_match_finite_differences() {
        const H: f32 = 1e-2;
        let case = ragged_case(Dtype::Float32);
        let mut problems = Vec::new();
        for (name, config) in transforms() {
            let cce = CutCrossEntropy::new(config);
            let loss = |h: &Array, w: &Array, b: &Array| {
                let l = loss_by(Path::Fused, &cce, h, w, &case.targets, Some(b)).item_f32();
                drain();
                l
            };
            let (value, grads) = with_grads(
                |h, w, b| loss_by(Path::Fused, &cce, h, w, &case.targets, b),
                &case.hidden,
                &case.weight,
                Some(&case.bias),
            );
            let rounding = 128.0 * f32::EPSILON * value.abs().max(1.0) / H;
            for (i, which) in ["hidden", "head", "bias"].into_iter().enumerate() {
                let norm = grads[i].square().sum_all().sqrt().item_f32();
                let u = grads[i].divide(&Array::from_f32(norm));
                let at = |step: f32| {
                    let mut p = [case.hidden.clone(), case.weight.clone(), case.bias.clone()];
                    p[i] = p[i].add(&u.multiply(&Array::from_f32(step)));
                    loss(&p[0], &p[1], &p[2])
                };
                let central = |h: f32| (at(h) - at(-h)) / (2.0 * h);
                let d = [central(H), central(H / 2.0), central(H / 4.0)];
                let fd = [(4.0 * d[1] - d[0]) / 3.0, (4.0 * d[2] - d[1]) / 3.0];
                for fd in fd {
                    let gap = (fd - norm).abs();
                    if gap.is_nan() || gap > 2e-3 * norm + rounding {
                        problems.push(format!(
                            "{name}: {which} autograd |g| {norm} vs finite difference {fd}"
                        ));
                    }
                }
            }
        }
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    /// On a bf16 head the loss is the bf16 logits' loss taken in f32: the
    /// logsumexp and the target logit lose nothing beyond the head's own
    /// rounding. Reducing the logits in bf16 instead is off by 6e-3 here.
    #[test]
    fn a_bf16_head_is_reduced_in_f32() {
        random::seed(13);
        let (n, h, v) = (16, 64, 1000);
        let bf16 = Dtype::Bfloat16.as_i32();
        let hidden = random::normal(&[n, h], Dtype::Float32)
            .multiply(&Array::from_f32(2.0))
            .as_dtype(bf16);
        let weight = random::normal(&[v, h], Dtype::Float32)
            .multiply(&Array::from_f32(0.5))
            .as_dtype(bf16);
        let ids: Vec<i32> = (0..n).map(|i| (i * 61) % v).collect();
        let targets = Array::from_i32_slice(&ids);

        let want =
            crate::training::cross_entropy_loss(&f32_(&hidden.matmul(&weight.t())), &targets, -100)
                .item_f32();
        let cce = CutCrossEntropy::new(CutCrossEntropyConfig::new().with_vocab_chunk_size(128));
        for path in [Path::Fused, Path::Chunked] {
            let got = loss_by(path, &cce, &hidden, &weight, &targets, None).item_f32();
            drain();
            assert!(
                (got - want).abs() <= 1e-5 * want.abs(),
                "{path:?}: loss {got} vs the bf16 logits' f32 loss {want}"
            );
        }
    }

    /// In bf16, the fused gradients are the full logits' (with the softmax
    /// in f32) to bf16's precision, with the default filter on.
    #[test]
    fn a_bf16_head_trains_like_its_logits() {
        let case = ragged_case(Dtype::Bfloat16);
        let mut problems = Vec::new();
        for (name, config) in transforms() {
            let want = by_full_logits(
                &config,
                &case.hidden,
                &case.weight,
                &case.targets,
                Some(&case.bias),
            );
            let got = by_path(
                Path::Fused,
                &config,
                &case.hidden,
                &case.weight,
                &case.targets,
                Some(&case.bias),
            );
            problems.extend(compare(name, &got, &want, 1e-2));
        }
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    /// Gradient filtering: a vocabulary tile whose softmax is under the
    /// threshold for every token (here about e⁻²⁰) gets no gradient at all,
    /// and leaving it out moves the hidden states' gradient by less than
    /// bf16 can show. With the filter off, the same tile gets its (tiny)
    /// gradient.
    #[test]
    fn filtering_drops_what_the_softmax_does_not_reach() {
        random::seed(17);
        let (n, h, v) = (64, 32, 128);
        let bf16 = Dtype::Bfloat16.as_i32();
        let hidden = random::normal(&[n, h], Dtype::Float32)
            .multiply(&Array::from_f32(0.3))
            .as_dtype(bf16);
        let weight = random::normal(&[v, h], Dtype::Float32)
            .multiply(&Array::from_f32(0.3))
            .as_dtype(bf16);
        // The second tile sits 20 under the first.
        let shift: Vec<f32> = (0..v).map(|c| if c < 64 { 0.0 } else { -20.0 }).collect();
        let bias = Array::from_f32_slice(&shift, &[v]).as_dtype(bf16);
        let ids: Vec<i32> = (0..n).map(|i| (i * 7) % 64).collect();
        let targets = Array::from_i32_slice(&ids);
        let second = Array::from_i32_slice(&(64..v).collect::<Vec<_>>());

        let run = |eps: f32| {
            let config = CutCrossEntropyConfig::new().with_filter_eps(eps);
            by_path(
                Path::Fused,
                &config,
                &hidden,
                &weight,
                &targets,
                Some(&bias),
            )
        };
        let (_, filtered) = run(2f32.powi(-12));
        let (_, exact) = run(0.0);
        assert_eq!(max_abs(&f32_(&filtered[1].take_axis(&second, 0))), 0.0);
        assert_eq!(max_abs(&f32_(&filtered[2].take_axis(&second, 0))), 0.0);
        assert!(max_abs(&f32_(&exact[1].take_axis(&second, 0))) > 0.0);
        let moved = max_abs(&f32_(&filtered[0]).subtract(&f32_(&exact[0])));
        assert!(
            moved <= 2f32.powi(-9) * max_abs(&f32_(&exact[0])),
            "filtering moved the hidden states' gradient by {moved}"
        );
    }

    /// The forward's record can only bound a group of eight tokens: its
    /// largest logit in a tile against its smallest logsumexp. Here one token
    /// has a small logsumexp and another large logits in the second tile, so
    /// the bound keeps that tile, yet each token's softmax there is about
    /// e⁻²⁵. The recomputed softmax is what decides, and the tile still gets
    /// no gradient.
    #[test]
    fn filtering_decides_on_the_recomputed_softmax() {
        let (n, h, v) = (8, 8, 128);
        let mut w = vec![0.0f32; (v * h) as usize];
        for c in 0..v as usize {
            // The first tile reads feature 0 three times over, the second
            // feature 1 once.
            w[c * h as usize + if c < 64 { 0 } else { 1 }] = if c < 64 { 3.0 } else { 1.0 };
        }
        let mut x = vec![0.0f32; (n * h) as usize];
        for r in 0..n as usize {
            // Row 0: logits 30 in the first tile, 10 in the second.
            // The rest: 6 in the first tile, -15 in the second.
            let (a, b) = if r == 0 { (10.0, 10.0) } else { (2.0, -15.0) };
            x[r * h as usize] = a;
            x[r * h as usize + 1] = b;
        }
        let hidden = Array::from_f32_slice(&x, &[n, h]);
        let weight = Array::from_f32_slice(&w, &[v, h]);
        let targets = Array::from_i32_slice(&(0..n).map(|i| i * 5).collect::<Vec<_>>());
        let second = Array::from_i32_slice(&(64..v).collect::<Vec<_>>());
        let run = |eps: f32| {
            let config = CutCrossEntropyConfig::new().with_filter_eps(eps);
            by_path(Path::Fused, &config, &hidden, &weight, &targets, None)
        };
        let (_, filtered) = run(2f32.powi(-12));
        let (_, exact) = run(0.0);
        assert_eq!(max_abs(&filtered[1].take_axis(&second, 0)), 0.0);
        assert!(max_abs(&exact[1].take_axis(&second, 0)) > 0.0);
    }

    /// Ignored targets contribute neither loss nor gradient, and a batch of
    /// nothing but ignored targets is a zero loss rather than a NaN.
    #[test]
    fn ignored_targets_count_for_nothing() {
        random::seed(5);
        let hidden = random::normal(&[4, 8], Dtype::Float32);
        let weight = random::normal(&[16, 8], Dtype::Float32);
        let config = CutCrossEntropyConfig::new().with_vocab_chunk_size(4);
        for path in [Path::Fused, Path::Chunked] {
            let some = Array::from_i32_slice(&[0, -100, 5, -100]);
            let (_, grads) = by_path(path, &config, &hidden, &weight, &some, None);
            let ignored_rows = grads[0].take_axis(&Array::from_i32_slice(&[1, 3]), 0);
            assert_eq!(max_abs(&ignored_rows), 0.0, "{path:?}");

            let none = Array::from_i32_slice(&[-100, -100, -100, -100]);
            let (loss, _) = by_path(path, &config, &hidden, &weight, &none, None);
            assert_eq!(loss, 0.0, "{path:?}");
        }
    }

    /// A fused call that fails (here, one target short) reports an error,
    /// on its own and from inside a traced loss: there the runtime can't
    /// panic in MLX's callback, and the error comes back to the loss as an
    /// `Err` rather than a result computed on placeholders.
    #[test]
    fn a_failing_call_reports_its_error() {
        random::seed(9);
        let hidden = random::normal(&[4, 8], Dtype::Float32);
        let weight = random::normal(&[16, 8], Dtype::Float32);
        let short = Array::from_i32_slice(&[1, 2, 3]);
        let cce = CutCrossEntropy::new(CutCrossEntropyConfig::new());

        let err = crate::expect_runtime_errors(|| {
            cce.forward(&hidden, &weight, &short, None).unwrap_err()
        });
        assert!(err.to_string().contains("3 targets for 4 tokens"), "{err}");

        let seen = std::cell::RefCell::new(None);
        let (loss, _) = value_and_grad(
            |a| match cce.forward(&a[0], &weight, &short, None) {
                Ok(loss) => loss,
                Err(e) => {
                    *seen.borrow_mut() = Some(e.to_string());
                    Array::from_f32(0.0)
                }
            },
            std::slice::from_ref(&hidden),
            &[],
        );
        assert_eq!(loss.item_f32(), 0.0);
        let seen = seen.into_inner().expect("the traced call reported nothing");
        assert!(seen.contains("3 targets for 4 tokens"), "{seen}");
        drain();
    }

    /// Inputs of fewer than eight elements, which MLX hands a kernel in
    /// constant rather than device memory.
    #[test]
    fn tiny_inputs() {
        random::seed(7);
        let hidden = random::normal(&[3, 2], Dtype::Float32);
        let weight = random::normal(&[3, 2], Dtype::Float32);
        let targets = Array::from_i32_slice(&[2, 0, 1]);
        let config = CutCrossEntropyConfig::new().with_filter_eps(0.0);
        let want = by_full_logits(&config, &hidden, &weight, &targets, None);
        let got = by_path(Path::Fused, &config, &hidden, &weight, &targets, None);
        let problems = compare("tiny", &got, &want, 2e-5);
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    /// The mean loss in f64 from the values the arrays hold, by the
    /// definition: `(1 − ε)(lse − z_y) + ε(lse − mean z) + λ·lse²` per token.
    fn host_loss(config: &CutCrossEntropyConfig, case: &Case, bias: Option<&Array>) -> f64 {
        let read = |a: &Array| -> Vec<f64> {
            let mut a = f32_(a);
            a.eval();
            a.to_f32_vec(a.size())
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect()
        };
        let (n, width, vocab) = (case.hidden.dim(0), case.hidden.dim(1), case.weight.dim(0));
        let (h, w) = (read(&case.hidden), read(&case.weight));
        let b = bias.map(read);
        let targets: Vec<i32> = read(&case.targets).into_iter().map(|t| t as i32).collect();
        let (eps, z_weight) = (f64::from(config.label_smoothing), f64::from(config.z_loss));
        let (mut total, mut counted) = (0.0_f64, 0.0_f64);
        for (t, &target) in targets.iter().enumerate().take(n as usize) {
            if target == config.ignore_index {
                continue;
            }
            let row: Vec<f64> = (0..vocab as usize)
                .map(|j| {
                    let dot: f64 = (0..width as usize)
                        .map(|c| h[t * width as usize + c] * w[j * width as usize + c])
                        .sum();
                    let z =
                        f64::from(config.logit_scale) * (dot + b.as_ref().map_or(0.0, |b| b[j]));
                    if config.softcap > 0.0 {
                        let cap = f64::from(config.softcap);
                        cap * (z / cap).tanh()
                    } else {
                        z
                    }
                })
                .collect();
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse = max + row.iter().map(|z| (z - max).exp()).sum::<f64>().ln();
            let mean_z = row.iter().sum::<f64>() / row.len() as f64;
            total += (1.0 - eps) * (lse - row[target as usize])
                + eps * (lse - mean_z)
                + z_weight * lse * lse;
            counted += 1.0;
        }
        total / counted.max(1.0)
    }

    /// Label smoothing and the z-loss are what the definition says, in f64,
    /// on both paths, with and without a bias, a scale and a softcap, over
    /// ragged tiles and ignored targets.
    #[test]
    fn the_loss_is_the_definition_in_f64() {
        let case = ragged_case(Dtype::Float32);
        let mut problems = Vec::new();
        for (name, config) in transforms() {
            for bias in [None, Some(&case.bias)] {
                let want = host_loss(&config, &case, bias);
                for path in [Path::Fused, Path::Chunked] {
                    let cce = CutCrossEntropy::new(config.clone());
                    let got = f64::from(
                        loss_by(path, &cce, &case.hidden, &case.weight, &case.targets, bias)
                            .item_f32(),
                    );
                    drain();
                    if got.is_nan() || (got - want).abs() > 5e-5 * want.abs().max(1.0) {
                        problems.push(format!(
                            "{path:?} {name} bias={}: loss {got} vs {want}",
                            bias.is_some()
                        ));
                    }
                }
            }
        }
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    /// A smoothed loss is not the plain loss: the smoothing moves the value
    /// and the gradient, so a configuration that ignored it would fail here.
    #[test]
    fn smoothing_and_z_loss_change_the_loss() {
        let case = ragged_case(Dtype::Float32);
        let loss_of = |config: CutCrossEntropyConfig| {
            let cce = CutCrossEntropy::new(config);
            let l = cce
                .forward(&case.hidden, &case.weight, &case.targets, None)
                .unwrap()
                .item_f32();
            drain();
            l
        };
        let plain = loss_of(CutCrossEntropyConfig::new());
        let smoothed = loss_of(CutCrossEntropyConfig::new().with_label_smoothing(0.1));
        let z = loss_of(CutCrossEntropyConfig::new().with_z_loss(1e-2));
        assert!((smoothed - plain).abs() > 1e-2, "{smoothed} vs {plain}");
        assert!(z > plain + 1e-2, "{z} vs {plain}");
    }

    /// On a bf16 head the smoothed loss is the bf16 logits' loss, to bf16's
    /// precision: the mean row of the head is rounded once, as a logit is.
    #[test]
    fn a_bf16_head_smooths_like_its_logits() {
        let case = ragged_case(Dtype::Bfloat16);
        let mut problems = Vec::new();
        for (name, config) in transforms() {
            let want = by_full_logits(
                &config,
                &case.hidden,
                &case.weight,
                &case.targets,
                Some(&case.bias),
            );
            for path in [Path::Fused, Path::Chunked] {
                let got = by_path(
                    path,
                    &config,
                    &case.hidden,
                    &case.weight,
                    &case.targets,
                    Some(&case.bias),
                );
                problems.extend(compare(&format!("{path:?} {name}"), &got, &want, 1e-2));
            }
        }
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    /// The smoothing term over a large bf16 vocabulary: the mean logit comes
    /// out of a reduction over 100,000 rows, which accumulated in bf16 would
    /// lose most of its digits.
    #[test]
    fn the_mean_logit_of_a_large_bf16_head_is_accurate() {
        random::seed(23);
        let (n, h, v) = (8, 32, 100_000);
        let bf16 = Dtype::Bfloat16.as_i32();
        // A head whose rows share a common offset, so the mean row is not
        // noise around zero.
        let weight = random::normal(&[v, h], Dtype::Float32)
            .multiply(&Array::from_f32(0.5))
            .add(&Array::from_f32(0.3))
            .as_dtype(bf16);
        let hidden = random::normal(&[n, h], Dtype::Float32).as_dtype(bf16);
        let cce = CutCrossEntropy::new(CutCrossEntropyConfig::new().with_label_smoothing(0.1));
        let got = cce.linear_logit_sum(&hidden, &weight, None);
        let want = f32_(&hidden).matmul(&f32_(&weight).sum_axis(0, false).reshape(&[h, 1]));
        let (got, want) = (got.reshape(&[n]), want.reshape(&[n]));
        let scale = max_abs(&want);
        let diff = max_abs(&got.subtract(&want));
        drain();
        assert!(
            diff <= 5e-3 * scale,
            "logit sum off by {diff} against {scale}"
        );
    }

    /// Smoothing and the z-loss are checked when they are configured, and a
    /// batch of nothing but ignored targets stays a zero loss with them on.
    #[test]
    fn the_new_terms_are_validated_and_respect_ignoring() {
        for bad in [-0.1, 1.0, f32::NAN] {
            assert!(
                std::panic::catch_unwind(|| CutCrossEntropyConfig::new().with_label_smoothing(bad))
                    .is_err(),
                "smoothing {bad}"
            );
        }
        for bad in [-1e-3, f32::INFINITY, f32::NAN] {
            assert!(
                std::panic::catch_unwind(|| CutCrossEntropyConfig::new().with_z_loss(bad)).is_err(),
                "z-loss {bad}"
            );
        }
        random::seed(5);
        let hidden = random::normal(&[4, 8], Dtype::Float32);
        let weight = random::normal(&[16, 8], Dtype::Float32);
        let none = Array::from_i32_slice(&[-100, -100, -100, -100]);
        let config = CutCrossEntropyConfig::new()
            .with_vocab_chunk_size(4)
            .with_label_smoothing(0.1)
            .with_z_loss(1e-2);
        for path in [Path::Fused, Path::Chunked] {
            let (loss, grads) = by_path(path, &config, &hidden, &weight, &none, None);
            assert_eq!(loss, 0.0, "{path:?}");
            assert_eq!(max_abs(&grads[0]), 0.0, "{path:?}");
            assert_eq!(max_abs(&grads[1]), 0.0, "{path:?}");
        }
    }

    /// A second derivative (the gradient of a function of the hidden states'
    /// gradient, with respect to the head) goes through MLX ops, since the
    /// kernels have no VJP of their own, and matches the full logits'.
    #[test]
    fn a_second_derivative_matches_the_full_logits() {
        let case = ragged_case(Dtype::Float32);
        let config = CutCrossEntropyConfig::new()
            .with_vocab_chunk_size(64)
            .with_softcap(5.0)
            .with_filter_eps(0.0);
        let cce = CutCrossEntropy::new(config.clone());
        let outer = |inner: &dyn Fn(&Array, &Array) -> Array| {
            let (value, grads) = value_and_grad(
                |a| {
                    let (_, g) = value_and_grad(
                        |b| inner(&b[0], &a[0]),
                        std::slice::from_ref(&case.hidden),
                        &[],
                    );
                    g[0].square().sum_all()
                },
                std::slice::from_ref(&case.weight),
                &[],
            );
            let value = value.item_f32();
            drain();
            (value, grads)
        };
        let got = outer(&|h, w| loss_by(Path::Fused, &cce, h, w, &case.targets, None));
        let want = outer(&|h, w| {
            crate::training::cross_entropy_loss(
                &full_logits(&config, h, w, None),
                &case.targets,
                -100,
            )
        });
        let problems = compare("second derivative", &got, &want, 1e-4);
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    #[test]
    fn per_token_logps_matches_full_logits_values_and_gradients() {
        let case = ragged_case(Dtype::Float32);
        let config = CutCrossEntropyConfig::new()
            .with_vocab_chunk_size(64)
            .with_logit_scale(0.8);
        let cce = CutCrossEntropy::new(config.clone());

        let (got_logps, got_valid) = cce
            .per_token_logps(&case.hidden, &case.weight, &case.targets, Some(&case.bias))
            .unwrap();
        let (want_nll, want_valid) = dense_loss(&config).per_token(
            &full_logits(&config, &case.hidden, &case.weight, Some(&case.bias)),
            &case.targets,
        );
        let want_logps = want_nll.negative();
        assert!(
            max_abs(&got_logps.subtract(&want_logps)) < 1e-4,
            "per_token_logps value mismatch"
        );
        assert!(
            max_abs(&got_valid.subtract(&want_valid)) == 0.0,
            "per_token_logps valid mask mismatch"
        );

        let weights = random::normal(&[case.targets.dim(0)], Dtype::Float32);
        let got = with_grads(
            |h, w, b| {
                let (lp, _) = cce.per_token_logps(h, w, &case.targets, b).unwrap();
                lp.multiply(&weights).sum_all()
            },
            &case.hidden,
            &case.weight,
            Some(&case.bias),
        );
        let want = with_grads(
            |h, w, b| {
                let (nll, _) =
                    dense_loss(&config).per_token(&full_logits(&config, h, w, b), &case.targets);
                nll.negative().multiply(&weights).sum_all()
            },
            &case.hidden,
            &case.weight,
            Some(&case.bias),
        );
        let problems = compare("per_token_logps", &got, &want, 2e-4);
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    #[test]
    fn chunked_lse_and_gathered_logits_matches_full_logits_and_gradients() {
        let case = ragged_case(Dtype::Float32);
        let vocab = case.weight.dim(0);
        let n = case.hidden.dim(0);
        let k = 5;
        let idx_vals: Vec<i32> = (0..(n * k)).map(|i| (i * 17 + 3) % vocab).collect();
        let indices = Array::from_slice(&idx_vals, &[n, k]);
        let weights = random::normal(&[n, k], Dtype::Float32);
        let temperature = 2.0_f32;
        let config = CutCrossEntropyConfig::new()
            .with_vocab_chunk_size(32)
            .with_logit_scale(0.8)
            .with_softcap(30.0);
        let cce = CutCrossEntropy::new(config.clone());

        let (got_lse, got_gathered) = cce
            .chunked_lse_and_gathered_logits(
                &case.hidden,
                &case.weight,
                Some(&case.bias),
                &indices,
                temperature,
            )
            .unwrap();
        let ref_z = full_logits(&config, &case.hidden, &case.weight, Some(&case.bias))
            .multiply(&Array::from_f32(1.0 / temperature));
        let want_lse = ref_z.logsumexp(-1, false);
        let want_gathered = ref_z.take_along_axis(&indices, -1);
        assert!(
            max_abs(&got_lse.subtract(&want_lse)) < 1e-4,
            "lse value mismatch"
        );
        assert!(
            max_abs(&got_gathered.subtract(&want_gathered)) < 1e-4,
            "gathered logits value mismatch"
        );

        let got = with_grads(
            |h, w, b| {
                let (lse, gathered) = cce
                    .chunked_lse_and_gathered_logits(h, w, b, &indices, temperature)
                    .unwrap();
                let log_q = gathered.subtract(&lse.expand_dims(-1));
                log_q.multiply(&weights).sum_all()
            },
            &case.hidden,
            &case.weight,
            Some(&case.bias),
        );
        let want = with_grads(
            |h, w, b| {
                let z = full_logits(&config, h, w, b).multiply(&Array::from_f32(1.0 / temperature));
                let lse = z.logsumexp(-1, true);
                let gathered = z.take_along_axis(&indices, -1);
                gathered.subtract(&lse).multiply(&weights).sum_all()
            },
            &case.hidden,
            &case.weight,
            Some(&case.bias),
        );
        let problems = compare("chunked_lse_and_gathered_logits", &got, &want, 2e-4);
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }
}
