//! Cut cross-entropy loss options and untied/tied LM head wrapper.

use pmetal_runtime::compat::{Array, Exception};

/// An LM head in the form cut cross-entropy computes a loss from: the logits
/// of hidden states `h` are `softcap(logit_scale · (h·Wᵀ + b))`, never
/// materialised. See [`DynamicModel::lm_head`](crate::dispatcher::DynamicModel::lm_head).
#[derive(Debug, Clone)]
pub struct LmHead {
    /// `[vocab, hidden]`, dense, with any adapter on the head folded in.
    pub weight: Array,
    /// `[vocab]`, when the head has a bias.
    pub bias: Option<Array>,
    /// Multiplies the logits: Cohere's `logit_scale`, Granite's
    /// `1 / logits_scaling`, 1 elsewhere.
    pub logit_scale: f32,
    /// `cap · tanh(logits / cap)` after the scale, for Gemma 2 and Gemma 4.
    pub softcap: Option<f32>,
}

/// What a cut cross-entropy loss computes besides the plain mean negative
/// log-likelihood.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CceLoss {
    /// Targets equal to this are not scored.
    pub ignore_index: i32,
    /// Smooth the target distribution toward uniform by this share, in
    /// `[0, 1)`: `(1 - eps)(lse - z_y) + eps(lse - mean z)`, as PyTorch's
    /// `label_smoothing` defines it.
    pub label_smoothing: f32,
    /// Add `weight * lse^2` to each token's loss (the z-loss that keeps the
    /// softmax normaliser near 1), finite and non-negative.
    pub z_loss: f32,
}

impl CceLoss {
    /// The plain loss, skipping `ignore_index`.
    pub const fn new(ignore_index: i32) -> Self {
        Self {
            ignore_index,
            label_smoothing: 0.0,
            z_loss: 0.0,
        }
    }

    /// With label smoothing `epsilon`.
    #[must_use]
    pub const fn with_label_smoothing(mut self, epsilon: f32) -> Self {
        self.label_smoothing = epsilon;
        self
    }

    /// With z-loss `weight`.
    #[must_use]
    pub const fn with_z_loss(mut self, weight: f32) -> Self {
        self.z_loss = weight;
        self
    }
}

impl LmHead {
    /// Mean cross-entropy of `targets` (`[n]`, `loss.ignore_index` skipped)
    /// under the logits of `hidden` (`[n, hidden]`, or any leading shape that
    /// flattens to it), computed a vocabulary chunk at a time, with label
    /// smoothing and z-loss as `loss` asks.
    ///
    /// # Errors
    /// A label smoothing outside `[0, 1)` or a z-loss weight that is negative
    /// or not finite, or the loss kernel failing.
    pub fn cut_cross_entropy(
        &self,
        hidden: &Array,
        targets: &Array,
        loss: CceLoss,
    ) -> Result<Array, Exception> {
        use pmetal_runtime::nn::loss::{CutCrossEntropy, CutCrossEntropyConfig};

        // The runtime's builders assert; a bad value from a config file is an
        // error to report, not a panic.
        if !(0.0..1.0).contains(&loss.label_smoothing) {
            return Err(Exception::custom(format!(
                "label smoothing must be in [0, 1), got {}",
                loss.label_smoothing
            )));
        }
        if !loss.z_loss.is_finite() || loss.z_loss < 0.0 {
            return Err(Exception::custom(format!(
                "z-loss weight must be finite and non-negative, got {}",
                loss.z_loss
            )));
        }

        let width = hidden.dim(-1);
        let flat = hidden.reshape(&[-1, width]);
        let mut config = CutCrossEntropyConfig::new()
            .with_ignore_index(loss.ignore_index)
            .with_logit_scale(self.logit_scale)
            .with_label_smoothing(loss.label_smoothing)
            .with_z_loss(loss.z_loss);
        if let Some(cap) = self.softcap {
            config = config.with_softcap(cap);
        }
        CutCrossEntropy::new(config).forward(&flat, &self.weight, targets, self.bias.as_ref())
    }

    /// Next-token-shifted per-token log-probabilities (`[B, S - 1]` f32) and
    /// valid mask (`[B, S - 1]` f32) computed chunkwise via CutCrossEntropy
    /// without materializing `[B, S - 1, vocab]` logits.
    ///
    /// Returns `Ok(None)` when `temperature` cannot be folded into pre-softcap
    /// logit scaling (i.e. `softcap.is_some()` with `temperature != 1.0`) or
    /// when `S <= 1`, signaling callers to fall back to the full-logits path.
    pub fn shifted_per_token_logps(
        &self,
        hidden: &Array,
        labels: &Array,
        temperature: Option<f32>,
    ) -> Result<Option<(Array, Array)>, Exception> {
        use pmetal_runtime::nn::loss::{CutCrossEntropy, CutCrossEntropyConfig};

        if hidden.ndim() != 3 || labels.ndim() != 2 {
            return Err(Exception::custom(format!(
                "shifted_per_token_logps expects hidden [B, S, H] and labels [B, S], got {:?} and {:?}",
                hidden.shape(),
                labels.shape()
            )));
        }
        let batch = hidden.dim(0);
        let seq_len = hidden.dim(1);
        let width = hidden.dim(2);
        if seq_len <= 1 || labels.dim(0) != batch || labels.dim(1) != seq_len {
            return Ok(None);
        }

        let effective_scale = match temperature {
            Some(t) if (t - 1.0).abs() > 1e-8 && t > 0.0 => {
                if self.softcap.is_some() {
                    return Ok(None);
                }
                self.logit_scale / t
            }
            _ => self.logit_scale,
        };

        let pred_hidden = hidden
            .slice(&[0, 0, 0], &[batch, seq_len - 1, width])
            .reshape(&[-1, width]);
        let target_labels = labels.slice(&[0, 1], &[batch, seq_len]).reshape(&[-1]);

        let mut config = CutCrossEntropyConfig::new()
            .with_ignore_index(-100)
            .with_logit_scale(effective_scale);
        if let Some(cap) = self.softcap {
            config = config.with_softcap(cap);
        }

        let (logps, valid) = CutCrossEntropy::new(config).per_token_logps(
            &pred_hidden,
            &self.weight,
            &target_labels,
            self.bias.as_ref(),
        )?;
        Ok(Some((
            logps.reshape(&[batch, seq_len - 1]),
            valid.reshape(&[batch, seq_len - 1]),
        )))
    }

    /// Next-token-shifted student log-probabilities (`[B, S - 1, K]` f32)
    /// gathered at `indices` (`[B, S, K]` or `[B, S - 1, K]`), computed a
    /// vocabulary chunk at a time via
    /// [`pmetal_runtime::nn::loss::CutCrossEntropy::chunked_lse_and_gathered_logits`] without
    /// materializing `[B, S - 1, vocab]` logits.
    ///
    /// Returns `Ok(None)` when `S <= 1`.
    pub fn shifted_sparse_logps(
        &self,
        hidden: &Array,
        indices: &Array,
        temperature: f32,
    ) -> Result<Option<Array>, Exception> {
        use pmetal_runtime::nn::loss::{CutCrossEntropy, CutCrossEntropyConfig};

        if hidden.ndim() != 3 || indices.ndim() != 3 {
            return Err(Exception::custom(format!(
                "shifted_sparse_logps expects hidden [B, S, H] and indices [B, S|S-1, K], got {:?} and {:?}",
                hidden.shape(),
                indices.shape()
            )));
        }
        let batch = hidden.dim(0);
        let seq_len = hidden.dim(1);
        let width = hidden.dim(2);
        let k = indices.dim(2);
        if seq_len <= 1 || indices.dim(0) != batch {
            return Ok(None);
        }
        let idx_seq = indices.dim(1);
        let pred_indices = if idx_seq == seq_len {
            indices.slice(&[0, 0, 0], &[batch, seq_len - 1, k])
        } else if idx_seq == seq_len - 1 {
            indices.clone()
        } else {
            return Err(Exception::custom(format!(
                "shifted_sparse_logps: indices seq dim {idx_seq} incompatible with hidden seq dim {seq_len}"
            )));
        };

        let pred_hidden = hidden
            .slice(&[0, 0, 0], &[batch, seq_len - 1, width])
            .reshape(&[-1, width]);
        let flat_indices = pred_indices.reshape(&[-1, k]);

        let mut config = CutCrossEntropyConfig::new().with_logit_scale(self.logit_scale);
        if let Some(cap) = self.softcap {
            config = config.with_softcap(cap);
        }
        let (lse, gathered) = CutCrossEntropy::new(config).chunked_lse_and_gathered_logits(
            &pred_hidden,
            &self.weight,
            self.bias.as_ref(),
            &flat_indices,
            temperature,
        )?;
        let logps = gathered
            .subtract(&lse.expand_dims(-1))
            .reshape(&[batch, seq_len - 1, k]);
        Ok(Some(logps))
    }
}
