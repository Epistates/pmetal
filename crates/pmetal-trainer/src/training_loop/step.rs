//! One micro-batch's loss and gradients, and the accumulation of several into
//! one optimizer step.
//!
//! Every micro-batch returns the *sum* of its tokens' losses, the number of
//! tokens that count, and the gradient of the sum. Accumulation adds those up
//! and divides by the total count once, so an optimizer step's gradient is
//! the gradient of the mean over all the tokens of the step, however unevenly
//! its micro-batches hold them. (The mean of per-micro-batch means, which
//! scaling each micro-batch by `1/n` computes, weights a token of a short
//! batch more than one of a long batch.) The division folds into the one
//! multiplication that also clips.

use pmetal_data::PackedTrainingBatch;
use pmetal_lora::TrainableModel;
use pmetal_models::dispatcher::CceLoss;
use pmetal_runtime::compat::{Array, Dtype, Exception, FlattenedModuleParam, nn, transforms};
use pmetal_runtime::nn::with_training_mode;
use pmetal_runtime::training::CrossEntropy;

use super::compile::CompiledStepOps;
use super::source::BatchView;
use crate::Result;

/// The label that marks a token as not part of the loss.
pub(crate) const IGNORE_INDEX: i32 = -100;

/// How a micro-batch's loss is computed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LossSpec {
    /// Smooth the target distribution toward uniform by this share.
    pub(crate) label_smoothing: f32,
    /// Weight of the `lse²` auxiliary loss.
    pub(crate) z_loss: f32,
    /// NEFTune embedding noise, for the forward being differentiated.
    pub(crate) neftune_alpha: Option<f32>,
    /// Whether the loss comes from the LM head's cut cross-entropy, which
    /// never forms the logits, rather than from the logits.
    pub(crate) cut_cross_entropy: bool,
}

impl LossSpec {
    fn cross_entropy(&self) -> CrossEntropy {
        CrossEntropy::new()
            .with_ignore_index(IGNORE_INDEX)
            .with_label_smoothing(self.label_smoothing)
            .with_z_loss(self.z_loss)
    }

    fn cce_loss(&self) -> CceLoss {
        CceLoss::new(IGNORE_INDEX)
            .with_label_smoothing(self.label_smoothing)
            .with_z_loss(self.z_loss)
    }
}

/// What one micro-batch produced: all lazy.
pub(crate) struct MicroOutput {
    /// The sum of the counted tokens' losses.
    pub(crate) loss_sum: Array,
    /// How many tokens count (f32).
    pub(crate) count: Array,
    /// The gradients of `loss_sum`.
    pub(crate) grads: FlattenedModuleParam,
}

/// The number of labels at positions `1..` that are not ignored: the tokens a
/// causal language-model loss scores. An f32 scalar, outside any gradient.
pub(crate) fn counted_tokens(labels: &Array) -> Array {
    if labels.dim(1) < 2 {
        return Array::from_f32(0.0).stop_gradient();
    }
    labels
        .index((.., 1..))
        .ne(&Array::from_int(IGNORE_INDEX))
        .as_type::<f32>()
        .sum(None)
        .stop_gradient()
}

/// The loss of the next token at every position, from the head's cut
/// cross-entropy: a mean over the counted tokens.
///
/// The head is read here, inside the function being differentiated, not
/// before it: an adapter on the LM head is in place as a traced parameter only
/// there, and a head read outside is a constant, which trained that adapter on
/// nothing. `hidden` is `[batch, seq, hidden]` and `labels` `[batch, seq]`,
/// unshifted. A model with no hidden-state forward or no usable head is an
/// error, not a quiet switch to the logits: the caller decided on cut
/// cross-entropy by asking the model, so either is a model that answered
/// wrongly.
pub(crate) fn compute_cce_loss<M: TrainableModel>(
    model: &M,
    hidden: Option<std::result::Result<Array, pmetal_lora::LoraError>>,
    labels: &Array,
    loss: CceLoss,
) -> std::result::Result<Array, Exception> {
    let hidden_states = hidden
        .ok_or_else(|| {
            Exception::custom("cut cross-entropy: the model has no hidden-state forward")
        })?
        .map_err(|e| Exception::custom(e.to_string()))?;
    let head = model
        .lm_head()
        .ok_or_else(|| Exception::custom("cut cross-entropy: the model has no LM head to use"))?;
    let seq_len = hidden_states.dim(1);
    if seq_len < 2 {
        return Ok(Array::from_f32(0.0));
    }
    let shift_hidden = hidden_states.index((.., ..seq_len - 1, ..));
    let shift_labels = labels.index((.., 1..)).reshape(&[-1]);
    head.cut_cross_entropy(&shift_hidden, &shift_labels, loss)
}

/// The shapes a micro-batch's tensors take at the model.
struct Inputs<'a> {
    input_ids: Array,
    labels: Array,
    forward: ForwardKind<'a>,
}

enum ForwardKind<'a> {
    Text,
    Images(&'a Array),
    Packed {
        mask: Option<Array>,
        positions: &'a Array,
        cu_seqlens: Option<&'a [i32]>,
    },
}

fn inputs(
    batch: BatchView<'_>,
    use_varlen_packed: bool,
) -> std::result::Result<Inputs<'_>, Exception> {
    Ok(match batch {
        BatchView::Padded(b) => Inputs {
            input_ids: b.input_ids.clone(),
            labels: b.labels.clone(),
            forward: match &b.pixel_values {
                Some(pixels) => ForwardKind::Images(pixels),
                None => ForwardKind::Text,
            },
        },
        BatchView::Packed(p) => packed_inputs(p, use_varlen_packed)?,
    })
}

fn packed_inputs(
    p: &PackedTrainingBatch,
    use_varlen_packed: bool,
) -> std::result::Result<Inputs<'_>, Exception> {
    let total = i32::try_from(p.total_tokens).map_err(|_| {
        Exception::custom(format!(
            "packed batch total_tokens {} exceeds i32::MAX",
            p.total_tokens
        ))
    })?;
    // Validate compact `cu_seqlens` segment boundaries fail-closed before
    // dispatching either varlen packed SDPA or a device-side block-diagonal
    // mask (never materializing an O(T²) host mask).
    pmetal_runtime::varlen_sdpa_kernel::validate_cu_seqlens(&p.cu_seqlens_raw, total)?;
    let segments = p.segment_ranges();
    // Only a batch that combines sequences needs cross-sequence isolation; a
    // single sequence takes the model's causal path. When the model honors
    // thread-local `cu_seqlens` via `with_packed_cu_seqlens`, omit the dense
    // O(T²) mask entirely and isolate segments per-chunk in `fused_sdpa`.
    let (mask, cu_seqlens) = if use_varlen_packed && segments.num_sequences > 1 {
        (None, Some(p.cu_seqlens_raw.as_slice()))
    } else if segments.num_sequences > 1 {
        (
            Some(
                segments
                    .build_device_attention_mask()?
                    .reshape(&[1, 1, total, total]),
            ),
            None,
        )
    } else {
        (None, None)
    };
    Ok(Inputs {
        input_ids: p.input_ids.reshape(&[1, total]),
        labels: p.labels.reshape(&[1, total]),
        forward: ForwardKind::Packed {
            mask,
            positions: &p.position_ids,
            cu_seqlens,
        },
    })
}

/// The loss and gradients of one micro-batch, in training mode, with NEFTune
/// noise when the spec asks for it.
///
/// When `model.supports_varlen_packed_sdpa()` and the batch packs multiple
/// sequences, wraps `pmetal_runtime::nn::with_packed_cu_seqlens` **outside**
/// `loss_and_grad_fn` so gradient-checkpointing recomputation during backward
/// still enforces strict cross-sequence isolation.
pub(crate) fn loss_and_grads<M: TrainableModel>(
    model: &mut M,
    batch: BatchView<'_>,
    spec: &LossSpec,
) -> Result<MicroOutput> {
    let use_varlen_packed = model.supports_varlen_packed_sdpa();
    let Inputs {
        input_ids,
        labels,
        forward,
    } = inputs(batch, use_varlen_packed)?;
    if input_ids.dim(1) < 2 {
        return Ok(MicroOutput {
            loss_sum: Array::from_f32(0.0),
            count: Array::from_f32(0.0),
            grads: FlattenedModuleParam::new(),
        });
    }
    let count = counted_tokens(&labels);
    let ce = spec.cross_entropy();
    let cce = spec.cce_loss();
    let use_cce = spec.cut_cross_entropy;
    let packed_cu_seqlens: Option<&[i32]> = match &forward {
        ForwardKind::Packed { cu_seqlens, .. } => *cu_seqlens,
        _ => None,
    };

    let loss_count = count.clone();
    let loss_fn = |model: &mut M,
                   (input_ids, labels): (&Array, &Array)|
     -> std::result::Result<Array, Exception> {
        let to_exception = |e: pmetal_lora::LoraError| Exception::custom(e.to_string());
        if use_cce {
            if let ForwardKind::Images(pixels) = &forward {
                // Image batches must condition on `pixel_values`; route them
                // through the vision forward + CE instead of text-only
                // `forward_hidden`.
                let logits = model
                    .forward_with_images(input_ids, None, Some(pixels))
                    .map_err(to_exception)?;
                let seq_len = logits.dim(1);
                if seq_len < 2 {
                    return Ok(Array::from_f32(0.0));
                }
                let shift_logits = logits.index((.., ..seq_len - 1, ..));
                let shift_labels = labels.index((.., 1..));
                return Ok(ce.sum_and_count(&shift_logits, &shift_labels).0);
            }
            let hidden = match &forward {
                ForwardKind::Text => model.forward_hidden(input_ids, None),
                ForwardKind::Packed {
                    mask, positions, ..
                } => model.forward_hidden_with_positions(input_ids, mask.as_ref(), positions),
                ForwardKind::Images(_) => unreachable!("handled above"),
            };
            // The head's loss is a mean; times the count it is the sum. When
            // every label in the micro-batch is ignored, `loss_count` is 0 so
            // both the loss sum and its gradients are cleanly zero without
            // needing a synchronous pre-forward `count.eval()` stall.
            return Ok(compute_cce_loss(model, hidden, labels, cce)?.multiply(&loss_count));
        }
        let logits = match &forward {
            ForwardKind::Text => model.forward(input_ids, None),
            ForwardKind::Images(pixels) => model.forward_with_images(input_ids, None, Some(pixels)),
            ForwardKind::Packed {
                mask, positions, ..
            } => model.forward_with_positions(input_ids, mask.as_ref(), positions),
        }
        .map_err(to_exception)?;
        let seq_len = logits.dim(1);
        if seq_len < 2 {
            return Ok(Array::from_f32(0.0));
        }
        let shift_logits = logits.index((.., ..seq_len - 1, ..));
        let shift_labels = labels.index((.., 1..));
        Ok(ce.sum_and_count(&shift_logits, &shift_labels).0)
    };

    let noised = spec
        .neftune_alpha
        .is_some_and(|alpha| model.set_neftune_alpha(Some(alpha)));
    let mut loss_and_grad_fn = nn::value_and_grad(loss_fn);
    // CRITICAL: wrap `with_packed_cu_seqlens` OUTSIDE `loss_and_grad_fn` so
    // gradient-checkpointing recomputation during backward still enforces
    // strict packed sequence isolation.
    let result = with_training_mode(|| match packed_cu_seqlens {
        Some(cu) => pmetal_runtime::nn::with_packed_cu_seqlens(cu, || {
            loss_and_grad_fn(model, (&input_ids, &labels))
        }),
        None => loss_and_grad_fn(model, (&input_ids, &labels)),
    });
    if noised {
        model.set_neftune_alpha(None);
    }
    let (loss_sum, grads) = result?;
    Ok(MicroOutput {
        loss_sum,
        count,
        grads,
    })
}

/// What an optimizer step takes from its micro-batches.
pub(crate) struct Finished {
    /// The gradients of the step's mean loss, clipped.
    pub(crate) grads: FlattenedModuleParam,
    /// The step's mean loss over its counted tokens.
    pub(crate) loss: Array,
    /// The global norm of the unclipped gradients, when clipping is on.
    pub(crate) grad_norm: Option<Array>,
}

/// Micro-batch gradients on their way to one optimizer step.
#[derive(Default)]
pub(crate) struct GradAccumulator {
    grads: Option<FlattenedModuleParam>,
    loss_sum: Option<Array>,
    count: Option<Array>,
    micro_batches: usize,
}

impl GradAccumulator {
    /// Micro-batches held.
    pub(crate) fn micro_batches(&self) -> usize {
        self.micro_batches
    }

    /// Fold in a micro-batch. The sums are f32 whatever the gradients' dtype.
    pub(crate) fn add(&mut self, out: MicroOutput) {
        self.add_with_compiled(out, None);
    }

    /// Fold in a micro-batch, using Level 1 `CompiledStepOps::accum_add` when
    /// available (with clean eager fallback on any error).
    pub(crate) fn add_with_compiled(
        &mut self,
        out: MicroOutput,
        mut compiled: Option<&mut CompiledStepOps>,
    ) {
        let f32_ = Dtype::Float32.as_i32();
        match (&mut self.grads, &mut self.loss_sum, &mut self.count) {
            (Some(grads), Some(loss_sum), Some(count)) => {
                for (key, grad) in out.grads {
                    match grads.get_mut(&key) {
                        Some(held) => {
                            *held = match compiled.as_deref_mut() {
                                Some(ops) => ops
                                    .accum_add(held, &grad)
                                    .unwrap_or_else(|_| held.add(&grad.as_dtype(f32_))),
                                None => held.add(&grad),
                            };
                        }
                        None => {
                            grads.insert(key, grad.as_dtype(f32_));
                        }
                    }
                }
                *loss_sum = loss_sum.add(&out.loss_sum);
                *count = count.add(&out.count);
            }
            _ => {
                self.grads = Some(
                    out.grads
                        .into_iter()
                        .map(|(k, g)| (k, g.as_dtype(f32_)))
                        .collect(),
                );
                self.loss_sum = Some(out.loss_sum);
                self.count = Some(out.count);
            }
        }
        self.micro_batches += 1;
    }

    /// Evaluate what is held, which frees the micro-batches' graphs: without
    /// it each one's forward and backward stays alive until the step.
    pub(crate) fn eval_held(&self, extra: &[&Array]) -> Result<()> {
        let mut arrays: Vec<&Array> = extra.to_vec();
        if let Some(grads) = &self.grads {
            arrays.extend(grads.values());
        }
        arrays.extend(self.loss_sum.iter().chain(self.count.iter()));
        transforms::eval(arrays)?;
        Ok(())
    }

    /// Take the raw accumulated `(grads, loss_sum, count)` and reset.
    pub(crate) fn take_raw(&mut self) -> Option<(FlattenedModuleParam, Array, Array)> {
        let grads = self.grads.take()?;
        let loss_sum = self.loss_sum.take()?;
        let count = self.count.take()?;
        self.micro_batches = 0;
        Some((grads, loss_sum, count))
    }

    /// End the step: divide by the token count and clip to `max_norm` (off
    /// at 0 or below) in one multiplication per gradient, and reset.
    pub(crate) fn finish(&mut self, max_norm: f32) -> Option<Finished> {
        self.finish_with_compiled(max_norm, None)
    }

    /// End the step, using Level 1 `CompiledStepOps` (`sq_norm_step`,
    /// `clip_scalars`, `scale_grad`) when available with eager fallback.
    pub(crate) fn finish_with_compiled(
        &mut self,
        max_norm: f32,
        mut compiled: Option<&mut CompiledStepOps>,
    ) -> Option<Finished> {
        let mut grads = self.grads.take()?;
        let loss_sum = self.loss_sum.take()?;
        let count = self.count.take()?;
        self.micro_batches = 0;

        let (inv, scale, grad_norm) = if max_norm > 0.0 {
            let f32_ = Dtype::Float32.as_i32();
            let norm_sq = if let Some(ops) = compiled.as_deref_mut() {
                let mut acc = Array::from_f32(0.0);
                for grad in grads.values() {
                    acc = ops
                        .sq_norm_step(&acc, grad)
                        .unwrap_or_else(|_| acc.add(&grad.as_dtype(f32_).square().sum_all()));
                }
                acc
            } else {
                let mut acc = Array::from_f32(0.0);
                for grad in grads.values() {
                    acc = acc.add(&grad.as_dtype(f32_).square().sum_all());
                }
                acc
            };
            let max_norm_arr = Array::from_f32(max_norm);
            match compiled
                .as_deref_mut()
                .and_then(|ops| ops.clip_scalars(&count, &norm_sq, &max_norm_arr).ok())
            {
                Some((inv, scale, norm)) => (inv, scale, Some(norm)),
                None => {
                    let has_tokens = count.gt(&Array::from_f32(0.0));
                    let safe_count = count.maximum(&Array::from_f32(1.0));
                    let inv = pmetal_runtime::compat::ops::where_fn(
                        &has_tokens,
                        &Array::from_f32(1.0).divide(&safe_count),
                        &Array::from_f32(0.0),
                    );
                    let norm_sum = norm_sq.sqrt();
                    let safe_norm = norm_sum.maximum(&Array::from_f32(1e-12));
                    let clip = max_norm_arr.divide(&safe_norm);
                    (
                        inv.clone(),
                        inv.minimum(&clip),
                        Some(norm_sum.multiply(&inv)),
                    )
                }
            }
        } else {
            let has_tokens = count.gt(&Array::from_f32(0.0));
            let safe_count = count.maximum(&Array::from_f32(1.0));
            let inv = pmetal_runtime::compat::ops::where_fn(
                &has_tokens,
                &Array::from_f32(1.0).divide(&safe_count),
                &Array::from_f32(0.0),
            );
            (inv.clone(), inv, None)
        };
        for grad in grads.values_mut() {
            *grad = match compiled.as_deref_mut() {
                Some(ops) => ops
                    .scale_grad(grad, &scale)
                    .unwrap_or_else(|_| grad.multiply(&scale)),
                None => grad.multiply(&scale),
            };
        }
        Some(Finished {
            grads,
            loss: loss_sum.multiply(&inv),
            grad_norm,
        })
    }

    /// Clip an already-averaged gradient map (e.g. after distributed all-reduce)
    /// to `max_norm` and return its pre-clip global norm.
    #[cfg(feature = "distributed")]
    pub(crate) fn clip_averaged_grads(
        grads: &mut FlattenedModuleParam,
        max_norm: f32,
    ) -> Option<Array> {
        Self::clip_averaged_grads_with_compiled(grads, max_norm, None)
    }

    /// Clip an already-averaged gradient map using Level 1 `CompiledStepOps`
    /// when available, with clean eager fallback.
    #[cfg(any(feature = "distributed", test))]
    pub(crate) fn clip_averaged_grads_with_compiled(
        grads: &mut FlattenedModuleParam,
        max_norm: f32,
        mut compiled: Option<&mut CompiledStepOps>,
    ) -> Option<Array> {
        if max_norm <= 0.0 {
            return None;
        }
        let (clip, norm) = if let Some(ops) = compiled.as_deref_mut() {
            let f32_ = Dtype::Float32.as_i32();
            let mut norm_sq = Array::from_f32(0.0);
            for grad in grads.values() {
                norm_sq = ops
                    .sq_norm_step(&norm_sq, grad)
                    .unwrap_or_else(|_| norm_sq.add(&grad.as_dtype(f32_).square().sum_all()));
            }
            let one = Array::from_f32(1.0);
            let max_norm_arr = Array::from_f32(max_norm);
            match ops.clip_scalars(&one, &norm_sq, &max_norm_arr) {
                Ok((_, scale, norm)) => (scale, norm),
                Err(_) => {
                    let norm = norm_sq.sqrt();
                    let safe_norm = norm.maximum(&Array::from_f32(1e-12));
                    let clip = max_norm_arr.divide(&safe_norm).minimum(&one);
                    (clip, norm)
                }
            }
        } else {
            let norm = pmetal_runtime::training::global_grad_norm_of(grads);
            let clip = Array::from_f32(max_norm)
                .divide(&norm)
                .minimum(&Array::from_f32(1.0));
            (clip, norm)
        };
        for grad in grads.values_mut() {
            *grad = match compiled.as_deref_mut() {
                Some(ops) => ops
                    .scale_grad(grad, &clip)
                    .unwrap_or_else(|_| grad.multiply(&clip)),
                None => grad.multiply(&clip),
            };
        }
        Some(norm)
    }
}

/// Dispatch trainable variable-length packed attention directly through
/// [`pmetal_runtime::varlen_sdpa_kernel::varlen_sdpa_trainable`], avoiding
/// dense `O(T²)` attention masks for multi-sequence packed batches.
///
/// For whole-model training steps whose attention layers honor thread-local
/// `cu_seqlens` (i.e. [`TrainableModel::supports_varlen_packed_sdpa`] returns
/// `true`), the training loop instead wraps forward+backward in
/// [`pmetal_runtime::nn::with_packed_cu_seqlens`] outside `value_and_grad` so
/// gradient-checkpointing recomputation stays isolated per packed sequence.
pub fn varlen_sdpa_packed_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    packed: &PackedTrainingBatch,
    scale: f32,
    window_size: Option<usize>,
) -> std::result::Result<Array, Exception> {
    pmetal_runtime::varlen_sdpa_kernel::varlen_sdpa_trainable(
        q,
        k,
        v,
        &packed.cu_seqlens_raw,
        scale,
        window_size,
    )
}
