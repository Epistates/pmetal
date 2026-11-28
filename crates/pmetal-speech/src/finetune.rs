//! The fine-tuning loop the speech models share: AdamW over a model's
//! parameters in float32, each step's gradients summed one example at a
//! time, so a step holds one example's activations however large the batch.
//!
//! An objective scales each example's loss by its batch (a cross-entropy
//! summed over its tokens, divided by the batch's token count, say), so that
//! the batch's loss, and its gradient, is the sum over its examples.
//!
//! A fine-tune on a little data forgets what the model knew: a recognizer
//! fine-tuned on 120 sentences with new names learned the names and tripled
//! its word error rate on general speech. Three things hold that back, each a
//! [`FinetuneOptions`] setting: replay, a share of every batch drawn from
//! examples of what the model is to keep knowing; a held-out set, evaluated as
//! training goes, which can stop it early and keep the best weights; and
//! low-rank adapters, trained in place of the weights and folded into them at
//! the end.

use crate::error::{Result, SpeechError};
use pmetal_core::EvalMetrics;
use pmetal_core::{LearningRateScheduler, LrSchedulerType, StepMetrics, TrainingCallback};
use pmetal_runtime::compat::{
    Array, Dtype, Exception, FlattenedModuleParam, ModuleParamMut, ModuleParamRef,
    ModuleParameters, ModuleParametersExt, NestedValue, VisitLinears, nn,
    optimizers::{AdamWBuilder, Optimizer},
};
use pmetal_runtime::nn::with_training_mode;
use std::path::Path;
use std::time::Instant;

/// The most freed GPU memory a fine-tune, and the preparation of its
/// recordings, keeps for reuse. Recordings differ in length, so few freed
/// buffers fit the next one's shapes, and MLX's unbounded cache grew toward
/// everything the GPU may hold: 110 GB over 150 steps of the 0.6B speech
/// model.
const CACHE_LIMIT: usize = 1 << 30;

/// [`CACHE_LIMIT`] (or the caller's, if smaller) while it lives; the
/// caller's after.
pub(crate) struct CacheLimit(usize);

impl CacheLimit {
    pub(crate) fn set() -> Self {
        let previous = pmetal_runtime::memory::set_buffer_cache_limit(CACHE_LIMIT);
        if previous < CACHE_LIMIT {
            pmetal_runtime::memory::set_buffer_cache_limit(previous);
        }
        Self(previous)
    }
}

impl Drop for CacheLimit {
    fn drop(&mut self) {
        pmetal_runtime::memory::set_buffer_cache_limit(self.0);
    }
}

/// How a fine-tune runs.
#[derive(Debug, Clone, PartialEq)]
pub struct FinetuneOptions {
    /// Passes over the examples.
    pub epochs: usize,
    /// Examples a step.
    pub batch_size: usize,
    /// The peak learning rate.
    pub learning_rate: f32,
    /// Steps the learning rate rises over at the start.
    pub warmup_steps: usize,
    /// How the learning rate moves after the warmup.
    pub schedule: LrSchedulerType,
    /// AdamW's weight decay.
    pub weight_decay: f32,
    /// The longest gradient norm a step takes; 0 for no clipping.
    pub max_grad_norm: f32,
    /// The order the examples come in, each epoch.
    pub seed: u64,
    /// The share of each batch drawn from the replay examples, which the
    /// model is to keep knowing (general speech, for a recognizer learning new
    /// words); 0 for none. At least one example of every batch is the
    /// fine-tune's own.
    pub replay_share: f32,
    /// Evaluate on the held-out examples every this many steps; 0 for once an
    /// epoch. The first evaluation comes before training.
    pub eval_every: usize,
    /// Stop once this many evaluations in a row find no lower held-out loss,
    /// and keep the weights of the best; 0 runs every step.
    pub patience: usize,
    /// Train low-rank adapters of this rank in the model's decoder layers in
    /// place of every weight, folded into the weights at the end; 0 for a
    /// full fine-tune.
    pub lora_rank: usize,
}

/// What a fine-tune did.
#[derive(Debug, Clone, PartialEq)]
pub struct FinetuneReport {
    /// Each step's loss.
    pub losses: Vec<f32>,
    /// Whether a callback, or the held-out loss, stopped it before the last
    /// step.
    pub stopped: bool,
    /// The held-out loss at each evaluation, by step (0 is before training).
    pub evaluations: Vec<(usize, f32)>,
    /// The step whose weights were kept, when the held-out loss chose them
    /// (with a `patience`).
    pub kept_step: Option<usize>,
}

/// What a fine-tune trains on.
pub(crate) struct Examples<'a, E> {
    /// What the model is to learn.
    pub(crate) train: &'a [E],
    /// What it is to keep knowing, drawn into every batch at
    /// [`FinetuneOptions::replay_share`].
    pub(crate) replay: &'a [E],
    /// Evaluated as training goes, never trained on.
    pub(crate) held_out: &'a [E],
}

/// A model as the optimizer sees it: every weight, or (with low-rank
/// adapters attached) the adapters alone, the rest frozen. When
/// `detach_on_drop` is set (the default while LoRA training is in progress),
/// dropping on an error path detaches the adapters so they never leak in place.
struct Trainable<'m, M: VisitLinears> {
    model: &'m mut M,
    adapters_only: bool,
    detach_on_drop: bool,
}

impl<M: VisitLinears> Drop for Trainable<'_, M> {
    fn drop(&mut self) {
        if self.detach_on_drop {
            detach_adapters(self.model);
        }
    }
}

impl<M: ModuleParameters + VisitLinears> ModuleParameters for Trainable<'_, M> {
    fn num_parameters(&self) -> usize {
        self.model.num_parameters()
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        self.model.parameters()
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        self.model.parameters_mut()
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        let all = self.model.trainable_parameters();
        match self.adapters_only {
            true => only_adapters(all),
            false => all,
        }
    }
}

/// The adapters' entries of a parameter tree (`lora_a`, `lora_b`).
fn only_adapters(tree: ModuleParamRef<'_>) -> ModuleParamRef<'_> {
    tree.into_iter()
        .filter_map(|(key, value)| match value {
            NestedValue::Value(array) => key
                .starts_with("lora_")
                .then_some((key, NestedValue::Value(array))),
            NestedValue::Map(map) => {
                let map = only_adapters(map);
                (!map.is_empty()).then_some((key, NestedValue::Map(map)))
            }
        })
        .collect()
}

/// Train `model` on `examples`. `scale` gives each batch what its examples'
/// losses are scaled by; `loss` is one example's scaled loss; `tokens`
/// counts what an example holds, for the throughput reported; `adapt` names
/// the linear layers that take adapters when [`FinetuneOptions::lora_rank`]
/// asks for them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn train<M, E, S>(
    model: &mut M,
    examples: Examples<'_, E>,
    options: &FinetuneOptions,
    callbacks: &mut dyn TrainingCallback,
    adapt: impl Fn(&str) -> bool,
    scale: impl Fn(&[&E]) -> S,
    loss: impl FnMut(&mut M, &E, &S) -> Result<Array>,
    tokens: impl Fn(&E) -> usize,
) -> Result<FinetuneReport>
where
    M: ModuleParameters + VisitLinears,
{
    let Examples {
        train: task,
        replay,
        held_out,
    } = examples;
    if task.is_empty() {
        return Err(SpeechError::Request("no examples to train on".into()));
    }
    let _cache = CacheLimit::set();
    let adapters = options.lora_rank > 0;
    if adapters {
        attach_adapters(model, options.lora_rank, &adapt)?;
    }
    let mut model = Trainable {
        model,
        adapters_only: adapters,
        detach_on_drop: adapters,
    };

    let epochs = options.epochs.max(1);
    let batch_size = options.batch_size.max(1);
    let replayed = match replay.is_empty() {
        true => 0,
        false => ((batch_size as f32 * options.replay_share.clamp(0.0, 1.0)).round() as usize)
            .min(batch_size - 1),
    };
    let own = batch_size - replayed;
    let steps = task.len().div_ceil(own) * epochs;
    let mut optimizer = AdamWBuilder::new(options.learning_rate)
        .weight_decay(options.weight_decay)
        .build()?;
    let scheduler = LearningRateScheduler::new(
        f64::from(options.learning_rate),
        steps,
        options.warmup_steps,
        options.schedule,
    );

    // Called by each step's gradient and by the evaluations in between.
    let loss = std::cell::RefCell::new(loss);
    // The held-out loss: the whole set as one batch, an example at a time.
    let evaluate = |model: &mut Trainable<'_, M>| -> Result<f32> {
        let all: Vec<&E> = held_out.iter().collect();
        let factor = scale(&all);
        let mut total = Array::from_f32(0.0);
        for example in held_out {
            total = total.add(&(loss.borrow_mut())(model.model, example, &factor)?);
            total.eval();
        }
        Ok(total.item_f32())
    };

    let mut report = FinetuneReport {
        losses: Vec::with_capacity(steps),
        stopped: false,
        evaluations: Vec::new(),
        kept_step: None,
    };
    // The best held-out loss, its step and its weights.
    let mut best: Option<(f32, usize, FlattenedModuleParam)> = None;
    let mut worse = 0;
    let mut judge =
        |model: &mut Trainable<'_, M>, step: usize, report: &mut FinetuneReport| -> Result<bool> {
            if held_out.is_empty() {
                return Ok(false);
            }
            let held = evaluate(model)?;
            report.evaluations.push((step, held));
            if held.is_finite() && best.as_ref().is_none_or(|(b, _, _)| held < *b) {
                best = Some((held, step, model.flatten_trainable_params()));
                worse = 0;
            } else {
                worse += 1;
            }
            Ok(options.patience > 0 && worse >= options.patience)
        };

    let mut order: Vec<usize> = (0..task.len()).collect();
    let mut replay_order: Vec<usize> = (0..replay.len()).collect();
    let mut next_replay = replay.len();
    let mut step = 0;
    callbacks.on_train_start();
    // Before training: the loss every later evaluation is measured against.
    judge(&mut model, 0, &mut report)?;
    let mut evaluated_at = Some(0);
    'epochs: for epoch in 0..epochs {
        callbacks.on_epoch_start(epoch);
        shuffle(&mut order, options.seed.wrapping_add(epoch as u64));
        for chunk in order.chunks(own) {
            let started = Instant::now();
            callbacks.on_step_start(step + 1);
            let lr = scheduler.get_lr(step);
            optimizer.set_lr(lr as f32);
            let mut batch: Vec<&E> = chunk.iter().map(|&i| &task[i]).collect();
            for _ in 0..replayed {
                if next_replay == replay.len() {
                    // Each pass over the replay examples in a new order.
                    shuffle(
                        &mut replay_order,
                        options.seed.wrapping_mul(31).wrapping_add(step as u64),
                    );
                    next_replay = 0;
                }
                batch.push(&replay[replay_order[next_replay]]);
                next_replay += 1;
            }
            let factor = scale(&batch);

            let mut total = Array::from_f32(0.0);
            let mut grads: Option<FlattenedModuleParam> = None;
            for example in &batch {
                let mut vag = nn::value_and_grad(|model: &mut Trainable<'_, M>, example: &E| {
                    (loss.borrow_mut())(model.model, example, &factor)
                        .map_err(|e| Exception::custom(e.to_string()))
                });
                let (value, example_grads) = with_training_mode(|| vag(&mut model, example))?;
                total = total.add(&value);
                grads = Some(match grads {
                    None => example_grads,
                    Some(mut held) => {
                        for (key, grad) in example_grads {
                            match held.get_mut(&key) {
                                Some(sum) => *sum = sum.add(&grad),
                                None => {
                                    held.insert(key, grad);
                                }
                            }
                        }
                        held
                    }
                });
                // Each example's graph is let go before the next is built.
                pmetal_runtime::compat::eval(
                    grads.iter().flat_map(|g| g.values()).chain([&total]),
                )?;
            }
            let mut grads = grads.unwrap_or_default();
            let grad_norm = (options.max_grad_norm > 0.0).then(|| {
                pmetal_runtime::training::clip_grad_norm_map(&mut grads, options.max_grad_norm)
            });
            optimizer.update(&mut model, grads)?;
            pmetal_runtime::compat::eval_params(model.trainable_parameters())?;
            pmetal_runtime::check_unobserved_error().map_err(Exception::from)?;
            let value = total.item_f32();
            if !value.is_finite() {
                return Err(SpeechError::Request(format!(
                    "the loss became {value} at step {}; try a lower learning rate",
                    step + 1
                )));
            }
            report.losses.push(value);
            step += 1;
            let tokens: usize = batch.iter().map(|e| tokens(e)).sum();
            let seconds = started.elapsed().as_secs_f64();
            let mut step_metrics = StepMetrics::default();
            step_metrics.step = step;
            step_metrics.epoch = epoch;
            step_metrics.total_epochs = epochs;
            step_metrics.total_steps = steps;
            step_metrics.loss = f64::from(value);
            step_metrics.lr = lr;
            step_metrics.tok_sec = tokens as f64 / seconds.max(1e-9);
            step_metrics.total_ms = seconds * 1e3;
            step_metrics.tokens = tokens;
            step_metrics.grad_norm = grad_norm.map(|n| f64::from(n.item_f32()));
            callbacks.on_step_end_with_metrics(&step_metrics);
            if options.eval_every > 0 && step % options.eval_every == 0 {
                evaluated_at = Some(step);
                if judge(&mut model, step, &mut report)? {
                    report.stopped = step < steps;
                    break 'epochs;
                }
            }
            if callbacks.should_stop() {
                report.stopped = step < steps;
                break 'epochs;
            }
        }
        if options.eval_every == 0 && evaluated_at != Some(step) {
            evaluated_at = Some(step);
            let stop = judge(&mut model, step, &mut report)?;
            if let Some(&(_, held)) = report.evaluations.last() {
                let mut eval_metrics = EvalMetrics::default();
                eval_metrics.loss = f64::from(held);
                eval_metrics.perplexity = f64::from(held).exp();
                callbacks.on_epoch_end(epoch, &eval_metrics);
            }
            if stop {
                report.stopped = step < steps;
                break 'epochs;
            }
        }
    }
    if evaluated_at != Some(step) {
        judge(&mut model, step, &mut report)?;
    }
    // With a patience, the held-out loss chooses the weights kept.
    if options.patience > 0
        && let Some((_, kept, weights)) = best
    {
        if kept != step {
            for (key, value) in model.flatten_params_mut() {
                if let Some(best) = weights.get(key.as_str()) {
                    *value = best.clone();
                }
            }
        }
        report.kept_step = Some(kept);
    }
    if adapters {
        fuse_adapters(model.model);
        model.detach_on_drop = false;
    }
    callbacks.on_train_end();
    Ok(report)
}

/// Detach every LoRA adapter from `model` without fusing (rollback on failure).
fn detach_adapters<M: VisitLinears>(model: &mut M) {
    model.visit_linears_mut("", &mut |_, linear| {
        linear.adapter = None;
    });
}

/// Attach low-rank adapters of `rank` (alpha twice the rank) to every
/// linear layer `adapt` names. On partial failure, detaches already-attached
/// adapters so the model is never left in a half-adapted state.
fn attach_adapters<M: VisitLinears>(
    model: &mut M,
    rank: usize,
    adapt: &impl Fn(&str) -> bool,
) -> Result<()> {
    let mut attached = 0;
    let mut failed = None;
    model.visit_linears_mut("", &mut |name, linear| {
        if failed.is_none() && adapt(name) {
            match linear.attach_lora(rank as i32, 2.0 * rank as f32, false) {
                Ok(_) => attached += 1,
                Err(e) => failed = Some(e),
            }
        }
    });
    if let Some(e) = failed {
        detach_adapters(model);
        return Err(e.into());
    }
    if attached == 0 {
        return Err(SpeechError::Request(
            "this model has no layers that take low-rank adapters".into(),
        ));
    }
    Ok(())
}

/// Fold every adapter into its layer's weight, in float32, and drop it.
fn fuse_adapters<M: VisitLinears>(model: &mut M) {
    model.visit_linears_mut("", &mut |_, linear| {
        if linear.is_adapted() {
            linear.weight.value = linear.weight.value.as_dtype(Dtype::Float32);
            linear.fuse_lora();
        }
    });
}

/// A fixed shuffle of `order` (xorshift from `seed`).
fn shuffle(order: &mut [usize], seed: u64) {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..order.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
}

/// The summed cross-entropy of `logits` (`[n, vocab]`) against `labels`, in
/// float32.
pub(crate) fn cross_entropy_sum(logits: &Array, labels: &[i32]) -> Array {
    logits
        .as_dtype(pmetal_runtime::compat::Dtype::Float32)
        .cross_entropy_sparse(&Array::from_i32_slice(labels), -1)
        .sum(None)
}

/// Copy the files of the model a fine-tune started from that the fine-tuned
/// model shares into `to`: the tokenizer, the processor's and generation
/// settings, a codec's directory (weights and all). Its own weights, config
/// and README are not the fine-tuned model's; weights a previous save left
/// in `to` are removed, so they cannot load beside the new ones.
pub(crate) fn copy_model_files(from: &Path, to: &Path) -> Result<()> {
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let own = name.starts_with("model") && name.contains(".safetensors")
            || name == "config.json"
            || name == "README.md";
        if own || name.starts_with("._") || name.starts_with('.') {
            continue;
        }
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), target)?;
        }
    }
    // Weights a previous save left that would load beside the new ones.
    for entry in std::fs::read_dir(to)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("model") && name.contains(".safetensors") {
            std::fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

/// Copy a directory, recursively (following links, as a Hub cache's
/// snapshot holds them), leaving out dot files.
fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::{Dtype, ModuleParametersExt};

    struct Quiet;
    impl TrainingCallback for Quiet {}

    fn options() -> FinetuneOptions {
        FinetuneOptions {
            epochs: 1,
            batch_size: 3,
            learning_rate: 1e-2,
            warmup_steps: 0,
            schedule: LrSchedulerType::Constant,
            weight_decay: 0.01,
            max_grad_norm: 0.0,
            seed: 0,
            replay_share: 0.0,
            eval_every: 0,
            patience: 0,
            lora_rank: 0,
        }
    }

    /// Examples of 1 to 3 rows, so a batch's mean weighs them unevenly.
    fn examples() -> Vec<(Array, Vec<i32>)> {
        pmetal_runtime::compat::random::seed(3);
        (1..=3)
            .map(|rows| {
                let x = pmetal_runtime::compat::random::normal(&[rows, 4], Dtype::Float32);
                (x, (0..rows).map(|r| r % 3).collect())
            })
            .collect()
    }

    fn linear() -> nn::Linear {
        pmetal_runtime::compat::random::seed(5);
        nn::LinearBuilder::new(4, 3).bias(true).build().unwrap()
    }

    #[test]
    fn a_step_summed_one_example_at_a_time_is_the_step_over_the_whole_batch() {
        let examples = examples();
        let rows: usize = examples.iter().map(|(_, labels)| labels.len()).sum();

        // One example at a time, through the loop.
        let mut stepped = linear();
        train(
            &mut stepped,
            Examples {
                train: &examples,
                replay: &[],
                held_out: &[],
            },
            &options(),
            &mut Quiet,
            |_| false,
            |batch| 1.0 / batch.iter().map(|(_, l)| l.len()).sum::<usize>() as f32,
            |model, (x, labels), &scale| {
                Ok(cross_entropy_sum(&model.forward(x), labels).multiply(&Array::from_f32(scale)))
            },
            |(_, labels)| labels.len(),
        )
        .unwrap();

        // The whole batch's mean loss in one graph, one AdamW step.
        let mut whole = linear();
        let mut vag = nn::value_and_grad(|model: &mut nn::Linear, (): ()| {
            let mut sum = Array::from_f32(0.0);
            for (x, labels) in &examples {
                sum = sum.add(&cross_entropy_sum(&model.forward(x), labels));
            }
            Ok(sum.divide(&Array::from_f32(rows as f32)))
        });
        let (_, grads) = vag(&mut whole, ()).unwrap();
        let mut optimizer = AdamWBuilder::new(1e-2).weight_decay(0.01).build().unwrap();
        optimizer.update(&mut whole, grads).unwrap();

        let (a, b) = (stepped.flatten_params(), whole.flatten_params());
        assert_eq!(a.len(), b.len());
        for (key, value) in &a {
            let diff = value
                .subtract(&b[key])
                .abs()
                .max(None)
                .as_dtype(Dtype::Float32)
                .item_f32();
            assert!(diff < 1e-6, "{key} differs by {diff}");
        }
        // And the step moved them.
        let moved = a["weight"]
            .subtract(&linear().weight.value)
            .abs()
            .max(None)
            .item_f32();
        assert!(moved > 1e-4, "the step moved nothing");
    }

    /// The mean cross-entropy of one example's rows, as a batch scales it.
    fn mean_loss(
        model: &mut nn::Linear,
        (x, labels): &(Array, Vec<i32>),
        scale: &f32,
    ) -> Result<Array> {
        Ok(cross_entropy_sum(&model.forward(x), labels).multiply(&Array::from_f32(*scale)))
    }

    fn per_row(batch: &[&(Array, Vec<i32>)]) -> f32 {
        1.0 / batch.iter().map(|(_, l)| l.len()).sum::<usize>() as f32
    }

    fn rows(labels: &[i32]) -> (Array, Vec<i32>) {
        pmetal_runtime::compat::random::seed(11 + labels.len() as u64);
        (
            pmetal_runtime::compat::random::normal(&[labels.len() as i32, 4], Dtype::Float32),
            labels.to_vec(),
        )
    }

    #[test]
    fn each_batch_draws_its_share_from_the_replay_examples() {
        // Replay examples have one row, the fine-tune's own two: the batch's
        // rows say how many of each it held.
        let task: Vec<_> = (0..6).map(|_| rows(&[0, 1])).collect();
        let replay: Vec<_> = (0..5).map(|_| rows(&[2])).collect();
        let seen = std::cell::RefCell::new(Vec::new());
        let report = train(
            &mut linear(),
            Examples {
                train: &task,
                replay: &replay,
                held_out: &[],
            },
            &FinetuneOptions {
                batch_size: 4,
                replay_share: 0.5,
                ..options()
            },
            &mut Quiet,
            |_| false,
            |batch| {
                seen.borrow_mut()
                    .push(batch.iter().map(|(_, l)| l.len()).collect::<Vec<_>>());
                per_row(batch)
            },
            mean_loss,
            |(_, labels)| labels.len(),
        )
        .unwrap();
        // Six examples of its own, two a step: three steps, two replayed each.
        assert_eq!(report.losses.len(), 3);
        for batch in seen.borrow().iter() {
            assert_eq!(batch, &[2, 2, 1, 1]);
        }
    }

    #[test]
    fn a_held_out_loss_that_only_rises_stops_training_and_keeps_the_first_weights() {
        // Learning label 0 is unlearning the held-out label 1.
        let task: Vec<_> = (0..4).map(|_| rows(&[0, 0, 0])).collect();
        let held_out = vec![rows(&[1, 1, 1])];
        let mut model = linear();
        let before = model.weight.value.clone();
        let report = train(
            &mut model,
            Examples {
                train: &task,
                replay: &[],
                held_out: &held_out,
            },
            &FinetuneOptions {
                epochs: 5,
                batch_size: 1,
                eval_every: 1,
                patience: 2,
                ..options()
            },
            &mut Quiet,
            |_| false,
            per_row,
            mean_loss,
            |(_, labels)| labels.len(),
        )
        .unwrap();
        assert!(report.stopped);
        assert_eq!(report.losses.len(), 2, "two worse evaluations, then a stop");
        assert_eq!(report.evaluations.len(), 3);
        assert!(report.evaluations[2].1 > report.evaluations[1].1);
        assert!(report.evaluations[1].1 > report.evaluations[0].1);
        assert_eq!(report.kept_step, Some(0));
        let moved = model
            .weight
            .value
            .subtract(&before)
            .abs()
            .max(None)
            .item_f32();
        assert_eq!(moved, 0.0, "the weights before training were not restored");
    }

    #[test]
    fn low_rank_adapters_train_alone_and_are_folded_in() {
        let task: Vec<_> = (0..4).map(|_| rows(&[0, 2, 1])).collect();
        let mut model = linear();
        let (weight, bias) = (
            model.weight.value.clone(),
            model.bias.value.clone().expect("bias"),
        );
        let report = train(
            &mut model,
            Examples {
                train: &task,
                replay: &[],
                held_out: &[],
            },
            &FinetuneOptions {
                epochs: 10,
                batch_size: 2,
                lora_rank: 2,
                ..options()
            },
            &mut Quiet,
            |_| true,
            per_row,
            mean_loss,
            |(_, labels)| labels.len(),
        )
        .unwrap();
        assert!(report.losses.last().unwrap() < &report.losses[0]);
        assert!(!model.is_adapted(), "the adapter was left attached");
        let moved = model
            .weight
            .value
            .subtract(&weight)
            .abs()
            .max(None)
            .item_f32();
        assert!(
            moved > 1e-4,
            "the adapter's change never reached the weight"
        );
        let bias_moved = model
            .bias
            .value
            .as_ref()
            .unwrap()
            .subtract(&bias)
            .abs()
            .max(None)
            .item_f32();
        assert_eq!(bias_moved, 0.0, "a weight outside the adapters trained");
    }
}
