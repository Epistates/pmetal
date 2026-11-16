//! The fine-tuning loop the speech models share: AdamW over a model's
//! parameters in float32, each step's gradients summed one example at a
//! time, so a step holds one example's activations however large the batch.
//!
//! An objective scales each example's loss by its batch (a cross-entropy
//! summed over its tokens, divided by the batch's token count, say), so that
//! the batch's loss, and its gradient, is the sum over its examples.

use crate::error::{Result, SpeechError};
use pmetal_core::{LearningRateScheduler, LrSchedulerType, StepMetrics, TrainingCallback};
use pmetal_runtime::compat::{
    Array, Exception, FlattenedModuleParam, ModuleParameters, nn,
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
}

/// What a fine-tune did.
#[derive(Debug, Clone, PartialEq)]
pub struct FinetuneReport {
    /// Each step's loss.
    pub losses: Vec<f32>,
    /// Whether a callback stopped it before the last step.
    pub stopped: bool,
}

/// Train `model` on `examples`. `scale` gives each batch what its examples'
/// losses are scaled by; `loss` is one example's scaled loss; `tokens`
/// counts what an example holds, for the throughput reported.
pub(crate) fn train<M, E, S>(
    model: &mut M,
    examples: &[E],
    options: &FinetuneOptions,
    callbacks: &mut dyn TrainingCallback,
    scale: impl Fn(&[&E]) -> S,
    mut loss: impl FnMut(&mut M, &E, &S) -> Result<Array>,
    tokens: impl Fn(&E) -> usize,
) -> Result<FinetuneReport>
where
    M: ModuleParameters,
{
    if examples.is_empty() {
        return Err(SpeechError::Request("no examples to train on".into()));
    }
    let _cache = CacheLimit::set();
    let epochs = options.epochs.max(1);
    let batch_size = options.batch_size.max(1);
    let steps = examples.len().div_ceil(batch_size) * epochs;
    let mut optimizer = AdamWBuilder::new(options.learning_rate)
        .weight_decay(options.weight_decay)
        .build()?;
    let scheduler = LearningRateScheduler::new(
        f64::from(options.learning_rate),
        steps,
        options.warmup_steps,
        options.schedule,
    );

    let mut losses = Vec::with_capacity(steps);
    let mut stopped = false;
    let mut order: Vec<usize> = (0..examples.len()).collect();
    let mut step = 0;
    callbacks.on_train_start();
    'epochs: for epoch in 0..epochs {
        callbacks.on_epoch_start(epoch);
        shuffle(&mut order, options.seed.wrapping_add(epoch as u64));
        for chunk in order.chunks(batch_size) {
            let started = Instant::now();
            callbacks.on_step_start(step + 1);
            let lr = scheduler.get_lr(step);
            optimizer.set_lr(lr as f32);
            let batch: Vec<&E> = chunk.iter().map(|&i| &examples[i]).collect();
            let factor = scale(&batch);

            let mut total = Array::from_f32(0.0);
            let mut grads: Option<FlattenedModuleParam> = None;
            for example in &batch {
                let mut vag = nn::value_and_grad(|model: &mut M, example: &E| {
                    loss(model, example, &factor).map_err(|e| Exception::custom(e.to_string()))
                });
                let (value, example_grads) = with_training_mode(|| vag(model, example))?;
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
            optimizer.update(model, grads)?;
            pmetal_runtime::compat::eval_params(model.trainable_parameters())?;
            pmetal_runtime::check_unobserved_error().map_err(Exception::from)?;
            let value = total.item_f32();
            if !value.is_finite() {
                return Err(SpeechError::Request(format!(
                    "the loss became {value} at step {}; try a lower learning rate",
                    step + 1
                )));
            }
            losses.push(value);
            step += 1;
            let tokens: usize = batch.iter().map(|e| tokens(e)).sum();
            let seconds = started.elapsed().as_secs_f64();
            callbacks.on_step_end_with_metrics(&StepMetrics {
                step,
                epoch,
                total_epochs: epochs,
                total_steps: steps,
                loss: f64::from(value),
                lr,
                tok_sec: tokens as f64 / seconds.max(1e-9),
                total_ms: seconds * 1e3,
                tokens,
                grad_norm: grad_norm.map(|n| f64::from(n.item_f32())),
                ..StepMetrics::default()
            });
            if callbacks.should_stop() {
                stopped = step < steps;
                break 'epochs;
            }
        }
    }
    callbacks.on_train_end();
    Ok(FinetuneReport { losses, stopped })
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
            &examples,
            &options(),
            &mut Quiet,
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
}
