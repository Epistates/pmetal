//! Group Relative Policy Optimization (GRPO).
//!
//! GRPO is a reinforcement learning algorithm that optimizes a policy by
//! comparing the completions it samples for the same prompt: a completion's
//! advantage is its reward relative to its group's, so no value network is
//! needed. It is effective for reasoning models (DeepSeek-R1).
//!
//! # Objective
//!
//! A step samples a group of completions per prompt (one batched decode, the
//! prompt prefilled once), scores them, turns the rewards into group-relative
//! advantages ([`group_advantages`]) and minimizes PPO's clipped surrogate
//! ([`grpo_loss`]). Every variant of that objective is an explicit option of
//! [`GrpoConfig`], with the presets of the papers that proposed them:
//!
//! - how losses are aggregated ([`GrpoLossType`]): per sequence (GRPO,
//!   arXiv 2402.03300), per token (DAPO, arXiv 2503.14476) or by a constant
//!   (Dr. GRPO, arXiv 2503.20783);
//! - the level of the importance ratio ([`ImportanceSampling`]): per token or
//!   per sequence (GSPO, arXiv 2507.18071);
//! - clip-higher, dynamic sampling and the overlong penalty (DAPO);
//! - the KL penalty's estimator ([`KlEstimator`]);
//! - whether advantages are divided by the group's standard deviation.
//!
//! The policy's log-probs are those of the model's own tempered
//! distribution, the one the rollouts sample from (no top-k, top-p or min-p
//! truncation by default), so the ratios describe the samples.

mod config;
mod external_env;
mod job;
mod loss;
mod prompts;
mod rewards;
mod subprocess;
mod teacher;

pub(crate) use teacher::TeacherTerm;

pub use config::*;
pub use external_env::{ExternalEnvConfig, ExternalRolloutEnvironment};
pub use job::{GrpoJobOptions, GrpoJobResult, rewards_from_spec, run_grpo_job};
pub use loss::{GrpoLoss, group_advantages, grpo_loss};
pub use prompts::{GrpoPrompt, PromptColumns, load_prompts, load_prompts_with};
pub use rewards::*;

/// Reference model interface for GRPO KL penalties.
///
/// Concrete models that expose an LM head and hidden-state forward pass
/// (`DynamicModel`, `AdaptedModel`, `DynamicLoraModel`) compute reference
/// log-probabilities via CutCrossEntropy without materializing full
/// `[B, S, V]` logits, while custom `Module<Array>` implementations fall back
/// seamlessly through the default implementation.
pub trait ReferenceLogpsModel:
    ModuleParameters + Module<Array, Error = Exception, Output = Array>
{
    /// Compute next-token shifted per-token log-probabilities (`[B, S - 1]`)
    /// without materializing `[B, S, V]` logits when supported, or `Ok(None)`
    /// to fall back to `Module::forward`.
    fn shifted_per_token_logps_cce(
        &mut self,
        _input_ids: &Array,
        _labels: &Array,
        _temperature: Option<f32>,
    ) -> std::result::Result<Option<(Array, Array)>, Exception> {
        Ok(None)
    }

    /// Run a multimodal forward pass returning logits `[B, S, V]`.
    ///
    /// Defaults to an explicit error when `pixel_values` is `Some` so a
    /// separate reference model never silently computes text-only KL against
    /// an image-conditioned policy.
    fn forward_with_images(
        &mut self,
        input_ids: &Array,
        pixel_values: Option<&Array>,
    ) -> std::result::Result<Array, Exception> {
        if pixel_values.is_some() {
            return Err(Exception::custom(
                "GRPO reference model does not implement multimodal forward_with_images; \
                 refusing text-only KL against an image-conditioned policy",
            ));
        }
        Module::forward(self, input_ids.clone())
    }
}

impl ReferenceLogpsModel for pmetal_models::DynamicModel {
    fn shifted_per_token_logps_cce(
        &mut self,
        input_ids: &Array,
        labels: &Array,
        temperature: Option<f32>,
    ) -> std::result::Result<Option<(Array, Array)>, Exception> {
        let Some(head) = self.lm_head() else {
            return Ok(None);
        };
        let hidden = self.forward_hidden(input_ids, None)?;
        head.shifted_per_token_logps(&hidden, labels, temperature)
    }

    fn forward_with_images(
        &mut self,
        input_ids: &Array,
        pixel_values: Option<&Array>,
    ) -> std::result::Result<Array, Exception> {
        match pixel_values {
            Some(cross_states) => self.forward_with_cross_states(input_ids, None, cross_states),
            None => self.forward(input_ids, None),
        }
    }
}

use pmetal_core::{ConfigValidator, TrainingConfig};
use pmetal_lora::TrainableModel;
use pmetal_runtime::compat::FlattenedModuleParam;
use pmetal_runtime::compat::{
    Array, Exception,
    module::{Module, ModuleParameters},
    nn, ops,
    optimizers::Optimizer,
};
use std::collections::VecDeque;
use std::time::Instant;
use tracing::info;

/// Iteration statistics for GRPO training.
#[derive(Debug, Clone, serde::Serialize)]
#[non_exhaustive]
pub struct GrpoIterationStats {
    /// Training step.
    pub step: usize,
    /// Total loss.
    pub loss: f32,
    /// KL divergence between policy and reference.
    pub kl: f32,
    /// Policy gradient loss.
    pub policy_loss: f32,
    /// Share of completion tokens whose objective clipping changed, averaged
    /// over the batch's updates. Always 0 with one update per batch.
    pub clip_fraction: f32,
    /// Optimizer updates taken on this generation batch.
    pub iterations: usize,
    /// Mean reward for this batch.
    pub reward: f32,
    /// Mean advantage for this batch.
    pub advantage: f32,
    /// The GRPO objective alone (policy loss plus the KL penalty), before any
    /// teacher term is blended in; equal to `loss` without a teacher.
    pub rl_loss: f32,
    /// The teacher distillation term, `T²·KL(teacher ‖ policy)` over the
    /// completion tokens, averaged over the batch's updates (0 without a
    /// teacher; see RLKD).
    pub distill_loss: f32,
    /// The weight `α` of the distillation term in the loss (0 without a teacher).
    pub alpha: f32,
    /// Mean completion length of this batch, in tokens.
    pub completion_length: f32,
    /// Generation throughput (completions/sec).
    pub completions_per_second: f32,
}

/// Error type for GRPO training.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GrpoError {
    /// MLX error.
    #[error("MLX error: {0}")]
    Mlx(#[from] Exception),
    /// Configuration error.
    #[error("Configuration error: {0}")]
    Config(String),
    /// IO error.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    /// Generation error.
    #[error("Generation error: {0}")]
    Generation(String),
    /// Reward computation error.
    #[error("Reward error: {0}")]
    Reward(String),
    /// Tokenizer error.
    #[error("Tokenizer error: {0}")]
    Tokenizer(String),
    /// Training was cancelled by a callback.
    #[error("Training cancelled")]
    Cancelled,
}

/// Result type for GRPO operations.
pub type GrpoResult<T> = std::result::Result<T, GrpoError>;

/// A batch flattened from completion groups: prompt ids, completion ids and
/// advantage, one entry per completion.
pub type PreparedBatch = (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<f64>);

/// Completion group for a single prompt.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CompletionGroup {
    /// The prompt's tokens.
    pub prompt_ids: Vec<u32>,
    /// Each completion's tokens (a stop token included).
    pub completion_ids: Vec<Vec<u32>>,
    /// Each completion's reward.
    pub rewards: Vec<f64>,
    /// Whether each completion ended at the length limit rather than a stop token.
    pub stopped_by_length: Vec<bool>,
    /// Optional per-completion token loss masks (for multi-turn agentic/tool
    /// RLVR where environment observation tokens must be masked out).
    ///
    /// When `Some`, `completion_masks[i]` has the same length as
    /// `completion_ids[i]`: `true` trains on that token (assistant output),
    /// `false` masks its label to `-100` (environment/tool observation).
    pub completion_masks: Option<Vec<Vec<bool>>>,
    /// Optional preprocessed pixel values for VLM training.
    ///
    /// When VLM mode is active this holds the images loaded from the corresponding
    /// prompt.  Each element is one image as an MLX array of shape `[1, C, H, W]`
    /// (NCHW float32, model-specific normalization). All completions in this
    /// group share the same images — they all come from the same prompt.
    pub pixel_values: Option<Vec<Array>>,
}

impl CompletionGroup {
    /// An empty group for `prompt_ids`, with room for `num_generations`.
    pub fn new(prompt_ids: Vec<u32>, num_generations: usize) -> Self {
        Self {
            prompt_ids,
            completion_ids: Vec::with_capacity(num_generations),
            rewards: Vec::with_capacity(num_generations),
            stopped_by_length: Vec::with_capacity(num_generations),
            completion_masks: None,
            pixel_values: None,
        }
    }

    /// Add a completion with its reward.
    pub fn add_completion(&mut self, ids: Vec<u32>, reward: f64, stopped_by_length: bool) {
        if let Some(masks) = self.completion_masks.as_mut() {
            masks.push(vec![true; ids.len()]);
        }
        self.completion_ids.push(ids);
        self.rewards.push(reward);
        self.stopped_by_length.push(stopped_by_length);
    }

    /// Add a completion with an explicit per-token loss mask (`true` for
    /// trainable assistant tokens, `false` for environment observations).
    pub fn add_masked_completion(
        &mut self,
        ids: Vec<u32>,
        loss_mask: Vec<bool>,
        reward: f64,
        stopped_by_length: bool,
    ) {
        debug_assert_eq!(ids.len(), loss_mask.len());
        let masks = self.completion_masks.get_or_insert_with(|| {
            self.completion_ids
                .iter()
                .map(|c| vec![true; c.len()])
                .collect()
        });
        masks.push(loss_mask);
        self.completion_ids.push(ids);
        self.rewards.push(reward);
        self.stopped_by_length.push(stopped_by_length);
    }

    /// Build a [`CompletionGroup`] from multi-turn RLVR trajectories sharing
    /// `prompt_ids`, preserving each trajectory's observation loss mask.
    pub fn from_multiturn_trajectories(
        prompt_ids: Vec<u32>,
        trajectories: Vec<crate::rollout::MultiTurnTrajectory>,
    ) -> Self {
        let mut group = Self::new(prompt_ids, trajectories.len());
        for t in trajectories {
            group.add_masked_completion(
                t.completion_ids,
                t.loss_mask,
                t.reward,
                t.stopped_by_length,
            );
        }
        group
    }
}

/// Load and preprocess images from file paths into MLX arrays.
///
/// Each returned array has shape `[1, C, H, W]` (NCHW float32) with CLIP-style
/// normalization (mean/std from `FixedSizeImageProcessorConfig::default()`).
/// The image is resized to fit within `max_size × max_size` preserving aspect ratio.
fn load_images(image_paths: &[std::path::PathBuf], max_size: usize) -> GrpoResult<Vec<Array>> {
    use pmetal_data::image_processing::{FixedSizeImageProcessor, FixedSizeImageProcessorConfig};

    // Use CLIP-canonical normalization; the size will be overridden below.
    let config = FixedSizeImageProcessorConfig {
        size: (max_size as u32, max_size as u32),
        ..Default::default()
    };
    let processor = FixedSizeImageProcessor::new(config);

    let mut images = Vec::with_capacity(image_paths.len());
    for path in image_paths {
        let img = image::open(path).map_err(|e| {
            GrpoError::Generation(format!("Failed to open image {}: {}", path.display(), e))
        })?;

        // Resize preserving aspect ratio so neither dimension exceeds max_size.
        let (orig_w, orig_h) = (img.width(), img.height());
        let scale = (max_size as f32 / orig_w.max(orig_h) as f32).min(1.0);
        let new_w = ((orig_w as f32 * scale).round() as u32).max(1);
        let new_h = ((orig_h as f32 * scale).round() as u32).max(1);
        let resized = img.resize_exact(new_w, new_h, image::imageops::FilterType::Lanczos3);

        // Delegate normalization to the existing processor (rescale + CLIP stats).
        let arr = processor.process_image(&resized).map_err(GrpoError::Mlx)?;

        images.push(arr);
    }
    Ok(images)
}

/// Stack a slice of per-image arrays into a single batched pixel-values tensor.
///
/// Each input array has shape `[1, C, H, W]`.  The output is `[N, C, H, W]`
/// where N = number of images.  Returns `None` for an empty slice.
fn stack_pixel_values(images: &[Array]) -> Option<Array> {
    if images.is_empty() {
        return None;
    }
    let refs: Vec<&Array> = images.iter().collect();
    Some(ops::concatenate_axis(&refs, 0))
}

/// What the loop does after a batch has been learned from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Continue,
    /// The adaptive-LR controller ran out of rollbacks.
    EarlyStop,
    /// A callback asked to stop.
    Cancelled,
}

/// A group that has been sampled and handed to the scorer.
struct PendingBatch {
    prompt_ids: Vec<u32>,
    /// (completion tokens, stopped by length)
    completions: Vec<(Vec<u32>, bool)>,
    pixel_values: Option<Vec<Array>>,
    started: Instant,
}

/// What a batch is scored from.
struct ScoreRequest {
    prompts: Vec<String>,
    completions: Vec<String>,
    references: Vec<Option<String>>,
    columns: Vec<DatasetRow>,
    images: Option<Vec<Vec<Array>>>,
}

/// Where rewards come from: scored on the spot, or by a background thread
/// that finishes a batch while the next is generated.
trait Scorer {
    /// Submit a request; the rewards of the oldest unscored batch, if any are
    /// ready (the synchronous scorer returns this request's own).
    fn submit(&mut self, request: ScoreRequest) -> GrpoResult<Option<Vec<f64>>>;
    /// The rewards of a batch still in flight.
    fn flush(&mut self) -> GrpoResult<Option<Vec<f64>>>;
}

struct SyncScorer<'a>(&'a CombinedReward);

impl Scorer for SyncScorer<'_> {
    fn submit(&mut self, request: ScoreRequest) -> GrpoResult<Option<Vec<f64>>> {
        self.0
            .score(&RewardBatch {
                prompts: &request.prompts,
                completions: &request.completions,
                references: &request.references,
                columns: &request.columns,
                images: request.images.as_deref(),
            })
            .map(Some)
    }

    fn flush(&mut self) -> GrpoResult<Option<Vec<f64>>> {
        Ok(None)
    }
}

struct AsyncScorer<'a>(crate::ane_reward::PipelinedGrpoSession<'a>);

impl Scorer for AsyncScorer<'_> {
    fn submit(&mut self, request: ScoreRequest) -> GrpoResult<Option<Vec<f64>>> {
        // The worker thread scores text; images stay with the batch.
        self.0.begin_step_with_columns(
            request.prompts,
            request.completions,
            request.references,
            request.columns,
        )
    }

    fn flush(&mut self) -> GrpoResult<Option<Vec<f64>>> {
        self.0.flush()
    }
}

/// `[B, T]` f32 mask of the completion tokens in `labels` `[B, S]`: the
/// positions the shifted log-probs score, 1 where the next token is a
/// completion token and 0 over the prompt and padding.
fn completion_mask(labels: &Array) -> Array {
    let next = labels.index((.., 1..));
    next.ne(&Array::from_int(-100).as_dtype(next.dtype_raw()))
        .as_dtype(pmetal_runtime::dtype::F32)
}

/// GRPO Trainer.
pub struct GrpoTrainer {
    /// The objective and rollout configuration.
    pub config: GrpoConfig,
    /// Learning rate, schedule, clipping and the rest of the optimization.
    pub training_config: TrainingConfig,
    /// Optimizer steps taken.
    pub step: usize,
    epoch: usize,
    /// Rollouts sampled so far: the index each rollout's seed is drawn from.
    rollouts: u64,
    /// Generation batches trained on.
    learned: usize,
    /// Adaptive LR controller (spike/plateau/divergence detection + manual override).
    adaptive_lr: Option<crate::adaptive_lr::AdaptiveLrController>,
    /// Cached adaptive LR override value.
    adaptive_lr_override: Option<f32>,
    /// Training callbacks for metrics/dashboard integration.
    callbacks: Vec<Box<dyn pmetal_core::TrainingCallback>>,
    /// In-memory snapshot of the best LoRA weights for rollback.
    ///
    /// LoRA parameters are typically a few MB so this is cheap to hold in memory.
    /// Populated whenever `should_snapshot_best()` returns true; consumed on rollback.
    best_lora_snapshot: Option<FlattenedModuleParam>,
    checkpoint_manager: Option<crate::CheckpointManager>,
    best_checkpoint_loss: f64,
    last_loss: Option<f64>,
    /// The optimizer step of the last periodic checkpoint.
    last_checkpoint_step: usize,
    /// Optimizer steps the LR schedule spans, set by [`Self::plan_schedule`].
    schedule_total_steps: Option<usize>,
    /// Cached model KV head dimension so TurboQuant/quantized KV rollouts
    /// don't allocate a throwaway `KVCache` on every step.
    cached_head_dim: Option<usize>,
    /// Total prompt + completion tokens processed across trained groups.
    pub total_tokens: usize,
}

mod trainer_core;
mod trainer_run;
mod trainer_step;

#[cfg(test)]
pub(super) mod tests;
