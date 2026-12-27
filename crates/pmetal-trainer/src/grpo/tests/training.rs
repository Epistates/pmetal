use super::super::*;
use super::make_trainer;
use super::objectives::{scalar, values};
use super::small_policy;
use pmetal_runtime::compat::Array;
use serial_test::serial;

fn one_group() -> CompletionGroup {
    let mut group = CompletionGroup::new(vec![1, 2, 3], 4);
    group.add_completion(vec![4, 5, 6], 1.0, false);
    group.add_completion(vec![7, 8], 0.0, false);
    group.add_completion(vec![9, 10, 11, 12], 1.0, false);
    group.add_completion(vec![13, 14, 15], 0.0, false);
    group
}

type Weights = FlattenedModuleParam;

/// Train one generation batch with `config` from LoRA weights `init`.
fn train_batch(
    model: &mut pmetal_lora::AdaptedModel,
    init: &Weights,
    config: GrpoConfig,
) -> (GrpoIterationStats, Weights) {
    model.set_lora_parameters(init);
    let mut trainer = make_trainer(GrpoConfig {
        beta: 0.0,
        ..config
    });
    trainer.training_config.learning_rate = 0.05;
    trainer.training_config.warmup_steps = 0;
    trainer.training_config.lr_scheduler = pmetal_core::LrSchedulerType::Constant;
    trainer.training_config.weight_decay = 0.0;
    let mut optimizer = crate::TrainOptimizer::from_config(&trainer.training_config);
    let stats = trainer
        .train_step(
            model,
            None::<&mut pmetal_models::DynamicModel>,
            &[one_group()],
            &mut optimizer,
            &mut |opt: &mut crate::TrainOptimizer, lr| opt.set_lr(lr),
        )
        .unwrap();
    assert_eq!(trainer.step, stats.iterations);
    (stats, model.lora_parameters())
}

fn max_abs_diff(a: &Weights, b: &Weights) -> f32 {
    a.iter()
        .map(|(k, x)| scalar(&x.subtract(&b[k]).abs().max(None)))
        .fold(0.0, f32::max)
}

#[test]
#[serial]
fn later_iterations_on_a_batch_are_clipped_and_clipping_changes_the_update() {
    let mut model = small_policy();
    let init = model.lora_parameters();
    let tight = GrpoConfig {
        epsilon_low: 0.01,
        epsilon_high: 0.01,
        ..GrpoConfig::default()
    };

    // One update per batch is on policy: the ratio is 1, nothing clips.
    let (stats, _) = train_batch(&mut model, &init, tight.clone());
    assert_eq!(stats.iterations, 1);
    assert_eq!(stats.clip_fraction, 0.0);

    // A second update on the same batch sees the moved policy.
    let two = GrpoConfig {
        num_iterations: 2,
        ..tight
    };
    let (stats, clipped) = train_batch(&mut model, &init, two.clone());
    assert_eq!(stats.iterations, 2);
    assert!(stats.loss.is_finite());
    assert!(
        stats.clip_fraction > 0.0,
        "no token clipped on the second update"
    );

    // The same two updates with a clip range nothing reaches.
    let unclipped_config = GrpoConfig {
        epsilon_low: 1e3,
        epsilon_high: 1e3,
        ..two
    };
    let (stats, unclipped) = train_batch(&mut model, &init, unclipped_config);
    assert_eq!(stats.clip_fraction, 0.0);
    let diff = max_abs_diff(&clipped, &unclipped);
    assert!(
        diff > 1e-6,
        "clipping did not change the update (diff {diff})"
    );

    // GSPO clips whole sequences once the policy moves.
    let gspo = GrpoConfig {
        num_iterations: 2,
        ..GrpoConfig::default().for_gspo()
    };
    let (stats, _) = train_batch(&mut model, &init, gspo);
    assert!(stats.clip_fraction > 0.0, "GSPO never clipped");
}

// ---------------------------------------------------------------------------
// 8. The loop learns
// ---------------------------------------------------------------------------

/// A word-level tokenizer over `w0`..`w62` and `</s>` (id 63), the
/// vocabulary of [`small_policy`].
fn word_tokenizer() -> pmetal_data::Tokenizer {
    let mut vocab = serde_json::Map::new();
    for i in 0..63 {
        vocab.insert(format!("w{i}"), serde_json::json!(i));
    }
    vocab.insert("</s>".into(), serde_json::json!(63));
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "pre_tokenizer": {"type": "Whitespace"},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"}
    });
    pmetal_data::Tokenizer::from_bytes(tokenizer.to_string().as_bytes()).unwrap()
}

/// Reward 1 for a completion that is one of the words `w0`..`w7`.
struct InTargetSet;
impl RewardFunction for InTargetSet {
    fn compute(
        &self,
        _: &[String],
        completions: &[String],
        _: Option<&[Vec<Array>]>,
    ) -> GrpoResult<Vec<f64>> {
        Ok(completions
            .iter()
            .map(|c| {
                let hit = c
                    .split_whitespace()
                    .next()
                    .and_then(|w| w.strip_prefix('w'))
                    .and_then(|n| n.parse::<u32>().ok())
                    .is_some_and(|n| n < 8);
                f64::from(hit)
            })
            .collect())
    }
    fn name(&self) -> &str {
        "in_target_set"
    }
}

/// The policy's probability that its first completion token is one of
/// `w0`..`w7` after `prompt`: the expected reward of [`InTargetSet`] for
/// one-token completions, exactly.
fn expected_reward(model: &mut pmetal_lora::AdaptedModel, prompt: &[u32]) -> f64 {
    let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    let input = Array::from_slice(&ids, &[1, ids.len() as i32]);
    let logits = model.forward(&input, None).unwrap();
    let last = logits
        .slice(&[0, ids.len() as i32 - 1, 0], &[1, ids.len() as i32, 64])
        .as_dtype(pmetal_runtime::dtype::F32);
    let row = values(&last);
    let max = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let z: f64 = row.iter().map(|&x| (x as f64 - max).exp()).sum();
    row[..8]
        .iter()
        .map(|&x| (x as f64 - max).exp())
        .sum::<f64>()
        / z
}

/// One `run` over a single prompt, `epochs` times, rewarded for sampling
/// a word of the target set. Returns the expected reward before and after.
fn learn_the_target_set(
    config: GrpoConfig,
    epochs: usize,
    reward: Box<dyn RewardFunction>,
) -> (f64, f64) {
    pmetal_runtime::compat::random::seed(11);
    let mut model = small_policy();
    let prompt = vec![1u32, 2, 3];
    let before = expected_reward(&mut model, &prompt);

    let training = pmetal_core::TrainingConfig::builder()
        .learning_rate(0.05)
        .num_epochs(epochs)
        .warmup_steps(0)
        .lr_scheduler(pmetal_core::LrSchedulerType::Constant)
        .weight_decay(0.0)
        .build();
    let mut trainer = GrpoTrainer::new(config, training).unwrap();
    let mut optimizer = crate::TrainOptimizer::from_config(&trainer.training_config);
    let mut combined = CombinedReward::new();
    combined.functions.push((reward, 1.0));
    trainer
        .run(
            &mut model,
            None::<&mut pmetal_models::DynamicModel>,
            &word_tokenizer(),
            &[GrpoPrompt::new(prompt.clone())],
            &combined,
            &mut optimizer,
            |opt: &mut crate::TrainOptimizer, lr| opt.set_lr(lr),
        )
        .unwrap();
    pmetal_runtime::check_unobserved_error().unwrap();
    (before, expected_reward(&mut model, &prompt))
}

fn one_token_config() -> GrpoConfig {
    GrpoConfig::builder()
        .num_generations(16)
        .max_completion_length(1)
        .max_prompt_length(8)
        .seed(5)
        .build()
}

/// The point of the whole loop: sampling, scoring, advantages and the
/// update move the policy toward what the reward pays for. Each variant of
/// the objective raises the expected reward of a toy task, from 1/8 to well
/// above it; a constant reward (zero advantages) moves nothing.
#[test]
#[serial]
fn every_loss_variant_raises_the_expected_reward() {
    for preset in ["dapo", "grpo", "dr_grpo", "gspo"] {
        let mut config = one_token_config().with_loss_preset(preset).unwrap();
        config.num_iterations = if preset == "gspo" { 2 } else { 1 };
        let (before, after) = learn_the_target_set(config, 40, Box::new(InTargetSet));
        println!("{preset}: expected reward {before:.3} -> {after:.3}");
        assert!(
            after > before + 0.15,
            "{preset}: expected reward {before:.3} -> {after:.3}"
        );
    }
}

/// A batch takes `num_iterations` optimizer steps, so the step count
/// steps over multiples of `save_steps`; a checkpoint is due once that many
/// steps have passed since the last one.
#[test]
#[serial]
fn periodic_checkpoints_follow_the_steps_taken_not_their_multiples() {
    let dir = tempfile::tempdir().unwrap();
    let model = small_policy();
    let training = pmetal_core::TrainingConfig::builder().save_steps(5).build();
    let mut trainer = GrpoTrainer::new(GrpoConfig::default(), training).unwrap();
    trainer.set_checkpoint_manager(
        crate::CheckpointManager::new(dir.path())
            .unwrap()
            .with_max_checkpoints(10),
    );
    // Three steps a batch: 3, 6, 9, 12, 15, 18.
    for batch in 1..=6 {
        trainer.step = 3 * batch;
        trainer.maybe_save_checkpoint(&model, 1.0, false).unwrap();
    }
    let saved: Vec<usize> = trainer
        .checkpoint_manager
        .as_ref()
        .unwrap()
        .list_checkpoints()
        .unwrap()
        .into_iter()
        .map(|(step, _)| step)
        .collect();
    // Every 5 steps once passed: at 6 (≥5), 12 (≥11), 18 (≥17). The
    // old `step % 5 == 0` test fired only at 15.
    assert_eq!(saved, vec![6, 12, 18]);
}

#[test]
#[serial]
fn a_constant_reward_trains_nothing() {
    struct Constant;
    impl RewardFunction for Constant {
        fn compute(
            &self,
            _: &[String],
            completions: &[String],
            _: Option<&[Vec<Array>]>,
        ) -> GrpoResult<Vec<f64>> {
            Ok(vec![0.5; completions.len()])
        }
        fn name(&self) -> &str {
            "constant"
        }
    }
    let (before, after) = learn_the_target_set(one_token_config(), 5, Box::new(Constant));
    assert!((after - before).abs() < 1e-6, "{before} -> {after}");
}

#[test]
#[serial]
fn multiturn_observation_mask_zeroes_gradient_on_masked_tokens() {
    let mut model = small_policy();
    let config = GrpoConfig {
        num_generations: 2,
        beta: 0.0,
        ..Default::default()
    };
    let mut trainer = GrpoTrainer::new(config, TrainingConfig::default()).unwrap();
    let mut optimizer = pmetal_runtime::compat::optimizers::AdamWBuilder::new(1e-3)
        .weight_decay(0.0)
        .build()
        .unwrap();

    // Snapshot initial trainable weights.
    let before: Vec<f32> = {
        let flat =
            pmetal_runtime::compat::module::ModuleParametersExt::flatten_trainable_params(&model);
        let first = flat.values().next().unwrap().clone();
        first.eval();
        first.as_slice::<f32>().to_vec()
    };

    // Two trajectories with different rewards (non-zero advantages!),
    // where EVERY token is an environment observation (`loss_mask = false`).
    // Policy gradients must be identically zero.
    let trajs = vec![
        crate::rollout::MultiTurnTrajectory {
            prompt_ids: vec![1, 2],
            completion_ids: vec![3, 4, 5],
            loss_mask: vec![false, false, false],
            reward: 1.0,
            turns: 1,
            stopped_by_length: false,
        },
        crate::rollout::MultiTurnTrajectory {
            prompt_ids: vec![1, 2],
            completion_ids: vec![6, 7, 8],
            loss_mask: vec![false, false, false],
            reward: 0.0,
            turns: 1,
            stopped_by_length: false,
        },
    ];
    let group = CompletionGroup::from_multiturn_trajectories(vec![1, 2], trajs);
    let stats = trainer
        .train_step::<_, pmetal_models::DynamicModel, _>(
            &mut model,
            None,
            &[group],
            &mut optimizer,
            &mut |_, _| {},
        )
        .unwrap();
    assert!(
        stats.loss.abs() < 1e-6,
        "masked loss should be 0, got {}",
        stats.loss
    );

    let after: Vec<f32> = {
        let flat =
            pmetal_runtime::compat::module::ModuleParametersExt::flatten_trainable_params(&model);
        let first = flat.values().next().unwrap().clone();
        first.eval();
        first.as_slice::<f32>().to_vec()
    };
    assert_eq!(
        before, after,
        "masked observation tokens must not update weights"
    );
}

#[test]
#[serial]
fn cce_grpo_logps_match_full_logits_and_train_adapter() {
    let mut model = small_policy();
    let input_ids = Array::from_slice(&[1i32, 2, 3, 4, 5, 2, 4, 6, 8, 9], &[2, 5]);
    let labels = Array::from_slice(&[-100i32, -100, 3, 4, 5, -100, -100, 6, 8, -100], &[2, 5]);

    let trainer = make_trainer(GrpoConfig {
        temperature: 0.7,
        ..GrpoConfig::default()
    });
    let logits = model.forward(&input_ids, None).unwrap();
    let (want_lp, want_mask) = trainer
        .compute_per_token_logps(&logits, &labels, Some(0.7))
        .unwrap();
    let (got_lp, got_mask) =
        GrpoTrainer::compute_policy_logps_cce(&mut model, &input_ids, &labels, Some(0.7))
            .unwrap()
            .expect("small_policy exposes lm_head and forward_hidden");

    want_lp.eval();
    want_mask.eval();
    got_lp.eval();
    got_mask.eval();

    let diff = want_lp.subtract(&got_lp).abs().max(None).item_f32();
    let mask_diff = want_mask.subtract(&got_mask).abs().max(None).item_f32();
    assert!(diff <= 1e-4, "CCE vs full logps max_diff={diff}");
    assert!(mask_diff <= 1e-6, "CCE mask diff={mask_diff}");

    // End-to-end GRPO update via CCE path updates adapter weights.
    let mut opt_trainer = make_trainer(GrpoConfig {
        num_generations: 2,
        beta: 0.1,
        temperature: 0.7,
        ..GrpoConfig::default()
    });
    let mut optimizer = pmetal_runtime::compat::optimizers::AdamWBuilder::new(1e-2)
        .weight_decay(0.0)
        .build()
        .unwrap();
    let before: Vec<f32> = {
        let flat =
            pmetal_runtime::compat::module::ModuleParametersExt::flatten_trainable_params(&model);
        flat.values()
            .flat_map(|w| {
                w.eval();
                w.as_slice::<f32>().to_vec()
            })
            .collect()
    };
    let group = CompletionGroup {
        prompt_ids: vec![1, 2],
        completion_ids: vec![vec![3, 4, 5], vec![6, 7, 8]],
        rewards: vec![1.0, 0.0],
        stopped_by_length: vec![false, false],
        completion_masks: None,
        pixel_values: None,
    };
    let stats = opt_trainer
        .train_step::<_, pmetal_models::DynamicModel, _>(
            &mut model,
            None,
            &[group],
            &mut optimizer,
            &mut |_, _| {},
        )
        .unwrap();
    assert!(stats.loss.is_finite());
    let after: Vec<f32> = {
        let flat =
            pmetal_runtime::compat::module::ModuleParametersExt::flatten_trainable_params(&model);
        flat.values()
            .flat_map(|w| {
                w.eval();
                w.as_slice::<f32>().to_vec()
            })
            .collect()
    };
    assert_ne!(before, after, "CCE GRPO step must update adapter weights");
}

#[test]
#[serial]
fn run_multiturn_trains_policy_with_mock_environment() {
    struct MockToolEnv {
        traj_idx: usize,
        turn_calls: usize,
    }

    impl crate::rollout::RolloutEnvironment for MockToolEnv {
        fn reset(&mut self, trajectory_index: usize) -> std::result::Result<(), Exception> {
            self.traj_idx = trajectory_index;
            Ok(())
        }

        fn step(
            &mut self,
            turn: usize,
            _assistant_tokens: &[u32],
        ) -> std::result::Result<crate::rollout::EnvStep, Exception> {
            self.turn_calls += 1;
            if turn == 0 {
                Ok(crate::rollout::EnvStep::Continue {
                    observation_tokens: vec![10, 11],
                })
            } else {
                let reward = if self.traj_idx.is_multiple_of(2) {
                    1.0
                } else {
                    0.0
                };
                Ok(crate::rollout::EnvStep::Done { reward })
            }
        }
    }

    pmetal_runtime::compat::random::seed(19);
    let mut model = small_policy();
    let tokenizer = word_tokenizer();
    let prompts = vec![GrpoPrompt::new(vec![1u32, 2, 3])];

    let grpo_config = GrpoConfig::builder()
        .num_generations(2)
        .max_prompt_length(8)
        .max_completion_length(16)
        .beta(0.05)
        .temperature(0.7)
        .build();
    let training_config = pmetal_core::TrainingConfig::builder()
        .learning_rate(1e-2)
        .num_epochs(1)
        .warmup_steps(0)
        .lr_scheduler(pmetal_core::LrSchedulerType::Constant)
        .weight_decay(0.0)
        .build();
    let mut trainer = GrpoTrainer::new(grpo_config, training_config).unwrap();
    let mut optimizer = crate::TrainOptimizer::from_config(&trainer.training_config);

    let before: Vec<f32> = {
        let flat =
            pmetal_runtime::compat::module::ModuleParametersExt::flatten_trainable_params(&model);
        flat.values()
            .flat_map(|w| {
                w.eval();
                w.as_slice::<f32>().to_vec()
            })
            .collect()
    };

    let mut env = MockToolEnv {
        traj_idx: 0,
        turn_calls: 0,
    };
    trainer
        .run_multiturn(
            &mut model,
            None::<&mut pmetal_models::DynamicModel>,
            &tokenizer,
            &prompts,
            &mut env,
            2,
            2,
            &mut optimizer,
            |opt: &mut crate::TrainOptimizer, lr| opt.set_lr(lr),
        )
        .unwrap();

    assert_eq!(trainer.step, 1);
    assert_eq!(env.turn_calls, 4);

    let after: Vec<f32> = {
        let flat =
            pmetal_runtime::compat::module::ModuleParametersExt::flatten_trainable_params(&model);
        flat.values()
            .flat_map(|w| {
                w.eval();
                w.as_slice::<f32>().to_vec()
            })
            .collect()
    };
    assert_ne!(before, after, "run_multiturn must update trainable weights");
}

#[test]
#[serial]
fn ref_model_uses_cce_logps_and_trains_policy() {
    pmetal_runtime::compat::random::seed(41);
    let mut policy = small_policy();
    let ref_cfg = pmetal_models::architectures::llama::LlamaConfig {
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        max_position_embeddings: 128,
        ..Default::default()
    };
    let mut ref_model =
        pmetal_models::DynamicModel::from_config(&serde_json::to_string(&ref_cfg).unwrap())
            .unwrap();
    let mut trainer = make_trainer(GrpoConfig {
        num_generations: 2,
        beta: 0.1,
        temperature: 0.7,
        ..GrpoConfig::default()
    });
    let mut optimizer = crate::TrainOptimizer::from_config(&trainer.training_config);

    let group = CompletionGroup {
        prompt_ids: vec![1, 2],
        completion_ids: vec![vec![3, 4, 5], vec![6, 7, 8]],
        rewards: vec![1.0, 0.0],
        stopped_by_length: vec![false, false],
        completion_masks: None,
        pixel_values: None,
    };
    let snapshot = |m: &pmetal_lora::AdaptedModel| -> Vec<f32> {
        let flat = pmetal_runtime::compat::module::ModuleParametersExt::flatten_trainable_params(m);
        flat.values()
            .flat_map(|w| {
                w.eval();
                w.as_slice::<f32>().to_vec()
            })
            .collect()
    };
    let before = snapshot(&policy);
    let stats = trainer
        .train_step(
            &mut policy,
            Some(&mut ref_model),
            &[group],
            &mut optimizer,
            &mut |_, _| {},
        )
        .unwrap();
    let after = snapshot(&policy);
    assert!(stats.loss.is_finite());
    assert!(stats.kl.is_finite());
    assert_eq!(trainer.step, 1);
    assert_ne!(before, after, "GRPO step must update policy weights");
}

#[test]
#[serial]
fn grpo_vlm_calls_multimodal_ref_and_teacher_and_default_refuses_images() {
    use crate::rlkd::TeacherModel;
    use pmetal_runtime::compat::module::{Module, ModuleParameters};
    use std::cell::Cell;

    // 1. Default ReferenceLogpsModel and TeacherModel impls must refuse pixel_values.
    #[derive(Debug)]
    struct TextOnlyRef {
        vocab: i32,
    }
    impl ModuleParameters for TextOnlyRef {
        fn num_parameters(&self) -> usize {
            0
        }
        fn parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
            Default::default()
        }
        fn parameters_mut(&mut self) -> pmetal_runtime::compat::ModuleParamMut<'_> {
            Default::default()
        }
        fn trainable_parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
            Default::default()
        }
    }
    impl Module<Array> for TextOnlyRef {
        type Error = Exception;
        type Output = Array;
        fn forward(&mut self, input: Array) -> std::result::Result<Array, Exception> {
            Ok(Array::zeros_f32(&[input.dim(0), input.dim(1), self.vocab]))
        }
        fn training_mode(&mut self, _: bool) {}
    }
    impl ReferenceLogpsModel for TextOnlyRef {}

    struct TextOnlyTeacher {
        vocab: i32,
    }
    impl crate::rlkd::TeacherModel for TextOnlyTeacher {
        fn forward_teacher(&mut self, input_ids: &Array) -> std::result::Result<Array, Exception> {
            Ok(Array::zeros_f32(&[
                input_ids.dim(0),
                input_ids.dim(1),
                self.vocab,
            ]))
        }
    }

    let ids = Array::from_i32_slice_shaped(&[1, 2, 3], &[1, 3]);
    let img = Array::ones_f32(&[1, 3, 2, 2]);
    assert!(
        TextOnlyRef { vocab: 64 }
            .forward_with_images(&ids, Some(&img))
            .is_err(),
        "default ReferenceLogpsModel::forward_with_images must refuse images"
    );
    assert!(
        TextOnlyTeacher { vocab: 64 }
            .forward_teacher_with_images(&ids, Some(&img))
            .is_err(),
        "default TeacherModel::forward_teacher_with_images must refuse images"
    );

    // 2. Vision-aware ref_model and teacher receive pixel_values and affect KL / distill_loss.
    #[derive(Debug)]
    struct VisionRef {
        vocab: i32,
        image_calls: Cell<usize>,
    }
    impl ModuleParameters for VisionRef {
        fn num_parameters(&self) -> usize {
            0
        }
        fn parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
            Default::default()
        }
        fn parameters_mut(&mut self) -> pmetal_runtime::compat::ModuleParamMut<'_> {
            Default::default()
        }
        fn trainable_parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
            Default::default()
        }
    }
    impl Module<Array> for VisionRef {
        type Error = Exception;
        type Output = Array;
        fn forward(&mut self, input: Array) -> std::result::Result<Array, Exception> {
            Ok(Array::zeros_f32(&[input.dim(0), input.dim(1), self.vocab]))
        }
        fn training_mode(&mut self, _: bool) {}
    }
    impl ReferenceLogpsModel for VisionRef {
        fn forward_with_images(
            &mut self,
            input_ids: &Array,
            pixel_values: Option<&Array>,
        ) -> std::result::Result<Array, Exception> {
            let pixels = pixel_values.expect("expected pixel_values");
            self.image_calls.set(self.image_calls.get() + 1);
            let mean = pixels.mean(None);
            let base = Array::zeros_f32(&[input_ids.dim(0), input_ids.dim(1), self.vocab]);
            // Skew token 0 logit by image mean so different images yield distinct ref log-probs.
            let mut bump = vec![0.0_f32; self.vocab as usize];
            bump[3] = 1.0;
            let bump_arr = Array::from_f32_slice(&bump, &[1, 1, self.vocab]).multiply(&mean);
            Ok(base.add(&bump_arr))
        }
    }

    struct VisionTeacher {
        vocab: i32,
        image_calls: Cell<usize>,
    }
    impl crate::rlkd::TeacherModel for VisionTeacher {
        fn forward_teacher(&mut self, _input_ids: &Array) -> std::result::Result<Array, Exception> {
            panic!("text-only forward_teacher must not be called when pixel_values is Some");
        }
        fn forward_teacher_with_images(
            &mut self,
            input_ids: &Array,
            pixel_values: Option<&Array>,
        ) -> std::result::Result<Array, Exception> {
            let pixels = pixel_values.expect("expected pixel_values");
            self.image_calls.set(self.image_calls.get() + 1);
            let mean = pixels.mean(None);
            let base = Array::zeros_f32(&[input_ids.dim(0), input_ids.dim(1), self.vocab]);
            let mut bump = vec![0.0_f32; self.vocab as usize];
            bump[4] = 1.0;
            let bump_arr = Array::from_f32_slice(&bump, &[1, 1, self.vocab]).multiply(&mean);
            Ok(base.add(&bump_arr))
        }
    }

    struct VlmPolicySpy(pmetal_lora::AdaptedModel);
    impl ModuleParameters for VlmPolicySpy {
        fn num_parameters(&self) -> usize {
            self.0.num_parameters()
        }
        fn parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
            self.0.parameters()
        }
        fn parameters_mut(&mut self) -> pmetal_runtime::compat::ModuleParamMut<'_> {
            self.0.parameters_mut()
        }
        fn trainable_parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
            self.0.trainable_parameters()
        }
    }
    impl TrainableModel for VlmPolicySpy {
        fn forward(
            &mut self,
            input_ids: &Array,
            mask: Option<&Array>,
        ) -> std::result::Result<Array, pmetal_lora::LoraError> {
            TrainableModel::forward(&mut self.0, input_ids, mask)
        }
        fn forward_with_images(
            &mut self,
            input_ids: &Array,
            mask: Option<&Array>,
            _pixel_values: Option<&Array>,
        ) -> std::result::Result<Array, pmetal_lora::LoraError> {
            TrainableModel::forward(&mut self.0, input_ids, mask)
        }
        fn num_trainable_params(&self) -> usize {
            self.0.num_trainable_params()
        }
        fn lora_parameters(&self) -> FlattenedModuleParam {
            self.0.lora_parameters()
        }
        fn set_lora_parameters(&mut self, params: &FlattenedModuleParam) {
            self.0.set_lora_parameters(params)
        }
        fn save_lora_weights(
            &self,
            path: impl AsRef<std::path::Path>,
        ) -> std::result::Result<(), pmetal_lora::LoraError> {
            self.0.save_lora_weights(path)
        }
        fn load_lora_weights(
            &mut self,
            path: impl AsRef<std::path::Path>,
        ) -> std::result::Result<(), pmetal_lora::LoraError> {
            self.0.load_lora_weights(path)
        }
    }

    let run_with_pixel_val = |val: f32| -> GrpoIterationStats {
        let mut policy = VlmPolicySpy(small_policy());
        let mut ref_model = VisionRef {
            vocab: 64,
            image_calls: Cell::new(0),
        };
        let mut teacher_model = VisionTeacher {
            vocab: 64,
            image_calls: Cell::new(0),
        };
        let mut term = TeacherTerm::new(&mut teacher_model, |_, _| 0.5, 1.0, false);
        let mut trainer = make_trainer(GrpoConfig {
            num_generations: 2,
            beta: 0.2,
            vlm_mode: true,
            ..GrpoConfig::default()
        });
        let mut optimizer = crate::TrainOptimizer::from_config(&trainer.training_config);
        let group = CompletionGroup {
            prompt_ids: vec![1, 2],
            completion_ids: vec![vec![3, 4], vec![4, 5]],
            rewards: vec![1.0, 0.0],
            stopped_by_length: vec![false, false],
            completion_masks: None,
            pixel_values: Some(vec![Array::full(
                &[1, 3, 2, 2],
                val,
                pmetal_runtime::compat::Dtype::Float32,
            )]),
        };
        let stats = trainer
            .train_step_with_teacher(
                &mut policy,
                Some(&mut ref_model),
                &[group],
                &mut optimizer,
                &mut |_, _| {},
                &mut term,
            )
            .unwrap();
        drop(term);
        assert_eq!(ref_model.image_calls.get(), 1);
        assert_eq!(teacher_model.image_calls.get(), 1);
        stats
    };

    let s0 = run_with_pixel_val(0.0);
    let s1 = run_with_pixel_val(5.0);
    assert!(
        (s0.kl - s1.kl).abs() > 1e-4,
        "expected KL to depend on pixel_values: {} vs {}",
        s0.kl,
        s1.kl
    );
    assert!(
        (s0.distill_loss - s1.distill_loss).abs() > 1e-4,
        "expected distill_loss to depend on pixel_values: {} vs {}",
        s0.distill_loss,
        s1.distill_loss
    );
}
