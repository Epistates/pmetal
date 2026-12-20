// Unit tests for GRPO trainer.

use super::*;
use pmetal_runtime::compat::Array;
use serial_test::serial;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build a GrpoTrainer with a minimal config, overriding fields as needed.
fn make_trainer(config: GrpoConfig) -> GrpoTrainer {
    GrpoTrainer::new(config, pmetal_core::TrainingConfig::default()).unwrap()
}

// ---------------------------------------------------------------------------
// 1. compute_advantages — whitened
// ---------------------------------------------------------------------------

/// Group 1: rewards=[1,2,3,4], mean=2.5, std=sqrt(5/3)≈1.291
/// Group 2: rewards=[10,10,10,10], mean=10.0, std≈0 → all advantages ≈ 0
#[test]
fn test_compute_advantages_whitened() {
    let trainer = make_trainer(GrpoConfig {
        whiten_advantages: true,
        ..GrpoConfig::default()
    });

    let rewards = [1.0, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 10.0];
    let advantages = trainer.compute_advantages(&rewards, 2).unwrap();

    assert_eq!(advantages.len(), 8);

    // Group 1 — values should be non-zero (distinct rewards)
    let g1 = &advantages[0..4];
    let g1_max_abs = g1.iter().cloned().fold(0.0_f64, f64::max);
    assert!(
        g1_max_abs > 0.1,
        "group 1 advantages should be non-zero; got {g1:?}"
    );

    // The whitened advantages for group 1 should sum to ~0
    let g1_sum: f64 = g1.iter().sum();
    assert!(
        g1_sum.abs() < 1e-10,
        "whitened advantages should sum to 0; got {g1_sum}"
    );

    // Verify ordering preserved: reward 4 should yield the highest advantage
    assert!(
        g1[3] > g1[2] && g1[2] > g1[1] && g1[1] > g1[0],
        "advantages should be monotone with rewards; got {g1:?}"
    );

    // Group 2 — all same reward → variance ≈ 0 → clamped by 1e-4 floor
    // The advantages will be (10 - 10) / std ≈ 0 / 1e-4 = 0
    let g2 = &advantages[4..8];
    for (i, &adv) in g2.iter().enumerate() {
        assert!(
            adv.abs() < 1e-9,
            "group 2 advantage[{i}] should be ~0; got {adv}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. compute_advantages — unwhitened
// ---------------------------------------------------------------------------

#[test]
fn test_compute_advantages_unwhitened() {
    let trainer = make_trainer(GrpoConfig {
        whiten_advantages: false,
        ..GrpoConfig::default()
    });

    let rewards = [1.0, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 10.0];
    let advantages = trainer.compute_advantages(&rewards, 2).unwrap();

    assert_eq!(advantages.len(), 8);

    // Group 1: mean = 2.5 → advantages = [-1.5, -0.5, 0.5, 1.5]
    let g1 = &advantages[0..4];
    let expected_g1 = [-1.5_f64, -0.5, 0.5, 1.5];
    for (i, (&got, &exp)) in g1.iter().zip(expected_g1.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-12,
            "g1[{i}]: expected {exp}, got {got}"
        );
    }

    // Group 2: mean = 10.0 → all advantages = 0.0
    let g2 = &advantages[4..8];
    for (i, &adv) in g2.iter().enumerate() {
        assert!(adv.abs() < 1e-12, "g2[{i}]: expected 0.0, got {adv}");
    }
}

// ---------------------------------------------------------------------------
// 3. compute_advantages — error cases
// ---------------------------------------------------------------------------

#[test]
fn test_compute_advantages_errors() {
    let trainer = make_trainer(GrpoConfig::default());

    // num_prompts = 0 → Config error
    let err = trainer.compute_advantages(&[1.0, 2.0], 0).unwrap_err();
    assert!(
        matches!(err, GrpoError::Config(_)),
        "expected Config error for num_prompts=0, got {err:?}"
    );

    // rewards.len() not divisible by num_prompts
    let err = trainer.compute_advantages(&[1.0, 2.0, 3.0], 2).unwrap_err();
    assert!(
        matches!(err, GrpoError::Config(_)),
        "expected Config error for indivisible len, got {err:?}"
    );

    // Empty rewards with num_prompts=1 → group size 0 → Config error
    let err = trainer.compute_advantages(&[], 1).unwrap_err();
    assert!(
        matches!(err, GrpoError::Config(_)),
        "expected Config error for empty rewards, got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// 4. compute_grpo_loss
// ---------------------------------------------------------------------------

fn arr(v: &[f32], shape: &[i32]) -> Array {
    Array::from_slice(v, shape)
}

fn scalar(a: &Array) -> f32 {
    a.eval();
    pmetal_runtime::check_unobserved_error().expect("bridge op failed");
    a.item_f32()
}

fn values(a: &Array) -> Vec<f32> {
    a.eval();
    pmetal_runtime::check_unobserved_error().expect("bridge op failed");
    a.as_slice::<f32>().to_vec()
}

/// With the current and old log-probs equal the ratio is 1 everywhere,
/// nothing is clipped, and the loss is −A averaged as the loss type says.
#[test]
#[serial]
fn on_policy_the_ratio_is_one_and_nothing_clips() {
    let trainer = make_trainer(GrpoConfig {
        beta: 0.0,
        ..GrpoConfig::default()
    });
    let logps = arr(&[-0.5, -0.5, -0.5, -0.5, -1.0, -1.0, -1.0, -1.0], &[2, 4]);
    let parts = trainer.compute_grpo_loss(
        &logps,
        &logps,
        None,
        &arr(&[1.0, -1.0], &[2]),
        &arr(&[1.0; 8], &[2, 4]),
    );
    assert!(scalar(&parts.total).abs() < 1e-6);
    assert_eq!(scalar(&parts.kl), 0.0);
    assert_eq!(scalar(&parts.clip_fraction), 0.0);
    assert!(values(&parts.ratio).iter().all(|&r| r == 1.0));
}

/// A ratio of e⁵ on a positive advantage is clipped to 1 + ε.
#[test]
#[serial]
fn a_large_token_ratio_is_clipped_at_one_plus_epsilon() {
    let trainer = make_trainer(GrpoConfig {
        beta: 0.0,
        epsilon_low: 0.2,
        epsilon_high: 0.2,
        ..GrpoConfig::default()
    });
    let parts = trainer.compute_grpo_loss(
        &arr(&[-0.1; 8], &[2, 4]),
        &arr(&[-5.1; 8], &[2, 4]),
        None,
        &arr(&[1.0, 1.0], &[2]),
        &arr(&[1.0; 8], &[2, 4]),
    );
    assert!((scalar(&parts.total) + 1.2).abs() < 1e-4);
    assert_eq!(scalar(&parts.clip_fraction), 1.0);
}

/// The reported KL is k3 = exp(ref − π) − (ref − π) − 1 ≥ 0, 0 when they
/// agree; the penalty is that estimator's (K3) or ½(π − ref)² (K2, the
/// default), whose gradient is the reverse KL's, times β.
#[test]
#[serial]
fn the_kl_estimate_is_non_negative_and_zero_at_the_reference() {
    let policy = arr(&[-0.5; 8], &[2, 4]);
    let reference = arr(&[-0.1; 8], &[2, 4]);
    let adv = arr(&[0.0, 0.0], &[2]);
    let mask = arr(&[1.0; 8], &[2, 4]);
    let k3 = 0.4f32.exp() - 0.4 - 1.0;
    let k2 = 0.5 * 0.4f32 * 0.4;
    for (estimator, penalty) in [(KlEstimator::K3, k3), (KlEstimator::K2, k2)] {
        let trainer = make_trainer(GrpoConfig {
            beta: 0.1,
            kl_estimator: estimator,
            ..GrpoConfig::default()
        });
        let parts = trainer.compute_grpo_loss(&policy, &policy, Some(&reference), &adv, &mask);
        assert!((scalar(&parts.kl) - k3).abs() < 1e-6, "{estimator:?}");
        // With zero advantages the loss is β times the estimator.
        assert!(
            (scalar(&parts.total) - 0.1 * penalty).abs() < 1e-6,
            "{estimator:?}"
        );
        let parts = trainer.compute_grpo_loss(&policy, &policy, Some(&policy), &adv, &mask);
        assert!(scalar(&parts.kl).abs() < 1e-6);
        assert!(scalar(&parts.total).abs() < 1e-6);
    }
}

/// Differentiated as a loss, k2 follows the reverse KL's gradient and k3
/// the forward KL's (Shah et al., arXiv 2512.21852). With π a softmax over
/// three tokens and samples drawn from it, the expected gradient of each
/// estimator is checked against the closed-form KL gradients in f64.
#[test]
#[serial]
fn k2_is_the_reverse_kl_gradient_and_k3_the_forward_kl_gradient() {
    let logits = [0.3f64, -0.4, 0.9];
    let ref_logits = [-0.2f64, 0.5, 0.1];
    let log_softmax = |z: &[f64; 3]| {
        let lse = z.iter().map(|x| x.exp()).sum::<f64>().ln();
        z.map(|x| x - lse)
    };
    let (lp, lr) = (log_softmax(&logits), log_softmax(&ref_logits));
    let (p, q) = (lp.map(f64::exp), lr.map(f64::exp));
    // d/dz_j of KL(p‖q) and KL(q‖p), p = softmax(z).
    let kl_rev: f64 = (0..3).map(|i| p[i] * (lp[i] - lr[i])).sum();
    let grad_reverse: Vec<f64> = (0..3).map(|j| p[j] * (lp[j] - lr[j] - kl_rev)).collect();
    let grad_forward: Vec<f64> = (0..3).map(|j| p[j] - q[j]).collect();

    // Expected loss over x ~ p of the estimator at x: one "sequence" of
    // one token per vocabulary entry, weighted by p. Gradient of the
    // weighted sum with the weights held fixed is the on-policy gradient.
    for (estimator, want) in [
        (KlEstimator::K2, &grad_reverse),
        (KlEstimator::K3, &grad_forward),
    ] {
        let trainer = make_trainer(GrpoConfig {
            beta: 1.0,
            kl_estimator: estimator,
            loss_type: GrpoLossType::Dapo,
            ..GrpoConfig::default()
        });
        let z = Array::from_slice(&logits.map(|x| x as f32), &[3]);
        let ref_lp = Array::from_slice(&lr.map(|x| x as f32), &[1, 3]);
        // The mask carries p, which sums to 1: the token-level mean is
        // the expectation over the sampling distribution.
        let weights = Array::from_slice(&p.map(|x| x as f32), &[1, 3]);
        let (_, grads) = nn::value_and_grad_explicit(
            |params: &[Array]| {
                let logps = nn::log_softmax(&params[0].reshape(&[1, 3]), -1);
                trainer
                    .compute_grpo_loss(
                        &logps,
                        &logps.stop_gradient(),
                        Some(&ref_lp),
                        &Array::from_slice(&[0.0f32], &[1]),
                        &weights,
                    )
                    .total
            },
            &[z],
            &[],
        )
        .unwrap();
        let got = values(&grads[0]);
        for j in 0..3 {
            assert!(
                (got[j] as f64 - want[j]).abs() < 1e-5,
                "{estimator:?} d/dz{j}: {} vs {}",
                got[j],
                want[j]
            );
        }
    }
}

/// Two completions of 2 and 4 tokens with advantages +1 and −1, on
/// policy, so each token's loss is −A: −1 −1 for the first, +1 four times
/// for the second.
#[test]
#[serial]
fn each_loss_type_aggregates_as_its_paper_does() {
    let logps = arr(&[-0.5; 8], &[2, 4]);
    let adv = arr(&[1.0, -1.0], &[2]);
    let mask = arr(&[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], &[2, 4]);
    let cases = [
        // GRPO: each sequence over its own length, (−1 + 1) / 2.
        (GrpoLossType::Grpo, 0.0),
        // DAPO: every token alike, (−2 + 4) / 6.
        (GrpoLossType::Dapo, 2.0 / 6.0),
        // Dr. GRPO: over 2 sequences × max_completion_length 4.
        (GrpoLossType::DrGrpo, 2.0 / 8.0),
    ];
    for (loss_type, want) in cases {
        let trainer = make_trainer(GrpoConfig {
            beta: 0.0,
            loss_type,
            max_completion_length: 4,
            ..GrpoConfig::default()
        });
        let parts = trainer.compute_grpo_loss(&logps, &logps, None, &adv, &mask);
        let got = scalar(&parts.total);
        assert!(
            (got - want).abs() < 1e-6,
            "{loss_type:?}: got {got}, want {want}"
        );
    }
}

/// GSPO's ratio is the length-normalized sequence likelihood ratio,
/// exp((log π(o|q) − log π_old(o|q)) / |o|), over completion tokens only.
#[test]
#[serial]
fn the_gspo_ratio_is_the_length_normalized_sequence_ratio() {
    let trainer = make_trainer(GrpoConfig {
        beta: 0.0,
        ..GrpoConfig::default().for_gspo()
    });
    let old = [-1.0f32, -2.0, -0.5, -0.5, -1.5, -1.0, -2.0, -0.7];
    // Per-token log ratios: [0.1, 0.3, 5, 5] (the 5s are masked out) and
    // [0.5, −0.1, 0.2, 0.0].
    let deltas = [0.1f32, 0.3, 5.0, 5.0, 0.5, -0.1, 0.2, 0.0];
    let current: Vec<f32> = old.iter().zip(deltas).map(|(o, d)| o + d).collect();
    let mask = [1.0f32, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let parts = trainer.compute_grpo_loss(
        &arr(&current, &[2, 4]),
        &arr(&old, &[2, 4]),
        None,
        &arr(&[1.0, -1.0], &[2]),
        &arr(&mask, &[2, 4]),
    );

    // By hand, from the sequences' log-likelihoods.
    let seq_ratio = |cur: &[f32], old: &[f32], mask: &[f32]| {
        let n: f32 = mask.iter().sum();
        let lp: f32 = cur.iter().zip(mask).map(|(x, m)| x * m).sum();
        let lp_old: f32 = old.iter().zip(mask).map(|(x, m)| x * m).sum();
        ((lp - lp_old) / n).exp()
    };
    let s0 = seq_ratio(&current[..4], &old[..4], &mask[..4]);
    let s1 = seq_ratio(&current[4..], &old[4..], &mask[4..]);
    assert!((s0 - 0.2f32.exp()).abs() < 1e-6 && (s1 - 0.15f32.exp()).abs() < 1e-6);
    assert_eq!(parts.ratio.shape(), &[2, 1]);
    let ratio = values(&parts.ratio);
    assert!(
        (ratio[0] - s0).abs() < 1e-5 && (ratio[1] - s1).abs() < 1e-5,
        "{ratio:?}"
    );

    // Clip range [1 − 3e-4, 1 + 4e-4]. s₀ > 1 + ε with A > 0 is clipped to
    // 1.0004; s₁ > 1 + ε with A < 0 keeps its (worse) unclipped value.
    // Sequences average as in GRPO: (−1.0004 + s₁) / 2.
    let want = (-(1.0 + 4e-4) + s1) / 2.0;
    assert!((scalar(&parts.total) - want).abs() < 1e-5);
    // The clipped sequence's 2 tokens of the 6.
    assert!((scalar(&parts.clip_fraction) - 2.0 / 6.0).abs() < 1e-6);
}

#[test]
fn loss_presets_set_what_their_papers_describe() {
    let base = GrpoConfig::default();
    assert_eq!(base.loss_type, GrpoLossType::Dapo);
    let dr = base.clone().with_loss_preset("dr_grpo").unwrap();
    assert_eq!(dr.loss_type, GrpoLossType::DrGrpo);
    assert!(!dr.whiten_advantages);
    let gspo = base.clone().with_loss_preset("gspo").unwrap();
    assert_eq!(gspo.importance_sampling, ImportanceSampling::Sequence);
    assert_eq!(gspo.loss_type, GrpoLossType::Grpo);
    assert_eq!((gspo.epsilon_low, gspo.epsilon_high), (3e-4, 4e-4));
    let grpo = base.clone().with_loss_preset("GRPO").unwrap();
    assert_eq!(grpo.loss_type, GrpoLossType::Grpo);
    assert!(base.clone().with_loss_preset("bnpo").is_err());
    let dapo = base.for_dapo();
    assert_eq!((dapo.epsilon_low, dapo.epsilon_high), (0.2, 0.28));
    assert_eq!(dapo.dapo_overlong_penalty, Some(-1.0));
    assert_eq!(GrpoConfig::default().dapo_overlong_penalty, None);
}

// ---------------------------------------------------------------------------
// 7. num_iterations on a model
// ---------------------------------------------------------------------------

pub(super) fn small_policy() -> pmetal_lora::AdaptedModel {
    use pmetal_models::architectures::llama::LlamaConfig;
    let config = LlamaConfig {
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        max_position_embeddings: 128,
        ..Default::default()
    };
    let base =
        pmetal_models::DynamicModel::from_config(&serde_json::to_string(&config).unwrap()).unwrap();
    let lora = pmetal_core::LoraConfig::builder()
        .r(4)
        .alpha(8.0)
        .dropout(0.0)
        .target_modules(vec!["q_proj".into(), "v_proj".into()])
        .build();
    pmetal_lora::AdaptedModel::attach(base, lora).unwrap()
}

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
