use super::super::*;
use super::make_trainer;
use pmetal_runtime::compat::Array;
use serial_test::serial;

// ---------------------------------------------------------------------------
// 4. compute_grpo_loss
// ---------------------------------------------------------------------------

fn arr(v: &[f32], shape: &[i32]) -> Array {
    Array::from_slice(v, shape)
}

pub(super) fn scalar(a: &Array) -> f32 {
    a.eval();
    pmetal_runtime::check_unobserved_error().expect("bridge op failed");
    a.item_f32()
}

pub(super) fn values(a: &Array) -> Vec<f32> {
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
