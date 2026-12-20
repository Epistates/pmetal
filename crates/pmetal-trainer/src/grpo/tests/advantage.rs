use super::super::*;
use super::make_trainer;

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
