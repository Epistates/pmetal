//! Fused image/diffusion compiled ops (`fused_gelu_erf`, `fused_adaln_modulate`, `fused_gated_residual`).

use pmetal_runtime::compat::{Array, Dtype, nn};

#[test]
fn fused_gelu_erf_preserves_bf16_dtype_and_matches_reference() {
    let vals = [-3.0f32, -1.5, -0.25, 0.0, 0.5, 1.25, 2.75, 4.0];
    let x_f32 = Array::from_f32_slice(&vals, &[2, 4]);
    let ref_f32 = nn::gelu_erf(&x_f32);
    let fused_f32 = x_f32.fused_gelu_erf();
    ref_f32.eval();
    fused_f32.eval();
    assert_eq!(fused_f32.dtype(), Dtype::Float32);
    for (&r, &g) in ref_f32
        .as_slice::<f32>()
        .iter()
        .zip(fused_f32.as_slice::<f32>().iter())
    {
        assert!((r - g).abs() < 1e-5, "f32 mismatch: ref={r}, got={g}");
    }

    let x_bf16 = x_f32.as_dtype(Dtype::Bfloat16.as_i32());
    let fused_bf16 = x_bf16.fused_gelu_erf();
    fused_bf16.eval();
    assert_eq!(fused_bf16.dtype(), Dtype::Bfloat16);
    let fused_bf16_as_f32 = fused_bf16.as_dtype(Dtype::Float32.as_i32());
    let ref_bf16 = nn::gelu_erf(&x_bf16.as_dtype(Dtype::Float32.as_i32()));
    ref_bf16.eval();
    fused_bf16_as_f32.eval();
    for (&r, &g) in ref_bf16
        .as_slice::<f32>()
        .iter()
        .zip(fused_bf16_as_f32.as_slice::<f32>().iter())
    {
        assert!((r - g).abs() < 2e-2, "bf16 mismatch: ref={r}, got={g}");
    }
}

#[test]
fn fused_adaln_and_gated_residual_match_unfused() {
    let x = Array::from_f32_slice(
        &[
            1.0, -2.0, 0.5, 0.25, 3.0, -1.0, 2.0, -0.5, 0.1, 0.2, -0.3, 0.4, -1.5, 2.5, 0.0, 1.0,
        ],
        &[1, 4, 4],
    );
    let shift = Array::from_f32_slice(&[0.1, -0.2, 0.3, -0.4], &[1, 1, 4]);
    let scale = Array::from_f32_slice(&[0.5, -0.25, 0.125, 1.0], &[1, 1, 4]);
    let gate = Array::from_f32_slice(&[0.2, 0.8, -0.5, 1.5], &[1, 1, 4]);
    let branch = Array::from_f32_slice(
        &[
            0.5, 0.25, -0.5, 1.0, -1.0, 0.0, 0.75, -0.25, 0.2, -0.4, 0.6, -0.8, 1.2, 0.4, -0.6, 0.3,
        ],
        &[1, 4, 4],
    )
    .as_dtype(Dtype::Bfloat16.as_i32());
    let bias = Array::from_f32_slice(&[0.05, -0.05, 0.1, -0.1], &[1, 1, 4]);

    let eps = 1e-5;
    let ref_adaln = x
        .layer_norm(None, None, eps)
        .multiply(&scale.add(&Array::from_f32(1.0)))
        .add(&shift)
        .as_dtype(Dtype::Bfloat16.as_i32())
        .as_dtype(Dtype::Float32.as_i32());
    let fused_adaln = x.fused_adaln_modulate(&shift, &scale, eps, Dtype::Bfloat16);
    assert_eq!(fused_adaln.dtype(), Dtype::Bfloat16);
    let fused_adaln_f32 = fused_adaln.as_dtype(Dtype::Float32.as_i32());
    ref_adaln.eval();
    fused_adaln_f32.eval();
    for (&r, &g) in ref_adaln
        .as_slice::<f32>()
        .iter()
        .zip(fused_adaln_f32.as_slice::<f32>().iter())
    {
        assert!((r - g).abs() < 2e-2, "adaln mismatch: ref={r}, got={g}");
    }

    // Shapeless check: also run with different shape [1, 6, 4] and compare against reference
    let x2 = Array::from_f32_slice(&[0.3f32; 24], &[1, 6, 4]);
    let ref_adaln2 = x2
        .layer_norm(None, None, eps)
        .multiply(&scale.add(&Array::from_f32(1.0)))
        .add(&shift);
    let fused_adaln2 = x2.fused_adaln_modulate(&shift, &scale, eps, Dtype::Float32);
    ref_adaln2.eval();
    fused_adaln2.eval();
    assert_eq!(fused_adaln2.shape(), &[1, 6, 4]);
    for (&r, &g) in ref_adaln2
        .as_slice::<f32>()
        .iter()
        .zip(fused_adaln2.as_slice::<f32>().iter())
    {
        assert!(
            (r - g).abs() < 1e-4,
            "shapeless adaln mismatch: ref={r}, got={g}"
        );
    }

    let ref_res_bias = x
        .add(&gate.multiply(&branch.as_dtype(Dtype::Float32.as_i32())))
        .add(&bias);
    let fused_res_bias = x.fused_gated_residual(&gate, &branch, Some(&bias));
    ref_res_bias.eval();
    fused_res_bias.eval();
    for (&r, &g) in ref_res_bias
        .as_slice::<f32>()
        .iter()
        .zip(fused_res_bias.as_slice::<f32>().iter())
    {
        assert!(
            (r - g).abs() < 1e-5,
            "residual+bias mismatch: ref={r}, got={g}"
        );
    }

    let ref_res = x.add(&gate.multiply(&branch.as_dtype(Dtype::Float32.as_i32())));
    let fused_res = x.fused_gated_residual(&gate, &branch, None);
    ref_res.eval();
    fused_res.eval();
    for (&r, &g) in ref_res
        .as_slice::<f32>()
        .iter()
        .zip(fused_res.as_slice::<f32>().iter())
    {
        assert!((r - g).abs() < 1e-5, "residual mismatch: ref={r}, got={g}");
    }
}
