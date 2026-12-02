//! End-to-end Quantization-Aware Training (QAT) tests on [`AdaptedModel`].

use pmetal_core::LoraConfig;
use pmetal_lora::{AdaptedModel, FullFineTune, QatConfig, TrainableModel};
use pmetal_models::DynamicModel;
use pmetal_models::architectures::qwen3::{Qwen3Config, Qwen3ForCausalLM};
use pmetal_runtime::compat::{Array, Dtype, nn, random};

fn tiny_qwen3() -> DynamicModel {
    let config = Qwen3Config {
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: 16,
        max_position_embeddings: 64,
        tie_word_embeddings: false,
        ..Default::default()
    };
    DynamicModel::Qwen3(Qwen3ForCausalLM::new(config).expect("tiny qwen3"))
}

#[test]
fn lora_qat_attaches_toggles_and_flows_ste_gradients_on_dynamic_model() {
    random::seed(42);
    let mut model = AdaptedModel::attach(
        tiny_qwen3(),
        LoraConfig {
            r: 4,
            alpha: 8.0,
            ..Default::default()
        },
    )
    .expect("attach lora");

    let input_ids = Array::from_slice(&[1i32, 5, 12, 3, 9, 2], &[1, 6]);
    let baseline = model.forward(&input_ids, None).expect("baseline forward");
    baseline.eval();

    // Delayed QAT: attach with start_enabled = false.
    let qat_cfg = QatConfig::from_name("int4-sym", 64, 0.8).expect("qat config");
    assert_eq!(qat_cfg.activation_step(100), 80);
    let report = model.attach_qat(&qat_cfg, false);
    assert!(
        report.attached_layers >= 14,
        "expected all decoder projections attached, got {}",
        report.attached_layers
    );
    assert!(
        report.skipped_layers >= 1,
        "lm_head should be skipped by default"
    );
    assert!(!report.enabled);

    // While delayed (disabled), forward must match unquantized baseline exactly.
    let delayed = model.forward(&input_ids, None).expect("delayed forward");
    delayed.eval();
    let delayed_diff = delayed.subtract(&baseline).abs().max(None).item_f32();
    assert!(
        delayed_diff < 1e-6,
        "disabled QAT changed logits by {delayed_diff}"
    );

    // Enable QAT: logits must reflect 4-bit fake quantization.
    let updated = model.set_qat_enabled(true);
    assert_eq!(updated, report.attached_layers);
    let active = model.forward(&input_ids, None).expect("active QAT forward");
    active.eval();
    let qat_diff = active.subtract(&baseline).abs().max(None).item_f32();
    assert!(
        qat_diff > 1e-5,
        "enabled QAT must perturb logits to quantized grid"
    );

    // Verify STE gradients flow cleanly into LoRA parameters under value_and_grad.
    let mut vg = nn::value_and_grad(|m: &mut AdaptedModel, ids: &Array| {
        let logits = m
            .forward(ids, None)
            .map_err(|e| pmetal_runtime::compat::Exception::custom(e.to_string()))?;
        Ok(logits.as_dtype(Dtype::Float32.as_i32()).square().mean(None))
    });
    let (loss, grads) = vg(&mut model, &input_ids).expect("value_and_grad under QAT");
    loss.eval();
    assert!(loss.item_f32().is_finite());
    assert!(!grads.is_empty());

    let mut nonzero_b = 0usize;
    for (k, g) in &grads {
        g.eval();
        let norm = g
            .as_dtype(Dtype::Float32.as_i32())
            .square()
            .sum(None)
            .item_f32()
            .sqrt();
        assert!(norm.is_finite(), "non-finite STE grad for {k}");
        if k.ends_with(".lora_b") && norm > 1e-6 {
            nonzero_b += 1;
        }
    }
    pmetal_runtime::check_unobserved_error().unwrap();
    assert!(
        nonzero_b >= 14,
        "expected non-zero STE grads on all lora_b, got {nonzero_b}"
    );

    // Detaching restores exact baseline forward.
    assert_eq!(model.detach_qat(), report.attached_layers);
    let restored = model.forward(&input_ids, None).expect("restored forward");
    restored.eval();
    let restored_diff = restored.subtract(&baseline).abs().max(None).item_f32();
    assert!(
        restored_diff < 1e-6,
        "detach_qat failed to restore baseline: {restored_diff}"
    );
}

#[test]
fn full_finetune_qat_flows_ste_gradients_to_base_weights() {
    random::seed(7);
    let mut model = AdaptedModel::full(tiny_qwen3(), FullFineTune::default()).expect("full model");
    let qat_cfg = QatConfig::from_name("nvfp4", 16, 0.0).expect("nvfp4 qat config");
    let report = model.attach_qat(&qat_cfg, true);
    assert!(report.attached_layers >= 14);

    let input_ids = Array::from_slice(&[2i32, 4, 6, 8], &[1, 4]);
    let mut vg = nn::value_and_grad(|m: &mut AdaptedModel, ids: &Array| {
        let logits = m
            .forward(ids, None)
            .map_err(|e| pmetal_runtime::compat::Exception::custom(e.to_string()))?;
        Ok(logits.as_dtype(Dtype::Float32.as_i32()).square().mean(None))
    });
    let (loss, grads) = vg(&mut model, &input_ids).expect("full QAT value_and_grad");
    loss.eval();
    assert!(loss.item_f32().is_finite());

    let mut nonzero_weights = 0usize;
    for (k, g) in &grads {
        g.eval();
        let norm = g
            .as_dtype(Dtype::Float32.as_i32())
            .square()
            .sum(None)
            .item_f32()
            .sqrt();
        assert!(norm.is_finite(), "non-finite full QAT grad for {k}");
        if k.ends_with(".weight") && norm > 1e-6 {
            nonzero_weights += 1;
        }
    }
    pmetal_runtime::check_unobserved_error().unwrap();
    assert!(
        nonzero_weights >= 14,
        "expected STE grads on decoder weights, got {nonzero_weights}"
    );
}
