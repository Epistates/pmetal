//! Compare a checkpoint restart with uninterrupted training through subsequent updates.

use pmetal_models::architectures::{GptOssConfig, GptOssForCausalLM};
use pmetal_runtime::InlineArray;
use pmetal_runtime::compat::optimizers::{AdamW, AdamWBuilder, StatefulOptimizer};
use pmetal_runtime::compat::{Dtype, ModuleParametersExt, random};
use pmetal_trainer::pretrain::{CheckpointMeta, load_checkpoint, pretrain_step, save_checkpoint};
use serial_test::serial;

const CHECKPOINT_STEP: u32 = 10;

fn tiny_config() -> GptOssConfig {
    GptOssConfig {
        hidden_size: 32,
        intermediate_size: 48,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 1,
        head_dim: 8,
        vocab_size: 64,
        num_local_experts: 4,
        experts_per_token: 2,
        num_experts_per_tok: Some(2),
        sliding_window: 16,
        ..GptOssConfig::default()
    }
}

fn assert_same_tensor(step: u32, name: &str, expected: &InlineArray, actual: &InlineArray) {
    assert_eq!(expected.dtype(), actual.dtype(), "{name}");
    assert_eq!(expected.shape(), actual.shape(), "{name}");
    let diff = expected.subtract(actual).abs().max(None).item_f32();
    // Serialization must be lossless. Independent GPU gradient reductions
    // can differ in the last few bits once the two runs resume updating.
    let tolerance = if step == CHECKPOINT_STEP { 0.0 } else { 1e-6 };
    assert!(diff <= tolerance, "step {step}, {name}: max error {diff}");
}

fn assert_same_training_state(
    step: u32,
    model_a: &GptOssForCausalLM,
    optimizer_a: &AdamW,
    model_b: &GptOssForCausalLM,
    optimizer_b: &AdamW,
) {
    let params_a = model_a.flatten_params();
    let params_b = model_b.flatten_params();
    assert!(!params_a.is_empty());
    assert_eq!(params_a.len(), params_b.len());
    for (name, param) in &params_a {
        assert_same_tensor(step, name, param, &params_b[name]);
    }
    let a = optimizer_a.export_state();
    let b = optimizer_b.export_state();
    assert_eq!(a.kind, b.kind);
    assert_eq!(a.scalars["step"], f64::from(step));
    assert_eq!(a.scalars, b.scalars);
    assert!(!a.tensors.is_empty());
    assert_eq!(a.tensors.len(), b.tensors.len());
    for (name, tensor) in &a.tensors {
        assert_same_tensor(step, name, tensor, &b.tensors[name]);
    }
}

#[test]
#[serial]
fn checkpoint_resume_preserves_optimizer_state() {
    random::seed(42);
    let learning_rate = 1e-2;
    let optimizer = || {
        AdamWBuilder::new(learning_rate)
            .weight_decay(0.0)
            .build()
            .unwrap()
    };
    let train = |model: &mut GptOssForCausalLM, opt: &mut AdamW, batch: &InlineArray| {
        pretrain_step(model, opt, std::slice::from_ref(batch), None, None, None).unwrap()
    };
    let mut model_a = GptOssForCausalLM::new(tiny_config()).unwrap();
    let mut optimizer_a = optimizer();
    let fixed = random::randint(0, 64, &[2, 8], Dtype::Int32, None).unwrap();
    let fresh = random::randint(0, 64, &[2, 8], Dtype::Int32, None).unwrap();
    let first_loss = train(&mut model_a, &mut optimizer_a, &fixed);
    let mut loss = first_loss;
    for _ in 1..CHECKPOINT_STEP {
        loss = train(&mut model_a, &mut optimizer_a, &fixed);
    }
    assert!(loss.is_finite() && loss < first_loss);

    let dir = tempfile::tempdir().unwrap();
    save_checkpoint(
        dir.path(),
        &model_a,
        &optimizer_a,
        &CheckpointMeta {
            step: u64::from(CHECKPOINT_STEP),
            loss,
            learning_rate,
            stream_position: None,
        },
    )
    .unwrap();

    let mut model_b = GptOssForCausalLM::new(tiny_config()).unwrap();
    let mut optimizer_b = optimizer();
    let meta = load_checkpoint(dir.path(), &mut model_b, &mut optimizer_b).unwrap();
    assert_eq!(meta.step, u64::from(CHECKPOINT_STEP));
    assert_eq!(meta.loss, loss);
    assert_eq!(meta.learning_rate, learning_rate);
    assert_same_training_state(
        CHECKPOINT_STEP,
        &model_a,
        &optimizer_a,
        &model_b,
        &optimizer_b,
    );

    // Loss is measured before the update. Compare the resulting weights and
    // moments too, including after switching to a different gradient.
    for (step, batch) in (CHECKPOINT_STEP + 1..).zip([&fresh, &fixed]) {
        let expected = train(&mut model_a, &mut optimizer_a, batch);
        let resumed = train(&mut model_b, &mut optimizer_b, batch);
        assert!(expected.is_finite());
        assert!(
            (expected - resumed).abs() <= 1e-6,
            "step {step}: {expected} vs {resumed}"
        );
        assert_same_training_state(step, &model_a, &optimizer_a, &model_b, &optimizer_b);
    }
}
