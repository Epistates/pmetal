use std::fs;

use pmetal_models::architectures::GptOssConfig;
use pmetal_runtime::compat::{Array, ModuleParametersExt, optimizers::AdamWBuilder};
use pmetal_trainer::pretrain::{PretrainModel, create_model, pretrain_step};

fn tiny_gpt_oss_config() -> GptOssConfig {
    let mut config = GptOssConfig {
        model_type: "gpt_oss".to_string(),
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 96,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        max_position_embeddings: 256,
        initial_context_length: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 150_000.0,
        rope_scaling: None,
        attention_bias: true,
        attention_dropout: 0.0,
        tie_word_embeddings: false,
        num_local_experts: 4,
        experts_per_token: 2,
        num_experts_per_tok: None,
        router_aux_loss_coef: 0.0,
        output_router_logits: false,
        sliding_window: 32,
        layer_types: vec![],
        swiglu_limit: 7.0,
        hidden_act: "silu".to_string(),
        eos_token_id: 0,
        pad_token_id: 0,
    };
    // Ensure alternating sliding/full pattern uses the default derivation in attention_type_at.
    config.layer_types.clear();
    config
}

#[test]
fn pretrain_factory_builds_gpt_oss_from_config() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config_path = dir.path().join("config.json");
    fs::write(
        &config_path,
        serde_json::to_string_pretty(&tiny_gpt_oss_config()).expect("config string"),
    )
    .expect("write config");

    let model = create_model("gpt-oss", Some(&config_path)).expect("create_model");
    match model {
        PretrainModel::GptOss(m) => {
            assert_eq!(m.config().hidden_size, 64);
            assert_eq!(m.config().num_local_experts, 4);
            assert_eq!(m.config().experts_per_token, 2);
        }
        other => panic!(
            "expected GptOss pretrain model, got {:?}",
            std::mem::discriminant(&other)
        ),
    }
}

#[test]
fn pretrain_factory_accepts_gpt_oss_underscore_alias() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config_path = dir.path().join("config.json");
    fs::write(
        &config_path,
        serde_json::to_string_pretty(&tiny_gpt_oss_config()).expect("config string"),
    )
    .expect("write config");

    let model = create_model("gpt_oss", Some(&config_path)).expect("create_model");
    assert!(matches!(model, PretrainModel::GptOss(_)));
}

#[test]
fn gpt_oss_takes_pretrain_steps_and_updates_weights() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config_path = dir.path().join("config.json");
    fs::write(
        &config_path,
        serde_json::to_string_pretty(&tiny_gpt_oss_config()).unwrap(),
    )
    .unwrap();

    let mut model = create_model("gpt-oss", Some(&config_path)).expect("create_model");
    let before: Vec<f32> = model
        .flatten_params()
        .values()
        .take(2)
        .flat_map(|a| {
            let mut a = a.clone();
            let n = a.size();
            a.to_f32_vec(n).unwrap()
        })
        .collect();
    let batch = Array::from_i32_slice_shaped(&[1, 2, 3, 4, 5, 6, 7, 8], &[1, 8]);
    let mut opt = AdamWBuilder::new(1e-2).weight_decay(0.0).build().unwrap();
    let losses: Vec<f32> = (0..4)
        .map(|_| {
            pretrain_step(
                &mut model,
                &mut opt,
                std::slice::from_ref(&batch),
                None,
                None,
                Some(1.0),
            )
            .unwrap()
        })
        .collect();
    pmetal_runtime::check_unobserved_error().unwrap();
    assert!(
        losses.iter().all(|l| l.is_finite() && *l > 0.0),
        "{losses:?}"
    );
    assert!(
        losses[3] < losses[0],
        "gpt_oss pretrain loss did not drop: {losses:?}"
    );
    let after: Vec<f32> = model
        .flatten_params()
        .values()
        .take(2)
        .flat_map(|a| {
            let mut a = a.clone();
            let n = a.size();
            a.to_f32_vec(n).unwrap()
        })
        .collect();
    assert_ne!(before, after, "gpt_oss pretrain must update parameters");
}
