use pmetal_models::architectures::PhiConfig;
use pmetal_runtime::compat::{Array, ModuleParametersExt, optimizers::AdamWBuilder};
use pmetal_trainer::pretrain::{create_model, pretrain_step};

fn tiny_phi_config() -> PhiConfig {
    PhiConfig {
        model_type: "phi3".to_string(),
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        max_position_embeddings: 256,
        tie_word_embeddings: false,
        ..Default::default()
    }
}

/// `phi` names Phi-1 / Phi-1.5 / Phi-2, whose block is not the Phi-3 one the
/// factory builds, so it is refused rather than built under that name.
#[test]
fn pretrain_factory_refuses_phi_2_by_name() {
    let err = create_model("phi", None)
        .err()
        .expect("phi is declined")
        .to_string();
    assert!(err.contains("Phi-2"), "{err}");
    assert!(err.contains("phi3"), "{err}");
}

#[test]
fn pretrain_factory_builds_and_trains_phi3() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config_path = dir.path().join("config.json");
    std::fs::write(
        &config_path,
        serde_json::to_string_pretty(&tiny_phi_config()).unwrap(),
    )
    .unwrap();

    let mut model = create_model("phi3", Some(&config_path)).expect("create_model");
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
        "phi3 pretrain loss did not drop: {losses:?}"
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
    assert_ne!(before, after, "phi3 pretrain step must update parameters");
}
