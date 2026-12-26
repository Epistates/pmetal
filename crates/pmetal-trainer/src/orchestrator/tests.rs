// Unit tests for training orchestrator.

use super::*;

#[test]
fn the_console_summary_is_the_banner_the_command_line_always_printed() {
    let result = TrainingResult {
        final_loss: 1.23456,
        total_steps: 40,
        total_tokens: 63876,
        output_dir: PathBuf::from("out"),
        lora_weights_path: PathBuf::from("out/adapter_model.safetensors"),
        next_steps: vec![
            "Inference:  pmetal infer -m m -p \"Your prompt\"".to_string(),
            "Serve:      pmetal serve -m out".to_string(),
        ],
    };
    assert_eq!(
        result.console_summary(),
        "\n========================================\n\
             \x20 Training Complete!\n\
             ========================================\n\
             Final Loss:   1.2346\n\
             Total Steps:  40\n\
             Total Tokens: 63876\n\
             Output:       out\n\
             ========================================\n\
             \nNext steps:\n\
             \x20 Inference:  pmetal infer -m m -p \"Your prompt\"\n\
             \x20 Serve:      pmetal serve -m out"
    );
}

#[test]
fn the_loop_gets_the_lora_plus_ratio_and_embedding_rate_the_config_sets() {
    // `lora.loraplus_lr_ratio` used to be read from the file and then
    // handed to the training loop as `None`, so LoRA+ never ran.
    let mut full = FullTrainingConfig::default();
    full.lora.loraplus_lr_ratio = Some(16.0);
    full.training.embedding_learning_rate = Some(5e-5);
    let loop_config = build_training_loop_config(
        &full,
        &DispatchConfig::default(),
        &DataLoaderConfig::default(),
        false,
    );
    assert_eq!(loop_config.loraplus_lr_ratio, Some(16.0));
    assert_eq!(loop_config.embedding_lr, Some(5e-5));
    assert_eq!(loop_config.eval_every, 0, "no eval dataset, no evaluation");
}

#[test]
fn the_adapter_config_names_its_base_model() {
    let dir = tempfile::tempdir().unwrap();
    let lora = LoraConfig::builder()
        .r(8)
        .alpha(16.0)
        .use_rslora(true)
        .build();
    let targets = vec!["q_proj".to_string(), "v_proj".to_string()];
    pmetal_lora::peft::write_adapter_config(dir.path(), &lora, &targets, Some("Qwen/Qwen3-0.6B"))
        .unwrap();
    let written: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("adapter_config.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(written["peft_type"], "LORA");
    assert_eq!(written["r"], 8);
    assert_eq!(written["lora_alpha"], 16.0);
    assert_eq!(written["use_rslora"], true);
    assert_eq!(
        written["target_modules"],
        serde_json::json!(["q_proj", "v_proj"])
    );
    assert_eq!(written["base_model_name_or_path"], "Qwen/Qwen3-0.6B");
}

/// Every field a train spec carries reaches the job the trainer runs.
#[test]
fn a_train_spec_becomes_the_job_it_asks_for() {
    use pmetal_core::jobs::TrainSpec;
    let spec = TrainSpec {
        model: "m".into(),
        dataset: "d".into(),
        eval_dataset: Some("e".into()),
        output_dir: "out".into(),
        max_steps: Some(9),
        warmup_ratio: Some(0.1),
        min_lr: Some(1e-6),
        save_steps: Some(3),
        eval_steps: Some(2),
        logging_steps: 4,
        lora_targets: vec!["q_proj".into()],
        quantization: Some("fp4".into()),
        quant_block_size: 16,
        text_columns: Some("a,b".into()),
        prompt_column: Some("p".into()),
        no_sequence_packing: true,
        cut_cross_entropy: true,
        loss_scale: 2.0,
        resume: true,
        log_metrics: Some("m.jsonl".into()),
        config_path: Some("c.yaml".into()),
        ..TrainSpec::default()
    };
    let job = TrainingJobConfig::from_spec(&spec).unwrap();
    assert_eq!((job.model_id.as_str(), job.dataset.as_str()), ("m", "d"));
    assert_eq!(job.eval_dataset.as_deref(), Some("e"));
    assert_eq!(job.output_dir, "out");
    assert_eq!(job.training.max_steps, Some(9));
    assert_eq!(job.training.warmup_ratio, Some(0.1));
    assert_eq!(job.training.min_lr, Some(1e-6));
    assert_eq!(job.training.save_steps, Some(3));
    assert_eq!(job.training.eval_steps, Some(2));
    assert_eq!(job.training.logging_steps, 4);
    assert_eq!(job.lora.target_modules, ["q_proj"]);
    let qlora = job.qlora.unwrap();
    assert_eq!(
        (qlora.scheme, qlora.block_size),
        (QuantizationScheme::Fp4, 16)
    );
    assert_eq!(job.columns.unwrap().text_columns.unwrap(), ["a", "b"]);
    assert!(!job.dispatch.sequence_packing && job.dispatch.cut_cross_entropy);
    assert_eq!(job.dispatch.loss_scale, 2.0);
    assert!(job.resume);
    assert_eq!(job.log_metrics.as_deref(), Some("m.jsonl"));
    assert_eq!(job.config_path.as_deref(), Some("c.yaml"));

    let plain = TrainingJobConfig::from_spec(&TrainSpec::default()).unwrap();
    assert!(plain.qlora.is_none() && plain.columns.is_none());
    let bad = TrainSpec {
        quantization: Some("nf8".into()),
        ..TrainSpec::default()
    };
    assert!(
        TrainingJobConfig::from_spec(&bad)
            .unwrap_err()
            .contains("nf8")
    );
}

fn only(flags: &[&str]) -> Explicit {
    Explicit::Only(flags.iter().map(|f| f.to_string()).collect())
}

#[test]
fn config_file_merge_preserves_yaml_training_defaults() {
    let mut full = FullTrainingConfig::default();
    full.model.model_id = "yaml/model".to_string();
    full.dataset.dataset_id = "yaml.jsonl".to_string();
    full.training.num_epochs = 7;
    full.training.max_steps = Some(123);
    full.training.save_steps = Some(11);
    full.training.eval_steps = Some(13);
    full.training.min_lr = Some(1e-6);
    full.training.use_packing = false;

    // No flag given: the job's values are the defaults, which say nothing.
    let job = TrainingJobConfig {
        model_id: String::new(),
        dataset: String::new(),
        explicit: only(&[]),
        ..TrainingJobConfig::default()
    };

    merge_job_overrides_into_full_config(&mut full, &job);

    assert_eq!(full.model.model_id, "yaml/model");
    assert_eq!(full.dataset.dataset_id, "yaml.jsonl");
    assert_eq!(full.training.num_epochs, 7);
    assert_eq!(full.training.max_steps, Some(123));
    assert_eq!(full.training.save_steps, Some(11));
    assert_eq!(full.training.eval_steps, Some(13));
    assert_eq!(full.training.min_lr, Some(1e-6));
    assert!(!full.training.use_packing);
}

#[test]
fn config_file_merge_applies_explicit_job_overrides() {
    let mut full = FullTrainingConfig::default();
    full.model.model_id = "yaml/model".to_string();
    full.dataset.dataset_id = "yaml.jsonl".to_string();
    full.training.num_epochs = 7;

    let overrides = TrainingConfig::builder().num_epochs(2).max_steps(5).build();
    let job = TrainingJobConfig::builder()
        .model_id("cli/model")
        .dataset("cli.jsonl")
        .lora(LoraConfig::builder().r(8).build())
        .training(overrides)
        .explicit(only(&["--epochs", "--max-steps", "--lora-r"]))
        .build();

    merge_job_overrides_into_full_config(&mut full, &job);

    assert_eq!(full.model.model_id, "cli/model");
    assert_eq!(full.dataset.dataset_id, "cli.jsonl");
    assert_eq!(full.lora.r, 8);
    assert_eq!(full.training.num_epochs, 2);
    assert_eq!(full.training.max_steps, Some(5));
}

/// A flag given the value that is also the default is still a flag given:
/// `--epochs 1` beats a file that says 7, which comparing with the default
/// could not tell from leaving the flag out.
#[test]
fn a_flag_given_its_default_value_still_beats_the_file() {
    let mut full = FullTrainingConfig::default();
    full.training.num_epochs = 7;
    full.training.weight_decay = 0.3;
    let job = TrainingJobConfig {
        explicit: only(&["--epochs"]),
        ..TrainingJobConfig::default()
    };
    assert_eq!(job.training.num_epochs, pmetal_core::defaults::EPOCHS);
    merge_job_overrides_into_full_config(&mut full, &job);
    assert_eq!(full.training.num_epochs, pmetal_core::defaults::EPOCHS);
    assert_eq!(
        full.training.weight_decay, 0.3,
        "a flag that was not given leaves the file's value"
    );
}

/// Every field a job sets reaches the merged config, the ones added since
/// the merge was written included, and the ones it leaves alone keep the
/// file's value.
#[test]
fn the_override_merge_carries_every_field_a_job_sets() {
    let mut full = FullTrainingConfig::default();
    full.training.weight_decay = 0.3;
    let overrides = TrainingConfig::builder()
        .label_smoothing(0.1)
        .z_loss(1e-4)
        .neftune_noise_alpha(5.0)
        .optimizer(pmetal_core::OptimizerType::Muon)
        .build();
    let job = TrainingJobConfig {
        training: overrides,
        explicit: only(&[
            "--label-smoothing",
            "--z-loss",
            "--neftune-alpha",
            "--optimizer",
        ]),
        ..TrainingJobConfig::default()
    };
    merge_job_overrides_into_full_config(&mut full, &job);
    assert_eq!(full.training.label_smoothing, 0.1);
    assert_eq!(full.training.z_loss, 1e-4);
    assert_eq!(full.training.neftune_noise_alpha, Some(5.0));
    assert_eq!(full.training.optimizer, pmetal_core::OptimizerType::Muon);
    assert_eq!(
        full.training.weight_decay, 0.3,
        "untouched fields keep the file's value"
    );
}

/// A job built from a spec on purpose has said every value, so with no
/// word from a command line the spec's values are the ones used.
#[test]
fn a_job_built_from_a_spec_overrides_the_file_throughout() {
    let mut full = FullTrainingConfig::default();
    full.training.num_epochs = 7;
    full.lora.r = 64;
    let spec = pmetal_core::jobs::TrainSpec {
        epochs: 2,
        lora_r: 8,
        ..Default::default()
    };
    let job = TrainingJobConfig::from_spec(&spec).unwrap();
    merge_job_overrides_into_full_config(&mut full, &job);
    assert_eq!((full.training.num_epochs, full.lora.r), (2, 8));
}

#[test]
fn streamed_checkpoint_replays_a_partial_accumulation_and_rejects_changes() {
    use pmetal_runtime::compat::{Array, Dtype, random};
    let model = tempfile::tempdir().unwrap();
    let out = tempfile::tempdir().unwrap();
    let weights = model.path().join("model.safetensors");
    std::fs::write(
        model.path().join("config.json"),
        r#"{
        "model_type":"llama","num_attention_heads":2,"hidden_size":32,
        "num_hidden_layers":1,"intermediate_size":64,"vocab_size":64,
        "tie_word_embeddings":true,"max_position_embeddings":64
    }"#,
    )
    .unwrap();
    random::seed(15);
    let matrix =
        |rows, cols| random::normal(&[rows, cols], Dtype::Float32).multiply(&Array::from_f32(0.03));
    let norm = || Array::from_slice(&[1f32; 32], &[32]);
    let tensors = [
        ("model.embed_tokens.weight", matrix(64, 32)),
        ("model.norm.weight", norm()),
        ("model.layers.0.input_layernorm.weight", norm()),
        ("model.layers.0.post_attention_layernorm.weight", norm()),
        ("model.layers.0.self_attn.q_proj.weight", matrix(32, 32)),
        ("model.layers.0.self_attn.k_proj.weight", matrix(32, 32)),
        ("model.layers.0.self_attn.v_proj.weight", matrix(32, 32)),
        ("model.layers.0.self_attn.o_proj.weight", matrix(32, 32)),
        ("model.layers.0.mlp.gate_proj.weight", matrix(64, 32)),
        ("model.layers.0.mlp.up_proj.weight", matrix(64, 32)),
        ("model.layers.0.mlp.down_proj.weight", matrix(32, 64)),
    ];
    let entries = tensors.iter().map(|(k, v)| (*k, v)).collect::<Vec<_>>();
    Array::save_safetensors(weights.to_str().unwrap(), &entries).unwrap();
    let config_path = model.path().join("config.json");
    let original = std::fs::read_to_string(&config_path).unwrap();
    for (key, bad_value) in [
        ("num_hidden_layers", serde_json::json!(2)),
        ("tie_word_embeddings", serde_json::json!(false)),
        ("intermediate_size", serde_json::json!(128)),
        ("model_type", serde_json::json!("qwen3")),
    ] {
        let mut malformed: serde_json::Value = serde_json::from_str(&original).unwrap();
        malformed[key] = bad_value;
        std::fs::write(&config_path, malformed.to_string()).unwrap();
        assert!(
            crate::streamed_lora::SafetensorsDecoderSource::open(model.path(), 1.0).is_err(),
            "{key}"
        );
    }
    std::fs::write(config_path, original).unwrap();
    let manager = CheckpointManager::new(out.path().join("checkpoints")).unwrap();
    let run = |resume, token| {
        let mut full = FullTrainingConfig::default();
        full.training.gradient_accumulation_steps = 2;
        full.training.num_epochs = 1;
        full.training.batch_size = 1;
        full.training.save_steps = Some(2);
        full.training.learning_rate = 0.001;
        full.lora.r = 2;
        full.lora.target_modules = vec!["q_proj".into(), "v_proj".into()];
        let job = TrainingJobConfig {
            lora: full.lora.clone(),
            resume,
            ..Default::default()
        };
        let loader = DataLoaderConfig::builder()
            .batch_size(1)
            .max_seq_len(16)
            .drop_last(false)
            .build();
        let config = build_training_loop_config(&full, &job.dispatch, &loader, false);
        let data = TrainingDataset::from_samples(
            (0..5)
                .map(|n| pmetal_data::Sample::new(vec![token, 2, 3, 4, n + 5]))
                .collect(),
        );
        run_streamed_lora_path(
            &job,
            &full,
            model.path(),
            config,
            data,
            &manager,
            &mut None,
            &mut None,
            out.path().to_str().unwrap(),
            None,
            false,
        )
    };
    let result = run(false, 1).unwrap();
    assert_eq!(result.1, 3);
    let (_, saved) = manager.load_latest().unwrap().unwrap();
    assert_eq!(saved.step, 4);
    assert!(run(true, 9).is_err());
    let reload = || {
        let path = out.path().join(pmetal_lora::peft::ADAPTER_WEIGHTS);
        pmetal_runtime::inline_array::load_safetensors_shard(path.to_str().unwrap())
            .unwrap()
            .into_iter()
            .map(|(k, mut v)| {
                let count = v.size();
                (k, v.to_f32_vec(count).unwrap())
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let expected = reload();
    assert!(
        expected
            .iter()
            .any(|(key, values)| key.contains("lora_B") && values.iter().any(|&x| x != 0.0))
    );
    let resumed = run(true, 1).unwrap();
    assert_eq!(resumed.1, 3);
    assert_eq!(resumed.2, 5);
    assert_eq!(reload(), expected);
}
