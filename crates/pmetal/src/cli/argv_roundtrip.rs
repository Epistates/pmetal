//! The argv each job spec spells, parsed by the real argument parser.

use super::{Cli, Commands};
use clap::Parser;
use pmetal_core::JobFields;
#[cfg(feature = "serve")]
use pmetal_core::jobs::ServeSpec;
use pmetal_core::jobs::{
    BenchSpec, DecideSpec, DflashSpec, DistillSpec, EmbedTrainSpec, EvalSpec, FuseSpec, GrpoSpec,
    ImatrixSpec, InferSpec, MergeSpec, PackExpertsSpec, PretrainSpec, QuantizeSpec, RlkdSpec,
    TokenizeSpec, TrainSpec,
};

/// Parse an argv slice built from a spec's `to_argv()` output.  Returns
/// `Err(String)` on failure so the test body can provide a descriptive message.
fn try_parse(subcommand: &str, spec_argv: Vec<String>) -> Result<Commands, String> {
    let mut argv = vec!["pmetal".to_string(), subcommand.to_string()];
    argv.extend(spec_argv);
    Cli::try_parse_from(&argv)
        .map(|cli| cli.command)
        .map_err(|e| e.to_string())
}

/// A spec as JSON, for comparing two specs field by field.
fn json<S: serde::Serialize>(spec: &S) -> serde_json::Value {
    serde_json::to_value(spec).expect("a spec serializes")
}

/// Assert every spec in `specs` survives spec -> argv -> parser -> spec,
/// field by field.
fn round_trips<S, A>(
    subcommand: &str,
    specs: impl IntoIterator<Item = S>,
    args: impl Fn(Commands) -> Option<A>,
) where
    S: JobFields + serde::Serialize + From<A>,
{
    for spec in specs {
        let parsed = try_parse(subcommand, spec.to_argv())
            .unwrap_or_else(|e| panic!("`{subcommand}` argv failed to parse: {e}"));
        let args =
            args(parsed).unwrap_or_else(|| panic!("`{subcommand}` parsed as another command"));
        assert_eq!(json(&S::from(args)), json(&spec), "{subcommand}");
    }
}

/// A spec with every field off its default, so a field the parser drops or
/// misreads shows as a difference.
#[cfg(feature = "trainer")]
fn busy_train_spec() -> TrainSpec {
    TrainSpec {
        model: "org/model".into(),
        dataset: "data.jsonl".into(),
        eval_dataset: Some("eval.jsonl".into()),
        output_dir: "out".into(),
        learning_rate: 1e-4,
        embedding_lr: Some(5e-5),
        label_smoothing: 0.1,
        z_loss: 1e-4,
        neftune_alpha: Some(5.0),
        batch_size: 2,
        epochs: 3,
        max_steps: Some(40),
        max_seq_len: 512,
        gradient_accumulation_steps: 8,
        no_gradient_checkpointing: true,
        max_grad_norm: 0.5,
        warmup_steps: 7,
        warmup_ratio: Some(0.05),
        weight_decay: 0.02,
        optimizer: "lion".into(),
        lr_schedule: "wsd".into(),
        min_lr: Some(1e-6),
        wsd_stable_ratio: Some(0.6),
        wsd_decay_style: Some("one_minus_sqrt".into()),
        cosine_num_restarts: Some(3),
        polynomial_power: Some(2.0),
        logging_steps: 5,
        eval_steps: Some(20),
        save_steps: Some(25),
        seed: 7,
        loss_scale: 4.0,
        lora_r: 8,
        lora_alpha: 24.0,
        dora: true,
        rslora: true,
        lora_dropout: 0.05,
        lora_targets: vec!["q_proj".into(), "v_proj".into()],
        lora_init: "pissa".into(),
        loraplus_lr_ratio: Some(16.0),
        quantization: Some("nf4".into()),
        quant_block_size: 128,
        double_quant: true,
        qat: Some("int4-sym".into()),
        qat_delay: 0.8,
        text_column: Some("body".into()),
        text_columns: Some("a,b".into()),
        column_separator: Some("\n---\n".into()),
        prompt_column: Some("q".into()),
        response_column: Some("r".into()),
        no_sequence_packing: true,
        cut_cross_entropy: true,
        auto_fit: true,
        no_adaptive_lr: true,
        ane: true,
        stream_layers: true,
        no_memory_guard: true,
        tune_vision: false,
        tune_projector: false,
        tune_language: false,
        full_finetune: true,
        freeze_embeddings: true,
        no_memory_check: true,
        pack_max_seq_len: Some(1024),
        distributed_peers: Some("10.0.0.2:7000,10.0.0.3:7000".into()),
        distributed_auto: true,
        compression_strategy: "topk".into(),
        gradient_port: 53000,
        topk_ratio: 0.05,
        no_error_feedback: true,
        diloco_sync_every: Some(100),
        zero_stage: 2,
        config_path: Some("train.yaml".into()),
        resume: true,
        log_metrics: Some("metrics.jsonl".into()),
    }
}

/// Every field of a train spec survives spec -> argv -> parser -> spec, and
/// so does a spec that is all defaults, so the parser's defaults are the
/// spec's.
#[cfg(feature = "trainer")]
#[test]
fn train_spec_round_trips_every_field() {
    let plain = TrainSpec {
        model: "m".into(),
        dataset: "d".into(),
        ..Default::default()
    };
    for spec in [plain, busy_train_spec()] {
        let parsed = match try_parse("train", spec.to_argv()) {
            Ok(Commands::Train(args)) => TrainSpec::from(args),
            Ok(_) => panic!("parsed as another command"),
            Err(e) => panic!("TrainSpec argv failed to parse: {e}"),
        };
        assert_eq!(json(&parsed), json(&spec));
    }
}

/// The options that shape a run's length, schedule and cadence reach the
/// trainer's config from the command line.
#[cfg(feature = "trainer")]
#[test]
fn train_flags_reach_the_job_config() {
    use pmetal_trainer::orchestrator::TrainingJobConfig;

    // Keep schedule coverage in the default build, which cannot start a
    // distributed job. The parser-only test above still exercises every flag.
    let mut spec = busy_train_spec();
    if !cfg!(feature = "distributed") {
        spec.distributed_auto = false;
        spec.distributed_peers = None;
    }
    let Ok(Commands::Train(args)) = try_parse("train", spec.to_argv()) else {
        panic!("not a train command")
    };
    let job = TrainingJobConfig::from_spec(&TrainSpec::from(args)).unwrap();
    #[cfg(feature = "distributed")]
    assert!(job.dispatch.distributed.is_some());
    let t = &job.training;
    assert_eq!(t.max_steps, Some(40));
    assert_eq!(t.warmup_steps, 7);
    assert_eq!(t.warmup_ratio, Some(0.05));
    assert_eq!(t.min_lr, Some(1e-6));
    assert_eq!(t.lr_scheduler, pmetal_core::LrSchedulerType::Wsd);
    assert_eq!(t.wsd_stable_ratio, Some(0.6));
    assert_eq!(
        t.wsd_decay_style,
        Some(pmetal_core::WsdDecayStyle::OneMinusSqrt)
    );
    assert_eq!(t.cosine_num_restarts, Some(3));
    assert_eq!(t.polynomial_power, Some(2.0));
    assert_eq!(
        (t.logging_steps, t.eval_steps, t.save_steps),
        (5, Some(20), Some(25))
    );
    assert_eq!(job.lora.target_modules, ["q_proj", "v_proj"]);
    assert_eq!(job.log_metrics.as_deref(), Some("metrics.jsonl"));
    assert_eq!(
        job.columns
            .as_ref()
            .and_then(|c| c.column_separator.as_deref()),
        Some("\n---\n")
    );
    let qlora = job.qlora.expect("nf4 asks for QLoRA");
    assert_eq!((qlora.block_size, qlora.double_quant), (128, true));
}

/// A run configured by a file needs no model or dataset on the command line,
/// and one with neither is refused with the flag named.
#[cfg(feature = "trainer")]
#[test]
fn train_needs_a_model_and_dataset_unless_a_config_file_gives_them() {
    let parse =
        |extra: &[&str]| match try_parse("train", extra.iter().map(|s| s.to_string()).collect()) {
            Ok(Commands::Train(args)) => TrainSpec::from(args),
            other => panic!("{other:?}"),
        };
    assert!(parse(&["--config", "train.yaml"]).normalize().is_ok());
    let errors = parse(&[]).normalize().unwrap_err();
    let message = crate::commands::invalid_spec::<TrainSpec>(&errors).to_string();
    assert!(message.contains("--model is required"), "{message}");
    assert!(message.contains("--dataset is required"), "{message}");
    // The option a value cannot be is named too.
    let errors = parse(&["--config", "c.yaml", "--learning-rate", "5"])
        .normalize()
        .unwrap_err();
    let message = crate::commands::invalid_spec::<TrainSpec>(&errors).to_string();
    assert!(message.contains("--learning-rate"), "{message}");
}

#[cfg(feature = "trainer")]
#[test]
fn train_refuses_what_it_cannot_run() {
    for (flag, value) in [
        ("--lr-schedule", "cosin"),
        ("--optimizer", "adam"),
        ("--wsd-decay-style", "sharp"),
        ("--compression-strategy", "zstd"),
        ("--quantization", "nf8"),
    ] {
        let argv = ["--model", "m", "--dataset", "d", flag, value]
            .map(String::from)
            .to_vec();
        let error = try_parse("train", argv).expect_err(flag);
        assert!(error.contains(value), "{flag}: {error}");
    }
}

#[cfg(feature = "trainer")]
#[test]
fn train_mtp_draft_and_diffusion_specs_round_trip() {
    use pmetal_core::jobs::{TrainDiffusionSpec, TrainDraftSpec, TrainMtpSpec};
    for family in ["auto", "qwen3-next", "gemma4"] {
        let spec = TrainMtpSpec {
            model: "m".into(),
            family: family.into(),
            shards: vec!["a.bin".into(), "b.bin".into()],
            lr_schedule: "wsd".into(),
            init_mtp: Some("mtp".into()),
            ..Default::default()
        };
        let parsed = try_parse("train-mtp", spec.to_argv())
            .unwrap_or_else(|e| panic!("family {family}: {e}"));
        let Commands::TrainMtp(args) = parsed else {
            panic!("not train-mtp")
        };
        assert_eq!(args.shard.shards, ["a.bin", "b.bin"]);
        assert_eq!(args.shard.lr_schedule, pmetal_core::LrSchedulerType::Wsd);
    }
    let spec = TrainDraftSpec {
        target: "t".into(),
        draft_config: Some("c.json".into()),
        shards: vec!["a.bin".into()],
        ..Default::default()
    };
    let Commands::TrainDraft(args) = try_parse("train-draft", spec.to_argv()).unwrap() else {
        panic!("not train-draft")
    };
    assert_eq!(args.draft_config.as_deref(), Some("c.json"));
    for quantization in ["none", "nf4", "fp4", "int8"] {
        let spec = TrainDiffusionSpec {
            model: "m".into(),
            dataset: "d".into(),
            quantization: quantization.into(),
            double_quant: quantization == "nf4",
            ..Default::default()
        };
        let parsed = try_parse("train-diffusion", spec.to_argv())
            .unwrap_or_else(|e| panic!("quantization {quantization}: {e}"));
        let Commands::TrainDiffusion(args) = parsed else {
            panic!("not train-diffusion")
        };
        assert!(args.lora_targets.is_empty());
    }
}

#[cfg(feature = "trainer")]
#[test]
fn train_diffusion_corrupted_only_can_be_turned_off() {
    // `--corrupted-only` defaults to true and used to be a set-true flag,
    // so the documented "when false, average over the whole canvas" mode
    // could not be selected.
    let parse = |extra: &[&str]| {
        let mut argv: Vec<String> = ["--model", "m", "--dataset", "d"]
            .map(String::from)
            .to_vec();
        argv.extend(extra.iter().map(|s| s.to_string()));
        match try_parse("train-diffusion", argv) {
            Ok(Commands::TrainDiffusion(args)) => args.corrupted_only,
            Ok(_) => panic!("not train-diffusion"),
            Err(e) => panic!("{e}"),
        }
    };
    assert!(parse(&[]));
    assert!(parse(&["--corrupted-only", "true"]));
    assert!(!parse(&["--corrupted-only", "false"]));
}

#[cfg(feature = "trainer")]
#[test]
fn a_schedule_the_trainer_supports_reaches_it_and_a_typo_is_refused() {
    // `train-mtp` and `train-draft` used to read any name but constant
    // and linear as cosine, so `wsd` trained on the wrong curve.
    for (subcommand, model_flag) in [("train-mtp", "--model"), ("train-draft", "--target")] {
        let parse = |schedule: &str| {
            try_parse(
                subcommand,
                [model_flag, "t", "--shards", "s", "--lr-schedule", schedule]
                    .map(String::from)
                    .to_vec(),
            )
        };
        let parsed = parse("wsd").unwrap_or_else(|e| panic!("{subcommand}: {e}"));
        let got = match parsed {
            Commands::TrainMtp(a) => a.shard.lr_schedule,
            Commands::TrainDraft(a) => a.shard.lr_schedule,
            _ => panic!("{subcommand} parsed as another command"),
        };
        assert_eq!(got, pmetal_core::LrSchedulerType::Wsd);
        let err = parse("cosin").unwrap_err();
        assert!(err.contains("cosin"), "{subcommand}: {err}");
    }
}

/// Every field survives spec → argv → clap → spec, defaults included,
/// so the spec's `default_*` attributes and the CLI's defaults agree.
#[cfg(feature = "trainer")]
#[test]
fn preference_spec_round_trip() {
    use pmetal_core::jobs::PreferenceSpec;
    let defaults = PreferenceSpec {
        model: "model".into(),
        dataset: "data.jsonl".into(),
        ..Default::default()
    };
    let custom = PreferenceSpec {
        loss: "kto".into(),
        beta: Some(0.3),
        max_steps: Some(12),
        undesirable_weight: 1.5,
        full_finetune: true,
        freeze_embeddings: true,
        no_memory_check: true,
        log_metrics: Some("m.jsonl".into()),
        lr_schedule: "linear".into(),
        dora: true,
        rslora: true,
        lora_dropout: 0.05,
        ..defaults.clone()
    };
    for spec in [defaults, custom] {
        let parsed = match try_parse("preference", spec.to_argv()) {
            Ok(Commands::Preference(args)) => PreferenceSpec::from(args),
            Ok(_) => panic!("parsed as another command"),
            Err(e) => panic!("PreferenceSpec argv failed to parse: {e}"),
        };
        assert_eq!(
            serde_json::to_value(&parsed).unwrap(),
            serde_json::to_value(&spec).unwrap()
        );
    }
    assert!(matches!(
        try_parse(
            "dpo",
            vec!["-m".into(), "x".into(), "-d".into(), "y".into()]
        ),
        Ok(Commands::Preference(_))
    ));
}

#[cfg(feature = "trainer")]
#[test]
fn embed_train_spec_round_trip() {
    let defaults = EmbedTrainSpec {
        model: "model".into(),
        dataset: "data.jsonl".into(),
        ..Default::default()
    };
    let custom = EmbedTrainSpec {
        output_dir: "out-embed".into(),
        loss: "triplet".into(),
        pooling: "cls".into(),
        train_projections: true,
        temperature: 0.1,
        margin: 0.4,
        learning_rate: 5e-5,
        batch_size: 16,
        epochs: 5,
        max_seq_len: 256,
        weight_decay: 0.02,
        no_normalize: true,
        log_every: 25,
        seed: 9,
        lora: true,
        lora_r: 8,
        lora_alpha: 16.0,
        ..defaults.clone()
    };
    round_trips("embed-train", [defaults, custom], |c| match c {
        Commands::EmbedTrain(a) => Some(a),
        _ => None,
    });
}

#[cfg(feature = "trainer")]
#[test]
fn pretrain_spec_round_trip() {
    let defaults = PretrainSpec {
        arch: "gpt-oss".into(),
        ..Default::default()
    };
    let custom = PretrainSpec {
        shards: Some("a.bin,b.bin".into()),
        eval_shards: Some("eval.bin".into()),
        seq_len: 1024,
        batch_size: 8,
        steps: 500,
        learning_rate: 1e-4,
        min_lr: 1e-5,
        warmup_steps: 50,
        lr_schedule: "wsd".into(),
        weight_decay: 0.05,
        max_grad_norm: 0.5,
        eos_token_id: 2,
        output_dir: "pretrain-out".into(),
        checkpoint_every: 250,
        resume: Some("ckpt".into()),
        model_config: Some("cfg.json".into()),
        z_loss: 1e-4,
        document_mask: true,
        gradient_accumulation_steps: 4,
        log_every: 5,
        eval_every: 100,
        eval_batches: 8,
        seed: 7,
        ..defaults.clone()
    };
    round_trips("pretrain", [defaults, custom], |c| match c {
        Commands::Pretrain(a) => Some(a),
        _ => None,
    });
}

#[test]
fn infer_video_flags_parse() {
    let parse = |extra: &[&str]| {
        let mut argv = vec![
            "--model".to_string(),
            "m".into(),
            "--prompt".into(),
            "p".into(),
        ];
        argv.extend(extra.iter().map(|s| s.to_string()));
        try_parse("infer", argv)
    };
    match parse(&["--video", "a", "--video", "b", "--video-fps", "2.5"]) {
        Ok(Commands::Infer(args)) => {
            assert_eq!(args.video, ["a", "b"]);
            assert_eq!(args.video_fps, Some(2.5));
        }
        other => panic!("{other:?}"),
    }
    assert!(parse(&["--video-fps", "2"]).is_err(), "fps without a video");
    for fps in ["0", "-1", "inf", "NaN", "two"] {
        assert!(
            parse(&["--video", "a", "--video-fps", fps]).is_err(),
            "{fps}"
        );
    }
}

#[test]
fn infer_audio_flags_parse() {
    let parse = |extra: &[&str]| {
        let mut argv = vec![
            "--model".to_string(),
            "m".into(),
            "--prompt".into(),
            "p".into(),
        ];
        argv.extend(extra.iter().map(|s| s.to_string()));
        try_parse("infer", argv)
    };
    match parse(&[
        "--audio",
        "a.wav",
        "--audio",
        "b.wav",
        "--output-audio",
        "out.wav",
        "--ref-audio",
        "ref.wav",
        "--tts-steps",
        "10",
    ]) {
        Ok(Commands::Infer(args)) => {
            assert_eq!(args.audio, ["a.wav", "b.wav"]);
            assert_eq!(args.output_audio.as_deref(), Some("out.wav"));
            assert_eq!(args.ref_audio.as_deref(), Some("ref.wav"));
            assert_eq!(args.tts_steps, Some(10));
        }
        other => panic!("{other:?}"),
    }
    assert!(
        parse(&["--ref-audio", "ref.wav"]).is_err(),
        "ref-audio without output-audio"
    );
    assert!(
        parse(&["--tts-steps", "8"]).is_err(),
        "tts-steps without output-audio"
    );
}

/// `--backend` is the one way to pick a generation path: the spec, the
/// help text and the parser offer the same variants, and the per-path
/// flags it replaced are gone.
#[test]
fn infer_backend_is_the_only_path_selector() {
    use clap::CommandFactory;
    use pmetal_data::inference_config::InferenceBackend;

    let names: Vec<&str> = InferenceBackend::ALL.iter().map(|b| b.as_str()).collect();
    let spec_options = InferSpec::field_descriptors()
        .iter()
        .find(|d| d.name == "backend")
        .map(|d| match d.kind {
            pmetal_core::FieldKind::Enum { options } => options.to_vec(),
            other => panic!("backend is not an enum field: {other:?}"),
        })
        .expect("InferSpec has a backend field");
    assert_eq!(spec_options, names);

    let cli = Cli::command();
    let backend = cli
        .find_subcommand("infer")
        .and_then(|infer| infer.get_arguments().find(|a| a.get_id() == "backend"))
        .expect("infer has --backend");
    let help = backend.get_help().expect("--backend has help").to_string();
    let listed = help
        .split_once(':')
        .map(|(_, list)| list.trim().trim_end_matches('.'))
        .expect("--backend help lists the variants");
    assert_eq!(listed.split(" | ").collect::<Vec<_>>(), names);

    for name in &names {
        let spec = InferSpec {
            model: "model".into(),
            prompt: "Hello".into(),
            backend: (*name).to_string(),
            ..Default::default()
        };
        assert!(try_parse("infer", spec.to_argv()).is_ok(), "{name}");
    }
    for legacy in ["--compiled", "--metal-sampler", "--minimal"] {
        let argv = vec![
            "--model".to_string(),
            "m".into(),
            "--prompt".into(),
            "p".into(),
            legacy.into(),
        ];
        assert!(try_parse("infer", argv).is_err(), "{legacy} still parses");
    }
}

// Commands::Merge requires `feature = "merge"` (a default feature but
// not implied by trainer alone when building with --no-default-features).

#[cfg(feature = "trainer")]
#[test]
fn distill_spec_round_trips_every_field() {
    let busy = DistillSpec {
        teacher: "org/teacher".into(),
        student: "org/student".into(),
        dataset: "d.jsonl".into(),
        eval_dataset: Some("e.jsonl".into()),
        output_dir: "out".into(),
        method: "offline".into(),
        offline: false,
        offline_cache: Some("cache".into()),
        offline_generate: true,
        offline_compression: "int8".into(),
        offline_top_k: 64,
        loss_type: "skew_kl".into(),
        skew_alpha: Some(0.2),
        universal_logit_top_k: Some(32),
        temperature: 3.0,
        alpha: 0.7,
        rationale: true,
        rationale_weight: 2.0,
        on_policy: 0.25,
        on_policy_max_tokens: 128,
        lora_r: 8,
        lora_alpha: 16.0,
        learning_rate: 1e-4,
        optimizer: "lion".into(),
        batch_size: 2,
        epochs: 2,
        max_seq_len: 2048,
        seed: 3,
        checkpoint_every: 10,
        text_column: Some("t".into()),
        text_columns: Some("a,b".into()),
        column_separator: Some("|".into()),
        prompt_column: Some("p".into()),
        response_column: Some("r".into()),
        log_metrics: Some("m.jsonl".into()),
        resume: true,
        on_policy_temperature: 0.8,
        lr_schedule: "linear".into(),
        weight_decay: 0.02,
        max_grad_norm: 0.5,
        gradient_accumulation_steps: 4,
        dora: true,
        rslora: true,
    };
    let plain = DistillSpec {
        teacher: "t".into(),
        student: "s".into(),
        dataset: "d".into(),
        ..Default::default()
    };
    round_trips("distill", [plain, busy], |c| match c {
        Commands::Distill(a) => Some(a),
        _ => None,
    });
}

#[cfg(feature = "trainer")]
#[test]
fn grpo_and_rlkd_specs_round_trip_every_field() {
    let grpo = GrpoSpec {
        model: "m".into(),
        dataset: "d".into(),
        output_dir: "out".into(),
        num_generations: 4,
        beta: 0.04,
        learning_rate: 1e-6,
        optimizer: "lion".into(),
        epochs: 2,
        lora_r: 8,
        lora_alpha: 16.0,
        max_seq_len: 1024,
        max_completion_length: 256,
        seed: 9,
        checkpoint_every: 5,
        dapo: true,
        loss_type: "gspo".into(),
        num_iterations: 2,
        reasoning_rewards: true,
        vlm: true,
        max_image_size: 224,
        reward_model: Some("rm".into()),
        reward_model_max_length: 1024,
        reward_model_weight: 0.5,
        reward_model_template: Some("chatml".into()),
        reward_cmd: vec!["python3 judge.py --strict".into(), "./tests.sh".into()],
        reward_weight: vec!["0.5".into(), "-1".into()],
        reward_timeout: 30,
        reward_regex: Some(r"^\d+$".into()),
        reward_regex_weight: 0.25,
        reward_json: true,
        reward_json_schema: Some("schema.json".into()),
        reward_json_weight: 2.0,
        async_rewards: true,
        prompt_column: Some("q".into()),
        response_column: Some("a".into()),
        grpo_kv_bits: Some(4),
        grpo_kv_mode: Some("tq2.5".into()),
        log_metrics: Some("m.jsonl".into()),
        resume: true,
        temperature: 0.8,
        top_p: 0.95,
        top_k: 40,
        kl_estimator: "k3".into(),
        epsilon_low: Some(0.15),
        epsilon_high: Some(0.25),
        lr_schedule: "linear".into(),
        weight_decay: 0.02,
        max_grad_norm: 0.5,
        gradient_accumulation_steps: 2,
        env_cmd: Some("python3 env.py".into()),
        env_max_turns: 6,
    };
    round_trips(
        "grpo",
        [
            GrpoSpec {
                model: "m".into(),
                dataset: "d".into(),
                ..Default::default()
            },
            grpo,
        ],
        |c| match c {
            Commands::Grpo(a) => Some(a),
            _ => None,
        },
    );
    let rlkd = RlkdSpec {
        model: "m".into(),
        teacher_model: "t".into(),
        dataset: "d".into(),
        output_dir: "out".into(),
        distill_alpha: 0.4,
        final_alpha: 0.1,
        anneal_alpha: true,
        distill_temperature: 3.0,
        num_generations: 4,
        beta: 0.01,
        learning_rate: 1e-6,
        epochs: 2,
        lora_r: 8,
        lora_alpha: 16.0,
        max_seq_len: 1024,
        max_completion_length: 256,
        seed: 9,
        reasoning_rewards: true,
        prompt_column: Some("q".into()),
        response_column: Some("a".into()),
        log_metrics: Some("m.jsonl".into()),
        reverse_kl: true,
        optimizer: "lion".into(),
        lr_schedule: "linear".into(),
        dapo: true,
        loss_type: "gspo".into(),
        num_iterations: 2,
        weight_decay: 0.02,
        max_grad_norm: 0.5,
    };
    round_trips(
        "rlkd",
        [
            RlkdSpec {
                model: "m".into(),
                teacher_model: "t".into(),
                dataset: "d".into(),
                ..Default::default()
            },
            rlkd,
        ],
        |c| match c {
            Commands::Rlkd(a) => Some(a),
            _ => None,
        },
    );
}

#[cfg(feature = "trainer")]
#[test]
fn train_diffusion_spec_round_trips_every_field() {
    use pmetal_core::jobs::TrainDiffusionSpec;
    let busy = TrainDiffusionSpec {
        model: "m".into(),
        dataset: "d".into(),
        output: "out".into(),
        lora_r: 8,
        lora_alpha: 16.0,
        lora_targets: vec!["q_proj".into(), "v_proj".into()],
        corrupted_only: false,
        quantization: "nf4".into(),
        quant_block_size: 32,
        double_quant: true,
        steps: 50,
        learning_rate: 1e-4,
        weight_decay: 0.01,
        max_grad_norm: 0.5,
        max_context_len: 256,
        checkpoint_every: 10,
        log_every: 5,
        seed: 3,
    };
    let plain = TrainDiffusionSpec {
        model: "m".into(),
        dataset: "d".into(),
        ..Default::default()
    };
    round_trips("train-diffusion", [plain, busy], |c| match c {
        Commands::TrainDiffusion(a) => Some(a),
        _ => None,
    });
}

#[test]
fn infer_spec_round_trips_every_field() {
    let busy = InferSpec {
        model: "m".into(),
        lora: Some("adapter".into()),
        prompt: "hello there".into(),
        messages_file: None,
        image: vec!["a.png".into(), "b.png".into()],
        video: vec!["frames".into()],
        video_fps: Some(2.5),
        audio: vec!["clip.wav".into()],
        ref_audio: Some("ref.wav".into()),
        output_audio: Some("out.wav".into()),
        tts_steps: Some(8),
        json: true,
        top_logits: Some(10),
        max_tokens: Some(64),
        temperature: Some(0.7),
        top_k: Some(40),
        top_p: Some(0.9),
        min_p: Some(0.05),
        repetition_penalty: Some(1.1),
        frequency_penalty: Some(0.2),
        presence_penalty: Some(0.3),
        seed: Some(5),
        chat: true,
        system: Some("be brief".into()),
        no_thinking: true,
        reasoning_effort: Some("low".into()),
        no_preserve_thinking: true,
        chat_template_kwargs: Some("{\"x\": 1}".into()),
        hide_thinking: true,
        mode: "thinking-general".into(),
        backend: "standard".into(),
        draft_model: Some("draft".into()),
        mtp: true,
        mtp_model: Some("mtp".into()),
        mtp_draft_tokens: 4,
        tools: Some("tools.json".into()),
        fp8: true,
        isq: Some("dynamic-q4".into()),
        isq_imatrix: Some("imatrix.gguf".into()),
        auto_layers: false,
        resident_layers: Some(7),
        experts_dir: Some("experts".into()),
        ple_model: Some("donor".into()),
        ple_offload: "on".into(),
        ane: true,
        ane_max_seq_len: 2048,
        benchmark: true,
        benchmark_iters: 3,
        benchmark_prompt_tokens: Some(128),
        profile_layers: true,
        profile_output: Some("p.json".into()),
        kv_quant: Some(8),
        kv_k_bits: Some(4),
        kv_v_bits: Some(2),
        kv_group_size: 32,
        kv_turboquant: true,
        kv_turboquant_preset: Some("q3_5".into()),
        kv_quant_preset: Some("q2_5".into()),
        no_kv_quant: true,
        kv_qjl: true,
        detect_repetition: true,
        ane_weights: "lut6".into(),
        prefill_step_size: 1024,
        stop_token: vec!["2".into(), "128009".into()],
        moe_top_k: Some(16),
        moe_norm_rescale: true,
        loop_layers: Some("12-27:2".into()),
        expert_cache_mb: Some(4096),
        target_ram_gb: Some(16.0),
        pin_expert_cache: true,
        expert_cache_policy: Some("expected-reuse".into()),
        cache_route: true,
        ple_cache_mb: Some(64),
        expert_prefetch: "on".into(),
        residency_bias: Some(0.25),
        pld: true,
        pld_draft_tokens: 8,
        adaptive_verify: true,
        thinking_budget: Some(1024),
    };
    let plain = InferSpec {
        model: "m".into(),
        prompt: "hi".into(),
        ..Default::default()
    };
    // A conversation instead of a prompt.
    let conversation = InferSpec {
        model: "m".into(),
        messages_file: Some("chat.json".into()),
        ..Default::default()
    };
    let auto = InferSpec {
        auto_layers: true,
        target_ram_gb: Some(0.25),
        ..plain.clone()
    };
    round_trips("infer", [plain, busy, conversation, auto], |c| match c {
        Commands::Infer(a) => Some(a),
        _ => None,
    });
}

#[test]
fn model_commands_round_trip_every_field() {
    #[cfg(feature = "merge")]
    round_trips(
        "merge",
        [
            MergeSpec {
                model_a: "a".into(),
                model_b: "b".into(),
                output: "out".into(),
                ..Default::default()
            },
            MergeSpec {
                model_a: "a".into(),
                model_b: "b".into(),
                output: "out".into(),
                method: "ties".into(),
                base: Some("base".into()),
                t: 0.3,
                weight_a: 0.6,
                weight_b: 0.4,
                density: 0.7,
                lambda_scale: Some(1.2),
                epsilon: Some(0.08),
                gamma: Some(0.02),
                tall_lambda: Some(0.5),
                min_tasks: Some(3),
                seed: Some(99),
                dtype: "float16".into(),
                align_moe_experts: true,
                vocab_mismatch: "extend".into(),
                allow_mixed_dtype: true,
                dry_run: true,
                ..Default::default()
            },
        ],
        |c| match c {
            Commands::Merge(a) => Some(a),
            _ => None,
        },
    );
    round_trips(
        "quantize",
        [
            QuantizeSpec {
                model: "m".into(),
                output: "o.gguf".into(),
                ..Default::default()
            },
            QuantizeSpec {
                model: "m".into(),
                output: "o".into(),
                imatrix: Some("im.dat".into()),
                calibration_dataset: None,
                calibration_ctx_size: 512,
                calibration_chunks: 0,
                method: "iq4_xs".into(),
                lora: Some("adapter".into()),
                kl_calibrate: true,
                kl_validate: true,
                target_bpw: Some(4.5),
                kl_threshold: 0.02,
                importance_percentile: 0.3,
                attention_high_precision: true,
                edge_layers_high_precision: 2,
                format: "mlx".into(),
                bits: 8,
                group_size: 32,
                ple_precision: Some("bf16".into()),
            },
        ],
        |c| match c {
            Commands::Quantize(a) => Some(a),
            _ => None,
        },
    );
    // Measured on the fly rather than read: the fields the first spec leaves
    // at their defaults are the ones the file form does not use.
    round_trips(
        "quantize",
        [
            QuantizeSpec {
                model: "m".into(),
                output: "o.gguf".into(),
                calibration_dataset: Some("calib.jsonl".into()),
                calibration_ctx_size: 1024,
                calibration_chunks: 64,
                method: "iq4_nl".into(),
                ..Default::default()
            },
            QuantizeSpec {
                model: "m".into(),
                output: "o.gguf".into(),
                ..Default::default()
            },
        ],
        |c| match c {
            Commands::Quantize(a) => Some(a),
            _ => None,
        },
    );
    round_trips(
        "imatrix",
        [
            ImatrixSpec {
                model: "m".into(),
                dataset: "calib.txt".into(),
                ..Default::default()
            },
            ImatrixSpec {
                model: "m".into(),
                dataset: "calib.jsonl".into(),
                output: "im.dat".into(),
                ctx_size: 2048,
                chunks: 100,
                batch_size: 2,
            },
        ],
        |c| match c {
            Commands::Imatrix(a) => Some(a),
            _ => None,
        },
    );
    #[cfg(feature = "lora")]
    round_trips(
        "fuse",
        [
            FuseSpec {
                model: "m".into(),
                lora: "l".into(),
                output: "o".into(),
                ..Default::default()
            },
            FuseSpec {
                model: "m".into(),
                lora: "l".into(),
                output: "o".into(),
                alpha: Some(8.0),
                rank: Some(4),
                low_memory: true,
            },
        ],
        |c| match c {
            Commands::Fuse(a) => Some(a),
            _ => None,
        },
    );
    #[cfg(feature = "vocoder")]
    {
        use pmetal_core::jobs::VocodeSpec;
        round_trips(
            "vocode",
            [
                VocodeSpec {
                    model: "m".into(),
                    input: "i.wav".into(),
                    output: "o.wav".into(),
                    ..Default::default()
                },
                VocodeSpec {
                    model: "m".into(),
                    input: "i.wav".into(),
                    output: "o.wav".into(),
                    chunk_frames: 64,
                },
            ],
            |c| match c {
                Commands::Vocode(a) => Some(a),
                _ => None,
            },
        );
    }
}

#[cfg(feature = "speech")]
#[test]
fn speech_commands_round_trip_every_field() {
    use pmetal_core::jobs::{SpeakSpec, TranscribeSpec};
    round_trips(
        "speak",
        [
            SpeakSpec {
                model: "m".into(),
                epichord: true,
                text: "Hello.".into(),
                output: "o.wav".into(),
                ..Default::default()
            },
            SpeakSpec {
                model: "m".into(),
                epichord: false,
                text: "Hello there.".into(),
                voice: Some("ryan".into()),
                instructions: Some("quietly".into()),
                reference: Some("r.m4a".into()),
                reference_text: Some("What it says.".into()),
                language: "english".into(),
                speed: Some(1.15),
                output: "o.wav".into(),
                seed: 7,
                temperature: Some(0.5),
                top_k: Some(20),
                top_p: Some(0.9),
                repetition_penalty: Some(1.1),
                max_frames: Some(2048),
                text_input: Some("prompt".into()),
            },
        ],
        |c| match c {
            Commands::Speak(a) => Some(a),
            _ => None,
        },
    );
    round_trips(
        "transcribe",
        [
            TranscribeSpec {
                model: "m".into(),
                epichord: true,
                input: "note.m4a".into(),
                format: "text".into(),
                ..Default::default()
            },
            TranscribeSpec {
                model: "m".into(),
                epichord: false,
                input: "note.m4a".into(),
                language: Some("en".into()),
                prompt: Some("TurboClipboard pmetal".into()),
                aligner: Some("aligner".into()),
                mode: Some("clean".into()),
                no_punctuation: true,
                format: "json".into(),
                output: Some("note.json".into()),
            },
        ],
        |c| match c {
            Commands::Transcribe(a) => Some(a),
            _ => None,
        },
    );
}

#[cfg(feature = "image")]
#[test]
fn image_and_upscale_commands_round_trip_every_field() {
    use pmetal_core::jobs::{ImageSpec, UpscaleSpec};
    round_trips(
        "image",
        [
            ImageSpec {
                model: "m".into(),
                prompt: "a glowing lighthouse".into(),
                output: "out.png".into(),
                ..Default::default()
            },
            ImageSpec {
                model: "m".into(),
                prompt: "a lighthouse at dusk".into(),
                output: "out.webp".into(),
                input: Some("sketch.png".into()),
                strength: 0.7,
                width: 768,
                height: 512,
                steps: 20,
                guidance_scale: 4.5,
                seed: 99,
                quant: "q8".into(),
                lora: vec!["style.safetensors:0.8".into()],
                transformer_gguf: Some("flux.gguf".into()),
            },
        ],
        |c| match c {
            Commands::Image(a) => Some(a),
            _ => None,
        },
    );
    round_trips(
        "upscale",
        [
            UpscaleSpec {
                model: "m".into(),
                input: "in.png".into(),
                output: "out.png".into(),
                upscale_factor: 4,
                recursive: 1,
                quant: "none".into(),
                color_fix: "none".into(),
                bit_depth: 8,
                quality: 92,
                ..Default::default()
            },
            UpscaleSpec {
                model: "m".into(),
                input: "in_dir".into(),
                output: "out_dir".into(),
                upscale_factor: 2,
                recursive: 3,
                creativity: Some(4),
                one_step_t: None,
                overlap: Some(0.25),
                quant: "mxfp4".into(),
                color_fix: "wavelet".into(),
                bit_depth: 16,
                quality: 95,
                target_width: Some(1920),
                target_height: Some(1080),
                staged: true,
                vae_tiling: true,
                vae_tile_size: Some(256),
                lora: vec!["style.safetensors:0.8".into()],
                transformer_gguf: Some("dit.gguf".into()),
                save_quantized: Some("bundle-q4".into()),
                profile: true,
                video_codec: "hevc_videotoolbox".into(),
                video_crf: 20,
                fps: Some(24.0),
                max_frames: Some(120),
                no_audio: true,
            },
            UpscaleSpec {
                model: "m".into(),
                input: "in.jpg".into(),
                output: "out.jpg".into(),
                upscale_factor: 1,
                creativity: None,
                one_step_t: Some(0.15),
                ..Default::default()
            },
        ],
        |c| match c {
            Commands::Upscale(a) => Some(a),
            _ => None,
        },
    );
}

#[cfg(feature = "video")]
#[test]
fn video_command_round_trips_every_field() {
    use pmetal_core::jobs::VideoSpec;
    round_trips(
        "video",
        [
            VideoSpec {
                model: "m".into(),
                prompt: "a misty forest".into(),
                output: "out.mp4".into(),
                ..Default::default()
            },
            VideoSpec {
                model: "m".into(),
                prompt: "lanterns over water".into(),
                negative_prompt: "blurry".into(),
                image: Some("first.png".into()),
                last_image: Some("last.png".into()),
                output: "clip.mp4".into(),
                width: 640,
                height: 384,
                num_frames: 17,
                fps: 16.0,
                steps: 20,
                guidance_scale: 6.0,
                guidance_scale_2: Some(3.5),
                precision: "q8".into(),
                scheduler: "euler".into(),
                flow_shift: Some(3.0),
                no_staged: true,
                vae_tiling: true,
                max_sequence_length: 256,
                seed: 7,
                video_codec: "h264_videotoolbox".into(),
                video_crf: 22,
            },
        ],
        |c| match c {
            Commands::Video(a) => Some(a),
            _ => None,
        },
    );
}

#[cfg(feature = "music")]
#[test]
fn compose_command_round_trips_every_field() {
    use pmetal_core::jobs::ComposeSpec;
    round_trips(
        "compose",
        [
            ComposeSpec {
                model: "m".into(),
                caption: "warm ambient".into(),
                output: "out.wav".into(),
                ..Default::default()
            },
            ComposeSpec {
                model: "m".into(),
                caption: "synthwave".into(),
                lyrics: "[Verse]\nhello".into(),
                output: "song.wav".into(),
                duration: Some(45.0),
                max_duration: Some(120.0),
                bpm: Some(128.0),
                keyscale: Some("A minor".into()),
                timesignature: Some("4".into()),
                score: Some("score.abc".into()),
                no_abc: true,
                no_music: true,
                seed: 99,
                precision: "8bit".into(),
                loop_depth: Some(3),
                no_drafter: true,
                sampler: "ab3".into(),
                steps: Some(15),
                redo: 32,
                cfg_scale: 2.0,
                full_context: true,
                fixed_window: true,
                resident_text_encoders: true,
                staged: true,
                decoder_fp32: true,
            },
        ],
        |c| match c {
            Commands::Compose(a) => Some(a),
            _ => None,
        },
    );
}

#[cfg(all(feature = "speech", feature = "trainer"))]
#[test]
fn train_tts_round_trips_every_field() {
    use pmetal_core::jobs::TrainTtsSpec;
    round_trips(
        "train-tts",
        [
            TrainTtsSpec {
                model: "m".into(),
                dataset: "lines.jsonl".into(),
                speaker: "ada".into(),
                ..Default::default()
            },
            TrainTtsSpec {
                model: "m".into(),
                dataset: "lines.jsonl".into(),
                speaker: "ada".into(),
                reference: Some("ref.m4a".into()),
                language: "english".into(),
                output: "out".into(),
                epochs: 5,
                batch_size: 4,
                learning_rate: 1e-5,
                warmup_steps: 10,
                weight_decay: 0.0,
                max_grad_norm: 0.5,
                seed: 7,
                lr_schedule: "cosine".into(),
                lora_r: 16,
            },
        ],
        |c| match c {
            Commands::TrainTts(a) => Some(a),
            _ => None,
        },
    );
}

#[cfg(all(feature = "speech", feature = "trainer"))]
#[test]
fn train_asr_round_trips_every_field() {
    use pmetal_core::jobs::TrainAsrSpec;
    round_trips(
        "train-asr",
        [
            TrainAsrSpec {
                model: "m".into(),
                dataset: "lines.jsonl".into(),
                ..Default::default()
            },
            TrainAsrSpec {
                model: "m".into(),
                dataset: "lines.jsonl".into(),
                replay_dataset: Some("general.jsonl".into()),
                replay_share: 0.25,
                eval_dataset: Some("held-out.jsonl".into()),
                language: Some("en".into()),
                output: "out".into(),
                epochs: 3,
                batch_size: 8,
                learning_rate: Some(5e-6),
                warmup_steps: 10,
                weight_decay: 0.01,
                max_grad_norm: 0.5,
                eval_every: 5,
                patience: 3,
                lora_r: 0,
                seed: 7,
                lr_schedule: "cosine".into(),
            },
        ],
        |c| match c {
            Commands::TrainAsr(a) => Some(a),
            _ => None,
        },
    );
}

#[test]
fn data_and_tool_commands_round_trip_every_field() {
    round_trips(
        "tokenize",
        [
            TokenizeSpec {
                input: "i".into(),
                output: "o".into(),
                tokenizer: "t".into(),
                ..Default::default()
            },
            TokenizeSpec {
                input: "i".into(),
                output: "o".into(),
                tokenizer: "t".into(),
                text_column: "body".into(),
                docs_per_shard: 50,
            },
        ],
        |c| match c {
            Commands::Tokenize(a) => Some(a),
            _ => None,
        },
    );
    round_trips(
        "pack-experts",
        [
            PackExpertsSpec {
                model: "m".into(),
                ..Default::default()
            },
            PackExpertsSpec {
                model: "m".into(),
                output: "packed".into(),
                bits: Some(4),
            },
            PackExpertsSpec {
                model: "m".into(),
                output: "packed8".into(),
                bits: Some(8),
            },
        ],
        |c| match c {
            Commands::PackExperts(a) => Some(a),
            _ => None,
        },
    );
    round_trips(
        "decide",
        [
            DecideSpec {
                model: "m".into(),
                request: "r.json".into(),
                ..Default::default()
            },
            DecideSpec {
                model: "m".into(),
                request: "r.json".into(),
                max_length: 2048,
                compact: true,
            },
        ],
        |c| match c {
            Commands::Decide(a) => Some(a),
            _ => None,
        },
    );
    round_trips(
        "dflash",
        [
            DflashSpec {
                target: "t".into(),
                draft: "d".into(),
                prompt: "p".into(),
                ..Default::default()
            },
            DflashSpec {
                target: "t".into(),
                draft: "d".into(),
                prompt: "p".into(),
                max_new_tokens: 64,
                temperature: 0.7,
                speculative_tokens: Some(8),
                draft_fp8: true,
                json: true,
                no_chat: true,
                tree_budget: 4,
                block_verify: true,
                compare_greedy: true,
            },
        ],
        |c| match c {
            Commands::Dflash(a) => Some(a),
            _ => None,
        },
    );
    #[cfg(feature = "trainer")]
    round_trips(
        "bench",
        [
            BenchSpec::default(),
            BenchSpec {
                model: "m".into(),
                batch_size: 4,
                seq_len: 1024,
            },
        ],
        |c| match c {
            Commands::Bench(a) => Some(a),
            _ => None,
        },
    );
}

#[cfg(all(feature = "lora", feature = "trainer"))]
#[test]
fn eval_spec_round_trips_every_field() {
    round_trips(
        "eval",
        [
            EvalSpec {
                model: "m".into(),
                dataset: "d".into(),
                ..Default::default()
            },
            EvalSpec {
                model: "m".into(),
                dataset: "q.jsonl".into(),
                task: Some("mmlu".into()),
                fewshot: Some(3),
                lora: Some("adapter".into()),
                max_seq_len: 4096,
                num_samples: 100,
                seed: 7,
                batch_size: 8,
                max_gen_tokens: 128,
                output: Some("results.json".into()),
                log_samples: true,
                json: true,
            },
        ],
        |c| match c {
            Commands::Eval(a) => Some(a),
            _ => None,
        },
    );
}

/// The server's API keys are not a spec field: they stay on the command line
/// the operator typed (or in the environment), never in an argv built from a
/// spec.
#[cfg(feature = "serve")]
#[test]
fn serve_spec_round_trips_every_field_but_the_keys() {
    let busy = ServeSpec {
        model: "m".into(),
        tts_model: Some("speech".into()),
        tts_voice: vec!["nick=nick.wav".into(), "ana=ana.wav".into()],
        allowed_controls: vec!["laugh".into(), "whisper".into()],
        stt_model: Some("asr".into()),
        stt_aligner: Some("aligner".into()),
        image_model: Some("image".into()),
        image_quant: "q8".into(),
        image_gen_model: Some("flux".into()),
        image_gen_quant: "q4".into(),
        music_model: Some("music".into()),
        music_precision: "8bit".into(),
        music_staged: true,
        video_model: Some("video".into()),
        video_precision: "q8".into(),
        video_staged: true,
        host: "0.0.0.0".into(),
        port: 9000,
        cors_origin: vec!["https://a.example".into(), "*".into()],
        request_timeout: 60,
        cache_limit: 64,
        max_seq_len: Some(8192),
        auto_layers: false,
        resident_layers: Some(7),
        experts_dir: Some("experts".into()),
        ple_model: Some("donor".into()),
        ple_offload: "on".into(),
        lora: Some("adapter".into()),
        fp8: true,
        isq: Some("dynamic-q4".into()),
        kv_quant: Some(4),
        no_kv_quant: true,
        kv_group_size: 32,
        kv_turboquant: true,
        kv_turboquant_preset: Some("q2_5".into()),
        ane: true,
        ane_max_seq_len: 2048,
        draft_model: Some("draft".into()),
        mtp: true,
        mtp_model: Some("head".into()),
        draft_tokens: Some(5),
        pld: true,
        speculate: Some("auto".into()),
        draft_tree_budget: Some(12),
        continuous_batch: true,
        cb_max_slots: 4,
        cb_max_queue_depth: 16,
        cb_block_size: 16,
        cb_max_blocks: 100,
        cb_exact: true,
        adapter: vec!["sql=/tmp/sql".into()],
        max_adapters: 8,
        kv_k_bits: Some(4),
        kv_v_bits: Some(2),
        max_concurrent: 32,
        max_body_bytes: 33_554_432,
        max_choices: 4,
        prefix_cache_entries: Some(32),
        prefix_cache_mb: Some(1024),
        prefix_cache_disk: Some("/tmp/prefix-cache".into()),
        prefix_cache_disk_mb: Some(8192),
        pd_role: "prefill".into(),
        prefill_bind: Some("127.0.0.1:9100".into()),
        prefill_peer: None,
        kv_codec: "symmetric_int8".into(),
        moe_top_k: Some(16),
        moe_norm_rescale: true,
        loop_layers: Some("12-27:2".into()),
        expert_cache_mb: Some(4096),
        target_ram_gb: Some(16.0),
        pin_expert_cache: true,
        expert_cache_policy: Some("expected-reuse".into()),
        cache_route: true,
        ple_cache_mb: Some(64),
        expert_prefetch: "on".into(),
        residency_bias: Some(0.25),
        adaptive_verify: true,
        max_models: 4,
        dynamic: true,
        dist: Some("tensor".into()),
        peer: vec!["mac2=http://10.0.0.2:8080".into()],
        lan: true,
        web_search: true,
        check_request: Some("req.json".into()),
    };
    let plain = ServeSpec {
        model: "m".into(),
        ..Default::default()
    };
    // A server that only speaks has no language model.
    let speech_only = ServeSpec {
        tts_model: Some("speech".into()),
        ..Default::default()
    };
    let transcription_only = ServeSpec {
        stt_model: Some("asr".into()),
        ..Default::default()
    };
    let image_only = ServeSpec {
        image_model: Some("image".into()),
        ..Default::default()
    };
    let music_only = ServeSpec {
        music_model: Some("music".into()),
        ..Default::default()
    };
    let auto = ServeSpec {
        auto_layers: true,
        target_ram_gb: Some(0.25),
        ..plain.clone()
    };
    for spec in [
        plain,
        busy,
        auto,
        speech_only,
        transcription_only,
        image_only,
        music_only,
    ] {
        let Ok(Commands::Serve(args)) = try_parse("serve", spec.to_argv()) else {
            panic!("serve argv failed to parse")
        };
        let (parsed, keys) = args.into_spec();
        assert_eq!(json(&parsed), json(&spec));
        assert!(keys.is_empty());
    }
    assert!(!ServeSpec::argv_flags().contains(&"--api-key"));
    let Ok(Commands::Serve(args)) = try_parse(
        "serve",
        ["--model", "m", "--api-key", "k1", "--api-key", "k2"]
            .map(String::from)
            .to_vec(),
    ) else {
        panic!("--api-key is a serve flag")
    };
    assert_eq!(args.into_spec().1, ["k1", "k2"]);
}

#[cfg(feature = "trainer")]
#[test]
fn train_mtp_and_draft_specs_round_trip_every_field_resume_included() {
    use pmetal_core::jobs::{TrainDraftSpec, TrainMtpSpec};
    round_trips(
        "train-mtp",
        [
            TrainMtpSpec {
                model: "m".into(),
                shards: vec!["a.bin".into()],
                ..Default::default()
            },
            TrainMtpSpec {
                model: "m".into(),
                family: "gemma4".into(),
                init_mtp: None,
                mtp_layers: 2,
                assistant_layers: 3,
                num_assistant_tokens: 4,
                shards: vec!["a.bin".into(), "b.bin".into()],
                eos_token_id: 2,
                output: "out".into(),
                seq_len: 256,
                batch_size: 2,
                steps: 50,
                learning_rate: 1e-4,
                min_lr: 1e-6,
                warmup_steps: 5,
                lr_schedule: "wsd".into(),
                weight_decay: 0.02,
                max_grad_norm: 0.5,
                checkpoint_every: 10,
                log_every: 2,
                seed: 7,
                resume: Some("out/checkpoints/step_10".into()),
            },
        ],
        |c| match c {
            Commands::TrainMtp(a) => Some(a),
            _ => None,
        },
    );
    round_trips(
        "train-draft",
        [
            TrainDraftSpec {
                target: "t".into(),
                draft_config: Some("c.json".into()),
                shards: vec!["a.bin".into()],
                ..Default::default()
            },
            TrainDraftSpec {
                target: "t".into(),
                draft: None,
                draft_config: None,
                shards: vec!["a.bin".into(), "b.bin".into()],
                eos_token_id: 2,
                output: "out".into(),
                seq_len: 256,
                batch_size: 2,
                steps: 50,
                learning_rate: 1e-4,
                min_lr: 1e-6,
                warmup_steps: 5,
                lr_schedule: "linear".into(),
                weight_decay: 0.02,
                max_grad_norm: 0.5,
                checkpoint_every: 10,
                log_every: 2,
                seed: 7,
                resume: Some("out".into()),
            },
        ],
        |c| match c {
            Commands::TrainDraft(a) => Some(a),
            _ => None,
        },
    );
}

/// A resumed run continues from its own checkpoint: naming the weights to
/// start from as well is a contradiction, refused by the parser and by a spec
/// that did not come through it.
#[cfg(feature = "trainer")]
#[test]
fn resume_and_a_starting_point_are_one_or_the_other() {
    use pmetal_core::jobs::{TrainDraftSpec, TrainMtpSpec};
    let argv = |extra: &[&str]| {
        let mut v: Vec<String> = ["--model", "m", "--shards", "a.bin"]
            .map(String::from)
            .to_vec();
        v.extend(extra.iter().map(|s| s.to_string()));
        v
    };
    assert!(try_parse("train-mtp", argv(&["--resume", "out"])).is_ok());
    assert!(try_parse("train-mtp", argv(&["--resume", "out", "--init-mtp", "x"])).is_err());
    let draft = |extra: &[&str]| {
        let mut v: Vec<String> = ["--target", "t", "--shards", "a.bin"]
            .map(String::from)
            .to_vec();
        v.extend(extra.iter().map(|s| s.to_string()));
        v
    };
    assert!(try_parse("train-draft", draft(&["--resume", "out"])).is_ok());
    assert!(try_parse("train-draft", draft(&["--resume", "out", "--draft", "d"])).is_err());

    let mut mtp = TrainMtpSpec {
        model: "m".into(),
        shards: vec!["a".into()],
        resume: Some("out".into()),
        init_mtp: Some("x".into()),
        ..Default::default()
    };
    assert!(mtp.normalize().is_err());
    let mut draft_spec = TrainDraftSpec {
        target: "t".into(),
        shards: vec!["a".into()],
        resume: Some("out".into()),
        draft: Some("d".into()),
        ..Default::default()
    };
    assert!(draft_spec.normalize().is_err());
}

#[test]
fn expert_prefetch_flag_accepts_auto_on_off_and_rejects_invalid() {
    for mode in ["auto", "on", "off"] {
        let spec = InferSpec {
            model: "m".into(),
            prompt: "hi".into(),
            expert_prefetch: mode.into(),
            ..Default::default()
        };
        let Commands::Infer(args) =
            try_parse("infer", spec.to_argv()).expect("valid --expert-prefetch")
        else {
            panic!("not infer");
        };
        assert_eq!(args.expert_prefetch, mode);
    }
    let bad = [
        "--model",
        "m",
        "--prompt",
        "hi",
        "--expert-prefetch",
        "always",
    ]
    .map(String::from)
    .to_vec();
    assert!(try_parse("infer", bad).is_err());
}
