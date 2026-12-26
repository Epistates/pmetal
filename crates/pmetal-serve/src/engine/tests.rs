use super::*;
use pmetal_models::architectures::llama::{LlamaConfig, LlamaForCausalLM};
use pmetal_models::architectures::nemotron_h::{NemotronHConfig, NemotronHForCausalLM};
use tokenizers_legacy::models::wordlevel::WordLevel;
use tokenizers_legacy::pre_tokenizers::whitespace::Whitespace;

/// A single-file model (a GGUF) has no sibling configuration to read, and
/// serving it is not a warning about a directory it is not.
#[test]
fn a_single_file_model_has_the_default_embedding_settings() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("model.gguf");
    std::fs::write(&file, b"GGUF").unwrap();
    let defaults = retrieval::EmbeddingProfile::read(&file, "model.gguf").defaults;
    assert!(defaults.normalize);
    assert_eq!(defaults.max_input_tokens, None);
    assert!(matches!(
        defaults.pooling,
        pmetal_models::pooling::PoolingMode::Mean
    ));
}

fn dense_config(hidden_size: u64, num_layers: u64, vocab_size: u64) -> serde_json::Value {
    serde_json::json!({
        "model_type": "llama",
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab_size,
        "num_experts": 0,
        "num_local_experts": 0
    })
}

fn tiny_nemotron_h_config() -> NemotronHConfig {
    serde_json::from_value(serde_json::json!({
        "vocab_size": 1000,
        "hidden_size": 128,
        "intermediate_size": 256,
        "max_position_embeddings": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "mamba_num_heads": 4,
        "mamba_head_dim": 32,
        "ssm_state_size": 16,
        "n_groups": 2,
        "chunk_size": 16,
        "tie_word_embeddings": true,
        "hybrid_override_pattern": "M*-E",
        "moe_intermediate_size": 64,
        "moe_shared_expert_intermediate_size": 96,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1
    }))
    .unwrap()
}

fn tiny_llama_config() -> LlamaConfig {
    LlamaConfig {
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(8),
        max_position_embeddings: 64,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: None,
        hidden_act: "silu".to_string(),
        tie_word_embeddings: true,
        ..Default::default()
    }
}

/// Which checkpoints read images, and what the 400 says for the rest.
#[test]
fn vision_is_detected_from_the_checkpoint() {
    let why = |config: serde_json::Value| {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        match Vision::detect(dir.path()) {
            Vision::Unsupported(why) => why,
            Vision::Qwen3_5 { .. }
            | Vision::Mllama { .. }
            | Vision::Glimmer(_)
            | Vision::Inkling2 { .. }
            | Vision::Gemma4 { .. } => "reads images".into(),
        }
    };
    let mut glimmer: serde_json::Value = serde_json::from_str(include_str!(
        "../../../pmetal-models/tests/fixtures/glimmer-vision/config.json"
    ))
    .unwrap();
    glimmer["model_type"] = serde_json::json!("muse_glimmer");
    for video in [None, Some(30), Some(31), Some(4294967296u64)] {
        glimmer["video_token_id"] = serde_json::json!(video);
        assert_eq!(why(glimmer.clone()), "reads images");
    }
    glimmer["image_token_id"] = serde_json::json!(4294967296u64);
    assert!(why(glimmer).contains("image_token_id"));
    assert_ne!(
        why(serde_json::json!({"model_type":"muse_glimmer_text"})),
        "reads images"
    );
    assert_eq!(
        why(serde_json::json!({"model_type": "llama"})),
        "it is a text-only model"
    );
    assert_eq!(
        why(serde_json::json!({"model_type": "gemma4", "hidden_size": 256, "vision_config": {}})),
        "reads images"
    );
    assert_eq!(
        why(serde_json::json!({"model_type": "llava", "vision_config": {}})),
        "pmetal does not run the vision tower of llava checkpoints in generation"
    );
    assert_eq!(
        why(serde_json::json!({"model_type": "mllama", "vision_config": {}})),
        "reads images"
    );
    assert!(
        why(serde_json::json!({"model_type": "qwen3_5", "text_config": {}}))
            .contains("text-only model")
    );
    let missing = tempfile::tempdir().unwrap();
    assert!(matches!(
        Vision::detect(missing.path()),
        Vision::Unsupported(why) if why == "it has no config.json"
    ));
}

#[test]
fn test_estimate_parameter_count() {
    let config = dense_config(1024, 24, 32768);
    let estimated = estimate_parameter_count(&config).unwrap();
    assert_eq!(estimated, 12 * 1024 * 1024 * 24 + 1024 * 32768);
}

/// `--ane` is an instruction: a small model is run on the ANE as asked
/// (with a warning that the GPU is faster), not quietly on the GPU.
#[test]
fn test_select_accelerated_backend_honours_ane_for_a_small_model() {
    let mut config = dense_config(1024, 24, 32768);
    config["model_type"] = serde_json::json!("qwen3");
    assert_eq!(
        select_accelerated_backend(&config, true),
        Ok(PreferredGenerationBackend::Ane)
    );
}

#[test]
fn test_select_accelerated_backend_prefers_ane_for_large_dense_model() {
    let mut config = dense_config(8192, 80, 128_256);
    config["model_type"] = serde_json::json!("qwen3");
    assert_eq!(
        select_accelerated_backend(&config, true),
        Ok(PreferredGenerationBackend::Ane)
    );
}

/// The ANE inference engine is Qwen3-shaped: a Llama served there ran with
/// q/k norms it doesn't have (#34). Asked for with `--ane`, it is an error
/// that names the reason, not a quiet GPU run.
#[test]
fn test_select_accelerated_backend_refuses_a_model_the_ane_cannot_run() {
    let config = dense_config(8192, 80, 128_256);
    let err = select_accelerated_backend(&config, true).unwrap_err();
    assert!(err.starts_with("--ane was asked for"), "{err}");
    let config = serde_json::json!({
        "model_type": "qwen3_next",
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "vocab_size": 151936,
        "num_experts": 0,
        "num_local_experts": 0
    });
    assert!(select_accelerated_backend(&config, true).is_err());
}

#[test]
fn test_select_accelerated_backend_honors_no_ane() {
    let config = dense_config(8192, 80, 128_256);
    assert_eq!(
        select_accelerated_backend(&config, false),
        Ok(PreferredGenerationBackend::Gpu)
    );
}

/// `len` tokens that the length limit ended.
fn token_output(len: usize) -> GenerationOutput {
    GenerationOutput::new(vec![0; len], len, pmetal_models::StopReason::Length)
}

/// An ANE generation that fails after some tokens ends in an error: the
/// tokens it sent stand, nothing is sent twice and no GPU run follows.
#[test]
fn a_failed_ane_run_is_an_error_after_its_tokens_not_a_restart() {
    let (tx, mut rx) = tokio::sync::mpsc::channel(16);
    pump_accelerated(2, &tx, |on_token| {
        for token in [10, 11, 12] {
            assert!(on_token(token));
        }
        Err("the ANE died".to_string())
    });
    drop(tx);
    let mut events = Vec::new();
    while let Ok(event) = rx.try_recv() {
        events.push(event);
    }
    let tokens: Vec<u32> = events
        .iter()
        .filter_map(|e| match e {
            TokenEvent::Token { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(tokens, vec![10, 11, 12]);
    assert!(matches!(
        events.last(),
        Some(TokenEvent::Error(message)) if message.contains("the ANE died")
    ));
    assert!(!events.iter().any(|e| matches!(e, TokenEvent::Done { .. })));
}

#[test]
fn a_finished_ane_run_reports_its_tokens_and_done() {
    let (tx, mut rx) = tokio::sync::mpsc::channel(16);
    pump_accelerated(2, &tx, |on_token| {
        on_token(5);
        on_token(6);
        Ok(token_output(4))
    });
    drop(tx);
    let mut events = Vec::new();
    while let Ok(event) = rx.try_recv() {
        events.push(event);
    }
    assert_eq!(events.len(), 3);
    assert!(matches!(
        &events[2],
        TokenEvent::Done { finish_reason, metrics, .. }
            if finish_reason == "length" && metrics.completion_tokens == 2 && metrics.prompt_tokens == 2
    ));
}

#[test]
fn cancelled_ane_request_skips_queued_work() {
    let (tx, rx) = tokio::sync::mpsc::channel(2);
    drop(rx);
    pump_accelerated(1, &tx, |_| panic!("cancelled request started prefill"));
}

#[test]
fn a_client_that_leaves_stops_an_ane_run() {
    let (tx, rx) = tokio::sync::mpsc::channel(16);
    let mut stopped = false;
    pump_accelerated(1, &tx, |on_token| {
        assert!(on_token(0));
        drop(rx);
        stopped = !on_token(1);
        Ok(token_output(2))
    });
    assert!(stopped, "the callback must say the receiver is gone");
}

#[test]
fn test_build_generation_config_merges_request_params() {
    let params = SamplingParams {
        max_tokens: 64,
        temperature: 0.8,
        top_k: None,
        top_p: None,
        min_p: None,
        repetition_penalty: None,
        frequency_penalty: None,
        presence_penalty: None,
        seed: Some(7),
        extra_stop_token_ids: vec![99],
        stop_sequences: vec![],
        logprobs_top_n: None,
        prompt_logprobs_top_n: None,
        logit_bias: Vec::new(),
        constraint: None,
        thinking_budget: None,
        adapter: None,
    };

    let config = build_generation_config_from_parts(&[1, 2], 32, &params);

    assert_eq!(config.max_new_tokens, 32);
    assert!(config.do_sample);
    assert_eq!(config.seed, Some(7));
    assert_eq!(config.stop_tokens, vec![1, 2, 99]);
}

#[test]
fn create_request_caches_allocates_mamba_cache_for_hybrid_models() {
    let model_dir = tempfile::tempdir().unwrap();
    let model =
        DynamicModel::NemotronH(NemotronHForCausalLM::new(tiny_nemotron_h_config()).unwrap());
    let (cache, mamba_cache) = InferenceEngine::create_request_caches(
        &model,
        model_dir.path(),
        64,
        CacheModeRequest::default(),
    );

    assert_eq!(cache.config().max_seq_len, 64);
    assert!(mamba_cache.is_some());
}

#[test]
fn continuous_cache_config_honors_the_cache_request() {
    let model_dir = tempfile::tempdir().unwrap();
    let override_mode = pmetal_cache::kv_cache::CacheMode::TurboQuant {
        config: pmetal_cache::kv_cache::TurboQuantConfig::uniform(4, 4),
    };
    let engine = InferenceEngine::new_with_backend(
        || {
            Ok(DynamicModel::Llama(LlamaForCausalLM::new(
                tiny_llama_config(),
            )?))
        },
        test_tokenizer(),
        "tiny-llama".into(),
        model_dir.path(),
        64,
        false,
        1024,
    )
    .unwrap()
    .with_cache_request(CacheModeRequest {
        kv_quant: Some(4),
        kv_turboquant: true,
        ..CacheModeRequest::default()
    });

    let cfg = engine.create_continuous_cache_config().unwrap();
    assert_eq!(cfg.mode, override_mode);
}

#[test]
fn batch_queue_rejects_overflow_before_the_model_thread_runs() {
    let model_dir = tempfile::tempdir().unwrap();
    let engine = InferenceEngine::new_with_backend(
        || {
            Ok(DynamicModel::Llama(LlamaForCausalLM::new(
                tiny_llama_config(),
            )?))
        },
        test_tokenizer(),
        "tiny-llama".into(),
        model_dir.path(),
        64,
        false,
        1024,
    )
    .unwrap();
    engine
        .enable_continuous_batching_auto(crate::continuous_batch::BatcherConfig {
            max_queue_depth: 1,
            ..Default::default()
        })
        .unwrap();
    let (release, gate) = std::sync::mpsc::channel();
    engine
        .model
        .submit(move |_| {
            let _ = gate.recv_timeout(std::time::Duration::from_secs(10));
        })
        .unwrap();
    let first = engine.generate_batched(&[1], greedy(2)).unwrap();
    assert!(matches!(
        engine.generate_batched(&[2], greedy(2)),
        Err(ServeError::Busy)
    ));
    drop(first);
    release.send(()).unwrap();
    engine.model.call(|_| ()).unwrap();
    let _replacement = engine.generate_batched(&[3], greedy(2)).unwrap();
}

/// Tiny Qwen 3.5 (gated-delta-net + attention): its decode step keeps
/// state of its own per sequence besides the caller's caches.
const TINY_QWEN3_NEXT: &str = r#"{
    "model_type": "qwen3_next",
    "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
    "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
    "head_dim": 16, "linear_num_value_heads": 2, "linear_num_key_heads": 1,
    "linear_key_head_dim": 32, "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4, "full_attention_interval": 2,
    "num_experts": 0, "num_experts_per_tok": 0, "decoder_sparse_step": 1,
    "moe_intermediate_size": 16, "shared_expert_intermediate_size": 32,
    "mlp_only_layers": [], "norm_topk_prob": false, "tie_word_embeddings": true,
    "max_position_embeddings": 256, "rms_norm_eps": 1e-6, "rope_theta": 10000.0
}"#;

/// Tiny Granite 4.0-H (Mamba-2 + NoPE attention, routed experts plus a
/// shared MLP): all of its recurrent state is in the caller's cache.
const TINY_GRANITE_HYBRID: &str = r#"{
    "model_type": "granitemoehybrid",
    "vocab_size": 64, "hidden_size": 32, "intermediate_size": 16,
    "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
    "layer_types": ["mamba", "attention", "mamba", "mamba"],
    "position_embedding_type": "nope",
    "num_local_experts": 4, "num_experts_per_tok": 2, "shared_intermediate_size": 24,
    "mamba_n_heads": 8, "mamba_d_state": 8, "mamba_chunk_size": 4,
    "embedding_multiplier": 12.0, "residual_multiplier": 0.22,
    "logits_scaling": 6.0, "attention_multiplier": 0.125,
    "tie_word_embeddings": true,
    "max_position_embeddings": 256, "rms_norm_eps": 1e-5
}"#;

/// Continuous batching on a hybrid or local model gives each request exactly what
/// it gets alone. Every slot carries its own recurrent state, so four
/// requests through two slots, decoded in alternation and then reusing
/// the rows, must match their single-request greedy replies token for
/// token. Without per-slot state the recurrent layers ran stateless, and
/// the slots shared Qwen 3.5's decode state.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn continuous_batching_on_hybrid_models_matches_single_requests() {
    let model_dir = tempfile::tempdir().unwrap();
    type Load = fn() -> anyhow::Result<DynamicModel>;
    let models: [(&str, Load); 4] = [
        ("gpt_oss", || {
            use pmetal_models::architectures::gpt_oss::{GptOssConfig, GptOssForCausalLM};
            Ok(DynamicModel::GptOss(GptOssForCausalLM::new(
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
                    sliding_window: 2,
                    ..Default::default()
                },
            )?))
        }),
        ("qwen3_next", || {
            Ok(DynamicModel::from_config(TINY_QWEN3_NEXT)?)
        }),
        ("nemotron_h", || {
            Ok(DynamicModel::NemotronH(NemotronHForCausalLM::new(
                tiny_nemotron_h_config(),
            )?))
        }),
        ("granitemoehybrid", || {
            Ok(DynamicModel::from_config(TINY_GRANITE_HYBRID)?)
        }),
    ];
    let prompts: [&[u32]; 4] = [&[1, 2, 3, 1], &[2, 3], &[3, 1, 2, 2, 1], &[1, 1, 1]];
    for (name, load) in models {
        let engine = InferenceEngine::new_with_backend(
            load,
            test_tokenizer(),
            name.into(),
            model_dir.path(),
            64,
            false,
            1024,
        )
        .unwrap();
        if name == "gpt_oss" {
            let layout = engine.create_continuous_cache_config().unwrap();
            assert_eq!(layout.sliding_window_for(0), Some(2));
            assert_eq!(layout.sliding_window_for(1), None);
        }
        // Each token's log-probability as well: a tiny random model
        // can repeat one token whatever its state, but not with the same
        // probabilities.
        let params = SamplingParams {
            logprobs_top_n: Some(0),
            ..greedy(6)
        };
        let mut expected = Vec::new();
        for prompt in prompts {
            let (tokens, logprobs, ..) = engine.generate(prompt, params.clone()).await.unwrap();
            let logprobs: Vec<f32> = logprobs.unwrap().iter().map(|e| e.logprob).collect();
            expected.push((tokens, logprobs));
        }
        engine
            .enable_continuous_batching_auto(crate::continuous_batch::BatcherConfig {
                max_slots: 2,
                ..Default::default()
            })
            .unwrap();
        for round in 0..2 {
            let streams: Vec<_> = prompts
                .iter()
                .map(|prompt| engine.generate_batched(prompt, params.clone()).unwrap())
                .collect();
            for ((stream, (want, want_logprobs)), prompt) in
                streams.into_iter().zip(&expected).zip(prompts)
            {
                let (got, got_logprobs) = collect_stream_with_logprobs(stream).await;
                assert_eq!(
                    &got, want,
                    "{name}, round {round}: batched reply to {prompt:?}"
                );
                for (step, (g, w)) in got_logprobs.iter().zip(want_logprobs).enumerate() {
                    assert!(
                        (g - w).abs() < 1e-4,
                        "{name}, round {round}: reply to {prompt:?}, token {step} has \
                         log-probability {g} batched and {w} alone"
                    );
                }
            }
        }
    }
}

async fn collect_stream_with_logprobs(
    mut rx: tokio::sync::mpsc::Receiver<TokenEvent>,
) -> (Vec<u32>, Vec<f32>) {
    let (mut tokens, mut logprobs) = (Vec::new(), Vec::new());
    while let Some(event) = rx.recv().await {
        match event {
            TokenEvent::Token { id, logprob } => {
                tokens.push(id);
                logprobs.push(logprob.expect("requested logprobs").logprob);
            }
            TokenEvent::Done { .. } => return (tokens, logprobs),
            TokenEvent::PromptLogprobs(_) => {}
            TokenEvent::Error(e) => panic!("stream failed: {e}"),
        }
    }
    panic!("stream closed without Done");
}

/// A request's `logit_bias` reaches the generation config the sampler is
/// built from, and a bias outside OpenAI's [-100, 100] is refused.
#[test]
fn logit_bias_reaches_the_sampler_and_is_range_checked() {
    let params = SamplingParams {
        logit_bias: vec![(5, -100.0), (9, 3.5)],
        ..greedy(8)
    };
    let config = build_generation_config_from_parts(&[2], 64, &params);
    assert_eq!(config.logit_bias, vec![(5, -100.0), (9, 3.5)]);
    assert_eq!(config.sampling_params().logit_bias, config.logit_bias);
    assert!(InferenceEngine::validate_params(&params, 64).is_ok());

    let too_big = SamplingParams {
        logit_bias: vec![(5, 101.0)],
        ..greedy(8)
    };
    assert!(InferenceEngine::validate_params(&too_big, 64).is_err());
    let not_finite = SamplingParams {
        logit_bias: vec![(5, f32::NAN)],
        ..greedy(8)
    };
    assert!(InferenceEngine::validate_params(&not_finite, 64).is_err());
}

fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams {
        max_tokens,
        temperature: 0.0,
        top_k: None,
        top_p: None,
        min_p: None,
        repetition_penalty: None,
        frequency_penalty: None,
        presence_penalty: None,
        seed: None,
        extra_stop_token_ids: vec![],
        stop_sequences: vec![],
        logprobs_top_n: None,
        prompt_logprobs_top_n: None,
        logit_bias: Vec::new(),
        constraint: None,
        thinking_budget: None,
        adapter: None,
    }
}

async fn collect_stream(mut rx: tokio::sync::mpsc::Receiver<TokenEvent>) -> Vec<u32> {
    let mut tokens = Vec::new();
    while let Some(event) = rx.recv().await {
        match event {
            TokenEvent::Token { id, .. } => tokens.push(id),
            TokenEvent::Done { .. } => return tokens,
            TokenEvent::PromptLogprobs(_) => {}
            TokenEvent::Error(e) => panic!("stream failed: {e}"),
        }
    }
    panic!("stream closed without Done");
}

/// Requests arrive on whatever thread the runtime picks, many at once and
/// after idle gaps, and every one of them must see the same model. On
/// tokio's blocking pool the second concurrent request evaluated the
/// prefix-cache snapshot the first had made on another thread and failed
/// with "There is no Stream(gpu, N) in current thread".
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn requests_from_every_thread_share_one_model() {
    let model_dir = tempfile::tempdir().unwrap();
    let engine = Arc::new(
        InferenceEngine::new_with_backend(
            || {
                Ok(DynamicModel::Llama(LlamaForCausalLM::new(
                    tiny_llama_config(),
                )?))
            },
            test_tokenizer(),
            "tiny-llama".into(),
            model_dir.path(),
            64,
            false,
            1024,
        )
        .unwrap(),
    );
    let prompt = [1u32, 2, 3, 1, 2];
    let (expected, ..) = engine.generate(&prompt, greedy(6)).await.unwrap();

    let mut tasks = Vec::new();
    for i in 0..8 {
        let engine = Arc::clone(&engine);
        tasks.push(tokio::spawn(async move {
            if i % 2 == 0 {
                engine.generate(&prompt, greedy(6)).await.unwrap().0
            } else {
                collect_stream(engine.generate_streaming(&prompt, greedy(6))).await
            }
        }));
    }
    for task in tasks {
        assert_eq!(task.await.unwrap(), expected);
    }
    let embeddings = engine
        .embed(&[vec![1, 2]], pmetal_models::pooling::PoolingMode::Mean)
        .await
        .unwrap();
    assert_eq!(embeddings[0].len(), 32);
}

fn test_tokenizer() -> pmetal_data::Tokenizer {
    let model = WordLevel::builder()
        .vocab(
            [
                ("<unk>".to_string(), 0),
                ("alpha".to_string(), 1),
                ("beta".to_string(), 2),
                ("gamma".to_string(), 3),
            ]
            .into_iter()
            .collect(),
        )
        .unk_token("<unk>".to_string())
        .build()
        .expect("wordlevel");
    let mut tokenizer = tokenizers_legacy::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    let json = tokenizer.to_string(false).expect("serialize tokenizer");
    pmetal_data::Tokenizer::from_bytes(json.as_bytes()).expect("wrapper tokenizer")
}

fn detect_stop_sequence_suffix<'a>(
    tokenizer: &pmetal_data::Tokenizer,
    generated: &[u32],
    stops: &'a [String],
) -> Option<&'a str> {
    let (&last, prefix) = generated.split_last()?;
    let mut window = StopWindow::new(stops.to_vec());
    for &token in prefix {
        window.push(tokenizer, token);
    }
    let matched = window.push(tokenizer, last)?;
    stops.iter().find(|s| *s == matched).map(String::as_str)
}

#[test]
fn stop_window_storage_tracks_the_pattern_instead_of_the_budget() {
    let tokenizer = subword_tokenizer();
    let mut none = StopWindow::new(vec![]);
    let mut window = StopWindow::new(vec!["END".into()]);
    for _ in 0..1024 {
        assert_eq!(none.push(&tokenizer, 1), None);
        assert_eq!(window.push(&tokenizer, 1), None);
        assert!(window.tokens.len() <= 14);
    }
    assert_eq!(none.tokens.capacity(), 0);
    assert_eq!(window.push(&tokenizer, 2), None);
    assert_eq!(window.push(&tokenizer, 3), Some("END"));
}

#[test]
fn detect_stop_sequence_suffix_matches_multi_token_tail() {
    let tokenizer = test_tokenizer();
    let generated = vec![1, 2, 3];

    let stops = ["beta gamma".to_string()];
    let matched = detect_stop_sequence_suffix(&tokenizer, &generated, &stops);

    assert_eq!(matched, Some("beta gamma"));
}

/// A tokenizer whose tokens are pieces of words and whose decoding
/// joins them with nothing between, as a byte-level BPE's does.
fn subword_tokenizer() -> pmetal_data::Tokenizer {
    let model = WordLevel::builder()
        .vocab(
            [
                ("<unk>".to_string(), 0),
                ("so".to_string(), 1),
                (" E".to_string(), 2),
                ("ND".to_string(), 3),
                (" END".to_string(), 4),
                ("ne".to_string(), 5),
            ]
            .into_iter()
            .collect(),
        )
        .unk_token("<unk>".to_string())
        .build()
        .expect("wordlevel");
    let mut tokenizer = tokenizers_legacy::Tokenizer::new(model);
    tokenizer.with_decoder(Some(tokenizers_legacy::decoders::fuse::Fuse::new()));
    let json = tokenizer.to_string(false).expect("serialize tokenizer");
    pmetal_data::Tokenizer::from_bytes(json.as_bytes()).expect("wrapper tokenizer")
}

/// A stop sequence that starts in the middle of a token is still a stop:
/// `END` arriving as ` E` then `ND` used to match nothing (no run of
/// whole tokens decodes to exactly `END`) and the generation went on.
#[test]
fn detect_stop_sequence_suffix_matches_a_sequence_that_starts_mid_token() {
    let tokenizer = subword_tokenizer();
    let stop = ["END".to_string()];
    assert_eq!(
        detect_stop_sequence_suffix(&tokenizer, &[1, 2, 3], &stop),
        Some("END")
    );
    // A token that holds the whole of it, space included.
    assert_eq!(
        detect_stop_sequence_suffix(&tokenizer, &[1, 5, 4], &stop),
        Some("END")
    );
    // Not there yet, or already past.
    assert_eq!(
        detect_stop_sequence_suffix(&tokenizer, &[1, 2], &stop),
        None
    );
    assert_eq!(
        detect_stop_sequence_suffix(&tokenizer, &[1, 2, 3, 5], &stop),
        None
    );
}

/// Only the tail is decoded, so a long generation is not decoded in
/// full at every token, and a stop sequence at its end is still found.
#[test]
fn detect_stop_sequence_suffix_finds_a_match_at_the_end_of_a_long_generation() {
    let tokenizer = subword_tokenizer();
    let mut generated = [1u32, 5].repeat(5000);
    generated.extend([2, 3]);
    assert_eq!(
        detect_stop_sequence_suffix(&tokenizer, &generated, &["END".to_string()]),
        Some("END")
    );
}

#[test]
fn detect_stop_sequence_suffix_prefers_longest_match() {
    let tokenizer = test_tokenizer();
    let generated = vec![1, 2, 3];

    let stops = ["gamma".to_string(), "beta gamma".to_string()];
    let matched = detect_stop_sequence_suffix(&tokenizer, &generated, &stops);
    assert_eq!(matched, Some("beta gamma"));
}

#[test]
fn engine_waits_for_overlapping_stop_sequences() {
    let tokenizer = subword_tokenizer();
    for longer in ["ENDne", "so ENDne"] {
        let stops = ["END".to_string(), longer.to_string()];
        assert_eq!(
            detect_stop_sequence_suffix(&tokenizer, &[1, 2, 3], &stops),
            None
        );
        assert_eq!(
            detect_stop_sequence_suffix(&tokenizer, &[1, 2, 3, 5], &stops),
            Some(longer)
        );
    }
}

#[test]
fn hybrid_prefill_boundaries_include_periodic_tail_retry_and_final_marks() {
    // Short prompts (<= 512): retry mark (len - 1) and final mark (len).
    assert_eq!(
        InferenceEngine::hybrid_prefill_boundaries(0, 1, 8192),
        vec![1]
    );
    assert_eq!(
        InferenceEngine::hybrid_prefill_boundaries(0, 10, 8192),
        vec![9, 10]
    );
    assert_eq!(
        InferenceEngine::hybrid_prefill_boundaries(9, 10, 8192),
        vec![10]
    );
    assert_eq!(
        InferenceEngine::hybrid_prefill_boundaries(0, 300, 8192),
        vec![299, 300]
    );

    // Medium prompt (> 512 and < 4096): tail mark (len - 256), retry mark (len - 1), final (len).
    assert_eq!(
        InferenceEngine::hybrid_prefill_boundaries(0, 600, 8192),
        vec![344, 599, 600]
    );
    assert_eq!(
        InferenceEngine::hybrid_prefill_boundaries(344, 600, 8192),
        vec![599, 600]
    );

    // Long prompt: periodic stride `(max_seq_len / 16).max(4096)` + tail + retry + final.
    let bounds = InferenceEngine::hybrid_prefill_boundaries(0, 9000, 65_536);
    assert_eq!(bounds, vec![4096, 8192, 8744, 8999, 9000]);
    assert!(bounds.windows(2).all(|w| w[0] < w[1]));

    // Resuming from a cached periodic mark excludes already-cached boundaries.
    assert_eq!(
        InferenceEngine::hybrid_prefill_boundaries(4096, 9000, 65_536),
        vec![8192, 8744, 8999, 9000]
    );

    // Exact alignment with tail mark deduplicates cleanly.
    assert_eq!(
        InferenceEngine::hybrid_prefill_boundaries(0, 4352, 8192),
        vec![4096, 4351, 4352]
    );
}

#[test]
fn stalled_stream_reserves_a_terminal_error_without_polling() {
    let params = SamplingParams {
        max_tokens: 4096,
        logprobs_top_n: Some(20),
        prompt_logprobs_top_n: Some(0),
        ..Default::default()
    };
    let capacity = stream_capacity(&params);
    assert_eq!(capacity, 104);
    let (tx, mut rx) = tokio::sync::mpsc::channel(capacity);
    assert!(send_bounded(&tx, TokenEvent::PromptLogprobs(vec![])));
    pump_accelerated(1, &tx, |emit| {
        for id in 0..102 {
            assert!(emit(id));
        }
        assert!(!emit(102));
        Ok(token_output(103))
    });
    drop(tx);
    assert!(matches!(rx.try_recv(), Ok(TokenEvent::PromptLogprobs(_))));
    for expected in 0..102 {
        assert!(matches!(rx.try_recv(), Ok(TokenEvent::Token { id, .. }) if id == expected));
    }
    assert!(matches!(rx.try_recv(), Ok(TokenEvent::Error(e)) if e.contains("slow consumer")));
    assert!(rx.try_recv().is_err());
}

#[test]
fn short_stream_can_queue_every_token_and_done() {
    let params = SamplingParams {
        max_tokens: 2,
        ..Default::default()
    };
    let (tx, mut rx) = tokio::sync::mpsc::channel(stream_capacity(&params));
    pump_accelerated(1, &tx, |emit| {
        assert!(emit(1) && emit(2));
        Ok(token_output(2))
    });
    assert_eq!(tx.capacity(), 0);
    assert!(matches!(rx.try_recv(), Ok(TokenEvent::Token { id: 1, .. })));
    assert!(matches!(rx.try_recv(), Ok(TokenEvent::Token { id: 2, .. })));
    assert!(matches!(rx.try_recv(), Ok(TokenEvent::Done { .. })));
}
