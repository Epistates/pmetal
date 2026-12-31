use super::*;
use crate::native_inference::{NativeArch, NativeRuntimeInfo};
use tempfile::tempdir;

fn qwen3_cache_config(max_seq_len: usize) -> KVCacheConfig {
    KVCacheConfig::new(28, max_seq_len, 8, 128)
}

fn spec() -> InferSpec {
    InferSpec {
        model: "org/model".into(),
        prompt: "hello".into(),
        ..InferSpec::default()
    }
}

#[test]
fn a_spec_becomes_the_runner_configuration_it_describes() {
    let spec = InferSpec {
        lora: Some("adapter".into()),
        system: Some("be brief".into()),
        chat: true,
        temperature: Some(0.3),
        top_k: Some(40),
        max_tokens: Some(64),
        seed: Some(7),
        mtp: true,
        mtp_draft_tokens: 5,
        kv_quant: Some(4),
        kv_group_size: 32,
        kv_turboquant: true,
        kv_turboquant_preset: Some("q3_5".into()),
        image: vec!["a.png".into(), "b.png".into()],
        video: vec!["frames".into()],
        video_fps: Some(12.0),
        mode: "coding".into(),
        detect_repetition: true,
        ..spec()
    };
    let config = InferenceRunnerConfig::from_spec(&spec).unwrap();

    assert_eq!(config.prompt, "hello");
    assert_eq!(config.lora_path.as_deref(), Some("adapter"));
    assert_eq!(config.system_message.as_deref(), Some("be brief"));
    assert!(config.chat && config.qwen_mtp && config.detect_repetition);
    assert_eq!(config.qwen_mtp_draft_tokens, 5);
    assert_eq!(config.temperature, Some(0.3));
    assert_eq!(
        (config.top_k, config.max_tokens, config.seed),
        (Some(40), Some(64), Some(7))
    );
    assert_eq!((config.kv_quant, config.kv_group_size), (Some(4), 32));
    assert!(config.kv_turboquant);
    assert_eq!(config.kv_turboquant_preset, Some(TurboQuantPreset::Q3_5));
    assert_eq!(
        config.mode,
        pmetal_data::inference_config::SamplingMode::ThinkingCoding
    );
    assert_eq!(
        config.images,
        [PathBuf::from("a.png"), PathBuf::from("b.png")]
    );
    assert_eq!(config.videos.len(), 1);
    assert_eq!(config.videos[0].frames_dir, PathBuf::from("frames"));
    assert_eq!(config.videos[0].fps, Some(12.0));
    // The caller resolves the models and sets the tools.
    assert!(config.model_path.as_os_str().is_empty());
    assert!(config.mtp_assistant_path.is_none() && config.qwen_mtp_path.is_none());
    assert!(config.tools.is_none());
}

#[test]
fn disabling_thinking_by_kwargs_or_by_flag_is_the_same_thing() {
    let by_flag = InferSpec {
        no_thinking: true,
        ..spec()
    };
    let by_kwargs = InferSpec {
        chat_template_kwargs: Some(r#"{"enable_thinking": false}"#.into()),
        ..spec()
    };
    for spec in [by_flag, by_kwargs] {
        let config = InferenceRunnerConfig::from_spec(&spec).unwrap();
        assert!(config.no_thinking);
        assert_eq!(config.chat_template_kwargs.enable_thinking(), Some(false));
    }
    assert!(
        !InferenceRunnerConfig::from_spec(&spec())
            .unwrap()
            .no_thinking
    );
}

#[test]
fn a_draft_budget_of_zero_still_drafts_one_token() {
    let spec = InferSpec {
        mtp_draft_tokens: 0,
        ..spec()
    };
    let config = InferenceRunnerConfig::from_spec(&spec).unwrap();
    assert_eq!(config.qwen_mtp_draft_tokens, 1);
}

#[test]
fn options_the_runner_cannot_use_are_errors_not_defaults() {
    let bad_preset = InferSpec {
        kv_turboquant_preset: Some("q9_9".into()),
        ..spec()
    };
    let err = InferenceRunnerConfig::from_spec(&bad_preset).unwrap_err();
    assert!(
        err.contains("kv_turboquant_preset") && err.contains("q9_9"),
        "{err}"
    );

    let bad_kwargs = InferSpec {
        chat_template_kwargs: Some("[1, 2]".into()),
        ..spec()
    };
    assert!(InferenceRunnerConfig::from_spec(&bad_kwargs).is_err());

    let bad_mode = InferSpec {
        mode: "wild".into(),
        ..spec()
    };
    assert!(InferenceRunnerConfig::from_spec(&bad_mode).is_err());
}

/// A base model's raw prompt starts with the BOS its tokenizer adds; a
/// rendered chat, which carries its own, does not get a second one.
#[test]
fn a_plain_prompt_starts_with_the_bos_and_a_rendered_one_does_not_double_it() {
    let tokenizer = pmetal_data::tokenizer::testing::byte_level_bpe(&[], &["<s>"], Some("<s>"));
    let bos = tokenizer
        .inner()
        .token_to_id("<s>")
        .expect("<s> is a token");

    let plain = encode_plain_prompt(&tokenizer, "hi").unwrap();
    assert_eq!(
        plain[0], bos,
        "a plain prompt opens with the BOS: {plain:?}"
    );
    assert_eq!(plain.len(), 3, "BOS and two bytes: {plain:?}");

    let rendered = tokenizer.encode("<s>hi").unwrap();
    assert_eq!(rendered.iter().filter(|&&id| id == bos).count(), 1);
    let plain_with_bos = encode_plain_prompt(&tokenizer, "<s>hi").unwrap();
    assert_eq!(plain_with_bos, rendered, "no second BOS");
}

#[test]
fn native_bridge_base_cache_config_preserves_asymmetric_value_dim() {
    let info = NativeRuntimeInfo::uniform(NativeArch::DeepSeek, 61, 1, 512, 64, false);
    let config = native_bridge_base_cache_config(info, 4096);
    assert_eq!(config.num_layers, 61);
    assert_eq!(config.num_kv_heads, 1);
    assert_eq!(config.head_dim, 512);
    assert_eq!(config.value_head_dim, 64);
    assert_eq!(config.dtype, Dtype::Float16);
}

#[test]
fn native_bridge_base_cache_config_models_gemma4_heterogeneous_layers() {
    let info = NativeRuntimeInfo {
        arch: NativeArch::Gemma4,
        num_layers: 30,
        num_kv_layers: 30,
        num_kv_heads: 4,
        head_dim: 256,
        value_head_dim: 256,
        full_attention_layers: 5,
        global_num_kv_heads: 2,
        global_head_dim: 512,
        sliding_window: Some(1024),
        supports_turboquant: false,
    };
    let config = native_bridge_base_cache_config(info, 8192);
    assert_eq!(config.num_layers, 30);
    assert_eq!(config.layer_shape(0), (2, 512, 512));
    assert_eq!(config.sliding_window_for(0), None);
    assert_eq!(config.layer_shape(5), (4, 256, 256));
    assert_eq!(config.sliding_window_for(5), Some(1024));
}

#[test]
fn native_bridge_base_cache_config_excludes_gdn_linear_layers() {
    let info = NativeRuntimeInfo {
        arch: NativeArch::Qwen3_5,
        num_layers: 32,
        num_kv_layers: 8,
        num_kv_heads: 2,
        head_dim: 256,
        value_head_dim: 256,
        full_attention_layers: 8,
        global_num_kv_heads: 2,
        global_head_dim: 256,
        sliding_window: None,
        supports_turboquant: true,
    };
    let config = native_bridge_base_cache_config(info, 4096);
    assert_eq!(config.num_layers, 8);
}

#[test]
fn native_placeholder_cache_stays_standard_even_for_turboquant_mode() {
    let base = qwen3_cache_config(4096).with_mode(CacheMode::TurboQuant {
        config: TurboQuantConfig::uniform(8, 8),
    });
    let cache = build_native_placeholder_cache(&base);
    assert_eq!(cache.config().mode, CacheMode::Standard);
    assert_eq!(cache.config().head_dim, 128);
    assert_eq!(cache.config().value_head_dim, 128);
}

#[test]
fn native_cache_mode_support_respects_turboquant_capability() {
    let qwen = NativeRuntimeInfo::uniform(NativeArch::Qwen3_5, 28, 2, 128, 128, true);
    let llama4 = NativeRuntimeInfo::uniform(NativeArch::Llama4, 48, 8, 128, 128, false);

    assert!(native_cache_mode_supported(qwen, CacheMode::Standard));
    assert!(native_cache_mode_supported(
        qwen,
        CacheMode::TurboQuant {
            config: TurboQuantConfig::uniform(8, 8),
        }
    ));
    // Mixed-precision presets run on the shared path's cache.
    assert!(!native_cache_mode_supported(
        qwen,
        CacheMode::TurboQuant {
            config: TurboQuantConfig::preset_q3_5(128),
        }
    ));
    assert!(!native_cache_mode_supported(
        llama4,
        CacheMode::TurboQuant {
            config: TurboQuantConfig::uniform(8, 8),
        }
    ));
}

/// Gemma 4's native cache keeps keys and values in the model's dtype, so a
/// run that asks for a quantized one (`--kv-quant 8`, or the cache policy
/// choosing one for a long context) has to run on the shared model, whose
/// cache quantizes. Handing it to the native engine ran an unquantized
/// cache and said nothing.
#[test]
fn a_quantized_kv_cache_is_not_handed_to_an_engine_that_cannot_hold_one() {
    let info = |arch| NativeRuntimeInfo::uniform(arch, 48, 8, 256, 256, false);
    let quantized = CacheMode::Quantized {
        bits: 8,
        group_size: 64,
    };

    assert!(!native_cache_mode_supported(
        info(NativeArch::Gemma4),
        quantized
    ));
    for arch in [
        NativeArch::Qwen3,
        NativeArch::Qwen3_5,
        NativeArch::Llama4,
        NativeArch::DeepSeek,
        NativeArch::GptOss,
    ] {
        assert!(native_cache_mode_supported(info(arch), quantized));
    }
    // The plain cache is every engine's.
    assert!(native_cache_mode_supported(
        info(NativeArch::Gemma4),
        CacheMode::Standard
    ));
}

#[test]
fn build_chat_messages_uses_structured_history() {
    let history = vec![
        Message::user("hello"),
        Message::assistant("hi"),
        Message::user("write fizzbuzz"),
    ];

    let messages = build_chat_messages(Some(&history), Some("You are a helpful assistant."), "");

    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[1].role, "user");
    assert_eq!(messages[2].role, "assistant");
    assert_eq!(messages[3].content, "write fizzbuzz");
}

#[test]
fn build_chat_messages_updates_existing_system_and_no_think() {
    let history = vec![
        Message::system("old"),
        Message::user("hello"),
        Message::assistant("hi"),
    ];

    let messages = build_chat_messages(Some(&history), Some("new"), "");

    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[0].content, "new");
    assert_eq!(messages.len(), 3);
}

#[test]
fn build_chat_messages_appends_prompt_when_missing() {
    let messages = build_chat_messages(None, None, "write fizzbuzz");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, "user");
    assert_eq!(messages[0].content, "write fizzbuzz");
}

/// The images and videos are items of the prompt's message, so the
/// model's template places and labels them as transformers'
/// `apply_chat_template` does: `add_vision_id` numbers each one, which a
/// placeholder pasted into the text never got.
#[test]
fn media_are_items_of_the_prompt_message_for_the_template_to_place() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../pmetal-data/tests/fixtures/chat_template_kwargs_reference.json");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture).unwrap()).unwrap();
    let source = &reference["templates"]["qwen3_8"]["source"];
    let dir = tempdir().unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::json!({ "chat_template": source }).to_string(),
    )
    .unwrap();
    let template = pmetal_data::chat_templates::detect_chat_template(dir.path(), "qwen");

    let mut messages = build_chat_messages(None, Some("Be brief."), "Compare them.");
    attach_media(&mut messages, "Compare them.", 2, 1, 0);
    let mut kwargs = ChatTemplateKwargs::new();
    kwargs.set("add_vision_id", true);
    let text = template
        .render_inference_jinja_with_kwargs(&messages, None, &kwargs)
        .unwrap();
    // transformers 5.19, `apply_chat_template(..., add_vision_id=True)`
    // on `[{"type": "image"}, {"type": "image"}, {"type": "video"},
    // {"type": "text", "text": "Compare them."}]`.
    assert_eq!(
        text,
        "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully \
         through the task, validate key assumptions, consider plausible alternatives, and \
         prioritize correctness, consistency, and clarity in the final answer.\n\nBe \
         brief.<|im_end|>\n<|im_start|>user\nPicture 1: \
         <|vision_start|><|image_pad|><|vision_end|>Picture 2: \
         <|vision_start|><|image_pad|><|vision_end|>Video 1: \
         <|vision_start|><|video_pad|><|vision_end|>Compare them.<|im_end|>\n\
         <|im_start|>assistant\n<think>\n"
    );

    // Media without a prompt are a user message of their own.
    let mut messages = build_chat_messages(Some(&vec![Message::user("hi")]), None, "");
    attach_media(&mut messages, "", 1, 0, 0);
    assert_eq!(messages.len(), 2);
    assert_eq!(
        messages[1].parts.as_deref(),
        Some(&[pmetal_data::chat_templates::ContentPart::Image][..])
    );
}

#[test]
fn build_plain_conversation_prompt_preserves_history_for_base_models() {
    let history = vec![Message::user("hello"), Message::assistant("hi there")];

    let prompt = build_plain_conversation_prompt(
        Some(&history),
        Some("You are a helpful assistant."),
        "what is the capital of france?",
    );

    assert_eq!(
        prompt,
        "System: You are a helpful assistant.\n\nUser: hello\n\nAssistant: hi there\n\nUser: what is the capital of france?\n\nAssistant:"
    );
}

#[test]
fn forward_native_token_stops_before_callback_on_stop_token() {
    let mut seen = Vec::new();
    let mut callback = |token| {
        seen.push(token);
        true
    };

    assert!(forward_native_token(&[7, 9], &mut callback, 3));
    assert!(!forward_native_token(&[7, 9], &mut callback, 7));
    assert_eq!(seen, vec![3]);
}

#[test]
fn benchmark_prompt_is_deterministic() {
    let a = build_benchmark_prompt(8, 1024, 0);
    let b = build_benchmark_prompt(8, 1024, 0);
    let c = build_benchmark_prompt(8, 1024, 1);

    assert_eq!(a, b);
    assert_ne!(a, c);
    assert!(a.iter().all(|&tok| tok < 1024));
}

#[test]
fn instruction_tuned_detection_prefers_chat_template() {
    let dir = tempdir().unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"chat_template":"{{ messages }}"}"#,
    )
    .unwrap();
    assert!(model_looks_instruction_tuned(dir.path()));
}

#[test]
fn instruction_tuned_detection_falls_back_to_name_markers() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("my-model-instruct");
    std::fs::create_dir(&path).unwrap();
    assert!(model_looks_instruction_tuned(&path));
}

#[test]
fn repetition_detector_no_loop_short_stream() {
    let mut det = RepetitionDetector::new(4, 3);
    for tok in [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
        assert!(!det.push_and_check(tok), "false positive on token {tok}");
    }
}

#[test]
fn repetition_detector_detects_exact_ngram_repeat() {
    let mut det = RepetitionDetector::new(4, 3);
    // Feed 3 × [1,2,3,4] = 12 tokens; loop fires at the 12th push.
    let pattern = [1u32, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
    let last = pattern.len() - 1;
    for (i, &tok) in pattern.iter().enumerate() {
        let fired = det.push_and_check(tok);
        if i == last {
            assert!(fired, "expected loop detection on final token");
        } else {
            assert!(!fired, "false positive at position {i}");
        }
    }
}

#[test]
fn repetition_detector_does_not_fire_on_partial_repeat() {
    let mut det = RepetitionDetector::new(4, 3);
    // Only 2 repetitions of [1,2,3,4] — not enough for max_repeats=3.
    for tok in [1u32, 2, 3, 4, 1, 2, 3, 4] {
        assert!(!det.push_and_check(tok));
    }
}

#[test]
fn repetition_detector_does_not_fire_on_different_tail() {
    let mut det = RepetitionDetector::new(4, 3);
    // Two full repeats then a different final ngram.
    for tok in [1u32, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8] {
        assert!(!det.push_and_check(tok));
    }
}

#[test]
fn benchmark_reserves_output_inside_the_qwen4_window() {
    let dir = tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"text_config":{"max_position_embeddings":1048576}}"#,
    )
    .unwrap();
    assert!(check_benchmark_context(dir.path(), 1_048_512, 64).is_ok());
    assert!(check_benchmark_context(dir.path(), 1_048_513, 64).is_err());
    assert!(check_benchmark_context(dir.path(), usize::MAX, 1).is_err());
}

#[test]
fn glimmer_context_includes_the_full_output_budget() {
    let dir = tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"text_config":{"max_position_embeddings":4096}}"#,
    )
    .unwrap();
    let check = |prompt, output| check_request_context(dir.path(), prompt, output, "Glimmer");
    assert!(check(4095, 1).is_ok());
    assert!(check(4096, 1).is_err());
    assert!(check(4000, 97).is_err());
    assert!(check(usize::MAX, 1).is_err());
}

#[test]
fn quantization_and_prefetch_are_request_local() {
    use pmetal_models::{expert_prefetch::ExpertPrefetchMode, isq::IsqMode};
    let first = InferenceRunnerConfig::from_spec(&InferSpec {
        isq: Some("q4".into()),
        expert_prefetch: "off".into(),
        ..spec()
    })
    .unwrap();
    let second = InferenceRunnerConfig::from_spec(&InferSpec {
        expert_prefetch: "on".into(),
        ..spec()
    })
    .unwrap();
    assert_eq!(first.isq, IsqMode::Q4);
    assert_eq!(first.expert_prefetch, Some(ExpertPrefetchMode::Off));
    assert_eq!(second.isq, IsqMode::Off);
    assert_eq!(second.expert_prefetch, Some(ExpertPrefetchMode::On));
}

#[test]
fn prepare_rejects_conflicting_kv_turboquant_and_kv_quant_preset() {
    let dir = tempdir().unwrap();
    let cfg = InferenceRunnerConfig {
        model_path: dir.path().to_path_buf(),
        kv_turboquant: true,
        kv_quant_preset: Some("q2_5".into()),
        ..InferenceRunnerConfig::default()
    };
    let err = InferenceRunner::prepare(cfg).err().unwrap().to_string();
    assert!(
        err.contains("kv-turboquant") && err.contains("kv-quant-preset"),
        "unexpected error: {err}"
    );
}
