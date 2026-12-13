//! Real-weight verification for Thinking Machines Inkling 2 / Inkling 2 Loop.
//!
//! Exercises:
//! 1. Strict checkpoint loading (`Inkling-2-Mini` and `Inkling-2-Mini-Base`),
//!    native `chat_template.jinja` rendering (reasoning_effort, tools, image),
//!    prefill-vs-cached-decode logit parity, and greedy text generation.
//! 2. `Inkling2VisionModel` loading, image preprocessing, vision-tower encoding,
//!    embedding merge, and multimodal generation.

use std::path::{Path, PathBuf};

use pmetal_data::Tokenizer;
use pmetal_data::chat_templates::{
    ChatTemplateKwargs, ChatTemplateType, ContentPart, FunctionCall, FunctionDefinition, Message,
    ToolCall, ToolDefinition, detect_chat_template,
};
use pmetal_models::DynamicModel;
use pmetal_models::GenerationConfig;
use pmetal_models::architectures::inkling2::{
    Inkling2ImageProcessor, Inkling2VisionModel, expand_image_placeholders,
    merge_inkling2_image_features,
};
use pmetal_models::generation::generate_cached_async_streaming;
use pmetal_runtime::compat::ops::slice_axis;
use pmetal_runtime::compat::{Array, Dtype};

fn find_hf_snapshot(repo_dir: &str) -> PathBuf {
    let hf_home = std::env::var("HF_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").expect("set HF_HOME or HOME"))
                .join(".cache/huggingface")
        });
    let snapshots_dir = hf_home.join("hub").join(repo_dir).join("snapshots");
    let entries = std::fs::read_dir(&snapshots_dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", snapshots_dir.display()));
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() && p.join("config.json").exists() {
            return p;
        }
    }
    panic!("no snapshot found under {}", snapshots_dir.display());
}

fn greedy_config(max_new_tokens: usize, eos_tokens: Vec<u32>) -> GenerationConfig {
    let mut cfg = GenerationConfig::greedy(max_new_tokens);
    cfg.stop_tokens = eos_tokens;
    cfg.seed = Some(42);
    cfg
}

fn max_abs_diff(a: &Array, b: &Array) -> f32 {
    let af = a.as_dtype(Dtype::Float32.as_i32());
    let bf = b.as_dtype(Dtype::Float32.as_i32());
    let d = af.subtract(&bf).abs();
    d.eval();
    d.as_slice::<f32>().iter().copied().fold(0.0f32, f32::max)
}

fn max_abs_scale(a: &Array) -> f32 {
    let af = a.as_dtype(Dtype::Float32.as_i32()).abs();
    af.eval();
    af.as_slice::<f32>()
        .iter()
        .copied()
        .fold(0.0f32, f32::max)
        .max(1e-6)
}

fn argmax_positions(a: &Array) -> Vec<u32> {
    let idx = a.argmax(-1);
    idx.eval();
    idx.as_slice::<u32>().to_vec()
}

#[test]
#[serial_test::serial]
#[ignore = "requires Inkling-2-Mini weights under HF_HOME"]
fn inkling2_mini_load_chat_template_parity_and_generate() {
    let dir = find_hf_snapshot("models--thinkingmachines--Inkling-2-Mini");
    println!("Loading Inkling-2-Mini from {}", dir.display());

    // 1. Chat template detection + Jinja rendering (reasoning_effort, tools, image).
    let detected = detect_chat_template(&dir, "Inkling-2-Mini");
    assert_eq!(detected.template_type, ChatTemplateType::Inkling2);

    let mut kwargs = ChatTemplateKwargs::default();
    kwargs.set("reasoning_effort", "none");

    let rendered_plain = detected
        .apply_inference_with_kwargs(
            &[Message::user(
                "What is the capital of France? Answer in one word.",
            )],
            None,
            &kwargs,
        )
        .expect("plain chat_template render")
        .text;
    assert!(
        rendered_plain
            .contains("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"),
        "rendered_plain missing effort header: {rendered_plain:?}"
    );

    let tools = vec![ToolDefinition {
        tool_type: "function".to_string(),
        function: FunctionDefinition {
            name: "get_weather".to_string(),
            description: Some("Get current weather".to_string()),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            })),
        },
    }];
    let tool_history = vec![
        Message::user("Weather in Paris?"),
        Message::assistant_tool_calls(
            "",
            vec![ToolCall {
                id: Some("call_1".to_string()),
                tool_type: "function".to_string(),
                function: FunctionCall {
                    name: "get_weather".to_string(),
                    arguments: serde_json::json!({"unit": "C", "city": "Paris"}),
                },
            }],
        ),
    ];
    let rendered_tools = detected
        .render_inference_jinja_with_kwargs(&tool_history, Some(&tools), &kwargs)
        .expect("tools chat_template render");
    assert!(
        rendered_tools.contains("<|content_invoke_tool_json|>"),
        "missing tool token: {rendered_tools:?}"
    );
    assert!(
        rendered_tools.contains("\"args\":{\"city\":\"Paris\",\"unit\":\"C\"}"),
        "missing sorted args: {rendered_tools:?}"
    );

    let rendered_img = detected
        .render_inference_jinja_with_kwargs(
            &[Message::with_parts(
                "user",
                vec![
                    ContentPart::Image,
                    ContentPart::Text("What color is this image?".to_string()),
                ],
            )],
            None,
            &kwargs,
        )
        .expect("image chat_template render");
    assert!(rendered_img.contains("<|content_image|><|unused_200054|><|end_message|>"));

    // 2. Load real Inkling-2-Mini weights cleanly.
    let mut model = DynamicModel::load(&dir).expect("DynamicModel::load Inkling-2-Mini");
    let tokenizer = Tokenizer::from_model_path(&dir).expect("tokenizer");

    // 3. Prefill vs cached decode logit parity.
    let parity_tokens = tokenizer
        .encode("The capital of France is Paris.")
        .expect("encode parity prompt");
    let n = parity_tokens.len();
    assert!(n >= 5);
    let ids_i32: Vec<i32> = parity_tokens.iter().map(|&t| t as i32).collect();
    let full_logits = model
        .forward(
            &Array::from_i32_slice_shaped(&ids_i32, &[1, n as i32]),
            None,
        )
        .expect("uncached forward");
    full_logits.eval();

    let mut kv_cache = model.create_cache(n + 32);
    let mut mamba_cache = model.create_mamba_cache();
    let prefill_len = n - 2;
    let prefill_ids =
        Array::from_i32_slice_shaped(&ids_i32[..prefill_len], &[1, prefill_len as i32]);
    let prefill_logits = model
        .forward_with_hybrid_cache(
            &prefill_ids,
            None,
            Some(&mut kv_cache),
            mamba_cache.as_mut(),
        )
        .expect("cached prefill");
    let ref_prefill = slice_axis(&full_logits, 1, 0, prefill_len as i32);
    let prefill_diff = max_abs_diff(&ref_prefill, &prefill_logits);
    let prefill_rel = prefill_diff / max_abs_scale(&ref_prefill);
    let prefill_argmax = argmax_positions(&prefill_logits);
    let ref_prefill_argmax = argmax_positions(&ref_prefill);
    println!(
        "Inkling-2-Mini prefill: max_abs={prefill_diff:.6}, rel={prefill_rel:.6}, argmax {prefill_argmax:?} vs {ref_prefill_argmax:?}"
    );
    assert_eq!(
        prefill_argmax, ref_prefill_argmax,
        "prefill argmax differs from uncached reference"
    );
    assert!(
        prefill_rel < 0.1,
        "prefill relative logit diff too large: {prefill_rel} (abs={prefill_diff})"
    );

    for (pos, &tok_id) in ids_i32.iter().enumerate().take(n).skip(prefill_len) {
        let tok = Array::from_i32_slice_shaped(&[tok_id], &[1, 1]);
        let step_logits = model
            .forward_with_hybrid_cache_last(&tok, None, Some(&mut kv_cache), mamba_cache.as_mut())
            .expect("decode step");
        let ref_step = slice_axis(&full_logits, 1, pos as i32, (pos + 1) as i32);
        let step_diff = max_abs_diff(&ref_step, &step_logits);
        let step_rel = step_diff / max_abs_scale(&ref_step);
        let step_argmax = argmax_positions(&step_logits);
        let ref_step_argmax = argmax_positions(&ref_step);
        println!(
            "Inkling-2-Mini decode step pos={pos}: max_abs={step_diff:.6}, rel={step_rel:.6}, argmax {step_argmax:?} vs {ref_step_argmax:?}"
        );
        assert_eq!(
            step_argmax, ref_step_argmax,
            "decode step pos={pos} argmax differs from uncached reference"
        );
        assert!(
            step_rel < 0.1,
            "decode step relative diff too large at pos={pos}: {step_rel} (abs={step_diff})"
        );
    }

    // 4. Greedy chat generation on "What is the capital of France? Answer in one word."
    let prompt_ids = tokenizer
        .encode(&rendered_plain)
        .expect("encode chat prompt");
    let eos = tokenizer
        .inner()
        .token_to_id("<|content_model_end_sampling|>")
        .unwrap_or(200_006);
    let out = model
        .generate_streaming(&prompt_ids, greedy_config(64, vec![eos, 199_999]), |_| true)
        .expect("generate_streaming");
    let reply = tokenizer
        .decode(&out.token_ids[prompt_ids.len()..])
        .expect("decode reply");
    println!("Inkling-2-Mini chat reply: {reply:?}");
    assert!(
        reply.to_ascii_lowercase().contains("paris"),
        "expected Paris in Inkling-2-Mini reply, got: {reply:?}"
    );
}

#[test]
#[serial_test::serial]
#[ignore = "requires Inkling-2-Mini-Base weights under HF_HOME"]
fn inkling2_mini_base_load_and_generate() {
    let dir = find_hf_snapshot("models--thinkingmachines--Inkling-2-Mini-Base");
    println!("Loading Inkling-2-Mini-Base from {}", dir.display());

    let mut model = DynamicModel::load(&dir).expect("DynamicModel::load Inkling-2-Mini-Base");
    let tokenizer = Tokenizer::from_model_path(&dir).expect("tokenizer");
    let prompt_ids = tokenizer
        .encode("The capital of France is")
        .expect("encode base prompt");
    let out = model
        .generate_streaming(&prompt_ids, greedy_config(16, vec![199_999]), |_| true)
        .expect("base generate");
    let reply = tokenizer
        .decode(&out.token_ids[prompt_ids.len()..])
        .expect("decode base reply");
    println!("Inkling-2-Mini-Base continuation: {reply:?}");
    assert!(
        reply.to_ascii_lowercase().contains("paris"),
        "expected Paris in Inkling-2-Mini-Base continuation, got: {reply:?}"
    );
}

#[test]
#[serial_test::serial]
#[ignore = "requires Inkling-2-Mini weights under HF_HOME"]
fn inkling2_mini_vision_load_and_multimodal_generate() {
    let dir = find_hf_snapshot("models--thinkingmachines--Inkling-2-Mini");
    let proc = Inkling2ImageProcessor::from_model_dir(&dir).expect("image processor");
    let mut vision = Inkling2VisionModel::load(&dir).expect("Inkling2VisionModel::load");

    // 80x80 solid red RGB image -> 2x2 tiles = 4 image tokens.
    let mut rgb = Vec::with_capacity(80 * 80 * 3);
    for _ in 0..(80 * 80) {
        rgb.extend_from_slice(&[255, 0, 0]);
    }
    let processed = proc.process_rgb(80, 80, &rgb).expect("process_rgb");
    assert_eq!(processed.grid_thw, [1, 2, 2]);
    assert_eq!(processed.num_tokens, 4);

    let feats = vision.encode_images(&[processed]).expect("encode_images");
    feats.eval();
    assert_eq!(feats.shape(), &[4, 2304]);
    let feat_max = feats
        .as_dtype(Dtype::Float32.as_i32())
        .abs()
        .max(None)
        .item_f32();
    assert!(
        feat_max.is_finite() && feat_max > 0.0,
        "bad vision features max={feat_max}"
    );
    drop(vision);

    let detected = detect_chat_template(&dir, "Inkling-2-Mini");
    let mut kwargs = ChatTemplateKwargs::default();
    kwargs.set("reasoning_effort", "none");
    let rendered = detected
        .render_inference_jinja_with_kwargs(
            &[Message::with_parts(
                "user",
                vec![
                    ContentPart::Image,
                    ContentPart::Text(
                        "What solid color is this image? Answer with one word.".to_string(),
                    ),
                ],
            )],
            None,
            &kwargs,
        )
        .expect("multimodal render");
    let prompt =
        expand_image_placeholders(&rendered, &proc.image_token, &[4]).expect("expand placeholders");

    let tokenizer = Tokenizer::from_model_path(&dir).expect("tokenizer");
    let prompt_ids = tokenizer.encode(&prompt).expect("encode mm prompt");

    let mut dyn_model = DynamicModel::load(&dir).expect("DynamicModel::load");
    let mut cache = dyn_model.create_cache(prompt_ids.len() + 64);
    let mut mamba = dyn_model.create_mamba_cache();
    let inkling = dyn_model.as_inkling2_mut().expect("Inkling2 model");

    let ids_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
    let text_embeds = inkling
        .embed_tokens(&Array::from_i32_slice_shaped(
            &ids_i32,
            &[1, ids_i32.len() as i32],
        ))
        .expect("embed_tokens");
    let merged =
        merge_inkling2_image_features(&text_embeds, &prompt_ids, &feats, proc.image_token_id)
            .expect("merge_inkling2_image_features");

    let eos = tokenizer
        .inner()
        .token_to_id("<|content_model_end_sampling|>")
        .unwrap_or(200_006);
    let mut prefilled = false;
    let out = generate_cached_async_streaming(
        |input, kv| {
            if !prefilled {
                prefilled = true;
                inkling.forward_embeddings_with_cache_last(
                    merged.clone(),
                    None,
                    Some(kv),
                    mamba.as_mut(),
                )
            } else {
                inkling.forward_with_cache_last(input, None, Some(kv), mamba.as_mut())
            }
        },
        &prompt_ids,
        greedy_config(32, vec![eos, 199_999]),
        &mut cache,
        |_| true,
    )
    .expect("multimodal generate");

    let reply = tokenizer
        .decode(&out.token_ids[prompt_ids.len()..])
        .expect("decode mm reply");
    println!("Inkling-2-Mini vision reply: {reply:?}");
    assert!(
        reply.to_ascii_lowercase().contains("red"),
        "expected 'red' in vision reply, got: {reply:?}"
    );
}

#[allow(dead_code)]
fn _check_path_unused_helper(_p: &Path) {}
