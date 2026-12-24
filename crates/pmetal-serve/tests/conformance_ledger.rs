//! Serving conformance ledger tests (C1–C7).
//!
//! Maps every invariant documented in `docs/conformance-ledger.md` to a fast,
//! GPU-free, deterministic verification test.

use pmetal_serve::continuous_batch::{
    BatcherConfig, ContinuousBatcher, FinishReason, SlotParams, SlotState,
};
use pmetal_serve::error::ServeError;
use pmetal_serve::stop::StopFilter;
use pmetal_serve::structured::{ToolSchema, tool_call_grammar};
use pmetal_serve::tools::ToolFormat;
use pmetal_serve::types::Usage;
use serde_json::json;

fn default_params(max_new_tokens: usize) -> SlotParams {
    SlotParams {
        max_new_tokens,
        stop_tokens: vec![2],
        stop_sequences: vec![],
        prefill_step_size: 8,
        logprobs_top_n: None,
    }
}

/// C1: Exact token accounting across normal, cached-prefix, reasoning, and zero-output replies.
#[test]
fn c1_exact_token_accounting_and_usage_fields() {
    for (prompt, completion, cached, reasoning) in [
        (0, 0, 0, 0),
        (128, 0, 0, 0),
        (512, 64, 256, 16),
        (4096, 1024, 4095, 512),
    ] {
        let usage = Usage::new(prompt, completion, cached, reasoning);
        assert_eq!(usage.prompt_tokens, prompt);
        assert_eq!(usage.completion_tokens, completion);
        assert_eq!(usage.total_tokens, prompt + completion);
        assert_eq!(usage.prompt_tokens_details.cached_tokens, cached);
        assert_eq!(usage.completion_tokens_details.reasoning_tokens, reasoning);

        let wire = serde_json::to_value(&usage).expect("Usage must serialize to JSON");
        assert_eq!(wire["prompt_tokens"], prompt);
        assert_eq!(wire["completion_tokens"], completion);
        assert_eq!(wire["total_tokens"], prompt + completion);
        assert_eq!(wire["prompt_tokens_details"]["cached_tokens"], cached);
        assert_eq!(
            wire["completion_tokens_details"]["reasoning_tokens"],
            reasoning
        );
    }
}

/// C2: UTF-8 SSE streaming boundary preserves multi-byte scalar values and never emits U+FFFD.
#[test]
fn c2_utf8_sse_streaming_boundary_preserves_scalar_values() {
    let payload = "caf\u{e9} \u{4f60}\u{597d}\u{4e16}\u{754c} \u{1f980}\u{1f680} done";
    let stops = vec!["<STOP>".to_string()];

    // Split on every valid UTF-8 char boundary in small batches and stream through StopFilter.
    let mut chars_stream = StopFilter::new(&stops);
    let mut reconstructed = String::new();
    for ch in payload.chars() {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        let piece = chars_stream.push(s);
        assert!(!piece.contains('\u{FFFD}'));
        reconstructed.push_str(&piece);
    }
    reconstructed.push_str(&chars_stream.finish());
    assert_eq!(reconstructed, payload);
    assert!(!chars_stream.stopped());

    // Multi-byte stop sequence split between characters must still cut cleanly on char boundary.
    let mut mb_filter = StopFilter::new(&["\u{4e16}\u{754c}".to_string()]);
    let mut out = String::new();
    out.push_str(&mb_filter.push("\u{4f60}\u{597d}\u{4e16}"));
    out.push_str(&mb_filter.push("\u{754c}\u{1f980}"));
    out.push_str(&mb_filter.finish());
    assert_eq!(out, "\u{4f60}\u{597d}");
    assert!(mb_filter.stopped());
    assert_eq!(mb_filter.matched(), Some("\u{4e16}\u{754c}"));
}

/// C3: Stop-sequence stripping is invariant to chunk boundaries, keeps pre-stop text, drops post-stop.
#[test]
fn c3_stop_sequence_stripping_across_arbitrary_splits() {
    let text = "prefix text STOP_HERE trailing secret END";
    let stops = vec!["STOP_HERE".to_string(), "END".to_string()];
    let expected = "prefix text ";

    for chunk_size in 1..=text.len() {
        let mut filter = StopFilter::new(&stops);
        let mut out = String::new();
        for chunk in text.as_bytes().chunks(chunk_size) {
            let s = std::str::from_utf8(chunk).expect("ASCII test text splits cleanly");
            out.push_str(&filter.push(s));
        }
        out.push_str(&filter.finish());
        assert_eq!(out, expected, "chunk_size={chunk_size}");
        assert!(filter.stopped());
        assert_eq!(filter.matched(), Some("STOP_HERE"));
    }

    // Every partition, including EOF while the longer stop is undecided.
    for (text, patterns, expected, matched) in [
        ("xabc!", ["abc", "b"], "x", "abc"),
        ("xab", ["abc", "b"], "xa", "b"),
        ("xab!", ["abc", "b"], "xa", "b"),
        ("x💡yz", ["💡", "💡y"], "x", "💡y"),
        ("x💡", ["💡", "💡y"], "x", "💡"),
    ] {
        for mask in 0..(1 << text.chars().count()) {
            let mut filter = StopFilter::new(&patterns.map(String::from));
            let mut out = String::new();
            let mut start = 0;
            for (bit, (at, _)) in text.char_indices().enumerate() {
                if mask & (1 << bit) != 0 {
                    out.push_str(&filter.push(&text[start..at]));
                    start = at;
                }
            }
            out.push_str(&filter.push(&text[start..]));
            out.push_str(&filter.finish());
            assert_eq!(out, expected);
            assert_eq!(filter.matched(), Some(matched));
        }
    }

    // False-positive partial prefix held across chunks must be flushed intact on finish().
    let mut filter = StopFilter::new(&["</end>".to_string()]);
    assert_eq!(filter.push("hello </e"), "hello ");
    assert_eq!(filter.push("n"), "");
    assert_eq!(filter.finish(), "</en");
    assert!(!filter.stopped());
}

/// C4: Prefix-cache slot reservation counts cached prefix tokens and isolates sibling slots.
#[test]
fn c4_prefix_cache_isolation_and_invalidation() {
    let cfg = BatcherConfig {
        max_slots: 2,
        max_queue_depth: 16,
        block_size: 16,
        max_blocks: 32,
        max_overtakes: 4,
        per_slot_decode: false,
    };
    let mut batcher = ContinuousBatcher::new(cfg.clone());

    // Request A restores 64 cached prefix tokens + 8 new suffix tokens + 16 max_new = 88 -> 6 blocks.
    let slot_a = batcher
        .enqueue_after_prefix(vec![10; 8], default_params(16), 64)
        .expect("enqueue slot_a");
    // Request B has no cached prefix (fresh salt / divergent prompt): 8 + 16 = 24 -> 2 blocks.
    let slot_b = batcher
        .enqueue_after_prefix(vec![20; 8], default_params(16), 0)
        .expect("enqueue slot_b");

    let step = batcher.next_step().expect("first step");
    assert!(step.prefill.is_some());

    let slots = batcher.slots();
    let sa = slots
        .iter()
        .find(|s| s.id == slot_a)
        .expect("slot_a present");
    let sb = slots
        .iter()
        .find(|s| s.id == slot_b)
        .expect("slot_b present");
    assert_eq!(sa.cached_prefix, 64);
    assert_eq!(sb.cached_prefix, 0);
    assert_eq!(sa.reserved_blocks, cfg.reserved_blocks_for(64 + 8 + 16));
    assert_eq!(sb.reserved_blocks, cfg.reserved_blocks_for(8 + 16));
    assert_ne!(sa.reserved_blocks, sb.reserved_blocks);

    // Cancelling A releases A without mutating B's cached prefix metadata.
    assert!(batcher.cancel(slot_a));
    let retired = batcher.drain_retired();
    assert_eq!(retired.len(), 1);
    assert_eq!(retired[0].id, slot_a);
    let sb_after = batcher
        .slots()
        .iter()
        .find(|s| s.id == slot_b)
        .expect("slot_b still live");
    assert_eq!(sb_after.cached_prefix, 0);
    assert_eq!(sb_after.prompt, vec![20; 8]);
}

/// C5: Tool-call grammar generation emits deterministic schemas and rejects empty tool lists.
#[test]
fn c5_structured_output_and_tool_call_constraints() {
    assert!(tool_call_grammar(ToolFormat::Hermes, &[], false, &|_| None).is_none());

    let tools = vec![ToolSchema {
        name: "get_weather".to_string(),
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" },
                "units": { "type": "string", "enum": ["c", "f"] }
            },
            "required": ["city"],
            "additionalProperties": false
        })),
    }];

    for fmt in [ToolFormat::Hermes, ToolFormat::Mistral, ToolFormat::Llama3] {
        let g1 = tool_call_grammar(fmt, &tools, false, &|_| None)
            .expect("grammar generated for non-empty tools");
        let g2 = tool_call_grammar(fmt, &tools, false, &|_| None)
            .expect("grammar generation must be deterministic");
        assert_eq!(g1, g2, "format={fmt:?}");
        assert!(g1.contains("get_weather"), "format={fmt:?}: {g1}");
        assert!(
            g1.contains("additionalProperties") || g1.contains("city"),
            "format={fmt:?}: {g1}"
        );
    }

    // Parallel tool-call mode must yield a strictly richer grammar than single-call mode.
    let single = tool_call_grammar(ToolFormat::Hermes, &tools, false, &|_| None).expect("single");
    let parallel =
        tool_call_grammar(ToolFormat::Hermes, &tools, true, &|_| None).expect("parallel");
    assert_ne!(single, parallel);
}

/// C6: Error shape parity across OpenAI, Anthropic, and Ollama wire envelopes.
#[test]
fn c6_error_shape_parity_openai_anthropic_ollama() {
    let cases = [
        (
            ServeError::BadRequest("bad".into()),
            400,
            "invalid_request_error",
        ),
        (
            ServeError::invalid_with_code("temperature", "out_of_range", "must be >= 0"),
            400,
            "invalid_request_error",
        ),
        (
            ServeError::Unauthorized("missing key".into()),
            401,
            "authentication_error",
        ),
        (
            ServeError::ModelNotFound("nope".into()),
            404,
            "not_found_error",
        ),
        (ServeError::PayloadTooLarge, 413, "request_too_large"),
        (ServeError::Busy, 429, "rate_limit_error"),
        (ServeError::Internal("boom".into()), 500, "api_error"),
    ];

    for (err, expected_status, expected_anthropic_type) in cases {
        let info = err.describe();
        assert_eq!(info.status.as_u16(), expected_status, "{err}");

        let openai = info.openai_body();
        assert!(openai["error"]["message"].is_string());
        assert!(openai["error"]["type"].is_string());
        assert!(openai["error"].get("param").is_some());
        assert!(openai["error"].get("code").is_some());

        let anthropic = info.anthropic_body();
        assert_eq!(anthropic["type"], "error");
        assert_eq!(anthropic["error"]["type"], expected_anthropic_type);
        assert!(anthropic["error"]["message"].is_string());

        let ollama = info.ollama_body();
        assert!(ollama["error"].is_string());
        assert_eq!(ollama["error"], openai["error"]["message"]);
    }
}

/// C7: Cancellation immediately frees slot capacity and `max_overtakes` prevents starvation.
#[test]
fn c7_cancellation_and_continuous_batcher_anti_starvation() {
    // Part 1: Cancellation frees capacity and preserves remaining active slot.
    let mut batcher = ContinuousBatcher::new(BatcherConfig {
        max_slots: 2,
        max_queue_depth: 16,
        block_size: 16,
        max_blocks: 0,
        max_overtakes: 2,
        per_slot_decode: false,
    });
    let s1 = batcher
        .enqueue(vec![1, 2, 3], default_params(8))
        .expect("s1");
    let s2 = batcher
        .enqueue(vec![4, 5, 6], default_params(8))
        .expect("s2");
    let s3 = batcher
        .enqueue(vec![7, 8, 9], default_params(8))
        .expect("s3");
    let _ = batcher.next_step();
    batcher.advance_prefill(s1, 3, true);
    let _ = batcher.next_step();
    assert_eq!(batcher.active_slots(), 2);
    assert_eq!(batcher.pending_depth(), 1);

    assert!(batcher.cancel(s1));
    assert_eq!(batcher.state(s1), Some(SlotState::Cancelled));
    let retired = batcher.drain_retired();
    assert_eq!(batcher.state(s1), None);
    assert_eq!(retired.len(), 1);
    assert_eq!(retired[0].id, s1);
    assert_eq!(retired[0].finish_reason, Some(FinishReason::Cancelled));
    assert_eq!(retired[0].state, SlotState::Cancelled);

    // Next step admits queued s3 alongside intact s2.
    batcher.advance_prefill(s2, 3, true);
    let _ = batcher.next_step();
    assert_eq!(batcher.active_slots(), 2);
    assert!(batcher.state(s2).is_some());
    assert!(batcher.state(s3).is_some());

    // Part 2: Anti-starvation barrier with `max_overtakes = 1`.
    let mut fair = ContinuousBatcher::new(BatcherConfig {
        max_slots: 2,
        max_queue_depth: 16,
        block_size: 16,
        max_blocks: 4,
        max_overtakes: 1,
        per_slot_decode: false,
    });
    // Running slot consumes 2 blocks (leaving 2 free).
    let blocker = fair
        .enqueue(vec![1; 16], default_params(16))
        .expect("blocker");
    let _ = fair.next_step();
    fair.advance_prefill(blocker, 8, false);
    fair.advance_prefill(blocker, 8, true);

    // Large pending request needs 4 blocks (does not fit yet).
    let large = fair
        .enqueue(vec![2; 32], default_params(32))
        .expect("large");
    // Small requests need 2 blocks each (could fit while large waits).
    let small1 = fair
        .enqueue(vec![3; 16], default_params(16))
        .expect("small1");
    let small2 = fair
        .enqueue(vec![4; 16], default_params(16))
        .expect("small2");

    // First overtake succeeds (max_overtakes = 1).
    let _ = fair.next_step();
    assert_eq!(fair.state(small1), Some(SlotState::Prefilling));
    assert_eq!(fair.state(large), None);
    assert_eq!(fair.pending_depth(), 2);

    // Finish small1 so 2 blocks free up again; large MUST now act as a barrier
    // preventing small2 from overtaking a second time.
    fair.cancel(small1);
    let _ = fair.drain_retired();
    let _ = fair.next_step();
    assert_eq!(fair.state(large), None);
    assert_eq!(
        fair.state(small2),
        None,
        "anti-starvation barrier must block second overtake ahead of large request"
    );
    assert_eq!(fair.pending_depth(), 2);
}
