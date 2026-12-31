use super::*;

use pmetal_cache::kv_cache::KVCacheConfig;
use serde_json::json;
use std::collections::VecDeque;

fn weather_tool() -> FcToolDef {
    FcToolDef {
        tool_type: "function".into(),
        function: FcFunctionDef {
            name: "get_weather".into(),
            description: Some("Lookup weather".into()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "days": { "type": "integer" },
                    "metric": { "type": "boolean" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "opt": { "anyOf": [{ "type": "integer" }, { "type": "null" }] },
                    "note": { "$ref": "#/$defs/note_t" }
                },
                "$defs": {
                    "note_t": { "type": ["string", "null"] }
                }
            }),
            strict: None,
        },
    }
}

#[test]
fn xml_and_json_tool_serialization_cdata_and_schema_casting() {
    let def = weather_tool();
    let call = FcToolCall {
        id: "c1".into(),
        name: "get_weather".into(),
        arguments: json!({
            "city": "San Francisco",
            "days": 3,
            "metric": true,
            "tags": ["wind", "fog"],
            "opt": null,
            "note": "a < b & c\nline2"
        }),
    };

    // XML roundtrip (including CDATA escaping for <, &, \n)
    let xml = serialize_tool_call(&call, FcToolFormat::MiniCpm4Xml).expect("xml ser");
    assert!(xml.contains("<![CDATA[a < b & c\nline2]]>"), "{xml}");
    let parsed = deserialize_tool_call(&xml, &def, FcToolFormat::MiniCpm4Xml).expect("xml de");
    assert_eq!(parsed.name, "get_weather");
    assert_eq!(parsed.arguments, call.arguments);

    // JSON roundtrip
    let js = serialize_tool_call(&call, FcToolFormat::OpenAiJson).expect("json ser");
    let parsed_j = deserialize_tool_call(&js, &def, FcToolFormat::OpenAiJson).expect("json de");
    assert_eq!(parsed_j.arguments, call.arguments);

    // safe_deserialize_tool_call captures unknown tool errors
    let bad = safe_deserialize_tool_call(
        "<function name=\"missing\"></function>",
        std::slice::from_ref(&def),
        FcToolFormat::MiniCpm4Xml,
    );
    assert!(bad.error.is_some());
    assert_eq!(bad.name.as_deref(), Some("missing"));

    // Invalid cast rejected
    let bad_xml = "<function name=\"get_weather\"><param name=\"days\">abc</param></function>";
    assert!(deserialize_tool_call(bad_xml, &def, FcToolFormat::MiniCpm4Xml).is_err());

    // System prompt block contains <tools> JSON + guidelines
    let block = render_tool_system_block(&[def], FcToolFormat::MiniCpm4Xml).expect("block");
    assert!(block.contains("<tools>") && block.contains("</tools>"));
    assert!(block.contains("CDATA"));
}

#[test]
fn protocol_fsm_revised_legacy_and_cross_unit_tool_call() {
    use FcSpecialTokenKey as K;
    // Revised protocol: empty tool_call forbidden; budget split carries wrapper across units.
    let mut fsm = FcProtocolFsm::new(FcFsmConfig::default());
    fsm.advance(FcSymbol::SystemPrefill, Some(FcActor::Framework))
        .expect("sys");
    fsm.advance(FcSymbol::Key(K::UnitStart), Some(FcActor::Framework))
        .expect("u0");
    fsm.advance(FcSymbol::UnitPrefill, Some(FcActor::Framework))
        .expect("prefill0");
    fsm.advance(
        FcSymbol::Key(K::AiSpokenSlotStart),
        Some(FcActor::Framework),
    )
    .expect("sp_s");
    fsm.advance(FcSymbol::Key(K::Speak), Some(FcActor::Model))
        .expect("speak");
    // tts_pad not allowed at turn start in revised protocol
    assert!(
        fsm.advance(FcSymbol::Key(K::TtsPad), Some(FcActor::Model))
            .is_err()
    );
    fsm.advance(FcSymbol::Ordinary, Some(FcActor::Model))
        .expect("tok");
    fsm.advance(FcSymbol::Key(K::SpokenSlotEos), Some(FcActor::Model))
        .expect("slot_eos");
    fsm.advance(FcSymbol::Key(K::AiSpokenSlotEnd), Some(FcActor::Framework))
        .expect("sp_e");
    fsm.advance(
        FcSymbol::Key(K::AiNonSpokenSlotStart),
        Some(FcActor::Framework),
    )
    .expect("ns_s");
    fsm.advance(FcSymbol::Key(K::ToolCallStart), Some(FcActor::Model))
        .expect("tc_s");
    // Empty </tool_call> rejected before ordinary payload
    assert!(
        fsm.advance(FcSymbol::Key(K::ToolCallEnd), Some(FcActor::Model))
            .is_err()
    );
    fsm.advance(FcSymbol::Ordinary, Some(FcActor::Model))
        .expect("tc_body");
    // Cut off by budget mid-tool_call
    fsm.advance(
        FcSymbol::Key(K::NonSpokenBudgetReached),
        Some(FcActor::Framework),
    )
    .expect("budget");
    fsm.advance(
        FcSymbol::Key(K::AiNonSpokenSlotEnd),
        Some(FcActor::Framework),
    )
    .expect("ns_e");
    fsm.advance(FcSymbol::Key(K::UnitEnd), Some(FcActor::Framework))
        .expect("u0_end");

    // Unit 1: open turn forces Speak (revised); non-spoken resumes open ToolCall!
    fsm.advance(FcSymbol::Key(K::UnitStart), Some(FcActor::Framework))
        .expect("u1");
    fsm.advance(FcSymbol::UnitPrefill, Some(FcActor::Framework))
        .expect("prefill1");
    fsm.advance(
        FcSymbol::Key(K::AiSpokenSlotStart),
        Some(FcActor::Framework),
    )
    .expect("sp1_s");
    assert!(
        fsm.advance(FcSymbol::Key(K::Listen), Some(FcActor::Model))
            .is_err()
    );
    assert_eq!(
        fsm.options().forced(),
        Some((FcSymbol::Key(K::Speak), FcActor::Model))
    );
    fsm.advance(FcSymbol::Key(K::Speak), Some(FcActor::Model))
        .expect("speak1");
    fsm.advance(FcSymbol::Key(K::TtsPad), Some(FcActor::Model))
        .expect("pad1");
    assert_eq!(
        fsm.options().forced(),
        Some((FcSymbol::Key(K::SpokenSlotEos), FcActor::Model))
    );
    fsm.advance(FcSymbol::Key(K::SpokenSlotEos), Some(FcActor::Model))
        .expect("slot1_eos");
    fsm.advance(FcSymbol::Key(K::AiSpokenSlotEnd), Some(FcActor::Framework))
        .expect("sp1_e");
    fsm.advance(
        FcSymbol::Key(K::AiNonSpokenSlotStart),
        Some(FcActor::Framework),
    )
    .expect("ns1_s");
    assert_eq!(fsm.active_wrapper(), Some(FcWrapper::ToolCall));
    fsm.advance(FcSymbol::Key(K::ToolCallEnd), Some(FcActor::Model))
        .expect("tc_e");
    fsm.advance(FcSymbol::Key(K::NonSpokenEos), Some(FcActor::Model))
        .expect("ns_eos");
    fsm.advance(
        FcSymbol::Key(K::AiNonSpokenSlotEnd),
        Some(FcActor::Framework),
    )
    .expect("ns1_e");
    fsm.advance(FcSymbol::Key(K::UnitEnd), Some(FcActor::Framework))
        .expect("u1_end");
    assert!(fsm.can_end_session());

    // Legacy protocol permits <|tts_pad|> at step 0 when turn is open.
    let mut legacy = FcProtocolFsm::new(FcFsmConfig {
        allow_multi_wrapper_per_slot: false,
        tts_pad_protocol: TtsPadProtocol::Legacy,
    });
    legacy.advance(FcSymbol::SystemPrefill, None).expect("sys");
    legacy
        .advance(FcSymbol::Key(K::UnitStart), None)
        .expect("u0");
    legacy.advance(FcSymbol::UnitPrefill, None).expect("p0");
    legacy
        .advance(FcSymbol::Key(K::AiSpokenSlotStart), None)
        .expect("s0");
    legacy.advance(FcSymbol::Key(K::Speak), None).expect("sp");
    legacy.advance(FcSymbol::Ordinary, None).expect("t");
    legacy
        .advance(FcSymbol::Key(K::SpokenSlotEos), None)
        .expect("se");
    legacy
        .advance(FcSymbol::Key(K::AiSpokenSlotEnd), None)
        .expect("e0");
    legacy
        .advance(FcSymbol::Key(K::AiNonSpokenSlotStart), None)
        .expect("ns0");
    legacy
        .advance(FcSymbol::Key(K::NoAction), None)
        .expect("na");
    legacy
        .advance(FcSymbol::Key(K::AiNonSpokenSlotEnd), None)
        .expect("ne0");
    legacy
        .advance(FcSymbol::Key(K::UnitEnd), None)
        .expect("ue0");
    legacy
        .advance(FcSymbol::Key(K::UnitStart), None)
        .expect("u1");
    legacy.advance(FcSymbol::UnitPrefill, None).expect("p1");
    legacy
        .advance(FcSymbol::Key(K::AiSpokenSlotStart), None)
        .expect("s1");
    legacy
        .advance(FcSymbol::Key(K::TtsPad), None)
        .expect("legacy pad");
}

fn synthetic_fc_registry(tok: &Tokenizer) -> (FcTokenRegistry, HashMap<FcSpecialTokenKey, u32>) {
    let base = tok.inner().get_vocab_size(true) as u32;
    let mut map = HashMap::new();
    for (i, &key) in FcSpecialTokenKey::ALL.iter().enumerate() {
        map.insert(key, base + i as u32);
    }
    (FcTokenRegistry::from_map(map.clone(), &[]), map)
}

struct MockFcLlm {
    vocab: usize,
    hidden: usize,
    script: VecDeque<u32>,
    speak_id: u32,
    listen_id: u32,
    p_speak_override: Option<f32>,
}

impl DuplexLlmBackend for MockFcLlm {
    fn embed_tokens(&mut self, token_ids: &[u32]) -> Result<Array> {
        Ok(ops::zeros(
            &[1, token_ids.len() as i32, self.hidden as i32],
            Dtype::Float32,
        ))
    }
    fn forward_embeddings(
        &mut self,
        embeddings: &Array,
        _positions: &Array,
        kv_cache: &mut KVCache,
        _mamba_cache: &mut MambaCache,
    ) -> Result<(Array, Array)> {
        let l = embeddings.dim(1);
        let k = ops::zeros(&[1, 1, l, 4], Dtype::Float32);
        let v = ops::zeros(&[1, 1, l, 4], Dtype::Float32);
        let _ = kv_cache.update_and_fetch(0, &k, &v)?;
        let mut logits = vec![-5.0f32; self.vocab];
        if let Some(tok) = self.script.pop_front() {
            logits[tok as usize] = 10.0;
        }
        if let Some(p) = self.p_speak_override {
            logits[self.listen_id as usize] = 0.0;
            logits[self.speak_id as usize] = (p / (1.0 - p).max(1e-6)).ln();
        }
        Ok((
            ops::zeros(&[1, l, self.hidden as i32], Dtype::Float32),
            Array::from_f32_slice(&logits, &[1, 1, self.vocab as i32]),
        ))
    }
    fn create_caches(&self, max_seq_len: usize) -> (KVCache, MambaCache) {
        (
            KVCache::new(KVCacheConfig::new(1, max_seq_len, 1, 4).with_dtype(Dtype::Float32)),
            MambaCache::new(0),
        )
    }
    fn hidden_size(&self) -> usize {
        self.hidden
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn uses_mrope_canvas(&self) -> bool {
        true
    }
}

#[test]
fn constrained_decoder_masks_and_fc_duplex_session_runs_tool_loop() {
    use FcSpecialTokenKey as K;
    let tok = pmetal_data::tokenizer::testing::byte_level_bpe(&[], &[], None);
    let (reg, map) = synthetic_fc_registry(&tok);
    let vocab = (reg.max_special_id() + 2) as usize;
    let wire_xml = "<function name=\"get_weather\"><param name=\"city\">SF</param></function>";
    let wire_ids = tok.encode(wire_xml).expect("encode xml");

    // Verify constrained decoder masks disallowed tokens cleanly.
    let mut constrained =
        FcConstrainedDecoder::new(reg.clone(), FcFsmConfig::default()).expect("constrained");
    let unit_s = map[&K::UnitStart];
    let sp_s = map[&K::AiSpokenSlotStart];
    let listen = map[&K::Listen];
    let speak = map[&K::Speak];
    let mut logits = vec![1.0f32; vocab];
    let forced = constrained
        .step(&[unit_s, sp_s], &mut logits)
        .expect("mask step");
    assert!(forced.is_none());
    assert!(logits[listen as usize].is_finite());
    assert!(logits[speak as usize].is_finite());
    assert!(logits[0].is_infinite() && logits[0].is_sign_negative());

    // End-to-end mock FcDuplexSession: unit 0 speaks + emits XML tool call; unit 1 receives tool response + answers.
    let mut llm = MockFcLlm {
        vocab,
        hidden: 8,
        script: VecDeque::new(),
        speak_id: speak,
        listen_id: listen,
        p_speak_override: None,
    };
    let mut session = FcDuplexSession::new(
        &llm,
        reg,
        FcDuplexConfig {
            constrained_decoding: true,
            max_non_spoken_tokens: wire_ids.len() + 16,
            max_kv_capacity: 4096,
            kv_window: None,
            ..Default::default()
        },
        0,
        None,
        None,
    )
    .expect("fc session");
    let sink = session
        .prepare(&mut llm, &tok, None, Some("Agent"), None, &[weather_tool()])
        .expect("prepare");
    assert!(sink > 0);

    // Drive directly via prefill -> spoken -> non_spoken so script aligns cleanly.
    llm.script.clear();
    session
        .streaming_prefill(&mut llm, &tok, None, None, None, None, &[])
        .expect("prefill 0");
    llm.script = VecDeque::from([wire_ids[0], map[&K::SpokenTurnEos]]);
    llm.p_speak_override = Some(0.9);
    let sp = session
        .streaming_spoken_generate(&mut llm, &tok, None, None, None)
        .expect("spoken 0");
    assert!(sp.is_speaking && sp.end_of_turn);

    // Non-spoken: <tool_call>, xml wire tokens..., </tool_call>, <|non_spoken_eos|>
    llm.p_speak_override = None;
    let mut ns_script = VecDeque::new();
    ns_script.push_back(map[&K::ToolCallStart]); // returned by opening <ai_non_spoken_slot>
    for &id in &wire_ids {
        ns_script.push_back(id);
    }
    ns_script.push_back(map[&K::ToolCallEnd]);
    ns_script.push_back(map[&K::NonSpokenEos]);
    llm.script = ns_script;
    let (_, term, spans) = session
        .streaming_non_spoken_generate(&mut llm, &tok)
        .expect("non-spoken 0");
    assert_eq!(term.as_deref(), Some("eos"));
    assert_eq!(spans.len(), 1);
    match &spans[0] {
        FcClosedSpan::ToolCall(tc) => {
            assert_eq!(tc.error, None, "{tc:?}");
            assert_eq!(tc.name.as_deref(), Some("get_weather"));
            assert_eq!(tc.arguments, Some(json!({ "city": "SF" })));
        }
        other => panic!("expected ToolCall span, got {other:?}"),
    }
    session.finalize_unit(&mut llm).expect("finalize 0");

    // Unit 1: inject ToolResponse event cleanly with listen logits.
    let ev = [FcInputEvent::ToolResponse {
        call_id: "call_1".into(),
        content: r#"{"temp":18}"#.into(),
    }];
    llm.p_speak_override = Some(0.1);
    session
        .streaming_prefill(&mut llm, &tok, None, None, None, None, &ev)
        .expect("prefill 1");
    let sp1 = session
        .streaming_spoken_generate(&mut llm, &tok, None, None, None)
        .expect("spoken 1");
    assert!(sp1.is_listen);
    llm.p_speak_override = None;
    llm.script = VecDeque::from([map[&K::NoAction]]);
    let (_, term1, _) = session
        .streaming_non_spoken_generate(&mut llm, &tok)
        .expect("non-spoken 1");
    assert_eq!(term1.as_deref(), Some("no_action"));
    session.finalize_unit(&mut llm).expect("finalize 1");
}

#[test]
#[ignore = "requires PMETAL_MINICPMO_DIR pointing to a local MiniCPM-o 5.5 snapshot"]
fn real_minicpmo_duplex_fc_token_registry() {
    let dir_str = std::env::var("PMETAL_MINICPMO_DIR").expect("set PMETAL_MINICPMO_DIR");
    let tokenizer = Tokenizer::from_model_dir(dir_str).expect("load tokenizer");
    let reg = FcTokenRegistry::from_tokenizer(&tokenizer).expect("resolve 47 FC keys");
    assert_eq!(
        reg.id(FcSpecialTokenKey::NoAction).expect("no_action"),
        248_163
    );
    assert_eq!(
        reg.id(FcSpecialTokenKey::NonSpokenAbort).expect("abort"),
        248_167
    );
    assert_eq!(reg.id(FcSpecialTokenKey::UnitStart).expect("unit"), 248_094);
    assert_eq!(
        reg.id(FcSpecialTokenKey::ImagePlaceholder).expect("img_p"),
        248_077
    );
    assert_eq!(
        reg.id(FcSpecialTokenKey::AudioPlaceholder).expect("aud_p"),
        248_096
    );
    assert_eq!(
        reg.id(FcSpecialTokenKey::SpokenSlotEos).expect("slot_eos"),
        248_114
    );
    assert_eq!(
        reg.id(FcSpecialTokenKey::SpokenTurnEos).expect("turn_eos"),
        248_143
    );
    eprintln!(
        "real_minicpmo_duplex_fc_token_registry PASSED: {} keys, max_special_id={}",
        FcSpecialTokenKey::ALL.len(),
        reg.max_special_id()
    );
}
