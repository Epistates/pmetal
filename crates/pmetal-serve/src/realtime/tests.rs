use super::*;

use crate::models::ServedModels;
use crate::responses::MAX_CONCURRENT_WS_CONNECTIONS;
use crate::server::{ServeConfig, build_router_for, build_router_for_with_state};
use axum::body::Body;
use axum::http::{StatusCode, header};
use tower::ServiceExt as _;

fn encode_client_masked(opcode: Opcode, payload: &[u8]) -> Vec<u8> {
    let mask = [0x37u8, 0xFA, 0x21, 0x3D];
    let mut wire = Vec::with_capacity(14 + payload.len());
    let op_byte = match opcode {
        Opcode::Continuation => 0x0,
        Opcode::Text => 0x1,
        Opcode::Binary => 0x2,
        Opcode::Close => 0x8,
        Opcode::Ping => 0x9,
        Opcode::Pong => 0xA,
    };
    wire.push(0x80 | op_byte);
    let len = payload.len();
    if len <= 125 {
        wire.push(0x80 | len as u8);
    } else if len <= u16::MAX as usize {
        wire.push(0x80 | 126);
        wire.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        wire.push(0x80 | 127);
        wire.extend_from_slice(&(len as u64).to_be_bytes());
    }
    wire.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        wire.push(b ^ mask[i % 4]);
    }
    wire
}

struct MockRealtimeBackend {
    opened: usize,
    barge_ins: usize,
    closed: bool,
    units: Vec<BackendUnitInput>,
}

impl RealtimeBackend for MockRealtimeBackend {
    fn open_or_update<'a>(
        &'a mut self,
        _cfg: &'a SessionSettings,
    ) -> BoxFuture<'a, Result<(), String>> {
        self.opened += 1;
        Box::pin(async { Ok(()) })
    }

    fn step_unit<'a>(
        &'a mut self,
        unit: BackendUnitInput,
    ) -> BoxFuture<'a, Result<BackendUnitOutput, String>> {
        let had_tool_resp = !unit.tool_responses.is_empty();
        self.units.push(unit);
        Box::pin(async move {
            if had_tool_resp {
                Ok(BackendUnitOutput {
                    is_listen: false,
                    end_of_turn: true,
                    text: "It is 18C.".into(),
                    audio_24k: Some(vec![0.1f32; 4]),
                    ..Default::default()
                })
            } else {
                Ok(BackendUnitOutput {
                    is_listen: false,
                    end_of_turn: true,
                    text: "Checking.".into(),
                    audio_24k: Some(vec![0.25f32; 4]),
                    tool_calls: vec![BackendToolCall {
                        call_id: "call_abc".into(),
                        name: "get_weather".into(),
                        arguments: r#"{"city":"SF"}"#.into(),
                    }],
                    ..Default::default()
                })
            }
        })
    }

    fn barge_in<'a>(&'a mut self) -> BoxFuture<'a, Result<bool, String>> {
        self.barge_ins += 1;
        Box::pin(async { Ok(true) })
    }

    fn close(&mut self) {
        self.closed = true;
    }
}

#[test]
fn pcm16_base64_and_resampler_roundtrip() {
    let input = vec![0.0f32, 0.5, -0.5, 1.0, -1.0];
    let b64 = encode_pcm16_le_base64(&input);
    let decoded = decode_pcm16_le_base64(&b64).expect("decode");
    assert_eq!(decoded.len(), input.len());
    for (a, b) in input.iter().zip(decoded.iter()) {
        assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }
    let odd_b64 = base64::engine::general_purpose::STANDARD.encode([1u8, 2, 3]);
    assert!(decode_pcm16_le_base64(&odd_b64).is_err());

    // 24 kHz (240 samples = 10 ms) -> 16 kHz (160 samples = 10 ms).
    let sine: Vec<f32> = (0..240)
        .map(|i| (i as f32 / 240.0 * std::f32::consts::TAU).sin())
        .collect();
    let resampled = resample_mono_linear(&sine, 24_000, 16_000);
    assert_eq!(resampled.len(), 160);
    assert_eq!(resample_mono_linear(&sine, 16_000, 16_000).len(), 240);
}

#[tokio::test]
async fn realtime_ws_blocks_cswsh_origin_and_enforces_semaphore() {
    let cfg = ServeConfig::builder().host("127.0.0.1").port(8080).build();
    let router = build_router_for(ServedModels::default(), &cfg);

    // Cross-origin attempt must be blocked with 403.
    let evil_ws = axum::http::Request::get("/v1/realtime")
        .header(header::HOST, "127.0.0.1:8080")
        .header(header::ORIGIN, "https://evil.example")
        .header(header::UPGRADE, "websocket")
        .header(header::CONNECTION, "Upgrade")
        .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==") // gitleaks:allow
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        router.oneshot(evil_ws).await.unwrap().status(),
        StatusCode::FORBIDDEN
    );

    // Exhausted semaphore must return 429 + Retry-After: 1.
    let (router2, state) = build_router_for_with_state(ServedModels::default(), &cfg);
    let _held = Arc::clone(&state.ws_permits)
        .try_acquire_many_owned(MAX_CONCURRENT_WS_CONNECTIONS as u32)
        .unwrap();
    let busy_ws = axum::http::Request::get("/v1/realtime")
        .header(header::HOST, "127.0.0.1:8080")
        .header(header::ORIGIN, "http://localhost:8080")
        .header(header::UPGRADE, "websocket")
        .header(header::CONNECTION, "Upgrade")
        .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==") // gitleaks:allow
        .body(Body::empty())
        .unwrap();
    let resp = router2.oneshot(busy_ws).await.unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(resp.headers().get(header::RETRY_AFTER).unwrap(), "1");
}

#[tokio::test]
async fn realtime_protocol_session_audio_tool_call_barge_in_and_errors() {
    let (mut client_write, server_read) = tokio::io::duplex(64 * 1024);
    let (mut client_read, server_write) = tokio::io::duplex(64 * 1024);

    let backend = MockRealtimeBackend {
        opened: 0,
        barge_ins: 0,
        closed: false,
        units: Vec::new(),
    };
    let driver = SessionDriver::new(
        "sess_test".into(),
        SessionSettings::new("mock-omni".into()),
        Box::new(backend),
    );
    let server_task = tokio::spawn(run_realtime_loop(
        server_read,
        server_write,
        driver,
        Duration::from_secs(5),
    ));

    async fn send_json(w: &mut tokio::io::DuplexStream, v: Value) {
        let wire = encode_client_masked(Opcode::Text, v.to_string().as_bytes());
        w.write_all(&wire).await.unwrap();
    }
    let mut frag = FragmentState::default();
    async fn read_json(r: &mut tokio::io::DuplexStream, f: &mut FragmentState) -> Value {
        let frame = crate::websocket::read_server_frame(r, f, Duration::from_secs(2))
            .await
            .unwrap()
            .expect("server frame");
        assert_eq!(frame.opcode, Opcode::Text);
        serde_json::from_slice::<Value>(&frame.payload).unwrap()
    }

    // 1. session.created
    let ev = read_json(&mut client_read, &mut frag).await;
    assert_eq!(ev["type"], "session.created");

    // 2. session.update
    send_json(
        &mut client_write,
        json!({
            "type": "session.update",
            "session": {
                "instructions": "Be concise",
                "turn_detection": { "threshold": 0.35 },
                "input_audio_sample_rate": 16000
            }
        }),
    )
    .await;
    let ev = read_json(&mut client_read, &mut frag).await;
    assert_eq!(ev["type"], "session.updated");
    assert_eq!(ev["session"]["instructions"], "Be concise");

    // 3. input_audio_buffer.append + commit triggers tool call + audio delta
    let audio_b64 = encode_pcm16_le_base64(&vec![0.1f32; 160]);
    send_json(
        &mut client_write,
        json!({ "type": "input_audio_buffer.append", "audio": audio_b64 }),
    )
    .await;
    send_json(
        &mut client_write,
        json!({ "type": "input_audio_buffer.commit" }),
    )
    .await;
    let mut seen = Vec::new();
    loop {
        let e = read_json(&mut client_read, &mut frag).await;
        let ty = e["type"].as_str().unwrap().to_string();
        seen.push(ty.clone());
        if ty == "response.done" {
            break;
        }
    }
    assert!(seen.contains(&"input_audio_buffer.committed".to_string()));
    assert!(seen.contains(&"response.audio_transcript.delta".to_string()));
    assert!(seen.contains(&"response.audio.delta".to_string()));
    assert!(seen.contains(&"response.function_call_arguments.done".to_string()));

    // 4. function_call_output + response.create
    send_json(
        &mut client_write,
        json!({
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": "{\"temp\":18}"
            }
        }),
    )
    .await;
    assert_eq!(
        read_json(&mut client_read, &mut frag).await["type"],
        "conversation.item.created"
    );
    send_json(&mut client_write, json!({ "type": "response.create" })).await;
    loop {
        let e = read_json(&mut client_read, &mut frag).await;
        if e["type"] == "response.done" {
            break;
        }
    }

    // 5. response.cancel (barge-in)
    send_json(&mut client_write, json!({ "type": "response.cancel" })).await;
    let cancel_ev = read_json(&mut client_read, &mut frag).await;
    assert_eq!(cancel_ev["type"], "response.done");
    assert_eq!(cancel_ev["response"]["status"], "cancelled");

    // 6. Malformed JSON recovers cleanly with error event.
    let bad = encode_client_masked(Opcode::Text, b"{not json");
    client_write.write_all(&bad).await.unwrap();
    let err_ev = read_json(&mut client_read, &mut frag).await;
    assert_eq!(err_ev["type"], "error");
    assert_eq!(err_ev["error"]["code"], "invalid_json");

    // 7. Close(1000) cleanly shuts down.
    let close = encode_client_masked(Opcode::Close, &[]);
    client_write.write_all(&close).await.unwrap();
    let reply =
        crate::websocket::read_server_frame(&mut client_read, &mut frag, Duration::from_secs(1))
            .await
            .unwrap()
            .expect("close reply");
    assert_eq!(reply.opcode, Opcode::Close);
    assert_eq!(
        u16::from_be_bytes([reply.payload[0], reply.payload[1]]),
        CLOSE_NORMAL
    );
    server_task.await.unwrap();
}

#[cfg(feature = "speech")]
struct MockVoiceStages {
    barge_in_on_chunk: usize,
    tts_calls: usize,
}

#[cfg(feature = "speech")]
impl VoicePipelineStages for MockVoiceStages {
    fn transcribe<'a>(&'a mut self, pcm_16k: Vec<f32>) -> BoxFuture<'a, Result<String, String>> {
        assert!(!pcm_16k.is_empty());
        Box::pin(async { Ok("Hello assistant.".to_string()) })
    }

    fn stream_llm<'a>(
        &'a mut self,
        user_text: String,
        _cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> BoxFuture<'a, Result<Vec<String>, String>> {
        assert_eq!(user_text, "Hello assistant.");
        Box::pin(async {
            Ok(vec![
                "First sentence.".to_string(),
                "Second sentence.".to_string(),
            ])
        })
    }

    fn synthesize_chunk<'a>(
        &'a mut self,
        _text_chunk: String,
        _voice: String,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, String>> {
        self.tts_calls += 1;
        let hit_cancel = self.barge_in_on_chunk == self.tts_calls;
        Box::pin(async move {
            if hit_cancel {
                cancel.store(true, std::sync::atomic::Ordering::Release);
            }
            Ok(vec![vec![0.1f32; 240]])
        })
    }
}

#[cfg(feature = "speech")]
#[tokio::test]
async fn composable_voice_orchestrator_vad_stt_llm_tts_and_barge_in() {
    let vad_cfg = pmetal_speech::vad::VadConfig {
        min_speech_frames: 2,
        min_silence_frames: 2,
        ..Default::default()
    };
    let mut backend = ComposableVoiceBackend::new(
        Box::new(MockVoiceStages {
            barge_in_on_chunk: 0,
            tts_calls: 0,
        }),
        vad_cfg.clone(),
    );
    let quiet = vec![0.0005f32; 512];
    let speech: Vec<f32> = (0..512)
        .map(|i| (i as f32 / 16_000.0 * 440.0 * std::f32::consts::TAU).sin() * 0.3)
        .collect();
    let mut events = Vec::new();
    for _ in 0..3 {
        backend
            .push_audio_streaming(&quiet, &mut events)
            .unwrap()
            .await
            .unwrap();
    }
    for _ in 0..3 {
        backend
            .push_audio_streaming(&speech, &mut events)
            .unwrap()
            .await
            .unwrap();
    }
    for _ in 0..3 {
        backend
            .push_audio_streaming(&quiet, &mut events)
            .unwrap()
            .await
            .unwrap();
    }
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "input_audio_buffer.speech_started")
    );
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "input_audio_buffer.speech_stopped")
    );
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "conversation.item.input_audio_transcription.completed")
    );
    assert!(events.iter().any(|e| e["type"] == "response.audio.delta"));
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "response.done" && e["response"]["status"] == "completed")
    );

    // Verify barge-in cancels immediately between TTS chunks.
    let mut cancel_backend = ComposableVoiceBackend::new(
        Box::new(MockVoiceStages {
            barge_in_on_chunk: 1,
            tts_calls: 0,
        }),
        vad_cfg,
    );
    let out = cancel_backend
        .step_unit(BackendUnitInput {
            text: Some("Hello assistant.".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(out.barge_in_triggered);
}
