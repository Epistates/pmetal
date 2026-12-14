//! `POST /v1/audio/music` against a stand-in music generator: WAV output,
//! streamed PCM chunks, JSON response with metadata/ABC/tokens, `/v1/models`, and 503 readiness.

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine;
use pmetal_music::{
    CHANNELS, DitCondition, DitSamplerKind, MusicEvent, MusicReport, MusicRequest, PlanMetadata,
    SAMPLE_RATE,
};
use pmetal_serve::server::build_router_for;
use pmetal_serve::{ModelSlot, MusicEngine, MusicGenerator, ServeConfig, ServedModels};
use serde_json::{Value, json};
use tower::ServiceExt as _;

const MODEL: &str = "test-ace-music";

struct SeenCall {
    caption: String,
    duration: Option<f64>,
    sampler: DitSamplerKind,
    cfg_scale: f32,
}

struct MockMusicGenerator {
    seen: Arc<Mutex<Option<SeenCall>>>,
}

impl MusicGenerator for MockMusicGenerator {
    fn compose(
        &mut self,
        request: &MusicRequest,
        on_event: &mut dyn FnMut(MusicEvent),
    ) -> pmetal_music::Result<MusicReport> {
        *self.seen.lock().unwrap() = Some(SeenCall {
            caption: request.caption.clone(),
            duration: request.duration,
            sampler: request.sampler,
            cfg_scale: request.cfg_scale,
        });

        let chunk1 = vec![100i16, -100, 200, -200];
        let chunk2 = vec![300i16, -300, 400, -400];
        on_event(MusicEvent::PcmChunk {
            sample_rate: SAMPLE_RATE,
            channels: CHANNELS,
            samples: chunk1.clone(),
        });
        on_event(MusicEvent::PcmChunk {
            sample_rate: SAMPLE_RATE,
            channels: CHANNELS,
            samples: chunk2.clone(),
        });
        let mut pcm_i16 = chunk1;
        pcm_i16.extend_from_slice(&chunk2);

        Ok(MusicReport {
            plan_text: "duration: 10".into(),
            metadata: PlanMetadata {
                duration: Some(10.0),
                bpm: Some(120.0),
                keyscale: Some("C major".into()),
                timesignature: Some("4".into()),
                language: Some("zxx".into()),
                caption: Some(request.caption.clone()),
            },
            condition: DitCondition {
                caption: request.caption.clone(),
                lyrics: "[Instrumental]".into(),
                duration_seconds: 10.0,
                bpm: Some(120.0),
                timesignature: Some("4".into()),
                keyscale: Some("C major".into()),
                vocal_language: Some("zxx".into()),
            },
            abc_score: Some("X:1\nK:C\n|CDEF|".into()),
            music_tokens: vec![1, 2, 3, 4],
            sample_rate: SAMPLE_RATE,
            channels: CHANNELS,
            pcm_i16,
            seconds_elapsed: 0.05,
        })
    }
}

fn router(seen: &Arc<Mutex<Option<SeenCall>>>) -> axum::Router {
    let seen = Arc::clone(seen);
    let engine = MusicEngine::spawn(MODEL, move || {
        Ok(Box::new(MockMusicGenerator { seen }) as Box<dyn MusicGenerator>)
    })
    .unwrap();
    let models = ServedModels {
        music: Some(ModelSlot::ready(MODEL, engine)),
        ..ServedModels::default()
    };
    build_router_for(models, &ServeConfig::default())
}

#[tokio::test]
async fn music_route_serves_wav_pcm_json_and_models() {
    let seen = Arc::new(Mutex::new(None));
    let app = router(&seen);

    // 1. `/v1/models` advertises the loaded music model.
    let resp = app
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["data"][0]["id"], MODEL);

    // 2. Default WAV response returns valid RIFF/WAVE header.
    let body = json!({
        "model": MODEL,
        "caption": "warm analog synthwave",
        "duration": 10.0,
        "sampler": "ab3",
        "cfg_scale": 1.5
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/audio/music")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["content-type"], "audio/wav");
    let wav = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    {
        let recorded = seen.lock().unwrap();
        let recorded = recorded.as_ref().unwrap();
        assert_eq!(recorded.caption, "warm analog synthwave");
        assert_eq!(recorded.duration, Some(10.0));
        assert_eq!(recorded.sampler, DitSamplerKind::Ab3);
        assert!((recorded.cfg_scale - 1.5).abs() < 1e-6);
    }

    // 3. Streamed PCM response sets sample-rate & channel headers.
    let pcm_body = json!({
        "model": MODEL,
        "caption": "ambient piano",
        "response_format": "pcm"
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/audio/music")
                .header("content-type", "application/json")
                .body(Body::from(pcm_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["content-type"], "audio/pcm");
    assert_eq!(resp.headers()["x-sample-rate"], "48000");
    assert_eq!(resp.headers()["x-channels"], "2");
    let pcm = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(pcm.len(), 16); // 8 i16 samples = 16 bytes

    // 4. JSON response includes metadata, ABC score, and base64 WAV.
    let json_body = json!({
        "model": MODEL,
        "prompt": "jazz quartet",
        "response_format": "json"
    });
    let resp = app
        .oneshot(
            Request::post("/v1/audio/music")
                .header("content-type", "application/json")
                .body(Body::from(json_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let data: Value = serde_json::from_slice(
        &axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(data["sample_rate"], 48000);
    assert_eq!(data["channels"], 2);
    assert_eq!(data["music_token_count"], 4);
    assert_eq!(data["abc_score"], "X:1\nK:C\n|CDEF|");
    let decoded_wav = base64::engine::general_purpose::STANDARD
        .decode(data["audio_wav_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(&decoded_wav[0..4], b"RIFF");
}

#[tokio::test]
async fn loading_music_slot_returns_503_with_retry_after() {
    let models = ServedModels {
        music: Some(ModelSlot::loading(MODEL)),
        ..ServedModels::default()
    };
    let app = build_router_for(models, &ServeConfig::default());
    let resp = app
        .oneshot(
            Request::post("/v1/audio/music")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"model": MODEL, "caption": "lo-fi"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(resp.headers()["retry-after"], "2");
}
