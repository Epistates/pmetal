//! `POST /v1/audio/speech` against a stand-in synthesizer: the formats, the
//! validation, readiness, and a client leaving mid-stream.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::Request;
use futures::StreamExt as _;
use pmetal_serve::server::build_router_for;
use pmetal_serve::{ModelSlot, ServeConfig, ServedModels, SpeechEngine, SpokenLine, Synthesizer};
use pmetal_speech::{SpeechSampling, SynthesisOptions, SynthesisReport};
use serde_json::{Value, json};
use tower::ServiceExt as _;

const MODEL: &str = "test-tts";
const RATE: u32 = 24_000;
const PIECE: usize = 1920;

/// A request as the stand-in received it: text, speaker, language, delivery,
/// seed.
type Received = (String, String, String, Option<String>, u64);

/// What the stand-in saw.
#[derive(Default)]
struct Seen {
    last: Mutex<Option<Received>>,
    sampling: Mutex<Option<SpeechSampling>>,
    stopped: AtomicBool,
    pieces: AtomicUsize,
}

/// One piece of `PIECE` samples per character of the text.
struct StandIn {
    seen: Arc<Seen>,
    takes_instructions: bool,
}

impl Synthesizer for StandIn {
    fn voices(&self) -> Vec<String> {
        vec!["ryan".into(), "aiden".into()]
    }

    fn languages(&self) -> Vec<String> {
        vec!["auto".into(), "english".into()]
    }

    fn sample_rate(&self) -> u32 {
        RATE
    }

    fn takes_instructions(&self) -> bool {
        self.takes_instructions
    }

    fn synthesize(
        &mut self,
        line: &SpokenLine<'_>,
        options: &SynthesisOptions,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> pmetal_speech::Result<SynthesisReport> {
        *self.seen.last.lock().unwrap() = Some((
            line.text.to_owned(),
            line.voice.to_owned(),
            line.language.to_owned(),
            line.delivery.map(str::to_owned),
            options.seed,
        ));
        *self.seen.sampling.lock().unwrap() = Some(options.sampling.clone());
        let mut report = SynthesisReport::default();
        for i in 0..line.text.chars().count() {
            std::thread::sleep(Duration::from_millis(5));
            let piece = vec![(i % 7) as f32 / 10.0; PIECE];
            self.seen.pieces.fetch_add(1, Ordering::SeqCst);
            report.samples += PIECE;
            if on_audio(&piece).is_break() {
                self.seen.stopped.store(true, Ordering::SeqCst);
                report.stopped = true;
                break;
            }
        }
        Ok(report)
    }
}

fn router(seen: &Arc<Seen>) -> axum::Router {
    router_for(seen, true)
}

fn router_for(seen: &Arc<Seen>, takes_instructions: bool) -> axum::Router {
    let seen = Arc::clone(seen);
    let engine = SpeechEngine::spawn(MODEL, move || {
        Ok(Box::new(StandIn {
            seen,
            takes_instructions,
        }) as Box<dyn Synthesizer>)
    })
    .expect("spawn");
    build_router_for(
        ServedModels {
            speech: Some(ModelSlot::ready(MODEL, engine)),
            ..ServedModels::default()
        },
        &ServeConfig::default(),
    )
}

async fn post(router: &axum::Router, path: &str, body: Value) -> axum::response::Response {
    let request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    router.clone().oneshot(request).await.unwrap()
}

async fn bytes(response: axum::response::Response) -> Vec<u8> {
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap()
        .to_vec()
}

async fn error_of(response: axum::response::Response) -> (u16, Value) {
    let status = response.status().as_u16();
    let body: Value = serde_json::from_slice(&bytes(response).await).unwrap();
    (status, body["error"].clone())
}

#[tokio::test]
async fn pcm_streams_16_bit_samples_at_the_models_rate() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen);
    let response = post(
        &router,
        "/v1/audio/speech",
        json!({"model": MODEL, "input": "hello", "voice": "Ryan", "response_format": "pcm",
               "instructions": "quietly", "seed": 7}),
    )
    .await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "audio/pcm");
    assert_eq!(response.headers()["x-sample-rate"], "24000");
    let body = bytes(response).await;
    assert_eq!(body.len(), 5 * PIECE * 2, "five pieces of 16-bit samples");
    // The fourth piece is 0.3 of full scale.
    let sample = i16::from_le_bytes([body[3 * PIECE * 2], body[3 * PIECE * 2 + 1]]);
    assert_eq!(sample, (0.3f32 * f32::from(i16::MAX)).round() as i16);
    let last = seen.last.lock().unwrap().clone().unwrap();
    assert_eq!(
        last,
        (
            "hello".into(),
            "ryan".into(),
            "auto".into(),
            Some("quietly".into()),
            7
        )
    );
}

#[tokio::test]
async fn wav_is_one_file_with_its_header() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen);
    let response = post(
        &router,
        "/v1/audio/speech",
        json!({"model": MODEL, "input": "abc", "voice": "aiden", "language": "english"}),
    )
    .await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "audio/wav");
    let body = bytes(response).await;
    assert_eq!(&body[0..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(body[24..28].try_into().unwrap()), RATE);
    assert_eq!(body.len(), 44 + 3 * PIECE * 2);
}

#[tokio::test]
async fn requests_it_cannot_serve_are_refused_by_field() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen);
    let ask = |extra: Value| {
        let mut body = json!({"model": MODEL, "input": "hi", "voice": "ryan"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        post(&router, "/v1/audio/speech", body)
    };
    let cases = [
        (json!({"voice": "nova"}), 400, "voice"),
        (json!({"response_format": "mp3"}), 400, "response_format"),
        (json!({"speed": 1.5}), 400, "speed"),
        (json!({"stream_format": "sse"}), 400, "stream_format"),
        (json!({"input": "   "}), 400, "input"),
        (json!({"language": "klingon"}), 400, "language"),
        (json!({"model": "tts-1"}), 404, "model"),
    ];
    for (extra, status, param) in cases {
        let (got, error) = error_of(ask(extra.clone()).await).await;
        assert_eq!(got, status, "{extra}: {error}");
        assert_eq!(error["param"], param, "{extra}: {error}");
    }
    assert!(
        seen.last.lock().unwrap().is_none(),
        "nothing was synthesized"
    );
}

#[tokio::test]
async fn a_speech_only_server_lists_its_model_and_refuses_chat() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen);
    let list = router
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let list: Value = serde_json::from_slice(&bytes(list).await).unwrap();
    assert_eq!(list["data"][0]["id"], MODEL);
    let (status, error) = error_of(
        post(
            &router,
            "/v1/chat/completions",
            json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await,
    )
    .await;
    assert_eq!(status, 404, "{error}");
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .contains("no language model")
    );
}

#[tokio::test]
async fn a_loading_model_is_unlisted_and_asks_the_client_to_retry() {
    let router = build_router_for(
        ServedModels {
            speech: Some(ModelSlot::loading(MODEL)),
            ..ServedModels::default()
        },
        &ServeConfig::default(),
    );
    let list = router
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let list: Value = serde_json::from_slice(&bytes(list).await).unwrap();
    assert_eq!(list["data"], json!([]));
    let response = post(
        &router,
        "/v1/audio/speech",
        json!({"model": MODEL, "input": "hi", "voice": "ryan"}),
    )
    .await;
    assert_eq!(response.status(), 503);
    assert!(response.headers().contains_key("retry-after"));
    let (_, error) = error_of(response).await;
    assert_eq!(error["code"], "model_loading");
}

#[tokio::test]
async fn a_client_that_leaves_stops_the_synthesis() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen);
    let text = "x".repeat(400);
    let response = post(
        &router,
        "/v1/audio/speech",
        json!({"model": MODEL, "input": text, "voice": "ryan", "response_format": "pcm"}),
    )
    .await;
    let mut stream = response.into_body().into_data_stream();
    stream.next().await.expect("a first piece").unwrap();
    drop(stream);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !seen.stopped.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        seen.stopped.load(Ordering::SeqCst),
        "the synthesis kept going"
    );
    assert!(
        seen.pieces.load(Ordering::SeqCst) < 400,
        "the whole clip was synthesized for nobody"
    );
}

#[tokio::test]
async fn sampling_reaches_the_model_and_bad_values_are_refused() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen);
    let ok = post(
        &router,
        "/v1/audio/speech",
        json!({"model": MODEL, "input": "hi", "voice": "ryan", "temperature": 0.7,
               "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.2}),
    )
    .await;
    assert_eq!(ok.status(), 200);
    let sampling = seen.sampling.lock().unwrap().clone().unwrap();
    assert!(sampling.do_sample);
    assert_eq!(
        (
            sampling.temperature,
            sampling.top_k,
            sampling.top_p,
            sampling.repetition_penalty
        ),
        (0.7, 20, 0.8, 1.2)
    );
    assert_eq!(
        (
            sampling.predictor_temperature,
            sampling.predictor_top_k,
            sampling.predictor_top_p
        ),
        (0.7, 20, 0.8)
    );
    // Temperature 0 draws greedily.
    let greedy = post(
        &router,
        "/v1/audio/speech",
        json!({"model": MODEL, "input": "hi", "voice": "ryan", "temperature": 0}),
    )
    .await;
    assert_eq!(greedy.status(), 200);
    assert!(!seen.sampling.lock().unwrap().clone().unwrap().do_sample);
    for (extra, param) in [
        (json!({"temperature": 3.0}), "temperature"),
        (json!({"top_p": 0.0}), "top_p"),
        (json!({"repetition_penalty": -1.0}), "repetition_penalty"),
    ] {
        let mut body = json!({"model": MODEL, "input": "hi", "voice": "ryan"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let (status, error) = error_of(post(&router, "/v1/audio/speech", body).await).await;
        assert_eq!(
            (status, error["param"].as_str()),
            (400, Some(param)),
            "{error}"
        );
    }
}

#[tokio::test]
async fn instructions_to_a_model_that_reads_none_are_refused() {
    let seen = Arc::new(Seen::default());
    let router = router_for(&seen, false);
    let (status, error) = error_of(
        post(
            &router,
            "/v1/audio/speech",
            json!({"model": MODEL, "input": "hi", "voice": "ryan", "instructions": "quietly"}),
        )
        .await,
    )
    .await;
    assert_eq!(
        (status, error["param"].as_str()),
        (400, Some("instructions"))
    );
    // Without them, it speaks.
    let ok = post(
        &router,
        "/v1/audio/speech",
        json!({"model": MODEL, "input": "hi", "voice": "ryan"}),
    )
    .await;
    assert_eq!(ok.status(), 200);
}
