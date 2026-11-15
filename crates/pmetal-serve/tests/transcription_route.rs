//! `POST /v1/audio/transcriptions` against a stand-in transcriber: the
//! multipart form, the formats, word timestamps, and what is refused.

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::Request;
use pmetal_serve::server::build_router_for;
use pmetal_serve::{ModelSlot, ServeConfig, ServedModels, Transcriber, TranscriptionEngine};
use pmetal_speech::{TranscribeOptions, Transcription, WordTiming};
use serde_json::Value;
use tower::ServiceExt as _;

const MODEL: &str = "test-asr";
const BOUNDARY: &str = "pmetal-test-boundary";

/// A request the route refuses: its text fields, its file, the status, and
/// the field the error names.
type Case<'a> = (&'a [(&'a str, &'a str)], Option<&'a [u8]>, u16, &'a str);

/// A request as the stand-in received it: samples, rate, language, context.
type Received = (usize, u32, Option<String>, Option<String>);

#[derive(Default)]
struct Seen {
    last: Mutex<Option<Received>>,
    aligned: Mutex<Option<(String, Option<String>)>>,
}

/// "hello world", in English unless told otherwise; each word half a second.
struct StandIn {
    seen: Arc<Seen>,
    aligns: bool,
}

impl Transcriber for StandIn {
    fn aligns(&self) -> bool {
        self.aligns
    }

    fn transcribe(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        options: &TranscribeOptions,
        words: bool,
    ) -> pmetal_speech::Result<(Transcription, Option<Vec<WordTiming>>)> {
        *self.seen.last.lock().unwrap() = Some((
            audio.len(),
            sample_rate,
            options.language.clone(),
            options.context.clone(),
        ));
        if options.language.as_deref() == Some("klingon") {
            return Err(pmetal_speech::SpeechError::Request(
                "language `klingon` is not one of this model's".into(),
            ));
        }
        let transcription = Transcription {
            text: "Hello, world.".into(),
            language: Some(options.language.clone().unwrap_or_else(|| "English".into())),
        };
        if !words {
            return Ok((transcription, None));
        }
        *self.seen.aligned.lock().unwrap() =
            Some((transcription.text.clone(), transcription.language.clone()));
        Ok((
            transcription,
            Some(vec![
                WordTiming {
                    word: "Hello".into(),
                    start: 0.0,
                    end: 0.5,
                },
                WordTiming {
                    word: "world".into(),
                    start: 0.5,
                    end: 1.0,
                },
            ]),
        ))
    }
}

fn router(seen: &Arc<Seen>, aligns: bool) -> axum::Router {
    let seen = Arc::clone(seen);
    let engine = TranscriptionEngine::spawn(MODEL, move || {
        Ok(Box::new(StandIn { seen, aligns }) as Box<dyn Transcriber>)
    })
    .expect("spawn");
    build_router_for(
        ServedModels {
            transcription: Some(ModelSlot::ready(MODEL, engine)),
            ..ServedModels::default()
        },
        &ServeConfig::default(),
    )
}

/// A 16-bit mono WAV of `frames` samples at `rate`.
fn wav(frames: usize, rate: u32) -> Vec<u8> {
    let data_len = (frames * 2) as u32;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    bytes.extend(std::iter::repeat_n(0u8, frames * 2));
    bytes
}

/// A multipart body: text fields, then `file` if given.
fn form(fields: &[(&str, &str)], file: Option<&[u8]>) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    if let Some(file) = file {
        body.extend_from_slice(
            format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(file);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}

async fn post(router: &axum::Router, body: Vec<u8>) -> axum::response::Response {
    let request = Request::post("/v1/audio/transcriptions")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .body(Body::from(body))
        .unwrap();
    router.clone().oneshot(request).await.unwrap()
}

async fn bytes(response: axum::response::Response) -> Vec<u8> {
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap()
        .to_vec()
}

async fn json_of(response: axum::response::Response) -> (u16, Value) {
    let status = response.status().as_u16();
    (
        status,
        serde_json::from_slice(&bytes(response).await).unwrap(),
    )
}

#[tokio::test]
async fn json_is_the_text_and_the_form_reaches_the_model() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen, false);
    let response = post(
        &router,
        form(
            &[
                ("model", MODEL),
                ("language", "en"),
                ("prompt", "TurboClipboard mcpotion pmetal"),
            ],
            Some(&wav(16_000, 16_000)),
        ),
    )
    .await;
    let (status, body) = json_of(response).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body, serde_json::json!({"text": "Hello, world."}));
    assert_eq!(
        seen.last.lock().unwrap().clone().unwrap(),
        (
            16_000,
            16_000,
            Some("en".into()),
            Some("TurboClipboard mcpotion pmetal".into())
        )
    );
}

#[tokio::test]
async fn the_rate_travels_with_the_audio() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen, false);
    let response = post(
        &router,
        form(&[("model", MODEL)], Some(&wav(48_000, 48_000))),
    )
    .await;
    assert_eq!(response.status(), 200);
    let (samples, rate, language, context) = seen.last.lock().unwrap().clone().unwrap();
    assert_eq!(
        (samples, rate, language, context),
        (48_000, 48_000, None, None)
    );
}

/// A compressed recording is decoded: half a second of a tone at 16 kHz,
/// AAC in M4A, as the vocoder's tests hold it.
#[tokio::test]
async fn a_compressed_recording_is_decoded() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen, false);
    let m4a = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../pmetal-vocoder/tests/fixtures/audio/tone.m4a"
    ))
    .expect("fixture");
    let response = post(&router, form(&[("model", MODEL)], Some(&m4a))).await;
    assert_eq!(response.status(), 200);
    let (samples, rate, _, _) = seen.last.lock().unwrap().clone().unwrap();
    assert_eq!((samples, rate), (8_000, 16_000));
}

#[tokio::test]
async fn text_is_the_transcript_alone() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen, false);
    let response = post(
        &router,
        form(
            &[("model", MODEL), ("response_format", "text")],
            Some(&wav(8_000, 16_000)),
        ),
    )
    .await;
    assert_eq!(response.status(), 200);
    assert!(
        response.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/plain")
    );
    assert_eq!(bytes(response).await, b"Hello, world.");
}

#[tokio::test]
async fn verbose_json_times_words_with_an_aligner() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen, true);
    let response = post(
        &router,
        form(
            &[
                ("model", MODEL),
                ("response_format", "verbose_json"),
                ("timestamp_granularities[]", "word"),
            ],
            Some(&wav(24_000, 16_000)),
        ),
    )
    .await;
    let (status, body) = json_of(response).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["task"], "transcribe");
    assert_eq!(body["language"], "english");
    assert_eq!(body["duration"], 1.5);
    assert_eq!(body["text"], "Hello, world.");
    assert_eq!(
        body["words"],
        serde_json::json!([
            {"word": "Hello", "start": 0.0, "end": 0.5},
            {"word": "world", "start": 0.5, "end": 1.0},
        ])
    );
    // The words are timed in the transcript's language.
    assert_eq!(
        seen.aligned.lock().unwrap().clone().unwrap(),
        ("Hello, world.".into(), Some("English".into()))
    );
}

#[tokio::test]
async fn verbose_json_without_granularities_has_no_words() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen, true);
    let response = post(
        &router,
        form(
            &[("model", MODEL), ("response_format", "verbose_json")],
            Some(&wav(16_000, 16_000)),
        ),
    )
    .await;
    let (status, body) = json_of(response).await;
    assert_eq!(status, 200);
    assert!(body.get("words").is_none(), "{body}");
    assert!(seen.aligned.lock().unwrap().is_none());
}

#[tokio::test]
async fn requests_it_cannot_serve_are_refused_by_field() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen, false);
    let audio = wav(16_000, 16_000);
    let cases: [Case<'_>; 10] = [
        (
            &[("model", MODEL), ("response_format", "srt")],
            Some(&audio),
            400,
            "response_format",
        ),
        (
            &[("model", MODEL), ("temperature", "0.7")],
            Some(&audio),
            400,
            "temperature",
        ),
        (
            &[("model", MODEL), ("stream", "true")],
            Some(&audio),
            400,
            "stream",
        ),
        (
            &[
                ("model", MODEL),
                ("response_format", "verbose_json"),
                ("timestamp_granularities[]", "segment"),
            ],
            Some(&audio),
            400,
            "timestamp_granularities",
        ),
        // Words need verbose_json, and an aligner this server lacks.
        (
            &[("model", MODEL), ("timestamp_granularities[]", "word")],
            Some(&audio),
            400,
            "timestamp_granularities",
        ),
        (
            &[
                ("model", MODEL),
                ("response_format", "verbose_json"),
                ("timestamp_granularities[]", "word"),
            ],
            Some(&audio),
            400,
            "timestamp_granularities",
        ),
        (&[("model", MODEL)], None, 400, "file"),
        (&[("model", MODEL)], Some(b"ID3 not a wav"), 400, "file"),
        (&[("response_format", "json")], Some(&audio), 400, "model"),
        (&[("model", "whisper-1")], Some(&audio), 404, "model"),
    ];
    for (fields, file, status, param) in cases {
        let (got, body) = json_of(post(&router, form(fields, file)).await).await;
        assert_eq!(got, status, "{fields:?}: {body}");
        assert_eq!(body["error"]["param"], param, "{fields:?}: {body}");
    }
    assert!(
        seen.last.lock().unwrap().is_none(),
        "nothing was transcribed"
    );
}

#[tokio::test]
async fn a_language_the_model_does_not_name_is_a_bad_request() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen, false);
    let response = post(
        &router,
        form(
            &[("model", MODEL), ("language", "klingon")],
            Some(&wav(16_000, 16_000)),
        ),
    )
    .await;
    let (status, body) = json_of(response).await;
    assert_eq!(status, 400, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("klingon")
    );
}

#[tokio::test]
async fn a_body_that_is_not_a_form_is_refused() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen, false);
    let request = Request::post("/v1/audio/transcriptions")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"model": "test-asr"}"#))
        .unwrap();
    let response = router.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), 415);
}

#[tokio::test]
async fn a_transcription_only_server_lists_its_model() {
    let seen = Arc::new(Seen::default());
    let router = router(&seen, false);
    let request = Request::get("/v1/models").body(Body::empty()).unwrap();
    let (status, body) = json_of(router.clone().oneshot(request).await.unwrap()).await;
    assert_eq!(status, 200);
    assert_eq!(body["data"][0]["id"], MODEL);
}
