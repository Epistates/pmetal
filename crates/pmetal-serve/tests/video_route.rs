//! HTTP route tests for `POST /v1/videos/generations` using a mock generator.

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use base64::Engine;
use pmetal_serve::server::build_router_for;
use pmetal_serve::video::{VideoEngine, VideoGenerator};
use pmetal_serve::{ModelSlot, ServeConfig, ServedModels};
use pmetal_video::{VideoEvent, VideoReport, WanRequest, WanVariant};
use tower::ServiceExt as _;

struct MockVideoGenerator {
    variant: WanVariant,
}

impl VideoGenerator for MockVideoGenerator {
    fn generate(
        &mut self,
        request: &WanRequest,
        on_event: &mut dyn FnMut(VideoEvent),
    ) -> pmetal_video::Result<VideoReport> {
        on_event(VideoEvent::Step {
            step: 1,
            total_steps: request.num_inference_steps,
            timestep: 999.0,
            expert: 1,
        });
        std::fs::write(&request.output_path, b"FAKEVIDEO")?;
        Ok(VideoReport {
            output_path: request.output_path.clone(),
            variant: self.variant,
            width: request.width,
            height: request.height,
            num_frames: request.num_frames,
            fps: request.fps,
            seed: request.seed,
            elapsed_secs: 0.25,
        })
    }
}

fn router_with_mock() -> axum::Router {
    let engine = VideoEngine::spawn("wan2.2-ti2v-5b", || {
        Ok(Box::new(MockVideoGenerator {
            variant: WanVariant::Ti2v5b,
        }) as Box<dyn VideoGenerator>)
    })
    .unwrap();
    let models = ServedModels {
        video: Some(ModelSlot::ready("wan2.2-ti2v-5b", engine)),
        ..ServedModels::default()
    };
    build_router_for(models, &ServeConfig::default())
}

#[tokio::test]
async fn video_route_returns_binary_and_json_and_404_on_unknown_model() {
    let app = router_with_mock();

    let binary_req = Request::builder()
        .method("POST")
        .uri("/v1/videos/generations")
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"model":"wan2.2-ti2v-5b","prompt":"a coastal train","width":64,"height":64,"num_frames":5}"#,
        ))
        .unwrap();
    let resp = app.clone().oneshot(binary_req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap(),
        "video/mp4"
    );
    let body = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    assert_eq!(&body[..], b"FAKEVIDEO");

    let json_req = Request::builder()
        .method("POST")
        .uri("/v1/videos/generations")
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"model":"wan2.2-ti2v-5b","prompt":"a coastal train","response_format":"b64_json"}"#,
        ))
        .unwrap();
    let jresp = app.clone().oneshot(json_req).await.unwrap();
    assert_eq!(jresp.status(), StatusCode::OK);
    let jbytes = to_bytes(jresp.into_body(), usize::MAX).await.unwrap();
    let v: serde_json::Value = serde_json::from_slice(&jbytes).unwrap();
    assert_eq!(v["variant"], "wan2.2-ti2v-5b");
    assert_eq!(v["format"], "mp4");
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(v["data"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    assert_eq!(&decoded, b"FAKEVIDEO");

    let missing_req = Request::builder()
        .method("POST")
        .uri("/v1/videos/generations")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"model":"other","prompt":"test"}"#))
        .unwrap();
    let mresp = app.oneshot(missing_req).await.unwrap();
    assert_eq!(mresp.status(), StatusCode::NOT_FOUND);
}
