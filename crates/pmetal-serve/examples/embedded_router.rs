//! Offline embedded `pmetal-serve` router construction and in-process request dispatch.
//!
//! Run with:
//! `cargo run -p pmetal-serve --example embedded_router`

use axum::body::Body;
use axum::http::{Request, StatusCode};
use pmetal_serve::server::{ServeConfig, build_router_for};
use pmetal_serve::{ModelSlot, ServedModels};
use std::path::PathBuf;
use tower::ServiceExt;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Configure server settings (including startup adapter bindings, checked at engine attach).
    let cfg = ServeConfig::builder()
        .startup_adapters(vec![(
            "demo-adapter".into(),
            PathBuf::from("./output/demo-adapter"),
        )])
        .max_concurrent(4)
        .build();

    // Mount a loading model slot (returns 503 for inference until filled, 200 for /health & /v1/models).
    let models = ServedModels::with_llm(ModelSlot::loading("offline-demo"));
    let router = build_router_for(models, &cfg);

    let health_resp = router
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty())?)
        .await?;
    assert_eq!(health_resp.status(), StatusCode::OK);
    println!("GET /health -> {}", health_resp.status());

    let models_resp = router
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty())?)
        .await?;
    assert_eq!(models_resp.status(), StatusCode::OK);
    println!("GET /v1/models -> {}", models_resp.status());

    Ok(())
}
