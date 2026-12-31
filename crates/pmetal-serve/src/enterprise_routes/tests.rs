use super::*;

use crate::models::ServedModels;
use crate::server::{ServeConfig, build_router_for, build_router_for_with_state};
use axum::body::Body;
use axum::http::Request;
use tower::ServiceExt as _;

#[tokio::test]
async fn files_and_batches_lifecycle_and_path_traversal_guard() {
    let cfg = ServeConfig::builder().host("127.0.0.1").port(8080).build();
    let router = build_router_for(ServedModels::default(), &cfg);

    // Create file
    let resp = router
        .clone()
        .oneshot(
            Request::post("/v1/files")
                .header(header::HOST, "127.0.0.1:8080")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"filename":"job.jsonl","purpose":"batch","content":"{\"a\":1}\n"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let file: Value = serde_json::from_slice(&bytes).unwrap();
    let file_id = file["id"].as_str().unwrap().to_string();

    // Create batch
    let resp = router
        .clone()
        .oneshot(
            Request::post("/v1/batches")
                .header(header::HOST, "127.0.0.1:8080")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "input_file_id": file_id,
                        "endpoint": "/v1/chat/completions"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);
    let batch_bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let batch: Value = serde_json::from_slice(&batch_bytes).unwrap();
    let batch_id = batch["id"].as_str().unwrap().to_string();

    // Cancel batch
    let resp = router
        .clone()
        .oneshot(
            Request::post(format!("/v1/batches/{batch_id}/cancel"))
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let cancel_bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let cancelled: Value = serde_json::from_slice(&cancel_bytes).unwrap();
    assert_eq!(cancelled["status"], "cancelled");

    // Props + slots
    let props_resp = router
        .clone()
        .oneshot(
            Request::get("/props")
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(props_resp.status(), StatusCode::OK);
    let slot_save = router
        .clone()
        .oneshot(
            Request::post("/slots/0?action=save")
                .header(header::HOST, "127.0.0.1:8080")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"filename":"s0.bin"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(slot_save.status(), StatusCode::OK);
    let slot_bad = router
        .oneshot(
            Request::post("/slots/0?action=save")
                .header(header::HOST, "127.0.0.1:8080")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"filename":"../escape.bin"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(slot_bad.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn resumable_sse_replays_after_last_event_id() {
    let cfg = ServeConfig::builder().host("127.0.0.1").port(8080).build();
    let (router, state) = build_router_for_with_state(ServedModels::default(), &cfg);
    let id = state.enterprise.create_stream(Some("m".into()));
    assert_eq!(
        state.enterprise.append_stream_event(&id, "token", "hello"),
        Some(1)
    );
    assert_eq!(
        state.enterprise.append_stream_event(&id, "token", "world"),
        Some(2)
    );
    state.enterprise.finish_stream(&id);

    let lookup = router
        .clone()
        .oneshot(
            Request::get(format!("/v1/streams/lookup?id={id}"))
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(lookup.status(), StatusCode::OK);
    let lb: Value = serde_json::from_slice(
        &axum::body::to_bytes(lookup.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(lb["last_seq"], 2);
    assert_eq!(lb["finished"], true);

    let replay = router
        .oneshot(
            Request::get(format!("/v1/stream/{id}"))
                .header(header::HOST, "127.0.0.1:8080")
                .header("last-event-id", "1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(replay.status(), StatusCode::OK);
    let body = String::from_utf8(
        axum::body::to_bytes(replay.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(!body.contains("hello"), "seq 1 should be skipped: {body}");
    assert!(body.contains("world"), "seq 2 should be replayed: {body}");
}
