//! End-to-end HTTP integration tests for Ollama API compatibility (`/api/*`
//! and `/ollama/api/*`).

use crate::support;

use axum::http::StatusCode;
use pmetal_serve::ServeConfig;
use serde_json::{Value, json};
use support::*;

#[tokio::test(flavor = "multi_thread")]
async fn ollama_discovery_version_tags_ps_and_show() {
    let (router, _dir) = tiny(256).router(&ServeConfig::default());

    let ver = get(&router, "/api/version").await;
    assert_eq!(ver.status, StatusCode::OK);
    assert!(ver.json()["version"].as_str().is_some());

    // Both /api/tags and /ollama/api/tags list the served model.
    for path in ["/api/tags", "/ollama/api/tags"] {
        let resp = get(&router, path).await;
        assert_eq!(resp.status, StatusCode::OK, "{path}");
        let models = resp.json()["models"].as_array().unwrap().clone();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["name"], MODEL_ID);
    }

    let ps = get(&router, "/api/ps").await;
    assert_eq!(ps.status, StatusCode::OK);
    let ps_models = ps.json()["models"].as_array().unwrap().clone();
    assert_eq!(ps_models.len(), 1);
    assert_eq!(ps_models[0]["name"], MODEL_ID);

    let show = post(&router, "/ollama/api/show", &json!({ "model": MODEL_ID })).await;
    assert_eq!(show.status, StatusCode::OK);
    let caps = show.json()["capabilities"].as_array().unwrap().clone();
    assert!(caps.iter().any(|c| c == "completion"));
    assert!(caps.iter().any(|c| c == "tools"));
}

#[tokio::test(flavor = "multi_thread")]
async fn ollama_chat_non_streaming_and_ndjson_streaming() {
    let (router, _dir) = tiny(256).router(&ServeConfig::default());

    // Non-streaming /api/chat.
    let resp = post(
        &router,
        "/api/chat",
        &json!({
            "model": MODEL_ID,
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": false,
            "options": { "num_predict": 4, "temperature": 0.0 }
        }),
    )
    .await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());
    let body = resp.json();
    assert_eq!(body["model"], MODEL_ID);
    assert_eq!(body["done"], true);
    assert_eq!(body["message"]["role"], "assistant");
    assert!(body["eval_count"].as_u64().unwrap() > 0);
    assert!(body["prompt_eval_count"].as_u64().unwrap() > 0);

    // Streaming NDJSON /ollama/api/chat.
    let stream_resp = post(
        &router,
        "/ollama/api/chat",
        &json!({
            "model": MODEL_ID,
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": true,
            "options": { "num_predict": 4, "temperature": 0.0 }
        }),
    )
    .await;
    assert_eq!(stream_resp.status, StatusCode::OK);
    let lines: Vec<Value> = stream_resp
        .text()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid ndjson line"))
        .collect();
    assert!(
        lines.len() >= 2,
        "expected content chunks + terminal done frame"
    );
    let stream_text: String = lines
        .iter()
        .map(|l| l["message"]["content"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(
        stream_text,
        body["message"]["content"].as_str().unwrap_or(""),
        "streamed NDJSON content did not match non-streaming /api/chat"
    );
    assert_eq!(lines.last().unwrap()["done"], true);
    assert!(lines.last().unwrap()["eval_count"].as_u64().unwrap() > 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn ollama_generate_raw_and_streaming() {
    let (router, _dir) = tiny(256).router(&ServeConfig::default());

    let resp = post(
        &router,
        "/api/generate",
        &json!({
            "model": MODEL_ID,
            "prompt": "hello world",
            "raw": true,
            "stream": false,
            "options": { "num_predict": 4, "temperature": 0.0 }
        }),
    )
    .await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());
    let body = resp.json();
    assert_eq!(body["done"], true);
    assert!(body["response"].is_string());
    assert!(body["eval_count"].as_u64().unwrap() > 0);

    let stream_resp = post(
        &router,
        "/ollama/api/generate",
        &json!({
            "model": MODEL_ID,
            "prompt": "hello world",
            "raw": true,
            "stream": true,
            "options": { "num_predict": 4, "temperature": 0.0 }
        }),
    )
    .await;
    assert_eq!(stream_resp.status, StatusCode::OK);
    let lines: Vec<Value> = stream_resp
        .text()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid ndjson line"))
        .collect();
    assert!(lines.len() >= 2);
    let stream_text: String = lines
        .iter()
        .map(|l| l["response"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(
        stream_text,
        body["response"].as_str().unwrap_or(""),
        "streamed NDJSON /api/generate did not match non-streaming response"
    );
    assert_eq!(lines.last().unwrap()["done"], true);

    // Unknown model returns 404.
    let missing = post(
        &router,
        "/api/chat",
        &json!({
            "model": "no-such-model",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": false
        }),
    )
    .await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND, "{}", missing.text());
}

#[tokio::test(flavor = "multi_thread")]
async fn ollama_embed_and_embeddings_routes() {
    let (router, _dir) = tiny(256).router(&ServeConfig::default());

    // Modern Ollama `/api/embed` with string and array inputs.
    let single = post(
        &router,
        "/api/embed",
        &json!({ "model": MODEL_ID, "input": "hello world" }),
    )
    .await;
    assert_eq!(single.status, StatusCode::OK, "{}", single.text());
    let single_body = single.json();
    assert_eq!(single_body["model"], MODEL_ID);
    assert_eq!(single_body["embeddings"].as_array().unwrap().len(), 1);
    assert!(!single_body["embeddings"][0].as_array().unwrap().is_empty());

    let batch = post(
        &router,
        "/ollama/api/embed",
        &json!({ "model": MODEL_ID, "input": ["first", "second"] }),
    )
    .await;
    assert_eq!(batch.status, StatusCode::OK, "{}", batch.text());
    assert_eq!(batch.json()["embeddings"].as_array().unwrap().len(), 2);

    // Legacy Ollama `/api/embeddings`.
    let legacy = post(
        &router,
        "/api/embeddings",
        &json!({ "model": MODEL_ID, "prompt": "legacy prompt" }),
    )
    .await;
    assert_eq!(legacy.status, StatusCode::OK, "{}", legacy.text());
    assert!(!legacy.json()["embedding"].as_array().unwrap().is_empty());
}
