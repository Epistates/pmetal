//! Integration and contract tests for `POST /v1/rerank` and `POST /rerank`.

mod support;

use axum::http::StatusCode;
use pmetal_serve::models::ServedModels;
use pmetal_serve::rerank::{
    MAX_RERANK_DOCUMENTS, MAX_RERANK_TOTAL_CHARS, RerankDocument, RerankRequest, RerankResult,
    cosine_relevance, format_rerank_prompt, sigmoid_yes_no, sort_and_truncate_results,
    validate_rerank_request,
};
use pmetal_serve::server::{ServeConfig, build_router_for};
use serde_json::{Value, json};
use support::*;

fn empty_router(config: &ServeConfig) -> axum::Router {
    build_router_for(ServedModels::default(), config)
}

#[test]
fn rerank_document_accepts_strings_and_objects() {
    let docs: Vec<RerankDocument> = serde_json::from_value(json!([
        "plain passage",
        { "text": "structured passage" }
    ]))
    .unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].as_text(), "plain passage");
    assert_eq!(docs[1].as_text(), "structured passage");
    assert_eq!(docs[0].clone().into_text(), "plain passage");
    assert_eq!(docs[1].clone().into_text(), "structured passage");

    let serialized = serde_json::to_value(&docs).unwrap();
    assert_eq!(serialized[0], "plain passage");
    assert_eq!(serialized[1]["text"], "structured passage");
}

#[test]
fn sigmoid_yes_no_is_stable_and_bounded() {
    assert!((sigmoid_yes_no(0.0, 0.0) - 0.5).abs() < 1e-12);
    assert!((sigmoid_yes_no(2.0, 0.0) - (1.0 / (1.0 + (-2.0_f64).exp()))).abs() < 1e-12);
    assert!(sigmoid_yes_no(2.0, 0.0) > sigmoid_yes_no(0.0, 0.0));
    assert!(sigmoid_yes_no(0.0, 2.0) < sigmoid_yes_no(0.0, 0.0));

    // Extreme magnitudes avoid overflow / underflow.
    assert_eq!(sigmoid_yes_no(1000.0, 0.0), 1.0);
    assert_eq!(sigmoid_yes_no(0.0, 1000.0), 0.0);
    assert_eq!(sigmoid_yes_no(-1000.0, 1000.0), 0.0);

    // Non-finite guards never emit NaN.
    for (yes, no, expected) in [
        (f64::NAN, 1.0, 0.0),
        (1.0, f64::NAN, 0.0),
        (f64::NAN, f64::NAN, 0.0),
        (f64::INFINITY, f64::INFINITY, 0.5),
        (f64::NEG_INFINITY, f64::NEG_INFINITY, 0.5),
        (f64::INFINITY, f64::NEG_INFINITY, 1.0),
        (f64::NEG_INFINITY, f64::INFINITY, 0.0),
        (f64::INFINITY, 0.0, 1.0),
        (0.0, f64::INFINITY, 0.0),
        (f64::NEG_INFINITY, 0.0, 0.0),
        (0.0, f64::NEG_INFINITY, 1.0),
    ] {
        let got = sigmoid_yes_no(yes, no);
        assert!(got.is_finite(), "non-finite output for ({yes}, {no})");
        assert!((0.0..=1.0).contains(&got), "out of bounds: {got}");
        assert_eq!(got, expected, "unexpected result for ({yes}, {no})");
    }
}

#[test]
fn cosine_relevance_is_normalized_and_guards_edge_cases() {
    assert!((cosine_relevance(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]) - 1.0).abs() < 1e-12);
    assert!((cosine_relevance(&[1.0, 0.0], &[0.0, 1.0]) - 0.5).abs() < 1e-12);
    assert!((cosine_relevance(&[1.0, -2.0], &[-1.0, 2.0]) - 0.0).abs() < 1e-12);

    // Zero vectors, empties, length mismatch, and non-finite entries.
    assert_eq!(cosine_relevance(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    assert_eq!(cosine_relevance(&[1.0, 0.0], &[0.0, 0.0]), 0.0);
    assert_eq!(cosine_relevance(&[], &[]), 0.0);
    assert_eq!(cosine_relevance(&[1.0, 0.0], &[1.0]), 0.0);
    assert_eq!(cosine_relevance(&[f32::NAN, 1.0], &[1.0, 1.0]), 0.0);
    assert_eq!(cosine_relevance(&[1.0, 1.0], &[f32::INFINITY, 1.0]), 0.0);
    assert_eq!(cosine_relevance(&[f32::NEG_INFINITY], &[1.0]), 0.0);
}

#[test]
fn format_rerank_prompt_supports_qwen3_and_standard_templates() {
    let qwen = format_rerank_prompt("What is Rust?", "A systems language.", true);
    assert!(qwen.contains("<|im_start|>system"));
    assert!(qwen.contains("<Instruct>:"));
    assert!(qwen.contains("<Query>: What is Rust?"));
    assert!(qwen.contains("<Document>: A systems language.<|im_end|>"));
    assert!(qwen.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

    let std_prompt = format_rerank_prompt("What is Rust?", "A systems language.", false);
    assert!(std_prompt.contains("Query: What is Rust?"));
    assert!(std_prompt.contains("Document: A systems language."));
    assert!(!std_prompt.contains("<|im_start|>"));
    // Static instruction + query precede the document for KV prefix-cache reuse.
    assert!(std_prompt.find("Query:").unwrap() < std_prompt.find("Document:").unwrap());
}

#[test]
fn sort_and_truncate_handles_ties_nan_top_n_and_document_omission() {
    let make = |index: usize, score: f64| RerankResult {
        index,
        relevance_score: score,
        document: Some(RerankDocument::Text(format!("doc-{index}"))),
    };

    let raw = vec![
        make(0, 0.5),
        make(1, f64::NAN),
        make(2, 0.9),
        make(3, 0.5),
        make(4, -0.2),
    ];

    let full = sort_and_truncate_results(raw.clone(), None, true);
    let order: Vec<usize> = full.iter().map(|r| r.index).collect();
    assert_eq!(order, vec![2, 0, 3, 4, 1]);
    assert_eq!(full[4].relevance_score, 0.0);
    assert!(full.iter().all(|r| r.document.is_some()));

    let truncated = sort_and_truncate_results(raw.clone(), Some(2), false);
    assert_eq!(truncated.len(), 2);
    assert_eq!(truncated[0].index, 2);
    assert_eq!(truncated[1].index, 0);
    assert!(truncated.iter().all(|r| r.document.is_none()));

    // top_n larger than len clamps cleanly.
    let clamped = sort_and_truncate_results(raw, Some(99), true);
    assert_eq!(clamped.len(), 5);
}

#[test]
fn validate_rerank_request_enforces_exact_bounds() {
    let ok_max_docs = RerankRequest {
        model: None,
        query: "q".into(),
        documents: (0..MAX_RERANK_DOCUMENTS)
            .map(|i| RerankDocument::Text(format!("{i}")))
            .collect(),
        top_n: None,
        return_documents: None,
        max_tokens_per_doc: None,
    };
    assert!(validate_rerank_request(&ok_max_docs).is_ok());

    let ok_exact_chars = RerankRequest {
        model: None,
        query: "q".into(),
        documents: vec![RerankDocument::Text("a".repeat(MAX_RERANK_TOTAL_CHARS - 1))],
        top_n: Some(1),
        return_documents: Some(true),
        max_tokens_per_doc: Some(64),
    };
    assert!(validate_rerank_request(&ok_exact_chars).is_ok());

    let too_many_chars = RerankRequest {
        documents: vec![RerankDocument::Text("a".repeat(MAX_RERANK_TOTAL_CHARS))],
        ..ok_exact_chars
    };
    assert!(validate_rerank_request(&too_many_chars).is_err());
}

#[tokio::test]
async fn validation_errors_return_400_and_missing_model_returns_503() {
    let router = empty_router(&ServeConfig::default());

    let too_many_docs: Vec<String> = (0..=MAX_RERANK_DOCUMENTS)
        .map(|i| format!("d{i}"))
        .collect();
    let oversized_doc = "x".repeat(MAX_RERANK_TOTAL_CHARS + 1);

    for (label, body) in [
        ("empty query", json!({"query": "", "documents": ["doc"]})),
        (
            "whitespace query",
            json!({"query": "   \n\t ", "documents": ["doc"]}),
        ),
        ("zero docs", json!({"query": "hello", "documents": []})),
        (
            "257 docs",
            json!({"query": "hello", "documents": too_many_docs}),
        ),
        (
            "oversized total chars",
            json!({"query": "hello", "documents": [oversized_doc]}),
        ),
        (
            "top_n zero",
            json!({"query": "hello", "documents": ["doc"], "top_n": 0}),
        ),
        (
            "max_tokens_per_doc zero",
            json!({"query": "hello", "documents": ["doc"], "max_tokens_per_doc": 0}),
        ),
    ] {
        for path in ["/v1/rerank", "/rerank"] {
            let reply = post(&router, path, &body).await;
            assert_eq!(
                reply.status,
                StatusCode::BAD_REQUEST,
                "{path} {label}: {}",
                reply.text()
            );
        }
    }

    // Valid request with no model loaded returns 503 Service Unavailable.
    let valid = json!({
        "query": "rust memory safety",
        "documents": ["borrow checker", {"text": "ownership model"}]
    });
    for path in ["/v1/rerank", "/rerank"] {
        let reply = post(&router, path, &valid).await;
        assert_eq!(
            reply.status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{path}: {}",
            reply.text()
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn auth_scope_enforces_inference_on_v1_rerank_and_rerank() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = tempfile::tempdir().unwrap();
    let keys_file = dir.path().join("keys.txt");
    std::fs::write(&keys_file, "sk-read:read\nsk-infer:inference\n").unwrap();
    std::fs::set_permissions(&keys_file, std::fs::Permissions::from_mode(0o600)).unwrap();

    let cfg = ServeConfig::builder().api_keys_file(keys_file).build();
    let router = empty_router(&cfg);
    let body = json!({"query": "rust", "documents": ["ownership"]});

    for path in ["/v1/rerank", "/rerank"] {
        // Missing key -> 401 Unauthorized.
        let unauth = post(&router, path, &body).await;
        assert_eq!(
            unauth.status,
            StatusCode::UNAUTHORIZED,
            "{path}: {}",
            unauth.text()
        );

        // Read-only key -> 403 Forbidden (lacks `inference` scope).
        let read_only =
            post_with_headers(&router, path, &body, &[("authorization", "Bearer sk-read")]).await;
        assert_eq!(
            read_only.status,
            StatusCode::FORBIDDEN,
            "{path}: {}",
            read_only.text()
        );

        // Inference-scoped key passes auth and reaches handler (503 since no model loaded).
        let allowed = post_with_headers(
            &router,
            path,
            &body,
            &[("authorization", "Bearer sk-infer")],
        )
        .await;
        assert_eq!(
            allowed.status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{path}: {}",
            allowed.text()
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn end_to_end_rerank_with_tiny_llm_on_both_routes() {
    let (router, _dir) = app(256);

    let body = json!({
        "query": "hi",
        "documents": ["the", {"text": "hi there"}, "hi"],
        "top_n": 2,
        "return_documents": false,
        "max_tokens_per_doc": 16
    });
    for path in ["/v1/rerank", "/rerank"] {
        let reply = post(&router, path, &body).await;
        assert_eq!(reply.status, StatusCode::OK, "{path}: {}", reply.text());
        let payload: Value = reply.json();
        assert!(
            payload["id"]
                .as_str()
                .is_some_and(|id| id.starts_with("rerank-"))
        );
        assert_eq!(payload["model"], MODEL_ID);
        let results = payload["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        for item in results {
            let score = item["relevance_score"].as_f64().unwrap();
            assert!(score.is_finite() && (0.0..=1.0).contains(&score));
            assert!(item.get("document").is_none());
        }
        assert!(
            results[0]["relevance_score"].as_f64().unwrap()
                >= results[1]["relevance_score"].as_f64().unwrap()
        );
        assert!(payload["usage"]["total_tokens"].as_u64().unwrap() > 0);
    }

    // return_documents defaults to true and preserves string vs object variant.
    let with_docs = post(
        &router,
        "/v1/rerank",
        &json!({
            "model": MODEL_ID,
            "query": "hi",
            "documents": ["the", {"text": "hi"}]
        }),
    )
    .await;
    assert_eq!(with_docs.status, StatusCode::OK, "{}", with_docs.text());
    let payload: Value = with_docs.json();
    let results = payload["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    for item in results {
        match item["index"].as_u64().unwrap() {
            0 => assert_eq!(item["document"], "the"),
            1 => assert_eq!(item["document"]["text"], "hi"),
            other => panic!("unexpected index {other}"),
        }
    }

    assert_no_unobserved_error();
}
