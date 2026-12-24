//! `/v1/embeddings` against OpenAI's documented behavior and the model's own
//! sentence-transformers files: input forms, unit-length vectors, `dimensions`
//! (Matryoshka truncation, renormalized), `encoding_format: "base64"`, the
//! pooling the model was trained with, the tokenizer's special tokens, and
//! batching that does not change a vector.

use crate::support;

use axum::http::StatusCode;
use base64::Engine as _;
use pmetal_serve::ServeConfig;
use serde_json::{Value, json};
use support::*;

async fn embed(router: &axum::Router, extra: Value) -> Value {
    let mut body = json!({"model": MODEL_ID, "input": "hi there"});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let reply = post(router, "/v1/embeddings", &body).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    reply.json()
}

fn vector(reply: &Value, i: usize) -> Vec<f32> {
    reply["data"][i]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

#[tokio::test(flavor = "multi_thread")]
async fn vectors_are_unit_length_and_in_input_order() {
    let (router, _dir) = app(256);
    let reply = embed(&router, json!({"input": ["hi there", "the", "hi"]})).await;
    assert_eq!(reply["object"], "list");
    assert_eq!(reply["model"], MODEL_ID);
    let data = reply["data"].as_array().unwrap();
    assert_eq!(data.len(), 3);
    for (i, item) in data.iter().enumerate() {
        assert_eq!(item["object"], "embedding");
        assert_eq!(item["index"], i);
        let v = vector(&reply, i);
        assert_eq!(v.len(), 32);
        assert!((norm(&v) - 1.0).abs() < 1e-4, "norm {}", norm(&v));
    }
    assert_ne!(vector(&reply, 0), vector(&reply, 1));
    let tokens = tokenizer().encode("hi there").unwrap().len()
        + tokenizer().encode("the").unwrap().len()
        + tokenizer().encode("hi").unwrap().len();
    assert_eq!(reply["usage"]["prompt_tokens"], tokens);
    assert_eq!(reply["usage"]["total_tokens"], tokens);
    assert_no_unobserved_error();
}

#[tokio::test(flavor = "multi_thread")]
async fn token_ids_embed_as_the_text_does() {
    let (router, _dir) = app(256);
    let ids = tokenizer().encode("hi there").unwrap();
    let by_text = embed(&router, json!({"input": "hi there"})).await;
    let by_ids = embed(&router, json!({"input": ids})).await;
    let by_lists = embed(&router, json!({"input": [ids.clone(), ids.clone()]})).await;
    assert_eq!(vector(&by_text, 0), vector(&by_ids, 0));
    // A batched matmul can round differently from a single-vector kernel.
    for i in 0..2 {
        let batch = vector(&by_lists, i);
        let single = vector(&by_text, 0);
        assert_eq!(batch.len(), single.len());
        assert!(batch.iter().zip(single).all(|(a, b)| (a - b).abs() < 1e-6));
    }
    assert_eq!(by_ids["usage"]["prompt_tokens"], ids.len());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_batch_gives_each_input_the_vector_it_has_alone() {
    let (router, _dir) = app(512);
    let texts: Vec<String> = (1..=40)
        .rev()
        .map(|n| format!("hi there {}", "the ".repeat(n)))
        .collect();
    let batched = embed(&router, json!({"input": texts})).await;
    for i in [0usize, 7, 19, 39] {
        let alone = embed(&router, json!({"input": texts[i]})).await;
        let (a, b) = (vector(&alone, 0), vector(&batched, i));
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        assert!(worst < 1e-4, "input {i}: differs by {worst}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn dimensions_truncate_and_renormalize() {
    let (router, _dir) = app(256);
    let full = vector(&embed(&router, json!({})).await, 0);
    let short = vector(&embed(&router, json!({"dimensions": 8})).await, 0);
    assert_eq!(short.len(), 8);
    assert!((norm(&short) - 1.0).abs() < 1e-4);
    // The leading components, scaled to unit length.
    let lead = &full[..8];
    let scale = norm(lead);
    for (got, want) in short.iter().zip(lead) {
        assert!((got - want / scale).abs() < 1e-4);
    }
    for (extra, param) in [
        (json!({"dimensions": 0}), "dimensions"),
        (json!({"dimensions": 33}), "dimensions"),
        (json!({"encoding_format": "hex"}), "encoding_format"),
        (json!({"input": []}), "input"),
        (json!({"input": ""}), "input.0"),
        (json!({"input": ["hi", ""]}), "input.1"),
    ] {
        let mut body = json!({"model": MODEL_ID, "input": "hi"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let reply = post(&router, "/v1/embeddings", &body).await;
        assert_eq!(
            reply.status,
            StatusCode::BAD_REQUEST,
            "{extra}: {}",
            reply.text()
        );
        assert_eq!(reply.json()["error"]["param"], param, "{extra}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn base64_is_the_same_vector_as_little_endian_f32_bytes() {
    let (router, _dir) = app(256);
    let floats = vector(&embed(&router, json!({})).await, 0);
    let reply = embed(&router, json!({"encoding_format": "base64"})).await;
    let encoded = reply["data"][0]["embedding"].as_str().unwrap();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .unwrap();
    assert_eq!(bytes.len(), 32 * 4);
    let (words, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty());
    let decoded: Vec<f32> = words.iter().map(|b| f32::from_le_bytes(*b)).collect();
    assert_eq!(decoded, floats);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_models_sentence_transformers_files_choose_pooling() {
    // A last-token embedder: modules.json, its pooling module, no Normalize.
    let tiny = tiny_with(256, |dir| {
        std::fs::write(
            dir.join("modules.json"),
            json!([
                {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                {"idx": 1, "name": "1", "path": "1_Pooling",
                 "type": "sentence_transformers.models.Pooling"}
            ])
            .to_string(),
        )
        .unwrap();
        std::fs::create_dir(dir.join("1_Pooling")).unwrap();
        std::fs::write(
            dir.join("1_Pooling/config.json"),
            json!({"word_embedding_dimension": 32, "pooling_mode_cls_token": false,
                   "pooling_mode_mean_tokens": false, "pooling_mode_lasttoken": true})
            .to_string(),
        )
        .unwrap();
    });
    let (router, _dir) = tiny.router(&ServeConfig::default());

    let default = embed(&router, json!({})).await;
    let last = embed(&router, json!({"pooling": "last_token"})).await;
    let mean = embed(&router, json!({"pooling": "mean"})).await;
    assert_eq!(
        vector(&default, 0),
        vector(&last, 0),
        "the model's own pooling is the default"
    );
    assert_ne!(vector(&default, 0), vector(&mean, 0));
    // No Normalize module: the vector is the pooler's, as the model defines it.
    assert!((norm(&vector(&default, 0)) - 1.0).abs() > 1e-3);
}

#[tokio::test(flavor = "multi_thread")]
async fn text_is_tokenized_with_the_tokenizers_special_tokens() {
    // A tokenizer that puts a BOS in front of every encoding, as a model that
    // is trained on one does.
    let dir = tempfile::tempdir().unwrap();
    write_model_dir_for_tests(dir.path());
    let tokenizer =
        pmetal_data::tokenizer::testing::byte_level_bpe(MERGES, SPECIALS, Some("<|im_start|>"));
    let with_bos = tokenizer.encode_with_special_tokens("hi there").unwrap();
    let without = tokenizer.encode("hi there").unwrap();
    assert_eq!(with_bos.len(), without.len() + 1);
    let engine = pmetal_serve::InferenceEngine::new_with_backend(
        tiny_llama,
        tokenizer,
        MODEL_ID.into(),
        dir.path(),
        256,
        false,
        1024,
    )
    .unwrap();
    let router = pmetal_serve::server::build_router_with(engine, &ServeConfig::default());
    let reply = embed(&router, json!({})).await;
    assert_eq!(reply["usage"]["prompt_tokens"], with_bos.len());
}

#[tokio::test(flavor = "multi_thread")]
async fn an_input_longer_than_the_context_is_a_400() {
    let (router, _dir) = app(32);
    let long = "the ".repeat(100);
    let reply = post(
        &router,
        "/v1/embeddings",
        &json!({"model": MODEL_ID, "input": ["hi", long]}),
    )
    .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
    assert_eq!(reply.json()["error"]["param"], "input.1");
    assert_eq!(reply.json()["error"]["code"], "context_length_exceeded");
    let clipped = embed(&router, json!({"input":long, "truncate":true})).await;
    assert_eq!(clipped["usage"]["prompt_tokens"], 32);
}

#[tokio::test(flavor = "multi_thread")]
async fn checkpoint_prompts_match_manual_prefixes_and_require_text() {
    let tiny = tiny_with(256, |dir| {
        std::fs::write(
            dir.join("config_sentence_transformers.json"),
            r#"{"prompts":{"query":"Search: "}}"#,
        )
        .unwrap();
    });
    let (router, _dir) = tiny.router(&ServeConfig::default());
    let expected = embed(&router, json!({"input":"Search: hi there"})).await;
    let actual = embed(&router, json!({"prompt_name":"query"})).await;
    assert_eq!(vector(&actual, 0), vector(&expected, 0));
    for body in [
        json!({"model": MODEL_ID, "input":"hi", "prompt_name":"missing"}),
        json!({"model": MODEL_ID, "input":[1,2], "prompt_name":"query"}),
        json!({"model": MODEL_ID, "input":[u32::MAX]}),
    ] {
        let reply = post(&router, "/v1/embeddings", &body).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn default_prompt_conditions_the_model_but_is_excluded_from_both_pooling_branches() {
    let tiny = tiny_with(256, |dir| {
        std::fs::write(
            dir.join("modules.json"),
            r#"[{"path":"","type":"Transformer"},{"path":"1_Pooling","type":"Pooling"}]"#,
        )
        .unwrap();
        std::fs::create_dir(dir.join("1_Pooling")).unwrap();
        std::fs::write(
            dir.join("1_Pooling/config.json"),
            r#"{"pooling_mode":["cls","lasttoken"],"include_prompt":false}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("config_sentence_transformers.json"),
            r#"{"prompts":{"query":"q:","document":""},"default_prompt_name":"query"}"#,
        )
        .unwrap();
    });
    let tiny = tokio::task::spawn_blocking(move || {
        tiny.engine.warm_up().unwrap();
        tiny
    })
    .await
    .unwrap();
    let (router, _dir) = tiny.router(&ServeConfig::default());
    let reply = embed(&router, json!({"input":["longer text","x"]})).await;
    let row = vector(&reply, 1);
    assert_eq!(row.len(), 64);
    assert_eq!(row[..32], row[32..]);
    let explicit = embed(
        &router,
        json!({"input":["longer text","x"], "prompt_name":"query"}),
    )
    .await;
    assert_eq!(row, vector(&explicit, 1));
    let doc = embed(&router, json!({"input":"x","prompt_name":"document"})).await;
    assert_ne!(row, vector(&doc, 0));
    let bad = post(
        &router,
        "/v1/embeddings",
        &json!({"model":MODEL_ID,"input":"x","pooling":"mean"}),
    )
    .await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
}

/// The original tokenizer saves fixed 128-token padding and truncation.
/// Reference columns from onnx/model.onnx with masked mean and L2 normalization.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires PMETAL_MINILM_DIR with sentence-transformers/all-MiniLM-L6-v2"]
async fn released_minilm_respects_real_lengths_and_matches_onnx() {
    let router = released_encoder_router("PMETAL_MINILM_DIR", MODEL_ID).await;
    let short = "Paris is the capital of France.";
    let long = "science ".repeat(300);
    let result = embed(&router, json!({"input":[short,long], "truncate":true})).await;
    assert_eq!(result["usage"]["prompt_tokens"], 265);
    let expected = [
        [
            0.10070471,
            0.03715287,
            0.02822548,
            -0.04166765,
            0.06719169,
            -0.04773555,
        ],
        [
            0.0071805,
            -0.02036762,
            0.01877452,
            0.01269512,
            0.04223739,
            -0.00438426,
        ],
    ];
    for (index, reference) in expected.iter().enumerate() {
        let values = vector(&result, index);
        assert_eq!(values.len(), 384);
        for (actual, expected) in values.iter().zip(reference) {
            assert!(
                (actual - expected).abs() < 1e-5,
                "row {index}: {actual} vs {expected}"
            );
        }
    }
    let single = embed(&router, json!({"input":short})).await;
    assert_eq!(single["usage"]["prompt_tokens"], 9);
    for (a, b) in vector(&single, 0).iter().zip(vector(&result, 0)) {
        assert!((a - b).abs() < 1e-5);
    }
    let rejected = post(
        &router,
        "/v1/embeddings",
        &json!({"model":MODEL_ID,"input":long}),
    )
    .await;
    assert_eq!(rejected.status, StatusCode::BAD_REQUEST);
}
