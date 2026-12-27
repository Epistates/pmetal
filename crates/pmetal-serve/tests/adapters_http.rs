//! End-to-end HTTP tests for multi-LoRA adapter registration, validation,
//! data-plane weight fusion, bit-exact base restoration, and removal.

use crate::support;

use axum::http::StatusCode;
use pmetal_runtime::InlineArray;
use pmetal_serve::ServeConfig;
use serde_json::json;
use support::*;

/// Write a real non-zero LoRA `.safetensors` adapter matching `tiny_llama`'s
/// `model.layers.0.self_attn.q_proj` (`[32, 32]`) and `model.layers.1.mlp.down_proj` (`[32, 64]`).
fn write_real_lora_adapter(dir: &std::path::Path, scale_value: f32) {
    std::fs::write(
        dir.join("adapter_config.json"),
        r#"{"r": 4, "lora_alpha": 16}"#,
    )
    .unwrap();

    // q_proj: base is [32, 32], A is [4, 32], B is [32, 4]
    let q_a_data: Vec<f32> = (0..4 * 32).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
    let q_b_data: Vec<f32> = (0..32 * 4)
        .map(|i| (((i * 3) % 5) as f32 - 2.0) * scale_value)
        .collect();
    let q_a = InlineArray::from_f32_slice(&q_a_data, &[4, 32]);
    let q_b = InlineArray::from_f32_slice(&q_b_data, &[32, 4]);

    // down_proj: base is [32, 64], A is [4, 64], B is [32, 4]
    let d_a_data: Vec<f32> = (0..4 * 64).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();
    let d_b_data: Vec<f32> = (0..32 * 4)
        .map(|i| (((i + 1) % 7) as f32 - 3.0) * scale_value)
        .collect();
    let d_a = InlineArray::from_f32_slice(&d_a_data, &[4, 64]);
    let d_b = InlineArray::from_f32_slice(&d_b_data, &[32, 4]);

    let weights_path = dir.join("adapter_model.safetensors");
    InlineArray::save_safetensors(
        weights_path.to_str().unwrap(),
        &[
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                &q_a,
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                &q_b,
            ),
            ("model.layers.1.mlp.down_proj.lora_a", &d_a),
            ("model.layers.1.mlp.down_proj.lora_b", &d_b),
        ],
    )
    .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn register_execute_restore_and_delete_real_lora_adapter_over_http() {
    exercise_adapter_lifecycle(false).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn batched_adapter_group_restores_the_base_model() {
    exercise_adapter_lifecycle(true).await;
}

async fn exercise_adapter_lifecycle(batched: bool) {
    let tiny = tiny(256);
    if batched {
        tiny.engine
            .enable_continuous_batching_auto(
                pmetal_serve::continuous_batch::BatcherConfig::default(),
            )
            .unwrap();
    }
    let adapter_dir = tempfile::tempdir().unwrap();
    let empty_dir = tempfile::tempdir().unwrap();
    let mut config = ServeConfig::default();
    config
        .adapter_roots
        .extend([adapter_dir.path().to_owned(), empty_dir.path().to_owned()]);
    let (router, _model_dir) = tiny.router(&config);

    // 1. A directory without .safetensors weights must be rejected (no fake adapters).
    std::fs::write(
        empty_dir.path().join("adapter_config.json"),
        r#"{"r": 4, "lora_alpha": 8}"#,
    )
    .unwrap();
    let rejected = post(
        &router,
        "/v1/adapters",
        &json!({ "name": "fake-lora", "path": empty_dir.path() }),
    )
    .await;
    assert_eq!(
        rejected.status,
        StatusCode::BAD_REQUEST,
        "{}",
        rejected.text()
    );

    // 2. Capture baseline base-model embedding & chat completion.
    let base_embed = post(
        &router,
        "/v1/embeddings",
        &json!({ "model": MODEL_ID, "input": "hello world" }),
    )
    .await;
    assert_eq!(base_embed.status, StatusCode::OK, "{}", base_embed.text());
    let base_vec: Vec<f64> = base_embed.json()["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();

    let base_chat = post(
        &router,
        "/v1/chat/completions",
        &json!({
            "model": MODEL_ID,
            "messages": [{ "role": "user", "content": "hi" }],
            "max_tokens": 4,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(base_chat.status, StatusCode::OK, "{}", base_chat.text());
    let base_chat_text = base_chat.json()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    // 3. Register a real LoRA adapter with non-zero weights.
    write_real_lora_adapter(adapter_dir.path(), 1.5);

    let created = post(
        &router,
        "/v1/adapters",
        &json!({ "name": "code-lora", "path": adapter_dir.path() }),
    )
    .await;
    assert_eq!(created.status, StatusCode::CREATED, "{}", created.text());
    let created_json = created.json();
    assert_eq!(created_json["name"], "code-lora");
    assert_eq!(created_json["rank"], 4);
    assert_eq!(created_json["matched_tensors"], 2);
    assert_eq!(created_json["base_model"], MODEL_ID);

    // Duplicate adapter name registration must be rejected.
    let dup = post(
        &router,
        "/v1/adapters",
        &json!({ "name": "code-lora", "path": adapter_dir.path() }),
    )
    .await;
    assert_eq!(dup.status, StatusCode::BAD_REQUEST, "{}", dup.text());
    assert!(dup.text().contains("already registered"), "{}", dup.text());

    // Appears in /v1/models and /v1/models/code-lora.
    let models = get(&router, "/v1/models").await.json();
    let ids: Vec<&str> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert!(ids.contains(&MODEL_ID), "{ids:?}");
    assert!(ids.contains(&"code-lora"), "{ids:?}");

    let single = get(&router, "/v1/models/code-lora").await;
    assert_eq!(single.status, StatusCode::OK);
    assert_eq!(single.json()["id"], "code-lora");

    // 4. Execute /v1/embeddings on the adapter — weights MUST actually change output!
    let adapter_embed = post(
        &router,
        "/v1/embeddings",
        &json!({ "model": "code-lora", "input": "hello world" }),
    )
    .await;
    assert_eq!(
        adapter_embed.status,
        StatusCode::OK,
        "{}",
        adapter_embed.text()
    );
    let adapter_embed_json = adapter_embed.json();
    assert_eq!(adapter_embed_json["model"], "code-lora");
    let adapter_vec: Vec<f64> = adapter_embed_json["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let max_diff = base_vec
        .iter()
        .zip(&adapter_vec)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff > 1e-3,
        "LoRA adapter must actually alter model activations, got max_diff={max_diff}"
    );

    // 5. Execute OpenAI /v1/chat/completions and Ollama /api/chat against the adapter.
    let chat_resp = post(
        &router,
        "/v1/chat/completions",
        &json!({
            "model": "code-lora",
            "messages": [{ "role": "user", "content": "hi" }],
            "max_tokens": 4,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(chat_resp.status, StatusCode::OK, "{}", chat_resp.text());
    let chat_json = chat_resp.json();
    assert_eq!(chat_json["model"], "code-lora");
    let adapted_chat_text = chat_json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap();
    assert_ne!(
        adapted_chat_text, base_chat_text,
        "LoRA adapter should change chat output as well as embeddings"
    );

    let ollama_resp = post(
        &router,
        "/api/chat",
        &json!({
            "model": "code-lora",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": false,
            "options": { "num_predict": 4, "temperature": 0.0 }
        }),
    )
    .await;
    assert_eq!(ollama_resp.status, StatusCode::OK, "{}", ollama_resp.text());
    let ollama_json = ollama_resp.json();
    assert_eq!(ollama_json["model"], "code-lora");
    assert!(
        !ollama_json["message"]["content"]
            .as_str()
            .unwrap()
            .is_empty()
    );

    // Reported in /v1/metrics with active_adapter == "code-lora".
    let metrics = get(&router, "/v1/metrics").await.json();
    assert_eq!(metrics["registered_adapters"], 1);
    assert_eq!(metrics["active_adapter"], "code-lora");
    assert!(metrics["memory"]["active_bytes"].is_u64());

    // 6. Switch back to the base model — embeddings must be bit-exact to step 2!
    let restored_embed = post(
        &router,
        "/v1/embeddings",
        &json!({ "model": MODEL_ID, "input": "hello world" }),
    )
    .await;
    assert_eq!(restored_embed.status, StatusCode::OK);
    let restored_vec: Vec<f64> = restored_embed.json()["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let restore_diff = base_vec
        .iter()
        .zip(&restored_vec)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        restore_diff < 1e-6,
        "base model weights must restore without drift, got restore_diff={restore_diff}"
    );

    // 7. Delete removes it cleanly from /v1/adapters and /v1/models.
    let req = axum::http::Request::builder()
        .method("DELETE")
        .uri("/v1/adapters/code-lora")
        .body(axum::body::Body::empty())
        .unwrap();
    let resp = tower::ServiceExt::oneshot(router.clone(), req)
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let after = get(&router, "/v1/models/code-lora").await;
    assert_eq!(after.status, StatusCode::NOT_FOUND);

    // Deleting a non-existent adapter returns 404.
    let missing_del = axum::http::Request::builder()
        .method("DELETE")
        .uri("/v1/adapters/missing-lora")
        .body(axum::body::Body::empty())
        .unwrap();
    let missing_resp = tower::ServiceExt::oneshot(router, missing_del)
        .await
        .unwrap();
    assert_eq!(missing_resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test(flavor = "multi_thread")]
async fn embedding_adapter_selects_and_releases_its_own_dense_head() {
    fn write_head(dir: &std::path::Path, bias: [f32; 2]) {
        std::fs::write(dir.join("modules.json"),
            r#"[{"path":"","type":"Transformer"},{"path":"1_Pooling","type":"Pooling"},{"path":"2_Dense","type":"Dense"}]"#).unwrap();
        std::fs::create_dir(dir.join("1_Pooling")).unwrap();
        std::fs::write(
            dir.join("1_Pooling/config.json"),
            r#"{"pooling_mode":"mean","word_embedding_dimension":32}"#,
        )
        .unwrap();
        let dense = dir.join("2_Dense");
        std::fs::create_dir(&dense).unwrap();
        std::fs::write(dense.join("config.json"), r#"{"in_features":32,"out_features":2,"bias":true,"activation_function":"torch.nn.modules.linear.Identity"}"#).unwrap();
        let w = InlineArray::from_f32_slice(&[0.; 64], &[2, 32]);
        let b = InlineArray::from_f32_slice(&bias, &[2]);
        InlineArray::save_safetensors(
            dense.join("model.safetensors").to_str().unwrap(),
            &[("linear.weight", &w), ("linear.bias", &b)],
        )
        .unwrap();
    }
    let adapter = tempfile::tempdir().unwrap();
    let mut config = ServeConfig::default();
    config.adapter_roots.push(adapter.path().to_owned());
    let (router, _dir) = tiny_with(256, |dir| write_head(dir, [1., 0.])).router(&config);
    write_real_lora_adapter(adapter.path(), 0.1);
    write_head(adapter.path(), [0., 1.]);
    let created = post(
        &router,
        "/v1/adapters",
        &json!({"name":"projected","path":adapter.path()}),
    )
    .await;
    assert_eq!(created.status, StatusCode::CREATED, "{}", created.text());
    for (model, expected) in [
        (MODEL_ID, [1., 0.]),
        ("projected", [0., 1.]),
        (MODEL_ID, [1., 0.]),
    ] {
        let reply = post(
            &router,
            "/v1/embeddings",
            &json!({"model":model,"input":"hello"}),
        )
        .await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
        assert_eq!(reply.json()["data"][0]["embedding"], json!(expected));
    }
}
