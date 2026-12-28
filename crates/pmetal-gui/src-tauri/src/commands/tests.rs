// Unit tests for GUI commands.

use super::*;

#[test]
fn a_refused_start_names_the_fields_and_keeps_them_for_the_form() {
    let failure = StartFailure::from(StartError::Invalid(vec![
        FieldIssue::new("learning_rate", "must be at most 1"),
        FieldIssue::new("", "the job could not be built"),
    ]));
    assert_eq!(
        failure.message,
        "learning rate: must be at most 1; the job could not be built"
    );
    assert_eq!(failure.issues.len(), 2);
    let json = serde_json::to_value(&failure).unwrap();
    assert_eq!(json["issues"][0]["field"], "learning_rate");
}

#[test]
fn a_refused_start_without_fields_is_just_a_message() {
    let failure = StartFailure::from(StartError::Message(AppError::new(
        "3 jobs are already running.",
    )));
    assert_eq!(failure.message, "3 jobs are already running.");
    assert!(failure.issues.is_empty());
}

#[test]
fn a_failed_download_says_what_to_try() {
    assert!(download_error("a/b", "HTTP 401").contains("Settings"));
    assert!(download_error("a/b", "repository not found (404)").contains("spelling"));
    let plain = download_error("a/b", "disk full");
    assert!(plain.starts_with("Could not download a/b: disk full."));
}

#[test]
fn a_model_recommends_what_its_own_files_say() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("generation_config.json"),
        r#"{"temperature":0.6,"top_k":20,"top_p":0.95,"repetition_penalty":1.05}"#,
    )
    .unwrap();
    std::fs::write(
            dir.path().join("config.json"),
            r#"{"max_position_embeddings":8192,"hidden_size":64,"num_hidden_layers":2,"vocab_size":100}"#,
        )
        .unwrap();
    let d = model_defaults(dir.path(), "acme/tiny", None, None);
    assert_eq!(d.temperature, Some(0.6));
    assert_eq!((d.top_k, d.top_p), (Some(20), Some(0.95)));
    assert_eq!(d.repetition_penalty, Some(1.05));
    assert_eq!(d.max_position_embeddings, Some(8192));
    assert_eq!(
        (d.hidden_size, d.num_hidden_layers, d.vocab_size),
        (Some(64), Some(2), Some(100))
    );
    assert!(d.max_new_tokens.is_some_and(|n| n > 0));
}

#[test]
fn a_model_with_no_files_recommends_nothing_of_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let d = model_defaults(dir.path(), "acme/tiny", None, None);
    assert_eq!((d.temperature, d.top_k, d.hidden_size), (None, None, None));
}

#[test]
fn a_quantized_family_model_reports_auto_tuned_defaults() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"qwen3","quantization":{"bits":4},"hidden_size":1024}"#,
    )
    .unwrap();
    let d = model_defaults(dir.path(), "Qwen/Qwen3-8B-4bit", None, Some(true));
    assert!(d.auto_tuned);
    assert_eq!(d.family.as_deref(), Some("Qwen3"));
    assert_eq!(d.quant_bits, Some(4));
    assert_eq!(d.temperature, Some(0.6));
    assert_eq!(d.min_p, Some(0.05));
}

#[test]
fn image_preview_encodes_png_and_enforces_allowed_roots() {
    let allowed = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let roots = vec![allowed.path().to_path_buf()];

    assert!(load_image_preview(allowed.path().to_str().unwrap(), &roots).is_err());

    let png = allowed.path().join("sample.png");
    std::fs::write(&png, b"\x89PNG\r\n\x1a\n").unwrap();
    let preview = load_image_preview(png.to_str().unwrap(), &roots).unwrap();
    assert_eq!(preview.filename, "sample.png");
    assert_eq!(preview.size_bytes, 8);
    assert!(preview.data_url.starts_with("data:image/png;base64,"));

    let outside_png = outside.path().join("secret.png");
    std::fs::write(&outside_png, b"\x89PNG\r\n\x1a\n").unwrap();
    let err = load_image_preview(outside_png.to_str().unwrap(), &roots)
        .expect_err("preview outside allowlisted roots must fail closed");
    assert!(
        err.message().contains("outputs or model caches"),
        "unexpected error: {err}"
    );

    assert_eq!(encode_base64(b"Man"), "TWFu");
    assert_eq!(encode_base64(b"Ma"), "TWE=");
    assert_eq!(encode_base64(b"M"), "TQ==");
}

#[tokio::test]
async fn probe_local_serve_restricts_to_managed_active_serve_ports() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("pmetal");
    std::fs::write(&script, "#!/bin/sh\nsleep 30\n").unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

    let hub = crate::jobs::JobHub::new(Ok(script), dir.path().join("out"));
    assert!(ensure_managed_serve_port(&hub, 9611).is_err());

    let mut values = BTreeMap::new();
    values.insert("model".to_string(), "org/m".to_string());
    values.insert("port".to_string(), "9611".to_string());
    hub.start("serve", &values, None).unwrap();

    assert!(ensure_managed_serve_port(&hub, 9611).is_ok());
    assert!(ensure_managed_serve_port(&hub, 9612).is_err());

    hub.shutdown().await;
    assert!(ensure_managed_serve_port(&hub, 9611).is_err());
}

#[test]
fn tool_approvals_fail_closed_and_are_single_use_and_arg_bound() {
    use std::time::Duration;
    let approvals = crate::state::ToolApprovals::default();
    let args = serde_json::json!({"b": 2, "a": 1});
    let reordered = serde_json::json!({"a": 1, "b": 2});
    let tampered = serde_json::json!({"a": 1, "b": 99});

    // Missing or unknown token fails closed.
    assert!(approvals.consume(None, "python", &args).is_err());
    assert!(approvals.consume(Some("  "), "python", &args).is_err());
    assert!(approvals.consume(Some("forged"), "python", &args).is_err());

    // Wrong tool or tampered args consume/reject safely.
    let tok1 = approvals.issue("python", &args);
    assert!(approvals.consume(Some(&tok1), "bash", &args).is_err());
    let tok2 = approvals.issue("python", &args);
    assert!(approvals.consume(Some(&tok2), "python", &tampered).is_err());

    // Expired token fails closed.
    let tok_exp = approvals.issue_with_ttl("python", &args, Duration::from_nanos(1));
    std::thread::sleep(Duration::from_millis(2));
    assert!(approvals.consume(Some(&tok_exp), "python", &args).is_err());

    // Valid token succeeds once (independent of JSON key order) and replay fails.
    let tok_ok = approvals.issue("python", &args);
    assert!(
        approvals
            .consume(Some(&tok_ok), "python", &reordered)
            .is_ok()
    );
    assert!(
        approvals
            .consume(Some(&tok_ok), "python", &reordered)
            .is_err()
    );
}

async fn spawn_raw_http_server(raw_response: Vec<u8>) -> (u16, tokio::task::JoinHandle<String>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
        .await
        .unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut req_buf = vec![0u8; 4096];
        let n = socket.read(&mut req_buf).await.unwrap();
        let req_text = String::from_utf8_lossy(&req_buf[..n]).into_owned();
        let _ = socket.write_all(&raw_response).await;
        let _ = socket.shutdown().await;
        req_text
    });
    (port, handle)
}

#[tokio::test]
async fn probe_local_serve_decodes_chunked_encoding() {
    let raw = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n6\r\n{\"ok\":\r\n5\r\ntrue}\r\n0\r\n\r\n".to_vec();
    let (port, handle) = spawn_raw_http_server(raw).await;
    let resp = probe_local_serve_impl(port, "/health".into(), None, None, None)
        .await
        .unwrap();
    let _ = handle.await.unwrap();
    assert_eq!(resp.status, 200);
    assert_eq!(resp.content_type, "application/json");
    assert_eq!(resp.body, r#"{"ok":true}"#);
}

#[tokio::test]
async fn probe_local_serve_preserves_401_and_500_statuses() {
    for (code, reason) in [(401u16, "Unauthorized"), (500u16, "Internal Server Error")] {
        let body = format!("{{\"error\":{code}}}");
        let raw = format!(
                "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .into_bytes();
        let (port, handle) = spawn_raw_http_server(raw).await;
        let resp = probe_local_serve_impl(port, "/v1/models".into(), None, None, None)
            .await
            .unwrap();
        let _ = handle.await.unwrap();
        assert_eq!(resp.status, code);
        assert_eq!(resp.body, body);
    }
}

#[tokio::test]
async fn probe_local_serve_sends_bearer_token_when_provided() {
    let raw = b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".to_vec();
    let (port, handle) = spawn_raw_http_server(raw).await;
    let resp = probe_local_serve_impl(
        port,
        "/v1/models".into(),
        Some("GET".into()),
        None,
        Some("secret-token-123".into()),
    )
    .await
    .unwrap();
    let req_text = handle.await.unwrap();
    assert_eq!(resp.status, 200);
    assert!(
        req_text
            .to_ascii_lowercase()
            .contains("authorization: bearer secret-token-123"),
        "missing Bearer header in: {req_text}"
    );
}

#[tokio::test]
async fn probe_local_serve_rejects_oversized_response_body() {
    let oversized = MAX_LOCAL_SERVE_RESPONSE_BYTES + 128;
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {oversized}\r\nConnection: close\r\n\r\n"
    );
    let mut raw = header.into_bytes();
    raw.extend(std::iter::repeat_n(b'a', 1024));
    let (port, _handle) = spawn_raw_http_server(raw).await;
    let err = probe_local_serve_impl(port, "/huge".into(), None, None, None)
        .await
        .unwrap_err();
    assert!(err.message().contains("2 MiB"), "unexpected error: {err}");
}

#[tokio::test]
async fn probe_local_serve_rejects_oversized_chunked_body() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
        .await
        .unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut req_buf = vec![0u8; 4096];
        let _ = socket.read(&mut req_buf).await;
        let _ = socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                )
                .await;
        let chunk_data = vec![b'x'; 65536];
        let chunk_head = format!("{:x}\r\n", chunk_data.len());
        for _ in 0..34 {
            if socket.write_all(chunk_head.as_bytes()).await.is_err()
                || socket.write_all(&chunk_data).await.is_err()
                || socket.write_all(b"\r\n").await.is_err()
            {
                break;
            }
        }
        let _ = socket.write_all(b"0\r\n\r\n").await;
    });
    let err = probe_local_serve_impl(port, "/huge-chunked".into(), None, None, None)
        .await
        .unwrap_err();
    let _ = handle.await;
    assert!(err.message().contains("2 MiB"), "unexpected error: {err}");
}

#[tokio::test]
async fn probe_local_serve_rejects_bad_paths_and_methods() {
    assert!(
        probe_local_serve_impl(8080, "//evil.com/path".into(), None, None, None)
            .await
            .is_err()
    );
    assert!(
        probe_local_serve_impl(8080, "/ok".into(), Some("DELETE".into()), None, None)
            .await
            .is_err()
    );
}
