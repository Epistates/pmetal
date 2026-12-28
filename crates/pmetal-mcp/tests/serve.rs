//! `chat` and `decide` against a server on this machine, and the commands that
//! run to completion.

use crate::common;

use std::time::Duration;

use common::Harness;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;

struct Received {
    request_line: String,
    body: String,
}

/// Serve one request on a free local port and report what it was.
async fn serve_once(
    status: &'static str,
    body: &'static str,
) -> (u16, tokio::task::JoinHandle<Received>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        let (head_len, content_length) = loop {
            let n = stream.read(&mut buf).await.unwrap();
            assert!(n > 0, "unexpected EOF waiting for HTTP request headers");
            raw.extend_from_slice(&buf[..n]);
            let text = String::from_utf8_lossy(&raw);
            if let Some(end) = text.find("\r\n\r\n") {
                let length = text[..end]
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                break (end + 4, length);
            }
        };
        while raw.len() < head_len + content_length {
            let n = stream.read(&mut buf).await.unwrap();
            assert!(n > 0, "unexpected EOF waiting for HTTP request body");
            raw.extend_from_slice(&buf[..n]);
        }
        let text = String::from_utf8(raw).unwrap();
        let response = format!(
            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes()).await.unwrap();
        Received {
            request_line: text.lines().next().unwrap().to_string(),
            body: text[head_len..].to_string(),
        }
    });
    (port, handle)
}

#[tokio::test]
async fn a_redirect_from_the_server_is_not_followed() {
    // Following it would send the request wherever the response says.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = stream.read(&mut buf).await.unwrap();
        stream
            .write_all(
                b"HTTP/1.1 307 Temporary Redirect\r\nlocation: http://127.0.0.1:9/elsewhere\r\n\
                  content-length: 0\r\nconnection: close\r\n\r\n",
            )
            .await
            .unwrap();
    });
    let error = pmetal_mcp::serve_client::post_json(
        port.into(),
        "/x",
        &json!({}),
        &turbomcp::CallToolContext::new(turbomcp::RequestContext::new(
            turbomcp::ProtocolVersion::V2025_11_25,
        )),
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("307"), "{error}");
    server.await.unwrap();
}

#[tokio::test]
async fn a_reply_larger_than_the_limit_is_refused() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = stream.read(&mut buf).await.unwrap();
        let _ = stream
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 40000000\r\nconnection: close\r\n\r\n")
            .await;
        let chunk = vec![b'x'; 1 << 20];
        for _ in 0..40 {
            if stream.write_all(&chunk).await.is_err() {
                break;
            }
        }
    });
    let error = pmetal_mcp::serve_client::post_json(
        port.into(),
        "/x",
        &json!({}),
        &turbomcp::CallToolContext::new(turbomcp::RequestContext::new(
            turbomcp::ProtocolVersion::V2025_11_25,
        )),
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("larger than"), "{error}");
    let _ = server.await;
}

const REQUEST: &str =
    r#"{"model":"clef-flash","state":"door open","questions":{"q":{"type":"noul"}}}"#;

#[tokio::test]
async fn chat_returns_the_reply_as_text_with_the_details_beside_it() {
    let reply = r#"{"model":"qwen","choices":[{"message":{"role":"assistant","content":"Hello there"},"finish_reason":"stop"}],"usage":{"total_tokens":9}}"#;
    let (port, server) = serve_once("200 OK", reply).await;
    let h = Harness::new("exit 0");
    let result = h
        .call(
            "chat",
            json!({"message": "hi", "port": port, "system": "be brief", "temperature": 0.2, "max_tokens": 16}),
        )
        .await;
    assert_ne!(result["isError"], json!(true), "{result}");
    assert_eq!(result["content"][0]["text"], "Hello there");
    assert_eq!(result["structuredContent"]["finish_reason"], "stop");
    assert_eq!(result["structuredContent"]["usage"]["total_tokens"], 9);

    let received = server.await.unwrap();
    assert_eq!(received.request_line, "POST /v1/chat/completions HTTP/1.1");
    let sent: Value = serde_json::from_str(&received.body).unwrap();
    assert_eq!(
        sent["messages"][0],
        json!({"role": "system", "content": "be brief"})
    );
    assert_eq!(
        sent["messages"][1],
        json!({"role": "user", "content": "hi"})
    );
    assert_eq!(sent["temperature"], 0.2);
    assert_eq!(sent["max_tokens"], 16);
}

#[tokio::test]
async fn chat_only_talks_to_ports_where_a_server_can_be() {
    let h = Harness::new("exit 0");
    for port in [22, 80, 1023, 70_000] {
        let result = h.call("chat", json!({"message": "hi", "port": port})).await;
        assert_eq!(result["isError"], json!(true), "{port}: {result}");
    }
    // Out-of-range temperatures are the schema's to refuse.
    let message = h
        .call_err("chat", json!({"message": "hi", "temperature": 9.0}))
        .await;
    assert!(message.contains("maximum"), "{message}");
}

#[tokio::test]
async fn decide_asks_a_running_server() {
    let answer = r#"{"model":"clef-flash","answers":{"q":{"yes":0.9,"no":0.1}}}"#;
    let (port, server) = serve_once("200 OK", answer).await;
    let h = Harness::new("exit 0");
    let result = h
        .call("decide", json!({"request": REQUEST, "port": port}))
        .await;
    assert_eq!(result["content"][0]["text"], answer);
    let received = server.await.unwrap();
    assert_eq!(received.request_line, "POST /v1/systemone HTTP/1.1");
    assert_eq!(
        serde_json::from_str::<Value>(&received.body).unwrap(),
        serde_json::from_str::<Value>(REQUEST).unwrap()
    );
}

#[tokio::test]
async fn decide_reports_the_server_refusal() {
    let (port, server) = serve_once(
        "400 Bad Request",
        r#"{"error":{"message":"q: criteria must not be empty"}}"#,
    )
    .await;
    let h = Harness::new("exit 0");
    let result = h
        .call("decide", json!({"request": REQUEST, "port": port}))
        .await;
    assert_eq!(result["isError"], json!(true));
    assert_eq!(result["_meta"]["io.turbomcp/errorKind"], "invalid_params");
    assert!(
        result["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("criteria must not be empty")
    );
    server.await.unwrap();
}

#[tokio::test]
async fn decide_needs_exactly_one_of_model_and_port() {
    let h = Harness::new("exit 0");
    for args in [
        json!({"request": REQUEST}),
        json!({"request": REQUEST, "model": "m", "port": 18999}),
        json!({"request": REQUEST, "max_length": 512, "port": 18999}),
        json!({"request": REQUEST, "port": 70000}),
        json!({"request": REQUEST, "port": 0}),
        json!({"request": "not json", "port": 18999}),
    ] {
        let result = h.call("decide", args.clone()).await;
        assert_eq!(result["isError"], json!(true), "{args}: {result}");
    }
}

#[tokio::test]
async fn decide_stages_the_request_privately_and_removes_it() {
    // The fake `decide` copies the request file it is given, to see it exists
    // while the command runs and that it is not readable by others.
    let h = Harness::new(
        r#"while [ $# -gt 0 ]; do [ "$1" = "--request" ] && f="$2"; shift; done
cat "$f"
ls -l "$f" | cut -c1-10 > "$(dirname "$0")/mode"
echo "$f" > "$(dirname "$0")/staged-path""#,
    );
    let result = h
        .call(
            "decide",
            json!({"request": REQUEST, "model": "Cloudflare/clef-flash"}),
        )
        .await;
    assert_ne!(result["isError"], json!(true), "{result}");
    assert_eq!(
        result["content"][0]["text"].as_str().unwrap().trim(),
        REQUEST
    );
    assert_eq!(
        std::fs::read_to_string(h.dir.join("mode")).unwrap().trim(),
        "-rw-------"
    );
    let staged = std::fs::read_to_string(h.dir.join("staged-path")).unwrap();
    assert!(!std::path::Path::new(staged.trim()).exists());
}

#[tokio::test]
async fn a_command_that_fails_returns_its_error_with_secrets_removed() {
    let h = Harness::new("echo 'denied for hf_AbCdEfGhIjKlMnOpQrStUvWx' >&2; exit 2");
    let message = h
        .call_err(
            "generate",
            json!({"model": "Qwen/Qwen3-0.6B", "prompt": "hi"}),
        )
        .await;
    assert!(message.contains("denied for hf_[REDACTED]"), "{message}");
    assert!(!message.contains("AbCdEf"), "{message}");
}

#[tokio::test]
async fn a_command_that_runs_to_completion_returns_what_it_printed() {
    let h = Harness::new(r#"echo "ran: $*""#);
    let result = h
        .call(
            "generate",
            json!({"model": "Qwen/Qwen3-0.6B", "prompt": "hi there", "max_tokens": 8}),
        )
        .await;
    let text = result["content"][0]["text"].as_str().unwrap();
    assert!(text.starts_with("ran: infer "), "{text}");
    assert!(
        text.contains("--max-tokens 8") && text.contains("hi there"),
        "{text}"
    );
}

#[tokio::test]
async fn a_cancelled_request_stops_the_command() {
    let h = Harness::new("echo $$ > \"$(dirname \"$0\")/pid\"\nsleep 300");
    let token = turbomcp::CancellationToken::new();
    let ctx = turbomcp::CallToolContext::new(
        turbomcp::RequestContext::new(turbomcp::ProtocolVersion::V2025_11_25)
            .with_cancellation(token.clone()),
    );
    let server = h.server.clone();
    let mut args = serde_json::Map::new();
    args.insert("model".into(), json!("Qwen/Qwen3-0.6B"));
    args.insert("prompt".into(), json!("hi"));
    let call = tokio::spawn(async move {
        turbomcp::WithTools::call_tool(
            &server,
            &ctx,
            turbomcp::neutral::CallToolParams::new("generate", args),
        )
        .await
    });

    let pid_file = h.dir.join("pid");
    let mut pid_written = false;
    for _ in 0..100 {
        if pid_file.exists()
            && !std::fs::read_to_string(&pid_file)
                .unwrap()
                .trim()
                .is_empty()
        {
            pid_written = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(pid_written, "timed out waiting for child pid file");
    token.cancel();
    let result = call.await.unwrap().unwrap();
    assert!(result.is_error);
    let pid = std::fs::read_to_string(&pid_file).unwrap();
    let alive = std::process::Command::new("kill")
        .args(["-0", pid.trim()])
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    assert!(!alive, "the cancelled command is still running");
}

#[tokio::test]
async fn commands_that_run_to_completion_take_turns() {
    // Each may load a model, so two at once could exhaust memory.
    let limits = pmetal_mcp::jobs::JobLimits {
        max_blocking: 1,
        ..Default::default()
    };
    let h = Harness::with_limits(
        "d=$(dirname \"$0\")\necho start >> \"$d/order\"\nsleep 0.4\necho end >> \"$d/order\"",
        limits,
    );
    let args = json!({"model": "Qwen/Qwen3-0.6B", "prompt": "hi"});
    let (a, b) = tokio::join!(h.call("generate", args.clone()), h.call("generate", args));
    assert_ne!(a["isError"], json!(true), "{a}");
    assert_ne!(b["isError"], json!(true), "{b}");
    let order = std::fs::read_to_string(h.dir.join("order")).unwrap();
    assert_eq!(
        order.split_whitespace().collect::<Vec<_>>(),
        ["start", "end", "start", "end"]
    );
}

mod blocking {
    use std::sync::Arc;

    use pmetal_mcp::jobs::{JobLimits, JobManager};
    use turbomcp::prelude::*;
    use turbomcp::{JsonRpcMessage, JsonRpcNotification, JsonRpcRequest, Transport as _};

    use super::*;

    #[derive(Clone)]
    struct ProgressRunner(Arc<JobManager>);

    impl McpServerCore for ProgressRunner {
        fn server_info(&self) -> Implementation {
            Implementation::new("progress-runner", "0.1.0")
        }

        fn register(&self, router: turbomcp::MethodRouter<Self>) -> turbomcp::MethodRouter<Self> {
            router.with_tools()
        }
    }

    impl WithTools for ProgressRunner {
        async fn list_tools(
            &self,
            _ctx: &ListToolsContext,
            _params: neutral::ListParams,
        ) -> McpResult<neutral::ListToolsResult> {
            Ok(neutral::ListToolsResult::new(vec![neutral::Tool::new(
                "run",
                json!({"type": "object"}),
            )]))
        }

        async fn call_tool(
            &self,
            ctx: &CallToolContext,
            _params: neutral::CallToolParams,
        ) -> McpResult<neutral::CallToolResult> {
            let out = self
                .0
                .run_within(
                    &["infer".to_string()],
                    ctx,
                    Duration::from_secs(120),
                    Duration::from_millis(200),
                )
                .await?;
            Ok(neutral::CallToolResult::text(out))
        }
    }

    /// What the server runs its commands with: the harness's `pmetal`.
    fn manager(h: &Harness) -> JobManager {
        JobManager::with_binary(h.dir.join("fake-pmetal"), JobLimits::default())
    }

    fn init_msg(id: i64) -> JsonRpcMessage {
        JsonRpcMessage::Request(JsonRpcRequest::new(
            id,
            "initialize",
            Some(json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"}
            })),
        ))
    }

    #[tokio::test]
    async fn a_long_command_sends_progress_to_a_client_that_asked() {
        // The command runs until the test has seen three progress
        // notifications, however long that takes on this machine, instead of
        // for a fixed time that a slow start could shorten below three ticks.
        let h = Harness::new(
            "d=\"$(dirname \"$0\")\"\nwhile [ ! -f \"$d/enough\" ]; do sleep 0.05; done\necho done",
        );
        let jobs = Arc::new(manager(&h));
        let mut transport = turbomcp::testing::serve(ProgressRunner(jobs).into_server());
        transport.send(init_msg(1)).await.unwrap();
        let _ = transport.recv().await.unwrap();
        transport
            .send(JsonRpcMessage::Notification(JsonRpcNotification::new(
                "notifications/initialized",
                Some(json!({})),
            )))
            .await
            .unwrap();
        transport
            .send(JsonRpcMessage::Request(JsonRpcRequest::new(
                2,
                "tools/call",
                Some(json!({
                    "name": "run",
                    "arguments": {},
                    "_meta": {"progressToken": "tok-1"}
                })),
            )))
            .await
            .unwrap();

        let mut progress = Vec::new();
        let reply = loop {
            match transport.recv().await.unwrap().expect("frame") {
                JsonRpcMessage::Notification(n) if n.method == "notifications/progress" => {
                    progress.push(n.params.unwrap_or(Value::Null));
                    if progress.len() >= 3 {
                        std::fs::write(h.dir.join("enough"), "").unwrap();
                    }
                }
                JsonRpcMessage::Response(resp) => break serde_json::to_value(resp).unwrap(),
                _ => {}
            }
        };
        let out = reply["result"]["content"][0]["text"].as_str().unwrap();
        assert_eq!(out.trim(), "done");
        assert!(progress.len() >= 3, "{progress:?}");
        assert!(progress.iter().all(|p| p["progressToken"] == "tok-1"));
        // "The progress value MUST increase with each notification."
        let values: Vec<f64> = progress
            .iter()
            .map(|p| p["progress"].as_f64().unwrap())
            .collect();
        assert!(values.windows(2).all(|w| w[1] > w[0]), "{values:?}");
        assert!(progress[0]["message"].as_str().unwrap().contains("infer"));
    }

    #[tokio::test]
    async fn no_progress_is_sent_to_a_client_that_did_not_ask() {
        let h = Harness::new("sleep 0.6");
        let jobs = Arc::new(manager(&h));
        let mut transport = turbomcp::testing::serve(ProgressRunner(jobs).into_server());
        transport.send(init_msg(1)).await.unwrap();
        let _ = transport.recv().await.unwrap();
        transport
            .send(JsonRpcMessage::Notification(JsonRpcNotification::new(
                "notifications/initialized",
                Some(json!({})),
            )))
            .await
            .unwrap();
        transport
            .send(JsonRpcMessage::Request(JsonRpcRequest::new(
                2,
                "tools/call",
                Some(json!({"name": "run", "arguments": {}})),
            )))
            .await
            .unwrap();

        let mut progress_count = 0usize;
        loop {
            match transport.recv().await.unwrap().expect("frame") {
                JsonRpcMessage::Notification(n) if n.method == "notifications/progress" => {
                    progress_count += 1;
                }
                JsonRpcMessage::Response(_) => break,
                _ => {}
            }
        }
        assert_eq!(progress_count, 0);
    }

    #[tokio::test]
    async fn a_command_past_its_time_limit_is_stopped() {
        let h = Harness::new("echo $$ > \"$(dirname \"$0\")/pid\"\nsleep 300");
        let ctx = turbomcp::CallToolContext::new(turbomcp::RequestContext::new(
            turbomcp::ProtocolVersion::V2025_11_25,
        ));
        let error = manager(&h)
            .run_within(
                &["infer".to_string()],
                &ctx,
                Duration::from_millis(600),
                Duration::from_secs(5),
            )
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("did not finish in 0s")
                || error.to_string().contains("was stopped"),
            "{error}"
        );
        let pid = std::fs::read_to_string(h.dir.join("pid")).unwrap();
        let alive = std::process::Command::new("kill")
            .args(["-0", pid.trim()])
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        assert!(!alive, "the command outlived its limit");
    }

    #[tokio::test]
    async fn output_is_bounded() {
        // 20 MiB of standard output; the result keeps the first 8.
        let h = Harness::new("head -c 20971520 /dev/zero | tr '\\0' y");
        let ctx = turbomcp::CallToolContext::new(turbomcp::RequestContext::new(
            turbomcp::ProtocolVersion::V2025_11_25,
        ));
        let out = manager(&h)
            .run_within(
                &["infer".to_string()],
                &ctx,
                Duration::from_secs(60),
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert!(out.len() < 9 * 1024 * 1024, "{}", out.len());
        assert!(out.contains("more bytes of output dropped"));
    }
}

#[tokio::test]
async fn start_serve_auto_minted_api_key_is_attached_to_chat_and_decide() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        let mut auth_headers = Vec::new();
        for body in [
            r#"{"model":"qwen","choices":[{"message":{"role":"assistant","content":"authed"},"finish_reason":"stop"}]}"#,
            r#"{"model":"clef-flash","answers":{"q":{"yes":1.0}}}"#,
        ] {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let (head_len, content_length) = loop {
                let n = stream.read(&mut buf).await.unwrap();
                assert!(n > 0);
                raw.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&raw);
                if let Some(end) = text.find("\r\n\r\n") {
                    let length = text[..end]
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    break (end + 4, length);
                }
            };
            while raw.len() < head_len + content_length {
                let n = stream.read(&mut buf).await.unwrap();
                assert!(n > 0);
                raw.extend_from_slice(&buf[..n]);
            }
            let head = String::from_utf8_lossy(&raw[..head_len]);
            let auth = head.lines().find_map(|line| {
                let (k, v) = line.split_once(':')?;
                k.eq_ignore_ascii_case("authorization")
                    .then(|| v.trim().to_string())
            });
            auth_headers.push(auth);
            let resp = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(resp.as_bytes()).await.unwrap();
        }
        auth_headers
    });

    let h = Harness::new("sleep 30");
    let started = h
        .call_ok(
            "start_serve",
            json!({"model": "Qwen/Qwen3-0.6B", "port": port}),
        )
        .await;
    let job_id = started["job_id"].as_str().unwrap().to_string();
    let minted_key = started["api_key"].as_str().map(str::to_string);

    let chat_res = h.call("chat", json!({"message": "hi", "port": port})).await;
    assert_ne!(chat_res["isError"], json!(true), "{chat_res}");
    assert_eq!(chat_res["content"][0]["text"], "authed");

    let decide_res = h
        .call("decide", json!({"request": REQUEST, "port": port}))
        .await;
    assert_ne!(decide_res["isError"], json!(true), "{decide_res}");

    let headers = server.await.unwrap();
    if let Some(key) = minted_key {
        let expected = Some(format!("Bearer {key}"));
        assert_eq!(headers, vec![expected.clone(), expected]);
    }
    h.call_ok("stop_job", json!({"job_id": job_id})).await;
    h.server.shutdown().await;
}
