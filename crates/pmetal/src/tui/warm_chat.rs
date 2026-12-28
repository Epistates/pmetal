//! Persistent warm local `pmetal serve` session for TUI chat.
//!
//! Avoids cold-reloading model weights on every turn by keeping a single
//! loopback `pmetal serve` process alive for the active model/config and
//! streaming replies over OpenAI-compatible Server-Sent Events (SSE) using
//! pure `tokio::net::TcpStream` (no extra HTTP crate dependency).

use std::io::Read;
use std::time::Duration;

use pmetal_core::jobs::InferSpec;
use pmetal_supervisor::LaunchPlan;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::tui::event::AppMsg;
use crate::tui::tabs::{ChatMessage, ChatRole};

/// Loopback warm server session backing the TUI Inference tab.
pub(crate) struct WarmChatSession {
    pub(crate) id: u64,
    pub(crate) session_key: String,
    pub(crate) job_id: String,
    pub(crate) port: u16,
    pub(crate) api_key: String,
    pub(crate) ready: bool,
    pub(crate) in_flight: Option<JoinHandle<()>>,
    /// Chat request queued while the server is still loading weights.
    pub(crate) pending_body: Option<String>,
}

impl WarmChatSession {
    pub(crate) fn abort_stream(&mut self) {
        if let Some(handle) = self.in_flight.take() {
            handle.abort();
        }
        self.pending_body = None;
    }
}

impl Drop for WarmChatSession {
    fn drop(&mut self) {
        self.abort_stream();
    }
}

/// Returns a stable key identifying the loaded model and server-level options.
/// Changes to any of these invalidate the warm server so a fresh one loads.
pub(crate) fn session_key_for(model: &str, lora: Option<&str>, spec: &InferSpec) -> String {
    format!(
        "{model}|lora={}|kv_tq={}|kv_tqp={}|kv_q={}|no_kv_q={}|fp8={}|isq={}|max_seq={}",
        lora.unwrap_or(""),
        spec.kv_turboquant,
        spec.kv_turboquant_preset.as_deref().unwrap_or(""),
        spec.kv_quant.map_or(String::new(), |v| v.to_string()),
        spec.no_kv_quant,
        spec.fp8,
        spec.isq.as_deref().unwrap_or(""),
        spec.max_tokens.map_or(String::new(), |v| v.to_string()),
    )
}

/// Whether the current chat request can be served by a warm `pmetal serve`
/// instance (otherwise the TUI falls back transparently to one-shot `infer`).
pub(crate) fn can_use_warm_serve(spec: &InferSpec) -> bool {
    cfg!(feature = "serve")
        && spec.lora.is_none()
        && spec.experts_dir.is_none()
        && spec.draft_model.is_none()
        && !spec.kv_turboquant
        && spec.kv_quant_preset.is_none()
        && !spec.kv_qjl
        && !spec.ane
        && !spec.mtp
        && spec.image.is_empty()
        && spec.video.is_empty()
        && spec.tools.is_none()
        && spec.loop_layers.is_none()
        && spec.ple_model.is_none()
        && !spec.auto_layers
        && spec.resident_layers.is_none()
}

/// Pick an unused ephemeral loopback port.
pub(crate) fn pick_free_loopback_port() -> std::io::Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

/// Generate a 128-bit CSPRNG hex bearer token for the loopback warm server.
pub(crate) fn generate_ephemeral_key() -> String {
    let mut bytes = [0u8; 16];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom")
        && f.read_exact(&mut bytes).is_ok()
    {
        return bytes_to_hex(&bytes);
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let pid = u128::from(std::process::id());
    bytes.copy_from_slice(&(nanos ^ (pid << 64)).to_le_bytes());
    bytes_to_hex(&bytes)
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Build the `pmetal serve` launch plan for a warm loopback chat backend.
///
/// The bearer token is passed via the `PMETAL_API_KEY` environment variable
/// rather than argv so it never appears in process listings or job previews.
pub(crate) fn build_serve_plan(model: &str, port: u16, spec: &InferSpec) -> LaunchPlan {
    let mut argv = vec![
        "--model".to_string(),
        model.to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
    ];
    if spec.fp8 {
        argv.push("--fp8".to_string());
    }
    if let Some(ref isq) = spec.isq {
        argv.push("--isq".to_string());
        argv.push(isq.clone());
    }
    if let Some(bits) = spec.kv_quant {
        argv.push("--kv-quant".to_string());
        argv.push(bits.to_string());
    }
    if spec.no_kv_quant {
        argv.push("--no-kv-quant".to_string());
    }
    LaunchPlan {
        subcommand: "serve".to_string(),
        argv,
        ..LaunchPlan::default()
    }
}

/// Build an OpenAI `/v1/chat/completions` JSON request body from the chat
/// history and current `InferSpec` sampling parameters.
pub(crate) fn build_chat_body(
    model: &str,
    messages: &[ChatMessage],
    system_prompt: Option<&str>,
    spec: &InferSpec,
) -> String {
    let mut wire_messages =
        Vec::with_capacity(messages.len() + usize::from(system_prompt.is_some()));
    if let Some(sys) = system_prompt.filter(|s| !s.trim().is_empty()) {
        wire_messages.push(serde_json::json!({ "role": "system", "content": sys }));
    }
    for msg in messages {
        let role = match msg.role {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
        };
        wire_messages.push(serde_json::json!({ "role": role, "content": msg.content }));
    }
    let mut body = serde_json::Map::new();
    body.insert("model".to_string(), serde_json::json!(model));
    body.insert(
        "messages".to_string(),
        serde_json::Value::Array(wire_messages),
    );
    body.insert("stream".to_string(), serde_json::json!(true));
    if let Some(max_tokens) = spec.max_tokens {
        body.insert("max_tokens".to_string(), serde_json::json!(max_tokens));
    }
    if let Some(t) = spec.temperature {
        body.insert("temperature".to_string(), serde_json::json!(t));
    }
    if let Some(p) = spec.top_p {
        body.insert("top_p".to_string(), serde_json::json!(p));
    }
    if let Some(k) = spec.top_k {
        body.insert("top_k".to_string(), serde_json::json!(k));
    }
    if let Some(mp) = spec.min_p {
        body.insert("min_p".to_string(), serde_json::json!(mp));
    }
    if let Some(rp) = spec.repetition_penalty {
        body.insert("repetition_penalty".to_string(), serde_json::json!(rp));
    }
    if let Some(fp) = spec.frequency_penalty {
        body.insert("frequency_penalty".to_string(), serde_json::json!(fp));
    }
    if let Some(pp) = spec.presence_penalty {
        body.insert("presence_penalty".to_string(), serde_json::json!(pp));
    }
    if let Some(seed) = spec.seed {
        body.insert("seed".to_string(), serde_json::json!(seed));
    }
    serde_json::Value::Object(body).to_string()
}

/// Extract a streamed content delta from one SSE line.
pub(crate) fn parse_sse_delta(line: &str) -> Option<String> {
    let trimmed = line.trim();
    let payload = trimmed.strip_prefix("data:")?.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return None;
    }
    let json: serde_json::Value = serde_json::from_str(payload).ok()?;
    let delta = json.pointer("/choices/0/delta")?;
    let content = delta.get("content").and_then(|v| v.as_str());
    let reasoning = delta.get("reasoning_content").and_then(|v| v.as_str());
    match (reasoning, content) {
        (Some(r), Some(c)) if !r.is_empty() || !c.is_empty() => Some(format!("{r}{c}")),
        (Some(r), None) if !r.is_empty() => Some(r.to_string()),
        (None, Some(c)) if !c.is_empty() => Some(c.to_string()),
        _ => None,
    }
}

/// Probe `127.0.0.1:{port}` until `/health` responds with HTTP 2xx or timeout.
pub(crate) fn spawn_health_probe(session_id: u64, port: u16, tx: mpsc::Sender<AppMsg>) {
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(250)).await;
        for _ in 0..480 {
            if let Ok(Ok(mut stream)) = tokio::time::timeout(
                Duration::from_secs(1),
                TcpStream::connect(("127.0.0.1", port)),
            )
            .await
            {
                let req = format!(
                    "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
                );
                if stream.write_all(req.as_bytes()).await.is_ok() {
                    let mut buf = [0u8; 64];
                    if let Ok(Ok(n)) =
                        tokio::time::timeout(Duration::from_secs(1), stream.read(&mut buf)).await
                        && n > 0
                    {
                        let head = String::from_utf8_lossy(&buf[..n]);
                        if head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200") {
                            let _ = tx
                                .send(AppMsg::WarmChatReady {
                                    session_id,
                                    ok: true,
                                })
                                .await;
                            return;
                        }
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        let _ = tx
            .send(AppMsg::WarmChatReady {
                session_id,
                ok: false,
            })
            .await;
    });
}

/// Stream one `/v1/chat/completions` turn from the warm loopback server.
pub(crate) fn spawn_chat_stream(
    session_id: u64,
    port: u16,
    api_key: String,
    body: String,
    tx: mpsc::Sender<AppMsg>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let outcome = stream_once(session_id, port, &api_key, &body, &tx).await;
        let _ = tx
            .send(AppMsg::WarmChatDone {
                session_id,
                error: outcome.err(),
            })
            .await;
    })
}

async fn stream_once(
    session_id: u64,
    port: u16,
    api_key: &str,
    body: &str,
    tx: &mpsc::Sender<AppMsg>,
) -> Result<(), String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .await
        .map_err(|e| format!("could not connect to local chat server: {e}"))?;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Authorization: Bearer {api_key}\r\n\
         Content-Type: application/json\r\n\
         Accept: text/event-stream\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| format!("failed sending chat request: {e}"))?;
    stream
        .flush()
        .await
        .map_err(|e| format!("failed flushing chat request: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .await
        .map_err(|e| format!("failed reading HTTP status: {e}"))?;
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);

    let mut chunked = false;
    loop {
        let mut header = String::new();
        let n = reader
            .read_line(&mut header)
            .await
            .map_err(|e| format!("failed reading HTTP headers: {e}"))?;
        if n == 0 || header == "\r\n" || header == "\n" {
            break;
        }
        let lower = header.to_ascii_lowercase();
        if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            chunked = true;
        }
    }

    if !(200..300).contains(&status_code) {
        let mut err_body = String::new();
        let _ = reader.take(2048).read_to_string(&mut err_body).await;
        return Err(format!(
            "local chat server returned HTTP {status_code}: {}",
            err_body.trim()
        ));
    }

    if chunked {
        let mut sse_buf = String::new();
        loop {
            let mut size_line = String::new();
            let n = reader
                .read_line(&mut size_line)
                .await
                .map_err(|e| format!("failed reading chunk size: {e}"))?;
            if n == 0 {
                break;
            }
            let size_hex = size_line.trim().split(';').next().unwrap_or("").trim();
            let Ok(chunk_len) = usize::from_str_radix(size_hex, 16) else {
                break;
            };
            if chunk_len == 0 {
                break;
            }
            let mut chunk = vec![0u8; chunk_len];
            reader
                .read_exact(&mut chunk)
                .await
                .map_err(|e| format!("failed reading chunk body: {e}"))?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf).await;
            sse_buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(pos) = sse_buf.find('\n') {
                let line = sse_buf[..pos].to_string();
                sse_buf.drain(..=pos);
                if let Some(delta) = parse_sse_delta(&line) {
                    if tx
                        .send(AppMsg::WarmChatDelta {
                            session_id,
                            text: delta,
                        })
                        .await
                        .is_err()
                    {
                        return Ok(());
                    }
                }
            }
        }
        if let Some(delta) = parse_sse_delta(&sse_buf) {
            let _ = tx
                .send(AppMsg::WarmChatDelta {
                    session_id,
                    text: delta,
                })
                .await;
        }
    } else {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .await
                .map_err(|e| format!("failed reading SSE line: {e}"))?;
            if n == 0 {
                break;
            }
            if let Some(delta) = parse_sse_delta(&line) {
                if tx
                    .send(AppMsg::WarmChatDelta {
                        session_id,
                        text: delta,
                    })
                    .await
                    .is_err()
                {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    #[test]
    fn parse_sse_delta_handles_content_reasoning_and_done() {
        assert_eq!(parse_sse_delta("data: [DONE]"), None);
        assert_eq!(parse_sse_delta(": keepalive"), None);
        assert_eq!(
            parse_sse_delta(r#"data: {"choices":[{"delta":{"content":"hello"}}]}"#),
            Some("hello".to_string())
        );
        assert_eq!(
            parse_sse_delta(
                r#"data: {"choices":[{"delta":{"reasoning_content":"hmm","content":"!"}}]}"#
            ),
            Some("hmm!".to_string())
        );
    }

    #[test]
    fn build_chat_body_includes_history_and_sampling_settings() {
        let messages = vec![ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
            tokens: None,
            tok_sec: None,
        }];
        let spec = InferSpec {
            temperature: Some(0.5),
            max_tokens: Some(128),
            ..InferSpec::default()
        };
        let raw = build_chat_body("test-model", &messages, Some("be brief"), &spec);
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(v["model"], "test-model");
        assert_eq!(v["stream"], true);
        assert_eq!(v["max_tokens"], 128);
        assert_eq!(v["messages"][0]["role"], "system");
        assert_eq!(v["messages"][1]["content"], "hi");
    }

    #[tokio::test]
    async fn stream_once_parses_chunked_sse_and_sends_auth_header() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = vec![0u8; 4096];
            let n = sock.read(&mut req_buf).await.unwrap();
            let req = String::from_utf8_lossy(&req_buf[..n]);
            assert!(req.contains("Authorization: Bearer secret-key"));
            let chunk1 = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n";
            let chunk2 =
                "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\ndata: [DONE]\n\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n\
                 {:x}\r\n{chunk1}\r\n{:x}\r\n{chunk2}\r\n0\r\n\r\n",
                chunk1.len(),
                chunk2.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let (tx, mut rx) = mpsc::channel(8);
        stream_once(7, port, "secret-key", "{}", &tx).await.unwrap();
        drop(tx);
        server.await.unwrap();

        let mut out = String::new();
        while let Some(msg) = rx.recv().await {
            if let AppMsg::WarmChatDelta { session_id, text } = msg {
                assert_eq!(session_id, 7);
                out.push_str(&text);
            }
        }
        assert_eq!(out, "Hello");
    }
}
