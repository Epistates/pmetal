//! Sandboxed tool execution and interactive chat streaming commands.

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// Chat
// ---------------------------------------------------------------------------

/// Result of executing a built-in sandboxed chat tool (`python`, `bash`,
/// or `web_search`).
#[derive(Debug, Clone, Serialize)]
pub struct ToolExecResult {
    pub tool: String,
    pub ok: bool,
    pub content: String,
    pub stdout: String,
    pub stderr: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub duration_ms: u64,
    pub citations: Vec<pmetal::hub::web_search::SearchResult>,
}

/// Execute one of the three built-in chat tools (`python`, `bash`,
/// `web_search`). Python and Bash run inside Apple Seatbelt with network
/// disabled and secrets stripped; web search uses DuckDuckGo + SSRF checks.
///
/// Requires `approved == true` AND a valid single-use, expiring backend-issued
/// `approval_token` bound to `(tool, arguments)`.
#[tauri::command]
pub async fn run_sandboxed_tool(
    state: State<'_, AppState>,
    tool: String,
    arguments: serde_json::Value,
    approval_token: Option<String>,
    approved: Option<bool>,
) -> Result<ToolExecResult> {
    if approved != Some(true) {
        return Err(AppError::new(
            "Tool execution denied: explicit approval is required.",
        ));
    }
    state
        .tool_approvals
        .consume(approval_token.as_deref(), &tool, &arguments)?;
    run_sandboxed_tool_impl(tool, arguments).await
}

pub(super) async fn run_sandboxed_tool_impl(
    tool: String,
    arguments: serde_json::Value,
) -> Result<ToolExecResult> {
    let tool = tool.trim().to_owned();
    match tool.as_str() {
        "python" => {
            let code = arguments
                .get("code")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::new("python tool requires a non-empty `code` string."))?
                .to_owned();
            let out = tokio::task::spawn_blocking(move || {
                pmetal_supervisor::sandbox::run_python(
                    &code,
                    &pmetal_supervisor::sandbox::SandboxPolicy::default(),
                )
            })
            .await
            .map_err(|e| AppError::new(e.to_string()))?
            .map_err(|e| AppError::new(format!("Sandboxed Python failed: {e}")))?;

            let ok = out.exit_code == Some(0) && !out.timed_out;
            let content = format_sandbox_tool_content(&out);
            Ok(ToolExecResult {
                tool,
                ok,
                content,
                stdout: out.stdout,
                stderr: out.stderr,
                exit_code: out.exit_code,
                timed_out: out.timed_out,
                duration_ms: out.duration_ms,
                citations: Vec::new(),
            })
        }
        "bash" => {
            let command = arguments
                .get("command")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::new("bash tool requires a non-empty `command` string."))?
                .to_owned();
            let out = tokio::task::spawn_blocking(move || {
                pmetal_supervisor::sandbox::run_bash(
                    &command,
                    &pmetal_supervisor::sandbox::SandboxPolicy::default(),
                )
            })
            .await
            .map_err(|e| AppError::new(e.to_string()))?
            .map_err(|e| AppError::new(format!("Sandboxed Bash failed: {e}")))?;

            let ok = out.exit_code == Some(0) && !out.timed_out;
            let content = format_sandbox_tool_content(&out);
            Ok(ToolExecResult {
                tool,
                ok,
                content,
                stdout: out.stdout,
                stderr: out.stderr,
                exit_code: out.exit_code,
                timed_out: out.timed_out,
                duration_ms: out.duration_ms,
                citations: Vec::new(),
            })
        }
        "web_search" => {
            let query = arguments
                .get("query")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    AppError::new("web_search tool requires a non-empty `query` string.")
                })?
                .to_owned();
            let start = std::time::Instant::now();
            let cfg = pmetal::hub::web_search::WebSearchConfig::default();
            let results = pmetal::hub::web_search::search(&query, &cfg)
                .await
                .map_err(|e| AppError::new(format!("Web search failed: {e}")))?;
            let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
            let mut content = String::new();
            if results.is_empty() {
                content.push_str("No public search results matched the query.");
            } else {
                for (i, hit) in results.iter().enumerate() {
                    content.push_str(&format!("[{}] {}\nURL: {}\n", i + 1, hit.title, hit.url));
                    if !hit.snippet.is_empty() {
                        content.push_str(&format!("Snippet: {}\n", hit.snippet));
                    }
                    if let Some(excerpt) = &hit.page_excerpt {
                        content.push_str(&format!("Excerpt: {}\n", excerpt));
                    }
                    content.push('\n');
                }
            }
            Ok(ToolExecResult {
                tool,
                ok: true,
                content: content.trim().to_owned(),
                stdout: String::new(),
                stderr: String::new(),
                exit_code: Some(0),
                timed_out: false,
                duration_ms,
                citations: results,
            })
        }
        other => Err(AppError::new(format!(
            "Unsupported chat tool `{other}`; expected python, bash, or web_search."
        ))),
    }
}

pub(super) fn format_sandbox_tool_content(
    out: &pmetal_supervisor::sandbox::SandboxOutput,
) -> String {
    let mut parts = Vec::new();
    if out.timed_out {
        parts.push("[timed out inside Seatbelt sandbox]".to_owned());
    } else if let Some(code) = out.exit_code {
        parts.push(format!("[exit_code={code}]"));
    }
    if !out.stdout.trim().is_empty() {
        parts.push(format!("stdout:\n{}", out.stdout.trim_end()));
    }
    if !out.stderr.trim().is_empty() {
        parts.push(format!("stderr:\n{}", out.stderr.trim_end()));
    }
    if out.stdout.trim().is_empty() && out.stderr.trim().is_empty() {
        parts.push("(no output)".to_owned());
    }
    parts.join("\n")
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatStreamEvent {
    Token {
        session_id: String,
        text: String,
        thinking: String,
    },
    Done {
        metrics: inference::Metrics,
    },
    Error {
        session_id: String,
        error: String,
    },
}

pub(super) struct ChannelOrAppChatEvents {
    pub(super) app: AppHandle,
    pub(super) channel: Option<Channel<ChatStreamEvent>>,
}

impl inference::Sink for ChannelOrAppChatEvents {
    fn token(&self, session_id: &str, piece: inference::Piece<'_>) {
        if let Some(ref ch) = self.channel {
            let _ = ch.send(ChatStreamEvent::Token {
                session_id: session_id.to_string(),
                text: piece.text.to_string(),
                thinking: piece.thinking.to_string(),
            });
        } else {
            let _ = self.app.emit(
                "chat-token",
                serde_json::json!({
                    "session_id": session_id,
                    "text": piece.text,
                    "thinking": piece.thinking,
                }),
            );
        }
    }

    fn done(&self, metrics: &inference::Metrics) {
        if let Some(ref ch) = self.channel {
            let _ = ch.send(ChatStreamEvent::Done {
                metrics: metrics.clone(),
            });
        } else {
            let _ = self.app.emit("chat-done", metrics);
        }
    }

    fn failed(&self, session_id: &str, message: &str) {
        if let Some(ref ch) = self.channel {
            let _ = ch.send(ChatStreamEvent::Error {
                session_id: session_id.to_string(),
                error: message.to_string(),
            });
        } else {
            let _ = self.app.emit(
                "chat-error",
                serde_json::json!({ "session_id": session_id, "error": message }),
            );
        }
    }
}

/// Start a reply streamed via global window events (`chat-token`, `chat-done`, `chat-error`).
#[tauri::command]
pub async fn start_chat(
    state: State<'_, AppState>,
    app: AppHandle,
    spec: pmetal::core::jobs::InferSpec,
    messages: Option<Vec<ChatTurn>>,
    session_id: String,
    enabled_tools: Option<Vec<String>>,
) -> Result<()> {
    let token = state.token_for_hub().await;
    state
        .chat
        .start(
            spec,
            messages.unwrap_or_default(),
            token,
            Arc::new(ChannelOrAppChatEvents { app, channel: None }),
            session_id,
            enabled_tools,
        )
        .await
}

/// Start a reply streamed directly over a typed Tauri v2 IPC `Channel<ChatStreamEvent>`.
#[tauri::command]
pub async fn stream_chat(
    state: State<'_, AppState>,
    app: AppHandle,
    spec: pmetal::core::jobs::InferSpec,
    messages: Option<Vec<ChatTurn>>,
    session_id: String,
    enabled_tools: Option<Vec<String>>,
    on_event: Channel<ChatStreamEvent>,
) -> Result<()> {
    let token = state.token_for_hub().await;
    state
        .chat
        .start(
            spec,
            messages.unwrap_or_default(),
            token,
            Arc::new(ChannelOrAppChatEvents {
                app,
                channel: Some(on_event),
            }),
            session_id,
            enabled_tools,
        )
        .await
}

#[tauri::command]
pub async fn stop_chat(state: State<'_, AppState>, session_id: Option<String>) -> Result<()> {
    state.chat.cancel(session_id.as_deref());
    Ok(())
}
