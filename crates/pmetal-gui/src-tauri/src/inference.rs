//! Chat with a model inside the app.
//!
//! By default, replies run against a persistent warm supervised `pmetal serve`
//! instance so multi-turn conversations reuse the loaded weights and KV prefix
//! cache instead of reloading gigabytes per turn. Changing the model or
//! load-time parameters cleanly restarts the warm server; cancelling a reply
//! drops the in-flight HTTP stream while keeping the model warm; shutting down
//! the app stops the server cleanly.
//!
//! Multimodal turns carrying local image/video frame directories fall back to
//! supervised one-shot `pmetal infer --messages-file`.
//!
//! Chats have a supervisor of their own, apart from the jobs the person
//! starts: a reply or warm server is not a job to list, and it must not take
//! one of their slots or be stopped with them.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pmetal::core::SecretString;
use pmetal::core::jobs::{ChatMessage, InferSpec, ServeSpec, parse_messages};
use pmetal::core::sync::locked;
use pmetal::data::infer_stream::{InferStream, split_reasoning, split_reasoning_streaming};
use pmetal_supervisor::{
    Error as SupervisorError, EventKind, JobId, LaunchOptions, LaunchPlan, Limits, ProcessStatus,
    Supervisor,
};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast::error::RecvError;

use crate::error::{AppError, Result};
use crate::state::ToolApprovals;

/// Replies (plus optional warm server) that may run at once.
const MAX_REPLIES: usize = 5;
/// Maximum reply size retained in memory.
const MAX_REPLY_BYTES: usize = 16 * 1024 * 1024;
/// Maximum time to wait for a newly spawned warm `pmetal serve` to answer `/v1/models`.
const WARM_SERVE_READY_TIMEOUT: Duration = Duration::from_secs(180);
/// Poll interval while waiting for `/v1/models`.
const WARM_SERVE_POLL_INTERVAL: Duration = Duration::from_millis(100);
/// Maximum size of a single SSE line before discarding excess bytes.
const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

fn models_response_ready(body: &serde_json::Value) -> bool {
    body.get("data")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|arr| !arr.is_empty())
}

async fn warm_server_ready(client: &reqwest::Client, port: u16, api_key: &SecretString) -> bool {
    let models_url = format!("http://127.0.0.1:{port}/v1/models");
    let Ok(resp) = client
        .get(&models_url)
        .bearer_auth(api_key.expose_secret())
        .timeout(Duration::from_secs(2))
        .send()
        .await
    else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Ok(body) = resp.json::<serde_json::Value>().await else {
        return false;
    };
    models_response_ready(&body)
}

fn drain_sse_lines(
    buf: &mut Vec<u8>,
    chunk: &[u8],
    max_bytes: usize,
) -> std::result::Result<Vec<String>, String> {
    if buf.len().saturating_add(chunk.len()) > max_bytes {
        return Err("Warm chat server SSE line exceeded safety limit.".to_string());
    }
    buf.extend_from_slice(chunk);
    let mut lines = Vec::new();
    while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
        let mut line_bytes: Vec<u8> = buf.drain(..=pos).collect();
        line_bytes.pop(); // remove b'\n'
        if line_bytes.last() == Some(&b'\r') {
            line_bytes.pop();
        }
        lines.push(String::from_utf8_lossy(&line_bytes).into_owned());
    }
    Ok(lines)
}

/// One turn of the conversation so far.
#[derive(Debug, Deserialize, Clone, Default)]
pub struct ChatTurn {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

/// A parsed tool invocation emitted by the chat model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
    /// Single-use backend approval token bound to `(name, arguments)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval_token: Option<String>,
}

/// What a finished generation measured.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Metrics {
    pub session_id: String,
    pub generated_tokens: usize,
    pub total_ms: f64,
    pub ttft_ms: Option<f64>,
    pub tok_per_sec: Option<f64>,
    pub response_text: String,
    pub thinking: Option<String>,
    pub truncated_thinking: bool,
    /// Ended by Stop, not by the model.
    pub stopped: bool,
    /// Tool invocations parsed from the reply when built-in tools are enabled.
    pub tool_calls: Vec<ParsedToolCall>,
}

/// New text of a reply: the model's reasoning and its answer, apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Piece<'a> {
    pub thinking: &'a str,
    pub text: &'a str,
}

/// Where a generation reports.
pub trait Sink: Send + Sync + 'static {
    fn token(&self, session_id: &str, piece: Piece<'_>);
    fn done(&self, metrics: &Metrics);
    fn failed(&self, session_id: &str, message: &str);
}

enum LiveSlot {
    /// Registered before spawning begins; if `cancel()` runs during that
    /// window, `cancelled` is set so `start()` immediately stops the reply.
    Starting { cancelled: bool },
    /// One-shot `pmetal infer` job.
    RunningJob(JobId),
    /// Active SSE stream against the warm `pmetal serve` instance.
    RunningStream(tokio::sync::watch::Sender<bool>),
}

/// Model-loading configuration that defines warm server compatibility.
/// Any change here triggers a clean restart of the supervised `pmetal serve`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct WarmServerKey {
    model: String,
    lora: Option<String>,
    fp8: bool,
    kv_quant: Option<u8>,
    kv_k_bits: Option<u8>,
    kv_v_bits: Option<u8>,
    no_kv_quant: bool,
    kv_group_size: usize,
    kv_turboquant: bool,
    kv_turboquant_preset: Option<String>,
    ane: bool,
    ane_max_seq_len: usize,
    draft_model: Option<String>,
    mtp: bool,
    mtp_model: Option<String>,
    draft_tokens: Option<usize>,
    pld: bool,
    experts_dir: Option<String>,
    ple_model: Option<String>,
    ple_offload: String,
    moe_top_k: Option<usize>,
    moe_norm_rescale: bool,
    loop_layers: Option<String>,
    adaptive_verify: bool,
}

impl WarmServerKey {
    fn from_spec(spec: &InferSpec) -> Self {
        let norm_path = |opt: &Option<String>| {
            opt.as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(canonical_if_local)
        };
        let draft_model = norm_path(&spec.draft_model);
        let draft_tokens = (spec.mtp || draft_model.is_some() || spec.pld)
            .then_some(spec.mtp_draft_tokens)
            .filter(|&n| n > 0);
        Self {
            model: canonical_if_local(spec.model.trim()),
            lora: norm_path(&spec.lora),
            fp8: spec.fp8,
            kv_quant: spec.kv_quant,
            kv_k_bits: spec.kv_k_bits,
            kv_v_bits: spec.kv_v_bits,
            no_kv_quant: spec.no_kv_quant,
            kv_group_size: spec.kv_group_size,
            kv_turboquant: spec.kv_turboquant,
            kv_turboquant_preset: spec.kv_turboquant_preset.clone(),
            ane: spec.backend == "ane",
            ane_max_seq_len: spec.ane_max_seq_len,
            draft_model,
            mtp: spec.mtp,
            mtp_model: norm_path(&spec.mtp_model),
            draft_tokens,
            pld: spec.pld,
            experts_dir: norm_path(&spec.experts_dir),
            ple_model: norm_path(&spec.ple_model),
            ple_offload: spec.ple_offload.clone(),
            moe_top_k: spec.moe_top_k,
            moe_norm_rescale: spec.moe_norm_rescale,
            loop_layers: spec.loop_layers.clone(),
            adaptive_verify: spec.adaptive_verify,
        }
    }

    fn to_serve_spec(&self, port: u16) -> ServeSpec {
        let defaults = ServeSpec::default();
        ServeSpec {
            model: self.model.clone(),
            host: "127.0.0.1".to_string(),
            port,
            lora: self.lora.clone(),
            fp8: self.fp8,
            kv_quant: self.kv_quant,
            kv_k_bits: self.kv_k_bits,
            kv_v_bits: self.kv_v_bits,
            no_kv_quant: self.no_kv_quant,
            kv_group_size: self.kv_group_size,
            kv_turboquant: self.kv_turboquant,
            kv_turboquant_preset: self.kv_turboquant_preset.clone(),
            ane: self.ane,
            ane_max_seq_len: self.ane_max_seq_len,
            draft_model: self.draft_model.clone(),
            mtp: self.mtp,
            mtp_model: self.mtp_model.clone(),
            draft_tokens: self.draft_tokens,
            pld: self.pld,
            experts_dir: self.experts_dir.clone(),
            ple_model: self.ple_model.clone(),
            ple_offload: self.ple_offload.clone(),
            moe_top_k: self.moe_top_k,
            moe_norm_rescale: self.moe_norm_rescale,
            loop_layers: self.loop_layers.clone(),
            adaptive_verify: self.adaptive_verify,
            ..defaults
        }
    }
}

struct WarmServer {
    key: WarmServerKey,
    job_id: JobId,
    port: u16,
    api_key: SecretString,
    client: reqwest::Client,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChatBackend {
    WarmServe,
    #[cfg(test)]
    OneShotInfer,
}

struct Shared {
    supervisor: Supervisor,
    /// `Err` when no `pmetal` could be found: the reason, shown on start.
    binary: std::result::Result<PathBuf, String>,
    /// Live replies: session id -> active job or HTTP stream cancel handle.
    live: Mutex<HashMap<String, LiveSlot>>,
    /// Persistent supervised `pmetal serve` instance reused across chat turns.
    warm: tokio::sync::Mutex<Option<WarmServer>>,
    /// Backend approval gate for tool calls emitted by the model.
    tool_approvals: Arc<ToolApprovals>,
    backend: ChatBackend,
    ready_timeout: Duration,
}

/// The generations in progress (plus the optional persistent warm server).
#[derive(Clone)]
pub struct Chat {
    shared: Arc<Shared>,
}

impl Chat {
    /// A chat backed by a persistent warm supervised `pmetal serve`.
    #[cfg(test)]
    pub fn new(binary: std::result::Result<PathBuf, String>) -> Self {
        Self::new_with_approvals(binary, Arc::new(ToolApprovals::default()))
    }

    pub fn new_with_approvals(
        binary: std::result::Result<PathBuf, String>,
        tool_approvals: Arc<ToolApprovals>,
    ) -> Self {
        Self::build(binary, tool_approvals, ChatBackend::WarmServe)
    }

    #[cfg(test)]
    pub fn new_oneshot(binary: std::result::Result<PathBuf, String>) -> Self {
        Self::build(
            binary,
            Arc::new(ToolApprovals::default()),
            ChatBackend::OneShotInfer,
        )
    }

    fn build(
        binary: std::result::Result<PathBuf, String>,
        tool_approvals: Arc<ToolApprovals>,
        backend: ChatBackend,
    ) -> Self {
        let supervisor = Supervisor::new(
            binary.clone().unwrap_or_else(|_| PathBuf::from("pmetal")),
            Limits {
                max_running: MAX_REPLIES,
                max_finished: 2,
                ..Limits::default()
            },
        );
        Self {
            shared: Arc::new(Shared {
                supervisor,
                binary,
                live: Mutex::new(HashMap::new()),
                warm: tokio::sync::Mutex::new(None),
                tool_approvals,
                backend,
                ready_timeout: WARM_SERVE_READY_TIMEOUT,
            }),
        }
    }

    /// Underlying process supervisor (used by the panic hook to avoid orphaning
    /// running `pmetal serve` / `pmetal infer` child processes on panic).
    pub fn supervisor(&self) -> &Supervisor {
        &self.shared.supervisor
    }

    fn begin(&self, id: &str) -> Result<()> {
        let valid = !id.is_empty()
            && id.len() <= 64
            && id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        if !valid {
            return Err(AppError::new(
                "The chat session id is not valid. Reload the window and try again.",
            ));
        }
        let mut live = locked(&self.shared.live);
        if live.contains_key(id) {
            return Err(AppError::new("That chat session is already generating."));
        }
        live.insert(id.to_string(), LiveSlot::Starting { cancelled: false });
        Ok(())
    }

    fn end(&self, id: &str) {
        locked(&self.shared.live).remove(id);
    }

    /// Ask one generation, or with `None` every generation, to stop.
    /// For warm-serve replies this cancels only the HTTP stream so the loaded
    /// model remains warm in memory for the next turn.
    pub fn cancel(&self, id: Option<&str>) {
        let mut jobs = Vec::new();
        let mut streams = Vec::new();
        {
            let mut live = locked(&self.shared.live);
            for (key, slot) in live.iter_mut() {
                if id.is_some_and(|want| want != key.as_str()) {
                    continue;
                }
                match slot {
                    LiveSlot::Starting { cancelled } => *cancelled = true,
                    LiveSlot::RunningJob(job) => jobs.push(job.clone()),
                    LiveSlot::RunningStream(tx) => streams.push(tx.clone()),
                }
            }
        }
        for tx in streams {
            let _ = tx.send(true);
        }
        for job in jobs {
            let _ = self.shared.supervisor.stop(&job);
        }
    }

    /// Stop every active reply and the warm supervised server, waiting for exit.
    pub async fn shutdown(&self) {
        let mut warm = self.shared.warm.lock().await;
        if let Some(server) = warm.take() {
            let _ = self.shared.supervisor.stop(&server.job_id);
        }
        drop(warm);
        self.shared.supervisor.shutdown().await;
    }

    #[cfg(test)]
    pub fn active(&self) -> usize {
        locked(&self.shared.live).len()
    }

    #[cfg(test)]
    pub async fn warm_server_port(&self) -> Option<u16> {
        self.shared.warm.lock().await.as_ref().map(|s| s.port)
    }

    /// Attach backend-issued, single-use approval tokens to parsed tool calls.
    fn issue_tool_approvals(&self, calls: &mut [ParsedToolCall]) {
        for call in calls.iter_mut() {
            let args_value = serde_json::from_str::<serde_json::Value>(&call.arguments)
                .unwrap_or_else(|_| serde_json::Value::Object(serde_json::Map::new()));
            let token = self.shared.tool_approvals.issue(&call.name, &args_value);
            call.approval_token = Some(token);
        }
    }

    /// Ensure the persistent warm `pmetal serve` matches `key` and is healthy.
    async fn ensure_warm_server(
        &self,
        key: WarmServerKey,
        hf_token: Option<&SecretString>,
    ) -> Result<(u16, SecretString, reqwest::Client)> {
        let mut guard = self.shared.warm.lock().await;
        if let Some(existing) = guard.as_ref() {
            let alive = self
                .shared
                .supervisor
                .summary(&existing.job_id)
                .is_ok_and(|s| s.status.is_active());
            if alive && existing.key == key {
                return Ok((
                    existing.port,
                    existing.api_key.clone(),
                    existing.client.clone(),
                ));
            }
        }

        // Stop any stale or mismatched warm server before spawning the replacement.
        if let Some(old) = guard.take() {
            let _ = self.shared.supervisor.stop(&old.job_id);
            let deadline = Instant::now() + Duration::from_secs(10);
            while Instant::now() < deadline {
                let active = self
                    .shared
                    .supervisor
                    .summary(&old.job_id)
                    .is_ok_and(|s| s.status.is_active());
                if !active {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            let _ = self.shared.supervisor.forget(&old.job_id);
        }

        let port = pick_ephemeral_port()?;
        let api_key = SecretString::new(uuid::Uuid::new_v4().simple().to_string());
        let mut serve_spec = key.to_serve_spec(port);
        serve_spec.normalize().map_err(|errors| {
            AppError::new(
                errors
                    .iter()
                    .map(|e| format!("{}: {}", e.field, e.message))
                    .collect::<Vec<_>>()
                    .join("; "),
            )
        })?;
        let plan = LaunchPlan::for_spec(&serve_spec, &LaunchOptions::default())
            .map_err(|e| AppError::new(e.to_string()))?;
        let mut env = vec![(
            "PMETAL_API_KEY".to_string(),
            api_key.expose_secret().to_string(),
        )];
        if let Some(t) = hf_token {
            env.push(("HF_TOKEN".to_string(), t.expose_secret().to_string()));
        }
        let job_id = self
            .shared
            .supervisor
            .spawn(plan.into_request_with_env(env))
            .map_err(|e| AppError::new(format!("Could not start warm `pmetal serve`: {e}")))?;

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .build()
            .map_err(|e| AppError::new(format!("Could not build HTTP client: {e}")))?;

        let deadline = Instant::now() + self.shared.ready_timeout;
        loop {
            if let Ok(summary) = self.shared.supervisor.summary(&job_id)
                && !summary.status.is_active()
            {
                let detail = match summary.status {
                    ProcessStatus::Failed { error, .. } if !error.trim().is_empty() => error,
                    _ => self
                        .shared
                        .supervisor
                        .logs(&job_id, 40, None)
                        .ok()
                        .map(|p| {
                            p.entries
                                .iter()
                                .map(|l| l.text.as_str())
                                .collect::<Vec<_>>()
                                .join("\n")
                        })
                        .unwrap_or_default(),
                };
                let _ = self.shared.supervisor.forget(&job_id);
                return Err(AppError::new(if detail.trim().is_empty() {
                    "Warm `pmetal serve` exited before becoming ready.".to_string()
                } else {
                    format!("Warm `pmetal serve` failed to start: {}", detail.trim())
                }));
            }

            if warm_server_ready(&client, port, &api_key).await {
                break;
            }

            if Instant::now() >= deadline {
                let _ = self.shared.supervisor.stop(&job_id);
                return Err(AppError::new(format!(
                    "Warm `pmetal serve` did not become ready within {}s.",
                    self.shared.ready_timeout.as_secs()
                )));
            }
            tokio::time::sleep(WARM_SERVE_POLL_INTERVAL).await;
        }

        let server = WarmServer {
            key,
            job_id,
            port,
            api_key: api_key.clone(),
            client: client.clone(),
        };
        *guard = Some(server);
        Ok((port, api_key, client))
    }

    /// Start generating a reply for session `session_id`. Tokens, completion,
    /// and failures arrive through `sink`, tagged with `session_id`.
    pub async fn start(
        &self,
        mut spec: InferSpec,
        history: Vec<ChatTurn>,
        token: Option<SecretString>,
        sink: Arc<dyn Sink>,
        session_id: String,
        enabled_tools: Option<Vec<String>>,
    ) -> Result<()> {
        if spec.model.trim().is_empty() {
            return Err(AppError::new("Choose a model to chat with."));
        }
        if let Err(reason) = &self.shared.binary {
            return Err(AppError::new(reason.clone()));
        }
        // Scrub CLI-only file-writing / diagnostic options so the chat IPC
        // endpoint cannot write arbitrary files outside the GUI sandbox.
        spec.profile_layers = false;
        spec.profile_output = None;
        spec.benchmark = false;
        spec.json = false;
        spec.tools = None;

        // Canonicalize and validate EVERY path field (including `model` and
        // `ple_model`) to block symlink escapes into protected locations.
        validate_chat_paths(&spec)?;

        let allowed_tools = normalize_enabled_tools(enabled_tools)?;

        let mut conversation = Vec::with_capacity(history.len() + 2);
        if let Some(system) = spec.system.take().filter(|s| !s.trim().is_empty()) {
            conversation.push(ChatMessage::new("system", system));
        }
        let prompt = std::mem::take(&mut spec.prompt);
        conversation.extend(history.into_iter().map(|t| {
            let mut msg = ChatMessage::new(t.role, t.content);
            msg.reasoning_content = t.reasoning_content;
            msg.tool_calls = t.tool_calls;
            msg.tool_call_id = t.tool_call_id;
            msg
        }));
        if !prompt.trim().is_empty() {
            conversation.push(ChatMessage::new("user", prompt));
        }
        let text = serde_json::to_string(&conversation)
            .map_err(|e| AppError::new(format!("The conversation could not be written: {e}")))?;
        parse_messages(&text)
            .map_err(|e| AppError::new(format!("The conversation cannot be sent: {e}")))?;

        let has_media = !spec.image.is_empty() || !spec.video.is_empty();
        let use_warm = self.shared.backend == ChatBackend::WarmServe && !has_media;

        if use_warm {
            self.start_warm_serve(spec, conversation, allowed_tools, token, sink, session_id)
                .await
        } else {
            self.start_oneshot_infer(spec, text, allowed_tools, token, sink, session_id)
                .await
        }
    }

    async fn start_warm_serve(
        &self,
        spec: InferSpec,
        conversation: Vec<ChatMessage>,
        allowed_tools: Vec<String>,
        token: Option<SecretString>,
        sink: Arc<dyn Sink>,
        session_id: String,
    ) -> Result<()> {
        let key = WarmServerKey::from_spec(&spec);
        self.begin(&session_id)?;

        let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let cancelled_early = {
            let mut live = locked(&self.shared.live);
            let was_cancelled = matches!(
                live.get(&session_id),
                Some(LiveSlot::Starting { cancelled: true })
            );
            live.insert(session_id.clone(), LiveSlot::RunningStream(cancel_tx));
            was_cancelled
        };
        if cancelled_early {
            self.end(&session_id);
            sink.done(&Metrics {
                session_id,
                generated_tokens: 0,
                total_ms: 0.0,
                ttft_ms: None,
                tok_per_sec: None,
                response_text: String::new(),
                thinking: None,
                truncated_thinking: false,
                stopped: true,
                tool_calls: Vec::new(),
            });
            return Ok(());
        }

        let chat = self.clone();
        tokio::spawn(async move {
            let outcome = chat
                .run_warm_turn(
                    key,
                    spec,
                    conversation,
                    &allowed_tools,
                    token.as_ref(),
                    &session_id,
                    cancel_rx,
                    &*sink,
                )
                .await;
            chat.end(&session_id);
            match outcome {
                Ok(mut metrics) => {
                    chat.issue_tool_approvals(&mut metrics.tool_calls);
                    sink.done(&metrics);
                }
                Err(message) => sink.failed(&session_id, &message),
            }
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_warm_turn(
        &self,
        key: WarmServerKey,
        spec: InferSpec,
        conversation: Vec<ChatMessage>,
        allowed_tools: &[String],
        token: Option<&SecretString>,
        session_id: &str,
        mut cancel_rx: tokio::sync::watch::Receiver<bool>,
        sink: &dyn Sink,
    ) -> std::result::Result<Metrics, String> {
        let (port, api_key, client) = tokio::select! {
            res = self.ensure_warm_server(key, token) => res.map_err(|e| e.to_string())?,
            _ = wait_cancelled(&mut cancel_rx) => {
                return Ok(Metrics {
                    session_id: session_id.to_string(),
                    generated_tokens: 0,
                    total_ms: 0.0,
                    ttft_ms: None,
                    tok_per_sec: None,
                    response_text: String::new(),
                    thinking: None,
                    truncated_thinking: false,
                    stopped: true,
                    tool_calls: Vec::new(),
                });
            }
        };

        let body = build_chat_completion_body(&spec, &conversation, allowed_tools)?;
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let started_at = Instant::now();
        let mut resp = tokio::select! {
            res = client
                .post(&url)
                .bearer_auth(api_key.expose_secret())
                .json(&body)
                .send() => res.map_err(|e| format!("Could not reach warm chat server: {e}"))?,
            _ = wait_cancelled(&mut cancel_rx) => {
                return Ok(Metrics {
                    session_id: session_id.to_string(),
                    generated_tokens: 0,
                    total_ms: started_at.elapsed().as_secs_f64() * 1000.0,
                    ttft_ms: None,
                    tok_per_sec: None,
                    response_text: String::new(),
                    thinking: None,
                    truncated_thinking: false,
                    stopped: true,
                    tool_calls: Vec::new(),
                });
            }
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            return Err(format!(
                "Warm chat server returned HTTP {status}: {}",
                err_body.trim()
            ));
        }

        let mut sse_buf: Vec<u8> = Vec::new();
        let mut raw_text = String::new();
        let mut explicit_thinking = String::new();
        let mut sent = Sent::default();
        let mut ttft_ms: Option<f64> = None;
        let mut first_token_at: Option<Instant> = None;
        let mut usage_completion_tokens: Option<usize> = None;
        let mut chunk_token_estimate: usize = 0;
        let mut tool_acc: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut stopped = false;
        let mut done_seen = false;

        while !done_seen {
            let chunk = tokio::select! {
                res = resp.chunk() => match res {
                    Ok(Some(bytes)) => bytes,
                    Ok(None) => break,
                    Err(e) => return Err(format!("Stream interrupted: {e}")),
                },
                _ = wait_cancelled(&mut cancel_rx) => {
                    stopped = true;
                    break;
                }
            };
            let lines = drain_sse_lines(&mut sse_buf, &chunk, MAX_SSE_LINE_BYTES * 2)?;
            for line in lines {
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    done_seen = true;
                    break;
                }
                let Ok(val) = serde_json::from_str::<serde_json::Value>(data) else {
                    continue;
                };
                if let Some(comp) = val
                    .get("usage")
                    .and_then(|u| u.get("completion_tokens"))
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                {
                    usage_completion_tokens = Some(comp);
                }
                if let Some(delta) = val
                    .get("choices")
                    .and_then(serde_json::Value::as_array)
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("delta"))
                {
                    let mut got_piece = false;
                    let mut thinking_piece = String::new();
                    let mut text_piece = String::new();

                    if let Some(r) = delta
                        .get("reasoning_content")
                        .and_then(serde_json::Value::as_str)
                        && !r.is_empty()
                    {
                        if explicit_thinking.len() < MAX_REPLY_BYTES {
                            explicit_thinking.push_str(r);
                        }
                        thinking_piece.push_str(r);
                        got_piece = true;
                    }
                    if let Some(c) = delta.get("content").and_then(serde_json::Value::as_str)
                        && !c.is_empty()
                    {
                        if raw_text.len() < MAX_REPLY_BYTES {
                            raw_text.push_str(c);
                        }
                        if explicit_thinking.is_empty() {
                            sent.advance(&raw_text, session_id, sink);
                        } else {
                            text_piece.push_str(c);
                        }
                        got_piece = true;
                    }
                    if !thinking_piece.is_empty() || !text_piece.is_empty() {
                        sink.token(
                            session_id,
                            Piece {
                                thinking: &thinking_piece,
                                text: &text_piece,
                            },
                        );
                    }
                    if let Some(tcs) = delta
                        .get("tool_calls")
                        .and_then(serde_json::Value::as_array)
                    {
                        for tc in tcs {
                            let idx = tc
                                .get("index")
                                .and_then(serde_json::Value::as_u64)
                                .unwrap_or(0) as usize;
                            let entry = tool_acc.entry(idx).or_default();
                            if let Some(id) = tc.get("id").and_then(serde_json::Value::as_str)
                                && !id.is_empty()
                            {
                                entry.0 = id.to_string();
                            }
                            if let Some(func) = tc.get("function") {
                                if let Some(name) =
                                    func.get("name").and_then(serde_json::Value::as_str)
                                    && !name.is_empty()
                                {
                                    entry.1 = name.to_string();
                                }
                                if let Some(args) =
                                    func.get("arguments").and_then(serde_json::Value::as_str)
                                {
                                    entry.2.push_str(args);
                                }
                            }
                        }
                    }
                    if got_piece {
                        chunk_token_estimate += 1;
                        if first_token_at.is_none() {
                            let now = Instant::now();
                            first_token_at = Some(now);
                            ttft_ms = Some((now - started_at).as_secs_f64() * 1000.0);
                        }
                    }
                }
            }
        }

        let total_ms = started_at.elapsed().as_secs_f64() * 1000.0;
        let generated_tokens = usage_completion_tokens.unwrap_or(chunk_token_estimate);
        let tok_per_sec = first_token_at.and_then(|ft| {
            let gen_secs = (Instant::now() - ft).as_secs_f64();
            if gen_secs > 0.001 && generated_tokens > 1 {
                Some((generated_tokens - 1) as f64 / gen_secs)
            } else {
                None
            }
        });

        let (thinking, raw_answer) = if !explicit_thinking.is_empty() {
            (
                Some(explicit_thinking.trim().to_string()),
                raw_text.trim().to_string(),
            )
        } else {
            let (t, a) = split_reasoning(&raw_text);
            (t.map(|s| s.trim().to_string()), a.trim().to_string())
        };

        let mut tool_calls: Vec<ParsedToolCall> = tool_acc
            .into_values()
            .filter(|(_, name, _)| allowed_tools.iter().any(|a| a == name))
            .enumerate()
            .map(|(i, (id, name, arguments))| ParsedToolCall {
                id: if id.is_empty() {
                    format!("call_{}", i + 1)
                } else {
                    id
                },
                name,
                arguments: if arguments.trim().is_empty() {
                    "{}".to_string()
                } else {
                    arguments
                },
                approval_token: None,
            })
            .collect();

        let answer = if tool_calls.is_empty() {
            let (cleaned, parsed) = extract_tool_calls(&raw_answer, allowed_tools);
            tool_calls = parsed;
            cleaned
        } else {
            raw_answer
        };

        Ok(Metrics {
            session_id: session_id.to_string(),
            generated_tokens,
            total_ms,
            ttft_ms,
            tok_per_sec,
            truncated_thinking: !stopped
                && thinking.is_some()
                && answer.is_empty()
                && tool_calls.is_empty(),
            response_text: answer,
            thinking,
            stopped,
            tool_calls,
        })
    }

    async fn start_oneshot_infer(
        &self,
        mut spec: InferSpec,
        conversation_json: String,
        allowed_tools: Vec<String>,
        token: Option<SecretString>,
        sink: Arc<dyn Sink>,
        session_id: String,
    ) -> Result<()> {
        let tools_file = if allowed_tools.is_empty() {
            None
        } else {
            let defs_json = build_builtin_tools_json(&allowed_tools)?;
            let file = tempfile::Builder::new()
                .prefix("pmetal-tools-")
                .suffix(".json")
                .tempfile()
                .and_then(|mut f| {
                    use std::io::Write;
                    f.write_all(defs_json.as_bytes())?;
                    f.flush()?;
                    Ok(f)
                })
                .map_err(|e| AppError::new(format!("Could not write tool definitions: {e}")))?;
            spec.tools = Some(file.path().display().to_string());
            Some(file)
        };

        let file = tempfile::Builder::new()
            .prefix("pmetal-chat-")
            .suffix(".json")
            .tempfile()
            .and_then(|mut file| {
                use std::io::Write;
                file.write_all(conversation_json.as_bytes())?;
                file.flush()?;
                Ok(file)
            })
            .map_err(|e| AppError::new(format!("The conversation could not be saved: {e}")))?;
        spec.messages_file = Some(file.path().display().to_string());
        spec.normalize().map_err(|errors| {
            AppError::new(
                errors
                    .iter()
                    .map(|e| format!("{}: {}", e.field, e.message))
                    .collect::<Vec<_>>()
                    .join("; "),
            )
        })?;
        let plan = LaunchPlan::for_spec(
            &spec,
            &LaunchOptions {
                deltas: true,
                ..LaunchOptions::default()
            },
        )
        .map_err(|e| AppError::new(e.to_string()))?;

        self.begin(&session_id)?;
        let events = self.shared.supervisor.subscribe();
        let env = token
            .map(|t| vec![("HF_TOKEN".to_string(), t.expose_secret().to_string())])
            .unwrap_or_default();
        let job = match self
            .shared
            .supervisor
            .spawn(plan.into_request_with_env(env))
        {
            Ok(job) => job,
            Err(e) => {
                self.end(&session_id);
                return Err(AppError::new(match e {
                    SupervisorError::TooManyRunning { .. } => {
                        "Replies are already being generated. Stop one, or wait for it to finish."
                            .to_string()
                    }
                    other => format!("Could not start `pmetal infer`: {other}"),
                }));
            }
        };
        let cancelled_during_start = {
            let mut live = locked(&self.shared.live);
            let was_cancelled = matches!(
                live.get(&session_id),
                Some(LiveSlot::Starting { cancelled: true })
            );
            live.insert(session_id.clone(), LiveSlot::RunningJob(job.clone()));
            was_cancelled
        };
        if cancelled_during_start {
            let _ = self.shared.supervisor.stop(&job);
        }

        let chat = self.clone();
        tokio::spawn(async move {
            let (_file, _tools_file) = (file, tools_file);
            let outcome = follow(
                &chat.shared.supervisor,
                events,
                &job,
                &session_id,
                &allowed_tools,
                &*sink,
            )
            .await;
            chat.end(&session_id);
            match outcome {
                Ok(mut metrics) => {
                    chat.issue_tool_approvals(&mut metrics.tool_calls);
                    sink.done(&metrics);
                }
                Err(message) => sink.failed(&session_id, &message),
            }
        });
        Ok(())
    }
}

async fn wait_cancelled(rx: &mut tokio::sync::watch::Receiver<bool>) {
    while !*rx.borrow() {
        if rx.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

fn pick_ephemeral_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| AppError::new(format!("Could not bind local chat port: {e}")))?;
    let port = listener
        .local_addr()
        .map_err(|e| AppError::new(format!("Could not read local chat port: {e}")))?
        .port();
    Ok(port)
}

fn canonical_if_local(raw: &str) -> String {
    let expanded = pmetal::core::paths::expand_home(raw);
    if expanded.is_absolute() || expanded.exists() || std::fs::symlink_metadata(&expanded).is_ok() {
        crate::paths::really(&expanded).display().to_string()
    } else {
        raw.to_string()
    }
}

fn reject_if_protected(raw: &str, field: &str) -> Result<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let expanded = pmetal::core::paths::expand_home(trimmed);
    let has_symlink = std::fs::symlink_metadata(&expanded).is_ok();
    let looks_local = expanded.is_absolute() || expanded.exists() || has_symlink;
    if !looks_local {
        return Ok(());
    }
    let canonical = crate::paths::really(&expanded);
    if let Some(reason) =
        crate::paths::is_protected(&expanded).or_else(|| crate::paths::is_protected(&canonical))
    {
        return Err(AppError::new(format!(
            "'{trimmed}' ({field}) points into {reason} and cannot be accessed from chat."
        )));
    }
    // Also inspect raw symlink target so dangling symlinks into protected dirs fail closed.
    if let Ok(target) = std::fs::read_link(&expanded) {
        let resolved_target = if target.is_absolute() {
            target
        } else {
            expanded.parent().map(|p| p.join(&target)).unwrap_or(target)
        };
        let target_real = crate::paths::really(&resolved_target);
        if let Some(reason) = crate::paths::is_protected(&resolved_target)
            .or_else(|| crate::paths::is_protected(&target_real))
        {
            return Err(AppError::new(format!(
                "'{trimmed}' ({field}) points into {reason} and cannot be accessed from chat."
            )));
        }
    }
    Ok(())
}

fn validate_chat_paths(spec: &InferSpec) -> Result<()> {
    reject_if_protected(&spec.model, "model")?;
    for (field, opt) in [
        ("ple_model", spec.ple_model.as_deref()),
        ("lora", spec.lora.as_deref()),
        ("experts_dir", spec.experts_dir.as_deref()),
        ("draft_model", spec.draft_model.as_deref()),
        ("mtp_model", spec.mtp_model.as_deref()),
    ] {
        if let Some(path) = opt {
            reject_if_protected(path, field)?;
        }
    }
    for path in &spec.image {
        reject_if_protected(path, "image")?;
    }
    for path in &spec.video {
        reject_if_protected(path, "video")?;
    }
    Ok(())
}

fn build_chat_completion_body(
    spec: &InferSpec,
    conversation: &[ChatMessage],
    allowed_tools: &[String],
) -> std::result::Result<serde_json::Value, String> {
    let mut map = serde_json::Map::new();
    map.insert(
        "model".into(),
        serde_json::Value::String(spec.model.clone()),
    );
    map.insert(
        "messages".into(),
        serde_json::to_value(conversation).map_err(|e| e.to_string())?,
    );
    map.insert("stream".into(), serde_json::Value::Bool(true));
    map.insert(
        "stream_options".into(),
        serde_json::json!({ "include_usage": true }),
    );
    map.insert("max_tokens".into(), serde_json::json!(spec.max_tokens));
    if let Some(t) = spec.temperature {
        map.insert("temperature".into(), serde_json::json!(t));
    }
    if let Some(k) = spec.top_k {
        map.insert("top_k".into(), serde_json::json!(k));
    }
    if let Some(p) = spec.top_p {
        map.insert("top_p".into(), serde_json::json!(p));
    }
    if let Some(mp) = spec.min_p {
        map.insert("min_p".into(), serde_json::json!(mp));
    }
    if let Some(rp) = spec.repetition_penalty {
        map.insert("repetition_penalty".into(), serde_json::json!(rp));
    }
    if let Some(fp) = spec.frequency_penalty {
        map.insert("frequency_penalty".into(), serde_json::json!(fp));
    }
    if let Some(pp) = spec.presence_penalty {
        map.insert("presence_penalty".into(), serde_json::json!(pp));
    }
    if let Some(seed) = spec.seed {
        map.insert("seed".into(), serde_json::json!(seed));
    }
    if let Some(ref effort) = spec.reasoning_effort
        && !effort.trim().is_empty()
    {
        map.insert("reasoning_effort".into(), serde_json::json!(effort.trim()));
    }
    if spec.no_thinking {
        map.insert(
            "chat_template_kwargs".into(),
            serde_json::json!({ "enable_thinking": false }),
        );
    } else if let Some(ref raw_kwargs) = spec.chat_template_kwargs
        && !raw_kwargs.trim().is_empty()
        && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(raw_kwargs)
    {
        map.insert("chat_template_kwargs".into(), parsed);
    }
    if !allowed_tools.is_empty() {
        let defs = build_builtin_tools_value(allowed_tools);
        map.insert("tools".into(), serde_json::Value::Array(defs));
    }
    Ok(serde_json::Value::Object(map))
}

fn normalize_enabled_tools(enabled: Option<Vec<String>>) -> Result<Vec<String>> {
    let Some(list) = enabled else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for raw in list {
        let name = raw.trim().to_owned();
        if name.is_empty() {
            continue;
        }
        if !matches!(name.as_str(), "python" | "bash" | "web_search") {
            return Err(AppError::new(format!(
                "Unsupported chat tool `{name}`. Only python, bash, and web_search are available."
            )));
        }
        if !out.contains(&name) {
            out.push(name);
        }
    }
    Ok(out)
}

fn build_builtin_tools_value(enabled: &[String]) -> Vec<serde_json::Value> {
    let mut defs = Vec::with_capacity(enabled.len());
    for name in enabled {
        let def = match name.as_str() {
            "python" => serde_json::json!({
                "type": "function",
                "function": {
                    "name": "python",
                    "description": "Execute Python 3 code in an isolated macOS Seatbelt sandbox and return stdout/stderr.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {
                                "type": "string",
                                "description": "Python 3 source code to run."
                            }
                        },
                        "required": ["code"]
                    }
                }
            }),
            "bash" => serde_json::json!({
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Execute a Bash shell command in an isolated macOS Seatbelt sandbox without network access.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "Shell command to execute inside the scratch sandbox."
                            }
                        },
                        "required": ["command"]
                    }
                }
            }),
            "web_search" => serde_json::json!({
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the public web privately and return cited snippets and page excerpts.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query keywords."
                            }
                        },
                        "required": ["query"]
                    }
                }
            }),
            _ => continue,
        };
        defs.push(def);
    }
    defs
}

fn build_builtin_tools_json(enabled: &[String]) -> Result<String> {
    serde_json::to_string(&build_builtin_tools_value(enabled))
        .map_err(|e| AppError::new(format!("Could not serialize tool definitions: {e}")))
}

fn normalize_llm_json_light(input: &str) -> String {
    let trimmed = input.trim();
    let stripped = if let Some(rest) = trimmed.strip_prefix("```") {
        let after = rest.find('\n').map_or(rest, |i| &rest[i + 1..]);
        after.trim_end().strip_suffix("```").unwrap_or(after).trim()
    } else {
        trimmed
    };
    let mut out = String::with_capacity(stripped.len() + 8);
    let mut in_string: Option<char> = None;
    let mut escaped = false;
    let mut stack: Vec<char> = Vec::new();
    let mut prev_outside: Option<char> = None;
    let mut chars = stripped.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if let Some(quote) = in_string {
            if escaped {
                out.push(ch);
                escaped = false;
            } else if ch == '\\' {
                out.push(ch);
                escaped = true;
            } else if ch == quote {
                out.push('"');
                in_string = None;
                prev_outside = Some('"');
            } else if ch == '\n' {
                out.push_str("\\n");
            } else if ch == '\r' {
                out.push_str("\\r");
            } else if quote == '\'' && ch == '"' {
                out.push_str("\\\"");
            } else {
                out.push(ch);
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            in_string = Some(ch);
            out.push('"');
            prev_outside = None;
            continue;
        }
        let boundary = prev_outside.is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if boundary {
            let rest = &stripped[idx..];
            let rep = if rest.starts_with("True")
                && rest[4..]
                    .chars()
                    .next()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
            {
                Some(("True", "true"))
            } else if rest.starts_with("False")
                && rest[5..]
                    .chars()
                    .next()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
            {
                Some(("False", "false"))
            } else if rest.starts_with("None")
                && rest[4..]
                    .chars()
                    .next()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
            {
                Some(("None", "null"))
            } else {
                None
            };
            if let Some((src, dst)) = rep {
                out.push_str(dst);
                for _ in 1..src.len() {
                    chars.next();
                }
                prev_outside = dst.chars().last();
                continue;
            }
        }
        if ch == ',' && stripped[idx + 1..].trim_start().starts_with(['}', ']']) {
            continue;
        }
        match ch {
            '{' => stack.push('}'),
            '[' => stack.push(']'),
            '}' | ']' if stack.last() == Some(&ch) => {
                stack.pop();
            }
            _ => {}
        }
        out.push(ch);
        prev_outside = Some(ch);
    }
    if in_string.is_some() {
        if escaped {
            out.pop();
        }
        out.push('"');
    }
    while let Some(c) = stack.pop() {
        out.push(c);
    }
    out
}

fn parse_repaired_json(raw: &str) -> Option<serde_json::Value> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return Some(v);
    }
    let repaired = normalize_llm_json_light(trimmed);
    serde_json::from_str::<serde_json::Value>(&repaired).ok()
}

fn call_from_json_value(val: &serde_json::Value, allowed: &[String]) -> Option<(String, String)> {
    let obj = val.as_object()?;
    let inner = obj
        .get("function")
        .and_then(serde_json::Value::as_object)
        .unwrap_or(obj);
    let name = inner.get("name")?.as_str()?.trim();
    if !allowed.iter().any(|a| a == name) {
        return None;
    }
    let args = inner
        .get("arguments")
        .or_else(|| inner.get("parameters"))
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let args_str = match args {
        serde_json::Value::Object(_) => serde_json::to_string(&args).ok()?,
        serde_json::Value::Null => "{}".to_owned(),
        serde_json::Value::String(s) => match parse_repaired_json(&s)? {
            o @ serde_json::Value::Object(_) => serde_json::to_string(&o).ok()?,
            _ => return None,
        },
        _ => return None,
    };
    Some((name.to_owned(), args_str))
}

fn parse_qwen_xml_body(body: &str, allowed: &[String]) -> Option<(String, String)> {
    let rest = body.trim().strip_prefix("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    let name = name.trim();
    if !allowed.iter().any(|a| a == name) {
        return None;
    }
    let mut map = serde_json::Map::new();
    loop {
        rest = rest.trim_start();
        let Some(after) = rest.strip_prefix("<parameter=") else {
            break;
        };
        let (param, after) = after.split_once('>')?;
        let (val, next) = match after.find("</parameter>") {
            Some(at) => (&after[..at], &after[at + "</parameter>".len()..]),
            None => {
                let end = after.find("</function>").unwrap_or(after.len());
                (&after[..end], &after[end..])
            }
        };
        let val = val.strip_prefix('\n').unwrap_or(val);
        let val = val.strip_suffix('\n').unwrap_or(val);
        map.insert(
            param.trim().to_owned(),
            serde_json::Value::String(val.to_owned()),
        );
        rest = next;
    }
    Some((
        name.to_owned(),
        serde_json::to_string(&serde_json::Value::Object(map)).ok()?,
    ))
}

/// Extract tool calls emitted in `answer` when built-in tools are enabled,
/// returning `(cleaned_text, parsed_calls)`.
pub(crate) fn extract_tool_calls(
    answer: &str,
    allowed: &[String],
) -> (String, Vec<ParsedToolCall>) {
    if allowed.is_empty() || answer.trim().is_empty() {
        return (answer.to_owned(), Vec::new());
    }
    let mut calls = Vec::new();
    let mut cleaned = String::new();
    let mut pos = 0usize;

    fn push_call(calls: &mut Vec<ParsedToolCall>, name: String, arguments: String) {
        let next_id = calls.len() + 1;
        calls.push(ParsedToolCall {
            id: format!("call_{next_id}"),
            name,
            arguments,
            approval_token: None,
        });
    }

    while let Some(rel) = answer[pos..].find("<tool_call>") {
        let start = pos + rel;
        let body_start = start + "<tool_call>".len();
        let (body, end) = match answer[body_start..].find("</tool_call>") {
            Some(e) => (
                &answer[body_start..body_start + e],
                body_start + e + "</tool_call>".len(),
            ),
            None => (&answer[body_start..], answer.len()),
        };
        let parsed = if body.trim_start().starts_with("<function=") {
            parse_qwen_xml_body(body, allowed).map(|c| vec![c])
        } else {
            parse_repaired_json(body).and_then(|v| match &v {
                serde_json::Value::Array(items) => items
                    .iter()
                    .map(|item| call_from_json_value(item, allowed))
                    .collect::<Option<Vec<_>>>(),
                _ => call_from_json_value(&v, allowed).map(|c| vec![c]),
            })
        };
        if let Some(found) = parsed {
            cleaned.push_str(&answer[pos..start]);
            for (name, arguments) in found {
                push_call(&mut calls, name, arguments);
            }
            pos = end;
        } else {
            cleaned.push_str(&answer[pos..end]);
            pos = end;
        }
    }
    if !calls.is_empty() {
        cleaned.push_str(&answer[pos..]);
        return (cleaned.trim().to_owned(), calls);
    }

    cleaned.clear();
    pos = 0;
    while let Some(rel) = answer[pos..].find("<function=") {
        let start = pos + rel;
        let end = answer[start..]
            .find("</function>")
            .map_or(answer.len(), |e| start + e + "</function>".len());
        if let Some((name, arguments)) = parse_qwen_xml_body(&answer[start..end], allowed) {
            cleaned.push_str(&answer[pos..start]);
            push_call(&mut calls, name, arguments);
            pos = end;
        } else {
            break;
        }
    }
    if !calls.is_empty() {
        cleaned.push_str(&answer[pos..]);
        return (cleaned.trim().to_owned(), calls);
    }

    let trimmed = answer
        .trim()
        .strip_prefix("<|python_tag|>")
        .or_else(|| answer.trim().strip_prefix("[TOOL_CALLS]"))
        .unwrap_or(answer.trim())
        .trim();
    if let Some(val) = parse_repaired_json(trimmed) {
        match &val {
            serde_json::Value::Array(items) => {
                let parsed: Vec<_> = items
                    .iter()
                    .filter_map(|item| call_from_json_value(item, allowed))
                    .collect();
                if !parsed.is_empty() && parsed.len() == items.len() {
                    for (name, arguments) in parsed {
                        push_call(&mut calls, name, arguments);
                    }
                    return (String::new(), calls);
                }
            }
            _ => {
                if let Some((name, arguments)) = call_from_json_value(&val, allowed) {
                    push_call(&mut calls, name, arguments);
                    return (String::new(), calls);
                }
            }
        }
    }

    (answer.to_owned(), Vec::new())
}

/// What has been sent on of a reply, so each piece goes once.
#[derive(Default)]
struct Sent {
    thinking: usize,
    text: usize,
}

impl Sent {
    fn advance(&mut self, text: &str, session: &str, sink: &dyn Sink) {
        let (thinking, answer) = split_reasoning_streaming(text);
        let thinking = thinking.unwrap_or("");
        let piece = Piece {
            thinking: thinking.get(self.thinking..).unwrap_or(""),
            text: answer.get(self.text..).unwrap_or(""),
        };
        if piece == Piece::default() {
            return;
        }
        self.thinking = self.thinking.max(thinking.len());
        self.text = self.text.max(answer.len());
        sink.token(session, piece);
    }
}

/// Read the reply of a one-shot `pmetal infer` job until it ends.
async fn follow(
    supervisor: &Supervisor,
    mut events: tokio::sync::broadcast::Receiver<pmetal_supervisor::Event>,
    job: &str,
    session: &str,
    allowed_tools: &[String],
    sink: &dyn Sink,
) -> std::result::Result<Metrics, String> {
    let mut stream = InferStream::new();
    let mut sent = Sent::default();
    let mut printed = String::new();
    let mut missed = false;
    let status = loop {
        match events.recv().await {
            Ok(event) if event.job == job => match event.kind {
                EventKind::Delta(piece) => {
                    if printed.len() < MAX_REPLY_BYTES {
                        printed.push_str(&piece);
                        let text = stream.push(&piece).to_string();
                        sent.advance(&text, session, sink);
                    }
                }
                EventKind::Exited(status) => break status,
                _ => {}
            },
            Ok(_) => {}
            Err(RecvError::Lagged(_)) => {
                missed = true;
                if let Ok(summary) = supervisor.summary(job)
                    && !summary.status.is_active()
                {
                    break summary.status;
                }
            }
            Err(RecvError::Closed) => return Err("The chat ended unexpectedly.".to_string()),
        }
    };

    if missed && let Ok(page) = supervisor.logs(job, usize::MAX, None) {
        printed = page.lines.join("\n");
    }
    let mut whole = InferStream::new();
    whole.push(&printed);
    let stats = whole.finish();
    let complete = whole.is_complete();
    let text = whole.text().to_string();

    let stopped = match status {
        ProcessStatus::Completed { .. } => false,
        ProcessStatus::Stopped => true,
        ProcessStatus::Failed { error, .. } => {
            return Err(if error.trim().is_empty() {
                "The model stopped without an answer.".to_string()
            } else {
                error
            });
        }
        other if other.is_active() => return Err("The chat did not end.".to_string()),
        other => {
            return Err(format!(
                "The chat ended with a status this version of pmetal doesn't recognise ({}).",
                other.state()
            ));
        }
    };
    let (thinking, raw_answer) = split_reasoning(&text);
    let thinking = thinking.map(|t| t.trim().to_string());
    let (answer, tool_calls) = extract_tool_calls(raw_answer.trim(), allowed_tools);
    Ok(Metrics {
        session_id: session.to_string(),
        generated_tokens: if complete { stats.tokens } else { 0 },
        total_ms: stats
            .first_token_seconds
            .map_or(0.0, |ttft| (ttft + stats.generating_seconds) * 1000.0),
        ttft_ms: stats.first_token_seconds.map(|s| s * 1000.0),
        tok_per_sec: (stats.tokens_per_second > 0.0).then_some(stats.tokens_per_second),
        truncated_thinking: !stopped
            && thinking.is_some()
            && answer.is_empty()
            && tool_calls.is_empty(),
        response_text: answer,
        thinking,
        stopped,
        tool_calls,
    })
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    fn fake_pmetal(dir: &std::path::Path, body: &str) -> PathBuf {
        let path = dir.join("pmetal");
        let script = format!(
            "#!/bin/sh\nwhile [ $# -gt 0 ]; do\n  [ \"$1\" = --messages-file ] && MESSAGES=\"$2\"\n  shift\ndone\n{body}\n"
        );
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    fn fake_serve_binary(dir: &std::path::Path, count_file: &std::path::Path) -> PathBuf {
        let path = dir.join("pmetal");
        let script = format!(
            r#"#!/usr/bin/env python3
import http.server, json, os, signal, socket, sys, time

signal.signal(signal.SIGTERM, lambda *_: os._exit(0))

args = sys.argv[1:]
port = 8080
model = "unknown"
for i, a in enumerate(args):
    if a == "--port" and i + 1 < len(args):
        port = int(args[i + 1])
    elif a == "--model" and i + 1 < len(args):
        model = args[i + 1]

with open({count_file:?}, "a") as f:
    f.write(model + "\n")

api_key = os.environ.get("PMETAL_API_KEY", "")

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{{"status":"ok"}}')
            return
        if self.path == "/v1/models":
            if api_key and self.headers.get("Authorization") != f"Bearer {{api_key}}":
                self.send_response(401)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            payload = json.dumps({{"object": "list", "data": [{{"id": model, "object": "model"}}]}}).encode()
            self.wfile.write(payload)
            return
        self.send_response(404)
        self.end_headers()
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        if api_key and self.headers.get("Authorization") != f"Bearer {{api_key}}":
            self.send_response(401)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if any("SLOW" in m.get("content", "") for m in body.get("messages", [])):
            chunk = {{"choices": [{{"delta": {{"content": "Partial"}}}}]}}
            self.wfile.write(f"data: {{json.dumps(chunk)}}\n\n".encode())
            self.wfile.flush()
            time.sleep(5)
            return
        if any("TOOL" in m.get("content", "") for m in body.get("messages", [])):
            c1 = {{"choices": [{{"delta": {{"tool_calls": [{{"index": 0, "id": "call_1", "function": {{"name": "python", "arguments": "{{\"code\": \"print(2+2)\"}}"}}}}]}}}}]}}
            self.wfile.write(f"data: {{json.dumps(c1)}}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        chunks = [
            {{"choices": [{{"delta": {{"reasoning_content": "Think "}}}}]}},
            {{"choices": [{{"delta": {{"content": f"Hello from {{model}}"}}}}]}},
            {{"choices": [], "usage": {{"completion_tokens": 4}}}},
        ]
        for c in chunks:
            self.wfile.write(f"data: {{json.dumps(c)}}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

class LocalHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    def server_bind(self):
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(self.server_address)
        self.server_address = self.socket.getsockname()
        self.server_name = "127.0.0.1"
        self.server_port = self.server_address[1]

server = LocalHTTPServer(("127.0.0.1", port), Handler)
server.serve_forever()
"#,
            count_file = count_file.display().to_string()
        );
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[derive(Default)]
    struct Recorder {
        pieces: Mutex<Vec<(String, String)>>,
        done: Mutex<Option<Metrics>>,
        failed: Mutex<Option<String>>,
        ended: tokio::sync::Notify,
    }

    impl Sink for Arc<Recorder> {
        fn token(&self, _: &str, piece: Piece<'_>) {
            locked(&self.pieces).push((piece.thinking.to_string(), piece.text.to_string()));
        }
        fn done(&self, metrics: &Metrics) {
            *locked(&self.done) = Some(metrics.clone());
            self.ended.notify_one();
        }
        fn failed(&self, _: &str, message: &str) {
            *locked(&self.failed) = Some(message.to_string());
            self.ended.notify_one();
        }
    }

    fn spec() -> InferSpec {
        InferSpec {
            model: "org/model".into(),
            prompt: "Capital of France?".into(),
            system: Some("Be brief.".into()),
            ..InferSpec::default()
        }
    }

    async fn ask(
        chat: &Chat,
        spec: InferSpec,
        history: Vec<ChatTurn>,
    ) -> (Arc<Recorder>, Result<()>) {
        let recorder = Arc::new(Recorder::default());
        let started = chat
            .start(
                spec,
                history,
                None,
                Arc::new(recorder.clone()),
                "s1".to_string(),
                None,
            )
            .await;
        (recorder, started)
    }

    async fn ended(recorder: &Recorder) {
        tokio::time::timeout(Duration::from_secs(20), recorder.ended.notified())
            .await
            .expect("the reply did not end");
    }

    const FOOTER: &str = "printf '\\n\\n---\\nModel load: 2.40s\\nGenerated 6 tokens in 0.50s (0.20s to the first token)\\nStopped by: EOS token\\nDecode: 200 tok/s (avg=5ms p50=5ms over 5 steps)\\n'";

    #[tokio::test]
    async fn warm_serve_reuses_process_restarts_on_model_change_and_keeps_warm_on_cancel() {
        let dir = tempfile::tempdir().unwrap();
        let spawns = dir.path().join("spawns.log");
        let binary = fake_serve_binary(dir.path(), &spawns);
        let chat = Chat::new(Ok(binary));

        // Turn 1: spawns warm server.
        let (r1, s1) = ask(&chat, spec(), Vec::new()).await;
        s1.unwrap();
        ended(&r1).await;
        assert_eq!(locked(&r1.failed).clone(), None);
        let m1 = locked(&r1.done).clone().unwrap();
        assert_eq!(m1.response_text, "Hello from org/model");
        assert_eq!(m1.thinking.as_deref(), Some("Think"));
        assert_eq!(m1.generated_tokens, 4);
        let port1 = chat.warm_server_port().await.unwrap();

        // Turn 2: reuses the exact same warm server (no reload).
        let (r2, s2) = ask(&chat, spec(), Vec::new()).await;
        s2.unwrap();
        ended(&r2).await;
        assert_eq!(chat.warm_server_port().await.unwrap(), port1);
        let spawn_lines: Vec<String> = std::fs::read_to_string(&spawns)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(spawn_lines, vec!["org/model"]);

        // Turn 3: tool call emitted by warm serve gets a backend approval token.
        let rec3 = Arc::new(Recorder::default());
        chat.start(
            InferSpec {
                prompt: "TOOL".into(),
                ..spec()
            },
            Vec::new(),
            None,
            Arc::new(rec3.clone()),
            "s-tool".into(),
            Some(vec!["python".into()]),
        )
        .await
        .unwrap();
        ended(&rec3).await;
        let m3 = locked(&rec3.done).clone().unwrap();
        assert_eq!(m3.tool_calls.len(), 1);
        assert_eq!(m3.tool_calls[0].name, "python");
        let approval = m3.tool_calls[0]
            .approval_token
            .clone()
            .expect("backend must issue approval token");
        assert!(
            chat.shared
                .tool_approvals
                .consume(
                    Some(&approval),
                    "python",
                    &serde_json::json!({"code": "print(2+2)"})
                )
                .is_ok()
        );

        // Turn 4: cancel stops only the HTTP stream; warm server stays alive on port1.
        let rec4 = Arc::new(Recorder::default());
        chat.start(
            InferSpec {
                prompt: "SLOW".into(),
                ..spec()
            },
            Vec::new(),
            None,
            Arc::new(rec4.clone()),
            "s-slow".into(),
            None,
        )
        .await
        .unwrap();
        for _ in 0..100 {
            if !locked(&rec4.pieces).is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        chat.cancel(Some("s-slow"));
        ended(&rec4).await;
        let m4 = locked(&rec4.done).clone().unwrap();
        assert!(m4.stopped);
        assert_eq!(m4.response_text, "Partial");
        assert_eq!(chat.warm_server_port().await.unwrap(), port1);

        // Turn 5: model change cleanly restarts the warm server.
        let (r5, s5) = ask(
            &chat,
            InferSpec {
                model: "org/other-model".into(),
                ..spec()
            },
            Vec::new(),
        )
        .await;
        s5.unwrap();
        ended(&r5).await;
        let m5 = locked(&r5.done).clone().unwrap();
        assert_eq!(m5.response_text, "Hello from org/other-model");
        let spawn_lines: Vec<String> = std::fs::read_to_string(&spawns)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(spawn_lines, vec!["org/model", "org/other-model"]);

        chat.shutdown().await;
        assert!(chat.warm_server_port().await.is_none());
    }

    #[tokio::test]
    async fn a_reply_streams_in_and_ends_with_its_statistics() {
        let dir = tempfile::tempdir().unwrap();
        let kept = dir.path().join("conversation.json");
        let binary = fake_pmetal(
            dir.path(),
            &format!(
                "cp \"$MESSAGES\" {kept}\nprintf 'banner\\nGenerating...\\nThe capital '\nsleep 0.2\nprintf 'is Paris.'\n{FOOTER}",
                kept = kept.display()
            ),
        );
        let chat = Chat::new_oneshot(Ok(binary));
        let history = vec![
            ChatTurn {
                role: "user".into(),
                content: "Hi".into(),
                ..ChatTurn::default()
            },
            ChatTurn {
                role: "assistant".into(),
                content: "Hello!".into(),
                ..ChatTurn::default()
            },
        ];
        let (recorder, started) = ask(&chat, spec(), history).await;
        started.unwrap();
        ended(&recorder).await;

        assert_eq!(locked(&recorder.failed).clone(), None);
        let metrics = locked(&recorder.done).clone().unwrap();
        assert_eq!(metrics.session_id, "s1");
        assert_eq!(metrics.response_text, "The capital is Paris.");
        assert_eq!(metrics.thinking, None);
        assert_eq!(metrics.generated_tokens, 6);
        assert_eq!(metrics.tok_per_sec, Some(200.0));
        assert_eq!(metrics.ttft_ms, Some(200.0));
        assert!(!metrics.stopped && !metrics.truncated_thinking);
        let streamed: String = locked(&recorder.pieces)
            .iter()
            .map(|(_, t)| t.as_str())
            .collect();
        assert_eq!(streamed, "The capital is Paris.");

        let given: Vec<ChatMessage> =
            serde_json::from_str(&std::fs::read_to_string(&kept).unwrap()).unwrap();
        let roles: Vec<_> = given.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "user"]);
        assert_eq!(given[0].content, "Be brief.");
        assert_eq!(given[3].content, "Capital of France?");
        assert_eq!(chat.active(), 0);
        chat.shutdown().await;
    }

    #[tokio::test]
    async fn reasoning_streams_apart_from_the_answer() {
        let dir = tempfile::tempdir().unwrap();
        let binary = fake_pmetal(
            dir.path(),
            &format!(
                "printf 'Generating...\\n[thinking]\\nCount the r'\nsleep 0.1\nprintf 'ight letters\\n\\n[ans'\nsleep 0.1\nprintf 'wer]\\nThree'\n{FOOTER}"
            ),
        );
        let chat = Chat::new_oneshot(Ok(binary));
        let (recorder, started) = ask(&chat, spec(), Vec::new()).await;
        started.unwrap();
        ended(&recorder).await;

        let metrics = locked(&recorder.done).clone().unwrap();
        assert_eq!(metrics.thinking.as_deref(), Some("Count the right letters"));
        assert_eq!(metrics.response_text, "Three");
        let pieces = locked(&recorder.pieces).clone();
        let thinking: String = pieces.iter().map(|(t, _)| t.as_str()).collect();
        let text: String = pieces.iter().map(|(_, t)| t.as_str()).collect();
        assert_eq!(thinking.trim_end(), "Count the right letters");
        assert_eq!(text, "Three");
        assert!(!thinking.contains("[ans"), "{thinking:?}");
        chat.shutdown().await;
    }

    #[tokio::test]
    async fn a_model_still_thinking_when_it_ran_out_is_said_to_be() {
        let dir = tempfile::tempdir().unwrap();
        let binary = fake_pmetal(
            dir.path(),
            &format!("printf 'Generating...\\n[thinking]\\nHmm, let me'\n{FOOTER}"),
        );
        let chat = Chat::new_oneshot(Ok(binary));
        let (recorder, started) = ask(&chat, spec(), Vec::new()).await;
        started.unwrap();
        ended(&recorder).await;
        let metrics = locked(&recorder.done).clone().unwrap();
        assert!(metrics.truncated_thinking);
        assert_eq!(metrics.response_text, "");
        chat.shutdown().await;
    }

    #[tokio::test]
    async fn a_command_that_fails_says_why() {
        let dir = tempfile::tempdir().unwrap();
        let binary = fake_pmetal(
            dir.path(),
            "echo 'error: model org/model not found' >&2\nexit 1",
        );
        let chat = Chat::new_oneshot(Ok(binary));
        let (recorder, started) = ask(&chat, spec(), Vec::new()).await;
        started.unwrap();
        ended(&recorder).await;
        let failure = locked(&recorder.failed).clone().unwrap();
        assert!(failure.contains("not found"), "{failure}");
        assert!(locked(&recorder.done).is_none());
        assert_eq!(chat.active(), 0);
        chat.shutdown().await;
    }

    #[tokio::test]
    async fn stop_ends_the_reply_and_keeps_what_was_written() {
        let dir = tempfile::tempdir().unwrap();
        let binary = fake_pmetal(
            dir.path(),
            "trap 'exit 130' TERM\nprintf 'Generating...\\nSo far'\nwhile :; do sleep 0.05; done",
        );
        let chat = Chat::new_oneshot(Ok(binary));
        let (recorder, started) = ask(&chat, spec(), Vec::new()).await;
        started.unwrap();
        for _ in 0..200 {
            if !locked(&recorder.pieces).is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        chat.cancel(Some("s1"));
        ended(&recorder).await;
        let metrics = locked(&recorder.done).clone().unwrap();
        assert!(metrics.stopped);
        assert_eq!(metrics.response_text, "So far");
        assert_eq!(chat.active(), 0);
        chat.shutdown().await;
    }

    #[tokio::test]
    async fn a_session_id_must_be_plain_and_unused() {
        let chat = Chat::new(Err("none".into()));
        chat.begin("chat-1_a").unwrap();
        assert!(
            chat.begin("chat-1_a").is_err(),
            "a session cannot start twice"
        );
        for bad in ["", "a b", "x/../y", &"z".repeat(65)] {
            assert!(chat.begin(bad).is_err(), "{bad:?}");
        }
        chat.end("chat-1_a");
        assert_eq!(chat.active(), 0);
    }

    struct Nobody;
    impl Sink for Nobody {
        fn token(&self, _: &str, _: Piece<'_>) {}
        fn done(&self, _: &Metrics) {}
        fn failed(&self, _: &str, _: &str) {}
    }

    #[tokio::test]
    async fn a_request_that_cannot_work_is_refused_before_anything_starts() {
        let dir = tempfile::tempdir().unwrap();
        let chat = Chat::new_oneshot(Ok(fake_pmetal(dir.path(), "exit 0")));
        let sink: Arc<dyn Sink> = Arc::new(Nobody);
        let start = |spec: InferSpec, history: Vec<ChatTurn>, id: &str| {
            chat.start(spec, history, None, sink.clone(), id.to_string(), None)
        };

        let no_model = start(InferSpec::default(), Vec::new(), "s1")
            .await
            .unwrap_err();
        assert!(no_model.message().contains("Choose a model"));

        let bad_role = start(
            spec(),
            vec![ChatTurn {
                role: "robot".into(),
                content: "x".into(),
                ..ChatTurn::default()
            }],
            "s2",
        )
        .await
        .unwrap_err();
        assert!(
            bad_role.message().contains("robot"),
            "{}",
            bad_role.message()
        );

        let nothing_to_answer = start(
            InferSpec {
                prompt: String::new(),
                ..spec()
            },
            vec![ChatTurn {
                role: "assistant".into(),
                content: "x".into(),
                ..ChatTurn::default()
            }],
            "s3",
        )
        .await
        .unwrap_err();
        assert!(
            nothing_to_answer.message().contains("must be a user"),
            "{}",
            nothing_to_answer.message()
        );

        let missing = Chat::new(Err("PMetal's command-line tool was not found".into()));
        let no_binary = missing
            .start(spec(), Vec::new(), None, sink.clone(), "s4".into(), None)
            .await
            .unwrap_err();
        assert!(no_binary.message().contains("not found"));
        assert_eq!(chat.active(), 0);
        assert_eq!(missing.active(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn chat_start_blocks_symlinks_to_protected_paths_for_model_and_ple_model() {
        let dir = tempfile::tempdir().unwrap();
        let etc_link = dir.path().join("model_escape");
        std::os::unix::fs::symlink("/etc", &etc_link).unwrap();
        let dangling_link = dir.path().join("dangling_escape");
        std::os::unix::fs::symlink("/etc/definitely-nonexistent-secret", &dangling_link).unwrap();

        let chat = Chat::new_oneshot(Ok(fake_pmetal(dir.path(), "exit 0")));
        let sink: Arc<dyn Sink> = Arc::new(Nobody);

        let err_model = chat
            .start(
                InferSpec {
                    model: etc_link.display().to_string(),
                    ..spec()
                },
                Vec::new(),
                None,
                sink.clone(),
                "s-model".into(),
                None,
            )
            .await
            .unwrap_err();
        assert!(
            err_model.message().contains("system directory"),
            "unexpected model error: {err_model}"
        );

        let err_ple = chat
            .start(
                InferSpec {
                    ple_model: Some(etc_link.display().to_string()),
                    ..spec()
                },
                Vec::new(),
                None,
                sink.clone(),
                "s-ple".into(),
                None,
            )
            .await
            .unwrap_err();
        assert!(
            err_ple.message().contains("system directory"),
            "unexpected ple_model error: {err_ple}"
        );

        let err_dangling = chat
            .start(
                InferSpec {
                    model: dangling_link.display().to_string(),
                    ..spec()
                },
                Vec::new(),
                None,
                sink,
                "s-dangling".into(),
                None,
            )
            .await
            .unwrap_err();
        assert!(
            err_dangling.message().contains("system directory"),
            "unexpected dangling error: {err_dangling}"
        );
    }

    #[test]
    fn extract_tool_calls_parses_tagged_xml_and_repaired_json() {
        let allowed = vec!["python".into(), "web_search".into()];
        let (text, calls) = extract_tool_calls(
            "Let me compute.\n<tool_call>\n{'name': 'python', 'arguments': {'code': 'print(2+2)',},}\n</tool_call>",
            &allowed,
        );
        assert_eq!(text, "Let me compute.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "python");
        assert!(calls[0].arguments.contains("print(2+2)"));

        let (text2, calls2) = extract_tool_calls(
            "<function=web_search>\n<parameter=query>\nmlx rust\n</parameter>\n</function>",
            &allowed,
        );
        assert_eq!(text2, "");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "web_search");
        assert!(calls2[0].arguments.contains("mlx rust"));
    }

    #[test]
    fn models_response_ready_requires_non_empty_data_array() {
        assert!(!models_response_ready(&serde_json::json!({"status": "ok"})));
        assert!(!models_response_ready(&serde_json::json!({"data": []})));
        assert!(!models_response_ready(&serde_json::json!({"data": "bad"})));
        assert!(models_response_ready(
            &serde_json::json!({"object": "list", "data": [{"id": "org/model"}]})
        ));
    }

    #[tokio::test]
    async fn warm_server_ready_checks_auth_and_non_empty_v1_models() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        async fn serve_one(listener: tokio::net::TcpListener, expected_key: &str) {
            let expected_auth = format!("authorization: bearer {expected_key}");
            while let Ok((mut stream, _)) = listener.accept().await {
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_lowercase();
                let is_models = req.starts_with("get /v1/models ");
                let authed = req.lines().any(|l| l.trim() == expected_auth);
                let (status, body) = if !is_models {
                    ("404 Not Found", "{}")
                } else if !authed {
                    ("401 Unauthorized", "{}")
                } else if req.contains("x-mode: empty") {
                    ("200 OK", r#"{"object":"list","data":[]}"#)
                } else {
                    (
                        "200 OK",
                        r#"{"object":"list","data":[{"id":"org/model","object":"model"}]}"#,
                    )
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        }

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let task = tokio::spawn(serve_one(listener, "secret-key"));

        assert!(!warm_server_ready(&client, port, &SecretString::new("wrong-key")).await);
        assert!(warm_server_ready(&client, port, &SecretString::new("secret-key")).await);

        // Verify empty data array is rejected via a second mock server.
        let empty_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let empty_port = empty_listener.local_addr().unwrap().port();
        let empty_task = tokio::spawn(async move {
            let (mut stream, _) = empty_listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf).await;
            let body = r#"{"object":"list","data":[]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        });
        assert!(!warm_server_ready(&client, empty_port, &SecretString::new("secret-key")).await);

        task.abort();
        let _ = empty_task.await;
    }

    #[test]
    fn drain_sse_lines_preserves_multibyte_utf8_across_chunk_boundaries() {
        let mut buf = Vec::new();
        // Split a 4-byte emoji (😀), 3-byte CJK (中), and 2-byte Latin (é) across single-byte chunks.
        let payload = "data: {\"content\":\"café 中文 😀\"}\r\ndata: [DONE]\n";
        let mut lines = Vec::new();
        for b in payload.as_bytes() {
            lines.extend(drain_sse_lines(&mut buf, std::slice::from_ref(b), 1024).unwrap());
        }
        assert!(buf.is_empty());
        assert_eq!(
            lines,
            vec!["data: {\"content\":\"café 中文 😀\"}", "data: [DONE]"]
        );

        // Reject oversized buffered line.
        let err = drain_sse_lines(&mut buf, b"0123456789", 8).unwrap_err();
        assert!(err.contains("safety limit"), "{err}");
    }
}
