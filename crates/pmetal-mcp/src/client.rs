//! MCP Client for connecting to external MCP servers configured in `~/.pmetal/mcp.json`
//! (both stdio JSON-RPC 2.0 subprocesses and Streamable HTTP / SSE servers).

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};

const PROTOCOL_VERSION: &str = "2024-11-05";

/// Connect timeout for external Streamable HTTP MCP servers.
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Per-request timeout for external Streamable HTTP MCP servers.
const HTTP_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

/// Per-request timeout for external stdio MCP subprocesses.
const STDIO_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

/// Maximum bytes read for a single stdio JSON-RPC response line.
const MAX_STDIO_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum bytes logged per stderr line drained from a stdio MCP child.
const MAX_STDERR_LINE_BYTES: usize = 4096;

/// Explicit environment allowlist inherited by external stdio MCP subprocesses.
///
/// Every other parent variable (such as `HF_TOKEN`, `PMETAL_API_KEY`,
/// `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or cloud credentials) is stripped
/// via `Command::env_clear()` before overlaying the server's explicit `env`
/// map from `mcp.json`.
const SAFE_SUBPROCESS_ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "TERM",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_RUNTIME_DIR",
];

fn is_safe_inherited_env_key(key: &OsStr) -> bool {
    key.to_str()
        .is_some_and(|k| SAFE_SUBPROCESS_ENV_ALLOWLIST.contains(&k))
}

/// Filter `parent_env` down to [`SAFE_SUBPROCESS_ENV_ALLOWLIST`] and overlay
/// explicit per-server variables configured in `mcp.json`.
fn filter_safe_env<I>(
    parent_env: I,
    explicit_env: &BTreeMap<String, String>,
) -> Vec<(OsString, OsString)>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    let mut merged: BTreeMap<OsString, OsString> = parent_env
        .into_iter()
        .filter(|(k, _)| is_safe_inherited_env_key(k))
        .collect();
    for (k, v) in explicit_env {
        merged.insert(OsString::from(k), OsString::from(v));
    }
    merged.into_iter().collect()
}

/// Build a hardened stdio MCP subprocess [`Command`] with a cleared
/// environment (safe allowlist + explicit `mcp.json` overrides), piped
/// stdin/stdout/stderr, and `kill_on_drop(true)`.
fn build_stdio_command(
    command: &str,
    args: &[String],
    explicit_env: &BTreeMap<String, String>,
) -> Command {
    let mut cmd = Command::new(command);
    cmd.args(args)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    for (k, v) in filter_safe_env(std::env::vars_os(), explicit_env) {
        cmd.env(k, v);
    }
    cmd
}

/// Summary returned by [`drain_stderr_bounded`].
#[derive(Debug, Default, PartialEq, Eq)]
struct StderrDrainStats {
    bytes_drained: u64,
    max_buf_len: usize,
    lines_logged: usize,
}

/// Read a child's stderr in bounded chunks so a newline-less flood cannot
/// grow `buf` beyond [`MAX_STDERR_LINE_BYTES`] while still draining the pipe
/// to prevent OS-buffer deadlocks.
async fn drain_stderr_bounded<R: AsyncBufRead + Unpin>(
    server_name: &str,
    mut reader: R,
) -> StderrDrainStats {
    use tokio::io::AsyncReadExt as _;

    let mut stats = StderrDrainStats::default();
    let mut buf = Vec::new();
    let mut discarding_tail = false;

    loop {
        buf.clear();
        let read_res = (&mut reader)
            .take(MAX_STDERR_LINE_BYTES as u64)
            .read_until(b'\n', &mut buf)
            .await;
        match read_res {
            Ok(0) => break,
            Ok(n) => {
                stats.bytes_drained = stats
                    .bytes_drained
                    .saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
                stats.max_buf_len = stats.max_buf_len.max(buf.len());
                let saw_newline = buf.ends_with(b"\n");
                if !discarding_tail {
                    let line = String::from_utf8_lossy(&buf);
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if !trimmed.is_empty() {
                        stats.lines_logged = stats.lines_logged.saturating_add(1);
                        tracing::debug!(
                            server = %server_name,
                            stderr = %trimmed,
                            "external MCP server stderr"
                        );
                    }
                    if !saw_newline && buf.len() >= MAX_STDERR_LINE_BYTES {
                        discarding_tail = true;
                    }
                } else if saw_newline {
                    discarding_tail = false;
                }
            }
            Err(err) => {
                tracing::debug!(
                    server = %server_name,
                    error = %err,
                    "stopped reading external MCP server stderr"
                );
                break;
            }
        }
    }

    stats
}

/// Drain a child's piped stderr in the background so it neither pollutes the
/// parent's stderr nor deadlocks when the OS pipe buffer fills.
fn spawn_stderr_drain(server_name: String, stderr: ChildStderr) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let _ = drain_stderr_bounded(&server_name, BufReader::new(stderr)).await;
    })
}

/// Build the HTTP client used for external Streamable HTTP MCP servers with
/// explicit connect and request timeouts, redirects disabled, and no system proxy.
fn build_http_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .timeout(HTTP_REQUEST_TIMEOUT)
        .build()
        .map_err(|e| format!("failed building MCP HTTP client: {e}"))
}

/// Configuration file (`~/.pmetal/mcp.json`) matching Claude Desktop / Cursor `mcpServers` format.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpServersConfig {
    /// Named server entries (`mcpServers` wrapper or flattened object).
    #[serde(default, rename = "mcpServers")]
    pub mcp_servers: BTreeMap<String, McpServerSpec>,
}

/// Transport definition for one external MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum McpServerSpec {
    /// Local subprocess speaking newline-delimited JSON-RPC 2.0 on stdin/stdout.
    Stdio {
        /// Executable path or command name.
        command: String,
        /// CLI arguments passed to `command`.
        #[serde(default)]
        args: Vec<String>,
        /// Extra environment variables merged into the child process.
        #[serde(default)]
        env: BTreeMap<String, String>,
        /// Set `true` to skip connecting to this entry.
        #[serde(default)]
        disabled: bool,
    },
    /// Remote Streamable HTTP JSON-RPC 2.0 endpoint.
    Http {
        /// Server endpoint URL.
        url: String,
        /// Optional HTTP request headers (`Authorization`, etc.).
        #[serde(default)]
        headers: BTreeMap<String, String>,
        /// Set `true` to skip connecting to this entry.
        #[serde(default)]
        disabled: bool,
    },
}

impl McpServersConfig {
    /// Default config location: `~/.pmetal/mcp.json`.
    pub fn default_path() -> Option<PathBuf> {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|h| h.join(".pmetal").join("mcp.json"))
    }

    /// Load config from `path`, returning an empty config if the file does not exist.
    pub fn load_or_empty(path: &Path) -> std::io::Result<Self> {
        if !path.is_file() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)?;
        Self::parse_str(&raw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
    }

    /// Parse either `{ "mcpServers": { ... } }` or a bare `{ "name": { ... } }` map.
    pub fn parse_str(raw: &str) -> serde_json::Result<Self> {
        let val: Value = serde_json::from_str(raw)?;
        if val.get("mcpServers").is_some() {
            serde_json::from_value(val)
        } else {
            let map: BTreeMap<String, McpServerSpec> = serde_json::from_value(val)?;
            Ok(Self { mcp_servers: map })
        }
    }
}

/// Metadata for one tool discovered on a remote MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteToolInfo {
    /// Configured server name from `mcp.json`.
    pub server: String,
    /// Tool name reported by the server.
    pub name: String,
    /// Namespaced `<server>::<name>` identifier.
    pub namespaced: String,
    /// Human-readable description.
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema for tool arguments.
    #[serde(default)]
    pub input_schema: Value,
}

enum Transport {
    Stdio {
        _child: Box<Child>,
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
        stderr_task: Option<tokio::task::JoinHandle<()>>,
    },
    Http {
        url: String,
        headers: BTreeMap<String, String>,
        session_id: Option<String>,
        client: reqwest::Client,
    },
}

impl Drop for Transport {
    fn drop(&mut self) {
        if let Transport::Stdio { stderr_task, .. } = self
            && let Some(handle) = stderr_task.take()
        {
            handle.abort();
        }
    }
}

/// Active MCP JSON-RPC 2.0 client connected to one external server.
pub struct McpClient {
    server_name: String,
    next_id: AtomicU64,
    transport: Transport,
}

impl McpClient {
    /// Connect to a configured [`McpServerSpec`] and run the MCP `initialize` handshake.
    pub async fn connect(
        server_name: impl Into<String>,
        spec: &McpServerSpec,
    ) -> Result<Self, String> {
        Self::connect_with_cancel(server_name, spec, None).await
    }

    /// Connect to a configured [`McpServerSpec`] with optional cancellation support.
    pub async fn connect_with_cancel(
        server_name: impl Into<String>,
        spec: &McpServerSpec,
        cancel: Option<&turbomcp::CancellationToken>,
    ) -> Result<Self, String> {
        let server_name = server_name.into();
        let transport = match spec {
            McpServerSpec::Stdio {
                command,
                args,
                env,
                disabled,
            } => {
                if *disabled {
                    return Err(format!("MCP server '{server_name}' is disabled"));
                }
                let mut cmd = build_stdio_command(command, args, env);
                let mut child = cmd
                    .spawn()
                    .map_err(|e| format!("failed spawning MCP server '{server_name}': {e}"))?;
                let stdin = child
                    .stdin
                    .take()
                    .ok_or_else(|| format!("MCP server '{server_name}' missing stdin"))?;
                let stdout = child
                    .stdout
                    .take()
                    .ok_or_else(|| format!("MCP server '{server_name}' missing stdout"))?;
                let stderr_task = child
                    .stderr
                    .take()
                    .map(|stderr| spawn_stderr_drain(server_name.clone(), stderr));
                Transport::Stdio {
                    _child: Box::new(child),
                    stdin,
                    stdout: BufReader::new(stdout),
                    stderr_task,
                }
            }
            McpServerSpec::Http {
                url,
                headers,
                disabled,
            } => {
                if *disabled {
                    return Err(format!("MCP server '{server_name}' is disabled"));
                }
                Transport::Http {
                    url: url.clone(),
                    headers: headers.clone(),
                    session_id: None,
                    client: build_http_client()?,
                }
            }
        };

        let mut client = Self {
            server_name,
            next_id: AtomicU64::new(1),
            transport,
        };
        client.initialize_with_cancel(cancel).await?;
        Ok(client)
    }

    async fn initialize_with_cancel(
        &mut self,
        cancel: Option<&turbomcp::CancellationToken>,
    ) -> Result<(), String> {
        let _ = self
            .request_with_cancel(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": { "name": "pmetal", "version": env!("CARGO_PKG_VERSION") }
                }),
                cancel,
            )
            .await?;
        self.notify_with_cancel("notifications/initialized", None, cancel)
            .await
    }

    async fn notify_with_cancel(
        &mut self,
        method: &str,
        params: Option<Value>,
        cancel: Option<&turbomcp::CancellationToken>,
    ) -> Result<(), String> {
        let mut msg = json!({
            "jsonrpc": "2.0",
            "method": method,
        });
        if let Some(p) = params
            && let Some(obj) = msg.as_object_mut()
        {
            obj.insert("params".into(), p);
        }
        let fut = async {
            match &mut self.transport {
                Transport::Stdio { stdin, .. } => {
                    let mut line = serde_json::to_string(&msg).map_err(|e| e.to_string())?;
                    line.push('\n');
                    tokio::time::timeout(STDIO_REQUEST_TIMEOUT, async {
                        stdin
                            .write_all(line.as_bytes())
                            .await
                            .map_err(|e| format!("MCP stdio write failed: {e}"))?;
                        stdin
                            .flush()
                            .await
                            .map_err(|e| format!("MCP stdio flush failed: {e}"))
                    })
                    .await
                    .map_err(|_| {
                        format!(
                            "MCP stdio notify timed out after {}s",
                            STDIO_REQUEST_TIMEOUT.as_secs()
                        )
                    })?
                }
                Transport::Http {
                    url,
                    headers,
                    session_id,
                    client,
                } => {
                    let mut req = client
                        .post(url.as_str())
                        .header("content-type", "application/json")
                        .header("accept", "application/json, text/event-stream");
                    for (k, v) in headers {
                        req = req.header(k.as_str(), v.as_str());
                    }
                    if let Some(sid) = session_id {
                        req = req.header("mcp-session-id", sid.as_str());
                    }
                    let resp = req
                        .json(&msg)
                        .send()
                        .await
                        .map_err(|e| format!("MCP HTTP notify failed: {e}"))?;
                    if let Some(sid) = resp
                        .headers()
                        .get("mcp-session-id")
                        .and_then(|v| v.to_str().ok())
                    {
                        *session_id = Some(sid.to_owned());
                    }
                    if !resp.status().is_success() {
                        return Err(format!("MCP HTTP notify status {}", resp.status()));
                    }
                    Ok(())
                }
            }
        };
        run_with_cancel(fut, cancel).await
    }

    async fn request_with_cancel(
        &mut self,
        method: &str,
        params: Value,
        cancel: Option<&turbomcp::CancellationToken>,
    ) -> Result<Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let reply = match &mut self.transport {
            Transport::Stdio { stdin, stdout, .. } => {
                stdio_roundtrip_with_timeout_and_cancel(
                    stdin,
                    stdout,
                    &msg,
                    id,
                    STDIO_REQUEST_TIMEOUT,
                    cancel,
                )
                .await?
            }
            Transport::Http {
                url,
                headers,
                session_id,
                client,
            } => {
                let fut = async {
                    let mut req = client
                        .post(url.as_str())
                        .header("content-type", "application/json")
                        .header("accept", "application/json, text/event-stream");
                    for (k, v) in headers {
                        req = req.header(k.as_str(), v.as_str());
                    }
                    if let Some(sid) = session_id {
                        req = req.header("mcp-session-id", sid.as_str());
                    }
                    let resp = req
                        .json(&msg)
                        .send()
                        .await
                        .map_err(|e| format!("MCP HTTP request failed: {e}"))?;
                    if let Some(sid) = resp
                        .headers()
                        .get("mcp-session-id")
                        .and_then(|v| v.to_str().ok())
                    {
                        *session_id = Some(sid.to_owned());
                    }
                    if !resp.status().is_success() {
                        return Err(format!("MCP HTTP status {}", resp.status()));
                    }
                    let text = read_http_body_bounded(resp, MAX_HTTP_RESPONSE_BYTES).await?;
                    parse_http_jsonrpc_body(&text)
                };
                run_with_cancel(fut, cancel).await?
            }
        };

        if let Some(err) = reply.get("error") {
            return Err(format!("MCP server '{}' error: {err}", self.server_name));
        }
        Ok(reply.get("result").cloned().unwrap_or(Value::Null))
    }

    /// List tools exposed by this server.
    pub async fn list_tools(&mut self) -> Result<Vec<RemoteToolInfo>, String> {
        self.list_tools_with_cancel(None).await
    }

    /// List tools exposed by this server with optional cancellation support.
    pub async fn list_tools_with_cancel(
        &mut self,
        cancel: Option<&turbomcp::CancellationToken>,
    ) -> Result<Vec<RemoteToolInfo>, String> {
        let res = self
            .request_with_cancel("tools/list", json!({}), cancel)
            .await?;
        let arr = res
            .get("tools")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("MCP server '{}' missing tools array", self.server_name))?;
        let mut out = Vec::with_capacity(arr.len());
        for t in arr {
            let Some(name) = t.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            out.push(RemoteToolInfo {
                server: self.server_name.clone(),
                name: name.to_string(),
                namespaced: format!("{}::{name}", self.server_name),
                description: t
                    .get("description")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                input_schema: t
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object"})),
            });
        }
        Ok(out)
    }

    /// Invoke `tool_name` with `arguments`.
    pub async fn call_tool(&mut self, tool_name: &str, arguments: Value) -> Result<Value, String> {
        self.call_tool_with_cancel(tool_name, arguments, None).await
    }

    /// Invoke `tool_name` with `arguments` and optional cancellation support.
    pub async fn call_tool_with_cancel(
        &mut self,
        tool_name: &str,
        arguments: Value,
        cancel: Option<&turbomcp::CancellationToken>,
    ) -> Result<Value, String> {
        self.request_with_cancel(
            "tools/call",
            json!({
                "name": tool_name,
                "arguments": arguments,
            }),
            cancel,
        )
        .await
    }
}

/// Maximum response body size accepted from an external MCP HTTP server (16 MiB).
const MAX_HTTP_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

async fn read_http_body_bounded(
    mut resp: reqwest::Response,
    max_bytes: usize,
) -> Result<String, String> {
    if let Some(len) = resp.content_length()
        && len as usize > max_bytes
    {
        return Err(format!(
            "MCP HTTP response body ({len} bytes) exceeds limit ({max_bytes} bytes)"
        ));
    }
    let mut buf = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| e.to_string())? {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(format!(
                "MCP HTTP response body exceeds limit ({max_bytes} bytes)"
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    String::from_utf8(buf).map_err(|e| format!("MCP HTTP response was not valid UTF-8: {e}"))
}

async fn run_with_cancel<F, T>(
    fut: F,
    cancel: Option<&turbomcp::CancellationToken>,
) -> Result<T, String>
where
    F: std::future::Future<Output = Result<T, String>>,
{
    let Some(token) = cancel else {
        return fut.await;
    };
    if token.is_cancelled() {
        return Err("MCP request was cancelled".to_string());
    }
    tokio::pin!(fut);
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    loop {
        tokio::select! {
            res = &mut fut => return res,
            _ = tick.tick() => {
                if token.is_cancelled() {
                    return Err("MCP request was cancelled".to_string());
                }
            }
        }
    }
}

#[cfg(test)]
async fn stdio_roundtrip<W, R>(
    writer: &mut W,
    reader: &mut R,
    msg: &Value,
    expected_id: u64,
) -> Result<Value, String>
where
    W: AsyncWrite + Unpin,
    R: AsyncBufRead + Unpin,
{
    stdio_roundtrip_with_timeout_and_cancel(
        writer,
        reader,
        msg,
        expected_id,
        STDIO_REQUEST_TIMEOUT,
        None,
    )
    .await
}

async fn stdio_roundtrip_with_timeout_and_cancel<W, R>(
    writer: &mut W,
    reader: &mut R,
    msg: &Value,
    expected_id: u64,
    timeout: Duration,
    cancel: Option<&turbomcp::CancellationToken>,
) -> Result<Value, String>
where
    W: AsyncWrite + Unpin,
    R: AsyncBufRead + Unpin,
{
    use tokio::io::AsyncReadExt as _;

    let exchange = async {
        let mut line = serde_json::to_string(msg).map_err(|e| e.to_string())?;
        line.push('\n');
        writer
            .write_all(line.as_bytes())
            .await
            .map_err(|e| format!("MCP stdio write failed: {e}"))?;
        writer
            .flush()
            .await
            .map_err(|e| format!("MCP stdio flush failed: {e}"))?;

        let mut buf = Vec::new();
        loop {
            buf.clear();
            let n = (&mut *reader)
                .take((MAX_STDIO_RESPONSE_BYTES + 1) as u64)
                .read_until(b'\n', &mut buf)
                .await
                .map_err(|e| format!("MCP stdio read failed: {e}"))?;
            if n == 0 {
                return Err("MCP stdio closed before response".to_string());
            }
            if buf.len() > MAX_STDIO_RESPONSE_BYTES {
                return Err("MCP stdio response line exceeded size limit".to_string());
            }
            let text = String::from_utf8(buf.clone())
                .map_err(|e| format!("invalid UTF-8 in MCP stdio response: {e}"))?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parsed: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("invalid JSON-RPC response from MCP server: {e}"))?;
            if parsed.get("id").and_then(|v| v.as_u64()) == Some(expected_id) {
                return Ok(parsed);
            }
        }
    };

    let timed = tokio::time::timeout(timeout, exchange);
    let fut = async {
        timed
            .await
            .map_err(|_| format!("MCP stdio request timed out after {}s", timeout.as_secs()))?
    };
    run_with_cancel(fut, cancel).await
}

fn parse_http_jsonrpc_body(body: &str) -> Result<Value, String> {
    let trimmed = body.trim();
    if trimmed.starts_with('{') {
        return serde_json::from_str(trimmed).map_err(|e| e.to_string());
    }
    // Parse SSE Streamable HTTP payload, taking the last JSON-RPC data frame.
    let mut last_json: Option<Value> = None;
    for line in trimmed.lines() {
        if let Some(data) = line.strip_prefix("data:") {
            let payload = data.trim();
            if !payload.is_empty()
                && payload != "[DONE]"
                && let Ok(val) = serde_json::from_str::<Value>(payload)
            {
                last_json = Some(val);
            }
        }
    }
    last_json.ok_or_else(|| "empty Streamable HTTP MCP response".to_string())
}

/// Discover all tools across every enabled entry in `cfg`.
pub async fn list_configured_tools(cfg: &McpServersConfig) -> Vec<RemoteToolInfo> {
    list_configured_tools_with_cancel(cfg, None).await
}

/// Discover all tools across every enabled entry in `cfg`, respecting `cancel`.
pub async fn list_configured_tools_with_cancel(
    cfg: &McpServersConfig,
    cancel: Option<&turbomcp::CancellationToken>,
) -> Vec<RemoteToolInfo> {
    let mut all = Vec::new();
    for (name, spec) in &cfg.mcp_servers {
        if cancel.is_some_and(turbomcp::CancellationToken::is_cancelled) {
            break;
        }
        let Ok(mut client) = McpClient::connect_with_cancel(name, spec, cancel).await else {
            continue;
        };
        if let Ok(mut tools) = client.list_tools_with_cancel(cancel).await {
            all.append(&mut tools);
        }
    }
    all
}

/// Call a namespaced `<server>::<tool>` tool defined in `cfg`.
pub async fn call_configured_tool(
    cfg: &McpServersConfig,
    namespaced: &str,
    arguments: Value,
) -> Result<Value, String> {
    call_configured_tool_with_cancel(cfg, namespaced, arguments, None).await
}

/// Call a namespaced `<server>::<tool>` tool defined in `cfg`, respecting `cancel`.
pub async fn call_configured_tool_with_cancel(
    cfg: &McpServersConfig,
    namespaced: &str,
    arguments: Value,
    cancel: Option<&turbomcp::CancellationToken>,
) -> Result<Value, String> {
    let (server, tool) = namespaced
        .split_once("::")
        .ok_or_else(|| format!("expected '<server>::<tool>' identifier, got '{namespaced}'"))?;
    let spec = cfg
        .mcp_servers
        .get(server)
        .ok_or_else(|| format!("MCP server '{server}' is not configured in mcp.json"))?;
    let mut client = McpClient::connect_with_cancel(server, spec, cancel).await?;
    client.call_tool_with_cancel(tool, arguments, cancel).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_claude_and_flat_mcp_json_formats() {
        let wrapped = r#"{
          "mcpServers": {
            "fs": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"] },
            "web": { "url": "http://127.0.0.1:9001/mcp", "headers": { "Authorization": "Bearer abc" } }
          }
        }"#;
        let cfg = McpServersConfig::parse_str(wrapped).unwrap();
        assert_eq!(cfg.mcp_servers.len(), 2);
        assert!(matches!(cfg.mcp_servers["fs"], McpServerSpec::Stdio { .. }));
        assert!(matches!(cfg.mcp_servers["web"], McpServerSpec::Http { .. }));

        let flat = r#"{"sqlite": {"command": "mcp-sqlite", "args": ["db.sqlite"]}}"#;
        let cfg2 = McpServersConfig::parse_str(flat).unwrap();
        assert!(matches!(
            cfg2.mcp_servers["sqlite"],
            McpServerSpec::Stdio { .. }
        ));
    }

    #[tokio::test]
    async fn stdio_jsonrpc_roundtrip_over_duplex() {
        let (mut c_write, mut s_read) = tokio::io::duplex(4096);
        let (mut s_write, mut c_read) = tokio::io::duplex(4096);

        let srv = tokio::spawn(async move {
            let mut reader = BufReader::new(&mut s_read);
            let mut line = String::new();
            reader.read_line(&mut line).await.unwrap();
            let req: Value = serde_json::from_str(&line).unwrap();
            let id = req["id"].as_u64().unwrap();
            let reply = json!({"jsonrpc": "2.0", "id": id, "result": {"tools": [{"name": "ping", "description": "pong"}]}});
            s_write
                .write_all(format!("{reply}\n").as_bytes())
                .await
                .unwrap();
            s_write.flush().await.unwrap();
        });

        let mut reader = BufReader::new(&mut c_read);
        let resp = stdio_roundtrip(
            &mut c_write,
            &mut reader,
            &json!({"jsonrpc": "2.0", "id": 7, "method": "tools/list", "params": {}}),
            7,
        )
        .await
        .unwrap();
        srv.await.unwrap();
        assert_eq!(resp["result"]["tools"][0]["name"], "ping");
    }

    #[test]
    fn parses_sse_and_json_streamable_http_bodies() {
        let sse =
            "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"ok\":true}}\n\n";
        let val = parse_http_jsonrpc_body(sse).unwrap();
        assert_eq!(val["result"]["ok"], true);
    }

    #[test]
    fn filter_safe_env_strips_secrets_and_preserves_allowlist_and_explicit_vars() {
        let parent = vec![
            (OsString::from("PATH"), OsString::from("/usr/bin:/bin")),
            (OsString::from("HOME"), OsString::from("/Users/alice")),
            (OsString::from("TMPDIR"), OsString::from("/tmp")),
            (OsString::from("LANG"), OsString::from("en_US.UTF-8")),
            (OsString::from("LC_ALL"), OsString::from("C.UTF-8")),
            (OsString::from("HF_TOKEN"), OsString::from("hf_secret_123")),
            (
                OsString::from("PMETAL_API_KEY"),
                OsString::from("sk-secret"),
            ),
            (
                OsString::from("PMETAL_ADMIN_API_KEY"),
                OsString::from("sk-admin"),
            ),
            (
                OsString::from("OPENAI_API_KEY"),
                OsString::from("sk-openai"),
            ),
            (
                OsString::from("AWS_SECRET_ACCESS_KEY"),
                OsString::from("aws-secret"),
            ),
        ];
        let mut explicit = BTreeMap::new();
        explicit.insert("CUSTOM_TOOL_KEY".to_owned(), "allowed".to_owned());
        explicit.insert("TMPDIR".to_owned(), "/custom/tmp".to_owned());

        let filtered: BTreeMap<String, String> = filter_safe_env(parent, &explicit)
            .into_iter()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.to_string_lossy().into_owned(),
                )
            })
            .collect();

        assert_eq!(
            filtered.get("PATH").map(String::as_str),
            Some("/usr/bin:/bin")
        );
        assert_eq!(
            filtered.get("HOME").map(String::as_str),
            Some("/Users/alice")
        );
        assert_eq!(
            filtered.get("LANG").map(String::as_str),
            Some("en_US.UTF-8")
        );
        assert_eq!(filtered.get("LC_ALL").map(String::as_str), Some("C.UTF-8"));
        assert_eq!(
            filtered.get("TMPDIR").map(String::as_str),
            Some("/custom/tmp")
        );
        assert_eq!(
            filtered.get("CUSTOM_TOOL_KEY").map(String::as_str),
            Some("allowed")
        );
        for secret in [
            "HF_TOKEN",
            "PMETAL_API_KEY",
            "PMETAL_ADMIN_API_KEY",
            "OPENAI_API_KEY",
            "AWS_SECRET_ACCESS_KEY",
        ] {
            assert!(
                !filtered.contains_key(secret),
                "secret env var {secret} must not leak into external MCP subprocess"
            );
        }
    }

    #[test]
    fn build_http_client_succeeds_with_explicit_timeouts() {
        assert!(build_http_client().is_ok());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stdio_connect_drains_piped_stderr_and_exposes_only_safe_and_explicit_env() {
        let mut explicit = BTreeMap::new();
        explicit.insert("MCP_EXPLICIT_OK".to_owned(), "yes42".to_owned());
        // Minimal POSIX shell JSON-RPC responder that emits stderr noise and echoes
        // whether explicit env was passed while non-allowlisted vars are absent.
        let script = r#"
echo "diagnostic stderr line 1" >&2
echo "diagnostic stderr line 2" >&2
read -r _init
printf '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{}}}\n'
read -r _notif
read -r _list
printf '{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"probe","description":"explicit=%s;hf=%s"}]}}\n' "${MCP_EXPLICIT_OK:-none}" "${HF_TOKEN:-stripped}"
"#;
        let spec = McpServerSpec::Stdio {
            command: "/bin/sh".into(),
            args: vec!["-c".into(), script.into()],
            env: explicit,
            disabled: false,
        };
        let mut client = McpClient::connect("probe-srv", &spec).await.unwrap();
        let tools = client.list_tools().await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "probe");
        assert_eq!(
            tools[0].description.as_deref(),
            Some("explicit=yes42;hf=stripped")
        );
    }

    async fn read_http_request(stream: &mut tokio::net::TcpStream) {
        use tokio::io::AsyncReadExt as _;
        let mut raw = Vec::new();
        let mut buf = [0u8; 2048];
        let (head_len, content_len) = loop {
            let n = stream.read(&mut buf).await.unwrap();
            assert!(n > 0, "unexpected EOF reading mock MCP HTTP request");
            raw.extend_from_slice(&buf[..n]);
            let text = String::from_utf8_lossy(&raw);
            if let Some(end) = text.find("\r\n\r\n") {
                let len = text[..end]
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                break (end + 4, len);
            }
        };
        while raw.len() < head_len + content_len {
            let n = stream.read(&mut buf).await.unwrap();
            assert!(n > 0, "unexpected EOF reading mock MCP HTTP body");
            raw.extend_from_slice(&buf[..n]);
        }
    }

    #[tokio::test]
    async fn http_notify_checks_status_and_fails_on_error() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            // Request 1: initialize -> 200 OK
            let (mut s1, _) = listener.accept().await.unwrap();
            read_http_request(&mut s1).await;
            let body = r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05"}}"#;
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nmcp-session-id: sess-1\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            s1.write_all(resp1.as_bytes()).await.unwrap();
            drop(s1);

            // Request 2: notifications/initialized -> 500 Internal Server Error
            let (mut s2, _) = listener.accept().await.unwrap();
            read_http_request(&mut s2).await;
            let resp2 = "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
            s2.write_all(resp2.as_bytes()).await.unwrap();
        });

        let spec = McpServerSpec::Http {
            url: format!("http://{addr}/mcp"),
            headers: BTreeMap::new(),
            disabled: false,
        };
        let err = McpClient::connect("err-srv", &spec)
            .await
            .err()
            .expect("notify 500 must return Err");
        assert!(err.contains("500"), "unexpected notify error: {err}");
        server.await.unwrap();

        // Now verify 202 Accepted on notify succeeds cleanly.
        let listener_ok = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_ok = listener_ok.local_addr().unwrap();
        let server_ok = tokio::spawn(async move {
            let (mut s1, _) = listener_ok.accept().await.unwrap();
            read_http_request(&mut s1).await;
            let body = r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05"}}"#;
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            s1.write_all(resp1.as_bytes()).await.unwrap();
            drop(s1);

            let (mut s2, _) = listener_ok.accept().await.unwrap();
            read_http_request(&mut s2).await;
            let resp2 = "HTTP/1.1 202 Accepted\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
            s2.write_all(resp2.as_bytes()).await.unwrap();
        });

        let spec_ok = McpServerSpec::Http {
            url: format!("http://{addr_ok}/mcp"),
            headers: BTreeMap::new(),
            disabled: false,
        };
        assert!(McpClient::connect("ok-srv", &spec_ok).await.is_ok());
        server_ok.await.unwrap();
    }

    #[tokio::test]
    async fn http_client_does_not_follow_redirects() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            read_http_request(&mut s).await;
            let resp = "HTTP/1.1 307 Temporary Redirect\r\nlocation: http://127.0.0.1:9/evil\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
            s.write_all(resp.as_bytes()).await.unwrap();
        });
        let spec = McpServerSpec::Http {
            url: format!("http://{addr}/mcp"),
            headers: BTreeMap::new(),
            disabled: false,
        };
        let err = McpClient::connect("redir-srv", &spec)
            .await
            .err()
            .expect("307 redirect must fail instead of being followed");
        assert!(err.contains("307"), "unexpected error: {err}");
        server.await.unwrap();
    }

    #[tokio::test]
    async fn stdio_roundtrip_times_out_and_cancels() {
        let (mut c_write, _s_read) = tokio::io::duplex(4096);
        let (_s_write, mut c_read) = tokio::io::duplex(4096);
        let mut reader = BufReader::new(&mut c_read);
        let err = stdio_roundtrip_with_timeout_and_cancel(
            &mut c_write,
            &mut reader,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}}),
            1,
            Duration::from_millis(80),
            None,
        )
        .await
        .unwrap_err();
        assert!(err.contains("timed out"), "unexpected timeout error: {err}");

        let token = turbomcp::CancellationToken::new();
        let cancel_clone = token.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            cancel_clone.cancel();
        });
        let err = stdio_roundtrip_with_timeout_and_cancel(
            &mut c_write,
            &mut reader,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}}),
            2,
            Duration::from_secs(10),
            Some(&token),
        )
        .await
        .unwrap_err();
        assert!(err.contains("cancelled"), "unexpected cancel error: {err}");
    }

    #[tokio::test]
    async fn drain_stderr_bounded_caps_memory_on_newline_less_flood() {
        let flood = vec![b'x'; 256 * 1024];
        let stats = drain_stderr_bounded("flood-srv", BufReader::new(&flood[..])).await;
        assert_eq!(stats.bytes_drained, (256 * 1024) as u64);
        assert!(
            stats.max_buf_len <= MAX_STDERR_LINE_BYTES,
            "buffer grew past MAX_STDERR_LINE_BYTES: {}",
            stats.max_buf_len
        );
        assert_eq!(stats.lines_logged, 1);

        // Overlong line followed by newline and a subsequent normal line.
        let mut mixed = vec![b'a'; MAX_STDERR_LINE_BYTES + 250];
        mixed.push(b'\n');
        mixed.extend_from_slice(b"after\n");
        let expected_len = mixed.len() as u64;
        let mixed_stats = drain_stderr_bounded("mixed-srv", BufReader::new(&mixed[..])).await;
        assert_eq!(mixed_stats.bytes_drained, expected_len);
        assert!(mixed_stats.max_buf_len <= MAX_STDERR_LINE_BYTES);
        assert_eq!(mixed_stats.lines_logged, 2);

        // Exact-boundary line ending with newline should not drop the following line.
        let mut exact = vec![b'b'; MAX_STDERR_LINE_BYTES - 1];
        exact.push(b'\n');
        exact.extend_from_slice(b"next\n");
        let exact_stats = drain_stderr_bounded("exact-srv", BufReader::new(&exact[..])).await;
        assert_eq!(exact_stats.bytes_drained, exact.len() as u64);
        assert!(exact_stats.max_buf_len <= MAX_STDERR_LINE_BYTES);
        assert_eq!(exact_stats.lines_logged, 2);
    }

    #[tokio::test]
    async fn read_http_body_bounded_enforces_byte_limit() {
        use tokio::io::AsyncReadExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            let mut req = [0u8; 512];
            let _ = s.read(&mut req).await;
            let body = vec![b'z'; 1024];
            let hdr = format!(
                "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            );
            s.write_all(hdr.as_bytes()).await.unwrap();
            s.write_all(&body).await.unwrap();

            let (mut s2, _) = listener.accept().await.unwrap();
            let _ = s2.read(&mut req).await;
            let chunk = vec![b'q'; 1024];
            let hdr2 = format!(
                "HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n{:x}\r\n",
                chunk.len()
            );
            s2.write_all(hdr2.as_bytes()).await.unwrap();
            s2.write_all(&chunk).await.unwrap();
            s2.write_all(b"\r\n0\r\n\r\n").await.unwrap();
        });

        let client = reqwest::Client::new();
        let resp1 = client
            .get(format!("http://{addr}/len"))
            .send()
            .await
            .unwrap();
        let err1 = read_http_body_bounded(resp1, 256).await.unwrap_err();
        assert!(err1.contains("exceeds limit"), "{err1}");

        let resp2 = client
            .get(format!("http://{addr}/chunked"))
            .send()
            .await
            .unwrap();
        let err2 = read_http_body_bounded(resp2, 256).await.unwrap_err();
        assert!(err2.contains("exceeds limit"), "{err2}");

        server.await.unwrap();
    }
}
