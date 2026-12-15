//! MCP Client for connecting to external MCP servers configured in `~/.pmetal/mcp.json`
//! (both stdio JSON-RPC 2.0 subprocesses and Streamable HTTP / SSE servers).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

const PROTOCOL_VERSION: &str = "2024-11-05";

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
    },
    Http {
        url: String,
        headers: BTreeMap<String, String>,
        session_id: Option<String>,
        client: reqwest::Client,
    },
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
                let mut cmd = Command::new(command);
                cmd.args(args)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::inherit());
                for (k, v) in env {
                    cmd.env(k, v);
                }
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
                Transport::Stdio {
                    _child: Box::new(child),
                    stdin,
                    stdout: BufReader::new(stdout),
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
                    client: reqwest::Client::new(),
                }
            }
        };

        let mut client = Self {
            server_name,
            next_id: AtomicU64::new(1),
            transport,
        };
        client.initialize().await?;
        Ok(client)
    }

    async fn initialize(&mut self) -> Result<(), String> {
        let _ = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": { "name": "pmetal", "version": env!("CARGO_PKG_VERSION") }
                }),
            )
            .await?;
        self.notify("notifications/initialized", None).await
    }

    async fn notify(&mut self, method: &str, params: Option<Value>) -> Result<(), String> {
        let mut msg = json!({
            "jsonrpc": "2.0",
            "method": method,
        });
        if let Some(p) = params {
            msg.as_object_mut().unwrap().insert("params".into(), p);
        }
        match &mut self.transport {
            Transport::Stdio { stdin, .. } => {
                let mut line = serde_json::to_string(&msg).map_err(|e| e.to_string())?;
                line.push('\n');
                stdin
                    .write_all(line.as_bytes())
                    .await
                    .map_err(|e| format!("MCP stdio write failed: {e}"))?;
                stdin
                    .flush()
                    .await
                    .map_err(|e| format!("MCP stdio flush failed: {e}"))?;
                Ok(())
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
                let _ = req
                    .json(&msg)
                    .send()
                    .await
                    .map_err(|e| format!("MCP HTTP notify failed: {e}"))?;
                Ok(())
            }
        }
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let reply = match &mut self.transport {
            Transport::Stdio { stdin, stdout, .. } => {
                stdio_roundtrip(stdin, stdout, &msg, id).await?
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
                let text = resp.text().await.map_err(|e| e.to_string())?;
                parse_http_jsonrpc_body(&text)?
            }
        };

        if let Some(err) = reply.get("error") {
            return Err(format!("MCP server '{}' error: {err}", self.server_name));
        }
        Ok(reply.get("result").cloned().unwrap_or(Value::Null))
    }

    /// List tools exposed by this server.
    pub async fn list_tools(&mut self) -> Result<Vec<RemoteToolInfo>, String> {
        let res = self.request("tools/list", json!({})).await?;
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
        self.request(
            "tools/call",
            json!({
                "name": tool_name,
                "arguments": arguments,
            }),
        )
        .await
    }
}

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

    let mut buf = String::new();
    loop {
        buf.clear();
        let n = reader
            .read_line(&mut buf)
            .await
            .map_err(|e| format!("MCP stdio read failed: {e}"))?;
        if n == 0 {
            return Err("MCP stdio closed before response".to_string());
        }
        let trimmed = buf.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON-RPC response from MCP server: {e}"))?;
        if parsed.get("id").and_then(|v| v.as_u64()) == Some(expected_id) {
            return Ok(parsed);
        }
    }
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
    let mut all = Vec::new();
    for (name, spec) in &cfg.mcp_servers {
        let Ok(mut client) = McpClient::connect(name, spec).await else {
            continue;
        };
        if let Ok(mut tools) = client.list_tools().await {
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
    let (server, tool) = namespaced
        .split_once("::")
        .ok_or_else(|| format!("expected '<server>::<tool>' identifier, got '{namespaced}'"))?;
    let spec = cfg
        .mcp_servers
        .get(server)
        .ok_or_else(|| format!("MCP server '{server}' is not configured in mcp.json"))?;
    let mut client = McpClient::connect(server, spec).await?;
    client.call_tool(tool, arguments).await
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
}
