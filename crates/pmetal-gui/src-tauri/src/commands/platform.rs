//! Platform diagnostics, serve metrics, RDMA/shard planning, recipes, and MCP snippets.

#[allow(unused_imports)]
use super::*;

use pmetal::core::recipes::{self, JobRecipe};

const MAX_SERVE_ERROR_CHARS: usize = 240;

fn truncate_error(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() <= MAX_SERVE_ERROR_CHARS {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(MAX_SERVE_ERROR_CHARS).collect();
    out.push('…');
    out
}

pub(super) async fn fetch_serve_metrics(port: u16, api_key: Option<String>) -> serde_json::Value {
    match probe_local_serve_impl(
        port,
        "/v1/metrics".into(),
        Some("GET".into()),
        None,
        api_key,
    )
    .await
    {
        Ok(resp) => {
            let reachable = (200..300).contains(&resp.status);
            let (metrics, error) = if reachable {
                match serde_json::from_str::<serde_json::Value>(&resp.body) {
                    Ok(parsed) => (parsed, serde_json::Value::Null),
                    Err(_) => (
                        serde_json::Value::Null,
                        serde_json::Value::String(
                            "Metrics endpoint returned non-JSON body.".to_string(),
                        ),
                    ),
                }
            } else {
                let detail = if resp.body.trim().is_empty() {
                    format!("HTTP {}", resp.status)
                } else {
                    format!("HTTP {}: {}", resp.status, truncate_error(&resp.body))
                };
                (serde_json::Value::Null, serde_json::Value::String(detail))
            };
            serde_json::json!({
                "port": port,
                "status": resp.status,
                "reachable": reachable,
                "metrics": metrics,
                "error": error,
            })
        }
        Err(err) => serde_json::json!({
            "port": port,
            "status": null,
            "reachable": false,
            "metrics": null,
            "error": err.message(),
        }),
    }
}

/// Fetch `/v1/metrics` from an active PMetal-managed serve process.
/// Returns `reachable: false` with an `error` message on HTTP or connection failures.
#[tauri::command]
pub async fn get_serve_metrics(
    state: State<'_, AppState>,
    port: u16,
    api_key: Option<String>,
) -> Result<serde_json::Value> {
    ensure_managed_serve_port(&state.jobs, port)?;
    Ok(fetch_serve_metrics(port, api_key).await)
}

pub(super) fn format_doctor_response(
    code: Option<i32>,
    success: bool,
    stdout: String,
    stderr: String,
) -> serde_json::Value {
    let output = if stdout.is_empty() { stderr } else { stdout };
    let parsed = serde_json::from_str::<serde_json::Value>(&output).ok();
    let checks = parsed
        .as_ref()
        .and_then(|v| v.get("checks"))
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let status = parsed
        .as_ref()
        .and_then(|v| v.get("status"))
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let exit_code = parsed
        .as_ref()
        .and_then(|v| v.get("exit_code"))
        .cloned()
        .or_else(|| code.map(serde_json::Value::from))
        .unwrap_or(serde_json::Value::Null);
    serde_json::json!({
        "ok": success,
        "status": status,
        "exit_code": exit_code,
        "output": output,
        "checks": checks,
    })
}

/// Run `pmetal doctor --json`, preserving structured checks on WARN (exit 2) and FAIL (exit 1).
#[tauri::command]
pub async fn run_doctor(state: State<'_, AppState>) -> Result<serde_json::Value> {
    let (code, success, stdout, stderr) =
        run_pmetal_subcommand_raw(&state, vec!["doctor".into(), "--json".into()], 30).await?;
    Ok(format_doctor_response(code, success, stdout, stderr))
}

fn wrap_subcommand_json(out: String) -> serde_json::Value {
    let data = serde_json::from_str::<serde_json::Value>(&out).unwrap_or(serde_json::Value::Null);
    serde_json::json!({
        "output": out,
        "data": data,
    })
}

/// Probe local Thunderbolt 5 RDMA / JACCL capabilities via `pmetal cluster rdma --json`.
#[tauri::command]
pub async fn get_cluster_rdma(state: State<'_, AppState>) -> Result<serde_json::Value> {
    let out = run_pmetal_subcommand(
        &state,
        vec!["cluster".into(), "rdma".into(), "--json".into()],
        15,
    )
    .await?;
    Ok(wrap_subcommand_json(out))
}

fn validate_positive_finite(raw: &str, label: &str) -> Result<f64> {
    let val = raw
        .trim()
        .parse::<f64>()
        .map_err(|_| AppError::new(format!("Invalid {label} `{raw}` in peer spec.")))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(AppError::new(format!(
            "{label} in peer spec must be a positive finite number."
        )));
    }
    Ok(val)
}

/// Validate `id[:chip]:ram_gb[:bw_gbps[:link_gbps]]` entries matching `pmetal cluster plan`.
pub(super) fn validate_peer_specs(raw: &str) -> Result<String> {
    let mut normalized = Vec::new();
    for entry in raw.split(',') {
        let s = entry.trim();
        if s.is_empty()
            || s.starts_with('-')
            || s.chars().any(|c| c.is_whitespace() || c.is_control())
        {
            return Err(AppError::new(format!(
                "Invalid peer spec `{s}`: expected id[:chip]:ram_gb[:bw_gbps[:link_gbps]]."
            )));
        }
        let parts: Vec<&str> = s.split(':').collect();
        if !(2..=5).contains(&parts.len()) || parts[0].is_empty() {
            return Err(AppError::new(format!(
                "Invalid peer spec `{s}`: expected id[:chip]:ram_gb[:bw_gbps[:link_gbps]]."
            )));
        }
        let num1 = parts[1].parse::<f64>().is_ok();
        let (chip, ram_s, bw_s, link_s) = match (parts.len(), num1) {
            (2, _) => (None, parts[1], None, None),
            (3, true) => (None, parts[1], Some(parts[2]), None),
            (3, false) => (Some(parts[1]), parts[2], None, None),
            (4, true) => (None, parts[1], Some(parts[2]), Some(parts[3])),
            (4, false) => (Some(parts[1]), parts[2], Some(parts[3]), None),
            _ => (Some(parts[1]), parts[2], Some(parts[3]), Some(parts[4])),
        };
        if chip.is_some_and(str::is_empty) {
            return Err(AppError::new(format!(
                "Invalid peer spec `{s}`: empty chip name."
            )));
        }
        let ram_gb = validate_positive_finite(ram_s, "ram_gb")?;
        if ram_gb > 65_536.0 {
            return Err(AppError::new("ram_gb in peer spec exceeds 65536 GiB."));
        }
        if let Some(bw) = bw_s {
            validate_positive_finite(bw, "bw_gbps")?;
        }
        if let Some(link) = link_s {
            validate_positive_finite(link, "link_gbps")?;
        }
        normalized.push(s.to_string());
    }
    if normalized.is_empty() {
        return Err(AppError::new("Provide at least one peer spec."));
    }
    Ok(normalized.join(","))
}

/// Compute a heterogeneous pipeline shard plan (`pmetal cluster plan --json`) when `peers`
/// or `memory_gb` is supplied, or fall back to `preview_cluster_placement` otherwise.
#[tauri::command]
pub async fn plan_cluster_shards(
    state: State<'_, AppState>,
    model: String,
    peers: Option<String>,
    memory_gb: Option<f64>,
) -> Result<serde_json::Value> {
    let clean_model = validate_dataset_input(&model)?;
    if clean_model.is_empty() || clean_model.starts_with('-') {
        return Err(AppError::new("Choose a valid model ID or local path."));
    }

    let peer_arg =
        if let Some(raw_peers) = peers.as_deref().map(str::trim).filter(|p| !p.is_empty()) {
            Some(validate_peer_specs(raw_peers)?)
        } else if let Some(mem) = memory_gb {
            if !mem.is_finite() || mem <= 0.0 || mem > 65_536.0 {
                return Err(AppError::new(
                    "memory_gb must be a positive number up to 65536.",
                ));
            }
            Some(format!("local:{mem}"))
        } else {
            None
        };

    if let Some(peer_list) = peer_arg {
        let out = run_pmetal_subcommand(
            &state,
            vec![
                "cluster".into(),
                "plan".into(),
                "--json".into(),
                format!("--model={clean_model}"),
                format!("--peers={peer_list}"),
            ],
            20,
        )
        .await?;
        let data =
            serde_json::from_str::<serde_json::Value>(&out).unwrap_or(serde_json::Value::Null);
        Ok(serde_json::json!({
            "mode": "plan",
            "output": out,
            "data": data,
        }))
    } else {
        let out = run_cluster_preview_raw(&state, Some(clean_model), None, None, None).await?;
        let data =
            serde_json::from_str::<serde_json::Value>(&out).unwrap_or(serde_json::Value::Null);
        Ok(serde_json::json!({
            "mode": "preview",
            "output": out,
            "data": data,
        }))
    }
}

pub(super) fn parse_job_kind(raw: &str) -> Result<pmetal::core::JobKind> {
    let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
    serde_json::from_value(serde_json::Value::String(normalized))
        .map_err(|_| AppError::new(format!("Unknown job kind `{}`.", raw.trim())))
}

/// List built-in job recipes, optionally filtered by `JobKind` (snake_case or kebab-case).
#[tauri::command]
pub async fn list_job_recipes(kind: Option<String>) -> Result<Vec<JobRecipe>> {
    match kind.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(recipes::all_recipes()),
        Some(raw) => Ok(recipes::recipes_for(parse_job_kind(raw)?)),
    }
}

pub(super) fn build_mcp_client_snippet(binary_path: &str) -> serde_json::Value {
    let stdio_config = serde_json::json!({
        "mcpServers": {
            "pmetal": {
                "command": binary_path,
                "args": ["mcp"],
            }
        }
    });
    let stdio_pretty = serde_json::to_string_pretty(&stdio_config).unwrap_or_default();
    let opencode_snippet = serde_json::to_string_pretty(&serde_json::json!({
        "mcp": {
            "pmetal": {
                "type": "local",
                "command": [binary_path, "mcp"],
                "enabled": true,
            }
        }
    }))
    .unwrap_or_default();
    let continue_snippet = serde_json::to_string_pretty(&serde_json::json!({
        "mcpServers": [
            {
                "name": "pmetal",
                "command": binary_path,
                "args": ["mcp"],
            }
        ]
    }))
    .unwrap_or_default();
    let escaped_bin = serde_json::to_string(binary_path).unwrap_or_else(|_| "\"pmetal\"".into());
    let codex_snippet = format!("[mcp_servers.pmetal]\ncommand = {escaped_bin}\nargs = [\"mcp\"]");

    serde_json::json!({
        "binary_path": binary_path,
        "stdio_config": stdio_config,
        "clients": [
            {
                "id": "claude-desktop",
                "label": "Claude Desktop",
                "config_path": "~/Library/Application Support/Claude/claude_desktop_config.json",
                "snippet": stdio_pretty,
            },
            {
                "id": "claude-code",
                "label": "Claude Code",
                "config_path": "~/.claude.json",
                "snippet": stdio_pretty,
            },
            {
                "id": "cursor",
                "label": "Cursor",
                "config_path": "~/.cursor/mcp.json",
                "snippet": stdio_pretty,
            },
            {
                "id": "cline",
                "label": "Cline",
                "config_path": "~/.cline/data/settings/cline_mcp_settings.json",
                "snippet": stdio_pretty,
            },
            {
                "id": "codex",
                "label": "Codex",
                "config_path": "~/.codex/config.toml",
                "snippet": codex_snippet,
            },
            {
                "id": "opencode",
                "label": "OpenCode",
                "config_path": "~/.config/opencode/opencode.json",
                "snippet": opencode_snippet,
            },
            {
                "id": "continue",
                "label": "Continue",
                "config_path": "~/.continue/config.json",
                "snippet": continue_snippet,
            },
        ],
    })
}

/// Return secret-free stdio MCP client snippets pointing at the resolved `pmetal` binary.
#[tauri::command]
pub async fn get_mcp_client_snippet(state: State<'_, AppState>) -> Result<serde_json::Value> {
    let bin = state
        .binary_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "pmetal".to_string());
    Ok(build_mcp_client_snippet(&bin))
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn spawn_http(raw_response: Vec<u8>) -> (u16, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 2048];
            let _ = socket.read(&mut buf).await;
            let _ = socket.write_all(&raw_response).await;
            let _ = socket.shutdown().await;
        });
        (port, handle)
    }

    #[tokio::test]
    async fn fetch_serve_metrics_handles_ok_non_json_http_errors_and_offline() {
        let ok_body = r#"{"tokens_per_sec":42.5}"#;
        let ok_raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ok_body}",
            ok_body.len()
        )
        .into_bytes();
        let (port, handle) = spawn_http(ok_raw).await;
        let res = fetch_serve_metrics(port, None).await;
        handle.await.unwrap();
        assert_eq!(res["port"], port);
        assert_eq!(res["status"], 200);
        assert_eq!(res["reachable"], true);
        assert_eq!(res["metrics"]["tokens_per_sec"], 42.5);
        assert!(res["error"].is_null());

        let text_raw = b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello".to_vec();
        let (port, handle) = spawn_http(text_raw).await;
        let res = fetch_serve_metrics(port, None).await;
        handle.await.unwrap();
        assert_eq!(res["reachable"], true);
        assert!(res["metrics"].is_null());
        assert!(res["error"].as_str().unwrap().contains("non-JSON"));

        let err_raw = b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/plain\r\nContent-Length: 7\r\nConnection: close\r\n\r\nloading".to_vec();
        let (port, handle) = spawn_http(err_raw).await;
        let res = fetch_serve_metrics(port, None).await;
        handle.await.unwrap();
        assert_eq!(res["status"], 503);
        assert_eq!(res["reachable"], false);
        assert!(res["metrics"].is_null());
        assert!(res["error"].as_str().unwrap().contains("503"));

        // Grab an unused ephemeral port by dropping the listener immediately.
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let dead_port = listener.local_addr().unwrap().port();
        drop(listener);
        let offline = fetch_serve_metrics(dead_port, None).await;
        assert_eq!(offline["reachable"], false);
        assert!(offline["status"].is_null());
        assert!(offline["metrics"].is_null());
        assert!(offline["error"].as_str().is_some());
    }

    #[test]
    fn format_doctor_response_handles_ok_warn_fail_and_non_json() {
        let warn_json = r#"{"status":"warn","exit_code":2,"checks":[{"name":"hf_token","status":"warn","message":"missing"}]}"#;
        let res = format_doctor_response(Some(2), false, warn_json.into(), String::new());
        assert_eq!(res["ok"], false);
        assert_eq!(res["status"], "warn");
        assert_eq!(res["exit_code"], 2);
        assert_eq!(res["checks"].as_array().unwrap().len(), 1);

        let ok_json = r#"{"status":"ok","exit_code":0,"checks":[]}"#;
        let ok = format_doctor_response(Some(0), true, ok_json.into(), String::new());
        assert_eq!(ok["ok"], true);
        assert_eq!(ok["status"], "ok");

        let raw = format_doctor_response(Some(1), false, String::new(), "unsupported".into());
        assert_eq!(raw["ok"], false);
        assert_eq!(raw["output"], "unsupported");
        assert!(raw["checks"].is_null());
    }

    #[test]
    fn validate_peer_specs_accepts_valid_and_rejects_injection_or_bad_numbers() {
        assert_eq!(
            validate_peer_specs("studio:M4-Max:128:546:120, mini:8").unwrap(),
            "studio:M4-Max:128:546:120,mini:8"
        );
        assert_eq!(
            validate_peer_specs("n1:32:400:120").unwrap(),
            "n1:32:400:120"
        );
        for bad in [
            "",
            "--help",
            "studio:0",
            "studio:-8",
            "studio:nan",
            "studio::64",
            "onlyid",
            "a:b:c:d:e:f",
            "bad id:64",
        ] {
            assert!(
                validate_peer_specs(bad).is_err(),
                "expected error for `{bad}`"
            );
        }
    }

    #[test]
    fn parse_job_kind_accepts_snake_and_kebab_case() {
        assert_eq!(
            parse_job_kind("train").unwrap(),
            pmetal::core::JobKind::Train
        );
        assert_eq!(
            parse_job_kind("embed-train").unwrap(),
            pmetal::core::JobKind::EmbedTrain
        );
        assert_eq!(
            parse_job_kind("EMBED_TRAIN").unwrap(),
            pmetal::core::JobKind::EmbedTrain
        );
        assert!(parse_job_kind("not-a-job").is_err());
        assert_eq!(
            recipes::recipes_for(parse_job_kind("grpo").unwrap()).len(),
            2
        );
    }

    #[test]
    fn build_mcp_client_snippet_uses_pmetal_mcp_without_secrets() {
        let out = build_mcp_client_snippet("/opt/pmetal/bin/pmetal");
        assert_eq!(out["binary_path"], "/opt/pmetal/bin/pmetal");
        assert_eq!(
            out["stdio_config"]["mcpServers"]["pmetal"]["args"],
            serde_json::json!(["mcp"])
        );
        let clients = out["clients"].as_array().unwrap();
        assert!(clients.len() >= 6);
        let codex = clients.iter().find(|c| c["id"] == "codex").unwrap();
        assert!(
            codex["snippet"]
                .as_str()
                .unwrap()
                .contains("args = [\"mcp\"]")
        );
        let raw = out.to_string().to_ascii_lowercase();
        assert!(!raw.contains("hf_token"));
        assert!(!raw.contains("api_key"));
    }
}
