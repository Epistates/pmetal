//! Subcommand ops: checkpoint verify, cluster, dataset tool, plugins, MCP, local serve probe.

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// Extended Platform Commands (Verify, Cluster, Dataset CLI, Plugins, MCP, Local Serve)
// ---------------------------------------------------------------------------

pub(super) async fn run_pmetal_subcommand(
    state: &State<'_, AppState>,
    args: Vec<String>,
    timeout_secs: u64,
) -> Result<String> {
    let bin = state.binary_path()?;
    let token = state.token_for_hub().await;
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.args(&args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if let Some(ref t) = token {
        cmd.env("HF_TOKEN", t.expose_secret());
    }
    let output = tokio::time::timeout(std::time::Duration::from_secs(timeout_secs), cmd.output())
        .await
        .map_err(|_| {
            AppError::new(format!(
                "`pmetal {}` timed out after {timeout_secs}s",
                args.first().map(String::as_str).unwrap_or("")
            ))
        })?
        .map_err(|e| AppError::new(format!("Could not run `pmetal`: {e}")))?;
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if output.status.success() {
        Ok(if stdout.is_empty() { stderr } else { stdout })
    } else {
        let msg = if !stderr.is_empty() { stderr } else { stdout };
        Err(AppError::new(if msg.is_empty() {
            format!("`pmetal` exited with status {}", output.status)
        } else {
            msg
        }))
    }
}

#[tauri::command]
pub async fn verify_model_checkpoint(
    state: State<'_, AppState>,
    model: String,
) -> Result<serde_json::Value> {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return Err(AppError::new("Choose a model to verify."));
    }
    let out = run_pmetal_subcommand(
        &state,
        vec![
            "verify".into(),
            "--json".into(),
            "--".into(),
            trimmed.to_string(),
        ],
        60,
    )
    .await?;
    Ok(serde_json::from_str(&out).unwrap_or_else(|_| serde_json::json!({ "raw": out })))
}

#[tauri::command]
pub async fn get_cluster_status(
    state: State<'_, AppState>,
    discover: Option<bool>,
) -> Result<serde_json::Value> {
    let mut args = vec!["cluster".into(), "status".into(), "--json".into()];
    if !discover.unwrap_or(false) {
        args.push("--no-discovery".into());
    } else {
        args.push("--wait".into());
        args.push("5".into());
    }
    let out = run_pmetal_subcommand(&state, args, 15).await?;
    Ok(serde_json::from_str(&out).unwrap_or_else(|_| serde_json::json!({ "raw": out })))
}

#[tauri::command]
pub async fn preview_cluster_placement(
    state: State<'_, AppState>,
    model: Option<String>,
    layers: Option<usize>,
    weight_gb: Option<f64>,
    kv_gb: Option<f64>,
) -> Result<serde_json::Value> {
    let mut args = vec!["cluster".into(), "preview".into(), "--json".into()];
    if let Some(m) = model.as_deref().map(str::trim).filter(|m| !m.is_empty()) {
        args.push("--model".into());
        args.push(m.to_string());
    }
    if let Some(l) = layers {
        args.push("--layers".into());
        args.push(l.to_string());
    }
    if let Some(w) = weight_gb {
        args.push("--weight-gb".into());
        args.push(w.to_string());
    }
    if let Some(k) = kv_gb {
        args.push("--kv-gb".into());
        args.push(k.to_string());
    }
    let out = run_pmetal_subcommand(&state, args, 20).await?;
    Ok(serde_json::from_str(&out).unwrap_or_else(|_| serde_json::json!({ "raw": out })))
}

#[derive(Debug, Deserialize)]
pub struct DatasetToolRequest {
    pub action: String,
    pub path: Option<String>,
    pub output: Option<String>,
    pub model: Option<String>,
    pub max_seq_len: Option<usize>,
    pub val_ratio: Option<f64>,
    pub columns: Option<String>,
    pub pattern: Option<String>,
    pub min_tokens: Option<usize>,
    pub max_tokens: Option<usize>,
    pub dedup: Option<bool>,
    pub shuffle: Option<bool>,
    pub detailed: Option<bool>,
}

fn validate_dataset_input(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let expanded = pmetal::core::paths::expand_home(trimmed);
    let canonical = crate::paths::really(&expanded);
    if (expanded.is_absolute() || expanded.exists() || canonical.is_absolute())
        && let Some(why) =
            crate::paths::is_protected(&expanded).or_else(|| crate::paths::is_protected(&canonical))
    {
        return Err(AppError::new(format!("`{trimmed}` is {why}.")));
    }
    Ok(trimmed.to_string())
}

#[tauri::command]
pub async fn run_dataset_tool(
    state: State<'_, AppState>,
    request: DatasetToolRequest,
) -> Result<String> {
    let validate_input = validate_dataset_input;
    let mut args = vec!["dataset".to_string()];
    match request.action.trim() {
        "analyze" => {
            let p = request
                .path
                .as_deref()
                .map(validate_input)
                .transpose()?
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::new("Choose a dataset path."))?;
            args.extend(["analyze".into(), "--path".into(), p]);
            if let Some(m) = request
                .model
                .as_deref()
                .map(str::trim)
                .filter(|m| !m.is_empty())
            {
                args.extend(["--model".into(), m.to_string()]);
            }
            if request.detailed.unwrap_or(true) {
                args.push("--detailed".into());
            }
        }
        "validate" => {
            let p = request
                .path
                .as_deref()
                .map(validate_input)
                .transpose()?
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::new("Choose a dataset path."))?;
            args.extend(["validate".into(), "--path".into(), p]);
            if let Some(m) = request
                .model
                .as_deref()
                .map(str::trim)
                .filter(|m| !m.is_empty())
            {
                args.extend(["--model".into(), m.to_string()]);
            }
            if let Some(l) = request.max_seq_len {
                args.extend(["--max-seq-len".into(), l.to_string()]);
            }
        }
        "convert" => {
            let p = request
                .path
                .as_deref()
                .map(validate_input)
                .transpose()?
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::new("Choose an input file."))?;
            let out_raw = request
                .output
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::new("Choose an output file path."))?;
            let out = crate::paths::resolve_output(out_raw, &state.paths.output_root)
                .map_err(|w| AppError::new(format!("Output {w}")))?;
            args.extend([
                "convert".into(),
                "--input".into(),
                p,
                "--output".into(),
                out.display().to_string(),
            ]);
            if let Some(c) = request
                .columns
                .as_deref()
                .map(str::trim)
                .filter(|c| !c.is_empty())
            {
                args.extend(["--columns".into(), c.to_string()]);
            }
            if request.shuffle.unwrap_or(false) {
                args.push("--shuffle".into());
            }
        }
        "filter" => {
            let p = request
                .path
                .as_deref()
                .map(validate_input)
                .transpose()?
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::new("Choose an input dataset."))?;
            let out_raw = request
                .output
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::new("Choose an output path."))?;
            let out = crate::paths::resolve_output(out_raw, &state.paths.output_root)
                .map_err(|w| AppError::new(format!("Output {w}")))?;
            args.extend([
                "filter".into(),
                "--input".into(),
                p,
                "--output".into(),
                out.display().to_string(),
            ]);
            if let Some(m) = request
                .model
                .as_deref()
                .map(str::trim)
                .filter(|m| !m.is_empty())
            {
                args.extend(["--model".into(), m.to_string()]);
            }
            if let Some(min_t) = request.min_tokens {
                args.extend(["--min-tokens".into(), min_t.to_string()]);
            }
            if let Some(max_t) = request.max_tokens {
                args.extend(["--max-tokens".into(), max_t.to_string()]);
            }
            if request.dedup.unwrap_or(false) {
                args.push("--dedup".into());
            }
            if let Some(pat) = request
                .pattern
                .as_deref()
                .map(str::trim)
                .filter(|p| !p.is_empty())
            {
                args.extend(["--pattern".into(), pat.to_string()]);
            }
        }
        "split" => {
            let p = request
                .path
                .as_deref()
                .map(validate_input)
                .transpose()?
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::new("Choose an input dataset."))?;
            let out_raw = request
                .output
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::new("Choose an output directory."))?;
            let out = crate::paths::resolve_output(out_raw, &state.paths.output_root)
                .map_err(|w| AppError::new(format!("Output {w}")))?;
            args.extend([
                "split".into(),
                "--input".into(),
                p,
                "--output-dir".into(),
                out.display().to_string(),
                "--val-ratio".into(),
                request.val_ratio.unwrap_or(0.1).to_string(),
            ]);
        }
        other => {
            return Err(AppError::new(format!(
                "Unsupported dataset tool `{other}`; expected analyze, validate, convert, filter, or split."
            )));
        }
    }
    run_pmetal_subcommand(&state, args, 120).await
}

#[tauri::command]
pub async fn list_native_plugins(state: State<'_, AppState>) -> Result<serde_json::Value> {
    let out = run_pmetal_subcommand(&state, vec!["plugin".into(), "list".into()], 10).await?;
    let dir = dirs::home_dir().map(|h| h.join(".pmetal/plugins"));
    Ok(serde_json::json!({
        "directory": dir.map(|d| d.display().to_string()),
        "output": out,
    }))
}

#[tauri::command]
pub async fn list_mcp_configs() -> Result<serde_json::Value> {
    let path = dirs::home_dir()
        .map(|h| h.join(".pmetal/mcp.json"))
        .unwrap_or_else(|| std::path::PathBuf::from(".pmetal/mcp.json"));
    let is_file = tokio::fs::metadata(&path).await.is_ok_and(|m| m.is_file());
    if !is_file {
        return Ok(serde_json::json!({
            "path": path.display().to_string(),
            "exists": false,
            "servers": [],
        }));
    }
    let raw = tokio::fs::read_to_string(&path)
        .await
        .map_err(|e| AppError::new(format!("Could not read {}: {e}", path.display())))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| AppError::new(format!("Could not parse {}: {e}", path.display())))?;
    let servers: Vec<serde_json::Value> = val
        .get("mcpServers")
        .and_then(|s| s.as_object())
        .map(|map| {
            map.iter()
                .map(|(name, cfg)| {
                    // Never expose secret environment variable values to the webview.
                    let env_keys: Vec<&String> = cfg
                        .get("env")
                        .and_then(|e| e.as_object())
                        .map(|m| m.keys().collect())
                        .unwrap_or_default();
                    serde_json::json!({
                        "name": name,
                        "command": cfg.get("command").and_then(|v| v.as_str()),
                        "args": cfg.get("args"),
                        "env_keys": env_keys,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(serde_json::json!({
        "path": path.display().to_string(),
        "exists": true,
        "servers": servers,
    }))
}

#[derive(Debug, Serialize)]
pub struct LocalServeResponse {
    pub status: u16,
    pub content_type: String,
    pub body: String,
}

pub(super) const MAX_LOCAL_SERVE_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

pub(super) fn ensure_managed_serve_port(jobs: &crate::jobs::JobHub, port: u16) -> Result<()> {
    let managed = jobs.active_serve_ports();
    if managed.contains(&port) {
        return Ok(());
    }
    Err(AppError::new(format!(
        "Port {port} is not owned by an active PMetal-managed server."
    )))
}

#[tauri::command]
pub async fn probe_local_serve(
    state: State<'_, AppState>,
    port: u16,
    path: String,
    method: Option<String>,
    body: Option<String>,
    api_key: Option<String>,
) -> Result<LocalServeResponse> {
    ensure_managed_serve_port(&state.jobs, port)?;
    probe_local_serve_impl(port, path, method, body, api_key).await
}

pub(super) async fn probe_local_serve_impl(
    port: u16,
    path: String,
    method: Option<String>,
    body: Option<String>,
    api_key: Option<String>,
) -> Result<LocalServeResponse> {
    let clean_path = if path.starts_with('/') {
        path
    } else {
        format!("/{path}")
    };
    if clean_path.starts_with("//")
        || clean_path.contains('\r')
        || clean_path.contains('\n')
        || clean_path.contains(' ')
        || clean_path.contains('\\')
    {
        return Err(AppError::new("Invalid request path."));
    }
    let verb = match method
        .as_deref()
        .unwrap_or("GET")
        .to_ascii_uppercase()
        .as_str()
    {
        "GET" => reqwest::Method::GET,
        "POST" => reqwest::Method::POST,
        other => return Err(AppError::new(format!("Unsupported HTTP method `{other}`."))),
    };

    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(5))
        .timeout(std::time::Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .build()
        .map_err(|e| AppError::new(format!("Could not build HTTP client: {e}")))?;

    let url = format!("http://127.0.0.1:{port}{clean_path}");
    let mut req = client.request(verb.clone(), &url);
    if let Some(key) = api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        req = req.bearer_auth(key);
    }
    if verb == reqwest::Method::POST {
        req = req
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.unwrap_or_default());
    }

    let mut resp = req
        .send()
        .await
        .map_err(|e| AppError::new(format!("Could not reach 127.0.0.1:{port}: {e}")))?;

    let status = resp.status().as_u16();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/octet-stream")
        .to_string();

    if resp
        .content_length()
        .is_some_and(|len| len > MAX_LOCAL_SERVE_RESPONSE_BYTES as u64)
    {
        return Err(AppError::new(
            "Response from local serve exceeded 2 MiB limit.",
        ));
    }

    let mut buf = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| AppError::new(format!("Read failed from local serve: {e}")))?
    {
        if buf.len().saturating_add(chunk.len()) > MAX_LOCAL_SERVE_RESPONSE_BYTES {
            return Err(AppError::new(
                "Response from local serve exceeded 2 MiB limit.",
            ));
        }
        buf.extend_from_slice(&chunk);
    }

    Ok(LocalServeResponse {
        status,
        content_type,
        body: String::from_utf8_lossy(&buf).into_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn validate_dataset_input_rejects_symlink_to_protected_dir() {
        let dir = tempfile::tempdir().unwrap();
        let safe_file = dir.path().join("data.jsonl");
        std::fs::write(&safe_file, "{}\n").unwrap();
        assert_eq!(
            validate_dataset_input(&safe_file.display().to_string()).unwrap(),
            safe_file.display().to_string()
        );

        let link = dir.path().join("escape");
        std::os::unix::fs::symlink("/etc", &link).unwrap();
        let err = validate_dataset_input(&link.display().to_string())
            .expect_err("symlink to /etc must be rejected");
        assert!(
            err.to_string().contains("system directory"),
            "unexpected error: {err}"
        );
    }
}
