//! Subcommand ops: checkpoint verify, cluster, dataset tool, plugins, MCP, local serve probe.

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// Extended Platform Commands (Verify, Cluster, Dataset CLI, Plugins, MCP, Local Serve)
// ---------------------------------------------------------------------------

pub(super) async fn run_pmetal_subcommand_raw(
    state: &State<'_, AppState>,
    args: Vec<String>,
    timeout_secs: u64,
) -> Result<(Option<i32>, bool, String, String)> {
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
    Ok((
        output.status.code(),
        output.status.success(),
        stdout,
        stderr,
    ))
}

pub(super) async fn run_pmetal_subcommand(
    state: &State<'_, AppState>,
    args: Vec<String>,
    timeout_secs: u64,
) -> Result<String> {
    let (code, success, stdout, stderr) =
        run_pmetal_subcommand_raw(state, args, timeout_secs).await?;
    if success {
        Ok(if stdout.is_empty() { stderr } else { stdout })
    } else {
        let msg = if !stderr.is_empty() { stderr } else { stdout };
        Err(AppError::new(if msg.is_empty() {
            match code {
                Some(c) => format!("`pmetal` exited with status {c}"),
                None => "`pmetal` terminated by signal".to_string(),
            }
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

pub(super) async fn run_cluster_preview_raw(
    state: &State<'_, AppState>,
    model: Option<String>,
    layers: Option<usize>,
    weight_gb: Option<f64>,
    kv_gb: Option<f64>,
) -> Result<String> {
    let mut args = vec!["cluster".into(), "preview".into(), "--json".into()];
    if let Some(m) = model.as_deref().map(str::trim).filter(|m| !m.is_empty()) {
        if m.starts_with('-') || m.contains('\0') {
            return Err(AppError::new("Invalid model identifier."));
        }
        args.push("--model".into());
        args.push(m.to_string());
    }
    if let Some(l) = layers {
        args.push("--layers".into());
        args.push(l.to_string());
    }
    if let Some(w) = weight_gb {
        if !w.is_finite() || w <= 0.0 {
            return Err(AppError::new("Weight footprint must be a positive number."));
        }
        args.push("--weight-gb".into());
        args.push(w.to_string());
    }
    if let Some(k) = kv_gb {
        if !k.is_finite() || k < 0.0 {
            return Err(AppError::new("KV cache budget must be non-negative."));
        }
        args.push("--kv-gb".into());
        args.push(k.to_string());
    }
    run_pmetal_subcommand(state, args, 20).await
}

#[tauri::command]
pub async fn preview_cluster_placement(
    state: State<'_, AppState>,
    model: Option<String>,
    layers: Option<usize>,
    weight_gb: Option<f64>,
    kv_gb: Option<f64>,
) -> Result<serde_json::Value> {
    let out = run_cluster_preview_raw(&state, model, layers, weight_gb, kv_gb).await?;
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
    pub test_ratio: Option<f64>,
    pub stratify: Option<String>,
    pub columns: Option<String>,
    pub pattern: Option<String>,
    pub invert: Option<bool>,
    pub complete_only: Option<bool>,
    pub min_tokens: Option<usize>,
    pub max_tokens: Option<usize>,
    pub dedup: Option<bool>,
    pub shuffle: Option<bool>,
    pub detailed: Option<bool>,
    pub split: Option<String>,
    pub limit: Option<usize>,
    pub count: Option<usize>,
    pub seed: Option<u64>,
    pub template: Option<String>,
    pub system: Option<String>,
    pub add_generation_prompt: Option<bool>,
    pub mask_prompt: Option<bool>,
}

const ALLOWED_TEMPLATES: &[&str] = &[
    "chatml", "llama3", "llama2", "mistral", "qwen", "phi", "gemma", "raw", "auto",
];

pub(super) fn validate_dataset_input(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.contains('\0') {
        return Err(AppError::new("Input path contains an invalid NUL byte."));
    }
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

fn validate_safe_option(raw: &str, label: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.contains('\0') || trimmed.starts_with('-') {
        return Err(AppError::new(format!("Invalid {label} value.")));
    }
    Ok(trimmed.to_string())
}

fn require_dataset_input(raw: Option<&str>, missing_msg: &str) -> Result<String> {
    let value = raw
        .map(validate_dataset_input)
        .transpose()?
        .filter(|s| !s.is_empty())
        .ok_or_else(|| AppError::new(missing_msg))?;
    if value.starts_with('-') {
        return Err(AppError::new("Invalid dataset path or identifier."));
    }
    Ok(value)
}

fn require_dataset_output(
    raw: Option<&str>,
    output_root: &std::path::Path,
    missing_msg: &str,
) -> Result<String> {
    let out_raw = raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| AppError::new(missing_msg))?;
    let out = crate::paths::resolve_output(out_raw, output_root)
        .map_err(|w| AppError::new(format!("Output {w}")))?;
    Ok(out.display().to_string())
}

fn push_optional_model(args: &mut Vec<String>, model: Option<&str>) -> Result<()> {
    if let Some(m) = model.map(str::trim).filter(|m| !m.is_empty()) {
        args.push(format!("--model={}", validate_safe_option(m, "model")?));
    }
    Ok(())
}

fn validate_ratio(value: f64, label: &str) -> Result<f64> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(AppError::new(format!(
            "{label} must be between 0.0 and 1.0."
        )));
    }
    Ok(value)
}

pub(super) fn build_dataset_tool_args(
    request: &DatasetToolRequest,
    output_root: &std::path::Path,
) -> Result<Vec<String>> {
    let mut args = vec!["dataset".to_string()];
    match request.action.trim() {
        "analyze" => {
            let p = require_dataset_input(request.path.as_deref(), "Choose a dataset path.")?;
            args.extend(["analyze".into(), format!("--path={p}")]);
            push_optional_model(&mut args, request.model.as_deref())?;
            if request.detailed.unwrap_or(true) {
                args.push("--detailed".into());
            }
        }
        "validate" => {
            let p = require_dataset_input(request.path.as_deref(), "Choose a dataset path.")?;
            args.extend(["validate".into(), format!("--path={p}")]);
            push_optional_model(&mut args, request.model.as_deref())?;
            if let Some(l) = request.max_seq_len {
                if l == 0 {
                    return Err(AppError::new("max_seq_len must be at least 1."));
                }
                args.extend(["--max-seq-len".into(), l.to_string()]);
            }
        }
        "convert" => {
            let p = require_dataset_input(request.path.as_deref(), "Choose an input file.")?;
            let out = require_dataset_output(
                request.output.as_deref(),
                output_root,
                "Choose an output file path.",
            )?;
            args.extend([
                "convert".into(),
                format!("--input={p}"),
                format!("--output={out}"),
            ]);
            if let Some(c) = request
                .columns
                .as_deref()
                .map(str::trim)
                .filter(|c| !c.is_empty())
            {
                args.push(format!("--columns={}", validate_safe_option(c, "columns")?));
            }
            if request.shuffle.unwrap_or(false) {
                args.push("--shuffle".into());
            }
            if let Some(seed) = request.seed {
                args.extend(["--seed".into(), seed.to_string()]);
            }
        }
        "filter" => {
            let p = require_dataset_input(request.path.as_deref(), "Choose an input dataset.")?;
            let out = require_dataset_output(
                request.output.as_deref(),
                output_root,
                "Choose an output path.",
            )?;
            if let (Some(min_t), Some(max_t)) = (request.min_tokens, request.max_tokens)
                && min_t > max_t
            {
                return Err(AppError::new("min_tokens cannot exceed max_tokens."));
            }
            args.extend([
                "filter".into(),
                format!("--input={p}"),
                format!("--output={out}"),
            ]);
            push_optional_model(&mut args, request.model.as_deref())?;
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
                if pat.contains('\0') {
                    return Err(AppError::new(
                        "Filter pattern contains an invalid NUL byte.",
                    ));
                }
                args.push(format!("--pattern={pat}"));
            }
            if request.invert.unwrap_or(false) {
                args.push("--invert".into());
            }
            if request.complete_only.unwrap_or(false) {
                args.push("--complete-only".into());
            }
        }
        "split" => {
            let p = require_dataset_input(request.path.as_deref(), "Choose an input dataset.")?;
            let out = require_dataset_output(
                request.output.as_deref(),
                output_root,
                "Choose an output directory.",
            )?;
            let val_ratio = validate_ratio(request.val_ratio.unwrap_or(0.1), "val_ratio")?;
            let test_ratio = validate_ratio(request.test_ratio.unwrap_or(0.0), "test_ratio")?;
            if val_ratio + test_ratio >= 1.0 {
                return Err(AppError::new(
                    "val_ratio + test_ratio must be less than 1.0.",
                ));
            }
            args.extend([
                "split".into(),
                format!("--input={p}"),
                format!("--output-dir={out}"),
                "--val-ratio".into(),
                val_ratio.to_string(),
                "--test-ratio".into(),
                test_ratio.to_string(),
            ]);
            if let Some(seed) = request.seed {
                args.extend(["--seed".into(), seed.to_string()]);
            }
            if let Some(stratify) = request
                .stratify
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                args.push(format!(
                    "--stratify={}",
                    validate_safe_option(stratify, "stratify")?
                ));
            }
        }
        "preview" => {
            let p = require_dataset_input(
                request.path.as_deref(),
                "Choose a dataset ID or local path to preview.",
            )?;
            args.push("preview".into());
            if let Some(split) = request
                .split
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                args.push(format!("--split={}", validate_safe_option(split, "split")?));
            }
            if let Some(limit) = request.limit {
                if limit == 0 {
                    return Err(AppError::new("limit must be at least 1."));
                }
                args.extend(["--num".into(), limit.to_string()]);
            }
            args.extend(["--".into(), p]);
        }
        "formats" => {
            args.push("formats".into());
        }
        "sample" => {
            let p = require_dataset_input(request.path.as_deref(), "Choose an input dataset.")?;
            let out = require_dataset_output(
                request.output.as_deref(),
                output_root,
                "Choose an output path.",
            )?;
            let count = request
                .count
                .filter(|&n| n > 0)
                .ok_or_else(|| AppError::new("Choose a sample count of at least 1."))?;
            args.extend([
                "sample".into(),
                format!("--input={p}"),
                format!("--output={out}"),
                "--num".into(),
                count.to_string(),
            ]);
            if let Some(seed) = request.seed {
                args.extend(["--seed".into(), seed.to_string()]);
            }
        }
        "template" => {
            let p = require_dataset_input(request.path.as_deref(), "Choose an input dataset.")?;
            let out = require_dataset_output(
                request.output.as_deref(),
                output_root,
                "Choose an output path.",
            )?;
            args.extend([
                "template".into(),
                format!("--input={p}"),
                format!("--output={out}"),
            ]);
            if let Some(tpl) = request
                .template
                .as_deref()
                .map(str::trim)
                .filter(|t| !t.is_empty())
            {
                let lower = tpl.to_ascii_lowercase();
                if !ALLOWED_TEMPLATES.contains(&lower.as_str()) {
                    return Err(AppError::new(format!(
                        "Unsupported template `{tpl}`; expected one of: {}.",
                        ALLOWED_TEMPLATES.join(", ")
                    )));
                }
                args.push(format!("--template={lower}"));
            }
            if let Some(system) = request
                .system
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if system.contains('\0') {
                    return Err(AppError::new(
                        "System message contains an invalid NUL byte.",
                    ));
                }
                args.push(format!("--system={system}"));
            }
            push_optional_model(&mut args, request.model.as_deref())?;
            if request.add_generation_prompt.unwrap_or(false) {
                args.push("--add-generation-prompt".into());
            }
            if request.mask_prompt.unwrap_or(false) {
                args.push("--mask-prompt".into());
            }
        }
        other => {
            return Err(AppError::new(format!(
                "Unsupported dataset tool `{other}`; expected analyze, validate, convert, filter, split, preview, formats, sample, or template."
            )));
        }
    }
    Ok(args)
}

#[tauri::command]
pub async fn run_dataset_tool(
    state: State<'_, AppState>,
    request: DatasetToolRequest,
) -> Result<String> {
    let args = build_dataset_tool_args(&request, &state.paths.output_root)?;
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

    fn base_req(action: &str) -> DatasetToolRequest {
        DatasetToolRequest {
            action: action.to_string(),
            path: None,
            output: None,
            model: None,
            max_seq_len: None,
            val_ratio: None,
            test_ratio: None,
            stratify: None,
            columns: None,
            pattern: None,
            invert: None,
            complete_only: None,
            min_tokens: None,
            max_tokens: None,
            dedup: None,
            shuffle: None,
            detailed: None,
            split: None,
            limit: None,
            count: None,
            seed: None,
            template: None,
            system: None,
            add_generation_prompt: None,
            mask_prompt: None,
        }
    }

    #[test]
    fn build_dataset_tool_args_supports_all_extended_actions_and_flags() {
        let dir = tempfile::tempdir().unwrap();
        let out_root = dir.path().join("out");
        let input = dir.path().join("data.jsonl").display().to_string();

        let formats = build_dataset_tool_args(&base_req("formats"), &out_root).unwrap();
        assert_eq!(formats, vec!["dataset", "formats"]);

        let mut preview = base_req("preview");
        preview.path = Some("org/repo".into());
        preview.split = Some("test".into());
        preview.limit = Some(3);
        assert_eq!(
            build_dataset_tool_args(&preview, &out_root).unwrap(),
            vec![
                "dataset",
                "preview",
                "--split=test",
                "--num",
                "3",
                "--",
                "org/repo"
            ]
        );

        let mut sample = base_req("sample");
        sample.path = Some(input.clone());
        sample.output = Some("sampled.jsonl".into());
        sample.count = Some(25);
        sample.seed = Some(7);
        let sample_args = build_dataset_tool_args(&sample, &out_root).unwrap();
        assert_eq!(sample_args[..2], ["dataset", "sample"]);
        assert!(sample_args.contains(&"--num".to_string()));
        assert!(sample_args.contains(&"25".to_string()));
        assert!(sample_args.contains(&"--seed".to_string()));
        assert!(sample_args.contains(&"7".to_string()));

        let mut tpl = base_req("template");
        tpl.path = Some(input.clone());
        tpl.output = Some("templated.jsonl".into());
        tpl.template = Some("ChatML".into());
        tpl.system = Some("Be concise.".into());
        tpl.model = Some("Qwen/Qwen3-0.6B".into());
        tpl.add_generation_prompt = Some(true);
        tpl.mask_prompt = Some(true);
        let tpl_args = build_dataset_tool_args(&tpl, &out_root).unwrap();
        assert!(tpl_args.contains(&"--template=chatml".to_string()));
        assert!(tpl_args.contains(&"--system=Be concise.".to_string()));
        assert!(tpl_args.contains(&"--model=Qwen/Qwen3-0.6B".to_string()));
        assert!(tpl_args.contains(&"--add-generation-prompt".to_string()));
        assert!(tpl_args.contains(&"--mask-prompt".to_string()));

        let mut filter = base_req("filter");
        filter.path = Some(input.clone());
        filter.output = Some("filtered.jsonl".into());
        filter.min_tokens = Some(16);
        filter.max_tokens = Some(512);
        filter.pattern = Some("-foo".into());
        filter.invert = Some(true);
        filter.complete_only = Some(true);
        filter.dedup = Some(true);
        let filter_args = build_dataset_tool_args(&filter, &out_root).unwrap();
        assert!(filter_args.contains(&"--pattern=-foo".to_string()));
        assert!(filter_args.contains(&"--invert".to_string()));
        assert!(filter_args.contains(&"--complete-only".to_string()));
        assert!(filter_args.contains(&"--dedup".to_string()));

        let mut split = base_req("split");
        split.path = Some(input);
        split.output = Some("splits".into());
        split.val_ratio = Some(0.15);
        split.test_ratio = Some(0.1);
        split.stratify = Some("category".into());
        let split_args = build_dataset_tool_args(&split, &out_root).unwrap();
        assert!(split_args.contains(&"--test-ratio".to_string()));
        assert!(split_args.contains(&"0.1".to_string()));
        assert!(split_args.contains(&"--stratify=category".to_string()));
    }

    #[test]
    fn build_dataset_tool_args_rejects_invalid_and_flag_like_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let out_root = dir.path().join("out");

        let mut bad_tpl = base_req("template");
        bad_tpl.path = Some("org/data".into());
        bad_tpl.output = Some("out.jsonl".into());
        bad_tpl.template = Some("invalid-tpl".into());
        assert!(build_dataset_tool_args(&bad_tpl, &out_root).is_err());

        let mut bad_flag = base_req("preview");
        bad_flag.path = Some("--help".into());
        assert!(build_dataset_tool_args(&bad_flag, &out_root).is_err());

        let mut bad_model = base_req("analyze");
        bad_model.path = Some("org/data".into());
        bad_model.model = Some("--exec".into());
        assert!(build_dataset_tool_args(&bad_model, &out_root).is_err());

        let mut bad_ratios = base_req("split");
        bad_ratios.path = Some("org/data".into());
        bad_ratios.output = Some("splits".into());
        bad_ratios.val_ratio = Some(0.6);
        bad_ratios.test_ratio = Some(0.5);
        assert!(build_dataset_tool_args(&bad_ratios, &out_root).is_err());

        let mut bad_tokens = base_req("filter");
        bad_tokens.path = Some("org/data".into());
        bad_tokens.output = Some("f.jsonl".into());
        bad_tokens.min_tokens = Some(100);
        bad_tokens.max_tokens = Some(50);
        assert!(build_dataset_tool_args(&bad_tokens, &out_root).is_err());

        let mut zero_sample = base_req("sample");
        zero_sample.path = Some("org/data".into());
        zero_sample.output = Some("s.jsonl".into());
        zero_sample.count = Some(0);
        assert!(build_dataset_tool_args(&zero_sample, &out_root).is_err());

        assert!(build_dataset_tool_args(&base_req("drop"), &out_root).is_err());
    }
}
