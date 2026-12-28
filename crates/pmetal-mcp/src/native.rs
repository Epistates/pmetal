//! Tools the server implements itself rather than by running a subcommand:
//! the Hub, the local model cache, job tracking and control, and talking to a
//! running `pmetal serve`.
//!
//! Each tool has an arguments struct. The struct is the tool's input schema
//! (through `schemars`) and what the call is parsed into (through `serde`, with
//! unknown fields refused), so what the schema promises and what the handler
//! accepts are one declaration.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pmetal_core::LrControlCommand;
use pmetal_core::jobs::DecideSpec;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::AsyncReadExt as _;
use turbomcp::prelude::*;

use crate::jobs::{JobManager, JobSummary, LogPage};
use crate::policy::PathPolicy;
use crate::results::{self, schema_of, structured};
use crate::serve_client;
use crate::tooldef::Hints;
use crate::util;

/// Environment variable that must be set to `"1"` to enable external MCP
/// client tools (`mcp_external_tools` and `mcp_external_call`).
pub const ALLOW_EXTERNAL_MCP_ENV: &str = "PMETAL_MCP_ALLOW_EXTERNAL_MCP";

/// Maximum concurrent `sandbox_run` executions.
const MAX_CONCURRENT_SANDBOX: usize = 2;

/// What native tools share.
pub struct Core {
    pub jobs: JobManager,
    pub policy: PathPolicy,
    /// One permit per command that may run to completion at once.
    blocking: tokio::sync::Semaphore,
    /// One permit per concurrent `sandbox_run` execution.
    sandbox: tokio::sync::Semaphore,
    /// Auto-minted API keys passed via `PMETAL_API_KEY` to `start_serve` jobs,
    /// keyed by listen port with the owning `job_id` so exit cleanup never
    /// removes a newer job's key on the same port.
    serve_api_keys: Mutex<HashMap<u16, (String, String)>>,
}

impl Core {
    pub fn new(jobs: JobManager, policy: PathPolicy) -> Self {
        let permits = jobs
            .limits()
            .max_blocking
            .max(1)
            .min(jobs.limits().max_running.max(1));
        Self {
            jobs,
            policy,
            blocking: tokio::sync::Semaphore::new(permits),
            sandbox: tokio::sync::Semaphore::new(MAX_CONCURRENT_SANDBOX),
            serve_api_keys: Mutex::new(HashMap::new()),
        }
    }

    /// Record the auto-minted bearer API key for a `start_serve` job on `port`.
    pub fn insert_serve_api_key(&self, port: u16, job_id: String, key: String) {
        self.serve_api_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(port, (job_id, key));
    }

    /// Remove the stored API key for `port` if it still belongs to `job_id`.
    pub fn remove_serve_api_key(&self, port: u16, job_id: &str) {
        let mut map = self
            .serve_api_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.get(&port).is_some_and(|(owner, _)| owner == job_id) {
            map.remove(&port);
        }
    }

    /// Retrieve the auto-minted API key (if any) for a running `start_serve`
    /// job listening on `port`.
    pub fn serve_api_key_for_port(&self, port: u16) -> Option<String> {
        self.serve_api_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&port)
            .map(|(_, key)| key.clone())
    }

    /// Run `pmetal <argv>` to completion. Each command may load a model, so only
    /// a few run at once; the rest wait their turn, and a cancelled request stops
    /// waiting.
    pub async fn run(&self, argv: &[String], ctx: &CallToolContext) -> McpResult<String> {
        // One acquire future for the whole wait: the semaphore queues in order,
        // and a fresh future on every check would go to the back each time.
        let acquire = self.blocking.acquire();
        tokio::pin!(acquire);
        let mut check = tokio::time::interval(Duration::from_millis(250));
        let _permit = loop {
            tokio::select! {
                permit = &mut acquire => {
                    break permit.map_err(|_| McpError::internal("the server is shutting down"))?;
                }
                _ = check.tick() => {
                    if ctx.base.cancellation.is_cancelled() {
                        return Err(crate::results::cancelled_error("the request was cancelled"));
                    }
                }
            }
        };
        self.jobs.run(argv, ctx).await
    }
}

/// A tool whose arguments are the struct `A`.
fn tool_for<A: JsonSchema>(name: &str, description: &str, hints: Hints) -> neutral::Tool {
    let mut schema = schema_of::<A>();
    // The arguments are an object that takes no other keys.
    if let Some(object) = schema.as_object_mut() {
        object.insert("type".into(), json!("object"));
        object.insert("additionalProperties".into(), json!(false));
        object.remove("description");
    }
    neutral::Tool::new(name, schema)
        .with_description(description)
        .with_annotations(hints.annotations())
}

fn parse<A: for<'de> Deserialize<'de>>(args: Value) -> McpResult<A> {
    let args = if args.is_null() { json!({}) } else { args };
    serde_json::from_value(args)
        .map_err(|e| McpError::invalid_params(format!("invalid arguments: {e}")))
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct NoArgs {}

/// A job to act on.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct JobArgs {
    /// Job ID returned when the job was started.
    job_id: String,
}

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

async fn device_info(_core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    parse::<NoArgs>(args)?;
    structured(&util::build_device_info_json()?)
}

// ---------------------------------------------------------------------------
// Hub
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Sort {
    Downloads,
    Likes,
    Trending,
    Updated,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct SearchArgs {
    /// Search query, e.g. 'qwen3 0.6B' or 'llama 8b instruct'.
    query: String,
    /// Most results to return (default 10).
    #[schemars(range(min = 1, max = 100))]
    limit: Option<u32>,
    /// Only models from this user or organization.
    author: Option<String>,
    /// Tags every result must have: gguf, mlx, moe, license:apache-2.0, a language.
    tags: Option<Vec<String>>,
    /// Pipeline tag (default text-generation).
    pipeline_tag: Option<String>,
    /// Result order (default downloads).
    sort: Option<Sort>,
}

async fn search_models(_core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: SearchArgs = parse(args)?;
    let mut options = pmetal_hub::SearchOptions::new(&args.query);
    options.limit = args.limit.unwrap_or(10) as usize;
    options.author = args.author;
    options.tags = args.tags.unwrap_or_default();
    if let Some(tag) = args.pipeline_tag {
        options.pipeline_tag = Some(tag);
    }
    options.sort = match args.sort.unwrap_or(Sort::Downloads) {
        Sort::Downloads => pmetal_hub::search::SearchSort::Downloads,
        Sort::Likes => pmetal_hub::search::SearchSort::Likes,
        Sort::Trending => pmetal_hub::search::SearchSort::Trending,
        Sort::Updated => pmetal_hub::search::SearchSort::Updated,
    };
    let device = util::build_device_spec().ok();
    let found = pmetal_hub::search_models_with(&options)
        .await
        .map_err(hub_error)?;
    let results: Vec<Value> = found
        .iter()
        .map(|r| {
            let fit = device
                .as_ref()
                .and_then(|d| r.fit(d, pmetal_hub::fit::DEFAULT_FIT_CONTEXT))
                .map(|fit| {
                    json!({
                        "level": fit.fit_level.label(),
                        "total_gb": fit.total_required_gb,
                        "weights_gb": fit.weights_gb,
                        "weights_measured": fit.weights_measured,
                        "context_length": fit.context_length,
                        "training_gb": fit.training_memory_gb,
                        "training_fit": fit.training_fit.label(),
                        "estimated_tps": fit.estimated_tps,
                    })
                });
            json!({
                "model_id": r.model_id,
                "downloads": r.downloads,
                "likes": r.likes,
                "pipeline_tag": r.pipeline_tag,
                "library_name": r.library_name,
                "license": r.license,
                "gated": r.gated,
                "last_modified": r.last_modified,
                "tags": r.tags,
                "estimated_params_b": r.estimated_params_b,
                "safetensors_bytes": r.safetensors_bytes,
                "fit": fit,
            })
        })
        .collect();
    structured(&json!({ "results": results }))
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Weights {
    Auto,
    Safetensors,
    Gguf,
    Pytorch,
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Verify {
    None,
    Size,
    Sha256,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct DownloadArgs {
    /// Hugging Face model ID, e.g. 'Qwen/Qwen3-0.6B'.
    model_id: String,
    /// Branch, tag or commit. Name a commit to pin the download; leave out to use
    /// a cached copy when there is one.
    revision: Option<String>,
    /// Which weights to fetch (default auto: safetensors, else GGUF, else PyTorch).
    weights: Option<Weights>,
    /// For GGUF weights, the quantization to fetch, e.g. 'Q4_K_M'.
    gguf_quant: Option<String>,
    /// How to check the files after the transfer (default size).
    verify: Option<Verify>,
    /// Report what would be fetched (commit, files, bytes) without fetching it.
    dry_run: Option<bool>,
}

fn hub_error(e: pmetal_core::PMetalError) -> McpError {
    McpError::internal(util::redact_secrets(&e.to_string()).into_owned())
}

async fn download_model(
    _core: &Core,
    args: Value,
    ctx: &CallToolContext,
) -> McpResult<neutral::CallToolResult> {
    let args: DownloadArgs = parse(args)?;
    let progress: Arc<std::sync::Mutex<Option<pmetal_hub::TransferProgress>>> =
        Arc::new(std::sync::Mutex::new(None));
    let sink = progress.clone();
    let options = pmetal_hub::DownloadOptions {
        revision: args.revision.clone(),
        weights: match args.weights.unwrap_or(Weights::Auto) {
            Weights::Auto => pmetal_hub::WeightFormat::Auto,
            Weights::Safetensors => pmetal_hub::WeightFormat::Safetensors,
            Weights::Gguf => pmetal_hub::WeightFormat::Gguf,
            Weights::Pytorch => pmetal_hub::WeightFormat::PyTorch,
        },
        gguf_quant: args.gguf_quant.clone(),
        verify: match args.verify.unwrap_or(Verify::Size) {
            Verify::None => pmetal_hub::Verification::None,
            Verify::Size => pmetal_hub::Verification::Size,
            Verify::Sha256 => pmetal_hub::Verification::Sha256,
        },
        progress: Some(Arc::new(move |p: &pmetal_hub::TransferProgress| {
            *pmetal_core::sync::locked(&sink) = Some(p.clone());
        })),
        ..pmetal_hub::DownloadOptions::default()
    };

    if args.dry_run.unwrap_or(false) {
        let plan = pmetal_hub::plan_model_download(&args.model_id, &options)
            .await
            .map_err(hub_error)?;
        return structured(&json!({
            "model_id": plan.repo_id,
            "commit": plan.commit,
            "weights": format!("{:?}", plan.model.weights),
            "total_bytes": plan.model.total_bytes(),
            "files": plan.model.files.iter().map(|f| json!({"path": f.path, "size": f.size})).collect::<Vec<_>>(),
        }));
    }

    let download = pmetal_hub::download_model_with(&args.model_id, &options);
    tokio::pin!(download);
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    let mut last_reported_bytes: Option<u64> = None;
    let path = loop {
        tokio::select! {
            result = &mut download => break result.map_err(hub_error)?,
            _ = tick.tick() => {
                if ctx.base.cancellation.is_cancelled() {
                    // Dropping the future stops the transfer; what arrived stays
                    // in the cache's in-progress area.
                    return Err(crate::results::cancelled_error("the download was cancelled"));
                }
                if ctx.progress.is_requested() {
                    let snapshot = pmetal_core::sync::locked(&progress).clone();
                    if let Some(p) = snapshot
                        && last_reported_bytes.is_none_or(|prev| p.bytes_done > prev)
                    {
                        last_reported_bytes = Some(p.bytes_done);
                        let message = format!(
                            "{} of {} files, {} of {}{}",
                            p.files_done,
                            p.total_files,
                            pmetal_core::format::human_size(p.bytes_done),
                            pmetal_core::format::human_size(p.total_bytes),
                            p.current_file.as_deref().map(|f| format!(", {f}")).unwrap_or_default(),
                        );
                        ctx.progress
                            .report(p.bytes_done as f64, Some(p.total_bytes as f64), Some(&message))
                            .await;
                    }
                }
            }
        }
    };
    let commit = path.file_name().map(|n| n.to_string_lossy().into_owned());
    structured(&json!({
        "model_id": args.model_id,
        "path": path.display().to_string(),
        "commit": commit,
    }))
}

async fn list_local_models(_core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    parse::<NoArgs>(args)?;
    let models = tokio::task::spawn_blocking(|| {
        let cache = pmetal_hub::cache_dir();
        // The models the Hub cache holds a finished snapshot of, as every
        // other surface lists them; a partial download is not a model yet.
        pmetal_hub::list_cached_models_in(&cache)
            .into_iter()
            .map(|model| {
                json!({
                    "model_id": model.repo_id,
                    "path": model.snapshot.display().to_string(),
                    "complete": true,
                    "snapshots": pmetal_hub::local::cached_snapshots(&cache, &model.repo_id),
                    "size_gb": pmetal_hub::local::dir_size(&model.snapshot) as f64
                        / (1024.0 * 1024.0 * 1024.0),
                })
            })
            .collect::<Vec<Value>>()
    })
    .await
    .map_err(|e| McpError::internal(format!("listing the cache failed: {e}")))?;
    structured(
        &json!({ "cache_dir": pmetal_hub::cache_dir().display().to_string(), "models": models }),
    )
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ModelArgs {
    /// Model ID of a cached model, or a local model directory.
    model: String,
}

/// The directory of a model that is on this machine: a local path, or a
/// complete copy in the cache.
fn local_model_dir(policy: &PathPolicy, model: &str) -> McpResult<PathBuf> {
    let reference = policy
        .check_reference("model", model)
        .map_err(McpError::invalid_params)?;
    let path = Path::new(&reference);
    if path.is_absolute() && path.is_dir() {
        return Ok(path.to_path_buf());
    }
    pmetal_hub::find_cached_model(&reference).ok_or_else(|| {
        McpError::invalid_params(format!(
            "{model} is not on this machine. Download it first with download_model"
        ))
    })
}

async fn model_info(policy: &PathPolicy, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: ModelArgs = parse(args)?;
    let dir = local_model_dir(policy, &args.model)?;
    let config_path = dir.join("config.json");
    // Ensure config.json is not a symlink escaping the allowed directory.
    let canonical_dir = dir
        .canonicalize()
        .map_err(|e| McpError::invalid_params(format!("cannot access {}: {e}", dir.display())))?;
    let canonical_cfg = config_path.canonicalize().map_err(|e| {
        McpError::invalid_params(format!("cannot read {}: {e}", config_path.display()))
    })?;
    if !canonical_cfg.starts_with(&canonical_dir) {
        return Err(McpError::invalid_params(
            "config.json resolves outside the model directory",
        ));
    }
    let meta = tokio::fs::metadata(&canonical_cfg).await.map_err(|e| {
        McpError::invalid_params(format!("cannot read {}: {e}", config_path.display()))
    })?;
    if meta.len() > 4 * 1024 * 1024 {
        return Err(McpError::invalid_params("config.json is larger than 4 MiB"));
    }
    let bytes = tokio::fs::read(&canonical_cfg).await.map_err(|e| {
        McpError::invalid_params(format!("cannot read {}: {e}", config_path.display()))
    })?;
    if bytes.len() > 4 * 1024 * 1024 {
        return Err(McpError::invalid_params("config.json is larger than 4 MiB"));
    }
    let config: Value = serde_json::from_slice(&bytes)
        .map_err(|e| McpError::invalid_params(format!("invalid config.json: {e}")))?;
    structured(&json!({
        "model": args.model,
        "path": dir.display().to_string(),
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "hidden_size": config.get("hidden_size"),
        "intermediate_size": config.get("intermediate_size"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "num_attention_heads": config.get("num_attention_heads"),
        "num_key_value_heads": config.get("num_key_value_heads"),
        "vocab_size": config.get("vocab_size"),
        "max_position_embeddings": config.get("max_position_embeddings"),
        "rope_theta": config.get("rope_theta"),
        "torch_dtype": config.get("torch_dtype"),
        "num_experts": config.get("num_local_experts").or(config.get("num_experts")),
        "num_experts_per_tok": config.get("num_experts_per_tok"),
        "tie_word_embeddings": config.get("tie_word_embeddings"),
        "full_config": config,
    }))
}

async fn verify_model(policy: &PathPolicy, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: ModelArgs = parse(args)?;
    let dir = local_model_dir(policy, &args.model)?;
    let report = tokio::task::spawn_blocking({
        let dir = dir.clone();
        move || pmetal_hub::verify_model_dir(&dir)
    })
    .await
    .map_err(|e| McpError::internal(format!("verification failed: {e}")))?;
    structured(&json!({
        "model": args.model,
        "path": dir.display().to_string(),
        "complete": report.is_complete(),
        "loadable": report.is_loadable_language_model(),
        "format": report.format.map(|f| format!("{f:?}")),
        "weight_files": report.weight_files.len(),
        "weight_bytes": report.weight_bytes,
        "problems": report.problems,
        "warnings": report.warnings,
    }))
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct EvictArgs {
    /// Model ID to remove from the cache, e.g. 'Qwen/Qwen3-0.6B'.
    model_id: String,
}

async fn delete_local_model(
    policy: &PathPolicy,
    args: Value,
) -> McpResult<neutral::CallToolResult> {
    let args: EvictArgs = parse(args)?;
    // Only a Hub ID names something in the cache; a path is not a model to evict.
    let id = policy
        .check_reference("model_id", &args.model_id)
        .map_err(McpError::invalid_params)?;
    if Path::new(&id).is_absolute() || id.matches('/').count() != 1 || id.contains(':') {
        return Err(McpError::invalid_params(
            "model_id must be a Hub ID of the form owner/name",
        ));
    }
    let existed = pmetal_hub::find_cached_model(&id).is_some();
    pmetal_hub::evict_model(&id).map_err(hub_error)?;
    structured(&json!({ "model_id": id, "removed": existed }))
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct FitArgs {
    /// Model ID or local path.
    model: String,
    /// Context length in tokens (default 4096).
    #[schemars(range(min = 1, max = 4194304))]
    context_length: Option<u32>,
    /// Estimate the model at this quantization (fp16, q4_k_m, fp8, ...) instead
    /// of the one it is published in.
    quantization: Option<String>,
}

async fn model_fit(policy: &PathPolicy, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: FitArgs = parse(args)?;
    let context = args
        .context_length
        .unwrap_or(pmetal_hub::fit::DEFAULT_FIT_CONTEXT);
    let reference = policy
        .check_reference("model", &args.model)
        .map_err(McpError::invalid_params)?;
    let (mut spec, source) = match local_dir_of(&reference) {
        Some(dir) => (
            pmetal_hub::fit::model_spec_from_dir(&dir).ok_or_else(|| {
                McpError::invalid_params(format!("{} has no readable config.json", dir.display()))
            })?,
            "local",
        ),
        None => {
            let meta = pmetal_hub::search::fetch_model_meta(&reference, None)
                .await
                .map_err(hub_error)?;
            (meta.model_spec(context), "hub")
        }
    };
    spec = spec.with_context(context);
    if let Some(q) = &args.quantization {
        // The weights as published say nothing about another format's size.
        spec.quantization = q.clone();
        spec.weight_bytes = None;
    }
    // A headless client can still plan memory. Leave capacity, fit and
    // throughput unknown until Metal reports a working set and bandwidth.
    let (memory, fit) = pmetal_hub::fit::plan_fit(&spec, util::build_device_spec().ok().as_ref());
    let notes = match &fit {
        Some(f) => &f.notes,
        None => &memory.notes,
    };
    structured(&json!({
        "model": args.model,
        "source": source,
        "metal_available": fit.is_some(),
        "params_b": spec.params_b,
        "quantization": spec.quantization,
        "context_length": context,
        "inference": {
            "fit_level": fit.as_ref().map(|f| f.fit_level.label()),
            "total_required_gb": memory.total_required_gb,
            "weights_gb": memory.weights_gb,
            "weights_measured": memory.weights_measured,
            "kv_cache_gb": memory.kv_cache_gb,
            "overhead_gb": memory.overhead_gb,
            "available_gb": fit.as_ref().map(|f| f.available_gb),
            "utilization_pct": fit.as_ref().map(|f| f.utilization_pct),
            "estimated_tps": fit.as_ref().map(|f| f.estimated_tps),
        },
        "training": {
            "fit_level": fit.as_ref().map(|f| f.training_fit.label()),
            "memory_gb": memory.training_memory_gb,
            "recommended_batch_size": fit.as_ref().map(|f| f.recommended_batch_size),
        },
        "notes": notes,
    }))
}

/// The directory a reference names or a cached model sits in, if it is here.
fn local_dir_of(reference: &str) -> Option<PathBuf> {
    let path = Path::new(reference);
    if path.is_absolute() && path.is_dir() {
        return Some(path.to_path_buf());
    }
    pmetal_hub::find_cached_model(reference)
}

// ---------------------------------------------------------------------------
// Output directories
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct InspectArgs {
    /// A job's output directory, or a model directory.
    path: String,
}

async fn inspect_output(policy: &PathPolicy, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: InspectArgs = parse(args)?;
    let root = policy
        .check_path("path", &args.path)
        .map_err(McpError::invalid_params)?;
    let report = tokio::task::spawn_blocking(move || inspect_dir(&root))
        .await
        .map_err(|e| McpError::internal(format!("inspection failed: {e}")))??;
    structured(&report)
}

fn inspect_dir(root: &Path) -> McpResult<Value> {
    const MAX_ENTRIES: usize = 200;
    const MAX_DEPTH: usize = 3;
    if !root.is_dir() {
        return Err(McpError::invalid_params(format!(
            "{} is not a directory",
            root.display()
        )));
    }
    let canonical_root = root
        .canonicalize()
        .map_err(|e| McpError::invalid_params(format!("cannot access {}: {e}", root.display())))?;
    let mut files = Vec::new();
    let mut truncated = false;
    let mut stack = vec![(canonical_root.clone(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            // Never follow symlinks: a symlink inside an output directory must
            // not leak metadata or contents outside the allowed root.
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            let path = entry.path();
            if ft.is_dir() {
                if depth + 1 < MAX_DEPTH {
                    stack.push((path, depth + 1));
                }
            } else if files.len() < MAX_ENTRIES {
                let relative = path.strip_prefix(&canonical_root).unwrap_or(&path);
                files.push(json!({"path": relative.display().to_string(), "bytes": meta.len()}));
            } else {
                truncated = true;
            }
        }
    }
    let safe_child = |name: &str| -> Option<PathBuf> {
        let real = canonical_root.join(name).canonicalize().ok()?;
        real.starts_with(&canonical_root).then_some(real)
    };
    let adapter_config = safe_child("adapter_config.json").and_then(|p| read_json_small(&p));
    let run_manifest = safe_child("run_manifest.json").and_then(|p| read_json_small(&p));
    let last_metrics = safe_child("metrics.jsonl").and_then(|p| last_jsonl_record(&p));
    let has = |name: &str| safe_child(name).is_some();
    Ok(json!({
        "path": root.display().to_string(),
        "files": files,
        "truncated": truncated,
        "has_adapter": has("adapter_config.json") || has("adapter_model.safetensors") || has("lora_weights.safetensors"),
        "has_model_config": has("config.json"),
        "adapter_config": adapter_config,
        "run_manifest": run_manifest,
        "last_metrics": last_metrics,
    }))
}

fn read_json_small(path: &Path) -> Option<Value> {
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() > 1024 * 1024 {
        return None;
    }
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// The last step record of a JSONL metrics file, reading only its end.
fn last_jsonl_record(path: &Path) -> Option<Value> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let window = len.min(64 * 1024);
    file.seek(SeekFrom::Start(len - window)).ok()?;
    let mut buf = Vec::new();
    file.take(window).read_to_end(&mut buf).ok()?;
    String::from_utf8_lossy(&buf)
        .lines()
        .rev()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|v| v.get("step").is_some())
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize, JsonSchema)]
struct JobList {
    jobs: Vec<JobSummary>,
}

async fn list_jobs(core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    parse::<NoArgs>(args)?;
    structured(&JobList {
        jobs: core.jobs.list_summaries(),
    })
}

async fn job_status(core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: JobArgs = parse(args)?;
    structured(&core.jobs.get_summary(&args.job_id)?)
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct LogsArgs {
    /// Job ID returned when the job was started.
    job_id: String,
    /// Most recent lines to return (default 50, max 1000).
    #[schemars(range(min = 1, max = 1000))]
    tail: Option<u32>,
    /// Only lines after this position: pass the `next_since` of an earlier call
    /// to read what a job has printed since.
    since: Option<u64>,
}

#[derive(Debug, Serialize, JsonSchema)]
struct Logs {
    job_id: String,
    #[serde(flatten)]
    page: LogPage,
}

async fn job_logs(core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: LogsArgs = parse(args)?;
    let page = core.jobs.get_logs(
        &args.job_id,
        args.tail.unwrap_or(50).clamp(1, 1000) as usize,
        args.since,
    )?;
    structured(&Logs {
        job_id: args.job_id,
        page,
    })
}

async fn stop_job(core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: JobArgs = parse(args)?;
    core.jobs.stop(&args.job_id).await?;
    structured(&json!({
        "job_id": args.job_id,
        "status": "stopped",
        "message": "The job and its process group have stopped.",
    }))
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct SetLrArgs {
    /// Job ID of the running training job.
    job_id: String,
    /// New learning rate, e.g. 1e-5.
    #[schemars(range(min = 1e-12, max = 1.0))]
    lr: f64,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ReduceLrArgs {
    /// Job ID of the running training job.
    job_id: String,
    /// Factor to multiply the learning rate by, e.g. 0.5 to halve it.
    #[schemars(range(min = 0.01, max = 1.0))]
    factor: f64,
}

/// What a training job reads from its control file.
fn send_control(
    core: &Core,
    job_id: &str,
    command: &LrControlCommand,
) -> McpResult<neutral::CallToolResult> {
    let (subcommand, dir) = core.jobs.running_output(job_id)?;
    if !CONTROLLABLE.contains(&subcommand.as_str()) {
        return Err(McpError::invalid_request(format!(
            "`{subcommand}` jobs do not read learning-rate control; \
             it works on {}",
            CONTROLLABLE.join(", ")
        )));
    }
    pmetal_core::write_lr_control(&dir, command).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            McpError::transport(
                "the job has not read the previous control command yet; try again in a few seconds",
            )
        } else {
            McpError::internal(format!(
                "failed to write the control file in {}: {e}",
                dir.display()
            ))
        }
    })?;
    structured(&json!({
        "job_id": job_id,
        "requested": command,
        "message": "Takes effect within about 10 training steps.",
    }))
}

/// The subcommands whose training loop polls the control file.
const CONTROLLABLE: &[&str] = &["train", "distill", "grpo", "rlkd"];

async fn job_set_lr(core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: SetLrArgs = parse(args)?;
    send_control(
        core,
        &args.job_id,
        &LrControlCommand::SetLr { value: args.lr },
    )
}

async fn job_reduce_lr(core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: ReduceLrArgs = parse(args)?;
    send_control(
        core,
        &args.job_id,
        &LrControlCommand::ReduceLr {
            factor: args.factor,
        },
    )
}

async fn job_reset_lr(core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: JobArgs = parse(args)?;
    send_control(core, &args.job_id, &LrControlCommand::ResetLr)
}

async fn job_save_checkpoint(core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: JobArgs = parse(args)?;
    send_control(core, &args.job_id, &LrControlCommand::SaveCheckpoint)
}

async fn job_graceful_stop(core: &Core, args: Value) -> McpResult<neutral::CallToolResult> {
    let args: JobArgs = parse(args)?;
    send_control(core, &args.job_id, &LrControlCommand::GracefulStop)
}

// ---------------------------------------------------------------------------
// Talking to a running server
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ChatArgs {
    /// User message.
    message: String,
    /// Port of the `pmetal serve` instance on this machine (default 8080).
    #[schemars(range(min = 1024, max = 65535))]
    port: Option<u32>,
    /// System prompt.
    system: Option<String>,
    /// Sampling temperature (the server's default when left out).
    #[schemars(range(min = 0.0, max = 2.0))]
    temperature: Option<f64>,
    /// Most tokens to generate (the server's default when left out).
    #[schemars(range(min = 1))]
    max_tokens: Option<u32>,
    /// Reasoning effort level for thinking models (e.g. "low", "medium", "high", "xhigh").
    reasoning_effort: Option<String>,
    /// Extra chat template kwargs (e.g. {"enable_thinking": false, "preserve_thinking": true}).
    chat_template_kwargs: Option<serde_json::Map<String, Value>>,
}

async fn chat(
    core: &Core,
    args: Value,
    ctx: &CallToolContext,
) -> McpResult<neutral::CallToolResult> {
    let args: ChatArgs = parse(args)?;
    let mut messages = Vec::new();
    if let Some(system) = &args.system {
        messages.push(json!({"role": "system", "content": system}));
    }
    messages.push(json!({"role": "user", "content": args.message}));
    let mut body = json!({ "messages": messages });
    if let Some(t) = args.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(m) = args.max_tokens {
        body["max_tokens"] = json!(m);
    }
    if let Some(effort) = &args.reasoning_effort {
        body["reasoning_effort"] = json!(effort);
    }
    if let Some(kwargs) = &args.chat_template_kwargs {
        body["chat_template_kwargs"] = Value::Object(kwargs.clone());
    }
    let port = args.port.unwrap_or(8080);
    let token = serve_client::checked_port(port)
        .ok()
        .and_then(|p| core.serve_api_key_for_port(p));
    let reply = serve_client::post_json_with_auth(
        port,
        "/v1/chat/completions",
        &body,
        token.as_deref(),
        ctx,
    )
    .await?;
    let result: Value = serde_json::from_str(&reply)
        .map_err(|e| McpError::internal(format!("invalid response from serve: {e}")))?;
    let choice = result.pointer("/choices/0");
    let content = choice
        .and_then(|c| c.pointer("/message/content"))
        .and_then(Value::as_str);
    let reasoning_content = choice
        .and_then(|c| c.pointer("/message/reasoning_content"))
        .and_then(Value::as_str);
    let Some(content) = content else {
        return structured(&json!({ "response": result }));
    };
    let details = json!({
        "content": content,
        "reasoning_content": reasoning_content,
        "finish_reason": choice.and_then(|c| c.get("finish_reason")),
        "model": result.get("model"),
        "usage": result.get("usage"),
    });
    Ok(results::with_structured(results::text(content), details))
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct DecideArgs {
    /// Decision model ID or path (e.g. Cloudflare/clef-flash), loaded for this
    /// call. Leave out when port is given.
    model: Option<String>,
    /// Request body as a JSON string: {"model", "state", "questions": {id:
    /// {"type": "noul"|"choice"|"score", "instructions", "criteria"}}}.
    request: String,
    /// Longest prompt in tokens (default 16384). For a server, set it when
    /// starting the server.
    #[schemars(range(min = 1, max = 1048576))]
    max_length: Option<u32>,
    /// Port of a running decision-model server (start_serve) to ask instead of
    /// loading the model. Its images must be base64, not file paths.
    #[schemars(range(min = 1024, max = 65535))]
    port: Option<u32>,
}

async fn decide(
    core: &Core,
    policy: &PathPolicy,
    args: Value,
    ctx: &CallToolContext,
) -> McpResult<neutral::CallToolResult> {
    let args: DecideArgs = parse(args)?;
    let body = serde_json::from_str::<Value>(&args.request)
        .map_err(|e| McpError::invalid_params(format!("request is not JSON: {e}")))?;
    match (args.model, args.port) {
        (Some(_), Some(_)) => Err(McpError::invalid_params(
            "give model or port, not both: a server answers with the model it serves",
        )),
        (None, None) => Err(McpError::invalid_params(
            "give model to load it for this call, or port to ask a running server",
        )),
        (None, Some(port)) => {
            if args.max_length.is_some() {
                return Err(McpError::invalid_params(
                    "max_length is the server's: set it when starting the server",
                ));
            }
            let token = serve_client::checked_port(port)
                .ok()
                .and_then(|p| core.serve_api_key_for_port(p));
            let reply = serve_client::post_json_with_auth(
                port,
                "/v1/systemone",
                &body,
                token.as_deref(),
                ctx,
            )
            .await?;
            Ok(results::text(reply))
        }
        (Some(model), None) => {
            let model = policy
                .check_reference("model", &model)
                .map_err(McpError::invalid_params)?;
            let staged = crate::staging::stage_private_file("decide", args.request.as_bytes())
                .map_err(|e| McpError::internal(format!("cannot stage the request: {e}")))?;
            let mut spec = DecideSpec {
                model,
                request: staged.path().display().to_string(),
                max_length: args
                    .max_length
                    .map_or(DecideSpec::default().max_length, |n| n as usize),
                compact: true,
            };
            let argv = {
                use pmetal_core::JobFields as _;
                spec.normalize().map_err(|errors| {
                    McpError::invalid_params(format!(
                        "validation failed: {}",
                        errors
                            .iter()
                            .map(|e| format!("{}: {}", e.field, e.message))
                            .collect::<Vec<_>>()
                            .join("; ")
                    ))
                })?;
                let mut argv = vec![DecideSpec::subcommand().to_string()];
                argv.extend(spec.to_argv());
                argv
            };
            let output = core.run(&argv, ctx).await;
            drop(staged);
            output.map(results::text)
        }
    }
}

/// Arguments for running Python or Bash inside the Seatbelt sandbox.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct SandboxRunArgs {
    /// Tool kind: `"python"` or `"bash"`.
    kind: String,
    /// Python source or bash command to execute.
    code: String,
    /// Timeout in seconds (default 15, max 120).
    #[serde(default)]
    timeout_secs: Option<u64>,
}

/// Arguments for listing tools configured in `~/.pmetal/mcp.json`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct McpExternalListArgs {}

/// Arguments for calling a remote tool configured in `~/.pmetal/mcp.json`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct McpExternalCallArgs {
    /// Namespaced `<server>::<tool>` identifier from `mcp_external_tools`.
    tool: String,
    /// Tool arguments JSON object.
    #[serde(default)]
    arguments: Value,
}

/// Kills the spawned sandbox process group if the caller drops or cancels early.
struct SandboxGroupGuard {
    pid: Option<u32>,
}

impl SandboxGroupGuard {
    fn disarm(&mut self) {
        self.pid = None;
    }
}

impl Drop for SandboxGroupGuard {
    fn drop(&mut self) {
        if let Some(pid) = self.pid.take() {
            let _ = pmetal_supervisor::kill_group(pid);
        }
    }
}

async fn drain_bounded_stream<R: tokio::io::AsyncRead + Unpin>(
    mut reader: R,
    cap: usize,
) -> (Vec<u8>, bool) {
    let mut out = Vec::new();
    let mut truncated = false;
    let mut buf = [0u8; 4096];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if out.len() < cap {
                    let take = (cap - out.len()).min(n);
                    out.extend_from_slice(&buf[..take]);
                    if take < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
        }
    }
    (out, truncated)
}

/// Private temporary workspace removed when dropped.
struct SandboxScratchDir {
    path: PathBuf,
}

impl SandboxScratchDir {
    fn create() -> std::io::Result<Self> {
        let path = std::env::temp_dir().join(format!(
            "pmetal-mcp-sandbox-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt as _;
            builder.mode(0o700);
        }
        builder.create(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for SandboxScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

async fn sandbox_run(
    core: &Core,
    args: Value,
    ctx: &CallToolContext,
) -> McpResult<neutral::CallToolResult> {
    let args: SandboxRunArgs = parse(args)?;
    let kind = args.kind.trim().to_ascii_lowercase();
    if !matches!(kind.as_str(), "python" | "bash" | "sh") {
        return Err(McpError::invalid_params(format!(
            "unsupported sandbox kind '{kind}' (expected python or bash)"
        )));
    }

    // Gate concurrent sandbox executions and respect cancellation while queued.
    let acquire = core.sandbox.acquire();
    tokio::pin!(acquire);
    let mut check = tokio::time::interval(Duration::from_millis(250));
    let _permit = loop {
        tokio::select! {
            permit = &mut acquire => {
                break permit.map_err(|_| McpError::internal("the server is shutting down"))?;
            }
            _ = check.tick() => {
                if ctx.base.cancellation.is_cancelled() {
                    return Err(crate::results::cancelled_error("the request was cancelled"));
                }
            }
        }
    };

    let mut pol = pmetal_supervisor::sandbox::SandboxPolicy::default();
    if let Some(secs) = args.timeout_secs {
        pol.timeout = Duration::from_secs(secs.clamp(1, 120));
    }
    let timeout = pol.timeout;
    let output_cap = pol
        .max_output_bytes
        .clamp(1024, pmetal_supervisor::sandbox::MAX_OUTPUT_BYTES);

    let scratch = SandboxScratchDir::create()
        .map_err(|e| McpError::internal(format!("sandbox tempdir failed: {e}")))?;
    let (program, cmd_args) = match kind.as_str() {
        "python" => {
            let script_path = scratch.path().join("script.py");
            tokio::fs::write(&script_path, args.code.as_bytes())
                .await
                .map_err(|e| McpError::internal(format!("sandbox script write failed: {e}")))?;
            let script_arg = script_path
                .canonicalize()
                .unwrap_or(script_path)
                .to_string_lossy()
                .into_owned();
            ("python3", vec!["-I".to_owned(), script_arg])
        }
        _ => (
            "/bin/bash",
            vec![
                "--noprofile".to_owned(),
                "--norc".to_owned(),
                "-c".to_owned(),
                args.code,
            ],
        ),
    };

    let (launcher, launcher_args) =
        pmetal_supervisor::sandbox::wrap_command_args(program, &cmd_args, &pol, scratch.path())
            .map_err(|e| McpError::internal(format!("sandbox failed: {e}")))?;
    let work_dir = scratch
        .path()
        .canonicalize()
        .unwrap_or_else(|_| scratch.path().to_path_buf());

    let mut cmd = tokio::process::Command::new(&launcher);
    cmd.args(&launcher_args)
        .current_dir(&work_dir)
        .env_clear()
        .env(
            "PATH",
            "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        )
        .env("HOME", &work_dir)
        .env("TMPDIR", &work_dir)
        .env("LANG", "C.UTF-8")
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    pmetal_supervisor::sandbox::attach_rlimits(cmd.as_std_mut(), &pol, timeout);

    let start = Instant::now();
    let mut child = cmd
        .spawn()
        .map_err(|e| McpError::internal(format!("sandbox spawn failed: {e}")))?;
    let pid = child.id();
    let mut guard = SandboxGroupGuard { pid };

    let stdout_task = child
        .stdout
        .take()
        .map(|s| tokio::spawn(drain_bounded_stream(s, output_cap)));
    let stderr_task = child
        .stderr
        .take()
        .map(|s| tokio::spawn(drain_bounded_stream(s, output_cap)));

    let sleep = tokio::time::sleep(timeout);
    tokio::pin!(sleep);
    let mut cancel_tick = tokio::time::interval(Duration::from_millis(100));

    enum WaitOutcome {
        Exited(Option<i32>),
        TimedOut,
        Cancelled,
    }

    let outcome = loop {
        tokio::select! {
            status = child.wait() => {
                guard.disarm();
                if let Some(p) = pid {
                    let _ = pmetal_supervisor::kill_group_only(p);
                }
                let code = status
                    .map_err(|e| McpError::internal(format!("sandbox wait failed: {e}")))?
                    .code();
                break WaitOutcome::Exited(code);
            }
            () = &mut sleep => {
                if let Some(p) = pid {
                    let _ = pmetal_supervisor::kill_group(p);
                }
                let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
                guard.disarm();
                break WaitOutcome::TimedOut;
            }
            _ = cancel_tick.tick() => {
                if ctx.base.cancellation.is_cancelled() {
                    if let Some(p) = pid {
                        let _ = pmetal_supervisor::kill_group(p);
                    }
                    let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
                    guard.disarm();
                    break WaitOutcome::Cancelled;
                }
            }
        }
    };

    let drain_grace = Duration::from_secs(2);
    let (stdout_bytes, out_trunc) = match stdout_task {
        Some(mut task) => match tokio::time::timeout(drain_grace, &mut task).await {
            Ok(Ok(pair)) => pair,
            _ => {
                task.abort();
                (Vec::new(), false)
            }
        },
        None => (Vec::new(), false),
    };
    let (stderr_bytes, err_trunc) = match stderr_task {
        Some(mut task) => match tokio::time::timeout(drain_grace, &mut task).await {
            Ok(Ok(pair)) => pair,
            _ => {
                task.abort();
                (Vec::new(), false)
            }
        },
        None => (Vec::new(), false),
    };

    if matches!(outcome, WaitOutcome::Cancelled) {
        return Err(crate::results::cancelled_error(
            "the sandbox execution was cancelled",
        ));
    }

    let (exit_code, timed_out) = match outcome {
        WaitOutcome::Exited(code) => (code, false),
        WaitOutcome::TimedOut => (None, true),
        WaitOutcome::Cancelled => unreachable!(),
    };
    let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    let ok = exit_code == Some(0) && !timed_out;
    structured(&json!({
        "ok": ok,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "truncated": out_trunc || err_trunc,
        "duration_ms": duration_ms,
        "stdout": String::from_utf8_lossy(&stdout_bytes),
        "stderr": String::from_utf8_lossy(&stderr_bytes),
    }))
}

fn check_external_mcp_enabled(env_val: Option<&str>) -> McpResult<()> {
    if env_val == Some("1") {
        Ok(())
    } else {
        Err(McpError::invalid_request(format!(
            "external MCP tools are disabled by default. Set {ALLOW_EXTERNAL_MCP_ENV}=1 \
             in the server's environment to enable ~/.pmetal/mcp.json"
        )))
    }
}

fn load_pinned_mcp_config() -> McpResult<crate::client::McpServersConfig> {
    let path = crate::client::McpServersConfig::default_path()
        .ok_or_else(|| McpError::internal("cannot locate ~/.pmetal/mcp.json"))?;
    load_pinned_mcp_config_at(&path)
}

fn load_pinned_mcp_config_at(path: &Path) -> McpResult<crate::client::McpServersConfig> {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(McpError::invalid_params(format!(
            "refusing to read symlinked MCP config {}",
            path.display()
        )));
    }
    crate::client::McpServersConfig::load_or_empty(path)
        .map_err(|e| McpError::invalid_params(format!("failed reading {}: {e}", path.display())))
}

async fn mcp_external_tools(
    args: Value,
    ctx: &CallToolContext,
) -> McpResult<neutral::CallToolResult> {
    let _args: McpExternalListArgs = parse(args)?;
    let allow = std::env::var(ALLOW_EXTERNAL_MCP_ENV).ok();
    check_external_mcp_enabled(allow.as_deref())?;
    let cfg = load_pinned_mcp_config()?;
    let tools =
        crate::client::list_configured_tools_with_cancel(&cfg, Some(&ctx.base.cancellation)).await;
    structured(&json!({ "tools": tools }))
}

async fn mcp_external_call(
    args: Value,
    ctx: &CallToolContext,
) -> McpResult<neutral::CallToolResult> {
    let args: McpExternalCallArgs = parse(args)?;
    let allow = std::env::var(ALLOW_EXTERNAL_MCP_ENV).ok();
    check_external_mcp_enabled(allow.as_deref())?;
    let cfg = load_pinned_mcp_config()?;
    let reply = crate::client::call_configured_tool_with_cancel(
        &cfg,
        &args.tool,
        args.arguments,
        Some(&ctx.base.cancellation),
    )
    .await
    .map_err(McpError::internal)?;
    structured(&reply)
}

// ---------------------------------------------------------------------------
// The registry
// ---------------------------------------------------------------------------

/// Every native tool's definition.
pub fn definitions() -> Vec<neutral::Tool> {
    let mut tools = vec![
        tool_for::<NoArgs>(
            "device_info",
            "Get Apple Silicon device information: GPU architecture, ANE cores, memory bandwidth, NAX support and unified memory capacity.",
            Hints::READ,
        ),
        tool_for::<SearchArgs>(
            "search_models",
            "Search Hugging Face Hub for models. Returns IDs, sizes, downloads and whether each fits this device's memory for inference and training.",
            Hints::READ.open_world(),
        ),
        tool_for::<DownloadArgs>(
            "download_model",
            "Download a model from Hugging Face Hub to the local cache and return where it is. Verifies the files; pin a commit with revision. With dry_run, reports what would be fetched. May take several minutes for large models.",
            Hints::CREATE.idempotent(true).open_world(),
        ),
        tool_for::<NoArgs>(
            "list_local_models",
            "List models in the local Hugging Face cache, with whether each is complete and how large it is.",
            Hints::READ,
        ),
        tool_for::<ModelArgs>(
            "model_info",
            "Read a local or cached model's config.json: architecture, hidden size, layers, heads, vocabulary, experts.",
            Hints::READ,
        ),
        tool_for::<ModelArgs>(
            "verify_model",
            "Check that a local or cached model is complete: every weight file present and as long as its header says.",
            Hints::READ,
        ),
        tool_for::<EvictArgs>(
            "delete_local_model",
            "Remove a model from the local Hugging Face cache.",
            Hints::READ.destructive(),
        ),
        tool_for::<FitArgs>(
            "model_fit",
            "Estimate the memory a model needs on this device and how fast it would run: inference and training memory, KV cache, tokens per second, fit level. Optionally at another quantization.",
            Hints::READ.open_world(),
        ),
        tool_for::<InspectArgs>(
            "inspect_output",
            "Inspect a training job's output directory or a model directory: files and sizes, adapter configuration, the last recorded training step.",
            Hints::READ,
        ),
        tool_for::<NoArgs>(
            "list_jobs",
            "List background jobs (training, distillation, GRPO, serving, ...) with their status and metrics, newest first.",
            Hints::READ,
        ),
        tool_for::<JobArgs>(
            "job_status",
            "Get a background job's status, exit code, timing and training metrics (step, loss, learning rate, tokens per second).",
            Hints::READ,
        ),
        tool_for::<LogsArgs>(
            "job_logs",
            "Get a background job's recent output, stdout and stderr in the order printed. Pass since to read only what is new.",
            Hints::READ,
        ),
        tool_for::<JobArgs>(
            "stop_job",
            "Stop a running background job: SIGTERM to its process group, SIGKILL if it does not exit.",
            Hints::READ.destructive().idempotent(true),
        ),
        tool_for::<SetLrArgs>(
            "job_set_lr",
            "Set the learning rate of a running training job (train, distill, grpo, rlkd). Takes effect within about 10 steps.",
            Hints::CREATE.idempotent(true),
        ),
        tool_for::<ReduceLrArgs>(
            "job_reduce_lr",
            "Multiply the learning rate of a running training job by a factor, e.g. 0.5 to halve it.",
            Hints::CREATE,
        ),
        tool_for::<JobArgs>(
            "job_reset_lr",
            "Return a running training job's learning rate to its schedule, clearing adaptive and manual adjustments.",
            Hints::CREATE.idempotent(true),
        ),
        tool_for::<JobArgs>(
            "job_save_checkpoint",
            "Save a checkpoint of a running training job now. Training continues.",
            Hints::CREATE,
        ),
        tool_for::<JobArgs>(
            "job_graceful_stop",
            "Stop a running training job cleanly: restore the best weights, save a final checkpoint, then exit.",
            Hints::CREATE.idempotent(true),
        ),
        tool_for::<ChatArgs>(
            "chat",
            "Send one chat message to a `pmetal serve` instance on this machine (start one with start_serve) and return the reply.",
            Hints::READ.idempotent(false),
        ),
        tool_for::<DecideArgs>(
            "decide",
            "Answer typed questions about a state with a decision model (Clef, Clef-flash): takes a /v1/systemone request body and returns one probability per allowed option of every question. With model, loads the model for this call; with port, asks a decision-model server already running (start_serve), which answers many requests without reloading.",
            Hints::READ.open_world(),
        ),
        tool_for::<SandboxRunArgs>(
            "sandbox_run",
            "Execute Python or Bash code inside macOS kernel-enforced Seatbelt isolation (no network, stripped env, isolated temp workspace).",
            Hints::CREATE.idempotent(false),
        ),
        tool_for::<McpExternalListArgs>(
            "mcp_external_tools",
            "Connect to external MCP servers configured in ~/.pmetal/mcp.json (stdio and HTTP) and list their tools. Disabled unless PMETAL_MCP_ALLOW_EXTERNAL_MCP=1.",
            Hints::CREATE.open_world(),
        ),
        tool_for::<McpExternalCallArgs>(
            "mcp_external_call",
            "Invoke an external tool (<server>::<tool>) configured in ~/.pmetal/mcp.json. Disabled unless PMETAL_MCP_ALLOW_EXTERNAL_MCP=1.",
            Hints::OVERWRITE.open_world(),
        ),
    ];
    // What the job tools return is declared, so a client can rely on its shape.
    for tool in &mut tools {
        let output = match tool.name.as_str() {
            "job_status" => schema_of::<JobSummary>(),
            "list_jobs" => schema_of::<JobList>(),
            "job_logs" => schema_of::<Logs>(),
            _ => continue,
        };
        tool.output_schema = Some(output);
    }
    tools
}

/// Whether the native tool `name` takes a path or a model reference, which the
/// server checks against the roots the client lists as well as its own.
pub fn takes_paths(name: &str) -> bool {
    matches!(
        name,
        "model_info"
            | "verify_model"
            | "delete_local_model"
            | "model_fit"
            | "inspect_output"
            | "decide"
    )
}

/// Run the native tool `name`, or `None` if there is none.
pub async fn call(
    core: &Core,
    policy: &PathPolicy,
    name: &str,
    args: Value,
    ctx: &CallToolContext,
) -> Option<McpResult<neutral::CallToolResult>> {
    Some(match name {
        "device_info" => device_info(core, args).await,
        "search_models" => search_models(core, args).await,
        "download_model" => download_model(core, args, ctx).await,
        "list_local_models" => list_local_models(core, args).await,
        "model_info" => model_info(policy, args).await,
        "verify_model" => verify_model(policy, args).await,
        "delete_local_model" => delete_local_model(policy, args).await,
        "model_fit" => model_fit(policy, args).await,
        "inspect_output" => inspect_output(policy, args).await,
        "list_jobs" => list_jobs(core, args).await,
        "job_status" => job_status(core, args).await,
        "job_logs" => job_logs(core, args).await,
        "stop_job" => stop_job(core, args).await,
        "job_set_lr" => job_set_lr(core, args).await,
        "job_reduce_lr" => job_reduce_lr(core, args).await,
        "job_reset_lr" => job_reset_lr(core, args).await,
        "job_save_checkpoint" => job_save_checkpoint(core, args).await,
        "job_graceful_stop" => job_graceful_stop(core, args).await,
        "chat" => chat(core, args, ctx).await,
        "decide" => decide(core, policy, args, ctx).await,
        "sandbox_run" => sandbox_run(core, args, ctx).await,
        "mcp_external_tools" => mcp_external_tools(args, ctx).await,
        "mcp_external_call" => mcp_external_call(args, ctx).await,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::JobManager;

    fn core_and_policy(dir: &std::path::Path) -> (Core, PathPolicy) {
        let policy = PathPolicy::new(dir.to_path_buf(), vec![dir.to_path_buf()]);
        let core = Core::new(JobManager::new(), policy.clone());
        (core, policy)
    }

    #[tokio::test]
    async fn inspect_output_reads_manifests_metrics_and_skips_symlinks() {
        let tmp = tempfile::tempdir().unwrap();
        let out_dir = tmp.path().join("run1");
        std::fs::create_dir_all(out_dir.join("a/b/c")).unwrap();
        std::fs::write(out_dir.join("a/b/c/too_deep.txt"), b"hidden").unwrap();
        std::fs::write(
            out_dir.join("adapter_config.json"),
            br#"{"r": 8, "lora_alpha": 16}"#,
        )
        .unwrap();
        std::fs::write(out_dir.join("run_manifest.json"), br#"{"status":"ok"}"#).unwrap();
        std::fs::write(
            out_dir.join("metrics.jsonl"),
            b"{\"note\":\"header\"}\n{\"step\":1,\"loss\":1.5}\n{\"step\":2,\"loss\":0.9}\n",
        )
        .unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("/etc/passwd", out_dir.join("escape_link")).unwrap();

        let (core, policy) = core_and_policy(tmp.path());
        let ctx = CallToolContext::new(RequestContext::new(turbomcp::ProtocolVersion::V2025_11_25));
        let res = call(
            &core,
            &policy,
            "inspect_output",
            json!({"path": out_dir.display().to_string()}),
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
        let structured = res.structured_content.unwrap();
        assert_eq!(structured["has_adapter"], true);
        assert_eq!(structured["adapter_config"]["r"], 8);
        assert_eq!(structured["run_manifest"]["status"], "ok");
        assert_eq!(structured["last_metrics"]["step"], 2);
        let paths: Vec<&str> = structured["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["path"].as_str().unwrap())
            .collect();
        assert!(!paths.iter().any(|p| p.contains("escape_link")));
        assert!(!paths.iter().any(|p| p.contains("too_deep")));
    }

    #[tokio::test]
    async fn model_info_verify_fit_device_and_delete_local_work() {
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp.path().join("tiny-llama");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(
            model_dir.join("config.json"),
            br#"{
                "model_type": "llama",
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 1000
            }"#,
        )
        .unwrap();

        let (core, policy) = core_and_policy(tmp.path());
        let ctx = CallToolContext::new(RequestContext::new(turbomcp::ProtocolVersion::V2025_11_25));

        let dev = call(&core, &policy, "device_info", json!({}), &ctx)
            .await
            .unwrap()
            .unwrap();
        let device = dev.structured_content.unwrap();
        assert!(device["metal_available"].is_boolean());

        let info = call(
            &core,
            &policy,
            "model_info",
            json!({"model": model_dir.display().to_string()}),
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(info.structured_content.unwrap()["model_type"], "llama");

        let verify = call(
            &core,
            &policy,
            "verify_model",
            json!({"model": model_dir.display().to_string()}),
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(verify.structured_content.unwrap()["complete"], false);

        let fit = call(
            &core,
            &policy,
            "model_fit",
            json!({"model": model_dir.display().to_string(), "context_length": 512}),
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
        let fit = fit.structured_content.unwrap();
        assert_eq!(fit["source"], "local");
        assert!(fit["inference"]["total_required_gb"].as_f64().unwrap() > 0.0);
        assert_eq!(fit["metal_available"], device["metal_available"]);
        assert_eq!(
            fit["inference"]["estimated_tps"].is_number(),
            device["metal_available"]
        );
        assert_eq!(
            fit["training"]["fit_level"].is_string(),
            device["metal_available"]
        );

        assert!(
            call(
                &core,
                &policy,
                "delete_local_model",
                json!({"model_id": model_dir.display().to_string()}),
                &ctx
            )
            .await
            .unwrap()
            .is_err()
        );
        let evicted = call(
            &core,
            &policy,
            "delete_local_model",
            json!({"model_id": "nonexistent-owner/nonexistent-repo-xyz"}),
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(evicted.structured_content.unwrap()["removed"], false);
    }

    #[test]
    fn external_mcp_gate_and_symlink_config_refused() {
        assert!(check_external_mcp_enabled(None).is_err());
        assert!(check_external_mcp_enabled(Some("0")).is_err());
        assert!(check_external_mcp_enabled(Some("1")).is_ok());

        let defs = definitions();
        let ext_tools = defs
            .iter()
            .find(|t| t.name == "mcp_external_tools")
            .unwrap();
        assert_eq!(
            ext_tools
                .annotations
                .as_ref()
                .and_then(|a| a.read_only_hint),
            Some(false)
        );
        for name in ["mcp_external_tools", "mcp_external_call"] {
            let tool = defs.iter().find(|t| t.name == name).unwrap();
            assert!(
                tool.input_schema["properties"].get("config_path").is_none(),
                "{name} must not expose arbitrary config_path"
            );
        }

        #[cfg(unix)]
        {
            let tmp = tempfile::tempdir().unwrap();
            let real = tmp.path().join("real.json");
            let link = tmp.path().join("mcp.json");
            std::fs::write(&real, b"{}").unwrap();
            std::os::unix::fs::symlink(&real, &link).unwrap();
            let err = load_pinned_mcp_config_at(&link).unwrap_err();
            assert!(err.to_string().contains("symlink"), "{err}");
        }
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn sandbox_run_executes_and_cancels_process_group() {
        let tmp = tempfile::tempdir().unwrap();
        let (core, policy) = core_and_policy(tmp.path());
        let ctx = CallToolContext::new(RequestContext::new(turbomcp::ProtocolVersion::V2025_11_25));

        let ok = call(
            &core,
            &policy,
            "sandbox_run",
            json!({"kind": "bash", "code": "echo ok-sandbox"}),
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
        let sc = ok.structured_content.unwrap();
        assert_eq!(sc["ok"], true);
        assert_eq!(sc["stdout"].as_str().unwrap().trim(), "ok-sandbox");

        let token = turbomcp::CancellationToken::new();
        let cancel_ctx = CallToolContext::new(
            RequestContext::new(turbomcp::ProtocolVersion::V2025_11_25)
                .with_cancellation(token.clone()),
        );
        let core_ref = Arc::new(core);
        let core_task = core_ref.clone();
        let policy_task = policy.clone();
        let handle = tokio::spawn(async move {
            call(
                &core_task,
                &policy_task,
                "sandbox_run",
                json!({"kind": "bash", "code": "sleep 30", "timeout_secs": 30}),
                &cancel_ctx,
            )
            .await
            .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        token.cancel();
        let err = handle.await.unwrap().unwrap_err();
        assert!(err.to_string().contains("cancelled"), "{err}");
    }
}
