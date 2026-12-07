//! The commands the webview can call.
//!
//! Each is a thin wrapper over [`AppState`] or a module; the rules live there.
//! Every command is listed in `build.rs`, which is what lets the capability
//! file name them one by one: a command not listed there cannot be called at
//! all.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Serialize;
use tauri::{AppHandle, Emitter, State};
use tauri_plugin_dialog::DialogExt;

use crate::adapters::{self, TrainedAdapter};
use crate::datasets::{self, DatasetPeek};
use crate::error::{AppError, Result};
use crate::hub::{self, CachedDatasetInfo, DatasetSearchResult, DownloadView, HubSearchResult};
use crate::inference::{self, ChatTurn};
use crate::jobs::form::FormInfo;
use crate::jobs::kinds::{self, FieldIssue};
use crate::jobs::{EventSink, JobView, OutputLine, OutputPage, StartError, StepPage};
use crate::models::{self, CachedModel};
use crate::state::{AppState, ConfigView, SettingsPatch};
use crate::system::{self, ModelFitInfo, SystemInfo};

// ---------------------------------------------------------------------------
// System and settings
// ---------------------------------------------------------------------------

#[tauri::command]
pub async fn get_system_info() -> Result<SystemInfo> {
    tokio::task::spawn_blocking(system::system_info)
        .await
        .map_err(|e| AppError::new(e.to_string()))
}

#[tauri::command]
pub async fn get_config(state: State<'_, AppState>) -> Result<ConfigView> {
    Ok(state.config().await)
}

#[tauri::command]
pub async fn set_config(state: State<'_, AppState>, patch: SettingsPatch) -> Result<ConfigView> {
    state.update_settings(patch).await
}

#[tauri::command]
pub async fn set_hf_token(state: State<'_, AppState>, token: String) -> Result<ConfigView> {
    state.set_token(token).await
}

#[tauri::command]
pub async fn clear_hf_token(state: State<'_, AppState>) -> Result<ConfigView> {
    state.clear_token().await
}

/// Let the person choose a folder. The webview gets the path and no
/// filesystem access of its own.
#[tauri::command]
pub async fn pick_directory(app: AppHandle, title: Option<String>) -> Result<Option<String>> {
    let mut dialog = app.dialog().file();
    if let Some(title) = title {
        dialog = dialog.set_title(title);
    }
    let picked = tokio::task::spawn_blocking(move || dialog.blocking_pick_folder())
        .await
        .map_err(|e| AppError::new(e.to_string()))?;
    Ok(picked
        .and_then(|p| p.into_path().ok())
        .map(|p| p.display().to_string()))
}

/// Let the person choose a file.
#[tauri::command]
pub async fn pick_file(app: AppHandle, title: Option<String>) -> Result<Option<String>> {
    let mut dialog = app.dialog().file();
    if let Some(title) = title {
        dialog = dialog.set_title(title);
    }
    let picked = tokio::task::spawn_blocking(move || dialog.blocking_pick_file())
        .await
        .map_err(|e| AppError::new(e.to_string()))?;
    Ok(picked
        .and_then(|p| p.into_path().ok())
        .map(|p| p.display().to_string()))
}

#[derive(Debug, Serialize)]
pub struct ImagePreview {
    pub data_url: String,
    pub filename: String,
    pub size_bytes: u64,
}

/// Encode bytes using standard Base64 without adding a new crate dependency.
fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map(u32::from).unwrap_or(0);
        let b2 = chunk.get(2).copied().map(u32::from).unwrap_or(0);
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn load_image_preview(raw_path: &str) -> Result<ImagePreview> {
    const MAX_PREVIEW_BYTES: u64 = 32 * 1024 * 1024;
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err(AppError::new("No image path provided."));
    }
    let expanded = pmetal::core::paths::expand_home(trimmed);
    if let Some(reason) = crate::paths::is_protected(&expanded) {
        return Err(AppError::new(format!(
            "Refusing to read image from {reason}."
        )));
    }
    let canonical = std::fs::canonicalize(&expanded)
        .map_err(|e| AppError::new(format!("Could not access `{trimmed}`: {e}")))?;
    if let Some(reason) = crate::paths::is_protected(&canonical) {
        return Err(AppError::new(format!(
            "Refusing to read image from {reason}."
        )));
    }
    let meta = std::fs::metadata(&canonical)
        .map_err(|e| AppError::new(format!("Could not inspect `{trimmed}`: {e}")))?;
    if !meta.is_file() {
        return Err(AppError::new(
            "Batch directory outputs cannot be previewed inline.",
        ));
    }
    if meta.len() > MAX_PREVIEW_BYTES {
        return Err(AppError::new("Image exceeds 32 MiB inline preview limit."));
    }
    let ext = canonical
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let mime = match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "tif" | "tiff" => {
            return Err(AppError::new(
                "TIFF outputs are saved to disk; webview preview supports PNG, JPEG, WebP, and GIF.",
            ));
        }
        _ => {
            return Err(AppError::new(format!(
                "Unsupported image extension `.{ext}` for inline preview."
            )));
        }
    };
    let bytes = std::fs::read(&canonical)
        .map_err(|e| AppError::new(format!("Could not read `{trimmed}`: {e}")))?;
    let filename = canonical
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("image")
        .to_string();
    Ok(ImagePreview {
        data_url: format!("data:{mime};base64,{}", encode_base64(&bytes)),
        filename,
        size_bytes: meta.len(),
    })
}

/// Read a local raster image as a `data:` URI for CSP-safe inline preview.
#[tauri::command]
pub async fn read_image_preview(path: String) -> Result<ImagePreview> {
    tokio::task::spawn_blocking(move || load_image_preview(&path))
        .await
        .map_err(|e| AppError::new(e.to_string()))?
}

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

#[tauri::command]
pub async fn list_models(state: State<'_, AppState>) -> Result<Vec<CachedModel>> {
    let models = state.models().await;
    if models.is_empty() {
        // Nothing yet: the first scan has not finished, or there are no models.
        return Ok(state.refresh_models().await);
    }
    Ok(models)
}

#[tauri::command]
pub async fn refresh_models(state: State<'_, AppState>) -> Result<Vec<CachedModel>> {
    Ok(state.refresh_models().await)
}

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub path: String,
    pub size: u64,
    pub size_formatted: String,
    pub model_type: Option<String>,
    pub hidden_size: Option<u64>,
    pub num_layers: Option<u64>,
    pub vocab_size: Option<u64>,
    pub context_length: Option<u64>,
}

#[tauri::command]
pub async fn get_model_info(
    state: State<'_, AppState>,
    model_id: String,
) -> Result<Option<ModelInfo>> {
    let Some(model) = state.find_model(&model_id).await else {
        return Ok(None);
    };
    let path = std::path::PathBuf::from(&model.path);
    let config = tokio::task::spawn_blocking(move || models::read_config(&path))
        .await
        .map_err(|e| AppError::new(e.to_string()))?;
    let get = |keys: &[&str]| {
        config
            .as_ref()
            .and_then(|c| keys.iter().find_map(|k| c[*k].as_u64()))
    };
    Ok(Some(ModelInfo {
        model_type: config
            .as_ref()
            .and_then(|c| c["model_type"].as_str().map(str::to_string))
            .or(Some(model.model_type.clone())),
        hidden_size: get(&["hidden_size"]),
        num_layers: get(&["num_hidden_layers", "n_layer"]),
        vocab_size: get(&["vocab_size"]),
        context_length: get(&["max_position_embeddings", "max_seq_len", "n_ctx"]),
        id: model.id,
        path: model.path,
        size: model.size,
        size_formatted: model.size_formatted,
    }))
}

/// What a model recommends: resolved sampling defaults (`ModelFamily` preset,
/// quant-aware tuning, `generation_config.json`), and shape from `config.json`.
#[derive(Debug, Default, Serialize)]
pub struct ModelDefaults {
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub max_new_tokens: Option<u32>,
    pub repetition_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub family: Option<String>,
    pub quant_bits: Option<u8>,
    pub auto_tuned: bool,
    pub max_position_embeddings: Option<u32>,
    pub hidden_size: Option<u32>,
    pub num_hidden_layers: Option<u32>,
    pub vocab_size: Option<u32>,
}

#[tauri::command]
pub async fn get_model_defaults(
    state: State<'_, AppState>,
    model_id: String,
    mode: Option<String>,
    thinking: Option<bool>,
) -> Result<ModelDefaults> {
    let Some(model) = state.find_model(&model_id).await else {
        return Ok(ModelDefaults::default());
    };
    let path = std::path::PathBuf::from(&model.path);
    tokio::task::spawn_blocking(move || model_defaults(&path, &model.id, mode.as_deref(), thinking))
        .await
        .map_err(|e| AppError::new(e.to_string()))
}

fn model_defaults(
    path: &std::path::Path,
    id: &str,
    mode: Option<&str>,
    thinking_override: Option<bool>,
) -> ModelDefaults {
    use pmetal::data::chat_templates::{ChatTemplateKwargs, detect_chat_template};
    use pmetal::data::inference_config::{
        ModelFamily, SamplingMode, context_window, default_max_tokens, detect_quant_bits,
        load_sampling_defaults,
    };

    let parsed_mode = mode
        .and_then(|s| s.parse::<SamplingMode>().ok())
        .unwrap_or(SamplingMode::Auto);
    let template_thinks = detect_chat_template(path, id).thinks_with(&ChatTemplateKwargs::new());
    let thinking = thinking_override.unwrap_or(template_thinks);
    let family = ModelFamily::detect(path);
    let quant_bits = detect_quant_bits(path);
    let gen_json = std::fs::read_to_string(path.join("generation_config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());

    let mut defaults = ModelDefaults::default();
    if family.is_some() || quant_bits.is_some_and(|b| b <= 4) {
        let resolved = load_sampling_defaults(path, parsed_mode, thinking);
        defaults.temperature = Some(resolved.temperature);
        defaults.top_k = Some(u32::try_from(resolved.top_k).unwrap_or(u32::MAX));
        defaults.top_p = Some(resolved.top_p);
        defaults.min_p = (resolved.min_p > 0.0).then_some(resolved.min_p);
        defaults.repetition_penalty =
            (resolved.repetition_penalty != 1.0).then_some(resolved.repetition_penalty);
        defaults.frequency_penalty =
            (resolved.frequency_penalty != 0.0).then_some(resolved.frequency_penalty);
        defaults.presence_penalty =
            (resolved.presence_penalty != 0.0).then_some(resolved.presence_penalty);
        defaults.auto_tuned = true;
    } else if let Some(generation) = gen_json {
        defaults.temperature = generation["temperature"].as_f64().map(|v| v as f32);
        defaults.top_k = generation["top_k"].as_u64().map(|v| v as u32);
        defaults.top_p = generation["top_p"].as_f64().map(|v| v as f32);
        defaults.min_p = generation["min_p"].as_f64().map(|v| v as f32);
        defaults.repetition_penalty = generation["repetition_penalty"].as_f64().map(|v| v as f32);
        defaults.frequency_penalty = generation["frequency_penalty"].as_f64().map(|v| v as f32);
        defaults.presence_penalty = generation["presence_penalty"].as_f64().map(|v| v as f32);
    }
    defaults.family = family.map(|f| format!("{f:?}"));
    defaults.quant_bits = quant_bits;

    let budget = default_max_tokens(path, thinking).for_prompt(0, context_window(path));
    defaults.max_new_tokens = Some(u32::try_from(budget).unwrap_or(u32::MAX));
    if let Some(config) = models::read_config(path) {
        let get = |k: &str| config[k].as_u64().map(|v| v as u32);
        defaults.max_position_embeddings =
            get("max_position_embeddings").or_else(|| get("max_seq_len"));
        defaults.hidden_size = get("hidden_size");
        defaults.num_hidden_layers = get("num_hidden_layers");
        defaults.vocab_size = get("vocab_size");
    }
    defaults
}

#[tauri::command]
pub async fn delete_model(state: State<'_, AppState>, model_id: String) -> Result<()> {
    state.delete_model(&model_id).await
}

#[tauri::command]
pub async fn add_model_directory(
    state: State<'_, AppState>,
    path: String,
) -> Result<Vec<CachedModel>> {
    state.add_model_directory(&path).await
}

#[tauri::command]
pub async fn remove_model_directory(
    state: State<'_, AppState>,
    path: String,
) -> Result<Vec<CachedModel>> {
    state.remove_model_directory(&path).await
}

#[tauri::command]
pub async fn search_hub_models(
    state: State<'_, AppState>,
    query: String,
    limit: Option<u32>,
) -> Result<Vec<HubSearchResult>> {
    let token = state.token_for_hub().await;
    let device = tokio::task::spawn_blocking(system::device_spec)
        .await
        .ok()
        .flatten();
    hub::search_models(
        &query,
        limit.unwrap_or(20) as usize,
        token.as_ref(),
        device.as_ref(),
    )
    .await
}

#[tauri::command]
pub async fn get_trending_models(
    state: State<'_, AppState>,
    limit: Option<u32>,
) -> Result<Vec<HubSearchResult>> {
    search_hub_models(state, String::new(), limit).await
}

/// How a model would run on this Mac. A model on disk is measured; one that is
/// only on the Hub is estimated from what the Hub says about it.
#[tauri::command]
pub async fn get_model_fit(state: State<'_, AppState>, model_id: String) -> Result<ModelFitInfo> {
    let device = tokio::task::spawn_blocking(system::device_spec)
        .await
        .ok()
        .flatten()
        .ok_or_else(|| {
            AppError::new("This Mac's GPU could not be queried, so a fit cannot be estimated.")
        })?;
    if let Some(model) = state.find_model(&model_id).await {
        let path = std::path::PathBuf::from(&model.path);
        let spec = tokio::task::spawn_blocking(move || pmetal::hub::model_spec_from_dir(&path))
            .await
            .map_err(|e| AppError::new(e.to_string()))?;
        if let Some(spec) = spec {
            return Ok(system::fit(&spec, &device));
        }
    }
    let token = state.token_for_hub().await;
    let meta = pmetal::hub::fetch_model_meta(&model_id, token.as_ref())
        .await
        .map_err(|e| AppError::new(format!("Could not look up {model_id} on the Hub: {e}")))?;
    Ok(system::fit(
        &meta.model_spec(pmetal::hub::DEFAULT_FIT_CONTEXT),
        &device,
    ))
}

// ---------------------------------------------------------------------------
// Downloads
// ---------------------------------------------------------------------------

#[tauri::command]
pub async fn download_model(
    state: State<'_, AppState>,
    model_id: String,
    revision: Option<String>,
) -> Result<DownloadView> {
    let model_id = model_id.trim().to_string();
    if !pmetal::hub::is_hf_id(&model_id) {
        return Err(AppError::new(format!(
            "'{model_id}' is not a Hugging Face model id. Use the form owner/name, \
             for example Qwen/Qwen3-0.6B."
        )));
    }
    let token = state.token_for_hub().await;
    let id = model_id.clone();
    state
        .downloads
        .start("model", &model_id, move |progress| async move {
            let mut options =
                pmetal::hub::DownloadOptions::new(revision.as_deref(), token.as_ref());
            options.progress = Some(progress);
            pmetal::hub::download_model_with(&id, &options)
                .await
                .map_err(|e| download_error(&id, &e.to_string()))
        })
}

#[tauri::command]
pub async fn download_dataset(
    state: State<'_, AppState>,
    dataset_id: String,
) -> Result<DownloadView> {
    let dataset_id = dataset_id.trim().to_string();
    if !pmetal::hub::is_hf_id(&dataset_id) {
        return Err(AppError::new(format!(
            "'{dataset_id}' is not a Hugging Face dataset id. Use the form owner/name."
        )));
    }
    let token = state.token_for_hub().await;
    let id = dataset_id.clone();
    state
        .downloads
        .start("dataset", &dataset_id, move |progress| async move {
            let mut options = pmetal::hub::DownloadOptions::new(None, token.as_ref());
            options.progress = Some(progress);
            pmetal::hub::download_dataset_with(&id, None, &options)
                .await
                .map_err(|e| download_error(&id, &e.to_string()))
        })
}

fn download_error(id: &str, detail: &str) -> String {
    let lower = detail.to_lowercase();
    let hint = if lower.contains("401")
        || lower.contains("403")
        || lower.contains("token")
        || lower.contains("gated")
    {
        " If it is gated or private, accept its terms on huggingface.co and add an access token in Settings."
    } else if lower.contains("404") || lower.contains("not found") {
        " Check the spelling of the name."
    } else {
        ""
    };
    format!("Could not download {id}: {detail}.{hint}")
}

#[tauri::command]
pub async fn list_downloads(state: State<'_, AppState>) -> Result<Vec<DownloadView>> {
    Ok(state.downloads.list())
}

#[tauri::command]
pub async fn cancel_download(state: State<'_, AppState>, download_id: String) -> Result<()> {
    state.downloads.cancel(&download_id)
}

#[tauri::command]
pub async fn clear_finished_downloads(state: State<'_, AppState>) -> Result<()> {
    state.downloads.clear_finished();
    Ok(())
}

// ---------------------------------------------------------------------------
// Datasets
// ---------------------------------------------------------------------------

#[tauri::command]
pub async fn search_hub_datasets(
    state: State<'_, AppState>,
    query: String,
    limit: Option<u32>,
) -> Result<Vec<DatasetSearchResult>> {
    let token = state.token_for_hub().await;
    hub::search_datasets(&query, limit.unwrap_or(20) as usize, token.as_ref()).await
}

#[tauri::command]
pub async fn get_trending_datasets(
    state: State<'_, AppState>,
    limit: Option<u32>,
) -> Result<Vec<DatasetSearchResult>> {
    search_hub_datasets(state, String::new(), limit).await
}

#[tauri::command]
pub async fn list_cached_datasets(state: State<'_, AppState>) -> Result<Vec<CachedDatasetInfo>> {
    let cache = state.paths.hub_cache.clone();
    tokio::task::spawn_blocking(move || hub::cached_datasets(&cache))
        .await
        .map_err(|e| AppError::new(e.to_string()))
}

#[tauri::command]
pub async fn peek_dataset_columns(path: String, limit: Option<usize>) -> Result<DatasetPeek> {
    tokio::task::spawn_blocking(move || datasets::peek(&path, limit))
        .await
        .map_err(|e| AppError::new(e.to_string()))?
}

/// Convert raw documents (`.pdf`, `.md`, `.txt`, `.html`, `.csv`, `.json`,
/// `.yaml`, `.docx`, `.rtf`) into a JSONL dataset under `output_root`.
#[tauri::command]
pub async fn build_dataset_from_documents(
    state: State<'_, AppState>,
    input_paths: Vec<String>,
    output_path: String,
    mode: String,
    chunk_chars: Option<usize>,
    topic_hint: Option<String>,
) -> Result<pmetal::data::doc_ingest::DocIngestReport> {
    if input_paths.is_empty() {
        return Err(AppError::new("Choose at least one input document."));
    }
    let mut verified_inputs = Vec::with_capacity(input_paths.len());
    for raw in input_paths {
        let p = pmetal::core::paths::expand_home(raw.trim());
        if !p.is_absolute() || !p.is_file() {
            return Err(AppError::new(format!(
                "`{}` must be the full path to an existing file.",
                raw.trim()
            )));
        }
        let real = p
            .canonicalize()
            .map_err(|e| AppError::new(format!("Could not open `{}`: {e}", raw.trim())))?;
        if let Some(why) = crate::paths::is_protected(&real) {
            return Err(AppError::new(format!(
                "`{}` is {why}; it cannot be read as a dataset source.",
                raw.trim()
            )));
        }
        verified_inputs.push(real);
    }

    let resolved_out = crate::paths::resolve_output(&output_path, &state.paths.output_root)
        .map_err(|why| AppError::new(format!("Output path {why}")))?;

    let mode = match mode.trim() {
        "pretrain_text" | "text" => pmetal::data::doc_ingest::DatasetRecipeMode::PretrainText,
        "prompt_completion" => pmetal::data::doc_ingest::DatasetRecipeMode::PromptCompletion,
        _ => pmetal::data::doc_ingest::DatasetRecipeMode::SectionQa,
    };
    let opts = pmetal::data::doc_ingest::DocIngestOptions {
        mode,
        chunk_chars: chunk_chars.unwrap_or(1800),
        overlap_chars: 150,
        topic_hint: topic_hint.filter(|s| !s.trim().is_empty()),
    };

    tokio::task::spawn_blocking(move || {
        pmetal::data::doc_ingest::build_jsonl_from_documents(&verified_inputs, &resolved_out, &opts)
    })
    .await
    .map_err(|e| AppError::new(e.to_string()))?
    .map_err(|e| AppError::new(format!("Could not build dataset: {e}")))
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------

/// Why a job did not start.
#[derive(Debug, Serialize)]
pub struct StartFailure {
    pub message: String,
    /// The fields of the form that are wrong, each with what is wrong.
    pub issues: Vec<FieldIssue>,
}

impl From<StartError> for StartFailure {
    fn from(e: StartError) -> Self {
        match e {
            StartError::Message(m) => Self {
                message: m.message().to_string(),
                issues: Vec::new(),
            },
            StartError::Invalid(issues) => Self {
                message: issues
                    .iter()
                    .take(3)
                    .map(|i| {
                        if i.field.is_empty() {
                            i.message.clone()
                        } else {
                            format!("{}: {}", i.field.replace('_', " "), i.message)
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("; "),
                issues,
            },
        }
    }
}

/// The form of every job the app can start.
#[tauri::command]
pub async fn list_job_forms() -> Result<Vec<FormInfo>> {
    Ok(kinds::all().iter().map(|k| k.form()).collect())
}

#[tauri::command]
pub async fn start_job(
    state: State<'_, AppState>,
    kind: String,
    values: BTreeMap<String, String>,
) -> std::result::Result<JobView, StartFailure> {
    let token = state.token_for_hub().await;
    state
        .jobs
        .start(&kind, &values, token.as_ref())
        .map_err(StartFailure::from)
}

#[tauri::command]
pub async fn stop_job(state: State<'_, AppState>, job_id: String) -> Result<()> {
    state.jobs.stop(&job_id)
}

#[tauri::command]
pub async fn set_job_lr(
    state: State<'_, AppState>,
    job_id: String,
    command: pmetal::core::LrControlCommand,
) -> Result<()> {
    state.jobs.steer(&job_id, &command)
}

#[tauri::command]
pub async fn forget_job(state: State<'_, AppState>, job_id: String) -> Result<()> {
    state.jobs.forget(&job_id)
}

#[tauri::command]
pub async fn list_jobs(state: State<'_, AppState>) -> Result<Vec<JobView>> {
    Ok(state.jobs.list())
}

#[tauri::command]
pub async fn job_output(
    state: State<'_, AppState>,
    job_id: String,
    tail: Option<usize>,
    since: Option<u64>,
) -> Result<OutputPage> {
    state
        .jobs
        .output(&job_id, tail.unwrap_or(500).min(5000), since)
}

#[tauri::command]
pub async fn job_steps(
    state: State<'_, AppState>,
    job_id: String,
    since: Option<u64>,
) -> Result<StepPage> {
    state.jobs.steps(&job_id, since.unwrap_or(0))
}

#[tauri::command]
pub async fn list_trained_adapters(state: State<'_, AppState>) -> Result<Vec<TrainedAdapter>> {
    let root = state.paths.output_root.clone();
    tokio::task::spawn_blocking(move || adapters::scan(&root))
        .await
        .map_err(|e| AppError::new(e.to_string()))
}

// ---------------------------------------------------------------------------
// Chat
// ---------------------------------------------------------------------------

struct ChatEvents(AppHandle);

impl inference::Sink for ChatEvents {
    fn token(&self, session_id: &str, piece: inference::Piece<'_>) {
        let _ = self.0.emit(
            "chat-token",
            serde_json::json!({
                "session_id": session_id,
                "text": piece.text,
                "thinking": piece.thinking,
            }),
        );
    }

    fn done(&self, metrics: &inference::Metrics) {
        let _ = self.0.emit("chat-done", metrics);
    }

    fn failed(&self, session_id: &str, message: &str) {
        let _ = self.0.emit(
            "chat-error",
            serde_json::json!({ "session_id": session_id, "error": message }),
        );
    }
}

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
#[tauri::command]
pub async fn run_sandboxed_tool(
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

fn format_sandbox_tool_content(out: &pmetal_supervisor::sandbox::SandboxOutput) -> String {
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

/// Start a reply. Its events carry `session_id`, which the page chose.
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
            Arc::new(ChatEvents(app)),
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

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

/// Sends job updates to the webview as Tauri events.
pub struct TauriJobEvents(pub AppHandle);

impl EventSink for TauriJobEvents {
    fn update(&self, job: &JobView) {
        let _ = self.0.emit("job-update", job);
    }

    fn output(&self, id: &str, lines: &[OutputLine]) {
        let _ = self.0.emit(
            "job-output",
            serde_json::json!({ "job_id": id, "lines": lines }),
        );
    }

    fn resync(&self) {
        let _ = self.0.emit("jobs-resync", ());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_start_names_the_fields_and_keeps_them_for_the_form() {
        let failure = StartFailure::from(StartError::Invalid(vec![
            FieldIssue::new("learning_rate", "must be at most 1"),
            FieldIssue::new("", "the job could not be built"),
        ]));
        assert_eq!(
            failure.message,
            "learning rate: must be at most 1; the job could not be built"
        );
        assert_eq!(failure.issues.len(), 2);
        let json = serde_json::to_value(&failure).unwrap();
        assert_eq!(json["issues"][0]["field"], "learning_rate");
    }

    #[test]
    fn a_refused_start_without_fields_is_just_a_message() {
        let failure = StartFailure::from(StartError::Message(AppError::new(
            "3 jobs are already running.",
        )));
        assert_eq!(failure.message, "3 jobs are already running.");
        assert!(failure.issues.is_empty());
    }

    #[test]
    fn a_failed_download_says_what_to_try() {
        assert!(download_error("a/b", "HTTP 401").contains("Settings"));
        assert!(download_error("a/b", "repository not found (404)").contains("spelling"));
        let plain = download_error("a/b", "disk full");
        assert!(plain.starts_with("Could not download a/b: disk full."));
    }

    #[test]
    fn a_model_recommends_what_its_own_files_say() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"temperature":0.6,"top_k":20,"top_p":0.95,"repetition_penalty":1.05}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"max_position_embeddings":8192,"hidden_size":64,"num_hidden_layers":2,"vocab_size":100}"#,
        )
        .unwrap();
        let d = model_defaults(dir.path(), "acme/tiny", None, None);
        assert_eq!(d.temperature, Some(0.6));
        assert_eq!((d.top_k, d.top_p), (Some(20), Some(0.95)));
        assert_eq!(d.repetition_penalty, Some(1.05));
        assert_eq!(d.max_position_embeddings, Some(8192));
        assert_eq!(
            (d.hidden_size, d.num_hidden_layers, d.vocab_size),
            (Some(64), Some(2), Some(100))
        );
        assert!(d.max_new_tokens.is_some_and(|n| n > 0));
    }

    #[test]
    fn a_model_with_no_files_recommends_nothing_of_its_own() {
        let dir = tempfile::tempdir().unwrap();
        let d = model_defaults(dir.path(), "acme/tiny", None, None);
        assert_eq!((d.temperature, d.top_k, d.hidden_size), (None, None, None));
    }

    #[test]
    fn a_quantized_family_model_reports_auto_tuned_defaults() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen3","quantization":{"bits":4},"hidden_size":1024}"#,
        )
        .unwrap();
        let d = model_defaults(dir.path(), "Qwen/Qwen3-8B-4bit", None, Some(true));
        assert!(d.auto_tuned);
        assert_eq!(d.family.as_deref(), Some("Qwen3"));
        assert_eq!(d.quant_bits, Some(4));
        assert_eq!(d.temperature, Some(0.6));
        assert_eq!(d.min_p, Some(0.05));
    }

    #[test]
    fn image_preview_encodes_png_and_rejects_directories() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load_image_preview(dir.path().to_str().unwrap()).is_err());

        let png = dir.path().join("sample.png");
        std::fs::write(&png, b"\x89PNG\r\n\x1a\n").unwrap();
        let preview = load_image_preview(png.to_str().unwrap()).unwrap();
        assert_eq!(preview.filename, "sample.png");
        assert_eq!(preview.size_bytes, 8);
        assert!(preview.data_url.starts_with("data:image/png;base64,"));
        assert_eq!(encode_base64(b"Man"), "TWFu");
        assert_eq!(encode_base64(b"Ma"), "TWE=");
        assert_eq!(encode_base64(b"M"), "TQ==");
    }
}
