//! Model/dataset download and cached dataset commands.

#[allow(unused_imports)]
use super::*;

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

pub(super) fn download_error(id: &str, detail: &str) -> String {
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
    Ok(state.datasets_or_scan().await)
}

#[tauri::command]
pub async fn refresh_cached_datasets(state: State<'_, AppState>) -> Result<Vec<CachedDatasetInfo>> {
    Ok(state.refresh_datasets().await)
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
