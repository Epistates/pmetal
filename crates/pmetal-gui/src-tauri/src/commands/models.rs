//! Local model inventory, profiles, defaults, Hub search, and fit commands.

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

#[tauri::command]
pub async fn list_models(state: State<'_, AppState>) -> Result<Vec<CachedModel>> {
    Ok(state.models_or_scan().await)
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
pub async fn get_model_profile(
    state: State<'_, AppState>,
    model_id: String,
) -> Result<pmetal::core::ModelProfile> {
    let cached = state.find_model(model_id.trim()).await;
    Ok(app_models::profile_for_reference(
        &model_id,
        cached.as_ref(),
    ))
}

#[tauri::command]
pub async fn allow_asset_file(
    app: AppHandle,
    state: State<'_, AppState>,
    path: String,
) -> Result<()> {
    let allowed = state.allowed_asset_roots().await;
    let canonical = tokio::task::spawn_blocking(move || {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return Err(AppError::new("No file path provided."));
        }
        let expanded = pmetal::core::paths::expand_home(trimmed);
        if let Some(reason) = crate::paths::is_protected(&expanded) {
            return Err(AppError::new(format!("Refusing to expose {reason}.")));
        }
        let canonical = std::fs::canonicalize(&expanded)
            .map_err(|e| AppError::new(format!("Could not access `{trimmed}`: {e}")))?;
        if let Some(reason) = crate::paths::is_protected(&canonical) {
            return Err(AppError::new(format!("Refusing to expose {reason}.")));
        }
        let inside_allowed = allowed.iter().any(|root| {
            root.canonicalize()
                .is_ok_and(|r| canonical == r || canonical.starts_with(&r))
        });
        if !inside_allowed {
            return Err(AppError::new(
                "Media preview is only permitted for files inside PMetal outputs or model caches.",
            ));
        }
        Ok(canonical)
    })
    .await
    .map_err(|e| AppError::new(e.to_string()))??;
    app.asset_protocol_scope()
        .allow_file(&canonical)
        .map_err(|e| AppError::new(format!("Could not allow asset file: {e}")))?;
    Ok(())
}

#[tauri::command]
pub async fn reveal_output_path(state: State<'_, AppState>, path: String) -> Result<()> {
    let output_root = state.paths.output_root.clone();
    let hub_cache = state.paths.hub_cache.clone();
    let canonical = tokio::task::spawn_blocking(move || {
        let trimmed = path.trim();
        let expanded = pmetal::core::paths::expand_home(trimmed);
        if let Some(reason) = crate::paths::is_protected(&expanded) {
            return Err(AppError::new(format!("Refusing to open {reason}.")));
        }
        let canonical = std::fs::canonicalize(&expanded)
            .map_err(|e| AppError::new(format!("Could not locate `{trimmed}`: {e}")))?;
        let in_output = output_root
            .canonicalize()
            .is_ok_and(|root| canonical == root || canonical.starts_with(root));
        let in_hub = hub_cache
            .canonicalize()
            .is_ok_and(|root| canonical == root || canonical.starts_with(root));
        if !in_output && !in_hub {
            return Err(AppError::new(
                "Reveal in Finder is limited to PMetal outputs and model caches.",
            ));
        }
        Ok(canonical)
    })
    .await
    .map_err(|e| AppError::new(e.to_string()))??;
    #[cfg(target_os = "macos")]
    {
        let mut cmd = tokio::process::Command::new("/usr/bin/open");
        if canonical.is_file() {
            cmd.arg("-R");
        }
        cmd.arg(&canonical)
            .status()
            .await
            .map_err(|e| AppError::new(format!("Failed to launch Finder: {e}")))?;
    }
    Ok(())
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
    let config = tokio::task::spawn_blocking(move || app_models::read_config(&path))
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

pub(super) fn model_defaults(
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
    if let Some(config) = app_models::read_config(path) {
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
    let device = tokio::task::spawn_blocking(app_system::device_spec)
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
    let device = tokio::task::spawn_blocking(app_system::device_spec)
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
            return Ok(app_system::fit(&spec, &device));
        }
    }
    let token = state.token_for_hub().await;
    let meta = pmetal::hub::fetch_model_meta(&model_id, token.as_ref())
        .await
        .map_err(|e| AppError::new(format!("Could not look up {model_id} on the Hub: {e}")))?;
    Ok(app_system::fit(
        &meta.model_spec(pmetal::hub::DEFAULT_FIT_CONTEXT),
        &device,
    ))
}
