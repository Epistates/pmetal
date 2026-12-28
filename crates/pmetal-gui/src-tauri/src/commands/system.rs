//! System info, settings, HF token, file pickers, and image preview commands.

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// System and settings
// ---------------------------------------------------------------------------

#[tauri::command]
pub async fn get_system_info(app: AppHandle, state: State<'_, AppState>) -> Result<SystemInfo> {
    state.ensure_gpu_ready(&app, false).await;
    tokio::task::spawn_blocking(app_system::system_info)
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
pub(super) fn encode_base64(bytes: &[u8]) -> String {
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

pub(super) fn load_image_preview(
    raw_path: &str,
    allowed_roots: &[std::path::PathBuf],
) -> Result<ImagePreview> {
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
    let inside_allowed = allowed_roots.iter().any(|root| {
        root.canonicalize()
            .is_ok_and(|r| canonical == r || canonical.starts_with(&r))
    });
    if !inside_allowed {
        return Err(AppError::new(
            "Image preview is only permitted for files inside PMetal outputs or model caches.",
        ));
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
pub async fn read_image_preview(state: State<'_, AppState>, path: String) -> Result<ImagePreview> {
    let allowed = state.allowed_asset_roots().await;
    tokio::task::spawn_blocking(move || load_image_preview(&path, &allowed))
        .await
        .map_err(|e| AppError::new(e.to_string()))?
}
