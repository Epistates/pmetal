//! What the app holds while it runs, and the operations on it.
//!
//! The Tauri commands are thin wrappers over these methods, so everything
//! with a rule in it (what may be deleted, what a path must be, where the
//! token goes) can be tested without a window.

use std::path::PathBuf;
use std::sync::Mutex;

use pmetal::core::SecretString;
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use crate::error::{AppError, Result};
use crate::hub::{CachedDatasetInfo, Downloads};
use crate::inference::Chat;
use crate::jobs::JobHub;
use crate::models::{CachedModel, ModelSource, ScanPlan};
use crate::secrets::HfToken;
use crate::settings::{self, Settings, Theme};

/// Where the app keeps and finds things.
#[derive(Debug, Clone)]
pub struct AppPaths {
    /// The settings file.
    pub settings: PathBuf,
    /// Where generated job outputs go.
    pub output_root: PathBuf,
    /// The Hub cache, as `pmetal-hub` resolves it.
    pub hub_cache: PathBuf,
}

impl AppPaths {
    pub fn detect() -> Self {
        Self {
            settings: settings::default_path(),
            output_root: crate::paths::output_root(),
            hub_cache: pmetal::hub::cache_dir(),
        }
    }
}

/// The settings, as the webview sees them. The token is not in it.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ConfigView {
    pub default_model: Option<String>,
    pub theme: Theme,
    pub custom_model_dirs: Vec<String>,
    /// The Hub cache in use. Set by `HF_HOME` or `HF_HUB_CACHE`, not here.
    pub hf_cache_dir: String,
    /// Where jobs write what they produce.
    pub output_dir: String,
    /// Whether a Hugging Face token is saved in the keychain.
    pub hf_token_set: bool,
    /// Things worth telling the person about the app's own state.
    pub notes: Vec<String>,
    /// The `pmetal` command-line tool jobs run, or why there is none.
    pub pmetal_binary: Option<String>,
    pub pmetal_binary_error: Option<String>,
    /// Detailed version & compiled-subcommands inspection of the active `pmetal` binary.
    pub binary_info: pmetal_supervisor::BinaryInfo,
}

/// A change to the settings; what is left out stays as it was.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct SettingsPatch {
    /// An empty string clears it.
    pub default_model: Option<String>,
    pub theme: Option<Theme>,
}

/// Single-flight cached collection backed by a blocking disk scan.
///
/// Stores `None` until the first scan completes, so an empty machine does not
/// re-run full directory walks on every read, and coalesces concurrent callers
/// onto one in-flight scan.
pub struct CachedScan<T> {
    items: RwLock<Option<Vec<T>>>,
    scan_lock: tokio::sync::Mutex<()>,
}

impl<T: Clone> Default for CachedScan<T> {
    fn default() -> Self {
        Self {
            items: RwLock::new(None),
            scan_lock: tokio::sync::Mutex::new(()),
        }
    }
}

impl<T: Clone> CachedScan<T> {
    pub async fn get_or_init<F, Fut>(&self, scan: F) -> Vec<T>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Vec<T>>,
    {
        if let Some(items) = self.items.read().await.as_ref() {
            return items.clone();
        }
        let _guard = self.scan_lock.lock().await;
        if let Some(items) = self.items.read().await.as_ref() {
            return items.clone();
        }
        let found = scan().await;
        *self.items.write().await = Some(found.clone());
        found
    }

    pub async fn refresh<F, Fut>(&self, scan: F) -> Vec<T>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Vec<T>>,
    {
        let _guard = self.scan_lock.lock().await;
        let found = scan().await;
        *self.items.write().await = Some(found.clone());
        found
    }

    pub async fn snapshot(&self) -> Vec<T> {
        self.items.read().await.clone().unwrap_or_default()
    }

    pub async fn retain(&self, mut f: impl FnMut(&T) -> bool) {
        if let Some(items) = self.items.write().await.as_mut() {
            items.retain(|item| f(item));
        }
    }
}

pub struct AppState {
    pub paths: AppPaths,
    settings: RwLock<Settings>,
    pub token: HfToken,
    pub jobs: JobHub,
    binary_source: pmetal_supervisor::BinarySource,
    models: CachedScan<CachedModel>,
    datasets: CachedScan<CachedDatasetInfo>,
    gpu_ready: tokio::sync::OnceCell<()>,
    pub downloads: Downloads,
    pub chat: Chat,
    notes: Mutex<Vec<String>>,
    binary: std::result::Result<PathBuf, String>,
}

impl AppState {
    pub fn new(
        paths: AppPaths,
        token: HfToken,
        located: std::result::Result<(PathBuf, pmetal_supervisor::BinarySource), String>,
        downloads: Downloads,
    ) -> Self {
        let (settings, report) = settings::load(&paths.settings, &token);
        let mut notes = Vec::new();
        if let Some(error) = report.token_migration_error {
            notes.push(format!(
                "Your Hugging Face token could not be moved to the keychain: {error} \
                 It is still in the old settings file; open Settings and save it again."
            ));
        }
        if let Some(aside) = report.set_aside {
            notes.push(format!(
                "The settings file could not be read, so the defaults are in use. \
                 The old file was kept as {}.",
                aside.display()
            ));
        }
        let (binary, binary_source) = match located {
            Ok((path, source)) => (Ok(path), source),
            Err(reason) => (Err(reason), pmetal_supervisor::BinarySource::Missing),
        };
        Self {
            binary_source,
            jobs: JobHub::new(binary.clone(), paths.output_root.clone()),
            paths,
            settings: RwLock::new(settings),
            token,
            models: CachedScan::default(),
            datasets: CachedScan::default(),
            gpu_ready: tokio::sync::OnceCell::new(),
            downloads,
            chat: Chat::new(binary.clone()),
            notes: Mutex::new(notes),
            binary,
        }
    }

    /// Append a startup or diagnostic note shown to the user in config.
    pub fn add_note(&self, note: String) {
        if let Ok(mut notes) = self.notes.lock() {
            notes.push(note);
        }
    }

    /// Initialize MLX Metal library + diagnostics off the main thread once.
    pub async fn ensure_gpu_ready(&self, app: &tauri::AppHandle, show_error_dialog: bool) {
        let app = app.clone();
        self.gpu_ready
            .get_or_init(|| async move {
                let _ = tokio::task::spawn_blocking(move || {
                    crate::init_gpu_blocking(&app, show_error_dialog);
                })
                .await;
            })
            .await;
    }

    /// End everything the app started, ready for it to exit: downloads are
    /// cancelled (what was fetched stays cached and resumes next time), a chat
    /// stops at its next token, and every job is stopped, which gives a
    /// training run time to write its adapter.
    pub async fn shutdown(&self) {
        self.downloads.cancel_all();
        self.chat.cancel(None);
        self.chat.shutdown().await;
        self.jobs.shutdown().await;
    }

    // ----- settings -----------------------------------------------------

    pub async fn config(&self) -> ConfigView {
        let settings = self.settings.read().await.clone();
        let token = self.token.clone();
        let selected = self.binary.clone().map(|path| (path, self.binary_source));
        let (hf_token_set, binary_info) = tokio::task::spawn_blocking(move || {
            (token.is_set(), pmetal_supervisor::inspect_binary(selected))
        })
        .await
        .unwrap_or_else(|_| {
            (
                false,
                pmetal_supervisor::BinaryInfo {
                    path: self.binary.as_ref().ok().map(|p| p.display().to_string()),
                    source: pmetal_supervisor::BinarySource::Missing,
                    version: None,
                    expected_version: env!("CARGO_PKG_VERSION").to_string(),
                    subcommands: Vec::new(),
                    warning: None,
                    error: self.binary.as_ref().err().cloned(),
                },
            )
        });
        ConfigView {
            default_model: settings.default_model,
            theme: settings.theme,
            custom_model_dirs: settings.custom_model_dirs,
            hf_cache_dir: self.paths.hub_cache.display().to_string(),
            output_dir: self.paths.output_root.display().to_string(),
            hf_token_set,
            notes: self.notes.lock().map(|n| n.clone()).unwrap_or_default(),
            pmetal_binary: self.binary.as_ref().ok().map(|p| p.display().to_string()),
            pmetal_binary_error: self.binary.as_ref().err().cloned(),
            binary_info,
        }
    }

    pub async fn update_settings(&self, patch: SettingsPatch) -> Result<ConfigView> {
        {
            let mut settings = self.settings.write().await;
            let mut next = settings.clone();
            if let Some(model) = patch.default_model {
                let model = model.trim().to_string();
                next.default_model = (!model.is_empty()).then_some(model);
            }
            if let Some(theme) = patch.theme {
                next.theme = theme;
            }
            self.persist(&next)?;
            *settings = next;
        }
        Ok(self.config().await)
    }

    fn persist(&self, settings: &Settings) -> Result<()> {
        settings::save(&self.paths.settings, settings).map_err(|e| {
            AppError::new(format!(
                "Could not save settings to {}: {e}. Check that the folder is writable.",
                self.paths.settings.display()
            ))
        })
    }

    /// Save the Hugging Face token in the keychain.
    pub async fn set_token(&self, token: String) -> Result<ConfigView> {
        let store = self.token.clone();
        tokio::task::spawn_blocking(move || store.set(&token))
            .await
            .map_err(|e| AppError::new(e.to_string()))??;
        // A token saved here supersedes one that failed to migrate.
        if let Ok(mut notes) = self.notes.lock() {
            notes.retain(|n| !n.contains("Hugging Face token"));
        }
        Ok(self.config().await)
    }

    pub async fn clear_token(&self) -> Result<ConfigView> {
        let store = self.token.clone();
        tokio::task::spawn_blocking(move || store.clear())
            .await
            .map_err(|e| AppError::new(e.to_string()))??;
        Ok(self.config().await)
    }

    /// The saved token, if there is one. A keychain that cannot be read gives
    /// none, with a warning in the log: the job then runs as an anonymous
    /// user and says what it needs if the repository is gated.
    pub async fn token_for_hub(&self) -> Option<SecretString> {
        let store = self.token.clone();
        match tokio::task::spawn_blocking(move || store.get()).await {
            Ok(Ok(token)) => token,
            Ok(Err(e)) => {
                tracing::warn!("keychain read failed: {e}");
                None
            }
            Err(_) => None,
        }
    }

    // ----- models -------------------------------------------------------

    async fn scan_plan(&self) -> ScanPlan {
        let custom_dirs = self
            .settings
            .read()
            .await
            .custom_model_dirs
            .iter()
            .map(PathBuf::from)
            .collect();
        ScanPlan {
            hub_cache: self.paths.hub_cache.clone(),
            output_root: self.paths.output_root.clone(),
            custom_dirs,
            well_known: ScanPlan::well_known_dirs(),
        }
    }

    async fn scan_models_blocking(&self) -> Vec<CachedModel> {
        let plan = self.scan_plan().await;
        tokio::task::spawn_blocking(move || crate::models::scan(&plan))
            .await
            .unwrap_or_default()
    }

    pub async fn models_or_scan(&self) -> Vec<CachedModel> {
        self.models
            .get_or_init(|| self.scan_models_blocking())
            .await
    }

    pub fn binary_path(&self) -> std::result::Result<PathBuf, AppError> {
        self.binary.clone().map_err(AppError::new)
    }

    pub async fn refresh_models(&self) -> Vec<CachedModel> {
        self.models.refresh(|| self.scan_models_blocking()).await
    }

    #[cfg(test)]
    pub async fn models(&self) -> Vec<CachedModel> {
        self.models.snapshot().await
    }

    pub async fn find_model(&self, id_or_path: &str) -> Option<CachedModel> {
        self.models
            .snapshot()
            .await
            .into_iter()
            .find(|m| m.id == id_or_path || m.path == id_or_path || m.reference == id_or_path)
    }

    // ----- datasets -----------------------------------------------------

    async fn scan_datasets_blocking(&self) -> Vec<CachedDatasetInfo> {
        let cache = self.paths.hub_cache.clone();
        tokio::task::spawn_blocking(move || crate::hub::cached_datasets(&cache))
            .await
            .unwrap_or_default()
    }

    pub async fn datasets_or_scan(&self) -> Vec<CachedDatasetInfo> {
        self.datasets
            .get_or_init(|| self.scan_datasets_blocking())
            .await
    }

    pub async fn refresh_datasets(&self) -> Vec<CachedDatasetInfo> {
        self.datasets
            .refresh(|| self.scan_datasets_blocking())
            .await
    }

    pub async fn add_model_directory(&self, raw: &str) -> Result<Vec<CachedModel>> {
        let dir = crate::paths::scan_dir(raw).map_err(AppError::new)?;
        {
            let mut settings = self.settings.write().await;
            let text = dir.display().to_string();
            if !settings.custom_model_dirs.contains(&text) {
                let mut next = settings.clone();
                next.custom_model_dirs.push(text);
                self.persist(&next)?;
                *settings = next;
            }
        }
        Ok(self.refresh_models().await)
    }

    pub async fn remove_model_directory(&self, raw: &str) -> Result<Vec<CachedModel>> {
        {
            let mut settings = self.settings.write().await;
            let mut next = settings.clone();
            next.custom_model_dirs.retain(|d| d != raw);
            self.persist(&next)?;
            *settings = next;
        }
        Ok(self.refresh_models().await)
    }

    /// Delete a model from disk. A Hub model is evicted from the Hub cache; any
    /// other must be inside a folder the app scans, and never one of those
    /// folders itself.
    pub async fn delete_model(&self, id: &str) -> Result<()> {
        let model = self.find_model(id).await.ok_or_else(|| {
            AppError::new(format!(
                "'{id}' is not in the model list. Refresh the list and try again."
            ))
        })?;
        if let Some(label) = self.jobs.model_in_use(|title| {
            title == model.reference || title == model.id || title == model.path
        }) {
            return Err(AppError::new(format!(
                "Cannot delete {}: a {label} job is using it. Stop the job first.",
                model.id
            )));
        }
        match model.source {
            ModelSource::HfCache => {
                // The repository's folder in the cache, named the way the Hub
                // names it. The id came from a folder name, but a path is
                // never built from text without checking where it lands.
                let folder = self
                    .paths
                    .hub_cache
                    .join(pmetal::core::paths::hub_repo_folder("models", &model.id));
                if folder.parent() != Some(self.paths.hub_cache.as_path()) || !folder.is_dir() {
                    return Err(AppError::new(format!(
                        "Could not find {} in the Hugging Face cache. Refresh the model list.",
                        model.id
                    )));
                }
                tokio::fs::remove_dir_all(&folder)
                    .await
                    .map_err(|e| AppError::new(format!("Could not delete {}: {e}", model.id)))?;
            }
            ModelSource::Trained | ModelSource::Custom => {
                let plan = self.scan_plan().await;
                let path = PathBuf::from(&model.path);
                let real = path
                    .canonicalize()
                    .map_err(|e| AppError::new(format!("Could not find {}: {e}", model.path)))?;
                let allowed = plan.roots().iter().any(|root| {
                    root.canonicalize()
                        .is_ok_and(|root| real != root && real.starts_with(root))
                });
                if !allowed {
                    return Err(AppError::new(format!(
                        "{} is not inside a folder PMetal manages, so it will not delete it. \
                         Delete it in Finder if you want it gone.",
                        model.path
                    )));
                }
                tokio::fs::remove_dir_all(&real)
                    .await
                    .map_err(|e| AppError::new(format!("Could not delete {}: {e}", model.path)))?;
            }
            _ => {
                return Err(AppError::new(format!(
                    "Cannot delete {}: unrecognised model source.",
                    model.id
                )));
            }
        }
        self.models.retain(|m| m.path != model.path).await;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
