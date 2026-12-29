//! What the app holds while it runs, and the operations on it.
//!
//! The Tauri commands are thin wrappers over these methods, so everything
//! with a rule in it (what may be deleted, what a path must be, where the
//! token goes) can be tested without a window.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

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

const CLI_PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_PROBE_OUTPUT_BYTES: usize = 1024 * 1024;
const TOOL_APPROVAL_TTL: Duration = Duration::from_secs(10 * 60);
const MAX_PENDING_TOOL_APPROVALS: usize = 256;

#[derive(Debug, Clone)]
struct PendingToolApproval {
    tool: String,
    arguments_key: String,
    expires_at: Instant,
}

/// Canonical JSON encoding for stable argument comparison regardless of object key order.
fn canonical_json_key(value: &serde_json::Value) -> String {
    fn sort_value(v: &serde_json::Value) -> serde_json::Value {
        match v {
            serde_json::Value::Object(map) => {
                let mut sorted: std::collections::BTreeMap<String, serde_json::Value> =
                    std::collections::BTreeMap::new();
                for (k, val) in map {
                    sorted.insert(k.clone(), sort_value(val));
                }
                let mut out = serde_json::Map::with_capacity(sorted.len());
                for (k, val) in sorted {
                    out.insert(k, val);
                }
                serde_json::Value::Object(out)
            }
            serde_json::Value::Array(items) => {
                serde_json::Value::Array(items.iter().map(sort_value).collect())
            }
            other => other.clone(),
        }
    }
    serde_json::to_string(&sort_value(value)).unwrap_or_default()
}

/// Backend-enforced, single-use, expiring approval tokens bound to `(tool, arguments)`.
/// Ensures compromised or buggy webview JS cannot invoke `run_sandboxed_tool` arbitrarily
/// or tamper with tool arguments after the model emits a call.
#[derive(Default)]
pub struct ToolApprovals {
    pending: Mutex<HashMap<String, PendingToolApproval>>,
}

impl ToolApprovals {
    pub fn issue(&self, tool: &str, arguments: &serde_json::Value) -> String {
        self.issue_with_ttl(tool, arguments, TOOL_APPROVAL_TTL)
    }

    pub fn issue_with_ttl(
        &self,
        tool: &str,
        arguments: &serde_json::Value,
        ttl: Duration,
    ) -> String {
        let now = Instant::now();
        let token = uuid::Uuid::new_v4().to_string();
        let entry = PendingToolApproval {
            tool: tool.trim().to_owned(),
            arguments_key: canonical_json_key(arguments),
            expires_at: now + ttl,
        };
        if let Ok(mut map) = self.pending.lock() {
            map.retain(|_, v| v.expires_at > now);
            while map.len() >= MAX_PENDING_TOOL_APPROVALS {
                if let Some(oldest) = map
                    .iter()
                    .min_by_key(|(_, v)| v.expires_at)
                    .map(|(k, _)| k.clone())
                {
                    map.remove(&oldest);
                } else {
                    break;
                }
            }
            map.insert(token.clone(), entry);
        }
        token
    }

    pub fn consume(
        &self,
        token: Option<&str>,
        tool: &str,
        arguments: &serde_json::Value,
    ) -> Result<()> {
        let token = token
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                AppError::new("Tool execution requires a valid backend-issued approval token.")
            })?;
        let now = Instant::now();
        let mut map = self
            .pending
            .lock()
            .map_err(|_| AppError::new("Tool approval store is unavailable."))?;
        map.retain(|_, v| v.expires_at > now);
        let entry = map.remove(token).ok_or_else(|| {
            AppError::new("Tool approval token is invalid, expired, or has already been used.")
        })?;
        if entry.tool != tool.trim() {
            return Err(AppError::new(
                "Tool approval token does not match the requested tool.",
            ));
        }
        if entry.arguments_key != canonical_json_key(arguments) {
            return Err(AppError::new(
                "Tool approval token does not match the requested tool arguments.",
            ));
        }
        Ok(())
    }
}

/// Run a CLI subprocess probe with a bounded timeout while draining `stdout`
/// concurrently so output exceeding the OS pipe buffer cannot deadlock.
pub(crate) fn run_probe_with_timeout(
    path: &Path,
    args: &[&str],
    timeout: Duration,
) -> Option<String> {
    use std::io::Read;

    let mut child = std::process::Command::new(path)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut captured = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            match stdout.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let remaining = MAX_PROBE_OUTPUT_BYTES.saturating_sub(captured.len());
                    if remaining > 0 {
                        let take = n.min(remaining);
                        captured.extend_from_slice(&buf[..take]);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        captured
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let status = status?;
    if !status.success() {
        return None;
    }
    let bytes = reader.join().ok()?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

fn parse_help_subcommands(help: &str) -> Vec<String> {
    let mut subs = Vec::new();
    let mut in_commands = false;
    for line in help.lines() {
        let trimmed = line.trim();
        if trimmed == "Commands:" {
            in_commands = true;
            continue;
        }
        if in_commands {
            if trimmed.is_empty() || !line.starts_with(' ') {
                if trimmed == "Options:" || trimmed == "Arguments:" {
                    break;
                }
                continue;
            }
            if let Some(cmd) = trimmed.split_whitespace().next()
                && cmd != "help"
                && !subs.iter().any(|existing| existing == cmd)
            {
                subs.push(cmd.to_string());
            }
        }
    }
    subs
}

fn inspect_binary_with_timeout(
    located: std::result::Result<(PathBuf, pmetal_supervisor::BinarySource), String>,
) -> pmetal_supervisor::BinaryInfo {
    let expected_version = env!("CARGO_PKG_VERSION").to_string();
    match located {
        Err(err) => pmetal_supervisor::BinaryInfo {
            path: None,
            source: pmetal_supervisor::BinarySource::Missing,
            version: None,
            expected_version,
            subcommands: Vec::new(),
            warning: Some(err.clone()),
            error: Some(err),
        },
        Ok((path, source)) => {
            let version = run_probe_with_timeout(&path, &["--version"], CLI_PROBE_TIMEOUT)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let subcommands = run_probe_with_timeout(&path, &["--help"], CLI_PROBE_TIMEOUT)
                .map(|help| parse_help_subcommands(&help))
                .unwrap_or_default();
            let mut warnings = Vec::new();
            if let Some(ref v) = version
                && !v.contains(&expected_version)
            {
                warnings.push(format!(
                    "Active binary reports `{v}` (expected `{expected_version}` from `{}`). Some newer subcommands or flags may fail until `cargo build -p pmetal --features full` updates your binary.",
                    path.display()
                ));
            }
            if !subcommands.is_empty() && !subcommands.iter().any(|c| c == "speak") {
                warnings.push(format!(
                    "Binary `{}` appears built without multimodal/speech subcommands (e.g. `speak`). Rebuild with `--features full`.",
                    path.display()
                ));
            }
            pmetal_supervisor::BinaryInfo {
                path: Some(path.display().to_string()),
                source,
                version,
                expected_version,
                subcommands,
                warning: (!warnings.is_empty()).then(|| warnings.join(" ")),
                error: None,
            }
        }
    }
}

pub struct AppState {
    pub paths: AppPaths,
    settings: RwLock<Settings>,
    pub token: HfToken,
    pub jobs: JobHub,
    binary_source: pmetal_supervisor::BinarySource,
    binary_info_cache: tokio::sync::OnceCell<pmetal_supervisor::BinaryInfo>,
    token_set_cache: RwLock<Option<bool>>,
    pub tool_approvals: std::sync::Arc<ToolApprovals>,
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
        let tool_approvals = std::sync::Arc::new(ToolApprovals::default());
        Self {
            binary_source,
            binary_info_cache: tokio::sync::OnceCell::new(),
            token_set_cache: RwLock::new(None),
            jobs: JobHub::new(binary.clone(), paths.output_root.clone()),
            paths,
            settings: RwLock::new(settings),
            token,
            models: CachedScan::default(),
            datasets: CachedScan::default(),
            gpu_ready: tokio::sync::OnceCell::new(),
            downloads,
            chat: Chat::new_with_approvals(binary.clone(), tool_approvals.clone()),
            tool_approvals,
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

    /// Allowlisted filesystem roots for asset preview and inline image reads.
    /// Does not touch Keychain or spawn CLI subprocesses.
    pub async fn allowed_asset_roots(&self) -> Vec<PathBuf> {
        let mut allowed = vec![self.paths.output_root.clone(), self.paths.hub_cache.clone()];
        let custom_dirs = self.settings.read().await.custom_model_dirs.clone();
        for dir in custom_dirs {
            allowed.push(pmetal::core::paths::expand_home(&dir));
        }
        allowed
    }

    async fn cached_binary_info(&self) -> pmetal_supervisor::BinaryInfo {
        let selected = self.binary.clone().map(|path| (path, self.binary_source));
        let fallback_err = self.binary.as_ref().err().cloned();
        let fallback_path = self.binary.as_ref().ok().map(|p| p.display().to_string());
        self.binary_info_cache
            .get_or_init(|| async move {
                tokio::task::spawn_blocking(move || inspect_binary_with_timeout(selected))
                    .await
                    .unwrap_or_else(|_| pmetal_supervisor::BinaryInfo {
                        path: fallback_path,
                        source: pmetal_supervisor::BinarySource::Missing,
                        version: None,
                        expected_version: env!("CARGO_PKG_VERSION").to_string(),
                        subcommands: Vec::new(),
                        warning: None,
                        error: fallback_err,
                    })
            })
            .await
            .clone()
    }

    async fn cached_token_is_set(&self) -> bool {
        if let Some(cached) = *self.token_set_cache.read().await {
            return cached;
        }
        let store = self.token.clone();
        let present = tokio::task::spawn_blocking(move || store.is_set())
            .await
            .unwrap_or(false);
        *self.token_set_cache.write().await = Some(present);
        present
    }

    pub async fn config(&self) -> ConfigView {
        let settings = self.settings.read().await.clone();
        let (hf_token_set, binary_info) =
            tokio::join!(self.cached_token_is_set(), self.cached_binary_info());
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
        *self.token_set_cache.write().await = Some(true);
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
        *self.token_set_cache.write().await = Some(false);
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
