//! Scoped API keys-file loading, permission checks, hot reload, and route scope mapping.

use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use axum::http::Method;

use super::*;

// ────────────────────────────────────────────────────────────────────────────
// Scoped keys file parsing & Unix `chmod 600` validation
// ────────────────────────────────────────────────────────────────────────────

/// One hashed API key entry with its granted scopes.
#[derive(Debug, Clone)]
pub struct ScopedKeyEntry {
    /// SHA-256 digest of the raw API key.
    pub hash: [u8; 32],
    /// Granted scopes for this key.
    pub scopes: ApiKeyScope,
    /// Optional human-readable label.
    pub id: Option<String>,
}

/// Verify that `path` is a regular file (never a symlink) with safe permissions.
///
/// On Unix, rejects any symlink and any file with group or world permission bits
/// (`mode & 0o077 != 0`, requiring `chmod 600` or stricter such as `0400`).
pub fn check_keys_file_permissions(path: &Path) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| format!("cannot stat API keys file `{}`: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "API keys path `{}` is a symlink; symlinks are refused for security",
            path.display()
        ));
    }
    if !meta.file_type().is_file() {
        return Err(format!(
            "API keys path `{}` is not a regular file",
            path.display()
        ));
    }
    if meta.len() > MAX_KEYS_FILE_BYTES {
        return Err(format!(
            "API keys file `{}` exceeds maximum size of {} bytes",
            path.display(),
            MAX_KEYS_FILE_BYTES
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let mode = meta.mode() & 0o777;
        if (mode & 0o077) != 0 {
            return Err(format!(
                "API keys file `{}` has overly permissive mode {mode:04o}; group/world access is \
                 refused (run `chmod 600 {}`)",
                path.display(),
                path.display()
            ));
        }
    }
    Ok(())
}

fn decode_hex_32(hex: &str) -> Result<[u8; 32], String> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 || !trimmed.is_ascii() {
        return Err("`sha256` key digest must be 64 hex characters".into());
    }
    let mut out = [0u8; 32];
    for (slot, pair) in out.iter_mut().zip(trimmed.as_bytes().as_chunks::<2>().0) {
        let s = std::str::from_utf8(pair).map_err(|_| "invalid UTF-8 in hex digest".to_owned())?;
        *slot = u8::from_str_radix(s, 16)
            .map_err(|_| format!("invalid hex byte `{s}` in `sha256` digest"))?;
    }
    Ok(out)
}

fn parse_json_scopes(val: &serde_json::Value) -> Result<ApiKeyScope, String> {
    match val {
        serde_json::Value::String(s) => ApiKeyScope::parse_list(s),
        serde_json::Value::Array(items) => {
            let mut scopes = ApiKeyScope::NONE;
            for item in items {
                let s = item
                    .as_str()
                    .ok_or_else(|| "every entry in `scopes` array must be a string".to_owned())?;
                scopes |= ApiKeyScope::parse_list(s)?;
            }
            if scopes.is_empty() {
                return Err("`scopes` array must not be empty".into());
            }
            Ok(scopes)
        }
        _ => Err("`scopes` must be a comma-separated string or array of strings".into()),
    }
}

fn parse_json_key_entry(idx: usize, val: &serde_json::Value) -> Result<ScopedKeyEntry, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("keys[{idx}]: expected JSON object"))?;
    let hash = if let Some(raw_key) = obj.get("key").and_then(|v| v.as_str()) {
        let trimmed = raw_key.trim();
        if trimmed.is_empty() {
            return Err(format!("keys[{idx}].key must not be empty"));
        }
        sha256_key(trimmed)
    } else if let Some(hex) = obj.get("sha256").and_then(|v| v.as_str()) {
        decode_hex_32(hex).map_err(|e| format!("keys[{idx}]: {e}"))?
    } else {
        return Err(format!("keys[{idx}]: missing `key` or `sha256` field"));
    };
    let scopes_val = obj
        .get("scopes")
        .or_else(|| obj.get("scope"))
        .ok_or_else(|| format!("keys[{idx}]: missing `scopes` field"))?;
    let scopes = parse_json_scopes(scopes_val).map_err(|e| format!("keys[{idx}]: {e}"))?;
    let id = obj
        .get("id")
        .or_else(|| obj.get("name"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    Ok(ScopedKeyEntry { hash, scopes, id })
}

/// Parse scoped API keys from JSON or line-based `key:scope1,scope2` text.
///
/// Supported JSON shapes:
/// - `[{"key": "sk-...", "scopes": ["inference", "read"], "id": "tenant-a"}]`
/// - `{"keys": [ ... ]}`
/// - `{"sk-key-1": ["inference", "read"], "sk-key-2": "admin"}`
///
/// Supported line-based format:
/// - Blank lines and `# ...` comments are ignored.
/// - Each entry is `<key>:<scope1>,<scope2>` (splitting on the last `:`).
pub fn parse_keys_file_content(raw: &str) -> Result<Vec<ScopedKeyEntry>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') || trimmed.starts_with('{') {
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON in API keys file: {e}"))?;
        return match val {
            serde_json::Value::Array(items) => items
                .iter()
                .enumerate()
                .map(|(i, item)| parse_json_key_entry(i, item))
                .collect(),
            serde_json::Value::Object(map) => {
                if let Some(arr) = map.get("keys").and_then(|v| v.as_array()) {
                    arr.iter()
                        .enumerate()
                        .map(|(i, item)| parse_json_key_entry(i, item))
                        .collect()
                } else {
                    let mut out = Vec::with_capacity(map.len());
                    for (raw_key, scope_val) in map {
                        let key = raw_key.trim();
                        if key.is_empty() {
                            return Err("empty API key in JSON map".into());
                        }
                        let scopes = parse_json_scopes(&scope_val)?;
                        out.push(ScopedKeyEntry {
                            hash: sha256_key(key),
                            scopes,
                            id: None,
                        });
                    }
                    Ok(out)
                }
            }
            _ => Err("API keys JSON must be an array or object".into()),
        };
    }

    let mut entries = Vec::new();
    for (line_idx, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key_part, scopes_part) = line.rsplit_once(':').ok_or_else(|| {
            format!(
                "API keys file line {}: expected `key:scope1,scope2` format",
                line_idx + 1
            )
        })?;
        let key = key_part.trim();
        if key.is_empty() {
            return Err(format!(
                "API keys file line {}: key must not be empty",
                line_idx + 1
            ));
        }
        let scopes = ApiKeyScope::parse_list(scopes_part)
            .map_err(|e| format!("API keys file line {}: {e}", line_idx + 1))?;
        entries.push(ScopedKeyEntry {
            hash: sha256_key(key),
            scopes,
            id: None,
        });
    }
    Ok(entries)
}

/// Validate permissions (`chmod 600` on Unix) and load a scoped API keys file.
pub fn load_keys_file(path: &Path) -> Result<Vec<ScopedKeyEntry>, String> {
    check_keys_file_permissions(path)?;
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read API keys file `{}`: {e}", path.display()))?;
    parse_keys_file_content(&raw)
}

// ────────────────────────────────────────────────────────────────────────────
// Hot-reloadable ApiKeyStore
// ────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct KeyStoreSnapshot {
    static_entries: Vec<ScopedKeyEntry>,
    file_entries: Vec<ScopedKeyEntry>,
    /// Whether outer authentication is active (standard keys, admin keys, or keys file configured).
    auth_enabled: bool,
    /// Whether admin endpoints strictly require a key carrying [`ApiKeyScope::ADMIN`]
    /// (true when `admin_api_keys` / `PMETAL_ADMIN_API_KEY` or a scoped keys file is configured).
    explicit_admin_policy: bool,
}

/// Thread-safe, SIGHUP-reloadable store of hashed scoped API keys.
#[derive(Debug, Clone)]
pub struct ApiKeyStore {
    snapshot: Arc<RwLock<KeyStoreSnapshot>>,
    keys_file: Option<PathBuf>,
}

impl ApiKeyStore {
    /// Build a key store from static config keys, admin keys, and an optional
    /// scoped keys file.
    ///
    /// If `keys_file` is `Some` and initial loading fails (e.g. overly permissive
    /// Unix file mode or syntax error), the store fails **closed** (`auth_enabled = true`,
    /// empty `file_entries`) and returns the error message alongside the store so
    /// startup paths (`run_server`) can abort while router builders remain safe.
    pub fn from_parts(
        api_keys: &[String],
        admin_keys: &[String],
        keys_file: Option<PathBuf>,
    ) -> (Self, Option<String>) {
        let explicit_admin_policy = !admin_keys.is_empty() || keys_file.is_some();
        // Fail closed when only admin keys are configured so inference/read/switch
        // routes are never left unauthenticated.
        let auth_enabled = !api_keys.is_empty() || !admin_keys.is_empty() || keys_file.is_some();

        let mut static_entries = Vec::with_capacity(api_keys.len() + admin_keys.len());
        let regular_scope = if explicit_admin_policy {
            ApiKeyScope::STANDARD
        } else {
            ApiKeyScope::ALL
        };
        for key in api_keys {
            let trimmed = key.trim();
            if !trimmed.is_empty() {
                static_entries.push(ScopedKeyEntry {
                    hash: sha256_key(trimmed),
                    scopes: regular_scope,
                    id: None,
                });
            }
        }
        for key in admin_keys {
            let trimmed = key.trim();
            if !trimmed.is_empty() {
                static_entries.push(ScopedKeyEntry {
                    hash: sha256_key(trimmed),
                    scopes: ApiKeyScope::ALL,
                    id: None,
                });
            }
        }

        let (file_entries, load_err) = match &keys_file {
            Some(path) => match load_keys_file(path) {
                Ok(entries) => (entries, None),
                Err(err) => {
                    tracing::error!(
                        path = %path.display(),
                        error = %err,
                        "failed loading scoped API keys file; failing closed"
                    );
                    (Vec::new(), Some(err))
                }
            },
            None => (Vec::new(), None),
        };

        let store = Self {
            snapshot: Arc::new(RwLock::new(KeyStoreSnapshot {
                static_entries,
                file_entries,
                auth_enabled,
                explicit_admin_policy,
            })),
            keys_file,
        };
        (store, load_err)
    }

    /// Configured keys file path, if any.
    pub fn keys_file(&self) -> Option<&Path> {
        self.keys_file.as_deref()
    }

    /// Whether authentication is enforced on non-open endpoints.
    pub fn is_auth_enabled(&self) -> bool {
        self.snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .auth_enabled
    }

    /// Whether privileged admin routes strictly require [`ApiKeyScope::ADMIN`].
    pub fn has_explicit_admin_policy(&self) -> bool {
        self.snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .explicit_admin_policy
    }

    /// Number of active key entries (static + loaded from file).
    pub fn entry_count(&self) -> usize {
        let guard = self.snapshot.read().unwrap_or_else(|e| e.into_inner());
        guard.static_entries.len() + guard.file_entries.len()
    }

    /// Atomically reload entries from the configured keys file.
    ///
    /// On error (permission violation, I/O error, or parse failure), the previous
    /// live snapshot is preserved untouched.
    pub fn reload(&self) -> Result<usize, String> {
        let Some(ref path) = self.keys_file else {
            return Ok(0);
        };
        let loaded = load_keys_file(path)?;
        let count = loaded.len();
        let mut guard = self.snapshot.write().unwrap_or_else(|e| e.into_inner());
        guard.file_entries = loaded;
        Ok(count)
    }

    /// Authenticate `candidate` in constant time across all loaded entries.
    ///
    /// Never short-circuits on the first matching entry: iterates the entire
    /// store and unions scopes if the same key hash appears in multiple entries.
    pub fn authenticate(&self, candidate: &str) -> Option<AuthenticatedKey> {
        if candidate.is_empty() {
            return None;
        }
        let cand_hash = sha256_key(candidate);
        let guard = self.snapshot.read().unwrap_or_else(|e| e.into_inner());
        let mut matched = false;
        let mut scopes = ApiKeyScope::NONE;
        let mut key_id: Option<String> = None;
        for entry in guard.static_entries.iter().chain(guard.file_entries.iter()) {
            let eq = ct_eq_hash(&entry.hash, &cand_hash);
            if eq {
                matched = true;
                scopes |= entry.scopes;
                if key_id.is_none() {
                    key_id = entry.id.clone();
                }
            }
        }
        matched.then_some(AuthenticatedKey {
            key_hash: cand_hash,
            key_id,
            scopes,
        })
    }

    /// Authenticate against any API key presented in `headers`
    /// (`Authorization: Bearer <key>` or `x-api-key: <key>`).
    pub fn authenticate_headers(&self, headers: &HeaderMap) -> Option<AuthenticatedKey> {
        let mut best: Option<AuthenticatedKey> = None;
        for candidate in presented_api_keys(headers) {
            if let Some(auth) = self.authenticate(candidate) {
                best = match best {
                    None => Some(auth),
                    Some(_) if auth.scopes.contains(ApiKeyScope::ADMIN) => Some(auth),
                    Some(prev) => Some(prev),
                };
            }
        }
        best
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Route scope classification
// ────────────────────────────────────────────────────────────────────────────

/// Determine the minimum [`ApiKeyScope`] required for `(method, path)`.
pub fn required_scope(method: &Method, path: &str) -> ApiKeyScope {
    if path == "/health"
        || *method == Method::OPTIONS
        || (*method == Method::GET && (path == "/admin" || path == "/admin/"))
    {
        return ApiKeyScope::NONE;
    }

    // Privileged / destructive administrative endpoints and `/admin/api/*` control plane.
    if (*method == Method::GET && path.starts_with("/admin/api/"))
        || (*method == Method::POST && path == "/v1/adapters")
        || (*method == Method::DELETE && path.starts_with("/v1/adapters/"))
        || (*method == Method::DELETE && path.starts_with("/v1/models/"))
        || (*method == Method::POST && path == "/v1/cluster/peers")
        || (*method == Method::POST && path == "/v1/prompt_cache/flush")
        || (*method == Method::POST && (path == "/api/pull" || path == "/ollama/api/pull"))
        || (*method == Method::DELETE && (path == "/api/delete" || path == "/ollama/api/delete"))
    {
        return ApiKeyScope::ADMIN;
    }

    // Read-only discovery, telemetry, and token counting.
    if (*method == Method::GET || *method == Method::HEAD) && path == "/api/hello" {
        return ApiKeyScope::READ;
    }
    if *method == Method::GET
        && (path == "/v1/models"
            || path.starts_with("/v1/models/")
            || path == "/v1/adapters"
            || path == "/v1/metrics"
            || path == "/metrics"
            || path.starts_with("/v1/cluster/")
            || path == "/api/version"
            || path == "/api/tags"
            || path == "/api/ps"
            || path == "/ollama/api/version"
            || path == "/ollama/api/tags"
            || path == "/ollama/api/ps")
    {
        return ApiKeyScope::READ;
    }
    if *method == Method::POST
        && (path == "/v1/messages/count_tokens"
            || path == "/v1/cluster/previews"
            || path == "/api/show"
            || path == "/ollama/api/show")
    {
        return ApiKeyScope::READ;
    }

    // Inference endpoints (including WebSocket `GET /v1/responses`).
    if path == "/v1/chat/completions"
        || path == "/v1/completions"
        || path == "/v1/embeddings"
        || path == "/v1/rerank"
        || path == "/rerank"
        || path == "/v1/messages"
        || path == "/v1/responses"
        || path == "/v1/systemone"
        || path == "/v1/decisions"
        || path == "/systemone"
        || path == "/decisions"
        || path.starts_with("/v1/audio/")
        || path.starts_with("/v1/images/")
        || path.starts_with("/v1/videos/")
        || path.starts_with("/v1/video/")
        || path == "/api/chat"
        || path == "/api/generate"
        || path == "/api/embed"
        || path == "/api/embeddings"
        || path == "/ollama/api/chat"
        || path == "/ollama/api/generate"
        || path == "/ollama/api/embed"
        || path == "/ollama/api/embeddings"
    {
        return ApiKeyScope::INFERENCE;
    }

    // Fail closed for unmatched mutating or non-read methods so future/unknown
    // write routes cannot be invoked by read-only keys. Safe read methods
    // (`GET`/`HEAD`) default to `READ` so unknown paths answer 404 only for
    // authenticated callers.
    if matches!(*method, Method::GET | Method::HEAD) {
        ApiKeyScope::READ
    } else {
        ApiKeyScope::ADMIN
    }
}

// ────────────────────────────────────────────────────────────────────────────
// SIGHUP hot-reload background task
// ────────────────────────────────────────────────────────────────────────────

/// Spawn a Unix `SIGHUP` hot-reload task for `store` when a keys file is
/// configured. Stops cleanly when `shutdown_rx` receives `true` or closes.
pub fn spawn_sighup_reloader(
    store: ApiKeyStore,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> Option<tokio::task::JoinHandle<()>> {
    let path = store.keys_file()?.to_path_buf();
    #[cfg(unix)]
    {
        Some(tokio::spawn(async move {
            let mut hup =
                match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()) {
                    Ok(sig) => sig,
                    Err(err) => {
                        tracing::warn!(
                            path = %path.display(),
                            error = %err,
                            "could not register SIGHUP handler for API keys hot-reload"
                        );
                        return;
                    }
                };
            loop {
                tokio::select! {
                    biased;
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    tick = hup.recv() => {
                        if tick.is_none() {
                            break;
                        }
                        match store.reload() {
                            Ok(count) => tracing::info!(
                                path = %path.display(),
                                loaded_keys = count,
                                "reloaded scoped API keys file on SIGHUP"
                            ),
                            Err(err) => tracing::error!(
                                path = %path.display(),
                                error = %err,
                                "SIGHUP API keys reload failed; keeping previous active keys"
                            ),
                        }
                    }
                }
            }
        }))
    }
    #[cfg(not(unix))]
    {
        let _ = (path, &mut shutdown_rx);
        None
    }
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn keys_file_rejects_symlinks_and_fails_closed() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("real_keys.txt");
        let link = dir.path().join("keys_link.txt");
        std::fs::write(&target, "sk-real:read\n").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let err = check_keys_file_permissions(&link).unwrap_err();
        assert!(err.contains("symlink"), "unexpected error: {err}");
        assert!(load_keys_file(&link).is_err());

        let (store, load_err) = ApiKeyStore::from_parts(&[], &[], Some(link));
        assert!(load_err.is_some());
        assert!(store.is_auth_enabled());
        assert!(store.authenticate("sk-real").is_none());
    }

    #[test]
    fn required_scope_fails_closed_for_unmatched_mutating_methods() {
        for method in [
            Method::POST,
            Method::PUT,
            Method::PATCH,
            Method::DELETE,
            Method::TRACE,
        ] {
            assert_eq!(
                required_scope(&method, "/v1/future-endpoint"),
                ApiKeyScope::ADMIN,
                "method {method} on unknown path must require ADMIN"
            );
        }
        assert_eq!(required_scope(&Method::POST, "/admin"), ApiKeyScope::ADMIN);
        assert_eq!(
            required_scope(&Method::PUT, "/v1/adapters/sql"),
            ApiKeyScope::ADMIN
        );
        assert_eq!(
            required_scope(&Method::GET, "/v1/unknown"),
            ApiKeyScope::READ
        );
        assert_eq!(
            required_scope(&Method::HEAD, "/v1/unknown"),
            ApiKeyScope::READ
        );
        assert_eq!(
            required_scope(&Method::OPTIONS, "/v1/unknown"),
            ApiKeyScope::NONE
        );
    }

    #[test]
    fn from_parts_admin_only_enables_auth_and_fails_closed() {
        let (store, err) = ApiKeyStore::from_parts(&[], &["sk-admin-only".to_owned()], None);
        assert!(err.is_none());
        assert!(store.is_auth_enabled());
        assert!(store.has_explicit_admin_policy());
        let auth = store.authenticate("sk-admin-only").unwrap();
        assert_eq!(auth.scopes, ApiKeyScope::ALL);
        assert!(store.authenticate("sk-other").is_none());

        let (open_store, open_err) = ApiKeyStore::from_parts(&[], &[], None);
        assert!(open_err.is_none());
        assert!(!open_store.is_auth_enabled());
        assert!(!open_store.has_explicit_admin_policy());
    }
}
