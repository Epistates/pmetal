//! Scoped API key authentication, `chmod 600` keys-file loader, SIGHUP
//! hot-reload, and HMAC-SHA256 multi-tenant prefix-cache salt derivation.
//!
//! Integrates cleanly with [`crate::server::SecurityPolicy`] while preserving
//! full backwards compatibility with legacy `--api-key` / `PMETAL_ADMIN_API_KEY`
//! deployments.

use std::fmt;
use std::ops::{BitAnd, BitOr, BitOrAssign};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use axum::extract::FromRequestParts;
use axum::http::{HeaderMap, Method, header, request::Parts};
use sha2::{Digest, Sha256};

/// Environment variable naming an optional scoped API keys file.
pub const API_KEYS_FILE_ENV: &str = "PMETAL_API_KEYS_FILE";

/// HTTP request header carrying an optional client cache-isolation salt.
pub const CACHE_SALT_HEADER: &str = "x-cache-salt";

/// HTTP response header reporting the prefix-cache hit/miss diagnostic reason.
pub const CACHE_WHY_HEADER: &str = "x-pmetal-cache-why";

/// Sentinel tenant hash for unauthenticated / anonymous requests.
pub const ANONYMOUS_KEY_HASH: [u8; 32] = [0u8; 32];

/// Maximum keys-file size read into memory (4 MiB).
const MAX_KEYS_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Maximum `x-cache-salt` header length accepted into HMAC derivation.
const MAX_CLIENT_SALT_BYTES: usize = 256;

/// Domain separation prefix for multi-tenant prefix-cache HMAC derivation.
const CACHE_SALT_HMAC_DOMAIN: &[u8] = b"pmetal-prefix-cache-salt-v1\0";

// ────────────────────────────────────────────────────────────────────────────
// Scopes
// ────────────────────────────────────────────────────────────────────────────

/// Permission bitflags assigned to an API key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ApiKeyScope(u8);

impl ApiKeyScope {
    /// No permissions (open routes such as `/health` and `OPTIONS`).
    pub const NONE: Self = Self(0);
    /// Inference routes (`/v1/chat/completions`, `/v1/completions`,
    /// `/v1/responses`, `/v1/messages`, `/v1/embeddings`, multimodal routes,
    /// `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/v1/systemone`).
    pub const INFERENCE: Self = Self(1 << 0);
    /// Read-only inspection routes (`/v1/models`, `/v1/adapters` GET,
    /// `/v1/metrics`, `/metrics`, `/v1/messages/count_tokens`,
    /// `/v1/cluster/*` GET/previews, `/api/version`, `/api/tags`, `/api/ps`, `/api/show`).
    pub const READ: Self = Self(1 << 1);
    /// Model lifecycle / switching operations (`DELETE /v1/models/*`).
    pub const SWITCH: Self = Self(1 << 2);
    /// Privileged & destructive administrative operations (`POST /v1/adapters`,
    /// `DELETE /v1/adapters/*`, `POST /v1/cluster/peers`, `POST /api/pull`,
    /// `DELETE /api/delete`, `POST /v1/prompt_cache/flush`).
    ///
    /// Implies all lower scopes when evaluated with [`Self::satisfies`].
    pub const ADMIN: Self = Self(1 << 3);
    /// Standard non-admin scope granted to legacy `--api-key` entries when
    /// distinct admin keys or a scoped keys file are configured.
    pub const STANDARD: Self = Self(Self::INFERENCE.0 | Self::READ.0 | Self::SWITCH.0);
    /// Every permission bit combined.
    pub const ALL: Self = Self(Self::INFERENCE.0 | Self::READ.0 | Self::SWITCH.0 | Self::ADMIN.0);

    /// Raw bitmask representation.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Whether no scope bits are set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether every bit in `other` is set in `self`.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Whether `self` satisfies `required` (`ADMIN` satisfies every scope).
    pub const fn satisfies(self, required: Self) -> bool {
        required.0 == 0 || self.contains(Self::ADMIN) || self.contains(required)
    }

    /// Combine two scope sets.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Parse a single scope token (case-insensitive).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "inference" | "infer" => Some(Self::INFERENCE),
            "read" | "readonly" => Some(Self::READ),
            "switch" | "models" => Some(Self::SWITCH),
            "admin" => Some(Self::ADMIN),
            "standard" => Some(Self::STANDARD),
            "all" | "*" => Some(Self::ALL),
            _ => None,
        }
    }

    /// Parse a comma-separated scope list such as `"inference,read"`.
    pub fn parse_list(spec: &str) -> Result<Self, String> {
        let mut combined = Self::NONE;
        let mut count = 0usize;
        for part in spec.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let scope = Self::from_name(trimmed).ok_or_else(|| {
                format!(
                    "unknown API key scope `{trimmed}` (expected inference, read, switch, admin, or all)"
                )
            })?;
            combined |= scope;
            count += 1;
        }
        if count == 0 {
            return Err("API key entry must specify at least one scope".into());
        }
        Ok(combined)
    }
}

impl BitOr for ApiKeyScope {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for ApiKeyScope {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for ApiKeyScope {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl fmt::Display for ApiKeyScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("none");
        }
        let mut parts = Vec::with_capacity(4);
        if self.contains(Self::INFERENCE) {
            parts.push("inference");
        }
        if self.contains(Self::READ) {
            parts.push("read");
        }
        if self.contains(Self::SWITCH) {
            parts.push("switch");
        }
        if self.contains(Self::ADMIN) {
            parts.push("admin");
        }
        f.write_str(&parts.join(","))
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Constant-time SHA-256 & HMAC-SHA256 primitives
// ────────────────────────────────────────────────────────────────────────────

/// SHA-256 digest of a raw API key.
pub fn sha256_key(raw: &str) -> [u8; 32] {
    let digest = Sha256::digest(raw.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Constant-time equality over two 32-byte digests.
pub fn ct_eq_hash(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Constant-time membership check of `candidate` against plaintext `keys`.
pub fn ct_key_matches(keys: &[String], candidate: &str) -> bool {
    let cand_hash = sha256_key(candidate);
    let mut found = false;
    for key in keys {
        let key_hash = sha256_key(key);
        found |= ct_eq_hash(&key_hash, &cand_hash);
    }
    found
}

/// RFC 2104 HMAC-SHA256 using `sha2::Sha256`.
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    const BLOCK_SIZE: usize = 64;
    let mut key_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let hashed = Sha256::digest(key);
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK_SIZE];
    let mut opad = [0x5cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let outer_digest = outer.finalize();

    let mut out = [0u8; 32];
    out.copy_from_slice(&outer_digest);
    out
}

/// Mint a per-server 256-bit random secret from the OS CSPRNG (via UUID v4).
pub fn random_hmac_secret() -> [u8; 32] {
    let mut out = [0u8; 32];
    let a = uuid::Uuid::new_v4();
    let b = uuid::Uuid::new_v4();
    out[..16].copy_from_slice(a.as_bytes());
    out[16..].copy_from_slice(b.as_bytes());
    out
}

/// Derive a multi-tenant prefix-cache isolation salt via HMAC-SHA256.
///
/// - When `cache_salt_per_key` is `false` and `client_salt_header` is absent or
///   empty, returns `0` (shared global prefix cache).
/// - Otherwise mixes `tenant_key_hash` and any `x-cache-salt` header through
///   `HMAC-SHA256(server_secret, domain || tenant_key_hash || client_salt)` so
///   two distinct tenants can never collide or probe each other's prefix cache
///   even if they send identical `x-cache-salt` header values.
/// - Derived salts are always non-zero (`0` remapped to `1`) so they never
///   alias the unsalted global namespace.
pub fn derive_cache_salt(
    server_secret: &[u8; 32],
    tenant_key_hash: &[u8; 32],
    client_salt_header: Option<&str>,
    cache_salt_per_key: bool,
) -> u64 {
    let client_salt = client_salt_header
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let bytes = s.as_bytes();
            &bytes[..bytes.len().min(MAX_CLIENT_SALT_BYTES)]
        });
    if !cache_salt_per_key && client_salt.is_none() {
        return 0;
    }
    let salt_bytes = client_salt.unwrap_or(&[]);
    let mut msg = Vec::with_capacity(CACHE_SALT_HMAC_DOMAIN.len() + 32 + 4 + salt_bytes.len());
    msg.extend_from_slice(CACHE_SALT_HMAC_DOMAIN);
    msg.extend_from_slice(tenant_key_hash);
    msg.extend_from_slice(&(salt_bytes.len() as u32).to_be_bytes());
    msg.extend_from_slice(salt_bytes);
    let mac = hmac_sha256(server_secret, &msg);
    let raw = u64::from_le_bytes([
        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], mac[6], mac[7],
    ]);
    if raw == 0 { 1 } else { raw }
}

/// Extract candidate API keys presented in `Authorization: Bearer <key>` and
/// `x-api-key: <key>`.
pub fn presented_api_keys(headers: &HeaderMap) -> impl Iterator<Item = &str> {
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            let (scheme, token) = v.split_once(' ')?;
            scheme
                .eq_ignore_ascii_case("bearer")
                .then_some(token.trim())
                .filter(|t| !t.is_empty())
        });
    let api_key = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|k| !k.is_empty());
    bearer.into_iter().chain(api_key)
}

/// Authenticated caller identity attached to request extensions by the auth
/// middleware. Never retains the raw API secret.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedKey {
    /// SHA-256 hash of the presented API key.
    pub key_hash: [u8; 32],
    /// Optional human-readable identifier from the keys file.
    pub key_id: Option<String>,
    /// Granted permission scopes.
    pub scopes: ApiKeyScope,
}

/// Infallible Axum extractor retrieving [`AuthenticatedKey`] if authentication
/// middleware attached one to the request.
#[derive(Debug, Clone, Default)]
pub struct MaybeAuth(pub Option<AuthenticatedKey>);

impl<S: Send + Sync> FromRequestParts<S> for MaybeAuth {
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        Ok(Self(parts.extensions.get::<AuthenticatedKey>().cloned()))
    }
}

/// Resolve the caller's tenant key hash from an authenticated extension or
/// presented API-key header, falling back to [`ANONYMOUS_KEY_HASH`].
pub fn tenant_key_hash_from_headers(
    headers: &HeaderMap,
    auth: Option<&AuthenticatedKey>,
) -> [u8; 32] {
    if let Some(identity) = auth {
        return identity.key_hash;
    }
    if let Some(presented) = presented_api_keys(headers).next() {
        return sha256_key(presented);
    }
    ANONYMOUS_KEY_HASH
}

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

/// Verify that `path` is a regular file with safe permissions.
///
/// On Unix, rejects any file with group or world permission bits (`mode & 0o077 != 0`,
/// requiring `chmod 600` or stricter such as `0400`).
pub fn check_keys_file_permissions(path: &Path) -> Result<(), String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("cannot stat API keys file `{}`: {e}", path.display()))?;
    if !meta.is_file() {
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
    /// Whether outer authentication is active (standard keys or keys file configured).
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
        let auth_enabled = !api_keys.is_empty() || keys_file.is_some();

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
    if path == "/health" || *method == Method::OPTIONS {
        return ApiKeyScope::NONE;
    }

    // Privileged / destructive administrative endpoints.
    if (*method == Method::POST && path == "/v1/adapters")
        || (*method == Method::DELETE && path.starts_with("/v1/adapters/"))
        || (*method == Method::POST && path == "/v1/cluster/peers")
        || (*method == Method::POST && path == "/v1/prompt_cache/flush")
        || (*method == Method::POST && (path == "/api/pull" || path == "/ollama/api/pull"))
        || (*method == Method::DELETE && (path == "/api/delete" || path == "/ollama/api/delete"))
    {
        return ApiKeyScope::ADMIN;
    }

    // Model switching / unloading.
    if *method == Method::DELETE && path.starts_with("/v1/models/") {
        return ApiKeyScope::SWITCH;
    }

    // Read-only discovery, telemetry, and token counting.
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
        || path == "/v1/messages"
        || path == "/v1/responses"
        || path == "/v1/systemone"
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

    // Any unmatched or future read path defaults to `READ` so unknown routes
    // still require authentication and answer 404 only for valid callers.
    ApiKeyScope::READ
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
mod tests {
    use super::*;

    #[test]
    fn scope_bitflags_and_admin_implication() {
        let rw = ApiKeyScope::INFERENCE | ApiKeyScope::READ;
        assert!(rw.satisfies(ApiKeyScope::INFERENCE));
        assert!(rw.satisfies(ApiKeyScope::READ));
        assert!(!rw.satisfies(ApiKeyScope::SWITCH));
        assert!(!rw.satisfies(ApiKeyScope::ADMIN));
        assert_eq!(rw.to_string(), "inference,read");

        let admin = ApiKeyScope::ADMIN;
        assert!(admin.satisfies(ApiKeyScope::INFERENCE));
        assert!(admin.satisfies(ApiKeyScope::READ));
        assert!(admin.satisfies(ApiKeyScope::SWITCH));
        assert!(admin.satisfies(ApiKeyScope::ADMIN));

        assert_eq!(
            ApiKeyScope::parse_list("inference, read, switch").unwrap(),
            ApiKeyScope::STANDARD
        );
        assert!(ApiKeyScope::parse_list("bogus").is_err());
        assert!(ApiKeyScope::parse_list("  , ").is_err());
    }

    #[test]
    fn parses_line_based_and_json_keys_formats() {
        let line_content = "\
            # comment line\n\
            \n\
            sk-reader:read\n\
            sk:with:colon:inference,read\n\
            sk-boss:admin\n\
        ";
        let entries = parse_keys_file_content(line_content).unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].scopes, ApiKeyScope::READ);
        assert_eq!(entries[1].hash, sha256_key("sk:with:colon"));
        assert_eq!(
            entries[1].scopes,
            ApiKeyScope::INFERENCE | ApiKeyScope::READ
        );
        assert_eq!(entries[2].scopes, ApiKeyScope::ADMIN);

        let json_array = r#"[
            {"id": "svc-infer", "key": "sk-infer-1", "scopes": ["inference"]},
            {"id": "svc-switch", "key": "sk-switch-1", "scopes": "read,switch"}
        ]"#;
        let json_entries = parse_keys_file_content(json_array).unwrap();
        assert_eq!(json_entries.len(), 2);
        assert_eq!(json_entries[0].id.as_deref(), Some("svc-infer"));
        assert_eq!(json_entries[0].scopes, ApiKeyScope::INFERENCE);
        assert_eq!(
            json_entries[1].scopes,
            ApiKeyScope::READ | ApiKeyScope::SWITCH
        );

        let json_wrapped = r#"{"keys": [{"key": "sk-a", "scopes": ["admin"]}]}"#;
        let wrapped = parse_keys_file_content(json_wrapped).unwrap();
        assert_eq!(wrapped.len(), 1);
        assert_eq!(wrapped[0].scopes, ApiKeyScope::ADMIN);

        let json_map = r#"{"sk-m1": ["read"], "sk-m2": "inference,switch"}"#;
        let mapped = parse_keys_file_content(json_map).unwrap();
        assert_eq!(mapped.len(), 2);

        // Malformed line rejected.
        assert!(parse_keys_file_content("missing-colon-line").is_err());
        assert!(parse_keys_file_content(":read").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn keys_file_enforces_chmod_600_and_hot_reloads_atomically() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("keys.txt");
        std::fs::write(&file, "sk-v1:read\n").unwrap();

        // World/group-readable permissions MUST be rejected.
        for bad_mode in [0o644, 0o640, 0o604, 0o660, 0o666] {
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(bad_mode)).unwrap();
            let err = load_keys_file(&file).unwrap_err();
            assert!(
                err.contains("chmod 600"),
                "mode {bad_mode:04o} should mention chmod 600: {err}"
            );
        }

        // Fail-closed when constructing store against overly permissive file.
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
        let (bad_store, err) = ApiKeyStore::from_parts(&[], &[], Some(file.clone()));
        assert!(err.is_some());
        assert!(bad_store.is_auth_enabled());
        assert!(bad_store.authenticate("sk-v1").is_none());

        // `chmod 600` loads cleanly.
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        let (store, err) = ApiKeyStore::from_parts(&[], &[], Some(file.clone()));
        assert!(err.is_none(), "{err:?}");
        assert_eq!(
            store.authenticate("sk-v1").unwrap().scopes,
            ApiKeyScope::READ
        );
        assert!(store.authenticate("sk-v2").is_none());

        // Hot-reload atomically swaps in updated keys.
        std::fs::write(&file, "sk-v2:inference,switch\n").unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(store.reload().unwrap(), 1);
        assert!(store.authenticate("sk-v1").is_none());
        assert_eq!(
            store.authenticate("sk-v2").unwrap().scopes,
            ApiKeyScope::INFERENCE | ApiKeyScope::SWITCH
        );

        // Failed reload (e.g. accidental chmod 644 or syntax error) keeps previous valid snapshot.
        std::fs::write(&file, "broken-line-no-colon").unwrap();
        assert!(store.reload().is_err());
        assert!(store.authenticate("sk-v2").is_some());
    }

    #[test]
    fn hmac_cache_salt_isolates_tenants_even_with_matching_client_headers() {
        let secret = random_hmac_secret();
        let tenant_a = sha256_key("sk-tenant-a");
        let tenant_b = sha256_key("sk-tenant-b");

        // Disabled per-key salting + no header -> unsalted 0.
        assert_eq!(derive_cache_salt(&secret, &tenant_a, None, false), 0);
        assert_eq!(derive_cache_salt(&secret, &tenant_a, Some("  "), false), 0);

        // Per-key salting enabled -> distinct non-zero deterministic salts per tenant.
        let salt_a1 = derive_cache_salt(&secret, &tenant_a, None, true);
        let salt_a2 = derive_cache_salt(&secret, &tenant_a, None, true);
        let salt_b = derive_cache_salt(&secret, &tenant_b, None, true);
        assert_ne!(salt_a1, 0);
        assert_eq!(salt_a1, salt_a2);
        assert_ne!(salt_a1, salt_b);

        // Identical `x-cache-salt` header sent by two different tenants MUST still isolate!
        let salt_a_hdr = derive_cache_salt(&secret, &tenant_a, Some("shared-label"), false);
        let salt_b_hdr = derive_cache_salt(&secret, &tenant_b, Some("shared-label"), false);
        assert_ne!(salt_a_hdr, 0);
        assert_ne!(salt_b_hdr, 0);
        assert_ne!(salt_a_hdr, salt_b_hdr);

        // Same tenant with two different `x-cache-salt` headers isolates sessions.
        let salt_a_hdr2 = derive_cache_salt(&secret, &tenant_a, Some("other-label"), false);
        assert_ne!(salt_a_hdr, salt_a_hdr2);
    }

    #[test]
    fn route_scope_classification_covers_all_surface_groups() {
        assert_eq!(required_scope(&Method::GET, "/health"), ApiKeyScope::NONE);
        assert_eq!(
            required_scope(&Method::OPTIONS, "/v1/chat/completions"),
            ApiKeyScope::NONE
        );
        assert_eq!(
            required_scope(&Method::GET, "/v1/models"),
            ApiKeyScope::READ
        );
        assert_eq!(required_scope(&Method::GET, "/metrics"), ApiKeyScope::READ);
        assert_eq!(
            required_scope(&Method::POST, "/v1/chat/completions"),
            ApiKeyScope::INFERENCE
        );
        assert_eq!(
            required_scope(&Method::GET, "/v1/responses"),
            ApiKeyScope::INFERENCE
        );
        assert_eq!(
            required_scope(&Method::DELETE, "/v1/models/qwen3"),
            ApiKeyScope::SWITCH
        );
        assert_eq!(
            required_scope(&Method::POST, "/v1/prompt_cache/flush"),
            ApiKeyScope::ADMIN
        );
        assert_eq!(
            required_scope(&Method::POST, "/v1/adapters"),
            ApiKeyScope::ADMIN
        );
        assert_eq!(
            required_scope(&Method::DELETE, "/v1/adapters/sql"),
            ApiKeyScope::ADMIN
        );
        assert_eq!(
            required_scope(&Method::POST, "/api/pull"),
            ApiKeyScope::ADMIN
        );
    }
}
