//! Scoped API key authentication, `chmod 600` keys-file loader, SIGHUP
//! hot-reload, and HMAC-SHA256 multi-tenant prefix-cache salt derivation.
//!
//! Integrates cleanly with `crate::server::SecurityPolicy` while preserving
//! full backwards compatibility with legacy `--api-key` / `PMETAL_ADMIN_API_KEY`
//! deployments.

use axum::extract::FromRequestParts;
use axum::http::{HeaderMap, header, request::Parts};
use sha2::{Digest, Sha256};
use std::fmt;
use std::ops::{BitAnd, BitOr, BitOrAssign};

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
    /// `/v1/responses`, `/v1/messages`, `/v1/embeddings`, `/v1/rerank`,
    /// `/rerank`, multimodal routes, `/api/chat`, `/api/generate`,
    /// `/api/embed`, `/api/embeddings`, `/v1/systemone`).
    pub const INFERENCE: Self = Self(1 << 0);
    /// Read-only inspection routes (`/v1/models`, `/v1/adapters` GET,
    /// `/v1/metrics`, `/metrics`, `/v1/messages/count_tokens`,
    /// `/v1/cluster/*` GET/previews, `/api/version`, `/api/tags`, `/api/ps`, `/api/show`).
    pub const READ: Self = Self(1 << 1);
    /// Model lifecycle / switching operations (`DELETE /v1/models/*`).
    pub const SWITCH: Self = Self(1 << 2);
    /// Privileged & destructive administrative operations (`POST /v1/adapters`,
    /// `DELETE /v1/adapters/*`, `POST /v1/cluster/peers`, `POST /api/pull`,
    /// `DELETE /api/delete`, `POST /v1/prompt_cache/flush`, and the embedded
    /// `/admin` control plane (`GET /admin`, `GET /admin/api/overview`).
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

mod store;

pub use store::{
    ApiKeyStore, ScopedKeyEntry, check_keys_file_permissions, load_keys_file,
    parse_keys_file_content, required_scope, spawn_sighup_reloader,
};

#[cfg(test)]
mod tests;
