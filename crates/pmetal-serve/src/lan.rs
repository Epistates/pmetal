//! Transparent LAN peer discovery & `model@peer` federation.
//!
//! When peers advertise over the LAN multicast beacon (or are registered statically
//! via `--peer` or `POST /v1/cluster/peers`), `GET /v1/models` lists remote
//! models as `<model>@<peer>`, and requests targeting `<model>@<peer>` proxy
//! seamlessly (JSON or SSE/NDJSON stream) to that Mac's HTTP endpoint.
//!
//! # Security Model
//!
//! - Peer URLs are restricted to `http`/`https` schemes targeting loopback,
//!   RFC 1918 private networks, IPv6 ULA (`fc00::/7`), or explicitly configured
//!   peer CIDRs (`ServeConfig::allowed_peer_cidrs` / `PMETAL_ALLOWED_PEER_CIDRS`).
//!   Link-local metadata (`169.254.0.0/16`, `fe80::/10`), multicast,
//!   unspecified, broadcast, and public internet SSRF targets are refused (with
//!   DNS resolution verification and HTTP redirects disabled).
//! - Unpinned UDP beacon announcements never overwrite `pinned: true` peers.
//! - When a cluster secret (`ServeConfig::cluster_secret` or
//!   `PMETAL_CLUSTER_SECRET`) is configured, UDP beacons are authenticated with
//!   HMAC-SHA256 + timestamp replay-window validation (constant-time compare)
//!   and unauthenticated beacons are dropped.
//! - Outbound peer proxy requests never forward caller `Authorization` or
//!   `x-api-key` headers; only the explicit dedicated [`CLUSTER_SECRET_HEADER`]
//!   is sent when a cluster secret is configured.

use crate::error::{ErrorInfo, ServeError};
use crate::routes::AppState;
use crate::types::ModelInfo;
use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use futures::TryStreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

const LAN_MULTICAST_ADDR: Ipv4Addr = Ipv4Addr::new(224, 0, 0, 251);
const LAN_BEACON_PORT: u16 = 5354;
const PEER_TTL: Duration = Duration::from_secs(30);
const BEACON_REPLAY_WINDOW_SECS: u64 = 60;
const BEACON_SIG_VERSION: u8 = 1;
const BEACON_HMAC_DOMAIN: &[u8] = b"pmetal-lan-beacon-v1\0";
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(3);
const LAZY_PRUNE_THRESHOLD: usize = 64;

/// Environment variable listing comma-separated additional allowed peer CIDRs.
pub const ALLOWED_PEER_CIDRS_ENV: &str = "PMETAL_ALLOWED_PEER_CIDRS";

/// Dedicated header carrying the configured cluster secret on peer proxy calls.
/// Caller `Authorization` and `x-api-key` headers are never forwarded to peers.
pub const CLUSTER_SECRET_HEADER: &str = "x-pmetal-cluster-secret";

/// Split `"qwen3@mac-studio"` into `Some(("qwen3", "mac-studio"))`.
pub fn split_model_peer(requested: &str) -> Option<(&str, &str)> {
    let (model, peer) = requested.rsplit_once('@')?;
    if model.is_empty() || peer.is_empty() {
        return None;
    }
    Some((model, peer))
}

/// Parsed IPv4 or IPv6 CIDR block for explicitly configured peer allowlists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpCidr {
    V4 { net: u32, mask: u32 },
    V6 { net: u128, mask: u128 },
}

impl IpCidr {
    /// Parse a CIDR string such as `"100.64.0.0/10"` or `"fd00::/8"`.
    pub fn parse(spec: &str) -> Option<Self> {
        let (addr_str, prefix_str) = spec.trim().split_once('/')?;
        let prefix: u32 = prefix_str.trim().parse().ok()?;
        match addr_str.trim().parse::<IpAddr>().ok()? {
            IpAddr::V4(v4) if prefix <= 32 => {
                let mask = if prefix == 0 {
                    0u32
                } else {
                    u32::MAX << (32 - prefix)
                };
                Some(Self::V4 {
                    net: u32::from(v4) & mask,
                    mask,
                })
            }
            IpAddr::V6(v6) if prefix <= 128 => {
                let mask = if prefix == 0 {
                    0u128
                } else {
                    u128::MAX << (128 - prefix)
                };
                Some(Self::V6 {
                    net: u128::from(v6) & mask,
                    mask,
                })
            }
            _ => None,
        }
    }

    /// Whether `ip` falls inside this CIDR range.
    pub fn contains(&self, ip: IpAddr) -> bool {
        match (*self, ip) {
            (Self::V4 { net, mask }, IpAddr::V4(v4)) => (u32::from(v4) & mask) == net,
            (Self::V6 { net, mask }, IpAddr::V6(v6)) => (u128::from(v6) & mask) == net,
            _ => false,
        }
    }
}

/// Parse a slice of CIDR strings, logging a warning for any invalid entry.
pub fn parse_peer_cidrs(specs: &[String]) -> Vec<IpCidr> {
    let mut out = Vec::new();
    for spec in specs {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            continue;
        }
        match IpCidr::parse(trimmed) {
            Some(cidr) => out.push(cidr),
            None => {
                tracing::warn!(cidr = %spec, "ignoring invalid LAN peer CIDR specification");
            }
        }
    }
    out
}

/// Return `true` iff `ip` is permitted as a LAN federation peer address.
///
/// Always rejects link-local metadata (`169.254.0.0/16`, `fe80::/10`),
/// unspecified (`0.0.0.0/8`, `::`), multicast, broadcast, and public internet
/// addresses (unless an IP matches an explicitly configured CIDR in
/// `allowed_cidrs`, still never permitting link-local/unspecified/multicast).
pub fn is_allowed_peer_ip(ip: IpAddr, allowed_cidrs: &[IpCidr]) -> bool {
    match ip {
        IpAddr::V4(v4) => is_allowed_peer_ipv4(v4, allowed_cidrs),
        IpAddr::V6(v6) => is_allowed_peer_ipv6(v6, allowed_cidrs),
    }
}

fn is_allowed_peer_ipv4(v4: Ipv4Addr, allowed_cidrs: &[IpCidr]) -> bool {
    let octets = v4.octets();
    // Always reject unspecified / "this network" (0.0.0.0/8), link-local metadata
    // (169.254.0.0/16), multicast (224.0.0.0/4), and broadcast (255.255.255.255).
    if v4.is_unspecified()
        || octets[0] == 0
        || v4.is_link_local()
        || v4.is_multicast()
        || v4.is_broadcast()
    {
        return false;
    }
    if v4.is_loopback() || v4.is_private() {
        return true;
    }
    allowed_cidrs.iter().any(|c| c.contains(IpAddr::V4(v4)))
}

fn is_allowed_peer_ipv6(v6: Ipv6Addr, allowed_cidrs: &[IpCidr]) -> bool {
    if let Some(mapped) = v6.to_ipv4_mapped() {
        return is_allowed_peer_ipv4(mapped, allowed_cidrs);
    }
    let segs = v6.segments();
    let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
    if v6.is_unspecified() || v6.is_multicast() || is_link_local {
        return false;
    }
    let is_ula = (segs[0] & 0xfe00) == 0xfc00;
    if v6.is_loopback() || is_ula {
        return true;
    }
    allowed_cidrs.iter().any(|c| c.contains(IpAddr::V6(v6)))
}

#[derive(Debug, Clone)]
struct ParsedPeerUrl {
    normalized: String,
    host: String,
    port: u16,
    literal_ip: Option<IpAddr>,
}

/// Synchronous URL syntax and literal-IP validation for a peer `base_url`.
fn validate_peer_base_url_syntax(
    raw: &str,
    allowed_cidrs: &[IpCidr],
) -> Result<ParsedPeerUrl, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("`base_url` must not be empty".into());
    }
    if trimmed
        .bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err("`base_url` must not contain whitespace or control characters".into());
    }
    if trimmed.contains('?') || trimmed.contains('#') {
        return Err("`base_url` must not contain query or fragment components".into());
    }
    let uri: Uri = trimmed
        .parse()
        .map_err(|_| "invalid `base_url` syntax".to_owned())?;
    let scheme = uri
        .scheme_str()
        .ok_or_else(|| "`base_url` must include an `http` or `https` scheme".to_owned())?;
    let default_port = if scheme.eq_ignore_ascii_case("http") {
        80
    } else if scheme.eq_ignore_ascii_case("https") {
        443
    } else {
        return Err(format!(
            "`base_url` scheme `{scheme}` is not allowed; only `http` and `https` are supported"
        ));
    };
    let authority = uri
        .authority()
        .ok_or_else(|| "`base_url` must include a host".to_owned())?;
    if authority.as_str().contains('@') {
        return Err("`base_url` must not contain userinfo credentials".into());
    }
    let path = uri.path();
    if !path.is_empty() && path != "/" {
        return Err("`base_url` must not include a path component".into());
    }
    let raw_host = authority.host();
    if raw_host.is_empty() {
        return Err("`base_url` host must not be empty".into());
    }
    let host_unbracketed = raw_host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw_host);
    let port = authority.port_u16().unwrap_or(default_port);
    if port == 0 {
        return Err("`base_url` port must be non-zero".into());
    }

    let literal_ip = host_unbracketed.parse::<IpAddr>().ok();
    if let Some(ip) = literal_ip {
        if !is_allowed_peer_ip(ip, allowed_cidrs) {
            return Err(format!(
                "peer IP `{ip}` is not in an allowed loopback, private LAN, ULA, or configured CIDR range"
            ));
        }
    } else {
        let lower = host_unbracketed.to_ascii_lowercase();
        if lower == "metadata.google.internal"
            || lower == "metadata"
            || lower == "instance-data"
            || lower.ends_with(".internal.cloudapp.net")
        {
            return Err(format!("peer hostname `{host_unbracketed}` is forbidden"));
        }
    }

    let normalized = format!("{}://{}", scheme.to_ascii_lowercase(), authority.as_str());
    Ok(ParsedPeerUrl {
        normalized,
        host: host_unbracketed.to_owned(),
        port,
        literal_ip,
    })
}

/// Full asynchronous SSRF validation for a peer `base_url`: enforces `http`/`https`
/// scheme, rejects userinfo/query/fragment/path, and verifies that either the
/// literal IP or **every** DNS-resolved IP lies within allowed loopback, RFC 1918
/// private, IPv6 ULA, or configured peer CIDR ranges.
pub async fn validate_peer_base_url(raw: &str, allowed_cidrs: &[IpCidr]) -> Result<String, String> {
    let parsed = validate_peer_base_url_syntax(raw, allowed_cidrs)?;
    if parsed.literal_ip.is_some() {
        return Ok(parsed.normalized);
    }
    let lookup = tokio::time::timeout(
        DNS_LOOKUP_TIMEOUT,
        tokio::net::lookup_host((parsed.host.as_str(), parsed.port)),
    )
    .await
    .map_err(|_| format!("DNS lookup timed out for peer host `{}`", parsed.host))?
    .map_err(|_| format!("DNS lookup failed for peer host `{}`", parsed.host))?;

    let mut resolved_any = false;
    for addr in lookup {
        resolved_any = true;
        if !is_allowed_peer_ip(addr.ip(), allowed_cidrs) {
            return Err(format!(
                "peer host `{}` resolved to disallowed IP `{}`",
                parsed.host,
                addr.ip()
            ));
        }
    }
    if !resolved_any {
        return Err(format!(
            "peer host `{}` resolved to no IP addresses",
            parsed.host
        ));
    }
    Ok(parsed.normalized)
}

/// RFC 2104 HMAC-SHA256 using `sha2::Sha256`.
fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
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

/// Constant-time byte slice equality.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn hex_decode_32(hex: &str) -> Option<[u8; 32]> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 || !trimmed.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (slot, pair) in out.iter_mut().zip(trimmed.as_bytes().as_chunks::<2>().0) {
        let s = std::str::from_utf8(pair).ok()?;
        *slot = u8::from_str_radix(s, 16).ok()?;
    }
    Some(out)
}

fn canonical_beacon_signing_bytes(ts: u64, ann: &LanPeerAnnouncement) -> Vec<u8> {
    let mut buf = Vec::with_capacity(128);
    buf.extend_from_slice(BEACON_HMAC_DOMAIN);
    buf.push(BEACON_SIG_VERSION);
    buf.extend_from_slice(&ts.to_be_bytes());
    buf.extend_from_slice(&(ann.peer.len() as u32).to_be_bytes());
    buf.extend_from_slice(ann.peer.as_bytes());
    buf.extend_from_slice(&(ann.base_url.len() as u32).to_be_bytes());
    buf.extend_from_slice(ann.base_url.as_bytes());
    buf.extend_from_slice(&ann.updated_at.to_be_bytes());
    buf.extend_from_slice(&(ann.models.len() as u32).to_be_bytes());
    for m in &ann.models {
        buf.extend_from_slice(&(m.len() as u32).to_be_bytes());
        buf.extend_from_slice(m.as_bytes());
    }
    buf
}

/// Wire announcement exchanged by LAN `pmetal serve` instances.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanPeerAnnouncement {
    pub peer: String,
    pub base_url: String,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub updated_at: u64,
}

/// HMAC-SHA256 authenticated LAN UDP beacon envelope with timestamp replay
/// protection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedLanBeacon {
    pub v: u8,
    pub ts: u64,
    pub announcement: LanPeerAnnouncement,
    pub mac: String,
}

/// Encode a LAN beacon frame, signing it with HMAC-SHA256 when `secret` is set.
pub fn encode_lan_beacon(
    announcement: &LanPeerAnnouncement,
    secret: Option<&str>,
    now_secs: u64,
) -> Option<Vec<u8>> {
    match secret {
        Some(sec) if !sec.is_empty() => {
            let signing = canonical_beacon_signing_bytes(now_secs, announcement);
            let tag = hmac_sha256(sec.as_bytes(), &signing);
            let env = SignedLanBeacon {
                v: BEACON_SIG_VERSION,
                ts: now_secs,
                announcement: announcement.clone(),
                mac: hex_encode(&tag),
            };
            serde_json::to_vec(&env).ok()
        }
        _ => serde_json::to_vec(announcement).ok(),
    }
}

/// Decode and verify an incoming LAN UDP beacon frame.
///
/// When `secret` is `Some`, unsigned beacons, unknown versions, stale/future
/// timestamps outside ±`BEACON_REPLAY_WINDOW_SECS`, and invalid MACs are
/// dropped (constant-time MAC comparison).
pub fn decode_lan_beacon(
    bytes: &[u8],
    secret: Option<&str>,
    now_secs: u64,
) -> Option<LanPeerAnnouncement> {
    if let Some(sec) = secret.filter(|s| !s.is_empty()) {
        let env: SignedLanBeacon = serde_json::from_slice(bytes).ok()?;
        if env.v != BEACON_SIG_VERSION {
            return None;
        }
        if now_secs.abs_diff(env.ts) > BEACON_REPLAY_WINDOW_SECS {
            tracing::debug!(
                peer = %env.announcement.peer,
                ts = env.ts,
                now = now_secs,
                "dropping LAN beacon outside replay window"
            );
            return None;
        }
        let provided = hex_decode_32(&env.mac)?;
        let signing = canonical_beacon_signing_bytes(env.ts, &env.announcement);
        let expected = hmac_sha256(sec.as_bytes(), &signing);
        if !ct_eq(&provided, &expected) {
            tracing::warn!(
                peer = %env.announcement.peer,
                "dropping LAN beacon with invalid HMAC signature"
            );
            return None;
        }
        Some(env.announcement)
    } else {
        serde_json::from_slice::<LanPeerAnnouncement>(bytes).ok()
    }
}

/// Live entry stored in [`PeerRegistry`].
#[derive(Debug, Clone)]
pub struct RegisteredPeer {
    pub peer: String,
    pub base_url: String,
    pub models: Vec<String>,
    pub updated_at: u64,
    pub last_seen: Instant,
    pub pinned: bool,
}

/// Thread-safe registry of discovered/configured LAN peers and shared HTTP client.
pub struct PeerRegistry {
    local_peer: String,
    peers: RwLock<HashMap<String, RegisteredPeer>>,
    client: reqwest::Client,
    cluster_secret: Option<String>,
    allowed_cidrs: Vec<IpCidr>,
}

impl Default for PeerRegistry {
    fn default() -> Self {
        Self::new(default_peer_name())
    }
}

pub(crate) fn default_peer_name() -> String {
    std::env::var("PMETAL_PEER_NAME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("HOSTNAME")
                .ok()
                .map(|s| s.trim_end_matches(".local").to_owned())
        })
        .unwrap_or_else(|| "local".to_owned())
}

fn build_peer_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        // Never follow redirects from a peer: prevents redirect-to-metadata SSRF.
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

/// Build a `502 Bad Gateway` response carrying [`ErrorInfo`] so
/// `crate::server::shape_errors` formats it for OpenAI, Anthropic, or Ollama.
fn bad_gateway_response(message: impl Into<String>) -> Response<Body> {
    let mut info = ErrorInfo::from_status(StatusCode::BAD_GATEWAY);
    info.message = message.into();
    info.code = Some("bad_gateway".into());
    let mut response = (info.status, Json(info.openai_body())).into_response();
    response.extensions_mut().insert(info);
    response
}

impl PeerRegistry {
    pub fn new(local_peer: impl Into<String>) -> Self {
        Self::with_config(local_peer, None, Vec::new())
    }

    pub fn with_config(
        local_peer: impl Into<String>,
        cluster_secret: Option<String>,
        allowed_cidrs: Vec<IpCidr>,
    ) -> Self {
        Self {
            local_peer: local_peer.into(),
            peers: RwLock::new(HashMap::new()),
            client: build_peer_http_client(),
            cluster_secret: cluster_secret.filter(|s| !s.trim().is_empty()),
            allowed_cidrs,
        }
    }

    pub fn local_peer(&self) -> &str {
        &self.local_peer
    }

    pub fn cluster_secret(&self) -> Option<&str> {
        self.cluster_secret.as_deref()
    }

    pub fn allowed_cidrs(&self) -> &[IpCidr] {
        &self.allowed_cidrs
    }

    /// Insert or refresh a peer announcement.
    ///
    /// Rejects invalid or disallowed literal-IP URLs and **never** lets an
    /// unpinned (`pinned == false`) announcement overwrite an existing
    /// `pinned: true` peer.
    pub fn upsert(&self, info: LanPeerAnnouncement, pinned: bool) {
        if info.peer.is_empty() || info.peer == self.local_peer {
            return;
        }
        let Ok(parsed) = validate_peer_base_url_syntax(&info.base_url, &self.allowed_cidrs) else {
            tracing::warn!(
                peer = %info.peer,
                base_url = %info.base_url,
                "ignoring LAN peer with disallowed base_url"
            );
            return;
        };
        if let Ok(mut guard) = self.peers.write() {
            if !pinned
                && guard
                    .get(&info.peer)
                    .is_some_and(|existing| existing.pinned)
            {
                tracing::debug!(
                    peer = %info.peer,
                    "ignoring unpinned LAN announcement for pinned peer"
                );
                return;
            }
            let now = Instant::now();
            if guard.len() >= LAZY_PRUNE_THRESHOLD {
                guard.retain(|_, p| p.pinned || now.duration_since(p.last_seen) <= PEER_TTL);
            }
            guard.insert(
                info.peer.clone(),
                RegisteredPeer {
                    peer: info.peer,
                    base_url: parsed.normalized,
                    models: info.models,
                    updated_at: info.updated_at,
                    last_seen: now,
                    pinned,
                },
            );
        }
    }

    /// Remove expired unpinned peers (called periodically from the beacon loop).
    pub fn prune_expired(&self) {
        let now = Instant::now();
        if let Ok(mut guard) = self.peers.write() {
            guard.retain(|_, p| p.pinned || now.duration_since(p.last_seen) <= PEER_TTL);
        }
    }

    /// Fast read-locked check whether at least one non-expired peer exists.
    pub fn has_active_peers(&self) -> bool {
        let now = Instant::now();
        let Ok(guard) = self.peers.read() else {
            return false;
        };
        guard
            .values()
            .any(|p| p.pinned || now.duration_since(p.last_seen) <= PEER_TTL)
    }

    /// Snapshot active (non-expired) peers under a read lock (never takes a
    /// write lock on the request path).
    pub fn active_peers(&self) -> Vec<RegisteredPeer> {
        let now = Instant::now();
        let Ok(guard) = self.peers.read() else {
            return Vec::new();
        };
        let mut out: Vec<_> = guard
            .values()
            .filter(|p| p.pinned || now.duration_since(p.last_seen) <= PEER_TTL)
            .cloned()
            .collect();
        out.sort_by(|a, b| a.peer.cmp(&b.peer));
        out
    }

    /// Look up `(base_url, stripped_model_id)` for `<model>@<peer>`.
    pub fn resolve_peer_model(&self, requested: &str) -> Option<(String, String)> {
        let (model, peer) = split_model_peer(requested)?;
        let now = Instant::now();
        let guard = self.peers.read().ok()?;
        let entry = guard.get(peer)?;
        if !entry.pinned && now.duration_since(entry.last_seen) > PEER_TTL {
            return None;
        }
        Some((entry.base_url.clone(), model.to_owned()))
    }

    /// Remote models formatted as `<model>@<peer>` for `GET /v1/models`.
    pub fn advertised_models(&self) -> Vec<ModelInfo> {
        self.active_peers()
            .into_iter()
            .flat_map(|peer| {
                peer.models.into_iter().map(move |model| ModelInfo {
                    id: format!("{model}@{}", peer.peer),
                    object: "model".to_string(),
                    created: peer.updated_at as i64,
                    owned_by: format!("pmetal-lan:{}", peer.peer),
                })
            })
            .collect()
    }

    /// Forward an HTTP JSON POST (`path`, e.g. `/v1/chat/completions`) to `peer_url`,
    /// preserving response status, `Content-Type`, `Retry-After`, and streaming
    /// body bytes transparently.
    ///
    /// Never forwards caller `Authorization`, `x-api-key`, or `Cookie` headers;
    /// sends [`CLUSTER_SECRET_HEADER`] only when a cluster secret is configured.
    pub async fn proxy_post(
        &self,
        peer_url: &str,
        path: &str,
        body: Value,
        inbound_headers: Option<&HeaderMap>,
    ) -> Result<Response<Body>, ServeError> {
        if !path.starts_with('/') || path.starts_with("//") {
            return Err(ServeError::BadRequest("invalid proxy path".into()));
        }
        let validated_base = validate_peer_base_url(peer_url, &self.allowed_cidrs)
            .await
            .map_err(|reason| {
                tracing::warn!(peer_url = %peer_url, reason = %reason, "blocked proxy to disallowed peer URL");
                ServeError::BadRequest("peer URL is not permitted by LAN policy".into())
            })?;
        let url = format!("{validated_base}{path}");
        let mut req = self.client.post(&url).json(&body);
        if let Some(ref secret) = self.cluster_secret {
            req = req.header(CLUSTER_SECRET_HEADER, secret.as_str());
        }
        // Forward only benign correlation metadata; never caller credentials.
        if let Some(headers) = inbound_headers
            && let Some(req_id) = headers.get("x-request-id")
        {
            req = req.header("x-request-id", req_id);
        }

        let upstream = match req.send().await {
            Ok(resp) => resp,
            Err(e) => {
                tracing::warn!(url = %url, error = %e, "LAN peer proxy request failed");
                return Ok(bad_gateway_response("upstream LAN peer request failed"));
            }
        };

        let status =
            StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let content_type = upstream
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json")
            .to_owned();
        let retry_after = upstream.headers().get(header::RETRY_AFTER).cloned();
        let x_request_id = upstream.headers().get("x-request-id").cloned();
        let cache_control = upstream.headers().get(header::CACHE_CONTROL).cloned();

        let stream = upstream
            .bytes_stream()
            .map_err(|e| std::io::Error::other(format!("upstream stream error: {e}")));

        let mut builder = Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, content_type);
        if let Some(val) = retry_after {
            builder = builder.header(header::RETRY_AFTER, val);
        }
        if let Some(val) = x_request_id {
            builder = builder.header("x-request-id", val);
        }
        if let Some(val) = cache_control {
            builder = builder.header(header::CACHE_CONTROL, val);
        }
        builder
            .body(Body::from_stream(stream))
            .map_err(|e| ServeError::Internal(e.to_string()))
    }
}

/// Refresh pinned/discovered peers by polling their `/v1/models` endpoint once.
pub async fn poll_peer_models(registry: &PeerRegistry, peer_name: &str, base_url: &str) {
    let Ok(validated_base) = validate_peer_base_url(base_url, registry.allowed_cidrs()).await
    else {
        tracing::warn!(
            peer = %peer_name,
            base_url = %base_url,
            "skipping model poll for disallowed peer base_url"
        );
        return;
    };
    let url = format!("{validated_base}/v1/models");
    let mut req = registry.client.get(&url);
    if let Some(secret) = registry.cluster_secret() {
        req = req.header(CLUSTER_SECRET_HEADER, secret);
    }
    let Ok(resp) = req.send().await else {
        return;
    };
    if !resp.status().is_success() {
        return;
    }
    let Ok(json_body) = resp.json::<Value>().await else {
        return;
    };
    let models = json_body["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["id"].as_str())
        .filter(|id| !id.contains('@'))
        .map(str::to_owned)
        .collect();
    let updated_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    registry.upsert(
        LanPeerAnnouncement {
            peer: peer_name.to_owned(),
            base_url: validated_base,
            models,
            updated_at,
        },
        true,
    );
}

/// Spawn best-effort UDP LAN peer announcement + discovery task (fails softly in
/// sandboxed/firewalled environments without disrupting serving).
///
/// Prefer [`spawn_lan_beacon_with_shutdown`] so graceful server shutdown stops
/// the beacon cleanly.
pub fn spawn_lan_beacon(state: Arc<AppState>, advert_url: String) {
    drop(spawn_lan_beacon_inner(state, advert_url, None));
}

/// Spawn best-effort UDP LAN peer announcement + discovery task wired to a
/// shutdown watch receiver.
pub fn spawn_lan_beacon_with_shutdown(
    state: Arc<AppState>,
    advert_url: String,
    shutdown: tokio::sync::watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    spawn_lan_beacon_inner(state, advert_url, Some(shutdown))
}

fn spawn_lan_beacon_inner(
    state: Arc<AppState>,
    advert_url: String,
    mut shutdown: Option<tokio::sync::watch::Receiver<bool>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        if state.peers.cluster_secret().is_none() {
            tracing::warn!(
                "LAN discovery beacon running without PMETAL_CLUSTER_SECRET; \
                 set PMETAL_CLUSTER_SECRET to authenticate multicast peer announcements"
            );
        }
        let bind_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, LAN_BEACON_PORT));
        let Ok(sock) = tokio::net::UdpSocket::bind(bind_addr).await else {
            tracing::debug!(
                "LAN beacon bind on {bind_addr} unavailable; using explicit peers only"
            );
            return;
        };
        let _ = sock.join_multicast_v4(LAN_MULTICAST_ADDR, Ipv4Addr::UNSPECIFIED);
        let dest = SocketAddr::V4(SocketAddrV4::new(LAN_MULTICAST_ADDR, LAN_BEACON_PORT));
        let mut buf = [0u8; 4096];
        let mut tick = tokio::time::interval(Duration::from_secs(5));

        if shutdown.as_ref().is_some_and(|rx| *rx.borrow()) {
            return;
        }

        loop {
            let shutdown_wait = async {
                match shutdown.as_mut() {
                    Some(rx) => rx.changed().await.is_err() || *rx.borrow(),
                    None => std::future::pending::<bool>().await,
                }
            };
            tokio::select! {
                biased;
                should_stop = shutdown_wait => {
                    if should_stop {
                        tracing::debug!("LAN beacon exiting on shutdown signal");
                        break;
                    }
                }
                _ = tick.tick() => {
                    state.peers.prune_expired();
                    let models = state.local_model_ids().await;
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_secs());
                    let msg = LanPeerAnnouncement {
                        peer: state.peers.local_peer().to_owned(),
                        base_url: advert_url.clone(),
                        models,
                        updated_at: now,
                    };
                    if let Some(bytes) = encode_lan_beacon(&msg, state.peers.cluster_secret(), now) {
                        let _ = sock.send_to(&bytes, dest).await;
                    }
                }
                recv = sock.recv_from(&mut buf) => {
                    if let Ok((n, _)) = recv {
                        let now = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0, |d| d.as_secs());
                        if let Some(mut ann) = decode_lan_beacon(
                            &buf[..n],
                            state.peers.cluster_secret(),
                            now,
                        ) && let Ok(validated_url) = validate_peer_base_url(
                            &ann.base_url,
                            state.peers.allowed_cidrs(),
                        )
                        .await
                        {
                            ann.base_url = validated_url;
                            state.peers.upsert(ann, false);
                        }
                    }
                }
            }
        }
    })
}

/// `GET /v1/cluster/peers`
pub async fn list_peers(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let peers: Vec<Value> = state
        .peers
        .active_peers()
        .into_iter()
        .map(|p| {
            json!({
                "peer": p.peer,
                "base_url": p.base_url,
                "models": p.models,
                "updated_at": p.updated_at,
                "pinned": p.pinned,
            })
        })
        .collect();
    Json(json!({
        "local_peer": state.peers.local_peer(),
        "peers": peers,
    }))
}

#[derive(Debug, Deserialize)]
pub struct RegisterPeerRequest {
    pub peer: String,
    pub base_url: String,
    #[serde(default)]
    pub models: Vec<String>,
}

/// `POST /v1/cluster/peers`
pub async fn register_peer(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<RegisterPeerRequest>,
) -> Result<impl IntoResponse, ServeError> {
    state.security.check_admin(&headers)?;
    let peer = req.peer.trim().to_owned();
    if peer.is_empty() || req.base_url.trim().is_empty() {
        return Err(ServeError::BadRequest(
            "`peer` and `base_url` must be non-empty".into(),
        ));
    }
    let validated_url = validate_peer_base_url(&req.base_url, state.peers.allowed_cidrs())
        .await
        .map_err(|reason| ServeError::invalid("base_url", reason))?;
    let updated_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    state.peers.upsert(
        LanPeerAnnouncement {
            peer: peer.clone(),
            base_url: validated_url.clone(),
            models: req.models.clone(),
            updated_at,
        },
        true,
    );
    if req.models.is_empty() {
        poll_peer_models(&state.peers, &peer, &validated_url).await;
    }
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "registered": true,
            "peer": peer,
            "base_url": validated_url,
        })),
    ))
}

/// If `requested` has `@peer`, rewrite `body["model"]` to the remote model id
/// and proxy `body` to the matching peer; otherwise return `Ok(None)`.
pub(crate) async fn maybe_proxy_peer(
    state: &AppState,
    requested: &str,
    path: &str,
    mut body: Value,
    headers: Option<&HeaderMap>,
) -> Result<Option<Response<Body>>, ServeError> {
    let Some(_) = split_model_peer(requested) else {
        return Ok(None);
    };
    let (peer_url, remote_model) = state
        .peers
        .resolve_peer_model(requested)
        .ok_or_else(|| ServeError::ModelNotFound(requested.to_owned()))?;
    body["model"] = json!(remote_model);
    state
        .peers
        .proxy_post(&peer_url, path, body, headers)
        .await
        .map(Some)
}

/// Explicit allowlist of inference JSON `POST` routes eligible for transparent
/// `<model>@<peer>` federation proxying. Privileged/administrative routes
/// (`/api/pull`, `/ollama/api/pull`, `/v1/cluster/peers`, `/v1/adapters`, etc.)
/// are never proxied so local `check_admin` cannot be bypassed.
fn is_proxyable_inference_path(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/embeddings"
            | "/v1/messages"
            | "/v1/responses"
            | "/api/chat"
            | "/api/generate"
            | "/api/embed"
            | "/api/embeddings"
            | "/ollama/api/chat"
            | "/ollama/api/generate"
            | "/ollama/api/embed"
            | "/ollama/api/embeddings"
    )
}

/// Zero-allocation byte scan: return `true` only if `bytes` appears to contain
/// a JSON `"model": "<name>@<peer>"` field, avoiding full JSON re-parsing when
/// `@` only occurs inside prompt text, emails, or code snippets.
pub(crate) fn body_targets_peer_model(bytes: &[u8]) -> bool {
    const NEEDLE: &[u8] = b"\"model\"";
    let mut i = 0;
    while i + NEEDLE.len() < bytes.len() {
        let Some(rel) = bytes[i..].windows(NEEDLE.len()).position(|w| w == NEEDLE) else {
            return false;
        };
        let mut pos = i + rel + NEEDLE.len();
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() || bytes[pos] != b':' {
            i = pos;
            continue;
        }
        pos += 1;
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() || bytes[pos] != b'"' {
            i = pos;
            continue;
        }
        pos += 1;
        let val_start = pos;
        while pos < bytes.len() && bytes[pos] != b'"' {
            if bytes[pos] == b'\\' {
                pos += 2;
                continue;
            }
            if bytes[pos] == b'@' && pos > val_start {
                return true;
            }
            pos += 1;
        }
        i = pos.saturating_add(1);
    }
    false
}

/// Middleware that transparently forwards allowlisted inference JSON `POST`
/// requests targeting `<model>@<peer>` to the matching LAN peer before local
/// route handling.
pub(crate) async fn proxy_middleware(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if req.method() != axum::http::Method::POST
        || !is_proxyable_inference_path(req.uri().path())
        || !state.peers.has_active_peers()
    {
        return next.run(req).await;
    }
    let is_json = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("application/json"));
    if !is_json {
        return next.run(req).await;
    }

    let (parts, body) = req.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, state.max_body_bytes).await else {
        // Carry ErrorInfo so outer `shape_errors` formats OpenAI/Anthropic/Ollama consistently.
        return ServeError::PayloadTooLarge.into_response();
    };
    if body_targets_peer_model(&bytes)
        && let Ok(parsed) = serde_json::from_slice::<Value>(&bytes)
        && let Some(model) = parsed
            .get("model")
            .and_then(|v| v.as_str())
            .map(str::to_owned)
        && split_model_peer(&model).is_some()
    {
        let path = parts
            .uri
            .path_and_query()
            .map(|pq| pq.as_str())
            .unwrap_or_else(|| parts.uri.path());
        match maybe_proxy_peer(&state, &model, path, parsed, Some(&parts.headers)).await {
            Ok(Some(resp)) => return resp,
            Ok(None) => {}
            Err(err) => return err.into_response(),
        }
    }
    let restored = axum::extract::Request::from_parts(parts, Body::from(bytes));
    next.run(restored).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_targets_peer_model_skips_at_in_prompt_content() {
        assert!(!body_targets_peer_model(
            br#"{"model":"qwen3","messages":[{"role":"user","content":"email me at a@b.com"}]}"#
        ));
        assert!(body_targets_peer_model(
            br#"{"model": "qwen3-32b@studio", "messages": []}"#
        ));
        assert!(!body_targets_peer_model(br#"{"model":"@studio"}"#));
    }

    #[test]
    fn split_and_advertise_model_at_peer() {
        assert_eq!(
            split_model_peer("qwen3-32b@studio"),
            Some(("qwen3-32b", "studio"))
        );
        assert_eq!(split_model_peer("qwen3-32b"), None);
        assert_eq!(split_model_peer("@studio"), None);

        let reg = PeerRegistry::new("macbook");
        reg.upsert(
            LanPeerAnnouncement {
                peer: "studio".into(),
                base_url: "http://192.168.1.42:8080/".into(),
                models: vec!["Qwen/Qwen3-32B".into()],
                updated_at: 100,
            },
            true,
        );
        assert_eq!(
            reg.resolve_peer_model("Qwen/Qwen3-32B@studio"),
            Some(("http://192.168.1.42:8080".into(), "Qwen/Qwen3-32B".into()))
        );
        let listed = reg.advertised_models();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "Qwen/Qwen3-32B@studio");
    }

    #[test]
    fn peer_url_validation_rejects_ssrf_and_allows_private_lan_and_configured_cidrs() {
        let extra = parse_peer_cidrs(&["100.64.0.0/10".into()]);

        // Allowed: loopback, RFC1918, ULA IPv6, and explicit CIDR.
        for ok in [
            "http://127.0.0.1:8080",
            "https://[::1]:8443",
            "http://10.0.0.5:8080",
            "http://172.16.10.2:8080",
            "http://192.168.1.42:8080/",
            "http://[fd12:3456:789a::1]:8080",
            "http://100.64.1.2:8080",
        ] {
            assert!(
                validate_peer_base_url_syntax(ok, &extra).is_ok(),
                "expected {ok} to be allowed"
            );
        }

        // Rejected: non-http schemes, link-local metadata, multicast, unspecified,
        // public internet, IPv4-mapped metadata, userinfo, query/fragment.
        for bad in [
            "file:///etc/passwd",
            "ftp://192.168.1.42:8080",
            "http://169.254.169.254",
            "http://169.254.169.254:80",
            "http://[fe80::1]:8080",
            "http://[::ffff:169.254.169.254]:80",
            "http://0.0.0.0:8080",
            "http://[::]:8080",
            "http://224.0.0.251:5354",
            "http://[ff02::1]:8080",
            "http://8.8.8.8:8080",
            "http://1.1.1.1:443",
            "http://user:pass@192.168.1.42:8080",
            "http://192.168.1.42:8080?x=1",
            "http://192.168.1.42:8080/extra",
            "http://metadata.google.internal",
        ] {
            assert!(
                validate_peer_base_url_syntax(bad, &extra).is_err(),
                "expected {bad} to be rejected"
            );
        }

        // Link-local metadata must stay rejected even if someone adds a broad CIDR.
        let overly_broad = parse_peer_cidrs(&["169.254.0.0/16".into()]);
        assert!(validate_peer_base_url_syntax("http://169.254.169.254", &overly_broad).is_err());
    }

    #[test]
    fn unpinned_beacon_never_overwrites_pinned_peer() {
        let reg = PeerRegistry::new("macbook");
        reg.upsert(
            LanPeerAnnouncement {
                peer: "studio".into(),
                base_url: "http://192.168.1.10:8080".into(),
                models: vec!["qwen3".into()],
                updated_at: 100,
            },
            true,
        );
        // Attempted hijack via unpinned UDP beacon.
        reg.upsert(
            LanPeerAnnouncement {
                peer: "studio".into(),
                base_url: "http://192.168.1.99:9999".into(),
                models: vec!["evil".into()],
                updated_at: 200,
            },
            false,
        );
        let (url, _) = reg.resolve_peer_model("qwen3@studio").unwrap();
        assert_eq!(url, "http://192.168.1.10:8080");
    }

    #[test]
    fn signed_lan_beacon_verifies_hmac_and_rejects_unsigned_forged_and_replayed() {
        let ann = LanPeerAnnouncement {
            peer: "studio".into(),
            base_url: "http://192.168.1.10:8080".into(),
            models: vec!["qwen3".into()],
            updated_at: 1_700_000_000,
        };
        let secret = "cluster-shared-secret-value";
        let now = 1_700_000_000u64;

        let signed = encode_lan_beacon(&ann, Some(secret), now).unwrap();
        let decoded = decode_lan_beacon(&signed, Some(secret), now + 5).expect("valid beacon");
        assert_eq!(decoded.peer, "studio");
        assert_eq!(decoded.base_url, ann.base_url);

        // Wrong secret dropped.
        assert!(decode_lan_beacon(&signed, Some("wrong-secret"), now).is_none());

        // Unsigned legacy beacon dropped when secret is configured.
        let unsigned = encode_lan_beacon(&ann, None, now).unwrap();
        assert!(decode_lan_beacon(&unsigned, Some(secret), now).is_none());

        // Replayed / stale beacon outside replay window dropped.
        assert!(
            decode_lan_beacon(&signed, Some(secret), now + BEACON_REPLAY_WINDOW_SECS + 1).is_none()
        );
    }

    #[tokio::test]
    async fn proxy_strips_caller_auth_sends_cluster_secret_preserves_retry_after_and_returns_502() {
        use axum::{Router, routing::post};

        let upstream = Router::new()
            .route(
                "/v1/chat/completions",
                post(
                    |headers: HeaderMap, Json(payload): Json<Value>| async move {
                        Json(json!({
                            "echoed_model": payload["model"],
                            "saw_auth": headers.contains_key(header::AUTHORIZATION),
                            "saw_api_key": headers.contains_key("x-api-key"),
                            "cluster_secret": headers
                                .get(CLUSTER_SECRET_HEADER)
                                .and_then(|v| v.to_str().ok()),
                            "ok": true,
                        }))
                    },
                ),
            )
            .route(
                "/v1/busy",
                post(|| async {
                    (
                        StatusCode::TOO_MANY_REQUESTS,
                        [(header::RETRY_AFTER, "7")],
                        Json(json!({"error": {"message": "busy"}})),
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, upstream).await;
        });

        let reg = PeerRegistry::with_config("client", Some("internal-cluster-key".into()), vec![]);
        reg.upsert(
            LanPeerAnnouncement {
                peer: "studio".into(),
                base_url: format!("http://{addr}"),
                models: vec!["qwen3".into()],
                updated_at: 1,
            },
            true,
        );
        let (peer_url, model) = reg.resolve_peer_model("qwen3@studio").unwrap();

        let mut caller_headers = HeaderMap::new();
        caller_headers.insert(
            header::AUTHORIZATION,
            axum::http::HeaderValue::from_static("Bearer caller-secret-do-not-leak"),
        );
        caller_headers.insert(
            "x-api-key",
            axum::http::HeaderValue::from_static("sk-caller-do-not-leak"),
        );

        let resp = reg
            .proxy_post(
                &peer_url,
                "/v1/chat/completions",
                json!({"model": model, "messages": []}),
                Some(&caller_headers),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let parsed: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed["echoed_model"], "qwen3");
        assert_eq!(parsed["saw_auth"], false);
        assert_eq!(parsed["saw_api_key"], false);
        assert_eq!(parsed["cluster_secret"], "internal-cluster-key");

        // Retry-After preserved from upstream.
        let busy_resp = reg
            .proxy_post(&peer_url, "/v1/busy", json!({}), None)
            .await
            .unwrap();
        assert_eq!(busy_resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(busy_resp.headers().get(header::RETRY_AFTER).unwrap(), "7");

        // Unreachable peer returns 502 Bad Gateway (not 500 Internal Server Error).
        let dead_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_addr = dead_listener.local_addr().unwrap();
        drop(dead_listener);
        let err_resp = reg
            .proxy_post(
                &format!("http://{dead_addr}"),
                "/v1/chat/completions",
                json!({}),
                None,
            )
            .await
            .unwrap();
        assert_eq!(err_resp.status(), StatusCode::BAD_GATEWAY);
    }

    #[tokio::test]
    async fn register_peer_route_rejects_ssrf_and_proxy_middleware_preserves_shape_errors() {
        use crate::models::ServedModels;
        use crate::server::{ServeConfig, build_router_for_with_state};
        use tower::ServiceExt as _;

        let cfg = ServeConfig::builder()
            .host("127.0.0.1")
            .port(8080)
            .max_body_bytes(256)
            .build();
        let (router, state) = build_router_for_with_state(ServedModels::default(), &cfg);

        // SSRF metadata IP rejected with 400 Bad Request on POST /v1/cluster/peers.
        let ssrf_req = axum::http::Request::post("/v1/cluster/peers")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "peer": "meta",
                    "base_url": "http://169.254.169.254",
                    "models": ["x"]
                })
                .to_string(),
            ))
            .unwrap();
        let ssrf_resp = router.clone().oneshot(ssrf_req).await.unwrap();
        assert_eq!(ssrf_resp.status(), StatusCode::BAD_REQUEST);

        // Register a valid loopback peer so proxy_middleware activates on JSON POSTs.
        state.peers.upsert(
            LanPeerAnnouncement {
                peer: "studio".into(),
                base_url: "http://127.0.0.1:19999".into(),
                models: vec!["qwen3".into()],
                updated_at: 1,
            },
            true,
        );
        assert!(state.peers.has_active_peers());

        // Oversized body on Anthropic route is shaped as an Anthropic error object (not raw JSON).
        let big = json!({
            "model": "qwen3@studio",
            "messages": [{"role": "user", "content": "x".repeat(512)}]
        });
        let over_req = axum::http::Request::post("/v1/messages")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(big.to_string()))
            .unwrap();
        let over_resp = router.oneshot(over_req).await.unwrap();
        assert_eq!(over_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = axum::body::to_bytes(over_resp.into_body(), 1024 * 64)
            .await
            .unwrap();
        let parsed: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed["type"], "error");
        assert_eq!(parsed["error"]["type"], "request_too_large");

        // Beacon task stops promptly when shutdown signal fires.
        let (tx, rx) = tokio::sync::watch::channel(false);
        let handle =
            spawn_lan_beacon_with_shutdown(Arc::clone(&state), "http://127.0.0.1:8080".into(), rx);
        let _ = tx.send(true);
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("beacon must exit on shutdown")
            .unwrap();
    }

    #[tokio::test]
    async fn proxy_middleware_never_proxies_admin_pull_route() {
        use crate::models::ServedModels;
        use crate::server::{ServeConfig, build_router_for_with_state};
        use axum::{Router, routing::post};
        use std::sync::atomic::{AtomicBool, Ordering};
        use tower::ServiceExt as _;

        let peer_hit = Arc::new(AtomicBool::new(false));
        let peer_hit_clone = Arc::clone(&peer_hit);
        let peer_app = Router::new()
            .route(
                "/api/pull",
                post(move || {
                    let hit = Arc::clone(&peer_hit_clone);
                    async move {
                        hit.store(true, Ordering::SeqCst);
                        StatusCode::OK
                    }
                }),
            )
            .route(
                "/ollama/api/pull",
                post({
                    let hit = Arc::clone(&peer_hit);
                    move || {
                        let hit = Arc::clone(&hit);
                        async move {
                            hit.store(true, Ordering::SeqCst);
                            StatusCode::OK
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, peer_app).await;
        });

        // Unauthenticated remote listener: local `check_admin` must reject `/api/pull`.
        let cfg = ServeConfig::builder().host("0.0.0.0").port(8080).build();
        let (router, state) = build_router_for_with_state(ServedModels::default(), &cfg);
        state.peers.upsert(
            LanPeerAnnouncement {
                peer: "studio".into(),
                base_url: format!("http://{addr}"),
                models: vec!["qwen3".into()],
                updated_at: 1,
            },
            true,
        );

        for path in ["/api/pull", "/ollama/api/pull"] {
            let req = axum::http::Request::post(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"model":"org/repo@studio","stream":false}"#))
                .unwrap();
            let resp = router.clone().oneshot(req).await.unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::UNAUTHORIZED,
                "{path} must hit local check_admin instead of proxying"
            );
        }
        assert!(
            !peer_hit.load(Ordering::SeqCst),
            "admin pull route must never be proxied to peer"
        );
    }
}
