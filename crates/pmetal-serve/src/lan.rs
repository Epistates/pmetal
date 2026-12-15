//! Transparent LAN peer discovery & `model@peer` federation.
//!
//! When peers advertise over the LAN multicast beacon (or are registered statically
//! via `--peer` or `POST /v1/cluster/peers`), `GET /v1/models` lists remote
//! models as `<model>@<peer>`, and requests targeting `<model>@<peer>` proxy
//! seamlessly (JSON or SSE/NDJSON stream) to that Mac's HTTP endpoint.

use crate::error::ServeError;
use crate::routes::AppState;
use crate::types::ModelInfo;
use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures::TryStreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

const LAN_MULTICAST_ADDR: Ipv4Addr = Ipv4Addr::new(224, 0, 0, 251);
const LAN_BEACON_PORT: u16 = 5354;
const PEER_TTL: Duration = Duration::from_secs(30);

/// Split `"qwen3@mac-studio"` into `Some(("qwen3", "mac-studio"))`.
pub fn split_model_peer(requested: &str) -> Option<(&str, &str)> {
    let (model, peer) = requested.rsplit_once('@')?;
    if model.is_empty() || peer.is_empty() {
        return None;
    }
    Some((model, peer))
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
}

impl Default for PeerRegistry {
    fn default() -> Self {
        Self::new(default_peer_name())
    }
}

fn default_peer_name() -> String {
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

impl PeerRegistry {
    pub fn new(local_peer: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            local_peer: local_peer.into(),
            peers: RwLock::new(HashMap::new()),
            client,
        }
    }

    pub fn local_peer(&self) -> &str {
        &self.local_peer
    }

    /// Insert or refresh a peer announcement.
    pub fn upsert(&self, info: LanPeerAnnouncement, pinned: bool) {
        if info.peer.is_empty() || info.peer == self.local_peer {
            return;
        }
        let base_url = info.base_url.trim_end_matches('/').to_owned();
        if base_url.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.peers.write() {
            guard.insert(
                info.peer.clone(),
                RegisteredPeer {
                    peer: info.peer,
                    base_url,
                    models: info.models,
                    updated_at: info.updated_at,
                    last_seen: Instant::now(),
                    pinned,
                },
            );
        }
    }

    /// Snapshot active (non-expired) peers.
    pub fn active_peers(&self) -> Vec<RegisteredPeer> {
        let now = Instant::now();
        let Ok(mut guard) = self.peers.write() else {
            return Vec::new();
        };
        guard.retain(|_, p| p.pinned || now.duration_since(p.last_seen) <= PEER_TTL);
        let mut out: Vec<_> = guard.values().cloned().collect();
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
    /// preserving response status, `Content-Type` (`application/json`, `text/event-stream`,
    /// or `application/x-ndjson`), and streaming body bytes transparently.
    pub async fn proxy_post(
        &self,
        peer_url: &str,
        path: &str,
        body: Value,
        inbound_headers: Option<&HeaderMap>,
    ) -> Result<Response<Body>, ServeError> {
        let url = format!("{}{}", peer_url.trim_end_matches('/'), path);
        let mut req = self.client.post(&url).json(&body);
        if let Some(headers) = inbound_headers {
            for name in [header::AUTHORIZATION.as_str(), "x-api-key"] {
                if let Some(val) = headers.get(name) {
                    req = req.header(name, val);
                }
            }
        }
        let upstream = req
            .send()
            .await
            .map_err(|e| ServeError::Internal(format!("LAN peer proxy `{url}` failed: {e}")))?;

        let status =
            StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let content_type = upstream
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json")
            .to_owned();
        let stream = upstream
            .bytes_stream()
            .map_err(|e| std::io::Error::other(format!("upstream stream error: {e}")));

        Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, content_type)
            .body(Body::from_stream(stream))
            .map_err(|e| ServeError::Internal(e.to_string()))
    }
}

/// Refresh pinned/discovered peers by polling their `/v1/models` endpoint once.
pub async fn poll_peer_models(registry: &PeerRegistry, peer_name: &str, base_url: &str) {
    let url = format!("{}/v1/models", base_url.trim_end_matches('/'));
    let Ok(resp) = registry.client.get(&url).send().await else {
        return;
    };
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
            base_url: base_url.to_owned(),
            models,
            updated_at,
        },
        true,
    );
}

/// Spawn best-effort UDP LAN peer announcement + discovery task (fails softly in
/// sandboxed/firewalled environments without disrupting serving).
pub fn spawn_lan_beacon(state: Arc<AppState>, advert_url: String) {
    tokio::spawn(async move {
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

        loop {
            tokio::select! {
                _ = tick.tick() => {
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
                    if let Ok(bytes) = serde_json::to_vec(&msg) {
                        let _ = sock.send_to(&bytes, dest).await;
                    }
                }
                recv = sock.recv_from(&mut buf) => {
                    if let Ok((n, _)) = recv
                        && let Ok(ann) = serde_json::from_slice::<LanPeerAnnouncement>(&buf[..n])
                    {
                        state.peers.upsert(ann, false);
                    }
                }
            }
        }
    });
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
    Json(req): Json<RegisterPeerRequest>,
) -> Result<impl IntoResponse, ServeError> {
    if req.peer.trim().is_empty() || req.base_url.trim().is_empty() {
        return Err(ServeError::BadRequest(
            "`peer` and `base_url` must be non-empty".into(),
        ));
    }
    let updated_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    state.peers.upsert(
        LanPeerAnnouncement {
            peer: req.peer.clone(),
            base_url: req.base_url.clone(),
            models: req.models.clone(),
            updated_at,
        },
        true,
    );
    if req.models.is_empty() {
        poll_peer_models(&state.peers, &req.peer, &req.base_url).await;
    }
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "registered": true,
            "peer": req.peer,
            "base_url": req.base_url,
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

/// Middleware that transparently forwards JSON `POST` requests targeting
/// `<model>@<peer>` to the matching LAN peer before local route handling.
pub(crate) async fn proxy_middleware(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if req.method() != axum::http::Method::POST || state.peers.active_peers().is_empty() {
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
    let Ok(bytes) = axum::body::to_bytes(body, 16 * 1024 * 1024).await else {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(json!({"error": {"message": "request body exceeds proxy buffer limit"}})),
        )
            .into_response();
    };
    if bytes.contains(&b'@')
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

    #[tokio::test]
    async fn proxy_forwards_request_and_strips_peer_suffix() {
        use axum::{Router, routing::post};

        let upstream = Router::new().route(
            "/v1/chat/completions",
            post(|Json(payload): Json<Value>| async move {
                Json(json!({
                    "echoed_model": payload["model"],
                    "ok": true,
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, upstream).await;
        });

        let reg = PeerRegistry::new("client");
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
        let resp = reg
            .proxy_post(
                &peer_url,
                "/v1/chat/completions",
                json!({"model": model, "messages": []}),
                None,
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let parsed: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed["echoed_model"], "qwen3");
        assert_eq!(parsed["ok"], true);
    }
}
