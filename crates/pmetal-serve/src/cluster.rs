//! Cluster introspection endpoints and disaggregated prefill/decode runtime.
//!
//! Exposes PMetal's distributed primitives over the serving HTTP plane:
//! - `GET  /v1/cluster/rdma`               — local Thunderbolt 5 RDMA / JACCL capability & wire ABI tag
//! - `POST /v1/cluster/previews`           — ranked placement plans (`LocalMetal`, `MlxJacclRdma`, `HybridJacclPp`, `MlxRing`, `DisaggregatedPd`, `SsdStreamed`)
//! - `GET  /v1/cluster/incompatible-peers` — bounded multi-NIC coalesced version/build mismatch diagnostics
//! - `GET  /v1/cluster/election`           — sticky leader session epoch & macOS sleep/wake hold status
//!
//! Also wires [`DisaggregatedPrefillServer`] directly into [`crate::server::run_server_loading`]
//! so a node configured with [`DisaggregatedServeRole::Prefill`] streams real
//! KV cache layers over TCP (`TCP_NODELAY`) to decode workers.

use crate::engine::InferenceEngine;
use crate::error::ServeError;
use crate::extract::ApiJson;
use crate::models::ModelSlot;
use crate::routes::AppState;
use axum::Json;
use axum::extract::State;
use axum::response::IntoResponse;
use pmetal_distributed::{
    CURRENT_WIRE_VERSION, DisaggregatedPrefillServer, IncompatiblePeerTracker, InterfaceKind,
    KvStreamDone, KvWireCodec, LocalRdmaCapabilities, ModelWorkloadSpec, NodeProfile,
    PeerCompatibility, PlacementNodeState, RdmaLink, SessionEpoch, SleepWakeHold,
    WireCompatibilityTag, preview_cluster_placements,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Upper bound on execution time for a single disaggregated prefill job so a
/// stalled model thread cannot pin a server connection slot indefinitely.
const DISAGG_PREFILL_JOB_TIMEOUT: Duration = Duration::from_secs(300);

/// Disaggregated serving role for a `pmetal-serve` node.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum DisaggregatedServeRole {
    /// Standard co-located prefill + decode on this node.
    #[default]
    Standalone,
    /// Dedicated prefill worker streaming computed KV caches to decode peers.
    Prefill {
        /// TCP listen address for incoming [`pmetal_distributed::PrefillJobRequest`]s.
        bind: SocketAddr,
        /// Wire codec applied to outgoing KV tensors (`raw` or `symmetric_int8`).
        kv_codec: KvWireCodec,
    },
    /// Dedicated decode worker fetching prefilled KV caches from a prefill peer.
    Decode {
        /// Address of the remote [`DisaggregatedPrefillServer`].
        prefill_addr: SocketAddr,
        /// Preferred wire codec requested from the prefill server.
        kv_codec: KvWireCodec,
    },
}

/// Shared cluster diagnostics & disaggregated-role state held on [`AppState`].
pub struct ClusterState {
    pub wire_tag: WireCompatibilityTag,
    pub incompatible_peers: IncompatiblePeerTracker,
    pub sleep_wake: Mutex<SleepWakeHold>,
    pub session_epoch: SessionEpoch,
    pub disaggregated_role: DisaggregatedServeRole,
}

impl ClusterState {
    /// Build default local cluster state with the current wire version and
    /// package build fingerprint.
    pub fn new(disaggregated_role: DisaggregatedServeRole) -> Self {
        let cluster_name =
            std::env::var("PMETAL_CLUSTER_NAME").unwrap_or_else(|_| "pmetal-default".to_owned());
        let build_fp = format!("pmetal-{}", env!("CARGO_PKG_VERSION"));
        let node_id = std::env::var("HOSTNAME")
            .or_else(|_| std::env::var("USER"))
            .unwrap_or_else(|_| "local-mac".to_owned());
        Self {
            wire_tag: WireCompatibilityTag::new(&cluster_name, CURRENT_WIRE_VERSION, &build_fp),
            incompatible_peers: IncompatiblePeerTracker::default(),
            sleep_wake: Mutex::new(SleepWakeHold::default()),
            session_epoch: SessionEpoch {
                leader_id: node_id,
                election_clock: 1,
            },
            disaggregated_role,
        }
    }
}

/// Estimate realistic Apple Silicon unified-memory bandwidth (GB/s) and FP16
/// dense TFLOPS from the Metal device's marketing name (e.g. `"Apple M4 Max"`).
fn estimate_apple_silicon_perf(chip_name: &str) -> (f64, f64) {
    let lower = chip_name.to_ascii_lowercase();
    let is_ultra = lower.contains("ultra");
    let is_max = lower.contains("max");
    let is_pro = lower.contains("pro");
    if lower.contains("m5") {
        if is_ultra {
            (1092.0, 96.0)
        } else if is_max {
            (614.0, 52.0)
        } else if is_pro {
            (307.0, 26.0)
        } else {
            (153.0, 12.0)
        }
    } else if lower.contains("m4") {
        if is_ultra {
            (1092.0, 72.0)
        } else if is_max {
            (546.0, 36.0)
        } else if is_pro {
            (273.0, 18.0)
        } else {
            (120.0, 8.8)
        }
    } else if lower.contains("m3") {
        if is_ultra {
            (800.0, 54.0)
        } else if is_max {
            (400.0, 28.4)
        } else if is_pro {
            (150.0, 12.8)
        } else {
            (100.0, 7.1)
        }
    } else if lower.contains("m2") {
        if is_ultra {
            (800.0, 54.4)
        } else if is_max {
            (400.0, 27.2)
        } else if is_pro {
            (200.0, 13.6)
        } else {
            (100.0, 7.1)
        }
    } else if lower.contains("m1") {
        if is_ultra {
            (800.0, 42.0)
        } else if is_max {
            (400.0, 20.8)
        } else if is_pro {
            (200.0, 10.4)
        } else {
            (68.25, 5.2)
        }
    } else {
        (200.0, 16.0)
    }
}

/// Probe the local Apple Silicon host as a [`PlacementNodeState`] for placement
/// previews when callers do not supply an explicit cluster topology.
pub fn local_placement_node_state() -> PlacementNodeState {
    let dev = pmetal_runtime::inline_array::device_info().ok();
    let total_ram = dev
        .as_ref()
        .map(|d| d.memory_size)
        .filter(|&b| b > 0)
        .or_else(pmetal_runtime::memory::get_system_memory)
        .unwrap_or(16 * (1u64 << 30));
    let active_bytes = pmetal_runtime::inline_array::get_active_memory() as u64;
    let available_ram = total_ram.saturating_sub(active_bytes);
    let gpu_working_set = dev
        .as_ref()
        .map(|d| d.max_recommended_working_set_size)
        .filter(|&b| b > 0)
        .unwrap_or((total_ram * 3) / 4);
    let chip_name = dev
        .as_ref()
        .map(|d| d.device_name.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Apple Silicon".to_owned());
    let (memory_bandwidth_gbps, prefill_tflops) = estimate_apple_silicon_perf(&chip_name);
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(8);
    let rdma = LocalRdmaCapabilities::probe();

    let node_id = std::env::var("HOSTNAME").unwrap_or_else(|_| "local-node".to_owned());
    let mut profile = NodeProfile::default();
    profile.total_ram = total_ram;
    profile.available_ram = available_ram;
    profile.cpu_cores = cpu_cores;
    profile.gpu_memory = gpu_working_set;
    profile.chip_name = chip_name;
    profile.unified_memory = true;
    PlacementNodeState {
        node_id,
        profile,
        gpu_working_set_bytes: Some(gpu_working_set),
        resident_bytes: active_bytes,
        pending_load_bytes: 0,
        cached_weight_fraction: 1.0,
        rdma_enabled: rdma.is_ready(),
        memory_bandwidth_gbps,
        prefill_tflops,
    }
}

/// `GET /v1/cluster/rdma`
///
/// Reports live macOS Thunderbolt 5 RDMA / JACCL capabilities alongside this
/// node's wire-schema & build-ABI compatibility fingerprint.
pub async fn rdma_status(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let caps = LocalRdmaCapabilities::probe();
    let tag_hex: String = state
        .cluster
        .wire_tag
        .as_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Json(json!({
        "rdma_ready": caps.is_ready(),
        "capabilities": caps,
        "wire_version": state.cluster.wire_tag.wire_version(),
        "build_fingerprint": state.cluster.wire_tag.build_fingerprint(),
        "compatibility_tag_hex": tag_hex,
    }))
}

/// Request payload for `POST /v1/cluster/previews`.
#[derive(Debug, Deserialize)]
pub struct PlacementPreviewRequest {
    #[serde(default = "default_model_id")]
    pub model_id: String,
    pub num_layers: usize,
    #[serde(default = "default_num_heads")]
    pub num_heads: usize,
    #[serde(default = "default_num_kv_heads")]
    pub num_kv_heads: usize,
    pub param_bytes: u64,
    #[serde(default)]
    pub non_layer_bytes: u64,
    #[serde(default)]
    pub kv_cache_bytes: u64,
    #[serde(default)]
    pub limiting_fabric: Option<String>,
    #[serde(default)]
    pub nodes: Vec<PlacementNodeState>,
    #[serde(default)]
    pub rdma_links: Vec<RdmaLink>,
}

fn default_model_id() -> String {
    "model".to_owned()
}
fn default_num_heads() -> usize {
    32
}
fn default_num_kv_heads() -> usize {
    8
}

fn parse_fabric(name: Option<&str>) -> InterfaceKind {
    match name.map(str::to_ascii_lowercase).as_deref() {
        Some("thunderbolt" | "tb" | "tb4" | "tb5" | "rdma") => InterfaceKind::Thunderbolt,
        Some("ethernet" | "eth" | "lan") => InterfaceKind::Ethernet,
        Some("wifi" | "wi-fi" | "wlan") => InterfaceKind::Wifi,
        Some("loopback" | "lo") => InterfaceKind::Loopback,
        _ => InterfaceKind::Thunderbolt,
    }
}

/// Hard cap on cluster nodes accepted by `POST /v1/cluster/previews` to bound
/// clique enumeration cost (Bron-Kerbosch) against DoS payloads.
const MAX_PREVIEW_NODES: usize = 32;
/// Hard cap on RDMA link descriptors accepted by `POST /v1/cluster/previews`.
const MAX_PREVIEW_RDMA_LINKS: usize = 1024;

/// `POST /v1/cluster/previews`
///
/// Computes ranked placement strategies across the provided nodes (or the live
/// local Apple Silicon host when `nodes` is empty), covering `LocalMetal`,
/// `MlxJacclRdma`, `HybridJacclPp`, `MlxRing`, `DisaggregatedPd`, and
/// `SsdStreamed`.
pub async fn placement_previews(
    ApiJson(req): ApiJson<PlacementPreviewRequest>,
) -> Result<impl IntoResponse, ServeError> {
    if req.num_layers == 0 {
        return Err(ServeError::invalid(
            "num_layers",
            "`num_layers` must be at least 1",
        ));
    }
    if req.param_bytes == 0 {
        return Err(ServeError::invalid(
            "param_bytes",
            "`param_bytes` must be greater than 0",
        ));
    }
    if req.nodes.len() > MAX_PREVIEW_NODES {
        return Err(ServeError::invalid(
            "nodes",
            format!("`nodes` exceeds maximum of {MAX_PREVIEW_NODES} cluster nodes"),
        ));
    }
    if req.rdma_links.len() > MAX_PREVIEW_RDMA_LINKS {
        return Err(ServeError::invalid(
            "rdma_links",
            format!("`rdma_links` exceeds maximum of {MAX_PREVIEW_RDMA_LINKS} link entries"),
        ));
    }
    let nodes = if req.nodes.is_empty() {
        vec![local_placement_node_state()]
    } else {
        req.nodes
    };
    let node_count = nodes.len();
    let workload = ModelWorkloadSpec {
        model_id: req.model_id,
        num_layers: req.num_layers,
        num_heads: req.num_heads.max(1),
        num_kv_heads: req.num_kv_heads.max(1),
        param_bytes: req.param_bytes,
        non_layer_bytes: req.non_layer_bytes,
        kv_cache_bytes: req.kv_cache_bytes,
    };
    let fabric = parse_fabric(req.limiting_fabric.as_deref());
    let rdma_links = req.rdma_links;
    let previews = tokio::task::spawn_blocking(move || {
        preview_cluster_placements(&nodes, fabric, &rdma_links, &workload)
    })
    .await
    .map_err(|e| ServeError::Internal(format!("placement preview task failed: {e}")))?;
    Ok(Json(json!({
        "node_count": node_count,
        "previews": previews,
    })))
}

/// `GET /v1/cluster/incompatible-peers`
///
/// Lists peers heard in our cluster namespace running another wire schema or
/// incompatible build ABI (coalesced across multi-NIC announcements).
pub async fn incompatible_peers(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let reports = state.cluster.incompatible_peers.snapshot(Instant::now());
    let serialized: Vec<_> = reports
        .into_iter()
        .map(|rep| {
            let reason = match rep.reason {
                PeerCompatibility::IncompatibleWire { remote_version } => json!({
                    "kind": "incompatible_wire",
                    "remote_version": remote_version,
                }),
                PeerCompatibility::IncompatibleBuild => json!({
                    "kind": "incompatible_build",
                }),
                PeerCompatibility::Compatible => json!({ "kind": "compatible" }),
                PeerCompatibility::OtherCluster => json!({ "kind": "other_cluster" }),
            };
            json!({
                "addresses": rep.addresses,
                "reason": reason,
            })
        })
        .collect();
    Json(json!({
        "wire_version": state.cluster.wire_tag.wire_version(),
        "build_fingerprint": state.cluster.wire_tag.build_fingerprint(),
        "peers": serialized,
    }))
}

/// `GET /v1/cluster/election`
///
/// Reports local sticky-leader session epoch, macOS sleep/wake resume guard
/// state, and disaggregated serving role.
pub async fn election_status(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let resuming = state
        .cluster
        .sleep_wake
        .lock()
        .map(|hold| hold.is_resuming())
        .unwrap_or(false);
    Json(json!({
        "session_epoch": state.cluster.session_epoch,
        "resuming_from_sleep": resuming,
        "disaggregated": state.cluster.disaggregated_role,
    }))
}

async fn send_prefill_error(
    writer: &mut pmetal_distributed::KvStreamWriter,
    req: &pmetal_distributed::PrefillJobRequest,
    codec: KvWireCodec,
    code: u16,
    message: impl Into<String>,
) -> pmetal_distributed::DistributedResult<()> {
    // DisaggregatedDecodeClient::request_prefill always reads KvStreamHeader
    // as the first response frame, followed by KvStreamMessage frames. Emit a
    // zero-layer header so clients cleanly observe KvStreamMessage::Error.
    let header = pmetal_distributed::KvStreamHeader {
        request_id: req.request_id.clone(),
        model_id: req.model_id.clone(),
        num_layers: 0,
        dtype: pmetal_distributed::KvDtype::F32,
        codec,
        layout: pmetal_distributed::KvLayout::StandardKv,
        start_pos: req.start_pos,
    };
    writer.send_header(&header).await?;
    writer.send_error(code, message).await
}

/// Bind and spawn a live [`DisaggregatedPrefillServer`] backed by `llm` that
/// runs real model prefill passes and streams each layer's KV cache back over
/// TCP (`TCP_NODELAY`) using Noise `NNpsk0` AEAD encryption (when a cluster
/// secret is configured; non-loopback unauthenticated binds are refused by
/// default), [`WireCompatibilityTag`] validation, request token/frame caps, and
/// bounded prefill timeouts.
pub async fn spawn_disaggregated_prefill_server(
    bind: SocketAddr,
    default_codec: KvWireCodec,
    llm: Option<ModelSlot<InferenceEngine>>,
) -> anyhow::Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
    let cluster_name =
        std::env::var("PMETAL_CLUSTER_NAME").unwrap_or_else(|_| "pmetal-default".to_owned());
    let build_fp = format!("pmetal-{}", env!("CARGO_PKG_VERSION"));
    let wire_tag = WireCompatibilityTag::new(&cluster_name, CURRENT_WIRE_VERSION, &build_fp);
    spawn_disaggregated_prefill_server_with_tag(bind, default_codec, llm, wire_tag).await
}

/// Like [`spawn_disaggregated_prefill_server`], enforcing an explicit
/// [`WireCompatibilityTag`] during the disaggregated handshake.
pub async fn spawn_disaggregated_prefill_server_with_tag(
    bind: SocketAddr,
    default_codec: KvWireCodec,
    llm: Option<ModelSlot<InferenceEngine>>,
    wire_tag: WireCompatibilityTag,
) -> anyhow::Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
    let server = DisaggregatedPrefillServer::bind(bind)
        .await
        .map_err(|e| anyhow::anyhow!("bind disaggregated prefill server on {bind}: {e}"))?
        .with_wire_tag(wire_tag);
    let local_addr = server.local_addr();
    tracing::info!(
        addr = %local_addr,
        codec = ?default_codec,
        encrypted = server.is_encrypted(),
        "Disaggregated prefill KV server listening"
    );
    let handler = Arc::new(
        move |req: pmetal_distributed::PrefillJobRequest,
              mut writer: pmetal_distributed::KvStreamWriter| {
            let llm = llm.clone();
            async move {
                let codec = match req.preferred_codec {
                    KvWireCodec::Raw => default_codec,
                    other => other,
                };
                if let Err(err) = pmetal_distributed::disaggregated::validate_prefill_request(&req)
                {
                    send_prefill_error(&mut writer, &req, codec, 400, err.to_string()).await?;
                    return Ok(());
                }
                let Some(slot) = llm else {
                    send_prefill_error(
                        &mut writer,
                        &req,
                        codec,
                        404,
                        "this prefill server has no language model",
                    )
                    .await?;
                    return Ok(());
                };
                let engine = match slot.get() {
                    Ok(engine) => Arc::clone(engine),
                    Err(e) => {
                        send_prefill_error(&mut writer, &req, codec, 503, e.to_string()).await?;
                        return Ok(());
                    }
                };
                if req.model_id != engine.model_id() {
                    send_prefill_error(
                        &mut writer,
                        &req,
                        codec,
                        404,
                        format!(
                            "prefill worker serves '{}', not '{}'",
                            engine.model_id(),
                            req.model_id
                        ),
                    )
                    .await?;
                    return Ok(());
                }
                match tokio::time::timeout(
                    DISAGG_PREFILL_JOB_TIMEOUT,
                    engine.prefill_kv_chunks(&req.request_id, &req.token_ids, req.start_pos, codec),
                )
                .await
                {
                    Ok(Ok((header, chunks, duration_us))) => {
                        writer.send_header(&header).await?;
                        for chunk in chunks {
                            writer.send_kv_layer(chunk).await?;
                        }
                        writer
                            .send_done(KvStreamDone {
                                total_tokens: req.token_ids.len() as u32,
                                prefill_duration_us: duration_us,
                            })
                            .await?;
                    }
                    Ok(Err(err)) => {
                        let status = err.describe().status.as_u16();
                        send_prefill_error(&mut writer, &req, codec, status, err.to_string())
                            .await?;
                    }
                    Err(_) => {
                        tracing::warn!(
                            request_id = %req.request_id,
                            timeout_secs = DISAGG_PREFILL_JOB_TIMEOUT.as_secs(),
                            "disaggregated prefill job timed out"
                        );
                        send_prefill_error(&mut writer, &req, codec, 504, "prefill job timed out")
                            .await?;
                    }
                }
                Ok(())
            }
        },
    );
    let handle = tokio::spawn(async move {
        if let Err(e) = server.serve(handler).await {
            tracing::error!("disaggregated prefill server exited: {e}");
        }
    });
    Ok((local_addr, handle))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_req() -> PlacementPreviewRequest {
        PlacementPreviewRequest {
            model_id: "test-model".to_string(),
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 8,
            param_bytes: 14_000_000_000,
            non_layer_bytes: 0,
            kv_cache_bytes: 512 << 20,
            limiting_fabric: None,
            nodes: Vec::new(),
            rdma_links: Vec::new(),
        }
    }

    #[tokio::test]
    async fn placement_previews_rejects_invalid_inputs() {
        let mut zero_layers = sample_req();
        zero_layers.num_layers = 0;
        let err = placement_previews(ApiJson(zero_layers))
            .await
            .err()
            .expect("zero num_layers must fail");
        assert_eq!(err.describe().status, axum::http::StatusCode::BAD_REQUEST);

        let mut zero_bytes = sample_req();
        zero_bytes.param_bytes = 0;
        let err = placement_previews(ApiJson(zero_bytes))
            .await
            .err()
            .expect("zero param_bytes must fail");
        assert_eq!(err.describe().status, axum::http::StatusCode::BAD_REQUEST);

        let mut too_many_nodes = sample_req();
        let base_node = local_placement_node_state();
        too_many_nodes.nodes = (0..=MAX_PREVIEW_NODES)
            .map(|i| PlacementNodeState {
                node_id: format!("node-{i}"),
                profile: base_node.profile.clone(),
                ..base_node
            })
            .collect();
        let err = placement_previews(ApiJson(too_many_nodes))
            .await
            .err()
            .expect("excessive nodes must fail");
        assert_eq!(err.describe().status, axum::http::StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn placement_previews_returns_ranked_strategies_for_local_host() {
        let resp = placement_previews(ApiJson(sample_req()))
            .await
            .expect("valid placement preview request")
            .into_response();
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["node_count"], 1);
        let previews = json["previews"]
            .as_array()
            .expect("previews array in placement preview response");
        assert!(!previews.is_empty());
    }

    #[tokio::test]
    async fn disaggregated_prefill_server_refuses_unauth_non_loopback_and_mismatched_tag() {
        // Without a cluster secret, non-loopback bind is refused unless explicitly opted in.
        if std::env::var(pmetal_distributed::disaggregated::ALLOW_INSECURE_DISAGG_ENV).is_err()
            && std::env::var(pmetal_distributed::secret::ENV_VAR).is_err()
            && pmetal_distributed::ClusterSecret::resolve().is_err()
        {
            let err = spawn_disaggregated_prefill_server(
                "0.0.0.0:0".parse().unwrap(),
                KvWireCodec::Raw,
                None,
            )
            .await
            .expect_err("unauthenticated non-loopback disaggregated server must fail");
            assert!(err.to_string().contains("non-loopback"), "{err}");
        }

        // Loopback server with custom wire_tag rejects mismatched peer tag.
        let srv_tag = WireCompatibilityTag::new("serve-cluster-a", CURRENT_WIRE_VERSION, "v1");
        let (addr, handle) = spawn_disaggregated_prefill_server_with_tag(
            "127.0.0.1:0".parse().unwrap(),
            KvWireCodec::Raw,
            None,
            srv_tag,
        )
        .await
        .unwrap();

        let bad_tag = WireCompatibilityTag::new("serve-cluster-b", CURRENT_WIRE_VERSION, "v1");
        let req = pmetal_distributed::PrefillJobRequest {
            request_id: "r-tag".into(),
            model_id: "m".into(),
            token_ids: vec![1, 2, 3],
            start_pos: 0,
            preferred_codec: KvWireCodec::Raw,
            sparse_warmup: None,
        };
        let auth = std::env::var(pmetal_distributed::secret::ENV_VAR)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                pmetal_distributed::ClusterSecret::resolve()
                    .ok()
                    .map(|s| s.to_hex())
            });
        let err = pmetal_distributed::DisaggregatedDecodeClient::request_prefill_with_options(
            addr,
            &req,
            auth.as_deref(),
            bad_tag,
        )
        .await
        .err()
        .expect("mismatched wire_tag must be rejected");
        assert!(
            matches!(
                err,
                pmetal_distributed::DistributedError::NamespaceMismatch { .. }
                    | pmetal_distributed::DistributedError::ClusterMismatch(_)
            ),
            "unexpected error: {err:?}"
        );
        handle.abort();
    }
}
