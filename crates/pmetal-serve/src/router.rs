//! Process-isolated multi-model router with memory-floor admission,
//! singleflight load deduplication, crash reaping, and RAII `--idle-unload`
//! lease protection.
//!
//! Each resident model runs inside its own isolated `pmetal serve` subprocess
//! bound to an ephemeral loopback port (`127.0.0.1:<port>`). Requests targeting
//! a model acquire an RAII [`RouterLease`] (refcounted via [`Arc`]); while any
//! lease is held—including across the entire lifetime of a streaming SSE or
//! NDJSON HTTP response—neither memory-floor LRU eviction nor idle sweeping
//! will ever unload that worker.

use std::collections::HashMap;
use std::future::Future;
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures::{StreamExt as _, TryStreamExt as _};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::{Mutex as AsyncMutex, watch};

use crate::error::ServeError;
use crate::server::{ServeConfig, harden, warn_if_exposed};
use crate::types::{ModelInfo, ModelListResponse};

/// Boxed `Send` future alias used by [`RouterBackend`].
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Default unified-memory safety floor kept free after admitting a worker (4 GiB).
pub const DEFAULT_MEMORY_FLOOR_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Default estimated footprint when a model's on-disk weight size cannot be read (4 GiB).
pub const DEFAULT_ESTIMATED_MODEL_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Errors returned by [`ModelRouter`] and [`RouterBackend`] operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RouterError {
    /// Available unified memory is below `required_bytes + floor_bytes` and no
    /// idle worker can be evicted to satisfy admission.
    #[error(
        "insufficient unified memory to load `{model}`: need {required_bytes} B + {floor_bytes} B floor, only {available_bytes} B available"
    )]
    InsufficientMemory {
        model: String,
        required_bytes: u64,
        floor_bytes: u64,
        available_bytes: u64,
    },

    /// The configured `max_workers` cap is full and every resident worker has
    /// active in-flight requests.
    #[error("router worker capacity ({max_workers}) reached and all resident workers are busy")]
    CapacityBusy { max_workers: usize },

    /// The named model is not currently loaded in the router.
    #[error("model `{0}` is not currently loaded")]
    NotLoaded(String),

    /// Explicit unload was refused because active leases are still held.
    #[error("model `{0}` has {1} active in-flight request(s) and cannot be unloaded")]
    WorkerBusy(String, usize),

    /// Spawning or waiting for health readiness of a worker failed.
    #[error("worker for `{model}` failed to start: {reason}")]
    SpawnFailed { model: String, reason: String },

    /// A previously running worker crashed or exited unexpectedly.
    #[error("worker for `{model}` crashed: {reason}")]
    WorkerCrashed { model: String, reason: String },

    /// Stopping a worker failed.
    #[error("worker for `{model}` failed to stop cleanly: {reason}")]
    StopFailed { model: String, reason: String },

    /// The requested model identifier failed validation.
    #[error("invalid model identifier `{0}`")]
    InvalidModelId(String),

    /// The router is shutting down and no longer admits requests.
    #[error("router is shutting down")]
    ShuttingDown,
}

impl From<RouterError> for ServeError {
    fn from(err: RouterError) -> Self {
        match err {
            RouterError::InsufficientMemory { .. }
            | RouterError::CapacityBusy { .. }
            | RouterError::WorkerBusy(_, _) => Self::Busy,
            RouterError::NotLoaded(m) => Self::ModelNotFound(m),
            RouterError::InvalidModelId(m) => Self::BadRequest(format!("invalid model id `{m}`")),
            RouterError::ShuttingDown => Self::ModelNotLoaded,
            other => Self::Internal(other.to_string()),
        }
    }
}

/// Configuration for [`ModelRouter`].
#[derive(Debug, Clone)]
pub struct RouterConfig {
    /// Minimum free unified memory headroom retained after admitting a worker.
    pub memory_floor_bytes: u64,
    /// Maximum resident worker processes (`0` = bounded only by memory floor).
    pub max_workers: usize,
    /// Optional idle timeout after which workers with zero active leases are
    /// unloaded by [`ModelRouter::sweep_idle`].
    pub idle_unload: Option<Duration>,
    /// Interval between background idle/crash sweeps.
    pub sweep_interval: Duration,
    /// Maximum time to wait for a newly spawned worker's `/health` endpoint.
    pub startup_timeout: Duration,
    /// Fallback model footprint estimate when the backend cannot measure weights.
    pub default_estimated_model_bytes: u64,
    /// Graceful `SIGTERM` drain period before force-killing a worker.
    pub shutdown_grace: Duration,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            memory_floor_bytes: DEFAULT_MEMORY_FLOOR_BYTES,
            max_workers: 4,
            idle_unload: None,
            sweep_interval: Duration::from_secs(15),
            startup_timeout: Duration::from_secs(120),
            default_estimated_model_bytes: DEFAULT_ESTIMATED_MODEL_BYTES,
            shutdown_grace: Duration::from_secs(5),
        }
    }
}

/// Running worker descriptor returned by [`RouterBackend::spawn_worker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WorkerEndpoint {
    /// Model identifier served by this worker.
    pub model_id: String,
    /// Internal loopback HTTP base URL (`http://127.0.0.1:<port>`).
    pub base_url: String,
    /// Ephemeral loopback socket address.
    pub addr: SocketAddr,
    /// OS process ID (or synthetic ID for mock backends).
    pub pid: u32,
    /// Estimated memory footprint (bytes) reserved for admission accounting.
    pub estimated_bytes: u64,
    /// Ephemeral per-worker bearer secret used by the router proxy to
    /// authenticate internal loopback requests. Never serialized to JSON.
    #[serde(skip_serializing)]
    pub auth_token: Option<String>,
}

/// Snapshot of a resident worker for inspection / `/v1/models` reporting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WorkerStatus {
    pub endpoint: WorkerEndpoint,
    pub active_leases: usize,
    pub idle_ms: u64,
}

/// Liveness result returned by [`RouterBackend::check_health`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerHealth {
    Healthy,
    Dead { reason: String },
}

/// Abstract process-lifecycle & memory-probe backend for [`ModelRouter`].
pub trait RouterBackend: Send + Sync + 'static {
    /// Opaque handle owning the underlying worker process/resources.
    type Handle: Send + Sync + 'static;

    /// Currently available unified memory in bytes.
    fn available_memory_bytes(&self) -> u64;

    /// Optional estimate of the unified memory footprint (bytes) to load `model_id`.
    fn estimate_model_bytes(&self, model_id: &str) -> Option<u64>;

    /// Spawn an isolated worker serving `model_id` and wait until ready.
    fn spawn_worker<'a>(
        &'a self,
        model_id: &'a str,
        estimated_bytes: u64,
        startup_timeout: Duration,
    ) -> BoxFuture<'a, Result<(WorkerEndpoint, Self::Handle), RouterError>>;

    /// Fast liveness check for a resident worker.
    fn check_health<'a>(
        &'a self,
        endpoint: &'a WorkerEndpoint,
        handle: &'a Self::Handle,
    ) -> BoxFuture<'a, WorkerHealth>;

    /// Gracefully stop (and reap) a worker handle. Must be idempotent.
    fn stop_worker<'a>(
        &'a self,
        endpoint: &'a WorkerEndpoint,
        handle: &'a Self::Handle,
        grace: Duration,
    ) -> BoxFuture<'a, Result<(), RouterError>>;
}

// ---------------------------------------------------------------------------
// RAII Lease & Worker Table Internals
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct LeaseTracker {
    active: AtomicUsize,
    epoch: Instant,
    /// Milliseconds since `epoch` when the worker last transitioned to idle (or started).
    last_idle_ms: AtomicU64,
}

impl LeaseTracker {
    fn new(epoch: Instant) -> Self {
        let now_ms = Instant::now().saturating_duration_since(epoch).as_millis() as u64;
        Self {
            active: AtomicUsize::new(0),
            epoch,
            last_idle_ms: AtomicU64::new(now_ms),
        }
    }

    fn now_ms(&self) -> u64 {
        Instant::now()
            .saturating_duration_since(self.epoch)
            .as_millis() as u64
    }

    fn acquire_one(&self) {
        self.active.fetch_add(1, Ordering::AcqRel);
    }

    fn release_one(&self) {
        // Stamp idle time BEFORE decrementing so a concurrent sweeper observing
        // `active == 0` always sees the refreshed post-request timestamp.
        self.last_idle_ms.store(self.now_ms(), Ordering::Release);
        self.active.fetch_sub(1, Ordering::AcqRel);
    }

    fn active_count(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    fn idle_duration(&self) -> Duration {
        if self.active_count() > 0 {
            return Duration::ZERO;
        }
        let last = self.last_idle_ms.load(Ordering::Acquire);
        Duration::from_millis(self.now_ms().saturating_sub(last))
    }
}

/// RAII lease guarding an active in-flight request or stream against a worker.
///
/// While any `RouterLease` is alive for a model, its underlying [`Arc`]
/// refcount and active counter stay non-zero, preventing both memory-floor LRU
/// eviction and `--idle-unload` sweeps from unloading that model. Dropping the
/// lease decrements the count and resets the idle timer from completion time.
#[derive(Debug)]
pub struct RouterLease {
    endpoint: WorkerEndpoint,
    tracker: Arc<LeaseTracker>,
}

impl RouterLease {
    fn new(endpoint: WorkerEndpoint, tracker: Arc<LeaseTracker>) -> Self {
        tracker.acquire_one();
        Self { endpoint, tracker }
    }

    /// Endpoint metadata for the leased worker.
    pub fn endpoint(&self) -> &WorkerEndpoint {
        &self.endpoint
    }

    /// Model identifier served by the leased worker.
    pub fn model_id(&self) -> &str {
        &self.endpoint.model_id
    }

    /// Loopback HTTP base URL (`http://127.0.0.1:<port>`) of the worker.
    pub fn base_url(&self) -> &str {
        &self.endpoint.base_url
    }

    /// Worker process identifier.
    pub fn pid(&self) -> u32 {
        self.endpoint.pid
    }

    /// Current number of active leases on this worker (always `>= 1` while `self` lives).
    pub fn active_leases(&self) -> usize {
        self.tracker.active_count()
    }
}

impl Drop for RouterLease {
    fn drop(&mut self) {
        self.tracker.release_one();
    }
}

struct ActiveWorker<H> {
    endpoint: WorkerEndpoint,
    handle: Arc<H>,
    tracker: Arc<LeaseTracker>,
    last_seq: u64,
}

impl<H> ActiveWorker<H> {
    fn is_busy(&self) -> bool {
        self.tracker.active_count() > 0 || Arc::strong_count(&self.tracker) > 1
    }
}

#[derive(Debug, Clone)]
enum InflightStatus {
    Loading,
    Ready,
    Failed(RouterError),
    Cancelled,
}

struct RouterState<H> {
    workers: HashMap<String, ActiveWorker<H>>,
    inflight: HashMap<String, watch::Receiver<InflightStatus>>,
    seq: u64,
    shutting_down: bool,
}

impl<H> RouterState<H> {
    fn new() -> Self {
        Self {
            workers: HashMap::new(),
            inflight: HashMap::new(),
            seq: 1,
            shutting_down: false,
        }
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.seq;
        self.seq = self.seq.saturating_add(1);
        s
    }
}

/// Ensures singleflight map entries are always cleared if a leader future is
/// cancelled/dropped mid-load.
struct InflightGuard<H> {
    model_id: String,
    state: Arc<StdMutex<RouterState<H>>>,
    tx: watch::Sender<InflightStatus>,
    completed: bool,
}

impl<H> InflightGuard<H> {
    fn complete(mut self, status: InflightStatus) {
        self.completed = true;
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.inflight.remove(&self.model_id);
        }
        let _ = self.tx.send(status);
    }

    fn complete_after_insert(mut self, status: InflightStatus) {
        self.completed = true;
        let _ = self.tx.send(status);
    }
}

impl<H> Drop for InflightGuard<H> {
    fn drop(&mut self) {
        if !self.completed {
            {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.inflight.remove(&self.model_id);
            }
            let _ = self.tx.send(InflightStatus::Cancelled);
        }
    }
}

fn generate_worker_auth_token() -> String {
    format!(
        "pmw-{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    )
}

fn validate_model_id(model_id: &str) -> Result<&str, RouterError> {
    let trimmed = model_id.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('-')
        || trimmed.bytes().any(|b| b.is_ascii_control())
        || Path::new(trimmed)
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        || trimmed.split(['/', '\\']).any(|seg| seg == "..")
    {
        return Err(RouterError::InvalidModelId(model_id.to_owned()));
    }
    Ok(trimmed)
}

// ---------------------------------------------------------------------------
// ModelRouter<B>
// ---------------------------------------------------------------------------

/// Process-isolated multi-model router enforcing memory-floor admission,
/// singleflight load deduplication, crash reaping, and RAII idle-unload safety.
pub struct ModelRouter<B: RouterBackend> {
    backend: Arc<B>,
    config: RouterConfig,
    epoch: Instant,
    state: Arc<StdMutex<RouterState<B::Handle>>>,
    admission_lock: AsyncMutex<()>,
}

impl<B: RouterBackend> ModelRouter<B> {
    /// Create a new router backed by `backend` with `config`.
    pub fn new(backend: Arc<B>, config: RouterConfig) -> Self {
        Self {
            backend,
            config,
            epoch: Instant::now(),
            state: Arc::new(StdMutex::new(RouterState::new())),
            admission_lock: AsyncMutex::new(()),
        }
    }

    /// Reference to the underlying backend.
    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    /// Active router configuration.
    pub fn config(&self) -> &RouterConfig {
        &self.config
    }

    /// Snapshot of all currently loaded workers, ordered most-recently-used first.
    pub fn list_workers(&self) -> Vec<WorkerStatus> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut entries: Vec<(u64, WorkerStatus)> = guard
            .workers
            .values()
            .map(|w| {
                (
                    w.last_seq,
                    WorkerStatus {
                        endpoint: w.endpoint.clone(),
                        active_leases: w.tracker.active_count(),
                        idle_ms: w.tracker.idle_duration().as_millis() as u64,
                    },
                )
            })
            .collect();
        entries.sort_by_key(|(seq, _)| std::cmp::Reverse(*seq));
        entries.into_iter().map(|(_, s)| s).collect()
    }

    /// Whether `model_id` is currently resident in the worker table.
    pub fn is_loaded(&self, model_id: &str) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.workers.contains_key(model_id)
    }

    /// Current active lease count for `model_id` (`0` if not loaded or idle).
    pub fn active_leases(&self, model_id: &str) -> usize {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .workers
            .get(model_id)
            .map_or(0, |w| w.tracker.active_count())
    }

    /// Acquire an RAII [`RouterLease`] for `model_id`, lazily spawning an
    /// isolated worker on demand (deduplicated via singleflight) and evicting
    /// idle LRU workers if needed to preserve `memory_floor_bytes`.
    pub async fn acquire_lease(&self, model_id: &str) -> Result<RouterLease, RouterError> {
        let model_id = validate_model_id(model_id)?;

        loop {
            // 1. Fast path: cache hit or existing singleflight follower.
            enum FastPath<H> {
                Hit { lease: RouterLease, handle: Arc<H> },
                Wait(watch::Receiver<InflightStatus>),
                Lead(InflightGuard<H>),
            }

            let step = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if guard.shutting_down {
                    return Err(RouterError::ShuttingDown);
                }
                if guard.workers.contains_key(model_id) {
                    let seq = guard.next_seq();
                    if let Some(worker) = guard.workers.get_mut(model_id) {
                        worker.last_seq = seq;
                        let lease =
                            RouterLease::new(worker.endpoint.clone(), Arc::clone(&worker.tracker));
                        FastPath::Hit {
                            lease,
                            handle: Arc::clone(&worker.handle),
                        }
                    } else {
                        continue;
                    }
                } else if let Some(rx) = guard.inflight.get(model_id) {
                    FastPath::Wait(rx.clone())
                } else {
                    let (tx, rx) = watch::channel(InflightStatus::Loading);
                    guard.inflight.insert(model_id.to_owned(), rx);
                    FastPath::Lead(InflightGuard {
                        model_id: model_id.to_owned(),
                        state: Arc::clone(&self.state),
                        tx,
                        completed: false,
                    })
                }
            };

            match step {
                FastPath::Hit { lease, handle } => {
                    let health = self.backend.check_health(lease.endpoint(), &handle).await;
                    match health {
                        WorkerHealth::Healthy => return Ok(lease),
                        WorkerHealth::Dead { reason } => {
                            let crashed_ep = lease.endpoint().clone();
                            drop(lease);
                            tracing::warn!(
                                model = %model_id,
                                pid = crashed_ep.pid,
                                reason = %reason,
                                "Detected crashed worker on acquire; reaping and respawning"
                            );
                            self.remove_and_stop_pid(model_id, crashed_ep.pid).await;
                            continue;
                        }
                    }
                }
                FastPath::Wait(mut rx) => {
                    let outcome = loop {
                        let current = rx.borrow().clone();
                        match current {
                            InflightStatus::Loading => {
                                if rx.changed().await.is_err() {
                                    break InflightStatus::Cancelled;
                                }
                            }
                            other => break other,
                        }
                    };
                    match outcome {
                        InflightStatus::Ready | InflightStatus::Cancelled => continue,
                        InflightStatus::Failed(err) => return Err(err),
                        InflightStatus::Loading => continue,
                    }
                }
                FastPath::Lead(inflight_guard) => {
                    return self.lead_spawn(model_id, inflight_guard).await;
                }
            }
        }
    }

    /// Execute serialized memory-floor admission, LRU eviction, and worker
    /// spawn as the singleflight leader for `model_id`.
    async fn lead_spawn(
        &self,
        model_id: &str,
        inflight_guard: InflightGuard<B::Handle>,
    ) -> Result<RouterLease, RouterError> {
        let _admission = self.admission_lock.lock().await;

        // Re-check shutdown & cache after acquiring admission lock.
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.shutting_down {
                inflight_guard.complete(InflightStatus::Failed(RouterError::ShuttingDown));
                return Err(RouterError::ShuttingDown);
            }
            if guard.workers.contains_key(model_id) {
                let seq = guard.next_seq();
                if let Some(worker) = guard.workers.get_mut(model_id) {
                    worker.last_seq = seq;
                    let lease =
                        RouterLease::new(worker.endpoint.clone(), Arc::clone(&worker.tracker));
                    guard.inflight.remove(model_id);
                    drop(guard);
                    inflight_guard.complete_after_insert(InflightStatus::Ready);
                    return Ok(lease);
                }
            }
        }

        // First reclaim any dead workers so crashed processes never block admission.
        let _ = self.reap_crashed().await;

        let estimated_bytes = self
            .backend
            .estimate_model_bytes(model_id)
            .unwrap_or(self.config.default_estimated_model_bytes);
        let required_with_floor = estimated_bytes.saturating_add(self.config.memory_floor_bytes);

        // Bound eviction rounds by current worker count + 1 to guarantee termination.
        let max_evictions = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.workers.len().saturating_add(1)
        };

        for _ in 0..=max_evictions {
            let available = self.backend.available_memory_bytes();
            let loaded_count = {
                let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.workers.len()
            };
            let needs_memory = available < required_with_floor;
            let needs_slot = self.config.max_workers > 0 && loaded_count >= self.config.max_workers;

            if !needs_memory && !needs_slot {
                break;
            }

            let victim = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let victim_key = guard
                    .workers
                    .iter()
                    .filter(|(_, w)| !w.is_busy())
                    .min_by_key(|(_, w)| w.last_seq)
                    .map(|(k, _)| k.clone());
                victim_key.and_then(|k| guard.workers.remove(&k))
            };

            match victim {
                Some(evicted) => {
                    tracing::info!(
                        evicted = %evicted.endpoint.model_id,
                        pid = evicted.endpoint.pid,
                        admitting = %model_id,
                        "Evicting idle LRU worker for admission"
                    );
                    if let Err(err) = self
                        .backend
                        .stop_worker(
                            &evicted.endpoint,
                            &evicted.handle,
                            self.config.shutdown_grace,
                        )
                        .await
                    {
                        tracing::warn!(
                            evicted = %evicted.endpoint.model_id,
                            error = %err,
                            "Error stopping evicted worker"
                        );
                    }
                }
                None => {
                    let err = if needs_memory {
                        RouterError::InsufficientMemory {
                            model: model_id.to_owned(),
                            required_bytes: estimated_bytes,
                            floor_bytes: self.config.memory_floor_bytes,
                            available_bytes: available,
                        }
                    } else {
                        RouterError::CapacityBusy {
                            max_workers: self.config.max_workers,
                        }
                    };
                    inflight_guard.complete(InflightStatus::Failed(err.clone()));
                    return Err(err);
                }
            }
        }

        // Final admission check after all idle victims were evicted.
        let available = self.backend.available_memory_bytes();
        if available < required_with_floor {
            let err = RouterError::InsufficientMemory {
                model: model_id.to_owned(),
                required_bytes: estimated_bytes,
                floor_bytes: self.config.memory_floor_bytes,
                available_bytes: available,
            };
            inflight_guard.complete(InflightStatus::Failed(err.clone()));
            return Err(err);
        }

        // Spawn isolated worker process.
        let (endpoint, handle) = match self
            .backend
            .spawn_worker(model_id, estimated_bytes, self.config.startup_timeout)
            .await
        {
            Ok(pair) => pair,
            Err(err) => {
                inflight_guard.complete(InflightStatus::Failed(err.clone()));
                return Err(err);
            }
        };

        let handle = Arc::new(handle);
        let tracker = Arc::new(LeaseTracker::new(self.epoch));
        let lease = RouterLease::new(endpoint.clone(), Arc::clone(&tracker));

        let inserted = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.shutting_down {
                guard.inflight.remove(model_id);
                false
            } else {
                let seq = guard.next_seq();
                guard.workers.insert(
                    model_id.to_owned(),
                    ActiveWorker {
                        endpoint: endpoint.clone(),
                        handle: Arc::clone(&handle),
                        tracker,
                        last_seq: seq,
                    },
                );
                guard.inflight.remove(model_id);
                true
            }
        };

        if !inserted {
            drop(lease);
            let _ = self
                .backend
                .stop_worker(&endpoint, &handle, self.config.shutdown_grace)
                .await;
            inflight_guard.complete_after_insert(InflightStatus::Failed(RouterError::ShuttingDown));
            return Err(RouterError::ShuttingDown);
        }

        inflight_guard.complete_after_insert(InflightStatus::Ready);
        Ok(lease)
    }

    async fn remove_and_stop_pid(&self, model_id: &str, pid: u32) {
        let removed = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let matches = guard
                .workers
                .get(model_id)
                .is_some_and(|w| w.endpoint.pid == pid);
            if matches {
                guard.workers.remove(model_id)
            } else {
                None
            }
        };
        if let Some(worker) = removed {
            let _ = self
                .backend
                .stop_worker(&worker.endpoint, &worker.handle, Duration::ZERO)
                .await;
        }
    }

    /// Inspect all resident workers and remove/reap any that have crashed.
    /// Returns the list of reaped model IDs.
    pub async fn reap_crashed(&self) -> Vec<String> {
        let snapshot: Vec<(String, WorkerEndpoint, Arc<B::Handle>)> = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .workers
                .iter()
                .map(|(k, w)| (k.clone(), w.endpoint.clone(), Arc::clone(&w.handle)))
                .collect()
        };

        let mut reaped = Vec::new();
        for (model_id, endpoint, handle) in snapshot {
            if let WorkerHealth::Dead { reason } =
                self.backend.check_health(&endpoint, &handle).await
            {
                let removed = {
                    let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    let matches = guard
                        .workers
                        .get(&model_id)
                        .is_some_and(|w| w.endpoint.pid == endpoint.pid);
                    if matches {
                        guard.workers.remove(&model_id)
                    } else {
                        None
                    }
                };
                if let Some(worker) = removed {
                    tracing::warn!(
                        model = %model_id,
                        pid = worker.endpoint.pid,
                        reason = %reason,
                        "Reaped crashed model worker"
                    );
                    let _ = self
                        .backend
                        .stop_worker(&worker.endpoint, &worker.handle, Duration::ZERO)
                        .await;
                    reaped.push(model_id);
                }
            }
        }
        reaped
    }

    /// Unload every idle worker whose idle time meets or exceeds
    /// [`RouterConfig::idle_unload`]. Workers holding any active [`RouterLease`]
    /// are **never** unloaded.
    pub async fn sweep_idle(&self) -> Vec<String> {
        let Some(idle_limit) = self.config.idle_unload else {
            return Vec::new();
        };

        let victims: Vec<ActiveWorker<B::Handle>> = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let expired_keys: Vec<String> = guard
                .workers
                .iter()
                .filter(|(_, w)| !w.is_busy() && w.tracker.idle_duration() >= idle_limit)
                .map(|(k, _)| k.clone())
                .collect();
            expired_keys
                .into_iter()
                .filter_map(|k| guard.workers.remove(&k))
                .collect()
        };

        let mut unloaded = Vec::with_capacity(victims.len());
        for worker in victims {
            let model_id = worker.endpoint.model_id.clone();
            tracing::info!(
                model = %model_id,
                pid = worker.endpoint.pid,
                idle_secs = idle_limit.as_secs_f64(),
                "Idle-unloading model worker"
            );
            let _ = self
                .backend
                .stop_worker(&worker.endpoint, &worker.handle, self.config.shutdown_grace)
                .await;
            unloaded.push(model_id);
        }
        unloaded
    }

    /// Gracefully unload `model_id` if it has zero active leases.
    pub async fn unload(&self, model_id: &str) -> Result<(), RouterError> {
        let worker = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(existing) = guard.workers.get(model_id) else {
                return Err(RouterError::NotLoaded(model_id.to_owned()));
            };
            let active = existing.tracker.active_count();
            if active > 0 || existing.is_busy() {
                return Err(RouterError::WorkerBusy(model_id.to_owned(), active.max(1)));
            }
            match guard.workers.remove(model_id) {
                Some(w) => w,
                None => return Err(RouterError::NotLoaded(model_id.to_owned())),
            }
        };
        self.backend
            .stop_worker(&worker.endpoint, &worker.handle, self.config.shutdown_grace)
            .await
    }

    /// Mark the router as shutting down and gracefully stop all resident workers.
    pub async fn shutdown(&self) -> Vec<(String, RouterError)> {
        let workers: Vec<ActiveWorker<B::Handle>> = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutting_down = true;
            guard.workers.drain().map(|(_, w)| w).collect()
        };
        let mut errors = Vec::new();
        for worker in workers {
            let model = worker.endpoint.model_id.clone();
            if let Err(err) = self
                .backend
                .stop_worker(&worker.endpoint, &worker.handle, self.config.shutdown_grace)
                .await
            {
                errors.push((model, err));
            }
        }
        errors
    }

    /// Spawn a background task that periodically reaps crashed workers and
    /// sweeps expired idle workers until `shutdown` signals `true`.
    pub fn spawn_idle_sweeper(
        self: &Arc<Self>,
        mut shutdown: watch::Receiver<bool>,
    ) -> tokio::task::JoinHandle<()> {
        let router = Arc::clone(self);
        let interval = self.config.sweep_interval.max(Duration::from_millis(50));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        let _ = router.reap_crashed().await;
                        let _ = router.sweep_idle().await;
                    }
                    changed = shutdown.changed() => {
                        if changed.is_err() || *shutdown.borrow() {
                            break;
                        }
                    }
                }
            }
        })
    }
}

// ---------------------------------------------------------------------------
// SubprocessBackend: real `pmetal serve` worker processes on loopback ports
// ---------------------------------------------------------------------------

/// Configuration for [`SubprocessBackend`].
#[derive(Debug, Clone)]
pub struct SubprocessConfig {
    /// Path to the `pmetal` executable (defaults to current executable).
    pub binary: PathBuf,
    /// Additional CLI arguments forwarded to each child `pmetal serve`.
    pub extra_args: Vec<String>,
    /// Extra environment variables passed to each child worker.
    pub env: Vec<(String, String)>,
    /// Polling cadence while waiting for a newly spawned worker's `/health`.
    pub health_poll_interval: Duration,
    /// Optional total unified memory override (for testing/containers).
    pub total_memory_override: Option<u64>,
}

impl Default for SubprocessConfig {
    fn default() -> Self {
        let binary = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("pmetal"));
        Self {
            binary,
            extra_args: Vec::new(),
            env: Vec::new(),
            health_poll_interval: Duration::from_millis(100),
            total_memory_override: None,
        }
    }
}

/// Process handle owning a child `pmetal serve` subprocess.
pub struct SubprocessHandle {
    child: Arc<StdMutex<Option<Child>>>,
    estimated_bytes: u64,
    tracked_worker_bytes: Arc<AtomicU64>,
    released: AtomicBool,
}

impl SubprocessHandle {
    fn release_tracked_bytes(&self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            self.tracked_worker_bytes
                .fetch_sub(self.estimated_bytes, Ordering::AcqRel);
        }
    }
}

impl Drop for SubprocessHandle {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.release_tracked_bytes();
    }
}

/// [`RouterBackend`] implementation that launches isolated `pmetal serve`
/// subprocesses on ephemeral `127.0.0.1` ports.
pub struct SubprocessBackend {
    config: SubprocessConfig,
    client: reqwest::Client,
    tracked_worker_bytes: Arc<AtomicU64>,
}

impl SubprocessBackend {
    /// Create a subprocess backend with `config`.
    pub fn new(config: SubprocessConfig) -> Self {
        let client = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(2))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            config,
            client,
            tracked_worker_bytes: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl Default for SubprocessBackend {
    fn default() -> Self {
        Self::new(SubprocessConfig::default())
    }
}

/// Parse available memory (free + inactive + speculative + purgeable pages)
/// from macOS `vm_stat` output.
pub fn parse_vm_stat_available_bytes(output: &str) -> Option<u64> {
    let first_line = output.lines().next()?;
    let page_size_str = first_line
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?;
    let page_size: u64 = page_size_str.parse().ok()?;
    if page_size == 0 {
        return None;
    }

    let mut pages = 0u64;
    let mut matched = false;
    for line in output.lines().skip(1) {
        let Some((label, raw_val)) = line.split_once(':') else {
            continue;
        };
        if matches!(
            label.trim(),
            "Pages free" | "Pages inactive" | "Pages speculative" | "Pages purgeable"
        ) {
            let trimmed = raw_val.trim().trim_end_matches('.');
            if let Ok(count) = trimmed.parse::<u64>() {
                pages = pages.saturating_add(count);
                matched = true;
            }
        }
    }
    matched.then(|| pages.saturating_mul(page_size))
}

fn query_os_available_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("/usr/bin/vm_stat")
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8(out.stdout).ok()?;
        parse_vm_stat_available_bytes(&text)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Estimate model weight bytes on disk for a local directory or weight file
/// (scaled by 1.15x to cover KV cache and runtime allocations).
fn estimate_local_weight_bytes(path: &Path) -> Option<u64> {
    if path.is_file() {
        let bytes = std::fs::metadata(path).ok()?.len();
        return (bytes > 0).then(|| bytes.saturating_add(bytes / 7));
    }
    if !path.is_dir() {
        return None;
    }
    let mut total = 0u64;
    for entry in std::fs::read_dir(path).ok()?.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        if matches!(ext, "safetensors" | "gguf" | "bin") {
            if let Ok(meta) = entry.metadata() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    (total > 0).then(|| total.saturating_add(total / 7))
}

fn reserve_ephemeral_loopback_port() -> Result<SocketAddr, RouterError> {
    let listener =
        TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(|e| RouterError::SpawnFailed {
            model: String::new(),
            reason: format!("failed to bind ephemeral loopback port: {e}"),
        })?;
    listener.local_addr().map_err(|e| RouterError::SpawnFailed {
        model: String::new(),
        reason: format!("failed to query ephemeral loopback port: {e}"),
    })
}

impl RouterBackend for SubprocessBackend {
    type Handle = SubprocessHandle;

    fn available_memory_bytes(&self) -> u64 {
        let tracked = self.tracked_worker_bytes.load(Ordering::Acquire);
        let total = self
            .config
            .total_memory_override
            .or_else(pmetal_runtime::memory::get_system_memory);
        let os_avail = query_os_available_memory_bytes();
        match (os_avail, total) {
            (Some(avail), Some(tot)) => avail.min(tot.saturating_sub(tracked)),
            (Some(avail), None) => avail,
            (None, Some(tot)) => {
                let stats = pmetal_runtime::memory::get_memory_stats();
                tot.saturating_sub(stats.used_bytes.max(tracked))
            }
            (None, None) => {
                let stats = pmetal_runtime::memory::get_memory_stats();
                stats
                    .total_bytes
                    .saturating_sub(stats.used_bytes.max(tracked))
            }
        }
    }

    fn estimate_model_bytes(&self, model_id: &str) -> Option<u64> {
        let direct = Path::new(model_id);
        if let Some(bytes) = estimate_local_weight_bytes(direct) {
            return Some(bytes);
        }
        for cached in pmetal_hub::list_cached_models() {
            if cached.repo_id == model_id {
                if let Some(bytes) = estimate_local_weight_bytes(&cached.snapshot) {
                    return Some(bytes);
                }
            }
        }
        None
    }

    fn spawn_worker<'a>(
        &'a self,
        model_id: &'a str,
        estimated_bytes: u64,
        startup_timeout: Duration,
    ) -> BoxFuture<'a, Result<(WorkerEndpoint, Self::Handle), RouterError>> {
        Box::pin(async move {
            let model_owned = model_id.to_owned();
            let addr = reserve_ephemeral_loopback_port().map_err(|_| RouterError::SpawnFailed {
                model: model_owned.clone(),
                reason: "could not allocate ephemeral loopback port".into(),
            })?;
            let port_str = addr.port().to_string();

            let auth_token = generate_worker_auth_token();

            let mut cmd = Command::new(&self.config.binary);
            cmd.args([
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                &port_str,
                "--model",
                model_id,
            ]);
            cmd.args(&self.config.extra_args);
            // Scrub inherited parent auth configuration and lock the loopback
            // worker exclusively to an ephemeral per-worker bearer token.
            cmd.env_remove("PMETAL_API_KEY")
                .env_remove("PMETAL_API_KEYS_FILE")
                .env_remove("PMETAL_ADMIN_API_KEY");
            for (k, v) in &self.config.env {
                cmd.env(k, v);
            }
            cmd.env("PMETAL_API_KEY", &auth_token);
            cmd.stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::inherit());

            let child = cmd.spawn().map_err(|e| RouterError::SpawnFailed {
                model: model_owned.clone(),
                reason: format!("failed to spawn `{}`: {e}", self.config.binary.display()),
            })?;
            let pid = child.id();

            self.tracked_worker_bytes
                .fetch_add(estimated_bytes, Ordering::AcqRel);
            let handle = SubprocessHandle {
                child: Arc::new(StdMutex::new(Some(child))),
                estimated_bytes,
                tracked_worker_bytes: Arc::clone(&self.tracked_worker_bytes),
                released: AtomicBool::new(false),
            };

            let base_url = format!("http://{addr}");
            let health_url = format!("{base_url}/health");
            let deadline = Instant::now() + startup_timeout;
            let poll = self
                .config
                .health_poll_interval
                .max(Duration::from_millis(20));

            loop {
                // Check if the child exited prematurely.
                let exited = {
                    let mut guard = handle.child.lock().unwrap_or_else(|e| e.into_inner());
                    match guard.as_mut().map(Child::try_wait) {
                        Some(Ok(Some(status))) => Some(format!("exited early with {status}")),
                        Some(Err(e)) => Some(format!("wait error: {e}")),
                        None => Some("process handle missing".into()),
                        Some(Ok(None)) => None,
                    }
                };
                if let Some(reason) = exited {
                    return Err(RouterError::SpawnFailed {
                        model: model_owned,
                        reason,
                    });
                }

                if let Ok(resp) = self.client.get(&health_url).send().await
                    && resp.status().is_success()
                {
                    let endpoint = WorkerEndpoint {
                        model_id: model_owned,
                        base_url,
                        addr,
                        pid,
                        estimated_bytes,
                        auth_token: Some(auth_token),
                    };
                    return Ok((endpoint, handle));
                }

                if Instant::now() >= deadline {
                    return Err(RouterError::SpawnFailed {
                        model: model_owned,
                        reason: format!(
                            "worker pid {pid} did not become healthy within {}s",
                            startup_timeout.as_secs()
                        ),
                    });
                }
                tokio::time::sleep(poll).await;
            }
        })
    }

    fn check_health<'a>(
        &'a self,
        _endpoint: &'a WorkerEndpoint,
        handle: &'a Self::Handle,
    ) -> BoxFuture<'a, WorkerHealth> {
        Box::pin(async move {
            let mut guard = handle.child.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_mut().map(Child::try_wait) {
                Some(Ok(None)) => WorkerHealth::Healthy,
                Some(Ok(Some(status))) => WorkerHealth::Dead {
                    reason: format!("process exited with {status}"),
                },
                Some(Err(e)) => WorkerHealth::Dead {
                    reason: format!("failed to probe process: {e}"),
                },
                None => WorkerHealth::Dead {
                    reason: "worker already stopped".into(),
                },
            }
        })
    }

    fn stop_worker<'a>(
        &'a self,
        endpoint: &'a WorkerEndpoint,
        handle: &'a Self::Handle,
        grace: Duration,
    ) -> BoxFuture<'a, Result<(), RouterError>> {
        Box::pin(async move {
            let child_arc = Arc::clone(&handle.child);
            let model = endpoint.model_id.clone();

            let res = tokio::task::spawn_blocking(move || -> Result<(), RouterError> {
                let Some(mut child) = child_arc.lock().unwrap_or_else(|e| e.into_inner()).take()
                else {
                    return Ok(());
                };
                if matches!(child.try_wait(), Ok(Some(_))) {
                    return Ok(());
                }

                // Child is still alive and unreaped, so its PID is pinned by the OS.
                #[cfg(unix)]
                if !grace.is_zero() {
                    let pid_str = child.id().to_string();
                    let _ = Command::new("/bin/kill")
                        .args(["-TERM", &pid_str])
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                    let deadline = Instant::now() + grace;
                    while Instant::now() < deadline {
                        match child.try_wait() {
                            Ok(Some(_)) => return Ok(()),
                            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
                            Err(e) => {
                                return Err(RouterError::StopFailed {
                                    model,
                                    reason: e.to_string(),
                                });
                            }
                        }
                    }
                }

                let _ = child.kill();
                child.wait().map_err(|e| RouterError::StopFailed {
                    model,
                    reason: e.to_string(),
                })?;
                Ok(())
            })
            .await
            .map_err(|e| RouterError::StopFailed {
                model: endpoint.model_id.clone(),
                reason: format!("stop task failed: {e}"),
            })?;

            handle.release_tracked_bytes();
            res
        })
    }
}

// ---------------------------------------------------------------------------
// HTTP Proxy Server Front-End for ModelRouter
// ---------------------------------------------------------------------------

struct RouterHttpState<B: RouterBackend> {
    router: Arc<ModelRouter<B>>,
    client: reqwest::Client,
}

impl<B: RouterBackend> Clone for RouterHttpState<B> {
    fn clone(&self) -> Self {
        Self {
            router: Arc::clone(&self.router),
            client: self.client.clone(),
        }
    }
}

/// Build an Axum HTTP router that proxies OpenAI, Anthropic, and Ollama
/// requests to process-isolated workers managed by `router`, holding a
/// [`RouterLease`] across the entire streaming response body.
pub fn build_model_router_app<B: RouterBackend>(
    router: Arc<ModelRouter<B>>,
    config: &ServeConfig,
) -> Router {
    let client = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let state = RouterHttpState { router, client };

    let app = Router::new()
        .route("/health", get(health_handler::<B>))
        .route("/v1/models", get(list_models_handler::<B>))
        .route("/v1/models/{*id}", delete(unload_model_handler::<B>))
        .route("/v1/chat/completions", post(proxy_json_handler::<B>))
        .route("/v1/completions", post(proxy_json_handler::<B>))
        .route("/v1/embeddings", post(proxy_json_handler::<B>))
        .route("/v1/messages", post(proxy_json_handler::<B>))
        .route("/v1/responses", post(proxy_json_handler::<B>))
        .route("/api/chat", post(proxy_json_handler::<B>))
        .route("/api/generate", post(proxy_json_handler::<B>))
        .route("/api/embed", post(proxy_json_handler::<B>))
        .route("/api/embeddings", post(proxy_json_handler::<B>));

    harden(app, config).with_state(state)
}

/// Start the process-isolated router HTTP server with background idle/crash
/// sweeping and graceful shutdown on `SIGINT`/`SIGTERM`.
pub async fn run_router_server<B: RouterBackend>(
    router: Arc<ModelRouter<B>>,
    config: ServeConfig,
) -> anyhow::Result<()> {
    let app = build_model_router_app(Arc::clone(&router), &config);
    let addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    warn_if_exposed(&addr, &config);

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let sweeper = router.spawn_idle_sweeper(shutdown_rx);

    tracing::info!(
        %addr,
        memory_floor_mb = router.config().memory_floor_bytes / (1024 * 1024),
        max_workers = router.config().max_workers,
        idle_unload_secs = ?router.config().idle_unload.map(|d| d.as_secs()),
        "Starting PMetal process-isolated model router"
    );

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(router_shutdown_signal())
        .await?;

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(2), sweeper).await;
    let errs = router.shutdown().await;
    for (model, err) in errs {
        tracing::warn!(model = %model, error = %err, "Error stopping worker during shutdown");
    }
    Ok(())
}

async fn router_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => tracing::info!("Router received SIGINT; shutting down workers"),
        _ = terminate => tracing::info!("Router received SIGTERM; shutting down workers"),
    }
}

async fn health_handler<B: RouterBackend>(
    State(state): State<RouterHttpState<B>>,
) -> impl IntoResponse {
    let workers = state.router.list_workers();
    Json(json!({
        "status": "ok",
        "mode": "router",
        "loaded_workers": workers.len(),
        "available_memory_bytes": state.router.backend().available_memory_bytes(),
    }))
}

async fn list_models_handler<B: RouterBackend>(
    State(state): State<RouterHttpState<B>>,
) -> impl IntoResponse {
    let now = chrono::Utc::now().timestamp();
    let data = state
        .router
        .list_workers()
        .into_iter()
        .map(|w| ModelInfo {
            id: w.endpoint.model_id,
            object: "model".to_owned(),
            created: now,
            owned_by: "pmetal-router".to_owned(),
        })
        .collect();
    Json(ModelListResponse {
        object: "list".to_owned(),
        data,
    })
}

async fn unload_model_handler<B: RouterBackend>(
    State(state): State<RouterHttpState<B>>,
    AxumPath(model_id): AxumPath<String>,
) -> Result<impl IntoResponse, ServeError> {
    let trimmed = model_id.trim_start_matches('/');
    state
        .router
        .unload(trimmed)
        .await
        .map_err(ServeError::from)?;
    Ok(Json(json!({ "unloaded": trimmed })))
}

async fn proxy_json_handler<B: RouterBackend>(
    State(state): State<RouterHttpState<B>>,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response<Body>, ServeError> {
    let model_id = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ServeError::invalid("model", "request body must include a non-empty `model`")
        })?;

    let lease = state
        .router
        .acquire_lease(model_id)
        .await
        .map_err(ServeError::from)?;

    let path = uri.path();
    let url = format!("{}{}", lease.base_url(), path);
    let mut req = state.client.post(&url).json(&body);
    if let Some(token) = lease
        .endpoint()
        .auth_token
        .as_deref()
        .filter(|t| !t.is_empty())
    {
        req = req.header(header::AUTHORIZATION, format!("Bearer {token}"));
    }
    if let Some(req_id) = headers.get("x-request-id") {
        req = req.header("x-request-id", req_id);
    }

    let upstream = req
        .send()
        .await
        .map_err(|e| ServeError::Internal(format!("router proxy to `{model_id}` failed: {e}")))?;

    let status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_owned();

    // Keep `lease` owned by the response body stream so streaming SSE/NDJSON
    // responses remain protected from idle-unload and eviction until complete.
    let stream = upstream
        .bytes_stream()
        .map_err(|e| std::io::Error::other(format!("worker stream error: {e}")))
        .inspect(move |_| {
            let _ = &lease;
        });

    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, content_type)
        .body(Body::from_stream(stream))
        .map_err(|e| ServeError::Internal(e.to_string()))
}

// ---------------------------------------------------------------------------
// Deterministic MockRouterBackend (for unit & integration testing)
// ---------------------------------------------------------------------------

/// Handle returned by [`MockRouterBackend`].
#[derive(Debug)]
pub struct MockWorkerHandle {
    model_id: String,
    pid: u32,
    estimated_bytes: u64,
    crashed: AtomicBool,
    stopped: AtomicBool,
}

/// Deterministic in-memory [`RouterBackend`] for testing memory-floor
/// admission, LRU eviction, singleflight deduplication, idle sweeping, and
/// crash recovery without spawning real `pmetal` subprocesses.
pub struct MockRouterBackend {
    total_memory_bytes: u64,
    used_memory_bytes: AtomicU64,
    next_pid: AtomicU32,
    spawn_delay: Duration,
    model_sizes: StdMutex<HashMap<String, u64>>,
    base_url_override: StdMutex<Option<(String, SocketAddr)>>,
    fail_models: StdMutex<HashMap<String, String>>,
    live_handles: StdMutex<HashMap<String, Arc<MockWorkerHandle>>>,
    spawn_counts: StdMutex<HashMap<String, usize>>,
    stop_counts: StdMutex<HashMap<String, usize>>,
}

impl MockRouterBackend {
    /// Create a mock backend with `total_memory_bytes` of simulated unified RAM.
    pub fn new(total_memory_bytes: u64) -> Self {
        Self {
            total_memory_bytes,
            used_memory_bytes: AtomicU64::new(0),
            next_pid: AtomicU32::new(1000),
            spawn_delay: Duration::ZERO,
            model_sizes: StdMutex::new(HashMap::new()),
            base_url_override: StdMutex::new(None),
            fail_models: StdMutex::new(HashMap::new()),
            live_handles: StdMutex::new(HashMap::new()),
            spawn_counts: StdMutex::new(HashMap::new()),
            stop_counts: StdMutex::new(HashMap::new()),
        }
    }

    /// Configure simulated spawn latency (useful for singleflight concurrency tests).
    pub fn with_spawn_delay(mut self, delay: Duration) -> Self {
        self.spawn_delay = delay;
        self
    }

    /// Set the estimated memory size (bytes) reported for `model_id`.
    pub fn set_model_size(&self, model_id: impl Into<String>, bytes: u64) {
        self.model_sizes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(model_id.into(), bytes);
    }

    /// Override the endpoint address returned by newly spawned mock workers
    /// (useful for HTTP proxy integration tests against a local `TcpListener`).
    pub fn set_target_addr(&self, addr: SocketAddr) {
        *self
            .base_url_override
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some((format!("http://{addr}"), addr));
    }

    /// Inject a spawn failure for `model_id`.
    pub fn fail_spawn_for(&self, model_id: impl Into<String>, reason: impl Into<String>) {
        self.fail_models
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(model_id.into(), reason.into());
    }

    /// Mark the currently live worker for `model_id` as crashed.
    pub fn simulate_crash(&self, model_id: &str) -> bool {
        let guard = self.live_handles.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(handle) = guard.get(model_id) {
            handle.crashed.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Total times `spawn_worker` was invoked for `model_id`.
    pub fn spawn_count(&self, model_id: &str) -> usize {
        self.spawn_counts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(model_id)
            .copied()
            .unwrap_or(0)
    }

    /// Total times `stop_worker` stopped a live worker for `model_id`.
    pub fn stop_count(&self, model_id: &str) -> usize {
        self.stop_counts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(model_id)
            .copied()
            .unwrap_or(0)
    }
}

impl RouterBackend for MockRouterBackend {
    type Handle = Arc<MockWorkerHandle>;

    fn available_memory_bytes(&self) -> u64 {
        self.total_memory_bytes
            .saturating_sub(self.used_memory_bytes.load(Ordering::Acquire))
    }

    fn estimate_model_bytes(&self, model_id: &str) -> Option<u64> {
        self.model_sizes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(model_id)
            .copied()
    }

    fn spawn_worker<'a>(
        &'a self,
        model_id: &'a str,
        estimated_bytes: u64,
        _startup_timeout: Duration,
    ) -> BoxFuture<'a, Result<(WorkerEndpoint, Self::Handle), RouterError>> {
        Box::pin(async move {
            if !self.spawn_delay.is_zero() {
                tokio::time::sleep(self.spawn_delay).await;
            }
            if let Some(reason) = self
                .fail_models
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(model_id)
                .cloned()
            {
                return Err(RouterError::SpawnFailed {
                    model: model_id.to_owned(),
                    reason,
                });
            }

            let pid = self.next_pid.fetch_add(1, Ordering::Relaxed);
            let (base_url, addr) = self
                .base_url_override
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .unwrap_or_else(|| {
                    let port = 30_000u16.saturating_add((pid % 20_000) as u16);
                    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
                    (format!("http://{addr}"), addr)
                });

            self.used_memory_bytes
                .fetch_add(estimated_bytes, Ordering::AcqRel);
            *self
                .spawn_counts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry(model_id.to_owned())
                .or_insert(0) += 1;

            let handle = Arc::new(MockWorkerHandle {
                model_id: model_id.to_owned(),
                pid,
                estimated_bytes,
                crashed: AtomicBool::new(false),
                stopped: AtomicBool::new(false),
            });
            self.live_handles
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(model_id.to_owned(), Arc::clone(&handle));

            Ok((
                WorkerEndpoint {
                    model_id: model_id.to_owned(),
                    base_url,
                    addr,
                    pid,
                    estimated_bytes,
                    auth_token: Some(generate_worker_auth_token()),
                },
                handle,
            ))
        })
    }

    fn check_health<'a>(
        &'a self,
        _endpoint: &'a WorkerEndpoint,
        handle: &'a Self::Handle,
    ) -> BoxFuture<'a, WorkerHealth> {
        Box::pin(async move {
            if handle.crashed.load(Ordering::Acquire) {
                WorkerHealth::Dead {
                    reason: format!("mock worker pid {} crashed", handle.pid),
                }
            } else if handle.stopped.load(Ordering::Acquire) {
                WorkerHealth::Dead {
                    reason: format!("mock worker pid {} stopped", handle.pid),
                }
            } else {
                WorkerHealth::Healthy
            }
        })
    }

    fn stop_worker<'a>(
        &'a self,
        _endpoint: &'a WorkerEndpoint,
        handle: &'a Self::Handle,
        _grace: Duration,
    ) -> BoxFuture<'a, Result<(), RouterError>> {
        Box::pin(async move {
            if !handle.stopped.swap(true, Ordering::AcqRel) {
                self.used_memory_bytes
                    .fetch_sub(handle.estimated_bytes, Ordering::AcqRel);
                *self
                    .stop_counts
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .entry(handle.model_id.clone())
                    .or_insert(0) += 1;
                let mut live = self.live_handles.lock().unwrap_or_else(|e| e.into_inner());
                if live
                    .get(&handle.model_id)
                    .is_some_and(|cur| cur.pid == handle.pid)
                {
                    live.remove(&handle.model_id);
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tower::ServiceExt as _;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[tokio::test]
    async fn memory_floor_evicts_idle_lru_and_refuses_when_all_busy() {
        // 16 GiB total, 4 GiB floor -> usable budget = 12 GiB.
        let backend = Arc::new(MockRouterBackend::new(16 * GIB));
        backend.set_model_size("model-a", 6 * GIB);
        backend.set_model_size("model-b", 6 * GIB);
        backend.set_model_size("model-c", 6 * GIB);

        let router = ModelRouter::new(
            Arc::clone(&backend),
            RouterConfig {
                memory_floor_bytes: 4 * GIB,
                max_workers: 8,
                ..RouterConfig::default()
            },
        );

        // Load A (keep busy with active lease) and B (release immediately so B is idle).
        let lease_a = router.acquire_lease("model-a").await.unwrap();
        assert_eq!(backend.available_memory_bytes(), 10 * GIB);
        {
            let _lease_b = router.acquire_lease("model-b").await.unwrap();
            assert_eq!(backend.available_memory_bytes(), 4 * GIB);
        }
        assert_eq!(router.active_leases("model-a"), 1);
        assert_eq!(router.active_leases("model-b"), 0);

        // Admitting C requires 6 GiB + 4 GiB floor = 10 GiB (only 4 GiB free).
        // Must skip busy A (even though A is older!) and evict idle B.
        let lease_c = router.acquire_lease("model-c").await.unwrap();
        assert!(router.is_loaded("model-a"));
        assert!(!router.is_loaded("model-b"));
        assert!(router.is_loaded("model-c"));
        assert_eq!(backend.stop_count("model-b"), 1);
        assert_eq!(backend.available_memory_bytes(), 4 * GIB);

        // Now BOTH A and C hold active leases -> admitting B must fail with InsufficientMemory.
        let err = router.acquire_lease("model-b").await.unwrap_err();
        assert!(
            matches!(
                err,
                RouterError::InsufficientMemory {
                    required_bytes,
                    floor_bytes,
                    available_bytes,
                    ..
                } if required_bytes == 6 * GIB && floor_bytes == 4 * GIB && available_bytes == 4 * GIB
            ),
            "unexpected error: {err:?}"
        );

        // Dropping A frees it as an idle eviction candidate.
        drop(lease_a);
        let _lease_b2 = router.acquire_lease("model-b").await.unwrap();
        assert!(!router.is_loaded("model-a"));
        assert!(router.is_loaded("model-b"));
        assert!(router.is_loaded("model-c"));
        drop(lease_c);
    }

    #[tokio::test]
    async fn idle_unload_never_evicts_worker_with_active_lease() {
        let backend = Arc::new(MockRouterBackend::new(32 * GIB));
        backend.set_model_size("stream-model", 4 * GIB);

        let router = ModelRouter::new(
            Arc::clone(&backend),
            RouterConfig {
                memory_floor_bytes: 2 * GIB,
                idle_unload: Some(Duration::from_millis(60)),
                ..RouterConfig::default()
            },
        );

        let lease = router.acquire_lease("stream-model").await.unwrap();
        tokio::time::sleep(Duration::from_millis(90)).await;

        // Even though more than `idle_unload` elapsed, active lease MUST protect it.
        let swept = router.sweep_idle().await;
        assert!(swept.is_empty(), "busy worker must never be idle-unloaded");
        assert!(router.is_loaded("stream-model"));

        // Dropping the lease resets the idle timer to completion time, so an
        // immediate sweep does NOT unload prematurely.
        drop(lease);
        assert!(router.sweep_idle().await.is_empty());
        assert!(router.is_loaded("stream-model"));

        // After full idle duration with zero leases, sweep cleanly unloads it.
        tokio::time::sleep(Duration::from_millis(80)).await;
        let swept = router.sweep_idle().await;
        assert_eq!(swept, vec!["stream-model".to_owned()]);
        assert!(!router.is_loaded("stream-model"));
        assert_eq!(backend.available_memory_bytes(), 32 * GIB);
    }

    #[tokio::test]
    async fn concurrent_loads_deduplicate_via_singleflight() {
        let backend =
            Arc::new(MockRouterBackend::new(32 * GIB).with_spawn_delay(Duration::from_millis(40)));
        backend.set_model_size("shared-model", 4 * GIB);
        let router = Arc::new(ModelRouter::new(
            Arc::clone(&backend),
            RouterConfig {
                memory_floor_bytes: 2 * GIB,
                ..RouterConfig::default()
            },
        ));

        let mut tasks = Vec::new();
        for _ in 0..12 {
            let r = Arc::clone(&router);
            tasks.push(tokio::spawn(async move {
                r.acquire_lease("shared-model").await
            }));
        }

        let mut leases = Vec::with_capacity(12);
        for task in tasks {
            leases.push(task.await.unwrap().unwrap());
        }

        assert_eq!(
            backend.spawn_count("shared-model"),
            1,
            "12 concurrent callers must trigger exactly 1 worker spawn"
        );
        let first_pid = leases[0].pid();
        assert!(leases.iter().all(|l| l.pid() == first_pid));
        assert_eq!(router.active_leases("shared-model"), 12);
        drop(leases);
        assert_eq!(router.active_leases("shared-model"), 0);
    }

    #[tokio::test]
    async fn crashed_worker_is_reaped_and_transparently_respawned() {
        let backend = Arc::new(MockRouterBackend::new(32 * GIB));
        backend.set_model_size("flaky-model", 4 * GIB);
        let router = ModelRouter::new(Arc::clone(&backend), RouterConfig::default());

        let first_pid = {
            let l = router.acquire_lease("flaky-model").await.unwrap();
            l.pid()
        };
        assert_eq!(backend.available_memory_bytes(), 28 * GIB);

        // Simulate abrupt worker crash.
        assert!(backend.simulate_crash("flaky-model"));

        // Explicit crash reaping cleans up state and restores memory accounting.
        let reaped = router.reap_crashed().await;
        assert_eq!(reaped, vec!["flaky-model".to_owned()]);
        assert!(!router.is_loaded("flaky-model"));
        assert_eq!(backend.available_memory_bytes(), 32 * GIB);

        // Reload, crash again, and verify acquire_lease transparently respawns!
        let second_pid = {
            let l = router.acquire_lease("flaky-model").await.unwrap();
            l.pid()
        };
        assert_ne!(first_pid, second_pid);
        assert!(backend.simulate_crash("flaky-model"));

        let respawned = router.acquire_lease("flaky-model").await.unwrap();
        assert_ne!(respawned.pid(), second_pid);
        assert_eq!(backend.spawn_count("flaky-model"), 3);
        assert_eq!(backend.stop_count("flaky-model"), 2);
    }

    #[tokio::test]
    async fn graceful_unload_refuses_busy_worker_and_shutdown_stops_all() {
        let backend = Arc::new(MockRouterBackend::new(32 * GIB));
        backend.set_model_size("m1", 4 * GIB);
        backend.set_model_size("m2", 4 * GIB);
        let router = ModelRouter::new(Arc::clone(&backend), RouterConfig::default());

        let lease1 = router.acquire_lease("m1").await.unwrap();
        let _lease2 = router.acquire_lease("m2").await.unwrap();

        // Busy unload refuses cleanly.
        assert!(matches!(
            router.unload("m1").await,
            Err(RouterError::WorkerBusy(ref m, 1)) if m == "m1"
        ));

        // Dropping lease1 permits graceful unload.
        drop(lease1);
        router.unload("m1").await.unwrap();
        assert!(!router.is_loaded("m1"));
        assert!(matches!(
            router.unload("m1").await,
            Err(RouterError::NotLoaded(_))
        ));

        // Shutdown stops remaining workers and refuses further acquisitions.
        let errs = router.shutdown().await;
        assert!(errs.is_empty());
        assert!(!router.is_loaded("m2"));
        assert_eq!(backend.available_memory_bytes(), 32 * GIB);
        assert!(matches!(
            router.acquire_lease("m1").await,
            Err(RouterError::ShuttingDown)
        ));
    }

    #[tokio::test]
    async fn http_proxy_routes_requests_forwards_worker_token_and_omits_from_json() {
        // Minimal loopback mock upstream worker that requires a Bearer token
        // and echoes the received Authorization header so the test can verify
        // exact token forwarding.
        let captured_auth: Arc<StdMutex<Option<String>>> = Arc::new(StdMutex::new(None));
        let captured_for_handler = Arc::clone(&captured_auth);
        let upstream_app = Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap| {
                let captured = Arc::clone(&captured_for_handler);
                async move {
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    let authorized = auth
                        .as_deref()
                        .is_some_and(|v| v.starts_with("Bearer pmw-"));
                    *captured.lock().unwrap_or_else(|e| e.into_inner()) = auth;
                    if !authorized {
                        return (
                            StatusCode::UNAUTHORIZED,
                            Json(json!({ "error": "missing worker bearer token" })),
                        )
                            .into_response();
                    }
                    (StatusCode::OK, Json(json!({ "id": "ok", "choices": [] }))).into_response()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, upstream_app).await;
        });

        let backend = Arc::new(MockRouterBackend::new(32 * GIB));
        backend.set_model_size("proxy-model", 2 * GIB);
        backend.set_target_addr(addr);
        let router = Arc::new(ModelRouter::new(backend, RouterConfig::default()));
        let app = build_model_router_app(Arc::clone(&router), &ServeConfig::default());

        let req = axum::http::Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::to_vec(&json!({ "model": "proxy-model", "messages": [] })).unwrap(),
            ))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let parsed: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed["id"], "ok");
        assert!(router.is_loaded("proxy-model"));
        assert_eq!(router.active_leases("proxy-model"), 0);

        // Verify the exact ephemeral worker token was forwarded and is omitted
        // from serialized WorkerEndpoint / WorkerStatus / `/v1/models` JSON.
        let workers = router.list_workers();
        assert_eq!(workers.len(), 1);
        let token = workers[0]
            .endpoint
            .auth_token
            .as_deref()
            .expect("worker endpoint carries ephemeral auth token");
        let expected_auth = format!("Bearer {token}");
        assert_eq!(
            captured_auth
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_deref(),
            Some(expected_auth.as_str())
        );

        let ep_json = serde_json::to_string(&workers[0].endpoint).unwrap();
        assert!(!ep_json.contains(token));
        assert!(!ep_json.contains("auth_token"));
        let status_json = serde_json::to_string(&workers[0]).unwrap();
        assert!(!status_json.contains(token));
        assert!(!status_json.contains("auth_token"));

        let models_resp = app
            .oneshot(
                axum::http::Request::get("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(models_resp.status(), StatusCode::OK);
        let models_bytes = axum::body::to_bytes(models_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let models_text = String::from_utf8(models_bytes.to_vec()).unwrap();
        assert!(!models_text.contains(token));

        server_task.abort();
    }

    #[tokio::test]
    async fn validate_model_id_rejects_parent_dir_traversal_and_flags() {
        let backend = Arc::new(MockRouterBackend::new(16 * GIB));
        let router = ModelRouter::new(backend, RouterConfig::default());

        for bad in [
            "../secret",
            "org/../secret",
            "..",
            "a/b/..",
            "..\\secret",
            "--model",
            "",
            "   ",
            "bad\nid",
        ] {
            assert!(
                matches!(
                    router.acquire_lease(bad).await,
                    Err(RouterError::InvalidModelId(_))
                ),
                "expected InvalidModelId for `{bad}`"
            );
        }

        assert_eq!(validate_model_id("Qwen/Qwen3-8B").unwrap(), "Qwen/Qwen3-8B");
        assert_eq!(validate_model_id("/models/qwen3").unwrap(), "/models/qwen3");
    }

    #[test]
    fn parse_vm_stat_extracts_available_bytes() {
        let sample = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
Pages free:                               1000.\n\
Pages active:                             5000.\n\
Pages inactive:                           2000.\n\
Pages speculative:                         500.\n\
Pages wired down:                         3000.\n\
Pages purgeable:                           500.\n";
        assert_eq!(
            parse_vm_stat_available_bytes(sample),
            Some((1000 + 2000 + 500 + 500) * 16_384)
        );
    }
}
