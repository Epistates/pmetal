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

use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::error::ServeError;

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

mod core;
mod http;
mod mock;
mod subprocess;

pub use core::ModelRouter;
use core::generate_worker_auth_token;
#[cfg(test)]
use core::validate_model_id;
pub use http::{build_model_router_app, run_router_server};
pub use mock::{MockRouterBackend, MockWorkerHandle};
pub use subprocess::{
    SubprocessBackend, SubprocessConfig, SubprocessHandle, parse_vm_stat_available_bytes,
};

#[cfg(test)]
mod tests;
