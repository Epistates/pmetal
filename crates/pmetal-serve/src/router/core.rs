//! Core [`ModelRouter`] state machine, singleflight loading, eviction, and lease guards.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use tokio::sync::{Mutex as AsyncMutex, watch};

use super::*;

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

pub(super) fn generate_worker_auth_token() -> String {
    format!(
        "pmw-{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    )
}

pub(super) fn validate_model_id(model_id: &str) -> Result<&str, RouterError> {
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
