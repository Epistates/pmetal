//! Deterministic [`MockRouterBackend`] for unit and integration testing.

use std::collections::HashMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use super::*;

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
