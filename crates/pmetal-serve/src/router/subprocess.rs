//! [`SubprocessBackend`] managing isolated `pmetal serve` worker processes.

use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex as StdMutex;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use super::core::validate_model_id;
use super::*;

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
    /// Polling cadence while waiting for a newly spawned worker's readiness.
    pub health_poll_interval: Duration,
    /// Optional total unified memory override (for testing/containers).
    pub total_memory_override: Option<u64>,
    /// Optional allowlist of directory roots that local filesystem model paths
    /// must reside inside (configured via `PMETAL_MODEL_ROOTS` when unset).
    /// Empty `Some(vec![])` forbids all local filesystem paths.
    pub allowed_model_roots: Option<Vec<PathBuf>>,
}

fn env_allowed_model_roots() -> Option<Vec<PathBuf>> {
    let raw = std::env::var("PMETAL_MODEL_ROOTS").ok()?;
    let roots: Vec<PathBuf> = raw
        .split([':', ','])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect();
    Some(roots)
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
            allowed_model_roots: env_allowed_model_roots(),
        }
    }
}

/// Validate a model identifier or local path against optional allowed roots.
///
/// Rejects path traversal, rejects local filesystem paths outside
/// `allowed_roots` (including symlink escapes via `canonicalize`), while still
/// permitting HuggingFace repo IDs (`org/repo`) when they do not resolve to a
/// local path.
pub fn validate_model_path_allowed(
    model_id: &str,
    allowed_roots: Option<&[PathBuf]>,
) -> Result<(), RouterError> {
    let trimmed = validate_model_id(model_id)?;
    let path = Path::new(trimmed);
    let looks_local = path.is_absolute()
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || trimmed.starts_with('~')
        || path.exists();
    if !looks_local {
        return Ok(());
    }
    let Some(roots) = allowed_roots else {
        return Ok(());
    };
    if roots.is_empty() {
        return Err(RouterError::InvalidModelId(format!(
            "local model path `{trimmed}` is disallowed (PMETAL_MODEL_ROOTS is empty)"
        )));
    }
    let canonical = std::fs::canonicalize(path).map_err(|e| {
        RouterError::InvalidModelId(format!("local model path `{trimmed}` is unreadable: {e}"))
    })?;
    for root in roots {
        if let Ok(canon_root) = std::fs::canonicalize(root)
            && canonical.starts_with(&canon_root)
        {
            return Ok(());
        }
    }
    Err(RouterError::InvalidModelId(format!(
        "local model path `{trimmed}` is outside allowed model roots"
    )))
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

/// Non-blocking cached view of OS available memory refreshed via
/// `tokio::task::spawn_blocking` so `available_memory_bytes()` never blocks an
/// async Tokio worker thread running `vm_stat`.
#[derive(Default)]
struct CachedOsMemory {
    bytes: AtomicU64,
    has_value: AtomicBool,
    refreshing: AtomicBool,
    last_refresh_ms: AtomicU64,
    epoch: Option<Instant>,
}

impl CachedOsMemory {
    const REFRESH_INTERVAL_MS: u64 = 500;

    fn new() -> Self {
        Self {
            bytes: AtomicU64::new(0),
            has_value: AtomicBool::new(false),
            refreshing: AtomicBool::new(false),
            last_refresh_ms: AtomicU64::new(0),
            epoch: Some(Instant::now()),
        }
    }

    fn read_and_schedule_refresh(self: &Arc<Self>) -> Option<u64> {
        let now_ms = self
            .epoch
            .map_or(0, |e| e.elapsed().as_millis().min(u64::MAX as u128) as u64);
        let last = self.last_refresh_ms.load(Ordering::Relaxed);
        let stale = !self.has_value.load(Ordering::Acquire)
            || now_ms.saturating_sub(last) >= Self::REFRESH_INTERVAL_MS;
        if stale && !self.refreshing.swap(true, Ordering::AcqRel) {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let this = Arc::clone(self);
                handle.spawn(async move {
                    let res = tokio::task::spawn_blocking(query_os_available_memory_bytes).await;
                    if let Ok(Some(avail)) = res {
                        this.bytes.store(avail, Ordering::Release);
                        this.has_value.store(true, Ordering::Release);
                    }
                    let done_ms = this
                        .epoch
                        .map_or(0, |e| e.elapsed().as_millis().min(u64::MAX as u128) as u64);
                    this.last_refresh_ms.store(done_ms, Ordering::Release);
                    this.refreshing.store(false, Ordering::Release);
                });
            } else {
                // Outside an async runtime: refresh synchronously once.
                if let Some(avail) = query_os_available_memory_bytes() {
                    self.bytes.store(avail, Ordering::Release);
                    self.has_value.store(true, Ordering::Release);
                }
                self.last_refresh_ms.store(now_ms, Ordering::Release);
                self.refreshing.store(false, Ordering::Release);
            }
        }
        self.has_value
            .load(Ordering::Acquire)
            .then(|| self.bytes.load(Ordering::Acquire))
    }
}

/// [`RouterBackend`] implementation that launches isolated `pmetal serve`
/// subprocesses on ephemeral `127.0.0.1` ports.
pub struct SubprocessBackend {
    config: SubprocessConfig,
    client: reqwest::Client,
    tracked_worker_bytes: Arc<AtomicU64>,
    os_mem_cache: Arc<CachedOsMemory>,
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
            os_mem_cache: Arc::new(CachedOsMemory::new()),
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
        let os_avail = self.os_mem_cache.read_and_schedule_refresh();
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
            validate_model_path_allowed(model_id, self.config.allowed_model_roots.as_deref())?;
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
            // Poll `/v1/models` instead of `/health`: `/health` returns 200
            // immediately while the model is still loading weights into memory.
            let ready_url = format!("{base_url}/v1/models");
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

                if let Ok(resp) = self
                    .client
                    .get(&ready_url)
                    .bearer_auth(&auth_token)
                    .send()
                    .await
                    && resp.status().is_success()
                    && let Ok(body) = resp.json::<serde_json::Value>().await
                    && body
                        .get("data")
                        .and_then(serde_json::Value::as_array)
                        .is_some_and(|models| !models.is_empty())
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
                            "worker pid {pid} did not become ready within {}s",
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
