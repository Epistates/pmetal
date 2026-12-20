//! Per-key admission control: concurrency semaphore, token-bucket RPS/burst
//! rate limiting, and bounded wait queue returning `429 Too Many Requests` with
//! `Retry-After`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures::StreamExt as _;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::auth_scope::{AuthenticatedKey, tenant_key_hash_from_headers};
use crate::error::ErrorInfo;

/// Per-key admission control configuration.
///
/// Defaults are intentionally generous so single-tenant local usage and tests
/// are unaffected unless an operator configures stricter per-key ceilings.
#[derive(Debug, Clone)]
pub struct AdmissionConfig {
    /// Maximum concurrent in-flight requests per API key (`0` disables per-key
    /// concurrency limiting).
    pub max_concurrent_per_key: usize,
    /// Sustained token-bucket refill rate in requests per second per API key
    /// (`<= 0.0` or non-finite disables RPS limiting).
    pub rps_per_key: f64,
    /// Maximum token-bucket burst capacity per API key (clamped to `>= 1` when
    /// `rps_per_key > 0.0`).
    pub burst_per_key: usize,
    /// Maximum number of requests allowed to wait simultaneously in a single
    /// key's admission queue before rejecting immediately with `429`.
    pub max_wait_queue_per_key: usize,
    /// Maximum duration a queued request waits for a concurrency slot or rate
    /// token before rejecting with `429`.
    pub queue_timeout: Duration,
    /// Maximum distinct per-key buckets retained in memory before pruning idle keys.
    pub max_tracked_keys: usize,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            max_concurrent_per_key: 64,
            rps_per_key: 1000.0,
            burst_per_key: 2000,
            max_wait_queue_per_key: 64,
            queue_timeout: Duration::from_millis(250),
            max_tracked_keys: 4096,
        }
    }
}

/// Reason a request was refused by [`AdmissionController`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmissionRejection {
    /// Per-key token-bucket RPS/burst allowance exhausted.
    RateLimited { retry_after_secs: u64 },
    /// Per-key max concurrent in-flight slots remained full through the wait budget.
    ConcurrencyLimit { retry_after_secs: u64 },
    /// Per-key bounded wait queue is already full.
    QueueFull { retry_after_secs: u64 },
}

impl AdmissionRejection {
    /// Whole-second `Retry-After` header value (always `>= 1`).
    pub fn retry_after_secs(&self) -> u64 {
        match *self {
            Self::RateLimited { retry_after_secs }
            | Self::ConcurrencyLimit { retry_after_secs }
            | Self::QueueFull { retry_after_secs } => retry_after_secs.max(1),
        }
    }

    /// Human-readable diagnostic message for the error body.
    pub fn message(&self) -> &'static str {
        match self {
            Self::RateLimited { .. } => {
                "rate limit exceeded for this API key; retry after the Retry-After interval"
            }
            Self::ConcurrencyLimit { .. } => {
                "concurrent in-flight request limit reached for this API key; retry shortly"
            }
            Self::QueueFull { .. } => "admission wait queue full for this API key; retry shortly",
        }
    }
}

/// RAII handle holding a key's in-flight concurrency permit until the HTTP
/// response (including any streaming body) completes or drops.
#[derive(Debug)]
pub struct AdmissionGuard {
    _permit: Option<OwnedSemaphorePermit>,
}

#[derive(Debug)]
struct TokenBucket {
    tokens: f64,
    capacity: f64,
    refill_per_sec: f64,
    last_refill: Instant,
}

impl TokenBucket {
    fn new(rps: f64, burst: usize, now: Instant) -> Self {
        let capacity = burst.max(1) as f64;
        Self {
            tokens: capacity,
            capacity,
            refill_per_sec: rps,
            last_refill: now,
        }
    }

    /// Attempt to consume one token at `now`, returning how long to wait until
    /// a full token will be available if the bucket is currently depleted.
    fn try_take(&mut self, now: Instant) -> Result<(), Duration> {
        let elapsed = now
            .saturating_duration_since(self.last_refill)
            .as_secs_f64();
        if elapsed > 0.0 {
            self.tokens = (self.tokens + elapsed * self.refill_per_sec).min(self.capacity);
            self.last_refill = now;
        }
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            Ok(())
        } else {
            let deficit = (1.0 - self.tokens).max(0.0);
            let wait_secs = (deficit / self.refill_per_sec).max(0.001);
            Err(Duration::from_secs_f64(wait_secs))
        }
    }
}

struct KeyAdmissionState {
    inflight: Option<Arc<Semaphore>>,
    max_concurrent: usize,
    waiters: Arc<AtomicUsize>,
    bucket: Mutex<Option<TokenBucket>>,
    /// Milliseconds since controller epoch when this key was last observed.
    last_seen_ms: AtomicU64,
}

impl KeyAdmissionState {
    fn new(config: &AdmissionConfig, now: Instant, elapsed_ms: u64) -> Self {
        let inflight = (config.max_concurrent_per_key > 0)
            .then(|| Arc::new(Semaphore::new(config.max_concurrent_per_key)));
        let bucket = (config.rps_per_key.is_finite() && config.rps_per_key > 0.0)
            .then(|| TokenBucket::new(config.rps_per_key, config.burst_per_key, now));
        Self {
            inflight,
            max_concurrent: config.max_concurrent_per_key,
            waiters: Arc::new(AtomicUsize::new(0)),
            bucket: Mutex::new(bucket),
            last_seen_ms: AtomicU64::new(elapsed_ms),
        }
    }

    fn is_idle(&self) -> bool {
        let no_waiters = self.waiters.load(Ordering::Acquire) == 0;
        let no_inflight = self
            .inflight
            .as_ref()
            .is_none_or(|sem| sem.available_permits() == self.max_concurrent);
        no_waiters && no_inflight
    }

    fn try_take_token(&self, now: Instant) -> Result<(), Duration> {
        let mut guard = self.bucket.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_mut() {
            Some(bucket) => bucket.try_take(now),
            None => Ok(()),
        }
    }
}

/// RAII guard decrementing a key's active wait-queue counter on completion or
/// cancellation.
struct WaiterGuard {
    waiters: Arc<AtomicUsize>,
}

impl WaiterGuard {
    fn try_enter(waiters: &Arc<AtomicUsize>, max_waiters: usize) -> Option<Self> {
        if max_waiters == 0 {
            return None;
        }
        let mut cur = waiters.load(Ordering::Acquire);
        loop {
            if cur >= max_waiters {
                return None;
            }
            match waiters.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    return Some(Self {
                        waiters: Arc::clone(waiters),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        self.waiters.fetch_sub(1, Ordering::Release);
    }
}

/// Shared per-key admission controller enforcing concurrency, RPS/burst, and
/// bounded wait queues.
#[derive(Clone)]
pub struct AdmissionController {
    config: AdmissionConfig,
    epoch: Instant,
    buckets: Arc<Mutex<HashMap<[u8; 32], Arc<KeyAdmissionState>>>>,
}

impl AdmissionController {
    /// Create a controller enforcing `config`.
    pub fn new(config: AdmissionConfig) -> Self {
        Self {
            config,
            epoch: Instant::now(),
            buckets: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Active admission configuration.
    pub fn config(&self) -> &AdmissionConfig {
        &self.config
    }

    fn state_for(&self, key_hash: [u8; 32], now: Instant) -> Arc<KeyAdmissionState> {
        let elapsed_ms = now.saturating_duration_since(self.epoch).as_millis() as u64;
        let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.get(&key_hash) {
            existing.last_seen_ms.store(elapsed_ms, Ordering::Relaxed);
            return Arc::clone(existing);
        }
        let max_keys = self.config.max_tracked_keys.max(1);
        if guard.len() >= max_keys {
            let victim = guard
                .iter()
                .filter(|(_, st)| st.is_idle())
                .min_by_key(|(_, st)| st.last_seen_ms.load(Ordering::Relaxed))
                .map(|(k, _)| *k);
            if let Some(k) = victim {
                guard.remove(&k);
            }
        }
        let state = Arc::new(KeyAdmissionState::new(&self.config, now, elapsed_ms));
        guard.insert(key_hash, Arc::clone(&state));
        state
    }

    /// Acquire admission for `key_hash`, waiting up to `queue_timeout` inside
    /// the key's bounded wait queue when congested.
    pub async fn acquire(&self, key_hash: [u8; 32]) -> Result<AdmissionGuard, AdmissionRejection> {
        let started = Instant::now();
        let deadline = started + self.config.queue_timeout;
        let state = self.state_for(key_hash, started);

        // 1. Token-bucket RPS / burst rate limiting.
        if let Err(wait_needed) = state.try_take_token(started) {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if self.config.max_wait_queue_per_key == 0 || wait_needed > remaining {
                return Err(AdmissionRejection::RateLimited {
                    retry_after_secs: wait_needed.as_secs().max(1),
                });
            }
            let Some(_waiter) =
                WaiterGuard::try_enter(&state.waiters, self.config.max_wait_queue_per_key)
            else {
                return Err(AdmissionRejection::QueueFull {
                    retry_after_secs: wait_needed.as_secs().max(1),
                });
            };
            tokio::time::sleep(wait_needed).await;
            if let Err(still_needed) = state.try_take_token(Instant::now()) {
                return Err(AdmissionRejection::RateLimited {
                    retry_after_secs: still_needed.as_secs().max(1),
                });
            }
        }

        // 2. Per-key max concurrent in-flight semaphore.
        let Some(ref sem) = state.inflight else {
            return Ok(AdmissionGuard { _permit: None });
        };
        if let Ok(permit) = Arc::clone(sem).try_acquire_owned() {
            return Ok(AdmissionGuard {
                _permit: Some(permit),
            });
        }

        let remaining = deadline.saturating_duration_since(Instant::now());
        if self.config.max_wait_queue_per_key == 0 || remaining.is_zero() {
            return Err(AdmissionRejection::ConcurrencyLimit {
                retry_after_secs: 1,
            });
        }
        let Some(_waiter) =
            WaiterGuard::try_enter(&state.waiters, self.config.max_wait_queue_per_key)
        else {
            return Err(AdmissionRejection::QueueFull {
                retry_after_secs: 1,
            });
        };
        match tokio::time::timeout(remaining, Arc::clone(sem).acquire_owned()).await {
            Ok(Ok(permit)) => Ok(AdmissionGuard {
                _permit: Some(permit),
            }),
            _ => Err(AdmissionRejection::ConcurrencyLimit {
                retry_after_secs: 1,
            }),
        }
    }
}

/// Build an HTTP `429 Too Many Requests` response carrying `Retry-After` and
/// [`ErrorInfo`] so [`crate::server::shape_errors`] formats it in OpenAI,
/// Anthropic, or Ollama wire shape.
pub(crate) fn rejection_response(rejection: AdmissionRejection) -> Response {
    let retry_secs = rejection.retry_after_secs();
    let mut info = ErrorInfo::from_status(StatusCode::TOO_MANY_REQUESTS);
    info.kind = "rate_limit_error";
    info.message = rejection.message().to_owned();
    info.code = Some("rate_limit_exceeded".into());
    let mut response = (info.status, axum::Json(info.openai_body())).into_response();
    if let Ok(val) = HeaderValue::from_str(&retry_secs.to_string()) {
        response.headers_mut().insert(header::RETRY_AFTER, val);
    }
    response.extensions_mut().insert(info);
    response
}

/// Middleware enforcing per-key admission control on every non-health request.
///
/// Holds the [`AdmissionGuard`] across the entire response body lifetime (so
/// streaming SSE/NDJSON replies keep their concurrency slot until completion or
/// disconnect). Skips `/health` and CORS preflight `OPTIONS`.
pub(crate) async fn enforce_admission(
    State(controller): State<AdmissionController>,
    request: Request,
    next: Next,
) -> Response {
    if request.uri().path() == "/health" || request.method() == Method::OPTIONS {
        return next.run(request).await;
    }
    let key_hash = tenant_key_hash_from_headers(
        request.headers(),
        request.extensions().get::<AuthenticatedKey>(),
    );
    let guard = match controller.acquire(key_hash).await {
        Ok(guard) => guard,
        Err(rejection) => return rejection_response(rejection),
    };
    let response = next.run(request).await;
    // WebSocket upgrades return 101 with an empty body that hyper upgrades in place.
    if response.status() == StatusCode::SWITCHING_PROTOCOLS {
        return response;
    }
    let (parts, body) = response.into_parts();
    let guarded_stream = body.into_data_stream().inspect(move |_| {
        let _ = &guard;
    });
    Response::from_parts(parts, Body::from_stream(guarded_stream))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth_scope::sha256_key;
    use axum::Router;
    use axum::routing::get;
    use tower::ServiceExt as _;

    #[tokio::test]
    async fn enforces_per_key_concurrency_limit_and_isolates_keys() {
        let ctrl = AdmissionController::new(AdmissionConfig {
            max_concurrent_per_key: 1,
            rps_per_key: 0.0,
            burst_per_key: 1,
            max_wait_queue_per_key: 0,
            queue_timeout: Duration::from_millis(20),
            max_tracked_keys: 16,
        });
        let key_a = sha256_key("key-a");
        let key_b = sha256_key("key-b");

        let g1 = ctrl.acquire(key_a).await.expect("first slot for A");
        // Second concurrent request for A rejected immediately when queue is 0.
        assert_eq!(
            ctrl.acquire(key_a).await.unwrap_err(),
            AdmissionRejection::ConcurrencyLimit {
                retry_after_secs: 1
            }
        );
        // Key B is completely unaffected by key A saturation.
        let g_b = ctrl.acquire(key_b).await.expect("first slot for B");
        drop(g_b);

        // Dropping A's guard frees the slot immediately.
        drop(g1);
        let _g2 = ctrl.acquire(key_a).await.expect("slot freed for A");
    }

    #[tokio::test]
    async fn enforces_token_bucket_burst_and_refill() {
        let ctrl = AdmissionController::new(AdmissionConfig {
            max_concurrent_per_key: 10,
            rps_per_key: 20.0,
            burst_per_key: 2,
            max_wait_queue_per_key: 0,
            queue_timeout: Duration::from_millis(5),
            max_tracked_keys: 16,
        });
        let key = sha256_key("key-rate");

        // Burst of 2 succeeds immediately.
        let _ = ctrl.acquire(key).await.expect("burst 1");
        let _ = ctrl.acquire(key).await.expect("burst 2");

        // 3rd immediate call is rate-limited with Retry-After >= 1.
        let err = ctrl.acquire(key).await.unwrap_err();
        assert!(matches!(err, AdmissionRejection::RateLimited { .. }));
        assert!(err.retry_after_secs() >= 1);

        // After 60ms at 20 RPS (> 1 token refilled), the next request succeeds.
        tokio::time::sleep(Duration::from_millis(60)).await;
        let _ = ctrl.acquire(key).await.expect("refilled token");
    }

    #[tokio::test]
    async fn bounded_wait_queue_admits_queued_waiter_and_rejects_overflow() {
        let ctrl = AdmissionController::new(AdmissionConfig {
            max_concurrent_per_key: 1,
            rps_per_key: 0.0,
            burst_per_key: 1,
            max_wait_queue_per_key: 1,
            queue_timeout: Duration::from_millis(300),
            max_tracked_keys: 16,
        });
        let key = sha256_key("key-queue");
        let held = ctrl.acquire(key).await.expect("active slot");

        // Start 1 queued waiter (fills max_wait_queue_per_key = 1).
        let ctrl_waiter = ctrl.clone();
        let waiter_task = tokio::spawn(async move { ctrl_waiter.acquire(key).await });

        // Give the waiter a moment to enter the queue.
        tokio::time::sleep(Duration::from_millis(25)).await;

        // A 3rd request overflows the bounded wait queue and gets immediate QueueFull.
        assert_eq!(
            ctrl.acquire(key).await.unwrap_err(),
            AdmissionRejection::QueueFull {
                retry_after_secs: 1
            }
        );

        // Releasing `held` wakes the queued waiter cleanly.
        drop(held);
        let queued_guard = waiter_task
            .await
            .unwrap()
            .expect("queued request should acquire once active completes");
        drop(queued_guard);
    }

    #[tokio::test]
    async fn middleware_returns_429_with_retry_after_header() {
        let ctrl = AdmissionController::new(AdmissionConfig {
            max_concurrent_per_key: 10,
            rps_per_key: 1.0,
            burst_per_key: 1,
            max_wait_queue_per_key: 0,
            queue_timeout: Duration::from_millis(5),
            max_tracked_keys: 16,
        });
        let app = Router::new()
            .route("/v1/models", get(|| async { "ok" }))
            .route("/health", get(|| async { "ok" }))
            .layer(axum::middleware::from_fn_with_state(
                ctrl,
                enforce_admission,
            ));

        let req1 = axum::http::Request::get("/v1/models")
            .header(header::AUTHORIZATION, "Bearer sk-1")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.clone().oneshot(req1).await.unwrap().status(),
            StatusCode::OK
        );

        let req2 = axum::http::Request::get("/v1/models")
            .header(header::AUTHORIZATION, "Bearer sk-1")
            .body(Body::empty())
            .unwrap();
        let resp2 = app.clone().oneshot(req2).await.unwrap();
        assert_eq!(resp2.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(resp2.headers().contains_key(header::RETRY_AFTER));

        // Health endpoint bypasses admission limiting.
        let health = axum::http::Request::get("/health")
            .body(Body::empty())
            .unwrap();
        assert_eq!(app.oneshot(health).await.unwrap().status(), StatusCode::OK);
    }
}
