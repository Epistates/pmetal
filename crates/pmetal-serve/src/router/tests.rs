use std::net::Ipv4Addr;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{Value, json};

use crate::server::ServeConfig;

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

#[test]
fn subprocess_model_path_containment_enforces_allowed_roots() {
    use super::subprocess::validate_model_path_allowed;
    let allowed_dir = tempfile::tempdir().unwrap();
    let outside_dir = tempfile::tempdir().unwrap();
    let inside_model = allowed_dir.path().join("model-a");
    let outside_model = outside_dir.path().join("model-b");
    std::fs::create_dir_all(&inside_model).unwrap();
    std::fs::create_dir_all(&outside_model).unwrap();

    let roots = [allowed_dir.path().to_path_buf()];
    assert!(validate_model_path_allowed("mlx-community/Qwen3-0.6B-4bit", Some(&roots)).is_ok());
    assert!(validate_model_path_allowed(inside_model.to_str().unwrap(), Some(&roots)).is_ok());
    assert!(validate_model_path_allowed(outside_model.to_str().unwrap(), Some(&roots)).is_err());
    assert!(validate_model_path_allowed(inside_model.to_str().unwrap(), Some(&[])).is_err());
}
