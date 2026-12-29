//! Integration tests for the embedded zero-dependency `/admin` control plane.

mod support;

use axum::http::{Method, StatusCode, header};
use pmetal_serve::admin_ui::{ADMIN_CSP, API_KEY_PLACEHOLDER};
use pmetal_serve::auth_scope::{ApiKeyScope, required_scope};
use pmetal_serve::models::ServedModels;
use pmetal_serve::server::{ServeConfig, build_router_for};
use serde_json::Value;
use support::*;

const SYNTH_ADMIN_KEY: &str = "pmetal-test-admin-key-9f3c"; // gitleaks:allow
const SYNTH_INFER_KEY: &str = "pmetal-test-infer-key-4b7a"; // gitleaks:allow

fn loopback_router(config: &ServeConfig) -> axum::Router {
    build_router_for(ServedModels::default(), config)
}

#[cfg(unix)]
fn write_scoped_keys_file() -> (tempfile::TempDir, std::path::PathBuf) {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("keys.txt");
    let content = format!(
        "{SYNTH_INFER_KEY}:inference\n\
         {SYNTH_ADMIN_KEY}:admin\n"
    ); // gitleaks:allow
    std::fs::write(&path, content).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    (dir, path)
}

#[test]
fn admin_routes_are_classified_as_admin_scope() {
    assert_eq!(required_scope(&Method::GET, "/admin"), ApiKeyScope::NONE);
    assert_eq!(required_scope(&Method::GET, "/admin/"), ApiKeyScope::NONE);
    assert_eq!(
        required_scope(&Method::GET, "/admin/api/overview"),
        ApiKeyScope::ADMIN
    );
}

#[tokio::test]
async fn admin_html_serves_strict_headers_and_zero_external_assets_or_inner_html() {
    let cfg = ServeConfig::builder().host("127.0.0.1").port(8080).build();
    let router = loopback_router(&cfg);

    let reply = get(&router, "/admin").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(
        reply
            .headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(
        reply
            .headers
            .get(header::CONTENT_SECURITY_POLICY)
            .and_then(|v| v.to_str().ok()),
        Some(ADMIN_CSP)
    );
    assert_eq!(
        reply
            .headers
            .get(header::X_FRAME_OPTIONS)
            .and_then(|v| v.to_str().ok()),
        Some("DENY")
    );
    assert_eq!(
        reply
            .headers
            .get(header::X_CONTENT_TYPE_OPTIONS)
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    assert_eq!(
        reply
            .headers
            .get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );

    let html = reply.text();
    assert!(html.contains("PMetal Control Plane"));
    assert!(html.contains("/admin/api/overview"));
    assert!(html.contains("/v1/prompt_cache/flush"));
    assert!(
        !html.contains("http://") && !html.contains("https://"),
        "admin.html must not contain external http(s) links"
    );
    assert!(
        !html.contains(".innerHTML") && !html.contains("innerHTML"),
        "admin.html must never use innerHTML"
    );
    assert!(
        !html.contains("localStorage") && !html.contains("sessionStorage"),
        "admin.html must never persist admin keys in browser storage"
    );

    // Trailing slash alias carries the same strict headers.
    let slash_reply = get(&router, "/admin/").await;
    assert_eq!(slash_reply.status, StatusCode::OK);
    assert_eq!(
        slash_reply
            .headers
            .get(header::X_FRAME_OPTIONS)
            .and_then(|v| v.to_str().ok()),
        Some("DENY")
    );
}

#[tokio::test]
async fn admin_unauthenticated_guards_block_remote_and_cross_site_requests() {
    // Non-loopback unauthenticated listener serves the static /admin shell so
    // browsers can enter an admin key, while strictly refusing /admin/api/overview.
    let remote_cfg = ServeConfig::builder().host("0.0.0.0").port(8080).build();
    let remote_router = loopback_router(&remote_cfg);
    assert_eq!(get(&remote_router, "/admin").await.status, StatusCode::OK);
    assert_eq!(
        get(&remote_router, "/admin/api/overview").await.status,
        StatusCode::UNAUTHORIZED
    );

    // Loopback DNS-rebinding Host and cross-origin requests are blocked.
    let local_cfg = ServeConfig::builder().host("127.0.0.1").port(8080).build();
    let local_router = loopback_router(&local_cfg);
    assert_eq!(
        get_with_headers(&local_router, "/admin", &[("host", "evil.example")])
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        get_with_headers(
            &local_router,
            "/admin/api/overview",
            &[("origin", "https://evil.example")],
        )
        .await
        .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        get_with_headers(
            &local_router,
            "/admin/api/overview",
            &[("sec-fetch-site", "cross-site")],
        )
        .await
        .status,
        StatusCode::UNAUTHORIZED
    );
}

#[cfg(unix)]
#[tokio::test]
async fn admin_scoped_auth_enforces_401_403_200_and_never_leaks_secrets() {
    let (_dir, keys_path) = write_scoped_keys_file();
    let cfg = ServeConfig::builder()
        .host("127.0.0.1")
        .port(8080)
        .api_keys_file(keys_path)
        .cluster_secret("pmetal-test-cluster-secret-77e1") // gitleaks:allow
        .build();
    let router = loopback_router(&cfg);

    let infer_header = format!("Bearer {SYNTH_INFER_KEY}");
    let admin_header = format!("Bearer {SYNTH_ADMIN_KEY}");

    // Static /admin HTML shell renders publicly so browsers can enter an admin key.
    assert_eq!(get(&router, "/admin").await.status, StatusCode::OK);
    assert_eq!(get(&router, "/admin/").await.status, StatusCode::OK);

    for path in ["/admin/api/overview"] {
        // Missing key -> 401
        let unauth = get(&router, path).await;
        assert_eq!(unauth.status, StatusCode::UNAUTHORIZED, "path={path}");

        // Inference-only key -> 403
        let forbidden =
            get_with_headers(&router, path, &[("authorization", infer_header.as_str())]).await;
        assert_eq!(forbidden.status, StatusCode::FORBIDDEN, "path={path}");

        // Admin key -> 200
        let ok = get_with_headers(&router, path, &[("authorization", admin_header.as_str())]).await;
        assert_eq!(ok.status, StatusCode::OK, "path={path}");
    }

    // Validate JSON schema and assert zero secret leakage in /admin/api/overview.
    let overview_reply = get_with_headers(
        &router,
        "/admin/api/overview",
        &[("authorization", admin_header.as_str())],
    )
    .await;
    assert_eq!(overview_reply.status, StatusCode::OK);
    let raw_body = overview_reply.text();

    assert!(
        !raw_body.contains(SYNTH_ADMIN_KEY),
        "admin key leaked into /admin/api/overview"
    );
    assert!(
        !raw_body.contains(SYNTH_INFER_KEY),
        "inference key leaked into /admin/api/overview"
    );
    assert!(
        !raw_body.contains("pmetal-test-cluster-secret-77e1"), // gitleaks:allow
        "cluster secret leaked into /admin/api/overview"
    );

    let json: Value = overview_reply.json();
    assert_eq!(json["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(json["auth_enabled"], true);
    assert!(json["hardware"]["chip_name"].is_string());
    assert!(json["memory"]["phys_footprint_bytes"].is_u64());
    assert!(json["memory"]["peak_footprint_bytes"].is_u64());
    assert!(json["memory"]["working_set_bytes"].is_u64());
    assert!(json["workers"].is_array());
    assert!(json["adapters"].is_array());
    assert!(json["telemetry"]["total_requests"].is_u64());
    assert!(json["telemetry"]["active_slots"].is_u64());
    assert!(json["telemetry"]["prefix_cache"]["ram_blocks"].is_u64());
    assert!(json["telemetry"]["prefix_cache"]["ssd_promoted_blocks"].is_u64());
    assert!(json["cluster"]["local_peer"].is_string());
    assert!(json["cluster"]["peers"].is_array());

    let snippets = json["client_snippets"].as_array().unwrap();
    let ids: Vec<&str> = snippets.iter().filter_map(|s| s["id"].as_str()).collect();
    assert_eq!(
        ids,
        vec!["claude-code", "cursor", "codex", "aider", "openclaw"]
    );
    assert!(
        snippets.iter().any(|s| {
            s["snippet"]
                .as_str()
                .is_some_and(|text| text.contains(API_KEY_PLACEHOLDER))
        }),
        "authenticated snippets must use placeholder key"
    );
}
