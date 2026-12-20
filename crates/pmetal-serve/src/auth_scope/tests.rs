use axum::http::Method;

use super::*;

#[test]
fn scope_bitflags_and_admin_implication() {
    let rw = ApiKeyScope::INFERENCE | ApiKeyScope::READ;
    assert!(rw.satisfies(ApiKeyScope::INFERENCE));
    assert!(rw.satisfies(ApiKeyScope::READ));
    assert!(!rw.satisfies(ApiKeyScope::SWITCH));
    assert!(!rw.satisfies(ApiKeyScope::ADMIN));
    assert_eq!(rw.to_string(), "inference,read");

    let admin = ApiKeyScope::ADMIN;
    assert!(admin.satisfies(ApiKeyScope::INFERENCE));
    assert!(admin.satisfies(ApiKeyScope::READ));
    assert!(admin.satisfies(ApiKeyScope::SWITCH));
    assert!(admin.satisfies(ApiKeyScope::ADMIN));

    assert_eq!(
        ApiKeyScope::parse_list("inference, read, switch").unwrap(),
        ApiKeyScope::STANDARD
    );
    assert!(ApiKeyScope::parse_list("bogus").is_err());
    assert!(ApiKeyScope::parse_list("  , ").is_err());
}

#[test]
fn parses_line_based_and_json_keys_formats() {
    let line_content = "\
        # comment line\n\
        \n\
        sk-reader:read\n\
        sk:with:colon:inference,read\n\
        sk-boss:admin\n\
    ";
    let entries = parse_keys_file_content(line_content).unwrap();
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].scopes, ApiKeyScope::READ);
    assert_eq!(entries[1].hash, sha256_key("sk:with:colon"));
    assert_eq!(
        entries[1].scopes,
        ApiKeyScope::INFERENCE | ApiKeyScope::READ
    );
    assert_eq!(entries[2].scopes, ApiKeyScope::ADMIN);

    let json_array = r#"[
        {"id": "svc-infer", "key": "sk-infer-1", "scopes": ["inference"]},
        {"id": "svc-switch", "key": "sk-switch-1", "scopes": "read,switch"}
    ]"#;
    let json_entries = parse_keys_file_content(json_array).unwrap();
    assert_eq!(json_entries.len(), 2);
    assert_eq!(json_entries[0].id.as_deref(), Some("svc-infer"));
    assert_eq!(json_entries[0].scopes, ApiKeyScope::INFERENCE);
    assert_eq!(
        json_entries[1].scopes,
        ApiKeyScope::READ | ApiKeyScope::SWITCH
    );

    let json_wrapped = r#"{"keys": [{"key": "sk-a", "scopes": ["admin"]}]}"#;
    let wrapped = parse_keys_file_content(json_wrapped).unwrap();
    assert_eq!(wrapped.len(), 1);
    assert_eq!(wrapped[0].scopes, ApiKeyScope::ADMIN);

    let json_map = r#"{"sk-m1": ["read"], "sk-m2": "inference,switch"}"#;
    let mapped = parse_keys_file_content(json_map).unwrap();
    assert_eq!(mapped.len(), 2);

    // Malformed line rejected.
    assert!(parse_keys_file_content("missing-colon-line").is_err());
    assert!(parse_keys_file_content(":read").is_err());
}

#[cfg(unix)]
#[test]
fn keys_file_enforces_chmod_600_and_hot_reloads_atomically() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("keys.txt");
    std::fs::write(&file, "sk-v1:read\n").unwrap();

    // World/group-readable permissions MUST be rejected.
    for bad_mode in [0o644, 0o640, 0o604, 0o660, 0o666] {
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(bad_mode)).unwrap();
        let err = load_keys_file(&file).unwrap_err();
        assert!(
            err.contains("chmod 600"),
            "mode {bad_mode:04o} should mention chmod 600: {err}"
        );
    }

    // Fail-closed when constructing store against overly permissive file.
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
    let (bad_store, err) = ApiKeyStore::from_parts(&[], &[], Some(file.clone()));
    assert!(err.is_some());
    assert!(bad_store.is_auth_enabled());
    assert!(bad_store.authenticate("sk-v1").is_none());

    // `chmod 600` loads cleanly.
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
    let (store, err) = ApiKeyStore::from_parts(&[], &[], Some(file.clone()));
    assert!(err.is_none(), "{err:?}");
    assert_eq!(
        store.authenticate("sk-v1").unwrap().scopes,
        ApiKeyScope::READ
    );
    assert!(store.authenticate("sk-v2").is_none());

    // Hot-reload atomically swaps in updated keys.
    std::fs::write(&file, "sk-v2:inference,switch\n").unwrap();
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(store.reload().unwrap(), 1);
    assert!(store.authenticate("sk-v1").is_none());
    assert_eq!(
        store.authenticate("sk-v2").unwrap().scopes,
        ApiKeyScope::INFERENCE | ApiKeyScope::SWITCH
    );

    // Failed reload (e.g. accidental chmod 644 or syntax error) keeps previous valid snapshot.
    std::fs::write(&file, "broken-line-no-colon").unwrap();
    assert!(store.reload().is_err());
    assert!(store.authenticate("sk-v2").is_some());
}

#[test]
fn hmac_cache_salt_isolates_tenants_even_with_matching_client_headers() {
    let secret = random_hmac_secret();
    let tenant_a = sha256_key("sk-tenant-a");
    let tenant_b = sha256_key("sk-tenant-b");

    // Disabled per-key salting + no header -> unsalted 0.
    assert_eq!(derive_cache_salt(&secret, &tenant_a, None, false), 0);
    assert_eq!(derive_cache_salt(&secret, &tenant_a, Some("  "), false), 0);

    // Per-key salting enabled -> distinct non-zero deterministic salts per tenant.
    let salt_a1 = derive_cache_salt(&secret, &tenant_a, None, true);
    let salt_a2 = derive_cache_salt(&secret, &tenant_a, None, true);
    let salt_b = derive_cache_salt(&secret, &tenant_b, None, true);
    assert_ne!(salt_a1, 0);
    assert_eq!(salt_a1, salt_a2);
    assert_ne!(salt_a1, salt_b);

    // Identical `x-cache-salt` header sent by two different tenants MUST still isolate!
    let salt_a_hdr = derive_cache_salt(&secret, &tenant_a, Some("shared-label"), false);
    let salt_b_hdr = derive_cache_salt(&secret, &tenant_b, Some("shared-label"), false);
    assert_ne!(salt_a_hdr, 0);
    assert_ne!(salt_b_hdr, 0);
    assert_ne!(salt_a_hdr, salt_b_hdr);

    // Same tenant with two different `x-cache-salt` headers isolates sessions.
    let salt_a_hdr2 = derive_cache_salt(&secret, &tenant_a, Some("other-label"), false);
    assert_ne!(salt_a_hdr, salt_a_hdr2);
}

#[test]
fn route_scope_classification_covers_all_surface_groups() {
    assert_eq!(required_scope(&Method::GET, "/health"), ApiKeyScope::NONE);
    assert_eq!(
        required_scope(&Method::OPTIONS, "/v1/chat/completions"),
        ApiKeyScope::NONE
    );
    assert_eq!(
        required_scope(&Method::GET, "/v1/models"),
        ApiKeyScope::READ
    );
    assert_eq!(required_scope(&Method::GET, "/metrics"), ApiKeyScope::READ);
    assert_eq!(
        required_scope(&Method::POST, "/v1/chat/completions"),
        ApiKeyScope::INFERENCE
    );
    assert_eq!(
        required_scope(&Method::GET, "/v1/responses"),
        ApiKeyScope::INFERENCE
    );
    assert_eq!(
        required_scope(&Method::DELETE, "/v1/models/qwen3"),
        ApiKeyScope::SWITCH
    );
    assert_eq!(
        required_scope(&Method::POST, "/v1/prompt_cache/flush"),
        ApiKeyScope::ADMIN
    );
    assert_eq!(
        required_scope(&Method::POST, "/v1/adapters"),
        ApiKeyScope::ADMIN
    );
    assert_eq!(
        required_scope(&Method::DELETE, "/v1/adapters/sql"),
        ApiKeyScope::ADMIN
    );
    assert_eq!(
        required_scope(&Method::POST, "/api/pull"),
        ApiKeyScope::ADMIN
    );
}
