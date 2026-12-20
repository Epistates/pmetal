use super::*;

fn opts(mode: SetupMode, include_mcp: bool, key: Option<&str>) -> SetupOptions {
    SetupOptions {
        mode,
        url: "http://127.0.0.1:8080".to_string(),
        model: "Qwen/Qwen3-0.6B".to_string(),
        include_mcp,
        api_key_env: "PMETAL_API_KEY".to_string(),
        api_key_value: key.map(str::to_string),
    }
}

#[test]
fn all_seven_agents_merge_check_idempotency_and_uninstall() {
    for &agent in Agent::ALL {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = agent.config_path(dir.path());
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("mkdir");
        }
        // Seed unrelated user configuration.
        let seed = match agent {
            Agent::Codex => "[profiles.work]\nmodel = \"o3\"\n",
            Agent::Aider => "dark-mode: true\n",
            Agent::Continue => {
                r#"{"models":[{"title":"Other","provider":"openai","model":"gpt-4"}]}"#
            }
            _ => r#"{"existingKey":"keep-me","mcpServers":{"other":{"command":"echo"}}}"#,
        };
        std::fs::write(&path, seed).expect("seed");

        // Check before apply is false.
        let before = run_agent_op(dir.path(), agent, &opts(SetupMode::Check, true, None))
            .expect("check before");
        assert!(!before.configured, "{agent:?}");

        // Dry-run redacts secrets and does not modify disk.
        let dry = run_agent_op(
            dir.path(),
            agent,
            &opts(SetupMode::DryRun, true, Some("sk-super-secret-value")),
        )
        .expect("dry run");
        assert!(
            !dry.preview.contains("sk-super-secret-value"),
            "secret leaked in dry-run preview for {agent:?}: {}",
            dry.preview
        );
        assert_eq!(std::fs::read_to_string(&path).expect("read"), seed);

        // Apply writes file with 0600 permissions.
        let applied = run_agent_op(
            dir.path(),
            agent,
            &opts(SetupMode::Apply, true, Some("sk-super-secret-value")),
        )
        .expect("apply");
        assert!(applied.changed && applied.configured, "{agent:?}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).expect("meta").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "expected 0600 for {agent:?}, got {mode:o}");
        }

        // Second apply is idempotent.
        let again = run_agent_op(
            dir.path(),
            agent,
            &opts(SetupMode::Apply, true, Some("sk-super-secret-value")),
        )
        .expect("apply again");
        assert!(!again.changed, "{agent:?} should be idempotent");

        // Check after apply is true.
        let after = run_agent_op(dir.path(), agent, &opts(SetupMode::Check, true, None))
            .expect("check after");
        assert!(after.configured, "{agent:?}");

        // Uninstall removes only PMetal entries and preserves unrelated settings.
        let removed = run_agent_op(dir.path(), agent, &opts(SetupMode::Uninstall, true, None))
            .expect("uninstall");
        assert!(removed.changed && !removed.configured, "{agent:?}");
        let remaining = std::fs::read_to_string(&path).expect("read after uninstall");
        match agent {
            Agent::Codex => {
                assert!(remaining.contains("[profiles.work]"));
                assert!(!remaining.contains("pmetal"));
            }
            Agent::Aider => {
                assert!(remaining.contains("dark-mode: true"));
                assert!(!remaining.contains("pmetal"));
            }
            Agent::Continue => {
                assert!(remaining.contains("\"Other\""));
                assert!(!remaining.contains("PMetal (local)"));
            }
            _ => {
                assert!(remaining.contains("\"existingKey\": \"keep-me\""));
                assert!(remaining.contains("\"other\""));
                assert!(!remaining.contains("\"pmetal\""));
            }
        }
    }
}

#[test]
fn no_mcp_omits_mcp_entries() {
    let dir = tempfile::tempdir().expect("tempdir");
    for &agent in Agent::ALL {
        let dry = run_agent_op(dir.path(), agent, &opts(SetupMode::DryRun, false, None))
            .expect("dry run no-mcp");
        assert!(
            !dry.preview.contains("[\"mcp\"]") && !dry.preview.contains("mcp_servers.pmetal"),
            "unexpected MCP entry for {agent:?}: {}",
            dry.preview
        );
    }
}

#[test]
fn rejects_invalid_url_and_corrupt_json() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bad = SetupOptions {
        mode: SetupMode::DryRun,
        url: "ftp://127.0.0.1:8080".to_string(),
        model: "m".to_string(),
        include_mcp: true,
        api_key_env: "PMETAL_API_KEY".to_string(),
        api_key_value: None,
    };
    assert!(run_agent_op(dir.path(), Agent::ClaudeCode, &bad).is_err());

    let path = Agent::Cursor.config_path(dir.path());
    std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    std::fs::write(&path, "{not json").expect("write");
    assert!(
        run_agent_op(
            dir.path(),
            Agent::Cursor,
            &opts(SetupMode::Apply, true, None)
        )
        .is_err()
    );
}

#[test]
fn dry_run_redacts_previously_saved_and_sibling_secrets_and_codex_never_writes_key() {
    let secret = "sk-persisted-secret-987";
    let sibling = "sk-sibling-provider-456";
    for &agent in Agent::ALL {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = agent.config_path(dir.path());
        std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        let seed = match agent {
            Agent::Codex => format!("[profiles.work]\napi_key = \"{sibling}\"\n"),
            Agent::Aider => format!("openai-api-key: {sibling}\n"),
            Agent::Continue => format!(
                r#"{{"models":[{{"title":"Other","provider":"openai","apiKey":"{sibling}"}}]}}"#
            ),
            Agent::OpenCode => {
                format!(r#"{{"provider":{{"other":{{"options":{{"apiKey":"{sibling}"}}}}}}}}"#)
            }
            _ => format!(r#"{{"env":{{"OTHER_API_KEY":"{sibling}"}}}}"#),
        };
        std::fs::write(&path, &seed).expect("seed");

        // Apply with a PMetal API key.
        run_agent_op(
            dir.path(),
            agent,
            &opts(SetupMode::Apply, true, Some(secret)),
        )
        .expect("apply");

        // Codex must never persist the plaintext secret on disk (even commented).
        if agent == Agent::Codex {
            let on_disk = std::fs::read_to_string(&path).expect("read codex");
            assert!(
                !on_disk.contains(secret),
                "codex persisted plaintext secret: {on_disk}"
            );
        }

        // Re-running dry-run with api_key_value = None must redact BOTH secrets.
        let dry =
            run_agent_op(dir.path(), agent, &opts(SetupMode::DryRun, true, None)).expect("dry run");
        assert!(
            !dry.preview.contains(secret),
            "stored secret leaked in dry-run for {agent:?}: {}",
            dry.preview
        );
        assert!(
            !dry.preview.contains(sibling),
            "sibling secret leaked in dry-run for {agent:?}: {}",
            dry.preview
        );
        assert!(
            dry.preview.contains("<redacted>"),
            "expected redaction marker for {agent:?}: {}",
            dry.preview
        );
    }

    // Reject control characters (e.g. newline injection into Aider YAML).
    let dir = tempfile::tempdir().expect("tempdir");
    let injected = SetupOptions {
        mode: SetupMode::Apply,
        url: "http://127.0.0.1:8080".to_string(),
        model: "m".to_string(),
        include_mcp: true,
        api_key_env: "PMETAL_API_KEY".to_string(),
        api_key_value: Some("sk-good\nauto-commits: true".to_string()),
    };
    assert!(run_agent_op(dir.path(), Agent::Aider, &injected).is_err());
}
