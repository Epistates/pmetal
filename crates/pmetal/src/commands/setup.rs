//! `pmetal setup`: configure external coding agents to talk to a local PMetal server.
//!
//! Supported agents:
//! - `claude-code` (`~/.claude.json`)
//! - `codex` (`~/.codex/config.toml`)
//! - `cursor` (`~/.cursor/mcp.json`)
//! - `opencode` (`~/.config/opencode/opencode.json`)
//! - `continue` (`~/.continue/config.json`)
//! - `aider` (`~/.aider.conf.yml`)
//! - `cline` (`~/.cline/data/settings/cline_mcp_settings.json`)
//!
//! All writes are ownership-preserving, atomic (temp file + fsync + rename),
//! and restricted to mode `0o600` on Unix. Secrets are always redacted in
//! `--dry-run` output.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

const DEFAULT_URL: &str = "http://127.0.0.1:8080";
const DEFAULT_MODEL: &str = "default";
const DEFAULT_API_KEY_ENV: &str = "PMETAL_API_KEY";
const MANAGED_BEGIN: &str = "# BEGIN pmetal";
const MANAGED_END: &str = "# END pmetal";

/// CLI arguments for `pmetal setup`.
#[derive(clap::Args, Debug, Clone)]
pub struct SetupArgs {
    /// Target coding agent (`claude-code`, `codex`, `cursor`, `opencode`, `continue`, `aider`, `cline`).
    #[arg(value_name = "AGENT")]
    pub agent: Option<String>,

    /// List all supported agents and their configuration status.
    #[arg(long)]
    pub list: bool,

    /// Write changes to the agent's configuration file (atomic, mode 0600).
    #[arg(long, conflicts_with_all = ["dry_run", "check", "uninstall"])]
    pub apply: bool,

    /// Preview planned changes without writing files (secrets redacted).
    #[arg(long, conflicts_with_all = ["apply", "check", "uninstall"])]
    pub dry_run: bool,

    /// Check whether PMetal is currently configured for the agent (exit 1 if missing/out of date).
    #[arg(long, conflicts_with_all = ["apply", "dry_run", "uninstall"])]
    pub check: bool,

    /// Remove only PMetal-owned entries while preserving unrelated settings.
    #[arg(long, conflicts_with_all = ["apply", "dry_run", "check"])]
    pub uninstall: bool,

    /// Skip configuring the PMetal MCP server entry.
    #[arg(long)]
    pub no_mcp: bool,

    /// Base URL of the PMetal server.
    #[arg(long, default_value = DEFAULT_URL)]
    pub url: String,

    /// Default model name advertised to the agent.
    #[arg(long, default_value = DEFAULT_MODEL)]
    pub model: String,

    /// Environment variable holding the optional PMetal API key (value is never echoed).
    #[arg(long, default_value = DEFAULT_API_KEY_ENV)]
    pub api_key_env: String,
}

/// Supported coding agents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Agent {
    ClaudeCode,
    Codex,
    Cursor,
    OpenCode,
    Continue,
    Aider,
    Cline,
}

impl Agent {
    pub const ALL: &'static [Agent] = &[
        Agent::ClaudeCode,
        Agent::Codex,
        Agent::Cursor,
        Agent::OpenCode,
        Agent::Continue,
        Agent::Aider,
        Agent::Cline,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Agent::ClaudeCode => "claude-code",
            Agent::Codex => "codex",
            Agent::Cursor => "cursor",
            Agent::OpenCode => "opencode",
            Agent::Continue => "continue",
            Agent::Aider => "aider",
            Agent::Cline => "cline",
        }
    }

    pub fn parse(raw: &str) -> anyhow::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "claude-code" | "claude" => Ok(Agent::ClaudeCode),
            "codex" => Ok(Agent::Codex),
            "cursor" => Ok(Agent::Cursor),
            "opencode" => Ok(Agent::OpenCode),
            "continue" | "continue-dev" => Ok(Agent::Continue),
            "aider" => Ok(Agent::Aider),
            "cline" => Ok(Agent::Cline),
            other => anyhow::bail!(
                "unknown agent `{other}`; expected one of: {}",
                Self::ALL
                    .iter()
                    .map(|a| a.id())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }

    pub fn config_path(self, home: &Path) -> PathBuf {
        match self {
            Agent::ClaudeCode => home.join(".claude.json"),
            Agent::Codex => home.join(".codex").join("config.toml"),
            Agent::Cursor => home.join(".cursor").join("mcp.json"),
            Agent::OpenCode => home.join(".config").join("opencode").join("opencode.json"),
            Agent::Continue => home.join(".continue").join("config.json"),
            Agent::Aider => home.join(".aider.conf.yml"),
            Agent::Cline => home
                .join(".cline")
                .join("data")
                .join("settings")
                .join("cline_mcp_settings.json"),
        }
    }

    pub fn notes(self) -> &'static str {
        match self {
            Agent::ClaudeCode => {
                "Configures Anthropic-compatible base URL env and optional MCP server."
            }
            Agent::Codex => "Adds a managed `[model_providers.pmetal]` (and optional MCP) block.",
            Agent::Cursor => {
                "Configures MCP server; set Cursor's OpenAI Base URL in UI settings if desired."
            }
            Agent::OpenCode => {
                "Configures OpenAI-compatible `provider.pmetal` and optional `mcp.pmetal`."
            }
            Agent::Continue => "Adds a `PMetal` model entry and optional MCP server entry.",
            Agent::Aider => "Adds a managed block setting `openai-api-base` and `model`.",
            Agent::Cline => "Configures `mcpServers.pmetal` in Cline MCP settings.",
        }
    }
}

/// Operation mode for `run_agent_op`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupMode {
    Apply,
    DryRun,
    Check,
    Uninstall,
}

/// Options controlling a setup merge or uninstall.
#[derive(Debug, Clone)]
pub struct SetupOptions {
    pub mode: SetupMode,
    pub url: String,
    pub model: String,
    pub include_mcp: bool,
    pub api_key_env: String,
    pub api_key_value: Option<String>,
}

/// Result of running a setup operation on one agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetupReport {
    pub agent: Agent,
    pub path: PathBuf,
    pub configured: bool,
    pub changed: bool,
    pub preview: String,
}

/// Entry point called by `main.rs`.
pub(crate) fn run_setup(args: SetupArgs) -> anyhow::Result<()> {
    let home = dirs::home_dir()
        .ok_or_else(|| anyhow::anyhow!("cannot determine HOME directory for agent setup"))?;

    if args.list {
        println!("Supported coding agents:");
        for &agent in Agent::ALL {
            let path = agent.config_path(&home);
            let status = if path.exists() {
                match is_agent_configured(agent, &path) {
                    Ok(true) => "configured",
                    Ok(false) => "present (not configured)",
                    Err(_) => "present (invalid config)",
                }
            } else {
                "not found"
            };
            println!("  {:<12} [{:<24}] {}", agent.id(), status, path.display());
            println!("               {}", agent.notes());
        }
        return Ok(());
    }

    let raw_agent = args.agent.as_deref().ok_or_else(|| {
        anyhow::anyhow!("missing agent name (pass an agent or use `pmetal setup --list`)")
    })?;
    let agent = Agent::parse(raw_agent)?;
    let mode = if args.apply {
        SetupMode::Apply
    } else if args.check {
        SetupMode::Check
    } else if args.uninstall {
        SetupMode::Uninstall
    } else {
        SetupMode::DryRun
    };
    let api_key_value = (!args.api_key_env.trim().is_empty())
        .then(|| std::env::var(args.api_key_env.trim()).ok())
        .flatten()
        .filter(|s| !s.trim().is_empty());

    let opts = SetupOptions {
        mode,
        url: args.url,
        model: args.model,
        include_mcp: !args.no_mcp,
        api_key_env: args.api_key_env,
        api_key_value,
    };

    let report = run_agent_op(&home, agent, &opts)?;
    match mode {
        SetupMode::DryRun => {
            println!("Dry run for {} ({}):", agent.id(), report.path.display());
            println!("{}", report.preview);
            if !args.dry_run {
                println!("No files were modified. Pass --apply to write this configuration.");
            }
        }
        SetupMode::Apply => {
            println!(
                "{} {} ({}, mode 0600).",
                if report.changed {
                    "Configured"
                } else {
                    "Already configured"
                },
                agent.id(),
                report.path.display()
            );
        }
        SetupMode::Check => {
            if report.configured {
                println!(
                    "[OK] {} is configured ({}).",
                    agent.id(),
                    report.path.display()
                );
            } else {
                println!(
                    "[MISSING] {} is not configured ({}).",
                    agent.id(),
                    report.path.display()
                );
                anyhow::bail!("agent `{}` is not configured for PMetal", agent.id());
            }
        }
        SetupMode::Uninstall => {
            if report.changed {
                println!(
                    "Removed PMetal entries from {} ({}).",
                    agent.id(),
                    report.path.display()
                );
            } else {
                println!(
                    "No PMetal entries found for {} ({}).",
                    agent.id(),
                    report.path.display()
                );
            }
        }
    }
    Ok(())
}

fn validate_setup_options(opts: &SetupOptions) -> anyhow::Result<(String, String, String)> {
    let url = opts.url.trim().trim_end_matches('/').to_string();
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        anyhow::bail!("invalid --url `{url}`: must start with http:// or https://");
    }
    if url
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || c == '"' || c == '\'')
    {
        anyhow::bail!(
            "invalid --url `{url}`: contains disallowed whitespace, quote, or control characters"
        );
    }
    let model = opts.model.trim().to_string();
    if model.is_empty()
        || model
            .chars()
            .any(|c| c.is_control() || c == '"' || c == '\'' || c == '\\')
    {
        anyhow::bail!(
            "invalid --model `{model}`: must be non-empty and free of quotes/control characters"
        );
    }
    let env_name = opts.api_key_env.trim().to_string();
    if env_name.is_empty()
        || !env_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        anyhow::bail!("invalid --api-key-env `{env_name}`: expected an environment variable name");
    }
    if let Some(key) = opts.api_key_value.as_deref()
        && key.chars().any(char::is_control)
    {
        anyhow::bail!("invalid API key value: contains disallowed control characters");
    }
    Ok((url, model, env_name))
}

/// Core testable entry point operating under `home`.
pub(crate) fn run_agent_op(
    home: &Path,
    agent: Agent,
    opts: &SetupOptions,
) -> anyhow::Result<SetupReport> {
    let (url, model, env_name) = validate_setup_options(opts)?;
    let path = agent.config_path(home);
    let existing = match std::fs::read_to_string(&path) {
        Ok(s) => Some(s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(anyhow::anyhow!("failed to read {}: {e}", path.display())),
    };

    let configured_now = match existing.as_deref() {
        Some(text) => check_content_configured(agent, text)?,
        None => false,
    };

    match opts.mode {
        SetupMode::Check => Ok(SetupReport {
            agent,
            path,
            configured: configured_now,
            changed: false,
            preview: String::new(),
        }),
        SetupMode::Uninstall => {
            let Some(text) = existing.as_deref() else {
                return Ok(SetupReport {
                    agent,
                    path,
                    configured: false,
                    changed: false,
                    preview: String::new(),
                });
            };
            let updated = remove_from_content(agent, text)?;
            let changed = updated != text;
            if changed {
                atomic_write_private(&path, updated.as_bytes())?;
            }
            Ok(SetupReport {
                agent,
                path,
                configured: false,
                changed,
                preview: updated,
            })
        }
        SetupMode::Apply | SetupMode::DryRun => {
            let real_content = merge_into_content(
                agent,
                existing.as_deref(),
                &url,
                &model,
                opts.include_mcp,
                &env_name,
                opts.api_key_value.as_deref(),
            )?;
            let changed = existing.as_deref() != Some(real_content.as_str());
            let preview = if matches!(opts.mode, SetupMode::DryRun) {
                redact_preview(agent, &real_content)
            } else {
                String::new()
            };
            if matches!(opts.mode, SetupMode::Apply) && changed {
                atomic_write_private(&path, real_content.as_bytes())?;
            }
            Ok(SetupReport {
                agent,
                path,
                configured: true,
                changed,
                preview,
            })
        }
    }
}

fn is_agent_configured(agent: Agent, path: &Path) -> anyhow::Result<bool> {
    let text = std::fs::read_to_string(path)?;
    check_content_configured(agent, &text)
}

fn parse_json_object(text: Option<&str>, agent: Agent) -> anyhow::Result<Map<String, Value>> {
    match text.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(Map::new()),
        Some(raw) => {
            let v: Value = serde_json::from_str(raw)
                .map_err(|e| anyhow::anyhow!("invalid JSON in {} config: {e}", agent.id()))?;
            match v {
                Value::Object(map) => Ok(map),
                _ => anyhow::bail!("expected top-level JSON object in {} config", agent.id()),
            }
        }
    }
}

fn ensure_object_mut<'a>(map: &'a mut Map<String, Value>, key: &str) -> &'a mut Map<String, Value> {
    if !matches!(map.get(key), Some(Value::Object(_))) {
        map.insert(key.to_string(), Value::Object(Map::new()));
    }
    // We just ensured `map[key]` is `Value::Object`.
    match map.get_mut(key) {
        Some(Value::Object(inner)) => inner,
        _ => unreachable!("inserted JSON object immediately above"),
    }
}

fn mcp_stdio_entry() -> Value {
    json!({
        "command": "pmetal",
        "args": ["mcp"]
    })
}

fn merge_into_content(
    agent: Agent,
    existing: Option<&str>,
    url: &str,
    model: &str,
    include_mcp: bool,
    env_name: &str,
    api_key: Option<&str>,
) -> anyhow::Result<String> {
    let openai_base = format!("{url}/v1");
    match agent {
        Agent::ClaudeCode => {
            let mut root = parse_json_object(existing, agent)?;
            let env = ensure_object_mut(&mut root, "env");
            env.insert(
                "ANTHROPIC_BASE_URL".to_string(),
                Value::String(url.to_string()),
            );
            env.insert(
                "ANTHROPIC_MODEL".to_string(),
                Value::String(model.to_string()),
            );
            if let Some(key) = api_key {
                env.insert(
                    "ANTHROPIC_AUTH_TOKEN".to_string(),
                    Value::String(key.to_string()),
                );
            }
            if include_mcp {
                let servers = ensure_object_mut(&mut root, "mcpServers");
                servers.insert("pmetal".to_string(), mcp_stdio_entry());
            } else if let Some(Value::Object(servers)) = root.get_mut("mcpServers") {
                servers.remove("pmetal");
            }
            format_json(&root)
        }
        Agent::Cursor | Agent::Cline => {
            let mut root = parse_json_object(existing, agent)?;
            if include_mcp {
                let servers = ensure_object_mut(&mut root, "mcpServers");
                servers.insert("pmetal".to_string(), mcp_stdio_entry());
            } else if let Some(Value::Object(servers)) = root.get_mut("mcpServers") {
                servers.remove("pmetal");
            }
            format_json(&root)
        }
        Agent::OpenCode => {
            let mut root = parse_json_object(existing, agent)?;
            let providers = ensure_object_mut(&mut root, "provider");
            let mut opts_map = Map::new();
            opts_map.insert("baseURL".to_string(), Value::String(openai_base));
            if let Some(key) = api_key {
                opts_map.insert("apiKey".to_string(), Value::String(key.to_string()));
            }
            let mut models_map = Map::new();
            models_map.insert(
                model.to_string(),
                json!({ "name": format!("PMetal ({model})") }),
            );
            providers.insert(
                "pmetal".to_string(),
                json!({
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "PMetal",
                    "options": Value::Object(opts_map),
                    "models": Value::Object(models_map),
                }),
            );
            if include_mcp {
                let mcp = ensure_object_mut(&mut root, "mcp");
                mcp.insert(
                    "pmetal".to_string(),
                    json!({
                        "type": "local",
                        "command": ["pmetal", "mcp"],
                        "enabled": true,
                    }),
                );
            } else if let Some(Value::Object(mcp)) = root.get_mut("mcp") {
                mcp.remove("pmetal");
            }
            format_json(&root)
        }
        Agent::Continue => {
            let mut root = parse_json_object(existing, agent)?;
            let entry_title = "PMetal (local)".to_string();
            let mut model_obj = Map::new();
            model_obj.insert("title".to_string(), Value::String(entry_title.clone()));
            model_obj.insert("provider".to_string(), Value::String("openai".to_string()));
            model_obj.insert("model".to_string(), Value::String(model.to_string()));
            model_obj.insert("apiBase".to_string(), Value::String(openai_base));
            if let Some(key) = api_key {
                model_obj.insert("apiKey".to_string(), Value::String(key.to_string()));
            }
            let models = match root.get_mut("models") {
                Some(Value::Array(arr)) => arr,
                _ => {
                    root.insert("models".to_string(), Value::Array(Vec::new()));
                    match root.get_mut("models") {
                        Some(Value::Array(arr)) => arr,
                        _ => unreachable!("inserted JSON array immediately above"),
                    }
                }
            };
            models.retain(|m| m.get("title").and_then(Value::as_str) != Some(entry_title.as_str()));
            models.push(Value::Object(model_obj));

            if include_mcp {
                let mcp_list = match root.get_mut("mcpServers") {
                    Some(Value::Array(arr)) => arr,
                    _ => {
                        root.insert("mcpServers".to_string(), Value::Array(Vec::new()));
                        match root.get_mut("mcpServers") {
                            Some(Value::Array(arr)) => arr,
                            _ => unreachable!("inserted JSON array immediately above"),
                        }
                    }
                };
                mcp_list.retain(|s| s.get("name").and_then(Value::as_str) != Some("pmetal"));
                mcp_list.push(json!({
                    "name": "pmetal",
                    "command": "pmetal",
                    "args": ["mcp"],
                }));
            } else if let Some(Value::Array(mcp_list)) = root.get_mut("mcpServers") {
                mcp_list.retain(|s| s.get("name").and_then(Value::as_str) != Some("pmetal"));
            }
            format_json(&root)
        }
        Agent::Codex => {
            let mut block = String::new();
            block.push_str(MANAGED_BEGIN);
            block.push('\n');
            block.push_str("[model_providers.pmetal]\n");
            block.push_str("name = \"PMetal\"\n");
            block.push_str(&format!("base_url = \"{openai_base}\"\n"));
            block.push_str(&format!("env_key = \"{env_name}\"\n"));
            block.push_str("wire_api = \"chat\"\n");
            if include_mcp {
                block.push('\n');
                block.push_str("[mcp_servers.pmetal]\n");
                block.push_str("command = \"pmetal\"\n");
                block.push_str("args = [\"mcp\"]\n");
            }
            block.push_str(MANAGED_END);
            block.push('\n');
            Ok(upsert_managed_block(existing.unwrap_or(""), &block))
        }
        Agent::Aider => {
            let mut block = String::new();
            block.push_str(MANAGED_BEGIN);
            block.push('\n');
            block.push_str(&format!("openai-api-base: {openai_base}\n"));
            block.push_str(&format!("model: openai/{model}\n"));
            if let Some(key) = api_key {
                block.push_str(&format!("openai-api-key: {key}\n"));
            }
            block.push_str(MANAGED_END);
            block.push('\n');
            Ok(upsert_managed_block(existing.unwrap_or(""), &block))
        }
    }
}

fn remove_from_content(agent: Agent, text: &str) -> anyhow::Result<String> {
    match agent {
        Agent::ClaudeCode => {
            let mut root = parse_json_object(Some(text), agent)?;
            if let Some(Value::Object(env)) = root.get_mut("env") {
                env.remove("ANTHROPIC_BASE_URL");
                env.remove("ANTHROPIC_MODEL");
                env.remove("ANTHROPIC_AUTH_TOKEN");
                if env.is_empty() {
                    root.remove("env");
                }
            }
            remove_json_map_key(&mut root, "mcpServers", "pmetal");
            format_json(&root)
        }
        Agent::Cursor | Agent::Cline => {
            let mut root = parse_json_object(Some(text), agent)?;
            remove_json_map_key(&mut root, "mcpServers", "pmetal");
            format_json(&root)
        }
        Agent::OpenCode => {
            let mut root = parse_json_object(Some(text), agent)?;
            remove_json_map_key(&mut root, "provider", "pmetal");
            remove_json_map_key(&mut root, "mcp", "pmetal");
            format_json(&root)
        }
        Agent::Continue => {
            let mut root = parse_json_object(Some(text), agent)?;
            if let Some(Value::Array(models)) = root.get_mut("models") {
                models.retain(|m| m.get("title").and_then(Value::as_str) != Some("PMetal (local)"));
            }
            if let Some(Value::Array(mcp_list)) = root.get_mut("mcpServers") {
                mcp_list.retain(|s| s.get("name").and_then(Value::as_str) != Some("pmetal"));
            }
            format_json(&root)
        }
        Agent::Codex | Agent::Aider => Ok(remove_managed_block(text)),
    }
}

fn remove_json_map_key(root: &mut Map<String, Value>, parent: &str, key: &str) {
    let mut empty = false;
    if let Some(Value::Object(map)) = root.get_mut(parent) {
        map.remove(key);
        empty = map.is_empty();
    }
    if empty {
        root.remove(parent);
    }
}

fn check_content_configured(agent: Agent, text: &str) -> anyhow::Result<bool> {
    Ok(match agent {
        Agent::ClaudeCode => {
            let root = parse_json_object(Some(text), agent)?;
            root.get("env")
                .and_then(Value::as_object)
                .is_some_and(|env| env.contains_key("ANTHROPIC_BASE_URL"))
        }
        Agent::Cursor | Agent::Cline => {
            let root = parse_json_object(Some(text), agent)?;
            root.get("mcpServers")
                .and_then(Value::as_object)
                .is_some_and(|s| s.contains_key("pmetal"))
        }
        Agent::OpenCode => {
            let root = parse_json_object(Some(text), agent)?;
            root.get("provider")
                .and_then(Value::as_object)
                .is_some_and(|p| p.contains_key("pmetal"))
        }
        Agent::Continue => {
            let root = parse_json_object(Some(text), agent)?;
            root.get("models")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .any(|m| m.get("title").and_then(Value::as_str) == Some("PMetal (local)"))
                })
        }
        Agent::Codex | Agent::Aider => text.contains(MANAGED_BEGIN) && text.contains(MANAGED_END),
    })
}

fn format_json(map: &Map<String, Value>) -> anyhow::Result<String> {
    let mut out = serde_json::to_string_pretty(&Value::Object(map.clone()))?;
    out.push('\n');
    Ok(out)
}

fn is_secret_key(raw_key: &str) -> bool {
    let norm = raw_key.trim().to_ascii_lowercase().replace('-', "_");
    matches!(
        norm.as_str(),
        "api_key"
            | "apikey"
            | "openai_api_key"
            | "anthropic_api_key"
            | "anthropic_auth_token"
            | "auth_token"
            | "access_token"
            | "authorization"
            | "client_secret"
            | "secret"
            | "password"
    ) || norm.ends_with("_api_key")
        || norm.ends_with("_apikey")
        || norm.ends_with("_auth_token")
        || norm.ends_with("_access_token")
        || norm.ends_with("_secret")
        || norm.ends_with("_password")
}

fn redact_json_value(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if is_secret_key(k) {
                    if let Value::String(s) = v
                        && !s.is_empty()
                    {
                        *v = Value::String("<redacted>".to_string());
                    }
                } else {
                    redact_json_value(v);
                }
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                redact_json_value(item);
            }
        }
        _ => {}
    }
}

fn redact_kv_line(line: &str) -> String {
    let leading_len = line.len() - line.trim_start().len();
    let (indent, rest) = line.split_at(leading_len);
    let (comment_prefix, body) = if let Some(after_hash) = rest.strip_prefix('#') {
        let sp = after_hash.len() - after_hash.trim_start().len();
        (&rest[..1 + sp], &after_hash[sp..])
    } else {
        ("", rest)
    };
    for sep in ['=', ':'] {
        if let Some((key, val)) = body.split_once(sep) {
            let trimmed_key = key.trim();
            if !trimmed_key.is_empty()
                && trimmed_key
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                && is_secret_key(trimmed_key)
                && !val.trim().is_empty()
            {
                let val_trimmed = val.trim();
                let replacement = if val_trimmed.starts_with('"') && val_trimmed.ends_with('"') {
                    "\"<redacted>\""
                } else {
                    "<redacted>"
                };
                return format!("{indent}{comment_prefix}{key}{sep} {replacement}");
            }
        }
    }
    line.to_string()
}

fn redact_preview(agent: Agent, content: &str) -> String {
    match agent {
        Agent::ClaudeCode | Agent::Cursor | Agent::OpenCode | Agent::Continue | Agent::Cline => {
            match serde_json::from_str::<Value>(content) {
                Ok(mut val) => {
                    redact_json_value(&mut val);
                    serde_json::to_string_pretty(&val)
                        .map(|mut s| {
                            s.push('\n');
                            s
                        })
                        .unwrap_or_else(|_| content.to_string())
                }
                Err(_) => content.to_string(),
            }
        }
        Agent::Codex | Agent::Aider => {
            let mut out = String::with_capacity(content.len());
            for line in content.lines() {
                out.push_str(&redact_kv_line(line));
                out.push('\n');
            }
            out
        }
    }
}

fn upsert_managed_block(existing: &str, block: &str) -> String {
    let stripped = remove_managed_block(existing);
    if stripped.trim().is_empty() {
        return block.to_string();
    }
    let mut out = stripped.trim_end_matches('\n').to_string();
    out.push_str("\n\n");
    out.push_str(block);
    out
}

fn remove_managed_block(existing: &str) -> String {
    let mut out = String::with_capacity(existing.len());
    let mut inside = false;
    for line in existing.lines() {
        if line.trim() == MANAGED_BEGIN {
            inside = true;
            continue;
        }
        if inside {
            if line.trim() == MANAGED_END {
                inside = false;
            }
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    while out.ends_with("\n\n") {
        out.pop();
    }
    out
}

/// Write `bytes` atomically to `path` with mode `0o600` on Unix.
pub(crate) fn atomic_write_private(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .map_err(|e| anyhow::anyhow!("failed to create directory {}: {e}", parent.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .map_err(|e| anyhow::anyhow!("failed to create temp file in {}: {e}", parent.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(tmp.path(), std::fs::Permissions::from_mode(0o600))
            .map_err(|e| anyhow::anyhow!("failed to set mode 0600 on temp file: {e}"))?;
    }
    tmp.write_all(bytes)
        .map_err(|e| anyhow::anyhow!("failed to write temp file: {e}"))?;
    tmp.as_file()
        .sync_all()
        .map_err(|e| anyhow::anyhow!("failed to sync temp file: {e}"))?;
    tmp.persist(path)
        .map_err(|e| anyhow::anyhow!("failed to persist {}: {}", path.display(), e.error))?;
    Ok(())
}

#[cfg(test)]
mod tests {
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
            let dry = run_agent_op(dir.path(), agent, &opts(SetupMode::DryRun, true, None))
                .expect("dry run");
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
}
