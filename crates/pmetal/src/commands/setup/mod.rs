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

mod config;
mod redact;

use config::{check_content_configured, merge_into_content, remove_from_content};
use redact::redact_preview;

#[cfg(test)]
mod tests;
