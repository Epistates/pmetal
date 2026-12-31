//! `pmetal launch {claude,codex,opencode,hermes}` agent harness launcher.
//!
//! Wires `ANTHROPIC_BASE_URL` or `OPENAI_BASE_URL` (and matching API token /
//! model env vars) directly to a local `pmetal serve` instance. Supports
//! `--config-only` to print reproducible environment exports and config JSON
//! without launching an external CLI binary.

use clap::{Args, ValueEnum};

/// Supported coding-agent harnesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LaunchTarget {
    /// Claude Code (`ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`).
    Claude,
    /// OpenAI Codex CLI (`OPENAI_BASE_URL`, `OPENAI_API_KEY`).
    Codex,
    /// OpenCode (`OPENAI_BASE_URL`, `OPENAI_API_KEY` + JSON provider config).
    Opencode,
    /// Hermes agent (`OPENAI_BASE_URL`, `OPENAI_API_KEY` + provider YAML).
    Hermes,
}

impl LaunchTarget {
    /// Default executable name for this agent harness.
    pub fn binary_name(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Opencode => "opencode",
            Self::Hermes => "hermes",
        }
    }
}

/// Clap arguments for `pmetal launch`.
#[derive(Args, Debug, Clone)]
pub struct LaunchArgs {
    /// Target agent CLI to configure or launch.
    #[arg(value_enum)]
    pub target: LaunchTarget,

    /// Local `pmetal serve` host.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// Local `pmetal serve` port.
    #[arg(short, long, default_value_t = 8080)]
    pub port: u16,

    /// Model identifier exposed by `pmetal serve`.
    #[arg(short, long)]
    pub model: Option<String>,

    /// API key/token passed to the agent (defaults to `pmetal-local`).
    #[arg(long, default_value = "pmetal-local")]
    pub api_key: String,

    /// Print environment variables and config snippets without exec'ing the agent.
    #[arg(long)]
    pub config_only: bool,

    /// Extra arguments forwarded verbatim to the agent binary.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub extra_args: Vec<String>,
}

/// Build `(env_vars, config_snippet)` for `args`.
pub fn build_launch_plan(args: &LaunchArgs) -> (Vec<(String, String)>, String) {
    let origin = format!("http://{}:{}", args.host, args.port);
    let openai_base = format!("{origin}/v1");
    let model = args.model.as_deref().unwrap_or("default");

    match args.target {
        LaunchTarget::Claude => {
            let mut env = vec![
                ("ANTHROPIC_BASE_URL".to_string(), origin.clone()),
                ("ANTHROPIC_AUTH_TOKEN".to_string(), args.api_key.clone()),
                ("ANTHROPIC_API_KEY".to_string(), String::new()),
            ];
            if let Some(ref m) = args.model {
                env.push(("ANTHROPIC_MODEL".to_string(), m.clone()));
            }
            let snippet = format!(
                "export ANTHROPIC_BASE_URL=\"{origin}\"\n\
                 export ANTHROPIC_AUTH_TOKEN=\"{}\"\n\
                 export ANTHROPIC_API_KEY=\"\"\n\
                 {}\n",
                args.api_key,
                args.model
                    .as_deref()
                    .map(|m| format!("export ANTHROPIC_MODEL=\"{m}\""))
                    .unwrap_or_default()
            )
            .trim_end()
            .to_string();
            (env, snippet)
        }
        LaunchTarget::Codex => {
            let mut env = vec![
                ("OPENAI_BASE_URL".to_string(), openai_base.clone()),
                ("OPENAI_API_KEY".to_string(), args.api_key.clone()),
            ];
            if let Some(ref m) = args.model {
                env.push(("OPENAI_MODEL".to_string(), m.clone()));
            }
            let snippet = format!(
                "export OPENAI_BASE_URL=\"{openai_base}\"\n\
                 export OPENAI_API_KEY=\"{}\"\n\
                 {}",
                args.api_key,
                args.model
                    .as_deref()
                    .map(|m| format!("export OPENAI_MODEL=\"{m}\"\n"))
                    .unwrap_or_default()
            )
            .trim_end()
            .to_string();
            (env, snippet)
        }
        LaunchTarget::Opencode => {
            let env = vec![
                ("OPENAI_BASE_URL".to_string(), openai_base.clone()),
                ("OPENAI_API_KEY".to_string(), args.api_key.clone()),
            ];
            let snippet = serde_json::json!({
                "$schema": "https://opencode.ai/config.json",
                "provider": {
                    "pmetal": {
                        "npm": "@ai-sdk/openai-compatible",
                        "options": {
                            "baseURL": openai_base,
                            "apiKey": args.api_key,
                        },
                        "models": {
                            model: { "name": model }
                        }
                    }
                }
            })
            .to_string();
            (env, snippet)
        }
        LaunchTarget::Hermes => {
            let env = vec![
                ("OPENAI_BASE_URL".to_string(), openai_base.clone()),
                ("OPENAI_API_KEY".to_string(), args.api_key.clone()),
            ];
            let snippet = format!(
                "model:\n  provider: openai\n  base_url: {openai_base}\n  api_key: {}\n  name: {model}",
                args.api_key
            );
            (env, snippet)
        }
    }
}

/// Execute `pmetal launch` — either printing config (`--config-only`) or spawning the agent.
pub fn run_launch(args: LaunchArgs) -> anyhow::Result<()> {
    let (env_vars, snippet) = build_launch_plan(&args);
    if args.config_only {
        println!("{snippet}");
        return Ok(());
    }
    let bin = args.target.binary_name();
    let mut cmd = std::process::Command::new(bin);
    for (k, v) in env_vars {
        cmd.env(k, v);
    }
    cmd.args(&args.extra_args);
    let status = cmd.status().map_err(|e| {
        anyhow::anyhow!("failed to launch `{bin}`: {e} (use --config-only to print setup)")
    })?;
    if !status.success() {
        anyhow::bail!("`{bin}` exited with status {status}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_plans_wire_anthropic_and_openai_urls_for_all_targets() {
        for (target, expected) in [
            (LaunchTarget::Claude, "ANTHROPIC_BASE_URL"),
            (LaunchTarget::Codex, "OPENAI_BASE_URL"),
            (LaunchTarget::Opencode, "http://127.0.0.1:9090/v1"),
            (LaunchTarget::Hermes, "base_url: http://127.0.0.1:9090/v1"),
        ] {
            let args = LaunchArgs {
                target,
                host: "127.0.0.1".into(),
                port: 9090,
                model: Some("qwen3-30b".into()),
                api_key: "local-key".into(),
                config_only: true,
                extra_args: Vec::new(),
            };
            let (env, snippet) = build_launch_plan(&args);
            assert!(!env.is_empty());
            assert!(snippet.contains(expected), "{target:?}: {snippet}");
            if target == LaunchTarget::Claude {
                assert!(
                    snippet.contains("export ANTHROPIC_API_KEY=\"\""),
                    "claude launch must clear ANTHROPIC_API_KEY: {snippet}"
                );
            }
        }
    }
}
