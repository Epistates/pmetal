//! `pmetal launch {claude,codex,opencode,pi,hermes,aider}` coding-agent harness launcher.
//!
//! Wires `ANTHROPIC_BASE_URL` or `OPENAI_BASE_URL` (and matching API token,
//! model, context-window, and tool-calling env vars / config snippets) directly
//! to a local `pmetal serve` instance. Supports `--config-only` to print
//! reproducible environment exports or config files without exec'ing an
//! external binary, and `--json` to emit a versioned `pmetal.launch.v1` plan
//! for autonomous agent automation.

use clap::{Args, ValueEnum};
use serde::Serialize;

/// Supported coding-agent harnesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LaunchTarget {
    /// Claude Code (`ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, empty `ANTHROPIC_API_KEY`).
    Claude,
    /// OpenAI Codex CLI (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, isolated `CODEX_HOME`, `-c` overrides).
    Codex,
    /// OpenCode (`OPENAI_BASE_URL`, `OPENAI_API_KEY` + JSON provider config with context/tools).
    Opencode,
    /// Pi coding agent (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `PI_MODEL` + `models.json` provider).
    Pi,
    /// Hermes agent (`OPENAI_BASE_URL`, `OPENAI_API_KEY` + provider YAML with context/tools).
    Hermes,
    /// Aider coding assistant (`OPENAI_API_BASE`, `OPENAI_API_KEY`, `AIDER_MODEL` + CLI args).
    Aider,
}

impl LaunchTarget {
    /// Default executable name for this agent harness.
    pub fn binary_name(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Opencode => "opencode",
            Self::Pi => "pi",
            Self::Hermes => "hermes",
            Self::Aider => "aider",
        }
    }

    /// API wire protocol spoken by this harness (`"anthropic"` or `"openai"`).
    pub fn api_protocol(self) -> &'static str {
        match self {
            Self::Claude => "anthropic",
            Self::Codex | Self::Opencode | Self::Pi | Self::Hermes | Self::Aider => "openai",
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

    /// Context window length advertised to the coding agent (tokens).
    #[arg(long, default_value_t = 131_072)]
    pub context_length: u32,

    /// Disable automatic tool-calling advertisement in generated harness config.
    #[arg(long)]
    pub no_tools: bool,

    /// Print environment variables and config snippets without exec'ing the agent.
    #[arg(long)]
    pub config_only: bool,

    /// Emit the launch plan as a versioned JSON object (`pmetal.launch.v1`).
    #[arg(long)]
    pub json: bool,

    /// Extra arguments forwarded verbatim to the agent binary.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub extra_args: Vec<String>,
}

/// Complete, reproducible launch plan constructed by [`build_detailed_launch_plan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DetailedLaunchPlan {
    /// Schema tag (`"pmetal.launch.v1"`).
    pub schema: &'static str,
    /// Harness executable name.
    pub binary: &'static str,
    /// API protocol (`"anthropic"` or `"openai"`).
    pub protocol: &'static str,
    /// Base URL wired to the local `pmetal serve` endpoint.
    pub base_url: String,
    /// Resolved model label.
    pub model: String,
    /// Advertised context window in tokens.
    pub context_length: u32,
    /// Whether tool calling is advertised in config.
    pub tools_enabled: bool,
    /// Environment variables injected when launching the harness.
    pub env: Vec<(String, String)>,
    /// Default CLI flags prepended ahead of `extra_args`.
    pub default_args: Vec<String>,
    /// Copyable shell export or config file snippet.
    pub config_snippet: String,
}

/// Build `(env_vars, config_snippet)` for `args` (legacy convenience wrapper).
pub fn build_launch_plan(args: &LaunchArgs) -> (Vec<(String, String)>, String) {
    let plan = build_detailed_launch_plan(args);
    (plan.env, plan.config_snippet)
}

/// Build a full [`DetailedLaunchPlan`] with automatic OpenAI/Anthropic endpoint,
/// tool-calling, and context-window configuration for all six supported agents.
pub fn build_detailed_launch_plan(args: &LaunchArgs) -> DetailedLaunchPlan {
    let origin = format!("http://{}:{}", args.host, args.port);
    let openai_base = format!("{origin}/v1");
    let model = args.model.as_deref().unwrap_or("default").to_string();
    let tools_enabled = !args.no_tools;
    let ctx = args.context_length;
    let max_output_tokens = (ctx / 8).clamp(4_096, 32_768);

    let (base_url, env, default_args, config_snippet) = match args.target {
        LaunchTarget::Claude => {
            // Bearer auth token only + empty ANTHROPIC_API_KEY prevents interactive
            // claude.ai connector warnings when routing to a local endpoint.
            let mut env = vec![
                ("ANTHROPIC_BASE_URL".to_string(), origin.clone()),
                ("ANTHROPIC_AUTH_TOKEN".to_string(), args.api_key.clone()),
                ("ANTHROPIC_API_KEY".to_string(), String::new()),
                (
                    "CLAUDE_CODE_MAX_OUTPUT_TOKENS".to_string(),
                    max_output_tokens.to_string(),
                ),
            ];
            let mut extra_exports = String::new();
            if let Some(ref m) = args.model {
                env.push(("ANTHROPIC_MODEL".to_string(), m.clone()));
                env.push(("ANTHROPIC_DEFAULT_HAIKU_MODEL".to_string(), m.clone()));
                env.push(("ANTHROPIC_DEFAULT_SONNET_MODEL".to_string(), m.clone()));
                env.push(("ANTHROPIC_DEFAULT_OPUS_MODEL".to_string(), m.clone()));
                extra_exports.push_str(&format!(
                    "\nexport ANTHROPIC_MODEL=\"{m}\"\n\
                     export ANTHROPIC_DEFAULT_HAIKU_MODEL=\"{m}\"\n\
                     export ANTHROPIC_DEFAULT_SONNET_MODEL=\"{m}\"\n\
                     export ANTHROPIC_DEFAULT_OPUS_MODEL=\"{m}\""
                ));
            }
            let snippet = format!(
                "export ANTHROPIC_BASE_URL=\"{origin}\"\n\
                 export ANTHROPIC_AUTH_TOKEN=\"{}\"\n\
                 export ANTHROPIC_API_KEY=\"\"\n\
                 export CLAUDE_CODE_MAX_OUTPUT_TOKENS=\"{max_output_tokens}\"{extra_exports}",
                args.api_key
            );
            let mut cli_args = Vec::new();
            if let Some(ref m) = args.model {
                cli_args.push("--model".to_string());
                cli_args.push(m.clone());
            }
            (origin, env, cli_args, snippet)
        }
        LaunchTarget::Codex => {
            // Isolate CODEX_HOME so the user's global ~/.codex config is never mutated.
            let isolated_home = std::env::temp_dir()
                .join(format!("pmetal-codex-home-{}", args.port))
                .display()
                .to_string();
            let mut env = vec![
                ("OPENAI_BASE_URL".to_string(), openai_base.clone()),
                ("OPENAI_API_KEY".to_string(), args.api_key.clone()),
                ("CODEX_HOME".to_string(), isolated_home.clone()),
            ];
            if let Some(ref m) = args.model {
                env.push(("OPENAI_MODEL".to_string(), m.clone()));
            }
            let mut cli_args = vec![
                "-c".to_string(),
                format!("model_context_window={ctx}"),
                "-c".to_string(),
                format!("features.tools={tools_enabled}"),
            ];
            if let Some(ref m) = args.model {
                cli_args.push("--model".to_string());
                cli_args.push(m.clone());
            }
            let snippet = format!(
                "export OPENAI_BASE_URL=\"{openai_base}\"\n\
                 export OPENAI_API_KEY=\"{}\"\n\
                 export CODEX_HOME=\"{isolated_home}\"\n\
                 {}# launch flags: codex -c model_context_window={ctx} -c features.tools={tools_enabled}",
                args.api_key,
                args.model
                    .as_deref()
                    .map(|m| format!("export OPENAI_MODEL=\"{m}\"\n"))
                    .unwrap_or_default()
            );
            (openai_base, env, cli_args, snippet)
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
                            model.clone(): {
                                "name": model.clone(),
                                "tool_call": tools_enabled,
                                "limit": {
                                    "context": ctx,
                                    "output": max_output_tokens,
                                }
                            }
                        }
                    }
                }
            })
            .to_string();
            (openai_base, env, Vec::new(), snippet)
        }
        LaunchTarget::Pi => {
            let mut env = vec![
                ("OPENAI_BASE_URL".to_string(), openai_base.clone()),
                ("OPENAI_API_KEY".to_string(), args.api_key.clone()),
                ("PI_PROVIDER".to_string(), "pmetal".to_string()),
                ("PI_MODEL".to_string(), model.clone()),
            ];
            if !tools_enabled {
                env.push(("PI_NO_TOOLS".to_string(), "1".to_string()));
            }
            let snippet = serde_json::json!({
                "providers": {
                    "pmetal": {
                        "baseUrl": openai_base,
                        "apiKey": args.api_key,
                        "api": "openai-completions",
                        "models": [
                            {
                                "id": model.clone(),
                                "name": model.clone(),
                                "contextWindow": ctx,
                                "maxTokens": max_output_tokens,
                                "compat": {
                                    "supportsDeveloperRole": false,
                                    "supportsTools": tools_enabled,
                                    "supportsUsageInStreaming": true,
                                }
                            }
                        ]
                    }
                }
            })
            .to_string();
            let cli_args = vec![
                "--provider".to_string(),
                "pmetal".to_string(),
                "--model".to_string(),
                model.clone(),
            ];
            (openai_base, env, cli_args, snippet)
        }
        LaunchTarget::Hermes => {
            let env = vec![
                ("OPENAI_BASE_URL".to_string(), openai_base.clone()),
                ("OPENAI_API_KEY".to_string(), args.api_key.clone()),
            ];
            let snippet = format!(
                "model:\n  provider: openai\n  base_url: {openai_base}\n  api_key: {}\n  name: {model}\n  context_length: {ctx}\n  tools: {tools_enabled}",
                args.api_key
            );
            (openai_base, env, Vec::new(), snippet)
        }
        LaunchTarget::Aider => {
            let aider_model = if model.starts_with("openai/") {
                model.clone()
            } else {
                format!("openai/{model}")
            };
            let env = vec![
                ("OPENAI_API_BASE".to_string(), openai_base.clone()),
                ("OPENAI_BASE_URL".to_string(), openai_base.clone()),
                ("OPENAI_API_KEY".to_string(), args.api_key.clone()),
                ("AIDER_MODEL".to_string(), aider_model.clone()),
            ];
            let cli_args = vec![
                "--model".to_string(),
                aider_model.clone(),
                "--openai-api-base".to_string(),
                openai_base.clone(),
                "--openai-api-key".to_string(),
                args.api_key.clone(),
            ];
            let meta_json = serde_json::json!({
                aider_model.clone(): {
                    "max_input_tokens": ctx,
                    "max_output_tokens": max_output_tokens,
                    "mode": "chat",
                    "supports_function_calling": tools_enabled,
                    "supports_tool_choice": tools_enabled,
                }
            });
            let snippet = format!(
                "export OPENAI_API_BASE=\"{openai_base}\"\n\
                 export OPENAI_API_KEY=\"{}\"\n\
                 export AIDER_MODEL=\"{aider_model}\"\n\
                 # .aider.model.metadata.json:\n\
                 {meta_json}",
                args.api_key
            );
            (openai_base, env, cli_args, snippet)
        }
    };

    DetailedLaunchPlan {
        schema: pmetal_core::AGENT_LAUNCH_SCHEMA,
        binary: args.target.binary_name(),
        protocol: args.target.api_protocol(),
        base_url,
        model,
        context_length: ctx,
        tools_enabled,
        env,
        default_args,
        config_snippet,
    }
}

/// Execute `pmetal launch` — printing JSON/config (`--json`/`--config-only`) or spawning the agent.
pub fn run_launch(args: LaunchArgs) -> anyhow::Result<()> {
    let plan = build_detailed_launch_plan(&args);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
        return Ok(());
    }
    if args.config_only {
        println!("{}", plan.config_snippet);
        return Ok(());
    }
    let bin = plan.binary;
    let mut cmd = std::process::Command::new(bin);
    for (k, v) in plan.env {
        cmd.env(k, v);
    }
    cmd.args(&plan.default_args);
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
    fn launch_plans_wire_all_six_coding_agents_with_context_and_tools() {
        for (target, expected_snippet, expected_proto) in [
            (LaunchTarget::Claude, "ANTHROPIC_BASE_URL", "anthropic"),
            (LaunchTarget::Codex, "CODEX_HOME", "openai"),
            (LaunchTarget::Opencode, "http://127.0.0.1:9090/v1", "openai"),
            (LaunchTarget::Pi, "openai-completions", "openai"),
            (
                LaunchTarget::Hermes,
                "base_url: http://127.0.0.1:9090/v1",
                "openai",
            ),
            (LaunchTarget::Aider, "OPENAI_API_BASE", "openai"),
        ] {
            let args = LaunchArgs {
                target,
                host: "127.0.0.1".into(),
                port: 9090,
                model: Some("qwen3-30b".into()),
                api_key: "local-key".into(),
                context_length: 65_536,
                no_tools: false,
                config_only: true,
                json: false,
                extra_args: Vec::new(),
            };
            let plan = build_detailed_launch_plan(&args);
            assert_eq!(plan.schema, "pmetal.launch.v1");
            assert_eq!(plan.protocol, expected_proto);
            assert_eq!(plan.context_length, 65_536);
            assert!(plan.tools_enabled);
            assert!(!plan.env.is_empty());
            assert!(
                plan.config_snippet.contains(expected_snippet),
                "{target:?}: {}",
                plan.config_snippet
            );

            match target {
                LaunchTarget::Claude => {
                    assert!(
                        plan.config_snippet
                            .contains("export ANTHROPIC_API_KEY=\"\"")
                    );
                    assert!(
                        plan.config_snippet
                            .contains("ANTHROPIC_DEFAULT_SONNET_MODEL")
                    );
                }
                LaunchTarget::Codex => {
                    assert!(plan.default_args.iter().any(|a| a.contains("65536")));
                    assert!(
                        plan.default_args
                            .iter()
                            .any(|a| a.contains("features.tools=true"))
                    );
                }
                LaunchTarget::Opencode => {
                    let parsed: serde_json::Value =
                        serde_json::from_str(&plan.config_snippet).unwrap();
                    assert_eq!(
                        parsed["provider"]["pmetal"]["models"]["qwen3-30b"]["limit"]["context"],
                        65_536
                    );
                    assert_eq!(
                        parsed["provider"]["pmetal"]["models"]["qwen3-30b"]["tool_call"],
                        true
                    );
                }
                LaunchTarget::Pi => {
                    let parsed: serde_json::Value =
                        serde_json::from_str(&plan.config_snippet).unwrap();
                    assert_eq!(
                        parsed["providers"]["pmetal"]["models"][0]["contextWindow"],
                        65_536
                    );
                    assert_eq!(
                        parsed["providers"]["pmetal"]["models"][0]["compat"]["supportsTools"],
                        true
                    );
                }
                LaunchTarget::Hermes => {
                    assert!(plan.config_snippet.contains("context_length: 65536"));
                    assert!(plan.config_snippet.contains("tools: true"));
                }
                LaunchTarget::Aider => {
                    assert!(plan.config_snippet.contains("openai/qwen3-30b"));
                    assert!(plan.config_snippet.contains("\"max_input_tokens\":65536"));
                    assert!(plan.default_args.contains(&"--openai-api-base".to_string()));
                }
            }
        }
    }
}
