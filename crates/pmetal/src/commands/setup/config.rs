//! Agent configuration file parsing, merging, removal, and managed blocks.

use serde_json::{Map, Value, json};

use super::*;

pub(super) fn parse_json_object(
    text: Option<&str>,
    agent: Agent,
) -> anyhow::Result<Map<String, Value>> {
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

pub(super) fn merge_into_content(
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

pub(super) fn remove_from_content(agent: Agent, text: &str) -> anyhow::Result<String> {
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

pub(super) fn check_content_configured(agent: Agent, text: &str) -> anyhow::Result<bool> {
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

pub(super) fn upsert_managed_block(existing: &str, block: &str) -> String {
    let stripped = remove_managed_block(existing);
    if stripped.trim().is_empty() {
        return block.to_string();
    }
    let mut out = stripped.trim_end_matches('\n').to_string();
    out.push_str("\n\n");
    out.push_str(block);
    out
}

pub(super) fn remove_managed_block(existing: &str) -> String {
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
