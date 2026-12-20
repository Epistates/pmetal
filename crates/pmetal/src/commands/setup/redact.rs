//! Secret redaction helpers for `--dry-run` preview output.

use serde_json::Value;

use super::*;

pub(super) fn is_secret_key(raw_key: &str) -> bool {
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

pub(super) fn redact_json_value(value: &mut Value) {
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

pub(super) fn redact_kv_line(line: &str) -> String {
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

pub(super) fn redact_preview(agent: Agent, content: &str) -> String {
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
