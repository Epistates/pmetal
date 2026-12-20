//! `pmetal log`: inspect serve request journals with secret/token redaction.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead as _, BufReader, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;

const REDACTED: &str = "[REDACTED]";
const SENSITIVE_KEYS: &[&str] = &[
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "token",
    "access_token",
    "refresh_token",
    "hf_token",
    "secret",
    "password",
    "cookie",
    "set-cookie",
    "x-api-key",
    "openai-api-key",
];

/// CLI arguments for `pmetal log`.
#[derive(clap::Args, Debug, Clone)]
pub struct LogArgs {
    /// Path to the JSONL request journal or log file.
    #[arg(long)]
    pub path: Option<PathBuf>,

    /// Number of trailing lines to show.
    #[arg(long, default_value_t = 50)]
    pub tail: usize,

    /// Follow appended lines until interrupted (Ctrl-C).
    #[arg(long)]
    pub follow: bool,

    /// Emit each journal entry as JSON.
    #[arg(long)]
    pub json: bool,
}

fn default_journal_path() -> PathBuf {
    if let Ok(custom) = std::env::var("PMETAL_LOG_FILE")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    if let Some(cache) = dirs::cache_dir() {
        let journal = cache.join("pmetal/logs/serve-journal.jsonl");
        if journal.exists() {
            return journal;
        }
        return cache.join("pmetal/logs/serve.log");
    }
    PathBuf::from("serve-journal.jsonl")
}

fn is_sensitive_key(key: &str) -> bool {
    let lower = key.trim().to_ascii_lowercase();
    SENSITIVE_KEYS.iter().any(|s| {
        lower == *s || lower.ends_with(&format!("_{s}")) || lower.ends_with(&format!("-{s}"))
    })
}

/// Redact known token/secret prefixes (`pmetal_`, `sk-`, `hf_`, `Bearer ...`)
/// inside arbitrary text without risking regex backtracking.
pub fn redact_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let bytes = input.as_bytes();
    while i < bytes.len() {
        let rest = &input[i..];
        if rest
            .as_bytes()
            .get(..7)
            .is_some_and(|b| b.eq_ignore_ascii_case(b"bearer "))
        {
            out.push_str(&rest[..7]);
            out.push_str(REDACTED);
            i += 7;
            while i < bytes.len()
                && !matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n' | b'"' | b',' | b';')
            {
                i += 1;
            }
            continue;
        }
        let secret_prefix = ["pmetal_", "sk-", "hf_"]
            .into_iter()
            .find(|p| rest.starts_with(p));
        if let Some(prefix) = secret_prefix {
            let mut end = i + prefix.len();
            while end < bytes.len()
                && (bytes[end].is_ascii_alphanumeric() || matches!(bytes[end], b'_' | b'-'))
            {
                end += 1;
            }
            // Only redact token-like payloads (avoid redacting prose identifiers like `hf_hub`).
            let token_body_len = end - (i + prefix.len());
            if token_body_len >= 12 {
                out.push_str(prefix);
                out.push_str(REDACTED);
                i = end;
                continue;
            }
        }
        if let Some(ch) = rest.chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Recursively redact sensitive JSON keys and token-shaped string values.
pub fn redact_json_value(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let cleaned = map
                .into_iter()
                .map(|(k, v)| {
                    if is_sensitive_key(&k) {
                        (k, Value::String(REDACTED.to_string()))
                    } else {
                        (k, redact_json_value(v))
                    }
                })
                .collect();
            Value::Object(cleaned)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(redact_json_value).collect()),
        Value::String(s) => Value::String(redact_text(&s)),
        other => other,
    }
}

/// Format a single raw journal line with secrets redacted.
pub fn redact_journal_line(line: &str, json_mode: bool) -> String {
    if let Ok(parsed) = serde_json::from_str::<Value>(line) {
        let safe = redact_json_value(parsed);
        if json_mode {
            return serde_json::to_string(&safe).unwrap_or_else(|_| REDACTED.to_string());
        }
        if let Some(obj) = safe.as_object() {
            let ts = obj
                .get("timestamp")
                .or_else(|| obj.get("ts"))
                .and_then(Value::as_str)
                .unwrap_or("-");
            let method = obj.get("method").and_then(Value::as_str).unwrap_or("-");
            let path = obj.get("path").and_then(Value::as_str).unwrap_or("-");
            let status = obj
                .get("status")
                .and_then(Value::as_u64)
                .map_or_else(|| "-".to_string(), |s| s.to_string());
            let latency = obj
                .get("latency_ms")
                .and_then(Value::as_f64)
                .map_or_else(|| "-".to_string(), |ms| format!("{ms:.1}ms"));
            return format!("{ts}  {method:<6} {path:<28} {status:>3}  {latency}");
        }
        return serde_json::to_string(&safe).unwrap_or_else(|_| REDACTED.to_string());
    }
    let redacted = redact_text(line);
    if json_mode {
        serde_json::to_string(&serde_json::json!({ "line": redacted }))
            .unwrap_or_else(|_| REDACTED.to_string())
    } else {
        redacted
    }
}

/// Read the last `tail` lines of `path`.
pub fn read_tail_lines(path: &Path, tail: usize) -> anyhow::Result<Vec<String>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut ring: VecDeque<String> = VecDeque::with_capacity(tail.clamp(1, 4096));
    for line in reader.lines() {
        let line = line?;
        if tail == 0 {
            continue;
        }
        if ring.len() == tail {
            ring.pop_front();
        }
        ring.push_back(line);
    }
    Ok(ring.into_iter().collect())
}

/// Entry point for `pmetal log`.
pub async fn run_log(args: LogArgs) -> anyhow::Result<()> {
    let path = args.path.unwrap_or_else(default_journal_path);
    if !path.exists() {
        anyhow::bail!("journal file not found: {}", path.display());
    }
    for line in read_tail_lines(&path, args.tail)? {
        println!("{}", redact_journal_line(&line, args.json));
    }
    if !args.follow {
        return Ok(());
    }

    let mut file = File::open(&path)?;
    let mut offset = file.seek(SeekFrom::End(0))?;
    let mut reader = BufReader::new(file);
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        if read > 0 {
            offset += read as u64;
            println!(
                "{}",
                redact_journal_line(line.trim_end_matches(['\r', '\n']), args.json)
            );
            continue;
        }
        if let Ok(meta) = std::fs::metadata(&path)
            && meta.len() < offset
        {
            // Log rotated or truncated; reopen from the beginning.
            file = File::open(&path)?;
            offset = 0;
            reader = BufReader::new(file);
            continue;
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(250)) => {}
            _ = tokio::signal::ctrl_c() => break,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_secrets_in_json_and_free_text() {
        let line = r#"{"timestamp":"2026-12-20T00:00:00Z","method":"POST","path":"/v1/chat/completions","status":200,"authorization":"Bearer pmetal_0123456789abcdef0123456789abcdef","api_key":"sk-secret1234567890","note":"used hf_abcdefghijklmnop"}"#; // gitleaks:allow (synthetic redaction test fixture)
        let out = redact_journal_line(line, true);
        assert!(!out.contains("0123456789abcdef"));
        assert!(!out.contains("secret1234567890"));
        assert!(!out.contains("abcdefghijklmnop"));
        assert!(out.contains(REDACTED));

        let plain = "Authorization: Bearer supersecretvalue123";
        let redacted = redact_text(plain);
        assert_eq!(redacted, "Authorization: Bearer [REDACTED]");

        // Multi-byte UTF-8 / emoji near cursor must never panic on char boundary.
        let utf8_line = "🚀 café — “quoted” Bearer pmetal_abcdef0123456789 trailing 日本語";
        let utf8_redacted = redact_text(utf8_line);
        assert!(!utf8_redacted.contains("abcdef0123456789"));
        assert!(utf8_redacted.contains("Bearer [REDACTED]"));
        assert!(utf8_redacted.contains("🚀 café"));
        assert!(utf8_redacted.contains("日本語"));
    }

    #[test]
    fn read_tail_lines_returns_last_n_entries() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("journal.jsonl");
        std::fs::write(&p, "a\nb\nc\nd\ne\n").unwrap();
        assert_eq!(read_tail_lines(&p, 2).unwrap(), vec!["d", "e"]);
        assert!(read_tail_lines(&p, 0).unwrap().is_empty());
    }
}
