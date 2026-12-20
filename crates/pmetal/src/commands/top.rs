//! `pmetal top`: lightweight HTTP HUD polling `/health`, `/v1/models`, and `/metrics`.

use std::collections::BTreeMap;
use std::io::{Read as _, Write as _};
use std::net::{TcpStream, ToSocketAddrs as _};
use std::time::Duration;

use serde::Serialize;

const MAX_HTTP_BODY_BYTES: usize = 2 * 1024 * 1024;
const HTTP_TIMEOUT: Duration = Duration::from_secs(3);

/// CLI arguments for `pmetal top`.
#[derive(clap::Args, Debug, Clone)]
pub struct TopArgs {
    /// Base URL of a running `pmetal serve` instance.
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    pub url: String,

    /// Polling interval in milliseconds.
    #[arg(long, default_value_t = 1000)]
    pub interval: u64,

    /// Fetch and display a single snapshot, then exit.
    #[arg(long)]
    pub once: bool,

    /// Emit structured JSON snapshots.
    #[arg(long)]
    pub json: bool,
}

/// Parsed HTTP endpoint coordinates (no redirects, no CRLF injection).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpTarget {
    pub host: String,
    pub port: u16,
    pub base_path: String,
}

/// Snapshot returned by polling one `pmetal serve` instance.
#[derive(Debug, Clone, Serialize)]
pub struct TopSnapshot {
    pub url: String,
    pub healthy: bool,
    pub health_detail: String,
    pub models: Vec<String>,
    pub metrics: BTreeMap<String, f64>,
}

/// Parse an `http://host[:port][/prefix]` URL strictly (rejecting control characters and whitespace).
pub fn parse_http_base_url(raw: &str) -> anyhow::Result<HttpTarget> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        anyhow::bail!("URL contains invalid control characters or whitespace");
    }
    let Some(rest) = trimmed.strip_prefix("http://") else {
        anyhow::bail!("`pmetal top` supports http:// URLs (got {trimmed:?})");
    };
    let (authority, base_path) = match rest.split_once('/') {
        Some((a, p)) => (a, format!("/{}", p.trim_end_matches('/'))),
        None => (rest, String::new()),
    };
    if authority.is_empty() || authority.contains('@') {
        anyhow::bail!("invalid authority in URL {trimmed:?}");
    }
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let Some((ipv6, tail)) = after_bracket.split_once(']') else {
            anyhow::bail!("unclosed IPv6 literal in URL {trimmed:?}");
        };
        let port = if tail.is_empty() {
            80
        } else if let Some(p) = tail.strip_prefix(':') {
            p.parse::<u16>()
                .map_err(|_| anyhow::anyhow!("invalid port in URL {trimmed:?}"))?
        } else {
            anyhow::bail!("invalid IPv6 authority in URL {trimmed:?}");
        };
        (format!("[{ipv6}]"), port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        let port = p
            .parse::<u16>()
            .map_err(|_| anyhow::anyhow!("invalid port in URL {trimmed:?}"))?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), 80)
    };
    if host.is_empty() {
        anyhow::bail!("empty host in URL {trimmed:?}");
    }
    Ok(HttpTarget {
        host,
        port,
        base_path,
    })
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn http_get(target: &HttpTarget, path: &str) -> anyhow::Result<(u16, String)> {
    let full_path = format!("{}{}", target.base_path, path);
    if full_path.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        anyhow::bail!("request path contains control characters or whitespace");
    }
    let addr_str = format!("{}:{}", target.host, target.port);
    let addr = addr_str
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| anyhow::anyhow!("could not resolve {addr_str}"))?;
    let mut stream = TcpStream::connect_timeout(&addr, HTTP_TIMEOUT)?;
    stream.set_read_timeout(Some(HTTP_TIMEOUT))?;
    stream.set_write_timeout(Some(HTTP_TIMEOUT))?;

    let req = format!(
        "GET {full_path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nUser-Agent: pmetal-top\r\n\r\n",
        host = target.host,
        port = target.port
    );
    stream.write_all(req.as_bytes())?;

    let mut raw = Vec::new();
    let mut limited = stream.take((MAX_HTTP_BODY_BYTES + 16 * 1024) as u64);
    limited.read_to_end(&mut raw)?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        anyhow::bail!("malformed HTTP response from {addr_str}{full_path}");
    };
    let status_line = head.lines().next().unwrap_or_default();
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| anyhow::anyhow!("invalid HTTP status line: {status_line:?}"))?;
    let bounded_body = truncate_utf8(body, MAX_HTTP_BODY_BYTES);
    Ok((status, bounded_body.to_string()))
}

/// Extract numeric sample values from Prometheus/OpenMetrics text exposition.
pub fn parse_prometheus_metrics(body: &str) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(name_and_labels) = parts.next() else {
            continue;
        };
        let Some(val_str) = parts.next() else {
            continue;
        };
        let Ok(val) = val_str.parse::<f64>() else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let base_name = name_and_labels
            .split_once('{')
            .map_or(name_and_labels, |(n, _)| n);
        if base_name.starts_with("pmetal_") || base_name.starts_with("process_") {
            // Sum multi-label counters cleanly for the compact HUD overview.
            *out.entry(base_name.to_string()).or_insert(0.0) += val;
        }
    }
    out
}

/// Extract model IDs from a `/v1/models` JSON payload.
pub fn parse_models_response(body: &str) -> Vec<String> {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
        return Vec::new();
    };
    value["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["id"].as_str().map(str::to_owned))
        .collect()
}

/// Poll `/health`, `/v1/models`, and `/metrics` once.
pub fn fetch_snapshot(base_url: &str, target: &HttpTarget) -> TopSnapshot {
    let (healthy, health_detail) = match http_get(target, "/health") {
        Ok((200, _)) => (true, "ok".to_string()),
        Ok((code, _)) => (false, format!("http {code}")),
        Err(e) => (false, e.to_string()),
    };
    let models = match http_get(target, "/v1/models") {
        Ok((200, body)) => parse_models_response(&body),
        _ => Vec::new(),
    };
    let metrics = match http_get(target, "/metrics") {
        Ok((200, body)) => parse_prometheus_metrics(&body),
        _ => BTreeMap::new(),
    };
    TopSnapshot {
        url: base_url.to_string(),
        healthy,
        health_detail,
        models,
        metrics,
    }
}

fn format_hud(snap: &TopSnapshot) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "pmetal top  |  {}  |  status: {}",
        snap.url,
        if snap.healthy {
            "HEALTHY"
        } else {
            &snap.health_detail
        }
    ));
    lines.push(format!(
        "models ({}): {}",
        snap.models.len(),
        if snap.models.is_empty() {
            "(none)".to_string()
        } else {
            snap.models.join(", ")
        }
    ));
    if snap.metrics.is_empty() {
        lines.push("metrics: (unavailable)".to_string());
    } else {
        lines.push("metrics:".to_string());
        for (name, val) in snap.metrics.iter().take(16) {
            lines.push(format!("  {name:<44} {val:>12.2}"));
        }
    }
    lines.join("\n")
}

/// Entry point for `pmetal top`.
pub async fn run_top(args: TopArgs) -> anyhow::Result<()> {
    let target = parse_http_base_url(&args.url)?;
    let interval = Duration::from_millis(args.interval.max(100));
    loop {
        let base_url = args.url.clone();
        let target_clone = target.clone();
        let snap =
            tokio::task::spawn_blocking(move || fetch_snapshot(&base_url, &target_clone)).await?;
        if args.json {
            println!("{}", serde_json::to_string(&snap)?);
        } else {
            if !args.once {
                print!("\x1b[2J\x1b[H");
            }
            println!("{}", format_hud(&snap));
        }
        if args.once {
            break;
        }
        tokio::select! {
            _ = tokio::time::sleep(interval) => {}
            _ = tokio::signal::ctrl_c() => break,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_http_url_and_rejects_bad_schemes() {
        let t = parse_http_base_url("http://127.0.0.1:8080/").unwrap();
        assert_eq!(t.host, "127.0.0.1");
        assert_eq!(t.port, 8080);
        assert_eq!(t.base_path, "");

        let v6 = parse_http_base_url("http://[::1]:9000/api").unwrap();
        assert_eq!(v6.host, "[::1]");
        assert_eq!(v6.port, 9000);
        assert_eq!(v6.base_path, "/api");

        assert!(parse_http_base_url("file:///etc/passwd").is_err());
        assert!(parse_http_base_url("http://127.0.0.1:8080\r\nX: y").is_err());
        assert!(parse_http_base_url("http://127.0.0.1:8080/bad path").is_err());

        // UTF-8 safe truncation must never panic when a multi-byte char straddles the limit.
        let s = "abc🚀def";
        assert_eq!(truncate_utf8(s, 5), "abc");
        assert_eq!(truncate_utf8(s, 7), "abc🚀");
        assert_eq!(truncate_utf8(s, 100), s);
    }

    #[test]
    fn parses_prometheus_and_models_payloads() {
        let prom = "# HELP pmetal_requests_total Total\n\
                    pmetal_requests_total{status=\"ok\"} 12\n\
                    pmetal_requests_total{status=\"err\"} 3\n\
                    process_resident_memory_bytes 1048576\n\
                    unrelated_metric 99\n";
        let metrics = parse_prometheus_metrics(prom);
        assert_eq!(metrics.get("pmetal_requests_total").copied(), Some(15.0));
        assert_eq!(
            metrics.get("process_resident_memory_bytes").copied(),
            Some(1_048_576.0)
        );
        assert!(!metrics.contains_key("unrelated_metric"));

        let models =
            parse_models_response(r#"{"object":"list","data":[{"id":"qwen3"},{"id":"gemma4"}]}"#);
        assert_eq!(models, vec!["qwen3", "gemma4"]);
    }
}
