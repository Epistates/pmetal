//! Private web search and SSRF-guarded page content reader.
//!
//! Supports DuckDuckGo HTML (zero API key), self-hosted SearXNG JSON instances,
//! and Brave Search API, with optional extraction of readable text excerpts from
//! public result pages.
//!
//! All fetched web page URLs pass strict SSRF checks (scheme, private/loopback/
//! link-local hostnames and IPs, pre-connect DNS resolution verification, and
//! bounded redirect validation).

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use pmetal_core::SecretString;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum length of a single fetched web page response body (1 MiB).
const MAX_PAGE_BYTES: usize = 1024 * 1024;
/// Maximum HTTP redirects followed per public fetch.
const MAX_REDIRECTS: usize = 3;

/// Configured upstream search backend.
#[derive(Debug, Clone, Default)]
pub enum WebSearchProvider {
    /// Zero-config DuckDuckGo HTML search endpoint.
    #[default]
    DuckDuckGo,
    /// Operator-configured SearXNG instance (`<base_url>/search?q=...&format=json`).
    SearXng {
        /// Base URL of the SearXNG server (e.g. `http://127.0.0.1:8888`).
        base_url: String,
    },
    /// Brave Search REST API (`https://api.search.brave.com/res/v1/web/search`).
    Brave {
        /// Brave Search subscription token (`X-Subscription-Token`).
        /// Redacted in `Debug`, `Display`, and `Serialize` output.
        api_key: SecretString,
    },
}

fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

impl PartialEq for WebSearchProvider {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::DuckDuckGo, Self::DuckDuckGo) => true,
            (Self::SearXng { base_url: a }, Self::SearXng { base_url: b }) => a == b,
            (Self::Brave { api_key: a }, Self::Brave { api_key: b }) => {
                ct_eq_bytes(a.expose_secret().as_bytes(), b.expose_secret().as_bytes())
            }
            _ => false,
        }
    }
}

impl Eq for WebSearchProvider {}

impl Serialize for WebSearchProvider {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self {
            Self::DuckDuckGo => {
                let mut m = serializer.serialize_map(Some(1))?;
                m.serialize_entry("provider", "duck_duck_go")?;
                m.end()
            }
            Self::SearXng { base_url } => {
                let mut m = serializer.serialize_map(Some(2))?;
                m.serialize_entry("provider", "sear_xng")?;
                m.serialize_entry("base_url", base_url)?;
                m.end()
            }
            Self::Brave { .. } => {
                let mut m = serializer.serialize_map(Some(2))?;
                m.serialize_entry("provider", "brave")?;
                m.serialize_entry("api_key", "[REDACTED]")?;
                m.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for WebSearchProvider {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(tag = "provider", rename_all = "snake_case")]
        enum RawProvider {
            DuckDuckGo,
            SearXng { base_url: String },
            Brave { api_key: String },
        }
        match RawProvider::deserialize(deserializer)? {
            RawProvider::DuckDuckGo => Ok(Self::DuckDuckGo),
            RawProvider::SearXng { base_url } => Ok(Self::SearXng { base_url }),
            RawProvider::Brave { api_key } => Ok(Self::Brave {
                api_key: SecretString::new(api_key),
            }),
        }
    }
}

/// Configuration for [`search`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebSearchConfig {
    /// Search engine provider to query.
    pub provider: WebSearchProvider,
    /// Maximum number of search results to return (clamped to `1..=10`).
    pub max_results: usize,
    /// Whether to fetch each result page and populate [`SearchResult::page_excerpt`].
    pub fetch_pages: bool,
    /// Maximum characters retained per fetched page excerpt.
    pub max_page_chars: usize,
    /// HTTP timeout in seconds for search and page requests.
    pub timeout_secs: u64,
}

impl Default for WebSearchConfig {
    fn default() -> Self {
        Self {
            provider: WebSearchProvider::DuckDuckGo,
            max_results: 5,
            fetch_pages: true,
            max_page_chars: 2500,
            timeout_secs: 10,
        }
    }
}

/// A single search hit with an optional fetched page text excerpt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SearchResult {
    /// Page title.
    pub title: String,
    /// Canonical public HTTP/HTTPS URL.
    pub url: String,
    /// Search-engine summary snippet.
    pub snippet: String,
    /// Extracted plain text from the target page when `fetch_pages` is enabled.
    pub page_excerpt: Option<String>,
}

/// Return `true` if `ip` is globally routable (not loopback, private, link-local,
/// ULA, multicast, unspecified, or reserved).
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_ipv4(v4),
        IpAddr::V6(v6) => is_public_ipv6(v6),
    }
}

fn is_public_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    if v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_broadcast()
        || v4.is_documentation()
        || v4.is_unspecified()
        || v4.is_multicast()
    {
        return false;
    }
    // 0.0.0.0/8 ("this network")
    if o[0] == 0 {
        return false;
    }
    // 100.64.0.0/10 (Carrier-Grade NAT / shared address space)
    if o[0] == 100 && (64..=127).contains(&o[1]) {
        return false;
    }
    // 198.18.0.0/15 (benchmarking)
    if o[0] == 198 && (o[1] == 18 || o[1] == 19) {
        return false;
    }
    // 240.0.0.0/4 (reserved)
    if o[0] >= 240 {
        return false;
    }
    true
}

fn is_public_ipv6(v6: Ipv6Addr) -> bool {
    if let Some(mapped) = v6.to_ipv4_mapped() {
        return is_public_ipv4(mapped);
    }
    if v6.is_loopback() || v6.is_unspecified() || v6.is_multicast() {
        return false;
    }
    let segs = v6.segments();
    // Unique local (fc00::/7)
    if (segs[0] & 0xfe00) == 0xfc00 {
        return false;
    }
    // Link-local unicast (fe80::/10)
    if (segs[0] & 0xffc0) == 0xfe80 {
        return false;
    }
    // Documentation prefix (2001:db8::/32)
    if segs[0] == 0x2001 && segs[1] == 0x0db8 {
        return false;
    }
    true
}

/// Validate that `raw` is an `http`/`https` URL targeting a public host
/// (rejecting `localhost`, `.local`, `.internal`, and non-public IP literals).
pub fn validate_public_url(raw: &str) -> Result<reqwest::Url, String> {
    let url = reqwest::Url::parse(raw.trim()).map_err(|e| format!("invalid URL `{raw}`: {e}"))?;
    match url.scheme() {
        "http" | "https" => {}
        other => return Err(format!("disallowed URL scheme `{other}`")),
    }
    let host = url
        .host_str()
        .ok_or_else(|| "URL has no host".to_owned())?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host.is_empty()
        || host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host.ends_with(".arpa")
    {
        return Err(format!("disallowed private host `{host}`"));
    }
    let unbracketed = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = unbracketed.parse::<IpAddr>()
        && !is_public_ip(ip)
    {
        return Err(format!("disallowed non-public IP `{ip}`"));
    }
    Ok(url)
}

/// Validate an operator-configured SearXNG base URL.
///
/// Permits loopback/private hosts (since SearXNG is commonly self-hosted), but
/// strictly requires `http` or `https`, a non-empty host, and rejects embedded
/// query strings or fragments.
pub fn validate_searxng_url(raw: &str) -> Result<reqwest::Url, String> {
    let url =
        reqwest::Url::parse(raw.trim()).map_err(|e| format!("invalid SearXNG URL `{raw}`: {e}"))?;
    match url.scheme() {
        "http" | "https" => {}
        other => return Err(format!("disallowed SearXNG URL scheme `{other}`")),
    }
    if url.host_str().is_none_or(str::is_empty) {
        return Err("SearXNG URL has no host".to_owned());
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err("SearXNG base URL must not contain a query or fragment".to_owned());
    }
    Ok(url)
}

async fn resolve_and_verify_public_ips(url: &reqwest::Url) -> Result<Vec<SocketAddr>, String> {
    let host = url
        .host_str()
        .ok_or_else(|| "URL missing host".to_owned())?;
    let port = url
        .port_or_known_default()
        .ok_or_else(|| "URL missing port".to_owned())?;
    let unbracketed = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = unbracketed.parse::<IpAddr>() {
        if !is_public_ip(ip) {
            return Err(format!(
                "refusing connection to non-public IP `{ip}` for `{host}`"
            ));
        }
        return Ok(vec![SocketAddr::new(ip, port)]);
    }
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| format!("DNS resolution failed for `{host}`: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("DNS returned no addresses for `{host}`"));
    }
    for addr in &addrs {
        if !is_public_ip(addr.ip()) {
            return Err(format!(
                "refusing connection to non-public resolved IP `{}` for `{host}`",
                addr.ip()
            ));
        }
    }
    Ok(addrs)
}

/// Convert an HTML document into clean, whitespace-normalized plain text capped
/// at `max_chars` characters, stripping `<script>`, `<style>`, `<noscript>`,
/// `<svg>`, `<nav>`, and `<footer>` blocks.
pub fn html_to_text(html: &str, max_chars: usize) -> String {
    let without_ignored = strip_ignored_blocks(html);
    let mut text = String::with_capacity(without_ignored.len().min(max_chars.saturating_mul(2)));
    let mut in_tag = false;
    let mut tag_buf = String::new();

    for ch in without_ignored.chars() {
        if in_tag {
            if ch == '>' {
                in_tag = false;
                let tag = tag_buf.trim().trim_start_matches('/').to_ascii_lowercase();
                let name = tag.split_whitespace().next().unwrap_or("");
                if matches!(
                    name,
                    "p" | "div"
                        | "br"
                        | "li"
                        | "tr"
                        | "h1"
                        | "h2"
                        | "h3"
                        | "h4"
                        | "h5"
                        | "h6"
                        | "article"
                        | "section"
                ) && !text.ends_with('\n')
                {
                    text.push('\n');
                }
                tag_buf.clear();
            } else {
                tag_buf.push(ch);
            }
            continue;
        }
        if ch == '<' {
            in_tag = true;
            tag_buf.clear();
        } else {
            text.push(ch);
        }
    }

    let decoded = decode_html_entities(&text);
    let mut out = String::new();
    let mut last_was_space = false;
    let mut last_was_nl = false;
    let mut char_count = 0usize;
    for ch in decoded.chars() {
        if ch == '\n' || ch == '\r' {
            if !last_was_nl && !out.is_empty() {
                if char_count >= max_chars {
                    break;
                }
                out.push('\n');
                char_count += 1;
                last_was_nl = true;
                last_was_space = true;
            }
            continue;
        }
        if ch.is_whitespace() {
            if !last_was_space && !out.is_empty() {
                if char_count >= max_chars {
                    break;
                }
                out.push(' ');
                char_count += 1;
                last_was_space = true;
            }
            continue;
        }
        if char_count >= max_chars {
            break;
        }
        out.push(ch);
        char_count += 1;
        last_was_space = false;
        last_was_nl = false;
    }
    out.trim().to_owned()
}

fn strip_ignored_blocks(html: &str) -> String {
    const TAGS: &[&str] = &["script", "style", "noscript", "svg", "nav", "footer"];
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len());
    let mut pos = 0usize;

    while pos < html.len() {
        let Some(rel_lt) = lower[pos..].find('<') else {
            out.push_str(&html[pos..]);
            break;
        };
        let tag_start = pos + rel_lt;
        out.push_str(&html[pos..tag_start]);

        let rest_lower = &lower[tag_start + 1..];
        let matched = TAGS.iter().find(|&&name| {
            rest_lower.strip_prefix(name).is_some_and(|after| {
                after.starts_with('>') || after.starts_with(char::is_whitespace)
            })
        });
        if let Some(&name) = matched {
            let close_pat = format!("</{name}>");
            if let Some(rel_end) = lower[tag_start..].find(&close_pat) {
                pos = tag_start + rel_end + close_pat.len();
                continue;
            }
            // Unclosed ignored block: stop scanning before trailing script/style.
            break;
        }
        out.push('<');
        pos = tag_start + 1;
    }
    out
}

fn decode_html_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < s.len() {
        if let Some(rel) = s[i..].find('&') {
            out.push_str(&s[i..i + rel]);
            let rest = &s[i + rel..];
            if let Some(semi) = rest.find(';').filter(|&idx| idx <= 10) {
                let entity = &rest[..=semi];
                let decoded = match entity {
                    "&amp;" => Some("&"),
                    "&lt;" => Some("<"),
                    "&gt;" => Some(">"),
                    "&quot;" => Some("\""),
                    "&#39;" | "&apos;" | "&#x27;" => Some("'"),
                    "&nbsp;" => Some(" "),
                    _ => None,
                };
                if let Some(rep) = decoded {
                    out.push_str(rep);
                    i = i + rel + semi + 1;
                    continue;
                }
                if let Some(num_str) = entity.strip_prefix("&#").and_then(|t| t.strip_suffix(';')) {
                    let cp = if let Some(hex) = num_str.strip_prefix(['x', 'X']) {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        num_str.parse::<u32>().ok()
                    };
                    if let Some(ch) = cp.and_then(char::from_u32) {
                        out.push(ch);
                        i = i + rel + semi + 1;
                        continue;
                    }
                }
            }
            out.push('&');
            i += rel + 1;
        } else {
            out.push_str(&s[i..]);
            break;
        }
    }
    out
}

fn decode_percent(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex, 16)
        {
            out.push(val);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn unwrap_ddg_url(href: &str) -> String {
    let decoded_entities = decode_html_entities(href.trim());
    if let Some(idx) = decoded_entities.find("uddg=") {
        let rest = &decoded_entities[idx + 5..];
        let end = rest.find('&').unwrap_or(rest.len());
        return decode_percent(&rest[..end]);
    }
    if decoded_entities.starts_with("//") {
        return format!("https:{decoded_entities}");
    }
    decoded_entities
}

fn extract_attr(tag: &str, attr: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let needle = format!("{attr}=");
    let pos = lower.find(&needle)?;
    let after = tag[pos + needle.len()..].trim_start();
    let quote = after.chars().next().filter(|&c| c == '"' || c == '\'')?;
    let rest = &after[1..];
    let end = rest.find(quote)?;
    Some(rest[..end].to_owned())
}

/// Parse search results from a DuckDuckGo HTML response (`html.duckduckgo.com`).
pub fn parse_ddg_html(html: &str, limit: usize) -> Vec<SearchResult> {
    let mut results = Vec::new();
    let mut pos = 0usize;

    while results.len() < limit && pos < html.len() {
        let Some(rel_anchor) = html[pos..].find("result__a") else {
            break;
        };
        let marker = pos + rel_anchor;
        let Some(tag_start) = html[..marker].rfind("<a") else {
            pos = marker + 9;
            continue;
        };
        let Some(rel_tag_end) = html[tag_start..].find('>') else {
            break;
        };
        let tag_end = tag_start + rel_tag_end;
        let tag = &html[tag_start..=tag_end];
        let Some(rel_close) = html[tag_end + 1..].find("</a>") else {
            pos = tag_end + 1;
            continue;
        };
        let title = html_to_text(&html[tag_end + 1..tag_end + 1 + rel_close], 300);
        let raw_href = extract_attr(tag, "href").unwrap_or_default();
        let url = unwrap_ddg_url(&raw_href);

        let search_after = tag_end + 1 + rel_close + 4;
        let window_end = html[search_after..]
            .find("result__a")
            .map_or(html.len(), |n| search_after + n);
        let window = &html[search_after..window_end];
        let snippet = if let Some(s_idx) = window.find("result__snippet")
            && let Some(gt) = window[s_idx..].find('>')
            && let Some(close) = window[s_idx + gt + 1..]
                .find("</a>")
                .or_else(|| window[s_idx + gt + 1..].find("</div>"))
                .or_else(|| window[s_idx + gt + 1..].find("</span>"))
        {
            html_to_text(&window[s_idx + gt + 1..s_idx + gt + 1 + close], 600)
        } else {
            String::new()
        };

        if !title.is_empty() && validate_public_url(&url).is_ok() {
            results.push(SearchResult {
                title,
                url,
                snippet,
                page_excerpt: None,
            });
        }
        pos = search_after;
    }
    results
}

/// Parse search results from a SearXNG JSON response (`?format=json`).
pub fn parse_searxng_json(val: &Value, limit: usize) -> Vec<SearchResult> {
    let Some(items) = val.get("results").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut results = Vec::new();
    for item in items {
        if results.len() >= limit {
            break;
        }
        let Some(url) = item.get("url").and_then(Value::as_str) else {
            continue;
        };
        if validate_public_url(url).is_err() {
            continue;
        }
        let title = item
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned();
        if title.is_empty() {
            continue;
        }
        let snippet = item
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned();
        results.push(SearchResult {
            title,
            url: url.to_owned(),
            snippet,
            page_excerpt: None,
        });
    }
    results
}

fn parse_brave_json(val: &Value, limit: usize) -> Vec<SearchResult> {
    let Some(items) = val
        .get("web")
        .and_then(|w| w.get("results"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let mut results = Vec::new();
    for item in items {
        if results.len() >= limit {
            break;
        }
        let Some(url) = item.get("url").and_then(Value::as_str) else {
            continue;
        };
        if validate_public_url(url).is_err() {
            continue;
        }
        let title = item
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned();
        if title.is_empty() {
            continue;
        }
        let snippet = item
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned();
        results.push(SearchResult {
            title,
            url: url.to_owned(),
            snippet,
            page_excerpt: None,
        });
    }
    results
}

const SEARCH_USER_AGENT: &str = "PMetal-Local-Search/0.8";

async fn read_body_bounded(
    mut resp: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    let initial = resp
        .content_length()
        .map_or(8192, |n| (n as usize).min(max_bytes));
    let mut buf = Vec::with_capacity(initial);
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("response stream read failed: {e}"))?
    {
        let remaining = max_bytes.saturating_sub(buf.len());
        if remaining == 0 {
            break;
        }
        let take = chunk.len().min(remaining);
        buf.extend_from_slice(&chunk[..take]);
        if buf.len() >= max_bytes {
            break;
        }
    }
    Ok(buf)
}

async fn fetch_public_page_text(
    timeout: Duration,
    raw_url: &str,
    max_chars: usize,
) -> Option<String> {
    let mut current = validate_public_url(raw_url).ok()?;
    for _hop in 0..=MAX_REDIRECTS {
        let addrs = resolve_and_verify_public_ips(&current).await.ok()?;
        let host = current.host_str()?;
        let unbracketed = host.trim_start_matches('[').trim_end_matches(']');
        let mut builder = reqwest::Client::builder()
            .no_proxy()
            .timeout(timeout)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(SEARCH_USER_AGENT);
        // Pin validated DNS answers to prevent TOCTOU DNS-rebinding SSRF.
        if unbracketed.parse::<IpAddr>().is_err() {
            builder = builder.resolve_to_addrs(host, &addrs);
        }
        let pinned = builder.build().ok()?;
        let resp = pinned.get(current.clone()).send().await.ok()?;
        if resp.status().is_redirection() {
            let loc = resp
                .headers()
                .get(reqwest::header::LOCATION)?
                .to_str()
                .ok()?;
            let next = current.join(loc).ok()?;
            current = validate_public_url(next.as_str()).ok()?;
            continue;
        }
        if !resp.status().is_success() {
            return None;
        }
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|h| h.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !content_type.is_empty()
            && !content_type.contains("text/html")
            && !content_type.contains("text/plain")
            && !content_type.contains("application/xhtml")
        {
            return None;
        }
        let bytes = read_body_bounded(resp, MAX_PAGE_BYTES).await.ok()?;
        let raw = String::from_utf8_lossy(&bytes);
        let text = if content_type.contains("text/plain") {
            raw.chars().take(max_chars).collect()
        } else {
            html_to_text(&raw, max_chars)
        };
        return (!text.is_empty()).then_some(text);
    }
    None
}

/// Execute a private web search using `config`, optionally fetching readable
/// excerpts of each returned page with strict SSRF protections.
pub async fn search(query: &str, config: &WebSearchConfig) -> Result<Vec<SearchResult>, String> {
    let query = query.trim();
    if query.is_empty() {
        return Err("search query cannot be empty".into());
    }
    let limit = config.max_results.clamp(1, 10);
    let timeout = Duration::from_secs(config.timeout_secs.clamp(2, 30));
    let client = reqwest::Client::builder()
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(SEARCH_USER_AGENT)
        .build()
        .map_err(|e| format!("failed to build HTTP client: {e}"))?;

    let mut results = match &config.provider {
        WebSearchProvider::DuckDuckGo => {
            let resp = client
                .get("https://html.duckduckgo.com/html/")
                .query(&[("q", query)])
                .send()
                .await
                .map_err(|e| format!("DuckDuckGo search failed: {e}"))?
                .error_for_status()
                .map_err(|e| format!("DuckDuckGo returned HTTP error: {e}"))?;
            let bytes = read_body_bounded(resp, MAX_PAGE_BYTES)
                .await
                .map_err(|e| format!("DuckDuckGo response read failed: {e}"))?;
            let html = String::from_utf8_lossy(&bytes);
            parse_ddg_html(&html, limit)
        }
        WebSearchProvider::SearXng { base_url } => {
            let mut endpoint = validate_searxng_url(base_url)?;
            let path = format!("{}/search", endpoint.path().trim_end_matches('/'));
            endpoint.set_path(&path);
            let resp = client
                .get(endpoint)
                .query(&[("q", query), ("format", "json")])
                .send()
                .await
                .map_err(|e| format!("SearXNG search failed: {e}"))?
                .error_for_status()
                .map_err(|e| format!("SearXNG returned HTTP error: {e}"))?;
            let bytes = read_body_bounded(resp, MAX_PAGE_BYTES)
                .await
                .map_err(|e| format!("SearXNG response read failed: {e}"))?;
            let json: Value = serde_json::from_slice(&bytes)
                .map_err(|e| format!("SearXNG response parse failed: {e}"))?;
            parse_searxng_json(&json, limit)
        }
        WebSearchProvider::Brave { api_key } => {
            let resp = client
                .get("https://api.search.brave.com/res/v1/web/search")
                .header("X-Subscription-Token", api_key.expose_secret())
                .query(&[("q", query), ("count", &limit.to_string())])
                .send()
                .await
                .map_err(|e| format!("Brave search failed: {e}"))?
                .error_for_status()
                .map_err(|e| format!("Brave returned HTTP error: {e}"))?;
            let bytes = read_body_bounded(resp, MAX_PAGE_BYTES)
                .await
                .map_err(|e| format!("Brave response read failed: {e}"))?;
            let json: Value = serde_json::from_slice(&bytes)
                .map_err(|e| format!("Brave response parse failed: {e}"))?;
            parse_brave_json(&json, limit)
        }
    };

    if config.fetch_pages && !results.is_empty() {
        let futs = results
            .iter()
            .map(|r| fetch_public_page_text(timeout, &r.url, config.max_page_chars));
        let excerpts = futures::future::join_all(futs).await;
        for (res, excerpt) in results.iter_mut().zip(excerpts) {
            res.page_excerpt = excerpt;
        }
    }

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_guard_rejects_private_hosts_and_allows_public_urls() {
        for bad in [
            "file:///etc/passwd",
            "ftp://example.com/a",
            "http://localhost:8080/x",
            "http://api.localhost/x",
            "http://printer.local/x",
            "http://metadata.internal/latest",
            "http://127.0.0.1/admin",
            "http://10.0.0.1/secret",
            "http://172.16.5.4/secret",
            "http://192.168.1.1/router",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/cgnat",
            "http://[::1]/x",
            "http://[fe80::1]/x",
            "http://[fc00::1]/x",
            "http://[::ffff:127.0.0.1]/x",
        ] {
            assert!(
                validate_public_url(bad).is_err(),
                "expected SSRF guard to block `{bad}`"
            );
        }
        assert!(validate_public_url("https://doc.rust-lang.org/book/").is_ok());
        assert!(validate_public_url("https://1.1.1.1/").is_ok());
    }

    #[test]
    fn html_to_text_strips_scripts_styles_nav_and_decodes_entities() {
        let html = "<html><head><style>body{color:red}</style><script>alert(1)</script></head>\
            <body><nav>Home | About</nav><h1>Rust &amp; MLX</h1>\
            <p>Fast&nbsp;inference &lt;2ms&gt;.</p><footer>Copyright</footer></body></html>";
        let text = html_to_text(html, 500);
        assert!(text.contains("Rust & MLX"), "{text}");
        assert!(text.contains("Fast inference <2ms>."), "{text}");
        assert!(!text.contains("alert(1)"), "{text}");
        assert!(!text.contains("color:red"), "{text}");
        assert!(!text.contains("Home | About"), "{text}");
        assert!(!text.contains("Copyright"), "{text}");
    }

    #[test]
    fn parses_ddg_html_and_searxng_json_safely() {
        let ddg = r##"
          <div class="result">
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs&amp;rut=1">Example Docs</a>
            <a class="result__snippet" href="#">Fast &amp; local guide.</a>
          </div>
          <div class="result">
            <a class="result__a" href="http://127.0.0.1:8000/secret">Blocked Local</a>
            <a class="result__snippet" href="#">Should be filtered out.</a>
          </div>
        "##;
        let parsed = parse_ddg_html(ddg, 5);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].title, "Example Docs");
        assert_eq!(parsed[0].url, "https://example.com/docs");
        assert_eq!(parsed[0].snippet, "Fast & local guide.");

        let searx = serde_json::json!({
            "results": [
                {"title": "PMetal", "url": "https://github.com/epistates/pmetal", "content": "Apple Silicon LLM suite"},
                {"title": "Localhost", "url": "http://localhost:3000", "content": "filtered"}
            ]
        });
        let sj = parse_searxng_json(&searx, 5);
        assert_eq!(sj.len(), 1);
        assert_eq!(sj[0].title, "PMetal");
        assert_eq!(sj[0].snippet, "Apple Silicon LLM suite");
    }

    #[test]
    fn searxng_url_validation_allows_local_http_and_rejects_bad_schemes() {
        assert!(validate_searxng_url("http://127.0.0.1:8888").is_ok());
        assert!(validate_searxng_url("https://searx.example.org/instance").is_ok());
        for bad in [
            "file:///etc/passwd",
            "ftp://127.0.0.1:8888",
            "gopher://127.0.0.1:70/",
            "http://127.0.0.1:8888?foo=bar",
            "http://127.0.0.1:8888#frag",
            "not-a-url",
        ] {
            assert!(
                validate_searxng_url(bad).is_err(),
                "expected SearXNG validator to reject `{bad}`"
            );
        }
    }

    #[test]
    fn brave_api_key_is_redacted_in_debug_and_serialize() {
        let secret = "bsa_super_secret_token_987654";
        let provider = WebSearchProvider::Brave {
            api_key: SecretString::new(secret),
        };
        assert!(!format!("{provider:?}").contains(secret));
        let json = serde_json::to_string(&provider).unwrap();
        assert!(!json.contains(secret), "{json}");
        assert!(json.contains("[REDACTED]"), "{json}");

        let deserialized: WebSearchProvider =
            serde_json::from_str(r#"{"provider":"brave","api_key":"loaded_key"}"#).unwrap();
        assert_eq!(
            deserialized,
            WebSearchProvider::Brave {
                api_key: SecretString::new("loaded_key")
            }
        );
    }

    #[tokio::test]
    async fn resolve_verifies_ip_literals_and_returns_pinned_addrs() {
        let public = validate_public_url("https://1.1.1.1/test").unwrap();
        let addrs = resolve_and_verify_public_ips(&public).await.unwrap();
        assert_eq!(addrs, vec!["1.1.1.1:443".parse().unwrap()]);

        let local = reqwest::Url::parse("http://127.0.0.1:8080/").unwrap();
        assert!(resolve_and_verify_public_ips(&local).await.is_err());
    }

    #[tokio::test]
    async fn read_body_bounded_truncates_streaming_response() {
        use tokio::io::AsyncWriteExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let head =
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 4096\r\n\r\n";
            let _ = sock.write_all(head).await;
            let chunk = [b'x'; 256];
            for _ in 0..16 {
                if sock.write_all(&chunk).await.is_err() {
                    break;
                }
            }
        });
        let resp = reqwest::get(format!("http://{addr}/")).await.unwrap();
        let body = read_body_bounded(resp, 512).await.unwrap();
        assert_eq!(body.len(), 512);
    }
}
