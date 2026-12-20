//! `pmetal update`: safe version check against GitHub releases metadata.
//!
//! Never executes remote code or overwrites the running binary; reports the
//! current vs latest release and prints non-destructive upgrade instructions.

use std::process::Command;

use serde::Serialize;

const DEFAULT_RELEASE_URL: &str = "https://api.github.com/repos/epistates/pmetal/releases/latest";

/// CLI arguments for `pmetal update`.
#[derive(clap::Args, Debug, Clone)]
pub struct UpdateArgs {
    /// Check for a newer version without modifying anything.
    #[arg(long)]
    pub check: bool,

    /// Emit version-check report as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Parsed `(major, minor, patch)` semantic version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

/// Structured output for `pmetal update`.
#[derive(Debug, Clone, Serialize)]
pub struct UpdateReport {
    pub current_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_version: Option<String>,
    pub update_available: bool,
    pub status: String,
    pub instructions: Vec<String>,
}

/// Parse a version string like `"0.9.0"`, `"v0.9.1"`, or `"0.9.1-rc.1"`.
pub fn parse_semver(raw: &str) -> Option<SemVer> {
    let clean = raw.trim().trim_start_matches(['v', 'V']);
    let core = clean.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    Some(SemVer {
        major,
        minor,
        patch,
    })
}

/// Return `true` when `latest` is strictly newer than `current`.
pub fn is_newer_version(current: &str, latest: &str) -> bool {
    match (parse_semver(current), parse_semver(latest)) {
        (Some(cur), Some(lat)) => lat > cur,
        _ => false,
    }
}

/// Extract `tag_name` from a GitHub Releases API JSON response.
pub fn parse_github_release_tag(body: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(body).ok()?;
    let tag = val.get("tag_name")?.as_str()?.trim();
    (!tag.is_empty()).then(|| tag.to_string())
}

/// Non-destructive upgrade instructions printed for manual execution.
pub fn upgrade_instructions() -> Vec<String> {
    vec![
        "Homebrew: brew update && brew upgrade pmetal".to_string(),
        "Installer (dry-run inspect first): curl -fsSL https://raw.githubusercontent.com/epistates/pmetal/main/packaging/install.sh | sh".to_string(),
        "Cargo: cargo install pmetal --locked".to_string(),
    ]
}

fn validate_release_url_str(url: &str) -> anyhow::Result<String> {
    let url = url.trim();
    if url.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        anyhow::bail!("PMETAL_UPDATE_URL contains control characters or whitespace");
    }
    if url.contains('@') {
        anyhow::bail!("refusing update metadata URL with userinfo ({url:?})");
    }
    let allowed = if let Some(rest) = url.strip_prefix("https://api.github.com/") {
        !rest.is_empty()
    } else if let Some(rest) = url
        .strip_prefix("http://127.0.0.1:")
        .or_else(|| url.strip_prefix("http://localhost:"))
    {
        let port_str = rest.split('/').next().unwrap_or_default();
        !port_str.is_empty()
            && port_str.bytes().all(|b| b.is_ascii_digit())
            && port_str.parse::<u16>().is_ok()
    } else {
        false
    };
    if !allowed {
        anyhow::bail!(
            "refusing untrusted update metadata URL {url:?}; expected https://api.github.com/..."
        );
    }
    Ok(url.to_string())
}

fn validated_release_url() -> anyhow::Result<String> {
    let url = std::env::var("PMETAL_UPDATE_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_RELEASE_URL.to_string());
    validate_release_url_str(&url)
}

fn fetch_latest_tag(url: &str) -> anyhow::Result<String> {
    let mut cmd = Command::new("curl");
    cmd.args([
        "--silent",
        "--show-error",
        "--fail",
        "--max-time",
        "5",
        "--max-filesize",
        "1048576",
        "--header",
        "Accept: application/vnd.github+json",
        "--header",
        "User-Agent: pmetal-update-check",
    ]);
    if url.starts_with("https://") {
        cmd.args(["--proto", "=https", "--tlsv1.2"]);
    }
    cmd.arg("--").arg(url);
    let output = cmd.output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("release metadata fetch failed: {}", stderr.trim());
    }
    let body = String::from_utf8_lossy(&output.stdout);
    parse_github_release_tag(&body)
        .ok_or_else(|| anyhow::anyhow!("release metadata response had no tag_name"))
}

/// Entry point for `pmetal update`.
pub fn run_update(args: UpdateArgs) -> anyhow::Result<()> {
    let current = env!("PMETAL_VERSION").to_string();
    let url = validated_release_url()?;
    let report = match fetch_latest_tag(&url) {
        Ok(latest) => {
            let update_available = is_newer_version(&current, &latest);
            let status = if update_available {
                format!("update available: {current} -> {latest} (dry-run only; no changes made)")
            } else {
                format!("up to date ({current})")
            };
            UpdateReport {
                current_version: current,
                latest_version: Some(latest),
                update_available,
                status,
                instructions: if update_available || !args.check {
                    upgrade_instructions()
                } else {
                    Vec::new()
                },
            }
        }
        Err(err) => UpdateReport {
            current_version: current,
            latest_version: None,
            update_available: false,
            status: format!("unable to check for updates: {err}"),
            instructions: upgrade_instructions(),
        },
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("Current version: {}", report.current_version);
        if let Some(ref latest) = report.latest_version {
            println!("Latest version:  {latest}");
        }
        println!("Status:          {}", report.status);
        if !report.instructions.is_empty() {
            println!("\nUpgrade options (non-destructive; run manually):");
            for line in &report.instructions {
                println!("  - {line}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_comparison_and_tag_parsing_work() {
        assert_eq!(
            parse_semver("v1.2.3-rc.1"),
            Some(SemVer {
                major: 1,
                minor: 2,
                patch: 3
            })
        );
        assert!(is_newer_version("0.9.0", "v0.10.0"));
        assert!(!is_newer_version("0.9.0", "0.9.0"));
        assert!(!is_newer_version("1.0.0", "0.9.9"));

        let tag = parse_github_release_tag(r#"{"tag_name":"v0.10.1","draft":false}"#);
        assert_eq!(tag.as_deref(), Some("v0.10.1"));
        assert_eq!(parse_github_release_tag("{}"), None);
    }

    #[test]
    fn release_url_validation_blocks_ssrf_and_userinfo() {
        assert!(validate_release_url_str(DEFAULT_RELEASE_URL).is_ok());
        assert!(validate_release_url_str("http://127.0.0.1:8080/releases/latest").is_ok());
        assert!(validate_release_url_str("http://localhost:9000").is_ok());
        assert!(validate_release_url_str("http://localhost:8080@evil.com/x").is_err());
        assert!(validate_release_url_str("https://api.github.com.evil.com/x").is_err());
        assert!(validate_release_url_str("https://api.github.com/repos/a/b bad").is_err());
        assert!(validate_release_url_str("http://127.0.0.1:notaport/x").is_err());
    }
}
