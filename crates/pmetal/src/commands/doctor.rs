//! `pmetal doctor`: structured environment, hardware, runtime, and config diagnostics.
//!
//! Exit codes:
//! - `0`: all checks OK
//! - `1`: at least one check FAIL
//! - `2`: no FAIL checks, at least one WARN

use std::net::TcpListener;
use std::path::Path;

use serde::Serialize;

/// CLI arguments for `pmetal doctor`.
#[derive(clap::Args, Debug, Clone)]
pub struct DoctorArgs {
    /// Emit diagnostic report as JSON.
    #[arg(long)]
    pub json: bool,

    /// Local serving port to check for conflicts.
    #[arg(long, default_value = "8080")]
    pub port: u16,

    /// Run the cached Apple Silicon numerical & determinism self-check (forces fresh run).
    #[arg(long = "self-check")]
    pub self_check: bool,
}

/// Severity of an individual check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckStatus {
    Ok,
    Warn,
    Fail,
}

impl CheckStatus {
    pub fn tag(self) -> &'static str {
        match self {
            CheckStatus::Ok => "OK",
            CheckStatus::Warn => "WARN",
            CheckStatus::Fail => "FAIL",
        }
    }
}

/// One diagnostic check result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DoctorCheck {
    pub name: &'static str,
    pub status: CheckStatus,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix: Option<String>,
}

impl DoctorCheck {
    fn ok(name: &'static str, message: impl Into<String>) -> Self {
        Self {
            name,
            status: CheckStatus::Ok,
            message: message.into(),
            fix: None,
        }
    }

    fn warn(name: &'static str, message: impl Into<String>, fix: impl Into<String>) -> Self {
        Self {
            name,
            status: CheckStatus::Warn,
            message: message.into(),
            fix: Some(fix.into()),
        }
    }

    fn fail(name: &'static str, message: impl Into<String>, fix: impl Into<String>) -> Self {
        Self {
            name,
            status: CheckStatus::Fail,
            message: message.into(),
            fix: Some(fix.into()),
        }
    }
}

/// Full diagnostic report.
#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub status: CheckStatus,
    pub exit_code: u8,
    pub checks: Vec<DoctorCheck>,
}

impl DoctorReport {
    pub fn from_checks(checks: Vec<DoctorCheck>) -> Self {
        let has_fail = checks.iter().any(|c| c.status == CheckStatus::Fail);
        let has_warn = checks.iter().any(|c| c.status == CheckStatus::Warn);
        let (status, exit_code) = if has_fail {
            (CheckStatus::Fail, 1)
        } else if has_warn {
            (CheckStatus::Warn, 2)
        } else {
            (CheckStatus::Ok, 0)
        };
        Self {
            status,
            exit_code,
            checks,
        }
    }
}

/// Run `pmetal doctor` and return `ExitWithCode` when status is non-zero.
pub(crate) fn run_doctor(args: DoctorArgs) -> anyhow::Result<()> {
    let report = collect_report(args.port, args.self_check);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_report_text(&report));
    }
    if report.exit_code != 0 {
        return Err(crate::ExitWithCode {
            code: report.exit_code,
            message: None,
        }
        .into());
    }
    Ok(())
}

pub(crate) fn format_report_text(report: &DoctorReport) -> String {
    let mut out = String::from("PMetal Doctor\n=============\n");
    for check in &report.checks {
        out.push_str(&format!(
            "[{}] {:<16} {}\n",
            check.status.tag(),
            check.name,
            check.message
        ));
        if let Some(fix) = &check.fix {
            out.push_str(&format!("       Fix: {fix}\n"));
        }
    }
    out.push_str(&format!(
        "\nOverall: {} (exit {})\n",
        report.status.tag(),
        report.exit_code
    ));
    out
}

fn collect_report(port: u16, self_check: bool) -> DoctorReport {
    let mcp_path = dirs::home_dir().map(|h| h.join(".pmetal").join("mcp.json"));
    let mcp_check = match mcp_path {
        Some(p) => check_mcp_json_at(&p),
        None => DoctorCheck::warn(
            "mcp_config",
            "cannot determine HOME directory",
            "Set HOME to locate ~/.pmetal/mcp.json.",
        ),
    };
    let mut checks = vec![
        check_platform(),
        check_sdkroot(),
        check_metal_device(),
        check_metallib(),
        check_memory(),
        check_disk_space(&pmetal_hub::cache_dir()),
        check_hf_token(),
        check_proxy_loopback(&|k| std::env::var(k).ok()),
        check_port_conflict(port),
        mcp_check,
    ];
    if self_check {
        checks.push(check_apple_silicon_self_check());
    }
    DoctorReport::from_checks(checks)
}

#[cfg(feature = "trainer")]
fn check_apple_silicon_self_check() -> DoctorCheck {
    match pmetal_trainer::self_check::run_self_check(true) {
        Ok(report) if report.passed => DoctorCheck::ok(
            "self_check",
            format!(
                "{} check(s) passed (cached={}, {} ms)",
                report.checks.len(),
                report.cached,
                report.elapsed_ms
            ),
        ),
        Ok(report) => {
            let failed: Vec<&str> = report
                .checks
                .iter()
                .filter(|c| !c.passed)
                .map(|c| c.name.as_str())
                .collect();
            DoctorCheck::fail(
                "self_check",
                format!("failed checks: {}", failed.join(", ")),
                "Verify Metal/MLX runtime installation and re-run `pmetal doctor --self-check`.",
            )
        }
        Err(err) => DoctorCheck::fail(
            "self_check",
            format!("self-check error: {err}"),
            "Verify Metal/MLX runtime installation and re-run `pmetal doctor --self-check`.",
        ),
    }
}

#[cfg(not(feature = "trainer"))]
fn check_apple_silicon_self_check() -> DoctorCheck {
    DoctorCheck::warn(
        "self_check",
        "self-check requires the 'trainer' feature",
        "Rebuild pmetal with `--features product` or `--features trainer`.",
    )
}

fn check_platform() -> DoctorCheck {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    if os == "macos" && arch == "aarch64" {
        DoctorCheck::ok("platform", format!("{os} ({arch}, Apple Silicon)"))
    } else {
        DoctorCheck::fail(
            "platform",
            format!("unsupported platform {os}/{arch}; PMetal requires macOS on Apple Silicon"),
            "Run PMetal on an Apple Silicon Mac (macOS 14+).",
        )
    }
}

fn probe_xcode_macosx_sdk_path() -> Option<String> {
    // Strip any inherited SDKROOT so `xcrun` reports the active Xcode SDK
    // rather than echoing back a poisoned environment value.
    let out = std::process::Command::new("xcrun")
        .env_remove("SDKROOT")
        .args(["--sdk", "macosx", "--show-sdk-path"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!path.is_empty()).then_some(path)
}

fn normalize_sdk_path(raw: &str) -> std::path::PathBuf {
    let p = Path::new(raw);
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

fn is_clt_path(path: &str) -> bool {
    path.contains("/Library/Developer/CommandLineTools")
}

/// Detect the macOS CLT-vs-Xcode `SDKROOT` trap: when `/usr/bin/python3` or a
/// shell profile exports `SDKROOT` pointing at Command Line Tools while Xcode
/// is installed (or diverges from `xcrun --sdk macosx --show-sdk-path`),
/// Metal/Swift/Xcode builds suffer up to an 83x cold-compile slowdown or
/// toolchain mismatch.
pub(crate) fn check_sdkroot_with(
    env: &dyn Fn(&str) -> Option<String>,
    xcode_sdk_path: Option<&str>,
) -> DoctorCheck {
    let dev_dir = env("DEVELOPER_DIR")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    let sdkroot = env("SDKROOT")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());

    if let Some(sdk) = sdkroot {
        if let Some(expected) = xcode_sdk_path {
            let norm_sdk = normalize_sdk_path(&sdk);
            let norm_expected = normalize_sdk_path(expected);
            if norm_sdk != norm_expected {
                let clt_note = if is_clt_path(&sdk) {
                    " (Command Line Tools SDK detected — causes up to 83x Swift/Xcode compile slowdown and Metal SDK drift!)"
                } else {
                    " (diverges from active Xcode SDK — risks Metal/Swift toolchain mismatch and 83x cold-compile slowdown!)"
                };
                return DoctorCheck::warn(
                    "sdkroot",
                    format!("SDKROOT={sdk} differs from xcrun macosx SDK ({expected}){clt_note}"),
                    "Run `unset SDKROOT` (or invoke Python/build scripts via `xcrun --sdk macosx ...`) so builds use Xcode's SDK.",
                );
            }
            return DoctorCheck::ok(
                "sdkroot",
                format!("SDKROOT matches active macosx SDK ({expected})"),
            );
        }

        if is_clt_path(&sdk) {
            return DoctorCheck::warn(
                "sdkroot",
                format!(
                    "SDKROOT={sdk} points to Command Line Tools (xcrun SDK unavailable; risks 83x CLT slowdown trap)"
                ),
                "Run `unset SDKROOT` and verify `xcode-select -p` points to Xcode.app.",
            );
        }
        return DoctorCheck::ok(
            "sdkroot",
            format!("SDKROOT={sdk} (xcrun probe unavailable)"),
        );
    }

    if let Some(dev) = dev_dir
        && is_clt_path(&dev)
    {
        return DoctorCheck::warn(
            "sdkroot",
            format!("DEVELOPER_DIR={dev} points to Command Line Tools instead of Xcode"),
            "Unset DEVELOPER_DIR or point it to /Applications/Xcode.app/Contents/Developer for full Metal 4 toolchain support.",
        );
    }

    match xcode_sdk_path {
        Some(expected) if is_clt_path(expected) => DoctorCheck::warn(
            "sdkroot",
            format!("active xcrun macosx SDK points to Command Line Tools ({expected})"),
            "Select Xcode via `sudo xcode-select -s /Applications/Xcode.app/Contents/Developer` for offline Metal compilation.",
        ),
        Some(expected) => DoctorCheck::ok(
            "sdkroot",
            format!("SDKROOT unset; active Xcode macosx SDK is {expected}"),
        ),
        None => DoctorCheck::ok("sdkroot", "SDKROOT unset"),
    }
}

fn check_sdkroot() -> DoctorCheck {
    let xcode_sdk = probe_xcode_macosx_sdk_path();
    check_sdkroot_with(&|k| std::env::var(k).ok(), xcode_sdk.as_deref())
}

fn check_metal_device() -> DoctorCheck {
    match pmetal_metal::context::MetalContext::global() {
        Ok(ctx) => {
            let props = ctx.properties();
            DoctorCheck::ok(
                "metal",
                format!(
                    "{} ({:?}, {} GPU cores, {:.1} GB working set)",
                    props.name,
                    props.gpu_family,
                    props.gpu_core_count,
                    props.recommended_working_set_size as f64 / (1024.0 * 1024.0 * 1024.0),
                ),
            )
        }
        Err(e) => DoctorCheck::fail(
            "metal",
            format!("Metal device unavailable: {e}"),
            "Ensure you are running on Apple Silicon outside a GPU-blocked sandbox.",
        ),
    }
}

fn check_metallib() -> DoctorCheck {
    let colocated: Vec<std::path::PathBuf> = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|d| d.join("mlx.metallib")))
        .into_iter()
        .collect();
    let sha256 = crate::EMBEDDED_METALLIB_SHA256.or(pmetal_runtime::metallib::BUILT_SHA256);
    let mut skipped: Vec<String> = Vec::new();
    let found = pmetal_runtime::metallib::locate(sha256, &colocated, |path, err| {
        skipped.push(format!("{}: {err}", path.display()));
    });
    match found {
        Some(located) => match pmetal_runtime::inline_array::validate_metallib(&located.path) {
            Ok(()) => DoctorCheck::ok(
                "metallib",
                format!(
                    "{} (MLX {})",
                    located.path.display(),
                    pmetal_runtime::metallib::MLX_REVISION
                ),
            ),
            Err(e) => DoctorCheck::fail(
                "metallib",
                format!(
                    "mlx.metallib at {} failed validation: {e}",
                    located.path.display()
                ),
                "Reinstall pmetal or set PMETAL_METALLIB_PATH to a valid mlx.metallib.",
            ),
        },
        None => {
            if crate::EMBEDDED_METALLIB_SHA256.is_some() {
                DoctorCheck::warn(
                    "metallib",
                    format!(
                        "no extracted mlx.metallib found yet (embedded copy present for MLX {})",
                        pmetal_runtime::metallib::MLX_REVISION
                    ),
                    "Run any GPU command once to extract the embedded metallib into ~/.cache/pmetal/lib.",
                )
            } else {
                let detail = if skipped.is_empty() {
                    "no mlx.metallib found and none embedded".to_string()
                } else {
                    format!("no valid mlx.metallib found ({})", skipped.join("; "))
                };
                DoctorCheck::fail(
                    "metallib",
                    detail,
                    "Set PMETAL_METALLIB_PATH to the mlx.metallib built with this MLX revision, or reinstall pmetal.",
                )
            }
        }
    }
}

fn check_memory() -> DoctorCheck {
    let total = pmetal_runtime::memory::get_system_memory();
    let stats = pmetal_runtime::memory::get_memory_stats();
    let total_gb = total
        .map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or_else(|| stats.total_gb());
    let avail_gb = stats.available_gb();
    if total_gb <= 0.0 {
        DoctorCheck::warn(
            "memory",
            "could not determine system unified memory",
            "Run `pmetal info` to verify hardware detection.",
        )
    } else if total_gb < 8.0 {
        DoctorCheck::warn(
            "memory",
            format!("{total_gb:.1} GB total unified memory (tight for most models)"),
            "Use small 4-bit quantized models (<= 3B) for best stability.",
        )
    } else if avail_gb > 0.0 && avail_gb < 2.0 {
        DoctorCheck::warn(
            "memory",
            format!("{total_gb:.1} GB total, only {avail_gb:.1} GB currently available"),
            "Close unused memory-heavy apps before loading models.",
        )
    } else {
        DoctorCheck::ok("memory", format!("{total_gb:.1} GB total unified memory"))
    }
}

fn check_disk_space(cache_dir: &Path) -> DoctorCheck {
    let target = if cache_dir.exists() {
        cache_dir
    } else {
        cache_dir
            .parent()
            .filter(|p| p.exists())
            .unwrap_or_else(|| Path::new("/"))
    };
    let output = std::process::Command::new("df")
        .args(["-k", &target.to_string_lossy()])
        .output();
    match output {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if let Some(avail_kb) = parse_df_available_kb(&stdout) {
                let avail_gb = avail_kb as f64 / (1024.0 * 1024.0);
                if avail_gb < 5.0 {
                    DoctorCheck::warn(
                        "disk",
                        format!("only {avail_gb:.1} GB free at {}", target.display()),
                        "Free up disk space before downloading model weights or checkpoints.",
                    )
                } else {
                    DoctorCheck::ok(
                        "disk",
                        format!("{avail_gb:.1} GB free at {}", target.display()),
                    )
                }
            } else {
                DoctorCheck::warn(
                    "disk",
                    format!("could not parse free disk space for {}", target.display()),
                    "Verify available space with `df -h`.",
                )
            }
        }
        _ => DoctorCheck::warn(
            "disk",
            format!("could not check free disk space for {}", target.display()),
            "Verify available space with `df -h`.",
        ),
    }
}

pub(crate) fn parse_df_available_kb(stdout: &str) -> Option<u64> {
    let line = stdout.lines().nth(1)?;
    let cols: Vec<&str> = line.split_whitespace().collect();
    cols.get(3)?.parse::<u64>().ok()
}

fn check_hf_token() -> DoctorCheck {
    // Never log or display the token itself.
    if pmetal_hub::resolve_token(None).is_some() {
        DoctorCheck::ok("hf_token", "Hugging Face token configured")
    } else {
        DoctorCheck::warn(
            "hf_token",
            "no Hugging Face token found (public models work; gated repos require auth)",
            "Set HF_TOKEN or run `hf auth login` to download gated models.",
        )
    }
}

pub(crate) fn check_proxy_loopback(env: &dyn Fn(&str) -> Option<String>) -> DoctorCheck {
    let proxy_set = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]
    .iter()
    .any(|k| env(k).is_some_and(|v| !v.trim().is_empty()));
    if !proxy_set {
        return DoctorCheck::ok("proxy_loopback", "no HTTP proxy configured");
    }
    let no_proxy = env("NO_PROXY")
        .or_else(|| env("no_proxy"))
        .unwrap_or_default();
    let tokens: Vec<String> = no_proxy
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let has_wildcard = tokens.iter().any(|t| t == "*");
    let has_localhost = tokens.iter().any(|t| t == "localhost" || t == ".localhost");
    let has_loopback = tokens
        .iter()
        .any(|t| t == "127.0.0.1" || t == "127.0.0.0/8" || t == "::1");
    if has_wildcard || (has_localhost && has_loopback) {
        DoctorCheck::ok(
            "proxy_loopback",
            format!("NO_PROXY covers loopback ({no_proxy})"),
        )
    } else {
        DoctorCheck::warn(
            "proxy_loopback",
            "HTTP proxy is set without bypassing 127.0.0.1 and localhost",
            "Export NO_PROXY=127.0.0.1,localhost,::1 so local clients reach `pmetal serve` directly.",
        )
    }
}

fn check_port_conflict(port: u16) -> DoctorCheck {
    match TcpListener::bind(("127.0.0.1", port)) {
        Ok(listener) => {
            drop(listener);
            DoctorCheck::ok("port", format!("127.0.0.1:{port} is available"))
        }
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => DoctorCheck::warn(
            "port",
            format!("127.0.0.1:{port} is already in use"),
            format!(
                "Stop the existing listener or run `pmetal serve --port <other>` (checked {port})."
            ),
        ),
        Err(e) => DoctorCheck::warn(
            "port",
            format!("could not probe 127.0.0.1:{port}: {e}"),
            "Check local firewall or sandbox restrictions.",
        ),
    }
}

pub(crate) fn check_mcp_json_at(path: &Path) -> DoctorCheck {
    if !path.exists() {
        return DoctorCheck::ok("mcp_config", format!("not configured ({})", path.display()));
    }
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            return DoctorCheck::fail(
                "mcp_config",
                format!("cannot read {}: {e}", path.display()),
                format!("Check file permissions on {}.", path.display()),
            );
        }
    };
    let parsed: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            return DoctorCheck::fail(
                "mcp_config",
                format!("invalid JSON in {}: {e}", path.display()),
                format!("Fix the JSON syntax in {} or remove it.", path.display()),
            );
        }
    };
    if let Some(servers) = parsed.get("mcpServers") {
        if !servers.is_object() {
            return DoctorCheck::fail(
                "mcp_config",
                format!("`mcpServers` in {} must be a JSON object", path.display()),
                "Wrap server entries in a JSON object under `mcpServers`.",
            );
        }
        let count = servers.as_object().map_or(0, serde_json::Map::len);
        DoctorCheck::ok(
            "mcp_config",
            format!("valid ({count} server(s) in {})", path.display()),
        )
    } else if parsed.is_object() {
        DoctorCheck::ok(
            "mcp_config",
            format!(
                "valid JSON object (no `mcpServers` key in {})",
                path.display()
            ),
        )
    } else {
        DoctorCheck::fail(
            "mcp_config",
            format!("{} must contain a top-level JSON object", path.display()),
            "Replace contents with `{\"mcpServers\": {}}`.",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_codes_reflect_worst_severity() {
        assert_eq!(
            DoctorReport::from_checks(vec![DoctorCheck::ok("a", "ok")]).exit_code,
            0
        );
        assert_eq!(
            DoctorReport::from_checks(vec![
                DoctorCheck::ok("a", "ok"),
                DoctorCheck::warn("b", "warn", "fix b"),
            ])
            .exit_code,
            2
        );
        assert_eq!(
            DoctorReport::from_checks(vec![
                DoctorCheck::warn("b", "warn", "fix b"),
                DoctorCheck::fail("c", "fail", "fix c"),
            ])
            .exit_code,
            1
        );
    }

    #[test]
    fn proxy_loopback_check_detects_missing_bypass() {
        let no_proxy = |_: &str| None;
        assert_eq!(check_proxy_loopback(&no_proxy).status, CheckStatus::Ok);

        let missing = |k: &str| match k {
            "HTTP_PROXY" => Some("http://proxy.internal:3128".to_string()),
            _ => None,
        };
        let r = check_proxy_loopback(&missing);
        assert_eq!(r.status, CheckStatus::Warn);
        assert!(r.fix.is_some());

        let covered = |k: &str| match k {
            "HTTPS_PROXY" => Some("http://proxy.internal:3128".to_string()),
            "NO_PROXY" => Some("localhost,127.0.0.1".to_string()),
            _ => None,
        };
        assert_eq!(check_proxy_loopback(&covered).status, CheckStatus::Ok);
    }

    #[test]
    fn mcp_json_validation_catches_invalid_and_non_object_configs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("mcp.json");
        assert_eq!(check_mcp_json_at(&missing).status, CheckStatus::Ok);

        std::fs::write(&missing, "{bad").expect("write");
        assert_eq!(check_mcp_json_at(&missing).status, CheckStatus::Fail);

        std::fs::write(&missing, r#"{"mcpServers": []}"#).expect("write");
        assert_eq!(check_mcp_json_at(&missing).status, CheckStatus::Fail);

        std::fs::write(&missing, r#"{"mcpServers": {"demo": {"command": "echo"}}}"#)
            .expect("write");
        let ok = check_mcp_json_at(&missing);
        assert_eq!(ok.status, CheckStatus::Ok);
        assert!(ok.message.contains("1 server"));
    }

    #[test]
    fn parses_df_available_kb_output() {
        let sample = "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/disk3s5 971350180 400000000 500000000 45% /\n";
        assert_eq!(parse_df_available_kb(sample), Some(500_000_000));
    }

    #[test]
    fn format_report_includes_tags_and_fix_hints() {
        let report = DoctorReport::from_checks(vec![
            DoctorCheck::ok("platform", "macos (aarch64)"),
            DoctorCheck::warn("hf_token", "missing", "Set HF_TOKEN"),
        ]);
        let text = format_report_text(&report);
        assert!(text.contains("[OK]"));
        assert!(text.contains("[WARN]"));
        assert!(text.contains("Fix: Set HF_TOKEN"));
        assert!(text.contains("exit 2"));
    }

    #[test]
    fn sdkroot_check_detects_clt_vs_xcode_trap() {
        let xcode_sdk = "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk";
        let clt_sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX27.3.sdk";

        // Unset SDKROOT with Xcode active -> OK.
        let unset_env = |_: &str| None;
        let ok = check_sdkroot_with(&unset_env, Some(xcode_sdk));
        assert_eq!(ok.status, CheckStatus::Ok);
        assert!(ok.message.contains("SDKROOT unset"));

        // Matching SDKROOT -> OK.
        let matching_env = |k: &str| (k == "SDKROOT").then(|| xcode_sdk.to_string());
        let ok_match = check_sdkroot_with(&matching_env, Some(xcode_sdk));
        assert_eq!(ok_match.status, CheckStatus::Ok);

        // CLT SDKROOT diverging from Xcode SDK -> WARN mentioning 83x slowdown & unset fix.
        let clt_env = |k: &str| (k == "SDKROOT").then(|| clt_sdk.to_string());
        let warn = check_sdkroot_with(&clt_env, Some(xcode_sdk));
        assert_eq!(warn.status, CheckStatus::Warn);
        assert!(warn.message.contains("83x"), "got: {}", warn.message);
        assert!(
            warn.fix
                .as_deref()
                .is_some_and(|f| f.contains("unset SDKROOT")),
            "fix: {:?}",
            warn.fix
        );

        // DEVELOPER_DIR pointing to CLT -> WARN.
        let dev_clt = |k: &str| {
            (k == "DEVELOPER_DIR").then(|| "/Library/Developer/CommandLineTools".to_string())
        };
        let dev_warn = check_sdkroot_with(&dev_clt, Some(xcode_sdk));
        assert_eq!(dev_warn.status, CheckStatus::Warn);
    }
}
