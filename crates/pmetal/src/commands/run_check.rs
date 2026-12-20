//! `pmetal start`: preflight readiness check (`--check`) and zero-arg interactive launcher helper.

use std::io::{BufRead as _, IsTerminal as _, Write as _};
use std::net::TcpListener;
use std::path::Path;

use pmetal_hub::fit::{DeviceSpec, estimate_fit, model_spec_from_dir};
use serde::Serialize;

/// CLI arguments for `pmetal start`.
#[derive(clap::Args, Debug, Clone)]
pub struct StartArgs {
    /// Run non-interactive readiness checks and print a pass/fail summary.
    #[arg(long)]
    pub check: bool,

    /// Optional local model directory or cached Hugging Face model ID to preflight.
    #[arg(short, long)]
    pub model: Option<String>,

    /// Target host for serve port preflight.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// Target port for serve port preflight.
    #[arg(long, default_value = "8080")]
    pub port: u16,

    /// Emit JSON output (used with `--check`).
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PreflightItem {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PreflightSummary {
    pub ready: bool,
    pub items: Vec<PreflightItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub command_hint: String,
}

/// Entry point for `pmetal start`.
pub(crate) fn run_start(args: StartArgs) -> anyhow::Result<()> {
    if args.check {
        let summary = run_preflight(args.model.as_deref(), &args.host, args.port);
        if args.json {
            println!("{}", serde_json::to_string_pretty(&summary)?);
        } else {
            println!("PMetal Start Preflight");
            println!("======================");
            for item in &summary.items {
                println!(
                    "[{}] {:<14} {}",
                    if item.ok { "OK" } else { "FAIL" },
                    item.name,
                    item.detail
                );
            }
            println!("Next: {}", summary.command_hint);
        }
        if !summary.ready {
            anyhow::bail!("start preflight failed");
        }
        return Ok(());
    }

    let cached = pmetal_hub::list_cached_models();
    let repo_ids: Vec<String> = cached.iter().map(|m| m.repo_id.clone()).collect();
    if !std::io::stdin().is_terminal() {
        print!(
            "{}",
            format_noninteractive_summary(&repo_ids, args.model.as_deref(), args.port)
        );
        return Ok(());
    }

    run_interactive_picker(&cached, args.model.as_deref(), args.port)
}

pub(crate) fn run_preflight(model: Option<&str>, host: &str, port: u16) -> PreflightSummary {
    let mut items = Vec::new();

    // 1. Metal device
    let device = match pmetal_metal::context::MetalContext::global() {
        Ok(ctx) => {
            let props = ctx.properties();
            items.push(PreflightItem {
                name: "metal",
                ok: true,
                detail: format!(
                    "{} ({:.1} GB working set)",
                    props.name,
                    props.recommended_working_set_size as f64 / (1024.0 * 1024.0 * 1024.0)
                ),
            });
            Some(DeviceSpec::from_device(
                props.recommended_working_set_size,
                props.memory_bandwidth_gbps,
                props.has_unified_memory,
            ))
        }
        Err(e) => {
            items.push(PreflightItem {
                name: "metal",
                ok: false,
                detail: format!("unavailable: {e}"),
            });
            None
        }
    };

    // 2. Metallib presence (located or embedded)
    let colocated: Vec<std::path::PathBuf> = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|d| d.join("mlx.metallib")))
        .into_iter()
        .collect();
    let sha256 = crate::EMBEDDED_METALLIB_SHA256.or(pmetal_runtime::metallib::BUILT_SHA256);
    let metallib_ok = pmetal_runtime::metallib::locate(sha256, &colocated, |_, _| {}).is_some()
        || crate::EMBEDDED_METALLIB_SHA256.is_some();
    items.push(PreflightItem {
        name: "metallib",
        ok: metallib_ok,
        detail: if metallib_ok {
            format!("ready (MLX {})", pmetal_runtime::metallib::MLX_REVISION)
        } else {
            "missing mlx.metallib (set PMETAL_METALLIB_PATH)".to_string()
        },
    });

    // 3. Port bindability
    let bind_addr = format!("{host}:{port}");
    match TcpListener::bind(&bind_addr) {
        Ok(l) => {
            drop(l);
            items.push(PreflightItem {
                name: "port",
                ok: true,
                detail: format!("{bind_addr} is free"),
            });
        }
        Err(e) => {
            items.push(PreflightItem {
                name: "port",
                ok: false,
                detail: format!("{bind_addr} unavailable: {e}"),
            });
        }
    }

    // 4. Optional model directory check & fit summary
    let resolved_label = model.map(str::to_string);
    if let Some(m) = model {
        let local = Path::new(m);
        let target_dir = if local.is_dir() {
            Some(local.to_path_buf())
        } else if pmetal_hub::is_hf_id(m) {
            pmetal_hub::find_cached_model(m)
        } else {
            None
        };
        match target_dir {
            Some(dir) => {
                let report = pmetal_hub::verify_model_dir(&dir);
                if report.is_complete() {
                    let fit_note = match (device.as_ref(), model_spec_from_dir(&dir)) {
                        (Some(dev), Some(spec)) => {
                            let est = estimate_fit(&spec, dev);
                            format!(
                                ", fit={} ({:.1}/{:.1} GB)",
                                est.fit_level.label(),
                                est.total_required_gb,
                                est.available_gb
                            )
                        }
                        _ => String::new(),
                    };
                    items.push(PreflightItem {
                        name: "model",
                        ok: true,
                        detail: format!("complete at {}{fit_note}", dir.display()),
                    });
                } else {
                    items.push(PreflightItem {
                        name: "model",
                        ok: false,
                        detail: format!(
                            "incomplete at {} ({} problem(s))",
                            dir.display(),
                            report.problems.len()
                        ),
                    });
                }
            }
            None => {
                items.push(PreflightItem {
                    name: "model",
                    ok: false,
                    detail: format!("not found locally or in cache: {m}"),
                });
            }
        }
    } else {
        let cached = pmetal_hub::list_cached_models();
        items.push(PreflightItem {
            name: "models",
            ok: true,
            detail: format!("{} cached model(s) found", cached.len()),
        });
    }

    let ready = items.iter().all(|i| i.ok);
    let command_hint = match model {
        Some(m) => format!("pmetal serve --model {m} --port {port}"),
        None => format!("pmetal serve --model <MODEL> --port {port}"),
    };
    PreflightSummary {
        ready,
        items,
        model: resolved_label,
        command_hint,
    }
}

pub(crate) fn format_noninteractive_summary(
    cached_repo_ids: &[String],
    model: Option<&str>,
    port: u16,
) -> String {
    let mut out = String::from("PMetal Start (non-interactive stdin; skipping prompt)\n");
    if let Some(m) = model {
        out.push_str(&format!("Selected model: {m}\n"));
        out.push_str(&format!("Run: pmetal serve --model {m} --port {port}\n"));
        return out;
    }
    if cached_repo_ids.is_empty() {
        out.push_str("No cached models found.\n");
        out.push_str("Next: pmetal search \"qwen 0.6b\" --download\n");
    } else {
        out.push_str(&format!("Cached models ({}):\n", cached_repo_ids.len()));
        for repo_id in cached_repo_ids.iter().take(10) {
            out.push_str(&format!("  - {repo_id}\n"));
        }
        out.push_str(&format!(
            "Next: pmetal serve --model {} --port {port}\n",
            cached_repo_ids[0]
        ));
    }
    out
}

fn run_interactive_picker(
    cached: &[pmetal_hub::CachedModel],
    model: Option<&str>,
    port: u16,
) -> anyhow::Result<()> {
    if let Some(m) = model {
        println!("Ready to start with `{m}`:");
        println!("  pmetal serve --model {m} --port {port}");
        println!("  pmetal run {m}");
        return Ok(());
    }
    if cached.is_empty() {
        println!("No cached models found yet.");
        println!("Try: pmetal search \"qwen 0.6b\" --download");
        return Ok(());
    }
    let shown: Vec<_> = cached.iter().take(10).collect();
    println!("Select a cached model to configure (Enter to cancel):");
    for (idx, m) in shown.iter().enumerate() {
        println!("  [{}] {}", idx + 1, m.repo_id);
    }
    print!("Choice [1-{}]: ", shown.len());
    std::io::stdout().flush()?;

    let mut line = String::new();
    let n = std::io::stdin().lock().read_line(&mut line)?;
    if n == 0 || line.trim().is_empty() {
        println!("Cancelled.");
        return Ok(());
    }
    let idx: usize = match line.trim().parse::<usize>() {
        Ok(i) if i >= 1 && i <= shown.len() => i - 1,
        _ => anyhow::bail!("invalid selection `{}`", line.trim()),
    };
    let chosen = &shown[idx].repo_id;
    println!("\nSelected: {chosen}");
    println!("Serve:    pmetal serve --model {chosen} --port {port}");
    println!("Chat:     pmetal run {chosen}");
    println!("Preflight: pmetal start --check --model {chosen} --port {port}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noninteractive_summary_lists_cached_models_without_blocking() {
        let cached = vec!["Qwen/Qwen3-0.6B".to_string()];
        let out = format_noninteractive_summary(&cached, None, 8080);
        assert!(out.contains("non-interactive"));
        assert!(out.contains("Qwen/Qwen3-0.6B"));
        assert!(out.contains("pmetal serve --model Qwen/Qwen3-0.6B --port 8080"));
    }

    #[test]
    fn noninteractive_summary_handles_empty_cache() {
        let out = format_noninteractive_summary(&[], None, 8080);
        assert!(out.contains("No cached models found."));
        assert!(out.contains("pmetal search"));
    }

    #[test]
    fn preflight_detects_missing_model_and_reports_port() {
        let summary = run_preflight(Some("/nonexistent/model/dir/xyz"), "127.0.0.1", 0);
        assert!(!summary.ready);
        assert!(
            summary
                .items
                .iter()
                .any(|i| i.name == "model" && !i.ok && i.detail.contains("not found"))
        );
        assert!(summary.items.iter().any(|i| i.name == "port" && i.ok));
    }
}
