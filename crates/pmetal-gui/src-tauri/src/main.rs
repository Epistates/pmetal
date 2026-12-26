#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--check-bundle")) {
        return check_bundle();
    }
    pmetal_gui_lib::run();
    Ok(())
}

/// Exercise the installed executable and its resources without starting a
/// window, opening the keychain, or requiring a GPU on the packaging host.
fn check_bundle() -> Result<(), Box<dyn std::error::Error>> {
    use pmetal_runtime::{inline_array::validate_metallib, metallib};
    use pmetal_supervisor::{BinarySource, inspect_binary, locate_pmetal_binary_with_source};

    let (cli, source) = locate_pmetal_binary_with_source()?;
    if source != BinarySource::Sidecar {
        return Err(format!(
            "expected a bundled CLI, found {} via {source:?}",
            cli.display()
        )
        .into());
    }
    let resources = cli
        .parent()
        .and_then(|p| p.parent())
        .ok_or("missing Contents directory")?
        .join("Resources");
    let library = resources.join("mlx.metallib");
    validate_metallib(&library)?;
    let sha = metallib::BUILT_SHA256.ok_or("desktop build has no Metal library digest")?;
    if metallib::sha256_file(&library)? != sha {
        return Err(format!("{} differs from the desktop MLX build", library.display()).into());
    }
    let worker = resources.join("epichord");
    validate_metallib(&worker.join("mlx.metallib"))?;
    if !std::process::Command::new(worker.join("epichord"))
        .arg("--version")
        .status()?
        .success()
    {
        return Err("bundled Epichord failed to start".into());
    }

    let info = inspect_binary(Ok((cli, source)));
    let reported = info.version.as_deref().unwrap_or_default();
    let version = env!("CARGO_PKG_VERSION");
    if reported.split_whitespace().nth(1) != Some(version) {
        return Err(format!("expected pmetal {version}, got {reported:?}").into());
    }
    for command in ["infer", "train", "serve", "mcp", "speak"] {
        if !info.subcommands.iter().any(|name| name == command) {
            return Err(format!("bundled CLI is missing {command}").into());
        }
    }
    println!("Verified PMetal {version} desktop resources and {reported}");
    Ok(())
}
