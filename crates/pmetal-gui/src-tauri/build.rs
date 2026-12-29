//! Declares the app's commands to Tauri, so the capability file can allow them
//! one by one.
//!
//! Without this every `#[tauri::command]` is callable from every window. With
//! it each command has an `allow-<name>` permission, and a window can call
//! only those its capability lists. The list is read from `src/commands/`
//! (every function under `#[tauri::command]`), so a new command is declared by
//! being written, and a test keeps the capability file and the handler list
//! in step with it.

fn main() {
    let commands_dir = std::path::Path::new("src/commands");
    println!("cargo:rerun-if-changed=src/commands");
    let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(commands_dir)
        .expect("src/commands directory is readable")
        .map(|entry| entry.expect("src/commands entry is readable").path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("rs"))
        .collect();
    paths.sort();

    let mut names = Vec::new();
    for path in paths {
        println!("cargo:rerun-if-changed={}", path.display());
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("{} is readable: {err}", path.display()));
        names.extend(command_names(&source));
    }
    names.sort();
    names.dedup();
    // Tauri wants the names for the life of the program; the build script's
    // is a few milliseconds.
    let commands: &'static [&'static str] = Box::leak(
        names
            .into_iter()
            .map(|name| &*Box::leak(name.into_boxed_str()))
            .collect::<Vec<&'static str>>()
            .into_boxed_slice(),
    );
    tauri_build::try_build(
        tauri_build::Attributes::new()
            .app_manifest(tauri_build::AppManifest::new().commands(commands)),
    )
    .expect("failed to run the Tauri build script");

    emit_relocatable_mlx_rpath();
}

/// Add `Contents/Frameworks` to the GUI executable's `LC_RPATH` when built
/// with a shared relocatable `libpmetal_mlx.dylib`.
fn emit_relocatable_mlx_rpath() {
    println!("cargo:rerun-if-env-changed=PMETAL_MLX_RELOCATABLE");
    println!("cargo:rerun-if-env-changed=PMETAL_MLX_STATIC");
    let explicit_static = std::env::var("PMETAL_MLX_STATIC")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let relocatable = std::env::var("PMETAL_MLX_RELOCATABLE")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if relocatable && !explicit_static {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Frameworks");
    }
}

/// The names of the functions under `#[tauri::command]`.
fn command_names(source: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut lines = source.lines();
    while let Some(line) = lines.next() {
        if line.trim() != "#[tauri::command]" {
            continue;
        }
        for next in lines.by_ref() {
            let next = next.trim();
            if let Some(rest) = next
                .strip_prefix("pub async fn ")
                .or_else(|| next.strip_prefix("pub fn "))
            {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                names.push(name);
                break;
            }
        }
    }
    names
}
