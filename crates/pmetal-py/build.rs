use std::env;

fn main() {
    pyo3_build_config::add_extension_module_link_args();
    println!("cargo:rerun-if-env-changed=DEP_PMETAL_RUNTIME_MIN_MACOS");
    println!("cargo:rerun-if-env-changed=DEP_PMETAL_RUNTIME_MLX_RELOCATABLE");
    println!("cargo:rerun-if-env-changed=PMETAL_MLX_RELOCATABLE");
    println!("cargo:rerun-if-env-changed=PMETAL_MLX_STATIC");
    emit_deployment_target();
    emit_relocatable_rpath();
}

/// Stamp the extension with the macOS floor the bridge was built against, so it
/// advertises what it actually needs (MLX does not run before macOS 14)
/// instead of rustc's default of 11.0.
///
/// A link arg and not `MACOSX_DEPLOYMENT_TARGET` in `.cargo/config.toml`:
/// `[env]` reaches host proc macros too, and stamping those breaks the build
/// under Xcode 27 (#29). A link arg from here applies to this package's
/// artifacts and nothing else, as in the `pmetal` crate's own build script.
fn emit_deployment_target() {
    let Ok(min_macos) = env::var("DEP_PMETAL_RUNTIME_MIN_MACOS") else {
        return;
    };
    println!("cargo:rustc-link-arg=-mmacosx-version-min={min_macos}");
}

/// When linking dynamically against a relocatable `libpmetal_mlx.dylib`, search
/// `pmetal/_bin` relative to the extension module so both `pmetal.pmetal` and
/// `pmetal/_bin/pmetal` share one bundled `libpmetal_mlx.dylib`.
fn emit_relocatable_rpath() {
    let explicit_static =
        env::var("PMETAL_MLX_STATIC").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if explicit_static {
        return;
    }
    let relocatable = env::var("DEP_PMETAL_RUNTIME_MLX_RELOCATABLE").as_deref() == Ok("1")
        || env::var("PMETAL_MLX_RELOCATABLE")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if relocatable {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/_bin");
    }
}
