use cmake::Config;
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

/// The MLX revision this crate builds against, tag or commit.
///
/// Currently pinned to upstream `main` commit `dc57a469` (MLX `0.34.0`,
/// awaiting the `v0.34.0` release tag): see `cmake/CMakeLists.txt`.
const BUNDLED_MLX_GIT_TAG: &str = "dc57a4699930bb992b7add01b652207a27971dea";

// ── Deployment target ──────────────────────────────────────────────────────

/// The macOS floor for everything this crate produces.
///
/// This is the only place it is set. It deliberately does *not* live in
/// `.cargo/config.toml` under `[env]`, which would also stamp host proc-macro
/// dylibs and make them unloadable under Xcode 27 (#29). An ambient
/// `MACOSX_DEPLOYMENT_TARGET` may still raise it, never lower it.
#[cfg(target_os = "macos")]
fn resolve_deployment_target() -> String {
    const MLX_MIN_MACOS: (u32, u32) = (14, 0);
    if let Ok(val) = env::var("MACOSX_DEPLOYMENT_TARGET") {
        let parts: Vec<u32> = val.split('.').filter_map(|s| s.parse().ok()).collect();
        let major = parts.first().copied().unwrap_or(0);
        let minor = parts.get(1).copied().unwrap_or(0);
        if (major, minor) >= MLX_MIN_MACOS {
            return val;
        }
    }
    format!("{}.{}", MLX_MIN_MACOS.0, MLX_MIN_MACOS.1)
}

// ── Clang runtime (___isPlatformVersionAtLeast) ───────────────────────────

fn find_clang_rt_path() -> Option<String> {
    let output = Command::new("xcode-select")
        .args(["--print-path"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let developer_dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let toolchain_base = format!(
        "{}/Toolchains/XcodeDefault.xctoolchain/usr/lib/clang",
        developer_dir
    );
    let clang_dir = std::fs::read_dir(&toolchain_base).ok()?;
    for entry in clang_dir.flatten() {
        let darwin_path = entry.path().join("lib/darwin");
        if darwin_path.join("libclang_rt.osx.a").exists() {
            return Some(darwin_path.to_string_lossy().to_string());
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn emit_mlx_rpath(path: &str) {
    println!("cargo:rustc-link-arg=-Wl,-rpath,{path}");
}

/// Rewrite the `LC_ID_DYLIB` install name of a Mach-O dylib to `install_name`
/// and ad-hoc re-sign it so Apple Silicon dyld accepts the modified binary.
///
/// A dylib that already carries the name is left alone. The build script
/// watches the library it links (see `emit_link_inputs_rerun`), so rewriting
/// it on every run would make every build rerun this script.
#[cfg(target_os = "macos")]
fn set_dylib_install_name_to(dylib: &std::path::Path, install_name: &str) -> bool {
    if !dylib.exists() {
        return false;
    }
    let current = Command::new("otool")
        .arg("-D")
        .arg(dylib)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).into_owned());
    if current.is_some_and(|text| text.lines().nth(1) == Some(install_name)) {
        return true;
    }
    let status = Command::new("install_name_tool")
        .args(["-id", install_name, &dylib.display().to_string()])
        .status();
    match status {
        Ok(s) if s.success() => {
            let _ = Command::new("codesign")
                .args(["--force", "--sign", "-", &dylib.display().to_string()])
                .status();
            return true;
        }
        Ok(s) => println!(
            "cargo:warning=install_name_tool -id {install_name} {} failed: {s}",
            dylib.display()
        ),
        Err(e) => println!(
            "cargo:warning=install_name_tool -id {install_name} {} errored: {e}",
            dylib.display()
        ),
    }
    false
}

/// Rewrite the `LC_ID_DYLIB` install name of a Mach-O dylib to its absolute
/// path so downstream binaries record that absolute path in their
/// `LC_LOAD_DYLIB` and dyld resolves without any `@rpath` / `DYLD_*` help.
///
/// Cargo's `cargo:rustc-link-arg=-Wl,-rpath,…` applies only to this crate's
/// own artifacts — it does not propagate to downstream bins. Rewriting the
/// dylib's own install name is the one setting that every dependent binary
/// inherits.
#[cfg(target_os = "macos")]
fn set_dylib_install_name(dylib: &std::path::Path) -> bool {
    set_dylib_install_name_to(dylib, &dylib.display().to_string())
}

#[cfg(target_os = "macos")]
const RELOCATABLE_MLX_LIB_NAME: &str = "pmetal_mlx";

#[cfg(target_os = "macos")]
fn relocatable_mlx_dylib_name() -> &'static str {
    "libpmetal_mlx.dylib"
}

/// Stage a relocatable copy of `src_dylib` inside `OUT_DIR/relocatable/` as
/// `libpmetal_mlx.dylib` with `LC_ID_DYLIB` set to `@rpath/libpmetal_mlx.dylib`,
/// leaving the cached `PMETAL_MLX_PREFIX` copy completely untouched.
#[cfg(target_os = "macos")]
fn stage_relocatable_dylib(src_dylib: &Path) -> PathBuf {
    let stage_dir =
        PathBuf::from(env::var("OUT_DIR").expect("Cargo sets OUT_DIR")).join("relocatable");
    std::fs::create_dir_all(&stage_dir).expect("Failed to create OUT_DIR/relocatable");
    let dst = stage_dir.join(relocatable_mlx_dylib_name());
    let needs_copy = match (std::fs::metadata(src_dylib), std::fs::metadata(&dst)) {
        (Ok(sm), Ok(dm)) => sm.len() != dm.len() || sm.modified().ok() > dm.modified().ok(),
        _ => true,
    };
    if needs_copy {
        std::fs::copy(src_dylib, &dst).unwrap_or_else(|e| {
            panic!(
                "Failed to stage relocatable {} -> {}: {e}",
                src_dylib.display(),
                dst.display()
            )
        });
    }
    assert!(
        set_dylib_install_name_to(&dst, "@rpath/libpmetal_mlx.dylib"),
        "failed to stamp @rpath/libpmetal_mlx.dylib install name on staged {}",
        dst.display()
    );
    dst
}

/// Publish a key dependents read as `DEP_PMETAL_RUNTIME_<KEY>`.
///
/// The separator has to be `::`. `cargo:metadata=k=v` is the *old* one-key
/// form, so cargo reads the key as `metadata` and the value as the whole
/// `k=v` string: every call lands on `DEP_PMETAL_RUNTIME_METADATA` and the last
/// one wins. That is why `pmetal/build.rs` never found `DEP_PMETAL_RUNTIME_*`
/// and always fell through to scanning sibling build directories.
fn emit_bridge_metadata(key: &str, value: impl AsRef<str>) {
    println!("cargo::metadata={key}={}", value.as_ref());
}

// ── Staging + CMake build ─────────────────────────────────────────────────
//
// Since MLX v0.32 the metallib override is upstream API
// (mlx::core::metal::set_metallib_path), called from the bridge at startup —
// the vendored MLX checkout is built exactly as shipped, no patches.

/// Stage the minimal CMakeLists.txt into OUT_DIR. Returns the staged directory path.
fn prepare_cmake_source() -> PathBuf {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let staged = out_dir.join("bridge-cmake-staged");

    // Always re-stage so edits are picked up on rebuild
    if staged.exists() {
        std::fs::remove_dir_all(&staged).expect("Failed to clean staged cmake dir");
    }
    std::fs::create_dir_all(&staged).expect("Failed to create staged cmake dir");

    // Stage CMakeLists.txt
    let cmake_src =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("cmake/CMakeLists.txt");
    let cmake_content =
        std::fs::read_to_string(&cmake_src).expect("Failed to read cmake/CMakeLists.txt");

    // Guard: the cmake tag must match BUNDLED_MLX_GIT_TAG so version bumps
    // cannot silently build a different MLX than the one this crate targets.
    let expected_line = format!("GIT_TAG {BUNDLED_MLX_GIT_TAG}");
    let expected_closed = format!("GIT_TAG {BUNDLED_MLX_GIT_TAG})");
    assert!(
        cmake_content.lines().any(|line| {
            let trimmed = line.trim();
            trimmed == expected_line || trimmed == expected_closed
        }),
        "cmake/CMakeLists.txt GIT_TAG does not match BUNDLED_MLX_GIT_TAG {BUNDLED_MLX_GIT_TAG}"
    );
    std::fs::write(staged.join("CMakeLists.txt"), cmake_content)
        .expect("Failed to write staged CMakeLists.txt");

    // Stage patch_nax.cmake alongside CMakeLists.txt so FetchContent's
    // PATCH_COMMAND resolves `${CMAKE_CURRENT_SOURCE_DIR}/patch_nax.cmake`.
    let patch_src =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("cmake/patch_nax.cmake");
    let patch_content =
        std::fs::read_to_string(&patch_src).expect("Failed to read cmake/patch_nax.cmake");
    std::fs::write(staged.join("patch_nax.cmake"), patch_content)
        .expect("Failed to write staged patch_nax.cmake");

    staged
}

// ── PMETAL_MLX_PREFIX: per-tag persistent MLX build cache ─────────────────
//
// When PMETAL_MLX_PREFIX is set to a directory, a fingerprint-matched
// pre-built MLX in that directory is reused and cmake is skipped entirely.
// Otherwise MLX is built as usual, and the result is copied into the
// prefix for reuse on the next invocation. CI mounts it via actions/cache
// keyed on BUNDLED_MLX_GIT_TAG; locally .cargo/config.toml points it at
// target/mlx-prefix, so every pmetal-runtime variant shares one build.
//
// Each fingerprint gets its own slot, `<prefix>/<mlx_prefix_slot()>/`:
//   .mlx-version         — fingerprint string (tag + feature flags)
//   lib/libmlx.dylib     — MLX dynamic library (or libmlx.so elsewhere)
//   lib/mlx.metallib     — compiled Metal kernels (when metal feature on)
//   include/mlx/**/*.h   — MLX public + internal headers
//
// The fingerprint bakes in the feature flags and the link kind so a metal
// build never aliases a no-metal one. The Rust profile isn't part of it:
// MLX is built the same way for debug and release (see `run_cmake_build`),
// so both profiles share one slot.

fn mlx_source_override() -> Option<PathBuf> {
    env::var_os("PMETAL_MLX_SRC_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn mlx_revision_id() -> String {
    if let Some(src_dir) = mlx_source_override() {
        if let Ok(out) = Command::new("git")
            .args(["-C", &src_dir.display().to_string(), "rev-parse", "HEAD"])
            .output()
            && out.status.success()
        {
            let rev = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if !rev.is_empty() {
                return format!("local-{rev}");
            }
        }
        let version_bytes = std::fs::read(src_dir.join("mlx/version.h")).unwrap_or_default();
        return format!("local-{}", &sha256_hex(&version_bytes)[..16]);
    }
    BUNDLED_MLX_GIT_TAG.to_string()
}

fn mlx_fingerprint() -> String {
    let metal = cfg!(feature = "metal") as u8;
    let accelerate = cfg!(feature = "accelerate") as u8;
    let target = env::var("TARGET").unwrap_or_else(|_| "unknown-target".to_string());
    // An attribute, not `cfg!`: both arms of a `cfg!` must compile, and
    // `resolve_deployment_target` exists only on macOS (docs.rs runs this
    // script on Linux).
    #[cfg(target_os = "macos")]
    let deployment = resolve_deployment_target();
    #[cfg(not(target_os = "macos"))]
    let deployment = "n/a".to_string();
    let os = if cfg!(target_os = "macos") {
        "macos"
    } else {
        "other"
    };
    // Static vs shared changes which artifact lands in the prefix (libmlx.a vs
    // libmlx.dylib), so it has to be part of the key or a cached prefix from
    // the other mode gets reused.
    let static_mlx = mlx_static_requested() as u8;
    // The CMake recipe also pins Metal-cpp and NAX patch logic independently of MLX.
    let mut recipe_bytes = include_bytes!("cmake/CMakeLists.txt").to_vec();
    recipe_bytes.extend_from_slice(include_bytes!("cmake/patch_nax.cmake"));
    let recipe = sha256_hex(&recipe_bytes);
    format!(
        "{tag};target={target};macos_deployment={deployment};metal={metal};accelerate={accelerate};static={static_mlx};os={os};recipe={recipe}",
        tag = mlx_revision_id()
    )
}

fn fingerprint_without_recipe(fp: &str) -> &str {
    fp.rsplit_once(";recipe=").map_or(fp, |(prefix, _)| prefix)
}

/// The prefix subdirectory for this build's fingerprint: its 64-bit FNV-1a
/// hash in hex. Stable across runs and Rust versions, which `DefaultHasher`
/// doesn't promise.
fn mlx_prefix_slot() -> String {
    let hash = mlx_fingerprint()
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    format!("{hash:016x}")
}

fn mlx_dylib_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "libmlx.dylib"
    } else {
        "libmlx.so"
    }
}

fn validate_cached_mlx_dir(prefix: &std::path::Path) -> Option<(PathBuf, PathBuf)> {
    let lib_dir = prefix.join("lib");
    let include_dir = prefix.join("include");
    // The slot must hold the kind this build links and not the other: a
    // static slot that also held a dylib (populated from a stale tree) linked
    // dynamically, so it's rebuilt instead of reused.
    let (wanted, other) = mlx_lib_names();
    if !lib_dir.join(wanted).exists() || lib_dir.join(other).exists() {
        return None;
    }
    #[cfg(feature = "metal")]
    if !lib_dir.join("mlx.metallib").exists() {
        return None;
    }
    if !include_dir.join("mlx").join("mlx.h").exists() {
        return None;
    }
    Some((lib_dir, include_dir))
}

fn try_reuse_cached_mlx(prefix: &std::path::Path) -> Option<(PathBuf, PathBuf)> {
    let marker = std::fs::read_to_string(prefix.join(".mlx-version")).ok()?;
    if marker.trim() != mlx_fingerprint() {
        return None;
    }
    validate_cached_mlx_dir(prefix)
}

/// Offline compatibility fallback: when `PMETAL_MLX_SRC_DIR` is unset and
/// `CARGO_NET_OFFLINE` is set, reuse an existing slot in `prefix_root` whose
/// tag, target, deployment floor, features, link kind, and OS match even if
/// `cmake/patch_nax.cmake` gained support for newer MLX revisions.
fn try_reuse_compatible_cached_mlx(
    prefix_root: &std::path::Path,
) -> Option<(PathBuf, PathBuf, PathBuf)> {
    if mlx_source_override().is_some() || env::var_os("CARGO_NET_OFFLINE").is_none() {
        return None;
    }
    let want_fp = mlx_fingerprint();
    let want_base = fingerprint_without_recipe(&want_fp);
    let mut entries: Vec<_> = std::fs::read_dir(prefix_root)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();
    for slot in entries {
        let Ok(marker) = std::fs::read_to_string(slot.join(".mlx-version")) else {
            continue;
        };
        if fingerprint_without_recipe(marker.trim()) != want_base {
            continue;
        }
        if let Some((lib, inc)) = validate_cached_mlx_dir(&slot) {
            return Some((slot, lib, inc));
        }
    }
    None
}

fn copy_dir_recursive_skip(
    src: &std::path::Path,
    dst: &std::path::Path,
    skip_dir_name: Option<&str>,
) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        if skip_dir_name.is_some_and(|skip| entry.file_name() == skip) {
            continue;
        }
        let ty = entry.file_type()?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive_skip(&from, &to, skip_dir_name)?;
        } else if ty.is_file() {
            std::fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

fn copy_dir_recursive(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    copy_dir_recursive_skip(src, dst, None)
}

fn populate_mlx_prefix(
    dst: &std::path::Path,
    prefix: &std::path::Path,
    patched_src: Option<&Path>,
) -> std::io::Result<()> {
    let lib_dir = prefix.join("lib");
    let include_dir = prefix.join("include");
    std::fs::create_dir_all(&lib_dir)?;
    std::fs::create_dir_all(&include_dir)?;

    // Only the kind this fingerprint promises. The build tree can hold a
    // stale one of the other kind, and copying it made a static slot link
    // dynamically.
    let (wanted, other) = mlx_lib_names();
    let _ = std::fs::remove_file(lib_dir.join(other));
    std::fs::copy(dst.join("build/lib").join(wanted), lib_dir.join(wanted))?;

    #[cfg(feature = "metal")]
    {
        let src_metallib = dst.join("build/lib/mlx.metallib");
        if src_metallib.exists() {
            std::fs::copy(&src_metallib, lib_dir.join("mlx.metallib"))?;
        }
    }

    let src_headers = patched_src
        .map(|p| p.join("mlx"))
        .unwrap_or_else(|| dst.join("build/_deps/mlx-src/mlx"));
    let dst_headers = include_dir.join("mlx");
    if dst_headers.exists() {
        std::fs::remove_dir_all(&dst_headers)?;
    }
    copy_dir_recursive(&src_headers, &dst_headers)?;

    std::fs::write(prefix.join(".mlx-version"), mlx_fingerprint())?;
    Ok(())
}

#[cfg(target_os = "macos")]
fn resolve_metal_toolchain_id() -> Option<String> {
    // If default `xcrun -sdk macosx metal` already executes cleanly, leave
    // TOOLCHAINS alone.
    if Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "--version"])
        .output()
        .is_ok_and(|o| o.status.success())
    {
        return None;
    }

    // Xcode 26/27 ships Metal as a cryptex-mounted MobileAsset (`MetalToolchain`);
    // passing its identifier in `TOOLCHAINS` makes MLX's own `xcrun -sdk macosx metal`
    // invocations resolve cleanly with no patches to MLX.
    let works = |id: &String| {
        !id.is_empty()
            && Command::new("xcrun")
                .env("TOOLCHAINS", id)
                .args(["-sdk", "macosx", "metal", "--version"])
                .output()
                .is_ok_and(|o| o.status.success())
    };
    if let Ok(output) = Command::new("xcodebuild")
        .args(["-showComponent", "MetalToolchain"])
        .output()
        && output.status.success()
        && let Some(id) = String::from_utf8_lossy(&output.stdout)
            .lines()
            .find_map(|line| line.strip_prefix("Toolchain Identifier:"))
            .map(|id| id.trim().to_owned())
            .filter(works)
    {
        return Some(id);
    }

    // Sandboxed Xcode builds can see the installed compiler even when the
    // MobileAsset service is unreachable. MLX invokes xcrun internally, so
    // give it the verified identifier, not just the path to the compiler.
    let mut mounts: Vec<_> = std::fs::read_dir("/private/var/run/com.apple.security.cryptexd/mnt")
        .ok()?
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("com.apple.MobileAsset.MetalToolchain-")
        })
        .map(|e| e.path())
        .collect();
    mounts.sort();
    mounts
        .into_iter()
        .rev()
        .filter_map(|root| {
            let output = Command::new("/usr/bin/plutil")
                .args(["-extract", "Identifier", "raw", "-o", "-"])
                .arg(root.join("Metal.xctoolchain/ToolchainInfo.plist"))
                .output()
                .ok()?;
            output
                .status
                .success()
                .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        })
        .find(works)
}

fn stage_and_patch_local_mlx(cmake_src: &Path, build_root: &Path, src_dir: &Path) -> PathBuf {
    let staged_mlx = build_root.join("mlx-src-patched");
    if staged_mlx.exists() {
        let _ = std::fs::remove_dir_all(&staged_mlx);
    }
    copy_dir_recursive_skip(src_dir, &staged_mlx, Some(".git"))
        .expect("Failed to copy PMETAL_MLX_SRC_DIR into scratch build tree");
    let metal_on = if cfg!(feature = "metal") { "ON" } else { "OFF" };
    let status = Command::new("cmake")
        .arg(format!("-DMLX_DIR={}", staged_mlx.display()))
        .arg(format!("-DMLX_BUILD_METAL={metal_on}"))
        .arg(format!("-DMLX_METAL_JIT={metal_on}"))
        .arg("-P")
        .arg(cmake_src.join("patch_nax.cmake"))
        .status()
        .expect("Failed to run patch_nax.cmake on PMETAL_MLX_SRC_DIR");
    assert!(status.success(), "patch_nax.cmake failed: {status}");
    staged_mlx
}

fn run_cmake_build(scratch: Option<&Path>) -> (PathBuf, Option<PathBuf>) {
    let cmake_src = prepare_cmake_source();

    let mut config = Config::new(&cmake_src);
    if let Some(dir) = scratch {
        config.out_dir(dir);
    }
    config.very_verbose(false);
    config.define("CMAKE_INSTALL_PREFIX", ".");
    config.define("CMAKE_C_COMPILER", "/usr/bin/cc");
    config.define("CMAKE_CXX_COMPILER", "/usr/bin/c++");

    #[cfg(target_os = "macos")]
    if cfg!(feature = "metal")
        && let Some(toolchain_id) = resolve_metal_toolchain_id()
    {
        config.env("TOOLCHAINS", &toolchain_id);
    }

    // Allow offline/sandbox builds (e.g., MacPorts): forward any
    // FETCHCONTENT_SOURCE_DIR_* and FETCHCONTENT_FULLY_DISCONNECTED env vars
    // to cmake so pre-fetched source trees are used instead of git clones.
    for (key, val) in env::vars() {
        if key.starts_with("FETCHCONTENT_SOURCE_DIR_") || key == "FETCHCONTENT_FULLY_DISCONNECTED" {
            config.define(&key, &val);
        }
    }

    // When `PMETAL_MLX_SRC_DIR` is set (e.g., local MLX v0.34.0 checkout),
    // stage a writable copy inside the build tree, apply `patch_nax.cmake`
    // (CMake skips PATCH_COMMAND for external source dirs), and leave the
    // caller's checkout untouched.
    let patched_local_mlx = mlx_source_override().map(|src_dir| {
        let base = scratch
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(env::var("OUT_DIR").expect("Cargo sets OUT_DIR")));
        let staged = stage_and_patch_local_mlx(&cmake_src, &base, &src_dir);
        config.define("FETCHCONTENT_SOURCE_DIR_MLX", &staged);
        staged
    });

    #[cfg(target_os = "macos")]
    {
        let target = resolve_deployment_target();
        config.define("CMAKE_OSX_DEPLOYMENT_TARGET", &target);
        // macOS ar doesn't support -D (deterministic mode). Override CMake's
        // default archive commands to avoid "illegal option" warnings.
        config.define("CMAKE_C_ARCHIVE_CREATE", "<CMAKE_AR> cr <TARGET> <OBJECTS>");
        config.define("CMAKE_C_ARCHIVE_APPEND", "<CMAKE_AR> r <TARGET> <OBJECTS>");
        config.define(
            "CMAKE_CXX_ARCHIVE_CREATE",
            "<CMAKE_AR> cr <TARGET> <OBJECTS>",
        );
        config.define(
            "CMAKE_CXX_ARCHIVE_APPEND",
            "<CMAKE_AR> r <TARGET> <OBJECTS>",
        );
    }

    // Metal + Accelerate mirror the features this crate exposes
    #[cfg(feature = "metal")]
    {
        config.define("MLX_BUILD_METAL", "ON");
        // CRITICAL: Enable JIT compilation for Metal kernels.
        // Without this, MLX uses pre-compiled shaders (air64_v26 / Metal 3.2).
        // With JIT, kernels are compiled at RUNTIME using the system's Metal compiler
        // (Metal 4.0 / air64_v28 on macOS 16+), enabling NAX kernels and better
        // code generation. This is what Python's pip wheel uses, and it's the
        // primary cause of a ~3x performance difference.
        config.define("MLX_METAL_JIT", "ON");
    }
    #[cfg(not(feature = "metal"))]
    {
        config.define("MLX_BUILD_METAL", "OFF");
        config.define("MLX_METAL_JIT", "OFF");
    }

    #[cfg(feature = "accelerate")]
    config.define("MLX_BUILD_ACCELERATE", "ON");
    #[cfg(not(feature = "accelerate"))]
    config.define("MLX_BUILD_ACCELERATE", "OFF");

    // MLX is an optimized C++ library whatever the Rust profile: a debug
    // build of pmetal debugs pmetal, and an unoptimized MLX only made its
    // tests slower and its build a second, differently-configured MLX beside
    // the one release uses.
    config.define("CMAKE_BUILD_TYPE", "Release");
    config.define("CMAKE_INTERPROCEDURAL_OPTIMIZATION", "ON");
    // A shipped binary has to run on a machine that has never seen this
    // build tree, so MLX links statically by default
    // (`mlx_static_requested`): the artifact carries MLX inside it, with no
    // dylib to locate, no install name, no rpath, nothing to bundle.
    // Dead-stripping at link time keeps it near the size of the dynamic
    // build.
    //
    // This repository's own builds opt out (PMETAL_MLX_STATIC=0 in
    // .cargo/config.toml): `libmlx.a` is ~200 MB, and `cargo test` links ~96
    // test binaries per profile. Its release jobs set PMETAL_MLX_STATIC=1
    // back for the artifacts they ship.
    // Always explicit, both ways: CMake caches it in the build tree, so
    // leaving it unset for a static build meant a directory that last built
    // shared (a release `cargo test`, then PMETAL_MLX_STATIC=1) built shared
    // again, and the "static" binary linked this tree's libmlx.dylib.
    config.define(
        "BUILD_SHARED_LIBS",
        if mlx_builds_shared() { "ON" } else { "OFF" },
    );

    (config.build(), patched_local_mlx)
}

/// Whether `PMETAL_MLX_RELOCATABLE=1` was requested without an explicit
/// `PMETAL_MLX_STATIC=1` override.
fn mlx_relocatable_requested() -> bool {
    let reloc = env::var("PMETAL_MLX_RELOCATABLE")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let explicit_static =
        env::var("PMETAL_MLX_STATIC").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    reloc && !explicit_static
}

/// Whether to link MLX statically. See the call site.
///
/// Static unless `PMETAL_MLX_STATIC` (or `PMETAL_MLX_RELOCATABLE=1`) says
/// otherwise. A build with no say in the matter is a `cargo install pmetal` or
/// a crate depending on this one, and a shared MLX there is a dylib whose
/// install name points into a build directory that `cargo install` deletes.
/// This repository's `.cargo/config.toml` sets `PMETAL_MLX_STATIC=0` for its
/// own builds, where ~96 test binaries each linking a static MLX would not be
/// viable. The same answer holds for debug and release.
fn mlx_static_requested() -> bool {
    if let Ok(v) = env::var("PMETAL_MLX_STATIC") {
        return v == "1" || v.eq_ignore_ascii_case("true");
    }
    !mlx_relocatable_requested()
}

/// Whether this build produces `libmlx.dylib` (else `libmlx.a`).
fn mlx_builds_shared() -> bool {
    !mlx_static_requested()
}

/// The MLX library file this build links, and the one it must not find.
///
/// The link is `dylib=mlx`, which resolves to whichever of the two the linker
/// meets first on the search path, so a leftover of the other kind decides
/// the linkage. Static linking relies on no `libmlx.dylib` being visible.
fn mlx_lib_names() -> (&'static str, &'static str) {
    if mlx_builds_shared() {
        (mlx_dylib_name(), "libmlx.a")
    } else {
        ("libmlx.a", mlx_dylib_name())
    }
}

// ── What the link depends on ──────────────────────────────────────────────

/// Rerun this script when the MLX it linked against changes or disappears.
///
/// That MLX can live in a prefix slot shared by many build directories, and
/// Cargo only reruns a build script for the files it names. Deleting or
/// repopulating the slot while this script's output stayed cached left later
/// builds linking against files that were gone or replaced, and the test
/// binaries they produced computed on placeholder arrays. A watched file that
/// changes or goes missing makes Cargo rerun the script, which rebuilds or
/// reuses the slot as it finds it.
fn emit_link_inputs_rerun(lib_dir: &Path, slot: Option<&Path>) {
    let (wanted, _) = mlx_lib_names();
    let mut watched = vec![lib_dir.join(wanted), lib_dir.join("mlx.metallib")];
    if let Some(slot) = slot {
        watched.push(slot.join(".mlx-version"));
    }
    for path in watched.into_iter().filter(|p| p.exists()) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

/// SHA-256 of `bytes`, lower-case hex.
fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Publish the `mlx.metallib` built with the MLX this crate links: its path
/// and SHA-256, to this crate (`PMETAL_RUNTIME_MLX_METALLIB{,_SHA256}`, read by
/// `pmetal_runtime::metallib`) and to dependents
/// (`DEP_PMETAL_RUNTIME_MLX_METALLIB{,_SHA256}`).
///
/// Nothing is written outside OUT_DIR. Cargo asks build scripts not to, and a
/// sandboxed build (Homebrew's) can't. This script used to copy the file to an
/// unversioned `~/.cache/pmetal/lib/mlx.metallib`, which every build of every
/// MLX version overwrote for every installed binary. Binaries built here find
/// the file at this path while it exists; an application that outlives its
/// build tree carries its own copy (the CLI embeds one, the GUI bundles one)
/// and caches it by MLX revision and content hash at run time.
fn publish_metallib(lib_dir: &Path) -> Option<PathBuf> {
    if !cfg!(feature = "metal") {
        return None;
    }
    let metallib = lib_dir.join("mlx.metallib");
    let bytes = std::fs::read(&metallib).ok()?;
    let sha256 = sha256_hex(&bytes);
    emit_bridge_metadata("mlx_metallib", metallib.display().to_string());
    emit_bridge_metadata("mlx_metallib_sha256", &sha256);
    println!(
        "cargo:rustc-env=PMETAL_RUNTIME_MLX_METALLIB={}",
        metallib.display()
    );
    println!("cargo:rustc-env=PMETAL_RUNTIME_MLX_METALLIB_SHA256={sha256}");
    Some(metallib)
}

/// Write `pmetal_metallib_config.h` for the bridge's C++, naming the metallib
/// [`publish_metallib`] found (empty when there is none). Returns the
/// directory to put on the include path.
fn write_metallib_config(metallib: Option<&Path>) -> PathBuf {
    let dir = PathBuf::from(env::var("OUT_DIR").unwrap()).join("generated");
    std::fs::create_dir_all(&dir).expect("Failed to create OUT_DIR/generated");
    let path = metallib
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let mut literal = String::with_capacity(path.len() + 2);
    for byte in path.bytes() {
        match byte {
            b'"' | b'\\' => {
                literal.push('\\');
                literal.push(byte as char);
            }
            0x20..=0x7e => literal.push(byte as char),
            // Octal escapes keep any other byte (UTF-8 included) exact.
            _ => literal.push_str(&format!("\\{byte:03o}")),
        }
    }
    let header = format!(
        "// Generated by pmetal-runtime's build.rs.\n\
         #pragma once\n\n\
         // The mlx.metallib built with the MLX this bridge links, or \"\".\n\
         #define PMETAL_BUILT_METALLIB \"{literal}\"\n"
    );
    let file = dir.join("pmetal_metallib_config.h");
    // Unchanged contents keep their mtime, so the C++ doesn't rebuild for nothing.
    if std::fs::read_to_string(&file).ok().as_deref() != Some(header.as_str()) {
        std::fs::write(&file, header).expect("Failed to write pmetal_metallib_config.h");
    }
    dir
}

// ── Main build ────────────────────────────────────────────────────────────

fn build_and_link() {
    // Enforce macOS deployment target >= 14.0 before cmake or cc see CFLAGS.
    // Setting it here keeps it inside this build script's own process, so no
    // host proc macro is ever linked with it.
    #[cfg(target_os = "macos")]
    {
        let target = resolve_deployment_target();
        // SAFETY: build scripts are single-threaded; no other threads exist yet.
        #[allow(unsafe_code)]
        unsafe {
            env::set_var("MACOSX_DEPLOYMENT_TARGET", &target)
        };
        // Dependents link against objects built for this floor, so publish it.
        emit_bridge_metadata("min_macos", &target);
    }

    // One subdirectory per fingerprint. With a single slot, a debug and a
    // release build overwrote each other's MLX, so switching profile rebuilt
    // it, and binaries whose libmlx.dylib install name points into the prefix
    // started loading the other profile's library.
    let mlx_prefix_root = env::var("PMETAL_MLX_PREFIX").ok().map(PathBuf::from);
    let mut mlx_prefix = mlx_prefix_root
        .as_ref()
        .map(|root| root.join(mlx_prefix_slot()));
    let active_rev = mlx_revision_id();

    // Resolve MLX artifacts: prefer a matching cache (or an offline-compatible
    // pinned slot when only `patch_nax.cmake` changed), otherwise build and
    // (if a prefix is configured) populate the cache for next time.
    let (mlx_lib_dir_built, mlx_include): (PathBuf, PathBuf) = 'mlx: {
        let cached = mlx_prefix
            .as_deref()
            .and_then(try_reuse_cached_mlx)
            .or_else(|| {
                let (slot, lib, inc) =
                    try_reuse_compatible_cached_mlx(mlx_prefix_root.as_deref()?)?;
                println!(
                    "cargo:warning=Reusing offline-compatible cached MLX slot {} (tag {active_rev})",
                    slot.display()
                );
                mlx_prefix = Some(slot);
                Some((lib, inc))
            });
        match cached {
            Some((lib, inc)) => {
                println!(
                    "cargo:warning=Reusing cached MLX build from {} (tag {active_rev})",
                    mlx_prefix.as_ref().unwrap().display()
                );
                // Re-stamp the install name against the current cache path
                // — safe if the cache was moved since the last build.
                // In relocatable mode, never mutate the cached prefix copy.
                #[cfg(target_os = "macos")]
                if !mlx_relocatable_requested() {
                    assert!(
                        !mlx_builds_shared() || set_dylib_install_name(&lib.join(mlx_dylib_name())),
                        "cached MLX must have a stable install name"
                    );
                }
                (lib, inc)
            }
            None => {
                // On a cold cache miss CMake fetches MLX sources, builds
                // objects and installs another library. Keep those in a
                // private directory until the shared prefix is verified.
                // Uncached and disconnected builds retain their normal
                // CMake tree for subsequent rebuilds.
                let scratch = mlx_prefix
                    .as_ref()
                    .filter(|_| {
                        mlx_source_override().is_some()
                            || (env::var_os("FETCHCONTENT_FULLY_DISCONNECTED").is_none()
                                && env::var_os("FETCHCONTENT_SOURCE_DIR_MLX").is_none())
                    })
                    .map(|_| {
                        tempfile::Builder::new()
                            .prefix("mlx-cmake-")
                            .tempdir_in(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"))
                            .expect("create MLX build directory")
                    });
                let (dst, patched_local_mlx) =
                    run_cmake_build(scratch.as_ref().map(tempfile::TempDir::path));
                // This tree may have built the other kind before (the env var
                // changed, not the OUT_DIR). Both paths below go on the link
                // search path, so drop the leftover or it decides the linkage.
                let (_, other) = mlx_lib_names();
                for dir in ["build/lib", "build/_deps/mlx-build"] {
                    let _ = std::fs::remove_file(dst.join(dir).join(other));
                }

                // Rewrite LC_ID_DYLIB on both copies of libmlx.dylib that live
                // in this build tree. CMake emits the dylib into
                // `build/lib/` (canonical) and — via FetchContent — also into
                // `build/_deps/mlx-build/`. The linker picks whichever it
                // finds first in the search path; if we miss one, downstream
                // bins get an @rpath install name and fail to load without
                // DYLD_LIBRARY_PATH. Do this BEFORE cache population so the
                // archived copy has the final install name baked in.
                #[cfg(target_os = "macos")]
                {
                    let built = dst.join("build/lib").join(mlx_dylib_name());
                    let deps = dst.join("build/_deps/mlx-build").join(mlx_dylib_name());
                    set_dylib_install_name(&built);
                    set_dylib_install_name(&deps);
                }

                if let Some(prefix) = &mlx_prefix {
                    match populate_mlx_prefix(&dst, prefix, patched_local_mlx.as_deref()) {
                        Ok(()) => {
                            println!(
                                "cargo:warning=Populated MLX cache at {} (tag {active_rev})",
                                prefix.display()
                            );
                            // The cache copy has the build-tree install name
                            // baked in. Rewrite it to the cache location.
                            #[cfg(target_os = "macos")]
                            assert!(
                                !mlx_builds_shared()
                                    || set_dylib_install_name(
                                        &prefix.join("lib").join(mlx_dylib_name())
                                    ),
                                "cached MLX must have a stable install name before dropping the build tree"
                            );
                            // Link the cache, as every later build does, not this
                            // build tree: a binary linked here would load MLX and
                            // its metallib from a directory that another variant's
                            // `cargo clean` or rebuild can delete or replace.
                            if let Some(cached) = try_reuse_cached_mlx(prefix) {
                                break 'mlx cached;
                            }
                        }
                        Err(e) => println!(
                            "cargo:warning=Failed to populate PMETAL_MLX_PREFIX cache: {e}"
                        ),
                    }
                }
                // Cache publication failed. The linker and any dynamically
                // linked binaries now depend on the build tree surviving.
                if let Some(dir) = scratch {
                    let _ = dir.keep();
                }
                // No cache: link this build tree. CMake puts the fetched
                // target's libs in _deps too.
                println!(
                    "cargo:rustc-link-search=native={}/build/_deps/mlx-build",
                    dst.display()
                );
                // When FETCHCONTENT_SOURCE_DIR_MLX is set (e.g., MacPorts sandbox),
                // CMake uses that path directly and never creates _deps/mlx-src.
                // Fall back to the env var so the bridge C++ is compiled against
                // the same headers that libmlx.dylib was built from.
                let mlx_src = dst.join("build/_deps/mlx-src");
                let mlx_inc = if let Some(patched) = patched_local_mlx {
                    patched
                } else if mlx_src.exists() {
                    mlx_src
                } else if let Ok(dir) = env::var("FETCHCONTENT_SOURCE_DIR_MLX") {
                    PathBuf::from(dir)
                } else {
                    dst.join("build/_deps/mlx-src")
                };
                (dst.join("build/lib"), mlx_inc)
            }
        }
    };

    // cmake::Config publishes its staging directory as cargo:root on a
    // cold build. Override it with the durable prefix on both cache paths.
    if let Some(prefix) = &mlx_prefix
        && mlx_lib_dir_built == prefix.join("lib")
    {
        emit_bridge_metadata("root", prefix.display().to_string());
    }

    // ── Link libmlx ──
    // Link MLX — use PMETAL_MLX_LIB_DIR to override with an external libmlx.dylib.
    let mlx_lib_dir = if let Ok(mlx_dir) = env::var("PMETAL_MLX_LIB_DIR") {
        println!(
            "cargo:rustc-link-search=native={}",
            mlx_lib_dir_built.display()
        );
        println!("cargo:rustc-link-search=native={mlx_dir}");
        println!("cargo:rustc-link-lib=dylib=mlx");
        #[cfg(target_os = "macos")]
        emit_mlx_rpath(&mlx_dir);
        println!("cargo:warning=Using external libmlx.dylib from {mlx_dir}");
        println!("cargo:rustc-env=PMETAL_RUNTIME_MLX_KIND=external");
        PathBuf::from(mlx_dir)
    } else if mlx_builds_shared() && mlx_relocatable_requested() {
        #[cfg(target_os = "macos")]
        {
            let staged_dylib = stage_relocatable_dylib(&mlx_lib_dir_built.join(mlx_dylib_name()));
            let staged_dir = staged_dylib
                .parent()
                .expect("staged dylib has parent dir")
                .to_path_buf();
            // Search only the staged dir so the linker records `@rpath/libpmetal_mlx.dylib`
            // instead of an absolute path into the cached MLX prefix or colliding with
            // upstream `mlx-metal`'s `libmlx.dylib`.
            println!("cargo:rustc-link-search=native={}", staged_dir.display());
            println!("cargo:rustc-link-lib=dylib={RELOCATABLE_MLX_LIB_NAME}");
            emit_bridge_metadata("mlx_dylib", staged_dylib.display().to_string());
            emit_bridge_metadata("mlx_relocatable", "1");
            println!(
                "cargo:rustc-env=PMETAL_RUNTIME_MLX_DYLIB={}",
                staged_dylib.display()
            );
            println!("cargo:rustc-env=PMETAL_RUNTIME_MLX_KIND=bundled-upstream");
            staged_dir
        }
        #[cfg(not(target_os = "macos"))]
        {
            println!(
                "cargo:rustc-link-search=native={}",
                mlx_lib_dir_built.display()
            );
            println!("cargo:rustc-link-lib=dylib=mlx");
            println!("cargo:rustc-env=PMETAL_RUNTIME_MLX_KIND=bundled-upstream");
            mlx_lib_dir_built.clone()
        }
    } else {
        println!(
            "cargo:rustc-link-search=native={}",
            mlx_lib_dir_built.display()
        );
        if mlx_builds_shared() {
            println!("cargo:rustc-link-lib=dylib=mlx");
            #[cfg(target_os = "macos")]
            emit_mlx_rpath(&mlx_lib_dir_built.display().to_string());
        } else {
            println!("cargo:rustc-link-lib=static=mlx");
        }
        println!("cargo:rustc-env=PMETAL_RUNTIME_MLX_KIND=bundled-upstream");
        mlx_lib_dir_built.clone()
    };
    println!("cargo:rustc-env=PMETAL_RUNTIME_MLX_GIT_TAG={active_rev}");
    emit_bridge_metadata("mlx_lib_dir", mlx_lib_dir.display().to_string());

    emit_link_inputs_rerun(&mlx_lib_dir_built, mlx_prefix.as_deref());

    // ── mlx.metallib ──
    let built_metallib = publish_metallib(&mlx_lib_dir_built);

    // ── Compile bridge C++ sources via cc::Build ──
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());

    #[cfg(target_os = "macos")]
    let deploy_target = resolve_deployment_target();

    let bridge_sources = [
        "bridge.cpp",
        "bridge_inference.cpp",
        "bridge_turboquant_quant.cpp",
        "bridge_turboquant_attention.cpp",
        "bridge_compiled.cpp",
        "bridge_native.cpp",
        "bridge_training.cpp",
        "bridge_cce.cpp",
        "bridge_distributed.cpp",
        "bridge_metal_kernel.cpp",
    ];

    let mut build = cc::Build::new();
    build.cpp(true).std("c++20");

    for src in &bridge_sources {
        build.file(manifest_dir.join("cpp").join(src));
    }

    build
        // MLX C++ headers (mlx/mlx.h) — mark as system headers so compiler
        // warnings are suppressed for MLX internals while still surfacing
        // diagnostics in PMetal's own cpp/bridge*.cpp sources.
        .flag("-isystem")
        .flag(mlx_include.to_string_lossy().as_ref())
        // pmetal_metallib_config.h, written by `write_metallib_config`
        .include(write_metallib_config(built_metallib.as_deref()))
        // bridge.h / bridge_internal.h live alongside the source files
        .include(manifest_dir.join("cpp"))
        .flag("-flto=thin") // LTO matches Python's MLX pip wheel build
        .opt_level(3);

    #[cfg(target_os = "macos")]
    build.flag(format!("-mmacosx-version-min={deploy_target}"));

    // The error counter `strict-errors` reads. Without the feature the bridge
    // compiles exactly as it did before it existed.
    if env::var_os("CARGO_FEATURE_STRICT_ERRORS").is_some() {
        build.define("PMETAL_RUNTIME_STRICT_ERRORS", None);
    }

    build.compile("pmetal_runtime");
    println!("cargo:rustc-link-lib=static=pmetal_runtime");

    // ── System frameworks and runtime libs ──
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=framework=Foundation");

    #[cfg(feature = "metal")]
    println!("cargo:rustc-link-lib=framework=Metal");

    #[cfg(feature = "accelerate")]
    println!("cargo:rustc-link-lib=framework=Accelerate");

    // clang runtime for ___isPlatformVersionAtLeast (macOS 26 / Xcode 27)
    if let Some(clang_rt_path) = find_clang_rt_path() {
        println!("cargo:rustc-link-search={}", clang_rt_path);
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
        println!("cargo:warning=clang_rt found: {}", clang_rt_path);
    } else {
        let fallback = "/Applications/Xcode.app/Contents/Developer/Toolchains/\
            XcodeDefault.xctoolchain/usr/lib/clang/17/lib/darwin";
        if std::path::Path::new(fallback)
            .join("libclang_rt.osx.a")
            .exists()
        {
            println!("cargo:rustc-link-search={}", fallback);
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
            println!("cargo:warning=clang_rt fallback: {}", fallback);
        } else {
            println!(
                "cargo:warning=clang_rt NOT FOUND — ___isPlatformVersionAtLeast may be missing"
            );
        }
    }

    // ── Rerun triggers ──
    emit_cpp_dir_reruns(&manifest_dir.join("cpp"));
    println!("cargo:rerun-if-changed=cmake/CMakeLists.txt");
    println!("cargo:rerun-if-changed=cmake/patch_nax.cmake");
    println!("cargo:rerun-if-env-changed=TOOLCHAINS");
    println!("cargo:rerun-if-env-changed=PMETAL_MLX_PREFIX");
    println!("cargo:rerun-if-env-changed=PMETAL_MLX_SRC_DIR");
    println!("cargo:rerun-if-env-changed=PMETAL_MLX_LIB_DIR");
    println!("cargo:rerun-if-env-changed=PMETAL_MLX_STATIC");
    println!("cargo:rerun-if-env-changed=PMETAL_MLX_RELOCATABLE");
    // The deployment target is in the MLX fingerprint and in every C++ flag,
    // and the FetchContent variables pick which MLX sources cmake builds.
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rerun-if-env-changed=FETCHCONTENT_FULLY_DISCONNECTED");
    println!("cargo:rerun-if-env-changed=FETCHCONTENT_SOURCE_DIR_MLX");
}

/// Emit `cargo:rerun-if-changed` for every file under `dir` recursively
/// (covering `cpp/`, `cpp/bridge/`, and any future subdirectories).
fn emit_cpp_dir_reruns(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            emit_cpp_dir_reruns(&path);
        } else {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn main() {
    // Ensure Cargo re-runs build.rs when C++ sources change.
    // Without this, edits to bridge.cpp/bridge.h produce stale binaries.
    println!("cargo:rerun-if-changed=cpp/"); // any change in cpp/ dir
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    // docs.rs builds documentation on a Linux host with no CMake toolchain,
    // Metal compiler or Apple SDK, and rustdoc links nothing, so MLX is
    // neither built nor linked there.
    if env::var_os("DOCS_RS").is_some() {
        println!("cargo:rustc-env=PMETAL_RUNTIME_MLX_KIND=bundled-upstream");
        println!("cargo:rustc-env=PMETAL_RUNTIME_MLX_GIT_TAG={BUNDLED_MLX_GIT_TAG}");
        return;
    }
    build_and_link();
}
