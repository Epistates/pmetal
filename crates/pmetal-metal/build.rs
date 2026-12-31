//! Build script for compiling Metal shaders.
//!
//! This script compiles .metal shader files into .metallib libraries
//! that can be embedded into the binary at compile time, and always emits an
//! `embedded_msl.rs` source table so environments without the offline Metal
//! compiler cryptex fall back cleanly to runtime `newLibraryWithSource:`
//! compilation (`cfg(pmetal_runtime_msl_fallback)`).
//!
//! Supports dual compilation:
//! - Metal 3 (macOS 14.0+): All shaders in src/kernels/metal/
//! - Metal 4 (macOS 26.2+ / macOS 27.0+): MPP/NAX shaders in src/kernels/metal4/.
//!   Compiled with `-std=metal4.1` / `air64-apple-macos27.0` when
//!   `metal_version >= 410` and SDK >= 27.0 (emitting `cfg(has_metal4_1)` and
//!   `cfg(has_metal4)`), or `-std=metal4.0` / `air64-apple-macos26.2` when
//!   `metal_version >= 400` and SDK >= 26.2 (emitting `cfg(has_metal4)`).
//!
//! Also honors `PMETAL_PREBUILT_METALLIB`, `PMETAL_PREBUILT_METAL4_METALLIB`,
//! `PMETAL_PREBUILT_METAL4_1=1`, and `PMETAL_FORCE_RUNTIME_MSL=1`.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::SystemTime;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shaders_dir = manifest_dir.join("src").join("kernels").join("metal");
    let metal4_dir = manifest_dir.join("src").join("kernels").join("metal4");

    // Declare custom cfgs for unexpected_cfgs check-cfg lint
    println!("cargo::rustc-check-cfg=cfg(has_metal4)");
    println!("cargo::rustc-check-cfg=cfg(has_metal4_1)");
    println!("cargo::rustc-check-cfg=cfg(pmetal_runtime_msl_fallback)");

    // Always emit embedded MSL sources so runtime compilation / fallback and
    // dual-math-mode tests work on every target and build mode.
    println!("cargo:rerun-if-changed=src/kernels");
    if shaders_dir.exists() {
        println!("cargo:rerun-if-changed=src/kernels/metal");
    }
    if metal4_dir.exists() {
        println!("cargo:rerun-if-changed=src/kernels/metal4");
    }
    generate_embedded_msl(&shaders_dir, &metal4_dir, &out_dir);

    // docs.rs documents the crate on a Linux host with no Metal compiler. An
    // empty library keeps `include_bytes!` compiling; rustdoc never runs it.
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if env::var_os("DOCS_RS").is_some() {
        fs::write(out_dir.join("pmetal_kernels.metallib"), b"").unwrap();
        let _ = fs::remove_file(out_dir.join("pmetal_kernels.flags"));
        return;
    }

    // Check if we're on macOS
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "macos" {
        println!("cargo:warning=Metal shaders only compile on macOS");
        return;
    }

    println!("cargo:rerun-if-env-changed=PMETAL_PREBUILT_METALLIB");
    println!("cargo:rerun-if-env-changed=PMETAL_PREBUILT_METAL4_METALLIB");
    println!("cargo:rerun-if-env-changed=PMETAL_PREBUILT_METAL4_1");
    println!("cargo:rerun-if-env-changed=PMETAL_FORCE_RUNTIME_MSL");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo:rerun-if-env-changed=SDKROOT");

    // Optional prebuilt metallib override.
    if let Ok(prebuilt) = env::var("PMETAL_PREBUILT_METALLIB") {
        let src = PathBuf::from(&prebuilt);
        println!("cargo:rerun-if-changed={}", src.display());
        fs::copy(&src, out_dir.join("pmetal_kernels.metallib")).unwrap_or_else(|e| {
            panic!(
                "Failed to copy PMETAL_PREBUILT_METALLIB from {}: {e}",
                src.display()
            )
        });
        let metal4_src = env::var("PMETAL_PREBUILT_METAL4_METALLIB")
            .ok()
            .map(PathBuf::from)
            .or_else(|| {
                let sibling = src.with_file_name("pmetal_kernels_metal4.metallib");
                sibling.is_file().then_some(sibling)
            });
        if let Some(m4) = metal4_src {
            println!("cargo:rerun-if-changed={}", m4.display());
            fs::copy(&m4, out_dir.join("pmetal_kernels_metal4.metallib")).unwrap_or_else(|e| {
                panic!(
                    "Failed to copy PMETAL_PREBUILT_METAL4_METALLIB from {}: {e}",
                    m4.display()
                )
            });
            println!("cargo:rustc-cfg=has_metal4");
            let prebuilt_4_1 = env::var("PMETAL_PREBUILT_METAL4_1")
                .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                || detect_sdk_version() >= (27, 0);
            if prebuilt_4_1 {
                println!("cargo:rustc-cfg=has_metal4_1");
            }
        }
        link_macos_frameworks();
        return;
    }

    // Explicit override to exercise the runtime MSL fallback path even when
    // `xcrun metal` is installed on the host.
    let force_runtime_msl = env::var("PMETAL_FORCE_RUNTIME_MSL")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if force_runtime_msl {
        emit_runtime_msl_fallback(&out_dir, "PMETAL_FORCE_RUNTIME_MSL=1");
        link_macos_frameworks();
        return;
    }

    // Resolve Metal toolchain; if absent or unreachable (e.g., sandboxed build
    // without MetalToolchain cryptex access), fall back to runtime MSL
    // compilation instead of panicking.
    let Some(toolchain) = try_resolve_metal_toolchain() else {
        emit_runtime_msl_fallback(
            &out_dir,
            "offline Metal compiler (xcrun metal / MetalToolchain cryptex) is unavailable",
        );
        link_macos_frameworks();
        return;
    };

    // Detect Metal compiler version and SDK version
    let metal_version = detect_metal_version(&toolchain);
    let sdk_version = detect_sdk_version();
    let compiler_id = compiler_identity(&toolchain);

    // Compile Metal 3 shaders (always)
    if shaders_dir.exists() {
        compile_metal_shaders(
            &toolchain,
            &shaders_dir,
            &out_dir,
            "-std=metal3.1",
            "air64-apple-macos14.0",
            "pmetal_kernels",
            &compiler_id,
        );
    } else {
        println!(
            "cargo:warning=No metal shaders directory found at {:?}",
            shaders_dir
        );
    }

    // Compile Metal 4 / MPP shaders (MSL 4.1 on macOS 27.0+, MSL 4.0 on macOS 26.2+)
    let metal4_target = if metal_version >= 410 && sdk_version >= (27, 0) {
        Some(("-std=metal4.1", "air64-apple-macos27.0", true))
    } else if metal_version >= 400 && sdk_version >= (26, 2) {
        Some(("-std=metal4.0", "air64-apple-macos26.2", false))
    } else {
        None
    };
    if let Some((std_flag, target_triple, is_metal4_1)) = metal4_target
        && metal4_dir.exists()
    {
        let mut metal4_files: Vec<PathBuf> = files_with_ext(&metal4_dir, "metal");
        metal4_files.sort();
        if !metal4_files.is_empty() {
            compile_metal_shaders(
                &toolchain,
                &metal4_dir,
                &out_dir,
                std_flag,
                target_triple,
                "pmetal_kernels_metal4",
                &compiler_id,
            );
            println!("cargo:rustc-cfg=has_metal4");
            if is_metal4_1 {
                println!("cargo:rustc-cfg=has_metal4_1");
            }
            let compiled_names: Vec<String> = metal4_files
                .iter()
                .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                .collect();
            println!(
                "cargo:warning=Metal 4 / MPP shaders compiled ({} files: {}; {std_flag}, {target_triple}, Metal version {metal_version}, SDK {}.{})",
                compiled_names.len(),
                compiled_names.join(", "),
                sdk_version.0,
                sdk_version.1,
            );
        }
    }

    link_macos_frameworks();
}

fn emit_runtime_msl_fallback(out_dir: &Path, reason: &str) {
    println!("cargo:rustc-cfg=pmetal_runtime_msl_fallback");
    println!(
        "cargo:warning=Using runtime MSL fallback ({reason}); shaders will compile via newLibraryWithSource and cache in MTLBinaryArchive"
    );
    fs::write(out_dir.join("pmetal_kernels.metallib"), b"").unwrap();
    let _ = fs::remove_file(out_dir.join("pmetal_kernels.flags"));
}

/// FNV-1a 64-bit hash used to fingerprint embedded MSL sources for
/// `MTLBinaryArchive` cache invalidation.
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn files_with_ext(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            (path.is_file() && path.extension()?.to_str()? == ext).then_some(path)
        })
        .collect();
    files.sort();
    files
}

fn emit_source_table(out: &mut String, const_name: &str, files: &[PathBuf], hash: &mut u64) {
    let _ = writeln!(out, "#[allow(dead_code)]");
    let _ = writeln!(out, "pub(crate) const {const_name}: &[(&str, &str)] = &[");
    for path in files {
        println!("cargo:rerun-if-changed={}", path.display());
        let name = path
            .file_name()
            .expect("shader file name")
            .to_string_lossy()
            .into_owned();
        let bytes = fs::read(path)
            .unwrap_or_else(|e| panic!("Failed to read shader source {}: {e}", path.display()));
        *hash = fnv1a_update(*hash, name.as_bytes());
        *hash = fnv1a_update(*hash, b"\0");
        *hash = fnv1a_update(*hash, &bytes);
        *hash = fnv1a_update(*hash, b"\0");
        let abs = path.canonicalize().unwrap_or_else(|_| path.clone());
        let _ = writeln!(
            out,
            "    ({name:?}, include_str!({abs_str:?})),",
            abs_str = abs.to_string_lossy()
        );
    }
    let _ = writeln!(out, "];\n");
}

fn generate_embedded_msl(metal3_dir: &Path, metal4_dir: &Path, out_dir: &Path) {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut out = String::from("// Auto-generated by build.rs; do not edit.\n\n");

    let m3_sources = files_with_ext(metal3_dir, "metal");
    let m3_headers = files_with_ext(metal3_dir, "h");
    let m4_sources = files_with_ext(metal4_dir, "metal");
    let m4_headers = files_with_ext(metal4_dir, "h");

    emit_source_table(&mut out, "EMBEDDED_METAL3_SOURCES", &m3_sources, &mut hash);
    emit_source_table(&mut out, "EMBEDDED_METAL3_HEADERS", &m3_headers, &mut hash);
    emit_source_table(&mut out, "EMBEDDED_METAL4_SOURCES", &m4_sources, &mut hash);
    emit_source_table(&mut out, "EMBEDDED_METAL4_HEADERS", &m4_headers, &mut hash);

    let _ = writeln!(out, "#[allow(dead_code)]");
    let _ = writeln!(
        out,
        "pub(crate) const EMBEDDED_MSL_HASH: u64 = {hash:#018x};"
    );

    fs::write(out_dir.join("embedded_msl.rs"), out).expect("Failed to write embedded_msl.rs");
}

/// Resolved Metal compiler/linker invocation.
#[derive(Debug, Clone)]
enum MetalToolchain {
    Xcrun {
        toolchain_id: Option<String>,
    },
    Direct {
        metal: PathBuf,
        metallib: PathBuf,
        sdk_path: Option<PathBuf>,
    },
}

impl MetalToolchain {
    fn metal_command(&self) -> Command {
        match self {
            Self::Xcrun { toolchain_id } => {
                let mut cmd = Command::new("xcrun");
                if let Some(id) = toolchain_id {
                    cmd.env("TOOLCHAINS", id);
                }
                cmd.args(["-sdk", "macosx", "metal"]);
                cmd
            }
            Self::Direct {
                metal, sdk_path, ..
            } => {
                let mut cmd = Command::new(metal);
                if let Some(sdk) = sdk_path {
                    cmd.arg("-isysroot").arg(sdk);
                }
                cmd
            }
        }
    }

    fn metallib_command(&self) -> Command {
        match self {
            Self::Xcrun { toolchain_id } => {
                let mut cmd = Command::new("xcrun");
                if let Some(id) = toolchain_id {
                    cmd.env("TOOLCHAINS", id);
                }
                cmd.args(["-sdk", "macosx", "metallib"]);
                cmd
            }
            Self::Direct { metallib, .. } => Command::new(metallib),
        }
    }
}

fn link_macos_frameworks() {
    println!("cargo:rustc-link-lib=framework=Accelerate");
    if env::var("CARGO_FEATURE_ANE").is_ok() {
        println!("cargo:rustc-link-lib=framework=IOSurface");
        println!("cargo:rustc-link-lib=framework=CoreFoundation");
    }
}

fn run_metal(
    toolchain: &MetalToolchain,
    args: &[&str],
    stdin: Option<&str>,
) -> Option<std::process::Output> {
    let mut command = toolchain.metal_command();
    command.args(args);
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    command.stdin(if stdin.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    let mut child = command.spawn().ok()?;
    if let (Some(text), Some(mut pipe)) = (stdin, child.stdin.take()) {
        pipe.write_all(text.as_bytes()).ok()?;
    }
    child.wait_with_output().ok()
}

fn detect_metal_version(toolchain: &MetalToolchain) -> u32 {
    for std_flag in ["metal4.1", "metal4.0", "metal3.1"] {
        let std_arg = format!("-std={std_flag}");
        let output = run_metal(
            toolchain,
            &[&std_arg, "-E", "-x", "metal", "-P", "-"],
            Some("__METAL_VERSION__\n"),
        );
        if let Some(o) = output
            && o.status.success()
        {
            let text = String::from_utf8_lossy(&o.stdout);
            if let Some(n) = text
                .lines()
                .rev()
                .find_map(|line| line.trim().parse::<u32>().ok())
                && n > 0
            {
                return n;
            }
        }
    }
    0
}

fn compiler_identity(toolchain: &MetalToolchain) -> String {
    run_metal(toolchain, &["--version"], None)
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default()
}

fn detect_sdk_version() -> (u32, u32) {
    let output = Command::new("xcrun")
        .args(["-sdk", "macosx", "--show-sdk-version"])
        .output();

    match output {
        Ok(o) if o.status.success() => {
            let version_str = String::from_utf8_lossy(&o.stdout).trim().to_string();
            let mut parts = version_str.split('.');
            let major = parts
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            let minor = parts
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            (major, minor)
        }
        _ => (0, 0),
    }
}

fn detect_sdk_path() -> Option<PathBuf> {
    let output = Command::new("xcrun")
        .args(["-sdk", "macosx", "--show-sdk-path"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!path.is_empty()).then(|| PathBuf::from(path))
}

fn direct_toolchain_from_root(root: &Path, sdk_path: Option<PathBuf>) -> Option<MetalToolchain> {
    let bin = root.join("Metal.xctoolchain/usr/bin");
    let metal = bin.join("metal");
    let metallib = bin.join("metallib");
    if metal.is_file() && metallib.is_file() {
        let tc = MetalToolchain::Direct {
            metal,
            metallib,
            sdk_path,
        };
        if run_metal(&tc, &["--version"], None).is_some_and(|o| o.status.success()) {
            return Some(tc);
        }
    }
    None
}

fn resolve_cryptex_metal_toolchain() -> Option<MetalToolchain> {
    let sdk_path = detect_sdk_path();

    if let Ok(output) = Command::new("xcodebuild")
        .args(["-showComponent", "MetalToolchain"])
        .output()
        && output.status.success()
    {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut toolchain_id = None;
        let mut search_path = None;
        for line in stdout.lines() {
            if let Some(raw) = line.strip_prefix("Toolchain Identifier:") {
                let id = raw.trim();
                if !id.is_empty() {
                    toolchain_id = Some(id.to_string());
                }
            } else if let Some(raw) = line.strip_prefix("Toolchain Search Path:") {
                let root = raw.trim();
                if !root.is_empty() {
                    search_path = Some(PathBuf::from(root));
                }
            }
        }

        if let Some(id) = toolchain_id {
            let tc = MetalToolchain::Xcrun {
                toolchain_id: Some(id),
            };
            if run_metal(&tc, &["--version"], None).is_some_and(|o| o.status.success()) {
                return Some(tc);
            }
        }

        if let Some(root) = search_path
            && let Some(tc) = direct_toolchain_from_root(&root, sdk_path.clone())
        {
            return Some(tc);
        }
    }

    let mnt_dir = Path::new("/private/var/run/com.apple.security.cryptexd/mnt");
    let mut mounts: Vec<PathBuf> = fs::read_dir(mnt_dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("com.apple.MobileAsset.MetalToolchain-"))
        })
        .collect();
    mounts.sort();
    mounts.reverse();
    for root in mounts {
        if let Some(tc) = direct_toolchain_from_root(&root, sdk_path.clone()) {
            return Some(tc);
        }
    }
    None
}

/// Resolve the Metal compiler toolchain via `xcrun` or the Xcode 26/27 cryptex
/// `MetalToolchain` mount. Returns `None` if unreachable so the build script
/// can emit `cfg(pmetal_runtime_msl_fallback)` cleanly.
fn try_resolve_metal_toolchain() -> Option<MetalToolchain> {
    let default_xcrun = MetalToolchain::Xcrun { toolchain_id: None };
    if run_metal(&default_xcrun, &["--version"], None).is_some_and(|o| o.status.success()) {
        return Some(default_xcrun);
    }

    resolve_cryptex_metal_toolchain()
}

fn modified(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn newest_input(dirs: &[&Path]) -> Option<SystemTime> {
    dirs.iter()
        .flat_map(|dir| fs::read_dir(dir).into_iter().flatten())
        .filter_map(|entry| modified(&entry.ok()?.path()))
        .max()
}

fn compile_metal_shaders(
    toolchain: &MetalToolchain,
    shaders_dir: &Path,
    out_dir: &Path,
    std_flag: &str,
    target: &str,
    lib_name: &str,
    compiler_id: &str,
) -> PathBuf {
    let cache_root = out_dir.join(".cache");
    fs::create_dir_all(&cache_root).expect("Failed to create shader compiler cache");

    let metal_files = files_with_ext(shaders_dir, "metal");

    for metal_file in &metal_files {
        println!("cargo:rerun-if-changed={}", metal_file.display());
    }

    if metal_files.is_empty() {
        println!("cargo:warning=No .metal files found in {:?}", shaders_dir);
    }

    let shared_dir = shaders_dir.parent().unwrap().join("metal");
    let newest_source = newest_input(&[shaders_dir, &shared_dir]);

    let names: Vec<String> = metal_files
        .iter()
        .map(|file| file.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let flags = format!(
        "{std_flag} -O3 -ffast-math -target {target}\n{}\n{compiler_id}",
        names.join(",")
    );
    let stamp_path = out_dir.join(format!("{lib_name}.flags"));
    let flags_unchanged = fs::read_to_string(&stamp_path).is_ok_and(|old| old == flags);

    let air_files: Vec<PathBuf> = metal_files
        .iter()
        .map(|metal_file| {
            let stem = metal_file.file_stem().unwrap().to_str().unwrap();
            out_dir.join(format!("{lib_name}_{stem}.air"))
        })
        .collect();

    let stale: Vec<usize> = (0..metal_files.len())
        .filter(|&i| {
            !flags_unchanged
                || match (modified(&air_files[i]), newest_source) {
                    (Some(air), Some(source)) => air < source,
                    _ => true,
                }
        })
        .collect();

    let jobs = env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1)
        .clamp(1, 8);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..jobs.min(stale.len()) {
            scope.spawn(|| {
                loop {
                    let slot = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&i) = stale.get(slot) else {
                        break;
                    };
                    compile_to_air(
                        toolchain,
                        &metal_files[i],
                        &air_files[i],
                        shaders_dir,
                        &shared_dir,
                        std_flag,
                        target,
                        out_dir,
                        &cache_root,
                    );
                }
            });
        }
    });

    let metallib_file = out_dir.join(format!("{lib_name}.metallib"));
    let metallib_invalid = fs::metadata(&metallib_file).map_or(true, |m| m.len() == 0);
    let library_stale = !stale.is_empty() || metallib_invalid;

    if library_stale {
        let mut cmd = toolchain.metallib_command();
        cmd.env("HOME", out_dir);
        cmd.env("XDG_CACHE_HOME", &cache_root);

        for air_file in &air_files {
            cmd.arg(air_file);
        }

        cmd.arg("-o").arg(&metallib_file);

        let output = cmd.output().expect("Failed to run metallib linker");

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            panic!(
                "Failed to link Metal library {}\n\n--- linker output ---\n{}",
                lib_name, stderr
            );
        }
        fs::write(&stamp_path, &flags).expect("Failed to record shader flags");
    }

    let env_name = format!(
        "{}_PATH",
        lib_name.to_uppercase().replace("pmetal_", "PMETAL_")
    );
    println!("cargo:rustc-env={}={}", env_name, metallib_file.display());

    println!(
        "Compiled {} of {} Metal shaders to {:?} (target: {})",
        stale.len(),
        metal_files.len(),
        metallib_file,
        target
    );
    metallib_file
}

#[allow(clippy::too_many_arguments)]
fn compile_to_air(
    toolchain: &MetalToolchain,
    metal_file: &Path,
    air_file: &Path,
    shaders_dir: &Path,
    shared_dir: &Path,
    std_flag: &str,
    target: &str,
    out_dir: &Path,
    cache_root: &Path,
) {
    let mut cmd = toolchain.metal_command();
    let output = cmd
        .env("HOME", out_dir)
        .env("XDG_CACHE_HOME", cache_root)
        .args([std_flag, "-O3", "-ffast-math", "-target", target])
        .arg("-I")
        .arg(shaders_dir)
        .arg("-I")
        .arg(shared_dir)
        .arg("-c")
        .arg(metal_file)
        .arg("-o")
        .arg(air_file)
        .output()
        .expect("Failed to run Metal compiler (toolchain verified but execution failed)");

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!(
            "Failed to compile Metal shader: {}\n\n--- compiler output ---\n{}",
            metal_file.display(),
            stderr
        );
    }
}
