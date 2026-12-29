//! Build script for compiling Metal shaders.
//!
//! This script compiles .metal shader files into .metallib libraries
//! that can be embedded into the binary at compile time.
//!
//! Supports dual compilation:
//! - Metal 3 (macOS 14.0+): All shaders in src/kernels/metal/
//! - Metal 4 (macOS 26.2+ / macOS 27.0+): MPP/NAX shaders in src/kernels/metal4/
//!   (`dw_gemm_metal4.metal`, `matmul_f16_metal4.metal`,
//!   `quant_gemv_metal4.metal`, `quant_matmul_nax_metal4.metal`, and any
//!   additional `.metal` shaders in that directory). Compiled with
//!   `-std=metal4.1` / `air64-apple-macos27.0` when `metal_version >= 410` and
//!   SDK >= 27.0 (emitting `cfg(has_metal4_1)` and `cfg(has_metal4)`), or
//!   `-std=metal4.0` / `air64-apple-macos26.2` when `metal_version >= 400` and
//!   SDK >= 26.2 (emitting `cfg(has_metal4)`); skipped cleanly with zero
//!   warnings or errors on macOS 14–15 / Metal 3 toolchains.
//!
//! Each shader is compiled on its own thread, and a shader whose source, shared
//! headers and compiler flags have not changed since the last build in this
//! target directory is not compiled again: editing one kernel recompiles that
//! kernel, not the library.

use std::env;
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

    // Declare has_metal4 and has_metal4_1 cfgs for check-cfg lint
    println!("cargo::rustc-check-cfg=cfg(has_metal4)");
    println!("cargo::rustc-check-cfg=cfg(has_metal4_1)");

    // docs.rs documents the crate on a Linux host with no Metal compiler. An
    // empty library keeps `include_bytes!` compiling; rustdoc never runs it.
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if env::var_os("DOCS_RS").is_some() {
        fs::write(out_dir.join("pmetal_kernels.metallib"), b"").unwrap();
        // Drop any stale compile flags so a subsequent non-DOCS_RS build in
        // the same target directory never treats the 0-byte placeholder as current.
        let _ = fs::remove_file(out_dir.join("pmetal_kernels.flags"));
        return;
    }

    // Check if we're on macOS
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "macos" {
        println!("cargo:warning=Metal shaders only compile on macOS");
        return;
    }

    // Optional prebuilt metallib override (analogous to PMETAL_MLX_PREFIX in
    // pmetal-runtime): allows reproducible builds or environments without the
    // Metal compiler component to supply a pre-compiled `pmetal_kernels.metallib`
    // (and optional `pmetal_kernels_metal4.metallib` via
    // `PMETAL_PREBUILT_METAL4_METALLIB` or a sibling file).
    println!("cargo:rerun-if-env-changed=PMETAL_PREBUILT_METALLIB");
    println!("cargo:rerun-if-env-changed=PMETAL_PREBUILT_METAL4_METALLIB");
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
        }
        link_macos_frameworks();
        return;
    }

    // Re-run if shaders change, or the toolchain they are built with moves
    // The kernels' parent directory, not each kernel directory: Cargo treats a
    // watched path that does not exist as changed on every build, and
    // `metal4` does not exist until the Metal 4 kernels are added. Watching
    // the parent re-runs this script when that directory appears, too.
    println!("cargo:rerun-if-changed=src/kernels");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo:rerun-if-env-changed=SDKROOT");

    // Verify Metal toolchain is available before attempting compilation
    let toolchain = resolve_metal_toolchain();

    // Detect Metal compiler version and SDK version
    let metal_version = detect_metal_version(&toolchain);
    let sdk_version = detect_sdk_version();
    let compiler_id = compiler_identity(&toolchain);

    // Compile Metal 3 shaders (always)
    if shaders_dir.exists() {
        println!("cargo:rerun-if-changed=src/kernels/metal");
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
    // Compiles all `src/kernels/metal4/*.metal` shaders into
    // `pmetal_kernels_metal4.metallib`; skipped cleanly with zero warnings or
    // errors on macOS 14–15 / non-Metal-4 toolchains (M1–M4).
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
        let mut metal4_files: Vec<PathBuf> = metal_sources(&metal4_dir).collect();
        metal4_files.sort();
        if !metal4_files.is_empty() {
            println!("cargo:rerun-if-changed=src/kernels/metal4");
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

/// Resolved Metal compiler/linker invocation.
///
/// On Xcode 15–16 `xcrun -sdk macosx metal` resolves the compiler directly.
/// On Xcode 26/27+ Apple ships the Metal compiler as a cryptex-mounted
/// `MobileAsset` (`MetalToolchain`), which `xcrun` can fail to resolve in
/// non-interactive or restricted environments even when installed; we fall back
/// to `xcodebuild -showComponent MetalToolchain` and the cryptex mount path.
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
    // Link against Accelerate.framework for vDSP vector operations
    println!("cargo:rustc-link-lib=framework=Accelerate");

    // Conditionally link IOSurface.framework when ANE feature is active
    if env::var("CARGO_FEATURE_ANE").is_ok() {
        println!("cargo:rustc-link-lib=framework=IOSurface");
        println!("cargo:rustc-link-lib=framework=CoreFoundation");
        // AppleNeuralEngine.framework is loaded at runtime via dlopen, not linked here
    }
}

/// Run the resolved `metal` compiler with `args`, feeding `stdin` if given.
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

/// Detect the maximum Metal language version the toolchain supports.
///
/// `__METAL_VERSION__` is determined by the chosen `-std=` flag. Without one,
/// the compiler falls back to its default (e.g. `metal3.1` on many SDKs even
/// when `metal4.0` is available), so a bare `metal -E` returns 310 on SDK 26+.
/// We probe `-std=metal4.1`, `-std=metal4.0`, and `-std=metal3.1` explicitly:
/// the highest accepted standard preprocesses `__METAL_VERSION__` (`410`,
/// `400`, or `310`). Returns 0 when nothing works (should be rare — means the
/// toolchain is broken, not just old).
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

/// The compiler's own version banner. A shader compiled by another compiler is
/// not the same shader, so a change in this invalidates every object.
fn compiler_identity(toolchain: &MetalToolchain) -> String {
    run_metal(toolchain, &["--version"], None)
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default()
}

/// Detect macOS SDK version as `(major, minor)` (e.g. `26.2.1` -> `(26, 2)`,
/// `26.12` -> `(26, 12)` without floating-point rounding bugs).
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

    // 1. Ask xcodebuild for the mounted MetalToolchain identifier and search path.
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

        // Prefer `TOOLCHAINS=<id> xcrun -sdk macosx metal` so xcrun supplies
        // the exact SDK, framework search paths, and compiler environment.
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

    // 2. Scan cryptexd mounts directly (newest version first) in case xcodebuild
    //    IPC is unavailable in the build environment.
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
/// `MetalToolchain` mount.
///
/// Provides actionable installation instructions on failure instead of
/// a cryptic "Failed to run Metal compiler" panic.
fn resolve_metal_toolchain() -> MetalToolchain {
    // Prefer standard `xcrun -sdk macosx metal` when it actually executes.
    let default_xcrun = MetalToolchain::Xcrun { toolchain_id: None };
    if run_metal(&default_xcrun, &["--version"], None).is_some_and(|o| o.status.success()) {
        return default_xcrun;
    }

    // Fall back to the mounted Xcode 26/27 MetalToolchain cryptex.
    if let Some(tc) = resolve_cryptex_metal_toolchain() {
        return tc;
    }

    // Check whether xcrun exists at all so the error message stays specific.
    match Command::new("xcrun").args(["--find", "metal"]).output() {
        Ok(_) => panic!(
            "\n\
             ╔══════════════════════════════════════════════════════════════════╗\n\
             ║  Metal compiler not found                                       ║\n\
             ╚══════════════════════════════════════════════════════════════════╝\n\n\
             PMetal requires the Metal shader compiler to build.\n\n\
             To install:\n\
             1. Install Xcode from the App Store (or Command Line Tools):\n\
                xcode-select --install\n\n\
             2. Accept the Xcode license:\n\
                sudo xcodebuild -license accept\n\n\
             3. Download the Metal toolchain:\n\
                xcodebuild -downloadComponent MetalToolchain\n\n\
             4. Restart your terminal (or reboot) after installation.\n\n\
             If you have Xcode installed but metal is not found, try:\n\
                sudo xcode-select -s /Applications/Xcode.app/Contents/Developer\n"
        ),
        Err(e) => panic!(
            "\n\
             ╔══════════════════════════════════════════════════════════════════╗\n\
             ║  xcrun not found — Xcode Command Line Tools required            ║\n\
             ╚══════════════════════════════════════════════════════════════════╝\n\n\
             PMetal requires Xcode Command Line Tools to compile Metal shaders.\n\n\
             To install:\n\
                xcode-select --install\n\n\
             After installation, restart your terminal and try again.\n\n\
             Error: {e}\n"
        ),
    }
}

/// The `.metal` files directly in `dir`.
fn metal_sources(dir: &Path) -> impl Iterator<Item = PathBuf> {
    fs::read_dir(dir).into_iter().flatten().filter_map(|entry| {
        let path = entry.ok()?.path();
        (path.extension()?.to_str()? == "metal").then_some(path)
    })
}

fn modified(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest modification time among every file in `dirs` (shaders and the
/// headers they share).
fn newest_input(dirs: &[&Path]) -> Option<SystemTime> {
    dirs.iter()
        .flat_map(|dir| fs::read_dir(dir).into_iter().flatten())
        .filter_map(|entry| modified(&entry.ok()?.path()))
        .max()
}

/// Compile `shaders_dir`'s `.metal` files into `<lib_name>.metallib` in
/// `out_dir`, and return that path.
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

    let mut metal_files: Vec<PathBuf> = metal_sources(shaders_dir).collect();
    metal_files.sort();

    for metal_file in &metal_files {
        println!("cargo:rerun-if-changed={}", metal_file.display());
    }

    if metal_files.is_empty() {
        println!("cargo:warning=No .metal files found in {:?}", shaders_dir);
    }

    // Shaders include headers from their own directory and from `metal/`, so a
    // change to any file in either invalidates every object (the headers are
    // shared and the include graph is not tracked).
    let shared_dir = shaders_dir.parent().unwrap().join("metal");
    let newest_source = newest_input(&[shaders_dir, &shared_dir]);

    // The flags, compiler and shader set a cached library was built with. A
    // mismatch rebuilds everything (a deleted shader would otherwise live on
    // in the old library).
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

    // Compile the stale shaders concurrently, as many at a time as cargo's
    // job count (the compiler is the whole cost of a clean build).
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

    // Link all .air files into a single .metallib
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
        // Recorded only now that every object built: an interrupted build
        // leaves no stamp, so the next one starts over.
        fs::write(&stamp_path, &flags).expect("Failed to record shader flags");
    }

    // Set env var for embedding — uppercase lib name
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

/// Compile one `.metal` file to `.air`, panicking with the compiler's output
/// if it fails.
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
        .args([
            // Metal language standard
            std_flag,
            // Optimization flags
            "-O3",
            // Enable fast math for ML workloads
            "-ffast-math",
            // Target Apple Silicon
            "-target",
            target,
        ])
        // Include path for shared headers (both metal/ and metal4/)
        .arg("-I")
        .arg(shaders_dir)
        .arg("-I")
        .arg(shared_dir)
        // Compile to AIR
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
