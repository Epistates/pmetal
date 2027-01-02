//! Build script for compiling Metal shaders and enforcing compile-time
//! MSL <-> Rust parameter struct ABI parity.
//!
//! Features:
//! - Dual compilation:
//!   - Metal 3 (macOS 14.0+): All shaders in `src/kernels/metal/`
//!   - Metal 4 (macOS 26.2+ / macOS 27.0+): MPP/NAX shaders in `src/kernels/metal4/`
//!     compiled with `-std=metal4.1` / `air64-apple-macos27.0` (or `-std=metal4.0`
//!     / `air64-apple-macos26.2`).
//! - **Per-shader `-MMD` depfile tracking**: each `.metal` shader emits
//!   `-MMD -MP -MT <air> -MF <air>.d` and tracks header staleness individually
//!   rather than recompiling the entire directory on an unrelated edit.
//! - **Strict cryptex & `InstalledDir:` matching**: extracts `InstalledDir:`
//!   from `xcrun metal --version` so `metal` and `metallib` always match the
//!   active Xcode toolchain, and refuses ambiguous cryptex mounts.
//! - **Compile-time MSL <-> Rust struct ABI guard**: parses every `struct *Params`
//!   in `.metal` shaders, verifies field sizes, alignments, and byte offsets
//!   against `#[repr(C)]` Rust parameter structs, and emits `msl_abi_layouts.rs`
//!   for compile-time `const` checks in `msl_layout.rs`.
//! - Always emits `embedded_msl.rs` so environments without the offline Metal
//!   compiler cryptex fall back cleanly to runtime `newLibraryWithSource:`.

use std::collections::{BTreeMap, BTreeSet};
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
    let kernels_dir = manifest_dir.join("src").join("kernels");
    let shaders_dir = kernels_dir.join("metal");
    let metal4_dir = kernels_dir.join("metal4");

    // Declare custom cfgs for unexpected_cfgs check-cfg lint
    println!("cargo::rustc-check-cfg=cfg(has_metal4)");
    println!("cargo::rustc-check-cfg=cfg(has_metal4_1)");
    println!("cargo::rustc-check-cfg=cfg(pmetal_runtime_msl_fallback)");

    println!("cargo:rerun-if-changed=src/kernels");
    if shaders_dir.exists() {
        println!("cargo:rerun-if-changed=src/kernels/metal");
    }
    if metal4_dir.exists() {
        println!("cargo:rerun-if-changed=src/kernels/metal4");
    }

    // Parse all MSL `struct *Params` definitions, verify Rust `#[repr(C)]`
    // struct parity at build time, and emit `OUT_DIR/msl_abi_layouts.rs`.
    verify_and_emit_msl_abi_layouts(&kernels_dir, &shaders_dir, &metal4_dir, &out_dir);

    // docs.rs documents the crate on a Linux host with no Metal compiler.
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if env::var_os("DOCS_RS").is_some() {
        generate_embedded_msl(&shaders_dir, &metal4_dir, &out_dir, "docs-rs");
        fs::write(out_dir.join("pmetal_kernels.metallib"), b"").unwrap();
        let _ = fs::remove_file(out_dir.join("pmetal_kernels.flags"));
        return;
    }

    // Check if we're on macOS
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "macos" {
        generate_embedded_msl(&shaders_dir, &metal4_dir, &out_dir, "non-macos");
        println!("cargo:warning=Metal shaders only compile on macOS");
        return;
    }

    println!("cargo:rerun-if-env-changed=PMETAL_PREBUILT_METALLIB");
    println!("cargo:rerun-if-env-changed=PMETAL_PREBUILT_METAL4_METALLIB");
    println!("cargo:rerun-if-env-changed=PMETAL_PREBUILT_METAL4_1");
    println!("cargo:rerun-if-env-changed=PMETAL_FORCE_RUNTIME_MSL");
    println!("cargo:rerun-if-env-changed=PMETAL_METAL_TOOLS");
    println!("cargo:rerun-if-env-changed=METAL_TOOLS");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo:rerun-if-env-changed=SDKROOT");

    // Optional prebuilt metallib override.
    if let Ok(prebuilt) = env::var("PMETAL_PREBUILT_METALLIB") {
        generate_embedded_msl(&shaders_dir, &metal4_dir, &out_dir, "prebuilt-metallib");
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
        generate_embedded_msl(&shaders_dir, &metal4_dir, &out_dir, "runtime-msl-forced");
        emit_runtime_msl_fallback(&out_dir, "PMETAL_FORCE_RUNTIME_MSL=1");
        link_macos_frameworks();
        return;
    }

    // Resolve Metal toolchain; if absent or unreachable (e.g., sandboxed build
    // without MetalToolchain cryptex access, or ambiguous cryptex mounts),
    // fall back to runtime MSL compilation instead of panicking.
    let Some(toolchain) = try_resolve_metal_toolchain() else {
        generate_embedded_msl(&shaders_dir, &metal4_dir, &out_dir, "runtime-msl-fallback");
        emit_runtime_msl_fallback(
            &out_dir,
            "offline Metal compiler (xcrun metal / MetalToolchain cryptex) is unavailable",
        );
        link_macos_frameworks();
        return;
    };

    // Detect Metal compiler version, SDK version, and canonical compiler identity.
    let metal_version = detect_metal_version(&toolchain);
    let sdk_version = detect_sdk_version();
    let compiler_id = compiler_identity(&toolchain);
    let compiler_summary = format!(
        "{} | sdk={}.{} | metal={}",
        compiler_id.lines().next().unwrap_or("unknown-metal").trim(),
        sdk_version.0,
        sdk_version.1,
        metal_version,
    );
    generate_embedded_msl(&shaders_dir, &metal4_dir, &out_dir, &compiler_summary);

    // Compile Metal 3 shaders (always)
    if shaders_dir.exists() {
        compile_metal_shaders(
            &toolchain,
            &manifest_dir,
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
                &manifest_dir,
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

/// FNV-1a 64-bit hash used to fingerprint embedded MSL sources and compiler
/// identity for `MTLBinaryArchive` cache invalidation.
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn fnv1a_str(s: &str) -> u64 {
    fnv1a_update(0xcbf2_9ce4_8422_2325, s.as_bytes())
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

fn collect_rs_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();
    for path in children {
        if path.is_dir() {
            collect_rs_files_recursive(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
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

fn generate_embedded_msl(
    metal3_dir: &Path,
    metal4_dir: &Path,
    out_dir: &Path,
    compiler_summary: &str,
) {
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

    let compiler_hash = fnv1a_str(compiler_summary);
    let _ = writeln!(out, "#[allow(dead_code)]");
    let _ = writeln!(
        out,
        "pub(crate) const EMBEDDED_MSL_HASH: u64 = {hash:#018x};"
    );
    let _ = writeln!(out, "#[allow(dead_code)]");
    let _ = writeln!(
        out,
        "pub(crate) const EMBEDDED_METAL_COMPILER_ID: &str = {compiler_summary:?};"
    );
    let _ = writeln!(out, "#[allow(dead_code)]");
    let _ = writeln!(
        out,
        "pub(crate) const EMBEDDED_METAL_COMPILER_HASH: u64 = {compiler_hash:#018x};"
    );

    fs::write(out_dir.join("embedded_msl.rs"), out).expect("Failed to write embedded_msl.rs");
}

// ─────────────────────────────────────────────────────────────────────────────
// Compile-time MSL <-> Rust `struct *Params` ABI reflection & verification
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
struct AbiField {
    name: String,
    ty: String,
    size: usize,
    align: usize,
    offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AbiStruct {
    name: String,
    source_file: String,
    size: usize,
    align: usize,
    fields: Vec<AbiField>,
}

fn strip_c_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn align_up(offset: usize, align: usize) -> usize {
    if align <= 1 {
        offset
    } else {
        (offset + align - 1) & !(align - 1)
    }
}

/// Metal Shading Language Table 2.1 scalar & vector type `(size, align)`.
fn msl_type_size_align(raw_ty: &str) -> Option<(usize, usize)> {
    let cleaned = raw_ty
        .replace("metal::", "")
        .replace("const ", "")
        .replace("unsigned ", "u")
        .trim()
        .to_string();
    let (size, align) = match cleaned.as_str() {
        "bool" | "char" | "uchar" | "int8_t" | "uint8_t" => (1, 1),
        "short" | "ushort" | "int16_t" | "uint16_t" | "half" | "bfloat" => (2, 2),
        "int" | "uint" | "int32_t" | "uint32_t" | "float" => (4, 4),
        "long" | "ulong" | "int64_t" | "uint64_t" | "size_t" | "ptrdiff_t" | "double" => (8, 8),
        "char2" | "uchar2" => (2, 2),
        "char4" | "uchar4" => (4, 4),
        "short2" | "ushort2" | "half2" | "bfloat2" => (4, 4),
        "short4" | "ushort4" | "half4" | "bfloat4" => (8, 8),
        "int2" | "uint2" | "float2" => (8, 8),
        "int3" | "uint3" | "float3" => (16, 16),
        "packed_int3" | "packed_uint3" | "packed_float3" => (12, 4),
        "int4" | "uint4" | "float4" => (16, 16),
        "long2" | "ulong2" => (16, 16),
        _ => return None,
    };
    Some((size, align))
}

fn rust_type_size_align(raw_ty: &str) -> Option<(usize, usize)> {
    let ty = raw_ty.trim();
    if let Some(inner) = ty.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let (elem_ty, count_str) = inner.split_once(';')?;
        let count: usize = count_str.trim().parse().ok()?;
        let (es, ea) = rust_type_size_align(elem_ty)?;
        return Some((es.checked_mul(count)?, ea));
    }
    let last = ty.rsplit("::").next().unwrap_or(ty).trim();
    let (size, align) = match last {
        "bool" | "u8" | "i8" => (1, 1),
        "u16" | "i16" | "f16" | "bf16" => (2, 2),
        "u32" | "i32" | "f32" => (4, 4),
        "u64" | "i64" | "f64" | "usize" | "isize" => (8, 8),
        _ => return None,
    };
    Some((size, align))
}

fn parse_msl_param_structs(source: &str, file_label: &str) -> Vec<AbiStruct> {
    let cleaned = strip_c_comments(source);
    let mut result = Vec::new();
    let bytes = cleaned.as_bytes();
    let mut idx = 0;

    while let Some(rel) = cleaned[idx..].find("struct ") {
        let start = idx + rel;
        // Require word boundary before `struct`
        if start > 0 {
            let prev = bytes[start - 1];
            if prev.is_ascii_alphanumeric() || prev == b'_' {
                idx = start + 7;
                continue;
            }
        }
        let after_kw = start + 7;
        let rest = &cleaned[after_kw..];
        let trimmed = rest.trim_start();
        let ws = rest.len() - trimmed.len();
        let name_end = trimmed
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(trimmed.len());
        let name = &trimmed[..name_end];
        if !name.ends_with("Params") {
            idx = after_kw + ws + name_end.max(1);
            continue;
        }
        let after_name = &trimmed[name_end..];
        let after_name_trim = after_name.trim_start();
        if !after_name_trim.starts_with('{') {
            idx = after_kw + ws + name_end;
            continue;
        }
        let brace_pos = after_kw + ws + name_end + (after_name.len() - after_name_trim.len());
        let Some(close_rel) = cleaned[brace_pos + 1..].find('}') else {
            break;
        };
        let body = &cleaned[brace_pos + 1..brace_pos + 1 + close_rel];
        idx = brace_pos + 1 + close_rel + 1;

        let mut offset = 0usize;
        let mut max_align = 1usize;
        let mut fields = Vec::new();
        for stmt in body.split(';') {
            let stmt = stmt.trim();
            if stmt.is_empty() || stmt.starts_with('#') {
                continue;
            }
            // Handle declarations like `uint M` or `uint pad[3]` or `uint a, b`.
            let tokens: Vec<&str> = stmt.split_whitespace().collect();
            if tokens.len() < 2 {
                continue;
            }
            // Determine type prefix (e.g., `unsigned int` vs `uint`).
            let (ty_str, decl_slice) = if tokens[0] == "unsigned" && tokens.len() >= 3 {
                (format!("unsigned {}", tokens[1]), &tokens[2..])
            } else {
                (tokens[0].to_string(), &tokens[1..])
            };
            let Some((base_size, base_align)) = msl_type_size_align(&ty_str) else {
                panic!(
                    "build.rs MSL ABI guard: unknown MSL type '{ty_str}' in struct {name} ({file_label})"
                );
            };
            let decls_joined = decl_slice.join(" ");
            for decl in decls_joined.split(',') {
                let decl = decl.trim();
                if decl.is_empty() {
                    continue;
                }
                let (field_name, count) = if let Some((n, arr)) = decl.split_once('[') {
                    let count_str = arr.trim_end_matches(']').trim();
                    let count: usize = count_str.parse().unwrap_or_else(|_| {
                            panic!(
                                "build.rs MSL ABI guard: non-literal array bound '{arr}' in {name}.{n} ({file_label})"
                            )
                        });
                    (n.trim().to_string(), count)
                } else {
                    (decl.to_string(), 1usize)
                };
                let size = base_size * count;
                offset = align_up(offset, base_align);
                max_align = max_align.max(base_align);
                fields.push(AbiField {
                    name: field_name,
                    ty: if count > 1 {
                        format!("{ty_str}[{count}]")
                    } else {
                        ty_str.clone()
                    },
                    size,
                    align: base_align,
                    offset,
                });
                offset += size;
            }
        }
        let total_size = align_up(offset, max_align);
        result.push(AbiStruct {
            name: name.to_string(),
            source_file: file_label.to_string(),
            size: total_size,
            align: max_align,
            fields,
        });
    }

    result
}

fn parse_rust_repr_c_param_structs(source: &str, file_label: &str) -> Vec<AbiStruct> {
    // Stop scanning at `#[cfg(test)]` module boundary so synthetic test structs
    // do not collide with production kernel parameter structs.
    let prod_slice = source.split("#[cfg(test)]").next().unwrap_or(source);
    let cleaned = strip_c_comments(prod_slice);
    let mut result = Vec::new();
    let mut idx = 0;

    while let Some(rel) = cleaned[idx..].find("struct ") {
        let start = idx + rel;
        if start > 0 {
            let prev = cleaned.as_bytes()[start - 1];
            if prev.is_ascii_alphanumeric() || prev == b'_' {
                idx = start + 7;
                continue;
            }
        }
        let after_kw = start + 7;
        let rest = &cleaned[after_kw..];
        let trimmed = rest.trim_start();
        let ws = rest.len() - trimmed.len();
        let name_end = trimmed
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(trimmed.len());
        let name = &trimmed[..name_end];
        if !name.ends_with("Params") {
            idx = after_kw + ws + name_end.max(1);
            continue;
        }
        // Check preceding attributes window for `#[repr(C)]`.
        let lookback_start = start.saturating_sub(400);
        let lookback = &cleaned[lookback_start..start];
        if !lookback.contains("#[repr(C)]") {
            idx = after_kw + ws + name_end;
            continue;
        }
        let after_name = &trimmed[name_end..];
        let after_name_trim = after_name.trim_start();
        if !after_name_trim.starts_with('{') {
            idx = after_kw + ws + name_end;
            continue;
        }
        let brace_pos = after_kw + ws + name_end + (after_name.len() - after_name_trim.len());
        let Some(close_rel) = cleaned[brace_pos + 1..].find('}') else {
            break;
        };
        let body = &cleaned[brace_pos + 1..brace_pos + 1 + close_rel];
        idx = brace_pos + 1 + close_rel + 1;

        let mut offset = 0usize;
        let mut max_align = 1usize;
        let mut fields = Vec::new();

        for raw_line in body.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let line = line.trim_end_matches(',').trim();
            let Some((lhs, rhs)) = line.split_once(':') else {
                continue;
            };
            let field_name = lhs.split_whitespace().last().unwrap_or("").trim();
            if field_name.is_empty() {
                continue;
            }
            let ty_str = rhs.trim();
            let Some((size, align)) = rust_type_size_align(ty_str) else {
                panic!(
                    "build.rs MSL ABI guard: unsupported Rust field type '{ty_str}' in {name}.{field_name} ({file_label})"
                );
            };
            offset = align_up(offset, align);
            max_align = max_align.max(align);
            fields.push(AbiField {
                name: field_name.to_string(),
                ty: ty_str.to_string(),
                size,
                align,
                offset,
            });
            offset += size;
        }
        let total_size = align_up(offset, max_align);
        result.push(AbiStruct {
            name: name.to_string(),
            source_file: file_label.to_string(),
            size: total_size,
            align: max_align,
            fields,
        });
    }

    result
}

fn to_upper_snake(ident: &str) -> String {
    let mut out = String::with_capacity(ident.len() + 8);
    let chars: Vec<char> = ident.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if c == '_' {
            out.push('_');
        } else if c.is_ascii_uppercase() {
            if i > 0 {
                let prev = chars[i - 1];
                let next_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
                if prev.is_ascii_lowercase()
                    || prev.is_ascii_digit()
                    || (prev.is_ascii_uppercase() && next_lower)
                {
                    out.push('_');
                }
            }
            out.push(c);
        } else {
            out.push(c.to_ascii_uppercase());
        }
    }
    out
}

fn verify_and_emit_msl_abi_layouts(
    kernels_dir: &Path,
    metal3_dir: &Path,
    metal4_dir: &Path,
    out_dir: &Path,
) {
    let mut msl_map: BTreeMap<String, AbiStruct> = BTreeMap::new();

    for dir in [metal3_dir, metal4_dir] {
        for path in files_with_ext(dir, "metal") {
            let label = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let src = fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("Failed to read {}: {e}", path.display()));
            for st in parse_msl_param_structs(&src, &label) {
                if let Some(prev) = msl_map.get(&st.name) {
                    if prev.size != st.size
                        || prev.align != st.align
                        || prev.fields.len() != st.fields.len()
                        || prev.fields.iter().zip(&st.fields).any(|(a, b)| {
                            a.offset != b.offset || a.size != b.size || a.align != b.align
                        })
                    {
                        panic!(
                            "MSL struct ABI mismatch between {} and {} for `{}`:\n  first:  {:?}\n  second: {:?}",
                            prev.source_file, st.source_file, st.name, prev, st
                        );
                    }
                } else {
                    msl_map.insert(st.name.clone(), st);
                }
            }
        }
    }

    // Cross-check every `#[repr(C)] struct *Params` in `src/kernels/**/*.rs`
    // against its matching MSL `struct *Params`.
    let mut rs_files = Vec::new();
    collect_rs_files_recursive(kernels_dir, &mut rs_files);
    for path in &rs_files {
        println!("cargo:rerun-if-changed={}", path.display());
        let label = path
            .strip_prefix(kernels_dir)
            .unwrap_or(path)
            .to_string_lossy()
            .into_owned();
        let src = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("Failed to read {}: {e}", path.display()));
        for rust_st in parse_rust_repr_c_param_structs(&src, &label) {
            let Some(msl_st) = msl_map.get(&rust_st.name) else {
                continue;
            };
            if rust_st.size != msl_st.size
                || rust_st.align != msl_st.align
                || rust_st.fields.len() != msl_st.fields.len()
            {
                panic!(
                    "MSL <-> Rust ABI mismatch for `{}` (MSL: {}, Rust: {}):\n  MSL:  size={} align={} fields={:?}\n  Rust: size={} align={} fields={:?}",
                    rust_st.name,
                    msl_st.source_file,
                    rust_st.source_file,
                    msl_st.size,
                    msl_st.align,
                    msl_st.fields,
                    rust_st.size,
                    rust_st.align,
                    rust_st.fields,
                );
            }
            for (mf, rf) in msl_st.fields.iter().zip(&rust_st.fields) {
                let m_norm = mf.name.trim_start_matches('_').to_ascii_lowercase();
                let r_norm = rf.name.trim_start_matches('_').to_ascii_lowercase();
                if mf.offset != rf.offset
                    || mf.size != rf.size
                    || mf.align != rf.align
                    || m_norm != r_norm
                {
                    panic!(
                        "MSL <-> Rust field ABI mismatch in `{}` (MSL: {}, Rust: {}):\n  MSL  field `{}` ({}): offset={} size={} align={}\n  Rust field `{}` ({}): offset={} size={} align={}",
                        rust_st.name,
                        msl_st.source_file,
                        rust_st.source_file,
                        mf.name,
                        mf.ty,
                        mf.offset,
                        mf.size,
                        mf.align,
                        rf.name,
                        rf.ty,
                        rf.offset,
                        rf.size,
                        rf.align,
                    );
                }
            }
        }
    }

    // Emit `OUT_DIR/msl_abi_layouts.rs` for compile-time `const` assertions
    // inside `src/msl_layout.rs`.
    let mut code = String::from("// Auto-generated by build.rs; do not edit.\n\n");
    let _ = writeln!(code, "#[allow(dead_code)]");
    let _ = writeln!(code, "#[derive(Debug, Clone, Copy, PartialEq, Eq)]");
    let _ = writeln!(code, "pub(crate) struct GeneratedMslFieldAbi {{");
    let _ = writeln!(code, "    pub(crate) name: &'static str,");
    let _ = writeln!(code, "    pub(crate) msl_type: &'static str,");
    let _ = writeln!(code, "    pub(crate) offset: usize,");
    let _ = writeln!(code, "    pub(crate) size: usize,");
    let _ = writeln!(code, "    pub(crate) align: usize,");
    let _ = writeln!(code, "}}\n");

    let _ = writeln!(code, "#[allow(dead_code)]");
    let _ = writeln!(code, "#[derive(Debug, Clone, Copy, PartialEq, Eq)]");
    let _ = writeln!(code, "pub(crate) struct GeneratedMslStructAbi {{");
    let _ = writeln!(code, "    pub(crate) name: &'static str,");
    let _ = writeln!(code, "    pub(crate) source_file: &'static str,");
    let _ = writeln!(code, "    pub(crate) size: usize,");
    let _ = writeln!(code, "    pub(crate) align: usize,");
    let _ = writeln!(
        code,
        "    pub(crate) fields: &'static [GeneratedMslFieldAbi],"
    );
    let _ = writeln!(code, "}}\n");

    for st in msl_map.values() {
        let prefix = to_upper_snake(&st.name);
        let _ = writeln!(code, "#[allow(dead_code)]");
        let _ = writeln!(
            code,
            "pub(crate) const MSL_SIZE_{prefix}: usize = {};",
            st.size
        );
        let _ = writeln!(code, "#[allow(dead_code)]");
        let _ = writeln!(
            code,
            "pub(crate) const MSL_ALIGN_{prefix}: usize = {};",
            st.align
        );
        for f in &st.fields {
            let f_upper = to_upper_snake(&f.name);
            let _ = writeln!(code, "#[allow(dead_code)]");
            let _ = writeln!(
                code,
                "pub(crate) const MSL_OFF_{prefix}_{f_upper}: usize = {};",
                f.offset
            );
        }
    }

    let _ = writeln!(code, "\n#[allow(dead_code)]");
    let _ = writeln!(
        code,
        "pub(crate) const GENERATED_MSL_PARAM_STRUCTS: &[GeneratedMslStructAbi] = &["
    );
    for st in msl_map.values() {
        let _ = writeln!(code, "    GeneratedMslStructAbi {{");
        let _ = writeln!(code, "        name: {:?},", st.name);
        let _ = writeln!(code, "        source_file: {:?},", st.source_file);
        let _ = writeln!(code, "        size: {},", st.size);
        let _ = writeln!(code, "        align: {},", st.align);
        let _ = writeln!(code, "        fields: &[");
        for f in &st.fields {
            let _ = writeln!(
                code,
                "            GeneratedMslFieldAbi {{ name: {:?}, msl_type: {:?}, offset: {}, size: {}, align: {} }},",
                f.name, f.ty, f.offset, f.size, f.align
            );
        }
        let _ = writeln!(code, "        ],");
        let _ = writeln!(code, "    }},");
    }
    let _ = writeln!(code, "];");

    fs::write(out_dir.join("msl_abi_layouts.rs"), code)
        .expect("Failed to write msl_abi_layouts.rs");
}

// ─────────────────────────────────────────────────────────────────────────────
// Strict Apple Metal Toolchain Resolution (InstalledDir + Cryptex Pinning)
// ─────────────────────────────────────────────────────────────────────────────

/// Resolved Metal compiler/linker invocation pinned to one consistent Apple
/// toolchain directory.
#[derive(Debug, Clone)]
enum MetalToolchain {
    /// Pinned directly to a verified toolchain bin directory (extracted from
    /// `InstalledDir:` of `xcrun metal --version`, `PMETAL_METAL_TOOLS`, or
    /// an unambiguous Xcode `major.minor` cryptex mount).
    Pinned {
        metal: PathBuf,
        metallib: PathBuf,
        sdk_path: Option<PathBuf>,
    },
    /// Fallback `xcrun` invocation when `InstalledDir:` did not contain
    /// companion tools directly.
    Xcrun { toolchain_id: Option<String> },
}

impl MetalToolchain {
    fn metal_command(&self) -> Command {
        match self {
            Self::Pinned {
                metal, sdk_path, ..
            } => {
                let mut cmd = Command::new(metal);
                if let Some(sdk) = sdk_path {
                    cmd.arg("-isysroot").arg(sdk);
                }
                cmd
            }
            Self::Xcrun { toolchain_id } => {
                let mut cmd = Command::new("xcrun");
                cmd.env_remove("SDKROOT");
                if let Some(id) = toolchain_id {
                    cmd.env("TOOLCHAINS", id);
                }
                cmd.args(["-sdk", "macosx", "metal"]);
                cmd
            }
        }
    }

    fn metallib_command(&self) -> Command {
        match self {
            Self::Pinned { metallib, .. } => Command::new(metallib),
            Self::Xcrun { toolchain_id } => {
                let mut cmd = Command::new("xcrun");
                cmd.env_remove("SDKROOT");
                if let Some(id) = toolchain_id {
                    cmd.env("TOOLCHAINS", id);
                }
                cmd.args(["-sdk", "macosx", "metallib"]);
                cmd
            }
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
        .map(|o| {
            let mut s = String::from_utf8_lossy(&o.stdout).into_owned();
            if s.trim().is_empty() {
                s = String::from_utf8_lossy(&o.stderr).into_owned();
            }
            s
        })
        .unwrap_or_default()
}

fn detect_sdk_version() -> (u32, u32) {
    let output = Command::new("xcrun")
        .env_remove("SDKROOT")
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
        .env_remove("SDKROOT")
        .args(["-sdk", "macosx", "--show-sdk-path"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!path.is_empty()).then(|| PathBuf::from(path))
}

fn detect_xcode_major_minor() -> Option<String> {
    let output = Command::new("xcodebuild")
        .env_remove("SDKROOT")
        .arg("-version")
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("Xcode ") {
            let mut parts = rest.trim().split('.');
            let major = parts.next()?.trim();
            let minor = parts.next().unwrap_or("0").trim();
            if major.chars().all(|c| c.is_ascii_digit())
                && minor.chars().all(|c| c.is_ascii_digit())
            {
                return Some(format!("{major}.{minor}"));
            }
        }
    }
    None
}

fn extract_installed_dir(version_output: &std::process::Output) -> Option<PathBuf> {
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&version_output.stdout),
        String::from_utf8_lossy(&version_output.stderr)
    );
    for line in combined.lines() {
        if let Some(raw) = line.trim().strip_prefix("InstalledDir:") {
            let dir = raw.trim();
            if !dir.is_empty() {
                return Some(PathBuf::from(dir));
            }
        }
    }
    None
}

fn pinned_toolchain_from_bin_dir(
    bin_dir: &Path,
    sdk_path: Option<PathBuf>,
) -> Option<MetalToolchain> {
    let metal = bin_dir.join("metal");
    let metallib = bin_dir.join("metallib");
    if metal.is_file() && metallib.is_file() {
        let tc = MetalToolchain::Pinned {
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

fn pinned_toolchain_from_cryptex_root(
    root: &Path,
    sdk_path: Option<PathBuf>,
) -> Option<MetalToolchain> {
    for rel in [
        "Metal.xctoolchain/usr/metal/current/bin",
        "Metal.xctoolchain/usr/bin",
    ] {
        let bin = root.join(rel);
        if let Some(tc) = pinned_toolchain_from_bin_dir(&bin, sdk_path.clone()) {
            return Some(tc);
        }
    }
    None
}

fn resolve_cryptex_metal_toolchain(sdk_path: Option<PathBuf>) -> Option<MetalToolchain> {
    // 1. Query `xcodebuild -showComponent MetalToolchain` first; if it names a
    // specific toolchain identifier or search path, pin to its `InstalledDir:`.
    if let Ok(output) = Command::new("xcodebuild")
        .env_remove("SDKROOT")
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
            let probe = MetalToolchain::Xcrun {
                toolchain_id: Some(id.clone()),
            };
            if let Some(o) = run_metal(&probe, &["--version"], None)
                && o.status.success()
            {
                if let Some(dir) = extract_installed_dir(&o)
                    && let Some(pinned) = pinned_toolchain_from_bin_dir(&dir, sdk_path.clone())
                {
                    return Some(pinned);
                }
                return Some(probe);
            }
        }

        if let Some(root) = search_path
            && let Some(tc) = pinned_toolchain_from_cryptex_root(&root, sdk_path.clone())
        {
            return Some(tc);
        }
    }

    // 2. Cryptex mount scan: strictly match active Xcode `major.minor` and
    // refuse ambiguity if more than one mount matches.
    let xcode_ver = detect_xcode_major_minor()?;
    let prefix = format!("com.apple.MobileAsset.MetalToolchain-v{xcode_ver}.");
    let mnt_dir = Path::new("/private/var/run/com.apple.security.cryptexd/mnt");
    let mut matching_bins: BTreeSet<PathBuf> = BTreeSet::new();

    for entry in fs::read_dir(mnt_dir).into_iter().flatten().flatten() {
        let root = entry.path();
        let Some(name) = root.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with(&prefix) {
            continue;
        }
        for rel in [
            "Metal.xctoolchain/usr/metal/current/bin",
            "Metal.xctoolchain/usr/bin",
        ] {
            let bin = root.join(rel);
            if bin.join("metal").is_file() && bin.join("metallib").is_file() {
                let canon = bin.canonicalize().unwrap_or(bin);
                matching_bins.insert(canon);
                break;
            }
        }
    }

    if matching_bins.len() > 1 {
        let list: Vec<String> = matching_bins
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        println!(
            "cargo:warning=Refusing ambiguous MetalToolchain cryptex mounts for Xcode {xcode_ver}: {}. Set PMETAL_METAL_TOOLS to a specific bin directory.",
            list.join(", ")
        );
        return None;
    }

    let only_bin = matching_bins.into_iter().next()?;
    pinned_toolchain_from_bin_dir(&only_bin, sdk_path)
}

/// Resolve the Metal compiler toolchain via explicit `PMETAL_METAL_TOOLS` /
/// `METAL_TOOLS`, `xcrun metal --version` `InstalledDir:` extraction, or an
/// unambiguous Xcode `major.minor` cryptex mount.
fn try_resolve_metal_toolchain() -> Option<MetalToolchain> {
    let sdk_path = detect_sdk_path();

    for var in ["PMETAL_METAL_TOOLS", "METAL_TOOLS"] {
        if let Ok(raw) = env::var(var) {
            let dir = PathBuf::from(raw.trim());
            if let Some(tc) = pinned_toolchain_from_bin_dir(&dir, sdk_path.clone()) {
                return Some(tc);
            }
            println!(
                "cargo:warning={var}={} does not contain working metal/metallib binaries",
                dir.display()
            );
            return None;
        }
    }

    let default_xcrun = MetalToolchain::Xcrun { toolchain_id: None };
    if let Some(o) = run_metal(&default_xcrun, &["--version"], None)
        && o.status.success()
    {
        if let Some(dir) = extract_installed_dir(&o)
            && let Some(pinned) = pinned_toolchain_from_bin_dir(&dir, sdk_path.clone())
        {
            return Some(pinned);
        }
        return Some(default_xcrun);
    }

    resolve_cryptex_metal_toolchain(sdk_path)
}

// ─────────────────────────────────────────────────────────────────────────────
// Per-shader `-MMD` depfile parsing & incremental compilation
// ─────────────────────────────────────────────────────────────────────────────

fn modified(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Parse a GNU Make depfile generated by `metal -MMD -MP -MT <air> -MF <air>.d`
/// into prerequisite file paths, handling line continuations (`\`) and escaped
/// spaces (`\ `).
fn parse_depfile(dep_path: &Path) -> Option<Vec<PathBuf>> {
    let raw = fs::read_to_string(dep_path).ok()?;
    let mut deps = Vec::new();

    // Only parse the first rule (`<target>: <prereq1> <prereq2> ...`); `-MP`
    // emits empty phony target rules (`<header>:`) after it.
    let mut joined = String::new();
    for line in raw.lines() {
        let trimmed_end = line.trim_end_matches('\r');
        if let Some(without_slash) = trimmed_end.strip_suffix('\\') {
            joined.push_str(without_slash);
            joined.push(' ');
            continue;
        }
        joined.push_str(trimmed_end);
        break;
    }

    // Split on the first unescaped ':' that separates target from prerequisites.
    let bytes = joined.as_bytes();
    let mut colon_idx = None;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == b':' {
            colon_idx = Some(i);
            break;
        }
        i += 1;
    }
    let prereqs = &joined[colon_idx? + 1..];

    let mut cur = String::new();
    let pbytes = prereqs.as_bytes();
    let mut j = 0;
    while j < pbytes.len() {
        if pbytes[j] == b'\\' && j + 1 < pbytes.len() && pbytes[j + 1] == b' ' {
            cur.push(' ');
            j += 2;
            continue;
        }
        if pbytes[j].is_ascii_whitespace() {
            if !cur.is_empty() {
                deps.push(PathBuf::from(std::mem::take(&mut cur)));
            }
            j += 1;
            continue;
        }
        cur.push(pbytes[j] as char);
        j += 1;
    }
    if !cur.is_empty() {
        deps.push(PathBuf::from(cur));
    }
    (!deps.is_empty()).then_some(deps)
}

fn shader_is_stale(
    metal_file: &Path,
    air_file: &Path,
    dep_file: &Path,
    flags_unchanged: bool,
) -> bool {
    if !flags_unchanged {
        return true;
    }
    let Some(air_mtime) = modified(air_file) else {
        return true;
    };
    let Some(src_mtime) = modified(metal_file) else {
        return true;
    };
    if air_mtime < src_mtime {
        return true;
    }
    let Some(deps) = parse_depfile(dep_file) else {
        return true;
    };
    for dep in deps {
        let Some(dep_mtime) = modified(&dep) else {
            return true;
        };
        if air_mtime < dep_mtime {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn compile_metal_shaders(
    toolchain: &MetalToolchain,
    manifest_dir: &Path,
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
    let dep_files: Vec<PathBuf> = air_files
        .iter()
        .map(|air| PathBuf::from(format!("{}.d", air.display())))
        .collect();

    let stale: Vec<usize> = (0..metal_files.len())
        .filter(|&i| {
            shader_is_stale(
                &metal_files[i],
                &air_files[i],
                &dep_files[i],
                flags_unchanged,
            )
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
                        &dep_files[i],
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

    // Register local header dependencies from every shader's `-MMD` depfile so
    // Cargo re-runs `build.rs` whenever any included header changes.
    let canon_manifest = manifest_dir
        .canonicalize()
        .unwrap_or_else(|_| manifest_dir.to_path_buf());
    let mut emitted_deps: BTreeSet<PathBuf> = BTreeSet::new();
    for dep_file in &dep_files {
        if let Some(deps) = parse_depfile(dep_file) {
            for dep in deps {
                let canon = dep.canonicalize().unwrap_or(dep);
                if canon.starts_with(&canon_manifest) && emitted_deps.insert(canon.clone()) {
                    println!("cargo:rerun-if-changed={}", canon.display());
                }
            }
        }
    }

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
    dep_file: &Path,
    shaders_dir: &Path,
    shared_dir: &Path,
    std_flag: &str,
    target: &str,
    out_dir: &Path,
    cache_root: &Path,
) {
    let dep_tmp = PathBuf::from(format!("{}.tmp", dep_file.display()));
    let mut cmd = toolchain.metal_command();
    let output = cmd
        .env("HOME", out_dir)
        .env("XDG_CACHE_HOME", cache_root)
        .args([std_flag, "-O3", "-ffast-math", "-target", target])
        .arg("-I")
        .arg(shaders_dir)
        .arg("-I")
        .arg(shared_dir)
        .arg("-MMD")
        .arg("-MP")
        .arg("-MT")
        .arg(air_file)
        .arg("-MF")
        .arg(&dep_tmp)
        .arg("-c")
        .arg(metal_file)
        .arg("-o")
        .arg(air_file)
        .output()
        .expect("Failed to run Metal compiler (toolchain verified but execution failed)");

    if !output.status.success() {
        let _ = fs::remove_file(&dep_tmp);
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!(
            "Failed to compile Metal shader: {}\n\n--- compiler output ---\n{}",
            metal_file.display(),
            stderr
        );
    }

    if dep_tmp.is_file() {
        fs::rename(&dep_tmp, dep_file).unwrap_or_else(|e| {
            panic!(
                "Failed to commit shader depfile {} -> {}: {e}",
                dep_tmp.display(),
                dep_file.display()
            )
        });
    }
}
