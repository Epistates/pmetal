//! Versioned C-ABI contract and plugin manifest registry for custom PMetal
//! architectures, quantization kernels, and sampling hooks.
//!
//! Because PMetal enforces `unsafe_code = "deny"` in core workspace builds,
//! this module exports:
//! - The exact `PMETAL_PLUGIN_ABI_V1` `#[repr(C)]` struct & symbol specification
//!   alongside a generated C99 header ([`c_abi_header`]) so Rust, C, or Zig
//!   extensions can compile native shared libraries (`.dylib` / `.so`).
//! - Safe plugin manifest discovery & registration under `~/.pmetal/plugins/*/plugin.json`
//!   ([`PluginRegistry`]) and starter SDK crate scaffolding ([`scaffold_rust_plugin`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Magic ABI tag (`"PMTL"` << 16 | `0x0001`).
pub const PMETAL_PLUGIN_ABI_V1: u32 = 0x504D_0001;

/// C-ABI plugin category.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginKind {
    /// Custom model architecture implementation.
    Architecture = 1,
    /// Custom weight quantization / dequantization kernel.
    Quantization = 2,
    /// Custom logits processor / sampler.
    Sampler = 3,
}

/// Binary C-ABI header struct exported by native shared libraries (`pmetal_plugin_header`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PluginApiHeader {
    /// Must equal [`PMETAL_PLUGIN_ABI_V1`].
    pub abi_version: u32,
    /// Component category ([`PluginKind`] discriminant as `u32`).
    pub kind: u32,
    /// Pointer to UTF-8 plugin name bytes.
    pub name_ptr: *const u8,
    /// Length of plugin name in bytes.
    pub name_len: usize,
    /// Pointer to UTF-8 semver bytes.
    pub version_ptr: *const u8,
    /// Length of plugin version in bytes.
    pub version_len: usize,
}

impl PluginApiHeader {
    /// Decode `self.kind` into a typed [`PluginKind`], returning `None` if unknown.
    pub const fn plugin_kind(&self) -> Option<PluginKind> {
        match self.kind {
            1 => Some(PluginKind::Architecture),
            2 => Some(PluginKind::Quantization),
            3 => Some(PluginKind::Sampler),
            _ => None,
        }
    }
}

/// Binary descriptor for a custom quantization scheme plugin.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QuantPluginSpec {
    /// Pointer to scheme identifier (e.g. `"iq3_s"`).
    pub scheme_ptr: *const u8,
    /// Length of scheme identifier.
    pub scheme_len: usize,
    /// Bit width per element.
    pub bits: u8,
    /// Quantization group size.
    pub group_size: u16,
    /// Whether zero-points are symmetric (`true`) or affine (`false`).
    pub symmetric: bool,
}

/// Binary descriptor for a custom model architecture plugin.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ArchPluginSpec {
    /// Pointer to HuggingFace `model_type` string.
    pub model_type_ptr: *const u8,
    /// Length of `model_type`.
    pub model_type_len: usize,
    /// Default RoPE theta base.
    pub default_rope_theta: f32,
    /// Default RMSNorm epsilon.
    pub rms_norm_eps: f32,
}

/// Declarative plugin manifest (`plugin.json`) stored in `~/.pmetal/plugins/<name>/`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginManifest {
    /// Unique plugin identifier.
    pub name: String,
    /// Semantic version string.
    pub version: String,
    /// ABI version (defaults to [`PMETAL_PLUGIN_ABI_V1`]).
    #[serde(default = "default_abi_v1")]
    pub abi_version: u32,
    /// Plugin category.
    pub kind: PluginKind,
    /// Relative path to compiled shared library (e.g. `target/release/libfoo.dylib`) or worker executable.
    pub entrypoint: String,
    /// Optional model type or quantization scheme advertised.
    #[serde(default)]
    pub provides: Vec<String>,
    /// Optional description.
    #[serde(default)]
    pub description: Option<String>,
}

fn default_abi_v1() -> u32 {
    PMETAL_PLUGIN_ABI_V1
}

/// Discovered plugins indexed by name.
#[derive(Debug, Clone, Default)]
pub struct PluginRegistry {
    plugins: BTreeMap<String, (PathBuf, PluginManifest)>,
}

impl PluginRegistry {
    /// Default user plugin root: `~/.pmetal/plugins`.
    pub fn default_dir() -> Option<PathBuf> {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|h| h.join(".pmetal").join("plugins"))
    }

    /// Scan `dir` for valid `plugin.json` manifests matching [`PMETAL_PLUGIN_ABI_V1`].
    pub fn discover(dir: &Path) -> Self {
        let mut reg = Self::default();
        let Ok(entries) = std::fs::read_dir(dir) else {
            return reg;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let manifest_path = p.join("plugin.json");
            if !manifest_path.is_file() {
                continue;
            }
            if let Ok(raw) = std::fs::read_to_string(&manifest_path)
                && let Ok(manifest) = serde_json::from_str::<PluginManifest>(&raw)
                && manifest.abi_version == PMETAL_PLUGIN_ABI_V1
            {
                reg.plugins.insert(manifest.name.clone(), (p, manifest));
            }
        }
        reg
    }

    /// Iterate registered plugins.
    pub fn list(&self) -> Vec<(&PathBuf, &PluginManifest)> {
        self.plugins.values().map(|(p, m)| (p, m)).collect()
    }
}

/// Emit the C99 ABI header corresponding to [`PluginApiHeader`], [`QuantPluginSpec`], and [`ArchPluginSpec`].
pub fn c_abi_header() -> &'static str {
    r#"#ifndef PMETAL_PLUGIN_ABI_H
#define PMETAL_PLUGIN_ABI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define PMETAL_PLUGIN_ABI_V1 0x504D0001u

typedef enum {
    PMETAL_PLUGIN_ARCHITECTURE = 1,
    PMETAL_PLUGIN_QUANTIZATION = 2,
    PMETAL_PLUGIN_SAMPLER = 3,
} pmetal_plugin_kind_t;

typedef struct {
    uint32_t abi_version;
    uint32_t kind;
    const uint8_t *name_ptr;
    size_t name_len;
    const uint8_t *version_ptr;
    size_t version_len;
} pmetal_plugin_header_t;

typedef struct {
    const uint8_t *scheme_ptr;
    size_t scheme_len;
    uint8_t bits;
    uint16_t group_size;
    bool symmetric;
} pmetal_quant_plugin_spec_t;

typedef struct {
    const uint8_t *model_type_ptr;
    size_t model_type_len;
    float default_rope_theta;
    float rms_norm_eps;
} pmetal_arch_plugin_spec_t;

/* Entrypoint exported by dynamic plugin libraries */
const pmetal_plugin_header_t *pmetal_plugin_header(void);

#endif
"#
}

/// Scaffold a starter Rust `cdylib` plugin crate implementing `PMETAL_PLUGIN_ABI_V1` in `dest_dir`.
pub fn scaffold_rust_plugin(name: &str, dest_dir: &Path) -> std::io::Result<()> {
    let clean_name = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect::<String>();
    let crate_ident = clean_name.replace('-', "_");
    std::fs::create_dir_all(dest_dir.join("src"))?;
    std::fs::create_dir_all(dest_dir.join("include"))?;

    let cargo_toml = format!(
        r#"[package]
name = "{clean_name}"
version = "0.1.0"
edition = "2024"

[lib]
crate-type = ["cdylib"]
"#
    );
    let lib_rs = format!(
        r#"//! Starter PMetal C-ABI v1 plugin (`{clean_name}`).

use core::ffi::c_uint;

pub const PMETAL_PLUGIN_ABI_V1: u32 = 0x504D_0001;

#[repr(C)]
pub struct PluginHeader {{
    pub abi_version: u32,
    pub kind: c_uint,
    pub name_ptr: *const u8,
    pub name_len: usize,
    pub version_ptr: *const u8,
    pub version_len: usize,
}}

static NAME: &[u8] = b"{clean_name}";
static VERSION: &[u8] = b"0.1.0";

struct SyncHeader(PluginHeader);
// SAFETY: NAME and VERSION are `'static` immutable byte slices and all fields
// are plain integers or pointers into static immutable storage.
unsafe impl Sync for SyncHeader {{}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_plugin_header() -> *const PluginHeader {{
    static HEADER: SyncHeader = SyncHeader(PluginHeader {{
        abi_version: PMETAL_PLUGIN_ABI_V1,
        kind: 2,
        name_ptr: NAME.as_ptr(),
        name_len: NAME.len(),
        version_ptr: VERSION.as_ptr(),
        version_len: VERSION.len(),
    }});
    &HEADER.0
}}
"#
    );
    let manifest = PluginManifest {
        name: clean_name.clone(),
        version: "0.1.0".to_string(),
        abi_version: PMETAL_PLUGIN_ABI_V1,
        kind: PluginKind::Quantization,
        entrypoint: format!("target/release/lib{crate_ident}.dylib"),
        provides: vec![format!("{clean_name}_v1")],
        description: Some(format!("Custom PMetal plugin '{clean_name}'")),
    };

    std::fs::write(dest_dir.join("Cargo.toml"), cargo_toml)?;
    std::fs::write(dest_dir.join("src/lib.rs"), lib_rs)?;
    std::fs::write(dest_dir.join("include/pmetal_plugin.h"), c_abi_header())?;
    std::fs::write(
        dest_dir.join("plugin.json"),
        serde_json::to_string_pretty(&manifest).map_err(std::io::Error::other)?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaffolds_and_discovers_plugin_manifest() {
        let tmp = tempfile::tempdir().unwrap();
        let plugin_dir = tmp.path().join("my-quant");
        scaffold_rust_plugin("my-quant", &plugin_dir).unwrap();
        assert!(plugin_dir.join("include/pmetal_plugin.h").is_file());
        let lib_src = std::fs::read_to_string(plugin_dir.join("src/lib.rs")).unwrap();
        assert!(lib_src.contains("-> *const PluginHeader"));
        assert!(c_abi_header().contains("uint32_t kind;"));

        let hdr = PluginApiHeader {
            abi_version: PMETAL_PLUGIN_ABI_V1,
            kind: PluginKind::Quantization as u32,
            name_ptr: std::ptr::null(),
            name_len: 0,
            version_ptr: std::ptr::null(),
            version_len: 0,
        };
        assert_eq!(hdr.plugin_kind(), Some(PluginKind::Quantization));

        let reg = PluginRegistry::discover(tmp.path());
        let list = reg.list();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].1.name, "my-quant");
        assert_eq!(list[0].1.abi_version, PMETAL_PLUGIN_ABI_V1);
    }
}
