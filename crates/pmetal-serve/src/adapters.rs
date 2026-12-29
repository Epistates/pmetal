//! Multi-LoRA adapter registry and live weight-delta runtime.
//!
//! Allows a single serving instance to advertise, validate, load, and execute
//! requests across a base language model and zero or more named LoRA adapters.
//! Registered adapters appear alongside the base model in `GET /v1/models`,
//! `GET /api/tags`, and `GET /v1/adapters`, and can be dynamically added or
//! removed via `POST /v1/adapters` and `DELETE /v1/adapters/{name}`.
//!
//! On the data plane, the internal `AdapterRuntime` runs on the single-owner model thread:
//! - Eagerly parses `adapter_config.json` and loads `.safetensors` weights at
//!   registration time, rejecting missing/corrupt/shape-mismatched adapters.
//! - Precomputes `delta = scale * (B @ A)` cast to each base parameter's dtype.
//! - Snapshots bit-exact base weights before first mutation so switching back
//!   to the base model or another adapter incurs zero floating-point drift.
//! - Invalidates the KV prefix cache whenever the active adapter changes so
//!   adapter KV states never bleed across requests.

use crate::error::{ServeError, ServeResult};
use chrono::Utc;
use pmetal_cache::prefix_cache::PrefixCache;
use pmetal_models::dispatcher::DynamicModel;
use pmetal_runtime::compat::multi_lora::{
    ActiveLoraBatch, MultiLoraProjection, MultiLoraSlot, with_lora_batch,
};
use pmetal_runtime::compat::{
    Array, Dtype, Exception, ModuleParametersExt as _, VisitLinears as _,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// Metadata describing a registered LoRA adapter.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AdapterInfo {
    /// Public model/adapter identifier accepted in the `model` request field.
    pub name: String,
    /// Filesystem path to the adapter directory or weights file.
    pub path: PathBuf,
    /// Base model identifier this adapter targets.
    pub base_model: String,
    /// Optional LoRA rank discovered from `adapter_config.json` or tensor shape.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank: Option<usize>,
    /// Number of base model weight tensors bound to this adapter's LoRA deltas.
    pub matched_tensors: usize,
    /// Unix timestamp (seconds) when the adapter was registered.
    pub created: i64,
    /// Number of requests routed to this adapter.
    pub requests_served: u64,
}

/// Metadata returned after loading and validating an adapter's weights against
/// the live base model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadedAdapterMeta {
    /// LoRA rank from `adapter_config.json` or inferred from `lora_a`/`lora_b`.
    pub rank: Option<usize>,
    /// Number of base weight tensors matched by `(lora_a, lora_b)` pairs.
    pub matched_tensors: usize,
}

/// Request payload for `POST /v1/adapters`.
#[derive(Debug, Clone, Deserialize)]
pub struct RegisterAdapterRequest {
    /// Name clients will pass in the `model` field (e.g. `"sql-lora"`).
    pub name: String,
    /// Local path to the adapter directory containing `adapter_model.safetensors`
    /// (or `lora_weights.safetensors`) or a direct `.safetensors` file.
    pub path: PathBuf,
}

/// Result of resolving a request's `model` field against the base model and
/// registered adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelResolution {
    /// Request targets the base language model directly.
    Base,
    /// Request targets a registered LoRA adapter by name.
    Adapter(AdapterInfo),
}

/// Resolved request target used by HTTP handlers to drive both execution and
/// response `"model"` echo fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    /// Model or adapter name echoed back in API responses.
    pub model_id: String,
    /// `None` for the base model, or `Some(adapter_name)` for a LoRA adapter.
    pub adapter: Option<String>,
}

struct StoredAdapter {
    name: String,
    path: PathBuf,
    base_model: String,
    rank: Option<usize>,
    matched_tensors: usize,
    created: i64,
    requests_served: AtomicU64,
}

impl StoredAdapter {
    fn snapshot(&self) -> AdapterInfo {
        AdapterInfo {
            name: self.name.clone(),
            path: self.path.clone(),
            base_model: self.base_model.clone(),
            rank: self.rank,
            matched_tensors: self.matched_tensors,
            created: self.created,
            requests_served: self.requests_served.load(Ordering::Relaxed),
        }
    }
}

/// Maximum number of LoRA adapters that may be loaded simultaneously in VRAM.
pub const MAX_LOADED_ADAPTERS: usize = 32;

/// Environment variable holding a `:`-separated list of allowed adapter root
/// directories. When set and non-empty, only adapters whose canonical paths lie
/// under one of these directories may be registered.
pub const ADAPTER_ROOTS_ENV: &str = "PMETAL_ADAPTER_ROOTS";

/// Uniform error message returned for any invalid, missing, inaccessible, or
/// out-of-root adapter path so callers cannot probe arbitrary host filesystem
/// existence via `POST /v1/adapters`.
const UNIFORM_ADAPTER_PATH_ERR: &str =
    "adapter path is invalid, inaccessible, or outside allowed adapter roots";

/// Normalize and canonicalize a list of candidate root directories, silently
/// skipping filesystem roots (`/`) so containment cannot be disabled.
fn normalize_roots(raw_roots: impl IntoIterator<Item = PathBuf>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for raw in raw_roots {
        if raw.as_os_str().is_empty() {
            continue;
        }
        let resolved = std::fs::canonicalize(&raw).unwrap_or_else(|_| lexical_normalize(&raw));
        // Never allow `/` itself as a containment root.
        if resolved.parent().is_none() {
            tracing::warn!(
                root = %resolved.display(),
                "ignoring filesystem root in adapter root allowlist"
            );
            continue;
        }
        if !out.contains(&resolved) {
            out.push(resolved);
        }
    }
    out
}

/// Lexical path normalization for roots that do not yet exist on disk.
fn lexical_normalize(path: &Path) -> PathBuf {
    use std::path::Component;
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("/"))
            .join(path)
    };
    let mut out = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Resolve the default allowed adapter roots.
///
/// If [`ADAPTER_ROOTS_ENV`] (`PMETAL_ADAPTER_ROOTS`) is set and non-empty, only
/// those directories are allowed. Otherwise defaults safely to the HuggingFace
/// model cache, PMetal cache, `~/.pmetal`, and the working directory unless
/// it is the home or filesystem root.
pub fn default_adapter_roots() -> Vec<PathBuf> {
    if let Some(value) = std::env::var_os(ADAPTER_ROOTS_ENV).filter(|v| !v.is_empty()) {
        // A malformed explicit allowlist must never enable the default roots.
        return normalize_roots(std::env::split_paths(&value));
    }
    let mut roots = Vec::new();
    roots.push(pmetal_hub::cache_dir());
    roots.push(pmetal_hub::pmetal_cache_dir());
    let home_dir = std::env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(PathBuf::from);
    if let Some(ref home) = home_dir {
        roots.push(home.join(".pmetal"));
    }
    if let Ok(cwd) = std::env::current_dir()
        && cwd.parent().is_some()
    {
        // Avoid exposing all of `$HOME` when `pmetal serve` is launched from `$HOME`.
        let cwd_canon = std::fs::canonicalize(&cwd).unwrap_or_else(|_| lexical_normalize(&cwd));
        let is_home = home_dir.as_ref().is_some_and(|home| {
            let home_canon =
                std::fs::canonicalize(home).unwrap_or_else(|_| lexical_normalize(home));
            cwd_canon == home_canon
        });
        if !is_home {
            roots.push(cwd);
        }
    }
    normalize_roots(roots)
}

/// Thread-safe registry of LoRA adapters available on a serving instance.
pub struct AdapterRegistry {
    adapters: RwLock<BTreeMap<String, StoredAdapter>>,
    max_loaded: usize,
    allowed_roots: Vec<PathBuf>,
}

impl Default for AdapterRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl AdapterRegistry {
    /// Create an empty adapter registry with the default capacity ([`MAX_LOADED_ADAPTERS`]).
    pub fn new() -> Self {
        Self::with_max_loaded(MAX_LOADED_ADAPTERS)
    }

    /// Create an empty adapter registry capped at `max_loaded` simultaneous
    /// adapters and confined to [`default_adapter_roots`].
    pub fn with_max_loaded(max_loaded: usize) -> Self {
        Self {
            adapters: RwLock::new(BTreeMap::new()),
            max_loaded: max_loaded.max(1),
            allowed_roots: default_adapter_roots(),
        }
    }

    /// Create an empty adapter registry capped at `max_loaded` simultaneous
    /// adapters and strictly confined to `allowed_roots`.
    pub fn with_allowed_roots(max_loaded: usize, allowed_roots: Vec<PathBuf>) -> Self {
        Self {
            adapters: RwLock::new(BTreeMap::new()),
            max_loaded: max_loaded.max(1),
            allowed_roots: normalize_roots(allowed_roots),
        }
    }

    /// Canonicalized root directories this registry allows adapters to load from.
    pub fn allowed_roots(&self) -> &[PathBuf] {
        &self.allowed_roots
    }

    /// Configured maximum number of simultaneously loaded adapters.
    pub fn max_loaded(&self) -> usize {
        self.max_loaded
    }

    /// Validate that `path` contains no traversal (`..`) or NUL bytes,
    /// canonicalizes cleanly, and stays strictly within [`Self::allowed_roots`]
    /// (including any adapter weight/config files reached via symlinks inside
    /// an adapter directory).
    ///
    /// Returns a uniform, non-leaking error message on any failure so clients
    /// cannot probe host filesystem existence.
    pub fn resolve_adapter_path(&self, path: &Path) -> ServeResult<PathBuf> {
        use std::path::Component;

        let reject = |reason: &str| {
            tracing::warn!(
                path = %path.display(),
                reason,
                "rejected adapter path outside allowed roots or invalid"
            );
            ServeError::invalid("path", UNIFORM_ADAPTER_PATH_ERR)
        };

        let raw_bytes = path.as_os_str().as_encoded_bytes();
        if raw_bytes.is_empty() || raw_bytes.contains(&0) {
            return Err(reject("empty path or contains NUL byte"));
        }
        if path.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(reject("contains '..' traversal component"));
        }
        let canonical = match std::fs::canonicalize(path) {
            Ok(p) => p,
            Err(_) => return Err(reject("path does not exist or cannot be canonicalized")),
        };
        if !self.is_within_allowed_roots(&canonical) {
            return Err(reject("canonical path escapes allowed adapter roots"));
        }
        let check_file = |file: &Path| -> ServeResult<bool> {
            match file.symlink_metadata() {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
                Err(_) => return Err(reject("cannot inspect adapter entry")),
                Ok(_) => {}
            }
            let real = file
                .canonicalize()
                .map_err(|_| reject("unreadable adapter entry"))?;
            if !self.is_within_allowed_roots(&real) || !real.is_file() {
                return Err(reject(
                    "invalid adapter file or target outside allowed roots",
                ));
            }
            Ok(true)
        };
        let dir = if canonical.is_dir() {
            for name in ["adapter_model.safetensors", "lora_weights.safetensors"] {
                check_file(&canonical.join(name))?;
            }
            canonical.as_path()
        } else if canonical.is_file() {
            canonical
                .parent()
                .ok_or_else(|| reject("no adapter directory"))?
        } else {
            return Err(reject("expected a directory or regular file"));
        };
        // The loader also reads sibling metadata for direct weight-file requests.
        check_file(&dir.join("adapter_config.json"))?;
        let manifest = dir.join("modules.json");
        if (canonical.is_dir()
            || matches!(
                canonical.file_name().and_then(|s| s.to_str()),
                Some("adapter_model.safetensors" | "lora_weights.safetensors")
            ))
            && check_file(&manifest)?
        {
            check_file(&dir.join("sentence_bert_config.json"))?;
            let modules: Vec<serde_json::Value> = std::fs::File::open(manifest)
                .ok()
                .and_then(|f| serde_json::from_reader(std::io::BufReader::new(f)).ok())
                .ok_or_else(|| reject("invalid embedding module manifest"))?;
            for module in modules {
                let subdir = module["path"]
                    .as_str()
                    .ok_or_else(|| reject("missing module path"))?;
                if Path::new(subdir)
                    .components()
                    .any(|c| !matches!(c, Component::Normal(_)))
                {
                    return Err(reject("invalid embedding module path"));
                }
                let module_dir = dir.join(subdir);
                match module["type"].as_str().and_then(|s| s.rsplit('.').next()) {
                    Some("Transformer") => {
                        check_file(&module_dir.join("sentence_bert_config.json"))?;
                    }
                    Some("Pooling") => {
                        check_file(&module_dir.join("config.json"))?;
                    }
                    Some("Dense") => {
                        check_file(&module_dir.join("config.json"))?;
                        check_file(&module_dir.join("model.safetensors"))?;
                    }
                    _ => {}
                }
            }
        }
        Ok(canonical)
    }

    fn is_within_allowed_roots(&self, canonical_path: &Path) -> bool {
        self.allowed_roots
            .iter()
            .any(|root| canonical_path.starts_with(root))
    }

    /// Validate an adapter name: non-empty, ASCII alphanumeric plus `._:-/`,
    /// no `..` traversal segments, and at most 128 characters.
    pub fn validate_name(name: &str) -> ServeResult<()> {
        if name.is_empty() || name.len() > 128 {
            return Err(ServeError::invalid(
                "name",
                "adapter name must be between 1 and 128 characters",
            ));
        }
        if name.contains("..") || name.starts_with('/') || name.ends_with('/') {
            return Err(ServeError::invalid(
                "name",
                "adapter name must not contain '..' or leading/trailing '/'",
            ));
        }
        if !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':' | b'/'))
        {
            return Err(ServeError::invalid(
                "name",
                "adapter name may contain only ASCII letters, digits, '-', '_', '.', ':', and '/'",
            ));
        }
        Ok(())
    }

    /// Pre-validate registration inputs before loading weights on the model
    /// thread (checks name syntax, base-model collision, duplicate name, and
    /// canonical root containment).
    pub fn precheck_register(
        &self,
        name: &str,
        path: &Path,
        base_model: &str,
    ) -> ServeResult<PathBuf> {
        Self::validate_name(name)?;
        if name == base_model {
            return Err(ServeError::invalid(
                "name",
                format!("adapter name '{name}' conflicts with the base model id"),
            ));
        }
        let canonical = self.resolve_adapter_path(path)?;
        let guard = self.adapters.read().map_err(|_| ServeError::Busy)?;
        if guard.contains_key(name) {
            return Err(ServeError::invalid(
                "name",
                format!("adapter '{name}' is already registered"),
            ));
        }
        if guard.len() >= self.max_loaded {
            return Err(ServeError::invalid(
                "name",
                format!(
                    "adapter limit reached ({}); delete an existing adapter before loading another",
                    self.max_loaded
                ),
            ));
        }
        Ok(canonical)
    }

    /// Register a validated LoRA adapter directory or weights file (metadata
    /// only — prefer [`Self::register_loaded`] after loading on the engine).
    pub fn register(
        &self,
        name: impl Into<String>,
        path: impl Into<PathBuf>,
        base_model: impl Into<String>,
    ) -> ServeResult<AdapterInfo> {
        let raw_path = path.into();
        let canonical = self.resolve_adapter_path(&raw_path)?;
        let rank = read_adapter_config(&canonical).rank;
        self.register_loaded(
            name,
            canonical,
            base_model,
            LoadedAdapterMeta {
                rank,
                matched_tensors: 0,
            },
        )
    }

    /// Register an adapter whose weights have already been validated and loaded
    /// onto the inference engine.
    pub fn register_loaded(
        &self,
        name: impl Into<String>,
        path: impl Into<PathBuf>,
        base_model: impl Into<String>,
        meta: LoadedAdapterMeta,
    ) -> ServeResult<AdapterInfo> {
        let name = name.into();
        let raw_path = path.into();
        let base_model = base_model.into();

        Self::validate_name(&name)?;
        if name == base_model {
            return Err(ServeError::invalid(
                "name",
                format!("adapter name '{name}' conflicts with the base model id"),
            ));
        }
        let path = self.resolve_adapter_path(&raw_path)?;

        let mut guard = self.adapters.write().map_err(|_| ServeError::Busy)?;
        if guard.contains_key(&name) {
            return Err(ServeError::invalid(
                "name",
                format!("adapter '{name}' is already registered"),
            ));
        }
        if guard.len() >= self.max_loaded {
            return Err(ServeError::invalid(
                "name",
                format!(
                    "adapter limit reached ({}); delete an existing adapter before loading another",
                    self.max_loaded
                ),
            ));
        }
        let entry = StoredAdapter {
            name: name.clone(),
            path,
            base_model,
            rank: meta.rank,
            matched_tensors: meta.matched_tensors,
            created: Utc::now().timestamp(),
            requests_served: AtomicU64::new(0),
        };
        let info = entry.snapshot();
        guard.insert(name, entry);
        Ok(info)
    }

    /// Remove a registered adapter by name. Returns its final snapshot, or
    /// `ModelNotFound` if no adapter with `name` exists.
    pub fn unregister(&self, name: &str) -> ServeResult<AdapterInfo> {
        let mut guard = self.adapters.write().map_err(|_| ServeError::Busy)?;
        guard
            .remove(name)
            .map(|entry| entry.snapshot())
            .ok_or_else(|| ServeError::ModelNotFound(name.to_owned()))
    }

    /// Snapshot every registered adapter in deterministic name order.
    pub fn list(&self) -> Vec<AdapterInfo> {
        self.adapters
            .read()
            .map(|guard| guard.values().map(StoredAdapter::snapshot).collect())
            .unwrap_or_default()
    }

    /// Look up one registered adapter by name.
    pub fn get(&self, name: &str) -> Option<AdapterInfo> {
        self.adapters
            .read()
            .ok()
            .and_then(|guard| guard.get(name).map(StoredAdapter::snapshot))
    }

    /// Number of currently registered adapters.
    pub fn len(&self) -> usize {
        self.adapters.read().map_or(0, |guard| guard.len())
    }

    /// Whether no adapters are registered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Resolve a requested `model` string against the base model and
    /// registered adapters. Increments the adapter's hit counter when matched.
    pub fn resolve(&self, requested: &str, base_model: &str) -> ServeResult<ModelResolution> {
        if requested == base_model {
            return Ok(ModelResolution::Base);
        }
        let guard = self.adapters.read().map_err(|_| ServeError::Busy)?;
        if let Some(entry) = guard.get(requested) {
            entry.requests_served.fetch_add(1, Ordering::Relaxed);
            return Ok(ModelResolution::Adapter(entry.snapshot()));
        }
        Err(ServeError::ModelNotFound(requested.to_owned()))
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Model-thread data-plane runtime
// ────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Default, Clone, Copy)]
struct AdapterFileConfig {
    rank: Option<usize>,
    lora_alpha: Option<f32>,
    use_rslora: bool,
}

impl AdapterFileConfig {
    fn scale(self, inferred_rank: usize) -> ServeResult<f32> {
        let r = self.rank.unwrap_or(inferred_rank).max(1) as f32;
        let alpha = self.lora_alpha.unwrap_or(r);
        let scale = if self.use_rslora {
            alpha / r.sqrt()
        } else {
            alpha / r
        };
        if !scale.is_finite() {
            return Err(ServeError::invalid(
                "path",
                format!("invalid LoRA scaling factor ({scale}) in adapter_config.json"),
            ));
        }
        Ok(scale)
    }
}

fn read_adapter_config(path: &Path) -> AdapterFileConfig {
    let config_path = if path.is_dir() {
        path.join("adapter_config.json")
    } else {
        match path.parent() {
            Some(parent) => parent.join("adapter_config.json"),
            None => return AdapterFileConfig::default(),
        }
    };
    let Ok(text) = std::fs::read_to_string(config_path) else {
        return AdapterFileConfig::default();
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return AdapterFileConfig::default();
    };
    let rank = value
        .get("r")
        .or_else(|| value.get("rank"))
        .and_then(serde_json::Value::as_u64)
        .map(|r| r as usize);
    let lora_alpha = value
        .get("lora_alpha")
        .or_else(|| value.get("alpha"))
        .and_then(serde_json::Value::as_f64)
        .map(|a| a as f32);
    let use_rslora = value
        .get("use_rslora")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    AdapterFileConfig {
        rank,
        lora_alpha,
        use_rslora,
    }
}

fn find_adapter_weights_file(path: &Path) -> ServeResult<PathBuf> {
    if path.is_file() {
        let is_st = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));
        if is_st {
            return Ok(path.to_path_buf());
        }
        return Err(ServeError::invalid(
            "path",
            "adapter file must be a .safetensors file",
        ));
    }
    for candidate in ["adapter_model.safetensors", "lora_weights.safetensors"] {
        let p = path.join(candidate);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(ServeError::invalid(
        "path",
        "no adapter_model.safetensors or lora_weights.safetensors found in adapter directory",
    ))
}

enum LoraSide {
    A,
    B,
    Magnitude,
}

/// Parse a PEFT or PMetal LoRA/DoRA tensor name into `(normalized_module_path, side)`.
fn parse_lora_tensor_name(raw: &str) -> Option<(String, LoraSide)> {
    let stripped = raw
        .strip_prefix("base_model.model.")
        .or_else(|| raw.strip_prefix("base_model."))
        .unwrap_or(raw);

    for (suffix, side) in [
        (".lora_A.default.weight", LoraSide::A),
        (".lora_B.default.weight", LoraSide::B),
        (".lora_A.weight", LoraSide::A),
        (".lora_B.weight", LoraSide::B),
        (".lora_a.weight", LoraSide::A),
        (".lora_b.weight", LoraSide::B),
        (".lora_A", LoraSide::A),
        (".lora_B", LoraSide::B),
        (".lora_a", LoraSide::A),
        (".lora_b", LoraSide::B),
        (".lora_magnitude_vector.default.weight", LoraSide::Magnitude),
        (".lora_magnitude_vector.weight", LoraSide::Magnitude),
        (".lora_magnitude_vector", LoraSide::Magnitude),
        (".dora_magnitude", LoraSide::Magnitude),
        (".magnitude", LoraSide::Magnitude),
    ] {
        if let Some(module) = stripped.strip_suffix(suffix) {
            return Some((module.to_owned(), side));
        }
    }
    None
}

/// Resolve a LoRA module stem (e.g. `model.layers.0.self_attn.q_proj` or
/// `layers.0.self_attn.q_proj`) to the exact `.weight` key in `params`,
/// including PEFT/Gemma/VLM naming variants.
fn resolve_target_param_key(module: &str, params: &BTreeMap<String, &mut Array>) -> Option<String> {
    let candidates = [
        format!("{module}.weight"),
        format!("model.{module}.weight"),
        format!("model.language_model.{module}.weight"),
    ];
    for cand in &candidates {
        if params.contains_key(cand) {
            return Some(cand.clone());
        }
    }
    if let Some(no_model) = module.strip_prefix("model.") {
        for cand in [
            format!("{no_model}.weight"),
            format!("model.language_model.{no_model}.weight"),
            format!("language_model.{no_model}.weight"),
        ] {
            if params.contains_key(&cand) {
                return Some(cand);
            }
        }
    }
    // Gemma1/Gemma2 models store decoder layers under `layers.gemma1.N` /
    // `layers.gemma2.N` internally (matching `pmetal_lora::peft::resolve_peft_param_key`),
    // whereas PEFT strips those infixes on export.
    if let Some(idx) = module.find(".layers.") {
        let (prefix, rest) = module.split_at(idx);
        let rest_after_layers = &rest[".layers.".len()..];
        if let Some((layer_num, tail)) = rest_after_layers.split_once('.') {
            for infix in ["gemma1", "gemma2"] {
                let candidate = format!("{prefix}.layers.{infix}.{layer_num}.{tail}.weight");
                if params.contains_key(&candidate) {
                    return Some(candidate);
                }
                let with_model = format!("model.{prefix}.layers.{infix}.{layer_num}.{tail}.weight");
                if params.contains_key(&with_model) {
                    return Some(with_model);
                }
                // Legacy fallback for checkpoints/tests placing infix after layer index.
                let legacy = format!("{prefix}.layers.{layer_num}.{infix}.{tail}.weight");
                if params.contains_key(&legacy) {
                    return Some(legacy);
                }
                let legacy_model =
                    format!("model.{prefix}.layers.{layer_num}.{infix}.{tail}.weight");
                if params.contains_key(&legacy_model) {
                    return Some(legacy_model);
                }
            }
        }
    }
    None
}

/// Compact low-rank LoRA factor pair stored per target weight key.
///
/// Storing `(lora_a: [r, in], lora_b: [out, r])` instead of eager dense
/// `[out, in]` products cuts idle multi-LoRA memory by ~50–100× (e.g. ~115 MB
/// vs ~50 GB per adapter on a 27B model), materializing `scale * (B @ A)`
/// transiently only for the single adapter being activated.
struct LowRankDelta {
    lora_a: Array,
    lora_b: Array,
    magnitude: Option<Array>,
    /// Precomputed static DoRA row scale `m / (||W + s*B*A|| + eps)` `[out_features]`
    /// populated lazily on first attachment to `Linear::multi_adapter`.
    cached_dora_scales: Option<Array>,
    scale: f32,
    target_dtype: i32,
}

fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Mix an adapter revision UUID into a prefix-cache salt so base (`None`) and
/// distinct adapters (`Some(rev)`) never cross-contaminate or invalidate one
/// another's cached prefixes.
pub(crate) fn effective_cache_salt(base_salt: u64, adapter_rev: Option<uuid::Uuid>) -> u64 {
    let Some(rev) = adapter_rev else {
        return base_salt;
    };
    let (hi, lo) = rev.as_u64_pair();
    let mut h = base_salt ^ 0x9e37_79b9_7f4a_7c15;
    h = splitmix64(h.wrapping_add(hi));
    h = splitmix64(h.wrapping_add(lo));
    if h == 0 { 1 } else { h }
}

/// Derive a paged-prefix namespace isolating base and adapter revisions.
pub(crate) fn paged_namespace_for(base_ns: &str, adapter_rev: Option<uuid::Uuid>) -> String {
    match adapter_rev {
        None => base_ns.to_owned(),
        Some(rev) => format!("{base_ns}|rev={rev}"),
    }
}

/// Maximum number of projections evaluated simultaneously while fusing an
/// adapter into the base model, bounding transient FP32 intermediate memory.
const ACTIVATE_CHUNK_SIZE: usize = 8;

/// Epsilon matching `pmetal_lora::peft::DORA_EPS` for DoRA row-norm stability.
const DORA_EPS: f32 = 1e-6;

impl LowRankDelta {
    fn apply_to_base_f32(&self, base_weight: &Array) -> Array {
        let f32_dtype = pmetal_runtime::compat::Dtype::Float32.as_i32();
        let b_f32 = self.lora_b.as_dtype(f32_dtype);
        let a_f32 = self.lora_a.as_dtype(f32_dtype);
        let base_f32 = base_weight.as_dtype(f32_dtype);
        // Native 2D `[out, r] @ [r, in]` and 3D `[E, out, r] @ [E, r, in]` batched matmul.
        let v = base_f32.add(&b_f32.matmul(&a_f32).multiply(&Array::from_f32(self.scale)));
        if let Some(ref mag) = self.magnitude {
            let mag_f32 = mag.as_dtype(f32_dtype);
            let norm = v
                .square()
                .sum_axis(-1, true)
                .sqrt()
                .add(&Array::from_f32(DORA_EPS));
            let mut bcast_shape = v.shape().to_vec();
            if let Some(last) = bcast_shape.last_mut() {
                *last = 1;
            }
            let mag_bcast = mag_f32.reshape(&bcast_shape);
            mag_bcast.multiply(&v.divide(&norm))
        } else {
            v
        }
    }
}

fn rollback_activated(
    params: &mut BTreeMap<String, &mut Array>,
    base_snapshots: &mut HashMap<String, Array>,
    activated_keys: &[String],
    newly_snapshotted: &[String],
) {
    for key in activated_keys {
        if let (Some(slot), Some(base)) = (params.get_mut(key), base_snapshots.get(key)) {
            **slot = base.clone();
        }
    }
    for key in newly_snapshotted {
        base_snapshots.remove(key);
    }
}

/// Single-owner data-plane runtime for hot-swappable LoRA adapters on the
/// model thread.
///
/// When every loaded adapter consists exclusively of 2D projections matching
/// visited [`Linear`](pmetal_runtime::compat::Linear) modules, the runtime
/// attaches [`MultiLoraProjection`] directly onto `Linear::multi_adapter`
/// (zero base-weight mutation — works on both dense and quantized bases and
/// supports mixed `[base, adapter_a, adapter_b]` continuous batches).
///
/// When a loaded adapter includes 3D MoE `SwitchMlp` expert LoRA tensors (or
/// targets parameters not exposed via `VisitLinears`), it falls back safely to
/// chunked weight-delta fusion with bit-exact base snapshots and single-adapter
/// batch isolation.
pub(crate) struct AdapterRuntime {
    /// Currently selected adapter name (`None` = unmodified base model weights).
    active: Option<String>,
    /// Bit-exact snapshots of original base weights for any parameter key ever
    /// modified by the legacy weight-fusion fallback.
    base_snapshots: HashMap<String, Array>,
    /// Loaded adapters: adapter name -> `(base_param_key -> compact low-rank factors)`.
    loaded: HashMap<String, HashMap<String, LowRankDelta>>,
    /// Names can be reused after unload. Never reuse the prior revision's cache.
    revisions: HashMap<String, uuid::Uuid>,
    /// Monotonic non-zero adapter ID allocator (`0` is reserved for base model).
    next_id: u32,
    /// Adapter name -> stable non-zero `u32` ID.
    ids: HashMap<String, u32>,
    /// Adapter names whose tensors are all 2D and matched visited `Linear`s.
    linear_eligible: HashSet<String>,
    /// Linear module paths currently holding an attached `MultiLoraProjection`.
    attached_paths: HashSet<String>,
    /// Whether zero-mutation batched Multi-LoRA (`Linear::multi_adapter`) is active.
    multi_lora_active: bool,
    /// Configured capacity cap for simultaneously loaded adapters.
    max_loaded: usize,
}

impl Default for AdapterRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl AdapterRuntime {
    pub(crate) fn new() -> Self {
        Self {
            active: None,
            base_snapshots: HashMap::new(),
            loaded: HashMap::new(),
            revisions: HashMap::new(),
            next_id: 1,
            ids: HashMap::new(),
            linear_eligible: HashSet::new(),
            attached_paths: HashSet::new(),
            multi_lora_active: false,
            max_loaded: MAX_LOADED_ADAPTERS,
        }
    }

    pub(crate) fn set_max_loaded(&mut self, max_loaded: usize) {
        self.max_loaded = max_loaded.max(1);
    }

    pub(crate) fn active_name(&self) -> Option<&str> {
        self.active.as_deref()
    }

    pub(crate) fn is_multi_lora_active(&self) -> bool {
        self.multi_lora_active
    }

    pub(crate) fn id_of(&self, name: &str) -> Option<u32> {
        self.ids.get(name).copied()
    }

    /// Resolve an optional adapter name to `(adapter_id, adapter_rev)`, where
    /// base model is `(0, None)`.
    pub(crate) fn adapter_binding(
        &self,
        target: Option<&str>,
    ) -> ServeResult<(u32, Option<uuid::Uuid>)> {
        match target {
            None => Ok((0, None)),
            Some(name) => {
                let id = self
                    .ids
                    .get(name)
                    .copied()
                    .ok_or_else(|| ServeError::ModelNotFound(name.to_owned()))?;
                let rev = self.revisions.get(name).copied();
                Ok((id, rev))
            }
        }
    }

    /// Update the active adapter mirror in multi-LoRA mode (no weight mutation).
    pub(crate) fn set_active_mirror(&mut self, target: Option<&str>) -> ServeResult<()> {
        if let Some(name) = target
            && !self.loaded.contains_key(name)
        {
            return Err(ServeError::ModelNotFound(name.to_owned()));
        }
        self.active = target.map(str::to_owned);
        Ok(())
    }

    /// Run `f` with the appropriate thread-local [`ActiveLoraBatch`] installed
    /// when multi-LoRA mode is active.
    pub(crate) fn with_adapter_batch<T>(
        &self,
        target: Option<&str>,
        batch_size: usize,
        f: impl FnOnce() -> Result<T, Exception>,
    ) -> ServeResult<T> {
        if !self.multi_lora_active {
            return f().map_err(ServeError::Model);
        }
        let batch = match target {
            None => ActiveLoraBatch::all_base(batch_size),
            Some(name) => {
                let id = self
                    .ids
                    .get(name)
                    .copied()
                    .ok_or_else(|| ServeError::ModelNotFound(name.to_owned()))?;
                ActiveLoraBatch::homogeneous(batch_size, id)
            }
        };
        with_lora_batch(&batch, f).map_err(ServeError::Model)
    }

    /// Validate and precompute LoRA weight deltas for `name` against `model`.
    #[cfg(test)]
    pub(crate) fn load_adapter(
        &mut self,
        name: &str,
        path: &Path,
        model: &mut DynamicModel,
    ) -> ServeResult<LoadedAdapterMeta> {
        self.load_adapter_scoped(name, path, model, false)
    }

    pub(crate) fn load_adapter_scoped(
        &mut self,
        name: &str,
        path: &Path,
        model: &mut DynamicModel,
        has_active_continuous_slots: bool,
    ) -> ServeResult<LoadedAdapterMeta> {
        if model.layer_stream_stats().is_some() {
            return Err(ServeError::invalid(
                "path",
                "cannot attach adapters to streamed decoder layers",
            ));
        }
        if self.loaded.len() >= self.max_loaded && !self.loaded.contains_key(name) {
            return Err(ServeError::invalid(
                "name",
                format!(
                    "adapter limit reached ({}); delete an existing adapter before loading another",
                    self.max_loaded
                ),
            ));
        }
        let weights_file = find_adapter_weights_file(path)?;
        let cfg = read_adapter_config(path);
        let path_str = weights_file
            .to_str()
            .ok_or_else(|| ServeError::invalid("path", "adapter path is not valid UTF-8"))?;
        let tensors =
            pmetal_runtime::inline_array::load_safetensors_shard(path_str).ok_or_else(|| {
                ServeError::invalid(
                    "path",
                    format!(
                        "failed to load safetensors from '{}'",
                        weights_file.display()
                    ),
                )
            })?;

        type ModuleTensors = (Option<Array>, Option<Array>, Option<Array>);
        let mut pairs: BTreeMap<String, ModuleTensors> = BTreeMap::new();
        for (tensor_name, array) in tensors {
            let Some((module, side)) = parse_lora_tensor_name(&tensor_name) else {
                continue;
            };
            let module = match model {
                DynamicModel::Bert(encoder) => {
                    pmetal_models::loader::EncoderModuleNames::new(encoder).native(&module)
                }
                _ => module,
            };
            let entry = pairs.entry(module).or_default();
            match side {
                LoraSide::A => entry.0 = Some(array),
                LoraSide::B => entry.1 = Some(array),
                LoraSide::Magnitude => entry.2 = Some(array),
            }
        }
        if pairs.is_empty() {
            return Err(ServeError::invalid(
                "path",
                format!(
                    "adapter file '{}' contains no recognizable LoRA A/B weight tensors",
                    weights_file.display()
                ),
            ));
        }

        // Collect visited Linear shapes before flattening params so quantized
        // 2D Linear bases can be validated for zero-mutation Multi-LoRA.
        let mut linear_meta: HashMap<String, (i32, i32)> = HashMap::new();
        model.visit_linears_mut("", &mut |proj_path, linear| {
            linear_meta.insert(format!("{proj_path}.weight"), linear.shape());
        });

        let params = model.flatten_params_mut();
        let mut deltas: HashMap<String, LowRankDelta> = HashMap::new();
        let mut inferred_rank: Option<usize> = cfg.rank;
        let mut unmatched: Vec<String> = Vec::new();
        let mut all_match_linears = true;

        for (module, (a_opt, b_opt, mag_opt)) in pairs {
            let (Some(lora_a), Some(lora_b)) = (a_opt, b_opt) else {
                return Err(ServeError::invalid(
                    "path",
                    format!("incomplete LoRA pair for module '{module}' (missing A or B tensor)"),
                ));
            };
            let Some(param_key) = resolve_target_param_key(&module, &params) else {
                unmatched.push(module);
                continue;
            };
            let base_weight = &params[&param_key];
            let is_quantized = param_key
                .strip_suffix(".weight")
                .is_some_and(|stem| params.contains_key(&format!("{stem}.scales")));
            if is_quantized {
                let linear_shape = linear_meta.get(&param_key).copied();
                if lora_a.ndim() != 2 || lora_b.ndim() != 2 || linear_shape.is_none() {
                    return Err(ServeError::invalid(
                        "path",
                        format!(
                            "cannot attach LoRA adapter onto quantized base weight '{param_key}' \
                             (only 2D Linear targets support zero-mutation multi-LoRA on quantized bases)"
                        ),
                    ));
                }
            }
            let (r, expected_shape): (usize, Vec<i32>) = match (lora_a.ndim(), lora_b.ndim()) {
                (2, 2) => {
                    let r = lora_a.dim(0) as usize;
                    if lora_b.dim(1) as usize != r {
                        return Err(ServeError::invalid(
                            "path",
                            format!(
                                "LoRA rank mismatch for '{module}': A={:?}, B={:?}",
                                lora_a.shape(),
                                lora_b.shape()
                            ),
                        ));
                    }
                    (r, vec![lora_b.dim(0), lora_a.dim(1)])
                }
                (3, 3) => {
                    let e = lora_a.dim(0);
                    if lora_b.dim(0) != e {
                        return Err(ServeError::invalid(
                            "path",
                            format!(
                                "3D MoE LoRA expert count mismatch for '{module}': A={:?}, B={:?}",
                                lora_a.shape(),
                                lora_b.shape()
                            ),
                        ));
                    }
                    let r = lora_a.dim(1) as usize;
                    if lora_b.dim(2) as usize != r {
                        return Err(ServeError::invalid(
                            "path",
                            format!(
                                "3D MoE LoRA rank mismatch for '{module}': A={:?}, B={:?}",
                                lora_a.shape(),
                                lora_b.shape()
                            ),
                        ));
                    }
                    (r, vec![e, lora_b.dim(1), lora_a.dim(2)])
                }
                _ => {
                    return Err(ServeError::invalid(
                        "path",
                        format!(
                            "LoRA tensors for '{module}' must be matching 2D or 3D tensors, got A={:?} B={:?}",
                            lora_a.shape(),
                            lora_b.shape()
                        ),
                    ));
                }
            };
            let target_shape: Vec<i32> = if is_quantized {
                let (out_f, in_f) = linear_meta[&param_key];
                vec![out_f, in_f]
            } else {
                base_weight.shape().to_vec()
            };
            if expected_shape != target_shape {
                return Err(ServeError::invalid(
                    "path",
                    format!(
                        "LoRA delta shape {:?} for '{param_key}' does not match base weight shape {:?}",
                        expected_shape, target_shape
                    ),
                ));
            }
            if lora_a.ndim() != 2 || !linear_meta.contains_key(&param_key) {
                all_match_linears = false;
            }
            if let Some(ref mag) = mag_opt {
                let expected_mag_elems: usize = expected_shape[..expected_shape.len() - 1]
                    .iter()
                    .map(|&d| d as usize)
                    .product();
                if mag.size() != expected_mag_elems {
                    return Err(ServeError::invalid(
                        "path",
                        format!(
                            "DoRA magnitude shape {:?} for '{param_key}' does not match expected {} elements",
                            mag.shape(),
                            expected_mag_elems
                        ),
                    ));
                }
                mag.try_eval().map_err(|e| {
                    ServeError::Internal(format!(
                        "failed to load DoRA magnitude '{param_key}': {e}"
                    ))
                })?;
            }
            if inferred_rank.is_none() {
                inferred_rank = Some(r);
            }
            let scale = cfg.scale(r)?;
            lora_a.try_eval().map_err(|e| {
                ServeError::Internal(format!("failed to load LoRA A '{param_key}': {e}"))
            })?;
            lora_b.try_eval().map_err(|e| {
                ServeError::Internal(format!("failed to load LoRA B '{param_key}': {e}"))
            })?;
            deltas.insert(
                param_key,
                LowRankDelta {
                    lora_a,
                    lora_b,
                    magnitude: mag_opt,
                    cached_dora_scales: None,
                    scale,
                    target_dtype: if is_quantized {
                        Dtype::Float32.as_i32()
                    } else {
                        base_weight.dtype_raw()
                    },
                },
            );
        }

        if deltas.is_empty() {
            return Err(ServeError::invalid(
                "path",
                format!(
                    "adapter '{}' matched 0 parameters on this base model (unmatched modules: {:?})",
                    name,
                    &unmatched[..unmatched.len().min(4)]
                ),
            ));
        }

        // Prevent mixing a quantized-base 2D adapter with a 3D MoE fallback
        // adapter, which would require mutating quantized weights.
        let has_quantized_existing = self.loaded.values().any(|map| {
            map.keys().any(|k| {
                k.strip_suffix(".weight")
                    .is_some_and(|stem| params.contains_key(&format!("{stem}.scales")))
            })
        });
        let has_quantized_new = deltas.keys().any(|k| {
            k.strip_suffix(".weight")
                .is_some_and(|stem| params.contains_key(&format!("{stem}.scales")))
        });
        drop(params);
        if has_active_continuous_slots && self.multi_lora_active && !all_match_linears {
            return Err(ServeError::Busy);
        }
        if (!all_match_linears && has_quantized_existing)
            || (has_quantized_new && !self.loaded.keys().all(|k| self.linear_eligible.contains(k)))
        {
            return Err(ServeError::invalid(
                "path",
                "cannot mix 3D MoE/non-linear LoRA adapters with quantized-base multi-LoRA adapters",
            ));
        }

        let meta = LoadedAdapterMeta {
            rank: inferred_rank,
            matched_tensors: deltas.len(),
        };
        let adapter_id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| ServeError::Internal("adapter ID space exhausted".to_owned()))?;
        self.ids.insert(name.to_owned(), adapter_id);
        self.revisions.insert(name.to_owned(), uuid::Uuid::new_v4());
        if all_match_linears {
            self.linear_eligible.insert(name.to_owned());
        } else {
            self.linear_eligible.remove(name);
        }
        self.loaded.insert(name.to_owned(), deltas);
        if let Err(err) = self.sync_multi_lora(model, None) {
            self.loaded.remove(name);
            self.revisions.remove(name);
            self.ids.remove(name);
            self.linear_eligible.remove(name);
            return Err(err);
        }
        Ok(meta)
    }

    fn detach_multi_lora(&mut self, model: &mut DynamicModel) {
        if self.attached_paths.is_empty() && !self.multi_lora_active {
            return;
        }
        model.visit_linears_mut("", &mut |_path, linear| {
            linear.multi_adapter = None;
        });
        self.attached_paths.clear();
        self.multi_lora_active = false;
    }

    /// Rebuild `Linear::multi_adapter` across all visited linears if every
    /// loaded adapter is 2D and targets visited `Linear`s; otherwise detach and
    /// fall back safely to legacy weight fusion.
    fn sync_multi_lora(
        &mut self,
        model: &mut DynamicModel,
        prefix_cache: Option<&Mutex<PrefixCache>>,
    ) -> ServeResult<()> {
        let should_attach = !self.loaded.is_empty()
            && self.loaded.keys().all(|k| self.linear_eligible.contains(k))
            && model.layer_stream_stats().is_none();

        if !should_attach {
            self.detach_multi_lora(model);
            return Ok(());
        }

        // If a legacy adapter was fused into base weights, restore bit-exact
        // base weights before attaching zero-mutation Multi-LoRA.
        if !self.multi_lora_active && self.active.is_some() {
            let prev_name = self.active.clone();
            if let Some(pc) = prefix_cache {
                self.restore_base_weights(model, pc)?;
            } else if let Some(prev) = prev_name {
                if let Some(prev_deltas) = self.loaded.get(&prev) {
                    let mut params = model.flatten_params_mut();
                    for key in prev_deltas.keys() {
                        if let (Some(slot), Some(base)) =
                            (params.get_mut(key), self.base_snapshots.get(key))
                        {
                            **slot = base.clone();
                        }
                    }
                }
                self.active = None;
            }
        }

        let mut cached_updates: Vec<(String, String, Array)> = Vec::new();
        let mut build_err: Option<ServeError> = None;
        let mut new_attached: HashSet<String> = HashSet::new();

        let loaded = &self.loaded;
        let ids = &self.ids;
        let attached_paths = &self.attached_paths;

        model.visit_linears_mut("", &mut |path, linear| {
            if build_err.is_some() {
                return;
            }
            let weight_key = format!("{path}.weight");
            let mut entries: Vec<(u32, &str, &LowRankDelta)> = Vec::new();
            for (name, deltas) in loaded {
                if let Some(delta) = deltas.get(&weight_key)
                    && let Some(&id) = ids.get(name)
                {
                    entries.push((id, name.as_str(), delta));
                }
            }
            if entries.is_empty() {
                if attached_paths.contains(path) {
                    linear.multi_adapter = None;
                }
                return;
            }
            entries.sort_unstable_by_key(|(id, _, _)| *id);
            let (out_f, in_f) = linear.shape();
            let mut slots = Vec::with_capacity(entries.len());
            for (adapter_id, name, delta) in entries {
                let dora_scales = match (&delta.magnitude, &delta.cached_dora_scales) {
                    (Some(_), Some(cached)) => Some(cached.clone()),
                    (Some(mag), None) => {
                        let f32_ = Dtype::Float32.as_i32();
                        let base_w = linear.dense_weight();
                        let combined = base_w.as_dtype(f32_).add(
                            &delta
                                .lora_b
                                .as_dtype(f32_)
                                .matmul(&delta.lora_a.as_dtype(f32_))
                                .multiply(&Array::from_f32(delta.scale)),
                        );
                        let norms = combined
                            .square()
                            .sum_axis(1, true)
                            .sqrt()
                            .add_scalar(DORA_EPS);
                        let ds = mag
                            .as_dtype(f32_)
                            .reshape(&[out_f, 1])
                            .divide(&norms)
                            .squeeze_axes(&[-1]);
                        if let Err(e) = ds.try_eval() {
                            build_err = Some(ServeError::Internal(format!(
                                "failed to precompute DoRA scale for '{name}' on '{path}': {e}"
                            )));
                            return;
                        }
                        cached_updates.push((name.to_owned(), weight_key.clone(), ds.clone()));
                        Some(ds)
                    }
                    (None, _) => None,
                };
                slots.push(MultiLoraSlot {
                    adapter_id,
                    a: delta.lora_a.clone(),
                    b: delta.lora_b.clone(),
                    scale: delta.scale,
                    rank: delta.lora_a.dim(0),
                    dora_scales,
                });
            }
            match MultiLoraProjection::new(in_f, out_f, slots) {
                Ok(proj) => {
                    linear.multi_adapter = Some(Arc::new(proj));
                    new_attached.insert(path.to_owned());
                }
                Err(e) => {
                    build_err = Some(ServeError::Internal(format!(
                        "failed to pack MultiLoraProjection for '{path}': {e}"
                    )));
                }
            }
        });

        if let Some(err) = build_err {
            return Err(err);
        }
        for (name, key, ds) in cached_updates {
            if let Some(delta) = self.loaded.get_mut(&name).and_then(|m| m.get_mut(&key)) {
                delta.cached_dora_scales = Some(ds);
            }
        }
        self.attached_paths = new_attached;
        self.multi_lora_active = true;
        Ok(())
    }

    /// Unload an adapter.
    ///
    /// - In multi-LoRA mode (zero base-weight mutation), unloading is permitted
    ///   even while other adapters or base slots are active; `ServeError::Busy`
    ///   is returned ONLY if `target_has_active_slots` is true. Remaining
    ///   adapters keep their stable `adapter_id`s and prefix caches untouched.
    /// - In legacy weight-fusion mode (3D MoE adapters), if the unloaded
    ///   adapter is currently active, bit-exact base weights are restored
    ///   (refusing with `Busy` if any continuous-batching slot is active).
    #[cfg(test)]
    pub(crate) fn unload_adapter(
        &mut self,
        name: &str,
        model: &mut DynamicModel,
        prefix_cache: &Mutex<PrefixCache>,
        has_active_continuous_slots: bool,
    ) -> ServeResult<()> {
        self.unload_adapter_scoped(
            name,
            model,
            prefix_cache,
            has_active_continuous_slots,
            has_active_continuous_slots,
        )
    }

    pub(crate) fn unload_adapter_scoped(
        &mut self,
        name: &str,
        model: &mut DynamicModel,
        prefix_cache: &Mutex<PrefixCache>,
        target_has_active_slots: bool,
        any_active_continuous_slots: bool,
    ) -> ServeResult<()> {
        if self.multi_lora_active {
            if target_has_active_slots {
                return Err(ServeError::Busy);
            }
            if self.active.as_deref() == Some(name) {
                self.active = None;
            }
            self.loaded.remove(name);
            self.revisions.remove(name);
            self.ids.remove(name);
            self.linear_eligible.remove(name);
            self.sync_multi_lora(model, Some(prefix_cache))?;
            self.base_snapshots
                .retain(|key, _| self.loaded.values().any(|deltas| deltas.contains_key(key)));
            return Ok(());
        }
        if self.active.as_deref() == Some(name) {
            if any_active_continuous_slots {
                return Err(ServeError::Busy);
            }
            self.restore_base_weights(model, prefix_cache)?;
        }
        self.loaded.remove(name);
        self.revisions.remove(name);
        self.ids.remove(name);
        self.linear_eligible.remove(name);
        self.base_snapshots
            .retain(|key, _| self.loaded.values().any(|deltas| deltas.contains_key(key)));
        // If unloading the last non-linear/3D MoE adapter makes the remaining
        // adapters eligible for zero-mutation Multi-LoRA, upgrade cleanly.
        if !any_active_continuous_slots {
            let _ = self.sync_multi_lora(model, Some(prefix_cache));
        }
        Ok(())
    }

    /// Ensure `target` (`None` = base model, `Some(name)` = registered adapter)
    /// is ready for execution. Returns `Ok(true)` if weights changed (always
    /// `Ok(false)` in zero-mutation multi-LoRA mode).
    pub(crate) fn activate(
        &mut self,
        target: Option<&str>,
        model: &mut DynamicModel,
        prefix_cache: &Mutex<PrefixCache>,
        has_active_continuous_slots: bool,
    ) -> ServeResult<bool> {
        if self.multi_lora_active {
            self.set_active_mirror(target)?;
            return Ok(false);
        }
        if self.active.as_deref() == target {
            return Ok(false);
        }
        if has_active_continuous_slots {
            return Err(ServeError::Busy);
        }
        if let Some(target_name) = target
            && !self.loaded.contains_key(target_name)
        {
            return Err(ServeError::ModelNotFound(target_name.to_owned()));
        }

        // Step 1: restore any currently active adapter's modified weights back
        // to their bit-exact base snapshots.
        self.restore_base_weights(model, prefix_cache)?;

        // Step 2: if switching to an adapter, fuse projections in bounded
        // chunks of at most `ACTIVATE_CHUNK_SIZE`, evaluating and casting back
        // to original dtype inside each chunk so FP32 intermediates are freed
        // promptly. If any chunk fails, roll back every projection already
        // fused via `base_snapshots` so no partially fused weights remain.
        if let Some(target_name) = target {
            let deltas = self
                .loaded
                .get(target_name)
                .ok_or_else(|| ServeError::ModelNotFound(target_name.to_owned()))?;
            let mut params = model.flatten_params_mut();
            let mut keys: Vec<&String> = deltas.keys().collect();
            keys.sort_unstable();
            let mut activated_keys: Vec<String> = Vec::with_capacity(keys.len());
            let mut newly_snapshotted: Vec<String> = Vec::new();
            let base_snapshots = &mut self.base_snapshots;

            for chunk_keys in keys.chunks(ACTIVATE_CHUNK_SIZE) {
                let mut staged: Vec<(String, Array, i32, Option<Array>)> =
                    Vec::with_capacity(chunk_keys.len());
                for &key in chunk_keys {
                    let Some(weight_slot) = params.get(key) else {
                        rollback_activated(
                            &mut params,
                            base_snapshots,
                            &activated_keys,
                            &newly_snapshotted,
                        );
                        return Err(ServeError::Internal(format!(
                            "base parameter '{key}' disappeared while activating adapter '{target_name}'"
                        )));
                    };
                    let delta = &deltas[key];
                    let (base, new_snapshot) = if let Some(existing) = base_snapshots.get(key) {
                        (existing.clone(), None)
                    } else {
                        let snap = (**weight_slot).clone();
                        (snap.clone(), Some(snap))
                    };
                    let merged_f32 = delta.apply_to_base_f32(&base);
                    staged.push((key.clone(), merged_f32, delta.target_dtype, new_snapshot));
                }

                let mut cast_staged: Vec<(String, Array, Option<Array>)> =
                    Vec::with_capacity(staged.len());
                for (key, merged_f32, target_dtype, new_snapshot) in staged {
                    if let Err(e) = merged_f32.try_eval() {
                        rollback_activated(
                            &mut params,
                            base_snapshots,
                            &activated_keys,
                            &newly_snapshotted,
                        );
                        return Err(ServeError::Internal(format!(
                            "failed to evaluate merged adapter '{target_name}': {e}"
                        )));
                    }
                    let merged = merged_f32.as_dtype(target_dtype);
                    drop(merged_f32);
                    if let Err(e) = merged.try_eval() {
                        rollback_activated(
                            &mut params,
                            base_snapshots,
                            &activated_keys,
                            &newly_snapshotted,
                        );
                        return Err(ServeError::Internal(format!(
                            "failed to cast merged adapter '{target_name}' for '{key}': {e}"
                        )));
                    }
                    cast_staged.push((key, merged, new_snapshot));
                }

                for (key, merged, new_snapshot) in cast_staged {
                    if let Some(snap) = new_snapshot {
                        base_snapshots.insert(key.clone(), snap);
                        newly_snapshotted.push(key.clone());
                    }
                    if let Some(weight_slot) = params.get_mut(&key) {
                        **weight_slot = merged;
                    }
                    activated_keys.push(key);
                }
            }
            if let Ok(mut guard) = prefix_cache.lock() {
                let cur = guard.model_namespace().to_owned();
                let base = cur
                    .split_once("|dyn=")
                    .map_or(cur.as_str(), |(b, _)| b)
                    .to_owned();
                guard.set_model_namespace(format!("{base}|dyn={}", self.revisions[target_name]));
            }
            self.active = Some(target_name.to_owned());
        }

        Ok(true)
    }

    fn restore_base_weights(
        &mut self,
        model: &mut DynamicModel,
        prefix_cache: &Mutex<PrefixCache>,
    ) -> ServeResult<()> {
        let Some(prev_name) = self.active.take() else {
            return Ok(());
        };
        if let Some(prev_deltas) = self.loaded.get(&prev_name) {
            let mut params = model.flatten_params_mut();
            for key in prev_deltas.keys() {
                if let (Some(slot), Some(base)) =
                    (params.get_mut(key), self.base_snapshots.get(key))
                {
                    **slot = base.clone();
                }
            }
        }
        if let Ok(mut guard) = prefix_cache.lock() {
            let cur = guard.model_namespace().to_owned();
            let base = cur
                .split_once("|dyn=")
                .map_or(cur.as_str(), |(b, _)| b)
                .to_owned();
            guard.set_model_namespace(base);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_resolve_and_unregister_adapters() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("adapter_config.json"),
            r#"{"r": 16, "lora_alpha": 32}"#,
        )
        .unwrap();

        let registry = AdapterRegistry::with_allowed_roots(4, vec![dir.path().to_owned()]);
        let info = registry
            .register("sql-lora", dir.path(), "qwen3-4b")
            .unwrap();
        assert_eq!(info.name, "sql-lora");
        assert_eq!(info.rank, Some(16));
        assert_eq!(info.base_model, "qwen3-4b");
        assert_eq!(registry.len(), 1);

        assert_eq!(
            registry.resolve("qwen3-4b", "qwen3-4b").unwrap(),
            ModelResolution::Base
        );
        let resolved = registry.resolve("sql-lora", "qwen3-4b").unwrap();
        match resolved {
            ModelResolution::Adapter(a) => assert_eq!(a.requests_served, 1),
            ModelResolution::Base => panic!("expected adapter resolution"),
        }
        assert_eq!(registry.get("sql-lora").unwrap().requests_served, 1);

        // Duplicate name fails cleanly.
        assert!(
            registry
                .register("sql-lora", dir.path(), "qwen3-4b")
                .is_err()
        );
        // Conflicting with base model id fails cleanly.
        assert!(
            registry
                .register("qwen3-4b", dir.path(), "qwen3-4b")
                .is_err()
        );

        let removed = registry.unregister("sql-lora").unwrap();
        assert_eq!(removed.requests_served, 1);
        assert!(registry.is_empty());
        assert!(registry.resolve("sql-lora", "qwen3-4b").is_err());
    }

    #[test]
    fn invalid_adapter_names_and_missing_paths_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let registry = AdapterRegistry::with_allowed_roots(4, vec![dir.path().to_owned()]);

        for bad in ["", "../escape", "/leading", "trailing/", "has space"] {
            assert!(
                registry.register(bad, dir.path(), "base").is_err(),
                "expected '{bad}' to be rejected"
            );
        }
        assert!(
            registry
                .register("valid-name", dir.path().join("missing"), "base")
                .is_err()
        );
    }

    #[test]
    fn canonical_root_containment_blocks_traversal_symlink_escape_and_existence_oracle() {
        let allowed_root = tempfile::tempdir().unwrap();
        let outside_dir = tempfile::tempdir().unwrap();
        let inside_adapter = allowed_root.path().join("good-lora");
        std::fs::create_dir_all(&inside_adapter).unwrap();
        std::fs::write(
            inside_adapter.join("adapter_config.json"),
            r#"{"r": 8, "lora_alpha": 16}"#,
        )
        .unwrap();

        let outside_adapter = outside_dir.path().join("secret-lora");
        std::fs::create_dir_all(&outside_adapter).unwrap();
        std::fs::write(outside_adapter.join("adapter_model.safetensors"), b"fake").unwrap();

        let registry =
            AdapterRegistry::with_allowed_roots(4, vec![allowed_root.path().to_path_buf()]);

        // 1. Legitimate adapter inside allowed root succeeds.
        assert!(
            registry
                .precheck_register("ok-lora", &inside_adapter, "base")
                .is_ok()
        );

        // 2. Existing path outside allowed root is rejected with the EXACT same
        //    uniform message as a non-existent path (no existence oracle!).
        let outside_err = registry
            .precheck_register("escape-1", &outside_adapter, "base")
            .unwrap_err()
            .describe()
            .message;
        let missing_err = registry
            .precheck_register(
                "escape-2",
                &allowed_root.path().join("does-not-exist"),
                "base",
            )
            .unwrap_err()
            .describe()
            .message;
        assert_eq!(outside_err, UNIFORM_ADAPTER_PATH_ERR);
        assert_eq!(missing_err, UNIFORM_ADAPTER_PATH_ERR);

        // 3. `..` traversal component is rejected even if it lands inside root.
        let traversal = inside_adapter.join("..").join("good-lora");
        let trav_err = registry
            .precheck_register("trav", &traversal, "base")
            .unwrap_err()
            .describe()
            .message;
        assert_eq!(trav_err, UNIFORM_ADAPTER_PATH_ERR);

        // 4. Symlink escaping allowed root (both dir-level and inner weights-file symlink).
        #[cfg(unix)]
        {
            let dir_link = allowed_root.path().join("dir-escape");
            std::os::unix::fs::symlink(&outside_adapter, &dir_link).unwrap();
            let err = registry
                .precheck_register("sym-dir", &dir_link, "base")
                .unwrap_err()
                .describe()
                .message;
            assert_eq!(err, UNIFORM_ADAPTER_PATH_ERR);

            let inner_dir = allowed_root.path().join("inner-escape");
            std::fs::create_dir_all(&inner_dir).unwrap();
            std::os::unix::fs::symlink(
                outside_adapter.join("adapter_model.safetensors"),
                inner_dir.join("adapter_model.safetensors"),
            )
            .unwrap();
            let err = registry
                .precheck_register("sym-file", &inner_dir, "base")
                .unwrap_err()
                .describe()
                .message;
            assert_eq!(err, UNIFORM_ADAPTER_PATH_ERR);
        }

        #[cfg(unix)]
        {
            let weights = inside_adapter.join("adapter_model.safetensors");
            std::fs::write(&weights, b"fixture").unwrap();
            std::fs::write(
                inside_adapter.join("modules.json"),
                r#"[{"path":"head","type":"Dense"}]"#,
            )
            .unwrap();
            std::fs::create_dir(inside_adapter.join("head")).unwrap();
            std::os::unix::fs::symlink(
                outside_adapter.join("adapter_model.safetensors"),
                inside_adapter.join("head/model.safetensors"),
            )
            .unwrap();
            for path in [&inside_adapter, &weights] {
                let err = registry.resolve_adapter_path(path).unwrap_err();
                assert_eq!(err.describe().message, UNIFORM_ADAPTER_PATH_ERR);
            }
        }

        // 5. Filesystem root `/` is ignored and cannot disable containment.
        let root_ignored = AdapterRegistry::with_allowed_roots(4, vec![PathBuf::from("/")]);
        assert!(root_ignored.allowed_roots().is_empty());
        assert!(
            root_ignored
                .precheck_register("any", &inside_adapter, "base")
                .is_err()
        );
    }

    #[test]
    fn lora_tensor_name_parser_handles_peft_and_pmetal_conventions() {
        assert_eq!(
            parse_lora_tensor_name(
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
            )
            .map(|(m, s)| (m, matches!(s, LoraSide::A))),
            Some(("model.layers.0.self_attn.q_proj".to_owned(), true))
        );
        assert_eq!(
            parse_lora_tensor_name("base_model.model.layers.0.mlp.down_proj.lora_B.default.weight")
                .map(|(m, s)| (m, matches!(s, LoraSide::B))),
            Some(("layers.0.mlp.down_proj".to_owned(), true))
        );
        assert_eq!(
            parse_lora_tensor_name("model.layers.1.self_attn.v_proj.lora_a")
                .map(|(m, s)| (m, matches!(s, LoraSide::A))),
            Some(("model.layers.1.self_attn.v_proj".to_owned(), true))
        );
        assert!(parse_lora_tensor_name("model.embed_tokens.weight").is_none());
    }

    #[test]
    fn dora_and_3d_moe_adapters_activate_and_restore_bit_exact() {
        use pmetal_models::architectures::qwen3_moe::{Qwen3MoE, Qwen3MoEConfig};

        let cfg = Qwen3MoEConfig {
            vocab_size: 32,
            hidden_size: 8,
            intermediate_size: 16,
            moe_intermediate_size: Some(12),
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: Some(2),
            head_dim: 4,
            num_experts: 3,
            num_experts_per_tok: 2,
            ..Default::default()
        };
        let mut model = DynamicModel::Qwen3MoE(Qwen3MoE::new(cfg).unwrap());
        let pcache = Mutex::new(PrefixCache::new(16, 4));

        // Snapshot exact original weights for verification after unload.
        let q_key = "model.layers.0.self_attn.q_proj.weight";
        let e_key = "model.layers.0.mlp.switch_mlp.gate_proj.weight";
        let (orig_q, orig_e) = {
            let flat = model.flatten_params_mut();
            let q = (*flat.get(q_key).unwrap()).clone();
            let e = (*flat.get(e_key).unwrap()).clone();
            q.eval();
            e.eval();
            (q, e)
        };

        // Create a temporary adapter directory combining a 2D DoRA target and 3D MoE target.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("adapter_config.json"),
            r#"{"r": 2, "lora_alpha": 4.0, "use_dora": true}"#,
        )
        .unwrap();

        let q_a = Array::from_f32_slice(&[0.25_f32; 2 * 8], &[2, 8]);
        let q_b = Array::from_f32_slice(&[0.5_f32; 8 * 2], &[8, 2]);
        let q_mag = Array::from_f32_slice(&[1.5_f32; 8], &[8]);
        let e_a = Array::from_f32_slice(&[0.1_f32; 3 * 2 * 8], &[3, 2, 8]);
        let e_b = Array::from_f32_slice(&[0.2_f32; 3 * 12 * 2], &[3, 12, 2]);
        let weights_path = dir.path().join("adapter_model.safetensors");
        Array::save_safetensors(
            weights_path.to_str().unwrap(),
            &[
                (
                    "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    &q_a,
                ),
                (
                    "base_model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    &q_b,
                ),
                (
                    "base_model.model.layers.0.self_attn.q_proj.lora_magnitude_vector",
                    &q_mag,
                ),
                (
                    "base_model.model.layers.0.mlp.switch_mlp.gate_proj.lora_A.weight",
                    &e_a,
                ),
                (
                    "base_model.model.layers.0.mlp.switch_mlp.gate_proj.lora_B.weight",
                    &e_b,
                ),
            ],
        )
        .unwrap();

        let mut rt = AdapterRuntime::new();
        let meta = rt.load_adapter("dora-moe", dir.path(), &mut model).unwrap();
        assert_eq!(meta.matched_tensors, 2);
        assert!(
            rt.activate(Some("dora-moe"), &mut model, &pcache, false)
                .unwrap()
        );

        // Check DoRA directional scaling + 3D MoE delta math.
        let expected_v = orig_q
            .as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32())
            .add(&q_b.matmul(&q_a).multiply(&Array::from_f32(2.0)));
        let expected_norm = expected_v
            .square()
            .sum_axis(-1, true)
            .add(&Array::from_f32(1e-8))
            .sqrt();
        let expected_q = q_mag
            .reshape(&[8, 1])
            .multiply(&expected_v.divide(&expected_norm))
            .as_dtype(orig_q.dtype_raw());
        let expected_e = orig_e
            .as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32())
            .add(&e_b.matmul(&e_a).multiply(&Array::from_f32(2.0)))
            .as_dtype(orig_e.dtype_raw());

        {
            let flat = model.flatten_params_mut();
            let got_q = &*flat[q_key];
            let got_e = &*flat[e_key];
            let q_diff = got_q.subtract(&expected_q).abs().max(None);
            let e_diff = got_e.subtract(&expected_e).abs().max(None);
            q_diff.eval();
            e_diff.eval();
            assert!(
                q_diff.item_f32() < 1e-5,
                "DoRA mismatch: {}",
                q_diff.item_f32()
            );
            assert!(
                e_diff.item_f32() < 1e-5,
                "3D MoE mismatch: {}",
                e_diff.item_f32()
            );
        }

        // Unload must restore bit-exact base weights and drop unused base snapshots.
        rt.unload_adapter("dora-moe", &mut model, &pcache, false)
            .unwrap();
        assert!(
            rt.base_snapshots.is_empty(),
            "base_snapshots leaked {} entries after unloading all adapters",
            rt.base_snapshots.len()
        );
        {
            let flat = model.flatten_params_mut();
            let got_q = &*flat[q_key];
            let got_e = &*flat[e_key];
            let q_diff = got_q.subtract(&orig_q).abs().max(None);
            let e_diff = got_e.subtract(&orig_e).abs().max(None);
            q_diff.eval();
            e_diff.eval();
            assert_eq!(q_diff.item_f32(), 0.0, "base q_proj not restored bit-exact");
            assert_eq!(
                e_diff.item_f32(),
                0.0,
                "base MoE experts not restored bit-exact"
            );
        }
    }

    #[test]
    fn unload_adapter_retains_shared_snapshots_until_last_adapter_unloaded() {
        use pmetal_models::architectures::qwen3_moe::{Qwen3MoE, Qwen3MoEConfig};

        let cfg = Qwen3MoEConfig {
            vocab_size: 32,
            hidden_size: 8,
            intermediate_size: 16,
            moe_intermediate_size: Some(12),
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: Some(2),
            head_dim: 4,
            num_experts: 2,
            num_experts_per_tok: 1,
            ..Default::default()
        };
        let mut model = DynamicModel::Qwen3MoE(Qwen3MoE::new(cfg).unwrap());
        let pcache = Mutex::new(PrefixCache::new(16, 4));
        let q_key = "model.layers.0.self_attn.q_proj.weight";
        let k_key = "model.layers.0.self_attn.k_proj.weight";

        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        for dir in [&dir_a, &dir_b] {
            std::fs::write(
                dir.path().join("adapter_config.json"),
                r#"{"r": 2, "lora_alpha": 4.0}"#,
            )
            .unwrap();
        }
        let a = Array::from_f32_slice(&[0.1_f32; 2 * 8], &[2, 8]);
        let b = Array::from_f32_slice(&[0.2_f32; 8 * 2], &[8, 2]);
        Array::save_safetensors(
            dir_a
                .path()
                .join("adapter_model.safetensors")
                .to_str()
                .unwrap(),
            &[
                (
                    "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    &b,
                ),
                (
                    "base_model.model.layers.0.self_attn.k_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.0.self_attn.k_proj.lora_B.weight",
                    &b,
                ),
            ],
        )
        .unwrap();
        Array::save_safetensors(
            dir_b
                .path()
                .join("adapter_model.safetensors")
                .to_str()
                .unwrap(),
            &[
                (
                    "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    &b,
                ),
            ],
        )
        .unwrap();

        let mut rt = AdapterRuntime::new();
        rt.load_adapter("a", dir_a.path(), &mut model).unwrap();
        rt.load_adapter("b", dir_b.path(), &mut model).unwrap();
        assert!(rt.is_multi_lora_active());
        rt.activate(Some("a"), &mut model, &pcache, false).unwrap();
        // Zero base-weight mutation in multi-LoRA mode.
        assert!(rt.base_snapshots.is_empty());
        assert_eq!(rt.attached_paths.len(), 2);

        rt.unload_adapter("a", &mut model, &pcache, false).unwrap();
        assert!(rt.base_snapshots.is_empty());
        assert_eq!(rt.attached_paths.len(), 1);
        assert!(
            rt.attached_paths
                .contains("model.layers.0.self_attn.q_proj")
        );
        let _ = (q_key, k_key);

        rt.unload_adapter("b", &mut model, &pcache, false).unwrap();
        assert!(rt.base_snapshots.is_empty());
        assert!(rt.attached_paths.is_empty());
        assert!(!rt.is_multi_lora_active());
    }

    #[test]
    fn chunked_activation_rolls_back_prior_chunks_and_preserves_shared_snapshots() {
        use pmetal_models::architectures::qwen3_moe::{Qwen3MoE, Qwen3MoEConfig};

        let cfg = Qwen3MoEConfig {
            vocab_size: 32,
            hidden_size: 8,
            intermediate_size: 16,
            moe_intermediate_size: Some(12),
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: Some(2),
            head_dim: 4,
            num_experts: 3,
            num_experts_per_tok: 2,
            ..Default::default()
        };
        let mut model = DynamicModel::Qwen3MoE(Qwen3MoE::new(cfg).unwrap());
        let pcache = Mutex::new(PrefixCache::new(16, 4));

        // 10 real projections (> ACTIVATE_CHUNK_SIZE == 8) so chunk 0 commits 8
        // projections and chunk 1 fails on the injected missing layer-99 key.
        let keys = [
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.1.mlp.switch_mlp.gate_proj.weight",
            "model.layers.1.self_attn.k_proj.weight",
            "model.layers.1.self_attn.o_proj.weight",
            "model.layers.1.self_attn.q_proj.weight",
            "model.layers.1.self_attn.v_proj.weight",
        ];
        let shared_key = "model.layers.0.self_attn.k_proj.weight";

        let orig: HashMap<&str, Array> = {
            let flat = model.flatten_params_mut();
            keys.iter()
                .map(|&k| {
                    let w = (*flat[k]).clone();
                    w.eval();
                    (k, w)
                })
                .collect()
        };

        let dir_shared = tempfile::tempdir().unwrap();
        let dir_chunked = tempfile::tempdir().unwrap();
        for dir in [&dir_shared, &dir_chunked] {
            std::fs::write(
                dir.path().join("adapter_config.json"),
                r#"{"r": 2, "lora_alpha": 4.0}"#,
            )
            .unwrap();
        }
        let a = Array::from_f32_slice(&[0.1_f32; 2 * 8], &[2, 8]);
        let b = Array::from_f32_slice(&[0.25_f32; 8 * 2], &[8, 2]);
        let e_a = Array::from_f32_slice(&[0.1_f32; 3 * 2 * 8], &[3, 2, 8]);
        let e_b = Array::from_f32_slice(&[0.2_f32; 3 * 12 * 2], &[3, 12, 2]);

        Array::save_safetensors(
            dir_shared
                .path()
                .join("adapter_model.safetensors")
                .to_str()
                .unwrap(),
            &[
                (
                    "base_model.model.layers.0.self_attn.k_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.0.self_attn.k_proj.lora_B.weight",
                    &b,
                ),
            ],
        )
        .unwrap();
        Array::save_safetensors(
            dir_chunked
                .path()
                .join("adapter_model.safetensors")
                .to_str()
                .unwrap(),
            &[
                (
                    "base_model.model.layers.0.mlp.switch_mlp.gate_proj.lora_A.weight",
                    &e_a,
                ),
                (
                    "base_model.model.layers.0.mlp.switch_mlp.gate_proj.lora_B.weight",
                    &e_b,
                ),
                (
                    "base_model.model.layers.0.self_attn.k_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.0.self_attn.k_proj.lora_B.weight",
                    &b,
                ),
                (
                    "base_model.model.layers.0.self_attn.o_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.0.self_attn.o_proj.lora_B.weight",
                    &b,
                ),
                (
                    "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    &b,
                ),
                (
                    "base_model.model.layers.0.self_attn.v_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.0.self_attn.v_proj.lora_B.weight",
                    &b,
                ),
                (
                    "base_model.model.layers.1.mlp.switch_mlp.gate_proj.lora_A.weight",
                    &e_a,
                ),
                (
                    "base_model.model.layers.1.mlp.switch_mlp.gate_proj.lora_B.weight",
                    &e_b,
                ),
                (
                    "base_model.model.layers.1.self_attn.k_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.1.self_attn.k_proj.lora_B.weight",
                    &b,
                ),
                (
                    "base_model.model.layers.1.self_attn.o_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.1.self_attn.o_proj.lora_B.weight",
                    &b,
                ),
                (
                    "base_model.model.layers.1.self_attn.q_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.1.self_attn.q_proj.lora_B.weight",
                    &b,
                ),
                (
                    "base_model.model.layers.1.self_attn.v_proj.lora_A.weight",
                    &a,
                ),
                (
                    "base_model.model.layers.1.self_attn.v_proj.lora_B.weight",
                    &b,
                ),
            ],
        )
        .unwrap();

        let mut rt = AdapterRuntime::new();
        rt.load_adapter("shared", dir_shared.path(), &mut model)
            .unwrap();
        let meta = rt
            .load_adapter("chunked", dir_chunked.path(), &mut model)
            .unwrap();
        assert_eq!(meta.matched_tensors, keys.len());

        // Seed `base_snapshots` with `shared_key`, then return to base weights.
        rt.activate(Some("shared"), &mut model, &pcache, false)
            .unwrap();
        rt.activate(None, &mut model, &pcache, false).unwrap();
        assert_eq!(rt.base_snapshots.len(), 1);
        assert!(rt.base_snapshots.contains_key(shared_key));

        // Inject a missing key that sorts into chunk 1 (after the first 8 keys).
        let missing_key = "model.layers.99.self_attn.q_proj.weight";
        rt.loaded.get_mut("chunked").unwrap().insert(
            missing_key.to_owned(),
            LowRankDelta {
                lora_a: a.clone(),
                lora_b: b.clone(),
                magnitude: None,
                cached_dora_scales: None,
                scale: 2.0,
                target_dtype: pmetal_runtime::compat::Dtype::Float32.as_i32(),
            },
        );

        let err = rt
            .activate(Some("chunked"), &mut model, &pcache, false)
            .unwrap_err();
        assert!(
            matches!(&err, ServeError::Internal(msg) if msg.contains(missing_key)),
            "unexpected error: {err:?}"
        );
        assert!(rt.active_name().is_none());
        assert!(!pcache.lock().unwrap().model_namespace().contains("|dyn="));

        // Rollback must restore every chunk-0 projection bit-exact and retain
        // only the pre-existing shared snapshot.
        assert_eq!(rt.base_snapshots.len(), 1);
        assert!(rt.base_snapshots.contains_key(shared_key));
        {
            let flat = model.flatten_params_mut();
            for &key in &keys {
                let diff = flat[key].subtract(&orig[key]).abs().max(None);
                diff.eval();
                assert_eq!(diff.item_f32(), 0.0, "rollback left '{key}' modified");
            }
        }

        // Removing the missing key allows a clean multi-chunk activation.
        rt.loaded
            .get_mut("chunked")
            .unwrap()
            .remove(missing_key)
            .unwrap();
        assert!(
            rt.activate(Some("chunked"), &mut model, &pcache, false)
                .unwrap()
        );
        assert_eq!(rt.base_snapshots.len(), keys.len());
        let expected_q = orig["model.layers.0.self_attn.q_proj.weight"]
            .as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32())
            .add(&b.matmul(&a).multiply(&Array::from_f32(2.0)))
            .as_dtype(orig["model.layers.0.self_attn.q_proj.weight"].dtype_raw());
        let expected_e = orig["model.layers.1.mlp.switch_mlp.gate_proj.weight"]
            .as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32())
            .add(&e_b.matmul(&e_a).multiply(&Array::from_f32(2.0)))
            .as_dtype(orig["model.layers.1.mlp.switch_mlp.gate_proj.weight"].dtype_raw());
        {
            let flat = model.flatten_params_mut();
            let q_diff = flat["model.layers.0.self_attn.q_proj.weight"]
                .subtract(&expected_q)
                .abs()
                .max(None);
            let e_diff = flat["model.layers.1.mlp.switch_mlp.gate_proj.weight"]
                .subtract(&expected_e)
                .abs()
                .max(None);
            q_diff.eval();
            e_diff.eval();
            assert!(q_diff.item_f32() < 1e-5);
            assert!(e_diff.item_f32() < 1e-5);
        }

        // Unloading `chunked` restores all base weights and preserves Wave 2A GC.
        rt.unload_adapter("chunked", &mut model, &pcache, false)
            .unwrap();
        assert_eq!(rt.base_snapshots.len(), 1);
        assert!(rt.base_snapshots.contains_key(shared_key));
        {
            let flat = model.flatten_params_mut();
            for &key in &keys {
                let diff = flat[key].subtract(&orig[key]).abs().max(None);
                diff.eval();
                assert_eq!(diff.item_f32(), 0.0, "unload left '{key}' modified");
            }
        }
        rt.unload_adapter("shared", &mut model, &pcache, false)
            .unwrap();
        assert!(rt.base_snapshots.is_empty());
    }

    #[test]
    fn resolve_target_param_key_matches_gemma_infix_and_dora_eps() {
        assert_eq!(DORA_EPS, 1e-6);
        let mut a1 = Array::from_f32(1.0);
        let mut a2 = Array::from_f32(2.0);
        let mut params = BTreeMap::new();
        params.insert(
            "model.layers.gemma1.3.self_attn.q_proj.weight".to_owned(),
            &mut a1,
        );
        params.insert(
            "model.layers.gemma2.0.mlp.down_proj.weight".to_owned(),
            &mut a2,
        );
        assert_eq!(
            resolve_target_param_key("model.layers.3.self_attn.q_proj", &params).as_deref(),
            Some("model.layers.gemma1.3.self_attn.q_proj.weight")
        );
        assert_eq!(
            resolve_target_param_key("model.layers.0.mlp.down_proj", &params).as_deref(),
            Some("model.layers.gemma2.0.mlp.down_proj.weight")
        );
    }

    #[test]
    fn prefix_cache_salt_and_paged_namespace_isolate_adapter_revisions() {
        let rev_a = uuid::Uuid::new_v4();
        let rev_b = uuid::Uuid::new_v4();
        assert_eq!(effective_cache_salt(0, None), 0);
        assert_eq!(effective_cache_salt(42, None), 42);
        let s_a = effective_cache_salt(0, Some(rev_a));
        let s_b = effective_cache_salt(0, Some(rev_b));
        assert_ne!(s_a, 0);
        assert_ne!(s_b, 0);
        assert_ne!(s_a, s_b);
        assert_eq!(paged_namespace_for("m", None), "m");
        assert_eq!(
            paged_namespace_for("m", Some(rev_a)),
            format!("m|rev={rev_a}")
        );
        assert_ne!(
            paged_namespace_for("m", Some(rev_a)),
            paged_namespace_for("m", Some(rev_b))
        );
    }

    #[test]
    fn multi_lora_mixed_batch_matches_single_adapter_lora_rslora_dora() {
        use pmetal_models::architectures::llama::{LlamaConfig, LlamaForCausalLM};

        let cfg = LlamaConfig {
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: None,
            hidden_act: "silu".to_string(),
            tie_word_embeddings: true,
            ..Default::default()
        };
        let mut model = DynamicModel::Llama(LlamaForCausalLM::new(cfg.clone()).unwrap());
        let q_key = "model.layers.0.self_attn.q_proj.weight";
        let d_key = "model.layers.1.mlp.down_proj.weight";

        let write_adapter = |dir: &Path,
                             cfg_json: &str,
                             qa: &Array,
                             qb: &Array,
                             mag: Option<&Array>,
                             da: &Array,
                             db: &Array| {
            std::fs::write(dir.join("adapter_config.json"), cfg_json).unwrap();
            let mut tensors = vec![
                (
                    "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    qa,
                ),
                (
                    "base_model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    qb,
                ),
                ("base_model.model.layers.1.mlp.down_proj.lora_A.weight", da),
                ("base_model.model.layers.1.mlp.down_proj.lora_B.weight", db),
            ];
            if let Some(m) = mag {
                tensors.push((
                    "base_model.model.layers.0.self_attn.q_proj.lora_magnitude_vector",
                    m,
                ));
            }
            Array::save_safetensors(
                dir.join("adapter_model.safetensors").to_str().unwrap(),
                &tensors,
            )
            .unwrap();
        };

        let make_ab = |seed: f32, r: i32, out_d: i32, in_d: i32| {
            let a_vals: Vec<f32> = (0..(r * in_d) as usize)
                .map(|i| (((i as f32 + seed) * 0.37).sin()) * 0.15)
                .collect();
            let b_vals: Vec<f32> = (0..(out_d * r) as usize)
                .map(|i| (((i as f32 + seed) * 0.23).cos()) * 0.25)
                .collect();
            (
                Array::from_f32_slice(&a_vals, &[r, in_d]),
                Array::from_f32_slice(&b_vals, &[out_d, r]),
            )
        };

        let (qa1, qb1) = make_ab(1.0, 4, 32, 32);
        let (da1, db1) = make_ab(2.0, 4, 32, 64);
        let (qa2, qb2) = make_ab(3.0, 4, 32, 32);
        let (da2, db2) = make_ab(4.0, 4, 32, 64);
        let (qa3, qb3) = make_ab(5.0, 4, 32, 32);
        let (da3, db3) = make_ab(6.0, 4, 32, 64);
        let mag3 = Array::from_f32_slice(
            &(0..32).map(|i| 0.8 + (i as f32) * 0.02).collect::<Vec<_>>(),
            &[32],
        );

        let dir_lora = tempfile::tempdir().unwrap();
        let dir_rs = tempfile::tempdir().unwrap();
        let dir_dora = tempfile::tempdir().unwrap();
        write_adapter(
            dir_lora.path(),
            r#"{"r": 4, "lora_alpha": 16.0}"#,
            &qa1,
            &qb1,
            None,
            &da1,
            &db1,
        );
        write_adapter(
            dir_rs.path(),
            r#"{"r": 4, "lora_alpha": 16.0, "use_rslora": true}"#,
            &qa2,
            &qb2,
            None,
            &da2,
            &db2,
        );
        write_adapter(
            dir_dora.path(),
            r#"{"r": 4, "lora_alpha": 8.0, "use_dora": true}"#,
            &qa3,
            &qb3,
            Some(&mag3),
            &da3,
            &db3,
        );

        // Snapshot original base weights for manual reference merges.
        let (orig_q, orig_d) = {
            let flat = model.flatten_params_mut();
            let q = (*flat[q_key]).clone();
            let d = (*flat[d_key]).clone();
            q.eval();
            d.eval();
            (q, d)
        };

        let mut rt = AdapterRuntime::new();
        rt.load_adapter("lora", dir_lora.path(), &mut model)
            .unwrap();
        rt.load_adapter("rslora", dir_rs.path(), &mut model)
            .unwrap();
        rt.load_adapter("dora", dir_dora.path(), &mut model)
            .unwrap();
        assert!(rt.is_multi_lora_active());
        assert!(
            rt.base_snapshots.is_empty(),
            "multi-LoRA must never mutate/snapshot base weights"
        );

        let id_lora = rt.id_of("lora").unwrap();
        let id_rs = rt.id_of("rslora").unwrap();
        let id_dora = rt.id_of("dora").unwrap();

        let seqs = [
            vec![1i32, 2, 3],
            vec![4, 5, 6],
            vec![7, 8, 9],
            vec![10, 11, 12],
        ];
        let mut flat_ids = Vec::new();
        for s in &seqs {
            flat_ids.extend_from_slice(s);
        }
        let batch_ids = Array::from_i32_slice_shaped(&flat_ids, &[4, 3]);
        let active_batch =
            ActiveLoraBatch::new(vec![None, Some(id_lora), Some(id_rs), Some(id_dora)]);
        let mixed_logits =
            with_lora_batch(&active_batch, || model.forward(&batch_ids, None)).unwrap();
        mixed_logits.eval();

        // Reference: run each row individually with weights merged into base.
        type RefAdapterSpec = Option<(Array, Array, Option<Array>, Array, Array, f32)>;
        let ref_cases: [(usize, RefAdapterSpec); 4] = [
            (0, None),
            (1, Some((qa1, qb1, None, da1, db1, 16.0 / 4.0))),
            (2, Some((qa2, qb2, None, da2, db2, 16.0 / 2.0))),
            (3, Some((qa3, qb3, Some(mag3), da3, db3, 8.0 / 4.0))),
        ];
        let f32_ = Dtype::Float32.as_i32();
        for (row, spec) in ref_cases {
            // Detach multi_adapter temporarily to run clean reference on same base weights.
            model.visit_linears_mut("", &mut |_p, l| l.multi_adapter = None);
            if let Some((qa, qb, mag, da, db, scale)) = spec {
                let mq = {
                    let v = orig_q
                        .as_dtype(f32_)
                        .add(&qb.matmul(&qa).multiply(&Array::from_f32(scale)));
                    if let Some(m) = mag {
                        let norm = v
                            .square()
                            .sum_axis(-1, true)
                            .sqrt()
                            .add(&Array::from_f32(DORA_EPS));
                        m.reshape(&[32, 1]).multiply(&v.divide(&norm))
                    } else {
                        v
                    }
                    .as_dtype(orig_q.dtype_raw())
                };
                let md = orig_d
                    .as_dtype(f32_)
                    .add(&db.matmul(&da).multiply(&Array::from_f32(scale)))
                    .as_dtype(orig_d.dtype_raw());
                let mut params = model.flatten_params_mut();
                **params.get_mut(q_key).unwrap() = mq;
                **params.get_mut(d_key).unwrap() = md;
            }
            let one_ids = Array::from_i32_slice_shaped(&seqs[row], &[1, 3]);
            let ref_logits = model.forward(&one_ids, None).unwrap();
            let got_row = mixed_logits.slice(&[row as i32, 0, 0], &[row as i32 + 1, 3, 64]);
            let diff = got_row
                .as_dtype(f32_)
                .subtract(&ref_logits.as_dtype(f32_))
                .abs()
                .max(None);
            diff.eval();
            assert!(
                diff.item_f32() < 1e-4,
                "row {row} multi-LoRA parity mismatch: max_diff={}",
                diff.item_f32()
            );
            // Restore original base weights.
            let mut params = model.flatten_params_mut();
            **params.get_mut(q_key).unwrap() = orig_q.clone();
            **params.get_mut(d_key).unwrap() = orig_d.clone();
        }
        rt.sync_multi_lora(&mut model, None).unwrap();

        // Scoped unload: busy ONLY if target adapter has active slots.
        let pcache = Mutex::new(PrefixCache::new(16, 4));
        assert!(matches!(
            rt.unload_adapter_scoped("lora", &mut model, &pcache, true, true),
            Err(ServeError::Busy)
        ));
        assert!(rt.id_of("lora").is_some());
        rt.unload_adapter_scoped("rslora", &mut model, &pcache, false, true)
            .unwrap();
        assert!(rt.id_of("rslora").is_none());
        // Remaining adapters keep their original IDs intact!
        assert_eq!(rt.id_of("lora"), Some(id_lora));
        assert_eq!(rt.id_of("dora"), Some(id_dora));
        assert!(rt.is_multi_lora_active());
    }

    #[test]
    fn multi_lora_works_on_quantized_base_with_heterogeneous_ranks() {
        use pmetal_models::architectures::llama::{LlamaConfig, LlamaForCausalLM};
        use pmetal_runtime::{QuantParams, QuantizedMode};

        let cfg = LlamaConfig {
            vocab_size: 64,
            hidden_size: 64,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(16),
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: None,
            hidden_act: "silu".to_string(),
            tie_word_embeddings: true,
            ..Default::default()
        };
        let mut model = DynamicModel::Llama(LlamaForCausalLM::new(cfg).unwrap());
        let qp = QuantParams {
            group_size: 32,
            bits: 8,
            mode: QuantizedMode::Affine,
        };
        model.visit_linears_mut("", &mut |_path, linear| {
            linear.quantize(qp).unwrap();
        });

        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        std::fs::write(
            dir_a.path().join("adapter_config.json"),
            r#"{"r": 2, "lora_alpha": 4.0}"#,
        )
        .unwrap();
        std::fs::write(
            dir_b.path().join("adapter_config.json"),
            r#"{"r": 4, "lora_alpha": 8.0}"#,
        )
        .unwrap();
        let qa = Array::from_f32_slice(&vec![0.15_f32; 2 * 64], &[2, 64]);
        let qb = Array::from_f32_slice(&vec![0.2_f32; 64 * 2], &[64, 2]);
        let qa2 = Array::from_f32_slice(&vec![-0.1_f32; 4 * 64], &[4, 64]);
        let qb2 = Array::from_f32_slice(&vec![0.25_f32; 64 * 4], &[64, 4]);
        Array::save_safetensors(
            dir_a
                .path()
                .join("adapter_model.safetensors")
                .to_str()
                .unwrap(),
            &[
                ("model.layers.0.self_attn.q_proj.lora_A.weight", &qa),
                ("model.layers.0.self_attn.q_proj.lora_B.weight", &qb),
            ],
        )
        .unwrap();
        Array::save_safetensors(
            dir_b
                .path()
                .join("adapter_model.safetensors")
                .to_str()
                .unwrap(),
            &[
                ("model.layers.0.self_attn.q_proj.lora_A.weight", &qa2),
                ("model.layers.0.self_attn.q_proj.lora_B.weight", &qb2),
            ],
        )
        .unwrap();

        let ids = Array::from_i32_slice_shaped(&[1, 2, 3, 4, 5, 6], &[3, 2]);
        let base_ref = model.forward(&ids, None).unwrap();
        base_ref.eval();

        let mut rt = AdapterRuntime::new();
        rt.load_adapter("qa", dir_a.path(), &mut model).unwrap();
        rt.load_adapter("qb", dir_b.path(), &mut model).unwrap();
        assert!(rt.is_multi_lora_active());
        let id_a = rt.id_of("qa").unwrap();
        let id_b = rt.id_of("qb").unwrap();

        let batch = ActiveLoraBatch::new(vec![None, Some(id_a), Some(id_b)]);
        let mixed = with_lora_batch(&batch, || model.forward(&ids, None)).unwrap();
        mixed.eval();

        let f32_ = Dtype::Float32.as_i32();
        let base_row_diff = mixed
            .slice(&[0, 0, 0], &[1, 2, 64])
            .as_dtype(f32_)
            .subtract(&base_ref.slice(&[0, 0, 0], &[1, 2, 64]).as_dtype(f32_))
            .abs()
            .max(None);
        let a_row_diff = mixed
            .slice(&[1, 0, 0], &[2, 2, 64])
            .as_dtype(f32_)
            .subtract(&base_ref.slice(&[1, 0, 0], &[2, 2, 64]).as_dtype(f32_))
            .abs()
            .max(None);
        let b_row_diff = mixed
            .slice(&[2, 0, 0], &[3, 2, 64])
            .as_dtype(f32_)
            .subtract(&base_ref.slice(&[2, 0, 0], &[3, 2, 64]).as_dtype(f32_))
            .abs()
            .max(None);
        base_row_diff.eval();
        a_row_diff.eval();
        b_row_diff.eval();
        assert_eq!(
            base_row_diff.item_f32(),
            0.0,
            "base row on quantized model must stay exact"
        );
        assert!(
            a_row_diff.item_f32() > 1e-3,
            "adapter qa must alter quantized output"
        );
        assert!(
            b_row_diff.item_f32() > 1e-3,
            "adapter qb must alter quantized output"
        );
    }
}
