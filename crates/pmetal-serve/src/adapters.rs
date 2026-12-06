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
use pmetal_runtime::compat::{Array, ModuleParametersExt as _};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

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

/// Thread-safe registry of LoRA adapters available on a serving instance.
pub struct AdapterRegistry {
    adapters: RwLock<BTreeMap<String, StoredAdapter>>,
    max_loaded: usize,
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

    /// Create an empty adapter registry capped at `max_loaded` simultaneous adapters.
    pub fn with_max_loaded(max_loaded: usize) -> Self {
        Self {
            adapters: RwLock::new(BTreeMap::new()),
            max_loaded: max_loaded.max(1),
        }
    }

    /// Configured maximum number of simultaneously loaded adapters.
    pub fn max_loaded(&self) -> usize {
        self.max_loaded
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
    /// path existence).
    pub fn precheck_register(&self, name: &str, path: &Path, base_model: &str) -> ServeResult<()> {
        Self::validate_name(name)?;
        if name == base_model {
            return Err(ServeError::invalid(
                "name",
                format!("adapter name '{name}' conflicts with the base model id"),
            ));
        }
        if !path.exists() {
            return Err(ServeError::invalid(
                "path",
                format!("adapter path '{}' does not exist", path.display()),
            ));
        }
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
        Ok(())
    }

    /// Register a validated LoRA adapter directory or weights file (metadata
    /// only — prefer [`Self::register_loaded`] after loading on the engine).
    pub fn register(
        &self,
        name: impl Into<String>,
        path: impl Into<PathBuf>,
        base_model: impl Into<String>,
    ) -> ServeResult<AdapterInfo> {
        let path = path.into();
        let rank = read_adapter_config(&path).rank;
        self.register_loaded(
            name,
            path,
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
        let path = path.into();
        let base_model = base_model.into();

        Self::validate_name(&name)?;
        if name == base_model {
            return Err(ServeError::invalid(
                "name",
                format!("adapter name '{name}' conflicts with the base model id"),
            ));
        }
        if !path.exists() {
            return Err(ServeError::invalid(
                "path",
                format!("adapter path '{}' does not exist", path.display()),
            ));
        }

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
            format!(
                "adapter file '{}' must be a .safetensors file",
                path.display()
            ),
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
        format!(
            "no adapter_model.safetensors or lora_weights.safetensors found in '{}'",
            path.display()
        ),
    ))
}

enum LoraSide {
    A,
    B,
}

/// Parse a PEFT or PMetal LoRA tensor name into `(normalized_module_path, side)`.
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
    // Gemma1/Gemma2 models store decoder layers under `.gemma1.` / `.gemma2.`
    // infixes internally, whereas PEFT strips those infixes on export.
    if let Some(idx) = module.find(".layers.") {
        let (prefix, rest) = module.split_at(idx);
        let rest_after_layers = &rest[".layers.".len()..];
        if let Some((layer_num, tail)) = rest_after_layers.split_once('.') {
            for infix in ["gemma1", "gemma2"] {
                let candidate = format!("{prefix}.layers.{layer_num}.{infix}.{tail}.weight");
                if params.contains_key(&candidate) {
                    return Some(candidate);
                }
                let with_model = format!("model.{prefix}.layers.{layer_num}.{infix}.{tail}.weight");
                if params.contains_key(&with_model) {
                    return Some(with_model);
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
    scale: f32,
    target_dtype: i32,
}

impl LowRankDelta {
    fn materialize(&self) -> Array {
        let b_f32 = self
            .lora_b
            .as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32());
        let a_f32 = self
            .lora_a
            .as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32());
        b_f32
            .matmul(&a_f32)
            .multiply(&Array::from_f32(self.scale))
            .as_dtype(self.target_dtype)
    }
}

/// Single-owner data-plane runtime for hot-swappable LoRA adapters on the
/// model thread.
pub(crate) struct AdapterRuntime {
    /// Currently fused adapter name (`None` = unmodified base model weights).
    active: Option<String>,
    /// Bit-exact snapshots of original base weights for any parameter key ever
    /// modified by an adapter.
    base_snapshots: HashMap<String, Array>,
    /// Loaded adapters: adapter name -> `(base_param_key -> compact low-rank factors)`.
    loaded: HashMap<String, HashMap<String, LowRankDelta>>,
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
            max_loaded: MAX_LOADED_ADAPTERS,
        }
    }

    pub(crate) fn set_max_loaded(&mut self, max_loaded: usize) {
        self.max_loaded = max_loaded.max(1);
    }

    pub(crate) fn active_name(&self) -> Option<&str> {
        self.active.as_deref()
    }

    /// Validate and precompute LoRA weight deltas for `name` against `model`.
    pub(crate) fn load_adapter(
        &mut self,
        name: &str,
        path: &Path,
        model: &mut DynamicModel,
    ) -> ServeResult<LoadedAdapterMeta> {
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

        let mut pairs: BTreeMap<String, (Option<Array>, Option<Array>)> = BTreeMap::new();
        for (tensor_name, array) in tensors {
            if tensor_name.contains("lora_magnitude_vector") || tensor_name.ends_with(".magnitude")
            {
                return Err(ServeError::invalid(
                    "path",
                    format!(
                        "DoRA magnitude tensor '{tensor_name}' is not yet supported for dynamic multi-LoRA serving; fuse the adapter offline with `pmetal fuse` instead"
                    ),
                ));
            }
            let Some((module, side)) = parse_lora_tensor_name(&tensor_name) else {
                continue;
            };
            if array.ndim() == 3 {
                return Err(ServeError::invalid(
                    "path",
                    format!(
                        "3D batched MoE-expert LoRA tensor '{tensor_name}' is not yet supported for dynamic multi-LoRA serving; fuse the adapter offline with `pmetal fuse` instead"
                    ),
                ));
            }
            let entry = pairs.entry(module).or_default();
            match side {
                LoraSide::A => entry.0 = Some(array),
                LoraSide::B => entry.1 = Some(array),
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

        let params = model.flatten_params_mut();
        let mut deltas: HashMap<String, LowRankDelta> = HashMap::new();
        let mut inferred_rank: Option<usize> = cfg.rank;
        let mut unmatched: Vec<String> = Vec::new();

        for (module, (a_opt, b_opt)) in pairs {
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
            if lora_a.ndim() != 2 || lora_b.ndim() != 2 {
                return Err(ServeError::invalid(
                    "path",
                    format!(
                        "LoRA tensors for '{module}' must be 2D, got A={:?} B={:?}",
                        lora_a.shape(),
                        lora_b.shape()
                    ),
                ));
            }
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
            let expected_shape = [lora_b.dim(0), lora_a.dim(1)];
            if expected_shape.as_slice() != base_weight.shape() {
                return Err(ServeError::invalid(
                    "path",
                    format!(
                        "LoRA delta shape {:?} for '{param_key}' does not match base weight shape {:?}",
                        expected_shape,
                        base_weight.shape()
                    ),
                ));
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
                    scale,
                    target_dtype: base_weight.dtype_raw(),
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

        let meta = LoadedAdapterMeta {
            rank: inferred_rank,
            matched_tensors: deltas.len(),
        };
        self.loaded.insert(name.to_owned(), deltas);
        Ok(meta)
    }

    /// Unload an adapter. If it is currently active on the model, immediately
    /// restores bit-exact base weights and clears the prefix cache (refusing
    /// with `Busy` if continuous-batching slots are active).
    pub(crate) fn unload_adapter(
        &mut self,
        name: &str,
        model: &mut DynamicModel,
        prefix_cache: &Mutex<PrefixCache>,
        has_active_continuous_slots: bool,
    ) -> ServeResult<()> {
        if self.active.as_deref() == Some(name) {
            if has_active_continuous_slots {
                return Err(ServeError::Busy);
            }
            self.restore_base_weights(model, prefix_cache)?;
        }
        self.loaded.remove(name);
        Ok(())
    }

    /// Ensure `target` (`None` = base model, `Some(name)` = registered adapter)
    /// is fused into `model`. Returns `Ok(true)` if weights changed.
    pub(crate) fn activate(
        &mut self,
        target: Option<&str>,
        model: &mut DynamicModel,
        prefix_cache: &Mutex<PrefixCache>,
        has_active_continuous_slots: bool,
    ) -> ServeResult<bool> {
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

        // Step 2: if switching to an adapter, validate all target keys and
        // materialize every `base + delta` tensor BEFORE mutating any model
        // parameter so a mid-loop error never leaves partially fused weights.
        if let Some(target_name) = target {
            let deltas = self
                .loaded
                .get(target_name)
                .ok_or_else(|| ServeError::ModelNotFound(target_name.to_owned()))?;
            let mut params = model.flatten_params_mut();
            let mut staged: Vec<(String, Array, Option<Array>)> = Vec::with_capacity(deltas.len());
            for (key, delta) in deltas {
                let Some(weight_slot) = params.get(key) else {
                    return Err(ServeError::Internal(format!(
                        "base parameter '{key}' disappeared while activating adapter '{target_name}'"
                    )));
                };
                let (base, new_snapshot) = if let Some(existing) = self.base_snapshots.get(key) {
                    (existing.clone(), None)
                } else {
                    let snap = (**weight_slot).clone();
                    (snap.clone(), Some(snap))
                };
                let delta = delta.materialize();
                let merged = base.add(&delta);
                staged.push((key.clone(), merged, new_snapshot));
            }
            for (_, merged, _) in &staged {
                merged.try_eval().map_err(|e| {
                    ServeError::Internal(format!(
                        "failed to evaluate merged adapter '{target_name}': {e}"
                    ))
                })?;
            }
            for (key, merged, new_snapshot) in staged {
                if let Some(snap) = new_snapshot {
                    self.base_snapshots.insert(key.clone(), snap);
                }
                if let Some(weight_slot) = params.get_mut(&key) {
                    **weight_slot = merged;
                }
            }
            if let Ok(mut guard) = prefix_cache.lock() {
                let cur = guard.model_namespace().to_owned();
                let base = cur
                    .split_once("|dyn=")
                    .map_or(cur.as_str(), |(b, _)| b)
                    .to_owned();
                guard.set_model_namespace(format!("{base}|dyn={target_name}"));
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

        let registry = AdapterRegistry::new();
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
        let registry = AdapterRegistry::new();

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
}
