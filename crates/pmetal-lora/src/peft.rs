//! Adapters in the PEFT layout.
//!
//! An adapter directory is `adapter_config.json` and `adapter_model.safetensors`,
//! as `peft` writes and reads them, so an adapter trained here loads with
//! `PeftModel.from_pretrained` and one trained there loads here:
//!
//! - tensors `base_model.model.<module>.lora_A.weight` (`[r, in]`) and
//!   `.lora_B.weight` (`[out, r]`), plus `.lora_magnitude_vector` (`[out]`)
//!   for DoRA, where `<module>` is the module's name in the Hugging Face
//!   model (earlier PEFT releases spelled the last `.lora_magnitude_vector.weight`,
//!   which is read too);
//! - a config with `peft_type: "LORA"`, `r`, `lora_alpha`, `target_modules`,
//!   `use_rslora` and `use_dora`.
//!
//! Adapters written before this layout (`<module>.lora_a` and friends, in a
//! file called `lora_weights.safetensors`) still load.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use pmetal_core::{LoraBias, LoraConfig};
use pmetal_runtime::compat::{Array, Dtype};
use serde_json::{Value, json};

use crate::LoraError;

pub use pmetal_core::paths::{
    ADAPTER_CONFIG, ADAPTER_WEIGHTS, LEGACY_ADAPTER_WEIGHTS, adapter_base_model, adapter_dir,
    find_adapter_weights,
};

pub(crate) use crate::target_match::PEFT_PREFIX;
pub use crate::target_match::hf_module_name;

/// Unified DoRA epsilon matching `pmetal_runtime::compat::lora::DORA_EPS`.
///
/// Added to per-row L2 weight norms so a row zeroed by an adapter update never
/// divides by zero. Shared so serving (`pmetal-serve`) and training agree.
pub const DORA_EPS: f32 = 1e-6;

/// Which tensor of a LoRA / DoRA adapter a safetensors key names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoraSide {
    /// Down-projection (`lora_A` / `lora_a`).
    A,
    /// Up-projection (`lora_B` / `lora_b`).
    B,
    /// DoRA per-output-row magnitude vector.
    Magnitude,
}

/// Parse a PEFT or PMetal LoRA/DoRA tensor name into `(module_path, side)`.
///
/// Handles both PEFT's `base_model.model.` / `base_model.` prefixes, `.default`
/// adapter scopes, `.weight` suffixes, and legacy PMetal `.lora_a`/`.lora_b`/
/// `.dora_magnitude` keys.
pub fn parse_lora_tensor_name(raw: &str) -> Option<(String, LoraSide)> {
    let stripped = raw
        .strip_prefix(PEFT_PREFIX)
        .or_else(|| raw.strip_prefix("base_model."))
        .unwrap_or(raw);

    for (suffix, side) in [
        (".lora_A.default.weight", LoraSide::A),
        (".lora_B.default.weight", LoraSide::B),
        (".lora_A.weight", LoraSide::A),
        (".lora_B.weight", LoraSide::B),
        (".lora_a.weight", LoraSide::A),
        (".lora_b.weight", LoraSide::B),
        (".lora_expert_A", LoraSide::A),
        (".lora_expert_B", LoraSide::B),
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

/// Resolve a normalized PEFT module stem (e.g. `model.layers.0.self_attn.q_proj`
/// or `layers.0.self_attn.q_proj`) to the matching `.weight` parameter key using
/// `has_key`, covering `model.` / `model.language_model.` prefixes and Gemma's
/// `layers.gemma1.N` / `layers.gemma2.N` internal layer infixes.
pub fn resolve_peft_param_key(module: &str, has_key: impl Fn(&str) -> bool) -> Option<String> {
    let try_candidates = |m: &str| -> Option<String> {
        for cand in [
            format!("{m}.weight"),
            format!("model.{m}.weight"),
            format!("model.language_model.{m}.weight"),
        ] {
            if has_key(&cand) {
                return Some(cand);
            }
        }
        if let Some(no_model) = m.strip_prefix("model.") {
            for cand in [
                format!("{no_model}.weight"),
                format!("model.language_model.{no_model}.weight"),
                format!("language_model.{no_model}.weight"),
            ] {
                if has_key(&cand) {
                    return Some(cand);
                }
            }
        }
        None
    };

    if let Some(found) = try_candidates(module) {
        return Some(found);
    }

    // Gemma1/Gemma2 models store decoder layers under `layers.gemma1.N` /
    // `layers.gemma2.N` internally (matching `target_match::hf_module_name`),
    // whereas PEFT strips those infixes on export.
    if let Some(idx) = module.find("layers.") {
        let (prefix, rest) = module.split_at(idx);
        let valid_boundary = prefix.is_empty() || prefix.ends_with('.');
        if valid_boundary {
            let tail = &rest["layers.".len()..];
            for infix in ["gemma1", "gemma2"] {
                let candidate = format!("{prefix}layers.{infix}.{tail}");
                if let Some(found) = try_candidates(&candidate) {
                    return Some(found);
                }
            }
        }
    }
    None
}

/// Per-output-row L2 norm of a `[out, in]` weight matrix in f32, shaped `[out, 1]`.
pub fn dora_row_norms(weight: &Array) -> Array {
    weight
        .as_dtype(Dtype::Float32.as_i32())
        .square()
        .sum_axis(1, true)
        .sqrt()
}

/// DoRA per-row rescale factor `magnitude / (||combined_weight||_row + DORA_EPS)`
/// in f32, shaped `[out, 1]`.
pub fn dora_scale_factor(magnitude: &Array, combined_weight: &Array) -> Array {
    let f32_ = Dtype::Float32.as_i32();
    let mag = magnitude
        .as_dtype(f32_)
        .reshape(&[combined_weight.dim(0), 1]);
    let norm = dora_row_norms(combined_weight).add_scalar(DORA_EPS);
    mag.divide(&norm)
}

/// Extended per-module adapter options beyond uniform [`LoraConfig`].
///
/// Captures PEFT features that cannot be represented in a single uniform
/// [`LoraConfig`]: per-module `rank_pattern` / `alpha_pattern`, extra
/// `modules_to_save`, bias training mode, and optional compute-dtype storage
/// for adapter tensors (avoiding BF16/F16→FP32 activation promotion while
/// optimizers keep FP32 master state).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AdapterOptions {
    /// Per-module rank overrides (`pattern -> rank`). Matched by exact path or
    /// `.`-bounded suffix; the longest matching pattern wins.
    pub rank_pattern: BTreeMap<String, usize>,
    /// Per-module alpha overrides (`pattern -> alpha`). Matched by exact path
    /// or `.`-bounded suffix; the longest matching pattern wins.
    pub alpha_pattern: BTreeMap<String, f32>,
    /// Module name suffixes (e.g. `"lm_head"`, `"embed_tokens"`) whose dense
    /// floating-point parameters stay trainable alongside adapters.
    pub modules_to_save: Vec<String>,
    /// Bias training mode (`None`, `All`, or `LoraOnly`).
    pub bias: LoraBias,
    /// Optional dtype to store adapter `A`/`B` weights in (e.g. `Bfloat16` or
    /// `Float16`). `None` keeps adapters in `Float32` (default).
    pub compute_dtype: Option<Dtype>,
}

impl AdapterOptions {
    /// True if all options are at their defaults (equivalent to plain `LoraConfig`).
    pub fn is_default(&self) -> bool {
        self.rank_pattern.is_empty()
            && self.alpha_pattern.is_empty()
            && self.modules_to_save.is_empty()
            && self.bias == LoraBias::None
            && self.compute_dtype.is_none()
    }

    /// Look up the effective rank for `path`, preferring the longest matching
    /// pattern in [`Self::rank_pattern`].
    pub fn rank_for(&self, path: &str, default_rank: i32) -> i32 {
        longest_pattern_match(&self.rank_pattern, path)
            .and_then(|&r| i32::try_from(r).ok())
            .filter(|&r| r > 0)
            .unwrap_or(default_rank)
    }

    /// Look up the effective alpha for `path`, preferring the longest matching
    /// pattern in [`Self::alpha_pattern`].
    pub fn alpha_for(&self, path: &str, default_alpha: f32) -> f32 {
        longest_pattern_match(&self.alpha_pattern, path)
            .copied()
            .filter(|a| a.is_finite())
            .unwrap_or(default_alpha)
    }

    /// Whether a parameter path falls under [`Self::modules_to_save`].
    pub fn saves_module(&self, param_path: &str) -> bool {
        let module = param_path
            .rsplit_once('.')
            .map_or(param_path, |(stem, _)| stem);
        let hf = hf_module_name(module);
        self.modules_to_save.iter().any(|target| {
            let t = target.trim_start_matches("model.");
            let m = module.trim_start_matches("model.");
            let h = hf.trim_start_matches("model.");
            m == t
                || h == t
                || m.strip_suffix(t).is_some_and(|r| r.ends_with('.'))
                || h.strip_suffix(t).is_some_and(|r| r.ends_with('.'))
        })
    }

    /// Set `compute_dtype` for adapter `A`/`B` factors.
    #[must_use]
    pub fn with_compute_dtype(mut self, dtype: Dtype) -> Self {
        self.compute_dtype = Some(dtype);
        self
    }

    /// Set bias training mode.
    #[must_use]
    pub fn with_bias(mut self, bias: LoraBias) -> Self {
        self.bias = bias;
        self
    }

    /// Set `modules_to_save`.
    #[must_use]
    pub fn with_modules_to_save(mut self, modules: Vec<String>) -> Self {
        self.modules_to_save = modules;
        self
    }
}

fn longest_pattern_match<'a, V>(map: &'a BTreeMap<String, V>, path: &str) -> Option<&'a V> {
    let hf = hf_module_name(path);
    let mut best: Option<(usize, &'a V)> = None;
    for (pattern, value) in map {
        let matches = path == pattern
            || hf == *pattern
            || path
                .strip_suffix(pattern.as_str())
                .is_some_and(|rest| rest.ends_with('.'))
            || hf
                .strip_suffix(pattern.as_str())
                .is_some_and(|rest| rest.ends_with('.'))
            || path.contains(pattern.as_str());
        if matches && best.is_none_or(|(len, _)| pattern.len() > len) {
            best = Some((pattern.len(), value));
        }
    }
    best.map(|(_, v)| v)
}

/// Parsed PEFT adapter metadata and file locations, ready for training or
/// serving (`pmetal-serve`).
#[derive(Debug, Clone)]
pub struct AdapterHandle {
    /// Logical adapter name.
    pub name: String,
    /// Directory containing `adapter_config.json` and weights.
    pub dir: PathBuf,
    /// Path to the adapter safetensors weights file.
    pub weights_path: PathBuf,
    /// Base [`LoraConfig`] parsed from `adapter_config.json`.
    pub config: LoraConfig,
    /// Extended per-module options (`rank_pattern`, `alpha_pattern`, `modules_to_save`, `bias`).
    pub options: AdapterOptions,
    /// `base_model_name_or_path` if declared in `adapter_config.json`.
    pub base_model: Option<String>,
}

impl AdapterHandle {
    /// Open and parse a PEFT adapter directory (without loading tensors yet).
    pub fn from_dir(name: impl Into<String>, dir: impl AsRef<Path>) -> Result<Self, LoraError> {
        let dir = dir.as_ref().to_path_buf();
        let config_path = dir.join(ADAPTER_CONFIG);
        let text = std::fs::read_to_string(&config_path)
            .map_err(|e| LoraError::Io(format!("{}: {e}", config_path.display())))?;
        let json: Value = serde_json::from_str(&text)
            .map_err(|e| LoraError::Io(format!("{}: {e}", config_path.display())))?;
        let (config, options) = peft_spec_from_json(&json)?;
        let weights_path = find_adapter_weights(&dir).ok_or_else(|| {
            LoraError::Io(format!(
                "no {ADAPTER_WEIGHTS} (or {LEGACY_ADAPTER_WEIGHTS}) at {}",
                dir.display()
            ))
        })?;
        Ok(Self {
            name: name.into(),
            dir,
            weights_path,
            config,
            options,
            base_model: adapter_base_model(&json),
        })
    }
}

/// Parse both [`LoraConfig`] and extended [`AdapterOptions`] from a PEFT
/// `adapter_config.json` value.
pub fn peft_spec_from_json(config: &Value) -> Result<(LoraConfig, AdapterOptions), LoraError> {
    let mut normalized = config.clone();
    let mut options = AdapterOptions::default();

    if let Some(obj) = normalized.as_object_mut() {
        if let Some(rp) = obj.remove("rank_pattern")
            && let Some(map) = rp.as_object()
        {
            for (k, v) in map {
                let r = v
                    .as_u64()
                    .filter(|&r| r > 0 && r <= i32::MAX as u64)
                    .ok_or_else(|| {
                        LoraError::InvalidState(format!(
                            "adapter_config.json: invalid rank_pattern entry `{k}` = {v}"
                        ))
                    })?;
                options.rank_pattern.insert(k.clone(), r as usize);
            }
        }
        if let Some(ap) = obj.remove("alpha_pattern")
            && let Some(map) = ap.as_object()
        {
            for (k, v) in map {
                let a = v
                    .as_f64()
                    .map(|x| x as f32)
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| {
                        LoraError::InvalidState(format!(
                            "adapter_config.json: invalid alpha_pattern entry `{k}` = {v}"
                        ))
                    })?;
                options.alpha_pattern.insert(k.clone(), a);
            }
        }
        if let Some(mts) = obj.remove("modules_to_save")
            && let Some(arr) = mts.as_array()
        {
            for v in arr {
                let name = v.as_str().filter(|s| !s.trim().is_empty()).ok_or_else(|| {
                    LoraError::InvalidState(format!(
                        "adapter_config.json: invalid modules_to_save entry {v}"
                    ))
                })?;
                options.modules_to_save.push(name.to_string());
            }
        }
        if let Some(bias_val) = obj.remove("bias")
            && let Some(b) = bias_val.as_str()
        {
            options.bias = match b {
                "none" => LoraBias::None,
                "all" => LoraBias::All,
                "lora_only" => LoraBias::LoraOnly,
                other => {
                    return Err(LoraError::InvalidState(format!(
                        "adapter_config.json: unsupported bias mode {other:?}"
                    )));
                }
            };
        }
    }

    let lora_cfg = lora_config_from_peft(&normalized)?;
    Ok((lora_cfg, options))
}

/// The PEFT tensor name of an adapter tensor, `part` being `lora_A.weight`,
/// `lora_B.weight` or `lora_magnitude_vector.weight`.
pub(crate) fn peft_tensor_name(module_path: &str, part: &str) -> String {
    format!("{PEFT_PREFIX}{}.{part}", hf_module_name(module_path))
}

/// `adapter_config.json` for an adapter trained with `config` on the
/// projections `targets` (module names, as `target_modules` spells them).
pub fn peft_config(config: &LoraConfig, targets: &[String], base_model: Option<&str>) -> Value {
    let init_lora_weights = match config.init_lora_weights {
        pmetal_core::LoraInit::Standard => Value::Bool(true),
        pmetal_core::LoraInit::Pissa => Value::String("pissa".into()),
        pmetal_core::LoraInit::Olora => Value::String("olora".into()),
        pmetal_core::LoraInit::Loftq => Value::String("loftq".into()),
        other => Value::String(other.as_str().to_string()),
    };
    json!({
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "auto_mapping": null,
        "base_model_name_or_path": base_model,
        "revision": null,
        "inference_mode": true,
        "r": config.r,
        "lora_alpha": config.alpha,
        "lora_dropout": config.dropout,
        "fan_in_fan_out": false,
        "bias": "none",
        "target_modules": targets,
        "use_rslora": config.use_rslora,
        "use_dora": config.use_dora,
        "init_lora_weights": init_lora_weights,
        "modules_to_save": null,
        "layers_to_transform": null,
        "layers_pattern": null,
        "rank_pattern": {},
        "alpha_pattern": {},
    })
}

/// Write `adapter_config.json` into `dir`.
pub fn write_adapter_config(
    dir: impl AsRef<Path>,
    config: &LoraConfig,
    targets: &[String],
    base_model: Option<&str>,
) -> Result<(), LoraError> {
    write_task_config(dir.as_ref(), config, targets, base_model, "CAUSAL_LM")
}

pub(crate) fn write_task_config(
    dir: &Path,
    config: &LoraConfig,
    targets: &[String],
    base_model: Option<&str>,
    task: &str,
) -> Result<(), LoraError> {
    let path = dir.join(ADAPTER_CONFIG);
    let mut settings = peft_config(config, targets, base_model);
    settings["task_type"] = task.into();
    let text = serde_json::to_string_pretty(&settings).map_err(|e| LoraError::Io(e.to_string()))?;
    std::fs::write(&path, text).map_err(|e| LoraError::Io(format!("{}: {e}", path.display())))
}

/// The [`LoraConfig`] an `adapter_config.json` describes, so a model can be
/// built to take the adapter's tensors.
///
/// Reads PEFT's keys (`lora_alpha`, `lora_dropout`, `use_rslora`, `use_dora`,
/// `target_modules` as a list or `"all-linear"`) and the ones earlier adapters
/// carried (`alpha`). A config that asks for something a single `LoraConfig`
/// cannot say (per-module ranks or alphas, extra trained modules, a bias, a
/// transposed layout) is refused, because loading it as uniform would serve a
/// different model than the one trained.
pub fn lora_config_from_peft(config: &Value) -> Result<LoraConfig, LoraError> {
    let refuse = |what: &str| {
        Err(LoraError::InvalidState(format!(
            "adapter_config.json: {what} is not supported"
        )))
    };
    if let Some(kind) = config["peft_type"].as_str()
        && !kind.eq_ignore_ascii_case("LORA")
    {
        return refuse(&format!("peft_type {kind:?} (only LORA)"));
    }
    let non_empty = |key: &str| config[key].as_object().is_some_and(|m| !m.is_empty());
    if non_empty("rank_pattern") || non_empty("alpha_pattern") {
        return refuse("a per-module rank or alpha (rank_pattern, alpha_pattern)");
    }
    if config["modules_to_save"]
        .as_array()
        .is_some_and(|m| !m.is_empty())
    {
        return refuse("modules_to_save");
    }
    if config["fan_in_fan_out"].as_bool() == Some(true) {
        return refuse("fan_in_fan_out");
    }
    if config["bias"].as_str().is_some_and(|b| b != "none") {
        return refuse("a trained bias");
    }
    let r = config["r"]
        .as_u64()
        .filter(|r| *r > 0)
        .ok_or_else(|| LoraError::InvalidState("adapter_config.json: no rank `r`".into()))?;
    let alpha = config["lora_alpha"]
        .as_f64()
        .or_else(|| config["alpha"].as_f64())
        .ok_or_else(|| LoraError::InvalidState("adapter_config.json: no `lora_alpha`".into()))?;
    if r > i32::MAX as u64 || !(alpha as f32).is_finite() {
        return refuse("rank or alpha outside the runtime range");
    }
    let dropout = match &config["lora_dropout"] {
        Value::Null => 0.0,
        value => match value.as_f64() {
            Some(p) if (0.0..1.0).contains(&p) && (p as f32) < 1.0 => p as f32,
            _ => return refuse("lora_dropout outside [0, 1)"),
        },
    };
    // An empty target list selects every linear projection. Dropping a
    // malformed entry could silently broaden the scope of the adapter.
    let target_modules = match &config["target_modules"] {
        Value::Array(names) => names
            .iter()
            .map(|v| {
                v.as_str()
                    .filter(|s| !s.trim().is_empty())
                    .map(String::from)
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                LoraError::InvalidState(
                    "adapter_config.json: expected non-empty target module names".into(),
                )
            })?,
        Value::String(name) if !name.trim().is_empty() => vec![name.clone()],
        Value::Null => Vec::new(),
        _ => return refuse("malformed target_modules"),
    };
    for field in ["use_rslora", "use_dora", "fan_in_fan_out"] {
        if !config[field].is_null() && !config[field].is_boolean() {
            return refuse(&format!("non-boolean {field}"));
        }
    }
    let init_lora_weights = match &config["init_lora_weights"] {
        Value::Null | Value::Bool(true) => pmetal_core::LoraInit::Standard,
        Value::String(s) if s.eq_ignore_ascii_case("pissa") => pmetal_core::LoraInit::Pissa,
        Value::String(s) if s.eq_ignore_ascii_case("olora") => pmetal_core::LoraInit::Olora,
        Value::String(s) if s.eq_ignore_ascii_case("loftq") => pmetal_core::LoraInit::Loftq,
        Value::String(s) if s.eq_ignore_ascii_case("gaussian") => pmetal_core::LoraInit::Standard,
        other => return refuse(&format!("init_lora_weights {other}")),
    };
    Ok(LoraConfig::builder()
        .r(r as usize)
        .alpha(alpha as f32)
        .dropout(dropout)
        .target_modules(target_modules)
        .use_rslora(config["use_rslora"].as_bool().unwrap_or(false))
        .use_dora(config["use_dora"].as_bool().unwrap_or(false))
        .init_lora_weights(init_lora_weights)
        .build())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma_layer_variants_lose_their_infix() {
        assert_eq!(
            hf_module_name("model.layers.gemma1.3.self_attn.q_proj"),
            "model.layers.3.self_attn.q_proj"
        );
        assert_eq!(
            hf_module_name("model.layers.gemma2.0.mlp.down_proj"),
            "model.layers.0.mlp.down_proj"
        );
        assert_eq!(hf_module_name("lm_head"), "lm_head");
    }

    #[test]
    fn resolve_peft_param_key_matches_gemma_infix_placement() {
        let keys = [
            "model.layers.gemma1.3.self_attn.q_proj.weight",
            "model.layers.gemma2.0.mlp.down_proj.weight",
            "model.language_model.layers.1.self_attn.k_proj.weight",
        ];
        let has = |k: &str| keys.contains(&k);
        assert_eq!(
            resolve_peft_param_key("model.layers.3.self_attn.q_proj", has).as_deref(),
            Some("model.layers.gemma1.3.self_attn.q_proj.weight")
        );
        assert_eq!(
            resolve_peft_param_key("layers.0.mlp.down_proj", has).as_deref(),
            Some("model.layers.gemma2.0.mlp.down_proj.weight")
        );
        assert_eq!(
            resolve_peft_param_key("model.layers.1.self_attn.k_proj", has).as_deref(),
            Some("model.language_model.layers.1.self_attn.k_proj.weight")
        );
        assert_eq!(
            resolve_peft_param_key("model.layers.9.self_attn.q_proj", has),
            None
        );
    }

    #[test]
    fn peft_spec_parses_patterns_modules_to_save_and_bias() {
        let spec_json = json!({
            "peft_type": "LORA",
            "r": 8,
            "lora_alpha": 16,
            "rank_pattern": {"q_proj": 4, "layers.2.mlp.down_proj": 16},
            "alpha_pattern": {"q_proj": 8.0},
            "modules_to_save": ["lm_head"],
            "bias": "lora_only",
            "target_modules": ["q_proj", "down_proj"]
        });
        let (cfg, opts) = peft_spec_from_json(&spec_json).unwrap();
        assert_eq!(cfg.r, 8);
        assert_eq!(opts.rank_for("model.layers.0.self_attn.q_proj", 8), 4);
        assert_eq!(opts.rank_for("model.layers.2.mlp.down_proj", 8), 16);
        assert_eq!(opts.rank_for("model.layers.0.mlp.down_proj", 8), 8);
        assert_eq!(opts.alpha_for("model.layers.0.self_attn.q_proj", 16.0), 8.0);
        assert_eq!(opts.alpha_for("model.layers.0.mlp.down_proj", 16.0), 16.0);
        assert!(opts.saves_module("lm_head.weight"));
        assert!(!opts.saves_module("model.layers.0.self_attn.q_proj.weight"));
        assert_eq!(opts.bias, LoraBias::LoraOnly);
    }

    #[test]
    fn dora_scale_factor_uses_unified_eps() {
        let w = Array::from_f32_slice(&[0.0, 0.0, 3.0, 4.0], &[2, 2]);
        let m = Array::from_f32_slice(&[2.0, 5.0], &[2]);
        let s = dora_scale_factor(&m, &w);
        s.eval();
        let vals = s.as_slice::<f32>();
        assert!((vals[0] - 2.0 / DORA_EPS).abs() < 1e-1);
        assert!((vals[1] - 5.0 / (5.0 + DORA_EPS)).abs() < 1e-5);
    }

    #[test]
    fn tensor_names_are_peft_s() {
        assert_eq!(
            peft_tensor_name("model.layers.0.self_attn.q_proj", "lora_A.weight"),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
        );
    }

    #[test]
    fn a_written_config_reads_back() {
        let config = LoraConfig::builder()
            .r(8)
            .alpha(24.0)
            .dropout(0.1)
            .use_rslora(true)
            .use_dora(true)
            .build();
        let targets = vec!["q_proj".to_string(), "down_proj".to_string()];
        let json = peft_config(&config, &targets, Some("org/model"));
        assert_eq!(json["peft_type"], "LORA");
        assert_eq!(adapter_base_model(&json).as_deref(), Some("org/model"));
        let back = lora_config_from_peft(&json).unwrap();
        assert_eq!(back.r, 8);
        assert_eq!(back.alpha, 24.0);
        assert!((back.dropout - 0.1).abs() < 1e-7);
        assert!(back.use_rslora && back.use_dora);
        assert_eq!(back.target_modules, targets);
    }

    #[test]
    fn what_one_lora_config_cannot_say_is_refused() {
        let base = |extra: Value| {
            let mut v = json!({"peft_type": "LORA", "r": 8, "lora_alpha": 16});
            v.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            v
        };
        assert!(lora_config_from_peft(&base(json!({}))).is_ok());
        for extra in [
            json!({"rank_pattern": {"q_proj": 4}}),
            json!({"alpha_pattern": {"q_proj": 4}}),
            json!({"modules_to_save": ["lm_head"]}),
            json!({"fan_in_fan_out": true}),
            json!({"bias": "all"}),
            json!({"peft_type": "IA3"}),
            json!({"target_modules": ["q_proj", null]}),
            json!({"target_modules": {}}),
            json!({"target_modules": [" "]}),
            json!({"r": 1_u64 << 32}),
            json!({"lora_alpha": 1e100}),
            json!({"lora_dropout": -0.1}),
            json!({"lora_dropout": 1.0}),
            json!({"use_rslora": "true"}),
        ] {
            assert!(
                lora_config_from_peft(&base(extra.clone())).is_err(),
                "{extra}"
            );
        }
        // The older spelling of alpha, and `all-linear` as a bare string.
        let old = json!({"r": 4, "alpha": 8.0, "target_modules": "all-linear"});
        let cfg = lora_config_from_peft(&old).unwrap();
        assert_eq!(cfg.alpha, 8.0);
        assert!(cfg.targets_all_linear());
    }
}
