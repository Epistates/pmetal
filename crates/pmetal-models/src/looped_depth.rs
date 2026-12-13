//! Recurrent / Looped Depth execution for hybrid transformers (`Qwen4Exp`).
//!
//! Loops a contiguous middle block of decoder layers (`start_layer..=end_layer`)
//! for `max_passes` iterations per forward pass while keeping base weights frozen.
//! Each repeat pass receives its own virtual KV and Mamba/Indexer cache slots so
//! recurrent passes never alias or overwrite pass-0 states.
//!
//! Supports three modes:
//! 1. **Pure recurrence (`T = 2` or `T = 3`)**: re-enters the core block with
//!    optional `residual_blend` (`(1 - blend) * h_in + blend * h_out`), zero extra
//!    parameters.
//! 2. **Sidecar bridge adapter (~23 MB)**: loads optional cross-pass residual
//!    gates / low-rank mixers from a `.safetensors` checkpoint (`ckpt_final.safetensors`
//!    or `adapter_model.safetensors`).
//! 3. **Adaptive Fast Gear**: on single-token decode (`L == 1`), computes the
//!    zero-parameter 4-stream Hyper-Connection pairwise unit-residual syndrome at
//!    the end of each pass and exits early when `syndrome < adaptive_threshold`.

use std::path::{Path, PathBuf};

use pmetal_runtime::compat::{Array, Dtype, Exception, nn};
use serde::{Deserialize, Serialize};

/// Configuration for recurrent / looped-depth layer execution.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoopedDepthConfig {
    /// First layer index in the looped block (inclusive, 0-based).
    pub start_layer: usize,
    /// Last layer index in the looped block (inclusive, 0-based).
    pub end_layer: usize,
    /// Total passes through `start_layer..=end_layer` (`1` = standard single pass).
    pub max_passes: usize,
    /// Optional 4-stream Hyper-Connection syndrome threshold for adaptive early
    /// exit on single-token decode (`L == 1`). When `None`, always runs `max_passes`.
    pub adaptive_threshold: Option<f32>,
    /// Re-entry blend factor applied when no learned sidecar gate is loaded:
    /// `h_next = (1.0 - residual_blend) * h_entry + residual_blend * h_out`.
    /// Default `1.0` (direct recurrent state carry).
    pub residual_blend: f32,
    /// Whether repeat passes (`pass > 0`) re-evaluate PLE n-gram layers inside
    /// the looped block. Default `false` (PLE injects once on pass 0).
    pub run_ple_on_repeat: bool,
    /// Optional path to a sidecar looped-depth adapter directory or `.safetensors` file.
    pub adapter_path: Option<PathBuf>,
}

impl Default for LoopedDepthConfig {
    fn default() -> Self {
        Self {
            start_layer: 12,
            end_layer: 27,
            max_passes: 2,
            adaptive_threshold: None,
            residual_blend: 1.0,
            run_ple_on_repeat: false,
            adapter_path: None,
        }
    }
}

/// JSON metadata format used by community looped-depth adapter packs (`ckpt_final.json` / `loop_config.json`).
#[derive(Debug, Deserialize)]
struct SidecarLoopJson {
    #[serde(alias = "start_layer")]
    loop_core_start: Option<usize>,
    #[serde(alias = "end_layer")]
    loop_core_end: Option<usize>,
    loop_core_end_inclusive: Option<usize>,
    #[serde(alias = "num_passes", alias = "T")]
    max_passes: Option<usize>,
    #[serde(alias = "fast_gear_threshold")]
    adaptive_threshold: Option<f32>,
    residual_blend: Option<f32>,
    run_ple_on_repeat: Option<bool>,
}

impl LoopedDepthConfig {
    /// Parse a CLI `--loop-layers` specification:
    /// - `"start-end:passes"` (e.g. `"12-27:2"`)
    /// - `"start-end:passes@threshold"` (e.g. `"12-27:3@0.15"`)
    /// - a filesystem path to a sidecar JSON config, `.safetensors`, or adapter directory.
    pub fn parse_cli_spec(spec: &str) -> Result<Self, Exception> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(Exception::custom("--loop-layers cannot be empty"));
        }

        let candidate_path = Path::new(trimmed);
        if candidate_path.exists() {
            return Self::from_adapter_path(candidate_path);
        }

        let (range_and_passes, threshold) = match trimmed.split_once('@') {
            Some((lhs, rhs)) => {
                let t: f32 = rhs.parse().map_err(|_| {
                    Exception::custom(format!(
                        "invalid adaptive threshold {rhs:?} in --loop-layers {trimmed:?}"
                    ))
                })?;
                if !t.is_finite() || t <= 0.0 {
                    return Err(Exception::custom(format!(
                        "adaptive threshold must be finite and > 0, got {t}"
                    )));
                }
                (lhs, Some(t))
            }
            None => (trimmed, None),
        };

        let (range_str, passes_str) = range_and_passes.split_once(':').ok_or_else(|| {
            Exception::custom(format!(
                "invalid --loop-layers {trimmed:?}; expected 'start-end:passes[@threshold]' or an adapter path"
            ))
        })?;
        let (start_str, end_str) = range_str.split_once('-').ok_or_else(|| {
            Exception::custom(format!(
                "invalid layer range {range_str:?} in --loop-layers; expected 'start-end'"
            ))
        })?;

        let start_layer: usize = start_str.parse().map_err(|_| {
            Exception::custom(format!(
                "invalid start layer {start_str:?} in --loop-layers"
            ))
        })?;
        let end_layer: usize = end_str.parse().map_err(|_| {
            Exception::custom(format!("invalid end layer {end_str:?} in --loop-layers"))
        })?;
        let max_passes: usize = passes_str.parse().map_err(|_| {
            Exception::custom(format!(
                "invalid pass count {passes_str:?} in --loop-layers"
            ))
        })?;

        if max_passes == 0 {
            return Err(Exception::custom("--loop-layers pass count must be >= 1"));
        }
        if end_layer < start_layer {
            return Err(Exception::custom(format!(
                "--loop-layers end_layer ({end_layer}) must be >= start_layer ({start_layer})"
            )));
        }

        Ok(Self {
            start_layer,
            end_layer,
            max_passes,
            adaptive_threshold: threshold,
            residual_blend: 1.0,
            run_ple_on_repeat: false,
            adapter_path: None,
        })
    }

    /// Load a looped-depth configuration from a sidecar directory, JSON file, or `.safetensors` file.
    pub fn from_adapter_path(path: &Path) -> Result<Self, Exception> {
        let mut cfg = Self::default();
        let (dir, json_path, weights_path) = if path.is_dir() {
            let json = [
                "ckpt_final.json",
                "loop_config.json",
                "adapter_config.json",
                "config.json",
            ]
            .into_iter()
            .map(|name| path.join(name))
            .find(|p| p.exists());
            let weights = [
                "ckpt_final.safetensors",
                "adapter_model.safetensors",
                "model.safetensors",
            ]
            .into_iter()
            .map(|name| path.join(name))
            .find(|p| p.exists());
            (path.to_path_buf(), json, weights)
        } else if path.extension().and_then(|e| e.to_str()) == Some("json") {
            let parent = path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            let weights = ["ckpt_final.safetensors", "adapter_model.safetensors"]
                .into_iter()
                .map(|name| parent.join(name))
                .find(|p| p.exists());
            (parent, Some(path.to_path_buf()), weights)
        } else {
            let parent = path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            let stem_json = path.with_extension("json");
            let json = if stem_json.exists() {
                Some(stem_json)
            } else {
                ["ckpt_final.json", "loop_config.json"]
                    .into_iter()
                    .map(|name| parent.join(name))
                    .find(|p| p.exists())
            };
            (parent, json, Some(path.to_path_buf()))
        };

        if let Some(json_file) = json_path {
            let raw = std::fs::read_to_string(&json_file).map_err(|e| {
                Exception::custom(format!("read loop config {}: {e}", json_file.display()))
            })?;
            let meta: SidecarLoopJson = serde_json::from_str(&raw).map_err(|e| {
                Exception::custom(format!("parse loop config {}: {e}", json_file.display()))
            })?;
            if let Some(s) = meta.loop_core_start {
                cfg.start_layer = s;
            }
            if let Some(end_inc) = meta.loop_core_end_inclusive {
                cfg.end_layer = end_inc;
            } else if let Some(end_exc) = meta.loop_core_end {
                cfg.end_layer = end_exc.saturating_sub(1);
            }
            if let Some(p) = meta.max_passes {
                cfg.max_passes = p.max(1);
            }
            if let Some(t) = meta.adaptive_threshold {
                cfg.adaptive_threshold = Some(t);
            }
            if let Some(blend) = meta.residual_blend {
                cfg.residual_blend = blend;
            }
            if let Some(ple) = meta.run_ple_on_repeat {
                cfg.run_ple_on_repeat = ple;
            }
        }
        cfg.adapter_path = weights_path.or(Some(dir));
        Ok(cfg)
    }

    /// Validate layer bounds against `num_layers`.
    pub fn validate(&self, num_layers: usize) -> Result<(), Exception> {
        if self.max_passes == 0 {
            return Err(Exception::custom(
                "LoopedDepthConfig::max_passes must be >= 1",
            ));
        }
        if num_layers == 0 {
            return Err(Exception::custom("model has 0 layers"));
        }
        if self.start_layer >= num_layers || self.end_layer >= num_layers {
            return Err(Exception::custom(format!(
                "looped depth range {}..={} out of bounds for {num_layers}-layer model",
                self.start_layer, self.end_layer
            )));
        }
        if self.end_layer < self.start_layer {
            return Err(Exception::custom(format!(
                "looped depth end_layer ({}) < start_layer ({})",
                self.end_layer, self.start_layer
            )));
        }
        if let Some(t) = self.adaptive_threshold {
            if !t.is_finite() || t <= 0.0 {
                return Err(Exception::custom(format!(
                    "looped depth adaptive_threshold must be finite and > 0, got {t}"
                )));
            }
        }
        Ok(())
    }

    /// Number of layers in the looped core (`end_layer - start_layer + 1`).
    pub fn span(&self) -> usize {
        self.end_layer - self.start_layer + 1
    }

    /// Additional virtual cache slots needed beyond the base layers.
    pub fn extra_slots(&self) -> usize {
        self.max_passes.saturating_sub(1) * self.span()
    }

    /// Total KV cache layer count (`num_layers + extra_slots()`).
    pub fn total_kv_layers(&self, num_layers: usize) -> usize {
        num_layers + self.extra_slots()
    }

    /// KV cache slot for `layer_idx` during `pass` (`0`-indexed).
    pub fn kv_slot(&self, layer_idx: usize, pass: usize, num_layers: usize) -> usize {
        if pass == 0 || layer_idx < self.start_layer || layer_idx > self.end_layer {
            layer_idx
        } else {
            num_layers + (pass - 1) * self.span() + (layer_idx - self.start_layer)
        }
    }

    /// Mamba/Indexer cache slot for `layer_idx` during `pass` (`0`-indexed).
    pub fn mamba_slot(&self, layer_idx: usize, pass: usize, base_entries: usize) -> usize {
        if pass == 0 || layer_idx < self.start_layer || layer_idx > self.end_layer {
            layer_idx
        } else {
            base_entries + (pass - 1) * self.span() + (layer_idx - self.start_layer)
        }
    }
}

/// Optional learned cross-pass bridge loaded from a sidecar `.safetensors` adapter.
#[derive(Debug, Clone)]
pub struct LoopedDepthBridge {
    /// Per-pass residual gates (indexed by `pass - 1`, broadcastable over `[1, 1, hc*H]` or scalar).
    pub gates: Vec<Option<Array>>,
    /// Optional low-rank cross-pass mixers `(down, up)` indexed by `pass - 1`.
    pub mixers: Vec<Option<(Array, Array)>>,
}

impl LoopedDepthBridge {
    /// Attempt to load bridge weights from `path` (directory or `.safetensors`).
    /// Returns `Ok(None)` if `path` is a directory with no safetensors file (pure recurrence).
    pub fn load_optional(path: &Path, extra_passes: usize) -> Result<Option<Self>, Exception> {
        let file_path = if path.is_dir() {
            let found = [
                "ckpt_final.safetensors",
                "adapter_model.safetensors",
                "model.safetensors",
            ]
            .into_iter()
            .map(|name| path.join(name))
            .find(|p| p.exists());
            match found {
                Some(p) => p,
                None => return Ok(None),
            }
        } else if path.extension().and_then(|e| e.to_str()) == Some("safetensors") && path.exists()
        {
            path.to_path_buf()
        } else {
            return Ok(None);
        };

        let tensors = crate::load_safetensors_file(&file_path).map_err(|e| {
            Exception::custom(format!("load loop bridge {}: {e}", file_path.display()))
        })?;
        if tensors.is_empty() {
            return Ok(None);
        }

        let mut gates = vec![None; extra_passes];
        let mut mixers = vec![None; extra_passes];

        for pass_offset in 0..extra_passes {
            let pass_num = pass_offset + 1;
            let gate_candidates = [
                format!("pass_{pass_num}.gate"),
                format!("loop_gates.{pass_offset}"),
                format!("bridge.{pass_offset}.gate"),
                "loop_gate".to_string(),
            ];
            for k in &gate_candidates {
                if let Some(g) = tensors.get(k) {
                    gates[pass_offset] = Some(g.clone());
                    break;
                }
            }

            let down_candidates = [
                format!("pass_{pass_num}.down.weight"),
                format!("bridge.{pass_offset}.down.weight"),
                "bridge.down.weight".to_string(),
            ];
            let up_candidates = [
                format!("pass_{pass_num}.up.weight"),
                format!("bridge.{pass_offset}.up.weight"),
                "bridge.up.weight".to_string(),
            ];
            let down = down_candidates.iter().find_map(|k| tensors.get(k));
            let up = up_candidates.iter().find_map(|k| tensors.get(k));
            if let (Some(d), Some(u)) = (down, up) {
                mixers[pass_offset] = Some((d.clone(), u.clone()));
            }
        }

        Ok(Some(Self { gates, mixers }))
    }

    /// Transform `h_out` before re-entering the looped core for `pass` (`pass >= 1`).
    pub fn apply(&self, pass: usize, h_entry: &Array, h_out: &Array, fallback_blend: f32) -> Array {
        let idx = pass.saturating_sub(1);
        let mut state = h_out.clone();
        if let Some(Some((down, up))) = self.mixers.get(idx) {
            let mixed = nn::silu(&state.matmul(&down.t())).matmul(&up.t());
            state = state.add(&mixed);
        }
        if let Some(Some(gate)) = self.gates.get(idx) {
            let g = nn::sigmoid(&gate.as_dtype(state.dtype().as_i32()));
            let one_minus = Array::scalar_like(1.0, &g).subtract(&g);
            return h_entry.multiply(&one_minus).add(&state.multiply(&g));
        }
        blend_streams(h_entry, &state, fallback_blend)
    }
}

/// Blend `h_entry` and `h_out` by `blend` (`1.0` returns `h_out` unchanged).
pub fn blend_streams(h_entry: &Array, h_out: &Array, blend: f32) -> Array {
    if (blend - 1.0).abs() < 1e-6 {
        return h_out.clone();
    }
    let alpha = Array::scalar_like(blend, h_out);
    let one_minus = Array::scalar_like(1.0 - blend, h_out);
    h_entry.multiply(&one_minus).add(&h_out.multiply(&alpha))
}

/// Compute the zero-parameter 4-stream Hyper-Connection pairwise unit-residual
/// syndrome on the last token of `streams` (`[B, L, hc_count * hidden_size]`).
///
/// L2-normalizes each stream vector along `hidden_size` in f32 and returns the
/// mean pairwise L2 distance across all `hc_count * (hc_count - 1) / 2` pairs.
/// Lower values indicate stream convergence (simpler tokens can exit early).
pub fn hc_stream_syndrome(streams: &Array, hc_count: i32, hidden_size: i32) -> f32 {
    if hc_count <= 1 || hidden_size <= 0 || streams.ndim() != 3 {
        return f32::INFINITY;
    }
    let (b, l) = (streams.dim(0), streams.dim(1));
    if b == 0 || l == 0 {
        return f32::INFINITY;
    }
    let last = streams
        .slice(&[0, l - 1, 0], &[1, l, hc_count * hidden_size])
        .reshape(&[hc_count, hidden_size])
        .cast(Dtype::Float32);
    let norm = last
        .multiply(&last)
        .sum_axis(-1, true)
        .add_scalar(1e-12)
        .sqrt();
    let unit = last.divide(&norm);
    unit.eval();
    let data = unit.as_slice::<f32>();
    let hc = hc_count as usize;
    let h = hidden_size as usize;
    let mut sum_dist = 0.0f32;
    let mut pairs = 0usize;
    for i in 0..hc {
        let a = &data[i * h..(i + 1) * h];
        for j in (i + 1)..hc {
            let b_slice = &data[j * h..(j + 1) * h];
            let sq: f32 = a
                .iter()
                .zip(b_slice.iter())
                .map(|(&x, &y)| {
                    let d = x - y;
                    d * d
                })
                .sum();
            sum_dist += sq.sqrt();
            pairs += 1;
        }
    }
    if pairs == 0 {
        f32::INFINITY
    } else {
        sum_dist / pairs as f32
    }
}

/// Runtime looped-depth state attached to `Qwen4ExpModel`.
#[derive(Debug, Clone)]
pub struct LoopedDepthRuntime {
    pub config: LoopedDepthConfig,
    pub bridge: Option<LoopedDepthBridge>,
}

impl LoopedDepthRuntime {
    /// Validate `config` for a `num_layers` model and load any optional sidecar bridge.
    pub fn from_config(config: LoopedDepthConfig, num_layers: usize) -> Result<Self, Exception> {
        config.validate(num_layers)?;
        let bridge = match &config.adapter_path {
            Some(path) => {
                LoopedDepthBridge::load_optional(path, config.max_passes.saturating_sub(1))?
            }
            None => None,
        };
        Ok(Self { config, bridge })
    }

    /// Prepare re-entry hidden streams for `pass` (`>= 1`).
    pub fn prepare_next_pass(&self, pass: usize, h_entry: &Array, h_out: &Array) -> Array {
        match &self.bridge {
            Some(bridge) => bridge.apply(pass, h_entry, h_out, self.config.residual_blend),
            None => blend_streams(h_entry, h_out, self.config.residual_blend),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cli_spec_fixed_and_adaptive() {
        let fixed = LoopedDepthConfig::parse_cli_spec("12-27:2").unwrap();
        assert_eq!(fixed.start_layer, 12);
        assert_eq!(fixed.end_layer, 27);
        assert_eq!(fixed.max_passes, 2);
        assert_eq!(fixed.adaptive_threshold, None);

        let adaptive = LoopedDepthConfig::parse_cli_spec("12-27:3@0.15").unwrap();
        assert_eq!(adaptive.start_layer, 12);
        assert_eq!(adaptive.end_layer, 27);
        assert_eq!(adaptive.max_passes, 3);
        assert_eq!(adaptive.adaptive_threshold, Some(0.15));

        assert!(LoopedDepthConfig::parse_cli_spec("12-27:0").is_err());
        assert!(LoopedDepthConfig::parse_cli_spec("27-12:2").is_err());
        assert!(LoopedDepthConfig::parse_cli_spec("12-27:2@-0.1").is_err());
    }

    #[test]
    fn virtual_slot_mapping_keeps_passes_disjoint() {
        let cfg = LoopedDepthConfig {
            start_layer: 12,
            end_layer: 27,
            max_passes: 3,
            ..Default::default()
        };
        cfg.validate(40).unwrap();
        assert_eq!(cfg.span(), 16);
        assert_eq!(cfg.extra_slots(), 32);
        assert_eq!(cfg.total_kv_layers(40), 72);

        // Pass 0 uses native layer index.
        assert_eq!(cfg.kv_slot(12, 0, 40), 12);
        assert_eq!(cfg.kv_slot(27, 0, 40), 27);
        // Pass 1 maps 12..=27 -> 40..=55.
        assert_eq!(cfg.kv_slot(12, 1, 40), 40);
        assert_eq!(cfg.kv_slot(27, 1, 40), 55);
        // Pass 2 maps 12..=27 -> 56..=71.
        assert_eq!(cfg.kv_slot(12, 2, 40), 56);
        assert_eq!(cfg.kv_slot(27, 2, 40), 71);

        // Mamba slots follow the same offset from base_entries.
        assert_eq!(cfg.mamba_slot(12, 0, 44), 12);
        assert_eq!(cfg.mamba_slot(12, 1, 44), 44);
        assert_eq!(cfg.mamba_slot(27, 2, 44), 75);
    }

    #[test]
    fn adapter_json_loads_exclusive_end_boundary() {
        let dir = tempfile::tempdir().unwrap();
        let json_path = dir.path().join("ckpt_final.json");
        std::fs::write(
            &json_path,
            r#"{"loop_core_start": 12, "loop_core_end": 28, "max_passes": 3, "fast_gear_threshold": 0.25}"#,
        )
        .unwrap();
        let cfg = LoopedDepthConfig::parse_cli_spec(dir.path().to_str().unwrap()).unwrap();
        assert_eq!(cfg.start_layer, 12);
        assert_eq!(cfg.end_layer, 27);
        assert_eq!(cfg.max_passes, 3);
        assert_eq!(cfg.adaptive_threshold, Some(0.25));
    }

    #[test]
    fn syndrome_is_zero_for_identical_streams_and_positive_for_divergent() {
        let identical =
            Array::from_f32_slice(&[1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0], &[1, 1, 8]);
        let s_same = hc_stream_syndrome(&identical, 4, 2);
        assert!(
            s_same < 1e-5,
            "identical streams should have ~0 syndrome, got {s_same}"
        );

        let divergent =
            Array::from_f32_slice(&[1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0], &[1, 1, 8]);
        let s_diff = hc_stream_syndrome(&divergent, 4, 2);
        assert!(
            s_diff > 1.0,
            "orthogonal/opposite streams should have large syndrome, got {s_diff}"
        );
    }
}
