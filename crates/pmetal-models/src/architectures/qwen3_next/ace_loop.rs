//! ACE-Music Looped Transformer runtime for Qwen3.5 (`loop/config.json`).
//!
//! Expands a 24-layer Qwen3.5 physical backbone (`layout = [8, 8, 8]`) into
//! `16 + 8 * depth` logical layer visits (`depth` in `1..=3`), reusing the
//! core block `[8..16)` weights while giving each logical visit its own
//! attention KV and GDN Mamba cache slots.
//!
//! Before each core visit (`phys_idx == core_start`), the loop boundary applies
//! orthogonal state injection (`orthoinj`):
//!
//! ```text
//! first visit:   write = (hidden @ projection^T) * scale
//!                state = initial_state[pos_start .. pos_start + len]
//! later visits:  state = hidden
//! retained     = state * decay
//! retained    -= (dot(retained, write) / (dot(write, write) + ortho_eps)) * write
//! out          = retained + write
//! ```

use std::path::Path;

use pmetal_runtime::compat::{Array, Dtype, Exception, nn, random};
use serde::{Deserialize, Serialize};

use crate::loader::load_safetensors_file;

/// Default context capacity for the deterministic initial loop state table.
pub const ACE_LOOP_CONTEXT: i32 = 24_576;

/// Seed used by the reference `flash_loop.py` / `lm_loop.py` for `initial_state`.
const ACE_LOOP_INIT_SEED: u64 = 42;

/// Parsed `loop/config.json` from an ACE-Music LM directory.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AceLoopConfig {
    /// Physical `[prelude, core, coda]` layer counts (e.g. `[8, 8, 8]`).
    pub layout: Vec<usize>,
    /// Default number of visits through the core block (`1`, `2`, or `3`).
    #[serde(default = "default_depth")]
    pub depth: usize,
    /// Boundary injection mode (`"orthoinj"` or additive).
    #[serde(default)]
    pub injection: Option<String>,
    /// Regularizer epsilon for orthogonal projection (`orthoinj`).
    #[serde(default)]
    pub ortho_eps: Option<f32>,
}

fn default_depth() -> usize {
    2
}

impl AceLoopConfig {
    /// Read and validate `loop/config.json`.
    pub fn from_dir(loop_dir: &Path) -> Result<Self, Exception> {
        let path = loop_dir.join("config.json");
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| Exception::custom(format!("read {}: {e}", path.display())))?;
        let cfg: Self = serde_json::from_str(&raw)
            .map_err(|e| Exception::custom(format!("parse {}: {e}", path.display())))?;
        if cfg.layout.len() != 3 || cfg.layout.contains(&0) {
            return Err(Exception::custom(format!(
                "ACE loop layout must be 3 positive counts, got {:?}",
                cfg.layout
            )));
        }
        if !(1..=3).contains(&cfg.depth) {
            return Err(Exception::custom(format!(
                "ACE loop depth must be 1, 2, or 3, got {}",
                cfg.depth
            )));
        }
        if cfg.injection.as_deref() == Some("orthoinj") {
            let eps = cfg.ortho_eps.ok_or_else(|| {
                Exception::custom("ACE loop injection='orthoinj' requires ortho_eps")
            })?;
            if !eps.is_finite() || eps <= 0.0 {
                return Err(Exception::custom(format!(
                    "ACE loop ortho_eps must be finite and positive, got {eps}"
                )));
            }
        }
        Ok(cfg)
    }

    /// Physical start index of the core block.
    pub fn core_start(&self) -> usize {
        self.layout[0]
    }

    /// Number of physical layers in the core block.
    pub fn core_len(&self) -> usize {
        self.layout[1]
    }

    /// Total number of physical layers (`prelude + core + coda`).
    pub fn num_physical_layers(&self) -> usize {
        self.layout.iter().sum()
    }
}

/// One step in the logical layer execution schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogicalLayerStep {
    /// Logical layer index (`0..num_logical_layers`), used for KV/GDN cache slots and capture taps.
    pub logical_idx: usize,
    /// Physical layer index (`0..num_physical_layers`).
    pub physical_idx: usize,
    /// When `Some(visit)`, apply the loop boundary before running this layer.
    pub boundary_visit: Option<usize>,
}

/// Runtime state and constants for ACE-Music looped Qwen3.5 execution.
#[derive(Debug, Clone)]
pub struct AceLoopRuntime {
    /// Active core visit count (`1`, `2`, or `3`).
    pub depth: usize,
    /// Start index of the looped core (`8`).
    pub core_start: usize,
    /// Length of the looped core (`8`).
    pub core_len: usize,
    /// Total physical layer count (`24`).
    pub num_physical_layers: usize,
    /// Optional epsilon for orthogonal injection (`1e-6`).
    pub ortho_eps: Option<f32>,
    /// Learned write projection `[hidden, hidden]` in bf16.
    pub projection: Array,
    /// Learned step scale `softplus(dt_bias)` `[hidden]` in bf16.
    pub scale: Array,
    /// Learned state decay `exp(-softplus(dt_bias) * exp(log_a))` `[hidden]` in bf16.
    pub decay: Array,
    /// Per-position initial core state `[context, hidden]` in bf16.
    pub initial_state: Array,
}

impl AceLoopRuntime {
    /// Load loop configuration and weights from a `loop/` directory.
    pub fn load(
        loop_dir: &Path,
        hidden_size: i32,
        depth_override: Option<usize>,
    ) -> Result<Self, Exception> {
        let cfg = AceLoopConfig::from_dir(loop_dir)?;
        let depth = depth_override.unwrap_or(cfg.depth);
        if !(1..=3).contains(&depth) {
            return Err(Exception::custom(format!(
                "ACE loop depth must be 1, 2, or 3, got {depth}"
            )));
        }

        let weights_path = loop_dir.join("weights.safetensors");
        let weights = load_safetensors_file(&weights_path)
            .map_err(|e| Exception::custom(format!("load {}: {e}", weights_path.display())))?;

        let projection = weights
            .get("projection.weight")
            .ok_or_else(|| Exception::custom("loop weights missing `projection.weight`"))?
            .as_dtype(Dtype::Bfloat16.as_i32());
        let dt_bias = weights
            .get("dt_bias")
            .ok_or_else(|| Exception::custom("loop weights missing `dt_bias`"))?
            .as_dtype(Dtype::Float32.as_i32());
        let log_a = weights
            .get("log_a")
            .ok_or_else(|| Exception::custom("loop weights missing `log_a`"))?
            .as_dtype(Dtype::Float32.as_i32());

        if projection.shape() != [hidden_size, hidden_size]
            || dt_bias.shape() != [hidden_size]
            || log_a.shape() != [hidden_size]
        {
            return Err(Exception::custom(format!(
                "loop weight shapes mismatch for hidden_size={hidden_size}: projection={:?}, dt_bias={:?}, log_a={:?}",
                projection.shape(),
                dt_bias.shape(),
                log_a.shape()
            )));
        }

        let step = nn::softplus(&dt_bias);
        let scale = step.as_dtype(Dtype::Bfloat16.as_i32());
        let decay = Array::from_f32(-1.0)
            .multiply(&step)
            .multiply(&log_a.exp())
            .exp()
            .as_dtype(Dtype::Bfloat16.as_i32());

        let init_path = loop_dir.join("initial_state.safetensors");
        let initial_state = if init_path.is_file() {
            let table = load_safetensors_file(&init_path)
                .map_err(|e| Exception::custom(format!("load {}: {e}", init_path.display())))?;
            table
                .get("initial_state")
                .ok_or_else(|| {
                    Exception::custom("initial_state.safetensors missing `initial_state`")
                })?
                .as_dtype(Dtype::Bfloat16.as_i32())
        } else {
            let key = random::key(ACE_LOOP_INIT_SEED);
            let raw = random::normal_keyed(
                &[ACE_LOOP_CONTEXT, hidden_size],
                Dtype::Bfloat16,
                Some(&key),
            );
            let inv_sqrt = Array::from_f32((hidden_size as f32).sqrt().recip())
                .as_dtype(Dtype::Bfloat16.as_i32());
            raw.multiply(&inv_sqrt)
        };

        projection.eval();
        scale.eval();
        decay.eval();
        initial_state.eval();

        let ortho_eps = if cfg.injection.as_deref() == Some("orthoinj") {
            cfg.ortho_eps
        } else {
            None
        };

        Ok(Self {
            depth,
            core_start: cfg.core_start(),
            core_len: cfg.core_len(),
            num_physical_layers: cfg.num_physical_layers(),
            ortho_eps,
            projection,
            scale,
            decay,
            initial_state,
        })
    }

    /// Total logical layer count (`16 + 8 * depth`).
    pub fn num_logical_layers(&self) -> usize {
        self.num_physical_layers + (self.depth - 1) * self.core_len
    }

    /// Map every logical visit to its physical layer and optional boundary step.
    pub fn schedule(&self) -> Vec<LogicalLayerStep> {
        let mut steps = Vec::with_capacity(self.num_logical_layers());
        let mut logical_idx = 0;

        for physical_idx in 0..self.core_start {
            steps.push(LogicalLayerStep {
                logical_idx,
                physical_idx,
                boundary_visit: None,
            });
            logical_idx += 1;
        }
        let core_end = self.core_start + self.core_len;
        for visit in 0..self.depth {
            for physical_idx in self.core_start..core_end {
                steps.push(LogicalLayerStep {
                    logical_idx,
                    physical_idx,
                    boundary_visit: (physical_idx == self.core_start).then_some(visit),
                });
                logical_idx += 1;
            }
        }
        for physical_idx in core_end..self.num_physical_layers {
            steps.push(LogicalLayerStep {
                logical_idx,
                physical_idx,
                boundary_visit: None,
            });
            logical_idx += 1;
        }
        steps
    }

    /// Apply the loop boundary before core visit `visit` (`0..depth`).
    pub fn apply_boundary(
        &self,
        visit: usize,
        hidden: &Array,
        pos_start: i32,
        write_buf: &mut Option<Array>,
    ) -> Result<Array, Exception> {
        let seq_len = hidden.dim(1);
        let hidden_size = hidden.dim(2);

        let state = if visit == 0 {
            let write = hidden.matmul(&self.projection.t()).multiply(&self.scale);
            *write_buf = Some(write);

            let max_ctx = self.initial_state.dim(0);
            if pos_start < 0 || pos_start + seq_len > max_ctx {
                return Err(Exception::custom(format!(
                    "ACE loop initial_state slice [{pos_start}..{}] exceeds context capacity {max_ctx}",
                    pos_start + seq_len
                )));
            }
            self.initial_state
                .slice(&[pos_start, 0], &[pos_start + seq_len, hidden_size])
                .reshape(&[1, seq_len, hidden_size])
        } else {
            hidden.clone()
        };

        let write = write_buf.as_ref().ok_or_else(|| {
            Exception::custom("ACE loop boundary missing write state from visit 0")
        })?;
        let mut retained = state.multiply(&self.decay);
        if let Some(eps) = self.ortho_eps {
            let value = retained.as_dtype(Dtype::Float32.as_i32());
            let anchor = write.as_dtype(Dtype::Float32.as_i32());
            let dot = value.multiply(&anchor).sum_axis(-1, true);
            let norm = anchor
                .multiply(&anchor)
                .sum_axis(-1, true)
                .add(&Array::from_f32(eps));
            retained = value
                .subtract(&dot.divide(&norm).multiply(&anchor))
                .as_dtype(retained.dtype().as_i32());
        }
        Ok(retained.add(write))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_expands_core_across_depths() {
        let rt = AceLoopRuntime {
            depth: 2,
            core_start: 8,
            core_len: 8,
            num_physical_layers: 24,
            ortho_eps: Some(1e-6),
            projection: Array::ones(&[4, 4], Dtype::Bfloat16),
            scale: Array::ones(&[4], Dtype::Bfloat16),
            decay: Array::ones(&[4], Dtype::Bfloat16),
            initial_state: Array::zeros(&[16, 4], Dtype::Bfloat16),
        };
        assert_eq!(rt.num_logical_layers(), 32);
        let sched = rt.schedule();
        assert_eq!(sched.len(), 32);
        assert_eq!(sched[8].physical_idx, 8);
        assert_eq!(sched[8].boundary_visit, Some(0));
        assert_eq!(sched[16].physical_idx, 8);
        assert_eq!(sched[16].boundary_visit, Some(1));
        assert_eq!(sched[24].physical_idx, 16);
        assert_eq!(sched[24].boundary_visit, None);
    }

    #[test]
    fn orthoinj_removes_component_parallel_to_write() {
        let rt = AceLoopRuntime {
            depth: 2,
            core_start: 0,
            core_len: 1,
            num_physical_layers: 1,
            ortho_eps: Some(1e-12),
            projection: Array::from_f32_slice(&[1.0, 0.0, 0.0, 0.0], &[2, 2])
                .as_dtype(Dtype::Bfloat16.as_i32()),
            scale: Array::ones(&[2], Dtype::Bfloat16),
            decay: Array::ones(&[2], Dtype::Bfloat16),
            initial_state: Array::from_f32_slice(&[3.0, 4.0, 0.0, 0.0], &[2, 2])
                .as_dtype(Dtype::Bfloat16.as_i32()),
        };
        let hidden =
            Array::from_f32_slice(&[2.0, 5.0], &[1, 1, 2]).as_dtype(Dtype::Bfloat16.as_i32());
        let mut write = None;
        let out = rt.apply_boundary(0, &hidden, 0, &mut write).unwrap();
        out.eval();
        let vals = out.as_dtype(Dtype::Float32.as_i32()).to_f32_vec(2).unwrap();
        // write = [2, 0]; initial = [3, 4]; orthogonal residual of [3, 4] wrt [2, 0] is [0, 4]
        // out = [0, 4] + [2, 0] = [2, 4]
        assert!((vals[0] - 2.0).abs() < 0.05, "got {:?}", vals);
        assert!((vals[1] - 4.0).abs() < 0.05, "got {:?}", vals);
    }
}
