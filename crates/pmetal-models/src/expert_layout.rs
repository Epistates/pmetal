//! Expert weight layout for SSD-offloaded MoE inference.
//!
//! Defines the binary layout of packed expert weight files. Each layer's experts
//! are stored contiguously in a single file with fixed-size records, enabling
//! fast parallel `pread()` access.
//!
//! # File Format
//!
//! ```text
//! packed_experts/
//!   layout.json       — ExpertPackLayout metadata
//!   layer_00.bin      — 4-bit packed experts for layer 0
//!   layer_01.bin
//!   ...
//!   layer_59.bin
//! ```
//!
//! Within each layer file, expert `E` starts at byte offset `E * expert_size`.
//! Each expert contains gate/up/down projections with weights + scales + biases.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Quantization bit width for packed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PackedBits {
    /// Unpacked float32 elements in a direct safetensors stream.
    #[serde(skip)]
    Float32,
    /// Unpacked float16 or bfloat16 elements in a direct safetensors stream.
    #[serde(skip)]
    Float16,
    /// 8-bit affine quantization (4 values per uint32).
    Eight,
    /// 4-bit affine quantization (8 values per uint32).
    Four,
    /// 2-bit affine quantization (16 values per uint32).
    Two,
}

impl PackedBits {
    /// Bit width of each packed value.
    pub fn bit_width(self) -> u32 {
        match self {
            Self::Float32 => 32,
            Self::Float16 => 16,
            Self::Eight => 8,
            Self::Four => 4,
            Self::Two => 2,
        }
    }

    /// Values packed per uint32.
    pub fn pack_factor(self) -> usize {
        match self {
            Self::Float32 => 1,
            Self::Float16 => 2,
            Self::Eight => 4,
            Self::Four => 8,
            Self::Two => 16,
        }
    }
}

/// Expert architecture family in a packed expert directory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ExpertPackKind {
    /// Standard 3-projection SwiGLU/GeGLU experts (`gate`, `up`, `down`).
    #[default]
    Gated,
    /// Plain 2-projection MLP experts (`fc1`, `fc2`), e.g. Nemotron-H squared-ReLU.
    Plain,
}

/// A single component (weight/scales/biases) within an expert.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ExpertComponent {
    /// Byte offset from start of expert record.
    pub offset: usize,
    /// Size in bytes.
    pub size: usize,
    /// Shape of the component (e.g., `[out_dim, packed_cols]` for weights).
    pub shape: Vec<usize>,
}

/// Layout of a single expert's projections within the packed file.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ExpertRecord {
    /// Gate projection packed weights.
    pub gate_weight: ExpertComponent,
    /// Gate projection scales (bf16).
    pub gate_scales: ExpertComponent,
    /// Gate projection biases (bf16).
    pub gate_biases: ExpertComponent,
    /// Up projection packed weights.
    pub up_weight: ExpertComponent,
    /// Up projection scales (bf16).
    pub up_scales: ExpertComponent,
    /// Up projection biases (bf16).
    pub up_biases: ExpertComponent,
    /// Down projection packed weights.
    pub down_weight: ExpertComponent,
    /// Down projection scales (bf16).
    pub down_scales: ExpertComponent,
    /// Down projection biases (bf16).
    pub down_biases: ExpertComponent,
}

impl ExpertRecord {
    /// Total size of this expert record in bytes.
    pub fn total_size(&self) -> usize {
        self.down_biases.offset + self.down_biases.size
    }

    /// Compute layout for given dimensions and quantization (gated 3-projection experts).
    pub fn compute(
        hidden_dim: usize,
        intermediate_dim: usize,
        group_size: usize,
        bits: PackedBits,
    ) -> Self {
        Self::compute_for_kind(
            hidden_dim,
            intermediate_dim,
            group_size,
            bits,
            ExpertPackKind::Gated,
        )
    }

    /// Compute layout for given dimensions, quantization, and expert kind.
    pub fn compute_for_kind(
        hidden_dim: usize,
        intermediate_dim: usize,
        group_size: usize,
        bits: PackedBits,
        kind: ExpertPackKind,
    ) -> Self {
        let pf = bits.pack_factor();
        let num_groups_hidden = hidden_dim / group_size;
        let num_groups_intermediate = intermediate_dim / group_size;
        let packed_cols_hidden = hidden_dim / pf;
        let packed_cols_intermediate = intermediate_dim / pf;

        // Up/fc1: [intermediate, hidden/pf] weights + [intermediate, hidden/gs] scales/biases
        let up_w_size = intermediate_dim * packed_cols_hidden * 4; // uint32
        let up_s_size = intermediate_dim * num_groups_hidden * 2; // bf16
        let up_b_size = up_s_size;

        // Down/fc2: [hidden, intermediate/pf] weights + [hidden, intermediate/gs] scales/biases
        let down_w_size = hidden_dim * packed_cols_intermediate * 4;
        let down_s_size = hidden_dim * num_groups_intermediate * 2;
        let down_b_size = down_s_size;

        let mut offset = 0;
        let mut next = |size: usize, shape: Vec<usize>| -> ExpertComponent {
            let comp = ExpertComponent {
                offset,
                size,
                shape,
            };
            offset += size;
            comp
        };
        let empty = || ExpertComponent {
            offset: 0,
            size: 0,
            shape: Vec::new(),
        };

        let (gate_weight, gate_scales, gate_biases) = match kind {
            ExpertPackKind::Gated => (
                next(up_w_size, vec![intermediate_dim, packed_cols_hidden]),
                next(up_s_size, vec![intermediate_dim, num_groups_hidden]),
                next(up_b_size, vec![intermediate_dim, num_groups_hidden]),
            ),
            ExpertPackKind::Plain => (empty(), empty(), empty()),
        };

        ExpertRecord {
            gate_weight,
            gate_scales,
            gate_biases,
            up_weight: next(up_w_size, vec![intermediate_dim, packed_cols_hidden]),
            up_scales: next(up_s_size, vec![intermediate_dim, num_groups_hidden]),
            up_biases: next(up_b_size, vec![intermediate_dim, num_groups_hidden]),
            down_weight: next(down_w_size, vec![hidden_dim, packed_cols_intermediate]),
            down_scales: next(down_s_size, vec![hidden_dim, num_groups_intermediate]),
            down_biases: next(down_b_size, vec![hidden_dim, num_groups_intermediate]),
        }
    }
}

/// Full layout metadata for a packed expert directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ExpertPackLayout {
    /// Model name or identifier.
    pub model_name: String,
    /// Number of transformer layers with MoE.
    pub num_layers: usize,
    /// Number of routed experts per layer.
    pub num_experts: usize,
    /// Hidden dimension.
    pub hidden_dim: usize,
    /// MoE intermediate dimension.
    pub intermediate_dim: usize,
    /// Quantization group size.
    pub group_size: usize,
    /// Quantization bit width.
    pub bits: PackedBits,
    /// Byte size of each expert record within a layer file.
    pub expert_size: usize,
    /// Which layer indices have MoE (indices into transformer layers).
    pub moe_layer_indices: Vec<usize>,
    /// Expert projection layout family (`Gated` 3-proj vs `Plain` 2-proj).
    #[serde(default)]
    pub kind: ExpertPackKind,
    /// Expert record layout (same for all experts).
    pub record: ExpertRecord,
}

impl ExpertPackLayout {
    /// Compute layout from model config parameters (gated 3-projection experts).
    #[expect(clippy::too_many_arguments, reason = "one argument per config field")]
    pub fn new(
        model_name: String,
        num_layers: usize,
        num_experts: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
        group_size: usize,
        bits: PackedBits,
        moe_layer_indices: Vec<usize>,
    ) -> Self {
        Self::new_with_kind(
            model_name,
            num_layers,
            num_experts,
            hidden_dim,
            intermediate_dim,
            group_size,
            bits,
            moe_layer_indices,
            ExpertPackKind::Gated,
        )
    }

    /// Compute layout from model config parameters and expert kind.
    #[expect(clippy::too_many_arguments, reason = "one argument per config field")]
    pub fn new_with_kind(
        model_name: String,
        num_layers: usize,
        num_experts: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
        group_size: usize,
        bits: PackedBits,
        moe_layer_indices: Vec<usize>,
        kind: ExpertPackKind,
    ) -> Self {
        let record =
            ExpertRecord::compute_for_kind(hidden_dim, intermediate_dim, group_size, bits, kind);
        let expert_size = record.total_size();

        Self {
            model_name,
            num_layers,
            num_experts,
            hidden_dim,
            intermediate_dim,
            group_size,
            bits,
            expert_size,
            moe_layer_indices,
            kind,
            record,
        }
    }

    /// Get the byte offset of expert `expert_idx` within a layer file.
    pub fn expert_offset(&self, expert_idx: usize) -> usize {
        expert_idx * self.expert_size
    }

    /// Get the path to a layer's packed expert file.
    pub fn layer_file_path(&self, base_dir: &Path, layer_idx: usize) -> PathBuf {
        base_dir.join(format!("layer_{:02}.bin", layer_idx))
    }

    /// Save layout to JSON file.
    pub fn save(&self, base_dir: &Path) -> std::io::Result<()> {
        let path = base_dir.join("layout.json");
        let json = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(path, json)
    }

    /// Load layout from JSON file.
    pub fn load(base_dir: &Path) -> std::io::Result<Self> {
        let path = base_dir.join("layout.json");
        let json = std::fs::read_to_string(path)?;
        serde_json::from_str(&json).map_err(std::io::Error::other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_expert_record_qwen3_5_4bit() {
        // Qwen3.5-397B: hidden=4096, intermediate=1024, group_size=64, 4-bit
        // But actually moe_intermediate_size=256 for routed experts
        let record = ExpertRecord::compute(4096, 1024, 64, PackedBits::Four);

        // gate_weight: [1024, 4096/8] * 4 bytes = [1024, 512] * 4 = 2,097,152
        assert_eq!(record.gate_weight.size, 1024 * 512 * 4);
        // gate_scales: [1024, 4096/64] * 2 bytes = [1024, 64] * 2 = 131,072
        assert_eq!(record.gate_scales.size, 1024 * 64 * 2);

        // Verify the expected packed size for this config
        let total = record.total_size();
        assert_eq!(
            total, 7_077_888,
            "Expert size should match the packed EXPERT_SIZE"
        );
    }

    #[test]
    fn test_expert_record_2bit() {
        let record = ExpertRecord::compute(4096, 1024, 64, PackedBits::Two);

        // gate_weight: [1024, 4096/16] * 4 bytes = [1024, 256] * 4 = 1,048,576
        assert_eq!(record.gate_weight.size, 1024 * 256 * 4);

        // 2-bit should be ~44% smaller than 4-bit
        let four_bit = ExpertRecord::compute(4096, 1024, 64, PackedBits::Four);
        let ratio = record.total_size() as f64 / four_bit.total_size() as f64;
        assert!(
            ratio < 0.6,
            "2-bit should be <60% of 4-bit size, got {:.1}%",
            ratio * 100.0
        );
    }

    #[test]
    fn test_layout_serialization() {
        let layout = ExpertPackLayout::new(
            "test-model".to_string(),
            28,
            512,
            4096,
            1024,
            64,
            PackedBits::Four,
            (4..28).collect(),
        );

        let json = serde_json::to_string(&layout).unwrap();
        let recovered: ExpertPackLayout = serde_json::from_str(&json).unwrap();
        assert_eq!(recovered.num_experts, 512);
        assert_eq!(recovered.expert_size, layout.expert_size);
        assert_eq!(recovered.kind, ExpertPackKind::Gated);

        // Backwards compatibility: existing `layout.json` files without `"kind"`
        // must default to `ExpertPackKind::Gated`.
        let legacy_json = json.replace(",\"kind\":\"Gated\"", "");
        assert!(!legacy_json.contains("\"kind\""));
        let legacy: ExpertPackLayout = serde_json::from_str(&legacy_json).unwrap();
        assert_eq!(legacy.kind, ExpertPackKind::Gated);
    }

    #[test]
    fn test_expert_record_8bit_and_plain() {
        let gated8 = ExpertRecord::compute(256, 128, 64, PackedBits::Eight);
        assert_eq!(gated8.gate_weight.size, 128 * (256 / 4) * 4);
        assert_eq!(PackedBits::Eight.bit_width(), 8);
        assert_eq!(PackedBits::Eight.pack_factor(), 4);

        let plain4 =
            ExpertRecord::compute_for_kind(256, 128, 64, PackedBits::Four, ExpertPackKind::Plain);
        assert_eq!(plain4.gate_weight.size, 0);
        assert_eq!(plain4.up_weight.offset, 0);
        assert!(plain4.total_size() < gated8.total_size());
    }
}
