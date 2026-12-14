//! Expert weight packing tool for SSD-offloaded MoE inference.
//!
//! Reads safetensors model files and writes per-layer packed expert binary files
//! for use with the expert offloading system.  Each layer produces a single
//! `layer_XX.bin` file where expert `E` starts at byte `E * expert_size`, and a
//! `layout.json` describes the binary layout for the reader.
//!
//! Supports both pre-quantized models (safetensors already contains `.scales`
//! and `.biases` alongside `.weight`) and full-precision models where
//! affine per-group quantization is performed on the fly.
//!
//! # Usage
//!
//! ```text
//! pmetal pack-experts --model <path> --output <dir> [--bits 4]
//! ```

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::expert_layout::{ExpertComponent, ExpertPackKind, ExpertPackLayout, PackedBits};
use anyhow::{Context, Result, bail};

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExpertTensorLayout {
    SplitPerExpert {
        layer_prefix: String,
        sub_prefix: String,
    },
    SplitW1W2W3PerExpert {
        layer_prefix: String,
        sub_prefix: String,
    },
    SplitPlainPerExpert {
        layer_prefix: String,
    },
    StackedSwitchMlp {
        layer_prefix: String,
        sub_prefix: String,
    },
    StackedPlainSwitchMlp {
        layer_prefix: String,
    },
    FusedPlain {
        layer_prefix: String,
    },
    FusedGateUp {
        layer_prefix: String,
        gate_up_suffix: String,
        down_suffix: String,
        transposed: bool,
        interleaved: bool,
    },
}

impl ExpertTensorLayout {
    fn kind(&self) -> ExpertPackKind {
        match self {
            Self::SplitPlainPerExpert { .. }
            | Self::StackedPlainSwitchMlp { .. }
            | Self::FusedPlain { .. } => ExpertPackKind::Plain,
            _ => ExpertPackKind::Gated,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProjectionKind {
    Gate,
    Up,
    Down,
}

impl ProjectionKind {
    fn w_name(self) -> &'static str {
        match self {
            Self::Gate => "w1",
            Self::Up => "w3",
            Self::Down => "w2",
        }
    }

    fn split_name(self) -> &'static str {
        match self {
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
        }
    }

    fn plain_split_name(self) -> &'static str {
        match self {
            Self::Up => "up_proj",
            Self::Down => "down_proj",
            Self::Gate => "gate_proj",
        }
    }

    fn plain_stacked_name(self) -> &'static str {
        match self {
            Self::Up => "fc1",
            Self::Down => "fc2",
            Self::Gate => "gate_proj",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ComponentField {
    Weight,
    Scales,
    Biases,
}

impl ComponentField {
    fn suffix(self) -> &'static str {
        match self {
            Self::Weight => "weight",
            Self::Scales => "scales",
            Self::Biases => "biases",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorSliceSpec {
    expert_idx: usize,
    row_offset: usize,
    row_count: usize,
    col_offset: usize,
    col_count: usize,
    transpose: bool,
    interleave_phase: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorSource {
    key: String,
    slice: Option<TensorSliceSpec>,
}

struct ShardReader {
    file: fs::File,
    data_offset: u64,
    tensors: HashMap<String, safetensors::tensor::TensorInfo>,
}

struct MatrixDataView {
    dtype: safetensors::Dtype,
    rows: usize,
    cols: usize,
    data: Vec<u8>,
}

impl ShardReader {
    fn open(path: &Path) -> Result<Self> {
        let mut file =
            fs::File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
        let mut header_len_bytes = [0u8; 8];
        file.read_exact(&mut header_len_bytes).with_context(|| {
            format!("Failed to read safetensors header from {}", path.display())
        })?;
        let header_len_u64 = u64::from_le_bytes(header_len_bytes);
        const MAX_SAFETENSORS_HEADER_BYTES: u64 = 128 * 1024 * 1024;
        if header_len_u64 > MAX_SAFETENSORS_HEADER_BYTES {
            bail!(
                "Safetensors header in {} is {} bytes, exceeding safety limit ({} bytes)",
                path.display(),
                header_len_u64,
                MAX_SAFETENSORS_HEADER_BYTES
            );
        }
        let header_len = header_len_u64 as usize;

        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes).with_context(|| {
            format!(
                "Failed to read safetensors JSON header from {}",
                path.display()
            )
        })?;
        // `Metadata` is the header type the `safetensors` crate itself parses
        // (with its `__metadata__` entry and tensor table), so the header's
        // shape is the crate's, not a copy of it here. `read_metadata` wants
        // the whole file mapped; a shard of this size is read by seeks.
        let metadata: safetensors::tensor::Metadata = serde_json::from_slice(&header_bytes)
            .with_context(|| {
                format!(
                    "Failed to parse safetensors JSON header from {}",
                    path.display()
                )
            })?;

        Ok(Self {
            file,
            data_offset: 8 + header_len as u64,
            tensors: metadata
                .tensors()
                .into_iter()
                .map(|(name, info)| (name, info.clone()))
                .collect(),
        })
    }

    fn read_matrix_data(&mut self, source: &TensorSource) -> Result<Option<MatrixDataView>> {
        let info = match self.tensors.get(&source.key) {
            Some(info) => info.clone(),
            None => return Ok(None),
        };

        match &source.slice {
            None => {
                if info.shape.len() != 2 {
                    bail!(
                        "Expected 2-D tensor for `{}`, got shape {:?}",
                        source.key,
                        info.shape
                    );
                }

                let start = self
                    .data_offset
                    .checked_add(info.data_offsets.0 as u64)
                    .ok_or_else(|| anyhow::anyhow!("Tensor `{}` offset overflow", source.key))?;
                let len = info
                    .data_offsets
                    .1
                    .checked_sub(info.data_offsets.0)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Tensor `{}` has inverted safetensors offsets {:?}",
                            source.key,
                            info.data_offsets
                        )
                    })?;
                let mut data = vec![0u8; len];
                self.file.seek(std::io::SeekFrom::Start(start))?;
                self.file.read_exact(&mut data)?;

                Ok(Some(MatrixDataView {
                    dtype: info.dtype,
                    rows: info.shape[0],
                    cols: info.shape[1],
                    data,
                }))
            }
            Some(slice) => {
                if info.shape.len() != 3 {
                    bail!(
                        "Expected 3-D fused expert tensor for `{}`, got shape {:?}",
                        source.key,
                        info.shape
                    );
                }

                let num_experts = info.shape[0];
                let rows = info.shape[1];
                let cols = info.shape[2];
                if slice.expert_idx >= num_experts {
                    bail!(
                        "Expert index {} out of range for `{}` with {num_experts} experts",
                        slice.expert_idx,
                        source.key
                    );
                }
                let row_end = slice.row_offset + slice.row_count;
                let col_end = if slice.col_count == 0 {
                    cols
                } else {
                    slice.col_offset + slice.col_count
                };
                if row_end > rows || col_end > cols {
                    bail!(
                        "Slice rows {}..{row_end}, cols {}..{col_end} out of range for `{}` with shape {:?}",
                        slice.row_offset,
                        slice.col_offset,
                        source.key,
                        info.shape
                    );
                }

                let bytes_per_elem = dtype_nbytes(info.dtype)?;
                let col_count = col_end - slice.col_offset;
                let start_elem = ((slice.expert_idx * rows) + slice.row_offset) * cols;
                let span_elems = slice.row_count * cols;
                let start = self.data_offset
                    + info.data_offsets.0 as u64
                    + (start_elem * bytes_per_elem) as u64;
                let mut raw = vec![0u8; span_elems * bytes_per_elem];
                self.file.seek(std::io::SeekFrom::Start(start))?;
                self.file.read_exact(&mut raw)?;

                let (out_rows, out_cols, data) = if let Some(phase) = slice.interleave_phase {
                    // Interleaved rows (e.g. Inkling 2 `w13_weight` `[E, 2*I, K]`):
                    // take rows matching `r % 2 == phase`.
                    let picked_rows = slice.row_count / 2;
                    let mut out = Vec::with_capacity(picked_rows * col_count * bytes_per_elem);
                    for r in (phase..slice.row_count).step_by(2) {
                        let off = (r * cols + slice.col_offset) * bytes_per_elem;
                        out.extend_from_slice(&raw[off..off + col_count * bytes_per_elem]);
                    }
                    (picked_rows, col_count, out)
                } else if slice.transpose {
                    // Transposed layout (e.g. Llama 4 `[E, H, 2I]` / `[E, I, H]`):
                    // read [row_count, col_count] and transpose to [col_count, row_count].
                    let mut out = vec![0u8; slice.row_count * col_count * bytes_per_elem];
                    for r in 0..slice.row_count {
                        for c in 0..col_count {
                            let src_off = (r * cols + slice.col_offset + c) * bytes_per_elem;
                            let dst_off = (c * slice.row_count + r) * bytes_per_elem;
                            out[dst_off..dst_off + bytes_per_elem]
                                .copy_from_slice(&raw[src_off..src_off + bytes_per_elem]);
                        }
                    }
                    (col_count, slice.row_count, out)
                } else if slice.col_offset == 0 && col_count == cols {
                    (slice.row_count, cols, raw)
                } else {
                    let mut out = Vec::with_capacity(slice.row_count * col_count * bytes_per_elem);
                    for r in 0..slice.row_count {
                        let off = (r * cols + slice.col_offset) * bytes_per_elem;
                        out.extend_from_slice(&raw[off..off + col_count * bytes_per_elem]);
                    }
                    (slice.row_count, col_count, out)
                };

                Ok(Some(MatrixDataView {
                    dtype: info.dtype,
                    rows: out_rows,
                    cols: out_cols,
                    data,
                }))
            }
        }
    }
}

impl ExpertTensorLayout {
    fn detect_from_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<Self> {
        let names: Vec<&str> = names.into_iter().collect();
        const PREFIXES: &[&str] = &[
            "model.language_model.layers",
            "language_model.model.layers",
            "model.llm.layers",
            "backbone.layers",
            "model.layers",
            "layers",
        ];

        for &prefix in PREFIXES {
            let dot_prefix = format!("{prefix}.");
            if names
                .iter()
                .any(|n| n.starts_with(&dot_prefix) && n.ends_with(".mlp.experts.w13_weight"))
            {
                return Ok(Self::FusedGateUp {
                    layer_prefix: prefix.to_string(),
                    gate_up_suffix: ".mlp.experts.w13_weight".to_string(),
                    down_suffix: ".mlp.experts.w2_weight".to_string(),
                    transposed: false,
                    interleaved: true,
                });
            }
            if names.iter().any(|n| {
                n.starts_with(&dot_prefix) && n.ends_with(".feed_forward.experts.gate_up_proj")
            }) {
                return Ok(Self::FusedGateUp {
                    layer_prefix: prefix.to_string(),
                    gate_up_suffix: ".feed_forward.experts.gate_up_proj".to_string(),
                    down_suffix: ".feed_forward.experts.down_proj".to_string(),
                    transposed: true,
                    interleaved: false,
                });
            }
            if names.iter().any(|n| {
                n.starts_with(&dot_prefix) && n.ends_with(".block_sparse_moe.input_linear.weight")
            }) {
                return Ok(Self::FusedGateUp {
                    layer_prefix: prefix.to_string(),
                    gate_up_suffix: ".block_sparse_moe.input_linear.weight".to_string(),
                    down_suffix: ".block_sparse_moe.output_linear.weight".to_string(),
                    transposed: false,
                    interleaved: false,
                });
            }
            if names
                .iter()
                .any(|n| n.starts_with(&dot_prefix) && n.ends_with(".mlp.experts.gate_up_proj"))
            {
                return Ok(Self::FusedGateUp {
                    layer_prefix: prefix.to_string(),
                    gate_up_suffix: ".mlp.experts.gate_up_proj".to_string(),
                    down_suffix: ".mlp.experts.down_proj".to_string(),
                    transposed: false,
                    interleaved: false,
                });
            }
            if names
                .iter()
                .any(|n| n.starts_with(&dot_prefix) && n.ends_with(".experts.gate_up_proj"))
            {
                return Ok(Self::FusedGateUp {
                    layer_prefix: prefix.to_string(),
                    gate_up_suffix: ".experts.gate_up_proj".to_string(),
                    down_suffix: ".experts.down_proj".to_string(),
                    transposed: false,
                    interleaved: false,
                });
            }
            if names
                .iter()
                .any(|n| n.starts_with(&dot_prefix) && n.ends_with(".mixer.experts.up_proj"))
            {
                return Ok(Self::FusedPlain {
                    layer_prefix: prefix.to_string(),
                });
            }
            for sub in [
                ".mlp.switch_mlp.",
                ".experts.switch_glu.",
                ".block_sparse_moe.switch_mlp.",
                ".feed_forward.switch_mlp.",
            ] {
                if names.iter().any(|n| {
                    n.starts_with(&dot_prefix)
                        && n.contains(sub)
                        && n.ends_with(".gate_proj.weight")
                }) {
                    return Ok(Self::StackedSwitchMlp {
                        layer_prefix: prefix.to_string(),
                        sub_prefix: sub.to_string(),
                    });
                }
            }
            if names
                .iter()
                .any(|n| n.starts_with(&dot_prefix) && n.ends_with(".mixer.switch_mlp.fc1.weight"))
            {
                return Ok(Self::StackedPlainSwitchMlp {
                    layer_prefix: prefix.to_string(),
                });
            }
            if names.iter().any(|n| {
                n.starts_with(&dot_prefix)
                    && n.contains(".mixer.experts.")
                    && n.ends_with(".up_proj.weight")
            }) {
                return Ok(Self::SplitPlainPerExpert {
                    layer_prefix: prefix.to_string(),
                });
            }
            for sub in [".mlp.experts.", ".feed_forward.experts.", ".experts."] {
                if names.iter().any(|n| {
                    n.starts_with(&dot_prefix)
                        && n.contains(sub)
                        && n.ends_with(".gate_proj.weight")
                }) {
                    return Ok(Self::SplitPerExpert {
                        layer_prefix: prefix.to_string(),
                        sub_prefix: sub.to_string(),
                    });
                }
            }
            let block_sparse_sub = ".block_sparse_moe.experts.";
            if names.iter().any(|n| {
                n.starts_with(&dot_prefix)
                    && n.contains(block_sparse_sub)
                    && n.ends_with(".w1.weight")
            }) {
                return Ok(Self::SplitW1W2W3PerExpert {
                    layer_prefix: prefix.to_string(),
                    sub_prefix: block_sparse_sub.to_string(),
                });
            }
        }

        bail!("Could not detect expert tensor layout from checkpoint tensor names")
    }

    fn layer_prefix(&self) -> &str {
        match self {
            Self::SplitPerExpert { layer_prefix, .. }
            | Self::SplitW1W2W3PerExpert { layer_prefix, .. }
            | Self::SplitPlainPerExpert { layer_prefix }
            | Self::StackedSwitchMlp { layer_prefix, .. }
            | Self::StackedPlainSwitchMlp { layer_prefix }
            | Self::FusedPlain { layer_prefix }
            | Self::FusedGateUp { layer_prefix, .. } => layer_prefix,
        }
    }

    fn matches_layer_tensor(&self, rest_after_layer_idx: &str) -> bool {
        match self {
            Self::SplitPerExpert { sub_prefix, .. } => {
                rest_after_layer_idx.starts_with(sub_prefix)
                    && rest_after_layer_idx.ends_with(".up_proj.weight")
            }
            Self::SplitW1W2W3PerExpert { sub_prefix, .. } => {
                rest_after_layer_idx.starts_with(sub_prefix)
                    && rest_after_layer_idx.ends_with(".w3.weight")
            }
            Self::SplitPlainPerExpert { .. } => {
                rest_after_layer_idx.starts_with(".mixer.experts.")
                    && rest_after_layer_idx.ends_with(".up_proj.weight")
            }
            Self::StackedSwitchMlp { sub_prefix, .. } => {
                rest_after_layer_idx == format!("{sub_prefix}up_proj.weight")
            }
            Self::StackedPlainSwitchMlp { .. } => {
                rest_after_layer_idx == ".mixer.switch_mlp.fc1.weight"
            }
            Self::FusedPlain { .. } => rest_after_layer_idx == ".mixer.experts.up_proj",
            Self::FusedGateUp { gate_up_suffix, .. } => rest_after_layer_idx == gate_up_suffix,
        }
    }

    fn detect_moe_layers<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> Vec<usize> {
        let dot_prefix = format!("{}.", self.layer_prefix());
        let mut layers = BTreeSet::new();
        for name in names {
            if let Some(after) = name.strip_prefix(&dot_prefix) {
                if let Some((idx_str, rest)) = after.split_once('.') {
                    if let Ok(idx) = idx_str.parse::<usize>() {
                        let rest_with_dot = format!(".{rest}");
                        if self.matches_layer_tensor(&rest_with_dot) {
                            layers.insert(idx);
                        }
                    }
                }
            }
        }
        layers.into_iter().collect()
    }

    fn describe(&self) -> &'static str {
        match self {
            Self::SplitPerExpert { .. } => "split-per-expert",
            Self::SplitW1W2W3PerExpert { .. } => "split-w1w2w3-per-expert",
            Self::SplitPlainPerExpert { .. } => "split-plain-per-expert",
            Self::StackedSwitchMlp { .. } => "stacked-switch-mlp",
            Self::StackedPlainSwitchMlp { .. } => "stacked-plain-switch-mlp",
            Self::FusedPlain { .. } => "fused-plain",
            Self::FusedGateUp {
                transposed: true, ..
            } => "fused-gate-up-transposed",
            Self::FusedGateUp {
                interleaved: true, ..
            } => "fused-gate-up-interleaved",
            Self::FusedGateUp { .. } => "fused-gate-up",
        }
    }

    fn resolve_source(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        projection: ProjectionKind,
        field: ComponentField,
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> TensorSource {
        match self {
            Self::SplitPerExpert {
                layer_prefix,
                sub_prefix,
            } => TensorSource {
                key: format!(
                    "{layer_prefix}.{layer_idx}{sub_prefix}{expert_idx}.{}.{}",
                    projection.split_name(),
                    field.suffix()
                ),
                slice: None,
            },
            Self::SplitW1W2W3PerExpert {
                layer_prefix,
                sub_prefix,
            } => TensorSource {
                key: format!(
                    "{layer_prefix}.{layer_idx}{sub_prefix}{expert_idx}.{}.{}",
                    projection.w_name(),
                    field.suffix()
                ),
                slice: None,
            },
            Self::SplitPlainPerExpert { layer_prefix } => TensorSource {
                key: format!(
                    "{layer_prefix}.{layer_idx}.mixer.experts.{expert_idx}.{}.{}",
                    projection.plain_split_name(),
                    field.suffix()
                ),
                slice: None,
            },
            Self::StackedSwitchMlp {
                layer_prefix,
                sub_prefix,
            } => TensorSource {
                key: format!(
                    "{layer_prefix}.{layer_idx}{sub_prefix}{}.{}",
                    projection.split_name(),
                    field.suffix()
                ),
                slice: Some(TensorSliceSpec {
                    expert_idx,
                    row_offset: 0,
                    row_count: match projection {
                        ProjectionKind::Gate | ProjectionKind::Up => intermediate_dim,
                        ProjectionKind::Down => hidden_dim,
                    },
                    col_offset: 0,
                    col_count: 0,
                    transpose: false,
                    interleave_phase: None,
                }),
            },
            Self::StackedPlainSwitchMlp { layer_prefix } => TensorSource {
                key: format!(
                    "{layer_prefix}.{layer_idx}.mixer.switch_mlp.{}.{}",
                    projection.plain_stacked_name(),
                    field.suffix()
                ),
                slice: Some(TensorSliceSpec {
                    expert_idx,
                    row_offset: 0,
                    row_count: match projection {
                        ProjectionKind::Up => intermediate_dim,
                        ProjectionKind::Down | ProjectionKind::Gate => hidden_dim,
                    },
                    col_offset: 0,
                    col_count: 0,
                    transpose: false,
                    interleave_phase: None,
                }),
            },
            Self::FusedPlain { layer_prefix } => {
                let base = format!("{layer_prefix}.{layer_idx}.mixer.experts");
                match projection {
                    ProjectionKind::Up | ProjectionKind::Gate => TensorSource {
                        key: format!("{base}.up_proj"),
                        slice: Some(TensorSliceSpec {
                            expert_idx,
                            row_offset: 0,
                            row_count: intermediate_dim,
                            col_offset: 0,
                            col_count: hidden_dim,
                            transpose: false,
                            interleave_phase: None,
                        }),
                    },
                    ProjectionKind::Down => TensorSource {
                        key: format!("{base}.down_proj"),
                        slice: Some(TensorSliceSpec {
                            expert_idx,
                            row_offset: 0,
                            row_count: hidden_dim,
                            col_offset: 0,
                            col_count: intermediate_dim,
                            transpose: false,
                            interleave_phase: None,
                        }),
                    },
                }
            }
            Self::FusedGateUp {
                layer_prefix,
                gate_up_suffix,
                down_suffix,
                transposed: false,
                interleaved: false,
            } => {
                let prefix = format!("{layer_prefix}.{layer_idx}");
                match projection {
                    ProjectionKind::Gate => TensorSource {
                        key: format!("{prefix}{gate_up_suffix}"),
                        slice: Some(TensorSliceSpec {
                            expert_idx,
                            row_offset: 0,
                            row_count: intermediate_dim,
                            col_offset: 0,
                            col_count: hidden_dim,
                            transpose: false,
                            interleave_phase: None,
                        }),
                    },
                    ProjectionKind::Up => TensorSource {
                        key: format!("{prefix}{gate_up_suffix}"),
                        slice: Some(TensorSliceSpec {
                            expert_idx,
                            row_offset: intermediate_dim,
                            row_count: intermediate_dim,
                            col_offset: 0,
                            col_count: hidden_dim,
                            transpose: false,
                            interleave_phase: None,
                        }),
                    },
                    ProjectionKind::Down => TensorSource {
                        key: format!("{prefix}{down_suffix}"),
                        slice: Some(TensorSliceSpec {
                            expert_idx,
                            row_offset: 0,
                            row_count: hidden_dim,
                            col_offset: 0,
                            col_count: intermediate_dim,
                            transpose: false,
                            interleave_phase: None,
                        }),
                    },
                }
            }
            Self::FusedGateUp {
                layer_prefix,
                gate_up_suffix,
                down_suffix,
                transposed: true,
                interleaved: false,
            } => {
                // Llama 4 checkpoints store `[E, H, 2I]` and `[E, I, H]`.
                let prefix = format!("{layer_prefix}.{layer_idx}");
                match projection {
                    ProjectionKind::Gate => TensorSource {
                        key: format!("{prefix}{gate_up_suffix}"),
                        slice: Some(TensorSliceSpec {
                            expert_idx,
                            row_offset: 0,
                            row_count: hidden_dim,
                            col_offset: 0,
                            col_count: intermediate_dim,
                            transpose: true,
                            interleave_phase: None,
                        }),
                    },
                    ProjectionKind::Up => TensorSource {
                        key: format!("{prefix}{gate_up_suffix}"),
                        slice: Some(TensorSliceSpec {
                            expert_idx,
                            row_offset: 0,
                            row_count: hidden_dim,
                            col_offset: intermediate_dim,
                            col_count: intermediate_dim,
                            transpose: true,
                            interleave_phase: None,
                        }),
                    },
                    ProjectionKind::Down => TensorSource {
                        key: format!("{prefix}{down_suffix}"),
                        slice: Some(TensorSliceSpec {
                            expert_idx,
                            row_offset: 0,
                            row_count: intermediate_dim,
                            col_offset: 0,
                            col_count: hidden_dim,
                            transpose: true,
                            interleave_phase: None,
                        }),
                    },
                }
            }
            Self::FusedGateUp {
                layer_prefix,
                gate_up_suffix,
                down_suffix,
                interleaved: true,
                ..
            } => {
                // Inkling 2 checkpoints interleave `[gate_0, up_0, gate_1, up_1, ...]` along axis 1.
                let prefix = format!("{layer_prefix}.{layer_idx}");
                match projection {
                    ProjectionKind::Gate => TensorSource {
                        key: format!("{prefix}{gate_up_suffix}"),
                        slice: Some(TensorSliceSpec {
                            expert_idx,
                            row_offset: 0,
                            row_count: intermediate_dim * 2,
                            col_offset: 0,
                            col_count: hidden_dim,
                            transpose: false,
                            interleave_phase: Some(0),
                        }),
                    },
                    ProjectionKind::Up => TensorSource {
                        key: format!("{prefix}{gate_up_suffix}"),
                        slice: Some(TensorSliceSpec {
                            expert_idx,
                            row_offset: 0,
                            row_count: intermediate_dim * 2,
                            col_offset: 0,
                            col_count: hidden_dim,
                            transpose: false,
                            interleave_phase: Some(1),
                        }),
                    },
                    ProjectionKind::Down => TensorSource {
                        key: format!("{prefix}{down_suffix}"),
                        slice: Some(TensorSliceSpec {
                            expert_idx,
                            row_offset: 0,
                            row_count: hidden_dim,
                            col_offset: 0,
                            col_count: intermediate_dim,
                            transpose: false,
                            interleave_phase: None,
                        }),
                    },
                }
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────

/// Pack expert weights from a safetensors model directory into per-layer binary
/// files suitable for fast parallel `pread()` access during SSD-offloaded
/// MoE inference.
///
/// # Arguments
///
/// * `model_dir` – HuggingFace model directory containing `config.json` and
///   one or more `.safetensors` files (or an index JSON).
/// * `output_dir` – Destination directory; created if it does not exist.
/// * `bits` – Target bit width for weight quantization (`2`, `4`, or `8`).
///   Defaults to `4` when `None`. Full-precision models (and affine quantized
///   checkpoints whose bit width differs from `bits`) are quantized on the fly.
///
/// # Errors
///
/// Returns an error if the model directory cannot be read, if required config
/// keys are missing, if any tensor size mismatches the expected layout, or if
/// the final file-size verification fails.
pub fn pack_experts(model_dir: &Path, output_dir: &Path, bits: Option<u8>) -> Result<()> {
    let bits = match bits.unwrap_or(4) {
        8 => PackedBits::Eight,
        4 => PackedBits::Four,
        2 => PackedBits::Two,
        b => bail!("unsupported bit width: {b} (must be 2, 4, or 8)"),
    };

    // ── 1. Read config.json & discover tensors ───────────────────────────────
    let config_text =
        fs::read_to_string(model_dir.join("config.json")).context("Failed to read config.json")?;
    let config: serde_json::Value =
        serde_json::from_str(&config_text).context("Failed to parse config.json")?;

    // Some VLM checkpoints wrap model config under `text_config`.
    let mc = config.get("text_config").unwrap_or(&config);

    let num_layers = field_usize(mc, "num_hidden_layers")?;
    let hidden_size = field_usize(mc, "hidden_size")?;
    // Latent MoE (e.g. Nemotron-H) projects inputs to `moe_latent_size` before the experts.
    let hidden_dim = mc
        .get("moe_latent_size")
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0)
        .map(|v| v as usize)
        .unwrap_or(hidden_size);
    let num_experts = field_usize_any(
        mc,
        &["num_experts", "n_routed_experts", "num_local_experts"],
    )?;
    let intermediate = field_usize_any(mc, &["moe_intermediate_size", "intermediate_size"])?;

    let index_path = model_dir.join("model.safetensors.index.json");
    let shard_map: HashMap<String, String> = if index_path.exists() {
        pmetal_core::safetensors_index::ShardIndex::read(&index_path)
            .context("Failed to read index.json")?
            .weight_map
            .into_iter()
            .collect()
    } else {
        HashMap::new()
    };

    let tensor_names = collect_tensor_names(&shard_map, model_dir)?;
    let tensor_layout =
        ExpertTensorLayout::detect_from_names(tensor_names.iter().map(String::as_str))?;

    // Actual MoE layer indices from the checkpoint's tensor names first; fall
    // back to config schedule only if detection yields nothing.
    let mut moe_layers = tensor_layout.detect_moe_layers(tensor_names.iter().map(String::as_str));
    if moe_layers.is_empty() {
        let step = mc
            .get("decoder_sparse_step")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let first_dense = mc
            .get("first_k_dense_replace")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let mlp_only: Vec<usize> = mc
            .get("mlp_only_layers")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64().map(|i| i as usize))
                    .collect()
            })
            .unwrap_or_default();
        moe_layers = (first_dense..num_layers)
            .filter(|&l| (step == 1 || (l + 1) % step == 0) && !mlp_only.contains(&l))
            .collect();
    }

    if moe_layers.is_empty() {
        bail!(
            "No MoE layers found — check config.json fields \
             (num_experts / n_routed_experts / num_local_experts) and checkpoint tensors"
        );
    }

    // ── 2. Probe source quantization format (if pre-quantized) ───────────────
    let mut shard_readers: HashMap<String, ShardReader> = HashMap::new();
    let probe_source = tensor_layout.resolve_source(
        moe_layers[0],
        0,
        ProjectionKind::Up,
        ComponentField::Weight,
        hidden_dim,
        intermediate,
    );
    let probe_scales_source = tensor_layout.resolve_source(
        moe_layers[0],
        0,
        ProjectionKind::Up,
        ComponentField::Scales,
        hidden_dim,
        intermediate,
    );
    let has_scales_tensor = tensor_names.iter().any(|n| n == &probe_scales_source.key);
    let source_quant = if has_scales_tensor {
        let weight_sn = resolve_shard(&probe_source.key, &shard_map, model_dir)
            .ok_or_else(|| anyhow::anyhow!("Missing source tensor `{}`", probe_source.key))?;
        let w_info = {
            let reader = ensure_shard_reader(&weight_sn, model_dir, &mut shard_readers)?;
            reader
                .tensors
                .get(&probe_source.key)
                .cloned()
                .ok_or_else(|| {
                    anyhow::anyhow!("Missing tensor `{}` in {weight_sn}", probe_source.key)
                })?
        };
        if w_info.dtype == safetensors::Dtype::U8 {
            bail!(
                "Pre-quantized U8 (NVFP4/MXFP8) expert tensor `{}` cannot be repacked; \
                 pack from a BF16/F16/F32 or MLX affine checkpoint",
                probe_source.key
            );
        }
        if w_info.dtype == safetensors::Dtype::U32 {
            let packed_cols = *w_info
                .shape
                .last()
                .ok_or_else(|| anyhow::anyhow!("Invalid shape for `{}`", probe_source.key))?;
            let scales_sn = resolve_shard(&probe_scales_source.key, &shard_map, model_dir)
                .ok_or_else(|| {
                    anyhow::anyhow!("Missing scales tensor `{}`", probe_scales_source.key)
                })?;
            let s_info = {
                let reader = ensure_shard_reader(&scales_sn, model_dir, &mut shard_readers)?;
                reader
                    .tensors
                    .get(&probe_scales_source.key)
                    .cloned()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Missing scales tensor `{}` in {scales_sn}",
                            probe_scales_source.key
                        )
                    })?
            };
            let scale_cols = *s_info.shape.last().ok_or_else(|| {
                anyhow::anyhow!("Invalid scales shape for `{}`", probe_scales_source.key)
            })?;
            let src_pf = hidden_dim / packed_cols.max(1);
            let src_bits = match src_pf {
                4 => 8u32,
                8 => 4u32,
                16 => 2u32,
                other => bail!(
                    "Unsupported source pack factor {other} in `{}` (hidden={hidden_dim}, packed_cols={packed_cols})",
                    probe_source.key
                ),
            };
            let src_group_size = hidden_dim / scale_cols.max(1);
            Some((src_bits, src_group_size))
        } else {
            None
        }
    } else {
        None
    };

    let config_group_size = [
        config.get("quantization"),
        mc.get("quantization"),
        config.get("quantization_config"),
        mc.get("quantization_config"),
    ]
    .into_iter()
    .flatten()
    .find_map(|q| q.get("group_size").and_then(|v| v.as_u64()))
    .map(|v| v as usize);

    let group_size = if let Some((_, src_gs)) = source_quant {
        src_gs
    } else if let Some(gs) = config_group_size {
        gs
    } else if hidden_dim % 64 == 0 && intermediate % 64 == 0 {
        64
    } else {
        32
    };

    if source_quant.is_some()
        && !matches!(
            tensor_layout,
            ExpertTensorLayout::SplitPerExpert { .. }
                | ExpertTensorLayout::SplitPlainPerExpert { .. }
                | ExpertTensorLayout::StackedSwitchMlp { .. }
                | ExpertTensorLayout::StackedPlainSwitchMlp { .. }
        )
    {
        bail!(
            "Pre-quantized `{}` expert layout is not supported for repacking; \
             pack from BF16/F16/F32 or MLX switch_mlp/split weights",
            tensor_layout.describe()
        );
    }

    let kind = tensor_layout.kind();
    let model_name = model_dir
        .file_name()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    let layout = ExpertPackLayout::new_with_kind(
        model_name,
        num_layers,
        num_experts,
        hidden_dim,
        intermediate,
        group_size,
        bits,
        moe_layers.clone(),
        kind,
    );

    tracing::info!(
        model = %layout.model_name,
        kind = ?kind,
        tensor_layout = tensor_layout.describe(),
        moe_layers = moe_layers.len(),
        num_layers,
        num_experts,
        hidden_dim,
        intermediate,
        group_size,
        bits = bits.bit_width(),
        expert_mb = layout.expert_size as f64 / 1e6,
        layer_gb = (layout.expert_size * num_experts) as f64 / 1e9,
        "Expert pack layout"
    );

    fs::create_dir_all(output_dir).context("Failed to create output directory")?;

    // ── 3. Pack each MoE layer ────────────────────────────────────────────────
    let record = &layout.record;
    let gated_components: &[(ProjectionKind, ComponentField, &ExpertComponent)] = &[
        (
            ProjectionKind::Gate,
            ComponentField::Weight,
            &record.gate_weight,
        ),
        (
            ProjectionKind::Gate,
            ComponentField::Scales,
            &record.gate_scales,
        ),
        (
            ProjectionKind::Gate,
            ComponentField::Biases,
            &record.gate_biases,
        ),
        (
            ProjectionKind::Up,
            ComponentField::Weight,
            &record.up_weight,
        ),
        (
            ProjectionKind::Up,
            ComponentField::Scales,
            &record.up_scales,
        ),
        (
            ProjectionKind::Up,
            ComponentField::Biases,
            &record.up_biases,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Weight,
            &record.down_weight,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Scales,
            &record.down_scales,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Biases,
            &record.down_biases,
        ),
    ];
    let plain_components: &[(ProjectionKind, ComponentField, &ExpertComponent)] = &[
        (
            ProjectionKind::Up,
            ComponentField::Weight,
            &record.up_weight,
        ),
        (
            ProjectionKind::Up,
            ComponentField::Scales,
            &record.up_scales,
        ),
        (
            ProjectionKind::Up,
            ComponentField::Biases,
            &record.up_biases,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Weight,
            &record.down_weight,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Scales,
            &record.down_scales,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Biases,
            &record.down_biases,
        ),
    ];
    let components = match kind {
        ExpertPackKind::Gated => gated_components,
        ExpertPackKind::Plain => plain_components,
    };

    let total = moe_layers.len();
    for (progress, &layer_idx) in moe_layers.iter().enumerate() {
        tracing::info!(
            progress = progress + 1,
            total,
            layer_idx,
            "Packing expert layer"
        );

        let layer_path = layout.layer_file_path(output_dir, layer_idx);
        let mut layer_file = fs::File::create(&layer_path)
            .with_context(|| format!("Cannot create {}", layer_path.display()))?;
        let total_layer_bytes = layout.expert_size * num_experts;
        layer_file
            .set_len(total_layer_bytes as u64)
            .with_context(|| format!("set_len failed for {}", layer_path.display()))?;

        for expert_idx in 0..num_experts {
            let expert_base = layout.expert_offset(expert_idx);

            for (projection, field, component) in components {
                let source = tensor_layout.resolve_source(
                    layer_idx,
                    expert_idx,
                    *projection,
                    *field,
                    hidden_dim,
                    intermediate,
                );
                let file_offset = (expert_base + component.offset) as u64;

                if let Some((src_bits, src_gs)) = source_quant {
                    if src_bits == bits.bit_width() && src_gs == group_size {
                        let Some(sn) = resolve_shard(&source.key, &shard_map, model_dir) else {
                            if *field == ComponentField::Biases {
                                write_zeros(&mut layer_file, file_offset, component.size)?;
                                continue;
                            }
                            bail!(
                                "Missing source tensor `{}` for layer {layer_idx} expert {expert_idx}",
                                source.key
                            );
                        };
                        let reader = ensure_shard_reader(&sn, model_dir, &mut shard_readers)?;
                        copy_prequantized_component(
                            &mut layer_file,
                            reader,
                            &source,
                            *field,
                            component,
                            file_offset,
                        )?;
                    } else if *field == ComponentField::Weight {
                        // Cross-bit repacking (e.g. 4-bit MLX -> 8-bit or 2-bit SSD pack):
                        // dequantize affine source and quantize to target bit width.
                        let scales_source = tensor_layout.resolve_source(
                            layer_idx,
                            expert_idx,
                            *projection,
                            ComponentField::Scales,
                            hidden_dim,
                            intermediate,
                        );
                        let biases_source = tensor_layout.resolve_source(
                            layer_idx,
                            expert_idx,
                            *projection,
                            ComponentField::Biases,
                            hidden_dim,
                            intermediate,
                        );
                        let (w_view, s_view, b_view) = {
                            let w_sn = resolve_shard(&source.key, &shard_map, model_dir)
                                .ok_or_else(|| anyhow::anyhow!("Missing `{}`", source.key))?;
                            let w_v = ensure_shard_reader(&w_sn, model_dir, &mut shard_readers)?
                                .read_matrix_data(&source)?
                                .ok_or_else(|| anyhow::anyhow!("Missing `{}`", source.key))?;
                            let s_sn = resolve_shard(&scales_source.key, &shard_map, model_dir)
                                .ok_or_else(|| {
                                    anyhow::anyhow!("Missing `{}`", scales_source.key)
                                })?;
                            let s_v = ensure_shard_reader(&s_sn, model_dir, &mut shard_readers)?
                                .read_matrix_data(&scales_source)?
                                .ok_or_else(|| {
                                    anyhow::anyhow!("Missing `{}`", scales_source.key)
                                })?;
                            let b_v = match resolve_shard(&biases_source.key, &shard_map, model_dir)
                            {
                                Some(b_sn) => {
                                    ensure_shard_reader(&b_sn, model_dir, &mut shard_readers)?
                                        .read_matrix_data(&biases_source)?
                                }
                                None => None,
                            };
                            (w_v, s_v, b_v)
                        };
                        let (out_dim, in_dim, weights_f32) = decode_affine_to_f32(
                            &w_view,
                            &s_view,
                            b_view.as_ref(),
                            &source.key,
                            src_bits,
                            src_gs,
                        )?;
                        quantize_and_write_f32(
                            &mut layer_file,
                            &weights_f32,
                            out_dim,
                            in_dim,
                            &source.key,
                            component,
                            file_offset,
                            bits,
                            group_size,
                        )?;
                    }
                    continue;
                }

                if *field == ComponentField::Weight {
                    let Some(sn) = resolve_shard(&source.key, &shard_map, model_dir) else {
                        bail!(
                            "Missing source tensor `{}` for layer {layer_idx} expert {expert_idx} \
                             ({projection:?}/{field:?})",
                            source.key
                        );
                    };
                    let reader = ensure_shard_reader(&sn, model_dir, &mut shard_readers)?;
                    quantize_and_write_source(
                        &mut layer_file,
                        reader,
                        &source,
                        component,
                        file_offset,
                        bits,
                        group_size,
                    )?;
                }
            }
        }

        layer_file
            .flush()
            .with_context(|| format!("Flush failed for {}", layer_path.display()))?;
    }

    tracing::info!(total, "Packed all MoE layers");

    layout
        .save(output_dir)
        .context("Failed to save layout.json")?;
    tracing::info!(path = %output_dir.join("layout.json").display(), "Wrote expert pack layout");

    verify_output(&layout, output_dir)?;
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Component write helpers
// ─────────────────────────────────────────────────────────────────────────────

fn ensure_shard_reader<'a>(
    sn: &str,
    model_dir: &Path,
    shard_readers: &'a mut HashMap<String, ShardReader>,
) -> Result<&'a mut ShardReader> {
    const MAX_OPEN_SHARDS: usize = 64;
    if !shard_readers.contains_key(sn) {
        if shard_readers.len() >= MAX_OPEN_SHARDS
            && let Some(evict) = shard_readers.keys().next().cloned()
        {
            shard_readers.remove(&evict);
        }
        let sn_path = Path::new(sn);
        if sn_path.is_absolute()
            || sn_path.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            })
        {
            bail!(
                "Unsafe shard path `{sn}` in safetensors index escapes {}",
                model_dir.display()
            );
        }
        let shard_path = model_dir.join(sn_path);
        let reader = ShardReader::open(&shard_path)?;
        shard_readers.insert(sn.to_string(), reader);
    }
    Ok(shard_readers
        .get_mut(sn)
        .expect("shard just inserted into cache"))
}

/// Copy raw pre-quantized tensor bytes (verbatim for `U32` weights / `BF16` scales & biases,
/// converting `F16` scales/biases to `BF16` as needed).
fn copy_prequantized_component(
    file: &mut fs::File,
    shard_reader: &mut ShardReader,
    source: &TensorSource,
    field: ComponentField,
    component: &ExpertComponent,
    file_offset: u64,
) -> Result<()> {
    if let Some(ref slice) = source.slice
        && (slice.transpose || slice.interleave_phase.is_some())
    {
        bail!(
            "Pre-quantized transposed/interleaved expert slices are not supported for `{}`",
            source.key
        );
    }

    match shard_reader.read_matrix_data(source)? {
        Some(view) => {
            let data = if matches!(field, ComponentField::Scales | ComponentField::Biases)
                && view.dtype == safetensors::Dtype::F16
            {
                let bf16: Vec<u16> = view
                    .data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32_to_bf16(f16_to_f32(u16::from_le_bytes(*b))))
                    .collect();
                u16_slice_to_bytes(&bf16)
            } else {
                view.data
            };
            if data.len() != component.size {
                bail!(
                    "Size mismatch for `{}`: layout expects {} bytes, tensor has {} bytes",
                    source.key,
                    component.size,
                    data.len()
                );
            }
            file.seek(std::io::SeekFrom::Start(file_offset))?;
            file.write_all(&data)?;
        }
        None => {
            write_zeros(file, file_offset, component.size)?;
        }
    }

    Ok(())
}

fn decode_scalar_slice_to_f32(
    dtype: safetensors::Dtype,
    raw: &[u8],
    key: &str,
) -> Result<Vec<f32>> {
    use safetensors::Dtype;
    match dtype {
        Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()),
        Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
            .collect()),
        Dtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect()),
        dt => bail!("Unsupported dtype {dt:?} for tensor `{key}`"),
    }
}

fn decode_affine_to_f32(
    weight: &MatrixDataView,
    scales: &MatrixDataView,
    biases: Option<&MatrixDataView>,
    key: &str,
    bits: u32,
    group_size: usize,
) -> Result<(usize, usize, Vec<f32>)> {
    if weight.dtype != safetensors::Dtype::U32 {
        bail!(
            "Expected U32 packed weight for `{key}`, got {:?}",
            weight.dtype
        );
    }
    let pf = 32 / bits as usize;
    let out_dim = weight.rows;
    let packed_cols = weight.cols;
    let in_dim = packed_cols * pf;
    let n_groups = in_dim.div_ceil(group_size);
    let mask = (1u32 << bits) - 1;

    let words: Vec<u32> = weight
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let scales_f32 = decode_scalar_slice_to_f32(scales.dtype, &scales.data, key)?;
    let biases_f32 = match biases {
        Some(b) => decode_scalar_slice_to_f32(b.dtype, &b.data, key)?,
        None => vec![0.0f32; out_dim * n_groups],
    };

    let mut out = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        for c in 0..in_dim {
            let word = words[r * packed_cols + c / pf];
            let shift = (c % pf) as u32 * bits;
            let q = ((word >> shift) & mask) as f32;
            let g = r * n_groups + c / group_size;
            out[r * in_dim + c] = q * scales_f32[g] + biases_f32[g];
        }
    }
    Ok((out_dim, in_dim, out))
}

fn quantize_and_write_source(
    file: &mut fs::File,
    shard_reader: &mut ShardReader,
    source: &TensorSource,
    weight_component: &ExpertComponent,
    weight_file_offset: u64,
    bits: PackedBits,
    group_size: usize,
) -> Result<()> {
    let view = shard_reader
        .read_matrix_data(source)?
        .ok_or_else(|| anyhow::anyhow!("Tensor not found: `{}`", source.key))?;
    quantize_and_write_matrix(
        file,
        &view,
        &source.key,
        weight_component,
        weight_file_offset,
        bits,
        group_size,
    )
}

fn quantize_and_write_matrix(
    file: &mut fs::File,
    view: &MatrixDataView,
    weight_key: &str,
    weight_component: &ExpertComponent,
    weight_file_offset: u64,
    bits: PackedBits,
    group_size: usize,
) -> Result<()> {
    if view.dtype == safetensors::Dtype::U8 {
        bail!(
            "Unsupported U8 dtype (e.g. NVFP4/MXFP8) for weight tensor `{weight_key}`; \
             pack from BF16/F16/F32 or MLX affine weights"
        );
    }
    let weights_f32 = decode_scalar_slice_to_f32(view.dtype, &view.data, weight_key)?;
    quantize_and_write_f32(
        file,
        &weights_f32,
        view.rows,
        view.cols,
        weight_key,
        weight_component,
        weight_file_offset,
        bits,
        group_size,
    )
}

#[allow(clippy::too_many_arguments)]
fn quantize_and_write_f32(
    file: &mut fs::File,
    weights_f32: &[f32],
    out_dim: usize,
    in_dim: usize,
    weight_key: &str,
    weight_component: &ExpertComponent,
    weight_file_offset: u64,
    bits: PackedBits,
    group_size: usize,
) -> Result<()> {
    let pf = bits.pack_factor(); // values packed per uint32
    let bit_width = bits.bit_width();
    let max_q = ((1u32 << bit_width) - 1) as f32;

    // Derived dimensions.
    let n_groups_per_row = in_dim.div_ceil(group_size);
    // packed_cols assumes in_dim is divisible by pf (guaranteed by model design).
    let packed_cols = in_dim / pf;
    let weight_u32_count = out_dim * packed_cols;
    let sb_count = out_dim * n_groups_per_row; // scales / biases count

    let mut packed_weight = vec![0u32; weight_u32_count];
    let mut scales_bf16 = vec![0u16; sb_count];
    let mut biases_bf16 = vec![0u16; sb_count];

    for row in 0..out_dim {
        let row_base = row * in_dim;
        for g in 0..n_groups_per_row {
            let col_start = g * group_size;
            let col_end = (col_start + group_size).min(in_dim);
            let group_slice = &weights_f32[row_base + col_start..row_base + col_end];

            // Compute per-group affine parameters.
            let mut w_min = f32::INFINITY;
            let mut w_max = f32::NEG_INFINITY;
            for &w in group_slice {
                if w < w_min {
                    w_min = w;
                }
                if w > w_max {
                    w_max = w;
                }
            }
            if w_min == w_max {
                // Constant group — use a tiny non-zero range to avoid NaN.
                w_max = w_min + 1e-6;
            }
            let scale = (w_max - w_min) / max_q;
            let bias = w_min;

            let sg = row * n_groups_per_row + g;
            scales_bf16[sg] = f32_to_bf16(scale);
            biases_bf16[sg] = f32_to_bf16(bias);

            // Pack quantized values into uint32 words.
            let packed_col_start = col_start / pf;
            let u32_count_this_group = group_slice.len().div_ceil(pf);

            for u in 0..u32_count_this_group {
                let mut word: u32 = 0;
                let packed_col = packed_col_start + u;
                for b_bit in 0..pf {
                    let col_idx = col_start + u * pf + b_bit;
                    if col_idx >= col_end {
                        break;
                    }
                    let w = weights_f32[row_base + col_idx];
                    let q = ((w - bias) / scale).round().clamp(0.0, max_q) as u32;
                    word |= q << (b_bit as u32 * bit_width);
                }
                if packed_col < packed_cols {
                    packed_weight[row * packed_cols + packed_col] = word;
                }
            }
        }
    }

    // Validate that computed sizes match the layout descriptor.
    let weight_bytes = weight_u32_count * 4;
    if weight_bytes != weight_component.size {
        bail!(
            "Quantized weight byte count {weight_bytes} != layout expects {} \
             for `{weight_key}`",
            weight_component.size
        );
    }
    let scales_bytes = sb_count * 2;

    // Write weight, scales, biases contiguously at their layout offsets.
    file.seek(std::io::SeekFrom::Start(weight_file_offset))?;
    file.write_all(&u32_slice_to_bytes(&packed_weight))?;

    let scales_offset = weight_file_offset + weight_bytes as u64;
    file.seek(std::io::SeekFrom::Start(scales_offset))?;
    file.write_all(&u16_slice_to_bytes(&scales_bf16))?;

    let biases_offset = scales_offset + scales_bytes as u64;
    file.seek(std::io::SeekFrom::Start(biases_offset))?;
    file.write_all(&u16_slice_to_bytes(&biases_bf16))?;

    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Shard resolution helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Collect the unique shard file names needed to pack a given layer.
///
/// Probes expert 0 (and expert 1 for large models where experts may span shard
/// boundaries) for each projection and suffix.
fn dtype_nbytes(dtype: safetensors::Dtype) -> Result<usize> {
    use safetensors::Dtype;

    match dtype {
        Dtype::F32 | Dtype::U32 => Ok(4),
        Dtype::BF16 | Dtype::F16 => Ok(2),
        Dtype::U8 => Ok(1),
        other => bail!("Unsupported dtype {other:?} for expert packing"),
    }
}

/// Resolve the shard filename that contains tensor `key`.
///
/// Returns `None` if the key is absent from the index and no single-file model
/// exists.
fn resolve_shard(
    key: &str,
    shard_map: &HashMap<String, String>,
    model_dir: &Path,
) -> Option<String> {
    if !shard_map.is_empty() {
        shard_map.get(key).cloned()
    } else {
        let single = model_dir.join("model.safetensors");
        if single.exists() {
            Some("model.safetensors".to_string())
        } else {
            None
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Detection helpers
// ─────────────────────────────────────────────────────────────────────────────

fn collect_tensor_names(
    shard_map: &HashMap<String, String>,
    model_dir: &Path,
) -> Result<Vec<String>> {
    if !shard_map.is_empty() {
        return Ok(shard_map.keys().cloned().collect());
    }
    let single = model_dir.join("model.safetensors");
    if !single.exists() {
        bail!("Could not detect expert tensor layout: no safetensors index or single-file model");
    }
    let reader = ShardReader::open(&single)?;
    Ok(reader.tensors.keys().cloned().collect())
}

// ─────────────────────────────────────────────────────────────────────────────
// Verification
// ─────────────────────────────────────────────────────────────────────────────

/// Verify the output by checking file sizes and read-back sampling.
///
/// Checks:
/// 1. Every expected layer file exists with the correct byte count.
/// 2. The first 64 bytes of the gate_weight region in the first and last layers
///    are not all zero (guards against silent write failures).
/// 3. `layout.json` roundtrips through JSON without data loss.
fn verify_output(layout: &ExpertPackLayout, output_dir: &Path) -> Result<()> {
    tracing::debug!(output_dir = %output_dir.display(), "Verifying packed experts");

    let expected_layer_bytes = (layout.expert_size * layout.num_experts) as u64;

    for &layer_idx in &layout.moe_layer_indices {
        let path = layout.layer_file_path(output_dir, layer_idx);
        let actual = fs::metadata(&path)
            .with_context(|| format!("Cannot stat {}", path.display()))?
            .len();
        if actual != expected_layer_bytes {
            bail!(
                "Verification failed: {} has {actual} bytes, expected {expected_layer_bytes}",
                path.display()
            );
        }
    }

    // Read-back sample from first and last MoE layers.
    let verify_layers: Vec<usize> = {
        let mut v = Vec::new();
        if let Some(&first) = layout.moe_layer_indices.first() {
            v.push(first);
        }
        if let Some(&last) = layout.moe_layer_indices.last() {
            if Some(last) != layout.moe_layer_indices.first().copied() {
                v.push(last);
            }
        }
        v
    };

    for layer_idx in verify_layers {
        let path = layout.layer_file_path(output_dir, layer_idx);
        let mut file = fs::File::open(&path)
            .with_context(|| format!("Readback open failed for {}", path.display()))?;
        let primary_comp = match layout.kind {
            ExpertPackKind::Plain => &layout.record.up_weight,
            ExpertPackKind::Gated => &layout.record.gate_weight,
        };
        let mut sample = [0u8; 64];
        let check_len = 64.min(primary_comp.size);

        for expert_idx in 0..layout.num_experts {
            let offset = (layout.expert_offset(expert_idx) + primary_comp.offset) as u64;
            file.seek(SeekFrom::Start(offset)).with_context(|| {
                format!(
                    "Seek failed for {} expert {expert_idx} at offset {offset}",
                    path.display()
                )
            })?;
            file.read_exact(&mut sample[..check_len]).with_context(|| {
                format!("Readback failed for {} expert {expert_idx}", path.display())
            })?;

            if sample[..check_len].iter().all(|&b| b == 0) {
                bail!(
                    "Verification failed: layer {layer_idx} expert {expert_idx} primary weight \
                     bytes are all zero — missing or corrupted expert tensor"
                );
            }
        }
    }

    tracing::debug!("Packed expert verification succeeded");

    // Roundtrip layout.json.
    let reloaded = ExpertPackLayout::load(output_dir).context("Failed to reload layout.json")?;
    if reloaded.expert_size != layout.expert_size
        || reloaded.num_experts != layout.num_experts
        || reloaded.moe_layer_indices != layout.moe_layer_indices
    {
        bail!("layout.json roundtrip mismatch — JSON serialization may be corrupted");
    }

    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Utility helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Seek to `offset` and write `size` zero bytes.
fn write_zeros(file: &mut fs::File, offset: u64, size: usize) -> Result<()> {
    file.seek(std::io::SeekFrom::Start(offset))?;
    file.write_all(&vec![0u8; size])?;
    Ok(())
}

/// Extract a required `usize` field from a JSON object.
fn field_usize(obj: &serde_json::Value, key: &str) -> Result<usize> {
    obj.get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| anyhow::anyhow!("config.json missing or invalid field `{key}`"))
}

/// Extract the first present `usize` field among `keys`.
fn field_usize_any(obj: &serde_json::Value, keys: &[&str]) -> Result<usize> {
    for &k in keys {
        if let Some(v) = obj.get(k).and_then(|v| v.as_u64()) {
            return Ok(v as usize);
        }
    }
    bail!("config.json missing or invalid field (tried {:?})", keys)
}

/// Convert f32 to bf16 bit pattern with round-to-nearest-even.
#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    // bf16 = upper 16 bits of f32 (same exponent width, truncated mantissa).
    // Round-to-nearest-even: add 0x8000 (or 0x7FFF + lsb) before shifting.
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let round_bit = bits & 0xFFFF;
    let rounded = bits
        + if round_bit > 0x8000 || (round_bit == 0x8000 && lsb != 0) {
            0x8000
        } else {
            0
        };
    (rounded >> 16) as u16
}

/// Serialize `&[u32]` to little-endian bytes.
fn u32_slice_to_bytes(src: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Serialize `&[u16]` to little-endian bytes.
fn u16_slice_to_bytes(src: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Convert IEEE 754 f16 bit pattern to f32 without external crate dependency.
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;

    if exp == 0 {
        if mant == 0 {
            // Signed zero.
            f32::from_bits(sign << 31)
        } else {
            // Subnormal f16 → normalized f32.
            let mut m = mant;
            let mut e = 0i32;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let f32_exp = (127 - 15 + 1 + e) as u32;
            f32::from_bits((sign << 31) | (f32_exp << 23) | (m << 13))
        }
    } else if exp == 31 {
        // Infinity or NaN.
        f32::from_bits((sign << 31) | (0xFF << 23) | (mant << 13))
    } else {
        // Normal f16.
        let f32_exp = exp + 127 - 15;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bf16_round_trip() {
        #[allow(clippy::approx_constant)]
        for &v in &[0.0f32, 1.0, -1.0, 3.14, -0.001, 65504.0] {
            let bf = f32_to_bf16(v);
            let recovered = f32::from_bits((bf as u32) << 16);
            let rel_err = ((v - recovered).abs() / (v.abs().max(1e-10))) as f64;
            assert!(
                rel_err < 0.01 || v.abs() < 1e-4,
                "bf16 round-trip error too large for {v}: got {recovered} (rel_err={rel_err:.6})"
            );
        }
    }

    #[test]
    fn test_f32_to_bf16_special() {
        assert_eq!(f32_to_bf16(0.0), 0x0000u16);
        assert_eq!(f32_to_bf16(-0.0), 0x8000u16);
        // f32(1.0) = 0x3F800000; bf16(1.0) = 0x3F80.
        assert_eq!(f32_to_bf16(1.0), 0x3F80u16);
    }

    #[test]
    fn test_u32_slice_to_bytes_endian() {
        let src = vec![0xDEAD_BEEFu32];
        let bytes = u32_slice_to_bytes(&src);
        // Little-endian: EF BE AD DE.
        assert_eq!(bytes, [0xEF, 0xBE, 0xAD, 0xDE]);
    }

    #[test]
    fn test_u16_slice_to_bytes_endian() {
        let src = vec![0x1234u16, 0xABCDu16];
        let bytes = u16_slice_to_bytes(&src);
        assert_eq!(bytes, [0x34, 0x12, 0xCD, 0xAB]);
    }

    #[test]
    fn test_f16_to_f32_one() {
        // f16(1.0) = 0x3C00: sign=0, exp=15, mant=0.
        assert_eq!(f16_to_f32(0x3C00), 1.0f32);
    }

    #[test]
    fn test_f16_to_f32_negative() {
        // f16(-1.0) = 0xBC00.
        assert_eq!(f16_to_f32(0xBC00), -1.0f32);
    }

    #[test]
    fn test_f16_to_f32_zero() {
        assert_eq!(f16_to_f32(0x0000), 0.0f32);
        assert!(f16_to_f32(0x8000).is_sign_negative());
    }

    #[test]
    fn test_quantize_4bit_packs_values() {
        // Verify that pack_factor=8 and 4-bit encoding works correctly.
        // Weights [0, 1, 2, 3, 4, 5, 6, 7] with scale=7/15, bias=0.
        // q_i = round(i / (7/15)) = round(i * 15/7).
        let pf = PackedBits::Four.pack_factor();
        assert_eq!(pf, 8);
        // Ensure scale computation gives non-zero word.
        let scale = 7.0f32 / 15.0;
        let max_q = 15.0f32;
        let mut word: u32 = 0;
        for (i, w) in (0..8u32).map(|i| (i, i as f32)) {
            let q = (w / scale).round().clamp(0.0, max_q) as u32;
            word |= q << (i * 4);
        }
        assert_ne!(word, 0, "packed word should not be all zeros");
        // The last value (w=7) should quantize to 15 = 0xF in the top nibble.
        assert_eq!((word >> 28) & 0xF, 15);
    }

    #[test]
    fn test_detect_fused_vlm_qwen35_layout() {
        let layout = ExpertTensorLayout::detect_from_names([
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            "model.language_model.layers.0.mlp.experts.down_proj",
        ])
        .unwrap();
        assert_eq!(
            layout,
            ExpertTensorLayout::FusedGateUp {
                layer_prefix: "model.language_model.layers".to_string(),
                gate_up_suffix: ".mlp.experts.gate_up_proj".to_string(),
                down_suffix: ".mlp.experts.down_proj".to_string(),
                transposed: false,
                interleaved: false,
            }
        );
    }

    #[test]
    fn test_pack_experts_8bit_and_cross_bit_stacked_and_all_fused_layouts() {
        use std::collections::HashMap;
        use tempfile::TempDir;

        let tmp = TempDir::new().unwrap();
        let hidden = 16usize;
        let inter = 8usize;
        let gs = 8usize;
        let num_experts = 2usize;

        // Reference matrices for layer 0, experts 0..2.
        let mut split_ref_tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> =
            HashMap::new();
        for e in 0..num_experts {
            let g = make_weight_matrix(inter, hidden, 0.2 + e as f32);
            let u = make_weight_matrix(inter, hidden, 1.2 + e as f32);
            let d = make_weight_matrix(hidden, inter, 2.2 + e as f32);
            split_ref_tensors.insert(
                format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"),
                (
                    vec![inter, hidden],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&g),
                ),
            );
            split_ref_tensors.insert(
                format!("model.layers.0.mlp.experts.{e}.up_proj.weight"),
                (
                    vec![inter, hidden],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&u),
                ),
            );
            split_ref_tensors.insert(
                format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
                (
                    vec![hidden, inter],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&d),
                ),
            );
        }
        let split_dir = tmp.path().join("split");
        let split_out8 = tmp.path().join("split_out8");
        fs::create_dir_all(&split_dir).unwrap();
        fs::write(
            split_dir.join("config.json"),
            serde_json::json!({
                "num_hidden_layers": 1,
                "hidden_size": hidden,
                "num_experts": num_experts,
                "moe_intermediate_size": inter,
                "quantization_config": { "group_size": gs },
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            split_dir.join("model.safetensors"),
            build_safetensors_bytes(&split_ref_tensors),
        )
        .unwrap();
        pack_experts(&split_dir, &split_out8, Some(8)).unwrap();
        let ref_layer = fs::read(split_out8.join("layer_00.bin")).unwrap();
        let ref_layout = ExpertPackLayout::load(&split_out8).unwrap();
        assert_eq!(ref_layout.bits, PackedBits::Eight);

        // 1. Gemma 4 / Granite fused layout -> must produce byte-identical 8-bit layer file.
        for (model_type, prefix, gu_key, d_key, extra) in [
            (
                "gemma4_text",
                "model.layers",
                "model.layers.0.experts.gate_up_proj",
                "model.layers.0.experts.down_proj",
                serde_json::json!({"enable_moe_block": true, "top_k_experts": 1}),
            ),
            (
                "granitemoehybrid",
                "model.layers",
                "model.layers.0.block_sparse_moe.input_linear.weight",
                "model.layers.0.block_sparse_moe.output_linear.weight",
                serde_json::json!({}),
            ),
        ] {
            let _ = prefix;
            let dir = tmp.path().join(model_type);
            let out = tmp.path().join(format!("{model_type}_out"));
            fs::create_dir_all(&dir).unwrap();
            let mut cfg = serde_json::json!({
                "model_type": model_type,
                "num_hidden_layers": 1,
                "hidden_size": hidden,
                "num_experts": num_experts,
                "moe_intermediate_size": inter,
                "quantization_config": { "group_size": gs },
            });
            for (k, v) in extra.as_object().unwrap() {
                cfg[k] = v.clone();
            }
            fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

            let mut gu = vec![0f32; num_experts * 2 * inter * hidden];
            let mut dn = vec![0f32; num_experts * hidden * inter];
            for e in 0..num_experts {
                let g = make_weight_matrix(inter, hidden, 0.2 + e as f32);
                let u = make_weight_matrix(inter, hidden, 1.2 + e as f32);
                let d = make_weight_matrix(hidden, inter, 2.2 + e as f32);
                let base = e * 2 * inter * hidden;
                gu[base..base + inter * hidden].copy_from_slice(&g);
                gu[base + inter * hidden..base + 2 * inter * hidden].copy_from_slice(&u);
                dn[e * hidden * inter..(e + 1) * hidden * inter].copy_from_slice(&d);
            }
            let mut m = HashMap::new();
            m.insert(
                gu_key.to_string(),
                (
                    vec![num_experts, 2 * inter, hidden],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&gu),
                ),
            );
            m.insert(
                d_key.to_string(),
                (
                    vec![num_experts, hidden, inter],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&dn),
                ),
            );
            fs::write(dir.join("model.safetensors"), build_safetensors_bytes(&m)).unwrap();
            pack_experts(&dir, &out, Some(8)).unwrap();
            assert_eq!(
                fs::read(out.join("layer_00.bin")).unwrap(),
                ref_layer,
                "{model_type}"
            );
        }

        // 2. Llama 4 transposed fused layout (`[E, H, 2I]` / `[E, I, H]`) -> byte-identical!
        {
            let dir = tmp.path().join("llama4");
            let out = tmp.path().join("llama4_out");
            fs::create_dir_all(&dir).unwrap();
            fs::write(
                dir.join("config.json"),
                serde_json::json!({
                    "model_type": "llama4_text",
                    "num_hidden_layers": 1,
                    "hidden_size": hidden,
                    "num_local_experts": num_experts,
                    "intermediate_size": inter,
                    "quantization_config": { "group_size": gs },
                })
                .to_string(),
            )
            .unwrap();
            let mut gu = vec![0f32; num_experts * hidden * (2 * inter)];
            let mut dn = vec![0f32; num_experts * inter * hidden];
            for e in 0..num_experts {
                let g = make_weight_matrix(inter, hidden, 0.2 + e as f32);
                let u = make_weight_matrix(inter, hidden, 1.2 + e as f32);
                let d = make_weight_matrix(hidden, inter, 2.2 + e as f32);
                for h in 0..hidden {
                    for i in 0..inter {
                        gu[(e * hidden + h) * (2 * inter) + i] = g[i * hidden + h];
                        gu[(e * hidden + h) * (2 * inter) + inter + i] = u[i * hidden + h];
                    }
                }
                for i in 0..inter {
                    for h in 0..hidden {
                        dn[(e * inter + i) * hidden + h] = d[h * inter + i];
                    }
                }
            }
            let mut m = HashMap::new();
            m.insert(
                "model.layers.0.feed_forward.experts.gate_up_proj".to_string(),
                (
                    vec![num_experts, hidden, 2 * inter],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&gu),
                ),
            );
            m.insert(
                "model.layers.0.feed_forward.experts.down_proj".to_string(),
                (
                    vec![num_experts, inter, hidden],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&dn),
                ),
            );
            fs::write(dir.join("model.safetensors"), build_safetensors_bytes(&m)).unwrap();
            pack_experts(&dir, &out, Some(8)).unwrap();
            assert_eq!(
                fs::read(out.join("layer_00.bin")).unwrap(),
                ref_layer,
                "llama4"
            );
        }

        // 3. Inkling 2 interleaved fused layout (`w13_weight` even/odd) -> byte-identical!
        {
            let dir = tmp.path().join("inkling2");
            let out = tmp.path().join("inkling2_out");
            fs::create_dir_all(&dir).unwrap();
            fs::write(
                dir.join("config.json"),
                serde_json::json!({
                    "model_type": "inkling2",
                    "num_hidden_layers": 1,
                    "hidden_size": hidden,
                    "num_experts": num_experts,
                    "moe_intermediate_size": inter,
                    "quantization_config": { "group_size": gs },
                })
                .to_string(),
            )
            .unwrap();
            let mut w13 = vec![0f32; num_experts * (2 * inter) * hidden];
            let mut w2 = vec![0f32; num_experts * hidden * inter];
            for e in 0..num_experts {
                let g = make_weight_matrix(inter, hidden, 0.2 + e as f32);
                let u = make_weight_matrix(inter, hidden, 1.2 + e as f32);
                let d = make_weight_matrix(hidden, inter, 2.2 + e as f32);
                for i in 0..inter {
                    let dst_even = (e * 2 * inter + 2 * i) * hidden;
                    let dst_odd = (e * 2 * inter + 2 * i + 1) * hidden;
                    w13[dst_even..dst_even + hidden]
                        .copy_from_slice(&g[i * hidden..(i + 1) * hidden]);
                    w13[dst_odd..dst_odd + hidden]
                        .copy_from_slice(&u[i * hidden..(i + 1) * hidden]);
                }
                w2[e * hidden * inter..(e + 1) * hidden * inter].copy_from_slice(&d);
            }
            let mut m = HashMap::new();
            m.insert(
                "model.llm.layers.0.mlp.experts.w13_weight".to_string(),
                (
                    vec![num_experts, 2 * inter, hidden],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&w13),
                ),
            );
            m.insert(
                "model.llm.layers.0.mlp.experts.w2_weight".to_string(),
                (
                    vec![num_experts, hidden, inter],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&w2),
                ),
            );
            fs::write(dir.join("model.safetensors"), build_safetensors_bytes(&m)).unwrap();
            pack_experts(&dir, &out, Some(8)).unwrap();
            assert_eq!(
                fs::read(out.join("layer_00.bin")).unwrap(),
                ref_layer,
                "inkling2"
            );
        }

        // 4. Plain Nemotron-H layout (`StackedPlainSwitchMlp`) with latent hidden_dim + cross-bit repacking (4->8).
        {
            let dir = tmp.path().join("nemotron_h_mlx");
            let out = tmp.path().join("nemotron_h_out");
            fs::create_dir_all(&dir).unwrap();
            fs::write(
                dir.join("config.json"),
                serde_json::json!({
                    "model_type": "nemotron_h",
                    "num_hidden_layers": 2,
                    "hidden_size": 32,
                    "moe_latent_size": hidden,
                    "n_routed_experts": num_experts,
                    "moe_intermediate_size": inter,
                    "quantization": { "group_size": gs, "bits": 4 },
                })
                .to_string(),
            )
            .unwrap();
            // Create 4-bit stacked fc1 `[E, inter, hidden/8]` and fc2 `[E, hidden, inter/8]`.
            let pf4 = 8usize;
            let fc1_w: Vec<u8> = (0..num_experts * inter * (hidden / pf4) * 4)
                .map(|i| ((i % 251) + 1) as u8)
                .collect();
            let fc2_w: Vec<u8> = (0..num_experts * hidden * (inter / pf4) * 4)
                .map(|i| ((i % 241) + 1) as u8)
                .collect();
            let fc1_s: Vec<u16> = vec![f32_to_bf16(0.01); num_experts * inter * (hidden / gs)];
            let fc1_b: Vec<u16> = vec![f32_to_bf16(-0.08); num_experts * inter * (hidden / gs)];
            let fc2_s: Vec<u16> = vec![f32_to_bf16(0.01); num_experts * hidden * (inter / gs)];
            let fc2_b: Vec<u16> = vec![f32_to_bf16(-0.08); num_experts * hidden * (inter / gs)];
            let mut m = HashMap::new();
            m.insert(
                "model.layers.1.mixer.switch_mlp.fc1.weight".to_string(),
                (
                    vec![num_experts, inter, hidden / pf4],
                    safetensors::Dtype::U32,
                    fc1_w,
                ),
            );
            m.insert(
                "model.layers.1.mixer.switch_mlp.fc1.scales".to_string(),
                (
                    vec![num_experts, inter, hidden / gs],
                    safetensors::Dtype::BF16,
                    u16_slice_to_bytes(&fc1_s),
                ),
            );
            m.insert(
                "model.layers.1.mixer.switch_mlp.fc1.biases".to_string(),
                (
                    vec![num_experts, inter, hidden / gs],
                    safetensors::Dtype::BF16,
                    u16_slice_to_bytes(&fc1_b),
                ),
            );
            m.insert(
                "model.layers.1.mixer.switch_mlp.fc2.weight".to_string(),
                (
                    vec![num_experts, hidden, inter / pf4],
                    safetensors::Dtype::U32,
                    fc2_w,
                ),
            );
            m.insert(
                "model.layers.1.mixer.switch_mlp.fc2.scales".to_string(),
                (
                    vec![num_experts, hidden, inter / gs],
                    safetensors::Dtype::BF16,
                    u16_slice_to_bytes(&fc2_s),
                ),
            );
            m.insert(
                "model.layers.1.mixer.switch_mlp.fc2.biases".to_string(),
                (
                    vec![num_experts, hidden, inter / gs],
                    safetensors::Dtype::BF16,
                    u16_slice_to_bytes(&fc2_b),
                ),
            );
            fs::write(dir.join("model.safetensors"), build_safetensors_bytes(&m)).unwrap();
            pack_experts(&dir, &out, Some(8)).unwrap();
            let layout = ExpertPackLayout::load(&out).unwrap();
            assert_eq!(layout.kind, ExpertPackKind::Plain);
            assert_eq!(layout.bits, PackedBits::Eight);
            assert_eq!(layout.hidden_dim, hidden);
            assert_eq!(layout.moe_layer_indices, vec![1]);
            assert!(out.join("layer_01.bin").exists());
        }
    }

    /// End-to-end smoke test: build a synthetic pre-quantized safetensors model
    /// and verify pack_experts produces correct layer files.
    #[test]
    fn test_pack_experts_smoke_prequantized() {
        use std::collections::HashMap;
        use tempfile::TempDir;

        let tmp = TempDir::new().unwrap();
        let model_dir = tmp.path().join("model");
        let out_dir = tmp.path().join("packed");
        fs::create_dir_all(&model_dir).unwrap();

        // Dimensions must satisfy: hidden % pf == 0 AND intermediate % pf == 0
        // where pf = pack_factor(4-bit) = 8.
        // Use hidden=16, intermediate=8 (multiples of 8), group_size=8.
        let hidden = 16usize;
        let inter = 8usize;
        let gs = 8usize;

        let config = serde_json::json!({
            "num_hidden_layers": 2,
            "hidden_size": hidden,
            "num_experts": 2,
            "moe_intermediate_size": inter,
            "decoder_sparse_step": 1,
            "quantization_config": { "group_size": gs, "bits": 4 },
        });
        fs::write(
            model_dir.join("config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();

        // Build synthetic tensor buffers matching the ExpertRecord layout.
        use crate::expert_layout::ExpertRecord;
        let record = ExpertRecord::compute(hidden, inter, gs, PackedBits::Four);

        let mut tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> =
            HashMap::new();

        let projections: &[(&str, usize, usize)] = &[
            ("gate_proj", inter, hidden),
            ("up_proj", inter, hidden),
            ("down_proj", hidden, inter),
        ];

        let pf = PackedBits::Four.pack_factor(); // 8
        // Sanity: verify packing is possible with chosen dimensions.
        assert!(hidden % pf == 0, "hidden must be divisible by pack_factor");
        assert!(
            inter % pf == 0,
            "intermediate must be divisible by pack_factor"
        );

        for l in 0..2usize {
            for e in 0..2usize {
                for &(proj, out, inp) in projections {
                    let packed_cols = inp / pf;
                    let n_groups = inp.div_ceil(gs);

                    // Weight: [out, packed_cols] uint32 — each element is a packed
                    // group of 8 4-bit values.
                    let w_len = out * packed_cols * 4;
                    let mut w_bytes = vec![0u8; w_len];
                    // Non-zero pattern so the readback check passes.
                    for (i, byte) in w_bytes.iter_mut().enumerate() {
                        *byte = ((l * 100 + e * 10 + i + 1) & 0xFF) as u8;
                    }

                    // Scales: [out, n_groups] bf16 — bf16(1.0) = 0x3F80.
                    let s_len = out * n_groups * 2;
                    let s_bytes: Vec<u8> = (0..s_len)
                        .map(|i| if i % 2 == 0 { 0x80 } else { 0x3F })
                        .collect();
                    // Biases: same layout, bf16(0.0).
                    let b_bytes = vec![0u8; s_len];

                    let base = format!("model.layers.{l}.mlp.experts.{e}.{proj}");
                    tensors.insert(
                        format!("{base}.weight"),
                        (vec![out, packed_cols], safetensors::Dtype::U32, w_bytes),
                    );
                    tensors.insert(
                        format!("{base}.scales"),
                        (vec![out, n_groups], safetensors::Dtype::BF16, s_bytes),
                    );
                    tensors.insert(
                        format!("{base}.biases"),
                        (vec![out, n_groups], safetensors::Dtype::BF16, b_bytes),
                    );

                    let _ = &record; // suppress unused warning
                }
            }
        }

        let st_bytes = build_safetensors_bytes(&tensors);
        fs::write(model_dir.join("model.safetensors"), &st_bytes).unwrap();

        // Run pack_experts.
        pack_experts(&model_dir, &out_dir, Some(4)).expect("pack_experts failed");

        // Verify layout.json.
        assert!(out_dir.join("layout.json").exists(), "layout.json missing");
        let layout = ExpertPackLayout::load(&out_dir).unwrap();

        // Verify layer files.
        for l in 0..2usize {
            let path = out_dir.join(format!("layer_{l:02}.bin"));
            assert!(path.exists(), "layer_{l:02}.bin missing");
            let size = fs::metadata(&path).unwrap().len();
            assert_eq!(
                size,
                (layout.expert_size * 2) as u64,
                "layer {l} size mismatch"
            );
        }

        // Verify roundtrip: gate_weight bytes of expert 0 layer 0 are non-zero.
        let layer0 = fs::read(out_dir.join("layer_00.bin")).unwrap();
        let sample =
            &layer0[layout.record.gate_weight.offset..layout.record.gate_weight.offset + 4];
        assert_ne!(
            sample, [0u8; 4],
            "expert 0 gate_weight bytes should be non-zero"
        );
    }

    #[test]
    fn test_pack_experts_fused_qwen35_matches_split_layout() {
        use std::collections::HashMap;
        use tempfile::TempDir;

        let tmp = TempDir::new().unwrap();
        let split_dir = tmp.path().join("split_model");
        let fused_dir = tmp.path().join("fused_model");
        let split_out = tmp.path().join("split_out");
        let fused_out = tmp.path().join("fused_out");
        fs::create_dir_all(&split_dir).unwrap();
        fs::create_dir_all(&fused_dir).unwrap();

        let hidden = 16usize;
        let inter = 8usize;
        let gs = 8usize;
        let num_experts = 2usize;

        let split_config = serde_json::json!({
            "model_type": "qwen3_moe",
            "num_hidden_layers": 1,
            "hidden_size": hidden,
            "num_experts": num_experts,
            "moe_intermediate_size": inter,
            "decoder_sparse_step": 1,
            "quantization_config": { "group_size": gs },
        });
        fs::write(
            split_dir.join("config.json"),
            serde_json::to_string(&split_config).unwrap(),
        )
        .unwrap();

        let fused_config = serde_json::json!({
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "num_hidden_layers": 1,
                "hidden_size": hidden,
                "num_experts": num_experts,
                "moe_intermediate_size": inter,
                "decoder_sparse_step": 1,
                "quantization_config": { "group_size": gs },
            }
        });
        fs::write(
            fused_dir.join("config.json"),
            serde_json::to_string(&fused_config).unwrap(),
        )
        .unwrap();

        let mut split_tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> =
            HashMap::new();
        let mut fused_tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> =
            HashMap::new();

        let mut fused_gate_up = vec![0f32; num_experts * inter * 2 * hidden];
        let mut fused_down = vec![0f32; num_experts * hidden * inter];

        for expert_idx in 0..num_experts {
            let gate = make_weight_matrix(inter, hidden, 0.1 + expert_idx as f32);
            let up = make_weight_matrix(inter, hidden, 1.1 + expert_idx as f32);
            let down = make_weight_matrix(hidden, inter, 2.1 + expert_idx as f32);

            split_tensors.insert(
                format!("model.layers.0.mlp.experts.{expert_idx}.gate_proj.weight"),
                (
                    vec![inter, hidden],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&gate),
                ),
            );
            split_tensors.insert(
                format!("model.layers.0.mlp.experts.{expert_idx}.up_proj.weight"),
                (
                    vec![inter, hidden],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&up),
                ),
            );
            split_tensors.insert(
                format!("model.layers.0.mlp.experts.{expert_idx}.down_proj.weight"),
                (
                    vec![hidden, inter],
                    safetensors::Dtype::BF16,
                    bf16_bytes(&down),
                ),
            );

            let gate_up_base = expert_idx * inter * 2 * hidden;
            let gate_rows = inter * hidden;
            fused_gate_up[gate_up_base..gate_up_base + gate_rows].copy_from_slice(&gate);
            fused_gate_up[gate_up_base + gate_rows..gate_up_base + gate_rows * 2]
                .copy_from_slice(&up);

            let down_base = expert_idx * hidden * inter;
            fused_down[down_base..down_base + hidden * inter].copy_from_slice(&down);
        }

        fused_tensors.insert(
            "model.language_model.layers.0.mlp.experts.gate_up_proj".to_string(),
            (
                vec![num_experts, inter * 2, hidden],
                safetensors::Dtype::BF16,
                bf16_bytes(&fused_gate_up),
            ),
        );
        fused_tensors.insert(
            "model.language_model.layers.0.mlp.experts.down_proj".to_string(),
            (
                vec![num_experts, hidden, inter],
                safetensors::Dtype::BF16,
                bf16_bytes(&fused_down),
            ),
        );

        fs::write(
            split_dir.join("model.safetensors"),
            build_safetensors_bytes(&split_tensors),
        )
        .unwrap();
        fs::write(
            fused_dir.join("model.safetensors"),
            build_safetensors_bytes(&fused_tensors),
        )
        .unwrap();

        pack_experts(&split_dir, &split_out, Some(4)).unwrap();
        pack_experts(&fused_dir, &fused_out, Some(4)).unwrap();

        let split_layout = ExpertPackLayout::load(&split_out).unwrap();
        let fused_layout = ExpertPackLayout::load(&fused_out).unwrap();
        assert_eq!(split_layout.expert_size, fused_layout.expert_size);
        assert_eq!(
            split_layout.record.gate_weight.shape,
            fused_layout.record.gate_weight.shape
        );

        let split_layer = fs::read(split_out.join("layer_00.bin")).unwrap();
        let fused_layer = fs::read(fused_out.join("layer_00.bin")).unwrap();
        assert_eq!(split_layer, fused_layer);
    }

    fn make_weight_matrix(rows: usize, cols: usize, seed: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            for col in 0..cols {
                out.push(seed + row as f32 * 0.01 + col as f32 * 0.001);
            }
        }
        out
    }

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| f32_to_bf16(*v).to_le_bytes())
            .collect()
    }

    /// Build a minimal valid safetensors byte stream.
    fn build_safetensors_bytes(
        tensors: &HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)>,
    ) -> Vec<u8> {
        // safetensors wire format:
        //   [u64 LE] header_len
        //   [header_len bytes] JSON header
        //   [...] concatenated tensor data
        //
        // JSON: { "name": { "dtype": "...", "shape": [...], "data_offsets": [start, end] }, ... }

        let mut data_buf: Vec<u8> = Vec::new();
        let mut header: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
        header.insert("__metadata__".to_string(), serde_json::json!({}));

        type TensorEntry = (Vec<usize>, safetensors::Dtype, Vec<u8>);
        let mut sorted: Vec<(&String, &TensorEntry)> = tensors.iter().collect();
        sorted.sort_by_key(|(k, _)| k.as_str());

        for (name, (shape, dtype, data)) in &sorted {
            let start = data_buf.len();
            data_buf.extend_from_slice(data);
            let end = data_buf.len();

            let dtype_str = match dtype {
                safetensors::Dtype::F32 => "F32",
                safetensors::Dtype::BF16 => "BF16",
                safetensors::Dtype::F16 => "F16",
                safetensors::Dtype::U32 => "U32",
                safetensors::Dtype::U8 => "U8",
                _ => "F32",
            };

            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype_str,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }

        let header_json = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
        let header_bytes = header_json.as_bytes();

        let mut out = Vec::new();
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.extend_from_slice(&data_buf);
        out
    }
}
