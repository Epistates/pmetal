//! Expert tensor layout discovery and shard reader helpers.

#[allow(unused_imports)]
use super::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ExpertTensorLayout {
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
    pub(super) fn kind(&self) -> ExpertPackKind {
        match self {
            Self::SplitPlainPerExpert { .. }
            | Self::StackedPlainSwitchMlp { .. }
            | Self::FusedPlain { .. } => ExpertPackKind::Plain,
            _ => ExpertPackKind::Gated,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProjectionKind {
    Gate,
    Up,
    Down,
}

impl ProjectionKind {
    pub(super) fn w_name(self) -> &'static str {
        match self {
            Self::Gate => "w1",
            Self::Up => "w3",
            Self::Down => "w2",
        }
    }

    pub(super) fn split_name(self) -> &'static str {
        match self {
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
        }
    }

    pub(super) fn plain_split_name(self) -> &'static str {
        match self {
            Self::Up => "up_proj",
            Self::Down => "down_proj",
            Self::Gate => "gate_proj",
        }
    }

    pub(super) fn plain_stacked_name(self) -> &'static str {
        match self {
            Self::Up => "fc1",
            Self::Down => "fc2",
            Self::Gate => "gate_proj",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ComponentField {
    Weight,
    Scales,
    Biases,
}

impl ComponentField {
    pub(super) fn suffix(self) -> &'static str {
        match self {
            Self::Weight => "weight",
            Self::Scales => "scales",
            Self::Biases => "biases",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TensorSliceSpec {
    pub(super) expert_idx: usize,
    pub(super) row_offset: usize,
    pub(super) row_count: usize,
    pub(super) col_offset: usize,
    pub(super) col_count: usize,
    pub(super) transpose: bool,
    pub(super) interleave_phase: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TensorSource {
    pub(super) key: String,
    pub(super) slice: Option<TensorSliceSpec>,
}

pub(crate) struct ShardReader {
    pub(crate) file: fs::File,
    pub(crate) data_offset: u64,
    pub(crate) tensors: HashMap<String, safetensors::tensor::TensorInfo>,
}

pub(super) struct MatrixDataView {
    pub(super) dtype: safetensors::Dtype,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) data: Vec<u8>,
}

impl ShardReader {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let mut file =
            fs::File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
        let (data_offset, metadata) = pmetal_runtime::safetensors_header::read(&mut file)
            .with_context(|| {
                format!("Failed to read safetensors header from {}", path.display())
            })?;

        Ok(Self {
            file,
            data_offset,
            tensors: metadata
                .tensors()
                .into_iter()
                .map(|(name, info)| (name, info.clone()))
                .collect(),
        })
    }

    /// Read a 0-D or single-element scalar tensor (`F32`, `BF16`, or `F16`) as `f32`.
    pub(super) fn read_scalar_f32(&mut self, key: &str) -> Result<Option<f32>> {
        let info = match self.tensors.get(key) {
            Some(info) => info.clone(),
            None => return Ok(None),
        };
        let elem_count: usize = info.shape.iter().copied().product::<usize>().max(1);
        if elem_count != 1 {
            bail!(
                "Expected scalar (1-element) tensor for `{key}`, got shape {:?}",
                info.shape
            );
        }
        let start = self
            .data_offset
            .checked_add(info.data_offsets.0 as u64)
            .ok_or_else(|| anyhow::anyhow!("Tensor `{key}` offset overflow"))?;
        let len = info
            .data_offsets
            .1
            .checked_sub(info.data_offsets.0)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Tensor `{key}` has inverted safetensors offsets {:?}",
                    info.data_offsets
                )
            })?;
        let mut raw = vec![0u8; len];
        self.file.seek(std::io::SeekFrom::Start(start))?;
        self.file.read_exact(&mut raw)?;
        let vals = decode_scalar_slice_to_f32(info.dtype, &raw, key)?;
        Ok(vals.first().copied())
    }

    pub(super) fn read_matrix_data(
        &mut self,
        source: &TensorSource,
    ) -> Result<Option<MatrixDataView>> {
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
    pub(super) fn detect_from_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<Self> {
        let names: Vec<&str> = names.into_iter().collect();
        const PREFIXES: &[&str] = &[
            "model.language_model.layers",
            "language_model.model.layers",
            "model.llm.layers",
            "llm.model.layers",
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
                ".moe.switch_mlp.",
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
            for sub in [
                ".mlp.experts.",
                ".moe.experts.",
                ".block_sparse_moe.experts.",
                ".feed_forward.experts.",
                ".experts.",
            ] {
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
            for block_sparse_sub in [
                ".block_sparse_moe.experts.",
                ".mlp.experts.",
                ".moe.experts.",
                ".feed_forward.experts.",
                ".experts.",
            ] {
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
        }

        bail!("Could not detect expert tensor layout from checkpoint tensor names")
    }

    pub(super) fn layer_prefix(&self) -> &str {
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

    pub(super) fn matches_layer_tensor(&self, rest_after_layer_idx: &str) -> bool {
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

    pub(super) fn detect_moe_layers<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Vec<usize> {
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

    pub(super) fn describe(&self) -> &'static str {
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

    pub(super) fn resolve_source(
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
