//! Native safetensors expert records. Resolve ranges once at attachment so
//! routing only needs positional reads, including for sharded sidecars.
use super::*;
use crate::expert_io::{ExpertIoPool, IoReadRequest};
use crate::loader::QuantConfig;
use anyhow::ensure;
use pmetal_runtime::{QuantParams, QuantizedMode, compat::Dtype};
use safetensors::{Dtype as Safe, tensor::TensorInfo};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Order {
    Normal,
    Transposed,
    Interleaved,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Encoding {
    Dense(Dtype, Order),
    Packed(QuantParams, Dtype),
}

#[derive(Debug)]
struct Range {
    file: Arc<fs::File>,
    offset: u64,
    size: usize,
}

#[derive(Debug)]
pub(crate) struct Direct {
    pub encoding: Encoding,
    records: HashMap<(usize, usize), Vec<Range>>,
    stride: usize,
    pool: ExpertIoPool,
}

struct Tensor {
    file: Arc<fs::File>,
    offset: u64,
    info: TensorInfo,
}

fn table(dir: &Path) -> Result<HashMap<String, Tensor>> {
    let mut table = HashMap::new();
    for reader in crate::layer_stream::stream_shards(dir)? {
        for (key, info) in reader.tensors {
            let a = info.data_offsets.0;
            let tensor = Tensor {
                offset: reader.data_offset + a as u64,
                file: reader.file.clone(),
                info,
            };
            ensure!(
                table.insert(key.clone(), tensor).is_none(),
                "duplicate tensor {key}"
            );
        }
    }
    Ok(table)
}

fn float_dtype(ty: Safe) -> Result<Dtype> {
    Ok(match ty {
        Safe::F16 => Dtype::Float16,
        Safe::BF16 => Dtype::Bfloat16,
        Safe::F32 => Dtype::Float32,
        _ => bail!("expected floating point tensor, got {ty:?}"),
    })
}

fn encoding(
    tensors: &HashMap<String, Tensor>,
    key: &str,
    layout: &ExpertTensorLayout,
    quant: Option<&QuantConfig>,
) -> Result<Encoding> {
    let ty = tensors
        .get(key)
        .with_context(|| format!("missing {key}"))?
        .info
        .dtype;
    let base = key.strip_suffix(".weight").unwrap_or(key);
    ensure!(
        !tensors.contains_key(&format!("{base}.bias")),
        "unsupported expert bias for {key}"
    );
    let scale = tensors.get(&format!("{base}.scales"));
    let bias = tensors.get(&format!("{base}.biases"));
    ensure!(
        ![
            "weight_scale_inv",
            "weight_scale",
            "tensor_scale",
            "weight_global_scale"
        ]
        .iter()
        .any(|suffix| tensors.contains_key(&format!("{base}.{suffix}"))),
        "unsupported scale format for {key}"
    );
    if ty != Safe::U32 {
        ensure!(
            scale.is_none() && bias.is_none(),
            "unexpected quantization sidecars for {key}"
        );
        let order = match layout {
            ExpertTensorLayout::FusedGateUp {
                transposed: true, ..
            } => Order::Transposed,
            ExpertTensorLayout::FusedGateUp {
                interleaved: true, ..
            } => Order::Interleaved,
            _ => Order::Normal,
        };
        return Ok(Encoding::Dense(float_dtype(ty)?, order));
    }
    ensure!(
        !matches!(
            layout,
            ExpertTensorLayout::FusedGateUp { .. } | ExpertTensorLayout::FusedPlain { .. }
        ),
        "unsupported packed fused tensor {key}"
    );
    let q = quant
        .and_then(|q| q.params_for(key))
        .with_context(|| format!("missing quantization settings for {key}"))?
        .for_tensors(key, bias.is_some())?;
    let scale = scale
        .with_context(|| format!("missing scales for {key}"))?
        .info
        .dtype;
    let dtype = if q.mode == QuantizedMode::Affine {
        ensure!(
            matches!(q.bits, 2 | 4 | 8) && matches!(q.group_size, 32 | 64 | 128),
            "unsupported affine geometry for {key}"
        );
        ensure!(
            bias.is_some_and(|b| b.info.dtype == scale),
            "bias dtype mismatch for {key}"
        );
        float_dtype(scale)?
    } else {
        ensure!(
            q == QuantParams::defaults_for(q.mode) && scale == Safe::U8,
            "unsupported microscaling for {key}"
        );
        Dtype::Uint8
    };
    Ok(Encoding::Packed(q, dtype))
}

impl Direct {
    pub(crate) fn open(dir: &Path) -> Result<(Self, ExpertPackLayout, QuantParams)> {
        let config = crate::dispatcher::config_value(&fs::read_to_string(dir.join("config.json"))?)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let mc = config.get("text_config").unwrap_or(&config);
        let n = field_usize_any(
            mc,
            &["num_experts", "n_routed_experts", "num_local_experts"],
        )?;
        let h = mc["moe_latent_size"]
            .as_u64()
            .filter(|v| *v > 0)
            .map_or(field_usize(mc, "hidden_size")?, |x| x as usize);
        let m = field_usize_any(
            mc,
            &[
                "moe_intermediate_size",
                "expert_intermediate_size",
                "intermediate_size",
            ],
        )?;
        let num_layers = field_usize(mc, "num_hidden_layers")?;
        ensure!(
            n > 0
                && n <= i32::MAX as usize
                && h > 0
                && m > 0
                && h.checked_mul(m).is_some_and(|v| v <= i32::MAX as usize),
            "invalid expert geometry"
        );
        let tensors = table(dir)?;
        let names = || tensors.keys().map(String::as_str);
        let format = ExpertTensorLayout::detect_from_names(names())?;
        let layers = format.detect_moe_layers(names());
        ensure!(
            !layers.is_empty() && layers.iter().all(|&l| l < num_layers),
            "missing or invalid expert layers"
        );
        let probe = format.resolve_source(
            layers[0],
            0,
            ProjectionKind::Up,
            ComponentField::Weight,
            h,
            m,
        );
        let quant = if tensors
            .get(&probe.key)
            .is_some_and(|t| t.info.dtype == Safe::U32)
        {
            QuantConfig::from_config(&config)?
        } else {
            None
        };
        let enc = encoding(&tensors, &probe.key, &format, quant.as_ref())?;
        let (bits, unit, params) = match enc {
            Encoding::Dense(t, _) => {
                let bytes = if t == Dtype::Float32 { 4 } else { 2 };
                (
                    if bytes == 4 {
                        PackedBits::Float32
                    } else {
                        PackedBits::Float16
                    },
                    bytes,
                    QuantParams {
                        bits: bytes as i32 * 8,
                        group_size: 1,
                        mode: QuantizedMode::Affine,
                    },
                )
            }
            Encoding::Packed(q, t) => {
                let bits = match q.bits {
                    2 => PackedBits::Two,
                    4 => PackedBits::Four,
                    8 => PackedBits::Eight,
                    _ => bail!("unsupported expert bit width"),
                };
                ensure!(
                    h.is_multiple_of(q.group_size as usize)
                        && m.is_multiple_of(q.group_size as usize),
                    "expert dimensions are not aligned to quantization groups"
                );
                (
                    bits,
                    match t {
                        Dtype::Uint8 => 1,
                        Dtype::Float32 => 4,
                        _ => 2,
                    },
                    q,
                )
            }
        };
        let group = params.group_size as usize;
        let mut layout = ExpertPackLayout::new_with_kind(
            "safetensors".into(),
            layers.len(),
            n,
            h,
            m,
            group,
            bits,
            layers,
            format.kind(),
        );
        let mut stride = 0;
        let r = &mut layout.record;
        let mut projections = Vec::new();
        for (proj, w, s, b, rows, cols) in [
            (
                ProjectionKind::Gate,
                &mut r.gate_weight,
                &mut r.gate_scales,
                &mut r.gate_biases,
                m,
                h,
            ),
            (
                ProjectionKind::Up,
                &mut r.up_weight,
                &mut r.up_scales,
                &mut r.up_biases,
                m,
                h,
            ),
            (
                ProjectionKind::Down,
                &mut r.down_weight,
                &mut r.down_scales,
                &mut r.down_biases,
                h,
                m,
            ),
        ] {
            if proj == ProjectionKind::Gate && layout.kind == ExpertPackKind::Plain {
                continue;
            }
            let dense = matches!(enc, Encoding::Dense(..));
            let wc = if dense {
                cols
            } else {
                cols / bits.pack_factor()
            };
            let mut fields = Vec::new();
            for (field, c, width, bytes) in [
                (ComponentField::Weight, w, wc, if dense { unit } else { 4 }),
                (
                    ComponentField::Scales,
                    s,
                    if dense { 0 } else { cols / group },
                    unit,
                ),
                (
                    ComponentField::Biases,
                    b,
                    if dense || params.mode != QuantizedMode::Affine {
                        0
                    } else {
                        cols / group
                    },
                    unit,
                ),
            ] {
                let size = rows * width * bytes;
                *c = ExpertComponent {
                    offset: stride,
                    size,
                    shape: vec![rows, width],
                };
                if size > 0 {
                    fields.push((field, width, size));
                    stride += size;
                }
            }
            projections.push((proj, rows, fields));
        }
        ensure!(
            stride > 0 && stride < i32::MAX as usize - 16384,
            "expert record too large for MLX"
        );
        layout.expert_size = stride;
        let mut records = HashMap::new();
        for &layer in &layout.moe_layer_indices {
            for e in 0..n {
                let mut ranges = Vec::new();
                for &(proj, rows, ref fields) in &projections {
                    for &(field, width, size) in fields {
                        let src = format.resolve_source(layer, e, proj, field, h, m);
                        let key = &src.key;
                        let t = tensors.get(key).with_context(|| format!("missing {key}"))?;
                        if field == ComponentField::Weight {
                            ensure!(
                                encoding(&tensors, key, &format, quant.as_ref())? == enc,
                                "mixed expert encodings at {key}"
                            );
                        }
                        let fused = matches!(format, ExpertTensorLayout::FusedGateUp { .. })
                            && proj != ProjectionKind::Down;
                        let mult = if fused { 2 } else { 1 };
                        let mut shape = if matches!(enc, Encoding::Dense(_, Order::Transposed)) {
                            vec![width, rows * mult]
                        } else {
                            vec![rows * mult, width]
                        };
                        let count = if src.slice.is_some() {
                            shape.insert(0, n);
                            n
                        } else {
                            1
                        };
                        let total = size
                            .checked_mul(mult)
                            .and_then(|v| v.checked_mul(count))
                            .context("tensor size overflow")?;
                        let (a, b) = t.info.data_offsets;
                        ensure!(
                            t.info.shape == shape && b - a == total,
                            "{key}: expected {shape:?} with {total} bytes, got {:?}",
                            t.info.shape
                        );
                        // Fused matrices are contiguous in the record. Transposed and
                        // interleaved gate/up pairs are separated by MLX views later.
                        let index = if src.slice.is_some() {
                            e * mult + usize::from(fused && proj == ProjectionKind::Up)
                        } else {
                            0
                        };
                        ranges.push(Range {
                            file: t.file.clone(),
                            offset: t.offset + (index * size) as u64,
                            size,
                        });
                    }
                }
                records.insert((layer, e), ranges);
            }
        }
        Ok((
            Self {
                records,
                stride,
                encoding: enc,
                pool: ExpertIoPool::new(),
            },
            layout,
            params,
        ))
    }

    /// # Safety
    /// Slots must be distinct writable records of at least stride bytes until return.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn read_slots(
        &self,
        layer: usize,
        slots: &[(usize, usize)],
        dst: *mut u8,
    ) -> std::io::Result<()> {
        let mut requests = Vec::new();
        for &(slot, id) in slots {
            let ranges = self
                .records
                .get(&(layer, id))
                .ok_or_else(|| std::io::Error::other(format!("unknown expert {layer}/{id}")))?;
            let mut pos = slot * self.stride;
            for range in ranges {
                requests.push(IoReadRequest {
                    file: range.file.clone(),
                    offset: range.offset,
                    dst_addr: dst.wrapping_add(pos) as usize,
                    size: range.size,
                });
                pos += range.size;
            }
            debug_assert_eq!(pos, (slot + 1) * self.stride);
        }
        // SAFETY: each record consists of validated disjoint ranges and all
        // reads finish before the caller can reuse the slab.
        unsafe { self.pool.submit_scatter_reads(&requests) }?.finish()
    }
}
