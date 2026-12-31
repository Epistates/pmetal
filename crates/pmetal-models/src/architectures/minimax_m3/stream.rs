//! Read original MiniMax shards by byte range. The resident loader and
//! expert reader use the same index, without mapping the entire checkpoint.
use super::{MiniMaxM3Config, canonicalize_minimax_m3_key};
use crate::{
    expert_io::{ExpertIoPool, IoReadRequest},
    expert_layout::{ExpertComponent, ExpertPackLayout, PackedBits},
    loader::validate_shard_path,
    pack_experts::ShardReader,
};
use anyhow::{Context, Result, ensure};
use pmetal_core::safetensors_index::{INDEX_FILE, ShardIndex};
use pmetal_runtime::{compat::Array, dtype};
use safetensors::Dtype;
use std::{collections::HashMap, fs::File, path::Path, sync::Arc};

#[derive(Debug)]
struct Span {
    file: Arc<File>,
    offset: u64,
    size: usize,
    dtype: Dtype,
    shape: Vec<usize>,
}

impl Span {
    fn request(&self, dst: *mut u8) -> IoReadRequest {
        IoReadRequest {
            file: self.file.clone(),
            offset: self.offset,
            dst_addr: dst as usize,
            size: self.size,
        }
    }
    fn read(&self, pool: &ExpertIoPool, dst: &mut [u8]) -> Result<()> {
        ensure!(dst.len() == self.size, "incorrect read size");
        pool.parallel_read_into_slices(&self.file, &[self.offset], &mut [dst], self.size)?;
        Ok(())
    }
}

fn spans(dir: &Path, experts: bool) -> Result<HashMap<String, Span>> {
    let index = (!dir.join("model.safetensors").is_file())
        .then(|| ShardIndex::read(&dir.join(INDEX_FILE)))
        .transpose()?;
    let files = index
        .as_ref()
        .map_or_else(|| vec!["model.safetensors"], ShardIndex::shards);
    let mut spans = HashMap::new();
    for name in files {
        let reader = ShardReader::open(&validate_shard_path(dir, name)?)?;
        let len = reader.file.metadata()?.len();
        let file = Arc::new(reader.file);
        for (key, t) in reader.tensors {
            if index
                .as_ref()
                .is_some_and(|idx| idx.shard_of(&key) != Some(name))
                || [
                    "vision_tower.",
                    "multi_modal_projector.",
                    "patch_merge_mlp.",
                ]
                .iter()
                .any(|p| key.starts_with(p))
            {
                continue;
            }
            let key = canonicalize_minimax_m3_key(&key);
            if key.contains(".mlp.experts.") != experts {
                continue;
            }
            let (start, end) = t.data_offsets;
            let size = end.checked_sub(start).context("invalid tensor range")?;
            let offset = reader
                .data_offset
                .checked_add(start as u64)
                .context("tensor offset overflow")?;
            ensure!(
                offset <= len && size as u64 <= len - offset,
                "truncated tensor {key} in {name}"
            );
            let span = Span {
                file: file.clone(),
                offset,
                size,
                dtype: t.dtype,
                shape: t.shape,
            };
            ensure!(
                spans.insert(key.clone(), span).is_none(),
                "duplicate MiniMax parameter {key}"
            );
        }
    }
    Ok(spans)
}

pub(super) fn resident(dir: &Path) -> Result<HashMap<String, Array>> {
    let pool = ExpertIoPool::new();
    let mut tensors = HashMap::new();
    let mut entries: Vec<_> = spans(dir, false)?.into_iter().collect();
    entries.sort_by_key(|(_, s)| (Arc::as_ptr(&s.file), s.offset));
    for (key, s) in entries {
        let (ty, unit) = match s.dtype {
            Dtype::F32 => (dtype::F32, 4),
            Dtype::BF16 => (dtype::BF16, 2),
            Dtype::F16 => (dtype::F16, 2),
            Dtype::U8 | Dtype::F8_E4M3 => (dtype::U8, 1),
            _ => anyhow::bail!("unsupported resident dtype for {key}"),
        };
        ensure!(
            s.shape
                .iter()
                .try_fold(unit, |n: usize, &x| n.checked_mul(x))
                == Some(s.size),
            "invalid shape for {key}"
        );
        let mut shape = s
            .shape
            .iter()
            .map(|&x| i32::try_from(x))
            .collect::<Result<Vec<_>, _>>()?;
        let mut bytes = vec![0; s.size];
        s.read(&pool, &mut bytes)?;
        let value = if let Some(last) = shape.last_mut() {
            *last = last
                .checked_mul(unit as i32)
                .context("tensor byte width overflow")?;
            Array::from_u8_slice(&bytes, &shape).view(ty)
        } else {
            // 0-D scalar tensor: reinterpret `unit` bytes and squeeze back to rank-0.
            Array::from_u8_slice(&bytes, &[unit as i32])
                .view(ty)
                .reshape(&[])
        };
        tensors.insert(key, value);
    }
    Ok(tensors)
}

#[derive(Debug)]
struct Projection {
    weight: Span,
    scales: Span,
    factor: f32,
}

#[derive(Debug)]
pub(crate) struct ExpertStream {
    records: HashMap<(usize, usize), Vec<Projection>>,
    pool: ExpertIoPool,
    size: usize,
}

// Global scales are interleaved with four-byte activation scales in release
// shards. Read adjacent entries together without touching matrix payloads.
fn read_factors(
    spans: &HashMap<String, Span>,
    pool: &ExpertIoPool,
) -> Result<HashMap<String, f32>> {
    let mut items: Vec<_> = spans
        .iter()
        .filter(|(key, _)| key.ends_with(".weight_global_scale"))
        .collect();
    items.sort_unstable_by_key(|(_, s)| (Arc::as_ptr(&s.file), s.offset));
    let mut factors = HashMap::with_capacity(items.len());
    for group in
        items.chunk_by(|(_, a), (_, b)| Arc::ptr_eq(&a.file, &b.file) && b.offset - a.offset <= 8)
    {
        let first = group[0].1;
        let len = (group[group.len() - 1].1.offset - first.offset) as usize + 4;
        let mut bytes = vec![0; len];
        pool.parallel_read_into_slices(&first.file, &[first.offset], &mut [&mut bytes], len)?;
        for &(key, span) in group {
            ensure!(
                span.dtype == Dtype::F32 && span.shape.is_empty() && span.size == 4,
                "invalid {key}"
            );
            let start = (span.offset - first.offset) as usize;
            let d = f32::from_le_bytes(bytes[start..start + 4].try_into()?);
            ensure!(
                d > 0. && d.is_finite() && d.recip().is_finite(),
                "invalid {key}"
            );
            factors.insert(key.clone(), d.recip());
        }
    }
    Ok(factors)
}

impl ExpertStream {
    pub(crate) fn open(dir: &Path, cfg: &MiniMaxM3Config) -> Result<(Self, ExpertPackLayout)> {
        let (h, m, n) = (
            cfg.hidden_size as usize,
            cfg.get_moe_intermediate_size() as usize,
            cfg.num_local_experts as usize,
        );
        ensure!(
            h.is_multiple_of(16)
                && m.is_multiple_of(16)
                && h > 0
                && m > 0
                && h.checked_mul(m).is_some_and(|v| v <= i32::MAX as usize),
            "invalid NVFP4 expert geometry"
        );
        let layers: Vec<_> = (0..cfg.num_hidden_layers as usize)
            .filter(|&i| cfg.use_moe_at(i))
            .collect();
        let mut layout = ExpertPackLayout::new(
            "MiniMax M3.1 Flash NVFP4".into(),
            layers.len(),
            n,
            h,
            m,
            16,
            PackedBits::Four,
            layers,
        );
        // The third component holds a single multiplicative factor in place of affine biases.
        let mut offset = 0;
        let r = &mut layout.record;
        for (w, s, b) in [
            (&mut r.gate_weight, &mut r.gate_scales, &mut r.gate_biases),
            (&mut r.up_weight, &mut r.up_scales, &mut r.up_biases),
            (&mut r.down_weight, &mut r.down_scales, &mut r.down_biases),
        ] {
            w.offset = offset;
            offset += w.size;
            s.offset = offset;
            s.size = h * m / 16;
            offset += s.size;
            *b = ExpertComponent {
                offset,
                size: 4,
                shape: vec![1],
            };
            offset += 4;
        }
        layout.expert_size = offset;
        ensure!(
            offset
                .checked_mul(cfg.num_experts_per_tok as usize)
                .is_some_and(|v| v < i32::MAX as usize - 16384),
            "expert route exceeds MLX slab limit"
        );
        let mut spans = spans(dir, true)?;
        let mut records = HashMap::new();
        let pool = ExpertIoPool::new();
        let factors = read_factors(&spans, &pool)?;
        for &layer in &layout.moe_layer_indices {
            for e in 0..n {
                let mut record = Vec::with_capacity(3);
                for (src, rows, cols) in [("w1", m, h), ("w3", m, h), ("w2", h, m)] {
                    let base = format!("model.layers.{layer}.mlp.experts.{e}.{src}");
                    let mut take = |suffix: &str, ty, shape: &[usize], size| -> Result<Span> {
                        let key = format!("{base}.{suffix}");
                        let span = spans
                            .remove(&key)
                            .with_context(|| format!("missing {key}"))?;
                        ensure!(
                            span.dtype == ty && span.shape == shape && span.size == size,
                            "invalid {key}"
                        );
                        Ok(span)
                    };
                    let weight = take("weight_packed", Dtype::U8, &[rows, cols / 2], h * m / 2)?;
                    let scales = take(
                        "weight_scale",
                        Dtype::F8_E4M3,
                        &[rows, cols / 16],
                        h * m / 16,
                    )?;
                    let key = format!("{base}.weight_global_scale");
                    let factor = *factors
                        .get(&key)
                        .with_context(|| format!("missing {key}"))?;
                    spans.remove(&key);
                    spans.remove(&format!("{base}.input_global_scale"));
                    record.push(Projection {
                        weight,
                        scales,
                        factor,
                    });
                }
                records.insert((layer, e), record);
            }
        }
        if let Some(key) = spans.keys().next() {
            anyhow::bail!("unexpected expert tensor {key}")
        }
        Ok((
            Self {
                records,
                pool,
                size: offset,
            },
            layout,
        ))
    }

    /// Validate that `slots` has distinct slot indices and compute checked offsets.
    fn validate_slots(&self, slots: &[(usize, usize)]) -> std::io::Result<()> {
        let mut seen = Vec::with_capacity(slots.len());
        for &(slot, _) in slots {
            let start = slot.checked_mul(self.size).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("slot index {slot} overflows record size {}", self.size),
                )
            })?;
            start.checked_add(self.size).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("slot range for slot {slot} overflows usize"),
                )
            })?;
            seen.push(slot);
        }
        seen.sort_unstable();
        for pair in seen.windows(2) {
            if pair[0] == pair[1] {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("overlapping duplicate expert slot {}", pair[0]),
                ));
            }
        }
        Ok(())
    }

    /// Bounds-checked safe wrapper around [`Self::read_slots`].
    #[cfg(test)]
    #[allow(unsafe_code)]
    pub(crate) fn read_slots_checked(
        &self,
        layer: usize,
        slots: &[(usize, usize)],
        dst: &mut [u8],
    ) -> std::io::Result<()> {
        self.validate_slots(slots)?;
        for &(slot, _) in slots {
            let end = slot
                .checked_mul(self.size)
                .and_then(|start| start.checked_add(self.size))
                .ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "slot offset overflow")
                })?;
            if end > dst.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "slot {slot} end {end} exceeds destination buffer {}",
                        dst.len()
                    ),
                ));
            }
        }
        // SAFETY: validate_slots proved distinct slots and the loop above proved every
        // [slot*size, (slot+1)*size) lies within `dst`.
        unsafe { self.read_slots(layer, slots, dst.as_mut_ptr()) }
    }

    /// # Safety
    /// Each slot must refer to a distinct, writable record in dst until return.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn read_slots(
        &self,
        layer: usize,
        slots: &[(usize, usize)],
        dst: *mut u8,
    ) -> std::io::Result<()> {
        self.validate_slots(slots)?;
        let mut requests = Vec::with_capacity(6 * slots.len());
        for &(slot, id) in slots {
            let projections = self
                .records
                .get(&(layer, id))
                .ok_or_else(|| std::io::Error::other(format!("unknown expert {layer}/{id}")))?;
            let mut pos = slot.checked_mul(self.size).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "slot offset overflow")
            })?;
            for p in projections {
                for span in [&p.weight, &p.scales] {
                    requests.push(span.request(dst.wrapping_add(pos)));
                    pos += span.size;
                }
                // SAFETY: validated record sizes reserve four bytes immediately after each scale table.
                unsafe { dst.add(pos).cast::<f32>().write_unaligned(p.factor) };
                pos += 4;
            }
            debug_assert_eq!(pos, (slot + 1) * self.size);
        }
        // SAFETY: records are disjoint, and finish drains all writes before returning.
        unsafe { self.pool.submit_scatter_reads(&requests) }?.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture(dir: &Path, divisor: f32) -> MiniMaxM3Config {
        let config: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/minimax_sparse.json"))
                .unwrap();
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut add = |key: String, ty: &str, shape: &[usize], bytes: &[u8]| {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                key,
                json!({"dtype":ty,"shape":shape,"data_offsets":[start,data.len()]}),
            );
        };
        add(
            "language_model.model.norm.weight".into(),
            "BF16",
            &[2],
            &[128, 63, 0, 64],
        );
        for e in 0..4 {
            for w in 1..=3 {
                let base =
                    format!("language_model.model.layers.1.block_sparse_moe.experts.{e}.w{w}");
                add(
                    format!("{base}.weight_global_scale"),
                    "F32",
                    &[],
                    &(divisor * (e + 1) as f32).to_le_bytes(),
                );
                add(
                    format!("{base}.input_global_scale"),
                    "F32",
                    &[],
                    &1f32.to_le_bytes(),
                );
            }
        }
        for e in 0..4 {
            for w in 1..=3 {
                let base =
                    format!("language_model.model.layers.1.block_sparse_moe.experts.{e}.w{w}");
                add(
                    format!("{base}.weight_packed"),
                    "U8",
                    &[32, 16],
                    &[e * 10 + w; 512],
                );
                add(
                    format!("{base}.weight_scale"),
                    "F8_E4M3",
                    &[32, 2],
                    &[0x38; 64],
                );
            }
        }
        let mut json = serde_json::to_vec(&header).unwrap();
        json.resize(json.len().next_multiple_of(8), b' ');
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend(json);
        file.extend(data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        serde_json::from_value(config["text_config"].clone()).unwrap()
    }

    #[test]
    fn stream_reads_only_routed_records_in_gate_up_down_order() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let cfg = fixture(dir, 2.);
        let mut base = resident(dir).unwrap();
        assert_eq!(base.len(), 1);
        assert_eq!(
            base.get_mut("model.norm.weight")
                .unwrap()
                .as_type::<f32>()
                .to_f32_vec(2)
                .unwrap(),
            [1., 2.]
        );
        let (src, layout) = ExpertStream::open(dir, &cfg).unwrap();
        assert_eq!(layout.expert_size, 3 * 580);
        let mut bytes = vec![0; 3 * layout.expert_size];
        // SAFETY: slots zero and two each own one complete, disjoint record.
        #[allow(unsafe_code)]
        unsafe { src.read_slots(1, &[(0, 3), (2, 1)], bytes.as_mut_ptr()) }.unwrap();
        for (slot, expert) in [(0, 3), (2, 1)] {
            for (index, w) in [1, 3, 2].into_iter().enumerate() {
                let start = slot * layout.expert_size + index * 580;
                assert_eq!(&bytes[start..start + 512], &[expert * 10 + w; 512]);
                assert_eq!(&bytes[start + 512..start + 576], &[0x38; 64]);
                assert_eq!(
                    &bytes[start + 576..start + 580],
                    &(0.5f32 / f32::from(expert + 1)).to_ne_bytes()
                );
            }
        }
        assert!(
            bytes[layout.expert_size..2 * layout.expert_size]
                .iter()
                .all(|&v| v == 0)
        );
    }

    #[test]
    fn stream_rejects_bad_divisors_and_truncated_files_before_routing() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let cfg = fixture(dir, 0.);
        assert!(
            ExpertStream::open(dir, &cfg)
                .unwrap_err()
                .to_string()
                .contains("weight_global_scale")
        );
        fixture(dir, 1.);
        let path = dir.join("model.safetensors");
        let file = File::options().write(true).open(path).unwrap();
        file.set_len(file.metadata().unwrap().len() - 1).unwrap();
        let err = format!("{:#}", ExpertStream::open(dir, &cfg).unwrap_err());
        assert!(
            err.contains("truncated") || err.contains("payload length does not match header"),
            "unexpected truncation error: {err}"
        );
    }

    #[test]
    fn read_slots_checked_rejects_overlap_and_short_buffer() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let cfg = fixture(dir, 2.);
        let (src, layout) = ExpertStream::open(dir, &cfg).unwrap();
        let mut buf = vec![0u8; 2 * layout.expert_size];
        let dup_err = src
            .read_slots_checked(1, &[(0, 1), (0, 2)], &mut buf)
            .unwrap_err();
        assert!(dup_err.to_string().contains("overlapping"));
        let oob_err = src.read_slots_checked(1, &[(2, 1)], &mut buf).unwrap_err();
        assert!(oob_err.to_string().contains("exceeds"));
    }
}
