//! Offline distillation with logit caching and compression.
//!
//! Offline distillation pre-computes teacher logits and stores them on disk,
//! allowing the student to train without running the teacher model during training.
//! This is memory-efficient and allows using larger teachers.
//!
//! # Compression Methods
//!
//! - **TopK**: Only store the top-k logits per token (e.g., top-128 out of 150k vocab),
//!   as `(value, index)` pairs. Read back sparse with [`LogitCache::load_sequence_sparse`]
//!   and fed to [`SparseKlLoss`](crate::losses::SparseKlLoss), no dense
//!   `[tokens, vocab]` teacher is ever formed.
//! - **Sampled**: Random-Sampling KD (Anshumann et al., ACL 2025). Draw a few
//!   tokens per position from the teacher's distribution and keep the distinct
//!   ones with their frequencies ([`SparseTargets`]). Their empirical
//!   distribution is an *unbiased* estimate of the teacher, where the top-k's
//!   is biased toward its head; about twelve draws match full distillation.
//!   The draws are taken at one temperature, which the loss must then use.
//! - **Int8**: Quantize full logits to 8-bit codes with a scale and offset per token.
//! - **Int4**: Quantize full logits to 4-bit codes with a scale and offset per token.
//!
//! TopK is typically the best choice, as most probability mass is in the top few tokens.
//!
//! Logits that are not finite are refused by the quantizers (a NaN means the
//! teacher forward diverged, and an infinity would set the scale of its row);
//! the top-k path rejects NaN and accepts `-inf` (a masked token is simply
//! never in the top k).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read as _, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError, RwLock};

use memmap2::Mmap;
use pmetal_runtime::compat::{Array, Dtype, ops, random};
use serde::{Deserialize, Serialize};

use crate::{CompressionMethod, DistillError, Result};

/// Dense fill for the logits a top-k cache did not keep: after a softmax their
/// probability is exactly zero, so the kept entries are renormalized among
/// themselves.
const MASKED_LOGIT: f32 = -1e10;

/// Magic bytes identifying a PMetal sharded binary logit-cache file (`shard_XXXXXX.pmcache`).
pub const SHARD_MAGIC: [u8; 8] = *b"PMLOGIT1";

/// Current binary format version for sharded mmap logit-cache files.
pub const SHARD_FORMAT_VERSION: u32 = 1;

/// Default maximum shard file size before rolling over to the next shard (512 MiB).
pub const DEFAULT_MAX_SHARD_BYTES: u64 = 512 * 1024 * 1024;

const SHARD_HEADER_LEN: usize = 48;
const SHARD_INDEX_ENTRY_LEN: usize = 24;
const SHARD_FILE_PREFIX: &str = "shard_";
const SHARD_FILE_EXT: &str = "pmcache";
const WRITER_LOCK_FILE: &str = ".writer.lock";

fn unique_tmp_path(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("{stem}.{}.{seq}.{ext}", std::process::id()))
}

fn sync_dir(dir: &Path) -> Result<()> {
    File::open(dir)?.sync_all()?;
    Ok(())
}

const RECORD_TAG_FULL: u8 = 1;
const RECORD_TAG_TOPK_SPARSE: u8 = 2;
const RECORD_TAG_INT8_PER_TOKEN: u8 = 3;
const RECORD_TAG_INT4_PER_TOKEN: u8 = 4;
const RECORD_TAG_SAMPLED: u8 = 5;
const RECORD_TAG_LEGACY_BITCODE: u8 = 6;

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Standard IEEE 802.3 CRC-32 checksum used for shard header, index, and record integrity.
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ShardIndexEntry {
    sequence_id: u64,
    offset: u64,
    length: u32,
    crc32: u32,
}

impl ShardIndexEntry {
    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.sequence_id.to_le_bytes());
        out.extend_from_slice(&self.offset.to_le_bytes());
        out.extend_from_slice(&self.length.to_le_bytes());
        out.extend_from_slice(&self.crc32.to_le_bytes());
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < SHARD_INDEX_ENTRY_LEN {
            return Err(DistillError::LogitCache(
                "truncated shard index entry".to_string(),
            ));
        }
        Ok(Self {
            sequence_id: u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
            offset: u64::from_le_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]),
            length: u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            crc32: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
        })
    }
}

fn push_shape(out: &mut Vec<u8>, shape: &[i32]) -> Result<()> {
    let ndim = u8::try_from(shape.len()).map_err(|_| {
        DistillError::LogitCache(format!("logit tensor rank {} exceeds u8::MAX", shape.len()))
    })?;
    out.push(ndim);
    for &dim in shape {
        out.extend_from_slice(&dim.to_le_bytes());
    }
    Ok(())
}

fn push_f32_slice(out: &mut Vec<u8>, vals: &[f32]) {
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    out.reserve(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_i32_slice_raw(out: &mut Vec<u8>, vals: &[i32]) {
    out.reserve(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_f32_slice_raw(out: &mut Vec<u8>, vals: &[f32]) {
    out.reserve(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn encode_binary_record(compressed: &CompressedLogits) -> Result<Vec<u8>> {
    compressed.validate()?;
    let mut out = Vec::new();
    match compressed {
        CompressedLogits::Full { data, shape } => {
            out.push(RECORD_TAG_FULL);
            push_shape(&mut out, shape)?;
            push_f32_slice(&mut out, data);
        }
        CompressedLogits::TopKSparse {
            values,
            indices,
            k,
            shape,
        } => {
            let k_u32 = u32::try_from(*k)
                .map_err(|_| DistillError::LogitCache(format!("TopKSparse k={k} exceeds u32")))?;
            out.push(RECORD_TAG_TOPK_SPARSE);
            push_shape(&mut out, shape)?;
            out.extend_from_slice(&k_u32.to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            push_f32_slice_raw(&mut out, values);
            push_i32_slice_raw(&mut out, indices);
        }
        CompressedLogits::Int8PerToken {
            quant,
            per_token_meta,
            shape,
        } => {
            out.push(RECORD_TAG_INT8_PER_TOKEN);
            push_shape(&mut out, shape)?;
            out.extend_from_slice(&(quant.len() as u64).to_le_bytes());
            out.extend_from_slice(quant);
            push_f32_slice(&mut out, per_token_meta);
        }
        CompressedLogits::Int4PerToken {
            packed,
            per_token_meta,
            shape,
        } => {
            out.push(RECORD_TAG_INT4_PER_TOKEN);
            push_shape(&mut out, shape)?;
            out.extend_from_slice(&(packed.len() as u64).to_le_bytes());
            out.extend_from_slice(packed);
            push_f32_slice(&mut out, per_token_meta);
        }
        CompressedLogits::Sampled {
            probs,
            indices,
            slots,
            shape,
            temperature,
        } => {
            let slots_u32 = u32::try_from(*slots).map_err(|_| {
                DistillError::LogitCache(format!("Sampled slots={slots} exceeds u32"))
            })?;
            out.push(RECORD_TAG_SAMPLED);
            push_shape(&mut out, shape)?;
            out.extend_from_slice(&slots_u32.to_le_bytes());
            out.extend_from_slice(&temperature.to_le_bytes());
            out.extend_from_slice(&(probs.len() as u64).to_le_bytes());
            push_f32_slice_raw(&mut out, probs);
            push_i32_slice_raw(&mut out, indices);
        }
        CompressedLogits::TopK { .. }
        | CompressedLogits::Int8 { .. }
        | CompressedLogits::Int4 { .. } => {
            let encoded =
                bitcode::serialize(compressed).map_err(|e| DistillError::Bitcode(Box::new(e)))?;
            out.push(RECORD_TAG_LEGACY_BITCODE);
            out.extend_from_slice(&(encoded.len() as u64).to_le_bytes());
            out.extend_from_slice(&encoded);
        }
    }
    Ok(out)
}

struct SliceCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SliceCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| DistillError::LogitCache("shard record offset overflow".to_string()))?;
        if end > self.bytes.len() {
            return Err(DistillError::LogitCache(format!(
                "truncated shard record: needed {len} bytes at offset {}, total {}",
                self.pos,
                self.bytes.len()
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_usize_len(&mut self, what: &str) -> Result<usize> {
        let raw = self.read_u64()?;
        usize::try_from(raw)
            .map_err(|_| DistillError::LogitCache(format!("{what} length {raw} overflows usize")))
    }

    fn read_shape(&mut self) -> Result<Vec<i32>> {
        let ndim = usize::from(self.read_u8()?);
        let raw = self.take(checked_mul(ndim, 4, "shape")?)?;
        let mut shape = Vec::with_capacity(ndim);
        for chunk in raw.as_chunks::<4>().0 {
            shape.push(i32::from_le_bytes(*chunk));
        }
        Ok(shape)
    }

    fn read_f32_vec(&mut self, count: usize, what: &str) -> Result<Vec<f32>> {
        let raw = self.take(checked_mul(count, 4, what)?)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
        Ok(out)
    }

    fn read_i32_vec(&mut self, count: usize, what: &str) -> Result<Vec<i32>> {
        let raw = self.take(checked_mul(count, 4, what)?)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.as_chunks::<4>().0 {
            out.push(i32::from_le_bytes(*chunk));
        }
        Ok(out)
    }
}

fn decode_binary_record(bytes: &[u8]) -> Result<CompressedLogits> {
    let mut cur = SliceCursor::new(bytes);
    let tag = cur.read_u8()?;
    let decoded = match tag {
        RECORD_TAG_FULL => {
            let shape = cur.read_shape()?;
            let count = cur.read_usize_len("Full")?;
            let data = cur.read_f32_vec(count, "Full")?;
            CompressedLogits::Full { data, shape }
        }
        RECORD_TAG_TOPK_SPARSE => {
            let shape = cur.read_shape()?;
            let k = cur.read_u32()? as usize;
            let count = cur.read_usize_len("TopKSparse")?;
            let values = cur.read_f32_vec(count, "TopKSparse values")?;
            let indices = cur.read_i32_vec(count, "TopKSparse indices")?;
            CompressedLogits::TopKSparse {
                values,
                indices,
                k,
                shape,
            }
        }
        RECORD_TAG_INT8_PER_TOKEN => {
            let shape = cur.read_shape()?;
            let quant_len = cur.read_usize_len("Int8PerToken quant")?;
            let quant = cur.take(quant_len)?.to_vec();
            let meta_len = cur.read_usize_len("Int8PerToken meta")?;
            let per_token_meta = cur.read_f32_vec(meta_len, "Int8PerToken meta")?;
            CompressedLogits::Int8PerToken {
                quant,
                per_token_meta,
                shape,
            }
        }
        RECORD_TAG_INT4_PER_TOKEN => {
            let shape = cur.read_shape()?;
            let packed_len = cur.read_usize_len("Int4PerToken packed")?;
            let packed = cur.take(packed_len)?.to_vec();
            let meta_len = cur.read_usize_len("Int4PerToken meta")?;
            let per_token_meta = cur.read_f32_vec(meta_len, "Int4PerToken meta")?;
            CompressedLogits::Int4PerToken {
                packed,
                per_token_meta,
                shape,
            }
        }
        RECORD_TAG_SAMPLED => {
            let shape = cur.read_shape()?;
            let slots = cur.read_u32()? as usize;
            let temperature = cur.read_f32()?;
            let count = cur.read_usize_len("Sampled")?;
            let probs = cur.read_f32_vec(count, "Sampled probs")?;
            let indices = cur.read_i32_vec(count, "Sampled indices")?;
            CompressedLogits::Sampled {
                probs,
                indices,
                slots,
                shape,
                temperature,
            }
        }
        RECORD_TAG_LEGACY_BITCODE => {
            let len = cur.read_usize_len("LegacyBitcode")?;
            let payload = cur.take(len)?;
            bitcode::deserialize(payload).map_err(|e| DistillError::Bitcode(Box::new(e)))?
        }
        other => {
            return Err(DistillError::LogitCache(format!(
                "unknown sharded logit record tag {other}"
            )));
        }
    };
    if cur.pos != bytes.len() {
        return Err(DistillError::LogitCache(format!(
            "trailing {} bytes in sharded logit record",
            bytes.len() - cur.pos
        )));
    }
    decoded.validate()?;
    Ok(decoded)
}

fn parse_shard_id_from_name(file_name: &str) -> Option<u32> {
    let stem = file_name.strip_prefix(SHARD_FILE_PREFIX)?;
    let num = stem.strip_suffix(&format!(".{SHARD_FILE_EXT}"))?;
    num.parse::<u32>().ok()
}

fn discover_shard_files(cache_dir: &Path) -> Result<Vec<(u32, PathBuf)>> {
    let mut found = Vec::new();
    if !cache_dir.is_dir() {
        return Ok(found);
    }
    for entry in std::fs::read_dir(cache_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if let Some(shard_id) = parse_shard_id_from_name(&name) {
            found.push((shard_id, path));
        }
    }
    found.sort_by_key(|(id, _)| *id);
    Ok(found)
}

/// Sharded binary logit-cache writer producing mmap-friendly `shard_XXXXXX.pmcache`
/// files with fixed 48-byte headers, 8-byte aligned records, trailing offset
/// index tables, and IEEE CRC-32 checksums on header, index, and every record.
pub struct ShardedLogitCacheWriter {
    cache_dir: PathBuf,
    _lock_file: File,
    max_shard_bytes: u64,
    next_shard_id: u32,
    pending_buf: Vec<u8>,
    pending_entries: Vec<ShardIndexEntry>,
    pending_index: HashMap<usize, (usize, usize)>,
    flushed_shards: Vec<PathBuf>,
}

impl ShardedLogitCacheWriter {
    /// Create a writer targeting `cache_dir`, continuing after any existing
    /// `shard_XXXXXX.pmcache` shard IDs so previous shards are never clobbered.
    ///
    /// Acquires an exclusive non-blocking advisory lock on `.writer.lock` for
    /// the lifetime of the writer so concurrent writers cannot overwrite each
    /// other's shards.
    pub fn new(cache_dir: impl AsRef<Path>) -> Result<Self> {
        let cache_dir = cache_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&cache_dir)?;
        let lock_path = cache_dir.join(WRITER_LOCK_FILE);
        let lock_file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)?;
        lock_file.try_lock().map_err(|e| match e {
            std::fs::TryLockError::WouldBlock => DistillError::LogitCache(format!(
                "logit cache {} is already locked by another active writer",
                cache_dir.display()
            )),
            std::fs::TryLockError::Error(io) => DistillError::Io(io),
        })?;
        let existing = discover_shard_files(&cache_dir)?;
        let next_shard_id = existing
            .last()
            .map(|(id, _)| id.saturating_add(1))
            .unwrap_or(0);
        Ok(Self {
            cache_dir,
            _lock_file: lock_file,
            max_shard_bytes: DEFAULT_MAX_SHARD_BYTES,
            next_shard_id,
            pending_buf: Vec::new(),
            pending_entries: Vec::new(),
            pending_index: HashMap::new(),
            flushed_shards: existing.into_iter().map(|(_, p)| p).collect(),
        })
    }

    /// Override the soft maximum size of each shard file before rolling over.
    #[must_use]
    pub fn with_max_shard_bytes(mut self, max_bytes: u64) -> Self {
        self.max_shard_bytes = max_bytes.max(128);
        self
    }

    /// Append one compressed sequence to the active shard, rolling over to a
    /// new finalized shard automatically if adding this record would exceed
    /// `max_shard_bytes`.
    pub fn write_sequence(
        &mut self,
        sequence_id: usize,
        compressed: &CompressedLogits,
    ) -> Result<()> {
        let encoded = encode_binary_record(compressed)?;
        let encoded_len_u32 = u32::try_from(encoded.len()).map_err(|_| {
            DistillError::LogitCache(format!(
                "sequence {sequence_id} payload ({} bytes) exceeds 4 GiB shard record limit",
                encoded.len()
            ))
        })?;
        let projected_size = (SHARD_HEADER_LEN
            + self.pending_buf.len()
            + encoded.len()
            + 8
            + (self.pending_entries.len() + 1) * SHARD_INDEX_ENTRY_LEN)
            as u64;
        if !self.pending_entries.is_empty() && projected_size > self.max_shard_bytes {
            let _ = self.flush_shard()?;
        }

        // Pad record start to 8-byte alignment inside the shard file.
        while (SHARD_HEADER_LEN + self.pending_buf.len()) % 8 != 0 {
            self.pending_buf.push(0);
        }
        let buf_off = self.pending_buf.len();
        let file_off = (SHARD_HEADER_LEN + buf_off) as u64;
        let record_crc = crc32_ieee(&encoded);
        self.pending_buf.extend_from_slice(&encoded);
        self.pending_entries.push(ShardIndexEntry {
            sequence_id: sequence_id as u64,
            offset: file_off,
            length: encoded_len_u32,
            crc32: record_crc,
        });
        self.pending_index
            .insert(sequence_id, (buf_off, encoded.len()));
        Ok(())
    }

    /// Atomically flush the active in-memory shard to `shard_XXXXXX.pmcache`
    /// via a temporary file + `sync_all` + rename. Returns `Ok(None)` if no
    /// records are buffered.
    pub fn flush_shard(&mut self) -> Result<Option<PathBuf>> {
        if self.pending_entries.is_empty() {
            return Ok(None);
        }
        while (SHARD_HEADER_LEN + self.pending_buf.len()) % 8 != 0 {
            self.pending_buf.push(0);
        }
        let shard_id = self.next_shard_id;
        let record_count = u32::try_from(self.pending_entries.len()).map_err(|_| {
            DistillError::LogitCache("shard record_count exceeds u32::MAX".to_string())
        })?;
        let index_offset = (SHARD_HEADER_LEN + self.pending_buf.len()) as u64;

        let mut index_bytes =
            Vec::with_capacity(self.pending_entries.len() * SHARD_INDEX_ENTRY_LEN);
        for entry in &self.pending_entries {
            entry.encode(&mut index_bytes);
        }
        let index_crc = crc32_ieee(&index_bytes);

        let mut header = [0u8; SHARD_HEADER_LEN];
        header[0..8].copy_from_slice(&SHARD_MAGIC);
        header[8..12].copy_from_slice(&SHARD_FORMAT_VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&0u32.to_le_bytes()); // flags
        header[16..20].copy_from_slice(&shard_id.to_le_bytes());
        header[20..24].copy_from_slice(&record_count.to_le_bytes());
        header[24..32].copy_from_slice(&index_offset.to_le_bytes());
        header[32..36].copy_from_slice(&index_crc.to_le_bytes());
        let header_crc = crc32_ieee(&header[0..36]);
        header[36..40].copy_from_slice(&header_crc.to_le_bytes());
        header[40..48].copy_from_slice(&0u64.to_le_bytes()); // reserved

        let final_path = self
            .cache_dir
            .join(format!("{SHARD_FILE_PREFIX}{shard_id:06}.{SHARD_FILE_EXT}"));
        let tmp_path = unique_tmp_path(
            &self.cache_dir,
            &format!(".{SHARD_FILE_PREFIX}{shard_id:06}"),
            "tmp",
        );

        let write_res = (|| -> Result<()> {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::new(file);
            writer.write_all(&header)?;
            writer.write_all(&self.pending_buf)?;
            writer.write_all(&index_bytes)?;
            writer.flush()?;
            let inner = writer.into_inner().map_err(|e| e.into_error())?;
            inner.sync_all()?;
            std::fs::rename(&tmp_path, &final_path)?;
            sync_dir(&self.cache_dir)?;
            Ok(())
        })();
        if write_res.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
            return write_res.map(|()| None);
        }

        self.pending_buf.clear();
        self.pending_entries.clear();
        self.pending_index.clear();
        self.next_shard_id = self.next_shard_id.saturating_add(1);
        self.flushed_shards.push(final_path.clone());
        Ok(Some(final_path))
    }

    /// Flush any remaining buffered records and return all finalized shard paths.
    pub fn finish(mut self) -> Result<Vec<PathBuf>> {
        let _ = self.flush_shard()?;
        Ok(self.flushed_shards)
    }

    /// Read a sequence still buffered in the active (unflushed) shard.
    pub fn read_pending(&self, sequence_id: usize) -> Result<Option<CompressedLogits>> {
        let Some(&(off, len)) = self.pending_index.get(&sequence_id) else {
            return Ok(None);
        };
        let slice = self
            .pending_buf
            .get(off..off + len)
            .ok_or_else(|| DistillError::LogitCache("pending shard slice out of bounds".into()))?;
        Ok(Some(decode_binary_record(slice)?))
    }

    /// True if `sequence_id` is currently staged in the unflushed buffer.
    pub fn has_pending(&self, sequence_id: usize) -> bool {
        self.pending_index.contains_key(&sequence_id)
    }

    /// Finalized shard files known to this writer.
    pub fn flushed_shards(&self) -> &[PathBuf] {
        &self.flushed_shards
    }
}

struct MappedLogitShard {
    #[allow(dead_code)]
    path: PathBuf,
    mmap: Mmap,
}

/// Memory-mapped sharded binary logit-cache reader backed by `memmap2::Mmap`.
///
/// Validates magic, format version, header CRC-32, and index CRC-32 on open,
/// builds an in-memory `sequence_id -> (shard, offset, length, crc32)` index,
/// and serves sequence reads directly from mapped pages with per-record CRC-32
/// verification (zero `File::open`, zero `read_to_end`, zero `bitcode` on the
/// hot path).
pub struct ShardedLogitCacheReader {
    shards: Vec<MappedLogitShard>,
    index: HashMap<usize, (usize, ShardIndexEntry)>,
}

impl ShardedLogitCacheReader {
    /// Open and memory-map every `shard_XXXXXX.pmcache` file inside `cache_dir`.
    pub fn open(cache_dir: impl AsRef<Path>) -> Result<Self> {
        let discovered = discover_shard_files(cache_dir.as_ref())?;
        if discovered.is_empty() {
            return Err(DistillError::LogitCache(format!(
                "no sharded logit cache files (*.{SHARD_FILE_EXT}) found in {}",
                cache_dir.as_ref().display()
            )));
        }
        let paths: Vec<PathBuf> = discovered.into_iter().map(|(_, p)| p).collect();
        Self::open_files(&paths)
    }

    /// Open and memory-map an explicit ordered slice of shard files.
    pub fn open_files(paths: &[PathBuf]) -> Result<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();

        for path in paths {
            let file = File::open(path)?;
            // SAFETY: `file` is opened read-only and the resulting `Mmap` stays
            // immutable for the lifetime of `MappedLogitShard`. Shards are
            // written atomically via temp-file rename and are never truncated in
            // place while mapped.
            #[allow(unsafe_code)]
            let mmap = unsafe { Mmap::map(&file) }?;

            if mmap.len() < SHARD_HEADER_LEN {
                return Err(DistillError::LogitCache(format!(
                    "shard {} is truncated ({} bytes < {SHARD_HEADER_LEN}-byte header)",
                    path.display(),
                    mmap.len()
                )));
            }
            if mmap[0..8] != SHARD_MAGIC {
                return Err(DistillError::LogitCache(format!(
                    "shard {} has invalid magic bytes (corrupt or unsupported format)",
                    path.display()
                )));
            }
            let version = u32::from_le_bytes([mmap[8], mmap[9], mmap[10], mmap[11]]);
            if version != SHARD_FORMAT_VERSION {
                return Err(DistillError::LogitCache(format!(
                    "shard {} has unsupported format version {version} (expected {SHARD_FORMAT_VERSION})",
                    path.display()
                )));
            }
            let record_count =
                u32::from_le_bytes([mmap[20], mmap[21], mmap[22], mmap[23]]) as usize;
            let index_offset = u64::from_le_bytes([
                mmap[24], mmap[25], mmap[26], mmap[27], mmap[28], mmap[29], mmap[30], mmap[31],
            ]);
            let expected_index_crc = u32::from_le_bytes([mmap[32], mmap[33], mmap[34], mmap[35]]);
            let expected_header_crc = u32::from_le_bytes([mmap[36], mmap[37], mmap[38], mmap[39]]);

            let actual_header_crc = crc32_ieee(&mmap[0..36]);
            if actual_header_crc != expected_header_crc {
                return Err(DistillError::LogitCache(format!(
                    "shard {} failed header CRC check (expected {expected_header_crc:#010x}, got {actual_header_crc:#010x})",
                    path.display()
                )));
            }

            let idx_off = usize::try_from(index_offset).map_err(|_| {
                DistillError::LogitCache(format!(
                    "shard {} index_offset {index_offset} overflows usize",
                    path.display()
                ))
            })?;
            let index_len = checked_mul(record_count, SHARD_INDEX_ENTRY_LEN, "shard index")?;
            let index_end = idx_off.checked_add(index_len).ok_or_else(|| {
                DistillError::LogitCache(format!("shard {} index range overflow", path.display()))
            })?;
            if idx_off < SHARD_HEADER_LEN || index_end != mmap.len() {
                return Err(DistillError::LogitCache(format!(
                    "shard {} index table range {idx_off}..{index_end} does not match file size {}",
                    path.display(),
                    mmap.len()
                )));
            }

            let index_slice = &mmap[idx_off..index_end];
            let actual_index_crc = crc32_ieee(index_slice);
            if actual_index_crc != expected_index_crc {
                return Err(DistillError::LogitCache(format!(
                    "shard {} failed index CRC check (expected {expected_index_crc:#010x}, got {actual_index_crc:#010x})",
                    path.display()
                )));
            }

            let shard_vec_idx = shards.len();
            for chunk in index_slice.as_chunks::<SHARD_INDEX_ENTRY_LEN>().0 {
                let entry = ShardIndexEntry::decode(chunk)?;
                let rec_start = usize::try_from(entry.offset).map_err(|_| {
                    DistillError::LogitCache(format!(
                        "shard {} record offset overflow",
                        path.display()
                    ))
                })?;
                let rec_end = rec_start
                    .checked_add(entry.length as usize)
                    .ok_or_else(|| {
                        DistillError::LogitCache(format!(
                            "shard {} record length overflow",
                            path.display()
                        ))
                    })?;
                if rec_start < SHARD_HEADER_LEN || rec_end > idx_off {
                    return Err(DistillError::LogitCache(format!(
                        "shard {} record {} range {rec_start}..{rec_end} outside payload region {SHARD_HEADER_LEN}..{idx_off}",
                        path.display(),
                        entry.sequence_id
                    )));
                }
                let seq_id = usize::try_from(entry.sequence_id).map_err(|_| {
                    DistillError::LogitCache(format!(
                        "shard {} sequence_id {} overflows usize",
                        path.display(),
                        entry.sequence_id
                    ))
                })?;
                index.insert(seq_id, (shard_vec_idx, entry));
            }

            shards.push(MappedLogitShard {
                path: path.clone(),
                mmap,
            });
        }

        Ok(Self { shards, index })
    }

    /// Number of memory-mapped shard files open in this reader.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Number of unique sequences indexed across all open shards.
    pub fn sequence_count(&self) -> usize {
        self.index.len()
    }

    /// O(1) presence check for `sequence_id`.
    pub fn has_sequence(&self, sequence_id: usize) -> bool {
        self.index.contains_key(&sequence_id)
    }

    /// Read and CRC-verify `sequence_id` directly from its memory-mapped shard.
    pub fn read_compressed(&self, sequence_id: usize) -> Result<CompressedLogits> {
        let &(shard_idx, entry) = self.index.get(&sequence_id).ok_or_else(|| {
            DistillError::LogitCache(format!(
                "sequence_id {sequence_id} not found in sharded logit cache"
            ))
        })?;
        let start = entry.offset as usize;
        let end = start + entry.length as usize;
        let slice = &self.shards[shard_idx].mmap[start..end];
        let actual_crc = crc32_ieee(slice);
        if actual_crc != entry.crc32 {
            return Err(DistillError::LogitCache(format!(
                "sequence_id {sequence_id} failed payload CRC check (expected {:#010x}, got {actual_crc:#010x})",
                entry.crc32
            )));
        }
        decode_binary_record(slice)
    }
}

/// Cache for pre-computed teacher logits.
///
/// New caches store sequences in memory-mapped sharded binary files
/// (`shard_XXXXXX.pmcache`, see [`ShardedLogitCacheWriter`] /
/// [`ShardedLogitCacheReader`]), while retaining full read-back compatibility
/// for legacy per-sequence `seq_XXXXXX.bin` directories.
pub struct LogitCache {
    /// Path to the cache directory.
    cache_dir: PathBuf,
    /// Compression method used.
    compression: CompressionMethod,
    /// Number of top-k logits to keep (or draws per token when sampling).
    top_k: usize,
    /// Temperature of a `sampled` cache's draws.
    sampling_temperature: f32,
    /// Metadata about cached sequences.
    metadata: CacheMetadata,
    /// Memory-mapped sharded reader for finalized `shard_*.pmcache` files.
    sharded_reader: RwLock<Option<ShardedLogitCacheReader>>,
    /// Sharded writer active when writing new sequences into this cache.
    sharded_writer: Mutex<Option<ShardedLogitCacheWriter>>,
}

fn default_sampling_temperature() -> f32 {
    1.0
}

/// Inputs that fix the meaning and position of every cached teacher target.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TeacherInputs {
    /// SHA-256 by relative checkpoint filename.
    pub teacher: std::collections::BTreeMap<String, String>,
    /// Student tokenizer files used to produce the teacher's input.
    pub tokenizer: std::collections::BTreeMap<String, String>,
    /// Ordered token, label and image digest.
    pub dataset_sha256: String,
    /// Maximum tokens passed to the teacher per example.
    pub max_seq_len: usize,
    /// Exact IEEE representation of the distillation temperature.
    pub temperature_bits: u32,
}

/// Metadata for the logit cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CacheMetadata {
    /// Absent on legacy caches, which cannot establish input equivalence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inputs: Option<TeacherInputs>,
    /// Number of cached sequences.
    pub num_sequences: usize,
    /// Compression method.
    pub compression: String,
    /// Top-k value (if using TopK compression).
    pub top_k: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Maximum sequence length.
    pub max_seq_len: usize,
    /// Model name/path used for generation.
    pub model: String,
    /// Sampling temperature used when `compression == "sampled"`.
    #[serde(default = "default_sampling_temperature")]
    pub sampling_temperature: f32,
}

impl Default for CacheMetadata {
    fn default() -> Self {
        Self {
            inputs: None,
            num_sequences: 0,
            compression: "none".to_string(),
            top_k: 128,
            vocab_size: 0,
            max_seq_len: 0,
            model: String::new(),
            sampling_temperature: 1.0,
        }
    }
}

fn compression_name(method: &CompressionMethod) -> &'static str {
    match method {
        CompressionMethod::None => "none",
        CompressionMethod::TopK => "top_k",
        CompressionMethod::Int8 => "int8",
        CompressionMethod::Int4 => "int4",
        CompressionMethod::Sampled => "sampled",
    }
}

impl LogitCache {
    /// Create a new logit cache.
    pub fn new(
        cache_dir: impl AsRef<Path>,
        compression: CompressionMethod,
        top_k: usize,
    ) -> Result<Self> {
        let cache_dir = cache_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&cache_dir)?;

        let metadata_path = cache_dir.join("metadata.json");
        let mut metadata = if metadata_path.exists() {
            let file = File::open(&metadata_path)?;
            let meta: CacheMetadata = serde_json::from_reader(file).map_err(DistillError::json)?;
            let requested = compression_name(&compression);
            if meta.compression != requested || meta.top_k != top_k {
                return Err(DistillError::LogitCache(format!(
                    "requested {requested} (k={top_k}), cached {} (k={})",
                    meta.compression, meta.top_k
                )));
            }
            meta
        } else {
            CacheMetadata {
                compression: compression_name(&compression).to_string(),
                top_k,
                ..CacheMetadata::default()
            }
        };

        let existing_shards = discover_shard_files(&cache_dir)?;
        let reader = if existing_shards.is_empty() {
            None
        } else {
            let paths: Vec<PathBuf> = existing_shards.into_iter().map(|(_, p)| p).collect();
            Some(ShardedLogitCacheReader::open_files(&paths)?)
        };
        // A crash can leave committed shards ahead of metadata.json. Only
        // recover a bound writer. A read-only open still requires finalization.
        if metadata.inputs.is_some()
            && let Some(reader) = &reader
            && let Some(&last) = reader.index.keys().max()
            && last >= metadata.num_sequences
        {
            if let Some(missing) = (0..=last).find(|id| !reader.index.contains_key(id)) {
                return Err(DistillError::LogitCache(format!(
                    "cannot recover cache shards: missing sequence ID {missing} in 0..={last}"
                )));
            }
            let record = reader.read_compressed(last)?;
            use CompressedLogits::*;
            let shape = match &record {
                Full { shape, .. }
                | Int8 { shape, .. }
                | Int4 { shape, .. }
                | Int8PerToken { shape, .. }
                | Int4PerToken { shape, .. }
                | TopKSparse { shape, .. }
                | Sampled { shape, .. } => shape,
                TopK { .. } => {
                    return Err(DistillError::LogitCache(
                        "cannot recover a legacy shard without a vocabulary size".into(),
                    ));
                }
            };
            let (_, vocab) = token_layout(shape)?;
            if metadata.vocab_size != 0 && metadata.vocab_size != vocab {
                return Err(DistillError::LogitCache(
                    "inconsistent shard vocabulary".into(),
                ));
            }
            metadata.vocab_size = vocab;
            metadata.num_sequences = last
                .checked_add(1)
                .ok_or_else(|| DistillError::LogitCache("shard sequence ID overflow".into()))?;
        }
        let writer = ShardedLogitCacheWriter::new(&cache_dir)?;

        Ok(Self {
            cache_dir,
            compression,
            top_k,
            sampling_temperature: metadata.sampling_temperature,
            metadata,
            sharded_reader: RwLock::new(reader),
            sharded_writer: Mutex::new(Some(writer)),
        })
    }

    /// Load an existing cache (mmap-backed sharded format if `shard_*.pmcache`
    /// files are present, with automatic read fallback for legacy per-sequence
    /// `seq_XXXXXX.bin` directories).
    pub fn load(cache_dir: impl AsRef<Path>) -> Result<Self> {
        let cache_dir = cache_dir.as_ref().to_path_buf();
        let metadata_path = cache_dir.join("metadata.json");

        if !metadata_path.exists() {
            return Err(DistillError::LogitCache(
                "Cache metadata not found".to_string(),
            ));
        }

        let file = File::open(&metadata_path)?;
        let metadata: CacheMetadata = serde_json::from_reader(file).map_err(DistillError::json)?;

        let compression = match metadata.compression.as_str() {
            "none" => CompressionMethod::None,
            "top_k" => CompressionMethod::TopK,
            "int8" => CompressionMethod::Int8,
            "int4" => CompressionMethod::Int4,
            "sampled" => CompressionMethod::Sampled,
            other => {
                return Err(DistillError::LogitCache(format!(
                    "cache metadata names an unknown compression '{other}' \
                     (expected none, top_k, int8, int4 or sampled)"
                )));
            }
        };

        let existing_shards = discover_shard_files(&cache_dir)?;
        let reader = if existing_shards.is_empty() {
            None
        } else {
            let paths: Vec<PathBuf> = existing_shards.into_iter().map(|(_, p)| p).collect();
            Some(ShardedLogitCacheReader::open_files(&paths)?)
        };

        Ok(Self {
            cache_dir,
            compression,
            top_k: metadata.top_k,
            sampling_temperature: metadata.sampling_temperature,
            metadata,
            sharded_reader: RwLock::new(reader),
            sharded_writer: Mutex::new(None),
        })
    }

    /// The temperature a `sampled` cache draws its tokens at (default 1).
    ///
    /// The teacher's tokens are sampled from `softmax(logits / T)`, and the
    /// loss that reads them back must use the same `T`. Ignored by the other
    /// compressions.
    pub fn with_sampling_temperature(mut self, temperature: f32) -> Self {
        self.sampling_temperature = temperature;
        self.metadata.sampling_temperature = temperature;
        self
    }

    fn sequence_path(&self, sequence_id: usize) -> PathBuf {
        self.cache_dir.join(format!("seq_{:06}.bin", sequence_id))
    }

    fn refresh_reader_from_disk(&self) -> Result<()> {
        let existing_shards = discover_shard_files(&self.cache_dir)?;
        if existing_shards.is_empty() {
            return Ok(());
        }
        let paths: Vec<PathBuf> = existing_shards.into_iter().map(|(_, p)| p).collect();
        let reader = ShardedLogitCacheReader::open_files(&paths)?;
        let mut guard = self
            .sharded_reader
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        *guard = Some(reader);
        Ok(())
    }

    /// Atomically flush any buffered sharded sequences to disk and refresh the
    /// mmap reader so subsequent loads hit mapped pages directly.
    pub fn flush(&self) -> Result<()> {
        let flushed = {
            let mut guard = self
                .sharded_writer
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            match guard.as_mut() {
                Some(writer) => writer.flush_shard()?.is_some(),
                None => false,
            }
        };
        if flushed {
            self.refresh_reader_from_disk()?;
        }
        Ok(())
    }

    /// Cache logits for a sequence into the sharded mmap-backed cache.
    ///
    /// Shards are written atomically via temporary files and renamed into place
    /// on rollover or [`flush`](Self::flush) / [`save_metadata`](Self::save_metadata),
    /// so a crash cannot leave a truncated shard.
    pub fn cache_sequence(&mut self, sequence_id: usize, logits: &Array) -> Result<()> {
        let compressor = LogitCompressor::new(self.compression.clone(), self.top_k)
            .with_sampling_temperature(self.sampling_temperature);
        let compressed = compressor.compress(logits)?;

        let rolled = {
            let mut guard = self
                .sharded_writer
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if guard.is_none() {
                *guard = Some(ShardedLogitCacheWriter::new(&self.cache_dir)?);
            }
            let writer = guard
                .as_mut()
                .ok_or_else(|| DistillError::LogitCache("missing sharded writer".into()))?;
            let before = writer.flushed_shards().len();
            writer.write_sequence(sequence_id, &compressed)?;
            writer.flushed_shards().len() > before
        };
        if rolled {
            self.refresh_reader_from_disk()?;
        }

        self.metadata.num_sequences = self.metadata.num_sequences.max(sequence_id + 1);
        if self.metadata.vocab_size == 0 {
            self.metadata.vocab_size = logits.dim(-1) as usize;
        }

        Ok(())
    }

    fn read_compressed(&self, sequence_id: usize) -> Result<CompressedLogits> {
        if sequence_id >= self.metadata.num_sequences {
            return Err(DistillError::LogitCache(format!(
                "sequence_id {} is out of range (cache contains {} sequences)",
                sequence_id, self.metadata.num_sequences,
            )));
        }

        // 1. Check in-memory pending shard (for sequences cached prior to flush).
        {
            let guard = self
                .sharded_writer
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(writer) = guard.as_ref()
                && let Some(staged) = writer.read_pending(sequence_id)?
            {
                return Ok(staged);
            }
        }

        // 2. Hot path: O(1) memory-mapped sharded binary read (zero File::open / bitcode).
        {
            let guard = self
                .sharded_reader
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(reader) = guard.as_ref()
                && reader.has_sequence(sequence_id)
            {
                return reader.read_compressed(sequence_id);
            }
        }

        // 3. Backwards-compatible fallback for legacy per-sequence `seq_XXXXXX.bin` directories.
        let mut reader = BufReader::new(File::open(self.sequence_path(sequence_id))?);
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes)?;
        let compressed: CompressedLogits =
            bitcode::deserialize(&bytes).map_err(|e| DistillError::Bitcode(Box::new(e)))?;
        compressed.validate()?;
        Ok(compressed)
    }

    /// Load cached logits for a sequence as a dense tensor.
    ///
    /// For a top-k cache this is `[.., vocab]` with the entries that were not
    /// kept at a very negative logit; prefer
    /// [`load_sequence_sparse`](Self::load_sequence_sparse) for those.
    pub fn load_sequence(&self, sequence_id: usize) -> Result<Array> {
        let compressed = self.read_compressed(sequence_id)?;
        let compressor = LogitCompressor::new(self.compression.clone(), self.top_k);
        compressor.decompress(&compressed, self.metadata.vocab_size)
    }

    /// Load a `sampled` sequence as the empirical teacher distribution of its
    /// draws: per position, the distinct tokens drawn and their frequencies.
    ///
    /// Errors if the cache holds anything but sampled draws.
    pub fn load_sequence_sampled(&self, sequence_id: usize) -> Result<SparseTargets> {
        match self.read_compressed(sequence_id)? {
            CompressedLogits::Sampled {
                probs,
                indices,
                slots,
                shape,
                temperature,
            } => {
                let mut out_shape = shape[..shape.len() - 1].to_vec();
                out_shape.push(slots as i32);
                SparseTargets::new(
                    Array::from_f32_slice(&probs, &out_shape),
                    Array::from_i32_slice_shaped(&indices, &out_shape),
                    shape[shape.len() - 1] as usize,
                    temperature,
                )
            }
            _ => Err(DistillError::LogitCache(
                "this cache does not hold sampled draws; \
                 use `load_sequence_sparse` (top-k) or `load_sequence`"
                    .to_string(),
            )),
        }
    }

    /// Load a top-k sequence without densifying it: the kept logits and their
    /// token ids, `[.., k]` each.
    ///
    /// Errors if the cache stores dense logits (`none`, `int8`, `int4`).
    pub fn load_sequence_sparse(&self, sequence_id: usize) -> Result<SparseLogits> {
        match self.read_compressed(sequence_id)? {
            CompressedLogits::TopKSparse {
                values,
                indices,
                k,
                shape,
            } => {
                let mut out_shape = shape[..shape.len() - 1].to_vec();
                out_shape.push(k as i32);
                SparseLogits::new(
                    Array::from_f32_slice(&values, &out_shape),
                    Array::from_i32_slice_shaped(&indices, &out_shape),
                    shape[shape.len() - 1] as usize,
                )
            }
            CompressedLogits::TopK {
                values,
                indices,
                num_tokens,
                k,
            } => SparseLogits::new(
                Array::from_f32_slice(&values, &[num_tokens as i32, k as i32]),
                Array::from_i32_slice_shaped(&indices, &[num_tokens as i32, k as i32]),
                self.metadata.vocab_size,
            ),
            _ => Err(DistillError::LogitCache(
                "this cache stores dense logits; load them with `load_sequence`".to_string(),
            )),
        }
    }

    /// Check if a sequence is cached (checks staged shard, mmap index, and legacy files).
    pub fn has_sequence(&self, sequence_id: usize) -> bool {
        {
            let guard = self
                .sharded_writer
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if guard.as_ref().is_some_and(|w| w.has_pending(sequence_id)) {
                return true;
            }
        }
        {
            let guard = self
                .sharded_reader
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            if guard.as_ref().is_some_and(|r| r.has_sequence(sequence_id)) {
                return true;
            }
        }
        self.sequence_path(sequence_id).exists()
    }

    /// Flush any buffered sharded sequences and save metadata atomically via a
    /// temporary file and rename.
    pub fn save_metadata(&self) -> Result<()> {
        self.flush()?;
        let metadata_path = self.cache_dir.join("metadata.json");
        let tmp_path = unique_tmp_path(&self.cache_dir, "metadata", "json.tmp");
        let write_result = (|| -> Result<()> {
            let mut file = File::create(&tmp_path)?;
            serde_json::to_writer_pretty(&mut file, &self.metadata).map_err(DistillError::json)?;
            file.sync_all()?;
            std::fs::rename(&tmp_path, &metadata_path)?;
            sync_dir(&self.cache_dir)?;
            Ok(())
        })();
        if write_result.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        write_result
    }

    /// True if this cache currently has memory-mapped sharded files loaded.
    pub fn is_sharded(&self) -> bool {
        self.sharded_reader
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }

    /// Check the requested encoding even when the cache was opened read-only.
    pub fn validate_encoding(&self, compression: &CompressionMethod, top_k: usize) -> Result<()> {
        if self.metadata.compression != compression_name(compression)
            || self.metadata.top_k != top_k
        {
            return Err(DistillError::LogitCache(format!(
                "requested {} (k={top_k}), cached {} (k={})",
                compression_name(compression),
                self.metadata.compression,
                self.metadata.top_k
            )));
        }
        Ok(())
    }

    /// Refuse to relabel existing shards or mix targets from different runs.
    /// Persist the binding before writing the first shard so a stopped job can resume.
    pub fn bind_inputs(&mut self, inputs: TeacherInputs) -> Result<()> {
        let mismatch = || {
            DistillError::LogitCache(
                "teacher cache provenance missing or incompatible, choose a new cache directory"
                    .into(),
            )
        };
        self.validate_encoding(&self.compression, self.top_k)?;
        if let Some(saved) = &self.metadata.inputs {
            if saved != &inputs
                || self.metadata.sampling_temperature.to_bits() != inputs.temperature_bits
            {
                return Err(mismatch());
            }
            return Ok(());
        }
        if self.metadata.num_sequences != 0
            || self.is_sharded()
            || self.cache_dir.join("metadata.json").exists()
            || std::fs::read_dir(&self.cache_dir)?.any(|entry| {
                entry.map_or(true, |e| {
                    e.file_name().to_string_lossy().starts_with("seq_")
                })
            })
        {
            return Err(mismatch());
        }
        self.sampling_temperature = f32::from_bits(inputs.temperature_bits);
        self.metadata.sampling_temperature = self.sampling_temperature;
        self.metadata.max_seq_len = inputs.max_seq_len;
        self.metadata.inputs = Some(inputs);
        self.save_metadata()
    }

    /// Update metadata.
    pub fn set_metadata(&mut self, model: String, vocab_size: usize, max_seq_len: usize) {
        self.metadata.model = model;
        self.metadata.vocab_size = vocab_size;
        self.metadata.max_seq_len = max_seq_len;
        self.metadata.compression = compression_name(&self.compression).to_string();
        self.metadata.top_k = self.top_k;
    }

    /// Get cache metadata.
    pub fn metadata(&self) -> &CacheMetadata {
        &self.metadata
    }

    /// Get the cache directory.
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }
}

impl Drop for LogitCache {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

/// Check the shared layout before a sparse loss or host collation reads it.
fn validate_sparse_layout(values: &Array, indices: &Array, vocab_size: usize) -> Result<()> {
    token_layout(values.shape())?;
    if values.shape() != indices.shape()
        || values.dtype() != Dtype::Float32
        || indices.dtype() != Dtype::Int32
        || !(1..=i32::MAX as usize).contains(&vocab_size)
    {
        return Err(DistillError::LogitCache(format!(
            "expected matching sparse f32 values and i32 indices, got {:?} {:?} and {:?} {:?}, vocabulary {vocab_size}",
            values.dtype(),
            values.shape(),
            indices.dtype(),
            indices.shape()
        )));
    }
    Ok(())
}

/// A teacher's top-k logits for a run of tokens, as stored: `[.., k]` logit
/// values and the `[.., k]` token ids they belong to, sorted from the largest
/// logit down.
///
/// The teacher distribution this stands for is the softmax of the kept logits
/// among themselves (every other token has probability zero), at whatever
/// temperature the loss applies.
#[derive(Debug, Clone)]
pub struct SparseLogits {
    values: Array,
    indices: Array,
    vocab_size: usize,
}

impl SparseLogits {
    /// Wrap `[.., k]` values (f32) and `[.., k]` ids (int32) from a
    /// `vocab_size` vocabulary.
    pub fn new(values: Array, indices: Array, vocab_size: usize) -> Result<Self> {
        validate_sparse_layout(&values, &indices, vocab_size)?;
        if values.dim(-1) as usize > vocab_size {
            return Err(DistillError::LogitCache(
                "more top-k values than vocabulary entries".into(),
            ));
        }
        Ok(Self {
            values,
            indices,
            vocab_size,
        })
    }

    /// The kept logits, `[.., k]` f32.
    pub fn values(&self) -> &Array {
        &self.values
    }

    /// The token ids of the kept logits, `[.., k]` int32.
    pub fn indices(&self) -> &Array {
        &self.indices
    }

    /// Size of the vocabulary the ids index into.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// How many logits are kept per token.
    pub fn k(&self) -> usize {
        self.values.dim(-1) as usize
    }

    /// The tensor's shape, `[.., k]`.
    pub fn shape(&self) -> &[i32] {
        self.values.shape()
    }

    /// The dense `[.., vocab]` logits this stands for, the entries that were
    /// not kept at a very negative value. Materializes `vocab / k` times more
    /// than the sparse form holds.
    pub fn to_dense(&self) -> Array {
        let leading = self.values.shape().len() - 1;
        let mut shape = self.values.shape()[..leading].to_vec();
        shape.push(self.vocab_size as i32);
        Array::full(&shape, MASKED_LOGIT, Dtype::Float32.as_i32()).put_along_axis_op(
            &self.indices,
            &self.values,
            -1,
        )
    }

    /// Collate per-sequence logits into one `[batch, seq_len, k]` batch.
    ///
    /// Each row is `[tokens, k]` or `[1, tokens, k]`; rows shorter than
    /// `seq_len` are padded with zeros and longer ones truncated. Padded
    /// positions carry no teacher: mask them out with the loss's token
    /// weights. All rows must have the same `k` and vocabulary.
    pub fn stack(rows: &[SparseLogits], seq_len: usize) -> Result<SparseLogits> {
        let Some(first) = rows.first() else {
            return Err(DistillError::LogitCache(
                "cannot stack zero sequences".to_string(),
            ));
        };
        let k = first.k();
        let mut values = vec![0.0_f32; rows.len() * seq_len * k];
        let mut indices = vec![0_i32; rows.len() * seq_len * k];
        for (b, row) in rows.iter().enumerate() {
            if row.k() != k || row.vocab_size != first.vocab_size {
                return Err(DistillError::LogitCache(format!(
                    "cannot stack sequences with different k or vocabulary ({} / {} vs {} / {})",
                    row.k(),
                    row.vocab_size,
                    k,
                    first.vocab_size
                )));
            }
            let tokens = row.values.size() / k;
            let take = tokens.min(seq_len) * k;
            let dst = b * seq_len * k;
            values[dst..dst + take].copy_from_slice(&row.values.as_slice::<f32>()[..take]);
            indices[dst..dst + take].copy_from_slice(&row.indices.as_slice::<i32>()[..take]);
        }
        let shape = [rows.len() as i32, seq_len as i32, k as i32];
        SparseLogits::new(
            Array::from_f32_slice(&values, &shape),
            Array::from_i32_slice_shaped(&indices, &shape),
            first.vocab_size,
        )
    }
}

/// A teacher distribution as sampled draws: for each position the distinct
/// tokens drawn and the frequency of each (`[.., slots]` each, the frequencies
/// of a position summing to 1; unused slots hold frequency 0).
///
/// This is Random-Sampling KD (Anshumann et al., ACL 2025): `N` draws from
/// `softmax(logits / T)` make an unbiased estimate of the teacher distribution,
/// so the expected gradient of the loss against it is the full distillation
/// gradient, where truncating to the top-k is a biased estimate. About a dozen
/// draws match full distillation at a fraction of the storage.
#[derive(Debug, Clone)]
pub struct SparseTargets {
    probs: Array,
    indices: Array,
    vocab_size: usize,
    temperature: f32,
}

impl SparseTargets {
    /// Wrap `[.., slots]` frequencies (f32) and `[.., slots]` ids (int32) drawn
    /// at `temperature` from a `vocab_size` vocabulary.
    pub fn new(probs: Array, indices: Array, vocab_size: usize, temperature: f32) -> Result<Self> {
        validate_sparse_layout(&probs, &indices, vocab_size)?;
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(DistillError::InvalidTemperature(temperature));
        }
        if indices
            .as_slice::<i32>()
            .iter()
            .any(|&id| id < 0 || id as usize >= vocab_size)
        {
            return Err(DistillError::LogitCache(
                "sampled ids outside vocabulary".into(),
            ));
        }
        Ok(Self {
            probs,
            indices,
            vocab_size,
            temperature,
        })
    }

    /// The drawn tokens' frequencies, `[.., slots]` f32.
    pub fn probs(&self) -> &Array {
        &self.probs
    }

    /// The drawn tokens' ids, `[.., slots]` int32.
    pub fn indices(&self) -> &Array {
        &self.indices
    }

    /// Size of the vocabulary the ids index into.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// The temperature the tokens were drawn at; the loss must use it too.
    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    /// Slots per position.
    pub fn slots(&self) -> usize {
        self.probs.dim(-1) as usize
    }

    /// The tensor's shape, `[.., slots]`.
    pub fn shape(&self) -> &[i32] {
        self.probs.shape()
    }

    /// The dense `[.., vocab]` empirical distribution.
    pub fn to_dense_probs(&self) -> Array {
        let slots = self.slots();
        let positions = self.probs.size() / slots;
        let probs = self.probs.as_slice::<f32>();
        let indices = self.indices.as_slice::<i32>();
        let mut dense = vec![0.0_f32; positions * self.vocab_size];
        for p in 0..positions {
            for s in 0..slots {
                // Unused slots have frequency 0 and add nothing.
                dense[p * self.vocab_size + indices[p * slots + s] as usize] +=
                    probs[p * slots + s];
            }
        }
        let mut shape = self.probs.shape()[..self.probs.shape().len() - 1].to_vec();
        shape.push(self.vocab_size as i32);
        Array::from_f32_slice(&dense, &shape)
    }

    /// Collate per-sequence targets into one `[batch, seq_len, slots]` batch,
    /// as [`SparseLogits::stack`] does. Padded positions have frequency 0 and
    /// must be masked out by the loss's token weights. All rows must share the
    /// slots, vocabulary and temperature.
    pub fn stack(rows: &[SparseTargets], seq_len: usize) -> Result<SparseTargets> {
        let Some(first) = rows.first() else {
            return Err(DistillError::LogitCache(
                "cannot stack zero sequences".to_string(),
            ));
        };
        let slots = first.slots();
        let mut probs = vec![0.0_f32; rows.len() * seq_len * slots];
        let mut indices = vec![0_i32; rows.len() * seq_len * slots];
        for (b, row) in rows.iter().enumerate() {
            if row.slots() != slots
                || row.vocab_size != first.vocab_size
                || row.temperature != first.temperature
            {
                return Err(DistillError::LogitCache(
                    "cannot stack sampled sequences with different slots, vocabulary or \
                     temperature"
                        .to_string(),
                ));
            }
            let take = (row.probs.size() / slots).min(seq_len) * slots;
            let dst = b * seq_len * slots;
            probs[dst..dst + take].copy_from_slice(&row.probs.as_slice::<f32>()[..take]);
            indices[dst..dst + take].copy_from_slice(&row.indices.as_slice::<i32>()[..take]);
        }
        let shape = [rows.len() as i32, seq_len as i32, slots as i32];
        SparseTargets::new(
            Array::from_f32_slice(&probs, &shape),
            Array::from_i32_slice_shaped(&indices, &shape),
            first.vocab_size,
            first.temperature,
        )
    }
}

/// Compressed logits representation.
///
/// Variants are serialized by position: new ones go at the end, and the old
/// ones stay readable.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CompressedLogits {
    /// Full logits (no compression).
    Full {
        /// Flattened logit values.
        data: Vec<f32>,
        /// Shape of the original tensor.
        shape: Vec<i32>,
    },
    /// Top-k logits with indices, flattened to `[num_tokens, k]`. Read-back
    /// only: the shape of the original tensor was not recorded. New caches
    /// use [`CompressedLogits::TopKSparse`].
    TopK {
        /// Top-k logit values per token.
        values: Vec<f32>,
        /// Indices of top-k logits.
        indices: Vec<i32>,
        /// Number of tokens.
        num_tokens: usize,
        /// K value.
        k: usize,
    },
    /// Legacy quantized-int8 representation kept for read-back compatibility.
    ///
    /// Two on-disk layouts encode through this variant:
    ///   1. *Pre-2026 global-scale*: `scale` is finite, `data.len() == n`,
    ///      decode is `(q[i] as f32) * scale + zero_point`.
    ///   2. *Per-token via NaN sentinel*: `scale.is_nan()` flagged that
    ///      `data` carried `[quant; n] ++ [(scale_t, zp_t); num_tokens]` —
    ///      the very pattern Phase 1.3 (Apr 2026) replaces because a real
    ///      input NaN could be misclassified as the sentinel.
    ///
    /// New caches must use [`CompressedLogits::Int8PerToken`] instead.
    Int8 {
        /// Quantized values (unsigned 8-bit, zero_point-shifted affine encoding).
        data: Vec<u8>,
        /// Scale factor.
        scale: f32,
        /// Zero point.
        zero_point: f32,
        /// Shape.
        shape: Vec<i32>,
    },
    /// Legacy quantized-int4 representation (one scale for the whole tensor),
    /// kept for read-back. New caches use [`CompressedLogits::Int4PerToken`].
    Int4 {
        /// Packed nibbles (2 values per byte).
        data: Vec<u8>,
        /// Scale factor.
        scale: f32,
        /// Zero point.
        zero_point: f32,
        /// Shape.
        shape: Vec<i32>,
    },
    /// Quantized to int8 with explicit per-token (scale, zero_point) metadata.
    ///
    /// Layout: `quant` holds `n = product(shape)` u8 values; `per_token_meta`
    /// holds `2 * num_tokens` f32s laid out as `[scale_0, zp_0, scale_1, zp_1, …]`
    /// where `num_tokens = product(shape[..-1])`. This variant supersedes the
    /// NaN-sentinel scheme inside [`CompressedLogits::Int8`] and is robust
    /// against real NaN values in the input distribution.
    Int8PerToken {
        /// Quantized values, length `product(shape)`.
        quant: Vec<u8>,
        /// Per-token (scale, zero_point) pairs, length `2 * num_tokens`.
        per_token_meta: Vec<f32>,
        /// Shape of the original tensor; the trailing axis is the per-token axis.
        shape: Vec<i32>,
    },
    /// Top-k logits and their token ids, with the original tensor's shape.
    TopKSparse {
        /// The kept logits, `num_tokens * k` of them, each token's from the
        /// largest down.
        values: Vec<f32>,
        /// Their token ids, same layout.
        indices: Vec<i32>,
        /// How many were kept per token.
        k: usize,
        /// Shape of the original tensor, `[.., vocab]`.
        shape: Vec<i32>,
    },
    /// Quantized to 4 bits with a (scale, zero_point) pair per token.
    ///
    /// `packed` holds the `product(shape)` codes two to a byte (low nibble
    /// first, across token boundaries); `per_token_meta` is laid out as in
    /// [`CompressedLogits::Int8PerToken`].
    Int4PerToken {
        /// Packed 4-bit codes.
        packed: Vec<u8>,
        /// Per-token (scale, zero_point) pairs, length `2 * num_tokens`.
        per_token_meta: Vec<f32>,
        /// Shape of the original tensor; the trailing axis is the per-token axis.
        shape: Vec<i32>,
    },
    /// Random-sampling KD: draws from `softmax(logits / temperature)`, as the
    /// distinct tokens drawn per position and their frequencies.
    Sampled {
        /// Frequencies, `num_tokens * slots` of them, most frequent first;
        /// unused slots are 0.
        probs: Vec<f32>,
        /// The tokens' ids, same layout (unused slots hold 0).
        indices: Vec<i32>,
        /// Slots per position (the number of draws bounds it).
        slots: usize,
        /// Shape of the original tensor, `[.., vocab]`.
        shape: Vec<i32>,
        /// The temperature the draws were taken at.
        temperature: f32,
    },
}

/// `(num_tokens, token_size)` of a `[.., vocab]` shape.
fn token_layout(shape: &[i32]) -> Result<(usize, usize)> {
    let Some((&last, leading)) = shape.split_last() else {
        return Err(DistillError::LogitCache(
            "a logit tensor needs at least one axis".to_string(),
        ));
    };
    if last <= 0 || leading.iter().any(|&d| d <= 0) {
        return Err(DistillError::LogitCache(format!(
            "logit tensor shape {shape:?} has an empty axis"
        )));
    }
    let num_tokens = leading
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .ok_or_else(|| {
            DistillError::LogitCache(format!("logit tensor shape {shape:?} overflows usize"))
        })?;
    Ok((num_tokens, last as usize))
}

fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| DistillError::LogitCache(format!("{what} size overflow ({a} * {b})")))
}

impl CompressedLogits {
    /// Validate the internal invariants of this compressed representation.
    ///
    /// Returns an error with a descriptive message if any invariant is violated.
    pub fn validate(&self) -> Result<()> {
        match self {
            CompressedLogits::Full { data, shape } => {
                let (num_tokens, vocab) = token_layout(shape)?;
                let expected = checked_mul(num_tokens, vocab, "Full")?;
                if data.len() != expected {
                    return Err(DistillError::LogitCache(format!(
                        "Full logits length mismatch: expected {expected} ({num_tokens} * {vocab}), got {}",
                        data.len()
                    )));
                }
                Ok(())
            }
            CompressedLogits::TopK {
                values,
                indices,
                num_tokens,
                k,
            } => {
                if *k == 0 {
                    return Err(DistillError::LogitCache("TopK k must be > 0".to_string()));
                }
                let expected = checked_mul(*num_tokens, *k, "TopK")?;
                if values.len() != expected {
                    return Err(DistillError::LogitCache(format!(
                        "TopK values length mismatch: expected {} (num_tokens={} * k={}), got {}",
                        expected,
                        num_tokens,
                        k,
                        values.len(),
                    )));
                }
                if indices.len() != expected {
                    return Err(DistillError::LogitCache(format!(
                        "TopK indices length mismatch: expected {} (num_tokens={} * k={}), got {}",
                        expected,
                        num_tokens,
                        k,
                        indices.len(),
                    )));
                }
                Ok(())
            }
            CompressedLogits::TopKSparse {
                values,
                indices,
                k,
                shape,
            } => {
                let (num_tokens, vocab) = token_layout(shape)?;
                if *k == 0 || *k > vocab {
                    return Err(DistillError::LogitCache(format!(
                        "TopKSparse k={k} out of range 1..={vocab}"
                    )));
                }
                let expected = checked_mul(num_tokens, *k, "TopKSparse")?;
                if values.len() != expected || indices.len() != expected {
                    return Err(DistillError::LogitCache(format!(
                        "TopKSparse payload mismatch: expected {expected} values and indices \
                         (num_tokens={num_tokens} * k={k}), got {} and {}",
                        values.len(),
                        indices.len(),
                    )));
                }
                if indices.iter().any(|&i| i < 0 || i as usize >= vocab) {
                    return Err(DistillError::LogitCache(format!(
                        "TopKSparse indices outside vocabulary 0..{vocab}"
                    )));
                }
                Ok(())
            }
            CompressedLogits::Int8PerToken {
                quant,
                per_token_meta,
                shape,
            } => {
                let (num_tokens, token_size) = token_layout(shape)?;
                let expected_quant = checked_mul(num_tokens, token_size, "Int8PerToken")?;
                if quant.len() != expected_quant {
                    return Err(DistillError::LogitCache(format!(
                        "Int8PerToken quant length mismatch: expected {} (num_tokens={} * token_size={}), got {}",
                        expected_quant,
                        num_tokens,
                        token_size,
                        quant.len(),
                    )));
                }
                let expected_meta = checked_mul(num_tokens, 2, "Int8PerToken meta")?;
                if per_token_meta.len() != expected_meta {
                    return Err(DistillError::LogitCache(format!(
                        "Int8PerToken per_token_meta length mismatch: expected {} (2*num_tokens={}), got {}",
                        expected_meta,
                        num_tokens,
                        per_token_meta.len(),
                    )));
                }
                Ok(())
            }
            CompressedLogits::Int8 {
                data, scale, shape, ..
            } => {
                let (num_tokens, token_size) = token_layout(shape)?;
                let expected_quant = checked_mul(num_tokens, token_size, "Int8")?;
                if scale.is_nan() {
                    let meta_bytes = checked_mul(num_tokens, 8, "Int8 meta")?;
                    let expected_total =
                        expected_quant.checked_add(meta_bytes).ok_or_else(|| {
                            DistillError::LogitCache("Int8 payload size overflow".to_string())
                        })?;
                    if data.len() != expected_total {
                        return Err(DistillError::LogitCache(format!(
                            "Int8 per-token payload length mismatch: expected {expected_total}, got {}",
                            data.len()
                        )));
                    }
                } else if data.len() != expected_quant {
                    return Err(DistillError::LogitCache(format!(
                        "Int8 payload length mismatch: expected {expected_quant}, got {}",
                        data.len()
                    )));
                }
                Ok(())
            }
            CompressedLogits::Sampled {
                probs,
                indices,
                slots,
                temperature,
                shape,
                ..
            } => {
                let (num_tokens, vocab) = token_layout(shape)?;
                if *slots == 0 {
                    return Err(DistillError::LogitCache(
                        "Sampled slots must be > 0".to_string(),
                    ));
                }
                if !temperature.is_finite() || *temperature <= 0.0 {
                    return Err(DistillError::LogitCache(format!(
                        "Sampled temperature must be finite and > 0, got {temperature}"
                    )));
                }
                let expected = checked_mul(num_tokens, *slots, "Sampled")?;
                if probs.len() != expected || indices.len() != expected {
                    return Err(DistillError::LogitCache(format!(
                        "Sampled payload mismatch: expected {expected} frequencies and ids \
                         (num_tokens={num_tokens} * slots={slots}), got {} and {}",
                        probs.len(),
                        indices.len(),
                    )));
                }
                if probs.iter().any(|&p| !p.is_finite() || p < 0.0) {
                    return Err(DistillError::LogitCache(
                        "Sampled probabilities must be finite and non-negative".to_string(),
                    ));
                }
                if indices.iter().any(|&i| i < 0 || i as usize >= vocab) {
                    return Err(DistillError::LogitCache(format!(
                        "Sampled ids outside the vocabulary of {vocab}"
                    )));
                }
                Ok(())
            }
            CompressedLogits::Int4PerToken {
                packed,
                per_token_meta,
                shape,
            } => {
                let (num_tokens, token_size) = token_layout(shape)?;
                let total_elems = checked_mul(num_tokens, token_size, "Int4PerToken")?;
                let expected_packed = total_elems.div_ceil(2);
                if packed.len() != expected_packed {
                    return Err(DistillError::LogitCache(format!(
                        "Int4PerToken packed length mismatch: expected {expected_packed}, got {}",
                        packed.len(),
                    )));
                }
                let expected_meta = checked_mul(num_tokens, 2, "Int4PerToken meta")?;
                if per_token_meta.len() != expected_meta {
                    return Err(DistillError::LogitCache(format!(
                        "Int4PerToken per_token_meta length mismatch: expected {expected_meta}, got {}",
                        per_token_meta.len(),
                    )));
                }
                Ok(())
            }
            CompressedLogits::Int4 { data, shape, .. } => {
                let (num_tokens, token_size) = token_layout(shape)?;
                let total_elems = checked_mul(num_tokens, token_size, "Int4")?;
                let expected = total_elems.div_ceil(2);
                if data.len() != expected {
                    return Err(DistillError::LogitCache(format!(
                        "Int4 payload length mismatch: expected {expected}, got {}",
                        data.len()
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Compressor for teacher logits.
pub struct LogitCompressor {
    /// Compression method.
    method: CompressionMethod,
    /// Top-k value (draws per token for `Sampled`).
    top_k: usize,
    /// Temperature of `Sampled` draws.
    sampling_temperature: f32,
}

/// The logits as host f32, with the finiteness the quantizers require.
fn host_logits(logits: &Array, require_finite: bool) -> Result<(Vec<f32>, Vec<i32>)> {
    let shape = logits.shape().to_vec();
    let n: usize = shape.iter().map(|&s| s as usize).product();
    let data = logits
        .clone()
        .to_f32_vec(n)
        .ok_or_else(|| DistillError::LogitCache("failed to read logits as f32".to_string()))?;
    if require_finite && data.iter().any(|v| !v.is_finite()) {
        return Err(DistillError::LogitCache(
            "teacher logits contain non-finite values; quantizing them would corrupt the \
             scale of their row (did the teacher forward diverge?)"
                .to_string(),
        ));
    }
    Ok((data, shape))
}

/// Per-token affine quantization: `(scale, zero_point, codes)` for one row,
/// with `levels` codes `0..=levels`. A constant row gets scale 1 and all-zero
/// codes, so it decodes to itself.
fn quantize_row(row: &[f32], levels: f32, mut emit: impl FnMut(u8)) -> (f32, f32) {
    let min = row.iter().copied().fold(f32::INFINITY, f32::min);
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let levels_f64 = f64::from(levels);
    let scale_f64 = if max > min {
        (f64::from(max) - f64::from(min)) / levels_f64
    } else {
        1.0
    };
    let scale = if scale_f64.is_finite() && scale_f64 > 0.0 {
        scale_f64 as f32
    } else {
        1.0
    };
    for &v in row {
        let q = ((f64::from(v) - f64::from(min)) / scale_f64)
            .round()
            .clamp(0.0, levels_f64) as u8;
        emit(q);
    }
    (scale, min)
}

impl LogitCompressor {
    /// Create a new compressor. `top_k` is the number of logits kept per token
    /// for `TopK` and the number of draws per token for `Sampled`.
    pub fn new(method: CompressionMethod, top_k: usize) -> Self {
        Self {
            method,
            top_k,
            sampling_temperature: 1.0,
        }
    }

    /// The temperature `Sampled` draws at (default 1).
    pub fn with_sampling_temperature(mut self, temperature: f32) -> Self {
        self.sampling_temperature = temperature;
        self
    }

    /// Compress logits.
    pub fn compress(&self, logits: &Array) -> Result<CompressedLogits> {
        match &self.method {
            CompressionMethod::None => self.compress_none(logits),
            CompressionMethod::TopK => self.compress_topk(logits),
            CompressionMethod::Int8 => self.compress_int8(logits),
            CompressionMethod::Int4 => self.compress_int4(logits),
            CompressionMethod::Sampled => self.compress_sampled(logits),
        }
    }

    /// Decompress logits.
    pub fn decompress(&self, compressed: &CompressedLogits, vocab_size: usize) -> Result<Array> {
        compressed.validate()?;
        match compressed {
            CompressedLogits::Full { data, shape } => Ok(Array::from_f32_slice(data, shape)),
            CompressedLogits::TopK {
                values,
                indices,
                num_tokens,
                k,
            } => self.decompress_topk(values, indices, *num_tokens, *k, vocab_size),
            CompressedLogits::TopKSparse {
                values,
                indices,
                k,
                shape,
            } => {
                let mut sparse_shape = shape[..shape.len() - 1].to_vec();
                sparse_shape.push(*k as i32);
                let sparse = SparseLogits::new(
                    Array::from_f32_slice(values, &sparse_shape),
                    Array::from_i32_slice_shaped(indices, &sparse_shape),
                    shape[shape.len() - 1] as usize,
                )?;
                Ok(sparse.to_dense())
            }
            CompressedLogits::Int8 {
                data,
                scale,
                zero_point,
                shape,
            } => self.decompress_int8(data, *scale, *zero_point, shape),
            CompressedLogits::Int4 {
                data,
                scale,
                zero_point,
                shape,
            } => self.decompress_int4(data, *scale, *zero_point, shape),
            CompressedLogits::Int8PerToken {
                quant,
                per_token_meta,
                shape,
            } => self.decompress_int8_per_token(quant, per_token_meta, shape),
            CompressedLogits::Int4PerToken {
                packed,
                per_token_meta,
                shape,
            } => self.decompress_int4_per_token(packed, per_token_meta, shape),
            CompressedLogits::Sampled {
                probs,
                indices,
                slots,
                shape,
                temperature,
            } => {
                // Dense logits whose softmax at `temperature` is the empirical
                // distribution: `T · ln(frequency)` where drawn, very negative
                // elsewhere.
                let (num_tokens, vocab) = token_layout(shape)?;
                let mut dense = vec![MASKED_LOGIT; num_tokens * vocab];
                for t in 0..num_tokens {
                    for s in 0..*slots {
                        let p = probs[t * slots + s];
                        if p > 0.0 {
                            dense[t * vocab + indices[t * slots + s] as usize] =
                                temperature * p.ln();
                        }
                    }
                }
                Ok(Array::from_f32_slice(&dense, shape))
            }
        }
    }

    /// Random-sampling KD: `top_k` draws per token from
    /// `softmax(logits / T)`, kept as the distinct tokens and their counts.
    ///
    /// The draws are taken on the device a few rows at a time (each draw costs
    /// a pass over its rows' logits), from MLX's global key, so
    /// `random::seed` makes a cache reproducible.
    fn compress_sampled(&self, logits: &Array) -> Result<CompressedLogits> {
        const ROWS_PER_CHUNK: usize = 64;
        let shape = logits.shape().to_vec();
        let (num_tokens, vocab) = token_layout(&shape)?;
        let draws = self.top_k.max(1);
        let temperature = self.sampling_temperature;
        if !(temperature > 0.0 && temperature.is_finite()) {
            return Err(DistillError::LogitCache(format!(
                "the sampling temperature must be positive and finite, got {temperature}"
            )));
        }

        let flat = logits
            .reshape(&[num_tokens as i32, vocab as i32])
            .as_dtype(Dtype::Float32.as_i32())
            .multiply(&Array::from_f32(1.0 / temperature));
        if ops::item_bool(&flat.isnan().any(None, false)) {
            return Err(DistillError::LogitCache(
                "teacher logits contain NaN (did the teacher forward diverge?)".to_string(),
            ));
        }

        let slots = draws.min(vocab);
        let mut probs = vec![0.0_f32; num_tokens * slots];
        let mut indices = vec![0_i32; num_tokens * slots];
        for start in (0..num_tokens).step_by(ROWS_PER_CHUNK) {
            let rows = ROWS_PER_CHUNK.min(num_tokens - start);
            let chunk = flat.slice(&[start as i32, 0], &[(start + rows) as i32, vocab as i32]);
            let picks: Vec<Array> = (0..draws)
                .map(|_| random::categorical(&chunk, -1, None).reshape(&[rows as i32, 1]))
                .collect();
            let refs: Vec<&Array> = picks.iter().collect();
            let drawn = ops::concatenate_axis(&refs, 1).as_dtype(Dtype::Int32.as_i32());
            let drawn = drawn.as_slice::<i32>();

            for r in 0..rows {
                let mut row = drawn[r * draws..(r + 1) * draws].to_vec();
                row.sort_unstable();
                // Distinct tokens with their counts, most frequent first.
                let mut counts: Vec<(i32, usize)> = Vec::new();
                for id in row {
                    match counts.last_mut() {
                        Some((last, n)) if *last == id => *n += 1,
                        _ => counts.push((id, 1)),
                    }
                }
                counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                for (s, (id, n)) in counts.into_iter().take(slots).enumerate() {
                    probs[(start + r) * slots + s] = n as f32 / draws as f32;
                    indices[(start + r) * slots + s] = id;
                }
            }
        }

        Ok(CompressedLogits::Sampled {
            probs,
            indices,
            slots,
            shape,
            temperature,
        })
    }

    fn compress_none(&self, logits: &Array) -> Result<CompressedLogits> {
        let (data, shape) = host_logits(logits, false)?;
        Ok(CompressedLogits::Full { data, shape })
    }

    /// The `k` largest logits of every token, largest first, selected on the
    /// device (`argpartition` is `O(vocab)` per token) and ordered there, so a
    /// 150k-token vocabulary costs one pass over the logits and a copy of
    /// `k` entries per token to the host.
    fn compress_topk(&self, logits: &Array) -> Result<CompressedLogits> {
        let shape = logits.shape().to_vec();
        let (num_tokens, vocab) = token_layout(&shape)?;
        let k = self.top_k.clamp(1, vocab);

        let flat = logits
            .reshape(&[num_tokens as i32, vocab as i32])
            .as_dtype(Dtype::Float32.as_i32());
        if ops::item_bool(&flat.isnan().any(None, false)) {
            return Err(DistillError::LogitCache(
                "teacher logits contain NaN (did the teacher forward diverge?)".to_string(),
            ));
        }

        let (values, indices) = if k == vocab {
            let all =
                Array::arange(vocab as i32, Dtype::Int32.as_i32()).reshape(&[1, vocab as i32]);
            let ids = ops::broadcast_to(&all, &[num_tokens as i32, vocab as i32]);
            (flat.clone(), ids)
        } else {
            // The k smallest of -logits sit in the first k slots (the k-th
            // smallest at slot k-1).
            let part = ops::argpartition_axis(&flat.negative(), k as i32 - 1, -1);
            let ids = part.slice(&[0, 0], &[num_tokens as i32, k as i32]);
            (flat.take_along_axis(&ids, -1), ids)
        };
        let order = values.negative().argsort(-1);
        let values = values.take_along_axis(&order, -1);
        let indices = indices.take_along_axis(&order, -1);

        Ok(CompressedLogits::TopKSparse {
            values: values.as_slice::<f32>().to_vec(),
            indices: indices
                .as_dtype(Dtype::Int32.as_i32())
                .as_slice::<i32>()
                .to_vec(),
            k,
            shape,
        })
    }

    fn decompress_topk(
        &self,
        values: &[f32],
        indices: &[i32],
        num_tokens: usize,
        k: usize,
        vocab_size: usize,
    ) -> Result<Array> {
        let sparse = SparseLogits::new(
            Array::from_f32_slice(values, &[num_tokens as i32, k as i32]),
            Array::from_i32_slice_shaped(indices, &[num_tokens as i32, k as i32]),
            vocab_size,
        )?;
        Ok(sparse.to_dense())
    }

    fn compress_int8(&self, logits: &Array) -> Result<CompressedLogits> {
        let (data, shape) = host_logits(logits, true)?;
        let (num_tokens, token_size) = token_layout(&shape)?;

        // Per-token quantization: min/max per row so each token's dynamic
        // range is captured independently, and one outlier token cannot
        // squash the rest into a narrow band.
        let mut quant = Vec::with_capacity(data.len());
        let mut per_token_meta = Vec::with_capacity(num_tokens * 2);
        for row in data.chunks(token_size) {
            let (scale, zero_point) = quantize_row(row, 255.0, |q| quant.push(q));
            per_token_meta.push(scale);
            per_token_meta.push(zero_point);
        }
        Ok(CompressedLogits::Int8PerToken {
            quant,
            per_token_meta,
            shape,
        })
    }

    /// Decompress the Int8PerToken variant. The (scale, zp) metadata travels
    /// alongside the quantized payload in a typed `Vec<f32>`, so there's no
    /// sentinel-overload risk for inputs containing real NaNs.
    fn decompress_int8_per_token(
        &self,
        quant: &[u8],
        per_token_meta: &[f32],
        shape: &[i32],
    ) -> Result<Array> {
        let (num_tokens, token_size) = token_layout(shape)?;
        let mut dequantized = Vec::with_capacity(num_tokens * token_size);
        for t in 0..num_tokens {
            let sc = per_token_meta[t * 2];
            let zp = per_token_meta[t * 2 + 1];
            for &q in &quant[t * token_size..(t + 1) * token_size] {
                dequantized.push((q as f32) * sc + zp);
            }
        }
        Ok(Array::from_f32_slice(&dequantized, shape))
    }

    fn decompress_int8(
        &self,
        data: &[u8],
        scale: f32,
        zero_point: f32,
        shape: &[i32],
    ) -> Result<Array> {
        if scale.is_nan() {
            // Per-token format: parse embedded (scale, zp) pairs from the tail.
            let (num_tokens, token_size) = token_layout(shape)?;
            let expected_quant = checked_mul(num_tokens, token_size, "Int8")?;
            let meta_bytes = checked_mul(num_tokens, 8, "Int8 meta")?; // 2 f32s per token

            if data.len() != expected_quant + meta_bytes {
                return Err(DistillError::LogitCache(format!(
                    "Int8 per-token payload length mismatch: expected {}, got {}",
                    expected_quant + meta_bytes,
                    data.len()
                )));
            }

            let quant_data = &data[..expected_quant];
            let meta_data = &data[expected_quant..];

            let mut dequantized = Vec::with_capacity(expected_quant);
            for t in 0..num_tokens {
                let meta_off = t * 8;
                let sc = f32::from_le_bytes([
                    meta_data[meta_off],
                    meta_data[meta_off + 1],
                    meta_data[meta_off + 2],
                    meta_data[meta_off + 3],
                ]);
                let zp = f32::from_le_bytes([
                    meta_data[meta_off + 4],
                    meta_data[meta_off + 5],
                    meta_data[meta_off + 6],
                    meta_data[meta_off + 7],
                ]);
                for &q in &quant_data[t * token_size..(t + 1) * token_size] {
                    dequantized.push((q as f32) * sc + zp);
                }
            }

            Ok(Array::from_f32_slice(&dequantized, shape))
        } else {
            let (num_tokens, token_size) = token_layout(shape)?;
            let expected = checked_mul(num_tokens, token_size, "Int8")?;
            if data.len() != expected {
                return Err(DistillError::LogitCache(format!(
                    "Int8 global payload length mismatch: expected {expected}, got {}",
                    data.len()
                )));
            }
            // Legacy global-scale format.
            let dequantized: Vec<f32> = data
                .iter()
                .map(|&q| (q as f32) * scale + zero_point)
                .collect();
            Ok(Array::from_f32_slice(&dequantized, shape))
        }
    }

    fn compress_int4(&self, logits: &Array) -> Result<CompressedLogits> {
        let (data, shape) = host_logits(logits, true)?;
        let (num_tokens, token_size) = token_layout(&shape)?;

        // One (scale, zero_point) per token, as for int8: sixteen levels are
        // few enough that sharing them across tokens of very different
        // ranges costs most of them.
        let mut codes = Vec::with_capacity(data.len());
        let mut per_token_meta = Vec::with_capacity(num_tokens * 2);
        for row in data.chunks(token_size) {
            let (scale, zero_point) = quantize_row(row, 15.0, |q| codes.push(q));
            per_token_meta.push(scale);
            per_token_meta.push(zero_point);
        }
        let packed = codes
            .chunks(2)
            .map(|pair| pair[0] | (pair.get(1).copied().unwrap_or(0) << 4))
            .collect();
        Ok(CompressedLogits::Int4PerToken {
            packed,
            per_token_meta,
            shape,
        })
    }

    fn decompress_int4_per_token(
        &self,
        packed: &[u8],
        per_token_meta: &[f32],
        shape: &[i32],
    ) -> Result<Array> {
        let (num_tokens, token_size) = token_layout(shape)?;
        let n = num_tokens * token_size;
        let mut dequantized = Vec::with_capacity(n);
        for i in 0..n {
            let byte = packed[i / 2];
            let code = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let t = i / token_size;
            dequantized.push(code as f32 * per_token_meta[t * 2] + per_token_meta[t * 2 + 1]);
        }
        Ok(Array::from_f32_slice(&dequantized, shape))
    }

    /// Legacy int4 payloads: a single scale for the whole tensor.
    fn decompress_int4(
        &self,
        data: &[u8],
        scale: f32,
        zero_point: f32,
        shape: &[i32],
    ) -> Result<Array> {
        let (num_tokens, token_size) = token_layout(shape)?;
        let num_elements = checked_mul(num_tokens, token_size, "Int4")?;
        let expected_bytes = num_elements.div_ceil(2);
        if data.len() != expected_bytes {
            return Err(DistillError::LogitCache(format!(
                "Int4 payload length mismatch: expected {expected_bytes}, got {}",
                data.len()
            )));
        }
        let mut dequantized = Vec::with_capacity(num_elements);

        for &packed in data {
            let q0 = (packed & 0x0F) as f32;
            let q1 = ((packed >> 4) & 0x0F) as f32;

            dequantized.push(q0 * scale + zero_point);
            if dequantized.len() < num_elements {
                dequantized.push(q1 * scale + zero_point);
            }
        }

        dequantized.truncate(num_elements);
        Ok(Array::from_f32_slice(&dequantized, shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    fn teacher_inputs_survive_reopen_and_reject_stale_targets() {
        let dir = tempfile::tempdir().unwrap();
        let inputs = TeacherInputs {
            teacher: [("model".into(), "v1".into())].into(),
            tokenizer: [("tokenizer".into(), "v1".into())].into(),
            dataset_sha256: "ordered".into(),
            max_seq_len: 64,
            temperature_bits: 0.7_f32.to_bits(),
        };
        let open = |k| LogitCache::new(dir.path(), CompressionMethod::TopK, k).unwrap();
        open(3).bind_inputs(inputs.clone()).unwrap();
        let mut reopened = open(3);
        reopened.bind_inputs(inputs.clone()).unwrap();
        assert_eq!(reopened.sampling_temperature, 0.7);
        let reader = LogitCache::load(dir.path()).unwrap();
        assert!(
            reader
                .validate_encoding(&CompressionMethod::Sampled, 3)
                .is_err()
        );
        assert!(
            reader
                .validate_encoding(&CompressionMethod::TopK, 4)
                .is_err()
        );
        assert!(LogitCache::new(dir.path(), CompressionMethod::TopK, 4).is_err());
        let logits = Array::from_slice(&[1f32, 2., 3., 4.], &[1, 1, 4]);
        reopened.cache_sequence(0, &logits).unwrap();
        reopened.flush().unwrap();
        drop(reopened);
        let mut recovered = open(3);
        recovered.bind_inputs(inputs.clone()).unwrap();
        assert_eq!(recovered.metadata().num_sequences, 1);
        assert_eq!(recovered.metadata().vocab_size, 4);
        assert!(recovered.has_sequence(0));
        drop(recovered);
        let mut changed = inputs.clone();
        changed.dataset_sha256 = "reordered".into();
        assert!(open(3).bind_inputs(changed).is_err());
        let mut changed = inputs;
        changed.temperature_bits = 1.0_f32.to_bits();
        assert!(open(3).bind_inputs(changed).is_err());
    }

    #[test]
    #[serial]
    fn sparse_constructors_reject_invalid_layouts_before_collation() {
        let probs = Array::from_f32_slice(&[1.0], &[1, 1]);
        let ids = Array::from_i32_slice_shaped(&[0], &[1, 1]);
        assert!(SparseLogits::new(ids.clone(), probs.clone(), 2).is_err());
        assert!(SparseLogits::new(probs.clone(), ids.clone(), 0).is_err());
        assert!(SparseTargets::new(probs.clone(), ids, 2, f32::NAN).is_err());
        let bad = Array::from_i32_slice_shaped(&[-1], &[1, 1]);
        assert!(SparseTargets::new(probs, bad, 2, 1.0).is_err());
    }

    #[test]
    #[serial]
    fn test_topk_compression() {
        let logits = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4]);

        let compressor = LogitCompressor::new(CompressionMethod::TopK, 2);
        let compressed = compressor.compress(&logits).unwrap();

        match &compressed {
            CompressedLogits::TopKSparse {
                values,
                indices,
                k,
                shape,
            } => {
                assert_eq!(*k, 2);
                assert_eq!(shape, &[2, 4]);
                assert_eq!(values.len(), 4); // 2 tokens * 2 top-k
                assert_eq!(indices.len(), 4);

                // Largest first: token 0's top-2 are indices 3 and 2.
                assert_eq!(&indices[..2], &[3, 2]);
                assert_eq!(&values[..2], &[4.0, 3.0]);
                assert_eq!(&indices[2..], &[3, 2]);
                assert_eq!(&values[2..], &[8.0, 7.0]);
            }
            _ => panic!("Wrong compression type"),
        }
    }

    #[test]
    #[serial]
    fn test_topk_roundtrip() {
        let logits =
            Array::from_f32_slice(&[1.0_f32, 2.0, 10.0, 4.0, 5.0, 6.0, 20.0, 8.0], &[2, 4]);

        let compressor = LogitCompressor::new(CompressionMethod::TopK, 2);
        let compressed = compressor.compress(&logits).unwrap();
        let decompressed = compressor.decompress(&compressed, 4).unwrap();

        let data: Vec<f32> = decompressed.clone().to_f32_vec(8).unwrap();

        // Top values should be preserved, others should be very negative
        assert!((data[2] - 10.0).abs() < 1e-5); // Token 0, index 2
        assert!(data[0] < -1e5); // Token 0, index 0 (not in top-2)
        assert!((data[6] - 20.0).abs() < 1e-5); // Token 1, index 2
    }

    #[test]
    #[serial]
    fn test_int8_roundtrip() {
        let logits = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4]);

        let compressor = LogitCompressor::new(CompressionMethod::Int8, 128);
        let compressed = compressor.compress(&logits).unwrap();
        let decompressed = compressor.decompress(&compressed, 4).unwrap();

        let original: Vec<f32> = logits.clone().to_f32_vec(8).unwrap();
        let recovered: Vec<f32> = decompressed.clone().to_f32_vec(8).unwrap();

        // Should be close (within quantization error)
        for (o, r) in original.iter().zip(recovered.iter()) {
            assert!((o - r).abs() < 0.1, "Int8 roundtrip error: {} vs {}", o, r);
        }
    }

    /// New Int8 path always emits the per-token variant — no NaN sentinel.
    /// This is the regression test for Phase 1.3: prior to the fix, a NaN
    /// computed at write time (or already in the input) would silently flip
    /// decompress into the wrong code path.
    #[test]
    #[serial]
    fn int8_compression_emits_per_token_variant() {
        let logits = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4]);
        let compressor = LogitCompressor::new(CompressionMethod::Int8, 128);
        let compressed = compressor.compress(&logits).unwrap();
        match compressed {
            CompressedLogits::Int8PerToken {
                ref quant,
                ref per_token_meta,
                ref shape,
            } => {
                assert_eq!(shape, &vec![2, 4]);
                assert_eq!(quant.len(), 8);
                assert_eq!(per_token_meta.len(), 4); // 2 tokens * (scale, zp)
                assert!(
                    per_token_meta.iter().all(|f| f.is_finite()),
                    "per-token metadata must be finite"
                );
            }
            other => panic!("expected Int8PerToken, got {:?}", other),
        }
    }

    /// Legacy Int8 with a NaN scale must round-trip via the per-token tail
    /// of `data` (the pre-Phase-1.3 sentinel path) so existing on-disk caches
    /// still decode bit-exact.
    #[test]
    #[serial]
    fn legacy_int8_nan_sentinel_still_decodes() {
        // Build a synthetic "old format" cache by hand for [2, 4] logits.
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let shape: Vec<i32> = vec![2, 4];
        let token_size = 4_usize;
        let num_tokens = 2_usize;

        let mut quant = Vec::with_capacity(num_tokens * token_size);
        let mut meta = Vec::with_capacity(num_tokens * 2);
        for t in 0..num_tokens {
            let chunk = &values[t * token_size..(t + 1) * token_size];
            let lo = chunk.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = chunk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let scale = (hi - lo) / 255.0;
            for &v in chunk {
                quant.push((((v - lo) / scale).round() as i32).clamp(0, 255) as u8);
            }
            meta.push(scale);
            meta.push(lo);
        }
        let mut data = quant;
        for &f in &meta {
            data.extend_from_slice(&f.to_le_bytes());
        }

        let compressed = CompressedLogits::Int8 {
            data,
            scale: f32::NAN,
            zero_point: 0.0,
            shape,
        };
        let compressor = LogitCompressor::new(CompressionMethod::Int8, 128);
        let arr = compressor.decompress(&compressed, 4).unwrap();
        let got: Vec<f32> = arr.clone().to_f32_vec(8).unwrap();
        for (a, b) in values.iter().zip(got.iter()) {
            assert!((a - b).abs() < 0.05, "{} vs {}", a, b);
        }
    }

    /// Caches written before the per-token int4 and shaped top-k variants
    /// existed still decode.
    #[test]
    #[serial]
    fn legacy_top_k_and_int4_still_decode() {
        let compressor = LogitCompressor::new(CompressionMethod::TopK, 2);
        let legacy_topk = CompressedLogits::TopK {
            values: vec![4.0, 3.0, 8.0, 7.0],
            indices: vec![3, 2, 3, 2],
            num_tokens: 2,
            k: 2,
        };
        let dense = compressor.decompress(&legacy_topk, 4).unwrap();
        assert_eq!(dense.shape(), &[2, 4]);
        let v: Vec<f32> = dense.clone().to_f32_vec(8).unwrap();
        assert_eq!((v[3], v[2], v[7], v[6]), (4.0, 3.0, 8.0, 7.0));

        // Two values 0.0 and 15.0 quantized with one global scale of 1.0.
        let legacy_int4 = CompressedLogits::Int4 {
            data: vec![0xF0],
            scale: 1.0,
            zero_point: 0.0,
            shape: vec![1, 2],
        };
        let v: Vec<f32> = compressor
            .decompress(&legacy_int4, 2)
            .unwrap()
            .clone()
            .to_f32_vec(2)
            .unwrap();
        assert_eq!(v, vec![0.0, 15.0]);
    }

    #[test]
    #[serial]
    fn test_int4_roundtrip() {
        let logits = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4]);

        let compressor = LogitCompressor::new(CompressionMethod::Int4, 128);
        let compressed = compressor.compress(&logits).unwrap();
        let decompressed = compressor.decompress(&compressed, 4).unwrap();

        let original: Vec<f32> = logits.clone().to_f32_vec(8).unwrap();
        let recovered: Vec<f32> = decompressed.clone().to_f32_vec(8).unwrap();

        // Int4 has lower precision
        for (o, r) in original.iter().zip(recovered.iter()) {
            assert!((o - r).abs() < 1.0, "Int4 roundtrip error: {} vs {}", o, r);
        }
    }

    #[test]
    #[serial]
    fn test_none_compression() {
        let logits = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0], &[2, 2]);

        let compressor = LogitCompressor::new(CompressionMethod::None, 128);
        let compressed = compressor.compress(&logits).unwrap();
        let decompressed = compressor.decompress(&compressed, 2).unwrap();

        let original: Vec<f32> = logits.clone().to_f32_vec(4).unwrap();
        let recovered: Vec<f32> = decompressed.clone().to_f32_vec(4).unwrap();

        assert_eq!(original, recovered);
    }

    #[test]
    fn crc32_ieee_matches_standard_check_value() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn sharded_mmap_cache_roundtrip_and_multi_shard_lookup() {
        let dir = tempfile::tempdir().unwrap();
        // Small shard cap forces multiple shards across 10 sequences.
        let mut writer = ShardedLogitCacheWriter::new(dir.path())
            .unwrap()
            .with_max_shard_bytes(256);

        for seq_id in 0..10usize {
            let record = match seq_id % 5 {
                0 => CompressedLogits::Full {
                    data: vec![seq_id as f32 + 0.25; 16],
                    shape: vec![2, 8],
                },
                1 => CompressedLogits::TopKSparse {
                    values: vec![3.0, 2.0, 1.5, 0.5],
                    indices: vec![7, 3, 5, 1],
                    k: 2,
                    shape: vec![2, 8],
                },
                2 => CompressedLogits::Int8PerToken {
                    quant: (0..16).map(|i| (i * 15) as u8).collect(),
                    per_token_meta: vec![0.1, -1.0, 0.2, -2.0],
                    shape: vec![2, 8],
                },
                3 => CompressedLogits::Int4PerToken {
                    packed: vec![0x31, 0x75, 0xB9, 0xFD, 0x20, 0x64, 0xA8, 0xEC],
                    per_token_meta: vec![0.5, -3.0, 0.25, -1.5],
                    shape: vec![2, 8],
                },
                _ => CompressedLogits::Sampled {
                    probs: vec![0.75, 0.25, 0.5, 0.5],
                    indices: vec![2, 4, 6, 0],
                    slots: 2,
                    shape: vec![2, 8],
                    temperature: 1.5,
                },
            };
            writer.write_sequence(seq_id, &record).unwrap();
        }
        let shards = writer.finish().unwrap();
        assert!(
            shards.len() >= 3,
            "expected multi-shard rollover (>= 3 shards), got {}",
            shards.len()
        );

        let reader = ShardedLogitCacheReader::open(dir.path()).unwrap();
        assert_eq!(reader.shard_count(), shards.len());
        assert_eq!(reader.sequence_count(), 10);

        for seq_id in 0..10usize {
            assert!(reader.has_sequence(seq_id));
            let decoded = reader.read_compressed(seq_id).unwrap();
            match (seq_id % 5, decoded) {
                (0, CompressedLogits::Full { data, shape }) => {
                    assert_eq!(shape, vec![2, 8]);
                    assert_eq!(data, vec![seq_id as f32 + 0.25; 16]);
                }
                (
                    1,
                    CompressedLogits::TopKSparse {
                        values,
                        indices,
                        k,
                        shape,
                    },
                ) => {
                    assert_eq!(
                        (k, shape, values, indices),
                        (2, vec![2, 8], vec![3.0, 2.0, 1.5, 0.5], vec![7, 3, 5, 1])
                    );
                }
                (
                    2,
                    CompressedLogits::Int8PerToken {
                        quant,
                        per_token_meta,
                        shape,
                    },
                ) => {
                    assert_eq!(shape, vec![2, 8]);
                    assert_eq!(quant.len(), 16);
                    assert_eq!(per_token_meta, vec![0.1, -1.0, 0.2, -2.0]);
                }
                (
                    3,
                    CompressedLogits::Int4PerToken {
                        packed,
                        per_token_meta,
                        shape,
                    },
                ) => {
                    assert_eq!(shape, vec![2, 8]);
                    assert_eq!(packed.len(), 8);
                    assert_eq!(per_token_meta, vec![0.5, -3.0, 0.25, -1.5]);
                }
                (
                    4,
                    CompressedLogits::Sampled {
                        probs,
                        indices,
                        slots,
                        shape,
                        temperature,
                    },
                ) => {
                    assert_eq!((slots, shape, temperature), (2, vec![2, 8], 1.5));
                    assert_eq!(probs, vec![0.75, 0.25, 0.5, 0.5]);
                    assert_eq!(indices, vec![2, 4, 6, 0]);
                }
                other => panic!("unexpected variant for seq {seq_id}: {other:?}"),
            }
        }
        assert!(!reader.has_sequence(99));
        assert!(reader.read_compressed(99).is_err());
    }

    #[test]
    fn sharded_mmap_cache_rejects_corrupt_magic_and_payload_crc() {
        let dir = tempfile::tempdir().unwrap();
        let mut writer = ShardedLogitCacheWriter::new(dir.path()).unwrap();
        let rec = CompressedLogits::TopKSparse {
            values: vec![4.0, 3.0],
            indices: vec![1, 2],
            k: 2,
            shape: vec![1, 4],
        };
        writer.write_sequence(0, &rec).unwrap();
        let shards = writer.finish().unwrap();
        let shard_path = &shards[0];
        let original = std::fs::read(shard_path).unwrap();

        // 1. Corrupt magic byte -> rejected on open.
        let mut bad_magic = original.clone();
        bad_magic[0] ^= 0xFF;
        std::fs::write(shard_path, &bad_magic).unwrap();
        let err = ShardedLogitCacheReader::open(dir.path()).err().unwrap();
        assert!(err.to_string().contains("magic"), "{err}");

        // 2. Corrupt header CRC -> rejected on open.
        let mut bad_hdr_crc = original.clone();
        bad_hdr_crc[36] ^= 0x01;
        std::fs::write(shard_path, &bad_hdr_crc).unwrap();
        let err = ShardedLogitCacheReader::open(dir.path()).err().unwrap();
        assert!(err.to_string().contains("header CRC"), "{err}");

        // 3. Corrupt index byte -> rejected on open.
        let mut bad_idx = original.clone();
        let last = bad_idx.len() - 1;
        bad_idx[last] ^= 0x80;
        std::fs::write(shard_path, &bad_idx).unwrap();
        let err = ShardedLogitCacheReader::open(dir.path()).err().unwrap();
        assert!(err.to_string().contains("index CRC"), "{err}");

        // 4. Corrupt payload byte -> rejected on read with payload CRC error.
        let mut bad_payload = original;
        bad_payload[SHARD_HEADER_LEN + 2] ^= 0x04;
        std::fs::write(shard_path, &bad_payload).unwrap();
        let reader = ShardedLogitCacheReader::open(dir.path()).unwrap();
        let err = reader.read_compressed(0).err().unwrap();
        assert!(err.to_string().contains("payload CRC"), "{err}");
    }

    #[test]
    #[serial]
    fn logit_cache_falls_back_to_legacy_per_sequence_files() {
        let dir = tempfile::tempdir().unwrap();
        let meta = CacheMetadata {
            inputs: None,
            num_sequences: 1,
            compression: "top_k".to_string(),
            top_k: 2,
            vocab_size: 4,
            max_seq_len: 2,
            model: "legacy-teacher".to_string(),
            sampling_temperature: 1.0,
        };
        std::fs::write(
            dir.path().join("metadata.json"),
            serde_json::to_string_pretty(&meta).unwrap(),
        )
        .unwrap();
        let legacy_rec = CompressedLogits::TopKSparse {
            values: vec![5.0, 4.0, 9.0, 8.0],
            indices: vec![3, 2, 1, 0],
            k: 2,
            shape: vec![2, 4],
        };
        std::fs::write(
            dir.path().join("seq_000000.bin"),
            bitcode::serialize(&legacy_rec).unwrap(),
        )
        .unwrap();

        let loaded = LogitCache::load(dir.path()).unwrap();
        assert!(!loaded.is_sharded());
        assert!(loaded.has_sequence(0));
        let sparse = loaded.load_sequence_sparse(0).unwrap();
        assert_eq!(sparse.shape(), &[2, 2]);
        assert_eq!(sparse.values().as_slice::<f32>(), &[5.0, 4.0, 9.0, 8.0]);
    }

    #[test]
    fn writer_lock_rejects_concurrent_writer_until_released() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ShardedLogitCacheWriter::new(dir.path()).unwrap();
        let err = ShardedLogitCacheWriter::new(dir.path()).err().unwrap();
        assert!(err.to_string().contains("locked"), "{err}");
        drop(writer);
        let _reacquired = ShardedLogitCacheWriter::new(dir.path()).unwrap();
    }

    #[test]
    #[serial]
    fn logit_cache_rejects_encoding_mismatch_on_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let cache = LogitCache::new(dir.path(), CompressionMethod::TopK, 8).unwrap();
        cache.save_metadata().unwrap();
        drop(cache);

        let err = LogitCache::new(dir.path(), CompressionMethod::Sampled, 8)
            .err()
            .unwrap();
        assert!(err.to_string().contains("requested sampled"), "{err}");

        let err_k = LogitCache::new(dir.path(), CompressionMethod::TopK, 4)
            .err()
            .unwrap();
        assert!(err_k.to_string().contains("k=4"), "{err_k}");
    }

    #[test]
    #[serial]
    fn logit_cache_recovery_rejects_missing_intermediate_sequence() {
        let dir = tempfile::tempdir().unwrap();
        let inputs = TeacherInputs {
            teacher: std::collections::BTreeMap::new(),
            tokenizer: std::collections::BTreeMap::new(),
            dataset_sha256: "ds".to_string(),
            max_seq_len: 4,
            temperature_bits: 1.0_f32.to_bits(),
        };
        let meta = CacheMetadata {
            inputs: Some(inputs),
            num_sequences: 0,
            compression: "top_k".to_string(),
            top_k: 2,
            vocab_size: 4,
            max_seq_len: 4,
            model: "m".to_string(),
            sampling_temperature: 1.0,
        };
        std::fs::write(
            dir.path().join("metadata.json"),
            serde_json::to_string_pretty(&meta).unwrap(),
        )
        .unwrap();

        let mut writer = ShardedLogitCacheWriter::new(dir.path())
            .unwrap()
            .with_max_shard_bytes(128);
        let rec = CompressedLogits::TopKSparse {
            values: vec![4.0, 3.0],
            indices: vec![1, 2],
            k: 2,
            shape: vec![1, 4],
        };
        writer.write_sequence(0, &rec).unwrap();
        let shard0 = writer.flush_shard().unwrap().unwrap();
        writer.write_sequence(1, &rec).unwrap();
        let _shard1 = writer.flush_shard().unwrap().unwrap();
        drop(writer);

        std::fs::remove_file(shard0).unwrap();
        let err = LogitCache::new(dir.path(), CompressionMethod::TopK, 2)
            .err()
            .unwrap();
        assert!(err.to_string().contains("missing sequence ID 0"), "{err}");
    }
}
