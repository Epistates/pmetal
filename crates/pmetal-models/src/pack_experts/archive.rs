//! Single-file 256B/64KiB-aligned verified expert archive (`.pmex`).
//!
//! Every archive stores:
//! 1. A fixed 128-byte little-endian header starting with magic `b"PMEX0001"`,
//!    manifest length, 64 KiB-aligned payload offset, payload length, alignment
//!    constants (`256` / `65536`), and SHA-256 digests of both the manifest JSON
//!    and the entire payload section.
//! 2. A UTF-8 JSON [`ArchiveManifest`] at `[128 .. 128 + header_len]`, zero-padded
//!    up to the 64 KiB `payload_offset` boundary.
//! 3. A 64 KiB-aligned payload section where each entry begins at a 256-byte
//!    aligned offset and lays out `[weights | pad256 | scales | pad256 | biases | pad256]`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::pack_experts::PackFormat;

/// 8-byte file magic identifying a PMetal verified expert archive (`.pmex`).
pub const PMEX_MAGIC: [u8; 8] = *b"PMEX0001";
/// Current `.pmex` binary archive format version.
pub const PMEX_VERSION: u32 = 1;
/// Fixed header size in bytes.
pub const PMEX_FIXED_HEADER_LEN: usize = 128;
/// Required byte alignment for each entry and sub-block within the payload.
pub const PMEX_ENTRY_ALIGNMENT: usize = 256;
/// Required byte alignment for the start of the payload section.
pub const PMEX_PAYLOAD_ALIGNMENT: usize = 65_536;

/// Header flag: SHA-256 digests cover manifest, payload, and every entry.
pub const PMEX_FLAG_SHA256: u32 = 1 << 0;
/// Header flag: payload section starts on a 64 KiB boundary.
pub const PMEX_FLAG_PAGE_ALIGNED_64K: u32 = 1 << 1;

const MAX_MANIFEST_BYTES: u64 = 128 << 20;
const STREAM_BUF_BYTES: usize = 1 << 20;

#[inline]
const fn checked_align_up(n: u64, align: u64) -> Option<u64> {
    let mask = align - 1;
    match n.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32> {
    let bytes: [u8; 4] = buf
        .get(offset..offset + 4)
        .ok_or_else(|| anyhow::anyhow!("truncated archive header at offset {offset}"))?
        .try_into()
        .map_err(|_| anyhow::anyhow!("invalid u32 slice at offset {offset}"))?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_le(buf: &[u8], offset: usize) -> Result<u64> {
    let bytes: [u8; 8] = buf
        .get(offset..offset + 8)
        .ok_or_else(|| anyhow::anyhow!("truncated archive header at offset {offset}"))?
        .try_into()
        .map_err(|_| anyhow::anyhow!("invalid u64 slice at offset {offset}"))?;
    Ok(u64::from_le_bytes(bytes))
}

/// Fixed 128-byte little-endian header at offset 0 of every `.pmex` archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchiveFixedHeader {
    pub version: u32,
    pub flags: u32,
    pub header_len: u64,
    pub payload_offset: u64,
    pub payload_len: u64,
    pub entry_alignment: u32,
    pub payload_alignment: u32,
    pub file_size: u64,
    pub manifest_sha256: [u8; 32],
    pub payload_sha256: [u8; 32],
}

impl ArchiveFixedHeader {
    /// Encode this header into its exact 128-byte little-endian wire layout.
    pub fn to_bytes(&self) -> [u8; PMEX_FIXED_HEADER_LEN] {
        let mut buf = [0u8; PMEX_FIXED_HEADER_LEN];
        buf[0..8].copy_from_slice(&PMEX_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.header_len.to_le_bytes());
        buf[24..32].copy_from_slice(&self.payload_offset.to_le_bytes());
        buf[32..40].copy_from_slice(&self.payload_len.to_le_bytes());
        buf[40..44].copy_from_slice(&self.entry_alignment.to_le_bytes());
        buf[44..48].copy_from_slice(&self.payload_alignment.to_le_bytes());
        buf[48..56].copy_from_slice(&self.file_size.to_le_bytes());
        // [56..64] reserved (zeroed).
        buf[64..96].copy_from_slice(&self.manifest_sha256);
        buf[96..128].copy_from_slice(&self.payload_sha256);
        buf
    }

    /// Decode and validate a 128-byte `.pmex` fixed header.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        ensure!(
            buf.len() >= PMEX_FIXED_HEADER_LEN,
            "truncated .pmex archive: expected at least {PMEX_FIXED_HEADER_LEN} bytes, got {}",
            buf.len()
        );
        ensure!(
            &buf[0..8] == PMEX_MAGIC.as_slice(),
            "invalid .pmex magic bytes"
        );
        let version = read_u32_le(buf, 8)?;
        ensure!(
            version == PMEX_VERSION,
            "unsupported .pmex version {version} (expected {PMEX_VERSION})"
        );
        let flags = read_u32_le(buf, 12)?;
        let header_len = read_u64_le(buf, 16)?;
        let payload_offset = read_u64_le(buf, 24)?;
        let payload_len = read_u64_le(buf, 32)?;
        let entry_alignment = read_u32_le(buf, 40)?;
        let payload_alignment = read_u32_le(buf, 44)?;
        let file_size = read_u64_le(buf, 48)?;

        ensure!(
            header_len > 0 && header_len <= MAX_MANIFEST_BYTES,
            "invalid .pmex manifest length {header_len}"
        );
        ensure!(
            entry_alignment == PMEX_ENTRY_ALIGNMENT as u32,
            "unexpected .pmex entry_alignment {entry_alignment} (expected {PMEX_ENTRY_ALIGNMENT})"
        );
        ensure!(
            payload_alignment == PMEX_PAYLOAD_ALIGNMENT as u32,
            "unexpected .pmex payload_alignment {payload_alignment} (expected {PMEX_PAYLOAD_ALIGNMENT})"
        );
        let min_payload_offset = (PMEX_FIXED_HEADER_LEN as u64)
            .checked_add(header_len)
            .and_then(|end| checked_align_up(end, PMEX_PAYLOAD_ALIGNMENT as u64))
            .ok_or_else(|| anyhow::anyhow!("overflow computing .pmex payload_offset"))?;
        ensure!(
            payload_offset >= min_payload_offset
                && payload_offset.is_multiple_of(PMEX_PAYLOAD_ALIGNMENT as u64),
            "misaligned .pmex payload_offset {payload_offset} (must be >= {min_payload_offset} and 64 KiB-aligned)"
        );
        ensure!(
            payload_offset.checked_add(payload_len) == Some(file_size),
            "inconsistent .pmex sizes: payload_offset({payload_offset}) + payload_len({payload_len}) != file_size({file_size})"
        );

        let mut manifest_sha256 = [0u8; 32];
        let mut payload_sha256 = [0u8; 32];
        manifest_sha256.copy_from_slice(&buf[64..96]);
        payload_sha256.copy_from_slice(&buf[96..128]);

        Ok(Self {
            version,
            flags,
            header_len,
            payload_offset,
            payload_len,
            entry_alignment,
            payload_alignment,
            file_size,
            manifest_sha256,
            payload_sha256,
        })
    }
}

/// One packed expert entry recorded in the `.pmex` JSON manifest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArchiveEntry {
    pub name: String,
    pub layer: usize,
    pub expert: usize,
    pub format: PackFormat,
    /// Offset relative to `payload_offset`, always 256-byte aligned.
    pub offset: u64,
    /// Total byte length of this entry's `[weights | scales | biases]` block.
    pub size: u64,
    /// Relative offset of the scales sub-block within the entry (256B-aligned when present).
    #[serde(default)]
    pub scales_offset: u64,
    /// Byte length of the scales sub-block.
    #[serde(default)]
    pub scales_size: u64,
    /// Relative offset of the biases sub-block within the entry (256B-aligned when present).
    #[serde(default)]
    pub biases_offset: u64,
    /// Byte length of the biases sub-block.
    #[serde(default)]
    pub biases_size: u64,
    /// Lowercase hex SHA-256 digest of the entry's `size` bytes.
    pub sha256: String,
}

/// JSON manifest embedded in `[128 .. 128 + header_len]` of a `.pmex` archive.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArchiveManifest {
    pub format_version: u32,
    pub model_name: String,
    pub entries: Vec<ArchiveEntry>,
}

/// Streaming writer producing a verified 256B/64KiB-aligned `.pmex` archive.
pub struct ExpertArchiveWriter {
    output_path: PathBuf,
    temp_payload_path: PathBuf,
    payload_writer: Option<BufWriter<File>>,
    payload_hasher: Sha256,
    payload_len: u64,
    model_name: String,
    entries: Vec<ArchiveEntry>,
}

impl std::fmt::Debug for ExpertArchiveWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertArchiveWriter")
            .field("output_path", &self.output_path)
            .field("model_name", &self.model_name)
            .field("entries", &self.entries.len())
            .field("payload_len", &self.payload_len)
            .finish()
    }
}

impl ExpertArchiveWriter {
    /// Begin writing a new `.pmex` archive at `output_path`.
    pub fn create(output_path: impl AsRef<Path>, model_name: impl Into<String>) -> Result<Self> {
        let output_path = output_path.as_ref().to_path_buf();
        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
        let temp_name = format!(
            ".{}.payload.tmp",
            output_path
                .file_name()
                .map_or("archive".into(), |n| n.to_string_lossy())
        );
        let temp_payload_path = output_path.with_file_name(temp_name);
        let payload_file = File::create(&temp_payload_path)
            .with_context(|| format!("failed to create {}", temp_payload_path.display()))?;
        Ok(Self {
            output_path,
            temp_payload_path,
            payload_writer: Some(BufWriter::new(payload_file)),
            payload_hasher: Sha256::new(),
            payload_len: 0,
            model_name: model_name.into(),
            entries: Vec::new(),
        })
    }

    fn write_payload_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let writer = self
            .payload_writer
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("archive writer already finalized"))?;
        writer.write_all(bytes)?;
        self.payload_hasher.update(bytes);
        self.payload_len = self
            .payload_len
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| anyhow::anyhow!("archive payload size overflow"))?;
        Ok(())
    }

    fn pad_payload_to_256(&mut self) -> Result<()> {
        let rem = (self.payload_len as usize) % PMEX_ENTRY_ALIGNMENT;
        if rem != 0 {
            let pad = PMEX_ENTRY_ALIGNMENT - rem;
            self.write_payload_bytes(&vec![0u8; pad])?;
        }
        Ok(())
    }

    /// Append a single 256B-aligned `[weights | scales | biases]` expert block.
    #[allow(clippy::too_many_arguments)]
    pub fn add_block(
        &mut self,
        name: impl Into<String>,
        layer: usize,
        expert: usize,
        format: PackFormat,
        weights: &[u8],
        scales: &[u8],
        biases: &[u8],
    ) -> Result<&ArchiveEntry> {
        self.pad_payload_to_256()?;
        let entry_offset = self.payload_len;
        let mut entry_hasher = Sha256::new();

        let mut push_part =
            |this: &mut Self, data: &[u8], pad_before: bool| -> Result<(u64, u64)> {
                if pad_before {
                    let rel = (this.payload_len - entry_offset) as usize;
                    let rem = rel % PMEX_ENTRY_ALIGNMENT;
                    if rem != 0 {
                        let zeros = vec![0u8; PMEX_ENTRY_ALIGNMENT - rem];
                        this.write_payload_bytes(&zeros)?;
                        entry_hasher.update(&zeros);
                    }
                }
                let rel_off = this.payload_len - entry_offset;
                if !data.is_empty() {
                    this.write_payload_bytes(data)?;
                    entry_hasher.update(data);
                }
                Ok((rel_off, data.len() as u64))
            };

        let _ = push_part(self, weights, false)?;
        let (scales_offset, scales_size) = if scales.is_empty() {
            (0, 0)
        } else {
            push_part(self, scales, true)?
        };
        let (biases_offset, biases_size) = if biases.is_empty() {
            (0, 0)
        } else {
            push_part(self, biases, true)?
        };

        let entry_size = self.payload_len - entry_offset;
        let digest: [u8; 32] = entry_hasher.finalize().into();

        // Keep every subsequent entry aligned to 256 bytes inside the payload.
        self.pad_payload_to_256()?;

        self.entries.push(ArchiveEntry {
            name: name.into(),
            layer,
            expert,
            format,
            offset: entry_offset,
            size: entry_size,
            scales_offset,
            scales_size,
            biases_offset,
            biases_size,
            sha256: hex_encode(&digest),
        });
        self.entries
            .last()
            .ok_or_else(|| anyhow::anyhow!("missing just-inserted archive entry"))
    }

    /// Append a raw single-buffer expert entry aligned to 256 bytes.
    pub fn add_entry(
        &mut self,
        name: impl Into<String>,
        layer: usize,
        expert: usize,
        format: PackFormat,
        data: &[u8],
    ) -> Result<&ArchiveEntry> {
        self.add_block(name, layer, expert, format, data, &[], &[])
    }

    /// Append an `int4-rans256-g0` entropy-coded expert entry whose weights are a
    /// validated chunk record, `scales` are raw per-row `f32` `.qs` sidecars, and
    /// `table_json` is the shard-local `pmetal.int4-rans256-g0.table` JSON blob.
    pub fn add_rans_entry(
        &mut self,
        name: impl Into<String>,
        layer: usize,
        expert: usize,
        record: &[u8],
        scales: &[u8],
        table_json: &str,
    ) -> Result<&ArchiveEntry> {
        crate::pack_experts::parse_record(record)
            .map_err(|e| anyhow::anyhow!("invalid int4-rans256-g0 record: {e}"))?;
        let _ = crate::pack_experts::RansTable::from_metadata_json(table_json)
            .map_err(|e| anyhow::anyhow!("invalid int4-rans256-g0 table metadata: {e}"))?;
        self.add_block(
            name,
            layer,
            expert,
            PackFormat::Int4RowRans256,
            record,
            scales,
            table_json.as_bytes(),
        )
    }

    /// Finalize the archive, writing header, 64 KiB-aligned manifest, and payload.
    pub fn finish(mut self) -> Result<ArchiveFixedHeader> {
        if let Some(mut writer) = self.payload_writer.take() {
            writer.flush()?;
        }
        let payload_sha256: [u8; 32] = self.payload_hasher.clone().finalize().into();
        let manifest = ArchiveManifest {
            format_version: PMEX_VERSION,
            model_name: self.model_name.clone(),
            entries: self.entries.clone(),
        };
        let manifest_bytes =
            serde_json::to_vec(&manifest).context("failed to serialize .pmex manifest")?;
        let header_len = manifest_bytes.len() as u64;
        ensure!(
            header_len > 0 && header_len <= MAX_MANIFEST_BYTES,
            "invalid .pmex manifest length {header_len}"
        );
        let manifest_sha256 = sha256_bytes(&manifest_bytes);
        let payload_offset = (PMEX_FIXED_HEADER_LEN as u64)
            .checked_add(header_len)
            .and_then(|end| checked_align_up(end, PMEX_PAYLOAD_ALIGNMENT as u64))
            .ok_or_else(|| anyhow::anyhow!("overflow computing .pmex payload_offset"))?;
        let file_size = payload_offset
            .checked_add(self.payload_len)
            .ok_or_else(|| anyhow::anyhow!("overflow computing .pmex file_size"))?;
        let header = ArchiveFixedHeader {
            version: PMEX_VERSION,
            flags: PMEX_FLAG_SHA256 | PMEX_FLAG_PAGE_ALIGNED_64K,
            header_len,
            payload_offset,
            payload_len: self.payload_len,
            entry_alignment: PMEX_ENTRY_ALIGNMENT as u32,
            payload_alignment: PMEX_PAYLOAD_ALIGNMENT as u32,
            file_size,
            manifest_sha256,
            payload_sha256,
        };

        let out_file = File::create(&self.output_path)
            .with_context(|| format!("failed to create {}", self.output_path.display()))?;
        let mut out = BufWriter::new(out_file);
        out.write_all(&header.to_bytes())?;
        out.write_all(&manifest_bytes)?;
        let pad_len = (payload_offset - (PMEX_FIXED_HEADER_LEN as u64 + header_len)) as usize;
        let zero_chunk = vec![0u8; pad_len.min(PMEX_PAYLOAD_ALIGNMENT)];
        let mut remaining_pad = pad_len;
        while remaining_pad > 0 {
            let chunk = remaining_pad.min(zero_chunk.len());
            out.write_all(&zero_chunk[..chunk])?;
            remaining_pad -= chunk;
        }

        let mut payload_in = File::open(&self.temp_payload_path)
            .with_context(|| format!("failed to reopen {}", self.temp_payload_path.display()))?;
        let mut buf = vec![0u8; STREAM_BUF_BYTES];
        loop {
            let n = payload_in.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
        }
        out.flush()?;
        drop(payload_in);
        let _ = fs::remove_file(&self.temp_payload_path);
        Ok(header)
    }
}

impl Drop for ExpertArchiveWriter {
    fn drop(&mut self) {
        if self.payload_writer.is_some() {
            let _ = self.payload_writer.take();
            let _ = fs::remove_file(&self.temp_payload_path);
        }
    }
}

/// Verified reader for a single-file 256B/64KiB-aligned `.pmex` expert archive.
#[derive(Debug)]
pub struct ExpertArchiveReader {
    file: File,
    header: ArchiveFixedHeader,
    manifest: ArchiveManifest,
    by_name: HashMap<String, usize>,
    by_key: HashMap<(usize, usize), usize>,
}

impl ExpertArchiveReader {
    /// Open a `.pmex` archive and verify header invariants and manifest SHA-256.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut file =
            File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let actual_len = file.metadata()?.len();
        let mut hdr_buf = [0u8; PMEX_FIXED_HEADER_LEN];
        file.read_exact(&mut hdr_buf)
            .with_context(|| format!("failed to read .pmex header from {}", path.display()))?;
        let header = ArchiveFixedHeader::from_bytes(&hdr_buf)?;
        ensure!(
            actual_len == header.file_size,
            ".pmex file size mismatch: header expects {} bytes, actual file has {actual_len}",
            header.file_size
        );

        let mut manifest_bytes = vec![0u8; header.header_len as usize];
        file.seek(SeekFrom::Start(PMEX_FIXED_HEADER_LEN as u64))?;
        file.read_exact(&mut manifest_bytes)?;
        let actual_manifest_sha = sha256_bytes(&manifest_bytes);
        ensure!(
            actual_manifest_sha == header.manifest_sha256,
            ".pmex manifest SHA-256 mismatch (archive header corrupted or tampered)"
        );

        let manifest: ArchiveManifest = serde_json::from_slice(&manifest_bytes)
            .context("failed to parse .pmex JSON manifest")?;
        let mut by_name = HashMap::with_capacity(manifest.entries.len());
        let mut by_key = HashMap::with_capacity(manifest.entries.len());
        for (idx, entry) in manifest.entries.iter().enumerate() {
            ensure!(
                entry.offset.is_multiple_of(PMEX_ENTRY_ALIGNMENT as u64),
                ".pmex entry `{}` offset {} is not 256-byte aligned",
                entry.name,
                entry.offset
            );
            let end = entry
                .offset
                .checked_add(entry.size)
                .ok_or_else(|| anyhow::anyhow!(".pmex entry `{}` offset overflow", entry.name))?;
            ensure!(
                end <= header.payload_len,
                ".pmex entry `{}` exceeds payload bounds ({end} > {})",
                entry.name,
                header.payload_len
            );
            ensure!(
                by_name.insert(entry.name.clone(), idx).is_none(),
                "duplicate .pmex entry name `{}`",
                entry.name
            );
            by_key.insert((entry.layer, entry.expert), idx);
        }

        Ok(Self {
            file,
            header,
            manifest,
            by_name,
            by_key,
        })
    }

    /// Fixed 128-byte header metadata.
    pub fn header(&self) -> &ArchiveFixedHeader {
        &self.header
    }

    /// Parsed JSON manifest.
    pub fn manifest(&self) -> &ArchiveManifest {
        &self.manifest
    }

    /// Look up an entry by name.
    pub fn entry(&self, name: &str) -> Option<&ArchiveEntry> {
        self.by_name
            .get(name)
            .and_then(|&idx| self.manifest.entries.get(idx))
    }

    fn read_raw_range(&self, payload_rel_offset: u64, size: usize) -> Result<Vec<u8>> {
        let abs_offset = self
            .header
            .payload_offset
            .checked_add(payload_rel_offset)
            .ok_or_else(|| anyhow::anyhow!("archive read offset overflow"))?;
        let mut buf = vec![0u8; size];
        if size == 0 {
            return Ok(buf);
        }
        #[cfg(unix)]
        self.file.read_exact_at(&mut buf, abs_offset)?;
        #[cfg(not(unix))]
        {
            let mut cloned = self.file.try_clone()?;
            cloned.seek(SeekFrom::Start(abs_offset))?;
            cloned.read_exact(&mut buf)?;
        }
        Ok(buf)
    }

    /// Read and SHA-256-verify a single entry by name.
    pub fn read_entry(&self, name: &str) -> Result<Vec<u8>> {
        let entry = self
            .entry(name)
            .ok_or_else(|| anyhow::anyhow!(".pmex entry `{name}` not found"))?;
        let data = self.read_raw_range(entry.offset, entry.size as usize)?;
        let actual = hex_encode(&sha256_bytes(&data));
        ensure!(
            actual == entry.sha256,
            ".pmex entry `{name}` SHA-256 mismatch: expected {}, got {actual}",
            entry.sha256
        );
        Ok(data)
    }

    /// Read and SHA-256-verify an expert entry by `(layer, expert)`.
    pub fn read_expert(&self, layer: usize, expert: usize) -> Result<Vec<u8>> {
        let &idx = self.by_key.get(&(layer, expert)).ok_or_else(|| {
            anyhow::anyhow!(".pmex expert (layer={layer}, expert={expert}) not found")
        })?;
        let name = self.manifest.entries[idx].name.clone();
        self.read_entry(&name)
    }

    /// Read, verify, and decode an `int4-rans256-g0` expert entry back into its
    /// packed `int4-row` weight bytes and raw per-row `f32` scale bytes.
    pub fn read_rans_entry(&self, name: &str) -> Result<(Vec<u8>, Vec<u8>)> {
        let entry = self
            .entry(name)
            .ok_or_else(|| anyhow::anyhow!(".pmex entry `{name}` not found"))?;
        ensure!(
            entry.format == PackFormat::Int4RowRans256,
            ".pmex entry `{name}` has format {}, expected int4-rans256-g0",
            entry.format
        );
        let scales_offset = entry.scales_offset as usize;
        let scales_size = entry.scales_size as usize;
        let biases_offset = entry.biases_offset as usize;
        let biases_size = entry.biases_size as usize;
        let block = self.read_entry(name)?;
        let record_end = if scales_size > 0 {
            scales_offset
        } else if biases_size > 0 {
            biases_offset
        } else {
            block.len()
        };
        let record_raw = block
            .get(..record_end)
            .ok_or_else(|| anyhow::anyhow!(".pmex entry `{name}` truncated before record end"))?;
        let record_trimmed = {
            let head = crate::pack_experts::record_header_bytes(crate::pack_experts::RANS_NSTREAMS);
            ensure!(
                record_raw.len() >= head,
                ".pmex entry `{name}` record truncated below header"
            );
            let last_off_pos = 16 + crate::pack_experts::RANS_NSTREAMS * 4;
            let payload_len = read_u32_le(record_raw, last_off_pos)? as usize;
            let exact_len = head + ((payload_len + 15) & !15);
            record_raw
                .get(..exact_len)
                .ok_or_else(|| anyhow::anyhow!(".pmex entry `{name}` truncated inside payload"))?
        };
        let table_bytes = block
            .get(biases_offset..biases_offset + biases_size)
            .ok_or_else(|| anyhow::anyhow!(".pmex entry `{name}` missing rANS table metadata"))?;
        let table_json = std::str::from_utf8(table_bytes)
            .context(".pmex rANS table metadata is not valid UTF-8")?;
        let table = crate::pack_experts::RansTable::from_metadata_json(table_json)
            .map_err(|e| anyhow::anyhow!("invalid rANS table in `{name}`: {e}"))?;
        let packed = crate::pack_experts::decode_record_checked(record_trimmed, &table)
            .map_err(|e| anyhow::anyhow!("failed to decode rANS record `{name}`: {e}"))?;
        let scales = block
            .get(scales_offset..scales_offset + scales_size)
            .ok_or_else(|| anyhow::anyhow!(".pmex entry `{name}` missing scales sub-block"))?
            .to_vec();
        Ok((packed, scales))
    }

    /// Verify the full payload SHA-256 digest and every manifest entry's digest.
    pub fn verify(&self) -> Result<()> {
        let mut hasher = Sha256::new();
        let mut remaining = self.header.payload_len;
        let mut rel_offset = 0u64;
        while remaining > 0 {
            let chunk_len = remaining.min(STREAM_BUF_BYTES as u64) as usize;
            let chunk = self.read_raw_range(rel_offset, chunk_len)?;
            hasher.update(&chunk);
            rel_offset += chunk_len as u64;
            remaining -= chunk_len as u64;
        }
        let actual_payload_sha: [u8; 32] = hasher.finalize().into();
        ensure!(
            actual_payload_sha == self.header.payload_sha256,
            ".pmex payload SHA-256 mismatch (archive payload corrupted or tampered)"
        );
        for entry in &self.manifest.entries {
            let data = self.read_raw_range(entry.offset, entry.size as usize)?;
            let actual = hex_encode(&sha256_bytes(&data));
            if actual != entry.sha256 {
                bail!(
                    ".pmex entry `{}` SHA-256 mismatch: expected {}, got {actual}",
                    entry.name,
                    entry.sha256
                );
            }
        }
        Ok(())
    }
}
