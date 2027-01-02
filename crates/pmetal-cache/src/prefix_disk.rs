//! SSD-backed tier for [`PrefixCache`](crate::prefix_cache::PrefixCache).
//!
//! Spills evicted RAM prefixes to single-file `.pmkv` binary containers
//! (`PMKV0001` fixed 128-byte header, 64-byte-aligned JSON metadata, and raw
//! concatenated tensor bytes with optional 4 MiB chunked ChaCha20-Poly1305
//! encryption at rest). Boot scans read headers only (zero payload bytes read
//! into RAM); payload CRC32C and AEAD tags are verified lazily on cache hit.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

use pmetal_runtime::compat::{Array, Dtype};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kv_cache::{
    CacheMode, ExportedLayerMeta, KVCache, KVCacheConfig, MambaCache, TurboQuantTensorConfig,
};
use crate::pmkv::{
    FIXED_HEADER_LEN, FLAG_ENCRYPTED, FLAG_TURBOQUANT, FixedHeader, PMKV_VERSION, PmkvMeta,
    PmkvTensorEntry, crc32c, decode_var_header, dtype_from_raw_strict, dtype_raw_byte_width,
    encode_var_header, expected_plaintext_len, validate_tensor_entries,
};
use crate::pmkv_aead;

/// Default bounded queue depth for background SSD prefix-cache spills.
pub const DEFAULT_MAX_INFLIGHT_WRITES: usize = 4;

/// Bump whenever the persisted KV layout, metadata semantics, or numerics change.
pub const KV_STATE_REVISION: u32 = 1;

/// Default global cross-model SSD disk cap (32 GiB).
pub const DEFAULT_GLOBAL_DISK_CAP_BYTES: u64 = 32 << 30;

/// Window size for shard content sampling (4 KiB).
const SHARD_SAMPLE_WINDOW: usize = 4096;

/// Disable unified buffer cache (UBC) polling for large SSD cache reads/writes
/// on macOS so cold KV shards never evict active model weights or KV pages.
#[cfg(target_os = "macos")]
pub(crate) fn set_f_nocache(file: &File) {
    use std::os::unix::io::AsRawFd;
    // SAFETY: `file` owns a valid open file descriptor for the duration of this
    // call; `F_NOCACHE` accepts an integer flag and has no pointer preconditions.
    #[allow(unsafe_code)]
    unsafe {
        let _ = libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }
}

/// Create a private cache directory with mode `0o700` on Unix.
pub(crate) fn create_dir_private(dir: &Path) -> io::Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    builder.mode(0o700);
    builder.create(dir)?;
    #[cfg(unix)]
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    Ok(())
}

/// Flush directory entries to durable storage after atomic rename.
pub(crate) fn sync_dir(dir: &Path) {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
}

pub(crate) fn open_readonly_nofollow_nocache(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NOFOLLOW);
    let file = opts.open(path)?;
    #[cfg(target_os = "macos")]
    set_f_nocache(&file);
    Ok(file)
}

/// Open a regular, single-link (`nlink == 1`) file without following symlinks.
pub(crate) fn open_verified_regular_nofollow(path: &Path) -> io::Result<(File, fs::Metadata)> {
    let file = open_readonly_nofollow_nocache(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "cache file is not a regular file",
        ));
    }
    #[cfg(unix)]
    if meta.nlink() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "cache file has unexpected hardlink count",
        ));
    }
    Ok((file, meta))
}

/// Write `bytes` to a fresh `0o600` temp file with `O_NOFOLLOW`, `fsync`, atomic
/// rename to `final_path`, and parent directory `fsync`.
pub(crate) fn write_bytes_atomic_private(
    tmp_path: &Path,
    final_path: &Path,
    bytes: &[u8],
) -> io::Result<()> {
    let _ = fs::remove_file(tmp_path);
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        opts.mode(0o600);
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = opts.open(tmp_path)?;
    #[cfg(unix)]
    file.set_permissions(fs::Permissions::from_mode(0o600))?;
    #[cfg(target_os = "macos")]
    set_f_nocache(&file);
    let write_res = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(tmp_path);
        return Err(e);
    }
    if let Err(e) = fs::rename(tmp_path, final_path) {
        let _ = fs::remove_file(tmp_path);
        return Err(e);
    }
    if let Some(parent) = final_path.parent() {
        sync_dir(parent);
    }
    Ok(())
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let sum = sha256_bytes(bytes);
    let mut hex = String::with_capacity(64);
    for b in sum {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn file_mtime_ms(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_millis() as u64)
}

fn default_kv_state_revision() -> u32 {
    KV_STATE_REVISION
}

fn default_crate_version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

/// Runtime execution flags included in content-sampled cache fingerprints.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeFingerprintFlags {
    /// Active weight/KV quantization mode identifier (e.g. `"bf16"`, `"q4_0"`).
    pub quant_mode: String,
    /// Whether multi-token prediction (MTP) heads are active.
    pub mtp_enabled: bool,
    /// Speculative decoding mode identifier (empty when disabled).
    pub spec_mode: String,
    /// Whether Hadamard rotation is active.
    pub hadamard_enabled: bool,
}

/// Content-sampled fingerprint of a model directory and runtime flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelContentFingerprint {
    /// SHA-256 hex digest of canonicalized `config.json`.
    pub config_json_sha256: String,
    /// Sorted `(filename, byte_len)` pairs for all `.safetensors` shards.
    pub shard_names_and_lens: Vec<(String, u64)>,
    /// SHA-256 hex digest over 5×4 KiB evenly-spaced content samples per shard.
    pub shard_samples_sha256: String,
    /// Runtime feature and quantization flags.
    pub runtime_flags: RuntimeFingerprintFlags,
}

fn sample_offsets(len: u64) -> Vec<(u64, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let w = SHARD_SAMPLE_WINDOW as u64;
    if len <= 5 * w {
        return vec![(0, len as usize)];
    }
    let last = len - w;
    let mut offs = vec![0u64, len / 4, len / 2, (len / 4) * 3, last];
    offs.sort_unstable();
    offs.dedup();
    offs.into_iter().map(|o| (o, SHARD_SAMPLE_WINDOW)).collect()
}

/// Compute a content-sampled fingerprint for `model_dir` without reading full
/// weight shards into RAM.
///
/// Hashes canonicalized `config.json`, records sorted `.safetensors` shard
/// names and lengths, and reads 5×4 KiB evenly-spaced content samples per shard
/// via positional `read_exact_at`.
pub fn compute_model_content_fingerprint(
    model_dir: &Path,
    runtime_flags: RuntimeFingerprintFlags,
) -> io::Result<ModelContentFingerprint> {
    let config_raw = fs::read(model_dir.join("config.json"))?;
    let config_val: serde_json::Value = serde_json::from_slice(&config_raw)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    let canonical_cfg = crate::save_points::canonical_json_bytes(&config_val);
    let config_json_sha256 = sha256_hex_bytes(&canonical_cfg);

    let mut shards: Vec<(String, PathBuf)> = Vec::new();
    for item in fs::read_dir(model_dir)? {
        let entry = item?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors")
            && let Some(name) = path.file_name().and_then(|s| s.to_str())
            && entry.file_type().is_ok_and(|t| t.is_file())
        {
            shards.push((name.to_owned(), path));
        }
    }
    shards.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut shard_names_and_lens = Vec::with_capacity(shards.len());
    let mut sample_hasher = Sha256::new();
    for (name, path) in shards {
        let file = open_readonly_nofollow_nocache(&path)?;
        let len = file.metadata()?.len();
        shard_names_and_lens.push((name.clone(), len));
        sample_hasher.update((name.len() as u64).to_le_bytes());
        sample_hasher.update(name.as_bytes());
        sample_hasher.update(len.to_le_bytes());

        let mut buf = vec![0u8; SHARD_SAMPLE_WINDOW];
        for (off, take) in sample_offsets(len) {
            if buf.len() != take {
                buf.resize(take, 0);
            }
            #[cfg(unix)]
            file.read_exact_at(&mut buf[..take], off)?;
            #[cfg(not(unix))]
            {
                use std::io::Seek;
                let mut f = &file;
                f.seek(io::SeekFrom::Start(off))?;
                f.read_exact(&mut buf[..take])?;
            }
            sample_hasher.update(off.to_le_bytes());
            sample_hasher.update((take as u64).to_le_bytes());
            sample_hasher.update(&buf[..take]);
        }
    }
    let sum = sample_hasher.finalize();
    let mut shard_samples_sha256 = String::with_capacity(64);
    for b in sum {
        use std::fmt::Write as _;
        let _ = write!(&mut shard_samples_sha256, "{b:02x}");
    }

    Ok(ModelContentFingerprint {
        config_json_sha256,
        shard_names_and_lens,
        shard_samples_sha256,
        runtime_flags,
    })
}

/// Serializable mirror of [`TurboQuantTensorConfig`] for disk metadata
/// compatibility checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum TurboTensorFingerprint {
    Uniform {
        bits: u8,
    },
    Mixed {
        regular_bits: u8,
        outlier_bits: u8,
        outlier_count: usize,
    },
}

impl From<TurboQuantTensorConfig> for TurboTensorFingerprint {
    fn from(cfg: TurboQuantTensorConfig) -> Self {
        match cfg {
            TurboQuantTensorConfig::Uniform { bits } => Self::Uniform { bits },
            TurboQuantTensorConfig::Mixed {
                regular_bits,
                outlier_bits,
                outlier_count,
            } => Self::Mixed {
                regular_bits,
                outlier_bits,
                outlier_count,
            },
        }
    }
}

/// Serializable mirror of [`CacheMode`] for disk metadata compatibility checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub(crate) enum ModeFingerprint {
    Standard,
    LayerWindows {
        windows: Vec<Option<usize>>,
    },
    SlidingWindow {
        window_size: usize,
    },
    Rotating {
        max_size: usize,
        keep: usize,
    },
    Quantized {
        bits: u8,
        group_size: usize,
    },
    AsymmetricQuantized {
        key_bits: u8,
        value_bits: u8,
        group_size: usize,
    },
    TurboQuant {
        keys: TurboTensorFingerprint,
        values: TurboTensorFingerprint,
        recent_window: Option<usize>,
        sink_tokens: usize,
        center_keys: bool,
        scale_key_channels: bool,
        rotation_seed: u64,
        rotation_kind: String,
    },
}

/// Serializable mirror of [`KVCacheConfig`].
///
/// Intentionally excludes `max_seq_len` so context-length tuning does not
/// invalidate persisted SSD caches (individual restored entries are still
/// bounds-checked against the caller's active `max_seq_len` on import).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct KvConfigFingerprint {
    #[serde(default = "default_kv_state_revision")]
    pub(crate) state_revision: u32,
    #[serde(default = "default_crate_version")]
    pub(crate) crate_version: String,
    #[serde(default)]
    pub(crate) model_namespace: String,
    #[serde(default)]
    pub(crate) mamba_num_layers: Option<usize>,
    pub(crate) num_layers: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) value_head_dim: usize,
    pub(crate) dtype_raw: i32,
    pub(crate) mode: ModeFingerprint,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) layer_shapes: Vec<(usize, usize, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) content_fingerprint: Option<ModelContentFingerprint>,
}

impl KvConfigFingerprint {
    pub(crate) fn from_config_with(
        cfg: &KVCacheConfig,
        model_namespace: &str,
        mamba_num_layers: Option<usize>,
    ) -> Self {
        Self::from_config_detailed(cfg, model_namespace, mamba_num_layers, None)
    }

    pub(crate) fn from_config_detailed(
        cfg: &KVCacheConfig,
        model_namespace: &str,
        mamba_num_layers: Option<usize>,
        content_fingerprint: Option<ModelContentFingerprint>,
    ) -> Self {
        let mode = match cfg.mode {
            CacheMode::Standard => match cfg.layer_windows() {
                Some(windows) => ModeFingerprint::LayerWindows {
                    windows: windows.to_vec(),
                },
                None => ModeFingerprint::Standard,
            },
            CacheMode::SlidingWindow { window_size } => {
                ModeFingerprint::SlidingWindow { window_size }
            }
            CacheMode::Rotating { max_size, keep } => ModeFingerprint::Rotating { max_size, keep },
            CacheMode::Quantized { bits, group_size } => {
                ModeFingerprint::Quantized { bits, group_size }
            }
            CacheMode::AsymmetricQuantized {
                key_bits,
                value_bits,
                group_size,
            } => ModeFingerprint::AsymmetricQuantized {
                key_bits,
                value_bits,
                group_size,
            },
            CacheMode::TurboQuant { config } => ModeFingerprint::TurboQuant {
                keys: config.keys.into(),
                values: config.values.into(),
                recent_window: config.recent_window,
                sink_tokens: config.sink_tokens,
                center_keys: config.center_keys,
                scale_key_channels: config.scale_key_channels,
                rotation_seed: crate::kv_cache::turbo_rotation_seed(),
                rotation_kind: crate::kv_cache::turbo_rotation_kind().to_owned(),
            },
        };
        Self {
            state_revision: KV_STATE_REVISION,
            crate_version: default_crate_version(),
            model_namespace: model_namespace.to_owned(),
            mamba_num_layers,
            num_layers: cfg.num_layers,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            value_head_dim: cfg.value_head_dim,
            dtype_raw: cfg.dtype.as_i32(),
            layer_shapes: cfg.layer_shapes.clone(),
            mode,
            content_fingerprint,
        }
    }

    pub(crate) fn canonical_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        let value = serde_json::to_value(self)?;
        Ok(crate::save_points::canonical_json_bytes(&value))
    }

    fn sha256(&self) -> Result<[u8; 32], serde_json::Error> {
        let bytes = self.canonical_bytes()?;
        Ok(sha256_bytes(&bytes))
    }
}

pub(crate) use crate::radix_index::{RadixEntryMeta, RadixNode, common_prefix};

#[derive(Debug)]
struct DiskEntry {
    meta: PmkvMeta,
    header: FixedHeader,
    file_bytes: usize,
    path: PathBuf,
}

impl RadixEntryMeta for DiskEntry {
    fn tokens_slice(&self) -> &[u32] {
        &self.meta.tokens
    }

    fn mark_positions(&self) -> &[usize] {
        &self.meta.mark_positions
    }
}

/// Decoded full entry loaded from SSD for promotion into RAM and rollback to `usable_len`.
pub(crate) struct LoadedDiskEntry {
    pub(crate) tokens: Vec<u32>,
    pub(crate) cache: KVCache,
    pub(crate) recurrent_marks: Vec<(usize, MambaCache)>,
    pub(crate) usable_len: usize,
}

struct OwnedTensorBlob {
    name: String,
    dtype_raw: i32,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

struct WriteJob {
    dir: PathBuf,
    digest: String,
    tokens: Vec<u32>,
    kv_fp: KvConfigFingerprint,
    total_tokens: usize,
    token_count_layer: Option<usize>,
    layer_metas: Vec<ExportedLayerMeta>,
    mamba_num_layers: usize,
    mark_positions: Vec<usize>,
    mark_slots: Vec<Vec<(usize, bool, bool)>>,
    max_bytes: usize,
    last_used: u64,
    created_ms: u64,
    encryption_key: Option<[u8; 32]>,
    blobs: Vec<OwnedTensorBlob>,
}

enum WriteOutcome {
    Stored {
        digest: String,
        meta: Box<PmkvMeta>,
        header: FixedHeader,
        file_bytes: usize,
        path: PathBuf,
    },
    Skipped {
        digest: String,
    },
}

struct AsyncDiskWriter {
    job_tx: Option<mpsc::SyncSender<WriteJob>>,
    outcome_rx: mpsc::Receiver<WriteOutcome>,
    worker: Option<JoinHandle<()>>,
    inflight_state: Arc<(Mutex<usize>, Condvar)>,
    pending_digests: HashSet<String>,
    dropped_writes: u64,
}

impl std::fmt::Debug for AsyncDiskWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncDiskWriter")
            .field("pending", &self.pending_count())
            .field("dropped_writes", &self.dropped_writes)
            .finish_non_exhaustive()
    }
}

fn snapshot_tensors(tensors: Vec<(String, Array)>) -> Option<Vec<OwnedTensorBlob>> {
    let mut blobs = Vec::with_capacity(tensors.len());
    for (name, arr) in tensors {
        let dtype_raw = arr.dtype_raw();
        dtype_raw_byte_width(dtype_raw)?;
        let shape: Vec<usize> = arr.shape().iter().map(|&d| d.max(0) as usize).collect();
        let bytes = match arr.to_raw_bytes() {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(
                    target: "pmetal_cache::prefix_disk",
                    tensor = %name,
                    error = %e,
                    "failed snapshotting tensor bytes for disk spill"
                );
                return None;
            }
        };
        blobs.push(OwnedTensorBlob {
            name,
            dtype_raw,
            shape,
            bytes,
        });
    }
    Some(blobs)
}

fn decode_raw_tensors(
    entries: &[PmkvTensorEntry],
    payload: &[u8],
) -> io::Result<HashMap<String, Array>> {
    validate_tensor_entries(entries, payload.len() as u64)?;
    let mut tensors = HashMap::with_capacity(entries.len());
    for entry in entries {
        let dt = dtype_from_raw_strict(entry.dtype_raw)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid tensor dtype"))?;
        let width = dtype_raw_byte_width(entry.dtype_raw).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "unsupported tensor dtype")
        })?;
        let start = entry.offset as usize;
        let end = start
            .checked_add(entry.len as usize)
            .filter(|&e| e <= payload.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "tensor slice OOB"))?;
        let slice = &payload[start..end];
        let scalar = entry.shape.is_empty();
        let mut byte_shape: Vec<i32> = entry
            .shape
            .iter()
            .map(|&d| i32::try_from(d))
            .collect::<Result<_, _>>()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "dim exceeds i32::MAX"))?;
        if scalar {
            byte_shape.push(1);
        }
        if let Some(last) = byte_shape.last_mut() {
            let width_i32 = i32::try_from(width)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "width overflow"))?;
            *last = last
                .checked_mul(width_i32)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "byte width overflow"))?;
        }
        let bytes = Array::from_u8_slice(slice, &byte_shape);
        let arr = if dt == Dtype::Uint8 {
            bytes
        } else {
            bytes.view(dt)
        };
        let arr = if scalar { arr.reshape(&[]) } else { arr };
        tensors.insert(entry.name.clone(), arr);
    }
    Ok(tensors)
}

fn execute_write_job(job: WriteJob) -> WriteOutcome {
    let tmp_path = job.dir.join(format!("{}.tmp.pmkv", job.digest));
    let final_path = job.dir.join(format!("{}.pmkv", job.digest));

    let Ok(fp_sha) = job.kv_fp.sha256() else {
        tracing::warn!(
            target: "pmetal_cache::prefix_disk",
            digest = %job.digest,
            "failed hashing KvConfigFingerprint"
        );
        return WriteOutcome::Skipped { digest: job.digest };
    };

    let mut tensor_entries = Vec::with_capacity(job.blobs.len());
    let mut plaintext_len = 0usize;
    for blob in &job.blobs {
        let Some(next) = plaintext_len.checked_add(blob.bytes.len()) else {
            return WriteOutcome::Skipped { digest: job.digest };
        };
        tensor_entries.push(PmkvTensorEntry {
            name: blob.name.clone(),
            dtype_raw: blob.dtype_raw,
            shape: blob.shape.clone(),
            offset: plaintext_len as u64,
            len: blob.bytes.len() as u64,
        });
        plaintext_len = next;
    }

    let mut plaintext = Vec::with_capacity(plaintext_len);
    for blob in &job.blobs {
        plaintext.extend_from_slice(&blob.bytes);
    }
    let payload_crc32c = crc32c(&plaintext);

    let meta = PmkvMeta {
        digest: job.digest.clone(),
        kv_config: job.kv_fp,
        tokens: job.tokens,
        total_tokens: job.total_tokens,
        token_count_layer: job.token_count_layer,
        layer_metas: job.layer_metas,
        mamba_num_layers: job.mamba_num_layers,
        mark_positions: job.mark_positions,
        mark_slots: job.mark_slots,
        tensor_entries,
        last_used: job.last_used,
    };

    let (var_buf, var_crc32c) = match encode_var_header(&meta) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(
                target: "pmetal_cache::prefix_disk",
                digest = %job.digest,
                error = %e,
                "failed encoding PMKV variable header"
            );
            return WriteOutcome::Skipped { digest: job.digest };
        }
    };
    let header_len = FIXED_HEADER_LEN + var_buf.len();

    let is_turboquant = matches!(meta.kv_config.mode, ModeFingerprint::TurboQuant { .. });
    let (mut flags, nonce_prefix, on_disk_payload_len) = if job.encryption_key.is_some() {
        let Ok(nonce) = pmkv_aead::random_nonce_prefix() else {
            tracing::warn!(
                target: "pmetal_cache::prefix_disk",
                digest = %job.digest,
                "failed generating random nonce prefix for encrypted PMKV write"
            );
            return WriteOutcome::Skipped { digest: job.digest };
        };
        let Some(ct_len) = pmkv_aead::encrypted_len(plaintext.len() as u64) else {
            return WriteOutcome::Skipped { digest: job.digest };
        };
        (FLAG_ENCRYPTED, nonce, ct_len)
    } else {
        (0u32, [0u8; 12], plaintext.len() as u64)
    };
    if is_turboquant {
        flags |= FLAG_TURBOQUANT;
    }

    let Some(file_bytes_u64) = (header_len as u64).checked_add(on_disk_payload_len) else {
        return WriteOutcome::Skipped { digest: job.digest };
    };
    let file_bytes = file_bytes_u64 as usize;
    if job.max_bytes > 0 && file_bytes > job.max_bytes {
        return WriteOutcome::Skipped { digest: job.digest };
    }

    let header = FixedHeader {
        version: PMKV_VERSION,
        flags,
        fingerprint: fp_sha,
        header_len: header_len as u64,
        payload_len: on_disk_payload_len,
        n_tokens: meta.tokens.len() as u64,
        created_ms: job.created_ms,
        n_bufs: meta.tensor_entries.len() as u32,
        mamba_num_layers: meta.mamba_num_layers as u32,
        payload_crc32c,
        var_crc32c,
        nonce_prefix,
        reserved: [0u8; 16],
        header_crc32c: 0,
    };
    let fixed_bytes = header.encode();
    let header = match FixedHeader::decode(&fixed_bytes) {
        Ok(h) => h,
        Err(_) => return WriteOutcome::Skipped { digest: job.digest },
    };

    let mut full_header = Vec::with_capacity(header_len);
    full_header.extend_from_slice(&fixed_bytes);
    full_header.extend_from_slice(&var_buf);

    let payload_bytes = if let Some(key) = &job.encryption_key {
        match pmkv_aead::encrypt_chunked(key, &nonce_prefix, &full_header, &plaintext) {
            Ok(ct) => ct,
            Err(e) => {
                tracing::warn!(
                    target: "pmetal_cache::prefix_disk",
                    digest = %job.digest,
                    error = %e,
                    "failed encrypting PMKV payload"
                );
                return WriteOutcome::Skipped { digest: job.digest };
            }
        }
    } else {
        plaintext
    };

    let mut file_buf = Vec::with_capacity(file_bytes);
    file_buf.extend_from_slice(&full_header);
    file_buf.extend_from_slice(&payload_bytes);

    if let Err(e) = write_bytes_atomic_private(&tmp_path, &final_path, &file_buf) {
        tracing::warn!(
            target: "pmetal_cache::prefix_disk",
            path = %final_path.display(),
            error = %e,
            "failed atomically writing PMKV cache file"
        );
        return WriteOutcome::Skipped { digest: job.digest };
    }

    WriteOutcome::Stored {
        digest: job.digest,
        meta: Box::new(meta),
        header,
        file_bytes,
        path: final_path,
    }
}

impl AsyncDiskWriter {
    fn spawn(max_inflight: usize) -> io::Result<Self> {
        let (job_tx, job_rx) = mpsc::sync_channel::<WriteJob>(max_inflight.max(1));
        let (outcome_tx, outcome_rx) = mpsc::channel::<WriteOutcome>();
        let inflight_state = Arc::new((Mutex::new(0usize), Condvar::new()));
        let inflight_worker = Arc::clone(&inflight_state);

        let worker = std::thread::Builder::new()
            .name("prefix-disk-writer".to_owned())
            .spawn(move || {
                #[cfg(target_os = "macos")]
                {
                    // SAFETY: Setting QoS on the current background worker thread
                    // has no memory safety preconditions and isolates SSD spills
                    // from latency-critical decode/read paths.
                    #[allow(unsafe_code)]
                    unsafe {
                        libc::pthread_set_qos_class_self_np(
                            libc::qos_class_t::QOS_CLASS_UTILITY,
                            0,
                        );
                    }
                }
                while let Ok(job) = job_rx.recv() {
                    let outcome = execute_write_job(job);
                    let _ = outcome_tx.send(outcome);
                    let (lock, cvar) = &*inflight_worker;
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *guard = guard.saturating_sub(1);
                    cvar.notify_all();
                }
            })?;

        Ok(Self {
            job_tx: Some(job_tx),
            outcome_rx,
            worker: Some(worker),
            inflight_state,
            pending_digests: HashSet::new(),
            dropped_writes: 0,
        })
    }

    fn pending_count(&self) -> usize {
        let (lock, _) = &*self.inflight_state;
        *lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn try_submit(&mut self, job: WriteJob) {
        let Some(tx) = &self.job_tx else {
            return;
        };
        let digest = job.digest.clone();
        {
            let (lock, _) = &*self.inflight_state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            *guard += 1;
        }
        match tx.try_send(job) {
            Ok(()) => {
                self.pending_digests.insert(digest);
            }
            Err(mpsc::TrySendError::Full(_)) | Err(mpsc::TrySendError::Disconnected(_)) => {
                let (lock, cvar) = &*self.inflight_state;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                *guard = guard.saturating_sub(1);
                cvar.notify_all();
                self.dropped_writes = self.dropped_writes.saturating_add(1);
                tracing::debug!(
                    target: "pmetal_cache::prefix_disk",
                    digest = %digest,
                    dropped_writes = self.dropped_writes,
                    "prefix disk spill queue full; dropping write to protect decode latency"
                );
            }
        }
    }

    fn wait_idle(&self) {
        let (lock, cvar) = &*self.inflight_state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *guard > 0 {
            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn shutdown(&mut self) {
        self.job_tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Persistent SSD-backed tier for evicted prefix-cache entries.
#[derive(Debug)]
pub struct PrefixDiskTier {
    dir: PathBuf,
    max_bytes: usize,
    global_disk_cap_bytes: u64,
    current_bytes: usize,
    clock: u64,
    last_created_ms: u64,
    next_id: u64,
    entries: HashMap<u64, DiskEntry>,
    digest_to_id: HashMap<String, u64>,
    radix: RadixNode,
    lru: BTreeSet<(u64, u64)>,
    content_fingerprint: Option<ModelContentFingerprint>,
    encryption_key: Option<[u8; 32]>,
    async_writer: Option<AsyncDiskWriter>,
}

impl Drop for PrefixDiskTier {
    fn drop(&mut self) {
        if let Some(writer) = &mut self.async_writer {
            writer.shutdown();
        }
        self.reap_completed();
    }
}

impl PrefixDiskTier {
    /// Open or initialize an SSD prefix-cache directory bounded by `max_bytes`
    /// (`0` disables per-tier byte eviction; the global 32 GiB cross-model cap
    /// remains active unless overridden via [`Self::set_global_disk_cap`]).
    pub fn open(dir: PathBuf, max_bytes: usize) -> io::Result<Self> {
        Self::open_inner(dir, max_bytes, None)
    }

    /// Open or initialize an encrypted SSD prefix-cache directory using 4 MiB
    /// chunked ChaCha20-Poly1305 authenticated encryption at rest.
    pub fn open_encrypted(dir: PathBuf, max_bytes: usize, key: [u8; 32]) -> io::Result<Self> {
        Self::open_inner(dir, max_bytes, Some(key))
    }

    fn open_inner(
        dir: PathBuf,
        max_bytes: usize,
        encryption_key: Option<[u8; 32]>,
    ) -> io::Result<Self> {
        create_dir_private(&dir)?;
        let mut tier = Self {
            dir,
            max_bytes,
            global_disk_cap_bytes: DEFAULT_GLOBAL_DISK_CAP_BYTES,
            current_bytes: 0,
            clock: 0,
            last_created_ms: 0,
            next_id: 1,
            entries: HashMap::new(),
            digest_to_id: HashMap::new(),
            radix: RadixNode::default(),
            lru: BTreeSet::new(),
            content_fingerprint: None,
            encryption_key,
            async_writer: None,
        };
        tier.scan_existing();
        tier.evict_to_budget();
        tier.evict_global_to_cap();
        Ok(tier)
    }

    /// Open or initialize an SSD prefix-cache directory with a bounded
    /// background utility-QoS writer thread.
    pub fn open_async(dir: PathBuf, max_bytes: usize, max_inflight: usize) -> io::Result<Self> {
        let mut tier = Self::open(dir, max_bytes)?;
        tier.async_writer = Some(AsyncDiskWriter::spawn(max_inflight)?);
        Ok(tier)
    }

    /// Enable 4 MiB chunked ChaCha20-Poly1305 encryption at rest with `key`
    /// and rescan the cache directory so encrypted entries become visible.
    pub fn with_encryption_key(mut self, key: [u8; 32]) -> Self {
        self.encryption_key = Some(key);
        self.rescan();
        self
    }

    /// Bind an optional content-sampled [`ModelContentFingerprint`] so entries
    /// written under different shard samples, configs, or runtime flags are rejected.
    pub fn set_content_fingerprint(&mut self, fp: Option<ModelContentFingerprint>) {
        self.content_fingerprint = fp;
    }

    /// Override the global cross-model SSD disk cap (`0` disables global cap).
    pub fn set_global_disk_cap(&mut self, cap_bytes: u64) {
        self.global_disk_cap_bytes = cap_bytes;
        self.evict_global_to_cap();
    }

    /// Active global cross-model SSD disk cap in bytes (`0` = unbounded).
    pub fn global_disk_cap(&self) -> u64 {
        self.global_disk_cap_bytes
    }

    /// Number of background spills currently queued or being written.
    pub fn pending_writes(&self) -> usize {
        self.async_writer
            .as_ref()
            .map_or(0, AsyncDiskWriter::pending_count)
    }

    /// Total number of background spills dropped because the bounded queue was full.
    pub fn dropped_writes(&self) -> u64 {
        self.async_writer.as_ref().map_or(0, |w| w.dropped_writes)
    }

    fn rescan(&mut self) {
        self.entries.clear();
        self.digest_to_id.clear();
        self.radix = RadixNode::default();
        self.lru.clear();
        self.current_bytes = 0;
        self.scan_existing();
        self.evict_to_budget();
        self.evict_global_to_cap();
    }

    /// Drain completed background writes into the disk index.
    pub(crate) fn reap_completed(&mut self) {
        let mut outcomes = Vec::new();
        if let Some(writer) = &mut self.async_writer {
            while let Ok(outcome) = writer.outcome_rx.try_recv() {
                match &outcome {
                    WriteOutcome::Stored { digest, .. } | WriteOutcome::Skipped { digest } => {
                        writer.pending_digests.remove(digest);
                    }
                }
                outcomes.push(outcome);
            }
        }
        let mut stored_any = false;
        for outcome in outcomes {
            if let WriteOutcome::Stored {
                digest,
                mut meta,
                header,
                file_bytes,
                path,
            } = outcome
            {
                if let Some(&old_id) = self.digest_to_id.get(&digest) {
                    // The worker already atomically renamed the new `.pmkv` file onto
                    // the digest path, so keep the file and retire only the stale index row.
                    self.remove_entry_from_index(old_id, false);
                }
                if self.max_bytes > 0 && file_bytes > self.max_bytes {
                    let _ = fs::remove_file(&path);
                    continue;
                }
                let last_used = meta.last_used.max(1);
                self.clock = self.clock.max(last_used);
                meta.last_used = last_used;
                let id = self.alloc_id();
                self.current_bytes = self.current_bytes.saturating_add(file_bytes);
                self.digest_to_id.insert(digest, id);
                self.lru.insert((last_used, id));
                let eligible = is_prefix_eligible(&meta.tokens, &meta.mark_positions);
                self.radix.insert(&meta.tokens, id, eligible);
                self.entries.insert(
                    id,
                    DiskEntry {
                        meta: *meta,
                        header,
                        file_bytes,
                        path,
                    },
                );
                stored_any = true;
            }
        }
        self.evict_to_budget();
        if stored_any {
            self.evict_global_to_cap();
        }
    }

    /// Wait for all queued background spills to finish and register them.
    pub fn flush(&mut self) {
        if let Some(writer) = &self.async_writer {
            writer.wait_idle();
        }
        self.reap_completed();
    }

    /// Directory where prefix `.pmkv` files live on disk.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Total bytes stored in the SSD tier.
    pub fn bytes(&self) -> usize {
        self.current_bytes
    }

    /// Number of entries indexed on disk.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no entries exist on disk.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Maximum byte budget for disk storage (`0` = unbounded).
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Header-only `.pmkv` boot scan: reads only the fixed 128-byte header and
    /// variable JSON metadata section, never reading payload bytes into RAM.
    fn scan_existing(&mut self) {
        let Ok(read_dir) = fs::read_dir(&self.dir) else {
            return;
        };
        for item in read_dir.flatten() {
            let path = item.path();
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            // Only manage files matching `<sha256>.<ext>`; never touch unrelated files.
            let Some((digest, ext)) = fname.split_once('.') else {
                continue;
            };
            if !crate::paged_prefix::is_valid_sha256_hex(digest) {
                continue;
            }
            match ext {
                "tmp.pmkv" | "tmp.safetensors" | "tmp.json" | "partial" => {
                    if item.file_type().is_ok_and(|ty| ty.is_file()) {
                        let _ = fs::remove_file(&path);
                    }
                }
                "pmkv" => {
                    let (mut file, file_meta) = match open_verified_regular_nofollow(&path) {
                        Ok(pair) => pair,
                        Err(e) => {
                            // Refuse symlinks, hardlinks (nlink > 1), and non-regular files
                            // without following or deleting their targets.
                            tracing::warn!(
                                target: "pmetal_cache::prefix_disk",
                                path = %path.display(),
                                error = %e,
                                "ignoring unsafe PMKV cache file"
                            );
                            continue;
                        }
                    };
                    let (header, meta, file_len) =
                        match read_and_validate_pmkv_header(&mut file, &file_meta, digest) {
                            Ok(v) => v,
                            Err(e) => {
                                tracing::warn!(
                                    target: "pmetal_cache::prefix_disk",
                                    path = %path.display(),
                                    error = %e,
                                    "removing corrupt or obsolete PMKV cache file"
                                );
                                drop(file);
                                let _ = fs::remove_file(&path);
                                continue;
                            }
                        };
                    // Leave encrypted files untouched on disk when no key is configured.
                    if header.is_encrypted() && self.encryption_key.is_none() {
                        continue;
                    }
                    let id = self.alloc_id();
                    self.clock = self.clock.max(meta.last_used);
                    self.last_created_ms = self.last_created_ms.max(header.created_ms);
                    self.current_bytes = self.current_bytes.saturating_add(file_len);
                    self.digest_to_id.insert(meta.digest.clone(), id);
                    self.lru.insert((meta.last_used, id));
                    let eligible = is_prefix_eligible(&meta.tokens, &meta.mark_positions);
                    self.radix.insert(&meta.tokens, id, eligible);
                    self.entries.insert(
                        id,
                        DiskEntry {
                            meta,
                            header,
                            file_bytes: file_len,
                            path,
                        },
                    );
                }
                _ => {}
            }
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn next_created_ms(&mut self) -> u64 {
        let ms = now_unix_ms().max(self.last_created_ms.saturating_add(1));
        self.last_created_ms = ms;
        ms
    }

    pub(crate) fn remove_entry(&mut self, id: u64) {
        self.remove_entry_from_index(id, true);
    }

    fn remove_entry_from_index(&mut self, id: u64, delete_file: bool) {
        if let Some(old) = self.entries.remove(&id) {
            self.lru.remove(&(old.meta.last_used, id));
            self.digest_to_id.remove(&old.meta.digest);
            self.current_bytes = self.current_bytes.saturating_sub(old.file_bytes);
            let eligible = is_prefix_eligible(&old.meta.tokens, &old.meta.mark_positions);
            self.radix.remove(&old.meta.tokens, id, eligible);
            if delete_file {
                let _ = fs::remove_file(&old.path);
            }
        }
    }

    fn evict_to_budget(&mut self) {
        if self.max_bytes == 0 {
            return;
        }
        while self.current_bytes > self.max_bytes {
            let Some(&(_, oldest_id)) = self.lru.first() else {
                break;
            };
            self.remove_entry(oldest_id);
        }
    }

    /// Enforce `global_disk_cap_bytes` across ALL `.pmkv` files in `self.dir`
    /// (including sibling/foreign models) without reading any payloads.
    fn evict_global_to_cap(&mut self) {
        if self.global_disk_cap_bytes == 0 {
            return;
        }
        let Ok(read_dir) = fs::read_dir(&self.dir) else {
            return;
        };
        let mut files: Vec<(u64, u64, PathBuf, u64)> = Vec::new();
        let mut total = 0u64;
        for item in read_dir.flatten() {
            let path = item.path();
            if path.extension().and_then(|s| s.to_str()) != Some("pmkv") {
                continue;
            }
            if path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.ends_with(".tmp.pmkv"))
            {
                continue;
            }
            let Ok((mut file, meta)) = open_verified_regular_nofollow(&path) else {
                continue;
            };
            let len = meta.len();
            let mtime_ms = file_mtime_ms(&meta);
            let mut fixed = [0u8; FIXED_HEADER_LEN];
            let created_ms = if file.read_exact(&mut fixed).is_ok()
                && let Ok(hdr) = FixedHeader::decode(&fixed)
                && hdr.created_ms > 0
            {
                hdr.created_ms
            } else {
                mtime_ms
            };
            // Honor explicitly backdated mtimes while keeping monotonic created_ms
            // ordering for writes occurring within the same wall-clock second.
            let age_key = if mtime_ms < created_ms.saturating_sub(1000) {
                mtime_ms
            } else {
                created_ms
            };
            total = total.saturating_add(len);
            files.push((age_key, mtime_ms, path, len));
        }
        if total <= self.global_disk_cap_bytes {
            return;
        }
        files.sort_unstable_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
        for (_, _, path, len) in files {
            if total <= self.global_disk_cap_bytes {
                break;
            }
            let stem_id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|stem| self.digest_to_id.get(stem).copied());
            if let Some(id) = stem_id {
                self.remove_entry(id);
            } else {
                let _ = fs::remove_file(&path);
            }
            total = total.saturating_sub(len);
        }
    }

    /// Remove every entry and its files from disk.
    pub fn clear(&mut self) {
        self.flush();
        let ids: Vec<u64> = self.entries.keys().copied().collect();
        for id in ids {
            self.remove_entry(id);
        }
        self.radix = RadixNode::default();
        self.lru.clear();
        self.current_bytes = 0;
    }

    /// Compute a length-prefixed SHA-256 digest over `tokens` and the JSON
    /// encoding of `kv_fp`. Fails closed if `kv_fp` cannot be serialized.
    pub(crate) fn entry_digest(
        tokens: &[u32],
        kv_fp: &KvConfigFingerprint,
    ) -> Result<String, serde_json::Error> {
        let cfg_bytes = kv_fp.canonical_bytes()?;
        let mut hasher = Sha256::new();
        hasher.update((tokens.len() as u64).to_le_bytes());
        for &tok in tokens {
            hasher.update(tok.to_le_bytes());
        }
        hasher.update((cfg_bytes.len() as u64).to_le_bytes());
        hasher.update(&cfg_bytes);
        let sum = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in sum {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        Ok(hex)
    }

    /// Persist a RAM entry onto disk when evicted (supporting dense, affine,
    /// and TurboQuant 2–4 bit uniform/mixed KV states plus hybrid recurrent
    /// Mamba/GDN marks). Fails softly if the entry alone exceeds `max_bytes`.
    pub(crate) fn store(
        &mut self,
        tokens: &[u32],
        cache: &KVCache,
        recurrent_marks: &[(usize, MambaCache)],
        model_namespace: &str,
    ) {
        if tokens.is_empty() {
            return;
        }
        self.reap_completed();

        let mamba_layers_opt = recurrent_marks.first().map(|(_, m)| m.num_layers());
        let kv_fp = KvConfigFingerprint::from_config_detailed(
            cache.config(),
            model_namespace,
            mamba_layers_opt,
            self.content_fingerprint.clone(),
        );
        let Ok(digest) = Self::entry_digest(tokens, &kv_fp) else {
            tracing::warn!(
                target: "pmetal_cache::prefix_disk",
                "skipping disk prefix store: failed to serialize KvConfigFingerprint"
            );
            return;
        };
        if self
            .async_writer
            .as_ref()
            .is_some_and(|w| w.pending_digests.contains(&digest))
        {
            return;
        }
        if let Some(&existing_id) = self.digest_to_id.get(&digest) {
            let new_positions: Vec<usize> = recurrent_marks.iter().map(|(p, _)| *p).collect();
            let is_richer = self.entries.get(&existing_id).is_some_and(|e| {
                new_positions.len() > e.meta.mark_positions.len()
                    || (new_positions.len() == e.meta.mark_positions.len()
                        && new_positions != e.meta.mark_positions)
            });
            if is_richer {
                if self.async_writer.is_none() {
                    self.remove_entry(existing_id);
                }
            } else {
                self.touch(existing_id);
                return;
            }
        }

        let Some(exported) = cache.export_tensors() else {
            return;
        };
        if exported.tensors.is_empty() && recurrent_marks.is_empty() {
            return;
        }

        let mut all_tensors: Vec<(String, Array)> = exported.tensors;
        let mut mark_positions = Vec::with_capacity(recurrent_marks.len());
        let mut mark_slots = Vec::with_capacity(recurrent_marks.len());
        let mut mamba_num_layers = 0usize;
        for (pos, mamba) in recurrent_marks {
            mark_positions.push(*pos);
            mark_slots.push(mamba.populated_slots());
            mamba_num_layers = mamba_num_layers.max(mamba.num_layers());
            all_tensors.extend(mamba.export_tensors(&format!("m{pos}")));
        }
        if all_tensors.is_empty() {
            return;
        }

        let estimated_bytes: usize = all_tensors.iter().map(|(_, a)| a.nbytes()).sum();
        if self.max_bytes > 0 && estimated_bytes > self.max_bytes {
            return;
        }

        let Some(blobs) = snapshot_tensors(all_tensors) else {
            return;
        };
        let estimated_bytes: usize = blobs.iter().map(|b| b.bytes.len()).sum();
        if self.max_bytes > 0 && estimated_bytes > self.max_bytes {
            return;
        }

        let last_used = self.tick();
        let created_ms = self.next_created_ms();
        let job = WriteJob {
            dir: self.dir.clone(),
            digest,
            tokens: tokens.to_vec(),
            kv_fp,
            total_tokens: exported.total_tokens,
            token_count_layer: exported.token_count_layer,
            layer_metas: exported.layers,
            mamba_num_layers,
            mark_positions: mark_positions.clone(),
            mark_slots,
            max_bytes: self.max_bytes,
            last_used,
            created_ms,
            encryption_key: self.encryption_key,
            blobs,
        };

        if let Some(writer) = &mut self.async_writer {
            writer.try_submit(job);
            return;
        }

        let outcome = execute_write_job(job);
        if let WriteOutcome::Stored {
            digest,
            meta,
            header,
            file_bytes,
            path,
        } = outcome
        {
            let id = self.alloc_id();
            self.current_bytes = self.current_bytes.saturating_add(file_bytes);
            self.digest_to_id.insert(digest, id);
            self.lru.insert((last_used, id));
            let eligible = is_prefix_eligible(tokens, &mark_positions);
            self.radix.insert(tokens, id, eligible);
            self.entries.insert(
                id,
                DiskEntry {
                    meta: *meta,
                    header,
                    file_bytes,
                    path,
                },
            );
            self.evict_to_budget();
            self.evict_global_to_cap();
        }
    }

    fn touch(&mut self, id: u64) {
        let now = self.tick();
        if let Some(entry) = self.entries.get_mut(&id) {
            let old = entry.meta.last_used;
            entry.meta.last_used = now;
            self.lru.remove(&(old, id));
            self.lru.insert((now, id));
        }
    }

    /// Ranked usable matches on disk for `incoming` (without loading payloads).
    pub(crate) fn find_candidates(
        &self,
        incoming: &[u32],
        kv_config: &KVCacheConfig,
        model_namespace: &str,
        expected_mamba_layers: Option<Option<usize>>,
    ) -> Vec<(usize, u64)> {
        self.radix
            .find_candidates(incoming, &self.entries)
            .into_iter()
            .filter(|&(_, id)| {
                let fp = &self.entries[&id].meta.kv_config;
                let base_want = KvConfigFingerprint::from_config_detailed(
                    kv_config,
                    model_namespace,
                    fp.mamba_num_layers,
                    self.content_fingerprint.clone(),
                );
                fp == &base_want
                    && match expected_mamba_layers {
                        Some(want_mamba) => fp.mamba_num_layers == want_mamba,
                        None => true,
                    }
            })
            .collect()
    }

    /// Load an indexed entry by `id`, lazily decrypting (if encrypted) and
    /// verifying `payload_crc32c` and tensor bounds on hit.
    pub(crate) fn load_candidate(
        &mut self,
        id: u64,
        usable_len: usize,
        kv_config: &KVCacheConfig,
        model_namespace: &str,
        expected_mamba_layers: Option<Option<usize>>,
    ) -> Option<LoadedDiskEntry> {
        let (expected_meta, expected_header, path) = {
            let entry = self.entries.get(&id)?;
            (entry.meta.clone(), entry.header, entry.path.clone())
        };
        let fp = &expected_meta.kv_config;
        let base_want = KvConfigFingerprint::from_config_detailed(
            kv_config,
            model_namespace,
            fp.mamba_num_layers,
            self.content_fingerprint.clone(),
        );
        if fp != &base_want || matches!(expected_mamba_layers, Some(w) if fp.mamba_num_layers != w)
        {
            return None;
        }
        let (mut file, file_meta) = match open_verified_regular_nofollow(&path) {
            Ok(pair) => pair,
            Err(e) => {
                tracing::warn!(
                    target: "pmetal_cache::prefix_disk",
                    path = %path.display(),
                    error = %e,
                    "rejecting unsafe or missing PMKV shard on load"
                );
                // Do not delete targets of swapped symlinks/hardlinks.
                self.remove_entry_from_index(id, false);
                return None;
            }
        };
        let load_res = (|| -> io::Result<(Vec<u8>, PmkvMeta, FixedHeader)> {
            let expected_len = expected_header
                .header_len
                .checked_add(expected_header.payload_len)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "length overflow"))?;
            if file_meta.len() != expected_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "PMKV file length changed",
                ));
            }
            let header_len = expected_header.header_len as usize;
            let mut full_header = vec![0u8; header_len];
            file.read_exact(&mut full_header)?;
            let mut fixed_arr = [0u8; FIXED_HEADER_LEN];
            fixed_arr.copy_from_slice(&full_header[..FIXED_HEADER_LEN]);
            let header = FixedHeader::decode(&fixed_arr)?;
            if header != expected_header {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "PMKV fixed header changed",
                ));
            }
            let meta = decode_var_header(&full_header[FIXED_HEADER_LEN..], header.var_crc32c)?;
            let mut raw_payload = vec![0u8; header.payload_len as usize];
            file.read_exact(&mut raw_payload)?;
            let plaintext = if header.is_encrypted() {
                let key = self.encryption_key.as_ref().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::PermissionDenied, "missing encryption key")
                })?;
                pmkv_aead::decrypt_chunked(key, &header.nonce_prefix, &full_header, &raw_payload)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?
            } else {
                raw_payload
            };
            if crc32c(&plaintext) != header.payload_crc32c {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "PMKV payload CRC32C mismatch",
                ));
            }
            Ok((plaintext, meta, header))
        })();

        let (plaintext, meta, _header) = match load_res {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(
                    target: "pmetal_cache::prefix_disk",
                    path = %path.display(),
                    error = %e,
                    "evicting tampered or corrupted PMKV shard on hit"
                );
                drop(file);
                self.remove_entry(id);
                return None;
            }
        };
        drop(file);

        let tensors = match decode_raw_tensors(&meta.tensor_entries, &plaintext) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!(
                    target: "pmetal_cache::prefix_disk",
                    path = %path.display(),
                    error = %e,
                    "evicting PMKV shard with invalid tensor bounds"
                );
                self.remove_entry(id);
                return None;
            }
        };
        let cache = match KVCache::import_tensors(
            kv_config.clone(),
            meta.total_tokens,
            meta.token_count_layer,
            &meta.layer_metas,
            &tensors,
        ) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(
                    target: "pmetal_cache::prefix_disk",
                    path = %path.display(),
                    error = %e,
                    "evicting corrupt KV prefix shard on import validation error"
                );
                self.remove_entry(id);
                return None;
            }
        };
        let mut marks = Vec::with_capacity(meta.mark_positions.len());
        for (idx, &pos) in meta.mark_positions.iter().enumerate() {
            let expected_slots = meta.mark_slots.get(idx).map(Vec::as_slice);
            match MambaCache::import_tensors_checked(
                meta.mamba_num_layers,
                &format!("m{pos}"),
                expected_slots,
                &tensors,
            ) {
                Ok(mc) => marks.push((pos, mc)),
                Err(e) => {
                    tracing::warn!(
                        target: "pmetal_cache::prefix_disk",
                        path = %path.display(),
                        error = %e,
                        "evicting corrupt Mamba prefix shard on import validation error"
                    );
                    self.remove_entry(id);
                    return None;
                }
            }
        }
        self.touch(id);
        Some(LoadedDiskEntry {
            tokens: meta.tokens,
            cache,
            recurrent_marks: marks,
            usable_len,
        })
    }
}

fn read_and_validate_pmkv_header(
    file: &mut File,
    file_meta: &fs::Metadata,
    expected_digest: &str,
) -> io::Result<(FixedHeader, PmkvMeta, usize)> {
    let mut fixed_buf = [0u8; FIXED_HEADER_LEN];
    file.read_exact(&mut fixed_buf)?;
    let header = FixedHeader::decode(&fixed_buf)?;
    let expected_file_len = header
        .header_len
        .checked_add(header.payload_len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "PMKV length overflow"))?;
    if file_meta.len() != expected_file_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "PMKV file length does not match header_len + payload_len",
        ));
    }
    let var_len = (header.header_len as usize) - FIXED_HEADER_LEN;
    let mut var_buf = vec![0u8; var_len];
    file.read_exact(&mut var_buf)?;
    let meta = decode_var_header(&var_buf, header.var_crc32c)?;

    if meta.tokens.is_empty()
        || meta.tokens.len() as u64 != header.n_tokens
        || meta.digest != expected_digest
        || meta.tensor_entries.len() != header.n_bufs as usize
        || meta.mamba_num_layers != header.mamba_num_layers as usize
        || header.is_turboquant()
            != matches!(meta.kv_config.mode, ModeFingerprint::TurboQuant { .. })
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "PMKV header/metadata mismatch",
        ));
    }
    let recomputed_digest = PrefixDiskTier::entry_digest(&meta.tokens, &meta.kv_config)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    if recomputed_digest != expected_digest {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "PMKV entry digest mismatch",
        ));
    }
    let fp_sha = meta
        .kv_config
        .sha256()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    if fp_sha != header.fingerprint {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "PMKV fingerprint hash mismatch",
        ));
    }
    let plain_len = expected_plaintext_len(&meta.tensor_entries)?;
    validate_tensor_entries(&meta.tensor_entries, plain_len)?;
    let expected_payload_len = if header.is_encrypted() {
        pmkv_aead::encrypted_len(plain_len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "encrypted len overflow"))?
    } else {
        plain_len
    };
    if header.payload_len != expected_payload_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "PMKV payload length disagrees with tensor descriptors",
        ));
    }
    Ok((header, meta, expected_file_len as usize))
}

pub(crate) fn is_prefix_eligible(tokens: &[u32], mark_positions: &[usize]) -> bool {
    mark_positions.is_empty()
        || mark_positions.len() > 1
        || mark_positions
            .first()
            .is_some_and(|&pos| pos < tokens.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_cache(seq_len: usize, fill: f32) -> (KVCacheConfig, KVCache) {
        let cfg = KVCacheConfig::new(1, 64, 2, 4);
        let mut cache = KVCache::new(cfg.clone());
        let k = Array::from_f32_slice(&vec![fill; 2 * seq_len * 4], &[1, 2, seq_len as i32, 4]);
        let v = Array::from_f32_slice(
            &vec![fill * 2.0; 2 * seq_len * 4],
            &[1, 2, seq_len as i32, 4],
        );
        cache.update_and_fetch(0, &k, &v).unwrap();
        (cfg, cache)
    }

    fn find_pmkv_file(dir: &Path) -> PathBuf {
        fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("pmkv"))
            .expect("pmkv file")
    }

    #[test]
    fn entry_digest_is_length_prefixed_and_deterministic() {
        let cfg_a = KVCacheConfig::new(2, 128, 2, 16);
        let cfg_same_ctx_diff = KVCacheConfig::new(2, 4096, 2, 16);
        let cfg_b = KVCacheConfig::new(2, 128, 4, 16);
        let fp_a = KvConfigFingerprint::from_config_with(&cfg_a, "model-a", None);
        let fp_ctx = KvConfigFingerprint::from_config_with(&cfg_same_ctx_diff, "model-a", None);
        let fp_b = KvConfigFingerprint::from_config_with(&cfg_b, "model-a", None);

        // Changing `max_seq_len` must not invalidate persisted SSD caches.
        assert_eq!(fp_a, fp_ctx);

        let d1 = PrefixDiskTier::entry_digest(&[1, 2, 3], &fp_a).unwrap();
        let d2 = PrefixDiskTier::entry_digest(&[1, 2, 3], &fp_ctx).unwrap();
        let d_tok = PrefixDiskTier::entry_digest(&[1, 2, 3, 4], &fp_a).unwrap();
        let d_fp = PrefixDiskTier::entry_digest(&[1, 2, 3], &fp_b).unwrap();

        assert_eq!(d1.len(), 64);
        assert_eq!(d1, d2);
        assert_ne!(d1, d_tok);
        assert_ne!(d1, d_fp);
    }

    #[test]
    fn header_only_boot_scan_and_lazy_payload_crc32c_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, cache) = make_test_cache(8, 3.25);
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8];
        {
            let mut tier = PrefixDiskTier::open(dir.path().to_path_buf(), 0).unwrap();
            tier.store(&tokens, &cache, &[], "ns");
            assert_eq!(tier.len(), 1);
            // Zero sidecar `.json` or `.safetensors` files written.
            for item in fs::read_dir(dir.path()).unwrap().flatten() {
                assert_eq!(
                    item.path().extension().and_then(|s| s.to_str()),
                    Some("pmkv")
                );
            }
        }

        // Flip a byte inside the payload (header & var CRCs remain valid!).
        let pmkv = find_pmkv_file(dir.path());
        let mut bytes = fs::read(&pmkv).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        fs::write(&pmkv, &bytes).unwrap();

        // Boot scan reads header only: entry stays indexed and file is NOT yet unlinked!
        let mut reopened = PrefixDiskTier::open(dir.path().to_path_buf(), 0).unwrap();
        assert_eq!(reopened.len(), 1);
        assert!(pmkv.exists());

        // Lazy payload CRC32C check catches tampering on hit, returns None, and unlinks!
        let cands = reopened.find_candidates(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &cfg, "ns", None);
        assert_eq!(cands.len(), 1);
        let (usable, id) = cands[0];
        assert!(
            reopened
                .load_candidate(id, usable, &cfg, "ns", None)
                .is_none()
        );
        assert_eq!(reopened.len(), 0);
        assert!(!pmkv.exists());
    }

    #[test]
    fn content_fingerprint_invalidates_on_revision_version_sample_and_flags() {
        let model_dir = tempfile::tempdir().unwrap();
        fs::write(
            model_dir.path().join("config.json"),
            br#"{"hidden_size": 64, "num_layers": 2}"#,
        )
        .unwrap();
        let shard_path = model_dir.path().join("model-00001-of-00001.safetensors");
        let mut shard_data = vec![0x11u8; 64 * 1024];
        shard_data[32 * 1024] = 0x22;
        fs::write(&shard_path, &shard_data).unwrap();

        let base_flags = RuntimeFingerprintFlags {
            quant_mode: "bf16".to_owned(),
            mtp_enabled: false,
            spec_mode: String::new(),
            hadamard_enabled: false,
        };
        let fp_content_1 =
            compute_model_content_fingerprint(model_dir.path(), base_flags.clone()).unwrap();

        // Reformatting config.json with identical keys/values yields identical canonical hash.
        fs::write(
            model_dir.path().join("config.json"),
            br#"{ "num_layers": 2, "hidden_size": 64 }"#,
        )
        .unwrap();
        let fp_reformatted =
            compute_model_content_fingerprint(model_dir.path(), base_flags.clone()).unwrap();
        assert_eq!(fp_content_1, fp_reformatted);

        // Changing a single byte inside a sampled middle window invalidates the fingerprint.
        shard_data[32 * 1024] = 0x99;
        fs::write(&shard_path, &shard_data).unwrap();
        let fp_sample_changed =
            compute_model_content_fingerprint(model_dir.path(), base_flags.clone()).unwrap();
        assert_ne!(
            fp_content_1.shard_samples_sha256,
            fp_sample_changed.shard_samples_sha256
        );

        let cfg = KVCacheConfig::new(1, 64, 2, 4);
        let tokens = [1u32, 2, 3, 4];
        let base_fp =
            KvConfigFingerprint::from_config_detailed(&cfg, "ns", None, Some(fp_content_1.clone()));
        let base_digest = PrefixDiskTier::entry_digest(&tokens, &base_fp).unwrap();

        let mut rev_fp = base_fp.clone();
        rev_fp.state_revision += 1;
        assert_ne!(
            PrefixDiskTier::entry_digest(&tokens, &rev_fp).unwrap(),
            base_digest
        );

        let mut ver_fp = base_fp.clone();
        ver_fp.crate_version.push_str(".99");
        assert_ne!(
            PrefixDiskTier::entry_digest(&tokens, &ver_fp).unwrap(),
            base_digest
        );

        let sample_fp =
            KvConfigFingerprint::from_config_detailed(&cfg, "ns", None, Some(fp_sample_changed));
        assert_ne!(
            PrefixDiskTier::entry_digest(&tokens, &sample_fp).unwrap(),
            base_digest
        );

        let mut flags_changed = base_flags;
        flags_changed.hadamard_enabled = true;
        let fp_flags = compute_model_content_fingerprint(model_dir.path(), flags_changed).unwrap();
        let flag_kv_fp =
            KvConfigFingerprint::from_config_detailed(&cfg, "ns", None, Some(fp_flags));
        assert_ne!(
            PrefixDiskTier::entry_digest(&tokens, &flag_kv_fp).unwrap(),
            base_digest
        );

        // Disk tier rejects lookup when content fingerprint changes.
        let cache_dir = tempfile::tempdir().unwrap();
        let (_, cache) = make_test_cache(4, 1.0);
        let mut tier = PrefixDiskTier::open(cache_dir.path().to_path_buf(), 0).unwrap();
        tier.set_content_fingerprint(Some(fp_content_1));
        tier.store(&tokens, &cache, &[], "ns");
        assert_eq!(
            tier.find_candidates(&[1, 2, 3, 4, 5], &cfg, "ns", None)
                .len(),
            1
        );
        tier.set_content_fingerprint(Some(
            compute_model_content_fingerprint(model_dir.path(), RuntimeFingerprintFlags::default())
                .unwrap(),
        ));
        assert!(
            tier.find_candidates(&[1, 2, 3, 4, 5], &cfg, "ns", None)
                .is_empty()
        );
    }

    #[cfg(unix)]
    #[test]
    fn enforces_permissions_and_rejects_symlinks_and_hardlinks() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("pmkv_cache");
        let (_, cache) = make_test_cache(4, 2.0);
        let tokens = [1u32, 2, 3, 4];

        {
            let mut tier = PrefixDiskTier::open(cache_dir.clone(), 0).unwrap();
            let dir_mode = fs::metadata(&cache_dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            tier.store(&tokens, &cache, &[], "ns");
            let pmkv = find_pmkv_file(&cache_dir);
            let file_mode = fs::metadata(&pmkv).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600);
        }

        // Hardlink (nlink == 2) must be rejected on boot scan without deleting target.
        let pmkv = find_pmkv_file(&cache_dir);
        let hardlink = dir.path().join("external_link.pmkv");
        fs::hard_link(&pmkv, &hardlink).unwrap();
        let tier_hl = PrefixDiskTier::open(cache_dir.clone(), 0).unwrap();
        assert_eq!(tier_hl.len(), 0);
        assert!(hardlink.exists());
        fs::remove_file(&hardlink).unwrap();

        // Symlink must be rejected on boot scan without deleting target.
        let real_copy = dir.path().join("real.pmkv");
        fs::rename(&pmkv, &real_copy).unwrap();
        std::os::unix::fs::symlink(&real_copy, &pmkv).unwrap();
        let tier_sym = PrefixDiskTier::open(cache_dir.clone(), 0).unwrap();
        assert_eq!(tier_sym.len(), 0);
        assert!(real_copy.exists());
    }

    #[test]
    fn global_disk_cap_evicts_oldest_across_models() {
        let dir = tempfile::tempdir().unwrap();
        let (_, cache) = make_test_cache(8, 1.5);

        let mut tier_a = PrefixDiskTier::open(dir.path().to_path_buf(), 0).unwrap();
        tier_a.store(&[1, 2, 3, 4, 5, 6, 7, 8], &cache, &[], "model-a");
        let one_file_bytes = tier_a.bytes() as u64;
        assert!(one_file_bytes > 0);
        drop(tier_a);

        // Model B stores a newer entry; setting global cap to 1 file evicts model A's older file.
        let mut tier_b = PrefixDiskTier::open(dir.path().to_path_buf(), 0).unwrap();
        tier_b.store(&[10, 20, 30, 40, 50, 60, 70, 80], &cache, &[], "model-b");
        let pmkv_count_before = fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("pmkv"))
            .count();
        assert_eq!(pmkv_count_before, 2);

        tier_b.set_global_disk_cap(one_file_bytes);
        let remaining: Vec<PathBuf> = fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("pmkv"))
            .collect();
        assert_eq!(remaining.len(), 1);
        assert_eq!(tier_b.len(), 1);
        assert!(remaining[0].metadata().unwrap().len() <= one_file_bytes);
    }

    #[test]
    fn encrypted_pmkv_roundtrip_and_tamper_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let key = [0x42u8; 32];
        let (cfg, cache) = make_test_cache(8, 5.5);
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8];

        {
            let mut tier =
                PrefixDiskTier::open_encrypted(dir.path().to_path_buf(), 0, key).unwrap();
            tier.store(&tokens, &cache, &[], "enc");
            assert_eq!(tier.len(), 1);
        }

        // Opening without key leaves the encrypted file untouched and unindexed.
        let pmkv = find_pmkv_file(dir.path());
        {
            let tier_no_key = PrefixDiskTier::open(dir.path().to_path_buf(), 0).unwrap();
            assert_eq!(tier_no_key.len(), 0);
            assert!(pmkv.exists());
        }

        // Reopening with the right key decrypts and restores exact tensor values.
        {
            let mut tier = PrefixDiskTier::open(dir.path().to_path_buf(), 0)
                .unwrap()
                .with_encryption_key(key);
            assert_eq!(tier.len(), 1);
            let cands = tier.find_candidates(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &cfg, "enc", None);
            assert_eq!(cands.len(), 1);
            let loaded = tier
                .load_candidate(cands[0].1, cands[0].0, &cfg, "enc", None)
                .expect("decrypted load");
            let (k0, v0) = loaded.cache.get(0).unwrap();
            assert_eq!(crate::test_utils::to_f32_vec_eval(&k0)[0], 5.5);
            assert_eq!(crate::test_utils::to_f32_vec_eval(&v0)[0], 11.0);
        }

        // Wrong key fails AEAD authentication on hit and rejects the entry.
        let wrong_key = [0x99u8; 32];
        let mut tier_wrong =
            PrefixDiskTier::open_encrypted(dir.path().to_path_buf(), 0, wrong_key).unwrap();
        let cands = tier_wrong.find_candidates(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &cfg, "enc", None);
        assert_eq!(cands.len(), 1);
        assert!(
            tier_wrong
                .load_candidate(cands[0].1, cands[0].0, &cfg, "enc", None)
                .is_none()
        );
        assert!(!pmkv.exists());
    }

    #[test]
    fn canonical_kv_fingerprint_ignores_config_key_order() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        fs::write(
            dir_a.path().join("config.json"),
            r#"{"z_field":1,"nested":{"b":2,"a":3},"a_field":"x"}"#,
        )
        .unwrap();
        fs::write(
            dir_b.path().join("config.json"),
            r#"{"a_field":"x","nested":{"a":3,"b":2},"z_field":1}"#,
        )
        .unwrap();
        let flags = RuntimeFingerprintFlags::default();
        let content_a = compute_model_content_fingerprint(dir_a.path(), flags.clone()).unwrap();
        let content_b = compute_model_content_fingerprint(dir_b.path(), flags).unwrap();
        assert_eq!(content_a.config_json_sha256, content_b.config_json_sha256);

        let cfg = KVCacheConfig::new(2, 128, 4, 64);
        let fp_a = KvConfigFingerprint::from_config_detailed(&cfg, "ns", None, Some(content_a));
        let fp_b = KvConfigFingerprint::from_config_detailed(&cfg, "ns", None, Some(content_b));
        assert_eq!(
            fp_a.canonical_bytes().unwrap(),
            fp_b.canonical_bytes().unwrap()
        );
        assert_eq!(fp_a.sha256().unwrap(), fp_b.sha256().unwrap());
        assert_eq!(
            PrefixDiskTier::entry_digest(&[1, 2, 3], &fp_a).unwrap(),
            PrefixDiskTier::entry_digest(&[1, 2, 3], &fp_b).unwrap()
        );
    }

    fn make_synthetic_kv(
        num_heads: usize,
        seq_len: usize,
        head_dim: usize,
        dtype: Dtype,
        seed_offset: f32,
    ) -> (Array, Array) {
        let total = num_heads * seq_len * head_dim;
        let mut k_vals = Vec::with_capacity(total);
        let mut v_vals = Vec::with_capacity(total);
        for i in 0..total {
            let x = i as f32 * 0.017 + seed_offset;
            // Deliberately add channel-dependent mean/spread so key-frame
            // centering and scaling (and mixed outlier channels) are exercised.
            let ch = i % head_dim;
            let amp = if ch < 4 { 3.5 } else { 0.45 };
            let bias = if ch % 3 == 0 { 1.25 } else { -0.4 };
            k_vals.push(bias + amp * x.sin());
            v_vals.push(0.5 * amp * (x * 1.31).cos());
        }
        let shape = [1, num_heads as i32, seq_len as i32, head_dim as i32];
        let k = Array::from_f32_slice(&k_vals, &shape).as_dtype(dtype.as_i32());
        let v = Array::from_f32_slice(&v_vals, &shape).as_dtype(dtype.as_i32());
        k.eval();
        v.eval();
        (k, v)
    }

    #[test]
    fn turboquant_2_3_4_bit_and_mixed_pmkv_roundtrip_fidelity_aead_and_compression() {
        use crate::kv_cache::TurboQuantConfig;
        use pmetal_runtime::nn::{AttentionMaskType, FusedAttentionConfig};

        let num_layers = 2usize;
        let num_heads = 4usize;
        let head_dim = 64usize;
        let seq_len = 512usize;
        let tokens: Vec<u32> = (1..=seq_len as u32).collect();
        let mut query_tokens = tokens.clone();
        query_tokens.push(9999);

        // Baseline FP16 PMKV0001 on-disk snapshot size.
        let fp16_dir = tempfile::tempdir().unwrap();
        let fp16_cfg =
            KVCacheConfig::new(num_layers, 1024, num_heads, head_dim).with_dtype(Dtype::Float16);
        let mut fp16_cache = KVCache::new(fp16_cfg);
        let layer_inputs: Vec<(Array, Array)> = (0..num_layers)
            .map(|l| {
                make_synthetic_kv(num_heads, seq_len, head_dim, Dtype::Float16, l as f32 + 1.0)
            })
            .collect();
        for (l, (k, v)) in layer_inputs.iter().enumerate() {
            fp16_cache.update_and_fetch(l, k, v).unwrap();
        }
        let fp16_disk_bytes = {
            let mut tier = PrefixDiskTier::open(fp16_dir.path().to_path_buf(), 0).unwrap();
            tier.store(&tokens, &fp16_cache, &[], "bench-model");
            assert_eq!(tier.len(), 1);
            tier.bytes()
        };

        // Test TurboQuant 4-bit, 3-bit, 2-bit uniform AND 2.5-bit mixed (with outlier indices).
        let cases: &[(&str, TurboQuantConfig, f64)] = &[
            (
                "tq4",
                TurboQuantConfig::uniform(4, 4)
                    .with_sink_tokens(4)
                    .with_recent_window(Some(32)),
                2.6,
            ),
            (
                "tq3",
                TurboQuantConfig::uniform(3, 3)
                    .with_sink_tokens(4)
                    .with_recent_window(Some(32)),
                3.2,
            ),
            (
                "tq2",
                TurboQuantConfig::uniform(2, 2)
                    .with_sink_tokens(4)
                    .with_recent_window(Some(32)),
                4.0,
            ),
            (
                "tq2_5_mixed",
                TurboQuantConfig::preset_q2_5(head_dim)
                    .with_sink_tokens(4)
                    .with_recent_window(Some(32)),
                3.2,
            ),
        ];

        let q_probe = Array::from_f32_slice(
            &vec![0.125f32; num_heads * head_dim],
            &[1, num_heads as i32, 1, head_dim as i32],
        )
        .as_dtype(Dtype::Float16.as_i32());
        let (next_k, next_v) = make_synthetic_kv(num_heads, 1, head_dim, Dtype::Float16, 42.0);
        let attn_cfg = FusedAttentionConfig {
            num_heads: num_heads as i32,
            num_kv_heads: num_heads as i32,
            head_dim: head_dim as i32,
            scale: 1.0 / (head_dim as f32).sqrt(),
            mask_type: AttentionMaskType::Causal,
            logit_softcapping: None,
        };

        for &(label, tq_cfg, min_ratio) in cases {
            let dir = tempfile::tempdir().unwrap();
            let key = [0xABu8; 32];
            let cfg = KVCacheConfig::new(num_layers, 1024, num_heads, head_dim)
                .with_dtype(Dtype::Float16)
                .with_turboquant_config(tq_cfg);
            let mut live = KVCache::new(cfg.clone());
            for (l, (k, v)) in layer_inputs.iter().enumerate() {
                live.update_and_fetch(l, k, v).unwrap();
            }
            assert!(
                live.turboquant_compression_active(),
                "{label}: cold compression must be active"
            );

            // Capture reference dequantized K/V and reference packed attention output
            // on a cloned live cache before persisting.
            let mut live_for_attn = live.fork();
            let ref_attn = live_for_attn
                .try_compressed_attention(0, &q_probe, &next_k, &next_v, &attn_cfg)
                .unwrap()
                .expect("live packed attention");
            let ref_attn_vec = crate::test_utils::to_f32_vec_eval(&ref_attn);
            let (ref_k0, ref_v0) = live.get(0).unwrap();
            let ref_k0_vec = crate::test_utils::to_f32_vec_eval(&ref_k0);
            let ref_v0_vec = crate::test_utils::to_f32_vec_eval(&ref_v0);

            // Persist plain PMKV0001 and verify size ratio + FLAG_TURBOQUANT.
            let tq_disk_bytes = {
                let mut tier = PrefixDiskTier::open(dir.path().to_path_buf(), 0).unwrap();
                tier.store(&tokens, &live, &[], "bench-model");
                assert_eq!(tier.len(), 1);
                tier.bytes()
            };
            let ratio = fp16_disk_bytes as f64 / tq_disk_bytes as f64;
            println!(
                "PMKV0001 TurboQuant {label}: fp16={fp16_disk_bytes}B, tq={tq_disk_bytes}B, compression={ratio:.2}x"
            );
            assert!(
                ratio >= min_ratio,
                "{label}: expected >= {min_ratio:.2}x smaller on-disk PMKV0001 vs FP16, got {ratio:.2}x (fp16={fp16_disk_bytes}B, tq={tq_disk_bytes}B)"
            );

            // Reopen fresh tier (simulated cold restart) and verify header flag + exact fidelity.
            let pmkv = find_pmkv_file(dir.path());
            let mut fixed = [0u8; FIXED_HEADER_LEN];
            File::open(&pmkv).unwrap().read_exact(&mut fixed).unwrap();
            let decoded_hdr = FixedHeader::decode(&fixed).unwrap();
            assert!(
                decoded_hdr.is_turboquant(),
                "{label}: FLAG_TURBOQUANT must be set in FixedHeader"
            );

            let mut reopened = PrefixDiskTier::open(dir.path().to_path_buf(), 0).unwrap();
            let cands = reopened.find_candidates(&query_tokens, &cfg, "bench-model", None);
            assert_eq!(cands.len(), 1, "{label}: should match on cold restart");
            let mut loaded = reopened
                .load_candidate(cands[0].1, cands[0].0, &cfg, "bench-model", None)
                .expect("TurboQuant PMKV0001 restore");
            assert!(loaded.cache.turboquant_compression_active());
            assert_eq!(loaded.cache.seq_len(), seq_len);

            let (got_k0, got_v0) = loaded.cache.get(0).unwrap();
            let got_k0_vec = crate::test_utils::to_f32_vec_eval(&got_k0);
            let got_v0_vec = crate::test_utils::to_f32_vec_eval(&got_v0);
            assert_eq!(
                got_k0_vec, ref_k0_vec,
                "{label}: restored dequantized keys must be bit-identical"
            );
            assert_eq!(
                got_v0_vec, ref_v0_vec,
                "{label}: restored dequantized values must be bit-identical"
            );

            // Packed Metal decode attention directly on the restored TurboQuant cache
            // must match the live cache (exact parity, zero re-quantization!).
            let got_attn = loaded
                .cache
                .try_compressed_attention(0, &q_probe, &next_k, &next_v, &attn_cfg)
                .unwrap()
                .expect("restored packed attention");
            let got_attn_vec = crate::test_utils::to_f32_vec_eval(&got_attn);
            assert_eq!(got_attn_vec.len(), ref_attn_vec.len());
            for (i, (a, b)) in got_attn_vec.iter().zip(ref_attn_vec.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "{label}: restored packed attention mismatch at {i}: got={a}, ref={b}"
                );
            }
            // Rollback on restored cache must cleanly drop appended token.
            assert_eq!(loaded.cache.rollback(1), 1);
            assert_eq!(loaded.cache.seq_len(), seq_len);

            // Also verify encrypted AEAD + 3-way CRC32C round-trip on TurboQuant!
            let enc_dir = tempfile::tempdir().unwrap();
            {
                let mut tier =
                    PrefixDiskTier::open_encrypted(enc_dir.path().to_path_buf(), 0, key).unwrap();
                tier.store(&tokens, &live, &[], "bench-model-enc");
                assert_eq!(tier.len(), 1);
            }
            let mut enc_reopened =
                PrefixDiskTier::open_encrypted(enc_dir.path().to_path_buf(), 0, key).unwrap();
            let enc_cands =
                enc_reopened.find_candidates(&query_tokens, &cfg, "bench-model-enc", None);
            assert_eq!(enc_cands.len(), 1);
            let enc_loaded = enc_reopened
                .load_candidate(
                    enc_cands[0].1,
                    enc_cands[0].0,
                    &cfg,
                    "bench-model-enc",
                    None,
                )
                .expect("encrypted TurboQuant PMKV restore");
            let (ek0, _) = enc_loaded.cache.get(0).unwrap();
            assert_eq!(
                crate::test_utils::to_f32_vec_eval(&ek0),
                ref_k0_vec,
                "{label}: encrypted TurboQuant restore mismatch"
            );
        }
    }

    #[test]
    fn hybrid_gdn_mamba_plus_turboquant_pmkv_roundtrip_parity() {
        use crate::kv_cache::TurboQuantConfig;

        let dir = tempfile::tempdir().unwrap();
        // Hybrid 4-layer model: layers 0, 2 are GDN/SSM (empty in KV); layers 1, 3 use TurboQuant 3-bit KV.
        let cfg = KVCacheConfig::new(4, 512, 2, 32)
            .with_dtype(Dtype::Float16)
            .with_turboquant_config(
                TurboQuantConfig::uniform(3, 3)
                    .with_sink_tokens(4)
                    .with_recent_window(Some(16)),
            );
        let seq_len = 64usize;
        let tokens: Vec<u32> = (100..100 + seq_len as u32).collect();
        let mut cache = KVCache::new(cfg.clone());
        let (k1, v1) = make_synthetic_kv(2, seq_len, 32, Dtype::Float16, 1.0);
        let (k3, v3) = make_synthetic_kv(2, seq_len, 32, Dtype::Float16, 3.0);
        cache.update_and_fetch(1, &k1, &v1).unwrap();
        cache.update_and_fetch(3, &k3, &v3).unwrap();

        // Populate recurrent GDN/SSM conv + state tensors at mark position 64.
        let mut mamba = MambaCache::new(4);
        let conv0 = Array::from_f32_slice(&[1.5f32; 3 * 16], &[1, 3, 16]);
        let ssm0 = Array::from_f32_slice(&[0.25f32; 2 * 8 * 8], &[1, 2, 8, 8]);
        let conv2 = Array::from_f32_slice(&[-2.25f32; 3 * 16], &[1, 3, 16]);
        let ssm2 = Array::from_f32_slice(&[0.75f32; 2 * 8 * 8], &[1, 2, 8, 8]);
        if let Some(e) = mamba.get_mut(0) {
            e.conv_state = Some(conv0.clone());
            e.ssm_state = Some(ssm0.clone());
        }
        if let Some(e) = mamba.get_mut(2) {
            e.conv_state = Some(conv2.clone());
            e.ssm_state = Some(ssm2.clone());
        }

        let (ref_k1, ref_v1) = cache.get(1).unwrap();
        let ref_k1_vec = crate::test_utils::to_f32_vec_eval(&ref_k1);
        let ref_v1_vec = crate::test_utils::to_f32_vec_eval(&ref_v1);
        let (ref_k3, _) = cache.get(3).unwrap();
        let ref_k3_vec = crate::test_utils::to_f32_vec_eval(&ref_k3);

        {
            let mut tier = PrefixDiskTier::open(dir.path().to_path_buf(), 0).unwrap();
            tier.store(&tokens, &cache, &[(seq_len, mamba)], "hybrid-qwen35");
            assert_eq!(tier.len(), 1);
        }

        let mut reopened = PrefixDiskTier::open(dir.path().to_path_buf(), 0).unwrap();
        let mut query = tokens.clone();
        query.push(999);
        let cands = reopened.find_candidates(&query, &cfg, "hybrid-qwen35", Some(Some(4)));
        assert_eq!(cands.len(), 1);
        let loaded = reopened
            .load_candidate(cands[0].1, cands[0].0, &cfg, "hybrid-qwen35", Some(Some(4)))
            .expect("hybrid TurboQuant + Mamba restore");

        assert!(loaded.cache.get(0).is_none());
        assert!(loaded.cache.get(2).is_none());
        let (got_k1, got_v1) = loaded.cache.get(1).unwrap();
        let (got_k3, _) = loaded.cache.get(3).unwrap();
        assert_eq!(crate::test_utils::to_f32_vec_eval(&got_k1), ref_k1_vec);
        assert_eq!(crate::test_utils::to_f32_vec_eval(&got_v1), ref_v1_vec);
        assert_eq!(crate::test_utils::to_f32_vec_eval(&got_k3), ref_k3_vec);

        assert_eq!(loaded.recurrent_marks.len(), 1);
        assert_eq!(loaded.recurrent_marks[0].0, seq_len);
        let restored_mamba = &loaded.recurrent_marks[0].1;
        assert_eq!(
            crate::test_utils::to_f32_vec_eval(
                restored_mamba.get(0).unwrap().conv_state.as_ref().unwrap()
            ),
            vec![1.5f32; 3 * 16]
        );
        assert_eq!(
            crate::test_utils::to_f32_vec_eval(
                restored_mamba.get(2).unwrap().ssm_state.as_ref().unwrap()
            ),
            vec![0.75f32; 2 * 8 * 8]
        );
    }
}
