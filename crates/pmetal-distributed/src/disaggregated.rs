//! Disaggregated Prefill / Decode KV-cache & hybrid recurrent-state streaming.
//!
//! Separating prefill (compute-bound, high-TFLOPS) from decode (memory-bandwidth
//! bound) eliminates prefill-induced inter-token latency spikes on multi-Mac
//! clusters.
//!
//! # Transport Security & Wire Framing
//!
//! 1. **Authenticated, encrypted Noise transport (`NNpsk0_25519_AESGCM_SHA256`)**
//!    matching [`crate::transport`]: whenever a cluster secret is configured
//!    (`PMETAL_CLUSTER_SECRET`, `~/.pmetal/cluster_secret`, or explicit
//!    `bind_with_auth`), both sides execute a Noise `NNpsk0` handshake keyed by
//!    a domain-separated PSK and encrypt every frame under AES-256-GCM with
//!    monotonic nonces. Credentials never cross the wire in plaintext. Non-loopback
//!    binds/connects without a secret are refused by default unless explicitly
//!    opted in via `PMETAL_ALLOW_INSECURE_DISAGG=1`.
//! 2. **Zero-copy length-prefixed vectored binary framing** over native async
//!    Tokio TCP (`TCP_NODELAY`, 4 MiB socket buffers, protocol magic
//!    [`DISAGG_WIRE_MAGIC`], [`WireCompatibilityTag`] handshake verification,
//!    per-message byte/token ceilings, and idle read/write timeouts). KV tensor
//!    slices (`keys`, `values`, `k_scales`, `v_scales`, recurrent blobs) are
//!    transmitted directly via length-prefixed vectored `write_vectored`
//!    (`IoSlice`) batches without flattening them through `bitcode` `Vec` copies,
//!    and streamed incrementally through bounded 64 KiB Noise AEAD frames when
//!    encrypted.
//! 3. **Optional NEON/batch-accelerated symmetric per-group INT8 wire compression**
//!    ([`KvWireCodec::SymmetricInt8`], [`quantize_symmetric_i8_into`],
//!    [`dequantize_symmetric_i8_into`]) cutting KV transfer traffic in half across
//!    Ethernet/Thunderbolt links with sub-0.5% relative error.
//! 4. **First-class MLA Latent & Hybrid Recurrent State transfer**:
//!    - [`KvLayout::MlaLatent`] streams compressed `c_KV` latents (DeepSeek V3 /
//!      Kimi K2) instead of expanded K/V heads — **8–16× less wire traffic**.
//!    - [`RecurrentStateChunk`] streams arbitrary layer state blobs (Qwen3.5 GDN
//!      linear-attention states, Mamba2 conv/SSM caches) in the same pipelined
//!      stream as attention KV chunks.

use crate::error::{DistributedError, DistributedResult};
use crate::namespace::{CURRENT_WIRE_VERSION, PeerCompatibility, WireCompatibilityTag};
use crate::secret::{ClusterSecret, ENV_VAR as CLUSTER_SECRET_ENV};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha3::{Digest, Sha3_256};
use snow::{Builder, StatelessTransportState};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::io::IoSlice;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use zerocopy::IntoBytes;

#[cfg(not(target_endian = "little"))]
compile_error!("disaggregated KV vectored framing assumes a little-endian host");

/// Hard ceiling on a single disaggregated wire frame (256 MiB) to guard
/// against malformed length prefixes exhausting host memory.
pub const MAX_KV_FRAME_BYTES: usize = 256 * 1024 * 1024;

/// Maximum serialized size of a [`PrefillJobRequest`] frame (8 MiB).
pub const MAX_PREFILL_REQUEST_BYTES: usize = 8 * 1024 * 1024;

/// Maximum serialized size of a [`KvStreamHeader`] frame (64 KiB).
pub const MAX_KV_HEADER_BYTES: usize = 64 * 1024;

/// Maximum prompt token IDs accepted in a single [`PrefillJobRequest`].
pub const MAX_PREFILL_TOKENS: usize = 1_048_576;

/// Maximum UTF-8 byte length of `request_id` or `model_id` identifiers.
pub const MAX_PREFILL_ID_BYTES: usize = 512;

/// Maximum layer count declared in a [`KvStreamHeader`].
pub const MAX_KV_LAYERS: u32 = 1024;

/// Protocol magic bytes identifying PMetal disaggregated KV frames.
pub const DISAGG_WIRE_MAGIC: [u8; 4] = *b"PMKV";

/// Disaggregated transport wire protocol version.
pub const DISAGG_WIRE_VERSION: u16 = 2;

/// Environment variable that explicitly opts into unauthenticated plaintext
/// disaggregated TCP links on non-loopback addresses. Disabled by default.
pub const ALLOW_INSECURE_DISAGG_ENV: &str = "PMETAL_ALLOW_INSECURE_DISAGG";

const DISAGG_NOISE_PATTERN: &str = "Noise_NNpsk0_25519_AESGCM_SHA256";
const DISAGG_NOISE_PROLOGUE: &[u8] = b"pmetal-distributed/disaggregated/v2";
const DISAGG_PSK_DOMAIN: &[u8] = b"pmetal-distributed/disaggregated-psk/v2";
const DISAGG_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const KV_WRITE_TIMEOUT: Duration = Duration::from_secs(30);
const NOISE_TAG_LEN: usize = 16;
const NOISE_MAX_FRAME_BODY: usize = 65_535;
const NOISE_MAX_CHUNK: usize = NOISE_MAX_FRAME_BODY - NOISE_TAG_LEN;
const HELLO_FLAG_NOISE: u32 = 1 << 0;

/// Default trailing prompt-token window used for sparse KV decode cache warm-up
/// (MFlashKV §6.3: last `min(L_ext, 512)` prompt tokens).
pub const DEFAULT_WARMUP_TAIL_TOKENS: u32 = 512;

/// Element dtype of KV / recurrent state tensors on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(rename_all = "snake_case")]
pub enum KvDtype {
    F16,
    Bf16,
    F32,
}

impl KvDtype {
    /// Bytes per scalar element.
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Wire encoding applied to KV tensors during prefill → decode handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(rename_all = "snake_case")]
pub enum KvWireCodec {
    /// Uncompressed raw element bytes in [`KvDtype`].
    Raw,
    /// Per-group symmetric INT8 quantization (`f32` scale per `group_size`
    /// elements), halving wire volume relative to FP16/BF16.
    SymmetricInt8 {
        /// Number of elements sharing a single `f32` scale factor (typically 64 or 128).
        group_size: u16,
    },
}

/// Structural layout of transferred KV state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(rename_all = "snake_case")]
pub enum KvLayout {
    /// Standard MHA / GQA separated key and value tensors.
    StandardKv,
    /// Multi-Head Latent Attention (DeepSeek V3 / Kimi K2): `keys` carries the
    /// compressed `c_KV` + `k_R` latent and `values` is empty.
    MlaLatent,
    /// Sparse-attention tail warm-up payload carrying only the union of Top-k
    /// blocks selected by the trailing prompt tokens plus optional compressed
    /// index keys (MFlashKV §6.3).
    SparseBlockWarmup {
        /// Tokens per block.
        block_size: u32,
    },
}

/// Configuration for best-effort prefill tail Top-k warm-up on sparse-attention
/// models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, pmetal_core::ConfigBuilder)]
#[non_exhaustive]
pub struct SparseWarmupConfig {
    /// Trailing computed prompt tokens whose selected blocks seed the decode
    /// cache (capped at `min(prompt_len, tail_tokens)`).
    pub tail_tokens: u32,
    /// Maximum number of blocks sent per layer to warm the decode cache.
    pub max_blocks_per_layer: u32,
    /// Number of tokens in each sparse KV block.
    pub block_size: u32,
    /// Whether to attach the layer's compressed indexer keys alongside the
    /// warm-up KV blocks.
    pub include_indexer_keys: bool,
}

impl Default for SparseWarmupConfig {
    fn default() -> Self {
        Self {
            tail_tokens: DEFAULT_WARMUP_TAIL_TOKENS,
            max_blocks_per_layer: 2048,
            block_size: 16,
            include_indexer_keys: true,
        }
    }
}

/// Request sent by a decode worker to a prefill worker to compute and stream
/// the prompt's KV / recurrent state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillJobRequest {
    pub request_id: String,
    pub model_id: String,
    pub token_ids: Vec<u32>,
    pub start_pos: u32,
    pub preferred_codec: KvWireCodec,
    /// When `Some`, requests sparse tail Top-k warm-up instead of streaming
    /// full dense KV history.
    #[serde(default)]
    pub sparse_warmup: Option<SparseWarmupConfig>,
}

/// Stream header sent once by the prefill worker before any layer chunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvStreamHeader {
    pub request_id: String,
    pub model_id: String,
    pub num_layers: u32,
    pub dtype: KvDtype,
    pub codec: KvWireCodec,
    pub layout: KvLayout,
    pub start_pos: u32,
}

/// One layer's KV cache payload (standard K/V or compressed MLA latent).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvLayerChunk {
    pub layer_idx: u32,
    pub num_tokens: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    /// Raw or quantized key bytes (or MLA latent bytes when `layout == MlaLatent`).
    pub keys: Vec<u8>,
    /// Raw or quantized value bytes (empty for `MlaLatent`).
    pub values: Vec<u8>,
    /// Per-group `f32` scales for `keys` when `codec == SymmetricInt8`.
    pub k_scales: Vec<f32>,
    /// Per-group `f32` scales for `values` when `codec == SymmetricInt8`.
    pub v_scales: Vec<f32>,
}

/// Named tensor blob for hybrid non-attention layers (GDN, Mamba2, conv state).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateTensorBlob {
    pub name: String,
    pub dtype: KvDtype,
    pub shape: Vec<u32>,
    pub data: Vec<u8>,
}

/// One layer's recurrent / convolutional state payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecurrentStateChunk {
    pub layer_idx: u32,
    pub tensors: Vec<StateTensorBlob>,
}

/// One layer's sparse-attention tail warm-up payload (`block_ids.len()` blocks
/// of shape `[n_kv_heads, block_size, head_dim]`), optionally accompanied by
/// the layer's compressed indexer keys.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseWarmupChunk {
    pub layer_idx: u32,
    pub block_size: u32,
    pub total_tokens: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub block_ids: Vec<u32>,
    pub keys: Vec<u8>,
    pub values: Vec<u8>,
    pub k_scales: Vec<f32>,
    pub v_scales: Vec<f32>,
    pub compressed_index_keys: Option<StateTensorBlob>,
}

/// Terminal success marker for a disaggregated KV stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvStreamDone {
    pub total_tokens: u32,
    pub prefill_duration_us: u64,
}

/// Terminal error marker for a disaggregated KV stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvStreamError {
    pub code: u16,
    pub message: String,
}

/// Tagged message emitted during a disaggregated KV-cache handoff.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum KvStreamMessage {
    KvLayer(KvLayerChunk),
    RecurrentState(RecurrentStateChunk),
    SparseWarmup(SparseWarmupChunk),
    Done(KvStreamDone),
    Error(KvStreamError),
}

/// Best-effort prefill tail Top-k block tracker (MFlashKV §6.3).
///
/// Tracks, for each `(layer_idx, block_id)`, the highest token position within
/// the trailing `min(prompt_len, tail_tokens)` computed tokens that selected it
/// (`atomicMax` semantics), allowing the prefill worker to warm the decode node's
/// bounded cache with the most recently salient blocks.
#[derive(Debug, Clone)]
pub struct TailWarmupSelector {
    window_start: u32,
    last_selected: HashMap<u32, HashMap<u32, u32>>,
}

impl TailWarmupSelector {
    /// Create a selector covering the trailing `min(prompt_len, tail_tokens)`
    /// tokens of `[prompt_start, prompt_start + prompt_len)`.
    pub fn new(prompt_start: u32, prompt_len: u32, tail_tokens: u32) -> Self {
        let active = prompt_len.min(tail_tokens);
        let window_end = prompt_start.saturating_add(prompt_len);
        let window_start = window_end.saturating_sub(active);
        Self {
            window_start,
            last_selected: HashMap::new(),
        }
    }

    /// Inclusive lower bound of the active tail token window.
    pub fn window_start(&self) -> u32 {
        self.window_start
    }

    /// Record the block IDs selected by token `token_pos` at `layer_idx`.
    /// Selections outside the trailing tail window are ignored.
    pub fn record_selection(&mut self, layer_idx: u32, token_pos: u32, selected_blocks: &[u32]) {
        if token_pos < self.window_start {
            return;
        }
        let layer_map = self.last_selected.entry(layer_idx).or_default();
        for &blk in selected_blocks {
            layer_map
                .entry(blk)
                .and_modify(|prev| *prev = (*prev).max(token_pos))
                .or_insert(token_pos);
        }
    }

    /// Return up to `max_blocks` unique block IDs for `layer_idx`, keeping
    /// `pinned_blocks` first and filling remaining capacity by descending
    /// last-selected token position (tie-broken by descending block ID).
    /// The returned list is sorted ascending by block ID for deterministic packing.
    pub fn select_blocks(
        &self,
        layer_idx: u32,
        max_blocks: usize,
        pinned_blocks: &[u32],
    ) -> Vec<u32> {
        if max_blocks == 0 {
            return Vec::new();
        }
        let mut chosen = Vec::with_capacity(max_blocks);
        let mut seen = HashSet::new();
        for &blk in pinned_blocks {
            if chosen.len() >= max_blocks {
                break;
            }
            if seen.insert(blk) {
                chosen.push(blk);
            }
        }
        if chosen.len() < max_blocks
            && let Some(layer_map) = self.last_selected.get(&layer_idx)
        {
            let mut candidates: Vec<(u32, u32)> = layer_map
                .iter()
                .filter(|(blk, _)| !seen.contains(blk))
                .map(|(&blk, &pos)| (pos, blk))
                .collect();
            candidates.sort_unstable_by(|a, b| b.cmp(a));
            for (_pos, blk) in candidates {
                if chosen.len() >= max_blocks {
                    break;
                }
                if seen.insert(blk) {
                    chosen.push(blk);
                }
            }
        }
        chosen.sort_unstable();
        chosen
    }
}

/// Pack selected sparse KV blocks from `[n_kv_heads, total_tokens, head_dim]`
/// `f32` buffers into a [`SparseWarmupChunk`] using `codec`.
#[allow(clippy::too_many_arguments)]
pub fn pack_sparse_warmup_blocks(
    layer_idx: u32,
    block_size: u32,
    total_tokens: u32,
    n_kv_heads: u32,
    head_dim: u32,
    selected_block_ids: &[u32],
    full_k: &[f32],
    full_v: &[f32],
    codec: KvWireCodec,
    compressed_index_keys: Option<StateTensorBlob>,
) -> DistributedResult<SparseWarmupChunk> {
    if block_size == 0 || n_kv_heads == 0 || head_dim == 0 {
        return Err(DistributedError::Protocol(
            "sparse warmup dimensions must be non-zero".into(),
        ));
    }
    let hkv = n_kv_heads as usize;
    let total = total_tokens as usize;
    let d = head_dim as usize;
    let bs = block_size as usize;
    let expected = hkv
        .checked_mul(total)
        .and_then(|x| x.checked_mul(d))
        .ok_or_else(|| DistributedError::Protocol("sparse warmup tensor size overflow".into()))?;
    if full_k.len() != expected || full_v.len() != expected {
        return Err(DistributedError::Protocol(format!(
            "sparse warmup K/V buffer lengths ({}, {}) do not match {hkv}x{total}x{d} ({expected})",
            full_k.len(),
            full_v.len()
        )));
    }
    let num_blocks = total.div_ceil(bs);
    let block_elems = hkv
        .checked_mul(bs)
        .and_then(|x| x.checked_mul(d))
        .ok_or_else(|| DistributedError::Protocol("sparse warmup block size overflow".into()))?;
    let packed_elems = selected_block_ids
        .len()
        .checked_mul(block_elems)
        .ok_or_else(|| DistributedError::Protocol("sparse warmup packed size overflow".into()))?;
    let mut k_packed = Vec::with_capacity(packed_elems);
    let mut v_packed = Vec::with_capacity(packed_elems);

    for &blk_id in selected_block_ids {
        let b = blk_id as usize;
        if b >= num_blocks {
            return Err(DistributedError::Protocol(format!(
                "sparse warmup block_id {blk_id} out of range for {num_blocks} blocks"
            )));
        }
        let t_start = b * bs;
        let t_end = (t_start + bs).min(total);
        let valid_t = t_end - t_start;
        for h in 0..hkv {
            let head_base = h * total * d;
            let src_start = head_base + t_start * d;
            let src_end = head_base + t_end * d;
            k_packed.extend_from_slice(&full_k[src_start..src_end]);
            v_packed.extend_from_slice(&full_v[src_start..src_end]);
            if valid_t < bs {
                let pad = (bs - valid_t) * d;
                k_packed.resize(k_packed.len() + pad, 0.0);
                v_packed.resize(v_packed.len() + pad, 0.0);
            }
        }
    }

    let (keys, values, k_scales, v_scales) = match codec {
        KvWireCodec::Raw => (
            k_packed.iter().flat_map(|x| x.to_le_bytes()).collect(),
            v_packed.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Vec::new(),
            Vec::new(),
        ),
        KvWireCodec::SymmetricInt8 { group_size } => {
            let gs = (group_size as usize).max(1);
            let (kq, ks) = quantize_symmetric_i8(&k_packed, gs);
            let (vq, vs) = quantize_symmetric_i8(&v_packed, gs);
            (kq, vq, ks, vs)
        }
    };

    Ok(SparseWarmupChunk {
        layer_idx,
        block_size,
        total_tokens,
        n_kv_heads,
        head_dim,
        block_ids: selected_block_ids.to_vec(),
        keys,
        values,
        k_scales,
        v_scales,
        compressed_index_keys,
    })
}

/// Decoded sparse warm-up blocks `(block_id, k_f32, v_f32)` returned by
/// [`unpack_sparse_warmup_blocks`].
pub type UnpackedWarmupBlocks = Vec<(u32, Vec<f32>, Vec<f32>)>;

/// Unpack a [`SparseWarmupChunk`] into per-block `(block_id, k_f32, v_f32)`
/// buffers ready to install into a decode node's paged/SSD KV cache.
pub fn unpack_sparse_warmup_blocks(
    chunk: &SparseWarmupChunk,
    codec: KvWireCodec,
) -> DistributedResult<UnpackedWarmupBlocks> {
    if chunk.block_size == 0 || chunk.n_kv_heads == 0 || chunk.head_dim == 0 {
        return Err(DistributedError::Protocol(
            "sparse warmup dimensions must be non-zero".into(),
        ));
    }
    let block_elems = (chunk.n_kv_heads as usize)
        .checked_mul(chunk.block_size as usize)
        .and_then(|x| x.checked_mul(chunk.head_dim as usize))
        .ok_or_else(|| DistributedError::Protocol("sparse warmup block size overflow".into()))?;
    let total_elems = chunk
        .block_ids
        .len()
        .checked_mul(block_elems)
        .ok_or_else(|| DistributedError::Protocol("sparse warmup total size overflow".into()))?;
    let (k_all, v_all) = match codec {
        KvWireCodec::Raw => {
            let raw_bytes = total_elems.checked_mul(4).ok_or_else(|| {
                DistributedError::Protocol("sparse warmup raw byte size overflow".into())
            })?;
            if chunk.keys.len() != raw_bytes || chunk.values.len() != raw_bytes {
                return Err(DistributedError::Protocol(format!(
                    "sparse warmup raw byte length mismatch: expected {raw_bytes}, got ({}, {})",
                    chunk.keys.len(),
                    chunk.values.len()
                )));
            }
            let k = chunk
                .keys
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect::<Vec<_>>();
            let v = chunk
                .values
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect::<Vec<_>>();
            (k, v)
        }
        KvWireCodec::SymmetricInt8 { group_size } => {
            if chunk.keys.len() != total_elems || chunk.values.len() != total_elems {
                return Err(DistributedError::Protocol(format!(
                    "sparse warmup i8 byte length mismatch: expected {total_elems}, got ({}, {})",
                    chunk.keys.len(),
                    chunk.values.len()
                )));
            }
            let gs = (group_size as usize).max(1);
            let expected_scales = total_elems.div_ceil(gs);
            if chunk.k_scales.len() != expected_scales || chunk.v_scales.len() != expected_scales {
                return Err(DistributedError::Protocol(format!(
                    "sparse warmup i8 scale length mismatch: expected {expected_scales}, got ({}, {})",
                    chunk.k_scales.len(),
                    chunk.v_scales.len()
                )));
            }
            (
                dequantize_symmetric_i8(&chunk.keys, &chunk.k_scales, gs),
                dequantize_symmetric_i8(&chunk.values, &chunk.v_scales, gs),
            )
        }
    };

    let mut out = Vec::with_capacity(chunk.block_ids.len());
    for (i, &blk_id) in chunk.block_ids.iter().enumerate() {
        let start = i * block_elems;
        let end = start + block_elems;
        out.push((
            blk_id,
            k_all[start..end].to_vec(),
            v_all[start..end].to_vec(),
        ));
    }
    Ok(out)
}

/// Quantize `src` into symmetric per-group INT8 (`[-127, 127]`) with one `f32`
/// scale per `group_size` elements, writing into caller-provided output slices
/// without allocating.
///
/// Uses an `aarch64` NEON 8-wide SIMD fast path for finite groups and falls
/// back to scalar sanitization if a group contains `NaN` or `±Inf`.
pub fn quantize_symmetric_i8_into(
    src: &[f32],
    group_size: usize,
    quantized_out: &mut [u8],
    scales_out: &mut [f32],
) -> DistributedResult<()> {
    let gs = group_size.max(1);
    let expected_groups = src.len().div_ceil(gs);
    if quantized_out.len() != src.len() {
        return Err(DistributedError::Protocol(format!(
            "quantize_symmetric_i8_into output length {} != src length {}",
            quantized_out.len(),
            src.len()
        )));
    }
    if scales_out.len() != expected_groups {
        return Err(DistributedError::Protocol(format!(
            "quantize_symmetric_i8_into scales length {} != expected groups {expected_groups}",
            scales_out.len()
        )));
    }
    for (g, (chunk, dst)) in src.chunks(gs).zip(quantized_out.chunks_mut(gs)).enumerate() {
        scales_out[g] = quantize_group_i8(chunk, dst);
    }
    Ok(())
}

/// Dequantize a symmetric per-group INT8 buffer into caller-provided `out`
/// without allocating, using an `aarch64` NEON 8-wide SIMD fast path on Apple Silicon.
pub fn dequantize_symmetric_i8_into(
    quantized: &[u8],
    scales: &[f32],
    group_size: usize,
    out: &mut [f32],
) -> DistributedResult<()> {
    let gs = group_size.max(1);
    let expected_groups = quantized.len().div_ceil(gs);
    if out.len() != quantized.len() {
        return Err(DistributedError::Protocol(format!(
            "dequantize_symmetric_i8_into output length {} != quantized length {}",
            out.len(),
            quantized.len()
        )));
    }
    if scales.len() != expected_groups {
        return Err(DistributedError::Protocol(format!(
            "dequantize_symmetric_i8_into scales length {} != expected groups {expected_groups}",
            scales.len()
        )));
    }
    for (g, (chunk, dst)) in quantized.chunks(gs).zip(out.chunks_mut(gs)).enumerate() {
        dequantize_group_i8(chunk, scales[g], dst);
    }
    Ok(())
}

fn quantize_group_scalar_sanitizing(chunk: &[f32], dst: &mut [u8]) -> f32 {
    let max_abs = chunk
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let inv_scale = 1.0 / scale;
    for (&v, slot) in chunk.iter().zip(dst.iter_mut()) {
        let q = if v.is_nan() {
            0i8
        } else if v.is_infinite() {
            if v.is_sign_positive() { 127i8 } else { -127i8 }
        } else {
            (v * inv_scale).round().clamp(-127.0, 127.0) as i8
        };
        *slot = q as u8;
    }
    scale
}

#[cfg(target_arch = "aarch64")]
fn quantize_group_i8(chunk: &[f32], dst: &mut [u8]) -> f32 {
    if !chunk.iter().all(|v| v.is_finite()) {
        return quantize_group_scalar_sanitizing(chunk, dst);
    }
    use std::arch::aarch64::{
        vabsq_f32, vcombine_s16, vcvtq_s32_f32, vdupq_n_f32, vld1q_f32, vmaxq_f32, vmaxvq_f32,
        vminq_f32, vmulq_f32, vqmovn_s16, vqmovn_s32, vrndaq_f32, vst1_s8,
    };

    let len = chunk.len();
    let src_ptr = chunk.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    // SAFETY: Every pointer load/store in both 8-wide loops is strictly gated by
    // `i + 8 <= len` where `len == chunk.len() == dst.len()`. On aarch64, NEON
    // is mandatory and `vld1q_f32`/`vst1_s8` require only element alignment.
    #[allow(unsafe_code)]
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= len {
            let v0 = vld1q_f32(src_ptr.add(i));
            let v1 = vld1q_f32(src_ptr.add(i + 4));
            acc0 = vmaxq_f32(acc0, vabsq_f32(v0));
            acc1 = vmaxq_f32(acc1, vabsq_f32(v1));
            i += 8;
        }
        let mut max_abs = vmaxvq_f32(vmaxq_f32(acc0, acc1));
        while i < len {
            max_abs = max_abs.max(chunk[i].abs());
            i += 1;
        }

        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let inv_scale = 1.0 / scale;
        let v_inv = vdupq_n_f32(inv_scale);
        let v_min = vdupq_n_f32(-127.0);
        let v_max = vdupq_n_f32(127.0);

        let mut j = 0usize;
        while j + 8 <= len {
            let v0 = vld1q_f32(src_ptr.add(j));
            let v1 = vld1q_f32(src_ptr.add(j + 4));
            let r0 = vminq_f32(vmaxq_f32(vrndaq_f32(vmulq_f32(v0, v_inv)), v_min), v_max);
            let r1 = vminq_f32(vmaxq_f32(vrndaq_f32(vmulq_f32(v1, v_inv)), v_min), v_max);
            let s16_0 = vqmovn_s32(vcvtq_s32_f32(r0));
            let s16_1 = vqmovn_s32(vcvtq_s32_f32(r1));
            let s8 = vqmovn_s16(vcombine_s16(s16_0, s16_1));
            vst1_s8(dst_ptr.add(j).cast::<i8>(), s8);
            j += 8;
        }
        while j < len {
            dst[j] = ((chunk[j] * inv_scale).round().clamp(-127.0, 127.0) as i8) as u8;
            j += 1;
        }
        scale
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn quantize_group_i8(chunk: &[f32], dst: &mut [u8]) -> f32 {
    quantize_group_scalar_sanitizing(chunk, dst)
}

#[cfg(target_arch = "aarch64")]
fn dequantize_group_i8(chunk: &[u8], scale: f32, dst: &mut [f32]) {
    use std::arch::aarch64::{
        vcvtq_f32_s32, vdupq_n_f32, vget_high_s16, vget_low_s16, vld1_s8, vmovl_s8, vmovl_s16,
        vmulq_f32, vst1q_f32,
    };

    let len = chunk.len();
    let src_ptr = chunk.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    // SAFETY: `i + 8 <= len` guarantees 8 valid `i8` loads from `chunk` and 8
    // valid `f32` stores into `dst` (with `chunk.len() == dst.len()`).
    #[allow(unsafe_code)]
    unsafe {
        let v_scale = vdupq_n_f32(scale);
        let mut i = 0usize;
        while i + 8 <= len {
            let q8 = vld1_s8(src_ptr.add(i).cast::<i8>());
            let q16 = vmovl_s8(q8);
            let q32_lo = vmovl_s16(vget_low_s16(q16));
            let q32_hi = vmovl_s16(vget_high_s16(q16));
            let f0 = vmulq_f32(vcvtq_f32_s32(q32_lo), v_scale);
            let f1 = vmulq_f32(vcvtq_f32_s32(q32_hi), v_scale);
            vst1q_f32(dst_ptr.add(i), f0);
            vst1q_f32(dst_ptr.add(i + 4), f1);
            i += 8;
        }
        while i < len {
            dst[i] = f32::from(chunk[i] as i8) * scale;
            i += 1;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dequantize_group_i8(chunk: &[u8], scale: f32, dst: &mut [f32]) {
    for (&b, slot) in chunk.iter().zip(dst.iter_mut()) {
        *slot = f32::from(b as i8) * scale;
    }
}

/// Quantize `src` into symmetric per-group INT8 (`[-127, 127]`) with one `f32`
/// scale per `group_size` elements. Non-finite inputs (`NaN` / `±Inf`) are
/// sanitized so a single bad element cannot corrupt an entire group's scale.
pub fn quantize_symmetric_i8(src: &[f32], group_size: usize) -> (Vec<u8>, Vec<f32>) {
    let gs = group_size.max(1);
    let mut quantized = vec![0u8; src.len()];
    let mut scales = vec![0.0_f32; src.len().div_ceil(gs)];
    let _ = quantize_symmetric_i8_into(src, gs, &mut quantized, &mut scales);
    (quantized, scales)
}

/// Dequantize a symmetric per-group INT8 buffer produced by [`quantize_symmetric_i8`].
pub fn dequantize_symmetric_i8(quantized: &[u8], scales: &[f32], group_size: usize) -> Vec<f32> {
    let gs = group_size.max(1);
    let mut out = vec![0.0_f32; quantized.len()];
    let _ = dequantize_symmetric_i8_into(quantized, scales, gs, &mut out);
    out
}

/// Idle read timeout per disaggregated KV frame.
const KV_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum concurrent incoming decode connections on [`DisaggregatedPrefillServer::serve`].
const MAX_CONCURRENT_PREFILL_CONNECTIONS: usize = 64;
/// Incremental read chunk size so untrusted length prefixes cannot trigger an
/// immediate 256 MiB allocation before any payload bytes arrive.
const FRAME_READ_CHUNK_BYTES: usize = 64 * 1024;

/// Default local [`WireCompatibilityTag`] for disaggregated prefill/decode
/// handshakes, matching `pmetal-serve`'s cluster tag derivation.
pub fn default_disagg_wire_tag() -> WireCompatibilityTag {
    let cluster_name =
        std::env::var("PMETAL_CLUSTER_NAME").unwrap_or_else(|_| "pmetal-default".to_owned());
    let build_fp = format!("pmetal-{}", env!("CARGO_PKG_VERSION"));
    WireCompatibilityTag::new(&cluster_name, CURRENT_WIRE_VERSION, &build_fp)
}

fn allow_insecure_disagg() -> bool {
    std::env::var(ALLOW_INSECURE_DISAGG_ENV)
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
}

fn resolve_default_secret() -> Option<String> {
    if let Ok(val) = std::env::var(CLUSTER_SECRET_ENV) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    ClusterSecret::resolve().ok().map(|s| s.to_hex())
}

/// Derive a 32-byte Noise `NNpsk0` pre-shared key from a cluster secret or
/// explicit shared token using domain-separated SHA3-256.
fn derive_disagg_psk(secret: &str) -> [u8; 32] {
    let mut hasher = Sha3_256::new();
    hasher.update((DISAGG_PSK_DOMAIN.len() as u64).to_le_bytes());
    hasher.update(DISAGG_PSK_DOMAIN);
    if let Ok(cs) = ClusterSecret::from_hex(secret) {
        hasher.update(b"cluster-secret-v1");
        hasher.update(cs.ring_psk());
    } else {
        hasher.update(b"token-v1");
        hasher.update((secret.len() as u64).to_le_bytes());
        hasher.update(secret.as_bytes());
    }
    hasher.finalize().into()
}

fn noise_builder(psk: &[u8; 32]) -> DistributedResult<Builder<'_>> {
    let params = DISAGG_NOISE_PATTERN
        .parse()
        .map_err(|e| DistributedError::Protocol(format!("bad disaggregated noise pattern: {e}")))?;
    Builder::new(params)
        .psk(0, psk)
        .and_then(|b| b.prologue(DISAGG_NOISE_PROLOGUE))
        .map_err(|e| DistributedError::Protocol(format!("disaggregated noise setup failed: {e}")))
}

/// Fixed 22-byte hello exchanged inside the Noise handshake (or loopback
/// plaintext handshake) verifying protocol magic, wire version, encryption
/// mode, and [`WireCompatibilityTag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DisaggHello {
    magic: [u8; 4],
    version: u16,
    wire_tag: [u8; 12],
    flags: u32,
}

impl DisaggHello {
    const LEN: usize = 4 + 2 + 12 + 4;

    fn new(wire_tag: &WireCompatibilityTag, encrypted: bool) -> Self {
        Self {
            magic: DISAGG_WIRE_MAGIC,
            version: DISAGG_WIRE_VERSION,
            wire_tag: *wire_tag.as_bytes(),
            flags: if encrypted { HELLO_FLAG_NOISE } else { 0 },
        }
    }

    fn encode(&self) -> [u8; Self::LEN] {
        let mut out = [0u8; Self::LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..18].copy_from_slice(&self.wire_tag);
        out[18..22].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    fn decode(bytes: &[u8]) -> DistributedResult<Self> {
        if bytes.len() != Self::LEN {
            return Err(DistributedError::Protocol(format!(
                "disaggregated hello is {} bytes, expected {}",
                bytes.len(),
                Self::LEN
            )));
        }
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&bytes[0..4]);
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        let mut wire_tag = [0u8; 12];
        wire_tag.copy_from_slice(&bytes[6..18]);
        let flags = u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        Ok(Self {
            magic,
            version,
            wire_tag,
            flags,
        })
    }

    fn check_peer(&self, peer: &Self, local_tag: &WireCompatibilityTag) -> DistributedResult<()> {
        if peer.magic != DISAGG_WIRE_MAGIC {
            return Err(DistributedError::Protocol(
                "invalid disaggregated wire protocol magic".into(),
            ));
        }
        if peer.version != self.version {
            return Err(DistributedError::VersionMismatch {
                local: self.version.to_string(),
                remote: peer.version.to_string(),
            });
        }
        if peer.flags != self.flags {
            return Err(DistributedError::Auth(
                "disaggregated peer security mode mismatch (encrypted vs plaintext)".into(),
            ));
        }
        match local_tag.classify(&peer.wire_tag) {
            PeerCompatibility::Compatible => Ok(()),
            PeerCompatibility::IncompatibleWire { remote_version } => {
                Err(DistributedError::VersionMismatch {
                    local: local_tag.wire_version().to_string(),
                    remote: remote_version.to_string(),
                })
            }
            PeerCompatibility::IncompatibleBuild => Err(DistributedError::ClusterMismatch(
                "disaggregated peer build ABI fingerprint differs from this node".into(),
            )),
            PeerCompatibility::OtherCluster => Err(DistributedError::NamespaceMismatch {
                expected: "local cluster wire_tag".into(),
                actual: "different cluster wire_tag".into(),
            }),
        }
    }
}

async fn write_handshake_msg(stream: &mut TcpStream, msg: &[u8]) -> DistributedResult<()> {
    let len = u16::try_from(msg.len()).map_err(|_| {
        DistributedError::Protocol("disaggregated handshake message too large".into())
    })?;
    let mut buf = Vec::with_capacity(2 + msg.len());
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(msg);
    tokio::time::timeout(DISAGG_HANDSHAKE_TIMEOUT, stream.write_all(&buf))
        .await
        .map_err(|_| {
            DistributedError::Protocol("disaggregated handshake write timed out".into())
        })??;
    tokio::time::timeout(DISAGG_HANDSHAKE_TIMEOUT, stream.flush())
        .await
        .map_err(|_| {
            DistributedError::Protocol("disaggregated handshake flush timed out".into())
        })??;
    Ok(())
}

async fn read_handshake_msg(stream: &mut TcpStream) -> DistributedResult<Vec<u8>> {
    let mut len_buf = [0u8; 2];
    tokio::time::timeout(DISAGG_HANDSHAKE_TIMEOUT, stream.read_exact(&mut len_buf))
        .await
        .map_err(|_| {
            DistributedError::Protocol("disaggregated handshake read timed out".into())
        })??;
    let len = u16::from_le_bytes(len_buf) as usize;
    if len == 0 || len > NOISE_MAX_FRAME_BODY {
        return Err(DistributedError::Protocol(format!(
            "invalid disaggregated handshake message length {len}"
        )));
    }
    let mut msg = vec![0u8; len];
    tokio::time::timeout(DISAGG_HANDSHAKE_TIMEOUT, stream.read_exact(&mut msg))
        .await
        .map_err(|_| {
            DistributedError::Protocol("disaggregated handshake read timed out".into())
        })??;
    Ok(msg)
}

/// Encrypted (Noise `NNpsk0` AEAD) or loopback-plaintext vectored TCP stream.
struct DisaggStream {
    stream: TcpStream,
    noise: Option<StatelessTransportState>,
    send_nonce: u64,
    recv_nonce: u64,
}

/// Number of Noise AEAD frames batched for parallel seal/open and one
/// `write_vectored` (`writev`) call (~1 MiB per batch, matching `transport.rs`).
const DISAGG_NOISE_BATCH_FRAMES: usize = 16;

/// Fewest frames in a batch for which fanning AEAD seal/open out across rayon
/// worker threads pays for the hand-off.
const DISAGG_PARALLEL_MIN_FRAMES: usize = 4;

const MSG_TAG_KV_LAYER: u8 = 1;
const MSG_TAG_RECURRENT_STATE: u8 = 2;
const MSG_TAG_SPARSE_WARMUP: u8 = 3;
const MSG_TAG_DONE: u8 = 4;
const MSG_TAG_ERROR: u8 = 5;

fn dtype_to_u8(dtype: KvDtype) -> u8 {
    match dtype {
        KvDtype::F16 => 1,
        KvDtype::Bf16 => 2,
        KvDtype::F32 => 3,
    }
}

fn dtype_from_u8(raw: u8) -> DistributedResult<KvDtype> {
    match raw {
        1 => Ok(KvDtype::F16),
        2 => Ok(KvDtype::Bf16),
        3 => Ok(KvDtype::F32),
        other => Err(DistributedError::Protocol(format!(
            "unknown disaggregated KvDtype tag {other}"
        ))),
    }
}

fn codec_to_raw(codec: KvWireCodec) -> (u8, u16) {
    match codec {
        KvWireCodec::Raw => (1, 0),
        KvWireCodec::SymmetricInt8 { group_size } => (2, group_size),
    }
}

fn codec_from_raw(tag: u8, group_size: u16) -> DistributedResult<KvWireCodec> {
    match tag {
        1 => Ok(KvWireCodec::Raw),
        2 => Ok(KvWireCodec::SymmetricInt8 { group_size }),
        other => Err(DistributedError::Protocol(format!(
            "unknown disaggregated KvWireCodec tag {other}"
        ))),
    }
}

fn layout_to_raw(layout: KvLayout) -> (u8, u32) {
    match layout {
        KvLayout::StandardKv => (1, 0),
        KvLayout::MlaLatent => (2, 0),
        KvLayout::SparseBlockWarmup { block_size } => (3, block_size),
    }
}

fn layout_from_raw(tag: u8, arg: u32) -> DistributedResult<KvLayout> {
    match tag {
        1 => Ok(KvLayout::StandardKv),
        2 => Ok(KvLayout::MlaLatent),
        3 => Ok(KvLayout::SparseBlockWarmup { block_size: arg }),
        other => Err(DistributedError::Protocol(format!(
            "unknown disaggregated KvLayout tag {other}"
        ))),
    }
}

fn encode_blob_header(blob: &StateTensorBlob) -> DistributedResult<[u8; 16]> {
    let name_len = u32::try_from(blob.name.len()).map_err(|_| {
        DistributedError::Protocol("disaggregated state blob name length overflow".into())
    })?;
    let shape_len = u32::try_from(blob.shape.len()).map_err(|_| {
        DistributedError::Protocol("disaggregated state blob shape length overflow".into())
    })?;
    let data_len = u32::try_from(blob.data.len()).map_err(|_| {
        DistributedError::Protocol("disaggregated state blob data length overflow".into())
    })?;
    let mut hdr = [0u8; 16];
    hdr[0..4].copy_from_slice(&name_len.to_le_bytes());
    hdr[4] = dtype_to_u8(blob.dtype);
    hdr[8..12].copy_from_slice(&shape_len.to_le_bytes());
    hdr[12..16].copy_from_slice(&data_len.to_le_bytes());
    Ok(hdr)
}

struct WireCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> WireCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> DistributedResult<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            DistributedError::Protocol("disaggregated wire cursor overflow".into())
        })?;
        if end > self.bytes.len() {
            return Err(DistributedError::Protocol(format!(
                "disaggregated wire frame truncated: needed {n} bytes at {}, total {}",
                self.pos,
                self.bytes.len()
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> DistributedResult<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> DistributedResult<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> DistributedResult<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> DistributedResult<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self, len: usize) -> DistributedResult<String> {
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|e| DistributedError::Protocol(format!("invalid UTF-8 on wire: {e}")))
    }

    fn read_u32_vec(&mut self, count: usize) -> DistributedResult<Vec<u32>> {
        let byte_len = count.checked_mul(4).ok_or_else(|| {
            DistributedError::Protocol("disaggregated u32 vector size overflow".into())
        })?;
        let raw = self.take(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for c in raw.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(*c));
        }
        Ok(out)
    }

    fn read_f32_vec(&mut self, count: usize) -> DistributedResult<Vec<f32>> {
        let byte_len = count.checked_mul(4).ok_or_else(|| {
            DistributedError::Protocol("disaggregated f32 vector size overflow".into())
        })?;
        let raw = self.take(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for c in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*c));
        }
        Ok(out)
    }

    fn read_blob(&mut self) -> DistributedResult<StateTensorBlob> {
        let name_len = self.read_u32()? as usize;
        let dtype = dtype_from_u8(self.read_u8()?)?;
        let _pad = self.take(3)?;
        let shape_len = self.read_u32()? as usize;
        let data_len = self.read_u32()? as usize;
        let name = self.read_string(name_len)?;
        let shape = self.read_u32_vec(shape_len)?;
        let data = self.take(data_len)?.to_vec();
        Ok(StateTensorBlob {
            name,
            dtype,
            shape,
            data,
        })
    }

    fn finish(self) -> DistributedResult<()> {
        if self.pos != self.bytes.len() {
            return Err(DistributedError::Protocol(format!(
                "disaggregated frame has {} trailing bytes",
                self.bytes.len() - self.pos
            )));
        }
        Ok(())
    }
}

fn decode_prefill_request(bytes: &[u8]) -> DistributedResult<PrefillJobRequest> {
    let mut cur = WireCursor::new(bytes);
    let req_id_len = cur.read_u32()? as usize;
    let model_id_len = cur.read_u32()? as usize;
    let token_count = cur.read_u32()? as usize;
    let start_pos = cur.read_u32()?;
    let codec_tag = cur.read_u8()?;
    let has_sparse = cur.read_u8()?;
    let codec_gs = cur.read_u16()?;
    let preferred_codec = codec_from_raw(codec_tag, codec_gs)?;
    let sparse_warmup = match has_sparse {
        0 => None,
        1 => {
            let tail_tokens = cur.read_u32()?;
            let max_blocks_per_layer = cur.read_u32()?;
            let block_size = cur.read_u32()?;
            let include_indexer_keys = cur.read_u8()? != 0;
            let _pad = cur.take(3)?;
            Some(SparseWarmupConfig {
                tail_tokens,
                max_blocks_per_layer,
                block_size,
                include_indexer_keys,
            })
        }
        other => {
            return Err(DistributedError::Protocol(format!(
                "invalid sparse_warmup presence tag {other}"
            )));
        }
    };
    let request_id = cur.read_string(req_id_len)?;
    let model_id = cur.read_string(model_id_len)?;
    let token_ids = cur.read_u32_vec(token_count)?;
    cur.finish()?;
    Ok(PrefillJobRequest {
        request_id,
        model_id,
        token_ids,
        start_pos,
        preferred_codec,
        sparse_warmup,
    })
}

fn decode_stream_header(bytes: &[u8]) -> DistributedResult<KvStreamHeader> {
    let mut cur = WireCursor::new(bytes);
    let req_id_len = cur.read_u32()? as usize;
    let model_id_len = cur.read_u32()? as usize;
    let num_layers = cur.read_u32()?;
    let start_pos = cur.read_u32()?;
    let dtype = dtype_from_u8(cur.read_u8()?)?;
    let codec_tag = cur.read_u8()?;
    let codec_gs = cur.read_u16()?;
    let layout_tag = cur.read_u8()?;
    let _pad = cur.take(3)?;
    let layout_arg = cur.read_u32()?;
    let codec = codec_from_raw(codec_tag, codec_gs)?;
    let layout = layout_from_raw(layout_tag, layout_arg)?;
    let request_id = cur.read_string(req_id_len)?;
    let model_id = cur.read_string(model_id_len)?;
    cur.finish()?;
    Ok(KvStreamHeader {
        request_id,
        model_id,
        num_layers,
        dtype,
        codec,
        layout,
        start_pos,
    })
}

fn decode_kv_stream_message(bytes: &[u8]) -> DistributedResult<KvStreamMessage> {
    let mut cur = WireCursor::new(bytes);
    let tag = cur.read_u8()?;
    let msg = match tag {
        MSG_TAG_KV_LAYER => {
            let _pad = cur.take(3)?;
            let layer_idx = cur.read_u32()?;
            let num_tokens = cur.read_u32()?;
            let n_kv_heads = cur.read_u32()?;
            let head_dim = cur.read_u32()?;
            let keys_len = cur.read_u32()? as usize;
            let values_len = cur.read_u32()? as usize;
            let k_scales_len = cur.read_u32()? as usize;
            let v_scales_len = cur.read_u32()? as usize;
            let keys = cur.take(keys_len)?.to_vec();
            let values = cur.take(values_len)?.to_vec();
            let k_scales = cur.read_f32_vec(k_scales_len)?;
            let v_scales = cur.read_f32_vec(v_scales_len)?;
            KvStreamMessage::KvLayer(KvLayerChunk {
                layer_idx,
                num_tokens,
                n_kv_heads,
                head_dim,
                keys,
                values,
                k_scales,
                v_scales,
            })
        }
        MSG_TAG_RECURRENT_STATE => {
            let _pad = cur.take(3)?;
            let layer_idx = cur.read_u32()?;
            let num_tensors = cur.read_u32()? as usize;
            // Each StateTensorBlob carries at least a 16-byte fixed header
            // (name_len:4, dtype:1, pad:3, shape_len:4, data_len:4). Bound
            // `num_tensors` against remaining bytes before allocating to
            // prevent a 12-byte crafted frame from triggering OOM.
            let remaining = cur.bytes.len().saturating_sub(cur.pos);
            let max_possible = remaining / 16;
            if num_tensors > max_possible {
                return Err(DistributedError::Protocol(format!(
                    "disaggregated RecurrentState declares {num_tensors} tensors, exceeding max {max_possible} for {remaining} remaining frame bytes"
                )));
            }
            let mut tensors = Vec::with_capacity(num_tensors);
            for _ in 0..num_tensors {
                tensors.push(cur.read_blob()?);
            }
            KvStreamMessage::RecurrentState(RecurrentStateChunk { layer_idx, tensors })
        }
        MSG_TAG_SPARSE_WARMUP => {
            let has_idx = cur.read_u8()?;
            let _pad = cur.take(2)?;
            let layer_idx = cur.read_u32()?;
            let block_size = cur.read_u32()?;
            let total_tokens = cur.read_u32()?;
            let n_kv_heads = cur.read_u32()?;
            let head_dim = cur.read_u32()?;
            let block_ids_len = cur.read_u32()? as usize;
            let keys_len = cur.read_u32()? as usize;
            let values_len = cur.read_u32()? as usize;
            let k_scales_len = cur.read_u32()? as usize;
            let v_scales_len = cur.read_u32()? as usize;
            let block_ids = cur.read_u32_vec(block_ids_len)?;
            let keys = cur.take(keys_len)?.to_vec();
            let values = cur.take(values_len)?.to_vec();
            let k_scales = cur.read_f32_vec(k_scales_len)?;
            let v_scales = cur.read_f32_vec(v_scales_len)?;
            let compressed_index_keys = match has_idx {
                0 => None,
                1 => Some(cur.read_blob()?),
                other => {
                    return Err(DistributedError::Protocol(format!(
                        "invalid sparse warmup index presence tag {other}"
                    )));
                }
            };
            KvStreamMessage::SparseWarmup(SparseWarmupChunk {
                layer_idx,
                block_size,
                total_tokens,
                n_kv_heads,
                head_dim,
                block_ids,
                keys,
                values,
                k_scales,
                v_scales,
                compressed_index_keys,
            })
        }
        MSG_TAG_DONE => {
            let _pad = cur.take(3)?;
            let total_tokens = cur.read_u32()?;
            let prefill_duration_us = cur.read_u64()?;
            KvStreamMessage::Done(KvStreamDone {
                total_tokens,
                prefill_duration_us,
            })
        }
        MSG_TAG_ERROR => {
            let _pad = cur.read_u8()?;
            let code = cur.read_u16()?;
            let msg_len = cur.read_u32()? as usize;
            let message = cur.read_string(msg_len)?;
            KvStreamMessage::Error(KvStreamError { code, message })
        }
        other => {
            return Err(DistributedError::Protocol(format!(
                "unknown disaggregated KvStreamMessage tag {other}"
            )));
        }
    };
    cur.finish()?;
    Ok(msg)
}

/// Zero-copy cursor pulling chunks incrementally from a slice-of-slices list
/// into a bounded staging buffer (never concatenating full KV tensors).
struct SliceStreamCursor<'a> {
    slices: &'a [&'a [u8]],
    slice_idx: usize,
    offset: usize,
}

impl<'a> SliceStreamCursor<'a> {
    fn new(slices: &'a [&'a [u8]]) -> Self {
        Self {
            slices,
            slice_idx: 0,
            offset: 0,
        }
    }

    fn pull_into(&mut self, dst: &mut [u8]) -> usize {
        let mut written = 0usize;
        while written < dst.len() && self.slice_idx < self.slices.len() {
            let cur = self.slices[self.slice_idx];
            if self.offset >= cur.len() {
                self.slice_idx += 1;
                self.offset = 0;
                continue;
            }
            let take = (cur.len() - self.offset).min(dst.len() - written);
            dst[written..written + take].copy_from_slice(&cur[self.offset..self.offset + take]);
            self.offset += take;
            written += take;
        }
        written
    }

    fn is_exhausted(&mut self) -> bool {
        while self.slice_idx < self.slices.len() && self.offset >= self.slices[self.slice_idx].len()
        {
            self.slice_idx += 1;
            self.offset = 0;
        }
        self.slice_idx >= self.slices.len()
    }
}

/// Write `slices` to `stream` using OS vectored I/O (`write_vectored` / `writev`)
/// without copying slice contents into an intermediate `Vec`.
async fn write_all_vectored(stream: &mut TcpStream, slices: &[&[u8]]) -> DistributedResult<()> {
    let mut slice_idx = 0usize;
    let mut byte_off = 0usize;
    while slice_idx < slices.len() {
        if byte_off >= slices[slice_idx].len() {
            slice_idx += 1;
            byte_off = 0;
            continue;
        }
        let mut iovecs: [IoSlice<'_>; 64] = [IoSlice::new(&[]); 64];
        let mut iov_count = 1usize;
        iovecs[0] = IoSlice::new(&slices[slice_idx][byte_off..]);
        for s in slices.iter().skip(slice_idx + 1) {
            if iov_count == iovecs.len() {
                break;
            }
            if !s.is_empty() {
                iovecs[iov_count] = IoSlice::new(s);
                iov_count += 1;
            }
        }
        let written = tokio::time::timeout(
            KV_WRITE_TIMEOUT,
            stream.write_vectored(&iovecs[..iov_count]),
        )
        .await
        .map_err(|_| {
            DistributedError::Protocol("disaggregated vectored write timed out".into())
        })??;
        if written == 0 {
            return Err(DistributedError::Io(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "disaggregated vectored write returned 0 bytes",
            )));
        }
        let mut rem = written;
        while rem > 0 && slice_idx < slices.len() {
            let avail = slices[slice_idx].len() - byte_off;
            if rem < avail {
                byte_off += rem;
                rem = 0;
            } else {
                rem -= avail;
                slice_idx += 1;
                byte_off = 0;
            }
        }
    }
    Ok(())
}

impl DisaggStream {
    fn is_encrypted(&self) -> bool {
        self.noise.is_some()
    }

    async fn client_handshake(
        mut stream: TcpStream,
        psk: Option<[u8; 32]>,
        wire_tag: &WireCompatibilityTag,
    ) -> DistributedResult<Self> {
        let hello = DisaggHello::new(wire_tag, psk.is_some());
        match psk {
            Some(psk_bytes) => {
                let mut state = noise_builder(&psk_bytes)?.build_initiator().map_err(|e| {
                    DistributedError::Protocol(format!("disaggregated noise init failed: {e}"))
                })?;
                let mut out = vec![0u8; NOISE_MAX_FRAME_BODY];
                let n = state
                    .write_message(&hello.encode(), &mut out)
                    .map_err(|e| {
                        DistributedError::Protocol(format!("disaggregated handshake failed: {e}"))
                    })?;
                write_handshake_msg(&mut stream, &out[..n]).await?;

                let reply = read_handshake_msg(&mut stream).await.map_err(|_| {
                    DistributedError::Auth(
                        "disaggregated prefill server closed connection during Noise handshake \
                         (wrong cluster secret or incompatible peer)"
                            .into(),
                    )
                })?;
                let mut payload = vec![0u8; NOISE_MAX_FRAME_BODY];
                let n = state.read_message(&reply, &mut payload).map_err(|_| {
                    DistributedError::Auth(
                        "disaggregated prefill server failed Noise authentication".into(),
                    )
                })?;
                let theirs = DisaggHello::decode(&payload[..n])?;
                let transport = state.into_stateless_transport_mode().map_err(|e| {
                    DistributedError::Protocol(format!("disaggregated transport mode failed: {e}"))
                })?;
                hello.check_peer(&theirs, wire_tag)?;
                Ok(Self {
                    stream,
                    noise: Some(transport),
                    send_nonce: 0,
                    recv_nonce: 0,
                })
            }
            None => {
                write_handshake_msg(&mut stream, &hello.encode()).await?;
                let reply = read_handshake_msg(&mut stream).await?;
                let theirs = DisaggHello::decode(&reply)?;
                hello.check_peer(&theirs, wire_tag)?;
                Ok(Self {
                    stream,
                    noise: None,
                    send_nonce: 0,
                    recv_nonce: 0,
                })
            }
        }
    }

    async fn server_handshake(
        mut stream: TcpStream,
        psk: Option<[u8; 32]>,
        wire_tag: &WireCompatibilityTag,
    ) -> DistributedResult<Self> {
        let hello = DisaggHello::new(wire_tag, psk.is_some());
        match psk {
            Some(psk_bytes) => {
                let mut state = noise_builder(&psk_bytes)?.build_responder().map_err(|e| {
                    DistributedError::Protocol(format!("disaggregated noise init failed: {e}"))
                })?;
                let first = read_handshake_msg(&mut stream).await?;
                let mut payload = vec![0u8; NOISE_MAX_FRAME_BODY];
                let n = state.read_message(&first, &mut payload).map_err(|_| {
                    DistributedError::Auth(
                        "disaggregated peer failed Noise NNpsk0 authentication (wrong cluster \
                         secret or unencrypted client)"
                            .into(),
                    )
                })?;
                let theirs = DisaggHello::decode(&payload[..n])?;
                let mut out = vec![0u8; NOISE_MAX_FRAME_BODY];
                let n = state
                    .write_message(&hello.encode(), &mut out)
                    .map_err(|e| {
                        DistributedError::Protocol(format!("disaggregated handshake failed: {e}"))
                    })?;
                write_handshake_msg(&mut stream, &out[..n]).await?;
                let transport = state.into_stateless_transport_mode().map_err(|e| {
                    DistributedError::Protocol(format!("disaggregated transport mode failed: {e}"))
                })?;
                hello.check_peer(&theirs, wire_tag)?;
                Ok(Self {
                    stream,
                    noise: Some(transport),
                    send_nonce: 0,
                    recv_nonce: 0,
                })
            }
            None => {
                let first = read_handshake_msg(&mut stream).await?;
                let theirs = DisaggHello::decode(&first)?;
                write_handshake_msg(&mut stream, &hello.encode()).await?;
                hello.check_peer(&theirs, wire_tag)?;
                Ok(Self {
                    stream,
                    noise: None,
                    send_nonce: 0,
                    recv_nonce: 0,
                })
            }
        }
    }

    /// Stream `slices` as a single length-prefixed frame using `write_vectored`
    /// (zero full-payload copies), encrypting incrementally in bounded 64 KiB
    /// Noise `NNpsk0` AEAD frames whenever Noise is active.
    async fn write_vectored_slices(&mut self, slices: &[&[u8]]) -> DistributedResult<()> {
        let total_usize = slices
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.len()))
            .ok_or_else(|| {
                DistributedError::Protocol("disaggregated vectored frame size overflow".into())
            })?;
        if total_usize > MAX_KV_FRAME_BYTES {
            return Err(DistributedError::Protocol(format!(
                "disaggregated frame {total_usize} bytes exceeds limit {MAX_KV_FRAME_BYTES}"
            )));
        }
        let total_len = u32::try_from(total_usize).map_err(|_| {
            DistributedError::Protocol("disaggregated frame length overflow".into())
        })?;

        let mut frame_hdr = [0u8; 8];
        frame_hdr[0..4].copy_from_slice(&DISAGG_WIRE_MAGIC);
        frame_hdr[4..8].copy_from_slice(&total_len.to_be_bytes());

        if let Some(noise) = self.noise.as_ref() {
            let mut cursor = SliceStreamCursor::new(slices);
            let mut batch_plains: Vec<Vec<u8>> = (0..DISAGG_NOISE_BATCH_FRAMES)
                .map(|_| vec![0u8; NOISE_MAX_CHUNK])
                .collect();
            let mut batch_plain_lens = [0usize; DISAGG_NOISE_BATCH_FRAMES];
            let mut batch_hdrs = [[0u8; 2]; DISAGG_NOISE_BATCH_FRAMES];
            let mut batch_cts: Vec<Vec<u8>> = (0..DISAGG_NOISE_BATCH_FRAMES)
                .map(|_| vec![0u8; NOISE_MAX_FRAME_BODY])
                .collect();
            let mut batch_ct_lens = [0usize; DISAGG_NOISE_BATCH_FRAMES];
            let mut sent_first = false;

            while !sent_first || !cursor.is_exhausted() {
                let mut count = 0usize;
                while count < DISAGG_NOISE_BATCH_FRAMES && (!sent_first || !cursor.is_exhausted()) {
                    let plain_buf = &mut batch_plains[count];
                    let plain_len = if !sent_first {
                        sent_first = true;
                        plain_buf[0..8].copy_from_slice(&frame_hdr);
                        8 + cursor.pull_into(&mut plain_buf[8..NOISE_MAX_CHUNK])
                    } else {
                        cursor.pull_into(&mut plain_buf[..NOISE_MAX_CHUNK])
                    };
                    batch_plain_lens[count] = plain_len;
                    count += 1;
                }

                let base_nonce = self.send_nonce;
                self.send_nonce = self.send_nonce.checked_add(count as u64).ok_or_else(|| {
                    DistributedError::Protocol("disaggregated Noise send nonce exhausted".into())
                })?;

                let seal_one = |i: usize,
                                ct_buf: &mut Vec<u8>,
                                plain_buf: &Vec<u8>,
                                ct_len_slot: &mut usize|
                 -> DistributedResult<()> {
                    let plain_len = batch_plain_lens[i];
                    let n = noise
                        .write_message(base_nonce + i as u64, &plain_buf[..plain_len], ct_buf)
                        .map_err(|e| {
                            DistributedError::Protocol(format!(
                                "disaggregated AEAD seal failed: {e}"
                            ))
                        })?;
                    *ct_len_slot = n;
                    Ok(())
                };

                if count >= DISAGG_PARALLEL_MIN_FRAMES {
                    batch_cts[..count]
                        .par_iter_mut()
                        .zip(batch_plains[..count].par_iter())
                        .zip(batch_ct_lens[..count].par_iter_mut())
                        .enumerate()
                        .try_for_each(|(i, ((ct, plain), len_slot))| {
                            seal_one(i, ct, plain, len_slot)
                        })?;
                } else {
                    batch_cts[..count]
                        .iter_mut()
                        .zip(batch_plains[..count].iter())
                        .zip(batch_ct_lens[..count].iter_mut())
                        .enumerate()
                        .try_for_each(|(i, ((ct, plain), len_slot))| {
                            seal_one(i, ct, plain, len_slot)
                        })?;
                }

                for (hdr, &ct_len) in batch_hdrs[..count].iter_mut().zip(&batch_ct_lens[..count]) {
                    *hdr = (ct_len as u16).to_le_bytes();
                }
                let mut wire_slices: [&[u8]; DISAGG_NOISE_BATCH_FRAMES * 2] =
                    [&[]; DISAGG_NOISE_BATCH_FRAMES * 2];
                for i in 0..count {
                    wire_slices[i * 2] = &batch_hdrs[i];
                    wire_slices[i * 2 + 1] = &batch_cts[i][..batch_ct_lens[i]];
                }
                write_all_vectored(&mut self.stream, &wire_slices[..count * 2]).await?;
            }

            tokio::time::timeout(KV_WRITE_TIMEOUT, self.stream.flush())
                .await
                .map_err(|_| {
                    DistributedError::Protocol("disaggregated frame flush timed out".into())
                })??;
            return Ok(());
        }

        let mut all_slices: Vec<&[u8]> = Vec::with_capacity(1 + slices.len());
        all_slices.push(&frame_hdr);
        all_slices.extend_from_slice(slices);
        write_all_vectored(&mut self.stream, &all_slices).await?;
        tokio::time::timeout(KV_WRITE_TIMEOUT, self.stream.flush())
            .await
            .map_err(|_| DistributedError::Protocol("disaggregated flush timed out".into()))??;
        Ok(())
    }

    async fn write_prefill_request(&mut self, req: &PrefillJobRequest) -> DistributedResult<()> {
        let req_id_len = u32::try_from(req.request_id.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated request_id length overflow".into())
        })?;
        let model_id_len = u32::try_from(req.model_id.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated model_id length overflow".into())
        })?;
        let tok_count = u32::try_from(req.token_ids.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated token_ids count overflow".into())
        })?;
        let (codec_tag, codec_gs) = codec_to_raw(req.preferred_codec);
        let mut hdr = [0u8; 20];
        hdr[0..4].copy_from_slice(&req_id_len.to_le_bytes());
        hdr[4..8].copy_from_slice(&model_id_len.to_le_bytes());
        hdr[8..12].copy_from_slice(&tok_count.to_le_bytes());
        hdr[12..16].copy_from_slice(&req.start_pos.to_le_bytes());
        hdr[16] = codec_tag;
        hdr[17] = u8::from(req.sparse_warmup.is_some());
        hdr[18..20].copy_from_slice(&codec_gs.to_le_bytes());

        let mut sparse_hdr = [0u8; 16];
        if let Some(cfg) = req.sparse_warmup {
            sparse_hdr[0..4].copy_from_slice(&cfg.tail_tokens.to_le_bytes());
            sparse_hdr[4..8].copy_from_slice(&cfg.max_blocks_per_layer.to_le_bytes());
            sparse_hdr[8..12].copy_from_slice(&cfg.block_size.to_le_bytes());
            sparse_hdr[12] = u8::from(cfg.include_indexer_keys);
            self.write_vectored_slices(&[
                &hdr,
                &sparse_hdr,
                req.request_id.as_bytes(),
                req.model_id.as_bytes(),
                req.token_ids.as_bytes(),
            ])
            .await
        } else {
            self.write_vectored_slices(&[
                &hdr,
                req.request_id.as_bytes(),
                req.model_id.as_bytes(),
                req.token_ids.as_bytes(),
            ])
            .await
        }
    }

    async fn write_stream_header(&mut self, header: &KvStreamHeader) -> DistributedResult<()> {
        let req_id_len = u32::try_from(header.request_id.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated header request_id length overflow".into())
        })?;
        let model_id_len = u32::try_from(header.model_id.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated header model_id length overflow".into())
        })?;
        let (codec_tag, codec_gs) = codec_to_raw(header.codec);
        let (layout_tag, layout_arg) = layout_to_raw(header.layout);
        let mut hdr = [0u8; 28];
        hdr[0..4].copy_from_slice(&req_id_len.to_le_bytes());
        hdr[4..8].copy_from_slice(&model_id_len.to_le_bytes());
        hdr[8..12].copy_from_slice(&header.num_layers.to_le_bytes());
        hdr[12..16].copy_from_slice(&header.start_pos.to_le_bytes());
        hdr[16] = dtype_to_u8(header.dtype);
        hdr[17] = codec_tag;
        hdr[18..20].copy_from_slice(&codec_gs.to_le_bytes());
        hdr[20] = layout_tag;
        hdr[24..28].copy_from_slice(&layout_arg.to_le_bytes());
        self.write_vectored_slices(&[
            &hdr,
            header.request_id.as_bytes(),
            header.model_id.as_bytes(),
        ])
        .await
    }

    async fn write_kv_layer(&mut self, chunk: &KvLayerChunk) -> DistributedResult<()> {
        let keys_len = u32::try_from(chunk.keys.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated KvLayer keys length overflow".into())
        })?;
        let values_len = u32::try_from(chunk.values.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated KvLayer values length overflow".into())
        })?;
        let k_scales_len = u32::try_from(chunk.k_scales.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated KvLayer k_scales length overflow".into())
        })?;
        let v_scales_len = u32::try_from(chunk.v_scales.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated KvLayer v_scales length overflow".into())
        })?;
        let mut hdr = [0u8; 36];
        hdr[0] = MSG_TAG_KV_LAYER;
        hdr[4..8].copy_from_slice(&chunk.layer_idx.to_le_bytes());
        hdr[8..12].copy_from_slice(&chunk.num_tokens.to_le_bytes());
        hdr[12..16].copy_from_slice(&chunk.n_kv_heads.to_le_bytes());
        hdr[16..20].copy_from_slice(&chunk.head_dim.to_le_bytes());
        hdr[20..24].copy_from_slice(&keys_len.to_le_bytes());
        hdr[24..28].copy_from_slice(&values_len.to_le_bytes());
        hdr[28..32].copy_from_slice(&k_scales_len.to_le_bytes());
        hdr[32..36].copy_from_slice(&v_scales_len.to_le_bytes());
        self.write_vectored_slices(&[
            &hdr,
            &chunk.keys,
            &chunk.values,
            chunk.k_scales.as_bytes(),
            chunk.v_scales.as_bytes(),
        ])
        .await
    }

    async fn write_recurrent_state(
        &mut self,
        chunk: &RecurrentStateChunk,
    ) -> DistributedResult<()> {
        let num_tensors = u32::try_from(chunk.tensors.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated recurrent tensor count overflow".into())
        })?;
        let mut hdr = [0u8; 12];
        hdr[0] = MSG_TAG_RECURRENT_STATE;
        hdr[4..8].copy_from_slice(&chunk.layer_idx.to_le_bytes());
        hdr[8..12].copy_from_slice(&num_tensors.to_le_bytes());

        let mut blob_hdrs = Vec::with_capacity(chunk.tensors.len());
        for blob in &chunk.tensors {
            blob_hdrs.push(encode_blob_header(blob)?);
        }
        let mut slices: Vec<&[u8]> = Vec::with_capacity(1 + chunk.tensors.len() * 4);
        slices.push(&hdr);
        for (blob_hdr, blob) in blob_hdrs.iter().zip(&chunk.tensors) {
            slices.push(blob_hdr);
            slices.push(blob.name.as_bytes());
            slices.push(blob.shape.as_bytes());
            slices.push(&blob.data);
        }
        self.write_vectored_slices(&slices).await
    }

    async fn write_sparse_warmup(&mut self, chunk: &SparseWarmupChunk) -> DistributedResult<()> {
        let block_ids_len = u32::try_from(chunk.block_ids.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated sparse block_ids length overflow".into())
        })?;
        let keys_len = u32::try_from(chunk.keys.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated sparse keys length overflow".into())
        })?;
        let values_len = u32::try_from(chunk.values.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated sparse values length overflow".into())
        })?;
        let k_scales_len = u32::try_from(chunk.k_scales.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated sparse k_scales length overflow".into())
        })?;
        let v_scales_len = u32::try_from(chunk.v_scales.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated sparse v_scales length overflow".into())
        })?;
        let mut hdr = [0u8; 44];
        hdr[0] = MSG_TAG_SPARSE_WARMUP;
        hdr[1] = u8::from(chunk.compressed_index_keys.is_some());
        hdr[4..8].copy_from_slice(&chunk.layer_idx.to_le_bytes());
        hdr[8..12].copy_from_slice(&chunk.block_size.to_le_bytes());
        hdr[12..16].copy_from_slice(&chunk.total_tokens.to_le_bytes());
        hdr[16..20].copy_from_slice(&chunk.n_kv_heads.to_le_bytes());
        hdr[20..24].copy_from_slice(&chunk.head_dim.to_le_bytes());
        hdr[24..28].copy_from_slice(&block_ids_len.to_le_bytes());
        hdr[28..32].copy_from_slice(&keys_len.to_le_bytes());
        hdr[32..36].copy_from_slice(&values_len.to_le_bytes());
        hdr[36..40].copy_from_slice(&k_scales_len.to_le_bytes());
        hdr[40..44].copy_from_slice(&v_scales_len.to_le_bytes());

        if let Some(ref blob) = chunk.compressed_index_keys {
            let idx_hdr = encode_blob_header(blob)?;
            self.write_vectored_slices(&[
                &hdr,
                chunk.block_ids.as_bytes(),
                &chunk.keys,
                &chunk.values,
                chunk.k_scales.as_bytes(),
                chunk.v_scales.as_bytes(),
                &idx_hdr,
                blob.name.as_bytes(),
                blob.shape.as_bytes(),
                &blob.data,
            ])
            .await
        } else {
            self.write_vectored_slices(&[
                &hdr,
                chunk.block_ids.as_bytes(),
                &chunk.keys,
                &chunk.values,
                chunk.k_scales.as_bytes(),
                chunk.v_scales.as_bytes(),
            ])
            .await
        }
    }

    async fn write_done(&mut self, done: &KvStreamDone) -> DistributedResult<()> {
        let mut hdr = [0u8; 16];
        hdr[0] = MSG_TAG_DONE;
        hdr[4..8].copy_from_slice(&done.total_tokens.to_le_bytes());
        hdr[8..16].copy_from_slice(&done.prefill_duration_us.to_le_bytes());
        self.write_vectored_slices(&[&hdr]).await
    }

    async fn write_error(&mut self, err: &KvStreamError) -> DistributedResult<()> {
        let msg_len = u32::try_from(err.message.len()).map_err(|_| {
            DistributedError::Protocol("disaggregated error message length overflow".into())
        })?;
        let mut hdr = [0u8; 8];
        hdr[0] = MSG_TAG_ERROR;
        hdr[2..4].copy_from_slice(&err.code.to_le_bytes());
        hdr[4..8].copy_from_slice(&msg_len.to_le_bytes());
        self.write_vectored_slices(&[&hdr, err.message.as_bytes()])
            .await
    }

    async fn read_raw_frame(&mut self, max_bytes: usize) -> DistributedResult<Option<Vec<u8>>> {
        let cap = max_bytes.min(MAX_KV_FRAME_BYTES);
        if self.noise.is_some() {
            return self.read_raw_frame_noise(cap).await;
        }
        let mut hdr = [0u8; 8];
        let first = tokio::time::timeout(KV_READ_TIMEOUT, self.stream.read(&mut hdr[..1]))
            .await
            .map_err(|_| {
                DistributedError::Protocol("disaggregated frame header timed out".into())
            })??;
        if first == 0 {
            return Ok(None);
        }
        tokio::time::timeout(KV_READ_TIMEOUT, self.stream.read_exact(&mut hdr[1..]))
            .await
            .map_err(|_| {
                DistributedError::Protocol("disaggregated frame header timed out".into())
            })??;

        if hdr[0..4] != DISAGG_WIRE_MAGIC {
            return Err(DistributedError::Protocol(
                "disaggregated frame magic mismatch".into(),
            ));
        }
        let len = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        if len > cap {
            return Err(DistributedError::Protocol(format!(
                "disaggregated frame {len} bytes exceeds limit {cap}"
            )));
        }
        let mut payload = Vec::with_capacity(len.min(FRAME_READ_CHUNK_BYTES));
        let mut remaining = len;
        let mut chunk = [0u8; FRAME_READ_CHUNK_BYTES];
        while remaining > 0 {
            let to_read = remaining.min(chunk.len());
            let n = tokio::time::timeout(KV_READ_TIMEOUT, self.stream.read(&mut chunk[..to_read]))
                .await
                .map_err(|_| {
                    DistributedError::Protocol("disaggregated frame payload timed out".into())
                })??;
            if n == 0 {
                return Err(DistributedError::Protocol(format!(
                    "disaggregated frame truncated: expected {len} bytes, got {}",
                    payload.len()
                )));
            }
            payload.extend_from_slice(&chunk[..n]);
            remaining -= n;
        }
        Ok(Some(payload))
    }

    async fn read_raw_frame_noise(&mut self, cap: usize) -> DistributedResult<Option<Vec<u8>>> {
        let mut len_buf = [0u8; 2];
        let first = tokio::time::timeout(KV_READ_TIMEOUT, self.stream.read(&mut len_buf[..1]))
            .await
            .map_err(|_| {
                DistributedError::Protocol("disaggregated AEAD frame header timed out".into())
            })??;
        if first == 0 {
            return Ok(None);
        }
        tokio::time::timeout(KV_READ_TIMEOUT, self.stream.read_exact(&mut len_buf[1..]))
            .await
            .map_err(|_| {
                DistributedError::Protocol("disaggregated AEAD frame header timed out".into())
            })??;

        let first_ct_len = u16::from_le_bytes(len_buf) as usize;
        if first_ct_len < NOISE_TAG_LEN + 8 {
            return Err(DistributedError::Protocol(format!(
                "disaggregated AEAD header frame {first_ct_len} bytes is too short"
            )));
        }
        let mut ct = vec![0u8; first_ct_len];
        tokio::time::timeout(KV_READ_TIMEOUT, self.stream.read_exact(&mut ct))
            .await
            .map_err(|_| {
                DistributedError::Protocol("disaggregated AEAD frame body timed out".into())
            })??;

        let mut plain = vec![0u8; NOISE_MAX_FRAME_BODY];
        let nonce = self.recv_nonce;
        self.recv_nonce = self.recv_nonce.checked_add(1).ok_or_else(|| {
            DistributedError::Protocol("disaggregated Noise recv nonce exhausted".into())
        })?;
        let plain_len = self
            .noise
            .as_ref()
            .ok_or_else(|| DistributedError::Protocol("missing Noise transport state".into()))?
            .read_message(nonce, &ct, &mut plain)
            .map_err(|_| {
                DistributedError::Auth(
                    "disaggregated AEAD frame failed authentication (tampered, replayed, or wrong key)"
                        .into(),
                )
            })?;
        if plain_len < 8 || plain[0..4] != DISAGG_WIRE_MAGIC {
            return Err(DistributedError::Protocol(
                "disaggregated decrypted frame magic mismatch".into(),
            ));
        }
        let total_len = u32::from_be_bytes([plain[4], plain[5], plain[6], plain[7]]) as usize;
        if total_len > cap {
            return Err(DistributedError::Protocol(format!(
                "disaggregated frame {total_len} bytes exceeds limit {cap}"
            )));
        }
        let head_payload = plain_len - 8;
        if head_payload > total_len {
            return Err(DistributedError::Protocol(
                "disaggregated first AEAD frame overruns declared length".into(),
            ));
        }
        let mut assembled = Vec::new();
        assembled
            .try_reserve(total_len.min(FRAME_READ_CHUNK_BYTES))
            .map_err(|_| {
                DistributedError::Protocol(
                    "out of memory allocating disaggregated frame buffer".into(),
                )
            })?;
        assembled.extend_from_slice(&plain[8..plain_len]);

        if assembled.len() < total_len {
            let mut batch_cts: Vec<Vec<u8>> = (0..DISAGG_NOISE_BATCH_FRAMES)
                .map(|_| vec![0u8; NOISE_MAX_FRAME_BODY])
                .collect();
            let mut batch_ct_lens = [0usize; DISAGG_NOISE_BATCH_FRAMES];

            while assembled.len() < total_len {
                let mut count = 0usize;
                let mut planned = 0usize;
                while count < DISAGG_NOISE_BATCH_FRAMES && assembled.len() + planned < total_len {
                    tokio::time::timeout(KV_READ_TIMEOUT, self.stream.read_exact(&mut len_buf))
                        .await
                        .map_err(|_| {
                            DistributedError::Protocol(
                                "disaggregated AEAD continuation timed out".into(),
                            )
                        })??;
                    let ct_len = u16::from_le_bytes(len_buf) as usize;
                    if ct_len <= NOISE_TAG_LEN {
                        return Err(DistributedError::Protocol(
                            "empty disaggregated AEAD continuation frame".into(),
                        ));
                    }
                    let frame_plain_len = ct_len - NOISE_TAG_LEN;
                    if frame_plain_len > total_len - assembled.len() - planned {
                        return Err(DistributedError::Protocol(
                            "disaggregated AEAD continuation frame overruns message".into(),
                        ));
                    }
                    tokio::time::timeout(
                        KV_READ_TIMEOUT,
                        self.stream.read_exact(&mut batch_cts[count][..ct_len]),
                    )
                    .await
                    .map_err(|_| {
                        DistributedError::Protocol(
                            "disaggregated AEAD continuation body timed out".into(),
                        )
                    })??;
                    batch_ct_lens[count] = ct_len;
                    planned += frame_plain_len;
                    count += 1;
                }

                let base_nonce = self.recv_nonce;
                self.recv_nonce = self.recv_nonce.checked_add(count as u64).ok_or_else(|| {
                    DistributedError::Protocol("disaggregated Noise recv nonce exhausted".into())
                })?;

                let old_len = assembled.len();
                assembled.try_reserve(planned).map_err(|_| {
                    DistributedError::Protocol(
                        "out of memory growing disaggregated frame buffer".into(),
                    )
                })?;
                assembled.resize(old_len + planned, 0);

                let noise = self.noise.as_ref().ok_or_else(|| {
                    DistributedError::Protocol("missing Noise transport state".into())
                })?;

                let mut out_regions: Vec<&mut [u8]> = Vec::with_capacity(count);
                let mut rest = &mut assembled[old_len..old_len + planned];
                for &ct_len in &batch_ct_lens[..count] {
                    let (region, tail) = rest.split_at_mut(ct_len - NOISE_TAG_LEN);
                    out_regions.push(region);
                    rest = tail;
                }
                debug_assert!(rest.is_empty());

                let open_one = |(i, (region, ct_buf)): (usize, (&mut [u8], &Vec<u8>))| -> DistributedResult<()> {
                    let ct_len = batch_ct_lens[i];
                    let n = noise
                        .read_message(base_nonce + i as u64, &ct_buf[..ct_len], region)
                        .map_err(|_| {
                            DistributedError::Auth(
                                "disaggregated AEAD continuation frame failed authentication"
                                    .into(),
                            )
                        })?;
                    if n != region.len() {
                        return Err(DistributedError::Protocol(
                            "disaggregated AEAD continuation plaintext length mismatch".into(),
                        ));
                    }
                    Ok(())
                };

                if count >= DISAGG_PARALLEL_MIN_FRAMES {
                    out_regions
                        .into_par_iter()
                        .zip(batch_cts[..count].par_iter())
                        .enumerate()
                        .try_for_each(open_one)?;
                } else {
                    out_regions
                        .into_iter()
                        .zip(batch_cts[..count].iter())
                        .enumerate()
                        .try_for_each(open_one)?;
                }
            }
        }

        Ok(Some(assembled))
    }

    async fn read_prefill_request(
        &mut self,
        max_bytes: usize,
    ) -> DistributedResult<Option<PrefillJobRequest>> {
        match self.read_raw_frame(max_bytes).await? {
            Some(raw) => Ok(Some(decode_prefill_request(&raw)?)),
            None => Ok(None),
        }
    }

    async fn read_stream_header(
        &mut self,
        max_bytes: usize,
    ) -> DistributedResult<Option<KvStreamHeader>> {
        match self.read_raw_frame(max_bytes).await? {
            Some(raw) => Ok(Some(decode_stream_header(&raw)?)),
            None => Ok(None),
        }
    }

    async fn read_kv_message(
        &mut self,
        max_bytes: usize,
    ) -> DistributedResult<Option<KvStreamMessage>> {
        match self.read_raw_frame(max_bytes).await? {
            Some(raw) => Ok(Some(decode_kv_stream_message(&raw)?)),
            None => Ok(None),
        }
    }
}

/// Validate bounds on an incoming or outgoing [`PrefillJobRequest`].
pub fn validate_prefill_request(req: &PrefillJobRequest) -> DistributedResult<()> {
    if req.request_id.is_empty() || req.request_id.len() > MAX_PREFILL_ID_BYTES {
        return Err(DistributedError::Protocol(format!(
            "disaggregated request_id length {} out of bounds (1..={MAX_PREFILL_ID_BYTES})",
            req.request_id.len()
        )));
    }
    if req.model_id.is_empty() || req.model_id.len() > MAX_PREFILL_ID_BYTES {
        return Err(DistributedError::Protocol(format!(
            "disaggregated model_id length {} out of bounds (1..={MAX_PREFILL_ID_BYTES})",
            req.model_id.len()
        )));
    }
    if req.token_ids.is_empty() || req.token_ids.len() > MAX_PREFILL_TOKENS {
        return Err(DistributedError::Protocol(format!(
            "disaggregated token_ids length {} out of bounds (1..={MAX_PREFILL_TOKENS})",
            req.token_ids.len()
        )));
    }
    if let KvWireCodec::SymmetricInt8 { group_size: 0 } = req.preferred_codec {
        return Err(DistributedError::Protocol(
            "disaggregated SymmetricInt8 group_size must be non-zero".into(),
        ));
    }
    if let Some(cfg) = req.sparse_warmup
        && cfg.block_size == 0
    {
        return Err(DistributedError::Protocol(
            "disaggregated sparse_warmup block_size must be non-zero".into(),
        ));
    }
    Ok(())
}

/// Validate bounds on a [`KvStreamHeader`] received from a prefill worker.
pub fn validate_stream_header(header: &KvStreamHeader) -> DistributedResult<()> {
    if header.request_id.len() > MAX_PREFILL_ID_BYTES
        || header.model_id.len() > MAX_PREFILL_ID_BYTES
    {
        return Err(DistributedError::Protocol(
            "disaggregated header identifier exceeds maximum length".into(),
        ));
    }
    if header.num_layers > MAX_KV_LAYERS {
        return Err(DistributedError::Protocol(format!(
            "disaggregated header num_layers {} exceeds limit {MAX_KV_LAYERS}",
            header.num_layers
        )));
    }
    Ok(())
}

/// Sink passed to a prefill handler to stream layer KV/recurrent state
/// incrementally to the connected decode worker.
pub struct KvStreamWriter {
    stream: DisaggStream,
}

impl KvStreamWriter {
    /// Whether this connection is protected by Noise `NNpsk0` AEAD encryption.
    pub fn is_encrypted(&self) -> bool {
        self.stream.is_encrypted()
    }

    /// Send the stream header (must be called exactly once before chunks).
    pub async fn send_header(&mut self, header: &KvStreamHeader) -> DistributedResult<()> {
        self.stream.write_stream_header(header).await
    }

    /// Stream one KV layer chunk as soon as that layer's prefill completes.
    pub async fn send_kv_layer(&mut self, chunk: KvLayerChunk) -> DistributedResult<()> {
        self.stream.write_kv_layer(&chunk).await
    }

    /// Stream one borrowed KV layer chunk via vectored slices without moving or copying it.
    pub async fn send_kv_layer_ref(&mut self, chunk: &KvLayerChunk) -> DistributedResult<()> {
        self.stream.write_kv_layer(chunk).await
    }

    /// Stream one hybrid recurrent-state layer chunk (GDN / Mamba2).
    pub async fn send_recurrent_state(
        &mut self,
        chunk: RecurrentStateChunk,
    ) -> DistributedResult<()> {
        self.stream.write_recurrent_state(&chunk).await
    }

    /// Stream one layer's sparse tail warm-up blocks and optional compressed
    /// indexer keys.
    pub async fn send_sparse_warmup(&mut self, chunk: SparseWarmupChunk) -> DistributedResult<()> {
        self.stream.write_sparse_warmup(&chunk).await
    }

    /// Mark the end of prefill streaming.
    pub async fn send_done(&mut self, done: KvStreamDone) -> DistributedResult<()> {
        self.stream.write_done(&done).await
    }

    /// Report a structured error to the decode worker.
    pub async fn send_error(
        &mut self,
        code: u16,
        message: impl Into<String>,
    ) -> DistributedResult<()> {
        self.stream
            .write_error(&KvStreamError {
                code,
                message: message.into(),
            })
            .await
    }
}

/// Async prefill-side TCP server accepting [`PrefillJobRequest`]s from decode
/// workers and streaming layer KV caches back with `TCP_NODELAY` and Noise
/// `NNpsk0_25519_AESGCM_SHA256` authenticated encryption.
pub struct DisaggregatedPrefillServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    psk: Option<[u8; 32]>,
    wire_tag: WireCompatibilityTag,
}

impl DisaggregatedPrefillServer {
    /// Bind on `addr` (pass port `0` for an OS-assigned ephemeral port).
    ///
    /// Automatically keys Noise `NNpsk0` AEAD encryption from
    /// `PMETAL_CLUSTER_SECRET` or `~/.pmetal/cluster_secret` when present.
    /// Refuses non-loopback binds without a secret unless
    /// `PMETAL_ALLOW_INSECURE_DISAGG=1` is explicitly set.
    pub async fn bind(addr: SocketAddr) -> DistributedResult<Self> {
        let secret = resolve_default_secret();
        Self::bind_with_auth(addr, secret).await
    }

    /// Bind on `addr` with an explicit optional shared secret used to derive
    /// the Noise `NNpsk0` pre-shared key (never transmitted in plaintext).
    pub async fn bind_with_auth(
        addr: SocketAddr,
        auth_token: Option<String>,
    ) -> DistributedResult<Self> {
        let auth_token = auth_token.filter(|s| !s.trim().is_empty());
        if !addr.ip().is_loopback() && auth_token.is_none() {
            if !allow_insecure_disagg() {
                return Err(DistributedError::Config(format!(
                    "refusing to bind DisaggregatedPrefillServer on non-loopback address {addr} \
                     without a cluster secret; set {CLUSTER_SECRET_ENV} (or ~/.pmetal/cluster_secret) \
                     for Noise NNpsk0 AEAD encryption, or set {ALLOW_INSECURE_DISAGG_ENV}=1 to \
                     explicitly allow plaintext TCP"
                )));
            }
            tracing::warn!(
                %addr,
                "DisaggregatedPrefillServer binding non-loopback address in PLAINTEXT mode \
                 ({ALLOW_INSECURE_DISAGG_ENV}=1): anyone on the network can read or forge KV streams"
            );
        }
        let socket = if addr.is_ipv4() {
            tokio::net::TcpSocket::new_v4()?
        } else {
            tokio::net::TcpSocket::new_v6()?
        };
        let _ = socket.set_reuseaddr(true);
        let _ = socket.set_send_buffer_size(4 * 1024 * 1024);
        let _ = socket.set_recv_buffer_size(4 * 1024 * 1024);
        socket.bind(addr)?;
        let listener = socket.listen(128)?;
        let local_addr = listener.local_addr()?;
        Ok(Self {
            listener,
            local_addr,
            psk: auth_token.as_deref().map(derive_disagg_psk),
            wire_tag: default_disagg_wire_tag(),
        })
    }

    /// Override the [`WireCompatibilityTag`] enforced during the connection
    /// handshake.
    pub fn with_wire_tag(mut self, wire_tag: WireCompatibilityTag) -> Self {
        self.wire_tag = wire_tag;
        self
    }

    /// Whether incoming connections require Noise `NNpsk0` AEAD authentication.
    pub fn is_encrypted(&self) -> bool {
        self.psk.is_some()
    }

    /// Socket address this prefill server is listening on.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Accept and handle a single prefill request (useful in tests or
    /// single-request harnesses).
    pub async fn accept_one<F, Fut>(&self, handler: Arc<F>) -> DistributedResult<()>
    where
        F: Fn(PrefillJobRequest, KvStreamWriter) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = DistributedResult<()>> + Send + 'static,
    {
        let (stream, _peer) = self.listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let mut disagg = DisaggStream::server_handshake(stream, self.psk, &self.wire_tag).await?;
        let Some(req) = disagg
            .read_prefill_request(MAX_PREFILL_REQUEST_BYTES)
            .await?
        else {
            return Ok(());
        };
        validate_prefill_request(&req)?;
        let writer = KvStreamWriter { stream: disagg };
        handler(req, writer).await
    }

    /// Continuously accept prefill requests, spawning one bounded async task per
    /// decode connection (capped at `MAX_CONCURRENT_PREFILL_CONNECTIONS`).
    pub async fn serve<F, Fut>(self, handler: Arc<F>) -> DistributedResult<()>
    where
        F: Fn(PrefillJobRequest, KvStreamWriter) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = DistributedResult<()>> + Send + 'static,
    {
        let limiter = Arc::new(tokio::sync::Semaphore::new(
            MAX_CONCURRENT_PREFILL_CONNECTIONS,
        ));
        let psk = self.psk;
        let wire_tag = self.wire_tag;
        loop {
            let permit =
                limiter.clone().acquire_owned().await.map_err(|_| {
                    DistributedError::Protocol("prefill server limiter closed".into())
                })?;
            let (stream, peer) = self.listener.accept().await?;
            let _ = stream.set_nodelay(true);
            let h = Arc::clone(&handler);
            let tag = wire_tag.clone();
            tokio::spawn(async move {
                let _permit = permit;
                let mut disagg = match DisaggStream::server_handshake(stream, psk, &tag).await {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!(%peer, "disaggregated prefill rejected peer handshake: {e}");
                        return;
                    }
                };
                match disagg.read_prefill_request(MAX_PREFILL_REQUEST_BYTES).await {
                    Ok(Some(req)) => {
                        if let Err(e) = validate_prefill_request(&req) {
                            tracing::warn!(%peer, "disaggregated prefill rejected invalid request: {e}");
                            return;
                        }
                        let writer = KvStreamWriter { stream: disagg };
                        if let Err(e) = h(req, writer).await {
                            tracing::warn!(%peer, "disaggregated prefill handler error: {e}");
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        tracing::warn!(%peer, "disaggregated prefill bad request: {e}");
                    }
                }
            });
        }
    }
}

/// Active decode-side KV stream connected to a remote prefill worker.
pub struct DisaggregatedKvStream {
    pub header: KvStreamHeader,
    stream: DisaggStream,
}

impl DisaggregatedKvStream {
    /// Whether this stream is protected by Noise `NNpsk0` AEAD encryption.
    pub fn is_encrypted(&self) -> bool {
        self.stream.is_encrypted()
    }

    /// Receive the next layer chunk or terminal message (`Done` / `Error`).
    pub async fn next_message(&mut self) -> DistributedResult<Option<KvStreamMessage>> {
        self.stream.read_kv_message(MAX_KV_FRAME_BYTES).await
    }
}

/// Decode-side client that dispatches a [`PrefillJobRequest`] to a prefill
/// worker and receives the pipelined layer-by-layer KV stream.
pub struct DisaggregatedDecodeClient;

impl DisaggregatedDecodeClient {
    /// Connect to `prefill_addr`, send `request`, and read the [`KvStreamHeader`].
    ///
    /// Uses `PMETAL_CLUSTER_SECRET` or `~/.pmetal/cluster_secret` when present.
    pub async fn request_prefill(
        prefill_addr: SocketAddr,
        request: &PrefillJobRequest,
    ) -> DistributedResult<DisaggregatedKvStream> {
        let secret = resolve_default_secret();
        Self::request_prefill_with_auth(prefill_addr, request, secret.as_deref()).await
    }

    /// Connect to `prefill_addr` with an explicit optional shared secret (used
    /// as the Noise `NNpsk0` PSK, never sent in plaintext).
    pub async fn request_prefill_with_auth(
        prefill_addr: SocketAddr,
        request: &PrefillJobRequest,
        auth_token: Option<&str>,
    ) -> DistributedResult<DisaggregatedKvStream> {
        Self::request_prefill_with_options(
            prefill_addr,
            request,
            auth_token,
            default_disagg_wire_tag(),
        )
        .await
    }

    /// Connect to `prefill_addr` with an explicit shared secret and
    /// [`WireCompatibilityTag`].
    pub async fn request_prefill_with_options(
        prefill_addr: SocketAddr,
        request: &PrefillJobRequest,
        auth_token: Option<&str>,
        wire_tag: WireCompatibilityTag,
    ) -> DistributedResult<DisaggregatedKvStream> {
        validate_prefill_request(request)?;
        let auth_token = auth_token.filter(|s| !s.trim().is_empty());
        if !prefill_addr.ip().is_loopback() && auth_token.is_none() && !allow_insecure_disagg() {
            return Err(DistributedError::Config(format!(
                "refusing unauthenticated disaggregated prefill connection to non-loopback \
                 {prefill_addr}; set {CLUSTER_SECRET_ENV} or {ALLOW_INSECURE_DISAGG_ENV}=1"
            )));
        }
        let socket = if prefill_addr.is_ipv4() {
            tokio::net::TcpSocket::new_v4()?
        } else {
            tokio::net::TcpSocket::new_v6()?
        };
        let _ = socket.set_send_buffer_size(4 * 1024 * 1024);
        let _ = socket.set_recv_buffer_size(4 * 1024 * 1024);
        let stream = tokio::time::timeout(DISAGG_HANDSHAKE_TIMEOUT, socket.connect(prefill_addr))
            .await
            .map_err(|_| {
                DistributedError::ConnectionTimeout(prefill_addr, DISAGG_HANDSHAKE_TIMEOUT)
            })??;
        let _ = stream.set_nodelay(true);
        let psk = auth_token.map(derive_disagg_psk);
        let mut disagg = DisaggStream::client_handshake(stream, psk, &wire_tag).await?;
        disagg.write_prefill_request(request).await?;
        let header = disagg
            .read_stream_header(MAX_KV_HEADER_BYTES)
            .await?
            .ok_or_else(|| {
                DistributedError::Protocol("prefill worker closed connection before header".into())
            })?;
        validate_stream_header(&header)?;
        Ok(DisaggregatedKvStream {
            header,
            stream: disagg,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_int8_roundtrip_accuracy_and_compression() {
        let src: Vec<f32> = (0..1024)
            .map(|i| ((i as f32 * 0.037).sin()) * 3.5)
            .collect();
        let group_size = 64;
        let (q, scales) = quantize_symmetric_i8(&src, group_size);
        let recon = dequantize_symmetric_i8(&q, &scales, group_size);

        // Relative L2 error well under 0.5% for 8-bit group quantization.
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for (&a, &b) in src.iter().zip(recon.iter()) {
            let d = (a - b) as f64;
            err_sq += d * d;
            ref_sq += (a as f64) * (a as f64);
        }
        let rel_l2 = (err_sq / ref_sq).sqrt();
        assert!(rel_l2 < 0.005, "rel_l2 = {rel_l2}");

        // Compare wire footprint against FP16 (2 bytes/elem):
        // 1 byte/elem + 4 bytes/64 elems = 1.0625 bytes/elem (~1.88x smaller).
        let fp16_bytes = src.len() * 2;
        let q8_bytes = q.len() + scales.len() * 4;
        assert!(
            (fp16_bytes as f64 / q8_bytes as f64) > 1.85,
            "expected >1.85x compression vs fp16, got {:.2}x",
            fp16_bytes as f64 / q8_bytes as f64
        );
    }

    #[tokio::test]
    async fn disaggregated_kv_and_hybrid_state_stream_end_to_end() {
        let server = DisaggregatedPrefillServer::bind("127.0.0.1:0".parse().unwrap())
            .await
            .unwrap();
        let addr = server.local_addr();

        let keys_src: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.02).collect();
        let vals_src: Vec<f32> = (0..256).map(|i| (i as f32 * 0.1).cos()).collect();
        let (q_keys, k_scales) = quantize_symmetric_i8(&keys_src, 64);
        let (q_vals, v_scales) = quantize_symmetric_i8(&vals_src, 64);

        let qk_clone = q_keys.clone();
        let qv_clone = q_vals.clone();
        let ks_clone = k_scales.clone();
        let vs_clone = v_scales.clone();

        let handler = Arc::new(move |req: PrefillJobRequest, mut writer: KvStreamWriter| {
            let qk = qk_clone.clone();
            let qv = qv_clone.clone();
            let ks = ks_clone.clone();
            let vs = vs_clone.clone();
            async move {
                writer
                    .send_header(&KvStreamHeader {
                        request_id: req.request_id.clone(),
                        model_id: req.model_id.clone(),
                        num_layers: 2,
                        dtype: KvDtype::Bf16,
                        codec: req.preferred_codec,
                        layout: KvLayout::StandardKv,
                        start_pos: req.start_pos,
                    })
                    .await?;
                writer
                    .send_kv_layer(KvLayerChunk {
                        layer_idx: 0,
                        num_tokens: req.token_ids.len() as u32,
                        n_kv_heads: 4,
                        head_dim: 64,
                        keys: qk,
                        values: qv,
                        k_scales: ks,
                        v_scales: vs,
                    })
                    .await?;
                // Layer 1 is a Qwen3.5 GDN / Mamba2 recurrent state layer.
                writer
                    .send_recurrent_state(RecurrentStateChunk {
                        layer_idx: 1,
                        tensors: vec![StateTensorBlob {
                            name: "gdn_state".to_owned(),
                            dtype: KvDtype::F32,
                            shape: vec![1, 4, 16, 16],
                            data: vec![42u8; 64],
                        }],
                    })
                    .await?;
                writer
                    .send_done(KvStreamDone {
                        total_tokens: req.token_ids.len() as u32,
                        prefill_duration_us: 1_250,
                    })
                    .await?;
                Ok(())
            }
        });

        let server_task = tokio::spawn(async move { server.accept_one(handler).await });

        let req = PrefillJobRequest {
            request_id: "req-42".to_owned(),
            model_id: "Qwen/Qwen3.5-35B-A3B".to_owned(),
            token_ids: vec![1, 2, 3, 4],
            start_pos: 0,
            preferred_codec: KvWireCodec::SymmetricInt8 { group_size: 64 },
            sparse_warmup: None,
        };
        let mut kv_stream = DisaggregatedDecodeClient::request_prefill(addr, &req)
            .await
            .unwrap();
        assert_eq!(kv_stream.header.request_id, "req-42");
        assert_eq!(kv_stream.header.num_layers, 2);

        let msg0 = kv_stream.next_message().await.unwrap().unwrap();
        match msg0 {
            KvStreamMessage::KvLayer(chunk) => {
                assert_eq!(chunk.layer_idx, 0);
                assert_eq!(chunk.keys, q_keys);
                assert_eq!(chunk.values, q_vals);
                assert_eq!(chunk.k_scales, k_scales);
                assert_eq!(chunk.v_scales, v_scales);
            }
            other => panic!("expected KvLayer, got {other:?}"),
        }

        let msg1 = kv_stream.next_message().await.unwrap().unwrap();
        match msg1 {
            KvStreamMessage::RecurrentState(rec) => {
                assert_eq!(rec.layer_idx, 1);
                assert_eq!(rec.tensors[0].name, "gdn_state");
                assert_eq!(rec.tensors[0].data.len(), 64);
            }
            other => panic!("expected RecurrentState, got {other:?}"),
        }

        let msg2 = kv_stream.next_message().await.unwrap().unwrap();
        assert_eq!(
            msg2,
            KvStreamMessage::Done(KvStreamDone {
                total_tokens: 4,
                prefill_duration_us: 1_250
            })
        );

        server_task.await.unwrap().unwrap();
    }

    #[test]
    fn tail_warmup_selector_enforces_window_recency_pinning_and_cap() {
        let mut sel = TailWarmupSelector::new(100, 20, 8); // window [112, 120)
        assert_eq!(sel.window_start(), 112);

        // Pre-window selection must be ignored.
        sel.record_selection(0, 111, &[1, 2]);
        // Window selections with overlapping blocks update max token_pos.
        sel.record_selection(0, 112, &[3, 4]);
        sel.record_selection(0, 115, &[5, 6]);
        sel.record_selection(0, 119, &[3, 7]);

        // Pin block 0 (sink), cap at 4 -> [0, 3, 7, 6] sorted ascending -> [0, 3, 6, 7].
        // (3 was last selected at 119, 7 at 119, 6 at 115, 5 at 115, 4 at 112).
        let picked = sel.select_blocks(0, 4, &[0]);
        assert_eq!(picked, vec![0, 3, 6, 7]);
    }

    #[tokio::test]
    async fn disaggregated_sparse_tail_warmup_stream_end_to_end() {
        let server = DisaggregatedPrefillServer::bind("127.0.0.1:0".parse().unwrap())
            .await
            .unwrap();
        let addr = server.local_addr();

        let (n_kv_heads, total_tokens, head_dim, block_size) = (2u32, 64u32, 16u32, 8u32);
        let elems = (n_kv_heads * total_tokens * head_dim) as usize;
        let full_k: Vec<f32> = (0..elems)
            .map(|i| ((i as f32) * 0.031).sin() * 2.5)
            .collect();
        let full_v: Vec<f32> = (0..elems)
            .map(|i| ((i as f32) * 0.047).cos() * 2.0)
            .collect();

        let fk_srv = full_k.clone();
        let fv_srv = full_v.clone();
        let handler = Arc::new(move |req: PrefillJobRequest, mut writer: KvStreamWriter| {
            let fk = fk_srv.clone();
            let fv = fv_srv.clone();
            async move {
                let cfg = req.sparse_warmup.expect("sparse_warmup config");
                let mut selector = TailWarmupSelector::new(
                    req.start_pos,
                    req.token_ids.len() as u32,
                    cfg.tail_tokens,
                );
                selector.record_selection(0, 60, &[1, 5]);
                selector.record_selection(0, 63, &[2, 5, 7]);
                let selected = selector.select_blocks(0, cfg.max_blocks_per_layer as usize, &[0]);

                let idx_blob = cfg.include_indexer_keys.then(|| StateTensorBlob {
                    name: "indexer_keys_l0".to_owned(),
                    dtype: KvDtype::Bf16,
                    shape: vec![1, 8, 16],
                    data: vec![7u8; 256],
                });
                let chunk = pack_sparse_warmup_blocks(
                    0,
                    cfg.block_size,
                    total_tokens,
                    n_kv_heads,
                    head_dim,
                    &selected,
                    &fk,
                    &fv,
                    req.preferred_codec,
                    idx_blob,
                )?;
                writer
                    .send_header(&KvStreamHeader {
                        request_id: req.request_id.clone(),
                        model_id: req.model_id.clone(),
                        num_layers: 1,
                        dtype: KvDtype::F32,
                        codec: req.preferred_codec,
                        layout: KvLayout::SparseBlockWarmup {
                            block_size: cfg.block_size,
                        },
                        start_pos: req.start_pos,
                    })
                    .await?;
                writer.send_sparse_warmup(chunk).await?;
                writer
                    .send_done(KvStreamDone {
                        total_tokens,
                        prefill_duration_us: 420,
                    })
                    .await?;
                Ok(())
            }
        });

        let server_task = tokio::spawn(async move { server.accept_one(handler).await });

        let codec = KvWireCodec::SymmetricInt8 { group_size: 32 };
        let req = PrefillJobRequest {
            request_id: "req-warmup".to_owned(),
            model_id: "Qwen/Qwen3.8-Flash-Next".to_owned(),
            token_ids: (0..total_tokens).collect(),
            start_pos: 0,
            preferred_codec: codec,
            sparse_warmup: Some(SparseWarmupConfig {
                tail_tokens: 8,
                max_blocks_per_layer: 4,
                block_size,
                include_indexer_keys: true,
            }),
        };
        let mut kv_stream = DisaggregatedDecodeClient::request_prefill(addr, &req)
            .await
            .unwrap();
        assert_eq!(
            kv_stream.header.layout,
            KvLayout::SparseBlockWarmup { block_size }
        );

        let chunk = match kv_stream.next_message().await.unwrap().unwrap() {
            KvStreamMessage::SparseWarmup(c) => c,
            other => panic!("expected SparseWarmup, got {other:?}"),
        };
        assert_eq!(chunk.block_ids, vec![0, 2, 5, 7]);
        assert!(chunk.compressed_index_keys.is_some());
        // Selected 4 of 8 blocks under INT8 quantization -> substantially smaller than raw full f32 KV.
        let full_raw_bytes = elems * 4 * 2;
        let wire_bytes = chunk.keys.len()
            + chunk.values.len()
            + (chunk.k_scales.len() + chunk.v_scales.len()) * 4;
        assert!(
            wire_bytes * 4 < full_raw_bytes,
            "expected >4x wire reduction (got wire={wire_bytes}, full_raw={full_raw_bytes})"
        );

        let unpacked = unpack_sparse_warmup_blocks(&chunk, codec).unwrap();
        assert_eq!(unpacked.len(), 4);

        // Verify < 0.5% relative L2 reconstruction error on every selected block.
        for (blk_id, k_rec, v_rec) in unpacked {
            let mut err_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            let t_start = blk_id as usize * block_size as usize;
            for h in 0..n_kv_heads as usize {
                for dt in 0..block_size as usize {
                    for d in 0..head_dim as usize {
                        let ref_off =
                            (h * total_tokens as usize + t_start + dt) * head_dim as usize + d;
                        let rec_off = (h * block_size as usize + dt) * head_dim as usize + d;
                        let dk = (full_k[ref_off] - k_rec[rec_off]) as f64;
                        let dv = (full_v[ref_off] - v_rec[rec_off]) as f64;
                        err_sq += dk * dk + dv * dv;
                        ref_sq +=
                            (full_k[ref_off] as f64).powi(2) + (full_v[ref_off] as f64).powi(2);
                    }
                }
            }
            let rel_l2 = (err_sq / ref_sq).sqrt();
            assert!(rel_l2 < 0.005, "block {blk_id} rel_l2={rel_l2}");
        }

        assert!(matches!(
            kv_stream.next_message().await.unwrap().unwrap(),
            KvStreamMessage::Done(_)
        ));
        server_task.await.unwrap().unwrap();
    }

    #[test]
    fn unpack_sparse_warmup_rejects_malformed_dimensions_and_scales() {
        let base_chunk = SparseWarmupChunk {
            layer_idx: 0,
            block_size: 4,
            total_tokens: 4,
            n_kv_heads: 1,
            head_dim: 8,
            block_ids: vec![0],
            keys: vec![0u8; 32],
            values: vec![0u8; 32],
            k_scales: vec![1.0],
            v_scales: vec![1.0],
            compressed_index_keys: None,
        };

        // Zero dimension rejected.
        let mut zero_dim = base_chunk.clone();
        zero_dim.block_size = 0;
        assert!(unpack_sparse_warmup_blocks(&zero_dim, KvWireCodec::Raw).is_err());

        // Overflowing dimension product rejected cleanly instead of panicking or wrapping.
        let mut overflow = base_chunk.clone();
        overflow.block_size = u32::MAX;
        overflow.n_kv_heads = u32::MAX;
        overflow.head_dim = u32::MAX;
        assert!(unpack_sparse_warmup_blocks(&overflow, KvWireCodec::Raw).is_err());

        // Truncated/mismatched INT8 scale vector rejected.
        let mut bad_scales = base_chunk;
        bad_scales.k_scales.clear();
        assert!(
            unpack_sparse_warmup_blocks(&bad_scales, KvWireCodec::SymmetricInt8 { group_size: 32 })
                .is_err()
        );
    }

    #[tokio::test]
    async fn disaggregated_server_serve_rejects_bad_auth_and_accepts_valid_auth() {
        let server = DisaggregatedPrefillServer::bind_with_auth(
            "127.0.0.1:0".parse().unwrap(),
            Some("secret-token".to_owned()),
        )
        .await
        .unwrap();
        let addr = server.local_addr();

        let handler = Arc::new(
            |req: PrefillJobRequest, mut writer: KvStreamWriter| async move {
                writer
                    .send_header(&KvStreamHeader {
                        request_id: req.request_id,
                        model_id: req.model_id,
                        num_layers: 1,
                        dtype: KvDtype::F32,
                        codec: req.preferred_codec,
                        layout: KvLayout::StandardKv,
                        start_pos: req.start_pos,
                    })
                    .await?;
                writer
                    .send_done(KvStreamDone {
                        total_tokens: req.token_ids.len() as u32,
                        prefill_duration_us: 10,
                    })
                    .await?;
                Ok(())
            },
        );

        let server_task = tokio::spawn(async move { server.serve(handler).await });

        let req = PrefillJobRequest {
            request_id: "req-auth".to_owned(),
            model_id: "test-model".to_owned(),
            token_ids: vec![1, 2, 3],
            start_pos: 0,
            preferred_codec: KvWireCodec::Raw,
            sparse_warmup: None,
        };

        // Wrong token must fail instead of returning a KV stream.
        let bad =
            DisaggregatedDecodeClient::request_prefill_with_auth(addr, &req, Some("wrong")).await;
        assert!(bad.is_err(), "wrong auth token should be rejected");

        // Missing token must also fail.
        let missing = DisaggregatedDecodeClient::request_prefill_with_auth(addr, &req, None).await;
        assert!(missing.is_err(), "missing auth token should be rejected");

        // Matching token succeeds through the same `serve` accept loop over Noise AEAD.
        let mut ok_stream =
            DisaggregatedDecodeClient::request_prefill_with_auth(addr, &req, Some("secret-token"))
                .await
                .unwrap();
        assert!(ok_stream.is_encrypted());
        assert_eq!(ok_stream.header.request_id, "req-auth");
        assert!(matches!(
            ok_stream.next_message().await.unwrap().unwrap(),
            KvStreamMessage::Done(KvStreamDone {
                total_tokens: 3,
                ..
            })
        ));
        server_task.abort();
    }

    #[tokio::test]
    async fn disaggregated_refuses_unauthenticated_non_loopback_bind_and_connect() {
        let bind_err =
            DisaggregatedPrefillServer::bind_with_auth("0.0.0.0:0".parse().unwrap(), None)
                .await
                .err()
                .expect("unauthenticated non-loopback bind must be refused by default");
        assert!(
            matches!(bind_err, DistributedError::Config(_)),
            "expected Config error, got {bind_err:?}"
        );

        let req = PrefillJobRequest {
            request_id: "req-remote".to_owned(),
            model_id: "test-model".to_owned(),
            token_ids: vec![1, 2],
            start_pos: 0,
            preferred_codec: KvWireCodec::Raw,
            sparse_warmup: None,
        };
        let connect_err = DisaggregatedDecodeClient::request_prefill_with_auth(
            "192.0.2.1:9999".parse().unwrap(),
            &req,
            None,
        )
        .await
        .err()
        .expect("unauthenticated non-loopback connect must be refused by default");
        assert!(matches!(connect_err, DistributedError::Config(_)));
    }

    #[tokio::test]
    async fn disaggregated_noise_wire_never_exposes_secret_or_kv_plaintext() {
        let secret = "super-sensitive-cluster-secret-987654";
        let sentinel_model = "SENTINEL_MODEL_PLAINTEXT_MARKER";
        let sentinel_marker = b"SENTINEL_KV_TENSOR_BYTES_CONFIDENTIAL";
        // Repeat marker past 65 KiB to exercise multi-frame Noise AEAD chunking too.
        let sentinel_kv: Vec<u8> = sentinel_marker
            .iter()
            .copied()
            .cycle()
            .take(100_000)
            .collect();

        let server = DisaggregatedPrefillServer::bind_with_auth(
            "127.0.0.1:0".parse().unwrap(),
            Some(secret.to_owned()),
        )
        .await
        .unwrap();
        assert!(server.is_encrypted());
        let server_addr = server.local_addr();

        let kv_clone = sentinel_kv.clone();
        let handler = Arc::new(move |req: PrefillJobRequest, mut writer: KvStreamWriter| {
            let kv = kv_clone.clone();
            async move {
                assert!(writer.is_encrypted());
                writer
                    .send_header(&KvStreamHeader {
                        request_id: req.request_id,
                        model_id: req.model_id,
                        num_layers: 1,
                        dtype: KvDtype::F32,
                        codec: KvWireCodec::Raw,
                        layout: KvLayout::StandardKv,
                        start_pos: 0,
                    })
                    .await?;
                writer
                    .send_kv_layer(KvLayerChunk {
                        layer_idx: 0,
                        num_tokens: 2,
                        n_kv_heads: 1,
                        head_dim: 4,
                        keys: kv.clone(),
                        values: kv,
                        k_scales: Vec::new(),
                        v_scales: Vec::new(),
                    })
                    .await?;
                writer
                    .send_done(KvStreamDone {
                        total_tokens: 2,
                        prefill_duration_us: 1,
                    })
                    .await?;
                Ok(())
            }
        });
        let server_task = tokio::spawn(async move { server.accept_one(handler).await });

        // Transparent TCP tap recording every byte flowing in both directions.
        let tap_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tap_addr = tap_listener.local_addr().unwrap();
        let captured = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
        let captured_tap = Arc::clone(&captured);
        let tap_task = tokio::spawn(async move {
            let (mut client_side, _) = tap_listener.accept().await.unwrap();
            let mut server_side = TcpStream::connect(server_addr).await.unwrap();
            let (mut cr, mut cw) = client_side.split();
            let (mut sr, mut sw) = server_side.split();
            let c1 = Arc::clone(&captured_tap);
            let c2 = Arc::clone(&captured_tap);
            let a = async move {
                let mut buf = [0u8; 4096];
                while let Ok(n) = cr.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    c1.lock().unwrap().extend_from_slice(&buf[..n]);
                    if sw.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                }
            };
            let b = async move {
                let mut buf = [0u8; 4096];
                while let Ok(n) = sr.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    c2.lock().unwrap().extend_from_slice(&buf[..n]);
                    if cw.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                }
            };
            let _ = tokio::join!(a, b);
        });

        let req = PrefillJobRequest {
            request_id: "req-noise-tap".to_owned(),
            model_id: sentinel_model.to_owned(),
            token_ids: vec![10, 20],
            start_pos: 0,
            preferred_codec: KvWireCodec::Raw,
            sparse_warmup: None,
        };
        let mut stream =
            DisaggregatedDecodeClient::request_prefill_with_auth(tap_addr, &req, Some(secret))
                .await
                .unwrap();
        let layer = stream.next_message().await.unwrap().unwrap();
        match layer {
            KvStreamMessage::KvLayer(chunk) => assert_eq!(chunk.keys, sentinel_kv),
            other => panic!("expected KvLayer, got {other:?}"),
        }
        assert!(matches!(
            stream.next_message().await.unwrap().unwrap(),
            KvStreamMessage::Done(_)
        ));
        drop(stream);
        server_task.await.unwrap().unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(1), tap_task).await;

        let wire = captured.lock().unwrap().clone();
        assert!(!wire.is_empty());
        assert!(
            !wire.windows(secret.len()).any(|w| w == secret.as_bytes()),
            "cluster secret appeared in plaintext on TCP wire!"
        );
        assert!(
            !wire
                .windows(sentinel_model.len())
                .any(|w| w == sentinel_model.as_bytes()),
            "model_id appeared in plaintext on Noise-encrypted TCP wire!"
        );
        assert!(
            !wire
                .windows(sentinel_marker.len())
                .any(|w| w == sentinel_marker.as_slice()),
            "KV tensor bytes appeared in plaintext on Noise-encrypted TCP wire!"
        );
    }

    #[tokio::test]
    async fn disaggregated_rejects_mismatched_wire_tag_and_oversized_token_count() {
        let server_tag = WireCompatibilityTag::new("cluster-a", CURRENT_WIRE_VERSION, "build-1");
        let client_tag = WireCompatibilityTag::new("cluster-b", CURRENT_WIRE_VERSION, "build-1");
        let server = DisaggregatedPrefillServer::bind_with_auth(
            "127.0.0.1:0".parse().unwrap(),
            Some("shared-key".to_owned()),
        )
        .await
        .unwrap()
        .with_wire_tag(server_tag);
        let addr = server.local_addr();
        let handler = Arc::new(|_req: PrefillJobRequest, _w: KvStreamWriter| async { Ok(()) });
        let srv = tokio::spawn(async move { server.accept_one(handler).await });

        let req = PrefillJobRequest {
            request_id: "r1".into(),
            model_id: "m1".into(),
            token_ids: vec![1, 2],
            start_pos: 0,
            preferred_codec: KvWireCodec::Raw,
            sparse_warmup: None,
        };
        let err = DisaggregatedDecodeClient::request_prefill_with_options(
            addr,
            &req,
            Some("shared-key"),
            client_tag,
        )
        .await
        .err()
        .expect("mismatched wire_tag must fail handshake");
        assert!(
            matches!(
                err,
                DistributedError::NamespaceMismatch { .. } | DistributedError::ClusterMismatch(_)
            ),
            "unexpected error for wire_tag mismatch: {err:?}"
        );
        let _ = srv.await;

        // Oversized token count rejected before connecting.
        let mut huge = req;
        huge.token_ids = vec![1; MAX_PREFILL_TOKENS + 1];
        assert!(validate_prefill_request(&huge).is_err());
    }

    #[test]
    fn neon_and_batch_int8_quantize_dequantize_match_scalar_reference_across_edge_lengths() {
        for len in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257] {
            let src: Vec<f32> = (0..len)
                .map(|i| ((i as f32) * 0.137 - 1.7).sin() * 4.25)
                .collect();
            let gs = 32usize;
            let mut q_fast = vec![0u8; len];
            let mut s_fast = vec![0.0_f32; len.div_ceil(gs)];
            quantize_symmetric_i8_into(&src, gs, &mut q_fast, &mut s_fast).unwrap();

            // Compare bit-for-bit against scalar reference.
            let mut q_ref = vec![0u8; len];
            let mut s_ref = vec![0.0_f32; len.div_ceil(gs)];
            for (g, (chunk, dst)) in src.chunks(gs).zip(q_ref.chunks_mut(gs)).enumerate() {
                s_ref[g] = quantize_group_scalar_sanitizing(chunk, dst);
            }
            assert_eq!(q_fast, q_ref, "quantized bytes mismatch at len={len}");
            assert_eq!(s_fast, s_ref, "scales mismatch at len={len}");

            let mut out_fast = vec![0.0_f32; len];
            dequantize_symmetric_i8_into(&q_fast, &s_fast, gs, &mut out_fast).unwrap();
            let out_ref: Vec<f32> = q_ref
                .chunks(gs)
                .enumerate()
                .flat_map(|(g, chunk)| {
                    let sc = s_ref[g];
                    chunk.iter().map(move |&b| f32::from(b as i8) * sc)
                })
                .collect();
            assert_eq!(
                out_fast, out_ref,
                "dequantized floats mismatch at len={len}"
            );
        }

        // Non-finite inputs (NaN / ±Inf) are sanitized without corrupting finite lanes.
        let mixed = vec![
            0.0,
            1.0,
            -2.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            3.0,
            -4.0,
            2.0,
        ];
        let (q, scales) = quantize_symmetric_i8(&mixed, 9);
        assert!(scales[0].is_finite() && scales[0] > 0.0);
        assert_eq!(q[3] as i8, 0);
        assert_eq!(q[4] as i8, 127);
        assert_eq!(q[5] as i8, -127);

        // Zero-length / mismatched output slices fail cleanly.
        let mut wrong_q = vec![0u8; 2];
        let mut ok_s = vec![0.0_f32; 1];
        assert!(quantize_symmetric_i8_into(&[1.0, 2.0, 3.0], 8, &mut wrong_q, &mut ok_s).is_err());
        let mut wrong_out = vec![0.0_f32; 1];
        assert!(dequantize_symmetric_i8_into(&[1, 2], &[1.0], 8, &mut wrong_out).is_err());

        // Mismatched scales length (too short or too long) must return Err, not default to 1.0.
        let mut ok_out = vec![0.0_f32; 10];
        assert!(dequantize_symmetric_i8_into(&[1u8; 10], &[2.0], 8, &mut ok_out).is_err());
        assert!(
            dequantize_symmetric_i8_into(&[1u8; 10], &[2.0, 3.0, 4.0], 8, &mut ok_out).is_err()
        );
        assert!(dequantize_symmetric_i8_into(&[1u8; 10], &[2.0, 3.0], 8, &mut ok_out).is_ok());
    }

    #[tokio::test]
    async fn disaggregated_parallel_aead_large_kv_roundtrip() {
        let server = DisaggregatedPrefillServer::bind_with_auth(
            "127.0.0.1:0".parse().unwrap(),
            Some("parallel-aead-secret".to_owned()),
        )
        .await
        .unwrap();
        let addr = server.local_addr();

        // > 20 Noise frames (~1.5 MiB) to exercise multi-core rayon seal/open batches.
        let payload_len = 1_500_000usize;
        let expected_keys: Vec<u8> = (0..payload_len)
            .map(|i| (i.wrapping_mul(131) ^ (i >> 7)) as u8)
            .collect();
        let expected_values: Vec<u8> = (0..payload_len)
            .map(|i| (i.wrapping_mul(73) ^ (i >> 5)) as u8)
            .collect();
        let srv_keys = expected_keys.clone();
        let srv_values = expected_values.clone();

        let srv_task = tokio::spawn(async move {
            let handler = Arc::new(move |req: PrefillJobRequest, mut writer: KvStreamWriter| {
                let k = srv_keys.clone();
                let v = srv_values.clone();
                async move {
                    writer
                        .send_header(&KvStreamHeader {
                            request_id: req.request_id,
                            model_id: req.model_id,
                            num_layers: 1,
                            start_pos: 0,
                            dtype: KvDtype::F16,
                            codec: KvWireCodec::Raw,
                            layout: KvLayout::StandardKv,
                        })
                        .await?;
                    let chunk = KvLayerChunk {
                        layer_idx: 0,
                        num_tokens: 64,
                        n_kv_heads: 4,
                        head_dim: 128,
                        keys: k,
                        values: v,
                        k_scales: Vec::new(),
                        v_scales: Vec::new(),
                    };
                    writer.send_kv_layer_ref(&chunk).await?;
                    writer
                        .send_done(KvStreamDone {
                            total_tokens: 64,
                            prefill_duration_us: 1000,
                        })
                        .await?;
                    Ok(())
                }
            });
            server.accept_one(handler).await.unwrap();
        });

        let req = PrefillJobRequest {
            request_id: "par-aead".into(),
            model_id: "test-model".into(),
            token_ids: vec![1, 2, 3],
            start_pos: 0,
            preferred_codec: KvWireCodec::Raw,
            sparse_warmup: None,
        };
        let mut stream = DisaggregatedDecodeClient::request_prefill_with_auth(
            addr,
            &req,
            Some("parallel-aead-secret"),
        )
        .await
        .unwrap();
        assert!(stream.is_encrypted());
        match stream.next_message().await.unwrap().unwrap() {
            KvStreamMessage::KvLayer(chunk) => {
                assert_eq!(chunk.keys, expected_keys);
                assert_eq!(chunk.values, expected_values);
            }
            other => panic!("expected KvLayer, got {other:?}"),
        }
        assert!(matches!(
            stream.next_message().await.unwrap().unwrap(),
            KvStreamMessage::Done(_)
        ));
        srv_task.await.unwrap();
    }

    #[tokio::test]
    async fn disaggregated_vectored_kv_error_and_borrowed_layer_roundtrip() {
        let server = DisaggregatedPrefillServer::bind_with_auth(
            "127.0.0.1:0".parse().unwrap(),
            Some("vectored-secret".to_owned()),
        )
        .await
        .unwrap();
        let addr = server.local_addr();

        let big_keys: Vec<u8> = (0..140_000).map(|i| (i % 251) as u8).collect();
        let big_vals: Vec<u8> = (0..140_000).map(|i| ((i * 7) % 251) as u8).collect();
        let expected_keys = big_keys.clone();
        let expected_vals = big_vals.clone();

        let handler = Arc::new(move |req: PrefillJobRequest, mut writer: KvStreamWriter| {
            let k = big_keys.clone();
            let v = big_vals.clone();
            async move {
                writer
                    .send_header(&KvStreamHeader {
                        request_id: req.request_id,
                        model_id: req.model_id,
                        num_layers: 1,
                        dtype: KvDtype::Bf16,
                        codec: KvWireCodec::SymmetricInt8 { group_size: 64 },
                        layout: KvLayout::MlaLatent,
                        start_pos: 4,
                    })
                    .await?;
                let chunk = KvLayerChunk {
                    layer_idx: 0,
                    num_tokens: 16,
                    n_kv_heads: 4,
                    head_dim: 64,
                    keys: k,
                    values: v,
                    k_scales: vec![0.25, 0.5],
                    v_scales: vec![0.75, 1.0],
                };
                writer.send_kv_layer_ref(&chunk).await?;
                writer.send_error(499, "client cancelled").await?;
                Ok(())
            }
        });
        let srv = tokio::spawn(async move { server.accept_one(handler).await });

        let req = PrefillJobRequest {
            request_id: "vec-req".into(),
            model_id: "deepseek-v3".into(),
            token_ids: vec![11, 22, 33],
            start_pos: 4,
            preferred_codec: KvWireCodec::SymmetricInt8 { group_size: 64 },
            sparse_warmup: None,
        };
        let mut stream = DisaggregatedDecodeClient::request_prefill_with_auth(
            addr,
            &req,
            Some("vectored-secret"),
        )
        .await
        .unwrap();
        assert!(stream.is_encrypted());
        assert_eq!(stream.header.layout, KvLayout::MlaLatent);

        match stream.next_message().await.unwrap().unwrap() {
            KvStreamMessage::KvLayer(got) => {
                assert_eq!(got.keys, expected_keys);
                assert_eq!(got.values, expected_vals);
                assert_eq!(got.k_scales, vec![0.25, 0.5]);
                assert_eq!(got.v_scales, vec![0.75, 1.0]);
            }
            other => panic!("expected KvLayer, got {other:?}"),
        }
        assert_eq!(
            stream.next_message().await.unwrap().unwrap(),
            KvStreamMessage::Error(KvStreamError {
                code: 499,
                message: "client cancelled".into(),
            })
        );
        srv.await.unwrap().unwrap();

        // Corrupt message tag rejected cleanly by direct binary decoder.
        assert!(decode_kv_stream_message(&[0xFF, 0, 0, 0]).is_err());
    }

    #[test]
    fn decode_kv_stream_message_rejects_oversized_recurrent_tensor_count_without_oom() {
        // 12-byte crafted MSG_TAG_RECURRENT_STATE frame claiming u32::MAX tensors.
        let mut crafted = [0u8; 12];
        crafted[0] = MSG_TAG_RECURRENT_STATE;
        crafted[4..8].copy_from_slice(&0u32.to_le_bytes()); // layer_idx = 0
        crafted[8..12].copy_from_slice(&u32::MAX.to_le_bytes()); // num_tensors = u32::MAX
        let err = decode_kv_stream_message(&crafted)
            .expect_err("crafted u32::MAX num_tensors must fail cleanly before allocating");
        assert!(
            matches!(err, DistributedError::Protocol(_)),
            "expected Protocol error, got {err:?}"
        );
        assert!(err.to_string().contains("exceeding max"), "{err}");
    }
}
