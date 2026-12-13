//! Disaggregated Prefill / Decode KV-cache & hybrid recurrent-state streaming.
//!
//! Separating prefill (compute-bound, high-TFLOPS) from decode (memory-bandwidth
//! bound) eliminates prefill-induced inter-token latency spikes on multi-Mac
//! clusters.
//!
//! # Leapfrog Improvements over Uncompressed Msgpack Transfer
//!
//! 1. **Zero-copy binary wire framing** over native async Tokio TCP (`TCP_NODELAY`,
//!    4 MiB socket buffers, strict frame-size ceiling) — zero Python GIL or
//!    msgpack double-copy overhead.
//! 2. **Optional symmetric per-group INT8 wire compression** ([`KvWireCodec::SymmetricInt8`])
//!    cutting KV transfer traffic in half across Ethernet/Thunderbolt links with
//!    sub-0.5% relative error.
//! 3. **First-class MLA Latent & Hybrid Recurrent State transfer**:
//!    - [`KvLayout::MlaLatent`] streams compressed `c_KV` latents (DeepSeek V3 /
//!      Kimi K2) instead of expanded K/V heads — **8–16× less wire traffic**.
//!    - [`RecurrentStateChunk`] streams arbitrary layer state blobs (Qwen3.5 GDN
//!      linear-attention states, Mamba2 conv/SSM caches) in the same pipelined
//!      stream as attention KV chunks.

use crate::error::{DistributedError, DistributedResult};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// Hard ceiling on a single disaggregated wire frame (256 MiB) to guard
/// against malformed length prefixes exhausting host memory.
pub const MAX_KV_FRAME_BYTES: usize = 256 * 1024 * 1024;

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
/// scale per `group_size` elements. Non-finite inputs (`NaN` / `±Inf`) are
/// sanitized so a single bad element cannot corrupt an entire group's scale.
pub fn quantize_symmetric_i8(src: &[f32], group_size: usize) -> (Vec<u8>, Vec<f32>) {
    let gs = group_size.max(1);
    let mut quantized = Vec::with_capacity(src.len());
    let mut scales = Vec::with_capacity(src.len().div_ceil(gs));

    for chunk in src.chunks(gs) {
        let max_abs = chunk
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let inv_scale = 1.0 / scale;
        scales.push(scale);
        for &v in chunk {
            let q = if v.is_nan() {
                0i8
            } else if v.is_infinite() {
                if v.is_sign_positive() { 127i8 } else { -127i8 }
            } else {
                (v * inv_scale).round().clamp(-127.0, 127.0) as i8
            };
            quantized.push(q as u8);
        }
    }

    (quantized, scales)
}

/// Dequantize a symmetric per-group INT8 buffer produced by [`quantize_symmetric_i8`].
pub fn dequantize_symmetric_i8(quantized: &[u8], scales: &[f32], group_size: usize) -> Vec<f32> {
    let gs = group_size.max(1);
    let mut out = Vec::with_capacity(quantized.len());
    for (g, chunk) in quantized.chunks(gs).enumerate() {
        let scale = scales.get(g).copied().unwrap_or(1.0);
        for &b in chunk {
            out.push((b as i8) as f32 * scale);
        }
    }
    out
}

async fn write_framed<W, T>(writer: &mut W, value: &T) -> DistributedResult<()>
where
    W: AsyncWriteExt + Unpin,
    T: Serialize,
{
    let payload = bitcode::serialize(value)
        .map_err(|e| DistributedError::Protocol(format!("disaggregated encode failed: {e}")))?;
    if payload.len() > MAX_KV_FRAME_BYTES {
        return Err(DistributedError::Protocol(format!(
            "disaggregated frame {} bytes exceeds limit {}",
            payload.len(),
            MAX_KV_FRAME_BYTES
        )));
    }
    let len = payload.len() as u32;
    writer.write_all(&len.to_be_bytes()).await?;
    writer.write_all(&payload).await?;
    writer.flush().await?;
    Ok(())
}

/// Idle read timeout per disaggregated KV frame.
const KV_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
/// Maximum concurrent incoming decode connections on [`DisaggregatedPrefillServer::serve`].
const MAX_CONCURRENT_PREFILL_CONNECTIONS: usize = 64;
/// Incremental read chunk size so untrusted length prefixes cannot trigger an
/// immediate 256 MiB allocation before any payload bytes arrive.
const FRAME_READ_CHUNK_BYTES: usize = 64 * 1024;

async fn read_framed<R, T>(reader: &mut R) -> DistributedResult<Option<T>>
where
    R: AsyncReadExt + Unpin,
    T: for<'de> Deserialize<'de>,
{
    let mut len_buf = [0u8; 4];
    let first = tokio::time::timeout(KV_READ_TIMEOUT, reader.read(&mut len_buf[..1]))
        .await
        .map_err(|_| DistributedError::Protocol("disaggregated frame header timed out".into()))??;
    if first == 0 {
        return Ok(None);
    }
    tokio::time::timeout(KV_READ_TIMEOUT, reader.read_exact(&mut len_buf[1..]))
        .await
        .map_err(|_| DistributedError::Protocol("disaggregated frame header timed out".into()))??;

    let len = u32::from_be_bytes(len_buf) as usize;
    if len > MAX_KV_FRAME_BYTES {
        return Err(DistributedError::Protocol(format!(
            "disaggregated frame {len} bytes exceeds limit {MAX_KV_FRAME_BYTES}"
        )));
    }
    let mut payload = Vec::with_capacity(len.min(FRAME_READ_CHUNK_BYTES));
    let mut remaining = len;
    let mut chunk = [0u8; FRAME_READ_CHUNK_BYTES];
    while remaining > 0 {
        let to_read = remaining.min(chunk.len());
        let n = tokio::time::timeout(KV_READ_TIMEOUT, reader.read(&mut chunk[..to_read]))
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
    let decoded = bitcode::deserialize(&payload)
        .map_err(|e| DistributedError::Protocol(format!("disaggregated decode failed: {e}")))?;
    Ok(Some(decoded))
}

/// Sink passed to a prefill handler to stream layer KV/recurrent state
/// incrementally to the connected decode worker.
pub struct KvStreamWriter {
    stream: TcpStream,
}

impl KvStreamWriter {
    /// Send the stream header (must be called exactly once before chunks).
    pub async fn send_header(&mut self, header: &KvStreamHeader) -> DistributedResult<()> {
        write_framed(&mut self.stream, header).await
    }

    /// Stream one KV layer chunk as soon as that layer's prefill completes.
    pub async fn send_kv_layer(&mut self, chunk: KvLayerChunk) -> DistributedResult<()> {
        write_framed(&mut self.stream, &KvStreamMessage::KvLayer(chunk)).await
    }

    /// Stream one hybrid recurrent-state layer chunk (GDN / Mamba2).
    pub async fn send_recurrent_state(
        &mut self,
        chunk: RecurrentStateChunk,
    ) -> DistributedResult<()> {
        write_framed(&mut self.stream, &KvStreamMessage::RecurrentState(chunk)).await
    }

    /// Stream one layer's sparse tail warm-up blocks and optional compressed
    /// indexer keys.
    pub async fn send_sparse_warmup(&mut self, chunk: SparseWarmupChunk) -> DistributedResult<()> {
        write_framed(&mut self.stream, &KvStreamMessage::SparseWarmup(chunk)).await
    }

    /// Mark the end of prefill streaming.
    pub async fn send_done(&mut self, done: KvStreamDone) -> DistributedResult<()> {
        write_framed(&mut self.stream, &KvStreamMessage::Done(done)).await
    }

    /// Report a structured error to the decode worker.
    pub async fn send_error(
        &mut self,
        code: u16,
        message: impl Into<String>,
    ) -> DistributedResult<()> {
        write_framed(
            &mut self.stream,
            &KvStreamMessage::Error(KvStreamError {
                code,
                message: message.into(),
            }),
        )
        .await
    }
}

/// Constant-time equality check for shared authentication tokens.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Optional authentication token frame sent before `PrefillJobRequest` when
/// `auth_token` is configured on both server and client.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct AuthHandshake {
    token: String,
}

/// Async prefill-side TCP server accepting [`PrefillJobRequest`]s from decode
/// workers and streaming layer KV caches back with `TCP_NODELAY`.
pub struct DisaggregatedPrefillServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    auth_token: Option<Arc<String>>,
}

impl DisaggregatedPrefillServer {
    /// Bind on `addr` (pass port `0` for an OS-assigned ephemeral port).
    ///
    /// If `PMETAL_CLUSTER_SECRET` is set in the environment, incoming requests
    /// are authenticated against it automatically. Binding to a non-loopback
    /// address without a shared secret logs a security warning.
    pub async fn bind(addr: SocketAddr) -> DistributedResult<Self> {
        let env_secret = std::env::var("PMETAL_CLUSTER_SECRET")
            .ok()
            .filter(|s| !s.is_empty());
        Self::bind_with_auth(addr, env_secret).await
    }

    /// Bind on `addr` with an explicit optional shared-secret authentication token.
    pub async fn bind_with_auth(
        addr: SocketAddr,
        auth_token: Option<String>,
    ) -> DistributedResult<Self> {
        if !addr.ip().is_loopback() && auth_token.is_none() {
            tracing::warn!(
                %addr,
                "DisaggregatedPrefillServer binding non-loopback address without auth token; \
                 set PMETAL_CLUSTER_SECRET or use bind_with_auth() to authenticate KV streams"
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
            auth_token: auth_token.map(Arc::new),
        })
    }

    /// Socket address this prefill server is listening on.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    async fn verify_auth(stream: &mut TcpStream, expected: Option<&str>) -> DistributedResult<()> {
        let Some(expected) = expected else {
            return Ok(());
        };
        let Some(handshake): Option<AuthHandshake> = read_framed(stream).await? else {
            return Err(DistributedError::Protocol(
                "disaggregated prefill connection closed before auth handshake".into(),
            ));
        };
        if !ct_eq(handshake.token.as_bytes(), expected.as_bytes()) {
            return Err(DistributedError::Protocol(
                "disaggregated prefill authentication failed".into(),
            ));
        }
        Ok(())
    }

    /// Accept and handle a single prefill request (useful in tests or
    /// single-request harnesses).
    pub async fn accept_one<F, Fut>(&self, handler: Arc<F>) -> DistributedResult<()>
    where
        F: Fn(PrefillJobRequest, KvStreamWriter) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = DistributedResult<()>> + Send + 'static,
    {
        let (mut stream, _peer) = self.listener.accept().await?;
        let _ = stream.set_nodelay(true);
        Self::verify_auth(&mut stream, self.auth_token.as_deref().map(String::as_str)).await?;
        let Some(req): Option<PrefillJobRequest> = read_framed(&mut stream).await? else {
            return Ok(());
        };
        let writer = KvStreamWriter { stream };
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
        let auth_token = self.auth_token;
        loop {
            let permit =
                limiter.clone().acquire_owned().await.map_err(|_| {
                    DistributedError::Protocol("prefill server limiter closed".into())
                })?;
            let (mut stream, _peer) = self.listener.accept().await?;
            let _ = stream.set_nodelay(true);
            let h = Arc::clone(&handler);
            let expected = auth_token.clone();
            tokio::spawn(async move {
                let _permit = permit;
                if let Err(e) =
                    Self::verify_auth(&mut stream, expected.as_deref().map(String::as_str)).await
                {
                    tracing::warn!("disaggregated prefill rejected unauthorized peer: {e}");
                    return;
                }
                match read_framed::<_, PrefillJobRequest>(&mut stream).await {
                    Ok(Some(req)) => {
                        let writer = KvStreamWriter { stream };
                        if let Err(e) = h(req, writer).await {
                            tracing::warn!("disaggregated prefill handler error: {e}");
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        tracing::warn!("disaggregated prefill bad request: {e}");
                    }
                }
            });
        }
    }
}

/// Active decode-side KV stream connected to a remote prefill worker.
pub struct DisaggregatedKvStream {
    pub header: KvStreamHeader,
    stream: TcpStream,
}

impl DisaggregatedKvStream {
    /// Receive the next layer chunk or terminal message (`Done` / `Error`).
    pub async fn next_message(&mut self) -> DistributedResult<Option<KvStreamMessage>> {
        read_framed(&mut self.stream).await
    }
}

/// Decode-side client that dispatches a [`PrefillJobRequest`] to a prefill
/// worker and receives the pipelined layer-by-layer KV stream.
pub struct DisaggregatedDecodeClient;

impl DisaggregatedDecodeClient {
    /// Connect to `prefill_addr`, send `request`, and read the [`KvStreamHeader`].
    ///
    /// Uses `PMETAL_CLUSTER_SECRET` if set in the environment.
    pub async fn request_prefill(
        prefill_addr: SocketAddr,
        request: &PrefillJobRequest,
    ) -> DistributedResult<DisaggregatedKvStream> {
        let env_secret = std::env::var("PMETAL_CLUSTER_SECRET")
            .ok()
            .filter(|s| !s.is_empty());
        Self::request_prefill_with_auth(prefill_addr, request, env_secret.as_deref()).await
    }

    /// Connect to `prefill_addr` with an explicit optional shared-secret token.
    pub async fn request_prefill_with_auth(
        prefill_addr: SocketAddr,
        request: &PrefillJobRequest,
        auth_token: Option<&str>,
    ) -> DistributedResult<DisaggregatedKvStream> {
        let socket = if prefill_addr.is_ipv4() {
            tokio::net::TcpSocket::new_v4()?
        } else {
            tokio::net::TcpSocket::new_v6()?
        };
        let _ = socket.set_send_buffer_size(4 * 1024 * 1024);
        let _ = socket.set_recv_buffer_size(4 * 1024 * 1024);
        let mut stream = socket.connect(prefill_addr).await?;
        let _ = stream.set_nodelay(true);
        if let Some(token) = auth_token {
            write_framed(
                &mut stream,
                &AuthHandshake {
                    token: token.to_string(),
                },
            )
            .await?;
        }
        write_framed(&mut stream, request).await?;
        let header = read_framed::<_, KvStreamHeader>(&mut stream)
            .await?
            .ok_or_else(|| {
                DistributedError::Protocol("prefill worker closed connection before header".into())
            })?;
        Ok(DisaggregatedKvStream { header, stream })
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

        // Matching token succeeds through the same `serve` accept loop.
        let mut ok_stream =
            DisaggregatedDecodeClient::request_prefill_with_auth(addr, &req, Some("secret-token"))
                .await
                .unwrap();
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
}
