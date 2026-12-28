//! 16 KiB page-aligned SSD sparse KV offload store for Apple Silicon.
//!
//! Pairs [`GlobalKvBlockPool`] with per-history/layer SSD block files on disk:
//!
//! - Historical complete blocks of `block_tokens` tokens are stored at 16 KiB
//!   page-aligned file offsets (`block_id * disk_record_bytes`).
//! - Resident hot blocks sit in a shared global exact-LRU pool across all
//!   layers and request histories.
//! - Incomplete trailing blocks (`< block_tokens` tokens) stay pinned in RAM/GPU
//!   memory and are never written to SSD until completed.
//! - SSD cache misses are read in parallel via `pread(2)` into 16 KiB
//!   page-aligned slabs and wrapped zero-copy into MLX via [`Array::from_external`].

use std::alloc::{Layout, dealloc};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
#[cfg(unix)]
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;

use pmetal_runtime::compat::ops::slice_axis;
use pmetal_runtime::compat::{Array, Dtype, Exception, ops};

use crate::paged_kv::{BlockKey, GlobalKvBlockPool, GlobalPoolStats, PoolSlotId};

/// Apple Silicon page size (16 KiB) used to align SSD records and zero-copy
/// `Array::from_external` slabs.
pub const APPLE_PAGE_BYTES: usize = 16_384;

/// Tensor geometry for fixed-size sparse KV blocks in [`SparseKvOffloadStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseKvGeometry {
    /// Number of key-value heads (`Hkv`).
    pub num_kv_heads: usize,
    /// Number of tokens per block (e.g. `16` or `compress_ratio`).
    pub block_tokens: usize,
    /// Key dimension per head (`D_k`).
    pub head_dim: usize,
    /// Value dimension per head (`D_v`).
    pub value_head_dim: usize,
    /// Element dtype stored in the cache.
    pub dtype: Dtype,
}

impl SparseKvGeometry {
    /// Number of scalar elements in one block's key tensor.
    pub fn k_elems(&self) -> usize {
        self.num_kv_heads * self.block_tokens * self.head_dim
    }

    /// Number of scalar elements in one block's value tensor.
    pub fn v_elems(&self) -> usize {
        self.num_kv_heads * self.block_tokens * self.value_head_dim
    }

    /// Byte size of one block's key tensor.
    pub fn k_bytes(&self) -> usize {
        self.k_elems() * self.dtype.size_in_bytes()
    }

    /// Byte size of one block's value tensor.
    pub fn v_bytes(&self) -> usize {
        self.v_elems() * self.dtype.size_in_bytes()
    }

    /// Combined `(K, V)` payload bytes for one complete block.
    pub fn payload_bytes(&self) -> usize {
        self.k_bytes() + self.v_bytes()
    }

    /// 16 KiB page-aligned SSD stride for one block record.
    pub fn disk_record_bytes(&self) -> usize {
        self.payload_bytes()
            .max(1)
            .next_multiple_of(APPLE_PAGE_BYTES)
    }
}

/// Statistics snapshot for [`SparseKvOffloadStore`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SparseOffloadStats {
    /// Global exact-LRU block pool metrics.
    pub pool: GlobalPoolStats,
    /// Total complete blocks written to SSD.
    pub ssd_writes: u64,
    /// Total missed blocks fetched from SSD.
    pub ssd_reads: u64,
    /// Total bytes written to SSD.
    pub ssd_bytes_written: u64,
    /// Total bytes read from SSD.
    pub ssd_bytes_read: u64,
}

/// Page-aligned memory slab returned to [`BlockSlabPool`] on drop.
struct PageAlignedBlock {
    ptr: NonNull<u8>,
    capacity: usize,
    pool: Arc<BlockSlabPool>,
}

// SAFETY: plain heap memory filled exclusively by one worker before being shared
// immutably through `Array::from_external`, and not reused until all arrays drop.
#[allow(unsafe_code)]
unsafe impl Send for PageAlignedBlock {}
#[allow(unsafe_code)]
unsafe impl Sync for PageAlignedBlock {}

impl PageAlignedBlock {
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `PageAlignedBlock` holds unique mutable ownership of `self.capacity`
        // zero-initialized bytes until wrapped into `Arc<PageAlignedBlock>`.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.capacity)
        }
    }
}

impl Drop for PageAlignedBlock {
    fn drop(&mut self) {
        self.pool.give_back(RawBlockSlab {
            ptr: self.ptr,
            capacity: self.capacity,
        });
    }
}

#[derive(Debug)]
struct RawBlockSlab {
    ptr: NonNull<u8>,
    capacity: usize,
}

// SAFETY: as for `PageAlignedBlock`.
#[allow(unsafe_code)]
unsafe impl Send for RawBlockSlab {}

impl RawBlockSlab {
    fn free(self) {
        let Ok(layout) = Layout::from_size_align(self.capacity, APPLE_PAGE_BYTES) else {
            return;
        };
        // SAFETY: allocated with `Layout::from_size_align(self.capacity, APPLE_PAGE_BYTES)`
        // in `BlockSlabPool::acquire`.
        #[allow(unsafe_code)]
        unsafe {
            dealloc(self.ptr.as_ptr(), layout);
        }
    }
}

#[derive(Debug, Default)]
struct BlockSlabPool {
    free: Mutex<Vec<RawBlockSlab>>,
}

impl Drop for BlockSlabPool {
    fn drop(&mut self) {
        let free = self.free.get_mut().unwrap_or_else(|e| e.into_inner());
        for raw in free.drain(..) {
            raw.free();
        }
    }
}

impl BlockSlabPool {
    fn give_back(&self, slab: RawBlockSlab) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        const MAX_POOLED_SLABS: usize = 64;
        if free.len() < MAX_POOLED_SLABS {
            free.push(slab);
        } else {
            slab.free();
        }
    }

    fn acquire(self: &Arc<Self>, min_bytes: usize) -> std::io::Result<PageAlignedBlock> {
        let capacity = min_bytes
            .max(APPLE_PAGE_BYTES)
            .next_multiple_of(APPLE_PAGE_BYTES);
        let reused = {
            let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
            free.iter()
                .position(|s| s.capacity >= capacity)
                .map(|idx| free.swap_remove(idx))
        };
        let raw = match reused {
            Some(r) => r,
            None => {
                let layout = Layout::from_size_align(capacity, APPLE_PAGE_BYTES)
                    .map_err(|e| std::io::Error::other(format!("slab layout: {e}")))?;
                // SAFETY: non-zero page-aligned size. Zero-initialization ensures
                // `&mut [u8]` slices passed to `pread` never reference uninitialized memory.
                #[allow(unsafe_code)]
                let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
                let ptr = NonNull::new(ptr).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::OutOfMemory,
                        format!("failed to allocate {capacity}-byte KV page slab"),
                    )
                })?;
                RawBlockSlab { ptr, capacity }
            }
        };
        Ok(PageAlignedBlock {
            ptr: raw.ptr,
            capacity: raw.capacity,
            pool: Arc::clone(self),
        })
    }
}

struct BlockReadTask {
    file: Arc<File>,
    offset: u64,
    size: usize,
    dst_addr: usize,
    index: usize,
    result_tx: mpsc::Sender<(usize, std::io::Result<()>)>,
}

struct BlockIoPool {
    workers: Vec<JoinHandle<()>>,
    task_tx: mpsc::Sender<BlockReadTask>,
    shutdown: Arc<AtomicBool>,
}

impl std::fmt::Debug for BlockIoPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockIoPool")
            .field("workers", &self.workers.len())
            .finish()
    }
}

impl Drop for BlockIoPool {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let (dead_tx, _dead_rx) = mpsc::channel();
        let _ = std::mem::replace(&mut self.task_tx, dead_tx);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl BlockIoPool {
    fn new(num_threads: usize) -> std::io::Result<Self> {
        let (task_tx, task_rx) = mpsc::channel::<BlockReadTask>();
        let task_rx = Arc::new(Mutex::new(task_rx));
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::with_capacity(num_threads);
        for _ in 0..num_threads.max(1) {
            let rx = Arc::clone(&task_rx);
            let sd = Arc::clone(&shutdown);
            let handle = std::thread::Builder::new()
                .name("sparse-kv-io".to_owned())
                .spawn(move || {
                    while !sd.load(Ordering::Relaxed) {
                        let task = {
                            let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                            guard.recv()
                        };
                        let Ok(task) = task else {
                            break;
                        };
                        let res = do_pread_into(&task.file, task.offset, task.size, task.dst_addr);
                        let _ = task.result_tx.send((task.index, res));
                    }
                })?;
            workers.push(handle);
        }
        Ok(Self {
            workers,
            task_tx,
            shutdown,
        })
    }

    fn parallel_read_blocks(
        &self,
        file: &Arc<File>,
        offsets: &[u64],
        slabs: &mut [PageAlignedBlock],
        size: usize,
    ) -> std::io::Result<()> {
        debug_assert_eq!(offsets.len(), slabs.len());
        if offsets.is_empty() {
            return Ok(());
        }
        if offsets.len() == 1 {
            return do_pread_into(file, offsets[0], size, slabs[0].ptr.as_ptr() as usize);
        }

        let (result_tx, result_rx) = mpsc::channel();
        let mut sent = 0usize;
        let mut first_err = None;
        for (index, (&offset, slab)) in offsets.iter().zip(slabs.iter_mut()).enumerate() {
            let task = BlockReadTask {
                file: Arc::clone(file),
                offset,
                size,
                dst_addr: slab.ptr.as_ptr() as usize,
                index,
                result_tx: result_tx.clone(),
            };
            if self.task_tx.send(task).is_err() {
                first_err = Some(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "sparse-kv-io pool closed",
                ));
                break;
            }
            sent += 1;
        }
        drop(result_tx);

        let mut received = 0usize;
        while received < sent {
            match result_rx.recv() {
                Ok((idx, res)) => {
                    received += 1;
                    if let Err(e) = res
                        && first_err.is_none()
                    {
                        first_err = Some(std::io::Error::new(
                            e.kind(),
                            format!("sparse KV block pread {idx}: {e}"),
                        ));
                    }
                }
                Err(_) => break,
            }
        }
        first_err.map_or(Ok(()), Err)
    }
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn do_pread_into(file: &File, offset: u64, size: usize, dst_addr: usize) -> std::io::Result<()> {
    // SAFETY: callers ensure `dst_addr` points to a unique writable `PageAlignedBlock`
    // of at least `size` bytes kept alive until `parallel_read_blocks` returns.
    let buf = unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, size) };
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
fn do_pread_into(
    _file: &File,
    _offset: u64,
    _size: usize,
    _dst_addr: usize,
) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "pread is only supported on Unix platforms",
    ))
}

#[cfg(unix)]
fn write_all_at(file: &File, bytes: &[u8], offset: u64) -> std::io::Result<()> {
    file.write_all_at(bytes, offset)
}

#[cfg(not(unix))]
fn write_all_at(_file: &File, _bytes: &[u8], _offset: u64) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "pwrite is only supported on Unix platforms",
    ))
}

#[derive(Debug)]
struct LayerHistoryState {
    total_tokens: usize,
    flushed_blocks: usize,
    tail_k: Option<Array>,
    tail_v: Option<Array>,
    file: Arc<File>,
    file_path: PathBuf,
}

/// Compact gathered pages returned by [`SparseKvOffloadStore::gather_blocks`].
#[derive(Debug)]
pub struct GatheredSparsePages {
    /// Stacked keys `[NumPages, Hkv, BlockSize, D_k]`.
    pub k_pages: Array,
    /// Stacked values `[NumPages, Hkv, BlockSize, D_v]`.
    pub v_pages: Array,
    /// Mapping from logical `block_id` to physical page row index `0..NumPages`.
    pub page_map: HashMap<u32, i32>,
    /// Total number of tokens recorded for this `(history_id, layer_idx)`.
    pub total_seq_len: usize,
}

/// 16 KiB page-aligned SSD-offloaded KV store backed by [`GlobalKvBlockPool`].
#[derive(Debug)]
pub struct SparseKvOffloadStore {
    dir: PathBuf,
    geometry: SparseKvGeometry,
    pool: GlobalKvBlockPool,
    slot_arrays: Vec<Option<(Array, Array)>>,
    slot_histories: Vec<Option<u64>>,
    histories: HashMap<(u64, u32), LayerHistoryState>,
    slabs: Arc<BlockSlabPool>,
    io_pool: BlockIoPool,
    ssd_writes: u64,
    ssd_reads: u64,
    ssd_bytes_written: u64,
    ssd_bytes_read: u64,
}

impl SparseKvOffloadStore {
    /// Create or open a sparse KV offload store under `dir` with `capacity_slots`
    /// resident block slots in the global exact-LRU pool.
    pub fn open(
        dir: PathBuf,
        geometry: SparseKvGeometry,
        capacity_slots: usize,
    ) -> std::io::Result<Self> {
        if geometry.block_tokens == 0
            || geometry.num_kv_heads == 0
            || geometry.head_dim == 0
            || geometry.value_head_dim == 0
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "sparse KV geometry dimensions must be non-zero",
            ));
        }
        fs::create_dir_all(&dir)?;
        let cap = capacity_slots.max(1);
        let io_threads = std::thread::available_parallelism()
            .map_or(2, usize::from)
            .clamp(2, 4);
        Ok(Self {
            dir,
            geometry,
            pool: GlobalKvBlockPool::new(cap),
            slot_arrays: vec![None; cap],
            slot_histories: vec![None; cap],
            histories: HashMap::new(),
            slabs: Arc::new(BlockSlabPool::default()),
            io_pool: BlockIoPool::new(io_threads)?,
            ssd_writes: 0,
            ssd_reads: 0,
            ssd_bytes_written: 0,
            ssd_bytes_read: 0,
        })
    }

    /// Block geometry configured for this store.
    pub fn geometry(&self) -> SparseKvGeometry {
        self.geometry
    }

    /// Current pool + SSD I/O statistics.
    pub fn stats(&self) -> SparseOffloadStats {
        SparseOffloadStats {
            pool: self.pool.stats(),
            ssd_writes: self.ssd_writes,
            ssd_reads: self.ssd_reads,
            ssd_bytes_written: self.ssd_bytes_written,
            ssd_bytes_read: self.ssd_bytes_read,
        }
    }

    /// Number of tokens currently stored for `(history_id, layer_idx)`.
    pub fn seq_len(&self, history_id: u64, layer_idx: u32) -> usize {
        self.histories
            .get(&(history_id, layer_idx))
            .map_or(0, |s| s.total_tokens)
    }

    fn get_or_create_layer_state(
        &mut self,
        history_id: u64,
        layer_idx: u32,
    ) -> Result<&mut LayerHistoryState, Exception> {
        let key = (history_id, layer_idx);
        if !self.histories.contains_key(&key) {
            self.pool.register_history(history_id);
            let file_path = self.dir.join(format!("h{history_id}_l{layer_idx}.kvpages"));
            let mut opts = OpenOptions::new();
            opts.create(true).truncate(true).read(true).write(true);
            #[cfg(target_os = "macos")]
            opts.custom_flags(libc::O_NOFOLLOW);
            let file = opts
                .open(&file_path)
                .map_err(|e| Exception::custom(format!("open sparse KV file: {e}")))?;
            #[cfg(target_os = "macos")]
            crate::prefix_disk::set_f_nocache(&file);
            self.histories.insert(
                key,
                LayerHistoryState {
                    total_tokens: 0,
                    flushed_blocks: 0,
                    tail_k: None,
                    tail_v: None,
                    file: Arc::new(file),
                    file_path,
                },
            );
        }
        self.histories
            .get_mut(&key)
            .ok_or_else(|| Exception::custom("layer state missing after insert"))
    }

    fn validate_kv_pair(
        &self,
        k: &Array,
        v: &Array,
        expected_tokens: Option<i32>,
        op: &str,
    ) -> Result<(), Exception> {
        let hkv = self.geometry.num_kv_heads as i32;
        let dk = self.geometry.head_dim as i32;
        let dv = self.geometry.value_head_dim as i32;
        if k.ndim() != 4 || v.ndim() != 4 {
            return Err(Exception::custom(format!(
                "{op}: expected 4D [1, {hkv}, T, D] KV tensors, got K {:?} V {:?}",
                k.shape(),
                v.shape()
            )));
        }
        if k.dim(0) != 1
            || v.dim(0) != 1
            || k.dim(1) != hkv
            || v.dim(1) != hkv
            || k.dim(2) != v.dim(2)
            || k.dim(3) != dk
            || v.dim(3) != dv
        {
            return Err(Exception::custom(format!(
                "{op}: KV shape mismatch (expected [1, {hkv}, T, {dk}/{dv}], got K {:?} V {:?})",
                k.shape(),
                v.shape()
            )));
        }
        if let Some(exp) = expected_tokens
            && k.dim(2) != exp
        {
            return Err(Exception::custom(format!(
                "{op}: expected block length {exp}, got {}",
                k.dim(2)
            )));
        }
        Ok(())
    }

    fn write_block_to_ssd(
        &mut self,
        file: &File,
        block_id: u32,
        k_blk: &Array,
        v_blk: &Array,
    ) -> Result<(Array, Array), Exception> {
        let k_typed = if k_blk.dtype() == self.geometry.dtype {
            k_blk.clone()
        } else {
            k_blk.as_dtype(self.geometry.dtype.as_i32())
        };
        let v_typed = if v_blk.dtype() == self.geometry.dtype {
            v_blk.clone()
        } else {
            v_blk.as_dtype(self.geometry.dtype.as_i32())
        };

        let k_len = self.geometry.k_bytes();
        let v_len = self.geometry.v_bytes();
        if k_typed.nbytes() != k_len || v_typed.nbytes() != v_len {
            return Err(Exception::custom(format!(
                "sparse KV block byte mismatch: got ({}, {}), expected ({k_len}, {v_len})",
                k_typed.nbytes(),
                v_typed.nbytes()
            )));
        }

        let record_bytes = self.geometry.disk_record_bytes();
        let mut slab = self
            .slabs
            .acquire(record_bytes)
            .map_err(|e| Exception::custom(format!("acquire KV write slab: {e}")))?;
        {
            let buf = &mut slab.as_mut_slice()[..record_bytes];
            k_typed
                .copy_raw_bytes_into(&mut buf[..k_len])
                .map_err(|e| Exception::custom(format!("serialize sparse KV K block: {e}")))?;
            v_typed
                .copy_raw_bytes_into(&mut buf[k_len..k_len + v_len])
                .map_err(|e| Exception::custom(format!("serialize sparse KV V block: {e}")))?;
            if k_len + v_len < record_bytes {
                buf[k_len + v_len..record_bytes].fill(0);
            }
            let offset = u64::from(block_id) * record_bytes as u64;
            write_all_at(file, buf, offset).map_err(|e| {
                Exception::custom(format!("pwrite sparse KV block {block_id}: {e}"))
            })?;
        }

        self.ssd_writes += 1;
        self.ssd_bytes_written += record_bytes as u64;
        Ok(self.wrap_slab_as_kv(Arc::new(slab)))
    }

    fn wrap_slab_as_kv(&self, slab: Arc<PageAlignedBlock>) -> (Array, Array) {
        let elem_bytes = self.geometry.dtype.size_in_bytes();
        let total_elems = (slab.capacity / elem_bytes) as i32;
        let k_elems = self.geometry.k_elems() as i32;
        let v_elems = self.geometry.v_elems() as i32;
        let hkv = self.geometry.num_kv_heads as i32;
        let bt = self.geometry.block_tokens as i32;
        let dk = self.geometry.head_dim as i32;
        let dv = self.geometry.value_head_dim as i32;

        // SAFETY: `slab` stays alive inside the `Arc<PageAlignedBlock>` owner
        // held by the returned MLX arrays and is never mutated again once wrapped.
        #[allow(unsafe_code)]
        let flat = unsafe {
            Array::from_external(slab.ptr.as_ptr(), &[total_elems], self.geometry.dtype, slab)
        };
        let k_blk = flat.slice(&[0], &[k_elems]).reshape(&[1, hkv, bt, dk]);
        let v_blk = flat
            .slice(&[k_elems], &[k_elems + v_elems])
            .reshape(&[1, hkv, bt, dv]);
        (k_blk, v_blk)
    }

    /// Append newly projected `[1, Hkv, L, D]` keys and values for
    /// `(history_id, layer_idx)`.
    ///
    /// Complete blocks of `block_tokens` tokens are persisted to SSD at 16 KiB
    /// aligned offsets and inserted into the global exact-LRU pool; any
    /// remaining tail tokens stay pinned in memory.
    pub fn append_tokens(
        &mut self,
        history_id: u64,
        layer_idx: u32,
        new_k: &Array,
        new_v: &Array,
    ) -> Result<usize, Exception> {
        self.validate_kv_pair(new_k, new_v, None, "append_tokens")?;
        let added = new_k.dim(2) as usize;
        if added == 0 {
            return Ok(self.seq_len(history_id, layer_idx));
        }
        let k_typed = if new_k.dtype() == self.geometry.dtype {
            new_k.clone()
        } else {
            new_k.as_dtype(self.geometry.dtype.as_i32())
        };
        let v_typed = if new_v.dtype() == self.geometry.dtype {
            new_v.clone()
        } else {
            new_v.as_dtype(self.geometry.dtype.as_i32())
        };

        let (file, tail_k_combined, tail_v_combined, flushed_before, total_before) = {
            let state = self.get_or_create_layer_state(history_id, layer_idx)?;
            let combined_k = match state.tail_k.as_ref() {
                Some(prev) => ops::concatenate_axis(&[prev, &k_typed], 2),
                None => k_typed,
            };
            let combined_v = match state.tail_v.as_ref() {
                Some(prev) => ops::concatenate_axis(&[prev, &v_typed], 2),
                None => v_typed,
            };
            (
                Arc::clone(&state.file),
                combined_k,
                combined_v,
                state.flushed_blocks,
                state.total_tokens,
            )
        };

        let bt = self.geometry.block_tokens;
        let combined_len = tail_k_combined.dim(2) as usize;
        let complete = combined_len / bt;
        let rem = combined_len % bt;

        // Transactional write: stage each block write + pool bind before advancing
        // `flushed_blocks`, `total_tokens`, or discarding the previous tail.
        for (flushed_ok, local_blk) in (0..complete).enumerate() {
            let block_id = (flushed_before + local_blk) as u32;
            let start = (local_blk * bt) as i32;
            let end = start + bt as i32;
            let k_blk = slice_axis(&tail_k_combined, 2, start, end);
            let v_blk = slice_axis(&tail_v_combined, 2, start, end);

            let (k_slab, v_slab) = match self.write_block_to_ssd(&file, block_id, &k_blk, &v_blk) {
                Ok(pair) => pair,
                Err(e) => {
                    if flushed_ok > 0
                        && let Some(state) = self.histories.get_mut(&(history_id, layer_idx))
                    {
                        let consumed = flushed_ok * bt;
                        state.flushed_blocks = flushed_before + flushed_ok;
                        let rem_start = consumed as i32;
                        let rem_end = combined_len as i32;
                        state.tail_k = Some(slice_axis(&tail_k_combined, 2, rem_start, rem_end));
                        state.tail_v = Some(slice_axis(&tail_v_combined, 2, rem_start, rem_end));
                        state.total_tokens = state.flushed_blocks * bt + (combined_len - consumed);
                    }
                    return Err(e);
                }
            };
            let key = BlockKey {
                history_id,
                layer_idx,
                block_id,
            };
            let (slot, _evicted) = match self.pool.insert_or_touch(key, false) {
                Ok(res) => res,
                Err(e) => {
                    if flushed_ok > 0
                        && let Some(state) = self.histories.get_mut(&(history_id, layer_idx))
                    {
                        let consumed = flushed_ok * bt;
                        state.flushed_blocks = flushed_before + flushed_ok;
                        let rem_start = consumed as i32;
                        let rem_end = combined_len as i32;
                        state.tail_k = Some(slice_axis(&tail_k_combined, 2, rem_start, rem_end));
                        state.tail_v = Some(slice_axis(&tail_v_combined, 2, rem_start, rem_end));
                        state.total_tokens = state.flushed_blocks * bt + (combined_len - consumed);
                    }
                    return Err(Exception::custom(e.to_string()));
                }
            };
            self.slot_arrays[slot.0 as usize] = Some((k_slab, v_slab));
            self.slot_histories[slot.0 as usize] = Some(history_id);
        }

        let (new_tail_k, new_tail_v) = if rem > 0 {
            let tail_start = (complete * bt) as i32;
            let tail_end = combined_len as i32;
            (
                Some(slice_axis(&tail_k_combined, 2, tail_start, tail_end)),
                Some(slice_axis(&tail_v_combined, 2, tail_start, tail_end)),
            )
        } else {
            (None, None)
        };

        let total_after = total_before + added;
        let state = self
            .histories
            .get_mut(&(history_id, layer_idx))
            .ok_or_else(|| Exception::custom("layer state missing during append commit"))?;
        state.flushed_blocks += complete;
        state.total_tokens = total_after;
        state.tail_k = new_tail_k;
        state.tail_v = new_tail_v;
        Ok(total_after)
    }

    /// Install a pre-filled warm-up block into SSD backing storage and the
    /// hot end of the global LRU pool, updating layer bounds so subsequent
    /// [`Self::gather_blocks`] calls address the installed block.
    pub fn install_warmup_block(
        &mut self,
        history_id: u64,
        layer_idx: u32,
        block_id: u32,
        k_blk: Array,
        v_blk: Array,
    ) -> Result<PoolSlotId, Exception> {
        let bt = self.geometry.block_tokens;
        self.validate_kv_pair(&k_blk, &v_blk, Some(bt as i32), "install_warmup_block")?;
        let file = {
            let state = self.get_or_create_layer_state(history_id, layer_idx)?;
            Arc::clone(&state.file)
        };
        let (k_slab, v_slab) = self.write_block_to_ssd(&file, block_id, &k_blk, &v_blk)?;
        let key = BlockKey {
            history_id,
            layer_idx,
            block_id,
        };
        let (slot, _evicted) = self
            .pool
            .insert_or_touch(key, false)
            .map_err(|e| Exception::custom(e.to_string()))?;
        self.slot_arrays[slot.0 as usize] = Some((k_slab, v_slab));
        self.slot_histories[slot.0 as usize] = Some(history_id);

        let min_blocks = (block_id as usize) + 1;
        let min_tokens = min_blocks * bt;
        let state = self
            .histories
            .get_mut(&(history_id, layer_idx))
            .ok_or_else(|| Exception::custom("layer state missing during warmup install"))?;
        state.flushed_blocks = state.flushed_blocks.max(min_blocks);
        state.total_tokens = state.total_tokens.max(min_tokens);
        Ok(slot)
    }

    /// Seed a layer on a decode worker from unpacked disaggregated warm-up
    /// blocks while recording the full prefill `total_tokens` sequence length.
    ///
    /// Complete historical blocks are persisted to SSD and cached in the LRU
    /// pool; if `total_tokens` leaves a partial tail and `blocks` contains that
    /// tail block, its valid prefix stays pinned as `tail_k`/`tail_v` so
    /// subsequent [`Self::append_tokens`] calls continue seamlessly.
    pub fn seed_history_from_warmup(
        &mut self,
        history_id: u64,
        layer_idx: u32,
        total_tokens: usize,
        blocks: Vec<(u32, Array, Array)>,
    ) -> Result<(), Exception> {
        self.get_or_create_layer_state(history_id, layer_idx)?;
        if total_tokens == 0 {
            return Ok(());
        }
        let bt = self.geometry.block_tokens;
        let complete_blocks = total_tokens / bt;
        let rem = total_tokens % bt;
        let tail_blk = complete_blocks as u32;

        for (blk_id, k_blk, v_blk) in blocks {
            self.validate_kv_pair(&k_blk, &v_blk, Some(bt as i32), "seed_history_from_warmup")?;
            if rem > 0 && blk_id == tail_blk {
                let k_typed = if k_blk.dtype() == self.geometry.dtype {
                    k_blk
                } else {
                    k_blk.as_dtype(self.geometry.dtype.as_i32())
                };
                let v_typed = if v_blk.dtype() == self.geometry.dtype {
                    v_blk
                } else {
                    v_blk.as_dtype(self.geometry.dtype.as_i32())
                };
                let k_tail = slice_axis(&k_typed, 2, 0, rem as i32);
                let v_tail = slice_axis(&v_typed, 2, 0, rem as i32);
                let state = self
                    .histories
                    .get_mut(&(history_id, layer_idx))
                    .ok_or_else(|| Exception::custom("layer state missing during warmup seed"))?;
                state.tail_k = Some(k_tail);
                state.tail_v = Some(v_tail);
            } else {
                self.install_warmup_block(history_id, layer_idx, blk_id, k_blk, v_blk)?;
            }
        }

        let state = self
            .histories
            .get_mut(&(history_id, layer_idx))
            .ok_or_else(|| Exception::custom("layer state missing during warmup seed commit"))?;
        state.flushed_blocks = state.flushed_blocks.max(complete_blocks);
        state.total_tokens = state.total_tokens.max(total_tokens);
        Ok(())
    }

    /// Gather all requested historical and tail blocks for `(history_id, layer_idx)`
    /// into compact `[NumPages, Hkv, BlockSize, D]` arrays, loading any pool
    /// misses in parallel from SSD via 16 KiB-aligned `pread`.
    pub fn gather_blocks(
        &mut self,
        history_id: u64,
        layer_idx: u32,
        requested_blocks: &[u32],
    ) -> Result<GatheredSparsePages, Exception> {
        let (total_seq_len, flushed_blocks, tail_k, tail_v, file) = {
            let state = self
                .histories
                .get(&(history_id, layer_idx))
                .ok_or_else(|| {
                    Exception::custom(format!(
                        "no sparse KV state for history {history_id} layer {layer_idx}"
                    ))
                })?;
            (
                state.total_tokens,
                state.flushed_blocks,
                state.tail_k.clone(),
                state.tail_v.clone(),
                Arc::clone(&state.file),
            )
        };

        let mut seen = HashSet::new();
        let mut historical = Vec::new();
        let mut want_tail = false;
        let tail_block_id = flushed_blocks as u32;

        for &blk in requested_blocks {
            if !seen.insert(blk) {
                continue;
            }
            if (blk as usize) < flushed_blocks {
                historical.push(blk);
            } else if blk == tail_block_id && tail_k.is_some() {
                want_tail = true;
            }
        }

        let pool_cap = self.pool.capacity_slots();
        let (pooled_req, overflow_req): (&[u32], &[u32]) = if historical.len() <= pool_cap {
            (&historical, &[])
        } else {
            (&historical[..pool_cap], &historical[pool_cap..])
        };

        // Phase 1: probe resident hits without mutating the pool, then acquire
        // slabs and execute `pread` for both pooled misses and overflow blocks.
        // Any slab allocation or I/O error leaves `self.pool` and `self.slot_arrays`
        // completely untouched.
        let miss_block_ids: Vec<u32> = pooled_req
            .iter()
            .copied()
            .filter(|&blk_id| {
                self.pool
                    .peek_slot(BlockKey {
                        history_id,
                        layer_idx,
                        block_id: blk_id,
                    })
                    .is_none()
            })
            .collect();

        let record_bytes = self.geometry.disk_record_bytes();
        let payload_bytes = self.geometry.payload_bytes();
        let mut miss_slabs_map: HashMap<u32, PageAlignedBlock> =
            HashMap::with_capacity(miss_block_ids.len());
        if !miss_block_ids.is_empty() {
            let mut offsets = Vec::with_capacity(miss_block_ids.len());
            let mut slabs = Vec::with_capacity(miss_block_ids.len());
            for &blk_id in &miss_block_ids {
                offsets.push(u64::from(blk_id) * record_bytes as u64);
                let slab = self
                    .slabs
                    .acquire(record_bytes)
                    .map_err(|e| Exception::custom(format!("acquire KV page slab: {e}")))?;
                slabs.push(slab);
            }
            self.io_pool
                .parallel_read_blocks(&file, &offsets, &mut slabs, payload_bytes)
                .map_err(|e| Exception::custom(format!("parallel sparse KV pread: {e}")))?;
            self.ssd_reads += miss_block_ids.len() as u64;
            self.ssd_bytes_read += (miss_block_ids.len() * payload_bytes) as u64;
            for (blk_id, slab) in miss_block_ids.into_iter().zip(slabs) {
                miss_slabs_map.insert(blk_id, slab);
            }
        }

        let mut overflow_pages: Vec<(u32, Array, Array)> = Vec::with_capacity(overflow_req.len());
        if !overflow_req.is_empty() {
            let mut offsets = Vec::with_capacity(overflow_req.len());
            let mut slabs = Vec::with_capacity(overflow_req.len());
            for &blk_id in overflow_req {
                offsets.push(u64::from(blk_id) * record_bytes as u64);
                let slab = self.slabs.acquire(record_bytes).map_err(|e| {
                    Exception::custom(format!("acquire overflow KV page slab: {e}"))
                })?;
                slabs.push(slab);
            }
            self.io_pool
                .parallel_read_blocks(&file, &offsets, &mut slabs, payload_bytes)
                .map_err(|e| Exception::custom(format!("parallel overflow KV pread: {e}")))?;

            self.ssd_reads += overflow_req.len() as u64;
            self.ssd_bytes_read += (overflow_req.len() * payload_bytes) as u64;

            for (&blk_id, slab) in overflow_req.iter().zip(slabs) {
                let (k_blk, v_blk) = self.wrap_slab_as_kv(Arc::new(slab));
                overflow_pages.push((blk_id, k_blk, v_blk));
            }
        }

        // Phase 2: all I/O succeeded — commit pool bindings and slot arrays.
        let plan = self
            .pool
            .plan_layer(history_id, layer_idx, pooled_req)
            .map_err(|e| Exception::custom(e.to_string()))?;

        for miss in &plan.misses {
            if let Some(slab) = miss_slabs_map.remove(&miss.key.block_id) {
                let (k_blk, v_blk) = self.wrap_slab_as_kv(Arc::new(slab));
                self.slot_arrays[miss.slot.0 as usize] = Some((k_blk, v_blk));
                self.slot_histories[miss.slot.0 as usize] = Some(history_id);
            } else {
                // Defensive rollback if pool state ever diverged from probe.
                self.slot_arrays[miss.slot.0 as usize] = None;
                self.slot_histories[miss.slot.0 as usize] = None;
                self.pool.remove_key(miss.key);
                return Err(Exception::custom(format!(
                    "missing prefetched slab for block {}",
                    miss.key.block_id
                )));
            }
        }

        let total_pages = plan.slot_map.len() + overflow_pages.len() + usize::from(want_tail);
        let mut page_k_list: Vec<Array> = Vec::with_capacity(total_pages);
        let mut page_v_list: Vec<Array> = Vec::with_capacity(total_pages);
        let mut page_map = HashMap::with_capacity(total_pages);

        for (blk_id, slot) in &plan.slot_map {
            let (k_blk, v_blk) = self.slot_arrays[slot.0 as usize]
                .as_ref()
                .ok_or_else(|| Exception::custom("missing resident slot array after fill"))?;
            let page_idx = page_k_list.len() as i32;
            page_k_list.push(k_blk.clone());
            page_v_list.push(v_blk.clone());
            page_map.insert(*blk_id, page_idx);
        }

        for (blk_id, k_blk, v_blk) in overflow_pages {
            let page_idx = page_k_list.len() as i32;
            page_k_list.push(k_blk);
            page_v_list.push(v_blk);
            page_map.insert(blk_id, page_idx);
        }

        if want_tail && let (Some(tk), Some(tv)) = (tail_k, tail_v) {
            let bt = self.geometry.block_tokens as i32;
            let cur = tk.dim(2);
            let (padded_k, padded_v) = if cur < bt {
                let pad_len = bt - cur;
                let pad_k = Array::zeros(
                    &[
                        1,
                        self.geometry.num_kv_heads as i32,
                        pad_len,
                        self.geometry.head_dim as i32,
                    ],
                    self.geometry.dtype.as_i32(),
                );
                let pad_v = Array::zeros(
                    &[
                        1,
                        self.geometry.num_kv_heads as i32,
                        pad_len,
                        self.geometry.value_head_dim as i32,
                    ],
                    self.geometry.dtype.as_i32(),
                );
                (
                    ops::concatenate_axis(&[&tk, &pad_k], 2),
                    ops::concatenate_axis(&[&tv, &pad_v], 2),
                )
            } else {
                (tk, tv)
            };
            let page_idx = page_k_list.len() as i32;
            page_k_list.push(padded_k);
            page_v_list.push(padded_v);
            page_map.insert(tail_block_id, page_idx);
        }

        let (k_pages, v_pages) = if page_k_list.is_empty() {
            (
                Array::zeros(
                    &[
                        0,
                        self.geometry.num_kv_heads as i32,
                        self.geometry.block_tokens as i32,
                        self.geometry.head_dim as i32,
                    ],
                    self.geometry.dtype.as_i32(),
                ),
                Array::zeros(
                    &[
                        0,
                        self.geometry.num_kv_heads as i32,
                        self.geometry.block_tokens as i32,
                        self.geometry.value_head_dim as i32,
                    ],
                    self.geometry.dtype.as_i32(),
                ),
            )
        } else if page_k_list.len() == 1 {
            (page_k_list.remove(0), page_v_list.remove(0))
        } else {
            let k_refs: Vec<&Array> = page_k_list.iter().collect();
            let v_refs: Vec<&Array> = page_v_list.iter().collect();
            (
                ops::concatenate_axis(&k_refs, 0),
                ops::concatenate_axis(&v_refs, 0),
            )
        };

        Ok(GatheredSparsePages {
            k_pages,
            v_pages,
            page_map,
            total_seq_len,
        })
    }

    /// Free all pool slots and SSD backing files belonging to `history_id`.
    pub fn free_history(&mut self, history_id: u64) {
        self.pool.free_history(history_id);
        for (slot_idx, owner) in self.slot_histories.iter_mut().enumerate() {
            if *owner == Some(history_id) {
                *owner = None;
                self.slot_arrays[slot_idx] = None;
            }
        }
        let keys: Vec<(u64, u32)> = self
            .histories
            .keys()
            .copied()
            .filter(|&(hid, _)| hid == history_id)
            .collect();
        for key in keys {
            if let Some(state) = self.histories.remove(&key) {
                drop(state.file);
                let _ = fs::remove_file(&state.file_path);
            }
        }
    }
}

impl Drop for SparseKvOffloadStore {
    fn drop(&mut self) {
        let keys: Vec<(u64, u32)> = self.histories.keys().copied().collect();
        for key in keys {
            if let Some(state) = self.histories.remove(&key) {
                drop(state.file);
                let _ = fs::remove_file(&state.file_path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_kv_offload_store_roundtrips_16k_aligned_blocks_after_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let geom = SparseKvGeometry {
            num_kv_heads: 2,
            block_tokens: 8,
            head_dim: 64,
            value_head_dim: 64,
            dtype: Dtype::Float32,
        };
        // Capacity = 3 slots total across all layers -> appending 5 complete blocks forces evictions.
        let mut store = SparseKvOffloadStore::open(dir.path().to_path_buf(), geom, 3).unwrap();

        let total_tokens = 45usize; // 5 complete blocks (40 tokens) + 5-token partial tail
        let k_vals: Vec<f32> = (0..2 * total_tokens * 64)
            .map(|i| (i as f32 * 0.013).sin())
            .collect();
        let v_vals: Vec<f32> = (0..2 * total_tokens * 64)
            .map(|i| (i as f32 * 0.019).cos())
            .collect();
        let k = Array::from_slice(&k_vals, &[1, 2, total_tokens as i32, 64]);
        let v = Array::from_slice(&v_vals, &[1, 2, total_tokens as i32, 64]);

        assert_eq!(store.append_tokens(1, 0, &k, &v).unwrap(), 45);
        assert_eq!(store.seq_len(1, 0), 45);
        assert_eq!(store.stats().ssd_writes, 5);
        assert_eq!(
            store.stats().ssd_bytes_written,
            5 * geom.disk_record_bytes() as u64
        );
        assert_eq!(geom.disk_record_bytes() % APPLE_PAGE_BYTES, 0);

        // Gather blocks 0, 1 (evicted to SSD), 4 (hot), and 5 (partial tail in RAM).
        let gathered = store.gather_blocks(1, 0, &[0, 1, 4, 5]).unwrap();
        assert_eq!(gathered.total_seq_len, 45);
        assert_eq!(gathered.page_map.len(), 4);
        assert_eq!(gathered.k_pages.shape(), &[4, 2, 8, 64]);
        assert!(store.stats().ssd_reads >= 2);

        // Verify bit-exact equality for SSD-reloaded block 0 and partial tail block 5.
        let p0 = gathered.page_map[&0];
        let k_p0 = slice_axis(&gathered.k_pages, 0, p0, p0 + 1).reshape(&[2, 8, 64]);
        let v_p0 = slice_axis(&gathered.v_pages, 0, p0, p0 + 1).reshape(&[2, 8, 64]);
        let expected_k0 = slice_axis(&k, 2, 0, 8).reshape(&[2, 8, 64]);
        let expected_v0 = slice_axis(&v, 2, 0, 8).reshape(&[2, 8, 64]);
        k_p0.eval();
        v_p0.eval();
        expected_k0.eval();
        expected_v0.eval();
        assert_eq!(k_p0.as_slice::<f32>(), expected_k0.as_slice::<f32>());
        assert_eq!(v_p0.as_slice::<f32>(), expected_v0.as_slice::<f32>());

        let p5 = gathered.page_map[&5];
        let k_p5_valid = slice_axis(&gathered.k_pages, 0, p5, p5 + 1).reshape(&[2, 8, 64]);
        let k_p5_valid = slice_axis(&k_p5_valid, 1, 0, 5);
        let expected_k5 = slice_axis(&k, 2, 40, 45).reshape(&[2, 5, 64]);
        k_p5_valid.eval();
        expected_k5.eval();
        assert_eq!(k_p5_valid.as_slice::<f32>(), expected_k5.as_slice::<f32>());

        // Also verify gather_blocks handles requesting more blocks than capacity_slots via transient overflow reads.
        let gathered_all = store.gather_blocks(1, 0, &[0, 1, 2, 3, 4, 5]).unwrap();
        assert_eq!(gathered_all.page_map.len(), 6);
        assert_eq!(gathered_all.k_pages.shape(), &[6, 2, 8, 64]);

        // Free history cleans up backing file.
        let file_path = dir.path().join("h1_l0.kvpages");
        assert!(file_path.exists());
        store.free_history(1);
        assert!(!file_path.exists());
        assert_eq!(store.seq_len(1, 0), 0);
    }

    #[test]
    fn warmup_installed_blocks_are_gathered_from_pool_and_reloaded_after_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let geom = SparseKvGeometry {
            num_kv_heads: 2,
            block_tokens: 8,
            head_dim: 64,
            value_head_dim: 64,
            dtype: Dtype::Float32,
        };
        // Capacity = 2 slots: installing 3 sparse warm-up blocks evicts block 0 to SSD.
        let mut store = SparseKvOffloadStore::open(dir.path().to_path_buf(), geom, 2).unwrap();

        let make_block = |base: f32| {
            let k_vals: Vec<f32> = (0..2 * 8 * 64).map(|i| base + i as f32 * 0.001).collect();
            let v_vals: Vec<f32> = (0..2 * 8 * 64).map(|i| -base - i as f32 * 0.001).collect();
            (
                Array::from_slice(&k_vals, &[1, 2, 8, 64]),
                Array::from_slice(&v_vals, &[1, 2, 8, 64]),
            )
        };

        let (k0, v0) = make_block(1.0);
        let (k2, v2) = make_block(2.0);
        let (k5, v5) = make_block(5.0);

        store
            .seed_history_from_warmup(
                7,
                0,
                48,
                vec![(0, k0.clone(), v0), (2, k2, v2), (5, k5, v5)],
            )
            .unwrap();
        assert_eq!(store.seq_len(7, 0), 48);

        // Gather all three sparse blocks: block 0 must reload from SSD, block 5 hits pool.
        let gathered = store.gather_blocks(7, 0, &[0, 2, 5]).unwrap();
        assert_eq!(gathered.total_seq_len, 48);
        assert_eq!(gathered.page_map.len(), 3);
        assert!(store.stats().ssd_reads >= 1);

        let p0 = gathered.page_map[&0];
        let k_p0 = slice_axis(&gathered.k_pages, 0, p0, p0 + 1).reshape(&[2, 8, 64]);
        let expected_k0 = k0.reshape(&[2, 8, 64]);
        k_p0.eval();
        expected_k0.eval();
        assert_eq!(k_p0.as_slice::<f32>(), expected_k0.as_slice::<f32>());

        // Zero value_head_dim is rejected on open.
        let bad_geom = SparseKvGeometry {
            value_head_dim: 0,
            ..geom
        };
        assert!(SparseKvOffloadStore::open(dir.path().to_path_buf(), bad_geom, 2).is_err());
    }

    #[test]
    fn sparse_kv_offload_isolates_histories_layers_supports_asymmetric_dims_and_rejects_bad_inputs()
    {
        let dir = tempfile::tempdir().unwrap();
        let geom = SparseKvGeometry {
            num_kv_heads: 2,
            block_tokens: 4,
            head_dim: 8,
            value_head_dim: 4,
            dtype: Dtype::Float32,
        };
        // Capacity = 2 slots across all histories & layers so multi-history/layer appends force evictions.
        let mut store = SparseKvOffloadStore::open(dir.path().to_path_buf(), geom, 2).unwrap();

        let make_kv = |history: f32, layer: f32, tokens: usize| {
            let k_len = 2 * tokens * 8;
            let v_len = 2 * tokens * 4;
            let k_vals: Vec<f32> = (0..k_len)
                .map(|i| history * 100.0 + layer * 10.0 + i as f32 * 0.01)
                .collect();
            let v_vals: Vec<f32> = (0..v_len)
                .map(|i| -(history * 100.0 + layer * 10.0 + i as f32 * 0.01))
                .collect();
            (
                Array::from_slice(&k_vals, &[1, 2, tokens as i32, 8]),
                Array::from_slice(&v_vals, &[1, 2, tokens as i32, 4]),
            )
        };

        // Append across block boundaries incrementally: 3 + 5 = 8 tokens for (h=1, l=0),
        // plus distinct data on (h=1, l=1) and (h=2, l=0).
        let (k_h1l0_a, v_h1l0_a) = make_kv(1.0, 0.0, 3);
        let (k_h1l0_b, v_h1l0_b) = make_kv(1.5, 0.0, 5);
        assert_eq!(store.append_tokens(1, 0, &k_h1l0_a, &v_h1l0_a).unwrap(), 3);
        assert_eq!(store.append_tokens(1, 0, &k_h1l0_b, &v_h1l0_b).unwrap(), 8);

        let (k_h1l1, v_h1l1) = make_kv(1.0, 1.0, 6);
        assert_eq!(store.append_tokens(1, 1, &k_h1l1, &v_h1l1).unwrap(), 6);

        let (k_h2l0, v_h2l0) = make_kv(2.0, 0.0, 5);
        assert_eq!(store.append_tokens(2, 0, &k_h2l0, &v_h2l0).unwrap(), 5);

        assert_eq!(store.seq_len(1, 0), 8);
        assert_eq!(store.seq_len(1, 1), 6);
        assert_eq!(store.seq_len(2, 0), 5);

        // Verify asymmetric shapes and isolation across (h=1,l=0), (h=1,l=1), (h=2,l=0).
        let g10 = store.gather_blocks(1, 0, &[0, 1]).unwrap();
        assert_eq!(g10.k_pages.shape(), &[2, 2, 4, 8]);
        assert_eq!(g10.v_pages.shape(), &[2, 2, 4, 4]);
        let g11 = store.gather_blocks(1, 1, &[0, 1]).unwrap();
        assert_eq!(g11.total_seq_len, 6);
        let g20 = store.gather_blocks(2, 0, &[0]).unwrap();
        assert_eq!(g20.total_seq_len, 5);

        let full_k_10 = pmetal_runtime::compat::ops::concatenate_axis(&[&k_h1l0_a, &k_h1l0_b], 2);
        let full_v_10 = pmetal_runtime::compat::ops::concatenate_axis(&[&v_h1l0_a, &v_h1l0_b], 2);
        let p0 = g10.page_map[&0];
        let k_p0 = slice_axis(&g10.k_pages, 0, p0, p0 + 1).reshape(&[2, 4, 8]);
        let v_p0 = slice_axis(&g10.v_pages, 0, p0, p0 + 1).reshape(&[2, 4, 4]);
        let exp_k0 = slice_axis(&full_k_10, 2, 0, 4).reshape(&[2, 4, 8]);
        let exp_v0 = slice_axis(&full_v_10, 2, 0, 4).reshape(&[2, 4, 4]);
        k_p0.eval();
        v_p0.eval();
        exp_k0.eval();
        exp_v0.eval();
        assert_eq!(k_p0.as_slice::<f32>(), exp_k0.as_slice::<f32>());
        assert_eq!(v_p0.as_slice::<f32>(), exp_v0.as_slice::<f32>());

        // Layer 1 of history 1 must match k_h1l1, not k_h1l0.
        let p11 = g11.page_map[&0];
        let k_p11 = slice_axis(&g11.k_pages, 0, p11, p11 + 1).reshape(&[2, 4, 8]);
        let exp_k11 = slice_axis(&k_h1l1, 2, 0, 4).reshape(&[2, 4, 8]);
        k_p11.eval();
        exp_k11.eval();
        assert_eq!(k_p11.as_slice::<f32>(), exp_k11.as_slice::<f32>());

        // Freeing history 2 leaves history 1 intact on both layers.
        store.free_history(2);
        assert_eq!(store.seq_len(2, 0), 0);
        assert_eq!(store.seq_len(1, 0), 8);
        assert_eq!(store.seq_len(1, 1), 6);

        // Out-of-range block ids are ignored; freed/missing histories and mismatched shapes error.
        let empty = store.gather_blocks(1, 0, &[99]).unwrap();
        assert!(empty.page_map.is_empty());
        assert!(store.gather_blocks(2, 0, &[0]).is_err());
        let bad_k = Array::from_slice(&[0.0f32; 2 * 2 * 4], &[1, 2, 2, 4]); // head_dim 4 != 8
        let ok_v = Array::from_slice(&[0.0f32; 2 * 2 * 4], &[1, 2, 2, 4]);
        assert!(store.append_tokens(1, 0, &bad_k, &ok_v).is_err());
    }

    #[test]
    fn gather_blocks_does_not_commit_pool_bindings_on_pread_error_and_free_clears_slot_arrays() {
        let dir = tempfile::tempdir().unwrap();
        let geom = SparseKvGeometry {
            num_kv_heads: 1,
            block_tokens: 4,
            head_dim: 8,
            value_head_dim: 8,
            dtype: Dtype::Float32,
        };
        let mut store = SparseKvOffloadStore::open(dir.path().to_path_buf(), geom, 2).unwrap();
        let kv = Array::from_slice(&[1.0f32; 4 * 8], &[1, 1, 4, 8]);
        store.append_tokens(42, 0, &kv, &kv).unwrap();
        store.append_tokens(42, 0, &kv, &kv).unwrap();
        assert!(store.slot_arrays.iter().any(Option::is_some));

        // Truncate backing file so subsequent pread fails with UnexpectedEof.
        let path = dir.path().join("h42_l0.kvpages");
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        // Force eviction of block 0 by inserting blocks 2 and 3.
        store.pool.free_history(42);
        store.pool.register_history(42);
        assert!(store.gather_blocks(42, 0, &[0]).is_err());
        assert!(
            store
                .pool
                .peek_slot(BlockKey {
                    history_id: 42,
                    layer_idx: 0,
                    block_id: 0,
                })
                .is_none()
        );

        // free_history clears held slot_arrays for that history.
        store.free_history(42);
        assert!(store.slot_arrays.iter().all(Option::is_none));
    }
}
