//! Expert I/O for SSD-offloaded MoE inference.
//!
//! Parallel `pread()` of individual experts from the packed per-layer files
//! (see [`crate::expert_layout`]) into memory the caller provides. Design:
//!
//! - **`pread()` over `mmap()`**: cold reads are several times faster (the DMA
//!   controller streams them), and no page of a file sits mapped into the
//!   process to be faulted in under the GPU's feet.
//! - **`F_RDAHEAD=0` with UBC L2 caching**: decode FDs disable sequential
//!   read-ahead so random expert accesses do not waste NVMe bandwidth while
//!   leaving `F_NOCACHE=0` so clean reclaimable UBC pages act as a free L2
//!   victim cache behind the bounded SLRU cache in [`crate::expert_offload`].
//! - **A persistent thread pool**: workers are spawned once and live until
//!   `Drop`, so a layer pays no thread creation, and demand reads strictly
//!   preempt background prefetch reads.
//!
//! ```text
//! ExpertOffloadContext
//!   ├── ExpertFileManager  — holds per-layer file descriptors
//!   └── ExpertIoPool       — persistent N-thread pread pool (channel-based)
//! ```

use std::collections::VecDeque;
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::expert_layout::ExpertPackLayout;

/// SoC-friendly CPU wait policy for I/O completion handles.
///
/// Active CPU busy-spin on Apple Silicon unified SoCs steals power/thermal
/// headroom from the Metal GPU and throttles GPU clocks by up to −39%.
/// [`WaitPolicy::Passive`] (the default) blocks immediately on OS condvar /
/// channel primitives with zero spin-loop overhead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WaitPolicy {
    /// Immediate passive kernel wait (`Condvar` / `mpsc::Receiver::recv`) —
    /// zero CPU spin, zero GPU clock throttling.
    #[default]
    Passive,
    /// Optional strictly bounded adaptive check before parking passively.
    /// Never performs an unbounded spin loop; caps both check iterations and
    /// total pre-park backoff window (clamped to `<= 250 us`).
    BoundedAdaptive {
        /// Maximum non-blocking poll attempts before parking passively (`<= 8`).
        max_polls: u32,
        /// Maximum microsecond pause budget before parking passively (`<= 250`).
        max_backoff_us: u64,
    },
}

impl WaitPolicy {
    /// Maximum allowed adaptive pre-park microsecond budget (protects GPU clocks).
    pub const MAX_ADAPTIVE_BACKOFF_US: u64 = 250;
    /// Maximum allowed pre-park poll attempts.
    pub const MAX_ADAPTIVE_POLLS: u32 = 8;

    /// Construct a clamped [`WaitPolicy::BoundedAdaptive`] policy.
    pub const fn bounded_adaptive(max_polls: u32, max_backoff_us: u64) -> Self {
        let polls = if max_polls > Self::MAX_ADAPTIVE_POLLS {
            Self::MAX_ADAPTIVE_POLLS
        } else {
            max_polls
        };
        let us = if max_backoff_us > Self::MAX_ADAPTIVE_BACKOFF_US {
            Self::MAX_ADAPTIVE_BACKOFF_US
        } else {
            max_backoff_us
        };
        Self::BoundedAdaptive {
            max_polls: polls,
            max_backoff_us: us,
        }
    }
}

/// Disable sequential read-ahead on random-access decode file descriptors.
///
/// Intentionally leaves `F_NOCACHE=0` so clean, reclaimable unified buffer
/// cache pages act as a free L2 victim cache behind the bounded SLRU expert
/// cache without causing macOS swap growth.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub(crate) fn set_file_rdahead_off(file: &File) {
    use std::os::unix::io::AsRawFd;
    // SAFETY: `file` owns a live open descriptor for the duration of this call;
    // `F_RDAHEAD` takes a single integer flag (`0` = off) with no pointer args.
    unsafe {
        let _ = libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0);
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn set_file_rdahead_off(_file: &File) {}

/// Hint the OS not to populate the unified buffer cache for streaming/probe reads.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub(crate) fn set_file_nocache(file: &File) {
    use std::os::unix::io::AsRawFd;
    // SAFETY: `file` owns a live open descriptor for the duration of this call.
    unsafe {
        let _ = libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn set_file_nocache(_file: &File) {}

/// Queue priority for [`ExpertIoPool`] scatter reads.
///
/// Demand reads (blocking the current forward pass) are always drained strictly
/// ahead of background prefetch reads so speculative I/O cannot stall decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IoPriority {
    /// Foreground read required by the active layer.
    #[default]
    Demand,
    /// Speculative background read that yields to any queued demand work.
    Prefetch,
}

/// Optimal I/O thread count based on device memory bandwidth (QD=8..16 capable).
fn io_thread_count() -> usize {
    match pmetal_metal::context::MetalContext::global().map(|ctx| ctx.properties().device_tier) {
        Ok(pmetal_metal::context::DeviceTier::Base) => 4,
        Ok(pmetal_metal::context::DeviceTier::Pro) => 8,
        Ok(pmetal_metal::context::DeviceTier::Max) => 12,
        Ok(pmetal_metal::context::DeviceTier::Ultra) => 16,
        _ => 8, // fallback
    }
}

/// A pread task sent to a worker thread: `size` bytes at `offset` of `file`
/// into the memory at `dst_addr`.
struct ReadTask {
    file: Arc<File>,
    offset: u64,
    size: usize,
    dst_addr: usize,
    /// Index of the task in its batch, for error messages.
    index: usize,
    result_tx: mpsc::Sender<(usize, std::io::Result<()>)>,
}

#[derive(Default)]
struct PriorityQueues {
    demand: VecDeque<ReadTask>,
    prefetch: VecDeque<ReadTask>,
    closed: bool,
}

struct SharedQueue {
    inner: Mutex<PriorityQueues>,
    cv: Condvar,
}

impl SharedQueue {
    fn new() -> Self {
        Self {
            inner: Mutex::new(PriorityQueues::default()),
            cv: Condvar::new(),
        }
    }

    fn push_batch(&self, priority: IoPriority, tasks: Vec<ReadTask>) -> std::io::Result<usize> {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if q.closed {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "IO pool shut down",
            ));
        }
        let count = tasks.len();
        let target = match priority {
            IoPriority::Demand => &mut q.demand,
            IoPriority::Prefetch => &mut q.prefetch,
        };
        target.extend(tasks);
        drop(q);
        if count == 1 {
            self.cv.notify_one();
        } else if count > 1 {
            self.cv.notify_all();
        }
        Ok(count)
    }

    fn pop(&self, shutdown: &AtomicBool) -> Option<ReadTask> {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(task) = q.demand.pop_front() {
                return Some(task);
            }
            if let Some(task) = q.prefetch.pop_front() {
                return Some(task);
            }
            if q.closed || shutdown.load(Ordering::Relaxed) {
                return None;
            }
            q = self.cv.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn close(&self) {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        q.closed = true;
        drop(q);
        self.cv.notify_all();
    }
}

/// A positional read descriptor for [`ExpertIoPool::submit_scatter_reads`].
#[derive(Debug, Clone)]
pub struct IoReadRequest {
    /// Source file handle.
    pub file: Arc<File>,
    /// Byte offset inside `file`.
    pub offset: u64,
    /// Destination memory address (must stay valid and unaliased until finished).
    pub dst_addr: usize,
    /// Number of bytes to read.
    pub size: usize,
}

/// Handle to an asynchronous batch of `pread` operations submitted to [`ExpertIoPool`].
///
/// Dropping an unfinished handle blocks until every submitted worker read has
/// completed so caller memory is never freed or reused while a worker thread
/// is still writing into it.
pub struct IoBatchHandle {
    result_rx: mpsc::Receiver<(usize, std::io::Result<()>)>,
    submitted: usize,
    received: usize,
    first_error: Option<std::io::Error>,
    finished: bool,
}

impl std::fmt::Debug for IoBatchHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IoBatchHandle")
            .field("submitted", &self.submitted)
            .field("received", &self.received)
            .field("finished", &self.finished)
            .finish()
    }
}

impl IoBatchHandle {
    /// Total number of read requests in this batch.
    pub fn len(&self) -> usize {
        self.submitted
    }

    /// Returns `true` if this batch contains no requests.
    pub fn is_empty(&self) -> bool {
        self.submitted == 0
    }

    fn record_result(&mut self, index: usize, result: std::io::Result<()>) {
        self.received += 1;
        if let Err(e) = result
            && self.first_error.is_none()
        {
            self.first_error = Some(std::io::Error::new(
                e.kind(),
                format!("pread failed for task {index}: {e}"),
            ));
        }
    }

    /// Non-blocking check for batch completion.
    ///
    /// Drains any completions already posted by worker threads. Returns
    /// `Some(result)` once every submitted read has finished, or `None` if
    /// reads are still in flight.
    pub fn try_poll(&mut self) -> Option<std::io::Result<()>> {
        if self.finished {
            return Some(self.first_error.take().map_or(Ok(()), Err));
        }
        while self.received < self.submitted {
            match self.result_rx.try_recv() {
                Ok((index, result)) => self.record_result(index, result),
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    if self.first_error.is_none() {
                        self.first_error = Some(std::io::Error::new(
                            std::io::ErrorKind::BrokenPipe,
                            "IO pool result channel closed",
                        ));
                    }
                    self.received = self.submitted;
                    break;
                }
            }
        }
        if self.received >= self.submitted {
            self.finished = true;
            Some(self.first_error.take().map_or(Ok(()), Err))
        } else {
            None
        }
    }

    /// Block passively until every read in the batch has finished and return the outcome.
    ///
    /// Uses OS channel/condvar parking (zero CPU spin) to preserve Apple Silicon
    /// GPU clock headroom.
    pub fn finish(mut self) -> std::io::Result<()> {
        self.drain_remaining();
        self.finished = true;
        self.first_error.take().map_or(Ok(()), Err)
    }

    /// Alias for [`Self::finish`] emphasizing zero-spin passive completion wait.
    pub fn wait_passive(self) -> std::io::Result<()> {
        self.finish()
    }

    /// Wait passively up to `timeout` for all submitted reads to finish.
    ///
    /// Returns `Some(result)` if the batch completed before the deadline, or
    /// `None` if reads are still in flight (leaving the handle valid to wait
    /// on later without spinning).
    pub fn wait_timeout(&mut self, timeout: Duration) -> Option<std::io::Result<()>> {
        if self.finished {
            return Some(self.first_error.take().map_or(Ok(()), Err));
        }
        let deadline = Instant::now() + timeout;
        while self.received < self.submitted {
            let remaining = deadline.checked_duration_since(Instant::now())?;
            match self.result_rx.recv_timeout(remaining) {
                Ok((index, result)) => self.record_result(index, result),
                Err(mpsc::RecvTimeoutError::Timeout) => return None,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    if self.first_error.is_none() {
                        self.first_error = Some(std::io::Error::new(
                            std::io::ErrorKind::BrokenPipe,
                            "IO pool result channel closed",
                        ));
                    }
                    self.received = self.submitted;
                    break;
                }
            }
        }
        if self.received >= self.submitted {
            self.finished = true;
            Some(self.first_error.take().map_or(Ok(()), Err))
        } else {
            None
        }
    }

    /// Wait for batch completion according to [`WaitPolicy`].
    ///
    /// [`WaitPolicy::Passive`] parks immediately on `recv()`.
    /// [`WaitPolicy::BoundedAdaptive`] uses passive `recv_timeout` micro-windows
    /// (zero CPU spin-loop) capped at [`WaitPolicy::MAX_ADAPTIVE_BACKOFF_US`]
    /// before parking indefinitely on `recv()`.
    pub fn wait_with_policy(mut self, policy: WaitPolicy) -> std::io::Result<()> {
        match policy {
            WaitPolicy::Passive => self.finish(),
            WaitPolicy::BoundedAdaptive {
                max_polls,
                max_backoff_us,
            } => {
                let polls = max_polls.min(WaitPolicy::MAX_ADAPTIVE_POLLS);
                let budget_us = max_backoff_us.min(WaitPolicy::MAX_ADAPTIVE_BACKOFF_US);
                if polls > 0 && budget_us > 0 {
                    let slice_us = (budget_us / u64::from(polls)).max(1);
                    for _ in 0..polls {
                        if let Some(res) = self.wait_timeout(Duration::from_micros(slice_us)) {
                            return res;
                        }
                    }
                }
                self.finish()
            }
        }
    }

    fn drain_remaining(&mut self) {
        while self.received < self.submitted {
            match self.result_rx.recv() {
                Ok((index, result)) => self.record_result(index, result),
                Err(_) => {
                    if self.first_error.is_none() {
                        self.first_error = Some(std::io::Error::new(
                            std::io::ErrorKind::BrokenPipe,
                            "IO pool result channel closed",
                        ));
                    }
                    self.received = self.submitted;
                    break;
                }
            }
        }
    }
}

impl Drop for IoBatchHandle {
    fn drop(&mut self) {
        if !self.finished {
            self.drain_remaining();
            self.finished = true;
        }
    }
}

/// Persistent thread pool for parallel pread() operations with priority-split
/// demand vs. prefetch queues.
///
/// Workers are spawned once at construction and live until `Drop`.
/// Demand reads are strictly dequeued ahead of prefetch reads so speculative
/// I/O cannot stall foreground layers.
pub struct ExpertIoPool {
    workers: Vec<JoinHandle<()>>,
    queue: Arc<SharedQueue>,
    shutdown: Arc<AtomicBool>,
}

impl ExpertIoPool {
    /// Create a new I/O pool with a device-tier-aware number of threads.
    ///
    /// Falls back to inline execution if thread creation is unavailable.
    pub fn new() -> Self {
        Self::with_threads(io_thread_count()).unwrap_or_else(|err| {
            tracing::warn!(error = %err, "failed to spawn expert-io workers; using inline reads");
            Self {
                workers: Vec::new(),
                queue: Arc::new(SharedQueue::new()),
                shutdown: Arc::new(AtomicBool::new(false)),
            }
        })
    }

    /// Create with a specific number of threads.
    pub fn with_threads(num_threads: usize) -> std::io::Result<Self> {
        let queue = Arc::new(SharedQueue::new());
        let shutdown = Arc::new(AtomicBool::new(false));

        let mut workers: Vec<JoinHandle<()>> = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let worker_queue = queue.clone();
            let worker_shutdown = shutdown.clone();

            let handle =
                match std::thread::Builder::new()
                    .name("expert-io".into())
                    .spawn(move || {
                        while let Some(task) = worker_queue.pop(&worker_shutdown) {
                            let result =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    Self::do_pread_into(
                                        &task.file,
                                        task.offset,
                                        task.size,
                                        task.dst_addr,
                                    )
                                }))
                                .unwrap_or_else(|_| {
                                    Err(std::io::Error::other("expert-io worker panicked"))
                                });
                            let _ = task.result_tx.send((task.index, result));
                        }
                    }) {
                    Ok(h) => h,
                    Err(err) => {
                        shutdown.store(true, Ordering::Relaxed);
                        queue.close();
                        for worker in workers.drain(..) {
                            let _ = worker.join();
                        }
                        return Err(err);
                    }
                };

            workers.push(handle);
        }

        Ok(Self {
            workers,
            queue,
            shutdown,
        })
    }

    /// Number of worker threads in this pool (`0` means inline execution).
    pub fn num_threads(&self) -> usize {
        self.workers.len()
    }

    /// Read bytes directly into a caller-provided mutable region.
    #[cfg(unix)]
    #[allow(unsafe_code)]
    fn do_pread_into(
        file: &File,
        offset: u64,
        size: usize,
        dst_addr: usize,
    ) -> std::io::Result<()> {
        if size == 0 {
            return Ok(());
        }
        if dst_addr == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "null destination pointer for non-empty pread",
            ));
        }
        // SAFETY: callers only submit addresses they vouch for as unique,
        // non-null writable regions of at least `size` bytes that stay alive
        // until all results have been collected.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, size) };
        file.read_exact_at(dst, offset)
    }

    #[cfg(not(unix))]
    fn do_pread_into(
        _file: &File,
        _offset: u64,
        size: usize,
        _dst_addr: usize,
    ) -> std::io::Result<()> {
        if size == 0 {
            return Ok(());
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "pread is not available on this platform",
        ))
    }

    /// Submit an asynchronous batch of scatter `pread` requests with explicit
    /// queue [`IoPriority`], returning an [`IoBatchHandle`] immediately.
    ///
    /// # Safety
    /// Every request's `dst_addr` must point to a unique writable region of at
    /// least `size` bytes that stays alive, and is not read or overwritten,
    /// until [`IoBatchHandle::finish`] (or [`IoBatchHandle::try_poll`] returning
    /// `Some`) or dropping the handle completes.
    #[allow(unsafe_code)]
    pub unsafe fn submit_scatter_reads_with_priority(
        &self,
        requests: &[IoReadRequest],
        priority: IoPriority,
    ) -> std::io::Result<IoBatchHandle> {
        let (result_tx, result_rx) = mpsc::channel();
        if requests.is_empty() {
            return Ok(IoBatchHandle {
                result_rx,
                submitted: 0,
                received: 0,
                first_error: None,
                finished: true,
            });
        }

        if self.workers.is_empty() {
            // Inline fallback when pool has zero worker threads.
            let mut first_error = None;
            for (index, req) in requests.iter().enumerate() {
                if let Err(e) = Self::do_pread_into(&req.file, req.offset, req.size, req.dst_addr)
                    && first_error.is_none()
                {
                    first_error = Some(std::io::Error::new(
                        e.kind(),
                        format!("pread failed for task {index}: {e}"),
                    ));
                }
            }
            return Ok(IoBatchHandle {
                result_rx,
                submitted: requests.len(),
                received: requests.len(),
                first_error,
                finished: true,
            });
        }

        let tasks: Vec<ReadTask> = requests
            .iter()
            .enumerate()
            .map(|(index, req)| ReadTask {
                file: req.file.clone(),
                offset: req.offset,
                size: req.size,
                dst_addr: req.dst_addr,
                index,
                result_tx: result_tx.clone(),
            })
            .collect();
        drop(result_tx);

        let submitted = self.queue.push_batch(priority, tasks)?;
        Ok(IoBatchHandle {
            result_rx,
            submitted,
            received: 0,
            first_error: None,
            finished: false,
        })
    }

    /// Submit an asynchronous batch of demand-priority scatter `pread` requests
    /// across arbitrary files, offsets, and sizes, returning an [`IoBatchHandle`]
    /// immediately.
    ///
    /// # Safety
    /// Every request's `dst_addr` must point to a unique writable region of at
    /// least `size` bytes that stays alive, and is not read or overwritten,
    /// until [`IoBatchHandle::finish`] (or [`IoBatchHandle::try_poll`] returning
    /// `Some`) or dropping the handle completes.
    #[allow(unsafe_code)]
    pub unsafe fn submit_scatter_reads(
        &self,
        requests: &[IoReadRequest],
    ) -> std::io::Result<IoBatchHandle> {
        // SAFETY: forwarded directly from caller's contract.
        unsafe { self.submit_scatter_reads_with_priority(requests, IoPriority::Demand) }
    }

    /// Submit a batch of equal-sized reads from one `file` asynchronously and
    /// return an [`IoBatchHandle`] immediately.
    ///
    /// # Safety
    /// Same requirements as [`parallel_read_into_addrs`](Self::parallel_read_into_addrs),
    /// extended until [`IoBatchHandle::finish`] (or drop) completes.
    #[allow(unsafe_code)]
    pub unsafe fn submit_read_into_addrs(
        &self,
        file: &Arc<File>,
        offsets: &[u64],
        dst_addrs: &[usize],
        size: usize,
    ) -> std::io::Result<IoBatchHandle> {
        if offsets.len() != dst_addrs.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "offsets.len()={} != dst_addrs.len()={}",
                    offsets.len(),
                    dst_addrs.len()
                ),
            ));
        }
        let requests: Vec<IoReadRequest> = offsets
            .iter()
            .zip(dst_addrs)
            .map(|(&offset, &dst_addr)| IoReadRequest {
                file: file.clone(),
                offset,
                dst_addr,
                size,
            })
            .collect();
        // SAFETY: caller guarantees disjoint, live writable regions of `size` bytes.
        unsafe { self.submit_scatter_reads(&requests) }
    }

    /// Read `size` bytes at each of `offsets` of `file` into the regions at
    /// `dst_addrs`, in parallel, and return once every read has finished.
    ///
    /// # Safety
    /// Each address must point to a unique writable region of at least `size`
    /// bytes that stays alive, and is not read, until this call returns.
    #[allow(unsafe_code)]
    pub unsafe fn parallel_read_into_addrs(
        &self,
        file: &Arc<File>,
        offsets: &[u64],
        dst_addrs: &[usize],
        size: usize,
    ) -> std::io::Result<()> {
        let n = offsets.len();
        if n != dst_addrs.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("offsets.len()={} != dst_addrs.len()={}", n, dst_addrs.len()),
            ));
        }
        if n == 0 {
            return Ok(());
        }
        // One read needs no hand-off.
        if n == 1 {
            return Self::do_pread_into(file, offsets[0], size, dst_addrs[0]);
        }

        // SAFETY: caller guarantees disjoint, live writable regions of `size` bytes.
        let handle = unsafe { self.submit_read_into_addrs(file, offsets, dst_addrs, size) }?;
        handle.finish()
    }

    /// [`parallel_read_into_addrs`](Self::parallel_read_into_addrs) over
    /// caller-owned slices, which the borrow checker keeps alive and unique.
    pub fn parallel_read_into_slices(
        &self,
        file: &Arc<File>,
        offsets: &[u64],
        targets: &mut [&mut [u8]],
        size: usize,
    ) -> std::io::Result<()> {
        if offsets.len() != targets.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "offsets.len()={} != targets.len()={}",
                    offsets.len(),
                    targets.len()
                ),
            ));
        }
        for (i, target) in targets.iter().enumerate() {
            if target.len() < size {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "target {} too small for read: len={} < size={}",
                        i,
                        target.len(),
                        size
                    ),
                ));
            }
        }
        let dst_addrs: Vec<usize> = targets
            .iter_mut()
            .map(|target| target.as_mut_ptr() as usize)
            .collect();
        // SAFETY: the addresses come from unique `&mut [u8]` of at least `size`
        // bytes, borrowed for this whole call.
        #[allow(unsafe_code)]
        unsafe {
            self.parallel_read_into_addrs(file, offsets, &dst_addrs, size)
        }
    }
}

impl Default for ExpertIoPool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ExpertIoPool {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.queue.close();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

impl std::fmt::Debug for ExpertIoPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertIoPool")
            .field("num_workers", &self.workers.len())
            .finish()
    }
}

/// Manages open file descriptors for packed expert layer files.
#[derive(Debug)]
pub struct ExpertFileManager {
    /// Per-layer file handles (indexed by transformer layer index).
    /// None for layers without MoE.
    files: Vec<Option<Arc<File>>>,
    /// The expert pack layout.
    layout: ExpertPackLayout,
}

impl ExpertFileManager {
    /// Open all layer files for the given layout.
    pub fn open(base_dir: &Path, layout: ExpertPackLayout) -> std::io::Result<Self> {
        let mut files = Vec::with_capacity(layout.num_layers);
        for layer_idx in 0..layout.num_layers {
            if layout.moe_layer_indices.contains(&layer_idx) {
                let path = layout.layer_file_path(base_dir, layer_idx);
                let file = File::open(&path).map_err(|e| {
                    std::io::Error::new(
                        e.kind(),
                        format!("Failed to open {}: {}", path.display(), e),
                    )
                })?;
                // Disable sequential read-ahead while keeping F_NOCACHE=0 so
                // clean reclaimable UBC pages act as a free L2 victim cache.
                set_file_rdahead_off(&file);
                files.push(Some(Arc::new(file)));
            } else {
                files.push(None);
            }
        }

        Ok(Self { files, layout })
    }

    /// Get the Arc file reference for a layer.
    pub fn file_for_layer(&self, layer_idx: usize) -> Option<&Arc<File>> {
        self.files.get(layer_idx).and_then(|f| f.as_ref())
    }

    /// Get the byte offset for a specific expert in a layer file.
    pub fn expert_offset(&self, expert_idx: usize) -> u64 {
        self.layout.expert_offset(expert_idx) as u64
    }

    /// Get the expert record size.
    pub fn expert_size(&self) -> usize {
        self.layout.expert_size
    }

    /// Get a reference to the layout.
    pub fn layout(&self) -> &ExpertPackLayout {
        &self.layout
    }
}

/// Complete expert offload context shared across all MoE layers.
///
/// Holds the file manager, I/O pool, and layout information needed
/// for offloaded expert inference.
#[derive(Debug)]
pub struct ExpertOffloadContext {
    /// File manager with open per-layer file descriptors.
    pub file_manager: ExpertFileManager,
    /// Persistent parallel pread I/O pool (shared with background prefetch).
    pub io_pool: Arc<ExpertIoPool>,
    /// Expert pack layout metadata.
    pub layout: ExpertPackLayout,
}

fn checked_slot_addr(dst: *mut u8, slot: usize, expert_size: usize) -> std::io::Result<usize> {
    let offset = slot.checked_mul(expert_size).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("expert slot offset overflow: slot={slot}, expert_size={expert_size}"),
        )
    })?;
    (dst as usize).checked_add(offset).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "expert destination pointer overflow",
        )
    })
}

impl ExpertOffloadContext {
    /// Create a new offload context from a packed experts directory.
    pub fn new(packed_dir: &Path) -> std::io::Result<Self> {
        let layout = ExpertPackLayout::load(packed_dir)?;

        let file_manager = ExpertFileManager::open(packed_dir, layout.clone())?;

        let io_pool = Arc::new(ExpertIoPool::new());

        Ok(Self {
            file_manager,
            io_pool,
            layout,
        })
    }

    /// Submit asynchronous reads for `expert_indices` of `layer_idx` into `dst`.
    ///
    /// # Safety
    /// `dst` must remain writable for `expert_indices.len() * expert_size` bytes
    /// and untouched by the caller until the returned [`IoBatchHandle`] finishes
    /// or is dropped.
    #[allow(unsafe_code)]
    pub unsafe fn submit_experts_into(
        &self,
        layer_idx: usize,
        expert_indices: &[usize],
        dst: *mut u8,
    ) -> std::io::Result<IoBatchHandle> {
        let file = self.file_manager.file_for_layer(layer_idx).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Layer {} has no MoE expert file", layer_idx),
            )
        })?;

        let expert_size = self.file_manager.expert_size();
        let mut requests = Vec::with_capacity(expert_indices.len());
        for (slot, &expert_idx) in expert_indices.iter().enumerate() {
            if expert_idx >= self.layout.num_experts {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "expert {expert_idx} out of range for {} experts",
                        self.layout.num_experts
                    ),
                ));
            }
            requests.push(IoReadRequest {
                file: file.clone(),
                offset: self.file_manager.expert_offset(expert_idx),
                dst_addr: checked_slot_addr(dst, slot, expert_size)?,
                size: expert_size,
            });
        }
        // SAFETY: the caller vouches for `dst`; the slots are disjoint.
        unsafe { self.io_pool.submit_scatter_reads(&requests) }
    }

    /// Submit asynchronous reads for disjoint `(slot, expert_idx)` pairs of
    /// `layer_idx` into `dst + slot * expert_size`, returning an [`IoBatchHandle`]
    /// immediately so GPU compute on resident hits can overlap NVMe DMA.
    ///
    /// # Safety
    /// Every `slot` must fall within the writable `dst` allocation, all `slot`
    /// indices in `slot_and_expert` must be distinct, and `dst` must stay valid
    /// and untouched by the caller until the returned [`IoBatchHandle`] finishes
    /// or is dropped.
    #[allow(unsafe_code)]
    pub unsafe fn submit_experts_into_slots(
        &self,
        layer_idx: usize,
        slot_and_expert: &[(usize, usize)],
        dst: *mut u8,
    ) -> std::io::Result<IoBatchHandle> {
        if slot_and_expert.is_empty() {
            // SAFETY: submitting an empty slice dereferences no pointers.
            return unsafe { self.io_pool.submit_scatter_reads(&[]) };
        }
        let file = self.file_manager.file_for_layer(layer_idx).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Layer {} has no MoE expert file", layer_idx),
            )
        })?;
        let expert_size = self.file_manager.expert_size();
        let mut seen_slots = std::collections::HashSet::with_capacity(slot_and_expert.len());
        let mut requests = Vec::with_capacity(slot_and_expert.len());
        for &(slot, expert_idx) in slot_and_expert {
            if !seen_slots.insert(slot) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("duplicate destination slot {slot} in expert scatter batch"),
                ));
            }
            if expert_idx >= self.layout.num_experts {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "expert {expert_idx} out of range for {} experts",
                        self.layout.num_experts
                    ),
                ));
            }
            requests.push(IoReadRequest {
                file: file.clone(),
                offset: self.file_manager.expert_offset(expert_idx),
                dst_addr: checked_slot_addr(dst, slot, expert_size)?,
                size: expert_size,
            });
        }
        // SAFETY: slots are verified distinct and caller vouches for live writable `dst`.
        unsafe { self.io_pool.submit_scatter_reads(&requests) }
    }

    /// Alias for [`submit_experts_into_slots`](Self::submit_experts_into_slots).
    ///
    /// # Safety
    /// Same contract as [`submit_experts_into_slots`](Self::submit_experts_into_slots).
    #[allow(unsafe_code)]
    pub unsafe fn read_experts_into_slots_async(
        &self,
        layer_idx: usize,
        slot_and_expert: &[(usize, usize)],
        dst: *mut u8,
    ) -> std::io::Result<IoBatchHandle> {
        // SAFETY: forwarded directly from caller's contract.
        unsafe { self.submit_experts_into_slots(layer_idx, slot_and_expert, dst) }
    }

    /// Read specific `(slot, expert_idx)` pairs of `layer_idx` into `dst + slot * expert_size`.
    ///
    /// # Safety
    /// Every `slot` must fall within the writable `dst` allocation and all
    /// `slot` indices in `slot_and_expert` must be distinct.
    #[allow(unsafe_code)]
    pub unsafe fn read_experts_into_slots(
        &self,
        layer_idx: usize,
        slot_and_expert: &[(usize, usize)],
        dst: *mut u8,
    ) -> std::io::Result<()> {
        if slot_and_expert.is_empty() {
            return Ok(());
        }
        // SAFETY: caller guarantees distinct slots within live writable `dst`.
        unsafe { self.submit_experts_into_slots(layer_idx, slot_and_expert, dst) }?.finish()
    }

    /// Read the records of `expert_indices` of `layer_idx` into the memory at
    /// `dst`, expert `i` at `dst + i * expert_size`, in parallel.
    ///
    /// # Safety
    /// `dst` must be writable for `expert_indices.len() * expert_size` bytes,
    /// and nothing else may touch them until this returns.
    #[allow(unsafe_code)]
    pub unsafe fn read_experts_into(
        &self,
        layer_idx: usize,
        expert_indices: &[usize],
        dst: *mut u8,
    ) -> std::io::Result<()> {
        if expert_indices.len() == 1 {
            let file = self.file_manager.file_for_layer(layer_idx).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("Layer {} has no MoE expert file", layer_idx),
                )
            })?;
            let expert_idx = expert_indices[0];
            if expert_idx >= self.layout.num_experts {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "expert {expert_idx} out of range for {} experts",
                        self.layout.num_experts
                    ),
                ));
            }
            let expert_size = self.file_manager.expert_size();
            let offset = self.file_manager.expert_offset(expert_idx);
            // SAFETY: `dst` covers `expert_size` writable bytes.
            return unsafe {
                self.io_pool
                    .parallel_read_into_addrs(file, &[offset], &[dst as usize], expert_size)
            };
        }
        // SAFETY: the caller vouches for `dst`; the slots are disjoint.
        unsafe { self.submit_experts_into(layer_idx, expert_indices, dst) }?.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn file_with(chunks: &[&[u8]]) -> (tempfile::TempDir, Arc<File>) {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("test.bin");
        let mut file = File::create(&path).unwrap();
        for chunk in chunks {
            file.write_all(chunk).unwrap();
        }
        drop(file);
        (dir, Arc::new(File::open(&path).unwrap()))
    }

    #[test]
    fn reads_land_in_the_slot_their_offset_names() {
        let data: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        let (_dir, file) = file_with(&[&data]);
        let pool = ExpertIoPool::new();

        let mut a = vec![0u8; 512];
        let mut b = vec![0u8; 512];
        let mut targets: Vec<&mut [u8]> = vec![a.as_mut_slice(), b.as_mut_slice()];
        pool.parallel_read_into_slices(&file, &[512, 0], &mut targets, 512)
            .unwrap();
        assert_eq!(a, &data[512..]);
        assert_eq!(b, &data[..512]);
    }

    #[test]
    fn a_single_read_and_an_empty_batch() {
        let (_dir, file) = file_with(&[&[42u8; 128]]);
        let pool = ExpertIoPool::new();
        let mut one = vec![0u8; 128];
        pool.parallel_read_into_slices(&file, &[0], &mut [one.as_mut_slice()], 128)
            .unwrap();
        assert_eq!(one, vec![42u8; 128]);
        pool.parallel_read_into_slices(&file, &[], &mut [], 0)
            .unwrap();
    }

    #[test]
    fn concurrent_callers_each_get_their_own_reads() {
        let (_dir, file) = file_with(&[&[1u8; 256], &[2u8; 256]]);
        let pool = Arc::new(ExpertIoPool::with_threads(2).unwrap());

        let read = |pool: Arc<ExpertIoPool>, file: Arc<File>, offsets: [u64; 2]| {
            std::thread::spawn(move || {
                let mut a = vec![0u8; 256];
                let mut b = vec![0u8; 256];
                let mut targets: Vec<&mut [u8]> = vec![a.as_mut_slice(), b.as_mut_slice()];
                pool.parallel_read_into_slices(&file, &offsets, &mut targets, 256)
                    .unwrap();
                (a[0], b[0])
            })
        };
        let t1 = read(pool.clone(), file.clone(), [0, 256]);
        let t2 = read(pool, file, [256, 0]);
        assert_eq!(t1.join().unwrap(), (1, 2));
        assert_eq!(t2.join().unwrap(), (2, 1));
    }

    #[test]
    fn a_short_target_is_refused() {
        let file = Arc::new(tempfile::tempfile().unwrap());
        let pool = ExpertIoPool::with_threads(1).unwrap();

        let mut short = vec![0u8; 8];
        let mut targets: Vec<&mut [u8]> = vec![short.as_mut_slice()];
        let err = pool
            .parallel_read_into_slices(&file, &[0], &mut targets, 16)
            .unwrap_err();

        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn a_failed_read_is_an_error_after_every_read_has_finished() {
        // One expert past the end of the file: its read fails; the others must
        // still have completed before the error is returned.
        let (_dir, file) = file_with(&[&[9u8; 256]]);
        let pool = ExpertIoPool::with_threads(2).unwrap();
        let mut a = vec![0u8; 128];
        let mut b = vec![0u8; 128];
        let mut c = vec![0u8; 128];
        let mut targets: Vec<&mut [u8]> =
            vec![a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice()];
        let err = pool
            .parallel_read_into_slices(&file, &[0, 4096, 128], &mut targets, 128)
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
        assert_eq!(a, vec![9u8; 128]);
        assert_eq!(c, vec![9u8; 128]);
    }

    #[test]
    #[allow(unsafe_code)]
    fn split_submit_and_finish_overlaps_reads_and_supports_try_poll() {
        let data: Vec<u8> = (0..1024).map(|i| (i % 199) as u8).collect();
        let (_dir, file) = file_with(&[&data]);
        let pool = ExpertIoPool::with_threads(2).unwrap();

        let mut buf_a = vec![0u8; 256];
        let mut buf_b = vec![0u8; 256];
        // SAFETY: both buffers stay live and untouched until `handle.finish()` completes.
        let mut handle = unsafe {
            pool.submit_read_into_addrs(
                &file,
                &[512, 0],
                &[buf_a.as_mut_ptr() as usize, buf_b.as_mut_ptr() as usize],
                256,
            )
        }
        .unwrap();
        assert_eq!(handle.len(), 2);
        assert!(!handle.is_empty());

        // Non-blocking poll is safe to invoke repeatedly before finish().
        if let Some(res) = handle.try_poll() {
            res.unwrap();
        } else {
            handle.finish().unwrap();
        }
        assert_eq!(buf_a, &data[512..768]);
        assert_eq!(buf_b, &data[..256]);
    }

    #[test]
    #[allow(unsafe_code)]
    fn submit_scatter_reads_spans_multiple_files_and_sizes() {
        let (_dir1, file1) = file_with(&[&[11u8; 300]]);
        let (_dir2, file2) = file_with(&[&[22u8; 500]]);
        let pool = ExpertIoPool::with_threads(2).unwrap();

        let mut dst1 = vec![0u8; 128];
        let mut dst2 = vec![0u8; 256];
        let requests = vec![
            IoReadRequest {
                file: file1,
                offset: 64,
                dst_addr: dst1.as_mut_ptr() as usize,
                size: 128,
            },
            IoReadRequest {
                file: file2,
                offset: 100,
                dst_addr: dst2.as_mut_ptr() as usize,
                size: 256,
            },
        ];
        // SAFETY: `dst1` and `dst2` remain alive until `finish()` returns.
        let handle = unsafe { pool.submit_scatter_reads(&requests) }.unwrap();
        handle.finish().unwrap();
        assert_eq!(dst1, vec![11u8; 128]);
        assert_eq!(dst2, vec![22u8; 256]);
    }

    #[test]
    #[allow(unsafe_code)]
    fn dropping_unfinished_handle_drains_workers_before_returning() {
        let (_dir, file) = file_with(&[&[7u8; 1024]]);
        let pool = ExpertIoPool::with_threads(2).unwrap();
        let mut dst = vec![0u8; 512];
        {
            // SAFETY: `dst` outlives the inner scope where the handle is dropped.
            let _handle = unsafe {
                pool.submit_read_into_addrs(
                    &file,
                    &[0, 512],
                    &[dst.as_mut_ptr() as usize, dst[256..].as_mut_ptr() as usize],
                    256,
                )
            }
            .unwrap();
        }
        // By the time `_handle` finishes dropping, all worker writes have landed.
        assert_eq!(dst, vec![7u8; 512]);
    }

    fn packed_fixture(
        num_experts: usize,
        hidden: usize,
        inter: usize,
    ) -> (tempfile::TempDir, ExpertPackLayout) {
        let dir = tempfile::TempDir::new().unwrap();
        let layout = ExpertPackLayout::new(
            "io-test".to_string(),
            2,
            num_experts,
            hidden,
            inter,
            8,
            crate::expert_layout::PackedBits::Four,
            vec![0],
        );
        layout.save(dir.path()).unwrap();
        let path = layout.layer_file_path(dir.path(), 0);
        let mut file = File::create(&path).unwrap();
        for e in 0..num_experts {
            let pattern: Vec<u8> = (0..layout.expert_size)
                .map(|i| ((e * 53 + i * 7) & 0xff) as u8)
                .collect();
            file.write_all(&pattern).unwrap();
        }
        (dir, layout)
    }

    #[test]
    fn open_layer_files_applies_rdahead_off_and_keeps_fd_readable() {
        let (dir, layout) = packed_fixture(2, 16, 8);
        let mgr = ExpertFileManager::open(dir.path(), layout.clone()).unwrap();
        let file = mgr.file_for_layer(0).expect("layer 0 file handle");
        // Verify random-access pread works cleanly after F_RDAHEAD=0.
        let mut buf = vec![0u8; layout.expert_size];
        let pool = ExpertIoPool::with_threads(1).unwrap();
        pool.parallel_read_into_slices(
            file,
            &[mgr.expert_offset(1)],
            &mut [buf.as_mut_slice()],
            layout.expert_size,
        )
        .unwrap();
        assert_eq!(buf[0], 53);
        assert_eq!(buf[1], 60);
    }

    #[test]
    #[allow(unsafe_code)]
    fn submit_experts_into_slots_scatters_disjoint_pairs_async() {
        let (dir, layout) = packed_fixture(4, 16, 8);
        let ctx = ExpertOffloadContext::new(dir.path()).unwrap();
        let esz = layout.expert_size;
        let mut dst = vec![0u8; esz * 4];

        // SAFETY: `dst` spans 4 disjoint slots and stays alive until `finish()` completes.
        let handle =
            unsafe { ctx.submit_experts_into_slots(0, &[(2, 3), (0, 1)], dst.as_mut_ptr()) }
                .unwrap();
        assert_eq!(handle.len(), 2);
        handle.finish().unwrap();

        let expected_e1: Vec<u8> = (0..esz).map(|i| ((53 + i * 7) & 0xff) as u8).collect();
        let expected_e3: Vec<u8> = (0..esz).map(|i| ((3 * 53 + i * 7) & 0xff) as u8).collect();
        assert_eq!(&dst[..esz], expected_e1.as_slice());
        assert!(dst[esz..esz * 2].iter().all(|&b| b == 0));
        assert_eq!(&dst[esz * 2..esz * 3], expected_e3.as_slice());
        assert!(dst[esz * 3..].iter().all(|&b| b == 0));

        // Alias wrapper works identically and validates empty/bounds/duplicate slots.
        let empty = unsafe { ctx.read_experts_into_slots_async(0, &[], dst.as_mut_ptr()) }.unwrap();
        assert!(empty.is_empty());
        empty.finish().unwrap();

        let oob = unsafe { ctx.submit_experts_into_slots(0, &[(0, 4)], dst.as_mut_ptr()) };
        assert_eq!(oob.unwrap_err().kind(), std::io::ErrorKind::InvalidInput);

        let dup = unsafe { ctx.submit_experts_into_slots(0, &[(1, 0), (1, 2)], dst.as_mut_ptr()) };
        assert_eq!(dup.unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn wait_policy_passive_and_bounded_adaptive_complete_without_spinning() {
        assert_eq!(WaitPolicy::default(), WaitPolicy::Passive);
        let clamped = WaitPolicy::bounded_adaptive(1000, 10_000);
        assert_eq!(
            clamped,
            WaitPolicy::BoundedAdaptive {
                max_polls: WaitPolicy::MAX_ADAPTIVE_POLLS,
                max_backoff_us: WaitPolicy::MAX_ADAPTIVE_BACKOFF_US,
            }
        );

        let dir = tempfile::TempDir::new().unwrap();
        let file_path = dir.path().join("io_passive.bin");
        let payload: Vec<u8> = (0..4096).map(|i| (i & 0xff) as u8).collect();
        std::fs::write(&file_path, &payload).unwrap();
        let file = Arc::new(File::open(&file_path).unwrap());
        let pool = ExpertIoPool::with_threads(2).unwrap();

        let mut dst = vec![0u8; 4096];
        #[allow(unsafe_code)]
        let mut handle = unsafe {
            pool.submit_scatter_reads(&[IoReadRequest {
                file: Arc::clone(&file),
                offset: 0,
                dst_addr: dst.as_mut_ptr() as usize,
                size: 4096,
            }])
        }
        .unwrap();
        let timed = handle.wait_timeout(Duration::from_secs(2));
        assert!(matches!(timed, Some(Ok(()))));
        assert_eq!(dst, payload);

        let mut dst2 = vec![0u8; 4096];
        #[allow(unsafe_code)]
        let handle2 = unsafe {
            pool.submit_scatter_reads(&[IoReadRequest {
                file,
                offset: 0,
                dst_addr: dst2.as_mut_ptr() as usize,
                size: 4096,
            }])
        }
        .unwrap();
        handle2
            .wait_with_policy(WaitPolicy::bounded_adaptive(4, 100))
            .unwrap();
        assert_eq!(dst2, payload);
    }
}
