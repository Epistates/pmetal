#![allow(unsafe_code)]

//! Placement sparse heaps (`MTLHeapType::PLACEMENT` + `MTLSparsePageSize256`)
//! for demand-paged KV caches, mirroring `uzu`'s `MetalHeaps`.
//!
//! All macOS 13+ / 15+ heap and sparse-page selectors are resolved dynamically
//! via `AnyClass::get` and `respondsToSelector:` so zero extra `objc2-metal`
//! crate features or hard-linked OS symbols are required.
//!
//! Synchronization with compute command queues runs through a dedicated
//! `sparse_queue` and `sparse_event` (`MTLSharedEvent`), guaranteeing sparse
//! page-table updates complete before dependent compute dispatches start.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, binary_heap, hash_map::Entry};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Bool, ProtocolObject};
use objc2::{msg_send, sel};
use objc2_foundation::NSObjectProtocol;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLDevice, MTLSharedEvent};

use crate::context::MetalContext;
use crate::error::{MetalError, Result};
use crate::metal4_encoder::ByteRangeSet;

/// `MTLHeapTypePlacement` from `Metal/MTLHeap.h`.
pub const MTL_HEAP_TYPE_PLACEMENT: isize = 1;
/// `MTLStorageModePrivate` from `Metal/MTLResource.h`.
pub const MTL_STORAGE_MODE_PRIVATE: usize = 2;
/// `MTLSparsePageSize256` (256 KiB sparse page) from `Metal/MTLResource.h`.
pub const MTL_SPARSE_PAGE_SIZE_256: isize = 103;
/// Byte size of one `MTLSparsePageSize256` physical page (256 KiB).
pub const SPARSE_PAGE_BYTES_256K: usize = 256 * 1024;
/// Default number of 256 KiB pages per backing placement heap (64 MiB/heap).
pub const DEFAULT_PAGES_PER_HEAP: usize = 256;

struct NonfullHeap {
    heap: Retained<AnyObject>,
    heap_id: usize,
    num_free_pages: usize,
}

// SAFETY: `MTLHeap` objects are safe to retain/move across threads; access is
// guarded by `PlacementSparseHeap::inner`'s `Mutex`.
unsafe impl Send for NonfullHeap {}

impl PartialEq for NonfullHeap {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for NonfullHeap {}
impl PartialOrd for NonfullHeap {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for NonfullHeap {
    fn cmp(&self, other: &Self) -> Ordering {
        // Best-fit: prefer the heap with the fewest free pages first.
        self.num_free_pages
            .cmp(&other.num_free_pages)
            .reverse()
            .then(self.heap_id.cmp(&other.heap_id))
    }
}

struct HeapInner {
    free_pages: HashMap<usize, ByteRangeSet>,
    nonfull: BinaryHeap<NonfullHeap>,
    heaps_created: usize,
    allocated_pages: usize,
}

struct SparseSyncState {
    did_ops: bool,
    event_value: u64,
}

/// Demand-paged placement sparse heap allocator (`MTLHeapType::PLACEMENT`,
/// `MTLSparsePageSize256`) with dedicated `sparse_queue` and `sparse_event`.
pub struct PlacementSparseHeap {
    ctx: Arc<MetalContext>,
    sparse_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    sparse_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    sparse_sync: Mutex<SparseSyncState>,
    inner: Mutex<HeapInner>,
    pages_per_heap: usize,
    page_size_bytes: usize,
    peak_pages: AtomicUsize,
    total_alloc_ops: AtomicU64,
    supported: AtomicBool,
}

// SAFETY: All interior mutable Metal heap/queue state is serialized behind
// `Mutex`es or atomics; `MTLCommandQueue` and `MTLSharedEvent` are thread-safe.
unsafe impl Send for PlacementSparseHeap {}
// SAFETY: see above.
unsafe impl Sync for PlacementSparseHeap {}

impl PlacementSparseHeap {
    /// Probe whether `MTLHeapDescriptor` placement sparse heaps with
    /// `MTLSparsePageSize256` are supported on `ctx`'s device/OS.
    #[must_use]
    pub fn is_supported(ctx: &MetalContext) -> bool {
        let Some(desc_cls) = AnyClass::get(c"MTLHeapDescriptor") else {
            return false;
        };
        let device = ctx.device();
        if !device.respondsToSelector(sel!(newHeapWithDescriptor:)) {
            return false;
        }
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: checks selector availability before returning.
            unsafe {
                let desc: Option<Retained<AnyObject>> = msg_send![desc_cls, new];
                let Some(desc) = desc else {
                    return false;
                };
                let has_sparse: Bool =
                    msg_send![&*desc, respondsToSelector: sel!(setSparsePageSize:)];
                let has_compat: Bool = msg_send![
                    &*desc,
                    respondsToSelector: sel!(setMaxCompatiblePlacementSparsePageSize:)
                ];
                let has_type: Bool = msg_send![&*desc, respondsToSelector: sel!(setType:)];
                has_sparse.as_bool() && has_compat.as_bool() && has_type.as_bool()
            }
        })
    }

    /// Create a new [`PlacementSparseHeap`] with `pages_per_heap` 256 KiB pages
    /// per backing `MTLHeap`.
    pub fn new(ctx: Arc<MetalContext>, pages_per_heap: usize) -> Result<Arc<Self>> {
        if pages_per_heap == 0 {
            return Err(MetalError::InvalidConfig(
                "PlacementSparseHeap pages_per_heap must be >= 1".to_string(),
            ));
        }
        let supported = Self::is_supported(&ctx);
        if !supported {
            return Err(MetalError::Unsupported(
                "MTLHeapType::PLACEMENT with MTLSparsePageSize256 unavailable on this device/OS"
                    .to_string(),
            ));
        }
        let device = ctx.device();
        let sparse_queue = device
            .newCommandQueue()
            .ok_or(MetalError::CommandQueueCreation)?;
        let sparse_event = device
            .newSharedEvent()
            .ok_or(MetalError::CommandQueueCreation)?;

        Ok(Arc::new(Self {
            ctx,
            sparse_queue,
            sparse_event,
            sparse_sync: Mutex::new(SparseSyncState {
                did_ops: false,
                event_value: 0,
            }),
            inner: Mutex::new(HeapInner {
                free_pages: HashMap::new(),
                nonfull: BinaryHeap::new(),
                heaps_created: 0,
                allocated_pages: 0,
            }),
            pages_per_heap,
            page_size_bytes: SPARSE_PAGE_BYTES_256K,
            peak_pages: AtomicUsize::new(0),
            total_alloc_ops: AtomicU64::new(0),
            supported: AtomicBool::new(supported),
        }))
    }

    /// Dedicated sparse resource-state command queue.
    #[inline]
    pub fn sparse_queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.sparse_queue
    }

    /// Shared event synchronizing sparse page updates with compute queues.
    #[inline]
    pub fn sparse_event(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
        &self.sparse_event
    }

    /// Size of one physical sparse page in bytes (256 KiB).
    #[inline]
    pub fn page_size_bytes(&self) -> usize {
        self.page_size_bytes
    }

    /// Pages per backing placement heap.
    #[inline]
    pub fn pages_per_heap(&self) -> usize {
        self.pages_per_heap
    }

    /// Number of backing `MTLHeap` objects created so far.
    #[inline]
    pub fn heaps_created(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .heaps_created
    }

    /// Currently leased sparse pages across all heaps.
    #[inline]
    pub fn allocated_pages(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .allocated_pages
    }

    /// High-water mark of simultaneously leased sparse pages.
    #[inline]
    pub fn peak_pages(&self) -> usize {
        self.peak_pages.load(AtomicOrdering::Relaxed)
    }

    /// Whether backing placement sparse heaps are supported.
    #[inline]
    pub fn supported(&self) -> bool {
        self.supported.load(AtomicOrdering::Relaxed)
    }

    /// Mark that sparse mapping operations were encoded on `sparse_queue` and
    /// must be synchronized before the next compute submission.
    pub fn mark_sparse_ops(&self) {
        let mut st = self.sparse_sync.lock().unwrap_or_else(|e| e.into_inner());
        st.did_ops = true;
    }

    /// If sparse mapping ops are pending, advance `sparse_event` on
    /// `sparse_queue` and return the fence value callers must wait for on the
    /// compute queue (`waitForEvent:value:`). Returns `None` if clean.
    pub fn take_pending_sync_value(&self) -> Option<u64> {
        let mut st = self.sparse_sync.lock().unwrap_or_else(|e| e.into_inner());
        if !st.did_ops {
            return None;
        }
        st.did_ops = false;
        st.event_value += 1;
        let val = st.event_value;
        // SAFETY: `sparse_queue` responds to `signalEvent:value:` when using
        // Metal 4 queues or command buffers; for Metal 3 queues we encode a
        // minimal signaling command buffer.
        objc2::rc::autoreleasepool(|_| unsafe {
            let has_q_sig: Bool =
                msg_send![&*self.sparse_queue, respondsToSelector: sel!(signalEvent:value:)];
            if has_q_sig.as_bool() {
                let ev: &ProtocolObject<dyn MTLSharedEvent> = &self.sparse_event;
                let _: () = msg_send![&*self.sparse_queue, signalEvent: ev, value: val];
            } else if let Some(cb) = self.sparse_queue.commandBuffer() {
                let ev: &ProtocolObject<dyn MTLSharedEvent> = &self.sparse_event;
                let _: () = msg_send![&*cb, encodeSignalEvent: ev, value: val];
                cb.commit();
            }
        });
        Some(val)
    }

    fn create_backing_heap(&self) -> Result<Retained<AnyObject>> {
        let desc_cls = AnyClass::get(c"MTLHeapDescriptor").ok_or_else(|| {
            MetalError::Unsupported("MTLHeapDescriptor class unavailable".to_string())
        })?;
        let bytes = self
            .pages_per_heap
            .checked_mul(self.page_size_bytes)
            .ok_or_else(|| MetalError::InvalidConfig("placement heap size overflow".to_string()))?;
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: selectors verified in `is_supported` before creating heap.
            unsafe {
                let desc: Option<Retained<AnyObject>> = msg_send![desc_cls, new];
                let desc = desc.ok_or_else(|| MetalError::BufferCreation {
                    size: bytes,
                    reason: "Failed to allocate MTLHeapDescriptor".to_string(),
                })?;
                let _: () = msg_send![&*desc, setType: MTL_HEAP_TYPE_PLACEMENT];
                let _: () = msg_send![&*desc, setStorageMode: MTL_STORAGE_MODE_PRIVATE];
                let _: () = msg_send![&*desc, setSize: bytes];
                let _: () = msg_send![&*desc, setSparsePageSize: MTL_SPARSE_PAGE_SIZE_256];
                let _: () = msg_send![
                    &*desc,
                    setMaxCompatiblePlacementSparsePageSize: MTL_SPARSE_PAGE_SIZE_256
                ];
                let heap: Option<Retained<AnyObject>> =
                    msg_send![self.ctx.device(), newHeapWithDescriptor: &*desc];
                heap.ok_or_else(|| MetalError::BufferCreation {
                    size: bytes,
                    reason: "device newHeapWithDescriptor returned nil for placement sparse heap"
                        .to_string(),
                })
            }
        })
    }

    /// Lease `count` sparse pages across existing non-full heaps (best-fit) or
    /// freshly allocated backing placement heaps.
    pub fn allocate(self: &Arc<Self>, count: usize) -> Result<Vec<HeapPageLease>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut remaining = count;
        let mut leases = Vec::new();
        let mut inner_guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *inner_guard;

        while remaining > 0
            && let Some(mut top) = inner.nonfull.peek_mut()
        {
            let heap_id = top.heap_id;
            if let Some(free) = inner.free_pages.get_mut(&heap_id) {
                while remaining > 0
                    && let Some((start, end)) = free.first()
                {
                    let avail = (end - start) as usize;
                    let take = avail.min(remaining);
                    let take_end = start + take as u64;
                    free.remove(start, take_end);
                    top.num_free_pages -= take;
                    remaining -= take;
                    inner.allocated_pages += take;
                    leases.push(HeapPageLease {
                        owner: Arc::clone(self),
                        heap: top.heap.clone(),
                        heap_id,
                        start_page: start as usize,
                        page_count: take,
                    });
                }
                if free.is_empty() {
                    inner.free_pages.remove(&heap_id);
                    binary_heap::PeekMut::pop(top);
                }
            } else {
                binary_heap::PeekMut::pop(top);
            }
        }

        while remaining > 0 {
            let heap = self.create_backing_heap()?;
            let heap_id = std::ptr::from_ref(&*heap) as usize;
            inner.heaps_created += 1;
            let take = remaining.min(self.pages_per_heap);
            inner.allocated_pages += take;
            leases.push(HeapPageLease {
                owner: Arc::clone(self),
                heap: heap.clone(),
                heap_id,
                start_page: 0,
                page_count: take,
            });
            if take < self.pages_per_heap {
                let mut free = ByteRangeSet::new();
                free.insert(take as u64, self.pages_per_heap as u64);
                inner.free_pages.insert(heap_id, free);
                inner.nonfull.push(NonfullHeap {
                    heap,
                    heap_id,
                    num_free_pages: self.pages_per_heap - take,
                });
            }
            remaining -= take;
        }

        self.peak_pages
            .fetch_max(inner.allocated_pages, AtomicOrdering::Relaxed);
        self.total_alloc_ops.fetch_add(1, AtomicOrdering::Relaxed);
        drop(inner_guard);
        self.mark_sparse_ops();
        Ok(leases)
    }

    fn free_range(
        &self,
        heap: &Retained<AnyObject>,
        heap_id: usize,
        start_page: usize,
        page_count: usize,
    ) {
        let mut inner_guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *inner_guard;
        inner.allocated_pages = inner.allocated_pages.saturating_sub(page_count);
        let start = start_page as u64;
        let end = (start_page + page_count) as u64;
        match inner.free_pages.entry(heap_id) {
            Entry::Occupied(mut entry) => {
                entry.get_mut().insert(start, end);
                let fully_free = entry.get().first() == Some((0, self.pages_per_heap as u64));
                let mut vec = std::mem::take(&mut inner.nonfull).into_vec();
                if let Some(pos) = vec.iter().position(|h| h.heap_id == heap_id) {
                    if fully_free {
                        vec.swap_remove(pos);
                        entry.remove();
                    } else {
                        vec[pos].num_free_pages += page_count;
                    }
                }
                inner.nonfull.extend(vec);
            }
            Entry::Vacant(entry) => {
                if page_count < self.pages_per_heap {
                    let mut set = ByteRangeSet::new();
                    set.insert(start, end);
                    entry.insert(set);
                    inner.nonfull.push(NonfullHeap {
                        heap: heap.clone(),
                        heap_id,
                        num_free_pages: page_count,
                    });
                }
            }
        }
    }
}

/// RAII lease over a contiguous range of physical pages in a backing
/// `MTLHeapType::PLACEMENT` heap. Returned to the pool automatically on drop.
pub struct HeapPageLease {
    owner: Arc<PlacementSparseHeap>,
    heap: Retained<AnyObject>,
    heap_id: usize,
    start_page: usize,
    page_count: usize,
}

// SAFETY: `MTLHeap` handle is safe to send across threads.
unsafe impl Send for HeapPageLease {}

impl HeapPageLease {
    /// Raw Objective-C `MTLHeap` object reference.
    #[inline]
    pub fn as_objc_heap(&self) -> &AnyObject {
        &self.heap
    }

    /// First leased page index inside the backing heap.
    #[inline]
    pub fn start_page(&self) -> usize {
        self.start_page
    }

    /// Number of contiguous leased pages.
    #[inline]
    pub fn page_count(&self) -> usize {
        self.page_count
    }

    /// Byte offset of the first leased page inside the backing heap.
    #[inline]
    pub fn byte_offset(&self) -> usize {
        self.start_page * self.owner.page_size_bytes
    }

    /// Total byte length covered by this lease.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.page_count * self.owner.page_size_bytes
    }
}

impl Drop for HeapPageLease {
    fn drop(&mut self) {
        self.owner
            .free_range(&self.heap, self.heap_id, self.start_page, self.page_count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_sparse_heap_allocates_coalesces_and_syncs_when_supported() {
        let ctx = MetalContext::global().expect("MetalContext initialization");
        if !PlacementSparseHeap::is_supported(&ctx) {
            return;
        }
        let heaps = match PlacementSparseHeap::new(ctx, 16) {
            Ok(h) => h,
            Err(_) => return,
        };
        assert_eq!(heaps.page_size_bytes(), SPARSE_PAGE_BYTES_256K);
        assert_eq!(heaps.heaps_created(), 0);

        let a = heaps.allocate(6).unwrap();
        assert_eq!(a.iter().map(HeapPageLease::page_count).sum::<usize>(), 6);
        assert_eq!(heaps.allocated_pages(), 6);
        assert_eq!(heaps.heaps_created(), 1);
        assert!(heaps.take_pending_sync_value().is_some());
        assert!(heaps.take_pending_sync_value().is_none());

        let b = heaps.allocate(12).unwrap();
        assert_eq!(b.iter().map(HeapPageLease::page_count).sum::<usize>(), 12);
        assert_eq!(heaps.allocated_pages(), 18);
        assert!(heaps.heaps_created() >= 2);
        assert!(heaps.peak_pages() >= 18);

        drop(a);
        drop(b);
        assert_eq!(heaps.allocated_pages(), 0);
    }
}
