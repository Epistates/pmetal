//! Bounded direct-mapped row cache for disk-backed PLE / Engram embedding tables.
//!
//! - Fixed byte ceiling (`0` disables caching and allocates zero slots).
//! - Direct-mapped slots storing a 64-bit row tag and fixed-size row payload so
//!   index memory stays strictly bounded regardless of the full table's row
//!   universe.
//! - Cache hits copy payload bytes out under the mutex; misses release the
//!   mutex before performing disk reads. Concurrent misses for the same row may
//!   read that row twice rather than serializing all I/O behind the cache lock.
//! - Tracks `hits`, `queries`, `allocated_bytes`, and `payload_bytes_read`.

use std::collections::HashMap;
use std::mem::size_of;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Configuration for [`PleRowCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleRowCacheConfig {
    /// Hard byte ceiling covering row payloads and 64-bit tags (`0` = disabled).
    pub budget_bytes: usize,
    /// Fixed byte size of one cached row payload.
    pub row_bytes: usize,
    /// Optional upper bound on slot count (e.g. the table's total rows so the
    /// cache never allocates more slots than addressable rows).
    pub max_rows: Option<usize>,
}

impl PleRowCacheConfig {
    /// Construct a config from a MiB budget (`0` disables caching).
    pub const fn from_mb(budget_mb: usize, row_bytes: usize) -> Self {
        Self {
            budget_bytes: budget_mb.saturating_mul(1024 * 1024),
            row_bytes,
            max_rows: None,
        }
    }

    /// Cap allocated slots at `max_rows` (typically `table.rows()`).
    pub const fn with_max_rows(mut self, max_rows: usize) -> Self {
        self.max_rows = Some(max_rows);
        self
    }

    /// Byte cost of one direct-mapped slot (payload + 64-bit row tag).
    pub const fn slot_bytes(self) -> Option<usize> {
        self.row_bytes.checked_add(size_of::<u64>())
    }
}

/// Telemetry snapshot for [`PleRowCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PleRowCacheStats {
    /// Number of row lookups satisfied from the cache.
    pub hits: u64,
    /// Total row lookups (typically counted after prefill deduplication).
    pub queries: u64,
    /// Bytes reserved for cached row payloads and 64-bit tags.
    pub allocated_bytes: usize,
    /// Raw payload bytes loaded through cache misses (not physical SSD traffic).
    pub payload_bytes_read: u64,
    /// Number of direct-mapped slots allocated (`0` when disabled).
    pub slots: usize,
    /// Number of direct-mapped collision replacements observed.
    pub evictions: u64,
}

impl PleRowCacheStats {
    /// Cache hit rate in `[0.0, 1.0]`.
    pub fn hit_rate(self) -> f64 {
        if self.queries == 0 {
            0.0
        } else {
            self.hits as f64 / self.queries as f64
        }
    }
}

#[derive(Debug)]
struct PleSlot {
    tag: u64,
    occupied: bool,
    payload: Vec<u8>,
}

/// Bounded direct-mapped row cache safe for concurrent readers.
#[derive(Debug)]
pub struct PleRowCache {
    row_bytes: usize,
    slot_count: usize,
    allocated_bytes: usize,
    slots: Mutex<Vec<PleSlot>>,
    hits: AtomicU64,
    queries: AtomicU64,
    payload_bytes_read: AtomicU64,
    evictions: AtomicU64,
}

impl PleRowCache {
    /// Allocate a bounded direct-mapped cache for fixed-width rows.
    ///
    /// When `budget_bytes == 0`, `row_bytes == 0`, or the budget cannot fit a
    /// single slot, returns a disabled cache with zero allocation.
    pub fn new(config: PleRowCacheConfig) -> Self {
        let slot_cost = config.slot_bytes().unwrap_or(0);
        if config.budget_bytes == 0 || config.row_bytes == 0 || slot_cost == 0 {
            return Self::disabled(config.row_bytes);
        }
        let by_budget = config.budget_bytes / slot_cost;
        let slot_count = match config.max_rows {
            Some(cap) => by_budget.min(cap),
            None => by_budget,
        };
        if slot_count == 0 {
            return Self::disabled(config.row_bytes);
        }
        let Some(allocated_bytes) = slot_count.checked_mul(slot_cost) else {
            return Self::disabled(config.row_bytes);
        };
        let mut slots = Vec::new();
        if slots.try_reserve_exact(slot_count).is_err() {
            return Self::disabled(config.row_bytes);
        }
        for _ in 0..slot_count {
            let mut payload = Vec::new();
            if payload.try_reserve_exact(config.row_bytes).is_err() {
                return Self::disabled(config.row_bytes);
            }
            payload.resize(config.row_bytes, 0);
            slots.push(PleSlot {
                tag: 0,
                occupied: false,
                payload,
            });
        }
        Self {
            row_bytes: config.row_bytes,
            slot_count,
            allocated_bytes,
            slots: Mutex::new(slots),
            hits: AtomicU64::new(0),
            queries: AtomicU64::new(0),
            payload_bytes_read: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    /// Construct a disabled cache that allocates no slot storage.
    pub fn disabled(row_bytes: usize) -> Self {
        Self {
            row_bytes,
            slot_count: 0,
            allocated_bytes: 0,
            slots: Mutex::new(Vec::new()),
            hits: AtomicU64::new(0),
            queries: AtomicU64::new(0),
            payload_bytes_read: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    /// Convenience constructor from a MiB ceiling (`0` disables caching).
    pub fn with_budget_mb(budget_mb: usize, row_bytes: usize, max_rows: Option<usize>) -> Self {
        let mut cfg = PleRowCacheConfig::from_mb(budget_mb, row_bytes);
        cfg.max_rows = max_rows;
        Self::new(cfg)
    }

    /// Whether the cache has at least one allocated slot.
    pub fn is_enabled(&self) -> bool {
        self.slot_count > 0
    }

    /// Byte size of one cached row payload.
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Total number of allocated direct-mapped slots.
    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    /// Exact bytes reserved for payloads and 64-bit tags.
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// Snapshot cumulative cache statistics.
    pub fn stats(&self) -> PleRowCacheStats {
        PleRowCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            queries: self.queries.load(Ordering::Relaxed),
            allocated_bytes: self.allocated_bytes,
            payload_bytes_read: self.payload_bytes_read.load(Ordering::Relaxed),
            slots: self.slot_count,
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }

    /// Reset hit/query/read/eviction counters without clearing cached rows.
    pub fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.queries.store(0, Ordering::Relaxed);
        self.payload_bytes_read.store(0, Ordering::Relaxed);
        self.evictions.store(0, Ordering::Relaxed);
    }

    /// Invalidate all resident slots while retaining the pre-allocated backing buffers.
    pub fn clear(&self) {
        if self.slot_count == 0 {
            return;
        }
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        for slot in slots.iter_mut() {
            slot.occupied = false;
            slot.tag = 0;
        }
    }

    #[inline]
    fn slot_index(&self, row_id: u64) -> usize {
        debug_assert!(self.slot_count > 0);
        // Simple splitmix finalizer avoids stride clustering when callers look up
        // power-of-two-aligned row indices, while keeping lookup O(1).
        let mut z = row_id.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z as usize) % self.slot_count
    }

    /// Probe a single row under the mutex, returning a copied payload on hit.
    pub fn get(&self, row_id: u64) -> Option<Vec<u8>> {
        if self.slot_count == 0 {
            return None;
        }
        self.queries.fetch_add(1, Ordering::Relaxed);
        let idx = self.slot_index(row_id);
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &slots[idx];
        if slot.occupied && slot.tag == row_id {
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(slot.payload.clone())
        } else {
            None
        }
    }

    /// Insert or replace one direct-mapped slot. Ignores payloads whose length
    /// does not match `self.row_bytes`.
    pub fn insert(&self, row_id: u64, payload: &[u8]) {
        if self.slot_count == 0 || payload.len() != self.row_bytes {
            return;
        }
        let idx = self.slot_index(row_id);
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut slots[idx];
        if slot.occupied && slot.tag != row_id {
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
        slot.tag = row_id;
        slot.occupied = true;
        slot.payload.copy_from_slice(payload);
    }

    /// Look up `row_id`; on miss, release the mutex, invoke `loader(row_id)`,
    /// account `payload_bytes_read`, and populate the slot.
    pub fn get_or_load<F, E>(&self, row_id: u64, loader: F) -> Result<Vec<u8>, E>
    where
        F: FnOnce(u64) -> Result<Vec<u8>, E>,
    {
        if self.slot_count == 0 {
            self.queries.fetch_add(1, Ordering::Relaxed);
            let payload = loader(row_id)?;
            self.payload_bytes_read
                .fetch_add(payload.len() as u64, Ordering::Relaxed);
            return Ok(payload);
        }
        if let Some(hit) = self.get(row_id) {
            return Ok(hit);
        }
        // Mutex is released before calling `loader`.
        let payload = loader(row_id)?;
        self.payload_bytes_read
            .fetch_add(payload.len() as u64, Ordering::Relaxed);
        self.insert(row_id, &payload);
        Ok(payload)
    }

    /// Gather a batch of deduplicated `unique_ids` into a tightly packed
    /// `unique_ids.len() * row_bytes` buffer.
    ///
    /// Copies hits under a single short mutex acquisition, releases the mutex,
    /// calls `batch_loader` with the missing row IDs and a contiguous scratch
    /// buffer, then inserts all freshly loaded rows back under the mutex.
    pub fn get_or_load_batch<F, E>(
        &self,
        unique_ids: &[u64],
        dst: &mut [u8],
        batch_loader: F,
    ) -> Result<u64, E>
    where
        F: FnOnce(&[u64], &mut [u8]) -> Result<(), E>,
    {
        let width = self.row_bytes;
        debug_assert_eq!(dst.len(), unique_ids.len() * width);
        if unique_ids.is_empty() || width == 0 {
            return Ok(0);
        }
        if self.slot_count == 0 {
            self.queries
                .fetch_add(unique_ids.len() as u64, Ordering::Relaxed);
            batch_loader(unique_ids, dst)?;
            let bytes = dst.len() as u64;
            self.payload_bytes_read.fetch_add(bytes, Ordering::Relaxed);
            return Ok(bytes);
        }

        self.queries
            .fetch_add(unique_ids.len() as u64, Ordering::Relaxed);
        let mut miss_positions = Vec::new();
        let mut miss_ids = Vec::new();
        let mut hits = 0u64;
        {
            let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            for (pos, &row_id) in unique_ids.iter().enumerate() {
                let slot = &slots[self.slot_index(row_id)];
                if slot.occupied && slot.tag == row_id {
                    let start = pos * width;
                    dst[start..start + width].copy_from_slice(&slot.payload);
                    hits += 1;
                } else {
                    miss_positions.push(pos);
                    miss_ids.push(row_id);
                }
            }
        }
        if hits > 0 {
            self.hits.fetch_add(hits, Ordering::Relaxed);
        }
        if miss_ids.is_empty() {
            return Ok(0);
        }

        // Release mutex completely before disk I/O.
        let mut miss_buf = vec![0u8; miss_ids.len() * width];
        batch_loader(&miss_ids, &mut miss_buf)?;
        let read_bytes = miss_buf.len() as u64;
        self.payload_bytes_read
            .fetch_add(read_bytes, Ordering::Relaxed);

        let mut evictions = 0u64;
        // Deduplicate writes within the miss batch so identical IDs don't self-count.
        let mut inserted: HashMap<u64, ()> = HashMap::with_capacity(miss_ids.len());
        {
            let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            for (i, (&pos, &row_id)) in miss_positions.iter().zip(miss_ids.iter()).enumerate() {
                let src = &miss_buf[i * width..(i + 1) * width];
                let dst_slice = &mut dst[pos * width..(pos + 1) * width];
                dst_slice.copy_from_slice(src);
                if inserted.insert(row_id, ()).is_none() {
                    let slot = &mut slots[self.slot_index(row_id)];
                    if slot.occupied && slot.tag != row_id {
                        evictions += 1;
                    }
                    slot.tag = row_id;
                    slot.occupied = true;
                    slot.payload.copy_from_slice(src);
                }
            }
        }
        if evictions > 0 {
            self.evictions.fetch_add(evictions, Ordering::Relaxed);
        }
        Ok(read_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn zero_budget_disables_cache_without_allocation() {
        let cache = PleRowCache::new(PleRowCacheConfig::from_mb(0, 64));
        assert!(!cache.is_enabled());
        assert_eq!(cache.allocated_bytes(), 0);
        assert_eq!(cache.slot_count(), 0);
        let row = cache
            .get_or_load(7, |_| Ok::<Vec<u8>, ()>(vec![42u8; 64]))
            .unwrap();
        assert_eq!(row, vec![42u8; 64]);
        let stats = cache.stats();
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.queries, 1);
        assert_eq!(stats.payload_bytes_read, 64);
        assert_eq!(stats.allocated_bytes, 0);
    }

    #[test]
    fn budget_caps_at_table_size_and_tracks_hits_and_evictions() {
        let row_bytes = 16usize;
        let slot_cost = row_bytes + size_of::<u64>();
        // Budget allows 100 slots, but table only has 4 rows.
        let capped = PleRowCache::new(PleRowCacheConfig {
            budget_bytes: slot_cost * 100,
            row_bytes,
            max_rows: Some(4),
        });
        assert_eq!(capped.slot_count(), 4);
        assert_eq!(capped.allocated_bytes(), 4 * slot_cost);

        // Single-slot cache forces collision replacement on distinct tags.
        let single = PleRowCache::new(PleRowCacheConfig {
            budget_bytes: slot_cost,
            row_bytes,
            max_rows: None,
        });
        assert_eq!(single.slot_count(), 1);
        let r1 = single
            .get_or_load(1, |id| Ok::<Vec<u8>, ()>(vec![id as u8; row_bytes]))
            .unwrap();
        assert_eq!(r1, vec![1u8; row_bytes]);
        let r1_hit = single
            .get_or_load(1, |_| -> Result<Vec<u8>, ()> {
                panic!("expected cache hit")
            })
            .unwrap();
        assert_eq!(r1_hit, vec![1u8; row_bytes]);
        let r2 = single
            .get_or_load(2, |id| Ok::<Vec<u8>, ()>(vec![id as u8; row_bytes]))
            .unwrap();
        assert_eq!(r2, vec![2u8; row_bytes]);
        let s = single.stats();
        assert_eq!(s.queries, 3);
        assert_eq!(s.hits, 1);
        assert_eq!(s.evictions, 1);
        assert_eq!(s.payload_bytes_read, 2 * row_bytes as u64);
        assert_eq!(s.allocated_bytes, slot_cost);
    }

    #[test]
    fn miss_loader_runs_outside_mutex() {
        let cache = Arc::new(PleRowCache::new(PleRowCacheConfig {
            budget_bytes: 1024,
            row_bytes: 8,
            max_rows: Some(16),
        }));
        let barrier = Arc::new(Barrier::new(2));
        let c1 = Arc::clone(&cache);
        let b1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            c1.get_or_load(10, |_| {
                // If the mutex were held here, the second thread's hit/lookup would deadlock.
                b1.wait();
                Ok::<Vec<u8>, ()>(vec![10u8; 8])
            })
            .unwrap()
        });
        let c2 = Arc::clone(&cache);
        let b2 = Arc::clone(&barrier);
        let t2 = std::thread::spawn(move || {
            c2.get_or_load(11, |_| {
                b2.wait();
                Ok::<Vec<u8>, ()>(vec![11u8; 8])
            })
            .unwrap()
        });
        assert_eq!(t1.join().unwrap(), vec![10u8; 8]);
        assert_eq!(t2.join().unwrap(), vec![11u8; 8]);
        assert_eq!(cache.stats().payload_bytes_read, 16);
    }

    #[test]
    fn batch_lookup_reuses_hits_and_loads_only_misses() {
        let cache = PleRowCache::new(PleRowCacheConfig {
            budget_bytes: 4096,
            row_bytes: 4,
            max_rows: Some(64),
        });
        cache.insert(2, &[2, 2, 2, 2]);
        let mut dst = vec![0u8; 3 * 4];
        let mut requested = Vec::new();
        let read = cache
            .get_or_load_batch(&[1, 2, 3], &mut dst, |misses, out| {
                requested = misses.to_vec();
                for (i, &id) in misses.iter().enumerate() {
                    out[i * 4..(i + 1) * 4].fill(id as u8);
                }
                Ok::<(), ()>(())
            })
            .unwrap();
        assert_eq!(requested, vec![1, 3]);
        assert_eq!(read, 8);
        assert_eq!(dst, vec![1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]);
        let stats = cache.stats();
        assert_eq!(stats.queries, 3);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.payload_bytes_read, 8);

        // Repeat batch: all hits, zero bytes read.
        let mut dst2 = vec![0u8; 3 * 4];
        let read2 = cache
            .get_or_load_batch(&[1, 2, 3], &mut dst2, |_, _| -> Result<(), ()> {
                panic!("all rows should hit cache")
            })
            .unwrap();
        assert_eq!(read2, 0);
        assert_eq!(dst2, dst);
        assert_eq!(cache.stats().hits, 4);
    }
}
