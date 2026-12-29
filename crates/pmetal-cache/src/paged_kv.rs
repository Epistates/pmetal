//! Global exact-LRU KV block pool and layer cache planner.
//!
//! Models MFlashKV (§6.1–6.2):
//!
//! - **Global cross-layer, cross-request pooling**: one exact-LRU pool shared
//!   across all offloaded layers and concurrent request histories avoids the
//!   skewed-layer valleys and stranded idle partitions of per-layer/per-request
//!   caches.
//! - **256-slot chunked cold-to-hot descriptors**: keeps exact recency order
//!   without per-slot linked-list pointer chasing, compacting sparse chunks on
//!   demand.
//! - **Generation-stamped $O(1)$ history invalidation**: freeing a finished
//!   request increments its generation counter so all of its slots become
//!   immediately reclaimable at the cold end without scanning the pool.

use std::collections::{HashMap, HashSet};
use std::fmt;

/// Number of slot positions stored in each cold-to-hot LRU descriptor chunk.
pub const LRU_CHUNK_CAPACITY: usize = 256;

/// Logical identifier for a fixed-size KV block in the global pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockKey {
    /// Request / session history identifier.
    pub history_id: u64,
    /// Decoder layer index.
    pub layer_idx: u32,
    /// Zero-based block index within the layer's sequence.
    pub block_id: u32,
}

/// Physical slot index inside [`GlobalKvBlockPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PoolSlotId(pub u32);

/// Error returned when all slots in [`GlobalKvBlockPool`] are pinned or
/// protected by the active layer plan and no cold slot can be evicted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolExhausted {
    /// Total slot capacity of the pool.
    pub capacity_slots: usize,
    /// Number of slots currently pinned or protected in the active step.
    pub unavailable_slots: usize,
}

impl fmt::Display for PoolExhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "global KV block pool exhausted ({} of {} slots pinned/protected)",
            self.unavailable_slots, self.capacity_slots
        )
    }
}

impl std::error::Error for PoolExhausted {}

/// Cache miss produced by [`GlobalKvBlockPool::plan_layer`] or
/// [`GlobalKvBlockPool::install_warmup_blocks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockMiss {
    /// Logical key that missed and must be populated into `slot`.
    pub key: BlockKey,
    /// Reserved physical slot where the caller should write or load `key`.
    pub slot: PoolSlotId,
    /// Previous valid key evicted from `slot`, if any.
    pub evicted: Option<BlockKey>,
}

/// Planned physical slot assignments and SSD miss batch for one layer step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlan {
    /// Deduplicated `(block_id, slot)` mapping in first-seen request order.
    pub slot_map: Vec<(u32, PoolSlotId)>,
    /// Blocks that missed the pool and must be fetched into their reserved slots.
    pub misses: Vec<BlockMiss>,
    /// Number of distinct blocks served directly from the pool.
    pub hits: usize,
}

/// Runtime statistics for [`GlobalKvBlockPool`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GlobalPoolStats {
    /// Configured capacity in block slots.
    pub capacity_slots: usize,
    /// Currently live (non-stale) slots in the pool.
    pub used_slots: usize,
    /// Slots currently pinned out of the LRU chain.
    pub pinned_slots: usize,
    /// Cumulative block hits across `plan_layer` calls.
    pub hits: u64,
    /// Cumulative block misses across `plan_layer` calls.
    pub misses: u64,
    /// Cumulative evictions of valid blocks.
    pub evictions: u64,
    /// Number of cold-to-hot chunk compactions performed.
    pub compactions: u64,
}

impl GlobalPoolStats {
    /// Fraction of requested distinct blocks served from the pool.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

#[derive(Debug, Clone)]
struct LruChunk {
    slots: Vec<PoolSlotId>,
    live_mask: [u64; 4],
    live_count: u16,
}

impl LruChunk {
    fn new() -> Self {
        Self {
            slots: Vec::with_capacity(LRU_CHUNK_CAPACITY),
            live_mask: [0; 4],
            live_count: 0,
        }
    }

    fn is_full(&self) -> bool {
        self.slots.len() >= LRU_CHUNK_CAPACITY
    }

    fn push(&mut self, slot: PoolSlotId) -> u8 {
        let pos = self.slots.len();
        debug_assert!(pos < LRU_CHUNK_CAPACITY);
        self.slots.push(slot);
        self.live_mask[pos / 64] |= 1u64 << (pos % 64);
        self.live_count += 1;
        pos as u8
    }

    fn remove_pos(&mut self, pos: u8) {
        let p = pos as usize;
        let word = p / 64;
        let bit = 1u64 << (p % 64);
        if (self.live_mask[word] & bit) != 0 {
            self.live_mask[word] &= !bit;
            self.live_count = self.live_count.saturating_sub(1);
        }
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.live_mask = [0; 4];
        self.live_count = 0;
    }
}

const NO_SLOT: u32 = u32::MAX;
const FLAG_OCCUPIED: u8 = 1;
const FLAG_PINNED: u8 = 2;
const FLAG_IN_LRU: u8 = 4;
const STACK_DEDUP_CAP: usize = 64;

#[derive(Debug, Clone, Copy)]
struct SlotMeta {
    history_id: u64,
    generation: u64,
    layer_idx: u32,
    block_id: u32,
    /// `chunk_idx` while `FLAG_IN_LRU` is set; `pin_prev` while `FLAG_PINNED` is set.
    link_a: u32,
    /// `pin_next` while `FLAG_PINNED` is set; `free_next` while on the free list.
    link_b: u32,
    mark: u32,
    pos_in_chunk: u8,
    flags: u8,
}

impl Default for SlotMeta {
    fn default() -> Self {
        Self {
            history_id: 0,
            generation: 0,
            layer_idx: 0,
            block_id: 0,
            link_a: NO_SLOT,
            link_b: NO_SLOT,
            mark: 0,
            pos_in_chunk: 0,
            flags: 0,
        }
    }
}

impl SlotMeta {
    #[inline]
    fn key(self) -> Option<BlockKey> {
        if (self.flags & FLAG_OCCUPIED) != 0 {
            Some(BlockKey {
                history_id: self.history_id,
                layer_idx: self.layer_idx,
                block_id: self.block_id,
            })
        } else {
            None
        }
    }

    #[inline]
    fn is_pinned(self) -> bool {
        (self.flags & FLAG_PINNED) != 0
    }

    #[inline]
    fn is_in_lru(self) -> bool {
        (self.flags & FLAG_IN_LRU) != 0
    }
}

#[derive(Debug, Clone, Copy)]
struct HistoryEntry {
    generation: u64,
    pinned_head: u32,
}

#[inline]
fn hash_key(key: BlockKey) -> usize {
    let mut h = key
        .history_id
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((key.layer_idx as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ (key.block_id as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h ^ (h >> 31)) as usize
}

/// Global exact-LRU block pool shared across all offloaded layers and active
/// request histories.
#[derive(Debug)]
pub struct GlobalKvBlockPool {
    capacity_slots: usize,
    slots: Vec<SlotMeta>,
    current_mark: u32,
    chunks: Vec<LruChunk>,
    /// Reusable chunk allocations kept after compaction to avoid churn.
    spare_chunks: Vec<LruChunk>,
    /// Reusable temporary outer Vec used during compaction.
    compact_chunks: Vec<LruChunk>,
    /// Open-addressed linear-probing table storing `slot + 1` (`0` = empty).
    key_table: Vec<u32>,
    /// Next never-allocated slot index (`0..capacity_slots`).
    next_fresh_slot: u32,
    /// Intrusive singly-linked list head of reclaimed free slots (via `link_b`).
    free_head: u32,
    /// Active histories with generation token and intrusive pinned-list head.
    histories: HashMap<u64, HistoryEntry>,
    /// Reusable scratch buffer for large batches (`len > STACK_DEDUP_CAP`).
    scratch_resolved: Vec<(u32, u32)>,
    /// Reusable dedup set used only for large batches (`len > STACK_DEDUP_CAP`).
    scratch_seen: HashSet<u32>,
    next_generation: u64,
    used_slots: usize,
    pinned_slots: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
    compactions: u64,
}

impl GlobalKvBlockPool {
    /// Create a global exact-LRU block pool with `capacity_slots` fixed slots.
    pub fn new(capacity_slots: usize) -> Self {
        let cap = capacity_slots.max(1);
        let slots = vec![SlotMeta::default(); cap];
        let table_cap = (cap + (cap >> 2) + 1).max(8).next_power_of_two();
        Self {
            capacity_slots: cap,
            slots,
            current_mark: 0,
            chunks: Vec::new(),
            spare_chunks: Vec::new(),
            compact_chunks: Vec::new(),
            key_table: vec![0u32; table_cap],
            next_fresh_slot: 0,
            free_head: NO_SLOT,
            histories: HashMap::new(),
            scratch_resolved: Vec::new(),
            scratch_seen: HashSet::new(),
            next_generation: 1,
            used_slots: 0,
            pinned_slots: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            compactions: 0,
        }
    }

    #[inline]
    fn table_lookup(&self, key: BlockKey) -> Option<PoolSlotId> {
        let mask = self.key_table.len() - 1;
        let mut idx = hash_key(key) & mask;
        loop {
            let entry = self.key_table[idx];
            if entry == 0 {
                return None;
            }
            let s = (entry - 1) as usize;
            let meta = self.slots[s];
            if (meta.flags & FLAG_OCCUPIED) != 0
                && meta.history_id == key.history_id
                && meta.layer_idx == key.layer_idx
                && meta.block_id == key.block_id
            {
                return Some(PoolSlotId(s as u32));
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn table_insert(&mut self, key: BlockKey, slot: PoolSlotId) {
        let mask = self.key_table.len() - 1;
        let mut idx = hash_key(key) & mask;
        let target = slot.0 + 1;
        loop {
            let entry = self.key_table[idx];
            if entry == 0 || entry == target {
                self.key_table[idx] = target;
                return;
            }
            let meta = self.slots[(entry - 1) as usize];
            if (meta.flags & FLAG_OCCUPIED) != 0
                && meta.history_id == key.history_id
                && meta.layer_idx == key.layer_idx
                && meta.block_id == key.block_id
            {
                self.key_table[idx] = target;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn table_remove(&mut self, key: BlockKey, slot: PoolSlotId) {
        let mask = self.key_table.len() - 1;
        let mut idx = hash_key(key) & mask;
        let target = slot.0 + 1;
        loop {
            let entry = self.key_table[idx];
            if entry == 0 {
                return;
            }
            if entry == target {
                break;
            }
            idx = (idx + 1) & mask;
        }
        // Backward-shift subsequent entries in the cluster to avoid tombstones.
        let mut hole = idx;
        let mut scan = (hole + 1) & mask;
        loop {
            let entry = self.key_table[scan];
            if entry == 0 {
                self.key_table[hole] = 0;
                return;
            }
            let meta = self.slots[(entry - 1) as usize];
            let ideal = hash_key(BlockKey {
                history_id: meta.history_id,
                layer_idx: meta.layer_idx,
                block_id: meta.block_id,
            }) & mask;
            let dist_scan = scan.wrapping_sub(ideal) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            if dist_hole < dist_scan {
                self.key_table[hole] = entry;
                hole = scan;
            }
            scan = (scan + 1) & mask;
        }
    }

    fn next_mark(&mut self) -> u32 {
        if self.current_mark == u32::MAX {
            for slot in &mut self.slots {
                slot.mark = 0;
            }
            self.current_mark = 1;
        } else {
            self.current_mark += 1;
        }
        self.current_mark
    }

    /// Configured total capacity in slots.
    pub fn capacity_slots(&self) -> usize {
        self.capacity_slots
    }

    /// Current pool statistics snapshot.
    pub fn stats(&self) -> GlobalPoolStats {
        GlobalPoolStats {
            capacity_slots: self.capacity_slots,
            used_slots: self.used_slots,
            pinned_slots: self.pinned_slots,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            compactions: self.compactions,
        }
    }

    /// Ensure `history_id` has an active generation token and return it.
    pub fn register_history(&mut self, history_id: u64) -> u64 {
        if let Some(entry) = self.histories.get(&history_id) {
            return entry.generation;
        }
        let generation = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);
        self.histories.insert(
            history_id,
            HistoryEntry {
                generation,
                pinned_head: NO_SLOT,
            },
        );
        generation
    }

    /// Invalidate all blocks belonging to `history_id` in $O(1)$ time for
    /// unpinned slots and immediately reclaim any pinned slots for reuse.
    ///
    /// Unpinned stale slots remain in the LRU chain until evicted or reclaimed
    /// on access, avoiding any full-pool scan on session teardown, while pinned
    /// slots (which are detached from the LRU chain) are reclaimed right away
    /// so pool capacity and `pinned_slots` never leak.
    pub fn free_history(&mut self, history_id: u64) {
        let Some(entry) = self.histories.remove(&history_id) else {
            self.next_generation = self.next_generation.saturating_add(1);
            return;
        };
        let mut cur = entry.pinned_head;
        // Advance generation monotonically so re-registering the same ID later
        // never aliases stale slots.
        self.next_generation = self.next_generation.saturating_add(1);
        while cur != NO_SLOT {
            let next = self.slots[cur as usize].link_b;
            self.slots[cur as usize].link_a = NO_SLOT;
            self.slots[cur as usize].link_b = NO_SLOT;
            self.reclaim_stale_slot(PoolSlotId(cur));
            cur = next;
        }
    }

    fn track_pinned(&mut self, history_id: u64, slot: PoolSlotId) {
        let s = slot.0;
        let old_head = if let Some(entry) = self.histories.get_mut(&history_id) {
            let prev = entry.pinned_head;
            entry.pinned_head = s;
            prev
        } else {
            NO_SLOT
        };
        let meta = &mut self.slots[s as usize];
        meta.link_a = NO_SLOT;
        meta.link_b = old_head;
        if old_head != NO_SLOT {
            self.slots[old_head as usize].link_a = s;
        }
    }

    fn untrack_pinned(&mut self, history_id: u64, slot: PoolSlotId) {
        let s = slot.0;
        let (prev, next) = {
            let meta = &mut self.slots[s as usize];
            let p = meta.link_a;
            let n = meta.link_b;
            meta.link_a = NO_SLOT;
            meta.link_b = NO_SLOT;
            (p, n)
        };
        if prev != NO_SLOT {
            self.slots[prev as usize].link_b = next;
        } else if let Some(entry) = self.histories.get_mut(&history_id) {
            entry.pinned_head = next;
        }
        if next != NO_SLOT {
            self.slots[next as usize].link_a = prev;
        }
    }

    #[inline]
    fn is_slot_live(&self, slot: PoolSlotId) -> bool {
        let meta = self.slots[slot.0 as usize];
        if (meta.flags & FLAG_OCCUPIED) == 0 {
            return false;
        }
        self.histories
            .get(&meta.history_id)
            .is_some_and(|h| h.generation == meta.generation)
    }

    fn detach_from_lru(&mut self, slot: PoolSlotId) {
        let meta = &mut self.slots[slot.0 as usize];
        if (meta.flags & FLAG_IN_LRU) != 0 {
            if let Some(chunk) = self.chunks.get_mut(meta.link_a as usize) {
                chunk.remove_pos(meta.pos_in_chunk);
            }
            meta.flags &= !FLAG_IN_LRU;
            meta.link_a = NO_SLOT;
        }
    }

    fn alloc_chunk(&mut self) -> LruChunk {
        if let Some(mut chunk) = self.spare_chunks.pop() {
            chunk.clear();
            chunk
        } else {
            LruChunk::new()
        }
    }

    fn append_to_hot_end(&mut self, slot: PoolSlotId) {
        debug_assert!(!self.slots[slot.0 as usize].is_in_lru());
        debug_assert!(!self.slots[slot.0 as usize].is_pinned());
        if self.chunks.last().is_none_or(LruChunk::is_full) {
            let chunk = self.alloc_chunk();
            self.chunks.push(chunk);
        }
        let chunk_idx = (self.chunks.len() - 1) as u32;
        let pos = self
            .chunks
            .last_mut()
            .expect("chunk pushed when empty or full")
            .push(slot);
        let meta = &mut self.slots[slot.0 as usize];
        meta.link_a = chunk_idx;
        meta.pos_in_chunk = pos;
        meta.flags |= FLAG_IN_LRU;
        self.maybe_compact();
    }

    fn move_to_hot_end(&mut self, slot: PoolSlotId) {
        if self.slots[slot.0 as usize].is_pinned() {
            return;
        }
        self.detach_from_lru(slot);
        self.append_to_hot_end(slot);
    }

    fn maybe_compact(&mut self) {
        let threshold = self.capacity_slots.div_ceil(LRU_CHUNK_CAPACITY).max(1) * 2 + 2;
        if self.chunks.len() <= threshold {
            return;
        }
        let mut old_chunks = std::mem::take(&mut self.chunks);
        let mut compacted = std::mem::take(&mut self.compact_chunks);
        compacted.clear();
        for mut chunk in old_chunks.drain(..) {
            if chunk.live_count == 0 {
                chunk.clear();
                self.spare_chunks.push(chunk);
                continue;
            }
            for (pos, &slot) in chunk.slots.iter().enumerate() {
                let word = pos / 64;
                let bit = 1u64 << (pos % 64);
                if (chunk.live_mask[word] & bit) == 0 {
                    continue;
                }
                if compacted.last().is_none_or(LruChunk::is_full) {
                    let next = self.spare_chunks.pop().map_or_else(LruChunk::new, |mut c| {
                        c.clear();
                        c
                    });
                    compacted.push(next);
                }
                let new_chunk_idx = (compacted.len() - 1) as u32;
                let new_pos = compacted
                    .last_mut()
                    .expect("chunk pushed when empty or full")
                    .push(slot);
                let meta = &mut self.slots[slot.0 as usize];
                meta.link_a = new_chunk_idx;
                meta.pos_in_chunk = new_pos;
                meta.flags |= FLAG_IN_LRU;
            }
            chunk.clear();
            self.spare_chunks.push(chunk);
        }
        self.chunks = compacted;
        self.compact_chunks = old_chunks;
        self.compactions += 1;
    }

    fn reclaim_stale_slot(&mut self, slot: PoolSlotId) {
        self.detach_from_lru(slot);
        let (old_key, was_pinned) = {
            let meta = self.slots[slot.0 as usize];
            (meta.key(), meta.is_pinned())
        };
        if let Some(old_key) = old_key {
            self.table_remove(old_key, slot);
            if was_pinned {
                self.untrack_pinned(old_key.history_id, slot);
            }
            self.used_slots = self.used_slots.saturating_sub(1);
        }
        {
            let meta = &mut self.slots[slot.0 as usize];
            meta.flags &= !(FLAG_OCCUPIED | FLAG_PINNED);
            meta.generation = 0;
        }
        if was_pinned {
            self.pinned_slots = self.pinned_slots.saturating_sub(1);
        }
        let prev_free = self.free_head;
        self.slots[slot.0 as usize].link_b = prev_free;
        self.free_head = slot.0;
    }

    fn claim_slot(
        &mut self,
        protected_mark: u32,
        protected_count: usize,
    ) -> Result<(PoolSlotId, Option<BlockKey>), PoolExhausted> {
        if self.free_head != NO_SLOT {
            let free = self.free_head;
            self.free_head = self.slots[free as usize].link_b;
            self.slots[free as usize].link_b = NO_SLOT;
            return Ok((PoolSlotId(free), None));
        }
        if (self.next_fresh_slot as usize) < self.capacity_slots {
            let slot = PoolSlotId(self.next_fresh_slot);
            self.next_fresh_slot += 1;
            return Ok((slot, None));
        }

        // Scan chunks cold-to-hot without popping protected entries: stale slots
        // are reclaimed immediately and the coldest live non-protected slot is
        // evicted in exact recency order.
        for chunk_idx in 0..self.chunks.len() {
            if self.chunks[chunk_idx].live_count == 0 {
                continue;
            }
            for w in 0..4 {
                let mut mask = self.chunks[chunk_idx].live_mask[w];
                while mask != 0 {
                    let tz = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let pos = w * 64 + tz;
                    let slot = self.chunks[chunk_idx].slots[pos];
                    if !self.is_slot_live(slot) {
                        self.chunks[chunk_idx].remove_pos(pos as u8);
                        let old_key = self.slots[slot.0 as usize].key();
                        if let Some(k) = old_key {
                            self.table_remove(k, slot);
                            self.used_slots = self.used_slots.saturating_sub(1);
                        }
                        let meta = &mut self.slots[slot.0 as usize];
                        meta.flags &= !(FLAG_OCCUPIED | FLAG_IN_LRU);
                        meta.link_a = NO_SLOT;
                        meta.generation = 0;
                        return Ok((slot, None));
                    }
                    if protected_mark != 0 && self.slots[slot.0 as usize].mark == protected_mark {
                        continue;
                    }
                    self.chunks[chunk_idx].remove_pos(pos as u8);
                    let old_key = self.slots[slot.0 as usize].key();
                    if let Some(k) = old_key {
                        self.table_remove(k, slot);
                        self.used_slots = self.used_slots.saturating_sub(1);
                        self.evictions += 1;
                    }
                    let meta = &mut self.slots[slot.0 as usize];
                    meta.flags &= !(FLAG_OCCUPIED | FLAG_IN_LRU);
                    meta.link_a = NO_SLOT;
                    meta.generation = 0;
                    return Ok((slot, old_key));
                }
            }
        }

        Err(PoolExhausted {
            capacity_slots: self.capacity_slots,
            unavailable_slots: self.pinned_slots + protected_count,
        })
    }

    fn assign_slot(&mut self, slot: PoolSlotId, key: BlockKey, generation: u64, pinned: bool) {
        let meta = &mut self.slots[slot.0 as usize];
        meta.history_id = key.history_id;
        meta.generation = generation;
        meta.layer_idx = key.layer_idx;
        meta.block_id = key.block_id;
        meta.link_a = NO_SLOT;
        meta.link_b = NO_SLOT;
        meta.flags = FLAG_OCCUPIED | if pinned { FLAG_PINNED } else { 0 };
        self.table_insert(key, slot);
        self.used_slots += 1;
        if pinned {
            self.pinned_slots += 1;
            self.track_pinned(key.history_id, slot);
        } else {
            self.append_to_hot_end(slot);
        }
    }

    /// Look up `key` if it is currently live in the pool without updating recency.
    pub fn peek_slot(&self, key: BlockKey) -> Option<PoolSlotId> {
        let slot = self.table_lookup(key)?;
        if self.is_slot_live(slot) {
            Some(slot)
        } else {
            None
        }
    }

    /// Pin an existing live block out of the LRU eviction chain.
    pub fn pin_block(&mut self, key: BlockKey) -> bool {
        let Some(slot) = self.table_lookup(key) else {
            return false;
        };
        if !self.is_slot_live(slot) {
            self.reclaim_stale_slot(slot);
            return false;
        }
        if !self.slots[slot.0 as usize].is_pinned() {
            self.detach_from_lru(slot);
            self.slots[slot.0 as usize].flags |= FLAG_PINNED;
            self.pinned_slots += 1;
            self.track_pinned(key.history_id, slot);
        }
        true
    }

    /// Unpin a live block and place it at the hot end of the LRU chain.
    pub fn unpin_block(&mut self, key: BlockKey) -> bool {
        let Some(slot) = self.table_lookup(key) else {
            return false;
        };
        if !self.is_slot_live(slot) {
            self.reclaim_stale_slot(slot);
            return false;
        }
        if self.slots[slot.0 as usize].is_pinned() {
            self.slots[slot.0 as usize].flags &= !FLAG_PINNED;
            self.pinned_slots = self.pinned_slots.saturating_sub(1);
            self.untrack_pinned(key.history_id, slot);
            self.append_to_hot_end(slot);
        }
        true
    }

    /// Insert a newly generated block (or promote if already present), returning
    /// `(slot, evicted_key)`.
    pub fn insert_or_touch(
        &mut self,
        key: BlockKey,
        pinned: bool,
    ) -> Result<(PoolSlotId, Option<BlockKey>), PoolExhausted> {
        let generation = self.register_history(key.history_id);
        if let Some(slot) = self.table_lookup(key) {
            if self.is_slot_live(slot) {
                if pinned {
                    self.pin_block(key);
                } else if self.slots[slot.0 as usize].is_pinned() {
                    self.unpin_block(key);
                } else {
                    self.move_to_hot_end(slot);
                }
                return Ok((slot, None));
            }
            self.reclaim_stale_slot(slot);
        }
        let (slot, evicted) = self.claim_slot(0, 0)?;
        self.assign_slot(slot, key, generation, pinned);
        Ok((slot, evicted))
    }

    /// Reclaim a specific live or stale key from the pool, freeing its slot.
    pub fn remove_key(&mut self, key: BlockKey) -> bool {
        let Some(slot) = self.table_lookup(key) else {
            return false;
        };
        self.reclaim_stale_slot(slot);
        true
    }

    fn probe_slice(
        &self,
        history_id: u64,
        layer_idx: u32,
        resolved: &mut [(u32, u32)],
    ) -> (usize, usize) {
        let mut hits = 0usize;
        let mut pinned_hits = 0usize;
        for entry in resolved.iter_mut() {
            let key = BlockKey {
                history_id,
                layer_idx,
                block_id: entry.0,
            };
            if let Some(slot) = self.table_lookup(key)
                && self.is_slot_live(slot)
            {
                if self.slots[slot.0 as usize].is_pinned() {
                    pinned_hits += 1;
                }
                hits += 1;
                entry.1 = slot.0;
            }
        }
        (hits, pinned_hits)
    }

    fn promote_slice(&mut self, mark: u32, resolved: &[(u32, u32)]) -> usize {
        let mut protected_count = 0usize;
        for &(_, slot_raw) in resolved {
            if slot_raw == NO_SLOT {
                continue;
            }
            let slot = PoolSlotId(slot_raw);
            self.move_to_hot_end(slot);
            if !self.slots[slot.0 as usize].is_pinned() && self.slots[slot.0 as usize].mark != mark
            {
                self.slots[slot.0 as usize].mark = mark;
                protected_count += 1;
            }
        }
        protected_count
    }

    fn dedup_into_stack(requested: &[u32], out: &mut [(u32, u32); STACK_DEDUP_CAP]) -> usize {
        let mut n = 0usize;
        for &blk in requested {
            if !out[..n].iter().any(|&(b, _)| b == blk) {
                out[n] = (blk, NO_SLOT);
                n += 1;
            }
        }
        n
    }

    fn dedup_into_scratch(&mut self, requested_blocks: &[u32]) {
        self.scratch_resolved.clear();
        self.scratch_seen.clear();
        for &blk in requested_blocks {
            if self.scratch_seen.insert(blk) {
                self.scratch_resolved.push((blk, NO_SLOT));
            }
        }
    }

    /// Plan one layer's deduplicated block table and SSD miss batch in three stages
    /// (Resolve -> Access -> Emit).
    ///
    /// Hits in this call are promoted to the hot end and protected so misses in
    /// the same `plan_layer` invocation can never evict them. On
    /// [`PoolExhausted`], no slots, LRU order, or statistics are mutated.
    pub fn plan_layer(
        &mut self,
        history_id: u64,
        layer_idx: u32,
        requested_blocks: &[u32],
    ) -> Result<LayerPlan, PoolExhausted> {
        let mark = self.next_mark();

        let (hits, miss_count, resolved_owned, using_stack, stack_buf, unique_len) =
            if requested_blocks.len() <= STACK_DEDUP_CAP {
                let mut buf = [(0u32, NO_SLOT); STACK_DEDUP_CAP];
                let n = Self::dedup_into_stack(requested_blocks, &mut buf);
                let (h, ph) = self.probe_slice(history_id, layer_idx, &mut buf[..n]);
                let unpinned_hits = h - ph;
                let unavailable = self.pinned_slots + unpinned_hits;
                let miss_count = n - h;
                if miss_count > self.capacity_slots.saturating_sub(unavailable) {
                    return Err(PoolExhausted {
                        capacity_slots: self.capacity_slots,
                        unavailable_slots: unavailable,
                    });
                }
                (h, miss_count, Vec::new(), true, buf, n)
            } else {
                self.dedup_into_scratch(requested_blocks);
                let n = self.scratch_resolved.len();
                let mut scratch = std::mem::take(&mut self.scratch_resolved);
                let (h, ph) = self.probe_slice(history_id, layer_idx, &mut scratch[..n]);
                let unpinned_hits = h - ph;
                let unavailable = self.pinned_slots + unpinned_hits;
                let miss_count = n - h;
                if miss_count > self.capacity_slots.saturating_sub(unavailable) {
                    self.scratch_resolved = scratch;
                    return Err(PoolExhausted {
                        capacity_slots: self.capacity_slots,
                        unavailable_slots: unavailable,
                    });
                }
                (
                    h,
                    miss_count,
                    scratch,
                    false,
                    [(0u32, NO_SLOT); STACK_DEDUP_CAP],
                    n,
                )
            };

        let generation = self.register_history(history_id);
        let slice_ref: &[(u32, u32)] = if using_stack {
            &stack_buf[..unique_len]
        } else {
            &resolved_owned[..unique_len]
        };
        let mut protected_count = self.promote_slice(mark, slice_ref);

        let mut slot_map = Vec::with_capacity(unique_len);
        let mut misses = if miss_count == 0 {
            Vec::new()
        } else {
            Vec::with_capacity(miss_count)
        };
        for &(blk, existing) in slice_ref {
            if existing != NO_SLOT {
                slot_map.push((blk, PoolSlotId(existing)));
            } else {
                let key = BlockKey {
                    history_id,
                    layer_idx,
                    block_id: blk,
                };
                let (slot, evicted) = self.claim_slot(mark, protected_count)?;
                self.assign_slot(slot, key, generation, false);
                if self.slots[slot.0 as usize].mark != mark {
                    self.slots[slot.0 as usize].mark = mark;
                    protected_count += 1;
                }
                misses.push(BlockMiss { key, slot, evicted });
                slot_map.push((blk, slot));
            }
        }
        if !using_stack {
            self.scratch_resolved = resolved_owned;
        }
        self.hits += hits as u64;
        self.misses += misses.len() as u64;
        Ok(LayerPlan {
            slot_map,
            misses,
            hits,
        })
    }

    /// Install warm-up blocks from prefill into the hot end of the pool,
    /// deduplicating blocks that are already resident. Atomic on
    /// [`PoolExhausted`].
    pub fn install_warmup_blocks(
        &mut self,
        history_id: u64,
        layer_idx: u32,
        block_ids: &[u32],
    ) -> Result<Vec<BlockMiss>, PoolExhausted> {
        let mark = self.next_mark();

        let (miss_count, resolved_owned, using_stack, stack_buf, unique_len) =
            if block_ids.len() <= STACK_DEDUP_CAP {
                let mut buf = [(0u32, NO_SLOT); STACK_DEDUP_CAP];
                let n = Self::dedup_into_stack(block_ids, &mut buf);
                let (h, ph) = self.probe_slice(history_id, layer_idx, &mut buf[..n]);
                let unpinned_hits = h - ph;
                let unavailable = self.pinned_slots + unpinned_hits;
                let miss_count = n - h;
                if miss_count > self.capacity_slots.saturating_sub(unavailable) {
                    return Err(PoolExhausted {
                        capacity_slots: self.capacity_slots,
                        unavailable_slots: unavailable,
                    });
                }
                (miss_count, Vec::new(), true, buf, n)
            } else {
                self.dedup_into_scratch(block_ids);
                let n = self.scratch_resolved.len();
                let mut scratch = std::mem::take(&mut self.scratch_resolved);
                let (h, ph) = self.probe_slice(history_id, layer_idx, &mut scratch[..n]);
                let unpinned_hits = h - ph;
                let unavailable = self.pinned_slots + unpinned_hits;
                let miss_count = n - h;
                if miss_count > self.capacity_slots.saturating_sub(unavailable) {
                    self.scratch_resolved = scratch;
                    return Err(PoolExhausted {
                        capacity_slots: self.capacity_slots,
                        unavailable_slots: unavailable,
                    });
                }
                (
                    miss_count,
                    scratch,
                    false,
                    [(0u32, NO_SLOT); STACK_DEDUP_CAP],
                    n,
                )
            };

        let generation = self.register_history(history_id);
        let slice_ref: &[(u32, u32)] = if using_stack {
            &stack_buf[..unique_len]
        } else {
            &resolved_owned[..unique_len]
        };
        let mut protected_count = self.promote_slice(mark, slice_ref);
        let mut installed = if miss_count == 0 {
            Vec::new()
        } else {
            Vec::with_capacity(miss_count)
        };
        for &(blk, existing) in slice_ref {
            if existing != NO_SLOT {
                continue;
            }
            let key = BlockKey {
                history_id,
                layer_idx,
                block_id: blk,
            };
            let (slot, evicted) = self.claim_slot(mark, protected_count)?;
            self.assign_slot(slot, key, generation, false);
            if self.slots[slot.0 as usize].mark != mark {
                self.slots[slot.0 as usize].mark = mark;
                protected_count += 1;
            }
            installed.push(BlockMiss { key, slot, evicted });
        }
        if !using_stack {
            self.scratch_resolved = resolved_owned;
        }
        Ok(installed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_pool_absorbs_skewed_layer_demand_without_thrashing() {
        // Two layers: layer 0 has a hot working set of 6 blocks, layer 1 needs 2 blocks.
        // Total budget = 8 slots. An isolated 4-slot-per-layer cache would miss layer 0
        // on every step, whereas the global pool hits 100% after warm-up.
        let mut pool = GlobalKvBlockPool::new(8);
        let l0_blocks = [0, 1, 2, 3, 4, 5];
        let l1_blocks = [10, 11];

        let p0 = pool.plan_layer(1, 0, &l0_blocks).unwrap();
        let p1 = pool.plan_layer(1, 1, &l1_blocks).unwrap();
        assert_eq!(p0.misses.len(), 6);
        assert_eq!(p1.misses.len(), 2);

        for _ in 0..5 {
            let p0 = pool.plan_layer(1, 0, &l0_blocks).unwrap();
            let p1 = pool.plan_layer(1, 1, &l1_blocks).unwrap();
            assert_eq!(p0.hits, 6);
            assert!(p0.misses.is_empty());
            assert_eq!(p1.hits, 2);
            assert!(p1.misses.is_empty());
        }
        assert_eq!(pool.stats().evictions, 0);
    }

    #[test]
    fn exact_lru_evicts_coldest_and_compacts_sparse_chunks() {
        let cap = 64;
        let mut pool = GlobalKvBlockPool::new(cap);

        // Touch > 600 unique blocks in sequence to force many promotions and chunk compactions.
        for blk in 0..64u32 {
            pool.insert_or_touch(
                BlockKey {
                    history_id: 7,
                    layer_idx: 0,
                    block_id: blk,
                },
                false,
            )
            .unwrap();
        }
        // Repeatedly promote block 0 while cycling blocks 64..700 so chunks go sparse.
        for blk in 64..700u32 {
            let _ = pool.plan_layer(7, 0, &[0, blk]).unwrap();
        }
        // Block 0 must still be resident (most recently touched on every step).
        assert!(
            pool.peek_slot(BlockKey {
                history_id: 7,
                layer_idx: 0,
                block_id: 0
            })
            .is_some()
        );
        // The last 63 cycled blocks (637..700) must all be resident too.
        for blk in 637..700u32 {
            assert!(
                pool.peek_slot(BlockKey {
                    history_id: 7,
                    layer_idx: 0,
                    block_id: blk
                })
                .is_some(),
                "expected recent block {blk} to remain in pool"
            );
        }
        assert!(pool.stats().compactions > 0);
    }

    #[test]
    fn free_history_invalidates_in_o1_and_pinned_blocks_are_protected() {
        let mut pool = GlobalKvBlockPool::new(4);
        let pinned_key = BlockKey {
            history_id: 1,
            layer_idx: 0,
            block_id: 0,
        };
        pool.insert_or_touch(pinned_key, true).unwrap();
        pool.insert_or_touch(
            BlockKey {
                history_id: 1,
                layer_idx: 0,
                block_id: 1,
            },
            false,
        )
        .unwrap();
        pool.insert_or_touch(
            BlockKey {
                history_id: 2,
                layer_idx: 0,
                block_id: 0,
            },
            false,
        )
        .unwrap();
        pool.insert_or_touch(
            BlockKey {
                history_id: 2,
                layer_idx: 0,
                block_id: 1,
            },
            false,
        )
        .unwrap();

        // Free history 2 in O(1); its slots become immediately reclaimable without evictions.
        pool.free_history(2);
        assert!(
            pool.peek_slot(BlockKey {
                history_id: 2,
                layer_idx: 0,
                block_id: 0
            })
            .is_none()
        );

        let plan = pool.plan_layer(3, 0, &[10, 11, 12]).unwrap();
        assert_eq!(plan.misses.len(), 3);
        // 2 stale slots from history 2 + 1 cold slot from history 1 block 1 => pinned block 0 survived.
        assert!(pool.peek_slot(pinned_key).is_some());

        // Pin remaining slots and verify PoolExhausted is returned cleanly.
        for blk in [10, 11, 12] {
            assert!(pool.pin_block(BlockKey {
                history_id: 3,
                layer_idx: 0,
                block_id: blk,
            }));
        }
        let err = pool.plan_layer(3, 0, &[99]).unwrap_err();
        assert_eq!(
            err,
            PoolExhausted {
                capacity_slots: 4,
                unavailable_slots: 4
            }
        );
    }

    #[test]
    fn same_plan_hits_cannot_be_evicted_by_misses_in_same_call() {
        let mut pool = GlobalKvBlockPool::new(4);
        // Populate 0, 1, 2, 3.
        pool.plan_layer(1, 0, &[0, 1, 2, 3]).unwrap();
        // Request 0, 1 (hits) and 4, 5 (misses). Hits must stay intact and 2, 3 must be evicted.
        let plan = pool.plan_layer(1, 0, &[0, 1, 4, 5]).unwrap();
        assert_eq!(plan.hits, 2);
        assert_eq!(plan.misses.len(), 2);
        let evicted: HashSet<u32> = plan
            .misses
            .iter()
            .filter_map(|m| m.evicted.map(|k| k.block_id))
            .collect();
        assert_eq!(evicted, HashSet::from([2, 3]));
        assert!(
            pool.peek_slot(BlockKey {
                history_id: 1,
                layer_idx: 0,
                block_id: 0
            })
            .is_some()
        );
        assert!(
            pool.peek_slot(BlockKey {
                history_id: 1,
                layer_idx: 0,
                block_id: 1
            })
            .is_some()
        );
    }

    #[test]
    fn free_history_reclaims_pinned_slots_without_leaking_capacity() {
        let mut pool = GlobalKvBlockPool::new(4);
        for blk in 0..4 {
            pool.insert_or_touch(
                BlockKey {
                    history_id: 10,
                    layer_idx: 0,
                    block_id: blk,
                },
                true,
            )
            .unwrap();
        }
        assert_eq!(pool.stats().used_slots, 4);
        assert_eq!(pool.stats().pinned_slots, 4);

        pool.free_history(10);
        assert_eq!(pool.stats().used_slots, 0);
        assert_eq!(pool.stats().pinned_slots, 0);

        // Full capacity is immediately available again for another history.
        let plan = pool.plan_layer(20, 0, &[0, 1, 2, 3]).unwrap();
        assert_eq!(plan.misses.len(), 4);
        assert_eq!(pool.stats().used_slots, 4);
    }

    #[test]
    fn plan_layer_is_atomic_on_pool_exhausted() {
        let mut pool = GlobalKvBlockPool::new(3);
        let k0 = BlockKey {
            history_id: 1,
            layer_idx: 0,
            block_id: 0,
        };
        let k1 = BlockKey {
            history_id: 1,
            layer_idx: 0,
            block_id: 1,
        };
        let k2 = BlockKey {
            history_id: 1,
            layer_idx: 0,
            block_id: 2,
        };
        pool.insert_or_touch(k0, true).unwrap();
        pool.insert_or_touch(k1, true).unwrap();
        pool.insert_or_touch(k2, false).unwrap();
        let before_stats = pool.stats();

        // Only 1 slot (k2) is unpinned, so requesting 2 misses MUST fail atomically
        // without evicting k2 or incrementing hit/miss counters.
        let err = pool.plan_layer(2, 0, &[10, 11]).unwrap_err();
        assert_eq!(
            err,
            PoolExhausted {
                capacity_slots: 3,
                unavailable_slots: 2,
            }
        );
        assert!(pool.peek_slot(k2).is_some());
        assert!(
            pool.peek_slot(BlockKey {
                history_id: 2,
                layer_idx: 0,
                block_id: 10
            })
            .is_none()
        );
        assert_eq!(pool.stats(), before_stats);
    }
}
