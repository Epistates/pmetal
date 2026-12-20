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

    fn pop_coldest(&mut self) -> Option<(PoolSlotId, u8)> {
        if self.live_count == 0 {
            return None;
        }
        for (w, mask) in self.live_mask.iter_mut().enumerate() {
            if *mask != 0 {
                let tz = mask.trailing_zeros() as usize;
                let pos = w * 64 + tz;
                *mask &= !(1u64 << tz);
                self.live_count -= 1;
                return Some((self.slots[pos], pos as u8));
            }
        }
        None
    }
}

#[derive(Debug, Clone, Default)]
struct SlotMeta {
    key: Option<BlockKey>,
    generation: u64,
    pinned: bool,
    chunk_idx: u32,
    pos_in_chunk: u8,
    in_lru: bool,
}

/// Global exact-LRU block pool shared across all offloaded layers and active
/// request histories.
#[derive(Debug)]
pub struct GlobalKvBlockPool {
    capacity_slots: usize,
    slots: Vec<SlotMeta>,
    chunks: Vec<LruChunk>,
    key_to_slot: HashMap<BlockKey, PoolSlotId>,
    free_slots: Vec<PoolSlotId>,
    history_generations: HashMap<u64, u64>,
    pinned_by_history: HashMap<u64, HashSet<PoolSlotId>>,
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
        let free_slots = (0..cap).rev().map(|i| PoolSlotId(i as u32)).collect();
        Self {
            capacity_slots: cap,
            slots,
            chunks: Vec::new(),
            key_to_slot: HashMap::new(),
            free_slots,
            history_generations: HashMap::new(),
            pinned_by_history: HashMap::new(),
            next_generation: 1,
            used_slots: 0,
            pinned_slots: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            compactions: 0,
        }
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
        if let Some(&generation) = self.history_generations.get(&history_id) {
            return generation;
        }
        let generation = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);
        self.history_generations.insert(history_id, generation);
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
        self.history_generations.remove(&history_id);
        // Advance generation monotonically so re-registering the same ID later
        // never aliases stale slots.
        self.next_generation = self.next_generation.saturating_add(1);
        if let Some(pinned) = self.pinned_by_history.remove(&history_id) {
            for slot in pinned {
                self.reclaim_stale_slot(slot);
            }
        }
    }

    fn untrack_pinned(&mut self, history_id: u64, slot: PoolSlotId) {
        if let Some(set) = self.pinned_by_history.get_mut(&history_id) {
            set.remove(&slot);
            if set.is_empty() {
                self.pinned_by_history.remove(&history_id);
            }
        }
    }

    fn is_slot_live(&self, slot: PoolSlotId) -> bool {
        let meta = &self.slots[slot.0 as usize];
        let Some(key) = meta.key else {
            return false;
        };
        self.history_generations
            .get(&key.history_id)
            .is_some_and(|&generation| generation == meta.generation)
    }

    fn detach_from_lru(&mut self, slot: PoolSlotId) {
        let meta = &mut self.slots[slot.0 as usize];
        if meta.in_lru {
            if let Some(chunk) = self.chunks.get_mut(meta.chunk_idx as usize) {
                chunk.remove_pos(meta.pos_in_chunk);
            }
            meta.in_lru = false;
        }
    }

    fn append_to_hot_end(&mut self, slot: PoolSlotId) {
        debug_assert!(!self.slots[slot.0 as usize].in_lru);
        debug_assert!(!self.slots[slot.0 as usize].pinned);
        if self.chunks.last().is_none_or(LruChunk::is_full) {
            self.chunks.push(LruChunk::new());
        }
        let chunk_idx = (self.chunks.len() - 1) as u32;
        let pos = self
            .chunks
            .last_mut()
            .expect("chunk pushed when empty or full")
            .push(slot);
        let meta = &mut self.slots[slot.0 as usize];
        meta.chunk_idx = chunk_idx;
        meta.pos_in_chunk = pos;
        meta.in_lru = true;
        self.maybe_compact();
    }

    fn move_to_hot_end(&mut self, slot: PoolSlotId) {
        if self.slots[slot.0 as usize].pinned {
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
        let mut compacted = Vec::with_capacity(threshold);
        for chunk in self.chunks.drain(..) {
            if chunk.live_count == 0 {
                continue;
            }
            for (pos, &slot) in chunk.slots.iter().enumerate() {
                let word = pos / 64;
                let bit = 1u64 << (pos % 64);
                if (chunk.live_mask[word] & bit) == 0 {
                    continue;
                }
                if compacted.last().is_none_or(LruChunk::is_full) {
                    compacted.push(LruChunk::new());
                }
                let new_chunk_idx = (compacted.len() - 1) as u32;
                let new_pos = compacted
                    .last_mut()
                    .expect("chunk pushed when empty or full")
                    .push(slot);
                let meta = &mut self.slots[slot.0 as usize];
                meta.chunk_idx = new_chunk_idx;
                meta.pos_in_chunk = new_pos;
                meta.in_lru = true;
            }
        }
        self.chunks = compacted;
        self.compactions += 1;
    }

    fn reclaim_stale_slot(&mut self, slot: PoolSlotId) {
        self.detach_from_lru(slot);
        let (old_key, was_pinned) = {
            let meta = &mut self.slots[slot.0 as usize];
            let k = meta.key.take();
            let p = meta.pinned;
            meta.pinned = false;
            meta.generation = 0;
            (k, p)
        };
        if let Some(old_key) = old_key {
            if self.key_to_slot.get(&old_key) == Some(&slot) {
                self.key_to_slot.remove(&old_key);
            }
            if was_pinned {
                self.untrack_pinned(old_key.history_id, slot);
            }
            self.used_slots = self.used_slots.saturating_sub(1);
        }
        if was_pinned {
            self.pinned_slots = self.pinned_slots.saturating_sub(1);
        }
        self.free_slots.push(slot);
    }

    fn claim_slot(
        &mut self,
        protected: &HashSet<PoolSlotId>,
    ) -> Result<(PoolSlotId, Option<BlockKey>), PoolExhausted> {
        if let Some(free) = self.free_slots.pop() {
            return Ok((free, None));
        }

        // Scan chunks cold-to-hot; stale slots are reclaimed immediately and
        // live non-protected slots are evicted in exact recency order.
        let mut deferred_protected: Vec<PoolSlotId> = Vec::new();
        let mut chosen: Option<(PoolSlotId, Option<BlockKey>)> = None;

        'outer: for chunk_idx in 0..self.chunks.len() {
            while let Some((slot, _pos)) = self.chunks[chunk_idx].pop_coldest() {
                self.slots[slot.0 as usize].in_lru = false;
                if !self.is_slot_live(slot) {
                    let old_key = self.slots[slot.0 as usize].key.take();
                    if let Some(k) = old_key {
                        if self.key_to_slot.get(&k) == Some(&slot) {
                            self.key_to_slot.remove(&k);
                        }
                        self.used_slots = self.used_slots.saturating_sub(1);
                    }
                    chosen = Some((slot, None));
                    break 'outer;
                }
                if protected.contains(&slot) {
                    deferred_protected.push(slot);
                    continue;
                }
                let old_key = self.slots[slot.0 as usize].key.take();
                if let Some(k) = old_key {
                    if self.key_to_slot.get(&k) == Some(&slot) {
                        self.key_to_slot.remove(&k);
                    }
                    self.used_slots = self.used_slots.saturating_sub(1);
                    self.evictions += 1;
                }
                chosen = Some((slot, old_key));
                break 'outer;
            }
        }

        // Put back any protected slots that were popped while scanning cold end.
        for slot in deferred_protected {
            self.append_to_hot_end(slot);
        }

        chosen.ok_or(PoolExhausted {
            capacity_slots: self.capacity_slots,
            unavailable_slots: self.pinned_slots + protected.len(),
        })
    }

    fn assign_slot(&mut self, slot: PoolSlotId, key: BlockKey, generation: u64, pinned: bool) {
        let meta = &mut self.slots[slot.0 as usize];
        meta.key = Some(key);
        meta.generation = generation;
        meta.pinned = pinned;
        meta.in_lru = false;
        self.key_to_slot.insert(key, slot);
        self.used_slots += 1;
        if pinned {
            self.pinned_slots += 1;
            self.pinned_by_history
                .entry(key.history_id)
                .or_default()
                .insert(slot);
        } else {
            self.append_to_hot_end(slot);
        }
    }

    /// Look up `key` if it is currently live in the pool without updating recency.
    pub fn peek_slot(&self, key: BlockKey) -> Option<PoolSlotId> {
        let &slot = self.key_to_slot.get(&key)?;
        if self.is_slot_live(slot) {
            Some(slot)
        } else {
            None
        }
    }

    /// Pin an existing live block out of the LRU eviction chain.
    pub fn pin_block(&mut self, key: BlockKey) -> bool {
        let Some(&slot) = self.key_to_slot.get(&key) else {
            return false;
        };
        if !self.is_slot_live(slot) {
            self.reclaim_stale_slot(slot);
            return false;
        }
        if !self.slots[slot.0 as usize].pinned {
            self.detach_from_lru(slot);
            self.slots[slot.0 as usize].pinned = true;
            self.pinned_slots += 1;
            self.pinned_by_history
                .entry(key.history_id)
                .or_default()
                .insert(slot);
        }
        true
    }

    /// Unpin a live block and place it at the hot end of the LRU chain.
    pub fn unpin_block(&mut self, key: BlockKey) -> bool {
        let Some(&slot) = self.key_to_slot.get(&key) else {
            return false;
        };
        if !self.is_slot_live(slot) {
            self.reclaim_stale_slot(slot);
            return false;
        }
        if self.slots[slot.0 as usize].pinned {
            self.slots[slot.0 as usize].pinned = false;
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
        if let Some(&slot) = self.key_to_slot.get(&key) {
            if self.is_slot_live(slot) {
                if pinned {
                    self.pin_block(key);
                } else {
                    if self.slots[slot.0 as usize].pinned {
                        self.unpin_block(key);
                    } else {
                        self.move_to_hot_end(slot);
                    }
                }
                return Ok((slot, None));
            }
            self.reclaim_stale_slot(slot);
        }
        let empty = HashSet::new();
        let (slot, evicted) = self.claim_slot(&empty)?;
        self.assign_slot(slot, key, generation, pinned);
        Ok((slot, evicted))
    }

    /// Plan one layer's deduplicated block table and SSD miss batch in three stages
    /// (Resolve -> Access -> Emit).
    ///
    /// Hits in this call are promoted to the hot end and protected so misses in
    /// the same `plan_layer` invocation can never evict them.
    pub fn plan_layer(
        &mut self,
        history_id: u64,
        layer_idx: u32,
        requested_blocks: &[u32],
    ) -> Result<LayerPlan, PoolExhausted> {
        let generation = self.register_history(history_id);

        // Stage 1: Resolve (deduplicate block IDs while preserving first-seen order).
        let mut unique_blocks = Vec::with_capacity(requested_blocks.len());
        let mut seen = HashSet::with_capacity(requested_blocks.len());
        for &blk in requested_blocks {
            if seen.insert(blk) {
                unique_blocks.push(blk);
            }
        }

        // Stage 2: Access — classify hits first and promote/protect them before claiming misses.
        let mut resolved: Vec<(u32, Option<PoolSlotId>)> = Vec::with_capacity(unique_blocks.len());
        let mut protected: HashSet<PoolSlotId> = HashSet::with_capacity(unique_blocks.len());
        let mut hits = 0usize;

        for &blk in &unique_blocks {
            let key = BlockKey {
                history_id,
                layer_idx,
                block_id: blk,
            };
            if let Some(&slot) = self.key_to_slot.get(&key) {
                if self.is_slot_live(slot) {
                    self.move_to_hot_end(slot);
                    protected.insert(slot);
                    hits += 1;
                    resolved.push((blk, Some(slot)));
                    continue;
                }
                self.reclaim_stale_slot(slot);
            }
            resolved.push((blk, None));
        }

        // Stage 3: Claim cold slots for misses and emit the block table + miss list.
        let mut slot_map = Vec::with_capacity(unique_blocks.len());
        let mut misses = Vec::with_capacity(unique_blocks.len() - hits);
        for (blk, existing) in resolved {
            if let Some(slot) = existing {
                slot_map.push((blk, slot));
            } else {
                let key = BlockKey {
                    history_id,
                    layer_idx,
                    block_id: blk,
                };
                let (slot, evicted) = self.claim_slot(&protected)?;
                self.assign_slot(slot, key, generation, false);
                protected.insert(slot);
                misses.push(BlockMiss { key, slot, evicted });
                slot_map.push((blk, slot));
            }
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
    /// deduplicating blocks that are already resident.
    pub fn install_warmup_blocks(
        &mut self,
        history_id: u64,
        layer_idx: u32,
        block_ids: &[u32],
    ) -> Result<Vec<BlockMiss>, PoolExhausted> {
        let generation = self.register_history(history_id);
        let mut installed = Vec::new();
        let mut protected = HashSet::new();
        let mut seen = HashSet::new();

        for &blk in block_ids {
            if !seen.insert(blk) {
                continue;
            }
            let key = BlockKey {
                history_id,
                layer_idx,
                block_id: blk,
            };
            if let Some(&slot) = self.key_to_slot.get(&key) {
                if self.is_slot_live(slot) {
                    self.move_to_hot_end(slot);
                    protected.insert(slot);
                    continue;
                }
                self.reclaim_stale_slot(slot);
            }
            let (slot, evicted) = self.claim_slot(&protected)?;
            self.assign_slot(slot, key, generation, false);
            protected.insert(slot);
            installed.push(BlockMiss { key, slot, evicted });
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
}
