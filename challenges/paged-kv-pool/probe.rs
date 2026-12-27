//! Count requested heap bytes across paged KV block pool operations with an
//! independent exact-LRU reference oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-cache/src/paged_kv.rs"]
mod paged_kv;
use paged_kv::{BlockKey, GlobalKvBlockPool, PoolExhausted, PoolSlotId};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

#[derive(Clone, Copy)]
struct OracleEntry {
    key: BlockKey,
    slot: PoolSlotId,
    pinned: bool,
    last_touch: u64,
}

struct Oracle {
    cap: usize,
    entries: Vec<OracleEntry>,
    tick: u64,
}

impl Oracle {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            entries: Vec::with_capacity(cap),
            tick: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn find(&self, key: BlockKey) -> Option<usize> {
        self.entries.iter().position(|e| e.key == key)
    }

    fn find_slot(&self, slot: PoolSlotId) -> Option<usize> {
        self.entries.iter().position(|e| e.slot == slot)
    }

    fn pinned_count(&self) -> usize {
        self.entries.iter().filter(|e| e.pinned).count()
    }

    fn live_count(&self) -> usize {
        self.entries.len()
    }

    fn assert_slot_valid(&self, slot: PoolSlotId) {
        assert!((slot.0 as usize) < self.cap, "slot out of bounds: {slot:?}");
    }

    fn assert_slot_free(&self, slot: PoolSlotId) {
        assert!(
            self.find_slot(slot).is_none(),
            "slot aliasing detected: {slot:?} is already live"
        );
    }

    fn remove_key(&mut self, key: BlockKey) {
        if let Some(idx) = self.find(key) {
            self.entries.swap_remove(idx);
        }
    }

    fn check_insert_or_touch(
        &mut self,
        key: BlockKey,
        pinned: bool,
        res: Result<(PoolSlotId, Option<BlockKey>), PoolExhausted>,
    ) {
        if let Some(idx) = self.find(key) {
            let (slot, evicted) = res.expect("hit must succeed");
            assert_eq!(slot, self.entries[idx].slot, "hit slot mismatch for {key:?}");
            assert_eq!(evicted, None, "hit must not evict");
            if pinned {
                self.entries[idx].pinned = true;
            } else {
                self.entries[idx].pinned = false;
                self.entries[idx].last_touch = self.next_tick();
            }
            return;
        }

        if self.entries.len() == self.cap && self.pinned_count() == self.cap {
            let err = res.expect_err("all pinned must return PoolExhausted");
            assert_eq!(err.capacity_slots, self.cap);
            assert_eq!(err.unavailable_slots, self.cap);
            return;
        }

        let (slot, evicted) = res.expect("miss with free/evictable slot must succeed");
        self.assert_slot_valid(slot);
        match evicted {
            None => {
                assert!(
                    self.entries.len() < self.cap,
                    "returned evicted=None while pool is full of live entries"
                );
                self.assert_slot_free(slot);
            }
            Some(actual_evicted) => {
                // Lazy O(1) free_history may leave warmer stale slots in the LRU chain;
                // if a live key is evicted, it must be the coldest unpinned non-protected live key.
                let expected = self
                    .entries
                    .iter()
                    .filter(|e| !e.pinned)
                    .min_by_key(|e| e.last_touch)
                    .map(|e| e.key)
                    .expect("evicted a live key when no unpinned live key exists");
                assert_eq!(actual_evicted, expected, "LRU eviction mismatch");
                self.remove_key(expected);
                self.assert_slot_free(slot);
            }
        }
        let tick = self.next_tick();
        self.entries.push(OracleEntry {
            key,
            slot,
            pinned,
            last_touch: tick,
        });
    }

    fn free_history(&mut self, history_id: u64) {
        self.entries.retain(|e| e.key.history_id != history_id);
    }

    fn pin_block(&mut self, key: BlockKey, actual: bool) {
        if let Some(idx) = self.find(key) {
            assert!(actual, "expected live block to pin: {key:?}");
            self.entries[idx].pinned = true;
        } else {
            assert!(!actual, "expected missing block not to pin: {key:?}");
        }
    }

    fn unpin_block(&mut self, key: BlockKey, actual: bool) {
        if let Some(idx) = self.find(key) {
            assert!(actual, "expected live block to unpin: {key:?}");
            if self.entries[idx].pinned {
                self.entries[idx].pinned = false;
                self.entries[idx].last_touch = self.next_tick();
            }
        } else {
            assert!(!actual, "expected missing block not to unpin: {key:?}");
        }
    }

    fn check_plan_layer(
        &mut self,
        history_id: u64,
        layer_idx: u32,
        requested: &[u32],
        plan: paged_kv::LayerPlan,
    ) {
        let mut unique = Vec::new();
        for &b in requested {
            if !unique.contains(&b) {
                unique.push(b);
            }
        }

        let mut expected_hits = 0usize;
        let mut protected = Vec::new();
        let mut resolved = Vec::with_capacity(unique.len());
        for &blk in &unique {
            let key = BlockKey {
                history_id,
                layer_idx,
                block_id: blk,
            };
            if let Some(idx) = self.find(key) {
                expected_hits += 1;
                let slot = self.entries[idx].slot;
                if !self.entries[idx].pinned {
                    self.entries[idx].last_touch = self.next_tick();
                }
                protected.push(slot);
                resolved.push((blk, Some(slot)));
            } else {
                resolved.push((blk, None));
            }
        }

        assert_eq!(plan.hits, expected_hits, "plan hit count mismatch");
        assert_eq!(plan.slot_map.len(), unique.len(), "slot_map len mismatch");
        assert_eq!(
            plan.misses.len(),
            unique.len() - expected_hits,
            "miss count mismatch"
        );

        let mut miss_idx = 0usize;
        let mut seen_slots = Vec::with_capacity(unique.len());
        for (i, (blk, existing)) in resolved.into_iter().enumerate() {
            let (actual_blk, actual_slot) = plan.slot_map[i];
            assert_eq!(actual_blk, blk, "slot_map order mismatch");
            self.assert_slot_valid(actual_slot);
            assert!(
                !seen_slots.contains(&actual_slot),
                "duplicate slot in slot_map: {actual_slot:?}"
            );
            seen_slots.push(actual_slot);

            if let Some(exp_slot) = existing {
                assert_eq!(actual_slot, exp_slot, "hit slot changed for block {blk}");
            } else {
                let key = BlockKey {
                    history_id,
                    layer_idx,
                    block_id: blk,
                };
                let miss = plan.misses[miss_idx];
                miss_idx += 1;
                assert_eq!(miss.key, key, "miss key mismatch");
                assert_eq!(miss.slot, actual_slot, "miss slot != slot_map slot");
                match miss.evicted {
                    None => {
                        assert!(
                            self.entries.len() < self.cap,
                            "plan_layer returned evicted=None while pool is full of live entries"
                        );
                        self.assert_slot_free(actual_slot);
                    }
                    Some(actual_evicted) => {
                        let expected_evict = self
                            .entries
                            .iter()
                            .filter(|e| !e.pinned && !protected.contains(&e.slot))
                            .min_by_key(|e| e.last_touch)
                            .map(|e| e.key)
                            .expect("plan_layer evicted when no unpinned unprotected live key exists");
                        assert_eq!(
                            actual_evicted, expected_evict,
                            "plan_layer LRU eviction mismatch"
                        );
                        self.remove_key(expected_evict);
                        self.assert_slot_free(actual_slot);
                    }
                }
                let tick = self.next_tick();
                self.entries.push(OracleEntry {
                    key,
                    slot: actual_slot,
                    pinned: false,
                    last_touch: tick,
                });
                protected.push(actual_slot);
            }
        }
    }

    fn check_warmup(
        &mut self,
        history_id: u64,
        layer_idx: u32,
        block_ids: &[u32],
        installed: Vec<paged_kv::BlockMiss>,
    ) {
        let mut unique = Vec::new();
        for &b in block_ids {
            if !unique.contains(&b) {
                unique.push(b);
            }
        }
        let mut protected = Vec::new();
        let mut expected_misses = Vec::new();
        for blk in unique {
            let key = BlockKey {
                history_id,
                layer_idx,
                block_id: blk,
            };
            if let Some(idx) = self.find(key) {
                if !self.entries[idx].pinned {
                    self.entries[idx].last_touch = self.next_tick();
                }
                protected.push(self.entries[idx].slot);
            } else {
                expected_misses.push(key);
            }
        }
        assert_eq!(
            installed.len(),
            expected_misses.len(),
            "warmup installed len mismatch"
        );
        for (miss, key) in installed.into_iter().zip(expected_misses) {
            assert_eq!(miss.key, key, "warmup miss key mismatch");
            self.assert_slot_valid(miss.slot);
            match miss.evicted {
                None => {
                    assert!(
                        self.entries.len() < self.cap,
                        "warmup returned evicted=None while pool is full of live entries"
                    );
                    self.assert_slot_free(miss.slot);
                }
                Some(actual_evicted) => {
                    let expected_evict = self
                        .entries
                        .iter()
                        .filter(|e| !e.pinned && !protected.contains(&e.slot))
                        .min_by_key(|e| e.last_touch)
                        .map(|e| e.key)
                        .expect("warmup evicted when no unpinned unprotected live key exists");
                    assert_eq!(
                        actual_evicted, expected_evict,
                        "warmup LRU eviction mismatch"
                    );
                    self.remove_key(expected_evict);
                    self.assert_slot_free(miss.slot);
                }
            }
            let tick = self.next_tick();
            self.entries.push(OracleEntry {
                key,
                slot: miss.slot,
                pinned: false,
                last_touch: tick,
            });
            protected.push(miss.slot);
        }
    }
}

#[inline(never)]
fn run_pass(seed: u64, cap: usize, steps: usize, max_req: usize) -> usize {
    let mut rng = SplitMix64(seed);
    let mut oracle = Oracle::new(cap);
    let mut bytes = 0usize;

    // Warm up std HashMap RandomState before measuring live-byte delta.
    let live_before = LIVE.load(Relaxed);
    {
        let before = BYTES.load(Relaxed);
        let mut pool = GlobalKvBlockPool::new(black_box(cap));
        bytes += BYTES.load(Relaxed) - before;

        // Exercise warmup across 3 histories and 4 layers.
        for h in 1..=3u64 {
            let layer = (rng.next_usize(4)) as u32;
            let len = 4 + rng.next_usize(12);
            let mut blocks = Vec::with_capacity(len);
            for _ in 0..len {
                blocks.push(rng.next_usize(24) as u32);
            }
            let before = BYTES.load(Relaxed);
            let installed = pool
                .install_warmup_blocks(black_box(h), black_box(layer), black_box(&blocks))
                .expect("warmup must succeed");
            bytes += BYTES.load(Relaxed) - before;
            oracle.check_warmup(h, layer, &blocks, installed);
        }

        // Main interleaved decode / churn / invalidation workload.
        for step in 0..steps {
            let op = rng.next_usize(100);
            let history_id = (1 + rng.next_usize(6)) as u64;
            let layer_idx = rng.next_usize(6) as u32;

            if op < 62 {
                // plan_layer with duplicates to exercise dedup + hit-protection.
                let req_len = 1 + rng.next_usize(max_req);
                let mut req = Vec::with_capacity(req_len);
                for _ in 0..req_len {
                    // Bias toward hot blocks to exercise hits alongside cold misses.
                    let blk = if rng.next_usize(10) < 6 {
                        rng.next_usize(18)
                    } else {
                        rng.next_usize(96)
                    };
                    req.push(blk as u32);
                }
                let before = BYTES.load(Relaxed);
                let plan = pool
                    .plan_layer(black_box(history_id), black_box(layer_idx), black_box(&req))
                    .expect("plan_layer must succeed");
                bytes += BYTES.load(Relaxed) - before;
                oracle.check_plan_layer(history_id, layer_idx, &req, plan);
            } else if op < 78 {
                let blk = rng.next_usize(96) as u32;
                let key = BlockKey {
                    history_id,
                    layer_idx,
                    block_id: blk,
                };
                let pin = oracle.pinned_count() + 4 < cap && rng.next_usize(6) == 0;
                let before = BYTES.load(Relaxed);
                let res = pool.insert_or_touch(black_box(key), black_box(pin));
                bytes += BYTES.load(Relaxed) - before;
                oracle.check_insert_or_touch(key, pin, res);
            } else if op < 86 {
                let blk = rng.next_usize(32) as u32;
                let key = BlockKey {
                    history_id,
                    layer_idx,
                    block_id: blk,
                };
                if oracle.pinned_count() + 4 < cap || oracle.find(key).is_none() {
                    let before = BYTES.load(Relaxed);
                    let ok = pool.pin_block(black_box(key));
                    bytes += BYTES.load(Relaxed) - before;
                    oracle.pin_block(key, ok);
                }
            } else if op < 92 {
                let blk = rng.next_usize(32) as u32;
                let key = BlockKey {
                    history_id,
                    layer_idx,
                    block_id: blk,
                };
                let before = BYTES.load(Relaxed);
                let ok = pool.unpin_block(black_box(key));
                bytes += BYTES.load(Relaxed) - before;
                oracle.unpin_block(key, ok);
            } else {
                let before = BYTES.load(Relaxed);
                pool.free_history(black_box(history_id));
                bytes += BYTES.load(Relaxed) - before;
                oracle.free_history(history_id);
                let stats = pool.stats();
                assert_eq!(
                    stats.pinned_slots,
                    oracle.pinned_count(),
                    "pinned_slots leak at step {step}"
                );
                assert!(
                    stats.used_slots >= oracle.live_count() && stats.used_slots <= cap,
                    "used_slots out of range at step {step}: {:?}",
                    stats
                );
            }

            if step % 25 == 0 {
                let probe_key = BlockKey {
                    history_id,
                    layer_idx,
                    block_id: rng.next_usize(48) as u32,
                };
                let actual = pool.peek_slot(black_box(probe_key));
                let expected = oracle.find(probe_key).map(|i| oracle.entries[i].slot);
                assert_eq!(actual, expected, "peek_slot mismatch at step {step}");
                let stats = pool.stats();
                assert_eq!(stats.capacity_slots, cap);
                assert_eq!(stats.pinned_slots, oracle.pinned_count());
            }
        }

        // Verify exhaustion error cleanly when every slot is pinned.
        for h in 1..=6u64 {
            pool.free_history(h);
            oracle.free_history(h);
        }
        for i in 0..cap {
            let key = BlockKey {
                history_id: 99,
                layer_idx: 0,
                block_id: i as u32,
            };
            let res = pool.insert_or_touch(key, true);
            oracle.check_insert_or_touch(key, true, res);
        }
        let err = pool
            .plan_layer(99, 0, &[cap as u32 + 1])
            .expect_err("full pinned pool must error");
        assert_eq!(
            err,
            PoolExhausted {
                capacity_slots: cap,
                unavailable_slots: cap
            }
        );
        pool.free_history(99);
        assert_eq!(pool.capacity_slots(), cap);
        assert_eq!(pool.stats().used_slots, 0);
        assert_eq!(pool.stats().pinned_slots, 0);
        let hr = pool.stats().hit_rate();
        assert!((0.0..=1.0).contains(&hr));
    }

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    // Initialize thread-local HashMap RandomState before measuring live bytes.
    let mut warmup: HashMap<u64, u64> = HashMap::new();
    warmup.insert(1, 2);
    black_box(warmup);

    // Two independent passes: compact high-churn pool and multi-chunk skewed pool.
    let mut bytes = run_pass(0x51a7_c0de_1234_5678, 64, 360, 20);
    bytes += run_pass(0xd1b5_4a32_d192_ed03, 300, 320, 32);
    println!("{{\"score\":{bytes}}}");
}
