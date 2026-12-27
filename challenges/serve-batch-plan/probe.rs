//! Allocation counts for the exact batch planner used by production serving.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{BTreeMap, VecDeque};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-serve/src/batch_plan.rs"]
mod batch_plan;
use batch_plan::{
    BatchPlanner, BatcherConfig, FinishReason, PlanEnqueueError, SlotId, SlotParams, SlotState,
    kv_block_budget,
};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);
static COUNTING: AtomicBool = AtomicBool::new(false);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Relaxed) {
            BYTES.fetch_add(layout.size(), Relaxed);
        }
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if COUNTING.load(Relaxed) {
            BYTES.fetch_add(size, Relaxed);
        }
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
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        if hi <= lo {
            lo
        } else {
            lo + (self.next_u64() as usize % (hi - lo))
        }
    }
}

const PREFILL_ATTENTION_BUDGET: usize = 160_000_000;
const MIN_PREFILL_CHUNK: usize = 128;

fn ref_prefill_chunk_len(step_size: usize, depth: usize) -> usize {
    let step_size = step_size.max(1);
    let fits = PREFILL_ATTENTION_BUDGET / (depth + step_size);
    let pow2 = match fits {
        0 => 0,
        n => 1usize << (usize::BITS - 1 - n.leading_zeros()),
    };
    step_size.min(pow2.max(MIN_PREFILL_CHUNK))
}

#[derive(Clone)]
struct OraclePending {
    id: SlotId,
    prompt: Vec<u32>,
    params: SlotParams,
    cached_prefix: usize,
    reserved_blocks: usize,
    overtaken: usize,
}

#[derive(Clone)]
struct OracleSlot {
    id: SlotId,
    state: SlotState,
    prompt: Vec<u32>,
    generated: Vec<u32>,
    params: SlotParams,
    prefilled: usize,
    cached_prefix: usize,
    finish_reason: Option<FinishReason>,
    reserved_blocks: usize,
}

struct Oracle {
    config: BatcherConfig,
    padded_row_step: Option<usize>,
    pending: VecDeque<OraclePending>,
    slots: Vec<OracleSlot>,
}

impl Oracle {
    fn new(config: BatcherConfig, padded_row_step: Option<usize>) -> Self {
        Self {
            config,
            padded_row_step: padded_row_step.map(|s| s.max(1)),
            pending: VecDeque::new(),
            slots: Vec::new(),
        }
    }

    fn enqueue(&mut self, id: SlotId, prompt: Vec<u32>, params: SlotParams, cached_prefix: usize) {
        let req_tokens = cached_prefix
            .saturating_add(prompt.len())
            .saturating_add(params.max_new_tokens);
        let reserved_blocks = self.config.reserved_blocks_for(req_tokens);
        self.pending.push_back(OraclePending {
            id,
            prompt,
            params,
            cached_prefix,
            reserved_blocks,
            overtaken: 0,
        });
    }

    fn live_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| {
                matches!(
                    s.state,
                    SlotState::Pending | SlotState::Prefilling | SlotState::Decoding
                )
            })
            .count()
    }

    fn fits(&self, blocks: usize) -> bool {
        let live = self.slots.iter().filter(|s| {
            matches!(
                s.state,
                SlotState::Pending | SlotState::Prefilling | SlotState::Decoding
            )
        });
        let Some(row_step) = self.padded_row_step else {
            let used: usize = live.map(|s| s.reserved_blocks).sum();
            return used + blocks <= self.config.max_blocks;
        };
        let mut rows = 1usize;
        let mut longest = blocks;
        for s in live {
            rows += 1;
            longest = longest.max(s.reserved_blocks);
        }
        let padded_rows = (rows.div_ceil(row_step) * row_step).min(self.config.max_slots);
        rows == 1 || padded_rows.max(rows) * longest <= self.config.max_blocks
    }

    fn check_invariants(&self) {
        let live: Vec<&OracleSlot> = self
            .slots
            .iter()
            .filter(|s| {
                matches!(
                    s.state,
                    SlotState::Pending | SlotState::Prefilling | SlotState::Decoding
                )
            })
            .collect();
        assert!(live.len() <= self.config.max_slots, "max_slots exceeded");
        let prefilling = live
            .iter()
            .filter(|s| s.state == SlotState::Prefilling)
            .count();
        assert!(prefilling <= 1, "more than one prefilling slot");
        if self.config.max_blocks > 0 && !live.is_empty() {
            if let Some(row_step) = self.padded_row_step {
                if live.len() > 1 {
                    let rows = live.len();
                    let longest = live.iter().map(|s| s.reserved_blocks).max().unwrap_or(0);
                    let padded_rows =
                        (rows.div_ceil(row_step) * row_step).min(self.config.max_slots);
                    assert!(
                        padded_rows.max(rows) * longest <= self.config.max_blocks,
                        "padded block budget over-committed"
                    );
                }
            } else {
                let sum: usize = live.iter().map(|s| s.reserved_blocks).sum();
                assert!(sum <= self.config.max_blocks, "block budget over-committed");
            }
        }
    }

    fn step(&mut self) -> (Vec<SlotId>, Option<(SlotId, Vec<u32>, bool)>) {
        while self.live_count() < self.config.max_slots {
            let pos = if self.pending.is_empty() {
                None
            } else if self.config.max_blocks == 0 {
                Some(0)
            } else {
                let mut chosen = None;
                for (i, req) in self.pending.iter().enumerate() {
                    if self.fits(req.reserved_blocks) {
                        chosen = Some(i);
                        break;
                    }
                    if req.overtaken >= self.config.max_overtakes {
                        break;
                    }
                }
                chosen
            };
            let Some(pos) = pos else { break };
            for i in 0..pos {
                self.pending[i].overtaken += 1;
                assert!(
                    self.pending[i].overtaken <= self.config.max_overtakes,
                    "overtake barrier violated"
                );
            }
            let req = self.pending.remove(pos).expect("pending position valid");
            self.slots.push(OracleSlot {
                id: req.id,
                state: SlotState::Pending,
                prompt: req.prompt,
                generated: Vec::new(),
                params: req.params,
                prefilled: 0,
                cached_prefix: req.cached_prefix,
                finish_reason: None,
                reserved_blocks: req.reserved_blocks,
            });
        }

        if !self.slots.iter().any(|s| s.state == SlotState::Prefilling) {
            if let Some(s) = self.slots.iter_mut().find(|s| s.state == SlotState::Pending) {
                s.state = SlotState::Prefilling;
            }
        }

        self.check_invariants();

        let mut decode: Vec<SlotId> = self
            .slots
            .iter()
            .filter(|s| s.state == SlotState::Decoding)
            .map(|s| s.id)
            .collect();
        decode.sort();

        let prefill = self
            .slots
            .iter()
            .find(|s| s.state == SlotState::Prefilling)
            .map(|s| {
                let start = s.prefilled;
                let rem = s.prompt.len() - start;
                let step = s.params.prefill_step_size;
                let len = if step == 0 {
                    rem
                } else {
                    ref_prefill_chunk_len(step, s.cached_prefix + start).min(rem)
                };
                (
                    s.id,
                    s.prompt[start..start + len].to_vec(),
                    len == rem,
                )
            });
        (decode, prefill)
    }

    fn advance_prefill(&mut self, id: SlotId, chunk_len: usize, final_chunk: bool) {
        if let Some(s) = self.slots.iter_mut().find(|s| s.id == id) {
            assert_eq!(s.state, SlotState::Prefilling);
            s.prefilled = s.prefilled.saturating_add(chunk_len).min(s.prompt.len());
            if final_chunk {
                s.state = SlotState::Decoding;
            }
        }
    }

    fn advance_decode(&mut self, sampled: &[(SlotId, u32, bool)]) {
        for &(id, tok, stop_seq) in sampled {
            let Some(s) = self
                .slots
                .iter_mut()
                .find(|s| s.id == id && s.state == SlotState::Decoding)
            else {
                continue;
            };
            if s.params.stop_tokens.contains(&tok) {
                s.state = SlotState::Finished;
                s.finish_reason = Some(FinishReason::Stop);
                continue;
            }
            s.generated.push(tok);
            if stop_seq {
                s.state = SlotState::Finished;
                s.finish_reason = Some(FinishReason::StopSequence);
                continue;
            }
            if s.generated.len() >= s.params.max_new_tokens {
                s.state = SlotState::Finished;
                s.finish_reason = Some(FinishReason::Length);
            }
        }
    }

    fn cancel(&mut self, id: SlotId) -> bool {
        if let Some(s) = self.slots.iter_mut().find(|s| s.id == id) {
            if matches!(s.state, SlotState::Finished | SlotState::Cancelled) {
                return false;
            }
            s.state = SlotState::Cancelled;
            s.finish_reason = Some(FinishReason::Cancelled);
            true
        } else if let Some(pos) = self.pending.iter().position(|r| r.id == id) {
            self.pending.remove(pos);
            true
        } else {
            false
        }
    }

    fn drain_retired(&mut self) -> BTreeMap<SlotId, (SlotState, Option<FinishReason>, Vec<u32>)> {
        let mut out = BTreeMap::new();
        let mut i = 0;
        while i < self.slots.len() {
            if matches!(
                self.slots[i].state,
                SlotState::Finished | SlotState::Cancelled
            ) {
                let s = self.slots.swap_remove(i);
                out.insert(s.id, (s.state, s.finish_reason, s.generated));
            } else {
                i += 1;
            }
        }
        out
    }
}

fn verify_unit_invariants() {
    COUNTING.store(false, Relaxed);
    let base_live = LIVE.load(Relaxed);

    // kv_block_budget edge cases
    const GB: usize = 1 << 30;
    assert_eq!(kv_block_budget(48 * GB, 8 * GB, 4 << 20, usize::MAX), 8396);
    assert_eq!(kv_block_budget(48 * GB, 8 * GB, 4 << 20, 500), 500);
    assert_eq!(kv_block_budget(12 * GB, 20 * GB, 4 << 20, 500), 1);
    assert_eq!(kv_block_budget(12 * GB, 0, 0, 10), 10);

    {
        let mut planner = BatchPlanner::new(BatcherConfig {
            max_slots: 1,
            max_queue_depth: 2,
            block_size: 4,
            max_blocks: 3,
            max_overtakes: 1,
            per_slot_decode: false,
        });
        let p = |max, step| SlotParams {
            max_new_tokens: max,
            stop_tokens: vec![99],
            stop_sequences: vec![],
            prefill_step_size: step,
            logprobs_top_n: None,
        };
        assert_eq!(
            planner.enqueue(vec![], p(4, 4)),
            Err(PlanEnqueueError::EmptyPrompt)
        );
        let a = planner.enqueue(vec![1, 2, 3, 4], p(1, 0)).unwrap();
        let b = planner.enqueue(vec![5, 6, 7, 8], p(1, 4)).unwrap();
        assert_eq!(
            planner.enqueue(vec![9], p(1, 4)),
            Err(PlanEnqueueError::Saturated)
        );
        let step = planner.next_step(ref_prefill_chunk_len).unwrap();
        let pre = step.prefill.unwrap();
        assert_eq!(pre.slot, a);
        assert_eq!(pre.chunk, vec![1, 2, 3, 4]);
        assert!(pre.final_chunk);
        planner.advance_prefill(a, 4, true);
        assert!(planner.cancel(a));
        assert!(!planner.cancel(a));
        assert!(!planner.cancel(SlotId(999_999_999)));
        planner.advance_decode([(a, 7, false)]);
        let drained = planner.drain_retired();
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].finish_reason, Some(FinishReason::Cancelled));
        assert!(drained[0].generated.is_empty());
        assert!(planner.drain_retired().is_empty());

        let step2 = planner.next_step(ref_prefill_chunk_len).unwrap();
        assert_eq!(step2.prefill.unwrap().slot, b);
        assert!(planner.cancel(b));
        assert_eq!(planner.drain_retired().len(), 1);
        assert!(planner.next_step(ref_prefill_chunk_len).is_none());

        // Deep restored prefix chunk shrinking
        let _ = planner.config().per_slot_decode;
        let deep = planner
            .enqueue_after_prefix((0..4096).collect(), p(2, 2048), 200_000)
            .unwrap();
        let deep_step = planner.next_step(ref_prefill_chunk_len).unwrap();
        let deep_pre = deep_step.prefill.unwrap();
        assert_eq!(deep_pre.slot, deep);
        assert_eq!(deep_pre.chunk.len(), ref_prefill_chunk_len(2048, 200_000));
        assert!(deep_pre.chunk.len() < 2048);
        assert!(!deep_pre.final_chunk);
        assert!(planner.cancel(deep));
        for s in planner.drain_retired() {
            let _ = (&s.enqueued_at, &s.params.stop_sequences, s.params.logprobs_top_n);
        }
    }

    // Exact overtake barrier check
    {
        let mut planner = BatchPlanner::new(BatcherConfig {
            max_slots: 4,
            max_queue_depth: 16,
            block_size: 4,
            max_blocks: 4,
            max_overtakes: 2,
            per_slot_decode: false,
        });
        let p = |max| SlotParams {
            max_new_tokens: max,
            stop_tokens: vec![],
            stop_sequences: vec![],
            prefill_step_size: 4,
            logprobs_top_n: None,
        };
        let s1 = planner.enqueue(vec![1], p(1)).unwrap();
        let s2 = planner.enqueue(vec![2], p(1)).unwrap();
        let big = planner.enqueue(vec![1, 2, 3, 4, 5, 6, 7, 8, 9], p(2)).unwrap();
        let smalls: Vec<SlotId> = (0..4)
            .map(|i| planner.enqueue(vec![10 + i], p(1)).unwrap())
            .collect();
        let _ = planner.next_step(ref_prefill_chunk_len);
        assert_eq!(planner.slots().len(), 4);
        assert!(planner.cancel(smalls[0]));
        assert!(planner.cancel(smalls[1]));
        let _ = planner.drain_retired();
        let _ = planner.next_step(ref_prefill_chunk_len);
        assert!(
            planner.state(smalls[2]).is_none(),
            "barrier failed after max_overtakes"
        );
        assert!(planner.cancel(s1));
        assert!(planner.cancel(s2));
        let _ = planner.drain_retired();
        let _ = planner.next_step(ref_prefill_chunk_len);
        assert!(planner.state(big).is_some());
    }

    assert_eq!(LIVE.load(Relaxed), base_live, "unit checks leaked bytes");
}

fn run_trace(seed: u64, config: BatcherConfig, padded_row_step: Option<usize>, rounds: usize) -> usize {
    let base_live = LIVE.load(Relaxed);
    let mut rng = SplitMix64(seed);
    let mut oracle = Oracle::new(config.clone(), padded_row_step);
    let mut seen_ids: Vec<SlotId> = Vec::new();
    let mut live_ids: Vec<SlotId> = Vec::new();

    // Pre-generate prompts and params outside counting.
    let mut prepared_reqs = Vec::new();
    for r in 0..rounds {
        let count = rng.range(1, 5);
        let mut batch = Vec::with_capacity(count);
        for j in 0..count {
            let prompt_len = match rng.range(0, 5) {
                0 => rng.range(1, 4),
                1 => rng.range(4, 18),
                2 => rng.range(18, 40),
                3 => rng.range(1, 9),
                _ => rng.range(24, 65),
            };
            let prompt: Vec<u32> = (0..prompt_len)
                .map(|k| ((r * 31 + j * 13 + k) % 1000 + 1) as u32)
                .collect();
            let step = match rng.range(0, 5) {
                0 => 0,
                1 => 4,
                2 => 8,
                3 => 16,
                _ => 2048,
            };
            let cached_prefix = if rng.range(0, 4) == 0 {
                rng.range(0, 220_000)
            } else {
                0
            };
            let stop_tokens = if rng.range(0, 3) == 0 {
                vec![777, 888]
            } else {
                vec![]
            };
            let params = SlotParams {
                max_new_tokens: rng.range(1, 10),
                stop_tokens,
                stop_sequences: vec![],
                prefill_step_size: step,
                logprobs_top_n: None,
            };
            batch.push((prompt, params, cached_prefix));
        }
        prepared_reqs.push(batch);
    }

    let start_bytes = BYTES.load(Relaxed);
    {
        COUNTING.store(true, Relaxed);
        let mut planner = BatchPlanner::new(black_box(config.clone()));
        if let Some(step) = padded_row_step {
            planner.pad_rows(black_box(step));
        }
        COUNTING.store(false, Relaxed);

        for req_batch in prepared_reqs {
            for (prompt, params, cached_prefix) in req_batch {
                COUNTING.store(true, Relaxed);
                let res = if cached_prefix > 0 {
                    planner.enqueue_after_prefix(
                        black_box(prompt.clone()),
                        black_box(params.clone()),
                        black_box(cached_prefix),
                    )
                } else {
                    planner.enqueue(black_box(prompt.clone()), black_box(params.clone()))
                };
                COUNTING.store(false, Relaxed);
                match res {
                    Ok(id) => {
                        assert!(oracle.pending.len() < oracle.config.max_queue_depth);
                        oracle.enqueue(id, prompt, params, cached_prefix);
                        seen_ids.push(id);
                        live_ids.push(id);
                    }
                    Err(PlanEnqueueError::Saturated) => {
                        assert!(oracle.pending.len() >= oracle.config.max_queue_depth);
                    }
                    Err(PlanEnqueueError::EmptyPrompt) => panic!("unexpected EmptyPrompt"),
                }
            }

            // Occasionally cancel a random live or pending request (including stale ones).
            if !seen_ids.is_empty() && rng.range(0, 3) == 0 {
                let target = seen_ids[rng.range(0, seen_ids.len())];
                COUNTING.store(true, Relaxed);
                let actual = planner.cancel(black_box(target));
                COUNTING.store(false, Relaxed);
                let expected = oracle.cancel(target);
                assert_eq!(actual, expected, "cancel mismatch for {target:?}");
            }

            // Advance one scheduler iteration.
            let (exp_decode, exp_prefill) = oracle.step();
            COUNTING.store(true, Relaxed);
            let step = planner.next_step(ref_prefill_chunk_len);
            COUNTING.store(false, Relaxed);

            match (exp_decode.is_empty() && exp_prefill.is_none(), step) {
                (true, None) => {}
                (false, Some(actual_step)) => {
                    let mut act_decode = actual_step.decode;
                    act_decode.sort();
                    assert_eq!(act_decode, exp_decode, "decode set mismatch");

                    let act_prefill = actual_step
                        .prefill
                        .map(|p| (p.slot, p.chunk, p.final_chunk));
                    assert_eq!(act_prefill, exp_prefill, "prefill chunk mismatch");

                    // Prepare sampled tokens outside counting.
                    let sampled: Vec<(SlotId, u32, bool)> = exp_decode
                        .iter()
                        .map(|&id| {
                            let tok = match rng.range(0, 12) {
                                0 => 777,
                                _ => rng.range(1, 50) as u32,
                            };
                            let stop_seq = rng.range(0, 11) == 0;
                            (id, tok, stop_seq)
                        })
                        .collect();

                    // Randomly cancel a decoding slot before advance_decode to test race rule.
                    let mut mid_cancel = None;
                    if !exp_decode.is_empty() && rng.range(0, 7) == 0 {
                        mid_cancel = Some(exp_decode[rng.range(0, exp_decode.len())]);
                    }

                    if let Some((slot, ref chunk, final_chunk)) = exp_prefill {
                        COUNTING.store(true, Relaxed);
                        planner.advance_prefill(
                            black_box(slot),
                            black_box(chunk.len()),
                            black_box(final_chunk),
                        );
                        COUNTING.store(false, Relaxed);
                        oracle.advance_prefill(slot, chunk.len(), final_chunk);
                    }
                    if let Some(cid) = mid_cancel {
                        COUNTING.store(true, Relaxed);
                        let ac = planner.cancel(black_box(cid));
                        COUNTING.store(false, Relaxed);
                        let ec = oracle.cancel(cid);
                        assert_eq!(ac, ec);
                    }
                    if !sampled.is_empty() {
                        COUNTING.store(true, Relaxed);
                        planner.advance_decode(black_box(sampled.clone()));
                        COUNTING.store(false, Relaxed);
                        oracle.advance_decode(&sampled);
                    }
                }
                (exp_empty, act) => panic!("step presence mismatch: exp_empty={exp_empty}, act={act:?}"),
            }

            COUNTING.store(true, Relaxed);
            let act_retired = planner.drain_retired();
            COUNTING.store(false, Relaxed);
            let exp_retired = oracle.drain_retired();
            assert_eq!(act_retired.len(), exp_retired.len(), "retired len mismatch");
            let mut act_map = BTreeMap::new();
            for s in act_retired {
                act_map.insert(s.id, (s.state, s.finish_reason, s.generated));
            }
            assert_eq!(act_map, exp_retired, "retired slots mismatch");

            COUNTING.store(true, Relaxed);
            let act_active = planner.active_slots();
            let act_pending = planner.pending_depth();
            let act_reserved = planner.active_reserved_blocks();
            COUNTING.store(false, Relaxed);
            let exp_active = oracle
                .slots
                .iter()
                .filter(|s| matches!(s.state, SlotState::Prefilling | SlotState::Decoding))
                .count();
            let exp_reserved: usize = oracle
                .slots
                .iter()
                .filter(|s| {
                    matches!(
                        s.state,
                        SlotState::Pending | SlotState::Prefilling | SlotState::Decoding
                    )
                })
                .map(|s| s.reserved_blocks)
                .sum();
            assert_eq!(act_active, exp_active);
            assert_eq!(act_pending, oracle.pending.len());
            assert_eq!(act_reserved, exp_reserved);
            if config.max_blocks > 0 && padded_row_step.is_none() {
                assert!(act_reserved <= config.max_blocks);
            }
        }

        // Drain everything to completion.
        loop {
            let (exp_decode, exp_prefill) = oracle.step();
            COUNTING.store(true, Relaxed);
            let step = planner.next_step(ref_prefill_chunk_len);
            COUNTING.store(false, Relaxed);
            let Some(actual_step) = step else {
                assert!(exp_decode.is_empty() && exp_prefill.is_none());
                break;
            };
            let mut act_decode = actual_step.decode;
            act_decode.sort();
            assert_eq!(act_decode, exp_decode);
            let act_prefill = actual_step
                .prefill
                .map(|p| (p.slot, p.chunk, p.final_chunk));
            assert_eq!(act_prefill, exp_prefill);
            if let Some((slot, ref chunk, final_chunk)) = exp_prefill {
                COUNTING.store(true, Relaxed);
                planner.advance_prefill(black_box(slot), chunk.len(), final_chunk);
                COUNTING.store(false, Relaxed);
                oracle.advance_prefill(slot, chunk.len(), final_chunk);
            }
            if !exp_decode.is_empty() {
                let sampled: Vec<(SlotId, u32, bool)> =
                    exp_decode.iter().map(|&id| (id, 42u32, false)).collect();
                COUNTING.store(true, Relaxed);
                planner.advance_decode(black_box(sampled.clone()));
                COUNTING.store(false, Relaxed);
                oracle.advance_decode(&sampled);
            }
            COUNTING.store(true, Relaxed);
            let act_retired = planner.drain_retired();
            COUNTING.store(false, Relaxed);
            let exp_retired = oracle.drain_retired();
            assert_eq!(act_retired.len(), exp_retired.len());
            let mut act_map = BTreeMap::new();
            for s in act_retired {
                act_map.insert(s.id, (s.state, s.finish_reason, s.generated));
            }
            assert_eq!(act_map, exp_retired);
        }

        assert_eq!(planner.active_slots(), 0);
        assert_eq!(planner.pending_depth(), 0);
        assert!(planner.slots().is_empty());
        // `planner` drops here while COUNTING is false.
    }

    let score = BYTES.load(Relaxed) - start_bytes;
    drop(oracle);
    drop(live_ids);
    drop(seen_ids);
    assert_eq!(LIVE.load(Relaxed), base_live, "leaked live bytes");
    score
}

fn main() {
    verify_unit_invariants();

    let cfg_sum = BatcherConfig {
        max_slots: 8,
        max_queue_depth: 64,
        block_size: 8,
        max_blocks: 28,
        max_overtakes: 3,
        per_slot_decode: false,
    };
    let cfg_padded = BatcherConfig {
        max_slots: 8,
        max_queue_depth: 64,
        block_size: 8,
        max_blocks: 48,
        max_overtakes: 4,
        per_slot_decode: false,
    };
    let cfg_unbounded = BatcherConfig {
        max_slots: 6,
        max_queue_depth: 48,
        block_size: 16,
        max_blocks: 0,
        max_overtakes: 2,
        per_slot_decode: false,
    };

    let mut score = 0usize;
    // Two independent deterministic passes.
    for seed in [0xA11C_E5ED_0001_0001u64, 0xB22D_F6FE_0002_0002u64] {
        score += run_trace(seed, cfg_sum.clone(), None, 120);
        score += run_trace(seed ^ 0x5555_AAAA, cfg_padded.clone(), Some(4), 100);
        score += run_trace(seed ^ 0x9999_6666, cfg_unbounded.clone(), None, 80);
    }

    println!("{{\"score\":{score}}}");
}
