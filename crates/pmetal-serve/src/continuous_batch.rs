//! Continuous-batching scheduler.
//!
//! This module is the *scheduling* half of continuous batching: a slot pool
//! with a bounded, fair pending queue, lifecycle tracking, and a planner that
//! tells the caller what to run on each iteration. It does not touch the
//! model or the KV cache; [`crate::continuous_pump`] and
//! [`crate::continuous_driver`] do.
//!
//! The scheduling is iteration-level: the batch is re-formed after every
//! model step, so a request joins as soon as a slot is free and leaves the
//! step it finishes, instead of waiting for the slowest request of a fixed
//! batch (Orca, Yu et al., OSDI 2022).
//!
//! # Lifecycle
//!
//! ```text
//!   enqueue(req)
//!         │
//!         ▼
//!  [Pending] ──assign──▶ [Prefilling] ──prefilled──▶ [Decoding]
//!                                                        │
//!                                     stop/EOS/cancel    │
//!                                                        ▼
//!                                                 [Finished|Cancelled]
//! ```
//!
//! A request enters as `Pending` and waits until a slot is free. When a
//! slot opens up the scheduler moves the request into `Prefilling`,
//! processes its prompt, then flips it to `Decoding` so the next batched
//! forward pass samples one token per slot. Finished or cancelled slots
//! are retired and their resources released for the next `Pending`
//! request.
//!
//! # Iterations
//!
//! Each iteration ([`Step`]) decodes one token for every `Decoding` slot and,
//! if a slot is `Prefilling`, runs one chunk of its prompt after it. A long
//! prompt therefore delays the decoding slots by one chunk per token and no
//! more, where running a whole prompt before the next decode would stall
//! every stream for its entire prefill (stall-free chunked prefill, Agrawal
//! et al., Sarathi-Serve, OSDI 2024).
//!
//! A request's chunk boundaries are those of the single-request path
//! ([`prefill_chunk_len`]), whatever else is in flight. The boundaries are
//! part of the numerics of a prefill (the keys and values of a chunk are
//! computed with different kernel shapes, and a quantized cache attends the
//! earlier chunks dequantized), so shrinking a chunk to fit a latency target
//! would make a reply depend on its neighbours. A deployment that wants a
//! shorter stall sets a smaller `prefill_step_size`, which every path honors.
//!
//! At most one slot prefills at a time: prefill is compute-bound and fills
//! the GPU on its own, so running two together finishes neither sooner.
//!
//! # Admission
//!
//! Admission is constrained by slot count and by a token-block budget for
//! the KV cache. Each request reserves
//! `ceil((cached_prefix + prompt_tokens + max_new_tokens) / block_size)`
//! blocks while it is active, clamped to the full budget so an oversized
//! request can still run alone. The reservation is the request's worst case,
//! so an admitted request never runs out of memory part-way and nothing is
//! ever preempted. The scheduler scans the pending queue for the first
//! request that fits, which keeps a large request from blocking small ones;
//! to keep small ones from starving a large one, a request that has been
//! overtaken [`BatcherConfig::max_overtakes`] times becomes a barrier that
//! nothing behind it passes until it is admitted.
//!
//! # Decode path selection
//!
//! The driver runs a decode step as one fused `[N_active, 1]` forward over a
//! shared [`pmetal_cache::kv_cache::FusedBatchKVCache`] when the model
//! supports it ([`pmetal_models::dispatcher::DynamicModel::supports_fused_batched`])
//! and the cache is a plain dense one, and otherwise as one forward per slot
//! on that slot's own cache. See [`crate::continuous_driver`].
//!
//! # Hybrid models
//!
//! Models with recurrent layers (Qwen 3.5 / 3.6 / 3.8 and Qwen4Exp
//! gated-delta-net, NemotronH and Granite 4.0-H Mamba2) take the per-slot
//! path, each slot with its own recurrent state beside its KV cache
//! ([`crate::continuous_driver::ContinuousEngineState::with_recurrent_state`]),
//! reset when the slot is freed. Their prefix cache entries hold the
//! recurrent state of the end of the prompt beside the KV snapshot, and serve
//! a request that repeats the whole of an earlier prompt (state cannot be cut
//! back to a shorter prefix). The fused `[N, 1]` decode carries no recurrent
//! state and refuses them.

use pmetal_models::generation::prefill_chunk_len;

use crate::batch_plan::{BatchPlanner, PlanEnqueueError};
pub use crate::batch_plan::{
    BatcherConfig, DEVICE_MEMORY_SHARE, FinishReason, PreemptedSlot, PrefillChunk, Slot, SlotId,
    SlotParams, SlotState, Step, kv_block_budget,
};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EnqueueError {
    #[error("queue saturated (max_queue_depth reached)")]
    Saturated,
    #[error("empty prompt")]
    EmptyPrompt,
    /// The request's event channel can't hold every event it may produce.
    /// The scheduler never waits on one slow reader, since that would stall
    /// every other slot, so a full channel would lose tokens.
    #[error("event channel holds {capacity} events; the request can produce {needed}")]
    ChannelTooSmall { capacity: usize, needed: usize },
}

/// The continuous batching scheduler.
///
/// Tick the scheduler in a loop: `next_step()` tells you what to
/// do, then you call `advance_prefill` or `advance_decode` back with the
/// sampled tokens to update slot state. Finished slots are moved to an
/// outbox the caller drains via `drain_retired()`.
pub struct ContinuousBatcher {
    planner: BatchPlanner,
}

impl ContinuousBatcher {
    /// Create a new batcher with the given config.
    pub fn new(config: BatcherConfig) -> Self {
        Self {
            planner: BatchPlanner::new(config),
        }
    }

    /// Count the block budget as one padded buffer instead of a sum.
    ///
    /// Requests that decode together in a fused batch live in one buffer of
    /// `rows` rows, each as long as the longest request, with the number of
    /// rows rounded up to a multiple of `row_step`. The memory the batch
    /// takes is then `rows * longest`, not the sum of what each request
    /// needs, and admission has to charge it that way.
    pub fn pad_rows(&mut self, row_step: usize) {
        self.planner.pad_rows(row_step);
    }

    /// Config snapshot.
    pub fn config(&self) -> &BatcherConfig {
        self.planner.config()
    }

    /// Number of currently active slots (Prefilling or Decoding).
    pub fn active_slots(&self) -> usize {
        self.planner.active_slots()
    }

    /// Depth of the pending queue.
    pub fn pending_depth(&self) -> usize {
        self.planner.pending_depth()
    }

    /// Enqueue a new request. Returns its `SlotId`; the caller uses this
    /// to correlate generated tokens and the final outcome.
    pub fn enqueue(
        &mut self,
        prompt: Vec<u32>,
        params: SlotParams,
    ) -> Result<SlotId, EnqueueError> {
        self.planner
            .enqueue(prompt, params)
            .map_err(|err| match err {
                PlanEnqueueError::EmptyPrompt => EnqueueError::EmptyPrompt,
                PlanEnqueueError::Saturated => EnqueueError::Saturated,
            })
    }

    /// Enqueue a request whose first `cached_prefix` tokens are already in
    /// its KV cache (a prefix-cache hit): `prompt` is the rest. The active KV
    /// cache holds the prefix too, so the reservation counts it, and chunk
    /// sizing starts at its depth.
    pub fn enqueue_after_prefix(
        &mut self,
        prompt: Vec<u32>,
        params: SlotParams,
        cached_prefix: usize,
    ) -> Result<SlotId, EnqueueError> {
        self.planner
            .enqueue_after_prefix(prompt, params, cached_prefix)
            .map_err(|err| match err {
                PlanEnqueueError::EmptyPrompt => EnqueueError::EmptyPrompt,
                PlanEnqueueError::Saturated => EnqueueError::Saturated,
            })
    }

    /// Allocate a fresh [`SlotId`] before the request enters the active queue
    /// (for shared-prefix burst coalescing).
    pub fn reserve_slot_id(&self) -> SlotId {
        self.planner.reserve_slot_id()
    }

    /// Enqueue a request under a previously reserved [`SlotId`] after
    /// `cached_prefix` restored tokens.
    pub fn enqueue_with_id_after_prefix(
        &mut self,
        id: SlotId,
        prompt: Vec<u32>,
        params: SlotParams,
        cached_prefix: usize,
    ) -> Result<SlotId, EnqueueError> {
        self.planner
            .enqueue_with_id_after_prefix(id, prompt, params, cached_prefix)
            .map_err(|err| match err {
                PlanEnqueueError::EmptyPrompt => EnqueueError::EmptyPrompt,
                PlanEnqueueError::Saturated => EnqueueError::Saturated,
            })
    }

    /// Enqueue a preempted slot for schedule-exact `decode_replay` continuation.
    pub fn enqueue_resumed(
        &mut self,
        id: SlotId,
        prompt_suffix: Vec<u32>,
        generated: Vec<u32>,
        params: SlotParams,
        cached_prefix: usize,
        grammar_replay: usize,
    ) -> Result<SlotId, EnqueueError> {
        self.planner
            .enqueue_resumed(
                id,
                prompt_suffix,
                generated,
                params,
                cached_prefix,
                grammar_replay,
            )
            .map_err(|err| match err {
                PlanEnqueueError::EmptyPrompt => EnqueueError::EmptyPrompt,
                PlanEnqueueError::Saturated => EnqueueError::Saturated,
            })
    }

    /// Pin an absolute prompt position as a shared-prefix coalescing checkpoint
    /// on a leader slot so its prefill chunk stops cleanly at `abs_pos`.
    pub fn add_coalesce_checkpoint(&mut self, slot: SlotId, abs_pos: usize) -> bool {
        self.planner.add_coalesce_checkpoint(slot, abs_pos)
    }

    /// Preempt an active decoding/replaying slot, returning its schedule-exact
    /// [`PreemptedSlot`] snapshot (`decode_replay = generated.len()`).
    pub fn preempt(&mut self, slot: SlotId) -> Option<PreemptedSlot> {
        self.planner.preempt(slot)
    }

    /// Number of queued `decode_replay` tokens remaining for `slot` (`0` if none).
    #[must_use]
    pub fn decode_replay_remaining(&self, slot: SlotId) -> usize {
        self.planner.decode_replay_remaining(slot)
    }

    /// Advance 1-token schedule-exact `decode_replay` steps for resumed slots.
    pub fn advance_decode_replay<I>(&mut self, replayed: I)
    where
        I: IntoIterator<Item = (SlotId, u32)>,
    {
        self.planner.advance_decode_replay(replayed);
    }

    /// Remaining output token headroom (`max_new_tokens - generated.len()`) for `slot`.
    pub fn remaining_tokens(&self, slot: SlotId) -> Option<usize> {
        self.planner.remaining_tokens(slot)
    }

    #[cfg(test)]
    fn active_reserved_blocks(&self) -> usize {
        self.planner.active_reserved_blocks()
    }

    /// Plan the next iteration, or `None` when there is nothing to do.
    ///
    /// Every `Decoding` slot decodes one token, and the slot that is
    /// `Prefilling` (there is at most one) gets one chunk of its prompt after
    /// them, so a long prompt never holds the others up for more than a chunk.
    pub fn next_step(&mut self) -> Option<Step> {
        self.planner.next_step(prefill_chunk_len)
    }

    /// Update slot state after a prefill chunk has been processed.
    ///
    /// `chunk_len` is the number of tokens actually consumed (what the
    /// caller fed to `forward`). When `final_chunk` is true, the slot
    /// transitions to `Decoding` so the next tick will include it in a
    /// batched decode.
    pub fn advance_prefill(&mut self, slot: SlotId, chunk_len: usize, final_chunk: bool) {
        self.planner.advance_prefill(slot, chunk_len, final_chunk);
    }

    /// Update slot state after a batched decode step.
    ///
    /// `sampled` is a map from slot id → (sampled token, stop-sequence
    /// match). A slot is retired when:
    /// - the sampled token is in its `stop_tokens`, OR
    /// - `stop_match` is `true` (caller detected a stop sequence in the
    ///   decoded text), OR
    /// - `generated.len()` reaches `max_new_tokens`.
    pub fn advance_decode<I>(&mut self, sampled: I)
    where
        I: IntoIterator<Item = (SlotId, u32, bool)>,
    {
        self.planner.advance_decode(sampled);
    }

    /// Cancel a slot (client disconnect, shutdown, etc).
    ///
    /// Marks the slot `Cancelled` so the next `drain_retired` sweep
    /// collects it. The scheduler doesn't drop the KV state here — that
    /// happens when the model-side driver sees the state flip and
    /// releases per-slot resources.
    pub fn cancel(&mut self, slot: SlotId) -> bool {
        self.planner.cancel(slot)
    }

    /// Move every `Finished` / `Cancelled` slot out of the active set
    /// and into an outbox, returning them to the caller. Call this
    /// after each step to drain completed work and free slots for the
    /// pending queue.
    pub fn drain_retired(&mut self) -> Vec<Slot> {
        self.planner.drain_retired()
    }

    /// The state of a live slot.
    pub fn state(&self, slot: SlotId) -> Option<SlotState> {
        self.planner.state(slot)
    }

    /// Inspect the live slots without taking ownership.
    pub fn slots(&self) -> &[Slot] {
        self.planner.slots()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(max: usize) -> SlotParams {
        SlotParams {
            max_new_tokens: max,
            stop_tokens: vec![],
            stop_sequences: vec![],
            prefill_step_size: 4,
            logprobs_top_n: None,
        }
    }

    fn prefill_of(step: Option<Step>) -> PrefillChunk {
        step.expect("a step")
            .prefill
            .expect("a prefill chunk in the step")
    }

    fn decode_of(step: Option<Step>) -> Vec<SlotId> {
        step.expect("a step").decode
    }

    #[test]
    fn enqueue_rejects_empty_prompt() {
        let mut b = ContinuousBatcher::new(BatcherConfig::default());
        let err = b.enqueue(vec![], params(16)).unwrap_err();
        assert!(matches!(err, EnqueueError::EmptyPrompt));
    }

    #[test]
    fn enqueue_respects_queue_depth() {
        let mut b = ContinuousBatcher::new(BatcherConfig {
            max_slots: 1,
            max_queue_depth: 2,
            ..BatcherConfig::default()
        });
        b.enqueue(vec![1], params(1)).unwrap();
        b.enqueue(vec![1], params(1)).unwrap();
        let err = b.enqueue(vec![1], params(1)).unwrap_err();
        assert!(matches!(err, EnqueueError::Saturated));
    }

    #[test]
    fn prefill_emits_chunks_of_configured_size() {
        let mut b = ContinuousBatcher::new(BatcherConfig::default());
        let id = b
            .enqueue(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10], params(4))
            .unwrap();

        let first = prefill_of(b.next_step());
        assert_eq!(
            (first.slot, first.chunk, first.final_chunk),
            (id, vec![1, 2, 3, 4], false)
        );
        b.advance_prefill(id, 4, false);

        let second = prefill_of(b.next_step());
        assert_eq!(second.chunk, vec![5, 6, 7, 8]);
        b.advance_prefill(id, 4, false);

        let third = prefill_of(b.next_step());
        assert_eq!(third.chunk, vec![9, 10]);
        assert!(third.final_chunk);
        b.advance_prefill(id, 2, true);

        assert_eq!(decode_of(b.next_step()), vec![id]);
    }

    /// A step size of zero is the single-request path's "whole prompt in one
    /// forward".
    #[test]
    fn a_zero_step_size_prefills_the_prompt_in_one_chunk() {
        let mut b = ContinuousBatcher::new(BatcherConfig::default());
        let prompt: Vec<u32> = (1..=100).collect();
        let slot_params = SlotParams {
            prefill_step_size: 0,
            ..params(4)
        };
        b.enqueue(prompt.clone(), slot_params).unwrap();
        let chunk = prefill_of(b.next_step());
        assert_eq!(chunk.chunk, prompt);
        assert!(chunk.final_chunk);
    }

    /// Chunks shrink with the depth they start at, a restored prefix counted,
    /// exactly as the single-request path's do.
    #[test]
    fn chunks_start_from_the_depth_of_a_restored_prefix() {
        let mut b = ContinuousBatcher::new(BatcherConfig::default());
        let step = 2048;
        let depth = 200_000;
        let slot_params = SlotParams {
            prefill_step_size: step,
            ..params(4)
        };
        b.enqueue_after_prefix((0..4096).collect(), slot_params, depth)
            .unwrap();
        let chunk = prefill_of(b.next_step());
        assert_eq!(chunk.chunk.len(), prefill_chunk_len(step, depth));
        assert!(
            chunk.chunk.len() < step,
            "a deep prefill runs shorter chunks"
        );
    }

    /// The reply a request gets must not depend on its neighbours, so its
    /// chunks do not shrink when other slots are decoding: a long prompt is
    /// interleaved with their decode steps, one chunk per step.
    #[test]
    fn a_long_prefill_interleaves_with_decoding_without_changing_its_chunks() {
        let mut b = ContinuousBatcher::new(BatcherConfig {
            max_slots: 2,
            ..BatcherConfig::default()
        });
        let a = b.enqueue(vec![1], params(100)).unwrap();
        let prompt: Vec<u32> = (10..22).collect();
        let long = b.enqueue(prompt.clone(), params(4)).unwrap();

        let step = b.next_step().unwrap();
        assert!(step.decode.is_empty());
        assert_eq!(step.prefill.as_ref().unwrap().slot, a);
        b.advance_prefill(a, 1, true);

        let mut fed = Vec::new();
        let mut steps_with_decode = 0;
        loop {
            let step = b.next_step().unwrap();
            if step.decode.contains(&a) {
                steps_with_decode += 1;
                b.advance_decode([(a, 7u32, false)]);
            }
            let chunk = step.prefill.expect("the long prompt is still prefilling");
            assert_eq!(chunk.slot, long);
            fed.extend_from_slice(&chunk.chunk);
            b.advance_prefill(long, chunk.chunk.len(), chunk.final_chunk);
            if chunk.final_chunk {
                break;
            }
        }
        assert_eq!(fed, prompt);
        assert_eq!(steps_with_decode, 3, "a decode step ran before each chunk");
    }

    #[test]
    fn fifo_ordering_of_pending_requests() {
        let mut b = ContinuousBatcher::new(BatcherConfig {
            max_slots: 1,
            max_queue_depth: 16,
            ..BatcherConfig::default()
        });

        let a = b.enqueue(vec![1, 2], params(1)).unwrap();
        let c = b.enqueue(vec![3, 4], params(1)).unwrap();
        let d = b.enqueue(vec![5, 6], params(1)).unwrap();
        assert_eq!(b.pending_depth(), 3);

        // Only slot 'a' should start prefilling first.
        assert_eq!(prefill_of(b.next_step()).slot, a);

        // Finish a: prefill (one chunk covers 2 tokens), decode 1, stop-token.
        b.advance_prefill(a, 2, true);
        b.advance_decode([(a, 99u32, false)]);
        // generated.len() == 1 == max_new_tokens → Finished.
        assert_eq!(
            b.slots().iter().find(|s| s.id == a).unwrap().finish_reason,
            Some(FinishReason::Length)
        );
        let retired = b.drain_retired();
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].id, a);

        // Now c should be up next.
        assert_eq!(prefill_of(b.next_step()).slot, c);

        // And d is still pending.
        assert_eq!(b.pending_depth(), 1);
        assert!(b.planner.has_pending(d));
    }

    #[test]
    fn batched_decode_includes_all_decoding_slots() {
        let mut b = ContinuousBatcher::new(BatcherConfig {
            max_slots: 3,
            max_queue_depth: 16,
            ..BatcherConfig::default()
        });

        let a = b.enqueue(vec![1], params(8)).unwrap();
        let c = b.enqueue(vec![2], params(8)).unwrap();
        let d = b.enqueue(vec![3], params(8)).unwrap();

        // Prefill all three serially.
        for id in [a, c, d] {
            assert_eq!(prefill_of(b.next_step()).slot, id);
            b.advance_prefill(id, 1, true);
        }

        let slots = decode_of(b.next_step());
        assert_eq!(slots.len(), 3);
        assert!(slots.contains(&a) && slots.contains(&c) && slots.contains(&d));
    }

    #[test]
    fn stop_token_retires_slot() {
        let mut b = ContinuousBatcher::new(BatcherConfig::default());
        let params = SlotParams {
            max_new_tokens: 16,
            stop_tokens: vec![7],
            stop_sequences: vec![],
            prefill_step_size: 4,
            logprobs_top_n: None,
        };
        let id = b.enqueue(vec![1, 2, 3], params).unwrap();
        let _ = b.next_step(); // Prefill
        b.advance_prefill(id, 3, true);
        let _ = b.next_step(); // Decode
        b.advance_decode([(id, 7u32, false)]); // stop token

        let retired = b.drain_retired();
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].finish_reason, Some(FinishReason::Stop));
        // Stop token shouldn't be appended to the output.
        assert!(retired[0].generated.is_empty());
    }

    #[test]
    fn cancel_pending_removes_from_queue() {
        let mut b = ContinuousBatcher::new(BatcherConfig {
            max_slots: 1,
            max_queue_depth: 16,
            ..BatcherConfig::default()
        });
        let _active = b.enqueue(vec![1], params(1)).unwrap();
        let queued = b.enqueue(vec![2], params(1)).unwrap();
        // Step once so `_active` is pulled into the slot pool; `queued`
        // remains in the pending queue.
        let _ = b.next_step();
        assert_eq!(b.pending_depth(), 1);

        assert!(b.cancel(queued));
        assert_eq!(b.pending_depth(), 0);
    }

    #[test]
    fn cancel_active_retires_next_drain() {
        let mut b = ContinuousBatcher::new(BatcherConfig::default());
        let id = b.enqueue(vec![1, 2, 3], params(8)).unwrap();
        let _ = b.next_step();
        b.advance_prefill(id, 3, true);
        assert!(b.cancel(id));

        let retired = b.drain_retired();
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].finish_reason, Some(FinishReason::Cancelled));
    }

    /// A slot cancelled while its decode step ran is not given the token that
    /// step sampled, and keeps its `Cancelled` outcome.
    #[test]
    fn a_cancelled_slot_takes_no_token_from_its_step() {
        let mut b = ContinuousBatcher::new(BatcherConfig::default());
        let id = b.enqueue(vec![1], params(1)).unwrap();
        let _ = b.next_step();
        b.advance_prefill(id, 1, true);
        assert!(b.cancel(id));
        b.advance_decode([(id, 5u32, false)]);

        let retired = b.drain_retired();
        assert_eq!(retired[0].finish_reason, Some(FinishReason::Cancelled));
        assert!(retired[0].generated.is_empty());
    }

    #[test]
    fn idle_when_no_work() {
        let mut b = ContinuousBatcher::new(BatcherConfig::default());
        assert!(b.next_step().is_none());
    }

    #[test]
    fn drain_retired_frees_slots_for_pending() {
        let mut b = ContinuousBatcher::new(BatcherConfig {
            max_slots: 1,
            max_queue_depth: 16,
            ..BatcherConfig::default()
        });
        let a = b.enqueue(vec![1], params(1)).unwrap();
        let c = b.enqueue(vec![2], params(1)).unwrap();
        let _ = b.next_step();
        b.advance_prefill(a, 1, true);
        b.advance_decode([(a, 99u32, false)]);
        assert_eq!(b.drain_retired().len(), 1);

        // c should now be eligible.
        assert_eq!(prefill_of(b.next_step()).slot, c);
    }

    fn block_config(max_blocks: usize, max_overtakes: usize) -> BatcherConfig {
        BatcherConfig {
            max_slots: 4,
            max_queue_depth: 64,
            block_size: 4,
            max_blocks,
            max_overtakes,
            per_slot_decode: false,
        }
    }

    #[test]
    fn block_budget_holds_request_until_blocks_free() {
        let mut b = ContinuousBatcher::new(block_config(3, 16));
        let a = b.enqueue(vec![1, 2, 3, 4], params(1)).unwrap(); // 5 tokens -> 2 blocks
        let c = b.enqueue(vec![5, 6, 7, 8], params(1)).unwrap(); // 5 tokens -> 2 blocks

        assert_eq!(prefill_of(b.next_step()).slot, a);
        assert_eq!(b.active_reserved_blocks(), 2);
        assert_eq!(b.pending_depth(), 1);
        assert!(b.planner.has_pending(c));

        b.advance_prefill(a, 4, true);
        b.advance_decode([(a, 99u32, false)]);
        assert_eq!(b.drain_retired().len(), 1);

        assert_eq!(prefill_of(b.next_step()).slot, c);
    }

    #[test]
    fn block_scheduler_skips_head_of_line_when_later_request_fits() {
        let mut b = ContinuousBatcher::new(block_config(3, 16));
        let active = b.enqueue(vec![1, 2, 3, 4], params(4)).unwrap(); // 2 blocks
        let big = b.enqueue(vec![5, 6, 7, 8], params(4)).unwrap(); // 2 blocks
        let small = b.enqueue(vec![9], params(1)).unwrap(); // 1 block

        assert_eq!(prefill_of(b.next_step()).slot, active);

        assert!(b.slots().iter().any(|s| s.id == small));
        assert!(b.planner.has_pending(big));
        assert_eq!(b.pending_depth(), 1);
        assert_eq!(b.active_reserved_blocks(), 3);
    }

    /// Requests that decode in one padded buffer cost `rows * longest`, not
    /// the sum of what each needs: beside a long request, every row is as
    /// long as it is.
    #[test]
    fn padded_admission_charges_rows_times_the_longest_request() {
        let mut b = ContinuousBatcher::new(BatcherConfig {
            max_slots: 8,
            ..block_config(16, 16)
        });
        b.pad_rows(4);
        // 4 blocks, then one-block requests.
        let _long = b.enqueue(vec![1, 2, 3, 4, 5, 6, 7, 8], params(8)).unwrap();
        for i in 0..5 {
            b.enqueue(vec![20 + i], params(1)).unwrap();
        }
        let _ = b.next_step();
        // Rows come in fours: four rows of four blocks fill the budget, and a
        // fifth request would need eight such rows, though the blocks it and
        // the others reserve add up to far less.
        assert_eq!(b.slots().len(), 4);
        assert_eq!(b.pending_depth(), 2);
        assert!(b.active_reserved_blocks() < 16);

        // The same requests are all admitted when only their sum counts.
        let mut sum = ContinuousBatcher::new(BatcherConfig {
            max_slots: 8,
            ..block_config(16, 16)
        });
        sum.enqueue(vec![1, 2, 3, 4, 5, 6, 7, 8], params(8))
            .unwrap();
        for i in 0..5 {
            sum.enqueue(vec![20 + i], params(1)).unwrap();
        }
        let _ = sum.next_step();
        assert_eq!(sum.slots().len(), 6);
    }

    /// The KV budget is what the device can hold beside the model, in blocks,
    /// never more than every slot could fill and never none.
    #[test]
    fn the_kv_budget_follows_the_device_and_the_model() {
        const GB: usize = 1 << 30;
        let block = 4 << 20; // 4 MiB of K/V per block
        // A 64 GB Mac recommending 48 GB, 8 GB resident: 85% of 48 is 40.8,
        // 32.8 GB free, in blocks of 4 MiB.
        assert_eq!(kv_block_budget(48 * GB, 8 * GB, block, usize::MAX), 8396);
        // The same model on a 16 GB Mac recommending 11.8 GB: 10 GB less 8.
        let small = kv_block_budget(12 * GB, 8 * GB, block, usize::MAX);
        assert!((1..1000).contains(&small), "{small}");
        // Every slot can never use more than its context.
        assert_eq!(kv_block_budget(48 * GB, 8 * GB, block, 500), 500);
        // A model that fills the device still gets a block, so a request
        // can run alone.
        assert_eq!(kv_block_budget(12 * GB, 20 * GB, block, 500), 1);
    }

    /// Small requests may pass a large one that doesn't fit yet, but only so
    /// many times: after that it holds the line, so a steady stream of small
    /// requests cannot keep it out for good.
    #[test]
    fn a_request_overtaken_too_often_holds_the_line() {
        let mut b = ContinuousBatcher::new(block_config(4, 2));
        // One block each; the first two stay active throughout.
        let first = b.enqueue(vec![1], params(1)).unwrap();
        let second = b.enqueue(vec![2], params(1)).unwrap();
        // Three blocks: fits only once at most one other request is active.
        let big = b
            .enqueue(vec![3, 4, 5, 6, 7, 8, 9, 10, 11], params(2))
            .unwrap();
        let smalls: Vec<SlotId> = (0..6)
            .map(|i| b.enqueue(vec![20 + i], params(1)).unwrap())
            .collect();

        let admitted =
            |b: &ContinuousBatcher| -> Vec<SlotId> { b.slots().iter().map(|s| s.id).collect() };
        let _ = b.next_step();
        assert_eq!(admitted(&b), vec![first, second, smalls[0], smalls[1]]);

        // Retire the two smalls: one block each frees, the big one still
        // needs three and has now been passed twice.
        for id in [smalls[0], smalls[1]] {
            b.cancel(id);
        }
        b.drain_retired();
        let _ = b.next_step();
        assert!(
            !admitted(&b).contains(&smalls[2]),
            "a request overtaken max_overtakes times holds the line"
        );
        assert_eq!(b.planner.front_pending_id(), Some(big));

        // Once the others leave, the big one goes first.
        for id in [first, second] {
            b.cancel(id);
        }
        b.drain_retired();
        let _ = b.next_step();
        assert!(admitted(&b).contains(&big));
    }
}
