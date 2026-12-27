//! Pure-`std` continuous-batching scheduler core.
//!
//! Manages the slot pool, bounded fair pending queue, KV token-block budget
//! reservation (sum or padded-row mode), overtake-barrier admission, and
//! chunked prefill/decode [`Step`] planning without depending on model or
//! runtime crates.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Opaque identifier for a request in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(pub u64);

impl SlotId {
    fn next() -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        SlotId(COUNTER.fetch_add(1, Ordering::Relaxed))
    }
}

/// Sampling + stopping config attached to a slot.
///
/// Kept decoupled from model-side generation config types so this module stays
/// pure `std`.
#[derive(Debug, Clone)]
pub struct SlotParams {
    pub max_new_tokens: usize,
    pub stop_tokens: Vec<u32>,
    pub stop_sequences: Vec<String>,
    /// Chunked prefill size (tokens per forward during the Prefilling phase).
    pub prefill_step_size: usize,
    /// When `Some(n)`, the driver emits per-token log-probabilities
    /// alongside the sampled token — `n == 0` means the chosen-token
    /// logprob only; `n > 0` includes the top-`n` alternatives. `None`
    /// (default) skips the logprob computation entirely.
    pub logprobs_top_n: Option<usize>,
}

/// One slot in the batch.
#[non_exhaustive]
pub struct Slot {
    pub id: SlotId,
    pub state: SlotState,
    /// The prompt tokens to prefill: the whole prompt, or on a prefix-cache
    /// hit only the part after the restored prefix.
    pub prompt: Vec<u32>,
    pub generated: Vec<u32>,
    pub params: SlotParams,
    /// Index into `prompt` marking how many prompt tokens have been
    /// prefilled so far. Advances during chunked prefill.
    pub prefilled: usize,
    /// Tokens of the prompt already in the slot's KV cache before `prompt`
    /// starts (a restored prefix); chunk sizing counts them as depth.
    pub cached_prefix: usize,
    /// Epoch-style counter for ordering ticks deterministically.
    pub enqueued_at: Instant,
    /// Final reason, populated only after transition to
    /// `SlotState::Finished` or `SlotState::Cancelled`.
    pub finish_reason: Option<FinishReason>,
    /// Reserved token blocks for this request while the slot is active.
    pub reserved_blocks: usize,
}

/// State machine for a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SlotState {
    /// Waiting for a slot to open up.
    Pending,
    /// Prompt is being processed (may span multiple steps).
    Prefilling,
    /// Prompt done; per-step batched decode is producing completion tokens.
    Decoding,
    /// Terminated normally (stop token / EOS / length limit).
    Finished,
    /// Terminated by the caller (client disconnect, shutdown, etc).
    Cancelled,
}

/// Terminal outcome of a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FinishReason {
    /// Hit `max_new_tokens`.
    Length,
    /// Emitted a stop token.
    Stop,
    /// Hit a stop sequence in decoded text.
    StopSequence,
    /// Client cancelled or scheduler retired.
    Cancelled,
}

/// Scheduler configuration.
#[derive(Debug, Clone)]
pub struct BatcherConfig {
    /// Maximum number of concurrently Decoding or Prefilling slots.
    pub max_slots: usize,
    /// Upper bound on the pending queue — new requests are rejected when this
    /// is exceeded.
    pub max_queue_depth: usize,
    /// Token block size used by the paged-KV admission policy.
    pub block_size: usize,
    /// Maximum active token blocks. `0` disables the block-budget gate.
    pub max_blocks: usize,
    /// How many later requests may be admitted ahead of a pending one that
    /// does not fit the block budget yet. Past it the request is a barrier:
    /// nothing behind it is admitted until it is, so a stream of small
    /// requests cannot starve a large one.
    pub max_overtakes: usize,
    /// Decode every request on its own cache, one forward per request, even
    /// for a model that can decode a batch as one forward.
    pub per_slot_decode: bool,
}

impl Default for BatcherConfig {
    fn default() -> Self {
        Self {
            max_slots: 8,
            max_queue_depth: 256,
            block_size: 32,
            max_blocks: 0,
            max_overtakes: 16,
            per_slot_decode: false,
        }
    }
}

impl BatcherConfig {
    /// Effective block size after clamping invalid input.
    pub fn effective_block_size(&self) -> usize {
        self.block_size.max(1)
    }

    /// Reserve enough blocks for a request's worst-case active context.
    pub fn reserved_blocks_for(&self, tokens: usize) -> usize {
        if self.max_blocks == 0 {
            return 0;
        }
        tokens
            .max(1)
            .div_ceil(self.effective_block_size())
            .min(self.max_blocks)
    }
}

/// Fraction of the device's recommended working set the model, its KV
/// caches and the scheduler may fill together. The rest is the headroom for
/// activations, the sampling temporaries and the allocator's cache.
pub const DEVICE_MEMORY_SHARE: f64 = 0.85;

/// How many token blocks of KV cache fit in the device's working set beside
/// what is already resident, so admission can stop before memory runs out.
pub fn kv_block_budget(
    device_limit_bytes: usize,
    resident_bytes: usize,
    bytes_per_block: usize,
    ceiling_blocks: usize,
) -> usize {
    let usable = (device_limit_bytes as f64 * DEVICE_MEMORY_SHARE) as usize;
    let free = usable.saturating_sub(resident_bytes);
    (free / bytes_per_block.max(1)).clamp(1, ceiling_blocks.max(1))
}

/// One chunk of a slot's prompt to feed to the model.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PrefillChunk {
    pub slot: SlotId,
    /// The exact token slice to feed to forward() this iteration.
    pub chunk: Vec<u32>,
    /// Whether this is the final chunk (so the scheduler can
    /// transition the slot to `Decoding` after this step).
    pub final_chunk: bool,
}

/// One scheduler iteration: what to run before the batch is re-formed.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Step {
    /// Slots to decode one token each, as one batched step. Empty when no
    /// slot is decoding.
    pub decode: Vec<SlotId>,
    /// One chunk of the prompt of the slot that is prefilling, to run after
    /// the decode.
    pub prefill: Option<PrefillChunk>,
}

/// Enqueue failure reported by [`BatchPlanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanEnqueueError {
    Saturated,
    EmptyPrompt,
}

/// Pending request, queued but not yet assigned to a slot.
struct PendingRequest {
    id: SlotId,
    prompt: Vec<u32>,
    params: SlotParams,
    cached_prefix: usize,
    enqueued_at: Instant,
    reserved_blocks: usize,
    /// How many later requests were admitted ahead of this one.
    overtaken: usize,
}

/// Pure-`std` scheduler core backing `ContinuousBatcher`.
pub struct BatchPlanner {
    config: BatcherConfig,
    slots: Vec<Slot>,
    pending: VecDeque<PendingRequest>,
    /// Set when the active requests share one padded KV buffer.
    padded_row_step: Option<usize>,
    /// Maintained counts to size `Step::decode` and `drain_retired` exactly.
    decoding_count: usize,
    retired_count: usize,
    /// Maintained live counts and reserved-block sum for O(1) admission checks.
    live_count: usize,
    active_blocks: usize,
    any_prefilling: bool,
}

impl BatchPlanner {
    /// Create a new planner with the given config.
    pub fn new(config: BatcherConfig) -> Self {
        let slot_cap = config.max_slots.min(64);
        let pending_cap = if config.max_queue_depth <= 64 {
            config.max_queue_depth
        } else {
            0
        };
        Self {
            config,
            slots: Vec::with_capacity(slot_cap),
            pending: VecDeque::with_capacity(pending_cap),
            padded_row_step: None,
            decoding_count: 0,
            retired_count: 0,
            live_count: 0,
            active_blocks: 0,
            any_prefilling: false,
        }
    }

    /// Count the block budget as one padded buffer instead of a sum.
    pub fn pad_rows(&mut self, row_step: usize) {
        self.padded_row_step = Some(row_step.max(1));
    }

    /// Config snapshot.
    pub fn config(&self) -> &BatcherConfig {
        &self.config
    }

    /// Number of currently active slots (Prefilling or Decoding).
    pub fn active_slots(&self) -> usize {
        self.decoding_count + usize::from(self.any_prefilling)
    }

    /// Depth of the pending queue.
    pub fn pending_depth(&self) -> usize {
        self.pending.len()
    }

    /// Enqueue a new request with no restored prefix.
    pub fn enqueue(
        &mut self,
        prompt: Vec<u32>,
        params: SlotParams,
    ) -> Result<SlotId, PlanEnqueueError> {
        self.enqueue_after_prefix(prompt, params, 0)
    }

    /// Enqueue a request whose first `cached_prefix` tokens are already in
    /// its KV cache.
    pub fn enqueue_after_prefix(
        &mut self,
        prompt: Vec<u32>,
        params: SlotParams,
        cached_prefix: usize,
    ) -> Result<SlotId, PlanEnqueueError> {
        if prompt.is_empty() {
            return Err(PlanEnqueueError::EmptyPrompt);
        }
        if self.pending.len() >= self.config.max_queue_depth {
            return Err(PlanEnqueueError::Saturated);
        }
        let id = SlotId::next();
        let request_tokens = cached_prefix
            .saturating_add(prompt.len())
            .saturating_add(params.max_new_tokens);
        let reserved_blocks = self.config.reserved_blocks_for(request_tokens);
        self.pending.push_back(PendingRequest {
            id,
            prompt,
            params,
            cached_prefix,
            enqueued_at: Instant::now(),
            reserved_blocks,
            overtaken: 0,
        });
        Ok(id)
    }

    /// Total reserved blocks across all live slots.
    #[allow(dead_code)]
    pub fn active_reserved_blocks(&self) -> usize {
        self.active_blocks
    }

    #[cfg(test)]
    pub(crate) fn front_pending_id(&self) -> Option<SlotId> {
        self.pending.front().map(|r| r.id)
    }

    #[cfg(test)]
    pub(crate) fn has_pending(&self, slot: SlotId) -> bool {
        self.pending.iter().any(|r| r.id == slot)
    }

    /// Whether a request reserving `blocks` fits beside the active ones.
    fn fits(&self, blocks: usize) -> bool {
        let Some(row_step) = self.padded_row_step else {
            return self.active_blocks + blocks <= self.config.max_blocks;
        };
        let mut rows = 1usize;
        let mut longest = blocks;
        for s in &self.slots {
            if matches!(
                s.state,
                SlotState::Pending | SlotState::Prefilling | SlotState::Decoding
            ) {
                rows += 1;
                longest = longest.max(s.reserved_blocks);
            }
        }
        // Alone, a request always fits (its reservation is clamped to the
        // budget); beside others the whole padded buffer must.
        let padded_rows = (rows.div_ceil(row_step) * row_step).min(self.config.max_slots);
        rows == 1 || padded_rows.max(rows) * longest <= self.config.max_blocks
    }

    /// The pending request to admit next, if any: the first that fits the
    /// remaining block budget, unless a request ahead of it has been
    /// overtaken `max_overtakes` times, which holds the line.
    fn next_admissible_pending_position(&self) -> Option<usize> {
        if self.pending.is_empty() {
            return None;
        }
        if self.config.max_blocks == 0 {
            return Some(0);
        }
        for (pos, req) in self.pending.iter().enumerate() {
            if self.fits(req.reserved_blocks) {
                return Some(pos);
            }
            if req.overtaken >= self.config.max_overtakes {
                return None;
            }
        }
        None
    }

    /// Pull pending requests into free slots until the batch is full.
    fn fill_slots(&mut self) {
        while self.live_count < self.config.max_slots {
            let req_pos = match self.next_admissible_pending_position() {
                Some(pos) => pos,
                None => break,
            };
            let req = match self.pending.remove(req_pos) {
                Some(r) => r,
                None => break,
            };
            for passed in self.pending.iter_mut().take(req_pos) {
                passed.overtaken += 1;
            }
            self.live_count += 1;
            self.active_blocks += req.reserved_blocks;
            self.slots.push(Slot {
                id: req.id,
                state: SlotState::Pending,
                prompt: req.prompt,
                generated: Vec::new(),
                params: req.params,
                prefilled: 0,
                cached_prefix: req.cached_prefix,
                enqueued_at: req.enqueued_at,
                finish_reason: None,
                reserved_blocks: req.reserved_blocks,
            });
        }

        // Transition any Pending slot to Prefilling, unless another
        // slot is already prefilling (serial prefill).
        if !self.any_prefilling {
            for slot in self.slots.iter_mut() {
                if slot.state == SlotState::Pending {
                    slot.state = SlotState::Prefilling;
                    self.any_prefilling = true;
                    break;
                }
            }
        }
    }

    /// Plan the next iteration, or `None` when there is nothing to do.
    ///
    /// `chunk_len_fn(step_size, depth)` returns the prefill chunk length for
    /// a non-zero `prefill_step_size` starting at `depth`.
    pub fn next_step(&mut self, chunk_len_fn: impl Fn(usize, usize) -> usize) -> Option<Step> {
        self.fill_slots();

        let mut decode = if self.decoding_count == 0 {
            Vec::new()
        } else {
            Vec::with_capacity(self.decoding_count)
        };
        let mut prefill = None;
        for slot in &self.slots {
            match slot.state {
                SlotState::Decoding => decode.push(slot.id),
                SlotState::Prefilling => {
                    let start = slot.prefilled;
                    let remaining = slot.prompt.len() - start;
                    let step = slot.params.prefill_step_size;
                    // A step size of 0 prefills the rest in one forward.
                    let len = if step == 0 {
                        remaining
                    } else {
                        chunk_len_fn(step, slot.cached_prefix + start).min(remaining)
                    };
                    prefill = Some(PrefillChunk {
                        slot: slot.id,
                        chunk: slot.prompt[start..start + len].to_vec(),
                        final_chunk: len == remaining,
                    });
                }
                _ => {}
            }
        }
        (!decode.is_empty() || prefill.is_some()).then_some(Step { decode, prefill })
    }

    /// Update slot state after a prefill chunk has been processed.
    pub fn advance_prefill(&mut self, slot: SlotId, chunk_len: usize, final_chunk: bool) {
        if let Some(s) = self.slots.iter_mut().find(|s| s.id == slot) {
            debug_assert_eq!(s.state, SlotState::Prefilling);
            s.prefilled = s.prefilled.saturating_add(chunk_len).min(s.prompt.len());
            if final_chunk {
                s.state = SlotState::Decoding;
                self.any_prefilling = false;
                self.decoding_count += 1;
            }
        }
    }

    /// Update slot state after a batched decode step.
    pub fn advance_decode<I>(&mut self, sampled: I)
    where
        I: IntoIterator<Item = (SlotId, u32, bool)>,
    {
        for (id, token, stop_seq_match) in sampled {
            // A slot cancelled while its step ran has no token to take.
            let Some(s) = self
                .slots
                .iter_mut()
                .find(|s| s.id == id && s.state == SlotState::Decoding)
            else {
                continue;
            };

            // Stop token check fires before recording the token.
            if s.params.stop_tokens.contains(&token) {
                s.state = SlotState::Finished;
                s.finish_reason = Some(FinishReason::Stop);
                self.decoding_count -= 1;
                self.live_count -= 1;
                self.active_blocks -= s.reserved_blocks;
                self.retired_count += 1;
                continue;
            }

            s.generated.push(token);

            if stop_seq_match {
                s.state = SlotState::Finished;
                s.finish_reason = Some(FinishReason::StopSequence);
                self.decoding_count -= 1;
                self.live_count -= 1;
                self.active_blocks -= s.reserved_blocks;
                self.retired_count += 1;
                continue;
            }

            if s.generated.len() >= s.params.max_new_tokens {
                s.state = SlotState::Finished;
                s.finish_reason = Some(FinishReason::Length);
                self.decoding_count -= 1;
                self.live_count -= 1;
                self.active_blocks -= s.reserved_blocks;
                self.retired_count += 1;
            }
        }
    }

    /// Cancel a live or queued slot.
    pub fn cancel(&mut self, slot: SlotId) -> bool {
        if let Some(s) = self.slots.iter_mut().find(|s| s.id == slot) {
            match s.state {
                SlotState::Finished | SlotState::Cancelled => return false,
                SlotState::Pending => {}
                SlotState::Prefilling => self.any_prefilling = false,
                SlotState::Decoding => self.decoding_count -= 1,
            }
            self.live_count -= 1;
            self.active_blocks -= s.reserved_blocks;
            self.retired_count += 1;
            s.state = SlotState::Cancelled;
            s.finish_reason = Some(FinishReason::Cancelled);
            true
        } else if let Some(pos) = self.pending.iter().position(|r| r.id == slot) {
            self.pending.remove(pos);
            true
        } else {
            false
        }
    }

    /// Move every `Finished` / `Cancelled` slot out of the active set.
    pub fn drain_retired(&mut self) -> Vec<Slot> {
        if self.retired_count == 0 {
            return Vec::new();
        }
        let mut drained = Vec::with_capacity(self.retired_count);
        let mut i = 0;
        while i < self.slots.len() {
            if matches!(
                self.slots[i].state,
                SlotState::Finished | SlotState::Cancelled
            ) {
                drained.push(self.slots.swap_remove(i));
            } else {
                i += 1;
            }
        }
        self.retired_count = 0;
        drained
    }

    /// The state of a live slot.
    pub fn state(&self, slot: SlotId) -> Option<SlotState> {
        self.slots.iter().find(|s| s.id == slot).map(|s| s.state)
    }

    /// Inspect the live slots without taking ownership.
    pub fn slots(&self) -> &[Slot] {
        &self.slots
    }
}
