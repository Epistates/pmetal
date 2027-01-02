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
    /// Sorted prompt offsets where deferred shared-prefix burst followers are
    /// waiting to blit-clone this leader's live KV/GDN state.
    pub coalesce_checkpoints: Vec<usize>,
    /// Previously generated tokens awaiting schedule-exact 1-token decode replay
    /// after preemption resume (`decode_replay`).
    pub decode_replay_queue: VecDeque<u32>,
    /// Number of previously generated tokens replayed so far on resume.
    pub decode_replayed: usize,
    /// Number of previously generated tokens to replay into a fresh grammar
    /// matcher on preemption resume (`grammar_replay`).
    pub grammar_replay: usize,
}

/// Snapshot captured when a decoding slot is preempted so it can later resume
/// schedule-exact via `decode_replay` without re-prefilling generated tokens as
/// a slice.
#[derive(Debug, Clone)]
pub struct PreemptedSlot {
    pub id: SlotId,
    pub prompt: Vec<u32>,
    pub generated: Vec<u32>,
    pub params: SlotParams,
    pub cached_prefix: usize,
    /// Number of previously generated tokens to replay 1-by-1 as single-token decode steps.
    pub decode_replay: usize,
    /// Number of generated tokens to replay into a fresh grammar matcher if constrained.
    pub grammar_replay: usize,
}

/// State machine for a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SlotState {
    /// Waiting for a slot to open up.
    Pending,
    /// Prompt is being processed (may span multiple steps).
    Prefilling,
    /// Preempted slot replaying its previously generated tokens 1-by-1 as
    /// single-token decode steps (`decode_replay`) so continuation logits stay
    /// schedule-exact.
    Replaying,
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
    /// Preempted slots replaying one previously generated token each as a
    /// strict single-token decode step whose logits are discarded (`decode_replay`).
    pub decode_replay: Vec<(SlotId, u32)>,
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
    /// Previously generated tokens to replay 1-by-1 after prompt prefill.
    decode_replay_tokens: Vec<u32>,
    /// Grammar replay token count for preemption continuation.
    grammar_replay: usize,
    /// Already-registered shared-prefix coalescing checkpoints (prompt-relative).
    coalesce_checkpoints: Vec<usize>,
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
    replaying_count: usize,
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
            replaying_count: 0,
            retired_count: 0,
            live_count: 0,
            active_blocks: 0,
            any_prefilling: false,
        }
    }

    /// Allocate a fresh unique [`SlotId`] for deferred/coalesced tracking before
    /// the request enters the active batcher queue.
    pub fn reserve_slot_id(&self) -> SlotId {
        SlotId::next()
    }

    /// Count the block budget as one padded buffer instead of a sum.
    pub fn pad_rows(&mut self, row_step: usize) {
        self.padded_row_step = Some(row_step.max(1));
    }

    /// Config snapshot.
    pub fn config(&self) -> &BatcherConfig {
        &self.config
    }

    /// Number of currently active slots (Prefilling, Replaying, or Decoding).
    pub fn active_slots(&self) -> usize {
        self.decoding_count + self.replaying_count + usize::from(self.any_prefilling)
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
        self.enqueue_with_id_after_prefix(SlotId::next(), prompt, params, cached_prefix)
    }

    /// Enqueue a request under a caller-reserved [`SlotId`] after `cached_prefix`
    /// restored tokens (used when waking coalesced shared-prefix burst followers).
    pub fn enqueue_with_id_after_prefix(
        &mut self,
        id: SlotId,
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
            decode_replay_tokens: Vec::new(),
            grammar_replay: 0,
            coalesce_checkpoints: Vec::new(),
        });
        Ok(id)
    }

    /// Enqueue a preempted slot for schedule-exact resumption (`decode_replay`).
    ///
    /// `prompt_suffix` is the uncached suffix of the original prompt (may be empty
    /// if the KV seed already covers the entire prompt). `generated` holds the
    /// tokens generated before preemption; they are NEVER merged into a prefill
    /// chunk and instead replay 1-by-1 via [`Step::decode_replay`].
    pub fn enqueue_resumed(
        &mut self,
        id: SlotId,
        prompt_suffix: Vec<u32>,
        generated: Vec<u32>,
        params: SlotParams,
        cached_prefix: usize,
        grammar_replay: usize,
    ) -> Result<SlotId, PlanEnqueueError> {
        if prompt_suffix.is_empty() && generated.is_empty() && cached_prefix == 0 {
            return Err(PlanEnqueueError::EmptyPrompt);
        }
        if self.pending.len() >= self.config.max_queue_depth {
            return Err(PlanEnqueueError::Saturated);
        }
        let request_tokens = cached_prefix
            .saturating_add(prompt_suffix.len())
            .saturating_add(params.max_new_tokens.max(generated.len()));
        let reserved_blocks = self.config.reserved_blocks_for(request_tokens);
        self.pending.push_back(PendingRequest {
            id,
            prompt: prompt_suffix,
            params,
            cached_prefix,
            enqueued_at: Instant::now(),
            reserved_blocks,
            overtaken: 0,
            decode_replay_tokens: generated,
            grammar_replay,
            coalesce_checkpoints: Vec::new(),
        });
        Ok(id)
    }

    /// Pin an absolute prompt token position `abs_pos` as a shared-prefix
    /// coalescing checkpoint on `slot` (Pending or Prefilling) so its next
    /// prefill chunk lands cleanly on `abs_pos` for follower GPU blit-cloning.
    pub fn add_coalesce_checkpoint(&mut self, slot: SlotId, abs_pos: usize) -> bool {
        if let Some(s) = self.slots.iter_mut().find(|s| s.id == slot) {
            let prompt_end = s.cached_prefix.saturating_add(s.prompt.len());
            let computed = s.cached_prefix.saturating_add(s.prefilled);
            if abs_pos <= computed || abs_pos >= prompt_end {
                return false;
            }
            let rel = abs_pos - s.cached_prefix;
            if !s.coalesce_checkpoints.contains(&rel) {
                s.coalesce_checkpoints.push(rel);
                s.coalesce_checkpoints.sort_unstable();
            }
            return true;
        }
        if let Some(req) = self.pending.iter_mut().find(|r| r.id == slot) {
            let prompt_end = req.cached_prefix.saturating_add(req.prompt.len());
            if abs_pos <= req.cached_prefix || abs_pos >= prompt_end {
                return false;
            }
            let rel = abs_pos - req.cached_prefix;
            if !req.coalesce_checkpoints.contains(&rel) {
                req.coalesce_checkpoints.push(rel);
                req.coalesce_checkpoints.sort_unstable();
            }
            return true;
        }
        false
    }

    /// Remaining output token budget (`max_new_tokens - generated.len()`) for `slot`.
    pub fn remaining_tokens(&self, slot: SlotId) -> Option<usize> {
        self.slots
            .iter()
            .find(|s| s.id == slot)
            .map(|s| s.params.max_new_tokens.saturating_sub(s.generated.len()))
    }

    /// Preempt an active `Decoding` (or `Replaying`) slot, releasing its slot
    /// and reserved blocks immediately and returning a [`PreemptedSlot`]
    /// snapshot carrying `decode_replay = generated.len()` for schedule-exact
    /// resumption.
    pub fn preempt(&mut self, slot: SlotId) -> Option<PreemptedSlot> {
        let pos = self.slots.iter().position(|s| {
            s.id == slot && matches!(s.state, SlotState::Decoding | SlotState::Replaying)
        })?;
        let s = self.slots.swap_remove(pos);
        match s.state {
            SlotState::Decoding => self.decoding_count -= 1,
            SlotState::Replaying => self.replaying_count -= 1,
            _ => {}
        }
        self.live_count -= 1;
        self.active_blocks -= s.reserved_blocks;
        // Combine already-replayed + any still-queued tokens in order.
        let mut generated = s.generated;
        generated.extend(s.decode_replay_queue);
        let decode_replay = generated.len();
        Some(PreemptedSlot {
            id: s.id,
            prompt: s.prompt,
            generated,
            params: s.params,
            cached_prefix: s.cached_prefix,
            decode_replay,
            grammar_replay: if s.grammar_replay > 0 {
                decode_replay
            } else {
                0
            },
        })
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
                SlotState::Pending
                    | SlotState::Prefilling
                    | SlotState::Replaying
                    | SlotState::Decoding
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
            let replay_queue: VecDeque<u32> = req.decode_replay_tokens.into_iter().collect();
            let initial_state = if req.prompt.is_empty() && !replay_queue.is_empty() {
                self.replaying_count += 1;
                SlotState::Replaying
            } else {
                SlotState::Pending
            };
            self.slots.push(Slot {
                id: req.id,
                state: initial_state,
                prompt: req.prompt,
                generated: Vec::new(),
                params: req.params,
                prefilled: 0,
                cached_prefix: req.cached_prefix,
                enqueued_at: req.enqueued_at,
                finish_reason: None,
                reserved_blocks: req.reserved_blocks,
                coalesce_checkpoints: req.coalesce_checkpoints,
                decode_replay_queue: replay_queue,
                decode_replayed: 0,
                grammar_replay: req.grammar_replay,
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
        let mut decode_replay = if self.replaying_count == 0 {
            Vec::new()
        } else {
            Vec::with_capacity(self.replaying_count)
        };
        let mut prefill = None;
        for slot in &self.slots {
            match slot.state {
                SlotState::Decoding => decode.push(slot.id),
                SlotState::Replaying => {
                    if let Some(&next_tok) = slot.decode_replay_queue.front() {
                        decode_replay.push((slot.id, next_tok));
                    }
                }
                SlotState::Prefilling => {
                    let start = slot.prefilled;
                    let remaining = slot.prompt.len() - start;
                    let step = slot.params.prefill_step_size;
                    // A step size of 0 prefills the rest in one forward.
                    let mut len = if step == 0 {
                        remaining
                    } else {
                        chunk_len_fn(step, slot.cached_prefix + start).min(remaining)
                    };
                    // Stop cleanly on any pinned shared-prefix coalescing checkpoint
                    // so followers can blit-clone live KV/GDN state at that exact offset.
                    if let Some(&cp) = slot.coalesce_checkpoints.iter().find(|&&cp| cp > start) {
                        len = len.min(cp - start);
                    }
                    prefill = Some(PrefillChunk {
                        slot: slot.id,
                        chunk: slot.prompt[start..start + len].to_vec(),
                        final_chunk: len == remaining,
                    });
                }
                _ => {}
            }
        }
        (!decode.is_empty() || !decode_replay.is_empty() || prefill.is_some()).then_some(Step {
            decode,
            decode_replay,
            prefill,
        })
    }

    /// Update slot state after a prefill chunk has been processed.
    pub fn advance_prefill(&mut self, slot: SlotId, chunk_len: usize, final_chunk: bool) {
        if let Some(s) = self.slots.iter_mut().find(|s| s.id == slot) {
            debug_assert_eq!(s.state, SlotState::Prefilling);
            s.prefilled = s.prefilled.saturating_add(chunk_len).min(s.prompt.len());
            s.coalesce_checkpoints.retain(|&cp| cp > s.prefilled);
            if final_chunk {
                self.any_prefilling = false;
                if s.decode_replay_queue.is_empty() {
                    s.state = SlotState::Decoding;
                    self.decoding_count += 1;
                } else {
                    s.state = SlotState::Replaying;
                    self.replaying_count += 1;
                }
            }
        }
    }

    /// Number of queued `decode_replay` tokens remaining for `slot` (`0` if none).
    #[must_use]
    pub fn decode_replay_remaining(&self, slot: SlotId) -> usize {
        self.slots
            .iter()
            .find(|s| s.id == slot)
            .map_or(0, |s| s.decode_replay_queue.len())
    }

    /// Advance schedule-exact 1-token `decode_replay` steps for resumed slots.
    ///
    /// Once a slot's `decode_replay_queue` drains completely, it transitions to
    /// `SlotState::Decoding` so normal token generation resumes seamlessly.
    pub fn advance_decode_replay<I>(&mut self, replayed: I)
    where
        I: IntoIterator<Item = (SlotId, u32)>,
    {
        for (id, token) in replayed {
            let Some(s) = self
                .slots
                .iter_mut()
                .find(|s| s.id == id && s.state == SlotState::Replaying)
            else {
                continue;
            };
            if s.decode_replay_queue.front().copied() == Some(token) {
                let _ = s.decode_replay_queue.pop_front();
                s.generated.push(token);
                s.decode_replayed = s.decode_replayed.saturating_add(1);
                if s.decode_replay_queue.is_empty() {
                    self.replaying_count -= 1;
                    if s.generated.len() >= s.params.max_new_tokens {
                        s.state = SlotState::Finished;
                        s.finish_reason = Some(FinishReason::Length);
                        self.live_count -= 1;
                        self.active_blocks -= s.reserved_blocks;
                        self.retired_count += 1;
                    } else {
                        s.state = SlotState::Decoding;
                        self.decoding_count += 1;
                    }
                }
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
                SlotState::Replaying => self.replaying_count -= 1,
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
