//! The request pump for continuous batching.
//!
//! Glues [`ContinuousBatcher`](crate::continuous_batch) (pure-Rust
//! scheduler) and [`ContinuousEngineState`](crate::continuous_driver)
//! (MLX-touching driver) into a single object that the serve layer
//! drives tick-by-tick.
//!
//! # Lifecycle
//!
//! ```text
//!   route   ──enqueue(prompt, params)──▶ ContinuousPump
//!     ▲                                         │
//!     │                                         │  Receiver<TokenEvent>
//!     └──────◀──── per-slot events ◀────────────┘
//!
//!   model thread, between jobs:
//!     loop {
//!         match pump.tick(&mut forward)? {
//!             Tick::Ran  => continue,   // we did useful work
//!             Tick::Idle => park,       // sleep until an enqueue wakes us
//!         }
//!     }
//! ```
//!
//! The model thread calls [`ContinuousPump::tick`] in a loop. Each tick drops
//! the requests whose clients have hung up, then runs one iteration of the
//! scheduler: a decode step for every decoding request (one fused forward, or
//! one per request; see [`crate::continuous_driver`]) and one chunk of the
//! prompt that is prefilling, advances slot state, and drains any retired
//! slots, delivering `Done`/`Error` events to the request's channel.
//!
//! # Per-slot features
//!
//! The pump tracks per-slot history and per-slot text state so each
//! request gets the same generation semantics as the single-slot
//! `generate_streaming` path:
//!
//! - Stop-sequence matching — when a pump is built with a
//!   `pmetal_data::Tokenizer`, each emitted token triggers a decode of
//!   the slot's generated stream and a suffix check against the slot's
//!   `stop_sequences`, with the same check the single-request path makes. A
//!   match retires the slot with `FinishReason::StopSequence`. Every token is
//!   emitted, the matching ones included: where the text is cut is the
//!   reply's business ([`crate::stop::StopFilter`]).
//! - Grammar constraints — a request's logits processor is part of its
//!   sampler, so a constrained request is sampled in the batch like any
//!   other, its row masked by its own grammar state.
//! - Per-slot logprobs — when `SlotParams.logprobs_top_n` is set, the
//!   pump computes `token_logprobs` from the raw last-position logits
//!   and attaches the entry to the emitted `TokenEvent::Token`. Tokens
//!   without a logprob request pay nothing.
//! - Per-slot repetition / frequency / presence penalties — each slot's
//!   sampler is built from its own `GenerationConfig` and, at admission,
//!   given its own `DecodePenalties` over the request's whole prompt;
//!   every token sampled for the slot is folded into them on the GPU, so
//!   penalties apply exactly as they do in single-request generation
//!   without uploading a token history per tick. No extra work when
//!   penalties are off.

use crate::continuous_batch::{
    BatcherConfig, ContinuousBatcher, EnqueueError, FinishReason, PrefillChunk, SlotId, SlotParams,
    SlotState,
};
use crate::continuous_driver::{
    ContinuousEngineState, PendingDecodeBatch, SlotForward, drive_decode_step,
    drive_decode_step_async, drive_fused_decode_step, drive_fused_decode_step_async,
    drive_hybrid_step, drive_hybrid_step_async, drive_prefill_step,
};
use crate::engine::{StopWindow, TokenEvent, TokenLogprobEntry};
use crate::structured::Constraint;
use pmetal_cache::kv_cache::{FusedBatchKVCache, KVCache, KVCacheConfig, MambaCache, ROW_STEP};
use pmetal_cache::paged_prefix::{PagedPrefixKey, PagedPrefixStore};
use pmetal_cache::prefix_cache::{CacheWhy, PrefixCache};
use pmetal_models::generation::{GenerationConfig, token_logprobs};
use pmetal_runtime::compat::{Array, Exception};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc;

/// Per-slot request record that the pump tracks across ticks.
struct SlotRecord {
    waiting: Option<tokio::sync::OwnedSemaphorePermit>,
    cache_salt: u64,
    /// Multi-LoRA adapter id (`0` = base model).
    adapter_id: u32,
    /// Adapter revision UUID mixed into prefix-cache salt / paged namespace.
    adapter_rev: Option<uuid::Uuid>,
    tx: mpsc::Sender<TokenEvent>,
    /// Current decoded token used as the next decode input.
    current_token: Option<u32>,
    /// Absolute start of request — for latency metrics.
    start: Instant,
    /// Running count of emitted tokens.
    emitted: usize,
    /// Generation config used to build the per-slot sampler at admit
    /// time. Each request carries its own so temperature / top-p /
    /// penalties aren't shared across concurrent requests.
    gen_config: GenerationConfig,
    /// The whole prompt, including any part restored from the prefix
    /// cache: the slot's penalties start from it at admit time, and the
    /// prefix cache saves the KV state under it after prefill.
    prompt: Vec<u32>,
    /// Token ids that end the request without being part of the reply.
    stop_tokens: Vec<u32>,
    /// Raw text stop sequences to scan for after each emitted token.
    text_stops: StopWindow,
    /// When set, emit per-token logprobs with top-N alternatives.
    logprobs_top_n: Option<usize>,
    /// A grammar the output must conform to; its processor joins the slot's
    /// sampler at admission.
    constraint: Option<Constraint>,
    /// Optional reasoning token budget enforced before closing thinking.
    thinking_budget: Option<crate::structured::ThinkingBudget>,
    /// Time (ms from `start`) at which the first token was emitted.
    /// Populated lazily; reported in the final `RequestMetrics`.
    first_token_ms: Option<f64>,
    /// Forked prefix cache to install into the slot at admit time.
    prefix_seed: Option<KVCache>,
    /// For a hybrid model, the recurrent state the prefix left, installed
    /// beside it.
    state_seed: Option<MambaCache>,
    /// Number of prompt tokens restored from `prefix_seed`.
    prefix_hit_len: usize,
}

/// Outcome of a single [`ContinuousPump::tick`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tick {
    /// Ran a prefill or decode step.
    Ran,
    /// Scheduler reports no work — caller should park until the next
    /// enqueue wakes it.
    Idle,
}

/// Per-pump speculative verification counters accumulated across all slots.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecPumpStats {
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub replayed_tokens: u64,
}

/// Cross-request continuous-batching pump.
pub struct ContinuousPump {
    batcher: ContinuousBatcher,
    pub(crate) group_hybrid: bool,
    state: ContinuousEngineState,
    records: HashMap<SlotId, SlotRecord>,
    /// Cache config used for newly-admitted slots. Stashed at
    /// construction since the batched KV cache was allocated with this
    /// same config.
    cache_config: KVCacheConfig,
    /// Tokenizer used for raw-text stop-sequence detection. When
    /// `None`, per-slot `stop_sequences` are silently ignored (the
    /// stop-token list still works). Tests without a real tokenizer
    /// pass `None`.
    tokenizer: Option<Arc<pmetal_data::Tokenizer>>,
    /// Optional cross-request prefix cache shared with the engine.
    prefix_cache: Option<Arc<Mutex<PrefixCache>>>,
    /// Optional unified block-paged RAM/SSD prefix store shared with the engine.
    paged_prefix: Option<Arc<Mutex<PagedPrefixStore>>>,
    /// Namespace isolating paged prefix blocks across models/adapters/precisions.
    paged_namespace: String,
    /// Optional in-flight decode batch pipelined via `ops::async_eval`.
    pending_decode: Option<PendingDecodeBatch>,
    /// Aggregate speculative verification counters across concurrent lanes.
    spec_stats: SpecPumpStats,
}

impl ContinuousPump {
    /// Build a new pump with `config.max_slots` concurrent slots, each
    /// with a KV cache shaped by `cache_config`. `tokenizer` is used
    /// for raw-text stop-sequence detection; pass `None` for pumps that
    /// only need stop-token termination (e.g. unit tests).
    pub fn new(
        config: BatcherConfig,
        cache_config: KVCacheConfig,
        tokenizer: Option<Arc<pmetal_data::Tokenizer>>,
    ) -> Self {
        Self::new_with_prefix_cache(config, cache_config, tokenizer, None)
    }

    /// Build a pump with an optional shared prefix cache.
    pub fn new_with_prefix_cache(
        config: BatcherConfig,
        cache_config: KVCacheConfig,
        tokenizer: Option<Arc<pmetal_data::Tokenizer>>,
        prefix_cache: Option<Arc<Mutex<PrefixCache>>>,
    ) -> Self {
        let max_slots = config.max_slots;
        let batcher = ContinuousBatcher::new(config);
        let state = ContinuousEngineState::new(max_slots, cache_config.clone());
        Self {
            batcher,
            group_hybrid: false,
            state,
            records: HashMap::new(),
            cache_config,
            tokenizer,
            prefix_cache,
            paged_prefix: None,
            paged_namespace: String::new(),
            pending_decode: None,
            spec_stats: SpecPumpStats::default(),
        }
    }

    /// Snapshot cumulative multi-lane speculative verification counters.
    pub fn spec_stats(&self) -> SpecPumpStats {
        self.spec_stats
    }

    /// Verify multi-lane speculative draft proposals across active decoding
    /// slots, emitting accepted + bonus tokens per lane and rolling back only
    /// each lane's rejected KV tail.
    pub fn verify_spec_batch<F: SlotForward>(
        &mut self,
        forward: &mut F,
        proposals: &[crate::continuous_driver::SlotDraftProposal],
    ) -> Result<Vec<crate::continuous_driver::SlotSpecVerifyOutcome>, Exception> {
        self.flush_pending_decode_with(forward);
        let outcomes = crate::continuous_driver::drive_batched_spec_verify_step(
            forward,
            &mut self.state,
            proposals,
        )?;
        for out in &outcomes {
            self.spec_stats.drafted_tokens += out.drafted as u64;
            self.spec_stats.accepted_tokens += out.accepted as u64;
            self.spec_stats.replayed_tokens += out.replayed as u64;
            let mut lane_sampled = Vec::new();
            for &tok in &out.emitted_tokens {
                if !self.records.contains_key(&out.slot) {
                    break;
                }
                let stop_seq = self.emit_token(out.slot, tok, None)?;
                lane_sampled.push((out.slot, tok, stop_seq));
                if stop_seq {
                    break;
                }
            }
            if !lane_sampled.is_empty() {
                for s in lane_sampled {
                    self.batcher.advance_decode(vec![s]);
                }
            }
        }
        self.drain_retired();
        Ok(outcomes)
    }

    /// Attach a shared block-paged RAM/SSD prefix store (`PagedPrefixStore`)
    /// so continuous-batching slots lookup and populate paged blocks alongside
    /// the legacy `PrefixCache`.
    pub fn with_paged_prefix(
        mut self,
        store: Arc<Mutex<PagedPrefixStore>>,
        namespace: impl Into<String>,
    ) -> Self {
        let ns = namespace.into();
        self.state
            .set_paged_prefix(Some(Arc::clone(&store)), ns.clone());
        self.paged_prefix = Some(store);
        self.paged_namespace = ns;
        self
    }

    /// Update or clear the attached block-paged prefix store.
    pub fn set_paged_prefix(
        &mut self,
        store: Option<Arc<Mutex<PagedPrefixStore>>>,
        namespace: impl Into<String>,
    ) {
        let ns = namespace.into();
        self.state.set_paged_prefix(store.clone(), ns.clone());
        self.paged_prefix = store;
        self.paged_namespace = ns;
    }

    /// Attach lock-free `cache_why` / `cached_tokens` observer slots to an
    /// already-enqueued slot and immediately record the lookup outcome.
    pub fn attach_cache_observers(
        &mut self,
        slot: SlotId,
        cache_why: Option<Arc<std::sync::atomic::AtomicU8>>,
        cached_tokens: Option<Arc<std::sync::atomic::AtomicUsize>>,
    ) {
        if let Some(rec) = self.records.get(&slot) {
            if let Some(slot_why) = cache_why {
                let why = if rec.prefix_hit_len > 0 {
                    CacheWhy::Hit
                } else if self.paged_prefix.is_some()
                    || self
                        .prefix_cache
                        .as_ref()
                        .and_then(|pc| pc.lock().ok())
                        .is_some_and(|g| g.is_enabled())
                {
                    CacheWhy::NoPrefix
                } else {
                    CacheWhy::Disabled
                };
                slot_why.store(why.to_u8(), std::sync::atomic::Ordering::Release);
            }
            if let Some(slot_cached) = cached_tokens {
                slot_cached.store(rec.prefix_hit_len, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Give each slot its own recurrent (Mamba / gated-delta-net) state,
    /// for a hybrid model; `template` is the model's empty
    /// `create_mamba_cache()`. Its prefix cache entries hold the recurrent
    /// state beside the KV snapshot and serve a request that repeats a whole
    /// earlier prompt (see [`PrefixCache::insert_with_state`]).
    pub fn with_recurrent_state(self, template: &MambaCache) -> Self {
        Self {
            state: self.state.with_recurrent_state(template),
            ..self
        }
    }

    /// Decode the requests together as one fused `[N, 1]` forward over a
    /// shared KV cache, for a model whose [`SlotForward::forward_batched`] is
    /// implemented and whose cache satisfies
    /// [`KVCacheConfig::supports_fused_batch`] (`Standard`, `Quantized`,
    /// `AsymmetricQuantized`, or `TurboQuant`). A request prefills on a cache
    /// of its own and moves into the shared one when its prefill ends.
    ///
    /// # Errors
    /// For a hybrid pump, or a cache configuration the fused cache does not
    /// take (see [`FusedBatchKVCache::new`]).
    pub fn enable_fused_decode(&mut self) -> Result<(), Exception> {
        if !self.cache_config.supports_fused_batch() {
            return Err(Exception::custom(format!(
                "fused decode requires a uniform full-history cache (Standard, Quantized, AsymmetricQuantized, or TurboQuant), got {:?}",
                self.cache_config.mode
            )));
        }
        let fused =
            FusedBatchKVCache::new(self.cache_config.clone(), self.batcher.config().max_slots)?;
        self.state.enable_fused_cache(fused)?;
        // The batch's K/V is one padded buffer; admission has to charge it so.
        self.batcher.pad_rows(ROW_STEP);
        Ok(())
    }

    /// Whether any active or queued slot is bound to `adapter_id`.
    pub fn has_active_adapter(&self, adapter_id: u32) -> bool {
        self.records.values().any(|r| r.adapter_id == adapter_id)
    }

    /// Whether the decoding requests share a fused KV cache.
    pub fn decodes_fused(&self) -> bool {
        self.state.has_fused_cache()
    }

    /// Configured maximum number of concurrent batching slots.
    pub fn max_slots(&self) -> usize {
        self.batcher.config().max_slots
    }

    /// Enqueue a new request. Returns its `SlotId` plus a receiver that
    /// will emit one `TokenEvent::Token` per generated token, followed
    /// by exactly one `TokenEvent::Done` (or `TokenEvent::Error`).
    ///
    /// The pump never waits on a slow reader. Callers may request extra
    /// room beyond the default window. Exhausting the window retires the
    /// slot and leaves a terminal error for the reader.
    pub fn enqueue(
        &mut self,
        prompt: Vec<u32>,
        params: SlotParams,
        gen_config: GenerationConfig,
        channel_capacity: usize,
    ) -> Result<(SlotId, mpsc::Receiver<TokenEvent>), EnqueueError> {
        let capacity = channel_capacity.max(Self::events_capacity(&params));
        let (tx, rx) = mpsc::channel(capacity);
        let slot = self.enqueue_with_sender(prompt, params, gen_config, None, tx)?;
        Ok((slot, rx))
    }

    /// Bound unread events per slot, reserving a terminal event. Logprobs
    /// carry additional heap storage so use a smaller window for them.
    pub fn events_capacity(params: &SlotParams) -> usize {
        crate::engine::event_capacity(params.max_new_tokens, params.logprobs_top_n)
    }

    /// Count mailbox time in TTFT and retain the reservation until prefill or cancellation.
    pub(crate) fn track_wait(
        &mut self,
        slot: SlotId,
        permit: tokio::sync::OwnedSemaphorePermit,
        submitted: Instant,
    ) {
        let rec = self.records.get_mut(&slot).expect("slot was just enqueued");
        rec.waiting = Some(permit);
        rec.start = submitted;
    }

    /// Attach a [`ThinkingBudget`](crate::structured::ThinkingBudget)
    /// processor to an already-enqueued slot before its first admission tick.
    pub fn set_thinking_budget(&mut self, slot: SlotId, budget: crate::structured::ThinkingBudget) {
        if let Some(rec) = self.records.get_mut(&slot) {
            rec.thinking_budget = Some(budget);
        }
    }

    /// [`enqueue`](Self::enqueue) into a channel the caller made, which must
    /// hold [`events_capacity`](Self::events_capacity) events. On error
    /// nothing is sent, so the caller can still use `tx` for the request.
    pub fn enqueue_with_sender(
        &mut self,
        prompt: Vec<u32>,
        params: SlotParams,
        gen_config: GenerationConfig,
        constraint: Option<Constraint>,
        tx: mpsc::Sender<TokenEvent>,
    ) -> Result<SlotId, EnqueueError> {
        self.enqueue_in_namespace(prompt, params, gen_config, constraint, tx, 0)
    }

    /// The namespace must accompany both lookup and insertion, even when
    /// the scheduler interleaves slots from different authenticated clients.
    pub fn enqueue_in_namespace(
        &mut self,
        prompt: Vec<u32>,
        params: SlotParams,
        gen_config: GenerationConfig,
        constraint: Option<Constraint>,
        tx: mpsc::Sender<TokenEvent>,
        cache_salt: u64,
    ) -> Result<SlotId, EnqueueError> {
        self.enqueue_in_namespace_with_adapter(
            prompt, params, gen_config, constraint, tx, cache_salt, 0, None,
        )
    }

    /// Enqueue a request bound to a specific multi-LoRA slot (`adapter_id == 0`
    /// for base model) and revision UUID so its prefix cache entries stay
    /// isolated without invalidating other adapters or base slots.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_in_namespace_with_adapter(
        &mut self,
        prompt: Vec<u32>,
        params: SlotParams,
        gen_config: GenerationConfig,
        constraint: Option<Constraint>,
        tx: mpsc::Sender<TokenEvent>,
        cache_salt: u64,
        adapter_id: u32,
        adapter_rev: Option<uuid::Uuid>,
    ) -> Result<SlotId, EnqueueError> {
        let needed = Self::events_capacity(&params);
        if tx.max_capacity() < needed {
            return Err(EnqueueError::ChannelTooSmall {
                capacity: tx.max_capacity(),
                needed,
            });
        }
        let prompt_tokens = prompt.len();
        let stop_tokens = params.stop_tokens.clone();
        let stop_sequences = params.stop_sequences.clone();
        let logprobs_top_n = params.logprobs_top_n;
        let effective_salt = crate::adapters::effective_cache_salt(cache_salt, adapter_rev);
        let effective_paged_ns =
            crate::adapters::paged_namespace_for(&self.paged_namespace, adapter_rev);

        let mut prefix_seed = None;
        let mut state_seed = None;
        let mut prefix_hit_len = 0usize;
        let hybrid = self.state.has_recurrent_state();
        let expected_mamba_layers = self.state.recurrent_num_layers();
        if !hybrid
            && self.cache_config.is_full_dense()
            && let Some(paged_arc) = self.paged_prefix.as_ref()
            && let Ok(mut guard) = paged_arc.lock()
        {
            let salt_bytes = (effective_salt != 0).then(|| effective_salt.to_le_bytes());
            let key = PagedPrefixKey {
                namespace: &effective_paged_ns,
                cache_salt: salt_bytes.as_ref().map(<[u8; 8]>::as_slice),
                media_digest: None,
                tokens: &prompt,
            };
            match guard.lookup_prefix_blocks(&key) {
                Ok(mut res) if res.matched_tokens > 0 => {
                    if let Some(restored) = res.kv_cache.take() {
                        prefix_hit_len = res.matched_tokens;
                        prefix_seed = Some(restored);
                        tracing::debug!(
                            target: "pmetal_serve::continuous_pump",
                            restored = prefix_hit_len,
                            total = prompt_tokens,
                            ram_blocks = res.ram_blocks,
                            ssd_promoted = res.ssd_promoted_blocks,
                            "continuous-batch paged prefix cache hit"
                        );
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::debug!(
                        target: "pmetal_serve::continuous_pump",
                        error = %e,
                        "ignoring paged prefix-cache restore failure"
                    );
                }
            }
        }
        if prefix_hit_len == 0
            && let Some(prefix_cache) = self.prefix_cache.as_ref()
        {
            match prefix_cache.lock() {
                Ok(mut guard) => match guard.find_longest_prefix_with_salt(
                    &prompt,
                    &self.cache_config,
                    expected_mamba_layers,
                    effective_salt,
                ) {
                    // An entry of the other kind (with recurrent state for a
                    // model without, or the reverse) is not this model's.
                    Ok(Some(hit)) if hit.restored_state.is_some() != hybrid => {}
                    Ok(Some(hit)) => {
                        prefix_hit_len = hit.prefix_len;
                        prefix_seed = Some(hit.restored_cache);
                        state_seed = hit.restored_state;
                        tracing::debug!(
                            target: "pmetal_serve::continuous_pump",
                            restored = prefix_hit_len,
                            total = prompt_tokens,
                            "continuous-batch prefix cache hit"
                        );
                    }
                    Ok(None) => {}
                    Err(e) => {
                        tracing::warn!(
                            target: "pmetal_serve::continuous_pump",
                            error = %e,
                            "ignoring prefix-cache restore failure"
                        );
                    }
                },
                Err(_) => {
                    tracing::warn!(
                        target: "pmetal_serve::continuous_pump",
                        "ignoring poisoned prefix-cache lock"
                    );
                }
            }
        }

        // The scheduler consumes the original prompt or, on a prefix hit,
        // only its uncached suffix; the record keeps all of it, so the
        // repetition penalty covers the restored part too.
        let slot = self.batcher.enqueue_after_prefix(
            prompt[prefix_hit_len..].to_vec(),
            params,
            prefix_hit_len,
        )?;
        self.records.insert(
            slot,
            SlotRecord {
                waiting: None,
                cache_salt,
                adapter_id,
                adapter_rev,
                tx,
                current_token: None,
                start: Instant::now(),
                emitted: 0,
                gen_config,
                prompt,
                stop_tokens,
                text_stops: StopWindow::new(stop_sequences),
                logprobs_top_n,
                constraint,
                thinking_budget: None,
                first_token_ms: None,
                prefix_seed,
                state_seed,
                prefix_hit_len,
            },
        );
        Ok(slot)
    }

    /// Cancel a request. A pending one leaves the queue; one that is
    /// prefilling or decoding is retired at once, its batch row and KV cache
    /// freed before this returns.
    pub fn cancel(&mut self, slot: SlotId) -> bool {
        let cancelled = self.batcher.cancel(slot);
        if cancelled {
            // Drop the record so no further event is sent to the receiver,
            // which the caller has abandoned.
            self.records.remove(&slot);
            self.drain_retired();
        }
        cancelled
    }

    /// Cancel every request whose receiver is gone. A client that hangs up
    /// would otherwise keep its row, its KV cache and its share of every
    /// decode step until the pump next tried to send it a token, which for a
    /// request still waiting in the queue or prefilling is not for a long
    /// time.
    fn reap_disconnected(&mut self) {
        let hung_up: Vec<SlotId> = self
            .records
            .iter()
            .filter(|(_, rec)| {
                if rec.tx.is_closed() {
                    return true;
                }
                // Only the model thread produces events. Each tick emits at
                // most one token per slot, followed by a possible terminator.
                if rec.tx.capacity() < 2 {
                    let _ = rec.tx.try_send(TokenEvent::Error(
                        "slow consumer: unread token limit reached".into(),
                    ));
                    return true;
                }
                false
            })
            .map(|(&slot, _)| slot)
            .collect();
        for slot in hung_up {
            tracing::debug!(
                target: "pmetal_serve::continuous_pump",
                ?slot,
                "disconnected or stalled client, freeing slot"
            );
            self.cancel(slot);
        }
    }

    /// Number of currently-active slots (Prefilling + Decoding).
    pub fn active_slots(&self) -> usize {
        self.batcher.active_slots()
    }

    /// Depth of the pending queue.
    pub fn pending_depth(&self) -> usize {
        self.batcher.pending_depth()
    }

    /// Cache-config used for all slots.
    pub fn cache_config(&self) -> &KVCacheConfig {
        &self.cache_config
    }

    /// Execute one scheduler iteration against `forward`: one decode step
    /// for every decoding slot, then one chunk of the prompt that is
    /// prefilling.
    ///
    /// Returns `Tick::Idle` if the scheduler has nothing to do (caller
    /// should park until the next enqueue), else `Tick::Ran`.
    ///
    /// A step that fails (the forward returns an error, or an MLX op inside
    /// it threw) fails the requests it was for: each gets one
    /// `TokenEvent::Error` and its slot is freed. Retrying would fail the
    /// same way on every tick and leave those clients waiting for good.
    pub fn tick<F: SlotForward>(&mut self, forward: &mut F) -> Result<Tick, Exception> {
        self.flush_pending_decode_with(forward);
        self.reap_disconnected();
        let Some(step) = self.batcher.next_step() else {
            return Ok(Tick::Idle);
        };
        if !step.decode.is_empty() {
            let slots = step.decode;
            self.run_decode_isolated(forward, &slots);
        }
        if let Some(chunk) = step.prefill {
            if let Some(rec) = self.records.get_mut(&chunk.slot)
                && rec.waiting.take().is_some()
            {
                tracing::debug!(slot = ?chunk.slot, queue_us = rec.start.elapsed().as_micros(), "batch prefill started");
            }
            self.guarded(&[chunk.slot], |pump| pump.run_prefill(forward, chunk));
        }
        Ok(Tick::Ran)
    }

    /// 1-step async GPU-CPU pipelined tick used by the engine model thread.
    ///
    /// Launches the current decode step with `ops::async_eval` so the GPU runs
    /// decode while the CPU drains any prefill bookkeeping, checks disconnects,
    /// and delivers the previous decode batch's tokens/stop-sequence checks.
    pub fn tick_pipelined<F: SlotForward>(&mut self, forward: &mut F) -> Result<Tick, Exception> {
        let prev = self.pending_decode.take();
        if let Some(pending) = prev {
            self.deliver_pending_decode(pending, forward);
        }
        self.reap_disconnected();
        let Some(step) = self.batcher.next_step() else {
            return Ok(Tick::Idle);
        };
        if !step.decode.is_empty() {
            let slots = step.decode;
            // Submit decode asynchronously onto the GPU stream. If a multi-slot
            // batch fails to launch, isolate the offending slot without killing
            // healthy siblings.
            match self.launch_decode_async(forward, &slots) {
                Ok(Some(pending)) => {
                    self.pending_decode = Some(pending);
                }
                Ok(None) => {}
                Err(error) => {
                    if slots.len() > 1 {
                        tracing::warn!(
                            target: "pmetal_serve::continuous_pump",
                            requests = slots.len(),
                            "async decode batch failed ({error}); isolating failing slot"
                        );
                        for slot in slots {
                            self.guarded(&[slot], |pump| pump.run_decode(forward, &[slot]));
                        }
                    } else {
                        self.fail_slots(&slots, &error);
                    }
                }
            }
        }
        if let Some(chunk) = step.prefill {
            // Prefill runs on a different slot's cache; flush any in-flight
            // decode batch before returning if it is not yet completed so
            // single-slot admission stays coherent.
            if let Some(rec) = self.records.get_mut(&chunk.slot)
                && rec.waiting.take().is_some()
            {
                tracing::debug!(slot = ?chunk.slot, queue_us = rec.start.elapsed().as_micros(), "batch prefill started");
            }
            self.guarded(&[chunk.slot], |pump| pump.run_prefill(forward, chunk));
        }
        Ok(Tick::Ran)
    }

    /// Block until any in-flight pipelined decode batch completes and deliver
    /// its tokens.
    pub fn flush_pending_decode(&mut self) {
        if let Some(pending) = self.pending_decode.take() {
            let slots = pending.slots.clone();
            match pending.finish() {
                Ok(outs) => self.apply_pending_decode_outputs(outs),
                Err(error) => self.fail_slots(&slots, &error),
            }
        }
    }

    /// Block until any in-flight pipelined decode batch completes, retrying
    /// slots individually via `forward` if a multi-slot batch fails.
    pub fn flush_pending_decode_with<F: SlotForward>(&mut self, forward: &mut F) {
        if let Some(pending) = self.pending_decode.take() {
            self.deliver_pending_decode(pending, forward);
        }
    }

    fn apply_pending_decode_outputs(
        &mut self,
        outs: Vec<crate::continuous_driver::SlotStepOutput>,
    ) {
        let mut sampled: Vec<(SlotId, u32, bool)> = Vec::with_capacity(outs.len());
        for out in outs {
            if !self.records.contains_key(&out.slot) {
                continue;
            }
            let logprob = Self::compute_logprob_entry(
                &out.logits,
                out.token,
                self.records.get(&out.slot).and_then(|r| r.logprobs_top_n),
            );
            match self.emit_token(out.slot, out.token, logprob) {
                Ok(stop_seq_match) => sampled.push((out.slot, out.token, stop_seq_match)),
                Err(err) => self.fail_slots(&[out.slot], &err),
            }
        }
        self.batcher.advance_decode(sampled);
        self.drain_retired();
    }

    fn deliver_pending_decode<F: SlotForward>(
        &mut self,
        pending: PendingDecodeBatch,
        forward: &mut F,
    ) {
        let slots = pending.slots.clone();
        match pending.finish() {
            Ok(outs) => self.apply_pending_decode_outputs(outs),
            Err(error) => {
                if slots.len() > 1 {
                    tracing::warn!(
                        target: "pmetal_serve::continuous_pump",
                        requests = slots.len(),
                        "pipelined decode batch failed ({error}); isolating failing slot"
                    );
                    for slot in slots {
                        if self.records.contains_key(&slot) {
                            self.guarded(&[slot], |pump| pump.run_decode(forward, &[slot]));
                        }
                    }
                } else {
                    self.fail_slots(&slots, &error);
                }
            }
        }
    }

    fn launch_decode_async<F: SlotForward>(
        &mut self,
        forward: &mut F,
        slots: &[SlotId],
    ) -> Result<Option<PendingDecodeBatch>, Exception> {
        let mut inputs: Vec<(SlotId, u32)> = Vec::with_capacity(slots.len());
        let group = self.group_hybrid && slots.len() > 1;
        for s in slots {
            let rec = self
                .records
                .get(s)
                .ok_or_else(|| Exception::custom(format!("missing record for {s:?}")))?;
            let tok = rec.current_token.ok_or_else(|| {
                Exception::custom(format!("slot {s:?} in Decode without a current token"))
            })?;
            inputs.push((*s, tok));
        }
        if group {
            drive_hybrid_step_async(forward, &mut self.state, &inputs)
        } else if self.state.has_fused_cache() {
            drive_fused_decode_step_async(forward, &mut self.state, &inputs)
        } else {
            drive_decode_step_async(forward, &mut self.state, &inputs)
        }
    }

    /// Run a decode batch, isolating single-slot errors on failure so a bad
    /// request never terminates healthy sibling slots in the same batch.
    fn run_decode_isolated<F: SlotForward>(&mut self, forward: &mut F, slots: &[SlotId]) {
        if let Err(stale) = pmetal_runtime::check_unobserved_error() {
            tracing::debug!(
                target: "pmetal_serve::continuous_pump",
                "discarding an earlier bridge error: {stale}"
            );
        }
        let stepped = self.run_decode(forward, slots).and_then(|()| {
            pmetal_runtime::check_unobserved_error().map_err(|e| Exception::custom(e.to_string()))
        });
        if let Err(error) = stepped {
            if slots.len() > 1 {
                tracing::warn!(
                    target: "pmetal_serve::continuous_pump",
                    requests = slots.len(),
                    "continuous-batching decode step failed ({error}); isolating failing slot"
                );
                for &slot in slots {
                    if self.records.contains_key(&slot) {
                        self.guarded(&[slot], |pump| pump.run_decode(forward, &[slot]));
                    }
                }
            } else {
                self.fail_slots(slots, &error);
            }
        }
    }

    /// Run `step`, which is for `involved`, failing those requests if it
    /// errors.
    fn guarded(
        &mut self,
        involved: &[SlotId],
        step: impl FnOnce(&mut Self) -> Result<(), Exception>,
    ) {
        // An error another job left behind on this thread is not this step's.
        // The sticky slot, both here and after the step: the step is many
        // ops, and one that threw early is cleared from the last-op slot by
        // every op that succeeds after it.
        if let Err(stale) = pmetal_runtime::check_unobserved_error() {
            tracing::debug!(
                target: "pmetal_serve::continuous_pump",
                "discarding an earlier bridge error: {stale}"
            );
        }
        let stepped = step(self).and_then(|()| {
            pmetal_runtime::check_unobserved_error().map_err(|e| Exception::custom(e.to_string()))
        });
        if let Err(error) = stepped {
            self.fail_slots(involved, &error);
        }
    }

    /// Send `error` to each of `slots` and free them.
    fn fail_slots(&mut self, slots: &[SlotId], error: &Exception) {
        tracing::warn!(
            target: "pmetal_serve::continuous_pump",
            requests = slots.len(),
            "continuous-batching step failed: {error}"
        );
        for &slot in slots {
            // Removing the record first means retiring the slot sends no
            // Done after the Error.
            if let Some(rec) = self.records.remove(&slot) {
                let _ = rec.tx.try_send(TokenEvent::Error(error.to_string()));
            }
            self.batcher.cancel(slot);
        }
        self.drain_retired();
    }

    /// One chunk of `chunk.slot`'s prompt. On the final chunk, samples the
    /// request's first token.
    fn run_prefill<F: SlotForward>(
        &mut self,
        forward: &mut F,
        chunk: PrefillChunk,
    ) -> Result<(), Exception> {
        let PrefillChunk {
            slot,
            chunk,
            final_chunk,
        } = chunk;
        // Admit the slot the first time we see it — sampler and batch row
        // are created lazily here so we don't allocate anything for
        // requests that get cancelled before reaching the prefill stage.
        self.admit_if_needed(slot)?;
        let chunk_len = chunk.len();
        let maybe_last = drive_prefill_step(forward, &mut self.state, slot, &chunk, final_chunk)?;
        self.batcher.advance_prefill(slot, chunk_len, final_chunk);

        // If we just prefilled the final chunk, sample the first decode
        // token immediately. This avoids a "dead" tick between
        // prefill-complete and the first decode step.
        // Non-final chunks keep the Metal buffer pool warm instead of
        // calling `clear_cache()` per chunk (which thrashes allocations).
        if let Some(last_logits) = maybe_last {
            self.save_prefix_if_possible(slot);
            let top_n = self
                .records
                .get(&slot)
                .ok_or_else(|| Exception::custom(format!("no record for {slot:?}")))?
                .logprobs_top_n;
            let token = self.state.sample(slot, &last_logits)?.item::<u32>();
            let logprob = Self::compute_logprob_entry(&last_logits, token, top_n);
            self.record_first_token(slot, token, logprob)?;
            // A request that goes on decoding joins the others' batch.
            if self.batcher.state(slot) == Some(SlotState::Decoding) {
                self.state.promote(slot)?;
            }
        }
        self.drain_retired();
        Ok(())
    }

    /// One decode step for `slots`.
    fn run_decode<F: SlotForward>(
        &mut self,
        forward: &mut F,
        slots: &[SlotId],
    ) -> Result<(), Exception> {
        // Build (slot, current_token) inputs. Each slot's penalty history is
        // already on the GPU with its sampler.
        let mut inputs: Vec<(SlotId, u32)> = Vec::with_capacity(slots.len());
        let group = self.group_hybrid && slots.len() > 1;
        for s in slots {
            let rec = self
                .records
                .get(s)
                .ok_or_else(|| Exception::custom(format!("missing record for {s:?}")))?;
            // Grouped hybrid GDN decode applies per-row sampling and logprobs
            // identically to `drive_decode_step`, so sampled and logprob
            // requests participate safely alongside greedy requests.
            let tok = rec.current_token.ok_or_else(|| {
                Exception::custom(format!("slot {s:?} in Decode without a current token"))
            })?;
            inputs.push((*s, tok));
        }

        let outs = if group {
            drive_hybrid_step(forward, &mut self.state, &inputs)?
        } else if self.state.has_fused_cache() {
            drive_fused_decode_step(forward, &mut self.state, &inputs)?
        } else {
            drive_decode_step(forward, &mut self.state, &inputs)?
        };

        // Deliver tokens + update per-slot state + feed the scheduler so it
        // can apply stop-token / length / stop-sequence termination.
        let mut sampled: Vec<(SlotId, u32, bool)> = Vec::with_capacity(outs.len());
        for out in outs {
            let logprob = Self::compute_logprob_entry(
                &out.logits,
                out.token,
                self.records.get(&out.slot).and_then(|r| r.logprobs_top_n),
            );
            let stop_seq_match = self.emit_token(out.slot, out.token, logprob)?;
            sampled.push((out.slot, out.token, stop_seq_match));
        }
        self.batcher.advance_decode(sampled);
        self.drain_retired();
        Ok(())
    }

    /// Allocate a batch row + per-slot sampler for `slot` if not
    /// already admitted. The sampler is built from the slot's per-request
    /// `GenerationConfig` captured at `enqueue` time, so temperature /
    /// top-p / penalties are honored per request, and its penalties start
    /// from the request's whole prompt.
    fn admit_if_needed(&mut self, slot: SlotId) -> Result<(), Exception> {
        if self.state.batch_idx(slot).is_some() {
            return Ok(());
        }
        let rec = self.records.get(&slot);
        let config = rec.map(|r| r.gen_config.clone()).unwrap_or_default();
        let prompt = rec.map_or(&[][..], |r| r.prompt.as_slice());
        let mut sampler = config.sampler(prompt);
        if let Some(budget) = rec.and_then(|r| r.thinking_budget.as_ref()) {
            sampler = sampler.with_processor(budget.processor());
        }
        if let Some(constraint) = rec.and_then(|r| r.constraint.as_ref()) {
            sampler = sampler.with_processor(constraint.processor());
        }
        let adapter_id = rec.map_or(0, |r| r.adapter_id);
        self.state.admit_sampler(slot, sampler)?;
        self.state.set_slot_adapter_id(slot, adapter_id);
        let prefix_seed = self
            .records
            .get_mut(&slot)
            .and_then(|r| r.prefix_seed.take());
        if let Some(cache) = prefix_seed {
            self.state.replace_cache(slot, cache)?;
        }
        let state_seed = self
            .records
            .get_mut(&slot)
            .and_then(|r| r.state_seed.take());
        if let Some(state) = state_seed {
            self.state.replace_recurrent(slot, state)?;
        }
        Ok(())
    }

    fn save_prefix_if_possible(&mut self, slot: SlotId) {
        let Some(rec) = self.records.get(&slot) else {
            return;
        };
        let prompt = rec.prompt.clone();
        let effective_salt = crate::adapters::effective_cache_salt(rec.cache_salt, rec.adapter_rev);
        let adapter_rev = rec.adapter_rev;
        let prefix_hit_len = rec.prefix_hit_len;
        if !self.state.has_recurrent_state()
            && self.cache_config.is_full_dense()
            && self.paged_prefix.is_some()
        {
            let prev_ns = if adapter_rev.is_some() {
                let ns = crate::adapters::paged_namespace_for(&self.paged_namespace, adapter_rev);
                let prev = self.paged_namespace.clone();
                self.state.set_paged_prefix(self.paged_prefix.clone(), ns);
                Some(prev)
            } else {
                None
            };
            let salt_bytes = (effective_salt != 0).then(|| effective_salt.to_le_bytes());
            if let Err(e) = self.state.save_paged_prefix(
                slot,
                &prompt,
                salt_bytes.as_ref().map(<[u8; 8]>::as_slice),
            ) {
                tracing::debug!(
                    target: "pmetal_serve::continuous_pump",
                    error = %e,
                    "skipping paged prefix-cache save failure"
                );
            }
            if let Some(prev) = prev_ns {
                self.state.set_paged_prefix(self.paged_prefix.clone(), prev);
            }
        }
        let Some(prefix_cache) = self.prefix_cache.as_ref() else {
            return;
        };
        match prefix_cache.lock() {
            Ok(mut guard) => {
                // A disabled cache must not force a GPU synchronization.
                if !guard.is_enabled() {
                    return;
                }
                let Some((cache, state)) = self.state.slot_caches(slot) else {
                    return;
                };
                cache.eval();
                if let Some(mc) = state.as_deref() {
                    mc.eval();
                }
                guard.insert_with_state_and_salt(&prompt, cache, state.as_deref(), effective_salt);
                if prefix_hit_len > 0 {
                    tracing::debug!(
                        target: "pmetal_serve::continuous_pump",
                        restored = prefix_hit_len,
                        saved = prompt.len(),
                        "saved extended prefix after continuous-batch hit"
                    );
                }
            }
            Err(_) => {
                tracing::warn!(
                    target: "pmetal_serve::continuous_pump",
                    "skipping prefix-cache save after poisoned lock"
                );
            }
        }
    }

    /// Compute per-token logprob data from `last_logits` when the slot
    /// opted in. Mirrors `run_async_decode` so batched results are
    /// byte-for-byte compatible with the single-slot streaming path.
    fn compute_logprob_entry(
        last_logits: &Array,
        token: u32,
        top_n: Option<usize>,
    ) -> Option<TokenLogprobEntry> {
        let top_n = top_n?;
        match token_logprobs(last_logits, token, top_n + 1) {
            Ok((lp, mut top)) => {
                top.retain(|(tok, _)| *tok != token);
                top.truncate(top_n);
                Some(TokenLogprobEntry {
                    token,
                    logprob: lp,
                    top_logprobs: top,
                })
            }
            Err(_) => None,
        }
    }

    /// Record the first decode token produced at end-of-prefill — sends
    /// it through the slot channel and seeds `current_token` for the
    /// next decode batch.
    fn record_first_token(
        &mut self,
        slot: SlotId,
        token: u32,
        logprob: Option<TokenLogprobEntry>,
    ) -> Result<(), Exception> {
        let stop_seq_match = self.emit_token(slot, token, logprob)?;
        // Feed the same token into the scheduler so it counts toward
        // `max_new_tokens` and triggers stop-token / stop-sequence
        // retirement.
        self.batcher.advance_decode([(slot, token, stop_seq_match)]);
        Ok(())
    }

    /// Send `token` down the slot's channel, updating emitted count and
    /// per-slot histories. Returns `true` if the slot's generated text
    /// now ends in one of its `stop_sequences` — callers must surface
    /// the flag to the scheduler so the slot retires.
    fn emit_token(
        &mut self,
        slot: SlotId,
        token: u32,
        logprob: Option<TokenLogprobEntry>,
    ) -> Result<bool, Exception> {
        let Some(rec) = self.records.get_mut(&slot) else {
            return Ok(false);
        };
        rec.current_token = Some(token);
        if rec.first_token_ms.is_none() {
            rec.first_token_ms = Some(rec.start.elapsed().as_secs_f64() * 1000.0);
        }
        // A stop token ends the request without being part of the reply, as
        // on the single-request path; the scheduler sees it and retires the
        // slot.
        if rec.stop_tokens.contains(&token) {
            return Ok(false);
        }
        rec.emitted = rec.emitted.saturating_add(1);

        // A receiver that has gone is noticed (and its slot freed) at the
        // start of the next tick.
        let _ = rec.tx.try_send(TokenEvent::Token { id: token, logprob });

        // Stop-sequence detection (skipped when the pump has no tokenizer or
        // the slot has no raw-text stops configured).
        Ok(self
            .tokenizer
            .as_ref()
            .is_some_and(|tokenizer| rec.text_stops.push(tokenizer, token).is_some()))
    }

    /// Move every retired slot out of the batcher, free its row, and
    /// send a `Done`/`Error` event to its channel.
    fn drain_retired(&mut self) {
        let retired = self.batcher.drain_retired();
        for slot in retired {
            let finish_reason = match slot.finish_reason {
                Some(FinishReason::Length) => "length",
                Some(FinishReason::Stop) => "stop",
                Some(FinishReason::StopSequence) => "stop",
                Some(FinishReason::Cancelled) => "cancelled",
                None => "length",
            };
            self.state.retire(slot.id);
            if let Some(rec) = self.records.remove(&slot.id) {
                if finish_reason != "cancelled" {
                    let elapsed = rec.start.elapsed();
                    let total_ms = elapsed.as_secs_f64() * 1000.0;
                    let visible = rec.emitted;
                    let metrics = crate::engine::RequestMetrics {
                        first_token_latency_ms: rec.first_token_ms.unwrap_or(0.0),
                        total_latency_ms: total_ms,
                        tokens_per_second: if elapsed.as_secs_f64() > 0.0 {
                            visible as f64 / elapsed.as_secs_f64()
                        } else {
                            0.0
                        },
                        prompt_tokens: rec.prompt.len(),
                        cached_prompt_tokens: rec.prefix_hit_len,
                        completion_tokens: visible,
                        speculative: None,
                    };
                    let _ = rec.tx.try_send(TokenEvent::Done {
                        finish_reason: finish_reason.to_string(),
                        metrics,
                        stripped_tokens: 0,
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_cache::kv_cache::{KVCache, MambaCache};
    use pmetal_runtime::compat::Array;

    fn cache_cfg() -> KVCacheConfig {
        KVCacheConfig::new(2, 32, 4, 64)
    }

    fn cache_with_len(seq_len: usize) -> KVCache {
        let mut cache = KVCache::new(cache_cfg());
        if seq_len > 0 {
            let k = Array::zeros_f32(&[1, 4, seq_len as i32, 64]);
            let v = Array::zeros_f32(&[1, 4, seq_len as i32, 64]);
            cache.update_and_fetch(0, &k, &v).unwrap();
            cache.update_and_fetch(1, &k, &v).unwrap();
        }
        cache
    }

    /// Forward stub identical to the driver's unit tests: extends the
    /// cache by `len(tokens)` and returns logits whose last-position
    /// argmax is determined by `next`.
    struct Stub {
        vocab: i32,
        next: HashMap<u32, u32>,
    }

    impl SlotForward for Stub {
        fn forward(
            &mut self,
            tokens: &[u32],
            cache: &mut KVCache,
            _recurrent: Option<&mut MambaCache>,
        ) -> Result<Array, Exception> {
            let (h, d) = {
                let c = cache.config();
                (c.num_kv_heads as i32, c.head_dim as i32)
            };
            let s = tokens.len() as i32;
            let k = Array::zeros_f32(&[1, h, s, d]);
            let v = Array::zeros_f32(&[1, h, s, d]);
            cache.update_and_fetch(0, &k, &v)?;
            cache.update_and_fetch(1, &k, &v)?;

            let next = self.next.get(&tokens[0]).copied().unwrap_or(0);
            let mut data = vec![0.0f32; (s * self.vocab) as usize];
            let last = ((s - 1) * self.vocab) as usize;
            data[last + next as usize] = 10.0;
            Ok(Array::from_f32_slice(&data, &[1, s, self.vocab]))
        }
    }

    fn params(max: usize, stop_tokens: Vec<u32>) -> SlotParams {
        SlotParams {
            max_new_tokens: max,
            stop_tokens,
            stop_sequences: vec![],
            prefill_step_size: 64,
            logprobs_top_n: None,
        }
    }

    /// Drain every event queued on `rx` so far.
    fn drain(rx: &mut mpsc::Receiver<TokenEvent>) -> Vec<TokenEvent> {
        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        events
    }

    /// The scheduler never waits on a reader, so the channel has to hold a
    /// whole reply: with a small requested capacity and a client that reads
    /// nothing until the end, tokens past the capacity were dropped and so
    /// was `Done`.
    #[tokio::test]
    async fn a_reader_that_falls_behind_loses_nothing() {
        let mut pump = ContinuousPump::new(BatcherConfig::default(), cache_cfg(), None);
        let next: HashMap<u32, u32> = (1..40).map(|t| (t, t + 1)).collect();
        let mut stub = Stub { vocab: 64, next };
        let (_slot, mut rx) = pump
            .enqueue(vec![1], params(20, vec![]), GenerationConfig::default(), 4)
            .unwrap();
        while pump.tick(&mut stub).unwrap() == Tick::Ran {}

        let events = drain(&mut rx);
        let tokens: Vec<u32> = events
            .iter()
            .filter_map(|ev| match ev {
                TokenEvent::Token { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(tokens, (2..22).collect::<Vec<u32>>());
        assert!(matches!(events.last(), Some(TokenEvent::Done { .. })));
    }

    #[test]
    fn a_channel_too_small_for_the_reply_is_refused() {
        let mut pump = ContinuousPump::new(BatcherConfig::default(), cache_cfg(), None);
        let (tx, _rx) = mpsc::channel(8);
        let err = pump
            .enqueue_with_sender(
                vec![1],
                params(20, vec![]),
                GenerationConfig::default(),
                None,
                tx,
            )
            .unwrap_err();
        assert!(matches!(
            err,
            EnqueueError::ChannelTooSmall {
                capacity: 8,
                needed: 21
            }
        ));
    }

    /// A step whose forward fails ends the requests it was for with an
    /// `Error` and frees their slots; the others go on. It used to leave the
    /// failing step to run again on every tick, so those clients waited
    /// forever while the log filled with the same error.
    #[tokio::test]
    async fn a_failing_step_fails_its_requests_and_frees_their_slots() {
        struct FailOn {
            inner: Stub,
            poison: u32,
        }
        impl SlotForward for FailOn {
            fn forward(
                &mut self,
                tokens: &[u32],
                cache: &mut KVCache,
                recurrent: Option<&mut MambaCache>,
            ) -> Result<Array, Exception> {
                if tokens.contains(&self.poison) {
                    return Err(Exception::custom("forward failed"));
                }
                self.inner.forward(tokens, cache, recurrent)
            }
        }
        let mut pump = ContinuousPump::new(
            BatcherConfig {
                max_slots: 1,
                ..BatcherConfig::default()
            },
            cache_cfg(),
            None,
        );
        let mut next = HashMap::new();
        next.insert(1u32, 2u32);
        next.insert(2u32, 3u32);
        let mut stub = FailOn {
            inner: Stub { vocab: 64, next },
            poison: 9,
        };
        // The first request's prefill fails; the second waits for its slot.
        let (_bad, mut bad_rx) = pump
            .enqueue(vec![9], params(4, vec![]), GenerationConfig::default(), 8)
            .unwrap();
        let (_good, mut good_rx) = pump
            .enqueue(vec![1], params(2, vec![]), GenerationConfig::default(), 8)
            .unwrap();
        let mut ticks = 0;
        while pump.tick(&mut stub).unwrap() == Tick::Ran {
            ticks += 1;
            assert!(ticks < 20, "the pump never went idle");
        }

        let bad = drain(&mut bad_rx);
        assert!(
            matches!(&bad[..], [TokenEvent::Error(e)] if e.contains("forward failed")),
            "the failed request gets exactly one Error"
        );
        let good = drain(&mut good_rx);
        assert!(matches!(good.last(), Some(TokenEvent::Done { .. })));
        assert_eq!(pump.active_slots(), 0);
    }

    #[test]
    fn batch_reservation_released_on_prefill_or_disconnect() {
        let mut pump = ContinuousPump::new(BatcherConfig::default(), cache_cfg(), None);
        let mut stub = Stub {
            vocab: 64,
            next: HashMap::new(),
        };
        let queue = Arc::new(tokio::sync::Semaphore::new(1));
        for disconnect in [true, false] {
            let (slot, rx) = pump
                .enqueue(vec![1], params(8, vec![]), GenerationConfig::default(), 16)
                .unwrap();
            pump.track_wait(
                slot,
                queue.clone().try_acquire_owned().unwrap(),
                Instant::now(),
            );
            assert_eq!(queue.available_permits(), 0);
            if disconnect {
                drop(rx);
            }
            pump.tick(&mut stub).unwrap();
            assert_eq!(queue.available_permits(), 1);
            assert_eq!(pump.active_slots(), usize::from(!disconnect));
        }
    }

    #[tokio::test]
    async fn enqueue_tick_emits_done_on_length_limit() {
        let mut pump = ContinuousPump::new(BatcherConfig::default(), cache_cfg(), None);
        let mut next = HashMap::new();
        next.insert(1u32, 42u32); // prompt last tok 1 → sample 42
        next.insert(42u32, 43u32); // 42 → 43 (decode loop)
        next.insert(43u32, 44u32); // 43 → 44
        let mut stub = Stub { vocab: 64, next };

        // max=2 tokens — so we expect 2 tokens then Done(length).
        let (_slot, mut rx) = pump
            .enqueue(
                vec![1, 2, 3],
                params(2, vec![]),
                GenerationConfig::default(),
                16,
            )
            .unwrap();

        // Drive the pump until receiver closes.
        let mut tokens = Vec::new();
        let mut finish: Option<String> = None;
        loop {
            let tick = pump.tick(&mut stub).unwrap();
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    TokenEvent::Token { id, .. } => tokens.push(id),
                    TokenEvent::Done { finish_reason, .. } => finish = Some(finish_reason),
                    TokenEvent::PromptLogprobs(_) => {}
                    TokenEvent::Error(e) => panic!("unexpected error: {e}"),
                }
            }
            if finish.is_some() {
                break;
            }
            if tick == Tick::Idle {
                break;
            }
        }

        assert_eq!(tokens, vec![42, 43]);
        assert_eq!(finish.as_deref(), Some("length"));
    }

    #[tokio::test]
    async fn continuous_batching_reuses_and_extends_prefix_cache() {
        struct RecordingStub {
            calls: Vec<Vec<u32>>,
        }

        impl SlotForward for RecordingStub {
            fn forward(
                &mut self,
                tokens: &[u32],
                cache: &mut KVCache,
                _recurrent: Option<&mut MambaCache>,
            ) -> Result<Array, Exception> {
                self.calls.push(tokens.to_vec());
                let (h, d) = {
                    let c = cache.config();
                    (c.num_kv_heads as i32, c.head_dim as i32)
                };
                let s = tokens.len() as i32;
                let k = Array::zeros_f32(&[1, h, s, d]);
                let v = Array::zeros_f32(&[1, h, s, d]);
                cache.update_and_fetch(0, &k, &v)?;
                cache.update_and_fetch(1, &k, &v)?;

                let vocab = 16i32;
                let mut data = vec![0.0f32; (s * vocab) as usize];
                let last = ((s - 1) * vocab) as usize;
                data[last + 7] = 10.0;
                Ok(Array::from_f32_slice(&data, &[1, s, vocab]))
            }
        }

        let prefix_cache = Arc::new(Mutex::new(PrefixCache::new(8, 0)));
        prefix_cache
            .lock()
            .unwrap()
            .insert_with_salt(&[1, 2], &cache_with_len(2), 42);

        let mut pump = ContinuousPump::new_with_prefix_cache(
            BatcherConfig::default(),
            cache_cfg(),
            None,
            Some(Arc::clone(&prefix_cache)),
        );
        let mut stub = RecordingStub { calls: Vec::new() };
        let (tx, _rx) = mpsc::channel(16);
        pump.enqueue_in_namespace(
            vec![1, 2, 3],
            params(1, vec![]),
            GenerationConfig::default(),
            None,
            tx,
            42,
        )
        .unwrap();

        assert_eq!(pump.tick(&mut stub).unwrap(), Tick::Ran);
        assert_eq!(
            stub.calls,
            vec![vec![3]],
            "prefill should run only the suffix"
        );

        let hit = prefix_cache
            .lock()
            .unwrap()
            .find_longest_prefix_with_salt(&[1, 2, 3, 4], &cache_cfg(), None, 42)
            .unwrap()
            .expect("extended prompt should be cached after prefill");
        assert_eq!(hit.prefix_len, 3);
        assert_eq!(hit.restored_cache.seq_len(), 3);
        for other in [0, 43] {
            assert!(
                prefix_cache
                    .lock()
                    .unwrap()
                    .find_longest_prefix_with_salt(&[1, 2, 3, 4], &cache_cfg(), None, other)
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn logprob_window_prices_alternative_vectors_without_overflow() {
        let mut p = params(10000, vec![]);
        for (n, capacity) in [(0, 129), (20, 103), (usize::MAX, 2)] {
            p.logprobs_top_n = Some(n);
            assert_eq!(ContinuousPump::events_capacity(&p), capacity);
        }
    }

    #[test]
    fn stalled_reader_gets_terminal_error_and_releases_slot() {
        let mut pump = ContinuousPump::new(BatcherConfig::default(), cache_cfg(), None);
        let p = params(10000, vec![]);
        let capacity = ContinuousPump::events_capacity(&p);
        assert_eq!(capacity, 513);
        let (tx, mut rx) = mpsc::channel(capacity);
        pump.enqueue_with_sender(vec![1], p, GenerationConfig::default(), None, tx.clone())
            .unwrap();
        for _ in 1..capacity {
            tx.try_send(TokenEvent::Token {
                id: 1,
                logprob: None,
            })
            .unwrap();
        }
        pump.reap_disconnected();
        assert_eq!(pump.pending_depth(), 0);
        assert_eq!(pump.active_slots(), 0);
        for _ in 1..capacity {
            assert!(matches!(rx.try_recv(), Ok(TokenEvent::Token { .. })));
        }
        assert!(matches!(rx.try_recv(), Ok(TokenEvent::Error(_))));
    }

    /// A request that restored a cached prefix moves into the fused cache
    /// with the prefix and its own suffix: the shared rows then hold what a
    /// cold prefill of the whole prompt would have left.
    #[tokio::test]
    async fn a_restored_prefix_moves_into_the_fused_cache_whole() {
        let prefix_cache = Arc::new(Mutex::new(PrefixCache::new(8, 0)));
        prefix_cache
            .lock()
            .unwrap()
            .insert(&[1, 2], &cache_with_len(2));
        let mut pump = ContinuousPump::new_with_prefix_cache(
            BatcherConfig::default(),
            cache_cfg(),
            None,
            Some(Arc::clone(&prefix_cache)),
        );
        pump.enable_fused_decode().unwrap();
        let (_slot, mut rx) = pump
            .enqueue(
                vec![1, 2, 3],
                params(3, vec![]),
                GenerationConfig::default(),
                16,
            )
            .unwrap();
        // Two ticks: the prefill of the suffix, then the first decode step.
        let mut stub = HashedStub;
        pump.tick(&mut stub).unwrap();
        pump.tick(&mut stub).unwrap();
        let rows = pump.state.fused_cache().expect("fused");
        let row = rows
            .offsets()
            .iter()
            .position(|&n| n > 0)
            .expect("the request holds a row");
        // 2 restored + 1 suffix + the token the first decode step fed.
        assert_eq!(rows.offset(row), 4);
        while pump.tick(&mut stub).unwrap() == Tick::Ran {}
        let events = drain(&mut rx);
        let tokens = events
            .iter()
            .filter(|ev| matches!(ev, TokenEvent::Token { .. }))
            .count();
        assert_eq!(tokens, 3);
        // The reply says how much of the prompt the cache supplied.
        match events.last() {
            Some(TokenEvent::Done { metrics, .. }) => {
                assert_eq!(
                    (metrics.prompt_tokens, metrics.cached_prompt_tokens),
                    (3, 2)
                );
            }
            other => panic!("expected Done, got {:?}", other.is_some()),
        }
        pmetal_runtime::check_unobserved_error().expect("no bridge op failed");
    }

    /// A hybrid model's prefix entries carry the recurrent state of the end
    /// of the prompt: a request that repeats the whole of an earlier prompt
    /// restores it, runs only the rest, and starts its recurrent layers from
    /// that state; one that diverges inside it runs everything from scratch.
    #[tokio::test]
    async fn a_hybrid_request_repeating_a_prompt_restores_its_recurrent_state() {
        /// Marks the state after every forward with the number of tokens it
        /// has run, and records what each forward saw.
        struct Counting {
            seen: Vec<(Vec<u32>, usize)>,
        }
        impl SlotForward for Counting {
            fn forward(
                &mut self,
                tokens: &[u32],
                cache: &mut KVCache,
                recurrent: Option<&mut MambaCache>,
            ) -> Result<Array, Exception> {
                let recurrent = recurrent.expect("a hybrid slot has recurrent state");
                let entry = recurrent.get_mut(0).unwrap();
                let before = entry
                    .ssm_state
                    .as_ref()
                    .map_or(0, |s| s.item_f32() as usize);
                self.seen.push((tokens.to_vec(), before));
                entry.ssm_state = Some(Array::from_f32((before + tokens.len()) as f32));
                let (h, d) = {
                    let c = cache.config();
                    (c.num_kv_heads as i32, c.head_dim as i32)
                };
                let s = tokens.len() as i32;
                let kv = Array::zeros_f32(&[1, h, s, d]);
                cache.update_and_fetch(0, &kv, &kv)?;
                cache.update_and_fetch(1, &kv, &kv)?;
                Ok(Array::zeros_f32(&[1, s, 8]))
            }
        }

        let prefix_cache = Arc::new(Mutex::new(PrefixCache::new(8, 0)));
        let mut pump = ContinuousPump::new_with_prefix_cache(
            BatcherConfig::default(),
            cache_cfg(),
            None,
            Some(Arc::clone(&prefix_cache)),
        )
        .with_recurrent_state(&MambaCache::new(1));
        let mut stub = Counting { seen: Vec::new() };
        let mut run = |pump: &mut ContinuousPump, prompt: Vec<u32>| {
            let (_slot, mut rx) = pump
                .enqueue(prompt, params(1, vec![]), GenerationConfig::default(), 8)
                .unwrap();
            stub.seen.clear();
            while pump.tick(&mut stub).unwrap() == Tick::Ran {}
            if let Some(TokenEvent::Error(e)) = drain(&mut rx).first() {
                panic!("the request failed: {e}");
            }
            stub.seen.clone()
        };

        assert_eq!(run(&mut pump, vec![1, 2, 3]), vec![(vec![1, 2, 3], 0)]);
        // The whole of the first prompt again, and more: only the more runs,
        // from the 3 tokens of state the first left.
        assert_eq!(run(&mut pump, vec![1, 2, 3, 4, 5]), vec![(vec![4, 5], 3)]);
        // A prompt that leaves the first one half way runs from scratch.
        assert_eq!(
            run(&mut pump, vec![1, 2, 9, 9]),
            vec![(vec![1, 2, 9, 9], 0)]
        );
        pmetal_runtime::check_unobserved_error().expect("no bridge op failed");
    }

    #[tokio::test]
    async fn stop_token_short_circuits_generation() {
        let mut pump = ContinuousPump::new(BatcherConfig::default(), cache_cfg(), None);
        let mut next = HashMap::new();
        next.insert(1u32, 7u32); // first decode emits 7 (stop)
        let mut stub = Stub { vocab: 16, next };

        let (_s, mut rx) = pump
            .enqueue(
                vec![1, 2, 3],
                params(16, vec![7]),
                GenerationConfig::default(),
                16,
            )
            .unwrap();

        let mut tokens = Vec::new();
        let mut finish: Option<String> = None;
        for _ in 0..20 {
            let tick = pump.tick(&mut stub).unwrap();
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    TokenEvent::Token { id, .. } => tokens.push(id),
                    TokenEvent::Done { finish_reason, .. } => finish = Some(finish_reason),
                    TokenEvent::PromptLogprobs(_) => {}
                    TokenEvent::Error(e) => panic!("err: {e}"),
                }
            }
            if finish.is_some() || tick == Tick::Idle {
                break;
            }
        }
        // The stop token ends the request and is not part of the reply,
        // as on the single-request path, which breaks out of its decode
        // loop on it before emitting anything.
        assert_eq!(tokens, Vec::<u32>::new(), "stop token is not emitted");
        assert_eq!(finish.as_deref(), Some("stop"));
    }

    #[tokio::test]
    async fn two_slots_interleave_through_pump() {
        let mut pump = ContinuousPump::new(
            BatcherConfig {
                max_slots: 2,
                max_queue_depth: 16,
                ..BatcherConfig::default()
            },
            cache_cfg(),
            None,
        );
        let mut next = HashMap::new();
        next.insert(1u32, 10u32);
        next.insert(10u32, 11u32);
        next.insert(2u32, 20u32);
        next.insert(20u32, 21u32);
        let mut stub = Stub { vocab: 64, next };

        let (_a, mut rx_a) = pump
            .enqueue(vec![1], params(2, vec![]), GenerationConfig::default(), 16)
            .unwrap();
        let (_b, mut rx_b) = pump
            .enqueue(vec![2], params(2, vec![]), GenerationConfig::default(), 16)
            .unwrap();

        let mut a_tokens = Vec::new();
        let mut b_tokens = Vec::new();
        let mut a_done = false;
        let mut b_done = false;
        for _ in 0..40 {
            let tick = pump.tick(&mut stub).unwrap();
            while let Ok(ev) = rx_a.try_recv() {
                match ev {
                    TokenEvent::Token { id, .. } => a_tokens.push(id),
                    TokenEvent::Done { .. } => a_done = true,
                    TokenEvent::PromptLogprobs(_) => {}
                    TokenEvent::Error(e) => panic!("a err: {e}"),
                }
            }
            while let Ok(ev) = rx_b.try_recv() {
                match ev {
                    TokenEvent::Token { id, .. } => b_tokens.push(id),
                    TokenEvent::Done { .. } => b_done = true,
                    TokenEvent::PromptLogprobs(_) => {}
                    TokenEvent::Error(e) => panic!("b err: {e}"),
                }
            }
            if a_done && b_done {
                break;
            }
            if tick == Tick::Idle {
                break;
            }
        }

        assert_eq!(a_tokens, vec![10, 11]);
        assert_eq!(b_tokens, vec![20, 21]);
        assert!(a_done && b_done);
    }

    /// A client that hangs up mid-decode is noticed when its next token has
    /// nowhere to go; its slot is freed in the same tick, and the requests it
    /// shared the batch with go on unharmed. The retired slot used to be
    /// marked cancelled and then fed to the scheduler as a decoded token,
    /// which tripped its state assertion.
    #[tokio::test]
    async fn a_client_that_hangs_up_mid_decode_frees_its_slot() {
        let mut pump = ContinuousPump::new(
            BatcherConfig {
                max_slots: 2,
                ..BatcherConfig::default()
            },
            cache_cfg(),
            None,
        );
        let next: HashMap<u32, u32> = (1..40).map(|t| (t, t + 1)).collect();
        let mut stub = Stub { vocab: 64, next };
        let (_a, rx_a) = pump
            .enqueue(vec![1], params(12, vec![]), GenerationConfig::default(), 16)
            .unwrap();
        let (_b, mut rx_b) = pump
            .enqueue(
                vec![20],
                params(12, vec![]),
                GenerationConfig::default(),
                16,
            )
            .unwrap();
        for _ in 0..4 {
            pump.tick(&mut stub).unwrap();
        }
        assert_eq!(pump.active_slots(), 2);
        drop(rx_a);
        pump.tick(&mut stub).unwrap();
        assert_eq!(
            pump.active_slots(),
            1,
            "the hung-up request still holds a slot"
        );
        while pump.tick(&mut stub).unwrap() == Tick::Ran {}

        let tokens: Vec<u32> = drain(&mut rx_b)
            .iter()
            .filter_map(|ev| match ev {
                TokenEvent::Token { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(tokens, (21..33).collect::<Vec<u32>>());
    }

    /// A request that hangs up while it waits in the queue, or while its
    /// prompt prefills, is dropped without ever taking a row; cancelling a
    /// running one frees its row before `cancel` returns.
    #[tokio::test]
    async fn hung_up_and_cancelled_requests_free_what_they_hold_at_once() {
        let mut pump = ContinuousPump::new(
            BatcherConfig {
                max_slots: 1,
                ..BatcherConfig::default()
            },
            cache_cfg(),
            None,
        );
        let mut stub = Stub {
            vocab: 64,
            next: (1..40).map(|t| (t, t + 1)).collect(),
        };
        let (running, mut rx_running) = pump
            .enqueue(vec![1], params(30, vec![]), GenerationConfig::default(), 64)
            .unwrap();
        let (_queued, rx_queued) = pump
            .enqueue(vec![5], params(30, vec![]), GenerationConfig::default(), 64)
            .unwrap();
        let (_last, mut rx_last) = pump
            .enqueue(vec![9], params(3, vec![]), GenerationConfig::default(), 64)
            .unwrap();
        pump.tick(&mut stub).unwrap();
        assert_eq!((pump.active_slots(), pump.pending_depth()), (1, 2));

        drop(rx_queued);
        pump.tick(&mut stub).unwrap();
        assert_eq!(
            pump.pending_depth(),
            1,
            "the hung-up request left the queue"
        );

        assert!(pump.cancel(running));
        assert_eq!(pump.active_slots(), 0, "cancel frees the row at once");
        assert!(drain(&mut rx_running).len() < 30);

        while pump.tick(&mut stub).unwrap() == Tick::Ran {}
        let last: Vec<u32> = drain(&mut rx_last)
            .iter()
            .filter_map(|ev| match ev {
                TokenEvent::Token { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(last, vec![10, 11, 12], "the request behind them still ran");
    }

    /// A long prompt's chunks are interleaved with the decoding requests'
    /// steps: no stream waits out the whole prefill.
    #[tokio::test]
    async fn a_long_prompt_does_not_stall_decoding_requests() {
        struct Logging {
            inner: Stub,
            calls: Vec<usize>,
        }
        impl SlotForward for Logging {
            fn forward(
                &mut self,
                tokens: &[u32],
                cache: &mut KVCache,
                recurrent: Option<&mut MambaCache>,
            ) -> Result<Array, Exception> {
                self.calls.push(tokens.len());
                self.inner.forward(tokens, cache, recurrent)
            }
        }
        let mut pump = ContinuousPump::new(BatcherConfig::default(), cache_cfg(), None);
        let mut stub = Logging {
            inner: Stub {
                vocab: 64,
                next: (1..60).map(|t| (t, t + 1)).collect(),
            },
            calls: Vec::new(),
        };
        let (_a, mut rx_a) = pump
            .enqueue(vec![1], params(40, vec![]), GenerationConfig::default(), 64)
            .unwrap();
        pump.tick(&mut stub).unwrap(); // a's prefill, and its first token
        let long_prompt: Vec<u32> = (10..58).collect();
        let long_params = SlotParams {
            prefill_step_size: 16,
            ..params(2, vec![])
        };
        let (_b, _rx_b) = pump
            .enqueue(long_prompt, long_params, GenerationConfig::default(), 64)
            .unwrap();
        stub.calls.clear();
        // 48 tokens in chunks of 16: three ticks, each a decode step of `a`
        // (one token) and then a chunk.
        for _ in 0..3 {
            pump.tick(&mut stub).unwrap();
        }
        assert_eq!(stub.calls, vec![1, 16, 1, 16, 1, 16]);
        let a_tokens = drain(&mut rx_a)
            .iter()
            .filter(|ev| matches!(ev, TokenEvent::Token { .. }))
            .count();
        assert_eq!(a_tokens, 4, "a decoded through b's whole prefill");
    }

    #[tokio::test]
    async fn idle_tick_when_no_work() {
        let mut pump = ContinuousPump::new(BatcherConfig::default(), cache_cfg(), None);
        let mut stub = Stub {
            vocab: 4,
            next: HashMap::new(),
        };
        assert_eq!(pump.tick(&mut stub).unwrap(), Tick::Idle);
    }

    #[tokio::test]
    async fn cancel_before_prefill_drops_request() {
        struct Recording {
            inner: Stub,
            seen_tokens: Vec<u32>,
        }
        impl SlotForward for Recording {
            fn forward(
                &mut self,
                tokens: &[u32],
                cache: &mut KVCache,
                recurrent: Option<&mut MambaCache>,
            ) -> Result<Array, Exception> {
                self.seen_tokens.extend_from_slice(tokens);
                self.inner.forward(tokens, cache, recurrent)
            }
        }
        let mut pump = ContinuousPump::new(
            BatcherConfig {
                max_slots: 1,
                max_queue_depth: 16,
                ..BatcherConfig::default()
            },
            cache_cfg(),
            None,
        );
        let mut stub = Recording {
            inner: Stub {
                vocab: 8,
                next: HashMap::from([(1, 3), (3, 4)]),
            },
            seen_tokens: Vec::new(),
        };

        let (_a, mut rx_a) = pump
            .enqueue(vec![1], params(2, vec![]), GenerationConfig::default(), 8)
            .unwrap();
        let (b, mut rx_b) = pump
            .enqueue(vec![2], params(4, vec![]), GenerationConfig::default(), 8)
            .unwrap();
        assert_eq!(pump.pending_depth(), 2);
        assert!(pump.cancel(b));
        assert_eq!(pump.pending_depth(), 1);
        for _ in 0..4 {
            pump.tick(&mut stub).unwrap();
        }
        assert_eq!(pump.pending_depth(), 0);
        assert_eq!(pump.tick(&mut stub).unwrap(), Tick::Idle);
        assert!(
            !stub.seen_tokens.contains(&2),
            "cancelled request token should never reach forward: {:?}",
            stub.seen_tokens
        );
        let a_events = drain(&mut rx_a);
        assert!(
            a_events
                .iter()
                .any(|ev| matches!(ev, TokenEvent::Done { .. })),
            "un-cancelled request must complete"
        );
        assert!(drain(&mut rx_b).is_empty());
    }

    #[tokio::test]
    async fn logprobs_attached_when_requested() {
        let mut pump = ContinuousPump::new(BatcherConfig::default(), cache_cfg(), None);
        let mut next = HashMap::new();
        next.insert(1u32, 5u32);
        next.insert(5u32, 6u32);
        let mut stub = Stub { vocab: 16, next };

        let slot_params = SlotParams {
            max_new_tokens: 2,
            stop_tokens: vec![],
            stop_sequences: vec![],
            prefill_step_size: 64,
            logprobs_top_n: Some(3),
        };
        let (_s, mut rx) = pump
            .enqueue(vec![1], slot_params, GenerationConfig::default(), 16)
            .unwrap();

        let mut entries: Vec<(u32, Option<TokenLogprobEntry>)> = Vec::new();
        let mut done = false;
        for _ in 0..20 {
            let tick = pump.tick(&mut stub).unwrap();
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    TokenEvent::Token { id, logprob } => entries.push((id, logprob)),
                    TokenEvent::Done { .. } => done = true,
                    TokenEvent::PromptLogprobs(_) => {}
                    TokenEvent::Error(e) => panic!("err: {e}"),
                }
            }
            if done || tick == Tick::Idle {
                break;
            }
        }
        assert!(done, "stream must terminate");
        assert_eq!(entries.len(), 2);
        for (token, entry) in &entries {
            let e = entry.as_ref().expect("logprob requested → entry required");
            assert_eq!(e.token, *token);
            assert!(e.logprob <= 0.0, "log-softmax is non-positive");
            assert_eq!(e.top_logprobs.len(), 3);
            for (alt, _) in &e.top_logprobs {
                assert_ne!(*alt, *token, "alternatives exclude chosen token");
            }
        }
    }

    #[tokio::test]
    async fn penalties_suppress_repeated_token() {
        // Construct a stub whose argmax is always token 3 regardless of
        // input. Without a repetition penalty the pump would emit
        // `[3, 3, 3]`. With `repetition_penalty > 1`, the sampler's
        // post-penalty argmax should diverge after the first emit
        // because repeated tokens have been scaled down.
        struct BiasedStub {
            vocab: i32,
        }
        impl SlotForward for BiasedStub {
            fn forward(
                &mut self,
                tokens: &[u32],
                cache: &mut KVCache,
                _recurrent: Option<&mut MambaCache>,
            ) -> Result<Array, Exception> {
                let (h, d) = {
                    let c = cache.config();
                    (c.num_kv_heads as i32, c.head_dim as i32)
                };
                let s = tokens.len() as i32;
                let k = Array::zeros_f32(&[1, h, s, d]);
                let v = Array::zeros_f32(&[1, h, s, d]);
                cache.update_and_fetch(0, &k, &v)?;
                cache.update_and_fetch(1, &k, &v)?;
                // Last-position logits: 3 > 2 > 1 > 0, all positive so
                // a big repetition penalty can push repeated 3 below 2.
                let mut data = vec![0.0f32; (s * self.vocab) as usize];
                let last = ((s - 1) * self.vocab) as usize;
                data[last + 3] = 5.0;
                data[last + 2] = 4.0;
                data[last + 1] = 3.0;
                data[last] = 2.0;
                Ok(Array::from_f32_slice(&data, &[1, s, self.vocab]))
            }
        }

        let mut pump = ContinuousPump::new(BatcherConfig::default(), cache_cfg(), None);
        let mut stub = BiasedStub { vocab: 8 };

        let mut cfg = GenerationConfig::greedy(3);
        cfg.repetition_penalty = 5.0;
        let (_s, mut rx) = pump.enqueue(vec![3], params(3, vec![]), cfg, 16).unwrap();

        let mut tokens = Vec::new();
        let mut done = false;
        for _ in 0..20 {
            let tick = pump.tick(&mut stub).unwrap();
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    TokenEvent::Token { id, .. } => tokens.push(id),
                    TokenEvent::Done { .. } => done = true,
                    TokenEvent::PromptLogprobs(_) => {}
                    TokenEvent::Error(e) => panic!("err: {e}"),
                }
            }
            if done || tick == Tick::Idle {
                break;
            }
        }
        assert!(done);
        // Prompt contains `3`, so the first generated token already
        // sees `3` as a repeat and picks `2` instead.
        assert_eq!(
            tokens.first(),
            Some(&2u32),
            "repetition penalty should push the sampler away from 3"
        );
    }

    const HASHED_VOCAB: i32 = 24;

    /// Last-position logits that depend only on the token fed: fixed,
    /// pseudo-random values in [-3, 3), both signs, with tokens 0 to 3
    /// raised by 1, so greedy decoding without penalties soon cycles
    /// among those four and the penalties break the cycle.
    fn hashed_logits(token: u32) -> Vec<f32> {
        (0..HASHED_VOCAB as u64)
            .map(|v| {
                let draw = pmetal_runtime::decode::draw_bits(u64::from(token), v);
                let bias = if v < 4 { 1.0 } else { 0.0 };
                (draw >> 40) as f32 / (1u64 << 24) as f32 * 6.0 - 3.0 + bias
            })
            .collect()
    }

    struct HashedStub;

    impl SlotForward for HashedStub {
        fn forward(
            &mut self,
            tokens: &[u32],
            cache: &mut KVCache,
            _recurrent: Option<&mut MambaCache>,
        ) -> Result<Array, Exception> {
            let (h, d) = {
                let c = cache.config();
                (c.num_kv_heads as i32, c.head_dim as i32)
            };
            let s = tokens.len() as i32;
            let kv = Array::zeros_f32(&[1, h, s, d]);
            cache.update_and_fetch(0, &kv, &kv)?;
            cache.update_and_fetch(1, &kv, &kv)?;
            let mut data = vec![0.0f32; ((s - 1) * HASHED_VOCAB) as usize];
            data.extend(hashed_logits(*tokens.last().unwrap()));
            Ok(Array::from_f32_slice(&data, &[1, s, HASHED_VOCAB]))
        }

        fn forward_batched(
            &mut self,
            input_ids: &Array,
            active_indices: &[usize],
            cache: &mut pmetal_cache::kv_cache::FusedBatchKVCache,
        ) -> Result<Array, Exception> {
            let n = active_indices.len() as i32;
            let (h, d) = (
                cache.config().num_kv_heads as i32,
                cache.config().head_dim as i32,
            );
            let kv = Array::zeros_f32(&[n, h, 1, d]);
            for layer in 0..cache.config().num_layers {
                cache.update_and_fetch_batched(layer, active_indices, &kv, &kv)?;
            }
            let data: Vec<f32> = input_ids
                .as_slice::<i32>()
                .iter()
                .flat_map(|&token| hashed_logits(token as u32))
                .collect();
            Ok(Array::from_f32_slice(&data, &[n, 1, HASHED_VOCAB]))
        }
    }

    /// The single-request path's greedy tokens: a `DecodeSampler` over the
    /// prompt, one token at a time.
    fn single_request_tokens(prompt: &[u32], config: GenerationConfig, max: usize) -> Vec<u32> {
        let mut sampler = config.sampler(prompt);
        let mut history = prompt.to_vec();
        for _ in 0..max {
            let last = *history.last().unwrap();
            let logits = Array::from_f32_slice(&hashed_logits(last), &[1, HASHED_VOCAB]);
            let token = sampler.sample(&logits).item_u32();
            history.push(token);
        }
        history.split_off(prompt.len())
    }

    fn greedy_with(repetition: f32, frequency: f32, presence: f32) -> GenerationConfig {
        let mut config = GenerationConfig::greedy(64);
        config.repetition_penalty = repetition;
        config.frequency_penalty = frequency;
        config.presence_penalty = presence;
        config
    }

    /// Requests decoded together each keep their own penalties over their
    /// own prompt and output, through a request leaving the batch and
    /// another taking its row, and pick the tokens the single-request path
    /// picks for them alone.
    #[tokio::test]
    async fn batched_penalties_match_the_single_request_path() {
        penalties_match_the_single_request_path(false);
    }

    /// The same through the fused path: prefill on a slot's own cache, move
    /// into the shared one, decode with the others as one forward.
    #[tokio::test]
    async fn fused_batched_penalties_match_the_single_request_path() {
        penalties_match_the_single_request_path(true);
    }

    fn penalties_match_the_single_request_path(fused: bool) {
        let requests = [
            (vec![1u32, 2, 3, 4], greedy_with(1.3, 0.0, 0.0), 14usize),
            (vec![5, 6, 7], greedy_with(1.1, 0.8, 0.3), 8),
            (vec![8, 9, 8], greedy_with(0.7, 0.0, 0.6), 10),
        ];
        let mut pump = ContinuousPump::new(
            BatcherConfig {
                max_slots: 2,
                max_queue_depth: 16,
                ..BatcherConfig::default()
            },
            cache_cfg(),
            None,
        );
        if fused {
            pump.enable_fused_decode().unwrap();
            assert!(pump.decodes_fused());
        }
        let mut receivers: Vec<_> = requests
            .iter()
            .map(|(prompt, config, max)| {
                pump.enqueue(prompt.clone(), params(*max, vec![]), config.clone(), 64)
                    .unwrap()
                    .1
            })
            .collect();
        let mut ticks = 0;
        while pump.tick(&mut HashedStub).unwrap() == Tick::Ran {
            ticks += 1;
            assert!(ticks < 200, "the pump never went idle");
        }

        for (i, ((prompt, config, max), rx)) in requests.iter().zip(&mut receivers).enumerate() {
            let events = drain(rx);
            assert!(
                matches!(events.last(), Some(TokenEvent::Done { .. })),
                "request {i} finished"
            );
            let batched: Vec<u32> = events
                .iter()
                .filter_map(|ev| match ev {
                    TokenEvent::Token { id, .. } => Some(*id),
                    _ => None,
                })
                .collect();
            let single = single_request_tokens(prompt, config.clone(), *max);
            assert_eq!(batched, single, "request {i}: batched vs single-request");
            let unpenalized = single_request_tokens(prompt, GenerationConfig::greedy(64), *max);
            assert_ne!(
                batched, unpenalized,
                "request {i}: the penalties change nothing"
            );
        }
        pmetal_runtime::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn decode_error_isolation_keeps_healthy_sibling_alive() {
        struct FailOnceOnBatchStub {
            fail_token: u32,
        }
        impl SlotForward for FailOnceOnBatchStub {
            fn forward(
                &mut self,
                tokens: &[u32],
                _cache: &mut KVCache,
                _recurrent: Option<&mut MambaCache>,
            ) -> Result<Array, Exception> {
                if tokens == [self.fail_token] {
                    return Err(Exception::custom("simulated single-slot failure"));
                }
                let mut logits = vec![0.0f32; 8];
                logits[2] = 10.0;
                Ok(Array::from_f32_slice(&logits, &[1, 1, 8]))
            }
        }

        let cfg = BatcherConfig {
            max_slots: 2,
            ..BatcherConfig::default()
        };
        let kv = KVCacheConfig::new(1, 16, 1, 4);
        let mut pump = ContinuousPump::new(cfg, kv, None);
        let (_s_ok, mut rx_ok) = pump
            .enqueue(vec![1], params(3, vec![]), GenerationConfig::greedy(3), 16)
            .unwrap();
        let (_s_bad, mut rx_bad) = pump
            .enqueue(vec![7], params(3, vec![]), GenerationConfig::greedy(3), 16)
            .unwrap();
        let mut stub = FailOnceOnBatchStub { fail_token: 7 };
        // Tick 1: prefill s_ok (succeeds with token 2).
        pump.tick(&mut stub).unwrap();
        // Tick 2: decode s_ok + prefill s_bad (s_bad fails prefill, s_ok stays healthy).
        pump.tick(&mut stub).unwrap();
        while pump.tick(&mut stub).unwrap() == Tick::Ran {}

        let mut ok_done = false;
        let mut ok_tokens = 0;
        while let Ok(ev) = rx_ok.try_recv() {
            match ev {
                TokenEvent::Token { .. } => ok_tokens += 1,
                TokenEvent::Done { .. } => ok_done = true,
                TokenEvent::Error(e) => panic!("healthy sibling failed: {e}"),
                TokenEvent::PromptLogprobs(_) => {}
            }
        }
        assert!(ok_done, "healthy sibling must complete");
        assert!(ok_tokens >= 1);

        let mut bad_err = false;
        while let Ok(ev) = rx_bad.try_recv() {
            if matches!(ev, TokenEvent::Error(_)) {
                bad_err = true;
            }
        }
        assert!(bad_err, "failing slot must receive Error");
    }

    #[test]
    fn enable_fused_decode_accepts_quantized_and_turboquant_caches() {
        let base = KVCacheConfig::new(2, 512, 4, 64);
        for cfg in [
            base.clone(),
            base.clone().with_quantized(8, 32),
            base.clone().with_quantized(4, 32),
            base.clone().with_asymmetric_quantized(8, 4, 32),
            base.clone().with_turboquant(4, 4),
        ] {
            let mut pump = ContinuousPump::new(BatcherConfig::default(), cfg, None);
            pump.enable_fused_decode()
                .expect("supports_fused_batch cache must enable fused decode");
            assert!(pump.decodes_fused());
        }
        let sliding = base.with_sliding_window(64);
        let mut pump = ContinuousPump::new(BatcherConfig::default(), sliding, None);
        assert!(pump.enable_fused_decode().is_err());
        assert!(!pump.decodes_fused());
    }
}
