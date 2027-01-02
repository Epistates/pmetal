//! Per-slot caches and the decode step.
//!
//! This module bridges the pure-Rust [`crate::continuous_batch`]
//! scheduler and the MLX model forward pass. It owns:
//!
//! - A [`SlotIdxMap`] that tracks which `SlotId` lives in which batch row.
//! - A [`ContinuousEngineState`] that bundles the KV caches with a per-slot
//!   [`DecodeSampler`] so each slot has its own temperature / top-p settings
//!   and its own penalty history on the GPU.
//! - A [`SlotForward`] trait that decouples the driver from `DynamicModel`
//!   so unit tests can stub the forward pass.
//! - Drivers [`drive_prefill_step`], [`drive_decode_step`] and
//!   [`drive_fused_decode_step`] that the pump calls with the instructions
//!   produced by [`crate::continuous_batch::ContinuousBatcher::next_step`].
//!
//! # Two decode paths
//!
//! A request prefills on its own [`KVCache`], one chunk at a time. What
//! happens after that depends on the model:
//!
//! - **Fused.** For a model with a fused `[N, 1]` forward and a plain dense
//!   cache ([`DynamicModel::supports_fused_batched`]), the finished prefill is
//!   copied into a row of a shared [`FusedBatchKVCache`]
//!   ([`ContinuousEngineState::promote`]) and the request's own cache is
//!   freed. A decode step is then **one** forward over every decoding
//!   request, reading the weights once however many there are
//!   ([`drive_fused_decode_step`]).
//! - **Per slot.** Everything else (hybrid models with recurrent state,
//!   quantized, TurboQuant and sliding-window caches, architectures without a
//!   fused forward) decodes one forward per slot on the slot's own cache
//!   ([`drive_decode_step`]), the forwards queued back to back on the GPU
//!   before anything is read.
//!
//! Both sample the same way: each slot's sampler draws its token from its own
//! row of the logits, and the step reads the sampled tokens back in one go,
//! the only values to leave the GPU.
//!
//! [`DynamicModel::supports_fused_batched`]: pmetal_models::dispatcher::DynamicModel::supports_fused_batched

use crate::continuous_batch::SlotId;
use pmetal_cache::kv_cache::{BatchKVCache, FusedBatchKVCache, KVCache, KVCacheConfig, MambaCache};
use pmetal_cache::paged_prefix::{PagedLookupResult, PagedPrefixKey, PagedPrefixStore};
use pmetal_models::generation::GenerationConfig;
use pmetal_runtime::compat::multi_lora::{ActiveLoraBatch, with_lora_batch};
use pmetal_runtime::compat::{Array, Dtype, Exception, ops};
use pmetal_runtime::decode::DecodeSampler;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

fn batch_for_adapter_id(adapter_id: u32) -> ActiveLoraBatch {
    if adapter_id == 0 {
        ActiveLoraBatch::all_base(1)
    } else {
        ActiveLoraBatch::homogeneous(1, adapter_id)
    }
}

fn batch_for_adapter_ids(adapter_ids: &[u32]) -> ActiveLoraBatch {
    ActiveLoraBatch::new(
        adapter_ids
            .iter()
            .map(|&id| (id != 0).then_some(id))
            .collect(),
    )
}

/// Trait that the driver uses to invoke the model's forward pass.
///
/// Kept generic so unit tests can inject a stub without instantiating
/// a full `DynamicModel`. Real call sites pass a closure wrapping
/// `DynamicModel::forward_with_hybrid_cache`.
pub trait SlotForward {
    /// Forward `tokens` (shape `[1, tokens.len()]`) through the model,
    /// extending `cache` with the produced K/V pairs and, for a hybrid
    /// model, advancing the slot's `recurrent` (Mamba / gated-delta-net)
    /// state. Returns the *lazy* logits tensor, whose last position is the one
    /// sampled from (`[1, 1, vocab]` from `forward_with_hybrid_cache_last`, so
    /// the head runs on that position alone) — the driver batches
    /// `async_eval` across all slots so the caller doesn't pay a host sync
    /// per slot.
    fn forward(
        &mut self,
        tokens: &[u32],
        cache: &mut KVCache,
        recurrent: Option<&mut MambaCache>,
    ) -> Result<Array, Exception>;

    /// Decode a group of hybrid rows in a single model call. The caller
    /// selects this path only for models that implement it.
    fn forward_hybrid_batch(
        &mut self,
        _input_ids: &Array,
        _indices: &[usize],
        _kv: &mut BatchKVCache,
        _states: &mut [MambaCache],
    ) -> Result<Array, Exception> {
        Err(Exception::custom("no grouped hybrid decode implementation"))
    }

    /// One fused `[N_active, 1]` decode forward over every active slot,
    /// writing into the shared [`FusedBatchKVCache`]. `input_ids` is the
    /// `[N_active, 1]` int32 token ids and `active_indices` their rows in the
    /// cache; the logits are `[N_active, 1, vocab]`.
    ///
    /// Called only for a pump built with
    /// [`enable_fused_decode`](crate::continuous_pump::ContinuousPump::enable_fused_decode),
    /// which the engine does for models that support it.
    fn forward_batched(
        &mut self,
        _input_ids: &Array,
        _active_indices: &[usize],
        _cache: &mut FusedBatchKVCache,
    ) -> Result<Array, Exception> {
        Err(Exception::custom(
            "this forward has no fused batched decode path",
        ))
    }

    /// Multi-row speculative verification across one or more batch lanes.
    ///
    /// Each entry in `proposals` carries `(batch_idx, tokens)` where `tokens`
    /// is `[last_accepted_token, draft_0, ..., draft_{k-1}]`. Returns one
    /// `[tokens.len(), vocab]` logits array per lane (in the same order).
    ///
    /// Default implementation runs `forward` per lane against its own slot
    /// cache so models and unit-test stubs get multi-lane speculative
    /// verification + independent per-lane rollback out of the box.
    fn forward_verify_batch(
        &mut self,
        proposals: &[(usize, Vec<u32>)],
        caches: &mut BatchKVCache,
        recurrent: Option<&mut [MambaCache]>,
    ) -> Result<Vec<Array>, Exception> {
        let mut out = Vec::with_capacity(proposals.len());
        match recurrent {
            Some(states) => {
                for (idx, tokens) in proposals {
                    let cache = caches.get_mut(*idx).ok_or_else(|| {
                        Exception::custom(format!("verify_batch: missing cache row {idx}"))
                    })?;
                    let mc = states.get_mut(*idx).ok_or_else(|| {
                        Exception::custom(format!("verify_batch: missing recurrent row {idx}"))
                    })?;
                    let logits = self.forward(tokens, cache, Some(mc))?;
                    let shape = logits.shape();
                    let rows = if shape.len() == 3 {
                        logits.squeeze_axes(&[0])
                    } else {
                        logits
                    };
                    out.push(rows);
                }
            }
            None => {
                for (idx, tokens) in proposals {
                    let cache = caches.get_mut(*idx).ok_or_else(|| {
                        Exception::custom(format!("verify_batch: missing cache row {idx}"))
                    })?;
                    let logits = self.forward(tokens, cache, None)?;
                    let shape = logits.shape();
                    let rows = if shape.len() == 3 {
                        logits.squeeze_axes(&[0])
                    } else {
                        logits
                    };
                    out.push(rows);
                }
            }
        }
        Ok(out)
    }
}

impl<F> SlotForward for F
where
    F: FnMut(&[u32], &mut KVCache, Option<&mut MambaCache>) -> Result<Array, Exception>,
{
    fn forward(
        &mut self,
        tokens: &[u32],
        cache: &mut KVCache,
        recurrent: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        self(tokens, cache, recurrent)
    }
}

/// Bidirectional `SlotId ↔ batch_idx` map.
///
/// The batched KV cache indexes slots by compact integer positions
/// (`batch_idx ∈ [0, max_slots)`), while the scheduler identifies them
/// by opaque `SlotId`s. This map owns the allocation of batch rows,
/// re-using freed rows for new slots to keep the cache compact.
#[derive(Debug, Default)]
pub struct SlotIdxMap {
    by_slot: HashMap<SlotId, usize>,
    by_idx: Vec<Option<SlotId>>,
}

impl SlotIdxMap {
    /// Create a map sized for `capacity` batch rows, all initially free.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            by_slot: HashMap::with_capacity(capacity),
            by_idx: vec![None; capacity],
        }
    }

    /// Return `Some(existing_idx)` if `slot` is already mapped, else
    /// allocate the lowest-numbered free row and return its index.
    /// Returns `None` when every row is occupied.
    pub fn allocate(&mut self, slot: SlotId) -> Option<usize> {
        if let Some(&idx) = self.by_slot.get(&slot) {
            return Some(idx);
        }
        let free = self.by_idx.iter().position(|s| s.is_none())?;
        self.by_idx[free] = Some(slot);
        self.by_slot.insert(slot, free);
        Some(free)
    }

    /// Look up the batch row for a slot, if allocated.
    pub fn get(&self, slot: SlotId) -> Option<usize> {
        self.by_slot.get(&slot).copied()
    }

    /// Free the row held by `slot`, returning its index so the caller
    /// can reset the underlying cache entry.
    pub fn release(&mut self, slot: SlotId) -> Option<usize> {
        let idx = self.by_slot.remove(&slot)?;
        self.by_idx[idx] = None;
        Some(idx)
    }

    /// Number of allocated rows.
    pub fn len(&self) -> usize {
        self.by_slot.len()
    }

    /// Whether any rows are allocated.
    pub fn is_empty(&self) -> bool {
        self.by_slot.is_empty()
    }

    /// Iterate `(SlotId, batch_idx)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (SlotId, usize)> + '_ {
        self.by_slot.iter().map(|(&s, &i)| (s, i))
    }
}

/// Continuous-batch engine state.
///
/// Holds the per-slot KV caches, per-slot samplers and penalties, and
/// slot→idx map. Samplers are stored as `Option` so rows can sit
/// "allocated but empty" briefly between release and the next allocate.
pub struct ContinuousEngineState {
    caches: BatchKVCache,
    /// Per-row recurrent (Mamba / gated-delta-net) state for a hybrid
    /// model, `None` for a pure-attention one. Reset when a row is freed,
    /// like its KV cache, so the next request starts from nothing.
    recurrent: Option<Vec<MambaCache>>,
    /// The shared KV cache the decoding slots live in when the model
    /// decodes fused. A slot prefills on its own cache in `caches` and moves
    /// here when its prefill ends; `None` when every slot decodes on its own.
    fused_cache: Option<FusedBatchKVCache>,
    /// Each slot's sampler: its penalties hold the slot's prompt and every
    /// token sampled for it on the GPU, so a slot's history lives with its
    /// row from admission to retirement and no other slot reads it.
    samplers: Vec<Option<DecodeSampler>>,
    /// Optional per-slot multimodal SHA-256 media digest for prefix-cache keying.
    media_digests: Vec<Option<[u8; 32]>>,
    /// Per-slot active multi-LoRA adapter id (`0` = base model).
    adapter_ids: Vec<u32>,
    /// Optional unified block-paged RAM/SSD prefix store shared across slots.
    paged_prefix: Option<Arc<Mutex<PagedPrefixStore>>>,
    /// Namespace isolating paged prefix blocks across models/adapters/precisions.
    paged_namespace: String,
    map: SlotIdxMap,
}

impl ContinuousEngineState {
    /// Create engine state for `max_slots` concurrent slots, each with
    /// an empty KV cache configured by `cache_config`.
    pub fn new(max_slots: usize, cache_config: KVCacheConfig) -> Self {
        let caches = BatchKVCache::new(max_slots, cache_config);
        let samplers = (0..max_slots).map(|_| None).collect();
        let media_digests = vec![None; max_slots];
        let adapter_ids = vec![0; max_slots];
        let map = SlotIdxMap::with_capacity(max_slots);
        Self {
            caches,
            recurrent: None,
            fused_cache: None,
            samplers,
            media_digests,
            adapter_ids,
            paged_prefix: None,
            paged_namespace: String::new(),
            map,
        }
    }

    /// Attach a shared block-paged RAM/SSD prefix store under `namespace`.
    pub fn with_paged_prefix(
        mut self,
        store: Arc<Mutex<PagedPrefixStore>>,
        namespace: impl Into<String>,
    ) -> Self {
        self.paged_prefix = Some(store);
        self.paged_namespace = namespace.into();
        self
    }

    /// Update or clear the shared block-paged prefix store and its namespace.
    pub fn set_paged_prefix(
        &mut self,
        store: Option<Arc<Mutex<PagedPrefixStore>>>,
        namespace: impl Into<String>,
    ) {
        self.paged_prefix = store;
        self.paged_namespace = namespace.into();
    }

    /// Borrow the attached block-paged prefix store, if configured.
    pub fn paged_prefix(&self) -> Option<&Arc<Mutex<PagedPrefixStore>>> {
        self.paged_prefix.as_ref()
    }

    /// Record or clear an optional multimodal SHA-256 `media_digest` for `slot`.
    pub fn set_slot_media_digest(&mut self, slot: SlotId, digest: Option<[u8; 32]>) -> bool {
        let Some(idx) = self.map.get(slot) else {
            return false;
        };
        self.media_digests[idx] = digest;
        true
    }

    /// Read the multimodal SHA-256 `media_digest` associated with `slot`, if any.
    pub fn slot_media_digest(&self, slot: SlotId) -> Option<[u8; 32]> {
        let idx = self.map.get(slot)?;
        self.media_digests.get(idx).copied().flatten()
    }

    /// Record the active multi-LoRA `adapter_id` (`0` = base model) for `slot`.
    pub fn set_slot_adapter_id(&mut self, slot: SlotId, adapter_id: u32) -> bool {
        let Some(idx) = self.map.get(slot) else {
            return false;
        };
        self.adapter_ids[idx] = adapter_id;
        true
    }

    /// Read the active multi-LoRA `adapter_id` (`0` = base model) for `slot`.
    pub fn slot_adapter_id(&self, slot: SlotId) -> u32 {
        self.map
            .get(slot)
            .and_then(|idx| self.adapter_ids.get(idx).copied())
            .unwrap_or(0)
    }

    /// Look up and install the longest matching block-paged prefix for `slot`,
    /// propagating `cache_salt` and optional `media_digest`.
    ///
    /// On hit, installs the reassembled [`KVCache`] directly into `slot` and
    /// returns `Ok(Some(result))` with `matched_tokens`, `ram_blocks`, and
    /// `ssd_promoted_blocks` populated (`kv_cache` is moved into the slot).
    /// Returns `Ok(None)` on miss, when no paged store is attached, or for
    /// hybrid recurrent models.
    pub fn restore_paged_prefix(
        &mut self,
        slot: SlotId,
        tokens: &[u32],
        cache_salt: Option<&[u8]>,
        media_digest: Option<[u8; 32]>,
    ) -> Result<Option<PagedLookupResult>, Exception> {
        let _ = self.set_slot_media_digest(slot, media_digest);
        if self.has_recurrent_state() {
            return Ok(None);
        }
        let Some(store_arc) = self.paged_prefix.as_ref().cloned() else {
            return Ok(None);
        };
        let key = PagedPrefixKey {
            namespace: &self.paged_namespace,
            cache_salt,
            media_digest,
            tokens,
        };
        let mut res = {
            let mut store = store_arc
                .lock()
                .map_err(|_| Exception::custom("paged prefix store lock poisoned"))?;
            store.lookup_prefix_blocks(&key)?
        };
        if res.matched_tokens == 0 {
            return Ok(None);
        }
        if let Some(restored) = res.kv_cache.take() {
            self.replace_cache(slot, restored)?;
            return Ok(Some(res));
        }
        Ok(None)
    }

    /// Save `slot`'s populated KV cache blocks into the attached block-paged
    /// store using the slot's recorded `media_digest`.
    pub fn save_paged_prefix(
        &mut self,
        slot: SlotId,
        tokens: &[u32],
        cache_salt: Option<&[u8]>,
    ) -> Result<usize, Exception> {
        let media_digest = self.slot_media_digest(slot);
        self.save_paged_prefix_with_media(slot, tokens, cache_salt, media_digest)
    }

    /// Save `slot`'s populated KV cache blocks into the attached block-paged
    /// store with an explicit `media_digest`.
    pub fn save_paged_prefix_with_media(
        &mut self,
        slot: SlotId,
        tokens: &[u32],
        cache_salt: Option<&[u8]>,
        media_digest: Option<[u8; 32]>,
    ) -> Result<usize, Exception> {
        if self.has_recurrent_state() {
            return Ok(0);
        }
        let Some(store_arc) = self.paged_prefix.as_ref().cloned() else {
            return Ok(0);
        };
        let namespace = self.paged_namespace.clone();
        let Some(cache) = self.cache_for(slot) else {
            return Ok(0);
        };
        cache.eval();
        let key = PagedPrefixKey {
            namespace: &namespace,
            cache_salt,
            media_digest,
            tokens,
        };
        let mut store = store_arc
            .lock()
            .map_err(|_| Exception::custom("paged prefix store lock poisoned"))?;
        store.insert_prefix_blocks(&key, cache)
    }

    /// Give every row its own recurrent state for a hybrid model, each a
    /// copy of the empty `template` (the model's `create_mamba_cache()`).
    pub fn with_recurrent_state(mut self, template: &MambaCache) -> Self {
        self.recurrent = Some((0..self.capacity()).map(|_| template.clone()).collect());
        self
    }

    /// Whether rows carry recurrent state (the model is hybrid).
    pub fn has_recurrent_state(&self) -> bool {
        self.recurrent.is_some()
    }

    /// Number of layers in each slot's recurrent state, or `None` when not hybrid.
    pub fn recurrent_num_layers(&self) -> Option<usize> {
        self.recurrent
            .as_ref()
            .and_then(|v| v.first())
            .map(MambaCache::num_layers)
    }

    /// Decode the slots that have finished prefilling together, as one fused
    /// forward over a shared [`FusedBatchKVCache`] (see the module docs).
    ///
    /// # Errors
    /// For a hybrid model: the fused forward carries no recurrent state.
    pub fn enable_fused_cache(&mut self, fused: FusedBatchKVCache) -> Result<(), Exception> {
        if self.recurrent.is_some() {
            return Err(Exception::custom(
                "fused decode carries no recurrent state; hybrid models decode per slot",
            ));
        }
        self.fused_cache = Some(fused);
        Ok(())
    }

    /// Whether the decoding slots share a fused KV cache.
    pub fn has_fused_cache(&self) -> bool {
        self.fused_cache.is_some()
    }

    /// The fused cache, if there is one.
    pub fn fused_cache(&self) -> Option<&FusedBatchKVCache> {
        self.fused_cache.as_ref()
    }

    /// Total number of rows (active + free).
    pub fn capacity(&self) -> usize {
        self.caches.batch_size()
    }

    /// Number of active slots.
    pub fn active(&self) -> usize {
        self.map.len()
    }

    /// Assign a slot to a free batch row, attaching the sampler of a
    /// generation under `config` from `prompt` (the whole prompt, including
    /// any part restored from a prefix cache).
    ///
    /// Returns the allocated `batch_idx`, or an error if all rows are
    /// in use. Callers must check [`Self::active`] or
    /// [`crate::continuous_batch::BatcherConfig::max_slots`] before
    /// enqueueing to the scheduler; hitting this error indicates a
    /// bookkeeping bug.
    pub fn admit(
        &mut self,
        slot: SlotId,
        config: &GenerationConfig,
        prompt: &[u32],
    ) -> Result<usize, Exception> {
        self.admit_sampler(slot, config.sampler(prompt))
    }

    /// [`admit`](Self::admit) with the slot's sampler already built, for a
    /// request whose sampler carries more than its configuration makes (a
    /// grammar's logits processor).
    pub fn admit_sampler(
        &mut self,
        slot: SlotId,
        sampler: DecodeSampler,
    ) -> Result<usize, Exception> {
        let idx = self.map.allocate(slot).ok_or_else(|| {
            Exception::custom(format!(
                "ContinuousEngineState::admit: no free batch row for {:?} (capacity {})",
                slot,
                self.capacity()
            ))
        })?;
        self.samplers[idx] = Some(sampler);
        if let Some(fused) = self.fused_cache.as_mut() {
            fused.release(idx);
        }
        Ok(idx)
    }

    /// Move a slot whose prefill has ended into the fused cache, where it
    /// decodes with the others, and free the cache it prefilled on. Does
    /// nothing when decode is per slot.
    pub fn promote(&mut self, slot: SlotId) -> Result<(), Exception> {
        let Some(fused) = self.fused_cache.as_mut() else {
            return Ok(());
        };
        let idx = self
            .map
            .get(slot)
            .ok_or_else(|| Exception::custom(format!("promote: slot {slot:?} not admitted")))?;
        let own = self
            .caches
            .get_mut(idx)
            .ok_or_else(|| Exception::custom(format!("promote: no cache for slot {slot:?}")))?;
        fused.load_slot(idx, own)?;
        self.caches.reset_indices(&[idx]);
        Ok(())
    }

    /// Release a slot's row, resetting the cache entry so the next
    /// admit starts with a clean state.
    pub fn retire(&mut self, slot: SlotId) {
        if let Some(idx) = self.map.release(slot) {
            self.samplers[idx] = None;
            self.media_digests[idx] = None;
            self.adapter_ids[idx] = 0;
            self.caches.reset_indices(&[idx]);
            if let Some(recurrent) = self.recurrent.as_mut() {
                recurrent[idx].reset();
            }
            if let Some(fused) = self.fused_cache.as_mut() {
                fused.release(idx);
                // Nothing in flight: hold no K/V.
                if self.map.is_empty() {
                    fused.release_if_idle();
                }
            }
        }
    }

    /// Look up the batch row for a slot.
    pub fn batch_idx(&self, slot: SlotId) -> Option<usize> {
        self.map.get(slot)
    }

    /// Borrow the per-slot KV cache mutably.
    pub fn cache_for(&mut self, slot: SlotId) -> Option<&mut KVCache> {
        let idx = self.map.get(slot)?;
        self.caches.get_mut(idx)
    }

    /// Borrow the slot's KV cache and, for a hybrid model, its recurrent
    /// state: everything a forward for that slot reads and advances.
    pub fn slot_caches(&mut self, slot: SlotId) -> Option<(&mut KVCache, Option<&mut MambaCache>)> {
        let idx = self.map.get(slot)?;
        let cache = self.caches.get_mut(idx)?;
        let recurrent = match self.recurrent.as_mut() {
            Some(rows) => Some(rows.get_mut(idx)?),
            None => None,
        };
        Some((cache, recurrent))
    }

    /// The slot's recurrent state, for a hybrid model.
    pub fn recurrent_for(&self, slot: SlotId) -> Option<&MambaCache> {
        let idx = self.map.get(slot)?;
        self.recurrent.as_ref()?.get(idx)
    }

    /// Replace a slot's recurrent state with the state a prefix left.
    pub fn replace_recurrent(&mut self, slot: SlotId, state: MambaCache) -> Result<(), Exception> {
        let idx = self.map.get(slot).ok_or_else(|| {
            Exception::custom(format!(
                "replace recurrent state: slot {slot:?} not admitted"
            ))
        })?;
        let rows = self
            .recurrent
            .as_mut()
            .ok_or_else(|| Exception::custom("replace recurrent state: the model carries none"))?;
        rows[idx] = state;
        Ok(())
    }

    /// Replace a slot's KV cache with a forked prefix cache.
    pub fn replace_cache(&mut self, slot: SlotId, cache: KVCache) -> Result<(), Exception> {
        let idx = self.map.get(slot).ok_or_else(|| {
            Exception::custom(format!("replace cache: slot {slot:?} not admitted"))
        })?;
        self.caches.replace(idx, cache)
    }

    /// Atomically materialize and GPU-blit-clone `src`'s live KV cache (and
    /// hybrid recurrent GDN/Mamba state, if present) WITHOUT mutating `src`.
    ///
    /// Enforces atomic-before-mutate discipline so any failure leaves both
    /// source and destination untouched.
    pub fn clone_slot_state(
        &mut self,
        src: SlotId,
    ) -> Result<(KVCache, Option<MambaCache>), Exception> {
        let idx = self.map.get(src).ok_or_else(|| {
            Exception::custom(format!("clone_slot_state: slot {src:?} not admitted"))
        })?;
        let kv = self.caches.get_mut(idx).ok_or_else(|| {
            Exception::custom(format!("clone_slot_state: missing KV cache for {src:?}"))
        })?;
        kv.eval();
        let cloned_kv = kv.fork();
        let cloned_mamba = match self.recurrent.as_ref() {
            Some(rows) => {
                let mc = rows.get(idx).ok_or_else(|| {
                    Exception::custom(format!(
                        "clone_slot_state: missing recurrent state for {src:?}"
                    ))
                })?;
                mc.eval();
                Some(mc.clone())
            }
            None => None,
        };
        Ok((cloned_kv, cloned_mamba))
    }

    /// Blit-clone `src`'s live warm KV/GDN state directly into an already
    /// admitted destination slot `dst`, returning the cloned token prefix length.
    pub fn blit_clone_slot_into(&mut self, src: SlotId, dst: SlotId) -> Result<usize, Exception> {
        let (cloned_kv, cloned_mamba) = self.clone_slot_state(src)?;
        let prefix_len = cloned_kv.seq_len();
        self.replace_cache(dst, cloned_kv)?;
        if let Some(mc) = cloned_mamba {
            self.replace_recurrent(dst, mc)?;
        }
        Ok(prefix_len)
    }

    /// Feed a previously generated token into `slot`'s sampler history during
    /// schedule-exact `decode_replay` so penalties and grammar processors match
    /// an uninterrupted run.
    pub fn commit_replay_token(&mut self, slot: SlotId, token: u32) -> Result<(), Exception> {
        let sampler = self
            .map
            .get(slot)
            .and_then(|idx| self.samplers.get_mut(idx))
            .and_then(Option::as_mut)
            .ok_or_else(|| {
                Exception::custom(format!("commit_replay_token: slot {slot:?} has no sampler"))
            })?;
        sampler.commit(&[token]);
        Ok(())
    }

    /// Roll back `trim_tokens` rejected speculative tokens on `slot`'s KV cache
    /// without affecting sibling lanes. Returns the actual token count trimmed.
    pub fn rollback_slot(&mut self, slot: SlotId, trim_tokens: usize) -> Result<usize, Exception> {
        if trim_tokens == 0 {
            return Ok(0);
        }
        let idx = self.map.get(slot).ok_or_else(|| {
            Exception::custom(format!("rollback_slot: slot {slot:?} not admitted"))
        })?;
        let cache = self.caches.get_mut(idx).ok_or_else(|| {
            Exception::custom(format!("rollback_slot: missing cache for slot {slot:?}"))
        })?;
        Ok(cache.rollback(trim_tokens))
    }

    /// Sample `slot`'s next token from its `[1, vocab]` last-position
    /// logits with the slot's sampler, after its repetition / frequency /
    /// presence penalties, and take the token into those penalties. The
    /// token stays lazy; the slot's next sample is penalized for it whether
    /// or not the host has read it.
    pub fn sample(&mut self, slot: SlotId, logits: &Array) -> Result<Array, Exception> {
        let sampler = self
            .map
            .get(slot)
            .and_then(|idx| self.samplers.get_mut(idx))
            .and_then(Option::as_mut)
            .ok_or_else(|| Exception::custom(format!("sample: slot {slot:?} has no sampler")))?;
        Ok(sampler.sample(logits))
    }

    /// Sample one token for each of `slots` from the matching row of
    /// `logits` (`[N, vocab]`): `[N]` uint32, lazy.
    ///
    /// Each slot's token is what its own sampler draws from its own row, so a
    /// request's tokens do not depend on who shares its step. Slots that
    /// decode by plain argmax (temperature 0, no penalty, bias or processor)
    /// take it together in one op over the whole block; the others go
    /// through their samplers a row at a time.
    pub fn sample_rows(&mut self, slots: &[SlotId], logits: &Array) -> Result<Array, Exception> {
        let rows = slots.len();
        let vocab = logits.dim(-1);
        let mut indices = Vec::with_capacity(rows);
        for &slot in slots {
            indices.push(self.map.get(slot).ok_or_else(|| {
                Exception::custom(format!("sample: slot {slot:?} has no sampler"))
            })?);
        }
        let plain: Vec<bool> = indices
            .iter()
            .map(|&i| {
                self.samplers[i]
                    .as_ref()
                    .is_some_and(DecodeSampler::is_plain_argmax)
            })
            .collect();
        let uint32 = Dtype::Uint32.as_i32();
        if plain.iter().all(|&p| p) {
            return Ok(logits.argmax(-1).as_dtype(uint32));
        }
        let argmax = plain
            .iter()
            .any(|&p| p)
            .then(|| logits.argmax(-1).as_dtype(uint32));
        let mut drawn = Vec::with_capacity(rows);
        for (row, &idx) in indices.iter().enumerate() {
            let row_i = row as i32;
            drawn.push(match (&argmax, plain[row]) {
                (Some(argmax), true) => argmax.slice(&[row_i], &[row_i + 1]),
                _ => {
                    let sampler = self.samplers[idx].as_mut().ok_or_else(|| {
                        Exception::custom(format!("sample: slot {:?} has no sampler", slots[row]))
                    })?;
                    let one = logits.slice(&[row_i, 0], &[row_i + 1, vocab]);
                    sampler.sample(&one).reshape(&[1]).as_dtype(uint32)
                }
            });
        }
        let refs: Vec<&Array> = drawn.iter().collect();
        Ok(ops::concatenate_axis(&refs, 0))
    }
}

/// Outcome of a prefill step: `Some(last_position_logits)` on the final
/// chunk, `None` while there are more chunks to process.
///
/// Returned logits are already evaluated (not lazy), so the caller can
/// hand them straight to the slot's sampler.
pub fn drive_prefill_step<F: SlotForward>(
    forward: &mut F,
    state: &mut ContinuousEngineState,
    slot: SlotId,
    chunk: &[u32],
    final_chunk: bool,
) -> Result<Option<Array>, Exception> {
    let batch = batch_for_adapter_id(state.slot_adapter_id(slot));
    let (cache, recurrent) = state
        .slot_caches(slot)
        .ok_or_else(|| Exception::custom(format!("prefill: slot {slot:?} not admitted")))?;
    let logits = with_lora_batch(&batch, || forward.forward(chunk, cache, recurrent))?;

    if final_chunk {
        let last = extract_last_logits(&logits)?;
        Ok(Some(last))
    } else {
        // Non-final chunk: we don't need the logits at all, but we
        // must evaluate the forward to materialize the cache update.
        logits
            .try_eval()
            .map_err(|e| Exception::custom(e.to_string()))?;
        Ok(None)
    }
}

/// Per-slot decode step output.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SlotStepOutput {
    pub slot: SlotId,
    pub token: u32,
    /// The raw last-position logits the token was drawn from, `[1, vocab]`,
    /// lazy: read only by a slot that asked for log-probabilities.
    pub logits: Array,
}

/// An in-flight decode step whose sampled token tensor has been submitted to
/// the GPU via `ops::async_eval` so the host can overlap token delivery /
/// stop-sequence checking with GPU execution.
pub struct PendingDecodeBatch {
    pub slots: Vec<SlotId>,
    pub tokens: Array,
    pub logits: Array,
}

impl PendingDecodeBatch {
    /// Block until the GPU finishes computing `tokens` and unpack per-slot
    /// [`SlotStepOutput`] values in scheduler order.
    pub fn finish(self) -> Result<Vec<SlotStepOutput>, Exception> {
        let vocab = self.logits.dim(-1);
        self.tokens
            .try_eval()
            .map_err(|e| Exception::custom(e.to_string()))?;
        let drawn = self.tokens.as_slice::<u32>();
        Ok(self
            .slots
            .iter()
            .enumerate()
            .map(|(row, &slot)| SlotStepOutput {
                slot,
                token: drawn[row],
                logits: self
                    .logits
                    .slice(&[row as i32, 0], &[row as i32 + 1, vocab]),
            })
            .collect())
    }
}

/// Schedule sampling for `slots` on `logits` and start asynchronous GPU
/// evaluation without blocking the CPU.
fn sample_async(
    state: &mut ContinuousEngineState,
    slots: &[SlotId],
    logits: Array,
) -> Result<PendingDecodeBatch, Exception> {
    let tokens = state.sample_rows(slots, &logits)?;
    ops::async_eval([&tokens]);
    Ok(PendingDecodeBatch {
        slots: slots.to_vec(),
        tokens,
        logits,
    })
}

/// Sample every slot's token from `logits` (`[N, vocab]`, row `i` for
/// `slots[i]`), evaluate the tokens in one go and read them back in one.
fn sample_and_read(
    state: &mut ContinuousEngineState,
    slots: &[SlotId],
    logits: &Array,
) -> Result<Vec<SlotStepOutput>, Exception> {
    let vocab = logits.dim(-1);
    let tokens = state.sample_rows(slots, logits)?;
    // The step's one eval, and the only values to leave the GPU.
    tokens
        .try_eval()
        .map_err(|e| Exception::custom(e.to_string()))?;
    let drawn = tokens.as_slice::<u32>();
    Ok(slots
        .iter()
        .enumerate()
        .map(|(row, &slot)| SlotStepOutput {
            slot,
            token: drawn[row],
            logits: logits.slice(&[row as i32, 0], &[row as i32 + 1, vocab]),
        })
        .collect())
}

/// Async-pipelined variant of [`drive_decode_step`].
pub fn drive_decode_step_async<F: SlotForward>(
    forward: &mut F,
    state: &mut ContinuousEngineState,
    slots: &[(SlotId, u32)],
) -> Result<Option<PendingDecodeBatch>, Exception> {
    if slots.is_empty() {
        return Ok(None);
    }
    let mut rows: Vec<Array> = Vec::with_capacity(slots.len());
    for &(slot, token) in slots {
        let batch = batch_for_adapter_id(state.slot_adapter_id(slot));
        let (cache, recurrent) = state
            .slot_caches(slot)
            .ok_or_else(|| Exception::custom(format!("decode: slot {slot:?} not admitted")))?;
        let logits = with_lora_batch(&batch, || forward.forward(&[token], cache, recurrent))?;
        rows.push(extract_last_logits(&logits)?);
    }
    let refs: Vec<&Array> = rows.iter().collect();
    let logits = if refs.len() == 1 {
        rows.pop().expect("one row")
    } else {
        ops::concatenate_axis(&refs, 0)
    };
    let ids: Vec<SlotId> = slots.iter().map(|&(slot, _)| slot).collect();
    Ok(Some(sample_async(state, &ids, logits)?))
}

/// Run a decode step across the given `(slot, current_token)` pairs, one
/// forward per slot on the slot's own cache.
///
/// Each slot's repetition / frequency / presence penalties read the
/// history the slot keeps on the GPU since [admission](ContinuousEngineState::admit),
/// so nothing about it is uploaded per step, and a slot whose
/// `GenerationConfig` has no penalties pays nothing.
///
/// The driver:
/// 1. Schedules `forward` for each slot (one token per slot) without
///    evaluating — the returned logits are lazy tensors.
/// 2. Samples the next token for each slot via its own sampler and
///    penalties ([`ContinuousEngineState::sample_rows`]), which take the
///    token into the slot's history lazily.
/// 3. Evaluates the sampled tokens once and reads them back once.
///
/// All forwards run on the caller's current default stream.
pub fn drive_decode_step<F: SlotForward>(
    forward: &mut F,
    state: &mut ContinuousEngineState,
    slots: &[(SlotId, u32)],
) -> Result<Vec<SlotStepOutput>, Exception> {
    if slots.is_empty() {
        return Ok(Vec::new());
    }
    // Schedule the forwards, collecting each slot's lazy last-position
    // logits as one row.
    let mut rows: Vec<Array> = Vec::with_capacity(slots.len());
    for &(slot, token) in slots {
        let batch = batch_for_adapter_id(state.slot_adapter_id(slot));
        let (cache, recurrent) = state
            .slot_caches(slot)
            .ok_or_else(|| Exception::custom(format!("decode: slot {slot:?} not admitted")))?;
        let logits = with_lora_batch(&batch, || forward.forward(&[token], cache, recurrent))?;
        rows.push(extract_last_logits(&logits)?);
    }
    let refs: Vec<&Array> = rows.iter().collect();
    let logits = if refs.len() == 1 {
        rows.pop().expect("one row")
    } else {
        ops::concatenate_axis(&refs, 0)
    };
    let ids: Vec<SlotId> = slots.iter().map(|&(slot, _)| slot).collect();
    sample_and_read(state, &ids, &logits)
}

/// Preserve the scheduler order across gather, forward and per-row sampling.
pub(crate) fn drive_hybrid_step<F: SlotForward>(
    forward: &mut F,
    state: &mut ContinuousEngineState,
    slots: &[(SlotId, u32)],
) -> Result<Vec<SlotStepOutput>, Exception> {
    let mut rows = Vec::with_capacity(slots.len());
    let mut tokens = Vec::with_capacity(slots.len());
    let mut ids = Vec::with_capacity(slots.len());
    let mut adapter_ids = Vec::with_capacity(slots.len());
    for &(id, token) in slots {
        ids.push(id);
        tokens.push(token as i32);
        adapter_ids.push(state.slot_adapter_id(id));
        rows.push(
            state
                .batch_idx(id)
                .ok_or_else(|| Exception::custom("hybrid decode slot not admitted"))?,
        );
    }
    let input = Array::from_i32_slice_shaped(&tokens, &[slots.len() as i32, 1]);
    let states = state
        .recurrent
        .as_mut()
        .ok_or_else(|| Exception::custom("missing hybrid state"))?;
    let batch = batch_for_adapter_ids(&adapter_ids);
    let logits = with_lora_batch(&batch, || {
        forward.forward_hybrid_batch(&input, &rows, &mut state.caches, states)
    })?
    .squeeze_axes(&[1]);
    sample_and_read(state, &ids, &logits)
}

/// Async-pipelined variant of [`drive_hybrid_step`].
pub(crate) fn drive_hybrid_step_async<F: SlotForward>(
    forward: &mut F,
    state: &mut ContinuousEngineState,
    slots: &[(SlotId, u32)],
) -> Result<Option<PendingDecodeBatch>, Exception> {
    if slots.is_empty() {
        return Ok(None);
    }
    let mut rows = Vec::with_capacity(slots.len());
    let mut tokens = Vec::with_capacity(slots.len());
    let mut ids = Vec::with_capacity(slots.len());
    let mut adapter_ids = Vec::with_capacity(slots.len());
    for &(id, token) in slots {
        ids.push(id);
        tokens.push(token as i32);
        adapter_ids.push(state.slot_adapter_id(id));
        rows.push(
            state
                .batch_idx(id)
                .ok_or_else(|| Exception::custom("hybrid decode slot not admitted"))?,
        );
    }
    let input = Array::from_i32_slice_shaped(&tokens, &[slots.len() as i32, 1]);
    let states = state
        .recurrent
        .as_mut()
        .ok_or_else(|| Exception::custom("missing hybrid state"))?;
    let batch = batch_for_adapter_ids(&adapter_ids);
    let logits = with_lora_batch(&batch, || {
        forward.forward_hybrid_batch(&input, &rows, &mut state.caches, states)
    })?
    .squeeze_axes(&[1]);
    Ok(Some(sample_async(state, &ids, logits)?))
}

/// Fused variant of [`drive_decode_step`].
///
/// Runs **one** `[N_active, 1]` forward across every active slot against
/// the shared [`FusedBatchKVCache`] held by `state`, then samples per
/// slot (penalty-aware, logprob-capable via the raw last-position logits
/// returned alongside each sampled token).
///
/// Prerequisites:
/// - `state.has_fused_cache()` must be true, and each slot must have been
///   [promoted](ContinuousEngineState::promote) into it.
/// - The model powering `forward` must implement
///   [`SlotForward::forward_batched`].
///
/// The `slots` pair format mirrors [`drive_decode_step`] so the pump
/// can hand the same inputs to either path.
pub fn drive_fused_decode_step<F: SlotForward>(
    forward: &mut F,
    state: &mut ContinuousEngineState,
    slots: &[(SlotId, u32)],
) -> Result<Vec<SlotStepOutput>, Exception> {
    if slots.is_empty() {
        return Ok(Vec::new());
    }
    if state.has_recurrent_state() {
        return Err(Exception::custom(
            "fused decode carries no recurrent state; hybrid models decode per slot",
        ));
    }

    // Resolve batch indices in the same order the caller passed.
    let mut active_indices: Vec<usize> = Vec::with_capacity(slots.len());
    let mut input_tokens: Vec<i32> = Vec::with_capacity(slots.len());
    let mut adapter_ids: Vec<u32> = Vec::with_capacity(slots.len());
    for &(slot, token) in slots {
        let idx = state.batch_idx(slot).ok_or_else(|| {
            Exception::custom(format!("fused decode: slot {slot:?} not admitted"))
        })?;
        active_indices.push(idx);
        input_tokens.push(token as i32);
        adapter_ids.push(state.adapter_ids[idx]);
    }

    let n = slots.len() as i32;
    let input_ids = Array::from_i32_slice(&input_tokens).reshape(&[n, 1]);
    let fused = state.fused_cache.as_mut().ok_or_else(|| {
        Exception::custom("fused decode: ContinuousEngineState has no fused cache")
    })?;

    // [N, 1, vocab] -> one last-position row per slot, [N, vocab].
    let batch = batch_for_adapter_ids(&adapter_ids);
    let logits = with_lora_batch(&batch, || {
        forward.forward_batched(&input_ids, &active_indices, fused)
    })?
    .squeeze_axes(&[1]);
    let ids: Vec<SlotId> = slots.iter().map(|&(slot, _)| slot).collect();
    sample_and_read(state, &ids, &logits)
}

/// Async-pipelined variant of [`drive_fused_decode_step`].
pub fn drive_fused_decode_step_async<F: SlotForward>(
    forward: &mut F,
    state: &mut ContinuousEngineState,
    slots: &[(SlotId, u32)],
) -> Result<Option<PendingDecodeBatch>, Exception> {
    if slots.is_empty() {
        return Ok(None);
    }
    if state.has_recurrent_state() {
        return Err(Exception::custom(
            "fused decode carries no recurrent state; hybrid models decode per slot",
        ));
    }
    let mut active_indices: Vec<usize> = Vec::with_capacity(slots.len());
    let mut input_tokens: Vec<i32> = Vec::with_capacity(slots.len());
    let mut adapter_ids: Vec<u32> = Vec::with_capacity(slots.len());
    for &(slot, token) in slots {
        let idx = state.batch_idx(slot).ok_or_else(|| {
            Exception::custom(format!("fused decode: slot {slot:?} not admitted"))
        })?;
        active_indices.push(idx);
        input_tokens.push(token as i32);
        adapter_ids.push(state.adapter_ids[idx]);
    }
    let n = slots.len() as i32;
    let input_ids = Array::from_i32_slice(&input_tokens).reshape(&[n, 1]);
    let fused = state.fused_cache.as_mut().ok_or_else(|| {
        Exception::custom("fused decode: ContinuousEngineState has no fused cache")
    })?;
    let batch = batch_for_adapter_ids(&adapter_ids);
    let logits = with_lora_batch(&batch, || {
        forward.forward_batched(&input_ids, &active_indices, fused)
    })?
    .squeeze_axes(&[1]);
    let ids: Vec<SlotId> = slots.iter().map(|&(slot, _)| slot).collect();
    Ok(Some(sample_async(state, &ids, logits)?))
}

/// Extract the last-position logits from a `[B, S, V]` tensor as a
/// `[B, V]` slice.
pub(crate) fn extract_last_logits(logits: &Array) -> Result<Array, Exception> {
    let shape = logits.shape();
    if shape.len() < 2 {
        return Err(Exception::custom(format!(
            "extract_last_logits: expected rank >= 2, got shape {shape:?}"
        )));
    }
    let seq_axis = shape.len() - 2;
    let seq_len = shape[seq_axis];
    if seq_len <= 0 {
        return Err(Exception::custom(format!(
            "extract_last_logits: empty sequence axis in {shape:?}"
        )));
    }
    let idx = Array::from_i32_slice(&[seq_len - 1]);
    Ok(logits
        .take_axis(&idx, seq_axis as i32)
        .squeeze_axes(&[seq_axis as i32]))
}

/// Schedule-exact preemption resume (`decode_replay`):
/// feed each previously generated token as a strict single-token `[1, 1]`
/// decode forward, discarding the output logits while advancing the slot's KV
/// cache, recurrent GDN/Mamba state, and sampler penalty/grammar state.
///
/// Because every replayed token executes under the exact 1-token decode kernel
/// shape that originally produced it (never merged into a multi-token prefill
/// slice), continuation logits remain bit- and schedule-exact.
pub fn drive_decode_replay_step<F: SlotForward>(
    forward: &mut F,
    state: &mut ContinuousEngineState,
    replays: &[(SlotId, u32)],
) -> Result<Vec<(SlotId, u32)>, Exception> {
    if replays.is_empty() {
        return Ok(Vec::new());
    }
    let mut completed = Vec::with_capacity(replays.len());
    for &(slot, token) in replays {
        let batch = batch_for_adapter_id(state.slot_adapter_id(slot));
        let (cache, recurrent) = state.slot_caches(slot).ok_or_else(|| {
            Exception::custom(format!("decode_replay: slot {slot:?} not admitted"))
        })?;
        let logits = with_lora_batch(&batch, || forward.forward(&[token], cache, recurrent))?;
        // Materialize the single-token KV/recurrent update; discard the logits.
        logits
            .try_eval()
            .map_err(|e| Exception::custom(e.to_string()))?;
        state.commit_replay_token(slot, token)?;
        completed.push((slot, token));
    }
    Ok(completed)
}

/// Multi-row speculative verification proposal for one batch lane.
#[derive(Debug, Clone)]
pub struct SlotDraftProposal {
    /// Target slot being verified.
    pub slot: SlotId,
    /// Last accepted token (anchor at verification row 0).
    pub anchor_token: u32,
    /// Candidate draft tokens (`[draft_0, ..., draft_{k-1}]`).
    pub draft_tokens: Vec<u32>,
    /// Remaining request output headroom (`max_new_tokens - emitted`), clamping
    /// verified emissions so a speculative round never leaks past `max_new_tokens`.
    pub remaining_budget: Option<usize>,
    /// Nominal decode token grant for this tick (`None` = unconstrained).
    pub tick_grant: Option<usize>,
    /// Tokens a speculative round MAY commit past `tick_grant` (bounded by
    /// `remaining_budget`), preventing truncated/draft-less final rounds at
    /// batch tick boundaries (`overshoot`).
    pub overshoot: usize,
    /// Stop token IDs that terminate this lane immediately during verification.
    pub stop_tokens: Vec<u32>,
}

impl SlotDraftProposal {
    /// Construct a proposal with default unconstrained budget and zero overshoot.
    #[must_use]
    pub fn new(slot: SlotId, anchor_token: u32, draft_tokens: Vec<u32>) -> Self {
        Self {
            slot,
            anchor_token,
            draft_tokens,
            remaining_budget: None,
            tick_grant: None,
            overshoot: 0,
            stop_tokens: Vec::new(),
        }
    }

    /// Attach request headroom, tick grant, and speculative overshoot allowance.
    #[must_use]
    pub fn with_budget_and_overshoot(
        mut self,
        remaining_budget: usize,
        tick_grant: Option<usize>,
        overshoot: usize,
    ) -> Self {
        self.remaining_budget = Some(remaining_budget);
        self.tick_grant = tick_grant;
        self.overshoot = overshoot;
        self
    }

    /// Attach stop tokens so verification stops cleanly at stop boundaries.
    #[must_use]
    pub fn with_stop_tokens(mut self, stop_tokens: Vec<u32>) -> Self {
        self.stop_tokens = stop_tokens;
        self
    }

    /// Maximum number of verified tokens this round may emit.
    #[inline]
    #[must_use]
    pub fn effective_emit_limit(&self) -> usize {
        let grant_cap = self
            .tick_grant
            .map(|g| g.saturating_add(self.overshoot))
            .unwrap_or(usize::MAX);
        let budget_cap = self.remaining_budget.unwrap_or(usize::MAX);
        grant_cap.min(budget_cap)
    }
}

/// Per-lane outcome of [`drive_batched_spec_verify_step`] /
/// [`drive_batched_spec_verify_step_streaming`].
#[derive(Debug, Clone)]
pub struct SlotSpecVerifyOutcome {
    /// Target slot verified.
    pub slot: SlotId,
    /// Accepted draft tokens followed by the verified target bonus/correction token,
    /// strictly clamped to stop-token and `effective_emit_limit()` boundaries.
    pub emitted_tokens: Vec<u32>,
    /// Number of draft tokens proposed for this lane.
    pub drafted: usize,
    /// Number of draft tokens accepted by the target model.
    pub accepted: usize,
    /// Number of KV entries rolled back on this lane (rejected tail + overshoot trim).
    pub replayed: usize,
    /// Number of tokens delivered mid-tick via `on_partial_emit`.
    pub partial_emits: usize,
    /// Number of accepted/bonus tokens trimmed because the speculative round
    /// crossed a stop-token, tick-grant+overshoot, or `max_new_tokens` boundary.
    pub overshoot_trimmed: usize,
    /// Whether verification hit one of `proposal.stop_tokens` (stop token is
    /// NOT emitted in `emitted_tokens`).
    pub stopped_by_token: bool,
}

/// Verify speculative draft blocks across multiple batch lanes simultaneously,
/// rolling back only each lane's rejected KV tail independently.
pub fn drive_batched_spec_verify_step<F: SlotForward>(
    forward: &mut F,
    state: &mut ContinuousEngineState,
    proposals: &[SlotDraftProposal],
) -> Result<Vec<SlotSpecVerifyOutcome>, Exception> {
    drive_batched_spec_verify_step_streaming(forward, state, proposals, |_, _| true)
}

/// Mid-tick partial-emission variant of [`drive_batched_spec_verify_step`].
///
/// Invokes `on_partial_emit(slot, token)` immediately for EACH verified token
/// as soon as that token is accepted inside the tick — before subsequent lanes
/// or KV rollback finish — while enforcing stop-token and speculative
/// `overshoot` boundary clamping and exact per-lane KV rollback.
pub fn drive_batched_spec_verify_step_streaming<F: SlotForward>(
    forward: &mut F,
    state: &mut ContinuousEngineState,
    proposals: &[SlotDraftProposal],
    mut on_partial_emit: impl FnMut(SlotId, u32) -> bool,
) -> Result<Vec<SlotSpecVerifyOutcome>, Exception> {
    if proposals.is_empty() {
        return Ok(Vec::new());
    }
    let mut batch_inputs: Vec<(usize, Vec<u32>)> = Vec::with_capacity(proposals.len());
    let mut adapter_ids: Vec<u32> = Vec::with_capacity(proposals.len());
    for prop in proposals {
        let idx = state.batch_idx(prop.slot).ok_or_else(|| {
            Exception::custom(format!("spec verify: slot {:?} not admitted", prop.slot))
        })?;
        let mut seq = Vec::with_capacity(1 + prop.draft_tokens.len());
        seq.push(prop.anchor_token);
        seq.extend_from_slice(&prop.draft_tokens);
        batch_inputs.push((idx, seq));
        adapter_ids.push(state.adapter_ids[idx]);
    }
    let batch = batch_for_adapter_ids(&adapter_ids);
    let logits_per_lane = with_lora_batch(&batch, || {
        forward.forward_verify_batch(
            &batch_inputs,
            &mut state.caches,
            state.recurrent.as_deref_mut(),
        )
    })?;
    if logits_per_lane.len() != proposals.len() {
        return Err(Exception::custom(format!(
            "spec verify: expected {} logit tensors, got {}",
            proposals.len(),
            logits_per_lane.len()
        )));
    }

    let mut outcomes = Vec::with_capacity(proposals.len());
    for (prop, lane_logits) in proposals.iter().zip(logits_per_lane) {
        let preds = lane_logits.argmax(-1).as_dtype(Dtype::Uint32.as_i32());
        preds
            .try_eval()
            .map_err(|e| Exception::custom(e.to_string()))?;
        let target_ids = preds.as_slice::<u32>();
        let k = prop.draft_tokens.len();
        let expected_rows = k + 1;
        if target_ids.len() < expected_rows {
            return Err(Exception::custom(format!(
                "spec verify: lane {:?} expected >= {expected_rows} rows, got {}",
                prop.slot,
                target_ids.len()
            )));
        }

        let emit_limit = prop.effective_emit_limit();
        let mut accepted = 0usize;
        let mut raw_verified = Vec::with_capacity(k + 1);
        for (j, &draft_tok) in prop.draft_tokens.iter().enumerate() {
            let target_tok = target_ids[j];
            if target_tok == draft_tok {
                raw_verified.push(draft_tok);
                accepted += 1;
            } else {
                // First mismatch emits target's correction token; reject remainder.
                raw_verified.push(target_tok);
                break;
            }
        }
        if accepted == k {
            // All drafts accepted: append bonus token predicted after draft_{k-1}.
            raw_verified.push(target_ids[k]);
        }

        // Mid-tick partial emission + stop-token & overshoot boundary clamping.
        let mut emitted = Vec::with_capacity(raw_verified.len());
        let mut partial_emits = 0usize;
        let mut stopped_by_token = false;
        let mut overshoot_trimmed = 0usize;
        for (idx, &tok) in raw_verified.iter().enumerate() {
            if prop.stop_tokens.contains(&tok) {
                stopped_by_token = true;
                // Remaining verified tokens past stop are trimmed overshoot.
                overshoot_trimmed = raw_verified.len().saturating_sub(idx + 1);
                break;
            }
            if emitted.len() >= emit_limit {
                overshoot_trimmed = raw_verified.len().saturating_sub(idx);
                break;
            }
            emitted.push(tok);
            partial_emits += 1;
            if !on_partial_emit(prop.slot, tok) {
                // Caller signalled stop sequence or client cancellation mid-tick.
                overshoot_trimmed = raw_verified.len().saturating_sub(idx + 1);
                break;
            }
        }

        // Roll back rejected tail entries AND any overshoot positions past the
        // stop/budget boundary on this lane alone so KV state stays exact.
        let rejected = k - accepted;
        let accepted_kept = accepted.min(emitted.len());
        let extra_trim = accepted.saturating_sub(accepted_kept);
        let total_trim = rejected.saturating_add(extra_trim);
        let replayed = if total_trim > 0 {
            state.rollback_slot(prop.slot, total_trim)?
        } else {
            0
        };
        outcomes.push(SlotSpecVerifyOutcome {
            slot: prop.slot,
            emitted_tokens: emitted,
            drafted: k,
            accepted: accepted_kept,
            replayed,
            partial_emits,
            overshoot_trimmed,
            stopped_by_token,
        });
    }
    Ok(outcomes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::Array;

    fn make_config() -> KVCacheConfig {
        KVCacheConfig::new(2, 32, 4, 64)
    }

    #[test]
    fn slot_idx_map_allocates_lowest_free_row() {
        let mut m = SlotIdxMap::with_capacity(3);
        assert_eq!(m.allocate(SlotId(1)), Some(0));
        assert_eq!(m.allocate(SlotId(2)), Some(1));
        assert_eq!(m.allocate(SlotId(3)), Some(2));
        // Full.
        assert_eq!(m.allocate(SlotId(4)), None);

        // Free middle row.
        assert_eq!(m.release(SlotId(2)), Some(1));
        assert_eq!(m.allocate(SlotId(4)), Some(1));
    }

    #[test]
    fn batched_spec_verify_handles_per_lane_acceptance_and_rollback() {
        let vocab = 16i32;
        let mut state = ContinuousEngineState::new(2, make_config());
        let s0 = SlotId(1);
        let s1 = SlotId(2);
        let cfg = GenerationConfig::greedy(32);
        state.admit(s0, &cfg, &[1]).unwrap();
        state.admit(s1, &cfg, &[2]).unwrap();

        // Build deterministic stub where row j strongly prefers target token:
        // lane 0 (idx 0): drafts [5, 6, 7] -> target predicts [5, 6, 7, 8] (all accept + bonus 8)
        // lane 1 (idx 1): drafts [9, 10, 11] -> target predicts [9, 13, 14, 15] (accept 1, reject 2 -> rollback 2)
        let mut stub = |tokens: &[u32], cache: &mut KVCache, _mc: Option<&mut MambaCache>| {
            let seq = tokens.len();
            // Advance cache seq_len by writing synthetic K/V.
            let k = Array::zeros(&[1, 4, seq as i32, 64], Dtype::Float32.as_i32());
            let v = Array::zeros(&[1, 4, seq as i32, 64], Dtype::Float32.as_i32());
            let _ = cache.update_and_fetch(0, &k, &v);
            let mut logits = vec![0.0f32; seq * vocab as usize];
            let targets: &[u32] = if tokens[0] == 1 {
                &[5, 6, 7, 8]
            } else {
                &[9, 13, 14, 15]
            };
            for r in 0..seq {
                let pick = targets[r] as usize;
                logits[r * vocab as usize + pick] = 10.0;
            }
            Ok(Array::from_f32_slice(&logits, &[1, seq as i32, vocab]))
        };

        let outcomes = drive_batched_spec_verify_step(
            &mut stub,
            &mut state,
            &[
                SlotDraftProposal::new(s0, 1, vec![5, 6, 7]),
                SlotDraftProposal::new(s1, 2, vec![9, 10, 11]),
            ],
        )
        .unwrap();

        assert_eq!(outcomes.len(), 2);
        // Lane 0: 3/3 accepted + bonus token 8, 0 rolled back.
        assert_eq!(outcomes[0].accepted, 3);
        assert_eq!(outcomes[0].replayed, 0);
        assert_eq!(outcomes[0].emitted_tokens, vec![5, 6, 7, 8]);
        // Lane 1: 1/3 accepted + correction token 13, 2 rolled back independently.
        assert_eq!(outcomes[1].accepted, 1);
        assert_eq!(outcomes[1].replayed, 2);
        assert_eq!(outcomes[1].emitted_tokens, vec![9, 13]);
        assert_eq!(state.cache_for(s0).unwrap().seq_len(), 4);
        assert_eq!(state.cache_for(s1).unwrap().seq_len(), 2);
    }

    #[test]
    fn slot_idx_map_idempotent_allocate() {
        let mut m = SlotIdxMap::with_capacity(2);
        assert_eq!(m.allocate(SlotId(1)), Some(0));
        // Same slot — same row, no new allocation.
        assert_eq!(m.allocate(SlotId(1)), Some(0));
        assert_eq!(m.len(), 1);
    }

    #[test]
    fn continuous_state_admit_retire_roundtrip() {
        let mut state = ContinuousEngineState::new(2, make_config());
        let idx = state
            .admit(
                SlotId(1),
                &pmetal_models::generation::GenerationConfig::default(),
                &[],
            )
            .unwrap();
        assert_eq!(idx, 0);
        assert_eq!(state.active(), 1);
        assert_eq!(state.batch_idx(SlotId(1)), Some(0));

        state.retire(SlotId(1));
        assert_eq!(state.active(), 0);
        assert_eq!(state.batch_idx(SlotId(1)), None);
    }

    /// Stub forward that mirrors the real surface: takes tokens,
    /// updates the cache with a dummy K/V of the right shape, returns
    /// a `[1, S, V]` logits tensor whose last-position argmax lets us
    /// verify per-slot routing.
    struct StubForward {
        vocab: i32,
        /// Per-call logits to return, keyed by the first input token.
        /// The caller precomputes which token each slot should sample
        /// next and stashes it here.
        next_token_per_input: HashMap<u32, u32>,
        calls: usize,
    }

    impl SlotForward for StubForward {
        fn forward(
            &mut self,
            tokens: &[u32],
            cache: &mut KVCache,
            _recurrent: Option<&mut MambaCache>,
        ) -> Result<Array, Exception> {
            self.calls += 1;
            // Extend the cache a tiny bit so seq_len advances — mirrors
            // the real forward's side effect.
            let (num_heads, head_dim) = {
                let cfg = cache.config();
                (cfg.num_kv_heads as i32, cfg.head_dim as i32)
            };
            let s = tokens.len() as i32;
            let k = Array::zeros_f32(&[1, num_heads, s, head_dim]);
            let v = Array::zeros_f32(&[1, num_heads, s, head_dim]);
            cache.update_and_fetch(0, &k, &v)?;
            cache.update_and_fetch(1, &k, &v)?;

            // Build logits [1, S, V] where the last position scores
            // `next_token_per_input[tokens[0]]` at +10 and 0 elsewhere.
            let mut data = vec![0.0f32; (s * self.vocab) as usize];
            let next = self
                .next_token_per_input
                .get(&tokens[0])
                .copied()
                .unwrap_or(0);
            let last_row_start = ((s - 1) * self.vocab) as usize;
            data[last_row_start + next as usize] = 10.0;
            Ok(Array::from_f32_slice(&data, &[1, s, self.vocab]))
        }
    }

    /// Uniform logits over a 1000-token vocabulary, so every token is a
    /// random draw.
    struct UniformForward;

    impl SlotForward for UniformForward {
        fn forward(
            &mut self,
            tokens: &[u32],
            cache: &mut KVCache,
            _recurrent: Option<&mut MambaCache>,
        ) -> Result<Array, Exception> {
            let (num_heads, head_dim) = {
                let cfg = cache.config();
                (cfg.num_kv_heads as i32, cfg.head_dim as i32)
            };
            let s = tokens.len() as i32;
            let kv = Array::zeros_f32(&[1, num_heads, s, head_dim]);
            cache.update_and_fetch(0, &kv, &kv)?;
            cache.update_and_fetch(1, &kv, &kv)?;
            Ok(Array::zeros_f32(&[1, s, 1000]))
        }
    }

    fn sampling(seed: Option<u64>) -> GenerationConfig {
        let mut config = GenerationConfig::sampling(64, 1.0);
        config.seed = seed;
        config
    }

    /// Eight decode steps of `seeded` (seed 5), with `others` admitted
    /// beside it; returns the seeded slot's tokens.
    fn seeded_slot_tokens(others: &[Option<u64>]) -> Vec<u32> {
        let mut state = ContinuousEngineState::new(1 + others.len(), make_config());
        let seeded = SlotId(0);
        state.admit(seeded, &sampling(Some(5)), &[]).unwrap();
        let other_ids: Vec<SlotId> = (1..=others.len() as u64).map(SlotId).collect();
        for (&id, &seed) in other_ids.iter().zip(others) {
            state.admit(id, &sampling(seed), &[]).unwrap();
        }
        let mut tokens = Vec::new();
        for _ in 0..8 {
            let mut slots = vec![(seeded, 1u32)];
            slots.extend(other_ids.iter().map(|&id| (id, 1u32)));
            let outs = drive_decode_step(&mut UniformForward, &mut state, &slots).unwrap();
            tokens.push(outs.iter().find(|o| o.slot == seeded).unwrap().token);
        }
        tokens
    }

    #[test]
    fn a_seeded_slot_draws_the_same_tokens_whatever_shares_the_batch() {
        // Seeding used to reset the model thread's one MLX key at admission,
        // so every other slot's draw shifted the seeded slot's stream.
        let alone = seeded_slot_tokens(&[]);
        assert_eq!(
            alone,
            seeded_slot_tokens(&[]),
            "the same seed drew twice differently"
        );
        assert_eq!(
            alone,
            seeded_slot_tokens(&[None, Some(9)]),
            "an unseeded and a differently seeded slot moved the seeded slot's tokens"
        );
        pmetal_runtime::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn decode_step_routes_per_slot_logits_correctly() {
        let mut state = ContinuousEngineState::new(3, make_config());
        let s1 = SlotId(1);
        let s2 = SlotId(2);
        state
            .admit(
                s1,
                &pmetal_models::generation::GenerationConfig::default(),
                &[],
            )
            .unwrap();
        state
            .admit(
                s2,
                &pmetal_models::generation::GenerationConfig::default(),
                &[],
            )
            .unwrap();

        let mut next = HashMap::new();
        next.insert(100u32, 7u32); // slot 1 fed 100 → samples 7
        next.insert(200u32, 13u32); // slot 2 fed 200 → samples 13
        let mut stub = StubForward {
            vocab: 32,
            next_token_per_input: next,
            calls: 0,
        };

        let outs = drive_decode_step(&mut stub, &mut state, &[(s1, 100), (s2, 200)]).unwrap();
        assert_eq!(outs.len(), 2);
        assert_eq!(stub.calls, 2, "one forward per slot");

        // Each slot must receive its own sampled token.
        let a = outs.iter().find(|o| o.slot == s1).unwrap().token;
        let b = outs.iter().find(|o| o.slot == s2).unwrap().token;
        assert_eq!(a, 7);
        assert_eq!(b, 13);
    }

    #[test]
    fn prefill_step_non_final_returns_none() {
        let mut state = ContinuousEngineState::new(2, make_config());
        let s = SlotId(10);
        state
            .admit(
                s,
                &pmetal_models::generation::GenerationConfig::default(),
                &[1, 2, 3],
            )
            .unwrap();

        let mut next = HashMap::new();
        next.insert(1u32, 0u32);
        let mut stub = StubForward {
            vocab: 8,
            next_token_per_input: next,
            calls: 0,
        };

        let out = drive_prefill_step(&mut stub, &mut state, s, &[1, 2, 3], false).unwrap();
        assert!(out.is_none());
        assert_eq!(stub.calls, 1);
    }

    #[test]
    fn prefill_step_final_returns_last_position_logits() {
        let mut state = ContinuousEngineState::new(2, make_config());
        let s = SlotId(20);
        state
            .admit(
                s,
                &pmetal_models::generation::GenerationConfig::default(),
                &[1, 2, 3],
            )
            .unwrap();

        let mut next = HashMap::new();
        next.insert(1u32, 0u32);
        let mut stub = StubForward {
            vocab: 8,
            next_token_per_input: next,
            calls: 0,
        };

        let out = drive_prefill_step(&mut stub, &mut state, s, &[1, 2, 3], true).unwrap();
        let logits = out.expect("final chunk must return logits");
        // Shape should be [1, V] after squeezing the 1-length seq axis.
        assert_eq!(logits.shape(), &[1, 8]);
    }

    #[test]
    fn decode_step_errors_for_unadmitted_slot() {
        let mut state = ContinuousEngineState::new(2, make_config());
        let mut stub = StubForward {
            vocab: 8,
            next_token_per_input: HashMap::new(),
            calls: 0,
        };
        let err = drive_decode_step(&mut stub, &mut state, &[(SlotId(99), 1)]).unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("not admitted"), "unexpected error: {msg}");
    }

    /// Records, per forward, the first input token, whether the recurrent
    /// state it was handed was empty, and which sequence that state was;
    /// then marks the state used, as a hybrid model's forward would.
    struct RecurrentStub {
        seen: Vec<(u32, bool, pmetal_cache::kv_cache::SequenceKey)>,
    }

    impl SlotForward for RecurrentStub {
        fn forward(
            &mut self,
            tokens: &[u32],
            _cache: &mut KVCache,
            recurrent: Option<&mut MambaCache>,
        ) -> Result<Array, Exception> {
            let recurrent = recurrent.expect("a hybrid slot gets recurrent state");
            self.seen
                .push((tokens[0], recurrent.is_empty(), recurrent.sequence_key()));
            recurrent.get_mut(0).unwrap().ssm_state = Some(Array::from_f32(1.0));
            let s = tokens.len() as i32;
            Ok(Array::from_f32_slice(
                &vec![0.0; (s * 4) as usize],
                &[1, s, 4],
            ))
        }
    }

    /// Each slot of a hybrid model advances its own recurrent state, and a
    /// row a finished request frees starts the next one from empty.
    #[test]
    fn hybrid_slots_each_get_their_own_recurrent_state() {
        let sampler = || pmetal_models::generation::GenerationConfig::default();
        let mut state =
            ContinuousEngineState::new(2, make_config()).with_recurrent_state(&MambaCache::new(1));
        let (a, b, c) = (SlotId(1), SlotId(2), SlotId(3));
        state.admit(a, &sampler(), &[10, 11]).unwrap();
        state.admit(b, &sampler(), &[20, 21]).unwrap();
        let mut stub = RecurrentStub { seen: Vec::new() };

        drive_prefill_step(&mut stub, &mut state, a, &[10, 11], true).unwrap();
        drive_prefill_step(&mut stub, &mut state, b, &[20, 21], true).unwrap();
        drive_decode_step(&mut stub, &mut state, &[(a, 12), (b, 22)]).unwrap();

        let first_four = stub.seen.clone();
        let [pa, pb, da, db] = &first_four[..] else {
            panic!("expected four forwards, got {}", stub.seen.len());
        };
        assert!(pa.1 && pb.1, "both prefills start from empty state");
        assert!(!da.1 && !db.1, "decodes continue from their prefill");
        assert!(pa.2 == da.2 && pb.2 == db.2);
        assert!(pa.2 != pb.2, "slots share no state");

        // `a` finishes; `c` takes its row and must not inherit its state.
        state.retire(a);
        assert_eq!(state.admit(c, &sampler(), &[30]).unwrap(), 0);
        drive_prefill_step(&mut stub, &mut state, c, &[30], true).unwrap();
        let pc = stub.seen.last().unwrap();
        assert!(pc.1, "a reused row starts from empty state");
        assert!(pc.2 != pa.2);
    }

    #[test]
    fn fused_decode_refuses_recurrent_state() {
        let mut state =
            ContinuousEngineState::new(1, make_config()).with_recurrent_state(&MambaCache::new(1));
        let fused = FusedBatchKVCache::new(make_config(), 1).unwrap();
        let err = state.enable_fused_cache(fused).expect_err("refused");
        assert!(format!("{err:?}").contains("recurrent"));
    }

    /// A forward with a fused path: prefill extends the slot's cache and
    /// decode extends the shared one, with logits whose argmax is
    /// `next[token]` for each row.
    struct FusedStub {
        vocab: i32,
        next: HashMap<u32, u32>,
        batched_calls: usize,
    }

    impl SlotForward for FusedStub {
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
            Ok(Array::zeros_f32(&[1, s, self.vocab]))
        }

        fn forward_batched(
            &mut self,
            input_ids: &Array,
            active_indices: &[usize],
            cache: &mut FusedBatchKVCache,
        ) -> Result<Array, Exception> {
            self.batched_calls += 1;
            let n = active_indices.len() as i32;
            let (h, d) = (
                cache.config().num_kv_heads as i32,
                cache.config().head_dim as i32,
            );
            let kv = Array::zeros_f32(&[n, h, 1, d]);
            for layer in 0..cache.config().num_layers {
                cache.update_and_fetch_batched(layer, active_indices, &kv, &kv)?;
            }
            let tokens: Vec<i32> = input_ids.as_slice::<i32>().to_vec();
            let mut data = vec![0.0f32; n as usize * self.vocab as usize];
            for (row, token) in tokens.iter().enumerate() {
                let next = self.next.get(&(*token as u32)).copied().unwrap_or(0);
                data[row * self.vocab as usize + next as usize] = 10.0;
            }
            Ok(Array::from_f32_slice(&data, &[n, 1, self.vocab]))
        }
    }

    fn fused_state(max_slots: usize) -> ContinuousEngineState {
        let mut state = ContinuousEngineState::new(max_slots, make_config());
        state
            .enable_fused_cache(FusedBatchKVCache::new(make_config(), max_slots).unwrap())
            .unwrap();
        state
    }

    /// A slot that has prefilled moves into the fused cache with its tokens
    /// and its own cache is freed; one fused step then decodes every slot
    /// with a single forward and routes each row's logits to its own slot.
    #[test]
    fn a_fused_step_is_one_forward_and_each_slot_gets_its_own_row() {
        let mut state = fused_state(3);
        let greedy = GenerationConfig::default();
        let (a, b) = (SlotId(1), SlotId(2));
        state.admit(a, &greedy, &[1, 2, 3]).unwrap();
        state.admit(b, &greedy, &[4, 5]).unwrap();
        let mut stub = FusedStub {
            vocab: 32,
            next: HashMap::from([(100, 7), (200, 13)]),
            batched_calls: 0,
        };
        drive_prefill_step(&mut stub, &mut state, a, &[1, 2, 3], true).unwrap();
        drive_prefill_step(&mut stub, &mut state, b, &[4, 5], true).unwrap();
        state.promote(a).unwrap();
        state.promote(b).unwrap();
        let fused = state.fused_cache().unwrap();
        assert_eq!(
            (
                fused.offset(state.batch_idx(a).unwrap()),
                fused.offset(state.batch_idx(b).unwrap())
            ),
            (3, 2)
        );
        assert_eq!(
            state.cache_for(a).unwrap().seq_len(),
            0,
            "the prefill cache is freed"
        );

        let outs = drive_fused_decode_step(&mut stub, &mut state, &[(a, 100), (b, 200)]).unwrap();
        assert_eq!(stub.batched_calls, 1, "one forward for both slots");
        assert_eq!(outs.iter().find(|o| o.slot == a).unwrap().token, 7);
        assert_eq!(outs.iter().find(|o| o.slot == b).unwrap().token, 13);
        let fused = state.fused_cache().unwrap();
        assert_eq!(fused.offset(state.batch_idx(a).unwrap()), 4);

        // The last slot out gives the fused buffers back.
        state.retire(a);
        assert!(state.fused_cache().unwrap().memory_usage() > 0);
        state.retire(b);
        assert_eq!(state.fused_cache().unwrap().memory_usage(), 0);
        pmetal_runtime::check_unobserved_error().expect("no bridge op failed");
    }

    /// A grammar-style logits processor that follows the tokens its slot
    /// takes: the next must be one more than the last.
    struct CountUp {
        next: u32,
        vocab: usize,
    }

    impl pmetal_runtime::logits_processor::LogitsProcessor for CountUp {
        fn process(&mut self, logits: &Array) -> Array {
            let mut bias = vec![-1e9f32; self.vocab];
            bias[self.next as usize] = 0.0;
            logits
                .as_dtype(Dtype::Float32.as_i32())
                .add(&Array::from_f32_slice(&bias, &[1, self.vocab as i32]))
        }
        fn accept(&mut self, token: u32) {
            self.next = token + 1;
        }
        fn needs_host_tokens(&self) -> bool {
            true
        }
        fn fork(&self) -> Box<dyn pmetal_runtime::logits_processor::LogitsProcessor> {
            Box::new(CountUp {
                next: self.next,
                vocab: self.vocab,
            })
        }
    }

    /// A slot whose sampler carries a processor that follows its tokens is
    /// sampled in the block like any other: its row is masked by its own
    /// state, step after step, and the plain-argmax slot beside it takes the
    /// argmax of its row.
    #[test]
    fn a_constrained_slot_is_sampled_in_the_block_beside_a_plain_one() {
        let vocab = 20usize;
        let mut state = ContinuousEngineState::new(2, make_config());
        let (constrained, plain) = (SlotId(1), SlotId(2));
        let greedy = GenerationConfig::greedy(8);
        state
            .admit_sampler(
                constrained,
                greedy
                    .sampler(&[1])
                    .with_processor(Box::new(CountUp { next: 5, vocab })),
            )
            .unwrap();
        state.admit(plain, &greedy, &[1]).unwrap();

        let mut rng = 9u64;
        let mut taken = Vec::new();
        for step in 0..6 {
            let data: Vec<f32> = (0..2 * vocab)
                .map(|_| {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (rng >> 40) as f32 / (1u64 << 24) as f32
                })
                .collect();
            let logits = Array::from_f32_slice(&data, &[2, vocab as i32]);
            let block = state.sample_rows(&[constrained, plain], &logits).unwrap();
            let block = block.as_slice::<u32>().to_vec();
            taken.push(block[0]);
            let best = (0..vocab)
                .max_by(|&a, &b| data[vocab + a].total_cmp(&data[vocab + b]))
                .unwrap() as u32;
            assert_eq!(block[1], best, "step {step}: the plain slot's argmax");
        }
        assert_eq!(taken, vec![5, 6, 7, 8, 9, 10], "the grammar's own sequence");
        pmetal_runtime::check_unobserved_error().expect("no bridge op failed");
    }

    /// Sampling a block of rows draws, for each slot, what that slot's own
    /// sampler draws from its own row alone: plain-argmax slots together, the
    /// seeded and penalized ones one by one, in any mix.
    #[test]
    fn sampling_a_block_of_rows_matches_sampling_each_alone() {
        let vocab = 50usize;
        let configs = [
            GenerationConfig::greedy(8),
            sampling(Some(11)),
            {
                let mut c = GenerationConfig::greedy(8);
                c.repetition_penalty = 1.5;
                c
            },
            GenerationConfig::greedy(8),
            sampling(Some(12)),
        ];
        let prompts: [&[u32]; 5] = [&[1], &[2, 3], &[4, 4, 5], &[6], &[7, 8]];
        let mut state = ContinuousEngineState::new(configs.len(), make_config());
        let ids: Vec<SlotId> = (0..configs.len() as u64).map(SlotId).collect();
        let mut alone: Vec<DecodeSampler> = Vec::new();
        for ((&id, config), prompt) in ids.iter().zip(&configs).zip(prompts) {
            state.admit(id, config, prompt).unwrap();
            alone.push(config.sampler(prompt));
        }
        let mut rng = 5u64;
        for step in 0..6 {
            let data: Vec<f32> = (0..configs.len() * vocab)
                .map(|_| {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((rng >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
                })
                .collect();
            let logits = Array::from_f32_slice(&data, &[configs.len() as i32, vocab as i32]);
            let block = state.sample_rows(&ids, &logits).unwrap();
            let block = block.as_slice::<u32>().to_vec();
            for (row, sampler) in alone.iter_mut().enumerate() {
                let one = logits.slice(&[row as i32, 0], &[row as i32 + 1, vocab as i32]);
                assert_eq!(
                    block[row],
                    sampler.sample(&one).item::<u32>(),
                    "step {step}, row {row}"
                );
            }
        }
        pmetal_runtime::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn paged_prefix_restore_and_save_propagate_media_digest_per_slot() {
        use pmetal_cache::paged_prefix::PagedPrefixConfig;

        let cfg = make_config();
        let store = Arc::new(Mutex::new(
            PagedPrefixStore::open(PagedPrefixConfig::new(cfg.clone(), 8).with_block_size(4))
                .unwrap(),
        ));
        let mut state =
            ContinuousEngineState::new(3, cfg).with_paged_prefix(Arc::clone(&store), "test-model");

        let prompt: Vec<u32> = (1..=8).collect();
        let img_a = Some([0xaa; 32]);
        let img_b = Some([0xbb; 32]);
        let s1 = SlotId(1);
        state
            .admit(s1, &GenerationConfig::default(), &prompt)
            .unwrap();
        assert!(state.set_slot_media_digest(s1, img_a));
        assert_eq!(state.slot_media_digest(s1), img_a);

        let mut stub = StubForward {
            vocab: 16,
            next_token_per_input: HashMap::new(),
            calls: 0,
        };
        drive_prefill_step(&mut stub, &mut state, s1, &prompt, true).unwrap();
        let inserted = state.save_paged_prefix(s1, &prompt, Some(b"t1")).unwrap();
        assert_eq!(inserted, 2);
        state.retire(s1);
        assert_eq!(state.slot_media_digest(s1), None);

        let mut query = prompt.clone();
        query.push(99);
        let s2 = SlotId(2);
        state
            .admit(s2, &GenerationConfig::default(), &query)
            .unwrap();
        let hit = state
            .restore_paged_prefix(s2, &query, Some(b"t1"), img_a)
            .unwrap()
            .expect("matching media digest hit");
        assert_eq!(hit.matched_tokens, 8);
        assert_eq!(hit.ram_blocks, 2);
        assert_eq!(hit.ssd_promoted_blocks, 0);
        assert_eq!(state.cache_for(s2).unwrap().total_tokens(), 8);

        let s3 = SlotId(3);
        state
            .admit(s3, &GenerationConfig::default(), &query)
            .unwrap();
        let miss = state
            .restore_paged_prefix(s3, &query, Some(b"t1"), img_b)
            .unwrap();
        assert!(miss.is_none());
    }
}
