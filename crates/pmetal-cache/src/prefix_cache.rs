//! Prefix caching: reuse the KV state of a prompt prefix that was already
//! prefilled.
//!
//! Chat clients resend the whole conversation every turn, an RL rollout
//! samples many completions of one prompt, and tool-calling loops branch from
//! a shared context. In each case the leading tokens of a request repeat
//! tokens some earlier request already ran through the model; running them
//! again discards work.
//!
//! # What is stored and what a hit returns
//!
//! The cache keeps a bounded set of `(tokens, KV cache)` pairs. The KV cache
//! is a [`KVCache::fork`]: MLX arrays are shared by handle, so a stored
//! prefix costs the arrays the original already held, and a hit costs a
//! handle per array however long the prefix is. A restored cache and the
//! stored one are independent: appending to one never changes the other.
//!
//! A request matches the entry that shares the most leading tokens with it
//! (the longest common prefix, as a radix tree over token sequences
//! gives), not only an entry that is a prefix of it: a request that
//! diverges from a cached conversation after a shared system prompt reuses
//! the system prompt. The restored cache is rolled back to the shared
//! length ([`KVCache::rollback`]), so what it holds is exactly the keys and
//! values a cold prefill of those tokens produces and the next token's
//! logits are the uncached run's.
//!
//! At least one token of the request is always left for the caller to run:
//! a hit that covered every token would leave nothing to produce the
//! logits the first sample is drawn from.
//!
//! # What can be reused
//!
//! - A dense cache can be cut at any token.
//! - A sliding or rotating cache can be cut only where its window still
//!   covers the cut; an entry that cannot be cut to the shared length is
//!   skipped, and the entry is still used whole when the request extends it.
//! - A quantized or TurboQuant cache can be cut anywhere. The history stays
//!   quantized as it was, so the logits equal a cold run's within the
//!   cache's quantization error, not bit for bit.
//! - Models with recurrent state (Mamba, GDN) hold state that is not
//!   per-token and cannot be rolled back arbitrarily. Their entries carry
//!   either a single end-of-prompt state ([`insert_with_state`](PrefixCache::insert_with_state))
//!   or periodic/tail recurrent checkpoints ([`insert_with_marks`](PrefixCache::insert_with_marks))
//!   recording snapshots at multiple sequence offsets; lookups reuse the
//!   deepest checkpoint `<= shared_len` and roll the attention KV cache back to
//!   that exact boundary.
//!
//! # Eviction & SSD Tier
//!
//! Entries are evicted least-recently-used first once either the entry
//! count or the byte budget is exceeded. When [`enable_disk_tier`](PrefixCache::enable_disk_tier)
//! is configured, evicted RAM entries spill to SSD as single-file `.pmkv`
//! containers and reload or promote back on subsequent cache hits (even across restarts).

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::PathBuf;

use pmetal_runtime::compat::Exception;

use crate::kv_cache::{KVCache, KVCacheConfig, MambaCache};
use crate::prefix_disk::{
    PrefixDiskTier, RadixEntryMeta, RadixNode, common_prefix, is_prefix_eligible,
};

/// Maximum number of recently evicted or namespace-switched prefix summaries
/// retained for [`CacheWhy`] miss diagnostics.
const MAX_DIAGNOSTIC_HISTORY: usize = 64;

/// Leading tokens retained per diagnostic summary entry.
const DIAGNOSTIC_PREFIX_TOKENS: usize = 32;

/// Ring buffer of recently evicted or namespace-switched prefix summaries.
type DiagQueue = VecDeque<(Vec<u32>, u64, Option<[u8; 32]>)>;

/// Diagnostic reason explaining why a prefix-cache lookup hit or missed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CacheWhy {
    /// A matching prefix was restored from RAM or the SSD tier.
    Hit,
    /// Prefix caching is disabled (`max_entries == 0` with no disk tier) or
    /// bypassed for this request (e.g. multimodal input, prompt logprobs, or ANE).
    Disabled,
    /// Prompt had fewer than 2 tokens (at least one suffix token must remain).
    LengthTooShort,
    /// A matching prefix exists in the cache, but under a different tenant `cache_salt`.
    SaltMismatch,
    /// A matching prefix belonged to a different model or LoRA adapter namespace.
    AdapterMismatch,
    /// A matching prefix for this salt was previously cached but evicted or flushed.
    Evicted,
    /// No matching prefix exists in the cache (or could not be rolled back).
    NoPrefix,
}

impl CacheWhy {
    /// Wire/metric string representation for `x-pmetal-cache-why` and Prometheus labels.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Disabled => "disabled",
            Self::LengthTooShort => "length_too_short",
            Self::SaltMismatch => "salt_mismatch",
            Self::AdapterMismatch => "adapter_mismatch",
            Self::Evicted => "evicted",
            Self::NoPrefix => "no_prefix",
        }
    }

    /// Compact non-zero discriminant suitable for lock-free `AtomicU8` transport.
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Hit => 1,
            Self::Disabled => 2,
            Self::LengthTooShort => 3,
            Self::SaltMismatch => 4,
            Self::AdapterMismatch => 5,
            Self::Evicted => 6,
            Self::NoPrefix => 7,
        }
    }

    /// Decode a discriminant previously produced by [`Self::to_u8`].
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Hit),
            2 => Some(Self::Disabled),
            3 => Some(Self::LengthTooShort),
            4 => Some(Self::SaltMismatch),
            5 => Some(Self::AdapterMismatch),
            6 => Some(Self::Evicted),
            7 => Some(Self::NoPrefix),
            _ => None,
        }
    }
}

impl std::fmt::Display for CacheWhy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of a diagnostic prefix-cache lookup, pairing any restored [`PrefixHit`]
/// with its [`CacheWhy`] reason.
#[derive(Debug)]
#[non_exhaustive]
pub struct PrefixLookupOutcome {
    /// Restored prefix hit, if one matched.
    pub hit: Option<PrefixHit>,
    /// Diagnostic explanation for the lookup outcome.
    pub why: CacheWhy,
}

/// One cached prefix.
struct Entry {
    tokens: Vec<u32>,
    model_namespace: String,
    cache_salt: u64,
    media_digest: Option<[u8; 32]>,
    mamba_num_layers: Option<usize>,
    cache: KVCache,
    /// Recurrent state snapshots keyed by token position (`1..=tokens.len()`),
    /// sorted ascending. Empty for pure-attention models.
    recurrent_marks: Vec<(usize, MambaCache)>,
    mark_positions: Vec<usize>,
    /// Monotonic counter; higher is more recently touched.
    last_used: u64,
    /// Memory held, measured once at insert.
    bytes: usize,
}

impl RadixEntryMeta for Entry {
    fn tokens_slice(&self) -> &[u32] {
        &self.tokens
    }

    fn mark_positions(&self) -> &[usize] {
        &self.mark_positions
    }
}

/// The result of a prefix-cache lookup.
#[derive(Debug)]
#[non_exhaustive]
pub struct PrefixHit {
    /// Leading tokens of the request the restored cache already covers.
    pub prefix_len: usize,
    /// The restored cache, ready for the rest of the request. Its
    /// `total_tokens` equals `prefix_len`.
    pub restored_cache: KVCache,
    /// For a hybrid model, the recurrent state at `prefix_len`, ready for the
    /// rest of the request.
    pub restored_state: Option<MambaCache>,
    /// Preserved hybrid recurrent marks at positions `<= prefix_len` from the matched entry,
    /// so retries and multi-turn continuations never erase earlier marks.
    pub preserved_marks: Vec<(usize, MambaCache)>,
}

/// Bounded radix-tree prefix cache; see the module docs.
///
/// Not internally synchronised: share it behind a `Mutex`.
#[derive(Debug)]
pub struct PrefixCache {
    entries: HashMap<u64, Entry>,
    radix: RadixNode,
    /// `(last_used, entry_id)` ordered oldest-first for `O(log N)` LRU eviction.
    lru: BTreeSet<(u64, u64)>,
    disk: Option<PrefixDiskTier>,
    model_namespace: String,
    /// Leading token summaries `(tokens, cache_salt, media_digest)` of recently evicted/flushed RAM entries.
    evicted_prefixes: VecDeque<(Vec<u32>, u64, Option<[u8; 32]>)>,
    /// Leading token summaries `(tokens, cache_salt, media_digest)` cleared during namespace/adapter switches.
    prior_namespace_prefixes: VecDeque<(Vec<u32>, u64, Option<[u8; 32]>)>,
    next_id: u64,
    max_entries: usize,
    max_bytes: usize,
    current_bytes: usize,
    clock: u64,
    hits: u64,
    misses: u64,
    disk_hits: u64,
}

impl std::fmt::Debug for Entry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Entry")
            .field("tokens", &self.tokens.len())
            .field("marks", &self.mark_positions.len())
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl PrefixCache {
    /// A cache holding at most `max_entries` prefixes (0 disables it) and,
    /// when `max_bytes` is non-zero, at most that many bytes.
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            radix: RadixNode::default(),
            lru: BTreeSet::new(),
            disk: None,
            model_namespace: String::new(),
            evicted_prefixes: VecDeque::new(),
            prior_namespace_prefixes: VecDeque::new(),
            next_id: 1,
            max_entries,
            max_bytes,
            current_bytes: 0,
            clock: 0,
            hits: 0,
            misses: 0,
            disk_hits: 0,
        }
    }

    /// Builder method setting the model/runtime namespace used to isolate cached
    /// states across models, precisions, and LoRA adapters.
    pub fn with_model_namespace(mut self, namespace: impl Into<String>) -> Self {
        self.model_namespace = namespace.into();
        self
    }

    /// Update the active model/adapter namespace, spilling current RAM entries
    /// to SSD (when configured) before clearing RAM so each namespace remains
    /// isolated and reusable across adapter switches.
    pub fn set_model_namespace(&mut self, namespace: impl Into<String>) {
        let next = namespace.into();
        if next != self.model_namespace {
            let ids: Vec<u64> = self.entries.keys().copied().collect();
            for id in ids {
                if let Some(entry) = self.entries.get(&id) {
                    Self::record_diagnostic_prefix(
                        &mut self.prior_namespace_prefixes,
                        &entry.tokens,
                        entry.cache_salt,
                        entry.media_digest,
                    );
                }
                self.remove_entry(id, true);
            }
            self.radix = RadixNode::default();
            self.lru.clear();
            self.current_bytes = 0;
            self.model_namespace = next;
        }
    }

    fn disk_namespace_for(
        model_namespace: &str,
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
    ) -> String {
        // Length-prefix `model_namespace` so delimiters inside an adapter/repo
        // identifier (e.g. `a|salt=0000000000000001`) cannot collide with
        // another namespace's salted or media-scoped disk key.
        let mut ns = format!(
            "ns{}:{model_namespace}|salt={cache_salt:016x}",
            model_namespace.len()
        );
        if let Some(digest) = media_digest {
            use std::fmt::Write as _;
            ns.push_str("|media=");
            for b in digest {
                let _ = write!(&mut ns, "{b:02x}");
            }
        }
        ns
    }

    fn record_diagnostic_prefix(
        queue: &mut DiagQueue,
        tokens: &[u32],
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
    ) {
        if tokens.is_empty() {
            return;
        }
        let sample = tokens[..tokens.len().min(DIAGNOSTIC_PREFIX_TOKENS)].to_vec();
        if queue.len() >= MAX_DIAGNOSTIC_HISTORY {
            queue.pop_front();
        }
        queue.push_back((sample, cache_salt, media_digest));
    }

    fn matches_diagnostic_prefix(
        queue: &DiagQueue,
        incoming: &[u32],
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
    ) -> bool {
        let max_usable = incoming.len().saturating_sub(1);
        if max_usable == 0 {
            return false;
        }
        queue.iter().any(|(stored, salt, media)| {
            if *salt != cache_salt || *media != media_digest || stored.is_empty() {
                return false;
            }
            let threshold = stored.len().min(max_usable).clamp(1, 4);
            common_prefix(stored, incoming) >= threshold
        })
    }

    /// Current active model/adapter namespace.
    pub fn model_namespace(&self) -> &str {
        &self.model_namespace
    }

    /// Whether prefix caching has either RAM or SSD capacity enabled.
    pub fn is_enabled(&self) -> bool {
        self.max_entries > 0 || self.disk.is_some()
    }

    /// Whether zero-RAM SSD-only mode is active (`max_entries == 0` with a disk tier).
    pub fn is_zero_ram_mode(&self) -> bool {
        self.max_entries == 0 && self.disk.is_some()
    }

    /// Switch to zero-RAM SSD-only mode (`max_entries = 0`), spilling existing
    /// RAM entries directly to the attached disk tier without promoting on hits.
    pub fn set_zero_ram_mode(&mut self) {
        self.set_limits(0, self.max_bytes);
    }

    /// Attach an SSD-backed spillover & persistence tier under `dir`.
    pub fn enable_disk_tier(&mut self, dir: PathBuf, max_bytes: usize) -> std::io::Result<()> {
        let tier = PrefixDiskTier::open(dir, max_bytes)?;
        self.disk = Some(tier);
        Ok(())
    }

    /// Attach an SSD-backed spillover & persistence tier under `dir` using a
    /// bounded background utility-QoS writer thread.
    pub fn enable_disk_tier_async(
        &mut self,
        dir: PathBuf,
        max_bytes: usize,
        max_inflight: usize,
    ) -> std::io::Result<()> {
        let tier = PrefixDiskTier::open_async(dir, max_bytes, max_inflight)?;
        self.disk = Some(tier);
        Ok(())
    }

    /// Wait for any queued background SSD prefix spills to finish and become searchable.
    pub fn flush_disk_tier(&mut self) {
        if let Some(disk) = &mut self.disk {
            disk.flush();
        }
    }

    /// Number of background SSD prefix spills currently queued or in flight.
    pub fn pending_disk_writes(&self) -> usize {
        self.disk.as_ref().map_or(0, PrefixDiskTier::pending_writes)
    }

    /// Number of background SSD prefix spills dropped due to queue saturation.
    pub fn dropped_disk_writes(&self) -> u64 {
        self.disk.as_ref().map_or(0, PrefixDiskTier::dropped_writes)
    }

    /// Bytes currently held by the SSD disk tier, or `0` if disabled.
    ///
    /// When using [`enable_disk_tier_async`](Self::enable_disk_tier_async),
    /// call [`flush_disk_tier`](Self::flush_disk_tier) first if you need
    /// in-flight spills reflected immediately.
    pub fn disk_bytes(&self) -> usize {
        self.disk.as_ref().map_or(0, PrefixDiskTier::bytes)
    }

    /// Number of entries currently stored in the SSD disk tier.
    ///
    /// When using [`enable_disk_tier_async`](Self::enable_disk_tier_async),
    /// call [`flush_disk_tier`](Self::flush_disk_tier) first if you need
    /// in-flight spills reflected immediately.
    pub fn disk_len(&self) -> usize {
        self.disk.as_ref().map_or(0, PrefixDiskTier::len)
    }

    /// Cumulative prefix-cache hits served from the SSD (`.pmkv`) disk tier.
    pub fn disk_hits(&self) -> u64 {
        self.disk_hits
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn remove_entry(&mut self, id: u64, spill_to_disk: bool) {
        if let Some(old) = self.entries.remove(&id) {
            self.lru.remove(&(old.last_used, id));
            self.current_bytes = self.current_bytes.saturating_sub(old.bytes);
            let eligible = is_prefix_eligible(&old.tokens, &old.mark_positions);
            self.radix.remove(&old.tokens, id, eligible);
            if spill_to_disk && let Some(disk) = &mut self.disk {
                let disk_ns = Self::disk_namespace_for(
                    &old.model_namespace,
                    old.cache_salt,
                    old.media_digest,
                );
                disk.store(&old.tokens, &old.cache, &old.recurrent_marks, &disk_ns);
            }
        }
    }

    fn try_restore_entry(
        &mut self,
        id: u64,
        usable: usize,
        kv_config: &KVCacheConfig,
    ) -> Result<Option<PrefixHit>, Exception> {
        let stored = &self.entries[&id];
        let mut restored = stored.cache.fork();
        if restored.config() != kv_config {
            return Err(Exception::custom(
                "prefix-cache hit had a mismatched KVCacheConfig",
            ));
        }
        let restored_state = if stored.recurrent_marks.is_empty() {
            None
        } else {
            let Ok(mark_idx) = stored
                .recurrent_marks
                .binary_search_by_key(&usable, |(pos, _)| *pos)
            else {
                return Ok(None);
            };
            Some(stored.recurrent_marks[mark_idx].1.clone())
        };
        let cut = stored.tokens.len() - usable;
        if cut > 0 && restored.rollback(cut) != cut {
            return Ok(None);
        }
        let preserved_marks: Vec<(usize, MambaCache)> = stored
            .recurrent_marks
            .iter()
            .filter(|(pos, _)| *pos <= usable)
            .map(|(pos, mc)| (*pos, mc.clone()))
            .collect();
        let old_ts = stored.last_used;
        self.hits = self.hits.saturating_add(1);
        let now = self.tick();
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.last_used = now;
        }
        self.lru.remove(&(old_ts, id));
        self.lru.insert((now, id));
        Ok(Some(PrefixHit {
            prefix_len: usable,
            restored_cache: restored,
            restored_state,
            preserved_marks,
        }))
    }

    /// Find the entry sharing the most leading tokens with `incoming` and
    /// restore a cache for that many of them.
    ///
    /// The shared length is capped at `incoming.len() - 1`, so the caller
    /// always has a token to run. Returns `None` when no entry shares a
    /// leading token with the request, or none can be cut to the length it
    /// shares. `kv_config` must be the configuration the entries were
    /// built with.
    pub fn find_longest_prefix(
        &mut self,
        incoming: &[u32],
        kv_config: &KVCacheConfig,
    ) -> Result<Option<PrefixHit>, Exception> {
        self.lookup_impl(incoming, kv_config, None, 0, None)
            .map(|outcome| outcome.hit)
    }

    /// Like [`Self::find_longest_prefix`], but strictly isolates hybrid vs
    /// pure-attention models: `expected_mamba_layers` is `Some(layers)` for a
    /// hybrid model (`MambaCache::num_layers`) and `None` for a pure-attention model.
    /// Entries from the other kind are ignored before counting hits or promoting
    /// from disk.
    pub fn find_longest_prefix_for(
        &mut self,
        incoming: &[u32],
        kv_config: &KVCacheConfig,
        expected_mamba_layers: Option<usize>,
    ) -> Result<Option<PrefixHit>, Exception> {
        self.lookup_impl(incoming, kv_config, Some(expected_mamba_layers), 0, None)
            .map(|outcome| outcome.hit)
    }

    /// Like [`Self::find_longest_prefix_for`], scoped to a tenant `cache_salt`
    /// so distinct tenants never share or collide on KV prefix entries.
    pub fn find_longest_prefix_with_salt(
        &mut self,
        incoming: &[u32],
        kv_config: &KVCacheConfig,
        expected_mamba_layers: Option<usize>,
        cache_salt: u64,
    ) -> Result<Option<PrefixHit>, Exception> {
        self.lookup_impl(
            incoming,
            kv_config,
            Some(expected_mamba_layers),
            cache_salt,
            None,
        )
        .map(|outcome| outcome.hit)
    }

    /// Look up the longest matching prefix for `incoming` under `cache_salt`,
    /// returning both any restored [`PrefixHit`] and a [`CacheWhy`] diagnostic
    /// explaining why the lookup hit or missed.
    pub fn lookup_with_diagnostics(
        &mut self,
        incoming: &[u32],
        kv_config: &KVCacheConfig,
        expected_mamba_layers: Option<usize>,
        cache_salt: u64,
    ) -> Result<PrefixLookupOutcome, Exception> {
        self.lookup_impl(
            incoming,
            kv_config,
            Some(expected_mamba_layers),
            cache_salt,
            None,
        )
    }

    /// Like [`Self::lookup_with_diagnostics`], additionally isolating entries by
    /// an optional multimodal `media_digest` (SHA-256 over image/video payloads).
    ///
    /// Entries with different `media_digest` values — including `Some(_)` vs
    /// `None` — never collide even when their placeholder token IDs are identical.
    pub fn lookup_with_media(
        &mut self,
        incoming: &[u32],
        kv_config: &KVCacheConfig,
        expected_mamba_layers: Option<usize>,
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
    ) -> Result<PrefixLookupOutcome, Exception> {
        self.lookup_impl(
            incoming,
            kv_config,
            Some(expected_mamba_layers),
            cache_salt,
            media_digest,
        )
    }

    /// Like [`Self::find_longest_prefix_with_salt`], isolated by an optional
    /// multimodal `media_digest`.
    pub fn find_longest_prefix_with_media(
        &mut self,
        incoming: &[u32],
        kv_config: &KVCacheConfig,
        expected_mamba_layers: Option<usize>,
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
    ) -> Result<Option<PrefixHit>, Exception> {
        self.lookup_impl(
            incoming,
            kv_config,
            Some(expected_mamba_layers),
            cache_salt,
            media_digest,
        )
        .map(|outcome| outcome.hit)
    }

    fn lookup_impl(
        &mut self,
        incoming: &[u32],
        kv_config: &KVCacheConfig,
        expected_mamba_layers: Option<Option<usize>>,
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
    ) -> Result<PrefixLookupOutcome, Exception> {
        if !self.is_enabled() {
            self.misses = self.misses.saturating_add(1);
            return Ok(PrefixLookupOutcome {
                hit: None,
                why: CacheWhy::Disabled,
            });
        }
        if let Some(disk) = &mut self.disk {
            disk.reap_completed();
        }
        if incoming.len() < 2 {
            self.misses = self.misses.saturating_add(1);
            return Ok(PrefixLookupOutcome {
                hit: None,
                why: CacheWhy::LengthTooShort,
            });
        }
        if self.entries.is_empty() && self.disk_len() == 0 {
            self.misses = self.misses.saturating_add(1);
            let why = if Self::matches_diagnostic_prefix(
                &self.prior_namespace_prefixes,
                incoming,
                cache_salt,
                media_digest,
            ) {
                CacheWhy::AdapterMismatch
            } else if Self::matches_diagnostic_prefix(
                &self.evicted_prefixes,
                incoming,
                cache_salt,
                media_digest,
            ) {
                CacheWhy::Evicted
            } else {
                CacheWhy::NoPrefix
            };
            return Ok(PrefixLookupOutcome { hit: None, why });
        }

        #[derive(Clone, Copy)]
        struct Cand {
            usable: usize,
            is_ram: bool,
            stored_len: usize,
            id: u64,
        }

        let mut saw_namespace_mismatch = false;
        let mut saw_salt_mismatch = false;
        let mut merged: Vec<Cand> = Vec::new();
        for (usable, id) in self.radix.find_candidates(incoming, &self.entries) {
            let entry = &self.entries[&id];
            if entry.model_namespace != self.model_namespace {
                saw_namespace_mismatch = true;
                continue;
            }
            if entry.cache_salt != cache_salt {
                saw_salt_mismatch = true;
                continue;
            }
            if entry.media_digest != media_digest {
                continue;
            }
            if let Some(want_mamba) = expected_mamba_layers
                && entry.mamba_num_layers != want_mamba
            {
                continue;
            }
            merged.push(Cand {
                usable,
                is_ram: true,
                stored_len: entry.tokens.len(),
                id,
            });
        }
        let disk_ns = Self::disk_namespace_for(&self.model_namespace, cache_salt, media_digest);
        if let Some(disk) = self.disk.as_ref() {
            for (usable, id) in
                disk.find_candidates(incoming, kv_config, &disk_ns, expected_mamba_layers)
            {
                merged.push(Cand {
                    usable,
                    is_ram: false,
                    stored_len: 0,
                    id,
                });
            }
        }
        merged.sort_by_key(|c| (std::cmp::Reverse(c.usable), !c.is_ram, c.stored_len));

        let mut config_err: Option<Exception> = None;
        for cand in merged {
            if cand.is_ram {
                match self.try_restore_entry(cand.id, cand.usable, kv_config) {
                    Ok(Some(hit)) => {
                        return Ok(PrefixLookupOutcome {
                            hit: Some(hit),
                            why: CacheWhy::Hit,
                        });
                    }
                    Ok(None) => continue,
                    Err(e) => {
                        if config_err.is_none() {
                            config_err = Some(e);
                        }
                    }
                }
            } else if let Some(disk) = &mut self.disk
                && let Some(loaded) = disk.load_candidate(
                    cand.id,
                    cand.usable,
                    kv_config,
                    &disk_ns,
                    expected_mamba_layers,
                )
            {
                let mut restored = loaded.cache.fork();
                let restored_state = if loaded.recurrent_marks.is_empty() {
                    None
                } else {
                    loaded
                        .recurrent_marks
                        .binary_search_by_key(&loaded.usable_len, |(p, _)| *p)
                        .ok()
                        .map(|idx| loaded.recurrent_marks[idx].1.clone())
                };
                let cut = loaded.tokens.len().saturating_sub(loaded.usable_len);
                let rollback_ok = if cut == 0 {
                    true
                } else {
                    restored.rollback(cut) == cut
                };
                let state_ok = loaded.recurrent_marks.is_empty() || restored_state.is_some();
                if rollback_ok && state_ok {
                    let preserved_marks: Vec<(usize, MambaCache)> = loaded
                        .recurrent_marks
                        .iter()
                        .filter(|(pos, _)| *pos <= loaded.usable_len)
                        .map(|(pos, mc)| (*pos, mc.clone()))
                        .collect();
                    let shared_id = self
                        .insert_with_marks_internal(
                            &loaded.tokens,
                            &loaded.cache,
                            loaded.recurrent_marks,
                            cache_salt,
                            media_digest,
                            false,
                        )
                        .unwrap_or_else(|| self.alloc_id());
                    // Guarantee promoted cache uses a unique frozen shared prefix id
                    // (never aliasing `next_id - 1` when RAM insertion was skipped).
                    restored.freeze_shared_prefix(shared_id);
                    self.hits = self.hits.saturating_add(1);
                    self.disk_hits = self.disk_hits.saturating_add(1);
                    return Ok(PrefixLookupOutcome {
                        hit: Some(PrefixHit {
                            prefix_len: loaded.usable_len,
                            restored_cache: restored,
                            restored_state,
                            preserved_marks,
                        }),
                        why: CacheWhy::Hit,
                    });
                }
            }
        }

        if let Some(err) = config_err {
            return Err(err);
        }
        self.misses = self.misses.saturating_add(1);
        let why = if saw_namespace_mismatch
            || Self::matches_diagnostic_prefix(
                &self.prior_namespace_prefixes,
                incoming,
                cache_salt,
                media_digest,
            ) {
            CacheWhy::AdapterMismatch
        } else if saw_salt_mismatch {
            CacheWhy::SaltMismatch
        } else if Self::matches_diagnostic_prefix(
            &self.evicted_prefixes,
            incoming,
            cache_salt,
            media_digest,
        ) {
            CacheWhy::Evicted
        } else {
            CacheWhy::NoPrefix
        };
        Ok(PrefixLookupOutcome { hit: None, why })
    }

    /// Store the KV state of a prefilled prefix.
    ///
    /// Forks `cache`, which must be at a clean end-of-prefill boundary
    /// (`cache.total_tokens() == tokens.len()`): a cache that holds a
    /// different number of tokens than it was given would restore with the
    /// wrong RoPE offset and corrupt the next prefill, so it is skipped. An
    /// entry with the same tokens is replaced, which refreshes it.
    pub fn insert(&mut self, tokens: &[u32], cache: &KVCache) {
        self.insert_with_marks_and_salt(tokens, cache, Vec::new(), 0);
    }

    /// Store the KV state of a prefilled prefix scoped to `cache_salt`.
    pub fn insert_with_salt(&mut self, tokens: &[u32], cache: &KVCache, cache_salt: u64) {
        self.insert_with_marks_and_salt(tokens, cache, Vec::new(), cache_salt);
    }

    /// [`insert`](Self::insert) for a hybrid model, with the recurrent state
    /// the prompt left (at the same boundary as the cache). A hit restores
    /// both; see the module docs for what such an entry can serve.
    pub fn insert_with_state(
        &mut self,
        tokens: &[u32],
        cache: &KVCache,
        state: Option<&MambaCache>,
    ) {
        self.insert_with_state_and_salt(tokens, cache, state, 0);
    }

    /// [`insert_with_state`](Self::insert_with_state) scoped to `cache_salt`.
    pub fn insert_with_state_and_salt(
        &mut self,
        tokens: &[u32],
        cache: &KVCache,
        state: Option<&MambaCache>,
        cache_salt: u64,
    ) {
        let marks = state
            .map(|s| vec![(tokens.len(), s.clone())])
            .unwrap_or_default();
        self.insert_with_marks_and_salt(tokens, cache, marks, cache_salt);
    }

    /// [`insert`](Self::insert) for a hybrid model with periodic and/or tail
    /// recurrent checkpoints keyed by `(pos, state)` (`1 <= pos <= tokens.len()`).
    pub fn insert_with_marks(
        &mut self,
        tokens: &[u32],
        cache: &KVCache,
        marks: Vec<(usize, MambaCache)>,
    ) {
        self.insert_with_marks_and_salt(tokens, cache, marks, 0);
    }

    /// [`insert_with_marks`](Self::insert_with_marks) scoped to `cache_salt`.
    pub fn insert_with_marks_and_salt(
        &mut self,
        tokens: &[u32],
        cache: &KVCache,
        marks: Vec<(usize, MambaCache)>,
        cache_salt: u64,
    ) {
        self.insert_with_marks_internal(tokens, cache, marks, cache_salt, None, true);
    }

    /// Store the KV state of a prefilled prefix scoped to `cache_salt` and an
    /// optional multimodal `media_digest` (SHA-256 over image/video payloads).
    pub fn insert_with_media(
        &mut self,
        tokens: &[u32],
        cache: &KVCache,
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
    ) {
        self.insert_with_marks_internal(tokens, cache, Vec::new(), cache_salt, media_digest, true);
    }

    /// [`insert_with_marks_and_salt`](Self::insert_with_marks_and_salt) scoped to
    /// an optional multimodal `media_digest`.
    pub fn insert_with_marks_salt_and_media(
        &mut self,
        tokens: &[u32],
        cache: &KVCache,
        marks: Vec<(usize, MambaCache)>,
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
    ) {
        self.insert_with_marks_internal(tokens, cache, marks, cache_salt, media_digest, true);
    }

    /// Record an interior 4096-token grid save point (2048-token margin) inside
    /// a system+tools block ending at `block_end_tokens`, alongside a full-prompt
    /// save. Returns the saved interior token length if persisted.
    pub fn record_interior_save_point(
        &mut self,
        tokens: &[u32],
        cache: &KVCache,
        block_end_tokens: usize,
        marks: Vec<(usize, MambaCache)>,
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
    ) -> Option<usize> {
        self.record_interior_save_point_with(
            tokens,
            cache,
            block_end_tokens,
            crate::save_points::DEFAULT_SAVE_POINT_GRID,
            crate::save_points::DEFAULT_SAVE_POINT_MIN_MARGIN,
            marks,
            cache_salt,
            media_digest,
        )
    }

    /// Record an interior grid save point using explicit `grid` and `min_margin`
    /// parameters, alongside a full-prompt save. Persists directly to the SSD
    /// tier when enabled so changing the tail of a tool list still hits the
    /// interior checkpoint on restart or next request.
    #[allow(clippy::too_many_arguments)]
    pub fn record_interior_save_point_with(
        &mut self,
        tokens: &[u32],
        cache: &KVCache,
        block_end_tokens: usize,
        grid: usize,
        min_margin: usize,
        marks: Vec<(usize, MambaCache)>,
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
    ) -> Option<usize> {
        let save_point =
            crate::save_points::plan_system_tools_save_point(block_end_tokens, grid, min_margin)?;
        if save_point == 0 || save_point >= tokens.len() || cache.total_tokens() != tokens.len() {
            return None;
        }
        let cp_marks: Vec<(usize, MambaCache)> = if marks.is_empty() {
            Vec::new()
        } else {
            let filtered: Vec<(usize, MambaCache)> = marks
                .into_iter()
                .filter(|(pos, _)| *pos > 0 && *pos <= save_point)
                .collect();
            if !filtered.iter().any(|(pos, _)| *pos == save_point) {
                return None;
            }
            filtered
        };
        let mut trimmed = cache.fork();
        let cut = tokens.len() - save_point;
        if trimmed.rollback(cut) != cut {
            return None;
        }
        let prefix_tokens = &tokens[..save_point];
        let inserted_in_ram = self.insert_with_marks_internal(
            prefix_tokens,
            &trimmed,
            cp_marks.clone(),
            cache_salt,
            media_digest,
            true,
        );
        if inserted_in_ram.is_some()
            && let Some(disk) = &mut self.disk
        {
            let disk_ns = Self::disk_namespace_for(&self.model_namespace, cache_salt, media_digest);
            disk.store(prefix_tokens, &trimmed, &cp_marks, &disk_ns);
        }
        Some(save_point)
    }

    fn insert_with_marks_internal(
        &mut self,
        tokens: &[u32],
        cache: &KVCache,
        mut marks: Vec<(usize, MambaCache)>,
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
        allow_disk_only_if_disabled: bool,
    ) -> Option<u64> {
        if tokens.is_empty() || (self.max_entries == 0 && self.disk.is_none()) {
            return None;
        }
        // A hybrid model's first layers may keep no KV, so the tokens its
        // attention layers hold are the longest of any layer's.
        let held = cache.total_tokens();
        if held != tokens.len() {
            tracing::debug!(
                target = "pmetal_cache::prefix_cache",
                cache_tokens = held,
                token_len = tokens.len(),
                "skipping prefix save: the cache does not hold the tokens it was given"
            );
            return None;
        }

        marks.retain(|(pos, _)| *pos > 0 && *pos <= tokens.len());
        let mamba_num_layers = marks.first().map(|(_, s)| s.num_layers());

        // Preserve any prior marks for this exact `(tokens, namespace, salt, media, mamba_layers)`
        // entry at positions not supplied in this insert so retries never drop marks.
        let matching_old_id = self.radix.entries_at(tokens).iter().copied().find(|&id| {
            self.entries.get(&id).is_some_and(|e| {
                e.model_namespace == self.model_namespace
                    && e.cache_salt == cache_salt
                    && e.media_digest == media_digest
                    && e.mamba_num_layers == mamba_num_layers
            })
        });
        if let Some(old_id) = matching_old_id
            && let Some(old_entry) = self.entries.get(&old_id)
        {
            let new_positions: std::collections::HashSet<usize> =
                marks.iter().map(|(pos, _)| *pos).collect();
            for (pos, state) in &old_entry.recurrent_marks {
                if *pos > 0 && *pos <= tokens.len() && !new_positions.contains(pos) {
                    marks.push((*pos, state.clone()));
                }
            }
        }

        // Sort ascending; if duplicate positions occur, keep the last one supplied.
        let mut deduped: Vec<(usize, MambaCache)> = Vec::with_capacity(marks.len());
        marks.sort_by_key(|(pos, _)| *pos);
        for (pos, state) in marks {
            if let Some(last) = deduped.last_mut()
                && last.0 == pos
            {
                last.1 = state;
            } else {
                deduped.push((pos, state));
            }
        }
        let mark_positions: Vec<usize> = deduped.iter().map(|(pos, _)| *pos).collect();
        let disk_ns = Self::disk_namespace_for(&self.model_namespace, cache_salt, media_digest);

        if self.max_entries == 0 {
            if allow_disk_only_if_disabled && let Some(disk) = &mut self.disk {
                disk.store(tokens, cache, &deduped, &disk_ns);
            }
            return None;
        }

        let mut cached = cache.fork();
        let id = self.alloc_id();
        cached.freeze_shared_prefix(id);
        let marks_bytes: usize = deduped.iter().map(|(_, s)| s.memory_usage()).sum();
        let bytes = cached.memory_usage() + marks_bytes;
        // Never insert an entry into RAM that alone exceeds the byte budget —
        // spill directly to SSD if configured instead of wiping RAM.
        if self.max_bytes > 0 && bytes > self.max_bytes {
            tracing::debug!(
                target = "pmetal_cache::prefix_cache",
                entry_bytes = bytes,
                max_bytes = self.max_bytes,
                "skipping RAM prefix save: entry exceeds cache byte budget"
            );
            if allow_disk_only_if_disabled && let Some(disk) = &mut self.disk {
                disk.store(tokens, &cached, &deduped, &disk_ns);
            }
            return None;
        }

        if let Some(old_id) = matching_old_id {
            self.remove_entry(old_id, false);
        }

        let last_used = self.tick();
        let eligible = is_prefix_eligible(tokens, &mark_positions);
        self.current_bytes = self.current_bytes.saturating_add(bytes);
        self.entries.insert(
            id,
            Entry {
                tokens: tokens.to_vec(),
                model_namespace: self.model_namespace.clone(),
                cache_salt,
                media_digest,
                mamba_num_layers,
                cache: cached,
                recurrent_marks: deduped,
                mark_positions,
                last_used,
                bytes,
            },
        );
        self.lru.insert((last_used, id));
        self.radix.insert(tokens, id, eligible);
        self.evict_to_budget();
        Some(id)
    }

    fn evict_to_budget(&mut self) {
        while self.entries.len() > self.max_entries
            || (self.max_bytes > 0 && self.current_bytes > self.max_bytes)
        {
            let Some(&(_, oldest_id)) = self.lru.first() else {
                break;
            };
            if self.disk.is_none()
                && let Some(old) = self.entries.get(&oldest_id)
            {
                Self::record_diagnostic_prefix(
                    &mut self.evicted_prefixes,
                    &old.tokens,
                    old.cache_salt,
                    old.media_digest,
                );
            }
            self.remove_entry(oldest_id, true);
        }
    }

    /// Drop every entry from RAM and the SSD tier, returning `(ram_cleared, disk_cleared)`.
    pub fn flush(&mut self) -> (usize, usize) {
        let ram_cleared = self.entries.len();
        for entry in self.entries.values() {
            Self::record_diagnostic_prefix(
                &mut self.evicted_prefixes,
                &entry.tokens,
                entry.cache_salt,
                entry.media_digest,
            );
        }
        self.entries.clear();
        self.radix = RadixNode::default();
        self.lru.clear();
        self.current_bytes = 0;
        let disk_cleared = if let Some(disk) = &mut self.disk {
            disk.flush();
            let count = disk.len();
            disk.clear();
            count
        } else {
            0
        };
        (ram_cleared, disk_cleared)
    }

    /// Drop every entry (a model swap or adapter reload, say).
    pub fn clear(&mut self) {
        let _ = self.flush();
    }

    /// Change the limits, evicting down to them.
    pub fn set_limits(&mut self, max_entries: usize, max_bytes: usize) {
        self.max_entries = max_entries;
        self.max_bytes = max_bytes;
        self.evict_to_budget();
    }

    /// Number of cached prefixes.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Bytes the cached prefixes hold.
    pub fn bytes(&self) -> usize {
        self.current_bytes
    }

    /// The byte budget the cached prefixes may fill; 0 for none.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Lookups that found a prefix.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Lookups that found none.
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Hits over lookups, 0 before the first lookup.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::Array;

    fn config() -> KVCacheConfig {
        KVCacheConfig::new(2, 128, 4, 64)
    }

    fn cache_with_len(seq_len: usize) -> KVCache {
        let mut cache = KVCache::new(config());
        if seq_len > 0 {
            let k = Array::zeros_f32(&[1, 4, seq_len as i32, 64]);
            let v = Array::zeros_f32(&[1, 4, seq_len as i32, 64]);
            cache.update_and_fetch(0, &k, &v).unwrap();
            cache.update_and_fetch(1, &k, &v).unwrap();
        }
        cache
    }

    #[test]
    fn empty_cache_misses() {
        let mut pc = PrefixCache::new(8, 0);
        assert!(
            pc.find_longest_prefix(&[1, 2, 3], &config())
                .unwrap()
                .is_none()
        );
        assert_eq!((pc.hits(), pc.misses()), (0, 1));
    }

    #[test]
    fn a_request_extending_an_entry_reuses_all_of_it() {
        let mut pc = PrefixCache::new(8, 0);
        pc.insert(&[1, 2, 3, 4, 5, 6, 7, 8], &cache_with_len(8));
        let hit = pc
            .find_longest_prefix(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], &config())
            .unwrap()
            .expect("hit");
        assert_eq!(hit.prefix_len, 8);
        assert_eq!(hit.restored_cache.total_tokens(), 8);
        assert_eq!(pc.hits(), 1);
    }

    #[test]
    fn a_request_diverging_after_a_shared_prefix_reuses_the_shared_part() {
        let mut pc = PrefixCache::new(8, 0);
        pc.insert(&[1, 2, 3, 4, 5, 6], &cache_with_len(6));
        let hit = pc
            .find_longest_prefix(&[1, 2, 3, 9, 9], &config())
            .unwrap()
            .expect("the first three tokens are shared");
        assert_eq!(hit.prefix_len, 3);
        assert_eq!(hit.restored_cache.total_tokens(), 3);
        assert_eq!(hit.restored_cache.rope_offset_for(0), 3);
        assert_eq!(hit.restored_cache.rope_offset_for(1), 3);
    }

    #[test]
    fn a_request_equal_to_an_entry_leaves_one_token_to_run() {
        let mut pc = PrefixCache::new(8, 0);
        pc.insert(&[1, 2, 3], &cache_with_len(3));
        let hit = pc
            .find_longest_prefix(&[1, 2, 3], &config())
            .unwrap()
            .expect("two of three tokens are reusable");
        assert_eq!(hit.prefix_len, 2);
        assert_eq!(hit.restored_cache.total_tokens(), 2);
        // A single-token request has nothing to reuse.
        assert!(pc.find_longest_prefix(&[1], &config()).unwrap().is_none());
    }

    #[test]
    fn the_entry_sharing_the_most_tokens_wins() {
        let mut pc = PrefixCache::new(8, 0);
        pc.insert(&[1, 2], &cache_with_len(2));
        pc.insert(&[1, 2, 3, 4], &cache_with_len(4));
        pc.insert(&[1, 2, 3], &cache_with_len(3));
        let hit = pc
            .find_longest_prefix(&[1, 2, 3, 4, 5, 6], &config())
            .unwrap()
            .expect("hit");
        assert_eq!(hit.prefix_len, 4);
    }

    #[test]
    fn non_prefix_misses() {
        let mut pc = PrefixCache::new(8, 0);
        pc.insert(&[1, 2, 3], &cache_with_len(3));
        assert!(
            pc.find_longest_prefix(&[9, 8, 7, 6], &config())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn lru_eviction_drops_the_oldest() {
        let mut pc = PrefixCache::new(2, 0);
        let cache = cache_with_len(1);
        pc.insert(&[1], &cache);
        pc.insert(&[2], &cache);
        pc.insert(&[3], &cache);
        assert_eq!(pc.len(), 2);
        assert!(
            pc.find_longest_prefix(&[1, 99], &config())
                .unwrap()
                .is_none()
        );
        assert!(
            pc.find_longest_prefix(&[3, 99], &config())
                .unwrap()
                .is_some()
        );
    }

    fn state_with(layers: usize) -> MambaCache {
        let mut state = MambaCache::new(layers);
        for layer in 0..layers {
            let entry = state.get_mut(layer).unwrap();
            entry.conv_state = Some(Array::zeros_f32(&[1, 3, 8]));
            entry.set_ssm_state(Array::zeros_f32(&[1, 2, 4, 4]));
        }
        state
    }

    /// A hybrid entry carries the recurrent state of the end of its prompt,
    /// and serves only a request that begins with all of it.
    #[test]
    fn a_stateful_entry_serves_only_a_request_that_extends_all_of_it() {
        let mut pc = PrefixCache::new(8, 0);
        let state = state_with(3);
        pc.insert_with_state(&[1, 2, 3, 4], &cache_with_len(4), Some(&state));

        let hit = pc
            .find_longest_prefix(&[1, 2, 3, 4, 5, 6], &config())
            .unwrap()
            .expect("the request extends the entry");
        assert_eq!(hit.prefix_len, 4);
        assert_eq!(hit.restored_cache.total_tokens(), 4);
        let restored = hit.restored_state.expect("the state comes back");
        assert!(!restored.is_empty());
        assert!(
            !restored.sequence_key().belongs_to(&state),
            "the restored state is a sequence of its own"
        );

        // Diverging inside the entry, or equalling it, leaves nothing to
        // reuse: the state is not per-token and cannot be cut back.
        for incoming in [&[1u32, 2, 3, 9, 9][..], &[1, 2, 3, 4][..], &[1, 2][..]] {
            assert!(
                pc.find_longest_prefix(incoming, &config())
                    .unwrap()
                    .is_none(),
                "{incoming:?} should find nothing"
            );
        }
    }

    #[test]
    fn a_stateful_entry_counts_its_state_in_the_byte_budget() {
        let mut pc = PrefixCache::new(8, 0);
        pc.insert(&[1, 2, 3], &cache_with_len(3));
        let plain = pc.bytes();
        let state = state_with(3);
        let mut with_state = PrefixCache::new(8, 0);
        with_state.insert_with_state(&[1, 2, 3], &cache_with_len(3), Some(&state));
        assert_eq!(with_state.bytes(), plain + state.memory_usage());
        assert!(state.memory_usage() > 0);
    }

    #[test]
    fn a_lookup_refreshes_an_entry() {
        let mut pc = PrefixCache::new(2, 0);
        let cache = cache_with_len(1);
        pc.insert(&[1], &cache);
        pc.insert(&[2], &cache);
        assert!(
            pc.find_longest_prefix(&[1, 9], &config())
                .unwrap()
                .is_some()
        );
        pc.insert(&[3], &cache);
        assert!(
            pc.find_longest_prefix(&[1, 9], &config())
                .unwrap()
                .is_some()
        );
        assert!(
            pc.find_longest_prefix(&[2, 9], &config())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn the_byte_budget_evicts() {
        let mut sample = cache_with_len(8);
        sample.freeze_shared_prefix(0);
        let one = sample.memory_usage();
        let mut pc = PrefixCache::new(100, one * 2 + one / 2);
        for i in 0..4u32 {
            pc.insert(&[i; 8], &cache_with_len(8));
        }
        assert!(pc.len() <= 2, "{} entries over the byte budget", pc.len());
        assert!(pc.bytes() <= one * 2 + one / 2);
    }

    #[test]
    fn hit_rate_tracks_lookups() {
        let mut pc = PrefixCache::new(8, 0);
        pc.insert(&[1, 2, 3], &cache_with_len(3));
        let _ = pc.find_longest_prefix(&[1, 2, 3, 4], &config());
        let _ = pc.find_longest_prefix(&[9, 9, 9], &config());
        let _ = pc.find_longest_prefix(&[1, 2, 3, 5, 6], &config());
        assert_eq!((pc.hits(), pc.misses()), (2, 1));
        assert!((pc.hit_rate() - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn empty_tokens_and_a_disabled_cache_store_nothing() {
        let mut pc = PrefixCache::new(8, 0);
        pc.insert(&[], &cache_with_len(3));
        assert!(pc.is_empty());
        let mut off = PrefixCache::new(0, 0);
        off.insert(&[1, 2, 3], &cache_with_len(3));
        assert!(off.is_empty());
    }

    #[test]
    fn a_cache_that_does_not_hold_its_tokens_is_skipped() {
        let mut pc = PrefixCache::new(8, 0);
        pc.insert(&[1, 2, 3], &cache_with_len(8));
        assert!(pc.is_empty());
    }

    #[test]
    fn a_restored_fork_diverges_without_changing_the_stored_prefix() {
        let mut pc = PrefixCache::new(8, 0);
        pc.insert(&[1, 2], &cache_with_len(2));
        let mut hit = pc
            .find_longest_prefix(&[1, 2, 3], &config())
            .unwrap()
            .expect("hit");
        let k = Array::zeros_f32(&[1, 4, 1, 64]);
        hit.restored_cache.update_and_fetch(0, &k, &k).unwrap();
        hit.restored_cache.update_and_fetch(1, &k, &k).unwrap();
        assert_eq!(hit.restored_cache.seq_len(), 3);

        let again = pc
            .find_longest_prefix(&[1, 2, 4], &config())
            .unwrap()
            .expect("the stored prefix is intact");
        assert_eq!(again.prefix_len, 2);
        assert_eq!(again.restored_cache.seq_len(), 2);
    }

    #[test]
    fn a_mismatched_config_is_an_error() {
        let mut pc = PrefixCache::new(8, 0);
        pc.insert(&[1, 2, 3], &cache_with_len(3));
        let other = KVCacheConfig::new(2, 256, 4, 64);
        assert!(pc.find_longest_prefix(&[1, 2, 3, 4], &other).is_err());
    }

    #[test]
    fn set_limits_evicts_down_to_them() {
        let mut pc = PrefixCache::new(8, 0);
        let cache = cache_with_len(1);
        for i in 0..5u32 {
            pc.insert(&[i], &cache);
        }
        pc.set_limits(2, 0);
        assert_eq!(pc.len(), 2);
    }

    #[test]
    fn turboquant_caches_are_forked_whole() {
        // The compressed history is part of the entry: a hit restores it
        // as it was, not a dense copy.
        use crate::kv_cache::{CacheMode, TurboQuantConfig};
        let cfg = KVCacheConfig::new(2, 128, 4, 64).with_mode(CacheMode::TurboQuant {
            // No recent window: the history is quantized as it arrives.
            config: TurboQuantConfig::uniform(4, 3).with_recent_window(None),
        });
        let mut cache = KVCache::new(cfg.clone());
        // 24 tokens exceeds sink_tokens (4) + FRAME_MIN_TOKENS (16) so the
        // KeyFrame calibrates and cold compression activates.
        let k = Array::zeros_f32(&[1, 4, 24, 64]);
        cache.update_and_fetch(0, &k, &k).unwrap();
        cache.update_and_fetch(1, &k, &k).unwrap();
        assert!(cache.turboquant_compression_active());

        let mut pc = PrefixCache::new(8, 0);
        let prompt: Vec<u32> = (1..=24).collect();
        let mut query = prompt.clone();
        query.push(25);
        pc.insert(&prompt, &cache);
        let hit = pc.find_longest_prefix(&query, &cfg).unwrap().expect("hit");
        assert_eq!(hit.prefix_len, 24);
        assert!(hit.restored_cache.turboquant_compression_active());
        // A shorter shared prefix cuts the compressed history.
        let mut short_query: Vec<u32> = (1..=10).collect();
        short_query.extend([0, 0]);
        let hit = pc
            .find_longest_prefix(&short_query, &cfg)
            .unwrap()
            .expect("hit");
        assert_eq!(hit.prefix_len, 10);
        assert_eq!(hit.restored_cache.total_tokens(), 10);
    }

    #[test]
    fn turboquant_prefix_cache_spills_to_pmkv_ssd_and_survives_restart() {
        use crate::kv_cache::{CacheMode, TurboQuantConfig};
        use pmetal_runtime::compat::Dtype;

        let dir = tempfile::tempdir().unwrap();
        let cfg = KVCacheConfig::new(2, 256, 2, 32)
            .with_dtype(Dtype::Float16)
            .with_mode(CacheMode::TurboQuant {
                config: TurboQuantConfig::uniform(3, 3)
                    .with_sink_tokens(4)
                    .with_recent_window(Some(16)),
            });
        let seq_len = 64usize;
        let prompt: Vec<u32> = (1..=seq_len as u32).collect();
        let mut cache = KVCache::new(cfg.clone());
        let data: Vec<f32> = (0..2 * seq_len * 32)
            .map(|i| ((i as f32 * 0.031).sin()) * 0.8)
            .collect();
        let k = Array::from_f32_slice(&data, &[1, 2, seq_len as i32, 32])
            .as_dtype(Dtype::Float16.as_i32());
        let v = Array::from_f32_slice(&data, &[1, 2, seq_len as i32, 32])
            .as_dtype(Dtype::Float16.as_i32());
        cache.update_and_fetch(0, &k, &v).unwrap();
        cache.update_and_fetch(1, &k, &v).unwrap();
        assert!(cache.turboquant_compression_active());
        let (ref_k0, ref_v0) = cache.get(0).unwrap();
        let ref_k0_vec = crate::test_utils::to_f32_vec_eval(&ref_k0);
        let ref_v0_vec = crate::test_utils::to_f32_vec_eval(&ref_v0);

        // Zero-RAM SSD-only PrefixCache (`max_entries == 0` with disk tier).
        {
            let mut pc = PrefixCache::new(0, 0);
            pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
            pc.insert(&prompt, &cache);
            assert_eq!(pc.disk_len(), 1);
            assert!(pc.disk_bytes() > 0);
        }

        // Fresh process restart restores compressed TurboQuant KV directly from SSD.
        let mut pc2 = PrefixCache::new(0, 0);
        pc2.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
        assert_eq!(pc2.disk_len(), 1);
        let mut query = prompt.clone();
        query.push(999);
        let hit = pc2
            .find_longest_prefix(&query, &cfg)
            .unwrap()
            .expect("SSD TurboQuant hit");
        assert_eq!(hit.prefix_len, seq_len);
        assert_eq!(pc2.disk_hits(), 1);
        assert!(hit.restored_cache.turboquant_compression_active());
        let (got_k0, got_v0) = hit.restored_cache.get(0).unwrap();
        assert_eq!(crate::test_utils::to_f32_vec_eval(&got_k0), ref_k0_vec);
        assert_eq!(crate::test_utils::to_f32_vec_eval(&got_v0), ref_v0_vec);

        // Shorter shared prefix rolls back restored TurboQuant cleanly.
        let mut short_query: Vec<u32> = (1..=20).collect();
        short_query.push(7777);
        let short_hit = pc2
            .find_longest_prefix(&short_query, &cfg)
            .unwrap()
            .expect("short prefix hit");
        assert_eq!(short_hit.prefix_len, 20);
        assert_eq!(short_hit.restored_cache.total_tokens(), 20);
    }

    #[test]
    fn oversized_entry_does_not_wipe_existing_cache() {
        let big_cfg = KVCacheConfig::new(2, 1024, 4, 64);
        let make = |n: usize| {
            let mut c = KVCache::new(big_cfg.clone());
            let k = Array::zeros_f32(&[1, 4, n as i32, 64]);
            c.update_and_fetch(0, &k, &k).unwrap();
            c.update_and_fetch(1, &k, &k).unwrap();
            c
        };
        let small = make(2); // allocates 1 chunk (256 tokens)
        let big = make(600); // allocates 3 chunks (768 tokens)
        let small_bytes = small.memory_usage();
        let big_bytes = big.memory_usage();
        assert!(big_bytes > small_bytes * 2);

        let mut pc = PrefixCache::new(8, small_bytes * 2);
        pc.insert(&[1, 2], &small);
        assert_eq!(pc.len(), 1);

        // Inserting an entry larger than max_bytes must be skipped, leaving the
        // existing cached prefix intact.
        let big_tokens: Vec<u32> = (10..610).collect();
        pc.insert(&big_tokens, &big);
        assert_eq!(pc.len(), 1);
        assert!(
            pc.find_longest_prefix(&[1, 2, 3], &big_cfg)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn radix_tree_handles_many_branching_prefixes_and_eviction() {
        let cfg = config();
        let mut pc = PrefixCache::new(64, 0);

        // Insert 64 branching prefixes sharing a common system prompt [10, 20, 30, 40]
        // plus per-group sub-prefixes.
        let c8 = cache_with_len(8);
        let c6 = cache_with_len(6);
        for g in 0..8u32 {
            for b in 0..8u32 {
                let tokens = vec![10, 20, 30, 40, 100 + g, 200 + b, 300 + g, 400 + b];
                pc.insert(&tokens, &c8);
            }
        }
        assert_eq!(pc.len(), 64);

        // Exact extension of one leaf matches all 8 tokens.
        let hit = pc
            .find_longest_prefix(&[10, 20, 30, 40, 103, 205, 303, 405, 999], &cfg)
            .unwrap()
            .expect("leaf extension hit");
        assert_eq!(hit.prefix_len, 8);

        // Diverging inside the shared group branch matches 5 tokens (system + group).
        let hit = pc
            .find_longest_prefix(&[10, 20, 30, 40, 103, 888, 999], &cfg)
            .unwrap()
            .expect("mid-edge divergence hit");
        assert_eq!(hit.prefix_len, 5);

        // Diverging right after the system prompt matches 4 tokens.
        let hit = pc
            .find_longest_prefix(&[10, 20, 30, 40, 777, 888], &cfg)
            .unwrap()
            .expect("system prompt hit");
        assert_eq!(hit.prefix_len, 4);

        // Inserting a shorter prefix splits an existing compressed edge cleanly.
        pc.insert(&[10, 20, 30, 40, 103, 205], &c6);
        assert_eq!(pc.len(), 64); // oldest evicted

        // Evicting down to 0 leaves the radix tree completely empty.
        pc.set_limits(0, 0);
        assert!(pc.is_empty());
        assert!(pc.lru.is_empty());
    }

    #[test]
    fn hybrid_periodic_marks_serve_diverged_prompts() {
        let cfg = config();
        let make = |n: usize| {
            let mut c = KVCache::new(cfg.clone());
            let k = Array::zeros_f32(&[1, 4, n as i32, 64]);
            c.update_and_fetch(0, &k, &k).unwrap();
            c.update_and_fetch(1, &k, &k).unwrap();
            c
        };
        let state_at = |marker: f32| {
            let mut s = MambaCache::new(2);
            s.get_mut(0)
                .unwrap()
                .set_ssm_state(Array::from_slice(&[marker; 4], &[1, 1, 2, 2]));
            s
        };

        let prompt: Vec<u32> = (1..=128).collect();
        let marks = vec![
            (32, state_at(32.0)),
            (64, state_at(64.0)),
            (96, state_at(96.0)),
            (128, state_at(128.0)),
        ];

        let mut pc = PrefixCache::new(8, 0);
        pc.insert_with_marks(&prompt, &make(128), marks);

        // Prompt diverging after 80 tokens hits mark 64.
        let mut query: Vec<u32> = (1..=80).collect();
        query.extend([999, 1000]);
        let hit = pc
            .find_longest_prefix(&query, &cfg)
            .unwrap()
            .expect("periodic mark hit");
        assert_eq!(hit.prefix_len, 64);
        assert_eq!(hit.restored_cache.total_tokens(), 64);
        let restored = hit.restored_state.expect("mamba state restored");
        let vals =
            crate::test_utils::to_f32_vec_eval(restored.get(0).unwrap().get_ssm_state().unwrap());
        assert_eq!(vals, vec![64.0; 4]);
    }

    #[test]
    fn hybrid_tail_mark_serves_retry_or_rephrased_question() {
        let cfg = config();
        let make = |n: usize| {
            let mut c = KVCache::new(cfg.clone());
            let k = Array::zeros_f32(&[1, 4, n as i32, 64]);
            c.update_and_fetch(0, &k, &k).unwrap();
            c.update_and_fetch(1, &k, &k).unwrap();
            c
        };
        let state_at = |marker: f32| {
            let mut s = MambaCache::new(2);
            s.get_mut(0)
                .unwrap()
                .set_ssm_state(Array::from_slice(&[marker; 4], &[1, 1, 2, 2]));
            s
        };

        let prompt: Vec<u32> = (1..=64).collect();
        let marks = vec![
            (48, state_at(48.0)), // tail mark (len - 16)
            (63, state_at(63.0)), // len - 1 retry mark
            (64, state_at(64.0)),
        ];

        let mut pc = PrefixCache::new(8, 0);
        pc.insert_with_marks(&prompt, &make(64), marks);

        // Retry with the exact same 64-token prompt hits len - 1 (63 tokens).
        let retry = pc
            .find_longest_prefix(&prompt, &cfg)
            .unwrap()
            .expect("retry hit");
        assert_eq!(retry.prefix_len, 63);
        let s63 = crate::test_utils::to_f32_vec_eval(
            retry
                .restored_state
                .unwrap()
                .get(0)
                .unwrap()
                .get_ssm_state()
                .unwrap(),
        );
        assert_eq!(s63, vec![63.0; 4]);

        // Re-phrased closing question after token 52 hits the tail mark at 48.
        let mut rephrased: Vec<u32> = (1..=52).collect();
        rephrased.extend([700, 701, 702]);
        let hit = pc
            .find_longest_prefix(&rephrased, &cfg)
            .unwrap()
            .expect("tail mark hit");
        assert_eq!(hit.prefix_len, 48);
        let s48 = crate::test_utils::to_f32_vec_eval(
            hit.restored_state
                .unwrap()
                .get(0)
                .unwrap()
                .get_ssm_state()
                .unwrap(),
        );
        assert_eq!(s48, vec![48.0; 4]);
    }

    #[test]
    fn ssd_disk_tier_spills_promotes_survives_restart_and_evicts() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config();
        let make = |fill: f32, seq_len: usize| {
            let mut c = KVCache::new(cfg.clone());
            let k = Array::from_slice(&vec![fill; 4 * seq_len * 64], &[1, 4, seq_len as i32, 64]);
            let v = Array::from_slice(
                &vec![fill * 2.0; 4 * seq_len * 64],
                &[1, 4, seq_len as i32, 64],
            );
            c.update_and_fetch(0, &k, &v).unwrap();
            c.update_and_fetch(1, &k, &v).unwrap();
            c
        };
        let state_at = |marker: f32| {
            let mut s = MambaCache::new(2);
            s.get_mut(0)
                .unwrap()
                .set_ssm_state(Array::from_slice(&[marker; 4], &[1, 1, 2, 2]));
            s
        };

        // 1. Spill from RAM (max_entries = 1) to SSD tier, including hybrid marks.
        {
            let mut pc = PrefixCache::new(1, 0);
            pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();

            let p1: Vec<u32> = (10..26).collect(); // 16 tokens
            pc.insert_with_marks(
                &p1,
                &make(3.5, 16),
                vec![(8, state_at(8.0)), (16, state_at(16.0))],
            );
            let p2: Vec<u32> = (100..116).collect(); // 16 tokens, evicts p1 to SSD
            pc.insert(&p2, &make(7.0, 16));

            assert_eq!(pc.len(), 1);
            assert_eq!(pc.disk_len(), 1);
            assert!(pc.disk_bytes() > 0);

            // Lookup diverged prompt from spilled p1 -> restores from SSD mark 8 and promotes.
            let mut query: Vec<u32> = (10..22).collect();
            query.extend([999, 998]);
            let hit = pc
                .find_longest_prefix(&query, &cfg)
                .unwrap()
                .expect("disk tier hit");
            assert_eq!(hit.prefix_len, 8);
            assert_eq!(pc.disk_hits(), 1);
            assert_eq!(hit.restored_cache.total_tokens(), 8);
            let s8 = crate::test_utils::to_f32_vec_eval(
                hit.restored_state
                    .unwrap()
                    .get(0)
                    .unwrap()
                    .get_ssm_state()
                    .unwrap(),
            );
            assert_eq!(s8, vec![8.0; 4]);
            let (k0, _v0) = hit.restored_cache.get(0).unwrap();
            assert_eq!(crate::test_utils::to_f32_vec_eval(&k0)[0], 3.5);
        }

        // 2. Cold restart against the same directory still sees both spilled entries on disk
        // (`p1` spilled on `p2` insert, and `p2` spilled when `p1` promoted back to RAM).
        {
            let mut pc = PrefixCache::new(4, 0);
            pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
            assert_eq!(pc.disk_len(), 2);
            let mut full_q: Vec<u32> = (10..26).collect();
            full_q.push(999);
            let hit = pc
                .find_longest_prefix(&full_q, &cfg)
                .unwrap()
                .expect("hit after cold restart");
            assert_eq!(hit.prefix_len, 16);
            assert_eq!(pc.disk_hits(), 1);
        }

        // 3. Enforce small disk byte budget -> oldest disk entry is evicted from SSD.
        {
            let one_bytes = {
                let mut pc_measure = PrefixCache::new(1, 0);
                let d2 = tempfile::tempdir().unwrap();
                pc_measure
                    .enable_disk_tier(d2.path().to_path_buf(), 0)
                    .unwrap();
                pc_measure.insert(&(300..316).collect::<Vec<_>>(), &make(1.0, 16));
                pc_measure.insert(&(400..416).collect::<Vec<_>>(), &make(2.0, 16));
                pc_measure.disk_bytes()
            };
            let eviction_dir = tempfile::tempdir().unwrap();
            let mut pc = PrefixCache::new(1, 0);
            pc.enable_disk_tier(eviction_dir.path().to_path_buf(), one_bytes)
                .unwrap();
            pc.insert(&(1..=16).collect::<Vec<_>>(), &make(1.0, 16));
            pc.insert(&(101..=116).collect::<Vec<_>>(), &make(2.0, 16));
            pc.insert(&(201..=216).collect::<Vec<_>>(), &make(3.0, 16));
            assert_eq!(pc.disk_len(), 1);
            assert!(pc.disk_bytes() <= one_bytes);
        }
    }

    #[test]
    fn namespace_and_hybrid_isolation_prevent_cross_model_corruption_and_false_hits() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config();
        let prompt: Vec<u32> = (1..=12).collect();

        let make = |n: usize| {
            let mut c = KVCache::new(cfg.clone());
            let k = Array::zeros_f32(&[1, 4, n as i32, 64]);
            c.update_and_fetch(0, &k, &k).unwrap();
            c.update_and_fetch(1, &k, &k).unwrap();
            c
        };
        let state = state_with(2);

        // Save hybrid prompt under namespace A.
        let mut pc = PrefixCache::new(1, 0).with_model_namespace("model_a|fp8=false");
        pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
        pc.insert_with_state(&prompt, &make(12), Some(&state));

        // Same prompt + pure-attention lookup (`None`) MUST miss and NOT increment hits.
        let hits_before = pc.hits();
        let query = (1..=14).collect::<Vec<_>>();
        assert!(
            pc.find_longest_prefix_for(&query, &cfg, None)
                .unwrap()
                .is_none()
        );
        assert_eq!(pc.hits(), hits_before);

        // Switching namespace to model B isolates RAM and SSD lookup even for identical tokens.
        pc.set_model_namespace("model_b|fp8=false");
        assert!(
            pc.find_longest_prefix_for(&query, &cfg, Some(2))
                .unwrap()
                .is_none()
        );
        pc.insert(&prompt, &make(12));
        // Now switching back to model A promotes A's hybrid entry cleanly without colliding on radix.
        pc.set_model_namespace("model_a|fp8=false");
        let hit = pc
            .find_longest_prefix_for(&query, &cfg, Some(2))
            .unwrap()
            .expect("model A hybrid entry restored from SSD");
        assert_eq!(hit.prefix_len, 12);
        assert!(hit.restored_state.is_some());
    }

    #[test]
    fn opening_disk_cache_preserves_unrelated_files() {
        let dir = tempfile::tempdir().unwrap();
        let files = [
            "model.safetensors",
            "config.json",
            "manifest.json",
            "download.partial",
            "other.tmp.json",
        ];
        for name in files {
            std::fs::write(dir.path().join(name), b"keep").unwrap();
        }
        let mut pc = PrefixCache::new(1, 0);
        pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
        assert_eq!(pc.disk_len(), 0);
        for name in files {
            assert_eq!(std::fs::read(dir.path().join(name)).unwrap(), b"keep");
        }
    }

    #[test]
    fn corrupt_disk_entry_is_evicted_and_preserves_marks_across_retry() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config();
        let make = |n: usize| {
            let mut c = KVCache::new(cfg.clone());
            let k = Array::zeros_f32(&[1, 4, n as i32, 64]);
            c.update_and_fetch(0, &k, &k).unwrap();
            c.update_and_fetch(1, &k, &k).unwrap();
            c
        };
        let state_at = |marker: f32| {
            let mut s = MambaCache::new(2);
            s.get_mut(0)
                .unwrap()
                .set_ssm_state(Array::from_slice(&[marker; 4], &[1, 1, 2, 2]));
            s
        };

        // Clean up only artifacts matching the cache's filename convention.
        let digest = "a".repeat(64);
        let artifacts = ["tmp.pmkv", "tmp.safetensors", "tmp.json", "partial", "pmkv"]
            .map(|ext| dir.path().join(format!("{digest}.{ext}")));
        for path in &artifacts {
            std::fs::write(path, b"junk").unwrap();
        }

        let mut pc = PrefixCache::new(1, 0);
        pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
        assert!(artifacts.iter().all(|path| !path.exists()));

        // Hybrid mark preservation on retry (insert with partial mark list doesn't lose older marks).
        let prompt: Vec<u32> = (1..=32).collect();
        pc.insert_with_marks(
            &prompt,
            &make(32),
            vec![
                (16, state_at(16.0)),
                (31, state_at(31.0)),
                (32, state_at(32.0)),
            ],
        );
        // Simulate retry re-inserting only the new boundary mark (32): marks 16 & 31 survive!
        pc.insert_with_marks(&prompt, &make(32), vec![(32, state_at(32.0))]);
        let hit = pc
            .find_longest_prefix_for(&prompt, &cfg, Some(2))
            .unwrap()
            .expect("retry hit");
        assert_eq!(hit.prefix_len, 31);
        assert_eq!(hit.preserved_marks.len(), 2);

        // Corrupt the payload of an evicted `.pmkv` file -> lookup evicts it instead of failing.
        pc.insert(&(100..116).collect::<Vec<_>>(), &make(16)); // evicts prompt to SSD
        for entry in std::fs::read_dir(dir.path()).unwrap().flatten() {
            if entry.path().extension().and_then(|s| s.to_str()) == Some("pmkv") {
                let mut bytes = std::fs::read(entry.path()).unwrap();
                let last = bytes.len() - 1;
                bytes[last] ^= 0xff;
                std::fs::write(entry.path(), bytes).unwrap();
            }
        }
        assert_eq!(pc.disk_len(), 1);
        assert!(
            pc.find_longest_prefix_for(&prompt, &cfg, Some(2))
                .unwrap()
                .is_none()
        );
        assert_eq!(pc.disk_len(), 0);
    }

    #[test]
    fn async_disk_tier_spills_flushes_reloads_and_survives_restart() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config();
        let make = |fill: f32, seq_len: usize| {
            let mut c = KVCache::new(cfg.clone());
            let k = Array::from_slice(&vec![fill; 4 * seq_len * 64], &[1, 4, seq_len as i32, 64]);
            let v = Array::from_slice(
                &vec![fill * 2.0; 4 * seq_len * 64],
                &[1, 4, seq_len as i32, 64],
            );
            c.update_and_fetch(0, &k, &v).unwrap();
            c.update_and_fetch(1, &k, &v).unwrap();
            c
        };
        let state_at = |marker: f32| {
            let mut s = MambaCache::new(2);
            s.get_mut(0)
                .unwrap()
                .set_ssm_state(Array::from_slice(&[marker; 4], &[1, 1, 2, 2]));
            s
        };

        {
            let mut pc = PrefixCache::new(1, 0);
            pc.enable_disk_tier_async(
                dir.path().to_path_buf(),
                0,
                crate::DEFAULT_MAX_INFLIGHT_WRITES,
            )
            .unwrap();

            let p1: Vec<u32> = (10..26).collect();
            pc.insert_with_marks(
                &p1,
                &make(3.5, 16),
                vec![(8, state_at(8.0)), (16, state_at(16.0))],
            );
            let p2: Vec<u32> = (100..116).collect();
            pc.insert(&p2, &make(7.0, 16));

            pc.flush_disk_tier();
            assert_eq!(pc.pending_disk_writes(), 0);
            assert_eq!(pc.dropped_disk_writes(), 0);
            assert_eq!(pc.len(), 1);
            assert_eq!(pc.disk_len(), 1);
            assert!(pc.disk_bytes() > 0);

            let mut query: Vec<u32> = (10..22).collect();
            query.extend([999, 998]);
            let hit = pc
                .find_longest_prefix(&query, &cfg)
                .unwrap()
                .expect("async disk tier hit");
            assert_eq!(hit.prefix_len, 8);
            assert_eq!(pc.disk_hits(), 1);
            assert_eq!(hit.restored_cache.total_tokens(), 8);
            let s8 = crate::test_utils::to_f32_vec_eval(
                hit.restored_state
                    .unwrap()
                    .get(0)
                    .unwrap()
                    .get_ssm_state()
                    .unwrap(),
            );
            assert_eq!(s8, vec![8.0; 4]);
            let (k0, _v0) = hit.restored_cache.get(0).unwrap();
            assert_eq!(crate::test_utils::to_f32_vec_eval(&k0)[0], 3.5);
        }

        // Cold restart against the same directory reloads both spilled entries cleanly.
        {
            let mut pc = PrefixCache::new(4, 0);
            pc.enable_disk_tier_async(dir.path().to_path_buf(), 0, 2)
                .unwrap();
            assert_eq!(pc.disk_len(), 2);
            let mut full_q: Vec<u32> = (10..26).collect();
            full_q.push(999);
            let hit = pc
                .find_longest_prefix(&full_q, &cfg)
                .unwrap()
                .expect("hit after async cold restart");
            assert_eq!(hit.prefix_len, 16);
            assert_eq!(pc.disk_hits(), 1);
        }
    }

    #[test]
    fn async_disk_tier_enforces_backpressure_and_drop_drains_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config();
        let make = |fill: f32, seq_len: usize| {
            let mut c = KVCache::new(cfg.clone());
            let k = Array::from_slice(&vec![fill; 4 * seq_len * 64], &[1, 4, seq_len as i32, 64]);
            let v = Array::from_slice(&vec![fill; 4 * seq_len * 64], &[1, 4, seq_len as i32, 64]);
            c.update_and_fetch(0, &k, &v).unwrap();
            c.update_and_fetch(1, &k, &v).unwrap();
            c
        };

        let in_mem;
        let dropped;
        {
            let mut pc = PrefixCache::new(1, 0);
            pc.enable_disk_tier_async(dir.path().to_path_buf(), 0, 1)
                .unwrap();
            for base in 0..16u32 {
                let prompt: Vec<u32> = (base * 100..base * 100 + 16).collect();
                pc.insert(&prompt, &make(base as f32 + 1.0, 16));
            }
            in_mem = pc.len();
            dropped = pc.dropped_disk_writes() as usize;
            // Drop immediately without explicit flush; worker must drain cleanly.
        }

        // No leftover temp artifacts on disk after Drop.
        for entry in std::fs::read_dir(dir.path()).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".tmp."),
                "unexpected leftover temp file after async drop: {name}"
            );
        }

        // Reopening synchronously recovers every evicted, non-dropped entry.
        let mut pc = PrefixCache::new(4, 0);
        pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
        assert_eq!(in_mem, 1);
        assert_eq!(in_mem + pc.disk_len() + dropped, 16);
    }

    #[test]
    fn async_disk_tier_replacement_preserves_new_files_and_lru_order() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config();
        let make = |fill: f32, seq_len: usize| {
            let mut c = KVCache::new(cfg.clone());
            let k = Array::from_slice(&vec![fill; 4 * seq_len * 64], &[1, 4, seq_len as i32, 64]);
            let v = Array::from_slice(
                &vec![fill * 2.0; 4 * seq_len * 64],
                &[1, 4, seq_len as i32, 64],
            );
            c.update_and_fetch(0, &k, &v).unwrap();
            c.update_and_fetch(1, &k, &v).unwrap();
            c
        };
        let state_at = |marker: f32| {
            let mut s = MambaCache::new(2);
            s.get_mut(0)
                .unwrap()
                .set_ssm_state(Array::from_slice(&[marker; 4], &[1, 1, 2, 2]));
            s
        };

        let p1: Vec<u32> = (10..26).collect();
        let p2: Vec<u32> = (100..116).collect();
        let p3: Vec<u32> = (200..216).collect();

        {
            let mut pc = PrefixCache::new(1, 0);
            pc.enable_disk_tier_async(dir.path().to_path_buf(), 0, 8)
                .unwrap();
            // Spill p1 with 1 mark, then p2, then replace p1 with richer marks and spill again.
            pc.insert_with_marks(&p1, &make(1.0, 16), vec![(8, state_at(8.0))]);
            pc.insert(&p2, &make(2.0, 16));
            pc.flush_disk_tier();
            assert_eq!(pc.disk_len(), 1);

            pc.insert_with_marks(
                &p1,
                &make(1.0, 16),
                vec![(8, state_at(8.0)), (12, state_at(12.0))],
            );
            pc.insert(&p3, &make(3.0, 16));
            pc.flush_disk_tier();

            assert_eq!(pc.disk_len(), 2);
        }

        // `.pmkv` containers on disk must record monotonically increasing non-zero `last_used`
        // values in their variable headers, and the richer `p1` container must be present.
        let mut last_used_values = Vec::new();
        let mut max_file_bytes = 0usize;
        for entry in std::fs::read_dir(dir.path()).unwrap().flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("pmkv") {
                let raw = std::fs::read(&path).unwrap();
                max_file_bytes = max_file_bytes.max(raw.len());
                let mut fixed = [0u8; crate::pmkv::FIXED_HEADER_LEN];
                fixed.copy_from_slice(&raw[..crate::pmkv::FIXED_HEADER_LEN]);
                let hdr = crate::pmkv::FixedHeader::decode(&fixed).unwrap();
                let meta = crate::pmkv::decode_var_header(
                    &raw[crate::pmkv::FIXED_HEADER_LEN..hdr.header_len as usize],
                    hdr.var_crc32c,
                )
                .unwrap();
                assert!(
                    meta.last_used > 0,
                    "expected non-zero last_used in {}",
                    path.display()
                );
                last_used_values.push(meta.last_used);
            }
        }
        assert_eq!(last_used_values.len(), 2);
        last_used_values.sort_unstable();
        assert!(last_used_values[0] < last_used_values[1]);

        // Reopen with budget for 1 entry -> cold LRU order evicts oldest (`p2`) and preserves newest (`p1`).
        let mut pc = PrefixCache::new(1, 0);
        pc.enable_disk_tier(dir.path().to_path_buf(), max_file_bytes)
            .unwrap();
        assert_eq!(pc.disk_len(), 1);
        let mut q1 = (10..24).collect::<Vec<u32>>();
        q1.push(999);
        let hit1 = pc
            .find_longest_prefix(&q1, &cfg)
            .unwrap()
            .expect("richer p1 must survive replacement and cold LRU eviction");
        assert_eq!(hit1.prefix_len, 12);
    }

    #[test]
    fn cache_salt_isolates_identical_prefixes_in_ram_and_disk() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config();
        let mut pc = PrefixCache::new(4, 0).with_model_namespace("shared-model");
        pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();

        let prompt: Vec<u32> = vec![10, 20, 30, 40, 50, 60];
        let query: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 70];
        let salt_a: u64 = 0x1111_2222_3333_4444;
        let salt_b: u64 = 0xaaaa_bbbb_cccc_dddd;

        pc.insert_with_salt(&prompt, &cache_with_len(6), salt_a);

        // Tenant A hits its own prefix.
        let hit_a = pc
            .lookup_with_diagnostics(&query, &cfg, None, salt_a)
            .unwrap();
        assert_eq!(hit_a.why, CacheWhy::Hit);
        assert_eq!(hit_a.hit.expect("tenant A hit").prefix_len, 6);

        // Tenant B querying the exact same tokens MUST miss with SaltMismatch.
        let miss_b = pc
            .lookup_with_diagnostics(&query, &cfg, None, salt_b)
            .unwrap();
        assert!(miss_b.hit.is_none());
        assert_eq!(miss_b.why, CacheWhy::SaltMismatch);

        // Unsalted caller (salt 0) MUST also miss with SaltMismatch.
        let miss_zero = pc.lookup_with_diagnostics(&query, &cfg, None, 0).unwrap();
        assert!(miss_zero.hit.is_none());
        assert_eq!(miss_zero.why, CacheWhy::SaltMismatch);

        // Tenant B inserts the same tokens under its own salt; both coexist in RAM.
        pc.insert_with_salt(&prompt, &cache_with_len(6), salt_b);
        assert_eq!(pc.len(), 2);
        assert_eq!(
            pc.lookup_with_diagnostics(&query, &cfg, None, salt_b)
                .unwrap()
                .why,
            CacheWhy::Hit
        );

        // Spill both entries to SSD and verify disk tier keeps salt_a and salt_b isolated.
        pc.set_limits(0, 0);
        assert_eq!(pc.len(), 0);
        assert_eq!(pc.disk_len(), 2);
        let salt_c: u64 = 0x9999_8888_7777_6666;
        assert!(
            pc.find_longest_prefix_with_salt(&query, &cfg, None, salt_c)
                .unwrap()
                .is_none()
        );
        pc.set_limits(4, 0);
        let promoted_a = pc
            .lookup_with_diagnostics(&query, &cfg, None, salt_a)
            .unwrap();
        assert_eq!(promoted_a.why, CacheWhy::Hit);
        assert_eq!(promoted_a.hit.unwrap().prefix_len, 6);
    }

    #[test]
    fn cache_why_reports_disabled_short_evicted_adapter_mismatch_and_flush() {
        let cfg = config();

        // 1. Disabled cache -> CacheWhy::Disabled.
        let mut disabled = PrefixCache::new(0, 0);
        let out = disabled
            .lookup_with_diagnostics(&[1, 2, 3], &cfg, None, 0)
            .unwrap();
        assert!(out.hit.is_none());
        assert_eq!(out.why, CacheWhy::Disabled);

        // 2. LengthTooShort (< 2 tokens).
        let mut pc = PrefixCache::new(1, 0).with_model_namespace("model|adapter=none");
        let short = pc.lookup_with_diagnostics(&[42], &cfg, None, 0).unwrap();
        assert!(short.hit.is_none());
        assert_eq!(short.why, CacheWhy::LengthTooShort);

        // 3. NoPrefix on cold empty cache.
        let cold = pc
            .lookup_with_diagnostics(&[1, 2, 3, 4], &cfg, None, 0)
            .unwrap();
        assert!(cold.hit.is_none());
        assert_eq!(cold.why, CacheWhy::NoPrefix);

        // 4. Evicted after LRU eviction (only visible to the same salt).
        pc.insert_with_salt(&[1, 2, 3, 4], &cache_with_len(4), 7);
        pc.insert_with_salt(&[10, 20, 30, 40], &cache_with_len(4), 7);
        let ev = pc
            .lookup_with_diagnostics(&[1, 2, 3, 4, 5], &cfg, None, 7)
            .unwrap();
        assert!(ev.hit.is_none());
        assert_eq!(ev.why, CacheWhy::Evicted);
        // Different salt must not observe another tenant's eviction.
        let other = pc
            .lookup_with_diagnostics(&[1, 2, 3, 4, 5], &cfg, None, 8)
            .unwrap();
        assert_eq!(other.why, CacheWhy::NoPrefix);

        // 5. AdapterMismatch after switching model/adapter namespace.
        pc.set_model_namespace("model|adapter=sql-lora");
        let adapter_miss = pc
            .lookup_with_diagnostics(&[10, 20, 30, 40, 50], &cfg, None, 7)
            .unwrap();
        assert!(adapter_miss.hit.is_none());
        assert_eq!(adapter_miss.why, CacheWhy::AdapterMismatch);

        // 6. flush() clears RAM + disk and reports counts.
        let dir = tempfile::tempdir().unwrap();
        pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
        pc.insert_with_salt(&[5, 6, 7, 8], &cache_with_len(4), 1);
        pc.insert_with_salt(&[50, 60, 70, 80], &cache_with_len(4), 1); // spills first to disk
        assert_eq!(pc.len(), 1);
        assert_eq!(pc.disk_len(), 1);
        let (ram_cleared, disk_cleared) = pc.flush();
        assert_eq!((ram_cleared, disk_cleared), (1, 1));
        assert!(pc.is_empty());
        assert_eq!(pc.disk_len(), 0);
        // Round-trip u8 encoding for every CacheWhy variant.
        for variant in [
            CacheWhy::Hit,
            CacheWhy::Disabled,
            CacheWhy::LengthTooShort,
            CacheWhy::SaltMismatch,
            CacheWhy::AdapterMismatch,
            CacheWhy::Evicted,
            CacheWhy::NoPrefix,
        ] {
            assert_eq!(CacheWhy::from_u8(variant.to_u8()), Some(variant));
            assert!(!variant.as_str().is_empty());
        }
    }

    #[test]
    fn vlm_media_digest_isolates_identical_tokens_in_ram_and_disk() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config();
        let make = |fill: f32, seq_len: usize| {
            let mut c = KVCache::new(cfg.clone());
            let k = Array::from_slice(&vec![fill; 4 * seq_len * 64], &[1, 4, seq_len as i32, 64]);
            let v = Array::from_slice(&vec![fill; 4 * seq_len * 64], &[1, 4, seq_len as i32, 64]);
            c.update_and_fetch(0, &k, &v).unwrap();
            c.update_and_fetch(1, &k, &v).unwrap();
            c
        };

        let mut pc = PrefixCache::new(8, 0).with_model_namespace("vlm-model");
        pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();

        let tokens: Vec<u32> = vec![151_655, 151_655, 151_655, 10, 20, 30];
        let query: Vec<u32> = vec![151_655, 151_655, 151_655, 10, 20, 30, 40];
        let img_a = Some([0x11u8; 32]);
        let img_b = Some([0x22u8; 32]);
        let img_c = Some([0x33u8; 32]);

        pc.insert_with_media(&tokens, &make(1.0, 6), 7, img_a);
        pc.insert_with_media(&tokens, &make(2.0, 6), 7, img_b);
        pc.insert_with_media(&tokens, &make(3.0, 6), 7, None);
        assert_eq!(pc.len(), 3);

        // Each media digest (and text-only `None`) restores strictly its own KV state.
        for (digest, expected_val) in [(img_a, 1.0f32), (img_b, 2.0), (None, 3.0)] {
            let out = pc.lookup_with_media(&query, &cfg, None, 7, digest).unwrap();
            assert_eq!(out.why, CacheWhy::Hit);
            let hit = out.hit.expect("matching media hit");
            assert_eq!(hit.prefix_len, 6);
            let (k0, _) = hit.restored_cache.get(0).unwrap();
            assert_eq!(crate::test_utils::to_f32_vec_eval(&k0)[0], expected_val);
        }
        // Unseen image digest with identical placeholder tokens MUST miss.
        let miss = pc.lookup_with_media(&query, &cfg, None, 7, img_c).unwrap();
        assert!(miss.hit.is_none());
        assert_eq!(miss.why, CacheWhy::NoPrefix);

        // Spill all three to SSD and verify disk-tier media isolation + promotion.
        pc.set_limits(0, 0);
        assert_eq!(pc.len(), 0);
        assert_eq!(pc.disk_len(), 3);
        pc.set_limits(4, 0);
        assert!(
            pc.find_longest_prefix_with_media(&query, &cfg, None, 7, img_c)
                .unwrap()
                .is_none()
        );
        let promoted_b = pc
            .find_longest_prefix_with_media(&query, &cfg, None, 7, img_b)
            .unwrap()
            .expect("disk-tier hit for img_b");
        assert_eq!(promoted_b.prefix_len, 6);
        let (k0, _) = promoted_b.restored_cache.get(0).unwrap();
        assert_eq!(crate::test_utils::to_f32_vec_eval(&k0)[0], 2.0);
    }

    #[test]
    fn disk_namespace_for_prevents_delimiter_collisions() {
        let a_salted = PrefixCache::disk_namespace_for("a", 1, None);
        let forged_salt = PrefixCache::disk_namespace_for("a|salt=0000000000000001", 0, None);
        assert_ne!(a_salted, forged_salt);

        let digest = [0x11u8; 32];
        let a_media = PrefixCache::disk_namespace_for("a", 0, Some(digest));
        let forged_media_ns = format!("a|salt=0000000000000000|media={}", "11".repeat(32));
        let forged_media = PrefixCache::disk_namespace_for(&forged_media_ns, 0, None);
        assert_ne!(a_media, forged_media);
    }

    #[test]
    fn disk_promoted_entries_never_alias_shared_prefix_id_across_tenants() {
        let cfg = KVCacheConfig::new(2, 64, 2, 8);
        let tokens = [1u32, 2, 3, 4, 5, 6];
        let query = [1u32, 2, 3, 4, 5, 6, 7];

        let make_tenant_cache = |fill: f32| {
            let mut c = KVCache::new(cfg.clone());
            let k = Array::from_f32_slice(&[fill; 2 * 6 * 8], &[1, 2, 6, 8]);
            let v = Array::from_f32_slice(&[fill * 10.0; 2 * 6 * 8], &[1, 2, 6, 8]);
            c.update_and_fetch(0, &k, &v).unwrap();
            c.update_and_fetch(1, &k, &v).unwrap();
            c
        };

        // Case A: `max_entries == 0` (disk-only promotion skips RAM insertion).
        {
            let dir = tempfile::tempdir().unwrap();
            let mut pc = PrefixCache::new(0, 0);
            pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
            pc.insert_with_salt(&tokens, &make_tenant_cache(1.0), 100);
            pc.insert_with_salt(&tokens, &make_tenant_cache(9.0), 200);
            assert_eq!(pc.len(), 0);
            assert_eq!(pc.disk_len(), 2);

            let hit_a = pc
                .find_longest_prefix_with_salt(&query, &cfg, None, 100)
                .unwrap()
                .expect("tenant A disk hit");
            let hit_b = pc
                .find_longest_prefix_with_salt(&query, &cfg, None, 200)
                .unwrap()
                .expect("tenant B disk hit");
            assert_ne!(
                hit_a.restored_cache.shared_prefix_id(),
                hit_b.restored_cache.shared_prefix_id()
            );

            // Loading both into FusedBatchKVCache must keep each tenant's KV isolated.
            let mut fused = crate::kv_cache::FusedBatchKVCache::new(cfg.clone(), 4).unwrap();
            fused.load_slot(0, &hit_a.restored_cache).unwrap();
            fused.load_slot(1, &hit_b.restored_cache).unwrap();
            assert!(!fused.has_shared_prefix());
            let new_k = Array::from_f32_slice(&[0.0f32; 2 * 2 * 8], &[2, 2, 1, 8]);
            let new_v = Array::from_f32_slice(&[0.0f32; 2 * 2 * 8], &[2, 2, 1, 8]);
            let (out_k, _, _) = fused
                .update_and_fetch_batched(0, &[0, 1], &new_k, &new_v)
                .unwrap();
            let row0 = out_k.slice(&[0, 0, 0, 0], &[1, 1, 1, 1]);
            let row1 = out_k.slice(&[1, 0, 0, 0], &[2, 1, 1, 1]);
            assert_eq!(crate::test_utils::to_f32_vec_eval(&row0), vec![1.0]);
            assert_eq!(crate::test_utils::to_f32_vec_eval(&row1), vec![9.0]);
        }

        // Case B: `max_bytes` smaller than entry (oversized entry skips RAM insertion).
        {
            let dir = tempfile::tempdir().unwrap();
            let mut pc = PrefixCache::new(4, 1);
            pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
            pc.insert_with_salt(&tokens, &make_tenant_cache(2.0), 300);
            pc.insert_with_salt(&tokens, &make_tenant_cache(8.0), 400);
            assert_eq!(pc.len(), 0);
            assert_eq!(pc.disk_len(), 2);

            let hit_a = pc
                .find_longest_prefix_with_salt(&query, &cfg, None, 300)
                .unwrap()
                .expect("tenant A disk hit");
            let hit_b = pc
                .find_longest_prefix_with_salt(&query, &cfg, None, 400)
                .unwrap()
                .expect("tenant B disk hit");
            assert_ne!(
                hit_a.restored_cache.shared_prefix_id(),
                hit_b.restored_cache.shared_prefix_id()
            );
        }
    }

    #[test]
    fn zero_ram_mode_stores_and_serves_directly_from_ssd_without_ram_promotion() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config();
        let make = |fill: f32, seq_len: usize| {
            let mut c = KVCache::new(cfg.clone());
            let k = Array::from_slice(&vec![fill; 4 * seq_len * 64], &[1, 4, seq_len as i32, 64]);
            let v = Array::from_slice(
                &vec![fill * 3.0; 4 * seq_len * 64],
                &[1, 4, seq_len as i32, 64],
            );
            c.update_and_fetch(0, &k, &v).unwrap();
            c.update_and_fetch(1, &k, &v).unwrap();
            c
        };

        let mut pc = PrefixCache::new(0, 0);
        pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
        assert!(pc.is_enabled());
        assert!(pc.is_zero_ram_mode());

        let prompt: Vec<u32> = (1..=16).collect();
        pc.insert(&prompt, &make(4.5, 16));
        assert_eq!(pc.len(), 0);
        assert_eq!(pc.bytes(), 0);
        assert_eq!(pc.disk_len(), 1);

        let mut query = prompt.clone();
        query.push(999);
        let hit = pc
            .find_longest_prefix(&query, &cfg)
            .unwrap()
            .expect("zero-RAM SSD hit");
        assert_eq!(hit.prefix_len, 16);
        assert_eq!(pc.len(), 0, "lookup must not promote into RAM");
        assert_eq!(pc.bytes(), 0);
        let (k0, v0) = hit.restored_cache.get(0).unwrap();
        assert_eq!(crate::test_utils::to_f32_vec_eval(&k0)[0], 4.5);
        assert_eq!(crate::test_utils::to_f32_vec_eval(&v0)[0], 13.5);
    }

    #[test]
    fn interior_save_point_survives_tail_change_on_ssd_tier() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config();
        let p1: Vec<u32> = (10..26).collect();
        let mut cache = KVCache::new(cfg.clone());
        let k_vals: Vec<f32> = (0..(4 * 16 * 64)).map(|i| (i % 17) as f32 * 0.25).collect();
        let v_vals: Vec<f32> = (0..(4 * 16 * 64)).map(|i| (i % 13) as f32 * 0.5).collect();
        let k = Array::from_slice(&k_vals, &[1, 4, 16, 64]);
        let v = Array::from_slice(&v_vals, &[1, 4, 16, 64]);
        cache.update_and_fetch(0, &k, &v).unwrap();
        cache.update_and_fetch(1, &k, &v).unwrap();

        {
            let mut pc = PrefixCache::new(4, 0);
            pc.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
            pc.insert(&p1, &cache);
            let saved =
                pc.record_interior_save_point_with(&p1, &cache, 14, 4, 2, Vec::new(), 0, None);
            assert_eq!(saved, Some(12));
        }

        // Fresh process/cache opens only the SSD directory; modifying token 13
        // misses the 16-token save but hits the 12-token interior save point.
        let mut p2 = p1.clone();
        p2[13] = 999;
        let mut pc2 = PrefixCache::new(4, 0);
        pc2.enable_disk_tier(dir.path().to_path_buf(), 0).unwrap();
        let hit = pc2
            .find_longest_prefix(&p2, &cfg)
            .unwrap()
            .expect("interior SSD hit");
        assert_eq!(hit.prefix_len, 12);
        let (k0, v0) = hit.restored_cache.get(0).unwrap();
        assert_eq!(k0.shape()[2], 12);
        assert_eq!(v0.shape()[2], 12);
    }
}
