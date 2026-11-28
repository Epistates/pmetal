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
//!   per-token and cannot be cut back. Their entries
//!   ([`insert_with_state`](PrefixCache::insert_with_state)) carry the
//!   recurrent state as it was at the end of the prompt, and serve only a
//!   request that begins with the whole of it (a chat's next turn, which
//!   repeats the conversation so far); the state is restored beside the KV
//!   cache and the rest of the request runs from there. A request that
//!   diverges inside a stateful entry cannot use it.
//!
//! # Eviction
//!
//! Entries are evicted least-recently-used first once either the entry
//! count or the byte budget is exceeded. Forks of one lineage that have
//! since diverged do not share storage, and each entry is counted at the
//! bytes its own arrays hold.

use std::collections::{BTreeSet, HashMap, HashSet};

use pmetal_runtime::compat::Exception;

use crate::kv_cache::{KVCache, KVCacheConfig, MambaCache};

/// One cached prefix.
struct Entry {
    tokens: Vec<u32>,
    cache: KVCache,
    /// The recurrent state at the end of `tokens`, for a hybrid model.
    state: Option<MambaCache>,
    /// Monotonic counter; higher is more recently touched.
    last_used: u64,
    /// Memory held, measured once at insert.
    bytes: usize,
}

/// Compressed edge in the radix tree. Invariant: `!tokens.is_empty()`.
#[derive(Debug)]
struct RadixEdge {
    tokens: Vec<u32>,
    child: RadixNode,
}

/// Node in the compressed radix tree (Patricia trie) indexing cached prefixes
/// by their token sequences.
///
/// Lookup walks the incoming prompt down the tree in `O(L)` time (where `L` is
/// the matched prefix length), independent of the total number of cached
/// prefixes. Each node tracks `stateless_count` — the number of non-stateful
/// entries stored at or below it — so rollback-eligible branches are identified
/// in `O(1)` without scanning unrelated subtrees.
#[derive(Debug, Default)]
struct RadixNode {
    edges: HashMap<u32, RadixEdge>,
    /// Entry whose token sequence ends at this exact node, if any.
    entry: Option<u64>,
    /// Count of non-stateful (`state.is_none()`) entries at or beneath this node.
    stateless_count: usize,
}

impl RadixNode {
    fn get(&self, mut tokens: &[u32]) -> Option<u64> {
        let mut node = self;
        while let Some(&first) = tokens.first() {
            let edge = node.edges.get(&first)?;
            if tokens.len() < edge.tokens.len() || !tokens.starts_with(&edge.tokens) {
                return None;
            }
            tokens = &tokens[edge.tokens.len()..];
            node = &edge.child;
        }
        node.entry
    }

    fn insert(&mut self, tokens: &[u32], id: u64, is_stateless: bool) {
        if is_stateless {
            self.stateless_count += 1;
        }
        let Some(&first) = tokens.first() else {
            self.entry = Some(id);
            return;
        };
        let Some(mut edge) = self.edges.remove(&first) else {
            let mut leaf = RadixNode {
                edges: HashMap::new(),
                entry: Some(id),
                stateless_count: usize::from(is_stateless),
            };
            let _ = &mut leaf;
            self.edges.insert(
                first,
                RadixEdge {
                    tokens: tokens.to_vec(),
                    child: leaf,
                },
            );
            return;
        };

        let shared = common_prefix(&edge.tokens, tokens);
        if shared == edge.tokens.len() {
            edge.child.insert(&tokens[shared..], id, is_stateless);
            self.edges.insert(first, edge);
            return;
        }

        // Split `edge` at `shared`.
        let old_tail = edge.tokens.split_off(shared);
        let old_first = old_tail[0];
        let old_stateless = edge.child.stateless_count;
        let old_child = edge.child;

        let mut mid = RadixNode {
            edges: HashMap::new(),
            entry: None,
            stateless_count: old_stateless + usize::from(is_stateless),
        };
        mid.edges.insert(
            old_first,
            RadixEdge {
                tokens: old_tail,
                child: old_child,
            },
        );
        if shared == tokens.len() {
            mid.entry = Some(id);
        } else {
            let new_tail = tokens[shared..].to_vec();
            let new_first = new_tail[0];
            mid.edges.insert(
                new_first,
                RadixEdge {
                    tokens: new_tail,
                    child: RadixNode {
                        edges: HashMap::new(),
                        entry: Some(id),
                        stateless_count: usize::from(is_stateless),
                    },
                },
            );
        }
        self.edges.insert(
            first,
            RadixEdge {
                tokens: edge.tokens,
                child: mid,
            },
        );
    }

    fn remove(&mut self, tokens: &[u32], is_stateless: bool) -> bool {
        let Some(&first) = tokens.first() else {
            if self.entry.take().is_some() {
                if is_stateless {
                    self.stateless_count = self.stateless_count.saturating_sub(1);
                }
                return true;
            }
            return false;
        };
        let Some(mut edge) = self.edges.remove(&first) else {
            return false;
        };
        if tokens.len() < edge.tokens.len() || !tokens.starts_with(&edge.tokens) {
            self.edges.insert(first, edge);
            return false;
        }
        let removed = edge
            .child
            .remove(&tokens[edge.tokens.len()..], is_stateless);
        if removed && is_stateless {
            self.stateless_count = self.stateless_count.saturating_sub(1);
        }

        // Prune empty nodes and re-compress single-child internal nodes.
        if edge.child.entry.is_none() && edge.child.edges.is_empty() {
            return removed;
        }
        if edge.child.entry.is_none() && edge.child.edges.len() == 1 {
            let (_, grand) = edge.child.edges.drain().next().expect("len == 1");
            edge.tokens.extend_from_slice(&grand.tokens);
            edge.child = grand.child;
        }
        self.edges.insert(first, edge);
        removed
    }

    fn collect_stateless_ids(&self, entries: &HashMap<u64, Entry>, out: &mut Vec<u64>) {
        if self.stateless_count == 0 {
            return;
        }
        if let Some(id) = self.entry
            && entries.get(&id).is_some_and(|e| e.state.is_none())
        {
            out.push(id);
        }
        for edge in self.edges.values() {
            if edge.child.stateless_count > 0 {
                edge.child.collect_stateless_ids(entries, out);
            }
        }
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
    next_id: u64,
    max_entries: usize,
    max_bytes: usize,
    current_bytes: usize,
    clock: u64,
    hits: u64,
    misses: u64,
}

impl std::fmt::Debug for Entry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Entry")
            .field("tokens", &self.tokens.len())
            .field("bytes", &self.bytes)
            .finish()
    }
}

/// Leading tokens `a` and `b` share.
fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl PrefixCache {
    /// A cache holding at most `max_entries` prefixes (0 disables it) and,
    /// when `max_bytes` is non-zero, at most that many bytes.
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            radix: RadixNode::default(),
            lru: BTreeSet::new(),
            next_id: 1,
            max_entries,
            max_bytes,
            current_bytes: 0,
            clock: 0,
            hits: 0,
            misses: 0,
        }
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

    fn remove_entry(&mut self, id: u64) {
        if let Some(old) = self.entries.remove(&id) {
            self.lru.remove(&(old.last_used, id));
            self.current_bytes = self.current_bytes.saturating_sub(old.bytes);
            self.radix.remove(&old.tokens, old.state.is_none());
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
        let cut = stored.tokens.len() - usable;
        if cut > 0 && restored.rollback(cut) != cut {
            return Ok(None);
        }
        let old_ts = stored.last_used;
        let restored_state = stored.state.clone();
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
        if incoming.len() < 2 || self.entries.is_empty() {
            self.misses = self.misses.saturating_add(1);
            return Ok(None);
        }

        let max_usable = incoming.len() - 1;

        // Walk down the compressed radix tree in O(L) time, collecting the
        // matched path and any mid-edge divergence branch.
        let levels: Vec<(usize, Vec<u64>)> = {
            let mut path: Vec<(usize, &RadixNode)> = Vec::new();
            let mut div_branch: Option<(usize, &RadixNode)> = None;
            let mut depth = 0usize;
            let mut node = &self.radix;

            loop {
                path.push((depth, node));
                if depth >= incoming.len() {
                    break;
                }
                let Some(edge) = node.edges.get(&incoming[depth]) else {
                    break;
                };
                let m = common_prefix(&edge.tokens, &incoming[depth..]);
                if m < edge.tokens.len() {
                    let div_usable = (depth + m).min(max_usable);
                    if div_usable > 0 && edge.child.stateless_count > 0 {
                        div_branch = Some((div_usable, &edge.child));
                    }
                    break;
                }
                depth += m;
                node = &edge.child;
            }

            let mut out: Vec<(usize, Vec<u64>)> = Vec::new();
            let mut seen: HashSet<u64> = HashSet::new();

            if let Some((usable, branch)) = div_branch {
                let mut ids = Vec::new();
                branch.collect_stateless_ids(&self.entries, &mut ids);
                ids.retain(|id| seen.insert(*id));
                ids.sort_by_key(|id| self.entries[id].tokens.len());
                if !ids.is_empty() {
                    out.push((usable, ids));
                }
            }

            for &(node_depth, node) in path.iter().rev() {
                if node_depth == 0 {
                    break;
                }
                let mut level_ids: Vec<(usize, u64)> = Vec::new();
                if let Some(id) = node.entry
                    && seen.insert(id)
                {
                    let e = &self.entries[&id];
                    let usable = if e.state.is_some() {
                        if incoming.len() > node_depth {
                            node_depth
                        } else {
                            0
                        }
                    } else {
                        node_depth.min(max_usable)
                    };
                    if usable > 0 {
                        level_ids.push((usable, id));
                    }
                }
                let stateless_usable = node_depth.min(max_usable);
                if stateless_usable > 0 && node.stateless_count > 0 {
                    let mut ids = Vec::new();
                    node.collect_stateless_ids(&self.entries, &mut ids);
                    for id in ids {
                        if seen.insert(id) {
                            level_ids.push((stateless_usable, id));
                        }
                    }
                }
                if !level_ids.is_empty() {
                    // Prefer longer usable prefix, then shorter stored sequence
                    // (smallest rollback distance, maximizing windowed cache reuse).
                    level_ids.sort_by_key(|&(u, id)| {
                        (std::cmp::Reverse(u), self.entries[&id].tokens.len())
                    });
                    for (u, id) in level_ids {
                        if let Some((last_u, last_ids)) = out.last_mut()
                            && *last_u == u
                        {
                            last_ids.push(id);
                        } else {
                            out.push((u, vec![id]));
                        }
                    }
                }
            }
            out
        };

        // Ensure strict descending order of usable prefix length across all
        // candidate levels (e.g., if `div_branch` tied with the deepest path node).
        let mut flat: Vec<(usize, u64)> = Vec::new();
        for (usable, ids) in levels {
            for id in ids {
                flat.push((usable, id));
            }
        }
        flat.sort_by_key(|&(u, id)| (std::cmp::Reverse(u), self.entries[&id].tokens.len()));

        for (usable, id) in flat {
            if let Some(hit) = self.try_restore_entry(id, usable, kv_config)? {
                return Ok(Some(hit));
            }
        }
        self.misses = self.misses.saturating_add(1);
        Ok(None)
    }

    /// Store the KV state of a prefilled prefix.
    ///
    /// Forks `cache`, which must be at a clean end-of-prefill boundary
    /// (`cache.total_tokens() == tokens.len()`): a cache that holds a
    /// different number of tokens than it was given would restore with the
    /// wrong RoPE offset and corrupt the next prefill, so it is skipped. An
    /// entry with the same tokens is replaced, which refreshes it.
    pub fn insert(&mut self, tokens: &[u32], cache: &KVCache) {
        self.insert_with_state(tokens, cache, None);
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
        if tokens.is_empty() || self.max_entries == 0 {
            return;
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
            return;
        }

        let cached = cache.fork();
        let state = state.cloned();
        let bytes = cached.memory_usage() + state.as_ref().map_or(0, MambaCache::memory_usage);
        // Never insert an entry that alone exceeds the byte budget — doing so
        // would make `evict_to_budget()` wipe every valid cached prefix and
        // then evict the new entry too.
        if self.max_bytes > 0 && bytes > self.max_bytes {
            tracing::debug!(
                target = "pmetal_cache::prefix_cache",
                entry_bytes = bytes,
                max_bytes = self.max_bytes,
                "skipping prefix save: entry exceeds cache byte budget"
            );
            return;
        }

        if let Some(old_id) = self.radix.get(tokens) {
            self.remove_entry(old_id);
        }

        let id = self.alloc_id();
        let last_used = self.tick();
        let is_stateless = state.is_none();
        self.current_bytes = self.current_bytes.saturating_add(bytes);
        self.entries.insert(
            id,
            Entry {
                tokens: tokens.to_vec(),
                cache: cached,
                state,
                last_used,
                bytes,
            },
        );
        self.lru.insert((last_used, id));
        self.radix.insert(tokens, id, is_stateless);
        self.evict_to_budget();
    }

    fn evict_to_budget(&mut self) {
        while self.entries.len() > self.max_entries
            || (self.max_bytes > 0 && self.current_bytes > self.max_bytes)
        {
            let Some(&(_, oldest_id)) = self.lru.first() else {
                break;
            };
            self.remove_entry(oldest_id);
        }
    }

    /// Drop every entry (a model swap, say).
    pub fn clear(&mut self) {
        self.entries.clear();
        self.radix = RadixNode::default();
        self.lru.clear();
        self.current_bytes = 0;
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
        let one = cache_with_len(8).memory_usage();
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
        assert_eq!(pc.radix.edges.len(), 0);
        assert_eq!(pc.radix.stateless_count, 0);
        assert!(pc.lru.is_empty());
    }
}
