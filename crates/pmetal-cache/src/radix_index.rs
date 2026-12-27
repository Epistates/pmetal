//! Pure-`std` compressed Patricia radix index over token sequences.
//!
//! Shared by the RAM ([`crate::prefix_cache`]) and SSD ([`crate::prefix_disk`])
//! prefix tiers. Each terminal node stores the IDs of every entry whose token
//! sequence ends there, so entries with identical tokens under distinct
//! model/adapter/KV fingerprints coexist. Every subtree tracks how many
//! partial-prefix-eligible entries it holds so candidate search can skip
//! subtrees with nothing reusable.
//!
//! This module has no dependencies outside `std` and is benchmarked in
//! isolation by `challenges/cache-radix-prefix`.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::hash::Hash;

const NONE: u32 = u32::MAX;
const ROOT_OWNER: u32 = u32::MAX;
const MULTI_BIT: u32 = 1 << 31;

/// Shared metadata descriptor for radix tree lookups (RAM and SSD tiers).
pub(crate) trait RadixEntryMeta {
    fn tokens_slice(&self) -> &[u32];
    fn mark_positions(&self) -> &[usize];

    fn is_stateless(&self) -> bool {
        self.mark_positions().is_empty()
    }

    fn usable_for(&self, limit: usize) -> usize {
        let marks = self.mark_positions();
        if marks.is_empty() {
            return limit;
        }
        // Largest recorded recurrent mark <= limit.
        let idx = marks.partition_point(|&pos| pos <= limit);
        if idx > 0 { marks[idx - 1] } else { 0 }
    }
}

/// Compact 28-byte arena node with intrusive sibling/freelist links and an
/// external entry slot index (`NONE`, single-entry index, or `MULTI_BIT | idx`).
#[derive(Debug)]
struct ArenaNode {
    first_token: u32,
    tok_start: u32,
    tok_len: u32,
    first_child: u32,
    next_sibling: u32,
    /// Stateless or multi-mark entries in this subtree (eligible for partial-prefix reuse).
    prefix_eligible_count: u32,
    entry_slot: u32,
}

/// Compressed Patricia radix tree shared between RAM and SSD prefix tiers.
///
/// Backed by a flat 28-byte node arena, a shared edge-token buffer with
/// zero-copy splits and adjacent merges, and compact side tables for terminal
/// entry IDs (so internal nodes carry zero entry-vector overhead and
/// single-entry nodes never allocate a `Vec`).
#[derive(Debug)]
pub(crate) struct RadixNode<T = u64> {
    nodes: Vec<ArenaNode>,
    tok_buf: Vec<u32>,
    dead_tokens: usize,
    singles: Vec<T>,
    single_owners: Vec<u32>,
    multis: Vec<Vec<T>>,
    multi_owners: Vec<u32>,
    root_entry: u32,
    root_first_child: u32,
    free_head: u32,
    /// Stateless or multi-mark entries in this tree (eligible for partial-prefix reuse).
    prefix_eligible_count: usize,
}

impl<T> Default for RadixNode<T> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            tok_buf: Vec::new(),
            dead_tokens: 0,
            singles: Vec::new(),
            single_owners: Vec::new(),
            multis: Vec::new(),
            multi_owners: Vec::new(),
            root_entry: NONE,
            root_first_child: NONE,
            free_head: NONE,
            prefix_eligible_count: 0,
        }
    }
}

pub(crate) fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn is_entry_eligible<M: RadixEntryMeta>(e: &M) -> bool {
    e.is_stateless()
        || e.mark_positions().len() > 1
        || e.mark_positions()
            .first()
            .is_some_and(|&p| p < e.tokens_slice().len())
}

impl<T: Copy + Eq + Hash> RadixNode<T> {
    fn alloc_node(&mut self, node: ArenaNode) -> u32 {
        if self.free_head != NONE {
            let idx = self.free_head;
            self.free_head = self.nodes[idx as usize].next_sibling;
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = u32::try_from(self.nodes.len()).expect("radix node count exceeds u32::MAX");
            self.nodes.push(node);
            idx
        }
    }

    fn free_node(&mut self, idx: u32) {
        let node = &mut self.nodes[idx as usize];
        node.tok_len = 0;
        node.first_child = NONE;
        node.prefix_eligible_count = 0;
        node.entry_slot = NONE;
        node.next_sibling = self.free_head;
        self.free_head = idx;
    }

    fn owner_slot(&self, owner: u32) -> u32 {
        if owner == ROOT_OWNER {
            self.root_entry
        } else {
            self.nodes[owner as usize].entry_slot
        }
    }

    fn set_owner_slot(&mut self, owner: u32, slot: u32) {
        if owner == ROOT_OWNER {
            self.root_entry = slot;
        } else {
            self.nodes[owner as usize].entry_slot = slot;
        }
    }

    fn retarget_entry(&mut self, slot: u32, new_owner: u32) {
        if slot == NONE {
            return;
        }
        if slot & MULTI_BIT == 0 {
            self.single_owners[slot as usize] = new_owner;
        } else {
            self.multi_owners[(slot & !MULTI_BIT) as usize] = new_owner;
        }
    }

    fn entry_slice(&self, slot: u32) -> &[T] {
        if slot == NONE {
            &[]
        } else if slot & MULTI_BIT == 0 {
            std::slice::from_ref(&self.singles[slot as usize])
        } else {
            self.multis[(slot & !MULTI_BIT) as usize].as_slice()
        }
    }

    fn add_entry(&mut self, owner: u32, id: T) {
        let slot = self.owner_slot(owner);
        if slot == NONE {
            let idx = u32::try_from(self.singles.len()).expect("radix entry count exceeds limit");
            assert!(idx < MULTI_BIT, "radix single-entry count exceeds limit");
            self.singles.push(id);
            self.single_owners.push(owner);
            self.set_owner_slot(owner, idx);
        } else if slot & MULTI_BIT == 0 {
            let s_idx = slot as usize;
            let prev = self.singles.swap_remove(s_idx);
            self.single_owners.swap_remove(s_idx);
            if s_idx < self.singles.len() {
                let moved_owner = self.single_owners[s_idx];
                self.set_owner_slot(moved_owner, s_idx as u32);
            }
            let v = vec![prev, id];
            let m_idx =
                u32::try_from(self.multis.len()).expect("radix multi-entry count exceeds limit");
            assert!(m_idx < MULTI_BIT, "radix multi-entry count exceeds limit");
            self.multis.push(v);
            self.multi_owners.push(owner);
            self.set_owner_slot(owner, m_idx | MULTI_BIT);
        } else {
            self.multis[(slot & !MULTI_BIT) as usize].push(id);
        }
    }

    fn remove_entry(&mut self, owner: u32, id: T) -> bool {
        let slot = self.owner_slot(owner);
        if slot == NONE {
            return false;
        }
        if slot & MULTI_BIT == 0 {
            let s_idx = slot as usize;
            if self.singles[s_idx] != id {
                return false;
            }
            self.singles.swap_remove(s_idx);
            self.single_owners.swap_remove(s_idx);
            if s_idx < self.singles.len() {
                let moved_owner = self.single_owners[s_idx];
                self.set_owner_slot(moved_owner, s_idx as u32);
            }
            self.set_owner_slot(owner, NONE);
            true
        } else {
            let m_idx = (slot & !MULTI_BIT) as usize;
            let Some(pos) = self.multis[m_idx].iter().position(|&x| x == id) else {
                return false;
            };
            self.multis[m_idx].swap_remove(pos);
            if self.multis[m_idx].is_empty() {
                self.multis.swap_remove(m_idx);
                self.multi_owners.swap_remove(m_idx);
                if m_idx < self.multis.len() {
                    let moved_owner = self.multi_owners[m_idx];
                    self.set_owner_slot(moved_owner, (m_idx as u32) | MULTI_BIT);
                }
                self.set_owner_slot(owner, NONE);
            }
            true
        }
    }

    fn free_tokens(&mut self, start: u32, len: u32) {
        let end = start as usize + len as usize;
        if end == self.tok_buf.len() {
            self.tok_buf.truncate(start as usize);
        } else {
            self.dead_tokens += len as usize;
        }
    }

    fn compact_tokens_now(&mut self) {
        let mut live: Vec<(u32, u32)> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| (n.tok_len > 0).then_some((n.tok_start, i as u32)))
            .collect();
        live.sort_unstable_by_key(|&(start, _)| start);
        let mut write = 0usize;
        for (_, idx) in live {
            let node = &mut self.nodes[idx as usize];
            let s = node.tok_start as usize;
            let len = node.tok_len as usize;
            if s != write {
                self.tok_buf.copy_within(s..s + len, write);
                node.tok_start = write as u32;
            }
            write += len;
        }
        self.tok_buf.truncate(write);
        self.dead_tokens = 0;
    }

    fn maybe_compact_tokens(&mut self) {
        if self.tok_buf.len() >= 1024 && self.dead_tokens.saturating_mul(2) > self.tok_buf.len() {
            self.compact_tokens_now();
        }
    }

    fn push_tokens(&mut self, tokens: &[u32]) -> (u32, u32) {
        let live = self.tok_buf.len().saturating_sub(self.dead_tokens);
        if self.dead_tokens > 0
            && self.tok_buf.len() + tokens.len() > self.tok_buf.capacity()
            && live + tokens.len() <= self.tok_buf.capacity()
        {
            self.compact_tokens_now();
        }
        let start = u32::try_from(self.tok_buf.len()).expect("radix token buffer exceeds u32::MAX");
        let len = u32::try_from(tokens.len()).expect("radix edge length exceeds u32::MAX");
        self.tok_buf.extend_from_slice(tokens);
        (start, len)
    }

    fn find_child(&self, first_child: u32, first_token: u32) -> (u32, u32) {
        let mut prev = NONE;
        let mut cur = first_child;
        while cur != NONE {
            let node = &self.nodes[cur as usize];
            if node.first_token == first_token {
                return (prev, cur);
            }
            prev = cur;
            cur = node.next_sibling;
        }
        (prev, NONE)
    }

    fn edge_tokens(&self, idx: u32) -> &[u32] {
        let node = &self.nodes[idx as usize];
        let start = node.tok_start as usize;
        &self.tok_buf[start..start + node.tok_len as usize]
    }

    pub(crate) fn entries_at(&self, mut tokens: &[u32]) -> &[T] {
        let mut first_child = self.root_first_child;
        let mut slot = self.root_entry;
        while let Some(&first) = tokens.first() {
            let (_, child_idx) = self.find_child(first_child, first);
            if child_idx == NONE {
                return &[];
            }
            let edge = self.edge_tokens(child_idx);
            if tokens.len() < edge.len() || !tokens.starts_with(edge) {
                return &[];
            }
            tokens = &tokens[edge.len()..];
            let node = &self.nodes[child_idx as usize];
            first_child = node.first_child;
            slot = node.entry_slot;
        }
        self.entry_slice(slot)
    }

    pub(crate) fn insert(&mut self, mut tokens: &[u32], id: T, prefix_eligible: bool) {
        if prefix_eligible {
            self.prefix_eligible_count += 1;
        }
        if tokens.is_empty() {
            self.add_entry(ROOT_OWNER, id);
            return;
        }
        let mut parent_idx = NONE;
        loop {
            let first = tokens[0];
            let head = if parent_idx == NONE {
                self.root_first_child
            } else {
                self.nodes[parent_idx as usize].first_child
            };
            let (_, child_idx) = self.find_child(head, first);
            if child_idx == NONE {
                let (tok_start, tok_len) = self.push_tokens(tokens);
                let leaf_idx = self.alloc_node(ArenaNode {
                    first_token: first,
                    tok_start,
                    tok_len,
                    first_child: NONE,
                    next_sibling: head,
                    prefix_eligible_count: u32::from(prefix_eligible),
                    entry_slot: NONE,
                });
                self.add_entry(leaf_idx, id);
                if parent_idx == NONE {
                    self.root_first_child = leaf_idx;
                } else {
                    self.nodes[parent_idx as usize].first_child = leaf_idx;
                }
                return;
            }

            let old_start = self.nodes[child_idx as usize].tok_start;
            let old_len = self.nodes[child_idx as usize].tok_len;
            let shared = common_prefix(
                &self.tok_buf[old_start as usize..(old_start + old_len) as usize],
                tokens,
            );
            if shared == old_len as usize {
                if prefix_eligible {
                    self.nodes[child_idx as usize].prefix_eligible_count += 1;
                }
                tokens = &tokens[shared..];
                if tokens.is_empty() {
                    self.add_entry(child_idx, id);
                    return;
                }
                parent_idx = child_idx;
                continue;
            }

            // Split edge zero-copy: reuse `child_idx` for the shared prefix
            // and move its old tail slice and entries to a newly allocated child node.
            let tail_start = old_start + shared as u32;
            let tail_len = old_len - shared as u32;
            let tail_first = self.tok_buf[tail_start as usize];
            let old_first_child = self.nodes[child_idx as usize].first_child;
            let old_eligible = self.nodes[child_idx as usize].prefix_eligible_count;
            let old_entry = self.nodes[child_idx as usize].entry_slot;

            let old_child_idx = self.alloc_node(ArenaNode {
                first_token: tail_first,
                tok_start: tail_start,
                tok_len: tail_len,
                first_child: old_first_child,
                next_sibling: NONE,
                prefix_eligible_count: old_eligible,
                entry_slot: old_entry,
            });
            self.retarget_entry(old_entry, old_child_idx);

            let mid = &mut self.nodes[child_idx as usize];
            mid.tok_len = shared as u32;
            mid.prefix_eligible_count = old_eligible + u32::from(prefix_eligible);
            mid.entry_slot = NONE;

            if shared == tokens.len() {
                self.nodes[child_idx as usize].first_child = old_child_idx;
                self.add_entry(child_idx, id);
            } else {
                let (new_start, new_len) = self.push_tokens(&tokens[shared..]);
                let new_leaf_idx = self.alloc_node(ArenaNode {
                    first_token: tokens[shared],
                    tok_start: new_start,
                    tok_len: new_len,
                    first_child: NONE,
                    next_sibling: old_child_idx,
                    prefix_eligible_count: u32::from(prefix_eligible),
                    entry_slot: NONE,
                });
                self.add_entry(new_leaf_idx, id);
                self.nodes[child_idx as usize].first_child = new_leaf_idx;
            }
            return;
        }
    }

    pub(crate) fn remove(&mut self, tokens: &[u32], id: T, prefix_eligible: bool) -> bool {
        if tokens.is_empty() {
            if self.remove_entry(ROOT_OWNER, id) {
                if prefix_eligible {
                    self.prefix_eligible_count = self.prefix_eligible_count.saturating_sub(1);
                }
                if self.root_first_child == NONE && self.root_entry == NONE {
                    self.reset_storage();
                }
                return true;
            }
            return false;
        }
        let removed = self.remove_from_parent(NONE, tokens, id, prefix_eligible);
        if removed {
            if prefix_eligible {
                self.prefix_eligible_count = self.prefix_eligible_count.saturating_sub(1);
            }
            if self.root_first_child == NONE && self.root_entry == NONE {
                self.reset_storage();
            } else {
                self.maybe_compact_tokens();
            }
        }
        removed
    }

    fn reset_storage(&mut self) {
        self.nodes.clear();
        self.tok_buf.clear();
        self.dead_tokens = 0;
        self.singles.clear();
        self.single_owners.clear();
        self.multis.clear();
        self.multi_owners.clear();
        self.root_entry = NONE;
        self.free_head = NONE;
    }

    fn remove_from_parent(
        &mut self,
        parent_idx: u32,
        tokens: &[u32],
        id: T,
        prefix_eligible: bool,
    ) -> bool {
        let head = if parent_idx == NONE {
            self.root_first_child
        } else {
            self.nodes[parent_idx as usize].first_child
        };
        let (prev_sib, child_idx) = self.find_child(head, tokens[0]);
        if child_idx == NONE {
            return false;
        }
        let edge_len = self.nodes[child_idx as usize].tok_len as usize;
        if tokens.len() < edge_len || !tokens.starts_with(self.edge_tokens(child_idx)) {
            return false;
        }
        let rest = &tokens[edge_len..];
        let removed = if rest.is_empty() {
            self.remove_entry(child_idx, id)
        } else {
            self.remove_from_parent(child_idx, rest, id, prefix_eligible)
        };
        if !removed {
            return false;
        }
        if prefix_eligible {
            self.nodes[child_idx as usize].prefix_eligible_count = self.nodes[child_idx as usize]
                .prefix_eligible_count
                .saturating_sub(1);
        }

        if self.nodes[child_idx as usize].entry_slot == NONE {
            let fc = self.nodes[child_idx as usize].first_child;
            if fc == NONE {
                let next_sib = self.nodes[child_idx as usize].next_sibling;
                let s = self.nodes[child_idx as usize].tok_start;
                let l = self.nodes[child_idx as usize].tok_len;
                if prev_sib == NONE {
                    if parent_idx == NONE {
                        self.root_first_child = next_sib;
                    } else {
                        self.nodes[parent_idx as usize].first_child = next_sib;
                    }
                } else {
                    self.nodes[prev_sib as usize].next_sibling = next_sib;
                }
                self.free_tokens(s, l);
                self.free_node(child_idx);
            } else if self.nodes[fc as usize].next_sibling == NONE {
                let s1 = self.nodes[child_idx as usize].tok_start;
                let l1 = self.nodes[child_idx as usize].tok_len;
                let s2 = self.nodes[fc as usize].tok_start;
                let l2 = self.nodes[fc as usize].tok_len;
                let (merged_start, merged_len) = if s1 + l1 == s2 {
                    (s1, l1 + l2)
                } else {
                    let start = u32::try_from(self.tok_buf.len())
                        .expect("radix token buffer exceeds u32::MAX");
                    self.tok_buf
                        .extend_from_within(s1 as usize..(s1 + l1) as usize);
                    self.tok_buf
                        .extend_from_within(s2 as usize..(s2 + l2) as usize);
                    self.dead_tokens += l1 as usize + l2 as usize;
                    (start, l1 + l2)
                };
                let grand_first_child = self.nodes[fc as usize].first_child;
                let grand_eligible = self.nodes[fc as usize].prefix_eligible_count;
                let grand_entry = self.nodes[fc as usize].entry_slot;
                self.nodes[fc as usize].entry_slot = NONE;
                self.retarget_entry(grand_entry, child_idx);
                let node = &mut self.nodes[child_idx as usize];
                node.tok_start = merged_start;
                node.tok_len = merged_len;
                node.first_child = grand_first_child;
                node.prefix_eligible_count = grand_eligible;
                node.entry_slot = grand_entry;
                self.free_node(fc);
            }
        }
        true
    }

    fn visit_eligible_subtree<M: RadixEntryMeta>(
        &self,
        node_idx: u32,
        limit: usize,
        entries: &HashMap<T, M>,
        f: &mut impl FnMut(usize, T),
    ) {
        let node = &self.nodes[node_idx as usize];
        if node.prefix_eligible_count == 0 {
            return;
        }
        for &id in self.entry_slice(node.entry_slot) {
            if let Some(e) = entries.get(&id)
                && is_entry_eligible(e)
            {
                let u = e.usable_for(limit);
                if u > 0 {
                    f(u, id);
                }
            }
        }
        let mut child = node.first_child;
        while child != NONE {
            let cn = &self.nodes[child as usize];
            if cn.prefix_eligible_count > 0 {
                self.visit_eligible_subtree(child, limit, entries, f);
            }
            child = cn.next_sibling;
        }
    }

    fn walk_candidates<M: RadixEntryMeta>(
        &self,
        node_idx: u32,
        depth: usize,
        incoming: &[u32],
        max_usable: usize,
        entries: &HashMap<T, M>,
        f: &mut impl FnMut(usize, T),
    ) {
        let node = &self.nodes[node_idx as usize];
        let mut followed = NONE;
        if depth < incoming.len() {
            let (_, child_idx) = self.find_child(node.first_child, incoming[depth]);
            if child_idx != NONE {
                followed = child_idx;
                let edge = self.edge_tokens(child_idx);
                let m = common_prefix(edge, &incoming[depth..]);
                if m < edge.len() {
                    let div_usable = (depth + m).min(max_usable);
                    if div_usable > 0 && self.nodes[child_idx as usize].prefix_eligible_count > 0 {
                        self.visit_eligible_subtree(child_idx, div_usable, entries, f);
                    }
                } else {
                    self.walk_candidates(child_idx, depth + m, incoming, max_usable, entries, f);
                }
            }
        }

        let limit = depth.min(max_usable);
        for &id in self.entry_slice(node.entry_slot) {
            let u = entries[&id].usable_for(limit);
            if u > 0 {
                f(u, id);
            }
        }
        if limit > 0 && node.prefix_eligible_count > 0 {
            let mut child = node.first_child;
            while child != NONE {
                if child != followed && self.nodes[child as usize].prefix_eligible_count > 0 {
                    self.visit_eligible_subtree(child, limit, entries, f);
                }
                child = self.nodes[child as usize].next_sibling;
            }
        }
    }

    fn for_each_candidate<M: RadixEntryMeta>(
        &self,
        incoming: &[u32],
        max_usable: usize,
        entries: &HashMap<T, M>,
        mut f: impl FnMut(usize, T),
    ) {
        let (_, child_idx) = self.find_child(self.root_first_child, incoming[0]);
        if child_idx == NONE {
            return;
        }
        let edge = self.edge_tokens(child_idx);
        let m = common_prefix(edge, incoming);
        if m < edge.len() {
            let div_usable = m.min(max_usable);
            if div_usable > 0 && self.nodes[child_idx as usize].prefix_eligible_count > 0 {
                self.visit_eligible_subtree(child_idx, div_usable, entries, &mut f);
            }
        } else {
            self.walk_candidates(child_idx, m, incoming, max_usable, entries, &mut f);
        }
    }

    /// Return candidate `(usable_len, entry_id)` pairs ordered longest-usable first,
    /// breaking ties by shortest stored token sequence (minimum rollback).
    pub(crate) fn find_candidates<M: RadixEntryMeta>(
        &self,
        incoming: &[u32],
        entries: &HashMap<T, M>,
    ) -> Vec<(usize, T)> {
        if incoming.len() < 2 || entries.is_empty() {
            return Vec::new();
        }
        let max_usable = incoming.len() - 1;
        let mut count = 0usize;
        self.for_each_candidate(incoming, max_usable, entries, |_, _| count += 1);
        if count == 0 {
            return Vec::new();
        }
        let mut flat = Vec::with_capacity(count);
        self.for_each_candidate(incoming, max_usable, entries, |u, id| flat.push((u, id)));
        flat.sort_unstable_by_key(|&(u, id)| (Reverse(u), entries[&id].tokens_slice().len()));
        flat
    }
}
