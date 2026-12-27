//! Pure-std bounded first-order Markov predictor for MoE expert co-activation.
//!
//! Zero external dependencies so this module compiles standalone under
//! `rustc --edition 2024`.

use std::cmp::Reverse;

const MAX_ROUTE_LEN: usize = 32;
const STACK_SCORES_CAP: usize = 64;
const PREALLOC_TRANSITION_CAP: usize = 1_024;

#[derive(Debug, Clone)]
enum RouteExperts {
    U8([u8; MAX_ROUTE_LEN]),
    Wide(Box<[usize]>),
}

#[derive(Debug, Clone)]
struct ActiveRoute {
    layer_idx: usize,
    len: u8,
    experts: RouteExperts,
}

impl ActiveRoute {
    fn from_slice(layer_idx: usize, unique: &[usize]) -> Self {
        let len = unique.len() as u8;
        let experts = if unique.iter().all(|&id| id <= u8::MAX as usize) {
            let mut buf = [0u8; MAX_ROUTE_LEN];
            for (dst, &id) in buf.iter_mut().zip(unique) {
                *dst = id as u8;
            }
            RouteExperts::U8(buf)
        } else {
            RouteExperts::Wide(unique.to_vec().into_boxed_slice())
        };
        Self {
            layer_idx,
            len,
            experts,
        }
    }

    fn update(&mut self, unique: &[usize]) {
        self.len = unique.len() as u8;
        if unique.iter().all(|&id| id <= u8::MAX as usize) {
            if let RouteExperts::U8(buf) = &mut self.experts {
                for (dst, &id) in buf.iter_mut().zip(unique) {
                    *dst = id as u8;
                }
            } else {
                let mut buf = [0u8; MAX_ROUTE_LEN];
                for (dst, &id) in buf.iter_mut().zip(unique) {
                    *dst = id as u8;
                }
                self.experts = RouteExperts::U8(buf);
            }
        } else {
            self.experts = RouteExperts::Wide(unique.to_vec().into_boxed_slice());
        }
    }

    fn copy_into(&self, out: &mut [usize; MAX_ROUTE_LEN]) -> usize {
        let len = self.len as usize;
        match &self.experts {
            RouteExperts::U8(buf) => {
                for (dst, &id) in out[..len].iter_mut().zip(&buf[..len]) {
                    *dst = usize::from(id);
                }
            }
            RouteExperts::Wide(slice) => out[..len].copy_from_slice(&slice[..len]),
        }
        len
    }
}

#[derive(Debug, Clone)]
enum TableData {
    U8 {
        sources: Vec<(u8, u8)>,
        targets: Vec<(u8, u8)>,
    },
    U16 {
        sources: Vec<(u16, u16)>,
        targets: Vec<(u16, u16)>,
    },
    Wide {
        sources: Vec<(usize, usize)>,
        targets: Vec<(usize, u64)>,
    },
}

#[derive(Debug, Clone)]
struct LayerTable {
    layer_idx: usize,
    max_targets: usize,
    data: TableData,
}

impl LayerTable {
    fn new(layer_idx: usize, max_sources: usize, max_targets: usize) -> Self {
        let dense_cap = max_sources.saturating_mul(max_targets);
        let (sources_cap, targets_cap) = if dense_cap <= PREALLOC_TRANSITION_CAP {
            (max_sources, dense_cap)
        } else {
            (0, 0)
        };
        let data = if max_targets <= u8::MAX as usize {
            TableData::U8 {
                sources: Vec::with_capacity(sources_cap),
                targets: Vec::with_capacity(targets_cap),
            }
        } else if max_targets <= u16::MAX as usize {
            TableData::U16 {
                sources: Vec::with_capacity(sources_cap),
                targets: Vec::with_capacity(targets_cap),
            }
        } else {
            TableData::Wide {
                sources: Vec::with_capacity(sources_cap),
                targets: Vec::with_capacity(targets_cap),
            }
        };
        Self {
            layer_idx,
            max_targets,
            data,
        }
    }

    fn promote_to_u16(&mut self) {
        let old = std::mem::replace(
            &mut self.data,
            TableData::U16 {
                sources: Vec::new(),
                targets: Vec::new(),
            },
        );
        match old {
            TableData::U8 { sources, targets } => {
                let mut new_sources = Vec::with_capacity(sources.len());
                for (id, len) in sources {
                    new_sources.push((u16::from(id), u16::from(len)));
                }
                let mut new_targets = Vec::with_capacity(targets.len());
                for (id, c) in targets {
                    new_targets.push((u16::from(id), u16::from(c)));
                }
                self.data = TableData::U16 {
                    sources: new_sources,
                    targets: new_targets,
                };
            }
            other => self.data = other,
        }
    }

    fn promote_to_wide(&mut self) {
        let old = std::mem::replace(
            &mut self.data,
            TableData::Wide {
                sources: Vec::new(),
                targets: Vec::new(),
            },
        );
        match old {
            TableData::U8 { sources, targets } => {
                let mut new_sources = Vec::with_capacity(sources.len());
                for (id, len) in sources {
                    new_sources.push((usize::from(id), usize::from(len)));
                }
                let mut new_targets = Vec::with_capacity(targets.len());
                for (id, c) in targets {
                    new_targets.push((usize::from(id), u64::from(c)));
                }
                self.data = TableData::Wide {
                    sources: new_sources,
                    targets: new_targets,
                };
            }
            TableData::U16 { sources, targets } => {
                let mut new_sources = Vec::with_capacity(sources.len());
                for (id, len) in sources {
                    new_sources.push((usize::from(id), usize::from(len)));
                }
                let mut new_targets = Vec::with_capacity(targets.len());
                for (id, c) in targets {
                    new_targets.push((usize::from(id), u64::from(c)));
                }
                self.data = TableData::Wide {
                    sources: new_sources,
                    targets: new_targets,
                };
            }
            other => self.data = other,
        }
    }

    fn ensure_fits_id(&mut self, id: usize) {
        if id > u16::MAX as usize {
            if !matches!(self.data, TableData::Wide { .. }) {
                self.promote_to_wide();
            }
        } else if id > u8::MAX as usize && matches!(self.data, TableData::U8 { .. }) {
            self.promote_to_u16();
        }
    }

    #[inline]
    fn source_count(&self) -> usize {
        match &self.data {
            TableData::U8 { sources, .. } => sources.len(),
            TableData::U16 { sources, .. } => sources.len(),
            TableData::Wide { sources, .. } => sources.len(),
        }
    }

    #[inline]
    fn transition_count(&self) -> usize {
        match &self.data {
            TableData::U8 { sources, .. } => sources.iter().map(|&(_, len)| usize::from(len)).sum(),
            TableData::U16 { sources, .. } => {
                sources.iter().map(|&(_, len)| usize::from(len)).sum()
            }
            TableData::Wide { sources, .. } => sources.iter().map(|&(_, len)| len).sum(),
        }
    }

    #[inline]
    fn find_source(&self, src: usize) -> Option<usize> {
        match &self.data {
            TableData::U8 { sources, .. } => {
                let s = u8::try_from(src).ok()?;
                sources.iter().position(|&(id, _)| id == s)
            }
            TableData::U16 { sources, .. } => {
                let s = u16::try_from(src).ok()?;
                sources.iter().position(|&(id, _)| id == s)
            }
            TableData::Wide { sources, .. } => sources.iter().position(|&(id, _)| id == src),
        }
    }

    fn alloc_or_evict_source(&mut self, src: usize, max_sources: usize) -> usize {
        self.ensure_fits_id(src);
        let max_t = self.max_targets;
        match &mut self.data {
            TableData::U8 { sources, targets } => {
                let s = src as u8;
                if let Some(slot) = sources.iter().position(|&(id, _)| id == s) {
                    return slot;
                }
                if sources.len() < max_sources {
                    let slot = sources.len();
                    sources.push((s, 0));
                    let needed = (slot + 1) * max_t;
                    if targets.len() < needed {
                        targets.resize(needed, (0, 0));
                    }
                    return slot;
                }
                let mut victim = 0usize;
                let mut victim_key = (u64::MAX, usize::MAX);
                for (slot, &(id, len)) in sources.iter().enumerate() {
                    let start = slot * max_t;
                    let sum = targets[start..start + usize::from(len)]
                        .iter()
                        .fold(0u64, |acc, &(_, c)| acc.saturating_add(u64::from(c)));
                    let key = (sum, usize::from(id));
                    if key < victim_key {
                        victim_key = key;
                        victim = slot;
                    }
                }
                sources[victim] = (s, 0);
                victim
            }
            TableData::U16 { sources, targets } => {
                let s = src as u16;
                if let Some(slot) = sources.iter().position(|&(id, _)| id == s) {
                    return slot;
                }
                if sources.len() < max_sources {
                    let slot = sources.len();
                    sources.push((s, 0));
                    let needed = (slot + 1) * max_t;
                    if targets.len() < needed {
                        targets.resize(needed, (0, 0));
                    }
                    return slot;
                }
                let mut victim = 0usize;
                let mut victim_key = (u64::MAX, usize::MAX);
                for (slot, &(id, len)) in sources.iter().enumerate() {
                    let start = slot * max_t;
                    let sum = targets[start..start + usize::from(len)]
                        .iter()
                        .fold(0u64, |acc, &(_, c)| acc.saturating_add(u64::from(c)));
                    let key = (sum, usize::from(id));
                    if key < victim_key {
                        victim_key = key;
                        victim = slot;
                    }
                }
                sources[victim] = (s, 0);
                victim
            }
            TableData::Wide { sources, targets } => {
                if let Some(slot) = sources.iter().position(|&(id, _)| id == src) {
                    return slot;
                }
                if sources.len() < max_sources {
                    let slot = sources.len();
                    sources.push((src, 0));
                    let needed = (slot + 1) * max_t;
                    if targets.len() < needed {
                        targets.resize(needed, (0, 0));
                    }
                    return slot;
                }
                let mut victim = 0usize;
                let mut victim_key = (u64::MAX, usize::MAX);
                for (slot, &(id, len)) in sources.iter().enumerate() {
                    let start = slot * max_t;
                    let sum = targets[start..start + len]
                        .iter()
                        .fold(0u64, |acc, &(_, c)| acc.saturating_add(c));
                    let key = (sum, id);
                    if key < victim_key {
                        victim_key = key;
                        victim = slot;
                    }
                }
                sources[victim] = (src, 0);
                victim
            }
        }
    }

    fn record_target(&mut self, slot: usize, dst: usize) {
        self.ensure_fits_id(dst);
        let max_t = self.max_targets;
        let overflow = match &mut self.data {
            TableData::U8 { sources, targets } => {
                let d = dst as u8;
                let start = slot * max_t;
                let len = usize::from(sources[slot].1);
                let slice = &mut targets[start..start + len];
                if let Some((_, c)) = slice.iter_mut().find(|(id, _)| *id == d) {
                    if *c == u8::MAX {
                        1u8
                    } else {
                        *c += 1;
                        return;
                    }
                } else if len < max_t {
                    targets[start + len] = (d, 1);
                    sources[slot].1 += 1;
                    return;
                } else {
                    let mut victim_off = 0usize;
                    let mut victim_key = (u8::MAX, Reverse(0u8));
                    for (off, &(id, c)) in slice.iter().enumerate() {
                        let key = (c, Reverse(id));
                        if key < victim_key {
                            victim_key = key;
                            victim_off = off;
                        }
                    }
                    if victim_key.0 <= 1 {
                        slice[victim_off] = (d, 1);
                    } else {
                        slice[victim_off].1 -= 1;
                    }
                    return;
                }
            }
            TableData::U16 { sources, targets } => {
                let d = dst as u16;
                let start = slot * max_t;
                let len = usize::from(sources[slot].1);
                let slice = &mut targets[start..start + len];
                if let Some((_, c)) = slice.iter_mut().find(|(id, _)| *id == d) {
                    if *c == u16::MAX {
                        2u8
                    } else {
                        *c += 1;
                        return;
                    }
                } else if len < max_t {
                    targets[start + len] = (d, 1);
                    sources[slot].1 += 1;
                    return;
                } else {
                    let mut victim_off = 0usize;
                    let mut victim_key = (u16::MAX, Reverse(0u16));
                    for (off, &(id, c)) in slice.iter().enumerate() {
                        let key = (c, Reverse(id));
                        if key < victim_key {
                            victim_key = key;
                            victim_off = off;
                        }
                    }
                    if victim_key.0 <= 1 {
                        slice[victim_off] = (d, 1);
                    } else {
                        slice[victim_off].1 -= 1;
                    }
                    return;
                }
            }
            TableData::Wide { sources, targets } => {
                let start = slot * max_t;
                let len = sources[slot].1;
                let slice = &mut targets[start..start + len];
                if let Some((_, c)) = slice.iter_mut().find(|(id, _)| *id == dst) {
                    *c = c.saturating_add(1);
                    return;
                }
                if len < max_t {
                    targets[start + len] = (dst, 1);
                    sources[slot].1 = len + 1;
                    return;
                }
                let mut victim_off = 0usize;
                let mut victim_key = (u64::MAX, Reverse(0usize));
                for (off, &(id, c)) in slice.iter().enumerate() {
                    let key = (c, Reverse(id));
                    if key < victim_key {
                        victim_key = key;
                        victim_off = off;
                    }
                }
                if victim_key.0 <= 1 {
                    slice[victim_off] = (dst, 1);
                } else {
                    slice[victim_off].1 = slice[victim_off].1.saturating_sub(1);
                }
                return;
            }
        };
        if overflow == 1 {
            self.promote_to_u16();
        } else {
            self.promote_to_wide();
        }
        self.record_target(slot, dst);
    }

    fn accumulate_slot(
        &self,
        slot: usize,
        stack_scores: &mut [(usize, u64); STACK_SCORES_CAP],
        stack_len: &mut usize,
        heap_scores: &mut Vec<(usize, u64)>,
    ) {
        let max_t = self.max_targets;
        match &self.data {
            TableData::U8 { sources, targets } => {
                let start = slot * max_t;
                let len = usize::from(sources[slot].1);
                for &(dst, c) in &targets[start..start + len] {
                    add_score(
                        stack_scores,
                        stack_len,
                        heap_scores,
                        usize::from(dst),
                        u64::from(c),
                    );
                }
            }
            TableData::U16 { sources, targets } => {
                let start = slot * max_t;
                let len = usize::from(sources[slot].1);
                for &(dst, c) in &targets[start..start + len] {
                    add_score(
                        stack_scores,
                        stack_len,
                        heap_scores,
                        usize::from(dst),
                        u64::from(c),
                    );
                }
            }
            TableData::Wide { sources, targets } => {
                let start = slot * max_t;
                let len = sources[slot].1;
                for &(dst, c) in &targets[start..start + len] {
                    add_score(stack_scores, stack_len, heap_scores, dst, c);
                }
            }
        }
    }
}

/// Bounded first-order Markov predictor for `layer -> layer + 1` expert co-activation.
#[derive(Debug, Clone)]
pub struct MarkovExpertPredictor {
    max_layers: usize,
    max_sources: usize,
    max_targets: usize,
    transitions: Vec<LayerTable>,
    last_active: Vec<ActiveRoute>,
    last_layer: Option<usize>,
}

impl Default for MarkovExpertPredictor {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkovExpertPredictor {
    pub fn new() -> Self {
        Self::with_bounds(256, 256, 16)
    }

    pub fn with_bounds(max_layers: usize, max_sources: usize, max_targets: usize) -> Self {
        Self {
            max_layers: max_layers.max(1),
            max_sources: max_sources.max(1),
            max_targets: max_targets.max(1),
            transitions: Vec::new(),
            last_active: Vec::new(),
            last_layer: None,
        }
    }

    /// Record active experts at `layer_idx`, updating `layer - 1 -> layer` transitions.
    pub fn record_route(&mut self, layer_idx: usize, active_experts: &[usize]) {
        if active_experts.is_empty() {
            return;
        }
        // Deduplicate on the stack, then reuse the stored route across tokens.
        let mut route = [0usize; MAX_ROUTE_LEN];
        let mut len = 0usize;
        for &expert in active_experts {
            if !route[..len].contains(&expert) {
                route[len] = expert;
                len += 1;
                if len == MAX_ROUTE_LEN {
                    break;
                }
            }
        }
        let unique = &route[..len];
        if let Some(prev) = self.last_layer
            && prev.checked_add(1) == Some(layer_idx)
        {
            self.record_transition(prev, unique);
        }
        if let Some(entry) = self
            .last_active
            .iter_mut()
            .find(|r| r.layer_idx == layer_idx)
        {
            entry.update(unique);
        } else if self.last_active.len() < self.max_layers {
            if self.last_active.is_empty() && self.max_layers <= 64 {
                self.last_active.reserve(self.max_layers);
            }
            self.last_active
                .push(ActiveRoute::from_slice(layer_idx, unique));
        }
        self.last_layer = Some(layer_idx);
    }

    fn record_transition(&mut self, src_layer: usize, dsts: &[usize]) {
        let Some(prev_entry) = self.last_active.iter().find(|r| r.layer_idx == src_layer) else {
            return;
        };
        let mut srcs = [0usize; MAX_ROUTE_LEN];
        let srcs_len = prev_entry.copy_into(&mut srcs);
        let table_idx = if let Some(idx) = self
            .transitions
            .iter()
            .position(|t| t.layer_idx == src_layer)
        {
            idx
        } else if self.transitions.len() < self.max_layers {
            if self.transitions.is_empty() && self.max_layers <= 64 {
                self.transitions.reserve(self.max_layers);
            }
            self.transitions.push(LayerTable::new(
                src_layer,
                self.max_sources,
                self.max_targets,
            ));
            self.transitions.len() - 1
        } else {
            return;
        };
        let max_sources = self.max_sources;
        let table = &mut self.transitions[table_idx];
        for &src in &srcs[..srcs_len] {
            let slot = table.alloc_or_evict_source(src, max_sources);
            for &dst in dsts {
                table.record_target(slot, dst);
            }
        }
    }

    /// Predict the `top_k` most likely active experts for `layer_idx + 1`.
    pub fn predict_next_layer(&self, layer_idx: usize, top_k: usize) -> Vec<usize> {
        let Some(entry) = self.last_active.iter().find(|r| r.layer_idx == layer_idx) else {
            return Vec::new();
        };
        let mut active = [0usize; MAX_ROUTE_LEN];
        let len = entry.copy_into(&mut active);
        self.predict_next_layer_from(layer_idx, &active[..len], top_k)
    }

    /// Predict the `top_k` next-layer experts conditioned on explicit `active_experts`.
    pub fn predict_next_layer_from(
        &self,
        layer_idx: usize,
        active_experts: &[usize],
        top_k: usize,
    ) -> Vec<usize> {
        if top_k == 0 {
            return Vec::new();
        }
        let Some(table) = self.transitions.iter().find(|t| t.layer_idx == layer_idx) else {
            return Vec::new();
        };
        let mut stack_scores = [(0usize, 0u64); STACK_SCORES_CAP];
        let mut stack_len = 0usize;
        let mut heap_scores: Vec<(usize, u64)> = Vec::new();

        for &s in active_experts {
            if let Some(slot) = table.find_source(s) {
                table.accumulate_slot(slot, &mut stack_scores, &mut stack_len, &mut heap_scores);
            }
        }
        if stack_len == 0 && heap_scores.is_empty() {
            for slot in 0..table.source_count() {
                table.accumulate_slot(slot, &mut stack_scores, &mut stack_len, &mut heap_scores);
            }
        }

        let rank = |&(e, s): &(usize, u64)| (Reverse(s), e);
        if heap_scores.is_empty() {
            let ranked = &mut stack_scores[..stack_len];
            let out_len = top_k.min(ranked.len());
            if out_len < ranked.len() {
                ranked.select_nth_unstable_by_key(out_len, rank);
            }
            ranked[..out_len].sort_unstable_by_key(rank);
            let mut out = Vec::with_capacity(out_len);
            for &(e, _) in &ranked[..out_len] {
                out.push(e);
            }
            out
        } else {
            let out_len = top_k.min(heap_scores.len());
            if out_len < heap_scores.len() {
                heap_scores.select_nth_unstable_by_key(out_len, rank);
            }
            heap_scores[..out_len].sort_unstable_by_key(rank);
            let mut out = Vec::with_capacity(out_len);
            for &(e, _) in &heap_scores[..out_len] {
                out.push(e);
            }
            out
        }
    }

    pub fn tracked_sources(&self, layer_idx: usize) -> usize {
        self.transitions
            .iter()
            .find(|t| t.layer_idx == layer_idx)
            .map_or(0, LayerTable::source_count)
    }

    pub fn tracked_transitions(&self, layer_idx: usize) -> usize {
        self.transitions
            .iter()
            .find(|t| t.layer_idx == layer_idx)
            .map_or(0, LayerTable::transition_count)
    }
}

#[inline]
fn add_score(
    stack_scores: &mut [(usize, u64); STACK_SCORES_CAP],
    stack_len: &mut usize,
    heap_scores: &mut Vec<(usize, u64)>,
    dst: usize,
    c: u64,
) {
    if heap_scores.is_empty() {
        if let Some((_, total)) = stack_scores[..*stack_len]
            .iter_mut()
            .find(|(id, _)| *id == dst)
        {
            *total = total.saturating_add(c);
            return;
        }
        if *stack_len < STACK_SCORES_CAP {
            stack_scores[*stack_len] = (dst, c);
            *stack_len += 1;
            return;
        }
        heap_scores.reserve(STACK_SCORES_CAP * 2);
        heap_scores.extend_from_slice(&stack_scores[..*stack_len]);
    }
    if let Some((_, total)) = heap_scores.iter_mut().find(|(id, _)| *id == dst) {
        *total = total.saturating_add(c);
    } else {
        heap_scores.push((dst, c));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markov_predictor_converges_and_bounds_memory() {
        let mut pred = MarkovExpertPredictor::with_bounds(4, 3, 2);
        for _ in 0..8 {
            pred.record_route(0, &[1, 2]);
            pred.record_route(1, &[5, 7]);
        }
        pred.record_route(0, &[1]);
        pred.record_route(1, &[9]);
        assert_eq!(pred.predict_next_layer_from(0, &[1, 2], 2), vec![5, 7]);
        assert_eq!(pred.predict_next_layer(0, 2), vec![5, 7]);
        for layer in 0..10 {
            for e in 0..32 {
                pred.record_route(layer, &[e]);
                pred.record_route(layer + 1, &[e + 100, e + 200, e + 300]);
            }
        }
        assert!(pred.transitions.len() <= 4);
        for layer in 0..10 {
            assert!(pred.tracked_sources(layer) <= 3 && pred.tracked_transitions(layer) <= 6);
        }
    }
}
