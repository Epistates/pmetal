//! Offline probe for the pure-`std` prefix radix index.
//!
//! Drives a multi-seed, multi-tenant insert / lookup / remove / split / merge
//! workload against two interleaved `RadixNode<u64>` instances and checks every
//! result against an independent flat-vector brute-force oracle. Requested heap
//! bytes are counted only while production radix code runs; the net live-byte
//! delta of those sections must return to zero once every tree is dropped.
//!
//! Usage: `probe SEED [SEED ...]` -> `{"samples":[{"seed":S,"metrics":{...}}]}`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cmp::Reverse;
use std::collections::HashMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-cache/src/radix_index.rs"]
mod radix_index;
use radix_index::{RadixEntryMeta, RadixNode, common_prefix};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// Requested bytes and net live bytes attributed to production radix code.
#[derive(Default)]
struct Meter {
    bytes: usize,
    live: isize,
}

impl Meter {
    fn run<R>(&mut self, f: impl FnOnce() -> R) -> R {
        let b0 = BYTES.load(Relaxed);
        let l0 = LIVE.load(Relaxed);
        let out = black_box(f());
        self.bytes += BYTES.load(Relaxed) - b0;
        self.live += LIVE.load(Relaxed) - l0;
        out
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, upper: usize) -> usize {
        (self.next_u64() % upper as u64) as usize
    }

    fn range(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        lo + self.below(hi_inclusive - lo + 1)
    }
}

#[derive(Clone, Debug)]
struct Meta {
    tokens: Vec<u32>,
    marks: Vec<usize>,
}

impl RadixEntryMeta for Meta {
    fn tokens_slice(&self) -> &[u32] {
        &self.tokens
    }

    fn mark_positions(&self) -> &[usize] {
        &self.marks
    }
}

// ── Independent flat-vector reference oracle ────────────────────────────────

fn ref_common(a: &[u32], b: &[u32]) -> usize {
    let mut i = 0;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    i
}

fn ref_eligible(tokens: &[u32], marks: &[usize]) -> bool {
    marks.is_empty() || marks.len() > 1 || marks[0] < tokens.len()
}

fn ref_usable(marks: &[usize], limit: usize) -> usize {
    if marks.is_empty() {
        return limit;
    }
    let mut best = 0;
    for &m in marks {
        if m <= limit && m > best {
            best = m;
        }
    }
    best
}

struct FlatEntry {
    id: u64,
    tokens: Vec<u32>,
    marks: Vec<usize>,
}

#[derive(Default)]
struct Oracle {
    rows: Vec<FlatEntry>,
}

impl Oracle {
    fn entries_at(&self, q: &[u32]) -> Vec<u64> {
        let mut out: Vec<u64> = self
            .rows
            .iter()
            .filter(|r| r.tokens == q)
            .map(|r| r.id)
            .collect();
        out.sort_unstable();
        out
    }

    fn position(&self, tokens: &[u32], id: u64) -> Option<usize> {
        self.rows
            .iter()
            .position(|r| r.id == id && r.tokens == tokens)
    }

    /// A canonical compressed trie has a node at depth `k` along `q` iff some
    /// stored sequence equals `q[..k]` or two stored sequences sharing
    /// `q[..k]` continue with different tokens.
    fn node_at(&self, k: usize, cps: &[usize]) -> bool {
        let mut next: Option<u32> = None;
        for (r, &c) in self.rows.iter().zip(cps) {
            if c < k {
                continue;
            }
            if r.tokens.len() == k {
                return true;
            }
            let t = r.tokens[k];
            match next {
                None => next = Some(t),
                Some(prev) if prev != t => return true,
                _ => {}
            }
        }
        false
    }

    /// Returns `(usable, id, stored_len)` sorted by `(usable desc, len asc, id asc)`.
    fn find(&self, q: &[u32]) -> Vec<(usize, u64, usize)> {
        let n = q.len();
        if n < 2 || self.rows.is_empty() {
            return Vec::new();
        }
        let max_usable = n - 1;
        let cps: Vec<usize> = self.rows.iter().map(|r| ref_common(&r.tokens, q)).collect();
        let c_max = cps.iter().copied().max().unwrap_or(0);
        let path: Vec<usize> = (1..=c_max).filter(|&k| self.node_at(k, &cps)).collect();
        let d_star = path.last().copied().unwrap_or(0);
        let diverged = c_max > d_star;

        let mut out = Vec::new();
        for (r, &c) in self.rows.iter().zip(&cps) {
            let eligible = ref_eligible(&r.tokens, &r.marks);
            let limit = if diverged && c == c_max {
                if !eligible {
                    continue;
                }
                c_max.min(max_usable)
            } else if eligible {
                match path.iter().rev().find(|&&d| d <= c) {
                    Some(&d) => d.min(max_usable),
                    None => continue,
                }
            } else if c == r.tokens.len() && c > 0 {
                c.min(max_usable)
            } else {
                continue;
            };
            let u = ref_usable(&r.marks, limit);
            if u > 0 {
                out.push((u, r.id, r.tokens.len()));
            }
        }
        out.sort_unstable_by_key(|&(u, id, len)| (Reverse(u), len, id));
        out
    }
}

// ── Workload ────────────────────────────────────────────────────────────────

struct Tenant {
    base: Vec<u32>,
    alphabet: u32,
    offset: u32,
}

struct Instance {
    tree: Option<RadixNode<u64>>,
    map: HashMap<u64, Meta>,
    oracle: Oracle,
    next_id: u64,
    history: Vec<Vec<u32>>,
}

impl Instance {
    fn new(first_id: u64) -> Self {
        Self {
            tree: Some(RadixNode::default()),
            map: HashMap::new(),
            oracle: Oracle::default(),
            next_id: first_id,
            history: Vec::new(),
        }
    }

    fn tree(&mut self) -> &mut RadixNode<u64> {
        self.tree.as_mut().expect("tree alive")
    }
}

fn mix(h: &mut u64, v: u64) {
    *h = (*h ^ v).wrapping_mul(0x0000_0100_0000_01b3);
}

fn gen_extension(rng: &mut SplitMix64, t: &Tenant, len: usize, out: &mut Vec<u32>) {
    for _ in 0..len {
        out.push(t.offset + rng.below(t.alphabet as usize) as u32);
    }
}

fn pick_live<'a>(rng: &mut SplitMix64, inst: &'a Instance) -> Option<&'a FlatEntry> {
    if inst.oracle.rows.is_empty() {
        None
    } else {
        Some(&inst.oracle.rows[rng.below(inst.oracle.rows.len())])
    }
}

fn gen_sequence(rng: &mut SplitMix64, inst: &Instance, tenants: &[Tenant]) -> Vec<u32> {
    let t = &tenants[rng.below(tenants.len())];
    let mut out = Vec::new();
    match rng.below(16) {
        // Chat continuation from a tenant system prompt.
        0..=3 => {
            out.extend_from_slice(&t.base);
            let len = rng.range(0, 24);
            gen_extension(rng, t, len, &mut out);
        }
        // Extend a stored sequence (descends through existing nodes).
        4..=5 => {
            if let Some(e) = pick_live(rng, inst) {
                out.extend_from_slice(&e.tokens);
            }
            let len = rng.range(1, 16);
            gen_extension(rng, t, len, &mut out);
        }
        // Truncate a stored sequence (splits an edge with an entry at the cut).
        6..=7 => {
            if let Some(e) = pick_live(rng, inst) {
                let k = rng.range(0, e.tokens.len());
                out.extend_from_slice(&e.tokens[..k]);
            }
        }
        // Diverge mid-sequence (splits an edge into two branches).
        8..=9 => {
            if let Some(e) = pick_live(rng, inst) {
                let k = rng.range(0, e.tokens.len());
                out.extend_from_slice(&e.tokens[..k]);
                let fork = e.tokens.get(k).copied();
                let len = rng.range(1, 12);
                for _ in 0..len {
                    let mut v = t.offset + rng.below(t.alphabet as usize + 1) as u32;
                    if out.len() == k && Some(v) == fork {
                        v = v.wrapping_add(1);
                    }
                    out.push(v);
                }
            }
        }
        // Full-range u32 tokens including extremes.
        10 => {
            let len = rng.range(1, 40);
            for _ in 0..len {
                out.push(match rng.below(6) {
                    0 => 0,
                    1 => u32::MAX,
                    2 => u32::MAX - 1,
                    _ => rng.next_u64() as u32,
                });
            }
        }
        // Empty sequence (entry stored at the root).
        11 => {}
        // Long document.
        12 => {
            out.extend_from_slice(&t.base);
            let len = rng.range(96, 220);
            gen_extension(rng, t, len, &mut out);
        }
        // Exact duplicate tokens under another fingerprint / id.
        13..=14 => {
            if let Some(e) = pick_live(rng, inst) {
                out.extend_from_slice(&e.tokens);
            }
        }
        // Replay of a historic (possibly removed) sequence.
        _ => {
            if !inst.history.is_empty() {
                let h = &inst.history[rng.below(inst.history.len())];
                out.extend_from_slice(h);
            }
        }
    }
    out
}

fn gen_marks(rng: &mut SplitMix64, len: usize) -> Vec<usize> {
    match rng.below(6) {
        0 | 1 => Vec::new(),
        2 => vec![len],
        3 => {
            if len == 0 {
                vec![0]
            } else {
                vec![rng.below(len)]
            }
        }
        4 => {
            let k = rng.range(2, 4);
            let mut m: Vec<usize> = (0..k).map(|_| rng.range(0, len)).collect();
            m.sort_unstable();
            m.dedup();
            m
        }
        _ => vec![0],
    }
}

fn gen_query(rng: &mut SplitMix64, inst: &Instance, tenants: &[Tenant]) -> Vec<u32> {
    let t = &tenants[rng.below(tenants.len())];
    let mut q = Vec::new();
    match rng.below(10) {
        0..=1 => {
            if let Some(e) = pick_live(rng, inst) {
                q.extend_from_slice(&e.tokens);
            }
        }
        2..=3 => {
            if let Some(e) = pick_live(rng, inst) {
                q.extend_from_slice(&e.tokens);
            }
            let len = rng.range(1, 20);
            gen_extension(rng, t, len, &mut q);
        }
        4 => {
            if let Some(e) = pick_live(rng, inst) {
                let k = rng.range(0, e.tokens.len());
                q.extend_from_slice(&e.tokens[..k]);
            }
        }
        5..=6 => {
            if let Some(e) = pick_live(rng, inst) {
                let k = rng.range(0, e.tokens.len());
                q.extend_from_slice(&e.tokens[..k]);
            }
            let len = rng.range(1, 10);
            gen_extension(rng, t, len, &mut q);
        }
        7 => {
            q.extend_from_slice(&t.base);
            let len = rng.range(0, 30);
            gen_extension(rng, t, len, &mut q);
        }
        8 => {
            let len = rng.range(0, 2);
            gen_extension(rng, t, len, &mut q);
        }
        _ => {
            if !inst.history.is_empty() {
                let h = &inst.history[rng.below(inst.history.len())];
                q.extend_from_slice(h);
            }
        }
    }
    q
}

fn op_insert(
    rng: &mut SplitMix64,
    inst: &mut Instance,
    tenants: &[Tenant],
    meter: &mut Meter,
    h: &mut u64,
) {
    let tokens = gen_sequence(rng, inst, tenants);
    let marks = gen_marks(rng, tokens.len());
    let id = inst.next_id;
    inst.next_id += 1 + rng.below(3) as u64;
    let eligible = ref_eligible(&tokens, &marks);
    {
        let tree = inst.tree();
        meter.run(|| tree.insert(black_box(&tokens), black_box(id), eligible));
    }
    inst.map.insert(
        id,
        Meta {
            tokens: tokens.clone(),
            marks: marks.clone(),
        },
    );
    if inst.history.len() < 512 {
        inst.history.push(tokens.clone());
    } else {
        let slot = rng.below(512);
        inst.history[slot] = tokens.clone();
    }
    mix(h, id ^ (tokens.len() as u64) << 32);
    inst.oracle.rows.push(FlatEntry { id, tokens, marks });
}

fn op_remove_live(rng: &mut SplitMix64, inst: &mut Instance, meter: &mut Meter, h: &mut u64) {
    if inst.oracle.rows.is_empty() {
        return;
    }
    let idx = rng.below(inst.oracle.rows.len());
    let row = inst.oracle.rows.swap_remove(idx);
    inst.map.remove(&row.id);
    let eligible = ref_eligible(&row.tokens, &row.marks);
    let tree = inst.tree();
    let removed = meter.run(|| tree.remove(black_box(&row.tokens), black_box(row.id), eligible));
    assert!(removed, "remove of live entry {} returned false", row.id);
    mix(h, row.id.rotate_left(7));
}

fn op_remove_bogus(rng: &mut SplitMix64, inst: &mut Instance, meter: &mut Meter, h: &mut u64) {
    let (tokens, id) = match (rng.below(4), pick_live(rng, inst)) {
        // Live id, wrong (truncated) tokens.
        (0, Some(e)) if !e.tokens.is_empty() => {
            let k = rng.below(e.tokens.len());
            (e.tokens[..k].to_vec(), e.id)
        }
        // Live id, extended tokens.
        (1, Some(e)) => {
            let mut t = e.tokens.clone();
            t.push(rng.next_u64() as u32);
            (t, e.id)
        }
        // Live tokens, unknown id.
        (2, Some(e)) => (e.tokens.clone(), u64::MAX - rng.below(1000) as u64),
        // Historic tokens, random id.
        _ => {
            let t = if inst.history.is_empty() {
                vec![rng.next_u64() as u32]
            } else {
                inst.history[rng.below(inst.history.len())].clone()
            };
            (t, rng.next_u64() >> 1)
        }
    };
    let expect = inst.oracle.position(&tokens, id);
    let eligible = match expect {
        Some(i) => ref_eligible(&tokens, &inst.oracle.rows[i].marks),
        None => rng.below(2) == 0,
    };
    let removed = {
        let tree = inst.tree();
        meter.run(|| tree.remove(black_box(&tokens), black_box(id), eligible))
    };
    assert_eq!(
        removed,
        expect.is_some(),
        "remove({tokens:?}, {id}) mismatch vs oracle"
    );
    if let Some(i) = expect {
        let row = inst.oracle.rows.swap_remove(i);
        inst.map.remove(&row.id);
    }
    mix(h, u64::from(removed) + 0x51);
}

fn op_entries_at(
    rng: &mut SplitMix64,
    inst: &mut Instance,
    tenants: &[Tenant],
    meter: &mut Meter,
    h: &mut u64,
) {
    let q = if rng.below(2) == 0 {
        gen_query(rng, inst, tenants)
    } else {
        gen_sequence(rng, inst, tenants)
    };
    let mut got: Vec<u64> = {
        let tree = inst.tree.as_ref().expect("tree alive");
        meter.run(|| tree.entries_at(black_box(&q))).to_vec()
    };
    got.sort_unstable();
    let want = inst.oracle.entries_at(&q);
    assert_eq!(got, want, "entries_at({q:?}) mismatch vs oracle");
    for id in got {
        mix(h, id);
    }
}

fn op_find(
    rng: &mut SplitMix64,
    inst: &mut Instance,
    tenants: &[Tenant],
    meter: &mut Meter,
    h: &mut u64,
) {
    let q = gen_query(rng, inst, tenants);
    let got = {
        let tree = inst.tree.as_ref().expect("tree alive");
        let map = &inst.map;
        meter.run(|| tree.find_candidates(black_box(&q), black_box(map)))
    };
    // Production order: usable desc, then stored length asc; ties unspecified.
    for w in got.windows(2) {
        let ka = (Reverse(w[0].0), inst.map[&w[0].1].tokens.len());
        let kb = (Reverse(w[1].0), inst.map[&w[1].1].tokens.len());
        assert!(ka <= kb, "find_candidates({q:?}) not ordered: {got:?}");
    }
    let mut canon: Vec<(usize, u64, usize)> = got
        .iter()
        .map(|&(u, id)| (u, id, inst.map[&id].tokens.len()))
        .collect();
    canon.sort_unstable_by_key(|&(u, id, len)| (Reverse(u), len, id));
    let want = inst.oracle.find(&q);
    assert_eq!(canon, want, "find_candidates({q:?}) mismatch vs oracle");
    for &(u, id, _) in &canon {
        mix(h, id ^ (u as u64) << 40);
    }
    meter.run(|| drop(got));
}

fn check_common_prefix(rng: &mut SplitMix64, h: &mut u64) {
    for _ in 0..256 {
        let la = rng.range(0, 24);
        let a: Vec<u32> = (0..la).map(|_| rng.below(3) as u32).collect();
        let mut b = a.clone();
        b.truncate(rng.range(0, la));
        let extra = rng.range(0, 6);
        for _ in 0..extra {
            b.push(rng.below(3) as u32);
        }
        let got = black_box(common_prefix(black_box(&a), black_box(&b)));
        assert_eq!(got, ref_common(&a, &b), "common_prefix({a:?}, {b:?})");
        mix(h, got as u64);
    }
}

/// Small hand-written split/merge scenario with known structure.
fn check_fixed(meter: &mut Meter, h: &mut u64) {
    let mut inst = Instance::new(1);
    let seqs: [(&[u32], &[usize]); 6] = [
        (&[1, 2, 3, 4, 5, 6], &[]),
        (&[1, 2, 3, 9, 9], &[]),
        (&[1, 2, 3], &[3]),
        (&[1, 2], &[1, 2]),
        (&[1, 2, 3, 4, 5, 6], &[4]),
        (&[], &[]),
    ];
    for (i, (t, m)) in seqs.iter().enumerate() {
        let id = i as u64 + 1;
        let eligible = ref_eligible(t, m);
        let tree = inst.tree();
        meter.run(|| tree.insert(black_box(t), id, eligible));
        inst.map.insert(
            id,
            Meta {
                tokens: t.to_vec(),
                marks: m.to_vec(),
            },
        );
        inst.oracle.rows.push(FlatEntry {
            id,
            tokens: t.to_vec(),
            marks: m.to_vec(),
        });
    }
    let queries: [&[u32]; 7] = [
        &[1, 2, 3, 4, 5, 6, 7],
        &[1, 2, 3, 4, 7],
        &[1, 2, 3, 9],
        &[1, 2, 7],
        &[1, 2],
        &[5, 5, 5],
        &[1],
    ];
    let removal_order = [3u64, 1, 4, 2, 6, 5];
    for step in 0..=removal_order.len() {
        for q in queries {
            let got = {
                let tree = inst.tree.as_ref().expect("tree alive");
                let map = &inst.map;
                meter.run(|| tree.find_candidates(black_box(q), black_box(map)))
            };
            let mut canon: Vec<(usize, u64, usize)> = got
                .iter()
                .map(|&(u, id)| (u, id, inst.map[&id].tokens.len()))
                .collect();
            canon.sort_unstable_by_key(|&(u, id, len)| (Reverse(u), len, id));
            assert_eq!(canon, inst.oracle.find(q), "fixed step {step} query {q:?}");
            mix(h, canon.len() as u64);
            meter.run(|| drop(got));
        }
        if step < removal_order.len() {
            let id = removal_order[step];
            let i = inst
                .oracle
                .rows
                .iter()
                .position(|r| r.id == id)
                .expect("fixed id");
            let row = inst.oracle.rows.swap_remove(i);
            inst.map.remove(&id);
            let eligible = ref_eligible(&row.tokens, &row.marks);
            let tree = inst.tree();
            assert!(meter.run(|| tree.remove(black_box(&row.tokens), id, eligible)));
        }
    }
    let tree = inst.tree.take();
    meter.run(|| drop(tree));
}

fn run_pass(seed: u64) -> (usize, isize, u64) {
    let live_start = LIVE.load(Relaxed);
    let mut meter = Meter::default();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut rng = SplitMix64(seed.wrapping_mul(0xa076_1d64_78bd_642f) ^ 0x7261_6469_785f_6978);

    check_common_prefix(&mut rng, &mut h);
    check_fixed(&mut meter, &mut h);

    // Tenants share a BOS/header prefix; some share an identical system prompt.
    let shared_header: Vec<u32> = vec![1, 151_644, 8_948];
    let mut tenants = Vec::new();
    for i in 0..6u32 {
        let mut base = shared_header.clone();
        if i % 3 != 2 {
            let len = rng.range(4, 48);
            let alpha = 5 + i;
            for _ in 0..len {
                base.push(100 * (i / 2) + rng.below(alpha as usize) as u32);
            }
        }
        tenants.push(Tenant {
            base,
            alphabet: [2, 3, 5, 17, 64, 1000][i as usize],
            offset: 10_000 * (i % 4),
        });
    }

    // Two instances share the same id space to prove isolation.
    let first_id = seed * 1_000_003;
    let mut insts = [Instance::new(first_id), Instance::new(first_id)];
    let phases: [(usize, [usize; 5]); 3] = [
        // (steps, weights: insert, remove_live, remove_bogus, entries_at, find)
        (1100, [60, 8, 4, 10, 18]),
        (1100, [30, 28, 6, 12, 24]),
        (700, [8, 50, 6, 12, 24]),
    ];
    for (steps, w) in phases {
        let total: usize = w.iter().sum();
        for _ in 0..steps {
            let inst = &mut insts[rng.below(2)];
            let mut roll = rng.below(total);
            let mut op = 0;
            while roll >= w[op] {
                roll -= w[op];
                op += 1;
            }
            match op {
                0 => op_insert(&mut rng, inst, &tenants, &mut meter, &mut h),
                1 => op_remove_live(&mut rng, inst, &mut meter, &mut h),
                2 => op_remove_bogus(&mut rng, inst, &mut meter, &mut h),
                3 => op_entries_at(&mut rng, inst, &tenants, &mut meter, &mut h),
                _ => op_find(&mut rng, inst, &tenants, &mut meter, &mut h),
            }
        }
    }

    // Drain one instance completely (cascading merges) while the other keeps
    // its contents, then verify both.
    let (a, b) = insts.split_at_mut(1);
    let (drain, keep) = (&mut a[0], &mut b[0]);
    while !drain.oracle.rows.is_empty() {
        op_remove_live(&mut rng, drain, &mut meter, &mut h);
        if rng.below(8) == 0 {
            op_find(&mut rng, keep, &tenants, &mut meter, &mut h);
            op_entries_at(&mut rng, keep, &tenants, &mut meter, &mut h);
        }
    }
    for i in 0..drain.history.len() {
        let q = drain.history[i].clone();
        let tree = drain.tree.as_ref().expect("tree alive");
        assert!(
            meter.run(|| tree.entries_at(black_box(&q))).is_empty(),
            "drained tree still holds {q:?}"
        );
    }
    // Regrow the drained instance from scratch after the full drain.
    for _ in 0..200 {
        op_insert(&mut rng, drain, &tenants, &mut meter, &mut h);
        if rng.below(3) == 0 {
            op_find(&mut rng, drain, &tenants, &mut meter, &mut h);
        }
    }
    for _ in 0..100 {
        op_find(&mut rng, drain, &tenants, &mut meter, &mut h);
        op_find(&mut rng, keep, &tenants, &mut meter, &mut h);
    }

    for inst in &mut insts {
        let tree = inst.tree.take();
        meter.run(|| drop(tree));
    }
    drop(insts);
    drop(tenants);
    drop(shared_header);
    let live_end = LIVE.load(Relaxed);
    assert_eq!(
        live_end,
        live_start,
        "pass leaked {} live bytes",
        live_end - live_start
    );
    (meter.bytes, meter.live, h)
}

fn main() {
    let seeds: Vec<u64> = std::env::args()
        .skip(1)
        .map(|s| s.parse().expect("seed must be a u64"))
        .collect();
    assert!(!seeds.is_empty(), "usage: probe SEED [SEED ...]");
    // Warm up std's lazily-initialised per-thread hashing state so its one-time
    // allocation is not attributed to the first pass.
    let mut warm = HashMap::new();
    warm.insert(0u64, 0u64);
    drop(black_box(warm));
    let mut rows = Vec::new();
    for seed in seeds {
        // Two consecutive independent passes must agree exactly.
        let (bytes1, live1, h1) = run_pass(seed);
        let (bytes2, live2, h2) = run_pass(seed);
        assert_eq!(h1, h2, "seed {seed}: passes disagree");
        let leak = live1.max(0) + live2.max(0);
        assert!(live1 >= 0 && live2 >= 0, "seed {seed}: negative live delta");
        rows.push(format!(
            "{{\"seed\":{seed},\"metrics\":{{\"alloc_bytes\":{},\"live_bytes_leak\":{leak}}}}}",
            bytes1 + bytes2
        ));
    }
    println!("{{\"samples\":[{}]}}", rows.join(","));
}
