//! Count requested heap bytes and serialized `PMRC` bytes for the pure-`std`
//! recall index across SplitMix64 boilerplate/novel token streams, with an
//! independent reference model, exact wire round trips, and CRC-32 corruption
//! rejection.
//!
//! Usage: `probe <seed>` prints one JSON line of metrics for that seed;
//! without an argument every challenge seed is run in turn.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-serve/src/recall/index.rs"]
mod index;
use index::{IndexError, RecallConfig, RecallEntry, RecallIndex, crc32_ieee, crc32_ieee_chunks};

const SEEDS: [u64; 4] = [5, 15, 25, 35];
const HUGE_DISK: usize = 16 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Counting allocator (single-threaded probe; alloc + full realloc size)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// SplitMix64 PRNG
// ---------------------------------------------------------------------------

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
        if upper == 0 {
            0
        } else {
            (self.next_u64() % upper as u64) as usize
        }
    }
}

// ---------------------------------------------------------------------------
// Regimes and token streams
// ---------------------------------------------------------------------------

struct Regime {
    name: &'static str,
    cfg: RecallConfig,
    /// Exact draft/record/state parity vs the reference model. Disk-bound
    /// regimes depend on the wire size and only check format-free invariants.
    parity: bool,
    docs: usize,
    min_len: usize,
    max_len: usize,
    boiler_pct: usize,
    checkpoint_every: usize,
}

fn cfg(
    max_disk_bytes: usize,
    max_entries: usize,
    min_ngram: usize,
    max_ngram: usize,
    max_continuation_tokens: usize,
    min_corroborations: u32,
) -> RecallConfig {
    RecallConfig {
        max_disk_bytes,
        max_entries,
        min_ngram,
        max_ngram,
        max_continuation_tokens,
        min_corroborations,
    }
}

fn regimes() -> Vec<Regime> {
    let r = |name, cfg, parity, docs, min_len, max_len, boiler_pct, checkpoint_every| Regime {
        name,
        cfg,
        parity,
        docs,
        min_len,
        max_len,
        boiler_pct,
        checkpoint_every,
    };
    vec![
        r(
            "boilerplate",
            cfg(HUGE_DISK, 384, 3, 10, 16, 2),
            true,
            18,
            40,
            160,
            70,
            6,
        ),
        r(
            "tight-lru",
            cfg(HUGE_DISK, 40, 2, 4, 4, 1),
            true,
            14,
            20,
            90,
            60,
            4,
        ),
        r(
            "edge-normalize",
            cfg(HUGE_DISK, 200, 0, 0, 0, 0),
            true,
            8,
            0,
            40,
            50,
            3,
        ),
        r(
            "inverted-bounds",
            cfg(HUGE_DISK, 120, 6, 2, 40, 3),
            true,
            10,
            10,
            120,
            80,
            5,
        ),
        r(
            "zero-entries",
            cfg(HUGE_DISK, 0, 3, 10, 16, 2),
            true,
            4,
            0,
            60,
            70,
            2,
        ),
        r(
            "disk-bound",
            cfg(5000, 4096, 3, 6, 8, 2),
            false,
            14,
            30,
            120,
            70,
            5,
        ),
        r("tiny-disk", cfg(0, 64, 3, 4, 2, 1), false, 6, 0, 50, 70, 3),
    ]
}

fn novel_token(rng: &mut SplitMix64) -> u32 {
    match rng.below(16) {
        0 => 0,
        1 => u32::MAX,
        2..=5 => rng.below(24) as u32,
        _ => (rng.next_u64() >> 32) as u32,
    }
}

fn gen_boilerplate(rng: &mut SplitMix64) -> Vec<Vec<u32>> {
    (0..8)
        .map(|_| {
            let len = 4 + rng.below(33);
            (0..len).map(|_| (rng.next_u64() >> 40) as u32).collect()
        })
        .collect()
}

fn gen_docs(rng: &mut SplitMix64, boiler: &[Vec<u32>], reg: &Regime) -> Vec<Vec<u32>> {
    (0..reg.docs)
        .map(|_| {
            let target = reg.min_len + rng.below(reg.max_len - reg.min_len + 1);
            let mut doc = Vec::with_capacity(target + 40);
            while doc.len() < target {
                if rng.below(100) < reg.boiler_pct {
                    let s = &boiler[rng.below(boiler.len())];
                    let start = doc.len();
                    doc.extend_from_slice(s);
                    if rng.below(6) == 0 {
                        let pos = start + rng.below(s.len());
                        doc[pos] = novel_token(rng);
                    }
                } else {
                    for _ in 0..1 + rng.below(10) {
                        doc.push(novel_token(rng));
                    }
                }
            }
            doc.truncate(target);
            doc
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Independent reference model (BTreeMap, linear-scan eviction)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NormCfg {
    max_entries: usize,
    min: usize,
    max: usize,
    cont: usize,
    corr: u32,
}

fn ref_norm(c: &RecallConfig) -> NormCfg {
    let min = c.min_ngram.clamp(1, 65535);
    NormCfg {
        max_entries: c.max_entries,
        min,
        max: c.max_ngram.clamp(min, 65535),
        cont: c.max_continuation_tokens.clamp(1, 65535),
        corr: c.min_corroborations.max(1),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RefEntry {
    cont: Vec<u32>,
    count: u32,
    tick: u64,
}

type RefMap = BTreeMap<Vec<u32>, RefEntry>;

fn ref_evict(map: &mut RefMap, max_entries: usize, corr: u32) {
    while map.len() > max_entries {
        let mut victim: Option<(&Vec<u32>, &RefEntry)> = None;
        for (k, e) in map.iter() {
            let better = match victim {
                None => true,
                Some((vk, ve)) => {
                    let a = (e.count >= corr, e.tick, e.count);
                    let b = (ve.count >= corr, ve.tick, ve.count);
                    a < b || (a == b && k < vk)
                }
            };
            if better {
                victim = Some((k, e));
            }
        }
        let key = victim.map(|(k, _)| k.clone()).expect("non-empty map");
        map.remove(&key);
    }
}

struct RefModel {
    n: NormCfg,
    map: RefMap,
    tick: u64,
    snaps: Vec<RefMap>,
}

impl RefModel {
    fn new(c: &RecallConfig) -> Self {
        Self {
            n: ref_norm(c),
            map: RefMap::new(),
            tick: 1,
            snaps: Vec::new(),
        }
    }

    fn bump(&mut self) -> u64 {
        let t = self.tick;
        self.tick = self.tick.saturating_add(1);
        t
    }
}

// ---------------------------------------------------------------------------
// Driver shared by the solution and the reference
// ---------------------------------------------------------------------------

struct Log {
    toks: Vec<u32>,
    events: Vec<u64>,
    snaps: Vec<Vec<u8>>,
    accepted: u64,
}

impl Log {
    fn with_capacity() -> Self {
        Self {
            toks: Vec::with_capacity(1 << 20),
            events: Vec::with_capacity(1 << 20),
            snaps: Vec::with_capacity(64),
            accepted: 0,
        }
    }

    fn assert_no_growth(&self) {
        assert_eq!(self.toks.capacity(), 1 << 20, "toks log grew");
        assert_eq!(self.events.capacity(), 1 << 20, "events log grew");
        assert_eq!(self.snaps.capacity(), 64, "snapshot log grew");
    }
}

trait Model {
    fn record(&mut self, key: &[u32], cont: &[u32]) -> bool;
    fn observe(&mut self, toks: &[u32]);
    fn draft_into(&mut self, ctx: &[u32], budget: usize, mutable: bool, out: &mut Vec<u32>);
    fn len(&self) -> usize;
    fn checkpoint(&mut self, log: &mut Log);
}

struct Sol {
    idx: RecallIndex,
    hash: [u8; 32],
    cfg: RecallConfig,
}

impl Model for Sol {
    fn record(&mut self, key: &[u32], cont: &[u32]) -> bool {
        black_box(self.idx.record_ngram(black_box(key), black_box(cont)))
    }

    fn observe(&mut self, toks: &[u32]) {
        self.idx.observe_tokens(black_box(toks));
        let c = self.idx.config();
        assert!(self.idx.len() <= c.max_entries, "max_entries cap violated");
        assert!(
            self.idx.serialized_bytes() <= c.max_disk_bytes,
            "max_disk_bytes cap violated"
        );
    }

    fn draft_into(&mut self, ctx: &[u32], budget: usize, mutable: bool, out: &mut Vec<u32>) {
        let d = if mutable {
            self.idx.draft(black_box(ctx), black_box(budget))
        } else {
            self.idx.draft_readonly(black_box(ctx), black_box(budget))
        };
        let d = black_box(d);
        assert!(d.len() <= budget, "draft exceeds budget");
        out.extend_from_slice(&d);
    }

    fn len(&self) -> usize {
        self.idx.len()
    }

    fn checkpoint(&mut self, log: &mut Log) {
        let bytes = black_box(self.idx.to_bytes()).expect("to_bytes within caps");
        assert_eq!(
            bytes.len(),
            self.idx.serialized_bytes(),
            "serialized_bytes() != to_bytes().len()"
        );
        assert!(bytes.len() <= self.idx.config().max_disk_bytes);
        let before = self.idx.len();
        let reloaded = RecallIndex::from_bytes(black_box(&bytes), self.hash, self.cfg.clone())
            .expect("round trip of a fresh snapshot");
        assert_eq!(reloaded.len(), before, "reload changed entry count");
        self.idx = reloaded;
        log.events.push(before as u64);
        log.snaps.push(bytes);
    }
}

impl Model for RefModel {
    fn record(&mut self, key: &[u32], cont: &[u32]) -> bool {
        let n = self.n;
        if n.max_entries == 0 || key.len() < n.min || key.len() > n.max || cont.is_empty() {
            return false;
        }
        let cont = &cont[..cont.len().min(n.cont)];
        let tick = self.bump();
        match self.map.get_mut(key) {
            Some(e) => {
                if e.cont == cont || e.cont.starts_with(cont) {
                    e.count = e.count.saturating_add(1);
                } else if cont.starts_with(&e.cont) {
                    e.cont = cont.to_vec();
                    e.count = e.count.saturating_add(1);
                } else {
                    e.cont = cont.to_vec();
                    e.count = 1;
                }
                e.tick = tick;
            }
            None => {
                self.map.insert(
                    key.to_vec(),
                    RefEntry {
                        cont: cont.to_vec(),
                        count: 1,
                        tick,
                    },
                );
            }
        }
        ref_evict(&mut self.map, n.max_entries, n.corr);
        true
    }

    fn observe(&mut self, toks: &[u32]) {
        let n = self.n;
        if toks.len() <= n.min || n.max_entries == 0 {
            return;
        }
        for w in n.min..=n.max.min(toks.len() - 1) {
            for s in 0..toks.len() - w {
                self.record(&toks[s..s + w], &toks[s + w..]);
            }
        }
    }

    fn draft_into(&mut self, ctx: &[u32], budget: usize, mutable: bool, out: &mut Vec<u32>) {
        let n = self.n;
        if budget == 0 || ctx.len() < n.min {
            return;
        }
        let mut w = n.max.min(ctx.len());
        while w >= n.min {
            let suffix = &ctx[ctx.len() - w..];
            let hit = self.map.get(suffix).is_some_and(|e| e.count >= n.corr);
            if hit {
                let tick = if mutable { Some(self.bump()) } else { None };
                let e = self.map.get_mut(suffix).expect("hit");
                if let Some(t) = tick {
                    e.tick = t;
                }
                out.extend_from_slice(&e.cont[..e.cont.len().min(budget)]);
                return;
            }
            w -= 1;
        }
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn checkpoint(&mut self, log: &mut Log) {
        log.events.push(self.map.len() as u64);
        self.snaps.push(self.map.clone());
        // A reload restarts the tick after the newest persisted entry.
        let max_tick = self.map.values().map(|e| e.tick).fold(1, u64::max);
        self.tick = max_tick.saturating_add(1);
    }
}

fn drive<M: Model>(m: &mut M, docs: &[Vec<u32>], reg: &Regime, seed: u64, log: &mut Log) {
    let n = ref_norm(&reg.cfg);
    for (d, doc) in docs.iter().enumerate() {
        let mut rng = SplitMix64(seed ^ ((d as u64 + 1) << 32) ^ 0xD1CE);
        // Speculative decode of `doc` against everything observed so far.
        let mut i = 0usize;
        while i < doc.len() {
            let r = rng.next_u64();
            let budget = match r % 16 {
                0 => 0,
                1 => 64,
                _ => 1 + ((r >> 8) % 8) as usize,
            };
            let mutable = (r >> 20) & 3 != 0;
            let start = log.toks.len();
            m.draft_into(&doc[..i], budget, mutable, &mut log.toks);
            let drafted = &log.toks[start..];
            log.events.push(drafted.len() as u64);
            let acc = drafted
                .iter()
                .zip(&doc[i..])
                .take_while(|(a, b)| a == b)
                .count();
            log.accepted += acc as u64;
            i += acc + 1;
        }
        // Direct record calls: out-of-range widths, empty, prefix, extension,
        // and replacement continuations.
        for _ in 0..8 {
            let s = rng.below(doc.len() + 1);
            let w = rng.below(n.max + 3).min(doc.len() - s);
            let key = &doc[s..s + w];
            let cont: &[u32] = match rng.below(4) {
                0 => &[],
                1 | 2 => {
                    let rest = &doc[s + w..];
                    &rest[..rng.below(n.cont + 3).min(rest.len())]
                }
                _ => {
                    let c0 = rng.below(doc.len() + 1);
                    let rest = &doc[c0..];
                    &rest[..rng.below(n.cont + 3).min(rest.len())]
                }
            };
            let ok = m.record(key, cont);
            log.events.push(ok as u64);
        }
        m.observe(doc);
        log.events.push(m.len() as u64);
        if (d + 1) % reg.checkpoint_every == 0 || d + 1 == docs.len() {
            m.checkpoint(log);
        }
    }
}

// ---------------------------------------------------------------------------
// Verification helpers
// ---------------------------------------------------------------------------

fn assert_matches_ref(idx: &RecallIndex, map: &RefMap, what: &str) {
    assert_eq!(idx.len(), map.len(), "{what}: entry count mismatch");
    assert_eq!(idx.is_empty(), map.is_empty(), "{what}: is_empty mismatch");
    for (k, e) in map {
        let want = RecallEntry {
            key: k.clone(),
            continuation: e.cont.clone(),
            count: e.count,
            last_tick: e.tick,
        };
        assert_eq!(
            idx.get(k),
            Some(&want),
            "{what}: entry mismatch for key {k:?}"
        );
    }
}

fn check_snapshot(
    rng: &mut SplitMix64,
    bytes: &[u8],
    hash: [u8; 32],
    reg: &Regime,
    reference: Option<&RefMap>,
    expected_len: u64,
) {
    let cfg = reg.cfg.clone();
    let idx = RecallIndex::from_bytes(bytes, hash, cfg.clone()).expect("valid snapshot loads");
    assert_eq!(idx.len() as u64, expected_len, "{}: reload len", reg.name);
    assert_eq!(idx.tokenizer_hash(), &hash);
    assert_eq!(
        idx.to_bytes().expect("re-serialize"),
        bytes,
        "{}: to_bytes(from_bytes(b)) != b",
        reg.name
    );
    if let Some(map) = reference {
        assert_matches_ref(&idx, map, reg.name);
        // Shrinking `max_entries` on load evicts exactly like the reference.
        let keep = map.len() / 2;
        let mut small = cfg.clone();
        small.max_entries = keep;
        let shrunk = RecallIndex::from_bytes(bytes, hash, small).expect("shrink on load");
        let mut want = map.clone();
        let n = ref_norm(&cfg);
        ref_evict(&mut want, keep, n.corr);
        assert_matches_ref(&shrunk, &want, "shrink-on-load");
    }

    // Wrong tokenizer lock with intact bytes.
    let mut other = hash;
    other[rng.below(32)] ^= 1 << rng.below(8);
    match RecallIndex::from_bytes(bytes, other, cfg.clone()) {
        Err(IndexError::TokenizerMismatch { expected, actual }) => {
            assert_eq!(expected, other);
            assert_eq!(actual, hash);
        }
        other => panic!("{}: expected TokenizerMismatch, got {other:?}", reg.name),
    }

    // Oversize input vs a tighter disk budget.
    let mut tight = cfg.clone();
    tight.max_disk_bytes = bytes.len() - 1;
    if tight.normalized().max_disk_bytes < bytes.len() {
        assert!(
            matches!(
                RecallIndex::from_bytes(bytes, hash, tight),
                Err(IndexError::FileTooLarge { .. })
            ),
            "{}: oversize image accepted",
            reg.name
        );
    }

    // Single-bit flips: whole header region, tail, and random payload bytes.
    let mut buf = bytes.to_vec();
    let mut positions: Vec<usize> = (0..bytes.len().min(80)).collect();
    positions.extend(bytes.len().saturating_sub(8)..bytes.len());
    for _ in 0..48 {
        positions.push(rng.below(bytes.len()));
    }
    for &p in &positions {
        let bit = 1u8 << rng.below(8);
        buf[p] ^= bit;
        assert!(
            RecallIndex::from_bytes(&buf, hash, cfg.clone()).is_err(),
            "{}: bit flip at byte {p} accepted",
            reg.name
        );
        buf[p] ^= bit;
    }
    assert_eq!(buf, bytes);

    // Truncation and trailing garbage.
    let mut cuts = vec![0, 1, bytes.len() / 2, bytes.len() - 1];
    for _ in 0..24 {
        cuts.push(rng.below(bytes.len()));
    }
    for &c in &cuts {
        assert!(
            RecallIndex::from_bytes(&bytes[..c], hash, cfg.clone()).is_err(),
            "{}: truncation to {c} bytes accepted",
            reg.name
        );
    }
    for extra in [&[rng.next_u64() as u8][..], &[0, 0, 0, 0][..]] {
        let mut longer = bytes.to_vec();
        longer.extend_from_slice(extra);
        assert!(
            RecallIndex::from_bytes(&longer, hash, cfg.clone()).is_err(),
            "{}: trailing bytes accepted",
            reg.name
        );
    }
}

fn crc_reference(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn check_static_api(rng: &mut SplitMix64) {
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32_ieee(b""), 0);
    assert_eq!(crc32_ieee_chunks(&[b"1234", b"", b"56789"]), 0xCBF4_3926);
    for _ in 0..64 {
        let len = rng.below(300);
        let buf: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        let cut = rng.below(len + 1);
        assert_eq!(crc32_ieee(&buf), crc_reference(&buf));
        assert_eq!(
            crc32_ieee_chunks(&[&buf[..cut], &buf[cut..]]),
            crc_reference(&buf)
        );
    }

    let d = RecallConfig::default();
    assert_eq!(
        d,
        cfg(16 * 1024 * 1024, 32_768, 3, 10, 16, 2),
        "default config"
    );
    let edge = [
        cfg(0, 0, 0, 0, 0, 0),
        cfg(1, 7, 9, 3, 70_000, 0),
        cfg(usize::MAX, usize::MAX, 70_000, 80_000, 1, u32::MAX),
        cfg(57, 1, 1, 1, 1, 1),
    ];
    for c in edge {
        let got = c.normalized();
        let want = ref_norm(&c);
        assert_eq!(
            (
                got.max_entries,
                got.min_ngram,
                got.max_ngram,
                got.max_continuation_tokens,
                got.min_corroborations
            ),
            (want.max_entries, want.min, want.max, want.cont, want.corr),
            "normalized({c:?})"
        );
        assert!(got.max_disk_bytes >= c.max_disk_bytes);
        assert_eq!(got.normalized(), got, "normalized() must be idempotent");
    }
}

// ---------------------------------------------------------------------------
// Passes
// ---------------------------------------------------------------------------

#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
struct Metrics {
    alloc_bytes: u64,
    serialized_bytes: u64,
    accepted_drafts: u64,
}

fn run_pass(seed: u64) -> Metrics {
    let pass_live = LIVE.load(Relaxed);
    let mut metrics = Metrics::default();
    let mut rng = SplitMix64(seed.wrapping_mul(0xA24B_AED4_963E_E407) ^ 0x5EED);
    check_static_api(&mut rng);
    let mut hash = [0u8; 32];
    for b in hash.iter_mut() {
        *b = rng.next_u64() as u8;
    }
    let boiler = gen_boilerplate(&mut rng);

    for (ri, reg) in regimes().iter().enumerate() {
        let mut stream_rng = SplitMix64(seed ^ ((ri as u64 + 1) * 0x1000_0001));
        let docs = gen_docs(&mut stream_rng, &boiler, reg);
        let drive_seed = seed.wrapping_mul(31).wrapping_add(ri as u64);

        // --- Measured: solution only, logs pre-reserved. ---
        let mut log = Log::with_capacity();
        let live0 = LIVE.load(Relaxed);
        let bytes0 = BYTES.load(Relaxed);
        {
            let mut sol = Sol {
                idx: RecallIndex::new(hash, reg.cfg.clone()),
                hash,
                cfg: reg.cfg.clone(),
            };
            let c = sol.idx.config().clone();
            let n = ref_norm(&reg.cfg);
            assert_eq!(
                (c.max_entries, c.min_ngram, c.max_ngram),
                (n.max_entries, n.min, n.max),
                "{}: config()",
                reg.name
            );
            assert!(sol.idx.is_empty());
            drive(&mut sol, &docs, reg, drive_seed, &mut log);
        }
        let alloc = BYTES.load(Relaxed) - bytes0;
        log.assert_no_growth();
        let snap_cap: usize = log.snaps.iter().map(Vec::capacity).sum();
        assert_eq!(
            LIVE.load(Relaxed) - live0,
            snap_cap as isize,
            "{}: live bytes leaked by the index",
            reg.name
        );
        metrics.alloc_bytes += alloc as u64;
        metrics.serialized_bytes += log.snaps.iter().map(|s| s.len() as u64).sum::<u64>();
        metrics.accepted_drafts += log.accepted;

        // --- Unmeasured: reference parity and wire checks. ---
        let mut ref_log = Log::with_capacity();
        let mut reference = RefModel::new(&reg.cfg);
        if reg.parity {
            assert!(reg.cfg.max_disk_bytes >= HUGE_DISK);
            drive(&mut reference, &docs, reg, drive_seed, &mut ref_log);
            assert_eq!(
                log.accepted, ref_log.accepted,
                "{}: accepted drafts",
                reg.name
            );
            assert!(
                log.toks == ref_log.toks,
                "{}: draft tokens diverge",
                reg.name
            );
            assert!(log.events == ref_log.events, "{}: events diverge", reg.name);
            assert_eq!(log.snaps.len(), reference.snaps.len());
        }
        let snap_lens: Vec<u64> = {
            // Entry counts logged at each checkpoint, in order.
            let mut lens = Vec::new();
            let mut it = log.snaps.iter();
            let mut k = 0;
            for doc_idx in 0..reg.docs {
                if (doc_idx + 1) % reg.checkpoint_every == 0 || doc_idx + 1 == reg.docs {
                    k += 1;
                    let _ = it.next();
                }
            }
            assert_eq!(k, log.snaps.len());
            // Recover from the solution's own index of reloaded entry counts.
            for s in &log.snaps {
                let idx = RecallIndex::from_bytes(s, hash, reg.cfg.clone()).expect("load");
                lens.push(idx.len() as u64);
            }
            lens
        };
        let mut wire_rng = SplitMix64(seed ^ 0xC0DE ^ ri as u64);
        for (k, s) in log.snaps.iter().enumerate() {
            let r = if reg.parity {
                Some(&reference.snaps[k])
            } else {
                None
            };
            check_snapshot(&mut wire_rng, s, hash, reg, r, snap_lens[k]);
        }
    }
    drop(boiler);
    assert_eq!(
        LIVE.load(Relaxed),
        pass_live,
        "live bytes leaked across pass"
    );
    metrics
}

fn main() {
    // Warm up lazily initialized std state (hash keys, stdout) before counting.
    let warm: std::collections::HashMap<u32, u32> = (0..4).map(|i| (i, i)).collect();
    black_box(&warm);
    drop(warm);

    let seeds: Vec<u64> = match std::env::args().nth(1) {
        Some(arg) => vec![arg.parse().expect("seed must be an integer")],
        None => SEEDS.to_vec(),
    };
    for seed in seeds {
        let first = run_pass(seed);
        let second = run_pass(seed);
        assert_eq!(first, second, "seed {seed}: passes disagree");
        assert!(first.serialized_bytes > 0 && first.alloc_bytes > 0);
        println!(
            "{{\"seed\":{seed},\"alloc_bytes\":{},\"serialized_bytes\":{},\"accepted_drafts\":{}}}",
            first.alloc_bytes, first.serialized_bytes, first.accepted_drafts
        );
    }
}
