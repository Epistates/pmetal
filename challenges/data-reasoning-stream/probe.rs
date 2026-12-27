//! Exact per-token `Route` oracle and requested-heap-byte counter for the
//! pure-`std` reasoning splitter core (`reasoning_state.rs`).
//!
//! An independent reference router (written against classified token kinds,
//! not the solution's field layout) checks every token's `Route`, plus
//! `in_reasoning`, `awaiting_recipient` and `recipient_message_end` after
//! priming and after every token, across Qwen 3, Gemma 4, Harmony (gpt-oss),
//! Inkling 2, Muse Glimmer, mixed and marker-less vocabularies. Literal
//! expected route strings pin the reference itself to hand-checked cases.
//!
//! Marker contract (what `ReasoningSplitter::new` guarantees): all present
//! marker ids are pairwise distinct; `harmony_*` only with `harmony_channel`;
//! `gemma_thought` only with `gemma_open`; `inkling_*` only with both
//! `inkling_thinking` and `inkling_end`; Glimmer only without
//! `harmony_channel`; Glimmer recipients are distinct, non-empty, and made of
//! non-marker tokens. Payload tokens may be any id, markers included.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-data/src/reasoning_state.rs"]
mod reasoning_state;
use reasoning_state::{Glimmer, ReasoningMarkerIds, ReasoningSplitter, Route};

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

/// Add the heap bytes requested while `f` runs to `acc`.
fn measured<T>(acc: &mut usize, f: impl FnOnce() -> T) -> T {
    let before = BYTES.load(Relaxed);
    let out = f();
    *acc += BYTES.load(Relaxed) - before;
    out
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

    /// True with probability `pct` percent.
    fn chance(&mut self, pct: usize) -> bool {
        self.below(100) < pct
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}

// Indices into `Spec::opt`.
const GEMMA_OPEN: usize = 0;
const GEMMA_CLOSE: usize = 1;
const THOUGHT: usize = 2;
const NEWLINE: usize = 3;
const H_START: usize = 4;
const H_CHANNEL: usize = 5;
const H_MESSAGE: usize = 6;
const H_END: usize = 7;
const ANALYSIS: usize = 8;
const I_MODEL: usize = 9;
const I_THINKING: usize = 10;
const I_TEXT: usize = 11;
const I_TOOL_JSON: usize = 12;
const I_TOOL_TEXT: usize = 13;
const I_TOOL_ERROR: usize = 14;
const I_END: usize = 15;
const I_EOS: usize = 16;
const SLOTS: usize = 17;

/// What a token means to the reference router.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    TurnStart,
    ThinkOpen,
    ThinkClose,
    Slot(usize),
    Plain,
}

#[derive(Debug, Clone)]
struct GSpec {
    start: u32,
    message: u32,
    eom: u32,
    eot: u32,
    recipients: [Vec<u32>; 3],
}

#[derive(Debug, Clone, Default)]
struct Spec {
    think_open: Vec<u32>,
    think_close: Vec<u32>,
    turn_starts: Vec<u32>,
    opt: [Option<u32>; SLOTS],
    glimmer: Option<GSpec>,
    /// Non-marker tokens (always includes thought/analysis/newline words).
    plain: Vec<u32>,
    thought_word: u32,
    analysis_word: u32,
    newline_word: u32,
}

impl Spec {
    fn markers(&self) -> ReasoningMarkerIds {
        let o = &self.opt;
        ReasoningMarkerIds {
            think_open: self.think_open.clone(),
            think_close: self.think_close.clone(),
            turn_starts: self.turn_starts.clone(),
            gemma_open: o[GEMMA_OPEN],
            gemma_close: o[GEMMA_CLOSE],
            gemma_thought: o[THOUGHT],
            newline: o[NEWLINE],
            harmony_start: o[H_START],
            harmony_channel: o[H_CHANNEL],
            harmony_message: o[H_MESSAGE],
            harmony_end: o[H_END],
            harmony_analysis: o[ANALYSIS],
            inkling_model: o[I_MODEL],
            inkling_thinking: o[I_THINKING],
            inkling_text: o[I_TEXT],
            inkling_tool_json: o[I_TOOL_JSON],
            inkling_tool_text: o[I_TOOL_TEXT],
            inkling_tool_error: o[I_TOOL_ERROR],
            inkling_end: o[I_END],
            inkling_eos: o[I_EOS],
        }
    }

    fn kind(&self, t: u32) -> Kind {
        if self.turn_starts.contains(&t) {
            return Kind::TurnStart;
        }
        if self.think_open.contains(&t) {
            return Kind::ThinkOpen;
        }
        if self.think_close.contains(&t) {
            return Kind::ThinkClose;
        }
        match self.opt.iter().position(|&o| o == Some(t)) {
            Some(slot) => Kind::Slot(slot),
            None => Kind::Plain,
        }
    }

    /// Every marker id plus every plain token.
    fn pool(&self) -> Vec<u32> {
        let mut pool = self.plain.clone();
        pool.extend(&self.think_open);
        pool.extend(&self.think_close);
        pool.extend(&self.turn_starts);
        pool.extend(self.opt.iter().flatten());
        if let Some(g) = &self.glimmer {
            pool.extend([g.start, g.message, g.eom, g.eot]);
        }
        pool
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Free,
    Gemma {
        first: Option<u32>,
        n: usize,
    },
    Harmony {
        seen_channel: bool,
        name: Option<u32>,
    },
    Inkling {
        n: usize,
    },
}

struct RefGlimmer<'a> {
    spec: &'a GSpec,
    hdr: [u32; 64],
    len: usize,
    reading: bool,
    body: Route,
}

/// Independent reference router.
struct Reference<'a> {
    spec: &'a Spec,
    mode: Mode,
    reasoning: bool,
    tool_json: bool,
    glimmer: Option<RefGlimmer<'a>>,
}

impl<'a> Reference<'a> {
    fn new(spec: &'a Spec) -> Self {
        Self {
            spec,
            mode: Mode::Free,
            reasoning: false,
            tool_json: false,
            glimmer: spec.glimmer.as_ref().map(|g| RefGlimmer {
                spec: g,
                hdr: [0; 64],
                len: 0,
                reading: false,
                body: Route::Answer,
            }),
        }
    }

    fn prime(&mut self, prompt: &[u32]) {
        for &t in prompt {
            self.route(t);
        }
    }

    fn in_reasoning(&self) -> bool {
        self.reasoning && self.mode == Mode::Free
    }

    fn awaiting_recipient(&self) -> bool {
        matches!(&self.glimmer, Some(g) if g.body == Route::Markup)
    }

    fn recipient_message_end(&self) -> Option<u32> {
        self.glimmer.as_ref().map(|g| g.spec.eom)
    }

    fn glimmer_route(g: &mut RefGlimmer<'_>, t: u32) -> Route {
        let s = g.spec;
        if t == s.start || t == s.eom || t == s.eot {
            g.len = 0;
            g.reading = t == s.start;
            g.body = Route::Markup;
            return Route::Markup;
        }
        if t == s.message {
            if g.reading {
                g.reading = false;
                let hdr = &g.hdr[..g.len];
                g.body = if s.recipients[0] == hdr {
                    Route::Reasoning
                } else if s.recipients[1] == hdr || s.recipients[2] == hdr {
                    Route::Answer
                } else {
                    Route::Markup
                };
            }
            return Route::Markup;
        }
        if g.reading {
            let longest = s.recipients.iter().map(Vec::len).max().unwrap_or(0);
            if g.len < longest {
                g.hdr[g.len] = t;
                g.len += 1;
            } else {
                g.reading = false;
            }
            return Route::Markup;
        }
        g.body
    }

    fn route(&mut self, t: u32) -> Route {
        if let Some(g) = &mut self.glimmer {
            let r = Self::glimmer_route(g, t);
            self.reasoning = g.body == Route::Reasoning;
            return r;
        }
        let o = self.spec.opt;
        let kind = self.spec.kind(t);
        match self.mode {
            Mode::Free => {}
            Mode::Gemma { first, n } => {
                if kind == Kind::Slot(GEMMA_CLOSE) {
                    self.reasoning = false;
                    self.mode = Mode::Free;
                } else {
                    let first = first.or(Some(t));
                    let n = n + 1;
                    if kind == Kind::Slot(NEWLINE) || n >= 4 {
                        self.reasoning = o[THOUGHT].is_some() && first == o[THOUGHT];
                        self.mode = Mode::Free;
                    } else {
                        self.mode = Mode::Gemma { first, n };
                    }
                }
                return Route::Markup;
            }
            Mode::Harmony { seen_channel, name } => {
                if kind == Kind::Slot(H_MESSAGE) {
                    self.reasoning = name.is_some() && name == o[ANALYSIS];
                    self.mode = Mode::Free;
                } else if kind == Kind::Slot(H_CHANNEL) {
                    self.mode = Mode::Harmony {
                        seen_channel: true,
                        name,
                    };
                } else if seen_channel && name.is_none() {
                    self.mode = Mode::Harmony {
                        seen_channel,
                        name: Some(t),
                    };
                }
                return Route::Markup;
            }
            Mode::Inkling { n } => {
                match kind {
                    Kind::Slot(I_THINKING) => {
                        self.reasoning = true;
                        self.tool_json = false;
                        self.mode = Mode::Free;
                    }
                    Kind::Slot(I_TEXT | I_TOOL_TEXT | I_TOOL_ERROR | I_END | I_EOS) => {
                        self.reasoning = false;
                        self.tool_json = false;
                        self.mode = Mode::Free;
                    }
                    Kind::Slot(I_TOOL_JSON) => {
                        self.reasoning = false;
                        self.tool_json = true;
                        self.mode = Mode::Free;
                        return Route::Answer;
                    }
                    _ => {
                        self.mode = if n + 1 >= 16 {
                            Mode::Free
                        } else {
                            Mode::Inkling { n: n + 1 }
                        };
                    }
                }
                return Route::Markup;
            }
        }
        match kind {
            Kind::TurnStart | Kind::Slot(I_TEXT | I_TOOL_TEXT | I_TOOL_ERROR | I_EOS) => {
                self.reasoning = false;
                self.tool_json = false;
                Route::Markup
            }
            Kind::Slot(I_MODEL) => {
                self.reasoning = false;
                self.tool_json = false;
                self.mode = Mode::Inkling { n: 0 };
                Route::Markup
            }
            Kind::Slot(I_THINKING) => {
                self.reasoning = true;
                self.tool_json = false;
                Route::Markup
            }
            Kind::Slot(I_TOOL_JSON) => {
                self.reasoning = false;
                self.tool_json = true;
                Route::Answer
            }
            Kind::Slot(I_END) => {
                self.reasoning = false;
                if std::mem::take(&mut self.tool_json) {
                    Route::Answer
                } else {
                    Route::Markup
                }
            }
            Kind::Slot(H_START | H_CHANNEL) => {
                self.reasoning = false;
                self.mode = Mode::Harmony {
                    seen_channel: kind == Kind::Slot(H_CHANNEL),
                    name: None,
                };
                Route::Markup
            }
            Kind::Slot(GEMMA_OPEN) => {
                self.mode = Mode::Gemma { first: None, n: 0 };
                Route::Markup
            }
            Kind::ThinkOpen => {
                self.reasoning = true;
                Route::Markup
            }
            Kind::ThinkClose | Kind::Slot(GEMMA_CLOSE | H_END) => {
                self.reasoning = false;
                Route::Markup
            }
            _ if self.reasoning => Route::Reasoning,
            _ => Route::Answer,
        }
    }
}

fn code(r: Route) -> char {
    match r {
        Route::Reasoning => 'R',
        Route::Answer => 'A',
        Route::Markup => 'M',
    }
}

/// Totals for one pass.
#[derive(Default, PartialEq, Eq, Debug)]
struct Tally {
    bytes: usize,
    fingerprint: u64,
    tokens: usize,
}

/// Route `prompt` then `generated` through both the solution and the
/// reference, asserting exact agreement; returns the solution's routes.
fn run(
    spec: &Spec,
    prompt: &[u32],
    generated: &[u32],
    clone_at: Option<usize>,
    tally: &mut Tally,
) -> String {
    let live = LIVE.load(Relaxed);
    let markers = spec.markers();
    let gspec = spec.glimmer.clone();
    let mut bytes = 0usize;
    let mut s = measured(&mut bytes, || {
        let glimmer = gspec.map(|g| {
            Glimmer::new(
                black_box(g.start),
                black_box(g.message),
                black_box(g.eom),
                black_box(g.eot),
                black_box(g.recipients),
            )
        });
        ReasoningSplitter::from_markers(black_box(markers), glimmer)
    });
    let mut r = Reference::new(spec);
    measured(&mut bytes, || s.prime(black_box(prompt)));
    r.prime(prompt);
    // `at` is the generated index just routed, or `None` after priming.
    let check_state = |s: &ReasoningSplitter, r: &Reference, at: Option<usize>| {
        let got = (
            black_box(s.in_reasoning()),
            black_box(s.awaiting_recipient()),
            black_box(s.recipient_message_end()),
        );
        let want = (
            r.in_reasoning(),
            r.awaiting_recipient(),
            r.recipient_message_end(),
        );
        assert_eq!(
            got, want,
            "state (in_reasoning, awaiting_recipient, recipient_message_end) mismatch \
             after generated[{at:?}] (None = after prime)\n\
             spec={spec:?}\nprompt={prompt:?}\ngenerated={generated:?}"
        );
    };
    check_state(&s, &r, None);
    let mut routes = String::with_capacity(generated.len());
    let mut twin: Option<ReasoningSplitter> = None;
    for (i, &t) in generated.iter().enumerate() {
        if clone_at == Some(i) {
            twin = Some(s.clone());
        }
        let got = measured(&mut bytes, || black_box(s.route(black_box(t))));
        let want = r.route(t);
        assert_eq!(
            got, want,
            "route mismatch at generated[{i}]={t} (routes so far {routes:?})\n\
             spec={spec:?}\nprompt={prompt:?}\ngenerated={generated:?}"
        );
        if let Some(twin) = twin.as_mut() {
            assert_eq!(twin.route(t), want, "cloned splitter diverged at {i}");
        }
        routes.push(code(got));
        check_state(&s, &r, Some(i));
        tally.fingerprint =
            (tally.fingerprint ^ (got as u64 + 1)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    tally.tokens += prompt.len() + generated.len();
    drop(r);
    drop(twin);
    drop(s);
    // Everything allocated since `live` is freed except the returned routes.
    let leaked = LIVE.load(Relaxed) - live - routes.capacity() as isize;
    assert_eq!(leaked, 0, "heap bytes leaked after dropping the splitter");
    tally.bytes += bytes;
    routes
}

/// Distinct token ids: dense small ids or sparse full-range ids.
struct Ids {
    used: Vec<u32>,
    sparse: bool,
}

impl Ids {
    fn fresh(&mut self, rng: &mut SplitMix64) -> u32 {
        loop {
            let id = if self.sparse {
                match rng.below(4) {
                    0 => u32::MAX - rng.below(64) as u32,
                    1 => rng.below(1 << 20) as u32,
                    _ => rng.next_u64() as u32,
                }
            } else {
                rng.below(320) as u32
            };
            if !self.used.contains(&id) {
                self.used.push(id);
                return id;
            }
        }
    }

    fn some(&mut self, rng: &mut SplitMix64, pct: usize) -> Option<u32> {
        rng.chance(pct).then(|| self.fresh(rng))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Family {
    Qwen,
    Gemma,
    Harmony,
    Inkling,
    Glimmer,
}

const FAMILIES: [Family; 5] = [
    Family::Qwen,
    Family::Gemma,
    Family::Harmony,
    Family::Inkling,
    Family::Glimmer,
];

/// A vocabulary with `on` families fully present plus random extras.
fn build_spec(rng: &mut SplitMix64, on: &[Family], extras: usize) -> (Spec, Vec<Family>) {
    let mut ids = Ids {
        used: Vec::new(),
        sparse: rng.chance(35),
    };
    let mut s = Spec::default();
    for _ in 0..20 {
        let id = ids.fresh(rng);
        s.plain.push(id);
    }
    s.thought_word = ids.fresh(rng);
    s.analysis_word = ids.fresh(rng);
    s.newline_word = ids.fresh(rng);
    s.plain
        .extend([s.thought_word, s.analysis_word, s.newline_word]);
    let mut fams: Vec<Family> = on.to_vec();
    for f in FAMILIES {
        if !fams.contains(&f) && rng.chance(extras) {
            fams.push(f);
        }
    }
    if fams.contains(&Family::Harmony) {
        fams.retain(|&f| f != Family::Glimmer);
    }
    let has = |f| fams.contains(&f);

    let n_think = if has(Family::Qwen) {
        1 + rng.below(2)
    } else {
        rng.below(2) * rng.below(3)
    };
    for _ in 0..n_think {
        let id = ids.fresh(rng);
        s.think_open.push(id);
    }
    let n_close = if has(Family::Qwen) {
        1 + rng.below(2)
    } else {
        rng.below(2) * rng.below(3)
    };
    for _ in 0..n_close {
        let id = ids.fresh(rng);
        s.think_close.push(id);
    }
    let n_turn = if has(Family::Qwen) || has(Family::Gemma) {
        1 + rng.below(4)
    } else {
        rng.below(3)
    };
    for _ in 0..n_turn {
        let id = ids.fresh(rng);
        s.turn_starts.push(id);
    }

    let o = &mut s.opt;
    if has(Family::Gemma) {
        o[GEMMA_OPEN] = Some(ids.fresh(rng));
        o[GEMMA_CLOSE] = ids.some(rng, 92);
        o[THOUGHT] = rng.chance(95).then_some(s.thought_word);
    } else {
        o[GEMMA_CLOSE] = ids.some(rng, 15);
    }
    o[NEWLINE] = rng
        .chance(if has(Family::Gemma) { 95 } else { 50 })
        .then_some(s.newline_word);
    if has(Family::Harmony) {
        o[H_CHANNEL] = Some(ids.fresh(rng));
        o[H_START] = ids.some(rng, 92);
        o[H_MESSAGE] = ids.some(rng, 95);
        o[H_END] = ids.some(rng, 92);
        o[ANALYSIS] = rng.chance(95).then_some(s.analysis_word);
    }
    if has(Family::Inkling) {
        o[I_THINKING] = Some(ids.fresh(rng));
        o[I_END] = Some(ids.fresh(rng));
        for slot in [
            I_MODEL,
            I_TEXT,
            I_TOOL_JSON,
            I_TOOL_TEXT,
            I_TOOL_ERROR,
            I_EOS,
        ] {
            o[slot] = ids.some(rng, 88);
        }
    }
    if has(Family::Glimmer) {
        let prefix: Vec<u32> = (0..1 + rng.below(3)).map(|_| rng.pick(&s.plain)).collect();
        let mut tails: Vec<u32> = Vec::new();
        while tails.len() < 3 {
            let t = rng.pick(&s.plain);
            if !tails.contains(&t) {
                tails.push(t);
            }
        }
        let rec = |tail: u32, rng: &mut SplitMix64| {
            let mut v = prefix.clone();
            v.push(tail);
            for _ in 0..rng.below(2) {
                v.push(rng.pick(&s.plain));
            }
            v
        };
        let recipients = [rec(tails[0], rng), rec(tails[1], rng), rec(tails[2], rng)];
        s.glimmer = Some(GSpec {
            start: ids.fresh(rng),
            message: ids.fresh(rng),
            eom: ids.fresh(rng),
            eot: ids.fresh(rng),
            recipients,
        });
    }
    (s, fams)
}

struct Gen<'a> {
    rng: &'a mut SplitMix64,
    spec: &'a Spec,
    out: Vec<u32>,
}

impl Gen<'_> {
    fn push(&mut self, t: Option<u32>, pct: usize) {
        if let Some(t) = t
            && self.rng.chance(pct)
        {
            self.out.push(t);
        }
    }

    fn push_any(&mut self, list: &[u32], pct: usize) {
        if !list.is_empty() && self.rng.chance(pct) {
            let t = self.rng.pick(list);
            self.out.push(t);
        }
    }

    fn plain(&mut self) {
        let t = self.rng.pick(&self.spec.plain);
        self.out.push(t);
    }

    fn body(&mut self) {
        let n = match self.rng.below(10) {
            0 => 0,
            1 => 40 + self.rng.below(200),
            _ => 1 + self.rng.below(8),
        };
        for _ in 0..n {
            self.plain();
        }
    }

    fn turn(&mut self, family: Family) {
        let s = self.spec;
        let o = s.opt;
        let assistant = self.rng.chance(65);
        match family {
            Family::Qwen => {
                self.push_any(&s.turn_starts, 92);
                self.plain();
                if assistant {
                    self.push_any(&s.think_open, 80);
                    self.body();
                    self.push_any(&s.think_close, 85);
                } else {
                    self.push_any(&s.think_open, 10);
                }
                self.body();
            }
            Family::Gemma => {
                self.push_any(&s.turn_starts, 85);
                self.plain();
                if assistant {
                    self.push(o[GEMMA_OPEN], 95);
                    let name = if self.rng.chance(70) {
                        s.thought_word
                    } else {
                        self.rng.pick(&s.plain)
                    };
                    self.out.push(name);
                    if self.rng.chance(20) {
                        for _ in 0..self.rng.below(5) {
                            self.plain();
                        }
                    }
                    self.push(o[NEWLINE], 85);
                    self.body();
                    self.push(o[GEMMA_CLOSE], 85);
                }
                self.body();
            }
            Family::Harmony => {
                self.push(o[H_START], 90);
                self.plain();
                if assistant || self.rng.chance(20) {
                    self.push(o[H_CHANNEL], 95);
                    let name = if self.rng.chance(50) {
                        s.analysis_word
                    } else {
                        self.rng.pick(&s.plain)
                    };
                    self.out.push(name);
                    if self.rng.chance(15) {
                        self.push(o[H_CHANNEL], 50);
                        self.plain();
                    }
                }
                self.push(o[H_MESSAGE], 95);
                self.body();
                self.push(o[H_END], 80);
            }
            Family::Inkling => {
                self.push(o[I_MODEL], 90);
                let n = if self.rng.chance(6) {
                    13 + self.rng.below(8)
                } else {
                    self.rng.below(4)
                };
                for _ in 0..n {
                    self.plain();
                }
                let content = [I_THINKING, I_TEXT, I_TOOL_JSON, I_TOOL_TEXT, I_TOOL_ERROR];
                let slot = self.rng.pick(&content);
                self.push(o[slot], 92);
                self.body();
                let close = if self.rng.chance(75) { I_END } else { I_EOS };
                self.push(o[close], 85);
            }
            Family::Glimmer => {
                let Some(g) = &s.glimmer else { return };
                self.out.push(g.start);
                match self.rng.below(20) {
                    0..=11 => {
                        let i = self.rng.below(3);
                        self.out.extend(&g.recipients[i]);
                    }
                    12..=14 => {
                        for _ in 0..self.rng.below(6) {
                            self.plain();
                        }
                    }
                    15..=16 => {
                        let i = self.rng.below(3);
                        let cut = self.rng.below(g.recipients[i].len());
                        self.out.extend(&g.recipients[i][..cut]);
                    }
                    _ => {
                        let i = self.rng.below(3);
                        self.out.extend(&g.recipients[i]);
                        for _ in 0..1 + self.rng.below(3) {
                            self.plain();
                        }
                    }
                }
                self.push(Some(g.message), 95);
                self.body();
                let end = if self.rng.chance(60) { g.eom } else { g.eot };
                self.push(Some(end), 90);
            }
        }
    }
}

/// One random scenario: vocabulary, prompt and generated tokens.
fn scenario(rng: &mut SplitMix64, regime: usize) -> (Spec, Vec<u32>, Vec<u32>) {
    let (on, extras, mixed): (&[Family], usize, bool) = match regime {
        0 => (&[Family::Qwen], 20, false),
        1 => (&[Family::Gemma], 20, false),
        2 => (&[Family::Harmony], 20, false),
        3 => (&[Family::Inkling], 20, false),
        4 => (&[Family::Glimmer], 20, false),
        5 => (&[], 60, true),
        6 => (&[], 50, true),
        _ => (&[], 0, false),
    };
    let (spec, fams) = build_spec(rng, on, extras);
    let mut seq = if regime == 6 || fams.is_empty() {
        // Pure random tokens over every marker and plain token.
        let pool = spec.pool();
        let long = rng.chance(10);
        let n = rng.below(if long { 1500 } else { 120 });
        (0..n).map(|_| rng.pick(&pool)).collect()
    } else {
        let mut g = Gen {
            rng,
            spec: &spec,
            out: Vec::new(),
        };
        for _ in 0..1 + g.rng.below(6) {
            let family = if mixed { g.rng.pick(&fams) } else { fams[0] };
            g.turn(family);
        }
        g.out
    };
    // Mutate: replace, delete or insert random tokens.
    let rate = rng.pick(&[0usize, 0, 0, 2, 8, 25]);
    if rate > 0 && !seq.is_empty() {
        let pool = spec.pool();
        let mut out = Vec::with_capacity(seq.len() + 8);
        for &t in &seq {
            if rng.chance(rate) {
                match rng.below(3) {
                    0 => out.push(rng.pick(&pool)),
                    1 => {}
                    _ => {
                        out.push(t);
                        out.push(rng.pick(&pool));
                    }
                }
            } else {
                out.push(t);
            }
        }
        seq = out;
    }
    let cut = if rng.chance(30) {
        0
    } else {
        rng.below(seq.len() + 1)
    };
    let generated = seq.split_off(cut);
    (spec, seq, generated)
}

/// Hand-checked literal cases: (spec, prompt, generated, expected routes,
/// expected (in_reasoning, awaiting_recipient) after prime).
fn literal_cases() -> Vec<(Spec, Vec<u32>, Vec<u32>, String, (bool, bool))> {
    let base = |plain_hi: u32| Spec {
        plain: (50..plain_hi).collect(),
        thought_word: 22,
        analysis_word: 34,
        newline_word: 23,
        ..Spec::default()
    };
    let mut qwen = base(70);
    qwen.think_open = vec![10, 12];
    qwen.think_close = vec![11, 13];
    qwen.turn_starts = vec![1, 2];

    let mut gemma = base(70);
    gemma.turn_starts = vec![2];
    gemma.opt[GEMMA_OPEN] = Some(20);
    gemma.opt[GEMMA_CLOSE] = Some(21);
    gemma.opt[THOUGHT] = Some(22);
    gemma.opt[NEWLINE] = Some(23);

    let mut harmony = base(70);
    harmony.opt[H_START] = Some(30);
    harmony.opt[H_CHANNEL] = Some(31);
    harmony.opt[H_MESSAGE] = Some(32);
    harmony.opt[H_END] = Some(33);
    harmony.opt[ANALYSIS] = Some(34);

    let mut inkling = base(70);
    inkling.turn_starts = vec![3];
    for (slot, id) in [
        (I_MODEL, 40),
        (I_THINKING, 41),
        (I_TEXT, 42),
        (I_TOOL_JSON, 43),
        (I_TOOL_TEXT, 44),
        (I_TOOL_ERROR, 45),
        (I_END, 46),
        (I_EOS, 47),
    ] {
        inkling.opt[slot] = Some(id);
    }

    let mut glimmer = base(100);
    glimmer.think_open = vec![10];
    glimmer.glimmer = Some(GSpec {
        start: 80,
        message: 81,
        eom: 82,
        eot: 83,
        recipients: [vec![90, 91], vec![90, 92], vec![90, 93]],
    });
    let bare = base(70);

    let plains16: Vec<u32> = (50..66).collect();
    let mut inkling_long = vec![40];
    inkling_long.extend(&plains16);
    inkling_long.push(60);
    let inkling_long_want = "M".repeat(17) + "A";

    let cases: Vec<(Spec, Vec<u32>, Vec<u32>, &str, (bool, bool))> = vec![
        // Qwen3: the model opens the block.
        (
            qwen.clone(),
            vec![1, 50, 51, 1, 52],
            vec![10, 60, 61, 11, 62],
            "MRRMA",
            (false, false),
        ),
        // Qwen3.5: the template opens it.
        (
            qwen.clone(),
            vec![1, 52, 10],
            vec![60, 11, 62],
            "RMA",
            (true, false),
        ),
        // A block left open in an earlier turn doesn't leak.
        (
            qwen.clone(),
            vec![1, 50, 12, 51, 2, 52],
            vec![62],
            "A",
            (false, false),
        ),
        // Cut off mid-thought; second open/close names.
        (
            qwen.clone(),
            vec![],
            vec![12, 60, 61],
            "MRR",
            (false, false),
        ),
        (
            qwen.clone(),
            vec![12],
            vec![60, 13, 61, 10, 62, 1, 63],
            "RMAMRMA",
            (true, false),
        ),
        // Gemma 4 thought channel.
        (
            gemma.clone(),
            vec![2, 50, 51, 2, 52],
            vec![20, 22, 23, 60, 21, 62],
            "MMMRMA",
            (false, false),
        ),
        // Header timeout at 4 tokens keeps the thought name.
        (
            gemma.clone(),
            vec![],
            vec![20, 22, 60, 61, 62, 63],
            "MMMMMR",
            (false, false),
        ),
        // Non-thought channel; close inside header.
        (
            gemma.clone(),
            vec![],
            vec![20, 70, 23, 60],
            "MMMA",
            (false, false),
        ),
        (
            gemma.clone(),
            vec![],
            vec![20, 22, 21, 60],
            "MMMA",
            (false, false),
        ),
        // Non-thinking prompt closes an empty thought channel.
        (
            gemma.clone(),
            vec![2, 52, 20, 22, 23, 21],
            vec![60],
            "A",
            (false, false),
        ),
        // Primed mid-header.
        (
            gemma.clone(),
            vec![2, 52, 20],
            vec![22, 23, 60],
            "MMR",
            (false, false),
        ),
        // Harmony analysis then final.
        (
            harmony.clone(),
            vec![30, 51, 32, 53, 33, 30, 52],
            vec![31, 34, 32, 60, 61, 33, 30, 52, 31, 35, 32, 62],
            "MMMRRMMMMMMA",
            (false, false),
        ),
        // Malformed: message before any channel.
        (
            harmony.clone(),
            vec![],
            vec![30, 52, 32, 60],
            "MMMA",
            (false, false),
        ),
        // Channel twice keeps the first name.
        (
            harmony.clone(),
            vec![],
            vec![31, 34, 31, 35, 32, 60],
            "MMMMMR",
            (false, false),
        ),
        // Inkling thinking then text.
        (
            inkling.clone(),
            vec![],
            vec![40, 41, 60, 46, 40, 42, 62, 46],
            "MMRMMMAM",
            (false, false),
        ),
        // Tool JSON is answer through its end marker.
        (
            inkling.clone(),
            vec![],
            vec![40, 43, 60, 61, 46, 62],
            "MAAAAA",
            (false, false),
        ),
        // Bare content markers outside a header; turn start resets.
        (
            inkling.clone(),
            vec![41],
            vec![60, 43, 61, 41, 62, 46, 63, 3, 64],
            "RAAMRMAMA",
            (true, false),
        ),
        // Oversized recipient gives up after 16 tokens.
        (
            inkling.clone(),
            vec![],
            inkling_long,
            &inkling_long_want,
            (false, false),
        ),
        // Glimmer: self is reasoning, user is answer; think markers ignored.
        (
            glimmer.clone(),
            vec![80, 50, 81, 52, 83, 80, 90],
            vec![91, 81, 60, 10, 82, 80, 90, 92, 81, 62, 83],
            "MMRRMMMMMAM",
            (false, true),
        ),
        // Unknown recipient (tool call) and oversized header are hidden.
        (
            glimmer.clone(),
            vec![],
            vec![80, 90, 94, 81, 60],
            "MMMMM",
            (false, false),
        ),
        (
            glimmer.clone(),
            vec![],
            vec![80, 90, 91, 95, 81, 60],
            "MMMMMM",
            (false, false),
        ),
        // Commentary is visible; raw completion is answer.
        (
            glimmer.clone(),
            vec![80, 90, 93, 81],
            vec![60, 83, 61],
            "AMM",
            (false, false),
        ),
        (glimmer.clone(), vec![], vec![60], "A", (false, false)),
        // No markers: everything is answer.
        (
            bare,
            vec![1, 2],
            vec![50, 10, 20, 30],
            "AAAA",
            (false, false),
        ),
    ];
    cases
        .into_iter()
        .map(|(spec, prompt, generated, want, primed)| {
            (spec, prompt, generated, want.to_string(), primed)
        })
        .collect()
}

/// One full pass: literal cases plus `scenarios` seeded scenarios per regime.
fn pass(seed: u64, scenarios: usize) -> (Tally, usize) {
    let mut tally = Tally::default();
    for (i, (spec, prompt, generated, want, primed)) in literal_cases().into_iter().enumerate() {
        let mut probe = Tally::default();
        let got = run(&spec, &prompt, &generated, None, &mut probe);
        assert_eq!(got, want, "literal case {i}: routes");
        let mut s = ReasoningSplitter::from_markers(
            spec.markers(),
            spec.glimmer
                .clone()
                .map(|g| Glimmer::new(g.start, g.message, g.eom, g.eot, g.recipients)),
        );
        s.prime(&prompt);
        assert_eq!(
            (s.in_reasoning(), s.awaiting_recipient()),
            primed,
            "literal case {i}: state after prime"
        );
        tally.bytes += probe.bytes;
        tally.tokens += probe.tokens;
        tally.fingerprint ^= probe.fingerprint.rotate_left(i as u32);
    }
    let literal_bytes = tally.bytes;
    let mut rng = SplitMix64(seed);
    for regime in 0..8 {
        for _ in 0..scenarios {
            let (spec, prompt, generated) = scenario(&mut rng, regime);
            let clone_at =
                (rng.chance(15) && !generated.is_empty()).then(|| rng.below(generated.len()));
            run(&spec, &prompt, &generated, clone_at, &mut tally);
        }
    }
    (tally, literal_bytes)
}

fn main() {
    // Two consecutive independent passes; the shared literal cases must cost
    // the same both times (no state may carry across splitters).
    let (first, literal_a) = pass(0x5eed_cafe_f00d_0001, 160);
    let (second, literal_b) = pass(0x9d2c_5680_1b5f_0a37, 160);
    assert_eq!(
        literal_a, literal_b,
        "literal-case heap bytes differ between passes"
    );
    assert_ne!(
        first.fingerprint, second.fingerprint,
        "passes were not independent"
    );
    // Replaying a seed must reproduce it exactly.
    let (replay, _) = pass(0x5eed_cafe_f00d_0001, 160);
    assert_eq!(replay, first, "replayed pass differs");
    eprintln!(
        "routed {} tokens; fingerprints {:016x} {:016x}",
        first.tokens + second.tokens,
        first.fingerprint,
        second.fingerprint
    );
    println!("{}", first.bytes + second.bytes);
}
