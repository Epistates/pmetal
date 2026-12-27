//! Count requested heap bytes while the streaming tool-call scanner cuts
//! replies in all seven tool formats into text and call blocks, fed at 1, 2,
//! 3, 7, 19, and random 1..=19 byte (UTF-8 snapped) chunks, and check every
//! push against an independent whole-string reference scanner.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-serve/src/tool_stream.rs"]
mod tool_stream;
use tool_stream::{Segment, ToolFormat, ToolScanner};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);
static SCORE: AtomicUsize = AtomicUsize::new(0);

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

/// Run `f`, adding the heap bytes it requests to the score.
fn measured<R>(f: impl FnOnce() -> R) -> R {
    let before = BYTES.load(Relaxed);
    let result = f();
    SCORE.fetch_add(BYTES.load(Relaxed) - before, Relaxed);
    result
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

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.below(items.len())]
    }
}

const FORMATS: [ToolFormat; 7] = [
    ToolFormat::Hermes,
    ToolFormat::QwenXml,
    ToolFormat::Llama3,
    ToolFormat::Mistral,
    ToolFormat::Gemma4,
    ToolFormat::Harmony,
    ToolFormat::Inkling2,
];

/// The probe's own marker table: (start, end, whole reply may be bare JSON).
fn markers(format: ToolFormat) -> (&'static str, Option<&'static str>, bool) {
    match format {
        ToolFormat::Hermes | ToolFormat::QwenXml => ("<tool_call>", Some("</tool_call>"), false),
        ToolFormat::Llama3 => ("<|python_tag|>", None, true),
        ToolFormat::Mistral => ("[TOOL_CALLS]", None, false),
        ToolFormat::Gemma4 => ("<|tool_call>", Some("<tool_call|>"), false),
        ToolFormat::Harmony => (
            "<|channel|>commentary to=functions.",
            Some("<|call|>"),
            false,
        ),
        ToolFormat::Inkling2 => (
            "<|content_invoke_tool_json|>",
            Some("<|end_message|>"),
            false,
        ),
    }
}

const TEXT: u8 = 0;
const BLOCK: u8 = 1;
const BARE: u8 = 2;

type Expected = Vec<(u8, String)>;

fn push_seg(out: &mut Expected, kind: u8, text: &str) {
    if kind == TEXT {
        if text.is_empty() {
            return;
        }
        if let Some((TEXT, last)) = out.last_mut() {
            last.push_str(text);
            return;
        }
    }
    out.push((kind, text.to_owned()));
}

/// Byte offset of the first `needle` in `hay` at or after `from`.
fn find_from(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.len() > hay.len() {
        return None;
    }
    (from..=hay.len() - needle.len()).find(|&i| &hay[i..i + needle.len()] == needle)
}

/// Independent whole-string reference: the segments (adjacent text merged)
/// a scanner must have produced once it has seen exactly `input`, before
/// (`last == false`) or at the end of the reply.
fn oracle(format: ToolFormat, input: &str, last: bool, bare_open: bool) -> Expected {
    let (start, end, bare) = markers(format);
    let mut out = Expected::new();
    if bare && bare_open {
        match input.chars().find(|c| !c.is_whitespace()) {
            None => return out,
            Some('{' | '[') => {
                if last {
                    out.push((BARE, input.to_owned()));
                }
                return out;
            }
            Some(_) => {}
        }
    }
    let hay = input.as_bytes();
    let mut pos = 0usize;
    loop {
        let Some(at) = find_from(hay, start.as_bytes(), pos) else {
            let rest = &hay[pos..];
            let mut keep = 0;
            if !last {
                for k in (1..start.len().min(rest.len() + 1)).rev() {
                    if rest.ends_with(&start.as_bytes()[..k]) {
                        keep = k;
                        break;
                    }
                }
            }
            push_seg(&mut out, TEXT, &input[pos..input.len() - keep]);
            return out;
        };
        push_seg(&mut out, TEXT, &input[pos..at]);
        let body = at + start.len();
        match end.and_then(|e| find_from(hay, e.as_bytes(), body).map(|x| (x, e.len()))) {
            Some((close, len)) => {
                push_seg(&mut out, BLOCK, &input[body..close]);
                pos = close + len;
            }
            None => {
                if last {
                    push_seg(&mut out, BLOCK, &input[body..]);
                }
                return out;
            }
        }
    }
}

fn oracle_detect(source: &str) -> Option<ToolFormat> {
    let has = |s: &str| source.contains(s);
    let table: [(bool, ToolFormat); 7] = [
        (has("<|tool_call>"), ToolFormat::Gemma4),
        (has("<|content_invoke_tool_json|>"), ToolFormat::Inkling2),
        (has("<|channel|>") && has("functions."), ToolFormat::Harmony),
        (has("[TOOL_CALLS]"), ToolFormat::Mistral),
        (has("<|python_tag|>"), ToolFormat::Llama3),
        (has("<tool_call>") && has("<function="), ToolFormat::QwenXml),
        (has("<tool_call>"), ToolFormat::Hermes),
    ];
    table.iter().find(|(hit, _)| *hit).map(|(_, f)| *f)
}

/// Records segments into storage reserved before measurement, so recording
/// never touches the heap while the scanner is being measured.
struct Recorder {
    arena: String,
    segs: Vec<(u8, usize, usize)>,
}

impl Recorder {
    fn for_input(input: &str) -> Self {
        Self {
            arena: String::with_capacity(input.len() + 1),
            segs: Vec::with_capacity(input.len() + 4),
        }
    }

    fn record(&mut self, segment: Segment<'_>) {
        let (kind, text) = match black_box(segment) {
            Segment::Text(t) => (TEXT, t),
            Segment::Block(t) => (BLOCK, t),
            Segment::Bare(t) => (BARE, t),
        };
        if kind == TEXT && text.is_empty() {
            return;
        }
        assert!(
            self.arena.len() + text.len() <= self.arena.capacity(),
            "scanner emitted more text than it was given"
        );
        let from = self.arena.len();
        self.arena.push_str(text);
        if kind == TEXT {
            if let Some(last) = self.segs.last_mut() {
                if last.0 == TEXT {
                    last.2 = self.arena.len();
                    return;
                }
            }
        }
        assert!(self.segs.len() < self.segs.capacity(), "too many segments");
        self.segs.push((kind, from, self.arena.len()));
    }

    fn snapshot(&self) -> Expected {
        self.segs
            .iter()
            .map(|&(k, a, b)| (k, self.arena[a..b].to_owned()))
            .collect()
    }
}

/// Split `input` into UTF-8 chunks of `fixed` bytes (or random 1..=19).
fn chunks<'a>(input: &'a str, fixed: Option<usize>, rng: &mut SplitMix64) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < input.len() {
        let want = fixed.unwrap_or_else(|| 1 + rng.below(19));
        let mut end = (pos + want).min(input.len());
        while !input.is_char_boundary(end) {
            end += 1;
        }
        out.push(&input[pos..end]);
        pos = end;
    }
    out
}

const PROSE: &[&str] = &[
    "Let me check that. ",
    "héllo wörld ",
    "日本語のテキスト ",
    "emoji 🚀🔧 ok ",
    "a < b and c > d ",
    "x [y] z ",
    "pipe | bar ",
    "\n",
    "  ",
    "\t",
    "{not json} ",
    "[1, 2] ",
    "call: f ",
    "functions.x ",
    "Ω≈ç√ ",
];

const BODIES: &[&str] = &[
    "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"SF\"}}",
    "\n{\"name\":\"f\",\"arguments\":{\"q\":\"x < y 日本\"}}\n",
    "<function=book>\n<parameter=city>\nParis\n</parameter>\n</function>",
    "call:web.search{query:<|\"|>qwen 🚀<|\"|>,limit:5}",
    "get_weather <|constrain|>json<|message|>{\"city\":\"Zürich\"}",
    "f[ARGS]{\"a\": [1, 2, {\"b\": \"]\"}]}",
    "",
    "   ",
    "not a call at all",
    "{\"name\": \"g\", \"args\": {\"s\": \"<tool\"}}",
];

/// A proper prefix of `marker`, then a byte that cannot continue it.
fn false_start(marker: &str, rng: &mut SplitMix64) -> String {
    let n = 1 + rng.below(marker.len() - 1);
    format!("{}~", &marker[..n])
}

fn generate(format: ToolFormat, regime: usize, rng: &mut SplitMix64) -> String {
    let (start, end, _) = markers(format);
    let close = end.unwrap_or("");
    let mut s = String::new();
    let prose = |s: &mut String, rng: &mut SplitMix64, lo: usize, span: usize| {
        let n = lo + rng.below(span);
        for _ in 0..n {
            s.push_str(rng.pick(PROSE));
        }
    };
    match regime {
        // Plain prose, Unicode-heavy.
        0 => prose(&mut s, rng, 6, 10),
        // Dense false-start markers, stray end markers, and their prefixes.
        1 => {
            for _ in 0..8 + rng.below(8) {
                match rng.below(4) {
                    0 => s.push_str(&false_start(start, rng)),
                    1 if !close.is_empty() => s.push_str(close),
                    2 if close.len() > 1 => s.push_str(&false_start(close, rng)),
                    _ => prose(&mut s, rng, 1, 1),
                }
            }
        }
        // Calls between text (an end-less format's call runs to the end).
        2 => {
            for _ in 0..2 + rng.below(3) {
                prose(&mut s, rng, 1, 3);
                s.push_str(start);
                s.push_str(rng.pick(BODIES));
                s.push_str(close);
            }
            prose(&mut s, rng, 0, 3);
        }
        // Back-to-back calls, whitespace between, nested start in a body.
        3 => {
            for i in 0..3 + rng.below(3) {
                if i > 0 && rng.below(2) == 0 {
                    s.push_str(rng.pick(&["\n", " ", "\n\n", ""]));
                }
                s.push_str(start);
                if rng.below(3) == 0 {
                    s.push_str(start);
                }
                s.push_str(rng.pick(BODIES));
                s.push_str(close);
            }
        }
        // Unterminated block at the end, possibly with a partial end marker.
        4 => {
            prose(&mut s, rng, 1, 4);
            s.push_str(start);
            s.push_str(rng.pick(BODIES));
            if close.len() > 1 && rng.below(2) == 0 {
                s.push_str(&close[..1 + rng.below(close.len() - 1)]);
            }
        }
        // A partial start marker at the very end of the reply.
        5 => {
            prose(&mut s, rng, 2, 6);
            s.push_str(&start[..1 + rng.below(start.len() - 1)]);
        }
        // Leading whitespace then JSON (a bare call for Llama 3), then more.
        6 => {
            s.push_str(rng.pick(&["", " ", "\n  ", "\t\n"]));
            s.push_str(rng.pick(&[
                "{\"name\": \"f\", \"parameters\": {\"a\": \"日本\"}}",
                "[{\"name\": \"g\", \"parameters\": {}}]",
                "{\"answer\": 42",
            ]));
            if rng.below(2) == 0 {
                s.push_str(start);
                s.push_str(rng.pick(BODIES));
                s.push_str(close);
            }
            prose(&mut s, rng, 0, 3);
        }
        // Empty or whitespace-only.
        _ => {
            for _ in 0..rng.below(4) {
                s.push_str(rng.pick(&[" ", "\n", "\t", "  \n"]));
            }
        }
    }
    s
}

const REGIMES: usize = 8;
const MODES: [Option<usize>; 6] = [Some(1), Some(2), Some(3), Some(7), Some(19), None];

/// Stream one reply through a fresh scanner, checking every push.
fn run_one(
    format: ToolFormat,
    input: &str,
    mode: Option<usize>,
    started: bool,
    rng: &mut SplitMix64,
) {
    let pieces = chunks(input, mode, rng);
    let bare_open = !started;
    let mut rec = Recorder::for_input(input);
    let live = LIVE.load(Relaxed);
    let mut scanner = measured(|| black_box(ToolScanner::new(black_box(format))));
    if started {
        measured(|| scanner.mark_started());
    }
    let mut seen = 0;
    for &piece in &pieces {
        measured(|| scanner.push(black_box(piece), |seg| rec.record(seg)));
        seen += piece.len();
        let want = oracle(format, &input[..seen], false, bare_open);
        assert_eq!(
            rec.snapshot(),
            want,
            "{format:?} mode {mode:?} after {seen} bytes of {input:?}"
        );
    }
    measured(|| scanner.finish(|seg| rec.record(seg)));
    assert_eq!(
        rec.snapshot(),
        oracle(format, input, true, bare_open),
        "{format:?} mode {mode:?} at the end of {input:?}"
    );
    measured(|| drop(black_box(scanner)));
    assert_eq!(LIVE.load(Relaxed), live, "{format:?}: scanner leaked heap");
}

/// Two scanners fed alternately must not see each other's text.
fn run_pair(a: (ToolFormat, &str), b: (ToolFormat, &str), rng: &mut SplitMix64) {
    let pa = chunks(a.1, None, rng);
    let pb = chunks(b.1, Some(1 + rng.below(7)), rng);
    let mut ra = Recorder::for_input(a.1);
    let mut rb = Recorder::for_input(b.1);
    let live = LIVE.load(Relaxed);
    let mut sa = measured(|| ToolScanner::new(a.0));
    let mut sb = measured(|| ToolScanner::new(b.0));
    let (mut ia, mut ib, mut na, mut nb) = (0, 0, 0, 0);
    while ia < pa.len() || ib < pb.len() {
        if ia < pa.len() {
            measured(|| sa.push(black_box(pa[ia]), |seg| ra.record(seg)));
            na += pa[ia].len();
            ia += 1;
            assert_eq!(
                ra.snapshot(),
                oracle(a.0, &a.1[..na], false, true),
                "pair A"
            );
        }
        if ib < pb.len() {
            measured(|| sb.push(black_box(pb[ib]), |seg| rb.record(seg)));
            nb += pb[ib].len();
            ib += 1;
            assert_eq!(
                rb.snapshot(),
                oracle(b.0, &b.1[..nb], false, true),
                "pair B"
            );
        }
    }
    measured(|| sb.finish(|seg| rb.record(seg)));
    measured(|| sa.finish(|seg| ra.record(seg)));
    assert_eq!(ra.snapshot(), oracle(a.0, a.1, true, true), "pair A end");
    assert_eq!(rb.snapshot(), oracle(b.0, b.1, true, true), "pair B end");
    measured(|| drop(black_box((sa, sb))));
    assert_eq!(LIVE.load(Relaxed), live, "paired scanners leaked heap");
}

fn handcrafted(format: ToolFormat) -> Vec<String> {
    let (start, end, _) = markers(format);
    let close = end.unwrap_or("");
    let call = format!("{start}{{\"name\": \"f\", \"arguments\": {{}}}}{close}");
    vec![
        String::new(),
        "plain text, no markers at all".into(),
        call.clone(),
        format!("Sure. {call}\n{call}\n"),
        format!("{call}{call}{call}"),
        format!("before {start}"),
        format!("{}", &start[..start.len() - 1]),
        format!("{}{}", &start[..start.len() - 1], &start[..start.len() - 1]),
        format!("héllo 🚀 {start}日本{close} wörld"),
        format!("  {{\"name\": \"f\", \"parameters\": {{}}}}  "),
        format!("{start}{start}nested{close}tail"),
    ]
}

fn pass(seed: u64) -> usize {
    let before = SCORE.load(Relaxed);
    let mut rng = SplitMix64(seed);
    for &format in &FORMATS {
        let (start, end, bare) = markers(format);
        assert_eq!(format.start(), start, "{format:?} start marker");
        assert_eq!(format.end(), end, "{format:?} end marker");
        assert_eq!(format.bare_json(), bare, "{format:?} bare JSON");
    }
    let fragments = [
        "<|tool_call>",
        "<|content_invoke_tool_json|>",
        "<|channel|>",
        "functions.",
        "[TOOL_CALLS]",
        "<|python_tag|>",
        "<tool_call>",
        "<function=",
        "{% for m in messages %}",
        "<|tool_cal",
        "日本 ",
    ];
    for _ in 0..200 {
        let mut source = String::new();
        for _ in 0..rng.below(5) {
            source.push_str(fragments[rng.below(fragments.len())]);
        }
        let got = measured(|| ToolFormat::detect_source(black_box(&source)));
        assert_eq!(got, oracle_detect(&source), "detect_source({source:?})");
    }
    let mut corpus: Vec<(ToolFormat, String)> = Vec::new();
    for &format in &FORMATS {
        for text in handcrafted(format) {
            corpus.push((format, text));
        }
        for regime in 0..REGIMES {
            for _ in 0..3 {
                corpus.push((format, generate(format, regime, &mut rng)));
            }
        }
    }
    for (i, (format, input)) in corpus.iter().enumerate() {
        for mode in MODES {
            run_one(*format, input, mode, false, &mut rng);
        }
        if format.bare_json() && i % 2 == 0 {
            run_one(*format, input, None, true, &mut rng);
        }
    }
    for i in 0..corpus.len() {
        let j = (i * 7 + 3) % corpus.len();
        let a = (corpus[i].0, corpus[i].1.as_str());
        let b = (corpus[j].0, corpus[j].1.as_str());
        run_pair(a, b, &mut rng);
    }
    SCORE.load(Relaxed) - before
}

fn main() {
    let first = pass(0x5eed_7001_57ea_0001);
    let second = pass(0x5eed_7001_57ea_0001);
    assert_eq!(
        first, second,
        "second identical pass requested different heap"
    );
    assert!(first > 0, "the probe measured nothing");
    println!("{{\"score\":{}}}", first + second);
}
