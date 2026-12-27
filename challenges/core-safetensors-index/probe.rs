//! Requested heap bytes for the safetensors shard-index reader, writer and
//! shard path rule (`crates/pmetal-core/src/safetensors_index.rs`).
//!
//! The index source is included unmodified. `serde_json` and `thiserror` are
//! hermetic std-only shims built by `check.py` (see the README); the oracle
//! below shares no code with the target or the shims.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::error::Error as _;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};
use std::time::{SystemTime, UNIX_EPOCH};

#[deny(unsafe_code)]
#[allow(dead_code)]
#[path = "../../crates/pmetal-core/src/safetensors_index.rs"]
mod safetensors_index;

use safetensors_index::{INDEX_FILE, IndexError, ShardIndex, dtype_bits, is_safe_relative_path};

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
// Deterministic PRNG
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }

    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.next() % den < num
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

// ---------------------------------------------------------------------------
// Independent JSON model and text oracle
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum J {
    Null,
    Bool(bool),
    UInt(u64),
    NegInt(i64),
    Str(String),
    Arr(Vec<J>),
    /// Keys unique and sorted by byte order.
    Obj(Vec<(String, J)>),
}

fn sorted_obj(mut pairs: Vec<(String, J)>) -> Vec<(String, J)> {
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    pairs.dedup_by(|a, b| a.0 == b.0);
    pairs
}

fn oracle_escape(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The pretty text `transformers` (and serde_json) write: two-space indent,
/// `"key": value`, empty containers as `{}` / `[]`.
fn oracle_pretty(j: &J, depth: usize, out: &mut String) {
    let pad = |n: usize| "  ".repeat(n);
    match j {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::UInt(n) => out.push_str(&n.to_string()),
        J::NegInt(n) => out.push_str(&n.to_string()),
        J::Str(s) => oracle_escape(s, out),
        J::Arr(items) if items.is_empty() => out.push_str("[]"),
        J::Arr(items) => {
            out.push_str("[\n");
            for (i, item) in items.iter().enumerate() {
                out.push_str(&pad(depth + 1));
                oracle_pretty(item, depth + 1, out);
                out.push_str(if i + 1 < items.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(depth));
            out.push(']');
        }
        J::Obj(pairs) if pairs.is_empty() => out.push_str("{}"),
        J::Obj(pairs) => {
            out.push_str("{\n");
            for (i, (key, value)) in pairs.iter().enumerate() {
                out.push_str(&pad(depth + 1));
                oracle_escape(key, out);
                out.push_str(": ");
                oracle_pretty(value, depth + 1, out);
                out.push_str(if i + 1 < pairs.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(depth));
            out.push('}');
        }
    }
}

fn ws(rng: &mut Rng, messy: bool, out: &mut String) {
    if messy && rng.chance(1, 3) {
        for _ in 0..rng.range(1, 3) {
            out.push(*rng.pick(&[' ', '\t', '\n', '\r']));
        }
    }
}

fn hex_escape(code: u32, rng: &mut Rng, out: &mut String) {
    if rng.chance(1, 2) {
        out.push_str(&format!("\\u{code:04x}"));
    } else {
        out.push_str(&format!("\\u{code:04X}"));
    }
}

/// A JSON string for `s`; when `messy`, spelled with randomly chosen
/// equivalent escapes (`\/`, `\u00e9`, surrogate pairs, ...).
fn emit_str(s: &str, messy: bool, rng: &mut Rng, out: &mut String) {
    if !messy {
        oracle_escape(s, out);
        return;
    }
    out.push('"');
    for c in s.chars() {
        let cp = c as u32;
        match c {
            '"' if rng.chance(1, 2) => out.push_str("\\\""),
            '"' => hex_escape(cp, rng, out),
            '\\' if rng.chance(1, 2) => out.push_str("\\\\"),
            '\\' => hex_escape(cp, rng, out),
            '/' if rng.chance(1, 2) => out.push_str("\\/"),
            '\n' if rng.chance(1, 2) => out.push_str("\\n"),
            '\r' if rng.chance(1, 2) => out.push_str("\\r"),
            '\t' if rng.chance(1, 2) => out.push_str("\\t"),
            '\u{8}' if rng.chance(1, 2) => out.push_str("\\b"),
            '\u{c}' if rng.chance(1, 2) => out.push_str("\\f"),
            _ if cp < 0x20 => hex_escape(cp, rng, out),
            c if cp > 0xffff => {
                if rng.chance(1, 2) {
                    let v = cp - 0x10000;
                    hex_escape(0xd800 + (v >> 10), rng, out);
                    hex_escape(0xdc00 + (v & 0x3ff), rng, out);
                } else {
                    out.push(c);
                }
            }
            c if cp > 0x7e => {
                if rng.chance(1, 2) {
                    hex_escape(cp, rng, out);
                } else {
                    out.push(c);
                }
            }
            c => {
                if rng.chance(1, 12) {
                    hex_escape(cp, rng, out);
                } else {
                    out.push(c);
                }
            }
        }
    }
    out.push('"');
}

fn emit(j: &J, messy: bool, rng: &mut Rng, out: &mut String) {
    match j {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::UInt(n) => out.push_str(&n.to_string()),
        J::NegInt(n) => out.push_str(&n.to_string()),
        J::Str(s) => emit_str(s, messy, rng, out),
        J::Arr(items) => {
            out.push('[');
            ws(rng, messy, out);
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    ws(rng, messy, out);
                }
                emit(item, messy, rng, out);
                ws(rng, messy, out);
            }
            out.push(']');
        }
        J::Obj(pairs) => {
            out.push('{');
            ws(rng, messy, out);
            for (i, (key, value)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    ws(rng, messy, out);
                }
                emit_str(key, messy, rng, out);
                ws(rng, messy, out);
                out.push(':');
                ws(rng, messy, out);
                emit(value, messy, rng, out);
                ws(rng, messy, out);
            }
            out.push('}');
        }
    }
}

/// The `weight_map` object: entries in the given (sorted) order, or shuffled
/// with stale duplicate keys that the real entry that follows must override.
fn emit_entries(entries: &[(String, J)], messy: bool, rng: &mut Rng, out: &mut String) {
    let mut order: Vec<usize> = (0..entries.len()).collect();
    if messy {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
    }
    out.push('{');
    ws(rng, messy, out);
    for (n, &i) in order.iter().enumerate() {
        if n > 0 {
            out.push(',');
            ws(rng, messy, out);
        }
        let (key, value) = &entries[i];
        if messy && rng.chance(1, 12) {
            emit_str(key, messy, rng, out);
            ws(rng, messy, out);
            out.push(':');
            ws(rng, messy, out);
            emit_str("../stale/duplicate", messy, rng, out);
            out.push(',');
            ws(rng, messy, out);
        }
        emit_str(key, messy, rng, out);
        ws(rng, messy, out);
        out.push(':');
        ws(rng, messy, out);
        emit(value, messy, rng, out);
        ws(rng, messy, out);
    }
    out.push('}');
}

#[derive(Clone, Copy, PartialEq)]
enum Style {
    Compact,
    Pretty,
    Messy,
}

/// The whole index document. `top` holds the top-level keys sorted by key;
/// the `weight_map` entry must be a `J::Obj`.
fn emit_doc(top: Vec<(String, J)>, style: Style, rng: &mut Rng) -> Vec<u8> {
    let mut out = String::new();
    match style {
        Style::Pretty => oracle_pretty(&J::Obj(top), 0, &mut out),
        Style::Compact | Style::Messy => {
            let messy = style == Style::Messy;
            let mut order: Vec<usize> = (0..top.len()).collect();
            if messy {
                for i in (1..order.len()).rev() {
                    order.swap(i, rng.below(i + 1));
                }
            }
            ws(rng, messy, &mut out);
            out.push('{');
            ws(rng, messy, &mut out);
            for (n, &i) in order.iter().enumerate() {
                if n > 0 {
                    out.push(',');
                    ws(rng, messy, &mut out);
                }
                let (key, value) = &top[i];
                emit_str(key, messy, rng, &mut out);
                ws(rng, messy, &mut out);
                out.push(':');
                ws(rng, messy, &mut out);
                match value {
                    J::Obj(entries) if key == "weight_map" => {
                        emit_entries(entries, messy, rng, &mut out)
                    }
                    other => emit(other, messy, rng, &mut out),
                }
                ws(rng, messy, &mut out);
            }
            out.push('}');
            ws(rng, messy, &mut out);
        }
    }
    out.into_bytes()
}

fn obj_matches(map: &serde_json::Map<String, serde_json::Value>, pairs: &[(String, J)]) -> bool {
    map.len() == pairs.len()
        && map
            .iter()
            .zip(pairs)
            .all(|((k, v), (pk, pj))| k == pk && value_matches(v, pj))
}

fn value_matches(v: &serde_json::Value, j: &J) -> bool {
    use serde_json::Value as V;
    match (v, j) {
        (V::Null, J::Null) => true,
        (V::Bool(a), J::Bool(b)) => a == b,
        (V::Number(n), J::UInt(u)) => n.as_u64() == Some(*u),
        (V::Number(n), J::NegInt(i)) => n.as_i64() == Some(*i) && n.as_u64().is_none(),
        (V::String(a), J::Str(b)) => a == b,
        (V::Array(a), J::Arr(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| value_matches(x, y))
        }
        (V::Object(m), J::Obj(p)) => obj_matches(m, p),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Independent path-rule oracle
// ---------------------------------------------------------------------------

/// Relative, `/`-separated, no empty, `.` or `..` component, no backslash or
/// NUL. Written as a character scan with a trailing sentinel separator.
fn oracle_safe(path: &str) -> bool {
    if path.is_empty() {
        return false;
    }
    let mut segment = String::new();
    for ch in path.chars().chain(std::iter::once('/')) {
        match ch {
            '\\' | '\0' => return false,
            '/' => {
                if segment.is_empty() || segment == "." || segment == ".." {
                    return false;
                }
                segment.clear();
            }
            c => segment.push(c),
        }
    }
    true
}

/// Hand-written truth for the traversal cases the README calls out.
const PATH_TRUTH: &[(&str, bool)] = &[
    ("model.safetensors", true),
    ("model-00001-of-00002.safetensors", true),
    ("sub/dir/w.bin", true),
    ("a", true),
    ("..a", true),
    ("a..", true),
    (".a", true),
    ("...", true),
    ("a/b..c/d", true),
    ("C:/x", true),
    ("C:", true),
    ("", false),
    (".", false),
    ("..", false),
    ("/", false),
    ("/abs", false),
    ("/etc/passwd", false),
    ("../x", false),
    ("a/..", false),
    ("a/../b", false),
    ("a/../../b", false),
    ("./a", false),
    ("a/.", false),
    ("a/./b", false),
    ("a//b", false),
    ("a/", false),
    ("//a", false),
    ("x\\y", false),
    ("..\\x", false),
    ("C:\\x", false),
    ("C:\\..\\x", false),
    ("\\\\server\\share\\f", false),
    ("a\0b", false),
    ("\0", false),
    ("a/\0", false),
    ("../../victim", false),
];

const DTYPE_TRUTH: &[(&str, Option<u64>)] = &[
    ("F64", Some(64)),
    ("I64", Some(64)),
    ("U64", Some(64)),
    ("C64", Some(64)),
    ("F32", Some(32)),
    ("I32", Some(32)),
    ("U32", Some(32)),
    ("F16", Some(16)),
    ("BF16", Some(16)),
    ("I16", Some(16)),
    ("U16", Some(16)),
    ("I8", Some(8)),
    ("U8", Some(8)),
    ("BOOL", Some(8)),
    ("F8_E4M3", Some(8)),
    ("F8_E5M2", Some(8)),
    ("F8_E8M0", Some(8)),
    ("F8_E4M3FNUZ", Some(8)),
    ("F8_E5M2FNUZ", Some(8)),
    ("F6_E2M3", Some(6)),
    ("F6_E3M2", Some(6)),
    ("F4", Some(4)),
    ("", None),
    ("bf16", None),
    ("F8", None),
    ("F4 ", None),
    ("I4", None),
    ("F8_E4M3FN", None),
    ("NOPE", None),
    ("f32", None),
];

// ---------------------------------------------------------------------------
// Case generation
// ---------------------------------------------------------------------------

const ODD: &[&str] = &[
    "\"", "\\", "\n", "\t", "\r", "\u{8}", "\u{c}", "\u{1}", "\u{1f}", "é", "日本", "😀", "/", " ",
    ":", "\u{7f}", "\u{2028}", "'", "<", "&", "\0", "\u{ffff}", "..", "ß",
];
const SEGS: &[&str] = &[
    "modèle",
    "日本語",
    "a b",
    "q\"uote",
    "C:",
    "x..y",
    ".hidden",
    "...",
    "tab\t",
    "a:b",
    "😀",
    "it's",
    "<&>",
    "dir",
];
const BLOCKS: &[&str] = &[
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "input_layernorm",
    "post_attention_layernorm",
    "mlp.shared_expert.gate_proj",
    "mlp.experts.7.up_proj",
    "self_attn.q_norm",
];

fn tensor_name(rng: &mut Rng) -> String {
    match rng.below(10) {
        0..=3 => format!(
            "model.layers.{}.self_attn.{}_proj.weight",
            rng.below(96),
            rng.pick(&["q", "k", "v", "o"])
        ),
        4..=5 => format!(
            "model.layers.{}.mlp.experts.{}.{}_proj.weight",
            rng.below(96),
            rng.below(128),
            rng.pick(&["gate", "up", "down"])
        ),
        6 => rng
            .pick(&[
                "lm_head.weight",
                "model.embed_tokens.weight",
                "model.norm.weight",
                "visual.patch_embed.proj.weight",
                "audio_tower.conv1.bias",
            ])
            .to_string(),
        _ => {
            let mut s = String::new();
            for _ in 0..rng.range(1, 24) {
                if rng.chance(1, 4) {
                    s.push_str(rng.pick(ODD));
                } else {
                    s.push(*rng.pick(b"abcXYZ019._-") as char);
                }
            }
            s
        }
    }
}

fn shard_name(rng: &mut Rng, k: usize, n: usize) -> String {
    match rng.below(8) {
        0..=4 => format!("model-{:05}-of-{:05}.safetensors", k + 1, n),
        5 => format!("shards/part-{k}.safetensors"),
        6 => format!("{}/w{k}.bin", rng.pick(SEGS)),
        _ => {
            let mut parts: Vec<&str> = (0..rng.range(1, 3)).map(|_| *rng.pick(SEGS)).collect();
            parts.push("tail.safetensors");
            parts.join("/")
        }
    }
}

/// Random path built from separator-heavy tokens; may or may not be safe.
fn token_path(rng: &mut Rng) -> String {
    const TOKENS: &[&str] = &[
        "a",
        "bb",
        ".",
        "..",
        "",
        "...",
        "C:",
        "é",
        "x y",
        "\\",
        "\0",
        "w.safetensors",
        "..x",
        "y..",
    ];
    let mut parts: Vec<&str> = Vec::new();
    for _ in 0..rng.range(1, 5) {
        parts.push(*rng.pick(TOKENS));
    }
    let mut path = parts.join("/");
    if rng.chance(1, 8) {
        path.insert(0, '/');
    }
    path
}

fn weight_map(rng: &mut Rng, n: usize, shards: usize, layered: bool) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for i in 0..n {
        if layered {
            let name = format!(
                "model.layers.{}.{}.weight",
                i / BLOCKS.len(),
                BLOCKS[i % BLOCKS.len()]
            );
            map.insert(name, shard_name(rng, i * shards / n.max(1), shards));
        } else {
            let k = rng.below(shards.max(1));
            map.insert(tensor_name(rng), shard_name(rng, k, shards));
        }
    }
    map
}

fn gen_json(rng: &mut Rng, depth: usize) -> J {
    match rng.below(if depth >= 3 { 6 } else { 8 }) {
        0 => J::Null,
        1 => J::Bool(rng.chance(1, 2)),
        2 => J::UInt(rng.next() >> rng.below(64)),
        3 => J::NegInt(if rng.chance(1, 8) {
            i64::MIN
        } else {
            -1 - (rng.next() >> (1 + rng.below(63))) as i64
        }),
        4 | 5 => J::Str(tensor_name(rng)),
        6 => J::Arr(
            (0..rng.below(5))
                .map(|_| gen_json(rng, depth + 1))
                .collect(),
        ),
        _ => J::Obj(sorted_obj(
            (0..rng.below(5))
                .map(|_| (tensor_name(rng), gen_json(rng, depth + 1)))
                .collect(),
        )),
    }
}

fn gen_metadata(rng: &mut Rng) -> Vec<(String, J)> {
    match rng.below(4) {
        0 => Vec::new(),
        1 => vec![(
            "total_size".to_owned(),
            J::UInt(rng.next() >> rng.below(40)),
        )],
        _ => {
            let mut pairs = vec![(
                "total_size".to_owned(),
                J::UInt(rng.next() >> rng.below(30)),
            )];
            if rng.chance(1, 2) {
                pairs.push(("format".to_owned(), J::Str("pt".to_owned())));
            }
            for _ in 0..rng.range(1, 6) {
                pairs.push((tensor_name(rng), gen_json(rng, 0)));
            }
            sorted_obj(pairs)
        }
    }
}

#[derive(Debug)]
enum Expect {
    /// Parses; `meta` is `None` when only the weight map is checked.
    Index {
        pairs: BTreeMap<String, String>,
        meta: Option<Vec<(String, J)>>,
    },
    Json,
    NoMap,
    NotFile(String),
    Escapes(String),
}

struct Case {
    text: Vec<u8>,
    expect: Expect,
    lookups: Vec<String>,
}

fn lookups_for(rng: &mut Rng, pairs: &BTreeMap<String, String>) -> Vec<String> {
    let mut keys = Vec::new();
    if !pairs.is_empty() {
        let stride = (pairs.len() / 4).max(1);
        keys.extend(pairs.keys().step_by(stride).take(4).cloned());
        let first = pairs.keys().next().unwrap();
        keys.push(format!("{first}.missing"));
    }
    keys.push("no.such.tensor".to_owned());
    if rng.chance(1, 2) {
        keys.push(String::new());
    }
    keys
}

fn index_case(rng: &mut Rng, pairs: BTreeMap<String, String>, style: Style) -> Case {
    let meta = gen_metadata(rng);
    let form = if style == Style::Messy {
        rng.below(4)
    } else {
        0
    };
    let mut top = vec![(
        "weight_map".to_owned(),
        J::Obj(
            pairs
                .iter()
                .map(|(k, v)| (k.clone(), J::Str(v.clone())))
                .collect(),
        ),
    )];
    match form {
        0 => top.push(("metadata".to_owned(), J::Obj(meta.clone()))),
        1 => {}
        _ => top.push((
            "metadata".to_owned(),
            rng.pick(&[
                J::Null,
                J::Arr(vec![J::UInt(1)]),
                J::Str("m".to_owned()),
                J::UInt(7),
            ])
            .clone(),
        )),
    }
    if style == Style::Messy {
        top.push(("format".to_owned(), J::Str("pt".to_owned())));
        top.push(("__extra".to_owned(), gen_json(rng, 0)));
    }
    let top = sorted_obj(top);
    let expect_meta = if form == 0 { meta } else { Vec::new() };
    let lookups = lookups_for(rng, &pairs);
    Case {
        text: emit_doc(top, style, rng),
        expect: Expect::Index {
            pairs,
            meta: Some(expect_meta),
        },
        lookups,
    }
}

enum Shard {
    Good(String),
    Bad(String),
    NonStr(J),
}

/// A document where some entries are not usable shards: the error reported
/// must be the first offender in tensor-name order.
fn mixed_case(rng: &mut Rng) -> Case {
    let mut entries: Vec<(String, Shard)> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for i in 0..rng.range(1, 12) {
        let name = tensor_name(rng);
        if !seen.insert(name.clone()) {
            continue;
        }
        let shard = match rng.below(10) {
            0..=4 => Shard::Good(shard_name(rng, i, 12)),
            5..=7 => {
                let path = token_path(rng);
                if oracle_safe(&path) {
                    Shard::Good(path)
                } else {
                    Shard::Bad(path)
                }
            }
            _ => Shard::NonStr(
                rng.pick(&[
                    J::UInt(3),
                    J::Null,
                    J::Arr(Vec::new()),
                    J::Obj(Vec::new()),
                    J::Bool(true),
                    J::NegInt(-5),
                ])
                .clone(),
            ),
        };
        entries.push((name, shard));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut expect = None;
    let mut pairs = BTreeMap::new();
    let mut json_entries = Vec::new();
    for (name, shard) in &entries {
        match shard {
            Shard::Good(s) => {
                pairs.insert(name.clone(), s.clone());
                json_entries.push((name.clone(), J::Str(s.clone())));
            }
            Shard::Bad(s) => {
                expect.get_or_insert(Expect::Escapes(s.clone()));
                json_entries.push((name.clone(), J::Str(s.clone())));
            }
            Shard::NonStr(j) => {
                expect.get_or_insert(Expect::NotFile(name.clone()));
                json_entries.push((name.clone(), j.clone()));
            }
        }
    }
    let style = *rng.pick(&[Style::Compact, Style::Pretty, Style::Messy]);
    // Stale duplicates only appear in messy text; they never change the
    // expected outcome because the real entry follows and wins.
    let top = sorted_obj(vec![
        ("weight_map".to_owned(), J::Obj(json_entries)),
        ("metadata".to_owned(), J::Obj(gen_metadata(rng))),
    ]);
    let lookups = lookups_for(rng, &pairs);
    Case {
        text: emit_doc(top, style, rng),
        expect: expect.unwrap_or(Expect::Index { pairs, meta: None }),
        lookups,
    }
}

fn literal(text: &[u8], expect: Expect) -> Case {
    Case {
        text: text.to_vec(),
        expect,
        lookups: vec!["a".to_owned(), "t".to_owned(), "missing".to_owned()],
    }
}

fn pairs_of(items: &[(&str, &str)]) -> BTreeMap<String, String> {
    items
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect()
}

fn literal_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    // Valid documents that are not what a writer produces.
    cases.push(literal(
        br#"{"weight_map":{}}"#,
        Expect::Index {
            pairs: BTreeMap::new(),
            meta: Some(Vec::new()),
        },
    ));
    cases.push(literal(
        b" \n\t{\"weight_map\" : { \"a\" : \"b\" } }\r\n ",
        Expect::Index {
            pairs: pairs_of(&[("a", "b")]),
            meta: Some(Vec::new()),
        },
    ));
    cases.push(literal(
        br#"{"metadata":{"total_size":5},"weight_map":{"a":"x"},"extra":[1,2,{"z":null}]}"#,
        Expect::Index {
            pairs: pairs_of(&[("a", "x")]),
            meta: Some(vec![("total_size".to_owned(), J::UInt(5))]),
        },
    ));
    cases.push(literal(
        br#"{"weight_map":{"a":"b","a":"c"}}"#,
        Expect::Index {
            pairs: pairs_of(&[("a", "c")]),
            meta: Some(Vec::new()),
        },
    ));
    cases.push(literal(
        br#"{"weight_map":{"a":"../x","a":"ok"}}"#,
        Expect::Index {
            pairs: pairs_of(&[("a", "ok")]),
            meta: Some(Vec::new()),
        },
    ));
    cases.push(literal(
        br#"{"weight_map":{"a\u0000b":"s","\ud83d\ude00":"t","caf\u00e9":"u\/v"}}"#,
        Expect::Index {
            pairs: pairs_of(&[("a\0b", "s"), ("😀", "t"), ("café", "u/v")]),
            meta: Some(Vec::new()),
        },
    ));
    // Numbers in every JSON spelling; only the weight map is compared exactly.
    cases.push(literal(
        br#"{"metadata":{"a":1.5e-3,"b":-0,"c":1E5,"d":18446744073709551616,"e":-9223372036854775809,"f":0.0},"weight_map":{"t":"s"}}"#,
        Expect::Index {
            pairs: pairs_of(&[("t", "s")]),
            meta: None,
        },
    ));
    for form in [
        r#"{"metadata":null,"weight_map":{}}"#,
        r#"{"metadata":[1],"weight_map":{}}"#,
        r#"{"metadata":"s","weight_map":{}}"#,
        r#"{"weight_map":{},"metadata":3}"#,
    ] {
        cases.push(literal(
            form.as_bytes(),
            Expect::Index {
                pairs: BTreeMap::new(),
                meta: Some(Vec::new()),
            },
        ));
    }
    // Not an index.
    for text in [
        "{}",
        "[]",
        "3",
        "null",
        "\"x\"",
        "true",
        r#"{"metadata":{}}"#,
        r#"{"weight_map":null}"#,
        r#"{"weight_map":[]}"#,
        r#"{"weight_map":"s"}"#,
        r#"{"weight_map":3}"#,
        r#"[{"weight_map":{}}]"#,
        r#"{"WEIGHT_MAP":{}}"#,
    ] {
        cases.push(literal(text.as_bytes(), Expect::NoMap));
    }
    for (text, name) in [
        (r#"{"weight_map":{"t":3}}"#, "t"),
        (r#"{"weight_map":{"t":null}}"#, "t"),
        (r#"{"weight_map":{"t":[]}}"#, "t"),
        (r#"{"weight_map":{"t":{}}}"#, "t"),
        (r#"{"weight_map":{"t":true}}"#, "t"),
        (r#"{"weight_map":{"a":"ok","b":["x"]}}"#, "b"),
        (r#"{"weight_map":{"b":"../x","a":5}}"#, "a"),
    ] {
        cases.push(literal(text.as_bytes(), Expect::NotFile(name.to_owned())));
    }
    for (shard_json, shard) in [
        (r#""..""#, ".."),
        (r#""../x""#, "../x"),
        (r#""a/../b""#, "a/../b"),
        (r#""/abs""#, "/abs"),
        (r#""/etc/passwd""#, "/etc/passwd"),
        (r#""a//b""#, "a//b"),
        (r#""""#, ""),
        (r#"".""#, "."),
        (r#""./a""#, "./a"),
        (r#""a/""#, "a/"),
        (r#""x\\y""#, "x\\y"),
        (r#""C:\\evil\\w.safetensors""#, "C:\\evil\\w.safetensors"),
        (r#""a\u0000b""#, "a\0b"),
        (r#""\u0000""#, "\0"),
        (r#""ok/..\/..\/x""#, "ok/../../x"),
    ] {
        let text = format!(r#"{{"weight_map":{{"t":{shard_json}}}}}"#);
        cases.push(literal(text.as_bytes(), Expect::Escapes(shard.to_owned())));
    }
    // Malformed JSON.
    let mut invalid: Vec<Vec<u8>> = [
        "",
        " ",
        "{",
        "}",
        "{}x",
        "{} {}",
        "nul",
        "NaN",
        "{'weight_map':{}}",
        r#"{"weight_map":{"a":"b",}}"#,
        r#"{"weight_map":{"a":"b"},}"#,
        r#"{"weight_map":{"a" "b"}}"#,
        r#"{"weight_map":{a:"b"}}"#,
        r#"{"weight_map":{"a":"b\x"}}"#,
        r#"{"weight_map":{"a":"\ud800"}}"#,
        r#"{"weight_map":{"a":"\udc00"}}"#,
        r#"{"weight_map":{"a":"\ud800\u0041"}}"#,
        r#"{"weight_map":{"a":"\u12"}}"#,
        "{\"weight_map\":{\"a\":\"tab\there\"}}",
        "{\"weight_map\":{\"a\u{1}\":\"x\"}}",
        r#"{"weight_map":{"a":01}}"#,
        r#"{"weight_map":{"a":1.}}"#,
        r#"{"weight_map":{"a":-}}"#,
        r#"{"weight_map":{"a":+1}}"#,
        r#"{"weight_map":{"a":.5}}"#,
        r#"{"weight_map":{"a":1e}}"#,
        r#"{"weight_map":{"a":1e400}}"#,
        r#"{"weight_map":{"a":[1,]}}"#,
        r#"{"weight_map":{"a":[1 2]}}"#,
        r#"{"weight_map":{"a":tru}}"#,
        r#"{"weight_map":{"a":"unterminated}}"#,
        r#"{"weight_map":{"a":"b"}}}"#,
        r#"{"weight_map":{"a":"b"}"#,
        r#"{"weight_map":{"a":"b"},"#,
        r#"{"weight_map" {"a":"b"}}"#,
        r#"{"weight_map":,"a":"b"}"#,
        r#"{,"weight_map":{}}"#,
        r#"{"weight_map":{"a":"b"} "metadata":{}}"#,
    ]
    .iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    invalid.push(b"{\"weight_map\":{\"a\":\"\xff\xfe\"}}".to_vec());
    invalid.push(b"{\"weight_map\":{\"a\xc3\":\"x\"}}".to_vec());
    invalid.push(b"\xef\xbb\xbf{\"weight_map\":{}}".to_vec());
    invalid.push(b"{\"weight_map\":{}}\0".to_vec());
    invalid.push(b"\0".to_vec());
    let mut deep = String::new();
    for _ in 0..300 {
        deep.push_str("{\"a\":");
    }
    deep.push('1');
    for _ in 0..300 {
        deep.push('}');
    }
    invalid.push(deep.into_bytes());
    invalid.push(
        format!(
            "{{\"weight_map\":{{}},\"x\":{}{}}}",
            "[".repeat(300),
            "]".repeat(300)
        )
        .into_bytes(),
    );
    for text in invalid {
        cases.push(literal(&text, Expect::Json));
    }
    cases
}

fn build_cases(rng: &mut Rng, round: u64) -> Vec<Case> {
    let mut cases = literal_cases();
    // Every strict prefix of a compact document is invalid JSON.
    let small = weight_map(rng, 3, 2, false);
    let doc = emit_doc(
        sorted_obj(vec![
            ("metadata".to_owned(), J::Obj(gen_metadata(rng))),
            (
                "weight_map".to_owned(),
                J::Obj(
                    small
                        .iter()
                        .map(|(k, v)| (k.clone(), J::Str(v.clone())))
                        .collect(),
                ),
            ),
        ]),
        Style::Compact,
        rng,
    );
    for cut in 0..doc.len() {
        cases.push(literal(&doc[..cut], Expect::Json));
    }
    // Valid documents with garbage after them.
    for tail in ["x", "}", ",", " {}", "\0", "0", "\"", "]"] {
        let mut text = doc.clone();
        text.extend_from_slice(tail.as_bytes());
        cases.push(literal(&text, Expect::Json));
    }
    // Tiny.
    for style in [Style::Compact, Style::Pretty, Style::Messy] {
        cases.push(index_case(rng, BTreeMap::new(), style));
        let one = weight_map(rng, 1, 1, false);
        cases.push(index_case(rng, one, style));
    }
    // Small, mixed styles, odd names.
    for _ in 0..28 {
        let n = rng.range(2, 40);
        let shards = rng.range(1, 6);
        let layered = rng.chance(1, 3);
        let map = weight_map(rng, n, shards, layered);
        let style = *rng.pick(&[Style::Compact, Style::Pretty, Style::Messy]);
        cases.push(index_case(rng, map, style));
    }
    // Mid-size layered checkpoints.
    for _ in 0..6 {
        let n = rng.range(100, 800);
        let shards = rng.range(2, 16);
        let map = weight_map(rng, n, shards, true);
        let style = *rng.pick(&[Style::Compact, Style::Pretty, Style::Messy]);
        cases.push(index_case(rng, map, style));
    }
    // Huge: thousands of tensors over dozens of shards.
    let n = 3000 + 500 * round as usize;
    let map = weight_map(rng, n, 60, true);
    cases.push(index_case(rng, map.clone(), Style::Pretty));
    cases.push(index_case(rng, map, Style::Messy));
    // One shard for everything.
    let n = rng.range(1500, 2500);
    let map = weight_map(rng, n, 1, true);
    cases.push(index_case(rng, map, Style::Compact));
    // Unusual names.
    for _ in 0..16 {
        let n = rng.range(5, 60);
        let shards = rng.range(1, 8);
        let map = weight_map(rng, n, shards, false);
        let style = *rng.pick(&[Style::Compact, Style::Messy]);
        cases.push(index_case(rng, map, style));
    }
    for _ in 0..140 {
        cases.push(mixed_case(rng));
    }
    cases
}

fn build_paths(rng: &mut Rng) -> Vec<String> {
    let mut paths: Vec<String> = PATH_TRUTH.iter().map(|(p, _)| (*p).to_owned()).collect();
    for _ in 0..1500 {
        paths.push(token_path(rng));
    }
    for _ in 0..200 {
        let k = rng.below(8);
        paths.push(shard_name(rng, k, 8));
    }
    paths
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

fn verify_parse(case: &Case, got: &Result<ShardIndex, IndexError>) {
    const JSON: &str = "weight index is not valid JSON: ";
    match (&case.expect, got) {
        (Expect::Index { pairs, meta }, Ok(idx)) => {
            assert_eq!(&idx.weight_map, pairs, "weight_map mismatch");
            if let Some(meta) = meta {
                assert!(
                    obj_matches(&idx.metadata, meta),
                    "metadata mismatch: {:?} vs {meta:?}",
                    idx.metadata
                );
            }
        }
        (Expect::Json, Err(err @ IndexError::Json(_))) => {
            let text = err.to_string();
            assert!(text.len() > JSON.len(), "empty JSON error: {text:?}");
            let source = err.source().expect("a JSON error has its source");
            assert_eq!(text, format!("{JSON}{source}"));
        }
        (Expect::NoMap, Err(IndexError::Malformed(msg))) => {
            assert_eq!(msg, "weight index has no `weight_map`");
        }
        (Expect::NotFile(name), Err(IndexError::Malformed(msg))) => {
            assert_eq!(
                msg,
                &format!("weight index: the shard of `{name}` is not a file name")
            );
        }
        (Expect::Escapes(shard), Err(err @ IndexError::ShardEscapes(got))) => {
            assert_eq!(got, shard);
            assert_eq!(
                err.to_string(),
                format!("weight index names a shard outside the model directory: {shard:?}")
            );
        }
        (expect, got) => panic!(
            "unexpected result for {:?}: expected {expect:?}, got {got:?}",
            String::from_utf8_lossy(&case.text)
        ),
    }
}

fn expected_json(pairs: &BTreeMap<String, String>, meta: &[(String, J)]) -> String {
    let doc = J::Obj(vec![
        ("metadata".to_owned(), J::Obj(meta.to_vec())),
        (
            "weight_map".to_owned(),
            J::Obj(
                pairs
                    .iter()
                    .map(|(k, v)| (k.clone(), J::Str(v.clone())))
                    .collect(),
            ),
        ),
    ]);
    let mut out = String::new();
    oracle_pretty(&doc, 0, &mut out);
    out
}

fn expected_shards(pairs: &BTreeMap<String, String>) -> Vec<&str> {
    let mut shards: Vec<&str> = pairs.values().map(String::as_str).collect();
    shards.sort_unstable();
    shards.dedup();
    shards
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "pmetal-safetensors-index-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Unmeasured file checks: atomic write, read-back, no partial file, a failed
/// write leaves the old file, and a missing file names the index file.
fn file_round_trip() {
    let dir = TempDirGuard::new();
    let path = dir.0.join(INDEX_FILE);
    let mut rng = Rng(0x1234_5678);
    let idx = ShardIndex::new(weight_map(&mut rng, 40, 4, true), 123_456_789);
    idx.write(&path).expect("write index");
    assert_eq!(fs::read_to_string(&path).unwrap(), idx.to_json());
    assert_eq!(ShardIndex::read(&path).expect("read index"), idx);
    let mut bad = ShardIndex::new(weight_map(&mut rng, 3, 1, false), 1);
    bad.weight_map
        .insert("zz".to_owned(), "../escape".to_owned());
    let before = fs::read(&path).unwrap();
    assert!(matches!(bad.write(&path), Err(IndexError::ShardEscapes(_))));
    assert_eq!(fs::read(&path).unwrap(), before);
    let leftovers = fs::read_dir(&dir.0)
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".partial")
        })
        .count();
    assert_eq!(leftovers, 0, "partial file left behind");
    let err = ShardIndex::read(&dir.0.join("missing").join(INDEX_FILE)).unwrap_err();
    assert!(matches!(err, IndexError::Io { .. }));
    assert!(err.to_string().contains(INDEX_FILE), "{err}");
}

fn measure_and_verify(cases: &[Case], paths: &[String], rng: &mut Rng) -> usize {
    // Inputs the measured region consumes, built before it starts.
    let news: Vec<(BTreeMap<String, String>, u64)> = (0..40)
        .map(|i| {
            let n = [0, 1, 2, 9, 60, 300, 1200][i % 7];
            let shards = rng.range(1, 12);
            let map = weight_map(rng, n, shards, i % 2 == 0);
            (map, rng.next() >> rng.below(60))
        })
        .collect();
    let mut feed: Vec<Option<BTreeMap<String, String>>> =
        news.iter().map(|(m, _)| Some(m.clone())).collect();
    let mut bad_writes: Vec<ShardIndex> = Vec::new();
    let mut bad_first: Vec<String> = Vec::new();
    for i in 0..24 {
        let n = rng.range(0, 30);
        let mut idx = ShardIndex::new(weight_map(rng, n, 3, i % 2 == 0), 9);
        let mut tries = 0;
        loop {
            let name = format!("{}.bad{tries}", tensor_name(rng));
            let shard = token_path(rng);
            if !oracle_safe(&shard) {
                idx.weight_map.insert(name, shard);
                break;
            }
            tries += 1;
        }
        let first = idx
            .weight_map
            .values()
            .find(|s| !oracle_safe(s))
            .expect("a bad shard")
            .clone();
        bad_first.push(first);
        bad_writes.push(idx);
    }
    let missing_dir = Path::new("/nonexistent-pmetal-probe-dir/model.safetensors.index.json");

    let mut parsed: Vec<Result<ShardIndex, IndexError>> = Vec::with_capacity(cases.len());
    let mut shard_lists: Vec<Vec<&str>> = Vec::with_capacity(cases.len());
    let mut found: Vec<Option<&str>> =
        Vec::with_capacity(cases.iter().map(|c| c.lookups.len()).sum());
    let mut json_out: Vec<Option<String>> = Vec::with_capacity(cases.len());
    let mut reparsed: Vec<Option<Result<ShardIndex, IndexError>>> = Vec::with_capacity(cases.len());
    let mut built: Vec<ShardIndex> = Vec::with_capacity(news.len());
    let mut built_json: Vec<String> = Vec::with_capacity(news.len());
    let mut write_out: Vec<Result<(), IndexError>> = Vec::with_capacity(bad_writes.len());
    let mut safe_out: Vec<bool> = Vec::with_capacity(paths.len());
    let mut dtype_out: Vec<Option<u64>> = Vec::with_capacity(DTYPE_TRUTH.len());

    let start = BYTES.load(Relaxed);
    for case in cases {
        parsed.push(black_box(ShardIndex::parse(black_box(&case.text))));
    }
    for (case, result) in cases.iter().zip(&parsed) {
        match result {
            Ok(idx) => {
                shard_lists.push(black_box(idx.shards()));
                for key in &case.lookups {
                    found.push(black_box(idx.shard_of(black_box(key))));
                }
                let text = black_box(idx.to_json());
                reparsed.push(Some(black_box(ShardIndex::parse(black_box(
                    text.as_bytes(),
                )))));
                json_out.push(Some(text));
            }
            Err(_) => {
                shard_lists.push(Vec::new());
                json_out.push(None);
                reparsed.push(None);
            }
        }
    }
    for (slot, (_, total)) in feed.iter_mut().zip(&news) {
        let map = slot.take().expect("fed once");
        let idx = black_box(ShardIndex::new(black_box(map), black_box(*total)));
        built_json.push(black_box(idx.to_json()));
        built.push(idx);
    }
    for idx in &bad_writes {
        write_out.push(black_box(idx.write(black_box(missing_dir))));
    }
    for path in paths {
        safe_out.push(black_box(is_safe_relative_path(black_box(path))));
    }
    for (tag, _) in DTYPE_TRUTH {
        dtype_out.push(black_box(dtype_bits(black_box(tag))));
    }
    let score = BYTES.load(Relaxed) - start;

    // Everything below is verification and is not scored.
    let mut found_at = 0;
    let mut ok = 0;
    for (i, case) in cases.iter().enumerate() {
        verify_parse(case, &parsed[i]);
        let Ok(idx) = &parsed[i] else {
            assert!(json_out[i].is_none() && shard_lists[i].is_empty());
            continue;
        };
        ok += 1;
        let Expect::Index { pairs, meta } = &case.expect else {
            unreachable!("only index cases parse")
        };
        assert_eq!(shard_lists[i], expected_shards(pairs), "shards()");
        for key in &case.lookups {
            assert_eq!(
                found[found_at],
                pairs.get(key).map(String::as_str),
                "shard_of({key:?})"
            );
            found_at += 1;
        }
        let text = json_out[i].as_ref().unwrap();
        if let Some(meta) = meta {
            assert_eq!(text, &expected_json(pairs, meta), "to_json text");
        }
        match reparsed[i].as_ref().unwrap() {
            Ok(again) => assert_eq!(again, idx, "to_json round trip"),
            Err(err) => panic!("to_json output does not parse: {err}"),
        }
    }
    assert_eq!(found_at, found.len());
    assert!(ok >= 60, "too few valid indexes: {ok}");
    for ((idx, text), (map, total)) in built.iter().zip(&built_json).zip(&news) {
        assert_eq!(&idx.weight_map, map);
        assert_eq!(idx.metadata.len(), 1);
        assert_eq!(idx.metadata["total_size"].as_u64(), Some(*total));
        let meta = vec![("total_size".to_owned(), J::UInt(*total))];
        assert_eq!(text, &expected_json(map, &meta), "new().to_json()");
        assert_eq!(&ShardIndex::parse(text.as_bytes()).expect("parse"), idx);
    }
    for (result, first) in write_out.iter().zip(&bad_first) {
        match result {
            Err(err @ IndexError::ShardEscapes(shard)) => {
                assert_eq!(shard, first);
                assert!(err.to_string().contains("outside the model directory"));
            }
            other => panic!("write must refuse an escaping shard: {other:?}"),
        }
    }
    for (path, got) in paths.iter().zip(&safe_out) {
        assert_eq!(*got, oracle_safe(path), "is_safe_relative_path({path:?})");
    }
    for (path, truth) in PATH_TRUTH {
        assert_eq!(oracle_safe(path), *truth, "oracle on {path:?}");
        assert_eq!(
            safe_out[PATH_TRUTH.iter().position(|(p, _)| p == path).unwrap()],
            *truth
        );
    }
    for ((tag, truth), got) in DTYPE_TRUTH.iter().zip(&dtype_out) {
        assert_eq!(got, truth, "dtype_bits({tag:?})");
    }
    score
}

fn run_round(round: u64) -> usize {
    let mut rng = Rng(0x5afe_7e75_0000_0000 ^ round.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let cases = build_cases(&mut rng, round);
    let paths = build_paths(&mut rng);
    let before = LIVE.load(Relaxed);
    let score = measure_and_verify(&cases, &paths, &mut rng);
    assert_eq!(before, LIVE.load(Relaxed), "heap leak detected");
    score
}

fn main() {
    file_round_trip();
    let mut score = 0usize;
    score += run_round(0);
    score += run_round(1);
    println!("{{\"score\":{score}}}");
}
