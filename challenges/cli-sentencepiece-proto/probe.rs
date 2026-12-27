//! Allocation counts for the pure-std SentencePiece `tokenizer.model` reader.
//!
//! The reader is compiled unedited from the repository. The only dependency it
//! has, `anyhow`, is supplied by the challenge's own tiny shim.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal/src/commands/gguf_export/sentencepiece.rs"]
#[allow(dead_code)]
mod sentencepiece;

use sentencepiece::SentencePieceModel;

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
// Deterministic PRNG (SplitMix64).
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Uniform in `lo..=hi`.
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }

    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.next() % den < num
    }

    fn byte(&mut self) -> u8 {
        self.next() as u8
    }
}

// ---------------------------------------------------------------------------
// Independent oracle: its own protobuf wire decoder and its own rule table for
// the two `ModelProto` parts that matter.
// ---------------------------------------------------------------------------

const TRUNCATED: &str = "tokenizer.model is truncated";
const OVERLONG: &str = "tokenizer.model has an over-long varint";
const NO_PIECES: &str = "tokenizer.model holds no pieces";

#[derive(Debug)]
struct ExpPiece {
    text: String,
    score_bits: u32,
    kind: i32,
}

#[derive(Debug)]
enum Expect {
    Model {
        pieces: Vec<ExpPiece>,
        dummy_prefix: bool,
    },
    Error(String),
}

enum Body<'a> {
    Varint(u64),
    Fixed(&'a [u8]),
    Delimited(&'a [u8]),
}

/// Base-128 varint of at most ten bytes; high bits past 64 are dropped.
fn wire_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut value = 0u64;
    for index in 0..10u32 {
        let Some(&byte) = buf.get(*pos) else {
            return Err(TRUNCATED.to_string());
        };
        *pos += 1;
        value |= u64::from(byte & 0x7f) << (7 * index);
        if byte < 0x80 {
            return Ok(value);
        }
    }
    Err(OVERLONG.to_string())
}

fn wire_slice<'a>(buf: &'a [u8], pos: &mut usize, len: u64) -> Result<&'a [u8], String> {
    let remaining = (buf.len() - *pos) as u64;
    if len > remaining {
        return Err(TRUNCATED.to_string());
    }
    let start = *pos;
    *pos += len as usize;
    Ok(&buf[start..*pos])
}

fn wire_field<'a>(buf: &'a [u8], pos: &mut usize) -> Result<(u64, Body<'a>), String> {
    let tag = wire_varint(buf, pos)?;
    let body = match tag & 0b111 {
        0 => Body::Varint(wire_varint(buf, pos)?),
        1 => Body::Fixed(wire_slice(buf, pos, 8)?),
        2 => {
            let len = wire_varint(buf, pos)?;
            Body::Delimited(wire_slice(buf, pos, len)?)
        }
        5 => Body::Fixed(wire_slice(buf, pos, 4)?),
        other => {
            return Err(format!(
                "tokenizer.model has a field of unknown wire type {other}"
            ));
        }
    };
    Ok((tag >> 3, body))
}

fn oracle_piece(buf: &[u8]) -> Result<ExpPiece, String> {
    let mut piece = ExpPiece {
        text: String::new(),
        score_bits: 0.0f32.to_bits(),
        kind: 1,
    };
    let mut pos = 0;
    while pos < buf.len() {
        match wire_field(buf, &mut pos)? {
            (1, Body::Delimited(text)) => match std::str::from_utf8(text) {
                Ok(text) => piece.text = text.to_owned(),
                Err(err) => return Err(err.to_string()),
            },
            (2, Body::Fixed(raw)) if raw.len() == 4 => {
                piece.score_bits = u32::from_le_bytes(raw.try_into().unwrap());
            }
            (3, Body::Varint(kind)) => piece.kind = kind as u32 as i32,
            _ => {}
        }
    }
    Ok(piece)
}

fn oracle(buf: &[u8]) -> Expect {
    let mut pieces = Vec::new();
    let mut dummy_prefix = true;
    let mut pos = 0;
    while pos < buf.len() {
        let (number, body) = match wire_field(buf, &mut pos) {
            Ok(field) => field,
            Err(err) => return Expect::Error(err),
        };
        match (number, body) {
            (1, Body::Delimited(inner)) => match oracle_piece(inner) {
                Ok(piece) => pieces.push(piece),
                Err(err) => return Expect::Error(err),
            },
            (3, Body::Delimited(inner)) => {
                let mut at = 0;
                while at < inner.len() {
                    match wire_field(inner, &mut at) {
                        Ok((3, Body::Varint(flag))) => dummy_prefix = flag != 0,
                        Ok(_) => {}
                        Err(err) => return Expect::Error(err),
                    }
                }
            }
            _ => {}
        }
    }
    if pieces.is_empty() {
        return Expect::Error(NO_PIECES.to_string());
    }
    Expect::Model {
        pieces,
        dummy_prefix,
    }
}

// ---------------------------------------------------------------------------
// Canonical encoders for hand-written streams.
// ---------------------------------------------------------------------------

fn varint(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.iter().flat_map(|p| p.iter().copied()).collect()
}

fn len_field(number: u64, payload: &[u8]) -> Vec<u8> {
    cat(&[
        &varint(number << 3 | 2),
        &varint(payload.len() as u64),
        payload,
    ])
}

fn varint_field(number: u64, value: u64) -> Vec<u8> {
    cat(&[&varint(number << 3), &varint(value)])
}

fn fixed32_field(number: u64, bits: u32) -> Vec<u8> {
    cat(&[&varint(number << 3 | 5), &bits.to_le_bytes()])
}

fn fixed64_field(number: u64, bits: u64) -> Vec<u8> {
    cat(&[&varint(number << 3 | 1), &bits.to_le_bytes()])
}

fn piece_body(text: &[u8], score: Option<u32>, kind: Option<u64>) -> Vec<u8> {
    let mut body = len_field(1, text);
    if let Some(bits) = score {
        body.extend(fixed32_field(2, bits));
    }
    if let Some(kind) = kind {
        body.extend(varint_field(3, kind));
    }
    body
}

fn piece_chunk(text: &[u8], score: Option<u32>, kind: Option<u64>) -> Vec<u8> {
    len_field(1, &piece_body(text, score, kind))
}

fn norm_chunk(flag: u64) -> Vec<u8> {
    len_field(3, &varint_field(3, flag))
}

// ---------------------------------------------------------------------------
// Randomized stream generator.
// ---------------------------------------------------------------------------

const FRAGMENTS: &[&str] = &[
    "\u{2581}the",
    "\u{2581}of",
    "ing",
    "tion",
    "\u{2581}",
    "a",
    "e",
    "<0x0A>",
    "<0xE2>",
    "\u{4f60}\u{597d}",
    "\u{2581}\u{65e5}\u{672c}\u{8a9e}",
    "\u{1f600}",
    "\u{e9}",
    "\u{df}",
    "\u{2581}\u{2581}",
    "\u{3b1}\u{3b2}",
    "<unk>",
    "\u{10ffff}",
];

const SCORES: &[u32] = &[
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x7fc0_0000, // quiet NaN
    0x7fa1_2345, // signalling NaN with a payload
    0xffc0_0001, // negative NaN payload
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x0000_0001, // smallest subnormal
    0x7f7f_ffff, // f32::MAX
    0xc1a0_0000, // -20.0
];

const KINDS: &[u64] = &[
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    0x1_0000_0003,
    u64::MAX,
    (-5i64) as u64,
    1 << 31,
    1 << 63,
];

struct PieceSpec {
    text: Vec<u8>,
    score: Option<u32>,
    kind: Option<u64>,
}

#[derive(Clone, Copy)]
struct Style {
    /// Pad some varints with redundant continuation bytes.
    non_canonical: bool,
    /// Put the fields of each piece in random order.
    shuffle_piece: bool,
    /// Sprinkle unknown fields of every wire type between known ones.
    noise: bool,
    /// Insert the non-piece chunks at random positions.
    scatter: bool,
}

const PLAIN: Style = Style {
    non_canonical: false,
    shuffle_piece: false,
    noise: false,
    scatter: false,
};

struct Gen {
    rng: Rng,
}

impl Gen {
    fn varint(&mut self, out: &mut Vec<u8>, value: u64, style: Style) {
        let start = out.len();
        out.extend(varint(value));
        if style.non_canonical && self.rng.chance(1, 8) {
            let used = out.len() - start;
            let pad = self.rng.range(1, 4).min(10 - used);
            if pad > 0 {
                let last = out.len() - 1;
                out[last] |= 0x80;
                for _ in 1..pad {
                    out.push(0x80);
                }
                out.push(0x00);
            }
        }
    }

    fn tag(&mut self, out: &mut Vec<u8>, number: u64, wire: u64, style: Style) {
        self.varint(out, number << 3 | wire, style);
    }

    fn len_field(&mut self, number: u64, payload: &[u8], style: Style) -> Vec<u8> {
        let mut out = Vec::new();
        self.tag(&mut out, number, 2, style);
        self.varint(&mut out, payload.len() as u64, style);
        out.extend_from_slice(payload);
        out
    }

    /// An unknown field: a number outside `avoid`, any of the four wire types.
    fn noise(&mut self, avoid: &[u64], style: Style) -> Vec<u8> {
        let number = loop {
            let n = if self.rng.chance(1, 10) {
                self.rng.range(1, 1 << 28) as u64
            } else {
                self.rng.range(1, 40) as u64
            };
            if !avoid.contains(&n) {
                break n;
            }
        };
        let mut out = Vec::new();
        match self.rng.below(4) {
            0 => {
                self.tag(&mut out, number, 0, style);
                let value = self.rng.next() >> self.rng.below(64);
                self.varint(&mut out, value, style);
            }
            1 => {
                self.tag(&mut out, number, 1, style);
                out.extend(self.rng.next().to_le_bytes());
            }
            2 => {
                let len = self.rng.below(40);
                let payload: Vec<u8> = (0..len).map(|_| self.rng.byte()).collect();
                return self.len_field(number, &payload, style);
            }
            _ => {
                self.tag(&mut out, number, 5, style);
                out.extend((self.rng.next() as u32).to_le_bytes());
            }
        }
        out
    }

    fn text(&mut self) -> Vec<u8> {
        let mut text = String::new();
        let target = match self.rng.below(100) {
            0 => 130,
            1 => 300,
            2..=9 => self.rng.range(12, 40),
            _ => self.rng.range(1, 10),
        };
        while text.len() < target {
            if self.rng.chance(1, 3) {
                text.push_str(FRAGMENTS[self.rng.below(FRAGMENTS.len())]);
            } else {
                text.push((b'a' + self.rng.below(26) as u8) as char);
            }
        }
        text.into_bytes()
    }

    fn spec(&mut self) -> PieceSpec {
        let text = self.text();
        let score = match self.rng.below(10) {
            0 => None,
            1 | 2 => Some(SCORES[self.rng.below(SCORES.len())]),
            _ => Some((-(self.rng.below(20_000_000) as f32) / 1000.0).to_bits()),
        };
        let kind = match self.rng.below(10) {
            0..=4 => None,
            5 | 6 => Some(1),
            _ => Some(KINDS[self.rng.below(KINDS.len())]),
        };
        PieceSpec { text, score, kind }
    }

    fn piece_chunk(&mut self, spec: &PieceSpec, style: Style) -> Vec<u8> {
        let mut fields: Vec<Vec<u8>> = Vec::new();
        fields.push(self.len_field(1, &spec.text, style));
        if let Some(bits) = spec.score {
            let mut out = Vec::new();
            self.tag(&mut out, 2, 5, style);
            out.extend(bits.to_le_bytes());
            fields.push(out);
        }
        if let Some(kind) = spec.kind {
            let mut out = Vec::new();
            self.tag(&mut out, 3, 0, style);
            self.varint(&mut out, kind, style);
            fields.push(out);
        }
        if style.noise {
            for _ in 0..self.rng.below(3) {
                let field = self.noise(&[1, 2, 3], style);
                fields.push(field);
            }
        }
        if style.shuffle_piece {
            for i in (1..fields.len()).rev() {
                let j = self.rng.below(i + 1);
                fields.swap(i, j);
            }
        }
        let body: Vec<u8> = fields.concat();
        self.len_field(1, &body, style)
    }

    /// `dummy`: `None` leaves the normalizer flag out entirely.
    fn model(&mut self, pieces: &[PieceSpec], dummy: Option<u64>, style: Style) -> Vec<u8> {
        let mut chunks: Vec<Vec<u8>> = pieces
            .iter()
            .map(|spec| self.piece_chunk(spec, style))
            .collect();
        let mut extras: Vec<Vec<u8>> = Vec::new();
        if style.noise {
            let blob_len = self.rng.range(0, 300);
            let blob: Vec<u8> = (0..blob_len).map(|_| self.rng.byte()).collect();
            extras.push(self.len_field(2, &blob, style));
            extras.push(self.len_field(5, &blob[..blob.len() / 2], style));
            for _ in 0..self.rng.below(4) {
                let field = self.noise(&[1, 3], style);
                extras.push(field);
            }
        }
        if dummy.is_some() || style.noise {
            let mut body: Vec<Vec<u8>> = Vec::new();
            if style.noise {
                body.push(self.len_field(1, b"nmt_nfkc", style));
                let map_len = self.rng.range(0, 64);
                let map: Vec<u8> = (0..map_len).map(|_| self.rng.byte()).collect();
                body.push(self.len_field(2, &map, style));
                let field = self.noise(&[3], style);
                body.push(field);
            }
            if let Some(flag) = dummy {
                let mut out = Vec::new();
                self.tag(&mut out, 3, 0, style);
                self.varint(&mut out, flag, style);
                let at = self.rng.below(body.len() + 1);
                body.insert(at, out);
            }
            let body: Vec<u8> = body.concat();
            extras.push(self.len_field(3, &body, style));
        }
        for extra in extras {
            let at = if style.scatter {
                self.rng.below(chunks.len() + 1)
            } else {
                chunks.len()
            };
            chunks.insert(at, extra);
        }
        chunks.concat()
    }

    fn random_model(&mut self, max_pieces: usize) -> Vec<u8> {
        let style = Style {
            non_canonical: self.rng.chance(1, 3),
            shuffle_piece: self.rng.chance(1, 2),
            noise: self.rng.chance(1, 2),
            scatter: self.rng.chance(1, 2),
        };
        let count = if self.rng.chance(1, 40) {
            0
        } else {
            self.rng.range(1, max_pieces)
        };
        let pieces: Vec<PieceSpec> = (0..count).map(|_| self.spec()).collect();
        let dummy = match self.rng.below(5) {
            0 => None,
            1 => Some(0),
            2 => Some(2),
            _ => Some(1),
        };
        self.model(&pieces, dummy, style)
    }

    fn mutate(&mut self, source: &[u8]) -> Vec<u8> {
        let mut out = source.to_vec();
        for _ in 0..self.rng.range(1, 3) {
            match self.rng.below(7) {
                0 if !out.is_empty() => {
                    let i = self.rng.below(out.len());
                    out[i] ^= 1 << self.rng.below(8);
                }
                1 if !out.is_empty() => {
                    let i = self.rng.below(out.len());
                    out[i] = self.rng.byte();
                }
                2 if !out.is_empty() => {
                    let i = self.rng.below(out.len());
                    out.remove(i);
                }
                3 => {
                    let i = self.rng.below(out.len() + 1);
                    let byte = self.rng.byte();
                    out.insert(i, byte);
                }
                4 if !out.is_empty() => {
                    let keep = self.rng.below(out.len());
                    out.truncate(keep);
                }
                5 => {
                    for _ in 0..self.rng.range(1, 12) {
                        let byte = self.rng.byte();
                        out.push(byte);
                    }
                }
                _ => {
                    // Overwrite a byte with a high-bit byte: a likely varint
                    // continuation or a different wire type.
                    if !out.is_empty() {
                        let i = self.rng.below(out.len());
                        out[i] = 0x80 | self.rng.byte();
                    }
                }
            }
        }
        out
    }

    fn garbage(&mut self) -> Vec<u8> {
        let len = self.rng.below(200);
        (0..len).map(|_| self.rng.byte()).collect()
    }
}

/// Hand-written streams for every rule of the reader.
fn handcrafted() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = Vec::new();
    let ok = piece_chunk(b"a", Some(1.5f32.to_bits()), Some(1));
    v.push(Vec::new());
    v.push(ok.clone());
    for flag in [0, 1, 2, u64::MAX] {
        v.push(cat(&[&ok, &norm_chunk(flag)]));
    }
    v.push(cat(&[&ok, &norm_chunk(0), &norm_chunk(1)]));
    v.push(cat(&[&ok, &norm_chunk(1), &norm_chunk(0)]));
    v.push(norm_chunk(1));
    v.push(cat(&[&ok, &len_field(3, &[])]));
    v.push(cat(&[&ok, &varint_field(3, 0)]));
    v.push(cat(&[&varint_field(1, 7), &len_field(2, b"x")]));
    v.push(cat(&[&fixed64_field(1, 5), &fixed32_field(1, 5)]));
    v.push(len_field(1, &[]));
    v.push(cat(&[
        &len_field(2, b"trainer"),
        &ok,
        &len_field(5, b"denorm"),
    ]));

    // Unknown wire types 3, 4, 6, 7 at the top level, in a piece, in a normalizer.
    for wire in [3u64, 4, 6, 7] {
        v.push(cat(&[&ok, &varint(9 << 3 | wire)]));
        v.push(cat(&[&varint(1 << 3 | wire), &ok]));
        v.push(cat(&[&ok, &varint(0 << 3 | wire), &[1, 2, 3]]));
        let body = cat(&[&len_field(1, b"x"), &varint(7 << 3 | wire), &[0]]);
        v.push(len_field(1, &body));
        v.push(cat(&[&ok, &len_field(3, &varint(4 << 3 | wire))]));
        let norm = cat(&[&varint_field(3, 1), &varint(wire)]);
        v.push(cat(&[&ok, &len_field(3, &norm)]));
    }

    // Over-long and truncated varints in the tag, the length and the value.
    let overlong = vec![0x80u8; 10];
    let overlong_ff = vec![0xffu8; 11];
    v.push(overlong.clone());
    v.push(overlong_ff.clone());
    v.push(cat(&[&[0x08], &overlong]));
    v.push(cat(&[&[0x0a], &overlong_ff]));
    v.push(cat(&[&ok, &[0x18], &overlong]));
    v.push(cat(&[&ok, &len_field(1, &cat(&[&[0x18], &overlong_ff]))]));
    v.push(cat(&[&ok, &len_field(3, &cat(&[&[0x18], &overlong]))]));
    v.push(vec![0x80]);
    v.push(vec![0xff, 0xff, 0xff]);
    v.push(cat(&[&ok, &[0x0a, 0x80]]));
    // Ten-byte varints that are valid: the last byte may carry stray high bits.
    let max_varint: Vec<u8> = cat(&[&[0xff; 9], &[0x01]]);
    let stray: Vec<u8> = cat(&[&[0xff; 9], &[0x7f]]);
    v.push(cat(&[&ok, &[0x18], &max_varint]));
    v.push(cat(&[&ok, &[0x18], &stray]));
    v.push(cat(&[&ok, &len_field(3, &cat(&[&[0x18], &max_varint]))]));
    v.push(cat(&[&ok, &len_field(3, &cat(&[&[0x18], &stray]))]));
    v.push(piece_chunk(b"max", None, Some(u64::MAX)));
    v.push(piece_chunk(b"big", None, Some(0x1_0000_0003)));
    v.push(piece_chunk(b"neg", Some(0xff80_0000), Some((-5i64) as u64)));

    // Lengths that run past the end, including ones that overflow `usize`.
    v.push(cat(&[&[0x0a], &varint(u64::MAX)]));
    v.push(cat(&[&[0x0a], &varint(u64::MAX - 3)]));
    v.push(cat(&[&[0x0a], &varint(1 << 63)]));
    v.push(cat(&[
        &ok,
        &[0x0a],
        &varint(usize::MAX as u64 - 1),
        &[1, 2],
    ]));
    v.push(cat(&[&ok, &[0x0a, 0x05, 1, 2, 3, 4]]));
    v.push(cat(&[&ok, &[0x0a, 0x04, 1, 2, 3, 4]]));
    v.push(cat(&[&ok, &[0x0d, 1, 2, 3]]));
    v.push(cat(&[&ok, &[0x09, 1, 2, 3, 4, 5, 6, 7]]));
    v.push(len_field(1, &[0x0a, 0x05, b'a']));
    v.push(len_field(1, &[0x15, 1, 2, 3]));
    v.push(cat(&[&ok, &len_field(3, &[0x18])]));

    // Text that is not UTF-8, and text that is, at its edges.
    let bad: [&[u8]; 8] = [
        &[0xff],
        &[0xc3, 0x28],
        &[0xed, 0xa0, 0x80],
        &[0xe2, 0x82],
        &[0xc0, 0x80],
        &[0xf4, 0x90, 0x80, 0x80],
        &[b'a', 0xff, b'b'],
        &[0xf0, 0x9f, 0x98],
    ];
    for text in bad {
        v.push(piece_chunk(text, Some(0), Some(1)));
        v.push(cat(&[&ok, &piece_chunk(text, None, None), &ok]));
    }
    let good: [&[u8]; 6] = [
        b"",
        b"\0",
        "\u{10ffff}".as_bytes(),
        "\u{7ff}".as_bytes(),
        "\u{2581}\u{2581}".as_bytes(),
        "\u{e9}\u{1f600}".as_bytes(),
    ];
    for text in good {
        v.push(piece_chunk(text, Some(0), Some(1)));
    }

    // Repeated, mismatched and unknown fields inside a piece.
    let body = cat(&[
        &len_field(1, b"first"),
        &len_field(1, b"second"),
        &fixed32_field(2, 1.0f32.to_bits()),
        &fixed32_field(2, 2.0f32.to_bits()),
        &varint_field(3, 2),
        &varint_field(3, 3),
    ]);
    v.push(len_field(1, &body));
    v.push(len_field(
        1,
        &cat(&[&len_field(1, b"t"), &fixed64_field(2, 9)]),
    ));
    v.push(len_field(
        1,
        &cat(&[&len_field(1, b"t"), &varint_field(2, 9)]),
    ));
    v.push(len_field(
        1,
        &cat(&[&len_field(1, b"t"), &len_field(2, &[0, 0, 128, 63])]),
    ));
    v.push(len_field(
        1,
        &cat(&[
            &len_field(1, b"t"),
            &fixed32_field(3, 9),
            &varint_field(1, 4),
        ]),
    ));
    v.push(len_field(
        1,
        &cat(&[
            &len_field(1, b"t"),
            &fixed64_field(15, 9),
            &len_field(9, b"zz"),
        ]),
    ));
    v
}

// ---------------------------------------------------------------------------
// One measured round.
// ---------------------------------------------------------------------------

fn build_cases(round: u64) -> Vec<Vec<u8>> {
    let mut g = Gen {
        rng: Rng(0x5E47_E9CE ^ round.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    };
    let mut cases = handcrafted();
    let hand = cases.len();

    // Prefix truncation of every hand-written stream that is small enough.
    for index in 0..hand {
        let len = cases[index].len();
        if len <= 400 {
            for cut in 0..len {
                let prefix = cases[index][..cut].to_vec();
                cases.push(prefix);
            }
        }
    }

    // Llama-style vocabulary: specials, 256 byte pieces, then words.
    let words = 600 + 400 * round as usize;
    let mut llama = vec![
        PieceSpec {
            text: b"<unk>".to_vec(),
            score: Some(0),
            kind: Some(2),
        },
        PieceSpec {
            text: b"<s>".to_vec(),
            score: Some(0),
            kind: Some(3),
        },
        PieceSpec {
            text: b"</s>".to_vec(),
            score: Some(0),
            kind: Some(3),
        },
    ];
    for byte in 0..=255u32 {
        llama.push(PieceSpec {
            text: format!("<0x{byte:02X}>").into_bytes(),
            score: Some(0),
            kind: Some(6),
        });
    }
    for i in 0..words {
        let text = format!("\u{2581}w{}", i * 7919 % 100_003).into_bytes();
        let score = -(i as f32) - 1000.0;
        llama.push(PieceSpec {
            text,
            score: Some(score.to_bits()),
            kind: None,
        });
    }
    cases.push(g.model(&llama, Some(1), PLAIN));
    cases.push(g.model(&llama, Some(0), PLAIN));
    cases.push(g.model(&llama, None, PLAIN));

    // Gemma-style large vocabulary with trainer/denormalizer blobs around it.
    let big = 5000 + 1500 * round as usize;
    let gemma: Vec<PieceSpec> = (0..big).map(|_| g.spec()).collect();
    let noisy = Style {
        non_canonical: false,
        shuffle_piece: true,
        noise: true,
        scatter: false,
    };
    let gemma_stream = g.model(&gemma, Some(1), noisy);
    cases.push(gemma_stream.clone());
    // A model with one 20 KB piece, so a three-byte length varint is read.
    let huge = vec![
        PieceSpec {
            text: vec![b'z'; 20_000],
            score: Some(1.0f32.to_bits()),
            kind: Some(4),
        },
        PieceSpec {
            text: b"tail".to_vec(),
            score: None,
            kind: None,
        },
    ];
    cases.push(g.model(&huge, Some(1), PLAIN));

    // Random well-formed models of every style.
    let mut mids = Vec::new();
    for i in 0..180 {
        let max = if i % 12 == 0 { 400 } else { 30 };
        let model = g.random_model(max);
        if i % 10 == 0 {
            mids.push(model.clone());
        }
        cases.push(model);
    }

    // Truncations of larger streams at random cut points, and of small ones at
    // every byte.
    for _ in 0..40 {
        let cut = g.rng.below(gemma_stream.len());
        cases.push(gemma_stream[..cut].to_vec());
    }
    for model in &mids {
        if model.len() <= 600 {
            for cut in 0..model.len() {
                cases.push(model[..cut].to_vec());
            }
        } else {
            for _ in 0..60 {
                let cut = g.rng.below(model.len());
                cases.push(model[..cut].to_vec());
            }
        }
    }

    // Corrupted streams and pure noise.
    let sources = cases.len();
    for _ in 0..400 {
        let source = &cases[g.rng.below(sources)];
        if source.len() > 4096 {
            continue;
        }
        let mutated = g.mutate(source);
        cases.push(mutated);
    }
    for _ in 0..120 {
        let noise = g.garbage();
        cases.push(noise);
    }
    cases
}

#[derive(Default)]
struct Tally {
    models: usize,
    truncated: usize,
    overlong: usize,
    unknown_wire: usize,
    utf8: usize,
    no_pieces: usize,
}

fn run_round(round: u64) -> usize {
    let cases = build_cases(round);
    assert!(cases.len() >= 1500, "too few cases: {}", cases.len());

    // Oracle results are computed before any allocation is measured.
    let expected: Vec<Expect> = cases.iter().map(|case| oracle(case)).collect();
    let mut tally = Tally::default();
    for exp in &expected {
        match exp {
            Expect::Model { .. } => tally.models += 1,
            Expect::Error(message) if message == TRUNCATED => tally.truncated += 1,
            Expect::Error(message) if message == OVERLONG => tally.overlong += 1,
            Expect::Error(message) if message == NO_PIECES => tally.no_pieces += 1,
            Expect::Error(message) if message.contains("unknown wire type") => {
                tally.unknown_wire += 1
            }
            Expect::Error(message) if message.contains("utf-8") => tally.utf8 += 1,
            Expect::Error(message) => panic!("oracle produced an unclassified error: {message}"),
        }
    }
    assert!(tally.models >= 200, "valid models: {}", tally.models);
    assert!(tally.truncated >= 500, "truncated: {}", tally.truncated);
    assert!(tally.overlong >= 8, "over-long: {}", tally.overlong);
    assert!(tally.unknown_wire >= 12, "wire: {}", tally.unknown_wire);
    assert!(tally.utf8 >= 8, "utf-8: {}", tally.utf8);
    assert!(tally.no_pieces >= 4, "no pieces: {}", tally.no_pieces);

    let mut outcomes = Vec::with_capacity(cases.len());
    let before = LIVE.load(Relaxed);
    let start = BYTES.load(Relaxed);
    for case in &cases {
        outcomes.push(black_box(SentencePieceModel::parse(black_box(
            case.as_slice(),
        ))));
    }
    let score = BYTES.load(Relaxed) - start;

    for (index, (got, exp)) in outcomes.iter().zip(&expected).enumerate() {
        match (got, exp) {
            (
                Ok(model),
                Expect::Model {
                    pieces,
                    dummy_prefix,
                },
            ) => {
                assert_eq!(model.add_dummy_prefix, *dummy_prefix, "case {index}");
                assert_eq!(model.pieces.len(), pieces.len(), "case {index}");
                for (slot, (a, b)) in model.pieces.iter().zip(pieces).enumerate() {
                    assert_eq!(a.text, b.text, "case {index} piece {slot}");
                    assert_eq!(a.score.to_bits(), b.score_bits, "case {index} piece {slot}");
                    assert_eq!(a.kind, b.kind, "case {index} piece {slot}");
                }
            }
            (Err(err), Expect::Error(message)) => {
                assert_eq!(&err.to_string(), message, "case {index}");
            }
            (Ok(_), Expect::Error(message)) => {
                panic!("case {index}: decoded a stream that should fail with {message:?}")
            }
            (Err(err), Expect::Model { .. }) => {
                panic!("case {index}: rejected a valid stream: {err}")
            }
        }
    }
    outcomes.clear();
    assert_eq!(before, LIVE.load(Relaxed), "heap leak detected");
    score
}

fn main() {
    // Two consecutive independent rounds: different streams, different seeds.
    let mut score = 0usize;
    score += run_round(0);
    score += run_round(1);
    println!("{{\"score\":{score}}}");
}
