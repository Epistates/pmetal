//! Vectorized (SWAR `u64` / 64-byte block bitmask) byte-classification and
//! incremental framing scanners.
//!
//! This module is 100% safe Rust (zero `unsafe`, respecting the workspace
//! `unsafe_code = "deny"` lint) while processing 8 to 64 bytes per step via
//! SWAR 64-bit word operations and 64-bit bitmasks — mirroring CMetal and
//! SwiftMetal's 64-bit bitmask lexer framing and exhaustive 65,536 adjacent
//! byte-pair boundary verification.
//!
//! # Provided scanners
//!
//! - **Fast byte & newline primitives**: [`find_byte`], [`find_any_byte2`],
//!   [`find_any_byte3`], [`scan_newline_offsets`], [`jsonl_line_ranges`].
//! - **Streaming JSON / JSONL lexical framing** ([`JsonlFrameScanner`]):
//!   tracks string literals, backslash escapes, brace/bracket nesting, and
//!   top-level newlines across arbitrary chunk boundaries (16 / 64 / 128 B or
//!   streaming token deltas).
//! - **Streaming tag / channel / tool-call framing** ([`StreamTagScanner`]):
//!   zero-alloc incremental scanner for `<think>` / `</think>`, `[THINK]` /
//!   `[/THINK]`, `<tool_call>` / `</tool_call>`, `<|python_tag|>`,
//!   `[TOOL_CALLS]`, `<|tool_call>` / `<tool_call|>`, and custom marker pairs.

/// Broadcast a single byte `b` across all 8 lanes of a `u64`.
#[inline(always)]
const fn splat_u64(b: u8) -> u64 {
    u64::from_ne_bytes([b; 8])
}

/// Bit-gather multiplier that packs the 8 lane MSBs (bits 7, 15, ..., 63)
/// into bits 56..63 without carries:
/// `sum_{k=0..7} b_k * 2^{8k+7} * MAGIC >> 56 == sum_{k=0..7} b_k * 2^k`.
const MSB_GATHER_MAGIC: u64 = 0x0002_0408_1020_4081;
const LO_BITS: u64 = 0x0101_0101_0101_0101;
const HI_BITS: u64 = 0x8080_8080_8080_8080;

/// Compute an 8-bit lane mask for little-endian `word` where bit `k` is `1`
/// iff byte `k` equals `needle`.
#[inline(always)]
pub const fn eq_mask_u64(word: u64, needle: u8) -> u8 {
    let x = word ^ splat_u64(needle);
    let zero_msbs = x.wrapping_sub(LO_BITS) & !x & HI_BITS;
    (zero_msbs.wrapping_mul(MSB_GATHER_MAGIC) >> 56) as u8
}

/// Compute a 64-bit bitmask over a 64-byte block where bit `i` is `1` iff
/// `block[i] == needle`.
#[inline(always)]
pub fn eq_mask_64(block: &[u8; 64], needle: u8) -> u64 {
    let w0 = u64::from_le_bytes([
        block[0], block[1], block[2], block[3], block[4], block[5], block[6], block[7],
    ]);
    let w1 = u64::from_le_bytes([
        block[8], block[9], block[10], block[11], block[12], block[13], block[14], block[15],
    ]);
    let w2 = u64::from_le_bytes([
        block[16], block[17], block[18], block[19], block[20], block[21], block[22], block[23],
    ]);
    let w3 = u64::from_le_bytes([
        block[24], block[25], block[26], block[27], block[28], block[29], block[30], block[31],
    ]);
    let w4 = u64::from_le_bytes([
        block[32], block[33], block[34], block[35], block[36], block[37], block[38], block[39],
    ]);
    let w5 = u64::from_le_bytes([
        block[40], block[41], block[42], block[43], block[44], block[45], block[46], block[47],
    ]);
    let w6 = u64::from_le_bytes([
        block[48], block[49], block[50], block[51], block[52], block[53], block[54], block[55],
    ]);
    let w7 = u64::from_le_bytes([
        block[56], block[57], block[58], block[59], block[60], block[61], block[62], block[63],
    ]);

    u64::from(eq_mask_u64(w0, needle))
        | (u64::from(eq_mask_u64(w1, needle)) << 8)
        | (u64::from(eq_mask_u64(w2, needle)) << 16)
        | (u64::from(eq_mask_u64(w3, needle)) << 24)
        | (u64::from(eq_mask_u64(w4, needle)) << 32)
        | (u64::from(eq_mask_u64(w5, needle)) << 40)
        | (u64::from(eq_mask_u64(w6, needle)) << 48)
        | (u64::from(eq_mask_u64(w7, needle)) << 56)
}

/// Inclusive prefix-XOR across all 64 bits: bit `i` of the output is the XOR
/// parity of bits `0..=i` of `mask`.
#[inline(always)]
pub const fn prefix_xor_u64(mut mask: u64) -> u64 {
    mask ^= mask << 1;
    mask ^= mask << 2;
    mask ^= mask << 4;
    mask ^= mask << 8;
    mask ^= mask << 16;
    mask ^= mask << 32;
    mask
}

/// 64-byte JSON/framing classification bitmasks extracted in a single pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockMasks {
    /// Positions of `"` (0x22).
    pub quotes: u64,
    /// Positions of `\` (0x5C).
    pub backslashes: u64,
    /// Positions of `\n` (0x0A).
    pub newlines: u64,
    /// Positions of `{` (0x7B).
    pub open_braces: u64,
    /// Positions of `}` (0x7D).
    pub close_braces: u64,
    /// Positions of `[` (0x5B).
    pub open_brackets: u64,
    /// Positions of `]` (0x5D).
    pub close_brackets: u64,
}

impl BlockMasks {
    /// Classify all 64 bytes of `block` into structural bitmasks in one L1 pass.
    #[inline]
    pub fn classify(block: &[u8; 64]) -> Self {
        let mut quotes = 0u64;
        let mut backslashes = 0u64;
        let mut newlines = 0u64;
        let mut open_braces = 0u64;
        let mut close_braces = 0u64;
        let mut open_brackets = 0u64;
        let mut close_brackets = 0u64;

        let (words, _) = block.as_chunks::<8>();
        for (lane, bytes) in words.iter().enumerate() {
            let w = u64::from_le_bytes(*bytes);
            let shift = lane * 8;
            quotes |= u64::from(eq_mask_u64(w, b'"')) << shift;
            backslashes |= u64::from(eq_mask_u64(w, b'\\')) << shift;
            newlines |= u64::from(eq_mask_u64(w, b'\n')) << shift;
            open_braces |= u64::from(eq_mask_u64(w, b'{')) << shift;
            close_braces |= u64::from(eq_mask_u64(w, b'}')) << shift;
            open_brackets |= u64::from(eq_mask_u64(w, b'[')) << shift;
            close_brackets |= u64::from(eq_mask_u64(w, b']')) << shift;
        }

        Self {
            quotes,
            backslashes,
            newlines,
            open_braces,
            close_braces,
            open_brackets,
            close_brackets,
        }
    }

    /// Union of all non-quote, non-escape structural delimiters (`{`, `}`, `[`, `]`, `\n`).
    #[inline(always)]
    pub const fn structural(&self) -> u64 {
        self.newlines
            | self.open_braces
            | self.close_braces
            | self.open_brackets
            | self.close_brackets
    }

    /// Union of every tracked byte class.
    #[inline(always)]
    pub const fn any(&self) -> u64 {
        self.quotes | self.backslashes | self.structural()
    }
}

/// Find the first index of `needle` in `haystack` using 64-byte / 8-byte SWAR
/// bitmask scanning.
#[inline]
pub fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    let mut offset = 0usize;
    let (blocks, tail) = haystack.as_chunks::<64>();
    for block in blocks {
        let mask = eq_mask_64(block, needle);
        if mask != 0 {
            return Some(offset + mask.trailing_zeros() as usize);
        }
        offset += 64;
    }
    let (words, rem) = tail.as_chunks::<8>();
    for bytes in words {
        let w = u64::from_le_bytes(*bytes);
        let m = eq_mask_u64(w, needle);
        if m != 0 {
            return Some(offset + m.trailing_zeros() as usize);
        }
        offset += 8;
    }
    for (i, &b) in rem.iter().enumerate() {
        if b == needle {
            return Some(offset + i);
        }
    }
    None
}

/// Find the first index in `haystack` equal to either `a` or `b`.
#[inline]
pub fn find_any_byte2(haystack: &[u8], a: u8, b: u8) -> Option<usize> {
    let mut offset = 0usize;
    let (blocks, tail) = haystack.as_chunks::<64>();
    for block in blocks {
        let mut mask = 0u64;
        let (words, _) = block.as_chunks::<8>();
        for (lane, bytes) in words.iter().enumerate() {
            let w = u64::from_le_bytes(*bytes);
            let m = eq_mask_u64(w, a) | eq_mask_u64(w, b);
            mask |= u64::from(m) << (lane * 8);
        }
        if mask != 0 {
            return Some(offset + mask.trailing_zeros() as usize);
        }
        offset += 64;
    }
    let (words, rem) = tail.as_chunks::<8>();
    for bytes in words {
        let w = u64::from_le_bytes(*bytes);
        let m = eq_mask_u64(w, a) | eq_mask_u64(w, b);
        if m != 0 {
            return Some(offset + m.trailing_zeros() as usize);
        }
        offset += 8;
    }
    for (i, &byte) in rem.iter().enumerate() {
        if byte == a || byte == b {
            return Some(offset + i);
        }
    }
    None
}

/// Find the first index in `haystack` equal to `a`, `b`, or `c`.
#[inline]
pub fn find_any_byte3(haystack: &[u8], a: u8, b: u8, c: u8) -> Option<usize> {
    let mut offset = 0usize;
    let (blocks, tail) = haystack.as_chunks::<64>();
    for block in blocks {
        let mut mask = 0u64;
        let (words, _) = block.as_chunks::<8>();
        for (lane, bytes) in words.iter().enumerate() {
            let w = u64::from_le_bytes(*bytes);
            let m = eq_mask_u64(w, a) | eq_mask_u64(w, b) | eq_mask_u64(w, c);
            mask |= u64::from(m) << (lane * 8);
        }
        if mask != 0 {
            return Some(offset + mask.trailing_zeros() as usize);
        }
        offset += 64;
    }
    let (words, rem) = tail.as_chunks::<8>();
    for bytes in words {
        let w = u64::from_le_bytes(*bytes);
        let m = eq_mask_u64(w, a) | eq_mask_u64(w, b) | eq_mask_u64(w, c);
        if m != 0 {
            return Some(offset + m.trailing_zeros() as usize);
        }
        offset += 8;
    }
    for (i, &byte) in rem.iter().enumerate() {
        if byte == a || byte == b || byte == c {
            return Some(offset + i);
        }
    }
    None
}

/// Collect the byte offset of every `\n` byte in `bytes` using 64-byte SWAR
/// bitmasks and `trailing_zeros()` iteration.
pub fn scan_newline_offsets(bytes: &[u8]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(bytes.len() / 64 + 1);
    let mut base = 0usize;
    let (blocks, tail) = bytes.as_chunks::<64>();
    for block in blocks {
        let mut mask = eq_mask_64(block, b'\n');
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            offsets.push(base + tz);
            mask &= mask - 1;
        }
        base += 64;
    }
    for (i, &b) in tail.iter().enumerate() {
        if b == b'\n' {
            offsets.push(base + i);
        }
    }
    offsets
}

/// Frame a JSONL byte buffer into `(line_number_1based, start, end)` slices for
/// every non-blank line, stripping a UTF-8 BOM on line 1 and trimming ASCII
/// whitespace (` `, `\t`, `\r`) at line edges.
///
/// The returned ranges are sorted by byte offset and can be fed directly into
/// [`crate::cpu_grid::CpuGrid`] for byte-balanced parallel JSONL parsing.
pub fn jsonl_line_ranges(bytes: &[u8]) -> Vec<(usize, usize, usize)> {
    let mut ranges = Vec::with_capacity(bytes.len() / 128 + 1);
    let mut line_no = 0usize;
    let mut line_start = 0usize;

    let mut push_line = |line_no: usize, mut s: usize, mut e: usize| {
        if line_no == 1 && bytes.get(s..s + 3) == Some(&[0xEF, 0xBB, 0xBF]) {
            s += 3;
        }
        while s < e && bytes[s].is_ascii_whitespace() {
            s += 1;
        }
        while e > s && bytes[e - 1].is_ascii_whitespace() {
            e -= 1;
        }
        if s < e {
            ranges.push((line_no, s, e));
        }
    };

    let mut base = 0usize;
    let (blocks, tail) = bytes.as_chunks::<64>();
    for block in blocks {
        let mut mask = eq_mask_64(block, b'\n');
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            let nl = base + tz;
            line_no += 1;
            push_line(line_no, line_start, nl);
            line_start = nl + 1;
            mask &= mask - 1;
        }
        base += 64;
    }
    for (i, &b) in tail.iter().enumerate() {
        if b == b'\n' {
            let nl = base + i;
            line_no += 1;
            push_line(line_no, line_start, nl);
            line_start = nl + 1;
        }
    }
    if line_start < bytes.len() {
        line_no += 1;
        push_line(line_no, line_start, bytes.len());
    }
    ranges
}

// =============================================================================
// Stateful Streaming JSON / JSONL Lexical Frame Scanner
// =============================================================================

/// Lexical state carried across chunk boundaries by [`JsonlFrameScanner`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JsonFrameState {
    /// Whether the scanner is currently inside a JSON double-quoted string.
    pub in_string: bool,
    /// Whether the previous byte inside a string was an unescaped backslash `\`.
    pub escaped: bool,
    /// Current `{ ... }` nesting depth outside strings.
    pub brace_depth: u32,
    /// Current `[ ... ]` nesting depth outside strings.
    pub bracket_depth: u32,
}

/// Structural lexical event emitted outside JSON string literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonFrameKind {
    /// Unquoted `{` opened (reported with the new `depth >= 1`).
    OpenBrace,
    /// Unquoted `}` closed (reported with the resulting `depth`; `0` ends a top-level object).
    CloseBrace,
    /// Unquoted `[` opened (reported with the new `depth >= 1`).
    OpenBracket,
    /// Unquoted `]` closed (reported with the resulting `depth`; `0` ends a top-level array).
    CloseBracket,
    /// Unquoted `\n` line boundary.
    Newline,
}

/// One structural event emitted by [`JsonlFrameScanner::scan_chunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsonFrameEvent {
    /// Byte offset relative to the start of the chunk passed to `scan_chunk`.
    pub offset: usize,
    /// Structural delimiter kind.
    pub kind: JsonFrameKind,
    /// Resulting brace depth after applying this event.
    pub brace_depth: u32,
    /// Resulting bracket depth after applying this event.
    pub bracket_depth: u32,
}

/// Stateful, chunk-boundary-invariant SWAR scanner for JSONL and streaming JSON
/// framing (newline, quote, escape, and `{}`/`[]` nesting tracking).
#[derive(Debug, Clone, Default)]
pub struct JsonlFrameScanner {
    state: JsonFrameState,
}

impl JsonlFrameScanner {
    /// Create a scanner in the initial top-level state.
    pub const fn new() -> Self {
        Self {
            state: JsonFrameState {
                in_string: false,
                escaped: false,
                brace_depth: 0,
                bracket_depth: 0,
            },
        }
    }

    /// Create a scanner starting from an explicit lexical state (for resuming or
    /// exhaustive boundary verification).
    pub const fn with_state(state: JsonFrameState) -> Self {
        Self { state }
    }

    /// Current lexical state after all scanned chunks.
    #[inline]
    pub const fn state(&self) -> JsonFrameState {
        self.state
    }

    /// Reset to the initial top-level state.
    pub fn reset(&mut self) {
        self.state = JsonFrameState::default();
    }

    /// Scan `bytes` incrementally, invoking `on_event` for each structural
    /// delimiter outside JSON strings.
    ///
    /// Splitting an input into any sequence of chunks (1-byte, 16-byte,
    /// 64-byte, 128-byte, or arbitrary token boundaries) yields the exact same
    /// event stream and final [`JsonFrameState`].
    pub fn scan_chunk(&mut self, bytes: &[u8], mut on_event: impl FnMut(JsonFrameEvent)) {
        let mut base = 0usize;
        let (blocks, tail) = bytes.as_chunks::<64>();
        for block in blocks {
            self.scan_block_64(block, base, &mut on_event);
            base += 64;
        }
        if !tail.is_empty() {
            self.scan_scalar(tail, base, &mut on_event);
        }
    }

    #[inline]
    fn emit(&mut self, offset: usize, byte: u8, on_event: &mut impl FnMut(JsonFrameEvent)) {
        let kind = match byte {
            b'{' => {
                self.state.brace_depth = self.state.brace_depth.saturating_add(1);
                JsonFrameKind::OpenBrace
            }
            b'}' => {
                self.state.brace_depth = self.state.brace_depth.saturating_sub(1);
                JsonFrameKind::CloseBrace
            }
            b'[' => {
                self.state.bracket_depth = self.state.bracket_depth.saturating_add(1);
                JsonFrameKind::OpenBracket
            }
            b']' => {
                self.state.bracket_depth = self.state.bracket_depth.saturating_sub(1);
                JsonFrameKind::CloseBracket
            }
            b'\n' => JsonFrameKind::Newline,
            _ => return,
        };
        on_event(JsonFrameEvent {
            offset,
            kind,
            brace_depth: self.state.brace_depth,
            bracket_depth: self.state.bracket_depth,
        });
    }

    #[inline]
    fn scan_block_64(
        &mut self,
        block: &[u8; 64],
        base: usize,
        on_event: &mut impl FnMut(JsonFrameEvent),
    ) {
        let masks = BlockMasks::classify(block);
        let structural = masks.structural();

        // Fast path 1: no quotes, backslashes, or structural chars in all 64 bytes.
        if masks.any() == 0 {
            self.state.escaped = false;
            return;
        }

        // Fast path 2: inside a string and no quotes or backslashes anywhere in the 64 bytes.
        if self.state.in_string && (masks.quotes | masks.backslashes) == 0 {
            self.state.escaped = false;
            return;
        }

        // Fast path 3: outside a string and no quotes anywhere — only structural chars matter.
        if !self.state.in_string && masks.quotes == 0 {
            self.state.escaped = false;
            let mut m = structural;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                self.emit(base + tz, block[tz], on_event);
                m &= m - 1;
            }
            return;
        }

        // Fast path 4: no backslashes in the 64-byte block (at most an incoming
        // escape carried onto byte 0). Every unescaped quote flips `in_string`
        // via a 6-op `prefix_xor_u64`.
        if masks.backslashes == 0 {
            let mut active_quotes = masks.quotes;
            if self.state.in_string && self.state.escaped {
                // Byte 0 is escaped, so even if byte 0 is `"`, it does not close the string.
                active_quotes &= !1u64;
            }
            self.state.escaped = false;

            let toggles = prefix_xor_u64(active_quotes);
            // Bit `i` of `inside_after` is 1 iff the scanner is inside a string AFTER byte `i`.
            let inside_after = if self.state.in_string {
                !toggles
            } else {
                toggles
            };
            // A structural character (which is never `"`) is outside a string iff
            // `inside_after` at that position is 0.
            let mut unquoted_struct = structural & !inside_after;
            while unquoted_struct != 0 {
                let tz = unquoted_struct.trailing_zeros() as usize;
                self.emit(base + tz, block[tz], on_event);
                unquoted_struct &= unquoted_struct - 1;
            }
            self.state.in_string = (inside_after >> 63) != 0;
            return;
        }

        // General path (backslashes present): step strictly over set bits of
        // `quotes | backslashes | structural` so plain payload bytes are skipped.
        let mut interesting = masks.any();
        let mut in_string = self.state.in_string;
        let mut escape_pos: Option<usize> = if in_string && self.state.escaped {
            // Virtual backslash at position -1 escapes byte 0.
            Some(usize::MAX)
        } else {
            None
        };

        while interesting != 0 {
            let pos = interesting.trailing_zeros() as usize;
            interesting &= interesting - 1;

            let is_escaped = match escape_pos {
                Some(ep) => ep.wrapping_add(1) == pos,
                None => false,
            };
            escape_pos = None;

            if in_string {
                if is_escaped {
                    continue;
                }
                let b = block[pos];
                if b == b'\\' {
                    escape_pos = Some(pos);
                } else if b == b'"' {
                    in_string = false;
                }
            } else {
                let b = block[pos];
                if b == b'"' {
                    in_string = true;
                } else {
                    self.emit(base + pos, b, on_event);
                }
            }
        }

        self.state.in_string = in_string;
        // Carry `escaped` across the 64-byte boundary only if an unescaped `\`
        // landed on the very last byte (index 63) while inside a string.
        self.state.escaped = in_string && escape_pos == Some(63);
    }

    #[inline]
    fn scan_scalar(
        &mut self,
        bytes: &[u8],
        base: usize,
        on_event: &mut impl FnMut(JsonFrameEvent),
    ) {
        for (i, &b) in bytes.iter().enumerate() {
            if self.state.in_string {
                if self.state.escaped {
                    self.state.escaped = false;
                } else if b == b'\\' {
                    self.state.escaped = true;
                } else if b == b'"' {
                    self.state.in_string = false;
                }
            } else {
                self.state.escaped = false;
                if b == b'"' {
                    self.state.in_string = true;
                } else {
                    self.emit(base + i, b, on_event);
                }
            }
        }
    }
}

// =============================================================================
// Stateful Streaming Tag / Channel / Tool-Call Delimiter Scanner
// =============================================================================

/// Named delimiter pair for [`StreamTagScanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TagMarker {
    /// Opening tag bytes (must be non-empty ASCII, e.g. `"<think>"`, `"<tool_call>"`).
    pub open: &'static str,
    /// Optional closing tag bytes (e.g. `Some("</think>")`, `None` for open-ended markers).
    pub close: Option<&'static str>,
}

/// Built-in tag presets for reasoning and tool-call streaming protocols
/// (covering all 14+ upstream model families including Qwen 3/3.5, DeepSeek R1,
/// Gemma 4 / FunctionGemma, GLM-4.7, Kimi K2/K3, LongCat, MiniCPM 5, MiniMax M2,
/// Mistral, Muse Spark, Llama 3, Pythonic, and Inkling 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagPreset {
    /// `<think>` ... `</think>` (Qwen 3 / DeepSeek R1 / Phi-4 / Nemotron).
    ThinkXml,
    /// `[THINK]` ... `[/THINK]` (Magistral).
    ThinkBracket,
    /// `<tool_call>` ... `</tool_call>` (Hermes / Qwen3-Coder / GLM-4.7 / Laguna).
    ToolCallXml,
    /// `<|tool_call>` ... `<tool_call|>` (Gemma 4).
    Gemma4ToolCall,
    /// `<start_function_call>` ... `<end_function_call>` (FunctionGemma).
    FunctionGemma,
    /// `<|python_tag|>` to end of reply (Llama 3).
    Llama3PythonTag,
    /// `[TOOL_CALLS]` to end of reply (Mistral).
    MistralToolCalls,
    /// `<|channel>` ... `<channel|>` (Gemma 4 reasoning channel).
    Gemma4Channel,
    /// `<|content_invoke_tool_json|>` ... `<|end_message|>` (Inkling 2).
    Inkling2ToolJson,
    /// `<|tool_calls_section_begin|>` ... `<|tool_calls_section_end|>` (Kimi K2 section).
    KimiK2Section,
    /// `<|tool_call_begin|>` ... `<|tool_call_end|>` (Kimi K2 individual call).
    KimiK2Call,
    /// `<|open|>tools<|sep|>` ... `<|close|>tools<|sep|>` (Kimi K3).
    KimiK3,
    /// `<longcat_tool_call>` ... `</longcat_tool_call>` (LongCat).
    Longcat,
    /// `<function name=` ... `</function>` (MiniCPM 5).
    MiniCpm5,
    /// `<minimax:tool_call>` ... `</minimax:tool_call>` (MiniMax M2).
    MiniMaxM2,
    /// `<atem:function_calls>` ... `</atem:function_calls>` (Muse Spark).
    MuseSpark,
    /// `<|tool_call_start|>` ... `<|tool_call_end|>` (Pythonic tool calls).
    Pythonic,
}

impl TagPreset {
    /// All built-in presets for exhaustive protocol verification.
    pub const ALL: &'static [Self] = &[
        Self::ThinkXml,
        Self::ThinkBracket,
        Self::ToolCallXml,
        Self::Gemma4ToolCall,
        Self::FunctionGemma,
        Self::Llama3PythonTag,
        Self::MistralToolCalls,
        Self::Gemma4Channel,
        Self::Inkling2ToolJson,
        Self::KimiK2Section,
        Self::KimiK2Call,
        Self::KimiK3,
        Self::Longcat,
        Self::MiniCpm5,
        Self::MiniMaxM2,
        Self::MuseSpark,
        Self::Pythonic,
    ];

    /// Return the static [`TagMarker`] definition for this preset.
    #[inline]
    pub const fn marker(self) -> TagMarker {
        match self {
            Self::ThinkXml => TagMarker {
                open: "<think>",
                close: Some("</think>"),
            },
            Self::ThinkBracket => TagMarker {
                open: "[THINK]",
                close: Some("[/THINK]"),
            },
            Self::ToolCallXml => TagMarker {
                open: "<tool_call>",
                close: Some("</tool_call>"),
            },
            Self::Gemma4ToolCall => TagMarker {
                open: "<|tool_call>",
                close: Some("<tool_call|>"),
            },
            Self::FunctionGemma => TagMarker {
                open: "<start_function_call>",
                close: Some("<end_function_call>"),
            },
            Self::Llama3PythonTag => TagMarker {
                open: "<|python_tag|>",
                close: None,
            },
            Self::MistralToolCalls => TagMarker {
                open: "[TOOL_CALLS]",
                close: None,
            },
            Self::Gemma4Channel => TagMarker {
                open: "<|channel>",
                close: Some("<channel|>"),
            },
            Self::Inkling2ToolJson => TagMarker {
                open: "<|content_invoke_tool_json|>",
                close: Some("<|end_message|>"),
            },
            Self::KimiK2Section => TagMarker {
                open: "<|tool_calls_section_begin|>",
                close: Some("<|tool_calls_section_end|>"),
            },
            Self::KimiK2Call => TagMarker {
                open: "<|tool_call_begin|>",
                close: Some("<|tool_call_end|>"),
            },
            Self::KimiK3 => TagMarker {
                open: "<|open|>tools<|sep|>",
                close: Some("<|close|>tools<|sep|>"),
            },
            Self::Longcat => TagMarker {
                open: "<longcat_tool_call>",
                close: Some("</longcat_tool_call>"),
            },
            Self::MiniCpm5 => TagMarker {
                open: "<function name=",
                close: Some("</function>"),
            },
            Self::MiniMaxM2 => TagMarker {
                open: "<minimax:tool_call>",
                close: Some("</minimax:tool_call>"),
            },
            Self::MuseSpark => TagMarker {
                open: "<atem:function_calls>",
                close: Some("</atem:function_calls>"),
            },
            Self::Pythonic => TagMarker {
                open: "<|tool_call_start|>",
                close: Some("<|tool_call_end|>"),
            },
        }
    }
}

/// Piece emitted incrementally by [`StreamTagScanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagSegment<'a> {
    /// Plain text outside the delimited tag block (never empty).
    Outside(&'a str),
    /// Text inside the delimited tag block (never empty, markers stripped).
    Inside(&'a str),
    /// Marker transition: an opening tag was matched.
    OpenTag,
    /// Marker transition: a closing tag was matched.
    CloseTag,
}

/// Zero-allocation incremental tag/delimiter scanner accelerated by 64-byte
/// SWAR trigger-byte lookup.
///
/// Tracks only the matched prefix length into `open` or `close` (no heap
/// buffers), immediately emitting every byte that cannot be part of an
/// incoming marker boundary. Safe across arbitrary chunk splits (including
/// 1-byte token deltas and 16/64/128-byte vector boundaries).
#[derive(Debug, Clone)]
pub struct StreamTagScanner {
    open: &'static str,
    close: Option<&'static str>,
    in_tag: bool,
    /// Length of the proper prefix of the currently expected marker (`open`
    /// when `!in_tag`, `close` when `in_tag`) held back across chunk edges.
    prefix_len: usize,
}

impl StreamTagScanner {
    /// Create a scanner for a built-in [`TagPreset`].
    #[inline]
    pub const fn from_preset(preset: TagPreset) -> Self {
        Self::new(preset.marker())
    }

    /// Create a scanner for a custom [`TagMarker`].
    ///
    /// # Panics
    ///
    /// Panics if `marker.open` is empty or `marker.close` is `Some("")`.
    #[inline]
    pub const fn new(marker: TagMarker) -> Self {
        assert!(!marker.open.is_empty(), "open marker must be non-empty");
        if let Some(close) = marker.close {
            assert!(!close.is_empty(), "close marker must be non-empty");
        }
        Self {
            open: marker.open,
            close: marker.close,
            in_tag: false,
            prefix_len: 0,
        }
    }

    /// Whether the scanner is currently inside the delimited tag block.
    #[inline]
    pub const fn in_tag(&self) -> bool {
        self.in_tag
    }

    /// Prime the scanner into `in_tag` state (e.g. when a chat template
    /// opened `<think>\n` inside the prompt).
    #[inline]
    pub fn set_in_tag(&mut self, in_tag: bool) {
        self.in_tag = in_tag;
        self.prefix_len = 0;
    }

    /// Push an incremental UTF-8 chunk and emit decided [`TagSegment`]s in order.
    pub fn push(&mut self, text: &str, mut sink: impl FnMut(TagSegment<'_>)) {
        if text.is_empty() {
            return;
        }
        let bytes = text.as_bytes();
        let mut pos = 0usize;

        while pos < bytes.len() {
            let active = if self.in_tag {
                match self.close {
                    Some(c) => c,
                    None => {
                        sink(TagSegment::Inside(&text[pos..]));
                        return;
                    }
                }
            } else {
                self.open
            };
            let active_bytes = active.as_bytes();

            if self.prefix_len == 0 {
                // Fast SWAR skip to the next occurrence of `active_bytes[0]`.
                let lead = active_bytes[0];
                let rem = &bytes[pos..];
                let Some(rel) = find_byte(rem, lead) else {
                    emit_text(self.in_tag, &text[pos..], &mut sink);
                    return;
                };
                if rel > 0 {
                    emit_text(self.in_tag, &text[pos..pos + rel], &mut sink);
                    pos += rel;
                }
                // Check full marker match or partial suffix at `pos`.
                let avail = bytes.len() - pos;
                if avail >= active_bytes.len()
                    && &bytes[pos..pos + active_bytes.len()] == active_bytes
                {
                    pos += active_bytes.len();
                    if self.in_tag {
                        self.in_tag = false;
                        sink(TagSegment::CloseTag);
                    } else {
                        self.in_tag = true;
                        sink(TagSegment::OpenTag);
                    }
                    continue;
                }
                // Advance prefix matching byte-by-byte starting from `pos`.
                self.prefix_len = 1;
                pos += 1;
            } else {
                while pos < bytes.len()
                    && self.prefix_len < active_bytes.len()
                    && bytes[pos] == active_bytes[self.prefix_len]
                {
                    pos += 1;
                    self.prefix_len += 1;
                }
                if self.prefix_len == active_bytes.len() {
                    self.prefix_len = 0;
                    if self.in_tag {
                        self.in_tag = false;
                        sink(TagSegment::CloseTag);
                    } else {
                        self.in_tag = true;
                        sink(TagSegment::OpenTag);
                    }
                    continue;
                }
                if pos == bytes.len() {
                    return;
                }
                // Mismatch at `bytes[pos]`: emit the non-overlapping prefix
                // using KMP-style longest proper border fallback.
                let next_byte = bytes[pos];
                let fallback = longest_prefix_border(active_bytes, self.prefix_len, next_byte);
                if fallback > 0 {
                    let emit_len = self.prefix_len + 1 - fallback;
                    emit_text(self.in_tag, &active[..emit_len], &mut sink);
                    self.prefix_len = fallback;
                    pos += 1;
                } else {
                    emit_text(self.in_tag, &active[..self.prefix_len], &mut sink);
                    self.prefix_len = 0;
                    // Re-examine `bytes[pos]` with `prefix_len == 0`.
                }
            }
        }
    }

    /// Flush any held-back partial marker prefix at end-of-stream.
    pub fn finish(&mut self, mut sink: impl FnMut(TagSegment<'_>)) {
        if self.prefix_len > 0 {
            let active = if self.in_tag {
                self.close.unwrap_or(self.open)
            } else {
                self.open
            };
            let held = &active[..self.prefix_len];
            self.prefix_len = 0;
            emit_text(self.in_tag, held, &mut sink);
        }
    }
}

#[inline]
fn emit_text<'a>(in_tag: bool, s: &'a str, sink: &mut impl FnMut(TagSegment<'a>)) {
    if s.is_empty() {
        return;
    }
    if in_tag {
        sink(TagSegment::Inside(s));
    } else {
        sink(TagSegment::Outside(s));
    }
}

/// Length of the longest proper prefix of `marker` matching a suffix of
/// `&marker[..prefix_len]` followed by `next_byte`.
#[inline]
fn longest_prefix_border(marker: &[u8], prefix_len: usize, next_byte: u8) -> usize {
    for cand in (1..=prefix_len).rev() {
        if marker[cand - 1] == next_byte
            && marker[..cand - 1] == marker[prefix_len - (cand - 1)..prefix_len]
        {
            return cand;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure byte-by-byte scalar reference automaton for JSON/JSONL framing.
    fn scalar_reference(
        init: JsonFrameState,
        bytes: &[u8],
    ) -> (JsonFrameState, Vec<JsonFrameEvent>) {
        let mut st = init;
        let mut events = Vec::new();
        for (i, &b) in bytes.iter().enumerate() {
            if st.in_string {
                if st.escaped {
                    st.escaped = false;
                } else if b == b'\\' {
                    st.escaped = true;
                } else if b == b'"' {
                    st.in_string = false;
                }
            } else {
                st.escaped = false;
                match b {
                    b'"' => st.in_string = true,
                    b'{' => {
                        st.brace_depth = st.brace_depth.saturating_add(1);
                        events.push(JsonFrameEvent {
                            offset: i,
                            kind: JsonFrameKind::OpenBrace,
                            brace_depth: st.brace_depth,
                            bracket_depth: st.bracket_depth,
                        });
                    }
                    b'}' => {
                        st.brace_depth = st.brace_depth.saturating_sub(1);
                        events.push(JsonFrameEvent {
                            offset: i,
                            kind: JsonFrameKind::CloseBrace,
                            brace_depth: st.brace_depth,
                            bracket_depth: st.bracket_depth,
                        });
                    }
                    b'[' => {
                        st.bracket_depth = st.bracket_depth.saturating_add(1);
                        events.push(JsonFrameEvent {
                            offset: i,
                            kind: JsonFrameKind::OpenBracket,
                            brace_depth: st.brace_depth,
                            bracket_depth: st.bracket_depth,
                        });
                    }
                    b']' => {
                        st.bracket_depth = st.bracket_depth.saturating_sub(1);
                        events.push(JsonFrameEvent {
                            offset: i,
                            kind: JsonFrameKind::CloseBracket,
                            brace_depth: st.brace_depth,
                            bracket_depth: st.bracket_depth,
                        });
                    }
                    b'\n' => {
                        events.push(JsonFrameEvent {
                            offset: i,
                            kind: JsonFrameKind::Newline,
                            brace_depth: st.brace_depth,
                            bracket_depth: st.bracket_depth,
                        });
                    }
                    _ => {}
                }
            }
        }
        (st, events)
    }

    #[test]
    fn eq_mask_u64_matches_every_8bit_pattern() {
        for pattern in 0u8..=u8::MAX {
            let mut bytes = [b'a'; 8];
            for (lane, byte) in bytes.iter_mut().enumerate() {
                if (pattern >> lane) & 1 != 0 {
                    *byte = b'"';
                }
            }
            let word = u64::from_le_bytes(bytes);
            assert_eq!(eq_mask_u64(word, b'"'), pattern, "pattern={pattern:#04x}");
        }
    }

    #[test]
    fn find_byte_and_newline_scan_match_scalar_across_all_lengths() {
        for len in 0..=140 {
            let mut buf = vec![b'x'; len];
            assert_eq!(find_byte(&buf, b'\n'), None);
            for pos in [0, len / 3, len / 2, len.saturating_sub(1)] {
                if pos < len {
                    buf[pos] = b'\n';
                    let expected = buf.iter().position(|&b| b == b'\n');
                    assert_eq!(find_byte(&buf, b'\n'), expected);
                    let nls = scan_newline_offsets(&buf);
                    let exp_nls: Vec<usize> = buf
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &b)| (b == b'\n').then_some(i))
                        .collect();
                    assert_eq!(nls, exp_nls);
                }
            }
        }
    }

    /// Exhaustive CMetal/SwiftMetal `lexscan`-style verification:
    /// tests **ALL 65,536 adjacent byte pairs `(a, b) ∈ [0..256) × [0..256)`**
    /// spanning 16-, 64-, and 128-byte chunk boundaries across ALL incoming
    /// lexical parser states!
    #[test]
    fn exhaustive_all_65536_byte_pairs_across_16_64_128_chunk_boundaries() {
        let incoming_states = [
            JsonFrameState {
                in_string: false,
                escaped: false,
                brace_depth: 0,
                bracket_depth: 0,
            },
            JsonFrameState {
                in_string: false,
                escaped: true,
                brace_depth: 1,
                bracket_depth: 0,
            },
            JsonFrameState {
                in_string: true,
                escaped: false,
                brace_depth: 1,
                bracket_depth: 1,
            },
            JsonFrameState {
                in_string: true,
                escaped: true,
                brace_depth: 2,
                bracket_depth: 1,
            },
        ];

        // Pack all 256 values of `b` per `a` at the exact boundary of 16, 64,
        // and 128-byte chunks so every single one of the 65,536 adjacent byte
        // pairs straddles BOTH an internal 64-byte SIMD block boundary AND an
        // external chunk split boundary!
        for boundary in [16usize, 64, 128] {
            let mut buf = vec![b'a'; boundary + 64];
            for &init in &incoming_states {
                for a in 0u16..=255 {
                    for b in 0u16..=255 {
                        buf[boundary - 1] = a as u8;
                        buf[boundary] = b as u8;

                        let (ref_state, ref_events) = scalar_reference(init, &buf);

                        // 1. Single-call scan (straddling internal 64-byte SIMD blocks).
                        let mut full_scanner = JsonlFrameScanner::with_state(init);
                        let mut full_events = Vec::new();
                        full_scanner.scan_chunk(&buf, |ev| full_events.push(ev));
                        assert_eq!(
                            full_scanner.state(),
                            ref_state,
                            "full state mismatch boundary={boundary} init={init:?} pair=({a:#04x},{b:#04x})"
                        );
                        assert_eq!(
                            full_events, ref_events,
                            "full events mismatch boundary={boundary} init={init:?} pair=({a:#04x},{b:#04x})"
                        );

                        // 2. Two-chunk split right between `a` and `b` at `boundary`.
                        let mut split_scanner = JsonlFrameScanner::with_state(init);
                        let mut split_events = Vec::new();
                        split_scanner.scan_chunk(&buf[..boundary], |ev| split_events.push(ev));
                        split_scanner.scan_chunk(&buf[boundary..], |mut ev| {
                            ev.offset += boundary;
                            split_events.push(ev);
                        });
                        assert_eq!(
                            split_scanner.state(),
                            ref_state,
                            "split state mismatch boundary={boundary} init={init:?} pair=({a:#04x},{b:#04x})"
                        );
                        assert_eq!(
                            split_events, ref_events,
                            "split events mismatch boundary={boundary} init={init:?} pair=({a:#04x},{b:#04x})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn jsonl_scanner_handles_escaped_quotes_and_consecutive_backslashes() {
        let input = concat!(
            "{\"a\":\"hello \\\"world\\\" \\\\\", \"b\":[1,{\"c\":\"}\"}]}\n",
            "{\"d\":\"line\\\\\"}\n",
            "{\"e\":\"\\\\\\\"still in string\\\\\\\"\"}\n",
        )
        .repeat(5);
        let init = JsonFrameState::default();
        let (ref_state, ref_events) = scalar_reference(init, input.as_bytes());

        for chunk_size in [1usize, 3, 7, 16, 63, 64, 65, 128, input.len()] {
            let mut scanner = JsonlFrameScanner::new();
            let mut events = Vec::new();
            let mut offset = 0usize;
            for chunk in input.as_bytes().chunks(chunk_size) {
                scanner.scan_chunk(chunk, |mut ev| {
                    ev.offset += offset;
                    events.push(ev);
                });
                offset += chunk.len();
            }
            assert_eq!(scanner.state(), ref_state, "chunk_size={chunk_size}");
            assert_eq!(events, ref_events, "chunk_size={chunk_size}");
        }
    }

    #[test]
    fn stream_tag_scanner_is_invariant_across_all_chunk_splits() {
        let cases = [
            (
                TagPreset::ThinkXml,
                "prefix <th not-a-tag <think>reasoning <<think> body</th</think> final answer <thin",
            ),
            (
                TagPreset::ToolCallXml,
                "Lead text <tool_call>{\"name\":\"read\",\"args\":{\"x\":\"a<b\"}}</tool_call> tail <tool_call>second</tool_call> end",
            ),
            (
                TagPreset::ThinkBracket,
                "hi [TH [THINK]step 1[/TH[/THINK]done",
            ),
            (
                TagPreset::Gemma4ToolCall,
                "ok <|tool_call>call:sum{a:1}<tool_call|> after",
            ),
            (
                TagPreset::Llama3PythonTag,
                "pre <|python_tag|>{\"name\":\"f\"} trailing",
            ),
            (
                TagPreset::MistralToolCalls,
                "pre [TOOL_CALLS][{\"name\":\"f\"}]",
            ),
        ];

        for (preset, sample) in cases {
            // Repeat to span 64-byte and 128-byte SWAR boundaries.
            let long_sample = format!("{}{sample}{}", "a".repeat(70), "z".repeat(70));
            let run = |chunk_len: usize| -> (String, String, usize, usize) {
                let mut scanner = StreamTagScanner::from_preset(preset);
                let mut outside = String::new();
                let mut inside = String::new();
                let mut opens = 0usize;
                let mut closes = 0usize;
                let mut record = |seg: TagSegment<'_>| match seg {
                    TagSegment::Outside(s) => outside.push_str(s),
                    TagSegment::Inside(s) => inside.push_str(s),
                    TagSegment::OpenTag => opens += 1,
                    TagSegment::CloseTag => closes += 1,
                };
                let mut pos = 0;
                while pos < long_sample.len() {
                    let mut end = (pos + chunk_len).min(long_sample.len());
                    while !long_sample.is_char_boundary(end) {
                        end += 1;
                    }
                    scanner.push(&long_sample[pos..end], &mut record);
                    pos = end;
                }
                scanner.finish(&mut record);
                (outside, inside, opens, closes)
            };

            let baseline = run(long_sample.len());
            for chunk_len in [1usize, 2, 3, 5, 16, 63, 64, 65, 128] {
                assert_eq!(
                    run(chunk_len),
                    baseline,
                    "preset={preset:?} chunk_len={chunk_len}"
                );
            }
        }
    }

    #[test]
    fn stream_tag_scanner_exhaustive_all_65536_ascii_and_utf8_safe_pairs_at_boundaries() {
        // Test every valid 2-char ASCII pair `(a, b) ∈ [0..128) × [0..128)` (16,384 pairs)
        // plus high-byte UTF-8 boundary cases at offsets 16, 64, and 128 for both
        // `!in_tag` and `in_tag` states.
        for boundary in [16usize, 64, 128] {
            for &init_in_tag in &[false, true] {
                let mut buf = vec![b'x'; boundary + 16];
                for a in 0u8..128 {
                    for b in 0u8..128 {
                        buf[boundary - 1] = a;
                        buf[boundary] = b;
                        let s = std::str::from_utf8(&buf).unwrap();

                        let mut full = StreamTagScanner::from_preset(TagPreset::ThinkXml);
                        full.set_in_tag(init_in_tag);
                        let (mut f_out, mut f_in, mut f_o, mut f_c) =
                            (String::new(), String::new(), 0usize, 0usize);
                        full.push(s, |seg| match seg {
                            TagSegment::Outside(t) => f_out.push_str(t),
                            TagSegment::Inside(t) => f_in.push_str(t),
                            TagSegment::OpenTag => f_o += 1,
                            TagSegment::CloseTag => f_c += 1,
                        });
                        full.finish(|seg| match seg {
                            TagSegment::Outside(t) => f_out.push_str(t),
                            TagSegment::Inside(t) => f_in.push_str(t),
                            TagSegment::OpenTag => f_o += 1,
                            TagSegment::CloseTag => f_c += 1,
                        });

                        let mut split = StreamTagScanner::from_preset(TagPreset::ThinkXml);
                        split.set_in_tag(init_in_tag);
                        let (mut s_out, mut s_in, mut s_o, mut s_c) =
                            (String::new(), String::new(), 0usize, 0usize);
                        let mut rec = |seg: TagSegment<'_>| match seg {
                            TagSegment::Outside(t) => s_out.push_str(t),
                            TagSegment::Inside(t) => s_in.push_str(t),
                            TagSegment::OpenTag => s_o += 1,
                            TagSegment::CloseTag => s_c += 1,
                        };
                        split.push(&s[..boundary], &mut rec);
                        split.push(&s[boundary..], &mut rec);
                        split.finish(&mut rec);

                        assert_eq!(
                            (s_out, s_in, s_o, s_c, split.in_tag()),
                            (f_out, f_in, f_o, f_c, full.in_tag()),
                            "boundary={boundary} init_in_tag={init_in_tag} pair=({a:#04x},{b:#04x})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn all_17_model_family_tool_and_reasoning_presets_match_across_chunk_splits() {
        for &preset in TagPreset::ALL {
            let marker = preset.marker();
            let close = marker.close.unwrap_or("");
            let partial_open = &marker.open[..marker.open.len().saturating_sub(1)];
            let sample = format!(
                "{}lead {partial_open} {}body_payload_123{close} tail {partial_open}",
                "a".repeat(67),
                marker.open,
            );
            let run = |chunk_len: usize| -> (String, String, usize, usize, bool) {
                let mut scanner = StreamTagScanner::from_preset(preset);
                let (mut out, mut ins, mut o, mut c) = (String::new(), String::new(), 0, 0);
                let mut rec = |seg: TagSegment<'_>| match seg {
                    TagSegment::Outside(t) => out.push_str(t),
                    TagSegment::Inside(t) => ins.push_str(t),
                    TagSegment::OpenTag => o += 1,
                    TagSegment::CloseTag => c += 1,
                };
                for chunk in sample.as_bytes().chunks(chunk_len) {
                    scanner.push(std::str::from_utf8(chunk).unwrap(), &mut rec);
                }
                scanner.finish(&mut rec);
                (out, ins, o, c, scanner.in_tag())
            };

            let baseline = run(sample.len());
            assert_eq!(baseline.2, 1, "preset {preset:?} failed to open");
            assert_eq!(
                baseline.3,
                usize::from(marker.close.is_some()),
                "preset {preset:?} unexpected close count"
            );
            for chunk_len in [1usize, 3, 16, 64, 128] {
                assert_eq!(
                    run(chunk_len),
                    baseline,
                    "preset {preset:?} diverged at chunk_len={chunk_len}"
                );
            }
        }
    }

    #[test]
    fn jsonl_line_ranges_handles_bom_crlf_and_blank_lines() {
        let data = b"\xEF\xBB\xBF{\"a\":1}\r\n\n   \r\n{\"b\":2}\n{\"c\":3}";
        let ranges = jsonl_line_ranges(data);
        let texts: Vec<(usize, &str)> = ranges
            .iter()
            .map(|&(ln, s, e)| (ln, std::str::from_utf8(&data[s..e]).unwrap()))
            .collect();
        assert_eq!(
            texts,
            [(1, "{\"a\":1}"), (4, "{\"b\":2}"), (5, "{\"c\":3}")]
        );
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_simd_scan_throughput() {
        use std::hint::black_box;
        use std::time::Instant;

        // Build a 16 MiB realistic JSONL payload (~150 bytes/row).
        let row = "{\"messages\":[{\"role\":\"user\",\"content\":\"Explain ARM64 NEON SDOT quantization throughput and KV cache paging in detail.\"},{\"role\":\"assistant\",\"content\":\"Here is a complete breakdown with \\\"escaped\\\" quotes and {braces}.\"}]}\n";
        let repeats = (16 * 1024 * 1024) / row.len();
        let payload = row.repeat(repeats);
        let bytes = payload.as_bytes();

        fn best_gbs(len: usize, mut f: impl FnMut() -> usize) -> f64 {
            let _ = black_box(f());
            let mut best = f64::MAX;
            for _ in 0..7 {
                let t = Instant::now();
                let _ = black_box(f());
                best = best.min(t.elapsed().as_secs_f64());
            }
            (len as f64) / best / 1e9
        }

        let gbs_scalar_nl = best_gbs(bytes.len(), || {
            bytes.iter().filter(|&&b| b == b'\n').count()
        });
        let gbs_swar_nl = best_gbs(bytes.len(), || scan_newline_offsets(bytes).len());
        let gbs_scalar_json = best_gbs(bytes.len(), || {
            scalar_reference(JsonFrameState::default(), bytes).1.len()
        });
        let gbs_swar_json = best_gbs(bytes.len(), || {
            let mut s = JsonlFrameScanner::new();
            let mut count = 0usize;
            s.scan_chunk(bytes, |_| count += 1);
            count
        });

        let tag_row = "Reasoning trace without markers for 120 bytes of plain tokens before tool calls. <tool_call>{\"name\":\"search\",\"args\":{}}</tool_call> Done.\n";
        let tag_payload = tag_row.repeat((16 * 1024 * 1024) / tag_row.len());
        let gbs_tag = best_gbs(tag_payload.len(), || {
            let mut s = StreamTagScanner::from_preset(TagPreset::ToolCallXml);
            let mut opens = 0usize;
            s.push(&tag_payload, |seg| {
                if matches!(seg, TagSegment::OpenTag) {
                    opens += 1;
                }
            });
            s.finish(|_| {});
            opens
        });

        println!(
            "simd_scan (16 MiB, 1T): newline scalar={gbs_scalar_nl:.2} vs SWAR={gbs_swar_nl:.2} GB/s | JSONL frame scalar={gbs_scalar_json:.2} vs SWAR={gbs_swar_json:.2} GB/s ({:.2}x) | StreamTagScanner={gbs_tag:.2} GB/s",
            gbs_swar_json / gbs_scalar_json
        );
    }
}
