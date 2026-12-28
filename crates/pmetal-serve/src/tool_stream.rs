//! The framing half of tool-call parsing: which family writes calls how, and
//! a streaming scanner that cuts a reply's text into plain text and raw call
//! blocks as it arrives.
//!
//! Pure `std` (no JSON, no chat templates): [`crate::tools`] reads the
//! blocks this module cuts, and owns everything that needs a parser.

/// How a model family writes its tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolFormat {
    /// `<tool_call>` ... `</tool_call>` around a JSON object.
    Hermes,
    /// `<tool_call>` ... `</tool_call>` around the `<function=NAME>` XML of
    /// Qwen 3.5 and Qwen3-Coder (the parser reads either body).
    QwenXml,
    /// `<|python_tag|>` before JSON objects, or a reply that is one.
    Llama3,
    /// `[TOOL_CALLS]` before a JSON array, or `NAME[ARGS]{...}`.
    Mistral,
    /// `<|tool_call>call:NAME{...}<tool_call|>`.
    Gemma4,
    /// Harmony messages addressed to `functions.NAME`.
    Harmony,
    /// Thinking Machines Inkling 2: `<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>`.
    Inkling2,
}

impl ToolFormat {
    /// The family whose calls a chat template's Jinja `source` renders,
    /// read from its markers; `None` when it shows none.
    pub fn detect_source(source: &str) -> Option<Self> {
        if source.contains("<|tool_call>") {
            return Some(Self::Gemma4);
        }
        if source.contains("<|content_invoke_tool_json|>") {
            return Some(Self::Inkling2);
        }
        if source.contains("<|channel|>") && source.contains("functions.") {
            return Some(Self::Harmony);
        }
        if source.contains("[TOOL_CALLS]") {
            return Some(Self::Mistral);
        }
        if source.contains("<|python_tag|>") {
            return Some(Self::Llama3);
        }
        if source.contains("<tool_call>") && source.contains("<function=") {
            return Some(Self::QwenXml);
        }
        if source.contains("<tool_call>") {
            return Some(Self::Hermes);
        }
        None
    }

    /// The text that opens a call.
    pub fn start(self) -> &'static str {
        match self {
            Self::Hermes | Self::QwenXml => "<tool_call>",
            Self::Llama3 => "<|python_tag|>",
            Self::Mistral => "[TOOL_CALLS]",
            Self::Gemma4 => "<|tool_call>",
            Self::Harmony => "<|channel|>commentary to=functions.",
            Self::Inkling2 => "<|content_invoke_tool_json|>",
        }
    }

    /// The text that closes a call; `None` when the call runs to the end of
    /// the reply.
    pub fn end(self) -> Option<&'static str> {
        match self {
            Self::Hermes | Self::QwenXml => Some("</tool_call>"),
            Self::Gemma4 => Some("<tool_call|>"),
            Self::Harmony => Some("<|call|>"),
            Self::Inkling2 => Some("<|end_message|>"),
            Self::Llama3 | Self::Mistral => None,
        }
    }

    /// Whether the whole reply being one JSON call object also counts: Llama
    /// 3.1 is trained to answer a tool request that way, without its
    /// `<|python_tag|>` marker. The call must name an offered tool; a JSON
    /// answer that merely has a `name` key is not a call.
    pub fn bare_json(self) -> bool {
        matches!(self, Self::Llama3)
    }
}

/// A piece of a reply, as a [`ToolScanner`] cuts it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Segment<'a> {
    /// Reply text outside any call; never empty.
    Text(&'a str),
    /// What stood between a call's start marker and its end marker (or the
    /// end of the reply), markers cut.
    Block(&'a str),
    /// At the end of the reply, all of it, when it may be one bare JSON call
    /// ([`ToolFormat::bare_json`]): its first non-space character opens a
    /// JSON object or array.
    Bare(&'a str),
}

const INLINE_CAP: usize = 256;

/// Cuts a reply into [`Segment`]s as its text arrives, holding back only
/// what is still undecided: a tail that could become a start marker (tracked
/// as a length into `start` with zero buffering), an open call, or a reply
/// that could still be one bare JSON call (inline up to `INLINE_CAP` bytes,
/// spilling to a reusable `String` only for longer bodies).
#[derive(Debug)]
pub struct ToolScanner {
    start: &'static str,
    end: Option<&'static str>,
    /// Length of the proper prefix of `start` currently held back while
    /// outside a call and not awaiting bare-JSON disambiguation.
    prefix_len: usize,
    /// Small inline holdback buffer for open call bodies and bare-JSON probes.
    inline: [u8; INLINE_CAP],
    inline_len: usize,
    /// Heap overflow buffer used only when a call/bare holdback exceeds `INLINE_CAP`.
    spill: String,
    in_call: bool,
    /// Whether the reply could still be one bare JSON call: decided at its
    /// first non-space character, cut at its end.
    maybe_bare: bool,
}

impl ToolScanner {
    pub fn new(format: ToolFormat) -> Self {
        Self {
            start: format.start(),
            end: format.end(),
            prefix_len: 0,
            inline: [0u8; INLINE_CAP],
            inline_len: 0,
            spill: String::new(),
            in_call: false,
            maybe_bare: format.bare_json(),
        }
    }

    /// The reply has visibly begun (a call or text was taken from it), so it
    /// is no longer one bare JSON call.
    pub fn mark_started(&mut self) {
        self.maybe_bare = false;
    }

    /// Take in `text`, handing `sink` each segment now decided, in order.
    pub fn push(&mut self, text: &str, mut sink: impl FnMut(Segment<'_>)) {
        if text.is_empty() {
            return;
        }
        self.scan_chunk(text, &mut sink);
    }

    /// The reply is over: whatever is left is text, or a call that ran to
    /// the end of the reply.
    pub fn finish(&mut self, mut sink: impl FnMut(Segment<'_>)) {
        if self.in_call {
            sink(Segment::Block(self.buf_str()));
            self.clear_buf();
            self.in_call = false;
            return;
        }
        if self.maybe_bare {
            if let Some('{' | '[') = self.buf_str().trim_start().chars().next() {
                sink(Segment::Bare(self.buf_str()));
                self.clear_buf();
            }
            return;
        }
        if !self.buf_is_empty() {
            self.flush_bare_whitespace(&mut sink);
        }
        if self.prefix_len > 0 {
            let held = &self.start[..self.prefix_len];
            self.prefix_len = 0;
            sink(Segment::Text(held));
        }
    }

    /// If a call block is currently open, peek the bytes buffered so far
    /// inside that call without closing it. Used by incremental tool-call
    /// streamers to emit `name` and argument deltas before the closing marker.
    pub fn open_call_buf(&self) -> Option<&str> {
        self.in_call.then(|| self.buf_str())
    }

    fn buf_is_empty(&self) -> bool {
        self.spill.is_empty() && self.inline_len == 0
    }

    fn buf_str(&self) -> &str {
        if !self.spill.is_empty() {
            self.spill.as_str()
        } else {
            std::str::from_utf8(&self.inline[..self.inline_len]).unwrap_or("")
        }
    }

    fn clear_buf(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    fn push_buf(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if !self.spill.is_empty() {
            self.spill.push_str(text);
        } else if self.inline_len + text.len() <= INLINE_CAP {
            self.inline[self.inline_len..self.inline_len + text.len()]
                .copy_from_slice(text.as_bytes());
            self.inline_len += text.len();
        } else {
            self.spill.reserve(self.inline_len + text.len());
            let head = std::str::from_utf8(&self.inline[..self.inline_len]).unwrap_or("");
            self.spill.push_str(head);
            self.spill.push_str(text);
            self.inline_len = 0;
        }
    }

    fn flush_bare_whitespace(&mut self, sink: &mut impl FnMut(Segment<'_>)) {
        if self.buf_is_empty() {
            return;
        }
        if self.spill.is_empty() {
            let mut tmp = [0u8; INLINE_CAP];
            let n = self.inline_len;
            tmp[..n].copy_from_slice(&self.inline[..n]);
            self.inline_len = 0;
            if let Ok(s) = std::str::from_utf8(&tmp[..n]) {
                self.scan_chunk(s, sink);
            }
        } else {
            let spilled = std::mem::take(&mut self.spill);
            self.scan_chunk(&spilled, sink);
            self.spill = spilled;
            self.spill.clear();
        }
    }

    fn scan_chunk(&mut self, text: &str, sink: &mut impl FnMut(Segment<'_>)) {
        let mut pos = 0usize;
        while pos < text.len() {
            if self.in_call {
                match self.scan_call(&text[pos..], sink) {
                    Some(consumed) => {
                        pos += consumed;
                        continue;
                    }
                    None => return,
                }
            }
            if self.maybe_bare {
                let rem = &text[pos..];
                let first_non_ws = self
                    .buf_str()
                    .trim_start()
                    .chars()
                    .next()
                    .or_else(|| rem.trim_start().chars().next());
                match first_non_ws {
                    None => {
                        self.push_buf(rem);
                        return;
                    }
                    Some('{' | '[') => {
                        self.push_buf(rem);
                        return;
                    }
                    Some(_) => {
                        self.maybe_bare = false;
                        self.flush_bare_whitespace(sink);
                        continue;
                    }
                }
            }
            if !self.buf_is_empty() {
                self.flush_bare_whitespace(sink);
                continue;
            }
            if self.prefix_len == 0 {
                let rem = &text[pos..];
                match rem.find(self.start) {
                    Some(at) => {
                        if at > 0 {
                            sink(Segment::Text(&rem[..at]));
                        }
                        pos += at + self.start.len();
                        self.in_call = true;
                    }
                    None => {
                        let keep = partial_suffix(rem, self.start);
                        let ready = rem.len() - keep;
                        if ready > 0 {
                            sink(Segment::Text(&rem[..ready]));
                        }
                        self.prefix_len = keep;
                        return;
                    }
                }
            } else {
                let start_bytes = self.start.as_bytes();
                let text_bytes = text.as_bytes();
                while pos < text_bytes.len()
                    && self.prefix_len < start_bytes.len()
                    && text_bytes[pos] == start_bytes[self.prefix_len]
                {
                    pos += 1;
                    self.prefix_len += 1;
                }
                if self.prefix_len == start_bytes.len() {
                    self.prefix_len = 0;
                    self.in_call = true;
                    continue;
                }
                if pos == text_bytes.len() {
                    return;
                }
                let next_byte = text_bytes[pos];
                let new_len = fallback_prefix(start_bytes, self.prefix_len, next_byte);
                if new_len > 0 {
                    let emit = self.prefix_len + 1 - new_len;
                    sink(Segment::Text(&self.start[..emit]));
                    self.prefix_len = new_len;
                    pos += 1;
                } else {
                    sink(Segment::Text(&self.start[..self.prefix_len]));
                    self.prefix_len = 0;
                }
            }
        }
    }

    /// Scan `rem` while inside an open call. Returns `Some(consumed)` when the
    /// call closed (so the caller continues scanning `&rem[consumed..]`), or
    /// `None` when the call remains open after consuming all of `rem`.
    fn scan_call(&mut self, rem: &str, sink: &mut impl FnMut(Segment<'_>)) -> Option<usize> {
        let Some(end) = self.end else {
            self.push_buf(rem);
            return None;
        };
        if self.buf_is_empty() {
            return match rem.find(end) {
                Some(at) => {
                    sink(Segment::Block(&rem[..at]));
                    self.in_call = false;
                    Some(at + end.len())
                }
                None => {
                    self.push_buf(rem);
                    None
                }
            };
        }
        // Check for `end` straddling the boundary between `buf` and `rem`.
        let end_bytes = end.as_bytes();
        let buf_bytes = self.buf_str().as_bytes();
        let rem_bytes = rem.as_bytes();
        let max_k = end_bytes.len().saturating_sub(1).min(buf_bytes.len());
        for k in (1..=max_k).rev() {
            let need = end_bytes.len() - k;
            if need <= rem_bytes.len()
                && buf_bytes.ends_with(&end_bytes[..k])
                && rem_bytes.starts_with(&end_bytes[k..])
            {
                let body_len = buf_bytes.len() - k;
                sink(Segment::Block(&self.buf_str()[..body_len]));
                self.clear_buf();
                self.in_call = false;
                return Some(need);
            }
        }
        match rem.find(end) {
            Some(at) => {
                self.push_buf(&rem[..at]);
                sink(Segment::Block(self.buf_str()));
                self.clear_buf();
                self.in_call = false;
                Some(at + end.len())
            }
            None => {
                self.push_buf(rem);
                None
            }
        }
    }
}

/// Length of the longest proper prefix of `marker` matching a suffix of
/// `&marker[..prefix_len]` followed by `next_byte`.
fn fallback_prefix(marker: &[u8], prefix_len: usize, next_byte: u8) -> usize {
    for cand in (1..=prefix_len).rev() {
        if marker[cand - 1] == next_byte
            && marker[..cand - 1] == marker[prefix_len - (cand - 1)..prefix_len]
        {
            return cand;
        }
    }
    0
}

/// The length of the longest suffix of `text` that is a proper prefix of
/// `marker`.
fn partial_suffix(text: &str, marker: &str) -> usize {
    let max = marker.len().saturating_sub(1).min(text.len());
    let tb = text.as_bytes();
    let mb = marker.as_bytes();
    (1..=max)
        .rev()
        .find(|&n| tb.ends_with(&mb[..n]))
        .unwrap_or(0)
}

// ────────────────────────────────────────────────────────────────────────────
// True incremental tool-call name/argument streaming
// ────────────────────────────────────────────────────────────────────────────

/// An incremental event emitted while a tool call block is still arriving.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IncrementalToolEvent {
    /// Plain assistant text outside any tool call.
    Text(String),
    /// Emitted once per call as soon as its function `name` completes.
    CallStart { index: usize, name: String },
    /// Emitted incrementally as raw JSON argument bytes arrive inside the call.
    CallArgDelta { index: usize, delta: String },
    /// Emitted when the call block closes.
    CallEnd { index: usize },
}

/// A live-extracted view of an eligible open JSON-argument tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LiveCallParts<'a> {
    pub name: String,
    /// Raw JSON argument object prefix starting at `{`, if present.
    pub args_prefix: Option<&'a str>,
    /// Whether the closing `}` of the argument object has arrived.
    pub args_closed: bool,
}

/// Strict prefix validity state for an argument object when grammar-constrained
/// decoding is not active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArgPrefixState {
    /// Not enough bytes yet (e.g. just `{` or `{  `).
    Undecided,
    /// Strictly valid JSON object prefix (`{}` or `{"...` with valid syntax so far).
    Valid,
    /// Invalid strict JSON (e.g. single quotes, unquoted keys, Python literals,
    /// raw control chars inside strings) — buffer for repair fallback.
    Invalid,
}

/// Pure-`std` incremental extractor for open JSON (`{"name": ..., "arguments": {...}}`)
/// and Llama 3 (`{"name": ..., "parameters": {...}}`) / Mistral `NAME[ARGS]{...}`
/// tool calls so streaming endpoints emit `name` and argument deltas live without
/// buffering the whole call or replaying synthetic 64-byte chunks after completion.
#[derive(Debug)]
pub struct IncrementalToolCallStream {
    format: ToolFormat,
    scanner: ToolScanner,
    next_index: usize,
    active_index: Option<usize>,
    emitted_name: bool,
    /// Byte offset inside the open call's argument value already emitted.
    arg_emitted_len: usize,
}

impl IncrementalToolCallStream {
    /// Create a new incremental streamer for `format`.
    pub fn new(format: ToolFormat) -> Self {
        Self {
            format,
            scanner: ToolScanner::new(format),
            next_index: 0,
            active_index: None,
            emitted_name: false,
            arg_emitted_len: 0,
        }
    }

    /// Feed a newly decoded chunk of assistant text and return incremental events.
    pub fn push(&mut self, text: &str) -> Vec<IncrementalToolEvent> {
        let mut out = Vec::new();
        let mut closed_blocks = Vec::new();
        self.scanner.push(text, |seg| match seg {
            Segment::Text(t) if !t.is_empty() => {
                out.push(IncrementalToolEvent::Text(t.to_owned()));
            }
            Segment::Block(b) => closed_blocks.push(b.to_owned()),
            _ => {}
        });

        // Flush any closed blocks first, finalizing their remaining argument tail.
        for block in closed_blocks {
            self.emit_progress(&block, true, &mut out);
            if let Some(idx) = self.active_index.take() {
                out.push(IncrementalToolEvent::CallEnd { index: idx });
            }
            self.emitted_name = false;
            self.arg_emitted_len = 0;
        }

        // If another call is currently open, emit live name/argument progress!
        if let Some(open) = self.scanner.open_call_buf().map(str::to_owned) {
            self.emit_progress(&open, false, &mut out);
        }
        out
    }

    /// Flush any remaining text or open call when the reply ends.
    pub fn finish(&mut self) -> Vec<IncrementalToolEvent> {
        let mut out = Vec::new();
        let mut tail_blocks = Vec::new();
        self.scanner.finish(|seg| match seg {
            Segment::Text(t) => {
                if !t.is_empty() {
                    out.push(IncrementalToolEvent::Text(t.to_owned()));
                }
            }
            Segment::Block(b) => tail_blocks.push(b.to_owned()),
            // Never emit CallStart for unverified bare JSON without checking
            // `tools.offers(&name)`. Callers with a `ToolSet` use `ToolStream`.
            Segment::Bare(b) => {
                if !b.is_empty() {
                    out.push(IncrementalToolEvent::Text(b.to_owned()));
                }
            }
        });
        for block in tail_blocks {
            self.emit_progress(&block, true, &mut out);
            if let Some(idx) = self.active_index.take() {
                out.push(IncrementalToolEvent::CallEnd { index: idx });
            }
            self.emitted_name = false;
            self.arg_emitted_len = 0;
        }
        out
    }

    fn emit_progress(&mut self, buf: &str, final_flush: bool, out: &mut Vec<IncrementalToolEvent>) {
        let Some(parts) = extract_live_call_parts(self.format, buf, final_flush) else {
            return;
        };
        if !self.emitted_name {
            let idx = self.next_index;
            self.next_index += 1;
            self.active_index = Some(idx);
            self.emitted_name = true;
            self.arg_emitted_len = 0;
            out.push(IncrementalToolEvent::CallStart {
                index: idx,
                name: parts.name,
            });
        }
        let Some(idx) = self.active_index else {
            return;
        };
        if let Some(args_slice) = parts.args_prefix
            && args_slice.len() > self.arg_emitted_len
        {
            let start = self.arg_emitted_len;
            let mut end = args_slice.len();
            while end > start && !args_slice.is_char_boundary(end) {
                end -= 1;
            }
            if end > start {
                let delta = &args_slice[start..end];
                self.arg_emitted_len = end;
                out.push(IncrementalToolEvent::CallArgDelta {
                    index: idx,
                    delta: delta.to_owned(),
                });
            }
        }
    }
}

/// Extract live `(name, args_prefix, args_closed)` for JSON-argument formats
/// eligible for incremental streaming:
/// - `Hermes` / `Inkling2` single JSON call object (not Qwen XML or arrays)
/// - `Llama3` JSON call object (recognizing `"parameters"`, `"arguments"`, `"args"`)
/// - `Mistral` `NAME[ARGS]{...}` (not JSON array format)
///
/// `QwenXml`, `Gemma4`, Mistral arrays, and `Harmony` return `None` so they
/// remain on buffered `Piece::ToolCall`.
pub(crate) fn extract_live_call_parts<'a>(
    format: ToolFormat,
    buf: &'a str,
    final_flush: bool,
) -> Option<LiveCallParts<'a>> {
    match format {
        ToolFormat::QwenXml | ToolFormat::Gemma4 | ToolFormat::Harmony => None,
        ToolFormat::Mistral => extract_mistral_args_parts(buf, final_flush),
        ToolFormat::Hermes | ToolFormat::Inkling2 | ToolFormat::Llama3 => {
            let trimmed = buf.trim_start();
            if trimmed.starts_with("<function=") || !trimmed.starts_with('{') {
                return None;
            }
            if find_top_level_object_key_value(trimmed, &["tool_calls"]).is_some() {
                return None;
            }
            let name = extract_json_object_name(trimmed)?;
            let arg_keys: &[&str] = match format {
                ToolFormat::Llama3 => &["parameters", "arguments", "args"],
                _ => &["arguments", "parameters", "args"],
            };
            let (args_prefix, args_closed) =
                match find_top_level_object_key_value(trimmed, arg_keys) {
                    Some(val) => match slice_json_object_prefix(val, final_flush) {
                        Some((s, closed)) => (Some(s), closed),
                        None => (None, false),
                    },
                    None => (None, false),
                };
            Some(LiveCallParts {
                name,
                args_prefix,
                args_closed,
            })
        }
    }
}

/// After a live-streamed `Llama3` or `Mistral` call closes inside a block whose
/// format has `end() == None`, return any trailing non-empty call text that
/// followed the first closed `{...}` object.
pub(crate) fn trailing_after_first_live_call(format: ToolFormat, buf: &str) -> Option<&str> {
    match format {
        ToolFormat::Llama3 => {
            let trimmed = buf.trim_start();
            let end = json_object_end(trimmed)?;
            let rest =
                trimmed[end + 1..].trim_start_matches(|c: char| c.is_whitespace() || c == ';');
            (!rest.is_empty()).then_some(rest)
        }
        ToolFormat::Mistral => {
            let trimmed = buf.trim_start();
            let (_, after_args) = trimmed.split_once("[ARGS]")?;
            let val = after_args.trim_start();
            let end = json_object_end(val)?;
            let rest = val[end + 1..].trim_start();
            let rest = rest
                .strip_prefix("[TOOL_CALLS]")
                .unwrap_or(rest)
                .trim_start();
            (!rest.is_empty()).then_some(rest)
        }
        _ => None,
    }
}

fn extract_mistral_args_parts(buf: &str, final_flush: bool) -> Option<LiveCallParts<'_>> {
    let trimmed = buf.trim_start();
    if trimmed.starts_with('[') || trimmed.starts_with('{') || trimmed.starts_with("```") {
        return None;
    }
    let (name_raw, after_args) = trimmed.split_once("[ARGS]")?;
    let name = name_raw.trim();
    if name.is_empty() || name.contains("[TOOL_CALLS]") {
        return None;
    }
    let val = after_args.trim_start();
    let (args_prefix, args_closed) = match slice_json_object_prefix(val, final_flush) {
        Some((s, closed)) => (Some(s), closed),
        None => (None, false),
    };
    Some(LiveCallParts {
        name: name.to_owned(),
        args_prefix,
        args_closed,
    })
}

/// Find a top-level string value of `"name"` inside a JSON object `trimmed`.
fn extract_json_object_name(trimmed: &str) -> Option<String> {
    let after_colon = find_top_level_object_key_value(trimmed, &["name"])?;
    let after_quote = after_colon.strip_prefix('"')?;
    let mut name = String::new();
    let mut chars = after_quote.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return (!name.is_empty()).then_some(name),
            '\\' => {
                let esc = chars.next()?;
                name.push(esc);
            }
            other => name.push(other),
        }
    }
    None
}

/// Locate the slice right after `:` (trimmed of leading whitespace) for the
/// first matching top-level (depth-1) double-quoted key in JSON object `obj`.
fn find_top_level_object_key_value<'a>(obj: &'a str, keys: &[&str]) -> Option<&'a str> {
    let bytes = obj.as_bytes();
    if bytes.first() != Some(&b'{') {
        return None;
    }
    let mut i = 1usize;
    let mut depth = 1usize;
    while i < bytes.len() {
        // Skip whitespace at depth 1.
        if depth == 1 {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                return None;
            }
            if bytes[i] == b'"' {
                let key_start = i + 1;
                i += 1;
                let mut esc = false;
                while i < bytes.len() {
                    let b = bytes[i];
                    if esc {
                        esc = false;
                    } else if b == b'\\' {
                        esc = true;
                    } else if b == b'"' {
                        break;
                    }
                    i += 1;
                }
                if i >= bytes.len() {
                    return None;
                }
                let key_str = &obj[key_start..i];
                i += 1; // past closing quote
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i >= bytes.len() || bytes[i] != b':' {
                    return None;
                }
                i += 1; // past ':'
                let after_colon = obj[i..].trim_start();
                if keys.contains(&key_str) {
                    return (!after_colon.is_empty()).then_some(after_colon);
                }
                // Skip this field's value until next top-level ',' or '}'.
                let val_offset = obj.len() - after_colon.len();
                i = val_offset;
                let mut in_str = false;
                let mut str_esc = false;
                while i < bytes.len() {
                    let b = bytes[i];
                    if in_str {
                        if str_esc {
                            str_esc = false;
                        } else if b == b'\\' {
                            str_esc = true;
                        } else if b == b'"' {
                            in_str = false;
                        }
                    } else {
                        match b {
                            b'"' => in_str = true,
                            b'{' | b'[' => depth += 1,
                            b'}' | b']' => {
                                depth -= 1;
                                if depth == 0 {
                                    return None;
                                }
                            }
                            b',' if depth == 1 => {
                                i += 1;
                                break;
                            }
                            _ => {}
                        }
                    }
                    i += 1;
                }
                continue;
            }
            return None;
        }
        i += 1;
    }
    None
}

/// Byte index of the closing `}` matching the opening `{` at byte 0 of `s`.
fn json_object_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Extract the currently available prefix of a JSON object argument value
/// starting at `{`. Returns `(slice, closed)` and holds back a trailing
/// dangling backslash escape while `!final_flush`.
fn slice_json_object_prefix(after_colon: &str, final_flush: bool) -> Option<(&str, bool)> {
    if !after_colon.starts_with('{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in after_colon.as_bytes().iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some((&after_colon[..=i], true));
                }
            }
            _ => {}
        }
    }
    if final_flush {
        Some((after_colon, false))
    } else if esc {
        let safe_end = after_colon.len().saturating_sub(1);
        Some((&after_colon[..safe_end], false))
    } else {
        Some((after_colon, false))
    }
}

/// Validate that a raw argument object prefix starts with strictly valid JSON
/// (`{` followed by either `}` or standard `"` keys and valid JSON tokens so
/// far) before emitting the first irreversible `ToolCallArgDelta`.
pub(crate) fn check_json_object_prefix(prefix: &str, final_flush: bool) -> ArgPrefixState {
    #[derive(Clone, Copy)]
    enum Ctx {
        ObjExpectKeyOrEnd,
        ObjExpectKey,
        ObjExpectColon,
        ObjExpectCommaOrEnd,
        ArrExpectValOrEnd,
        ArrExpectVal,
        ArrExpectCommaOrEnd,
    }
    #[derive(Clone, Copy)]
    enum Literal {
        True(usize),
        False(usize),
        Null(usize),
    }

    let bytes = prefix.as_bytes();
    let mut i = 0usize;
    let mut stack: Vec<Ctx> = Vec::new();
    let mut seen_key_or_close = false;
    let mut in_str = false;
    let mut str_esc = false;
    let mut str_is_key = false;
    let mut num_state = false;
    let mut lit: Option<Literal> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if str_esc {
                match b {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u' => {
                        str_esc = false;
                    }
                    _ => return ArgPrefixState::Invalid,
                }
            } else if b == b'\\' {
                str_esc = true;
            } else if b == b'"' {
                in_str = false;
                if str_is_key {
                    str_is_key = false;
                    if let Some(top) = stack.last_mut() {
                        *top = Ctx::ObjExpectColon;
                    }
                }
            } else if b < 0x20 {
                // Unescaped control character (e.g. raw newline) in JSON string.
                return ArgPrefixState::Invalid;
            }
            i += 1;
            continue;
        }
        if let Some(active_lit) = lit {
            let expected = match active_lit {
                Literal::True(_) => b"true".as_slice(),
                Literal::False(_) => b"false".as_slice(),
                Literal::Null(_) => b"null".as_slice(),
            };
            let pos = match active_lit {
                Literal::True(p) | Literal::False(p) | Literal::Null(p) => p,
            };
            if b == expected[pos] {
                if pos + 1 == expected.len() {
                    lit = None;
                } else {
                    lit = Some(match active_lit {
                        Literal::True(_) => Literal::True(pos + 1),
                        Literal::False(_) => Literal::False(pos + 1),
                        Literal::Null(_) => Literal::Null(pos + 1),
                    });
                }
                i += 1;
                continue;
            }
            return ArgPrefixState::Invalid;
        }
        if num_state {
            match b {
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-' => {
                    i += 1;
                    continue;
                }
                _ => {
                    num_state = false;
                }
            }
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if stack.is_empty() {
            if !seen_key_or_close && b == b'{' {
                stack.push(Ctx::ObjExpectKeyOrEnd);
                i += 1;
                continue;
            }
            return ArgPrefixState::Invalid;
        }
        let top = *stack.last().expect("non-empty");
        match top {
            Ctx::ObjExpectKeyOrEnd => match b {
                b'}' => {
                    stack.pop();
                    seen_key_or_close = true;
                }
                b'"' => {
                    seen_key_or_close = true;
                    in_str = true;
                    str_is_key = true;
                }
                _ => return ArgPrefixState::Invalid,
            },
            Ctx::ObjExpectKey => match b {
                b'"' => {
                    in_str = true;
                    str_is_key = true;
                }
                _ => return ArgPrefixState::Invalid,
            },
            Ctx::ObjExpectColon => {
                if b != b':' {
                    return ArgPrefixState::Invalid;
                }
                if let Some(slot) = stack.last_mut() {
                    *slot = Ctx::ObjExpectCommaOrEnd;
                }
                i += 1;
                // Parse the start of the value right after ':'.
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i >= bytes.len() {
                    break;
                }
                match bytes[i] {
                    b'"' => in_str = true,
                    b'{' => stack.push(Ctx::ObjExpectKeyOrEnd),
                    b'[' => stack.push(Ctx::ArrExpectValOrEnd),
                    b'-' | b'0'..=b'9' => num_state = true,
                    b't' => lit = Some(Literal::True(1)),
                    b'f' => lit = Some(Literal::False(1)),
                    b'n' => lit = Some(Literal::Null(1)),
                    _ => return ArgPrefixState::Invalid,
                }
            }
            Ctx::ObjExpectCommaOrEnd => match b {
                b',' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ObjExpectKey;
                    }
                }
                b'}' => {
                    stack.pop();
                }
                _ => return ArgPrefixState::Invalid,
            },
            Ctx::ArrExpectValOrEnd => match b {
                b']' => {
                    stack.pop();
                }
                b'"' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    in_str = true;
                }
                b'{' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    stack.push(Ctx::ObjExpectKeyOrEnd);
                }
                b'[' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    stack.push(Ctx::ArrExpectValOrEnd);
                }
                b'-' | b'0'..=b'9' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    num_state = true;
                }
                b't' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    lit = Some(Literal::True(1));
                }
                b'f' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    lit = Some(Literal::False(1));
                }
                b'n' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    lit = Some(Literal::Null(1));
                }
                _ => return ArgPrefixState::Invalid,
            },
            Ctx::ArrExpectVal => match b {
                b'"' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    in_str = true;
                }
                b'{' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    stack.push(Ctx::ObjExpectKeyOrEnd);
                }
                b'[' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    stack.push(Ctx::ArrExpectValOrEnd);
                }
                b'-' | b'0'..=b'9' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    num_state = true;
                }
                b't' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    lit = Some(Literal::True(1));
                }
                b'f' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    lit = Some(Literal::False(1));
                }
                b'n' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectCommaOrEnd;
                    }
                    lit = Some(Literal::Null(1));
                }
                _ => return ArgPrefixState::Invalid,
            },
            Ctx::ArrExpectCommaOrEnd => match b {
                b',' => {
                    if let Some(slot) = stack.last_mut() {
                        *slot = Ctx::ArrExpectVal;
                    }
                }
                b']' => {
                    stack.pop();
                }
                _ => return ArgPrefixState::Invalid,
            },
        }
        i += 1;
    }

    if seen_key_or_close {
        ArgPrefixState::Valid
    } else if final_flush {
        ArgPrefixState::Invalid
    } else {
        ArgPrefixState::Undecided
    }
}

/// Extract the currently available prefix of a JSON call's `"arguments"`,
/// `"parameters"` (Llama 3), or `"args"` value. Holds back trailing partial
/// escape sequences while `!final_flush` so emitted deltas stay valid UTF-8 and clean.
#[cfg(test)]
fn extract_arguments_prefix(buf: &str, final_flush: bool) -> Option<&str> {
    let after_key = if let Some(pos) = buf.find("\"arguments\"") {
        &buf[pos + "\"arguments\"".len()..]
    } else if let Some(pos) = buf.find("\"parameters\"") {
        &buf[pos + "\"parameters\"".len()..]
    } else {
        let pos = buf.find("\"args\"")?;
        &buf[pos + "\"args\"".len()..]
    };
    let after_colon = after_key.trim_start().strip_prefix(':')?.trim_start();
    if !after_colon.starts_with('{') && !after_colon.starts_with('[') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let bytes = after_colon.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&after_colon[..=i]);
                }
            }
            _ => {}
        }
    }
    if final_flush {
        Some(after_colon)
    } else if esc {
        // Hold back a dangling backslash escape until the next token arrives.
        let safe_end = after_colon.len().saturating_sub(1);
        Some(&after_colon[..safe_end])
    } else {
        Some(after_colon)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_tool_call_stream_emits_name_and_args_live_before_close() {
        let mut stream = IncrementalToolCallStream::new(ToolFormat::Hermes);
        let e1 = stream.push("Sure, calling: <tool_call>{\"name\":\"get_we");
        assert_eq!(
            e1,
            vec![IncrementalToolEvent::Text("Sure, calling: ".to_owned())]
        );

        let e2 = stream.push("ather\",\"arguments\":{\"city\":\"San ");
        assert!(
            e2.iter().any(
                |e| matches!(e, IncrementalToolEvent::CallStart { index: 0, name } if name == "get_weather")
            ),
            "expected CallStart before closing tag, got {e2:?}"
        );
        assert!(
            e2.iter()
                .any(|e| matches!(e, IncrementalToolEvent::CallArgDelta { index: 0, delta } if delta.contains("San"))),
            "expected live CallArgDelta before closing tag, got {e2:?}"
        );

        let e3 = stream.push("Francisco\"}}</tool_call> done!");
        assert!(
            e3.iter().any(
                |e| matches!(e, IncrementalToolEvent::CallArgDelta { index: 0, delta } if delta.contains("Francisco"))
            ),
            "expected remaining argument delta, got {e3:?}"
        );
        assert!(e3.contains(&IncrementalToolEvent::CallEnd { index: 0 }));
        assert!(e3.contains(&IncrementalToolEvent::Text(" done!".to_owned())));
        assert!(stream.finish().is_empty());
    }

    #[test]
    fn extract_arguments_prefix_supports_llama3_parameters() {
        let buf = r#"{"name":"get_weather","parameters":{"city":"SF","unit":"c"}}"#;
        assert_eq!(
            extract_arguments_prefix(buf, false),
            Some(r#"{"city":"SF","unit":"c"}"#)
        );
    }

    #[test]
    fn llama3_live_stream_emits_parameters_and_ignores_bare_json() {
        let mut stream = IncrementalToolCallStream::new(ToolFormat::Llama3);
        let e1 = stream.push("<|python_tag|>{\"name\":\"lookup\",\"parameters\":{\"q\":\"ru");
        assert!(
            e1.iter().any(
                |e| matches!(e, IncrementalToolEvent::CallStart { name, .. } if name == "lookup")
            ),
            "expected CallStart, got {e1:?}"
        );
        assert!(
            e1.iter().any(|e| matches!(e, IncrementalToolEvent::CallArgDelta { delta, .. } if delta.contains("ru"))),
            "expected live CallArgDelta, got {e1:?}"
        );
        let e2 = stream.push("st\"}}");
        assert!(
            e2.iter().any(|e| matches!(e, IncrementalToolEvent::CallArgDelta { delta, .. } if delta.contains("st"))),
            "got {e2:?}"
        );
        assert!(
            stream
                .finish()
                .contains(&IncrementalToolEvent::CallEnd { index: 0 })
        );

        // Bare JSON without `<|python_tag|>` must never emit CallStart without ToolSet verification.
        let mut bare = IncrementalToolCallStream::new(ToolFormat::Llama3);
        assert!(
            bare.push("{\"name\":\"Alice\",\"parameters\":{\"x\":1}}")
                .is_empty()
        );
        let fin = bare.finish();
        assert_eq!(
            fin,
            vec![IncrementalToolEvent::Text(
                "{\"name\":\"Alice\",\"parameters\":{\"x\":1}}".to_owned()
            )]
        );
    }

    #[test]
    fn non_json_formats_and_mistral_arrays_do_not_emit_live() {
        for (fmt, payload) in [
            (
                ToolFormat::QwenXml,
                "<tool_call><function=f><parameter=a>1</parameter></function>",
            ),
            (ToolFormat::Gemma4, "<|tool_call>call:f{a:1}"),
            (
                ToolFormat::Mistral,
                "[TOOL_CALLS][{\"name\":\"f\",\"arguments\":{\"a\":1",
            ),
            (
                ToolFormat::Harmony,
                "<|channel|>commentary to=functions.f <|message|>{\"a\":1",
            ),
        ] {
            let mut stream = IncrementalToolCallStream::new(fmt);
            let evs = stream.push(payload);
            assert!(
                evs.iter()
                    .all(|e| !matches!(e, IncrementalToolEvent::CallStart { .. })),
                "expected no live CallStart for {fmt:?}, got {evs:?}"
            );
        }
    }

    #[test]
    fn check_json_object_prefix_validates_strict_json_starts() {
        assert_eq!(
            check_json_object_prefix("{", false),
            ArgPrefixState::Undecided
        );
        assert_eq!(
            check_json_object_prefix("{  ", false),
            ArgPrefixState::Undecided
        );
        assert_eq!(check_json_object_prefix("{", true), ArgPrefixState::Invalid);
        assert_eq!(check_json_object_prefix("{}", false), ArgPrefixState::Valid);
        assert_eq!(
            check_json_object_prefix("{\"city\":\"SF", false),
            ArgPrefixState::Valid
        );
        assert_eq!(
            check_json_object_prefix("{city:\"SF\"}", false),
            ArgPrefixState::Invalid
        );
        assert_eq!(
            check_json_object_prefix("{'city':'SF'}", false),
            ArgPrefixState::Invalid
        );
        assert_eq!(
            check_json_object_prefix("{\"ok\":True}", false),
            ArgPrefixState::Invalid
        );
        assert_eq!(
            check_json_object_prefix("{\"a\":\"line1\nline2\"}", false),
            ArgPrefixState::Invalid
        );
    }

    #[test]
    fn mistral_args_syntax_streams_live() {
        let mut stream = IncrementalToolCallStream::new(ToolFormat::Mistral);
        let e1 = stream.push("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Tok");
        assert!(
            e1.iter().any(|e| matches!(e, IncrementalToolEvent::CallStart { name, .. } if name == "get_weather")),
            "got {e1:?}"
        );
        assert!(
            e1.iter().any(|e| matches!(e, IncrementalToolEvent::CallArgDelta { delta, .. } if delta.contains("Tok"))),
            "got {e1:?}"
        );
        let e2 = stream.push("yo\"}");
        assert!(
            e2.iter().any(|e| matches!(e, IncrementalToolEvent::CallArgDelta { delta, .. } if delta.contains("yo"))),
            "got {e2:?}"
        );
        assert!(
            stream
                .finish()
                .contains(&IncrementalToolEvent::CallEnd { index: 0 })
        );
    }
}
