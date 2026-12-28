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

/// Pure-`std` incremental extractor for open JSON (`{"name": ..., "arguments": {...}}`)
/// and Qwen-XML (`<function=NAME>...`) tool calls so streaming endpoints emit
/// `name` and argument deltas live without buffering the whole call or replaying
/// synthetic 64-byte chunks after completion.
#[derive(Debug)]
pub struct IncrementalToolCallStream {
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
            Segment::Block(b) | Segment::Bare(b) => tail_blocks.push(b.to_owned()),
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
        if !self.emitted_name {
            if let Some(name) = extract_complete_name(buf) {
                let idx = self.next_index;
                self.next_index += 1;
                self.active_index = Some(idx);
                self.emitted_name = true;
                self.arg_emitted_len = 0;
                out.push(IncrementalToolEvent::CallStart { index: idx, name });
            } else {
                return;
            }
        }
        let Some(idx) = self.active_index else {
            return;
        };
        if let Some(args_slice) = extract_arguments_prefix(buf, final_flush)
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

/// Extract a completed `"name": "..."` or `<function=NAME>` value from a
/// partial tool-call body.
fn extract_complete_name(buf: &str) -> Option<String> {
    let trimmed = buf.trim_start();
    if let Some(rest) = trimmed.strip_prefix("<function=") {
        let end = rest.find('>')?;
        let name = rest[..end].trim();
        return (!name.is_empty()).then(|| name.to_owned());
    }
    let key_idx = buf.find("\"name\"")?;
    let after_key = buf[key_idx + "\"name\"".len()..].trim_start();
    let after_colon = after_key.strip_prefix(':')?.trim_start();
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

/// Extract the currently available prefix of a JSON call's `"arguments"` (or
/// `"args"`) value. Holds back trailing partial escape sequences while
/// `!final_flush` so emitted deltas stay valid UTF-8 and clean.
fn extract_arguments_prefix(buf: &str, final_flush: bool) -> Option<&str> {
    let after_key = if let Some(pos) = buf.find("\"arguments\"") {
        &buf[pos + "\"arguments\"".len()..]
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
}
