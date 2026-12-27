//! Shared SSE helpers for the OpenAI + Anthropic streaming endpoints.
//!
//! BPE tokenisers can split a multi-byte UTF-8 codepoint across two tokens
//! — emitting each `Tokenizer::decode(&[token])` independently would send
//! invalid `\xNN` byte sequences to the client, which most HTTP/SSE
//! consumers reject. [`IncrementalDecoder`] decodes a window of the newest
//! tokens as a unit and emits only the text confirmed complete.

use std::sync::Arc;

/// Start looking for a confirmed prefix after this many tokens ending in U+FFFD.
const MAX_FFFD_HOLD_TOKENS: usize = 8;

/// Maximum number of tokens buffered in a `HarmonyDecoder` header before
/// discarding the oversized message.
const MAX_HARMONY_HEADER_TOKENS: usize = 256;

/// Maximum bytes buffered in a `HarmonyDecoder` function call body before
/// discarding the oversized message.
const MAX_HARMONY_CALL_TEXT_BYTES: usize = 256 * 1024;

/// Stateful decoder that turns a per-token event stream into UTF-8-safe
/// text deltas.
///
/// Typical use:
///
/// ```text
/// use std::sync::Arc;
/// use pmetal_serve::sse::IncrementalDecoder;
///
/// // On each TokenEvent::Token:
/// let mut dec: IncrementalDecoder<()> = IncrementalDecoder::new(tokenizer);
/// for &token_id in tokens {
///     let delta = dec.push(token_id);
///     if !delta.is_empty() {
///         emit_content_delta(delta);
///     }
/// }
/// // On TokenEvent::Done:
/// let tail = dec.flush();
/// if !tail.is_empty() {
///     emit_content_delta(tail);
/// }
/// ```
///
/// Byte decoders only need bytes since the last complete emission. For
/// contextual tokenizers the window starts at the last emission (the
/// context that makes their text decode as it does in the full sequence) and
/// ends at the newest token, so a step costs the same at the thirty-thousandth
/// token as at the first. Text is held back while the window ends in a
/// partial UTF-8 sequence (U+FFFD); [`flush`](Self::flush) releases it.
///
/// Streaming logprobs use `push_with_aux` / `flush_aux` to keep an arbitrary
/// per-token payload aligned with the text deltas: tokens that don't yet
/// emit text (mid-codepoint) park their payload in the pending queue;
/// when a later token confirms the codepoint, the drained queue is
/// returned alongside the new text.
pub struct IncrementalDecoder<Aux = ()> {
    tokenizer: Arc<pmetal_data::Tokenizer>,
    /// Keep special tokens in the text (tool-call protocols are written in
    /// them) instead of skipping them.
    keep_special: bool,
    /// Only the previous emission (for decoder context) and unconfirmed tokens.
    buffer: Vec<u32>,
    /// Number of context tokens at the front of the window.
    context_len: usize,
    raw_bytes: bool,
    /// Per-token aux payloads waiting for their emission boundary.
    pending_aux: Vec<(usize, Aux)>,
}

impl<Aux> IncrementalDecoder<Aux> {
    /// Create a new decoder that decodes tokens against `tokenizer`.
    pub fn new(tokenizer: Arc<pmetal_data::Tokenizer>) -> Self {
        Self {
            raw_bytes: tokenizer.inner().decodes_raw_bytes(),
            tokenizer,
            keep_special: false,
            buffer: Vec::new(),
            context_len: 0,
            pending_aux: Vec::new(),
        }
    }

    /// Decode special tokens into the text rather than dropping them.
    #[must_use]
    pub fn keeping_special_tokens(mut self, keep: bool) -> Self {
        self.keep_special = keep;
        self
    }

    /// Push a token and return the newly confirmed text prefix. Returns an
    /// empty string when the decoder is still mid-codepoint — callers
    /// should skip emitting an SSE frame in that case.
    pub fn push(&mut self, token_id: u32) -> String {
        self.buffer.push(token_id);
        self.consume_newly_decoded(false)
    }

    /// Push a token with an optional aux payload. Returns the newly
    /// confirmed text prefix and the per-token aux payloads aligned with
    /// the tokens that contributed to that text. When the decoder is still
    /// mid-codepoint, returns an empty string + empty Vec — the aux is
    /// queued and will drain on a later boundary.
    fn push_with_aux(&mut self, token_id: u32, aux: Option<Aux>) -> (String, Vec<Aux>) {
        let index = self.buffer.len() - self.context_len;
        self.buffer.push(token_id);
        if let Some(value) = aux {
            self.pending_aux.push((index, value));
        }
        let text = self.consume_newly_decoded(false);
        if text.is_empty() {
            (text, Vec::new())
        } else {
            let emitted = index + 1 - (self.buffer.len() - self.context_len);
            let split = self.pending_aux.partition_point(|(i, _)| *i < emitted);
            let ready = self
                .pending_aux
                .drain(..split)
                .map(|(_, value)| value)
                .collect();
            for (i, _) in &mut self.pending_aux {
                *i -= emitted;
            }
            (text, ready)
        }
    }

    /// Flush any remaining buffered tokens at end-of-stream. Returns an
    /// empty string when every decoded byte has already been emitted.
    pub fn flush(&mut self) -> String {
        self.consume_newly_decoded(true)
    }

    /// Same as [`flush`](Self::flush) but also returns any pending aux
    /// payloads that never got drained because their tokens never produced a
    /// complete codepoint. Callers using
    /// [`push_with_aux`](Self::push_with_aux) should prefer this on the
    /// terminal Done event so no payload is silently dropped.
    pub fn flush_aux(&mut self) -> (String, Vec<Aux>) {
        let text = self.consume_newly_decoded(true);
        let aux = self.pending_aux.drain(..).map(|(_, value)| value).collect();
        (text, aux)
    }

    fn decode(&self, ids: &[u32]) -> String {
        let decoded = if self.keep_special {
            self.tokenizer.decode_with_special_tokens(ids)
        } else {
            self.tokenizer.decode(ids)
        };
        decoded.unwrap_or_default()
    }

    /// The text the window adds to what was emitted, advancing the window
    /// past it. Hold any potentially incomplete trailing codepoint until confirmed.
    fn consume_newly_decoded(&mut self, flush: bool) -> String {
        if self.context_len == self.buffer.len() {
            return String::new();
        }
        let emitted_len = if self.context_len == 0 {
            0
        } else {
            self.decode(&self.buffer[..self.context_len]).len()
        };
        let mut window = self.decode(&self.buffer);
        let pending_tokens = self.buffer.len() - self.context_len;
        if window.len() <= emitted_len || !window.is_char_boundary(emitted_len) {
            return String::new();
        }
        let mut end = self.buffer.len();
        if !flush && window.ends_with('\u{fffd}') {
            if pending_tokens < MAX_FFFD_HOLD_TOKENS {
                return String::new();
            }
            // The last replacement may still be the start of a multibyte
            // character. Keep at least four tokens of lookahead. Only emit
            // at a token boundary whose decoded prefix is already confirmed.
            let mut confirmed = false;
            for tail in 4..=7 {
                let split = self.buffer.len() - tail;
                let prefix = self.decode(&self.buffer[..split]);
                if prefix.len() > emitted_len
                    && prefix.len() < window.len()
                    && window.starts_with(&prefix)
                    && (!self.raw_bytes
                        || self.decode(&self.buffer[split..]) == window[prefix.len()..])
                {
                    end = split;
                    window.truncate(prefix.len());
                    confirmed = true;
                    break;
                }
            }
            if !confirmed {
                return String::new();
            }
        }
        if self.raw_bytes {
            self.buffer.drain(..end);
            return window;
        }
        // Keep the emitted tokens as decoder context, followed by any tail.
        self.buffer.drain(..self.context_len);
        self.context_len = end - self.context_len;
        window.drain(..emitted_len);
        window
    }
}

/// The text one or more generated tokens added, split into the model's
/// reasoning and its answer.
#[derive(Debug)]
pub struct ChannelDelta<Aux> {
    /// New reasoning text (empty when none).
    pub reasoning: String,
    /// New answer text (empty when none).
    pub content: String,
    /// Aux payloads of the answer tokens behind `content`.
    pub aux: Vec<Aux>,
    /// Tool calls the decoder itself finished (Harmony messages addressed to
    /// a function); a decoder that leaves calls in the text leaves this empty.
    pub calls: Vec<crate::tools::ParsedCall>,
}

/// An [`IncrementalDecoder`] per channel, fed by the
/// [`ReasoningSplitter`](pmetal_data::stream_format::ReasoningSplitter): a
/// chat stream's reasoning and answer come out apart, with the markers
/// between them dropped. Each channel's leading whitespace (the newlines
/// after `<think>` and `</think>`) is dropped too. Aux payloads (logprobs)
/// follow the answer.
pub struct ChannelDecoder<Aux = ()> {
    splitter: pmetal_data::stream_format::ReasoningSplitter,
    reasoning: IncrementalDecoder<()>,
    answer: IncrementalDecoder<Aux>,
    reasoning_started: bool,
    answer_started: bool,
    reasoning_tokens: usize,
}

impl<Aux> ChannelDecoder<Aux> {
    /// A decoder for the tokens generated after `prompt`, whose markers
    /// set the channel generation starts in.
    pub fn new(tokenizer: Arc<pmetal_data::Tokenizer>, prompt: &[u32]) -> Self {
        let mut splitter = pmetal_data::stream_format::ReasoningSplitter::new(&tokenizer);
        splitter.prime(prompt);
        Self {
            splitter,
            reasoning: IncrementalDecoder::new(Arc::clone(&tokenizer)),
            answer: IncrementalDecoder::new(tokenizer),
            reasoning_started: false,
            answer_started: false,
            reasoning_tokens: 0,
        }
    }

    /// Keep special tokens in the answer's text (a tool-call protocol
    /// written in them needs to see them).
    #[must_use]
    pub fn keeping_special_tokens(mut self, keep: bool) -> Self {
        self.answer = self.answer.keeping_special_tokens(keep);
        self
    }

    /// Push a generated token; its optional aux payload is kept when it belongs to
    /// the answer and dropped otherwise.
    fn push_with_aux(&mut self, token_id: u32, aux: Option<Aux>) -> ChannelDelta<Aux> {
        use pmetal_data::stream_format::Route;
        let (reasoning, content, aux) = match self.splitter.route(token_id) {
            Route::Reasoning => {
                self.reasoning_tokens += 1;
                (self.reasoning.push(token_id), String::new(), Vec::new())
            }
            Route::Answer => {
                let (text, aux) = self.answer.push_with_aux(token_id, aux);
                (String::new(), text, aux)
            }
            Route::Markup => (String::new(), String::new(), Vec::new()),
        };
        self.delta(reasoning, content, aux)
    }

    /// Flush both channels at end of stream.
    pub fn flush_aux(&mut self) -> ChannelDelta<Aux> {
        let reasoning = self.reasoning.flush();
        let (content, aux) = self.answer.flush_aux();
        self.delta(reasoning, content, aux)
    }

    /// How many of the tokens pushed were reasoning.
    pub fn reasoning_token_count(&self) -> usize {
        self.reasoning_tokens
    }

    fn delta(&mut self, reasoning: String, content: String, aux: Vec<Aux>) -> ChannelDelta<Aux> {
        ChannelDelta {
            reasoning: trim_channel_start(reasoning, &mut self.reasoning_started),
            content: trim_channel_start(content, &mut self.answer_started),
            aux,
            calls: Vec::new(),
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// gpt-oss: Harmony messages
// ────────────────────────────────────────────────────────────────────────────

/// Where a Harmony stream is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HarmonyState {
    /// Nothing seen: a model that writes its answer with no header.
    Fresh,
    /// After `<|start|>`: the role, up to the channel.
    Role,
    /// After `<|channel|>`: the header, up to `<|message|>`.
    Header,
    /// Inside a message's body.
    Body,
    /// Oversized metadata or tool arguments must never become an answer.
    Discard,
    /// After a message's end, before the next.
    Between,
}

/// What a message's body is.
#[derive(Debug, Clone, PartialEq, Eq)]
enum HarmonyBody {
    Reasoning,
    Content,
    /// Arguments of a call to this function.
    Call(String),
    /// Addressed to a tool the server does not have (a built-in browser).
    Ignored,
}

/// Reads gpt-oss's Harmony messages, which the other decoder cannot: a tool
/// call is a message on the `commentary` channel whose header says who it is
/// for (`<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>
/// {...}<|call|>`), and the header is exactly what a channel splitter drops.
/// `analysis` messages are the reasoning, `final` ones and preambles on
/// `commentary` the answer, a message to `functions.NAME` a call.
pub struct HarmonyDecoder<Aux = ()> {
    tokenizer: Arc<pmetal_data::Tokenizer>,
    start: Option<u32>,
    channel: Option<u32>,
    message: Option<u32>,
    ends: Vec<u32>,
    state: HarmonyState,
    header: Vec<u32>,
    kind: HarmonyBody,
    body: IncrementalDecoder<Aux>,
    call_text: String,
    reasoning_started: bool,
    answer_started: bool,
    reasoning_tokens: usize,
}

impl<Aux> HarmonyDecoder<Aux> {
    pub fn new(tokenizer: Arc<pmetal_data::Tokenizer>) -> Self {
        let id = |name: &str| tokenizer.inner().token_to_id(name);
        Self {
            start: id("<|start|>"),
            channel: id("<|channel|>"),
            message: id("<|message|>"),
            ends: ["<|end|>", "<|call|>", "<|return|>"]
                .iter()
                .filter_map(|n| id(n))
                .collect(),
            state: HarmonyState::Fresh,
            header: Vec::new(),
            kind: HarmonyBody::Content,
            body: IncrementalDecoder::new(Arc::clone(&tokenizer)),
            tokenizer,
            call_text: String::new(),
            reasoning_started: false,
            answer_started: false,
            reasoning_tokens: 0,
        }
    }

    /// How many of the tokens pushed were reasoning.
    pub fn reasoning_token_count(&self) -> usize {
        self.reasoning_tokens
    }

    /// The body kind a header names.
    fn kind_of(&self, header: &[u32]) -> HarmonyBody {
        let text = self
            .tokenizer
            .decode_with_special_tokens(header)
            .unwrap_or_default();
        let channel = text.split_whitespace().next().unwrap_or_default();
        let recipient = text
            .split_whitespace()
            .find_map(|word| word.strip_prefix("to="));
        match (channel, recipient) {
            (_, Some(to)) => match to.strip_prefix("functions.") {
                Some(name) if !name.is_empty() => HarmonyBody::Call(name.to_owned()),
                _ => HarmonyBody::Ignored,
            },
            ("analysis", None) => HarmonyBody::Reasoning,
            _ => HarmonyBody::Content,
        }
    }

    fn open_body(&mut self, kind: HarmonyBody) {
        self.kind = kind;
        self.body = IncrementalDecoder::new(Arc::clone(&self.tokenizer));
        self.call_text.clear();
        self.state = HarmonyState::Body;
    }

    /// Give a body's newly decoded text to where it belongs.
    fn route(&mut self, text: String, aux: Vec<Aux>, delta: &mut ChannelDelta<Aux>) {
        if text.is_empty() {
            return;
        }
        match &self.kind {
            // A step feeds one body token or flushes one message, never both.
            HarmonyBody::Reasoning => {
                delta.reasoning = trim_channel_start(text, &mut self.reasoning_started);
            }
            HarmonyBody::Content => {
                delta.content = trim_channel_start(text, &mut self.answer_started);
                delta.aux = aux;
            }
            HarmonyBody::Call(_) => {
                if self.call_text.len().saturating_add(text.len()) > MAX_HARMONY_CALL_TEXT_BYTES {
                    self.call_text.clear();
                    self.state = HarmonyState::Discard;
                } else {
                    self.call_text.push_str(&text);
                }
            }
            HarmonyBody::Ignored => {}
        }
    }

    /// The message ends: flush its body, and finish a call.
    fn end_message(&mut self, delta: &mut ChannelDelta<Aux>) {
        if self.state != HarmonyState::Body {
            return;
        }
        let (text, aux) = self.body.flush_aux();
        self.route(text, aux, delta);
        if let HarmonyBody::Call(name) = &self.kind {
            if let Some(call) = crate::tools::call_with_arguments(name, &self.call_text) {
                delta.calls.push(call);
            }
        }
        self.call_text.clear();
        self.state = HarmonyState::Between;
    }

    fn push_with_aux(&mut self, token: u32, aux: Option<Aux>) -> ChannelDelta<Aux> {
        let mut delta = ChannelDelta {
            reasoning: String::new(),
            content: String::new(),
            aux: Vec::new(),
            calls: Vec::new(),
        };
        if Some(token) == self.start {
            self.end_message(&mut delta);
            self.state = HarmonyState::Role;
        } else if Some(token) == self.channel {
            self.end_message(&mut delta);
            self.header.clear();
            self.state = HarmonyState::Header;
        } else if self.state == HarmonyState::Discard {
            if self.ends.contains(&token) {
                self.state = HarmonyState::Between;
            }
        } else if Some(token) == self.message {
            let header = std::mem::take(&mut self.header);
            let kind = if self.state == HarmonyState::Header {
                self.kind_of(&header)
            } else {
                HarmonyBody::Content
            };
            self.end_message(&mut delta);
            self.open_body(kind);
        } else if self.ends.contains(&token) {
            self.end_message(&mut delta);
            self.state = HarmonyState::Between;
        } else {
            match self.state {
                HarmonyState::Header => {
                    self.header.push(token);
                    if self.header.len() > MAX_HARMONY_HEADER_TOKENS {
                        self.header.clear();
                        self.state = HarmonyState::Discard;
                    }
                }
                HarmonyState::Fresh => {
                    self.open_body(HarmonyBody::Content);
                    self.feed(token, aux, &mut delta);
                }
                HarmonyState::Body => self.feed(token, aux, &mut delta),
                HarmonyState::Role | HarmonyState::Between | HarmonyState::Discard => {}
            }
        }
        delta
    }

    fn feed(&mut self, token: u32, aux: Option<Aux>, delta: &mut ChannelDelta<Aux>) {
        if self.kind == HarmonyBody::Reasoning {
            self.reasoning_tokens += 1;
        }
        let (text, aux) = self.body.push_with_aux(token, aux);
        self.route(text, aux, delta);
    }

    /// The stream ends: an unterminated message (the engine stops at
    /// `<|call|>` before emitting it) ends here.
    pub fn flush_aux(&mut self) -> ChannelDelta<Aux> {
        let mut delta = ChannelDelta {
            reasoning: String::new(),
            content: String::new(),
            aux: Vec::new(),
            calls: Vec::new(),
        };
        self.end_message(&mut delta);
        delta
    }
}

/// The decoder an [`Assembler`](crate::assemble::Assembler) reads a reply
/// with: the channel splitter, or Harmony's message reader.
#[allow(clippy::large_enum_variant)]
pub enum ReplyDecoder<Aux = ()> {
    Channels(ChannelDecoder<Aux>),
    Harmony(HarmonyDecoder<Aux>),
}

impl<Aux> ReplyDecoder<Aux> {
    /// Omit absent logprobs without creating a payload vector per token.
    pub(crate) fn push_with_aux(&mut self, token: u32, aux: Option<Aux>) -> ChannelDelta<Aux> {
        match self {
            Self::Channels(d) => d.push_with_aux(token, aux),
            Self::Harmony(d) => d.push_with_aux(token, aux),
        }
    }

    pub fn flush_aux(&mut self) -> ChannelDelta<Aux> {
        match self {
            Self::Channels(d) => d.flush_aux(),
            Self::Harmony(d) => d.flush_aux(),
        }
    }

    pub fn reasoning_token_count(&self) -> usize {
        match self {
            Self::Channels(d) => d.reasoning_token_count(),
            Self::Harmony(d) => d.reasoning_token_count(),
        }
    }
}

/// `text` with leading whitespace dropped until a channel's first visible
/// character; `started` records that it has come.
fn trim_channel_start(mut text: String, started: &mut bool) -> String {
    if *started {
        return text;
    }
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return String::new();
    }
    *started = true;
    text.drain(..text.len() - trimmed.len());
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_data::tokenizer::testing::{byte_level_bpe, word_level};

    #[test]
    fn glimmer_stream_separates_recipients_across_byte_tokens() {
        let tok = Arc::new(byte_level_bpe(
            &[],
            &["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"],
            None,
        ));
        let prompt = tok.encode("<|start|>assistant").unwrap();
        let mut decoder = ChannelDecoder::new(Arc::clone(&tok), &prompt);
        let reply = tok
            .encode(" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>5")
            .unwrap();
        let (mut reasoning, mut content, mut aux) = (String::new(), String::new(), Vec::new());
        for delta in reply
            .iter()
            .map(|&id| decoder.push_with_aux(id, Some(id)))
            .collect::<Vec<_>>()
            .into_iter()
            .chain([decoder.flush_aux()])
        {
            reasoning.push_str(&delta.reasoning);
            content.push_str(&delta.content);
            aux.extend(delta.aux);
        }
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "5");
        assert_eq!(aux, tok.encode("5").unwrap());
        assert_eq!(decoder.reasoning_token_count(), 4);
    }

    #[test]
    fn channels_stream_apart_and_aux_follows_the_answer() {
        let tok = Arc::new(word_level(
            &["[UNK]", "assistant", "plan", "add", "Paris", "is", "here"],
            &[
                ("<|im_start|>", true),
                ("<think>", false),
                ("</think>", false),
            ],
        ));
        let ids = |text: &str| tok.encode_with_special_tokens(text).unwrap();
        // The template opened the thinking block.
        let mut decoder: ChannelDecoder<u32> =
            ChannelDecoder::new(Arc::clone(&tok), &ids("<|im_start|> assistant <think>"));
        let (mut reasoning, mut content, mut aux) = (String::new(), String::new(), Vec::new());
        for (i, token) in ids("plan add </think> Paris is here")
            .into_iter()
            .enumerate()
        {
            let delta = decoder.push_with_aux(token, Some(i as u32));
            reasoning.push_str(&delta.reasoning);
            content.push_str(&delta.content);
            aux.extend(delta.aux);
        }
        let tail = decoder.flush_aux();
        assert!(tail.reasoning.is_empty() && tail.content.is_empty());
        assert_eq!(reasoning, "plan add");
        assert_eq!(content, "Paris is here");
        // Only the answer's tokens (3, 4, 5) carry their payloads through.
        assert_eq!(aux, vec![3, 4, 5]);
        assert_eq!(decoder.reasoning_token_count(), 2);
    }

    /// Streaming a byte-level generation gives exactly the text decoding it
    /// whole gives, however the bytes of a multi-byte character fall across
    /// tokens.
    #[test]
    fn deltas_concatenate_to_the_full_decode() {
        let tok = Arc::new(byte_level_bpe(&["h i", "\u{120} t"], &["<s>"], None));
        let text = "hi there, caf\u{e9} \u{4e16}\u{754c} \u{1f980} t\u{e9}";
        let ids = tok.encode(text).unwrap();
        // Split the bytes so every multi-byte character spans tokens: one
        // token per byte (the 256 byte tokens are the first ids).
        let per_byte: Vec<u32> = text.bytes().map(|b| byte_token(&tok, b)).collect();
        for tokens in [ids, per_byte] {
            let mut decoder: IncrementalDecoder = IncrementalDecoder::new(Arc::clone(&tok));
            let mut streamed = String::new();
            for token in &tokens {
                let delta = decoder.push(*token);
                assert!(
                    !delta.contains('\u{fffd}'),
                    "a partial character leaked: {delta:?}"
                );
                streamed.push_str(&delta);
            }
            streamed.push_str(&decoder.flush());
            assert_eq!(streamed, tok.decode(&tokens).unwrap());
            assert_eq!(streamed, text);
        }
    }

    #[test]
    fn sparse_payloads_follow_their_codepoint_without_empty_batches() {
        let tok = Arc::new(byte_level_bpe(&[], &[], None));
        let mut decoder = IncrementalDecoder::new(Arc::clone(&tok));
        let ascii = byte_token(&tok, b'a');
        let (text, aux) = decoder.push_with_aux(ascii, None);
        assert_eq!(text, "a");
        assert_eq!(aux.capacity(), 0);
        for (i, b) in "🦀".bytes().enumerate() {
            let (text, aux) = decoder.push_with_aux(byte_token(&tok, b), (i % 2 == 0).then_some(i));
            if i == 3 {
                assert_eq!(text, "🦀");
                assert_eq!(aux, [0, 2]);
            } else {
                assert!(text.is_empty() && aux.is_empty());
            }
        }
        assert_eq!(decoder.push_with_aux(ascii, Some(4)), ("a".into(), vec![4]));
        assert!(decoder.buffer.is_empty());
        assert_eq!(decoder.flush_aux(), (String::new(), vec![]));
    }

    #[test]
    fn byte_stream_matches_contextual_replay_at_every_boundary() {
        let tok = Arc::new(byte_level_bpe(&["h i"], &["<tool_call>"], None));
        let mut ids = tok.encode("hi 🦀<tool_call>café 世界\n").unwrap();
        // Exercise malformed bytes, a valid replacement character and a
        // truncated final character, including the terminal flush.
        ids.extend([0xff, b'x', 0xef, 0xbf, 0xbd, b'y', 0xe2, 0x82].map(|b| byte_token(&tok, b)));
        for keep in [false, true] {
            let mut raw = IncrementalDecoder::new(Arc::clone(&tok)).keeping_special_tokens(keep);
            let mut contextual =
                IncrementalDecoder::new(Arc::clone(&tok)).keeping_special_tokens(keep);
            contextual.raw_bytes = false;
            let mut text = String::new();
            for (i, &id) in ids.iter().enumerate() {
                let delta = raw.push_with_aux(id, Some(i));
                assert_eq!(delta, contextual.push_with_aux(id, Some(i)));
                text.push_str(&delta.0);
            }
            let tail = raw.flush_aux();
            assert_eq!(tail, contextual.flush_aux());
            text.push_str(&tail.0);
            assert_eq!(text, raw.decode(&ids));
        }
    }

    #[test]
    fn contextual_decoder_keeps_only_the_previous_emission() {
        let tok = Arc::new(word_level(&["[UNK]", "one", "two", "three"], &[]));
        let mut decoder: IncrementalDecoder = IncrementalDecoder::new(Arc::clone(&tok));
        let ids = tok.encode("one two three").unwrap();
        let mut text = String::new();
        for &id in &ids {
            text.push_str(&decoder.push(id));
            assert_eq!(decoder.buffer.as_slice(), &[id]);
        }
        assert_eq!(text, "one two three");
    }

    fn byte_token(tok: &pmetal_data::Tokenizer, byte: u8) -> u32 {
        let ids = tok.inner().get_vocab(true);
        // GPT-2's byte alphabet: printable bytes stand for themselves.
        let printable = |b: u8| matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
        let c = if printable(byte) {
            byte as char
        } else {
            let rank = (0..=255u8)
                .filter(|b| !printable(*b))
                .position(|b| b == byte)
                .unwrap();
            char::from_u32(256 + rank as u32).unwrap()
        };
        ids[&c.to_string()]
    }

    /// A step costs the same deep into a generation as at its start: 30k
    /// tokens used to decode the whole generation again at every token.
    #[test]
    fn a_long_generation_streams_in_linear_time() {
        let tok = Arc::new(byte_level_bpe(&[], &[], None));
        let mut decoder: IncrementalDecoder = IncrementalDecoder::new(Arc::clone(&tok));
        let token = byte_token(&tok, b'a');
        let started = std::time::Instant::now();
        let mut len = 0;
        for _ in 0..30_000 {
            len += decoder.push(token).len();
        }
        len += decoder.flush().len();
        assert_eq!(len, 30_000);
        assert!(decoder.buffer.is_empty());
        assert!(decoder.buffer.capacity() < 32);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "30k tokens took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn special_tokens_are_kept_on_request() {
        let tok = Arc::new(byte_level_bpe(&[], &["<tool_call>"], None));
        let special = tok.inner().token_to_id("<tool_call>").unwrap();
        let mut plain: IncrementalDecoder = IncrementalDecoder::new(Arc::clone(&tok));
        assert_eq!(plain.push(special), "");
        let mut keeping: IncrementalDecoder =
            IncrementalDecoder::new(Arc::clone(&tok)).keeping_special_tokens(true);
        assert_eq!(keeping.push(special), "<tool_call>");
    }

    #[test]
    fn contextual_decoder_does_not_stall_on_repeated_replacement_tokens() {
        let tok = Arc::new(byte_level_bpe(&[], &[], None));
        let mut decoder: IncrementalDecoder = IncrementalDecoder::new(Arc::clone(&tok));
        decoder.raw_bytes = false;
        let bad = byte_token(&tok, 0xff);
        let mut emitted = String::new();
        for _ in 0..32 {
            emitted.push_str(&decoder.push(bad));
            assert!(
                decoder.buffer.len() - decoder.context_len < MAX_FFFD_HOLD_TOKENS,
                "pending replacement tokens grew unbounded"
            );
        }
        assert!(
            !emitted.is_empty(),
            "contextual decoder stalled forever on literal U+FFFD tokens"
        );
        emitted.push_str(&decoder.flush());
        assert_eq!(emitted.chars().count(), 32);
    }

    #[test]
    fn repeated_replacements_preserve_partial_utf8_and_aux() {
        let tok = Arc::new(byte_level_bpe(&[], &[], None));
        for raw in [false, true] {
            let mut decoder = IncrementalDecoder::new(Arc::clone(&tok));
            decoder.raw_bytes = raw;
            let bytes = [vec![0xff; 7], "🦀".as_bytes().to_vec()].concat();
            let mut text = String::new();
            let mut payloads = Vec::new();
            for (i, byte) in bytes.into_iter().enumerate() {
                let (part, aux) = decoder.push_with_aux(byte_token(&tok, byte), Some(i));
                if i < 10 {
                    assert!(aux.iter().all(|&index| index < 7));
                }
                text.push_str(&part);
                payloads.extend(aux);
            }
            assert_eq!(text, "�".repeat(7) + "🦀");
            assert_eq!(payloads, (0..11).collect::<Vec<_>>());
        }
    }

    #[test]
    fn harmony_decoder_bounds_unterminated_header_and_call_text() {
        let tok = Arc::new(byte_level_bpe(
            &[],
            &["<|start|>", "<|channel|>", "<|message|>", "<|call|>"],
            None,
        ));
        let channel = tok.inner().token_to_id("<|channel|>").unwrap();
        let message = tok.inner().token_to_id("<|message|>").unwrap();
        let a_tok = byte_token(&tok, b'a');

        // Unterminated header caps at MAX_HARMONY_HEADER_TOKENS.
        let mut dec: HarmonyDecoder = HarmonyDecoder::new(Arc::clone(&tok));
        let _ = dec.push_with_aux(channel, None);
        let mut content = String::new();
        for _ in 0..(MAX_HARMONY_HEADER_TOKENS + 64) {
            content.push_str(&dec.push_with_aux(a_tok, None).content);
            assert!(dec.header.len() <= MAX_HARMONY_HEADER_TOKENS);
        }
        content.push_str(&dec.flush_aux().content);
        assert!(content.is_empty());
        assert!(dec.push_with_aux(message, None).content.is_empty());
        assert!(dec.push_with_aux(a_tok, None).content.is_empty());

        // Unterminated call body caps at MAX_HARMONY_CALL_TEXT_BYTES.
        let mut dec: HarmonyDecoder = HarmonyDecoder::new(Arc::clone(&tok));
        let _ = dec.push_with_aux(channel, None);
        for id in tok.encode("commentary to=functions.huge").unwrap() {
            let _ = dec.push_with_aux(id, None);
        }
        let _ = dec.push_with_aux(message, None);
        let mut leaked = String::new();
        let mut calls = 0usize;
        for _ in 0..(MAX_HARMONY_CALL_TEXT_BYTES + 16) {
            let delta = dec.push_with_aux(a_tok, None);
            leaked.push_str(&delta.content);
            calls += delta.calls.len();
            assert!(dec.call_text.len() <= MAX_HARMONY_CALL_TEXT_BYTES);
        }
        let tail = dec.flush_aux();
        leaked.push_str(&tail.content);
        calls += tail.calls.len();
        assert_eq!(calls, 0);
        assert!(leaked.is_empty());
        let _ = dec.push_with_aux(channel, None);
        for id in tok.encode("final").unwrap() {
            let _ = dec.push_with_aux(id, None);
        }
        let _ = dec.push_with_aux(message, None);
        assert_eq!(dec.push_with_aux(a_tok, None).content, "a");
    }
}
