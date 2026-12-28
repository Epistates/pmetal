//! Shared SSE helpers for the OpenAI + Anthropic streaming endpoints.
//!
//! BPE tokenisers can split a multi-byte UTF-8 codepoint across two tokens
//! — emitting each `Tokenizer::decode(&[token])` independently would send
//! invalid `\xNN` byte sequences to the client, which most HTTP/SSE
//! consumers reject. [`IncrementalDecoder`] decodes a window of the newest
//! tokens as a unit and emits only the text confirmed complete.

use std::sync::Arc;

pub use pmetal_data::tokenizer::IncrementalDecoder;

/// Maximum bytes buffered in a `HarmonyDecoder` function call body before
/// discarding the oversized message.
const MAX_HARMONY_CALL_TEXT_BYTES: usize = 256 * 1024;

/// Maximum number of tokens buffered in a `HarmonyDecoder` header before
/// discarding the oversized message.
const MAX_HARMONY_HEADER_TOKENS: usize = 256;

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
        assert_eq!(decoder.flush_aux(), (String::new(), vec![]));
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
