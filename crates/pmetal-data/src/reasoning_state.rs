//! Pure-`std` core of the reasoning-channel splitter.
//!
//! [`ReasoningSplitter`] sorts each generated token into the reasoning
//! channel, the answer, or the markup between them. This module holds only
//! the per-token state machine over already-resolved marker token ids
//! ([`ReasoningMarkerIds`], [`Glimmer`]); resolving those ids from a
//! tokenizer lives in [`crate::stream_format`], which re-exports the public
//! types so their paths are unchanged.
//!
//! It depends on nothing outside `std`, so it can be compiled and measured on
//! its own (see `challenges/data-reasoning-stream`).

/// Sentinel representing an absent `Option<u32>` token id inside a `u64`
/// (every valid token id is in `0..=u32::MAX`).
const NONE_TOKEN: u64 = u64::MAX;

#[inline]
fn pack(opt: Option<u32>) -> u64 {
    match opt {
        Some(id) => u64::from(id),
        None => NONE_TOKEN,
    }
}

#[inline]
fn contains_id(ids: &[u32], token: u32) -> bool {
    let mut i = 0;
    while i < ids.len() {
        if ids[i] == token {
            return true;
        }
        i += 1;
    }
    false
}

/// Where a generated token belongs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// The model's reasoning.
    Reasoning,
    /// The answer.
    Answer,
    /// Channel markup (a marker, a channel header): shown to nobody.
    Markup,
}

/// Active channel-header mode being read after a channel-open marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Free,
    /// Gemma 4 `<|channel>NAME\n`: ends at the newline.
    Gemma,
    /// gpt-oss `<|start|>ROLE<|channel|>NAME …<|message|>`: ends at `<|message|>`.
    Harmony,
    /// Inkling 2 `<|message_model|>[recipient]<|content_...|>` header.
    Inkling,
}

/// Longest Gemma 4 channel header read before giving up on its newline.
const GEMMA_HEADER_MAX_TOKENS: u8 = 4;
/// Longest Inkling 2 message recipient name before giving up on `<|content_...|>`
const INKLING_HEADER_MAX_TOKENS: u8 = 16;

/// Marker token ids resolved from a tokenizer. `None` (or an empty list)
/// means the tokenizer has no such marker.
#[derive(Debug, Clone, Default)]
pub(crate) struct ReasoningMarkerIds {
    /// Reasoning-open markers (`<think>`, `[THINK]`).
    pub(crate) think_open: Vec<u32>,
    /// Reasoning-close markers (`</think>`, `[/THINK]`).
    pub(crate) think_close: Vec<u32>,
    /// Tokens that start a new turn.
    pub(crate) turn_starts: Vec<u32>,
    /// Gemma 4 `<|channel>`.
    pub(crate) gemma_open: Option<u32>,
    /// Gemma 4 `<channel|>`.
    pub(crate) gemma_close: Option<u32>,
    /// Gemma 4 `thought` channel name.
    pub(crate) gemma_thought: Option<u32>,
    /// Newline token ending a Gemma 4 channel header.
    pub(crate) newline: Option<u32>,
    /// gpt-oss `<|start|>`.
    pub(crate) harmony_start: Option<u32>,
    /// gpt-oss `<|channel|>`.
    pub(crate) harmony_channel: Option<u32>,
    /// gpt-oss `<|message|>`.
    pub(crate) harmony_message: Option<u32>,
    /// gpt-oss `<|end|>`.
    pub(crate) harmony_end: Option<u32>,
    /// gpt-oss `analysis` channel name.
    pub(crate) harmony_analysis: Option<u32>,
    /// Inkling 2 `<|message_model|>`.
    pub(crate) inkling_model: Option<u32>,
    /// Inkling 2 `<|content_thinking|>`.
    pub(crate) inkling_thinking: Option<u32>,
    /// Inkling 2 `<|content_text|>`.
    pub(crate) inkling_text: Option<u32>,
    /// Inkling 2 `<|content_invoke_tool_json|>`.
    pub(crate) inkling_tool_json: Option<u32>,
    /// Inkling 2 `<|content_invoke_tool_text|>`.
    pub(crate) inkling_tool_text: Option<u32>,
    /// Inkling 2 `<|content_tool_error|>`.
    pub(crate) inkling_tool_error: Option<u32>,
    /// Inkling 2 `<|end_message|>`.
    pub(crate) inkling_end: Option<u32>,
    /// Inkling 2 `<|content_model_end_sampling|>`.
    pub(crate) inkling_eos: Option<u32>,
}

/// Muse Glimmer opens the first header in the prompt. Only explicitly
/// addressed bodies are visible. Unknown recipients can be tool calls.
#[derive(Debug, Clone)]
pub(crate) struct Glimmer {
    start: u32,
    message: u32,
    eom: u32,
    eot: u32,
    recipients: [Vec<u32>; 3],
    /// Bitmask of `recipients` whose prefix still matches tokens seen so far.
    cand: u8,
    header_len: usize,
    reading_header: bool,
    body: Route,
}

impl Glimmer {
    /// Glimmer framing from its `<|start|>`, `<|message|>`, `<|eom|>` and
    /// `<|eot|>` ids and the encoded `assistant to=self`, `assistant to=user`
    /// and `assistant to=commentary` recipient headers.
    pub(crate) fn new(
        start: u32,
        message: u32,
        eom: u32,
        eot: u32,
        recipients: [Vec<u32>; 3],
    ) -> Self {
        Self {
            start,
            message,
            eom,
            eot,
            recipients,
            cand: 0b111,
            header_len: 0,
            reading_header: false,
            body: Route::Answer, // Raw completions without chat framing.
        }
    }

    fn route(&mut self, token: u32) -> Route {
        if token == self.start || token == self.eom || token == self.eot {
            self.cand = 0b111;
            self.header_len = 0;
            self.reading_header = token == self.start;
            self.body = Route::Markup;
            return Route::Markup;
        }
        if token == self.message {
            if self.reading_header {
                let len = self.header_len;
                let r = &self.recipients;
                let c = self.cand;
                self.body = if (c & 1) != 0 && r[0].len() == len {
                    Route::Reasoning
                } else if ((c & 2) != 0 && r[1].len() == len) || ((c & 4) != 0 && r[2].len() == len)
                {
                    Route::Answer
                } else {
                    Route::Markup
                };
                self.reading_header = false;
            }
            return Route::Markup;
        }
        if self.reading_header {
            let len = self.header_len;
            let c = self.cand;
            let r = &self.recipients;
            let mut next = 0u8;
            if (c & 1) != 0 && r[0].get(len) == Some(&token) {
                next |= 1;
            }
            if (c & 2) != 0 && r[1].get(len) == Some(&token) {
                next |= 2;
            }
            if (c & 4) != 0 && r[2].get(len) == Some(&token) {
                next |= 4;
            }
            self.cand = next;
            if next == 0 {
                // No recipient matches; `body` is already `Markup`.
                self.reading_header = false;
            } else {
                self.header_len = len + 1;
            }
            return Route::Markup;
        }
        self.body
    }
}

/// Single-bit 64-entry bloom mask for marker token ids so common non-marker
/// tokens bypass all ~18 marker comparisons in two register ops.
#[inline(always)]
const fn bloom_bit(token: u32) -> u64 {
    1u64 << (token & 63)
}

#[inline]
fn bloom_insert_opt(bloom: &mut u64, opt: Option<u32>) {
    if let Some(id) = opt {
        *bloom |= bloom_bit(id);
    }
}

/// Sorts a chat model's tokens into reasoning, answer and markup.
#[derive(Debug, Clone)]
pub struct ReasoningSplitter {
    glimmer: Option<Glimmer>,
    think_open: Vec<u32>,
    think_close: Vec<u32>,
    turn_starts: Vec<u32>,
    gemma_open: u64,
    gemma_close: u64,
    gemma_thought: u64,
    newline: u64,
    harmony_start: u64,
    harmony_channel: u64,
    harmony_message: u64,
    harmony_end: u64,
    harmony_analysis: u64,
    inkling_model: u64,
    inkling_thinking: u64,
    inkling_text: u64,
    inkling_tool_json: u64,
    inkling_tool_text: u64,
    inkling_tool_error: u64,
    inkling_end: u64,
    inkling_eos: u64,
    /// 64-bit bloom mask over all marker token ids reachable in `Mode::Free`.
    bloom: u64,
    header_name: u64,
    mode: Mode,
    header_len: u8,
    harmony_after_channel: bool,
    in_reasoning: bool,
    in_inkling_tool_json: bool,
}

impl ReasoningSplitter {
    /// A splitter over already-resolved marker ids. With `glimmer`, Glimmer
    /// framing decides every route and the other markers are ignored.
    pub(crate) fn from_markers(markers: ReasoningMarkerIds, glimmer: Option<Glimmer>) -> Self {
        let mut bloom = 0u64;
        for &id in &markers.think_open {
            bloom |= bloom_bit(id);
        }
        for &id in &markers.think_close {
            bloom |= bloom_bit(id);
        }
        for &id in &markers.turn_starts {
            bloom |= bloom_bit(id);
        }
        for opt in [
            markers.gemma_open,
            markers.gemma_close,
            markers.harmony_start,
            markers.harmony_channel,
            markers.harmony_end,
            markers.inkling_model,
            markers.inkling_thinking,
            markers.inkling_text,
            markers.inkling_tool_json,
            markers.inkling_tool_text,
            markers.inkling_tool_error,
            markers.inkling_end,
            markers.inkling_eos,
        ] {
            bloom_insert_opt(&mut bloom, opt);
        }

        Self {
            glimmer,
            think_open: markers.think_open,
            think_close: markers.think_close,
            turn_starts: markers.turn_starts,
            gemma_open: pack(markers.gemma_open),
            gemma_close: pack(markers.gemma_close),
            gemma_thought: pack(markers.gemma_thought),
            newline: pack(markers.newline),
            harmony_start: pack(markers.harmony_start),
            harmony_channel: pack(markers.harmony_channel),
            harmony_message: pack(markers.harmony_message),
            harmony_end: pack(markers.harmony_end),
            harmony_analysis: pack(markers.harmony_analysis),
            inkling_model: pack(markers.inkling_model),
            inkling_thinking: pack(markers.inkling_thinking),
            inkling_text: pack(markers.inkling_text),
            inkling_tool_json: pack(markers.inkling_tool_json),
            inkling_tool_text: pack(markers.inkling_tool_text),
            inkling_tool_error: pack(markers.inkling_tool_error),
            inkling_end: pack(markers.inkling_end),
            inkling_eos: pack(markers.inkling_eos),
            bloom,
            header_name: NONE_TOKEN,
            mode: Mode::Free,
            header_len: 0,
            harmony_after_channel: false,
            in_reasoning: false,
            in_inkling_tool_json: false,
        }
    }

    /// Run the prompt through the splitter, so generation starts in the
    /// state the prompt leaves: inside the reasoning when the chat template
    /// opened it, in a channel header when it opened one.
    pub fn prime(&mut self, prompt: &[u32]) {
        for &token in prompt {
            self.route(token);
        }
    }

    /// Whether the next token belongs to the reasoning (outside any header).
    pub fn in_reasoning(&self) -> bool {
        self.in_reasoning && self.mode == Mode::Free
    }

    /// Glimmer can emit several reasoning messages before the answer.
    pub fn recipient_message_end(&self) -> Option<u32> {
        self.glimmer.as_ref().map(|g| g.eom)
    }

    /// A constrained answer must wait for its recipient header to finish.
    pub fn awaiting_recipient(&self) -> bool {
        self.glimmer
            .as_ref()
            .is_some_and(|g| g.body == Route::Markup)
    }

    /// Where `token` belongs, advancing the state.
    pub fn route(&mut self, token: u32) -> Route {
        if let Some(g) = &mut self.glimmer {
            let route = g.route(token);
            self.in_reasoning = g.body == Route::Reasoning;
            return route;
        }
        // Fast path: outside a channel header, tokens missing the 64-bit bloom
        // mask cannot be any marker id and route immediately in two ops.
        if self.mode == Mode::Free && (self.bloom & bloom_bit(token)) == 0 {
            return if self.in_reasoning {
                Route::Reasoning
            } else {
                Route::Answer
            };
        }
        let t = u64::from(token);
        match self.mode {
            Mode::Free => {}
            Mode::Gemma => {
                if t == self.gemma_close {
                    self.in_reasoning = false;
                    self.mode = Mode::Free;
                } else {
                    if self.header_name == NONE_TOKEN {
                        self.header_name = t;
                    }
                    self.header_len += 1;
                    if t == self.newline || self.header_len >= GEMMA_HEADER_MAX_TOKENS {
                        self.in_reasoning = self.header_name == self.gemma_thought
                            && self.header_name != NONE_TOKEN;
                        self.mode = Mode::Free;
                    }
                }
                return Route::Markup;
            }
            Mode::Harmony => {
                if t == self.harmony_message {
                    self.in_reasoning =
                        self.header_name == self.harmony_analysis && self.header_name != NONE_TOKEN;
                    self.mode = Mode::Free;
                } else if t == self.harmony_channel {
                    self.harmony_after_channel = true;
                } else if self.harmony_after_channel && self.header_name == NONE_TOKEN {
                    self.header_name = t;
                }
                return Route::Markup;
            }
            Mode::Inkling => {
                if t == self.inkling_thinking
                    || t == self.inkling_text
                    || t == self.inkling_tool_text
                    || t == self.inkling_tool_error
                    || t == self.inkling_tool_json
                    || t == self.inkling_end
                    || t == self.inkling_eos
                {
                    // Entering `Mode::Inkling` always cleared `in_inkling_tool_json`,
                    // so falling through to the shared Inkling branches matches exactly.
                    self.mode = Mode::Free;
                } else {
                    self.header_len += 1;
                    if self.header_len >= INKLING_HEADER_MAX_TOKENS {
                        self.mode = Mode::Free;
                    }
                    return Route::Markup;
                }
            }
        }

        if t == self.inkling_thinking {
            self.in_reasoning = true;
            self.in_inkling_tool_json = false;
            return Route::Markup;
        }
        if t == self.inkling_tool_json {
            self.in_reasoning = false;
            self.in_inkling_tool_json = true;
            return Route::Answer;
        }
        if t == self.inkling_text
            || t == self.inkling_tool_text
            || t == self.inkling_tool_error
            || t == self.inkling_eos
        {
            self.in_reasoning = false;
            self.in_inkling_tool_json = false;
            return Route::Markup;
        }
        if t == self.inkling_end {
            self.in_reasoning = false;
            let was_tool_json = self.in_inkling_tool_json;
            self.in_inkling_tool_json = false;
            return if was_tool_json {
                Route::Answer
            } else {
                Route::Markup
            };
        }
        if contains_id(&self.turn_starts, token) {
            self.in_reasoning = false;
            self.in_inkling_tool_json = false;
            return Route::Markup;
        }
        if t == self.inkling_model {
            self.in_reasoning = false;
            self.in_inkling_tool_json = false;
            self.mode = Mode::Inkling;
            self.header_len = 0;
            return Route::Markup;
        }
        if t == self.harmony_start || t == self.harmony_channel {
            self.in_reasoning = false;
            self.mode = Mode::Harmony;
            self.harmony_after_channel = t == self.harmony_channel;
            self.header_name = NONE_TOKEN;
            return Route::Markup;
        }
        if t == self.gemma_open {
            self.mode = Mode::Gemma;
            self.header_name = NONE_TOKEN;
            self.header_len = 0;
            return Route::Markup;
        }
        if contains_id(&self.think_open, token) {
            self.in_reasoning = true;
            return Route::Markup;
        }
        if contains_id(&self.think_close, token) || t == self.gemma_close || t == self.harmony_end {
            self.in_reasoning = false;
            return Route::Markup;
        }
        if self.in_reasoning {
            Route::Reasoning
        } else {
            Route::Answer
        }
    }
}
