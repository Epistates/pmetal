//! Tool calls in a model's output.
//!
//! Each model family writes a tool call its own way, as its chat template
//! teaches it by rendering earlier calls back into the prompt:
//!
//! | family | the call |
//! |--------|----------|
//! | Hermes / Qwen 2.5, 3 | `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` |
//! | Qwen 3.5, Qwen3-Coder | `<tool_call><function=NAME><parameter=P>value</parameter></function></tool_call>` |
//! | Llama 3.1+ | `<\|python_tag\|>{"name": ..., "parameters": {...}}`, or the bare JSON object as the whole reply |
//! | Mistral | `[TOOL_CALLS][{"name": ..., "arguments": {...}}]`, or `[TOOL_CALLS]NAME[ARGS]{...}` |
//! | Gemma 4 | `<\|tool_call>call:NAME{key:<\|"\|>value<\|"\|>}<tool_call\|>` |
//! | gpt-oss (Harmony) | `<\|channel\|>commentary to=functions.NAME <\|constrain\|>json<\|message\|>{...}<\|call\|>` |
//!
//! [`ToolFormat::detect`] picks the family from the chat template, and a
//! [`ToolStream`] cuts a reply's text into plain text and parsed calls as the
//! text arrives, so the markup never reaches `content` and a call's name and
//! arguments can be streamed as OpenAI's `tool_calls` deltas.

use pmetal_data::chat_templates::{ChatTemplate, ChatTemplateType, ToolDefinition};
use serde_json::{Map, Value};

use crate::tool_stream::{
    ArgPrefixState, Segment, ToolScanner, check_json_object_prefix, extract_live_call_parts,
    trailing_after_first_live_call,
};
pub use crate::tool_stream::{IncrementalToolCallStream, IncrementalToolEvent, ToolFormat};

impl ToolFormat {
    /// The family whose calls this chat template renders and trains on, read
    /// from the template's markers (the model's own Jinja is the authority
    /// on what it writes), else its type. `None` for a template that knows
    /// no tools.
    pub fn detect(template: &ChatTemplate) -> Option<Self> {
        if let Some(source) = template.jinja_source_for_tools(true) {
            if let Some(format) = Self::detect_source(source) {
                return Some(format);
            }
        }
        match template.template_type {
            ChatTemplateType::Gemma4 => Some(Self::Gemma4),
            ChatTemplateType::GptOss => Some(Self::Harmony),
            ChatTemplateType::Inkling2 => Some(Self::Inkling2),
            ChatTemplateType::Mistral => Some(Self::Mistral),
            ChatTemplateType::Llama3 | ChatTemplateType::Llama4 => Some(Self::Llama3),
            ChatTemplateType::ChatMl | ChatTemplateType::Qwen => Some(Self::Hermes),
            _ => None,
        }
    }
}

/// What a request's `tool_choice` asks of the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    /// The model's own call: tools are offered and it may use them.
    Auto,
    /// The model is not told about the tools.
    None,
    /// The model must call some tool.
    Required,
    /// The model must call this tool.
    Named(String),
}

/// What a request does with the tools it offers: what the prompt lists, how
/// the reply's calls are read, and what the model must do with them.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ToolPlan {
    /// Tools to render into the prompt.
    pub prompt: Option<Vec<ToolDefinition>>,
    /// Parse calls out of the reply as this family writes them.
    pub parse: Option<(ToolFormat, ToolSet)>,
    /// Keep only the first call of a reply (`parallel_tool_calls: false`).
    pub single_call: bool,
    /// What the model must call, if anything.
    pub choice: ToolChoice,
}

impl ToolPlan {
    /// No tools in play.
    pub fn none() -> Self {
        Self {
            prompt: None,
            parse: None,
            single_call: false,
            choice: ToolChoice::None,
        }
    }

    /// Offer `tools` under `choice`, in the calling convention `format`.
    ///
    /// # Errors
    ///
    /// A named tool that is not among `tools`, or a requirement with no
    /// tools to meet it.
    pub fn new(
        tools: Vec<ToolDefinition>,
        choice: ToolChoice,
        single_call: bool,
        format: ToolFormat,
    ) -> Result<Self, String> {
        match (&choice, tools.is_empty()) {
            (ToolChoice::Required | ToolChoice::Named(_), true) => {
                return Err("`tool_choice` requires a tool, but no `tools` were given".into());
            }
            (ToolChoice::Named(name), false) if !tools.iter().any(|t| &t.function.name == name) => {
                return Err(format!(
                    "`tool_choice` names `{name}`, which is not among `tools`"
                ));
            }
            _ => {}
        }
        if tools.is_empty() || choice == ToolChoice::None {
            return Ok(Self {
                single_call,
                choice,
                ..Self::none()
            });
        }
        Ok(Self {
            parse: Some((format, ToolSet::new(&tools))),
            prompt: Some(tools),
            single_call,
            choice,
        })
    }
}

/// A call parsed from the reply.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ParsedCall {
    pub name: String,
    /// The arguments as JSON text, an object.
    pub arguments: String,
}

/// What a [`ToolStream`] makes of the text so far.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolEvent {
    /// Reply text for `content`.
    Text(String),
    /// A complete call (used for buffered, non-JSON, or repaired calls).
    Call(ParsedCall),
    /// An eligible JSON-argument call opened with its resolved function name.
    CallStart { index: usize, name: String },
    /// Incremental raw JSON argument bytes for an open live-streamed call.
    CallArgDelta { index: usize, delta: String },
    /// An open live-streamed call has closed.
    CallEnd { index: usize },
}

/// The tools a request offers: what a call's arguments are coerced against.
#[derive(Debug, Clone, Default)]
pub struct ToolSet {
    tools: Vec<ToolDefinition>,
}

impl ToolSet {
    pub fn new(tools: &[ToolDefinition]) -> Self {
        Self {
            tools: tools.to_vec(),
        }
    }

    /// Whether `name` is an offered tool.
    fn offers(&self, name: &str) -> bool {
        self.tools.iter().any(|t| t.function.name == name)
    }

    /// Whether no tools are configured.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Look up an offered tool definition by exact name.
    fn get(&self, name: &str) -> Option<&ToolDefinition> {
        self.tools.iter().find(|t| t.function.name == name)
    }

    /// Validate a parsed tool call against its tool's JSON Schema (if any).
    pub fn validate_call(&self, call: &ParsedCall) -> Result<(), String> {
        let Some(tool) = self.get(&call.name) else {
            return if self.tools.is_empty() {
                Ok(())
            } else {
                Err(format!("unknown tool `{}`", call.name))
            };
        };
        let Some(schema) = tool.function.parameters.as_ref() else {
            return Ok(());
        };
        let args: Value = serde_json::from_str(&call.arguments)
            .map_err(|e| format!("invalid JSON arguments for `{}`: {e}", call.name))?;
        let validator = jsonschema::validator_for(schema)
            .map_err(|e| format!("invalid tool schema for `{}`: {e}", call.name))?;
        if let Err(err) = validator.validate(&args) {
            return Err(format!(
                "arguments for `{}` failed schema: {err}",
                call.name
            ));
        }
        Ok(())
    }

    /// The `type` JSON Schema gives parameter `param` of tool `name`.
    fn parameter_type(&self, name: &str, param: &str) -> Option<&str> {
        let tool = self.tools.iter().find(|t| t.function.name == name)?;
        tool.function
            .parameters
            .as_ref()?
            .get("properties")?
            .get(param)?
            .get("type")?
            .as_str()
    }
}

/// Strictly normalize a tool call's JSON arguments string (recursively sorting
/// object keys and removing insignificant whitespace).
pub fn normalize_tool_arguments_json(raw: &str) -> Result<String, String> {
    crate::tool_loop_guard::canonical_json_args(raw)
}

/// Split a JSON arguments string into incremental valid UTF-8 chunks suitable
/// for streaming `arguments` / `input_json_delta` events as soon as prefixes
/// arrive rather than waiting for the entire call to finish in one burst.
///
/// Always splits on UTF-8 character boundaries and prefers structural
/// boundaries (`,`, `:`, `{`, `}`, `[`, `]`) within `target_chunk_bytes`.
pub fn chunk_tool_argument_deltas(arguments: &str, target_chunk_bytes: usize) -> Vec<String> {
    if arguments.is_empty() {
        return Vec::new();
    }
    let step = target_chunk_bytes.max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let len = arguments.len();
    while start < len {
        let mut end = (start + step).min(len);
        while end < len && !arguments.is_char_boundary(end) {
            end += 1;
        }
        if end < len {
            let slice = &arguments[start..end];
            if let Some(rel) = slice.rfind([',', ':', '{', '}', '[', ']']) {
                let candidate = start + rel + 1;
                if candidate > start && candidate < len && arguments.is_char_boundary(candidate) {
                    end = candidate;
                }
            }
        }
        chunks.push(arguments[start..end].to_string());
        start = end;
    }
    chunks
}

/// Incremental delta tracker emitting streaming argument prefixes (`input_json_delta`
/// / OpenAI `tool_calls[].function.arguments`) as bytes arrive inside an open call.
#[derive(Debug, Default)]
pub struct IncrementalArgsEmitter {
    emitted_bytes: usize,
}

impl IncrementalArgsEmitter {
    /// Create a fresh tracker for one in-flight tool call.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the newly arrived valid UTF-8 suffix of `full_args_so_far`, if any.
    pub fn next_delta(&mut self, full_args_so_far: &str) -> Option<String> {
        if full_args_so_far.len() <= self.emitted_bytes {
            return None;
        }
        let mut end = full_args_so_far.len();
        while end > self.emitted_bytes && !full_args_so_far.is_char_boundary(end) {
            end -= 1;
        }
        if end <= self.emitted_bytes || !full_args_so_far.is_char_boundary(self.emitted_bytes) {
            return None;
        }
        let delta = full_args_so_far[self.emitted_bytes..end].to_string();
        self.emitted_bytes = end;
        (!delta.is_empty()).then_some(delta)
    }

    /// Reset cursor for the next tool call.
    pub fn reset(&mut self) {
        self.emitted_bytes = 0;
    }
}

/// Splits a reply into text and tool calls as its text arrives.
#[derive(Debug)]
pub struct ToolStream {
    /// Cuts the text into plain text and raw call blocks.
    scanner: ToolScanner,
    calls: CallReader,
}

/// State for an in-flight call whose `CallStart` has already been emitted.
#[derive(Debug)]
struct LiveCallState {
    index: usize,
    name_healed: bool,
    arg_emitted_len: usize,
}

/// What a [`ToolStream`] makes of the segments its scanner cuts.
#[derive(Debug)]
struct CallReader {
    format: ToolFormat,
    tools: ToolSet,
    /// Whitespace between a call and what follows it, held back: a model
    /// writes a newline between calls that is no part of the reply.
    pending_space: String,
    calls: usize,
    /// Number of parsed calls that required structural/schema repair.
    healed_calls: usize,
    /// Whether anything but whitespace has been seen outside a call.
    started: bool,
    /// Emit live `CallStart` / `CallArgDelta` / `CallEnd` events for eligible
    /// JSON-argument formats while the call block is still arriving.
    stream_live: bool,
    /// Whether grammar-constrained decoding guarantees valid JSON arguments.
    grammar_constrained: bool,
    /// Currently active live-streamed call, if any.
    live: Option<LiveCallState>,
}

impl ToolStream {
    pub fn new(format: ToolFormat, tools: ToolSet) -> Self {
        Self {
            scanner: ToolScanner::new(format),
            calls: CallReader {
                format,
                tools,
                pending_space: String::new(),
                calls: 0,
                healed_calls: 0,
                started: false,
                stream_live: false,
                grammar_constrained: false,
                live: None,
            },
        }
    }

    /// Enable live incremental `CallStart` / `CallArgDelta` / `CallEnd`
    /// emission for eligible JSON-argument formats while a call block is open.
    pub fn with_live_streaming(mut self, enabled: bool) -> Self {
        self.calls.stream_live = enabled;
        self
    }

    /// Record whether grammar-constrained decoding is active so live
    /// argument streaming can begin at `{` without waiting for key validation.
    pub fn with_grammar_constrained(mut self, constrained: bool) -> Self {
        self.calls.grammar_constrained = constrained;
        self
    }

    /// How many calls have been parsed.
    pub fn calls(&self) -> usize {
        self.calls.calls
    }

    /// How many parsed calls were repaired from malformed output or coerced
    /// to fit the offered tool schema.
    pub fn healed_calls(&self) -> usize {
        self.calls.healed_calls
    }

    /// Take in `text`; returns what is now known.
    pub fn push(&mut self, text: &str) -> Vec<ToolEvent> {
        let mut events = Vec::new();
        let calls = &mut self.calls;
        self.scanner
            .push(text, |segment| calls.read(segment, &mut events));
        if let Some(open) = self.scanner.open_call_buf() {
            self.calls.emit_live_progress(open, false, &mut events);
        }
        self.sync_started();
        events
    }

    /// The reply is over: whatever is left is text, or a call that ran to
    /// the end of the reply.
    pub fn finish(&mut self) -> Vec<ToolEvent> {
        let mut events = Vec::new();
        let calls = &mut self.calls;
        self.scanner
            .finish(|segment| calls.read(segment, &mut events));
        self.sync_started();
        if self.calls.calls == 0 && !self.calls.pending_space.is_empty() {
            // A reply that called nothing keeps its trailing whitespace.
            events.push(ToolEvent::Text(std::mem::take(
                &mut self.calls.pending_space,
            )));
        }
        events
    }

    /// A reply that has begun is no bare JSON call.
    fn sync_started(&mut self) {
        if self.calls.started {
            self.scanner.mark_started();
        }
    }
}

impl CallReader {
    fn read(&mut self, segment: Segment<'_>, events: &mut Vec<ToolEvent>) {
        match segment {
            Segment::Text(text) => self.emit_text(text, events),
            Segment::Block(body) => self.finish_call(body, events),
            Segment::Bare(body) => match self.parse_body(body, true) {
                Some((calls, repaired)) => self.push_calls(calls, repaired, events),
                None => events.push(ToolEvent::Text(body.to_owned())),
            },
        }
    }

    fn emit_live_progress(&mut self, buf: &str, final_flush: bool, events: &mut Vec<ToolEvent>) {
        if !self.stream_live {
            return;
        }
        let Some(parts) = extract_live_call_parts(self.format, buf, final_flush) else {
            return;
        };
        if self.live.is_none() {
            let Some(prefix) = parts.args_prefix else {
                return;
            };
            if self.grammar_constrained {
                if !prefix.starts_with('{') {
                    return;
                }
            } else if check_json_object_prefix(prefix, final_flush || parts.args_closed)
                != ArgPrefixState::Valid
            {
                return;
            }
            let (resolved_name, name_healed) = match resolve_tool_name(&parts.name, &self.tools) {
                Some(fixed) => (fixed, true),
                None => (parts.name, false),
            };
            let index = self.calls;
            // Preserves CallReader's pending_space trimming before the first call.
            self.started = true;
            self.pending_space.clear();
            self.live = Some(LiveCallState {
                index,
                name_healed,
                arg_emitted_len: 0,
            });
            events.push(ToolEvent::CallStart {
                index,
                name: resolved_name,
            });
        }
        let Some(live) = self.live.as_mut() else {
            return;
        };
        if let Some(args_slice) = parts.args_prefix
            && args_slice.len() > live.arg_emitted_len
        {
            let start = live.arg_emitted_len;
            let mut end = args_slice.len();
            while end > start && !args_slice.is_char_boundary(end) {
                end -= 1;
            }
            if end > start {
                let delta = &args_slice[start..end];
                live.arg_emitted_len = end;
                events.push(ToolEvent::CallArgDelta {
                    index: live.index,
                    delta: delta.to_owned(),
                });
            }
        }
    }

    fn finish_call(&mut self, body: &str, events: &mut Vec<ToolEvent>) {
        if self.live.is_some() {
            self.emit_live_progress(body, true, events);
            let live = self.live.take().expect("just checked");
            if live.name_healed {
                self.healed_calls += 1;
            }
            self.calls += 1;
            events.push(ToolEvent::CallEnd { index: live.index });
            // For formats without an end marker (`Llama3`, `Mistral`), any
            // subsequent calls chained in the same block are emitted buffered.
            if let Some(rest) = trailing_after_first_live_call(self.format, body)
                && let Some((extra_calls, repaired)) = self.parse_body(rest, false)
            {
                self.push_calls(extra_calls, repaired, events);
            }
            return;
        }
        match self.parse_body(body, false) {
            Some((calls, repaired)) => self.push_calls(calls, repaired, events),
            // Not a call after all: the marker and body were the model's text.
            None => {
                let start = self.format.start();
                self.emit_text(&format!("{start}{body}"), events);
            }
        }
    }

    fn push_calls(
        &mut self,
        calls: Vec<ParsedCall>,
        repaired_json: bool,
        events: &mut Vec<ToolEvent>,
    ) {
        self.started = true;
        // Whitespace between calls, and before the first, is no content.
        self.pending_space.clear();
        for call in calls {
            let (healed_call, healed_schema) = heal_call(call, &self.tools);
            if repaired_json || healed_schema {
                self.healed_calls += 1;
            }
            self.calls += 1;
            events.push(ToolEvent::Call(healed_call));
        }
    }

    fn emit_text(&mut self, text: &str, events: &mut Vec<ToolEvent>) {
        if text.is_empty() {
            return;
        }
        if text.trim().is_empty() {
            self.pending_space.push_str(text);
            return;
        }
        self.started = true;
        // The whitespace a text ends in is held until more text follows: it
        // belongs to the reply only if the reply goes on, not before a call
        // or at the end of a reply that made one.
        let body = text.trim_end();
        let trailing = text[body.len()..].to_owned();
        let mut out = std::mem::take(&mut self.pending_space);
        out.push_str(body);
        self.pending_space = trailing;
        events.push(ToolEvent::Text(out));
    }

    fn parse_body(&self, body: &str, bare: bool) -> Option<(Vec<ParsedCall>, bool)> {
        let (calls, repaired) = self.parse_format(body, bare)?;
        (!bare || calls.iter().all(|c| self.tools.offers(&c.name))).then_some((calls, repaired))
    }

    fn parse_format(&self, body: &str, bare: bool) -> Option<(Vec<ParsedCall>, bool)> {
        match self.format {
            ToolFormat::Hermes | ToolFormat::QwenXml | ToolFormat::Inkling2 => {
                let body = body.trim();
                if body.starts_with("<function=") {
                    parse_qwen_xml(body, &self.tools).map(|c| (vec![c], false))
                } else {
                    parse_json_calls_repaired(body)
                }
            }
            ToolFormat::Llama3 => parse_llama3(body, bare),
            ToolFormat::Mistral => parse_mistral(body, bare),
            ToolFormat::Gemma4 => parse_gemma4_call(body).map(|c| (vec![c], false)),
            ToolFormat::Harmony => parse_harmony(body),
        }
    }
}

/// Attempt to parse `raw` as JSON, falling back to deterministic LLM output
/// repair (fences, prose extraction, Python `True`/`False`/`None`, raw
/// newlines inside strings, truncated quotes/brackets/braces, and JSON5).
/// Returns `(value, was_repaired)`.
pub(crate) fn repair_json_value(raw: &str) -> Option<(Value, bool)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        return Some((val, false));
    }

    let stripped = strip_markdown_fence(trimmed);
    let candidate = extract_json_span(stripped).unwrap_or(stripped);
    if let Ok(val) = json5::from_str::<Value>(candidate) {
        return Some((val, true));
    }

    let normalized = normalize_llm_json(candidate);
    if let Ok(val) = serde_json::from_str::<Value>(&normalized) {
        return Some((val, true));
    }
    if let Ok(val) = json5::from_str::<Value>(&normalized) {
        return Some((val, true));
    }
    None
}

fn strip_markdown_fence(input: &str) -> &str {
    let trimmed = input.trim();
    let Some(after_open) = trimmed.strip_prefix("```") else {
        return trimmed;
    };
    let after_lang = after_open
        .find('\n')
        .map_or(after_open, |nl| &after_open[nl + 1..]);
    let without_close = after_lang
        .trim_end()
        .strip_suffix("```")
        .unwrap_or(after_lang);
    without_close.trim()
}

fn extract_json_span(input: &str) -> Option<&str> {
    let start = input.find(['{', '['])?;
    let slice = &input[start..];
    let mut stack: Vec<u8> = Vec::new();
    let mut in_string: Option<u8> = None;
    let mut escaped = false;
    for (idx, byte) in slice.bytes().enumerate() {
        if let Some(quote) = in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == quote {
                in_string = None;
            }
            continue;
        }
        match byte {
            b'"' | b'\'' => in_string = Some(byte),
            b'{' => stack.push(b'}'),
            b'[' => stack.push(b']'),
            b'}' | b']' if stack.last() == Some(&byte) => {
                stack.pop();
                if stack.is_empty() {
                    return Some(&slice[..=idx]);
                }
            }
            _ => {}
        }
    }
    // Truncated before closing delimiters: normalize_llm_json will close it.
    Some(slice)
}

fn normalize_llm_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    let mut chars = input.char_indices().peekable();
    let mut in_string: Option<char> = None;
    let mut escaped = false;
    let mut stack: Vec<char> = Vec::new();
    let mut prev_outside: Option<char> = None;

    while let Some((idx, ch)) = chars.next() {
        if let Some(quote) = in_string {
            if escaped {
                out.push(ch);
                escaped = false;
            } else if ch == '\\' {
                out.push(ch);
                escaped = true;
            } else if ch == quote {
                out.push(ch);
                in_string = None;
                prev_outside = Some(ch);
            } else if ch == '\n' {
                out.push_str("\\n");
            } else if ch == '\r' {
                out.push_str("\\r");
            } else {
                out.push(ch);
            }
            continue;
        }

        if ch == '"' || ch == '\'' {
            in_string = Some(ch);
            out.push(ch);
            prev_outside = None;
            continue;
        }

        // Replace standalone Python literals (`True`, `False`, `None`).
        let is_boundary_before =
            prev_outside.is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if is_boundary_before {
            let rest = &input[idx..];
            let replacement = if rest.starts_with("True")
                && rest[4..]
                    .chars()
                    .next()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
            {
                Some(("True", "true"))
            } else if rest.starts_with("False")
                && rest[5..]
                    .chars()
                    .next()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
            {
                Some(("False", "false"))
            } else if rest.starts_with("None")
                && rest[4..]
                    .chars()
                    .next()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
            {
                Some(("None", "null"))
            } else {
                None
            };
            if let Some((src, dst)) = replacement {
                out.push_str(dst);
                for _ in 1..src.len() {
                    chars.next();
                }
                prev_outside = dst.chars().last();
                continue;
            }
        }

        match ch {
            '{' => stack.push('}'),
            '[' => stack.push(']'),
            '}' | ']' if stack.last() == Some(&ch) => {
                stack.pop();
            }
            _ => {}
        }
        out.push(ch);
        prev_outside = Some(ch);
    }

    if let Some(quote) = in_string {
        if escaped {
            out.pop();
        }
        out.push(quote);
    }
    while let Some(closer) = stack.pop() {
        out.push(closer);
    }
    out
}

/// Compact JSON text of `value`, which must be an object: a string holding
/// one (a model that double-encodes) is unwrapped, with repair fallback.
fn arguments_text(value: Value) -> Option<(String, bool)> {
    match value {
        Value::Object(_) => serde_json::to_string(&value).ok().map(|s| (s, false)),
        Value::Null => Some(("{}".into(), false)),
        Value::String(s) => match repair_json_value(&s)? {
            (object @ Value::Object(_), repaired) => {
                serde_json::to_string(&object).ok().map(|j| (j, repaired))
            }
            _ => None,
        },
        _ => None,
    }
}

/// A call object: `{"name": ..., "arguments": {...}}`, also with
/// `parameters`, or nested under `function` (OpenAI's shape).
fn call_from_object(value: &Value) -> Option<(ParsedCall, bool)> {
    let object = value.as_object()?;
    let inner = object
        .get("function")
        .and_then(Value::as_object)
        .unwrap_or(object);
    let name = inner.get("name")?.as_str()?.to_owned();
    if name.is_empty() {
        return None;
    }
    let arguments = inner
        .get("arguments")
        .or_else(|| inner.get("parameters"))
        .or_else(|| inner.get("args"))
        .cloned()
        .unwrap_or(Value::Null);
    let (arguments, repaired) = arguments_text(arguments)?;
    Some((ParsedCall { name, arguments }, repaired))
}

/// The call of `name` with `arguments` written as JSON text (empty for none).
pub(crate) fn call_with_arguments(name: &str, arguments: &str) -> Option<ParsedCall> {
    let (value, _) = if arguments.trim().is_empty() {
        (Value::Null, false)
    } else {
        repair_json_value(arguments)?
    };
    let (arguments, _) = arguments_text(value)?;
    Some(ParsedCall {
        name: name.to_owned(),
        arguments,
    })
}

/// One call object, an array of them, or `{"tool_calls": [...]}`.
fn parse_json_calls_repaired(text: &str) -> Option<(Vec<ParsedCall>, bool)> {
    let (value, mut repaired) = repair_json_value(text)?;
    let parsed: Vec<(ParsedCall, bool)> = match &value {
        Value::Array(items) => items.iter().map(call_from_object).collect::<Option<_>>()?,
        Value::Object(object) => match object.get("tool_calls").and_then(Value::as_array) {
            Some(items) => items.iter().map(call_from_object).collect::<Option<_>>()?,
            None => vec![call_from_object(&value)?],
        },
        _ => return None,
    };
    let mut calls = Vec::with_capacity(parsed.len());
    for (call, arg_repaired) in parsed {
        repaired |= arg_repaired;
        calls.push(call);
    }
    (!calls.is_empty()).then_some((calls, repaired))
}

/// Qwen 3.5 / Qwen3-Coder: `<function=NAME>` and `<parameter=P>` blocks.
fn parse_qwen_xml(body: &str, tools: &ToolSet) -> Option<ParsedCall> {
    let rest = body.strip_prefix("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    let name = name.trim().to_owned();
    if name.is_empty() {
        return None;
    }
    let mut arguments = Map::new();
    loop {
        rest = rest.trim_start();
        let Some(after) = rest.strip_prefix("<parameter=") else {
            break;
        };
        let (param, after) = after.split_once('>')?;
        let (value, after) = match after.find("</parameter>") {
            Some(at) => (&after[..at], &after[at + "</parameter>".len()..]),
            // An unterminated parameter runs to the end of the function.
            None => {
                let end = after.find("</function>").unwrap_or(after.len());
                (&after[..end], &after[end..])
            }
        };
        // The value sits on its own lines; exactly the one newline each side
        // is the format's.
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let param = param.trim().to_owned();
        let coerced = coerce_parameter(value, tools.parameter_type(&name, &param));
        arguments.insert(param, coerced);
        rest = after;
    }
    let tail = rest.trim();
    if !(tail.is_empty() || tail == "</function>") {
        return None;
    }
    Some(ParsedCall {
        name,
        arguments: serde_json::to_string(&Value::Object(arguments)).ok()?,
    })
}

/// A parameter's text as the JSON value its schema type asks for.
fn coerce_parameter(text: &str, kind: Option<&str>) -> Value {
    let json = || serde_json::from_str::<Value>(text.trim()).ok();
    match kind {
        Some("string") => Value::String(text.to_owned()),
        Some("integer" | "number" | "boolean" | "object" | "array" | "null") => {
            json().unwrap_or_else(|| Value::String(text.to_owned()))
        }
        _ => match json() {
            Some(value @ (Value::Object(_) | Value::Array(_) | Value::Bool(_) | Value::Null)) => {
                value
            }
            Some(number @ Value::Number(_)) => number,
            _ => Value::String(text.to_owned()),
        },
    }
}

/// Llama 3.1: JSON objects after `<|python_tag|>`, separated by `;` or
/// newlines, or the whole reply as one object.
fn parse_llama3(body: &str, bare: bool) -> Option<(Vec<ParsedCall>, bool)> {
    let body = body.trim();
    if bare {
        return parse_json_calls_repaired(body);
    }
    let mut calls = Vec::new();
    let mut repaired = false;
    for part in split_json_values(body) {
        let (part_calls, part_repaired) = parse_json_calls_repaired(part)?;
        repaired |= part_repaired;
        calls.extend(part_calls);
    }
    (!calls.is_empty()).then_some((calls, repaired))
}

/// The top-level JSON values of `text`, adjacent or separated by `;`/space.
fn split_json_values(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut rest = text.trim_start_matches(|c: char| c.is_whitespace() || c == ';');
    while !rest.is_empty() {
        let mut stream = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        match stream.next() {
            Some(Ok(_)) => {
                let end = stream.byte_offset();
                parts.push(&rest[..end]);
                rest = rest[end..].trim_start_matches(|c: char| c.is_whitespace() || c == ';');
            }
            _ => {
                parts.push(rest);
                break;
            }
        }
    }
    parts
}

/// Mistral: `[{"name", "arguments"}, ...]`, or `NAME[ARGS]{...}` (the newer
/// tokenizers), after `[TOOL_CALLS]`.
fn parse_mistral(body: &str, bare: bool) -> Option<(Vec<ParsedCall>, bool)> {
    let body = body.trim();
    if bare {
        return parse_json_calls_repaired(body);
    }
    if body.starts_with('[') || body.starts_with('{') || body.starts_with("```") {
        return parse_json_calls_repaired(body);
    }
    // NAME[ARGS]{...}, possibly several, each opened by its own [TOOL_CALLS]
    // (which the stream cut at, so only the first is here).
    let mut calls = Vec::new();
    let mut repaired = false;
    for segment in body.split("[TOOL_CALLS]") {
        let (name, args) = segment.split_once("[ARGS]")?;
        let name = name.trim();
        if name.is_empty() {
            return None;
        }
        let (value, arg_repaired) = repair_json_value(args)?;
        let (arguments, text_repaired) = arguments_text(value)?;
        repaired |= arg_repaired || text_repaired;
        calls.push(ParsedCall {
            name: name.to_owned(),
            arguments,
        });
    }
    (!calls.is_empty()).then_some((calls, repaired))
}

/// Harmony, after `<|channel|>commentary to=functions.`: `NAME <|constrain|>json<|message|>{...}`.
fn parse_harmony(body: &str) -> Option<(Vec<ParsedCall>, bool)> {
    let (header, args) = body.split_once("<|message|>")?;
    let name = header
        .split(|c: char| c.is_whitespace() || c == '<')
        .next()?
        .trim();
    if name.is_empty() {
        return None;
    }
    let (value, arg_repaired) = if args.trim().is_empty() {
        (Value::Null, false)
    } else {
        repair_json_value(args)?
    };
    let (arguments, text_repaired) = arguments_text(value)?;
    Some((
        vec![ParsedCall {
            name: name.to_owned(),
            arguments,
        }],
        arg_repaired || text_repaired,
    ))
}

// ────────────────────────────────────────────────────────────────────────────
// Self-healing tool call repair (tool name & schema key/type coercion)
// ────────────────────────────────────────────────────────────────────────────

fn normalize_ident(s: &str) -> String {
    s.chars()
        .filter(|c| *c != '_' && *c != '-')
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

fn resolve_tool_name(name: &str, tools: &ToolSet) -> Option<String> {
    if tools.is_empty() || tools.offers(name) {
        return None;
    }
    let norm = normalize_ident(name);
    let norm_matches: Vec<&str> = tools
        .tools
        .iter()
        .map(|t| t.function.name.as_str())
        .filter(|cand| normalize_ident(cand) == norm)
        .collect();
    if let [only] = norm_matches.as_slice() {
        return Some((*only).to_owned());
    }
    let lower = name.to_ascii_lowercase();
    let mut best: Option<(usize, &str, bool)> = None;
    for tool in &tools.tools {
        let cand = tool.function.name.as_str();
        let cand_lower = cand.to_ascii_lowercase();
        let dist = levenshtein(&lower, &cand_lower);
        let max_len = lower.len().max(cand_lower.len());
        if dist <= 2 && dist.saturating_mul(3) <= max_len {
            match best {
                None => best = Some((dist, cand, true)),
                Some((best_dist, _, _)) if dist < best_dist => {
                    best = Some((dist, cand, true));
                }
                Some((best_dist, _, ref mut unique)) if dist == best_dist => {
                    *unique = false;
                }
                _ => {}
            }
        }
    }
    match best {
        Some((_, cand, true)) => Some(cand.to_owned()),
        _ => None,
    }
}

fn heal_call(mut call: ParsedCall, tools: &ToolSet) -> (ParsedCall, bool) {
    let mut healed = false;
    if let Some(fixed_name) = resolve_tool_name(&call.name, tools) {
        call.name = fixed_name;
        healed = true;
    }
    let Some(tool) = tools.get(&call.name) else {
        return (call, healed);
    };
    let Some(props) = tool
        .function
        .parameters
        .as_ref()
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object)
    else {
        return (call, healed);
    };
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&call.arguments) else {
        return (call, healed);
    };

    let mut repaired_map = Map::with_capacity(map.len());
    let mut changed_args = false;
    for (key, value) in map {
        let target_key = if props.contains_key(&key) {
            key
        } else {
            let norm = normalize_ident(&key);
            let matches: Vec<&String> = props
                .keys()
                .filter(|cand| normalize_ident(cand) == norm)
                .collect();
            if let [only] = matches.as_slice() {
                changed_args = true;
                (*only).clone()
            } else {
                key
            }
        };

        let expected_type = props
            .get(&target_key)
            .and_then(|s| s.get("type"))
            .and_then(Value::as_str);
        let coerced = match (expected_type, &value) {
            (Some("string"), Value::Number(n)) => {
                changed_args = true;
                Value::String(n.to_string())
            }
            (Some("string"), Value::Bool(b)) => {
                changed_args = true;
                Value::String(b.to_string())
            }
            (
                Some(kind @ ("integer" | "number" | "boolean" | "object" | "array" | "null")),
                Value::String(text),
            ) => {
                let candidate = match kind {
                    "boolean" => match text.trim() {
                        "True" | "TRUE" | "yes" => "true",
                        "False" | "FALSE" | "no" => "false",
                        other => other,
                    },
                    _ => text.as_str(),
                };
                let parsed = coerce_parameter(candidate, Some(kind));
                if parsed != value {
                    changed_args = true;
                }
                parsed
            }
            _ => value,
        };
        repaired_map.insert(target_key, coerced);
    }

    if changed_args {
        if let Ok(serialized) = serde_json::to_string(&Value::Object(repaired_map)) {
            call.arguments = serialized;
            healed = true;
        }
    }
    (call, healed)
}

// ────────────────────────────────────────────────────────────────────────────
// Gemma 4: call:NAME{key:<|"|>value<|"|>,...}
// ────────────────────────────────────────────────────────────────────────────

const GEMMA_QUOTE: &str = "<|\"|>";

/// The body between `<|tool_call>` and `<tool_call|>`: `call:NAME{...}`.
fn parse_gemma4_call(body: &str) -> Option<ParsedCall> {
    let body = body.trim();
    let after = body.strip_prefix("call:")?;
    let brace = after.find('{')?;
    let name = after[..brace].trim();
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    {
        return None;
    }
    let args_start = brace + 1;
    let args_end = find_gemma4_matching_brace(&after[args_start..])?;
    let arguments = parse_gemma4_arguments(&after[args_start..args_start + args_end]);
    Some(ParsedCall {
        name: name.to_owned(),
        arguments: serde_json::to_string(&arguments).ok()?,
    })
}

/// Scan `input` outside `GEMMA_QUOTE` strings, tracking `{`/`}` (and `[`/`]`
/// when `track_brackets` is true) nesting depth and invoking `on_top_level` for
/// every byte observed at `depth == 0`. Returns the index at which
/// `on_top_level` returned `true`, if any.
fn scan_gemma4_top_level(
    input: &str,
    track_brackets: bool,
    mut on_top_level: impl FnMut(usize, u8) -> bool,
) -> Option<usize> {
    let mut idx = 0usize;
    let mut depth = 0i32;
    let mut in_string = false;
    let bytes = input.as_bytes();
    while idx < input.len() {
        if input[idx..].starts_with(GEMMA_QUOTE) {
            in_string = !in_string;
            idx += GEMMA_QUOTE.len();
            continue;
        }
        if !in_string {
            let byte = bytes[idx];
            if depth == 0 && on_top_level(idx, byte) {
                return Some(idx);
            }
            match byte {
                b'{' => depth += 1,
                b'}' => depth -= 1,
                b'[' if track_brackets => depth += 1,
                b']' if track_brackets => depth -= 1,
                _ => {}
            }
        }
        idx += 1;
    }
    None
}

fn find_gemma4_matching_brace(input: &str) -> Option<usize> {
    scan_gemma4_top_level(input, false, |_, b| b == b'}')
}

fn parse_gemma4_arguments(input: &str) -> Value {
    let mut object = Map::new();
    for part in split_gemma4_top_level(input, b',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(colon) = find_gemma4_top_level(trimmed, b':') {
            let key = trimmed[..colon].trim();
            if key.is_empty() {
                continue;
            }
            object.insert(
                key.to_owned(),
                parse_gemma4_value(trimmed[colon + 1..].trim()),
            );
        }
    }
    Value::Object(object)
}

fn parse_gemma4_value(input: &str) -> Value {
    let trimmed = input.trim();
    if let Some(inner) = trimmed
        .strip_prefix(GEMMA_QUOTE)
        .and_then(|s| s.strip_suffix(GEMMA_QUOTE))
    {
        return Value::String(inner.to_owned());
    }
    if let Some(inner) = trimmed.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        return parse_gemma4_arguments(inner);
    }
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let values = split_gemma4_top_level(inner, b',')
            .into_iter()
            .filter(|part| !part.trim().is_empty())
            .map(parse_gemma4_value)
            .collect();
        return Value::Array(values);
    }
    match trimmed {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        "null" => Value::Null,
        _ => {
            if let Ok(value) = trimmed.parse::<i64>() {
                Value::Number(value.into())
            } else if let Ok(value) = trimmed.parse::<f64>() {
                serde_json::Number::from_f64(value)
                    .map(Value::Number)
                    .unwrap_or_else(|| Value::String(trimmed.to_owned()))
            } else {
                Value::String(trimmed.to_owned())
            }
        }
    }
}

fn split_gemma4_top_level(input: &str, delimiter: u8) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    scan_gemma4_top_level(input, true, |idx, b| {
        if b == delimiter {
            parts.push(&input[start..idx]);
            start = idx + 1;
        }
        false
    });
    parts.push(&input[start..]);
    parts
}

fn find_gemma4_top_level(input: &str, needle: u8) -> Option<usize> {
    scan_gemma4_top_level(input, true, |_, b| b == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(format: ToolFormat, pieces: &[&str]) -> Vec<ToolEvent> {
        run_with(format, ToolSet::default(), pieces)
    }

    fn run_with(format: ToolFormat, tools: ToolSet, pieces: &[&str]) -> Vec<ToolEvent> {
        let mut stream = ToolStream::new(format, tools);
        let mut events = Vec::new();
        for piece in pieces {
            events.extend(stream.push(piece));
        }
        events.extend(stream.finish());
        // Adjacent text events are one run of text.
        let mut merged: Vec<ToolEvent> = Vec::new();
        for event in events {
            match (merged.last_mut(), event) {
                (Some(ToolEvent::Text(last)), ToolEvent::Text(next)) => last.push_str(&next),
                (_, event) => merged.push(event),
            }
        }
        merged
    }

    fn call(name: &str, arguments: &str) -> ToolEvent {
        ToolEvent::Call(ParsedCall {
            name: name.into(),
            arguments: arguments.into(),
        })
    }

    fn tool(name: &str, params: Value) -> ToolDefinition {
        serde_json::from_value(serde_json::json!({
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object", "properties": params}}
        }))
        .unwrap()
    }

    #[test]
    fn hermes_json_call_between_text() {
        let events = run(
            ToolFormat::Hermes,
            &[
                "Let me check. <tool",
                "_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"SF\"}}\n</tool_",
                "call>",
            ],
        );
        assert_eq!(
            events,
            vec![
                ToolEvent::Text("Let me check.".into()),
                call("get_weather", r#"{"city":"SF"}"#),
            ]
        );
    }

    #[test]
    fn parallel_calls_and_the_whitespace_between_them_is_no_content() {
        let events = run(
            ToolFormat::Hermes,
            &[
                "<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call>\n<tool_call>{\"name\":\"b\",\"arguments\":{\"x\":1}}</tool_call>\n",
            ],
        );
        assert_eq!(events, vec![call("a", "{}"), call("b", r#"{"x":1}"#)]);
    }

    #[test]
    fn text_that_only_looks_like_a_marker_is_text() {
        let events = run(ToolFormat::Hermes, &["a < b and <tool and <tool_cal"]);
        assert_eq!(
            events,
            vec![ToolEvent::Text("a < b and <tool and <tool_cal".into())]
        );
    }

    #[test]
    fn a_call_body_that_is_not_a_call_is_returned_as_text() {
        let events = run(ToolFormat::Hermes, &["<tool_call>not json</tool_call>"]);
        assert_eq!(events, vec![ToolEvent::Text("<tool_call>not json".into())]);
    }

    #[test]
    fn an_unterminated_call_still_parses() {
        let events = run(
            ToolFormat::Hermes,
            &["<tool_call>{\"name\":\"a\",\"arguments\":{\"k\":\"v\"}}"],
        );
        assert_eq!(events, vec![call("a", r#"{"k":"v"}"#)]);
    }

    #[test]
    fn qwen_xml_parameters_take_the_type_the_schema_gives() {
        let tools = ToolSet::new(&[tool(
            "book",
            serde_json::json!({
                "city": {"type": "string"},
                "nights": {"type": "integer"},
                "flexible": {"type": "boolean"},
                "tags": {"type": "array"},
                "note": {"type": "string"}
            }),
        )]);
        let events = run_with(
            ToolFormat::Hermes,
            tools,
            &[
                "<tool_call>\n<function=book>\n<parameter=city>\nParis\n</parameter>\n",
                "<parameter=nights>\n3\n</parameter>\n<parameter=flexible>\ntrue\n</parameter>\n",
                "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n<parameter=note>\n42\n</parameter>\n",
                "</function>\n</tool_call>",
            ],
        );
        assert_eq!(
            events,
            vec![call(
                "book",
                r#"{"city":"Paris","nights":3,"flexible":true,"tags":["a","b"],"note":"42"}"#
            )]
        );
    }

    #[test]
    fn qwen_xml_multiline_value_keeps_inner_newlines() {
        let events = run(
            ToolFormat::Hermes,
            &[
                "<tool_call>\n<function=write>\n<parameter=text>\nline one\nline two\n</parameter>\n</function>\n</tool_call>",
            ],
        );
        assert_eq!(
            events,
            vec![call("write", r#"{"text":"line one\nline two"}"#)]
        );
    }

    #[test]
    fn llama3_python_tag_and_bare_json() {
        let events = run_with(
            ToolFormat::Llama3,
            offered(),
            &[
                "<|python_tag|>{\"name\": \"f\", \"parameters\": {\"a\": 1}}; {\"name\": \"g\", \"parameters\": {}}",
            ],
        );
        assert_eq!(events, vec![call("f", r#"{"a":1}"#), call("g", "{}")]);

        let events = run_with(
            ToolFormat::Llama3,
            offered(),
            &["{\"name\": \"f\", ", "\"parameters\": {\"a\": 1}}"],
        );
        assert_eq!(events, vec![call("f", r#"{"a":1}"#)]);

        // JSON that is not a call is the reply.
        let events = run_with(ToolFormat::Llama3, offered(), &["{\"answer\": 42}"]);
        assert_eq!(events, vec![ToolEvent::Text("{\"answer\": 42}".into())]);
        // So is a call to a tool that was not offered.
        let events = run_with(
            ToolFormat::Llama3,
            offered(),
            &["{\"name\": \"zzz\", \"parameters\": {}}"],
        );
        assert_eq!(
            events,
            vec![ToolEvent::Text(
                "{\"name\": \"zzz\", \"parameters\": {}}".into()
            )]
        );
    }

    fn offered() -> ToolSet {
        ToolSet::new(&[
            tool("f", serde_json::json!({})),
            tool("g", serde_json::json!({})),
        ])
    }

    #[test]
    fn mistral_array_and_args_forms() {
        let events = run(
            ToolFormat::Mistral,
            &["[TOOL_CALLS][{\"name\": \"f\", \"arguments\": {\"a\": 1}, \"id\": \"abc123def\"}]"],
        );
        assert_eq!(events, vec![call("f", r#"{"a":1}"#)]);
        let events = run(ToolFormat::Mistral, &["[TOOL_CALLS]f[ARGS]{\"a\": 1}"]);
        assert_eq!(events, vec![call("f", r#"{"a":1}"#)]);
    }

    #[test]
    fn gemma4_call() {
        let events = run(
            ToolFormat::Gemma4,
            &[
                "<|tool_call>call:web.search{query:<|\"|>qwen mtp<|\"|>,limit:5,meta:{ok:true},scores:[1,2.5]}<tool_call|>",
            ],
        );
        assert_eq!(
            events,
            vec![call(
                "web.search",
                r#"{"query":"qwen mtp","limit":5,"meta":{"ok":true},"scores":[1,2.5]}"#
            )]
        );
    }

    #[test]
    fn harmony_function_call() {
        let events = run(
            ToolFormat::Harmony,
            &[
                "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"SF\"}<|call|>",
            ],
        );
        assert_eq!(events, vec![call("get_weather", r#"{"city":"SF"}"#)]);
    }

    #[test]
    fn splitting_the_stream_anywhere_changes_nothing() {
        let text = "I will look. <tool_call>\n{\"name\": \"f\", \"arguments\": {\"q\": \"x < y\"}}\n</tool_call> done";
        let whole = run(ToolFormat::Hermes, &[text]);
        assert_eq!(
            whole,
            vec![
                ToolEvent::Text("I will look.".into()),
                call("f", r#"{"q":"x < y"}"#),
                ToolEvent::Text(" done".into()),
            ]
        );
        for size in 1..text.len() {
            let pieces: Vec<&str> = text
                .as_bytes()
                .chunks(size)
                .map(|c| std::str::from_utf8(c).unwrap())
                .collect();
            assert_eq!(run(ToolFormat::Hermes, &pieces), whole, "chunks of {size}");
        }
    }

    #[test]
    fn detect_reads_the_template() {
        let mut template = ChatTemplate::new(ChatTemplateType::ChatMl);
        template.jinja_source = Some("... <tool_call>\n{ ...".into());
        assert_eq!(ToolFormat::detect(&template), Some(ToolFormat::Hermes));
        template.jinja_source = Some("... <tool_call>\n<function= ...".into());
        assert_eq!(ToolFormat::detect(&template), Some(ToolFormat::QwenXml));
        template.jinja_source = Some("[TOOL_CALLS] ...".into());
        assert_eq!(ToolFormat::detect(&template), Some(ToolFormat::Mistral));
        template.jinja_source = Some("... <|tool_call> ...".into());
        assert_eq!(ToolFormat::detect(&template), Some(ToolFormat::Gemma4));
        template.jinja_source = Some("<|channel|> to=functions.x".into());
        assert_eq!(ToolFormat::detect(&template), Some(ToolFormat::Harmony));
        template.tool_use_jinja_source = Some("[TOOL_CALLS] ...".into());
        assert_eq!(ToolFormat::detect(&template), Some(ToolFormat::Mistral));
        assert_eq!(
            ToolFormat::detect(&ChatTemplate::new(ChatTemplateType::Llama3)),
            Some(ToolFormat::Llama3)
        );
        assert_eq!(
            ToolFormat::detect(&ChatTemplate::new(ChatTemplateType::Alpaca)),
            None
        );
    }

    #[test]
    fn self_healing_repairs_malformed_json_and_tracks_healed_count() {
        let tools = ToolSet::new(&[tool(
            "get_weather",
            serde_json::json!({
                "city": {"type": "string"},
                "max_days": {"type": "integer"},
                "include_wind": {"type": "boolean"}
            }),
        )]);

        // Trailing comma + single quotes + Python True + fenced block + camelCase key + string-int coercion.
        let mut stream = ToolStream::new(ToolFormat::Hermes, tools.clone());
        let mut events = stream.push(
            "<tool_call>\n```json\n{'name': 'get_weather', 'arguments': {'maxDays': '5', 'include_wind': True, 'city': 'SF',},}\n```\n</tool_call>",
        );
        events.extend(stream.finish());
        assert_eq!(stream.calls(), 1);
        assert_eq!(stream.healed_calls(), 1);
        let ToolEvent::Call(c) = &events[0] else {
            panic!("expected tool call, got {events:?}");
        };
        assert_eq!(c.name, "get_weather");
        let args: Value = serde_json::from_str(&c.arguments).unwrap();
        assert_eq!(args["city"], "SF");
        assert_eq!(args["max_days"], 5);
        assert_eq!(args["include_wind"], true);
        assert!(tools.validate_call(c).is_ok());
    }

    #[test]
    fn self_healing_closes_truncated_json_and_escapes_newlines() {
        let tools = ToolSet::new(&[tool(
            "run_python",
            serde_json::json!({"code": {"type": "string"}}),
        )]);
        let events = run_with(
            ToolFormat::Hermes,
            tools,
            &["<tool_call>{\"name\":\"run_python\",\"arguments\":{\"code\":\"x = 1\nprint(x)\""],
        );
        assert_eq!(
            events,
            vec![call("run_python", r#"{"code":"x = 1\nprint(x)"}"#)]
        );
    }

    #[test]
    fn self_healing_fuzzy_matches_close_tool_names_but_leaves_unrelated_alone() {
        let tools = ToolSet::new(&[
            tool(
                "web_search",
                serde_json::json!({"query": {"type": "string"}}),
            ),
            tool(
                "run_bash",
                serde_json::json!({"command": {"type": "string"}}),
            ),
        ]);

        // Typo within edit distance 2 -> healed to `web_search`
        let events = run_with(
            ToolFormat::Hermes,
            tools.clone(),
            &[r#"<tool_call>{"name":"web_serch","arguments":{"query":"rust"}}</tool_call>"#],
        );
        assert_eq!(events, vec![call("web_search", r#"{"query":"rust"}"#)]);

        // Unrelated name must NOT be blindly remapped
        let events = run_with(
            ToolFormat::Hermes,
            tools,
            &[r#"<tool_call>{"name":"delete_database","arguments":{}}</tool_call>"#],
        );
        assert_eq!(events, vec![call("delete_database", "{}")]);
    }

    #[test]
    fn self_healing_works_across_mistral_and_llama3() {
        let tools = ToolSet::new(&[tool(
            "fetch_item",
            serde_json::json!({"item_id": {"type": "integer"}}),
        )]);
        let events = run_with(
            ToolFormat::Mistral,
            tools.clone(),
            &["[TOOL_CALLS]fetchItem[ARGS]{'itemId': '42',}"],
        );
        assert_eq!(events, vec![call("fetch_item", r#"{"item_id":42}"#)]);

        let events = run_with(
            ToolFormat::Llama3,
            tools,
            &["<|python_tag|>{'name': 'fetch_item', 'parameters': {'item_id': '7',}}"],
        );
        assert_eq!(events, vec![call("fetch_item", r#"{"item_id":7}"#)]);
    }

    #[test]
    fn incremental_arg_deltas_and_normalization_work() {
        let norm = normalize_tool_arguments_json(r#"{"z": 1, "a": {"y": 2, "x": 3}}"#).unwrap();
        assert_eq!(norm, r#"{"a":{"x":3,"y":2},"z":1}"#);
        let chunks = chunk_tool_argument_deltas(&norm, 8);
        assert!(chunks.len() >= 2);
        assert_eq!(chunks.concat(), norm);

        let mut emitter = IncrementalArgsEmitter::new();
        assert_eq!(
            emitter.next_delta("{\"city\":").as_deref(),
            Some("{\"city\":")
        );
        assert_eq!(emitter.next_delta("{\"city\":"), None);
        assert_eq!(
            emitter.next_delta("{\"city\":\"SF\"}").as_deref(),
            Some("\"SF\"}")
        );
        emitter.reset();
        assert_eq!(emitter.next_delta("{}").as_deref(), Some("{}"));
    }

    #[test]
    fn live_tool_stream_emits_before_close_and_trims_pending_space() {
        let tools = ToolSet::new(&[tool(
            "get_weather",
            serde_json::json!({"city": {"type": "string"}}),
        )]);
        let mut stream = ToolStream::new(ToolFormat::Hermes, tools).with_live_streaming(true);
        let e1 = stream.push(
            "Checking now.\n<tool_call>{\"name\":\"getWeather\",\"arguments\":{\"city\":\"San ",
        );
        assert_eq!(e1[0], ToolEvent::Text("Checking now.".into()));
        assert!(
            matches!(&e1[1], ToolEvent::CallStart { index: 0, name } if name == "get_weather"),
            "expected resolved CallStart before closing tag, got {e1:?}"
        );
        assert!(
            matches!(&e1[2], ToolEvent::CallArgDelta { index: 0, delta } if delta == "{\"city\":\"San "),
            "expected live CallArgDelta before closing tag, got {e1:?}"
        );
        let e2 = stream.push("Francisco\"}}</tool_call>\n");
        assert_eq!(
            e2,
            vec![
                ToolEvent::CallArgDelta {
                    index: 0,
                    delta: "Francisco\"}".into(),
                },
                ToolEvent::CallEnd { index: 0 },
            ]
        );
        assert!(stream.finish().is_empty());
        assert_eq!(stream.calls(), 1);
        assert_eq!(stream.healed_calls(), 1);
    }

    #[test]
    fn live_tool_stream_blocks_bare_json_non_tool_and_malformed_json_fallback() {
        let tools = ToolSet::new(&[tool(
            "get_weather",
            serde_json::json!({"city": {"type": "string"}}),
        )]);
        // Bare JSON that does not match an offered tool must remain plain text.
        let mut bare = ToolStream::new(ToolFormat::Llama3, tools.clone()).with_live_streaming(true);
        assert!(
            bare.push("{\"name\":\"Alice\",\"parameters\":{\"city\":\"Paris\"}}")
                .is_empty()
        );
        let fin = bare.finish();
        assert_eq!(
            fin,
            vec![ToolEvent::Text(
                "{\"name\":\"Alice\",\"parameters\":{\"city\":\"Paris\"}}".into()
            )]
        );
        assert_eq!(bare.calls(), 0);

        // Without grammar constraint, malformed JSON (`{'city': 'SF'}`) buffers
        // and falls back to repaired ToolEvent::Call instead of irreversible deltas.
        let mut bad = ToolStream::new(ToolFormat::Hermes, tools.clone()).with_live_streaming(true);
        let mid = bad.push("<tool_call>{\"name\":\"get_weather\",\"arguments\":{'city': 'SF'}}");
        assert!(
            mid.is_empty(),
            "expected malformed prefix to buffer, got {mid:?}"
        );
        let end = bad.push("</tool_call>");
        assert_eq!(end, vec![call("get_weather", r#"{"city":"SF"}"#)]);
        assert_eq!(bad.healed_calls(), 1);

        // Chained Llama 3 calls separated by `;` emit call 0 live and call 1 buffered.
        let mut llama = ToolStream::new(ToolFormat::Llama3, tools).with_live_streaming(true);
        let l1 =
            llama.push("<|python_tag|>{\"name\":\"get_weather\",\"parameters\":{\"city\":\"SF\"");
        assert!(l1.iter().any(
            |e| matches!(e, ToolEvent::CallStart { index: 0, name } if name == "get_weather")
        ));
        let _ = llama.push("}};{\"name\":\"get_weather\",\"parameters\":{\"city\":\"NYC\"}}");
        let l_fin = llama.finish();
        assert!(l_fin.contains(&ToolEvent::CallEnd { index: 0 }));
        assert!(l_fin.contains(&call("get_weather", r#"{"city":"NYC"}"#)));
        assert_eq!(llama.calls(), 2);
    }
}
