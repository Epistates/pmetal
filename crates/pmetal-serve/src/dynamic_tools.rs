//! Mid-chat dynamic tool injection, declared-tool-name enforcement, and a
//! streaming tool-name span guard for speculative decoding.
//!
//! Adding a tool late in a conversation normally mutates the top-level tool
//! block and invalidates every cached KV prefix token after it. Accepting
//! `{"role": "system", "tools": [...]}` messages mid-conversation lets the
//! server render the newly added definitions in-place at that message's
//! position while keeping earlier prompt tokens bit-identical.
//!
//! [`DeclaredToolGuard`] enforces that only tools declared in the top-level
//! `tools` list or a mid-chat `{"role": "system", "tools": [...]}` message are
//! ever emitted as structured `tool_calls`. Undeclared calls are demoted back
//! to plain text content and counted via telemetry.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use pmetal_data::chat_templates::{ChatTemplate, ChatTemplateType, ToolDefinition};
use serde_json::{Value, json};

use crate::assemble::Piece;
use crate::tools::{ParsedCall, ToolChoice, ToolFormat};
use crate::types::ChatMessage;

/// Whether `template` can inject a `{"role": "system", "tools": [...]}` message
/// mid-chat without moving it into or mutating earlier prompt tokens.
///
/// Returns `false` for templates without a standalone system block (raw custom
/// prompts without Jinja, Alpaca/Vicuna/Llama2, and Mistral templates lacking
/// `[SYSTEM_PROMPT]`/`[/SYSTEM_PROMPT]`).
pub fn template_supports_dynamic_tools(template: &ChatTemplate) -> bool {
    match template.template_type {
        ChatTemplateType::Mistral => template
            .jinja_source
            .as_deref()
            .is_some_and(|src| src.contains("[SYSTEM_PROMPT]") && src.contains("[/SYSTEM_PROMPT]")),
        ChatTemplateType::Alpaca | ChatTemplateType::Vicuna | ChatTemplateType::Llama2 => false,
        ChatTemplateType::Custom => template.jinja_source.is_some(),
        _ => true,
    }
}

/// Return `true` if any `system`/`developer` message in `messages` declares
/// non-empty mid-chat `tools`.
pub fn has_mid_chat_tools(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|msg| {
        matches!(msg.role.as_str(), "system" | "developer")
            && msg.tools.as_ref().is_some_and(|t| !t.is_empty())
    })
}

/// Validate that all mid-chat `tools` entries use the supported `"function"` type.
pub fn validate_mid_chat_tools(messages: &[ChatMessage]) -> Result<(), (String, String)> {
    for (msg_idx, msg) in messages.iter().enumerate() {
        let Some(tools) = msg.tools.as_ref() else {
            continue;
        };
        if !matches!(msg.role.as_str(), "system" | "developer") {
            return Err((
                format!("messages.{msg_idx}.tools"),
                "mid-chat `tools` are only valid on `system` or `developer` messages".to_string(),
            ));
        }
        for (tool_idx, tool) in tools.iter().enumerate() {
            if tool.tool_type != "function" {
                return Err((
                    format!("messages.{msg_idx}.tools.{tool_idx}.type"),
                    format!(
                        "tools of type `{}` are not supported; only `function`",
                        tool.tool_type
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn tool_spec_json(tool: &ToolDefinition) -> Value {
    let mut fn_obj = serde_json::Map::new();
    fn_obj.insert("name".to_string(), json!(tool.function.name));
    if let Some(desc) = &tool.function.description {
        fn_obj.insert("description".to_string(), json!(desc));
    }
    if let Some(params) = &tool.function.parameters {
        fn_obj.insert("parameters".to_string(), params.clone());
    }
    json!({
        "type": "function",
        "function": Value::Object(fn_obj),
    })
}

fn tool_function_json(tool: &ToolDefinition) -> Value {
    let mut fn_obj = serde_json::Map::new();
    fn_obj.insert("name".to_string(), json!(tool.function.name));
    if let Some(desc) = &tool.function.description {
        fn_obj.insert("description".to_string(), json!(desc));
    }
    if let Some(params) = &tool.function.parameters {
        fn_obj.insert("parameters".to_string(), params.clone());
    }
    Value::Object(fn_obj)
}

fn write_sorted_json(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Ok(encoded) = serde_json::to_string(k) {
                    out.push_str(&encoded);
                }
                out.push(':');
                write_sorted_json(&map[*k], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_sorted_json(item, out);
            }
            out.push(']');
        }
        other => {
            if let Ok(encoded) = serde_json::to_string(other) {
                out.push_str(&encoded);
            }
        }
    }
}

fn render_compact_json_lines(
    tools: &[ToolDefinition],
    spec_fn: fn(&ToolDefinition) -> Value,
) -> String {
    tools
        .iter()
        .map(|t| serde_json::to_string(&spec_fn(t)).unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Render mid-chat tool definitions in the formatting convention of `template`
/// / `format`.
///
/// When `first` is `true` (no tools appeared in the initial top-level block),
/// the returned text also includes the call syntax instructions. When `false`,
/// it emits only the new declarations so the earlier prompt stays unchanged.
pub fn render_added_tools(
    template: &ChatTemplate,
    format: ToolFormat,
    added: &[ToolDefinition],
    first: bool,
) -> String {
    match template.template_type {
        ChatTemplateType::Inkling2 => {
            let mut out = String::new();
            let specs: Value = added
                .iter()
                .map(|t| {
                    json!({
                        "description": t.function.description.as_deref().unwrap_or(""),
                        "name": t.function.name,
                        "parameters": t.function.parameters.clone().unwrap_or_else(|| json!({})),
                        "type": "function",
                    })
                })
                .collect();
            write_sorted_json(&specs, &mut out);
            return if first {
                format!(
                    "The following tools are now available:\n\n{out}\n\n\
                     Invoke a tool using <|content_invoke_tool_json|>{{\"name\": ..., \"args\": {{...}}}}<|end_message|>."
                )
            } else {
                format!(
                    "The following tools are now available. Call them like any other tool:\n\n{out}"
                )
            };
        }
        ChatTemplateType::Mistral => {
            let arr = Value::Array(added.iter().map(tool_spec_json).collect());
            let json = serde_json::to_string(&arr).unwrap_or_default();
            return format!(
                "The following tools are now available. Call them like any other tool:\n\n{json}"
            );
        }
        ChatTemplateType::DeepSeek => {
            let lines = render_compact_json_lines(added, tool_function_json);
            return if first {
                format!(
                    "The following tools are now available:\n\n{lines}\n\n\
                     Invoke a tool using its declared JSON name and arguments."
                )
            } else {
                format!(
                    "The following tools are now available. Call them like any other tool:\n\n{lines}"
                )
            };
        }
        _ => {}
    }

    let definitions = match format {
        ToolFormat::Hermes | ToolFormat::QwenXml => {
            let lines = render_compact_json_lines(added, tool_spec_json);
            if first {
                let example = if format == ToolFormat::QwenXml {
                    "<tool_call>\n<function=example_name>\n<parameter=param>value</parameter>\n</function>\n</tool_call>"
                } else {
                    "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
                };
                return format!(
                    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                     You are provided with function signatures within <tools></tools> XML tags:\n\
                     <tools>\n{lines}\n</tools>\n\n\
                     For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n{example}"
                );
            }
            format!("<tools>\n{lines}\n</tools>")
        }
        ToolFormat::Mistral => {
            let arr = Value::Array(added.iter().map(tool_spec_json).collect());
            serde_json::to_string(&arr).unwrap_or_default()
        }
        ToolFormat::Inkling2 => {
            let mut out = String::new();
            let specs: Value = added.iter().map(tool_spec_json).collect();
            write_sorted_json(&specs, &mut out);
            out
        }
        ToolFormat::Llama3 | ToolFormat::Gemma4 | ToolFormat::Harmony => {
            render_compact_json_lines(added, tool_function_json)
        }
    };
    format!(
        "The following tools are now available. Call them like any other tool:\n\n{definitions}"
    )
}

/// Materialize mid-chat `{"role": "system", "tools": [...]}` messages in-place
/// without touching `base_tools` (the top-level tool list).
///
/// Returns `(materialized_messages, all_callable_tools)`. Earlier messages and
/// the initial top-level tool block remain bit-identical so KV prefix cache
/// entries stay valid across dynamic tool additions.
pub fn apply_dynamic_tools(
    template: &ChatTemplate,
    format: ToolFormat,
    messages: &[ChatMessage],
    base_tools: &[ToolDefinition],
    choice: &ToolChoice,
) -> (Vec<ChatMessage>, Vec<ToolDefinition>) {
    let mut materialized = Vec::with_capacity(messages.len());
    let mut callable = base_tools.to_vec();

    for msg in messages {
        let mut copy = msg.clone();
        if matches!(copy.role.as_str(), "system" | "developer")
            && let Some(added) = copy.tools.take()
            && !added.is_empty()
        {
            if *choice != ToolChoice::None {
                let rendered = render_added_tools(template, format, &added, callable.is_empty());
                if !copy.content.is_empty() {
                    copy.content.push_str("\n\n");
                }
                copy.content.push_str(&rendered);
            }
            for tool in added {
                match callable
                    .iter_mut()
                    .find(|existing| existing.function.name == tool.function.name)
                {
                    Some(known) => *known = tool,
                    None => callable.push(tool),
                }
            }
        }
        materialized.push(copy);
    }

    (materialized, callable)
}

/// Enforces that only declared tool names are ever emitted as structured
/// `tool_calls`. Undeclared calls are demoted safely back to plain text content
/// and counted atomically.
#[derive(Debug, Clone)]
pub struct DeclaredToolGuard {
    allowed: HashSet<String>,
    demoted_count: Arc<AtomicU64>,
}

impl DeclaredToolGuard {
    /// Collect all declared tool names from top-level `tools` and mid-chat
    /// `{"role": "system", "tools": [...]}` messages.
    pub fn from_request(
        top_level_tools: Option<&[ToolDefinition]>,
        messages: &[ChatMessage],
    ) -> Self {
        let mut allowed = HashSet::new();
        if let Some(tools) = top_level_tools {
            for tool in tools {
                allowed.insert(tool.function.name.clone());
            }
        }
        for msg in messages {
            if matches!(msg.role.as_str(), "system" | "developer")
                && let Some(tools) = &msg.tools
            {
                for tool in tools {
                    allowed.insert(tool.function.name.clone());
                }
            }
        }
        Self {
            allowed,
            demoted_count: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Build a guard from a resolved list of allowed tool definitions.
    pub fn from_definitions(defs: &[ToolDefinition]) -> Self {
        Self::from_names(defs.iter().map(|t| t.function.name.as_str()))
    }

    /// Build a guard from explicit allowed tool names.
    pub fn from_names<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            allowed: names.into_iter().map(Into::into).collect(),
            demoted_count: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Attach a shared external telemetry counter so demotions are surfaced in
    /// server health/metrics counters.
    pub fn with_counter(mut self, counter: Arc<AtomicU64>) -> Self {
        self.demoted_count = counter;
        self
    }

    /// Whether `name` is declared and permitted as a structured tool call.
    pub fn is_allowed(&self, name: &str) -> bool {
        self.allowed.contains(name)
    }

    /// Borrow the allowed tool name set.
    pub fn allowed_names(&self) -> &HashSet<String> {
        &self.allowed
    }

    /// Total undeclared tool calls demoted to plain text on this guard.
    pub fn demoted_count(&self) -> u64 {
        self.demoted_count.load(Ordering::Relaxed)
    }

    /// Partition parsed calls into `(allowed_calls, demoted_plain_text)`.
    /// Every undeclared call increments the demotion counter and is formatted
    /// safely as plain text rather than emitted as a structured `tool_call`.
    pub fn filter_calls(&self, calls: Vec<ParsedCall>) -> (Vec<ParsedCall>, Vec<String>) {
        let mut allowed = Vec::with_capacity(calls.len());
        let mut demoted_text = Vec::new();
        for call in calls {
            if self.is_allowed(&call.name) {
                allowed.push(call);
            } else {
                self.demoted_count.fetch_add(1, Ordering::Relaxed);
                demoted_text.push(format_demoted_call(&call.name, &call.arguments));
            }
        }
        (allowed, demoted_text)
    }

    /// Filter a single streaming [`Piece`] against the declared tool set.
    ///
    /// Tracks active streaming call indices in `demoted_streams` (`call_index -> (name, args)`)
    /// so an undeclared live-streamed call is buffered and emitted as plain
    /// text on `ToolCallEnd` rather than leaking any structured `ToolCallDelta`.
    pub fn filter_piece(
        &self,
        piece: Piece,
        demoted_streams: &mut HashMap<usize, (String, String)>,
    ) -> Option<Piece> {
        match piece {
            Piece::ToolCall(call) => {
                if self.is_allowed(&call.name) {
                    Some(Piece::ToolCall(call))
                } else {
                    self.demoted_count.fetch_add(1, Ordering::Relaxed);
                    Some(Piece::Content {
                        text: format_demoted_call(&call.name, &call.arguments),
                        logprobs: Vec::new(),
                    })
                }
            }
            Piece::ToolCallStart { index, name } => {
                if self.is_allowed(&name) {
                    Some(Piece::ToolCallStart { index, name })
                } else {
                    self.demoted_count.fetch_add(1, Ordering::Relaxed);
                    demoted_streams.insert(index, (name, String::new()));
                    None
                }
            }
            Piece::ToolCallArgDelta { index, delta } => {
                if let Some((_, buf)) = demoted_streams.get_mut(&index) {
                    buf.push_str(&delta);
                    None
                } else {
                    Some(Piece::ToolCallArgDelta { index, delta })
                }
            }
            Piece::ToolCallEnd { index } => {
                if let Some((name, args)) = demoted_streams.remove(&index) {
                    let raw = if args.is_empty() { "{}" } else { args.as_str() };
                    Some(Piece::Content {
                        text: format_demoted_call(&name, raw),
                        logprobs: Vec::new(),
                    })
                } else {
                    Some(Piece::ToolCallEnd { index })
                }
            }
            other => Some(other),
        }
    }
}

/// Format an undeclared tool call safely as plain text JSON content.
pub fn format_demoted_call(name: &str, raw_arguments: &str) -> String {
    let args: Value = serde_json::from_str(raw_arguments)
        .unwrap_or_else(|_| Value::String(raw_arguments.to_string()));
    json!({
        "name": name,
        "arguments": args,
    })
    .to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolNameSpanState {
    /// Outside any tool call marker.
    Outside,
    /// Inside `<tool_call>` before deciding XML vs JSON format.
    ToolCallWaitHeader,
    /// Inside `<function=NAME` until `>`.
    XmlFunctionName,
    /// Inside `<tool_call>` JSON object before `"name"` value completes.
    JsonWaitNameKey,
    /// Saw `"name"`, waiting for `:` and opening `"`.
    JsonWaitNameColon,
    /// Inside the JSON `"name"` string value.
    JsonInNameValue { escaped: bool },
    /// Inside `<tool_call>` past the tool name (in arguments) until `</tool_call>`.
    ToolCallBody,
    /// Inside `[TOOL_CALLS]NAME` until `[ARGS]`, `{`, or newline.
    MistralName,
    /// Inside `<|tool_call>call:NAME` until `{` or `<tool_call|>`.
    GemmaName,
    /// Inside `to=functions.NAME` until `<|constrain|>`, `<|message|>`, or `<|call|>`.
    HarmonyName,
    /// Inside `<｜DSML｜ invoke name="NAME"` until closing `"`.
    DsmlName { escaped: bool },
}

const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const XML_FN_OPEN: &str = "<function=";
const MISTRAL_OPEN: &str = "[TOOL_CALLS]";
const MISTRAL_ARGS: &str = "[ARGS]";
const INKLING_OPEN: &str = "<|content_invoke_tool_json|>";
const INKLING_CLOSE: &str = "<|end_message|>";
const GEMMA_OPEN: &str = "<|tool_call>";
const GEMMA_CLOSE: &str = "<tool_call|>";
const HARMONY_OPEN: &str = "to=functions.";
const HARMONY_CLOSE: &str = "<|call|>";
const DSML_OPEN: &str = "<｜DSML｜ invoke name=\"";

/// Lightweight streaming state machine returning `true` when the end of `text`
/// sits inside an open `<tool_call>` / tool-name span.
///
/// Speculative decoding uses this guard to skip drafting across tool names so
/// drafts never propose undeclared names or stall verification.
pub fn is_inside_tool_name_span(text: &str) -> bool {
    let mut state = ToolNameSpanState::Outside;
    let mut i = 0usize;

    while i < text.len() {
        let rest = &text[i..];
        match state {
            ToolNameSpanState::Outside => {
                if rest.starts_with(TOOL_CALL_OPEN) {
                    state = ToolNameSpanState::ToolCallWaitHeader;
                    i += TOOL_CALL_OPEN.len();
                } else if rest.starts_with(INKLING_OPEN) {
                    state = ToolNameSpanState::JsonWaitNameKey;
                    i += INKLING_OPEN.len();
                } else if rest.starts_with(MISTRAL_OPEN) {
                    state = ToolNameSpanState::MistralName;
                    i += MISTRAL_OPEN.len();
                } else if rest.starts_with(GEMMA_OPEN) {
                    state = ToolNameSpanState::GemmaName;
                    i += GEMMA_OPEN.len();
                } else if rest.starts_with(HARMONY_OPEN) {
                    state = ToolNameSpanState::HarmonyName;
                    i += HARMONY_OPEN.len();
                } else if rest.starts_with(DSML_OPEN) {
                    state = ToolNameSpanState::DsmlName { escaped: false };
                    i += DSML_OPEN.len();
                } else if let Some(ch) = rest.chars().next() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            ToolNameSpanState::ToolCallWaitHeader => {
                if rest.starts_with(TOOL_CALL_CLOSE) {
                    state = ToolNameSpanState::Outside;
                    i += TOOL_CALL_CLOSE.len();
                } else if rest.starts_with(XML_FN_OPEN) {
                    state = ToolNameSpanState::XmlFunctionName;
                    i += XML_FN_OPEN.len();
                } else if rest.starts_with('{') {
                    state = ToolNameSpanState::JsonWaitNameKey;
                    i += 1;
                } else if let Some(ch) = rest.chars().next() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            ToolNameSpanState::XmlFunctionName => {
                if rest.starts_with('>') {
                    state = ToolNameSpanState::ToolCallBody;
                    i += 1;
                } else if rest.starts_with(TOOL_CALL_CLOSE) {
                    state = ToolNameSpanState::Outside;
                    i += TOOL_CALL_CLOSE.len();
                } else if let Some(ch) = rest.chars().next() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            ToolNameSpanState::JsonWaitNameKey => {
                if rest.starts_with(TOOL_CALL_CLOSE) {
                    state = ToolNameSpanState::Outside;
                    i += TOOL_CALL_CLOSE.len();
                } else if rest.starts_with(INKLING_CLOSE) {
                    state = ToolNameSpanState::Outside;
                    i += INKLING_CLOSE.len();
                } else if rest.starts_with("\"name\"") {
                    state = ToolNameSpanState::JsonWaitNameColon;
                    i += "\"name\"".len();
                } else if rest.starts_with('}') {
                    state = ToolNameSpanState::Outside;
                    i += 1;
                } else if let Some(ch) = rest.chars().next() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            ToolNameSpanState::JsonWaitNameColon => {
                if rest.starts_with(TOOL_CALL_CLOSE) {
                    state = ToolNameSpanState::Outside;
                    i += TOOL_CALL_CLOSE.len();
                } else if rest.starts_with(INKLING_CLOSE) {
                    state = ToolNameSpanState::Outside;
                    i += INKLING_CLOSE.len();
                } else if rest.starts_with('"') {
                    state = ToolNameSpanState::JsonInNameValue { escaped: false };
                    i += 1;
                } else if let Some(ch) = rest.chars().next() {
                    if !ch.is_whitespace() && ch != ':' {
                        state = ToolNameSpanState::JsonWaitNameKey;
                    }
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            ToolNameSpanState::JsonInNameValue { escaped } => {
                if let Some(ch) = rest.chars().next() {
                    if escaped {
                        state = ToolNameSpanState::JsonInNameValue { escaped: false };
                    } else if ch == '\\' {
                        state = ToolNameSpanState::JsonInNameValue { escaped: true };
                    } else if ch == '"' {
                        state = ToolNameSpanState::ToolCallBody;
                    }
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            ToolNameSpanState::ToolCallBody => {
                if rest.starts_with(TOOL_CALL_CLOSE) {
                    state = ToolNameSpanState::Outside;
                    i += TOOL_CALL_CLOSE.len();
                } else if rest.starts_with(INKLING_CLOSE) {
                    state = ToolNameSpanState::Outside;
                    i += INKLING_CLOSE.len();
                } else if let Some(ch) = rest.chars().next() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            ToolNameSpanState::MistralName => {
                if rest.starts_with(MISTRAL_ARGS) {
                    state = ToolNameSpanState::Outside;
                    i += MISTRAL_ARGS.len();
                } else if rest.starts_with('[') || rest.starts_with('{') {
                    state = ToolNameSpanState::JsonWaitNameKey;
                    i += 1;
                } else if rest.starts_with('\n') {
                    state = ToolNameSpanState::Outside;
                    i += 1;
                } else if let Some(ch) = rest.chars().next() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            ToolNameSpanState::GemmaName => {
                if rest.starts_with('{') {
                    state = ToolNameSpanState::Outside;
                    i += 1;
                } else if rest.starts_with(GEMMA_CLOSE) {
                    state = ToolNameSpanState::Outside;
                    i += GEMMA_CLOSE.len();
                } else if let Some(ch) = rest.chars().next() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            ToolNameSpanState::HarmonyName => {
                if rest.starts_with("<|constrain|>")
                    || rest.starts_with("<|message|>")
                    || rest.starts_with(HARMONY_CLOSE)
                {
                    state = ToolNameSpanState::Outside;
                    if let Some(ch) = rest.chars().next() {
                        i += ch.len_utf8();
                    }
                } else if let Some(ch) = rest.chars().next() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            ToolNameSpanState::DsmlName { escaped } => {
                if let Some(ch) = rest.chars().next() {
                    if escaped {
                        state = ToolNameSpanState::DsmlName { escaped: false };
                    } else if ch == '\\' {
                        state = ToolNameSpanState::DsmlName { escaped: true };
                    } else if ch == '"' {
                        state = ToolNameSpanState::Outside;
                    }
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
        }
    }

    !matches!(
        state,
        ToolNameSpanState::Outside | ToolNameSpanState::ToolCallBody
    )
}

#[cfg(test)]
#[path = "dynamic_tools_tests.rs"]
mod tests;
