//! Function-calling full-duplex (`FcDuplex`) protocol, XML/JSON serialization,
//! schema-guided parameter casting, constrained-decoding FSM, and dual-slot
//! streaming session for MiniCPM-o 5.5 (`fc_protocol.py` + `cap_fc_duplex.py`).

use std::collections::{HashMap, HashSet};

use pmetal_cache::kv_cache::{KVCache, MambaCache};
use pmetal_data::Tokenizer;
use pmetal_data::minicpm_image::MiniCpmProcessedImage;
use pmetal_models::architectures::minicpmo_vision::{
    CanvasImageSpec, CanvasStreamPositions, MiniCpmOVisionModel,
};
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_vocoder::token2wav::{
    T2wFlushPolicy, TOKEN2WAV_SAMPLE_RATE, Token2Wav, Token2WavStreamSession, VoicePromptCache,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{Result, SpeechError};
use crate::omni::minicpmo::{
    MiniCpmOAudioEncoder, MiniCpmOAudioStreamCache, MiniCpmOTtsDecoder, MiniCpmOTtsSampling,
    MiniCpmOTtsSessionState, SplitMix64, StreamingAudioEncodeOptions, StreamingMelProcessor,
};
use crate::omni::minicpmo_duplex::{
    DUPLEX_CHUNK_MS, DUPLEX_CNN_REDUNDANCY_MS, DUPLEX_FIRST_CHUNK_MS, DUPLEX_INPUT_SAMPLE_RATE,
    DuplexLlmBackend, KvSlidingWindowConfig, LsDecisionMode, last_hidden_row, last_logits_f32,
    sample_duplex_token, speak_probability,
};

/// Semantic keys for all 46 MiniCPM-o 5.5 `FcDuplex` protocol special tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcSpecialTokenKey {
    /// `<|im_start|>`
    ImStart,
    /// `<|im_end|>`
    ImEnd,
    /// `<|audio_start|>`
    AudioStart,
    /// `<|audio_end|>`
    AudioEnd,
    /// `<unit>`
    UnitStart,
    /// `</unit>`
    UnitEnd,
    /// `<user_video_slot>`
    UserVideoSlotStart,
    /// `</user_video_slot>`
    UserVideoSlotEnd,
    /// `<image>`
    ImageStart,
    /// `<|image_placeholder|>` (raw tokenizer token `<unk>`, ID 248077)
    ImagePlaceholder,
    /// `</image>`
    ImageEnd,
    /// `<slice>`
    SliceStart,
    /// `</slice>`
    SliceEnd,
    /// `<user_audio_slot>`
    UserAudioSlotStart,
    /// `<|audio_placeholder|>` (raw tokenizer token `<|audio|>`, ID 248096)
    AudioPlaceholder,
    /// `</user_audio_slot>`
    UserAudioSlotEnd,
    /// `<input_event_slot>`
    InputEventSlotStart,
    /// `</input_event_slot>`
    InputEventSlotEnd,
    /// `<tool_response_event>` (raw tokenizer `<tool_response_event>`, `<tool_response>` fallback)
    ToolResponseStart,
    /// `</tool_response_event>` (`</tool_response>` fallback)
    ToolResponseEnd,
    /// `<tool_response_event>`
    ToolResponseEventStart,
    /// `</tool_response_event>`
    ToolResponseEventEnd,
    /// `<standalone_event>`
    StandaloneEventStart,
    /// `</standalone_event>`
    StandaloneEventEnd,
    /// `<tool_call_id>`
    ToolCallIdStart,
    /// `</tool_call_id>`
    ToolCallIdEnd,
    /// `<|tool_started|>`
    ToolStarted,
    /// `<|event_budget_reached|>`
    EventBudgetReached,
    /// `<|tool_response_streaming|>`
    ToolResponseStreaming,
    /// `<ai_spoken_slot>`
    AiSpokenSlotStart,
    /// `</ai_spoken_slot>`
    AiSpokenSlotEnd,
    /// `<|listen|>`
    Listen,
    /// `<|speak|>`
    Speak,
    /// `<|spoken_slot_eos|>` (raw tokenizer token `<|chunk_eos|>`, ID 248114)
    SpokenSlotEos,
    /// `<|spoken_turn_eos|>` (raw tokenizer token `<|turn_eos|>`, ID 248143)
    SpokenTurnEos,
    /// `<|tts_pad|>`
    TtsPad,
    /// `<ai_non_spoken_slot>`
    AiNonSpokenSlotStart,
    /// `</ai_non_spoken_slot>`
    AiNonSpokenSlotEnd,
    /// `<|no_action|>`
    NoAction,
    /// `<think>`
    ThinkStart,
    /// `</think>`
    ThinkEnd,
    /// `<tool_call>`
    ToolCallStart,
    /// `</tool_call>`
    ToolCallEnd,
    /// `<|non_spoken_eos|>`
    NonSpokenEos,
    /// `<|non_spoken_budget_reached|>`
    NonSpokenBudgetReached,
    /// `<|non_spoken_hold|>`
    NonSpokenHold,
    /// `<|non_spoken_abort|>`
    NonSpokenAbort,
}

impl FcSpecialTokenKey {
    /// Complete list of all protocol special token keys.
    pub const ALL: &'static [FcSpecialTokenKey] = &[
        Self::ImStart,
        Self::ImEnd,
        Self::AudioStart,
        Self::AudioEnd,
        Self::UnitStart,
        Self::UnitEnd,
        Self::UserVideoSlotStart,
        Self::UserVideoSlotEnd,
        Self::ImageStart,
        Self::ImagePlaceholder,
        Self::ImageEnd,
        Self::SliceStart,
        Self::SliceEnd,
        Self::UserAudioSlotStart,
        Self::AudioPlaceholder,
        Self::UserAudioSlotEnd,
        Self::InputEventSlotStart,
        Self::InputEventSlotEnd,
        Self::ToolResponseStart,
        Self::ToolResponseEnd,
        Self::ToolResponseEventStart,
        Self::ToolResponseEventEnd,
        Self::StandaloneEventStart,
        Self::StandaloneEventEnd,
        Self::ToolCallIdStart,
        Self::ToolCallIdEnd,
        Self::ToolStarted,
        Self::EventBudgetReached,
        Self::ToolResponseStreaming,
        Self::AiSpokenSlotStart,
        Self::AiSpokenSlotEnd,
        Self::Listen,
        Self::Speak,
        Self::SpokenSlotEos,
        Self::SpokenTurnEos,
        Self::TtsPad,
        Self::AiNonSpokenSlotStart,
        Self::AiNonSpokenSlotEnd,
        Self::NoAction,
        Self::ThinkStart,
        Self::ThinkEnd,
        Self::ToolCallStart,
        Self::ToolCallEnd,
        Self::NonSpokenEos,
        Self::NonSpokenBudgetReached,
        Self::NonSpokenHold,
        Self::NonSpokenAbort,
    ];

    /// Candidate raw tokenizer strings in priority order matching `fc_protocol.py`.
    pub fn candidates(self) -> &'static [&'static str] {
        match self {
            Self::ImStart => &["<|im_start|>"],
            Self::ImEnd => &["<|im_end|>"],
            Self::AudioStart => &["<|audio_start|>"],
            Self::AudioEnd => &["<|audio_end|>"],
            Self::UnitStart => &["<unit>", "<|unit|>"],
            Self::UnitEnd => &["</unit>", "<|unit|>"],
            Self::UserVideoSlotStart => &["<user_video_slot>"],
            Self::UserVideoSlotEnd => &["</user_video_slot>"],
            Self::ImageStart => &["<image>"],
            Self::ImagePlaceholder => &["<|image_placeholder|>", "<unk>"],
            Self::ImageEnd => &["</image>"],
            Self::SliceStart => &["<slice>"],
            Self::SliceEnd => &["</slice>"],
            Self::UserAudioSlotStart => &["<user_audio_slot>"],
            Self::AudioPlaceholder => &["<|audio_placeholder|>", "<|audio|>"],
            Self::UserAudioSlotEnd => &["</user_audio_slot>"],
            Self::InputEventSlotStart => &["<input_event_slot>"],
            Self::InputEventSlotEnd => &["</input_event_slot>"],
            Self::ToolResponseStart => &["<tool_response>", "<|tool_response|>"],
            Self::ToolResponseEnd => &["</tool_response>", "<|tool_response|>"],
            Self::ToolResponseEventStart => &["<tool_response_event>"],
            Self::ToolResponseEventEnd => &["</tool_response_event>"],
            Self::StandaloneEventStart => &["<standalone_event>"],
            Self::StandaloneEventEnd => &["</standalone_event>"],
            Self::ToolCallIdStart => &["<tool_call_id>"],
            Self::ToolCallIdEnd => &["</tool_call_id>"],
            Self::ToolStarted => &["<|tool_started|>"],
            Self::EventBudgetReached => &["<|event_budget_reached|>"],
            Self::ToolResponseStreaming => &["<|tool_response_streaming|>"],
            Self::AiSpokenSlotStart => &["<ai_spoken_slot>"],
            Self::AiSpokenSlotEnd => &["</ai_spoken_slot>"],
            Self::Listen => &["<|listen|>"],
            Self::Speak => &["<|speak|>"],
            Self::SpokenSlotEos => &["<|spoken_slot_eos|>", "<|chunk_eos|>"],
            Self::SpokenTurnEos => &["<|spoken_turn_eos|>", "<|turn_eos|>"],
            Self::TtsPad => &["<|tts_pad|>"],
            Self::AiNonSpokenSlotStart => &["<ai_non_spoken_slot>"],
            Self::AiNonSpokenSlotEnd => &["</ai_non_spoken_slot>"],
            Self::NoAction => &["<|no_action|>"],
            Self::ThinkStart => &["<think>"],
            Self::ThinkEnd => &["</think>"],
            Self::ToolCallStart => &["<tool_call>"],
            Self::ToolCallEnd => &["</tool_call>"],
            Self::NonSpokenEos => &["<|non_spoken_eos|>"],
            Self::NonSpokenBudgetReached => &["<|non_spoken_budget_reached|>"],
            Self::NonSpokenHold => &["<|non_spoken_hold|>"],
            Self::NonSpokenAbort => &["<|non_spoken_abort|>"],
        }
    }
}

/// Fixed-ID registry for all MiniCPM-o 5.5 `FcDuplex` protocol control tokens.
#[derive(Debug, Clone)]
pub struct FcTokenRegistry {
    key_to_id: HashMap<FcSpecialTokenKey, u32>,
    id_to_key: HashMap<u32, FcSpecialTokenKey>,
    all_special_ids: HashSet<u32>,
}

impl FcTokenRegistry {
    /// Build a registry from a loaded HF tokenizer, verifying all 47 keys exist.
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Result<Self> {
        let inner = tokenizer.inner();
        let mut key_to_id = HashMap::with_capacity(FcSpecialTokenKey::ALL.len());
        let mut id_to_key = HashMap::with_capacity(FcSpecialTokenKey::ALL.len());
        let mut all_special_ids: HashSet<u32> =
            inner.get_added_tokens_decoder().keys().copied().collect();
        let mut missing = Vec::new();

        for &key in FcSpecialTokenKey::ALL {
            let found = key
                .candidates()
                .iter()
                .find_map(|cand| inner.token_to_id(cand));
            match found {
                Some(id) => {
                    key_to_id.insert(key, id);
                    id_to_key.entry(id).or_insert(key);
                    all_special_ids.insert(id);
                }
                None => missing.push(format!("{key:?}")),
            }
        }
        if !missing.is_empty() {
            return Err(SpeechError::Config(format!(
                "tokenizer missing required FcDuplex special tokens: {}",
                missing.join(", ")
            )));
        }
        Ok(Self {
            key_to_id,
            id_to_key,
            all_special_ids,
        })
    }

    /// Construct a registry directly from an explicit mapping (used by unit tests).
    pub fn from_map(key_to_id: HashMap<FcSpecialTokenKey, u32>, extra_special_ids: &[u32]) -> Self {
        let mut id_to_key = HashMap::with_capacity(key_to_id.len());
        let mut all_special_ids: HashSet<u32> = extra_special_ids.iter().copied().collect();
        for (&k, &id) in &key_to_id {
            id_to_key.entry(id).or_insert(k);
            all_special_ids.insert(id);
        }
        Self {
            key_to_id,
            id_to_key,
            all_special_ids,
        }
    }

    /// Resolve a semantic key to its token ID.
    pub fn id(&self, key: FcSpecialTokenKey) -> Result<u32> {
        self.key_to_id
            .get(&key)
            .copied()
            .ok_or_else(|| SpeechError::Config(format!("FcTokenRegistry missing key {key:?}")))
    }

    /// Reverse-lookup the semantic key for a token ID, if it is a protocol control token.
    pub fn key_of(&self, token_id: u32) -> Option<FcSpecialTokenKey> {
        self.id_to_key.get(&token_id).copied()
    }

    /// Whether `token_id` is an ordinary (non-added, non-protocol) vocabulary token.
    pub fn is_ordinary_token_id(&self, token_id: u32) -> bool {
        !self.all_special_ids.contains(&token_id)
    }

    /// Whether `token_id` is any registered protocol control or added token.
    pub fn is_special(&self, token_id: u32) -> bool {
        self.all_special_ids.contains(&token_id)
    }

    /// Maximum registered protocol special token ID.
    pub fn max_special_id(&self) -> u32 {
        self.id_to_key.keys().copied().max().unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// Tool Definitions, XML/JSON Serialization & Schema-Guided Casting
// ---------------------------------------------------------------------------

/// Wire serialization format for tool calls inside `<tool_call>...</tool_call>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FcToolFormat {
    /// MiniCPM4 schema-guided XML (`<function name="..."><param name="...">...</param></function>`).
    #[default]
    MiniCpm4Xml,
    /// OpenAI JSON (`{"name": "...", "arguments": {...}}`).
    OpenAiJson,
}

/// Function signature inside an OpenAI-compatible [`FcToolDef`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FcFunctionDef {
    /// Function name.
    pub name: String,
    /// Optional human-readable description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema describing the function parameters object.
    #[serde(default)]
    pub parameters: Value,
    /// Optional strict-mode indicator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// OpenAI-compatible function tool definition.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FcToolDef {
    /// Tool type (typically `"function"`).
    #[serde(rename = "type", default = "default_function_type")]
    pub tool_type: String,
    /// Function definition payload.
    pub function: FcFunctionDef,
}

fn default_function_type() -> String {
    "function".to_string()
}

/// Serialized/deserialized function call.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FcToolCall {
    /// Call identifier (may be empty prior to assignment).
    pub id: String,
    /// Target function name.
    pub name: String,
    /// Parsed JSON object of arguments.
    pub arguments: Value,
}

/// Outcome of attempting to parse a raw `<tool_call>` wire string against tool definitions.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParsedFcToolCall {
    /// Raw wire string emitted between `<tool_call>` and `</tool_call>`.
    pub wire: String,
    /// Extracted function name, if identified.
    pub name: Option<String>,
    /// Cast JSON argument object on success.
    pub arguments: Option<Value>,
    /// Diagnostic error string on failure.
    pub error: Option<String>,
}

/// Render the verbatim `<tools>...</tools>` system-prompt block matching `fc_protocol.py`.
pub fn render_tool_system_block(tools: &[FcToolDef], format: FcToolFormat) -> Result<String> {
    if tools.is_empty() {
        return Ok(String::new());
    }
    let defs_json = serde_json::to_string(tools)
        .map_err(|e| SpeechError::Config(format!("serialize tool definitions: {e}")))?;
    let guidelines = match format {
        FcToolFormat::MiniCpm4Xml => {
            "\nTool usage guidelines:\n\
             - You may call zero or more functions. If no function calls are needed, \
             just answer normally and do not include any <function ... </function>.\n\
             - When calling a function, return an XML object within <function ... </function> using:\n\
             <function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n\
             - param-value may be multi-line. If it contains <, & or newline characters, \
             wrap it in a CDATA block: \
             <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>"
        }
        FcToolFormat::OpenAiJson => {
            "\nTool usage guidelines:\n\
             - You may call zero or more functions. If no function calls are needed, \
             just answer normally.\n\
             - When calling a function, respond with a JSON object containing \
             \"name\" and \"arguments\" fields."
        }
    };
    Ok(format!(
        "You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n{defs_json}\n</tools>\n{guidelines}"
    ))
}

fn escape_xml_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

fn escape_xml_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\r' => out.push_str("&#13;"),
            _ => out.push(ch),
        }
    }
    out
}

fn encode_xml_body(text: &str) -> String {
    if text.contains('\r') || text.contains("]]>") {
        escape_xml_text(text)
    } else if text.contains('<') || text.contains('&') || text.contains('\n') {
        format!("<![CDATA[{text}]]>")
    } else {
        text.to_string()
    }
}

fn has_illegal_xml_char(text: &str) -> bool {
    text.chars().any(|ch| {
        let cp = ch as u32;
        !matches!(cp, 0x09 | 0x0A | 0x0D | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
    })
}

/// Serialize a structured [`FcToolCall`] into MiniCPM4 XML or OpenAI JSON wire format.
pub fn serialize_tool_call(call: &FcToolCall, format: FcToolFormat) -> Result<String> {
    match format {
        FcToolFormat::OpenAiJson => serde_json::to_string(&serde_json::json!({
            "name": call.name,
            "arguments": call.arguments,
        }))
        .map_err(|e| SpeechError::Config(format!("serialize JSON tool call: {e}"))),
        FcToolFormat::MiniCpm4Xml => {
            if has_illegal_xml_char(&call.name) {
                return Err(SpeechError::Config(format!(
                    "function name contains illegal XML characters: {:?}",
                    call.name
                )));
            }
            let obj = call.arguments.as_object().ok_or_else(|| {
                SpeechError::Config("tool call arguments must be a JSON object".into())
            })?;
            let mut out = format!("<function name=\"{}\">", escape_xml_attr(&call.name));
            for (pname, val) in obj {
                if has_illegal_xml_char(pname) {
                    return Err(SpeechError::Config(format!(
                        "param name contains illegal XML characters: {pname:?}"
                    )));
                }
                let text = match val {
                    Value::String(s) => s.clone(),
                    other => serde_json::to_string(other).map_err(|e| {
                        SpeechError::Config(format!("serialize param {pname}: {e}"))
                    })?,
                };
                if has_illegal_xml_char(&text) {
                    return Err(SpeechError::Config(format!(
                        "param {pname:?} contains illegal XML characters"
                    )));
                }
                out.push_str(&format!(
                    "<param name=\"{}\">{}</param>",
                    escape_xml_attr(pname),
                    encode_xml_body(&text)
                ));
            }
            out.push_str("</function>");
            Ok(out)
        }
    }
}

fn unescape_xml_entities(input: &str) -> Result<String> {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        let semi = after
            .find(';')
            .ok_or_else(|| SpeechError::Config("unterminated XML entity reference".into()))?;
        let ent = &after[..semi];
        match ent {
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "amp" => out.push('&'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            s if s.starts_with("#x") || s.starts_with("#X") => {
                let code = u32::from_str_radix(&s[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or_else(|| SpeechError::Config(format!("invalid hex XML entity &{s};")))?;
                out.push(code);
            }
            s if s.starts_with('#') => {
                let code = s[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or_else(|| SpeechError::Config(format!("invalid XML entity &{s};")))?;
                out.push(code);
            }
            other => {
                return Err(SpeechError::Config(format!(
                    "unknown XML entity reference &{other};"
                )));
            }
        }
        rest = &after[semi + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

fn parse_name_attr(attrs: &str, tag: &str) -> Result<String> {
    let trimmed = attrs.trim();
    let Some(idx) = trimmed.find("name=") else {
        return Err(SpeechError::Config(format!(
            "<{tag}> is missing the name attribute"
        )));
    };
    let after = trimmed[idx + 5..].trim_start();
    let mut chars = after.chars();
    let quote = chars
        .next()
        .filter(|&c| c == '"' || c == '\'')
        .ok_or_else(|| SpeechError::Config(format!("<{tag}> name attribute must be quoted")))?;
    let body = &after[1..];
    let end = body.find(quote).ok_or_else(|| {
        SpeechError::Config(format!("<{tag}> name attribute is missing closing quote"))
    })?;
    unescape_xml_entities(&body[..end])
}

type ParsedXmlToolCall = (String, Vec<(String, Option<String>)>);

fn parse_xml_tool_call(wire: &str) -> Result<ParsedXmlToolCall> {
    let s = wire.trim();
    if !s.starts_with("<function") {
        return Err(SpeechError::Config(
            "tool call root tag must be <function>".into(),
        ));
    }
    let open_end = s
        .find('>')
        .ok_or_else(|| SpeechError::Config("unterminated <function> opening tag".into()))?;
    let fn_attrs = &s["<function".len()..open_end];
    if !fn_attrs.is_empty() && !fn_attrs.starts_with(|c: char| c.is_ascii_whitespace()) {
        return Err(SpeechError::Config(
            "tool call root tag must be <function>".into(),
        ));
    }
    let fn_name = parse_name_attr(fn_attrs, "function")?;
    let after_open = &s[open_end + 1..];
    let Some(inner) = after_open.strip_suffix("</function>") else {
        return Err(SpeechError::Config(
            "tool call is missing closing </function> tag".into(),
        ));
    };

    let mut params = Vec::new();
    let mut rest = inner.trim();
    while !rest.is_empty() {
        if !rest.starts_with("<param") {
            return Err(SpeechError::Config(
                "only <param> elements are allowed inside <function>".into(),
            ));
        }
        let p_open_end = rest
            .find('>')
            .ok_or_else(|| SpeechError::Config("unterminated <param> opening tag".into()))?;
        let p_header = &rest["<param".len()..p_open_end];
        let self_closing = p_header.trim_end().ends_with('/');
        let p_attrs = if self_closing {
            p_header.trim_end().trim_end_matches('/')
        } else {
            p_header
        };
        let p_name = parse_name_attr(p_attrs, "param")?;
        if self_closing {
            params.push((p_name, None));
            rest = rest[p_open_end + 1..].trim();
            continue;
        }
        let mut cursor = &rest[p_open_end + 1..];
        let mut text = String::new();
        let mut saw_content = false;
        loop {
            if let Some(after_cdata) = cursor.strip_prefix("<![CDATA[") {
                let end = after_cdata.find("]]>").ok_or_else(|| {
                    SpeechError::Config("unterminated CDATA block inside <param>".into())
                })?;
                text.push_str(&after_cdata[..end]);
                saw_content = true;
                cursor = &after_cdata[end + 3..];
            } else if let Some(after_close) = cursor.strip_prefix("</param>") {
                let val = if saw_content || !text.is_empty() {
                    Some(text)
                } else {
                    None
                };
                params.push((p_name, val));
                rest = after_close.trim();
                break;
            } else {
                let next_cdata = cursor.find("<![CDATA[").unwrap_or(cursor.len());
                let next_close = cursor.find("</param>").ok_or_else(|| {
                    SpeechError::Config(format!("missing </param> for parameter {p_name:?}"))
                })?;
                let chunk_end = next_cdata.min(next_close);
                if chunk_end > 0 {
                    let unescaped = unescape_xml_entities(&cursor[..chunk_end])?;
                    if !unescaped.is_empty() {
                        saw_content = true;
                    }
                    text.push_str(&unescaped);
                }
                cursor = &cursor[chunk_end..];
            }
        }
    }
    Ok((fn_name, params))
}

fn decode_json_pointer_part(part: &str) -> String {
    part.replace("~1", "/").replace("~0", "~")
}

fn resolve_local_ref<'a>(root: &'a Value, reference: &str, path: &str) -> Result<&'a Value> {
    let pointer = reference.strip_prefix("#/").ok_or_else(|| {
        SpeechError::Config(format!(
            "$ref at '{path}' only supports local JSON pointers, got {reference:?}"
        ))
    })?;
    let mut node = root;
    for raw in pointer.split('/') {
        let part = decode_json_pointer_part(raw);
        node = node.get(&part).ok_or_else(|| {
            SpeechError::Config(format!("cannot resolve $ref {reference:?} at '{path}'"))
        })?;
    }
    if !node.is_object() {
        return Err(SpeechError::Config(format!(
            "$ref {reference:?} at '{path}' does not point to a schema object"
        )));
    }
    Ok(node)
}

fn cast_single_type(text: &str, ty: &str, path: &str) -> Result<Value> {
    match ty {
        "null" => {
            if text == "null" {
                Ok(Value::Null)
            } else {
                Err(SpeechError::Config(format!(
                    "'{path}' expected null, got {text:?}"
                )))
            }
        }
        "string" => Ok(Value::String(text.to_string())),
        "boolean" => match text {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            _ => Err(SpeechError::Config(format!(
                "'{path}' expected boolean ('true'/'false'), got {text:?}"
            ))),
        },
        "integer" => text
            .parse::<i64>()
            .map(|n| Value::Number(n.into()))
            .map_err(|e| {
                SpeechError::Config(format!("'{path}' expected integer, got {text:?}: {e}"))
            }),
        "number" => {
            let val: Value = serde_json::from_str(text).map_err(|e| {
                SpeechError::Config(format!("'{path}' expected number, got {text:?}: {e}"))
            })?;
            if val.is_number() {
                Ok(val)
            } else {
                Err(SpeechError::Config(format!(
                    "'{path}' expected number, got {val}"
                )))
            }
        }
        "array" => {
            let val: Value = serde_json::from_str(text)
                .map_err(|e| SpeechError::Config(format!("'{path}' expected JSON array: {e}")))?;
            if val.is_array() {
                Ok(val)
            } else {
                Err(SpeechError::Config(format!(
                    "'{path}' expected array, got {val}"
                )))
            }
        }
        "object" => {
            let val: Value = serde_json::from_str(text)
                .map_err(|e| SpeechError::Config(format!("'{path}' expected JSON object: {e}")))?;
            if val.is_object() {
                Ok(val)
            } else {
                Err(SpeechError::Config(format!(
                    "'{path}' expected object, got {val}"
                )))
            }
        }
        other => Err(SpeechError::Config(format!(
            "invalid JSON Schema type {other:?} at '{path}'"
        ))),
    }
}

/// Schema-guided value casting matching `fc_protocol.cast_by_schema`.
pub fn cast_by_schema(text: Option<&str>, schema: &Value, root_schema: &Value) -> Result<Value> {
    let mut seen = Vec::new();
    cast_by_schema_inner(text, schema, root_schema, "/", &mut seen)
}

fn cast_by_schema_inner(
    text: Option<&str>,
    schema: &Value,
    root_schema: &Value,
    path: &str,
    seen_refs: &mut Vec<String>,
) -> Result<Value> {
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        if seen_refs.iter().any(|r| r == reference) {
            return Err(SpeechError::Config(format!(
                "circular $ref {reference:?} at '{path}'"
            )));
        }
        let resolved = resolve_local_ref(root_schema, reference, path)?;
        seen_refs.push(reference.to_string());
        let res = cast_by_schema_inner(text, resolved, root_schema, path, seen_refs);
        seen_refs.pop();
        return res;
    }

    if let Some(subs) = schema
        .get("anyOf")
        .or_else(|| schema.get("oneOf"))
        .and_then(Value::as_array)
    {
        let mut last_err = None;
        for (i, sub) in subs.iter().enumerate() {
            match cast_by_schema_inner(
                text,
                sub,
                root_schema,
                &format!("{path}/anyOf/{i}"),
                seen_refs,
            ) {
                Ok(val) => return Ok(val),
                Err(e) => last_err = Some(e),
            }
        }
        return Err(last_err.unwrap_or_else(|| {
            SpeechError::Config(format!("all anyOf/oneOf branches failed at '{path}'"))
        }));
    }

    let types: Vec<&str> = match schema.get("type") {
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(arr)) => arr.iter().filter_map(Value::as_str).collect(),
        _ => {
            return Err(SpeechError::Config(format!(
                "missing schema type at '{path}'"
            )));
        }
    };

    let Some(raw) = text else {
        if types.contains(&"null") {
            return Ok(Value::Null);
        }
        if types.contains(&"string") {
            return Ok(Value::String(String::new()));
        }
        return Err(SpeechError::Config(format!(
            "empty element at '{path}' not allowed for types {types:?}"
        )));
    };
    if raw == "null" && types.contains(&"null") {
        return Ok(Value::Null);
    }

    let mut last_err = None;
    for ty in &types {
        match cast_single_type(raw, ty, path) {
            Ok(v) => return Ok(v),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        SpeechError::Config(format!("value {raw:?} at '{path}' did not match {types:?}"))
    }))
}

/// Deserialize a raw `<tool_call>` wire string strictly against `definition`.
pub fn deserialize_tool_call(
    wire: &str,
    definition: &FcToolDef,
    format: FcToolFormat,
) -> Result<FcToolCall> {
    match format {
        FcToolFormat::OpenAiJson => {
            let val: Value = serde_json::from_str(wire)
                .map_err(|e| SpeechError::Config(format!("tool call is not valid JSON: {e}")))?;
            let obj = val.as_object().ok_or_else(|| {
                SpeechError::Config("tool call top level must be a JSON object".into())
            })?;
            let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
                SpeechError::Config("JSON tool call missing string 'name'".into())
            })?;
            if name != definition.function.name {
                return Err(SpeechError::Config(format!(
                    "tool call name {name:?} does not match definition {:?}",
                    definition.function.name
                )));
            }
            let args = obj
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            if !args.is_object() {
                return Err(SpeechError::Config(
                    "JSON tool call 'arguments' must be an object".into(),
                ));
            }
            Ok(FcToolCall {
                id: String::new(),
                name: name.to_string(),
                arguments: args,
            })
        }
        FcToolFormat::MiniCpm4Xml => {
            let (fn_name, params) = parse_xml_tool_call(wire)?;
            if fn_name != definition.function.name {
                return Err(SpeechError::Config(format!(
                    "tool call name {fn_name:?} does not match definition {:?}",
                    definition.function.name
                )));
            }
            let root_schema = &definition.function.parameters;
            let properties = root_schema.get("properties").and_then(Value::as_object);
            let mut args = Map::new();
            for (pname, raw_val) in params {
                let prop_schema = properties.and_then(|p| p.get(&pname)).ok_or_else(|| {
                    SpeechError::Config(format!(
                        "<param name={pname:?}> is not defined on tool {fn_name:?}"
                    ))
                })?;
                let cast = cast_by_schema(raw_val.as_deref(), prop_schema, root_schema)?;
                args.insert(pname, cast);
            }
            Ok(FcToolCall {
                id: String::new(),
                name: fn_name,
                arguments: Value::Object(args),
            })
        }
    }
}

fn extract_wire_tool_name(wire: &str) -> Option<String> {
    if let Some(idx) = wire.find("name=\"") {
        let rest = &wire[idx + 6..];
        let end = rest.find('"')?;
        return Some(rest[..end].to_string());
    }
    if let Ok(val) = serde_json::from_str::<Value>(wire)
        && let Some(name) = val.get("name").and_then(Value::as_str)
    {
        return Some(name.to_string());
    }
    None
}

/// Deserialize a raw tool call wire string against a list of candidate definitions,
/// capturing any error in [`ParsedFcToolCall::error`] rather than aborting the unit.
pub fn safe_deserialize_tool_call(
    wire: &str,
    definitions: &[FcToolDef],
    format: FcToolFormat,
) -> ParsedFcToolCall {
    let mut out = ParsedFcToolCall {
        wire: wire.to_string(),
        name: None,
        arguments: None,
        error: None,
    };
    if definitions.is_empty() {
        out.error = Some("no tool definition available to deserialize".into());
        return out;
    }
    let def = if let Some(target) = extract_wire_tool_name(wire) {
        out.name = Some(target.clone());
        match definitions.iter().find(|d| d.function.name == target) {
            Some(d) => d,
            None => {
                out.error = Some(format!(
                    "tool {target:?} is not in the provided tool definitions"
                ));
                return out;
            }
        }
    } else if definitions.len() == 1 {
        &definitions[0]
    } else {
        out.error =
            Some("tool call wire has no parsable name and multiple tool definitions exist".into());
        return out;
    };
    match deserialize_tool_call(wire, def, format) {
        Ok(call) => {
            out.name = Some(call.name);
            out.arguments = Some(call.arguments);
        }
        Err(e) => {
            out.error = Some(e.to_string());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Protocol FSM & Constrained Decoding (`fc_protocol.py`)
// ---------------------------------------------------------------------------

/// Actor responsible for emitting a symbol in the FSM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcActor {
    /// Emitted by the language model.
    Model,
    /// Force-fed by the duplex runtime framework.
    Framework,
}

/// Current track of the duplex unit state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcTrack {
    /// Structural frame marker or prefill block.
    Frame,
    /// Inside `<ai_spoken_slot>...</ai_spoken_slot>`.
    Spoken,
    /// Inside `<ai_non_spoken_slot>...</ai_non_spoken_slot>`.
    NonSpoken,
}

/// High-level phase of the dual-slot `FcDuplex` protocol FSM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcPhase {
    /// Waiting for system prompt prefill.
    BeforeSystem,
    /// Between TDM units (ready for `<unit>` or session end).
    BetweenUnits,
    /// Inside `<unit>`, waiting for unit prefill.
    UnitOpen,
    /// Unit prefill complete, waiting for `<ai_spoken_slot>`.
    Prefilled,
    /// Decoding inside `<ai_spoken_slot>`.
    Spoken,
    /// Spoken slot finished, waiting for `</ai_spoken_slot>`.
    SpokenDone,
    /// Spoken slot closed, waiting for `<ai_non_spoken_slot>`.
    SpokenClosed,
    /// Decoding inside `<ai_non_spoken_slot>`.
    NonSpoken,
    /// Non-spoken slot finished, waiting for `</ai_non_spoken_slot>`.
    NonSpokenDone,
    /// Non-spoken slot closed, waiting for `</unit>`.
    NonSpokenClosed,
    /// Session ended.
    Ended,
}

/// Sub-state inside `<ai_spoken_slot>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpokenStep {
    /// Position 0 decision step (`<|listen|>` / `<|speak|>` / legacy `<|tts_pad|>`).
    First,
    /// Immediately after `<|speak|>` before any ordinary text token.
    SpeakNoText,
    /// After emitting at least one ordinary spoken token.
    SpeakText,
    /// Immediately after `<|spoken_turn_eos|>`.
    AfterTurnEos,
    /// Immediately after `<|tts_pad|>` (revised protocol).
    AfterPad,
}

/// Active `<think>` or `<tool_call>` wrapper in `<ai_non_spoken_slot>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcWrapper {
    /// `<think>...</think>`
    Think,
    /// `<tool_call>...</tool_call>`
    ToolCall,
}

/// `<|tts_pad|>` placement rules matching `FsmConfig.tts_pad_protocol`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TtsPadProtocol {
    /// Revised protocol: `<|tts_pad|>` follows `<|speak|>` only during an open turn.
    #[default]
    Revised,
    /// Legacy protocol: `<|tts_pad|>` appears directly at decision step 0 of an open turn.
    Legacy,
}

/// FSM alphabet symbol: either a concrete protocol special token or an abstract class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcSymbol {
    /// Concrete control token.
    Key(FcSpecialTokenKey),
    /// Any ordinary vocabulary token.
    Ordinary,
    /// Framework system prefill marker.
    SystemPrefill,
    /// Framework unit prefill marker.
    UnitPrefill,
    /// Framework session end marker.
    SessionEnd,
}

/// Legal next symbols returned by [`FcProtocolFsm::options`].
#[derive(Debug, Clone)]
pub struct FcStepOptions {
    /// Current track.
    pub track: FcTrack,
    /// Symbols legal for the model to emit.
    pub model: HashSet<FcSymbol>,
    /// Symbols legal for the framework to force-feed.
    pub framework: HashSet<FcSymbol>,
}

impl FcStepOptions {
    /// Return the unique forced `(symbol, actor)` when only one transition exists
    /// and it is not the broad `Ordinary` class.
    pub fn forced(&self) -> Option<(FcSymbol, FcActor)> {
        if self.model.len() + self.framework.len() != 1 {
            return None;
        }
        if let Some(&sym) = self.model.iter().next() {
            return (sym != FcSymbol::Ordinary).then_some((sym, FcActor::Model));
        }
        self.framework
            .iter()
            .next()
            .map(|&sym| (sym, FcActor::Framework))
    }

    fn allows(&self, sym: FcSymbol, actor: Option<FcActor>) -> bool {
        match actor {
            Some(FcActor::Model) => self.model.contains(&sym),
            Some(FcActor::Framework) => self.framework.contains(&sym),
            None => self.model.contains(&sym) || self.framework.contains(&sym),
        }
    }
}

/// Configuration of [`FcProtocolFsm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FcFsmConfig {
    /// Allow opening another `<think>`/`<tool_call>` wrapper in the same non-spoken slot.
    pub allow_multi_wrapper_per_slot: bool,
    /// `<|tts_pad|>` placement rules.
    pub tts_pad_protocol: TtsPadProtocol,
}

impl Default for FcFsmConfig {
    fn default() -> Self {
        Self {
            allow_multi_wrapper_per_slot: true,
            tts_pad_protocol: TtsPadProtocol::Revised,
        }
    }
}

/// Exact Rust port of `fc_protocol.ProtocolFsm` for dual-slot constrained decoding.
#[derive(Debug, Clone)]
pub struct FcProtocolFsm {
    config: FcFsmConfig,
    phase: FcPhase,
    unit_index: i64,
    turn_open: bool,
    wrapper: Option<FcWrapper>,
    wrapper_payload: usize,
    eos_owed: bool,
    spoken: SpokenStep,
    turn_open_at_slot_start: bool,
    ns_first: bool,
    ns_cur: Option<FcWrapper>,
    ns_closed: usize,
    ns_n_decode: usize,
}

impl FcProtocolFsm {
    /// Construct a fresh FSM starting in [`FcPhase::BeforeSystem`].
    pub fn new(config: FcFsmConfig) -> Self {
        Self {
            config,
            phase: FcPhase::BeforeSystem,
            unit_index: -1,
            turn_open: false,
            wrapper: None,
            wrapper_payload: 0,
            eos_owed: false,
            spoken: SpokenStep::First,
            turn_open_at_slot_start: false,
            ns_first: true,
            ns_cur: None,
            ns_closed: 0,
            ns_n_decode: 0,
        }
    }

    /// Current FSM phase.
    pub fn phase(&self) -> FcPhase {
        self.phase
    }

    /// Active cross-unit non-spoken wrapper, if one is currently open.
    pub fn active_wrapper(&self) -> Option<FcWrapper> {
        self.ns_cur.or(self.wrapper)
    }

    /// Whether the session may legally terminate right now.
    pub fn can_end_session(&self) -> bool {
        self.phase == FcPhase::BetweenUnits && self.wrapper.is_none() && self.unit_index >= 0
    }

    /// Compute the exact set of legal next symbols.
    pub fn options(&self) -> FcStepOptions {
        use FcSpecialTokenKey as K;
        let frame = |sym: FcSymbol| {
            let mut framework = HashSet::new();
            framework.insert(sym);
            FcStepOptions {
                track: FcTrack::Frame,
                model: HashSet::new(),
                framework,
            }
        };
        match self.phase {
            FcPhase::BeforeSystem => frame(FcSymbol::SystemPrefill),
            FcPhase::BetweenUnits => frame(FcSymbol::Key(K::UnitStart)),
            FcPhase::UnitOpen => frame(FcSymbol::UnitPrefill),
            FcPhase::Prefilled => frame(FcSymbol::Key(K::AiSpokenSlotStart)),
            FcPhase::SpokenDone => frame(FcSymbol::Key(K::AiSpokenSlotEnd)),
            FcPhase::SpokenClosed => frame(FcSymbol::Key(K::AiNonSpokenSlotStart)),
            FcPhase::NonSpokenDone => frame(FcSymbol::Key(K::AiNonSpokenSlotEnd)),
            FcPhase::NonSpokenClosed => frame(FcSymbol::Key(K::UnitEnd)),
            FcPhase::Ended => FcStepOptions {
                track: FcTrack::Frame,
                model: HashSet::new(),
                framework: HashSet::new(),
            },
            FcPhase::Spoken => {
                let mut model = HashSet::new();
                let legacy = self.config.tts_pad_protocol == TtsPadProtocol::Legacy;
                match self.spoken {
                    SpokenStep::First => {
                        if self.turn_open {
                            model.insert(FcSymbol::Key(K::Speak));
                            if legacy {
                                model.insert(FcSymbol::Key(K::TtsPad));
                            }
                        } else {
                            model.insert(FcSymbol::Key(K::Listen));
                            model.insert(FcSymbol::Key(K::Speak));
                        }
                    }
                    SpokenStep::SpeakNoText => {
                        model.insert(FcSymbol::Ordinary);
                        model.insert(FcSymbol::Key(K::SpokenTurnEos));
                        if !legacy && self.turn_open_at_slot_start {
                            model.insert(FcSymbol::Key(K::TtsPad));
                        }
                    }
                    SpokenStep::SpeakText => {
                        model.insert(FcSymbol::Ordinary);
                        model.insert(FcSymbol::Key(K::SpokenTurnEos));
                        model.insert(FcSymbol::Key(K::SpokenSlotEos));
                    }
                    SpokenStep::AfterPad | SpokenStep::AfterTurnEos => {
                        model.insert(FcSymbol::Key(K::SpokenSlotEos));
                    }
                }
                FcStepOptions {
                    track: FcTrack::Spoken,
                    model,
                    framework: HashSet::new(),
                }
            }
            FcPhase::NonSpoken => {
                let mut model = HashSet::new();
                let mut framework = HashSet::new();
                if self.ns_n_decode >= 1 {
                    framework.insert(FcSymbol::Key(K::NonSpokenBudgetReached));
                }
                if let Some(cur) = self.ns_cur {
                    model.insert(FcSymbol::Ordinary);
                    // Forbid closing an empty <tool_call></tool_call>.
                    if !(cur == FcWrapper::ToolCall && self.wrapper_payload == 0) {
                        let closer = match cur {
                            FcWrapper::Think => K::ThinkEnd,
                            FcWrapper::ToolCall => K::ToolCallEnd,
                        };
                        model.insert(FcSymbol::Key(closer));
                    }
                } else if self.ns_first && !self.eos_owed {
                    model.insert(FcSymbol::Key(K::NoAction));
                    model.insert(FcSymbol::Key(K::ThinkStart));
                    model.insert(FcSymbol::Key(K::ToolCallStart));
                } else {
                    model.insert(FcSymbol::Key(K::NonSpokenEos));
                    if self.config.allow_multi_wrapper_per_slot {
                        model.insert(FcSymbol::Key(K::ThinkStart));
                        model.insert(FcSymbol::Key(K::ToolCallStart));
                    }
                }
                FcStepOptions {
                    track: FcTrack::NonSpoken,
                    model,
                    framework,
                }
            }
        }
    }

    /// Advance the FSM by one symbol, returning a protocol error if illegal.
    pub fn advance(&mut self, symbol: FcSymbol, actor: Option<FcActor>) -> Result<()> {
        use FcSpecialTokenKey as K;
        if symbol == FcSymbol::SessionEnd {
            if !self.can_end_session() {
                return Err(SpeechError::Config(format!(
                    "cannot end FcDuplex session in phase {:?}",
                    self.phase
                )));
            }
            self.phase = FcPhase::Ended;
            return Ok(());
        }
        let opts = self.options();
        if !opts.allows(symbol, actor) {
            return Err(SpeechError::Config(format!(
                "FcProtocolFsm violation in phase {:?}: disallowed symbol {symbol:?}",
                self.phase
            )));
        }
        match self.phase {
            FcPhase::BeforeSystem => self.phase = FcPhase::BetweenUnits,
            FcPhase::BetweenUnits => {
                self.unit_index += 1;
                self.phase = FcPhase::UnitOpen;
            }
            FcPhase::UnitOpen => self.phase = FcPhase::Prefilled,
            FcPhase::Prefilled => {
                self.spoken = SpokenStep::First;
                self.turn_open_at_slot_start = self.turn_open;
                self.phase = FcPhase::Spoken;
            }
            FcPhase::SpokenDone => self.phase = FcPhase::SpokenClosed,
            FcPhase::SpokenClosed => {
                self.ns_first = true;
                self.ns_cur = self.wrapper;
                self.ns_closed = 0;
                self.ns_n_decode = 0;
                self.phase = FcPhase::NonSpoken;
            }
            FcPhase::NonSpokenDone => self.phase = FcPhase::NonSpokenClosed,
            FcPhase::NonSpokenClosed => self.phase = FcPhase::BetweenUnits,
            FcPhase::Ended => {}
            FcPhase::Spoken => match symbol {
                FcSymbol::Key(K::TtsPad)
                    if self.config.tts_pad_protocol != TtsPadProtocol::Legacy =>
                {
                    self.spoken = SpokenStep::AfterPad;
                }
                FcSymbol::Key(K::Listen)
                | FcSymbol::Key(K::TtsPad)
                | FcSymbol::Key(K::SpokenSlotEos) => {
                    self.phase = FcPhase::SpokenDone;
                }
                FcSymbol::Key(K::Speak) => {
                    self.turn_open = true;
                    self.spoken = SpokenStep::SpeakNoText;
                }
                FcSymbol::Ordinary => {
                    self.spoken = SpokenStep::SpeakText;
                }
                FcSymbol::Key(K::SpokenTurnEos) => {
                    self.turn_open = false;
                    self.spoken = SpokenStep::AfterTurnEos;
                }
                _ => {}
            },
            FcPhase::NonSpoken => {
                if symbol == FcSymbol::Key(K::NonSpokenBudgetReached) {
                    self.wrapper = self.ns_cur;
                    self.eos_owed = self.ns_cur.is_none();
                    if self.ns_cur.is_none() {
                        self.wrapper_payload = 0;
                    }
                    self.phase = FcPhase::NonSpokenDone;
                    return Ok(());
                }
                self.ns_first = false;
                self.ns_n_decode += 1;
                match symbol {
                    FcSymbol::Key(K::NoAction) | FcSymbol::Key(K::NonSpokenEos) => {
                        self.wrapper = None;
                        self.wrapper_payload = 0;
                        self.eos_owed = false;
                        self.phase = FcPhase::NonSpokenDone;
                    }
                    FcSymbol::Key(K::ThinkStart) => {
                        self.ns_cur = Some(FcWrapper::Think);
                        self.wrapper_payload = 0;
                        self.eos_owed = false;
                    }
                    FcSymbol::Key(K::ToolCallStart) => {
                        self.ns_cur = Some(FcWrapper::ToolCall);
                        self.wrapper_payload = 0;
                        self.eos_owed = false;
                    }
                    FcSymbol::Key(K::ThinkEnd) | FcSymbol::Key(K::ToolCallEnd) => {
                        self.ns_cur = None;
                        self.ns_closed += 1;
                        self.wrapper = None;
                        self.wrapper_payload = 0;
                        self.eos_owed = false;
                    }
                    FcSymbol::Ordinary => {
                        self.wrapper_payload += 1;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

/// Incremental constrained decoder wrapping [`FcProtocolFsm`] and [`FcTokenRegistry`].
#[derive(Debug, Clone)]
pub struct FcConstrainedDecoder {
    /// Active protocol FSM.
    pub fsm: FcProtocolFsm,
    registry: FcTokenRegistry,
    unit_start_id: u32,
    spoken_start_id: u32,
    pos: usize,
    system_done: bool,
    in_unit_prefill: bool,
    /// Total forced model tokens short-circuited.
    pub forced_steps: usize,
    /// Total logit masking steps applied.
    pub masked_steps: usize,
}

impl FcConstrainedDecoder {
    /// Create a constrained decoder for the given registry and FSM configuration.
    pub fn new(registry: FcTokenRegistry, config: FcFsmConfig) -> Result<Self> {
        let unit_start_id = registry.id(FcSpecialTokenKey::UnitStart)?;
        let spoken_start_id = registry.id(FcSpecialTokenKey::AiSpokenSlotStart)?;
        Ok(Self {
            fsm: FcProtocolFsm::new(config),
            registry,
            unit_start_id,
            spoken_start_id,
            pos: 0,
            system_done: false,
            in_unit_prefill: false,
            forced_steps: 0,
            masked_steps: 0,
        })
    }

    fn sync(&mut self, output_ids: &[u32]) -> Result<()> {
        while self.pos < output_ids.len() {
            let tid = output_ids[self.pos];
            if !self.system_done {
                if tid != self.unit_start_id {
                    self.pos += 1;
                    continue;
                }
                self.fsm.advance(FcSymbol::SystemPrefill, None)?;
                self.system_done = true;
            }
            if self.in_unit_prefill {
                if tid != self.spoken_start_id {
                    self.pos += 1;
                    continue;
                }
                self.fsm.advance(FcSymbol::UnitPrefill, None)?;
                self.in_unit_prefill = false;
            }
            let sym = if let Some(k) = self.registry.key_of(tid) {
                FcSymbol::Key(k)
            } else if self.registry.is_ordinary_token_id(tid) {
                FcSymbol::Ordinary
            } else {
                return Err(SpeechError::Config(format!(
                    "encountered unknown control token ID {tid} outside FcDuplex protocol"
                )));
            };
            self.fsm.advance(sym, None)?;
            self.pos += 1;
            if tid == self.unit_start_id {
                self.in_unit_prefill = true;
            }
        }
        Ok(())
    }

    /// Synchronize against `output_ids` and constrain `logits` in place.
    ///
    /// Returns `Ok(Some(forced_token_id))` when the FSM allows exactly one model
    /// token, or `Ok(None)` after setting disallowed logits to `-inf`.
    pub fn step(&mut self, output_ids: &[u32], logits: &mut [f32]) -> Result<Option<u32>> {
        self.sync(output_ids)?;
        let opts = self.fsm.options();
        if let Some((FcSymbol::Key(key), FcActor::Model)) = opts.forced() {
            self.forced_steps += 1;
            return Ok(Some(self.registry.id(key)?));
        }
        if opts.model.is_empty() {
            return Err(SpeechError::Config(format!(
                "FcConstrainedDecoder has no model-selectable token in phase {:?}",
                self.fsm.phase()
            )));
        }
        let allow_ordinary = opts.model.contains(&FcSymbol::Ordinary);
        let allowed_ids: HashSet<u32> = opts
            .model
            .iter()
            .filter_map(|sym| match sym {
                FcSymbol::Key(k) => self.registry.id(*k).ok(),
                _ => None,
            })
            .collect();
        for (idx, val) in logits.iter_mut().enumerate() {
            let tid = idx as u32;
            let ok = allowed_ids.contains(&tid)
                || (allow_ordinary && self.registry.is_ordinary_token_id(tid));
            if !ok {
                *val = f32::NEG_INFINITY;
            }
        }
        self.masked_steps += 1;
        Ok(None)
    }
}

// ---------------------------------------------------------------------------
// Dual-Slot `FcDuplexSession` (`cap_fc_duplex.py`)
// ---------------------------------------------------------------------------

/// Event injected into `<input_event_slot>` at the start of an `FcDuplex` unit.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum FcInputEvent {
    /// Result returned from a completed tool call.
    ToolResponse {
        /// Identifier matching the invoked tool call.
        call_id: String,
        /// String or JSON-serialized response payload.
        content: String,
    },
    /// Notification that an asynchronous tool call has begun executing.
    ToolStarted {
        /// Identifier matching the invoked tool call.
        call_id: String,
    },
    /// Standalone external event message.
    StandaloneEvent {
        /// Event text payload.
        content: String,
    },
}

/// Completed span emitted inside `<ai_non_spoken_slot>`.
#[derive(Debug, Clone, PartialEq)]
pub enum FcClosedSpan {
    /// Completed `<think>...</think>` reasoning span.
    Think(String),
    /// Completed `<tool_call>...</tool_call>` parsed against active tool definitions.
    ToolCall(ParsedFcToolCall),
}

/// Configuration for [`FcDuplexSession`].
#[derive(Debug, Clone)]
pub struct FcDuplexConfig {
    /// Wire format for tool definitions and tool calls.
    pub tool_format: FcToolFormat,
    /// Enable FSM-backed constrained decoding.
    pub constrained_decoding: bool,
    /// `<|tts_pad|>` placement rules.
    pub tts_pad_protocol: TtsPadProtocol,
    /// Listen/speak gating mode.
    pub ls_decision_mode: LsDecisionMode,
    /// Binary softmax speak threshold (`0.3` default).
    pub speak_threshold: f32,
    /// Max spoken tokens per unit (`24` default in `cap_fc_duplex.py`).
    pub max_spoken_tokens: usize,
    /// Max non-spoken tokens per unit (`64` default to accommodate XML tool calls).
    pub max_non_spoken_tokens: usize,
    /// Greedy argmax decoding flag (`true` default in `cap_fc_duplex.py`).
    pub greedy: bool,
    /// Sampling temperature when `!greedy`.
    pub temperature: f32,
    /// Sampling top-k when `!greedy`.
    pub top_k: usize,
    /// Sampling top-p when `!greedy`.
    pub top_p: f32,
    /// Sign-safe repetition penalty.
    pub repetition_penalty: f32,
    /// Repetition penalty history window.
    pub repetition_window: usize,
    /// Generate streaming TTS/Token2Wav waveform chunks.
    pub generate_audio: bool,
    /// Number of audio mel bins (`80`).
    pub audio_num_mel_bins: usize,
    /// S3 TTS sampling configuration.
    pub tts_sampling: MiniCpmOTtsSampling,
    /// Token2Wav turn-start policy (defaults to [`T2wFlushPolicy::fc_duplex`]).
    pub t2w_policy: T2wFlushPolicy,
    /// Optional sliding-window KV surgery policy.
    pub kv_window: Option<KvSlidingWindowConfig>,
    /// Maximum allocated KV cache capacity.
    pub max_kv_capacity: usize,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
}

impl Default for FcDuplexConfig {
    fn default() -> Self {
        Self {
            tool_format: FcToolFormat::MiniCpm4Xml,
            constrained_decoding: true,
            tts_pad_protocol: TtsPadProtocol::Revised,
            ls_decision_mode: LsDecisionMode::Binary,
            speak_threshold: 0.3,
            max_spoken_tokens: 24,
            max_non_spoken_tokens: 64,
            greedy: true,
            temperature: 0.7,
            top_k: 100,
            top_p: 0.8,
            repetition_penalty: 1.05,
            repetition_window: 512,
            generate_audio: false,
            audio_num_mel_bins: 80,
            tts_sampling: MiniCpmOTtsSampling {
                temperature: 0.8,
                repetition_penalty: 1.05,
                max_new_tokens: 26,
                ..MiniCpmOTtsSampling::default()
            },
            t2w_policy: T2wFlushPolicy::fc_duplex(),
            kv_window: Some(KvSlidingWindowConfig::default()),
            max_kv_capacity: 16_384,
            seed: None,
        }
    }
}

/// Output produced by one complete dual-slot `FcDuplex` unit.
#[derive(Debug, Clone)]
pub struct FcUnitOutput {
    /// Zero-based unit index.
    pub unit_index: usize,
    /// Whether `<|listen|>` was chosen in the spoken slot.
    pub is_listen: bool,
    /// Whether `<|speak|>` was emitted in the spoken slot.
    pub is_speaking: bool,
    /// Binary probability `P(speak | listen, speak)` at decision step 0.
    pub p_speak: Option<f32>,
    /// Spoken text emitted during `<ai_spoken_slot>`.
    pub spoken_text: String,
    /// Spoken non-control token IDs emitted during `<ai_spoken_slot>`.
    pub spoken_token_ids: Vec<u32>,
    /// Whether `<|spoken_turn_eos|>` closed the spoken turn.
    pub end_of_turn: bool,
    /// Optional 24 kHz mono PCM chunk from Token2Wav.
    pub audio_24k: Option<Vec<f32>>,
    /// Number of S3 acoustic tokens generated.
    pub n_tts_tokens: usize,
    /// Raw token IDs emitted in `<ai_non_spoken_slot>`.
    pub non_spoken_ids: Vec<u32>,
    /// Reason the non-spoken slot closed (`"no_action"`, `"eos"`, `"abort"`, `"budget_reached"`).
    pub non_spoken_terminator: Option<String>,
    /// Completed `<think>` / `<tool_call>` spans closed in this unit.
    pub closed_spans: Vec<FcClosedSpan>,
    /// Whether barge-in was triggered prior to this unit.
    pub barge_in_triggered: bool,
    /// Tokens evicted by KV sliding-window surgery prior to this unit.
    pub kv_evicted_tokens: usize,
    /// Retained attention KV cache length after this unit.
    pub kv_seq_len: usize,
}

/// Dual-slot streaming function-calling duplex session (`cap_fc_duplex.py`).
pub struct FcDuplexSession {
    /// Resolved 47-key protocol token registry.
    pub registry: FcTokenRegistry,
    /// Session configuration.
    pub config: FcDuplexConfig,
    tools: Vec<FcToolDef>,
    kv_cache: KVCache,
    mamba_cache: MambaCache,
    canvas_pos: CanvasStreamPositions,
    mel_processor: StreamingMelProcessor,
    audio_stream_cache: MiniCpmOAudioStreamCache,
    audio_buffer: Vec<f32>,
    audio_chunk_idx: usize,
    unit_index: usize,
    system_sink_len: usize,
    output_ids: Vec<u32>,
    spoken_generated_tokens: Vec<u32>,
    spoken_turn_open: bool,
    current_unit_open: bool,
    spoken_slot_open: bool,
    non_spoken_slot_open: bool,
    spoken_logits: Option<Vec<f32>>,
    non_spoken_logits: Option<Vec<f32>>,
    non_spoken_mode: Option<FcWrapper>,
    think_buf: Vec<u32>,
    tool_call_buf: Vec<u32>,
    constrained: Option<FcConstrainedDecoder>,
    tts_state: Option<MiniCpmOTtsSessionState>,
    t2w_stream: Option<Token2WavStreamSession>,
    rng: SplitMix64,
}

/// Output produced by [`FcDuplexSession::streaming_spoken_generate`].
#[derive(Debug, Clone)]
pub struct FcSpokenOutput {
    /// Whether `<|listen|>` was chosen.
    pub is_listen: bool,
    /// Whether `<|speak|>` was emitted.
    pub is_speaking: bool,
    /// Binary probability `P(speak | listen, speak)` at decision step 0.
    pub p_speak: Option<f32>,
    /// Spoken ordinary token IDs emitted in this unit.
    pub token_ids: Vec<u32>,
    /// Decoded spoken text.
    pub text: String,
    /// Whether `<|spoken_turn_eos|>` ended the turn.
    pub end_of_turn: bool,
    /// Synthesized 24 kHz mono PCM waveform chunk (or silence when listening).
    pub audio_24k: Option<Vec<f32>>,
    /// Number of S3 acoustic tokens generated by TTS.
    pub n_tts_tokens: usize,
}

impl FcDuplexSession {
    /// Create a fresh dual-slot `FcDuplexSession`.
    pub fn new(
        llm: &impl DuplexLlmBackend,
        registry: FcTokenRegistry,
        config: FcDuplexConfig,
        audio_encoder_layers: usize,
        tts: Option<&MiniCpmOTtsDecoder>,
        t2w: Option<&Token2Wav>,
    ) -> Result<Self> {
        let (kv_cache, mamba_cache) = llm.create_caches(config.max_kv_capacity);
        let mel_processor = StreamingMelProcessor::new(
            config.audio_num_mel_bins,
            DUPLEX_CHUNK_MS,
            Some(DUPLEX_FIRST_CHUNK_MS),
            DUPLEX_CNN_REDUNDANCY_MS,
            Some(30.0),
            10.0,
        )?;
        let constrained = if config.constrained_decoding {
            Some(FcConstrainedDecoder::new(
                registry.clone(),
                FcFsmConfig {
                    allow_multi_wrapper_per_slot: true,
                    tts_pad_protocol: config.tts_pad_protocol,
                },
            )?)
        } else {
            None
        };
        let tts_state = tts.map(|d| d.new_session_state(4096, config.seed));
        let t2w_stream = if config.generate_audio {
            if let Some(voc) = t2w {
                Some(Token2WavStreamSession::new(
                    config.t2w_policy,
                    voc.flow.pre_lookahead_len,
                )?)
            } else {
                None
            }
        } else {
            None
        };
        Ok(Self {
            registry,
            rng: SplitMix64::from_seed(config.seed),
            config,
            tools: Vec::new(),
            kv_cache,
            mamba_cache,
            canvas_pos: CanvasStreamPositions::new(),
            mel_processor,
            audio_stream_cache: MiniCpmOAudioStreamCache::new(audio_encoder_layers),
            audio_buffer: Vec::new(),
            audio_chunk_idx: 0,
            unit_index: 0,
            system_sink_len: 0,
            output_ids: Vec::new(),
            spoken_generated_tokens: Vec::new(),
            spoken_turn_open: false,
            current_unit_open: false,
            spoken_slot_open: false,
            non_spoken_slot_open: false,
            spoken_logits: None,
            non_spoken_logits: None,
            non_spoken_mode: None,
            think_buf: Vec::new(),
            tool_call_buf: Vec::new(),
            constrained,
            tts_state,
            t2w_stream,
        })
    }

    /// Active tool definitions bound to this session.
    pub fn tools(&self) -> &[FcToolDef] {
        &self.tools
    }

    /// Current retained KV cache length.
    pub fn kv_seq_len(&self) -> usize {
        self.kv_cache.seq_len()
    }

    /// Recorded system-prompt sink length protected during KV surgery.
    pub fn system_sink_len(&self) -> usize {
        self.system_sink_len
    }

    /// Recorded audit token stream emitted so far.
    pub fn output_ids(&self) -> &[u32] {
        &self.output_ids
    }

    fn feed_embeddings(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        embeds: &Array,
        positions: &Array,
    ) -> Result<(Array, Array)> {
        llm.forward_embeddings(embeds, positions, &mut self.kv_cache, &mut self.mamba_cache)
    }

    fn feed_ids(&mut self, llm: &mut impl DuplexLlmBackend, ids: &[u32]) -> Result<(Array, Array)> {
        self.output_ids.extend_from_slice(ids);
        let embeds = llm.embed_tokens(ids)?;
        let pos = self.canvas_pos.text(ids.len());
        self.feed_embeddings(llm, &embeds, &pos.array())
    }

    fn encode_ordinary(&self, tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let ids = tokenizer
            .encode(text)
            .map_err(|e| SpeechError::Config(format!("ordinary encode failed: {e}")))?;
        Ok(ids)
    }

    fn event_ids(&self, tokenizer: &Tokenizer, events: &[FcInputEvent]) -> Result<Vec<u32>> {
        use FcSpecialTokenKey as K;
        if events.is_empty() {
            return Ok(Vec::new());
        }
        let mut ids = vec![self.registry.id(K::InputEventSlotStart)?];
        for ev in events {
            match ev {
                FcInputEvent::StandaloneEvent { content } => {
                    ids.push(self.registry.id(K::StandaloneEventStart)?);
                    ids.extend(self.encode_ordinary(tokenizer, content)?);
                    ids.push(self.registry.id(K::StandaloneEventEnd)?);
                }
                FcInputEvent::ToolStarted { call_id } => {
                    ids.push(self.registry.id(K::ToolResponseEventStart)?);
                    ids.push(self.registry.id(K::ToolCallIdStart)?);
                    ids.extend(self.encode_ordinary(tokenizer, call_id)?);
                    ids.push(self.registry.id(K::ToolCallIdEnd)?);
                    ids.push(self.registry.id(K::ToolStarted)?);
                    ids.push(self.registry.id(K::ToolResponseEventEnd)?);
                }
                FcInputEvent::ToolResponse { call_id, content } => {
                    ids.push(self.registry.id(K::ToolResponseEventStart)?);
                    ids.push(self.registry.id(K::ToolCallIdStart)?);
                    ids.extend(self.encode_ordinary(tokenizer, call_id)?);
                    ids.push(self.registry.id(K::ToolCallIdEnd)?);
                    ids.push(self.registry.id(K::ToolResponseStart)?);
                    ids.extend(self.encode_ordinary(tokenizer, content)?);
                    ids.push(self.registry.id(K::ToolResponseEnd)?);
                    ids.push(self.registry.id(K::ToolResponseEventEnd)?);
                }
            }
        }
        ids.push(self.registry.id(K::InputEventSlotEnd)?);
        Ok(ids)
    }

    /// Prefill system instructions, optional reference voice audio, and OpenAI tool
    /// definitions into the dual-slot session.
    pub fn prepare(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
        audio_enc: Option<&MiniCpmOAudioEncoder>,
        system_prompt: Option<&str>,
        ref_audio_16k: Option<&[f32]>,
        tools: &[FcToolDef],
    ) -> Result<usize> {
        use FcSpecialTokenKey as K;
        self.tools = tools.to_vec();
        let sys_text = system_prompt.unwrap_or(
            "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second.",
        );
        let mut prefix_ids = vec![self.registry.id(K::ImStart)?];
        prefix_ids.extend(self.encode_ordinary(tokenizer, "system\n")?);
        prefix_ids.extend(self.encode_ordinary(tokenizer, sys_text)?);
        if ref_audio_16k.is_some_and(|a| !a.is_empty()) {
            prefix_ids.push(self.registry.id(K::AudioStart)?);
        }
        let _ = self.feed_ids(llm, &prefix_ids)?;

        if let Some(wav) = ref_audio_16k
            && !wav.is_empty()
            && let Some(enc) = audio_enc
        {
            let wav_arr = Array::from_f32_slice(wav, &[wav.len() as i32]);
            let feat = enc.encode_waveform(&wav_arr)?;
            let n_tok = feat.dim(1) as usize;
            let ap = self.registry.id(K::AudioPlaceholder)?;
            self.output_ids.extend(std::iter::repeat_n(ap, n_tok));
            let pos = self.canvas_pos.text(n_tok);
            let _ = self.feed_embeddings(llm, &feat, &pos.array())?;
        }

        let mut suffix_ids = Vec::new();
        if ref_audio_16k.is_some_and(|a| !a.is_empty()) {
            suffix_ids.push(self.registry.id(K::AudioEnd)?);
        }
        if !tools.is_empty() {
            let block = render_tool_system_block(tools, self.config.tool_format)?;
            suffix_ids.extend(self.encode_ordinary(tokenizer, &block)?);
        }
        suffix_ids.push(self.registry.id(K::ImEnd)?);
        let _ = self.feed_ids(llm, &suffix_ids)?;
        self.system_sink_len = self.kv_cache.seq_len();
        Ok(self.system_sink_len)
    }

    /// Run sliding-window KV surgery when cache length exceeds `kv_window.max_tokens`.
    pub fn maybe_trim_kv(&mut self) -> Result<usize> {
        let Some(win) = self.config.kv_window else {
            return Ok(0);
        };
        if self.kv_cache.seq_len() <= win.max_tokens {
            return Ok(0);
        }
        let sink = win.sink_tokens.unwrap_or(self.system_sink_len);
        Ok(self.kv_cache.trim_sliding_window(sink, win.keep_recent)?)
    }

    /// Interrupt an active speaking turn and reset TTS / Token2Wav turn state.
    pub fn trigger_barge_in(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tts: Option<&MiniCpmOTtsDecoder>,
    ) -> Result<bool> {
        let was_active = self.spoken_turn_open || self.current_unit_open;
        if self.current_unit_open {
            self.finalize_unit(llm)?;
        }
        self.spoken_turn_open = false;
        if let (Some(st), Some(dec)) = (self.tts_state.as_mut(), tts) {
            st.reset(dec);
        }
        if let Some(stream) = self.t2w_stream.as_mut() {
            stream.reset_turn();
        }
        Ok(was_active)
    }

    fn feed_video_frame(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
        vision: &MiniCpmOVisionModel,
        frame: &MiniCpmProcessedImage,
    ) -> Result<()> {
        use FcSpecialTokenKey as K;
        let _ = self.feed_ids(llm, &[self.registry.id(K::UserVideoSlotStart)?])?;
        let slice_features = vision.encode_images(std::slice::from_ref(frame))?;
        let target_sizes: Vec<[usize; 2]> = frame.patches.iter().map(|p| p.target_size).collect();
        let (rows, cols) = frame.grid.map_or((0, 0), |[c, r]| (r, c));
        let newline_id = tokenizer
            .encode("\n")
            .ok()
            .and_then(|ids| ids.first().copied());
        let emit_row_sep = newline_id.is_some() && slice_features.len() > 1;
        let spec = CanvasImageSpec::from_slice_features(
            &slice_features,
            &target_sizes,
            rows,
            cols,
            emit_row_sep,
        )?;
        let img_s = self.registry.id(K::ImageStart)?;
        let img_e = self.registry.id(K::ImageEnd)?;
        let img_p = self.registry.id(K::ImagePlaceholder)?;
        let sl_s = self.registry.id(K::SliceStart)?;
        let sl_e = self.registry.id(K::SliceEnd)?;
        let mut parts = Vec::with_capacity(spec.num_tokens());
        parts.push(llm.embed_tokens(&[img_s])?);
        self.output_ids.push(img_s);
        parts.push(slice_features[0].reshape(&[
            1,
            slice_features[0].dim(0),
            slice_features[0].dim(1),
        ]));
        self.output_ids.extend(std::iter::repeat_n(
            img_p,
            slice_features[0].dim(0) as usize,
        ));
        parts.push(llm.embed_tokens(&[img_e])?);
        self.output_ids.push(img_e);
        let extra = slice_features.len().saturating_sub(1);
        for (k, feat) in slice_features[1..].iter().enumerate() {
            parts.push(llm.embed_tokens(&[sl_s])?);
            self.output_ids.push(sl_s);
            parts.push(feat.reshape(&[1, feat.dim(0), feat.dim(1)]));
            self.output_ids
                .extend(std::iter::repeat_n(img_p, feat.dim(0) as usize));
            parts.push(llm.embed_tokens(&[sl_e])?);
            self.output_ids.push(sl_e);
            if emit_row_sep
                && cols > 0
                && (k + 1) % cols == 0
                && k + 1 < extra
                && let Some(nl) = newline_id
            {
                parts.push(llm.embed_tokens(&[nl])?);
                self.output_ids.push(nl);
            }
        }
        let refs: Vec<&Array> = parts.iter().collect();
        let group_emb = ops::concatenate_axis(&refs, 1);
        let pos = self.canvas_pos.image(&spec)?;
        let _ = self.feed_embeddings(llm, &group_emb, &pos.array())?;
        let _ = self.feed_ids(llm, &[self.registry.id(K::UserVideoSlotEnd)?])?;
        Ok(())
    }

    fn feed_audio_streaming(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        audio_enc: &MiniCpmOAudioEncoder,
        audio_16k: &[f32],
    ) -> Result<()> {
        use FcSpecialTokenKey as K;
        self.audio_buffer.extend_from_slice(audio_16k);
        if self.audio_chunk_idx == 0 {
            let required = (DUPLEX_FIRST_CHUNK_MS * DUPLEX_INPUT_SAMPLE_RATE) / 1000;
            if self.audio_buffer.len() < required {
                let pad = required - self.audio_buffer.len();
                let mut padded = vec![0.0f32; pad];
                padded.extend_from_slice(&self.audio_buffer);
                self.audio_buffer = padded;
            }
        }
        let need_samples = self.mel_processor.next_chunk_size();
        if self.audio_buffer.len() < need_samples {
            return Ok(());
        }
        let chunk = self.audio_buffer[..need_samples].to_vec();
        let Some(mel) = self.mel_processor.process(&chunk, false)? else {
            return Ok(());
        };
        let opts = StreamingAudioEncodeOptions {
            use_extra_context: true,
            prefix_extra_frames: if self.audio_chunk_idx == 0 { 0 } else { 2 },
            suffix_extra_frames: 2,
            cnn_min_length: None,
        };
        let emb = audio_enc.encode_mel_streaming(&mel, &mut self.audio_stream_cache, opts)?;
        let n_audio = emb.dim(1) as usize;
        let _ = self.feed_ids(llm, &[self.registry.id(K::UserAudioSlotStart)?])?;
        let ap = self.registry.id(K::AudioPlaceholder)?;
        self.output_ids.extend(std::iter::repeat_n(ap, n_audio));
        let pos = self.canvas_pos.text(n_audio);
        let _ = self.feed_embeddings(llm, &emb, &pos.array())?;
        let _ = self.feed_ids(llm, &[self.registry.id(K::UserAudioSlotEnd)?])?;
        let consumed = if self.audio_chunk_idx == 0 {
            self.mel_processor.first_chunk_samples
        } else {
            self.mel_processor.chunk_samples
        }
        .min(self.audio_buffer.len());
        self.audio_buffer.drain(..consumed);
        self.audio_chunk_idx += 1;
        Ok(())
    }

    /// Open a new unit and prefill video, audio, text, and tool response events,
    /// leaving `<ai_spoken_slot>` open with decision logits ready.
    #[allow(clippy::too_many_arguments)]
    pub fn streaming_prefill(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
        vision: Option<&MiniCpmOVisionModel>,
        audio_enc: Option<&MiniCpmOAudioEncoder>,
        audio_16k: Option<&[f32]>,
        frame: Option<&MiniCpmProcessedImage>,
        events: &[FcInputEvent],
    ) -> Result<()> {
        use FcSpecialTokenKey as K;
        if self.current_unit_open {
            self.finalize_unit(llm)?;
        }
        let _ = self.feed_ids(llm, &[self.registry.id(K::UnitStart)?])?;
        self.current_unit_open = true;
        if let (Some(vis), Some(f)) = (vision, frame) {
            self.feed_video_frame(llm, tokenizer, vis, f)?;
        }
        if let (Some(enc), Some(wav)) = (audio_enc, audio_16k)
            && !wav.is_empty()
        {
            self.feed_audio_streaming(llm, enc, wav)?;
        }
        if !events.is_empty() {
            let ev_ids = self.event_ids(tokenizer, events)?;
            let _ = self.feed_ids(llm, &ev_ids)?;
        }
        let (_, logits) = self.feed_ids(llm, &[self.registry.id(K::AiSpokenSlotStart)?])?;
        self.spoken_logits = Some(last_logits_f32(&logits));
        self.spoken_slot_open = true;
        Ok(())
    }

    /// Decode the `<ai_spoken_slot>` track for the currently open unit.
    #[allow(clippy::too_many_arguments)]
    pub fn streaming_spoken_generate(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
        tts: Option<&MiniCpmOTtsDecoder>,
        t2w: Option<&Token2Wav>,
        voice_prompt: Option<&VoicePromptCache>,
    ) -> Result<FcSpokenOutput> {
        use FcSpecialTokenKey as K;
        let Some(mut logits) = self.spoken_logits.take() else {
            return Err(SpeechError::Config(
                "spoken slot is not open; call streaming_prefill first".into(),
            ));
        };
        let listen_id = self.registry.id(K::Listen)?;
        let speak_id = self.registry.id(K::Speak)?;
        let tts_pad_id = self.registry.id(K::TtsPad)?;
        let slot_eos_id = self.registry.id(K::SpokenSlotEos)?;
        let turn_eos_id = self.registry.id(K::SpokenTurnEos)?;
        let slot_end_id = self.registry.id(K::AiSpokenSlotEnd)?;
        let turn_open_at_start = self.spoken_turn_open;

        let mut is_listen = false;
        let mut is_speaking = false;
        let mut end_of_turn = false;
        let mut terminated = false;
        let mut p_speak = None;
        let mut text_ids = Vec::new();
        let mut hidden_rows: Vec<Array> = Vec::new();

        for step in 0..self.config.max_spoken_tokens.max(1) {
            if step == 0 {
                p_speak = Some(speak_probability(&logits, listen_id, speak_id));
            }
            let forced = if let Some(c) = self.constrained.as_mut() {
                c.step(&self.output_ids, &mut logits)?
            } else {
                None
            };
            let tid = if step == 0 && self.config.ls_decision_mode == LsDecisionMode::Binary {
                if turn_open_at_start {
                    if self.config.tts_pad_protocol == TtsPadProtocol::Legacy
                        && logits
                            .get(tts_pad_id as usize)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY)
                            > logits
                                .get(speak_id as usize)
                                .copied()
                                .unwrap_or(f32::NEG_INFINITY)
                    {
                        tts_pad_id
                    } else {
                        speak_id
                    }
                } else if p_speak.unwrap_or(0.0) > self.config.speak_threshold {
                    speak_id
                } else {
                    listen_id
                }
            } else if let Some(fid) = forced {
                fid
            } else {
                sample_duplex_token(
                    &logits,
                    self.config.greedy,
                    self.config.temperature,
                    self.config.top_k,
                    self.config.top_p,
                    if step == 0 {
                        1.0
                    } else {
                        self.config.repetition_penalty
                    },
                    self.config.repetition_window,
                    &self.spoken_generated_tokens,
                    &[],
                    &mut self.rng,
                )
            };

            if tid == slot_end_id {
                terminated = true;
                break;
            }
            if tid == speak_id {
                self.spoken_turn_open = true;
                is_speaking = true;
            } else if tid == turn_eos_id {
                self.spoken_turn_open = false;
                end_of_turn = true;
            } else if tid == listen_id {
                is_listen = true;
            }
            let is_ord = self.registry.is_ordinary_token_id(tid);
            if is_ord {
                text_ids.push(tid);
                self.spoken_generated_tokens.push(tid);
            }
            let (hidden, next_logits) = self.feed_ids(llm, &[tid])?;
            logits = last_logits_f32(&next_logits);
            if is_speaking && is_ord {
                hidden_rows.push(last_hidden_row(&hidden));
            }
            let legacy_pad_term =
                self.config.tts_pad_protocol == TtsPadProtocol::Legacy && tid == tts_pad_id;
            if tid == slot_eos_id || tid == turn_eos_id || tid == listen_id || legacy_pad_term {
                terminated = true;
                break;
            }
        }

        let mut close_ids = Vec::new();
        if end_of_turn || !terminated {
            close_ids.push(slot_eos_id);
        }
        close_ids.push(slot_end_id);
        let _ = self.feed_ids(llm, &close_ids)?;
        self.spoken_slot_open = false;

        let text = if text_ids.is_empty() {
            String::new()
        } else {
            tokenizer.decode(&text_ids).unwrap_or_default()
        };

        let mut n_tts_tokens = 0usize;
        let mut audio_24k = None;
        if self.config.generate_audio
            && (!hidden_rows.is_empty() || end_of_turn)
            && let (Some(dec), Some(tts_state)) = (tts, self.tts_state.as_mut())
        {
            let hidden = if hidden_rows.is_empty() {
                ops::zeros(&[1, 0, llm.hidden_size() as i32], Dtype::Float32)
            } else {
                let refs: Vec<&Array> = hidden_rows.iter().collect();
                ops::concatenate_axis(&refs, 1)
            };
            let is_first = !tts_state.started_audio();
            let max_new = self.config.tts_sampling.max_new_tokens;
            let step_sampling = MiniCpmOTtsSampling {
                min_new_tokens: if end_of_turn || is_first { 0 } else { max_new },
                ..self.config.tts_sampling.clone()
            };
            let (codes, _hit_eos) = dec.generate_chunk_with_state(
                tts_state,
                &text_ids,
                &hidden,
                end_of_turn,
                false,
                &step_sampling,
            )?;
            n_tts_tokens = codes.len();
            if let (Some(voc), Some(prompt), Some(stream)) =
                (t2w, voice_prompt, self.t2w_stream.as_mut())
            {
                audio_24k = stream.push_tokens(voc, prompt, &codes, end_of_turn, false)?;
            }
            if end_of_turn {
                tts_state.reset(dec);
                if let Some(stream) = self.t2w_stream.as_mut() {
                    stream.reset_turn();
                }
            }
        } else if is_listen && self.config.generate_audio {
            audio_24k = Some(vec![0.0f32; TOKEN2WAV_SAMPLE_RATE as usize]);
        }

        Ok(FcSpokenOutput {
            is_listen,
            is_speaking,
            p_speak,
            token_ids: text_ids,
            text,
            end_of_turn,
            audio_24k,
            n_tts_tokens,
        })
    }

    /// Decode the `<ai_non_spoken_slot>` track (`no_action`, `<think>`, `<tool_call>`).
    pub fn streaming_non_spoken_generate(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
    ) -> Result<(Vec<u32>, Option<String>, Vec<FcClosedSpan>)> {
        use FcSpecialTokenKey as K;
        if !self.non_spoken_slot_open {
            let (_, logits) = self.feed_ids(llm, &[self.registry.id(K::AiNonSpokenSlotStart)?])?;
            self.non_spoken_logits = Some(last_logits_f32(&logits));
            self.non_spoken_slot_open = true;
        }
        let no_action = self.registry.id(K::NoAction)?;
        let ns_eos = self.registry.id(K::NonSpokenEos)?;
        let ns_abort = self.registry.id(K::NonSpokenAbort)?;
        let ns_budget = self.registry.id(K::NonSpokenBudgetReached)?;
        let ns_end = self.registry.id(K::AiNonSpokenSlotEnd)?;
        let think_s = self.registry.id(K::ThinkStart)?;
        let think_e = self.registry.id(K::ThinkEnd)?;
        let tc_s = self.registry.id(K::ToolCallStart)?;
        let tc_e = self.registry.id(K::ToolCallEnd)?;

        let mut ns_ids = Vec::new();
        let mut spans = Vec::new();
        let mut reason = None;
        let mut terminated = false;

        for _ in 0..self.config.max_non_spoken_tokens.max(1) {
            let mut logits = self.non_spoken_logits.take().unwrap_or_default();
            let forced = if let Some(c) = self.constrained.as_mut() {
                c.step(&self.output_ids, &mut logits)?
            } else {
                None
            };
            let tid = if let Some(fid) = forced {
                fid
            } else {
                let in_think = self.non_spoken_mode == Some(FcWrapper::Think);
                sample_duplex_token(
                    &logits,
                    self.config.greedy,
                    self.config.temperature,
                    self.config.top_k,
                    self.config.top_p,
                    if in_think {
                        self.config.repetition_penalty
                    } else {
                        1.0
                    },
                    self.config.repetition_window,
                    &self.think_buf,
                    &[],
                    &mut self.rng,
                )
            };
            if tid == ns_end {
                terminated = true;
                reason = Some("eos".to_string());
                break;
            }
            ns_ids.push(tid);
            if self.non_spoken_mode.is_none() {
                if tid == think_s {
                    self.non_spoken_mode = Some(FcWrapper::Think);
                    self.think_buf.clear();
                } else if tid == tc_s {
                    self.non_spoken_mode = Some(FcWrapper::ToolCall);
                    self.tool_call_buf.clear();
                }
            } else if self.non_spoken_mode == Some(FcWrapper::Think) {
                if tid == think_e {
                    let txt = tokenizer.decode(&self.think_buf).unwrap_or_default();
                    spans.push(FcClosedSpan::Think(txt));
                    self.non_spoken_mode = None;
                } else if self.registry.is_ordinary_token_id(tid) {
                    self.think_buf.push(tid);
                }
            } else if self.non_spoken_mode == Some(FcWrapper::ToolCall) {
                if tid == tc_e {
                    let wire = tokenizer.decode(&self.tool_call_buf).unwrap_or_default();
                    let parsed =
                        safe_deserialize_tool_call(&wire, &self.tools, self.config.tool_format);
                    spans.push(FcClosedSpan::ToolCall(parsed));
                    self.non_spoken_mode = None;
                } else if self.registry.is_ordinary_token_id(tid) {
                    self.tool_call_buf.push(tid);
                }
            }
            let (_, next_logits) = self.feed_ids(llm, &[tid])?;
            self.non_spoken_logits = Some(last_logits_f32(&next_logits));
            if tid == no_action {
                terminated = true;
                reason = Some("no_action".to_string());
                break;
            }
            if tid == ns_eos {
                terminated = true;
                reason = Some("eos".to_string());
                break;
            }
            if tid == ns_abort {
                terminated = true;
                reason = Some("abort".to_string());
                break;
            }
        }
        if !terminated {
            let _ = self.feed_ids(llm, &[ns_budget])?;
            reason = Some("budget_reached".to_string());
        }
        let _ = self.feed_ids(llm, &[ns_end])?;
        self.non_spoken_slot_open = false;
        Ok((ns_ids, reason, spans))
    }

    /// Close any open slot and emit `</unit>` to finish the active unit.
    pub fn finalize_unit(&mut self, llm: &mut impl DuplexLlmBackend) -> Result<()> {
        use FcSpecialTokenKey as K;
        if !self.current_unit_open {
            return Ok(());
        }
        if self.spoken_slot_open {
            let _ = self.feed_ids(llm, &[self.registry.id(K::AiSpokenSlotEnd)?])?;
            self.spoken_slot_open = false;
        }
        if self.non_spoken_slot_open {
            let _ = self.feed_ids(
                llm,
                &[
                    self.registry.id(K::NonSpokenBudgetReached)?,
                    self.registry.id(K::AiNonSpokenSlotEnd)?,
                ],
            )?;
            self.non_spoken_slot_open = false;
        }
        let _ = self.feed_ids(llm, &[self.registry.id(K::UnitEnd)?])?;
        self.current_unit_open = false;
        Ok(())
    }

    /// Execute one full dual-slot `FcDuplex` unit end-to-end.
    #[allow(clippy::too_many_arguments)]
    pub fn step_unit(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
        vision: Option<&MiniCpmOVisionModel>,
        audio_enc: Option<&MiniCpmOAudioEncoder>,
        tts: Option<&MiniCpmOTtsDecoder>,
        t2w: Option<&Token2Wav>,
        voice_prompt: Option<&VoicePromptCache>,
        audio_16k: Option<&[f32]>,
        frame: Option<&MiniCpmProcessedImage>,
        events: &[FcInputEvent],
        barge_in: bool,
    ) -> Result<FcUnitOutput> {
        let kv_evicted_tokens = self.maybe_trim_kv()?;
        let barge_in_triggered = if barge_in {
            self.trigger_barge_in(llm, tts)?
        } else {
            false
        };
        let unit_index = self.unit_index;
        self.unit_index += 1;

        self.streaming_prefill(llm, tokenizer, vision, audio_enc, audio_16k, frame, events)?;
        let spoken = self.streaming_spoken_generate(llm, tokenizer, tts, t2w, voice_prompt)?;
        let (non_spoken_ids, non_spoken_terminator, closed_spans) =
            self.streaming_non_spoken_generate(llm, tokenizer)?;
        self.finalize_unit(llm)?;

        Ok(FcUnitOutput {
            unit_index,
            is_listen: spoken.is_listen,
            is_speaking: spoken.is_speaking,
            p_speak: spoken.p_speak,
            spoken_text: spoken.text,
            spoken_token_ids: spoken.token_ids,
            end_of_turn: spoken.end_of_turn,
            audio_24k: spoken.audio_24k,
            n_tts_tokens: spoken.n_tts_tokens,
            non_spoken_ids,
            non_spoken_terminator,
            closed_spans,
            barge_in_triggered,
            kv_evicted_tokens,
            kv_seq_len: self.kv_cache.seq_len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_cache::kv_cache::KVCacheConfig;
    use serde_json::json;
    use std::collections::VecDeque;

    fn weather_tool() -> FcToolDef {
        FcToolDef {
            tool_type: "function".into(),
            function: FcFunctionDef {
                name: "get_weather".into(),
                description: Some("Lookup weather".into()),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" },
                        "metric": { "type": "boolean" },
                        "tags": { "type": "array", "items": { "type": "string" } },
                        "opt": { "anyOf": [{ "type": "integer" }, { "type": "null" }] },
                        "note": { "$ref": "#/$defs/note_t" }
                    },
                    "$defs": {
                        "note_t": { "type": ["string", "null"] }
                    }
                }),
                strict: None,
            },
        }
    }

    #[test]
    fn xml_and_json_tool_serialization_cdata_and_schema_casting() {
        let def = weather_tool();
        let call = FcToolCall {
            id: "c1".into(),
            name: "get_weather".into(),
            arguments: json!({
                "city": "San Francisco",
                "days": 3,
                "metric": true,
                "tags": ["wind", "fog"],
                "opt": null,
                "note": "a < b & c\nline2"
            }),
        };

        // XML roundtrip (including CDATA escaping for <, &, \n)
        let xml = serialize_tool_call(&call, FcToolFormat::MiniCpm4Xml).expect("xml ser");
        assert!(xml.contains("<![CDATA[a < b & c\nline2]]>"), "{xml}");
        let parsed = deserialize_tool_call(&xml, &def, FcToolFormat::MiniCpm4Xml).expect("xml de");
        assert_eq!(parsed.name, "get_weather");
        assert_eq!(parsed.arguments, call.arguments);

        // JSON roundtrip
        let js = serialize_tool_call(&call, FcToolFormat::OpenAiJson).expect("json ser");
        let parsed_j = deserialize_tool_call(&js, &def, FcToolFormat::OpenAiJson).expect("json de");
        assert_eq!(parsed_j.arguments, call.arguments);

        // safe_deserialize_tool_call captures unknown tool errors
        let bad = safe_deserialize_tool_call(
            "<function name=\"missing\"></function>",
            std::slice::from_ref(&def),
            FcToolFormat::MiniCpm4Xml,
        );
        assert!(bad.error.is_some());
        assert_eq!(bad.name.as_deref(), Some("missing"));

        // Invalid cast rejected
        let bad_xml = "<function name=\"get_weather\"><param name=\"days\">abc</param></function>";
        assert!(deserialize_tool_call(bad_xml, &def, FcToolFormat::MiniCpm4Xml).is_err());

        // System prompt block contains <tools> JSON + guidelines
        let block = render_tool_system_block(&[def], FcToolFormat::MiniCpm4Xml).expect("block");
        assert!(block.contains("<tools>") && block.contains("</tools>"));
        assert!(block.contains("CDATA"));
    }

    #[test]
    fn protocol_fsm_revised_legacy_and_cross_unit_tool_call() {
        use FcSpecialTokenKey as K;
        // Revised protocol: empty tool_call forbidden; budget split carries wrapper across units.
        let mut fsm = FcProtocolFsm::new(FcFsmConfig::default());
        fsm.advance(FcSymbol::SystemPrefill, Some(FcActor::Framework))
            .expect("sys");
        fsm.advance(FcSymbol::Key(K::UnitStart), Some(FcActor::Framework))
            .expect("u0");
        fsm.advance(FcSymbol::UnitPrefill, Some(FcActor::Framework))
            .expect("prefill0");
        fsm.advance(
            FcSymbol::Key(K::AiSpokenSlotStart),
            Some(FcActor::Framework),
        )
        .expect("sp_s");
        fsm.advance(FcSymbol::Key(K::Speak), Some(FcActor::Model))
            .expect("speak");
        // tts_pad not allowed at turn start in revised protocol
        assert!(
            fsm.advance(FcSymbol::Key(K::TtsPad), Some(FcActor::Model))
                .is_err()
        );
        fsm.advance(FcSymbol::Ordinary, Some(FcActor::Model))
            .expect("tok");
        fsm.advance(FcSymbol::Key(K::SpokenSlotEos), Some(FcActor::Model))
            .expect("slot_eos");
        fsm.advance(FcSymbol::Key(K::AiSpokenSlotEnd), Some(FcActor::Framework))
            .expect("sp_e");
        fsm.advance(
            FcSymbol::Key(K::AiNonSpokenSlotStart),
            Some(FcActor::Framework),
        )
        .expect("ns_s");
        fsm.advance(FcSymbol::Key(K::ToolCallStart), Some(FcActor::Model))
            .expect("tc_s");
        // Empty </tool_call> rejected before ordinary payload
        assert!(
            fsm.advance(FcSymbol::Key(K::ToolCallEnd), Some(FcActor::Model))
                .is_err()
        );
        fsm.advance(FcSymbol::Ordinary, Some(FcActor::Model))
            .expect("tc_body");
        // Cut off by budget mid-tool_call
        fsm.advance(
            FcSymbol::Key(K::NonSpokenBudgetReached),
            Some(FcActor::Framework),
        )
        .expect("budget");
        fsm.advance(
            FcSymbol::Key(K::AiNonSpokenSlotEnd),
            Some(FcActor::Framework),
        )
        .expect("ns_e");
        fsm.advance(FcSymbol::Key(K::UnitEnd), Some(FcActor::Framework))
            .expect("u0_end");

        // Unit 1: open turn forces Speak (revised); non-spoken resumes open ToolCall!
        fsm.advance(FcSymbol::Key(K::UnitStart), Some(FcActor::Framework))
            .expect("u1");
        fsm.advance(FcSymbol::UnitPrefill, Some(FcActor::Framework))
            .expect("prefill1");
        fsm.advance(
            FcSymbol::Key(K::AiSpokenSlotStart),
            Some(FcActor::Framework),
        )
        .expect("sp1_s");
        assert!(
            fsm.advance(FcSymbol::Key(K::Listen), Some(FcActor::Model))
                .is_err()
        );
        assert_eq!(
            fsm.options().forced(),
            Some((FcSymbol::Key(K::Speak), FcActor::Model))
        );
        fsm.advance(FcSymbol::Key(K::Speak), Some(FcActor::Model))
            .expect("speak1");
        fsm.advance(FcSymbol::Key(K::TtsPad), Some(FcActor::Model))
            .expect("pad1");
        assert_eq!(
            fsm.options().forced(),
            Some((FcSymbol::Key(K::SpokenSlotEos), FcActor::Model))
        );
        fsm.advance(FcSymbol::Key(K::SpokenSlotEos), Some(FcActor::Model))
            .expect("slot1_eos");
        fsm.advance(FcSymbol::Key(K::AiSpokenSlotEnd), Some(FcActor::Framework))
            .expect("sp1_e");
        fsm.advance(
            FcSymbol::Key(K::AiNonSpokenSlotStart),
            Some(FcActor::Framework),
        )
        .expect("ns1_s");
        assert_eq!(fsm.active_wrapper(), Some(FcWrapper::ToolCall));
        fsm.advance(FcSymbol::Key(K::ToolCallEnd), Some(FcActor::Model))
            .expect("tc_e");
        fsm.advance(FcSymbol::Key(K::NonSpokenEos), Some(FcActor::Model))
            .expect("ns_eos");
        fsm.advance(
            FcSymbol::Key(K::AiNonSpokenSlotEnd),
            Some(FcActor::Framework),
        )
        .expect("ns1_e");
        fsm.advance(FcSymbol::Key(K::UnitEnd), Some(FcActor::Framework))
            .expect("u1_end");
        assert!(fsm.can_end_session());

        // Legacy protocol permits <|tts_pad|> at step 0 when turn is open.
        let mut legacy = FcProtocolFsm::new(FcFsmConfig {
            allow_multi_wrapper_per_slot: false,
            tts_pad_protocol: TtsPadProtocol::Legacy,
        });
        legacy.advance(FcSymbol::SystemPrefill, None).expect("sys");
        legacy
            .advance(FcSymbol::Key(K::UnitStart), None)
            .expect("u0");
        legacy.advance(FcSymbol::UnitPrefill, None).expect("p0");
        legacy
            .advance(FcSymbol::Key(K::AiSpokenSlotStart), None)
            .expect("s0");
        legacy.advance(FcSymbol::Key(K::Speak), None).expect("sp");
        legacy.advance(FcSymbol::Ordinary, None).expect("t");
        legacy
            .advance(FcSymbol::Key(K::SpokenSlotEos), None)
            .expect("se");
        legacy
            .advance(FcSymbol::Key(K::AiSpokenSlotEnd), None)
            .expect("e0");
        legacy
            .advance(FcSymbol::Key(K::AiNonSpokenSlotStart), None)
            .expect("ns0");
        legacy
            .advance(FcSymbol::Key(K::NoAction), None)
            .expect("na");
        legacy
            .advance(FcSymbol::Key(K::AiNonSpokenSlotEnd), None)
            .expect("ne0");
        legacy
            .advance(FcSymbol::Key(K::UnitEnd), None)
            .expect("ue0");
        legacy
            .advance(FcSymbol::Key(K::UnitStart), None)
            .expect("u1");
        legacy.advance(FcSymbol::UnitPrefill, None).expect("p1");
        legacy
            .advance(FcSymbol::Key(K::AiSpokenSlotStart), None)
            .expect("s1");
        legacy
            .advance(FcSymbol::Key(K::TtsPad), None)
            .expect("legacy pad");
    }

    fn synthetic_fc_registry(
        tok: &Tokenizer,
    ) -> (FcTokenRegistry, HashMap<FcSpecialTokenKey, u32>) {
        let base = tok.inner().get_vocab_size(true) as u32;
        let mut map = HashMap::new();
        for (i, &key) in FcSpecialTokenKey::ALL.iter().enumerate() {
            map.insert(key, base + i as u32);
        }
        (FcTokenRegistry::from_map(map.clone(), &[]), map)
    }

    struct MockFcLlm {
        vocab: usize,
        hidden: usize,
        script: VecDeque<u32>,
        speak_id: u32,
        listen_id: u32,
        p_speak_override: Option<f32>,
    }

    impl DuplexLlmBackend for MockFcLlm {
        fn embed_tokens(&mut self, token_ids: &[u32]) -> Result<Array> {
            Ok(ops::zeros(
                &[1, token_ids.len() as i32, self.hidden as i32],
                Dtype::Float32,
            ))
        }
        fn forward_embeddings(
            &mut self,
            embeddings: &Array,
            _positions: &Array,
            kv_cache: &mut KVCache,
            _mamba_cache: &mut MambaCache,
        ) -> Result<(Array, Array)> {
            let l = embeddings.dim(1);
            let k = ops::zeros(&[1, 1, l, 4], Dtype::Float32);
            let v = ops::zeros(&[1, 1, l, 4], Dtype::Float32);
            let _ = kv_cache.update_and_fetch(0, &k, &v)?;
            let mut logits = vec![-5.0f32; self.vocab];
            if let Some(tok) = self.script.pop_front() {
                logits[tok as usize] = 10.0;
            }
            if let Some(p) = self.p_speak_override {
                logits[self.listen_id as usize] = 0.0;
                logits[self.speak_id as usize] = (p / (1.0 - p).max(1e-6)).ln();
            }
            Ok((
                ops::zeros(&[1, l, self.hidden as i32], Dtype::Float32),
                Array::from_f32_slice(&logits, &[1, 1, self.vocab as i32]),
            ))
        }
        fn create_caches(&self, max_seq_len: usize) -> (KVCache, MambaCache) {
            (
                KVCache::new(KVCacheConfig::new(1, max_seq_len, 1, 4).with_dtype(Dtype::Float32)),
                MambaCache::new(0),
            )
        }
        fn hidden_size(&self) -> usize {
            self.hidden
        }
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn uses_mrope_canvas(&self) -> bool {
            true
        }
    }

    #[test]
    fn constrained_decoder_masks_and_fc_duplex_session_runs_tool_loop() {
        use FcSpecialTokenKey as K;
        let tok = pmetal_data::tokenizer::testing::byte_level_bpe(&[], &[], None);
        let (reg, map) = synthetic_fc_registry(&tok);
        let vocab = (reg.max_special_id() + 2) as usize;
        let wire_xml = "<function name=\"get_weather\"><param name=\"city\">SF</param></function>";
        let wire_ids = tok.encode(wire_xml).expect("encode xml");

        // Verify constrained decoder masks disallowed tokens cleanly.
        let mut constrained =
            FcConstrainedDecoder::new(reg.clone(), FcFsmConfig::default()).expect("constrained");
        let unit_s = map[&K::UnitStart];
        let sp_s = map[&K::AiSpokenSlotStart];
        let listen = map[&K::Listen];
        let speak = map[&K::Speak];
        let mut logits = vec![1.0f32; vocab];
        let forced = constrained
            .step(&[unit_s, sp_s], &mut logits)
            .expect("mask step");
        assert!(forced.is_none());
        assert!(logits[listen as usize].is_finite());
        assert!(logits[speak as usize].is_finite());
        assert!(logits[0].is_infinite() && logits[0].is_sign_negative());

        // End-to-end mock FcDuplexSession: unit 0 speaks + emits XML tool call; unit 1 receives tool response + answers.
        let mut llm = MockFcLlm {
            vocab,
            hidden: 8,
            script: VecDeque::new(),
            speak_id: speak,
            listen_id: listen,
            p_speak_override: None,
        };
        let mut session = FcDuplexSession::new(
            &llm,
            reg,
            FcDuplexConfig {
                constrained_decoding: true,
                max_non_spoken_tokens: wire_ids.len() + 16,
                max_kv_capacity: 4096,
                kv_window: None,
                ..Default::default()
            },
            0,
            None,
            None,
        )
        .expect("fc session");
        let sink = session
            .prepare(&mut llm, &tok, None, Some("Agent"), None, &[weather_tool()])
            .expect("prepare");
        assert!(sink > 0);

        // Drive directly via prefill -> spoken -> non_spoken so script aligns cleanly.
        llm.script.clear();
        session
            .streaming_prefill(&mut llm, &tok, None, None, None, None, &[])
            .expect("prefill 0");
        llm.script = VecDeque::from([wire_ids[0], map[&K::SpokenTurnEos]]);
        llm.p_speak_override = Some(0.9);
        let sp = session
            .streaming_spoken_generate(&mut llm, &tok, None, None, None)
            .expect("spoken 0");
        assert!(sp.is_speaking && sp.end_of_turn);

        // Non-spoken: <tool_call>, xml wire tokens..., </tool_call>, <|non_spoken_eos|>
        llm.p_speak_override = None;
        let mut ns_script = VecDeque::new();
        ns_script.push_back(map[&K::ToolCallStart]); // returned by opening <ai_non_spoken_slot>
        for &id in &wire_ids {
            ns_script.push_back(id);
        }
        ns_script.push_back(map[&K::ToolCallEnd]);
        ns_script.push_back(map[&K::NonSpokenEos]);
        llm.script = ns_script;
        let (_, term, spans) = session
            .streaming_non_spoken_generate(&mut llm, &tok)
            .expect("non-spoken 0");
        assert_eq!(term.as_deref(), Some("eos"));
        assert_eq!(spans.len(), 1);
        match &spans[0] {
            FcClosedSpan::ToolCall(tc) => {
                assert_eq!(tc.error, None, "{tc:?}");
                assert_eq!(tc.name.as_deref(), Some("get_weather"));
                assert_eq!(tc.arguments, Some(json!({ "city": "SF" })));
            }
            other => panic!("expected ToolCall span, got {other:?}"),
        }
        session.finalize_unit(&mut llm).expect("finalize 0");

        // Unit 1: inject ToolResponse event cleanly with listen logits.
        let ev = [FcInputEvent::ToolResponse {
            call_id: "call_1".into(),
            content: r#"{"temp":18}"#.into(),
        }];
        llm.p_speak_override = Some(0.1);
        session
            .streaming_prefill(&mut llm, &tok, None, None, None, None, &ev)
            .expect("prefill 1");
        let sp1 = session
            .streaming_spoken_generate(&mut llm, &tok, None, None, None)
            .expect("spoken 1");
        assert!(sp1.is_listen);
        llm.p_speak_override = None;
        llm.script = VecDeque::from([map[&K::NoAction]]);
        let (_, term1, _) = session
            .streaming_non_spoken_generate(&mut llm, &tok)
            .expect("non-spoken 1");
        assert_eq!(term1.as_deref(), Some("no_action"));
        session.finalize_unit(&mut llm).expect("finalize 1");
    }

    #[test]
    #[ignore = "requires PMETAL_MINICPMO_DIR pointing to a local MiniCPM-o 5.5 snapshot"]
    fn real_minicpmo_duplex_fc_token_registry() {
        let dir_str = std::env::var("PMETAL_MINICPMO_DIR").expect("set PMETAL_MINICPMO_DIR");
        let tokenizer = Tokenizer::from_model_dir(dir_str).expect("load tokenizer");
        let reg = FcTokenRegistry::from_tokenizer(&tokenizer).expect("resolve 47 FC keys");
        assert_eq!(
            reg.id(FcSpecialTokenKey::NoAction).expect("no_action"),
            248_163
        );
        assert_eq!(
            reg.id(FcSpecialTokenKey::NonSpokenAbort).expect("abort"),
            248_167
        );
        assert_eq!(reg.id(FcSpecialTokenKey::UnitStart).expect("unit"), 248_094);
        assert_eq!(
            reg.id(FcSpecialTokenKey::ImagePlaceholder).expect("img_p"),
            248_077
        );
        assert_eq!(
            reg.id(FcSpecialTokenKey::AudioPlaceholder).expect("aud_p"),
            248_096
        );
        assert_eq!(
            reg.id(FcSpecialTokenKey::SpokenSlotEos).expect("slot_eos"),
            248_114
        );
        assert_eq!(
            reg.id(FcSpecialTokenKey::SpokenTurnEos).expect("turn_eos"),
            248_143
        );
        eprintln!(
            "real_minicpmo_duplex_fc_token_registry PASSED: {} keys, max_special_id={}",
            FcSpecialTokenKey::ALL.len(),
            reg.max_special_id()
        );
    }
}
