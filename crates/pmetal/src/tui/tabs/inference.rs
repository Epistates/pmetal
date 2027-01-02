//! Inference tab: chat with a model.
//!
//! Each message runs `pmetal infer --chat` and shows the reply as it is
//! generated. The sidebar edits an [`InferSpec`]: what it starts as, its
//! limits, and the argv it launches are the spec's. A setting that has not been
//! touched is not passed, so the model's own `generation_config.json` rules;
//! stepping a setting starts it from a sensible value, and `d` puts it back to
//! the model's.

use pmetal_core::JobFields;
use pmetal_core::jobs::InferSpec;
use pmetal_data::inference_config::InferenceBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState, StatefulWidget, Widget,
};

use crate::tui::mouse::{DividerId, HitTarget, PaneId, ScrollTarget, is_hovered, publish};
use crate::tui::tabs::focusable_block;
use crate::tui::theme::theme;
use crate::tui::widgets::profile_strip_line;
use pmetal_data::infer_stream::{GenerationStats, InferStream, split_reasoning};

/// A chat message.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    pub tokens: Option<usize>,
    pub tok_sec: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

impl std::fmt::Display for ChatRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChatRole::System => write!(f, "system"),
            ChatRole::User => write!(f, "user"),
            ChatRole::Assistant => write!(f, "assistant"),
        }
    }
}

/// How the KV cache is quantized: one choice that stands for several spec
/// fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    /// The engine decides.
    Auto,
    Q8,
    Q4,
    TurboQuant8,
    TurboQuant4,
    TurboQuant2_5,
    TurboQuant3_5,
    /// No quantization.
    Fp16,
}

impl KvMode {
    const ALL: [KvMode; 8] = [
        KvMode::Auto,
        KvMode::Q8,
        KvMode::Q4,
        KvMode::TurboQuant8,
        KvMode::TurboQuant4,
        KvMode::TurboQuant2_5,
        KvMode::TurboQuant3_5,
        KvMode::Fp16,
    ];

    fn label(self) -> &'static str {
        match self {
            KvMode::Auto => "Auto",
            KvMode::Q8 => "Q8",
            KvMode::Q4 => "Q4",
            KvMode::TurboQuant8 => "TQ8",
            KvMode::TurboQuant4 => "TQ4",
            KvMode::TurboQuant2_5 => "TQ2.5",
            KvMode::TurboQuant3_5 => "TQ3.5",
            KvMode::Fp16 => "FP16",
        }
    }

    /// Set the spec's KV fields to this mode.
    fn apply(self, spec: &mut InferSpec) {
        spec.kv_quant = None;
        spec.kv_turboquant = false;
        spec.kv_quant_preset = None;
        spec.no_kv_quant = false;
        match self {
            KvMode::Auto => {}
            KvMode::Q8 => spec.kv_quant = Some(8),
            KvMode::Q4 => spec.kv_quant = Some(4),
            KvMode::TurboQuant8 => {
                spec.kv_quant = Some(8);
                spec.kv_turboquant = true;
            }
            KvMode::TurboQuant4 => {
                spec.kv_quant = Some(4);
                spec.kv_turboquant = true;
            }
            KvMode::TurboQuant2_5 => spec.kv_quant_preset = Some("q2_5".to_string()),
            KvMode::TurboQuant3_5 => spec.kv_quant_preset = Some("q3_5".to_string()),
            KvMode::Fp16 => spec.no_kv_quant = true,
        }
    }

    /// The mode a spec's KV fields stand for.
    fn of(spec: &InferSpec) -> KvMode {
        Self::ALL
            .into_iter()
            .find(|mode| {
                let mut probe = InferSpec::default();
                mode.apply(&mut probe);
                probe.kv_quant == spec.kv_quant
                    && probe.kv_turboquant == spec.kv_turboquant
                    && probe.kv_quant_preset == spec.kv_quant_preset
                    && probe.no_kv_quant == spec.no_kv_quant
            })
            .unwrap_or(KvMode::Auto)
    }
}

/// `Reasoning` setting values: the chat template's default, then the levels
/// Qwen3.8 (`low`, `medium`, `xhigh`) and gpt-oss (`low`, `medium`, `high`)
/// accept. A level the loaded model refuses is reported by `pmetal infer`.
const REASONING_EFFORTS: &[Option<&str>] = &[
    None,
    Some("low"),
    Some("medium"),
    Some("high"),
    Some("xhigh"),
];

const SAMPLING_MODES: &[&str] = &[
    "auto",
    "thinking-general",
    "thinking-coding",
    "instruct-general",
    "instruct-reasoning",
];

const ANE_WEIGHT_FORMATS: &[&str] = &["int8", "fp16", "lut6", "lut4"];
const ISQ_MODES: &[Option<&str>] = &[
    None,
    Some("q4"),
    Some("q6"),
    Some("q8"),
    Some("mxfp4"),
    Some("nvfp4"),
    Some("dynamic-q4"),
    Some("dynamic-q8"),
    Some("auto"),
];
const EXPERT_POLICIES: &[Option<&str>] = &[
    None,
    Some("slru"),
    Some("lfu"),
    Some("lru"),
    Some("expected-reuse"),
];
const EXPERT_PREFETCH_MODES: &[&str] = &["auto", "on", "off"];
const PLE_OFFLOAD_MODES: &[&str] = &["auto", "off", "on", "disable"];

/// What the sidebar can edit, in the order it lists them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Setting {
    Temperature,
    MaxTokens,
    TopK,
    TopP,
    MinP,
    RepetitionPenalty,
    FrequencyPenalty,
    PresencePenalty,
    Seed,
    Mode,
    KvCache,
    KvQjl,
    Fp8,
    Isq,
    AutoLayers,
    ResidentLayers,
    TargetRamGb,
    PrefillStepSize,
    NoThinking,
    NoPreserveThinking,
    HideThinking,
    ThinkingBudget,
    DetectRepetition,
    Mtp,
    Pld,
    PldDraftTokens,
    AdaptiveVerify,
    Backend,
    AneWeights,
    Reasoning,
    JsonOutput,
    TopLogits,
    StopTokens,
    MoeTopK,
    MoeNormRescale,
    ExpertCacheMb,
    PinExpertCache,
    ExpertCachePolicy,
    CacheRoute,
    ExpertPrefetch,
    ResidencyBias,
    PleOffload,
    PleCacheMb,
    LoopLayers,
    IsqImatrix,
}

const SETTINGS: [Setting; 45] = [
    Setting::Temperature,
    Setting::MaxTokens,
    Setting::TopK,
    Setting::TopP,
    Setting::MinP,
    Setting::RepetitionPenalty,
    Setting::FrequencyPenalty,
    Setting::PresencePenalty,
    Setting::Seed,
    Setting::Mode,
    Setting::KvCache,
    Setting::KvQjl,
    Setting::Fp8,
    Setting::Isq,
    Setting::IsqImatrix,
    Setting::AutoLayers,
    Setting::ResidentLayers,
    Setting::TargetRamGb,
    Setting::PrefillStepSize,
    Setting::NoThinking,
    Setting::NoPreserveThinking,
    Setting::HideThinking,
    Setting::ThinkingBudget,
    Setting::DetectRepetition,
    Setting::Mtp,
    Setting::Pld,
    Setting::PldDraftTokens,
    Setting::AdaptiveVerify,
    Setting::Backend,
    Setting::AneWeights,
    Setting::Reasoning,
    Setting::JsonOutput,
    Setting::TopLogits,
    Setting::StopTokens,
    Setting::MoeTopK,
    Setting::MoeNormRescale,
    Setting::ExpertCacheMb,
    Setting::PinExpertCache,
    Setting::ExpertCachePolicy,
    Setting::CacheRoute,
    Setting::ExpertPrefetch,
    Setting::ResidencyBias,
    Setting::PleOffload,
    Setting::PleCacheMb,
    Setting::LoopLayers,
];

impl Setting {
    pub fn label(self) -> &'static str {
        match self {
            Setting::Temperature => "Temperature",
            Setting::MaxTokens => "Max Tokens",
            Setting::TopK => "Top-k",
            Setting::TopP => "Top-p",
            Setting::MinP => "Min-p",
            Setting::RepetitionPenalty => "Rep Penalty",
            Setting::FrequencyPenalty => "Freq Penalty",
            Setting::PresencePenalty => "Pres Penalty",
            Setting::Seed => "Seed",
            Setting::Mode => "Mode",
            Setting::KvCache => "KV Cache",
            Setting::KvQjl => "KV QJL",
            Setting::Fp8 => "FP8",
            Setting::Isq => "ISQ",
            Setting::IsqImatrix => "ISQ IMatrix",
            Setting::AutoLayers => "Auto Layers",
            Setting::ResidentLayers => "Res Layers",
            Setting::TargetRamGb => "Target RAM",
            Setting::PrefillStepSize => "Prefill Step",
            Setting::NoThinking => "No Thinking",
            Setting::NoPreserveThinking => "Drop Think",
            Setting::HideThinking => "Hide Think",
            Setting::ThinkingBudget => "Think Budget",
            Setting::DetectRepetition => "Rep Guard",
            Setting::Mtp => "MTP Draft",
            Setting::Pld => "PLD Draft",
            Setting::PldDraftTokens => "PLD Width",
            Setting::AdaptiveVerify => "Adapt Verify",
            Setting::Backend => "Backend",
            Setting::AneWeights => "ANE Weights",
            Setting::Reasoning => "Reasoning",
            Setting::JsonOutput => "JSON Mode",
            Setting::TopLogits => "Top Logits",
            Setting::StopTokens => "Stop Tokens",
            Setting::MoeTopK => "MoE Top-k",
            Setting::MoeNormRescale => "MoE WYN",
            Setting::ExpertCacheMb => "Exp Cache MB",
            Setting::PinExpertCache => "Pin Experts",
            Setting::ExpertCachePolicy => "Exp Policy",
            Setting::CacheRoute => "Cache Route",
            Setting::ExpertPrefetch => "Exp Prefetch",
            Setting::ResidencyBias => "Res Bias",
            Setting::PleOffload => "PLE Offload",
            Setting::PleCacheMb => "PLE Cache MB",
            Setting::LoopLayers => "Loop Layers",
        }
    }

    /// The spec field behind a numeric setting, for its bounds.
    fn field(self) -> Option<&'static str> {
        Some(match self {
            Setting::Temperature => "temperature",
            Setting::MaxTokens => "max_tokens",
            Setting::TopK => "top_k",
            Setting::TopP => "top_p",
            Setting::MinP => "min_p",
            Setting::RepetitionPenalty => "repetition_penalty",
            Setting::FrequencyPenalty => "frequency_penalty",
            Setting::PresencePenalty => "presence_penalty",
            Setting::ThinkingBudget => "thinking_budget",
            Setting::TargetRamGb => "target_ram_gb",
            Setting::PrefillStepSize => "prefill_step_size",
            Setting::PldDraftTokens => "pld_draft_tokens",
            Setting::TopLogits => "top_logits",
            Setting::MoeTopK => "moe_top_k",
            Setting::ExpertCacheMb => "expert_cache_mb",
            Setting::ResidencyBias => "residency_bias",
            Setting::PleCacheMb => "ple_cache_mb",
            _ => return None,
        })
    }

    /// Text-entry settings edited via a modal when selected with Enter.
    pub fn is_text_modal(self) -> bool {
        matches!(
            self,
            Setting::StopTokens | Setting::IsqImatrix | Setting::LoopLayers
        )
    }
}

/// The inclusive bounds the spec gives a numeric field.
fn bounds(field: &str) -> (f64, f64) {
    InferSpec::field_descriptors()
        .iter()
        .find(|d| d.name == field)
        .map_or((f64::MIN, f64::MAX), |d| match d.kind {
            pmetal_core::FieldKind::Number { min, max } => (min, max),
            pmetal_core::FieldKind::Integer { min, max } => (min as f64, max as f64),
            _ => (f64::MIN, f64::MAX),
        })
}

/// Step an optional number: from unset it starts at `start`; it stays within
/// the spec's bounds.
fn step_number(current: Option<f64>, start: f64, step: f64, direction: i32, field: &str) -> f64 {
    let (min, max) = bounds(field);
    let next = match current {
        Some(v) => v + step * f64::from(direction),
        None => start,
    };
    // Round to the step so repeated stepping does not drift (0.7000000001).
    let next = (next / step).round() * step;
    next.clamp(min, max)
}

fn cycle_slice<T: Copy>(items: &[T], direction: i32, is_current: impl Fn(&T) -> bool) -> T {
    let at = items.iter().position(is_current).unwrap_or(0) as i32;
    items[(at + direction).rem_euclid(items.len() as i32) as usize]
}

fn step_f32(slot: &mut Option<f32>, start: f64, step: f64, direction: i32, field: &str) {
    *slot = Some(step_number(slot.map(f64::from), start, step, direction, field) as f32);
}

fn step_usize(
    slot: &mut Option<usize>,
    start: f64,
    step: f64,
    direction: i32,
    field: &str,
    min_value: f64,
) {
    let v = step_number(slot.map(|v| v as f64), start, step, direction, field);
    *slot = Some(v.max(min_value) as usize);
}

fn fmt_model_or_value<T, D>(
    current: Option<T>,
    default: Option<D>,
    fmt_cur: impl FnOnce(T) -> String,
    fmt_def: impl FnOnce(D) -> String,
) -> String {
    current.map_or_else(
        || match default {
            Some(v) => format!("model ({})", fmt_def(v)),
            None => "model default".to_string(),
        },
        fmt_cur,
    )
}

/// Focus mode for the inference tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceFocus {
    /// Typing in the input box.
    Input,
    /// Navigating settings sidebar.
    Settings,
    /// Browsing messages (sidebar hidden, message selection active).
    Browse,
}

/// What a model's `generation_config.json` says, for display.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenerationDefaults {
    pub temperature: Option<f64>,
    pub top_k: Option<u64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub max_tokens: Option<u64>,
}

impl GenerationDefaults {
    pub fn read(model_path: &std::path::Path) -> Self {
        let Ok(text) = std::fs::read_to_string(model_path.join("generation_config.json")) else {
            return Self::default();
        };
        let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
            return Self::default();
        };
        Self {
            temperature: json.get("temperature").and_then(|v| v.as_f64()),
            top_k: json.get("top_k").and_then(|v| v.as_u64()),
            top_p: json.get("top_p").and_then(|v| v.as_f64()),
            min_p: json.get("min_p").and_then(|v| v.as_f64()),
            repetition_penalty: json.get("repetition_penalty").and_then(|v| v.as_f64()),
            max_tokens: json
                .get("max_new_tokens")
                .and_then(|v| v.as_u64())
                .or_else(|| json.get("max_length").and_then(|v| v.as_u64())),
        }
    }
}

struct CachedTurn {
    role: ChatRole,
    wrap_width: u16,
    selected: bool,
    content_len: usize,
    tokens: Option<usize>,
    tok_sec_bits: Option<u64>,
    lines: Vec<Line<'static>>,
}

/// Inference tab state.
pub struct InferenceTab {
    pub model_id: Option<String>,
    pub model_profile: Option<pmetal_core::ModelProfile>,
    pub messages: Vec<ChatMessage>,
    input_buffer: String,
    cursor_position: usize,
    pub generating: bool,
    /// The settings; a field left at its default is not passed to the command.
    pub spec: InferSpec,
    /// What the loaded model says its defaults are, for the sidebar.
    pub model_defaults: GenerationDefaults,
    pub focus: InferenceFocus,
    pub settings_selected: usize,
    settings_scroll: usize,
    message_scroll: usize,
    /// Currently selected message index in Browse mode.
    pub selected_message: Option<usize>,
    /// Whether the sidebar is visible.
    pub sidebar_visible: bool,
    /// The reader of the reply being generated.
    stream: Option<InferStream>,
    /// The job generating the reply.
    pub job: Option<String>,
    /// Temporary JSON messages file kept alive while a multi-turn reply runs.
    messages_file: Option<tempfile::NamedTempFile>,
    cached_turns: Vec<CachedTurn>,
}

impl InferenceTab {
    pub fn new() -> Self {
        Self {
            model_id: None,
            model_profile: None,
            messages: Vec::new(),
            input_buffer: String::new(),
            cursor_position: 0,
            generating: false,
            spec: InferSpec {
                chat: true,
                ..InferSpec::default()
            },
            model_defaults: GenerationDefaults::default(),
            focus: InferenceFocus::Input,
            settings_selected: 0,
            settings_scroll: 0,
            message_scroll: 0,
            selected_message: None,
            sidebar_visible: true,
            stream: None,
            job: None,
            messages_file: None,
            cached_turns: Vec::new(),
        }
    }

    pub fn input_focused(&self) -> bool {
        self.focus == InferenceFocus::Input
    }

    pub fn settings_focused(&self) -> bool {
        self.focus == InferenceFocus::Settings
    }

    // ── Input ───────────────────────────────────────────────────────────

    pub fn insert_char(&mut self, c: char) {
        self.input_buffer.insert(self.cursor_position, c);
        self.cursor_position += c.len_utf8();
    }

    pub fn paste(&mut self, text: &str) {
        // A line ending is one newline, whichever way it is written.
        for c in text.replace("\r\n", "\n").replace('\r', "\n").chars() {
            self.insert_char(c);
        }
    }

    pub fn delete_char(&mut self) {
        if self.cursor_position > 0 {
            let prev = self.input_buffer[..self.cursor_position]
                .char_indices()
                .next_back()
                .map_or(0, |(i, _)| i);
            self.input_buffer.remove(prev);
            self.cursor_position = prev;
        }
    }

    pub fn move_cursor_left(&mut self) {
        if self.cursor_position > 0 {
            self.cursor_position = self.input_buffer[..self.cursor_position]
                .char_indices()
                .next_back()
                .map_or(0, |(i, _)| i);
        }
    }

    pub fn move_cursor_right(&mut self) {
        if let Some(c) = self.input_buffer[self.cursor_position..].chars().next() {
            self.cursor_position += c.len_utf8();
        }
    }

    /// Take the current input buffer contents and clear it.
    pub fn take_input(&mut self) -> String {
        let s = std::mem::take(&mut self.input_buffer);
        self.cursor_position = 0;
        s
    }

    /// Set the input buffer (e.g., to restore after an error).
    pub fn set_input(&mut self, text: &str) {
        self.input_buffer = text.to_string();
        self.cursor_position = self.input_buffer.len();
    }

    pub fn input(&self) -> &str {
        &self.input_buffer
    }

    // ── The conversation ────────────────────────────────────────────────

    /// Add a user message to the chat.
    pub fn add_user_message(&mut self, content: &str) {
        self.messages.push(ChatMessage {
            role: ChatRole::User,
            content: content.to_string(),
            tokens: None,
            tok_sec: None,
        });
        self.scroll_to_bottom();
    }

    /// Start an assistant message (placeholder for streaming) read from a new
    /// reply stream.
    pub fn start_generation(&mut self, job: String) {
        self.generating = true;
        self.job = Some(job);
        self.stream = Some(InferStream::new());
        self.messages.push(ChatMessage {
            role: ChatRole::Assistant,
            content: String::new(),
            tokens: None,
            tok_sec: None,
        });
    }

    /// Standard output of the generating job arrived.
    pub fn receive(&mut self, chunk: &str) {
        let Some(stream) = &mut self.stream else {
            return;
        };
        let text = stream.push(chunk).to_string();
        self.set_reply(text);
    }

    /// Append a streamed text delta from a warm loopback `pmetal serve` session.
    pub fn append_warm_delta(&mut self, delta: &str) {
        if let Some(msg) = self.messages.last_mut()
            && msg.role == ChatRole::Assistant
        {
            msg.content.push_str(delta);
        }
        self.scroll_to_bottom();
    }

    /// Finish a warm loopback chat turn cleanly.
    pub fn finish_warm_generation(&mut self) {
        self.generating = false;
        self.stream = None;
        self.job = None;
        self.messages_file = None;
        self.scroll_to_bottom();
    }

    fn set_reply(&mut self, text: String) {
        if let Some(msg) = self.messages.last_mut() {
            if msg.role == ChatRole::Assistant {
                msg.content = text;
            }
        }
        self.scroll_to_bottom();
    }

    /// The generation ended. `stdout` is everything the job printed, which is
    /// read afresh: it is authoritative, where the pieces that streamed in may
    /// have missed some. Returns the statistics if the footer was reached.
    pub fn finish_generation(&mut self, stdout: &str) -> Option<GenerationStats> {
        let mut stream = InferStream::new();
        stream.push(stdout);
        let stats = stream.finish();
        let complete = stream.is_complete();
        let text = stream.text().to_string();
        self.generating = false;
        self.stream = None;
        self.job = None;
        self.messages_file = None;
        if let Some(msg) = self.messages.last_mut() {
            if msg.role == ChatRole::Assistant {
                if !text.is_empty() || msg.content.is_empty() {
                    msg.content = text;
                }
                if complete {
                    msg.tokens = Some(stats.tokens);
                    msg.tok_sec = Some(stats.tokens_per_second);
                }
            }
        }
        self.scroll_to_bottom();
        complete.then_some(stats)
    }

    /// Drop the reply being generated if nothing came of it.
    pub fn discard_empty_reply(&mut self) {
        if self
            .messages
            .last()
            .is_some_and(|m| m.role == ChatRole::Assistant && m.content.is_empty())
        {
            self.messages.pop();
        }
    }

    /// Load generation defaults from a model's `generation_config.json`, to
    /// show beside the settings.
    pub fn load_model_settings(&mut self, model_path: &std::path::Path) {
        self.model_defaults = GenerationDefaults::read(model_path);
    }

    /// Update the active model profile so incompatible settings are hidden.
    pub fn set_model_profile(&mut self, profile: Option<pmetal_core::ModelProfile>) {
        self.model_profile = profile;
        let max_idx = self.visible_settings().len().saturating_sub(1);
        self.settings_selected = self.settings_selected.min(max_idx);
        self.settings_scroll = 0;
    }

    /// Clear all messages and reset chat scroll state.
    pub fn clear_chat(&mut self) {
        self.messages.clear();
        self.cached_turns.clear();
        self.message_scroll = 0;
        self.selected_message = None;
        self.messages_file = None;
        if self.focus == InferenceFocus::Browse {
            self.focus = InferenceFocus::Input;
        }
    }

    // ── Focus ───────────────────────────────────────────────────────────

    /// Toggle settings sidebar focus (Ctrl+S).
    pub fn toggle_settings_focus(&mut self) {
        match self.focus {
            InferenceFocus::Input => {
                self.focus = InferenceFocus::Settings;
                self.sidebar_visible = true;
            }
            InferenceFocus::Settings => {
                self.focus = InferenceFocus::Input;
            }
            InferenceFocus::Browse => {
                self.focus = InferenceFocus::Settings;
                self.sidebar_visible = true;
                self.selected_message = None;
            }
        }
    }

    /// Toggle sidebar visibility (Ctrl+H).
    pub fn toggle_sidebar(&mut self) {
        self.sidebar_visible = !self.sidebar_visible;
        if !self.sidebar_visible && self.focus == InferenceFocus::Settings {
            self.focus = InferenceFocus::Input;
        }
    }

    /// Enter browse mode (Ctrl+B): hide sidebar, enable message selection.
    pub fn enter_browse_mode(&mut self) {
        if self.messages.is_empty() {
            return;
        }
        self.focus = InferenceFocus::Browse;
        self.sidebar_visible = false;
        self.selected_message = Some(self.messages.len() - 1);
    }

    /// Exit browse mode back to input.
    pub fn exit_browse_mode(&mut self) {
        self.focus = InferenceFocus::Input;
        self.selected_message = None;
    }

    pub fn next_message(&mut self) {
        if let Some(idx) = self.selected_message {
            if idx + 1 < self.messages.len() {
                self.selected_message = Some(idx + 1);
            }
        }
    }

    pub fn prev_message(&mut self) {
        if let Some(idx) = self.selected_message {
            if idx > 0 {
                self.selected_message = Some(idx - 1);
            }
        }
    }

    /// The text of the selected message to copy: an answer without its
    /// reasoning.
    pub fn yank_selected(&self) -> Option<String> {
        let msg = self.messages.get(self.selected_message?)?;
        Some(if msg.role == ChatRole::Assistant {
            split_reasoning(&msg.content).1.to_string()
        } else {
            msg.content.clone()
        })
    }

    // ── Settings ────────────────────────────────────────────────────────

    /// Currently selected setting (for modal text editing).
    pub fn selected_setting(&self) -> Setting {
        let visible = self.visible_settings();
        visible
            .get(self.settings_selected)
            .copied()
            .unwrap_or(Setting::Temperature)
    }

    fn is_setting_visible(&self, setting: Setting) -> bool {
        let known_caps = self
            .model_profile
            .as_ref()
            .filter(|p| p.category != pmetal_core::ModelCategory::Unknown);
        match setting {
            Setting::AneWeights => {
                self.spec.ane
                    || self.spec.backend == "ane"
                    || known_caps.is_none_or(|p| p.capabilities.ane)
            }
            Setting::IsqImatrix => self.spec.isq.is_some(),
            Setting::ResidentLayers => !self.spec.auto_layers,
            Setting::NoThinking
            | Setting::NoPreserveThinking
            | Setting::HideThinking
            | Setting::ThinkingBudget => {
                self.spec.no_thinking
                    || self.spec.no_preserve_thinking
                    || self.spec.hide_thinking
                    || self.spec.thinking_budget.is_some()
                    || known_caps.is_none_or(|p| p.capabilities.thinking)
            }
            Setting::Mtp => self.spec.mtp || known_caps.is_none_or(|p| p.capabilities.mtp),
            Setting::PldDraftTokens => self.spec.pld,
            Setting::AdaptiveVerify => {
                self.spec.draft_model.is_some() || self.spec.mtp || self.spec.pld
            }
            Setting::Reasoning => {
                self.spec.reasoning_effort.is_some()
                    || known_caps.is_none_or(|p| p.capabilities.reasoning_effort)
            }
            Setting::TopLogits => self.spec.json,
            Setting::MoeTopK
            | Setting::ExpertCacheMb
            | Setting::PinExpertCache
            | Setting::ExpertCachePolicy
            | Setting::CacheRoute
            | Setting::ExpertPrefetch
            | Setting::ResidencyBias => known_caps.is_some_and(|p| p.capabilities.moe),
            Setting::MoeNormRescale => {
                known_caps.is_some_and(|p| p.capabilities.moe) && self.spec.moe_top_k.is_some()
            }
            Setting::PleOffload => known_caps.is_some_and(|p| p.capabilities.ple),
            Setting::PleCacheMb => {
                known_caps.is_some_and(|p| p.capabilities.ple)
                    && !matches!(self.spec.ple_offload.as_str(), "off" | "disable")
            }
            Setting::LoopLayers => {
                self.spec.loop_layers.is_some()
                    || known_caps.is_some_and(|p| p.capabilities.looped_depth)
            }
            _ => true,
        }
    }

    pub fn visible_settings(&self) -> Vec<Setting> {
        SETTINGS
            .iter()
            .copied()
            .filter(|s| self.is_setting_visible(*s))
            .collect()
    }

    pub fn select_setting(&mut self, idx: usize) {
        let len = self.visible_settings().len();
        if idx < len {
            self.settings_selected = idx;
            self.focus = InferenceFocus::Settings;
        }
    }

    pub fn set_scroll_offset(&mut self, offset: usize) {
        self.message_scroll = offset;
    }

    pub fn set_settings_scroll(&mut self, offset: usize) {
        self.settings_scroll = offset;
        if self.settings_focused() {
            let header = 3 + usize::from(self.model_profile.is_some());
            self.settings_selected = offset
                .saturating_sub(header)
                .min(self.visible_settings().len().saturating_sub(1));
        }
    }

    pub fn next_setting(&mut self) {
        let len = self.visible_settings().len().max(1);
        self.settings_selected = (self.settings_selected + 1) % len;
    }

    pub fn prev_setting(&mut self) {
        let len = self.visible_settings().len().max(1);
        self.settings_selected = (self.settings_selected + len - 1) % len;
    }

    pub fn increment_setting(&mut self) {
        self.step_setting(1);
    }

    pub fn decrement_setting(&mut self) {
        self.step_setting(-1);
    }

    fn step_setting(&mut self, direction: i32) {
        let setting = self.selected_setting();
        let field = setting.field().unwrap_or("");
        let s = &mut self.spec;
        match setting {
            Setting::Temperature => step_f32(&mut s.temperature, 0.7, 0.1, direction, field),
            Setting::MaxTokens => step_usize(&mut s.max_tokens, 512.0, 64.0, direction, field, 1.0),
            Setting::TopK => step_usize(&mut s.top_k, 40.0, 10.0, direction, field, 0.0),
            Setting::TopP => step_f32(&mut s.top_p, 0.9, 0.05, direction, field),
            Setting::MinP => step_f32(&mut s.min_p, 0.05, 0.01, direction, field),
            Setting::RepetitionPenalty => {
                step_f32(&mut s.repetition_penalty, 1.1, 0.05, direction, field);
            }
            Setting::FrequencyPenalty => {
                step_f32(&mut s.frequency_penalty, 0.1, 0.05, direction, field);
            }
            Setting::PresencePenalty => {
                step_f32(&mut s.presence_penalty, 0.1, 0.05, direction, field);
            }
            Setting::Seed => {
                s.seed = match (s.seed, direction) {
                    (None, _) => Some(42),
                    (Some(n), d) if d > 0 => Some(n.saturating_add(1)),
                    (Some(0), _) => None,
                    (Some(n), _) => Some(n - 1),
                };
            }
            Setting::Mode => {
                s.mode = cycle_slice(SAMPLING_MODES, direction, |m| *m == s.mode).to_string();
            }
            Setting::KvCache => {
                let current = KvMode::of(s);
                cycle_slice(&KvMode::ALL, direction, |m| *m == current).apply(s);
            }
            Setting::KvQjl => s.kv_qjl = !s.kv_qjl,
            Setting::Fp8 => s.fp8 = !s.fp8,
            Setting::Isq => {
                s.isq = cycle_slice(ISQ_MODES, direction, |m| *m == s.isq.as_deref())
                    .map(str::to_string);
                if s.isq.is_none() {
                    s.isq_imatrix = None;
                }
            }
            Setting::IsqImatrix | Setting::StopTokens | Setting::LoopLayers => {}
            Setting::AutoLayers => {
                s.auto_layers = !s.auto_layers;
                if s.auto_layers {
                    s.resident_layers = None;
                }
            }
            Setting::ResidentLayers => {
                s.resident_layers = match (s.resident_layers, direction) {
                    (None, _) => Some(16),
                    (Some(n), d) if d > 0 => Some(n.saturating_add(4)),
                    (Some(n), _) if n <= 4 => None,
                    (Some(n), _) => Some(n - 4),
                };
            }
            Setting::TargetRamGb => {
                let next = step_number(s.target_ram_gb, 16.0, 4.0, direction, field);
                s.target_ram_gb = Some(next.max(4.0));
            }
            Setting::PrefillStepSize => {
                let next = step_number(
                    Some(s.prefill_step_size as f64),
                    2048.0,
                    256.0,
                    direction,
                    field,
                );
                s.prefill_step_size = (next.max(64.0)) as usize;
            }
            Setting::NoThinking => s.no_thinking = !s.no_thinking,
            Setting::NoPreserveThinking => s.no_preserve_thinking = !s.no_preserve_thinking,
            Setting::HideThinking => s.hide_thinking = !s.hide_thinking,
            Setting::ThinkingBudget => {
                step_usize(&mut s.thinking_budget, 2048.0, 256.0, direction, field, 1.0);
            }
            Setting::DetectRepetition => s.detect_repetition = !s.detect_repetition,
            Setting::Mtp => {
                s.mtp = !s.mtp;
                if s.mtp {
                    s.pld = false;
                    s.draft_model = None;
                }
            }
            Setting::Pld => {
                s.pld = !s.pld;
                if s.pld {
                    s.mtp = false;
                    s.draft_model = None;
                }
            }
            Setting::PldDraftTokens => {
                let next = step_number(Some(s.pld_draft_tokens as f64), 6.0, 1.0, direction, field);
                s.pld_draft_tokens = next.max(1.0) as usize;
            }
            Setting::AdaptiveVerify => s.adaptive_verify = !s.adaptive_verify,
            Setting::Backend => {
                s.backend = cycle_slice(InferenceBackend::ALL, direction, |b| {
                    b.as_str() == s.backend
                })
                .as_str()
                .to_string();
                if matches!(s.backend.as_str(), "standard" | "direct-metal") {
                    s.ane = false;
                }
            }
            Setting::AneWeights => {
                s.ane_weights =
                    cycle_slice(ANE_WEIGHT_FORMATS, direction, |w| *w == s.ane_weights).to_string();
            }
            Setting::Reasoning => {
                s.reasoning_effort = cycle_slice(REASONING_EFFORTS, direction, |e| {
                    *e == s.reasoning_effort.as_deref()
                })
                .map(str::to_string);
            }
            Setting::JsonOutput => {
                s.json = !s.json;
                if !s.json {
                    s.top_logits = None;
                }
            }
            Setting::TopLogits => {
                step_usize(&mut s.top_logits, 10.0, 5.0, direction, field, 1.0);
            }
            Setting::MoeTopK => {
                step_usize(&mut s.moe_top_k, 8.0, 1.0, direction, field, 1.0);
            }
            Setting::MoeNormRescale => s.moe_norm_rescale = !s.moe_norm_rescale,
            Setting::ExpertCacheMb => {
                step_usize(&mut s.expert_cache_mb, 4096.0, 512.0, direction, field, 0.0);
            }
            Setting::PinExpertCache => s.pin_expert_cache = !s.pin_expert_cache,
            Setting::ExpertCachePolicy => {
                s.expert_cache_policy = cycle_slice(EXPERT_POLICIES, direction, |p| {
                    *p == s.expert_cache_policy.as_deref()
                })
                .map(str::to_string);
            }
            Setting::CacheRoute => s.cache_route = !s.cache_route,
            Setting::ExpertPrefetch => {
                s.expert_prefetch = cycle_slice(EXPERT_PREFETCH_MODES, direction, |m| {
                    *m == s.expert_prefetch
                })
                .to_string();
            }
            Setting::ResidencyBias => {
                step_f32(&mut s.residency_bias, 0.5, 0.1, direction, field);
            }
            Setting::PleOffload => {
                s.ple_offload =
                    cycle_slice(PLE_OFFLOAD_MODES, direction, |m| *m == s.ple_offload).to_string();
            }
            Setting::PleCacheMb => {
                let cur = s.ple_cache_mb.map(f64::from);
                let next = step_number(cur, 256.0, 64.0, direction, field);
                s.ple_cache_mb = Some(next.max(0.0) as u32);
            }
        }
    }

    /// Put the selected setting back to the model's own default.
    pub fn reset_setting(&mut self) {
        let setting = self.selected_setting();
        let defaults = InferSpec::default();
        let s = &mut self.spec;
        match setting {
            Setting::Temperature => s.temperature = defaults.temperature,
            Setting::MaxTokens => s.max_tokens = defaults.max_tokens,
            Setting::TopK => s.top_k = defaults.top_k,
            Setting::TopP => s.top_p = defaults.top_p,
            Setting::MinP => s.min_p = defaults.min_p,
            Setting::RepetitionPenalty => s.repetition_penalty = defaults.repetition_penalty,
            Setting::FrequencyPenalty => s.frequency_penalty = defaults.frequency_penalty,
            Setting::PresencePenalty => s.presence_penalty = defaults.presence_penalty,
            Setting::Seed => s.seed = defaults.seed,
            Setting::Mode => s.mode = defaults.mode,
            Setting::KvCache => KvMode::Auto.apply(s),
            Setting::KvQjl => s.kv_qjl = defaults.kv_qjl,
            Setting::Fp8 => s.fp8 = defaults.fp8,
            Setting::Isq => {
                s.isq = defaults.isq;
                s.isq_imatrix = None;
            }
            Setting::IsqImatrix => s.isq_imatrix = None,
            Setting::AutoLayers => s.auto_layers = defaults.auto_layers,
            Setting::ResidentLayers => s.resident_layers = defaults.resident_layers,
            Setting::TargetRamGb => s.target_ram_gb = defaults.target_ram_gb,
            Setting::PrefillStepSize => s.prefill_step_size = defaults.prefill_step_size,
            Setting::NoThinking => s.no_thinking = defaults.no_thinking,
            Setting::NoPreserveThinking => s.no_preserve_thinking = defaults.no_preserve_thinking,
            Setting::HideThinking => s.hide_thinking = defaults.hide_thinking,
            Setting::ThinkingBudget => s.thinking_budget = defaults.thinking_budget,
            Setting::DetectRepetition => s.detect_repetition = defaults.detect_repetition,
            Setting::Mtp => s.mtp = defaults.mtp,
            Setting::Pld => s.pld = defaults.pld,
            Setting::PldDraftTokens => s.pld_draft_tokens = defaults.pld_draft_tokens,
            Setting::AdaptiveVerify => s.adaptive_verify = defaults.adaptive_verify,
            Setting::Backend => s.backend = defaults.backend,
            Setting::AneWeights => s.ane_weights = defaults.ane_weights,
            Setting::Reasoning => s.reasoning_effort = defaults.reasoning_effort,
            Setting::JsonOutput => {
                s.json = defaults.json;
                s.top_logits = None;
            }
            Setting::TopLogits => s.top_logits = defaults.top_logits,
            Setting::StopTokens => s.stop_token.clear(),
            Setting::MoeTopK => {
                s.moe_top_k = defaults.moe_top_k;
                s.moe_norm_rescale = false;
            }
            Setting::MoeNormRescale => s.moe_norm_rescale = defaults.moe_norm_rescale,
            Setting::ExpertCacheMb => s.expert_cache_mb = defaults.expert_cache_mb,
            Setting::PinExpertCache => s.pin_expert_cache = defaults.pin_expert_cache,
            Setting::ExpertCachePolicy => s.expert_cache_policy = defaults.expert_cache_policy,
            Setting::CacheRoute => s.cache_route = defaults.cache_route,
            Setting::ExpertPrefetch => s.expert_prefetch = defaults.expert_prefetch,
            Setting::ResidencyBias => s.residency_bias = defaults.residency_bias,
            Setting::PleOffload => s.ple_offload = defaults.ple_offload,
            Setting::PleCacheMb => s.ple_cache_mb = defaults.ple_cache_mb,
            Setting::LoopLayers => s.loop_layers = defaults.loop_layers,
        }
    }

    /// The spec to run for `prompt`: the settings, the model, an adapter,
    /// and (for multi-turn chats) a temporary `--messages-file` carrying the
    /// full conversation history so earlier turns are preserved.
    pub fn build_infer_spec(
        &mut self,
        model: String,
        prompt: String,
        lora: Option<String>,
    ) -> InferSpec {
        let mut spec = InferSpec {
            model,
            prompt: prompt.clone(),
            lora,
            chat: true,
            ..self.spec.clone()
        };
        if !self.messages.is_empty() {
            let mut conversation = Vec::with_capacity(self.messages.len() + 2);
            if let Some(system) = spec.system.take().filter(|s| !s.trim().is_empty()) {
                conversation.push(pmetal_core::jobs::ChatMessage::new("system", system));
            }
            for msg in &self.messages {
                if msg.content.trim().is_empty() {
                    continue;
                }
                let role = match msg.role {
                    ChatRole::System => "system",
                    ChatRole::User => "user",
                    ChatRole::Assistant => "assistant",
                };
                let mut entry = if msg.role == ChatRole::Assistant {
                    let (reasoning, answer) = split_reasoning(&msg.content);
                    let mut m = pmetal_core::jobs::ChatMessage::new(role, answer.to_string());
                    m.reasoning_content = reasoning.map(str::to_string);
                    m
                } else {
                    pmetal_core::jobs::ChatMessage::new(role, msg.content.clone())
                };
                if entry.content.trim().is_empty() && entry.reasoning_content.is_some() {
                    entry.content = msg.content.clone();
                }
                conversation.push(entry);
            }
            conversation.push(pmetal_core::jobs::ChatMessage::new("user", prompt));
            if let Ok(json) = serde_json::to_string(&conversation)
                && let Ok(mut file) = tempfile::Builder::new()
                    .prefix("pmetal-tui-chat-")
                    .suffix(".json")
                    .tempfile()
                && std::io::Write::write_all(&mut file, json.as_bytes()).is_ok()
                && std::io::Write::flush(&mut file).is_ok()
            {
                spec.messages_file = Some(file.path().display().to_string());
                spec.prompt.clear();
                self.messages_file = Some(file);
            }
        }
        spec
    }

    // ── Scrolling ───────────────────────────────────────────────────────

    /// Rows the conversation is scrolled from its top.
    #[cfg(test)]
    pub fn scroll_position(&self) -> usize {
        self.message_scroll
    }

    pub fn scroll_up(&mut self) {
        self.message_scroll = self.message_scroll.saturating_sub(3);
    }

    pub fn scroll_down(&mut self) {
        self.message_scroll = self.message_scroll.saturating_add(3);
    }

    fn scroll_to_bottom(&mut self) {
        // Set to a large value; render will clamp it
        self.message_scroll = usize::MAX;
    }

    /// The value the sidebar shows for a setting.
    fn setting_text(&self, setting: Setting) -> String {
        let s = &self.spec;
        let d = &self.model_defaults;
        match setting {
            Setting::Temperature => fmt_model_or_value(
                s.temperature,
                d.temperature,
                |v| format!("{v:.1}"),
                |v| format!("{v:.1}"),
            ),
            Setting::MaxTokens => fmt_model_or_value(
                s.max_tokens,
                d.max_tokens,
                |v| v.to_string(),
                |v| v.to_string(),
            ),
            Setting::TopK => {
                fmt_model_or_value(s.top_k, d.top_k, |v| v.to_string(), |v| v.to_string())
            }
            Setting::TopP => fmt_model_or_value(
                s.top_p,
                d.top_p,
                |v| format!("{v:.2}"),
                |v| format!("{v:.2}"),
            ),
            Setting::MinP => fmt_model_or_value(
                s.min_p,
                d.min_p,
                |v| format!("{v:.2}"),
                |v| format!("{v:.2}"),
            ),
            Setting::RepetitionPenalty => fmt_model_or_value(
                s.repetition_penalty,
                d.repetition_penalty,
                |v| format!("{v:.2}"),
                |v| format!("{v:.2}"),
            ),
            Setting::FrequencyPenalty => s
                .frequency_penalty
                .map_or_else(|| "off".to_string(), |v| format!("{v:.2}")),
            Setting::PresencePenalty => s
                .presence_penalty
                .map_or_else(|| "off".to_string(), |v| format!("{v:.2}")),
            Setting::Seed => s
                .seed
                .map_or_else(|| "Random".to_string(), |v| v.to_string()),
            Setting::Mode => s.mode.clone(),
            Setting::KvCache => KvMode::of(s).label().to_string(),
            Setting::KvQjl => on_off(s.kv_qjl),
            Setting::Fp8 => on_off(s.fp8),
            Setting::Isq => s.isq.clone().unwrap_or_else(|| "off".to_string()),
            Setting::IsqImatrix => s
                .isq_imatrix
                .clone()
                .unwrap_or_else(|| "(none)".to_string()),
            Setting::AutoLayers => on_off(s.auto_layers),
            Setting::ResidentLayers => s
                .resident_layers
                .map_or_else(|| "auto".to_string(), |v| v.to_string()),
            Setting::TargetRamGb => s
                .target_ram_gb
                .map_or_else(|| "auto".to_string(), |v| format!("{v:.0} GiB")),
            Setting::PrefillStepSize => s.prefill_step_size.to_string(),
            Setting::NoThinking => on_off(s.no_thinking),
            Setting::NoPreserveThinking => on_off(s.no_preserve_thinking),
            Setting::HideThinking => on_off(s.hide_thinking),
            Setting::ThinkingBudget => s
                .thinking_budget
                .map_or_else(|| "unlimited".to_string(), |v| v.to_string()),
            Setting::DetectRepetition => on_off(s.detect_repetition),
            Setting::Mtp => on_off(s.mtp),
            Setting::Pld => on_off(s.pld),
            Setting::PldDraftTokens => s.pld_draft_tokens.to_string(),
            Setting::AdaptiveVerify => on_off(s.adaptive_verify),
            Setting::Backend => InferenceBackend::ALL
                .iter()
                .find(|b| b.as_str() == s.backend)
                .map_or_else(|| s.backend.clone(), |b| b.label().to_string()),
            Setting::AneWeights => s.ane_weights.clone(),
            Setting::Reasoning => s
                .reasoning_effort
                .clone()
                .unwrap_or_else(|| "Default".to_string()),
            Setting::JsonOutput => on_off(s.json),
            Setting::TopLogits => s
                .top_logits
                .map_or_else(|| "off".to_string(), |v| v.to_string()),
            Setting::StopTokens => {
                if s.stop_token.is_empty() {
                    "(none)".to_string()
                } else {
                    s.stop_token.join(",")
                }
            }
            Setting::MoeTopK => s
                .moe_top_k
                .map_or_else(|| "default".to_string(), |v| v.to_string()),
            Setting::MoeNormRescale => on_off(s.moe_norm_rescale),
            Setting::ExpertCacheMb => s
                .expert_cache_mb
                .map_or_else(|| "auto".to_string(), |v| format!("{v} MB")),
            Setting::PinExpertCache => on_off(s.pin_expert_cache),
            Setting::ExpertCachePolicy => s
                .expert_cache_policy
                .clone()
                .unwrap_or_else(|| "slru".to_string()),
            Setting::CacheRoute => on_off(s.cache_route),
            Setting::ExpertPrefetch => s.expert_prefetch.clone(),
            Setting::ResidencyBias => s
                .residency_bias
                .map_or_else(|| "0.0".to_string(), |v| format!("{v:.2}")),
            Setting::PleOffload => s.ple_offload.clone(),
            Setting::PleCacheMb => s
                .ple_cache_mb
                .map_or_else(|| "auto".to_string(), |v| format!("{v} MB")),
            Setting::LoopLayers => s
                .loop_layers
                .clone()
                .unwrap_or_else(|| "(none)".to_string()),
        }
    }
}

fn on_off(on: bool) -> String {
    if on { "On" } else { "Off" }.to_string()
}

impl Default for InferenceTab {
    fn default() -> Self {
        Self::new()
    }
}

// ── Rendering ───────────────────────────────────────────────────────────

impl InferenceTab {
    /// Format a single chat message into styled lines.
    fn format_chat_turn(
        msg: &ChatMessage,
        generating: bool,
        text_width: usize,
        is_selected: bool,
    ) -> Vec<Line<'static>> {
        let mut lines = Vec::new();
        let code_style = theme().text_dim;
        let code_fence_style = theme().text_muted;
        let role_style = match msg.role {
            ChatRole::System => theme().text_muted,
            ChatRole::User => theme().text_success,
            ChatRole::Assistant => theme().text_bright,
        };
        let role_style = if is_selected {
            role_style.add_modifier(ratatui::style::Modifier::REVERSED)
        } else {
            role_style
        };
        let header = if is_selected {
            format!(" [{}] (y to copy) ", msg.role)
        } else {
            format!("[{}]", msg.role)
        };
        lines.push(Line::from(Span::styled(header, role_style)));

        match msg.role {
            ChatRole::Assistant if msg.content.is_empty() => {
                if generating {
                    lines.push(Line::from(Span::styled("  ...", theme().text_muted)));
                }
            }
            ChatRole::Assistant => {
                let (thinking, response) = split_reasoning(&msg.content);
                if let Some(think_text) = thinking {
                    lines.push(Line::from(Span::styled(
                        "  --- thinking ---",
                        theme().text_muted,
                    )));
                    for line in think_text.lines() {
                        for w in wrap_text(line, text_width) {
                            lines
                                .push(Line::from(Span::styled(format!("  {w}"), theme().text_dim)));
                        }
                    }
                    lines.push(Line::from(Span::styled(
                        "  --- response ---",
                        theme().text_muted,
                    )));
                }
                render_markdown_content(
                    response,
                    text_width,
                    &mut lines,
                    theme().text,
                    code_style,
                    code_fence_style,
                );
                if response.is_empty() && generating && thinking.is_some() {
                    lines.push(Line::from(Span::styled("  ...", theme().text_muted)));
                }
            }
            ChatRole::User | ChatRole::System => {
                for line in msg.content.lines() {
                    for w in wrap_text(line, text_width) {
                        lines.push(Line::from(Span::styled(format!("  {w}"), theme().text)));
                    }
                }
            }
        }

        if let Some(tok_sec) = msg.tok_sec {
            lines.push(Line::from(Span::styled(
                format!(
                    "  ({} tokens, {:.0} tok/s)",
                    msg.tokens.unwrap_or(0),
                    tok_sec
                ),
                theme().text_muted,
            )));
        }
        lines.push(Line::from(""));
        lines
    }

    /// Build the chat lines for rendering, caching finalized turns to avoid
    /// re-wrapping history on every streamed token.
    fn build_chat_lines(&mut self, wrap_width: u16) -> Vec<Line<'static>> {
        let text_width = wrap_width.saturating_sub(4) as usize;
        let msg_count = self.messages.len();
        if self.cached_turns.len() > msg_count {
            self.cached_turns.truncate(msg_count);
        }

        let mut lines: Vec<Line<'static>> = Vec::new();
        for (msg_idx, msg) in self.messages.iter().enumerate() {
            let is_selected = self.selected_message == Some(msg_idx);
            let is_streaming_last = self.generating && msg_idx + 1 == msg_count;
            let tok_sec_bits = msg.tok_sec.map(f64::to_bits);

            if !is_streaming_last
                && let Some(cached) = self.cached_turns.get(msg_idx)
                && cached.role == msg.role
                && cached.wrap_width == wrap_width
                && cached.selected == is_selected
                && cached.content_len == msg.content.len()
                && cached.tokens == msg.tokens
                && cached.tok_sec_bits == tok_sec_bits
            {
                lines.extend(cached.lines.iter().cloned());
                continue;
            }

            let turn_lines = Self::format_chat_turn(msg, self.generating, text_width, is_selected);
            lines.extend(turn_lines.iter().cloned());

            if !is_streaming_last {
                let entry = CachedTurn {
                    role: msg.role,
                    wrap_width,
                    selected: is_selected,
                    content_len: msg.content.len(),
                    tokens: msg.tokens,
                    tok_sec_bits,
                    lines: turn_lines,
                };
                if msg_idx < self.cached_turns.len() {
                    self.cached_turns[msg_idx] = entry;
                } else if msg_idx == self.cached_turns.len() {
                    self.cached_turns.push(entry);
                }
            }
        }
        lines
    }
}

/// Normalize code fences so they always appear on their own line.
///
/// Models sometimes emit text without real newline characters, causing ```
/// to appear inline (e.g. "Here's the code:```pythondef fizzbuzz()...```Done!").
/// This preprocessor inserts `\n` before/after ``` markers so that
/// `render_markdown_content` can detect fences reliably via `.lines()`.
fn normalize_code_fences(text: &str) -> String {
    let mut result = String::with_capacity(text.len() + 128);
    let mut rest = text;

    while let Some(pos) = rest.find("```") {
        let before = &rest[..pos];
        result.push_str(before);
        if !result.is_empty() && !result.ends_with('\n') {
            result.push('\n');
        }
        result.push_str("```");
        rest = &rest[pos + 3..];

        // Consume optional language tag (alphanumeric, _, -, +, .)
        let lang_end = rest
            .find(|c: char| {
                !c.is_ascii_alphanumeric() && c != '_' && c != '-' && c != '+' && c != '.'
            })
            .unwrap_or(rest.len());
        if lang_end > 0 {
            result.push_str(&rest[..lang_end]);
            rest = &rest[lang_end..];
        }
        if !rest.is_empty() && !rest.starts_with('\n') {
            result.push('\n');
        }
    }
    result.push_str(rest);
    result
}

/// Render text content with basic markdown code block detection: fenced
/// blocks get a distinct style, their lines are truncated rather than wrapped,
/// and normal text is word-wrapped.
fn render_markdown_content(
    text: &str,
    wrap_width: usize,
    lines: &mut Vec<Line<'static>>,
    text_style: Style,
    code_style: Style,
    fence_style: Style,
) {
    let normalized = normalize_code_fences(text);
    let mut in_code_block = false;
    let code_inner_width = wrap_width.saturating_sub(4);

    for line in normalized.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            if !in_code_block {
                let lang = trimmed.strip_prefix("```").unwrap_or("").trim();
                let label = if lang.is_empty() {
                    "  ``` ".to_string()
                } else {
                    format!("  ```{lang} ")
                };
                lines.push(Line::from(Span::styled(label, fence_style)));
                in_code_block = true;
            } else {
                lines.push(Line::from(Span::styled("  ```", fence_style)));
                in_code_block = false;
            }
            continue;
        }
        if in_code_block {
            let display: String = line.chars().take(code_inner_width).collect();
            lines.push(Line::from(Span::styled(
                format!("    {display}"),
                code_style,
            )));
        } else if trimmed.is_empty() {
            lines.push(Line::from(Span::styled("  ", text_style)));
        } else {
            for w in wrap_text(line, wrap_width) {
                lines.push(Line::from(Span::styled(format!("  {w}"), text_style)));
            }
        }
    }
}

/// Simple word wrap that breaks at word boundaries. Width is counted in
/// characters; a word longer than the line is broken.
fn wrap_text(text: &str, max_width: usize) -> Vec<String> {
    if max_width == 0 || text.chars().count() <= max_width {
        return vec![text.to_string()];
    }
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut current_width = 0usize;
    for word in text.split_whitespace() {
        let word_width = word.chars().count();
        if !current.is_empty() && current_width + 1 + word_width <= max_width {
            current.push(' ');
            current.push_str(word);
            current_width += 1 + word_width;
            continue;
        }
        if !current.is_empty() {
            lines.push(std::mem::take(&mut current));
            current_width = 0;
        }
        if word_width <= max_width {
            current = word.to_string();
            current_width = word_width;
        } else {
            // Break a long word at character boundaries.
            let chars: Vec<char> = word.chars().collect();
            let mut pieces = chars
                .chunks(max_width)
                .map(|c| c.iter().collect::<String>());
            let last = pieces.next_back();
            lines.extend(pieces);
            if let Some(last) = last {
                current_width = last.chars().count();
                current = last;
            }
        }
    }
    if !current.is_empty() || lines.is_empty() {
        lines.push(current);
    }
    lines
}

impl Widget for &mut InferenceTab {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let default_w = if self.focus == InferenceFocus::Settings {
            34
        } else {
            30
        };
        self.render_with_sidebar_width(area, buf, default_w);
    }
}

impl InferenceTab {
    pub fn render_with_sidebar_width(&mut self, area: Rect, buf: &mut Buffer, sidebar_w: u16) {
        if self.sidebar_visible && area.width > 50 {
            let sidebar_width = sidebar_w.clamp(24, area.width.saturating_sub(24).max(24));
            let [chat_area, sidebar_area] =
                Layout::horizontal([Constraint::Fill(1), Constraint::Length(sidebar_width)])
                    .areas(area);
            let [messages_area, input_area] =
                Layout::vertical([Constraint::Fill(1), Constraint::Length(3)]).areas(chat_area);
            self.render_messages(messages_area, buf);
            self.render_input(input_area, buf);
            self.render_settings(sidebar_area, buf);
            publish(
                Rect::new(sidebar_area.x.saturating_sub(1), area.y, 2, area.height),
                HitTarget::Divider {
                    id: DividerId::ChatSidebar,
                    vertical: true,
                },
            );
        } else {
            let [messages_area, input_area] =
                Layout::vertical([Constraint::Fill(1), Constraint::Length(3)]).areas(area);
            self.render_messages(messages_area, buf);
            self.render_input(input_area, buf);
        }
    }
}

impl InferenceTab {
    fn render_messages(&mut self, area: Rect, buf: &mut Buffer) {
        let browsing = self.focus == InferenceFocus::Browse;
        let title = match (&self.model_id, browsing) {
            (Some(id), true) => format!(" Chat -- {id} [BROWSE] "),
            (Some(id), false) => format!(" Chat -- {id} "),
            (None, _) => " Chat (Ctrl+P to select a model) ".to_string(),
        };
        let block = focusable_block(title, browsing);
        let inner = block.inner(area);
        block.render(area, buf);
        publish(area, HitTarget::Pane(PaneId::ChatMessages));

        if self.messages.is_empty() {
            use crate::tui::widgets::controls::{key, strip};
            let [intro, actions, body] = Layout::vertical([
                Constraint::Length(2),
                Constraint::Length(1),
                Constraint::Fill(1),
            ])
            .areas(inner);
            Line::styled("  Local inference", theme().block_title).render(intro, buf);
            strip(
                actions,
                buf,
                &[
                    ("Select model", key("Ctrl+P")),
                    ("System prompt", key("Ctrl+E")),
                    ("Settings", key("Ctrl+S")),
                ],
            );
            Paragraph::new("\n  Enter a prompt below to start a conversation.")
                .style(theme().text_dim)
                .render(body, buf);
            return;
        }

        let chat_lines = self.build_chat_lines(inner.width);
        // Track message header rows for click-to-copy hit testing.
        let mut msg_row_ranges: Vec<(usize, usize, usize)> = Vec::new();
        {
            let mut cursor_y = 0usize;
            for (msg_idx, msg) in self.messages.iter().enumerate() {
                let len = self
                    .cached_turns
                    .get(msg_idx)
                    .map(|c| c.lines.len())
                    .unwrap_or_else(|| {
                        Self::format_chat_turn(
                            msg,
                            self.generating,
                            inner.width.saturating_sub(4) as usize,
                            self.selected_message == Some(msg_idx),
                        )
                        .len()
                    });
                msg_row_ranges.push((msg_idx, cursor_y, cursor_y + len));
                cursor_y += len;
            }
        }
        let total = chat_lines.len();
        let height = inner.height as usize;
        let max_scroll = total.saturating_sub(height);
        self.message_scroll = self.message_scroll.min(max_scroll);

        // Only the visible rows are handed to the widget: it scrolls by a u16,
        // which a long conversation outgrows.
        let visible: Vec<Line<'static>> = chat_lines
            .into_iter()
            .skip(self.message_scroll)
            .take(height)
            .collect();
        Paragraph::new(visible).render(inner, buf);

        for (msg_idx, start, end) in msg_row_ranges {
            let vis_start = start.saturating_sub(self.message_scroll);
            let vis_end = end.saturating_sub(self.message_scroll).min(height);
            if vis_end > vis_start && end > self.message_scroll {
                let rect = Rect::new(
                    inner.x,
                    inner.y + vis_start as u16,
                    inner.width.saturating_sub(1),
                    (vis_end - vis_start) as u16,
                );
                publish(rect, HitTarget::ChatMessage(msg_idx));
            }
        }

        if total > height {
            let mut scrollbar_state = ScrollbarState::new(max_scroll).position(self.message_scroll);
            Scrollbar::new(ScrollbarOrientation::VerticalRight).render(
                inner,
                buf,
                &mut scrollbar_state,
            );
            let sb_rect = Rect::new(inner.right().saturating_sub(1), inner.y, 1, inner.height);
            publish(
                sb_rect,
                HitTarget::Scrollbar {
                    target: ScrollTarget::ChatMessages,
                    area: sb_rect,
                    max_scroll,
                },
            );
        }
    }

    fn render_input(&self, area: Rect, buf: &mut Buffer) {
        let focused = self.focus == InferenceFocus::Input;
        let title = if self.generating {
            " Generating... (Esc to stop) "
        } else if self.focus == InferenceFocus::Browse {
            " Input (Esc to exit browse) "
        } else {
            " Input "
        };
        let block = focusable_block(title, focused);

        let entry = block.inner(area);
        block.render(area, buf);
        publish(area, HitTarget::ChatInput);
        if self.input_buffer.is_empty() {
            if !self.generating {
                Line::styled("Type a message…", theme().text_muted).render(entry, buf);
            }
        } else if focused {
            crate::tui::widgets::controls::editor(
                entry,
                buf,
                &self.input_buffer,
                self.cursor_position,
            );
        } else {
            Line::styled(self.input_buffer.as_str(), theme().text).render(entry, buf);
        }
    }

    pub fn move_to(&mut self, index: usize) {
        if self.input_buffer.is_char_boundary(index) {
            self.cursor_position = index;
        }
    }

    fn render_settings(&mut self, area: Rect, buf: &mut Buffer) {
        let focused = self.focus == InferenceFocus::Settings;
        let block = focusable_block(" Settings ", focused);
        let inner = block.inner(area);
        block.render(area, buf);
        publish(area, HitTarget::Pane(PaneId::ChatSettings));

        let model_label = self.model_id.as_deref().unwrap_or("(none)");
        let max_width = inner.width.saturating_sub(10) as usize;
        let chars: Vec<char> = model_label.chars().collect();
        let model_text = if chars.len() > max_width && max_width > 2 {
            let tail: String = chars[chars.len() - (max_width - 2)..].iter().collect();
            format!("..{tail}")
        } else {
            model_label.to_string()
        };
        let mut lines: Vec<Line<'_>> = vec![Line::from(vec![
            Span::styled("  Model: ", theme().kv_key),
            Span::styled(model_text, theme().kv_value),
        ])];
        if let Some(profile) = &self.model_profile {
            lines.push(profile_strip_line(profile, inner.width as usize));
        }
        lines.push(Line::from(vec![
            Span::styled(" System: ", theme().kv_key),
            Span::styled(
                if self.spec.system.as_deref().is_some_and(|s| !s.is_empty()) {
                    "set (Ctrl+E)"
                } else {
                    "none (Ctrl+E)"
                },
                theme().text_dim,
            ),
        ]));
        lines.push(Line::from(""));

        let visible = self.visible_settings();
        let selected_idx = self.settings_selected.min(visible.len().saturating_sub(1));
        let mut selected_row = 0usize;
        let mut setting_rows: Vec<(usize, usize)> = Vec::with_capacity(visible.len());
        for (i, setting) in visible.iter().enumerate() {
            let selected = focused && i == selected_idx;
            let row_idx = lines.len();
            if i == selected_idx {
                selected_row = row_idx;
            }
            setting_rows.push((i, row_idx));
            let value_style = if selected {
                theme().table_selected
            } else {
                theme().text
            };
            let hint = if !selected {
                ""
            } else if setting.is_text_modal() {
                " [Enter, d]"
            } else {
                " [-/+, d]"
            };
            lines.push(Line::from(vec![
                Span::styled(format!("{:>12}: ", setting.label()), theme().kv_key),
                Span::styled(self.setting_text(*setting), value_style),
                Span::styled(hint, theme().text_muted),
            ]));
        }
        let backend = InferenceBackend::ALL
            .iter()
            .find(|b| b.as_str() == self.spec.backend)
            .copied()
            .unwrap_or(InferenceBackend::Auto);
        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  ", theme().text_muted),
            Span::styled(backend.label(), theme().kv_value),
            Span::styled(" — ", theme().text_muted),
            Span::styled(backend.description(), theme().text_muted),
        ]));
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            if focused {
                " Ctrl+S: back to input"
            } else {
                " Ctrl+S: edit settings"
            },
            theme().text_muted,
        )));
        lines.push(Line::from(Span::styled(
            " Ctrl+H: hide sidebar",
            theme().text_muted,
        )));

        let height = inner.height as usize;
        let total = lines.len();
        let max_scroll = total.saturating_sub(height);
        if height > 0 && focused {
            if selected_row < self.settings_scroll {
                self.settings_scroll = selected_row;
            } else if selected_row >= self.settings_scroll + height {
                self.settings_scroll = selected_row + 1 - height;
            }
        }
        self.settings_scroll = self.settings_scroll.min(max_scroll);

        let visible_lines: Vec<Line<'_>> = lines
            .into_iter()
            .skip(self.settings_scroll)
            .take(height)
            .collect();
        Paragraph::new(visible_lines).render(inner, buf);

        for (row, shortcut) in [
            (0, "Ctrl+P"),
            (1 + usize::from(self.model_profile.is_some()), "Ctrl+E"),
            (total - 2, "Ctrl+S"),
            (total - 1, "Ctrl+H"),
        ] {
            if let Some(y) = row
                .checked_sub(self.settings_scroll)
                .filter(|y| *y < height)
            {
                let rect = Rect::new(
                    inner.x,
                    inner.y + y as u16,
                    inner.width.saturating_sub(1),
                    1,
                );
                if is_hovered(rect) {
                    buf.set_style(rect, theme().hover);
                }
                publish(rect, crate::tui::widgets::controls::key(shortcut));
            }
        }
        for (setting_idx, row_idx) in setting_rows {
            if row_idx >= self.settings_scroll && row_idx < self.settings_scroll + height {
                let y = inner.y + (row_idx - self.settings_scroll) as u16;
                let rect = Rect::new(inner.x, y, inner.width.saturating_sub(1), 1);
                if !(focused && setting_idx == selected_idx) && is_hovered(rect) {
                    buf.set_style(rect, theme().hover);
                }
                publish(rect, HitTarget::ChatSetting(setting_idx));
            }
        }

        if total > height {
            let mut sb = ScrollbarState::new(max_scroll).position(self.settings_scroll);
            Scrollbar::new(ScrollbarOrientation::VerticalRight).render(inner, buf, &mut sb);
            let sb_rect = Rect::new(inner.right().saturating_sub(1), inner.y, 1, inner.height);
            publish(
                sb_rect,
                HitTarget::Scrollbar {
                    target: ScrollTarget::ChatSettings,
                    area: sb_rect,
                    max_scroll,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::cli_check::assert_parses;
    use crate::tui::jobs::LaunchPlan;
    use pmetal_data::stream_format::{ANSWER_LABEL, THINKING_LABEL};

    fn plan_of(tab: &mut InferenceTab) -> LaunchPlan {
        let spec = tab.build_infer_spec("/models/m".into(), "hello".into(), None);
        LaunchPlan {
            subcommand: "infer".into(),
            argv: pmetal_core::JobFields::to_argv(&spec),
            deltas: true,
            ..LaunchPlan::default()
        }
    }

    fn screen(tab: &mut InferenceTab, w: u16, h: u16) -> String {
        crate::tui::tabs::test_util::render_screen(w, h, |area, buf| tab.render(area, buf))
    }

    #[test]
    fn a_fresh_chat_passes_nothing_the_model_decides() {
        let mut tab = InferenceTab::new();
        let plan = plan_of(&mut tab);
        // Temperature, sampling and the token limit are the model's own until
        // someone sets them.
        for flag in [
            "--temperature",
            "--top-k",
            "--top-p",
            "--min-p",
            "--repetition-penalty",
            "--frequency-penalty",
            "--presence-penalty",
            "--max-tokens",
            "--seed",
            "--reasoning-effort",
            "--kv-quant",
        ] {
            assert!(
                !plan.argv.contains(&flag.to_string()),
                "{flag} in {:?}",
                plan.argv
            );
        }
        assert!(plan.argv.contains(&"--chat".to_string()));
        assert_parses(&plan);
    }

    #[test]
    fn a_launched_chat_is_accepted_by_the_cli_with_every_setting_touched() {
        // The old command line ended in a `--show-thinking` the CLI no longer
        // has, so no message could be sent at all.
        let mut tab = InferenceTab::new();
        for i in 0..tab.visible_settings().len() {
            tab.settings_selected = i;
            tab.increment_setting();
        }
        tab.spec.reasoning_effort = Some("high".into());
        let plan = plan_of(&mut tab);
        assert!(!plan.argv.contains(&"--show-thinking".to_string()));
        assert_parses(&plan);
    }

    #[test]
    fn zero_temperature_is_greedy_decoding_and_is_passed() {
        // The old builder turned temperature 0 into "not set".
        let mut tab = InferenceTab::new();
        tab.settings_selected = 0;
        tab.spec.temperature = Some(0.1);
        tab.decrement_setting();
        assert_eq!(tab.spec.temperature, Some(0.0));
        let plan = plan_of(&mut tab);
        let at = plan.argv.iter().position(|a| a == "--temperature").unwrap();
        assert_eq!(plan.argv[at + 1], "0");
        assert_parses(&plan);
    }

    #[test]
    fn settings_step_within_the_specs_bounds_and_start_from_a_sensible_value() {
        let mut tab = InferenceTab::new();
        tab.settings_selected = 0;
        tab.increment_setting();
        assert_eq!(tab.spec.temperature, Some(0.7));
        for _ in 0..100 {
            tab.increment_setting();
        }
        let (_, max) = bounds("temperature");
        assert_eq!(tab.spec.temperature, Some(max as f32));
        // `d` goes back to the model's own.
        tab.reset_setting();
        assert_eq!(tab.spec.temperature, None);
        // The penalties may be negative where the spec allows it.
        tab.settings_selected = 6; // frequency penalty
        tab.spec.frequency_penalty = Some(0.0);
        tab.decrement_setting();
        assert_eq!(tab.spec.frequency_penalty, Some(-0.05));
        // Steps do not drift: seven 0.1 steps from 0.7 are 1.4.
        tab.settings_selected = 0;
        tab.spec.temperature = Some(0.7);
        for _ in 0..7 {
            tab.increment_setting();
        }
        assert_eq!(tab.spec.temperature, Some(1.4));
    }

    #[test]
    fn the_kv_cache_choice_stands_for_the_specs_fields() {
        let mut tab = InferenceTab::new();
        tab.settings_selected = SETTINGS
            .iter()
            .position(|s| *s == Setting::KvCache)
            .expect("KvCache setting");
        let mut seen = Vec::new();
        for _ in 0..KvMode::ALL.len() {
            tab.increment_setting();
            seen.push(KvMode::of(&tab.spec));
        }
        // A full circle, each mode distinct, ending where it started.
        assert_eq!(seen.last(), Some(&KvMode::Auto));
        let mut distinct = seen.clone();
        distinct.dedup();
        assert_eq!(distinct.len(), KvMode::ALL.len());
        KvMode::Fp16.apply(&mut tab.spec);
        assert!(tab.spec.no_kv_quant && tab.spec.kv_quant.is_none());
        KvMode::TurboQuant4.apply(&mut tab.spec);
        assert!(!tab.spec.no_kv_quant && tab.spec.kv_turboquant && tab.spec.kv_quant == Some(4));
        assert_parses(&plan_of(&mut tab));
    }

    #[test]
    fn multi_turn_chat_passes_messages_file_with_history() {
        let mut tab = InferenceTab::new();
        tab.add_user_message("My name is Ada.");
        tab.messages.push(ChatMessage {
            role: ChatRole::Assistant,
            content: "Hello Ada!".into(),
            tokens: Some(3),
            tok_sec: Some(100.0),
        });
        let spec = tab.build_infer_spec("/models/m".into(), "What is my name?".into(), None);
        let path = spec
            .messages_file
            .as_deref()
            .expect("multi-turn chat should populate messages_file");
        let text = std::fs::read_to_string(path).unwrap();
        assert!(text.contains("My name is Ada."), "{text}");
        assert!(text.contains("Hello Ada!"), "{text}");
        assert!(text.contains("What is my name?"), "{text}");
        assert!(spec.prompt.is_empty());
    }

    #[test]
    fn a_reply_streams_in_and_is_settled_from_the_whole_output() {
        let mut tab = InferenceTab::new();
        tab.add_user_message("Capital of France?");
        tab.start_generation("j1".into());
        tab.receive("========\nGenerating...\nThe cap");
        assert_eq!(tab.messages.last().unwrap().content, "The cap");
        // A piece that never arrived is made up from the job's whole output.
        let whole = "========\nGenerating...\nThe capital is Paris.\n\n---\nGenerated 6 tokens in 0.50s\nDecode: 200 tok/s (x)\n";
        let stats = tab
            .finish_generation(whole)
            .expect("the footer was reached");
        assert_eq!(stats.tokens, 6);
        let reply = tab.messages.last().unwrap();
        assert_eq!(reply.content, "The capital is Paris.");
        assert_eq!((reply.tokens, reply.tok_sec), (Some(6), Some(200.0)));
        assert!(!tab.generating && tab.job.is_none());
    }

    #[test]
    fn a_generation_that_produced_nothing_leaves_no_empty_reply() {
        let mut tab = InferenceTab::new();
        tab.add_user_message("hi");
        tab.start_generation("j".into());
        assert!(tab.finish_generation("error: model not found\n").is_none());
        tab.discard_empty_reply();
        assert_eq!(tab.messages.len(), 1);
    }

    #[test]
    fn reasoning_is_shown_apart_from_the_answer_and_copy_takes_only_the_answer() {
        let mut tab = InferenceTab::new();
        tab.messages.push(ChatMessage {
            role: ChatRole::Assistant,
            content: format!("{THINKING_LABEL}count the letters{ANSWER_LABEL}Three"),
            tokens: None,
            tok_sec: None,
        });
        let text = screen(&mut tab, 100, 24);
        assert!(
            text.contains("--- thinking ---") && text.contains("count the letters"),
            "{text}"
        );
        assert!(
            text.contains("--- response ---") && text.contains("Three"),
            "{text}"
        );
        tab.enter_browse_mode();
        assert_eq!(tab.yank_selected().as_deref(), Some("Three"));
    }

    #[test]
    fn the_models_own_defaults_are_shown_until_a_setting_is_touched() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"temperature":0.6,"top_k":20,"top_p":0.95,"max_new_tokens":4096}"#,
        )
        .unwrap();
        let mut tab = InferenceTab::new();
        tab.load_model_settings(dir.path());
        tab.model_id = Some("m".into());
        let text = screen(&mut tab, 120, 30);
        assert!(text.contains("model (0.6)"), "{text}");
        assert!(text.contains("model (4096)"), "{text}");
        // Loading them did not turn them into arguments.
        assert_eq!(tab.spec.temperature, None);
        assert_eq!(tab.spec.max_tokens, None);
    }

    #[test]
    fn the_input_line_edits_multibyte_text() {
        let mut tab = InferenceTab::new();
        for c in "héllo".chars() {
            tab.insert_char(c);
        }
        tab.move_cursor_left();
        tab.move_cursor_left();
        tab.delete_char();
        tab.move_cursor_right();
        assert_eq!(tab.input(), "hélo");
        tab.paste(" wörld\r\nline");
        assert_eq!(tab.input(), "hél wörld\nlineo");
        assert_eq!(tab.take_input().chars().next(), Some('h'));
        assert_eq!(tab.input(), "");
    }

    #[test]
    fn wrapping_breaks_long_words_and_keeps_short_ones_whole() {
        assert_eq!(wrap_text("aaa bbb ccc", 7), ["aaa bbb", "ccc"]);
        assert_eq!(wrap_text("abcdefghij", 4), ["abcd", "efgh", "ij"]);
        assert_eq!(
            wrap_text("x abcdefghij y", 4),
            ["x", "abcd", "efgh", "ij y"]
        );
        assert_eq!(wrap_text("", 5), [""]);
    }

    #[test]
    fn the_chat_draws_at_any_size_and_with_a_long_conversation() {
        let mut tab = InferenceTab::new();
        tab.model_id = Some("org/a-very-long-model-name-for-the-sidebar".into());
        for n in 0..300 {
            tab.add_user_message(&format!("question {n} {}", "word ".repeat(30)));
            tab.messages.push(ChatMessage {
                role: ChatRole::Assistant,
                content: format!(
                    "answer {n}\n```rust\nlet x = {n};\n```\n{}",
                    "text ".repeat(40)
                ),
                tokens: Some(10),
                tok_sec: Some(5.0),
            });
        }
        for &(w, h) in &[(0, 0), (1, 1), (10, 4), (40, 10), (80, 24), (200, 60)] {
            screen(&mut tab, w, h);
            tab.focus = InferenceFocus::Settings;
            screen(&mut tab, w, h);
            tab.focus = InferenceFocus::Input;
        }
        // Scrolling past the start or the end is held at the ends.
        for _ in 0..1000 {
            tab.scroll_up();
        }
        screen(&mut tab, 80, 24);
        for _ in 0..100_000 {
            tab.scroll_down();
        }
        screen(&mut tab, 80, 24);
    }

    #[test]
    fn profile_filtering_hides_unsupported_inference_settings_and_clear_chat_resets() {
        let mut tab = InferenceTab::new();
        let default_visible = tab.visible_settings();
        assert!(!default_visible.contains(&Setting::MoeTopK));
        assert!(!default_visible.contains(&Setting::PleOffload));
        assert!(!default_visible.contains(&Setting::LoopLayers));
        assert!(!default_visible.contains(&Setting::IsqImatrix));

        let mut llama_profile = pmetal_core::ModelProfile {
            category: pmetal_core::ModelCategory::Llm,
            family: "Llama".to_string(),
            ..Default::default()
        };
        tab.set_model_profile(Some(llama_profile.clone()));
        let visible = tab.visible_settings();
        assert!(!visible.contains(&Setting::AneWeights));
        assert!(!visible.contains(&Setting::Mtp));
        assert!(!visible.contains(&Setting::Reasoning));
        assert!(!visible.contains(&Setting::ThinkingBudget));

        llama_profile.capabilities.ane = true;
        llama_profile.capabilities.mtp = true;
        llama_profile.capabilities.reasoning_effort = true;
        llama_profile.capabilities.thinking = true;
        llama_profile.capabilities.moe = true;
        llama_profile.capabilities.ple = true;
        llama_profile.capabilities.looped_depth = true;
        tab.set_model_profile(Some(llama_profile.clone()));
        let expanded = tab.visible_settings();
        assert!(expanded.contains(&Setting::ThinkingBudget));
        assert!(expanded.contains(&Setting::MoeTopK));
        assert!(expanded.contains(&Setting::PleOffload));
        assert!(expanded.contains(&Setting::LoopLayers));
        tab.set_model_profile(Some(llama_profile));
        tab.spec.isq = Some("q4".into());
        tab.spec.pld = true;
        tab.spec.json = true;
        tab.spec.moe_top_k = Some(4);
        assert_eq!(tab.visible_settings().len(), SETTINGS.len());

        tab.add_user_message("hello");
        tab.enter_browse_mode();
        assert_eq!(tab.focus, InferenceFocus::Browse);
        tab.clear_chat();
        assert!(tab.messages.is_empty());
        assert_eq!(tab.focus, InferenceFocus::Input);
        assert_eq!(tab.scroll_position(), 0);
    }
}
