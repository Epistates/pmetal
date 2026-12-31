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

mod fsm;
mod session;
mod spoken;
#[cfg(test)]
mod tests;
mod xml_schema;

pub use fsm::{
    FcActor, FcConstrainedDecoder, FcFsmConfig, FcPhase, FcProtocolFsm, FcStepOptions, FcSymbol,
    FcTrack, FcWrapper, SpokenStep, TtsPadProtocol,
};
pub use session::{
    FcClosedSpan, FcDuplexConfig, FcDuplexSession, FcInputEvent, FcSpokenOutput, FcUnitOutput,
};
pub use xml_schema::{
    FcFunctionDef, FcToolCall, FcToolDef, FcToolFormat, ParsedFcToolCall, cast_by_schema,
    deserialize_tool_call, render_tool_system_block, safe_deserialize_tool_call,
    serialize_tool_call,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Semantic keys for all 46 MiniCPM-o 5.5 `FcDuplex` protocol special tokens.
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
