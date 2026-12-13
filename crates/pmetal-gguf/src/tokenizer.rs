//! Dependency-free extraction of tokenizer data from GGUF metadata.
//!
//! GGUF checkpoints embed their tokenizer as `tokenizer.ggml.*` metadata rather
//! than a HuggingFace `tokenizer.json`. This module reads that metadata into a
//! neutral [`GgufTokenizerData`] struct — no `tokenizers` dependency, so the
//! low-level GGUF crate stays lean. Higher layers (e.g. `pmetal-data`) turn this
//! into a runnable `tokenizers::Tokenizer`.

use crate::{GgufContent, MetadataValue, keys};

/// GGUF token-type codes. Stored per token in
/// `tokenizer.ggml.token_type`.
pub mod token_type {
    /// Ordinary vocabulary token.
    pub const NORMAL: i32 = 1;
    /// Unknown token (`<unk>`).
    pub const UNKNOWN: i32 = 2;
    /// Control / special token (`<s>`, `</s>`, chat markers) — must not be split.
    pub const CONTROL: i32 = 3;
    /// User-defined added token — must not be split.
    pub const USER_DEFINED: i32 = 4;
    /// Unused slot.
    pub const UNUSED: i32 = 5;
    /// Raw byte token (`<0xNN>`).
    pub const BYTE: i32 = 6;
}

/// Tokenizer data extracted from GGUF metadata.
///
/// Field presence depends on the tokenizer model: BPE checkpoints (`gpt2`)
/// carry `merges` and usually no `scores`; SentencePiece checkpoints (`llama`)
/// carry `scores` and no `merges`.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct GgufTokenizerData {
    /// GGUF tokenizer model (`tokenizer.ggml.model`): `"llama"` (SPM), `"gpt2"` (BPE), `"bert"`, …
    pub model: String,
    /// Pre-tokenizer identifier (`tokenizer.ggml.pre`), e.g. `"llama-bpe"`,
    /// `"qwen2"`, `"default"`. Absent on older exports.
    pub pre: Option<String>,
    /// Vocabulary, indexed by token id.
    pub tokens: Vec<String>,
    /// Per-token unigram scores (SPM). Empty when absent.
    pub scores: Vec<f32>,
    /// Per-token type codes (see [`token_type`]). Empty when absent.
    pub token_types: Vec<i32>,
    /// BPE merge rules, each `"left right"`. Empty when absent.
    pub merges: Vec<String>,
    /// Beginning-of-sequence token id.
    pub bos_id: Option<u32>,
    /// End-of-sequence token id.
    pub eos_id: Option<u32>,
    /// Unknown token id.
    pub unk_id: Option<u32>,
    /// Padding token id.
    pub pad_id: Option<u32>,
    /// End-of-turn token id (`tokenizer.ggml.eot_token_id`): what a chat
    /// model writes to close its reply when that differs from the EOS.
    pub eot_id: Option<u32>,
    /// End-of-message token id (`tokenizer.ggml.eom_token_id`): what a model
    /// writes to hand a tool call back to its caller.
    pub eom_id: Option<u32>,
    /// Whether the model prepends BOS by default.
    pub add_bos: Option<bool>,
    /// Whether the model appends EOS by default.
    pub add_eos: Option<bool>,
    /// Whether SentencePiece text gets a leading `▁`
    /// (`tokenizer.ggml.add_space_prefix`). Absent in older exports, which
    /// prefix.
    pub add_space_prefix: Option<bool>,
    /// Embedded chat template (`tokenizer.chat_template`), if any.
    pub chat_template: Option<String>,
}

impl GgufTokenizerData {
    /// True when the vocabulary is populated enough to build a tokenizer.
    pub fn is_usable(&self) -> bool {
        !self.tokens.is_empty()
    }

    /// Ids flagged as CONTROL or USER_DEFINED — special tokens that must be
    /// preserved verbatim (never split) during (de)tokenization.
    pub fn special_token_ids(&self) -> Vec<u32> {
        self.token_types
            .iter()
            .enumerate()
            .filter(|&(_, &t)| t == token_type::CONTROL || t == token_type::USER_DEFINED)
            .map(|(i, _)| i as u32)
            .collect()
    }
}

fn get_u32(content: &GgufContent, key: &str) -> Option<u32> {
    u32::try_from(content.get_u64(key)?).ok()
}

fn get_string(content: &GgufContent, key: &str) -> Option<String> {
    content.get_str(key).map(str::to_string)
}

fn string_array(content: &GgufContent, key: &str) -> Vec<String> {
    match content.get_metadata(key) {
        Some(MetadataValue::Array(arr)) => arr
            .iter()
            .filter_map(|v| match v {
                MetadataValue::String(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn f32_array(content: &GgufContent, key: &str) -> Vec<f32> {
    match content.get_metadata(key) {
        Some(MetadataValue::Array(arr)) => arr
            .iter()
            .filter_map(|v| match v {
                MetadataValue::Float32(f) => Some(*f),
                MetadataValue::Float64(f) => Some(*f as f32),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn i32_array(content: &GgufContent, key: &str) -> Vec<i32> {
    match content.get_metadata(key) {
        Some(MetadataValue::Array(arr)) => arr
            .iter()
            .filter_map(|v| match v {
                MetadataValue::Int32(i) => Some(*i),
                MetadataValue::Uint32(i) => i32::try_from(*i).ok(),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

impl GgufContent {
    /// Extract tokenizer data from GGUF metadata.
    ///
    /// Returns `None` when the file carries no token vocabulary
    /// (`tokenizer.ggml.tokens`), i.e. there is nothing to reconstruct.
    pub fn tokenizer_data(&self) -> Option<GgufTokenizerData> {
        let tokens = string_array(self, keys::TOKENIZER_TOKENS);
        if tokens.is_empty() {
            return None;
        }
        Some(GgufTokenizerData {
            model: get_string(self, keys::TOKENIZER_MODEL).unwrap_or_default(),
            pre: get_string(self, keys::TOKENIZER_PRE),
            tokens,
            scores: f32_array(self, keys::TOKENIZER_SCORES),
            token_types: i32_array(self, keys::TOKENIZER_TOKEN_TYPE),
            merges: string_array(self, keys::TOKENIZER_MERGES),
            bos_id: get_u32(self, keys::TOKENIZER_BOS_TOKEN_ID),
            eos_id: get_u32(self, keys::TOKENIZER_EOS_TOKEN_ID),
            unk_id: get_u32(self, keys::TOKENIZER_UNK_TOKEN_ID),
            pad_id: get_u32(self, keys::TOKENIZER_PAD_TOKEN_ID),
            eot_id: get_u32(self, keys::TOKENIZER_EOT_TOKEN_ID),
            eom_id: get_u32(self, keys::TOKENIZER_EOM_TOKEN_ID),
            add_bos: self.get_bool(keys::TOKENIZER_ADD_BOS),
            add_eos: self.get_bool(keys::TOKENIZER_ADD_EOS),
            add_space_prefix: self.get_bool(keys::TOKENIZER_ADD_SPACE_PREFIX),
            chat_template: get_string(self, keys::TOKENIZER_CHAT_TEMPLATE),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GgufBuilder;
    use std::io::Cursor;

    fn round_trip_content(builder: GgufBuilder) -> GgufContent {
        let bytes = builder.build_to_bytes().unwrap();
        GgufContent::read(&mut Cursor::new(bytes)).unwrap()
    }

    #[test]
    fn missing_tokens_returns_none_and_empty_is_unusable() {
        let empty = GgufTokenizerData::default();
        assert!(!empty.is_usable());
        assert!(empty.special_token_ids().is_empty());

        let builder = GgufBuilder::with_model("llama", "no-tok");
        let content = round_trip_content(builder);
        assert!(content.tokenizer_data().is_none());
    }

    #[test]
    fn extracts_bpe_and_spm_fields_and_special_tokens() {
        let mut builder = GgufBuilder::with_model("qwen2", "tok-test");
        builder
            .add_string(keys::TOKENIZER_MODEL, "gpt2")
            .add_string(keys::TOKENIZER_PRE, "qwen2")
            .add_string_array(
                keys::TOKENIZER_TOKENS,
                vec![
                    "<unk>".into(),
                    "<s>".into(),
                    "hello".into(),
                    "<|im_end|>".into(),
                    "<custom>".into(),
                ],
            )
            .add_i32_array(
                keys::TOKENIZER_TOKEN_TYPE,
                vec![
                    token_type::UNKNOWN,
                    token_type::CONTROL,
                    token_type::NORMAL,
                    token_type::CONTROL,
                    token_type::USER_DEFINED,
                ],
            )
            .add_f32_array(keys::TOKENIZER_SCORES, vec![0.0, 0.0, -1.5, 0.0, 0.0])
            .add_string_array(keys::TOKENIZER_MERGES, vec!["h e".into(), "he llo".into()])
            .add_u32(keys::TOKENIZER_BOS_TOKEN_ID, 1)
            .add_u32(keys::TOKENIZER_EOS_TOKEN_ID, 3)
            .add_u32(keys::TOKENIZER_UNK_TOKEN_ID, 0)
            .add_u32(keys::TOKENIZER_PAD_TOKEN_ID, 0)
            .add_u32(keys::TOKENIZER_EOT_TOKEN_ID, 3)
            .add_u32(keys::TOKENIZER_EOM_TOKEN_ID, 4)
            .add_bool(keys::TOKENIZER_ADD_BOS, false)
            .add_bool(keys::TOKENIZER_ADD_EOS, true)
            .add_bool(keys::TOKENIZER_ADD_SPACE_PREFIX, false)
            .add_string(keys::TOKENIZER_CHAT_TEMPLATE, "{{ messages }}");

        let content = round_trip_content(builder);
        let tok = content
            .tokenizer_data()
            .expect("tokenizer metadata present");
        assert!(tok.is_usable());
        assert_eq!(tok.model, "gpt2");
        assert_eq!(tok.pre.as_deref(), Some("qwen2"));
        assert_eq!(tok.tokens.len(), 5);
        assert_eq!(tok.scores.len(), 5);
        assert_eq!(tok.merges, vec!["h e", "he llo"]);
        assert_eq!(tok.bos_id, Some(1));
        assert_eq!(tok.eos_id, Some(3));
        assert_eq!(tok.unk_id, Some(0));
        assert_eq!(tok.pad_id, Some(0));
        assert_eq!(tok.eot_id, Some(3));
        assert_eq!(tok.eom_id, Some(4));
        assert_eq!(tok.add_bos, Some(false));
        assert_eq!(tok.add_eos, Some(true));
        assert_eq!(tok.add_space_prefix, Some(false));
        assert_eq!(tok.chat_template.as_deref(), Some("{{ messages }}"));
        // CONTROL (1, 3) and USER_DEFINED (4) are preserved verbatim.
        assert_eq!(tok.special_token_ids(), vec![1, 3, 4]);
    }
}
