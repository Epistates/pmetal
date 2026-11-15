//! The talker's prompt: the instruction, the role, the codec tags and
//! speaker, and the text to say.
//!
//! The talker reads two tracks summed position by position: text (projected
//! text embeddings) and codec (control-token embeddings). With the whole text
//! known in advance, as the CustomVoice model is used, the prompt is
//!
//! ```text
//! [instruction]  <|im_start|>user\n{delivery}<|im_end|>\n   text only, if given
//! role           <|im_start|>assistant\n                    text only
//! tags           pad.. bos   +  think/nothink, think_bos, [language], think_eos, [speaker], pad
//! text           t1..tn eos  +  pad..pad
//! start          pad         +  codec bos
//! ```
//!
//! and every generated frame after it is the sum of its codebooks' embeddings
//! plus the text track's padding.

use super::config::{Dialect, Qwen3TtsConfig};
use super::model::Talker;
use crate::error::{Result, SpeechError};
use pmetal_runtime::compat::{Array, ops};

/// Tokens of `<|im_start|>assistant\n` that open the turn.
const ROLE_TOKENS: usize = 3;
/// Tokens of `<|im_end|>\n<|im_start|>assistant\n` that close it.
const TAIL_TOKENS: usize = 5;

/// What to say, by whom, how.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PromptParts<'a> {
    /// `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`,
    /// tokenized whole.
    pub(crate) turn_ids: &'a [u32],
    /// `<|im_start|>user\n{delivery}<|im_end|>\n`, tokenized, if any.
    pub(crate) instruct_ids: Option<&'a [u32]>,
    /// A named speaker (case-insensitive).
    pub(crate) speaker: Option<&'a str>,
    /// A language name, or `auto`.
    pub(crate) language: &'a str,
}

/// The prompt's embeddings `[1, n, hidden]` and the text track's padding
/// `[1, 1, hidden]`, added to every generated frame.
pub(crate) struct Prompt {
    pub(crate) embeds: Array,
    pub(crate) text_pad: Array,
}

/// The codec token of the language tag, or `None` for no tag (`auto`).
fn language_tag(config: &Qwen3TtsConfig, parts: &PromptParts<'_>) -> Result<Option<u32>> {
    let t = &config.talker_config;
    let language = parts.language.to_lowercase();
    let mut tag = if language == "auto" {
        None
    } else {
        Some(*t.codec_language_id.get(&language).ok_or_else(|| {
            SpeechError::Request(format!(
                "language `{}` is not supported; this model speaks {}",
                parts.language,
                config.languages().collect::<Vec<_>>().join(", ")
            ))
        })?)
    };
    // A dialect speaker speaks its dialect unless another language is asked for.
    if matches!(language.as_str(), "chinese" | "auto")
        && let Some(speaker) = parts.speaker
        && let Some(Dialect::Named(dialect)) = t.spk_is_dialect.get(&speaker.to_lowercase())
    {
        tag = t.codec_language_id.get(dialect).copied();
    }
    Ok(tag)
}

fn speaker_token(config: &Qwen3TtsConfig, speaker: &str) -> Result<u32> {
    config
        .talker_config
        .spk_id
        .get(&speaker.to_lowercase())
        .copied()
        .ok_or_else(|| {
            SpeechError::Request(format!(
                "speaker `{speaker}` is not one of this model's: {}",
                config.speakers().collect::<Vec<_>>().join(", ")
            ))
        })
}

/// Build the prompt for `parts`.
pub(crate) fn build(
    talker: &Talker,
    config: &Qwen3TtsConfig,
    parts: &PromptParts<'_>,
) -> Result<Prompt> {
    let t = &config.talker_config;
    let ids = parts.turn_ids;
    if ids.len() < ROLE_TOKENS + TAIL_TOKENS || ids[0] != config.im_start_token_id {
        return Err(SpeechError::Request(
            "the turn must be `<|im_start|>assistant\\n{text}<|im_end|>\\n<|im_start|>assistant\\n`"
                .into(),
        ));
    }
    let text = &ids[ROLE_TOKENS..ids.len() - TAIL_TOKENS];

    let specials = talker.embed_text(&[
        config.tts_bos_token_id,
        config.tts_eos_token_id,
        config.tts_pad_token_id,
    ]);
    let pick = |i: i32| specials.slice(&[0, i, 0], &[1, i + 1, specials.dim(2)]);
    let (text_bos, text_eos, text_pad) = (pick(0), pick(1), pick(2));

    let mut tags = match language_tag(config, parts)? {
        None => vec![
            t.codec_nothink_id,
            t.codec_think_bos_id,
            t.codec_think_eos_id,
        ],
        Some(language) => vec![
            t.codec_think_id,
            t.codec_think_bos_id,
            language,
            t.codec_think_eos_id,
        ],
    };
    if let Some(speaker) = parts.speaker {
        tags.push(speaker_token(config, speaker)?);
    }
    tags.push(t.codec_pad_id);
    // The codec track under the tags: text padding, then the text start.
    let mut text_track: Vec<&Array> = vec![&text_pad; tags.len() - 1];
    text_track.push(&text_bos);
    let tags = talker
        .embed_codec(&tags)
        .add(&ops::concatenate_axis(&text_track, 1));

    let mut pieces = Vec::with_capacity(5);
    if let Some(instruct) = parts.instruct_ids {
        pieces.push(talker.embed_text(instruct));
    }
    pieces.push(talker.embed_text(&ids[..ROLE_TOKENS]));
    pieces.push(tags);
    let text_track = ops::concatenate_axis(&[&talker.embed_text(text), &text_eos], 1);
    let pads = vec![t.codec_pad_id; text.len() + 1];
    pieces.push(text_track.add(&talker.embed_codec(&pads)));
    pieces.push(text_pad.add(&talker.embed_codec(&[t.codec_bos_id])));
    Ok(Prompt {
        embeds: ops::concatenate_owned_axis(&pieces, 1),
        text_pad,
    })
}
