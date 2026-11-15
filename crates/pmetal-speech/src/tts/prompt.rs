//! The talker's prompt: the instruction, the role, the codec tags and
//! speaker, and the text to say.
//!
//! The talker reads two tracks summed position by position: text (projected
//! text embeddings) and codec (control-token embeddings). With the whole text
//! in the prompt, as CustomVoice and VoiceDesign models are used by default,
//! the prompt is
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
//! plus the text track's padding. With the text given a token a frame
//! ([`TextInput::Interleaved`], a Base model's default), the prompt ends at
//! the text's first token instead (`t1 + codec bos`), and each generated
//! frame adds the next text token (`t2 .. tn eos`, then padding).
//!
//! The speaker slot holds a named speaker's codec embedding (CustomVoice), a
//! cloned voice's speaker vector as it is (Base), or nothing (VoiceDesign).
//!
//! A voice cloned with its recording's transcript reads the recording too, in
//! place of the text part: the transcript's tokens then the text's then the
//! text end, over the codec start then the recording's frames, aligned as the
//! text input says. Whole in the prompt, the text block (over codec padding)
//! comes before the frames (over text padding); a token a frame, the two
//! tracks are summed position by position from the start, and whichever text
//! outlasts the frames is read a token a frame after them.

use super::config::{Dialect, Qwen3TtsConfig};
use super::model::Talker;
use crate::error::{Result, SpeechError};
use pmetal_runtime::compat::{Array, ops};

/// Tokens of `<|im_start|>assistant\n` that open the turn.
const ROLE_TOKENS: usize = 3;
/// Tokens of `<|im_end|>\n<|im_start|>assistant\n` that close it.
const TAIL_TOKENS: usize = 5;

/// How the text reaches the talker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextInput {
    /// The whole text in the prompt: CustomVoice's and VoiceDesign's default.
    Prompt,
    /// One text token with each generated frame: a Base model's default.
    Interleaved,
}

/// Who speaks: what the prompt's speaker slot holds.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SpeakerSlot<'a> {
    /// No speaker: the instruction describes the voice (VoiceDesign).
    Empty,
    /// A named speaker (case-insensitive).
    Named(&'a str),
    /// A speaker vector `[hidden]`, as the speaker encoder made it.
    Vector(&'a Array),
}

/// What to say, by whom, how.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PromptParts<'a> {
    /// `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`,
    /// tokenized whole.
    pub(crate) turn_ids: &'a [u32],
    /// `<|im_start|>user\n{delivery}<|im_end|>\n`, tokenized, if any.
    pub(crate) instruct_ids: Option<&'a [u32]>,
    /// Who speaks.
    pub(crate) speaker: SpeakerSlot<'a>,
    /// A language name, or `auto`.
    pub(crate) language: &'a str,
    /// How the text reaches the talker.
    pub(crate) text_input: TextInput,
    /// A cloned voice's recording, read in the prompt.
    pub(crate) reference: Option<Reference<'a>>,
}

/// A recording of the voice to clone, as the talker reads it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reference<'a> {
    /// The transcript's tokens.
    pub(crate) text_ids: &'a [u32],
    /// The recording's codes, `[frames][groups]`.
    pub(crate) codes: &'a [Vec<u32>],
}

/// The prompt's embeddings `[1, n, hidden]`, the text the talker reads a
/// token a frame after it (`[1, m, hidden]`, if any), and the text track's
/// padding `[1, 1, hidden]`, added to every generated frame after that.
pub(crate) struct Prompt {
    pub(crate) embeds: Array,
    pub(crate) trailing: Option<Array>,
    pub(crate) text_pad: Array,
}

impl Prompt {
    /// The text track of generated frame `step` (0 for the first frame
    /// after the prompt): the next trailing text token, then padding.
    pub(crate) fn text_track(&self, step: usize) -> Array {
        match &self.trailing {
            Some(trailing) if (step as i32) < trailing.dim(1) => {
                let i = step as i32;
                trailing.slice(&[0, i, 0], &[1, i + 1, trailing.dim(2)])
            }
            _ => self.text_pad.clone(),
        }
    }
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
        && let SpeakerSlot::Named(speaker) = parts.speaker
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
    if text.is_empty() {
        return Err(SpeechError::Request("there is no text to speak".into()));
    }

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
    // The speaker slot sits between the language tags and the closing pad.
    let opening = tags.len();
    let codec = match parts.speaker {
        SpeakerSlot::Empty => {
            tags.push(t.codec_pad_id);
            talker.embed_codec(&tags)
        }
        SpeakerSlot::Named(speaker) => {
            tags.push(speaker_token(config, speaker)?);
            tags.push(t.codec_pad_id);
            talker.embed_codec(&tags)
        }
        SpeakerSlot::Vector(vector) => {
            tags.push(t.codec_pad_id);
            let embedded = talker.embed_codec(&tags);
            let width = embedded.dim(2);
            let vector = vector.as_dtype(embedded.dtype()).reshape(&[1, 1, width]);
            let head = embedded.slice(&[0, 0, 0], &[1, opening as i32, width]);
            let tail = embedded.slice(&[0, opening as i32, 0], &[1, opening as i32 + 1, width]);
            ops::concatenate_axis(&[&head, &vector, &tail], 1)
        }
    };
    // The text track under the tags: padding, then the text start.
    let mut text_track: Vec<&Array> = vec![&text_pad; codec.dim(1) as usize - 1];
    text_track.push(&text_bos);
    let tags = codec.add(&ops::concatenate_axis(&text_track, 1));

    let mut pieces = Vec::with_capacity(5);
    if let Some(instruct) = parts.instruct_ids {
        pieces.push(talker.embed_text(instruct));
    }
    pieces.push(talker.embed_text(&ids[..ROLE_TOKENS]));
    pieces.push(tags);
    let codec_bos = talker.embed_codec(&[t.codec_bos_id]);
    if let Some(reference) = parts.reference {
        // The transcript's then the text's tokens, and the text end; the
        // codec start then the recording's frames.
        let ids: Vec<u32> = reference.text_ids.iter().chain(text).copied().collect();
        let text_track = ops::concatenate_axis(&[&talker.embed_text(&ids), &text_eos], 1);
        let codec_track =
            ops::concatenate_axis(&[&codec_bos, &talker.embed_frames(reference.codes)?], 1);
        let (text_len, codec_len) = (text_track.dim(1), codec_track.dim(1));
        let width = text_track.dim(2);
        let trailing = match parts.text_input {
            TextInput::Prompt => {
                let pads = vec![t.codec_pad_id; text_len as usize];
                pieces.push(text_track.add(&talker.embed_codec(&pads)));
                pieces.push(codec_track.add(&text_pad));
                None
            }
            TextInput::Interleaved if text_len > codec_len => {
                let head = text_track.slice(&[0, 0, 0], &[1, codec_len, width]);
                pieces.push(head.add(&codec_track));
                Some(text_track.slice(&[0, codec_len, 0], &[1, text_len, width]))
            }
            TextInput::Interleaved => {
                let mut padded = vec![&text_track];
                padded.extend(std::iter::repeat_n(
                    &text_pad,
                    (codec_len - text_len) as usize,
                ));
                pieces.push(ops::concatenate_axis(&padded, 1).add(&codec_track));
                None
            }
        };
        return Ok(Prompt {
            embeds: ops::concatenate_owned_axis(&pieces, 1),
            trailing,
            text_pad,
        });
    }
    let trailing = match parts.text_input {
        TextInput::Prompt => {
            let text_track = ops::concatenate_axis(&[&talker.embed_text(text), &text_eos], 1);
            let pads = vec![t.codec_pad_id; text.len() + 1];
            pieces.push(text_track.add(&talker.embed_codec(&pads)));
            pieces.push(text_pad.add(&codec_bos));
            None
        }
        TextInput::Interleaved => {
            pieces.push(talker.embed_text(&text[..1]).add(&codec_bos));
            Some(ops::concatenate_axis(
                &[&talker.embed_text(&text[1..]), &text_eos],
                1,
            ))
        }
    };
    Ok(Prompt {
        embeds: ops::concatenate_owned_axis(&pieces, 1),
        trailing,
        text_pad,
    })
}
