//! Prompt serialization, YAML metadata planning, ABC score parsing, and DiT condition formatting.
//!
//! Mirrors `acemusic/lm/contract.py`, `acemusic/lm/conditions.py`, `acemusic/lm/stages.py`,
//! and `acemusic/options.py` byte for byte.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

static STAR_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\[\s*\*\s*\]$").expect("regex"));
static LYRIC_TAG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+$").expect("regex"));
static FIELD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^([a-z_]+):(.*)$").expect("regex"));
static DUR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^(duration:\s*).*$").expect("regex"));
static ABC_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^K:[^\n]*\n").expect("regex"));
static ABC_EXCLUDED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?m)^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*"#).expect("regex")
});
static ABC_BAR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\|(?:\||\]|:)?|:\|").expect("regex"));
static ABC_NOTE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Ga-gzZ]").expect("regex"));
static ABC_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$").expect("regex")
});
static ABC_METRE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^M:\s*(\d+)/(\d+)\s*$").expect("regex"));
static ABC_TEMPO_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$").expect("regex")
});
static BRACKET_TAG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[[^\]]*\]").expect("regex"));

use crate::error::{MusicError, Result};

pub(crate) fn encode_ids(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let mut tokens = Vec::new();
    tokenizer
        .encode_into(
            text,
            &tokenizers::EncodeOptions::no_specials()
                .without_padding()
                .without_truncation(),
            &mut tokens,
        )
        .map_err(|e| MusicError::Tokenizer(e.to_string()))?;
    Ok(tokens.into_iter().map(u32::from).collect())
}

/// Maximum Unicode scalar count in the formatted user message.
pub(crate) const MAX_PROMPT_CHARS: usize = 4096;

/// System prompt for the ACE-Music LM.
pub const SYSTEM_PROMPT: &str =
    "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n";

/// Music semantic token rate in Hz (`25` frames/s).
pub const MUSIC_TOKEN_RATE_HZ: usize = 25;

/// Number of contiguous music semantic tokens (`<|00000|>` .. `<|32767|>`).
pub const MUSIC_TOKEN_VOCAB: usize = 32_768;

/// Minimum automatic song duration in seconds (`30`).
pub const MIN_AUTOMATIC_DURATION_SECONDS: f64 = 30.0;

/// Maximum song duration in seconds (`600`).
pub const MAX_DURATION_SECONDS: f64 = 600.0;

/// Maximum music token count (`15_000`).
pub const MAX_CODE_NEW_TOKENS: usize = 600 * MUSIC_TOKEN_RATE_HZ;

/// Seed stride between CoT planning retry attempts.
pub const COT_RETRY_SEED_STRIDE: u64 = 1_000_003;

/// Task instruction line inside the DiT caption prompt.
pub const MUSIC_TOKEN_TASK_INSTRUCTION: &str =
    "Generate audio semantic tokens based on the given conditions:";

/// Plan fields in the canonical order the LM was trained to emit.
pub const PLAN_FIELDS: &[&str] = &[
    "bpm",
    "caption",
    "duration",
    "keyscale",
    "language",
    "timesignature",
];

const BIDI_AND_BOM_STRIP: &[char] = &[
    '\u{feff}', '\u{200b}', '\u{200c}', '\u{200d}', '\u{200e}', '\u{200f}', '\u{061c}', '\u{202a}',
    '\u{202b}', '\u{202c}', '\u{202d}', '\u{202e}', '\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}',
];

fn strip_line_marks(line: &str) -> &str {
    line.trim().trim_matches(BIDI_AND_BOM_STRIP).trim()
}

/// Whether `lyrics` represents an instrumental track (empty, whitespace, `[*]`, or `[Section]` tags only).
pub fn is_instrumental_lyric(lyrics: &str) -> bool {
    if strip_line_marks(lyrics).is_empty() {
        return true;
    }
    for line in lyrics.lines() {
        let stripped = strip_line_marks(line);
        if stripped.is_empty() || STAR_RE.is_match(stripped) || LYRIC_TAG_RE.is_match(stripped) {
            continue;
        }
        return false;
    }
    true
}

/// Format the user message body (`# Caption ... # Lyric ...`), truncated to 4096 chars.
pub fn prepare_user_prompt(caption: &str, lyrics: &str) -> Result<String> {
    let caption = caption.trim_start_matches('\u{feff}').trim();
    if caption.is_empty() {
        return Err(MusicError::InvalidRequest(
            "LM caption cannot be empty".into(),
        ));
    }
    let normalized = lyrics
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    let normalized = normalized
        .lines()
        .map(str::trim)
        .collect::<Vec<_>>()
        .join("\n");
    let lyric_body = if is_instrumental_lyric(&normalized) {
        "[Instrumental]".to_string()
    } else {
        normalized
    };
    let full = format!("# Caption\n{caption}\n\n# Lyric\n{lyric_body}\n");
    Ok(full.chars().take(MAX_PROMPT_CHARS).collect())
}

/// Wrap `user_prompt` in the Qwen3.5 ChatML prompt without an empty `<think>` block.
pub fn build_chat_prompt(user_prompt: &str, use_abc: bool) -> String {
    let sys = SYSTEM_PROMPT.trim_end();
    let abc_flag = if use_abc { "true" } else { "false" };
    format!(
        "<|im_start|>system\n{sys}<|im_end|>\n\
         <|im_start|>user\n{user_prompt}\n\n# Reference\nnone\nuse_abc: {abc_flag}<|im_end|>\n\
         <|im_start|>assistant\n"
    )
}

/// Token ID boundaries validated from the LM tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusicTokenizerContract {
    /// First music token ID (`<|00000|>`).
    pub first_music_id: i32,
    /// Last music token ID (`<|32767|>`).
    pub last_music_id: i32,
    /// `<|endoftext|>` token ID (text vocabulary upper bound for the ABC stage).
    pub endoftext_id: i32,
    /// `<|im_end|>` token ID.
    pub im_end_id: i32,
    /// `</think>` token ID.
    pub think_end_id: i32,
}

impl MusicTokenizerContract {
    /// Validate that the tokenizer exposes the contiguous 32,768 music tokens and stage delimiters.
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Result<Self> {
        let lookup = |tok: &str| -> Result<i32> {
            tokenizer
                .token_to_id(tok)
                .map(|id| id as i32)
                .ok_or_else(|| MusicError::Tokenizer(format!("tokenizer missing `{tok}`")))
        };

        let first = lookup("<|00000|>")?;
        let last = lookup("<|32767|>")?;
        if (last - first + 1) as usize != MUSIC_TOKEN_VOCAB {
            return Err(MusicError::Tokenizer(format!(
                "music-token range is not {MUSIC_TOKEN_VOCAB} contiguous IDs: first={first} last={last}"
            )));
        }
        for raw in [0usize, 1, 17, 1024, 32767] {
            let tok = format!("<|{raw:05}|>");
            let id = lookup(&tok)?;
            if id != first + raw as i32 {
                return Err(MusicError::Tokenizer(format!(
                    "music token {tok} is not contiguous: expected {}, got {id}",
                    first + raw as i32
                )));
            }
        }
        let endoftext_id = lookup("<|endoftext|>")?;
        let im_end_id = lookup("<|im_end|>")?;
        let think_end_id = lookup("</think>")?;
        let enc = encode_ids(tokenizer, "</think>")?;
        if enc != [think_end_id as u32] {
            return Err(MusicError::Tokenizer(format!(
                "</think> did not encode to single special token {think_end_id}: {:?}",
                enc
            )));
        }

        Ok(Self {
            first_music_id: first,
            last_music_id: last,
            endoftext_id,
            im_end_id,
            think_end_id,
        })
    }

    /// Music stage stop token IDs (`<|endoftext|>`, `<|im_end|>`).
    pub fn music_stop_ids(&self) -> Vec<i32> {
        if self.endoftext_id == self.im_end_id {
            vec![self.endoftext_id]
        } else {
            vec![self.endoftext_id, self.im_end_id]
        }
    }

    /// All allowed token IDs during the `music` stage (sorted ascending).
    pub fn music_stage_allowed_ids(&self) -> Vec<i32> {
        let mut ids: Vec<i32> = (self.first_music_id..=self.last_music_id).collect();
        for stop in self.music_stop_ids() {
            if !ids.contains(&stop) {
                ids.push(stop);
            }
        }
        ids.sort_unstable();
        ids
    }

    /// Convert committed target token IDs into raw `0..32768` music codes.
    pub fn raw_music_tokens_from_ids(&self, token_ids: &[i32]) -> Vec<i32> {
        token_ids
            .iter()
            .copied()
            .filter(|&id| id >= self.first_music_id && id <= self.last_music_id)
            .map(|id| id - self.first_music_id)
            .collect()
    }
}

/// Parsed YAML metadata emitted by the LM during the `plan` stage.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct PlanMetadata {
    /// Descriptive caption generated or refined by the planner.
    pub caption: Option<String>,
    /// Tempo in beats per minute.
    pub bpm: Option<f64>,
    /// Musical key and mode (e.g. `"C major"`).
    pub keyscale: Option<String>,
    /// Time signature numerator (e.g. `"4"`).
    pub timesignature: Option<String>,
    /// Song duration in seconds.
    pub duration: Option<f64>,
    /// Vocal language ISO code or `"unknown"`.
    pub language: Option<String>,
}

fn usable_caption(val: Option<&serde_json::Value>) -> Option<String> {
    let s = val?.as_str()?.trim();
    if s.is_empty() || matches!(s.to_ascii_lowercase().as_str(), "n/a" | "none" | "null") {
        None
    } else {
        Some(s.to_string())
    }
}

fn value_to_string(val: &serde_json::Value) -> Option<String> {
    match val {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed == "N/A" {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn value_to_f64(val: &serde_json::Value) -> Option<f64> {
    match val {
        serde_json::Value::Number(n) => n.as_f64().filter(|v| v.is_finite()),
        serde_json::Value::String(s) => s.trim().parse::<f64>().ok().filter(|v| v.is_finite()),
        _ => None,
    }
}

/// Extract the `<think>...</think>` prefix and whether the closing tag was reached.
pub fn extract_cot(text: &str) -> (&str, bool) {
    if let Some(pos) = text.find("</think>") {
        (&text[..pos + "</think>".len()], true)
    } else {
        (text, false)
    }
}

/// Parse the YAML block inside `<think>...</think>`.
pub fn parse_cot_metadata(cot_text: &str) -> Result<PlanMetadata> {
    let body = cot_text
        .replace("<think>", "")
        .replace("</think>", "")
        .trim()
        .to_string();
    let val: serde_json::Value = serde_saphyr::from_str(&body)
        .map_err(|e| MusicError::Protocol(format!("CoT is not valid YAML: {e}")))?;
    let map = val
        .as_object()
        .ok_or_else(|| MusicError::Protocol("CoT YAML must be a mapping".into()))?;
    Ok(PlanMetadata {
        caption: usable_caption(map.get("caption")),
        bpm: map.get("bpm").and_then(value_to_f64),
        keyscale: map.get("keyscale").and_then(value_to_string),
        timesignature: map.get("timesignature").and_then(value_to_string),
        duration: map.get("duration").and_then(value_to_f64),
        language: map.get("language").and_then(value_to_string),
    })
}

/// Compute the exact token ceiling for `duration_seconds` at 25 Hz.
pub fn code_generation_budget(duration_seconds: f64, configured_max: usize) -> Result<usize> {
    if !duration_seconds.is_finite()
        || duration_seconds <= 0.0
        || duration_seconds > MAX_DURATION_SECONDS
    {
        return Err(MusicError::Protocol(format!(
            "duration_seconds must be finite and in (0, {MAX_DURATION_SECONDS}], got {duration_seconds}"
        )));
    }
    let budget = (duration_seconds * MUSIC_TOKEN_RATE_HZ as f64).floor() as usize;
    if budget < 2 {
        return Err(MusicError::Protocol(
            "duration_seconds must allow at least one music-token pair".into(),
        ));
    }
    if budget > configured_max {
        return Err(MusicError::Protocol(format!(
            "duration requires {budget} tokens, exceeds configured_max={configured_max}"
        )));
    }
    Ok(budget)
}

/// Resolve the automatic music token budget and clamped duration (`[30s, ceiling]`).
pub fn automatic_code_generation_budget(
    meta: &PlanMetadata,
    configured_max: usize,
) -> Result<(usize, f64)> {
    let duration = meta
        .duration
        .ok_or_else(|| MusicError::Protocol("CoT duration must be a finite number".into()))?;
    if !duration.is_finite() {
        return Err(MusicError::Protocol(
            "CoT duration must be a finite number".into(),
        ));
    }
    let ceiling = MAX_DURATION_SECONDS.min(configured_max as f64 / MUSIC_TOKEN_RATE_HZ as f64);
    let resolved = duration.min(ceiling).max(MIN_AUTOMATIC_DURATION_SECONDS);
    let budget = code_generation_budget(ceiling, configured_max)?;
    Ok((budget, resolved))
}

/// Check if a written plan departs from any user-given field (`bpm`, `keyscale`, `timesignature`, `duration`).
/// If so, returns the cut prefix with the first mismatching/missing field overwritten so the LM continues from it.
pub fn given_plan_prefix(text: &str, given: &BTreeMap<&'static str, String>) -> Option<String> {
    let fields: Vec<(usize, String, String)> = FIELD_RE
        .captures_iter(text)
        .filter_map(|cap| {
            let m = cap.get(0)?;
            Some((
                m.start(),
                cap.get(1)?.as_str().to_string(),
                cap.get(2)?.as_str().trim().to_string(),
            ))
        })
        .collect();

    for &key in PLAN_FIELDS {
        let Some(expected) = given.get(key) else {
            continue;
        };
        if let Some((_, _, written)) = fields.iter().find(|(_, k, _)| k == key) {
            if written == expected {
                continue;
            }
            let cut = fields
                .iter()
                .find(|(_, k, _)| k == key)
                .map(|(pos, _, _)| *pos)
                .unwrap_or(0);
            return Some(format!("{}{key}: {expected}\n", &text[..cut]));
        } else {
            let key_idx = PLAN_FIELDS.iter().position(|&k| k == key)?;
            let later = fields
                .iter()
                .filter(|(_, k, _)| {
                    PLAN_FIELDS
                        .iter()
                        .position(|&p| p == k)
                        .is_some_and(|idx| idx > key_idx)
                })
                .map(|(pos, _, _)| *pos)
                .min();
            let cut = later.unwrap_or_else(|| text.find("</think>").unwrap_or(text.len()));
            return Some(format!("{}{key}: {expected}\n", &text[..cut]));
        }
    }
    None
}

/// Rewrite the `duration:` value inside a `<think>...</think>` YAML block.
pub fn replace_cot_duration(cot_text: &str, duration_seconds: f64) -> Result<String> {
    code_generation_budget(duration_seconds, MAX_CODE_NEW_TOKENS)?;
    let val = format!("{}", duration_seconds);
    if DUR_RE.is_match(cot_text) {
        Ok(DUR_RE
            .replace(cot_text, format!("${{1}}{val}"))
            .into_owned())
    } else if let Some(end) = cot_text.find("</think>") {
        let prefix = cot_text[..end].trim_end();
        Ok(format!("{prefix}\nduration: {val}\n{}", &cot_text[end..]))
    } else {
        Ok(format!("{cot_text}\nduration: {val}\n"))
    }
}

/// Recover an incomplete ABC score through its last complete barline after `K:`.
pub fn completed_abc_prefix(text: &str) -> String {
    let Some(header) = ABC_HEADER_RE.find(text) else {
        return String::new();
    };
    let body = &text[header.end()..];
    let notation =
        ABC_EXCLUDED_RE.replace_all(body, |caps: &regex::Captures<'_>| " ".repeat(caps[0].len()));
    let Some(last_bar) = ABC_BAR_RE.find_iter(&notation).last() else {
        return String::new();
    };
    if !ABC_NOTE_RE.is_match(&notation[..last_bar.end()]) {
        return String::new();
    }
    text[..header.end() + last_bar.end()].to_string()
}

/// Extract key, time signature, and BPM headers from an ABC score (for cover mode).
pub fn score_metas(abc: &str) -> PlanMetadata {
    let mut meta = PlanMetadata::default();
    if let Some(cap) = ABC_KEY_RE.captures(abc) {
        let mode = match cap.get(3).map(|m| m.as_str()) {
            Some("m" | "min" | "minor") => "minor",
            _ => "major",
        };
        let acc = cap.get(2).map_or("", |m| m.as_str()).replace('b', "♭");
        meta.keyscale = Some(format!("{}{} {mode}", &cap[1], acc));
    }
    if let Some(cap) = ABC_METRE_RE.captures(abc) {
        meta.timesignature = Some(cap[1].to_string());
    }
    if let Some(cap) = ABC_TEMPO_RE.captures(abc)
        && let (Ok(num), Ok(den), Ok(q)) = (
            cap[1].parse::<f64>(),
            cap[2].parse::<f64>(),
            cap[3].parse::<f64>(),
        )
        && den > 0.0
    {
        let bpm = q * 4.0 * num / den;
        meta.bpm = Some((bpm * 10.0).round() / 10.0);
    }
    meta
}

/// Text conditions passed from the LM to the DiT text encoders.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DitCondition {
    /// Caption describing the song.
    pub caption: String,
    /// Normalized lyrics (`"[Instrumental]"` when no sung words).
    pub lyrics: String,
    /// Target duration in seconds.
    pub duration_seconds: f64,
    /// Optional BPM.
    pub bpm: Option<f64>,
    /// Optional time signature numerator.
    pub timesignature: Option<String>,
    /// Optional musical key/scale.
    pub keyscale: Option<String>,
    /// Vocal language code (e.g. `"en"`, `"zh"`, `"ja"`, or `"zxx"` for instrumental).
    pub vocal_language: Option<String>,
}

fn meta_text(val: Option<&str>) -> &str {
    match val.map(str::trim) {
        None | Some("" | "-1" | "None" | "none" | "null" | "N/A") => "N/A",
        Some(v) => v,
    }
}

/// Determine the DiT language string: `"zxx"` for instrumental, else the planned code,
/// falling back to script heuristics (`zh`, `ja`, `ko`, `ru`, `ar`, `he`, `el`, `hi`, or `"en"`).
pub fn dit_language(planned: Option<&str>, lyrics: &str) -> String {
    let words = BRACKET_TAG_RE.replace_all(lyrics, " ");
    let trimmed = words.trim();
    if trimmed.is_empty() {
        return "zxx".to_string();
    }
    if let Some(first) = planned.and_then(|s| s.split(',').next()).map(str::trim)
        && !first.is_empty()
        && !matches!(
            first,
            "unknown" | "und" | "zxx" | "None" | "none" | "null" | "N/A"
        )
    {
        return first.to_string();
    }
    // Lightweight Unicode-script fallback for lyrics without a planned language code.
    let mut cjk = 0usize;
    let mut kana = 0usize;
    let mut hangul = 0usize;
    let mut cyrillic = 0usize;
    for ch in trimmed.chars() {
        match ch {
            '\u{3040}'..='\u{30ff}' => kana += 1,
            '\u{ac00}'..='\u{d7af}' | '\u{1100}'..='\u{11ff}' => hangul += 1,
            '\u{4e00}'..='\u{9fff}' => cjk += 1,
            '\u{0400}'..='\u{04ff}' => cyrillic += 1,
            _ => {}
        }
    }
    if kana > 0 {
        "ja".to_string()
    } else if hangul > 0 {
        "ko".to_string()
    } else if cjk > 0 {
        "zh".to_string()
    } else if cyrillic > 0 {
        "ru".to_string()
    } else {
        "en".to_string()
    }
}

/// Format `(prompt_text, lyric_text)` for the DiT `prompt_encoder` and `lyrics_encoder`.
pub fn format_condition(condition: &DitCondition) -> (String, String) {
    let ts_raw = meta_text(condition.timesignature.as_deref()).replace("time signature", "");
    let ts = meta_text(Some(&ts_raw)).to_string();
    let bpm_str = condition.bpm.filter(|v| v.is_finite()).map(|v| {
        if (v - v.round()).abs() < 1e-6 {
            format!("{}", v.round() as i64)
        } else {
            format!("{v}")
        }
    });
    let metadata = format!(
        "- bpm: {}\n- timesignature: {ts}\n- keyscale: {}\n- duration: {} seconds\n",
        meta_text(bpm_str.as_deref()),
        meta_text(condition.keyscale.as_deref()),
        condition.duration_seconds.ceil() as i64
    );
    let prompt_text = format!(
        "# Instruction\n{MUSIC_TOKEN_TASK_INSTRUCTION}\n\n# Caption\n{}\n\n# Metas\n{metadata}<|endoftext|>\n",
        condition.caption
    );
    let lang = dit_language(condition.vocal_language.as_deref(), &condition.lyrics);
    let lyric_text = format!(
        "# Languages\n{lang}\n\n# Lyric\n{}<|endoftext|>\n",
        condition.lyrics
    );
    (prompt_text, lyric_text)
}

/// Seed for CoT planning retry `attempt` (`0..5`).
pub fn cot_retry_seed(seed: u64, attempt: usize) -> u64 {
    seed.wrapping_add((attempt as u64).wrapping_mul(COT_RETRY_SEED_STRIDE))
}
