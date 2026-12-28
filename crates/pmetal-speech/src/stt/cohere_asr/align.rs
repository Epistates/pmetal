//! Word-level timestamp alignment for Cohere Transcribe 2.0.
//!
//! Pure-Rust port of `CohereAsrV2Processor.align_word_timestamps`
//! (`processing_cohere_asr_v2.py`):
//! - Word splitting via the main tokenizer's normalizer + `Metaspace` (or
//!   token-by-token with byte-fallback reconstruction for Chinese/Japanese)
//! - NFKC + full Unicode case-folding before `alignment_tokenizer` encoding
//! - Exact CTC Viterbi forced alignment (`forced_align` + `merge_tokens`) with
//!   1x / 2x frame-split fallback for fast speech and sliding-window multi-chunk
//!   alignment for long audio
//! - Dynamic programming over 10 ms `word_boundary_head` log-sigmoid scores
//!   (`place_word_boundaries`)

use super::config::CohereProcessorConfig;
use crate::error::{Result, SpeechError};
use crate::stt::WordTiming;
use pmetal_runtime::compat::{Array, Dtype, nn};
use std::collections::BTreeSet;
use tokenizers::decoders::Decode;
use tokenizers::normalizers::NFKC;
use tokenizers::pipeline::{Normalize, normalize_all};
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

/// A word from a transcript that could not be aligned to the audio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnalignedWord {
    /// The word text.
    pub word: String,
    /// 0-based index among all timeable words (those with at least one CTC label).
    pub index: usize,
}

/// Detailed result of aligning a transcript to audio.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignmentResult {
    /// Timed words with `(start, end)` in seconds.
    pub words: Vec<WordTiming>,
    /// Words that could not be aligned (e.g. text running past the audio end).
    pub unaligned_words: Vec<UnalignedWord>,
    /// Diagnostic message if alignment fell back to 80 ms CTC times or truncated.
    pub error: Option<String>,
}

/// One chunk's raw alignment inputs from the encoder and alignment heads.
pub(crate) struct ChunkAlignmentInputs {
    /// Valid mel spectrogram frames for this chunk.
    pub(crate) mel_frames: usize,
    /// `[1, num_enc_frames, vocab_size]` or `[num_enc_frames, vocab_size]` raw logits from `CtcHead`.
    pub(crate) ctc_logits: Array,
    /// Optional `[1, mel_frames, 2]` raw logits from `WordBoundaryHead`.
    pub(crate) boundary_logits: Option<Array>,
}

/// Check if a Unicode scalar is a Chinese character or Japanese kana
/// (matching `_is_chinese_or_japanese_char`).
pub(crate) fn is_chinese_or_japanese_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0x2A700..=0x2B73F).contains(&cp)
        || (0x2B740..=0x2B81F).contains(&cp)
        || (0x2B820..=0x2CEAF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x2F800..=0x2FA1F).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0xFF66..=0xFF9F).contains(&cp)
}

/// Heuristic for auto-detected language (`language = None`): whether most
/// letters of `text` are Chinese characters or Japanese kana.
pub(crate) fn is_chinese_or_japanese_script(text: &str) -> bool {
    let mut total_letters = 0usize;
    let mut cj_letters = 0usize;
    for ch in text.chars() {
        if ch.is_alphabetic() {
            total_letters += 1;
            if is_chinese_or_japanese_char(ch) {
                cj_letters += 1;
            }
        }
    }
    2 * cj_letters > total_letters
}

/// NFKC normalization followed by full Unicode case-folding
/// (`unicodedata.normalize("NFKC", s).casefold()`).
pub(crate) fn nfkc_casefold(s: &str) -> String {
    let nfkc = NFKC
        .normalize(s)
        .unwrap_or(std::borrow::Cow::Borrowed(s));
    let mut out = String::with_capacity(nfkc.len());
    for ch in nfkc.chars() {
        match ch {
            'ß' | 'ẞ' => out.push_str("ss"),
            'ς' => out.push('σ'),
            'µ' => out.push('μ'),
            'ſ' => out.push('s'),
            'ŉ' => out.push_str("\u{02BC}n"),
            'ǅ' => out.push('ǆ'),
            'ǈ' => out.push('ǉ'),
            'ǋ' => out.push('ǌ'),
            'ǲ' => out.push('ǳ'),
            'İ' => out.push_str("i\u{0307}"),
            '\u{0345}' | '\u{1FBE}' => out.push('ι'),
            'ϐ' => out.push('β'),
            'ϑ' => out.push('θ'),
            'ϕ' => out.push('φ'),
            'ϖ' => out.push('π'),
            'ϰ' => out.push('κ'),
            'ϱ' => out.push('ρ'),
            'ϵ' => out.push('ε'),
            'ẛ' => out.push('ṡ'),
            'և' => out.push_str("եւ"),
            'ﬀ' => out.push_str("ff"),
            'ﬁ' => out.push_str("fi"),
            'ﬂ' => out.push_str("fl"),
            'ﬃ' => out.push_str("ffi"),
            'ﬄ' => out.push_str("ffl"),
            'ﬅ' | 'ﬆ' => out.push_str("st"),
            'ﬓ' => out.push_str("մն"),
            'ﬔ' => out.push_str("մե"),
            'ﬕ' => out.push_str("մի"),
            'ﬖ' => out.push_str("վն"),
            'ﬗ' => out.push_str("մխ"),
            _ => {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

fn decode_pieces(tokenizer: &Tokenizer, pieces: &[String]) -> Result<String> {
    match tokenizer.get_decoder() {
        Some(decoder) => decoder
            .decode(pieces.to_vec())
            .map_err(|e| SpeechError::Tokenizer(format!("decoder error: {e}"))),
        None => Ok(pieces.concat()),
    }
}

fn split_metaspace(normalized: &str, replacement: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in normalized.chars() {
        if ch == ' ' || ch == replacement {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            current.push(replacement);
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Split `text` into words (or tokens/characters for Chinese & Japanese),
/// matching `CohereAsrV2Processor._split_words`.
pub(crate) fn split_words(
    tokenizer: &Tokenizer,
    word_start_char: char,
    text: &str,
    no_space: bool,
) -> Result<Vec<String>> {
    if no_space {
        let mut encodings = tokenizer
            .encode(text, &EncodeOptions::no_specials())
            .wait()
            .map_err(|e| SpeechError::Tokenizer(format!("tokenize failed: {e}")))?;
        let enc = encodings
            .pop()
            .ok_or_else(|| SpeechError::Tokenizer("tokenize returned no encoding".into()))?;
        let tokens = tokenizer.decode_tokens(
            enc.ids(),
            &DecodeOptions::default().with_skip_special_tokens(false),
        );
        let mut words = Vec::new();
        let mut byte_pieces = Vec::new();
        for piece in &tokens {
            let word = decode_pieces(tokenizer, std::slice::from_ref(piece))?;
            if word == "\u{FFFD}" {
                byte_pieces.push(piece.clone());
            } else {
                if !byte_pieces.is_empty() {
                    let decoded = decode_pieces(tokenizer, &byte_pieces)?;
                    words.extend(decoded.chars().map(|c| c.to_string()));
                    byte_pieces.clear();
                }
                words.push(word);
            }
        }
        if !byte_pieces.is_empty() {
            let decoded = decode_pieces(tokenizer, &byte_pieces)?;
            words.extend(decoded.chars().map(|c| c.to_string()));
        }
        return Ok(words);
    }

    let normalized = {
        let normalizers = tokenizer.get_normalizers();
        if normalizers.is_empty() {
            text.to_owned()
        } else {
            normalize_all(normalizers, text)
                .map_err(|e| SpeechError::Tokenizer(format!("normalize failed: {e}")))?
                .into_owned()
        }
    };

    let mut words = Vec::new();
    for piece in split_metaspace(&normalized, word_start_char) {
        let decoded = decode_pieces(tokenizer, &[piece])?;
        words.push(decoded);
    }
    Ok(words)
}

/// Map `text` into `(word, ctc_label_ids)` pairs using `alignment_tokenizer`.
pub(crate) fn map_to_ctc_labels(
    main_tokenizer: &Tokenizer,
    align_tokenizer: &Tokenizer,
    word_start_char: char,
    blank_id: usize,
    text: &str,
    no_space: bool,
) -> Result<Vec<(String, Vec<usize>)>> {
    let split = split_words(main_tokenizer, word_start_char, text, no_space)?;
    let mut words = Vec::with_capacity(split.len());
    for word in split {
        let folded = nfkc_casefold(&word);
        let mut encodings = align_tokenizer
            .encode(folded.as_str(), &EncodeOptions::no_specials())
            .wait()
            .map_err(|e| SpeechError::Tokenizer(format!("alignment encode failed: {e}")))?;
        let enc = encodings
            .pop()
            .ok_or_else(|| SpeechError::Tokenizer("alignment encode returned no encoding".into()))?;
        let labels: Vec<usize> = enc
            .ids()
            .iter()
            .map(|&id| id as usize)
            .filter(|&id| id != blank_id)
            .collect();
        words.push((word, labels));
    }
    Ok(words)
}

/// Upper bound on the CTC Viterbi backpointer table (`num_frames * num_states` bytes).
const MAX_ALIGN_CELLS: usize = 64 * 1024 * 1024;

/// CTC Viterbi forced alignment matching `torchaudio.functional.forced_align`.
///
/// `log_probs` is row-major `[num_frames, vocab_size]`.
pub(crate) fn forced_align(
    log_probs: &[f32],
    num_frames: usize,
    vocab_size: usize,
    targets: &[usize],
    blank: usize,
) -> Result<Vec<usize>> {
    if num_frames == 0 {
        return Ok(Vec::new());
    }
    if vocab_size == 0 {
        return Err(SpeechError::Request(
            "forced_align requires vocab_size > 0".into(),
        ));
    }
    if blank >= vocab_size {
        return Err(SpeechError::Request(format!(
            "forced_align blank token {blank} out of bounds for vocab_size {vocab_size}"
        )));
    }
    let expected_lp = num_frames
        .checked_mul(vocab_size)
        .ok_or_else(|| SpeechError::Request("forced_align log_probs dimensions overflow".into()))?;
    if log_probs.len() < expected_lp {
        return Err(SpeechError::Request(format!(
            "forced_align log_probs too short: got {}, need at least {expected_lp}",
            log_probs.len()
        )));
    }
    if targets.is_empty() {
        return Ok(vec![blank; num_frames]);
    }
    for (idx, &t) in targets.iter().enumerate() {
        if t >= vocab_size {
            return Err(SpeechError::Request(format!(
                "forced_align target[{idx}]={t} out of bounds for vocab_size {vocab_size}"
            )));
        }
    }

    let l = targets.len();
    let num_states = l
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| SpeechError::Request("forced_align state count overflow".into()))?;
    let cells = num_frames
        .checked_mul(num_states)
        .ok_or_else(|| SpeechError::Request("forced_align DP table size overflow".into()))?;
    if cells > MAX_ALIGN_CELLS {
        return Err(SpeechError::Request(format!(
            "forced_align DP table ({cells} bytes) exceeds cap ({MAX_ALIGN_CELLS} bytes)"
        )));
    }
    let mut state_tok = Vec::with_capacity(num_states);
    for &t in targets {
        state_tok.push(blank);
        state_tok.push(t);
    }
    state_tok.push(blank);

    let neg_inf = f64::NEG_INFINITY;
    let mut prev = vec![neg_inf; num_states];
    let mut curr = vec![neg_inf; num_states];
    let mut back = vec![0u8; cells];

    prev[0] = f64::from(log_probs[blank]);
    prev[1] = f64::from(log_probs[targets[0]]);

    for t in 1..num_frames {
        let frame = &log_probs[t * vocab_size..(t + 1) * vocab_size];
        let bp_row = &mut back[t * num_states..(t + 1) * num_states];
        curr.fill(neg_inf);
        for s in 0..num_states {
            let mut best_score = prev[s];
            let mut best_step = 0u8;

            if s >= 1 && prev[s - 1] > best_score {
                best_score = prev[s - 1];
                best_step = 1;
            }
            if s >= 2
                && (s % 2 == 1)
                && state_tok[s] != state_tok[s - 2]
                && prev[s - 2] > best_score
            {
                best_score = prev[s - 2];
                best_step = 2;
            }
            curr[s] = best_score + f64::from(frame[state_tok[s]]);
            bp_row[s] = best_step;
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let mut state = if prev[num_states - 1] >= prev[num_states - 2] {
        num_states - 1
    } else {
        num_states - 2
    };

    let mut path = vec![blank; num_frames];
    for t in (0..num_frames).rev() {
        path[t] = state_tok[state];
        let step = back[t * num_states + state] as usize;
        state = state.saturating_sub(step);
    }
    Ok(path)
}

/// Merge consecutive identical non-blank frame labels into `(start, end)` spans,
/// matching `torchaudio.functional.merge_tokens`.
pub(crate) fn merge_tokens(frame_labels: &[usize], blank: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut cur_label: Option<usize> = None;
    let mut cur_start = 0usize;

    for (t, &lbl) in frame_labels.iter().enumerate() {
        if lbl == blank {
            if cur_label.take().is_some() {
                spans.push((cur_start, t));
            }
            continue;
        }
        match cur_label {
            Some(prev) if prev == lbl => {}
            Some(_) => {
                spans.push((cur_start, t));
                cur_label = Some(lbl);
                cur_start = t;
            }
            None => {
                cur_label = Some(lbl);
                cur_start = t;
            }
        }
    }
    if cur_label.is_some() {
        spans.push((cur_start, frame_labels.len()));
    }
    spans
}

/// Exact port of `processing_cohere_asr_v2._place_word_boundaries`.
pub(crate) fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(f64, f64)],
    window: f64,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let num_positions = start_scores.len();
    if num_positions == 0 || end_scores.len() != num_positions {
        return None;
    }

    let unreachable = -1e18_f64;
    let mut prev_start = 0usize;
    let mut prev_values_len = 0usize;
    let mut prev_best: Vec<f64> = Vec::new();
    let mut prev_best_idx: Vec<usize> = Vec::new();
    let mut backpointers: Vec<Option<(usize, Vec<usize>)>> = Vec::with_capacity(2 * anchors.len());
    let mut last_values: Vec<f64> = Vec::new();

    for boundary in 0..(2 * anchors.len()) {
        let anchor = if boundary % 2 == 0 {
            anchors[boundary / 2].0
        } else {
            anchors[boundary / 2].1
        };
        let low_f = (anchor - window).floor().max(0.0);
        let high_f = (anchor + window).ceil().min((num_positions - 1) as f64);
        if low_f > high_f {
            return None;
        }
        let low = low_f as usize;
        let high = high_f as usize;
        let len = high - low + 1;
        let raw_scores = if boundary % 2 == 0 {
            start_scores
        } else {
            end_scores
        };

        let mut values = Vec::with_capacity(len);
        let mut bp_row = if boundary == 0 {
            Vec::new()
        } else {
            Vec::with_capacity(len)
        };
        let mut max_val = f64::NEG_INFINITY;

        for offset in 0..len {
            let pos = low + offset;
            let score = raw_scores[pos] - penalty * ((pos as f64) - anchor).abs();
            let val = if boundary == 0 {
                score
            } else {
                let gap = if boundary % 2 == 1 { min_duration } else { 0 };
                if pos < prev_start + gap {
                    bp_row.push(0);
                    unreachable
                } else {
                    let latest = (pos - gap).min(prev_start + prev_values_len - 1) - prev_start;
                    let best = prev_best[latest];
                    bp_row.push(prev_best_idx[latest]);
                    if best > unreachable / 2.0 {
                        score + best
                    } else {
                        unreachable
                    }
                }
            };
            if val > max_val {
                max_val = val;
            }
            values.push(val);
        }

        if max_val < unreachable / 2.0 {
            return None;
        }

        if boundary == 0 {
            backpointers.push(None);
        } else {
            backpointers.push(Some((prev_start, bp_row)));
        }

        // Running maximum and latest argmax tie-break (`values >= previous_best`).
        prev_best.clear();
        prev_best_idx.clear();
        let mut run_max = f64::NEG_INFINITY;
        let mut run_idx = 0usize;
        for (i, &v) in values.iter().enumerate() {
            if v >= run_max {
                run_max = v;
                run_idx = i;
            }
            prev_best.push(run_max);
            prev_best_idx.push(run_idx);
        }
        prev_start = low;
        prev_values_len = len;
        if boundary + 1 == 2 * anchors.len() {
            last_values = values;
        }
    }

    // First maximum (`np.argmax(previous_values)`).
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, &v) in last_values.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }

    let mut position = prev_start + best_idx;
    let mut path = Vec::with_capacity(2 * anchors.len());
    path.push(position);
    let mut window_start = prev_start;
    for boundary in (1..(2 * anchors.len())).rev() {
        let (start, index) = backpointers[boundary]
            .as_ref()
            .expect("non-zero boundary always has a backpointer");
        position = *start + index[position - window_start];
        window_start = *start;
        path.push(position);
    }
    path.reverse();
    Some(
        (0..anchors.len())
            .map(|w| (path[2 * w], path[2 * w + 1]))
            .collect(),
    )
}

fn unaligned_words_from(words: &[(String, Vec<usize>)], first: usize) -> Vec<UnalignedWord> {
    words
        .iter()
        .filter(|(_, labels)| !labels.is_empty())
        .enumerate()
        .filter(|(idx, _)| *idx >= first)
        .map(|(idx, (word, _))| UnalignedWord {
            word: word.clone(),
            index: idx,
        })
        .collect()
}

fn round_centiseconds(t: f64) -> f64 {
    (t * 100.0).round() / 100.0
}

fn ctc_log_probs_slice(ctc_logits: &Array, num_frames: usize) -> (Vec<f32>, usize) {
    let raw = if ctc_logits.ndim() == 3 {
        ctc_logits.squeeze_axes(&[0])
    } else {
        ctc_logits.clone()
    };
    let vocab_size = raw.dim(1) as usize;
    let sliced = raw.slice(&[0, 0], &[num_frames as i32, vocab_size as i32]);
    let lp = nn::log_softmax(&sliced.as_dtype(Dtype::Float32), -1);
    (lp.as_slice::<f32>().to_vec(), vocab_size)
}

fn boundary_scores_vec(chunks: &[&ChunkAlignmentInputs]) -> Option<Vec<f64>> {
    let mut out = Vec::new();
    for chunk in chunks {
        let logits = chunk.boundary_logits.as_ref()?;
        let raw = if logits.ndim() == 3 {
            logits.squeeze_axes(&[0])
        } else {
            logits.clone()
        };
        let sliced = raw.slice(&[0, 0], &[chunk.mel_frames as i32, 2]);
        let ls = nn::log_sigmoid(&sliced.as_dtype(Dtype::Float32));
        for &v in ls.as_slice::<f32>() {
            out.push(f64::from(v));
        }
    }
    // Append one repeated copy of the last frame so the last word can end at T_mel.
    if out.len() >= 2 {
        let n = out.len();
        out.push(out[n - 2]);
        out.push(out[n - 1]);
    }
    Some(out)
}

fn time_words_in_sequence(
    words: &[(String, Vec<usize>)],
    label_spans: &[(usize, usize)],
    chunks: &[&ChunkAlignmentInputs],
    proc_cfg: &CohereProcessorConfig,
    hop_duration: f64,
) -> (Vec<(String, f64, f64)>, Option<String>) {
    let total_mel_frames: usize = chunks.iter().map(|c| c.mel_frames).sum();
    let mut span_idx = 0usize;
    let mut word_spans: Vec<(&str, usize, usize)> = Vec::new();
    for (word, word_labels) in words {
        if word_labels.is_empty() {
            continue;
        }
        let next_idx = span_idx + word_labels.len();
        if next_idx > label_spans.len() {
            break;
        }
        let first_start = label_spans[span_idx].0;
        let last_end = label_spans[next_idx - 1].1;
        word_spans.push((word.as_str(), first_start, last_end));
        span_idx = next_idx;
    }

    let ctc_timed: Vec<(String, f64, f64)> = word_spans
        .iter()
        .map(|&(word, start, end)| {
            (
                word.to_owned(),
                start as f64 * hop_duration,
                end.min(total_mel_frames) as f64 * hop_duration,
            )
        })
        .collect();

    let Some(scores_flat) = boundary_scores_vec(chunks) else {
        return (ctc_timed, None);
    };
    let num_positions = scores_flat.len() / 2;
    let mut start_scores = Vec::with_capacity(num_positions);
    let mut end_scores = Vec::with_capacity(num_positions);
    for [start_score, end_score] in scores_flat.as_chunks::<2>().0 {
        start_scores.push(*start_score);
        end_scores.push(*end_score);
    }
    let anchors: Vec<(f64, f64)> = word_spans
        .iter()
        .map(|&(_, s, e)| (s as f64, e as f64))
        .collect();

    match place_word_boundaries(
        &start_scores,
        &end_scores,
        &anchors,
        proc_cfg.word_boundary_window_frames as f64,
        proc_cfg.word_boundary_penalty,
        proc_cfg.word_boundary_min_duration_frames,
    ) {
        Some(boundaries) => {
            let timed = word_spans
                .iter()
                .zip(boundaries)
                .map(|(&(word, _, _), (s, e))| {
                    (
                        word.to_owned(),
                        s as f64 * hop_duration,
                        e as f64 * hop_duration,
                    )
                })
                .collect();
            (timed, None)
        }
        None => {
            let msg = format!(
                "Infeasible word boundary placement: {} words in {} spectrogram frames with \
                 `word_boundary_min_duration_frames={}` and `word_boundary_window_frames={}`; \
                 the words keep the word timestamp head's times.",
                word_spans.len(),
                total_mel_frames,
                proc_cfg.word_boundary_min_duration_frames,
                proc_cfg.word_boundary_window_frames,
            );
            (ctc_timed, Some(msg))
        }
    }
}

/// Timed `(word, start_s, end_s)` entries, unaligned words, and optional warning.
pub(crate) type ChunkAlignmentOutput =
    (Vec<(String, f64, f64)>, Vec<UnalignedWord>, Option<String>);

/// Align one transcript `text` against a single chunk's logits.
pub(crate) fn align_single_chunk(
    text: &str,
    language: Option<&str>,
    chunk: &ChunkAlignmentInputs,
    main_tokenizer: &Tokenizer,
    align_tokenizer: &Tokenizer,
    proc_cfg: &CohereProcessorConfig,
    hop_duration: f64,
) -> Result<ChunkAlignmentOutput> {
    let word_start_char = proc_cfg.word_start_token.chars().next().unwrap_or('▁');
    let blank_id = align_tokenizer
        .token_to_id(&proc_cfg.word_start_token)
        .ok_or_else(|| {
            SpeechError::Tokenizer(format!(
                "alignment tokenizer lacks blank token `{}`",
                proc_cfg.word_start_token
            ))
        })? as usize;

    let no_space = matches!(language, Some("ja" | "zh"))
        || (language.is_none() && is_chinese_or_japanese_script(text));
    let words = map_to_ctc_labels(
        main_tokenizer,
        align_tokenizer,
        word_start_char,
        blank_id,
        text,
        no_space,
    )?;
    let labels: Vec<usize> = words
        .iter()
        .flat_map(|(_, ls)| ls.iter().copied())
        .collect();
    if labels.is_empty() {
        return Ok((Vec::new(), Vec::new(), None));
    }

    let sub = proc_cfg.subsampling_factor;
    let num_frames = chunk.mel_frames.div_ceil(sub);
    let repeats = labels.windows(2).filter(|pair| pair[0] == pair[1]).count();
    let Some(split) = [1usize, 2]
        .into_iter()
        .find(|&parts| num_frames * parts >= labels.len() + repeats)
    else {
        let error = format!(
            "{num_frames} frames are too few for {} CTC labels with {repeats} adjacent repeats, \
             even with each frame split in two.",
            labels.len()
        );
        return Ok((Vec::new(), unaligned_words_from(&words, 0), Some(error)));
    };

    let (lp_base, vocab_size) = ctc_log_probs_slice(&chunk.ctc_logits, num_frames);
    let (lp, effective_frames) = if split > 1 {
        let mut doubled = Vec::with_capacity(lp_base.len() * split);
        for frame in lp_base.chunks_exact(vocab_size) {
            for _ in 0..split {
                doubled.extend_from_slice(frame);
            }
        }
        (doubled, num_frames * split)
    } else {
        (lp_base, num_frames)
    };

    let frame_labels = forced_align(&lp, effective_frames, vocab_size, &labels, blank_id)?;
    let step = sub / split;
    let label_spans: Vec<(usize, usize)> = merge_tokens(&frame_labels, blank_id)
        .into_iter()
        .map(|(s, e)| (s * step, e * step))
        .collect();

    let (timed, error) =
        time_words_in_sequence(&words, &label_spans, &[chunk], proc_cfg, hop_duration);
    Ok((timed, Vec::new(), error))
}

/// Align one transcript `text` across multiple audio chunks (arbitrary length),
/// matching `CohereAsrV2Processor._align_text_across_chunks`.
pub(crate) fn align_across_chunks(
    text: &str,
    language: Option<&str>,
    chunks: &[ChunkAlignmentInputs],
    main_tokenizer: &Tokenizer,
    align_tokenizer: &Tokenizer,
    proc_cfg: &CohereProcessorConfig,
    hop_duration: f64,
) -> Result<AlignmentResult> {
    if chunks.is_empty() {
        return Ok(AlignmentResult {
            words: Vec::new(),
            unaligned_words: Vec::new(),
            error: None,
        });
    }
    if chunks.len() == 1 {
        let (timed, unaligned_words, error) = align_single_chunk(
            text,
            language,
            &chunks[0],
            main_tokenizer,
            align_tokenizer,
            proc_cfg,
            hop_duration,
        )?;
        let words = timed
            .into_iter()
            .map(|(word, s, e)| WordTiming {
                word,
                start: round_centiseconds(s),
                end: round_centiseconds(e),
            })
            .collect();
        return Ok(AlignmentResult {
            words,
            unaligned_words,
            error,
        });
    }

    let word_start_char = proc_cfg.word_start_token.chars().next().unwrap_or('▁');
    let blank_id = align_tokenizer
        .token_to_id(&proc_cfg.word_start_token)
        .ok_or_else(|| {
            SpeechError::Tokenizer(format!(
                "alignment tokenizer lacks blank token `{}`",
                proc_cfg.word_start_token
            ))
        })? as usize;

    let no_space = matches!(language, Some("ja" | "zh"))
        || (language.is_none() && is_chinese_or_japanese_script(text));
    let words = map_to_ctc_labels(
        main_tokenizer,
        align_tokenizer,
        word_start_char,
        blank_id,
        text,
        no_space,
    )?;
    let labels: Vec<usize> = words
        .iter()
        .flat_map(|(_, ls)| ls.iter().copied())
        .collect();
    if labels.is_empty() {
        return Ok(AlignmentResult {
            words: Vec::new(),
            unaligned_words: Vec::new(),
            error: None,
        });
    }

    let sub = proc_cfg.subsampling_factor;
    let lengths: Vec<usize> = chunks.iter().map(|c| c.mel_frames).collect();
    let num_frames: Vec<usize> = lengths.iter().map(|&l| l.div_ceil(sub)).collect();

    // Sliding window over chunks (port of `_align_labels_across_chunks`).
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut window_log_probs: Vec<(Vec<f32>, usize)> = Vec::new();
    let mut first_chunk = 0usize;
    let mut first_label = 0usize;

    for cut in 1..=chunks.len() {
        if first_label == labels.len() {
            break;
        }
        let stop = (cut + 2).min(chunks.len());
        let reaches_end = stop == chunks.len();
        let end_label = if reaches_end {
            labels.len()
        } else {
            (first_label + num_frames[first_chunk..stop].iter().sum::<usize>()).min(labels.len())
        };

        for chunk_idx in (first_chunk + window_log_probs.len())..stop {
            window_log_probs.push(ctc_log_probs_slice(
                &chunks[chunk_idx].ctc_logits,
                num_frames[chunk_idx],
            ));
        }

        let piece_labels = &labels[first_label..end_label];
        let piece_repeats = piece_labels
            .windows(2)
            .filter(|pair| pair[0] == pair[1])
            .count();

        let mut class_set = BTreeSet::new();
        for &lbl in piece_labels {
            class_set.insert(lbl);
        }
        class_set.insert(blank_id);
        let classes: Vec<usize> = class_set.into_iter().collect();
        let mut class_to_local = std::collections::HashMap::with_capacity(classes.len());
        for (local, &global) in classes.iter().enumerate() {
            class_to_local.insert(global, local);
        }
        // Place blank as the last local class (matching `piece_labels + [blank_id]` when blank is max,
        // or explicitly track `local_blank = class_to_local[&blank_id]`).
        let local_blank = class_to_local[&blank_id];
        let local_targets: Vec<usize> = piece_labels.iter().map(|l| class_to_local[l]).collect();
        let local_vocab = classes.len();

        let real_frames: usize = window_log_probs
            .iter()
            .zip(first_chunk..stop)
            .map(|(_, ci)| num_frames[ci])
            .sum();
        let free_frames = if !reaches_end || real_frames < piece_labels.len() + piece_repeats {
            piece_labels.len() + piece_repeats
        } else {
            0
        };
        let total_frames = real_frames + free_frames;
        let mut compact_lp = vec![0.0f32; total_frames * local_vocab];
        let mut row_cursor = 0usize;
        for ((lp, vocab_size), ci) in window_log_probs.iter().zip(first_chunk..stop) {
            let nf = num_frames[ci];
            for t in 0..nf {
                let src = &lp[t * vocab_size..(t + 1) * vocab_size];
                let dst = &mut compact_lp[row_cursor * local_vocab..(row_cursor + 1) * local_vocab];
                for (li, &gi) in classes.iter().enumerate() {
                    dst[li] = src[gi];
                }
                row_cursor += 1;
            }
        }

        let local_frame_labels = forced_align(
            &compact_lp,
            total_frames,
            local_vocab,
            &local_targets,
            local_blank,
        )?;
        let frame_labels: Vec<usize> = local_frame_labels
            .into_iter()
            .map(|li| classes[li])
            .collect();

        let end: usize = num_frames[first_chunk..cut].iter().sum();
        if cut < chunks.len()
            && !(frame_labels[end - 1] == blank_id && frame_labels[end] == blank_id)
        {
            continue;
        }
        let offset: usize = num_frames[..first_chunk].iter().sum();
        let kept = merge_tokens(&frame_labels[..end], blank_id);
        for (s, e) in &kept {
            spans.push((s + offset, e + offset));
        }
        window_log_probs.drain(..(cut - first_chunk));
        first_chunk = cut;
        first_label += kept.len();
    }

    // Keep words whose labels all fell within `spans`.
    let mut kept_words = Vec::new();
    let mut kept_labels = 0usize;
    for (word, word_labels) in &words {
        if kept_labels + word_labels.len() > spans.len() {
            break;
        }
        kept_words.push((word.clone(), word_labels.clone()));
        kept_labels += word_labels.len();
    }
    let kept_timeable = kept_words.iter().filter(|(_, ls)| !ls.is_empty()).count();
    let unaligned = unaligned_words_from(&words, kept_timeable);

    // Map encoder-frame spans to concatenated spectrogram-frame spans.
    let mut chunk_starts = Vec::with_capacity(lengths.len() + 1);
    let mut running = 0usize;
    chunk_starts.push(running);
    for &l in &lengths {
        running += l;
        chunk_starts.push(running);
    }
    let mut frame_starts = Vec::new();
    let mut chunk_ends = Vec::new();
    for (i, &count) in num_frames.iter().enumerate() {
        let start = chunk_starts[i];
        let end = chunk_starts[i + 1];
        for f in 0..count {
            frame_starts.push(start + f * sub);
            chunk_ends.push(end);
        }
    }
    let label_spans: Vec<(usize, usize)> = spans[..kept_labels]
        .iter()
        .map(|&(s, e)| {
            (
                frame_starts[s],
                (frame_starts[e - 1] + sub).min(chunk_ends[e - 1]),
            )
        })
        .collect();

    let chunk_refs: Vec<&ChunkAlignmentInputs> = chunks.iter().collect();
    let (timed, mut error) = time_words_in_sequence(
        &kept_words,
        &label_spans,
        &chunk_refs,
        proc_cfg,
        hop_duration,
    );
    if !unaligned.is_empty() {
        let leftover = format!(
            "The last {} words of the text could not be aligned; it may not match the audio.",
            unaligned.len()
        );
        error = Some(match error {
            Some(prev) => format!("{leftover} {prev}"),
            None => leftover,
        });
    }
    let words_out = timed
        .into_iter()
        .map(|(word, s, e)| WordTiming {
            word,
            start: round_centiseconds(s),
            end: round_centiseconds(e),
        })
        .collect();

    Ok(AlignmentResult {
        words: words_out,
        unaligned_words: unaligned,
        error,
    })
}

/// Format timed chunk words into final `WordTiming`s with chunk offsets rounded
/// to 2 decimal places (`round(offset + t, 2)`).
pub(crate) fn shift_chunk_words(timed: Vec<(String, f64, f64)>, offset_s: f64) -> Vec<WordTiming> {
    timed
        .into_iter()
        .map(|(word, start, end)| WordTiming {
            word,
            start: round_centiseconds(offset_s + start),
            end: round_centiseconds(offset_s + end),
        })
        .collect()
}
