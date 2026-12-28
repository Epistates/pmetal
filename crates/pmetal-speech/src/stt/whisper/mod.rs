//! Whisper ASR frontend, 30-second windowing, and autoregressive decoder.

pub mod config;
pub mod model;

pub use config::WhisperConfig;
pub use model::WhisperModel;

use std::path::Path;

use pmetal_data::Tokenizer;
use pmetal_models::loader::load_weights;
use pmetal_runtime::compat::{Array, Dtype, nn, ops, random};

use super::WordTiming;
use super::features::{LogMel, SAMPLE_RATE};
use super::qwen3_asr::{TranscribeOptions, Transcription};
use crate::error::{Result, SpeechError};

const CHUNK_SECONDS: usize = 30;
const CHUNK_SAMPLES: usize = (SAMPLE_RATE as usize) * CHUNK_SECONDS;
const CHUNK_MEL_FRAMES: i32 = 3000;
const TEMPERATURE_FALLBACK: [f32; 6] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
const COMPRESSION_RATIO_THRESHOLD: f32 = 2.4;
const LOGPROB_THRESHOLD: f32 = -1.0;

/// Estimate text repetitiveness via a lightweight LZ77-style byte compression
/// ratio (matching OpenAI Whisper's `compression_ratio` heuristic without
/// requiring an external deflate crate).
pub fn compression_ratio(text: &str) -> f32 {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return 1.0;
    }
    let mut i = 0usize;
    let mut compressed_bytes = 0usize;
    let window = 256usize;
    while i < bytes.len() {
        let start = i.saturating_sub(window);
        let mut best_len = 0usize;
        let max_len = (bytes.len() - i).min(255);
        for j in start..i {
            let mut len = 0usize;
            while len < max_len && bytes[j + len] == bytes[i + len] {
                len += 1;
            }
            if len > best_len {
                best_len = len;
            }
        }
        if best_len >= 3 {
            // Backreference token costs ~2 bytes (offset, length).
            compressed_bytes += 2;
            i += best_len;
        } else {
            compressed_bytes += 1;
            i += 1;
        }
    }
    bytes.len() as f32 / (compressed_bytes.max(1) as f32)
}

/// Build a `[vocab_size]` Float32 additive mask on GPU (`0.0` allowed,
/// `-inf` suppressed).
fn build_suppress_mask(vocab_size: usize, suppress_tokens: &[u32]) -> Array {
    let mut mask = vec![0.0f32; vocab_size];
    for &id in suppress_tokens {
        if let Some(slot) = mask.get_mut(id as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
    Array::from_f32_slice(&mask, &[vocab_size as i32])
}

/// Select the next token ID `[1, 1]` (`Int32`) and its scalar log-probability
/// completely on GPU using `suppress_mask`.
fn select_next_token_gpu(
    logits_last: &Array,
    suppress_mask: &Array,
    temperature: f32,
    rng_key: Option<&Array>,
) -> (Array, Array) {
    let masked = logits_last.add(suppress_mask);
    let log_probs = nn::log_softmax(&masked, -1);
    let chosen_1d = if temperature <= 1e-6 {
        ops::argmax_axis(&masked, -1)
    } else {
        let u = random::uniform_keyed(masked.shape(), Dtype::Float32, rng_key);
        let u = ops::clip(
            &u,
            Some(&Array::from_f32(1e-6)),
            Some(&Array::from_f32(1.0 - 1e-6)),
        );
        let gumbel = ops::negative(&ops::log(&ops::negative(&ops::log(&u))));
        let scaled = masked.divide(&Array::from_f32(temperature)).add(&gumbel);
        ops::argmax_axis(&scaled, -1)
    };
    let next_id_arr = chosen_1d.as_dtype(Dtype::Int32).reshape(&[1, 1]);
    let step_lp = log_probs
        .take_axis(&chosen_1d.as_dtype(Dtype::Int32).reshape(&[1]), 0)
        .reshape(&[]);
    (next_id_arr, step_lp)
}

/// Output of decoding one 30 s window with optional cross-attention capture.
struct ChunkDecodeOutput {
    tokens: Vec<u32>,
    avg_logprob: f32,
    /// Per-generated-token cross-attention rows `[tokens.len()][enc_frames]`.
    cross_attn_rows: Vec<Vec<f32>>,
}

/// Strategy used to produce word-level timestamps from Whisper decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignmentMethod {
    /// Monotonic DTW alignment over decoder-to-encoder cross-attention weights.
    CrossAttentionDtw,
    /// Timestamps derived directly from Whisper `<|t.tt|>` timestamp tokens.
    TimestampTokens,
    /// Uniform distribution across the chunk duration when no alignment signal is available.
    UniformChunkFallback,
}

/// Compute a monotonic DTW alignment path over a `[num_tokens][num_frames]`
/// non-negative cross-attention weight matrix.
///
/// Maximizes accumulated attention along a monotonic path from `(0, 0)` to
/// `(num_tokens - 1, num_frames - 1)` using diagonal, down, or right moves.
pub fn dtw_monotonic_alignment(weights: &[Vec<f32>]) -> Vec<(usize, usize)> {
    let rows = weights.len();
    if rows == 0 {
        return Vec::new();
    }
    let cols = weights.iter().map(Vec::len).min().unwrap_or(0);
    if cols == 0 {
        return Vec::new();
    }
    let inf = f32::INFINITY;
    let mut dp = vec![vec![inf; cols]; rows];
    let mut back = vec![vec![(0usize, 0usize); cols]; rows];

    for i in 0..rows {
        for j in 0..cols {
            let cost = -weights[i][j].max(0.0);
            if i == 0 && j == 0 {
                dp[0][0] = cost;
                continue;
            }
            let mut best_prev = inf;
            let mut best_coord = (0, 0);
            if i > 0 && j > 0 && dp[i - 1][j - 1] < best_prev {
                best_prev = dp[i - 1][j - 1];
                best_coord = (i - 1, j - 1);
            }
            if i > 0 && dp[i - 1][j] < best_prev {
                best_prev = dp[i - 1][j];
                best_coord = (i - 1, j);
            }
            if j > 0 && dp[i][j - 1] < best_prev {
                best_prev = dp[i][j - 1];
                best_coord = (i, j - 1);
            }
            dp[i][j] = best_prev + cost;
            back[i][j] = best_coord;
        }
    }

    let mut path = Vec::with_capacity(rows + cols);
    let (mut i, mut j) = (rows - 1, cols - 1);
    loop {
        path.push((i, j));
        if i == 0 && j == 0 {
            break;
        }
        let prev = back[i][j];
        i = prev.0;
        j = prev.1;
    }
    path.reverse();
    path
}

/// Map words to timestamps using DTW over cross-attention weights
/// `[num_words][num_frames]`, falling back cleanly when weights are absent.
pub fn align_words_with_cross_attention(
    words: &[&str],
    cross_attn_weights: Option<&[Vec<f32>]>,
    chunk_start_sec: f64,
    chunk_dur_sec: f64,
    frame_dur_sec: f64,
) -> (Vec<WordTiming>, AlignmentMethod) {
    if words.is_empty() {
        return (Vec::new(), AlignmentMethod::UniformChunkFallback);
    }
    if let Some(weights) = cross_attn_weights
        && weights.len() == words.len()
        && weights.iter().all(|row| !row.is_empty())
    {
        let path = dtw_monotonic_alignment(weights);
        if !path.is_empty() {
            let mut spans: Vec<(usize, usize)> = vec![(usize::MAX, 0); words.len()];
            for (wi, fi) in path {
                spans[wi].0 = spans[wi].0.min(fi);
                spans[wi].1 = spans[wi].1.max(fi);
            }
            let mut timings = Vec::with_capacity(words.len());
            for (wi, &word) in words.iter().enumerate() {
                let (f_start, f_end) = spans[wi];
                let start = chunk_start_sec + (f_start as f64) * frame_dur_sec;
                let end = chunk_start_sec + ((f_end + 1) as f64) * frame_dur_sec;
                timings.push(WordTiming {
                    word: word.to_string(),
                    start,
                    end: end.max(start + frame_dur_sec),
                });
            }
            return (timings, AlignmentMethod::CrossAttentionDtw);
        }
    }

    let step = chunk_dur_sec / (words.len() as f64);
    let timings = words
        .iter()
        .enumerate()
        .map(|(wi, &word)| WordTiming {
            word: word.to_string(),
            start: chunk_start_sec + (wi as f64) * step,
            end: chunk_start_sec + ((wi + 1) as f64) * step,
        })
        .collect();
    (timings, AlignmentMethod::UniformChunkFallback)
}

/// Loaded Whisper ASR pipeline (`config.json` + safetensors + `tokenizer.json`).
pub struct WhisperAsr {
    model: WhisperModel,
    log_mel: LogMel,
    tokenizer: Option<Tokenizer>,
}

impl std::fmt::Debug for WhisperAsr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperAsr")
            .field("d_model", &self.model.config.d_model)
            .field("num_mel_bins", &self.model.config.num_mel_bins)
            .field("has_tokenizer", &self.tokenizer.is_some())
            .finish()
    }
}

impl WhisperAsr {
    /// Load a Whisper release from `dir` using `Dtype::Bfloat16`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_dir_as(dir, Dtype::Bfloat16)
    }

    /// Load a Whisper release from `dir` in `dtype`.
    pub fn from_dir_as(dir: &Path, dtype: Dtype) -> Result<Self> {
        let cfg_raw = std::fs::read_to_string(dir.join("config.json"))?;
        let cfg: WhisperConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| SpeechError::Config(format!("invalid Whisper config.json: {e}")))?;
        let tensors = load_weights(dir).map_err(|e| SpeechError::Load(e.to_string()))?;
        let model = WhisperModel::from_tensors(cfg.clone(), tensors, dtype)?;
        let log_mel = LogMel::new(cfg.num_mel_bins as i32)?;

        let tok_path = dir.join("tokenizer.json");
        let tokenizer = if tok_path.is_file() {
            Some(
                Tokenizer::from_file(&tok_path)
                    .map_err(|e| SpeechError::Tokenizer(format!("{}: {e}", tok_path.display())))?,
            )
        } else {
            None
        };
        Ok(Self {
            model,
            log_mel,
            tokenizer,
        })
    }

    /// Construct directly from a pre-loaded [`WhisperModel`] (useful in unit tests).
    pub fn from_model(model: WhisperModel, tokenizer: Option<Tokenizer>) -> Result<Self> {
        let log_mel = LogMel::new(model.config.num_mel_bins as i32)?;
        Ok(Self {
            model,
            log_mel,
            tokenizer,
        })
    }

    fn special_token_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.as_ref()?.inner().token_to_id(token)
    }

    fn build_prompt_tokens(&self, options: &TranscribeOptions, with_timestamps: bool) -> Vec<i32> {
        let mut prefix = vec![self.model.config.decoder_start_token_id as i32];
        if let Some(ref lang) = options.language {
            let code = lang.trim().to_ascii_lowercase();
            let lang_tok = format!("<|{code}|>");
            if let Some(id) = self.special_token_id(&lang_tok) {
                prefix.push(id as i32);
            }
        }
        if let Some(id) = self.special_token_id("<|transcribe|>") {
            prefix.push(id as i32);
        }
        if !with_timestamps && let Some(id) = self.special_token_id("<|notimestamps|>") {
            prefix.push(id as i32);
        }
        prefix
    }

    fn decode_chunk_once(
        &self,
        enc_hidden: &Array,
        suppress_mask: &Array,
        options: &TranscribeOptions,
        with_timestamps: bool,
        temperature: f32,
        seed: u64,
    ) -> Result<ChunkDecodeOutput> {
        let mut cache = self.model.init_cache(enc_hidden);
        let prompt = self.build_prompt_tokens(options, with_timestamps);
        let prompt_len = prompt.len();
        let vocab_size = self.model.config.vocab_size as i32;
        let prompt_arr = Array::from_slice(&prompt, &[1, prompt_len as i32]);
        let (logits, _) = self
            .model
            .decode_step_with_attn(&prompt_arr, &mut cache, false)?;

        let max_gen = self
            .model
            .config
            .max_target_positions
            .saturating_sub(prompt_len);
        let eos = self.model.config.eos_token_id;
        let mut generated = Vec::new();
        let mut cross_attn_rows: Vec<Vec<f32>> = Vec::new();
        let mut logprob_sum = 0.0f64;

        if max_gen == 0 {
            return Ok(ChunkDecodeOutput {
                tokens: generated,
                avg_logprob: 0.0,
                cross_attn_rows,
            });
        }

        // Prime first GPU-side token selection with `async_eval` pipelining so
        // the next forward pass overlaps reading the previous 4-byte token id.
        let step_logits = |l: &Array| {
            let last_idx = l.dim(1) - 1;
            ops::slice_axis(l, 1, last_idx, last_idx + 1)
                .reshape(&[vocab_size])
                .as_dtype(Dtype::Float32)
        };
        let key0 = (temperature > 1e-6).then(|| random::key(seed));
        let (mut pending_id, mut pending_lp) = select_next_token_gpu(
            &step_logits(&logits),
            suppress_mask,
            temperature,
            key0.as_ref(),
        );
        ops::async_eval([&pending_id, &pending_lp]);

        for step in 0..max_gen {
            // Queue the next step on GPU before synchronizing on `pending_id`.
            let next_bundle = if step + 1 < max_gen {
                let (next_logits, next_attn) =
                    self.model
                        .decode_step_with_attn(&pending_id, &mut cache, with_timestamps)?;
                let key =
                    (temperature > 1e-6).then(|| random::key(seed.wrapping_add(step as u64 + 1)));
                let (nid, nlp) = select_next_token_gpu(
                    &step_logits(&next_logits),
                    suppress_mask,
                    temperature,
                    key.as_ref(),
                );
                if let Some(ref a) = next_attn {
                    ops::async_eval([&nid, &nlp, a]);
                } else {
                    ops::async_eval([&nid, &nlp]);
                }
                Some((nid, nlp, next_attn))
            } else {
                None
            };

            pending_id.eval();
            pending_lp.eval();
            pmetal_runtime::check_unobserved_error()
                .map_err(pmetal_runtime::compat::Exception::from)?;
            let best_id = pending_id.item::<i32>().max(0) as u32;
            let lp = pending_lp.item::<f32>();

            if best_id == eos {
                break;
            }
            generated.push(best_id);
            logprob_sum += f64::from(lp);

            let Some((nid, nlp, next_attn)) = next_bundle else {
                break;
            };
            if let Some(attn) = next_attn {
                // `attn` is `[1, 1, enc_frames]` layer- & head-averaged cross-attention.
                attn.eval();
                cross_attn_rows.push(attn.as_slice::<f32>().to_vec());
            }
            pending_id = nid;
            pending_lp = nlp;
        }

        let avg_logprob = if generated.is_empty() {
            0.0
        } else {
            (logprob_sum / generated.len() as f64) as f32
        };
        // Note: `cross_attn_rows` captures attention for steps 1..N (when step 0
        // follows prompt). Pad row 0 with a uniform row if shorter so token/row
        // counts stay aligned.
        if with_timestamps && !generated.is_empty() && !cross_attn_rows.is_empty() {
            let cols = cross_attn_rows[0].len();
            while cross_attn_rows.len() < generated.len() {
                cross_attn_rows.insert(0, vec![1.0 / (cols.max(1) as f32); cols]);
            }
        }
        Ok(ChunkDecodeOutput {
            tokens: generated,
            avg_logprob,
            cross_attn_rows,
        })
    }

    fn decode_chunk_with_fallback(
        &self,
        chunk_samples: &[f32],
        options: &TranscribeOptions,
        with_timestamps: bool,
        chunk_seed: u64,
    ) -> Result<ChunkDecodeOutput> {
        let mut padded = chunk_samples.to_vec();
        if padded.len() < CHUNK_SAMPLES {
            padded.resize(CHUNK_SAMPLES, 0.0);
        }
        let wave = Array::from_f32_slice(&padded[..CHUNK_SAMPLES], &[CHUNK_SAMPLES as i32]);
        let mel = self.log_mel.features(&wave)?;
        let mel = if mel.dim(1) > CHUNK_MEL_FRAMES {
            ops::slice_axis(&mel, 1, 0, CHUNK_MEL_FRAMES)
        } else {
            mel
        };
        let mel_bct = mel.reshape(&[1, self.model.config.num_mel_bins as i32, mel.dim(1)]);
        let enc_hidden = self.model.encode_mel(&mel_bct);
        enc_hidden.eval();

        let suppress_mask = build_suppress_mask(
            self.model.config.vocab_size,
            &self.model.config.suppress_tokens,
        );
        let timestamp_begin = self.special_token_id("<|0.00|>");

        let mut best: Option<(f32, ChunkDecodeOutput)> = None;
        for (attempt, &temp) in TEMPERATURE_FALLBACK.iter().enumerate() {
            let out = self.decode_chunk_once(
                &enc_hidden,
                &suppress_mask,
                options,
                with_timestamps,
                temp,
                chunk_seed.wrapping_add((attempt as u64) * 1009),
            )?;
            let text_tokens: Vec<u32> = out
                .tokens
                .iter()
                .copied()
                .filter(|&id| timestamp_begin.is_none_or(|tb| id < tb))
                .collect();
            let text = self
                .tokenizer
                .as_ref()
                .and_then(|tok| tok.decode(&text_tokens).ok())
                .unwrap_or_default();
            let ratio = compression_ratio(&text);
            let ok = ratio <= COMPRESSION_RATIO_THRESHOLD && out.avg_logprob >= LOGPROB_THRESHOLD;
            let score = if ratio <= COMPRESSION_RATIO_THRESHOLD {
                out.avg_logprob
            } else {
                out.avg_logprob - (ratio - COMPRESSION_RATIO_THRESHOLD)
            };
            if best.as_ref().is_none_or(|(b, _)| score > *b) {
                best = Some((score, out));
            }
            if ok {
                break;
            }
        }
        Ok(best.map(|(_, o)| o).unwrap_or(ChunkDecodeOutput {
            tokens: Vec::new(),
            avg_logprob: 0.0,
            cross_attn_rows: Vec::new(),
        }))
    }

    /// Transcribe mono 16 kHz audio.
    pub fn transcribe(
        &mut self,
        audio: &[f32],
        options: &TranscribeOptions,
    ) -> Result<Transcription> {
        let (tr, _, _) = self.transcribe_inner(audio, options, false)?;
        Ok(tr)
    }

    /// Transcribe mono 16 kHz audio and estimate word-level timestamps using Whisper's chunk & token spans.
    pub fn transcribe_timed(
        &mut self,
        audio: &[f32],
        options: &TranscribeOptions,
    ) -> Result<(Transcription, Vec<WordTiming>)> {
        let (tr, words, _) = self.transcribe_inner(audio, options, true)?;
        Ok((tr, words))
    }

    /// Transcribe mono 16 kHz audio and report which alignment strategy produced the word timings.
    pub fn transcribe_timed_with_method(
        &mut self,
        audio: &[f32],
        options: &TranscribeOptions,
    ) -> Result<(Transcription, Vec<WordTiming>, AlignmentMethod)> {
        self.transcribe_inner(audio, options, true)
    }

    fn transcribe_inner(
        &mut self,
        audio: &[f32],
        options: &TranscribeOptions,
        with_timestamps: bool,
    ) -> Result<(Transcription, Vec<WordTiming>, AlignmentMethod)> {
        if audio.is_empty() {
            return Ok((
                Transcription {
                    language: options.language.clone(),
                    text: String::new(),
                },
                Vec::new(),
                AlignmentMethod::UniformChunkFallback,
            ));
        }

        let mut all_text = Vec::new();
        let mut all_words = Vec::new();
        let mut method_used = AlignmentMethod::UniformChunkFallback;
        let timestamp_begin = self.special_token_id("<|0.00|>");

        let mut seek_sample = 0usize;
        let mut chunk_idx = 0usize;
        while seek_sample < audio.len() {
            let chunk_end = (seek_sample + CHUNK_SAMPLES).min(audio.len());
            let chunk = &audio[seek_sample..chunk_end];
            let chunk_start = seek_sample as f64 / f64::from(SAMPLE_RATE);
            let chunk_dur = chunk.len() as f64 / f64::from(SAMPLE_RATE);
            let decoded_chunk =
                self.decode_chunk_with_fallback(chunk, options, with_timestamps, chunk_idx as u64)?;
            let token_ids = decoded_chunk.tokens;

            let text_token_positions: Vec<(usize, u32)> = token_ids
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, id)| timestamp_begin.is_none_or(|tb| id < tb))
                .collect();
            let text_tokens: Vec<u32> = text_token_positions.iter().map(|&(_, id)| id).collect();
            let piece = if let Some(ref tok) = self.tokenizer {
                tok.decode(&text_tokens)
                    .map_err(|e| SpeechError::Tokenizer(e.to_string()))?
            } else {
                String::new()
            };
            let trimmed = piece.trim().to_string();
            if !trimmed.is_empty() {
                if with_timestamps {
                    let mut span_words = Vec::new();
                    if let (Some(tb), Some(tok)) = (timestamp_begin, self.tokenizer.as_ref()) {
                        let mut cur_start: Option<f64> = None;
                        let mut span_tokens: Vec<u32> = Vec::new();
                        for &id in &token_ids {
                            if id >= tb {
                                let t = (id - tb) as f64 * 0.02;
                                match (cur_start, span_tokens.is_empty()) {
                                    (Some(st), false) if t >= st => {
                                        let seg_text = tok
                                            .decode(&span_tokens)
                                            .map_err(|e| SpeechError::Tokenizer(e.to_string()))?;
                                        let words: Vec<&str> =
                                            seg_text.split_whitespace().collect();
                                        let n = words.len().max(1);
                                        let step = (t - st).max(0.02) / (n as f64);
                                        for (wi, word) in words.into_iter().enumerate() {
                                            span_words.push(WordTiming {
                                                word: word.to_string(),
                                                start: chunk_start + st + (wi as f64) * step,
                                                end: chunk_start + st + ((wi + 1) as f64) * step,
                                            });
                                        }
                                        span_tokens.clear();
                                        cur_start = Some(t);
                                    }
                                    _ => {
                                        cur_start = Some(t);
                                        span_tokens.clear();
                                    }
                                }
                            } else {
                                span_tokens.push(id);
                            }
                        }
                    }
                    if !span_words.is_empty() {
                        method_used = AlignmentMethod::TimestampTokens;
                        all_words.extend(span_words);
                    } else {
                        let words: Vec<&str> = trimmed.split_whitespace().collect();
                        let word_attn = if !decoded_chunk.cross_attn_rows.is_empty()
                            && !words.is_empty()
                            && !text_token_positions.is_empty()
                        {
                            // Pool captured token cross-attention rows proportionally across words.
                            let enc_frames = decoded_chunk.cross_attn_rows[0].len();
                            let valid_frames =
                                ((chunk_dur / 0.02).ceil() as usize).clamp(1, enc_frames.max(1));
                            let mut rows = Vec::with_capacity(words.len());
                            let n_toks = text_token_positions.len();
                            let n_words = words.len();
                            for wi in 0..n_words {
                                let lo = (wi * n_toks) / n_words;
                                let hi = (((wi + 1) * n_toks) / n_words).max(lo + 1).min(n_toks);
                                let mut avg = vec![0.0f32; valid_frames];
                                let mut count = 0.0f32;
                                for &(pos, _) in &text_token_positions[lo..hi] {
                                    if let Some(row) = decoded_chunk.cross_attn_rows.get(pos) {
                                        for (k, slot) in avg.iter_mut().enumerate() {
                                            *slot += row.get(k).copied().unwrap_or(0.0);
                                        }
                                        count += 1.0;
                                    }
                                }
                                if count > 0.0 {
                                    for slot in &mut avg {
                                        *slot /= count;
                                    }
                                }
                                rows.push(avg);
                            }
                            Some(rows)
                        } else {
                            None
                        };
                        let (aligned_words, aligned_method) = align_words_with_cross_attention(
                            &words,
                            word_attn.as_deref(),
                            chunk_start,
                            chunk_dur,
                            0.02,
                        );
                        if method_used == AlignmentMethod::UniformChunkFallback {
                            method_used = aligned_method;
                        }
                        all_words.extend(aligned_words);
                    }
                }
                all_text.push(trimmed);
            }

            // Timestamp-seek advancement: advance to the last decoded timestamp
            // within this chunk when it moves strictly forward; otherwise consume
            // the full chunk window.
            let mut advance = chunk.len();
            if with_timestamps && let Some(tb) = timestamp_begin {
                let last_ts = token_ids
                    .iter()
                    .rev()
                    .copied()
                    .find(|&id| id >= tb)
                    .map(|id| (id - tb) as f64 * 0.02);
                if let Some(ts_sec) = last_ts {
                    let ts_samples = (ts_sec * f64::from(SAMPLE_RATE)).round() as usize;
                    if ts_samples > 0 && ts_samples < chunk.len() {
                        advance = ts_samples;
                    }
                }
            }
            seek_sample += advance.max(1);
            chunk_idx += 1;
        }

        Ok((
            Transcription {
                language: options.language.clone(),
                text: all_text.join(" "),
            },
            all_words,
            method_used,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn tiny_whisper_encoder_and_decoder_step_produce_expected_shapes() {
        let cfg = WhisperConfig {
            vocab_size: 32,
            num_mel_bins: 16,
            d_model: 8,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 16,
            decoder_layers: 1,
            decoder_attention_heads: 2,
            decoder_ffn_dim: 16,
            max_source_positions: 32,
            max_target_positions: 16,
            decoder_start_token_id: 1,
            eos_token_id: 2,
            suppress_tokens: Vec::new(),
        };
        let d = cfg.d_model as i32;
        let ff = cfg.encoder_ffn_dim as i32;
        let v = cfg.vocab_size as i32;
        let mut t = HashMap::new();
        t.insert(
            "model.encoder.conv1.weight".into(),
            Array::ones(&[d, cfg.num_mel_bins as i32, 3], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv1.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv2.weight".into(),
            Array::ones(&[d, d, 3], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layer_norm.weight".into(),
            Array::ones(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layer_norm.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.embed_tokens.weight".into(),
            Array::ones(&[v, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.embed_positions.weight".into(),
            Array::zeros(
                &[cfg.max_target_positions as i32, d],
                Dtype::Float32.as_i32(),
            ),
        );
        t.insert(
            "model.decoder.layer_norm.weight".into(),
            Array::ones(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layer_norm.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );

        let add_ln = |t: &mut HashMap<String, Array>, k: &str| {
            t.insert(
                format!("{k}.weight"),
                Array::ones(&[d], Dtype::Float32.as_i32()),
            );
            t.insert(
                format!("{k}.bias"),
                Array::zeros(&[d], Dtype::Float32.as_i32()),
            );
        };
        let add_attn = |t: &mut HashMap<String, Array>, k: &str| {
            for p in ["q_proj", "v_proj", "out_proj"] {
                t.insert(
                    format!("{k}.{p}.weight"),
                    Array::ones(&[d, d], Dtype::Float32.as_i32()),
                );
                t.insert(
                    format!("{k}.{p}.bias"),
                    Array::zeros(&[d], Dtype::Float32.as_i32()),
                );
            }
            t.insert(
                format!("{k}.k_proj.weight"),
                Array::ones(&[d, d], Dtype::Float32.as_i32()),
            );
        };

        add_ln(&mut t, "model.encoder.layers.0.self_attn_layer_norm");
        add_attn(&mut t, "model.encoder.layers.0.self_attn");
        add_ln(&mut t, "model.encoder.layers.0.final_layer_norm");
        t.insert(
            "model.encoder.layers.0.fc1.weight".into(),
            Array::ones(&[ff, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc1.bias".into(),
            Array::zeros(&[ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc2.weight".into(),
            Array::ones(&[d, ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );

        add_ln(&mut t, "model.decoder.layers.0.self_attn_layer_norm");
        add_attn(&mut t, "model.decoder.layers.0.self_attn");
        add_ln(&mut t, "model.decoder.layers.0.encoder_attn_layer_norm");
        add_attn(&mut t, "model.decoder.layers.0.encoder_attn");
        add_ln(&mut t, "model.decoder.layers.0.final_layer_norm");
        t.insert(
            "model.decoder.layers.0.fc1.weight".into(),
            Array::ones(&[ff, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc1.bias".into(),
            Array::zeros(&[ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc2.weight".into(),
            Array::ones(&[d, ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );

        let model = WhisperModel::from_tensors(cfg, t, Dtype::Float32).unwrap();
        let mel = Array::zeros(&[1, 16, 20], Dtype::Float32.as_i32());
        let enc = model.encode_mel(&mel);
        enc.eval();
        assert_eq!(enc.shape(), &[1, 10, 8]);

        let mut cache = model.init_cache(&enc);
        let logits = model
            .decode_step(&Array::from_slice(&[1i32, 3], &[1, 2]), &mut cache)
            .unwrap();
        logits.eval();
        assert_eq!(logits.shape(), &[1, 2, 32]);
    }

    #[test]
    fn dtw_monotonic_alignment_tracks_diagonal_attention_peaks() {
        let weights = vec![
            vec![0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
            vec![0.05, 0.1, 0.85, 0.2, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.1, 0.3, 0.9],
        ];
        let words = ["hello", "world", "today"];
        let (timings, method) =
            align_words_with_cross_attention(&words, Some(&weights), 10.0, 0.12, 0.02);
        assert_eq!(method, AlignmentMethod::CrossAttentionDtw);
        assert_eq!(timings.len(), 3);
        assert!(timings[0].start < timings[1].start);
        assert!(timings[1].start < timings[2].start);
        assert!(timings[0].start >= 10.0);
        assert!(timings[2].end <= 10.12 + 1e-6);

        let (fb, fb_method) = align_words_with_cross_attention(&words, None, 0.0, 3.0, 0.02);
        assert_eq!(fb_method, AlignmentMethod::UniformChunkFallback);
        assert_eq!(fb.len(), 3);
        assert!((fb[0].end - 1.0).abs() < 1e-6);
    }

    #[test]
    fn gpu_suppression_mask_and_compression_ratio_work() {
        let logits = Array::from_f32_slice(&[1.0, 10.0, 5.0, 2.0], &[4]);
        let mask = build_suppress_mask(4, &[1]);
        let (id_arr, lp_arr) = select_next_token_gpu(&logits, &mask, 0.0, None);
        id_arr.eval();
        lp_arr.eval();
        assert_eq!(id_arr.item::<i32>(), 2, "token 1 must be suppressed");
        assert!(lp_arr.item::<f32>().is_finite() && lp_arr.item::<f32>() <= 0.0);

        let repeated = "the quick brown fox ".repeat(20);
        assert!(
            compression_ratio(&repeated) > COMPRESSION_RATIO_THRESHOLD,
            "repetitive loop should exceed threshold: {}",
            compression_ratio(&repeated)
        );
        let normal = "Every morning brings a distinct rhythm of quiet sunlight across the harbor.";
        assert!(
            compression_ratio(normal) <= COMPRESSION_RATIO_THRESHOLD,
            "normal prose should pass threshold: {}",
            compression_ratio(normal)
        );
    }

    #[test]
    fn decode_step_with_attn_captures_normalized_cross_attention() {
        let cfg = WhisperConfig {
            vocab_size: 16,
            num_mel_bins: 16,
            d_model: 8,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 16,
            decoder_layers: 1,
            decoder_attention_heads: 2,
            decoder_ffn_dim: 16,
            max_source_positions: 32,
            max_target_positions: 16,
            decoder_start_token_id: 1,
            eos_token_id: 2,
            suppress_tokens: Vec::new(),
        };
        let d = cfg.d_model as i32;
        let ff = cfg.encoder_ffn_dim as i32;
        let v = cfg.vocab_size as i32;
        let mut t = HashMap::new();
        t.insert(
            "model.encoder.conv1.weight".into(),
            Array::ones(&[d, cfg.num_mel_bins as i32, 3], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv1.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv2.weight".into(),
            Array::ones(&[d, d, 3], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layer_norm.weight".into(),
            Array::ones(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layer_norm.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.embed_tokens.weight".into(),
            Array::ones(&[v, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.embed_positions.weight".into(),
            Array::zeros(
                &[cfg.max_target_positions as i32, d],
                Dtype::Float32.as_i32(),
            ),
        );
        t.insert(
            "model.decoder.layer_norm.weight".into(),
            Array::ones(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layer_norm.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        let add_ln = |t: &mut HashMap<String, Array>, k: &str| {
            t.insert(
                format!("{k}.weight"),
                Array::ones(&[d], Dtype::Float32.as_i32()),
            );
            t.insert(
                format!("{k}.bias"),
                Array::zeros(&[d], Dtype::Float32.as_i32()),
            );
        };
        let add_attn = |t: &mut HashMap<String, Array>, k: &str| {
            for p in ["q_proj", "v_proj", "out_proj"] {
                t.insert(
                    format!("{k}.{p}.weight"),
                    Array::ones(&[d, d], Dtype::Float32.as_i32()),
                );
                t.insert(
                    format!("{k}.{p}.bias"),
                    Array::zeros(&[d], Dtype::Float32.as_i32()),
                );
            }
            t.insert(
                format!("{k}.k_proj.weight"),
                Array::ones(&[d, d], Dtype::Float32.as_i32()),
            );
        };
        add_ln(&mut t, "model.encoder.layers.0.self_attn_layer_norm");
        add_attn(&mut t, "model.encoder.layers.0.self_attn");
        add_ln(&mut t, "model.encoder.layers.0.final_layer_norm");
        t.insert(
            "model.encoder.layers.0.fc1.weight".into(),
            Array::ones(&[ff, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc1.bias".into(),
            Array::zeros(&[ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc2.weight".into(),
            Array::ones(&[d, ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        add_ln(&mut t, "model.decoder.layers.0.self_attn_layer_norm");
        add_attn(&mut t, "model.decoder.layers.0.self_attn");
        add_ln(&mut t, "model.decoder.layers.0.encoder_attn_layer_norm");
        add_attn(&mut t, "model.decoder.layers.0.encoder_attn");
        add_ln(&mut t, "model.decoder.layers.0.final_layer_norm");
        t.insert(
            "model.decoder.layers.0.fc1.weight".into(),
            Array::ones(&[ff, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc1.bias".into(),
            Array::zeros(&[ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc2.weight".into(),
            Array::ones(&[d, ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );

        let model = WhisperModel::from_tensors(cfg, t, Dtype::Float32).unwrap();
        let mel = Array::zeros(&[1, 16, 20], Dtype::Float32.as_i32());
        let enc = model.encode_mel(&mel);
        let mut cache = model.init_cache(&enc);
        let (logits, attn_opt) = model
            .decode_step_with_attn(&Array::from_slice(&[1i32, 3], &[1, 2]), &mut cache, true)
            .unwrap();
        logits.eval();
        let attn = attn_opt.expect("cross-attention weights captured");
        attn.eval();
        assert_eq!(attn.shape(), &[1, 2, 10]);
        let flat = attn.as_slice::<f32>();
        let row0: Vec<f32> = flat[..10].to_vec();
        let row1: Vec<f32> = flat[10..20].to_vec();
        assert!((row0.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!((row1.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        let (timings, method) =
            align_words_with_cross_attention(&["a", "b"], Some(&[row0, row1]), 0.0, 0.2, 0.02);
        assert_eq!(method, AlignmentMethod::CrossAttentionDtw);
        assert_eq!(timings.len(), 2);
    }

    fn tiny_whisper_model() -> WhisperModel {
        let cfg = WhisperConfig {
            vocab_size: 32,
            num_mel_bins: 16,
            d_model: 8,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 16,
            decoder_layers: 1,
            decoder_attention_heads: 2,
            decoder_ffn_dim: 16,
            max_source_positions: 32,
            max_target_positions: 16,
            decoder_start_token_id: 1,
            eos_token_id: 2,
            suppress_tokens: Vec::new(),
        };
        let d = cfg.d_model as i32;
        let ff = cfg.encoder_ffn_dim as i32;
        let v = cfg.vocab_size as i32;
        let mut t = HashMap::new();
        t.insert(
            "model.encoder.conv1.weight".into(),
            Array::ones(&[d, cfg.num_mel_bins as i32, 3], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv1.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv2.weight".into(),
            Array::ones(&[d, d, 3], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layer_norm.weight".into(),
            Array::ones(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layer_norm.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.embed_tokens.weight".into(),
            Array::ones(&[v, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.embed_positions.weight".into(),
            Array::zeros(
                &[cfg.max_target_positions as i32, d],
                Dtype::Float32.as_i32(),
            ),
        );
        t.insert(
            "model.decoder.layer_norm.weight".into(),
            Array::ones(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layer_norm.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        let add_ln = |t: &mut HashMap<String, Array>, k: &str| {
            t.insert(
                format!("{k}.weight"),
                Array::ones(&[d], Dtype::Float32.as_i32()),
            );
            t.insert(
                format!("{k}.bias"),
                Array::zeros(&[d], Dtype::Float32.as_i32()),
            );
        };
        let add_attn = |t: &mut HashMap<String, Array>, k: &str| {
            for p in ["q_proj", "v_proj", "out_proj"] {
                t.insert(
                    format!("{k}.{p}.weight"),
                    Array::ones(&[d, d], Dtype::Float32.as_i32()),
                );
                t.insert(
                    format!("{k}.{p}.bias"),
                    Array::zeros(&[d], Dtype::Float32.as_i32()),
                );
            }
            t.insert(
                format!("{k}.k_proj.weight"),
                Array::ones(&[d, d], Dtype::Float32.as_i32()),
            );
        };
        add_ln(&mut t, "model.encoder.layers.0.self_attn_layer_norm");
        add_attn(&mut t, "model.encoder.layers.0.self_attn");
        add_ln(&mut t, "model.encoder.layers.0.final_layer_norm");
        t.insert(
            "model.encoder.layers.0.fc1.weight".into(),
            Array::ones(&[ff, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc1.bias".into(),
            Array::zeros(&[ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc2.weight".into(),
            Array::ones(&[d, ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        add_ln(&mut t, "model.decoder.layers.0.self_attn_layer_norm");
        add_attn(&mut t, "model.decoder.layers.0.self_attn");
        add_ln(&mut t, "model.decoder.layers.0.encoder_attn_layer_norm");
        add_attn(&mut t, "model.decoder.layers.0.encoder_attn");
        add_ln(&mut t, "model.decoder.layers.0.final_layer_norm");
        t.insert(
            "model.decoder.layers.0.fc1.weight".into(),
            Array::ones(&[ff, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc1.bias".into(),
            Array::zeros(&[ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc2.weight".into(),
            Array::ones(&[d, ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        WhisperModel::from_tensors(cfg, t, Dtype::Float32).unwrap()
    }

    fn tiny_whisper_tokenizer() -> Tokenizer {
        let json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "<|startoftranscript|>": 1,
                    "<|endoftext|>": 2,
                    "hello": 3,
                    "world": 4,
                    "<|en|>": 5,
                    "<|transcribe|>": 6,
                    "<|notimestamps|>": 7,
                    "<|0.00|>": 8,
                    "<|1.00|>": 9
                },
                "unk_token": "<unk>"
            },
            "pre_tokenizer": { "type": "Whitespace" }
        });
        Tokenizer::from_bytes(json.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn whisper_asr_uses_pmetal_data_tokenizer_for_prompts_and_decode() {
        let asr =
            WhisperAsr::from_model(tiny_whisper_model(), Some(tiny_whisper_tokenizer())).unwrap();
        let opts = TranscribeOptions {
            language: Some(" EN ".to_string()),
            ..TranscribeOptions::default()
        };
        assert_eq!(asr.build_prompt_tokens(&opts, false), vec![1, 5, 6, 7]);
        assert_eq!(asr.build_prompt_tokens(&opts, true), vec![1, 5, 6]);
        assert_eq!(asr.special_token_id("<|0.00|>"), Some(8));
        assert_eq!(asr.special_token_id("<|missing|>"), None);
        let decoded = asr.tokenizer.as_ref().unwrap().decode(&[3, 4]).unwrap();
        assert_eq!(decoded, "hello world");
    }

    #[test]
    fn whisper_asr_empty_audio_returns_empty_transcription_and_fallback() {
        let mut asr =
            WhisperAsr::from_model(tiny_whisper_model(), Some(tiny_whisper_tokenizer())).unwrap();
        let opts = TranscribeOptions {
            language: Some("en".to_string()),
            ..TranscribeOptions::default()
        };
        let (tr, words, method) = asr.transcribe_timed_with_method(&[], &opts).unwrap();
        assert!(tr.text.is_empty());
        assert_eq!(tr.language.as_deref(), Some("en"));
        assert!(words.is_empty());
        assert_eq!(method, AlignmentMethod::UniformChunkFallback);
    }

    #[test]
    fn whisper_dtw_and_compression_ratio_handle_empty_inputs() {
        assert!(dtw_monotonic_alignment(&[]).is_empty());
        assert!(dtw_monotonic_alignment(&[vec![]]).is_empty());
        let (words, method) = align_words_with_cross_attention(&[], None, 0.0, 1.0, 0.02);
        assert!(words.is_empty());
        assert_eq!(method, AlignmentMethod::UniformChunkFallback);
        assert!((compression_ratio("") - 1.0).abs() < 1e-6);
    }
}
