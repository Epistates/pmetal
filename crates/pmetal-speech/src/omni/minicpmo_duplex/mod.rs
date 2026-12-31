//! Full-duplex 1-second TDM streaming engine for MiniCPM-o 5.5 (`cap_duplex.py`).
//!
//! Coordinates:
//! - Incremental 3-D Canvas M-RoPE (`CanvasStreamPositions`, `CanvasImageSpec`).
//! - Streaming Whisper audio encoder (`StreamingMelProcessor` + `MiniCpmOAudioStreamCache`).
//! - Binary `<|listen|>` / `<|speak|>` softmax decision gate (`speak_threshold = 0.3`).
//! - Barge-in interruption (aborts speaking turn, resets TTS & Token2Wav turn state).
//! - Streaming S3 TTS (`MiniCpmOTtsSessionState`) + causal Token2Wav (`Token2WavStreamSession`
//!   with `3×4218` silence prefix and 30 ms raised-cosine seam notch).
//! - Sliding-window KV surgery (`KVCache::trim_sliding_window`) preserving the system
//!   prompt sink while leaving hybrid GDN `MambaCache` untouched.

use pmetal_cache::kv_cache::{KVCache, MambaCache};
use pmetal_data::Tokenizer;
use pmetal_data::minicpm_image::MiniCpmProcessedImage;
use pmetal_models::architectures::minicpmo_vision::{
    CanvasImageSpec, CanvasStreamPositions, MiniCpmOVisionModel,
};
use pmetal_models::architectures::qwen3_next::Qwen3NextForCausalLM;
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_vocoder::token2wav::{
    T2wFlushPolicy, TOKEN2WAV_SAMPLE_RATE, Token2Wav, Token2WavStreamSession, VoicePromptCache,
};

use crate::error::{Result, SpeechError};
use crate::omni::minicpmo::{
    MiniCpmOAudioEncoder, MiniCpmOAudioStreamCache, MiniCpmOTtsDecoder, MiniCpmOTtsSampling,
    MiniCpmOTtsSessionState, SplitMix64, StreamingAudioEncodeOptions, StreamingMelProcessor,
};

/// Default first streaming audio chunk length in milliseconds (`cap_duplex.py`).
pub const DUPLEX_FIRST_CHUNK_MS: usize = 1035;
/// Default steady-state streaming audio chunk length in milliseconds (`cap_duplex.py`).
pub const DUPLEX_CHUNK_MS: usize = 1000;
/// Default CNN boundary redundancy in milliseconds (`cap_duplex.py`).
pub const DUPLEX_CNN_REDUNDANCY_MS: usize = 20;
/// Input audio sample rate expected by the duplex engine (16 kHz).
pub const DUPLEX_INPUT_SAMPLE_RATE: usize = 16_000;

mod session;
#[cfg(test)]
mod tests;

pub use session::MiniCpmODuplexSession;

/// Special token IDs for MiniCPM-o 5.5 full-duplex TDM framing (`DuplexTokenTable`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplexTokenTable {
    /// `<unit>` opener token ID.
    pub unit_start: u32,
    /// `</unit>` closer token ID.
    pub unit_end: u32,
    /// `<image>` opener token ID.
    pub image_start: u32,
    /// `</image>` closer token ID.
    pub image_end: u32,
    /// `<slice>` opener token ID.
    pub slice_start: u32,
    /// `</slice>` closer token ID.
    pub slice_end: u32,
    /// Optional newline (`"\n"`) separator token ID.
    pub newline: Option<u32>,
    /// `<|listen|>` decision token ID.
    pub listen: u32,
    /// `<|speak|>` decision token ID.
    pub speak: u32,
    /// `<|tts_bos|>` token ID.
    pub tts_bos: u32,
    /// `<|tts_eos|>` token ID.
    pub tts_eos: u32,
    /// `<|tts_pad|>` token ID.
    pub tts_pad: Option<u32>,
    /// `<|chunk_eos|>` token ID.
    pub chunk_eos: u32,
    /// `<|chunk_tts_eos|>` token ID.
    pub chunk_tts_eos: Option<u32>,
    /// `<|turn_eos|>` token ID.
    pub turn_eos: u32,
    /// Optional `<|interrupt|>` token ID.
    pub interrupt: Option<u32>,
    /// Optional `<user_video_slot>` opener token ID.
    pub user_video_slot_start: Option<u32>,
    /// Optional `</user_video_slot>` closer token ID.
    pub user_video_slot_end: Option<u32>,
    /// Optional `<user_audio_slot>` opener token ID.
    pub user_audio_slot_start: Option<u32>,
    /// Optional `</user_audio_slot>` closer token ID.
    pub user_audio_slot_end: Option<u32>,
    /// Optional `<ai_spoken_slot>` opener token ID.
    pub ai_spoken_slot_start: Option<u32>,
    /// Optional `</ai_spoken_slot>` closer token ID.
    pub ai_spoken_slot_end: Option<u32>,
    /// Optional `<ai_non_spoken_slot>` opener token ID.
    pub ai_non_spoken_slot_start: Option<u32>,
    /// Optional `</ai_non_spoken_slot>` closer token ID.
    pub ai_non_spoken_slot_end: Option<u32>,
}

impl DuplexTokenTable {
    /// Resolve duplex control tokens from `tokenizer`.
    ///
    /// When `slot_protocol` is `true`, all six core slot boundary tokens
    /// (`user_video_slot`, `user_audio_slot`, `ai_spoken_slot`) must exist.
    pub fn from_tokenizer(tokenizer: &Tokenizer, slot_protocol: bool) -> Result<Self> {
        let lookup = |tok: &str| tokenizer.inner().token_to_id(tok);
        let req = |tok: &str| -> Result<u32> {
            lookup(tok).ok_or_else(|| {
                SpeechError::Config(format!("tokenizer missing required duplex token {tok:?}"))
            })
        };
        let newline = tokenizer
            .encode("\n")
            .ok()
            .and_then(|ids| ids.first().copied());

        let user_video_slot_start = lookup("<user_video_slot>");
        let user_video_slot_end = lookup("</user_video_slot>");
        let user_audio_slot_start = lookup("<user_audio_slot>");
        let user_audio_slot_end = lookup("</user_audio_slot>");
        let ai_spoken_slot_start = lookup("<ai_spoken_slot>");
        let ai_spoken_slot_end = lookup("</ai_spoken_slot>");

        if slot_protocol {
            for (name, val) in [
                ("<user_video_slot>", user_video_slot_start),
                ("</user_video_slot>", user_video_slot_end),
                ("<user_audio_slot>", user_audio_slot_start),
                ("</user_audio_slot>", user_audio_slot_end),
                ("<ai_spoken_slot>", ai_spoken_slot_start),
                ("</ai_spoken_slot>", ai_spoken_slot_end),
            ] {
                if val.is_none() {
                    return Err(SpeechError::Config(format!(
                        "slot protocol enabled but tokenizer is missing {name:?}"
                    )));
                }
            }
        }

        Ok(Self {
            unit_start: req("<unit>")?,
            unit_end: req("</unit>")?,
            image_start: req("<image>")?,
            image_end: req("</image>")?,
            slice_start: req("<slice>")?,
            slice_end: req("</slice>")?,
            newline,
            listen: req("<|listen|>")?,
            speak: req("<|speak|>")?,
            tts_bos: req("<|tts_bos|>")?,
            tts_eos: req("<|tts_eos|>")?,
            tts_pad: lookup("<|tts_pad|>"),
            chunk_eos: req("<|chunk_eos|>")?,
            chunk_tts_eos: lookup("<|chunk_tts_eos|>"),
            turn_eos: req("<|turn_eos|>")?,
            interrupt: lookup("<|interrupt|>"),
            user_video_slot_start,
            user_video_slot_end,
            user_audio_slot_start,
            user_audio_slot_end,
            ai_spoken_slot_start,
            ai_spoken_slot_end,
            ai_non_spoken_slot_start: lookup("<ai_non_spoken_slot>"),
            ai_non_spoken_slot_end: lookup("</ai_non_spoken_slot>"),
        })
    }

    /// Return slot boundary token IDs that must be masked out during free sampling.
    pub fn slot_boundary_token_ids(&self) -> Vec<u32> {
        [
            self.user_video_slot_start,
            self.user_video_slot_end,
            self.user_audio_slot_start,
            self.user_audio_slot_end,
            self.ai_spoken_slot_start,
            self.ai_spoken_slot_end,
            self.ai_non_spoken_slot_start,
            self.ai_non_spoken_slot_end,
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// Return all duplex control tokens excluded from repetition-penalty tracking.
    pub fn control_token_ids(&self) -> Vec<u32> {
        let mut ids = vec![
            self.unit_start,
            self.unit_end,
            self.listen,
            self.speak,
            self.tts_bos,
            self.tts_eos,
            self.chunk_eos,
            self.turn_eos,
        ];
        ids.extend(
            [
                self.tts_pad,
                self.chunk_tts_eos,
                self.interrupt,
                self.user_video_slot_start,
                self.user_video_slot_end,
                self.user_audio_slot_start,
                self.user_audio_slot_end,
                self.ai_spoken_slot_start,
                self.ai_spoken_slot_end,
                self.ai_non_spoken_slot_start,
                self.ai_non_spoken_slot_end,
            ]
            .into_iter()
            .flatten(),
        );
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Whether `tid` is a chunk terminator ending the spoken slot for the current unit.
    pub fn is_chunk_terminator(&self, tid: u32) -> bool {
        tid == self.listen || tid == self.chunk_eos || self.chunk_tts_eos == Some(tid)
    }
}

/// Abstract language-model backend driven by [`MiniCpmODuplexSession`] and
/// [`crate::omni::minicpmo_fc::FcDuplexSession`].
pub trait DuplexLlmBackend {
    /// Embed a contiguous slice of token IDs into `[1, L, hidden_size]`.
    fn embed_tokens(&mut self, token_ids: &[u32]) -> Result<Array>;

    /// Run one incremental forward pass over `embeddings` (`[1, L, H]`) at 3-D
    /// M-RoPE `positions` (`[3, L]`), returning `(hidden_states [1, L, H], logits [1, L, V])`.
    fn forward_embeddings(
        &mut self,
        embeddings: &Array,
        positions: &Array,
        kv_cache: &mut KVCache,
        mamba_cache: &mut MambaCache,
    ) -> Result<(Array, Array)>;

    /// Allocate fresh attention and hybrid recurrent caches for a duplex session.
    fn create_caches(&self, max_seq_len: usize) -> (KVCache, MambaCache);

    /// Hidden dimension of the language backbone.
    fn hidden_size(&self) -> usize;

    /// Vocabulary size of the LM head.
    fn vocab_size(&self) -> usize;

    /// Whether the backbone uses 3-D Canvas M-RoPE positions.
    fn uses_mrope_canvas(&self) -> bool;
}

impl DuplexLlmBackend for Qwen3NextForCausalLM {
    fn embed_tokens(&mut self, token_ids: &[u32]) -> Result<Array> {
        let ids_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
        let ids_arr = Array::from_i32_slice_shaped(&ids_i32, &[1, ids_i32.len() as i32]);
        Ok(self.model.embed_tokens.forward(&ids_arr))
    }

    fn forward_embeddings(
        &mut self,
        embeddings: &Array,
        positions: &Array,
        kv_cache: &mut KVCache,
        mamba_cache: &mut MambaCache,
    ) -> Result<(Array, Array)> {
        Ok(self.forward_embeddings(embeddings, positions, Some(kv_cache), Some(mamba_cache))?)
    }

    fn create_caches(&self, max_seq_len: usize) -> (KVCache, MambaCache) {
        (self.create_cache(max_seq_len), self.create_mamba_cache())
    }

    fn hidden_size(&self) -> usize {
        self.config.hidden_size as usize
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size as usize
    }

    fn uses_mrope_canvas(&self) -> bool {
        true
    }
}

/// Listen/speak gating mode matching `LSDecisionConfig` in `utils.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LsDecisionMode {
    /// Renormalize softmax over `{<|listen|>, <|speak|>}` and compare against `speak_threshold`.
    #[default]
    Binary,
    /// Sample directly from the full vocabulary logits.
    Legacy,
}

/// High-level duplex turn state after a 1-second TDM unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplexState {
    /// Model is listening to the user and emitting silence.
    Listening,
    /// Model holds the floor and is emitting spoken tokens / audio.
    Speaking,
}

/// Reason recorded for the listen/speak decision at the head of a unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LsDecisionKind {
    /// Forced to listen (`force_listen_count`).
    ForcedListen,
    /// Binary gate chose `<|speak|>` (`p_speak > speak_threshold`).
    BinarySpeak,
    /// Binary gate chose `<|listen|>`.
    BinaryListen,
    /// Turn was already open, so binary gate locked to `<|speak|>`.
    BinaryLockedSpeak,
    /// Legacy full-vocabulary sampling chose `<|speak|>`.
    SampledSpeak,
    /// Legacy full-vocabulary sampling chose `<|listen|>`.
    SampledListen,
    /// Turn interrupted by user barge-in.
    BargeIn,
    /// No pending logits were available for decision.
    NoLogits,
}

/// Sliding-window KV surgery policy triggered between duplex units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvSlidingWindowConfig {
    /// Trigger surgery when `kv_cache.seq_len() > max_tokens`.
    pub max_tokens: usize,
    /// Leading sink tokens to preserve (`None` uses the system prompt length recorded in `prepare`).
    pub sink_tokens: Option<usize>,
    /// Number of most recent tokens to retain after the sink prefix.
    pub keep_recent: usize,
}

impl Default for KvSlidingWindowConfig {
    fn default() -> Self {
        Self {
            max_tokens: 8192,
            sink_tokens: None,
            keep_recent: 4096,
        }
    }
}

/// Configuration for [`MiniCpmODuplexSession`], mirroring `cap_duplex.py` defaults.
#[derive(Debug, Clone)]
pub struct MiniCpmODuplexConfig {
    /// Listen/speak decision policy.
    pub ls_decision_mode: LsDecisionMode,
    /// Binary softmax threshold for triggering `<|speak|>` (`0.3` default).
    pub speak_threshold: f32,
    /// Forbid `<|listen|>`/`<|speak|>` after position 0 inside a unit.
    pub strict_unit: bool,
    /// Emit `<user_video_slot>`, `<user_audio_slot>`, and `<ai_spoken_slot>` boundaries.
    pub slot_protocol: bool,
    /// Allow `<|tts_pad|>` during free sampling.
    pub allow_tts_pad: bool,
    /// Maximum spoken LLM tokens emitted inside one 1 s unit.
    pub max_new_speak_tokens_per_chunk: usize,
    /// Text sampling temperature (`0.7` default).
    pub temperature: f32,
    /// Text sampling top-k (`100` default).
    pub top_k: usize,
    /// Text sampling top-p (`0.8` default).
    pub top_p: f32,
    /// Sign-safe repetition penalty applied to spoken non-control tokens (`1.05` default).
    pub repetition_penalty: f32,
    /// Trailing window size for text repetition penalty (`512` default).
    pub repetition_window: usize,
    /// Force greedy argmax decoding for text tokens.
    pub greedy: bool,
    /// Force `<|listen|>` for the first N units of a session.
    pub force_listen_count: usize,
    /// Whether to run streaming TTS + Token2Wav audio output.
    pub generate_audio: bool,
    /// Number of mel bins for `StreamingMelProcessor` (`80` default).
    pub audio_num_mel_bins: usize,
    /// Sampling parameters for the 20-layer S3 TTS decoder.
    pub tts_sampling: MiniCpmOTtsSampling,
    /// Turn-start and streaming Token2Wav policy.
    pub t2w_policy: T2wFlushPolicy,
    /// Optional sliding-window KV surgery policy.
    pub kv_window: Option<KvSlidingWindowConfig>,
    /// Maximum allocated KV cache capacity.
    pub max_kv_capacity: usize,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
}

impl Default for MiniCpmODuplexConfig {
    fn default() -> Self {
        Self {
            ls_decision_mode: LsDecisionMode::Binary,
            speak_threshold: 0.3,
            strict_unit: true,
            slot_protocol: true,
            allow_tts_pad: false,
            max_new_speak_tokens_per_chunk: 20,
            temperature: 0.7,
            top_k: 100,
            top_p: 0.8,
            repetition_penalty: 1.05,
            repetition_window: 512,
            greedy: false,
            force_listen_count: 0,
            generate_audio: true,
            audio_num_mel_bins: 80,
            tts_sampling: MiniCpmOTtsSampling {
                temperature: 0.8,
                repetition_penalty: 1.05,
                max_new_tokens: 26,
                ..MiniCpmOTtsSampling::default()
            },
            t2w_policy: T2wFlushPolicy::default(),
            kv_window: Some(KvSlidingWindowConfig::default()),
            max_kv_capacity: 16_384,
            seed: None,
        }
    }
}

/// Inputs supplied to one 1-second TDM unit step.
#[derive(Debug, Default)]
pub struct DuplexUnitInput<'a> {
    /// Mono 16 kHz PCM samples for the current unit (typically 16,000 samples).
    pub audio_16k: Option<&'a [f32]>,
    /// Optional preprocessed video frames (typically 1 frame at 1 fps).
    pub frames: &'a [MiniCpmProcessedImage],
    /// Optional text injected into the unit.
    pub text: Option<&'a str>,
    /// When `true`, abort any ongoing speaking turn before processing this unit.
    pub barge_in: bool,
}

/// Output emitted by one 1-second TDM unit step.
#[derive(Debug, Clone)]
pub struct DuplexUnitOutput {
    /// Zero-based index of this TDM unit.
    pub unit_index: usize,
    /// Post-unit duplex state (`Listening` or `Speaking`).
    pub state: DuplexState,
    /// Whether the decision for this unit was `<|listen|>`.
    pub is_listen: bool,
    /// Whether `<|turn_eos|>` closed the active speaking turn.
    pub end_of_turn: bool,
    /// Whether barge-in interrupted an active speaking turn.
    pub barge_in_triggered: bool,
    /// Binary probability `P(<|speak|> | <|listen|>, <|speak|>)` at decision step 0.
    pub p_speak: Option<f32>,
    /// Decision provenance label.
    pub ls_decision: LsDecisionKind,
    /// Spoken non-control token IDs emitted in this unit.
    pub token_ids: Vec<u32>,
    /// Decoded spoken text emitted in this unit.
    pub text: String,
    /// Synthesized 24 kHz mono PCM waveform chunk (or 1 s silence while listening).
    pub audio_24k: Option<Vec<f32>>,
    /// Number of 25 Hz S3 acoustic tokens produced by the TTS decoder.
    pub n_tts_tokens: usize,
    /// Tokens evicted by KV sliding-window surgery prior to this unit.
    pub kv_evicted_tokens: usize,
    /// Current retained attention KV cache sequence length after this unit.
    pub kv_seq_len: usize,
}

/// Compute `P(speak | listen, speak)` over the two-element binary softmax.
pub(crate) fn speak_probability(logits: &[f32], listen_id: u32, speak_id: u32) -> f32 {
    let l = logits
        .get(listen_id as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    let s = logits
        .get(speak_id as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    let max_v = l.max(s);
    if !max_v.is_finite() {
        return 0.0;
    }
    let el = (l - max_v).exp();
    let es = (s - max_v).exp();
    let denom = el + es;
    if denom > 0.0 { es / denom } else { 0.0 }
}

/// Extract the last row `[V]` of `[1, L, V]` logits as CPU `f32`.
pub(crate) fn last_logits_f32(logits: &Array) -> Vec<f32> {
    let row = if logits.ndim() == 3 {
        ops::slice_axis(logits, 1, logits.dim(1) - 1, logits.dim(1)).reshape(&[logits.dim(2)])
    } else if logits.ndim() == 2 {
        ops::slice_axis(logits, 0, logits.dim(0) - 1, logits.dim(0)).reshape(&[logits.dim(1)])
    } else {
        logits.clone()
    };
    let f = if row.dtype() == Dtype::Float32 {
        row
    } else {
        row.as_dtype(Dtype::Float32)
    };
    f.eval();
    f.as_slice::<f32>().to_vec()
}

/// Extract the last row `[1, H]` of `[1, L, H]` hidden states.
pub(crate) fn last_hidden_row(hidden: &Array) -> Array {
    if hidden.ndim() == 3 {
        ops::slice_axis(hidden, 1, hidden.dim(1) - 1, hidden.dim(1))
    } else {
        hidden.clone()
    }
}

/// Sample one token from `scores` with sign-safe repetition penalty, temperature,
/// top-k, and top-p filtering.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_duplex_token(
    logits: &[f32],
    greedy: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    repetition_window: usize,
    history: &[u32],
    forbidden: &[u32],
    rng: &mut SplitMix64,
) -> u32 {
    let mut scores = logits.to_vec();
    for &fid in forbidden {
        if let Some(slot) = scores.get_mut(fid as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
    if repetition_penalty != 1.0
        && repetition_penalty > 0.0
        && !history.is_empty()
        && repetition_window > 0
    {
        let start = history.len().saturating_sub(repetition_window);
        let mut seen = history[start..].to_vec();
        seen.sort_unstable();
        seen.dedup();
        for tid in seen {
            if let Some(v) = scores.get_mut(tid as usize)
                && v.is_finite()
            {
                if *v > 0.0 {
                    *v /= repetition_penalty;
                } else {
                    *v *= repetition_penalty;
                }
            }
        }
    }
    if greedy || temperature <= 0.0 {
        return scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx as u32);
    }

    let inv_t = 1.0 / temperature.max(1e-5);
    let mut indexed: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    if indexed.is_empty() {
        return 0;
    }
    indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if top_k > 0 && top_k < indexed.len() {
        indexed.truncate(top_k);
    }
    let max_l = indexed[0].1;
    let mut probs: Vec<f32> = indexed.iter().map(|&(_, v)| (v - max_l).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return indexed[0].0 as u32;
    }
    for p in &mut probs {
        *p /= sum;
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &p in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        indexed.truncate(keep.max(1));
        probs.truncate(keep.max(1));
    }
    let renorm: f32 = probs.iter().sum();
    let u = rng.next_f32() * renorm;
    let mut acc = 0.0f32;
    for (&(idx, _), &p) in indexed.iter().zip(probs.iter()) {
        acc += p;
        if acc >= u {
            return idx as u32;
        }
    }
    indexed.last().map_or(0, |&(idx, _)| idx as u32)
}
