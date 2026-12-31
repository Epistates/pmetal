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

/// Stateful MiniCPM-o 5.5 full-duplex 1-second TDM session.
pub struct MiniCpmODuplexSession {
    /// Resolved duplex special token IDs.
    pub tokens: DuplexTokenTable,
    /// Session configuration.
    pub config: MiniCpmODuplexConfig,
    kv_cache: KVCache,
    mamba_cache: MambaCache,
    canvas_pos: CanvasStreamPositions,
    mel_processor: StreamingMelProcessor,
    audio_stream_cache: MiniCpmOAudioStreamCache,
    audio_buffer: Vec<f32>,
    audio_chunk_idx: usize,
    unit_index: usize,
    system_sink_len: usize,
    state: DuplexState,
    current_turn_ended: bool,
    turn_interrupted: bool,
    unit_open: bool,
    pending_logits: Option<Vec<f32>>,
    generated_text_tokens: Vec<u32>,
    control_ids: Vec<u32>,
    forbidden_ids: Vec<u32>,
    streaming_generate_count: usize,
    tts_state: Option<MiniCpmOTtsSessionState>,
    t2w_stream: Option<Token2WavStreamSession>,
    pending_first_flush: bool,
    rng: SplitMix64,
}

impl MiniCpmODuplexSession {
    /// Create a fresh full-duplex session bound to `llm`'s cache geometry.
    pub fn new(
        llm: &impl DuplexLlmBackend,
        tokens: DuplexTokenTable,
        config: MiniCpmODuplexConfig,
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
        let control_ids = tokens.control_token_ids();
        let mut forbidden_ids = Vec::new();
        if !config.allow_tts_pad
            && let Some(pad) = tokens.tts_pad
        {
            forbidden_ids.push(pad);
        }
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
            tokens,
            rng: SplitMix64::from_seed(config.seed),
            config,
            kv_cache,
            mamba_cache,
            canvas_pos: CanvasStreamPositions::new(),
            mel_processor,
            audio_stream_cache: MiniCpmOAudioStreamCache::new(audio_encoder_layers),
            audio_buffer: Vec::new(),
            audio_chunk_idx: 0,
            unit_index: 0,
            system_sink_len: 0,
            state: DuplexState::Listening,
            current_turn_ended: true,
            turn_interrupted: false,
            unit_open: false,
            pending_logits: None,
            generated_text_tokens: Vec::new(),
            control_ids,
            forbidden_ids,
            streaming_generate_count: 0,
            tts_state,
            t2w_stream,
            pending_first_flush: false,
        })
    }

    /// Current duplex state (`Listening` or `Speaking`).
    pub fn state(&self) -> DuplexState {
        self.state
    }

    /// Number of retained tokens in the attention KV cache.
    pub fn kv_seq_len(&self) -> usize {
        self.kv_cache.seq_len()
    }

    /// Number of leading system-prompt sink tokens protected during KV surgery.
    pub fn system_sink_len(&self) -> usize {
        self.system_sink_len
    }

    /// Zero-based index of the next TDM unit.
    pub fn unit_index(&self) -> usize {
        self.unit_index
    }

    fn feed_embeddings(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        embeds: &Array,
        positions: &Array,
    ) -> Result<(Array, Array)> {
        llm.forward_embeddings(embeds, positions, &mut self.kv_cache, &mut self.mamba_cache)
    }

    fn feed_tokens(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        token_ids: &[u32],
    ) -> Result<(Array, Array)> {
        let embeds = llm.embed_tokens(token_ids)?;
        let pos = self.canvas_pos.text(token_ids.len());
        self.feed_embeddings(llm, &embeds, &pos.array())
    }

    /// Prefill the system prompt (and optional 16 kHz reference voice audio) and
    /// record `system_sink_len` for sliding-window KV surgery.
    pub fn prepare(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
        audio_enc: Option<&MiniCpmOAudioEncoder>,
        system_prompt: Option<&str>,
        ref_audio_16k: Option<&[f32]>,
    ) -> Result<usize> {
        let sys_text = system_prompt.unwrap_or("Streaming Omni Conversation.");
        let mut prefix = format!("<|im_start|>system\n{sys_text}");
        let mut suffix = "<|im_end|>".to_string();
        if ref_audio_16k.is_some_and(|a| !a.is_empty()) {
            prefix.push_str("\n<|audio_start|>");
            suffix.insert_str(0, "<|audio_end|>");
        }
        let prefix_ids = tokenizer
            .encode_with_special_tokens(&prefix)
            .map_err(|e| SpeechError::Config(format!("tokenize system prefix: {e}")))?;
        if !prefix_ids.is_empty() {
            let _ = self.feed_tokens(llm, &prefix_ids)?;
        }
        if let Some(wav) = ref_audio_16k
            && !wav.is_empty()
            && let Some(enc) = audio_enc
        {
            let wav_arr = Array::from_f32_slice(wav, &[wav.len() as i32]);
            let feat = enc.encode_waveform(&wav_arr)?;
            let n_tok = feat.dim(1) as usize;
            let pos = self.canvas_pos.text(n_tok);
            let _ = self.feed_embeddings(llm, &feat, &pos.array())?;
        }
        let suffix_ids = tokenizer
            .encode_with_special_tokens(&suffix)
            .map_err(|e| SpeechError::Config(format!("tokenize system suffix: {e}")))?;
        if !suffix_ids.is_empty() {
            let _ = self.feed_tokens(llm, &suffix_ids)?;
        }
        self.system_sink_len = self.kv_cache.seq_len();
        self.state = DuplexState::Listening;
        self.current_turn_ended = true;
        self.turn_interrupted = false;
        self.unit_open = false;
        self.pending_logits = None;
        self.pending_first_flush = false;
        Ok(self.system_sink_len)
    }

    /// Interrupt any active speaking turn (user barge-in), resetting TTS and
    /// Token2Wav turn state and returning cleanly to [`DuplexState::Listening`].
    pub fn trigger_barge_in(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tts: Option<&MiniCpmOTtsDecoder>,
    ) -> Result<bool> {
        let was_active =
            !self.current_turn_ended || self.unit_open || self.state == DuplexState::Speaking;
        if self.unit_open {
            if self.config.slot_protocol
                && let Some(close_slot) = self.tokens.ai_spoken_slot_end
            {
                let _ = self.feed_tokens(llm, &[close_slot])?;
            }
            let _ = self.feed_tokens(llm, &[self.tokens.unit_end])?;
            self.unit_open = false;
        }
        self.pending_logits = None;
        self.pending_first_flush = false;
        self.turn_interrupted = true;
        self.current_turn_ended = true;
        self.state = DuplexState::Listening;
        if let (Some(st), Some(dec)) = (self.tts_state.as_mut(), tts) {
            st.reset(dec);
        }
        if let Some(stream) = self.t2w_stream.as_mut() {
            stream.reset_turn();
        }
        Ok(was_active)
    }

    /// Run sliding-window KV surgery if retention exceeds `kv_window.max_tokens`.
    /// Leaves `mamba_cache` and `canvas_pos` untouched.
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

    fn feed_video_frames(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        vision: &MiniCpmOVisionModel,
        frames: &[MiniCpmProcessedImage],
    ) -> Result<Option<Vec<f32>>> {
        if frames.is_empty() {
            return Ok(None);
        }
        if self.config.slot_protocol
            && let Some(slot_start) = self.tokens.user_video_slot_start
        {
            let _ = self.feed_tokens(llm, &[slot_start])?;
        }
        let slice_features = vision.encode_images(frames)?;
        let mut feat_cursor = 0usize;
        let mut last_logits = None;
        for frame in frames {
            let n_patches = frame.patches.len();
            let frame_feats = &slice_features[feat_cursor..feat_cursor + n_patches];
            feat_cursor += n_patches;
            let target_sizes: Vec<[usize; 2]> =
                frame.patches.iter().map(|p| p.target_size).collect();
            let (rows, cols) = frame.grid.map_or((0, 0), |[cols, rows]| (rows, cols));
            let emit_row_sep = self.tokens.newline.is_some() && n_patches > 1;
            let spec = CanvasImageSpec::from_slice_features(
                frame_feats,
                &target_sizes,
                rows,
                cols,
                emit_row_sep,
            )?;
            let mut parts: Vec<Array> = Vec::with_capacity(spec.num_tokens());
            parts.push(llm.embed_tokens(&[self.tokens.image_start])?);
            parts.push(frame_feats[0].reshape(&[1, frame_feats[0].dim(0), frame_feats[0].dim(1)]));
            parts.push(llm.embed_tokens(&[self.tokens.image_end])?);
            let extra = frame_feats.len().saturating_sub(1);
            for (k, feat) in frame_feats[1..].iter().enumerate() {
                parts.push(llm.embed_tokens(&[self.tokens.slice_start])?);
                parts.push(feat.reshape(&[1, feat.dim(0), feat.dim(1)]));
                parts.push(llm.embed_tokens(&[self.tokens.slice_end])?);
                if emit_row_sep
                    && cols > 0
                    && (k + 1) % cols == 0
                    && k + 1 < extra
                    && let Some(nl) = self.tokens.newline
                {
                    parts.push(llm.embed_tokens(&[nl])?);
                }
            }
            let refs: Vec<&Array> = parts.iter().collect();
            let group_emb = ops::concatenate_axis(&refs, 1);
            let pos = self.canvas_pos.image(&spec)?;
            let (_, logits) = self.feed_embeddings(llm, &group_emb, &pos.array())?;
            last_logits = Some(last_logits_f32(&logits));
        }
        if self.config.slot_protocol
            && let Some(slot_end) = self.tokens.user_video_slot_end
        {
            let (_, logits) = self.feed_tokens(llm, &[slot_end])?;
            last_logits = Some(last_logits_f32(&logits));
        }
        Ok(last_logits)
    }

    fn feed_audio_unit(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        audio_enc: &MiniCpmOAudioEncoder,
        audio_16k: &[f32],
    ) -> Result<Option<Vec<f32>>> {
        if audio_16k.is_empty() {
            return Ok(None);
        }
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
            return Ok(None);
        }
        let chunk = self.audio_buffer[..need_samples].to_vec();
        let mel_opt = self.mel_processor.process(&chunk, false)?;
        let Some(mel) = mel_opt else {
            return Ok(None);
        };
        let opts = StreamingAudioEncodeOptions {
            use_extra_context: true,
            prefix_extra_frames: if self.audio_chunk_idx == 0 { 0 } else { 2 },
            suffix_extra_frames: 2,
            cnn_min_length: None,
        };
        let audio_embeds =
            audio_enc.encode_mel_streaming(&mel, &mut self.audio_stream_cache, opts)?;
        let n_audio = audio_embeds.dim(1) as usize;
        if self.config.slot_protocol
            && let Some(slot_start) = self.tokens.user_audio_slot_start
        {
            let _ = self.feed_tokens(llm, &[slot_start])?;
        }
        let pos = self.canvas_pos.text(n_audio);
        let (_, logits) = self.feed_embeddings(llm, &audio_embeds, &pos.array())?;
        let mut last_logits = last_logits_f32(&logits);
        if self.config.slot_protocol
            && let Some(slot_end) = self.tokens.user_audio_slot_end
        {
            let (_, slot_logits) = self.feed_tokens(llm, &[slot_end])?;
            last_logits = last_logits_f32(&slot_logits);
        }
        let consumed = if self.audio_chunk_idx == 0 {
            self.mel_processor.first_chunk_samples
        } else {
            self.mel_processor.chunk_samples
        }
        .min(self.audio_buffer.len());
        self.audio_buffer.drain(..consumed);
        self.audio_chunk_idx += 1;
        Ok(Some(last_logits))
    }

    /// Execute one complete 1-second TDM duplex unit (prefill + listen/speak gate
    /// + spoken token generation + optional streaming TTS and Token2Wav).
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
        input: DuplexUnitInput<'_>,
    ) -> Result<DuplexUnitOutput> {
        let kv_evicted_tokens = self.maybe_trim_kv()?;
        let barge_in_triggered = if input.barge_in {
            self.trigger_barge_in(llm, tts)?
        } else {
            false
        };
        let unit_index = self.unit_index;
        self.unit_index += 1;

        let has_frames = !input.frames.is_empty();
        let has_audio = input.audio_16k.is_some_and(|a| !a.is_empty());
        let has_text = input.text.is_some_and(|t| !t.is_empty());
        if !has_frames && !has_audio && !has_text {
            return Ok(DuplexUnitOutput {
                unit_index,
                state: self.state,
                is_listen: true,
                end_of_turn: false,
                barge_in_triggered,
                p_speak: None,
                ls_decision: LsDecisionKind::NoLogits,
                token_ids: Vec::new(),
                text: String::new(),
                audio_24k: self
                    .config
                    .generate_audio
                    .then(|| vec![0.0f32; TOKEN2WAV_SAMPLE_RATE as usize]),
                n_tts_tokens: 0,
                kv_evicted_tokens,
                kv_seq_len: self.kv_cache.seq_len(),
            });
        }

        // Open <unit>
        let _ = self.feed_tokens(llm, &[self.tokens.unit_start])?;
        self.unit_open = true;
        self.pending_logits = None;

        if has_frames
            && let Some(vis) = vision
            && let Some(logits) = self.feed_video_frames(llm, vis, input.frames)?
        {
            self.pending_logits = Some(logits);
        }
        if let Some(wav) = input.audio_16k
            && !wav.is_empty()
            && let Some(enc) = audio_enc
            && let Some(logits) = self.feed_audio_unit(llm, enc, wav)?
        {
            self.pending_logits = Some(logits);
        }
        if let Some(txt) = input.text
            && !txt.is_empty()
        {
            let ids = tokenizer
                .encode(txt)
                .map_err(|e| SpeechError::Config(format!("tokenize unit text: {e}")))?;
            if !ids.is_empty() {
                let (_, logits) = self.feed_tokens(llm, &ids)?;
                if !has_frames && !has_audio {
                    self.pending_logits = Some(last_logits_f32(&logits));
                }
            }
        }
        if self.config.slot_protocol
            && let Some(spoken_start) = self.tokens.ai_spoken_slot_start
        {
            let (_, logits) = self.feed_tokens(llm, &[spoken_start])?;
            self.pending_logits = Some(last_logits_f32(&logits));
        }

        let Some(mut logits) = self.pending_logits.take() else {
            if self.config.slot_protocol
                && let Some(spoken_end) = self.tokens.ai_spoken_slot_end
            {
                let _ = self.feed_tokens(llm, &[spoken_end])?;
            }
            let _ = self.feed_tokens(llm, &[self.tokens.unit_end])?;
            self.unit_open = false;
            return Ok(DuplexUnitOutput {
                unit_index,
                state: self.state,
                is_listen: true,
                end_of_turn: false,
                barge_in_triggered,
                p_speak: None,
                ls_decision: LsDecisionKind::NoLogits,
                token_ids: Vec::new(),
                text: String::new(),
                audio_24k: self
                    .config
                    .generate_audio
                    .then(|| vec![0.0f32; TOKEN2WAV_SAMPLE_RATE as usize]),
                n_tts_tokens: 0,
                kv_evicted_tokens,
                kv_seq_len: self.kv_cache.seq_len(),
            });
        };

        let force_listen = self.streaming_generate_count < self.config.force_listen_count;
        self.streaming_generate_count += 1;

        let slot_forbidden = if self.config.slot_protocol {
            self.tokens.slot_boundary_token_ids()
        } else {
            Vec::new()
        };
        let mut is_listen = false;
        let mut end_of_turn = false;
        let mut p_speak = None;
        let mut ls_decision = LsDecisionKind::NoLogits;
        let mut unit_token_ids = Vec::new();
        let mut unit_hidden_rows: Vec<Array> = Vec::new();

        let max_steps = self.config.max_new_speak_tokens_per_chunk.max(1);
        for j in 0..max_steps {
            if j == max_steps - 1 && max_steps > 1 {
                let _ = self.feed_tokens(llm, &[self.tokens.chunk_eos])?;
                break;
            }
            let is_decision_step = j == 0;
            if is_decision_step {
                p_speak = Some(speak_probability(
                    &logits,
                    self.tokens.listen,
                    self.tokens.speak,
                ));
            }
            let next_id = if is_decision_step && force_listen {
                ls_decision = LsDecisionKind::ForcedListen;
                self.tokens.listen
            } else if is_decision_step && self.config.ls_decision_mode == LsDecisionMode::Binary {
                let speak = if !self.current_turn_ended && !self.turn_interrupted {
                    ls_decision = LsDecisionKind::BinaryLockedSpeak;
                    true
                } else {
                    let s = p_speak.unwrap_or(0.0) > self.config.speak_threshold;
                    ls_decision = if s {
                        LsDecisionKind::BinarySpeak
                    } else {
                        LsDecisionKind::BinaryListen
                    };
                    s
                };
                if speak {
                    self.tokens.speak
                } else {
                    self.tokens.listen
                }
            } else {
                let mut step_forbidden = self.forbidden_ids.clone();
                step_forbidden.extend_from_slice(&slot_forbidden);
                if !is_decision_step && self.config.strict_unit {
                    step_forbidden.push(self.tokens.listen);
                    step_forbidden.push(self.tokens.speak);
                }
                let mut sampled = sample_duplex_token(
                    &logits,
                    self.config.greedy,
                    self.config.temperature,
                    self.config.top_k,
                    self.config.top_p,
                    self.config.repetition_penalty,
                    self.config.repetition_window,
                    &self.generated_text_tokens,
                    &step_forbidden,
                    &mut self.rng,
                );
                if sampled == self.tokens.listen
                    && !self.current_turn_ended
                    && !self.turn_interrupted
                {
                    sampled = self.tokens.tts_bos;
                }
                if is_decision_step {
                    ls_decision = if sampled == self.tokens.listen {
                        LsDecisionKind::SampledListen
                    } else {
                        LsDecisionKind::SampledSpeak
                    };
                }
                sampled
            };

            self.turn_interrupted = false;
            if next_id == self.tokens.listen {
                is_listen = true;
                let _ = self.feed_tokens(llm, &[next_id])?;
                break;
            }
            if self.tokens.is_chunk_terminator(next_id) {
                let _ = self.feed_tokens(llm, &[next_id])?;
                break;
            }

            self.current_turn_ended = false;
            let (hidden, next_logits) = self.feed_tokens(llm, &[next_id])?;
            logits = last_logits_f32(&next_logits);
            let is_turn_eos = next_id == self.tokens.turn_eos;
            if is_turn_eos {
                end_of_turn = true;
                self.current_turn_ended = true;
            }
            if !self.control_ids.contains(&next_id) {
                self.generated_text_tokens.push(next_id);
            }
            if j != 0 {
                unit_token_ids.push(next_id);
                unit_hidden_rows.push(last_hidden_row(&hidden));
            }
            if is_turn_eos {
                break;
            }
        }

        if self.config.slot_protocol
            && let Some(spoken_end) = self.tokens.ai_spoken_slot_end
        {
            let _ = self.feed_tokens(llm, &[spoken_end])?;
        }
        let _ = self.feed_tokens(llm, &[self.tokens.unit_end])?;
        self.unit_open = false;

        let text = if unit_token_ids.is_empty() {
            String::new()
        } else {
            tokenizer.decode(&unit_token_ids).unwrap_or_default()
        };

        if is_listen {
            self.state = DuplexState::Listening;
            return Ok(DuplexUnitOutput {
                unit_index,
                state: self.state,
                is_listen: true,
                end_of_turn: false,
                barge_in_triggered,
                p_speak,
                ls_decision,
                token_ids: Vec::new(),
                text: String::new(),
                audio_24k: self
                    .config
                    .generate_audio
                    .then(|| vec![0.0f32; TOKEN2WAV_SAMPLE_RATE as usize]),
                n_tts_tokens: 0,
                kv_evicted_tokens,
                kv_seq_len: self.kv_cache.seq_len(),
            });
        }

        self.state = if end_of_turn {
            DuplexState::Listening
        } else {
            DuplexState::Speaking
        };

        let mut n_tts_tokens = 0usize;
        let mut audio_24k = None;
        if self.config.generate_audio
            && let (Some(dec), Some(tts_state)) = (tts, self.tts_state.as_mut())
        {
            let is_first = !tts_state.started_audio();
            if is_first {
                self.pending_first_flush = true;
            }
            let hidden = if unit_hidden_rows.is_empty() {
                ops::zeros(&[1, 0, llm.hidden_size() as i32], Dtype::Float32)
            } else {
                let refs: Vec<&Array> = unit_hidden_rows.iter().collect();
                ops::concatenate_axis(&refs, 1)
            };
            let max_new = self.config.tts_sampling.max_new_tokens;
            let step_sampling = MiniCpmOTtsSampling {
                min_new_tokens: if end_of_turn || is_first { 0 } else { max_new },
                ..self.config.tts_sampling.clone()
            };
            let (codes, _hit_eos) = dec.generate_chunk_with_state(
                tts_state,
                &unit_token_ids,
                &hidden,
                end_of_turn,
                false,
                &step_sampling,
            )?;
            n_tts_tokens = codes.len();
            if let (Some(voc), Some(prompt), Some(stream)) =
                (t2w, voice_prompt, self.t2w_stream.as_mut())
            {
                let force_flush = self.pending_first_flush && !end_of_turn;
                audio_24k = stream.push_tokens(voc, prompt, &codes, end_of_turn, force_flush)?;
                if audio_24k.is_some() || end_of_turn {
                    self.pending_first_flush = false;
                }
            }
            if end_of_turn {
                tts_state.reset(dec);
                if let Some(stream) = self.t2w_stream.as_mut() {
                    stream.reset_turn();
                }
            }
        }

        Ok(DuplexUnitOutput {
            unit_index,
            state: self.state,
            is_listen: false,
            end_of_turn,
            barge_in_triggered,
            p_speak,
            ls_decision,
            token_ids: unit_token_ids,
            text,
            audio_24k,
            n_tts_tokens,
            kv_evicted_tokens,
            kv_seq_len: self.kv_cache.seq_len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_cache::kv_cache::KVCacheConfig;
    use std::collections::VecDeque;

    struct MockDuplexBackend {
        vocab: usize,
        hidden: usize,
        scripted: VecDeque<u32>,
        speak_id: u32,
        listen_id: u32,
        override_decision_prob: VecDeque<f32>,
    }

    impl DuplexLlmBackend for MockDuplexBackend {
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
            if let Some(p_speak) = self.override_decision_prob.pop_front() {
                logits[self.listen_id as usize] = 0.0;
                let logit_diff = (p_speak / (1.0 - p_speak).max(1e-6)).ln();
                logits[self.speak_id as usize] = logit_diff;
            } else if let Some(tok) = self.scripted.pop_front() {
                logits[tok as usize] = 10.0;
            }
            let logits_arr = Array::from_f32_slice(&logits, &[1, 1, self.vocab as i32]);
            let h = ops::zeros(&[1, l, self.hidden as i32], Dtype::Float32);
            Ok((h, logits_arr))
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

    fn mock_tokens() -> DuplexTokenTable {
        DuplexTokenTable {
            unit_start: 10,
            unit_end: 11,
            image_start: 12,
            image_end: 13,
            slice_start: 14,
            slice_end: 15,
            newline: Some(16),
            listen: 17,
            speak: 18,
            tts_bos: 19,
            tts_eos: 20,
            tts_pad: Some(21),
            chunk_eos: 22,
            chunk_tts_eos: Some(23),
            turn_eos: 24,
            interrupt: Some(25),
            user_video_slot_start: Some(26),
            user_video_slot_end: Some(27),
            user_audio_slot_start: Some(28),
            user_audio_slot_end: Some(29),
            ai_spoken_slot_start: Some(30),
            ai_spoken_slot_end: Some(31),
            ai_non_spoken_slot_start: Some(32),
            ai_non_spoken_slot_end: Some(33),
        }
    }

    #[test]
    fn duplex_tdm_listen_speak_barge_in_and_kv_surgery() {
        let tok = pmetal_data::tokenizer::testing::byte_level_bpe(
            &[],
            &["<|im_start|>", "<|im_end|>"],
            None,
        );
        let tokens = mock_tokens();
        let mut llm = MockDuplexBackend {
            vocab: 64,
            hidden: 8,
            scripted: VecDeque::new(),
            speak_id: tokens.speak,
            listen_id: tokens.listen,
            override_decision_prob: VecDeque::new(),
        };
        let cfg = MiniCpmODuplexConfig {
            generate_audio: false,
            greedy: true,
            speak_threshold: 0.3,
            kv_window: Some(KvSlidingWindowConfig {
                max_tokens: 24,
                sink_tokens: None,
                keep_recent: 10,
            }),
            max_kv_capacity: 128,
            ..Default::default()
        };
        let mut session = MiniCpmODuplexSession::new(&llm, tokens.clone(), cfg, 0, None, None)
            .expect("create session");
        let sink = session
            .prepare(&mut llm, &tok, None, Some("Hi"), None)
            .expect("prepare");
        assert!(sink > 0);
        assert_eq!(session.system_sink_len(), sink);

        // Unit 0: p_speak=0.1 <= 0.3 -> Listening.
        llm.override_decision_prob = VecDeque::from([0.0, 0.0, 0.1]); // <unit>, text, <ai_spoken_slot>
        let out0 = session
            .step_unit(
                &mut llm,
                &tok,
                None,
                None,
                None,
                None,
                None,
                DuplexUnitInput {
                    text: Some("a"),
                    ..Default::default()
                },
            )
            .expect("unit 0");
        assert!(out0.is_listen);
        assert_eq!(out0.state, DuplexState::Listening);
        assert_eq!(out0.ls_decision, LsDecisionKind::BinaryListen);
        assert!(out0.p_speak.expect("p_speak") < 0.3);

        // Unit 1: p_speak=0.8 > 0.3 -> Speaking, emits chunk_eos so turn stays open.
        llm.scripted = VecDeque::from([1, 2, tokens.chunk_eos]);
        let mut probs = vec![0.0f32; 3];
        probs[2] = 0.8;
        llm.override_decision_prob = VecDeque::from(probs);
        let out1 = session
            .step_unit(
                &mut llm,
                &tok,
                None,
                None,
                None,
                None,
                None,
                DuplexUnitInput {
                    text: Some("b"),
                    ..Default::default()
                },
            )
            .expect("unit 1");
        assert!(!out1.is_listen);
        assert!(!out1.end_of_turn);
        assert_eq!(out1.state, DuplexState::Speaking);
        assert_eq!(out1.ls_decision, LsDecisionKind::BinarySpeak);
        assert_eq!(out1.token_ids, vec![1, 2]);

        // Unit 2: turn still open -> BinaryLockedSpeak even when p_speak=0.05!
        llm.scripted = VecDeque::from([3, tokens.chunk_eos]);
        llm.override_decision_prob = VecDeque::from([0.0, 0.0, 0.05]);
        let out2 = session
            .step_unit(
                &mut llm,
                &tok,
                None,
                None,
                None,
                None,
                None,
                DuplexUnitInput {
                    text: Some("c"),
                    ..Default::default()
                },
            )
            .expect("unit 2");
        assert_eq!(out2.ls_decision, LsDecisionKind::BinaryLockedSpeak);
        assert_eq!(out2.state, DuplexState::Speaking);

        // Unit 3: barge-in interrupts speaking turn, p_speak=0.05 -> back to Listening!
        llm.scripted = VecDeque::new();
        llm.override_decision_prob = VecDeque::from([0.0, 0.0, 0.05]);
        let out3 = session
            .step_unit(
                &mut llm,
                &tok,
                None,
                None,
                None,
                None,
                None,
                DuplexUnitInput {
                    text: Some("d"),
                    barge_in: true,
                    ..Default::default()
                },
            )
            .expect("unit 3");
        assert!(out3.barge_in_triggered);
        assert!(out3.is_listen);
        assert_eq!(out3.state, DuplexState::Listening);
        assert_eq!(out3.ls_decision, LsDecisionKind::BinaryListen);
        assert!(out3.kv_evicted_tokens > 0 || session.maybe_trim_kv().expect("trim") > 0);
        assert!(session.kv_seq_len() >= sink);
    }

    #[test]
    #[ignore = "requires PMETAL_MINICPMO_DIR pointing to a local MiniCPM-o 5.5 snapshot"]
    fn real_minicpmo_duplex_components_smoke() {
        let dir_str = std::env::var("PMETAL_MINICPMO_DIR").expect("set PMETAL_MINICPMO_DIR");
        let dir = std::path::Path::new(&dir_str);
        let tokenizer = Tokenizer::from_model_dir(dir).expect("load tokenizer");
        let table = DuplexTokenTable::from_tokenizer(&tokenizer, true).expect("duplex tokens");
        assert_eq!(table.unit_start, 248_094);
        assert_eq!(table.listen, 248_102);
        assert_eq!(table.speak, 248_103);
        assert_eq!(table.ai_spoken_slot_start, Some(248_159));

        // Streaming audio encoder on 2x1s chunks of real user_audio.wav.
        let audio_enc = MiniCpmOAudioEncoder::load(dir).expect("load audio encoder");
        let wav_bytes =
            std::fs::read(dir.join("assets/user_audio.wav")).expect("read user_audio.wav");
        let wav = crate::stt::audio::clip_from_bytes(&wav_bytes, 10.0).expect("decode wav");
        let mut mel_proc = StreamingMelProcessor::new(80, 1000, Some(1035), 20, Some(30.0), 10.0)
            .expect("mel proc");
        let mut audio_cache = MiniCpmOAudioStreamCache::new(audio_enc.config.encoder_layers);
        let mut c0 = vec![0.0f32; 16_560];
        let copy_n = wav.len().min(16_560);
        c0[16_560 - copy_n..].copy_from_slice(&wav[..copy_n]);
        let mel0 = mel_proc
            .process(&c0, false)
            .expect("mel0")
            .expect("chunk 0 mel");
        let emb0 = audio_enc
            .encode_mel_streaming(
                &mel0,
                &mut audio_cache,
                StreamingAudioEncodeOptions {
                    use_extra_context: true,
                    prefix_extra_frames: 0,
                    suffix_extra_frames: 2,
                    cnn_min_length: None,
                },
            )
            .expect("emb0");
        assert_eq!(emb0.dim(2), 2048);

        let c1_end = (copy_n + 16_000).min(wav.len());
        let mut c1 = wav[copy_n.min(wav.len())..c1_end].to_vec();
        c1.resize(16_000, 0.0);
        let mel1 = mel_proc
            .process(&c1, false)
            .expect("mel1")
            .expect("chunk 1 mel");
        let emb1 = audio_enc
            .encode_mel_streaming(
                &mel1,
                &mut audio_cache,
                StreamingAudioEncodeOptions {
                    use_extra_context: true,
                    prefix_extra_frames: 2,
                    suffix_extra_frames: 2,
                    cnn_min_length: None,
                },
            )
            .expect("emb1");
        assert_eq!(emb1.dim(2), 2048);
        drop(audio_enc);

        // Two-chunk streaming Token2Wav with 3x4218 silence prefix + 30 ms seam notch + reset_turn.
        let vocoder_dir = dir.join("assets/token2wav_causal_vocoder");
        let t2w = Token2Wav::load(&vocoder_dir).expect("load Token2Wav");
        let prompt = t2w
            .prepare_prompt_file(dir.join("assets/ref_audio_en.wav"))
            .expect("prepare prompt");
        prompt.prompt_token.eval();
        let real_toks: Vec<u32> = prompt
            .prompt_token
            .as_slice::<i32>()
            .iter()
            .take(50)
            .map(|&x| x as u32)
            .collect();
        let mut stream =
            Token2WavStreamSession::new(T2wFlushPolicy::default(), t2w.flow.pre_lookahead_len)
                .expect("stream session");
        assert_eq!(stream.buffered_tokens(), &[4218, 4218, 4218]);
        let half = real_toks.len() / 2;
        let wav_a = stream
            .push_tokens(&t2w, &prompt, &real_toks[..half], false, true)
            .expect("stream chunk a")
            .expect("non-empty chunk a");
        let wav_b = stream
            .push_tokens(&t2w, &prompt, &real_toks[half..], true, false)
            .expect("stream chunk b")
            .expect("non-empty chunk b");
        assert!(wav_a.iter().all(|v| v.is_finite()) && !wav_a.is_empty());
        assert!(wav_b.iter().all(|v| v.is_finite()) && !wav_b.is_empty());
        stream.reset_turn();
        assert_eq!(stream.buffered_tokens(), &[4218, 4218, 4218]);
        assert!(!stream.turn_flushed());
        eprintln!(
            "real_minicpmo_duplex_components_smoke PASSED: emb0={:?} emb1={:?} wav_a={} wav_b={}",
            emb0.shape(),
            emb1.shape(),
            wav_a.len(),
            wav_b.len()
        );
    }
}
