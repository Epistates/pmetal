use super::*;

/// Event injected into `<input_event_slot>` at the start of an `FcDuplex` unit.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum FcInputEvent {
    /// Result returned from a completed tool call.
    ToolResponse {
        /// Identifier matching the invoked tool call.
        call_id: String,
        /// String or JSON-serialized response payload.
        content: String,
    },
    /// Notification that an asynchronous tool call has begun executing.
    ToolStarted {
        /// Identifier matching the invoked tool call.
        call_id: String,
    },
    /// Standalone external event message.
    StandaloneEvent {
        /// Event text payload.
        content: String,
    },
}

/// Completed span emitted inside `<ai_non_spoken_slot>`.
#[derive(Debug, Clone, PartialEq)]
pub enum FcClosedSpan {
    /// Completed `<think>...</think>` reasoning span.
    Think(String),
    /// Completed `<tool_call>...</tool_call>` parsed against active tool definitions.
    ToolCall(ParsedFcToolCall),
}

/// Configuration for [`FcDuplexSession`].
#[derive(Debug, Clone)]
pub struct FcDuplexConfig {
    /// Wire format for tool definitions and tool calls.
    pub tool_format: FcToolFormat,
    /// Enable FSM-backed constrained decoding.
    pub constrained_decoding: bool,
    /// `<|tts_pad|>` placement rules.
    pub tts_pad_protocol: TtsPadProtocol,
    /// Listen/speak gating mode.
    pub ls_decision_mode: LsDecisionMode,
    /// Binary softmax speak threshold (`0.3` default).
    pub speak_threshold: f32,
    /// Max spoken tokens per unit (`24` default in `cap_fc_duplex.py`).
    pub max_spoken_tokens: usize,
    /// Max non-spoken tokens per unit (`64` default to accommodate XML tool calls).
    pub max_non_spoken_tokens: usize,
    /// Greedy argmax decoding flag (`true` default in `cap_fc_duplex.py`).
    pub greedy: bool,
    /// Sampling temperature when `!greedy`.
    pub temperature: f32,
    /// Sampling top-k when `!greedy`.
    pub top_k: usize,
    /// Sampling top-p when `!greedy`.
    pub top_p: f32,
    /// Sign-safe repetition penalty.
    pub repetition_penalty: f32,
    /// Repetition penalty history window.
    pub repetition_window: usize,
    /// Generate streaming TTS/Token2Wav waveform chunks.
    pub generate_audio: bool,
    /// Number of audio mel bins (`80`).
    pub audio_num_mel_bins: usize,
    /// S3 TTS sampling configuration.
    pub tts_sampling: MiniCpmOTtsSampling,
    /// Token2Wav turn-start policy (defaults to [`T2wFlushPolicy::fc_duplex`]).
    pub t2w_policy: T2wFlushPolicy,
    /// Optional sliding-window KV surgery policy.
    pub kv_window: Option<KvSlidingWindowConfig>,
    /// Maximum allocated KV cache capacity.
    pub max_kv_capacity: usize,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
}

impl Default for FcDuplexConfig {
    fn default() -> Self {
        Self {
            tool_format: FcToolFormat::MiniCpm4Xml,
            constrained_decoding: true,
            tts_pad_protocol: TtsPadProtocol::Revised,
            ls_decision_mode: LsDecisionMode::Binary,
            speak_threshold: 0.3,
            max_spoken_tokens: 24,
            max_non_spoken_tokens: 64,
            greedy: true,
            temperature: 0.7,
            top_k: 100,
            top_p: 0.8,
            repetition_penalty: 1.05,
            repetition_window: 512,
            generate_audio: false,
            audio_num_mel_bins: 80,
            tts_sampling: MiniCpmOTtsSampling {
                temperature: 0.8,
                repetition_penalty: 1.05,
                max_new_tokens: 26,
                ..MiniCpmOTtsSampling::default()
            },
            t2w_policy: T2wFlushPolicy::fc_duplex(),
            kv_window: Some(KvSlidingWindowConfig::default()),
            max_kv_capacity: 16_384,
            seed: None,
        }
    }
}

/// Output produced by one complete dual-slot `FcDuplex` unit.
#[derive(Debug, Clone)]
pub struct FcUnitOutput {
    /// Zero-based unit index.
    pub unit_index: usize,
    /// Whether `<|listen|>` was chosen in the spoken slot.
    pub is_listen: bool,
    /// Whether `<|speak|>` was emitted in the spoken slot.
    pub is_speaking: bool,
    /// Binary probability `P(speak | listen, speak)` at decision step 0.
    pub p_speak: Option<f32>,
    /// Spoken text emitted during `<ai_spoken_slot>`.
    pub spoken_text: String,
    /// Spoken non-control token IDs emitted during `<ai_spoken_slot>`.
    pub spoken_token_ids: Vec<u32>,
    /// Whether `<|spoken_turn_eos|>` closed the spoken turn.
    pub end_of_turn: bool,
    /// Optional 24 kHz mono PCM chunk from Token2Wav.
    pub audio_24k: Option<Vec<f32>>,
    /// Number of S3 acoustic tokens generated.
    pub n_tts_tokens: usize,
    /// Raw token IDs emitted in `<ai_non_spoken_slot>`.
    pub non_spoken_ids: Vec<u32>,
    /// Reason the non-spoken slot closed (`"no_action"`, `"eos"`, `"abort"`, `"budget_reached"`).
    pub non_spoken_terminator: Option<String>,
    /// Completed `<think>` / `<tool_call>` spans closed in this unit.
    pub closed_spans: Vec<FcClosedSpan>,
    /// Whether barge-in was triggered prior to this unit.
    pub barge_in_triggered: bool,
    /// Tokens evicted by KV sliding-window surgery prior to this unit.
    pub kv_evicted_tokens: usize,
    /// Retained attention KV cache length after this unit.
    pub kv_seq_len: usize,
}

/// Dual-slot streaming function-calling duplex session (`cap_fc_duplex.py`).
pub struct FcDuplexSession {
    /// Resolved 47-key protocol token registry.
    pub registry: FcTokenRegistry,
    /// Session configuration.
    pub config: FcDuplexConfig,
    pub(super) tools: Vec<FcToolDef>,
    pub(super) kv_cache: KVCache,
    pub(super) mamba_cache: MambaCache,
    pub(super) canvas_pos: CanvasStreamPositions,
    pub(super) mel_processor: StreamingMelProcessor,
    pub(super) audio_stream_cache: MiniCpmOAudioStreamCache,
    pub(super) audio_buffer: Vec<f32>,
    pub(super) audio_chunk_idx: usize,
    pub(super) unit_index: usize,
    pub(super) system_sink_len: usize,
    pub(super) output_ids: Vec<u32>,
    pub(super) spoken_generated_tokens: Vec<u32>,
    pub(super) spoken_turn_open: bool,
    pub(super) current_unit_open: bool,
    pub(super) spoken_slot_open: bool,
    pub(super) non_spoken_slot_open: bool,
    pub(super) spoken_logits: Option<Vec<f32>>,
    pub(super) non_spoken_logits: Option<Vec<f32>>,
    pub(super) non_spoken_mode: Option<FcWrapper>,
    pub(super) think_buf: Vec<u32>,
    pub(super) tool_call_buf: Vec<u32>,
    pub(super) constrained: Option<FcConstrainedDecoder>,
    pub(super) tts_state: Option<MiniCpmOTtsSessionState>,
    pub(super) t2w_stream: Option<Token2WavStreamSession>,
    pub(super) rng: SplitMix64,
}

/// Output produced by [`FcDuplexSession::streaming_spoken_generate`].
#[derive(Debug, Clone)]
pub struct FcSpokenOutput {
    /// Whether `<|listen|>` was chosen.
    pub is_listen: bool,
    /// Whether `<|speak|>` was emitted.
    pub is_speaking: bool,
    /// Binary probability `P(speak | listen, speak)` at decision step 0.
    pub p_speak: Option<f32>,
    /// Spoken ordinary token IDs emitted in this unit.
    pub token_ids: Vec<u32>,
    /// Decoded spoken text.
    pub text: String,
    /// Whether `<|spoken_turn_eos|>` ended the turn.
    pub end_of_turn: bool,
    /// Synthesized 24 kHz mono PCM waveform chunk (or silence when listening).
    pub audio_24k: Option<Vec<f32>>,
    /// Number of S3 acoustic tokens generated by TTS.
    pub n_tts_tokens: usize,
}

impl FcDuplexSession {
    /// Create a fresh dual-slot `FcDuplexSession`.
    pub fn new(
        llm: &impl DuplexLlmBackend,
        registry: FcTokenRegistry,
        config: FcDuplexConfig,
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
        let constrained = if config.constrained_decoding {
            Some(FcConstrainedDecoder::new(
                registry.clone(),
                FcFsmConfig {
                    allow_multi_wrapper_per_slot: true,
                    tts_pad_protocol: config.tts_pad_protocol,
                },
            )?)
        } else {
            None
        };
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
            registry,
            rng: SplitMix64::from_seed(config.seed),
            config,
            tools: Vec::new(),
            kv_cache,
            mamba_cache,
            canvas_pos: CanvasStreamPositions::new(),
            mel_processor,
            audio_stream_cache: MiniCpmOAudioStreamCache::new(audio_encoder_layers),
            audio_buffer: Vec::new(),
            audio_chunk_idx: 0,
            unit_index: 0,
            system_sink_len: 0,
            output_ids: Vec::new(),
            spoken_generated_tokens: Vec::new(),
            spoken_turn_open: false,
            current_unit_open: false,
            spoken_slot_open: false,
            non_spoken_slot_open: false,
            spoken_logits: None,
            non_spoken_logits: None,
            non_spoken_mode: None,
            think_buf: Vec::new(),
            tool_call_buf: Vec::new(),
            constrained,
            tts_state,
            t2w_stream,
        })
    }

    /// Active tool definitions bound to this session.
    pub fn tools(&self) -> &[FcToolDef] {
        &self.tools
    }

    /// Current retained KV cache length.
    pub fn kv_seq_len(&self) -> usize {
        self.kv_cache.seq_len()
    }

    /// Recorded system-prompt sink length protected during KV surgery.
    pub fn system_sink_len(&self) -> usize {
        self.system_sink_len
    }

    /// Recorded audit token stream emitted so far.
    pub fn output_ids(&self) -> &[u32] {
        &self.output_ids
    }

    pub(super) fn feed_embeddings(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        embeds: &Array,
        positions: &Array,
    ) -> Result<(Array, Array)> {
        llm.forward_embeddings(embeds, positions, &mut self.kv_cache, &mut self.mamba_cache)
    }

    pub(super) fn feed_ids(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        ids: &[u32],
    ) -> Result<(Array, Array)> {
        self.output_ids.extend_from_slice(ids);
        let embeds = llm.embed_tokens(ids)?;
        let pos = self.canvas_pos.text(ids.len());
        self.feed_embeddings(llm, &embeds, &pos.array())
    }

    pub(super) fn encode_ordinary(&self, tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let ids = tokenizer
            .encode(text)
            .map_err(|e| SpeechError::Config(format!("ordinary encode failed: {e}")))?;
        Ok(ids)
    }

    pub(super) fn event_ids(
        &self,
        tokenizer: &Tokenizer,
        events: &[FcInputEvent],
    ) -> Result<Vec<u32>> {
        use FcSpecialTokenKey as K;
        if events.is_empty() {
            return Ok(Vec::new());
        }
        let mut ids = vec![self.registry.id(K::InputEventSlotStart)?];
        for ev in events {
            match ev {
                FcInputEvent::StandaloneEvent { content } => {
                    ids.push(self.registry.id(K::StandaloneEventStart)?);
                    ids.extend(self.encode_ordinary(tokenizer, content)?);
                    ids.push(self.registry.id(K::StandaloneEventEnd)?);
                }
                FcInputEvent::ToolStarted { call_id } => {
                    ids.push(self.registry.id(K::ToolResponseEventStart)?);
                    ids.push(self.registry.id(K::ToolCallIdStart)?);
                    ids.extend(self.encode_ordinary(tokenizer, call_id)?);
                    ids.push(self.registry.id(K::ToolCallIdEnd)?);
                    ids.push(self.registry.id(K::ToolStarted)?);
                    ids.push(self.registry.id(K::ToolResponseEventEnd)?);
                }
                FcInputEvent::ToolResponse { call_id, content } => {
                    ids.push(self.registry.id(K::ToolResponseEventStart)?);
                    ids.push(self.registry.id(K::ToolCallIdStart)?);
                    ids.extend(self.encode_ordinary(tokenizer, call_id)?);
                    ids.push(self.registry.id(K::ToolCallIdEnd)?);
                    ids.push(self.registry.id(K::ToolResponseStart)?);
                    ids.extend(self.encode_ordinary(tokenizer, content)?);
                    ids.push(self.registry.id(K::ToolResponseEnd)?);
                    ids.push(self.registry.id(K::ToolResponseEventEnd)?);
                }
            }
        }
        ids.push(self.registry.id(K::InputEventSlotEnd)?);
        Ok(ids)
    }

    /// Prefill system instructions, optional reference voice audio, and OpenAI tool
    /// definitions into the dual-slot session.
    pub fn prepare(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
        audio_enc: Option<&MiniCpmOAudioEncoder>,
        system_prompt: Option<&str>,
        ref_audio_16k: Option<&[f32]>,
        tools: &[FcToolDef],
    ) -> Result<usize> {
        use FcSpecialTokenKey as K;
        self.tools = tools.to_vec();
        let sys_text = system_prompt.unwrap_or(
            "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second.",
        );
        let mut prefix_ids = vec![self.registry.id(K::ImStart)?];
        prefix_ids.extend(self.encode_ordinary(tokenizer, "system\n")?);
        prefix_ids.extend(self.encode_ordinary(tokenizer, sys_text)?);
        if ref_audio_16k.is_some_and(|a| !a.is_empty()) {
            prefix_ids.push(self.registry.id(K::AudioStart)?);
        }
        let _ = self.feed_ids(llm, &prefix_ids)?;

        if let Some(wav) = ref_audio_16k
            && !wav.is_empty()
            && let Some(enc) = audio_enc
        {
            let wav_arr = Array::from_f32_slice(wav, &[wav.len() as i32]);
            let feat = enc.encode_waveform(&wav_arr)?;
            let n_tok = feat.dim(1) as usize;
            let ap = self.registry.id(K::AudioPlaceholder)?;
            self.output_ids.extend(std::iter::repeat_n(ap, n_tok));
            let pos = self.canvas_pos.text(n_tok);
            let _ = self.feed_embeddings(llm, &feat, &pos.array())?;
        }

        let mut suffix_ids = Vec::new();
        if ref_audio_16k.is_some_and(|a| !a.is_empty()) {
            suffix_ids.push(self.registry.id(K::AudioEnd)?);
        }
        if !tools.is_empty() {
            let block = render_tool_system_block(tools, self.config.tool_format)?;
            suffix_ids.extend(self.encode_ordinary(tokenizer, &block)?);
        }
        suffix_ids.push(self.registry.id(K::ImEnd)?);
        let _ = self.feed_ids(llm, &suffix_ids)?;
        self.system_sink_len = self.kv_cache.seq_len();
        Ok(self.system_sink_len)
    }

    /// Run sliding-window KV surgery when cache length exceeds `kv_window.max_tokens`.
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

    /// Interrupt an active speaking turn and reset TTS / Token2Wav turn state.
    pub fn trigger_barge_in(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tts: Option<&MiniCpmOTtsDecoder>,
    ) -> Result<bool> {
        let was_active = self.spoken_turn_open || self.current_unit_open;
        if self.current_unit_open {
            self.finalize_unit(llm)?;
        }
        self.spoken_turn_open = false;
        if let (Some(st), Some(dec)) = (self.tts_state.as_mut(), tts) {
            st.reset(dec);
        }
        if let Some(stream) = self.t2w_stream.as_mut() {
            stream.reset_turn();
        }
        Ok(was_active)
    }

    pub(super) fn feed_video_frame(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
        vision: &MiniCpmOVisionModel,
        frame: &MiniCpmProcessedImage,
    ) -> Result<()> {
        use FcSpecialTokenKey as K;
        let _ = self.feed_ids(llm, &[self.registry.id(K::UserVideoSlotStart)?])?;
        let slice_features = vision.encode_images(std::slice::from_ref(frame))?;
        let target_sizes: Vec<[usize; 2]> = frame.patches.iter().map(|p| p.target_size).collect();
        let (rows, cols) = frame.grid.map_or((0, 0), |[c, r]| (r, c));
        let newline_id = tokenizer
            .encode("\n")
            .ok()
            .and_then(|ids| ids.first().copied());
        let emit_row_sep = newline_id.is_some() && slice_features.len() > 1;
        let spec = CanvasImageSpec::from_slice_features(
            &slice_features,
            &target_sizes,
            rows,
            cols,
            emit_row_sep,
        )?;
        let img_s = self.registry.id(K::ImageStart)?;
        let img_e = self.registry.id(K::ImageEnd)?;
        let img_p = self.registry.id(K::ImagePlaceholder)?;
        let sl_s = self.registry.id(K::SliceStart)?;
        let sl_e = self.registry.id(K::SliceEnd)?;
        let mut parts = Vec::with_capacity(spec.num_tokens());
        parts.push(llm.embed_tokens(&[img_s])?);
        self.output_ids.push(img_s);
        parts.push(slice_features[0].reshape(&[
            1,
            slice_features[0].dim(0),
            slice_features[0].dim(1),
        ]));
        self.output_ids.extend(std::iter::repeat_n(
            img_p,
            slice_features[0].dim(0) as usize,
        ));
        parts.push(llm.embed_tokens(&[img_e])?);
        self.output_ids.push(img_e);
        let extra = slice_features.len().saturating_sub(1);
        for (k, feat) in slice_features[1..].iter().enumerate() {
            parts.push(llm.embed_tokens(&[sl_s])?);
            self.output_ids.push(sl_s);
            parts.push(feat.reshape(&[1, feat.dim(0), feat.dim(1)]));
            self.output_ids
                .extend(std::iter::repeat_n(img_p, feat.dim(0) as usize));
            parts.push(llm.embed_tokens(&[sl_e])?);
            self.output_ids.push(sl_e);
            if emit_row_sep
                && cols > 0
                && (k + 1) % cols == 0
                && k + 1 < extra
                && let Some(nl) = newline_id
            {
                parts.push(llm.embed_tokens(&[nl])?);
                self.output_ids.push(nl);
            }
        }
        let refs: Vec<&Array> = parts.iter().collect();
        let group_emb = ops::concatenate_axis(&refs, 1);
        let pos = self.canvas_pos.image(&spec)?;
        let _ = self.feed_embeddings(llm, &group_emb, &pos.array())?;
        let _ = self.feed_ids(llm, &[self.registry.id(K::UserVideoSlotEnd)?])?;
        Ok(())
    }

    pub(super) fn feed_audio_streaming(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        audio_enc: &MiniCpmOAudioEncoder,
        audio_16k: &[f32],
    ) -> Result<()> {
        use FcSpecialTokenKey as K;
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
            return Ok(());
        }
        let chunk = self.audio_buffer[..need_samples].to_vec();
        let Some(mel) = self.mel_processor.process(&chunk, false)? else {
            return Ok(());
        };
        let opts = StreamingAudioEncodeOptions {
            use_extra_context: true,
            prefix_extra_frames: if self.audio_chunk_idx == 0 { 0 } else { 2 },
            suffix_extra_frames: 2,
            cnn_min_length: None,
        };
        let emb = audio_enc.encode_mel_streaming(&mel, &mut self.audio_stream_cache, opts)?;
        let n_audio = emb.dim(1) as usize;
        let _ = self.feed_ids(llm, &[self.registry.id(K::UserAudioSlotStart)?])?;
        let ap = self.registry.id(K::AudioPlaceholder)?;
        self.output_ids.extend(std::iter::repeat_n(ap, n_audio));
        let pos = self.canvas_pos.text(n_audio);
        let _ = self.feed_embeddings(llm, &emb, &pos.array())?;
        let _ = self.feed_ids(llm, &[self.registry.id(K::UserAudioSlotEnd)?])?;
        let consumed = if self.audio_chunk_idx == 0 {
            self.mel_processor.first_chunk_samples
        } else {
            self.mel_processor.chunk_samples
        }
        .min(self.audio_buffer.len());
        self.audio_buffer.drain(..consumed);
        self.audio_chunk_idx += 1;
        Ok(())
    }

    /// Open a new unit and prefill video, audio, text, and tool response events,
    /// leaving `<ai_spoken_slot>` open with decision logits ready.
    #[allow(clippy::too_many_arguments)]
    pub fn streaming_prefill(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
        vision: Option<&MiniCpmOVisionModel>,
        audio_enc: Option<&MiniCpmOAudioEncoder>,
        audio_16k: Option<&[f32]>,
        frame: Option<&MiniCpmProcessedImage>,
        events: &[FcInputEvent],
    ) -> Result<()> {
        use FcSpecialTokenKey as K;
        if self.current_unit_open {
            self.finalize_unit(llm)?;
        }
        let _ = self.feed_ids(llm, &[self.registry.id(K::UnitStart)?])?;
        self.current_unit_open = true;
        if let (Some(vis), Some(f)) = (vision, frame) {
            self.feed_video_frame(llm, tokenizer, vis, f)?;
        }
        if let (Some(enc), Some(wav)) = (audio_enc, audio_16k)
            && !wav.is_empty()
        {
            self.feed_audio_streaming(llm, enc, wav)?;
        }
        if !events.is_empty() {
            let ev_ids = self.event_ids(tokenizer, events)?;
            let _ = self.feed_ids(llm, &ev_ids)?;
        }
        let (_, logits) = self.feed_ids(llm, &[self.registry.id(K::AiSpokenSlotStart)?])?;
        self.spoken_logits = Some(last_logits_f32(&logits));
        self.spoken_slot_open = true;
        Ok(())
    }
}
