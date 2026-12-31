use super::*;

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

    pub(super) fn feed_embeddings(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        embeds: &Array,
        positions: &Array,
    ) -> Result<(Array, Array)> {
        llm.forward_embeddings(embeds, positions, &mut self.kv_cache, &mut self.mamba_cache)
    }

    pub(super) fn feed_tokens(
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

    pub(super) fn feed_video_frames(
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

    pub(super) fn feed_audio_unit(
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
