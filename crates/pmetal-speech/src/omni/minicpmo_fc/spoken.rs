use super::*;

impl FcDuplexSession {
    /// Decode the `<ai_spoken_slot>` track for the currently open unit.
    #[allow(clippy::too_many_arguments)]
    pub fn streaming_spoken_generate(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
        tts: Option<&MiniCpmOTtsDecoder>,
        t2w: Option<&Token2Wav>,
        voice_prompt: Option<&VoicePromptCache>,
    ) -> Result<FcSpokenOutput> {
        use FcSpecialTokenKey as K;
        let Some(mut logits) = self.spoken_logits.take() else {
            return Err(SpeechError::Config(
                "spoken slot is not open; call streaming_prefill first".into(),
            ));
        };
        let listen_id = self.registry.id(K::Listen)?;
        let speak_id = self.registry.id(K::Speak)?;
        let tts_pad_id = self.registry.id(K::TtsPad)?;
        let slot_eos_id = self.registry.id(K::SpokenSlotEos)?;
        let turn_eos_id = self.registry.id(K::SpokenTurnEos)?;
        let slot_end_id = self.registry.id(K::AiSpokenSlotEnd)?;
        let turn_open_at_start = self.spoken_turn_open;

        let mut is_listen = false;
        let mut is_speaking = false;
        let mut end_of_turn = false;
        let mut terminated = false;
        let mut p_speak = None;
        let mut text_ids = Vec::new();
        let mut hidden_rows: Vec<Array> = Vec::new();

        for step in 0..self.config.max_spoken_tokens.max(1) {
            if step == 0 {
                p_speak = Some(speak_probability(&logits, listen_id, speak_id));
            }
            let forced = if let Some(c) = self.constrained.as_mut() {
                c.step(&self.output_ids, &mut logits)?
            } else {
                None
            };
            let tid = if step == 0 && self.config.ls_decision_mode == LsDecisionMode::Binary {
                if turn_open_at_start {
                    if self.config.tts_pad_protocol == TtsPadProtocol::Legacy
                        && logits
                            .get(tts_pad_id as usize)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY)
                            > logits
                                .get(speak_id as usize)
                                .copied()
                                .unwrap_or(f32::NEG_INFINITY)
                    {
                        tts_pad_id
                    } else {
                        speak_id
                    }
                } else if p_speak.unwrap_or(0.0) > self.config.speak_threshold {
                    speak_id
                } else {
                    listen_id
                }
            } else if let Some(fid) = forced {
                fid
            } else {
                sample_duplex_token(
                    &logits,
                    self.config.greedy,
                    self.config.temperature,
                    self.config.top_k,
                    self.config.top_p,
                    if step == 0 {
                        1.0
                    } else {
                        self.config.repetition_penalty
                    },
                    self.config.repetition_window,
                    &self.spoken_generated_tokens,
                    &[],
                    &mut self.rng,
                )
            };

            if tid == slot_end_id {
                terminated = true;
                break;
            }
            if tid == speak_id {
                self.spoken_turn_open = true;
                is_speaking = true;
            } else if tid == turn_eos_id {
                self.spoken_turn_open = false;
                end_of_turn = true;
            } else if tid == listen_id {
                is_listen = true;
            }
            let is_ord = self.registry.is_ordinary_token_id(tid);
            if is_ord {
                text_ids.push(tid);
                self.spoken_generated_tokens.push(tid);
            }
            let (hidden, next_logits) = self.feed_ids(llm, &[tid])?;
            logits = last_logits_f32(&next_logits);
            if is_speaking && is_ord {
                hidden_rows.push(last_hidden_row(&hidden));
            }
            let legacy_pad_term =
                self.config.tts_pad_protocol == TtsPadProtocol::Legacy && tid == tts_pad_id;
            if tid == slot_eos_id || tid == turn_eos_id || tid == listen_id || legacy_pad_term {
                terminated = true;
                break;
            }
        }

        let mut close_ids = Vec::new();
        if end_of_turn || !terminated {
            close_ids.push(slot_eos_id);
        }
        close_ids.push(slot_end_id);
        let _ = self.feed_ids(llm, &close_ids)?;
        self.spoken_slot_open = false;

        let text = if text_ids.is_empty() {
            String::new()
        } else {
            tokenizer.decode(&text_ids).unwrap_or_default()
        };

        let mut n_tts_tokens = 0usize;
        let mut audio_24k = None;
        if self.config.generate_audio
            && (!hidden_rows.is_empty() || end_of_turn)
            && let (Some(dec), Some(tts_state)) = (tts, self.tts_state.as_mut())
        {
            let hidden = if hidden_rows.is_empty() {
                ops::zeros(&[1, 0, llm.hidden_size() as i32], Dtype::Float32)
            } else {
                let refs: Vec<&Array> = hidden_rows.iter().collect();
                ops::concatenate_axis(&refs, 1)
            };
            let is_first = !tts_state.started_audio();
            let max_new = self.config.tts_sampling.max_new_tokens;
            let step_sampling = MiniCpmOTtsSampling {
                min_new_tokens: if end_of_turn || is_first { 0 } else { max_new },
                ..self.config.tts_sampling.clone()
            };
            let (codes, _hit_eos) = dec.generate_chunk_with_state(
                tts_state,
                &text_ids,
                &hidden,
                end_of_turn,
                false,
                &step_sampling,
            )?;
            n_tts_tokens = codes.len();
            if let (Some(voc), Some(prompt), Some(stream)) =
                (t2w, voice_prompt, self.t2w_stream.as_mut())
            {
                audio_24k = stream.push_tokens(voc, prompt, &codes, end_of_turn, false)?;
            }
            if end_of_turn {
                tts_state.reset(dec);
                if let Some(stream) = self.t2w_stream.as_mut() {
                    stream.reset_turn();
                }
            }
        } else if is_listen && self.config.generate_audio {
            audio_24k = Some(vec![0.0f32; TOKEN2WAV_SAMPLE_RATE as usize]);
        }

        Ok(FcSpokenOutput {
            is_listen,
            is_speaking,
            p_speak,
            token_ids: text_ids,
            text,
            end_of_turn,
            audio_24k,
            n_tts_tokens,
        })
    }

    /// Decode the `<ai_non_spoken_slot>` track (`no_action`, `<think>`, `<tool_call>`).
    pub fn streaming_non_spoken_generate(
        &mut self,
        llm: &mut impl DuplexLlmBackend,
        tokenizer: &Tokenizer,
    ) -> Result<(Vec<u32>, Option<String>, Vec<FcClosedSpan>)> {
        use FcSpecialTokenKey as K;
        if !self.non_spoken_slot_open {
            let (_, logits) = self.feed_ids(llm, &[self.registry.id(K::AiNonSpokenSlotStart)?])?;
            self.non_spoken_logits = Some(last_logits_f32(&logits));
            self.non_spoken_slot_open = true;
        }
        let no_action = self.registry.id(K::NoAction)?;
        let ns_eos = self.registry.id(K::NonSpokenEos)?;
        let ns_abort = self.registry.id(K::NonSpokenAbort)?;
        let ns_budget = self.registry.id(K::NonSpokenBudgetReached)?;
        let ns_end = self.registry.id(K::AiNonSpokenSlotEnd)?;
        let think_s = self.registry.id(K::ThinkStart)?;
        let think_e = self.registry.id(K::ThinkEnd)?;
        let tc_s = self.registry.id(K::ToolCallStart)?;
        let tc_e = self.registry.id(K::ToolCallEnd)?;

        let mut ns_ids = Vec::new();
        let mut spans = Vec::new();
        let mut reason = None;
        let mut terminated = false;

        for _ in 0..self.config.max_non_spoken_tokens.max(1) {
            let mut logits = self.non_spoken_logits.take().unwrap_or_default();
            let forced = if let Some(c) = self.constrained.as_mut() {
                c.step(&self.output_ids, &mut logits)?
            } else {
                None
            };
            let tid = if let Some(fid) = forced {
                fid
            } else {
                let in_think = self.non_spoken_mode == Some(FcWrapper::Think);
                sample_duplex_token(
                    &logits,
                    self.config.greedy,
                    self.config.temperature,
                    self.config.top_k,
                    self.config.top_p,
                    if in_think {
                        self.config.repetition_penalty
                    } else {
                        1.0
                    },
                    self.config.repetition_window,
                    &self.think_buf,
                    &[],
                    &mut self.rng,
                )
            };
            if tid == ns_end {
                terminated = true;
                reason = Some("eos".to_string());
                break;
            }
            ns_ids.push(tid);
            if self.non_spoken_mode.is_none() {
                if tid == think_s {
                    self.non_spoken_mode = Some(FcWrapper::Think);
                    self.think_buf.clear();
                } else if tid == tc_s {
                    self.non_spoken_mode = Some(FcWrapper::ToolCall);
                    self.tool_call_buf.clear();
                }
            } else if self.non_spoken_mode == Some(FcWrapper::Think) {
                if tid == think_e {
                    let txt = tokenizer.decode(&self.think_buf).unwrap_or_default();
                    spans.push(FcClosedSpan::Think(txt));
                    self.non_spoken_mode = None;
                } else if self.registry.is_ordinary_token_id(tid) {
                    self.think_buf.push(tid);
                }
            } else if self.non_spoken_mode == Some(FcWrapper::ToolCall) {
                if tid == tc_e {
                    let wire = tokenizer.decode(&self.tool_call_buf).unwrap_or_default();
                    let parsed =
                        safe_deserialize_tool_call(&wire, &self.tools, self.config.tool_format);
                    spans.push(FcClosedSpan::ToolCall(parsed));
                    self.non_spoken_mode = None;
                } else if self.registry.is_ordinary_token_id(tid) {
                    self.tool_call_buf.push(tid);
                }
            }
            let (_, next_logits) = self.feed_ids(llm, &[tid])?;
            self.non_spoken_logits = Some(last_logits_f32(&next_logits));
            if tid == no_action {
                terminated = true;
                reason = Some("no_action".to_string());
                break;
            }
            if tid == ns_eos {
                terminated = true;
                reason = Some("eos".to_string());
                break;
            }
            if tid == ns_abort {
                terminated = true;
                reason = Some("abort".to_string());
                break;
            }
        }
        if !terminated {
            let _ = self.feed_ids(llm, &[ns_budget])?;
            reason = Some("budget_reached".to_string());
        }
        let _ = self.feed_ids(llm, &[ns_end])?;
        self.non_spoken_slot_open = false;
        Ok((ns_ids, reason, spans))
    }

    /// Close any open slot and emit `</unit>` to finish the active unit.
    pub fn finalize_unit(&mut self, llm: &mut impl DuplexLlmBackend) -> Result<()> {
        use FcSpecialTokenKey as K;
        if !self.current_unit_open {
            return Ok(());
        }
        if self.spoken_slot_open {
            let _ = self.feed_ids(llm, &[self.registry.id(K::AiSpokenSlotEnd)?])?;
            self.spoken_slot_open = false;
        }
        if self.non_spoken_slot_open {
            let _ = self.feed_ids(
                llm,
                &[
                    self.registry.id(K::NonSpokenBudgetReached)?,
                    self.registry.id(K::AiNonSpokenSlotEnd)?,
                ],
            )?;
            self.non_spoken_slot_open = false;
        }
        let _ = self.feed_ids(llm, &[self.registry.id(K::UnitEnd)?])?;
        self.current_unit_open = false;
        Ok(())
    }

    /// Execute one full dual-slot `FcDuplex` unit end-to-end.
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
        audio_16k: Option<&[f32]>,
        frame: Option<&MiniCpmProcessedImage>,
        events: &[FcInputEvent],
        barge_in: bool,
    ) -> Result<FcUnitOutput> {
        let kv_evicted_tokens = self.maybe_trim_kv()?;
        let barge_in_triggered = if barge_in {
            self.trigger_barge_in(llm, tts)?
        } else {
            false
        };
        let unit_index = self.unit_index;
        self.unit_index += 1;

        self.streaming_prefill(llm, tokenizer, vision, audio_enc, audio_16k, frame, events)?;
        let spoken = self.streaming_spoken_generate(llm, tokenizer, tts, t2w, voice_prompt)?;
        let (non_spoken_ids, non_spoken_terminator, closed_spans) =
            self.streaming_non_spoken_generate(llm, tokenizer)?;
        self.finalize_unit(llm)?;

        Ok(FcUnitOutput {
            unit_index,
            is_listen: spoken.is_listen,
            is_speaking: spoken.is_speaking,
            p_speak: spoken.p_speak,
            spoken_text: spoken.text,
            spoken_token_ids: spoken.token_ids,
            end_of_turn: spoken.end_of_turn,
            audio_24k: spoken.audio_24k,
            n_tts_tokens: spoken.n_tts_tokens,
            non_spoken_ids,
            non_spoken_terminator,
            closed_spans,
            barge_in_triggered,
            kv_evicted_tokens,
            kv_seq_len: self.kv_cache.seq_len(),
        })
    }
}
