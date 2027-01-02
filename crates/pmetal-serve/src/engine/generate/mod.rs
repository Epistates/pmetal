//! High-level generate, speculative decode, embedding, KV prefill, and streaming entry points.

#[allow(unused_imports)]
use super::*;

impl InferenceEngine {
    /// Run one request on the GPU, on the model thread. `on_token` sees each
    /// token as it is generated. Returns the run and when it started.
    pub(super) fn generate_on_model<E>(
        state: &mut EngineState,
        ctx: &GpuRequestContext,
        request: GpuRequest,
        label_logits: Option<(&[u32], &mut Vec<f32>)>,
        on_prompt_logprobs: impl FnOnce(Vec<TokenLogprobEntry>),
        mut on_token: E,
    ) -> ServeResult<(DecodeRun, Instant)>
    where
        E: FnMut(u32, Option<TokenLogprobEntry>) -> StepOutcome,
    {
        if request.input_ids.is_empty() {
            return Err(ServeError::BadRequest("the prompt is empty".into()));
        }
        state.flush_pending_decode();
        let (adapter_id, adapter_rev) = state.activate_adapter_with_binding(
            request.adapter.as_deref(),
            &ctx.prefix_cache,
            &ctx.active_adapter,
        )?;
        let multi_lora_active = state.adapters.is_multi_lora_active();
        let effective_salt = crate::adapters::effective_cache_salt(request.cache_salt, adapter_rev);
        let lora_batch = multi_lora_active.then(|| {
            if adapter_id == 0 {
                pmetal_runtime::compat::multi_lora::ActiveLoraBatch::all_base(1)
            } else {
                pmetal_runtime::compat::multi_lora::ActiveLoraBatch::homogeneous(1, adapter_id)
            }
        });
        let start = Instant::now();
        let media = match request.media.as_deref() {
            Some(media) => Some(Self::media_forward(
                state,
                &ctx.model_path,
                &request.input_ids,
                media,
            )?),
            None => None,
        };
        // Fast path: DirectMetalDecoder (single-CB zero-allocation dense Metal engine)
        // when eligible, with seamless fallback to MLX DynamicModel if unsupported or
        // if an error occurs before any token is emitted.
        let mut fallback_taint = crate::contracts::ProvenanceTaint::NONE;
        if let Some(decoder) = state.direct_metal.as_mut()
            && label_logits.is_none()
            && request.media.is_none()
            && request.adapter.is_none()
            && state.speculator.is_none()
            && request.constraint.is_none()
            && request.thinking_budget.is_none()
            && request.prompt_logprobs_top_n.is_none()
            && request.gen_config.logit_bias.is_empty()
            && (request.gen_config.repetition_penalty - 1.0).abs() < 1e-6
            && request.gen_config.frequency_penalty == 0.0
            && request.gen_config.presence_penalty == 0.0
            && request
                .input_ids
                .len()
                .saturating_add(request.gen_config.max_new_tokens)
                <= decoder.config().max_seq_len
        {
            match Self::generate_on_direct_metal(
                decoder,
                ctx.tokenizer.as_ref(),
                &request,
                start,
                &mut on_token,
            ) {
                Ok(run) => {
                    Self::record_cache_why(
                        request.cache_why.as_ref(),
                        pmetal_cache::prefix_cache::CacheWhy::Disabled,
                    );
                    return Ok((run, start));
                }
                Err((err, emitted_any)) => {
                    if emitted_any {
                        return Err(err);
                    }
                    tracing::warn!(
                        error = %err,
                        "DirectMetalDecoder failed before first token; seamlessly falling back to MLX DynamicModel"
                    );
                    fallback_taint.insert(crate::contracts::ProvenanceTaint::FALLBACK_PATH);
                }
            }
        }
        // A request the drafter can serve runs on it: the target's own tokens,
        // sooner. What it cannot (the target's per-token log-probabilities,
        // the prompt's, an image) takes the plain path below: the reply is the
        // same either way.
        if state.speculator.is_some()
            && label_logits.is_none()
            && request.media.is_none()
            && request.logprobs_top_n.is_none()
            && request.prompt_logprobs_top_n.is_none()
        {
            let mut spec_req = request;
            spec_req.cache_salt = effective_salt;
            return match lora_batch.as_ref() {
                Some(batch) => pmetal_runtime::compat::multi_lora::with_lora_batch(batch, || {
                    Self::generate_speculatively(state, ctx, spec_req, start, on_token)
                        .map_err(|e| pmetal_runtime::compat::Exception::custom(e.to_string()))
                })
                .map_err(|e| ServeError::Internal(e.to_string())),
                None => Self::generate_speculatively(state, ctx, spec_req, start, on_token),
            };
        }
        let model = &mut state.model;
        let (mut cache, mut mamba_cache) =
            Self::create_request_caches(model, &ctx.model_path, ctx.max_seq_len, ctx.cache_request);
        let max_tokens = request.gen_config.max_new_tokens;
        let stop_tokens = request.gen_config.stop_tokens.clone();
        let prefill_step_size = request.gen_config.prefill_step_size;
        let req_sampling_mode = crate::contracts::SamplingModeClass::classify(
            request.gen_config.temperature,
            request.gen_config.seed.is_some(),
            request.constraint.is_some(),
        );
        let mut sampler = request.gen_config.sampler(&request.input_ids);
        if let Some(budget) = request.thinking_budget {
            sampler = sampler.with_processor(
                crate::structured::ThinkingBudget::new(
                    ctx.tokenizer.as_ref(),
                    &request.input_ids,
                    budget,
                )
                .processor(),
            );
        }
        if let Some(constraint) = &request.constraint {
            sampler = sampler.with_processor(constraint.processor());
        }
        let paged_for_req = if adapter_rev.is_some() {
            None
        } else {
            Some(&ctx.paged_prefix)
        };
        let run_decode = || {
            Self::run_async_decode(
                model,
                &mut cache,
                &mut mamba_cache,
                &mut sampler,
                ctx.tokenizer.as_ref(),
                &request.input_ids,
                max_tokens,
                &stop_tokens,
                request.stop_sequences,
                request.logprobs_top_n,
                label_logits,
                request.prompt_logprobs_top_n,
                prefill_step_size,
                Some(&ctx.prefix_cache),
                paged_for_req,
                Some(&ctx.paged_prefix_counters),
                effective_salt,
                request.media_digest,
                request.cache_why.as_ref(),
                request.cached_tokens.as_ref(),
                media.as_ref(),
                start,
                on_prompt_logprobs,
                on_token,
            )
        };
        let mut run = match lora_batch.as_ref() {
            Some(batch) => pmetal_runtime::compat::multi_lora::with_lora_batch(batch, || {
                run_decode().map_err(|e| pmetal_runtime::compat::Exception::custom(e.to_string()))
            })
            .map_err(|e| ServeError::Internal(e.to_string()))?,
            None => run_decode()?,
        };
        let combined_taint = run.exactness.taint.merge(fallback_taint);
        run.exactness = crate::contracts::ExactnessCertificate::certify(
            crate::contracts::ServingEngineKind::Mlx,
            req_sampling_mode,
            combined_taint,
            None,
        );
        Ok((run, start))
    }

    /// Execute a single dense request directly through [`DirectMetalDecoder`]
    /// (single-CB `DispatchTable` replay on Metal with zero MLX lazy graph
    /// overhead). Returns `Err((err, emitted_any))` so callers can seamlessly
    /// fall back to MLX if failure occurred before emitting any token.
    fn generate_on_direct_metal<E>(
        decoder: &mut pmetal_models::direct_metal_engine::DirectMetalDecoder,
        tokenizer: &pmetal_data::Tokenizer,
        request: &GpuRequest,
        start: Instant,
        on_token: &mut E,
    ) -> Result<DecodeRun, (ServeError, bool)>
    where
        E: FnMut(u32, Option<TokenLogprobEntry>) -> StepOutcome,
    {
        use pmetal_models::direct_metal_engine::DirectSampleConfig;

        decoder.reset();
        let max_tokens = request.gen_config.max_new_tokens;
        let stop_tokens = &request.gen_config.stop_tokens;
        let mut stops = StopWindow::new(request.stop_sequences.clone());
        let dm_sample = DirectSampleConfig {
            temperature: if request.gen_config.do_sample {
                request.gen_config.temperature
            } else {
                0.0
            },
            top_k: request.gen_config.top_k,
            top_p: request.gen_config.top_p,
            min_p: request.gen_config.min_p,
            seed: request.gen_config.seed,
        };
        let greedy = dm_sample.temperature <= 0.0;
        let wants_logprobs = request.logprobs_top_n;

        let first_logits = decoder.prefill(&request.input_ids).map_err(|e| {
            (
                ServeError::Internal(format!("DirectMetal prefill: {e}")),
                false,
            )
        })?;

        let mut completion_tokens = 0usize;
        let mut first_token_time_ms: Option<f64> = None;
        let mut finish_reason: &'static str = "length";

        if max_tokens > 0 {
            let mut cur_tok = decoder
                .sample_logits_slice(&first_logits, &dm_sample)
                .map_err(|e| {
                    (
                        ServeError::Internal(format!("DirectMetal sample: {e}")),
                        false,
                    )
                })?;
            first_token_time_ms = Some(start.elapsed().as_secs_f64() * 1000.0);

            if stop_tokens.contains(&cur_tok) {
                finish_reason = "stop";
            } else {
                let first_lp = wants_logprobs
                    .map(|top_n| direct_logits_logprob(&first_logits, cur_tok, top_n));
                completion_tokens += 1;
                match on_token(cur_tok, first_lp) {
                    StepOutcome::Cancel => finish_reason = "cancelled",
                    StepOutcome::Continue => {
                        if stops.push(tokenizer, cur_tok).is_some() {
                            finish_reason = "stop";
                        } else {
                            for _ in 1..max_tokens {
                                let (next_tok, lp_entry) = if let Some(top_n) = wants_logprobs {
                                    let logits = decoder.decode_token(cur_tok).map_err(|e| {
                                        (
                                            ServeError::Internal(format!(
                                                "DirectMetal decode: {e}"
                                            )),
                                            true,
                                        )
                                    })?;
                                    let tok = decoder
                                        .sample_logits_slice(&logits, &dm_sample)
                                        .map_err(|e| {
                                            (
                                                ServeError::Internal(format!(
                                                    "DirectMetal sample: {e}"
                                                )),
                                                true,
                                            )
                                        })?;
                                    (tok, Some(direct_logits_logprob(&logits, tok, top_n)))
                                } else if greedy {
                                    let tok =
                                        decoder.decode_greedy_single_cb(cur_tok).map_err(|e| {
                                            (
                                                ServeError::Internal(format!(
                                                    "DirectMetal greedy decode: {e}"
                                                )),
                                                true,
                                            )
                                        })?;
                                    (tok, None)
                                } else {
                                    let tok = decoder
                                        .decode_token_sampled(cur_tok, &dm_sample)
                                        .map_err(|e| {
                                            (
                                                ServeError::Internal(format!(
                                                    "DirectMetal sampled decode: {e}"
                                                )),
                                                true,
                                            )
                                        })?;
                                    (tok, None)
                                };

                                if stop_tokens.contains(&next_tok) {
                                    finish_reason = "stop";
                                    break;
                                }
                                completion_tokens += 1;
                                match on_token(next_tok, lp_entry) {
                                    StepOutcome::Cancel => {
                                        finish_reason = "cancelled";
                                        break;
                                    }
                                    StepOutcome::Continue => {}
                                }
                                if stops.push(tokenizer, next_tok).is_some() {
                                    finish_reason = "stop";
                                    break;
                                }
                                cur_tok = next_tok;
                            }
                        }
                    }
                }
            }
        }

        let mut taint = crate::contracts::ProvenanceTaint::NONE;
        if format!("{:?}", decoder.config().kv_dtype) != "F32"
            && format!("{:?}", decoder.config().kv_dtype) != "F16"
        {
            taint.insert(crate::contracts::ProvenanceTaint::QUANTIZED_DEMOTION);
        }
        let sampling_mode = crate::contracts::SamplingModeClass::classify(
            dm_sample.temperature,
            dm_sample.seed.is_some(),
            false,
        );
        let exactness = crate::contracts::ExactnessCertificate::certify(
            crate::contracts::ServingEngineKind::DirectMetal,
            sampling_mode,
            taint,
            None,
        );
        Ok(DecodeRun {
            speculative: None,
            cached_prompt_tokens: 0,
            finish_reason,
            first_token_time_ms,
            completion_tokens,
            exactness,
        })
    }

    /// Decode `request` with the engine's drafter: the same sampler, stop
    /// tokens, stop sequences and cancellation as [`run_async_decode`]
    /// (the tokens come a round at a time, not one at a time), and the same
    /// tokens.
    ///
    /// [`run_async_decode`]: Self::run_async_decode
    pub(super) fn generate_speculatively<E>(
        state: &mut EngineState,
        ctx: &GpuRequestContext,
        request: GpuRequest,
        start: Instant,
        mut on_token: E,
    ) -> ServeResult<(DecodeRun, Instant)>
    where
        E: FnMut(u32, Option<TokenLogprobEntry>) -> StepOutcome,
    {
        use pmetal_runtime::inline_array::{GenerationStream, WiredLimit};

        let EngineState {
            model, speculator, ..
        } = state;
        let speculator = speculator
            .as_mut()
            .ok_or_else(|| ServeError::Internal("no drafter is loaded".into()))?;
        let _wired = WiredLimit::max();
        let _stream = GenerationStream::enter();

        let mut sampler = request.gen_config.sampler(&request.input_ids);
        if let Some(budget) = request.thinking_budget {
            sampler = sampler.with_processor(
                crate::structured::ThinkingBudget::new(
                    ctx.tokenizer.as_ref(),
                    &request.input_ids,
                    budget,
                )
                .processor(),
            );
        }
        if let Some(constraint) = &request.constraint {
            sampler = sampler.with_processor(constraint.processor());
        }
        let mut completion_tokens: usize = 0;
        let mut stops = StopWindow::new(request.stop_sequences);
        let mut first_token_time_ms: Option<f64> = None;
        let mut finish_reason: &'static str = "length";
        let mut cancelled = false;
        let tokenizer = ctx.tokenizer.as_ref();

        let base_cache = speculator.target_cache_config(model, ctx.max_seq_len);
        let selection = select_cache_mode_for_model(
            &base_cache,
            &ctx.model_path,
            model.num_parameters(),
            ctx.cache_request,
        );
        // Speculator's internal prefix cache helper does not carry per-tenant
        // salts or multimodal media digests; bypass prefix cache when either is
        // set so entries stay isolated.
        let spec_prefix_cache = (request.cache_salt == 0 && request.media_digest.is_none())
            .then_some(&*ctx.prefix_cache);
        let run = speculator
            .generate_with_options(
                model,
                &request.input_ids,
                &request.gen_config,
                sampler,
                selection.mode,
                spec_prefix_cache,
                |token| {
                    if first_token_time_ms.is_none() {
                        first_token_time_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                    }
                    // A stop token never arrives here: the drafter ends the
                    // generation at it, and says so in the run.
                    completion_tokens += 1;
                    if let StepOutcome::Cancel = on_token(token, None) {
                        cancelled = true;
                        return false;
                    }
                    // As in the plain path, the tokens that complete a stop
                    // sequence are kept: where the text is cut is the
                    // reply's business (see `crate::stop`).
                    if stops.push(tokenizer, token).is_some() {
                        finish_reason = "stop";
                        return false;
                    }
                    if completion_tokens.is_multiple_of(256) {
                        pmetal_runtime::inline_array::clear_cache();
                    }
                    true
                },
            )
            .map_err(ServeError::Model)?;
        pmetal_runtime::check_unobserved_error()
            .map_err(|e| ServeError::Internal(format!("speculative decoding: {e}")))?;

        let spec_why = if spec_prefix_cache.is_none() {
            pmetal_cache::prefix_cache::CacheWhy::Disabled
        } else if run.cached_prompt_tokens > 0 {
            pmetal_cache::prefix_cache::CacheWhy::Hit
        } else {
            pmetal_cache::prefix_cache::CacheWhy::NoPrefix
        };
        Self::record_cache_why(request.cache_why.as_ref(), spec_why);

        if run.stopped_by_token {
            finish_reason = "stop";
        }
        if cancelled {
            finish_reason = "cancelled";
        }
        let mut taint = crate::contracts::ProvenanceTaint::NONE;
        if !matches!(selection.mode, pmetal_cache::kv_cache::CacheMode::Standard) {
            taint.insert(crate::contracts::ProvenanceTaint::QUANTIZED_DEMOTION);
        }
        let sampling_mode = crate::contracts::SamplingModeClass::classify(
            request.gen_config.temperature,
            request.gen_config.seed.is_some(),
            request.constraint.is_some(),
        );
        let mut cert = crate::contracts::ExactnessCertificate::certify(
            crate::contracts::ServingEngineKind::MlxSpeculative,
            sampling_mode,
            taint,
            Some(speculator.kind().to_string()),
        );
        cert.partial_emits = completion_tokens;
        Ok((
            DecodeRun {
                speculative: Some(SpeculativeUsage {
                    drafted_tokens: run.drafted_tokens,
                    accepted_tokens: run.accepted_tokens,
                }),
                cached_prompt_tokens: run.cached_prompt_tokens,
                finish_reason,
                first_token_time_ms,
                completion_tokens,
                exactness: cert,
            },
            start,
        ))
    }

    /// Run one request on the GPU, on the model thread, streaming its tokens
    /// into `tx` and finishing with `Done` or `Error`. Stops early, without
    /// `Done`, when the receiver has gone.
    pub(super) fn stream_on_model(
        state: &mut EngineState,
        ctx: &GpuRequestContext,
        request: GpuRequest,
        tx: &tokio::sync::mpsc::Sender<TokenEvent>,
    ) {
        // A queued request may have timed out before the model was free.
        if tx.is_closed() {
            return;
        }
        let prompt_tokens = request.input_ids.len();

        let run = Self::generate_on_model(
            state,
            ctx,
            request,
            None,
            |scored| {
                // A client that has gone shows at the first token.
                let _ = send_bounded(tx, TokenEvent::PromptLogprobs(scored));
            },
            |token, logprob| {
                if !send_bounded(tx, TokenEvent::Token { id: token, logprob }) {
                    StepOutcome::Cancel
                } else {
                    StepOutcome::Continue
                }
            },
        );
        let (run, start) = match run {
            Ok(r) => r,
            Err(e) => {
                let _ = send_bounded(tx, TokenEvent::Error(e.to_string()));
                return;
            }
        };
        // If the client dropped mid-stream, nothing is listening for Done.
        if run.finish_reason == "cancelled" {
            return;
        }
        let metrics = RequestMetrics {
            cached_prompt_tokens: run.cached_prompt_tokens,
            speculative: run.speculative,
            exactness: run.exactness,
            ..Self::build_metrics(
                start,
                prompt_tokens,
                run.completion_tokens,
                run.first_token_time_ms,
            )
        };
        let _ = send_bounded(
            tx,
            TokenEvent::Done {
                finish_reason: run.finish_reason.to_string(),
                metrics,
                stripped_tokens: 0,
            },
        );
    }

    /// Generate tokens from input IDs (non-streaming).
    ///
    /// Returns `(generated_tokens, logprobs, finish_reason, metrics)`.
    ///
    /// `logprobs` is `Some(vec_with_one_entry_per_token)` when the caller
    /// set `params.logprobs_top_n` to `Some(n)` — the accelerated ANE/CPU
    /// paths cannot collect logprobs, and they only understand token-ID stop
    /// conditions, so they are bypassed whenever logprobs or raw text stop
    /// sequences are requested.
    pub async fn generate(
        &self,
        input_ids: &[u32],
        params: SamplingParams,
    ) -> ServeResult<(
        Vec<u32>,
        Option<Vec<TokenLogprobEntry>>,
        String,
        RequestMetrics,
    )> {
        self.generate_prompt(&PreparedPrompt::from_tokens(input_ids.to_vec()), params)
            .await
    }

    /// [`generate`](Self::generate) for a prepared prompt, which may carry
    /// images or videos (see [`prepare_chat`](Self::prepare_chat)).
    ///
    /// Runs through [`generate_streaming_prompt`](Self::generate_streaming_prompt)
    /// and collects its tokens, so the two cannot disagree; the stop
    /// sequences end the generation but the tokens that complete one are
    /// kept (see [`crate::stop`] for cutting the text).
    pub async fn generate_prompt(
        &self,
        prompt: &PreparedPrompt,
        params: SamplingParams,
    ) -> ServeResult<(
        Vec<u32>,
        Option<Vec<TokenLogprobEntry>>,
        String,
        RequestMetrics,
    )> {
        Self::validate_params(&params, self.max_seq_len)?;
        let wants_logprobs = params.logprobs_top_n.is_some();
        let mut rx = self.generate_streaming_prompt(prompt, params);
        let mut tokens = Vec::new();
        let mut logprobs = wants_logprobs.then(Vec::new);
        while let Some(event) = rx.recv().await {
            match event {
                TokenEvent::Token { id, logprob } => {
                    tokens.push(id);
                    if let (Some(all), Some(entry)) = (logprobs.as_mut(), logprob) {
                        all.push(entry);
                    }
                }
                TokenEvent::Done {
                    finish_reason,
                    metrics,
                    ..
                } => return Ok((tokens, logprobs, finish_reason, metrics)),
                TokenEvent::Error(message) => return Err(ServeError::Internal(message)),
                // Not reported here; a caller that wants them reads the stream.
                TokenEvent::PromptLogprobs(_) => {}
            }
        }
        Err(ServeError::Internal(
            "generation ended without a result".into(),
        ))
    }

    /// How this model embeds, as its sentence-transformers files say (or the
    /// defaults when it ships none): the pooling it was trained with, whether
    /// its vectors are unit length, and the longest input it takes.
    pub fn embedding_defaults(&self) -> EmbeddingDefaults {
        self.embedding.defaults
    }

    /// Tokenize `text` for embedding as the model's tokenizer does: its own
    /// post-processor adds the special tokens the model was trained with
    /// (`[CLS]`/`[SEP]` for BERT, the end-of-text token Qwen3-Embedding pools
    /// its last-token vector at, a BOS for models that take one).
    pub fn tokenize_for_embedding(&self, text: &str) -> ServeResult<Vec<u32>> {
        self.tokenizer
            .encode_with_special_tokens(text)
            .map_err(|e| ServeError::Tokenizer(e.to_string()))
    }

    /// Enable the unified block-paged RAM/SSD prefix cache with `config`.
    pub fn enable_paged_prefix_cache(
        &self,
        config: pmetal_cache::paged_prefix::PagedPrefixConfig,
    ) -> ServeResult<()> {
        let store = pmetal_cache::paged_prefix::PagedPrefixStore::open(config)
            .map_err(|e| ServeError::Internal(format!("paged prefix cache open: {e}")))?;
        let store_arc = Arc::new(Mutex::new(store));
        let mut guard = self.paged_prefix.lock().map_err(|_| ServeError::Busy)?;
        *guard = Some(Arc::clone(&store_arc));
        drop(guard);
        let ns = self
            .prefix_cache
            .lock()
            .ok()
            .map(|pc| pc.model_namespace().to_owned())
            .unwrap_or_default();
        let _ = self.model.submit(move |state| {
            if let Some(pump) = state.continuous.as_ref()
                && let Ok(mut pump) = pump.lock()
            {
                pump.set_paged_prefix(Some(store_arc), ns);
            }
        });
        Ok(())
    }

    /// Disable and drop the block-paged prefix cache (flushing any pending SSD spills).
    pub fn disable_paged_prefix_cache(&self) {
        if let Ok(mut guard) = self.paged_prefix.lock() {
            guard.take();
        }
        let _ = self.model.submit(|state| {
            if let Some(pump) = state.continuous.as_ref()
                && let Ok(mut pump) = pump.lock()
            {
                pump.set_paged_prefix(None, "");
            }
        });
    }

    /// Drain pending background SSD spills and persist the paged prefix `manifest.json`.
    pub fn flush_paged_prefix_cache(&self) {
        let store_arc = self.paged_prefix.lock().ok().and_then(|g| g.clone());
        if let Some(store_arc) = store_arc
            && let Ok(mut store) = store_arc.lock()
        {
            store.flush();
        }
    }

    /// Snapshot runtime statistics of the block-paged prefix cache, if enabled.
    pub fn paged_prefix_stats(&self) -> Option<pmetal_cache::paged_prefix::PagedPrefixStats> {
        let store_arc = self.paged_prefix.lock().ok().and_then(|g| g.clone())?;
        store_arc
            .lock()
            .ok()
            .map(|s| pmetal_cache::paged_prefix::PagedPrefixStore::stats(&s))
    }

    /// Cumulative lock-free `(ram_blocks, ssd_promoted_blocks)` counters scraped by Prometheus.
    pub fn paged_prefix_block_counters(&self) -> (u64, u64) {
        self.paged_prefix_counters.snapshot()
    }

    /// Record block-paged prefix hits served from RAM and promoted from SSD.
    pub fn record_paged_prefix_blocks(&self, ram_blocks: usize, ssd_promoted_blocks: usize) {
        self.paged_prefix_counters
            .record(ram_blocks, ssd_promoted_blocks);
    }

    /// Whether this engine can synthesize non-streaming spoken WAV output on
    /// chat completions (`modalities: ["text", "audio"]`).
    pub fn supports_minicpmo_audio_output(&self) -> bool {
        #[cfg(feature = "speech")]
        {
            matches!(self.vision, Vision::MiniCpmO { .. })
                && pmetal_models::architectures::minicpmo_vision::has_minicpmo_tts(&self.model_path)
                && self
                    .model_path
                    .join("assets/token2wav_causal_vocoder/flow.pt")
                    .is_file()
        }
        #[cfg(not(feature = "speech"))]
        {
            false
        }
    }

    /// Return MiniCPM-o's `<|tts_eos|>` stop token ID when present.
    pub fn minicpmo_tts_eos_token_id(&self) -> Option<u32> {
        let Vision::MiniCpmO { ref image_config } = self.vision else {
            return None;
        };
        MiniCpmSpecialTokenIds::from_tokenizer(&self.tokenizer, image_config)
            .ok()
            .and_then(|ids| ids.tts_eos_id)
    }

    /// Run a non-streaming MiniCPM-o 5.5 generation on the model thread,
    /// capturing final normalized decoder hidden states aligned 1-to-1 with
    /// spoken tokens, then synthesize 24 kHz mono PCM16 WAV bytes encoded as
    /// standard base64.
    ///
    /// Returns `(spoken_tokens, finish_reason, metrics, wav_base64)`.
    #[cfg(feature = "speech")]
    pub async fn generate_minicpmo_audio_reply(
        &self,
        prompt: &PreparedPrompt,
        params: &SamplingParams,
    ) -> ServeResult<(Vec<u32>, String, RequestMetrics, String)> {
        use base64::Engine as _;

        if !self.supports_minicpmo_audio_output() {
            return Err(ServeError::unsupported(
                "modalities",
                "this server generates text only",
            ));
        }
        Self::validate_params(params, self.max_seq_len)?;
        let mut audio_params = params.clone();
        if let Some(tts_eos) = self.minicpmo_tts_eos_token_id()
            && !audio_params.extra_stop_token_ids.contains(&tts_eos)
        {
            audio_params.extra_stop_token_ids.push(tts_eos);
        }
        let ctx = self.gpu_request_context();
        let request = self.gpu_request(prompt, audio_params);
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.model
            .submit(move |state| {
                let res = (|| -> ServeResult<(Vec<u32>, String, RequestMetrics, String)> {
                    if request.input_ids.is_empty() {
                        return Err(ServeError::BadRequest("the prompt is empty".into()));
                    }
                    state.flush_pending_decode();
                    let start = Instant::now();
                    let media = match request.media.as_deref() {
                        Some(m) => Some(Self::media_forward(
                            state,
                            &ctx.model_path,
                            &request.input_ids,
                            m,
                        )?),
                        None => None,
                    };
                    let (mut cache, mut mamba_cache) = Self::create_request_caches(
                        &state.model,
                        &ctx.model_path,
                        ctx.max_seq_len,
                        ctx.cache_request,
                    );
                    let max_tokens = request.gen_config.max_new_tokens;
                    let stop_tokens = request.gen_config.stop_tokens.clone();
                    let mut sampler = request.gen_config.sampler(&request.input_ids);
                    let qwen = state.model.as_qwen3_next_mut().ok_or_else(|| {
                        ServeError::Internal(
                            "MiniCPM-o audio output requires a Qwen3Next model".into(),
                        )
                    })?;

                    let (prefill_logits, next_pos) = match media.as_ref() {
                        Some(MediaForward::Qwen3_5 {
                            embeddings,
                            positions,
                            next_position,
                            ..
                        }) => {
                            let (_h, logits) = qwen.forward_embeddings(
                                embeddings,
                                positions,
                                Some(&mut cache),
                                mamba_cache.as_mut(),
                            )?;
                            (logits, *next_position)
                        }
                        _ => {
                            let ids_i32: Vec<i32> =
                                request.input_ids.iter().map(|&id| id as i32).collect();
                            let ids_arr =
                                Array::from_i32_slice_shaped(&ids_i32, &[1, ids_i32.len() as i32]);
                            let pos =
                                pmetal_models::architectures::minicpmo_vision::expand_1d_positions(
                                    request.input_ids.len(),
                                    0,
                                );
                            let emb = pmetal_runtime::compat::Module::forward(
                                &mut qwen.model.embed_tokens,
                                &ids_arr,
                            )?;
                            let (_h, logits) = qwen.forward_embeddings(
                                &emb,
                                &pos.array(),
                                Some(&mut cache),
                                mamba_cache.as_mut(),
                            )?;
                            (logits, pos.next_position)
                        }
                    };
                    let last_logits = pmetal_runtime::compat::ops::slice_axis(
                        &prefill_logits,
                        1,
                        prefill_logits.dim(1) - 1,
                        prefill_logits.dim(1),
                    )
                    .squeeze_axes(&[1]);

                    let mut spoken_tokens = Vec::new();
                    let mut hidden_rows: Vec<Array> = Vec::new();
                    let mut finish_reason = "length".to_string();
                    let mut first_token_ms: Option<f64> = None;

                    if max_tokens > 0 {
                        let mut cur_tok = sampler
                            .sample(&last_logits)
                            .try_item_u32()
                            .map_err(|e| ServeError::Internal(e.to_string()))?;
                        first_token_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                        if stop_tokens.contains(&cur_tok) {
                            finish_reason = "stop".to_string();
                        } else {
                            spoken_tokens.push(cur_tok);
                            let mut stopped = false;
                            let mut decode_step = 0i32;
                            for _ in 1..max_tokens {
                                let inp = Array::from_i32_slice_shaped(&[cur_tok as i32], &[1, 1]);
                                let at = Array::from_i32_slice(&[next_pos + decode_step]);
                                decode_step += 1;
                                let h = qwen.model.forward_with_cache_and_capture(
                                    &inp,
                                    None,
                                    Some(&mut cache),
                                    Some(&at),
                                    mamba_cache.as_mut(),
                                    None,
                                )?;
                                let logits = qwen.lm_head_forward(&h)?;
                                let row = h.squeeze_axes(&[1]);
                                let next_tok_arr = sampler.sample(&logits.squeeze_axes(&[1]));
                                row.eval();
                                let next_tok = next_tok_arr
                                    .try_item_u32()
                                    .map_err(|e| ServeError::Internal(e.to_string()))?;
                                hidden_rows.push(row);
                                if stop_tokens.contains(&next_tok) {
                                    finish_reason = "stop".to_string();
                                    stopped = true;
                                    break;
                                }
                                spoken_tokens.push(next_tok);
                                cur_tok = next_tok;
                            }
                            if !stopped {
                                let inp = Array::from_i32_slice_shaped(&[cur_tok as i32], &[1, 1]);
                                let at = Array::from_i32_slice(&[next_pos + decode_step]);
                                let h = qwen.model.forward_with_cache_and_capture(
                                    &inp,
                                    None,
                                    Some(&mut cache),
                                    Some(&at),
                                    mamba_cache.as_mut(),
                                    None,
                                )?;
                                let row = h.squeeze_axes(&[1]);
                                row.eval();
                                hidden_rows.push(row);
                            }
                        }
                    }

                    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
                    let completion_tokens = spoken_tokens.len();
                    let metrics = RequestMetrics {
                        first_token_latency_ms: first_token_ms.unwrap_or(total_ms),
                        total_latency_ms: total_ms,
                        tokens_per_second: if total_ms > 0.0 {
                            completion_tokens as f64 / (total_ms / 1000.0)
                        } else {
                            0.0
                        },
                        prompt_tokens: request.input_ids.len(),
                        cached_prompt_tokens: 0,
                        completion_tokens,
                        speculative: None,
                        exactness: crate::contracts::ExactnessCertificate::certify(
                            crate::contracts::ServingEngineKind::Mlx,
                            crate::contracts::SamplingModeClass::classify(
                                request.gen_config.temperature,
                                request.gen_config.seed.is_some(),
                                false,
                            ),
                            crate::contracts::ProvenanceTaint::NONE,
                            None,
                        ),
                    };

                    if spoken_tokens.is_empty() || hidden_rows.is_empty() {
                        return Err(ServeError::Internal(
                            "MiniCPM-o emitted no spoken tokens for audio synthesis".into(),
                        ));
                    }
                    let refs: Vec<&Array> = hidden_rows.iter().collect();
                    let hidden = pmetal_runtime::compat::ops::concatenate_axis(&refs, 0);
                    hidden.eval();

                    if state.minicpmo_tts.is_none() {
                        let tts = pmetal_speech::omni::minicpmo::MiniCpmOTtsDecoder::load(
                            &ctx.model_path,
                        )
                        .map_err(|e| ServeError::Internal(format!("TTS load failed: {e}")))?;
                        state.minicpmo_tts = Some(tts);
                    }
                    if state.minicpmo_token2wav.is_none() {
                        let vocoder_dir = ctx.model_path.join("assets/token2wav_causal_vocoder");
                        let ref_path = ctx.model_path.join("assets/ref_audio_en.wav");
                        if !ref_path.is_file() {
                            return Err(ServeError::Internal(format!(
                                "default MiniCPM-o reference audio '{}' not found",
                                ref_path.display()
                            )));
                        }
                        let t2w = pmetal_vocoder::token2wav::Token2Wav::load(&vocoder_dir)
                            .map_err(|e| {
                                ServeError::Internal(format!("Token2Wav load failed: {e}"))
                            })?;
                        let prompt_cache = t2w.prepare_prompt_file(&ref_path).map_err(|e| {
                            ServeError::Internal(format!("reference audio failed: {e}"))
                        })?;
                        state.minicpmo_token2wav = Some((t2w, prompt_cache));
                    }

                    let tts = state.minicpmo_tts.as_ref().expect("loaded above");
                    let sampling = pmetal_speech::omni::minicpmo::MiniCpmOTtsSampling {
                        seed: request.gen_config.seed,
                        ..Default::default()
                    };
                    let codes = tts
                        .generate_codes(&spoken_tokens, &hidden, &sampling)
                        .map_err(|e| ServeError::Internal(format!("TTS generation failed: {e}")))?;
                    let (t2w, prompt_cache) =
                        state.minicpmo_token2wav.as_ref().expect("loaded above");
                    let waveform = t2w
                        .synthesize(&codes, prompt_cache, 10)
                        .map_err(|e| ServeError::Internal(format!("Token2Wav failed: {e}")))?;
                    let pcm16: Vec<i16> = waveform
                        .iter()
                        .map(|&s| (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16)
                        .collect();
                    let wav_bytes = pmetal_vocoder::audio::write_wav_pcm16(
                        &pcm16,
                        pmetal_vocoder::token2wav::TOKEN2WAV_SAMPLE_RATE,
                    );
                    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(wav_bytes);
                    Ok((spoken_tokens, finish_reason, metrics, wav_b64))
                })();
                let _ = tx.send(res);
            })
            .map_err(|_| ServeError::Internal("model thread stopped".into()))?;
        rx.await
            .map_err(|_| ServeError::Internal("model thread dropped audio reply".into()))?
    }

    /// Whether this engine supports native MiniCPM-o 5.5 full-duplex `/v1/realtime` sessions.
    pub fn supports_minicpmo_realtime(&self) -> bool {
        #[cfg(feature = "speech")]
        {
            matches!(self.vision, Vision::MiniCpmO { .. })
                && pmetal_models::architectures::minicpmo_vision::has_minicpmo_audio_tower(
                    &self.model_path,
                )
        }
        #[cfg(not(feature = "speech"))]
        {
            false
        }
    }

    /// Open (or replace) a live MiniCPM-o 5.5 full-duplex session on the model thread.
    #[cfg(feature = "speech")]
    pub async fn realtime_open_session(
        &self,
        session_id: String,
        cfg: RealtimeSessionConfig,
    ) -> ServeResult<()> {
        if !self.supports_minicpmo_realtime() {
            return Err(ServeError::unsupported(
                "realtime",
                "this model does not support full-duplex audio/omni realtime sessions",
            ));
        }
        let ctx = self.gpu_request_context();
        let tokenizer = Arc::clone(&self.tokenizer);
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.model
            .submit(move |state| {
                let res = (|| -> ServeResult<()> {
                    state.flush_pending_decode();
                    if state.minicpmo_audio.is_none() {
                        let enc = pmetal_speech::omni::minicpmo::MiniCpmOAudioEncoder::load(
                            &ctx.model_path,
                        )
                        .map_err(|e| ServeError::Internal(format!("audio encoder load: {e}")))?;
                        state.minicpmo_audio = Some(enc);
                    }
                    if cfg.generate_audio
                        && pmetal_models::architectures::minicpmo_vision::has_minicpmo_tts(
                            &ctx.model_path,
                        )
                    {
                        if state.minicpmo_tts.is_none() {
                            let tts = pmetal_speech::omni::minicpmo::MiniCpmOTtsDecoder::load(
                                &ctx.model_path,
                            )
                            .map_err(|e| ServeError::Internal(format!("TTS load: {e}")))?;
                            state.minicpmo_tts = Some(tts);
                        }
                        if state.minicpmo_token2wav.is_none() {
                            let vocoder_dir =
                                ctx.model_path.join("assets/token2wav_causal_vocoder");
                            let ref_name = match cfg.voice.as_deref() {
                                Some("zh") => "assets/ref_audio_zh.wav",
                                _ => "assets/ref_audio_en.wav",
                            };
                            let ref_path = ctx.model_path.join(ref_name);
                            let fallback = ctx.model_path.join("assets/ref_audio_en.wav");
                            let chosen = if ref_path.is_file() {
                                ref_path
                            } else {
                                fallback
                            };
                            if vocoder_dir.join("flow.pt").is_file() && chosen.is_file() {
                                let t2w = pmetal_vocoder::token2wav::Token2Wav::load(&vocoder_dir)
                                    .map_err(|e| {
                                        ServeError::Internal(format!("Token2Wav load: {e}"))
                                    })?;
                                let cache_dir = std::env::temp_dir().join("pmetal_voice_prompts");
                                let prompt = t2w
                                    .prepare_prompt_file_cached(&chosen, &cache_dir)
                                    .map_err(|e| {
                                        ServeError::Internal(format!("voice prompt load: {e}"))
                                    })?;
                                state.minicpmo_token2wav = Some((t2w, prompt));
                            }
                        }
                    }

                    let audio_layers = state
                        .minicpmo_audio
                        .as_ref()
                        .map_or(0, |a| a.config.encoder_layers);
                    let qwen = state.model.as_qwen3_next_mut().ok_or_else(|| {
                        ServeError::Internal("MiniCPM-o realtime requires Qwen3Next".into())
                    })?;
                    let want_audio = cfg.generate_audio
                        && state.minicpmo_tts.is_some()
                        && state.minicpmo_token2wav.is_some();
                    let t2w_ref = state.minicpmo_token2wav.as_ref().map(|(t, _)| t);

                    let active = if let Ok(registry) =
                        pmetal_speech::omni::minicpmo_fc::FcTokenRegistry::from_tokenizer(
                            &tokenizer,
                        ) {
                        let fc_cfg = pmetal_speech::omni::minicpmo_fc::FcDuplexConfig {
                            speak_threshold: cfg.speak_threshold,
                            generate_audio: want_audio,
                            temperature: cfg.temperature,
                            max_spoken_tokens: cfg.max_tokens.unwrap_or(24),
                            max_kv_capacity: ctx.max_seq_len.min(16_384),
                            ..Default::default()
                        };
                        let mut session = pmetal_speech::omni::minicpmo_fc::FcDuplexSession::new(
                            qwen,
                            registry,
                            fc_cfg,
                            audio_layers,
                            state.minicpmo_tts.as_ref(),
                            t2w_ref,
                        )
                        .map_err(|e| ServeError::Internal(format!("FcDuplex init: {e}")))?;
                        let fc_tools: Vec<pmetal_speech::omni::minicpmo_fc::FcToolDef> = cfg
                            .tools
                            .iter()
                            .filter_map(|v| serde_json::from_value(v.clone()).ok())
                            .collect();
                        session
                            .prepare(
                                qwen,
                                &tokenizer,
                                state.minicpmo_audio.as_ref(),
                                cfg.instructions.as_deref(),
                                None,
                                &fc_tools,
                            )
                            .map_err(|e| ServeError::Internal(format!("FcDuplex prepare: {e}")))?;
                        MiniCpmOActiveRealtime::Fc(Box::new(session))
                    } else {
                        let tokens =
                            pmetal_speech::omni::minicpmo_duplex::DuplexTokenTable::from_tokenizer(
                                &tokenizer, false,
                            )
                            .map_err(|e| ServeError::Internal(format!("duplex tokens: {e}")))?;
                        let dx_cfg = pmetal_speech::omni::minicpmo_duplex::MiniCpmODuplexConfig {
                            speak_threshold: cfg.speak_threshold,
                            slot_protocol: false,
                            generate_audio: want_audio,
                            temperature: cfg.temperature,
                            max_new_speak_tokens_per_chunk: cfg.max_tokens.unwrap_or(20),
                            max_kv_capacity: ctx.max_seq_len.min(16_384),
                            ..Default::default()
                        };
                        let mut session =
                            pmetal_speech::omni::minicpmo_duplex::MiniCpmODuplexSession::new(
                                qwen,
                                tokens,
                                dx_cfg,
                                audio_layers,
                                state.minicpmo_tts.as_ref(),
                                t2w_ref,
                            )
                            .map_err(|e| ServeError::Internal(format!("duplex init: {e}")))?;
                        session
                            .prepare(
                                qwen,
                                &tokenizer,
                                state.minicpmo_audio.as_ref(),
                                cfg.instructions.as_deref(),
                                None,
                            )
                            .map_err(|e| ServeError::Internal(format!("duplex prepare: {e}")))?;
                        MiniCpmOActiveRealtime::Standard(Box::new(session))
                    };
                    state.realtime_sessions.insert(session_id, active);
                    Ok(())
                })();
                let _ = tx.send(res);
            })
            .map_err(|_| ServeError::Internal("model thread stopped".into()))?;
        rx.await
            .map_err(|_| ServeError::Internal("model thread dropped realtime open".into()))?
    }

    /// Execute one 1-second TDM unit on an active MiniCPM-o realtime session.
    #[cfg(feature = "speech")]
    pub async fn realtime_step_unit(
        &self,
        session_id: String,
        unit: RealtimeUnitRequest,
    ) -> ServeResult<RealtimeUnitReply> {
        let ctx = self.gpu_request_context();
        let tokenizer = Arc::clone(&self.tokenizer);
        let img_cfg = match &self.vision {
            Vision::MiniCpmO { image_config } => Some((**image_config).clone()),
            _ => None,
        };
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.model
            .submit(move |state| {
                let res = (|| -> ServeResult<RealtimeUnitReply> {
                    state.flush_pending_decode();
                    let processed_frame = if let (Some(bytes), Some(cfg)) =
                        (unit.image_bytes.as_deref(), img_cfg.as_ref())
                    {
                        if state.minicpmo_vision.is_none() {
                            let vis = MiniCpmOVisionModel::load(&ctx.model_path).map_err(|e| {
                                ServeError::Internal(format!("vision tower load: {e}"))
                            })?;
                            state.minicpmo_vision = Some(vis);
                        }
                        let dyn_img = image::load_from_memory(bytes)
                            .map_err(|e| ServeError::BadRequest(format!("invalid image: {e}")))?;
                        let rgb = dyn_img.to_rgb8();
                        Some(
                            pmetal_data::minicpm_image::preprocess_minicpm_image(
                                &rgb,
                                cfg,
                                Some(1),
                            )
                            .map_err(|e| ServeError::BadRequest(format!("preprocess image: {e}")))?,
                        )
                    } else {
                        None
                    };

                    let qwen = state.model.as_qwen3_next_mut().ok_or_else(|| {
                        ServeError::Internal("MiniCPM-o realtime requires Qwen3Next".into())
                    })?;
                    let active = state
                        .realtime_sessions
                        .get_mut(&session_id)
                        .ok_or_else(|| ServeError::BadRequest("unknown realtime session".into()))?;
                    let (t2w_ref, prompt_ref) = match state.minicpmo_token2wav.as_ref() {
                        Some((t, p)) => (Some(t), Some(p)),
                        None => (None, None),
                    };

                    match active {
                        MiniCpmOActiveRealtime::Fc(fc) => {
                            let mut events: Vec<pmetal_speech::omni::minicpmo_fc::FcInputEvent> =
                                unit.tool_responses
                                    .into_iter()
                                    .map(|(call_id, content)| {
                                        pmetal_speech::omni::minicpmo_fc::FcInputEvent::ToolResponse {
                                            call_id,
                                            content,
                                        }
                                    })
                                    .collect();
                            if let Some(txt) = unit.text {
                                events.push(
                                    pmetal_speech::omni::minicpmo_fc::FcInputEvent::StandaloneEvent {
                                        content: txt,
                                    },
                                );
                            }
                            let out = fc
                                .step_unit(
                                    qwen,
                                    &tokenizer,
                                    state.minicpmo_vision.as_ref(),
                                    state.minicpmo_audio.as_ref(),
                                    state.minicpmo_tts.as_ref(),
                                    t2w_ref,
                                    prompt_ref,
                                    unit.audio_16k.as_deref(),
                                    processed_frame.as_ref(),
                                    &events,
                                    unit.barge_in,
                                )
                                .map_err(|e| ServeError::Internal(format!("realtime step: {e}")))?;
                            let tool_calls = out
                                .closed_spans
                                .into_iter()
                                .filter_map(|span| match span {
                                    pmetal_speech::omni::minicpmo_fc::FcClosedSpan::ToolCall(tc) => {
                                        Some(RealtimeToolCall {
                                            call_id: format!("call_{}", uuid::Uuid::new_v4().simple()),
                                            name: tc.name.unwrap_or_default(),
                                            arguments: tc
                                                .arguments
                                                .map_or(tc.wire, |v| v.to_string()),
                                        })
                                    }
                                    _ => None,
                                })
                                .collect();
                            Ok(RealtimeUnitReply {
                                is_listen: out.is_listen,
                                end_of_turn: out.end_of_turn,
                                barge_in_triggered: out.barge_in_triggered,
                                p_speak: out.p_speak,
                                text: out.spoken_text,
                                audio_24k: out.audio_24k,
                                tool_calls,
                            })
                        }
                        MiniCpmOActiveRealtime::Standard(std_dx) => {
                            let frames = processed_frame.as_slice();
                            let out = std_dx
                                .step_unit(
                                    qwen,
                                    &tokenizer,
                                    state.minicpmo_vision.as_ref(),
                                    state.minicpmo_audio.as_ref(),
                                    state.minicpmo_tts.as_ref(),
                                    t2w_ref,
                                    prompt_ref,
                                    pmetal_speech::omni::minicpmo_duplex::DuplexUnitInput {
                                        audio_16k: unit.audio_16k.as_deref(),
                                        frames,
                                        text: unit.text.as_deref(),
                                        barge_in: unit.barge_in,
                                    },
                                )
                                .map_err(|e| ServeError::Internal(format!("realtime step: {e}")))?;
                            Ok(RealtimeUnitReply {
                                is_listen: out.is_listen,
                                end_of_turn: out.end_of_turn,
                                barge_in_triggered: out.barge_in_triggered,
                                p_speak: out.p_speak,
                                text: out.text,
                                audio_24k: out.audio_24k,
                                tool_calls: Vec::new(),
                            })
                        }
                    }
                })();
                let _ = tx.send(res);
            })
            .map_err(|_| ServeError::Internal("model thread stopped".into()))?;
        rx.await
            .map_err(|_| ServeError::Internal("model thread dropped realtime step".into()))?
    }

    /// Trigger barge-in on an active MiniCPM-o realtime session.
    #[cfg(feature = "speech")]
    pub async fn realtime_barge_in(&self, session_id: String) -> ServeResult<bool> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.model
            .submit(move |state| {
                let res = (|| -> ServeResult<bool> {
                    let qwen = state.model.as_qwen3_next_mut().ok_or_else(|| {
                        ServeError::Internal("MiniCPM-o realtime requires Qwen3Next".into())
                    })?;
                    let Some(active) = state.realtime_sessions.get_mut(&session_id) else {
                        return Ok(false);
                    };
                    let interrupted = match active {
                        MiniCpmOActiveRealtime::Fc(fc) => {
                            fc.trigger_barge_in(qwen, state.minicpmo_tts.as_ref())
                        }
                        MiniCpmOActiveRealtime::Standard(std_dx) => {
                            std_dx.trigger_barge_in(qwen, state.minicpmo_tts.as_ref())
                        }
                    }
                    .map_err(|e| ServeError::Internal(format!("barge-in failed: {e}")))?;
                    Ok(interrupted)
                })();
                let _ = tx.send(res);
            })
            .map_err(|_| ServeError::Internal("model thread stopped".into()))?;
        rx.await
            .map_err(|_| ServeError::Internal("model thread dropped barge-in".into()))?
    }

    /// Remove a realtime session from the model thread so its KV cache is freed immediately.
    #[cfg(feature = "speech")]
    pub fn realtime_close_session(&self, session_id: String) {
        let _ = self.model.submit(move |state| {
            state.realtime_sessions.remove(&session_id);
        });
    }
}

/// Configuration sent when opening a live MiniCPM-o realtime session.
#[cfg(feature = "speech")]
#[derive(Debug, Clone)]
pub struct RealtimeSessionConfig {
    pub instructions: Option<String>,
    pub tools: Vec<serde_json::Value>,
    pub voice: Option<String>,
    pub speak_threshold: f32,
    pub generate_audio: bool,
    pub temperature: f32,
    pub max_tokens: Option<usize>,
}

/// Single 1-second TDM unit payload submitted to a MiniCPM-o realtime session.
#[cfg(feature = "speech")]
#[derive(Debug, Default)]
pub struct RealtimeUnitRequest {
    pub audio_16k: Option<Vec<f32>>,
    pub image_bytes: Option<Vec<u8>>,
    pub text: Option<String>,
    pub tool_responses: Vec<(String, String)>,
    pub barge_in: bool,
}

/// Structured tool call emitted by a realtime session.
#[cfg(feature = "speech")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RealtimeToolCall {
    pub call_id: String,
    pub name: String,
    pub arguments: String,
}

/// Plain `Send` result returned by [`InferenceEngine::realtime_step_unit`].
#[cfg(feature = "speech")]
#[derive(Debug, Clone, Default)]
pub struct RealtimeUnitReply {
    pub is_listen: bool,
    pub end_of_turn: bool,
    pub barge_in_triggered: bool,
    pub p_speak: Option<f32>,
    pub text: String,
    pub audio_24k: Option<Vec<f32>>,
    pub tool_calls: Vec<RealtimeToolCall>,
}

/// Compute OpenAI-format logprob + top-N alternatives directly from a raw
/// FP32 vocabulary logits slice produced by `DirectMetalDecoder`.
fn direct_logits_logprob(logits: &[f32], token: u32, top_n: usize) -> TokenLogprobEntry {
    if logits.is_empty() {
        return TokenLogprobEntry {
            token,
            logprob: 0.0,
            top_logprobs: Vec::new(),
        };
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = logits.iter().map(|&v| f64::from(v - max_val).exp()).sum();
    let lse = f64::from(max_val) + sum_exp.max(f64::MIN_POSITIVE).ln();
    let chosen_logit = logits
        .get(token as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    let chosen_lp = (f64::from(chosen_logit) - lse) as f32;

    let mut top = Vec::new();
    if top_n > 0 {
        let mut pairs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|&(id, _)| id as u32 != token)
            .map(|(id, &val)| (id as u32, val))
            .collect();
        let keep = top_n.min(pairs.len());
        if keep > 0 {
            pairs.select_nth_unstable_by(keep - 1, |a, b| b.1.total_cmp(&a.1));
            pairs.truncate(keep);
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            top = pairs
                .into_iter()
                .map(|(id, val)| (id, (f64::from(val) - lse) as f32))
                .collect();
        }
    }
    TokenLogprobEntry {
        token,
        logprob: chosen_lp,
        top_logprobs: top,
    }
}

mod embed_prefill;
#[cfg(feature = "distributed")]
mod remote;
