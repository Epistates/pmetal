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
        on_token: E,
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
        let effective_salt =
            crate::adapters::effective_cache_salt(request.cache_salt, adapter_rev);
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
        let run = match lora_batch.as_ref() {
            Some(batch) => pmetal_runtime::compat::multi_lora::with_lora_batch(batch, || {
                run_decode().map_err(|e| pmetal_runtime::compat::Exception::custom(e.to_string()))
            })
            .map_err(|e| ServeError::Internal(e.to_string()))?,
            None => run_decode()?,
        };
        Ok((run, start))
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
}

mod embed_prefill;
#[cfg(feature = "distributed")]
mod remote;
