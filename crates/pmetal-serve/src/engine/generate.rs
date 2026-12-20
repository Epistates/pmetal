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
        on_prompt_logprobs: impl FnOnce(Vec<TokenLogprobEntry>),
        on_token: E,
    ) -> ServeResult<(DecodeRun, Instant)>
    where
        E: FnMut(u32, Option<TokenLogprobEntry>) -> StepOutcome,
    {
        if request.input_ids.is_empty() {
            return Err(ServeError::BadRequest("the prompt is empty".into()));
        }
        state.activate_adapter(
            request.adapter.as_deref(),
            &ctx.prefix_cache,
            &ctx.active_adapter,
            true,
        )?;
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
            && request.media.is_none()
            && request.logprobs_top_n.is_none()
            && request.prompt_logprobs_top_n.is_none()
        {
            return Self::generate_speculatively(state, ctx, request, start, on_token);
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
        let run = Self::run_async_decode(
            model,
            &mut cache,
            &mut mamba_cache,
            &mut sampler,
            ctx.tokenizer.as_ref(),
            &request.input_ids,
            max_tokens,
            &stop_tokens,
            &request.stop_sequences,
            request.logprobs_top_n,
            request.prompt_logprobs_top_n,
            prefill_step_size,
            Some(&ctx.prefix_cache),
            request.cache_salt,
            request.cache_why.as_ref(),
            media.as_ref(),
            start,
            on_prompt_logprobs,
            on_token,
        )?;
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
        let mut generated: Vec<u32> = Vec::with_capacity(request.gen_config.max_new_tokens);
        let mut first_token_time_ms: Option<f64> = None;
        let mut finish_reason: &'static str = "length";
        let mut cancelled = false;
        let tokenizer = ctx.tokenizer.as_ref();

        let base_cache = model.create_cache(ctx.max_seq_len);
        let selection = select_cache_mode_for_model(
            base_cache.config(),
            &ctx.model_path,
            model.num_parameters(),
            ctx.cache_request,
        );
        // Speculator's internal prefix cache helper does not carry per-tenant
        // salts; bypass prefix cache on salted requests so tenants stay isolated.
        let spec_prefix_cache = (request.cache_salt == 0).then_some(&*ctx.prefix_cache);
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
                    generated.push(token);
                    if let StepOutcome::Cancel = on_token(token, None) {
                        cancelled = true;
                        return false;
                    }
                    // As in the plain path, the tokens that complete a stop
                    // sequence are kept: where the text is cut is the
                    // reply's business (see `crate::stop`).
                    if detect_stop_sequence_suffix(tokenizer, &generated, &request.stop_sequences)
                        .is_some()
                    {
                        finish_reason = "stop";
                        return false;
                    }
                    if generated.len() % 256 == 0 {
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
                completion_tokens: generated.len(),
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
        let prompt_tokens = request.input_ids.len();

        let run = Self::generate_on_model(
            state,
            ctx,
            request,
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
        self.embedding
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

    /// Compute pooled sentence embeddings for token sequences.
    ///
    /// Forwards the sequences through the model's pre-lm-head trunk
    /// ([`DynamicModel::forward_hidden`]) and applies the pooling `mode`.
    /// Sequences are padded to the longest of their batch with a mask the
    /// pooler respects; a long list is cut into batches of at most
    /// `EMBED_BATCH_TOKENS` padded tokens, each a job on the model thread of
    /// its own, so a large request does not hold up generation. The vectors
    /// come back as the pooler made them (f32, not normalized).
    ///
    /// # Errors
    ///
    /// Returns `ServeError::Model` when the architecture doesn't support
    /// pre-lm-head hidden states — see `DynamicModel::forward_hidden` for
    /// the supported set.
    pub async fn embed(
        &self,
        inputs: &[Vec<u32>],
        mode: pmetal_models::pooling::PoolingMode,
    ) -> ServeResult<Vec<Vec<f32>>> {
        self.embed_for_adapter(inputs, mode, None).await
    }

    /// Compute embeddings after activating an optional registered LoRA adapter.
    pub async fn embed_for_adapter(
        &self,
        inputs: &[Vec<u32>],
        mode: pmetal_models::pooling::PoolingMode,
        adapter: Option<String>,
    ) -> ServeResult<Vec<Vec<f32>>> {
        let mut vectors = Vec::with_capacity(inputs.len());
        let mut start = 0;
        while start < inputs.len() {
            // As many sequences as fit the padded-token budget (at least one).
            let mut end = start;
            let mut longest = 0;
            while end < inputs.len() {
                let next = longest.max(inputs[end].len());
                if end > start && next * (end - start + 1) > EMBED_BATCH_TOKENS {
                    break;
                }
                longest = next;
                end += 1;
            }
            vectors.extend(
                self.embed_batch(inputs[start..end].to_vec(), mode, adapter.clone())
                    .await?,
            );
            start = end;
        }
        Ok(vectors)
    }

    pub(super) async fn embed_batch(
        &self,
        tokenized: Vec<Vec<u32>>,
        mode: pmetal_models::pooling::PoolingMode,
        adapter: Option<String>,
    ) -> ServeResult<Vec<Vec<f32>>> {
        let batch = tokenized.len();
        let prefix_cache = Arc::clone(&self.prefix_cache);
        let active_mirror = Arc::clone(&self.active_adapter);
        let (reply, answer) = tokio::sync::oneshot::channel();
        self.model
            .submit(move |state| {
                let mut embed = || -> ServeResult<Vec<Vec<f32>>> {
                    state.activate_adapter(
                        adapter.as_deref(),
                        &prefix_cache,
                        &active_mirror,
                        false,
                    )?;
                    let encoder = state.model.takes_padding_mask();
                    let seq_max = tokenized.iter().map(Vec::len).max().unwrap_or(0).max(1);
                    // Padded [batch, seq_max] token ids and mask.
                    let mut ids_flat: Vec<i32> = vec![0; batch * seq_max];
                    let mut mask_flat: Vec<f32> = vec![0.0; batch * seq_max];
                    for (b, row) in tokenized.iter().enumerate() {
                        for (j, &tok) in row.iter().enumerate() {
                            ids_flat[b * seq_max + j] = tok as i32;
                            mask_flat[b * seq_max + j] = 1.0;
                        }
                    }
                    let ids = Array::from_slice(&ids_flat, &[batch as i32, seq_max as i32]);
                    let mask = Array::from_slice(&mask_flat, &[batch as i32, seq_max as i32]);
                    // An encoder attends both ways, so the padding must be
                    // hidden or every row's embedding depends on which other
                    // rows share its batch; a causal model's right-padding is
                    // out of its real tokens' reach.
                    let padding_mask = encoder.then_some(&mask);
                    let hidden = state
                        .model
                        .forward_hidden(&ids, padding_mask)
                        .map_err(ServeError::Model)?;
                    // CLS and last-token pooling keep the hidden states' dtype.
                    let pooled = pmetal_models::pooling::pool(&hidden, &mask, mode)
                        .map_err(ServeError::Model)?
                        .as_type::<f32>();
                    pooled.try_eval().map_err(|e| {
                        ServeError::Model(pmetal_runtime::compat::Exception::custom(e.to_string()))
                    })?;
                    pmetal_runtime::check_unobserved_error()
                        .map_err(|e| ServeError::Internal(format!("embedding: {e}")))?;
                    let hidden_dim = pooled.dim(1) as usize;
                    let flat: Vec<f32> = pooled.as_slice::<f32>().to_vec();
                    Ok((0..batch)
                        .map(|b| flat[b * hidden_dim..(b + 1) * hidden_dim].to_vec())
                        .collect())
                };
                let _ = reply.send(embed());
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        answer
            .await
            .map_err(|_| ServeError::Internal("embedding panicked".into()))?
    }

    /// Run a real prompt prefill on the model thread and serialize each
    /// layer's KV cache into disaggregated [`pmetal_distributed::KvLayerChunk`]s
    /// (in either `Raw` f32 or per-group `SymmetricInt8` wire encoding).
    #[cfg(feature = "distributed")]
    pub async fn prefill_kv_chunks(
        &self,
        request_id: &str,
        input_ids: &[u32],
        start_pos: u32,
        codec: pmetal_distributed::KvWireCodec,
    ) -> ServeResult<(
        pmetal_distributed::KvStreamHeader,
        Vec<pmetal_distributed::KvLayerChunk>,
        u64,
    )> {
        if input_ids.is_empty() {
            return Err(ServeError::BadRequest(
                "disaggregated prefill requires at least one token".into(),
            ));
        }
        if input_ids.len() > self.max_seq_len {
            return Err(ServeError::ContextLength(format!(
                "disaggregated prefill prompt length ({}) exceeds model context window ({})",
                input_ids.len(),
                self.max_seq_len
            )));
        }
        if start_pos != 0 {
            return Err(ServeError::unsupported(
                "start_pos",
                "incremental non-zero start_pos disaggregated prefill is not yet supported",
            ));
        }
        let request_id = request_id.to_owned();
        let model_id = self.model_id.clone();
        let tokens = input_ids.to_vec();
        let max_seq = (tokens.len() + 1).max(16);
        let prefix_cache = Arc::clone(&self.prefix_cache);
        let active_mirror = Arc::clone(&self.active_adapter);
        let (reply, answer) = tokio::sync::oneshot::channel();
        self.model
            .submit(move |state| {
                let run = || -> ServeResult<(
                    pmetal_distributed::KvStreamHeader,
                    Vec<pmetal_distributed::KvLayerChunk>,
                    u64,
                )> {
                    state.activate_adapter(None, &prefix_cache, &active_mirror, true)?;
                    let started = Instant::now();
                    let mut cache = state.model.create_cache(max_seq);
                    let mut mamba = state.model.create_mamba_cache();
                    if mamba.is_some() {
                        return Err(ServeError::unsupported(
                            "model",
                            "disaggregated KV prefill does not yet serialize hybrid recurrent/Mamba state",
                        ));
                    }
                    let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
                    let ids = Array::from_slice(&ids_i32, &[1, ids_i32.len() as i32]);
                    let logits = state
                        .model
                        .forward_with_hybrid_cache(
                            &ids,
                            None,
                            Some(&mut cache),
                            mamba.as_mut(),
                        )
                        .map_err(ServeError::Model)?;
                    logits.try_eval().map_err(|e| {
                        ServeError::Model(pmetal_runtime::compat::Exception::custom(e.to_string()))
                    })?;

                    let num_layers = cache.config().num_layers;
                    let mut chunks = Vec::with_capacity(num_layers);
                    for layer_idx in 0..num_layers {
                        let Some((k, v)) = cache.get(layer_idx) else {
                            continue;
                        };
                        let k_f32 = k.as_dtype(Dtype::Float32.as_i32());
                        let v_f32 = v.as_dtype(Dtype::Float32.as_i32());
                        k_f32.try_eval().map_err(|e| {
                            ServeError::Internal(format!("eval K layer {layer_idx}: {e}"))
                        })?;
                        v_f32.try_eval().map_err(|e| {
                            ServeError::Internal(format!("eval V layer {layer_idx}: {e}"))
                        })?;
                        let shape = k_f32.shape();
                        let (n_kv_heads, num_tokens, head_dim) = if shape.len() == 4 {
                            (shape[1] as u32, shape[2] as u32, shape[3] as u32)
                        } else {
                            (1, tokens.len() as u32, (k_f32.size() / tokens.len().max(1)) as u32)
                        };
                        let k_slice = k_f32.as_slice::<f32>();
                        let v_slice = v_f32.as_slice::<f32>();
                        let (keys, values, k_scales, v_scales) = match codec {
                            pmetal_distributed::KvWireCodec::Raw => (
                                k_slice
                                    .iter()
                                    .flat_map(|x| x.to_le_bytes())
                                    .collect::<Vec<u8>>(),
                                v_slice
                                    .iter()
                                    .flat_map(|x| x.to_le_bytes())
                                    .collect::<Vec<u8>>(),
                                Vec::new(),
                                Vec::new(),
                            ),
                            pmetal_distributed::KvWireCodec::SymmetricInt8 { group_size } => {
                                let gs = (group_size as usize).max(1);
                                let (kq, ks) =
                                    pmetal_distributed::disaggregated::quantize_symmetric_i8(
                                        k_slice, gs,
                                    );
                                let (vq, vs) =
                                    pmetal_distributed::disaggregated::quantize_symmetric_i8(
                                        v_slice, gs,
                                    );
                                (kq, vq, ks, vs)
                            }
                            other => {
                                return Err(ServeError::BadRequest(format!(
                                    "unsupported KV wire codec: {other:?}"
                                )));
                            }
                        };
                        chunks.push(pmetal_distributed::KvLayerChunk {
                            layer_idx: layer_idx as u32,
                            num_tokens,
                            n_kv_heads,
                            head_dim,
                            keys,
                            values,
                            k_scales,
                            v_scales,
                        });
                    }
                    let header = pmetal_distributed::KvStreamHeader {
                        request_id,
                        model_id,
                        num_layers: chunks.len() as u32,
                        dtype: pmetal_distributed::KvDtype::F32,
                        codec,
                        layout: pmetal_distributed::KvLayout::StandardKv,
                        start_pos,
                    };
                    Ok((header, chunks, started.elapsed().as_micros() as u64))
                };
                let _ = reply.send(run());
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        answer
            .await
            .map_err(|_| ServeError::Internal("disaggregated prefill panicked".into()))?
    }

    /// Begin token-by-token streaming generation.
    ///
    /// Validates `params` before dispatching. If validation fails, sends a
    /// single `TokenEvent::Error` through the channel and returns immediately.
    ///
    /// Queues the request on the model thread (or, for the ANE backend, runs
    /// it on the blocking pool) and returns the
    /// receiver end immediately so the route handler can start consuming
    /// events while generation proceeds in parallel.
    ///
    /// The channel will receive:
    /// - Zero or more `TokenEvent::Token(id)` — one per generated token.
    /// - Exactly one `TokenEvent::Done { .. }` on success.
    /// - Exactly one `TokenEvent::Error(msg)` if generation fails (no `[DONE]`).
    pub fn generate_streaming(
        &self,
        input_ids: &[u32],
        params: SamplingParams,
    ) -> tokio::sync::mpsc::Receiver<TokenEvent> {
        self.generate_streaming_prompt(&PreparedPrompt::from_tokens(input_ids.to_vec()), params)
    }

    /// [`generate_streaming`](Self::generate_streaming) for a prepared
    /// prompt, which may carry images or videos (see
    /// [`prepare_chat`](Self::prepare_chat)). A prompt with media always runs
    /// on the GPU, on the single-request path.
    pub fn generate_streaming_prompt(
        &self,
        prompt: &PreparedPrompt,
        params: SamplingParams,
    ) -> tokio::sync::mpsc::Receiver<TokenEvent> {
        // Channel capacity: buffer enough events so normal streaming never
        // stalls the generation thread waiting for HTTP consumption.
        let (tx, rx) = tokio::sync::mpsc::channel::<TokenEvent>(256);

        // Validate before dispatching — send error through channel if invalid.
        if let Err(e) = Self::validate_params(&params, self.max_seq_len) {
            let _ = tx.try_send(TokenEvent::Error(e.to_string()));
            return rx;
        }

        let request = GpuRequest {
            input_ids: prompt.input_ids.clone(),
            gen_config: self.build_generation_config(&params),
            stop_sequences: params.stop_sequences,
            logprobs_top_n: params.logprobs_top_n,
            prompt_logprobs_top_n: params.prompt_logprobs_top_n,
            constraint: params.constraint.clone(),
            thinking_budget: params.thinking_budget,
            media: prompt.media.clone(),
            adapter: params.adapter,
            cache_salt: prompt.cache_salt,
            cache_why: prompt.cache_why.clone(),
        };
        let ctx = self.gpu_request_context();
        let model = self.model.clone();

        if self.backend == PreferredGenerationBackend::Ane {
            Self::record_cache_why(
                request.cache_why.as_ref(),
                pmetal_cache::prefix_cache::CacheWhy::Disabled,
            );
            if request.adapter.is_some() {
                let _ = tx.try_send(TokenEvent::Error(
                    "dynamic LoRA adapters are not supported on the ANE backend".to_string(),
                ));
                return rx;
            }
            // The ANE engine keeps its own models on its own thread, so the
            // request runs on the blocking pool. What it cannot do
            // (logprobs, a grammar, media) was refused before it got here.
            let model_path = self.model_path.clone();
            let draft_path = self.ane_draft_path.clone();
            let ane_max_seq_len = self.ane_max_seq_len;
            let (input_ids, gen_config) = (request.input_ids, request.gen_config);
            tokio::task::spawn_blocking(move || {
                Self::stream_on_ane(
                    &model_path,
                    draft_path.as_deref(),
                    &input_ids,
                    &gen_config,
                    ane_max_seq_len,
                    &tx,
                );
            });
            return rx;
        }

        #[cfg(feature = "distributed")]
        if let Some((prefill_addr, kv_codec)) =
            self.disaggregated_prefill.lock().ok().and_then(|g| *g)
            && request.media.is_none()
            && request.prompt_logprobs_top_n.is_none()
            && request.adapter.is_none()
            && request.input_ids.len() > 1
        {
            let model_id = self.model_id.clone();
            let prefix_tokens = request.input_ids[..request.input_ids.len() - 1].to_vec();
            tokio::spawn(async move {
                let req = pmetal_distributed::PrefillJobRequest {
                    request_id: uuid::Uuid::new_v4().to_string(),
                    model_id,
                    token_ids: prefix_tokens.clone(),
                    start_pos: 0,
                    preferred_codec: kv_codec,
                    sparse_warmup: None,
                };
                let mut stream =
                    match pmetal_distributed::DisaggregatedDecodeClient::request_prefill(
                        prefill_addr,
                        &req,
                    )
                    .await
                    {
                        Ok(s) => s,
                        Err(e) => {
                            let _ = tx
                                .send(TokenEvent::Error(format!(
                                    "disaggregated prefill connect failed ({prefill_addr}): {e}"
                                )))
                                .await;
                            return;
                        }
                    };
                let header = stream.header.clone();
                let mut chunks: Vec<pmetal_distributed::KvLayerChunk> =
                    Vec::with_capacity(header.num_layers as usize);
                loop {
                    match stream.next_message().await {
                        Ok(Some(pmetal_distributed::KvStreamMessage::KvLayer(chunk))) => {
                            chunks.push(chunk);
                        }
                        Ok(Some(pmetal_distributed::KvStreamMessage::Done(_))) | Ok(None) => break,
                        Ok(Some(pmetal_distributed::KvStreamMessage::Error(err))) => {
                            let _ = tx
                                .send(TokenEvent::Error(format!(
                                    "disaggregated prefill worker error ({}): {}",
                                    err.code, err.message
                                )))
                                .await;
                            return;
                        }
                        Ok(Some(_)) => {}
                        Err(e) => {
                            let _ = tx
                                .send(TokenEvent::Error(format!(
                                    "disaggregated prefill stream error: {e}"
                                )))
                                .await;
                            return;
                        }
                    }
                }
                let queued = model.submit(move |state| {
                    let mut cache = state.model.create_cache(ctx.max_seq_len);
                    let mut seed_ok = true;
                    for chunk in &chunks {
                        let mut decode_floats = |raw: &[u8], scales: &[f32]| -> Vec<f32> {
                            match header.codec {
                                pmetal_distributed::KvWireCodec::Raw => raw
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .map(|b| f32::from_le_bytes(*b))
                                    .collect(),
                                pmetal_distributed::KvWireCodec::SymmetricInt8 { group_size } => {
                                    pmetal_distributed::disaggregated::dequantize_symmetric_i8(
                                        raw,
                                        scales,
                                        (group_size as usize).max(1),
                                    )
                                }
                                other => {
                                    tracing::error!(?other, "unsupported KV wire codec");
                                    seed_ok = false;
                                    Vec::new()
                                }
                            }
                        };
                        let k_f32 = decode_floats(&chunk.keys, &chunk.k_scales);
                        let v_f32 = decode_floats(&chunk.values, &chunk.v_scales);
                        let shape = [
                            1,
                            chunk.n_kv_heads as i32,
                            chunk.num_tokens as i32,
                            chunk.head_dim as i32,
                        ];
                        let k_arr = Array::from_f32_slice(&k_f32, &shape)
                            .as_dtype(cache.config().dtype.as_i32());
                        let v_arr = Array::from_f32_slice(&v_f32, &shape)
                            .as_dtype(cache.config().dtype.as_i32());
                        if let Err(e) =
                            cache.update_and_fetch(chunk.layer_idx as usize, &k_arr, &v_arr)
                        {
                            tracing::error!(
                                layer = chunk.layer_idx,
                                "failed to seed disaggregated KV layer: {e}"
                            );
                            seed_ok = false;
                            break;
                        }
                    }
                    if seed_ok {
                        cache.eval();
                        if let Ok(mut pc) = ctx.prefix_cache.lock() {
                            pc.insert_with_salt(&prefix_tokens, &cache, request.cache_salt);
                        }
                    }
                    Self::stream_on_model(state, &ctx, request, &tx);
                });
                if queued.is_err() {
                    tracing::error!("the model thread has exited");
                }
            });
            return rx;
        }

        let queued = model.submit(move |state| {
            Self::stream_on_model(state, &ctx, request, &tx);
        });
        if queued.is_err() {
            // `tx` moved into the job; the receiver sees the channel close.
            tracing::error!("the model thread has exited");
        }
        rx
    }
}
