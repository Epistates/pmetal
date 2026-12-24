//! Embedding computation, KV chunk prefill, and streaming generation entry points.

#[allow(unused_imports)]
use super::super::*;

impl InferenceEngine {
    fn gpu_request(&self, prompt: &PreparedPrompt, params: SamplingParams) -> GpuRequest {
        GpuRequest {
            input_ids: prompt.input_ids.clone(),
            gen_config: self.build_generation_config(&params),
            stop_sequences: params.stop_sequences,
            logprobs_top_n: params.logprobs_top_n,
            prompt_logprobs_top_n: params.prompt_logprobs_top_n,
            constraint: params.constraint,
            thinking_budget: params.thinking_budget,
            media: prompt.media.clone(),
            media_digest: prompt.media_digest,
            adapter: params.adapter,
            cache_salt: prompt.cache_salt,
            cache_why: prompt.cache_why.clone(),
        }
    }

    /// Score selected next-token labels under the same adapter, prefill
    /// and cache namespace as a generation request. No tokens are decoded.
    pub(crate) async fn rerank_logits(
        &self,
        prompt: &PreparedPrompt,
        labels: &[u32],
        adapter: Option<String>,
    ) -> ServeResult<Vec<f32>> {
        if self.backend == PreferredGenerationBackend::Ane {
            return Err(ServeError::unsupported(
                "model",
                "the ANE engine does not expose reranking logits",
            ));
        }
        self.room_after(prompt.input_ids.len())?;
        let request = self.gpu_request(
            prompt,
            SamplingParams {
                max_tokens: 1,
                adapter,
                ..Default::default()
            },
        );
        let ctx = self.gpu_request_context();
        let labels = labels.to_vec();
        let (reply, answer) = tokio::sync::oneshot::channel();
        self.model
            .submit(move |state| {
                if reply.is_closed() {
                    return;
                }
                let mut logits = Vec::new();
                let result = Self::generate_on_model(
                    state,
                    &ctx,
                    request,
                    Some((&labels, &mut logits)),
                    |_| {},
                    |_, _| StepOutcome::Cancel,
                )
                .map(|_| logits);
                let _ = reply.send(result);
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        answer
            .await
            .map_err(|_| ServeError::Internal("reranking panicked".into()))?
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
        self.embed_with_prompts(inputs, mode, adapter, &[]).await
    }

    pub(crate) async fn embed_with_prompts(
        &self,
        inputs: &[Vec<u32>],
        mode: pmetal_models::pooling::PoolingMode,
        adapter: Option<String>,
        exclusions: &[usize],
    ) -> ServeResult<Vec<Vec<f32>>> {
        if !exclusions.is_empty() && exclusions.len() != inputs.len() {
            return Err(ServeError::Internal("missing prompt lengths".into()));
        }
        if !self.embedding.allows_pooling_override && mode != self.embedding.defaults.pooling {
            return Err(ServeError::invalid(
                "pooling",
                "cannot override the pooling of a multi-branch or projected model",
            ));
        }
        if let Some(error) = &self.embedding.invalid {
            return Err(ServeError::unsupported("model", error));
        }
        let context = self.room_after(0)?;
        let limit = self
            .embedding
            .defaults
            .max_input_tokens
            .unwrap_or(context)
            .min(context);
        for (i, row) in inputs.iter().enumerate() {
            if exclusions.get(i).is_some_and(|&n| n > 0 && n >= row.len()) {
                return Err(ServeError::invalid(
                    format!("input.{i}"),
                    "prompt leaves no tokens to pool",
                ));
            }
            if row.is_empty() || row.len() > limit {
                return Err(ServeError::invalid(
                    format!("input.{i}"),
                    format!("expected 1 to {limit} tokens"),
                ));
            }
        }
        // Group similar lengths so an outlier doesn't force every short row
        // through its full padded context. Scatter to caller order afterwards.
        let mut vectors = vec![Vec::new(); inputs.len()];
        let mut order = (0..inputs.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&i| inputs[i].len());
        let mut start = 0;
        while start < inputs.len() {
            // As many sequences as fit the padded-token budget (at least one).
            let mut end = start;
            let mut longest = 0;
            while end < inputs.len() {
                let next = longest.max(inputs[order[end]].len());
                if end > start && next * (end - start + 1) > EMBED_BATCH_TOKENS {
                    break;
                }
                longest = next;
                end += 1;
            }
            let indices = &order[start..end];
            let batch = indices
                .iter()
                .map(|&i| (inputs[i].clone(), exclusions.get(i).copied().unwrap_or(0)))
                .collect();
            let rows = self.embed_batch(batch, mode, adapter.clone()).await?;
            for (&index, row) in indices.iter().zip(rows) {
                vectors[index] = row;
            }
            start = end;
        }
        Ok(vectors)
    }

    pub(in crate::engine) async fn embed_batch(
        &self,
        tokenized: Vec<(Vec<u32>, usize)>,
        mode: pmetal_models::pooling::PoolingMode,
        adapter: Option<String>,
    ) -> ServeResult<Vec<Vec<f32>>> {
        let batch = tokenized.len();
        let prefix_cache = Arc::clone(&self.prefix_cache);
        let active_mirror = Arc::clone(&self.active_adapter);
        let (reply, answer) = tokio::sync::oneshot::channel();
        self.model
            .submit(move |state| {
                if reply.is_closed() {
                    return;
                }
                let mut embed = || -> ServeResult<Vec<Vec<f32>>> {
                    let vocab = state.model.vocab_size() as u32;
                    if tokenized
                        .iter()
                        .flat_map(|(ids, _)| ids)
                        .any(|&id| id >= vocab)
                    {
                        return Err(ServeError::invalid(
                            "input",
                            "token ID outside the model vocabulary",
                        ));
                    }
                    state.activate_adapter(
                        adapter.as_deref(),
                        &prefix_cache,
                        &active_mirror,
                        false,
                    )?;
                    let encoder = state.model.takes_padding_mask();
                    let seq_max = tokenized
                        .iter()
                        .map(|(ids, _)| ids.len())
                        .max()
                        .unwrap_or(0)
                        .max(1);
                    // Padded [batch, seq_max] token ids and mask.
                    let mut ids_flat: Vec<i32> = vec![0; batch * seq_max];
                    let mut mask_flat: Vec<f32> = vec![0.0; batch * seq_max];
                    for (b, (row, _)) in tokenized.iter().enumerate() {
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
                    // Prompts condition the transformer, but some checkpoints
                    // explicitly exclude them from the subsequent reduction.
                    let pool_mask = if tokenized.iter().any(|(_, n)| *n > 0) {
                        for (b, (_, n)) in tokenized.iter().enumerate() {
                            mask_flat[b * seq_max..b * seq_max + n].fill(0.0);
                        }
                        Array::from_slice(&mask_flat, &[batch as i32, seq_max as i32])
                    } else {
                        mask
                    };
                    let pipeline = state
                        .adapters
                        .active_name()
                        .and_then(|name| state.adapter_heads.get(name))
                        .or(state.embedding_head.as_ref());
                    let pooled = match pipeline {
                        Some(p) if mode == p.config().pooling => p.project(&hidden, &pool_mask),
                        _ => pmetal_models::pooling::pool(&hidden, &pool_mask, mode),
                    }
                    .map_err(ServeError::Model)?
                    .as_type::<f32>();
                    pooled.try_eval().map_err(|e| {
                        ServeError::Model(pmetal_runtime::compat::Exception::custom(e.to_string()))
                    })?;
                    pmetal_runtime::check_unobserved_error()
                        .map_err(|e| ServeError::Internal(format!("embedding: {e}")))?;
                    let hidden_dim = pooled.dim(1) as usize;
                    let flat = pooled.as_slice::<f32>();
                    if flat.iter().any(|v| !v.is_finite()) {
                        return Err(ServeError::Internal("non-finite embedding".into()));
                    }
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

        let request = self.gpu_request(prompt, params);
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
                            pc.insert_with_media(
                                &prefix_tokens,
                                &cache,
                                request.cache_salt,
                                request.media_digest,
                            );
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
