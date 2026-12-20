//! ANE/GPU decode loop, media forward, prefill scoring, and async decode driver.

#[allow(unused_imports)]
use super::*;

impl InferenceEngine {
    /// Run a request on the ANE, streaming its tokens into `tx`, on a
    /// blocking thread. A failure is the request's error (`TokenEvent::Error`):
    /// the GPU does not take over, so no token is ever sent twice and a broken
    /// ANE engine is visible instead of quietly slower.
    pub(super) fn stream_on_ane(
        model_path: &Path,
        draft_path: Option<&Path>,
        input_ids: &[u32],
        gen_config: &GenerationConfig,
        ane_max_seq_len: usize,
        tx: &tokio::sync::mpsc::Sender<TokenEvent>,
    ) {
        pump_accelerated(input_ids.len(), tx, |on_token| {
            generate_cached_ane_streaming(
                model_path,
                draft_path,
                input_ids,
                gen_config,
                ane_max_seq_len,
                on_token,
            )
            .map_err(|e| e.to_string())
        });
    }

    /// Encode a prompt's media on the model thread: run the vision tower
    /// (loading it on first use) and build what the prefill feeds the model.
    pub(super) fn media_forward(
        state: &mut EngineState,
        model_path: &Path,
        input_ids: &[u32],
        media: &PromptMedia,
    ) -> ServeResult<MediaForward> {
        match media {
            PromptMedia::Qwen3_5 { images, videos } => {
                if state.qwen_vision.is_none() {
                    let started = Instant::now();
                    state.qwen_vision = Some(Qwen3_5Vision::load(model_path)?);
                    tracing::info!(
                        elapsed_s = format!("{:.1}", started.elapsed().as_secs_f64()),
                        "Vision tower loaded"
                    );
                }
                let EngineState {
                    model, qwen_vision, ..
                } = state;
                let vision = qwen_vision.as_ref().expect("loaded above");
                let encoded = vision.encode(input_ids, images, videos)?;
                let ids: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
                let ids = Array::from_i32_slice_shaped(&ids, &[1, ids.len() as i32]);
                let text = if let Some(qwen) = model.as_qwen3_next_mut() {
                    pmetal_runtime::compat::Module::forward(&mut qwen.model.embed_tokens, &ids)?
                } else if let Some(qwen4) = model.as_qwen4_exp_mut() {
                    pmetal_runtime::compat::Module::forward(&mut qwen4.model.embed_tokens, &ids)?
                } else if let Some(qwen2) = model.as_qwen2_mut() {
                    qwen2.embed_tokens(&ids)?
                } else if let Some(qwen3) = model.as_qwen3_mut() {
                    qwen3.embed_tokens(&ids)?
                } else if let Some(qwen3_moe) = model.as_qwen3_moe_mut() {
                    qwen3_moe.embed_tokens(&ids)?
                } else {
                    return Err(ServeError::Internal(
                        "a Qwen VL / Qwen 3.5 / Qwen 4 vision checkpoint loaded another model"
                            .into(),
                    ));
                };
                let deepstack = encoded
                    .scatter_deepstack(input_ids, &vision.config, text.dtype())?
                    .map(Box::new);
                Ok(MediaForward::Qwen3_5 {
                    embeddings: encoded.merge(&text, input_ids, &vision.config)?,
                    input_ids: ids,
                    positions: encoded.positions.array(),
                    deepstack,
                    next_position: encoded.positions.next_position,
                })
            }
            PromptMedia::Mllama {
                processor,
                images,
                cross_attention_mask,
            } => {
                use pmetal_runtime::compat::ops::slice_axis;

                let images: Vec<image::DynamicImage> = images
                    .iter()
                    .map(|image| image::DynamicImage::ImageRgb8(image.clone()))
                    .collect();
                let batch = processor.preprocess(&[images])?;
                let mllama = state.model.as_mllama_mut().ok_or_else(|| {
                    ServeError::Internal(
                        "a Llama 3.2 Vision checkpoint loaded another model".into(),
                    )
                })?;
                let (len, count) = (input_ids.len() as i32, batch.num_tiles[0].len() as i32);
                let max_tiles = processor.config().max_image_tiles as i32;
                let mask = Array::from_f32_slice(cross_attention_mask, &[1, len, count, max_tiles]);
                let prefill = mllama.prepare_cross_attention(
                    MllamaVisionInputs {
                        pixel_values: &batch.pixel_values,
                        aspect_ratio_ids: &batch.aspect_ratio_ids,
                        aspect_ratio_mask: &batch.aspect_ratio_mask,
                    },
                    Some(&mask),
                )?;
                // The tower runs once, here; every step reuses its output.
                prefill
                    .states
                    .try_eval()
                    .map_err(|e| ServeError::Internal(format!("vision tower: {e}")))?;
                pmetal_runtime::check_unobserved_error()
                    .map_err(|e| ServeError::Internal(format!("vision tower: {e}")))?;
                let last_row = |array: &Option<Array>, axis: i32| {
                    array.as_ref().map(|a| slice_axis(a, axis, len - 1, len))
                };
                let decode = CrossAttentionInputs {
                    states: prefill.states.clone(),
                    mask: last_row(&prefill.mask, 2),
                    full_text_row_mask: last_row(&prefill.full_text_row_mask, 1),
                };
                let ids: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
                Ok(MediaForward::Mllama {
                    input_ids: Array::from_i32_slice_shaped(&ids, &[1, len]),
                    prefill: Box::new(prefill),
                    decode: Box::new(decode),
                })
            }
            PromptMedia::Inkling2 {
                images,
                image_token_id,
            } => {
                if state.inkling_vision.is_none() {
                    let started = Instant::now();
                    state.inkling_vision = Some(
                        Inkling2VisionModel::load(model_path)
                            .map_err(|e| ServeError::Internal(e.to_string()))?,
                    );
                    tracing::info!(
                        elapsed_s = format!("{:.1}", started.elapsed().as_secs_f64()),
                        "Inkling 2 vision tower loaded"
                    );
                }
                let EngineState {
                    model,
                    inkling_vision,
                    ..
                } = state;
                let vision = inkling_vision.as_mut().expect("loaded above");
                let feats = vision.encode_images(images)?;
                let inkling = model.as_inkling2_mut().ok_or_else(|| {
                    ServeError::Internal(
                        "an Inkling 2 vision checkpoint loaded another model".into(),
                    )
                })?;
                let ids: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
                let ids_arr = Array::from_i32_slice_shaped(&ids, &[1, ids.len() as i32]);
                let text = inkling.embed_tokens(&ids_arr)?;
                let embeddings =
                    merge_inkling2_image_features(&text, input_ids, &feats, *image_token_id)?;
                Ok(MediaForward::Inkling2 { embeddings })
            }
            PromptMedia::Gemma4 {
                processor,
                images,
                image_token_id,
            } => {
                if state.gemma4_vision.is_none() {
                    let started = Instant::now();
                    state.gemma4_vision = Some(Gemma4Vision::load(model_path)?);
                    tracing::info!(
                        elapsed_s = format!("{:.1}", started.elapsed().as_secs_f64()),
                        "Gemma 4 vision tower loaded"
                    );
                }
                let dyn_images: Vec<image::DynamicImage> = images
                    .iter()
                    .map(|image| image::DynamicImage::ImageRgb8(image.clone()))
                    .collect();
                let batch = processor.preprocess(&dyn_images)?;
                let EngineState {
                    model,
                    gemma4_vision,
                    ..
                } = state;
                let vision = gemma4_vision.as_mut().expect("loaded above");
                let feats = vision.encode(&batch)?;
                let gemma4 = model.as_gemma4_mut().ok_or_else(|| {
                    ServeError::Internal("a Gemma 4 vision checkpoint loaded another model".into())
                })?;
                let ids: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
                let ids_arr = Array::from_i32_slice_shaped(&ids, &[1, ids.len() as i32]);
                let image_mask = pmetal_runtime::compat::ops::equal(
                    &ids_arr,
                    &Array::from_i32(*image_token_id as i32),
                );
                let safe_ids = pmetal_runtime::compat::ops::where_fn(
                    &image_mask,
                    &pmetal_runtime::compat::ops::zeros_like(&ids_arr),
                    &ids_arr,
                );
                let text = gemma4.model.embed_scaled(&safe_ids);
                let embeddings =
                    merge_gemma4_image_features(&text, input_ids, &feats, *image_token_id)?;
                Ok(MediaForward::Gemma4 {
                    input_ids: ids_arr,
                    embeddings,
                    image_token_id: *image_token_id,
                })
            }
        }
    }

    /// The prefill of a prompt with media, from its merged embeddings.
    /// Returns the prompt's logits.
    pub(super) fn prefill_media(
        model: &mut DynamicModel,
        media: &MediaForward,
        cache: &mut KVCache,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, pmetal_runtime::compat::Exception> {
        match media {
            MediaForward::Qwen3_5 {
                input_ids,
                embeddings,
                positions,
                deepstack,
                ..
            } => {
                let ds = deepstack.as_deref().map(|(m, f)| (m, f.as_slice()));
                if let Some(qwen) = model.as_qwen3_next_mut() {
                    let (_hidden, logits) =
                        qwen.forward_embeddings(embeddings, positions, Some(cache), mamba_cache)?;
                    Ok(logits)
                } else if let Some(qwen4) = model.as_qwen4_exp_mut() {
                    let (_hidden, logits) = qwen4.forward_embeddings(
                        input_ids,
                        embeddings,
                        positions,
                        Some(cache),
                        mamba_cache,
                    )?;
                    Ok(logits)
                } else if let Some(qwen2) = model.as_qwen2_mut() {
                    qwen2.forward_embeddings_last(embeddings, Some(positions), Some(cache), ds)
                } else if let Some(qwen3) = model.as_qwen3_mut() {
                    qwen3.forward_embeddings_last(embeddings, Some(positions), Some(cache), ds)
                } else if let Some(qwen3_moe) = model.as_qwen3_moe_mut() {
                    qwen3_moe.forward_embeddings_last(embeddings, Some(positions), Some(cache), ds)
                } else {
                    Err(pmetal_runtime::compat::Exception::custom(
                        "not a Qwen VL / Qwen 3.5 / Qwen 4 model",
                    ))
                }
            }
            MediaForward::Mllama {
                input_ids, prefill, ..
            } => mllama(model)?.forward_full(input_ids, Some(prefill.as_ref()), None, Some(cache)),
            MediaForward::Inkling2 { embeddings } => {
                let inkling = model.as_inkling2_mut().ok_or_else(|| {
                    pmetal_runtime::compat::Exception::custom("not an Inkling 2 model")
                })?;
                inkling.forward_embeddings_with_cache(
                    embeddings.clone(),
                    None,
                    Some(cache),
                    mamba_cache,
                )
            }
            MediaForward::Gemma4 {
                input_ids,
                embeddings,
                image_token_id,
            } => {
                let gemma4 = model.as_gemma4_mut().ok_or_else(|| {
                    pmetal_runtime::compat::Exception::custom("not a Gemma 4 model")
                })?;
                gemma4.forward_embeddings_with_cache_last(
                    input_ids,
                    embeddings,
                    *image_token_id,
                    None,
                    Some(cache),
                )
            }
        }
    }

    /// Decode step `step` (0 for the first generated token): `input` is that
    /// token, `[1, 1]`. After a prompt with media, positions run from one
    /// past the prompt's largest position rather than from its length.
    pub(super) fn decode_step(
        model: &mut DynamicModel,
        media: Option<&MediaForward>,
        input: &Array,
        step: usize,
        cache: &mut KVCache,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, pmetal_runtime::compat::Exception> {
        match media {
            None | Some(MediaForward::Inkling2 { .. } | MediaForward::Gemma4 { .. }) => {
                model.forward_with_hybrid_cache_last(input, None, Some(cache), mamba_cache)
            }
            Some(MediaForward::Qwen3_5 { next_position, .. }) => {
                let at = Array::from_i32_slice(&[next_position + step as i32]);
                if let Some(qwen) = model.as_qwen3_next_mut() {
                    qwen.forward_with_cache_at(input, &at, Some(cache), mamba_cache)
                } else if let Some(qwen4) = model.as_qwen4_exp_mut() {
                    qwen4.forward_with_cache_at_last(input, &at, Some(cache), mamba_cache)
                } else if let Some(qwen2) = model.as_qwen2_mut() {
                    let emb = qwen2.embed_tokens(input)?;
                    qwen2.forward_embeddings_last(&emb, Some(&at), Some(cache), None)
                } else if let Some(qwen3) = model.as_qwen3_mut() {
                    let emb = qwen3.embed_tokens(input)?;
                    qwen3.forward_embeddings_last(&emb, Some(&at), Some(cache), None)
                } else if let Some(qwen3_moe) = model.as_qwen3_moe_mut() {
                    let emb = qwen3_moe.embed_tokens(input)?;
                    qwen3_moe.forward_embeddings_last(&emb, Some(&at), Some(cache), None)
                } else {
                    Err(pmetal_runtime::compat::Exception::custom(
                        "not a Qwen VL / Qwen 3.5 / Qwen 4 model",
                    ))
                }
            }
            Some(MediaForward::Mllama { decode, .. }) => {
                mllama(model)?.forward_full(input, Some(decode.as_ref()), None, Some(cache))
            }
        }
    }

    /// Prefill `input_ids` and score them: for every prompt token after the
    /// first, its log-probability given the tokens before it and the top
    /// `top_n` alternatives, appended to `scored`. Returns the last chunk's
    /// logits, as a prefill does.
    ///
    /// The prompt goes through in chunks small enough that a chunk's logits
    /// (`chunk * vocab` floats) stay modest, each chunk's rows reduced to
    /// their log-probabilities on the device before the next runs.
    pub(super) fn prefill_scoring(
        model: &mut DynamicModel,
        cache: &mut KVCache,
        mut mamba_cache: Option<&mut MambaCache>,
        input_ids: &[u32],
        prefill_step_size: usize,
        top_n: usize,
        scored: &mut Vec<TokenLogprobEntry>,
    ) -> Result<Array, pmetal_runtime::compat::Exception> {
        use pmetal_models::generation::{row_logprobs, run_cached_prefill_chunks_at};
        use pmetal_runtime::compat::ops::slice_axis;

        /// Positions scored per forward: 512 rows of a 152k vocabulary are
        /// 150 MB of bf16 logits.
        const SCORING_CHUNK: usize = 512;
        let step = match prefill_step_size {
            0 => SCORING_CHUNK,
            size => size.min(SCORING_CHUNK),
        };
        let mut position = 0usize;
        run_cached_prefill_chunks_at(input_ids, 0, step, |chunk| {
            let logits = model.forward_with_hybrid_cache(
                chunk,
                None,
                Some(cache),
                mamba_cache.as_deref_mut(),
            )?;
            let rows = chunk.dim(1) as usize;
            // Row `i` predicts prompt token `position + i + 1`; the last
            // prompt position predicts the first token to generate.
            let scorable = rows.min(input_ids.len() - 1 - position);
            if scorable > 0 {
                let targets = &input_ids[position + 1..position + 1 + scorable];
                let logits = slice_axis(&logits, 1, 0, scorable as i32);
                // One more than asked, so the chosen token can be left out
                // of its own alternatives as chat logprobs do.
                for (target, (logprob, mut top)) in
                    targets
                        .iter()
                        .zip(row_logprobs(&logits, targets, top_n + 1)?)
                {
                    top.retain(|(token, _)| token != target);
                    top.truncate(top_n);
                    scored.push(TokenLogprobEntry {
                        token: *target,
                        logprob,
                        top_logprobs: top,
                    });
                }
            }
            position += rows;
            Ok(logits)
        })
    }

    /// Run a single GPU decode request with 1-step look-ahead async
    /// pipelining, chunked prefill, and wired-memory management.
    ///
    /// Shared between [`generate`](Self::generate) and
    /// [`generate_streaming`](Self::generate_streaming). `on_token` is
    /// invoked once per generated token (after the stop-token check, before
    /// the stop-sequence check). For non-streaming the callback is a no-op;
    /// for streaming it pushes a `TokenEvent::Token` into the mpsc channel.
    ///
    /// # Pipelining contract
    ///
    /// - `forward(N+1)` is scheduled under a generation-stream context
    ///   before the host extracts `token(N)`.
    /// - `async_eval` is called outside the stream context so the GPU is
    ///   free to advance while the host samples / extracts.
    /// - The loop is driven by `.item::<u32>()` on the current token
    ///   array — this is the ONLY synchronous host sync per step.
    /// - Wired-memory limit and generation stream are installed once per
    ///   request via RAII guards.
    ///
    /// # Penalties
    ///
    /// The next forward is scheduled before `token(N)` is extracted, but
    /// its repetition / frequency / presence penalties still see
    /// `token(N)`: the request's `DecodePenalties` take every sampled
    /// token in on the GPU, so no step's history lags the host.
    /// Compute sorted token boundaries in `(prefix_hit_len..total_len]` at
    /// which a hybrid model snapshots its recurrent state for prefix reuse.
    pub(super) fn hybrid_prefill_boundaries(
        prefix_hit_len: usize,
        total_len: usize,
        max_seq_len: usize,
    ) -> Vec<usize> {
        let mut boundaries = Vec::new();
        let interval = (max_seq_len / 16).max(4096);
        let first_periodic = (prefix_hit_len / interval + 1) * interval;
        let mut pos = first_periodic;
        while pos < total_len {
            boundaries.push(pos);
            pos = pos.saturating_add(interval);
        }
        let tail = total_len.saturating_sub(256);
        if total_len > 512 && tail > prefix_hit_len {
            boundaries.push(tail);
        }
        let retry = total_len.saturating_sub(1);
        if total_len >= 2 && retry > prefix_hit_len {
            boundaries.push(retry);
        }
        if total_len > prefix_hit_len {
            boundaries.push(total_len);
        }
        boundaries.sort_unstable();
        boundaries.dedup();
        boundaries
    }

    pub(super) fn record_cache_why(
        slot: Option<&Arc<std::sync::atomic::AtomicU8>>,
        why: pmetal_cache::prefix_cache::CacheWhy,
    ) {
        if let Some(slot) = slot {
            slot.store(why.to_u8(), Ordering::Release);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_async_decode<E>(
        model: &mut DynamicModel,
        cache: &mut KVCache,
        mamba_cache: &mut Option<MambaCache>,
        sampler: &mut DecodeSampler,
        tokenizer: &pmetal_data::Tokenizer,
        input_ids: &[u32],
        max_tokens: usize,
        stop_tokens: &[u32],
        stop_sequences: &[String],
        logprobs_top_n: Option<usize>,
        prompt_logprobs_top_n: Option<usize>,
        prefill_step_size: usize,
        prefix_cache: Option<&Arc<Mutex<pmetal_cache::prefix_cache::PrefixCache>>>,
        cache_salt: u64,
        cache_why: Option<&Arc<std::sync::atomic::AtomicU8>>,
        media: Option<&MediaForward>,
        start: Instant,
        on_prompt_logprobs: impl FnOnce(Vec<TokenLogprobEntry>),
        mut on_token: E,
    ) -> ServeResult<DecodeRun>
    where
        E: FnMut(u32, Option<TokenLogprobEntry>) -> StepOutcome,
    {
        use pmetal_cache::prefix_cache::CacheWhy;
        use pmetal_models::generation::{
            decode_pipelined, run_cached_prefill_chunks_at, token_logprobs,
        };
        use pmetal_runtime::inline_array::{GenerationStream, WiredLimit};

        let _wired = WiredLimit::max();
        let _stream = GenerationStream::enter();

        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut first_token_time_ms: Option<f64> = None;
        let mut finish_reason: &'static str = "length";
        let mut cancelled = false;

        // === Prefix-cache lookup ===
        //
        // If the incoming prompt is a strict extension of a cached
        // prefix (under the matching model/adapter namespace and tenant
        // `cache_salt`), restore the KV state and prefill only the suffix.
        // A prompt with media skips it: the cache is keyed by token ids,
        // and an image's tokens are the same placeholder id whatever it shows.
        //
        // Scoring the prompt needs the logits of every prompt position, so it
        // is prefilled in full and takes no hit.
        if prompt_logprobs_top_n.is_some() && media.is_some() {
            return Err(ServeError::BadRequest(
                "prompt log-probabilities are not available for a prompt with images or videos"
                    .into(),
            ));
        }
        let prefix_cache =
            prefix_cache.filter(|_| media.is_none() && prompt_logprobs_top_n.is_none());
        let prefix_cache_enabled = prefix_cache
            .as_ref()
            .is_some_and(|pc| pc.lock().is_ok_and(|g| g.is_enabled()));
        let is_hybrid = mamba_cache.is_some();
        let expected_mamba_layers = mamba_cache.as_ref().map(|mc| mc.num_layers());
        let mut preserved_marks: Vec<(usize, pmetal_cache::kv_cache::MambaCache)> = Vec::new();
        let prefix_hit_len: usize = if prefix_cache_enabled && let Some(pc) = prefix_cache.as_ref()
        {
            let mut guard = match pc.lock() {
                Ok(g) => g,
                Err(_) => return Err(ServeError::Busy),
            };
            match guard.lookup_with_diagnostics(
                input_ids,
                cache.config(),
                expected_mamba_layers,
                cache_salt,
            ) {
                Ok(outcome) => match outcome.hit {
                    Some(hit) => {
                        if is_hybrid && hit.restored_state.is_none() {
                            Self::record_cache_why(cache_why, CacheWhy::NoPrefix);
                            0
                        } else {
                            // Replace the freshly-allocated caches with the restored snapshot.
                            *cache = hit.restored_cache;
                            if let Some(state) = hit.restored_state {
                                *mamba_cache = Some(state);
                            }
                            preserved_marks = hit.preserved_marks;
                            Self::record_cache_why(cache_why, CacheWhy::Hit);
                            tracing::debug!(
                                target: "pmetal_serve::prefix_cache",
                                "prefix cache hit: {}/{} tokens restored (hybrid={}, salt={:#x})",
                                hit.prefix_len,
                                input_ids.len(),
                                is_hybrid,
                                cache_salt,
                            );
                            hit.prefix_len
                        }
                    }
                    None => {
                        Self::record_cache_why(cache_why, outcome.why);
                        0
                    }
                },
                Err(e) => {
                    // Dynamic KV cache policy can switch CacheMode (e.g.
                    // Standard -> Quantized) as prompt length crosses a
                    // memory threshold; treat a mode mismatch as a cache
                    // miss rather than failing the request with 500.
                    tracing::debug!(
                        target: "pmetal_serve::prefix_cache",
                        "prefix cache miss due to cache mode shift: {e}"
                    );
                    Self::record_cache_why(cache_why, CacheWhy::AdapterMismatch);
                    0
                }
            }
        } else {
            Self::record_cache_why(cache_why, CacheWhy::Disabled);
            0
        };

        let prefill_slice: &[u32] = &input_ids[prefix_hit_len..];

        // === Prefill (chunked, on possibly shortened suffix) ===
        //
        // `run_cached_prefill_chunks_at` calls `forward` once per chunk, on
        // the generation stream this decode holds. Chunks shrink as the
        // cache deepens (counting a restored prefix), so none runs past the
        // GPU watchdog near the end of a long context. For hybrid models with
        // prefix caching active, we pause at periodic/tail/retry boundaries to
        // snapshot `MambaCache` marks so later diverged or retried requests
        // still reuse most of the prefill.
        let mut hybrid_marks: Vec<(usize, pmetal_cache::kv_cache::MambaCache)> = preserved_marks;
        let prefill_logits = match (media, prompt_logprobs_top_n) {
            (None, None) if is_hybrid && prefix_cache_enabled && !prefill_slice.is_empty() => {
                let boundaries = Self::hybrid_prefill_boundaries(
                    prefix_hit_len,
                    input_ids.len(),
                    cache.config().max_seq_len,
                );
                let mut cursor = prefix_hit_len;
                let mut final_logits = None;
                for (b_idx, &boundary) in boundaries.iter().enumerate() {
                    let seg = &input_ids[cursor..boundary];
                    let logits =
                        run_cached_prefill_chunks_at(seg, cursor, prefill_step_size, |chunk| {
                            model.forward_with_hybrid_cache_last(
                                chunk,
                                None,
                                Some(cache),
                                mamba_cache.as_mut(),
                            )
                        });
                    match logits {
                        Ok(l) => {
                            let is_last = b_idx + 1 == boundaries.len();
                            if !is_last {
                                l.eval();
                                cache.eval();
                                if let Some(mc) = mamba_cache.as_ref() {
                                    mc.eval();
                                    hybrid_marks.push((boundary, mc.clone()));
                                }
                                pmetal_runtime::inline_array::clear_cache();
                            } else {
                                final_logits = Some(l);
                            }
                        }
                        Err(e) => {
                            return Err(ServeError::Model(e));
                        }
                    }
                    cursor = boundary;
                }
                Ok(final_logits.expect("at least one boundary for non-empty prefill"))
            }
            (None, None) => run_cached_prefill_chunks_at(
                prefill_slice,
                prefix_hit_len,
                prefill_step_size,
                |chunk| {
                    // Only the last chunk's last position is sampled from.
                    model.forward_with_hybrid_cache_last(
                        chunk,
                        None,
                        Some(cache),
                        mamba_cache.as_mut(),
                    )
                },
            ),
            (None, Some(top_n)) => {
                let mut scored = Vec::with_capacity(input_ids.len().saturating_sub(1));
                let logits = Self::prefill_scoring(
                    model,
                    cache,
                    mamba_cache.as_mut(),
                    input_ids,
                    prefill_step_size,
                    top_n,
                    &mut scored,
                );
                if logits.is_ok() {
                    on_prompt_logprobs(scored);
                }
                logits
            }
            (Some(media), _) => Self::prefill_media(model, media, cache, mamba_cache.as_mut()),
        }
        .map_err(ServeError::Model)?;

        // === Cache the full-prompt KV state for future hits ===
        if prefix_cache_enabled
            && !prefill_slice.is_empty()
            && let Some(pc) = prefix_cache.as_ref()
            && let Ok(mut guard) = pc.lock()
        {
            prefill_logits.eval();
            cache.eval();
            if let Some(mc) = mamba_cache.as_ref() {
                mc.eval();
                hybrid_marks.push((input_ids.len(), mc.clone()));
                guard.insert_with_marks_and_salt(input_ids, cache, hybrid_marks, cache_salt);
            } else {
                guard.insert_with_salt(input_ids, cache, cache_salt);
            }
        }

        let first_logits = crate::continuous_driver::extract_last_logits(&prefill_logits)?;
        let mut decode_error: Option<ServeError> = None;

        // === Decode loop with 1-step look-ahead ===
        //
        // `decode_pipelined` queues token(i+1)'s forward before token(i) is
        // read back, and the sampler's penalties take each sampled token in
        // on the GPU, so no step's history lags the host.
        let outcome = decode_pipelined(
            &first_logits,
            sampler,
            max_tokens,
            |next_input, i| {
                let next_full =
                    Self::decode_step(model, media, next_input, i, cache, mamba_cache.as_mut())
                        .map_err(ServeError::Model)
                        .map_err(|e| {
                            let message = e.to_string();
                            decode_error = Some(e);
                            pmetal_runtime::compat::Exception::custom(message)
                        })?;
                crate::continuous_driver::extract_last_logits(&next_full).inspect_err(|e| {
                    decode_error = Some(ServeError::Model(
                        pmetal_runtime::compat::Exception::custom(e.to_string()),
                    ));
                })
            },
            |token, logits| {
                if first_token_time_ms.is_none() {
                    first_token_time_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                }

                // Stop-token check (before any side-effects).
                if stop_tokens.contains(&token) {
                    finish_reason = "stop";
                    return std::ops::ControlFlow::Break(());
                }

                // Optional logprobs: compute from the RAW last-position
                // logits (the sampler's filtered log-probs aren't suitable
                // for OpenAI-style reporting). Cheap when top_n is small.
                let logprob_entry = match logprobs_top_n {
                    Some(top_n) => match token_logprobs(logits, token, top_n + 1) {
                        Ok((lp, mut top)) => {
                            top.retain(|(tok, _)| *tok != token);
                            top.truncate(top_n);
                            Some(TokenLogprobEntry {
                                token,
                                logprob: lp,
                                top_logprobs: top,
                            })
                        }
                        Err(_) => None,
                    },
                    None => None,
                };

                generated.push(token);

                // Emit to the caller, logprob entry and all.
                match on_token(token, logprob_entry) {
                    StepOutcome::Continue => {}
                    StepOutcome::Cancel => {
                        cancelled = true;
                        return std::ops::ControlFlow::Break(());
                    }
                }

                // Stop-sequence detection on decoded text (multi-token
                // suffix match via tokenizer). The tokens that complete the
                // match are kept: where the text is cut is the reply's
                // business (see `crate::stop`), and a token can hold text
                // before the stop sequence.
                if detect_stop_sequence_suffix(tokenizer, &generated, stop_sequences).is_some() {
                    finish_reason = "stop";
                    return std::ops::ControlFlow::Break(());
                }
                std::ops::ControlFlow::Continue(())
            },
        );
        if let Err(e) = outcome {
            return Err(decode_error.take().unwrap_or(ServeError::Model(e)));
        }

        if cancelled {
            finish_reason = "cancelled";
        }

        let completion_tokens = generated.len();
        Ok(DecodeRun {
            speculative: None,
            cached_prompt_tokens: prefix_hit_len,
            finish_reason,
            first_token_time_ms,
            completion_tokens,
        })
    }
    /// What a GPU request needs on the model thread, besides the model.
    pub(super) fn gpu_request_context(&self) -> GpuRequestContext {
        GpuRequestContext {
            model_path: self.model_path.clone(),
            max_seq_len: self.max_seq_len,
            cache_request: self.cache_request,
            tokenizer: Arc::clone(&self.tokenizer),
            prefix_cache: Arc::clone(&self.prefix_cache),
            active_adapter: Arc::clone(&self.active_adapter),
        }
    }
}
