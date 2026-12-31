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
            PromptMedia::Glimmer { items } => {
                let DynamicModel::MuseGlimmer(model) = &mut state.model else {
                    return Err(ServeError::Internal(
                        "Glimmer vision requires a Glimmer decoder".into(),
                    ));
                };
                if state.glimmer_vision.is_none() {
                    state.glimmer_vision = Some(
                        pmetal_models::architectures::glimmer_vision::GlimmerVision::load_for_decoder(
                            model_path,model,
                        )?,
                    );
                }
                let vision = state.glimmer_vision.as_ref().expect("loaded above");
                let embeddings = vision.encode_media(items)?.merge(model, input_ids)?;
                Ok(MediaForward::Glimmer { embeddings })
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
            PromptMedia::MiniCpmO {
                images,
                audios,
                special_ids,
            } => {
                if !images.is_empty() && state.minicpmo_vision.is_none() {
                    let started = Instant::now();
                    state.minicpmo_vision = Some(MiniCpmOVisionModel::load(model_path)?);
                    tracing::info!(
                        elapsed_s = format!("{:.1}", started.elapsed().as_secs_f64()),
                        "MiniCPM-o vision tower loaded"
                    );
                }
                #[cfg(feature = "speech")]
                if !audios.is_empty() && state.minicpmo_audio.is_none() {
                    let started = Instant::now();
                    state.minicpmo_audio = Some(
                        pmetal_speech::omni::minicpmo::MiniCpmOAudioEncoder::load(model_path)
                            .map_err(|e| ServeError::Internal(e.to_string()))?,
                    );
                    tracing::info!(
                        elapsed_s = format!("{:.1}", started.elapsed().as_secs_f64()),
                        "MiniCPM-o audio encoder loaded"
                    );
                }
                #[cfg(not(feature = "speech"))]
                if !audios.is_empty() {
                    return Err(ServeError::BadRequest(
                        "audio inputs require building pmetal-serve with --features speech".into(),
                    ));
                }
                let image_bounds = special_ids.image_bounds(input_ids);
                let target_sizes: Vec<[usize; 2]> = images
                    .iter()
                    .flat_map(|img| img.patches.iter().map(|p| p.target_size))
                    .collect();
                if image_bounds.len() != target_sizes.len() {
                    return Err(ServeError::BadRequest(format!(
                        "MiniCPM-o image span count ({}) does not match slice count ({})",
                        image_bounds.len(),
                        target_sizes.len()
                    )));
                }
                let (slice_features, positions) = if !images.is_empty() {
                    let vision = state.minicpmo_vision.as_ref().expect("loaded above");
                    let feats = vision.encode_images(images)?;
                    let pos = if vision.config.uses_mrope_canvas() {
                        compute_canvas_rope_index(
                            input_ids,
                            &image_bounds,
                            &target_sizes,
                            *special_ids,
                            0,
                        )
                    } else {
                        pmetal_models::architectures::minicpmo_vision::expand_1d_positions(
                            input_ids.len(),
                            0,
                        )
                    };
                    (feats, pos)
                } else {
                    (
                        Vec::new(),
                        pmetal_models::architectures::minicpmo_vision::expand_1d_positions(
                            input_ids.len(),
                            0,
                        ),
                    )
                };
                let audio_bounds = special_ids.audio_bounds(input_ids);
                let audio_features: Vec<Array> = if !audios.is_empty() {
                    #[cfg(feature = "speech")]
                    {
                        let audio_enc = state.minicpmo_audio.as_ref().expect("loaded above");
                        let mut feats = Vec::with_capacity(audios.len());
                        for clip in audios {
                            let wav = Array::from_f32_slice(clip, &[clip.len() as i32]);
                            let encoded = audio_enc
                                .encode_waveform(&wav)
                                .map_err(|e| ServeError::Internal(e.to_string()))?;
                            feats.push(encoded.reshape(&[encoded.dim(1), encoded.dim(2)]));
                        }
                        feats
                    }
                    #[cfg(not(feature = "speech"))]
                    {
                        let _ = &audio_bounds;
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                let ids: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
                let ids_arr = Array::from_i32_slice_shaped(&ids, &[1, ids.len() as i32]);
                let qwen = state.model.as_qwen3_next_mut().ok_or_else(|| {
                    ServeError::Internal("a MiniCPM-o checkpoint loaded another model".into())
                })?;
                let text = pmetal_runtime::compat::Module::forward(
                    &mut qwen.model.embed_tokens,
                    &ids_arr,
                )?;
                let mut embeddings = if !slice_features.is_empty() {
                    merge_minicpmo_vision_features(&text, &slice_features, &image_bounds)?
                } else {
                    text
                };
                if !audio_features.is_empty() {
                    embeddings = pmetal_models::architectures::minicpmo_vision::merge_minicpmo_stream_audio_features(
                        &embeddings,
                        &audio_features,
                        &audio_bounds,
                    )?;
                }
                Ok(MediaForward::Qwen3_5 {
                    embeddings,
                    input_ids: ids_arr,
                    positions: positions.array(),
                    deepstack: None,
                    next_position: positions.next_position,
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
            MediaForward::Glimmer { embeddings } => {
                let DynamicModel::MuseGlimmer(model) = model else {
                    return Err(pmetal_runtime::compat::Exception::custom(
                        "Glimmer vision requires a Glimmer decoder",
                    ));
                };
                model.forward_embeddings_last(embeddings.clone(), cache)
            }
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
            None
            | Some(
                MediaForward::Glimmer { .. }
                | MediaForward::Inkling2 { .. }
                | MediaForward::Gemma4 { .. },
            ) => model.forward_with_hybrid_cache_last(input, None, Some(cache), mamba_cache),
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

    /// What a GPU request needs on the model thread, besides the model.
    pub(super) fn gpu_request_context(&self) -> GpuRequestContext {
        GpuRequestContext {
            model_path: self.model_path.clone(),
            max_seq_len: self.max_seq_len,
            cache_request: self.cache_request,
            tokenizer: Arc::clone(&self.tokenizer),
            prefix_cache: Arc::clone(&self.prefix_cache),
            paged_prefix: Arc::clone(&self.paged_prefix),
            paged_prefix_counters: Arc::clone(&self.paged_prefix_counters),
            active_adapter: Arc::clone(&self.active_adapter),
        }
    }
}

mod async_decode;
