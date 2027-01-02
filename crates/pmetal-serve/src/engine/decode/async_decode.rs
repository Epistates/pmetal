//! Async decode loop driver with prefix-cache lookup and look-ahead decoding.

#[allow(unused_imports)]
use super::super::*;

impl InferenceEngine {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine) fn run_async_decode<E>(
        model: &mut DynamicModel,
        cache: &mut KVCache,
        mamba_cache: &mut Option<MambaCache>,
        sampler: &mut DecodeSampler,
        tokenizer: &pmetal_data::Tokenizer,
        input_ids: &[u32],
        max_tokens: usize,
        stop_tokens: &[u32],
        stop_sequences: Vec<String>,
        logprobs_top_n: Option<usize>,
        label_logits: Option<(&[u32], &mut Vec<f32>)>,
        prompt_logprobs_top_n: Option<usize>,
        prefill_step_size: usize,
        prefix_cache: Option<&Arc<Mutex<pmetal_cache::prefix_cache::PrefixCache>>>,
        paged_prefix: Option<&SharedPagedPrefixSlot>,
        paged_prefix_counters: Option<&Arc<PagedPrefixCounters>>,
        cache_salt: u64,
        media_digest: Option<[u8; 32]>,
        cache_why: Option<&Arc<std::sync::atomic::AtomicU8>>,
        cached_tokens_slot: Option<&Arc<std::sync::atomic::AtomicUsize>>,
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

        let mut completion_tokens = 0;
        let mut stops = StopWindow::new(stop_sequences);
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
        let can_reuse_prefix = media.is_none() && prompt_logprobs_top_n.is_none();
        let prefix_cache = prefix_cache.filter(|_| can_reuse_prefix);
        let paged_prefix = paged_prefix.filter(|_| can_reuse_prefix);
        let prefix_cache_enabled = prefix_cache
            .as_ref()
            .is_some_and(|pc| pc.lock().is_ok_and(|g| g.is_enabled()));
        let is_hybrid = mamba_cache.is_some();
        let expected_mamba_layers = mamba_cache.as_ref().map(|mc| mc.num_layers());
        let paged_namespace = prefix_cache
            .as_ref()
            .and_then(|pc| pc.lock().ok())
            .map(|g| g.model_namespace().to_owned())
            .unwrap_or_default();
        let salt_bytes = (cache_salt != 0).then(|| cache_salt.to_le_bytes());
        let mut preserved_marks: Vec<(usize, pmetal_cache::kv_cache::MambaCache)> = Vec::new();

        // Check block-paged RAM/SSD prefix store first when configured for dense standard caches.
        let mut paged_hit_len = 0usize;
        let mut paged_attempted = false;
        if !is_hybrid
            && cache.config().is_full_dense()
            && let Some(paged_arc) = paged_prefix
            && let Some(store_arc) = paged_arc.lock().ok().and_then(|g| g.clone())
            && let Ok(mut store) = store_arc.lock()
        {
            let sc = &store.config().kv_config;
            let cc = cache.config();
            let compatible = sc.mode == cc.mode
                && sc.num_layers == cc.num_layers
                && sc.num_kv_heads == cc.num_kv_heads
                && sc.head_dim == cc.head_dim
                && sc.value_head_dim == cc.value_head_dim
                && sc.dtype == cc.dtype
                && sc.max_seq_len >= cc.max_seq_len;
            if compatible {
                paged_attempted = true;
                let paged_key = pmetal_cache::paged_prefix::PagedPrefixKey {
                    namespace: &paged_namespace,
                    cache_salt: salt_bytes.as_ref().map(<[u8; 8]>::as_slice),
                    media_digest,
                    tokens: input_ids,
                };
                match store.lookup_prefix_blocks(&paged_key) {
                    Ok(res) if res.matched_tokens > 0 => {
                        if let Some(restored) = res.kv_cache {
                            *cache = restored;
                            if let Some(counters) = paged_prefix_counters {
                                counters.record(res.ram_blocks, res.ssd_promoted_blocks);
                            }
                            Self::record_cache_why(cache_why, CacheWhy::Hit);
                            paged_hit_len = res.matched_tokens;
                        }
                    }
                    Ok(_) => {}
                    Err(e) => {
                        tracing::debug!(
                            target: "pmetal_serve::prefix_cache",
                            "paged prefix cache lookup skipped: {e}"
                        );
                    }
                }
            }
        }

        let prefix_hit_len: usize = if paged_hit_len > 0 {
            paged_hit_len
        } else if prefix_cache_enabled && let Some(pc) = prefix_cache.as_ref() {
            let mut guard = match pc.lock() {
                Ok(g) => g,
                Err(_) => return Err(ServeError::Busy),
            };
            match guard.lookup_with_media(
                input_ids,
                cache.config(),
                expected_mamba_layers,
                cache_salt,
                media_digest,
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
            let why = if paged_attempted {
                CacheWhy::NoPrefix
            } else {
                CacheWhy::Disabled
            };
            Self::record_cache_why(cache_why, why);
            0
        };
        if let Some(slot) = cached_tokens_slot {
            slot.store(prefix_hit_len, std::sync::atomic::Ordering::Release);
        }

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
        if can_reuse_prefix && !prefill_slice.is_empty() {
            let mut evaluated = false;
            if !is_hybrid
                && cache.config().is_full_dense()
                && let Some(paged_arc) = paged_prefix
                && let Some(store_arc) = paged_arc.lock().ok().and_then(|g| g.clone())
                && let Ok(mut store) = store_arc.lock()
            {
                prefill_logits.eval();
                cache.eval();
                evaluated = true;
                let paged_key = pmetal_cache::paged_prefix::PagedPrefixKey {
                    namespace: &paged_namespace,
                    cache_salt: salt_bytes.as_ref().map(<[u8; 8]>::as_slice),
                    media_digest,
                    tokens: input_ids,
                };
                if let Err(e) = store.insert_prefix_blocks(&paged_key, cache) {
                    tracing::debug!(
                        target: "pmetal_serve::prefix_cache",
                        "paged prefix cache insert skipped: {e}"
                    );
                }
            }
            if prefix_cache_enabled
                && let Some(pc) = prefix_cache.as_ref()
                && let Ok(mut guard) = pc.lock()
            {
                if !evaluated {
                    prefill_logits.eval();
                    cache.eval();
                }
                if let Some(mc) = mamba_cache.as_ref() {
                    mc.eval();
                    hybrid_marks.push((input_ids.len(), mc.clone()));
                    guard.insert_with_marks_salt_and_media(
                        input_ids,
                        cache,
                        hybrid_marks,
                        cache_salt,
                        media_digest,
                    );
                } else {
                    guard.insert_with_media(input_ids, cache, cache_salt, media_digest);
                }
            }
        }

        let is_quant_cache = !cache.config().is_full_dense();
        let mut exact_taint = crate::contracts::ProvenanceTaint::NONE;
        if is_quant_cache {
            exact_taint.insert(crate::contracts::ProvenanceTaint::QUANTIZED_DEMOTION);
        }
        let exact_cert = crate::contracts::ExactnessCertificate::certify(
            crate::contracts::ServingEngineKind::Mlx,
            crate::contracts::SamplingModeClass::Greedy,
            exact_taint,
            None,
        );

        let first_logits = crate::continuous_driver::extract_last_logits(&prefill_logits)?;
        // A reranker conditions on a fixed set of labels. Read only those
        // logits, before sampling, EOS handling or a top-k approximation.
        if let Some((labels, scores)) = label_logits {
            *scores = rerank_logits(&first_logits, labels)?;
            return Ok(DecodeRun {
                speculative: None,
                cached_prompt_tokens: prefix_hit_len,
                finish_reason: "stop",
                first_token_time_ms: None,
                completion_tokens: 0,
                exactness: exact_cert,
            });
        }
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

                completion_tokens += 1;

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
                if stops.push(tokenizer, token).is_some() {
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

        Ok(DecodeRun {
            speculative: None,
            cached_prompt_tokens: prefix_hit_len,
            finish_reason,
            first_token_time_ms,
            completion_tokens,
            exactness: exact_cert,
        })
    }
}

fn rerank_logits(first_logits: &Array, labels: &[u32]) -> ServeResult<Vec<f32>> {
    let width = first_logits.size();
    if labels
        .iter()
        .any(|&id| id > i32::MAX as u32 || id as usize >= width)
    {
        return Err(ServeError::unsupported(
            "model",
            "reranking label exceeds the model vocabulary",
        ));
    }
    let indices = Array::from_i32_slice(&labels.iter().map(|&id| id as i32).collect::<Vec<_>>());
    let selected = first_logits
        .reshape(&[-1])
        .take_axis(&indices, 0)
        .as_type::<f32>();
    selected
        .try_eval()
        .map_err(|e| ServeError::Internal(format!("reranking: {e}")))?;
    pmetal_runtime::check_unobserved_error()
        .map_err(|e| ServeError::Internal(format!("reranking: {e}")))?;
    Ok(selected.as_slice::<f32>().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rerank_gathers_labels_in_order_from_only_the_final_position() {
        let logits = Array::from_f32_slice(&[1., 2., 3., -7., 100., -8.], &[1, 2, 3]);
        let last = crate::continuous_driver::extract_last_logits(&logits).unwrap();
        assert_eq!(rerank_logits(&last, &[2, 0]).unwrap(), [-8., -7.]);
        assert!(rerank_logits(&last, &[3]).is_err());
    }
}
