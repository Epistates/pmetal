//! InferenceEngine construction, cache/speculation/adapter/batching config, and metadata.

#[allow(unused_imports)]
use super::*;

/// Effective per-token KV cache footprint used for continuous-batching block
/// admission budgets. Uses [`FusedBatchKVCache::bytes_for`] for compressed
/// uniform modes (`Quantized`, `AsymmetricQuantized`, `TurboQuant`) so reduced
/// KV precision unlocks proportional concurrent slots.
pub(super) fn continuous_kv_bytes_per_token(
    cache_config: &KVCacheConfig,
    max_seq_len: usize,
) -> usize {
    if cache_config.supports_fused_batch() && !cache_config.is_full_dense() {
        pmetal_cache::kv_cache::FusedBatchKVCache::bytes_for(cache_config, 1, max_seq_len.max(1))
            .div_ceil(max_seq_len.max(1))
            .max(1)
    } else {
        cache_config.admission_bytes_per_token()
    }
}

impl EngineState {
    fn adapter_head(
        &self,
        path: &Path,
    ) -> ServeResult<Option<pmetal_models::pooling::PreparedSentenceTransformerPipeline>> {
        // A conventional weight file identifies the whole adapter bundle.
        let dir = if path.is_dir() {
            path
        } else if matches!(
            path.file_name().and_then(|v| v.to_str()),
            Some("adapter_model.safetensors" | "lora_weights.safetensors")
        ) {
            path.parent().unwrap_or(Path::new("."))
        } else {
            return Ok(None);
        };
        let head = pmetal_models::pooling::SentenceTransformerPipeline::from_dir(dir)
            .and_then(|pipeline| pipeline.map(|p| p.prepare()).transpose())
            .map_err(|e| ServeError::invalid("path", format!("invalid adapter head: {e}")))?;
        if let Some(h) = &head
            && !self.embedding_head.as_ref().is_some_and(|base| {
                base.modes() == h.modes()
                    && base.include_prompt() == h.include_prompt()
                    && base.config().normalize == h.config().normalize
                    && base.projection_dimensions() == h.projection_dimensions()
            })
        {
            return Err(ServeError::invalid(
                "path",
                "adapter embedding head is incompatible with the base pipeline",
            ));
        }
        Ok(head)
    }
}

impl InferenceEngine {
    /// Apply a bundled embedding head to a backbone already loaded with
    /// startup LoRA weights. Call before exposing the engine to requests.
    pub fn with_startup_adapter_head(self, path: &Path) -> ServeResult<Self> {
        let path = path.to_owned();
        self.model
            .call(move |state| -> ServeResult<()> {
                if let Some(head) = state.adapter_head(&path)? {
                    state.embedding_head = Some(head);
                }
                Ok(())
            })
            .map_err(|_| ServeError::ModelNotLoaded)??;
        Ok(self)
    }

    pub(super) fn create_request_caches(
        model: &DynamicModel,
        model_path: &Path,
        max_seq_len: usize,
        request: CacheModeRequest,
    ) -> (KVCache, Option<MambaCache>) {
        let base_cache = model.decode_cache_config(max_seq_len);
        let selection =
            select_cache_mode_for_model(&base_cache, model_path, model.num_parameters(), request);
        log_cache_selection(&selection, max_seq_len);
        let cache = DynamicModel::cache_from_config(base_cache, selection.mode);
        let mamba_cache = model.create_mamba_cache();
        (cache, mamba_cache)
    }

    /// Create a new inference engine, loading the model with `load`.
    ///
    /// `load` runs on the engine's model thread, where the model stays: it
    /// has to be built there, since arrays it leaves unevaluated can't be
    /// evaluated on any other thread. Returns once the model is loaded, or
    /// with the error `load` returned.
    pub fn new(
        load: impl FnOnce() -> anyhow::Result<DynamicModel> + Send + 'static,
        tokenizer: pmetal_data::Tokenizer,
        model_id: String,
        model_path: &std::path::Path,
        max_seq_len: usize,
    ) -> anyhow::Result<Self> {
        Self::new_with_backend(
            load,
            tokenizer,
            model_id,
            model_path,
            max_seq_len,
            true,
            4096,
        )
    }

    /// Create a new inference engine with explicit backend controls. See
    /// [`new`](Self::new) for `load`.
    pub fn new_with_backend(
        load: impl FnOnce() -> anyhow::Result<DynamicModel> + Send + 'static,
        tokenizer: pmetal_data::Tokenizer,
        model_id: String,
        model_path: &std::path::Path,
        max_seq_len: usize,
        ane_enabled: bool,
        ane_max_seq_len: usize,
    ) -> anyhow::Result<Self> {
        let mut embedding = retrieval::EmbeddingProfile::read(model_path, &model_id);
        let pipeline = embedding.pending_pipeline.take();
        let encoder = pipeline
            .as_ref()
            .map(|pipeline| model_path.join(&pipeline.config().transformer_path));
        let model_path = encoder.as_deref().unwrap_or(model_path);
        let chat_template = tokenizer.chat_template(model_path, &model_id);

        // Collect stop tokens from all available sources using the canonical
        // `collect_all_stop_tokens` implementation from pmetal-data.
        // This merges generation_config.json EOS, chat-template EOS, tokenizer
        // EOS, and 11 well-known special token probes — deduplicated.
        let template_type: Option<ChatTemplateType> = Some(chat_template.template_type);
        let stop_token_ids = collect_all_stop_tokens(model_path, &tokenizer, template_type);

        let (preferred_backend, tp_config_json) =
            match std::fs::read_to_string(model_path.join("config.json")) {
                Ok(config_text) => match serde_json::from_str::<serde_json::Value>(&config_text) {
                    Ok(config_json) => {
                        let backend = select_accelerated_backend(&config_json, ane_enabled)
                            .map_err(anyhow::Error::msg)?;
                        (backend, Some(config_json))
                    }
                    Err(err) if ane_enabled => {
                        anyhow::bail!("--ane was asked for, but config.json does not parse: {err}")
                    }
                    Err(_) => (PreferredGenerationBackend::Gpu, None),
                },
                Err(err) if ane_enabled => {
                    anyhow::bail!("--ane was asked for, but config.json cannot be read: {err}")
                }
                Err(_) => (PreferredGenerationBackend::Gpu, None),
            };

        let load_started = Instant::now();
        let continuous_depth = Arc::new(ContinuousDepthCounters::default());
        let continuous_depth_thread = Arc::clone(&continuous_depth);
        let continuous_burst_counters = Arc::new(ContinuousBurstCounters::default());
        let continuous_burst_thread = Arc::clone(&continuous_burst_counters);
        let direct_metal_ready = Arc::new(AtomicBool::new(false));
        let direct_metal_source = Arc::new(Mutex::new(None));
        let direct_metal_env = std::env::var("PMETAL_DIRECT_METAL").is_ok_and(|v| {
            v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("auto")
        });
        let dm_path_for_thread = model_path.to_path_buf();
        let dm_ready_thread = Arc::clone(&direct_metal_ready);
        let dm_source_thread = Arc::clone(&direct_metal_source);
        let dm_max_seq = max_seq_len.clamp(64, 32_768);
        let model_info = Arc::new(std::sync::OnceLock::new());
        let info_thread = Arc::clone(&model_info);

        let model = ModelThread::spawn_with_background(
            "pmetal-model",
            move || {
                load().and_then(|mut model| {
                    let (encoder_limit, classifier) = match &model {
                        DynamicModel::Bert(encoder) => (Some(encoder.max_sequence_length()), encoder.classifier_metadata().cloned()),
                        _ => (None, None),
                    };
                    info_thread.set((model.num_parameters(), encoder_limit, classifier)).expect("the loader runs once");
                    if let Ok(group) = pmetal_runtime::distributed::Group::init(false)
                        && group.size() > 1
                    {
                        let world_size = group.size();
                        #[cfg(feature = "distributed")]
                        {
                            if let Some(cfg) = tp_config_json.as_ref() {
                                let arch = cfg
                                    .get("architectures")
                                    .and_then(|v| v.as_array())
                                    .and_then(|a| a.first())
                                    .and_then(|v| v.as_str())
                                    .or_else(|| cfg.get("model_type").and_then(|v| v.as_str()))
                                    .unwrap_or("");
                                let plan = pmetal_distributed::tensor_parallel::plan::build_plan(
                                    arch,
                                    cfg,
                                    world_size as usize,
                                )
                                .map_err(|e| {
                                    anyhow::anyhow!("tensor-parallel sharding plan failed: {e}")
                                })?;
                                let sharded = model
                                    .apply_sharding_plan(&plan, Arc::new(group))
                                    .map_err(|e| {
                                        anyhow::anyhow!("tensor-parallel model sharding failed: {e}")
                                    })?;
                                tracing::info!(
                                    world_size,
                                    arch,
                                    sharded_linears = sharded,
                                    "Inference engine applied tensor-parallel sharding plan"
                                );
                            } else {
                                tracing::warn!(
                                    world_size,
                                    "Distributed group active, but config.json is unavailable to build a tensor-parallel sharding plan; running replicated"
                                );
                            }
                        }
                        #[cfg(not(feature = "distributed"))]
                        {
                            let _ = &tp_config_json;
                            match model.shard_for_tensor_parallel(Arc::new(group)) {
                                Ok(true) => tracing::info!(
                                    world_size,
                                    "Inference engine sharded model across JACCL tensor-parallel ranks"
                                ),
                                Ok(false) => tracing::warn!(
                                    world_size,
                                    "Distributed group active, but tensor parallelism is not supported for this architecture; running replicated"
                                ),
                                Err(e) => return Err(anyhow::anyhow!(
                                    "tensor-parallel model sharding failed: {e}"
                                )),
                            }
                        }
                    }
                    let embedding_head = pipeline.map(|p| p.prepare()).transpose()
                        .map_err(|e| anyhow::anyhow!("embedding head: {e}"))?;
                    let (direct_metal, dm_source) = if direct_metal_env
                        && preferred_backend == PreferredGenerationBackend::Gpu
                        && pmetal_models::speculator::is_direct_metal_eligible_path(&dm_path_for_thread)
                    {
                        match pmetal_models::speculator::try_load_direct_metal_decoder(
                            &dm_path_for_thread,
                            dm_max_seq,
                            Some(16),
                        ) {
                            Ok((decoder, src)) => {
                                tracing::info!(
                                    model = %dm_path_for_thread.display(),
                                    source = src,
                                    max_seq = dm_max_seq,
                                    "Serving engine enabled DirectMetalDecoder fast path"
                                );
                                dm_ready_thread.store(true, Ordering::Release);
                                if let Ok(mut g) = dm_source_thread.lock() {
                                    *g = Some(src);
                                }
                                (Some(decoder), Some(src))
                            }
                            Err(reason) => {
                                tracing::warn!(
                                    model = %dm_path_for_thread.display(),
                                    reason = %reason,
                                    "DirectMetalDecoder unavailable for checkpoint; falling back to MLX DynamicModel"
                                );
                                (None, None)
                            }
                        }
                    } else {
                        (None, None)
                    };
                    Ok(EngineState {
                        embedding_head,
                        adapter_heads: Default::default(),
                        model,
                        direct_metal,
                        direct_metal_source: dm_source,
                        continuous: None,
                        continuous_depth: continuous_depth_thread,
                        continuous_burst_counters: continuous_burst_thread,
                        qwen_vision: None,
                        inkling_vision: None,
                        glimmer_vision:None,
                        gemma4_vision: None,
                        minicpmo_vision: None,
                        #[cfg(feature = "speech")]
                        minicpmo_audio: None,
                        #[cfg(feature = "speech")]
                        minicpmo_tts: None,
                        #[cfg(feature = "speech")]
                        minicpmo_token2wav: None,
                        #[cfg(feature = "speech")]
                        realtime_sessions: Default::default(),
                        speculator: None,
                        adapters: crate::adapters::AdapterRuntime::new(),
                    })
                })
            },
            continuous_step,
        )
        .map_err(|e| match e {
            ModelThreadStartError::Init(e) => e,
            other => anyhow::anyhow!("{other}"),
        })?;

        tracing::info!(
            "Inference engine ready: model_id={}, stop_tokens={:?}",
            model_id,
            stop_token_ids
        );
        tracing::info!(
            model = %model_path.display(),
            backend = ?preferred_backend,
            ane_enabled,
            ane_max_seq_len,
            "Selected serving generation backend"
        );

        let canonical_ns = model_path
            .canonicalize()
            .unwrap_or_else(|_| model_path.to_path_buf())
            .display()
            .to_string();
        let vision = Vision::detect(model_path);
        let has_vision = !matches!(vision, Vision::Unsupported(_));
        let has_thinking = chat_template.has_thinking();
        let load_duration_ns = load_started.elapsed().as_nanos() as u64;
        let (num_params, encoder_limit, classifier) =
            model_info.get().expect("model loading succeeded").clone();
        let model_meta = ModelMetadata::from_model(
            &model_id,
            model_path,
            num_params,
            classifier,
            has_vision,
            has_thinking,
            load_duration_ns,
        );
        Ok(Self {
            model,
            tokenizer: Arc::new(tokenizer),
            chat_template,
            vocab: Arc::new(std::sync::OnceLock::new()),
            grammar: Arc::new(std::sync::OnceLock::new()),
            model_vocab: model_vocab_size(model_path),
            embedding,
            encoder_only: encoder_limit.is_some(),
            vision,
            model_id,
            model_path: model_path.to_path_buf(),
            max_seq_len,
            context_tokens: pmetal_data::inference_config::context_window(model_path)
                .map_or(max_seq_len, |window| window.min(max_seq_len))
                .min(encoder_limit.unwrap_or(usize::MAX)),
            ane_max_seq_len,
            ane_draft_path: None,
            backend: preferred_backend,
            stop_token_ids,
            created_at: chrono::Utc::now().timestamp(),
            cache_request: CacheModeRequest::default(),
            prefix_cache: Arc::new(Mutex::new(
                pmetal_cache::prefix_cache::PrefixCache::new(
                    DEFAULT_PREFIX_CACHE_ENTRIES,
                    DEFAULT_PREFIX_CACHE_BYTES,
                )
                .with_model_namespace(format!("{canonical_ns}|fp8=false")),
            )),
            paged_prefix: Arc::new(Mutex::new(None)),
            paged_prefix_counters: Arc::new(PagedPrefixCounters::default()),
            continuous: Mutex::new(None),
            continuous_depth,
            continuous_burst_counters,
            direct_metal_ready,
            direct_metal_source,
            adapter_reservation: Arc::new(Mutex::new(AdapterReservation::default())),
            speculation: Mutex::new(None),
            active_adapter: Arc::new(Mutex::new(None)),
            multi_lora_active: Arc::new(AtomicBool::new(false)),
            model_meta,
            #[cfg(feature = "distributed")]
            disaggregated_prefill: Arc::new(Mutex::new(None)),
        })
    }

    /// Draft with the DFlash draft model in `path` when generating on the ANE
    /// (run on the GPU, reading the ANE model's hidden states).
    pub fn with_ane_drafter(mut self, path: std::path::PathBuf) -> Self {
        self.ane_draft_path = Some(path);
        self
    }

    /// Whether the loaded model directory is eligible for `DirectMetalDecoder`
    /// (dense `llama`, `qwen2`, `qwen3`, or `mistral` GGUF / SafeTensors).
    #[must_use]
    pub fn is_direct_metal_eligible(&self) -> bool {
        self.backend == PreferredGenerationBackend::Gpu
            && !self.encoder_only
            && pmetal_models::speculator::is_direct_metal_eligible_path(&self.model_path)
    }

    /// Whether `DirectMetalDecoder` is currently active on the model thread.
    #[must_use]
    pub fn direct_metal_active(&self) -> bool {
        self.direct_metal_ready.load(Ordering::Acquire)
    }

    /// Weight backing format (`"gguf"` or `"safetensors"`) when DirectMetal is active.
    #[must_use]
    pub fn direct_metal_source(&self) -> Option<&'static str> {
        self.direct_metal_source.lock().ok().and_then(|g| *g)
    }

    /// Attempt to load and activate `DirectMetalDecoder` on the model thread
    /// with seamless fallback to `DynamicModel` if the checkpoint is ineligible.
    pub fn try_enable_direct_metal(&self) -> bool {
        if self.direct_metal_active() {
            return true;
        }
        if !self.is_direct_metal_eligible() {
            return false;
        }
        let path = self.model_path.clone();
        let max_seq = self.max_seq_len.clamp(64, 32_768);
        let kv_bits = if let Some(bits) = self.cache_request.kv_quant {
            Some(bits)
        } else if let Some(k_bits) = self.cache_request.kv_k_bits {
            Some(k_bits)
        } else {
            Some(16)
        };
        let ready = Arc::clone(&self.direct_metal_ready);
        let source_slot = Arc::clone(&self.direct_metal_source);
        self.model
            .call(move |state| {
                match pmetal_models::speculator::try_load_direct_metal_decoder(
                    &path, max_seq, kv_bits,
                ) {
                    Ok((decoder, src)) => {
                        state.direct_metal = Some(decoder);
                        state.direct_metal_source = Some(src);
                        ready.store(true, Ordering::Release);
                        if let Ok(mut g) = source_slot.lock() {
                            *g = Some(src);
                        }
                        tracing::info!(
                            model = %path.display(),
                            source = src,
                            max_seq,
                            "DirectMetalDecoder activated on serving engine"
                        );
                        true
                    }
                    Err(reason) => {
                        tracing::warn!(
                            model = %path.display(),
                            reason = %reason,
                            "DirectMetalDecoder load failed; retaining MLX DynamicModel"
                        );
                        false
                    }
                }
            })
            .unwrap_or(false)
    }

    /// Disable and free `DirectMetalDecoder` on the model thread (reverting to MLX).
    pub fn disable_direct_metal(&self) {
        self.direct_metal_ready.store(false, Ordering::Release);
        if let Ok(mut g) = self.direct_metal_source.lock() {
            *g = None;
        }
        let _ = self.model.submit(|state| {
            state.direct_metal = None;
            state.direct_metal_source = None;
        });
    }

    /// Active primary serving engine kind for telemetry and `X-PMetal-Engine` headers.
    #[must_use]
    pub fn active_engine_kind(&self) -> crate::contracts::ServingEngineKind {
        if self.backend == PreferredGenerationBackend::Ane {
            crate::contracts::ServingEngineKind::Ane
        } else if self.direct_metal_active() {
            crate::contracts::ServingEngineKind::DirectMetal
        } else if self.continuous_batching_enabled() {
            crate::contracts::ServingEngineKind::MlxContinuous
        } else if self.speculation().is_some() {
            crate::contracts::ServingEngineKind::MlxSpeculative
        } else {
            crate::contracts::ServingEngineKind::Mlx
        }
    }

    /// Snapshot cumulative shared-prefix burst coalescing and GPU blit-clone stats.
    #[must_use]
    pub fn prefix_burst_stats(&self) -> crate::continuous_pump::PrefixBurstStats {
        self.continuous_burst_counters.burst_snapshot()
    }

    /// Snapshot cumulative continuous-batching partial-emit, overshoot, and replay stats.
    #[must_use]
    pub fn spec_pump_stats(&self) -> crate::continuous_pump::SpecPumpStats {
        self.continuous_burst_counters.spec_snapshot()
    }

    /// Preview the formal [`crate::contracts::ExactnessCertificate`] that a request with `params`
    /// will receive so HTTP handlers can enforce fail-closed
    /// `X-PMetal-Min-Exactness` admission checks and stamp SSE response headers
    /// before starting GPU work.
    #[must_use]
    pub fn certify_request_preview(
        &self,
        params: &SamplingParams,
        has_media: bool,
        will_batch: bool,
    ) -> crate::contracts::ExactnessCertificate {
        use crate::contracts::{
            ExactnessCertificate, ProvenanceTaint, SamplingModeClass, ServingEngineKind,
        };

        let sampling_mode = SamplingModeClass::classify(
            params.temperature,
            params.seed.is_some(),
            params.constraint.is_some(),
        );
        let spec_info = self.speculation();
        let mut taint = ProvenanceTaint::NONE;
        let is_quant_cache = self.cache_request.kv_quant.is_some()
            || self.cache_request.kv_k_bits.is_some()
            || self.cache_request.kv_v_bits.is_some()
            || self.cache_request.kv_turboquant
            || self.cache_request.kv_turboquant_preset.is_some()
            || self.cache_request.fp8;
        if is_quant_cache {
            taint.insert(ProvenanceTaint::QUANTIZED_DEMOTION);
        }

        let dm_eligible = self.direct_metal_active()
            && !will_batch
            && !has_media
            && params.adapter.is_none()
            && spec_info.is_none()
            && params.constraint.is_none()
            && params.thinking_budget.is_none()
            && params.prompt_logprobs_top_n.is_none()
            && params.logit_bias.is_empty()
            && params
                .repetition_penalty
                .is_none_or(|p| (p - 1.0).abs() < 1e-6)
            && params.frequency_penalty.is_none_or(|p| p == 0.0)
            && params.presence_penalty.is_none_or(|p| p == 0.0);

        let (engine, strategy) = if self.backend == PreferredGenerationBackend::Ane {
            taint.insert(ProvenanceTaint::QUANTIZED_DEMOTION);
            (ServingEngineKind::Ane, None)
        } else if will_batch {
            taint.insert(ProvenanceTaint::NON_DETERMINISTIC_BATCH);
            (ServingEngineKind::MlxContinuous, None)
        } else if dm_eligible {
            (ServingEngineKind::DirectMetal, None)
        } else if let Some(info) = spec_info
            && !has_media
            && params.logprobs_top_n.is_none()
            && params.prompt_logprobs_top_n.is_none()
        {
            (
                ServingEngineKind::MlxSpeculative,
                Some(info.kind.to_string()),
            )
        } else {
            #[cfg(feature = "distributed")]
            if self.has_disaggregated_prefill() && !has_media && params.adapter.is_none() {
                taint.insert(ProvenanceTaint::SPLIT_PREFILL);
            }
            (ServingEngineKind::Mlx, None)
        };

        ExactnessCertificate::certify(engine, sampling_mode, taint, strategy)
    }

    /// Choose every request's KV cache as `request` asks, by the one policy
    /// `pmetal infer` uses (see [`pmetal_models::cache_policy`]): an explicit
    /// mode is honoured, anything else is fp16 unless the weights and the
    /// cache would crowd the device, then 8-bit.
    pub fn with_cache_request(mut self, request: CacheModeRequest) -> Self {
        self.cache_request = request;
        if let Ok(mut pc) = self.prefix_cache.lock() {
            let base = pc
                .model_namespace()
                .split_once("|fp8=")
                .map_or_else(|| pc.model_namespace().to_owned(), |(b, _)| b.to_owned());
            pc.set_model_namespace(format!("{base}|fp8={}", request.fp8));
        }
        self
    }

    /// Stamp a prefix-cache namespace suffix (e.g. startup LoRA adapter path) so
    /// prefix entries are strictly isolated across adapters and model configurations.
    pub fn set_prefix_cache_lora_namespace(&self, lora_path: Option<&Path>) {
        if let Ok(mut pc) = self.prefix_cache.lock() {
            let cur = pc.model_namespace().to_owned();
            let base = cur
                .split_once("|lora=")
                .map_or(cur.as_str(), |(b, _)| b)
                .to_owned();
            let next = match lora_path {
                Some(p) => {
                    let canon = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
                    format!("{base}|lora={}", canon.display())
                }
                None => base,
            };
            pc.set_model_namespace(next);
        }
    }

    /// Override the default prefix-cache budgets. `max_entries = 0`
    /// disables RAM entries; `max_bytes = 0` leaves the byte axis unbounded.
    pub fn set_prefix_cache_limits(&self, max_entries: usize, max_bytes: usize) {
        if let Ok(mut pc) = self.prefix_cache.lock() {
            pc.set_limits(max_entries, max_bytes);
        }
    }

    /// Attach an SSD-backed spillover & persistence tier to the prefix cache.
    pub fn enable_prefix_cache_disk(&self, dir: PathBuf, max_bytes: usize) -> ServeResult<()> {
        let mut pc = self.prefix_cache.lock().map_err(|_| ServeError::Busy)?;
        pc.enable_disk_tier(dir, max_bytes)
            .map_err(|e| ServeError::Internal(format!("prefix cache disk tier: {e}")))
    }

    /// Attach an SSD-backed spillover & persistence tier using a bounded
    /// background utility-QoS writer thread.
    pub fn enable_prefix_cache_disk_async(
        &self,
        dir: PathBuf,
        max_bytes: usize,
        max_inflight: usize,
    ) -> ServeResult<()> {
        let mut pc = self.prefix_cache.lock().map_err(|_| ServeError::Busy)?;
        pc.enable_disk_tier_async(dir, max_bytes, max_inflight)
            .map_err(|e| ServeError::Internal(format!("prefix cache disk tier: {e}")))
    }

    /// Wait for any queued background SSD prefix spills to finish.
    pub fn flush_prefix_cache_disk(&self) {
        if let Ok(mut pc) = self.prefix_cache.lock() {
            pc.flush_disk_tier();
        }
    }

    /// Clear every entry from both legacy (`PrefixCache`) and unified paged
    /// (`PagedPrefixStore`) RAM and SSD prefix caches, returning
    /// `(ram_entries_cleared, disk_entries_cleared)`.
    pub fn flush_prefix_cache(&self) -> (usize, usize) {
        let (mut ram, mut disk) = match self.prefix_cache.lock() {
            Ok(mut pc) => pc.flush(),
            Err(_) => (0, 0),
        };
        let paged_store = self.paged_prefix.lock().ok().and_then(|g| g.clone());
        if let Some(store_arc) = paged_store
            && let Ok(mut store) = store_arc.lock()
        {
            let before = store.stats();
            store.flush();
            ram = ram.saturating_add(before.ram_blocks_resident);
            disk = disk.saturating_add(before.ssd_blocks_indexed);
        }
        (ram, disk)
    }

    /// Clear RAM tiers of both legacy and paged prefix caches under memory
    /// pressure, returning approximate bytes freed from the legacy RAM cache.
    pub fn shrink_prefix_cache_ram(&self, target_bytes: usize) -> usize {
        let mut freed = 0usize;
        if let Ok(mut pc) = self.prefix_cache.lock() {
            let before = pc.bytes();
            if before > target_bytes {
                pc.clear();
                freed = freed.saturating_add(before.saturating_sub(pc.bytes()));
            }
        }
        let paged_store = self.paged_prefix.lock().ok().and_then(|g| g.clone());
        if let Some(store_arc) = paged_store
            && let Ok(mut store) = store_arc.lock()
        {
            store.flush();
        }
        freed
    }

    /// Requests waiting for the model: queued behind the one it is running,
    /// and, under continuous batching, waiting for a slot.
    pub fn queue_depth(&self) -> usize {
        self.model.pending() + self.continuous_batching_depth().1
    }

    /// Snapshot of prefix-cache stats: `(entries, bytes, hits, misses, hit_rate)`.
    pub fn prefix_cache_stats(&self) -> (usize, usize, u64, u64, f64) {
        match self.prefix_cache.lock() {
            Ok(pc) => (pc.len(), pc.bytes(), pc.hits(), pc.misses(), pc.hit_rate()),
            Err(_) => (0, 0, 0, 0, 0.0),
        }
    }

    /// Snapshot of SSD prefix-cache tier stats: `(disk_entries, disk_bytes)`.
    pub fn prefix_cache_disk_stats(&self) -> (usize, usize) {
        match self.prefix_cache.lock() {
            Ok(pc) => (pc.disk_len(), pc.disk_bytes()),
            Err(_) => (0, 0),
        }
    }

    /// Cumulative prefix-cache hits served from the SSD (`.pmkv`) disk tier.
    pub fn prefix_cache_disk_hits(&self) -> u64 {
        match self.prefix_cache.lock() {
            Ok(pc) => pc.disk_hits(),
            Err(_) => 0,
        }
    }

    /// Speed single-request decoding up with a drafter: a Qwen 3.5-family
    /// model's MTP head, a Gemma 4 assistant or a DFlash draft model (see
    /// [`SpeculatorSpec`]). The model thread loads it and checks it fits the
    /// model; from then on every request that can run on it does, and gets the
    /// tokens plain decoding would give (greedy), or draws from the same
    /// distribution (sampled), only sooner. A request that wants log-probabilities
    /// or carries an image decodes plainly.
    ///
    /// Continuous batching serves many requests at once, which a drafter
    /// does not: asking for both is an error, whichever came first. So is the
    /// ANE backend, which has its own drafter.
    ///
    /// # Errors
    ///
    /// The drafter cannot be loaded, does not fit the model, or the engine is
    /// already drafting, batching or on the ANE.
    pub fn enable_speculation(&self, spec: SpeculatorSpec) -> ServeResult<SpeculationInfo> {
        self.enable_speculation_with(move |model, max_seq_len| {
            Speculator::load(model, &spec, max_seq_len)
        })
    }

    /// [`enable_speculation`](Self::enable_speculation) with a drafter the
    /// caller builds: `load` runs on the model thread, given the model and
    /// the longest sequence a request holds.
    pub fn enable_speculation_with(
        &self,
        load: impl FnOnce(&DynamicModel, usize) -> Result<Speculator, pmetal_runtime::compat::Exception>
        + Send
        + 'static,
    ) -> ServeResult<SpeculationInfo> {
        let refuse = |why: &str| ServeError::Internal(why.to_string());
        if self.backend == PreferredGenerationBackend::Ane {
            return Err(refuse(
                "speculative decoding on the GPU is not for --ane, which drafts with its own DFlash draft model",
            ));
        }
        let mut current = self.speculation.lock().map_err(|_| ServeError::Busy)?;
        if current.is_some() {
            return Err(refuse("speculative decoding is already enabled"));
        }
        let max_seq_len = self.max_seq_len;
        let info = self
            .model
            .call(
                move |state| -> Result<SpeculationInfo, pmetal_runtime::compat::Exception> {
                    state.flush_pending_decode();
                    let speculator = load(&state.model, max_seq_len)?;
                    let info = SpeculationInfo {
                        kind: speculator.kind(),
                        draft_tokens: speculator.draft_tokens(),
                    };
                    state.speculator = Some(speculator);
                    Ok(info)
                },
            )
            .map_err(|_| ServeError::ModelNotLoaded)?
            .map_err(ServeError::Model)?;
        *current = Some(info.clone());
        Ok(info)
    }

    /// How the engine drafts, when speculative decoding is enabled.
    pub fn speculation(&self) -> Option<SpeculationInfo> {
        self.speculation.lock().ok().and_then(|info| info.clone())
    }

    /// Resolve `--speculate auto` for a local model directory: prefers bundled
    /// `mtp.*` weights for zero-download acceleration, falling back cleanly to
    /// zero-config Prompt Lookup Decoding (`max_draft_tokens: 6`).
    pub fn resolve_auto_speculator(model_dir: &Path) -> SpeculatorSpec {
        let has_mtp = model_dir
            .join("config.json")
            .is_file()
            .then(|| std::fs::read_to_string(model_dir.join("config.json")).ok())
            .flatten()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .is_some_and(|val| {
                val.get("num_nextn_predict_layers")
                    .and_then(serde_json::Value::as_u64)
                    .is_some_and(|n| n > 0)
                    || val.get("mtp").is_some()
            });
        if has_mtp {
            return SpeculatorSpec::QwenMtp {
                checkpoint: model_dir.to_path_buf(),
                draft_tokens: 3,
            };
        }
        SpeculatorSpec::PromptLookup {
            max_draft_tokens: 6,
        }
    }

    /// Configure the maximum number of dynamically loaded LoRA adapters
    /// held simultaneously in unified memory.
    pub fn set_max_adapters(&self, max_loaded: usize) -> ServeResult<()> {
        self.model
            .call(move |state| state.adapters.set_max_loaded(max_loaded))
            .map_err(|_| ServeError::ModelNotLoaded)
    }

    /// Load and validate a LoRA adapter's `.safetensors` weights on the model
    /// thread so requests can activate it on the data plane.
    pub fn load_adapter(
        &self,
        name: &str,
        path: &Path,
    ) -> ServeResult<crate::adapters::LoadedAdapterMeta> {
        if self.backend == PreferredGenerationBackend::Ane {
            return Err(ServeError::unsupported(
                "adapter",
                "dynamic LoRA adapters are not supported on the ANE backend",
            ));
        }
        let name = name.to_owned();
        let path = path.to_path_buf();
        let multi_lora_mirror = Arc::clone(&self.multi_lora_active);
        self.model
            .call(move |state| {
                state.flush_pending_decode();
                let has_work = state.has_continuous_work();
                if has_work {
                    if !state.adapters.is_multi_lora_active() {
                        return Err(ServeError::Busy);
                    }
                    if state.has_active_adapter_name(&name) {
                        return Err(ServeError::Busy);
                    }
                } else if state.adapters.active_name() == Some(&name) {
                    return Err(ServeError::Busy);
                }
                let head = state.adapter_head(&path)?;
                let meta =
                    state
                        .adapters
                        .load_adapter_scoped(&name, &path, &mut state.model, has_work)?;
                if let Some(head) = head {
                    state.adapter_heads.insert(name, head);
                } else {
                    state.adapter_heads.remove(&name);
                }
                multi_lora_mirror.store(state.adapters.is_multi_lora_active(), Ordering::Release);
                Ok(meta)
            })
            .map_err(|_| ServeError::ModelNotLoaded)?
    }

    /// Unload a LoRA adapter from the model thread.
    ///
    /// In zero-mutation multi-LoRA mode, unloading is allowed while other
    /// adapters or base slots are active; `ServeError::Busy` is returned only
    /// if *this* adapter has active slots.
    pub fn unload_adapter(&self, name: &str) -> ServeResult<()> {
        let name = name.to_owned();
        let prefix_cache = Arc::clone(&self.prefix_cache);
        let active_mirror = Arc::clone(&self.active_adapter);
        let multi_lora_mirror = Arc::clone(&self.multi_lora_active);
        self.model
            .call(move |state| {
                state.flush_pending_decode();
                let target_in_use = state.has_active_adapter_name(&name);
                let any_in_use = state.has_continuous_work();
                state.adapters.unload_adapter_scoped(
                    &name,
                    &mut state.model,
                    &prefix_cache,
                    target_in_use,
                    any_in_use,
                )?;
                state.adapter_heads.remove(&name);
                state.sync_active_adapter(&active_mirror);
                multi_lora_mirror.store(state.adapters.is_multi_lora_active(), Ordering::Release);
                Ok(())
            })
            .map_err(|_| ServeError::ModelNotLoaded)?
    }

    /// Currently active LoRA adapter fused into the model (`None` = unmodified
    /// base weights).
    pub fn active_adapter(&self) -> Option<String> {
        self.active_adapter
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
    }

    /// Whether both speculative decoding and continuous batching are enabled,
    /// allowing lone requests to speculate while concurrent bursts batch.
    pub fn adaptive_speculation_active(&self) -> bool {
        self.speculation().is_some() && self.continuous_batching_enabled()
    }

    /// Enable continuous batching with the given capacity. The model thread
    /// then runs one scheduler step (a prefill chunk or a decode step across
    /// the decoding slots) whenever no other request is queued, and sleeps
    /// when nothing is in flight.
    ///
    /// While enabled, callers dispatch requests through
    /// [`generate_batched`](Self::generate_batched). The single-request
    /// `generate` / `generate_streaming` paths continue to work; each runs
    /// to completion between two scheduler steps.
    ///
    /// Calling this twice is a no-op that returns `Ok` — the first
    /// configuration wins. Use
    /// [`disable_continuous_batching`](Self::disable_continuous_batching)
    /// first if you need to reconfigure.
    ///
    /// `cache_config` must match the model (num_layers, n_kv_heads,
    /// head_dim, max_seq_len). A mismatch will surface as a shape
    /// error on the first forward pass. Blocks until the model thread is
    /// free to set the pump up.
    pub fn enable_continuous_batching(
        &self,
        batcher_config: crate::continuous_batch::BatcherConfig,
        cache_config: KVCacheConfig,
    ) -> ServeResult<()> {
        let mut guard = self.continuous.lock().map_err(|_| ServeError::Busy)?;
        if guard.is_some() {
            return Ok(());
        }
        let tokenizer = Arc::clone(&self.tokenizer);
        let prefix_cache = Arc::clone(&self.prefix_cache);
        let paged_prefix = self.paged_prefix.lock().ok().and_then(|g| g.clone());
        let paged_namespace = self
            .prefix_cache
            .lock()
            .ok()
            .map(|pc| pc.model_namespace().to_owned())
            .unwrap_or_default();
        let per_slot_decode = batcher_config.per_slot_decode;
        let depth = batcher_config.max_queue_depth;
        if !(1..=tokio::sync::Semaphore::MAX_PERMITS).contains(&depth) {
            return Err(ServeError::invalid(
                "max_queue_depth",
                "invalid batch queue capacity",
            ));
        }
        let permits = Arc::new(tokio::sync::Semaphore::new(depth));
        self.model
            .call(move |state| {
                let mut pump = ContinuousPump::new_with_prefix_cache(
                    batcher_config,
                    cache_config,
                    Some(tokenizer),
                    Some(prefix_cache),
                );
                if let Some(store) = paged_prefix {
                    pump.set_paged_prefix(Some(store), paged_namespace);
                }
                // A hybrid model's slots each carry their own recurrent
                // state, cached alongside their KV snapshots. Otherwise a model with a
                // fused decode forward decodes its requests together, when
                // its cache is a plain dense one.
                if let Some(template) = state.model.create_mamba_cache() {
                    pump = pump.with_recurrent_state(&template);
                    // Batched matrix products can round differently from serial
                    // vector products. Keep exact per-slot decode the default.
                    pump.group_hybrid = !per_slot_decode
                        && matches!(&state.model,DynamicModel::Qwen3Next(m) if m.model.ace_loop.is_none())
                        && std::env::var("PMETAL_BATCH_GDN").as_deref()==Ok("1");
                    tracing::info!(grouped_gdn=pump.group_hybrid, "hybrid decode policy");
                } else if !per_slot_decode && state.model.supports_fused_batched() {
                    if let Err(e) = pump.enable_fused_decode() {
                        tracing::info!("continuous batching decodes one request at a time: {e}");
                    }
                }
                let max_slots = pump.max_slots();
                let pump = Arc::new(Mutex::new(pump));
                state.continuous = Some(pump);
                state.continuous_depth.set_capacity(max_slots);
                state.continuous_depth.update(0, 0);
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        *guard = Some(permits);
        Ok(())
    }

    /// Stop continuous batching and drop the pump. Requests still in it see
    /// their receivers close.
    pub fn disable_continuous_batching(&self) {
        if let Ok(mut guard) = self.continuous.lock() {
            if guard.take().is_some() {
                self.continuous_depth.clear();
                let _ = self.model.submit(|state| {
                    state.flush_pending_decode();
                    state.continuous = None;
                    state.continuous_depth.clear();
                });
            }
        }
    }

    /// Dispatch a request through the continuous-batching pump.
    ///
    /// Returns an mpsc receiver that emits one `TokenEvent::Token` per
    /// generated token and exactly one `TokenEvent::Done` /
    /// `TokenEvent::Error` terminator — mirroring the streaming
    /// contract of `generate_streaming`. A full queue produces a retryable
    /// error without blocking active batches behind a serial generation.
    ///
    /// Errors if continuous batching is not enabled (call
    /// [`enable_continuous_batching`](Self::enable_continuous_batching)
    /// first) or the model thread has exited.
    pub fn generate_batched(
        &self,
        input_ids: &[u32],
        params: SamplingParams,
    ) -> ServeResult<tokio::sync::mpsc::Receiver<TokenEvent>> {
        self.generate_batched_with_salt(input_ids, params, 0)
    }

    /// Run a batched text request carrying `cache_why` / `cached_tokens`
    /// observer slots from a [`PreparedPrompt`].
    pub fn generate_batched_prompt(
        &self,
        prompt: &PreparedPrompt,
        params: SamplingParams,
    ) -> ServeResult<tokio::sync::mpsc::Receiver<TokenEvent>> {
        self.generate_batched_inner(
            &prompt.input_ids,
            params,
            prompt.cache_salt(),
            prompt.cache_why.clone(),
            prompt.cached_tokens_slot(),
        )
    }

    /// Run a batched text request with an isolated prefix-cache namespace.
    pub fn generate_batched_with_salt(
        &self,
        input_ids: &[u32],
        params: SamplingParams,
        cache_salt: u64,
    ) -> ServeResult<tokio::sync::mpsc::Receiver<TokenEvent>> {
        self.generate_batched_inner(input_ids, params, cache_salt, None, None)
    }

    fn generate_batched_inner(
        &self,
        input_ids: &[u32],
        params: SamplingParams,
        cache_salt: u64,
        cache_why: Option<Arc<std::sync::atomic::AtomicU8>>,
        cached_tokens: Option<Arc<std::sync::atomic::AtomicUsize>>,
    ) -> ServeResult<tokio::sync::mpsc::Receiver<TokenEvent>> {
        Self::validate_params(&params, self.max_seq_len)?;
        if input_ids.is_empty() {
            return Err(ServeError::BadRequest("the prompt is empty".into()));
        }
        if params.prompt_logprobs_top_n.is_some() {
            return Err(ServeError::BadRequest(
                "prompt log-probabilities are scored in a request of their own, not in a batch"
                    .into(),
            ));
        }
        // Hold the generation lock until submission so disable/re-enable
        // cannot route a reservation to a different pump.
        let queue = self.continuous.lock().map_err(|_| ServeError::Busy)?;
        let permits = queue.as_ref().ok_or_else(|| {
            ServeError::Internal(
                "continuous batching not enabled; call enable_continuous_batching first".into(),
            )
        })?;
        // When zero-mutation multi-LoRA is active, concurrent requests targeting
        // base and distinct adapters may freely share the continuous batch.
        // Only fall back to the single-adapter conflict check in legacy fused /
        // 3D MoE mode.
        let multi_lora = self.multi_lora_active.load(Ordering::Acquire);
        let (permit, reservation_guard) = if multi_lora {
            let permit = Arc::clone(permits)
                .try_acquire_owned()
                .map_err(|_| ServeError::Busy)?;
            (permit, None)
        } else {
            // Lock order: `continuous` -> `adapter_reservation` -> `active_adapter`.
            let mut reservation = self
                .adapter_reservation
                .lock()
                .map_err(|_| ServeError::Busy)?;
            let (active_slots, pending_depth) = self.continuous_depth.depth();
            if active_slots > 0 || pending_depth > 0 {
                let active = self.active_adapter.lock().map_err(|_| ServeError::Busy)?;
                if active.as_deref() != params.adapter.as_deref() {
                    return Err(ServeError::Busy);
                }
            }
            if !reservation.allows(params.adapter.as_deref()) {
                return Err(ServeError::Busy);
            }
            let permit = Arc::clone(permits)
                .try_acquire_owned()
                .map_err(|_| ServeError::Busy)?;
            reservation.acquire(params.adapter.as_deref());
            let guard = AdapterReservationGuard::new(Arc::clone(&self.adapter_reservation));
            (permit, Some(guard))
        };
        let submitted = std::time::Instant::now();

        let gen_config = self.build_generation_config(&params);
        let slot_params = crate::continuous_batch::SlotParams {
            max_new_tokens: gen_config.max_new_tokens,
            stop_tokens: gen_config.stop_tokens.clone(),
            stop_sequences: params.stop_sequences.clone(),
            prefill_step_size: gen_config.prefill_step_size,
            logprobs_top_n: params.logprobs_top_n,
        };
        let request = GpuRequest {
            input_ids: input_ids.to_vec(),
            gen_config,
            stop_sequences: params.stop_sequences,
            logprobs_top_n: params.logprobs_top_n,
            prompt_logprobs_top_n: None,
            constraint: params.constraint,
            thinking_budget: params.thinking_budget,
            media: None,
            media_digest: None,
            adapter: params.adapter,
            cache_salt,
            cache_why,
            cached_tokens,
        };
        let slot_budget = params.thinking_budget.map(|budget| {
            crate::structured::ThinkingBudget::new(&self.tokenizer, input_ids, budget)
        });
        let ctx = self.gpu_request_context();
        // The pump reserves room for a terminal event for stalled readers.
        let (tx, rx) =
            tokio::sync::mpsc::channel::<TokenEvent>(ContinuousPump::events_capacity(&slot_params));

        // Enqueueing touches the prefix cache's KV snapshots, so it runs on
        // the model thread too; queueing the job also wakes the scheduler.
        self.model
            .submit(move |state| {
                // Keep the pending adapter reservation alive until this closure
                // exits (after `continuous_depth.update(...)` on success, or on
                // disconnect / error / early return).
                let _adapter_reservation = reservation_guard;
                if tx.is_closed() {
                    return;
                }
                let (adapter_id, adapter_rev) = match state.activate_adapter_with_binding(
                    request.adapter.as_deref(),
                    &ctx.prefix_cache,
                    &ctx.active_adapter,
                ) {
                    Ok(binding) => binding,
                    Err(err) => {
                        let _ = send_bounded(&tx, TokenEvent::Error(err.to_string()));
                        return;
                    }
                };
                let enqueued = match state.continuous.as_ref().map(|pump| pump.lock()) {
                    Some(Ok(mut pump)) => {
                        let res = pump.enqueue_in_namespace_with_adapter(
                            request.input_ids.clone(),
                            slot_params,
                            request.gen_config.clone(),
                            request.constraint.clone(),
                            tx.clone(),
                            request.cache_salt,
                            adapter_id,
                            adapter_rev,
                        );
                        if let Ok(slot) = &res {
                            pump.track_wait(*slot, permit, submitted);
                            pump.attach_cache_observers(
                                *slot,
                                request.cache_why.clone(),
                                request.cached_tokens.clone(),
                            );
                        }
                        if let (Ok(slot), Some(budget)) = (&res, slot_budget) {
                            pump.set_thinking_budget(*slot, budget);
                        }
                        state
                            .continuous_depth
                            .update(pump.active_slots(), pump.pending_depth());
                        res
                    }
                    Some(Err(_)) => {
                        let _ = tx.try_send(TokenEvent::Error(
                            "continuous-batching pump poisoned".into(),
                        ));
                        return;
                    }
                    None => {
                        let _ = tx
                            .try_send(TokenEvent::Error("continuous batching was disabled".into()));
                        return;
                    }
                };
                if let Err(e) = enqueued {
                    tracing::warn!(error=%e, "continuous batch admission rejected");
                    let _ = tx.try_send(TokenEvent::Error(format!("batch admission failed: {e}")));
                }
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        Ok(rx)
    }

    /// Whether continuous batching has been enabled on this engine.
    pub fn continuous_batching_enabled(&self) -> bool {
        self.continuous.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    pub(super) fn create_continuous_cache_config(&self) -> ServeResult<KVCacheConfig> {
        let model_path = self.model_path.clone();
        let max_seq_len = self.max_seq_len;
        let cache_request = self.cache_request;
        self.model
            .call(move |state| {
                let (cache, _) = Self::create_request_caches(
                    &state.model,
                    &model_path,
                    max_seq_len,
                    cache_request,
                );
                cache.config().clone()
            })
            .map_err(|_| ServeError::ModelNotLoaded)
    }

    /// Convenience wrapper that derives the KV-cache config from the
    /// loaded model and calls
    /// [`enable_continuous_batching`](Self::enable_continuous_batching).
    ///
    /// The cache config comes from `DynamicModel::decode_cache_config(max_seq_len)`
    /// so it matches exactly what `create_request_caches` hands out for
    /// single-request generation.
    pub fn enable_continuous_batching_auto(
        &self,
        mut batcher_config: crate::continuous_batch::BatcherConfig,
    ) -> ServeResult<()> {
        let cache_config = self.create_continuous_cache_config()?;
        if batcher_config.max_blocks == 0 {
            // As many blocks as the device can hold beside the model, though
            // never more than every slot could fill.
            let block_size = batcher_config.effective_block_size();
            // For compressed fused-batch KV caches (`Quantized`,
            // `AsymmetricQuantized`, `TurboQuant`), size the budget from
            // `FusedBatchKVCache::bytes_for` so quantization unlocks 2–4x
            // more concurrent slots.
            let per_position = continuous_kv_bytes_per_token(&cache_config, self.max_seq_len);
            // The prefix cache may fill its byte budget beside the model.
            let prefix_bytes = self
                .prefix_cache
                .lock()
                .map_or(0, |cache| cache.max_bytes());
            batcher_config.max_blocks = crate::continuous_batch::kv_block_budget(
                pmetal_runtime::inline_array::get_max_recommended_size(),
                pmetal_runtime::inline_array::get_active_memory() + prefix_bytes,
                per_position * block_size,
                batcher_config.max_slots.max(1) * self.max_seq_len.div_ceil(block_size),
            );
            tracing::info!(
                blocks = batcher_config.max_blocks,
                block_size,
                "continuous batching KV budget"
            );
        }
        self.enable_continuous_batching(batcher_config, cache_config)
    }

    /// Inspect pump depth: `(active_slots, pending_depth)`. Returns
    /// `(0, 0)` when continuous batching is not enabled.
    pub fn continuous_batching_depth(&self) -> (usize, usize) {
        self.continuous_depth.depth()
    }

    /// Configured maximum number of concurrent continuous-batching slots, or
    /// `0` when continuous batching is disabled.
    pub fn continuous_batching_capacity(&self) -> usize {
        self.continuous_depth.capacity()
    }

    /// Model ID for API responses.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Detected model metadata (architecture, family, parameter count,
    /// quantization, vision/thinking capabilities, load duration).
    pub fn model_metadata(&self) -> &ModelMetadata {
        &self.model_meta
    }

    /// Whether a remote disaggregated prefill server is configured.
    pub fn has_disaggregated_prefill(&self) -> bool {
        #[cfg(feature = "distributed")]
        {
            self.disaggregated_prefill
                .lock()
                .ok()
                .is_some_and(|g| g.is_some())
        }
        #[cfg(not(feature = "distributed"))]
        {
            false
        }
    }

    /// Configure a remote disaggregated prefill server (`--disaggregated-role decode`).
    ///
    /// Text-only requests that miss the local prefix cache fetch the first
    /// `prompt.len() - 1` tokens' KV cache from `prefill_addr`, seed the local
    /// prefix cache, and run only the final prompt token + decode loop locally.
    #[cfg(feature = "distributed")]
    pub fn set_disaggregated_prefill(
        &self,
        prefill_addr: std::net::SocketAddr,
        kv_codec: pmetal_distributed::KvWireCodec,
    ) {
        if let Ok(mut guard) = self.disaggregated_prefill.lock() {
            *guard = Some((prefill_addr, kv_codec));
        }
    }

    /// Warm the same kernels that serve the model's primary task.
    /// Call from a blocking thread outside the async executor.
    pub fn warm_up(&self) -> anyhow::Result<()> {
        if self.is_cross_encoder() {
            // Pair tokenization offloads work to Tokio's blocking pool.
            tokio::runtime::Builder::new_current_thread()
                .build()?
                .block_on(self.classify_pairs("a".into(), vec!["b".into()], 1, None, 0))?;
            return Ok(());
        }
        if self.is_embedding_model() {
            let defaults = self.embedding_defaults();
            let limit = defaults
                .max_input_tokens
                .unwrap_or(usize::MAX)
                .min(self.room_after(0)?);
            let ids = self.tokenize_embedding_bounded("Hello", limit)?;
            futures::executor::block_on(self.embed(&[ids], defaults.pooling))?;
            return Ok(());
        }
        let prompt = self
            .tokenizer
            .encode("Hello")
            .map_err(|e| anyhow::anyhow!("warming up: {e}"))?;
        let mut tokens = self.generate_streaming(
            &prompt,
            SamplingParams {
                max_tokens: 2,
                ..SamplingParams::default()
            },
        );
        while let Some(event) = tokens.blocking_recv() {
            match event {
                TokenEvent::Done { .. } => break,
                TokenEvent::Error(e) => anyhow::bail!("warming up: {e}"),
                _ => {}
            }
        }
        Ok(())
    }

    /// `Ok` when `requested` names the model this server serves; the 404 of
    /// the OpenAI and Anthropic APIs otherwise. A request for another model
    /// answered by this one would hand back text the client believes came
    /// from the model it asked for.
    pub fn check_model(&self, requested: &str) -> ServeResult<()> {
        if requested == self.model_id {
            Ok(())
        } else {
            Err(ServeError::ModelNotFound(requested.to_string()))
        }
    }

    /// Creation timestamp.
    pub fn created_at(&self) -> i64 {
        self.created_at
    }

    /// Shared reference to the tokenizer.
    ///
    /// Returns a cloned `Arc` so that route handlers can hold onto the
    /// tokenizer independently of the engine reference, which is needed
    /// for decoding tokens inside async streaming closures.
    pub fn tokenizer_arc(&self) -> Arc<pmetal_data::Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    /// The bytes each token stands for; `None` for a tokenizer that does not
    /// spell bytes (a word-level vocabulary).
    pub fn byte_vocab(&self) -> Option<Arc<crate::vocab::ByteVocab>> {
        self.vocab
            .get_or_init(|| crate::vocab::ByteVocab::from_tokenizer(&self.tokenizer).map(Arc::new))
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_models::architectures::llama::{LlamaConfig, LlamaForCausalLM};

    fn tiny_tokenizer() -> pmetal_data::Tokenizer {
        pmetal_data::Tokenizer::from_bytes(
            br#"{
                "version": "1.0",
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": {"<unk>": 0, "alpha": 1, "beta": 2},
                    "unk_token": "<unk>"
                }
            }"#,
        )
        .expect("wrapper tokenizer")
    }

    fn tiny_llama_config() -> LlamaConfig {
        LlamaConfig {
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: None,
            hidden_act: "silu".to_string(),
            tie_word_embeddings: true,
            ..Default::default()
        }
    }

    fn params_with_adapter(adapter: Option<&str>) -> SamplingParams {
        SamplingParams {
            max_tokens: 2,
            temperature: 0.0,
            adapter: adapter.map(str::to_owned),
            ..SamplingParams::default()
        }
    }

    #[test]
    fn generate_batched_with_salt_rejects_conflicting_adapter_synchronously() {
        let model_dir = tempfile::tempdir().unwrap();
        let engine = InferenceEngine::new_with_backend(
            || {
                Ok(DynamicModel::Llama(LlamaForCausalLM::new(
                    tiny_llama_config(),
                )?))
            },
            tiny_tokenizer(),
            "tiny-llama".into(),
            model_dir.path(),
            64,
            false,
            1024,
        )
        .unwrap();
        engine
            .enable_continuous_batching_auto(crate::continuous_batch::BatcherConfig {
                max_queue_depth: 2,
                ..Default::default()
            })
            .unwrap();

        // Block the model thread so this test proves rejection is synchronous
        // on the caller thread and never waits for or fails mid-stream on the
        // model thread.
        let (release, gate) = std::sync::mpsc::channel();
        engine
            .model
            .submit(move |_| {
                let _ = gate.recv_timeout(std::time::Duration::from_secs(10));
            })
            .unwrap();

        *engine.active_adapter.lock().unwrap() = Some("adapter-a".to_owned());
        engine.continuous_depth.update(1, 0);

        // Conflicting adapter and base-model requests must fail synchronously
        // with `ServeError::Busy` without consuming queue permits.
        assert!(matches!(
            engine.generate_batched_with_salt(&[1], params_with_adapter(Some("adapter-b")), 0),
            Err(ServeError::Busy)
        ));
        assert!(matches!(
            engine.generate_batched_with_salt(&[1], params_with_adapter(None), 0),
            Err(ServeError::Busy)
        ));
        let available = engine
            .continuous
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .available_permits();
        assert_eq!(available, 2, "rejected adapter-busy calls leaked permits");

        // Same adapter may join the active batch synchronously.
        let same_rx = engine
            .generate_batched_with_salt(&[1], params_with_adapter(Some("adapter-a")), 0)
            .expect("matching adapter should join active batch");
        drop(same_rx);

        // Even if the pump drains before the queued same-adapter request runs,
        // its pending reservation still blocks a conflicting adapter switch.
        engine.continuous_depth.update(0, 0);
        assert!(matches!(
            engine.generate_batched_with_salt(&[1], params_with_adapter(Some("adapter-b")), 0),
            Err(ServeError::Busy)
        ));

        // Release and drain the cancelled same-adapter submission so its RAII
        // reservation guard drops; switching adapters is now accepted synchronously.
        release.send(()).unwrap();
        engine.model.call(|_| ()).unwrap();
        let switch_rx = engine
            .generate_batched_with_salt(&[1], params_with_adapter(Some("adapter-b")), 0)
            .expect("drained pump should accept adapter switch");
        drop(switch_rx);
        engine.model.call(|_| ()).unwrap();
    }

    #[test]
    fn generate_batched_with_salt_reserves_adapter_when_pump_is_empty() {
        let model_dir = tempfile::tempdir().unwrap();
        let engine = InferenceEngine::new_with_backend(
            || {
                Ok(DynamicModel::Llama(LlamaForCausalLM::new(
                    tiny_llama_config(),
                )?))
            },
            tiny_tokenizer(),
            "tiny-llama".into(),
            model_dir.path(),
            64,
            false,
            1024,
        )
        .unwrap();
        engine
            .enable_continuous_batching_auto(crate::continuous_batch::BatcherConfig {
                max_queue_depth: 2,
                ..Default::default()
            })
            .unwrap();

        // Block the model thread while `continuous_depth == (0, 0)` and no
        // adapter is active yet.
        let (release, gate) = std::sync::mpsc::channel();
        engine
            .model
            .submit(move |_| {
                let _ = gate.recv_timeout(std::time::Duration::from_secs(10));
            })
            .unwrap();
        assert_eq!(engine.continuous_depth.depth(), (0, 0));

        // First request pins `adapter-a` before the model thread runs.
        let rx_a1 = engine
            .generate_batched_with_salt(&[1], params_with_adapter(Some("adapter-a")), 0)
            .expect("first adapter-a request should reserve slot");

        // Concurrent mismatched-adapter and base-model requests must fail
        // synchronously with `ServeError::Busy` without burning a permit.
        assert!(matches!(
            engine.generate_batched_with_salt(&[1], params_with_adapter(Some("adapter-b")), 0),
            Err(ServeError::Busy)
        ));
        assert!(matches!(
            engine.generate_batched_with_salt(&[1], params_with_adapter(None), 0),
            Err(ServeError::Busy)
        ));
        let available = engine
            .continuous
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .available_permits();
        assert_eq!(available, 1, "rejected requests leaked queue permits");

        // A second matching-adapter request may join the pending reservation.
        let rx_a2 = engine
            .generate_batched_with_salt(&[1], params_with_adapter(Some("adapter-a")), 0)
            .expect("matching adapter-a request should share reservation");

        // Cancel both pending requests, unblock the model thread, and drain so
        // both RAII reservation guards and permits release cleanly.
        drop(rx_a1);
        drop(rx_a2);
        release.send(()).unwrap();
        engine.model.call(|_| ()).unwrap();

        {
            let res = engine.adapter_reservation.lock().unwrap();
            assert_eq!(res.count, 0);
            assert!(res.adapter.is_none());
        }
        let available = engine
            .continuous
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .available_permits();
        assert_eq!(available, 2, "cancelled requests leaked queue permits");

        // With the reservation released, `adapter-b` is now permitted.
        let rx_b = engine
            .generate_batched_with_salt(&[1], params_with_adapter(Some("adapter-b")), 0)
            .expect("adapter-b should be allowed once reservation releases");
        drop(rx_b);
        engine.model.call(|_| ()).unwrap();
    }

    #[test]
    fn multi_lora_concurrent_batched_requests_do_not_return_busy() {
        let model_dir = tempfile::tempdir().unwrap();
        let adapter_a = tempfile::tempdir().unwrap();
        let adapter_b = tempfile::tempdir().unwrap();
        for (dir, val) in [(&adapter_a, 0.25_f32), (&adapter_b, -0.25_f32)] {
            std::fs::write(
                dir.path().join("adapter_config.json"),
                r#"{"r": 4, "lora_alpha": 8.0}"#,
            )
            .unwrap();
            let a = Array::from_f32_slice(&vec![val; 4 * 32], &[4, 32]);
            let b = Array::from_f32_slice(&vec![0.1_f32; 32 * 4], &[32, 4]);
            Array::save_safetensors(
                dir.path()
                    .join("adapter_model.safetensors")
                    .to_str()
                    .unwrap(),
                &[
                    ("model.layers.0.self_attn.q_proj.lora_A.weight", &a),
                    ("model.layers.0.self_attn.q_proj.lora_B.weight", &b),
                ],
            )
            .unwrap();
        }

        let engine = InferenceEngine::new_with_backend(
            || {
                Ok(DynamicModel::Llama(LlamaForCausalLM::new(
                    tiny_llama_config(),
                )?))
            },
            tiny_tokenizer(),
            "tiny-llama".into(),
            model_dir.path(),
            64,
            false,
            1024,
        )
        .unwrap();
        engine
            .enable_continuous_batching_auto(crate::continuous_batch::BatcherConfig {
                max_slots: 4,
                max_queue_depth: 4,
                ..Default::default()
            })
            .unwrap();

        engine.load_adapter("adapter-a", adapter_a.path()).unwrap();
        engine.load_adapter("adapter-b", adapter_b.path()).unwrap();
        assert!(engine.multi_lora_active.load(Ordering::Acquire));

        let mut rx_base = engine
            .generate_batched_with_salt(&[1, 2], params_with_adapter(None), 0)
            .expect("base slot admitted alongside adapters");
        let mut rx_a = engine
            .generate_batched_with_salt(&[1, 2], params_with_adapter(Some("adapter-a")), 0)
            .expect("adapter-a admitted without Busy");
        let mut rx_b = engine
            .generate_batched_with_salt(&[1, 2], params_with_adapter(Some("adapter-b")), 0)
            .expect("adapter-b admitted without Busy");

        for (label, rx) in [("base", &mut rx_base), ("a", &mut rx_a), ("b", &mut rx_b)] {
            let mut saw_done = false;
            while let Some(ev) = rx.blocking_recv() {
                match ev {
                    TokenEvent::Done { .. } => {
                        saw_done = true;
                        break;
                    }
                    TokenEvent::Error(e) => panic!("{label} failed: {e}"),
                    _ => {}
                }
            }
            assert!(saw_done, "{label} did not emit Done");
        }
    }

    #[test]
    fn quantized_and_turboquant_kv_unlock_more_concurrent_blocks() {
        const GB: usize = 1 << 30;
        let max_seq = 4096;
        let block_size = 16;
        let base = KVCacheConfig::new(32, max_seq, 8, 128);
        let dense_per_tok = continuous_kv_bytes_per_token(&base, max_seq);
        let q8_per_tok =
            continuous_kv_bytes_per_token(&base.clone().with_quantized(8, 64), max_seq);
        let q4_per_tok =
            continuous_kv_bytes_per_token(&base.clone().with_quantized(4, 64), max_seq);
        let tq_per_tok =
            continuous_kv_bytes_per_token(&base.clone().with_turboquant(4, 4), max_seq);

        assert!(
            q8_per_tok * 3 < dense_per_tok * 2,
            "q8={q8_per_tok} dense={dense_per_tok}"
        );
        assert!(
            q4_per_tok * 3 < dense_per_tok,
            "q4={q4_per_tok} dense={dense_per_tok}"
        );
        assert!(
            tq_per_tok * 2 < dense_per_tok,
            "tq={tq_per_tok} dense={dense_per_tok}"
        );

        let dense_blocks = crate::continuous_batch::kv_block_budget(
            48 * GB,
            16 * GB,
            dense_per_tok * block_size,
            usize::MAX,
        );
        let q4_blocks = crate::continuous_batch::kv_block_budget(
            48 * GB,
            16 * GB,
            q4_per_tok * block_size,
            usize::MAX,
        );
        let tq_blocks = crate::continuous_batch::kv_block_budget(
            48 * GB,
            16 * GB,
            tq_per_tok * block_size,
            usize::MAX,
        );
        assert!(
            q4_blocks >= dense_blocks * 3,
            "q4={q4_blocks} dense={dense_blocks}"
        );
        assert!(
            tq_blocks >= dense_blocks * 2,
            "tq={tq_blocks} dense={dense_blocks}"
        );
    }
}
