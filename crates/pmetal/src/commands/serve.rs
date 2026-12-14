use pmetal_core::jobs::ServeSpec;

/// The server configuration a spec's access options make: its host, port,
/// CORS origins and request limit, with `api_keys` (`--api-key`) and the keys of
/// `PMETAL_API_KEY` (comma-separated) as the keys clients must send.
#[cfg(feature = "serve")]
fn parse_startup_adapters(
    adapters: &[String],
) -> anyhow::Result<Vec<(String, std::path::PathBuf)>> {
    adapters
        .iter()
        .map(|entry| {
            let (name, path) = entry
                .split_once('=')
                .ok_or_else(|| anyhow::anyhow!("--adapter '{entry}' must be NAME=PATH"))?;
            let name = name.trim();
            let path = path.trim();
            if name.is_empty() || path.is_empty() {
                anyhow::bail!("--adapter '{entry}' must have non-empty NAME and PATH");
            }
            Ok((name.to_owned(), std::path::PathBuf::from(path)))
        })
        .collect()
}

#[cfg(all(feature = "serve", feature = "distributed"))]
fn parse_disaggregated_role(
    spec: &ServeSpec,
) -> anyhow::Result<pmetal_serve::cluster::DisaggregatedServeRole> {
    use pmetal_distributed::KvWireCodec;
    use pmetal_serve::cluster::DisaggregatedServeRole;

    let kv_codec = match spec.kv_codec.as_str() {
        "raw" => KvWireCodec::Raw,
        "symmetric_int8" => KvWireCodec::SymmetricInt8 {
            group_size: u16::try_from(spec.kv_group_size.clamp(1, 4096)).unwrap_or(64),
        },
        other => {
            anyhow::bail!("--kv-codec: unknown codec '{other}' (expected raw or symmetric_int8)")
        }
    };
    match spec.pd_role.as_str() {
        "standalone" => Ok(DisaggregatedServeRole::Standalone),
        "prefill" => {
            let bind_str = spec
                .prefill_bind
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("--pd-role prefill requires --prefill-bind"))?;
            let bind: std::net::SocketAddr = bind_str
                .parse()
                .map_err(|e| anyhow::anyhow!("--prefill-bind '{bind_str}': {e}"))?;
            Ok(DisaggregatedServeRole::Prefill { bind, kv_codec })
        }
        "decode" => {
            let peer_str = spec
                .prefill_peer
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("--pd-role decode requires --prefill-peer"))?;
            let prefill_addr: std::net::SocketAddr = peer_str
                .parse()
                .map_err(|e| anyhow::anyhow!("--prefill-peer '{peer_str}': {e}"))?;
            Ok(DisaggregatedServeRole::Decode {
                prefill_addr,
                kv_codec,
            })
        }
        other => anyhow::bail!(
            "--pd-role: unknown role '{other}' (expected standalone, prefill, decode)"
        ),
    }
}

#[cfg(feature = "serve")]
fn access_config(
    spec: &ServeSpec,
    mut api_keys: Vec<String>,
) -> anyhow::Result<pmetal_serve::ServeConfig> {
    if let Ok(from_env) = std::env::var("PMETAL_API_KEY") {
        api_keys.extend(
            from_env
                .split(',')
                .map(str::trim)
                .filter(|key| !key.is_empty())
                .map(str::to_owned),
        );
    }
    let startup_adapters = parse_startup_adapters(&spec.adapter)?;
    #[cfg(feature = "distributed")]
    let disaggregated = parse_disaggregated_role(spec)?;
    #[cfg(not(feature = "distributed"))]
    if spec.pd_role != "standalone" {
        anyhow::bail!(
            "--pd-role {} requires the 'distributed' feature: cargo build --features serve,distributed",
            spec.pd_role
        );
    }
    let mut cfg = pmetal_serve::ServeConfig::builder()
        .port(spec.port)
        .host(spec.host.clone())
        .max_concurrent(spec.max_concurrent)
        .api_keys(api_keys)
        .cors_allowed_origins(spec.cors_origin.clone())
        .max_body_bytes(spec.max_body_bytes)
        .request_timeout_opt(
            (spec.request_timeout > 0)
                .then(|| std::time::Duration::from_secs(spec.request_timeout)),
        )
        .max_choices(spec.max_choices)
        .max_adapters(spec.max_adapters)
        .startup_adapters(startup_adapters)
        .build();
    #[cfg(feature = "distributed")]
    {
        cfg.disaggregated = disaggregated;
    }
    Ok(cfg)
}

/// The speech model of `--tts-model`, resolved (and downloaded) now and loaded
/// once the server is up.
#[cfg(feature = "serve")]
async fn speech_load(
    id: &str,
    voices: &[String],
) -> anyhow::Result<pmetal_serve::server::ModelLoad<pmetal_serve::SpeechEngine>> {
    let path = pmetal_hub::resolve_model_path(id, None, None).await?;
    if !path.join("speech_tokenizer").join("config.json").is_file() {
        anyhow::bail!(
            "--tts-model {id} is not a Qwen3-TTS model: {} has no speech_tokenizer/config.json",
            path.display()
        );
    }
    let recordings = voices
        .iter()
        .map(|voice| {
            let (name, file) = voice
                .split_once('=')
                .ok_or_else(|| anyhow::anyhow!("--tts-voice {voice} is not NAME=RECORDING.wav"))?;
            Ok((
                name.trim().to_owned(),
                std::path::PathBuf::from(file.trim()),
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let model_id = id.to_owned();
    Ok(pmetal_serve::server::ModelLoad {
        id: model_id.clone(),
        load: Box::new(move || {
            pmetal_serve::SpeechEngine::load_qwen3_tts(model_id, path, recordings)
        }),
    })
}

/// The speech-to-text model `id` names (Qwen3-ASR or Cohere Transcribe 2.0),
/// with the forced aligner `aligner` names if any, loaded behind the server.
async fn transcription_load(
    id: &str,
    aligner: Option<&str>,
) -> anyhow::Result<pmetal_serve::server::ModelLoad<pmetal_serve::TranscriptionEngine>> {
    let path = pmetal_hub::resolve_model_path(id, None, None).await?;
    let aligner = match aligner {
        Some(aligner) => Some(pmetal_hub::resolve_model_path(aligner, None, None).await?),
        None => None,
    };
    let model_id = id.to_owned();
    Ok(pmetal_serve::server::ModelLoad {
        id: model_id.clone(),
        load: Box::new(move || {
            pmetal_serve::TranscriptionEngine::load_asr(model_id, path, aligner)
        }),
    })
}

/// The image super-resolution model `id` names, resolved now and loaded
/// once the server is up.
#[cfg(feature = "serve")]
async fn image_upscale_load(
    id: &str,
    quant_str: &str,
) -> anyhow::Result<pmetal_serve::server::ModelLoad<pmetal_serve::ImageUpscaleEngine>> {
    use pmetal_image::QuantizationMode;
    use pmetal_serve::ImageUpscaleEngine;
    use pmetal_serve::server::ModelLoad;

    let quant: QuantizationMode = quant_str.parse().map_err(anyhow::Error::msg)?;
    tracing::info!("Resolving image model: {id}");
    let path = if pmetal_image::resolve_bundle_dir_and_gguf(std::path::Path::new(id), None)
        .is_some()
    {
        std::path::PathBuf::from(id)
    } else {
        let resolved = pmetal_hub::resolve_model_path(id, None, None).await?;
        if !resolved.join("model_index.json").is_file() {
            anyhow::bail!(
                "--image-model {id} is not a Kandinsky ImageSR bundle: {} has no model_index.json",
                resolved.display()
            );
        }
        resolved
    };
    let id_owned = id.to_owned();
    let label = id.to_owned();
    Ok(ModelLoad {
        id: id_owned,
        load: Box::new(move || ImageUpscaleEngine::load_kandinsky(label, path, quant)),
    })
}

#[cfg(feature = "serve")]
async fn music_load(
    id: &str,
    precision_str: &str,
    staged: bool,
) -> anyhow::Result<pmetal_serve::server::ModelLoad<pmetal_serve::MusicEngine>> {
    use pmetal_serve::MusicEngine;
    use pmetal_serve::server::ModelLoad;

    let prec = pmetal_serve::music::parse_precision(precision_str)?;
    tracing::info!("Resolving ACE-Music model: {id}");
    let p = std::path::Path::new(id);
    let path = if p.is_dir() && p.join("dit").join("weights.safetensors").is_file() {
        p.to_path_buf()
    } else {
        let dl_opts = pmetal_hub::DownloadOptions::default();
        pmetal_hub::download_ace_music_model(id, Some(prec.lm_subdir()), true, &dl_opts).await?
    };
    let id_owned = id.to_owned();
    let label = id.to_owned();
    let precision_owned = precision_str.to_owned();
    Ok(ModelLoad {
        id: id_owned,
        load: Box::new(move || {
            MusicEngine::load_ace_music_with_options(label, path, &precision_owned, staged)
        }),
    })
}

/// Start the OpenAI-compatible inference server.
///
/// The server listens at once and loads its models behind it: `/health`
/// answers from the start, and `/v1/models` lists each model once it has
/// loaded and warmed up.
#[cfg(feature = "serve")]
pub(crate) async fn run_serve(spec: ServeSpec, api_keys: Vec<String>) -> anyhow::Result<()> {
    use pmetal_serve::server::{ModelLoad, ModelLoads, run_server_loading};

    pmetal_runtime::memory::set_buffer_cache_limit(
        usize::try_from(spec.cache_limit.saturating_mul(1 << 20)).unwrap_or(usize::MAX),
    );
    let speech = match spec.tts_model.as_deref() {
        Some(id) => Some(speech_load(id, &spec.tts_voice).await?),
        None => None,
    };
    let transcription = match spec.stt_model.as_deref() {
        Some(id) => Some(transcription_load(id, spec.stt_aligner.as_deref()).await?),
        None => None,
    };
    let image_upscale = match spec.image_model.as_deref() {
        Some(id) => Some(image_upscale_load(id, &spec.image_quant).await?),
        None => None,
    };
    let music = match spec.music_model.as_deref() {
        Some(id) => Some(music_load(id, &spec.music_precision, spec.music_staged).await?),
        None => None,
    };
    if spec.model.trim().is_empty() {
        let loads = ModelLoads {
            llm: None,
            speech,
            transcription,
            image_upscale,
            music,
        };
        return run_server_loading(loads, access_config(&spec, api_keys)?).await;
    }
    let ServeSpec {
        model: ref model_id,
        max_seq_len,
        ref experts_dir,
        ref ple_model,
        ref ple_offload,
        ref lora,
        fp8,
        kv_quant,
        kv_k_bits,
        kv_v_bits,
        no_kv_quant,
        kv_group_size,
        kv_turboquant,
        ref kv_turboquant_preset,
        prefix_cache_entries,
        prefix_cache_mb,
        ref prefix_cache_disk,
        prefix_cache_disk_mb,
        ane: ane_enabled,
        ane_max_seq_len,
        ref draft_model,
        mtp,
        ref mtp_model,
        draft_tokens,
        pld,
        draft_tree_budget,
        continuous_batch,
        cb_max_slots,
        cb_max_queue_depth,
        cb_block_size,
        cb_max_blocks,
        cb_exact,
        moe_top_k,
        moe_norm_rescale,
        ref loop_layers,
        expert_cache_mb,
        target_ram_gb,
        pin_expert_cache,
        ref expert_cache_policy,
        residency_bias,
        adaptive_verify,
        ..
    } = spec;
    let model_id = model_id.clone();
    let experts_dir = experts_dir.clone();
    let ple_model = ple_model.clone();
    let loop_layers = loop_layers.clone();
    let ple_offload_mode: pmetal_runtime::disk_embedding::PleOffloadMode =
        match ple_offload.as_str() {
            "auto" => pmetal_runtime::disk_embedding::PleOffloadMode::Auto,
            "on" => pmetal_runtime::disk_embedding::PleOffloadMode::On,
            "off" => pmetal_runtime::disk_embedding::PleOffloadMode::Off,
            "disable" => pmetal_runtime::disk_embedding::PleOffloadMode::Disable,
            other => {
                anyhow::bail!("invalid --ple-offload `{other}`: expected auto, on, off, or disable")
            }
        };
    let lora = lora.clone();
    let kv_turboquant_preset = kv_turboquant_preset.clone();
    let draft_model = draft_model.clone();
    let mtp_model = mtp_model.clone();
    let prefix_cache_disk = prefix_cache_disk.clone();
    #[cfg(not(feature = "ane"))]
    if ane_enabled {
        anyhow::bail!("--ane needs the 'ane' feature: cargo build --features ane");
    }
    use pmetal::inference_runner::{CacheModeRequest, TurboQuantPreset};
    use pmetal_models::dispatcher::DynamicModel;
    use pmetal_serve::{BatcherConfig, InferenceEngine, SpeculatorSpec};

    // Resolve model path
    tracing::info!("Resolving model: {}", model_id);
    let model_path = pmetal_hub::resolve_model_path(&model_id, None, None).await?;
    let ple_model_path = if let Some(ref donor) = ple_model {
        Some(pmetal_hub::resolve_model_path(donor, None, None).await?)
    } else {
        None
    };
    if pmetal_models::decision::is_decision_model(&model_path) {
        if speech.is_some() || transcription.is_some() || image_upscale.is_some() {
            anyhow::bail!(
                "a decision model serves alone on /v1/systemone; serve other models from their own `pmetal serve` instance"
            );
        }
        return run_decision_serve(model_id, &model_path, access_config(&spec, api_keys)?).await;
    }
    let max_seq_len = match max_seq_len {
        Some(tokens) => tokens,
        None => {
            // One full-length cache per continuous-batching slot.
            let sequences = if continuous_batch {
                cb_max_slots.max(1)
            } else {
                1
            };
            let default =
                pmetal::inference_runner::default_serve_context_len(&model_path, sequences);
            tracing::info!(
                tokens = default.tokens,
                context_window = ?default.context_window,
                memory_cap = ?default.memory_cap,
                "Context length (--max-seq-len) from the model"
            );
            default.tokens
        }
    };
    // A draft model drafts for the ANE engine with --ane (a DFlash draft
    // model, run on the GPU), and for the GPU engine without it.
    let draft_path = match draft_model {
        Some(draft) => {
            let path = pmetal_hub::resolve_model_path(&draft, None, None).await?;
            if ane_enabled && !pmetal_models::dflash_drafter::is_dflash_draft(&path) {
                anyhow::bail!(
                    "with --ane, --draft-model takes a DFlash draft model, which drafts for the \
                     ANE engine; {draft} isn't one"
                );
            }
            Some(path)
        }
        None => None,
    };
    let speculation = if mtp {
        let checkpoint = match &mtp_model {
            Some(head) => pmetal_hub::resolve_model_path(head, None, None).await?,
            None => model_path.clone(),
        };
        Some(SpeculatorSpec::QwenMtp {
            checkpoint,
            draft_tokens: draft_tokens.unwrap_or(3),
        })
    } else if pld {
        Some(SpeculatorSpec::PromptLookup {
            max_draft_tokens: draft_tokens.unwrap_or(6),
        })
    } else {
        draft_path
            .clone()
            .filter(|_| !ane_enabled)
            .map(|path| SpeculatorSpec::Draft {
                path,
                tokens: draft_tokens,
                tree_budget: draft_tree_budget,
                adaptive_draft_width: adaptive_verify,
            })
    };
    if ane_enabled && draft_tree_budget.is_some() {
        anyhow::bail!("--draft-tree-budget is not supported with --ane");
    }

    let kv_turboquant_preset = kv_turboquant_preset
        .as_deref()
        .map(|name| name.parse::<TurboQuantPreset>())
        .transpose()
        .map_err(|e| anyhow::anyhow!("--kv-turboquant-preset: {e}"))?;
    let cache_mode_request = CacheModeRequest {
        kv_quant,
        kv_k_bits,
        kv_v_bits,
        kv_group_size,
        kv_turboquant,
        kv_turboquant_preset,
        no_kv_quant,
        fp8,
    };

    // Validate LoRA adapter configuration upfront before spawning the model thread.
    #[cfg(feature = "lora")]
    let lora_adapter: Option<(std::path::PathBuf, pmetal_core::LoraConfig)> = match lora {
        Some(ref lp) => {
            let path = std::path::PathBuf::from(lp);
            let cfg = pmetal::inference_runner::lora_config_for_adapter(&path)
                .map_err(anyhow::Error::msg)?;
            if ane_enabled {
                anyhow::bail!("--lora is not supported with --ane");
            }
            Some((path, cfg))
        }
        None => None,
    };
    #[cfg(not(feature = "lora"))]
    if lora.is_some() {
        anyhow::bail!("--lora needs the 'lora' feature: cargo build --features serve,lora");
    }

    let parsed_cache_policy = expert_cache_policy
        .as_deref()
        .map(|s| s.parse::<pmetal_models::expert_offload::ExpertCachePolicy>())
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let moe_routing = pmetal_models::moe_routing::MoeRoutingOverride {
        top_k: moe_top_k.map(|k| k as i32),
        norm_rescale: moe_norm_rescale,
        residency_bias: residency_bias.unwrap_or(0.0),
    };
    let looped_depth = loop_layers
        .as_deref()
        .map(pmetal_models::looped_depth::LoopedDepthConfig::parse_cli_spec)
        .transpose()?;

    // The model loads on the engine's own thread, where every request will
    // run: arrays it leaves unevaluated can't be evaluated anywhere else.
    tracing::info!("Loading model from {:?}...", model_path);
    #[cfg(feature = "lora")]
    let lora_namespace_path = lora_adapter.as_ref().map(|(p, _)| p.clone());
    let load_path = model_path.clone();
    let load = move || -> anyhow::Result<DynamicModel> {
        let mut model = DynamicModel::load_with_options(
            &load_path,
            pmetal_models::dispatcher::DynamicModelLoadOptions {
                prefer_expert_offload: experts_dir.is_some(),
                // A decode step reads every weight: a quantized checkpoint
                // stays packed, unless FP8 is asked for on top.
                keep_quantized: !fp8,
                ple_model_dir: ple_model_path.clone(),
                ple_offload: ple_offload_mode,
                moe_routing,
                looped_depth: looped_depth.clone(),
            },
        )?;

        // Quantize to FP8 if requested
        if fp8 {
            tracing::info!("Quantizing model weights to FP8 E4M3...");
            model.quantize_fp8()?;
        }

        // Enable expert offloading if a packed experts directory is provided
        if let Some(ref experts_dir) = experts_dir {
            let experts_path = std::path::Path::new(experts_dir);
            let mut offload_opts = if let Some(mb) = expert_cache_mb {
                pmetal_models::expert_offload::ExpertOffloadOptions {
                    cache_bytes: mb.saturating_mul(1024 * 1024),
                    ..pmetal_models::expert_offload::ExpertOffloadOptions::default()
                }
            } else {
                let mut hw =
                    pmetal_models::offload_plan::HardwareProfile::detect(Some(experts_path));
                if let Some(gb) = target_ram_gb {
                    hw = hw.with_target_ram_gb(gb);
                }
                let plan = pmetal_models::offload_plan::plan_moe_offload(
                    &load_path,
                    Some(experts_path),
                    max_seq_len,
                    moe_top_k.unwrap_or(8),
                    &hw,
                );
                tracing::info!(plan = %plan.summary(), "Adaptive MoE offload plan");
                pmetal_models::expert_offload::ExpertOffloadOptions {
                    slab_bytes: plan.slab_bytes,
                    cache_bytes: plan.expert_cache_bytes,
                    ..pmetal_models::expert_offload::ExpertOffloadOptions::default()
                }
            };
            if let Some(policy) = parsed_cache_policy {
                offload_opts.policy = policy;
            }
            if pin_expert_cache {
                offload_opts.pin_memory = true;
            }
            model.enable_expert_offloading_with_options(experts_path, offload_opts)?;
        } else if model.requires_expert_offloading() {
            anyhow::bail!(
                "this model requires expert offloading; repack routed experts with `pmetal pack-experts` and pass --experts-dir <packed_dir>"
            );
        }

        // Attach LoRA adapter weights if requested.
        #[cfg(feature = "lora")]
        if let Some((ref lora_path, ref lora_cfg)) = lora_adapter {
            tracing::info!("Attaching LoRA adapter from {}...", lora_path.display());
            let mut adapted = pmetal_lora::AdaptedModel::attach(model, lora_cfg.clone())
                .map_err(|e| anyhow::anyhow!("failed to attach LoRA adapter: {e}"))?;
            adapted
                .load_lora_weights(lora_path)
                .map_err(|e| anyhow::anyhow!("failed to load LoRA adapter weights: {e}"))?;
            model = adapted.into_inner();
        }
        Ok(model)
    };

    let continuous_batching = continuous_batch.then(|| BatcherConfig {
        max_slots: cb_max_slots.max(1),
        max_queue_depth: cb_max_queue_depth.max(1),
        block_size: cb_block_size.max(1),
        max_blocks: cb_max_blocks,
        per_slot_decode: cb_exact,
        ..BatcherConfig::default()
    });

    // Everything below runs on a blocking thread once the server listens.
    let engine_id = model_id.clone();
    let load_engine = move || -> anyhow::Result<InferenceEngine> {
        // pmetal_data::Tokenizer resolves the special tokens from the model's
        // configs (collect_all_stop_tokens needs them); a GGUF file carries
        // its tokenizer in its metadata.
        let tokenizer = pmetal_data::Tokenizer::from_model_path(&model_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer: {e}"))?;
        let engine = InferenceEngine::new_with_backend(
            load,
            tokenizer,
            engine_id,
            &model_path,
            max_seq_len,
            ane_enabled,
            ane_max_seq_len,
        )?;
        // Each request's cache is chosen on the model thread by the policy
        // `pmetal infer` uses, from the model's own cache layout.
        let engine = engine.with_cache_request(cache_mode_request);
        #[cfg(feature = "lora")]
        if let Some(ref lora_path) = lora_namespace_path {
            engine.set_prefix_cache_lora_namespace(Some(lora_path));
        }
        if prefix_cache_entries.is_some() || prefix_cache_mb.is_some() {
            let max_entries = prefix_cache_entries.unwrap_or(64);
            let max_bytes = prefix_cache_mb
                .map(|mb| mb.saturating_mul(1024 * 1024))
                .unwrap_or(2 * 1024 * 1024 * 1024);
            engine.set_prefix_cache_limits(max_entries, max_bytes);
        }
        if let Some(ref disk_dir) = prefix_cache_disk {
            let max_disk_bytes = prefix_cache_disk_mb
                .unwrap_or(8192)
                .saturating_mul(1024 * 1024);
            engine.enable_prefix_cache_disk_async(
                std::path::PathBuf::from(disk_dir),
                max_disk_bytes,
                pmetal_cache::DEFAULT_MAX_INFLIGHT_WRITES,
            )?;
        }
        let engine = match draft_path.filter(|_| ane_enabled) {
            Some(path) => engine.with_ane_drafter(path),
            None => engine,
        };
        if let Some(spec) = speculation {
            // Loaded and checked against the model on its own thread: a
            // drafter that does not fit it is an error here, not on the first
            // request.
            let info = engine.enable_speculation(spec)?;
            tracing::info!(
                drafter = info.kind,
                draft_tokens = info.draft_tokens,
                "Speculative decoding on; a request's tokens are the model's own, sooner"
            );
        }
        if let Some(batcher) = continuous_batching {
            tracing::info!(
                max_slots = batcher.max_slots,
                max_queue_depth = batcher.max_queue_depth,
                "Enabling continuous batching"
            );
            engine.enable_continuous_batching_auto(batcher)?;
        }
        engine.warm_up()?;
        Ok(engine)
    };

    let loads = ModelLoads {
        llm: Some(ModelLoad {
            id: model_id,
            load: Box::new(load_engine),
        }),
        speech,
        transcription,
        image_upscale,
        music,
    };
    run_server_loading(loads, access_config(&spec, api_keys)?).await
}

/// Serve a decision model (a Clef release) on `/v1/systemone`.
///
/// A decision model answers in one forward pass and never generates, so none of
/// the generation flags (KV cache, ANE, drafting, batching) apply; prompts use
/// the release's own 16,384-token budget.
async fn run_decision_serve(
    model_id: String,
    model_path: &std::path::Path,
    config: pmetal_serve::ServeConfig,
) -> anyhow::Result<()> {
    use pmetal_models::decision::DEFAULT_MAX_LENGTH;
    use pmetal_serve::DecisionEngine;

    tracing::info!("Loading decision model from {:?}...", model_path);
    let started = std::time::Instant::now();
    let engine = DecisionEngine::load(model_path.to_path_buf(), model_id, DEFAULT_MAX_LENGTH)?;
    tracing::info!(
        "Decision model loaded in {:.1}s; generation endpoints are off, POST /v1/systemone answers",
        started.elapsed().as_secs_f64()
    );
    pmetal_serve::decision::run_decision_server(engine, config).await
}

#[cfg(all(test, feature = "serve"))]
mod tests {
    use super::*;

    #[test]
    fn parse_startup_adapters_validates_format() {
        let ok = parse_startup_adapters(&["lora1=/tmp/a".into(), "lora2=/tmp/b".into()]).unwrap();
        assert_eq!(ok.len(), 2);
        assert_eq!(ok[0].0, "lora1");
        assert!(parse_startup_adapters(&["missing_equals".into()]).is_err());
        assert!(parse_startup_adapters(&["=/tmp/a".into()]).is_err());
        assert!(parse_startup_adapters(&["name=".into()]).is_err());
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn parse_disaggregated_role_validates_roles_and_addresses() {
        let mut spec = ServeSpec::default();
        assert!(matches!(
            parse_disaggregated_role(&spec).unwrap(),
            pmetal_serve::cluster::DisaggregatedServeRole::Standalone
        ));

        spec.pd_role = "prefill".into();
        assert!(parse_disaggregated_role(&spec).is_err());
        spec.prefill_bind = Some("127.0.0.1:9001".into());
        spec.kv_codec = "symmetric_int8".into();
        assert!(matches!(
            parse_disaggregated_role(&spec).unwrap(),
            pmetal_serve::cluster::DisaggregatedServeRole::Prefill { .. }
        ));

        spec.pd_role = "decode".into();
        assert!(parse_disaggregated_role(&spec).is_err());
        spec.prefill_peer = Some("not-an-addr".into());
        assert!(parse_disaggregated_role(&spec).is_err());

        spec.pd_role = "bogus".into();
        assert!(parse_disaggregated_role(&spec).is_err());
    }

    #[test]
    fn access_config_populates_port_host_and_adapters() {
        let spec = ServeSpec {
            model: "m".into(),
            port: 9123,
            request_timeout: 30,
            adapter: vec!["fast=/tmp/fast".into()],
            ..Default::default()
        };
        let cfg = access_config(&spec, vec!["k1".into()]).unwrap();
        assert_eq!(cfg.port, 9123);
        assert_eq!(
            cfg.request_timeout,
            Some(std::time::Duration::from_secs(30))
        );
        assert_eq!(cfg.startup_adapters.len(), 1);
    }
}
