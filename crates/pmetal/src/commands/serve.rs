use pmetal_core::jobs::ServeSpec;

#[cfg(feature = "serve")]
fn serve_tokenizer(
    root: &std::path::Path,
    trunk: &std::path::Path,
) -> pmetal_core::Result<pmetal_data::Tokenizer> {
    if root != trunk
        && !root.join("tokenizer.json").is_file()
        && !root.join("tokenizer-compat/tokenizer.json").is_file()
    {
        return pmetal_data::Tokenizer::from_model_path(trunk);
    }
    pmetal_data::Tokenizer::from_model_path(root)
}

/// The server configuration a spec's access options make: its host, port,
/// CORS origins and request limit, with `api_keys` (`--api-key`) and the keys of
/// `PMETAL_API_KEY` (comma-separated) as the keys clients must send.
#[cfg(feature = "serve")]
fn parse_named_pairs(entries: &[String], flag: &str) -> anyhow::Result<Vec<(String, String)>> {
    entries
        .iter()
        .map(|entry| {
            let (name, value) = entry
                .split_once('=')
                .ok_or_else(|| anyhow::anyhow!("{flag} '{entry}' must be NAME=VALUE"))?;
            let name = name.trim();
            let value = value.trim();
            if name.is_empty() || value.is_empty() {
                anyhow::bail!("{flag} '{entry}' must have non-empty key and value");
            }
            Ok((name.to_owned(), value.to_owned()))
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
    let startup_adapters = parse_named_pairs(&spec.adapter, "--adapter")?
        .into_iter()
        .map(|(k, v)| (k, std::path::PathBuf::from(v)))
        .collect();
    let lan_peers = parse_named_pairs(&spec.peer, "--peer")?;
    #[cfg(feature = "distributed")]
    let disaggregated = parse_disaggregated_role(spec)?;
    #[cfg(not(feature = "distributed"))]
    if spec.pd_role != "standalone" {
        anyhow::bail!(
            "--pd-role {} requires the 'distributed' feature: cargo build --features serve,distributed",
            spec.pd_role
        );
    }
    let allowed_controls: Vec<String> = spec
        .allowed_controls
        .iter()
        .map(|c| c.trim().to_owned())
        .filter(|c| !c.is_empty())
        .collect();
    let cfg = pmetal_serve::ServeConfig::builder()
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
        .max_models(spec.max_models)
        .lan_peers(lan_peers)
        .lan_discovery(spec.lan)
        .allow_web_search(spec.web_search)
        .allowed_controls(allowed_controls)
        .build();
    #[cfg(feature = "distributed")]
    let cfg = {
        let mut cfg = cfg;
        cfg.disaggregated = disaggregated;
        cfg
    };
    Ok(cfg)
}

/// The speech model of `--tts-model`, resolved (and downloaded) now and loaded
/// once the server is up.
#[cfg(feature = "speech")]
async fn speech_load(
    id: &str,
    voices: &[String],
) -> anyhow::Result<pmetal_serve::server::ModelLoad<pmetal_serve::SpeechEngine>> {
    let path = pmetal_hub::resolve_model_path(id, None, None).await?;
    if !path.join("speech_tokenizer").join("config.json").is_file()
        && !pmetal_speech::is_kokoro_dir(&path)
    {
        anyhow::bail!(
            "--tts-model {id} is not a Qwen3-TTS or Kokoro-82M model: {} has neither speech_tokenizer/config.json nor Kokoro config",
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
        load: Box::new(move || pmetal_serve::SpeechEngine::load_tts(model_id, path, recordings)),
    })
}

/// The speech-to-text model `id` names (Qwen3-ASR or Cohere Transcribe 2.0),
/// with the forced aligner `aligner` names if any, loaded behind the server.
#[cfg(feature = "speech")]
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
#[cfg(feature = "image")]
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

/// The FLUX.1 text-to-image / edit model named by `--image-gen-model`, resolved now
/// and loaded once the server is up.
#[cfg(feature = "image")]
async fn image_gen_load(
    id: &str,
    quant_str: &str,
) -> anyhow::Result<pmetal_serve::server::ModelLoad<pmetal_serve::ImageGenEngine>> {
    use pmetal_image::QuantizationMode;
    use pmetal_serve::ImageGenEngine;
    use pmetal_serve::server::ModelLoad;

    let quant: QuantizationMode = quant_str.parse().map_err(anyhow::Error::msg)?;
    tracing::info!("Resolving image generation model: {id}");
    let path = if let Some((dir, _)) =
        pmetal_image::resolve_bundle_dir_and_gguf(std::path::Path::new(id), None)
    {
        dir
    } else if std::path::Path::new(id).join("transformer").is_dir() {
        std::path::PathBuf::from(id)
    } else {
        pmetal_hub::resolve_model_path(id, None, None).await?
    };
    let id_owned = id.to_owned();
    let label = id.to_owned();
    Ok(ModelLoad {
        id: id_owned,
        load: Box::new(move || ImageGenEngine::load_flux(label, path, quant)),
    })
}

#[cfg(feature = "music")]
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

#[cfg(feature = "video")]
async fn video_load(
    id: &str,
    precision_str: &str,
    staged: bool,
) -> anyhow::Result<pmetal_serve::server::ModelLoad<pmetal_serve::video::VideoEngine>> {
    use pmetal_serve::server::ModelLoad;
    use pmetal_serve::video::VideoEngine;

    let p = std::path::Path::new(id);
    let path = if p.is_dir() && p.join("model_index.json").is_file() {
        p.to_path_buf()
    } else {
        let dl_opts = pmetal_hub::DownloadOptions::default();
        pmetal_hub::resolve_model_path_with(id, &dl_opts).await?
    };
    let id_owned = id.to_owned();
    let label = id.to_owned();
    let precision_owned = precision_str.to_owned();
    Ok(ModelLoad {
        id: id_owned,
        load: Box::new(move || {
            VideoEngine::load_wan_with_options(label, path, &precision_owned, staged)
        }),
    })
}

#[cfg(feature = "serve")]
const SERVE_ROUTER_ENV: &str = "PMETAL_SERVE_ROUTER";
#[cfg(feature = "serve")]
const ROUTER_WORKER_ENV: &str = "PMETAL_ROUTER_WORKER";
#[cfg(feature = "serve")]
const IDLE_UNLOAD_SECS_ENV: &str = "PMETAL_IDLE_UNLOAD_SECS";
#[cfg(feature = "serve")]
const RECALL_PATH_ENV: &str = "PMETAL_RECALL_PATH";
#[cfg(feature = "serve")]
const ROUTER_MEMORY_FLOOR_MB_ENV: &str = "PMETAL_ROUTER_MEMORY_FLOOR_MB";

/// Runtime serving extensions configured via environment variables without
/// breaking `ServeSpec` / `parity.rs` CLI contracts:
/// - `PMETAL_SERVE_ROUTER` (`1`/`true` enables process-isolated multi-model router mode)
/// - `PMETAL_ROUTER_WORKER` (internal flag set by router on spawned workers for per-tokenizer recall scoping)
/// - `PMETAL_IDLE_UNLOAD_SECS` (idle timeout before unloading inactive workers; `0` disables)
/// - `PMETAL_RECALL_PATH` (persistent `0o600` tokenizer-locked n-gram recall store path)
/// - `PMETAL_ROUTER_MEMORY_FLOOR_MB` (minimum unified memory headroom kept free in MiB)
#[cfg(feature = "serve")]
#[derive(Debug, Clone, PartialEq, Eq)]
struct ServeRuntimeOptions {
    router_mode: bool,
    router_worker: bool,
    idle_unload: Option<std::time::Duration>,
    recall_path: Option<std::path::PathBuf>,
    memory_floor_bytes: u64,
}

#[cfg(feature = "serve")]
fn parse_env_bool(raw: &str, var: &str) -> anyhow::Result<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "false" | "no" | "off" => Ok(false),
        "1" | "true" | "yes" | "on" => Ok(true),
        other => anyhow::bail!("{var}='{other}' is invalid (expected 0/1/true/false)"),
    }
}

#[cfg(feature = "serve")]
fn parse_serve_runtime_options<F>(get_env: F) -> anyhow::Result<ServeRuntimeOptions>
where
    F: Fn(&str) -> Option<String>,
{
    let router_mode = match get_env(SERVE_ROUTER_ENV) {
        Some(raw) => parse_env_bool(&raw, SERVE_ROUTER_ENV)?,
        None => false,
    };
    let router_worker = match get_env(ROUTER_WORKER_ENV) {
        Some(raw) => parse_env_bool(&raw, ROUTER_WORKER_ENV)?,
        None => false,
    };
    let idle_unload = match get_env(IDLE_UNLOAD_SECS_ENV) {
        Some(raw) if !raw.trim().is_empty() => {
            let secs: u64 = raw.trim().parse().map_err(|e| {
                anyhow::anyhow!(
                    "{IDLE_UNLOAD_SECS_ENV}='{}' must be an unsigned integer: {e}",
                    raw.trim()
                )
            })?;
            (secs > 0).then(|| std::time::Duration::from_secs(secs))
        }
        _ => None,
    };
    let recall_path = get_env(RECALL_PATH_ENV)
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from);
    let memory_floor_bytes = match get_env(ROUTER_MEMORY_FLOOR_MB_ENV) {
        Some(raw) if !raw.trim().is_empty() => {
            let mb: u64 = raw.trim().parse().map_err(|e| {
                anyhow::anyhow!(
                    "{ROUTER_MEMORY_FLOOR_MB_ENV}='{}' must be an unsigned integer (MiB): {e}",
                    raw.trim()
                )
            })?;
            mb.saturating_mul(1024 * 1024)
        }
        _ => pmetal_serve::router::DEFAULT_MEMORY_FLOOR_BYTES,
    };

    Ok(ServeRuntimeOptions {
        router_mode,
        router_worker,
        idle_unload,
        recall_path,
        memory_floor_bytes,
    })
}

#[cfg(feature = "serve")]
fn serve_runtime_options_from_env() -> anyhow::Result<ServeRuntimeOptions> {
    parse_serve_runtime_options(|key| std::env::var(key).ok())
}

#[cfg(feature = "serve")]
fn build_router_configs(
    spec: &ServeSpec,
    opts: &ServeRuntimeOptions,
) -> (pmetal_serve::RouterConfig, pmetal_serve::SubprocessConfig) {
    let router_cfg = pmetal_serve::RouterConfig {
        memory_floor_bytes: opts.memory_floor_bytes,
        max_workers: spec.max_models.max(1),
        idle_unload: opts.idle_unload,
        ..pmetal_serve::RouterConfig::default()
    };

    let mut extra_args = vec![
        "--cache-limit".to_owned(),
        spec.cache_limit.to_string(),
        "--max-concurrent".to_owned(),
        spec.max_concurrent.to_string(),
    ];
    if let Some(seq) = spec.max_seq_len {
        extra_args.push("--max-seq-len".to_owned());
        extra_args.push(seq.to_string());
    }
    if spec.auto_layers {
        extra_args.push("--auto-layers".to_owned());
        extra_args.extend(["--ple-offload".to_owned(), spec.ple_offload.clone()]);
        if let Some(entries) = spec.prefix_cache_entries {
            extra_args.extend(["--prefix-cache-entries".to_owned(), entries.to_string()]);
        }
        if let Some(mb) = spec.prefix_cache_mb {
            extra_args.extend(["--prefix-cache-mb".to_owned(), mb.to_string()]);
        }
        if spec.pin_expert_cache {
            extra_args.push("--pin-expert-cache".to_owned());
        }
        if let Some(policy) = &spec.expert_cache_policy {
            extra_args.extend(["--expert-cache-policy".to_owned(), policy.clone()]);
        }
        if spec.cache_route {
            extra_args.push("--cache-route".to_owned());
        }
        if let Some(mb) = spec.ple_cache_mb {
            extra_args.extend(["--ple-cache-mb".to_owned(), mb.to_string()]);
        }
        if let Some(gb) = spec.target_ram_gb {
            extra_args.extend(["--target-ram-gb".to_owned(), gb.to_string()]);
        }
    }
    if let Some(n) = spec.resident_layers {
        extra_args.push("--resident-layers".to_owned());
        extra_args.push(n.to_string());
    }
    if spec.fp8 {
        extra_args.push("--fp8".to_owned());
    }
    if let Some(ref isq_mode) = spec.isq {
        extra_args.push("--isq".to_owned());
        extra_args.push(isq_mode.clone());
    }
    if let Some(bits) = spec.kv_quant {
        extra_args.push("--kv-quant".to_owned());
        extra_args.push(bits.to_string());
    }
    if spec.no_kv_quant {
        extra_args.push("--no-kv-quant".to_owned());
    }
    if spec.kv_turboquant {
        extra_args.push("--kv-turboquant".to_owned());
    }
    if let Some(ref preset) = spec.kv_turboquant_preset {
        extra_args.extend(["--kv-turboquant-preset".to_owned(), preset.clone()]);
    }
    if let Some(bits) = spec.kv_k_bits {
        extra_args.extend(["--kv-k-bits".to_owned(), bits.to_string()]);
    }
    if let Some(bits) = spec.kv_v_bits {
        extra_args.extend(["--kv-v-bits".to_owned(), bits.to_string()]);
    }
    if spec.kv_group_size != 64 {
        extra_args.extend(["--kv-group-size".to_owned(), spec.kv_group_size.to_string()]);
    }
    if spec.ane {
        extra_args.push("--ane".to_owned());
        extra_args.extend([
            "--ane-max-seq-len".to_owned(),
            spec.ane_max_seq_len.to_string(),
        ]);
    }
    if let Some(ref lora) = spec.lora {
        extra_args.extend(["--lora".to_owned(), lora.clone()]);
    }
    if let Some(ref dir) = spec.experts_dir {
        extra_args.extend(["--experts-dir".to_owned(), dir.clone()]);
    }
    if let Some(ref ple) = spec.ple_model {
        extra_args.extend(["--ple-model".to_owned(), ple.clone()]);
    }
    if !spec.auto_layers && spec.ple_offload != "auto" {
        extra_args.extend(["--ple-offload".to_owned(), spec.ple_offload.clone()]);
    }
    if let Some(k) = spec.moe_top_k {
        extra_args.extend(["--moe-top-k".to_owned(), k.to_string()]);
    }
    if spec.moe_norm_rescale {
        extra_args.push("--moe-norm-rescale".to_owned());
    }
    if let Some(bias) = spec.residency_bias {
        extra_args.extend(["--residency-bias".to_owned(), bias.to_string()]);
    }
    if let Some(ref spec_layers) = spec.loop_layers {
        extra_args.extend(["--loop-layers".to_owned(), spec_layers.clone()]);
    }
    if !spec.auto_layers {
        if spec.pin_expert_cache {
            extra_args.push("--pin-expert-cache".to_owned());
        }
        if let Some(ref policy) = spec.expert_cache_policy {
            extra_args.extend(["--expert-cache-policy".to_owned(), policy.clone()]);
        }
        if spec.cache_route {
            extra_args.push("--cache-route".to_owned());
        }
        if let Some(mb) = spec.ple_cache_mb {
            extra_args.extend(["--ple-cache-mb".to_owned(), mb.to_string()]);
        }
    }
    if let Some(ref draft) = spec.draft_model {
        extra_args.extend(["--draft-model".to_owned(), draft.clone()]);
    }
    if let Some(tokens) = spec.draft_tokens {
        extra_args.extend(["--draft-tokens".to_owned(), tokens.to_string()]);
    }
    if let Some(budget) = spec.draft_tree_budget {
        extra_args.extend(["--draft-tree-budget".to_owned(), budget.to_string()]);
    }
    if spec.pld {
        extra_args.push("--pld".to_owned());
    }
    if spec.continuous_batch {
        extra_args.push("--continuous-batch".to_owned());
        extra_args.extend(["--cb-max-slots".to_owned(), spec.cb_max_slots.to_string()]);
    }
    if let Some(mb) = spec.expert_cache_mb {
        extra_args.push("--expert-cache-mb".to_owned());
        extra_args.push(mb.to_string());
    }
    if spec.expert_prefetch != "auto" {
        extra_args.push("--expert-prefetch".to_owned());
        extra_args.push(spec.expert_prefetch.clone());
    }

    // Explicitly disable recursive router mode inside spawned worker subprocesses
    // and mark them as router workers so shared `PMETAL_RECALL_PATH` values are
    // scoped per tokenizer hash rather than colliding across distinct models.
    let mut env = vec![
        (SERVE_ROUTER_ENV.to_owned(), "0".to_owned()),
        (ROUTER_WORKER_ENV.to_owned(), "1".to_owned()),
    ];
    if let Some(ref recall) = opts.recall_path {
        env.push((
            RECALL_PATH_ENV.to_owned(),
            recall.to_string_lossy().into_owned(),
        ));
    }

    let subprocess_cfg = pmetal_serve::SubprocessConfig {
        extra_args,
        env,
        ..pmetal_serve::SubprocessConfig::default()
    };
    (router_cfg, subprocess_cfg)
}

#[cfg(feature = "serve")]
fn scoped_recall_path(base: &std::path::Path, tokenizer_hash: &[u8; 32]) -> std::path::PathBuf {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut tok_hex_16 = String::with_capacity(16);
    for &b in &tokenizer_hash[..8] {
        tok_hex_16.push(HEX[(b >> 4) as usize] as char);
        tok_hex_16.push(HEX[(b & 0x0F) as usize] as char);
    }
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("recall");
    let file_name = match base
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
    {
        Some(ext) => format!("{stem}-{tok_hex_16}.{ext}"),
        None => format!("{stem}-{tok_hex_16}"),
    };
    base.with_file_name(file_name)
}

#[cfg(feature = "serve")]
fn init_recall_store_for_model(
    recall_path: &std::path::Path,
    model_path: &std::path::Path,
    scope_by_tokenizer: bool,
) -> anyhow::Result<(std::path::PathBuf, pmetal_serve::RecallStore)> {
    let tokenizer_hash = pmetal_serve::tokenizer_hash_from_model_dir(model_path).map_err(|e| {
        anyhow::anyhow!(
            "cannot derive recall tokenizer lock for `{}`: {e}",
            model_path.display()
        )
    })?;
    let effective_path = if scope_by_tokenizer {
        scoped_recall_path(recall_path, &tokenizer_hash)
    } else {
        recall_path.to_path_buf()
    };
    let store = pmetal_serve::RecallStore::load_or_new(
        &effective_path,
        tokenizer_hash,
        pmetal_serve::RecallConfig::default(),
    )
    .map_err(|e| anyhow::anyhow!("recall store validation failed: {e}"))?;
    if !effective_path.exists() {
        store
            .save(&effective_path)
            .map_err(|e| anyhow::anyhow!("failed to initialize 0600 recall store: {e}"))?;
    }
    Ok((effective_path, store))
}

/// Build static [`pmetal_serve::request::RequestLimits`] for offline
/// `--check-request` validation without loading model weights.
#[cfg(feature = "serve")]
fn offline_request_limits(spec: &ServeSpec) -> pmetal_serve::request::RequestLimits {
    let mut limits = pmetal_serve::request::RequestLimits::default();
    if let Some(max_seq) = spec.max_seq_len {
        limits.max_context_tokens = max_seq;
        limits.max_output_tokens = max_seq;
    }
    limits
}

/// Validate a raw JSON request payload string offline against `limits`.
#[cfg(feature = "serve")]
fn check_request_json(
    raw: &str,
    limits: &pmetal_serve::request::RequestLimits,
) -> pmetal_serve::request::OfflineValidationReport {
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(payload) => pmetal_serve::request::validate_request_offline(&payload, limits),
        Err(err) => pmetal_serve::request::OfflineValidationReport {
            valid: false,
            errors: vec![format!("invalid JSON payload: {err}")],
            warnings: Vec::new(),
            resolved_seed: 0,
            seed_generated: false,
        },
    }
}

/// Read and validate a request JSON file offline before loading any weights.
#[cfg(feature = "serve")]
fn check_request_file(
    path: &std::path::Path,
    spec: &ServeSpec,
) -> anyhow::Result<pmetal_serve::request::OfflineValidationReport> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("failed to read --check-request '{}': {e}", path.display()))?;
    let limits = offline_request_limits(spec);
    Ok(check_request_json(&raw, &limits))
}

#[cfg(feature = "serve")]
fn parse_hud_snapshot(
    v: &serde_json::Value,
    prev_tokens: &mut Option<u64>,
    dt: f64,
    history_tok_s: &mut Vec<f64>,
    history_ttft: &mut Vec<f64>,
) -> crate::cli::serve_hud::ServeHudSnapshot {
    let total_tokens = v
        .get("total_completion_tokens")
        .or_else(|| v.get("completion_tokens"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let tok_s = match *prev_tokens {
        Some(prev) => total_tokens.saturating_sub(prev) as f64 / dt.max(1e-3),
        None => v
            .get("rolling_tokens_per_second")
            .or_else(|| v.get("decode_tok_s"))
            .or_else(|| v.get("tokens_per_second"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0),
    };
    *prev_tokens = Some(total_tokens);
    if history_tok_s.len() >= 32 {
        history_tok_s.remove(0);
    }
    history_tok_s.push(tok_s);
    let ttft_p50 = v
        .get("ttft_p50_ms")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    let ttft_p95 = v
        .get("ttft_p95_ms")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    let ttft_p99 = v
        .get("ttft_p99_ms")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    if history_ttft.len() >= 32 {
        history_ttft.remove(0);
    }
    history_ttft.push(ttft_p50);
    let mem = v.get("memory");
    let moe = v.get("moe");
    let pfx = v.get("prefix_cache");
    let gib = 1024.0 * 1024.0 * 1024.0;
    crate::cli::serve_hud::ServeHudSnapshot {
        tok_s,
        tok_s_history: history_tok_s.clone(),
        ttft_history_ms: history_ttft.clone(),
        ttft_p50_ms: ttft_p50,
        ttft_p95_ms: ttft_p95,
        ttft_p99_ms: ttft_p99,
        phys_footprint_gb: mem
            .and_then(|m| m.get("phys_footprint_bytes"))
            .or_else(|| v.get("phys_footprint_bytes"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0)
            / gib,
        working_set_gb: mem
            .and_then(|m| m.get("working_set_bytes"))
            .or_else(|| v.get("working_set_bytes"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0)
            / gib,
        expert_hit_rate: moe
            .and_then(|m| m.get("expert_hit_rate"))
            .or_else(|| v.get("expert_hit_rate"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0),
        prefix_ram_hits: pfx
            .and_then(|p| p.get("ram_hits").or_else(|| p.get("hits")))
            .or_else(|| v.get("prefix_ram_hits"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0),
        prefix_ssd_hits: pfx
            .and_then(|p| p.get("ssd_hits").or_else(|| p.get("disk_hits")))
            .or_else(|| v.get("prefix_ssd_hits"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0),
        spec_accepted: v
            .get("speculative_accepted_tokens")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0),
        spec_drafted: v
            .get("speculative_drafted_tokens")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0),
        spec_replayed: v
            .get("speculative_replayed_tokens")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0),
        in_flight: v
            .get("in_flight_requests")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0),
    }
}

#[cfg(feature = "serve")]
fn spawn_stderr_hud(host: String, port: u16, plain: bool) -> Option<tokio::task::JoinHandle<()>> {
    if !crate::cli::serve_hud::should_enable_hud(plain) {
        return None;
    }
    let connect_host = match host.as_str() {
        "0.0.0.0" | "::" | "[::]" => "127.0.0.1".to_owned(),
        other => other.to_owned(),
    };
    let addr = format!("{connect_host}:{port}");
    Some(tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut history_tok_s: Vec<f64> = Vec::with_capacity(64);
        let mut history_ttft: Vec<f64> = Vec::with_capacity(64);
        let mut prev_tokens: Option<u64> = None;
        let mut prev_instant = std::time::Instant::now();
        let mut drew_frame = false;
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(1));
        loop {
            interval.tick().await;
            let Ok(mut stream) = tokio::net::TcpStream::connect(&addr).await else {
                continue;
            };
            let req =
                format!("GET /v1/metrics HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
            if stream.write_all(req.as_bytes()).await.is_err() {
                continue;
            }
            let mut raw = Vec::with_capacity(4096);
            if stream.read_to_end(&mut raw).await.is_err() {
                continue;
            }
            let text = String::from_utf8_lossy(&raw);
            let Some((_, body)) = text.split_once("\r\n\r\n") else {
                continue;
            };
            let Ok(v) = serde_json::from_str::<serde_json::Value>(body) else {
                continue;
            };
            let now = std::time::Instant::now();
            let dt = now.duration_since(prev_instant).as_secs_f64().max(1e-3);
            prev_instant = now;
            let snap = parse_hud_snapshot(
                &v,
                &mut prev_tokens,
                dt,
                &mut history_tok_s,
                &mut history_ttft,
            );
            let frame = crate::cli::serve_hud::format_hud_frame(&snap, true);
            if drew_frame {
                eprintln!("\x1b[2A\r\x1b[J{frame}");
            } else {
                eprintln!("{frame}");
                drew_frame = true;
            }
        }
    }))
}

/// Start the OpenAI-compatible inference server.
///
/// The server listens at once and loads its models behind it: `/health`
/// answers from the start, and `/v1/models` lists each model once it has
/// loaded and warmed up.
#[cfg(feature = "serve")]
pub(crate) async fn run_serve_with_ui(
    spec: ServeSpec,
    api_keys: Vec<String>,
    ui_plain: bool,
) -> anyhow::Result<()> {
    use pmetal_serve::server::{ModelLoad, ModelLoads, run_server_loading};

    if let Some(ref req_path) = spec.check_request {
        let report = check_request_file(std::path::Path::new(req_path), &spec)?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        let _ = std::io::Write::flush(&mut std::io::stdout());
        if report.valid {
            return Ok(());
        }
        std::process::exit(2);
    }

    #[cfg(not(feature = "speech"))]
    if spec.tts_model.is_some() {
        anyhow::bail!("--tts-model requires the 'speech' feature");
    }
    #[cfg(not(feature = "speech"))]
    if spec.stt_model.is_some() {
        anyhow::bail!("--stt-model requires the 'speech' feature");
    }
    #[cfg(not(feature = "image"))]
    if spec.image_model.is_some() {
        anyhow::bail!("--image-model requires the 'image' feature");
    }
    #[cfg(not(feature = "image"))]
    if spec.image_gen_model.is_some() {
        anyhow::bail!("--image-gen-model requires the 'image' feature");
    }
    #[cfg(not(feature = "music"))]
    if spec.music_model.is_some() {
        anyhow::bail!("--music-model requires the 'music' feature");
    }
    #[cfg(not(feature = "video"))]
    if spec.video_model.is_some() {
        anyhow::bail!("--video-model requires the 'video' feature");
    }
    let runtime_opts = serve_runtime_options_from_env()?;
    if runtime_opts.router_mode {
        let serve_cfg = access_config(&spec, api_keys)?;
        let (router_cfg, subprocess_cfg) = build_router_configs(&spec, &runtime_opts);
        let backend = std::sync::Arc::new(pmetal_serve::SubprocessBackend::new(subprocess_cfg));
        let router = std::sync::Arc::new(pmetal_serve::ModelRouter::new(backend, router_cfg));
        return pmetal_serve::run_router_server(router, serve_cfg).await;
    }

    pmetal_runtime::memory::set_buffer_cache_limit(
        usize::try_from(spec.cache_limit.saturating_mul(1 << 20)).unwrap_or(usize::MAX),
    );
    if spec.dist.as_deref() == Some("tensor") {
        #[cfg(feature = "distributed")]
        {
            let rdma = pmetal_distributed::LocalRdmaCapabilities::probe();
            let group_world = pmetal_runtime::distributed::Group::init(false)
                .map(|g| g.size())
                .unwrap_or(1);
            if group_world > 1 {
                tracing::info!(
                    world_size = group_world,
                    rdma_ctl = ?rdma.rdma_ctl,
                    fast_synch = rdma.fast_synch_recommended,
                    "--dist tensor active across distributed group"
                );
            } else {
                tracing::info!(
                    rdma_ctl = ?rdma.rdma_ctl,
                    fast_synch = rdma.fast_synch_recommended,
                    "--dist tensor enabled; single-Mac rank (pass distributed hostfile or `pmetal cluster join` for multi-Mac TP)"
                );
            }
        }
        #[cfg(not(feature = "distributed"))]
        anyhow::bail!("--dist tensor requires the 'distributed' feature");
    }
    let dynamic_max_seq = spec.max_seq_len;
    let dynamic_cache_req = pmetal::inference_runner::CacheModeRequest {
        kv_quant: spec.kv_quant,
        kv_k_bits: spec.kv_k_bits,
        kv_v_bits: spec.kv_v_bits,
        kv_group_size: spec.kv_group_size,
        kv_turboquant: spec.kv_turboquant,
        kv_turboquant_preset: spec
            .kv_turboquant_preset
            .as_deref()
            .map(|name| name.parse::<pmetal::inference_runner::TurboQuantPreset>())
            .transpose()
            .map_err(|e| anyhow::anyhow!("--kv-turboquant-preset: {e}"))?,
        no_kv_quant: spec.no_kv_quant,
        fp8: spec.fp8,
    };
    let dynamic_isq = spec
        .isq
        .as_deref()
        .map(|s| {
            s.parse::<pmetal_models::isq::IsqMode>()
                .map_err(|e| anyhow::anyhow!("--isq: {e}"))
        })
        .transpose()?
        .unwrap_or(pmetal_models::isq::IsqMode::Off);
    let dynamic_ple_offload =
        pmetal_runtime::disk_embedding::PleOffloadMode::parse(&spec.ple_offload)
            .map_err(|e| anyhow::anyhow!("--ple-offload: {e}"))?;
    let dynamic_moe_routing = pmetal_models::moe_routing::MoeRoutingOverride {
        top_k: spec.moe_top_k.map(|k| k as i32),
        norm_rescale: spec.moe_norm_rescale,
        residency_bias: spec.residency_bias.unwrap_or(0.0),
    };
    let dynamic_looped_depth = spec
        .loop_layers
        .as_deref()
        .map(pmetal_models::looped_depth::LoopedDepthConfig::parse_cli_spec)
        .transpose()?;
    let dynamic_placement = if let Some(n) = spec.resident_layers {
        pmetal_models::ModelPlacement::LayerStreamed { resident_layers: n }
    } else if spec.experts_dir.is_some() {
        pmetal_models::ModelPlacement::ExpertOffload
    } else {
        pmetal_models::ModelPlacement::Auto
    };
    let dynamic_policy = pmetal_models::ModelLoadPolicy::new()
        .keep_quantized(!spec.fp8 && !dynamic_isq.is_active())
        .with_isq(dynamic_isq)
        .with_placement(dynamic_placement)
        .with_ple_offload(dynamic_ple_offload)
        .with_moe_routing(dynamic_moe_routing)
        .with_ane(spec.ane);
    let dynamic_policy = match dynamic_looped_depth {
        Some(ld) => dynamic_policy.with_looped_depth(ld),
        None => dynamic_policy,
    };
    let dynamic_fp8 = spec.fp8;
    let dynamic_experts_dir = spec.experts_dir.clone();
    let dynamic_expert_cache_mb = spec.expert_cache_mb;
    let dynamic_pin_expert_cache = spec.pin_expert_cache;
    if spec.cache_route {
        pmetal_models::cache_route::set_global_cache_route_enabled(true);
    }
    if let Some(mb) = spec.ple_cache_mb {
        pmetal_runtime::disk_embedding::set_default_ple_cache_mb(mb as usize);
    }
    let dynamic_expert_cache_policy = spec
        .expert_cache_policy
        .as_deref()
        .map(|s| s.parse::<pmetal_models::expert_offload::ExpertCachePolicy>())
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let dynamic_expert_prefetch: pmetal_models::expert_prefetch::ExpertPrefetchMode = spec
        .expert_prefetch
        .parse()
        .map_err(|e: String| anyhow::anyhow!("--expert-prefetch: {e}"))?;
    let llm_loader: pmetal_serve::LlmLoader = std::sync::Arc::new(move |requested_id: &str| {
        let req_id = requested_id.to_owned();
        let cache_req = dynamic_cache_req;
        let policy = dynamic_policy.clone();
        let experts_dir = dynamic_experts_dir.clone();
        Box::pin(async move {
            let model_path = pmetal_hub::resolve_model_path(&req_id, None, None)
                .await
                .map_err(|_| pmetal_serve::error::ServeError::ModelNotFound(req_id.clone()))?;
            tokio::task::spawn_blocking(move || {
                let encoder_dir = pmetal_core::transformer_dir(&model_path);
                let tokenizer = serve_tokenizer(&model_path, &encoder_dir)
                    .map_err(|e| pmetal_serve::error::ServeError::Internal(e.to_string()))?;
                let load_path = encoder_dir.clone();
                let seq_len = dynamic_max_seq.unwrap_or_else(|| {
                    pmetal::inference_runner::default_serve_context_len(&encoder_dir, 1).tokens
                });
                let use_ane = policy.use_ane;
                let load = move || -> anyhow::Result<pmetal_models::dispatcher::DynamicModel> {
                    if let pmetal_models::ModelPlacement::LayerStreamed { resident_layers } =
                        policy.placement
                    {
                        return pmetal_models::dispatcher::DynamicModel::load_layer_streamed(
                            &load_path,
                            resident_layers,
                        )
                        .map_err(|e| anyhow::anyhow!("{e}"));
                    }
                    let mut model = pmetal_models::dispatcher::DynamicModel::load_with_options(
                        &load_path,
                        policy.to_dynamic_load_options(),
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                    if dynamic_fp8 {
                        model.quantize_fp8().map_err(|e| anyhow::anyhow!("{e}"))?;
                    }
                    if let Some(ref dir) = experts_dir {
                        let experts_path = std::path::Path::new(dir);
                        let mut offload_opts = if let Some(mb) = dynamic_expert_cache_mb {
                            pmetal_models::expert_offload::ExpertOffloadOptions {
                                cache_bytes: mb.saturating_mul(1024 * 1024),
                                ..pmetal_models::expert_offload::ExpertOffloadOptions::default()
                            }
                        } else {
                            pmetal_models::expert_offload::ExpertOffloadOptions::default()
                        };
                        if let Some(cp) = dynamic_expert_cache_policy {
                            offload_opts.policy = cp;
                        }
                        if dynamic_pin_expert_cache {
                            offload_opts.pin_memory = true;
                        }
                        offload_opts.prefetch = dynamic_expert_prefetch;
                        offload_opts.adaptive_cache = dynamic_expert_cache_mb.is_none();
                        model
                            .enable_expert_offloading_with_options(experts_path, offload_opts)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                    }
                    Ok(model)
                };
                let engine = pmetal_serve::InferenceEngine::new_with_backend(
                    load,
                    tokenizer,
                    req_id,
                    &model_path,
                    seq_len,
                    use_ane,
                    4096,
                )
                .map_err(|e| pmetal_serve::error::ServeError::Internal(e.to_string()))?
                .with_cache_request(cache_req);
                engine
                    .warm_up()
                    .map_err(|e| pmetal_serve::error::ServeError::Internal(e.to_string()))?;
                Ok(engine)
            })
            .await
            .map_err(|e| pmetal_serve::error::ServeError::Internal(e.to_string()))?
        })
    });
    let mut loads = ModelLoads {
        llm_loader: Some(llm_loader),
        ..Default::default()
    };
    #[cfg(feature = "speech")]
    if let Some(id) = spec.tts_model.as_deref() {
        loads.speech = Some(speech_load(id, &spec.tts_voice).await?);
    }
    #[cfg(feature = "speech")]
    if let Some(id) = spec.stt_model.as_deref() {
        loads.transcription = Some(transcription_load(id, spec.stt_aligner.as_deref()).await?);
    }
    #[cfg(feature = "image")]
    if let Some(id) = spec.image_model.as_deref() {
        loads.image_upscale = Some(image_upscale_load(id, &spec.image_quant).await?);
    }
    #[cfg(feature = "image")]
    if let Some(id) = spec.image_gen_model.as_deref() {
        loads.image_gen = Some(image_gen_load(id, &spec.image_gen_quant).await?);
    }
    #[cfg(feature = "music")]
    if let Some(id) = spec.music_model.as_deref() {
        loads.music = Some(music_load(id, &spec.music_precision, spec.music_staged).await?);
    }
    #[cfg(feature = "video")]
    if let Some(id) = spec.video_model.as_deref() {
        loads.video = Some(video_load(id, &spec.video_precision, spec.video_staged).await?);
    }
    if spec.model.trim().is_empty() {
        return run_server_loading(loads, access_config(&spec, api_keys)?).await;
    }
    let ServeSpec {
        model: ref model_id,
        max_seq_len,
        auto_layers,
        resident_layers,
        ref experts_dir,
        ref ple_model,
        ref ple_offload,
        ref lora,
        fp8,
        ref isq,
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
        ref speculate,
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
        cache_route,
        ple_cache_mb,
        ref expert_prefetch,
        residency_bias,
        adaptive_verify,
        ..
    } = spec;
    let model_id = model_id.clone();
    let experts_dir = experts_dir.clone();
    let ple_model = ple_model.clone();
    let loop_layers = loop_layers.clone();
    let ple_offload_mode =
        pmetal::inference_runner::parse_ple_offload(ple_offload).map_err(anyhow::Error::msg)?;
    let layer_offload = auto_layers || resident_layers.is_some();
    if layer_offload
        && (ane_enabled
            || lora.is_some()
            || !spec.adapter.is_empty()
            || experts_dir.is_some()
            || ple_model.is_some()
            || loop_layers.is_some()
            || draft_model.is_some()
            || mtp
            || mtp_model.is_some()
            || fp8
            || moe_top_k.is_some()
            || moe_norm_rescale
            || residency_bias.is_some()
            || cache_route)
    {
        anyhow::bail!(
            "Automatic or explicit placement requires GPU text inference without adapters, draft models, MTP, FP8 conversion, MoE settings, PLE donors or looped layers"
        );
    }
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
    let _ = crate::commands::preflight_model_dir(&model_path, Some("serve"), &model_id)?;
    let encoder_dir = pmetal_core::transformer_dir(&model_path);
    if let Some(ref recall_path) = runtime_opts.recall_path {
        let (effective_path, recall_store) =
            init_recall_store_for_model(recall_path, &model_path, runtime_opts.router_worker)?;
        tracing::info!(
            path = %effective_path.display(),
            entries = recall_store.len(),
            "Initialized tokenizer-locked 0600 recall store"
        );
    }
    let ple_model_path = if let Some(ref donor) = ple_model {
        Some(pmetal_hub::resolve_model_path(donor, None, None).await?)
    } else {
        None
    };
    if pmetal_models::decision::is_decision_model(&model_path) {
        if spec.tts_model.is_some()
            || spec.stt_model.is_some()
            || spec.image_model.is_some()
            || spec.image_gen_model.is_some()
            || spec.music_model.is_some()
            || spec.video_model.is_some()
        {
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
                pmetal::inference_runner::default_serve_context_len(&encoder_dir, sequences);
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
    } else if let Some(ref draft) = draft_path.clone().filter(|_| !ane_enabled) {
        Some(SpeculatorSpec::Draft {
            path: draft.clone(),
            tokens: draft_tokens,
            tree_budget: draft_tree_budget,
            adaptive_draft_width: adaptive_verify,
        })
    } else {
        match speculate.as_deref().map(str::trim) {
            None | Some("") => None,
            Some("off") | Some("none") => None,
            Some("pld") => Some(SpeculatorSpec::PromptLookup {
                max_draft_tokens: draft_tokens.unwrap_or(6),
            }),
            Some("mtp") => Some(SpeculatorSpec::QwenMtp {
                checkpoint: model_path.clone(),
                draft_tokens: draft_tokens.unwrap_or(3),
            }),
            Some("auto") => Some(InferenceEngine::resolve_auto_speculator(&model_path)),
            Some(other) => {
                anyhow::bail!("--speculate '{other}' is invalid (expected auto, off, mtp, or pld)")
            }
        }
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

    let parsed_isq = isq
        .as_deref()
        .map(|s| {
            s.parse::<pmetal_models::isq::IsqMode>()
                .map_err(|e| anyhow::anyhow!("--isq: {e}"))
        })
        .transpose()?
        .unwrap_or(pmetal_models::isq::IsqMode::Off);
    if layer_offload && parsed_isq.is_active() {
        anyhow::bail!("Layer streaming cannot be combined with --isq");
    }
    if fp8 && parsed_isq.is_active() {
        anyhow::bail!("--isq and --fp8 cannot be used together");
    }
    if cache_route {
        pmetal_models::cache_route::set_global_cache_route_enabled(true);
    }
    if let Some(mb) = ple_cache_mb {
        pmetal_runtime::disk_embedding::set_default_ple_cache_mb(mb as usize);
    }
    let parsed_cache_policy = expert_cache_policy
        .as_deref()
        .map(|s| s.parse::<pmetal_models::expert_offload::ExpertCachePolicy>())
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let parsed_prefetch_mode: pmetal_models::expert_prefetch::ExpertPrefetchMode = expert_prefetch
        .parse()
        .map_err(|e: String| anyhow::anyhow!("--expert-prefetch: {e}"))?;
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
    // An explicit RAM prefix cache competes with decoder residency. In
    // automatic mode otherwise leave the budget to active sequences.
    let prefix_cache_entries =
        if auto_layers && prefix_cache_mb.is_none() && prefix_cache_entries.is_none() {
            Some(0)
        } else {
            prefix_cache_entries
        };
    let auto_budget = if auto_layers {
        let budget = pmetal::inference_runner::dense_layer_budget(target_ram_gb)?;
        let reserve = if prefix_cache_entries == Some(0) {
            0
        } else {
            let mb = prefix_cache_mb.unwrap_or(2048);
            anyhow::ensure!(
                mb > 0,
                "--auto-layers requires a bounded prefix cache or --prefix-cache-entries 0"
            );
            (mb as u64).saturating_mul(1 << 20)
        };
        anyhow::ensure!(reserve < budget, "RAM prefix cache exceeds layer budget");
        Some(budget - reserve)
    } else {
        None
    };
    let load_path = encoder_dir.clone();
    let load = move || -> anyhow::Result<DynamicModel> {
        if let Some(budget) = auto_budget {
            let slots = if continuous_batch {
                cb_max_slots.max(1)
            } else {
                1
            };
            return Ok(DynamicModel::load_auto_resident(
                &load_path,
                budget,
                max_seq_len,
                slots,
                pmetal_models::offload_plan::AutoResidencyOptions {
                    reserve_glimmer_vision: true,
                    ple_offload: ple_offload_mode,
                    expert_cache_bytes: expert_cache_mb.map(|mb| mb.saturating_mul(1 << 20)),
                    pin_memory: pin_expert_cache,
                    policy: parsed_cache_policy,
                    prefetch: Some(parsed_prefetch_mode),
                },
            )?);
        }
        if let Some(n) = resident_layers {
            return DynamicModel::load_layer_streamed(&load_path, n)
                .map_err(|e| anyhow::anyhow!(e.to_string()));
        }
        let placement = if experts_dir.is_some() {
            pmetal_models::ModelPlacement::ExpertOffload
        } else {
            pmetal_models::ModelPlacement::Resident
        };
        let policy = pmetal_models::ModelLoadPolicy::new()
            // A decode step reads every weight: a quantized checkpoint stays
            // packed unless FP8 or ISQ conversion is requested on top.
            .keep_quantized(!fp8 && !parsed_isq.is_active())
            .with_isq(parsed_isq)
            .with_placement(placement)
            .with_ple_offload(ple_offload_mode)
            .with_moe_routing(moe_routing)
            .with_ane(ane_enabled);
        let policy = match ple_model_path {
            Some(ref dir) => policy.with_ple_model_dir(dir.clone()),
            None => policy,
        };
        let policy = match looped_depth {
            Some(ref ld) => policy.with_looped_depth(ld.clone()),
            None => policy,
        };
        let mut model =
            DynamicModel::load_with_options(&load_path, policy.to_dynamic_load_options())?;

        // Quantize to FP8 if requested
        if fp8 {
            tracing::info!("Quantizing model weights to FP8 E4M3...");
            model.quantize_fp8()?;
        }

        // Enable expert offloading when an expert source is provided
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
            offload_opts.prefetch = parsed_prefetch_mode;
            offload_opts.adaptive_cache = expert_cache_mb.is_none();
            tracing::info!(
                prefetch = %parsed_prefetch_mode,
                adaptive_cache = offload_opts.adaptive_cache,
                cache_mb = offload_opts.cache_bytes / (1024 * 1024),
                "Enabling MoE expert offloading"
            );
            model.enable_expert_offloading_with_options(experts_path, offload_opts)?;
        } else if model.requires_expert_offloading() {
            anyhow::bail!(
                "this model requires expert offloading. Pass --experts-dir with the compatible local checkpoint or the output of `pmetal pack-experts`"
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
        let tokenizer = serve_tokenizer(&model_path, &encoder_dir)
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
        let engine = if let Some(ref lora_path) = lora_namespace_path {
            engine.set_prefix_cache_lora_namespace(Some(lora_path));
            engine.with_startup_adapter_head(lora_path)?
        } else {
            engine
        };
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

    loads.llm = Some(ModelLoad {
        id: model_id,
        load: Box::new(load_engine),
    });
    let hud_task = spawn_stderr_hud(spec.host.clone(), spec.port, ui_plain);
    let result = run_server_loading(loads, access_config(&spec, api_keys)?).await;
    if let Some(handle) = hud_task {
        handle.abort();
    }
    result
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
        let ok = parse_named_pairs(&["lora1=/tmp/a".into(), "lora2=/tmp/b".into()], "--adapter")
            .unwrap();
        assert_eq!(ok.len(), 2);
        assert_eq!(ok[0].0, "lora1");
        assert!(parse_named_pairs(&["missing_equals".into()], "--adapter").is_err());
        assert!(parse_named_pairs(&["=/tmp/a".into()], "--adapter").is_err());
        assert!(parse_named_pairs(&["name=".into()], "--adapter").is_err());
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

    #[test]
    fn parse_serve_runtime_options_parses_env_and_rejects_invalid() {
        let opts = parse_serve_runtime_options(|k| match k {
            SERVE_ROUTER_ENV => Some("true".into()),
            IDLE_UNLOAD_SECS_ENV => Some("300".into()),
            RECALL_PATH_ENV => Some("/tmp/pmetal-recall.pmrc".into()),
            ROUTER_MEMORY_FLOOR_MB_ENV => Some("2048".into()),
            _ => None,
        })
        .unwrap();
        assert!(opts.router_mode);
        assert_eq!(opts.idle_unload, Some(std::time::Duration::from_secs(300)));
        assert_eq!(
            opts.recall_path,
            Some(std::path::PathBuf::from("/tmp/pmetal-recall.pmrc"))
        );
        assert_eq!(opts.memory_floor_bytes, 2048 * 1024 * 1024);

        let zero_idle = parse_serve_runtime_options(|k| match k {
            IDLE_UNLOAD_SECS_ENV => Some("0".into()),
            _ => None,
        })
        .unwrap();
        assert!(!zero_idle.router_mode);
        assert!(zero_idle.idle_unload.is_none());

        assert!(
            parse_serve_runtime_options(|k| (k == SERVE_ROUTER_ENV).then(|| "maybe".into()))
                .is_err()
        );
        assert!(
            parse_serve_runtime_options(|k| (k == IDLE_UNLOAD_SECS_ENV).then(|| "abc".into()))
                .is_err()
        );
        assert!(
            parse_serve_runtime_options(|k| (k == ROUTER_MEMORY_FLOOR_MB_ENV).then(|| "-5".into()))
                .is_err()
        );
    }

    #[test]
    fn router_workers_preserve_automatic_placement() {
        let spec = ServeSpec {
            auto_layers: true,
            target_ram_gb: Some(8.0),
            ple_offload: "off".into(),
            continuous_batch: true,
            cb_max_slots: 3,
            prefix_cache_entries: Some(10),
            prefix_cache_mb: Some(128),
            pin_expert_cache: true,
            expert_cache_policy: Some("lru".into()),
            expert_cache_mb: Some(512),
            ..Default::default()
        };
        let (_, worker) =
            build_router_configs(&spec, &parse_serve_runtime_options(|_| None).unwrap());
        let args = worker.extra_args;
        assert!(args.iter().any(|arg| arg == "--auto-layers"));
        assert!(args.iter().any(|arg| arg == "--pin-expert-cache"));
        for pair in [
            ["--target-ram-gb", "8"],
            ["--ple-offload", "off"],
            ["--cb-max-slots", "3"],
            ["--prefix-cache-entries", "10"],
            ["--prefix-cache-mb", "128"],
            ["--expert-cache-policy", "lru"],
            ["--expert-cache-mb", "512"],
        ] {
            assert!(args.windows(2).any(|w| w == pair), "{pair:?}");
        }
    }

    #[test]
    fn build_router_configs_disables_recursive_router_and_forwards_recall() {
        let spec = ServeSpec {
            max_models: 3,
            cache_limit: 128,
            max_seq_len: Some(8192),
            pld: true,
            ..Default::default()
        };
        let opts = ServeRuntimeOptions {
            router_mode: true,
            router_worker: false,
            idle_unload: Some(std::time::Duration::from_secs(180)),
            recall_path: Some(std::path::PathBuf::from("/var/tmp/recall.pmrc")),
            memory_floor_bytes: 3 * 1024 * 1024 * 1024,
        };
        let (router_cfg, sub_cfg) = build_router_configs(&spec, &opts);
        assert_eq!(router_cfg.max_workers, 3);
        assert_eq!(router_cfg.memory_floor_bytes, 3 * 1024 * 1024 * 1024);
        assert_eq!(
            router_cfg.idle_unload,
            Some(std::time::Duration::from_secs(180))
        );
        assert!(
            sub_cfg
                .env
                .iter()
                .any(|(k, v)| k == SERVE_ROUTER_ENV && v == "0")
        );
        assert!(
            sub_cfg
                .env
                .iter()
                .any(|(k, v)| k == ROUTER_WORKER_ENV && v == "1")
        );
        assert!(
            sub_cfg
                .env
                .iter()
                .any(|(k, v)| k == RECALL_PATH_ENV && v == "/var/tmp/recall.pmrc")
        );
        assert!(sub_cfg.extra_args.contains(&"--pld".to_owned()));
        assert!(sub_cfg.extra_args.contains(&"8192".to_owned()));
    }

    #[test]
    fn init_recall_store_for_model_locks_to_tokenizer_and_creates_0o600_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let model_dir = dir.path().join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("tokenizer.json"), b"{\"vocab\":{\"a\":1}}").unwrap();
        let recall_path = dir.path().join("recall.pmrc");

        // Standalone serve uses exact path and enforces fail-closed TokenizerMismatch.
        let (path_out, store) =
            init_recall_store_for_model(&recall_path, &model_dir, false).unwrap();
        assert_eq!(path_out, recall_path);
        assert!(store.is_empty());
        assert!(recall_path.is_file());

        // Reload with same tokenizer succeeds.
        assert!(init_recall_store_for_model(&recall_path, &model_dir, false).is_ok());

        // Mutating tokenizer.json fails closed with tokenizer mismatch.
        std::fs::write(model_dir.join("tokenizer.json"), b"{\"vocab\":{\"b\":2}}").unwrap();
        let err = init_recall_store_for_model(&recall_path, &model_dir, false).unwrap_err();
        assert!(
            err.to_string().contains("tokenizer hash mismatch"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn router_worker_recall_store_scopes_distinct_tokenizers_without_collision() {
        let dir = tempfile::TempDir::new().unwrap();
        let model_a = dir.path().join("model-a");
        let model_b = dir.path().join("model-b");
        std::fs::create_dir_all(&model_a).unwrap();
        std::fs::create_dir_all(&model_b).unwrap();
        std::fs::write(model_a.join("tokenizer.json"), b"{\"vocab\":{\"alpha\":1}}").unwrap();
        std::fs::write(model_b.join("tokenizer.json"), b"{\"vocab\":{\"beta\":2}}").unwrap();

        let shared_base = dir.path().join("recall.pmrc");
        let (path_a, store_a) = init_recall_store_for_model(&shared_base, &model_a, true).unwrap();
        let (path_b, store_b) = init_recall_store_for_model(&shared_base, &model_b, true).unwrap();

        assert!(store_a.is_empty());
        assert!(store_b.is_empty());
        assert_ne!(path_a, path_b);
        assert_ne!(path_a, shared_base);
        assert_ne!(path_b, shared_base);
        assert_eq!(path_a.extension().and_then(|e| e.to_str()), Some("pmrc"));
        assert_eq!(path_b.extension().and_then(|e| e.to_str()), Some("pmrc"));
        assert!(path_a.is_file());
        assert!(path_b.is_file());

        // Subsequent loads for both models reuse their respective tokenizer-scoped files.
        let (path_a2, _) = init_recall_store_for_model(&shared_base, &model_a, true).unwrap();
        let (path_b2, _) = init_recall_store_for_model(&shared_base, &model_b, true).unwrap();
        assert_eq!(path_a2, path_a);
        assert_eq!(path_b2, path_b);
    }

    #[test]
    fn check_request_file_validates_offline_and_respects_max_seq_len() {
        let dir = tempfile::TempDir::new().unwrap();
        let valid_path = dir.path().join("valid.json");
        std::fs::write(
            &valid_path,
            r#"{"model":"qwen","temperature":0.7,"max_tokens":512,"seed":7,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();

        let spec = ServeSpec {
            max_seq_len: Some(1024),
            ..Default::default()
        };
        let report = check_request_file(&valid_path, &spec).unwrap();
        assert!(report.valid, "expected valid report: {report:?}");
        assert_eq!(report.resolved_seed, 7);
        assert!(!report.seed_generated);

        // Exceeding max_seq_len limit produces invalid report.
        let tight_spec = ServeSpec {
            max_seq_len: Some(256),
            ..Default::default()
        };
        let too_long = check_request_file(&valid_path, &tight_spec).unwrap();
        assert!(!too_long.valid);
        assert!(too_long.errors.iter().any(|e| e.contains("max_tokens")));

        // Malformed JSON returns structured invalid report instead of panicking.
        let bad_json_path = dir.path().join("bad.json");
        std::fs::write(&bad_json_path, "{not valid json").unwrap();
        let bad_report = check_request_file(&bad_json_path, &spec).unwrap();
        assert!(!bad_report.valid);
        assert!(bad_report.errors.iter().any(|e| e.contains("invalid JSON")));

        // Missing path surfaces I/O error.
        assert!(check_request_file(&dir.path().join("missing.json"), &spec).is_err());
    }

    #[test]
    fn access_config_threads_and_cleans_allowed_controls() {
        let spec = ServeSpec {
            tts_model: Some("qwen3-tts".into()),
            allowed_controls: vec![" laugh ".into(), "".into(), "  ".into(), "whisper".into()],
            ..Default::default()
        };
        let cfg = access_config(&spec, Vec::new()).unwrap();
        assert_eq!(cfg.allowed_controls, vec!["laugh", "whisper"]);
    }

    #[test]
    fn parse_hud_snapshot_reads_nested_v1_metrics_schema() {
        let gib = 1024.0 * 1024.0 * 1024.0;
        let payload = serde_json::json!({
            "in_flight_requests": 3,
            "total_completion_tokens": 120,
            "rolling_tokens_per_second": 412.5,
            "ttft_p50_ms": 11.0,
            "ttft_p95_ms": 24.5,
            "ttft_p99_ms": 38.0,
            "speculative_accepted_tokens": 18,
            "speculative_drafted_tokens": 24,
            "speculative_replayed_tokens": 2,
            "memory": {
                "phys_footprint_bytes": 16.0 * gib,
                "working_set_bytes": 96.0 * gib
            },
            "moe": {
                "expert_hit_rate": 0.875
            },
            "prefix_cache": {
                "ram_hits": 5,
                "ssd_hits": 2,
                "disk_hits": 1,
                "hits": 7
            }
        });
        let mut prev = None;
        let mut hist_tps = Vec::new();
        let mut hist_ttft = Vec::new();
        let snap1 = parse_hud_snapshot(&payload, &mut prev, 1.0, &mut hist_tps, &mut hist_ttft);
        assert!((snap1.tok_s - 412.5).abs() < 1e-6);
        assert!((snap1.phys_footprint_gb - 16.0).abs() < 1e-6);
        assert!((snap1.working_set_gb - 96.0).abs() < 1e-6);
        assert!((snap1.expert_hit_rate - 0.875).abs() < 1e-6);
        assert_eq!(snap1.prefix_ram_hits, 5);
        assert_eq!(snap1.prefix_ssd_hits, 2);
        assert_eq!(snap1.spec_accepted, 18);
        assert_eq!(snap1.spec_drafted, 24);
        assert_eq!(snap1.spec_replayed, 2);
        assert_eq!(snap1.in_flight, 3);
        assert_eq!(snap1.ttft_p50_ms, 11.0);
        assert_eq!(snap1.ttft_p95_ms, 24.5);
        assert_eq!(snap1.ttft_p99_ms, 38.0);

        let mut payload2 = payload.clone();
        payload2["total_completion_tokens"] = serde_json::json!(220);
        let snap2 = parse_hud_snapshot(&payload2, &mut prev, 0.5, &mut hist_tps, &mut hist_ttft);
        assert!((snap2.tok_s - 200.0).abs() < 1e-6);
        assert_eq!(hist_tps.len(), 2);
    }
}
