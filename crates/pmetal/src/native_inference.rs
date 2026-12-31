//! Native inference — all models through the pmetal-runtime native engines.
//!
//! Each architecture has its own `run_{arch}` function that owns the full
//! pipeline: load config → load weights → prefill → decode. Engine selection
//! and architecture detection delegate to `pmetal-models` (when the `models`
//! feature is enabled) and `pmetal-core`'s canonical registry.

use std::path::Path;
use std::time::{Duration, Instant};

use pmetal_runtime::turboquant::TurboQuantConfig;

pub(crate) fn ensure_native_runtime_metal_available() -> Result<(), String> {
    if pmetal_metal::context::MetalContext::device_available() {
        Ok(())
    } else {
        Err("Native bridge inference requires Metal: No Metal device found. Ensure running on Apple Silicon or macOS with Metal support.".to_string())
    }
}

// ============================================================================
// Architecture enum
// ============================================================================

/// Supported model architectures for native inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NativeArch {
    /// Qwen3 and Qwen3-MoE (`model_type = "qwen3"` / `"qwen3_moe"`).
    Qwen3,
    /// Qwen3.5 dense or MoE (`qwen3_5*` and `qwen3_5_moe*` model types).
    Qwen3_5,
    /// Llama 4 (`model_type = "llama4"` / `"llama4_text"`).
    Llama4,
    /// DeepSeek V3/R1 (`model_type = "deepseek_v3"`).
    DeepSeek,
    /// GPT-OSS (`model_type = "gpt_oss"`).
    GptOss,
    /// Gemma 4 (`model_type = "gemma4"` / `"gemma4_text"`). Text-only dense
    /// path, including E2B/E4B per-layer-input gating and KV sharing. MoE /
    /// multimodal towers remain unsupported here.
    Gemma4,
}

impl NativeArch {
    pub fn supports_turboquant(self) -> bool {
        // qwen3_native owns the most-tested TurboQuant integration (incl. the
        // hot/cold split). llama4_native and gpt_oss_native (with per-head
        // attention sinks) both dispatch through TurboQuant's fused kernels;
        // deepseek's MLA layout is structurally different and remains a follow-up.
        matches!(
            self,
            Self::Qwen3 | Self::Qwen3_5 | Self::Llama4 | Self::GptOss
        )
    }

    /// Whether the engine's cache can hold affine-quantized keys and values
    /// (`--kv-quant`). Gemma 4's keeps them in the model's dtype, so asking
    /// it for a quantized cache would run an unquantized one without saying.
    pub fn supports_quantized_kv_cache(self) -> bool {
        !matches!(self, Self::Gemma4)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Qwen3 => "Qwen3",
            Self::Qwen3_5 => "Qwen3.5",
            Self::Llama4 => "Llama4",
            Self::DeepSeek => "DeepSeek",
            Self::GptOss => "GPT-OSS",
            Self::Gemma4 => "Gemma4",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct NativeRuntimeInfo {
    pub arch: NativeArch,
    /// Total decoder layers in the checkpoint (used for `MambaCache` sizing).
    pub num_layers: usize,
    /// Number of layers that maintain attention KV cache entries. For hybrid
    /// GDN architectures (`Qwen3_5`) this excludes linear-attention layers.
    pub num_kv_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub value_head_dim: usize,
    /// Number of full-attention layers in a heterogeneous layout (e.g. Gemma 4).
    /// When less than `num_kv_layers`, the remaining layers use sliding-window
    /// geometry (`num_kv_heads`, `head_dim`, `sliding_window`).
    pub full_attention_layers: usize,
    /// Full-attention KV head count for heterogeneous layouts (defaults to `num_kv_heads`).
    pub global_num_kv_heads: usize,
    /// Full-attention head dim for heterogeneous layouts (defaults to `head_dim`).
    pub global_head_dim: usize,
    /// Sliding window size applied to non-global attention layers, if any.
    pub sliding_window: Option<usize>,
    pub supports_turboquant: bool,
}

impl NativeRuntimeInfo {
    /// Construct a uniform full-attention `NativeRuntimeInfo`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn uniform(
        arch: NativeArch,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        value_head_dim: usize,
        supports_turboquant: bool,
    ) -> Self {
        Self {
            arch,
            num_layers,
            num_kv_layers: num_layers,
            num_kv_heads,
            head_dim,
            value_head_dim,
            full_attention_layers: num_layers,
            global_num_kv_heads: num_kv_heads,
            global_head_dim: head_dim,
            sliding_window: None,
            supports_turboquant,
        }
    }
}

// ============================================================================
// Engine selection
// ============================================================================

/// Which implementation decodes a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Engine {
    /// The architecture's own engine in `pmetal-runtime`.
    Native,
    /// The shared `DynamicModel` that `pmetal serve` runs.
    Shared,
}

/// The engine a checkpoint runs on, and why, for the log.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct EngineChoice {
    pub engine: Engine,
    pub reason: String,
}

/// What a run asks of the engine besides the checkpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineRequest {
    /// A LoRA adapter is merged into the weights.
    pub lora: bool,
    /// Dense weights are quantized to FP8 at load.
    pub fp8: bool,
    /// Routed experts stream from a packed directory on disk.
    pub expert_offload: bool,
    /// A Gemma 4 draft model (an MTP assistant) proposes tokens the target
    /// verifies.
    pub gemma_draft_model: bool,
    /// A donor checkpoint overrides PLE / n-gram weights (`--ple-model`).
    pub ple_model: bool,
    /// SSD/NVMe PLE / n-gram offload mode (`--ple-offload`).
    pub ple_offload: pmetal_runtime::disk_embedding::PleOffloadMode,
    /// Custom MoE router override (`--moe-top-k` / `--moe-norm-rescale`).
    pub moe_routing_override: bool,
    /// Recurrent looped depth execution (`--loop-layers`).
    pub loop_layers: bool,
    /// Prompt Lookup Decoding (`--pld`).
    pub pld: bool,
    /// Thinking token budget processor (`--thinking-budget`).
    pub thinking_budget: bool,
    /// In-situ quantization (`--isq`) mutates the dynamic model graph.
    pub isq_active: bool,
    /// Automatic or explicit layer streaming (`--auto-layers` / `--resident-layers`).
    pub layer_offload: bool,
}

/// Choose the engine for the checkpoint in `model_path`: the architecture's
/// native engine whenever [`detect_arch`] recognises it, and the shared model
/// for any other architecture, when `PMETAL_DISABLE_NATIVE_BRIDGE` is set, or
/// when the run asks for something only the shared model does (a LoRA
/// adapter, FP8 weights, expert offload, a Gemma 4 draft model, ISQ, or layer
/// offloading). The speeds measured on both are in `docs/cli/infer.md`.
pub fn select_engine(model_path: &Path, request: &EngineRequest) -> EngineChoice {
    let shared = |reason: &str| EngineChoice {
        engine: Engine::Shared,
        reason: reason.to_string(),
    };
    // Escape hatch for comparing the native engine against the shared model on
    // the same checkpoint, which is the only way to tell which of the two is
    // wrong when they disagree.
    if std::env::var_os("PMETAL_DISABLE_NATIVE_BRIDGE").is_some() {
        return shared("PMETAL_DISABLE_NATIVE_BRIDGE is set");
    }
    if request.lora {
        return shared("a LoRA adapter is merged into the shared model");
    }
    if request.fp8 {
        return shared("FP8 quantization runs on the shared model");
    }
    if request.expert_offload {
        return shared("expert offload runs on the shared model");
    }
    if request.gemma_draft_model {
        return shared("Gemma 4 draft-model decoding verifies on the shared model");
    }
    if request.moe_routing_override {
        return shared("MoE router override runs on the shared model");
    }
    if request.loop_layers {
        return shared("recurrent looped-depth execution runs on the shared model");
    }
    if request.pld {
        return shared("Prompt Lookup Decoding runs on the shared model");
    }
    if request.thinking_budget {
        return shared("thinking budget processor runs on the shared model");
    }
    if request.isq_active {
        return shared("in-situ quantization (ISQ) runs on the shared model");
    }
    if request.layer_offload {
        return shared("layer offloading runs on the shared model");
    }
    let arch = detect_arch(model_path);
    if (request.ple_model
        || request.ple_offload != pmetal_runtime::disk_embedding::PleOffloadMode::Auto)
        && arch != Some(NativeArch::Gemma4)
    {
        return shared("PLE donor override and offload policy run on the shared model");
    }
    match arch {
        Some(arch) => EngineChoice {
            engine: Engine::Native,
            reason: format!(
                "the {} native engine (pmetal's default for this architecture)",
                arch.label()
            ),
        },
        None => shared("no native engine for this architecture"),
    }
}

// ============================================================================
// Architecture detection
// ============================================================================

/// Detect the native engine architecture from `config.json`.
///
/// Uses the checkpoint's effective `model_type` (via
/// `pmetal_models::dispatcher::config_value` and
/// `ModelArchitecture::resolve_config` when the `models` feature is enabled),
/// preserving wrapper types rather than picking a nested language tower, and
/// stripping bundled `*_mtp` suffixes.
pub fn detect_arch(model_path: &Path) -> Option<NativeArch> {
    let data = std::fs::read_to_string(model_path.join("config.json")).ok()?;
    #[cfg(feature = "models")]
    {
        use pmetal_models::dispatcher::{ModelArchitecture, config_value};
        let v = config_value(&data).ok()?;
        let mt = pmetal_core::model_type::effective_model_type(&v);
        if mt.as_deref() == Some("qwen3dense") {
            return Some(NativeArch::Qwen3);
        }
        let arch = ModelArchitecture::resolve_config(&v).ok()?;
        native_arch_for_model(arch, mt.as_deref(), &v)
    }
    #[cfg(not(feature = "models"))]
    {
        let v: serde_json::Value = serde_json::from_str(&data).ok()?;
        let mt = pmetal_core::model_type::effective_model_type(&v)?;
        if mt == "qwen3dense" {
            return Some(NativeArch::Qwen3);
        }
        let archs = pmetal_core::model_type::config_architectures(&v);
        let spec = pmetal_core::model_type::resolve_architecture(&mt, &archs).ok()??;
        native_arch_for_spec_id(spec.id, Some(&mt), &v)
    }
}

#[cfg(feature = "models")]
fn native_arch_for_model(
    arch: pmetal_models::dispatcher::ModelArchitecture,
    mt: Option<&str>,
    v: &serde_json::Value,
) -> Option<NativeArch> {
    use pmetal_models::dispatcher::ModelArchitecture;
    match arch {
        ModelArchitecture::Qwen3 | ModelArchitecture::Qwen3MoE => {
            if mt.is_some_and(|s| s.contains("_vl")) {
                None
            } else {
                Some(NativeArch::Qwen3)
            }
        }
        ModelArchitecture::Qwen3Next => Some(NativeArch::Qwen3_5),
        ModelArchitecture::Llama4 => Some(NativeArch::Llama4),
        ModelArchitecture::DeepSeek => {
            // deepseek_native supports dense-MLA V3 only (rejects V3.2 sparse indexer).
            if mt == Some("deepseek_v3") && pmetal_core::model_type::index_topk(v).is_none() {
                Some(NativeArch::DeepSeek)
            } else {
                None
            }
        }
        ModelArchitecture::GptOss => Some(NativeArch::GptOss),
        ModelArchitecture::Gemma4 => Some(NativeArch::Gemma4),
        _ => None,
    }
}

#[cfg(not(feature = "models"))]
fn native_arch_for_spec_id(
    spec_id: &str,
    mt: Option<&str>,
    v: &serde_json::Value,
) -> Option<NativeArch> {
    match spec_id {
        "Qwen3" | "Qwen3MoE" => {
            if mt.is_some_and(|s| s.contains("_vl")) {
                None
            } else {
                Some(NativeArch::Qwen3)
            }
        }
        "Qwen3Next" => Some(NativeArch::Qwen3_5),
        "Llama4" => Some(NativeArch::Llama4),
        "DeepSeek" => {
            if mt == Some("deepseek_v3") && pmetal_core::model_type::index_topk(v).is_none() {
                Some(NativeArch::DeepSeek)
            } else {
                None
            }
        }
        "GptOss" => Some(NativeArch::GptOss),
        "Gemma4" => Some(NativeArch::Gemma4),
        _ => None,
    }
}

/// The native engine's view of the checkpoint, or `None` when
/// [`select_engine`] gives it to the shared model. The choice and its reason
/// are logged either way.
pub fn load_native_runtime_info(
    model_path: &Path,
    request: &EngineRequest,
) -> Result<Option<NativeRuntimeInfo>, String> {
    let choice = select_engine(model_path, request);
    tracing::info!(
        engine = ?choice.engine,
        reason = %choice.reason,
        "Engine selected"
    );
    let (Engine::Native, Some(arch)) = (choice.engine, detect_arch(model_path)) else {
        return Ok(None);
    };

    let info = match arch {
        NativeArch::Qwen3 => {
            let config = pmetal_native_models::qwen3_native::load_config(model_path)
                .map_err(|e| e.to_string())?;
            NativeRuntimeInfo::uniform(
                arch,
                config.num_hidden_layers as usize,
                config.get_num_kv_heads() as usize,
                config.get_head_dim() as usize,
                config.get_head_dim() as usize,
                true,
            )
        }
        NativeArch::Qwen3_5 => {
            let config = pmetal_native_models::qwen3_native::load_config(model_path)
                .map_err(|e| e.to_string())?;
            let total_layers = config.num_hidden_layers as usize;
            let attn_layers = (0..total_layers)
                .filter(|&i| !config.is_linear_layer(i))
                .count();
            let kv_heads = config.get_num_kv_heads() as usize;
            let head_dim = config.get_head_dim() as usize;
            NativeRuntimeInfo {
                arch,
                num_layers: total_layers,
                num_kv_layers: attn_layers,
                num_kv_heads: kv_heads,
                head_dim,
                value_head_dim: head_dim,
                full_attention_layers: attn_layers,
                global_num_kv_heads: kv_heads,
                global_head_dim: head_dim,
                sliding_window: None,
                supports_turboquant: true,
            }
        }
        NativeArch::Llama4 => {
            let config = pmetal_native_models::llama4_native::load_config(model_path)
                .map_err(|e| e.to_string())?;
            NativeRuntimeInfo::uniform(
                arch,
                config.text().num_hidden_layers as usize,
                config.num_kv_heads() as usize,
                config.head_dim() as usize,
                config.head_dim() as usize,
                true,
            )
        }
        NativeArch::DeepSeek => {
            let config = pmetal_native_models::deepseek_native::load_config(model_path)
                .map_err(|e| e.to_string())?;
            // MLA caches the compressed latent `[B, 1, T, kv_lora_rank]` and
            // positional key `[B, 1, T, qk_rope_head_dim]`, not expanded MHA K/V.
            NativeRuntimeInfo::uniform(
                arch,
                config.num_hidden_layers as usize,
                1,
                config.kv_lora_rank as usize,
                config.qk_rope_head_dim as usize,
                false,
            )
        }
        NativeArch::GptOss => {
            let config = pmetal_native_models::gpt_oss_native::load_config(model_path)
                .map_err(|e| e.to_string())?;
            NativeRuntimeInfo::uniform(
                arch,
                config.num_hidden_layers as usize,
                config.num_key_value_heads as usize,
                config.head_dim as usize,
                config.head_dim as usize,
                // TurboQuant's Metal kernels support per-head attention sinks.
                arch.supports_turboquant(),
            )
        }
        NativeArch::Gemma4 => {
            let config = pmetal_native_models::gemma4_native::load_config(model_path)
                .map_err(|e| e.to_string())?;
            let total_layers = config.num_hidden_layers as usize;
            let full_layers = (0..total_layers)
                .filter(|&i| config.is_full_attention(i))
                .count();
            let n_kv_full = config
                .num_global_key_value_heads
                .unwrap_or(config.num_key_value_heads) as usize;
            let head_dim_full = config.global_head_dim.unwrap_or(config.head_dim) as usize;
            let n_kv_sliding = config.num_key_value_heads as usize;
            let head_dim_sliding = config.head_dim as usize;
            let window = (config.sliding_window > 0).then_some(config.sliding_window as usize);
            NativeRuntimeInfo {
                arch,
                num_layers: total_layers,
                num_kv_layers: total_layers,
                num_kv_heads: n_kv_sliding,
                head_dim: head_dim_sliding,
                value_head_dim: head_dim_sliding,
                full_attention_layers: full_layers,
                global_num_kv_heads: n_kv_full,
                global_head_dim: head_dim_full,
                sliding_window: window,
                supports_turboquant: false,
            }
        }
    };

    Ok(Some(info))
}

// ============================================================================
// Output type
// ============================================================================

/// Output produced by a native generation run. Fields may be added.
#[non_exhaustive]
pub struct NativeGenerationOutput {
    /// All token IDs: prompt + generated, the token `on_token` stopped the
    /// run on included (a stop token too: the caller takes it off).
    pub token_ids: Vec<u32>,
    /// Number of tokens generated (excludes prompt), counted as `token_ids`
    /// has them.
    pub num_generated: usize,
    /// True when generation stopped because `on_token` returned `false`
    /// (i.e. an EOS or stop token was hit).
    pub stopped_by_token: bool,
    /// True when generation stopped because `max_tokens` was exhausted.
    pub stopped_by_length: bool,
    /// Decode throughput metrics from the bridge generate loop.
    /// `None` when fewer than 20 decode steps were measured.
    pub decode_metrics: Option<pmetal_runtime::decode::DecodeMetrics>,
    /// Time spent loading the model (its config and weights, and a vision
    /// tower's) before the prompt.
    pub load_time: Duration,
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BenchmarkTrialMetrics {
    pub prompt_tps: f64,
    pub generation_tps: f64,
    pub peak_memory_gb: f64,
}

impl BenchmarkTrialMetrics {
    /// Construct a measured benchmark trial summary.
    pub fn new(prompt_tps: f64, generation_tps: f64, peak_memory_gb: f64) -> Self {
        Self {
            prompt_tps,
            generation_tps,
            peak_memory_gb,
        }
    }
}

// ============================================================================
// Top-level dispatch
// ============================================================================

/// Pre-loaded native engine weights retained across turns so callers do not
/// re-read checkpoint safetensors from disk on every generation.
#[allow(clippy::large_enum_variant)]
pub enum LoadedNativeModel {
    Qwen3 {
        config: pmetal_native_models::qwen3_native::Qwen3Config,
        weights: pmetal_native_models::qwen3_native::NativeWeights,
    },
    Llama4 {
        config: pmetal_native_models::llama4_native::Llama4Config,
        weights: pmetal_native_models::llama4_native::NativeWeights,
    },
    DeepSeek {
        config: pmetal_native_models::deepseek_native::DeepSeekConfig,
        weights: pmetal_native_models::deepseek_native::NativeWeights,
    },
    GptOss {
        config: pmetal_native_models::gpt_oss_native::GptOssConfig,
        weights: pmetal_native_models::gpt_oss_native::NativeWeights,
    },
    Gemma4 {
        config: pmetal_native_models::gemma4_native::Gemma4Config,
        weights: pmetal_native_models::gemma4_native::NativeWeights,
    },
}

/// Load native engine weights once for reuse across multiple turns.
pub fn load_native_model(
    model_path: &Path,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    ple_options: pmetal_native_models::gemma4_native::Gemma4NativeLoadOptions,
) -> Result<(LoadedNativeModel, Duration), String> {
    let arch = detect_arch(model_path)
        .ok_or_else(|| "unsupported architecture for native inference".to_string())?;
    if quant_config.is_some() && !arch.supports_quantized_kv_cache() {
        return Err(format!(
            "Quantized KV cache is not supported for {} native inference",
            arch.label()
        ));
    }
    ensure_native_runtime_metal_available()?;
    let started = Instant::now();
    let loaded = match arch {
        NativeArch::Qwen3 | NativeArch::Qwen3_5 => {
            let config = pmetal_native_models::qwen3_native::load_config(model_path)
                .map_err(|e| e.to_string())?;
            let weights =
                load_qwen3_weights(model_path, &config, quant_config).map_err(|e| e.to_string())?;
            LoadedNativeModel::Qwen3 { config, weights }
        }
        NativeArch::Llama4 => {
            let config = pmetal_native_models::llama4_native::load_config(model_path)
                .map_err(|e| e.to_string())?;
            let weights = pmetal_native_models::llama4_native::load_model(model_path, &config)
                .map_err(|e| e.to_string())?;
            LoadedNativeModel::Llama4 { config, weights }
        }
        NativeArch::DeepSeek => {
            let config = pmetal_native_models::deepseek_native::load_config(model_path)
                .map_err(|e| e.to_string())?;
            let weights = pmetal_native_models::deepseek_native::load_model(model_path, &config)
                .map_err(|e| e.to_string())?;
            LoadedNativeModel::DeepSeek { config, weights }
        }
        NativeArch::GptOss => {
            let config = pmetal_native_models::gpt_oss_native::load_config(model_path)
                .map_err(|e| e.to_string())?;
            let weights = pmetal_native_models::gpt_oss_native::load_model(model_path, &config)
                .map_err(|e| e.to_string())?;
            LoadedNativeModel::GptOss { config, weights }
        }
        NativeArch::Gemma4 => {
            let config = pmetal_native_models::gemma4_native::load_config(model_path)
                .map_err(|e| e.to_string())?;
            let weights = pmetal_native_models::gemma4_native::load_model_with_options(
                model_path,
                &config,
                &ple_options,
            )
            .map_err(|e| e.to_string())?;
            LoadedNativeModel::Gemma4 { config, weights }
        }
    };
    let load_time = started.elapsed();
    tracing::info!(
        elapsed_s = format!("{:.1}", load_time.as_secs_f64()),
        active_mb = format!(
            "{:.0}",
            pmetal_runtime::inline_array::get_active_memory() as f64 / 1e6
        ),
        "Native model weights retained for reuse",
    );
    Ok((loaded, load_time))
}

/// Run inference on previously loaded native weights with a fresh per-turn KV cache.
pub fn run_loaded_native_inference(
    model: &LoadedNativeModel,
    input_ids: &[u32],
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<NativeGenerationOutput, String> {
    match model {
        LoadedNativeModel::Qwen3 { weights, .. } => {
            let mut cache = build_qwen3_cache_with_quant(weights, turboquant, quant_config);
            let (first_tok, sampler) = pmetal_native_models::qwen3_native::try_prefill_first_token(
                weights, &mut cache, input_ids, params,
            )
            .map_err(|e| e.to_string())?;
            finish_with_bridge_generate(
                input_ids,
                first_tok,
                max_tokens,
                Duration::ZERO,
                &mut on_token,
                |cb| {
                    pmetal_native_models::qwen3_native::try_generate(
                        weights,
                        &mut cache,
                        first_tok,
                        max_tokens.saturating_sub(1),
                        sampler,
                        cb,
                    )
                    .map_err(|e| e.to_string())
                },
            )
        }
        LoadedNativeModel::Llama4 { weights, .. } => {
            let mut cache = build_llama4_cache(weights, turboquant, quant_config);
            let (first_tok, sampler) = pmetal_native_models::llama4_native::prefill_first_token(
                weights, &mut cache, input_ids, params,
            );
            finish_with_bridge_generate(
                input_ids,
                first_tok,
                max_tokens,
                Duration::ZERO,
                &mut on_token,
                |cb| {
                    pmetal_native_models::llama4_native::try_generate(
                        weights,
                        &mut cache,
                        first_tok,
                        max_tokens.saturating_sub(1),
                        sampler,
                        cb,
                    )
                    .map_err(|e| e.to_string())
                },
            )
        }
        LoadedNativeModel::DeepSeek { weights, .. } => {
            if turboquant.is_some() {
                return Err("TurboQuant native cache is not yet supported for DeepSeek".to_string());
            }
            let mut cache = pmetal_native_models::deepseek_native::NativeCache::new_with_quant(
                weights,
                quant_config,
            );
            let (first_tok, sampler) = pmetal_native_models::deepseek_native::prefill_first_token(
                weights, &mut cache, input_ids, params,
            );
            finish_with_bridge_generate(
                input_ids,
                first_tok,
                max_tokens,
                Duration::ZERO,
                &mut on_token,
                |cb| {
                    pmetal_native_models::deepseek_native::try_generate(
                        weights,
                        &mut cache,
                        first_tok,
                        max_tokens.saturating_sub(1),
                        sampler,
                        cb,
                    )
                    .map_err(|e| e.to_string())
                },
            )
        }
        LoadedNativeModel::GptOss { weights, .. } => {
            let mut cache = if let Some(tq) = turboquant {
                pmetal_native_models::gpt_oss_native::NativeCache::new_with_turboquant(weights, tq)
            } else {
                pmetal_native_models::gpt_oss_native::NativeCache::new_with_quant(
                    weights,
                    quant_config,
                )
            };
            let (first_tok, sampler) = pmetal_native_models::gpt_oss_native::prefill_first_token(
                weights, &mut cache, input_ids, params,
            );
            finish_with_bridge_generate(
                input_ids,
                first_tok,
                max_tokens,
                Duration::ZERO,
                &mut on_token,
                |cb| {
                    pmetal_native_models::gpt_oss_native::try_generate(
                        weights,
                        &mut cache,
                        first_tok,
                        max_tokens.saturating_sub(1),
                        sampler,
                        cb,
                    )
                    .map_err(|e| e.to_string())
                },
            )
        }
        LoadedNativeModel::Gemma4 { config, weights } => {
            if turboquant.is_some() {
                return Err("TurboQuant native cache is not yet supported for Gemma4".to_string());
            }
            if quant_config.is_some() {
                return Err(
                    "Quantized KV cache is not supported for Gemma4 native inference".to_string(),
                );
            }
            let mut cache = pmetal_native_models::gemma4_native::build_cache(weights, config);
            let (first_tok, sampler) = pmetal_native_models::gemma4_native::prefill_first_token(
                weights, &mut cache, input_ids, params,
            );
            finish_with_bridge_generate(
                input_ids,
                first_tok,
                max_tokens,
                Duration::ZERO,
                &mut on_token,
                |cb| {
                    pmetal_native_models::gemma4_native::try_generate(
                        weights,
                        config,
                        &mut cache,
                        first_tok,
                        max_tokens.saturating_sub(1),
                        sampler,
                        cb,
                    )
                    .map_err(|e| e.to_string())
                },
            )
        }
    }
}

/// Run native inference end-to-end: load → prefill → generate.
///
/// `on_token(id)` is called for every generated token; return `false` to stop
/// early (EOS, stop token, or user cancel).
///
/// Returns `Err` if the architecture is unsupported or if loading fails.
pub fn run_native_inference(
    model_path: &Path,
    input_ids: &[u32],
    max_tokens: usize,
    temperature: f32,
    turboquant: Option<TurboQuantConfig>,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<NativeGenerationOutput, String> {
    run_native_inference_ext(
        model_path,
        input_ids,
        max_tokens,
        pmetal_runtime::decode::SamplingParams::new(temperature),
        turboquant,
        None,
        &mut on_token,
    )
}

/// Extended native inference with optional affine KV cache quantization.
pub fn run_native_inference_ext(
    model_path: &Path,
    input_ids: &[u32],
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    on_token: impl FnMut(u32) -> bool,
) -> Result<NativeGenerationOutput, String> {
    run_native_inference_with_ple(
        model_path,
        input_ids,
        max_tokens,
        params,
        turboquant,
        quant_config,
        pmetal_native_models::gemma4_native::Gemma4NativeLoadOptions::default(),
        on_token,
    )
}

/// Native inference with explicit Gemma 4 PLE donor override and offload options.
#[allow(clippy::too_many_arguments)]
pub fn run_native_inference_with_ple(
    model_path: &Path,
    input_ids: &[u32],
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    ple_options: pmetal_native_models::gemma4_native::Gemma4NativeLoadOptions,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<NativeGenerationOutput, String> {
    let arch = detect_arch(model_path)
        .ok_or_else(|| "unsupported architecture for native inference".to_string())?;

    if turboquant.is_some() && !arch.supports_turboquant() {
        return Err(format!(
            "TurboQuant native cache is not yet supported for {}",
            arch.label()
        ));
    }
    if quant_config.is_some() && !arch.supports_quantized_kv_cache() {
        return Err(format!(
            "Quantized KV cache is not supported for {} native inference",
            arch.label()
        ));
    }

    ensure_native_runtime_metal_available()?;

    match arch {
        NativeArch::Qwen3 | NativeArch::Qwen3_5 => run_qwen3(
            model_path,
            input_ids,
            max_tokens,
            params,
            turboquant,
            quant_config,
            &mut on_token,
            |weights, cache, ids, params| {
                pmetal_native_models::qwen3_native::try_prefill_first_token(
                    weights, cache, ids, params,
                )
                .map_err(|e| e.to_string())
            },
        ),
        NativeArch::Llama4 => run_llama4(
            model_path,
            input_ids,
            max_tokens,
            params,
            turboquant,
            quant_config,
            &mut on_token,
        ),
        NativeArch::DeepSeek => run_deepseek(
            model_path,
            input_ids,
            max_tokens,
            params,
            quant_config,
            &mut on_token,
        ),
        NativeArch::GptOss => run_gpt_oss(
            model_path,
            input_ids,
            max_tokens,
            params,
            turboquant,
            quant_config,
            &mut on_token,
        ),
        NativeArch::Gemma4 => run_gemma4(
            model_path,
            input_ids,
            max_tokens,
            params,
            ple_options,
            &mut on_token,
        ),
    }
}

/// [`run_native_inference_ext`] for a Qwen3.5-family prompt carrying images
/// or videos.
///
/// `input_ids` is the expanded prompt (one token per merged patch); `images`
/// and `videos` are preprocessed, each in prompt order. The vision tower runs
/// first and is dropped before the text weights load; the prompt is then
/// prefilled from the merged embeddings at its 3-D positions and decoded on the
/// ordinary native path, from one past the prompt's largest position.
#[cfg(all(feature = "models", feature = "data"))]
#[allow(clippy::too_many_arguments)]
pub fn run_native_multimodal_inference_ext(
    model_path: &Path,
    input_ids: &[u32],
    images: &[pmetal_data::qwen_vl_processing::ProcessedMedia],
    videos: &[pmetal_data::qwen_vl_processing::ProcessedMedia],
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<NativeGenerationOutput, String> {
    use pmetal_models::architectures::qwen3_5_vision::Qwen3_5Vision;
    use pmetal_native_models::qwen3_native;

    if detect_arch(model_path) != Some(NativeArch::Qwen3_5) {
        return Err("images need a Qwen3.5-family model".into());
    }
    ensure_native_runtime_metal_available()?;
    let started = Instant::now();
    let vision = Qwen3_5Vision::load(model_path).map_err(|e| e.to_string())?;
    let vision_load_time = started.elapsed();
    let encoded = vision
        .encode(input_ids, images, videos)
        .map_err(|e| e.to_string())?;
    let multimodal = vision.config.clone();
    drop(vision);
    pmetal_runtime::inline_array::clear_cache();
    tracing::info!(
        elapsed_s = format!("{:.1}", started.elapsed().as_secs_f64()),
        "Vision tower encoded {} images and {} videos",
        images.len(),
        videos.len()
    );
    let config = qwen3_native::load_config(model_path).map_err(|e| e.to_string())?;
    let tables = config.mrope_tables(&encoded.positions.array());
    let prompt_ids = input_ids.to_vec();
    let output = run_qwen3(
        model_path,
        input_ids,
        max_tokens,
        params,
        turboquant,
        quant_config,
        &mut on_token,
        move |weights, cache, ids, params| {
            // One pass: the merged embeddings and their 3-D positions cover the
            // whole prompt, so it is not split into chunks.
            if ids.is_empty() {
                return Err("prefill needs at least one token".to_string());
            }
            let mut sampler = pmetal_runtime::decode::DecodeSampler::new(params, ids);
            let prompt = pmetal_runtime::decode::prompt_tokens_to_input(ids);
            let text = qwen3_native::embed_tokens(weights, &prompt);
            let embeddings = encoded
                .merge(&text, &prompt_ids, &multimodal)
                .map_err(|e| e.to_string())?;
            let last_logits = qwen3_native::forward_embeddings_last(
                weights,
                &embeddings,
                &tables,
                encoded.positions.next_position,
                cache,
            );
            let token = sampler.sample(&last_logits);
            Ok((token.try_item_u32().map_err(|e| e.to_string())?, sampler))
        },
    )?;
    Ok(NativeGenerationOutput {
        load_time: output.load_time + vision_load_time,
        ..output
    })
}

/// [`run_native_inference_ext`] for a MiniCPM-o 5.5 prompt carrying images.
///
/// Delegates to [`run_native_minicpmo_omni_inference_ext`] with no audio clips
/// and without hidden-state capture.
#[cfg(all(feature = "models", feature = "data"))]
#[allow(clippy::too_many_arguments)]
pub fn run_native_minicpmo_multimodal_inference_ext(
    model_path: &Path,
    input_ids: &[u32],
    images: &[pmetal_data::minicpm_image::MiniCpmProcessedImage],
    special_ids: pmetal_models::architectures::minicpmo_vision::MiniCpmSpecialTokenIds,
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    on_token: impl FnMut(u32) -> bool,
) -> Result<NativeGenerationOutput, String> {
    let (output, _) = run_native_minicpmo_omni_inference_ext(
        model_path,
        input_ids,
        images,
        &[],
        special_ids,
        false,
        max_tokens,
        params,
        turboquant,
        quant_config,
        on_token,
    )?;
    Ok(output)
}

/// [`run_native_inference_ext`] for a MiniCPM-o 5.5 prompt carrying optional
/// images, optional 16 kHz mono audio clips, and optional final hidden-state
/// capture for native TTS + Token2Wav speech synthesis.
///
/// Vision (`vpm.*`, `vit_merger.*`, `resampler.*`) and audio (`apm.*`,
/// `audio_projection_layer.*`) towers are each loaded only when needed and
/// dropped before the native Qwen3.5 LLM weights load to keep peak unified
/// memory low.
#[cfg(all(feature = "models", feature = "data"))]
#[allow(clippy::too_many_arguments)]
pub fn run_native_minicpmo_omni_inference_ext(
    model_path: &Path,
    input_ids: &[u32],
    images: &[pmetal_data::minicpm_image::MiniCpmProcessedImage],
    audio_clips: &[Vec<f32>],
    special_ids: pmetal_models::architectures::minicpmo_vision::MiniCpmSpecialTokenIds,
    capture_hidden: bool,
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<(NativeGenerationOutput, Option<pmetal_runtime::InlineArray>), String> {
    use pmetal_models::architectures::minicpmo_vision::{
        MiniCpmOMultimodalConfig, MiniCpmOVisionModel, compute_canvas_rope_index,
        expand_1d_positions, merge_minicpmo_stream_audio_features, merge_minicpmo_vision_features,
    };
    use pmetal_native_models::qwen3_native;

    if detect_arch(model_path) != Some(NativeArch::Qwen3_5) {
        return Err("MiniCPM-o multimodal inference needs a MiniCPM-o 5.5 checkpoint".into());
    }
    ensure_native_runtime_metal_available()?;

    let mut encoder_load_time = Duration::ZERO;
    let image_bounds = special_ids.image_bounds(input_ids);
    let slice_features = if !images.is_empty() {
        let target_sizes: Vec<[usize; 2]> = images
            .iter()
            .flat_map(|img| img.patches.iter().map(|p| p.target_size))
            .collect();
        if image_bounds.len() != target_sizes.len() {
            return Err(format!(
                "MiniCPM-o image span count ({}) does not match preprocessed slice count ({})",
                image_bounds.len(),
                target_sizes.len()
            ));
        }
        let started = Instant::now();
        let vision = MiniCpmOVisionModel::load(model_path).map_err(|e| e.to_string())?;
        encoder_load_time += started.elapsed();
        let feats = vision.encode_images(images).map_err(|e| e.to_string())?;
        drop(vision);
        pmetal_runtime::inline_array::clear_cache();
        tracing::info!(
            elapsed_s = format!("{:.1}", started.elapsed().as_secs_f64()),
            "MiniCPM-o vision tower encoded {} image(s) ({} slices)",
            images.len(),
            feats.len()
        );
        feats
    } else {
        Vec::new()
    };

    let positions = if !images.is_empty() {
        let target_sizes: Vec<[usize; 2]> = images
            .iter()
            .flat_map(|img| img.patches.iter().map(|p| p.target_size))
            .collect();
        let mm_cfg =
            MiniCpmOMultimodalConfig::from_model_dir(model_path).map_err(|e| e.to_string())?;
        if mm_cfg.uses_mrope_canvas() {
            compute_canvas_rope_index(input_ids, &image_bounds, &target_sizes, special_ids, 0)
        } else {
            expand_1d_positions(input_ids.len(), 0)
        }
    } else {
        expand_1d_positions(input_ids.len(), 0)
    };

    let audio_bounds = special_ids.audio_bounds(input_ids);
    let audio_features: Vec<pmetal_runtime::InlineArray> = if !audio_clips.is_empty() {
        #[cfg(feature = "speech")]
        {
            let started = Instant::now();
            let audio_enc = pmetal_speech::omni::minicpmo::MiniCpmOAudioEncoder::load(model_path)
                .map_err(|e| e.to_string())?;
            encoder_load_time += started.elapsed();
            let mut feats = Vec::with_capacity(audio_clips.len());
            for clip in audio_clips {
                let wav = pmetal_runtime::compat::Array::from_f32_slice(clip, &[clip.len() as i32]);
                let encoded = audio_enc.encode_waveform(&wav).map_err(|e| e.to_string())?;
                let feat_2d = encoded.reshape(&[encoded.dim(1), encoded.dim(2)]);
                feats.push(feat_2d);
            }
            drop(audio_enc);
            pmetal_runtime::inline_array::clear_cache();
            tracing::info!(
                elapsed_s = format!("{:.1}", started.elapsed().as_secs_f64()),
                "MiniCPM-o audio tower encoded {} clip(s)",
                audio_clips.len()
            );
            feats
        }
        #[cfg(not(feature = "speech"))]
        {
            let _ = &audio_bounds;
            return Err(
                "MiniCPM-o audio input requires building pmetal with --features speech".into(),
            );
        }
    } else {
        Vec::new()
    };

    let config = qwen3_native::load_config(model_path).map_err(|e| e.to_string())?;
    let tables = config.mrope_tables(&positions.array());
    let (output, captured_hidden) = run_qwen3_ext(
        model_path,
        input_ids,
        max_tokens,
        params,
        turboquant,
        quant_config,
        capture_hidden,
        &mut on_token,
        move |weights, cache, ids, params| {
            if ids.is_empty() {
                return Err("prefill needs at least one token".to_string());
            }
            let mut sampler = pmetal_runtime::decode::DecodeSampler::new(params, ids);
            let prompt = pmetal_runtime::decode::prompt_tokens_to_input(ids);
            let mut embeddings = qwen3_native::embed_tokens(weights, &prompt);
            if !slice_features.is_empty() {
                embeddings =
                    merge_minicpmo_vision_features(&embeddings, &slice_features, &image_bounds)
                        .map_err(|e| e.to_string())?;
            }
            if !audio_features.is_empty() {
                embeddings = merge_minicpmo_stream_audio_features(
                    &embeddings,
                    &audio_features,
                    &audio_bounds,
                )
                .map_err(|e| e.to_string())?;
            }
            let last_logits = qwen3_native::forward_embeddings_last(
                weights,
                &embeddings,
                &tables,
                positions.next_position,
                cache,
            );
            let token = sampler.sample(&last_logits);
            Ok((token.try_item_u32().map_err(|e| e.to_string())?, sampler))
        },
    )?;
    Ok((
        NativeGenerationOutput {
            load_time: output.load_time + encoder_load_time,
            ..output
        },
        captured_hidden,
    ))
}

// ============================================================================
// Shared helper
// ============================================================================

type BridgeTail = Result<(Vec<u32>, Option<pmetal_runtime::decode::DecodeMetrics>), String>;

fn finish_with_bridge_generate(
    prompt: &[u32],
    first_tok: u32,
    max_tokens: usize,
    load_time: Duration,
    on_token: &mut dyn FnMut(u32) -> bool,
    generate_tail: impl FnOnce(&mut dyn FnMut(u32) -> bool) -> BridgeTail,
) -> Result<NativeGenerationOutput, String> {
    if max_tokens == 0 {
        return Ok(NativeGenerationOutput {
            token_ids: prompt.to_vec(),
            num_generated: 0,
            stopped_by_token: false,
            stopped_by_length: true,
            decode_metrics: None,
            load_time,
        });
    }

    let prompt_len = prompt.len();
    let mut all_tokens = prompt.to_vec();
    all_tokens.push(first_tok);

    if !on_token(first_tok) {
        return Ok(NativeGenerationOutput {
            token_ids: all_tokens,
            num_generated: 1,
            stopped_by_token: true,
            stopped_by_length: false,
            decode_metrics: None,
            load_time,
        });
    }

    let remaining = max_tokens.saturating_sub(1);
    let mut stopped_by_callback = false;
    let mut tracked_on_token = |tok: u32| -> bool {
        let keep_going = on_token(tok);
        if !keep_going {
            stopped_by_callback = true;
        }
        keep_going
    };
    let (generated_tail, decode_metrics) = generate_tail(&mut tracked_on_token)?;
    let stopped_by_token = stopped_by_callback || generated_tail.len() < remaining;
    all_tokens.extend(generated_tail);
    let num_generated = all_tokens.len() - prompt_len;

    Ok(NativeGenerationOutput {
        token_ids: all_tokens,
        num_generated,
        stopped_by_token,
        stopped_by_length: !stopped_by_token && num_generated >= max_tokens,
        decode_metrics,
        load_time,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_bridge_inference<Config, Weights, Cache>(
    model_path: &Path,
    input_ids: &[u32],
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    on_token: &mut dyn FnMut(u32) -> bool,
    load_config: impl Fn(&Path) -> Result<Config, pmetal_runtime::RuntimeError>,
    describe_config: impl Fn(&Config) -> String,
    load_model: impl Fn(&Path, &Config) -> Result<Weights, pmetal_runtime::RuntimeError>,
    build_cache: impl Fn(&Weights, &Config) -> Cache,
    prefill_first_token: impl Fn(
        &Weights,
        &mut Cache,
        &[u32],
        pmetal_runtime::decode::SamplingParams,
    ) -> Result<(u32, pmetal_runtime::decode::DecodeSampler), String>,
    generate: impl Fn(
        &Weights,
        &Config,
        &mut Cache,
        u32,
        usize,
        pmetal_runtime::decode::DecodeSampler,
        &mut dyn FnMut(u32) -> bool,
    ) -> BridgeTail,
) -> Result<NativeGenerationOutput, String> {
    let started = Instant::now();
    let config = load_config(model_path).map_err(|e| e.to_string())?;
    tracing::debug!("{}", describe_config(&config));
    let weights = load_model(model_path, &config).map_err(|e| e.to_string())?;
    let load_time = started.elapsed();
    tracing::info!(
        elapsed_s = format!("{:.1}", load_time.as_secs_f64()),
        active_mb = format!(
            "{:.0}",
            pmetal_runtime::inline_array::get_active_memory() as f64 / 1e6
        ),
        "Model loaded",
    );

    let mut cache = build_cache(&weights, &config);
    let (first_tok, sampler) = prefill_first_token(&weights, &mut cache, input_ids, params)?;

    finish_with_bridge_generate(
        input_ids,
        first_tok,
        max_tokens,
        load_time,
        on_token,
        |on_token| {
            generate(
                &weights,
                &config,
                &mut cache,
                first_tok,
                max_tokens.saturating_sub(1),
                sampler,
                on_token,
            )
        },
    )
}

fn trial_metrics(
    trial: pmetal_runtime::decode::BenchmarkTrial,
    prompt_tokens: usize,
    generation_tokens: usize,
) -> BenchmarkTrialMetrics {
    BenchmarkTrialMetrics {
        prompt_tps: prompt_tokens as f64 / trial.prompt_secs.max(f64::MIN_POSITIVE),
        // Both engines charge the first sampled token to prefill.
        generation_tps: generation_tokens.saturating_sub(1) as f64
            / trial.generation_secs.max(f64::MIN_POSITIVE),
        peak_memory_gb: trial.peak_memory_bytes as f64 / 1e9,
    }
}

/// Check a benchmark's workload: a prompt to process and tokens to generate.
pub(crate) fn check_benchmark_workload(
    prompt_tokens: usize,
    generation_tokens: usize,
) -> Result<(), String> {
    if prompt_tokens == 0 {
        return Err("Inference benchmark requires prompt_tokens > 0".to_string());
    }
    if generation_tokens == 0 {
        return Err("Inference benchmark requires generation_tokens > 0".to_string());
    }
    Ok(())
}

/// One warm-up run of `run_once`, then `num_trials` timed ones; nothing runs
/// when no trial is asked for. Every engine's benchmark goes through here.
pub(crate) fn run_benchmark_trials<E>(
    prompt_tokens: usize,
    generation_tokens: usize,
    num_trials: usize,
    mut run_once: impl FnMut() -> Result<pmetal_runtime::decode::BenchmarkTrial, E>,
) -> Result<Vec<BenchmarkTrialMetrics>, E> {
    if num_trials == 0 {
        return Ok(Vec::new());
    }
    run_once()?;
    (0..num_trials)
        .map(|_| run_once().map(|trial| trial_metrics(trial, prompt_tokens, generation_tokens)))
        .collect()
}

// ============================================================================
// Qwen3 / Qwen3.5
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_qwen3(
    model_path: &Path,
    input_ids: &[u32],
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    on_token: &mut dyn FnMut(u32) -> bool,
    prefill_first_token: impl Fn(
        &pmetal_native_models::qwen3_native::NativeWeights,
        &mut pmetal_native_models::qwen3_native::NativeCache,
        &[u32],
        pmetal_runtime::decode::SamplingParams,
    ) -> Result<(u32, pmetal_runtime::decode::DecodeSampler), String>,
) -> Result<NativeGenerationOutput, String> {
    let (output, _) = run_qwen3_ext(
        model_path,
        input_ids,
        max_tokens,
        params,
        turboquant,
        quant_config,
        false,
        on_token,
        prefill_first_token,
    )?;
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn run_qwen3_ext(
    model_path: &Path,
    input_ids: &[u32],
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    capture_hidden: bool,
    on_token: &mut dyn FnMut(u32) -> bool,
    prefill_first_token: impl Fn(
        &pmetal_native_models::qwen3_native::NativeWeights,
        &mut pmetal_native_models::qwen3_native::NativeCache,
        &[u32],
        pmetal_runtime::decode::SamplingParams,
    ) -> Result<(u32, pmetal_runtime::decode::DecodeSampler), String>,
) -> Result<(NativeGenerationOutput, Option<pmetal_runtime::InlineArray>), String> {
    use pmetal_native_models::qwen3_native;

    let captured = std::cell::RefCell::new(None);
    let output = run_bridge_inference(
        model_path,
        input_ids,
        max_tokens,
        params,
        on_token,
        qwen3_native::load_config,
        |config| {
            format!(
                "Qwen3{}: {} layers, hidden={}{}",
                if config.is_moe() { " MoE" } else { "" },
                config.num_hidden_layers,
                config.hidden_size,
                if config.is_qwen3_dense() {
                    " (Qwen3 dense)"
                } else {
                    ""
                },
            )
        },
        |path, config| load_qwen3_weights(path, config, quant_config),
        |weights, _| build_qwen3_cache_with_quant(weights, turboquant, quant_config),
        prefill_first_token,
        |weights, _config, cache, first_tok, remaining, sampler, on_token| {
            if capture_hidden {
                let (toks, metrics, hidden) = qwen3_native::try_generate_with_hidden(
                    weights, cache, first_tok, remaining, sampler, on_token,
                )
                .map_err(|e| e.to_string())?;
                *captured.borrow_mut() = hidden;
                Ok((toks, metrics))
            } else {
                qwen3_native::try_generate(weights, cache, first_tok, remaining, sampler, on_token)
                    .map_err(|e| e.to_string())
            }
        },
    )?;
    Ok((output, captured.into_inner()))
}

/// The Qwen weights for a cache quantized as `quant_config` asks: the
/// Hadamard preconditioning, the outlier permutation of a mixed-bit preset
/// and the QJL matrix are absorbed into them at load.
fn load_qwen3_weights(
    path: &Path,
    config: &pmetal_native_models::qwen3_native::Qwen3Config,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
) -> Result<pmetal_native_models::qwen3_native::NativeWeights, pmetal_runtime::RuntimeError> {
    use pmetal_native_models::qwen3_native;

    let mut weights = qwen3_native::load_model(path, config)?;
    // Apply Hadamard preconditioning when affine KV cache quantization is enabled.
    // Absorbs random rotation into Q/K/V/O weights for better quantization quality.
    if quant_config.is_some() {
        qwen3_native::apply_kv_preconditioning(&mut weights);
    }
    // Apply outlier channel permutation for mixed-bit presets (TurboQuant v2).
    // This absorbs the permutation into Q/K/V/O projection weights at load time,
    // moving high-magnitude channels to the front of each head with zero runtime cost.
    if let Some(qcfg) = quant_config {
        if let Some(mb) = qcfg.mixed_bit {
            let outlier_fraction = mb.outlier_count as f32 / config.get_head_dim() as f32;
            qwen3_native::apply_outlier_permutation(&mut weights, outlier_fraction);
        }
        // Generate QJL projection matrix when QJL residual correction is enabled.
        // Must be called after apply_kv_preconditioning so S is in the same space as R.
        if qcfg.qjl {
            qwen3_native::apply_qjl_matrix(&mut weights);
        }
    }
    Ok(weights)
}

fn build_qwen3_cache_with_quant(
    weights: &pmetal_native_models::qwen3_native::NativeWeights,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
) -> pmetal_native_models::qwen3_native::NativeCache {
    let mut cache = match turboquant {
        Some(config) => pmetal_native_models::qwen3_native::NativeCache::new_with_turboquant(
            weights,
            Some(config),
        ),
        None => pmetal_native_models::qwen3_native::NativeCache::new_empty(weights),
    };
    // Apply zero-overhead affine quantization config to all KV layers
    if let Some(qcfg) = quant_config {
        for kv in &mut cache.kv_caches {
            kv.quant_config = Some(qcfg);
        }
    }
    cache
}

// ============================================================================
// Gemma 4
// ============================================================================

fn run_gemma4(
    model_path: &Path,
    input_ids: &[u32],
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    ple_options: pmetal_native_models::gemma4_native::Gemma4NativeLoadOptions,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<NativeGenerationOutput, String> {
    use pmetal_native_models::gemma4_native;

    run_bridge_inference(
        model_path,
        input_ids,
        max_tokens,
        params,
        on_token,
        gemma4_native::load_config,
        |config| {
            format!(
                "Gemma4: {} layers, hidden={}, head_dim={}, global_head_dim={:?}",
                config.num_hidden_layers,
                config.hidden_size,
                config.head_dim,
                config.global_head_dim
            )
        },
        move |path, config| gemma4_native::load_model_with_options(path, config, &ple_options),
        gemma4_native::build_cache,
        |weights, cache, ids, params| {
            Ok(gemma4_native::prefill_first_token(
                weights, cache, ids, params,
            ))
        },
        |weights, config, cache, first_tok, remaining, sampler, on_token| {
            gemma4_native::try_generate(
                weights, config, cache, first_tok, remaining, sampler, on_token,
            )
            .map_err(|e| e.to_string())
        },
    )
}

/// Benchmark full prompt + generation throughput with a fixed workload shape:
/// fixed prompt token ids, one warmup, EOS disabled, and repeated
/// generations from a fresh cache. The weights and every trial's cache are
/// built as generation builds them, so `turboquant` and `quant_config` (the
/// affine cache, a mixed-bit preset, QJL) are what is timed.
pub fn benchmark_native(
    model_path: &Path,
    prompt_ids: &[u32],
    generation_tokens: usize,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    num_trials: usize,
) -> Result<Vec<BenchmarkTrialMetrics>, String> {
    use pmetal_native_models::qwen3_native;

    check_benchmark_workload(prompt_ids.len(), generation_tokens)?;
    ensure_native_runtime_metal_available()?;

    let arch = detect_arch(model_path)
        .ok_or_else(|| "unsupported architecture for native inference".to_string())?;
    if turboquant.is_some() && !arch.supports_turboquant() {
        return Err(format!(
            "TurboQuant native cache is not yet supported for {}",
            arch.label()
        ));
    }

    if num_trials == 0 {
        return Ok(Vec::new());
    }

    let trials = match arch {
        NativeArch::Qwen3 | NativeArch::Qwen3_5 => {
            let config = qwen3_native::load_config(model_path).map_err(|e| e.to_string())?;
            let weights =
                load_qwen3_weights(model_path, &config, quant_config).map_err(|e| e.to_string())?;
            run_benchmark_trials(prompt_ids.len(), generation_tokens, num_trials, || {
                Ok(qwen3_native::benchmark_trial(
                    &weights,
                    &mut build_qwen3_cache_with_quant(&weights, turboquant, quant_config),
                    prompt_ids,
                    generation_tokens,
                ))
            })
        }
        NativeArch::Llama4 => {
            use pmetal_native_models::llama4_native;
            let config = llama4_native::load_config(model_path).map_err(|e| e.to_string())?;
            let weights =
                llama4_native::load_model(model_path, &config).map_err(|e| e.to_string())?;
            run_benchmark_trials(prompt_ids.len(), generation_tokens, num_trials, || {
                Ok(llama4_native::benchmark_trial(
                    &weights,
                    &mut build_llama4_cache(&weights, turboquant, quant_config),
                    prompt_ids,
                    generation_tokens,
                ))
            })
        }
        NativeArch::DeepSeek => {
            use pmetal_native_models::deepseek_native;
            let config = deepseek_native::load_config(model_path).map_err(|e| e.to_string())?;
            let weights =
                deepseek_native::load_model(model_path, &config).map_err(|e| e.to_string())?;
            run_benchmark_trials(prompt_ids.len(), generation_tokens, num_trials, || {
                Ok(deepseek_native::benchmark_trial(
                    &weights,
                    &mut deepseek_native::NativeCache::new_with_quant(&weights, quant_config),
                    prompt_ids,
                    generation_tokens,
                ))
            })
        }
        NativeArch::GptOss => {
            use pmetal_native_models::gpt_oss_native;
            let config = gpt_oss_native::load_config(model_path).map_err(|e| e.to_string())?;
            let weights =
                gpt_oss_native::load_model(model_path, &config).map_err(|e| e.to_string())?;
            run_benchmark_trials(prompt_ids.len(), generation_tokens, num_trials, || {
                let mut cache = if let Some(tq) = turboquant {
                    gpt_oss_native::NativeCache::new_with_turboquant(&weights, tq)
                } else {
                    gpt_oss_native::NativeCache::new_with_quant(&weights, quant_config)
                };
                Ok(gpt_oss_native::benchmark_trial(
                    &weights,
                    &mut cache,
                    prompt_ids,
                    generation_tokens,
                ))
            })
        }
        NativeArch::Gemma4 => {
            use pmetal_native_models::gemma4_native;
            let config = gemma4_native::load_config(model_path).map_err(|e| e.to_string())?;
            let weights =
                gemma4_native::load_model(model_path, &config).map_err(|e| e.to_string())?;
            run_benchmark_trials(prompt_ids.len(), generation_tokens, num_trials, || {
                let mut cache = gemma4_native::build_cache(&weights, &config);
                Ok(gemma4_native::benchmark_trial(
                    &weights,
                    &mut cache,
                    prompt_ids,
                    generation_tokens,
                ))
            })
        }
    };

    pmetal_runtime::inline_array::synchronize();
    pmetal_runtime::inline_array::clear_cache();

    trials
}

// ============================================================================
// Llama 4
// ============================================================================

fn run_llama4(
    model_path: &Path,
    input_ids: &[u32],
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<NativeGenerationOutput, String> {
    use pmetal_native_models::llama4_native;

    run_bridge_inference(
        model_path,
        input_ids,
        max_tokens,
        params,
        on_token,
        llama4_native::load_config,
        |config| {
            let tc = config.text();
            format!(
                "Llama4 MoE: {} layers, hidden={}, experts={}/tok={}",
                tc.num_hidden_layers, tc.hidden_size, tc.num_local_experts, tc.num_experts_per_tok
            )
        },
        llama4_native::load_model,
        move |weights, _| build_llama4_cache(weights, turboquant, quant_config),
        |weights, cache, ids, params| {
            Ok(llama4_native::prefill_first_token(
                weights, cache, ids, params,
            ))
        },
        |weights, _config, cache, first_tok, remaining, sampler, on_token| {
            llama4_native::try_generate(weights, cache, first_tok, remaining, sampler, on_token)
                .map_err(|e| e.to_string())
        },
    )
}

fn build_llama4_cache(
    weights: &pmetal_native_models::llama4_native::NativeWeights,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
) -> pmetal_native_models::llama4_native::NativeCache {
    use pmetal_native_models::llama4_native;
    let mut cache = match turboquant {
        Some(cfg) => llama4_native::NativeCache::new_with_turboquant(weights, Some(cfg)),
        None => llama4_native::NativeCache::new_empty(weights),
    };
    if let Some(qcfg) = quant_config {
        for kv in &mut cache.kv_caches {
            kv.quant_config = Some(qcfg);
        }
    }
    cache
}

// ============================================================================
// DeepSeek V3/R1
// ============================================================================

fn run_deepseek(
    model_path: &Path,
    input_ids: &[u32],
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<NativeGenerationOutput, String> {
    use pmetal_native_models::deepseek_native;

    run_bridge_inference(
        model_path,
        input_ids,
        max_tokens,
        params,
        on_token,
        deepseek_native::load_config,
        |config| {
            format!(
                "DeepSeek V3: {} layers, hidden={}, experts={}/tok={}",
                config.num_hidden_layers,
                config.hidden_size,
                config.n_routed_experts.unwrap_or(0),
                config.num_experts_per_tok,
            )
        },
        deepseek_native::load_model,
        move |weights, _| deepseek_native::NativeCache::new_with_quant(weights, quant_config),
        |weights, cache, ids, params| {
            Ok(deepseek_native::prefill_first_token(
                weights, cache, ids, params,
            ))
        },
        |weights, _config, cache, first_tok, remaining, sampler, on_token| {
            deepseek_native::try_generate(weights, cache, first_tok, remaining, sampler, on_token)
                .map_err(|e| e.to_string())
        },
    )
}

// ============================================================================
// GPT-OSS
// ============================================================================

fn run_gpt_oss(
    model_path: &Path,
    input_ids: &[u32],
    max_tokens: usize,
    params: pmetal_runtime::decode::SamplingParams,
    turboquant: Option<TurboQuantConfig>,
    quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<NativeGenerationOutput, String> {
    use pmetal_native_models::gpt_oss_native;

    run_bridge_inference(
        model_path,
        input_ids,
        max_tokens,
        params,
        on_token,
        gpt_oss_native::load_config,
        |config| {
            format!(
                "GPT-OSS: {} layers, hidden={}, experts={}/tok={}",
                config.num_hidden_layers,
                config.hidden_size,
                config.num_local_experts,
                config.experts_per_tok(),
            )
        },
        gpt_oss_native::load_model,
        // TurboQuant or affine quant on full-attention layers only — sliding
        // layers stay in the model dtype.
        move |weights, _| {
            if let Some(tq) = turboquant {
                gpt_oss_native::NativeCache::new_with_turboquant(weights, tq)
            } else {
                gpt_oss_native::NativeCache::new_with_quant(weights, quant_config)
            }
        },
        |weights, cache, ids, params| {
            Ok(gpt_oss_native::prefill_first_token(
                weights, cache, ids, params,
            ))
        },
        |weights, _config, cache, first_tok, remaining, sampler, on_token| {
            gpt_oss_native::try_generate(weights, cache, first_tok, remaining, sampler, on_token)
                .map_err(|e| e.to_string())
        },
    )
}

#[cfg(test)]
mod tests;
