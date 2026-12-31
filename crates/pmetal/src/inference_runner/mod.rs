//! Unified inference pipeline shared by CLI, GUI, and serve.
//!
//! `InferenceRunner` encapsulates the full pre-generation setup (model loading,
//! tokenization, chat template, sampling config, cache creation) so that all
//! consumers get identical behavior from a single code path.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use pmetal_cache::kv_cache::{
    CacheMode, KVCache, KVCacheConfig, MambaCache, TurboQuantConfig, sanitize_cache_mode_for_config,
};
use pmetal_core::jobs::InferSpec;
use pmetal_data::Tokenizer;
use pmetal_data::chat_templates::{ChatTemplateKwargs, ChatTemplateType, Message, ToolDefinition};
use pmetal_data::image_processing::{
    Gemma4ImageBatch, Gemma4ImageProcessor, expand_gemma4_image_placeholders,
};
use pmetal_data::qwen_vl_processing::{ProcessedMedia, QwenVlProcessor};
use pmetal_models::architectures::gemma4_vision::{
    Gemma4MultimodalConfig, Gemma4Vision, merge_gemma4_image_features,
};
use pmetal_models::architectures::inkling2::{
    Inkling2ImageProcessor, Inkling2ProcessedImage, Inkling2VisionModel, expand_image_placeholders,
    merge_inkling2_image_features,
};
use pmetal_models::architectures::qwen3_5_vision::{Qwen3_5MultimodalConfig, Qwen3_5Vision};
use pmetal_models::architectures::{
    Gemma4AssistantForCausalLM, Qwen3NextConfig, Qwen3NextMtpForCausalLM,
    load_gemma4_assistant_from_dir, load_qwen3_next_mtp_from_dir,
};
pub use pmetal_models::cache_policy::{
    CacheModeRequest, CacheModeSelection, CacheModeSource, DefaultContextLength,
    MIN_DEFAULT_CONTEXT, TurboQuantPreset, default_serve_context_len, estimate_weight_bytes,
    explicit_cache_mode_override, log_cache_selection, select_cache_mode_for_model,
    select_cache_mode_with_working_set,
};
use pmetal_models::dispatcher::{DynamicModel, ModelArchitecture};
use pmetal_models::generation::GenerationConfig;
use pmetal_models::{
    Gemma4MtpConfig, GenerationOutput, PldConfig, Qwen3NextMtpConfig, StopReason,
    generate_cached_async_streaming, generate_cached_async_streaming_with,
    generate_gemma4_mtp_streaming, generate_pld_streaming_with,
    generate_qwen3_native_mtp_streaming, generate_qwen3_next_mtp_streaming,
    generate_qwen4_exp_mtp_streaming, validate_gemma4_mtp_pair, validate_qwen3_next_mtp_pair,
};
use pmetal_runtime::compat::{Array, Dtype, Exception, ModuleParameters as _};

#[cfg(feature = "lora")]
use pmetal_lora::{DynamicLoraModel, TrainableModel as _};

/// A video given as a directory of its frames.
#[derive(Clone, Debug)]
pub struct VideoInput {
    /// The directory's image files are the frames, in natural file-name
    /// order ([`pmetal_data::qwen_vl_processing::video_frame_paths`]).
    pub frames_dir: PathBuf,
    /// The frames' rate, used to sample them and time-stamp them in the
    /// prompt; `None` assumes 24 as the reference does.
    pub fps: Option<f64>,
}

/// Configuration for preparing an inference run.
///
/// All sampling fields are `Option` — `None` means "use model's
/// `generation_config.json` default".
#[derive(Clone, Debug)]
pub struct InferenceRunnerConfig {
    // ── Model ────────────────────────────────────────────────────────────
    /// Local path to the model directory (already resolved / downloaded).
    pub model_path: PathBuf,
    /// Optional LoRA adapter path (file or directory).
    pub lora_path: Option<String>,
    /// Optional Gemma 4 MTP assistant checkpoint path.
    pub mtp_assistant_path: Option<PathBuf>,
    /// Optional Qwen MTP checkpoint path; defaults to bundled mtp.* weights in `model_path`.
    pub qwen_mtp_path: Option<PathBuf>,
    /// Enable bundled Qwen3Next/Qwen3.6 MTP weights from the target checkpoint.
    pub qwen_mtp: bool,
    /// Number of Qwen MTP draft tokens to verify per speculative step.
    pub qwen_mtp_draft_tokens: usize,
    /// Plan decoder and expert residency after tokenizing the prompt.
    pub auto_layers: bool,
    /// Number of initial dense decoder layers to keep resident during SSD inference.
    pub resident_layers: Option<usize>,
    /// Optional expert weights directory for SSD-offloaded MoE.
    pub experts_dir: Option<String>,
    /// Optional donor checkpoint path supplying higher-precision PLE / n-gram weights.
    pub ple_model_path: Option<PathBuf>,
    /// Policy for streaming large PLE / n-gram tables from SSD/NVMe.
    pub ple_offload: pmetal_runtime::disk_embedding::PleOffloadMode,
    /// Quantize weights to FP8 E4M3 (~2x memory savings).
    pub fp8: bool,
    /// In-situ quantization requires the dynamic model before cache setup.
    pub isq: pmetal_models::isq::IsqMode,
    /// Optional importance matrix path used for AWQ norm-folding + ISQ.
    pub isq_imatrix: Option<PathBuf>,
    /// Per-request prefetch policy. None retains the loader's default.
    pub expert_prefetch: Option<pmetal_models::expert_prefetch::ExpertPrefetchMode>,

    // ── Prompt ───────────────────────────────────────────────────────────
    /// User prompt text.
    pub prompt: String,
    /// Optional structured chat history for callers like the GUI.
    ///
    /// When present, the shared runner applies the detected chat template to
    /// these messages directly instead of flattening them into ad-hoc text.
    pub chat_messages: Option<Vec<Message>>,
    /// Optional system message.
    pub system_message: Option<String>,
    /// Apply chat template (auto-detected from model).
    pub chat: bool,
    /// Disable thinking mode for models that support it.
    pub no_thinking: bool,
    /// Keyword arguments for the model's chat template, the `**kwargs` of
    /// `apply_chat_template`: `reasoning_effort`, `preserve_thinking`, or
    /// anything else the template reads. `no_thinking` wins over an
    /// `enable_thinking` here, and `reasoning_effort` / `preserve_thinking`
    /// must be controls the template has (see
    /// [`ChatTemplate::check_thinking_controls`](pmetal_data::chat_templates::ChatTemplate::check_thinking_controls)).
    pub chat_template_kwargs: ChatTemplateKwargs,
    /// Optional tool/function definitions for tool-calling models.
    pub tools: Option<Vec<ToolDefinition>>,
    /// Images to show a Qwen3.5-family vision model, in order. In chat mode
    /// each is an image item of the prompt's message, ahead of its text, for
    /// the chat template to place (as `pmetal serve` does with a request's
    /// image parts); without a template its placeholder precedes the text.
    pub images: Vec<PathBuf>,
    /// Videos to show a Qwen3.5-family vision model, in order, after the
    /// images and before the prompt text.
    pub videos: Vec<VideoInput>,
    /// Audio files (WAV, FLAC, MP3, etc.) to show a MiniCPM-o 5.5 model, in order.
    pub audios: Vec<PathBuf>,
    /// Capture the final normalized decoder hidden states aligned 1-to-1 with
    /// spoken tokens (used by MiniCPM-o 5.5 TTS + Token2Wav synthesis).
    pub capture_hidden_states: bool,

    // ── Sampling ─────────────────────────────────────────────────────────
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    /// Output budget. `None`: the model's recommendation, see
    /// [`default_max_tokens`](pmetal_data::inference_config::default_max_tokens),
    /// kept inside the context window.
    pub max_tokens: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<u64>,

    // ── KV Cache ─────────────────────────────────────────────────────────
    /// Quantization bits for KV cache (8=q8_0, 4=q4_0, 0=fp16).
    ///
    /// `None` means auto-select based on the model size, context window, and
    /// the device working-set budget.
    pub kv_quant: Option<u8>,
    /// Override key bits (for asymmetric K/V quantization).
    pub kv_k_bits: Option<u8>,
    /// Override value bits (for asymmetric K/V quantization).
    pub kv_v_bits: Option<u8>,
    /// Quantization group size.
    pub kv_group_size: usize,
    /// Use TurboQuant instead of MLX affine KV quantization.
    pub kv_turboquant: bool,
    /// Mixed-bit TurboQuant preset.
    pub kv_turboquant_preset: Option<TurboQuantPreset>,
    /// TurboQuant v2 affine mixed-bit preset: "q2_5" or "q3_5".
    /// Enables outlier channel permutation + split-bit KV cache (native path only).
    pub kv_quant_preset: Option<String>,
    /// Disable KV cache quantization entirely.
    pub no_kv_quant: bool,
    /// Sampling mode preset (model-family-specific recommended parameters).
    /// `Auto` selects based on thinking flag. Explicit modes override
    /// generation_config.json defaults. CLI param overrides beat mode presets.
    pub mode: pmetal_data::inference_config::SamplingMode,
    /// Enable n-gram repetition loop detection.
    /// When enabled, force-stops generation when the same 8-token pattern
    /// repeats 4 times (32-token window). Useful for small models prone to
    /// infinite loops in thinking mode.
    pub detect_repetition: bool,
    /// Enable QJL residual correction for Q2-Q3 keys (native path only).
    ///
    /// When true and the cache is configured for uniform Q2 or Q3 quantization,
    /// stores 1-bit sign vectors on key quantization residuals and applies an
    /// additive correction to attention scores. Only active for bits <= 3,
    /// uniform (non-mixed-bit) KV cache.
    pub kv_qjl: bool,
    /// Tokens per prefill chunk (smaller uses less peak memory; default 2048).
    pub prefill_step_size: usize,
    /// Additional stop token IDs beyond those discovered from the model/template.
    pub extra_stop_tokens: Vec<u32>,
    /// Optional training-free MoE router override (`--moe-top-k` / `--moe-norm-rescale`).
    pub moe_routing: pmetal_models::moe_routing::MoeRoutingOverride,
    /// Optional recurrent looped-depth spec (`--loop-layers`).
    pub loop_layers: Option<String>,
    /// Optional host RAM cache budget in MiB for offloaded MoE experts.
    pub expert_cache_mb: Option<usize>,
    /// Explicit unified memory ceiling in GiB for adaptive MoE offloading.
    pub target_ram_gb: Option<f64>,
    /// Pin the expert cache arena in physical RAM via `mlock`.
    pub pin_expert_cache: bool,
    /// Eviction policy for the offloaded expert cache (`slru`, `lfu`, or `lru`).
    pub expert_cache_policy: Option<pmetal_models::expert_offload::ExpertCachePolicy>,
    /// Enable n-gram Prompt Lookup Decoding speculative drafting (`--pld`).
    pub pld: bool,
    /// Maximum speculative tokens per step for `--pld`.
    pub pld_draft_tokens: usize,
    /// Dynamically adjust DFlash speculative draft width from acceptance rate.
    pub adaptive_verify: bool,
    /// Optional cap on thinking tokens before steering toward `</think>`.
    pub thinking_budget: Option<usize>,
    /// Skip loading GPU/native model weights (used by external backends like
    /// `--ane`, which load their own weight bundle and only need tokenizer,
    /// chat formatting, and `GenerationConfig` from the runner).
    pub skip_model_load: bool,
}

impl Default for InferenceRunnerConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            lora_path: None,
            mtp_assistant_path: None,
            qwen_mtp_path: None,
            qwen_mtp: false,
            qwen_mtp_draft_tokens: Qwen3NextMtpConfig::default().num_draft_tokens,
            auto_layers: false,
            resident_layers: None,
            experts_dir: None,
            ple_model_path: None,
            ple_offload: pmetal_runtime::disk_embedding::PleOffloadMode::Auto,
            fp8: false,
            isq: Default::default(),
            isq_imatrix: None,
            expert_prefetch: None,
            prompt: String::new(),
            chat_messages: None,
            system_message: None,
            chat: false,
            no_thinking: false,
            chat_template_kwargs: ChatTemplateKwargs::new(),
            tools: None,
            images: Vec::new(),
            videos: Vec::new(),
            audios: Vec::new(),
            capture_hidden_states: false,
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            max_tokens: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            kv_quant: None,
            kv_k_bits: None,
            kv_v_bits: None,
            kv_group_size: 64,
            kv_turboquant: false,
            kv_turboquant_preset: None,
            kv_quant_preset: None,
            no_kv_quant: false,
            kv_qjl: false,
            mode: pmetal_data::inference_config::SamplingMode::Auto,
            detect_repetition: false,
            prefill_step_size: 2048,
            extra_stop_tokens: Vec::new(),
            moe_routing: pmetal_models::moe_routing::MoeRoutingOverride::default(),
            loop_layers: None,
            expert_cache_mb: None,
            target_ram_gb: None,
            pin_expert_cache: false,
            expert_cache_policy: None,
            pld: false,
            pld_draft_tokens: 6,
            adaptive_verify: false,
            thinking_budget: None,
            skip_model_load: false,
        }
    }
}

impl InferenceRunnerConfig {
    /// The runner's configuration for `spec`.
    ///
    /// The one place an `InferSpec` becomes a runner configuration, for the
    /// command line and the Python bindings alike. The spec's own checks
    /// ([`InferSpec::normalize`]) come first; this fails only on what they
    /// cannot see (a malformed chat-template override), so a caller can run
    /// it before fetching anything.
    ///
    /// What is left for the caller: the model paths (`model_path`,
    /// `mtp_assistant_path`, `qwen_mtp_path`), which are resolved on the
    /// caller's own terms (the command line on its async runtime, Python with
    /// the interpreter lock released), and the tool list, a file only the
    /// command line reads.
    pub fn from_spec(spec: &InferSpec) -> Result<Self, String> {
        let chat_template_kwargs = ChatTemplateKwargs::from_controls(
            spec.chat_template_kwargs.as_deref(),
            spec.no_thinking,
            spec.reasoning_effort.as_deref(),
            spec.no_preserve_thinking,
        )
        .map_err(|e| e.to_string())?;
        // `chat_template_kwargs='{"enable_thinking": false}'` is `no_thinking`.
        let no_thinking = spec.no_thinking || chat_template_kwargs.enable_thinking() == Some(false);
        let kv_turboquant_preset = spec
            .kv_turboquant_preset
            .as_deref()
            .map(|name| {
                name.parse::<TurboQuantPreset>()
                    .map_err(|e| format!("kv_turboquant_preset: {e}"))
            })
            .transpose()?;
        let ple_offload = parse_ple_offload(&spec.ple_offload)?;
        let isq = spec
            .isq
            .as_deref()
            .unwrap_or("off")
            .parse::<pmetal_models::isq::IsqMode>()
            .map_err(|err| format!("isq: {err}"))?;
        let isq_imatrix = spec.isq_imatrix.as_deref().map(PathBuf::from);
        if isq_imatrix.is_some() && !isq.is_active() {
            return Err("isq_imatrix requires --isq".into());
        }
        let expert_prefetch = spec
            .expert_prefetch
            .parse()
            .map_err(|err: String| format!("expert_prefetch: {err}"))?;
        if isq.is_active()
            && (spec.fp8
                || spec.auto_layers
                || spec.resident_layers.is_some()
                || spec.lora.is_some())
        {
            return Err(
                "isq cannot be combined with fp8, auto_layers, resident_layers or lora".into(),
            );
        }
        Ok(Self {
            model_path: PathBuf::new(),
            lora_path: spec.lora.clone(),
            mtp_assistant_path: None,
            qwen_mtp_path: None,
            qwen_mtp: spec.mtp,
            qwen_mtp_draft_tokens: spec.mtp_draft_tokens.max(1),
            auto_layers: spec.auto_layers,
            resident_layers: spec.resident_layers,
            experts_dir: spec.experts_dir.clone(),
            ple_model_path: None,
            ple_offload,
            fp8: spec.fp8,
            isq,
            isq_imatrix,
            expert_prefetch: Some(expert_prefetch),
            prompt: spec.prompt.clone(),
            chat_messages: None,
            system_message: spec.system.clone(),
            chat: spec.chat,
            no_thinking,
            chat_template_kwargs,
            tools: None,
            images: spec.image.iter().map(PathBuf::from).collect(),
            videos: spec
                .video
                .iter()
                .map(|dir| VideoInput {
                    frames_dir: dir.into(),
                    fps: spec.video_fps,
                })
                .collect(),
            audios: spec.audio.iter().map(PathBuf::from).collect(),
            capture_hidden_states: false,
            temperature: spec.temperature,
            top_k: spec.top_k,
            top_p: spec.top_p,
            min_p: spec.min_p,
            max_tokens: spec.max_tokens,
            repetition_penalty: spec.repetition_penalty,
            frequency_penalty: spec.frequency_penalty,
            presence_penalty: spec.presence_penalty,
            seed: spec.seed,
            kv_quant: spec.kv_quant,
            kv_k_bits: spec.kv_k_bits,
            kv_v_bits: spec.kv_v_bits,
            kv_group_size: spec.kv_group_size,
            kv_turboquant: spec.kv_turboquant,
            kv_turboquant_preset,
            kv_quant_preset: spec.kv_quant_preset.clone(),
            no_kv_quant: spec.no_kv_quant,
            kv_qjl: spec.kv_qjl,
            mode: spec.mode.parse()?,
            detect_repetition: spec.detect_repetition,
            prefill_step_size: spec.prefill_step_size,
            extra_stop_tokens: spec
                .stop_token
                .iter()
                .map(|s| {
                    s.trim()
                        .parse::<u32>()
                        .map_err(|_| format!("stop_token: `{s}` is not a valid token ID"))
                })
                .collect::<Result<Vec<_>, _>>()?,
            moe_routing: pmetal_models::moe_routing::MoeRoutingOverride {
                top_k: spec.moe_top_k.map(|k| k as i32),
                norm_rescale: spec.moe_norm_rescale,
                residency_bias: spec.residency_bias.unwrap_or(0.0),
            },
            loop_layers: spec.loop_layers.clone(),
            expert_cache_mb: spec.expert_cache_mb,
            target_ram_gb: spec.target_ram_gb,
            pin_expert_cache: spec.pin_expert_cache,
            expert_cache_policy: spec
                .expert_cache_policy
                .as_deref()
                .map(|s| s.parse::<pmetal_models::expert_offload::ExpertCachePolicy>())
                .transpose()?,
            pld: spec.pld,
            pld_draft_tokens: spec.pld_draft_tokens.max(1),
            adaptive_verify: spec.adaptive_verify,
            thinking_budget: spec.thinking_budget,
            skip_model_load: false,
        })
    }
}

/// Parse `--ple-offload` mode (`auto`, `on`, `off`, or `disable`).
pub fn parse_ple_offload(
    value: &str,
) -> Result<pmetal_runtime::disk_embedding::PleOffloadMode, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(pmetal_runtime::disk_embedding::PleOffloadMode::Auto),
        "on" => Ok(pmetal_runtime::disk_embedding::PleOffloadMode::On),
        "off" => Ok(pmetal_runtime::disk_embedding::PleOffloadMode::Off),
        "disable" => Ok(pmetal_runtime::disk_embedding::PleOffloadMode::Disable),
        other => Err(format!(
            "ple_offload: unsupported mode `{other}` (expected auto, on, off, or disable)"
        )),
    }
}

/// Loaded model — standard, LoRA-merged, retained native weights, or external.
#[allow(clippy::large_enum_variant)]
enum LoadedModel {
    Standard(DynamicModel),
    #[cfg(feature = "lora")]
    Lora(DynamicLoraModel),
    /// Pre-loaded native engine weights retained across turns.
    Native(Box<crate::native_inference::LoadedNativeModel>),
    /// Native InlineArray path without retained weights (multimodal or MTP).
    NativeOnly,
    /// Weights intentionally not loaded (e.g. `--ane` runs its own backend).
    External,
}

/// Prepared inference state, ready for token generation.
///
/// Created by [`InferenceRunner::prepare`]. Owns the model, tokenizer,
/// caches, and generation config so callers only need to provide a
/// token callback.
///
/// `tokenizer` is a separate public field to enable split-borrowing:
/// callers can hold `&runner.tokenizer` while calling
/// `runner.state.generate_streaming()`.
pub struct InferenceRunner {
    /// Tokenizer for encoding/decoding. Public for split-borrow access
    /// during streaming (borrow this before calling `generate_streaming`).
    pub tokenizer: Tokenizer,
    /// Generation state. Public for split-borrow access.
    pub state: InferenceGenState,
    /// Changes made to the loaded model by the requested in-situ quantization.
    pub isq_report: Option<pmetal_models::isq::IsqReport>,
    chat_template_type: Option<ChatTemplateType>,
    is_chat: bool,
    thinks: bool,
    /// See [`InferenceRunner::load_time`].
    load_time: Duration,
}

/// Mutable generation state (model, caches, config).
///
/// Separated from [`InferenceRunner`] to enable split-borrowing the tokenizer
/// during streaming generation.
pub struct InferenceGenState {
    model: LoadedModel,
    gen_config: GenerationConfig,
    input_ids: Vec<u32>,
    cache: KVCache,
    mamba_cache: Option<MambaCache>,
    mtp_assistant: Option<Gemma4AssistantForCausalLM>,
    mtp_config: Option<Gemma4MtpConfig>,
    qwen_mtp: Option<Qwen3NextMtpForCausalLM>,
    qwen_mtp_cache: Option<KVCache>,
    qwen_mtp_config: Option<Qwen3NextMtpConfig>,
    native_turboquant: Option<TurboQuantConfig>,
    /// Zero-overhead affine KV cache quantization config for native path
    native_quant_config: Option<pmetal_native_models::qwen3_native::QuantCacheConfig>,
    /// Model directory path — used for native InlineArray weight loading.
    model_path: PathBuf,
    /// Optional donor PLE checkpoint path for native Gemma 4 loading.
    ple_model_path: Option<PathBuf>,
    /// PLE offload policy for native Gemma 4 loading.
    ple_offload: pmetal_runtime::disk_embedding::PleOffloadMode,
    /// Decode throughput metrics from the last native generation run.
    /// `None` on non-native paths or when fewer than 20 steps were measured.
    pub last_decode_metrics: Option<pmetal_runtime::decode::DecodeMetrics>,
    /// Enable n-gram repetition loop detection (opt-in).
    detect_repetition: bool,
    /// Preprocessed images the prompt's image tokens stand for.
    images: Vec<ProcessedMedia>,
    /// Preprocessed videos the prompt's video tokens stand for.
    videos: Vec<ProcessedMedia>,
    /// Preprocessed Inkling 2 images (alongside the processor config).
    inkling_images: Vec<Inkling2ProcessedImage>,
    /// Evaluated before decoder loading to release the vision tower.
    glimmer_features: Option<pmetal_models::architectures::glimmer_vision::GlimmerFeatures>,
    /// Placeholder image token ID for Inkling 2.
    inkling_image_token_id: u32,
    /// Preprocessed Gemma 4 images and the prompt's `image_token_id`.
    gemma4_batch: Option<(Gemma4ImageBatch, u32)>,
    /// Preprocessed MiniCPM-o 5.5 images and their Canvas M-RoPE token IDs.
    minicpm_images: Vec<pmetal_data::minicpm_image::MiniCpmProcessedImage>,
    /// Decoded 16 kHz mono audio clips for MiniCPM-o 5.5.
    minicpm_audios: Vec<Vec<f32>>,
    minicpm_special_ids:
        Option<pmetal_models::architectures::minicpmo_vision::MiniCpmSpecialTokenIds>,
    /// Whether to record per-step normalized hidden states aligned with spoken tokens.
    capture_hidden_states: bool,
    /// Captured hidden states `[N, hidden_size]` from the last generation run.
    captured_hidden_states: Option<Array>,
    /// Optional Prompt Lookup Decoding configuration (`--pld`).
    pld_config: Option<PldConfig>,
    /// Optional reasoning token budget enforcer (`--thinking-budget`).
    thinking_budget: Option<pmetal_models::thinking_budget::ThinkingBudget>,
}

enum RunnerMedia {
    Glimmer(
        Vec<pmetal_data::glimmer_image::GlimmerMedia>,
        pmetal_core::capabilities::GlimmerTokens,
    ),
    Qwen3_5(Qwen3_5MultimodalConfig),
    MiniCpmO(Box<pmetal_data::minicpm_image::MiniCpmImageConfig>),
    Inkling2(Inkling2ImageProcessor),
    Gemma4(Box<Gemma4ImageProcessor>, Box<Gemma4MultimodalConfig>),
}

impl LoadedModel {
    /// An empty recurrent-state cache for the shared model's hybrid layers;
    /// `None` for an attention-only model and for the native engines, which
    /// keep their own.
    fn create_mamba_cache(&self) -> Option<MambaCache> {
        match self {
            Self::Standard(model) => model.create_mamba_cache(),
            #[cfg(feature = "lora")]
            Self::Lora(model) => model.create_mamba_cache(),
            Self::Native(_) | Self::NativeOnly | Self::External => None,
        }
    }
}

impl InferenceGenState {
    /// True when using the native bridge path (model loads inside generate).
    pub fn is_native_only(&self) -> bool {
        matches!(self.model, LoadedModel::Native(_) | LoadedModel::NativeOnly)
    }

    /// Take the hidden states `[N, hidden_size]` captured during the last
    /// generation run (when `capture_hidden_states` was enabled).
    pub fn take_captured_hidden_states(&mut self) -> Option<Array> {
        self.captured_hidden_states.take()
    }

    /// One benchmark run on the shared model, from empty caches, timed as the
    /// native engines' benchmark trials are: greedy and without stop tokens,
    /// so exactly `generation_tokens` come out; the prompt time runs to the
    /// first token (the prefill, its sample, and the next step queued behind
    /// it) and the generation time from there to the last token.
    fn shared_benchmark_trial(
        &mut self,
        prompt_ids: &[u32],
        generation_tokens: usize,
    ) -> Result<pmetal_runtime::decode::BenchmarkTrial, Exception> {
        pmetal_runtime::inline_array::reset_peak_memory();
        let mut kv_cfg = self.cache.config().clone();
        kv_cfg.max_seq_len = kv_capacity(prompt_ids.len(), generation_tokens);
        let mut cache = KVCache::new(kv_cfg);
        let mut mamba_cache = self.model.create_mamba_cache();
        let started = Instant::now();
        let mut first_token_at = None;
        let bench_cfg = GenerationConfig::greedy(generation_tokens)
            .with_prefill_step_size(self.gen_config.prefill_step_size);
        let bench_sampler = bench_cfg.sampler(prompt_ids);
        generate_on_shared_model(
            &mut self.model,
            prompt_ids,
            bench_cfg,
            bench_sampler,
            &mut cache,
            mamba_cache.as_mut(),
            |_| {
                first_token_at.get_or_insert_with(Instant::now);
                true
            },
        )?;
        let finished = Instant::now();
        let first_token_at = first_token_at.unwrap_or(finished);
        let trial = pmetal_runtime::decode::BenchmarkTrial {
            prompt_secs: (first_token_at - started).as_secs_f64(),
            generation_secs: (finished - first_token_at).as_secs_f64(),
            peak_memory_bytes: pmetal_runtime::inline_array::get_peak_memory(),
        };
        pmetal_runtime::inline_array::synchronize();
        pmetal_runtime::inline_array::clear_cache();
        Ok(trial)
    }
}

impl InferenceRunner {
    /// Prepare everything for generation.
    ///
    /// This consolidates the full pre-generation pipeline:
    /// 1. Load tokenizer
    /// 2. Detect + apply chat template
    /// 3. Tokenize prompt
    /// 4. Load sampling defaults + apply overrides
    /// 5. Collect stop tokens
    /// 6. Build GenerationConfig
    /// 7. Load model (DynamicModel or LoRA merge)
    /// 8. Apply FP8 quantization
    /// 9. Enable expert offloading
    /// 10. Create KV cache (with quantization mode)
    /// 11. Create Mamba cache (for hybrid models)
    ///
    /// Everything but the prompt's own preparation is timed as the model's
    /// load ([`load_time`](Self::load_time)).
    pub fn prepare(config: InferenceRunnerConfig) -> Result<Self, Exception> {
        Self::prepare_for_workload(config, None)
    }

    /// A benchmark generates synthetic IDs later. Size its cache and select
    /// its precision for that workload before loading the engine.
    pub fn prepare_benchmark(
        config: InferenceRunnerConfig,
        prompt_tokens: usize,
        generation_tokens: usize,
    ) -> Result<Self, Exception> {
        Self::prepare_for_workload(config, Some((prompt_tokens, generation_tokens)))
    }

    fn prepare_for_workload(
        mut config: InferenceRunnerConfig,
        benchmark: Option<(usize, usize)>,
    ) -> Result<Self, Exception> {
        if let Some((prompt, output)) = benchmark {
            check_benchmark_context(&config.model_path, prompt, output)?;
            config.max_tokens = Some(output);
        }
        let started = Instant::now();
        let images = std::mem::take(&mut config.images);
        let videos = std::mem::take(&mut config.videos);
        let audios = std::mem::take(&mut config.audios);
        let capture_hidden_states = config.capture_hidden_states;
        let has_media = !images.is_empty() || !videos.is_empty() || !audios.is_empty();
        let model_path = &config.model_path;
        if config.qwen_mtp && config.mtp_assistant_path.is_some() {
            return Err(Exception::custom(
                "Use either Gemma 4 --draft-model MTP or Qwen --mtp, not both",
            ));
        }
        if config.qwen_mtp_path.is_some() && !config.qwen_mtp {
            return Err(Exception::custom("--mtp-model requires Qwen --mtp"));
        }
        let mtp_requested = config.mtp_assistant_path.is_some() || config.qwen_mtp;
        if config.pld && mtp_requested {
            return Err(Exception::custom(
                "Use one drafter at a time: --pld, --mtp, or --draft-model",
            ));
        }
        if config.pld && config.lora_path.is_some() {
            return Err(Exception::custom(
                "Prompt Lookup Decoding (--pld) is not supported with LoRA-merged inference",
            ));
        }
        if config.mtp_assistant_path.is_some() && config.lora_path.is_some() {
            return Err(Exception::custom(
                "Gemma 4 MTP is only supported for standard target-model inference, not LoRA-merged inference",
            ));
        }
        if config.lora_path.is_some() && config.experts_dir.is_some() {
            return Err(Exception::custom(
                "LoRA-merged inference does not support --experts-dir; fuse the adapter first or run without expert offload",
            ));
        }
        if (config.kv_turboquant || config.kv_turboquant_preset.is_some())
            && config.kv_quant_preset.is_some()
        {
            return Err(Exception::custom(
                "--kv-turboquant / --kv-turboquant-preset cannot be combined with --kv-quant-preset; choose one KV compression scheme",
            ));
        }

        // 1. Load tokenizer (resolves GGUF tokenizer.ggml.* metadata when the
        //    model is a .gguf without a sibling tokenizer.json)
        let tokenizer = Tokenizer::from_model_path(model_path)
            .map_err(|e| Exception::custom(format!("tokenizer: {e}")))?;

        // 2. Determine chat mode (auto-detect instruction-tuned models)
        let is_instruct = model_looks_instruction_tuned(model_path);
        let use_chat = config.chat || is_instruct || config.tools.is_some();
        let mut template_kwargs = config.chat_template_kwargs.clone();
        template_kwargs
            .check_reserved()
            .map_err(|e| Exception::custom(e.to_string()))?;
        if config.no_thinking || (!is_instruct && use_chat) {
            // Base models don't understand <think> tags.
            template_kwargs.set(ChatTemplateKwargs::ENABLE_THINKING, false);
        }

        // 3. Sampling defaults are loaded after template detection (step 6b)
        //    because mode presets depend on the detected model family.
        let detected_arch = ModelArchitecture::detect(model_path).ok();
        if config.qwen_mtp
            && config.qwen_mtp_path.is_none()
            && matches!(
                detected_arch,
                Some(ModelArchitecture::Qwen4Exp | ModelArchitecture::Qwen3Next)
            )
            && model_path.is_dir()
            && !pmetal_models::architectures::has_qwen3_next_mtp_weights(model_path)?
        {
            return Err(Exception::custom(
                "No bundled Qwen MTP weights found. Supply a compatible --mtp-model checkpoint or omit --mtp.",
            ));
        }
        if config.auto_layers && config.resident_layers.is_some() {
            return Err(Exception::custom(
                "choose either --auto-layers or --resident-layers",
            ));
        }
        let layer_offload = config.auto_layers || config.resident_layers.is_some();
        let engine_request = crate::native_inference::EngineRequest {
            lora: config.lora_path.is_some(),
            fp8: config.fp8,
            expert_offload: config.experts_dir.is_some(),
            gemma_draft_model: config.mtp_assistant_path.is_some(),
            ple_model: config.ple_model_path.is_some(),
            ple_offload: config.ple_offload,
            moe_routing_override: config.moe_routing.is_active(),
            loop_layers: config.loop_layers.is_some(),
            pld: config.pld,
            thinking_budget: config.thinking_budget.is_some(),
            isq_active: config.isq.is_active(),
            layer_offload,
        };
        if layer_offload
            && ((has_media && detected_arch != Some(ModelArchitecture::MuseGlimmer))
                || mtp_requested
                || config.lora_path.is_some()
                || config.fp8
                || config.experts_dir.is_some()
                || config.loop_layers.is_some()
                || config.ple_model_path.is_some()
                || config.moe_routing.is_active())
        {
            return Err(Exception::custom(
                "Automatic or explicit placement requires text inference without adapters, FP8 conversion, MoE routing, PLE donors, looped layers or MTP",
            ));
        }
        if config.isq.is_active() && (config.fp8 || layer_offload || config.lora_path.is_some()) {
            return Err(Exception::custom(
                "isq requires a resident dynamic model without FP8 or LoRA",
            ));
        }
        let native_bridge_info = if config.skip_model_load
            || (has_media
                && matches!(
                    detected_arch,
                    Some(ModelArchitecture::Gemma4 | ModelArchitecture::Qwen4Exp)
                )) {
            None
        } else {
            crate::native_inference::load_native_runtime_info(model_path, &engine_request)
                .map_err(Exception::custom)?
        };
        let native_bridge_candidate = native_bridge_info.is_some();
        let is_minicpmo =
            pmetal_models::architectures::minicpmo_vision::has_minicpmo_vision_tower(model_path)
                || pmetal_models::architectures::minicpmo_vision::has_minicpmo_audio_tower(
                    model_path,
                );
        let multimodal = if !has_media && !capture_hidden_states {
            None
        } else {
            let allow_media_base = !mtp_requested && config.lora_path.is_none() && !config.fp8;
            let allow_non_minicpmo_media = allow_media_base && config.experts_dir.is_none();
            if allow_media_base && is_minicpmo {
                let img_cfg = match pmetal_data::minicpm_image::MiniCpmImageConfig::from_model_dir(
                    model_path,
                ) {
                    Ok(cfg) => cfg,
                    Err(e) if !images.is_empty() || !videos.is_empty() => {
                        return Err(Exception::custom(e.to_string()));
                    }
                    Err(_) => pmetal_data::minicpm_image::MiniCpmImageConfig::default(),
                };
                Some(RunnerMedia::MiniCpmO(Box::new(img_cfg)))
            } else if !has_media {
                None
            } else if !audios.is_empty() {
                return Err(Exception::custom(
                    "audio inputs (--audio) are currently supported for MiniCPM-o 5.5 checkpoints only",
                ));
            } else if allow_non_minicpmo_media
                && (native_bridge_info
                    .is_some_and(|info| info.arch == crate::native_inference::NativeArch::Qwen3_5)
                    || (detected_arch == Some(ModelArchitecture::Qwen4Exp)
                        && pmetal_models::architectures::qwen3_5_vision::has_vision_tower(
                            model_path,
                        )))
            {
                Some(RunnerMedia::Qwen3_5(
                    Qwen3_5MultimodalConfig::from_model_dir(model_path)?,
                ))
            } else if allow_non_minicpmo_media
                && detected_arch == Some(ModelArchitecture::MuseGlimmer)
            {
                use pmetal_data::glimmer_image::{
                    GlimmerFrame, GlimmerMedia, GlimmerVideoProcessor,
                };
                use pmetal_models::architectures::glimmer_vision::GlimmerVision;
                let tokens = GlimmerVision::media_tokens(model_path)?;
                let processor = (!videos.is_empty())
                    .then(|| GlimmerVideoProcessor::for_video(model_path, tokens))
                    .transpose()?;
                let mut items = images
                    .iter()
                    .map(|p| GlimmerMedia::image(GlimmerFrame::File(p.clone())))
                    .collect::<Result<Vec<_>, _>>()?;
                if let Some(processor) = processor {
                    for clip in &videos {
                        let frames =
                            pmetal_data::qwen_vl_processing::video_frame_paths(&clip.frames_dir)
                                .map_err(|e| Exception::custom(e.to_string()))?;
                        items.push(processor.sample(
                            frames.into_iter().map(GlimmerFrame::File).collect(),
                            clip.fps,
                        )?);
                    }
                }
                Some(RunnerMedia::Glimmer(items, tokens))
            } else if allow_non_minicpmo_media && detected_arch == Some(ModelArchitecture::Inkling2)
            {
                if !videos.is_empty() {
                    return Err(Exception::custom(
                        "Inkling 2 supports images (--image), not videos",
                    ));
                }
                let proc = Inkling2ImageProcessor::from_model_dir(model_path)
                    .map_err(Exception::custom)?;
                Some(RunnerMedia::Inkling2(proc))
            } else if allow_non_minicpmo_media
                && detected_arch == Some(ModelArchitecture::Gemma4)
                && let Ok(mm_cfg) = Gemma4MultimodalConfig::from_model_dir(model_path)
            {
                if !videos.is_empty() {
                    return Err(Exception::custom(
                        "Gemma 4 vision supports images (--image), not videos",
                    ));
                }
                let proc = Gemma4ImageProcessor::from_model_dir(model_path)?;
                Some(RunnerMedia::Gemma4(Box::new(proc), Box::new(mm_cfg)))
            } else {
                return Err(Exception::custom(
                    "images and videos require a Qwen3.5 / Qwen4-MoE, Muse Glimmer, Gemma 4 vision, or \
                     Inkling 2 vision model (no LoRA, FP8, expert offload or MTP)",
                ));
            }
        };
        // The media are preprocessed before the prompt is tokenized: a
        // video's placeholder expands to text as well as tokens (each frame's
        // timestamp), so placeholders are expanded in the prompt text.
        let prompt_started = Instant::now();
        let (
            image_media,
            video_media,
            inkling_images,
            gemma4_batch,
            minicpm_images,
            minicpm_audios,
        ) = match &multimodal {
            None | Some(RunnerMedia::Glimmer(..)) => (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                None,
                Vec::new(),
                Vec::new(),
            ),
            Some(RunnerMedia::Qwen3_5(cfg)) => {
                let (imgs, vids) = preprocess_media(model_path, cfg, &images, &videos)?;
                (imgs, vids, Vec::new(), None, Vec::new(), Vec::new())
            }
            Some(RunnerMedia::MiniCpmO(cfg)) => {
                let mut processed = Vec::with_capacity(images.len());
                for path in &images {
                    let item = pmetal_data::minicpm_image::preprocess_minicpm_file(path, cfg, None)
                        .map_err(|e| Exception::custom(e.to_string()))?;
                    processed.push(item);
                }
                // Sample video frames at ~1 fps (capped at 64) with max_slice_nums=1,
                // matching MiniCPM-o's reference video slicing in cap_simplex.py.
                const MAX_MINICPMO_VIDEO_FRAMES: usize = 64;
                for clip in &videos {
                    let frame_paths =
                        pmetal_data::qwen_vl_processing::video_frame_paths(&clip.frames_dir)
                            .map_err(|e| Exception::custom(e.to_string()))?;
                    let fps = clip.fps.unwrap_or(24.0).max(1.0);
                    let stride = fps.round().max(1.0) as usize;
                    let mut sampled = Vec::new();
                    for (idx, frame_path) in frame_paths.iter().enumerate() {
                        if idx % stride == 0 {
                            sampled.push(frame_path);
                            if sampled.len() >= MAX_MINICPMO_VIDEO_FRAMES {
                                break;
                            }
                        }
                    }
                    if sampled.is_empty()
                        && let Some(first) = frame_paths.first()
                    {
                        sampled.push(first);
                    }
                    for frame_path in sampled {
                        let item = pmetal_data::minicpm_image::preprocess_minicpm_file(
                            frame_path,
                            cfg,
                            Some(1),
                        )
                        .map_err(|e| Exception::custom(e.to_string()))?;
                        processed.push(item);
                    }
                }
                let decoded_audios: Vec<Vec<f32>> = if !audios.is_empty() {
                    #[cfg(feature = "speech")]
                    {
                        let mut clips = Vec::with_capacity(audios.len());
                        for path in &audios {
                            let bytes = std::fs::read(path).map_err(|e| {
                                Exception::custom(format!(
                                    "failed to read audio file '{}': {e}",
                                    path.display()
                                ))
                            })?;
                            let clip = pmetal_speech::stt::audio::clip_from_bytes(&bytes, 600.0)
                                .map_err(|e| {
                                    Exception::custom(format!(
                                        "failed to decode audio file '{}': {e}",
                                        path.display()
                                    ))
                                })?;
                            clips.push(clip);
                        }
                        clips
                    }
                    #[cfg(not(feature = "speech"))]
                    {
                        return Err(Exception::custom(
                            "--audio requires building pmetal with --features speech",
                        ));
                    }
                } else {
                    Vec::new()
                };
                (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    None,
                    processed,
                    decoded_audios,
                )
            }
            Some(RunnerMedia::Inkling2(proc)) => {
                let mut processed = Vec::with_capacity(images.len());
                for path in &images {
                    let (w, h, channels, bytes) =
                        pmetal_data::qwen_vl_processing::load_image_pixels(path)
                            .map_err(|e| Exception::custom(e.to_string()))?;
                    let item = proc
                        .process_pixels(w, h, channels, &bytes)
                        .map_err(Exception::custom)?;
                    processed.push(item);
                }
                (
                    Vec::new(),
                    Vec::new(),
                    processed,
                    None,
                    Vec::new(),
                    Vec::new(),
                )
            }
            Some(RunnerMedia::Gemma4(proc, mm_cfg)) => {
                let batch = proc.preprocess_paths(&images)?;
                (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Some((batch, mm_cfg.image_token_id)),
                    Vec::new(),
                    Vec::new(),
                )
            }
        };
        let minicpm_special_ids = match &multimodal {
            Some(RunnerMedia::MiniCpmO(cfg)) => Some(
                pmetal_models::architectures::minicpmo_vision::MiniCpmSpecialTokenIds::from_tokenizer(
                    &tokenizer, cfg,
                )?,
            ),
            _ => None,
        };
        let inkling_image_token_id = match &multimodal {
            Some(RunnerMedia::Inkling2(proc)) => proc.image_token_id,
            _ => 0,
        };
        let mut prompt_time = prompt_started.elapsed();
        let expand_media = |text: String| -> Result<String, Exception> {
            match &multimodal {
                None => Ok(text),
                Some(RunnerMedia::Qwen3_5(cfg)) => {
                    pmetal_data::qwen_vl_processing::expand_placeholders(
                        &text,
                        &image_media,
                        &video_media,
                        cfg.vision.spatial_merge_size,
                    )
                    .map_err(|e| Exception::custom(e.to_string()))
                }
                Some(RunnerMedia::MiniCpmO(cfg)) => {
                    let expanded = if !minicpm_images.is_empty() {
                        pmetal_data::minicpm_image::expand_minicpm_image_placeholders(
                            &text,
                            &minicpm_images,
                            cfg,
                        )
                        .map_err(|e| Exception::custom(e.to_string()))?
                    } else {
                        text
                    };
                    if !minicpm_audios.is_empty() {
                        let counts: Vec<usize> = minicpm_audios
                            .iter()
                            .map(|clip| {
                                pmetal_data::minicpm_image::minicpm_audio_token_count(
                                    clip.len(),
                                    16_000,
                                    10,
                                )
                            })
                            .collect();
                        pmetal_data::minicpm_image::expand_minicpm_audio_placeholders(
                            &expanded, &counts, true, 10,
                        )
                        .map_err(|e| Exception::custom(e.to_string()))
                    } else {
                        Ok(expanded)
                    }
                }
                Some(RunnerMedia::Glimmer(items, _)) => {
                    pmetal_data::glimmer_image::GlimmerMedia::expand(&text, items)
                }
                Some(RunnerMedia::Inkling2(proc)) => {
                    let counts: Vec<usize> = inkling_images.iter().map(|i| i.num_tokens).collect();
                    expand_image_placeholders(&text, &proc.image_token, &counts)
                        .map_err(Exception::custom)
                }
                Some(RunnerMedia::Gemma4(_proc, mm_cfg)) => {
                    let counts = gemma4_batch
                        .as_ref()
                        .map(|(b, _)| b.num_soft_tokens_per_image.as_slice())
                        .unwrap_or(&[]);
                    expand_gemma4_image_placeholders(
                        &text,
                        counts,
                        &mm_cfg.boi_token,
                        &mm_cfg.image_token,
                        &mm_cfg.eoi_token,
                    )
                }
            }
        };

        // 4. Prime the Metal runtime before MLX model construction. The stable
        // benchmark path always initializes Metal first, and doing the same here
        // Prewarm Metal context — but SKIP for native Qwen bridge paths to avoid
        // loading competing Metal pipeline state that degrades MLX performance.
        #[cfg(feature = "metal")]
        {
            if !native_bridge_candidate && !config.skip_model_load {
                if let Err(err) = pmetal_metal::context::MetalContext::global() {
                    tracing::warn!("Metal context prewarm failed: {err}");
                }
            }
        }

        // 5. For the standard path, load the model before prompt tokenization so
        // the interactive inference path follows the same load ordering as the
        // stable benchmark flow. LoRA still tokenizes first because its loader
        // needs the final max_seq_len up front.
        let (mut preloaded_model, mut preloaded_isq_report) = if config.skip_model_load {
            tracing::info!("External backend active (e.g. --ane) — skipping GPU model load");
            (None, None)
        } else if native_bridge_candidate {
            tracing::info!("Bridge-native path detected — skipping shared model load");
            (None, None)
        } else if config.lora_path.is_none()
            && !config.auto_layers
            && !matches!(multimodal, Some(RunnerMedia::Glimmer(..)))
        {
            let (m, report) = load_standard_model_for_inference(model_path, &config)?;
            (Some(m), report)
        } else {
            (None, None)
        };

        // 6. Apply chat template + tokenize
        let prompt_started = Instant::now();
        let (input_ids, template_type, thinks) = if benchmark.is_some() && !has_media {
            // benchmark() supplies synthetic IDs. Rendering an empty conversation
            // here trips templates that require messages[0] (Gemma, Nanbeige).
            (Vec::new(), None, false)
        } else if use_chat {
            let detected = tokenizer.chat_template(model_path, &model_path.to_string_lossy());

            let mut messages = build_chat_messages(
                config.chat_messages.as_ref(),
                config.system_message.as_deref(),
                &config.prompt,
            );

            detected
                .check_thinking_controls(&template_kwargs)
                .map_err(|e| Exception::custom(e.to_string()))?;
            let rendered = if has_media {
                // The media are items of the prompt's message, rendered by
                // the model's own template, as the server renders a
                // request's media parts: the hardcoded fallback formatter
                // would drop them.
                if matches!(multimodal, Some(RunnerMedia::MiniCpmO(..))) {
                    attach_media(
                        &mut messages,
                        &config.prompt,
                        minicpm_images.len(),
                        0,
                        minicpm_audios.len(),
                    );
                } else {
                    attach_media(
                        &mut messages,
                        &config.prompt,
                        images.len(),
                        videos.len(),
                        audios.len(),
                    );
                }
                detected.render_inference_jinja_with_kwargs(
                    &messages,
                    config.tools.as_deref(),
                    &template_kwargs,
                )
            } else {
                detected
                    .apply_inference_with_kwargs(
                        &messages,
                        config.tools.as_deref(),
                        &template_kwargs,
                    )
                    .map(|formatted| formatted.text)
            };
            let formatted = expand_media(rendered.map_err(|e| Exception::custom(e.to_string()))?)?;

            // The template wrote the model's BOS itself; the tokenizer's
            // post-processor would put a second one in front of it.
            let ids = tokenizer
                .encode(&formatted)
                .map_err(|e| Exception::custom(e.to_string()))?;
            (
                ids,
                Some(detected.template_type),
                detected.thinks_with(&template_kwargs),
            )
        } else {
            // Without a template, the images' and then the videos'
            // placeholders precede the text, as the processor takes them.
            let prefix = match &multimodal {
                Some(RunnerMedia::Glimmer(..)) => {
                    "<|patch|>".repeat(images.len()) + &"<|video|>".repeat(videos.len())
                }
                Some(RunnerMedia::MiniCpmO(..)) => format!(
                    "{}{}",
                    "(<image>./</image>)".repeat(minicpm_images.len()),
                    "<audio>./</audio>".repeat(minicpm_audios.len()),
                ),
                Some(RunnerMedia::Inkling2(proc)) => {
                    format!("<|content_image|>{}<|end_message|>", proc.image_token)
                        .repeat(images.len())
                }
                Some(RunnerMedia::Gemma4(_proc, mm_cfg)) => format!(
                    "{}{}{}",
                    mm_cfg.boi_token, mm_cfg.image_token, mm_cfg.eoi_token
                )
                .repeat(images.len()),
                _ => {
                    pmetal_data::qwen_vl_processing::media_placeholders(images.len(), videos.len())
                }
            };
            let prompt = format!("{}{}", prefix, config.prompt);
            let prompt_text = if config.chat_messages.is_some()
                || config
                    .system_message
                    .as_deref()
                    .is_some_and(|system| !system.trim().is_empty())
            {
                build_plain_conversation_prompt(
                    config.chat_messages.as_ref(),
                    config.system_message.as_deref(),
                    &prompt,
                )
            } else {
                prompt
            };
            let ids = encode_plain_prompt(&tokenizer, &expand_media(prompt_text)?)
                .map_err(|e| Exception::custom(e.to_string()))?;
            (ids, None, false)
        };

        prompt_time += prompt_started.elapsed();
        tracing::info!(tokens = input_ids.len(), "Prompt tokenized");

        // 6a. Output budget: the caller's, else the model's recommendation
        //     inside its context window.
        let max_tokens = match config.max_tokens {
            Some(max_tokens) => max_tokens,
            None => {
                let default = pmetal_data::inference_config::default_max_tokens(model_path, thinks);
                let max_tokens = default.for_prompt(
                    input_ids.len(),
                    pmetal_data::inference_config::context_window(model_path),
                );
                tracing::info!(max_tokens, source = %default.source, "Default output budget");
                max_tokens
            }
        };

        // The serial CLI drops the encoder before constructing the decoder.
        let glimmer_features = if let Some(RunnerMedia::Glimmer(items, tokens)) = &multimodal {
            use pmetal_data::glimmer_image::GlimmerMedia;
            use pmetal_models::architectures::glimmer_vision::GlimmerVision;
            check_request_context(model_path, input_ids.len(), max_tokens.max(1), "Glimmer")?;
            let (decoder, features) = if config.auto_layers {
                GlimmerVision::load_serial_with_budget(
                    model_path,
                    dense_layer_budget(config.target_ram_gb)?,
                    kv_capacity(input_ids.len(), max_tokens),
                    &input_ids,
                    items,
                )?
            } else {
                GlimmerMedia::validate_prompt(items, *tokens, &input_ids)?;
                let features = GlimmerVision::load(model_path)?.encode_media(items)?;
                let (decoder, report) = load_standard_model_for_inference(model_path, &config)?;
                preloaded_isq_report = report;
                (decoder, features)
            };
            preloaded_model = Some(decoder);
            Some(features)
        } else {
            None
        };

        // 6b. Load sampling defaults: transformers' defaults → generation_config.json → mode preset
        let defaults =
            pmetal_data::inference_config::load_sampling_defaults(model_path, config.mode, thinks);
        let temperature = config.temperature.unwrap_or(defaults.temperature);
        let top_k = config.top_k.unwrap_or(defaults.top_k);
        let top_p = config.top_p.unwrap_or(defaults.top_p);
        let min_p = config.min_p.unwrap_or(defaults.min_p);
        let repetition_penalty = config
            .repetition_penalty
            .unwrap_or(defaults.repetition_penalty);
        let frequency_penalty = config
            .frequency_penalty
            .unwrap_or(defaults.frequency_penalty);
        let presence_penalty = config.presence_penalty.unwrap_or(defaults.presence_penalty);

        // 7. Collect stop tokens from all sources
        let mut stop_tokens = pmetal_data::inference_config::collect_all_stop_tokens(
            model_path,
            &tokenizer,
            template_type,
        );
        for &tok in &config.extra_stop_tokens {
            if !stop_tokens.contains(&tok) {
                stop_tokens.push(tok);
            }
        }
        if template_kwargs
            .get("use_tts_template")
            .and_then(|v| v.as_bool())
            == Some(true)
            && let Some(tts_eos) = minicpm_special_ids.and_then(|ids| ids.tts_eos_id)
            && !stop_tokens.contains(&tts_eos)
        {
            stop_tokens.push(tts_eos);
        }
        tracing::info!(count = stop_tokens.len(), "Stop tokens collected");

        // 8. Build GenerationConfig
        let gen_config = if temperature < 1e-6 {
            GenerationConfig::greedy(max_tokens)
                .with_stop_tokens(stop_tokens)
                .with_prefill_step_size(config.prefill_step_size)
        } else {
            let mut gc = GenerationConfig::sampling(max_tokens, temperature)
                .with_top_k(top_k)
                .with_top_p(top_p)
                .with_min_p(min_p)
                .with_repetition_penalty(repetition_penalty)
                .with_frequency_penalty(frequency_penalty)
                .with_presence_penalty(presence_penalty)
                .with_stop_tokens(stop_tokens)
                .with_prefill_step_size(config.prefill_step_size);
            if let Some(s) = config.seed {
                gc = gc.with_seed(s);
            }
            gc
        };

        // 9. Load model (standard or LoRA-merged)
        let max_seq_len = kv_capacity(benchmark.map_or(input_ids.len(), |(n, _)| n), max_tokens);

        let mut cache_request = cache_mode_request_from_config(&config);
        if mtp_requested {
            cache_request.no_kv_quant = true;
        }
        let mut isq_report = None;
        let (model, cache, mamba_cache, native_turboquant, native_quant_config) = if config
            .skip_model_load
        {
            let placeholder_cfg = KVCacheConfig::new(1, 1, 1, 1).with_dtype(Dtype::Float16);
            (
                LoadedModel::External,
                build_native_placeholder_cache(&placeholder_cfg),
                None,
                None,
                None,
            )
        } else if let Some(native_info) = native_bridge_info {
            let base_cache_config = native_bridge_base_cache_config(native_info, max_seq_len);
            let cache_selection = select_cache_mode_with_working_set(
                &base_cache_config,
                estimate_weight_bytes(model_path, 0, cache_request.fp8),
                cache_request,
                None,
            );

            if native_cache_mode_supported(native_info, cache_selection.mode) {
                log_cache_selection(&cache_selection, max_seq_len);
                let cache = build_native_placeholder_cache(&base_cache_config);
                let mamba_cache = Some(MambaCache::new(native_info.num_layers));

                // TurboQuant v2 mixed-bit preset overrides the standard cache mode.
                // Outlier count is rounded down to the nearest group_size (64) boundary.
                let mixed_bit_override =
                    mixed_bit_config_from_preset(config.kv_quant_preset.as_deref(), native_info);

                // Extract affine quant config from cache mode (or from mixed-bit preset).
                // QJL is only active for uniform (non-mixed-bit) Q2-Q3.
                let qjl_requested = config.kv_qjl;
                let qcfg = if let Some(mb) = mixed_bit_override {
                    // Mixed-bit path: QJL not supported (different architecture)
                    if qjl_requested {
                        tracing::warn!(
                            "--kv-qjl is not supported with mixed-bit presets; ignoring"
                        );
                    }
                    Some(pmetal_native_models::qwen3_native::QuantCacheConfig {
                        bits: mb.regular_bits,
                        group_size: 64,
                        mixed_bit: Some(mb),
                        qjl: false,
                    })
                } else {
                    match cache_selection.mode {
                        CacheMode::Quantized { bits, group_size } => {
                            let qjl_active = qjl_requested && bits <= 3;
                            if qjl_requested && bits > 3 {
                                tracing::warn!(
                                    bits,
                                    "--kv-qjl is only effective for Q2-Q3; ignoring for Q{bits}"
                                );
                            }
                            Some(pmetal_native_models::qwen3_native::QuantCacheConfig {
                                bits,
                                group_size: group_size as i32,
                                mixed_bit: None,
                                qjl: qjl_active,
                            })
                        }
                        _ => None,
                    }
                };
                let loaded_model = if !has_media
                    && !capture_hidden_states
                    && !mtp_requested
                    && benchmark.is_none()
                {
                    let mut ple_options =
                        pmetal_native_models::gemma4_native::Gemma4NativeLoadOptions::default();
                    ple_options.ple_model_dir = config.ple_model_path.clone();
                    ple_options.ple_offload = config.ple_offload;
                    let (native_weights, _load_time) =
                        crate::native_inference::load_native_model(model_path, qcfg, ple_options)
                            .map_err(Exception::custom)?;
                    LoadedModel::Native(Box::new(native_weights))
                } else {
                    LoadedModel::NativeOnly
                };
                (
                    loaded_model,
                    cache,
                    mamba_cache,
                    turboquant_config_from_mode(native_info, cache_selection.mode),
                    qcfg,
                )
            } else {
                tracing::info!(
                    mode = %cache_selection.mode.describe(),
                    arch = native_info.arch.label(),
                    "Bridge-native path does not support the selected cache mode; using shared model path"
                );
                let (m, fallback_report) = match preloaded_model.take() {
                    Some(model) => (model, preloaded_isq_report.take()),
                    None => load_standard_model_for_inference(model_path, &config)?,
                };
                if let Some(report) = fallback_report {
                    isq_report = Some(report);
                }

                let base_cache_config = m.create_cache(max_seq_len).config().clone();
                tracing::info!(tokens = max_seq_len, "Base KV cache created");
                let cache_selection = select_cache_mode_for_model(
                    &base_cache_config,
                    model_path,
                    m.num_parameters(),
                    cache_request,
                );
                log_cache_selection(&cache_selection, max_seq_len);

                let cache = build_cache_from_base_config(&base_cache_config, cache_selection.mode);
                let mamba_cache = m.create_mamba_cache();
                if config.kv_quant_preset.is_some() || config.kv_qjl {
                    tracing::warn!(
                        kv_quant_preset = ?config.kv_quant_preset,
                        kv_qjl = config.kv_qjl,
                        "--kv-quant-preset and --kv-qjl are only active on the native inference path; ignoring on shared model fallback"
                    );
                }
                (LoadedModel::Standard(m), cache, mamba_cache, None, None)
            }
        } else if let Some(ref lora_path) = config.lora_path {
            #[cfg(feature = "lora")]
            {
                if config.kv_quant_preset.is_some() || config.kv_qjl {
                    tracing::warn!(
                        kv_quant_preset = ?config.kv_quant_preset,
                        kv_qjl = config.kv_qjl,
                        "--kv-quant-preset and --kv-qjl are not supported with LoRA inference; ignoring"
                    );
                }
                let (lora_model, cache, mamba_cache, cache_selection) =
                    load_model_with_lora(model_path, lora_path, max_seq_len, &config)?;
                log_cache_selection(&cache_selection, max_seq_len);
                (
                    LoadedModel::Lora(lora_model),
                    cache,
                    mamba_cache,
                    None,
                    None,
                )
            }
            #[cfg(not(feature = "lora"))]
            {
                let _ = lora_path;
                return Err(Exception::custom(
                    "LoRA adapters require the `lora` feature in this build",
                ));
            }
        } else {
            let mut m = if config.auto_layers && glimmer_features.is_none() {
                let budget = dense_layer_budget(config.target_ram_gb)?;
                DynamicModel::load_auto_resident(
                    model_path,
                    budget,
                    max_seq_len,
                    1,
                    pmetal_models::offload_plan::AutoResidencyOptions {
                        reserve_glimmer_vision: false,
                        ple_offload: config.ple_offload,
                        expert_cache_bytes: config
                            .expert_cache_mb
                            .map(|mb| mb.saturating_mul(1 << 20)),
                        pin_memory: config.pin_expert_cache,
                        policy: config.expert_cache_policy,
                        prefetch: config.expert_prefetch,
                    },
                )?
            } else {
                preloaded_model
                    .take()
                    .ok_or_else(|| Exception::custom("missing preloaded model"))?
            };
            if let Some(report) = preloaded_isq_report.take() {
                if report.requested_mode.is_active() {
                    tracing::info!(?report, "Applied streaming in-situ quantization");
                    isq_report = Some(report);
                }
            } else if config.isq.is_active() {
                let report = if let Some(ref im_path) = config.isq_imatrix {
                    let im = pmetal_gguf::imatrix::IMatrix::load(im_path).map_err(|e| {
                        Exception::custom(format!("imatrix {}: {e}", im_path.display()))
                    })?;
                    let (report, fold_report) = pmetal_models::isq::apply_isq_with_awq(
                        &mut m,
                        config.isq,
                        None,
                        Some(&im),
                        None,
                        None,
                    )?;
                    tracing::info!(
                        ?report,
                        ?fold_report,
                        "Applied AWQ-folded in-situ quantization"
                    );
                    report
                } else {
                    let report = pmetal_models::isq::apply_isq(&mut m, config.isq, None)?;
                    tracing::info!(?report, "Applied in-situ quantization");
                    report
                };
                isq_report = Some(report);
            }
            if config.kv_quant_preset.is_some() || config.kv_qjl {
                tracing::warn!(
                    kv_quant_preset = ?config.kv_quant_preset,
                    kv_qjl = config.kv_qjl,
                    "--kv-quant-preset and --kv-qjl are only supported on native inference architectures; ignoring"
                );
            }

            // The external assistant may require a larger local window than
            // the target. This runner loads the assistant after cache creation.
            let base_cache_config = if config.mtp_assistant_path.is_some() {
                m.decode_cache_config(max_seq_len)
                    .with_layer_windows(|_| None)
            } else {
                m.decode_cache_config(max_seq_len)
            };
            tracing::info!(tokens = max_seq_len, "Base KV cache created");
            let cache_selection = select_cache_mode_for_model(
                &base_cache_config,
                model_path,
                m.num_parameters(),
                cache_request,
            );
            log_cache_selection(&cache_selection, max_seq_len);

            let cache = build_cache_from_base_config(&base_cache_config, cache_selection.mode);
            let mamba_cache = m.create_mamba_cache();
            (LoadedModel::Standard(m), cache, mamba_cache, None, None)
        };

        let (mtp_assistant, mtp_config) =
            if let Some(ref assistant_path) = config.mtp_assistant_path {
                match &model {
                    LoadedModel::Standard(DynamicModel::Gemma4(target)) => {
                        let (assistant, assistant_gen_config) =
                            load_gemma4_assistant_from_dir(assistant_path)?;
                        validate_gemma4_mtp_pair(target, &assistant)?;
                        tracing::info!(
                            assistant = %assistant_path.display(),
                            num_assistant_tokens = assistant_gen_config.num_assistant_tokens,
                            "Gemma 4 MTP assistant loaded"
                        );
                        (
                            Some(assistant),
                            Some(Gemma4MtpConfig {
                                num_assistant_tokens: assistant_gen_config.num_assistant_tokens,
                            }),
                        )
                    }
                    LoadedModel::Standard(other) => {
                        return Err(Exception::custom(format!(
                            "Gemma 4 MTP requires a Gemma 4 target model; got {:?}",
                            other.architecture()
                        )));
                    }
                    #[cfg(feature = "lora")]
                    LoadedModel::Lora(_) => {
                        return Err(Exception::custom(
                            "Gemma 4 MTP is not supported with LoRA-merged inference",
                        ));
                    }
                    LoadedModel::Native(_) | LoadedModel::NativeOnly | LoadedModel::External => {
                        return Err(Exception::custom(
                            "Gemma 4 MTP requires the standard shared model path",
                        ));
                    }
                }
            } else {
                (None, None)
            };

        let (qwen_mtp, qwen_mtp_cache, qwen_mtp_config) = if config.qwen_mtp {
            let qwen_mtp_path = config.qwen_mtp_path.as_deref().unwrap_or(model_path);
            match &model {
                LoadedModel::Standard(DynamicModel::Qwen3Next(target)) => {
                    let mut mtp = load_qwen3_next_mtp_from_dir(qwen_mtp_path, &target.config)?;
                    validate_qwen3_next_mtp_pair(&target.config, &mtp)?;
                    if config.fp8 {
                        tracing::info!("Quantizing Qwen MTP weights to FP8 E4M3");
                        mtp.quantize_fp8_weights()?;
                    }
                    let mtp_cache = mtp.create_cache(max_seq_len);
                    let mtp_config = Qwen3NextMtpConfig {
                        num_draft_tokens: config.qwen_mtp_draft_tokens.max(1),
                    };
                    tracing::info!(
                        checkpoint = %qwen_mtp_path.display(),
                        draft_tokens = mtp_config.num_draft_tokens,
                        predictor_layers = mtp.config.mtp_num_hidden_layers(),
                        "Qwen MTP loaded"
                    );
                    (Some(mtp), Some(mtp_cache), Some(mtp_config))
                }
                LoadedModel::Standard(DynamicModel::Qwen4Exp(target)) => {
                    let target_view = target.config.qwen3_next_view();
                    let mut mtp = load_qwen3_next_mtp_from_dir(qwen_mtp_path, &target_view)?;
                    validate_qwen3_next_mtp_pair(&target_view, &mtp)?;
                    if config.fp8 {
                        tracing::info!("Quantizing Qwen4Exp MTP weights to FP8 E4M3");
                        mtp.quantize_fp8_weights()?;
                    }
                    let mtp_cache = mtp.create_cache(max_seq_len);
                    let mtp_config = Qwen3NextMtpConfig {
                        num_draft_tokens: config.qwen_mtp_draft_tokens.max(1),
                    };
                    tracing::info!(
                        checkpoint = %qwen_mtp_path.display(),
                        draft_tokens = mtp_config.num_draft_tokens,
                        predictor_layers = mtp.config.mtp_num_hidden_layers(),
                        "Qwen4Exp MTP loaded"
                    );
                    (Some(mtp), Some(mtp_cache), Some(mtp_config))
                }
                LoadedModel::Standard(other) => {
                    return Err(Exception::custom(format!(
                        "Qwen MTP requires a Qwen3Next/Qwen3.6/Qwen4Exp target model; got {:?}",
                        other.architecture()
                    )));
                }
                // An adapted model wraps the same `DynamicModel` the standard
                // arm above matches on, so the target is reached through it
                // rather than through a LoRA-specific variant.
                #[cfg(feature = "lora")]
                LoadedModel::Lora(lora) => match lora.model() {
                    DynamicModel::Qwen3Next(target) => {
                        let mut mtp = load_qwen3_next_mtp_from_dir(qwen_mtp_path, &target.config)?;
                        validate_qwen3_next_mtp_pair(&target.config, &mtp)?;
                        if config.fp8 {
                            tracing::info!("Quantizing Qwen MTP weights to FP8 E4M3");
                            mtp.quantize_fp8_weights()?;
                        }
                        let mtp_cache = mtp.create_cache(max_seq_len);
                        let mtp_config = Qwen3NextMtpConfig {
                            num_draft_tokens: config.qwen_mtp_draft_tokens.max(1),
                        };
                        tracing::info!(
                            checkpoint = %qwen_mtp_path.display(),
                            draft_tokens = mtp_config.num_draft_tokens,
                            predictor_layers = mtp.config.mtp_num_hidden_layers(),
                            "Qwen MTP loaded for LoRA-merged target"
                        );
                        (Some(mtp), Some(mtp_cache), Some(mtp_config))
                    }
                    DynamicModel::Qwen4Exp(target) => {
                        let target_view = target.config.qwen3_next_view();
                        let mut mtp = load_qwen3_next_mtp_from_dir(qwen_mtp_path, &target_view)?;
                        validate_qwen3_next_mtp_pair(&target_view, &mtp)?;
                        if config.fp8 {
                            tracing::info!("Quantizing Qwen4Exp MTP weights to FP8 E4M3");
                            mtp.quantize_fp8_weights()?;
                        }
                        let mtp_cache = mtp.create_cache(max_seq_len);
                        let mtp_config = Qwen3NextMtpConfig {
                            num_draft_tokens: config.qwen_mtp_draft_tokens.max(1),
                        };
                        tracing::info!(
                            checkpoint = %qwen_mtp_path.display(),
                            draft_tokens = mtp_config.num_draft_tokens,
                            predictor_layers = mtp.config.mtp_num_hidden_layers(),
                            "Qwen4Exp MTP loaded for LoRA-merged target"
                        );
                        (Some(mtp), Some(mtp_cache), Some(mtp_config))
                    }
                    other => {
                        return Err(Exception::custom(format!(
                            "Qwen MTP requires a Qwen3Next/Qwen3.6/Qwen4Exp target model; got {:?}",
                            other.architecture()
                        )));
                    }
                },
                LoadedModel::External => {
                    return Err(Exception::custom(
                        "Qwen MTP is not available when model loading is skipped",
                    ));
                }
                LoadedModel::Native(_) | LoadedModel::NativeOnly => {
                    let target_config = load_qwen3_next_config_for_mtp(model_path)?;
                    let mut mtp = load_qwen3_next_mtp_from_dir(qwen_mtp_path, &target_config)?;
                    validate_qwen3_next_mtp_pair(&target_config, &mtp)?;
                    if config.fp8 {
                        tracing::info!("Quantizing Qwen MTP weights to FP8 E4M3");
                        mtp.quantize_fp8_weights()?;
                    }
                    let mtp_cache = mtp.create_cache(max_seq_len);
                    let mtp_config = Qwen3NextMtpConfig {
                        num_draft_tokens: config.qwen_mtp_draft_tokens.max(1),
                    };
                    tracing::info!(
                        checkpoint = %qwen_mtp_path.display(),
                        draft_tokens = mtp_config.num_draft_tokens,
                        predictor_layers = mtp.config.mtp_num_hidden_layers(),
                        "Qwen MTP loaded for native verifier"
                    );
                    (Some(mtp), Some(mtp_cache), Some(mtp_config))
                }
            }
        } else {
            (None, None, None)
        };

        let thinking_budget = config
            .thinking_budget
            .filter(|&budget| budget > 0)
            .map(|budget| {
                pmetal_models::thinking_budget::ThinkingBudget::new(&tokenizer, &input_ids, budget)
            });
        let pld_config = config.pld.then(|| PldConfig {
            max_draft_tokens: config.pld_draft_tokens.max(1),
            ..PldConfig::default()
        });

        Ok(Self {
            tokenizer,
            isq_report,
            state: InferenceGenState {
                model,
                gen_config,
                input_ids,
                cache,
                mamba_cache,
                mtp_assistant,
                mtp_config,
                qwen_mtp,
                qwen_mtp_cache,
                qwen_mtp_config,
                native_turboquant,
                native_quant_config,
                model_path: config.model_path.clone(),
                ple_model_path: config.ple_model_path.clone(),
                ple_offload: config.ple_offload,
                last_decode_metrics: None,
                detect_repetition: config.detect_repetition,
                images: image_media,
                videos: video_media,
                inkling_images,
                inkling_image_token_id,
                glimmer_features,
                gemma4_batch,
                minicpm_images,
                minicpm_audios,
                minicpm_special_ids,
                capture_hidden_states,
                captured_hidden_states: None,
                pld_config,
                thinking_budget,
            },
            chat_template_type: template_type,
            is_chat: use_chat,
            thinks,
            load_time: started.elapsed().saturating_sub(prompt_time),
        })
    }

    /// Time [`prepare`](Self::prepare) spent loading the model: the
    /// tokenizer, the weights the shared model runs from (and an adapter, a
    /// draft model or an MTP head), and the caches. The prompt's own
    /// preparation (rendering, tokenizing, preprocessing its images and
    /// videos) is left out. The native engines load their weights when
    /// generation starts, and report that load in the output's
    /// [`load_time`](GenerationOutput::load_time).
    pub fn load_time(&self) -> Duration {
        self.load_time
    }

    /// Whether chat mode is active.
    pub fn is_chat(&self) -> bool {
        self.is_chat
    }

    /// Whether the prompt asks the model to think before it answers (chat
    /// mode, a thinking template, and thinking on, by flag or by the
    /// template's default).
    pub fn thinks(&self) -> bool {
        self.thinks
    }

    /// The detected chat template type (if chat mode is active).
    pub fn chat_template_type(&self) -> Option<ChatTemplateType> {
        self.chat_template_type
    }

    /// Benchmark the active model with a fixed workload shape:
    /// fixed random prompt ids, one warmup, EOS disabled,
    /// and repeated full prompt+decode runs, on whichever engine runs it.
    pub fn benchmark(
        &mut self,
        prompt_tokens: usize,
        generation_tokens: usize,
        num_trials: usize,
        seed: u64,
    ) -> Result<Vec<crate::native_inference::BenchmarkTrialMetrics>, Exception> {
        let vocab_size = self.tokenizer.vocab_size();
        if vocab_size == 0 {
            return Err(Exception::custom("tokenizer vocabulary is empty"));
        }

        check_benchmark_context(&self.state.model_path, prompt_tokens, generation_tokens)?;
        let prompt_ids = build_benchmark_prompt(prompt_tokens, vocab_size, seed);
        if self.state.is_native_only() {
            return crate::native_inference::benchmark_native(
                &self.state.model_path,
                &prompt_ids,
                generation_tokens,
                self.state.native_turboquant,
                self.state.native_quant_config,
                num_trials,
            )
            .map_err(Exception::custom);
        }
        crate::native_inference::run_benchmark_trials(
            prompt_ids.len(),
            generation_tokens,
            num_trials,
            || {
                self.state
                    .shared_benchmark_trial(&prompt_ids, generation_tokens)
            },
        )
    }
}

impl InferenceGenState {
    /// Stream tokens via callback. Returns generation output.
    ///
    /// `on_token` receives each generated token ID and returns `true` to
    /// continue or `false` to stop (e.g., on cancellation).
    ///
    /// Split from `InferenceRunner` so callers can hold `&runner.tokenizer`
    /// while calling `runner.state.generate_streaming(...)`.
    pub fn generate_streaming<F>(&mut self, on_token: F) -> Result<GenerationOutput, Exception>
    where
        F: FnMut(u32) -> bool,
    {
        // Optional repetition-loop detector (opt-in via --detect-repetition).
        //
        // When enabled, detects n-gram repetition loops (8-token n-gram × 4
        // repeats = 32-token window) and force-stops generation. Useful as a
        // safety net for small models prone to infinite loops.
        let mut detector = self
            .detect_repetition
            .then(|| RepetitionDetector::new(8, 4));
        let mut token_count = 0usize;
        let mut looped = false;
        let mut on_token = on_token;
        let on_token_guarded = |token: u32| -> bool {
            token_count += 1;
            if let Some(ref mut det) = detector {
                if det.push_and_check(token) {
                    tracing::warn!(
                        "Repetition loop detected after {} tokens, stopping",
                        token_count
                    );
                    looped = true;
                    return false;
                }
            }
            on_token(token)
        };
        let mut output = self.generate_guarded(on_token_guarded)?;
        if looped {
            // The guard refuses the token that closes the loop before the
            // caller sees it, and every engine keeps the token its callback
            // stopped on: it comes off, and the reply ends before it.
            output.token_ids.pop();
            output.num_generated -= 1;
            output.stop_reason = StopReason::Repetition;
        }
        Ok(output)
    }

    /// [`Self::generate_streaming`]'s generation, on the engine the model
    /// runs on, with `on_token_guarded` the caller's callback behind the
    /// repetition guard.
    fn generate_guarded<G>(
        &mut self,
        mut on_token_guarded: G,
    ) -> Result<GenerationOutput, Exception>
    where
        G: FnMut(u32) -> bool,
    {
        if let Some(ref mut assistant) = self.mtp_assistant {
            let mtp_config = self.mtp_config.clone().unwrap_or_default();
            let output = match self.model {
                LoadedModel::Standard(DynamicModel::Gemma4(ref mut target)) => {
                    generate_gemma4_mtp_streaming(
                        target,
                        assistant,
                        &self.input_ids,
                        self.gen_config.clone(),
                        &mut self.cache,
                        mtp_config,
                        on_token_guarded,
                    )
                }
                LoadedModel::Standard(ref model) => Err(Exception::custom(format!(
                    "Gemma 4 MTP requires a Gemma 4 target model; got {:?}",
                    model.architecture()
                ))),
                #[cfg(feature = "lora")]
                LoadedModel::Lora(_) => Err(Exception::custom(
                    "Gemma 4 MTP is not supported with LoRA-merged inference",
                )),
                LoadedModel::Native(_) | LoadedModel::NativeOnly | LoadedModel::External => Err(
                    Exception::custom("Gemma 4 MTP requires the standard shared model path"),
                ),
            }?;
            self.last_decode_metrics = output.decode_metrics;
            return Ok(output);
        }

        if let Some(ref mut mtp) = self.qwen_mtp {
            let qwen_mtp_config = self.qwen_mtp_config.clone().unwrap_or_default();
            let mtp_cache = self.qwen_mtp_cache.as_mut().ok_or_else(|| {
                Exception::custom("Qwen MTP internal error: missing MTP KV cache")
            })?;
            let target_mamba_cache = self
                .mamba_cache
                .as_mut()
                .ok_or_else(|| Exception::custom("Qwen MTP requires a target Mamba/GDN cache"))?;
            let output = match self.model {
                LoadedModel::Standard(DynamicModel::Qwen3Next(ref mut target)) => {
                    generate_qwen3_next_mtp_streaming(
                        target,
                        mtp,
                        &self.input_ids,
                        self.gen_config.clone(),
                        &mut self.cache,
                        target_mamba_cache,
                        mtp_cache,
                        qwen_mtp_config,
                        on_token_guarded,
                    )
                }
                LoadedModel::Standard(DynamicModel::Qwen4Exp(ref mut target)) => {
                    generate_qwen4_exp_mtp_streaming(
                        target,
                        mtp,
                        &self.input_ids,
                        self.gen_config.clone(),
                        &mut self.cache,
                        target_mamba_cache,
                        mtp_cache,
                        qwen_mtp_config,
                        on_token_guarded,
                    )
                }
                LoadedModel::Standard(ref model) => Err(Exception::custom(format!(
                    "Qwen MTP requires a Qwen3Next/Qwen3.6/Qwen4Exp target model; got {:?}",
                    model.architecture()
                ))),
                #[cfg(feature = "lora")]
                LoadedModel::Lora(ref mut lora) => match lora.model_mut() {
                    DynamicModel::Qwen3Next(target) => generate_qwen3_next_mtp_streaming(
                        target,
                        mtp,
                        &self.input_ids,
                        self.gen_config.clone(),
                        &mut self.cache,
                        target_mamba_cache,
                        mtp_cache,
                        qwen_mtp_config,
                        on_token_guarded,
                    ),
                    DynamicModel::Qwen4Exp(target) => generate_qwen4_exp_mtp_streaming(
                        target,
                        mtp,
                        &self.input_ids,
                        self.gen_config.clone(),
                        &mut self.cache,
                        target_mamba_cache,
                        mtp_cache,
                        qwen_mtp_config,
                        on_token_guarded,
                    ),
                    other => Err(Exception::custom(format!(
                        "Qwen MTP requires a Qwen3Next/Qwen3.6/Qwen4Exp target model; got {:?}",
                        other.architecture()
                    ))),
                },
                LoadedModel::External => Err(Exception::custom(
                    "Qwen MTP is not available when model loading is skipped",
                )),
                LoadedModel::Native(_) | LoadedModel::NativeOnly => {
                    crate::native_inference::ensure_native_runtime_metal_available()
                        .map_err(Exception::custom)?;
                    generate_qwen3_native_mtp_streaming(
                        &self.model_path,
                        mtp,
                        mtp_cache,
                        &self.input_ids,
                        self.gen_config.clone(),
                        qwen_mtp_config,
                        on_token_guarded,
                    )
                }
            }?;
            self.last_decode_metrics = output.decode_metrics;
            return Ok(output);
        }

        if matches!(self.model, LoadedModel::External) {
            return Err(Exception::custom(
                "generate_streaming cannot run when model loading was skipped (e.g. --ane)",
            ));
        }

        if matches!(self.model, LoadedModel::Native(_) | LoadedModel::NativeOnly) {
            let stop_tokens = self.gen_config.stop_tokens.clone();
            // The native engines sample with the filters and penalties the
            // other paths use.
            let sampling_params = self.gen_config.sampling_params();
            // Whether the callback stopped the run, on a stop token or for
            // the caller, rather than the length.
            let mut stopped = false;
            let on_native_token = |token| {
                let go_on = forward_native_token(&stop_tokens, &mut on_token_guarded, token);
                stopped |= !go_on;
                go_on
            };
            let is_minicpmo_omni = !self.minicpm_images.is_empty()
                || !self.minicpm_audios.is_empty()
                || (self.capture_hidden_states && self.minicpm_special_ids.is_some());
            let mut captured_hidden = None;
            let output = if let LoadedModel::Native(ref native_weights) = self.model
                && self.images.is_empty()
                && self.videos.is_empty()
                && !is_minicpmo_omni
            {
                crate::native_inference::run_loaded_native_inference(
                    native_weights,
                    &self.input_ids,
                    self.gen_config.max_new_tokens,
                    sampling_params,
                    self.native_turboquant,
                    self.native_quant_config,
                    on_native_token,
                )
            } else if self.images.is_empty() && self.videos.is_empty() && !is_minicpmo_omni {
                let mut ple_options =
                    pmetal_native_models::gemma4_native::Gemma4NativeLoadOptions::default();
                ple_options.ple_model_dir = self.ple_model_path.clone();
                ple_options.ple_offload = self.ple_offload;
                crate::native_inference::run_native_inference_with_ple(
                    &self.model_path,
                    &self.input_ids,
                    self.gen_config.max_new_tokens,
                    sampling_params,
                    self.native_turboquant,
                    self.native_quant_config,
                    ple_options,
                    on_native_token,
                )
            } else if is_minicpmo_omni {
                let special_ids = self.minicpm_special_ids.ok_or_else(|| {
                    Exception::custom("MiniCPM-o special token IDs were not initialized")
                })?;
                let (out, hidden) =
                    crate::native_inference::run_native_minicpmo_omni_inference_ext(
                        &self.model_path,
                        &self.input_ids,
                        &self.minicpm_images,
                        &self.minicpm_audios,
                        special_ids,
                        self.capture_hidden_states,
                        self.gen_config.max_new_tokens,
                        sampling_params,
                        self.native_turboquant,
                        self.native_quant_config,
                        on_native_token,
                    )
                    .map_err(Exception::custom)?;
                captured_hidden = hidden;
                Ok(out)
            } else {
                crate::native_inference::run_native_multimodal_inference_ext(
                    &self.model_path,
                    &self.input_ids,
                    &self.images,
                    &self.videos,
                    self.gen_config.max_new_tokens,
                    sampling_params,
                    self.native_turboquant,
                    self.native_quant_config,
                    on_native_token,
                )
            }
            .map_err(Exception::custom)?;
            self.captured_hidden_states = captured_hidden;

            self.last_decode_metrics = output.decode_metrics;
            // A stop token ends the reply without being part of it. The
            // engine keeps the token its callback stopped on, so the one
            // `forward_native_token` refused comes off here: the last token
            // is a stop token only when one ended the run.
            let mut token_ids = output.token_ids;
            let ended_on_stop = output.num_generated > 0
                && token_ids
                    .last()
                    .is_some_and(|token| stop_tokens.contains(token));
            if ended_on_stop {
                token_ids.pop();
            }
            let stop_reason = if ended_on_stop {
                StopReason::StopToken
            } else if stopped {
                StopReason::Interrupted
            } else {
                StopReason::Length
            };
            let mut generated = GenerationOutput::new(
                token_ids,
                output.num_generated - usize::from(ended_on_stop),
                stop_reason,
            );
            generated.decode_metrics = output.decode_metrics;
            generated.load_time = output.load_time;
            return Ok(generated);
        }

        if !self.minicpm_images.is_empty()
            || !self.minicpm_audios.is_empty()
            || (self.capture_hidden_states && self.minicpm_special_ids.is_some())
        {
            let special_ids = self.minicpm_special_ids.ok_or_else(|| {
                Exception::custom("MiniCPM-o special token IDs were not initialized")
            })?;
            let image_bounds = special_ids.image_bounds(&self.input_ids);
            let (slice_features, uses_canvas) = if !self.minicpm_images.is_empty() {
                let vision =
                    pmetal_models::architectures::minicpmo_vision::MiniCpmOVisionModel::load(
                        &self.model_path,
                    )?;
                let feats = vision.encode_images(&self.minicpm_images)?;
                let canvas = vision.config.uses_mrope_canvas();
                drop(vision);
                (feats, canvas)
            } else {
                (Vec::new(), false)
            };
            let target_sizes: Vec<[usize; 2]> = self
                .minicpm_images
                .iter()
                .flat_map(|img| img.patches.iter().map(|p| p.target_size))
                .collect();
            let positions = if !self.minicpm_images.is_empty() && uses_canvas {
                pmetal_models::architectures::minicpmo_vision::compute_canvas_rope_index(
                    &self.input_ids,
                    &image_bounds,
                    &target_sizes,
                    special_ids,
                    0,
                )
            } else {
                pmetal_models::architectures::minicpmo_vision::expand_1d_positions(
                    self.input_ids.len(),
                    0,
                )
            };
            let audio_bounds = special_ids.audio_bounds(&self.input_ids);
            let audio_features: Vec<Array> = if !self.minicpm_audios.is_empty() {
                #[cfg(feature = "speech")]
                {
                    let audio_enc =
                        pmetal_speech::omni::minicpmo::MiniCpmOAudioEncoder::load(&self.model_path)
                            .map_err(|e| Exception::custom(e.to_string()))?;
                    let mut feats = Vec::with_capacity(self.minicpm_audios.len());
                    for clip in &self.minicpm_audios {
                        let wav = Array::from_f32_slice(clip, &[clip.len() as i32]);
                        let encoded = audio_enc
                            .encode_waveform(&wav)
                            .map_err(|e| Exception::custom(e.to_string()))?;
                        feats.push(encoded.reshape(&[encoded.dim(1), encoded.dim(2)]));
                    }
                    drop(audio_enc);
                    feats
                }
                #[cfg(not(feature = "speech"))]
                {
                    let _ = &audio_bounds;
                    return Err(Exception::custom(
                        "MiniCPM-o audio input requires building pmetal with --features speech",
                    ));
                }
            } else {
                Vec::new()
            };
            let ids_i32: Vec<i32> = self.input_ids.iter().map(|&id| id as i32).collect();
            let ids_arr = Array::from_i32_slice_shaped(&ids_i32, &[1, ids_i32.len() as i32]);
            let pos_arr = positions.array();
            let next_pos = positions.next_position;
            let mut gen_config = self.gen_config.clone();
            gen_config.prefill_step_size = self.input_ids.len().max(1);
            let mut mamba_ref = self.mamba_cache.as_mut();
            let LoadedModel::Standard(DynamicModel::Qwen3Next(ref mut qwen3)) = self.model else {
                return Err(Exception::custom(
                    "MiniCPM-o multimodal inputs require a Qwen3Next model",
                ));
            };
            let text_embeds =
                pmetal_runtime::compat::Module::forward(&mut qwen3.model.embed_tokens, &ids_arr)?;
            let mut merged = if !slice_features.is_empty() {
                pmetal_models::architectures::minicpmo_vision::merge_minicpmo_vision_features(
                    &text_embeds,
                    &slice_features,
                    &image_bounds,
                )?
            } else {
                text_embeds
            };
            if !audio_features.is_empty() {
                merged = pmetal_models::architectures::minicpmo_vision::merge_minicpmo_stream_audio_features(
                    &merged,
                    &audio_features,
                    &audio_bounds,
                )?;
            }
            if self.capture_hidden_states {
                let mut sampler = gen_config.sampler(&self.input_ids);
                let stop_tokens = gen_config.stop_tokens.clone();
                let mut all_tokens = self.input_ids.clone();
                let mut hidden_rows: Vec<Array> = Vec::new();
                let (_prefill_h, prefill_logits) = qwen3.forward_embeddings(
                    &merged,
                    &pos_arr,
                    Some(&mut self.cache),
                    mamba_ref.as_deref_mut(),
                )?;
                let last_logits = pmetal_runtime::compat::ops::slice_axis(
                    &prefill_logits,
                    1,
                    prefill_logits.dim(1) - 1,
                    prefill_logits.dim(1),
                )
                .squeeze_axes(&[1]);
                let mut cur_tok = sampler.sample(&last_logits).try_item_u32()?;
                let mut num_generated = 0usize;
                let mut stop_reason = StopReason::Length;
                let mut decode_step = 0i32;
                let max_new = gen_config.max_new_tokens;
                if max_new > 0 {
                    if stop_tokens.contains(&cur_tok) {
                        stop_reason = StopReason::StopToken;
                    } else if !on_token_guarded(cur_tok) {
                        stop_reason = StopReason::Interrupted;
                    } else {
                        all_tokens.push(cur_tok);
                        num_generated += 1;
                        let mut stopped = false;
                        for _ in 1..max_new {
                            let inp = Array::from_i32_slice_shaped(&[cur_tok as i32], &[1, 1]);
                            let at = Array::from_i32_slice(&[next_pos + decode_step]);
                            decode_step += 1;
                            let h = qwen3.model.forward_with_cache_and_capture(
                                &inp,
                                None,
                                Some(&mut self.cache),
                                Some(&at),
                                mamba_ref.as_deref_mut(),
                                None,
                            )?;
                            let logits = qwen3.lm_head_forward(&h)?;
                            let row = h.squeeze_axes(&[1]);
                            let next_tok_arr = sampler.sample(&logits.squeeze_axes(&[1]));
                            row.eval();
                            let next_tok = next_tok_arr.try_item_u32()?;
                            hidden_rows.push(row);
                            if stop_tokens.contains(&next_tok) {
                                stop_reason = StopReason::StopToken;
                                stopped = true;
                                break;
                            }
                            if !on_token_guarded(next_tok) {
                                stop_reason = StopReason::Interrupted;
                                stopped = true;
                                break;
                            }
                            all_tokens.push(next_tok);
                            num_generated += 1;
                            cur_tok = next_tok;
                        }
                        if !stopped {
                            let inp = Array::from_i32_slice_shaped(&[cur_tok as i32], &[1, 1]);
                            let at = Array::from_i32_slice(&[next_pos + decode_step]);
                            let h = qwen3.model.forward_with_cache_and_capture(
                                &inp,
                                None,
                                Some(&mut self.cache),
                                Some(&at),
                                mamba_ref.as_deref_mut(),
                                None,
                            )?;
                            let row = h.squeeze_axes(&[1]);
                            row.eval();
                            hidden_rows.push(row);
                        }
                    }
                }
                self.captured_hidden_states = if hidden_rows.is_empty() {
                    None
                } else {
                    let refs: Vec<&Array> = hidden_rows.iter().collect();
                    let stacked = pmetal_runtime::compat::ops::concatenate_axis(&refs, 0);
                    stacked.eval();
                    Some(stacked)
                };
                return Ok(GenerationOutput::new(
                    all_tokens,
                    num_generated,
                    stop_reason,
                ));
            }
            let mut prefilled = false;
            let mut decode_step = 0i32;
            let output = generate_cached_async_streaming(
                |input, cache| {
                    if !prefilled {
                        prefilled = true;
                        let (_hidden, logits) = qwen3.forward_embeddings(
                            &merged,
                            &pos_arr,
                            Some(cache),
                            mamba_ref.as_deref_mut(),
                        )?;
                        Ok(logits)
                    } else {
                        let at = Array::from_i32_slice(&[next_pos + decode_step]);
                        decode_step += 1;
                        qwen3.forward_with_cache_at(
                            input,
                            &at,
                            Some(cache),
                            mamba_ref.as_deref_mut(),
                        )
                    }
                },
                &self.input_ids,
                gen_config,
                &mut self.cache,
                on_token_guarded,
            )?;
            self.last_decode_metrics = output.decode_metrics;
            return Ok(output);
        }

        if !self.images.is_empty() || !self.videos.is_empty() {
            let vision = Qwen3_5Vision::load(&self.model_path)?;
            let encoded = vision.encode(&self.input_ids, &self.images, &self.videos)?;
            let mm_cfg = vision.config.clone();
            drop(vision);
            let ids_i32: Vec<i32> = self.input_ids.iter().map(|&id| id as i32).collect();
            let ids_arr = Array::from_i32_slice_shaped(&ids_i32, &[1, ids_i32.len() as i32]);
            let pos_arr = encoded.positions.array();
            let next_pos = encoded.positions.next_position;
            let mut gen_config = self.gen_config.clone();
            gen_config.prefill_step_size = self.input_ids.len().max(1);
            let mut prefilled = false;
            let mut decode_step = 0i32;
            let mut mamba_ref = self.mamba_cache.as_mut();
            let output = match self.model {
                LoadedModel::Standard(DynamicModel::Qwen4Exp(ref mut qwen4)) => {
                    let text_embeds = pmetal_runtime::compat::Module::forward(
                        &mut qwen4.model.embed_tokens,
                        &ids_arr,
                    )?;
                    let merged = encoded.merge(&text_embeds, &self.input_ids, &mm_cfg)?;
                    generate_cached_async_streaming(
                        |input, cache| {
                            if !prefilled {
                                prefilled = true;
                                let (_hidden, logits) = qwen4.forward_embeddings(
                                    &ids_arr,
                                    &merged,
                                    &pos_arr,
                                    Some(cache),
                                    mamba_ref.as_deref_mut(),
                                )?;
                                Ok(logits)
                            } else {
                                let at = Array::from_i32_slice(&[next_pos + decode_step]);
                                decode_step += 1;
                                qwen4.forward_with_cache_at_last(
                                    input,
                                    &at,
                                    Some(cache),
                                    mamba_ref.as_deref_mut(),
                                )
                            }
                        },
                        &self.input_ids,
                        gen_config,
                        &mut self.cache,
                        on_token_guarded,
                    )?
                }
                LoadedModel::Standard(DynamicModel::Qwen3Next(ref mut qwen3)) => {
                    let text_embeds = pmetal_runtime::compat::Module::forward(
                        &mut qwen3.model.embed_tokens,
                        &ids_arr,
                    )?;
                    let merged = encoded.merge(&text_embeds, &self.input_ids, &mm_cfg)?;
                    generate_cached_async_streaming(
                        |input, cache| {
                            if !prefilled {
                                prefilled = true;
                                let (_hidden, logits) = qwen3.forward_embeddings(
                                    &merged,
                                    &pos_arr,
                                    Some(cache),
                                    mamba_ref.as_deref_mut(),
                                )?;
                                Ok(logits)
                            } else {
                                let at = Array::from_i32_slice(&[next_pos + decode_step]);
                                decode_step += 1;
                                qwen3.forward_with_cache_at(
                                    input,
                                    &at,
                                    Some(cache),
                                    mamba_ref.as_deref_mut(),
                                )
                            }
                        },
                        &self.input_ids,
                        gen_config,
                        &mut self.cache,
                        on_token_guarded,
                    )?
                }
                _ => {
                    return Err(Exception::custom(
                        "Qwen3.5/Qwen4-MoE multimodal inputs require a Qwen3Next or Qwen4Exp model",
                    ));
                }
            };
            self.last_decode_metrics = output.decode_metrics;
            return Ok(output);
        }

        if let Some((ref batch, image_token_id)) = self.gemma4_batch {
            let mut vision = Gemma4Vision::load(&self.model_path)?;
            let feats = vision.encode(batch)?;
            drop(vision);
            let LoadedModel::Standard(DynamicModel::Gemma4(ref mut gemma4)) = self.model else {
                return Err(Exception::custom(
                    "Gemma 4 vision inputs require a Gemma 4 model",
                ));
            };
            let ids_i32: Vec<i32> = self.input_ids.iter().map(|&id| id as i32).collect();
            let ids_arr = Array::from_i32_slice_shaped(&ids_i32, &[1, ids_i32.len() as i32]);
            let image_mask = pmetal_runtime::compat::ops::equal(
                &ids_arr,
                &Array::from_i32(image_token_id as i32),
            );
            let safe_ids = pmetal_runtime::compat::ops::where_fn(
                &image_mask,
                &pmetal_runtime::compat::ops::zeros_like(&ids_arr),
                &ids_arr,
            );
            let text_embeds = gemma4.model.embed_scaled(&safe_ids);
            let merged =
                merge_gemma4_image_features(&text_embeds, &self.input_ids, &feats, image_token_id)?;
            let mut gen_config = self.gen_config.clone();
            // Single unchunked prefill preserves bidirectional intra-image attention.
            gen_config.prefill_step_size = self.input_ids.len().max(1);
            let mut prefilled = false;
            let output = generate_cached_async_streaming(
                |input, cache| {
                    if !prefilled {
                        prefilled = true;
                        gemma4.forward_embeddings_with_cache_last(
                            &ids_arr,
                            &merged,
                            image_token_id,
                            None,
                            Some(cache),
                        )
                    } else {
                        gemma4.forward_with_cache_last(input, None, Some(cache))
                    }
                },
                &self.input_ids,
                gen_config,
                &mut self.cache,
                on_token_guarded,
            )?;
            self.last_decode_metrics = output.decode_metrics;
            return Ok(output);
        }

        if let Some(ref features) = self.glimmer_features {
            let LoadedModel::Standard(DynamicModel::MuseGlimmer(ref mut model)) = self.model else {
                return Err(Exception::custom("Glimmer media require a Glimmer decoder"));
            };
            let merged = features.merge(model, &self.input_ids)?;
            let mut offset = 0;
            let output = generate_cached_async_streaming(
                |input, cache| {
                    if offset >= merged.dim(1) {
                        return model.forward_with_cache_last(input, None, Some(cache));
                    }
                    let end = offset + input.dim(1);
                    let chunk = pmetal_runtime::compat::ops::slice_axis(&merged, 1, offset, end);
                    offset = end;
                    model.forward_embeddings_last(chunk, cache)
                },
                &self.input_ids,
                self.gen_config.clone(),
                &mut self.cache,
                on_token_guarded,
            )?;
            self.last_decode_metrics = output.decode_metrics;
            return Ok(output);
        }

        if !self.inkling_images.is_empty() {
            let mut vision = Inkling2VisionModel::load(&self.model_path)
                .map_err(|e| Exception::custom(e.to_string()))?;
            let feats = vision.encode_images(&self.inkling_images)?;
            drop(vision);
            let LoadedModel::Standard(DynamicModel::Inkling2(ref mut inkling)) = self.model else {
                return Err(Exception::custom(
                    "Inkling 2 vision inputs require an Inkling 2 model",
                ));
            };
            let ids_i32: Vec<i32> = self.input_ids.iter().map(|&id| id as i32).collect();
            let ids_arr = Array::from_i32_slice_shaped(&ids_i32, &[1, ids_i32.len() as i32]);
            let text_embeds = inkling.embed_tokens(&ids_arr)?;
            let merged = merge_inkling2_image_features(
                &text_embeds,
                &self.input_ids,
                &feats,
                self.inkling_image_token_id,
            )?;
            let prompt_len = merged.dim(1);
            let mut prefill_offset = 0i32;
            let mamba_cache = self.mamba_cache.as_mut();
            let mut mamba_ref = mamba_cache;
            let output = generate_cached_async_streaming(
                |input, cache| {
                    if prefill_offset < prompt_len {
                        let chunk_len = input.dim(1);
                        let end = prefill_offset + chunk_len;
                        let chunk = pmetal_runtime::compat::ops::slice_axis(
                            &merged,
                            1,
                            prefill_offset,
                            end,
                        );
                        prefill_offset = end;
                        inkling.forward_embeddings_with_cache_last(
                            chunk,
                            None,
                            Some(cache),
                            mamba_ref.as_deref_mut(),
                        )
                    } else {
                        inkling.forward_with_cache_last(
                            input,
                            None,
                            Some(cache),
                            mamba_ref.as_deref_mut(),
                        )
                    }
                },
                &self.input_ids,
                self.gen_config.clone(),
                &mut self.cache,
                on_token_guarded,
            )?;
            self.last_decode_metrics = output.decode_metrics;
            return Ok(output);
        }

        let sampler = self.build_sampler();
        if let Some(ref pld_cfg) = self.pld_config {
            let output = match self.model {
                LoadedModel::Standard(ref mut dynamic_model) => generate_pld_streaming_with(
                    dynamic_model,
                    &mut self.cache,
                    self.mamba_cache.as_mut(),
                    &self.input_ids,
                    0,
                    &self.gen_config,
                    sampler,
                    pld_cfg,
                    on_token_guarded,
                ),
                #[cfg(feature = "lora")]
                LoadedModel::Lora(_) => Err(Exception::custom(
                    "Prompt Lookup Decoding (--pld) is not supported with LoRA-merged inference",
                )),
                LoadedModel::Native(_) | LoadedModel::NativeOnly | LoadedModel::External => {
                    Err(Exception::custom(
                        "Prompt Lookup Decoding (--pld) requires the shared model path",
                    ))
                }
            }?;
            self.last_decode_metrics = output.decode_metrics;
            return Ok(output);
        }

        let output = generate_on_shared_model(
            &mut self.model,
            &self.input_ids,
            self.gen_config.clone(),
            sampler,
            &mut self.cache,
            self.mamba_cache.as_mut(),
            on_token_guarded,
        )?;
        // Forward the streaming generator's per-step decode metrics into
        // the runner state so the CLI summary print ingests them the same
        // way it does for the bridge-native path.
        self.last_decode_metrics = output.decode_metrics;
        Ok(output)
    }

    /// Run a callback with mutable access to the standard DynamicModel and its caches.
    ///
    /// This is useful for opt-in diagnostics that need model-specific APIs while
    /// preserving the shared inference setup. LoRA-merged models are rejected
    /// because their wrapper does not expose the same architecture-specific
    /// surfaces.
    pub fn run_standard_model_with_state<F, R>(&mut self, f: F) -> Result<R, Exception>
    where
        F: FnOnce(&mut DynamicModel, &mut KVCache, Option<&mut MambaCache>) -> Result<R, Exception>,
    {
        let Self {
            ref mut model,
            ref mut cache,
            ref mut mamba_cache,
            ..
        } = *self;

        match model {
            LoadedModel::Standard(dynamic_model) => f(dynamic_model, cache, mamba_cache.as_mut()),
            #[cfg(feature = "lora")]
            LoadedModel::Lora(_) => Err(Exception::custom(
                "this inference mode is only available for standard models",
            )),
            LoadedModel::Native(_) | LoadedModel::NativeOnly | LoadedModel::External => {
                Err(Exception::custom(
                    "this inference mode is not available in native or external mode",
                ))
            }
        }
    }

    /// Forward pass through the model (for non-streaming generation paths).
    ///
    /// Dispatches to the correct model type (standard or LoRA-merged) with
    /// hybrid cache support.
    pub fn forward(&mut self, input: &Array, cache: &mut KVCache) -> Result<Array, Exception> {
        match &mut self.model {
            LoadedModel::Standard(model) => {
                model.forward_with_hybrid_cache(input, None, Some(cache), self.mamba_cache.as_mut())
            }
            #[cfg(feature = "lora")]
            LoadedModel::Lora(model) => model
                .forward_with_hybrid_cache(input, None, Some(cache), self.mamba_cache.as_mut())
                .map_err(|e| Exception::custom(e.to_string())),
            LoadedModel::Native(_) | LoadedModel::NativeOnly | LoadedModel::External => Err(
                Exception::custom("forward is not available in native or external mode"),
            ),
        }
    }

    /// Access the underlying DynamicModel (standard path only).
    pub fn dynamic_model(&self) -> Option<&DynamicModel> {
        match &self.model {
            LoadedModel::Standard(m) => Some(m),
            #[cfg(feature = "lora")]
            LoadedModel::Lora(_) => None,
            LoadedModel::Native(_) | LoadedModel::NativeOnly | LoadedModel::External => None,
        }
    }

    /// Mutable access to the DynamicModel.
    pub fn dynamic_model_mut(&mut self) -> Option<&mut DynamicModel> {
        match &mut self.model {
            LoadedModel::Standard(m) => Some(m),
            #[cfg(feature = "lora")]
            LoadedModel::Lora(_) => None,
            LoadedModel::Native(_) | LoadedModel::NativeOnly | LoadedModel::External => None,
        }
    }

    /// Access the generation config.
    pub fn gen_config(&self) -> &GenerationConfig {
        &self.gen_config
    }

    /// Access the tokenized input IDs.
    pub fn input_ids(&self) -> &[u32] {
        &self.input_ids
    }

    /// Mutable access to the KV cache.
    pub fn cache_mut(&mut self) -> &mut KVCache {
        &mut self.cache
    }

    /// Mutable access to the Mamba cache.
    pub fn mamba_cache_mut(&mut self) -> Option<&mut MambaCache> {
        self.mamba_cache.as_mut()
    }

    /// Construct a [`DecodeSampler`] with any request-level logits processors
    /// (such as `--thinking-budget`) attached.
    fn build_sampler(&self) -> pmetal_runtime::decode::DecodeSampler {
        let mut sampler = self.gen_config.sampler(&self.input_ids);
        if let Some(ref budget) = self.thinking_budget {
            sampler = sampler.with_processor(budget.processor());
        }
        sampler
    }
}

/// Generate on the shared model, standard or LoRA-merged, from `input_ids`
/// into `cache` and `mamba_cache`.
fn generate_on_shared_model<F>(
    model: &mut LoadedModel,
    input_ids: &[u32],
    config: GenerationConfig,
    sampler: pmetal_runtime::decode::DecodeSampler,
    cache: &mut KVCache,
    mut mamba_cache: Option<&mut MambaCache>,
    on_token: F,
) -> Result<GenerationOutput, Exception>
where
    F: FnMut(u32) -> bool,
{
    match model {
        LoadedModel::Standard(model) => generate_cached_async_streaming_with(
            // Sampling reads the last position's logits alone.
            |input, cache| {
                model.forward_with_hybrid_cache_last(
                    input,
                    None,
                    Some(cache),
                    mamba_cache.as_deref_mut(),
                )
            },
            input_ids,
            config,
            sampler,
            cache,
            on_token,
        ),
        #[cfg(feature = "lora")]
        LoadedModel::Lora(model) => generate_cached_async_streaming_with(
            |input, cache| {
                model
                    .forward_with_hybrid_cache_last(
                        input,
                        None,
                        Some(cache),
                        mamba_cache.as_deref_mut(),
                    )
                    .map_err(|e| Exception::custom(e.to_string()))
            },
            input_ids,
            config,
            sampler,
            cache,
            on_token,
        ),
        LoadedModel::Native(_) | LoadedModel::NativeOnly | LoadedModel::External => Err(
            Exception::custom("a native or external engine has no shared model to generate with"),
        ),
    }
}

/// The native engines' token callback: `token` goes on to `on_token` unless
/// it is one of `stop_tokens`, which stops the run before the caller sees
/// it. The engine's loop keeps the token its callback stopped on, as the
/// shared model's does (a `false` stops the run after that token), so the
/// runner takes a stop token off the output afterwards.
fn forward_native_token<F>(stop_tokens: &[u32], on_token: &mut F, token: u32) -> bool
where
    F: FnMut(u32) -> bool,
{
    if stop_tokens.contains(&token) {
        return false;
    }
    on_token(token)
}

// ── Repetition loop detection ─────────────────────────────────────────────────

/// Detects infinite n-gram repetition loops in the token stream.
///
/// Maintains a sliding window of recent tokens. After each push, checks whether
/// the last `max_repeats * ngram_size` tokens are the same n-gram repeated
/// `max_repeats` times. Returns `true` (stop signal) when a loop is detected.
///
/// Default parameters (8 tokens × 4 repeats = 32-token window) catch patterns
/// like "in the canton of the canton of the canton of the canton of" without
/// false-positives on legitimate repeated phrases.
pub(crate) struct RepetitionDetector {
    window: Vec<u32>,
    ngram_size: usize,
    max_repeats: usize,
}

impl RepetitionDetector {
    pub(crate) fn new(ngram_size: usize, max_repeats: usize) -> Self {
        Self {
            window: Vec::new(),
            ngram_size,
            max_repeats,
        }
    }

    /// Push `token` and return `true` if a repetition loop is detected.
    ///
    /// A loop is detected when the last `max_repeats * ngram_size` tokens
    /// consist of exactly the same n-gram repeated `max_repeats` times.
    pub(crate) fn push_and_check(&mut self, token: u32) -> bool {
        self.window.push(token);
        let required = self.ngram_size * self.max_repeats;
        if self.window.len() < required {
            return false;
        }
        let tail = &self.window[self.window.len() - required..];
        let ngram = &tail[..self.ngram_size];
        tail.chunks_exact(self.ngram_size)
            .all(|chunk| chunk == ngram)
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────────

fn cache_mode_request_from_config(config: &InferenceRunnerConfig) -> CacheModeRequest {
    CacheModeRequest {
        kv_quant: config.kv_quant,
        kv_k_bits: config.kv_k_bits,
        kv_v_bits: config.kv_v_bits,
        kv_group_size: config.kv_group_size,
        kv_turboquant: config.kv_turboquant,
        kv_turboquant_preset: config.kv_turboquant_preset,
        no_kv_quant: config.no_kv_quant || config.mtp_assistant_path.is_some() || config.qwen_mtp,
        fp8: config.fp8,
    }
}

fn check_benchmark_context(path: &Path, prompt: usize, output: usize) -> Result<(), Exception> {
    crate::native_inference::check_benchmark_workload(prompt, output).map_err(Exception::custom)?;
    check_request_context(path, prompt, output, "benchmark")
}

fn check_request_context(
    path: &Path,
    prompt: usize,
    output: usize,
    workload: &str,
) -> Result<(), Exception> {
    let total = prompt
        .checked_add(output)
        .filter(|&n| n <= i32::MAX as usize - 64)
        .ok_or_else(|| Exception::custom(format!("{workload} exceeds MLX position range")))?;
    if let Some(limit) = pmetal_data::inference_config::context_window(path)
        && total > limit
    {
        return Err(Exception::custom(format!(
            "{workload} requests {prompt} prompt + {output} generated tokens, exceeding the {limit}-token context window"
        )));
    }
    Ok(())
}

/// KV cache slots for a prompt and the tokens generated after it.
fn kv_capacity(prompt_tokens: usize, max_new_tokens: usize) -> usize {
    prompt_tokens + max_new_tokens + 64
}

fn build_benchmark_prompt(prompt_tokens: usize, vocab_size: usize, seed: u64) -> Vec<u32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let upper = vocab_size.max(1) as u64;
    let mut out = Vec::with_capacity(prompt_tokens);
    for _ in 0..prompt_tokens {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let sample = state.wrapping_mul(0x2545_F491_4F6C_DD1D) % upper;
        out.push(sample as u32);
    }
    out
}

/// Preprocess a prompt's images and videos with the checkpoint's processor.
fn preprocess_media(
    model_path: &Path,
    multimodal: &Qwen3_5MultimodalConfig,
    images: &[PathBuf],
    videos: &[VideoInput],
) -> Result<(Vec<ProcessedMedia>, Vec<ProcessedMedia>), Exception> {
    let processor = QwenVlProcessor::from_model_dir(model_path)
        .map_err(|e| Exception::custom(e.to_string()))?;
    let merge = multimodal.vision.spatial_merge_size;
    let images = images
        .iter()
        .map(|path| {
            let raw = path.to_string_lossy();
            let image = if raw.starts_with("data:") {
                pmetal_data::qwen_vl_processing::decode_image_base64_or_data_uri(&raw)
            } else {
                pmetal_data::qwen_vl_processing::load_image_file(path)
            }
            .and_then(|image| processor.preprocess_image(&image))
            .map_err(|e| Exception::custom(format!("{}: {e}", path.display())))?;
            tracing::info!(
                image = %path.display(),
                grid = ?image.grid_thw,
                tokens = image.num_tokens(merge),
                "Image preprocessed"
            );
            Ok(image)
        })
        .collect::<Result<Vec<_>, Exception>>()?;
    let videos = videos
        .iter()
        .map(|video| {
            let frames = pmetal_data::qwen_vl_processing::video_frame_paths(&video.frames_dir)
                .map_err(|e| Exception::custom(e.to_string()))?;
            if video.fps.is_none() {
                // The reference warns here too: frames sampled at a lower
                // rate than the assumed 24 lose most of themselves to the
                // processor's own sampling (a short clip drops to 4 frames)
                // and get timestamps that are off by the same factor.
                tracing::warn!(
                    video = %video.frames_dir.display(),
                    "No frame rate given for the video; assuming {} frames per second, as the \
                     reference does. Give the rate the frames were extracted at (this model \
                     samples {} per second)",
                    pmetal_data::qwen_vl_processing::DEFAULT_VIDEO_FPS,
                    processor.video.fps
                );
            }
            let processed = processor
                .preprocess_video_files(&frames, video.fps)
                .map_err(|e| Exception::custom(e.to_string()))?;
            tracing::info!(
                video = %video.frames_dir.display(),
                frames = frames.len(),
                sampled = processed.frame_indices.len(),
                grid = ?processed.grid_thw,
                tokens = processed.num_tokens(merge),
                "Video preprocessed"
            );
            Ok(processed)
        })
        .collect::<Result<Vec<_>, Exception>>()?;
    Ok((images, videos))
}

/// Use the Metal working set as a ceiling even for explicit user budgets.
pub fn dense_layer_budget(target_gib: Option<f64>) -> Result<u64, Exception> {
    let device = pmetal_models::HardwareProfile::detect(None).working_set_bytes;
    match target_gib {
        Some(gib) if gib.is_finite() && gib > 0.0 => Ok(device.min((gib * 1073741824.0) as u64)),
        Some(_) => Err(Exception::custom(
            "--target-ram-gb must be finite and positive",
        )),
        None => Ok(device),
    }
}

fn load_standard_model_for_inference(
    model_path: &Path,
    config: &InferenceRunnerConfig,
) -> Result<(DynamicModel, Option<pmetal_models::isq::IsqReport>), Exception> {
    if let Some(n) = config.resident_layers {
        tracing::info!(
            resident_layers = n,
            "Streaming decoder layers from safetensors"
        );
        return DynamicModel::load_layer_streamed(model_path, n).map(|m| (m, None));
    }
    tracing::info!("Loading dynamic model");
    let looped_depth = config
        .loop_layers
        .as_deref()
        .map(pmetal_models::looped_depth::LoopedDepthConfig::parse_cli_spec)
        .transpose()?;
    let placement = if config.experts_dir.is_some() {
        pmetal_models::ModelPlacement::ExpertOffload
    } else {
        pmetal_models::ModelPlacement::Resident
    };
    // Run streaming ISQ during load when FP8 is not also requested (FP8
    // conversion runs below and requires dense source weights first).
    let stream_isq = if config.fp8 {
        pmetal_models::isq::IsqMode::Off
    } else {
        config.isq
    };
    let policy = pmetal_models::ModelLoadPolicy::new()
        // Explicit conversions need dense source weights.
        .keep_quantized(!config.fp8 && !config.isq.is_active())
        .with_isq(stream_isq)
        .with_placement(placement)
        .with_ple_offload(config.ple_offload)
        .with_moe_routing(config.moe_routing);
    let policy = match config.ple_model_path {
        Some(ref dir) => policy.with_ple_model_dir(dir.clone()),
        None => policy,
    };
    let policy = match config.isq_imatrix {
        Some(ref path) => policy.with_isq_imatrix(path.clone()),
        None => policy,
    };
    let policy = match looped_depth {
        Some(ld) => policy.with_looped_depth(ld),
        None => policy,
    };
    let (mut model, isq_report) =
        DynamicModel::load_with_options_and_report(model_path, policy.to_dynamic_load_options())?;
    tracing::info!(arch = %model.architecture(), "Model loaded");

    if config.fp8 {
        tracing::info!("Quantizing weights to FP8 E4M3");
        model.quantize_fp8()?;
    }

    if let Some(ref experts_dir) = config.experts_dir {
        let experts_path = Path::new(experts_dir);
        let mut offload_opts = if let Some(mb) = config.expert_cache_mb {
            pmetal_models::expert_offload::ExpertOffloadOptions {
                cache_bytes: mb.saturating_mul(1024 * 1024),
                ..pmetal_models::expert_offload::ExpertOffloadOptions::default()
            }
        } else {
            let mut hw = pmetal_models::offload_plan::HardwareProfile::detect(Some(experts_path));
            if let Some(gb) = config.target_ram_gb {
                hw = hw.with_target_ram_gb(gb);
            }
            let plan = pmetal_models::offload_plan::plan_moe_offload(
                model_path,
                Some(experts_path),
                config.max_tokens.unwrap_or(4096),
                config
                    .moe_routing
                    .top_k
                    .map(|k| k.max(1) as usize)
                    .unwrap_or(8),
                &hw,
            );
            tracing::info!(plan = %plan.summary(), "Adaptive MoE offload plan");
            pmetal_models::expert_offload::ExpertOffloadOptions {
                slab_bytes: plan.slab_bytes,
                cache_bytes: plan.expert_cache_bytes,
                ..pmetal_models::expert_offload::ExpertOffloadOptions::default()
            }
        };
        if let Some(prefetch) = config.expert_prefetch {
            offload_opts.prefetch = prefetch;
        }
        if let Some(policy) = config.expert_cache_policy {
            offload_opts.policy = policy;
        }
        if config.pin_expert_cache {
            offload_opts.pin_memory = true;
        }
        offload_opts.adaptive_cache = config.expert_cache_mb.is_none();
        model.enable_expert_offloading_with_options(experts_path, offload_opts)?;
    } else if model.requires_expert_offloading() {
        return Err(Exception::custom(
            "this model requires expert offloading. Pass --experts-dir with the compatible local checkpoint or the output of `pmetal pack-experts`",
        ));
    }

    Ok((model, isq_report))
}

fn native_bridge_base_cache_config(
    info: crate::native_inference::NativeRuntimeInfo,
    max_seq_len: usize,
) -> KVCacheConfig {
    let mut cfg = KVCacheConfig::new(
        info.num_kv_layers,
        max_seq_len,
        info.num_kv_heads,
        info.head_dim,
    )
    .with_value_head_dim(info.value_head_dim)
    .with_dtype(Dtype::Float16);
    if info.full_attention_layers < info.num_kv_layers {
        let full = info.full_attention_layers;
        let global_heads = info.global_num_kv_heads;
        let global_dim = info.global_head_dim;
        let local_heads = info.num_kv_heads;
        let local_dim = info.head_dim;
        let local_vdim = info.value_head_dim;
        let window = info.sliding_window;
        cfg = cfg
            .with_layer_shapes(move |layer| {
                if layer < full {
                    (global_heads, global_dim, global_dim)
                } else {
                    (local_heads, local_dim, local_vdim)
                }
            })
            .with_layer_windows(move |layer| if layer < full { None } else { window });
    }
    cfg
}

fn native_cache_mode_supported(
    info: crate::native_inference::NativeRuntimeInfo,
    mode: CacheMode,
) -> bool {
    match mode {
        CacheMode::Standard => true,
        // The native cache quantizes uniform widths only; a mixed-precision
        // preset runs on the shared model path's cache.
        CacheMode::TurboQuant { config } => info.supports_turboquant && config.validate().is_ok(),
        // Zero-overhead quantized KV cache via quantized_matmul.
        // MLX supports 2, 3, 4, 5, 6, 8 bits for affine group quantization.
        CacheMode::Quantized { bits, .. } => {
            info.arch.supports_quantized_kv_cache() && matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
        }
        _ => false,
    }
}

/// Construct a `MixedBitConfig` from a CLI preset string and the model's head_dim.
///
/// Presets:
/// - "q2_5": outlier_bits=3, regular_bits=2, outlier_fraction=0.25
/// - "q3_5": outlier_bits=4, regular_bits=3, outlier_fraction=0.25
///
/// Outlier count is rounded down to the nearest multiple of 64 (the group_size)
/// so that quantization groups align cleanly.
fn mixed_bit_config_from_preset(
    preset: Option<&str>,
    info: crate::native_inference::NativeRuntimeInfo,
) -> Option<pmetal_native_models::qwen3_native::MixedBitConfig> {
    let preset = preset?;
    let (outlier_bits, regular_bits) = match preset {
        "q2_5" => (3u8, 2u8),
        "q3_5" => (4u8, 3u8),
        other => {
            tracing::warn!(preset = other, "Unknown --kv-quant-preset; ignoring");
            return None;
        }
    };
    const OUTLIER_FRACTION: f32 = 0.25;
    const GROUP_SIZE: i32 = 64;
    let head_dim = info.head_dim as i32;
    let raw = (head_dim as f32 * OUTLIER_FRACTION).round() as i32;
    let outlier_count = (raw / GROUP_SIZE) * GROUP_SIZE;
    if outlier_count == 0 || outlier_count >= head_dim {
        tracing::warn!(
            head_dim,
            outlier_count,
            "Mixed-bit outlier_count is invalid for this model's head_dim; ignoring --kv-quant-preset"
        );
        return None;
    }
    tracing::info!(
        preset,
        outlier_count,
        head_dim,
        outlier_bits,
        regular_bits,
        "Enabling TurboQuant v2 mixed-bit KV cache"
    );
    Some(pmetal_native_models::qwen3_native::MixedBitConfig {
        outlier_count,
        outlier_bits,
        regular_bits,
    })
}

fn turboquant_config_from_mode(
    info: crate::native_inference::NativeRuntimeInfo,
    mode: CacheMode,
) -> Option<TurboQuantConfig> {
    if !info.supports_turboquant {
        return None;
    }

    match mode {
        CacheMode::TurboQuant { config } => Some(config),
        _ => None,
    }
}

/// The LoRA hyperparameters an adapter was trained with, from the
/// `adapter_config.json` beside it. `lora_path` may be the adapter directory or
/// its weights file. PEFT's keys and the ones earlier adapters carried are both
/// read. Falls back to the defaults when there is no config, and refuses one
/// that describes something a uniform `LoraConfig` cannot (per-module ranks,
/// extra trained modules; see [`pmetal_lora::peft::lora_config_from_peft`]).
#[cfg(feature = "lora")]
pub fn lora_config_for_adapter(lora_path: &Path) -> Result<pmetal_core::LoraConfig, String> {
    let dir = pmetal_lora::peft::adapter_dir(lora_path);
    let Ok(text) = std::fs::read_to_string(dir.join(pmetal_lora::peft::ADAPTER_CONFIG)) else {
        return Ok(pmetal_core::LoraConfig::default());
    };
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("adapter_config.json: {e}"))?;
    pmetal_lora::peft::lora_config_from_peft(&value).map_err(|e| e.to_string())
}

/// Load a model with LoRA weights merged in.
#[cfg(feature = "lora")]
fn load_model_with_lora(
    model_path: &Path,
    lora_path: &str,
    max_seq_len: usize,
    config: &InferenceRunnerConfig,
) -> Result<
    (
        DynamicLoraModel,
        KVCache,
        Option<MambaCache>,
        CacheModeSelection,
    ),
    Exception,
> {
    let lora_config = lora_config_for_adapter(Path::new(lora_path)).map_err(Exception::custom)?;

    tracing::info!(
        r = lora_config.r,
        alpha = lora_config.alpha,
        "Loading LoRA adapter"
    );

    let mut model = DynamicLoraModel::from_pretrained(model_path, lora_config)
        .map_err(|e| Exception::custom(format!("LoRA load: {e}")))?;
    model
        .load_lora_weights(lora_path)
        .map_err(|e| Exception::custom(format!("LoRA weights: {e}")))?;
    model
        .merge_lora()
        .map_err(|e| Exception::custom(format!("LoRA merge: {e}")))?;
    if config.fp8 {
        tracing::info!("Quantizing merged LoRA model weights to FP8 E4M3");
        model
            .quantize_fp8()
            .map_err(|e| Exception::custom(format!("LoRA FP8 quantization: {e}")))?;
    }
    model
        .eval_all()
        .map_err(|e| Exception::custom(format!("LoRA eval: {e}")))?;

    tracing::info!("LoRA merged into base model");

    let mamba_cache = model.create_mamba_cache();
    let base_cache = model
        .create_inference_kv_cache(max_seq_len)
        .ok_or_else(|| Exception::custom("model does not support KV cache"))?;
    let cache_selection = select_cache_mode_for_model(
        base_cache.config(),
        model_path,
        model.num_parameters(),
        cache_mode_request_from_config(config),
    );
    let cache = build_cache_from_base_config(base_cache.config(), cache_selection.mode);

    Ok((model, cache, mamba_cache, cache_selection))
}

/// Resolve KV cache quantization mode from CLI/GUI parameters.
fn build_cache_from_base_config(base_cache_config: &KVCacheConfig, mode: CacheMode) -> KVCache {
    let safe_mode = sanitize_cache_mode_for_config(base_cache_config, mode);
    KVCache::new(base_cache_config.clone().with_mode(safe_mode))
}

fn build_native_placeholder_cache(base_cache_config: &KVCacheConfig) -> KVCache {
    // Bridge-native inference owns its own KV/TurboQuant cache implementation.
    // Keep the runner's structural cache in the simplest mode so the native
    // path does not instantiate the shared pmetal-cache TurboQuant stack.
    KVCache::new(base_cache_config.clone().with_mode(CacheMode::Standard))
}

fn load_qwen3_next_config_for_mtp(model_path: &Path) -> Result<Qwen3NextConfig, Exception> {
    let config_path = model_path.join("config.json");
    let text = std::fs::read_to_string(&config_path).map_err(|e| {
        Exception::custom(format!(
            "read Qwen target config for native MTP {}: {e}",
            config_path.display()
        ))
    })?;
    // The same reading the target gets: a raw `text_config` deserialize
    // missed `rope_parameters`, so the predictor rotated with the default
    // RoPE base instead of the checkpoint's.
    Qwen3NextConfig::from_config_json(&text).map_err(|e| {
        Exception::custom(format!(
            "decode Qwen3Next config for native MTP {}: {e}",
            config_path.display()
        ))
    })
}

/// Check if a model directory looks instruction-tuned and should default to chat.
///
/// Primary signal is a standalone `chat_template.jinja` or `tokenizer_config.json`
/// containing a `chat_template` (including inside `tokenizer-compat/`) or GGUF
/// `tokenizer.chat_template`, which is authoritative for modern HF checkpoints
/// including Qwen 3.5 / Qwen 4 VLM wrappers. Name markers are only a fallback
/// for older repos.
fn model_looks_instruction_tuned(model_path: &Path) -> bool {
    let compat = model_path.join("tokenizer-compat");
    if model_path.join("chat_template.jinja").is_file()
        || compat.join("chat_template.jinja").is_file()
    {
        return true;
    }
    for config_path in [
        model_path.join("tokenizer_config.json"),
        compat.join("tokenizer_config.json"),
    ] {
        if let Ok(content) = std::fs::read_to_string(&config_path) {
            if let Ok(config) = serde_json::from_str::<serde_json::Value>(&content) {
                if config.get("chat_template").is_some_and(|v| !v.is_null()) {
                    return true;
                }
            }
        }
    }
    if pmetal_data::tokenizer::has_gguf_chat_template(model_path) {
        return true;
    }

    let name = model_path.to_string_lossy().to_lowercase();
    [
        "instruct", "chat", "-it-", "-it/", "-it", "-sft", "-rlhf", "-dpo", "-grpo", "-rl",
    ]
    .iter()
    .any(|marker| {
        if *marker == "-it" {
            name.ends_with(marker)
        } else {
            name.contains(marker)
        }
    })
}

fn build_chat_messages(
    history: Option<&Vec<Message>>,
    system_message: Option<&str>,
    prompt: &str,
) -> Vec<Message> {
    let mut messages = history.cloned().unwrap_or_default();

    if let Some(system_message) = system_message.filter(|sys| !sys.is_empty()) {
        if matches!(messages.first(), Some(msg) if msg.role == "system") {
            messages[0] = Message::system(system_message);
        } else {
            messages.insert(0, Message::system(system_message));
        }
    }

    let should_append_prompt = !prompt.is_empty()
        && !matches!(messages.last(), Some(msg) if msg.role == "user" && msg.content == prompt);
    if should_append_prompt {
        messages.push(Message::user(prompt));
    }

    messages
}

/// Make `images` images and then `videos` videos items of the prompt's
/// message, ahead of its text: the content `[{"type": "image"}, ...,
/// {"type": "text", ...}]` a client sends `pmetal serve` and the reference
/// processor's chat template takes. The prompt's message is the last one
/// [`build_chat_messages`] built; without a prompt the media are a user
/// message of their own.
fn attach_media(
    messages: &mut Vec<Message>,
    prompt: &str,
    images: usize,
    videos: usize,
    audios: usize,
) {
    use pmetal_data::chat_templates::ContentPart;

    let mut parts: Vec<ContentPart> = std::iter::repeat_n(ContentPart::Image, images)
        .chain(std::iter::repeat_n(ContentPart::Video, videos))
        .chain(std::iter::repeat_n(ContentPart::Audio, audios))
        .collect();
    if prompt.is_empty() {
        messages.push(Message::with_parts("user", parts));
        return;
    }
    parts.push(ContentPart::Text(prompt.to_owned()));
    let last = messages
        .last_mut()
        .expect("build_chat_messages ends with the prompt's message");
    *last = Message::with_parts("user", parts);
}

/// A prompt no chat template rendered, as token ids: the tokenizer's own
/// post-processor adds the BOS (and EOS) the model was trained to start from.
///
/// Text a chat template rendered already carries its BOS and goes through
/// [`Tokenizer::encode`] instead; here nothing has written one, and a base
/// model given a prompt without it answers a different, usually worse,
/// distribution than the one it was trained on. A prompt that opens with the
/// BOS token itself is not given a second one.
fn encode_plain_prompt(tokenizer: &Tokenizer, text: &str) -> pmetal_core::Result<Vec<u32>> {
    tokenizer.encode_with_special_tokens(text)
}

fn build_plain_conversation_prompt(
    history: Option<&Vec<Message>>,
    system_message: Option<&str>,
    prompt: &str,
) -> String {
    let messages = build_chat_messages(history, system_message, prompt);
    let mut lines = Vec::with_capacity(messages.len() + 1);

    for message in messages {
        match message.role.as_str() {
            "system" => lines.push(format!("System: {}", message.content)),
            "user" => lines.push(format!("User: {}", message.content)),
            "assistant" => lines.push(format!("Assistant: {}", message.content)),
            _ => {}
        }
    }

    if !matches!(lines.last(), Some(last) if last.starts_with("Assistant:")) {
        lines.push("Assistant:".to_string());
    }

    lines.join("\n\n")
}

#[cfg(test)]
mod tests;
