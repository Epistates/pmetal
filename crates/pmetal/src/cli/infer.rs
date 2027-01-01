//! Clap argument struct for `pmetal infer`.

use clap::{Args, ValueEnum};
use pmetal_core::jobs::InferSpec;

/// A frame rate: a finite number above zero.
fn parse_fps(value: &str) -> Result<f64, String> {
    match value.parse::<f64>() {
        Ok(fps) if fps.is_finite() && fps > 0.0 => Ok(fps),
        _ => Err(format!("{value} is not a frame rate above 0")),
    }
}

/// Run inference with a model.
#[derive(Args, Debug)]
pub struct InferArgs {
    /// Model ID or path
    #[arg(short, long = "model")]
    pub model: String,

    /// LoRA adapter path (optional)
    #[arg(long = "lora")]
    pub lora: Option<String>,

    /// Input prompt. Give this or --messages-file
    #[arg(short, long = "prompt", required_unless_present_any = ["messages_file", "benchmark"], conflicts_with = "messages_file")]
    pub prompt: Option<String>,

    /// A conversation to continue instead of a prompt: a JSON array of chat
    /// messages, `[{"role": "user", "content": "..."}, ...]` (roles system,
    /// user, assistant, tool; the last must be a user's or a tool's result).
    /// The chat template, --tools and --image apply, as for --prompt. A prompt
    /// is a one-message conversation, so the two give the same text.
    #[arg(long = "messages-file", value_name = "FILE")]
    pub messages_file: Option<String>,

    /// Image file to show the model, before the prompt text (repeatable, in
    /// order). Qwen3.5-family / Qwen4-MoE, Gemma 4 vision, Muse Glimmer and Inkling 2 models.
    #[arg(long = "image")]
    pub image: Vec<String>,

    /// Directory of a video's frames to show the model, after the images
    /// (repeatable, in order). Its image files are the frames, in natural
    /// file-name order; video files are not decoded, so extract the frames
    /// first. Qwen3.5-family, Qwen4-MoE vision and Muse Glimmer models.
    #[arg(long = "video", value_name = "FRAMES_DIR")]
    pub video: Vec<String>,

    /// Frame rate the --video frames were extracted at, used to sample them
    /// to the model's rate (2 per second) and to time-stamp them in the
    /// prompt. Give it: without it 24 is assumed, as the reference does
    /// [default: 24]
    #[arg(long = "video-fps", value_name = "FPS", requires = "video", value_parser = parse_fps)]
    pub video_fps: Option<f64>,

    /// Audio file to show a MiniCPM-o 5.5 model (repeatable, in order).
    /// Supports WAV, FLAC, MP3, and other formats supported by symphonia.
    #[arg(long = "audio")]
    pub audio: Vec<String>,

    /// Optional reference voice prompt WAV for --output-audio (defaults to the
    /// checkpoint's assets/ref_audio_en.wav when present).
    #[arg(long = "ref-audio", value_name = "WAV", requires = "output_audio")]
    pub ref_audio: Option<String>,

    /// Synthesize spoken 24 kHz mono PCM16 WAV output to this path using
    /// MiniCPM-o 5.5's native TTS decoder and Token2Wav vocoder.
    #[arg(long = "output-audio", value_name = "WAV")]
    pub output_audio: Option<String>,

    /// Number of flow-matching ODE steps for --output-audio (default: 10).
    #[arg(long = "tts-steps", value_name = "STEPS", requires = "output_audio")]
    pub tts_steps: Option<usize>,

    /// Maximum tokens to generate. Default: the model's generation_config.json
    /// max_new_tokens (or max_length), else 32768 for a thinking model, else
    /// 256; never past the context window.
    #[arg(long = "max-tokens")]
    pub max_tokens: Option<usize>,

    /// Temperature for sampling (0 = greedy). Defaults to model's generation_config.json
    #[arg(long = "temperature")]
    pub temperature: Option<f32>,

    /// Top-k sampling (0 = disabled). Defaults to model's generation_config.json
    #[arg(long = "top-k")]
    pub top_k: Option<usize>,

    /// Top-p nucleus sampling (0.0-1.0). Defaults to model's generation_config.json
    #[arg(long = "top-p")]
    pub top_p: Option<f32>,

    /// Min-p dynamic sampling (0.0 = disabled). Defaults to model's generation_config.json
    #[arg(long = "min-p")]
    pub min_p: Option<f32>,

    /// Repetition penalty applied to prompt + output (1.0 = disabled, 1.0-1.2 typical)
    #[arg(long = "repetition-penalty")]
    pub repetition_penalty: Option<f32>,

    /// Frequency penalty proportional to token count (0.0 = disabled, 0.0-2.0 typical)
    #[arg(long = "frequency-penalty")]
    pub frequency_penalty: Option<f32>,

    /// Presence penalty for any appeared token (0.0 = disabled, Qwen3 recommends 0-2)
    #[arg(long = "presence-penalty")]
    pub presence_penalty: Option<f32>,

    /// Random seed for reproducible generation
    #[arg(long = "seed")]
    pub seed: Option<u64>,

    /// Apply chat template (auto-detected from tokenizer)
    #[arg(long = "chat")]
    pub chat: bool,

    /// System message for chat mode
    #[arg(long = "system")]
    pub system: Option<String>,

    /// Disable thinking mode for models that support it (e.g., Qwen3)
    #[arg(long = "no-thinking")]
    pub no_thinking: bool,

    /// How long the model thinks, for chat templates with a
    /// `reasoning_effort` control: xhigh | medium | low on Qwen3.8 (default
    /// xhigh), low | medium | high on gpt-oss (default medium).
    #[arg(long = "reasoning-effort")]
    pub reasoning_effort: Option<String>,

    /// Drop the thinking of earlier turns from the prompt, keeping only the
    /// current turn's, for chat templates with a `preserve_thinking` control
    /// (Qwen3.8 keeps it by default).
    #[arg(long = "no-preserve-thinking")]
    pub no_preserve_thinking: bool,

    /// Extra chat template keyword arguments as a JSON object, e.g.
    /// '{"enable_thinking": false}'. --no-thinking, --reasoning-effort and
    /// --no-preserve-thinking win over the same keys here.
    #[arg(long = "chat-template-kwargs")]
    pub chat_template_kwargs: Option<String>,

    /// Sampling mode preset with model-card recommended parameters.
    #[arg(long = "mode", default_value_t = pmetal_data::inference_config::SamplingMode::Auto)]
    pub mode: pmetal_data::inference_config::SamplingMode,

    /// Execution backend: auto | standard | ane | direct-metal.
    ///
    /// `auto` runs on the GPU, or on the ANE with --ane; `standard` pins the
    /// GPU, `ane` pins the ANE, and `direct-metal` pins the zero-allocation
    /// direct-Metal GGUF decoder (greedy decode or benchmark).
    #[arg(long = "backend", default_value_t = pmetal_data::inference_config::InferenceBackend::Auto)]
    pub backend: pmetal_data::inference_config::InferenceBackend,

    /// Draft model for exact speculative decoding (HF id or local path): a
    /// Gemma 4 MTP assistant, or with --ane a DFlash draft model (run on the
    /// GPU, for the model on the ANE).
    #[arg(long = "draft-model")]
    pub draft_model: Option<String>,

    /// Print one JSON object on stdout (the text, token counts, timing, why
    /// generation stopped) instead of streaming the text; the banner and the
    /// statistics go to stderr.
    #[arg(long = "json")]
    pub json: bool,

    /// Include the first generation step's top-k token IDs and raw logit values
    /// in --json output (requires --json).
    #[arg(long = "top-logits")]
    pub top_logits: Option<usize>,

    /// Enable bundled Qwen3Next/Qwen3.6 MTP speculative decoding.
    #[arg(long = "mtp")]
    pub mtp: bool,

    /// Optional Qwen MTP checkpoint directory; defaults to bundled mtp.* weights in --model.
    #[arg(long = "mtp-model")]
    pub mtp_model: Option<String>,

    /// Number of Qwen MTP draft tokens to verify per speculative step.
    #[arg(long = "mtp-draft-tokens", default_value_t = 3)]
    pub mtp_draft_tokens: usize,

    /// Hide thinking trace from output
    #[arg(long = "hide-thinking")]
    pub hide_thinking: bool,

    /// Path to a JSON file containing tool/function definitions (OpenAI format).
    #[arg(long = "tools")]
    pub tools: Option<String>,

    /// Use FP8 quantization for weights (~2x memory reduction).
    #[arg(long = "fp8")]
    pub fp8: bool,

    /// In-situ quantization mode applied at load time (off, q4, q6, q8, mxfp4,
    /// nvfp4, dynamic-q4, dynamic-q8, auto).
    #[arg(long = "isq")]
    pub isq: Option<String>,

    /// Path to a GGUF/llama.cpp importance matrix file used for AWQ norm-folding
    /// and importance-weighted in-situ quantization (requires --isq).
    #[arg(long = "isq-imatrix")]
    pub isq_imatrix: Option<String>,

    /// Fit the model to the device working set or --target-ram-gb. Stream
    /// dense layers or routed MoE experts from safetensors when needed.
    #[arg(long, conflicts_with = "resident_layers")]
    pub auto_layers: bool,

    /// Keep N initial decoder layers resident and stream the rest from SSD
    /// (Llama, Mistral, Qwen2, Qwen3, Muse Glimmer text). Zero streams every decoder layer.
    #[arg(long, value_name = "N")]
    pub resident_layers: Option<usize>,

    /// Stream routed MoE experts from a compatible local safetensors model or packed expert directory.
    #[arg(long = "experts-dir")]
    pub experts_dir: Option<String>,

    /// Checkpoint (HF id or local path) supplying higher-precision PLE / n-gram
    /// weights for Gemma 4 or Qwen4-Exp.
    #[arg(long = "ple-model")]
    pub ple_model: Option<String>,

    /// Stream or drop PLE / n-gram tables (auto = offload when > 2 GiB, disable = drop).
    #[arg(long = "ple-offload", default_value = "auto", value_parser = ["auto", "off", "on", "disable"])]
    pub ple_offload: String,

    /// Enable ANE (Apple Neural Engine) for inference (experimental).
    #[arg(long = "ane")]
    pub ane: bool,

    /// Largest context (prompt plus output, in tokens) the ANE compiles a
    /// model for. Each request gets the smallest power of two from 512 that
    /// fits it, up to this; a smaller context runs faster.
    #[arg(long = "ane-max-seq-len", default_value_t = 4096)]
    pub ane_max_seq_len: usize,

    /// Time prompt processing and generation instead of answering, as
    /// mlx_lm.benchmark does: a random prompt of --benchmark-prompt-tokens
    /// tokens, then --max-tokens tokens generated greedily, one warm-up run
    /// and --benchmark-iters timed ones. Runs on whichever engine decodes
    /// the model (not yet Gemma 4's own); not with --ane, --mtp or
    /// --draft-model.
    #[arg(long = "benchmark")]
    pub benchmark: bool,

    /// Number of measured trials for benchmarking (default: 5)
    #[arg(long = "benchmark-iters", default_value_t = 5)]
    pub benchmark_iters: usize,

    /// Synthetic prompt length for --benchmark.
    #[arg(long = "benchmark-prompt-tokens")]
    pub benchmark_prompt_tokens: Option<usize>,

    /// Run an opt-in per-layer forward profile for supported hybrid models.
    #[arg(long = "profile-layers")]
    pub profile_layers: bool,

    /// Write the layer profile report as pretty JSON.
    #[arg(long = "profile-output")]
    pub profile_output: Option<String>,

    /// KV cache quantization bits (8=q8_0, 4=q4_0, 0=fp16).
    #[arg(long = "kv-quant")]
    pub kv_quant: Option<u8>,

    /// KV cache key bits (overrides --kv-quant for keys only, for asymmetric K/V).
    #[arg(long = "kv-k-bits")]
    pub kv_k_bits: Option<u8>,

    /// KV cache value bits (overrides --kv-quant for values only, for asymmetric K/V).
    #[arg(long = "kv-v-bits")]
    pub kv_v_bits: Option<u8>,

    /// KV cache quantization group size.
    #[arg(long = "kv-group-size", default_value_t = 64)]
    pub kv_group_size: usize,

    /// Use TurboQuant for KV cache compression.
    #[arg(long = "kv-turboquant")]
    pub kv_turboquant: bool,

    /// Mixed-bit TurboQuant preset (`q2_5` or `q3_5`).
    #[arg(long = "kv-turboquant-preset", value_enum)]
    pub kv_turboquant_preset: Option<crate::cli::infer::TurboQuantPresetArg>,

    /// TurboQuant v2 mixed-bit affine preset.
    #[arg(long = "kv-quant-preset", value_parser = ["q2_5", "q3_5"])]
    pub kv_quant_preset: Option<String>,

    /// Disable KV cache quantization (use fp16 KV cache).
    #[arg(long = "no-kv-quant")]
    pub no_kv_quant: bool,

    /// Enable QJL residual correction for Q2-Q3 key quantization.
    #[arg(long = "kv-qjl")]
    pub kv_qjl: bool,

    /// Enable n-gram repetition loop detection.
    #[arg(long = "detect-repetition")]
    pub detect_repetition: bool,

    /// Weight encoding for ANE execution (fp16, int8, lut6, lut4).
    #[arg(long = "ane-weights", default_value = "int8", value_parser = ["fp16", "int8", "lut6", "lut4"])]
    pub ane_weights: String,

    /// Tokens per prefill chunk (smaller uses less peak memory).
    #[arg(long = "prefill-step-size", default_value_t = 2048)]
    pub prefill_step_size: usize,

    /// Additional stop token IDs to halt generation on (repeatable).
    #[arg(long = "stop-token")]
    pub stop_token: Vec<String>,

    /// Override active MoE experts per token (e.g. 16 to expand Qwen4-35B-A3B from k=8).
    #[arg(long = "moe-top-k")]
    pub moe_top_k: Option<usize>,

    /// Scale MoE routing weights by sum(top-r)/sum(top-k_train) (Watch Your Norms Eq. 4).
    #[arg(long = "moe-norm-rescale")]
    pub moe_norm_rescale: bool,

    /// Loop middle decoder layers START-END:PASSES[@THRESHOLD] (e.g. 12-27:2 or 12-27:3@0.15) or path to a loop adapter.
    #[arg(long = "loop-layers")]
    pub loop_layers: Option<String>,

    /// Host RAM cache budget in MiB for offloaded MoE experts (auto-planned if unset).
    #[arg(long = "expert-cache-mb")]
    pub expert_cache_mb: Option<usize>,

    /// Unified memory budget in GiB for --auto-layers or adaptive MoE offloading.
    #[arg(long = "target-ram-gb")]
    pub target_ram_gb: Option<f64>,

    /// Lock the host RAM expert cache arena with mlock to prevent swap eviction.
    #[arg(long = "pin-expert-cache")]
    pub pin_expert_cache: bool,

    /// Eviction policy for the offloaded expert cache (slru, lfu, lru, or expected-reuse; default slru).
    #[arg(long = "expert-cache-policy", value_parser = ["slru", "lfu", "lru", "expected-reuse"])]
    pub expert_cache_policy: Option<String>,

    /// Opt-in cache-aware MoE routing preferring resident experts past top-J (default off).
    #[arg(long = "cache-route")]
    pub cache_route: bool,

    /// Bounded direct-mapped MiB cache for disk-backed PLE/Engram embedding rows (0 disables).
    #[arg(long = "ple-cache-mb")]
    pub ple_cache_mb: Option<u32>,

    /// Async background MoE expert SSD prefetch policy (auto, on, or off).
    #[arg(long = "expert-prefetch", default_value = "auto", value_parser = ["auto", "on", "off"])]
    pub expert_prefetch: String,

    /// Additive router logit bonus for RAM-cached experts during selection.
    #[arg(long = "residency-bias")]
    pub residency_bias: Option<f32>,

    /// Use n-gram Prompt Lookup Decoding speculative drafting.
    #[arg(long = "pld")]
    pub pld: bool,

    /// Maximum speculative tokens per step for --pld.
    #[arg(long = "pld-draft-tokens", default_value_t = 6)]
    pub pld_draft_tokens: usize,

    /// Dynamically adjust DFlash speculative draft width from acceptance rate.
    #[arg(long = "adaptive-verify")]
    pub adaptive_verify: bool,

    /// Cap tokens spent inside <think>...</think> before steering toward </think>.
    #[arg(long = "thinking-budget")]
    pub thinking_budget: Option<usize>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum TurboQuantPresetArg {
    #[value(name = "q2_5")]
    Q2_5,
    #[value(name = "q3_5")]
    Q3_5,
}

impl From<TurboQuantPresetArg> for pmetal::inference_runner::TurboQuantPreset {
    fn from(value: TurboQuantPresetArg) -> Self {
        match value {
            TurboQuantPresetArg::Q2_5 => Self::Q2_5,
            TurboQuantPresetArg::Q3_5 => Self::Q3_5,
        }
    }
}

impl From<InferArgs> for InferSpec {
    fn from(a: InferArgs) -> Self {
        InferSpec {
            model: a.model,
            lora: a.lora,
            prompt: a.prompt.unwrap_or_default(),
            messages_file: a.messages_file,
            image: a.image,
            video: a.video,
            video_fps: a.video_fps,
            audio: a.audio,
            ref_audio: a.ref_audio,
            output_audio: a.output_audio,
            tts_steps: a.tts_steps,
            json: a.json,
            top_logits: a.top_logits,
            max_tokens: a.max_tokens,
            temperature: a.temperature,
            top_k: a.top_k,
            top_p: a.top_p,
            min_p: a.min_p,
            repetition_penalty: a.repetition_penalty,
            frequency_penalty: a.frequency_penalty,
            presence_penalty: a.presence_penalty,
            seed: a.seed,
            chat: a.chat,
            system: a.system,
            no_thinking: a.no_thinking,
            reasoning_effort: a.reasoning_effort,
            no_preserve_thinking: a.no_preserve_thinking,
            chat_template_kwargs: a.chat_template_kwargs,
            hide_thinking: a.hide_thinking,
            mode: a.mode.to_string(),
            backend: a.backend.to_string(),
            draft_model: a.draft_model,
            mtp: a.mtp,
            mtp_model: a.mtp_model,
            mtp_draft_tokens: a.mtp_draft_tokens,
            tools: a.tools,
            fp8: a.fp8,
            isq: a.isq,
            isq_imatrix: a.isq_imatrix,
            auto_layers: a.auto_layers,
            resident_layers: a.resident_layers,
            experts_dir: a.experts_dir,
            ple_model: a.ple_model,
            ple_offload: a.ple_offload,
            ane: a.ane,
            ane_max_seq_len: a.ane_max_seq_len,
            benchmark: a.benchmark,
            benchmark_iters: a.benchmark_iters,
            benchmark_prompt_tokens: a.benchmark_prompt_tokens,
            profile_layers: a.profile_layers,
            profile_output: a.profile_output,
            kv_quant: a.kv_quant,
            kv_k_bits: a.kv_k_bits,
            kv_v_bits: a.kv_v_bits,
            kv_group_size: a.kv_group_size,
            kv_turboquant: a.kv_turboquant,
            kv_turboquant_preset: a.kv_turboquant_preset.map(crate::cli::value_enum_string),
            kv_quant_preset: a.kv_quant_preset,
            no_kv_quant: a.no_kv_quant,
            kv_qjl: a.kv_qjl,
            detect_repetition: a.detect_repetition,
            ane_weights: a.ane_weights,
            prefill_step_size: a.prefill_step_size,
            stop_token: a.stop_token,
            moe_top_k: a.moe_top_k,
            moe_norm_rescale: a.moe_norm_rescale,
            loop_layers: a.loop_layers,
            expert_cache_mb: a.expert_cache_mb,
            target_ram_gb: a.target_ram_gb,
            pin_expert_cache: a.pin_expert_cache,
            expert_cache_policy: a.expert_cache_policy,
            cache_route: a.cache_route,
            ple_cache_mb: a.ple_cache_mb,
            expert_prefetch: a.expert_prefetch,
            residency_bias: a.residency_bias,
            pld: a.pld,
            pld_draft_tokens: a.pld_draft_tokens,
            adaptive_verify: a.adaptive_verify,
            thinking_budget: a.thinking_budget,
        }
    }
}
