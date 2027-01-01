//! Clap argument struct for `pmetal serve`.

use clap::Args;
use pmetal_core::jobs::ServeSpec;

/// Start an OpenAI- and Anthropic-compatible inference server.
#[derive(Args, Debug)]
pub struct ServeArgs {
    /// The language model: a Hugging Face id or a local path. May be left
    /// out when a media model (--tts-model, --stt-model, --image-model,
    /// --image-gen-model, --music-model, --video-model), --dynamic, --lan,
    /// or --peer is given.
    #[arg(short, long = "model")]
    pub model: Option<String>,

    /// A Qwen3-TTS model (Hugging Face id or local path) to serve on
    /// /v1/audio/speech, beside the language model or alone.
    #[arg(long = "tts-model")]
    pub tts_model: Option<String>,

    /// A voice for a Base speech model to clone at load, as
    /// NAME=RECORDING.wav; repeat for several. A transcript beside the
    /// recording (RECORDING.txt) is read with it.
    #[arg(long = "tts-voice")]
    pub tts_voice: Vec<String>,

    /// Comma-separated allowlist of TTS control tags/directives permitted on
    /// /v1/audio/speech (empty allows all).
    #[arg(long = "allowed-controls", value_delimiter = ',')]
    pub allowed_controls: Vec<String>,

    /// A Qwen3-ASR model (Hugging Face id or local path) to serve on
    /// /v1/audio/transcriptions, beside the other models or alone.
    #[arg(long = "stt-model")]
    pub stt_model: Option<String>,

    /// A Qwen3-ForcedAligner model (Hugging Face id or local path) that times
    /// each word of a transcript (`timestamp_granularities[]=word`). Needs
    /// --stt-model.
    #[arg(long = "stt-aligner")]
    pub stt_aligner: Option<String>,

    /// A Kandinsky ImageSR 2.0 model (Hugging Face id or local path) to serve
    /// warm on /v1/images/upscale.
    #[arg(long = "image-model")]
    pub image_model: Option<String>,

    /// Quantization applied when loading --image-model: none (BF16), q8, q4, mxfp4, or nvfp4
    #[arg(long = "image-quant", default_value = "none", value_parser = ["none", "q8", "q4", "mxfp4", "nvfp4"])]
    pub image_quant: String,

    /// A FLUX.1 model (Hugging Face id or local path) to serve on /v1/images/generations & /v1/images/edits.
    #[arg(long = "image-gen-model")]
    pub image_gen_model: Option<String>,

    /// Quantization applied when loading --image-gen-model: none (BF16), q8, q4, mxfp4, or nvfp4
    #[arg(long = "image-gen-quant", default_value = "q4", value_parser = ["none", "q8", "q4", "mxfp4", "nvfp4"])]
    pub image_gen_quant: String,

    /// An ACE-Music-V1-Flash bundle (Hugging Face id or local path) to serve
    /// warm on /v1/audio/music.
    #[arg(long = "music-model")]
    pub music_model: Option<String>,

    /// Weight precision applied when loading --music-model: 4bit, 8bit, or bf16
    #[arg(long = "music-precision", default_value = "4bit", value_parser = ["4bit", "8bit", "bf16"])]
    pub music_precision: String,

    /// Unload ACE-Music stages sequentially instead of keeping LM+DiT+Decoder resident
    #[arg(long = "music-staged")]
    pub music_staged: bool,

    /// A Wan2.1/Wan2.2 video generation bundle (Hugging Face id or local path) to serve on /v1/videos/generations.
    #[arg(long = "video-model")]
    pub video_model: Option<String>,

    /// Weight precision applied when loading --video-model: q4, q8, bf16, mxfp4, or nvfp4
    #[arg(long = "video-precision", default_value = "q4", value_parser = ["q4", "q8", "bf16", "mxfp4", "nvfp4"])]
    pub video_precision: String,

    /// Stage --video-model components sequentially instead of keeping UMT5+DiT+VAE resident
    #[arg(long = "video-staged")]
    pub video_staged: bool,

    /// Port to listen on
    #[arg(short, long = "port", default_value_t = 8080)]
    pub port: u16,

    /// Host to bind to
    #[arg(long = "host", default_value = "127.0.0.1")]
    pub host: String,

    /// API key clients must send (`Authorization: Bearer <key>` or
    /// `x-api-key: <key>`); repeat for several. The PMETAL_API_KEY environment
    /// variable (comma-separated) sets the same, without the key appearing in
    /// the process list. With none, the server is open: bind it to loopback.
    #[arg(long = "api-key")]
    pub api_key: Vec<String>,

    /// Browser origin whose pages may call the server (CORS), or `*` for
    /// any; repeat for several. Without one, no CORS headers are sent.
    #[arg(long = "cors-origin")]
    pub cors_origin: Vec<String>,

    /// Seconds one request may run before the server ends it (a 504, or an
    /// error frame in a stream); 0 for no limit.
    #[arg(long = "request-timeout", default_value_t = 1800)]
    pub request_timeout: u64,

    /// Megabytes of freed GPU buffers kept for reuse (MLX's buffer cache). A
    /// server holds several models, so it keeps a little; more is a touch
    /// faster, less holds less memory, 0 keeps none.
    #[arg(long = "cache-limit", default_value_t = 256)]
    pub cache_limit: u64,

    /// Context length the server holds per sequence (prompt plus output).
    /// Default: the model's context window (max_position_embeddings, or the
    /// YaRN-stretched length), capped by what the device's memory holds for
    /// the weights plus that much KV cache, and never under 4096.
    #[arg(long = "max-seq-len")]
    pub max_seq_len: Option<usize>,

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

    /// Path to a LoRA adapter directory or safetensors file to serve on top of the base model.
    #[arg(long = "lora")]
    pub lora: Option<String>,

    /// Quantize weights to FP8 E4M3 at load time (~2x memory savings).
    #[arg(long = "fp8")]
    pub fp8: bool,

    /// In-situ quantization mode applied at load time (off, q4, q6, q8, mxfp4,
    /// nvfp4, dynamic-q4, dynamic-q8, auto).
    #[arg(long = "isq")]
    pub isq: Option<String>,

    /// KV cache quantization bits: 8 = q8_0, 4 = q4_0, 0 = fp16.
    #[arg(long = "kv-quant")]
    pub kv_quant: Option<u8>,

    /// Disable KV cache quantization (use fp16 KV cache).
    #[arg(long = "no-kv-quant")]
    pub no_kv_quant: bool,

    /// Quantization group size for KV cache.
    #[arg(long = "kv-group-size", default_value_t = 64)]
    pub kv_group_size: usize,

    /// Enable TurboQuant KV cache compression.
    #[arg(long = "kv-turboquant")]
    pub kv_turboquant: bool,

    /// TurboQuant quality preset: q2_5 or q3_5.
    #[arg(long = "kv-turboquant-preset", value_parser = ["q2_5", "q3_5"])]
    pub kv_turboquant_preset: Option<String>,

    /// Generate on the ANE (Apple Neural Engine) (experimental). A model the
    /// ANE cannot run is an error, not a quiet GPU run.
    #[arg(long = "ane")]
    pub ane: bool,

    /// Largest context (prompt plus output, in tokens) the ANE compiles a
    /// model for. Each request gets the smallest power of two from 512 that
    /// fits it, up to this; a smaller context runs faster.
    #[arg(long = "ane-max-seq-len", default_value_t = 4096)]
    pub ane_max_seq_len: usize,

    /// Draft model (HF id or local path) that speeds decoding up without
    /// changing the output: a Gemma 4 assistant, or a DFlash draft model. The
    /// target model checks every token, so a reply is what the model alone
    /// gives (greedy) or is drawn from the same distribution (sampled). With
    /// --ane, a DFlash draft model drafts on the GPU for the model on the ANE.
    #[arg(long = "draft-model")]
    pub draft_model: Option<String>,

    /// Draft with a Qwen3.5/3.6/3.8 model's own multi-token-prediction head,
    /// the mtp.* weights bundled in the model. Not with --draft-model.
    #[arg(long = "mtp")]
    pub mtp: bool,

    /// Qwen MTP checkpoint directory; defaults to the mtp.* weights bundled
    /// in the model.
    #[arg(long = "mtp-model")]
    pub mtp_model: Option<String>,

    /// Tokens a draft round proposes (default: 3 for MTP, 6 for PLD, the
    /// assistant's own setting, the DFlash block size).
    #[arg(long = "draft-tokens")]
    pub draft_tokens: Option<usize>,

    /// Enable zero-config Prompt Lookup Decoding (n-gram matching over prompt
    /// and generated tokens).
    #[arg(long = "pld")]
    pub pld: bool,

    /// Adaptive verification tree node budget for DFlash --draft-model.
    #[arg(long = "draft-tree-budget")]
    pub draft_tree_budget: Option<usize>,

    /// Enable continuous batching.
    #[arg(long = "continuous-batch")]
    pub continuous_batch: bool,

    /// Maximum concurrent slots when --continuous-batch is set.
    #[arg(long = "cb-max-slots", default_value_t = 8)]
    pub cb_max_slots: usize,

    /// Maximum pending-queue depth when --continuous-batch is set.
    #[arg(long = "cb-max-queue-depth", default_value_t = 256)]
    pub cb_max_queue_depth: usize,

    /// Token block size the continuous-batching admission counts KV memory in.
    #[arg(long = "cb-block-size", default_value_t = 32)]
    pub cb_block_size: usize,

    /// Maximum active token blocks for continuous batching (0 = what the
    /// device can hold beside the model).
    #[arg(long = "cb-max-blocks", default_value_t = 0)]
    pub cb_max_blocks: usize,

    /// Decode each request on its own cache, one forward per request.
    /// Use for comparisons with solo or streamed decoding. The default
    /// fused forward can change logits and greedy choices as requests
    /// join or leave a batch.
    #[arg(long = "cb-exact")]
    pub cb_exact: bool,

    /// Pre-load a named LoRA adapter at startup as NAME=PATH; repeat for several.
    #[arg(long = "adapter")]
    pub adapter: Vec<String>,

    /// Maximum number of LoRA adapters that may be loaded simultaneously.
    #[arg(long = "max-adapters", default_value_t = 32)]
    pub max_adapters: usize,

    /// Asymmetric KV cache key bit width (overrides --kv-quant for keys).
    #[arg(long = "kv-k-bits")]
    pub kv_k_bits: Option<u8>,

    /// Asymmetric KV cache value bit width (overrides --kv-quant for values).
    #[arg(long = "kv-v-bits")]
    pub kv_v_bits: Option<u8>,

    /// Maximum concurrent in-flight HTTP requests.
    #[arg(long = "max-concurrent", default_value_t = 16)]
    pub max_concurrent: usize,

    /// Maximum HTTP request body size in bytes (default: 64 MiB).
    #[arg(long = "max-body-bytes", default_value_t = 67_108_864)]
    pub max_body_bytes: usize,

    /// Maximum choices (`n`) a single completion request may ask for.
    #[arg(long = "max-choices", default_value_t = 16)]
    pub max_choices: usize,

    /// Maximum number of cached KV prefixes (0 disables prefix caching).
    #[arg(long = "prefix-cache-entries")]
    pub prefix_cache_entries: Option<usize>,

    /// Maximum memory budget in MiB for the KV prefix cache (0 = unbounded).
    #[arg(long = "prefix-cache-mb")]
    pub prefix_cache_mb: Option<usize>,

    /// Directory for persistent SSD spillover and warm restarts of KV/recurrent
    /// prefix caches.
    #[arg(long = "prefix-cache-disk")]
    pub prefix_cache_disk: Option<String>,

    /// Maximum SSD disk budget in MiB for persisted prefix caches (default: 8192).
    #[arg(long = "prefix-cache-disk-mb")]
    pub prefix_cache_disk_mb: Option<usize>,

    /// Disaggregated prefill/decode role for multi-Mac serving.
    #[arg(long = "pd-role", default_value = "standalone", value_parser = ["standalone", "prefill", "decode"])]
    pub pd_role: String,

    /// Bind address (HOST:PORT) for the disaggregated prefill KV server (--pd-role prefill).
    #[arg(long = "prefill-bind")]
    pub prefill_bind: Option<String>,

    /// Prefill peer address (HOST:PORT) for disaggregated decode (--pd-role decode).
    #[arg(long = "prefill-peer")]
    pub prefill_peer: Option<String>,

    /// Wire codec for disaggregated KV transfer (raw, symmetric_int8).
    #[arg(long = "kv-codec", default_value = "raw", value_parser = ["raw", "symmetric_int8"])]
    pub kv_codec: String,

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

    /// Dynamically adjust DFlash speculative draft width from acceptance rate.
    #[arg(long = "adaptive-verify")]
    pub adaptive_verify: bool,

    /// Maximum resident models kept in the dynamic multi-model LRU pool.
    #[arg(long = "max-models", default_value_t = 2)]
    pub max_models: usize,

    /// Run in dynamic daemon mode without preloading a startup model.
    #[arg(long = "dynamic")]
    pub dynamic: bool,

    /// Distributed execution mode (`tensor` for multi-Mac tensor parallelism).
    #[arg(long = "dist", value_parser = ["tensor"])]
    pub dist: Option<String>,

    /// Static LAN peer (`NAME=URL`, e.g. `studio=http://mac-studio.local:8080`) for `model@peer`.
    #[arg(long = "peer")]
    pub peer: Vec<String>,

    /// Enable automatic LAN peer discovery and `<model>@<peer>` aggregation.
    #[arg(long = "lan")]
    pub lan: bool,

    /// Enable live web retrieval when requests supply `web_search_options`.
    #[arg(long = "web-search")]
    pub web_search: bool,

    /// Validate a JSON request payload offline without loading model weights,
    /// print the structured JSON validation report, and exit (0 = valid, 2 = invalid).
    #[arg(long = "check-request")]
    pub check_request: Option<String>,

    /// Speculative decoding strategy (`auto`, `off`, `mtp`, `pld`).
    /// Defaults to `auto` pairing (bundled MTP head or zero-config PLD).
    #[arg(long = "speculate", value_parser = ["auto", "off", "mtp", "pld"])]
    pub speculate: Option<String>,

    /// Disable the compact live 24-bit TrueColor Braille stderr HUD.
    #[arg(long = "plain")]
    pub plain: bool,
}

impl ServeArgs {
    /// The spec these flags describe, and the API keys, which stay out of it:
    /// a spec becomes a command line (the MCP server's, the TUI's), and a key
    /// on a command line shows in every process list.
    pub fn into_spec(self) -> (ServeSpec, Vec<String>) {
        let spec = ServeSpec {
            model: self.model.unwrap_or_default(),
            tts_model: self.tts_model,
            tts_voice: self.tts_voice,
            allowed_controls: self.allowed_controls,
            stt_model: self.stt_model,
            stt_aligner: self.stt_aligner,
            image_model: self.image_model,
            image_quant: self.image_quant,
            image_gen_model: self.image_gen_model,
            image_gen_quant: self.image_gen_quant,
            music_model: self.music_model,
            music_precision: self.music_precision,
            music_staged: self.music_staged,
            video_model: self.video_model,
            video_precision: self.video_precision,
            video_staged: self.video_staged,
            host: self.host,
            port: self.port,
            cors_origin: self.cors_origin,
            request_timeout: self.request_timeout,
            cache_limit: self.cache_limit,
            max_seq_len: self.max_seq_len,
            auto_layers: self.auto_layers,
            resident_layers: self.resident_layers,
            experts_dir: self.experts_dir,
            ple_model: self.ple_model,
            ple_offload: self.ple_offload,
            lora: self.lora,
            fp8: self.fp8,
            isq: self.isq,
            kv_quant: self.kv_quant,
            no_kv_quant: self.no_kv_quant,
            kv_group_size: self.kv_group_size,
            kv_turboquant: self.kv_turboquant,
            kv_turboquant_preset: self.kv_turboquant_preset,
            ane: self.ane,
            ane_max_seq_len: self.ane_max_seq_len,
            draft_model: self.draft_model,
            mtp: self.mtp,
            mtp_model: self.mtp_model,
            draft_tokens: self.draft_tokens,
            pld: self.pld,
            speculate: self.speculate,
            draft_tree_budget: self.draft_tree_budget,
            continuous_batch: self.continuous_batch,
            cb_max_slots: self.cb_max_slots,
            cb_max_queue_depth: self.cb_max_queue_depth,
            cb_block_size: self.cb_block_size,
            cb_max_blocks: self.cb_max_blocks,
            cb_exact: self.cb_exact,
            adapter: self.adapter,
            max_adapters: self.max_adapters,
            kv_k_bits: self.kv_k_bits,
            kv_v_bits: self.kv_v_bits,
            max_concurrent: self.max_concurrent,
            max_body_bytes: self.max_body_bytes,
            max_choices: self.max_choices,
            prefix_cache_entries: self.prefix_cache_entries,
            prefix_cache_mb: self.prefix_cache_mb,
            prefix_cache_disk: self.prefix_cache_disk,
            prefix_cache_disk_mb: self.prefix_cache_disk_mb,
            pd_role: self.pd_role,
            prefill_bind: self.prefill_bind,
            prefill_peer: self.prefill_peer,
            kv_codec: self.kv_codec,
            moe_top_k: self.moe_top_k,
            moe_norm_rescale: self.moe_norm_rescale,
            loop_layers: self.loop_layers,
            expert_cache_mb: self.expert_cache_mb,
            target_ram_gb: self.target_ram_gb,
            pin_expert_cache: self.pin_expert_cache,
            expert_cache_policy: self.expert_cache_policy,
            cache_route: self.cache_route,
            ple_cache_mb: self.ple_cache_mb,
            expert_prefetch: self.expert_prefetch,
            residency_bias: self.residency_bias,
            adaptive_verify: self.adaptive_verify,
            max_models: self.max_models,
            dynamic: self.dynamic,
            dist: self.dist,
            peer: self.peer,
            lan: self.lan,
            web_search: self.web_search,
            check_request: self.check_request,
        };
        (spec, self.api_key)
    }
}
