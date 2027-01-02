//! `pmetal serve` — OpenAI-compatible inference server.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal serve`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "Serve", subcommand = "serve")]
#[serde(rename_all = "snake_case")]
pub struct ServeSpec {
    /// The language model, embedding model, reranker or decision model. Empty
    /// for a server of speech models only ([`tts_model`](Self::tts_model),
    /// [`stt_model`](Self::stt_model)).
    #[job(
        label = "Model",
        group = "Model",
        argv = "--model",
        kind = "model_picker",
        accepts = "serve",
        help = "Language model, encoder, reranker or decision model. Optional with a media model, --dynamic, --lan or --peer"
    )]
    #[serde(default)]
    pub model: String,

    /// A text-to-speech model served on `/v1/audio/speech`, beside the
    /// language model or alone.
    #[job(
        label = "Speech Model",
        group = "Model",
        argv = "--tts-model",
        kind = "model_picker",
        accepts = "tts",
        help = "A Qwen3-TTS or Kokoro-82M model to serve on /v1/audio/speech"
    )]
    #[serde(default)]
    pub tts_model: Option<String>,

    /// Voices a Base speech model clones at load, as `NAME=RECORDING.wav`;
    /// a transcript beside the recording (`RECORDING.txt`) is read with it.
    #[job(
        label = "Cloned Voices",
        group = "Model",
        argv = "--tts-voice",
        repeat,
        visible_when = "tts_model != \"\"",
        help = "A voice for a Base speech model to clone at load: NAME=RECORDING.wav (RECORDING.txt beside it, if any, is what it says)"
    )]
    #[serde(default)]
    pub tts_voice: Vec<String>,

    /// Allowlist of TTS control tags / delivery directives permitted on
    /// `/v1/audio/speech` (empty allows all).
    #[job(
        label = "Allowed TTS Controls (csv)",
        group = "Model",
        argv = "--allowed-controls",
        csv,
        visible_when = "tts_model != \"\"",
        help = "Comma-separated allowlist of TTS control tags/directives permitted on /v1/audio/speech (empty allows all)"
    )]
    #[serde(default)]
    pub allowed_controls: Vec<String>,

    /// A speech-to-text model served on `/v1/audio/transcriptions`, beside
    /// the other models or alone.
    #[job(
        label = "Transcription Model",
        group = "Model",
        argv = "--stt-model",
        kind = "model_picker",
        accepts = "asr",
        help = "A Qwen3-ASR, Cohere Transcribe, Whisper, or FishOmni model to serve on /v1/audio/transcriptions"
    )]
    #[serde(default)]
    pub stt_model: Option<String>,

    /// A forced aligner that times each word of a transcript, for
    /// `timestamp_granularities[]=word`.
    #[job(
        label = "Word Aligner",
        group = "Model",
        argv = "--stt-aligner",
        kind = "model_picker",
        accepts = "aligner",
        visible_when = "stt_model != \"\"",
        help = "A Qwen3-ForcedAligner model, which times each word of a transcript; needs --stt-model"
    )]
    #[serde(default)]
    pub stt_aligner: Option<String>,

    /// An image super-resolution model (Kandinsky ImageSR 2.0) served on `/v1/images/upscale`.
    #[job(
        label = "Image Model",
        group = "Model",
        argv = "--image-model",
        kind = "model_picker",
        accepts = "image_sr",
        help = "A Kandinsky ImageSR 2.0 bundle to serve warm on /v1/images/upscale"
    )]
    #[serde(default)]
    pub image_model: Option<String>,

    /// Quantization applied when loading `--image-model`.
    #[job(
        label = "Image Quantization",
        group = "Model",
        argv = "--image-quant",
        kind = "enum",
        enum_options = ["none", "q8", "q4", "mxfp4", "nvfp4"],
        default = "none",
        visible_when = "image_model != \"\"",
        help = "Transformer block quantization for --image-model (none, q8, q4, mxfp4, nvfp4)"
    )]
    #[serde(default = "default_image_quant")]
    pub image_quant: String,

    /// A FLUX.1 text-to-image / image-editing bundle served on `/v1/images/generations` & `/v1/images/edits`.
    #[job(
        label = "Image Gen Model",
        group = "Model",
        argv = "--image-gen-model",
        kind = "model_picker",
        accepts = "image_gen",
        help = "A FLUX.1 Diffusers or GGUF bundle to serve warm on /v1/images/generations and /v1/images/edits"
    )]
    #[serde(default)]
    pub image_gen_model: Option<String>,

    /// Quantization applied when loading `--image-gen-model`.
    #[job(
        label = "Image Gen Quantization",
        group = "Model",
        argv = "--image-gen-quant",
        kind = "enum",
        enum_options = ["none", "q8", "q4", "mxfp4", "nvfp4"],
        default = "q4",
        visible_when = "image_gen_model != \"\"",
        help = "Quantization applied when loading --image-gen-model (none, q8, q4, mxfp4, nvfp4)"
    )]
    #[serde(default = "default_video_precision")]
    pub image_gen_quant: String,

    /// A text-to-song music model (ACE-Music-V1-Flash) served on `/v1/audio/music`.
    #[job(
        label = "Music Model",
        group = "Model",
        argv = "--music-model",
        kind = "model_picker",
        accepts = "music",
        help = "An ACE-Music bundle to serve warm on /v1/audio/music"
    )]
    #[serde(default)]
    pub music_model: Option<String>,

    /// Weight precision applied when loading `--music-model`.
    #[job(
        label = "Music Precision",
        group = "Model",
        argv = "--music-precision",
        kind = "enum",
        enum_options = ["4bit", "8bit", "bf16"],
        default = "4bit",
        visible_when = "music_model != \"\"",
        help = "LM and DiT text encoder precision for --music-model (4bit, 8bit, bf16)"
    )]
    #[serde(default = "default_music_precision")]
    pub music_precision: String,

    /// Unload LM between stages when running `--music-model`.
    #[job(
        label = "Music Staged",
        group = "Model",
        argv = "--music-staged",
        flag,
        visible_when = "music_model != \"\"",
        help = "Unload ACE-Music stages sequentially instead of keeping all components resident"
    )]
    #[serde(default)]
    pub music_staged: bool,

    /// A Wan2.1/Wan2.2 video generation bundle served on `/v1/videos/generations`.
    #[job(
        label = "Video Model",
        group = "Model",
        argv = "--video-model",
        kind = "model_picker",
        accepts = "video",
        help = "A Wan2.2/Wan2.1 Diffusers bundle to serve on /v1/videos/generations"
    )]
    #[serde(default)]
    pub video_model: Option<String>,

    /// Weight precision applied when loading `--video-model`.
    #[job(
        label = "Video Precision",
        group = "Model",
        argv = "--video-precision",
        kind = "enum",
        enum_options = ["q4", "q8", "bf16", "mxfp4", "nvfp4"],
        default = "q4",
        visible_when = "video_model != \"\"",
        help = "On-load quantization for --video-model UMT5 and DiT weights"
    )]
    #[serde(default = "default_video_precision")]
    pub video_precision: String,

    /// Stage `--video-model` components sequentially instead of keeping all resident.
    #[job(
        label = "Video Staged",
        group = "Model",
        argv = "--video-staged",
        flag,
        visible_when = "video_model != \"\"",
        help = "Stage UMT5, transformer(s), and VAE sequentially when serving --video-model"
    )]
    #[serde(default)]
    pub video_staged: bool,

    #[job(
        label = "Host",
        group = "Server",
        argv = "--host",
        default = "127.0.0.1",
        always
    )]
    #[serde(default = "default_host")]
    pub host: String,

    #[job(
        label = "Port",
        group = "Server",
        argv = "--port",
        min = 1,
        max = 65535,
        default_int = 8080
    )]
    #[serde(default = "default_port")]
    pub port: u16,

    #[job(
        label = "CORS Origins",
        group = "Server",
        argv = "--cors-origin",
        repeat,
        help = "Browser origins whose pages may call the server, or * for any; none sends no CORS headers"
    )]
    #[serde(default)]
    pub cors_origin: Vec<String>,

    #[job(
        label = "Request Timeout (s)",
        group = "Server",
        argv = "--request-timeout",
        min = 0,
        max = 604_800,
        default_int = 1800,
        help = "Seconds one request may run before the server ends it; 0 for no limit"
    )]
    #[serde(default = "default_request_timeout")]
    pub request_timeout: u64,

    /// Megabytes of freed GPU buffers kept for reuse. A server holds several
    /// models, so it keeps a little; 0 keeps none.
    #[job(
        label = "Buffer Cache (MB)",
        group = "Server",
        argv = "--cache-limit",
        min = 0,
        max = 1_048_576,
        default_int = 256,
        help = "MB of freed GPU buffers kept for reuse; more is a touch faster, less holds less memory"
    )]
    #[serde(default = "default_cache_limit")]
    pub cache_limit: u64,

    #[job(
        label = "Max Seq Len",
        group = "Inference",
        argv = "--max-seq-len",
        min = 256,
        max = 4_194_304,
        help = "Default: the model's context window, capped by device memory"
    )]
    #[serde(default)]
    pub max_seq_len: Option<usize>,

    #[job(
        label = "Automatic decoder residency",
        group = "Model",
        argv = "--auto-layers",
        flag,
        default_bool = false,
        help = "Fit the model to memory and stream dense layers or routed MoE experts as needed"
    )]
    #[serde(default)]
    pub auto_layers: bool,

    #[job(
        label = "Resident decoder layers",
        group = "Model",
        argv = "--resident-layers",
        visible_when = "auto_layers == false",
        help = "Keep this many initial dense decoder layers in memory and stream the rest from safetensors"
    )]
    #[serde(default)]
    pub resident_layers: Option<usize>,

    #[job(
        label = "Experts Dir",
        group = "Model",
        argv = "--experts-dir",
        kind = "path",
        visible_when = "model.moe"
    )]
    #[serde(default)]
    pub experts_dir: Option<String>,

    #[job(
        label = "PLE Donor Model",
        group = "Model",
        argv = "--ple-model",
        kind = "model_picker",
        accepts = "ple_donor",
        visible_when = "model.ple",
        help = "Checkpoint (HF id or local path) supplying higher-precision PLE / n-gram weights for Gemma 4 or Qwen4-Exp"
    )]
    #[serde(default)]
    pub ple_model: Option<String>,

    #[job(
        label = "PLE Offload",
        group = "Model",
        argv = "--ple-offload",
        kind = "enum",
        enum_options = ["auto", "off", "on", "disable"],
        default = "auto",
        visible_when = "model.ple",
        help = "Stream or drop PLE / n-gram tables (auto = offload when > 2 GiB, disable = drop)"
    )]
    #[serde(default = "default_ple_offload")]
    pub ple_offload: String,

    #[job(
        label = "LoRA Adapter",
        group = "Model",
        argv = "--lora",
        kind = "path",
        help = "LoRA adapter directory or weights file to serve on top of the base model"
    )]
    #[serde(default)]
    pub lora: Option<String>,

    /// Hot-swap LoRA adapters to pre-register at startup, as `NAME=PATH`.
    #[job(
        label = "Multi-LoRA Adapters",
        group = "Model",
        argv = "--adapter",
        repeat,
        help = "Pre-register a hot-swap LoRA adapter at startup as NAME=PATH (served when model=NAME or base:NAME)"
    )]
    #[serde(default)]
    pub adapter: Vec<String>,

    /// Maximum number of hot-swap LoRA adapters kept loaded simultaneously.
    #[job(
        label = "Max Loaded Adapters",
        group = "Model",
        argv = "--max-adapters",
        min = 1,
        max = 256,
        default_int = 32,
        visible_when = "adapter != '' || lora != ''",
        help = "Maximum hot-swap LoRA adapters kept loaded in the adapter registry"
    )]
    #[serde(default = "default_max_adapters")]
    pub max_adapters: usize,

    #[job(
        label = "FP8 Weights",
        group = "Quantization",
        argv = "--fp8",
        flag,
        default_bool = false
    )]
    #[serde(default)]
    pub fp8: bool,

    #[job(
        label = "In-Situ Quantization",
        group = "Quantization",
        argv = "--isq",
        help = "off, q4, q6, q8, mxfp4, nvfp4, dynamic-q4, dynamic-q8, or auto"
    )]
    #[serde(default)]
    pub isq: Option<String>,

    #[job(
        label = "KV Cache Bits",
        group = "Quantization",
        argv = "--kv-quant",
        visible_when = "no_kv_quant == false",
        help = "8 / 4 / 0 (fp16); omit for auto"
    )]
    #[serde(default)]
    pub kv_quant: Option<u8>,

    #[job(
        label = "KV K Bits",
        group = "Quantization",
        argv = "--kv-k-bits",
        visible_when = "no_kv_quant == false"
    )]
    #[serde(default)]
    pub kv_k_bits: Option<u8>,

    #[job(
        label = "KV V Bits",
        group = "Quantization",
        argv = "--kv-v-bits",
        visible_when = "no_kv_quant == false"
    )]
    #[serde(default)]
    pub kv_v_bits: Option<u8>,

    #[job(
        label = "Disable KV Quant",
        group = "Quantization",
        argv = "--no-kv-quant",
        flag,
        default_bool = false
    )]
    #[serde(default)]
    pub no_kv_quant: bool,

    #[job(
        label = "KV Group Size",
        group = "Quantization",
        argv = "--kv-group-size",
        default_int = 64,
        visible_when = "no_kv_quant == false"
    )]
    #[serde(default = "default_kv_group_size")]
    pub kv_group_size: usize,

    #[job(
        label = "TurboQuant KV",
        group = "Quantization",
        argv = "--kv-turboquant",
        flag,
        default_bool = false,
        visible_when = "no_kv_quant == false"
    )]
    #[serde(default)]
    pub kv_turboquant: bool,

    #[job(
        label = "TurboQuant Preset",
        group = "Quantization",
        argv = "--kv-turboquant-preset",
        kind = "enum",
        enum_options = ["q2_5", "q3_5"],
        visible_when = "no_kv_quant == false && kv_turboquant == true"
    )]
    #[serde(default)]
    pub kv_turboquant_preset: Option<String>,

    #[job(
        label = "Use ANE",
        group = "Compute",
        argv = "--ane",
        flag,
        default_bool = false,
        visible_when = "model.ane"
    )]
    #[serde(default)]
    pub ane: bool,

    #[job(
        label = "ANE Max Context",
        group = "Compute",
        argv = "--ane-max-seq-len",
        default_int = 4096,
        visible_when = "ane == true"
    )]
    #[serde(default = "default_ane_max_seq_len")]
    pub ane_max_seq_len: usize,

    #[job(
        label = "Draft Model",
        group = "Speculative decoding",
        argv = "--draft-model",
        kind = "model_picker",
        accepts = "drafter",
        help = "A draft model that speeds decoding up without changing the output: a Gemma 4 assistant, or a DFlash draft model (with --ane, DFlash only)"
    )]
    #[serde(default)]
    pub draft_model: Option<String>,

    #[job(
        label = "Qwen MTP",
        group = "Speculative decoding",
        argv = "--mtp",
        flag,
        default_bool = false,
        visible_when = "model.mtp",
        help = "Draft with a Qwen3.5/3.6/3.8 model's multi-token-prediction head (the mtp.* weights bundled in the model)"
    )]
    #[serde(default)]
    pub mtp: bool,

    #[job(
        label = "MTP Checkpoint",
        group = "Speculative decoding",
        argv = "--mtp-model",
        kind = "path",
        visible_when = "model.mtp || mtp == true",
        help = "Qwen MTP checkpoint directory; defaults to the mtp.* weights bundled in the model"
    )]
    #[serde(default)]
    pub mtp_model: Option<String>,

    #[job(
        label = "Draft Tokens",
        group = "Speculative decoding",
        argv = "--draft-tokens",
        min = 1,
        max = 32,
        visible_when = "draft_model != '' || mtp == true || pld == true || (speculate != '' && speculate != off)",
        help = "Tokens a draft round proposes (default: 3 for MTP, 6 for PLD, the assistant's own setting, the DFlash block size)"
    )]
    #[serde(default)]
    pub draft_tokens: Option<usize>,

    #[job(
        label = "Prompt Lookup",
        group = "Speculative decoding",
        argv = "--pld",
        flag,
        default_bool = false,
        help = "Enable zero-config Prompt Lookup Decoding (n-gram matching over prompt and generated tokens)"
    )]
    #[serde(default)]
    pub pld: bool,

    #[job(
        label = "Speculate",
        group = "Speculative decoding",
        argv = "--speculate",
        kind = "enum",
        enum_options = ["auto", "off", "mtp", "pld"],
        help = "Speculative decoding strategy (auto, off, mtp, pld)"
    )]
    #[serde(default)]
    pub speculate: Option<String>,

    #[job(
        label = "Draft Tree Budget",
        group = "Speculative decoding",
        argv = "--draft-tree-budget",
        min = 1,
        max = 64,
        visible_when = "draft_model != ''",
        help = "Adaptive verification tree node budget for DFlash --draft-model (e.g. 12)"
    )]
    #[serde(default)]
    pub draft_tree_budget: Option<usize>,

    #[job(
        label = "Continuous Batch",
        group = "Server",
        argv = "--continuous-batch",
        flag,
        default_bool = false
    )]
    #[serde(default)]
    pub continuous_batch: bool,

    #[job(
        label = "CB Max Slots",
        group = "Server",
        argv = "--cb-max-slots",
        min = 1,
        max = 1024,
        default_int = 8,
        visible_when = "continuous_batch == true"
    )]
    #[serde(default = "default_cb_slots")]
    pub cb_max_slots: usize,

    #[job(
        label = "CB Queue Depth",
        group = "Server",
        argv = "--cb-max-queue-depth",
        min = 1,
        max = 65535,
        default_int = 256,
        visible_when = "continuous_batch == true"
    )]
    #[serde(default = "default_cb_queue")]
    pub cb_max_queue_depth: usize,

    #[job(
        label = "CB Block Size",
        group = "Server",
        argv = "--cb-block-size",
        min = 1,
        max = 1048576,
        default_int = 32,
        visible_when = "continuous_batch == true"
    )]
    #[serde(default = "default_cb_block_size")]
    pub cb_block_size: usize,

    #[job(
        label = "CB Max Blocks",
        group = "Server",
        argv = "--cb-max-blocks",
        min = 0,
        max = 1048576,
        default_int = 0,
        visible_when = "continuous_batch == true"
    )]
    #[serde(default)]
    pub cb_max_blocks: usize,

    #[job(
        label = "CB Exact",
        group = "Server",
        argv = "--cb-exact",
        flag,
        default_bool = false,
        visible_when = "continuous_batch == true"
    )]
    #[serde(default)]
    pub cb_exact: bool,

    #[job(
        label = "Max Concurrent Requests",
        group = "Server",
        argv = "--max-concurrent",
        min = 1,
        max = 1024,
        default_int = 16
    )]
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,

    #[job(
        label = "Max Request Body (bytes)",
        group = "Server",
        argv = "--max-body-bytes",
        min = 1024,
        max = 1_073_741_824,
        default_int = 67_108_864
    )]
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,

    #[job(
        label = "Max Choices (n)",
        group = "Server",
        argv = "--max-choices",
        min = 1,
        max = 128,
        default_int = 16
    )]
    #[serde(default = "default_max_choices")]
    pub max_choices: usize,

    #[job(
        label = "Prefix Cache Entries",
        group = "Server",
        argv = "--prefix-cache-entries",
        min = 0,
        max = 100_000,
        help = "Maximum cached prompt prefixes (0 disables prefix caching)"
    )]
    #[serde(default)]
    pub prefix_cache_entries: Option<usize>,

    #[job(
        label = "Prefix Cache (MB)",
        group = "Server",
        argv = "--prefix-cache-mb",
        min = 0,
        max = 1_048_576,
        help = "Maximum GPU memory budget for cached prompt prefixes in MB"
    )]
    #[serde(default)]
    pub prefix_cache_mb: Option<usize>,

    #[job(
        label = "Prefix Cache Disk Dir",
        group = "Server",
        argv = "--prefix-cache-disk",
        kind = "path",
        help = "Directory for persistent SSD spillover and warm restarts of KV/recurrent prefix caches"
    )]
    #[serde(default)]
    pub prefix_cache_disk: Option<String>,

    #[job(
        label = "Prefix Cache Disk (MB)",
        group = "Server",
        argv = "--prefix-cache-disk-mb",
        min = 1,
        max = 10_485_760,
        visible_when = "prefix_cache_disk != ''",
        help = "Maximum SSD disk budget in MiB for persisted prefix caches (default: 8192)"
    )]
    #[serde(default)]
    pub prefix_cache_disk_mb: Option<usize>,

    #[job(
        label = "Disaggregated Role",
        group = "Cluster",
        argv = "--pd-role",
        kind = "enum",
        enum_options = ["standalone", "prefill", "decode"],
        default = "standalone",
        help = "Disaggregated prefill/decode role for multi-Mac clusters"
    )]
    #[serde(default = "default_pd_role")]
    pub pd_role: String,

    #[job(
        label = "Prefill Bind Addr",
        group = "Cluster",
        argv = "--prefill-bind",
        visible_when = "pd_role == prefill",
        help = "Listen address for the disaggregated KV stream server (e.g. 0.0.0.0:9090; used with --pd-role prefill)"
    )]
    #[serde(default)]
    pub prefill_bind: Option<String>,

    #[job(
        label = "Prefill Peer Addr",
        group = "Cluster",
        argv = "--prefill-peer",
        visible_when = "pd_role == decode",
        help = "Prefill server address to pull KV caches from (e.g. 192.168.1.10:9090; used with --pd-role decode)"
    )]
    #[serde(default)]
    pub prefill_peer: Option<String>,

    #[job(
        label = "KV Wire Codec",
        group = "Cluster",
        argv = "--kv-codec",
        kind = "enum",
        enum_options = ["raw", "symmetric_int8"],
        default = "raw",
        visible_when = "pd_role != standalone && pd_role != ''",
        help = "Wire codec for disaggregated KV transfers (raw or symmetric_int8)"
    )]
    #[serde(default = "default_kv_codec")]
    pub kv_codec: String,

    #[job(
        label = "MoE Top-k Override",
        group = "Model",
        argv = "--moe-top-k",
        min = 1,
        max = 256,
        visible_when = "model.moe",
        help = "Override active MoE experts per token (e.g. 16 to expand Qwen4-35B-A3B from k=8)"
    )]
    #[serde(default)]
    pub moe_top_k: Option<usize>,

    #[job(
        label = "MoE Norm Rescale (WYN)",
        group = "Model",
        argv = "--moe-norm-rescale",
        flag,
        default_bool = false,
        visible_when = "model.moe && moe_top_k != ''",
        help = "Scale MoE routing weights by sum(top-r)/sum(top-k_train) (Watch Your Norms Eq. 4)"
    )]
    #[serde(default)]
    pub moe_norm_rescale: bool,

    #[job(
        label = "Looped Depth Layers",
        group = "Model",
        argv = "--loop-layers",
        visible_when = "model.looped_depth",
        help = "Loop middle decoder layers START-END:PASSES[@THRESHOLD] (e.g. 12-27:2 or 12-27:3@0.15) or path to a loop adapter"
    )]
    #[serde(default)]
    pub loop_layers: Option<String>,

    #[job(
        label = "Expert Cache (MB)",
        group = "Model",
        argv = "--expert-cache-mb",
        min = 0,
        max = 1_048_576,
        visible_when = "model.moe",
        help = "Host RAM cache budget in MiB for offloaded MoE experts (auto-planned if unset)"
    )]
    #[serde(default)]
    pub expert_cache_mb: Option<usize>,

    #[job(
        label = "Target RAM Ceiling (GiB)",
        group = "Model",
        argv = "--target-ram-gb",
        min = 0.001,
        max = 2048.0,
        help = "Unified memory budget in GiB for automatic residency or MoE offload"
    )]
    #[serde(default)]
    pub target_ram_gb: Option<f64>,

    #[job(
        label = "Pin Expert Cache",
        group = "Model",
        argv = "--pin-expert-cache",
        flag,
        default_bool = false,
        visible_when = "model.moe",
        help = "Lock the host RAM expert cache arena with mlock to prevent swap eviction"
    )]
    #[serde(default)]
    pub pin_expert_cache: bool,

    #[job(
        label = "Expert Cache Policy",
        group = "Model",
        argv = "--expert-cache-policy",
        kind = "enum",
        enum_options = ["slru", "lfu", "lru", "expected-reuse"],
        visible_when = "model.moe",
        help = "Eviction policy for the offloaded expert cache (slru, lfu, lru, or expected-reuse; default slru)"
    )]
    #[serde(default)]
    pub expert_cache_policy: Option<String>,

    #[job(
        label = "Cache-Aware MoE Routing",
        group = "Model",
        argv = "--cache-route",
        flag,
        default_bool = false,
        visible_when = "model.moe",
        help = "Opt-in cache-aware MoE routing preferring resident experts past top-J (default off)"
    )]
    #[serde(default)]
    pub cache_route: bool,

    #[job(
        label = "PLE Row Cache (MiB)",
        group = "Model",
        argv = "--ple-cache-mb",
        min = 0,
        visible_when = "model.ple && ple_offload != off && ple_offload != disable",
        help = "Bounded direct-mapped MiB cache for disk-backed PLE/Engram embedding rows (0 disables)"
    )]
    #[serde(default)]
    pub ple_cache_mb: Option<u32>,

    #[job(
        label = "Expert Prefetch",
        group = "Model",
        argv = "--expert-prefetch",
        kind = "enum",
        enum_options = ["auto", "on", "off"],
        default = "auto",
        visible_when = "model.moe",
        help = "Async background MoE expert SSD prefetch policy (auto = enable on >=200 GB/s UMA and >=2.5 GB/s SSD)"
    )]
    #[serde(default = "default_expert_prefetch")]
    pub expert_prefetch: String,

    #[job(
        label = "MoE Residency Bias",
        group = "Model",
        argv = "--residency-bias",
        min = 0.0,
        max = 10.0,
        visible_when = "model.moe",
        help = "Additive router logit bonus for RAM-cached experts during selection (0 disables)"
    )]
    #[serde(default)]
    pub residency_bias: Option<f32>,

    #[job(
        label = "Adaptive Verify Width",
        group = "Speculative",
        argv = "--adaptive-verify",
        flag,
        default_bool = false,
        visible_when = "draft_model != ''",
        help = "Dynamically adjust DFlash speculative draft width from acceptance rate"
    )]
    #[serde(default)]
    pub adaptive_verify: bool,

    /// Maximum resident models kept in the dynamic multi-model LRU pool.
    #[job(
        label = "Max Pool Models",
        group = "Serving",
        argv = "--max-models",
        default_int = 2,
        min = 1,
        max = 16,
        visible_when = "dynamic == true",
        help = "Maximum resident LLMs kept in the dynamic LRU pool before eviction"
    )]
    #[serde(default = "default_max_models")]
    pub max_models: usize,

    /// Run in dynamic daemon mode without preloading a startup model.
    #[job(
        label = "Dynamic Multi-Model",
        group = "Serving",
        argv = "--dynamic",
        flag,
        default_bool = false,
        help = "Start without --model and lazy-load local cached models on demand"
    )]
    #[serde(default)]
    pub dynamic: bool,

    /// Distributed execution mode (tensor).
    #[job(
        label = "Distributed Strategy",
        group = "Cluster",
        argv = "--dist",
        kind = "enum",
        enum_options = ["tensor"],
        help = "Distributed parallel strategy across connected cluster ranks (tensor)"
    )]
    #[serde(default)]
    pub dist: Option<String>,

    /// Static LAN peers (NAME=URL) for transparent `<model>@<peer>` routing.
    #[job(
        label = "LAN Peers",
        group = "Cluster",
        argv = "--peer",
        repeat,
        help = "Remote peer as NAME=http://HOST:PORT for transparent model@peer routing"
    )]
    #[serde(default)]
    pub peer: Vec<String>,

    /// Enable automatic LAN multicast discovery & `<model>@<peer>` aggregation.
    #[job(
        label = "LAN Discovery",
        group = "Cluster",
        argv = "--lan",
        flag,
        default_bool = false,
        help = "Broadcast local models and discover LAN peers for model@peer serving"
    )]
    #[serde(default)]
    pub lan: bool,

    /// Allow `web_search_options` in `/v1/chat/completions`.
    #[job(
        label = "Web Search",
        group = "Serving",
        argv = "--web-search",
        flag,
        default_bool = false,
        help = "Enable web_search_options live retrieval in chat completions"
    )]
    #[serde(default)]
    pub web_search: bool,

    /// Validate a request JSON file offline without loading model weights,
    /// print the structured JSON report, and exit (`0` valid, `2` invalid).
    #[job(
        label = "Check Request",
        group = "Server",
        argv = "--check-request",
        kind = "path",
        help = "Validate a JSON request payload offline without loading model weights and exit (0 = valid, 2 = invalid)"
    )]
    #[serde(default)]
    pub check_request: Option<String>,
}

impl Default for ServeSpec {
    fn default() -> Self {
        Self {
            model: String::new(),
            tts_model: None,
            tts_voice: Vec::new(),
            allowed_controls: Vec::new(),
            stt_model: None,
            stt_aligner: None,
            image_model: None,
            image_quant: default_image_quant(),
            image_gen_model: None,
            image_gen_quant: default_video_precision(),
            music_model: None,
            music_precision: default_music_precision(),
            music_staged: false,
            video_model: None,
            video_precision: default_video_precision(),
            video_staged: false,
            host: default_host(),
            port: default_port(),
            cors_origin: Vec::new(),
            request_timeout: default_request_timeout(),
            cache_limit: default_cache_limit(),
            max_seq_len: None,
            auto_layers: false,
            resident_layers: None,
            experts_dir: None,
            ple_model: None,
            ple_offload: default_ple_offload(),
            lora: None,
            adapter: Vec::new(),
            max_adapters: default_max_adapters(),
            fp8: false,
            isq: None,
            kv_quant: None,
            kv_k_bits: None,
            kv_v_bits: None,
            no_kv_quant: false,
            kv_group_size: default_kv_group_size(),
            kv_turboquant: false,
            kv_turboquant_preset: None,
            ane: false,
            ane_max_seq_len: default_ane_max_seq_len(),
            draft_model: None,
            mtp: false,
            mtp_model: None,
            draft_tokens: None,
            pld: false,
            speculate: None,
            draft_tree_budget: None,
            continuous_batch: false,
            cb_max_slots: default_cb_slots(),
            cb_max_queue_depth: default_cb_queue(),
            cb_block_size: default_cb_block_size(),
            cb_max_blocks: 0,
            cb_exact: false,
            max_concurrent: default_max_concurrent(),
            max_body_bytes: default_max_body_bytes(),
            max_choices: default_max_choices(),
            prefix_cache_entries: None,
            prefix_cache_mb: None,
            prefix_cache_disk: None,
            prefix_cache_disk_mb: None,
            pd_role: default_pd_role(),
            prefill_bind: None,
            prefill_peer: None,
            kv_codec: default_kv_codec(),
            moe_top_k: None,
            moe_norm_rescale: false,
            loop_layers: None,
            expert_cache_mb: None,
            target_ram_gb: None,
            pin_expert_cache: false,
            expert_cache_policy: None,
            cache_route: false,
            ple_cache_mb: None,
            expert_prefetch: default_expert_prefetch(),
            residency_bias: None,
            adaptive_verify: false,
            max_models: default_max_models(),
            dynamic: false,
            dist: None,
            peer: Vec::new(),
            lan: false,
            web_search: false,
            check_request: None,
        }
    }
}

impl ServeSpec {
    /// Run descriptor + cross-field validation.
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let mut errs = self.validate_descriptors();
        if self.auto_layers && self.resident_layers.is_some() {
            errs.push(FieldError::new(
                "auto_layers",
                "choose either automatic or explicit layer residency",
            ));
        }
        if !self.auto_layers && self.target_ram_gb.is_some_and(|gb| gb < 4.0) {
            errs.push(FieldError::new(
                "target_ram_gb",
                "MoE offload requires at least 4 GiB",
            ));
        }
        for model in [
            &mut self.tts_model,
            &mut self.stt_model,
            &mut self.stt_aligner,
            &mut self.image_model,
            &mut self.image_gen_model,
            &mut self.music_model,
            &mut self.video_model,
            &mut self.lora,
            &mut self.draft_model,
            &mut self.mtp_model,
            &mut self.experts_dir,
            &mut self.ple_model,
            &mut self.prefix_cache_disk,
            &mut self.prefill_bind,
            &mut self.prefill_peer,
            &mut self.check_request,
        ] {
            if model.as_deref().is_some_and(|m| m.trim().is_empty()) {
                *model = None;
            }
        }
        self.allowed_controls = self
            .allowed_controls
            .iter()
            .map(|c| c.trim().to_owned())
            .filter(|c| !c.is_empty())
            .collect();
        if !self.tts_voice.is_empty() && self.tts_model.is_none() {
            errs.push(FieldError::new(
                "tts_voice",
                "clones a voice for a speech model; add --tts-model",
            ));
        }
        if let Some(bad) = self.tts_voice.iter().find(|v| {
            v.split_once('=')
                .is_none_or(|(n, p)| n.trim().is_empty() || p.trim().is_empty())
        }) {
            errs.push(FieldError::new(
                "tts_voice",
                format!("`{bad}` is not NAME=RECORDING.wav"),
            ));
        }
        if self.stt_aligner.is_some() && self.stt_model.is_none() {
            errs.push(FieldError::new(
                "stt_aligner",
                "times the words of a transcription model's transcripts; add --stt-model",
            ));
        }
        if self.model.trim().is_empty() {
            if self.tts_model.is_none()
                && self.stt_model.is_none()
                && self.image_model.is_none()
                && self.image_gen_model.is_none()
                && self.music_model.is_none()
                && self.video_model.is_none()
                && !self.dynamic
                && !self.lan
                && self.peer.is_empty()
                && self.check_request.is_none()
            {
                errs.push(FieldError::new(
                    "model",
                    "name a model to serve: --model, a media model (--tts-model, --stt-model, --image-model, --image-gen-model, --music-model, --video-model), --dynamic, --lan, or --peer",
                ));
            }
            // The language model's own settings need one.
            for (field, set) in [
                ("draft_model", self.draft_model.is_some()),
                ("mtp", self.mtp),
                ("mtp_model", self.mtp_model.is_some()),
                ("pld", self.pld),
                ("speculate", self.speculate.is_some()),
                ("draft_tokens", self.draft_tokens.is_some()),
                ("draft_tree_budget", self.draft_tree_budget.is_some()),
                ("continuous_batch", self.continuous_batch),
                ("ane", self.ane),
                ("auto_layers", self.auto_layers),
                ("resident_layers", self.resident_layers.is_some()),
                ("experts_dir", self.experts_dir.is_some()),
                ("ple_model", self.ple_model.is_some()),
                ("ple_offload", self.ple_offload != "auto"),
                ("lora", self.lora.is_some()),
                ("adapter", !self.adapter.is_empty()),
                ("fp8", self.fp8),
                ("prefix_cache_entries", self.prefix_cache_entries.is_some()),
                ("prefix_cache_mb", self.prefix_cache_mb.is_some()),
                ("prefix_cache_disk", self.prefix_cache_disk.is_some()),
                ("prefix_cache_disk_mb", self.prefix_cache_disk_mb.is_some()),
                ("moe_top_k", self.moe_top_k.is_some()),
                ("moe_norm_rescale", self.moe_norm_rescale),
                ("loop_layers", self.loop_layers.is_some()),
                ("expert_cache_mb", self.expert_cache_mb.is_some()),
                ("target_ram_gb", self.target_ram_gb.is_some()),
                ("pin_expert_cache", self.pin_expert_cache),
                ("expert_cache_policy", self.expert_cache_policy.is_some()),
                ("cache_route", self.cache_route),
                ("ple_cache_mb", self.ple_cache_mb.is_some()),
                ("expert_prefetch", self.expert_prefetch != "auto"),
                ("residency_bias", self.residency_bias.is_some()),
                ("ane_max_seq_len", self.ane_max_seq_len != 4096),
                ("cb_max_slots", self.cb_max_slots != default_cb_slots()),
                (
                    "cb_max_queue_depth",
                    self.cb_max_queue_depth != default_cb_queue(),
                ),
                (
                    "cb_block_size",
                    self.cb_block_size != default_cb_block_size(),
                ),
                ("cb_max_blocks", self.cb_max_blocks != 0),
                ("cb_exact", self.cb_exact),
                ("adaptive_verify", self.adaptive_verify),
            ] {
                if set {
                    errs.push(FieldError::new(
                        field,
                        "applies to the language model; add --model",
                    ));
                }
            }
        }
        let spec_active = self.speculate.as_deref().is_some_and(|s| s != "off");
        let drafting = self.mtp || self.draft_model.is_some() || self.pld || spec_active;
        let active_drafters = usize::from(self.mtp)
            + usize::from(self.draft_model.is_some())
            + usize::from(self.pld)
            + usize::from(spec_active);
        if active_drafters > 1 {
            if self.draft_model.is_some() {
                errs.push(FieldError::new(
                    "draft_model",
                    "use one drafter at a time: --mtp, --draft-model, or --pld",
                ));
            } else if spec_active {
                errs.push(FieldError::new(
                    "speculate",
                    "use one drafter at a time: --mtp, --draft-model, --pld, or --speculate",
                ));
            } else {
                errs.push(FieldError::new(
                    "pld",
                    "use either --mtp or --pld, not both",
                ));
            }
        }
        if spec_active && self.ane {
            errs.push(FieldError::new(
                "speculate",
                "--speculate runs on the GPU; the ANE engine drafts with a DFlash --draft-model",
            ));
        }
        if self.mtp_model.is_some() && !self.mtp {
            errs.push(FieldError::new("mtp_model", "needs --mtp"));
        }
        if self.draft_tokens.is_some() && !drafting {
            errs.push(FieldError::new(
                "draft_tokens",
                "needs --mtp, --draft-model, or --pld",
            ));
        }
        if self.draft_tree_budget.is_some() && self.draft_model.is_none() {
            errs.push(FieldError::new(
                "draft_tree_budget",
                "needs a DFlash --draft-model",
            ));
        }
        if self.prefix_cache_disk_mb.is_some() && self.prefix_cache_disk.is_none() {
            errs.push(FieldError::new(
                "prefix_cache_disk_mb",
                "needs --prefix-cache-disk",
            ));
        }
        if self.mtp && self.ane {
            errs.push(FieldError::new(
                "mtp",
                "MTP drafts on the GPU; the ANE engine drafts with a DFlash --draft-model",
            ));
        }
        if self.pld && self.ane {
            errs.push(FieldError::new(
                "pld",
                "prompt lookup runs on the GPU; the ANE engine drafts with a DFlash --draft-model",
            ));
        }
        if self.moe_norm_rescale && self.moe_top_k.is_none() {
            errs.push(FieldError::new("moe_norm_rescale", "needs --moe-top-k"));
        }
        if let Some(bad) = self.adapter.iter().find(|a| {
            a.split_once('=')
                .is_none_or(|(n, p)| n.trim().is_empty() || p.trim().is_empty())
        }) {
            errs.push(FieldError::new(
                "adapter",
                format!("`{bad}` is not NAME=PATH"),
            ));
        }
        if self.pd_role == "prefill"
            && self
                .prefill_bind
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
            errs.push(FieldError::new(
                "prefill_bind",
                "required when --pd-role is prefill (e.g. 0.0.0.0:9090)",
            ));
        }
        if self.pd_role == "decode"
            && self
                .prefill_peer
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
            errs.push(FieldError::new(
                "prefill_peer",
                "required when --pd-role is decode (e.g. 192.168.1.10:9090)",
            ));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}
fn default_image_quant() -> String {
    "none".to_string()
}
fn default_music_precision() -> String {
    "4bit".to_string()
}
fn default_video_precision() -> String {
    "q4".to_string()
}
fn default_port() -> u16 {
    8080
}
fn default_request_timeout() -> u64 {
    1800
}
/// Serve keeps 256 MB of freed GPU buffers (MLX keeps as many as fit).
fn default_cache_limit() -> u64 {
    256
}
fn default_max_adapters() -> usize {
    32
}
fn default_max_concurrent() -> usize {
    16
}
fn default_max_body_bytes() -> usize {
    64 * 1024 * 1024
}
fn default_max_choices() -> usize {
    16
}
fn default_pd_role() -> String {
    "standalone".to_string()
}
fn default_kv_codec() -> String {
    "raw".to_string()
}
fn default_kv_group_size() -> usize {
    64
}
fn default_ane_max_seq_len() -> usize {
    4096
}
fn default_cb_slots() -> usize {
    8
}
fn default_cb_queue() -> usize {
    256
}
fn default_cb_block_size() -> usize {
    32
}
fn default_ple_offload() -> String {
    "auto".to_string()
}
fn default_expert_prefetch() -> String {
    "auto".to_string()
}
fn default_max_models() -> usize {
    2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        let spec = ServeSpec {
            model: "model".into(),
            ..Default::default()
        };
        assert!(spec.validate_descriptors().is_empty());
    }

    #[test]
    fn argv_emits_required_fields() {
        let spec = ServeSpec {
            model: "model".into(),
            port: 9090,
            ..Default::default()
        };
        let argv = spec.to_argv();
        assert!(argv.contains(&"--model".to_string()));
        assert!(argv.contains(&"--port".to_string()));
        assert!(argv.contains(&"9090".to_string()));
    }

    #[test]
    fn flags_omitted_by_default() {
        let spec = ServeSpec {
            model: "m".into(),
            ..Default::default()
        };
        let argv = spec.to_argv();
        assert!(!argv.contains(&"--fp8".to_string()));
        assert!(!argv.contains(&"--ane".to_string()));
        assert!(!argv.contains(&"--continuous-batch".to_string()));
    }

    fn invalid(mut spec: ServeSpec) -> Vec<String> {
        spec.model = "m".into();
        match spec.normalize() {
            Ok(()) => Vec::new(),
            Err(errs) => errs.into_iter().map(|e| e.field.to_string()).collect(),
        }
    }

    #[test]
    fn speech_models_serve_alone_and_an_aligner_needs_a_recognizer() {
        let errors = |mut spec: ServeSpec| match spec.normalize() {
            Ok(()) => Vec::new(),
            Err(errs) => errs.into_iter().map(|e| e.field.to_string()).collect(),
        };
        for spec in [
            ServeSpec {
                tts_model: Some("tts".into()),
                ..Default::default()
            },
            ServeSpec {
                stt_model: Some("asr".into()),
                stt_aligner: Some("aligner".into()),
                ..Default::default()
            },
        ] {
            assert!(errors(spec.clone()).is_empty(), "{spec:?}");
        }
        assert_eq!(errors(ServeSpec::default()), ["model"]);
        assert_eq!(
            errors(ServeSpec {
                model: "m".into(),
                stt_aligner: Some("aligner".into()),
                ..Default::default()
            }),
            ["stt_aligner"]
        );
        // A blank flag is no model.
        assert_eq!(
            errors(ServeSpec {
                stt_model: Some(" ".into()),
                ..Default::default()
            }),
            ["model"]
        );
    }

    #[test]
    fn a_drafter_runs_on_the_gpu_or_the_ane() {
        // On the GPU a draft model or the model's own MTP head drafts.
        for spec in [
            ServeSpec {
                draft_model: Some("d".into()),
                ..Default::default()
            },
            ServeSpec {
                mtp: true,
                mtp_model: Some("head".into()),
                draft_tokens: Some(4),
                ..Default::default()
            },
            // On the ANE, a DFlash draft model.
            ServeSpec {
                ane: true,
                draft_model: Some("d".into()),
                ..Default::default()
            },
        ] {
            assert!(invalid(spec.clone()).is_empty(), "{spec:?}");
        }
        assert_eq!(
            invalid(ServeSpec {
                mtp: true,
                ane: true,
                ..Default::default()
            }),
            ["mtp"]
        );
    }

    #[test]
    fn drafting_options_need_a_drafter_and_exclude_each_other() {
        assert_eq!(
            invalid(ServeSpec {
                mtp: true,
                draft_model: Some("d".into()),
                ..Default::default()
            }),
            ["draft_model"]
        );
        assert_eq!(
            invalid(ServeSpec {
                mtp_model: Some("head".into()),
                ..Default::default()
            }),
            ["mtp_model"]
        );
        assert_eq!(
            invalid(ServeSpec {
                draft_tokens: Some(3),
                ..Default::default()
            }),
            ["draft_tokens"]
        );
    }

    #[test]
    fn a_drafter_and_continuous_batching_can_coexist_adaptively() {
        for spec in [
            ServeSpec {
                model: "m".into(),
                mtp: true,
                continuous_batch: true,
                ..Default::default()
            },
            ServeSpec {
                model: "m".into(),
                draft_model: Some("d".into()),
                continuous_batch: true,
                ..Default::default()
            },
        ] {
            assert!(
                invalid(spec).is_empty(),
                "expected adaptive speculation + continuous batching to validate"
            );
        }
    }

    #[test]
    fn a_drafter_supports_quantized_and_turboquant_kv_caches() {
        for spec in [
            ServeSpec {
                model: "m".into(),
                mtp: true,
                kv_quant: Some(4),
                ..Default::default()
            },
            ServeSpec {
                model: "m".into(),
                pld: true,
                kv_quant: Some(8),
                ..Default::default()
            },
            ServeSpec {
                model: "m".into(),
                draft_model: Some("d".into()),
                kv_turboquant: true,
                ..Default::default()
            },
            ServeSpec {
                model: "m".into(),
                mtp: true,
                kv_quant: Some(0),
                no_kv_quant: true,
                ..Default::default()
            },
        ] {
            assert!(invalid(spec.clone()).is_empty(), "{spec:?}");
        }
    }

    #[test]
    fn pld_tree_budget_and_disk_tier_validation() {
        assert_eq!(
            invalid(ServeSpec {
                model: "m".into(),
                pld: true,
                mtp: true,
                ..Default::default()
            }),
            ["pld"]
        );
        assert_eq!(
            invalid(ServeSpec {
                model: "m".into(),
                draft_tree_budget: Some(12),
                ..Default::default()
            }),
            ["draft_tree_budget"]
        );
        assert_eq!(
            invalid(ServeSpec {
                model: "m".into(),
                prefix_cache_disk_mb: Some(1024),
                ..Default::default()
            }),
            ["prefix_cache_disk_mb"]
        );
    }

    #[test]
    fn normalize_collapses_blank_optional_strings_and_rejects_speech_only_llm_flags() {
        let mut s = ServeSpec {
            tts_model: Some("qwen3-tts".into()),
            draft_model: Some("   ".into()),
            mtp_model: Some("".into()),
            experts_dir: Some("  \t ".into()),
            ..Default::default()
        };
        assert!(s.normalize().is_ok());
        assert!(s.draft_model.is_none());
        assert!(s.mtp_model.is_none());
        assert!(s.experts_dir.is_none());

        let mut speech_with_llm = ServeSpec {
            tts_model: Some("qwen3-tts".into()),
            adapter: vec!["a=/tmp/a".into()],
            prefix_cache_disk: Some("/tmp/disk".into()),
            ..Default::default()
        };
        let err = speech_with_llm
            .normalize()
            .expect_err("speech-only serve must reject LLM flags");
        let errs: Vec<&str> = err.iter().map(|e| e.field.as_str()).collect();
        assert!(errs.contains(&"adapter"));
        assert!(errs.contains(&"prefix_cache_disk"));
    }

    #[test]
    fn check_request_validates_without_model_and_allowed_controls_trims() {
        let mut check_only = ServeSpec {
            check_request: Some("payload.json".into()),
            ..Default::default()
        };
        assert!(check_only.normalize().is_ok());

        let mut blank_check = ServeSpec {
            check_request: Some("   ".into()),
            ..Default::default()
        };
        let err = blank_check
            .normalize()
            .expect_err("blank check_request must collapse to None and require a model");
        assert!(blank_check.check_request.is_none());
        assert!(err.iter().any(|e| e.field == "model"));

        let mut with_controls = ServeSpec {
            tts_model: Some("qwen3-tts".into()),
            allowed_controls: vec![" laugh ".into(), "".into(), "  ".into(), "whisper".into()],
            ..Default::default()
        };
        assert!(with_controls.normalize().is_ok());
        assert_eq!(with_controls.allowed_controls, vec!["laugh", "whisper"]);
        let argv = with_controls.to_argv();
        let idx = argv
            .iter()
            .position(|a| a == "--allowed-controls")
            .expect("--allowed-controls emitted");
        assert_eq!(argv[idx + 1], "laugh,whisper");

        let mut blank_media = ServeSpec {
            model: "m".into(),
            image_gen_model: Some("   ".into()),
            music_model: Some("".into()),
            video_model: Some("\t ".into()),
            ..Default::default()
        };
        assert!(blank_media.normalize().is_ok());
        assert!(blank_media.image_gen_model.is_none());
        assert!(blank_media.music_model.is_none());
        assert!(blank_media.video_model.is_none());

        let max_models_desc = ServeSpec::field_descriptors()
            .iter()
            .find(|d| d.name == "max_models")
            .unwrap();
        assert!(matches!(
            max_models_desc.default,
            crate::DefaultValue::Int(2)
        ));
    }
}
