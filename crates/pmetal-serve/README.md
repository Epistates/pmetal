# pmetal-serve

Serve models through OpenAI, Anthropic Messages, and Ollama APIs. PMetal supports streaming responses, continuous batching, and per-request LoRA selection.

## Overview

The Axum server handles HTTP and WebSocket requests, including SSE and NDJSON streams. It supports quantized continuous batching and grammar-constrained decoding. Optional backends add speech synthesis and transcription, image generation and upscaling, music, and video.

It builds on `pmetal-models`, `pmetal-data` (without `datasets`), `pmetal-cache`, `pmetal-hub`, and `pmetal-runtime` (plus default features `distributed`, `speech`, `image`, `music`, `video`). The `pmetal` CLI (`pmetal serve`) is its main user, and engine flags live in `pmetal_core::jobs::ServeSpec`.

## Installation

```toml
[dependencies]
pmetal-serve = "0.14"
```

## Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/chat/completions` | POST | Chat completions (non-streaming and SSE), images, videos, and multi-LoRA |
| `/v1/completions` | POST | Raw text completions |
| `/v1/embeddings` | POST | Embeddings: checkpoint pooling, L2 norm, `dimensions`, `base64`, `truncate`, `prompt_name` |
| `/v1/rerank`, `/rerank` | POST | Cross-encoder, embedding, or causal (Qwen3-Reranker) scoring (`positive_label`) |
| `/v1/responses` | POST / GET | OpenAI Responses API (HTTP SSE + pure-Rust RFC 6455 WebSocket upgrade) |
| `/v1/messages`, `/v1/messages/count_tokens` | POST | Anthropic-compatible messages (with images) and token counting |
| `/v1/audio/speech` | POST | Text-to-speech (Qwen3-TTS, Kokoro-82M; streamed PCM/WAV; `speech`) |
| `/v1/audio/transcriptions` | POST | Speech-to-text (Qwen3-ASR, Whisper, Cohere Transcribe 2.0; `speech`) |
| `/v1/audio/music` | POST | Text-to-song generation (ACE-Music-V1-Flash; `music`) |
| `/v1/images/generations`, `/v1/images/edits` | POST | FLUX.1 text-to-image and editing (`image`) |
| `/v1/images/upscale` | POST | Image super-resolution (Kandinsky ImageSR 2.0; `image`) |
| `/v1/videos/generations`, `/v1/video/generations` | POST | Video generation (Wan2.1/2.2, LTX-Video; `video`) |
| `/v1/models`, `/v1/models/{id}`, `DELETE /v1/models/{*id}` | GET / DELETE | List, inspect, or unload pooled models and LoRA adapters |
| `/v1/adapters`, `/v1/adapters/{name}` | GET/POST/DELETE | List, hot-load, and unload LoRA adapters with bit-exact base restoration |
| `/v1/prompt_cache/flush` | POST | Flush cached prompt prefixes |
| `/v1/systemone` | POST | Typed decision inference for Clef models (`build_decision_router`) |
| `/api/*`, `/ollama/api/*` | GET/POST/DELETE | Native Ollama API (`version`, `tags`, `ps`, `show`, `chat`, `generate`, `embed`, `embeddings`, `pull`, `delete`) |
| `/v1/cluster/*` | GET/POST | Cluster RDMA probe, placement preview, peers (`/v1/cluster/peers`), election (`distributed`) |
| `/admin`, `/admin/api/overview` | GET | Embedded zero-dependency admin control plane (`admin_ui`) |
| `/v1/metrics`, `/metrics`, `/health` | GET | JSON metrics, Prometheus/OpenMetrics, and liveness probe |

Qwen3.5-family, Llama 3.2 Vision, Gemma 4, Inkling 2, and Muse Glimmer checkpoints accept image inputs (`data:image/...;base64,` URIs; Qwen3.5 and Glimmer also accept video frames), cached via a bounded SHA-256 LRU `VisionImageCache`. Headers are bounds-checked before decoding (50 MP each, 200 MP total, 512 per request).

## What the API does

* **Chat completions and completions**: `n` choices, `stop` (up to four sequences), `seed`, `max_tokens` / `max_completion_tokens`, `logit_bias`, `logprobs` / `top_logprobs` (incl. `echo`), `stream_options.include_usage`, `cached_tokens` / `reasoning_tokens`, `reasoning_content`, and `finish_reason` (`stop`, `length`, `tool_calls`, or `tool_loop`). `web_search_options` works when `ServeConfig::allow_web_search` is enabled; unsupported parameters return HTTP 400 `unsupported_parameter`.
* **Incremental tools & loop guard**: `IncrementalToolCallStream` parses tool deltas across OpenAI Chat, Anthropic Messages, and Responses SSE for Hermes/Qwen JSON, Qwen 3.5 XML, Llama 3, Mistral, Gemma 4, gpt-oss, and `Inkling2`. `tool_choice` enforces calls via constrained decoding (JSON families); optional `ToolLoopGuard` halts repetitive tool loops.
* **Structured output**: `response_format` `json_object` and `json_schema` enforced token by token (`llguidance`).
* **Messages, Embeddings & Rerank**: Anthropic content/tool/thinking blocks and SSE events; sentence-transformers pooling/Dense projections with `dimensions` and `base64`; cross-encoder `positive_label` (details under [Retrieval](#retrieval)).
* **Speculative decoding & TP**: `InferenceEngine::enable_speculation` supports MTP heads, Gemma 4 assistants, and DFlash drafters; in distributed groups, `InferenceEngine` auto-runs `tensor_parallel::plan::build_plan` + `DynamicModel::apply_sharding_plan`.
* **Safety & memory pressure**: loopback by default, optional API keys (`api_keys_file` with `chmod 600` + `SIGHUP` hot-reload, per-key `AdmissionConfig`, `cache_salt_per_key` HMAC prefix isolation), CORS allow-list, body/time limits, cancellation on disconnect, and automatic memory-pressure relief (`apply_memory_pressure_relief`, `spawn_memory_pressure_monitor`).

A decision model (a Clef release) is served by its own router: `POST /v1/systemone` beside `GET /v1/models` and `GET /health`.

## Usage

### Via CLI

```bash
# Start server (the release binary includes it; a source build needs --features serve)
pmetal serve --model Qwen/Qwen3-0.6B --port 8080

# Query with curl
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Summarize: Deployment paused after the error rate rose."}]}'
```

### As a Library

The server's defaults are loopback, no keys and a 30 minute request limit; the settings are
`ServeConfig` fields (see Configuration below):

```rust
use std::time::Duration;

use pmetal_serve::ServeConfig;

let config = ServeConfig::default();
assert_eq!((config.host.as_str(), config.port), ("127.0.0.1", 8080));
assert_eq!(config.request_timeout, Some(Duration::from_secs(30 * 60)));
assert!(config.api_keys.is_empty() && config.cors_allowed_origins.is_empty());
```

Serving a model:

```rust,no_run
use std::path::Path;

use pmetal_data::Tokenizer;
use pmetal_models::DynamicModel;
use pmetal_serve::{InferenceEngine, ServeConfig, server::run_server};

async fn serve(model_dir: &str) -> anyhow::Result<()> {
    let tokenizer = Tokenizer::from_model_dir(model_dir)?;

    // The model loads on the engine's own thread and stays there; every
    // request runs on it.
    let dir = model_dir.to_string();
    let engine = InferenceEngine::new(
        move || Ok(DynamicModel::load(&dir)?),
        tokenizer,
        "my-model".to_string(),
        Path::new(model_dir),
        4096, // max_seq_len
    )?;

    // `continuous_batching: Some(BatcherConfig { .. })` opts into the
    // continuous-batching engine instead of one-request-at-a-time decode.
    let config = ServeConfig::builder()
        .port(8080)
        .host("127.0.0.1")
        .max_concurrent(16)
        // Required as `Authorization: Bearer <key>` or `x-api-key: <key>`
        // when not empty.
        .api_keys(vec![])
        .build();

    run_server(engine, config).await
}
```

Embedding the Axum router in an existing server with startup LoRA adapters or a Clef decision engine:

```rust,no_run
use std::path::PathBuf;
use pmetal_serve::{
    InferenceEngine, ServeConfig,
    decision::{DecisionEngine, build_decision_router_with},
    models::{ModelSlot, ServedModels},
    server::build_router_for,
};

fn mount_routers(llm: ModelSlot<InferenceEngine>, decision: DecisionEngine) -> (axum::Router, axum::Router) {
    let config = ServeConfig::builder()
        .startup_adapters(vec![("coder".into(), PathBuf::from("./output/coder"))])
        .build();
    let llm_router = build_router_for(ServedModels::with_llm(llm), &config);
    let decision_router = build_decision_router_with(decision, &config);
    (llm_router, decision_router)
}
```

## Configuration

| Parameter | Description | Default |
|-----------|-------------|---------|
| `port` | Port to listen on | 8080 |
| `host` | Host to bind to | `127.0.0.1` |
| `max_concurrent` | Maximum concurrent requests | 16 |
| `api_keys` | Keys accepted as `Authorization: Bearer` or `x-api-key`; empty leaves the server open (`/health` is always open) | none |
| `cors_allowed_origins` | Browser origins allowed to call the server, or `*`; empty sends no CORS headers | none |
| `max_body_bytes` | Largest request body | 64 MiB |
| `request_timeout` | Longest one request may run; a request past it ends with a timeout error | 30 minutes |
| `max_choices` | Largest `n` a request may ask for | 16 |
| `max_adapters` | Maximum number of hot-loaded LoRA adapters kept in `AdapterRegistry` | 32 |
| `startup_adapters` | `(name, path)` LoRA adapters pre-loaded when the server starts | none |
| `continuous_batching` | Optional continuous-batching scheduler configuration (`Option<BatcherConfig>`) | `None` |
| `disaggregated` | Prefill/decode role (`DisaggregatedServeRole`, requires `distributed`) | `DisaggregatedServeRole::Standalone` |
| `max_models` | Maximum models held in the dynamic LRU `ModelRouter` pool | `2` |
| `lan_peers`, `lan_discovery` | Static LAN peers and mDNS `<model>@<peer>` federation | `[]`, `false` |
| `allow_web_search` | Enable `web_search_options` via `pmetal_hub::web_search` | `false` |
| `adapter_roots`, `allowed_peer_cidrs`, `cluster_secret` | Adapter containment roots, peer CIDR allow-list, cluster secret | defaults |
| `admin_api_keys`, `api_keys_file` | Separate admin keys; `chmod 600` key file with `SIGHUP` hot-reload | none |
| `admission`, `cache_salt_per_key` | Per-key concurrency/RPS/burst 429 guard; HMAC prefix isolation | defaults, `false` |
| `allowed_controls`, `tool_loop_guard` | Allowed runtime controls; opt-in sliding-window tool-loop guard | defaults |

Errors are the APIs' own: OpenAI's `{"error": {"message", "type", "param", "code"}}` on every
route but `/v1/messages`, whose errors are Anthropic's `{"type": "error", "error": {"type",
"message"}}`. A request naming a model the server does not serve is a 404 `model_not_found`.

## Retrieval

For a cross-encoder (`pmetal serve --model cross-encoder/ms-marco-MiniLM-L6-v2`), `POST /v1/rerank`
truncates documents inside pair framing while preserving query and segment IDs. For multiclass,
multi-label, or multi-output heads, pass `positive_label` (index or unambiguous class name); inspect
`capabilities.classifier` on `GET /v1/models` for `num_labels`, `id2label`, `problem_type`, and
`default_positive_label`. Scores are bounded to `(0, 1)` (uncalibrated). On `/v1/embeddings`,
`truncate: true` clips overlong inputs (default HTTP 400), and `prompt_name` selects a named prefix.

## Continuous batching

With `continuous_batching` set, requests share the model instead of taking
turns. The scheduler re-forms the batch after every step, so a request joins
as soon as a slot is free and leaves the step it finishes (iteration-level
scheduling, Yu et al., OSDI 2022). Each step decodes one token for every
decoding request and runs one chunk of the prompt that is prefilling, so a
long prompt delays the others by a chunk and no more (chunked prefill,
Agrawal et al., OSDI 2024); a request's chunks are the same whatever else is
running, so its reply does not depend on its neighbours' prompts.

A model with a fused `[N, 1]` forward (Llama, Mistral, Qwen 2 and 3,
Qwen3-MoE, Gemma 1 and 2, Phi, Phi4, Cohere, and Granite with plain RoPE)
decodes every running request in one forward over `FusedBatchKVCache`, which
supports **all uniform full-history cache modes**: `Standard`, `Quantized`,
`AsymmetricQuantized`, and `TurboQuant` — plus **zero-mutation batched
multi-LoRA** (`ActiveLoraBatch` / `with_lora_batch` via `lora_bgmv_kernel`).
Only sliding-window caches, hybrid recurrent models (unless `PMETAL_BATCH_GDN=1`
for Qwen3Next), or architectures where `supports_fused_batched()` is false
decode per slot. `PagedPrefixStore` and `drive_decode_step_async` pipeline
prefix reuse and decode execution.

A request that begins with tokens an earlier request already ran reuses their
K/V instead of running them again. A hybrid model's cache entries hold its
recurrent state beside the K/V, so they serve a request that repeats the whole
of an earlier prompt (a chat's next turn), not one that diverges inside it.

A request that decodes alone is bit for bit what the single-request path gives
it, and so is every request in `BatcherConfig::per_slot_decode` mode (the
CLI's `--cb-exact`), whatever joins and leaves. In a fused batch with company
the matmuls are `[N, hidden]` products where a lone request's are vector
products, which add in another order: a bf16 logit can differ in its last bit
and a greedy near-tie can fall the other way, and the rows of one batch are
independent of one another.

Admission counts KV memory in token blocks against what the device can hold
beside the model (the device's recommended working set, not a fraction of its
RAM), reserves each request's worst case so nothing is ever preempted, lets a
small request pass a large one that does not fit yet only so many times, and
frees a request's slot the moment its client hangs up.

## Modules

| Module | Description |
|--------|-------------|
| `engine`, `adapters`, `decision`, `router` | `InferenceEngine`, `AdapterRegistry` (`ActiveLoraBatch`), Clef `DecisionEngine`, and multi-model LRU `ModelRouter` |
| `continuous_batch`, `continuous_driver`, `continuous_pump` | Iteration scheduler, fused quantized/TurboQuant KV batching, `PagedPrefixStore`, `drive_decode_step_async` |
| `routes`, `models`, `server`, `extract`, `error` | Axum handlers, `AppState`, `ModelSlot`, `ServeConfig`, `run_server`, API-native error types |
| `types`, `request`, `assemble`, `stop`, `vocab` | OpenAI types, validation, DRY SSE reply assembly, stop sequences, token byte table |
| `tools`, `tool_stream`, `tool_loop_guard`, `structured` | Family tool parsers, `IncrementalToolCallStream`, `ToolLoopGuard`, `llguidance` constrained decoding |
| `anthropic`, `responses`, `websocket`, `ollama`, `rerank`, `media` | Anthropic Messages, OpenAI Responses (HTTP + RFC 6455 WS), Ollama `/api/*`, reranking, multimodal media + `VisionImageCache` |
| `speech`, `transcription`, `music`, `image_gen`, `image_upscale`, `video` | TTS, STT (`Qwen3Transcriber`, `CohereTranscriber`), ACE-Music, FLUX.1, Kandinsky ImageSR 2.0, Wan/LTX-Video |
| `cluster`, `lan`, `admin_ui`, `telemetry`, `admission`, `auth_scope`, `recall` | RDMA/disaggregated KV, LAN federation, embedded `/admin`, Prometheus `/metrics`, per-key admission/HMAC scoping, `PMRC` n-gram draft recall |

## Feature flags

`default = ["distributed", "speech", "image", "music", "video"]`.

| Feature | Default | Description |
|---------|---------|-------------|
| `distributed` | Yes | Cluster diagnostics (`/v1/cluster/*`), tensor-parallel plan wiring, and disaggregated KV streaming (`pmetal-distributed/tensor-parallel`) |
| `speech` | Yes | `/v1/audio/speech` and `/v1/audio/transcriptions` (`pmetal-speech`, `pmetal-vocoder`) |
| `image` | Yes | FLUX.1 `/v1/images/generations`, `/v1/images/edits`, and Kandinsky `/v1/images/upscale` (`pmetal-image`) |
| `music` | Yes | `/v1/audio/music` (`pmetal-music`, `pmetal-vocoder`) |
| `video` | Yes | `/v1/videos/generations` (`pmetal-video`, `image`) |
| `japanese-word-timings` | No | Japanese word timestamps on `/v1/audio/transcriptions` (embeds UniDic ~190 MB) |
| `korean-word-timings` | No | Korean word timestamps on `/v1/audio/transcriptions` (embeds mecab-ko-dic ~80 MB) |

## Requirements

- Rust 1.95 or later
- macOS 14 or later on Apple Silicon

## License

MIT OR Apache-2.0
