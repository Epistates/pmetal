# Inference & Serving SDK

Embed PMetal's generation engines, speculative decoders, Neural Engine inference, OpenAI/Anthropic/Ollama HTTP server, and supervised job runner in your Rust applications.

## 1. Unified Inference Pipeline (`InferenceRunner`)

`pmetal::inference_runner::InferenceRunner` is the exact pipeline used by `pmetal infer`, the TUI, and the GUI. It handles Hub resolution, chat-template detection, thinking-tag splitting, sampling defaults from `generation_config.json`, stop tokens, streaming ISQ (`DynamicModelLoadOptions::with_isq`), KV cache quantization / TurboQuant, LoRA adapters, ANE weights, and speculative decoding. For ultra-lean compiled native decode without `pmetal-models`/`pmetal-cache`, embed `pmetal-native-models` (`native-only`). On M5/Apple10 GPUs, `pmetal_runtime::inline_array::{is_nax_available, enable_m5_nax_tuning}` and `pmetal_models::metal4_dispatch` expose NAX detection/tuning and Metal 4 dispatch hooks.

```rust,no_run
use pmetal::hub::resolve_model_path;
use pmetal::inference_runner::{InferenceRunner, InferenceRunnerConfig};

async fn ask_model() -> anyhow::Result<()> {
    let model_path = resolve_model_path("Qwen/Qwen3-0.6B", None, None).await?;
    let cfg = InferenceRunnerConfig {
        model_path,
        prompt: "Explain Metal 4 MPP in two sentences.".into(),
        chat: true,
        max_tokens: Some(512),
        temperature: Some(0.7),
        prefill_step_size: 2048,
        ..Default::default()
    };

    let mut runner = InferenceRunner::prepare(cfg)?;
    let tokenizer = &runner.tokenizer;
    let reply = runner.state.generate_streaming(|token_id| {
        if let Ok(piece) = tokenizer.decode(&[token_id]) {
            print!("{piece}");
        }
        true // return false to interrupt generation cleanly
    })?;
    println!("\nStop reason: {}", reply.stop_reason);
    Ok(())
}
```

## 2. Direct `DynamicModel` + `generate_cached_async`

For fine-grained control over prompts, KV caches, hybrid Mamba/GDN recurrent state, or custom token loops, use `pmetal-models` and `pmetal-data` directly (see [`crates/pmetal/examples/inference.rs`](https://github.com/Epistates/pmetal/blob/main/crates/pmetal/examples/inference.rs)):

```rust,no_run
use pmetal::data::Tokenizer;
use pmetal::data::chat_templates::{Message, detect_chat_template};
use pmetal::hub::resolve_model_path;
use pmetal::models::{DynamicModel, GenerationConfig, StopReason, generate_cached_async};

async fn direct_generate() -> Result<(), Box<dyn std::error::Error>> {
    let model_dir = resolve_model_path("Qwen/Qwen3-0.6B", None, None).await?;
    let tokenizer = Tokenizer::from_model_dir(&model_dir)?;
    let template = detect_chat_template(&model_dir, "Qwen/Qwen3-0.6B");
    let prompt = template.apply(&[Message::user("Extract the order ID from: Refund requested for order PO-417.")]).text;
    let input_ids = tokenizer.encode(&prompt)?;

    let mut model = DynamicModel::load(&model_dir)?;
    let mut cache = model.create_cache(input_ids.len() + 256);
    let mut mamba_cache = model.create_mamba_cache();

    let gen_config = GenerationConfig::sampling(256, 0.7)
        .with_top_p(0.95)
        .with_prefill_step_size(2048);

    let output = generate_cached_async(
        |input, cache| {
            model.forward_with_hybrid_cache_last(input, None, Some(cache), mamba_cache.as_mut())
        },
        &input_ids,
        gen_config,
        &mut cache,
    )?;

    let answer = tokenizer.decode(&output.token_ids[input_ids.len()..])?;
    println!("{answer} (reason: {})", output.stop_reason);
    if output.stop_reason == StopReason::Repetition {
        eprintln!("stopped early by repetition guard");
    }
    Ok(())
}
```

## 3. Apple Neural Engine (ANE) Inference & Weight Formats

With the `ane` feature enabled, `generate_cached_ane_streaming_with_weights` runs the entire transformer on the Apple Neural Engine with selectable weight compression (`WeightFormat::Fp16`, `WeightFormat::Int8`, `WeightFormat::Lut6`, `WeightFormat::Lut4`), pure-FP16 chunked **`SplitArgmaxHead`** (`AneSplitLmHeadPlan`, avoiding 128K–262K-vocab IOSurface transfers), and opt-in f16 output-sliced ANE+GPU co-execution (`AneGpuCoExecutor`):

```rust,no_run
use pmetal_metal::ane::extend::WeightFormat;
use pmetal_models::generation::{GenerationConfig, generate_cached_ane_streaming_with_weights};

fn run_on_ane(
    model_dir: &std::path::Path,
    input_ids: &[u32],
) -> pmetal_metal::Result<()> {
    let config = GenerationConfig::greedy(256);
    let output = generate_cached_ane_streaming_with_weights(
        model_dir,
        None,               // optional DFlash draft model path
        input_ids,
        &config,
        4096,               // max_seq_len compiled on ANE
        WeightFormat::Lut6, // fp16 | int8 | lut6 | lut4
        |_token_id| true,
    )?;
    println!("ANE generated {} tokens ({})", output.num_generated, output.stop_reason);
    Ok(())
}
```

## 4. SSD-Streamed Inference (`SafetensorsLayerStreamer`)

For models larger than unified memory, `pmetal_models::layer_stream::SafetensorsLayerStreamer` streams transformer layers on demand from memory-mapped safetensors shards according to a bounded `LayerResidencyPlan` with background prefetching.

## 5. Embedding the HTTP Server (`pmetal-serve`)

`pmetal-serve` exposes an Axum router supporting OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses` HTTP SSE & WebSocket, `/v1/embeddings`, `/v1/rerank`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/music`, `/v1/images/generations`, `/v1/images/edits`, `/v1/images/upscale`, `/v1/videos/generations`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), native Ollama (`/api/*`), hot-swappable multi-LoRA adapters (`/v1/adapters`), embedded `/admin`, Prometheus (`/metrics`), and cluster diagnostics (`/v1/cluster/*`).

In continuous batching, `FusedBatchKVCache` supports `Standard`, `Quantized`, `AsymmetricQuantized`, and `TurboQuant` uniform full-history caches alongside zero-mutation **batched multi-LoRA** (`ActiveLoraBatch` / `lora_bgmv_kernel`). `IncrementalToolCallStream` parses tool deltas across OpenAI, Anthropic, and Responses SSE, and distributed launches automatically run `tensor_parallel::plan::build_plan` + `DynamicModel::apply_sharding_plan`.

### Standard Embedded Server with Pre-Loaded LoRA Adapters

```rust,no_run
use std::path::{Path, PathBuf};

use pmetal_data::Tokenizer;
use pmetal_models::DynamicModel;
use pmetal_serve::{InferenceEngine, ServeConfig, server::run_server};

async fn embed_server(model_dir: &str) -> anyhow::Result<()> {
    let tokenizer = Tokenizer::from_model_dir(model_dir)?;
    let dir = model_dir.to_string();
    let engine = InferenceEngine::new(
        move || Ok(DynamicModel::load(&dir)?),
        tokenizer,
        "qwen3-0.6b".to_string(),
        Path::new(model_dir),
        8192,
    )?;

    // Optional: cap concurrent hot-loaded adapters and pre-register startup adapters
    let config = ServeConfig {
        host: "127.0.0.1".into(),
        port: 8080,
        max_concurrent: 16,
        max_adapters: 32,
        startup_adapters: vec![("coder".into(), PathBuf::from("./adapters/coder"))],
        ..ServeConfig::default()
    };

    // Callers can now target "qwen3-0.6b" or the registered adapter name "coder",
    // or hot-swap adapters at runtime via POST/DELETE /v1/adapters.
    run_server(engine, config).await
}
```

### Non-Blocking Startup (`run_server_loading`)

Use `pmetal_serve::server::run_server_loading` to bind the TCP socket immediately while the LLM, TTS, STT, and image upscale models load and warm up asynchronously. `/health` responds immediately; inference endpoints return `503` with `Retry-After` until the model slot transitions to ready.

### Composing with Your Own Axum App

Use `pmetal_serve::server::build_router_for` (or `build_router`) to nest PMetal's endpoints inside an existing Axum service alongside your own middleware and authentication.

## 6. Supervising `pmetal` Subprocesses (`pmetal-supervisor`)

If your application wants process-level isolation, bounded logs, secret redaction, clean SIGTERM-with-adapter-save cancellation, and structured JSONL progress events—without linking MLX into your process—use `pmetal-supervisor` (the same engine behind the TUI, desktop GUI, MCP server, and Python `pmetal.run`/`pmetal.start`):

```rust,no_run
use pmetal_core::jobs::TrainSpec;
use pmetal_supervisor::{LaunchOptions, LaunchPlan, Limits, Supervisor, locate_pmetal_binary};

async fn run_supervised_job() -> Result<(), Box<dyn std::error::Error>> {
    let bin = locate_pmetal_binary()?;
    let supervisor = Supervisor::new(bin, Limits::default());

    let spec = TrainSpec {
        model: "Qwen/Qwen3-0.6B".into(),
        dataset: "train.jsonl".into(),
        output_dir: "./output/run1".into(),
        ..TrainSpec::default()
    };
    let plan = LaunchPlan::for_spec(&spec, &LaunchOptions::default())?;
    let mut events = supervisor.subscribe();
    let job_id = supervisor.spawn(plan.into())?;

    while let Ok(ev) = events.recv().await {
        if ev.job == job_id {
            println!("{:?}", ev.kind);
            if matches!(ev.kind, pmetal_supervisor::EventKind::Exited(_)) {
                break;
            }
        }
    }
    Ok(())
}
```

## 7. C99 ABI & SwiftPM (`pmetal-ffi` / `PMetalKit`)

For native C, C++, or Swift applications, the standalone workspace `crates/pmetal-ffi` ships a versioned C99 ABI (`include/pmetal.h`, `PMetalEngine*` / `PMetalSession*`, streaming token callback with atomic cancel flag, `catch_unwind` panic boundaries) and SwiftPM wrapper `PMetalKit` (`AsyncThrowingStream<String, Error>` with `Task` cancellation). Enable `--features native` for full MLX inference:

```bash
cargo build --manifest-path crates/pmetal-ffi/Cargo.toml --release --features native --lib
```
