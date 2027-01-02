# pmetal

**PMetal** provides model training, inference, evaluation, and serving on Apple Silicon. Use the Rust SDK to embed these workflows or the CLI to run them as separate processes.

[![Crates.io](https://img.shields.io/crates/v/pmetal.svg)](https://crates.io/crates/pmetal)
[![Docs](https://img.shields.io/badge/docs-API-blue.svg)](https://epistates.github.io/pmetal/pmetal/)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](../../LICENSE-MIT)

The umbrella crate re-exports PMetal components behind Cargo feature flags. For library integrations, disable default features and select the modules the application uses. The `product` profile includes the CLI, terminal UI, serving, MCP, distributed execution, and media tools.

```toml
[dependencies]
pmetal = "0.14"                                      # default features
# For distributed, media, dashboard, serving and MCP support, use this instead
# pmetal = { version = "0.14", features = ["product"] }
```

## Quick Start

### Fine-tune a model

`orchestrator::run_training` is the one-call entry point the CLI itself uses. It resolves the
model, builds the dataset, picks the training path from `TrainingJobConfig`, and writes the
adapter.

```rust,no_run
use pmetal::trainer::orchestrator::{TrainingJobConfig, run_training};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = TrainingJobConfig::builder()
        .model_id("Qwen/Qwen3-0.6B")
        .dataset("data.jsonl")
        .output_dir("./output")
        .build();

    // No phase callback, no training callbacks.
    let result = run_training(config, None, Vec::new()).await?;
    println!("Final loss: {:.4}", result.final_loss);
    Ok(())
}
```

For step-by-step control over the loop, see
[`examples/finetune_manual.rs`](examples/finetune_manual.rs).

### Run inference

Note that `pmetal::prelude::*` brings in `pmetal_core::Result<T>`, a one-parameter alias. Spell the
two-parameter form out when you want `std`'s.

```rust,no_run
use pmetal::models::generate;
use pmetal::prelude::*;

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let model_dir = pmetal::hub::resolve_model_path("Qwen/Qwen3-0.6B", None, None).await?;

    let mut model = DynamicModel::load(&model_dir)?;
    let tokenizer = Tokenizer::from_model_dir(&model_dir)?;

    let input_ids = tokenizer.encode_with_special_tokens("Extract the order ID from: Refund requested for order PO-417.")?;
    let config = GenerationConfig::sampling(256, 0.7);

    let output = generate(|input| model.forward(input, None), &input_ids, config)?;
    println!("{}", tokenizer.decode(&output.token_ids[input_ids.len()..])?);
    Ok(())
}
```

### Query device info

```rust,no_run
fn main() {
    println!("{}", pmetal::version::device_info());
}
```

## Feature Flags

The default set is `cli`, `trainer`, `lora`, `merge` and `ane`. Use `product` for the complete installer including the dashboard, media, distributed, serving and MCP commands. Plugin scaffolding requires `experimental-plugins`.

| Feature | Crate | Default | Description |
|---------|-------|---------|-------------|
| `cli` | — | yes | The `pmetal` binary and its CLI-only dependencies |
| `core` | `pmetal-core` | yes* | Foundation types, configs, traits |
| `gguf` | `pmetal-gguf` | yes* | GGUF format with imatrix quantization |
| `metal` | `pmetal-metal` | yes* | Custom Metal GPU kernels + ANE runtime |
| `hub` | `pmetal-hub` | yes* | HuggingFace Hub integration |
| `supervisor` | `pmetal-supervisor` | no | Supervised `pmetal` subprocess runner and macOS Seatbelt sandbox (*via `dashboard`, no MLX dependency) |
| `runtime` | `pmetal-runtime` | yes* | Tensor runtime: arrays, ops, attention, RoPE, MLX/NAX JIT & custom Metal kernels |
| `cache` | `pmetal-cache` | yes* | KV caches, prefix reuse, speculative-decoding state |
| `models` | `pmetal-models` + `pmetal-native-models` | yes* | 36 LLM/VLM/omni architectures, dispatcher, streaming ISQ, and compiled native engines |
| `lora` | `pmetal-lora` | yes | LoRA/QLoRA/DoRA/rsLoRA/PiSSA/LoRA+ training |
| `trainer` | `pmetal-trainer` | yes | Training loops (SFT, preference, GRPO/DAPO/GSPO, RLKD, embedding, pretrain, MTP/DFlash, DiffusionGemma, `continual_guard`) — enables `data` + `distill` |
| `data` | `pmetal-data` | yes* | Dataset loading and preprocessing (*via `cli` and `trainer`) |
| `distill` | `pmetal-distill` | yes* | Knowledge distillation incl. TAID and chunked losses (*via `trainer`) |
| `merge` | `pmetal-merge` | yes | Model merging (19 strategies: 17 CLI/spec + Fisher, RegMean) |
| `distributed` | `pmetal-distributed` | no | mDNS/Ring All-Reduce, `tensor-parallel`, TB5 RDMA/JACCL, hybrid PP+TP `cluster infer` |
| `ane` | `pmetal-metal` | yes | Apple Neural Engine direct programming (`pmetal-metal/ane` + `pmetal-core/ane`) |
| `dashboard` | — | no | TUI control center |
| `native-only` | `pmetal-runtime` + `pmetal-native-models` | no | Compiled native engines without `pmetal-cache` or `pmetal-models` |
| `vocoder` | `pmetal-vocoder` | no | BigVGAN neural vocoder & Qwen3-TTS codec (`pmetal vocode`) |
| `speech` | `pmetal-speech` | no | Qwen3-TTS/ASR/ForcedAligner, Kokoro-82M, Whisper, Cohere Transcribe 2.0, Fish Omni, Qwen3-Omni |
| `image` | `pmetal-image` | no | FLUX.1 image generation/editing (`pmetal image`) and Kandinsky ImageSR 2.0 super-resolution (`pmetal upscale`) |
| `music` | `pmetal-music` | no | ACE-Music-V1-Flash text-to-song composition (`pmetal compose`) |
| `video` | `pmetal-video` | no | Wan2.1/Wan2.2 & LTX-Video video generation (`pmetal video`) |
| `japanese-word-timings` | `pmetal-speech` | no | Embeds Japanese dictionary for Qwen3-ForcedAligner word timings |
| `korean-word-timings` | `pmetal-speech` | no | Embeds Korean dictionary for Qwen3-ForcedAligner word timings |
| `serve` | `pmetal-serve` | no | OpenAI-, Anthropic-, and Ollama-compatible inference server (`pmetal serve`) |
| `mcp` | `pmetal-mcp` | no | MCP server over stdio (`pmetal mcp`, 68 tools) |
| `product` | `full` + UI/server | no | Complete release build (`full`, `dashboard`, `serve`, `mcp`) |
| `experimental-plugins` | `cli` + `pmetal-runtime` | no | Native C-ABI plugin scaffolding (`pmetal plugin`) |
| `no-embed-metallib` | — | no | Skip gzip-embedding `mlx.metallib` inside `pmetal` (used by shared-MLX Python wheels) |
| `full` | sub-crates | no | Every core/ML sub-crate (`core`, `gguf`, `metal`, `hub`, `distributed`, `runtime`, `cache`, `models`, `lora`, `data`, `trainer`, `distill`, `merge`, `vocoder`, `speech`, `image`, `music`, `video`, `ane`; excludes `cli`, `dashboard`, `supervisor`, `serve`, `mcp`, `native-only`, `experimental-plugins`, `no-embed-metallib`, `japanese-word-timings`, `korean-word-timings`) |

`serve` and `mcp` stay opt-in so library consumers don't inherit axum and turbomcp. The prebuilt
release binary and the Homebrew formula both enable them; a build from source does with
`cargo install pmetal --features product`.

## Hardware Support

PMetal auto-detects Apple Silicon capabilities and tunes kernel parameters per device:

- **M1–M5** families (Base, Pro, Max, Ultra)
- **NAX** (Neural Accelerators in GPU) on M5/Apple10
- **ANE** (Apple Neural Engine) with CPU RMSNorm workaround for fp16 stability
- **UltraFusion** multi-die topology detection
- **Tier-based tuning**: threadgroup sizes, chunk sizes, batch multipliers

## Examples

```sh
# Device info
cargo run -p pmetal --example device_info

# Inference (low-level DynamicModel + generate_cached_async)
cargo run -p pmetal --example inference -- \
    --model ./path/to/model --prompt "Extract the order ID from: Refund requested for order PO-417."

# Inference (high-level InferenceRunner pipeline)
cargo run -p pmetal --example inference_runner -- \
    --model Qwen/Qwen3-0.6B --prompt "Extract the order ID from: Refund requested for order PO-417."

# Fine-tuning with the high-level orchestrator (same pipeline as `pmetal train`)
cargo run -p pmetal --example orchestrator_train -- \
    --model Qwen/Qwen3-0.6B --dataset examples/sample_dataset.jsonl

# Fine-tuning with direct sub-crate orchestration
cargo run -p pmetal --example finetune_manual -- \
    --model ./path/to/model --dataset data.jsonl

# Benchmark fine-tuning on the Apple Neural Engine
cargo run -p pmetal --example finetune_ane -- \
    --dim 768 --seq 256 --steps 5

# GRPO with a custom reward callback
cargo run -p pmetal --example grpo_custom_reward -- --help

# Supervise a pmetal CLI subprocess without linking MLX in the caller
cargo run -p pmetal --features supervisor --example sdk_supervisor
```

## Re-exports

The default features provide these modules.

```rust
use pmetal::cache; // pmetal-cache
use pmetal::core; // pmetal-core
use pmetal::data; // pmetal-data
use pmetal::distill; // pmetal-distill
use pmetal::gguf; // pmetal-gguf
use pmetal::hub; // pmetal-hub
use pmetal::lora; // pmetal-lora
use pmetal::merge; // pmetal-merge
use pmetal::metal; // pmetal-metal
use pmetal::models; // pmetal-models
use pmetal::prelude::*; // commonly used types from all crates
use pmetal::runtime; // pmetal-runtime
use pmetal::trainer; // pmetal-trainer
```

The default build also includes `pmetal::inference_runner` (`InferenceRunner`,
`InferenceRunnerConfig`), `pmetal::native_inference` (backed by `pmetal-native-models`), and
`pmetal::version`.

Enable `full` for the following additional modules, or enable each by name.

```rust
# #[cfg(feature = "full")]
use pmetal::{distributed, image, music, speech, video, vocoder};
```

With both `distributed` and `models` enabled, `pmetal::distributed_stage` provides the
layer-sharded pipeline-parallel and hybrid JACCL-TP stage executor used by `pmetal cluster infer`.

The `product` feature adds the dashboard, serving and MCP to `full`.

```rust
# #[cfg(feature = "product")]
use pmetal::{mcp, serve, supervisor};
```

## License

Licensed under either of [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE).
