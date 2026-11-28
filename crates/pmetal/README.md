# pmetal

**Powdered Metal** — High-performance LLM fine-tuning framework for Apple Silicon, written in Rust.

[![Crates.io](https://img.shields.io/crates/v/pmetal.svg)](https://crates.io/crates/pmetal)
[![Docs](https://img.shields.io/badge/docs-API-blue.svg)](https://epistates.github.io/pmetal/pmetal/)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](../../LICENSE-MIT)

This is the umbrella crate that re-exports all PMetal sub-crates behind feature flags. Add a single dependency to access the full framework:

```toml
[dependencies]
pmetal = "0.8"                                      # default features
pmetal = { version = "0.8", features = ["full"] }   # every sub-crate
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
    let config = TrainingJobConfig {
        model_id: "Qwen/Qwen3-0.6B".to_string(),
        dataset: "data.jsonl".to_string(),
        output_dir: "./output".to_string(),
        ..Default::default()
    };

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

    let input_ids = tokenizer.encode_with_special_tokens("What is 2+2?")?;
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

The default set is `cli`, `dashboard`, `trainer`, `lora`, `merge`, `vocoder`, `speech`, `ane` and `distributed`; the
rest come in transitively.

| Feature | Crate | Default | Description |
|---------|-------|---------|-------------|
| `cli` | — | yes | The `pmetal` binary and its CLI-only dependencies |
| `core` | `pmetal-core` | yes* | Foundation types, configs, traits |
| `gguf` | `pmetal-gguf` | yes* | GGUF format with imatrix quantization |
| `metal` | `pmetal-metal` | yes* | Custom Metal GPU kernels + ANE runtime |
| `hub` | `pmetal-hub` | yes* | HuggingFace Hub integration |
| `runtime` | `pmetal-runtime` | yes* | Tensor runtime: arrays, ops, attention, RoPE, native engines |
| `cache` | `pmetal-cache` | yes* | KV caches, prefix reuse, speculative-decoding state |
| `models` | `pmetal-models` | yes* | LLM architectures (Llama, Qwen, DeepSeek, ...) |
| `lora` | `pmetal-lora` | yes | LoRA/QLoRA training |
| `trainer` | `pmetal-trainer` | yes | Training loops (SFT with LoRA/QLoRA/DoRA, DPO, IPO, hinge, SimPO, ORPO, KTO, GRPO, DAPO, GSPO, RLKD, embedding, pretraining, MTP and DFlash drafters, DiffusionGemma) — enables `data` + `distill` |
| `data` | `pmetal-data` | yes* | Dataset loading and preprocessing (*via `cli` and `trainer`) |
| `distill` | `pmetal-distill` | yes* | Knowledge distillation incl. TAID (*via `trainer`) |
| `merge` | `pmetal-merge` | yes | Model merging (18 strategies: Linear, SLERP, TIES, DARE, DELLA, ModelStock, etc.) |
| `distributed` | `pmetal-distributed` | yes | Distributed training (mDNS, Ring All-Reduce) and the `cluster` subcommand |
| `ane` | `pmetal-metal` | yes | Apple Neural Engine direct programming |
| `dashboard` | — | yes | TUI control center |
| `native-only` | `pmetal-runtime` | no | Bridge-only build, without `pmetal-cache` or `pmetal-models` |
| `vocoder` | `pmetal-vocoder` | yes | BigVGAN neural vocoder (`pmetal vocode`) |
| `speech` | `pmetal-speech` | yes | Qwen3-TTS & Qwen3-ASR synthesis, transcription, forced alignment, and fine-tuning |
| `mhc` | `pmetal-mhc` | no | Manifold-Constrained Hyper-Connections |
| `serve` | `pmetal-serve` | no | OpenAI-, Anthropic-, and Ollama-compatible inference server (`pmetal serve`) |
| `mcp` | `pmetal-mcp` | no | MCP server over stdio (`pmetal mcp`) |
| `full` | sub-crates | no | Every sub-crate feature (not `cli`, `serve` or `mcp`) |

`serve` and `mcp` stay opt-in so library consumers don't inherit axum and turbomcp. The prebuilt
release binary and the Homebrew formula both enable them; a build from source does with
`cargo install pmetal --features serve,mcp`.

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

# Inference
cargo run -p pmetal --example inference -- \
    --model ./path/to/model --prompt "What is 2+2?"

# Fine-tuning with direct sub-crate orchestration
cargo run -p pmetal --example finetune_manual -- \
    --model ./path/to/model --dataset data.jsonl

# Benchmark fine-tuning on the Apple Neural Engine
cargo run -p pmetal --example finetune_ane --features ane -- \
    --dim 768 --seq 256 --steps 5
```

## Re-exports

All sub-crates are available as modules:

```rust
use pmetal::cache; // pmetal-cache
use pmetal::core; // pmetal-core
use pmetal::gguf; // pmetal-gguf
use pmetal::hub; // pmetal-hub
use pmetal::lora; // pmetal-lora
use pmetal::metal; // pmetal-metal
use pmetal::models; // pmetal-models
use pmetal::prelude::*; // commonly used types from all crates
use pmetal::runtime; // pmetal-runtime
use pmetal::trainer; // pmetal-trainer
```

## License

Licensed under either of [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE).
