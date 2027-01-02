# Getting Started

Train a LoRA adapter on your organization’s data, evaluate it against the base model, and serve both through a local HTTP endpoint. This workflow runs entirely on premises with a staged checkpoint.

PMetal trains and runs language models on the GPU and Neural Engine of an Apple Silicon Mac. The same job specifications drive a command line, a terminal UI, a desktop app, an MCP server, Python bindings and a Rust SDK.

## Prerequisites

- **macOS 14 (Sonoma) or later** on Apple Silicon (M1 or later)

For building from source (`cargo install`, `brew install` and the repository), also:
- **Xcode Command Line Tools**: `xcode-select --install`
- **Rust 1.95+** via [rustup](https://rustup.rs/)
- **Metal Toolchain** for GPU shader compilation. See the [build requirements](installation.md#requirements).
- **CMake**: `brew install cmake`

## Quick Install

```bash
# Option 1: Homebrew
brew install epistates/tap/pmetal

# Option 2: crates.io (serve and mcp are opt-in features)
cargo install pmetal --features product
```

A prebuilt binary and the desktop app are on the [Releases](https://github.com/Epistates/pmetal/releases) page. See [Installation](/installation/) for every option, including building from source and GUI setup.

## Your First Training Run

Use a dedicated working directory with a complete local checkpoint in `./base`, reviewed training records in `train.jsonl`, and a held-out prompt in `request.txt`. See [dataset formats](training/overview.md#dataset-formats) or the [reference run with synthetic data](https://github.com/Epistates/pmetal/blob/main/examples/showcases.md#local-training-reference).

Model IDs can trigger downloads from Hugging Face. To work offline, stage the model weights, tokenizer, and configuration first. The environment variable below applies to Hub access. Keep integrations and any distributed workers within your organization’s network.

```bash
export HF_HUB_OFFLINE=1
pmetal dataset validate --path train.jsonl
pmetal train --model ./base --dataset train.jsonl --output adapter \
  --log-metrics metrics.jsonl
```

As soon as the metrics file exists, run `pmetal dashboard --metrics-file adapter/metrics.jsonl` in a second terminal to inspect learning rate, loss, and throughput.

Keep `adapter_model.safetensors`, `adapter_config.json`, and `run_manifest.json` together under `adapter/`. Record the dataset version alongside the run. Configure [checkpoint intervals and evaluation](cli/train.md) to match your recovery and validation requirements.

## Run Inference

```bash
pmetal infer --model ./base --lora adapter/adapter_model.safetensors \
  --prompt "$(cat request.txt)" --chat --temperature 0 --json
```

Compare the `text` field with the response when you omit @--lora`. Before release, [evaluate](cli/eval.md) a held-out set against the same baseline and decoding settings.

## Serve a model

```bash
pmetal serve --model ./base --adapter internal=adapter/adapter_model.safetensors \
  --host 127.0.0.1 --port 8080
```

In another terminal, run `curl -fsS http://127.0.0.1:8080/v1/models` and wait for `internal` to appear. The base model can appear before the adapter is ready. Use `jq` to encode the contents of `request.txt` as JSON.

```bash
jq -n --rawfile input request.txt \
  '{model:"internal",temperature:0,messages:[{role:"user",content:$input}]}' |
  curl -fsS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @-
```

Inspect `choices[0].message.content`. To compare the base response, repeat the request with the base model ID from `/v1/models`.

The server binds to loopback by default. Review [server options](cli/serve.md#options) before enabling network access. Monitor requests with [`pmetal top`](cli/top.md) and stop the server with **Ctrl+C**.

## Use the SDK

The Rust and Python examples below start independent training jobs using the same input file. They use SDK defaults for settings omitted from the examples.

```rust
use pmetal::trainer::orchestrator::{TrainingJobConfig, run_training};

let config = TrainingJobConfig::builder()
    .model_id("./base")
    .dataset("train.jsonl")
    .output_dir("./output")
    .build();

let result = run_training(config, None, Vec::new()).await?;
println!("final loss {:.4}", result.final_loss);
```

The Python SDK exposes the same training configuration through keyword arguments.

```python
import pmetal

result = pmetal.finetune(
    "./base",
    "train.jsonl",
    lora_r=16,
    learning_rate=2e-4,
    epochs=3,
)
```

## Explore Further

- **[CLI Reference](/cli/train/)**: Command reference
- **[Rust SDK Guides](/sdk/overview/)**: Overview, inference & serving, C99/SwiftPM (`pmetal-ffi` / `PMetalKit`), training & adaptation, speech & distributed, advanced APIs
- **[Python SDK](/python/quick-start/)**: PyO3 bindings
- **[Training Methods](/training/overview/)**: SFT, DPO, GRPO, distillation, and more
- **[Supported Models](/models/supported/)**: All supported architectures
- **[Hardware](/hardware/apple-silicon/)**: Chip detection and kernel tuning
