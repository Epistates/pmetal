# pmetal-native-models

Run compiled decoder graphs with packed model weights on Apple Silicon. The inference engines operate directly on [`pmetal-runtime`](../pmetal-runtime) arrays.

## Overview

Each engine executes directly against `pmetal_runtime::InlineArray` with zero
per-op heap allocation, compiled decode graphs, and packed MLX / NVFP4 / FP8
weight loading. Isolating these engines here lets `pmetal-runtime` stay focused
on tensor primitives and lets minimal builds (`pmetal --no-default-features --features native-only`)
skip `pmetal-models`, `pmetal-cache`, `pmetal-data`, and `pmetal-gguf`.

## Engines & Shared Modules

| Module | Alias | Description |
|--------|-------|-------------|
| `qwen3_native` | `qwen3` | Qwen3, Qwen3.5 (dense/MoE/GDN), Qwen3-Next, and Qwen4 PLE |
| `gemma4_native` | `gemma4` | Gemma 4 (sliding/global attention + PLE) |
| `deepseek_native` | `deepseek` | DeepSeek V2, V3, and R1 (MLA + `noaux_tc` / softmax MoE routing) |
| `gpt_oss_native` | `gpt_oss` | GPT-OSS (YaRN + interleaved SwiGLU MoE) |
| `llama4_native` | `llama4` | Llama 4 (iRoPE + MoE) |
| `native_checkpoint` | `checkpoint` | Shared safetensors/quant loader with strict `Checkpoint::unclaimed` verification |
| `generate` | — | Shared async GPU-pipelined generation and benchmark loop |

`native_common` re-exports `generate` alongside `pmetal_runtime::native_common::kv_cache`
for source compatibility with the pre-extraction layout.

## Installation

```toml
[dependencies]
pmetal-native-models = "0.14"
```

## Examples

Runnable binaries in `crates/pmetal-native-models/examples/`:

- `native_generate`: Standalone text generation through the native engines
- `native_prefill_bench`: Prefill throughput benchmark across native architectures
- `native_qwen35`: Native Qwen3.5 hybrid Gated DeltaNet + attention generation

```bash
cargo run --release -p pmetal-native-models --example native_generate -- --help
```

## Requirements

- Rust 1.95 or later
- macOS 14 (Sonoma) or later on Apple Silicon

## License

MIT OR Apache-2.0
