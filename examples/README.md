# PMetal Examples

[Watch ten short demos and try the commands](showcases.md) for training, serving, speech, search, coding, export, and cluster planning.

This directory contains runnable shell examples and small sample datasets for common PMetal workflows. All scripts use `./target/release/pmetal` by default; override `PMETAL_BIN` to point at another binary (an installed `pmetal` works too). Each is a thin wrapper around one `pmetal` command: see the [CLI reference](../docs/cli/train.md) for every option.

The examples use reference checkpoints to keep the runs reproducible. PMetal downloads missing weights to the Hugging Face cache on first use. Check each script for its model, input format, and output directory.

## Examples

### Training

- `lora_finetune.sh` - Basic LoRA fine-tuning workflow
- `qlora_finetune.sh` - QLoRA fine-tuning with a 4-bit quantized base

### Inference & Serving

- `inference.sh` - Text generation with a base model
- `inference_lora.sh` - Text generation with a LoRA adapter
- `serve_openai.sh` - OpenAI-compatible local server with continuous batching
- `serve_multilora_ollama.sh` - Unified OpenAI + Anthropic + Ollama server with live multi-LoRA adapters and cluster introspection

The prebuilt release binary and the Homebrew formula include `serve`. A binary built from source needs it enabled: `cargo build -p pmetal --release --features product`.

### Cluster, Quantization and Benchmarking

- `cluster_preview.sh` - Hardware report, Thunderbolt 5 RDMA / JACCL readiness probe, and ranked multi-Mac / SSD-streamed placement preview
- `quantize_gguf.sh` - GGUF quantization with a configurable method
- `bench_workload.sh` - End-to-end inference and LoRA workload benchmark

### Data Preparation

- [`tickets.jsonl`](tickets.jsonl) - Synthetic support routing dataset for the [LoRA workflow](../README.md#train-on-your-own-data)
- `sample_dataset.jsonl` - Example training data in three row layouts
- `sample_corpus.jsonl` - Example text corpus for tokenizer sharding
- `tokenize_corpus.sh` - Tokenize a JSONL corpus into PMetal shards

## Quick Start

```bash
# 1. Build PMetal
cargo build --release

# 2. Run inference
./examples/inference.sh

# 3. Fine-tune a model
./examples/lora_finetune.sh

# 4. Run inference with the adapter
./examples/inference_lora.sh
```

Check a dataset before training on it (this reads rows only, and loads no model):

```bash
./target/release/pmetal dataset validate --path examples/sample_dataset.jsonl
```

## Dataset Formats

PMetal reads rows in several layouts and detects each row's layout from its columns; one file can mix them. `sample_dataset.jsonl` has all three of these:

- **ShareGPT**: Multi-turn conversations (`conversations` with `from` and `value`)
- **Alpaca**: Instruction/input/output format
- **Messages**: OpenAI-style chat format (`messages` with `role` and `content`)

Rows can also be a prompt and its completion, a problem with its thinking and solution, or plain `text`. `pmetal dataset formats` lists them all.

## Configuration

Most examples can be customized with environment variables:

| Parameter | Description |
|-----------|-------------|
| `PMETAL_BIN` | Path to the `pmetal` binary |
| `MODEL` | HuggingFace model ID or local path |
| `OUTPUT` | Output file or directory |
| `PROMPT` | Inference prompt |
| `MAX_TOKENS` | Generated token budget |
| `LORA_PATH` | Adapter directory for `inference_lora.sh` (the `OUTPUT` of a training script) |
| `LORA_SPEC` | Startup adapter `name=path` spec (`--adapter`) for `serve_multilora_ollama.sh` |
| `HOST` | Server bind host |
| `PORT` | Server port |
| `DATASET` | Training JSONL file or workload dataset |
| `LORA_R`, `LORA_ALPHA` | LoRA rank and alpha for `lora_finetune.sh` and `qlora_finetune.sh` |
| `BATCH_SIZE`, `LEARNING_RATE`, `EPOCHS`, `MAX_SEQ_LEN` | Training hyperparameters for `lora_finetune.sh` and `qlora_finetune.sh` |
| `TEMPERATURE`, `TOP_P` | Sampling temperature and nucleus threshold for `inference.sh` and `inference_lora.sh` |
| `INPUT` | Input JSONL corpus for `tokenize_corpus.sh` |
| `TEXT_COLUMN` | Text column name for `tokenize_corpus.sh` |
| `DOCS_PER_SHARD` | Documents per shard for `tokenize_corpus.sh` |
| `TOKENIZER` | Tokenizer model ID or local path |
| `METHOD` | GGUF quantization method |
| `PRESET` | Workload benchmark preset |
| `PROMPT_SAMPLES`, `TRAIN_SAMPLES` | Prompt and training sample counts for `bench_workload.sh` |
| `LAYERS` | Transformer layer count for `cluster_preview.sh` |
| `WEIGHT_GB` | Model weight size (GiB) for `cluster_preview.sh` |
| `KV_GB` | KV cache budget (GiB) for `cluster_preview.sh` |

Example:

```bash
MODEL=Qwen/Qwen3-4B MAX_TOKENS=128 ./examples/inference.sh
```
