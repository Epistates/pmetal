# PMetal

[![Crates.io](https://img.shields.io/crates/v/pmetal.svg)](https://crates.io/crates/pmetal)
[![Rust API](https://img.shields.io/badge/docs-Rust_API-blue.svg)](https://epistates.github.io/pmetal/pmetal/)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](#license)
[![Platform](https://img.shields.io/badge/Apple_Silicon-macOS_14%2B-lightgrey.svg)](#hardware-support)

**Train on your own data and run inference on premises.** PMetal runs directly on Apple Silicon. With local models and datasets, your training records, prompts, responses, and adapters stay on infrastructure your organization controls. No hosted inference service or public endpoint is required.

Configure a training job in the [desktop app](#desktop-app), monitor throughput and checkpoints in the [terminal UI](#terminal-ui), or automate the same workflow from the [CLI](#command-line) and [SDKs](#build-with-pmetal). [Serve multiple adapters](#serve-the-adapter) from one base model through local APIs compatible with OpenAI, Anthropic, and Ollama clients.

[Download for Mac](https://github.com/Epistates/pmetal/releases) · [Quick start](#quick-start) · [Train locally](#train-on-your-own-data) · [10 short demos](examples/showcases.md) · [Features](#model-development-workflows) · [Models](#supported-models) · [SDKs](#build-with-pmetal) · [Documentation](docs/README.md)

<a href="public/pmetal-demo.mp4?raw=true">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="public/pmetal-poster.webp">
    <img src="public/pmetal-demo.webp" width="100%" alt="PMetal trains a LoRA adapter on local data, tracks loss and throughput in the terminal, and runs inference on a held-out request.">
  </picture>
</a>

**LoRA fine-tuning, monitoring, and inference** · [Watch in 1080p · 24s](public/pmetal-demo.mp4?raw=true) · [Follow the workflow](#train-on-your-own-data)

| Workflow | Engineering controls |
| --- | --- |
| Train and evaluate | [Select an objective](#training-methods), [resume from a checkpoint](docs/cli/train.md), and [compare an adapter with its base model](docs/cli/eval.md). |
| Deploy and operate | [Batch requests and switch adapters](docs/cli/serve.md), [monitor the server](docs/cli/top.md), and [check API conformance](docs/conformance-ledger.md). |
| Plan capacity | [Estimate memory](docs/cli/fit.md), [stream weights from SSD](docs/models/supported.md#ssd-decoder-layer-streaming), or [partition layers across Macs](#multi-mac-cluster). |

## Quick start

You need an **Apple Silicon Mac (M1 or later) running macOS 14 or later**.

- **Desktop app** — Download the [PMetal disk image](https://github.com/Epistates/pmetal/releases), open it, and drag PMetal to Applications. The app bundles the CLI.
- **Terminal** — Download the [prebuilt CLI](docs/installation.md#prebuilt-binaries) or use Homebrew. Homebrew builds from source and needs the [build tools](docs/installation.md#requirements).

```bash
brew install epistates/tap/pmetal
```

**Choose where your model comes from.** Run `pmetal run ./base` with a local checkpoint, or `pmetal run Qwen/Qwen3.5-0.8B` to download weights from Hugging Face and open a chat. Run `pmetal tui` for the terminal UI.

**Estimate memory before training.** Check the model, workload, and context length against the available memory on the target Mac.

```bash
pmetal fit Qwen/Qwen3.5-0.8B --intent train --recommend
```

<details>
<summary><strong>Watch · How context length changes training memory</strong> (9s)</summary>

<a href="public/demos/fit.mp4?raw=true">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="public/demos/fit-still.webp">
    <img src="public/demos/fit.webp" width="832" alt="PMetal estimates LoRA training memory at 7.7 GB for 2,048 tokens and 20.9 GB for 8,192 tokens on the demo Mac.">
  </picture>
</a>

[Download MP4](public/demos/fit.mp4?raw=true) · [Try the commands](examples/showcases.md#estimate-memory)

</details>

[Installation options](#installation) · [Hardware support](#hardware-support) · [Verify your installation](docs/installation.md#verify-installation)

## Train on your own data

Start with a supported checkpoint in `./base`, a local `train.jsonl` file, and a held-out request in `request.txt`. For chat training, each line contains a `messages` array with `role` and `content` fields. Pair internal requests with reviewed responses and keep evaluation records separate. [See supported formats](docs/training/overview.md#dataset-formats).

**Keep the workflow on premises.** Stage the weights, tokenizer, and configuration on the Mac before you start. `HF_HUB_OFFLINE=1` disables Hub downloads. PMetal trains and runs inference locally. The server listens on the Mac by default. You choose whether to expose it to other systems and which clients, integrations, or cluster peers to connect.

**1. Train a LoRA adapter.** Validate the input and write the adapter and metrics to a dedicated run directory. Set the sequence length and batch size for your records and available memory.

```bash
export HF_HUB_OFFLINE=1
pmetal dataset validate --path train.jsonl
pmetal train --model ./base --dataset train.jsonl --output adapter \
  --log-metrics metrics.jsonl
```

**2. Monitor training.** Once the metrics file exists, open a second terminal in the same directory to follow loss, gradient norm, and throughput.

```bash
pmetal dashboard --metrics-file adapter/metrics.jsonl
```

**3. Run inference locally.** Load the same checkpoint with the new adapter. Write the generated text and timing data to a local file.

```bash
pmetal infer --model ./base --lora adapter/adapter_model.safetensors \
  --chat --temperature 0 --prompt "$(cat request.txt)" --json > response.json
```

Before deployment, [evaluate the adapter and base model](docs/cli/eval.md) on the same held-out records. Keep the checkpoint revision, dataset version, adapter, and evaluation results together for rollback.

[Reproduce the recorded run with synthetic data](examples/showcases.md#local-training-reference) · PMetal 0.14.0 on an M4 Max, with elapsed time compressed and recorded training metrics replayed.

<details>
<summary><strong>Watch · Transcribe and classify audio locally</strong> (9s)</summary>

<a href="public/demos/voice.mp4?raw=true">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="public/demos/voice-still.webp">
    <img src="public/demos/voice.webp" width="832" alt="PMetal transcribes a local recording and passes the transcript to a LoRA adapter for classification.">
  </picture>
</a>

[Download MP4](public/demos/voice.mp4?raw=true) · [Process a local recording](examples/showcases.md#local-audio)

</details>

## Training and inference interfaces

The desktop app and terminal UI launch `pmetal` processes. They share [job definitions](crates/pmetal-core/src/jobs/) with the CLI, so you can take a working configuration into a script. Jobs keep running as you switch views. Quitting the app that launched a job stops it.

### Desktop app

Press **⌘K** to find a local model or tool. The dashboard shows available memory, your model library, and a guided path from dataset selection to chat. Open **Fine-tune** to compare memory estimates, start a run, and adjust the learning rate or save a checkpoint while it trains.

[![PMetal dashboard showing available memory, hardware capabilities, and a guided training workflow from Dataset to Chat](public/pmetal_gui.png)](public/pmetal_gui.png)

<details>
<summary><strong>Watch · Adjust the learning rate and save a checkpoint</strong> (9s)</summary>

<a href="public/demos/controls.mp4?raw=true">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="public/demos/controls-still.webp">
    <img src="public/demos/controls.webp" width="832" alt="Live training control halves the learning rate and saves a checkpoint at step 20.">
  </picture>
</a>

[Download MP4](public/demos/controls.mp4?raw=true)

</details>

[Desktop guide](crates/pmetal-gui/README.md) · [Prepare a dataset](docs/cli/dataset.md) · [Training options](docs/cli/train.md)

### Terminal UI

Run `pmetal tui` and choose **Train your models** to configure a job. Select **Review run** to inspect the command before launch. Open **Monitor** to compare loss, learning rate, and throughput at the same step. Drag across a chart to inspect the run, scroll to zoom, and press **End** to follow new steps.

Use **Ctrl+P** to find a tab, model, or recipe. Right-click to see the current tab’s actions.

[![PMetal terminal Monitor showing the loss curve, learning rate, gradient norm, step timing, and throughput during fine-tuning](public/pmetal_tui.png)](public/pmetal_tui.png)

<details>
<summary><strong>Watch · Jump to Quantize from the keyboard</strong> (9s)</summary>

<a href="public/demos/terminal.mp4?raw=true">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="public/demos/terminal-still.webp">
    <img src="public/demos/terminal.webp" width="832" alt="The PMetal terminal UI opens the command palette with Ctrl+P and finds the Quantize tab by typing quan.">
  </picture>
</a>

[Download MP4](public/demos/terminal.mp4?raw=true)

</details>

[All 46 tabs and shortcuts](docs/cli/tui.md) · [Follow an existing run](docs/cli/dashboard.md)

### Command line

Use `pmetal <command> --help` for options. For a script, `infer --json` puts the response and timing data on stdout and sends diagnostics to stderr. The demo uses [`jq`](https://jqlang.org/) to display only `stopped_by`. The value `eos` means the model emitted its end-of-sequence token.

[![A shell running pmetal infer with the trained adapter and piping JSON into jq to show why generation stopped](public/pmetal_cli.png)](public/pmetal_cli.png)

[CLI reference](docs/README.md#surfaces--cli-reference) · [Runnable shell examples](examples/README.md) · [YAML configuration](docs/configuration/config-file.md)

## Serve the adapter

Use one local endpoint for the base model and your adapter. The default loopback listener accepts requests from the same Mac. To serve other machines, explicitly configure a reachable address and [restrict access](docs/cli/serve.md#options) to approved clients.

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

Review requests at `http://127.0.0.1:8080/admin` and collect Prometheus metrics from `/metrics`. To roll back, route requests to the previous adapter name and verify the responses before unloading the replacement. Stop the local server with **Ctrl+C**.

<details>
<summary><strong>Watch · Compare the base model and a named adapter</strong> (9s)</summary>

<a href="public/demos/switch.mp4?raw=true">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="public/demos/switch-still.webp">
    <img src="public/demos/switch.webp" width="832" alt="The same server returns a conversational reply from the base model and a routing label from the named adapter.">
  </picture>
</a>

[Download MP4](public/demos/switch.mp4?raw=true)

</details>

<details>
<summary><strong>API compatibility, batching, and serving several models</strong></summary>

| Need | PMetal support |
| --- | --- |
| Connect existing clients | OpenAI Chat Completions, Completions, Responses over HTTP or WebSocket, Anthropic Messages and token counting, native Ollama routes |
| Build a tool-using app | Incremental tool-call streaming, constrained JSON Schema output, vision input on supported models, embeddings, reranking, and Clef decisions |
| Share GPU memory | Continuous batching, reusable prefixes in RAM or on SSD, compressed KV caches, and adaptive speculative decoding |
| Switch models or adapters | `--dynamic` loads and evicts models on demand. `/v1/adapters` manages live LoRA adapters, including different adapters in one batch. |
| Operate a server | Embedded `/admin`, Prometheus `/metrics`, `pmetal top`, and request logs. Configure API keys and CORS before exposing the service to other machines. |

[Server reference](docs/cli/serve.md) · [Multi-adapter example](examples/serve_multilora_ollama.sh) · [Serving conformance](docs/conformance-ledger.md)

</details>

## Model development workflows

[Training methods](#training-methods) · [Supported models](#supported-models) · [Speech, images, music, and video](#speech-images-music-and-video) · [Multi-Mac clusters](#multi-mac-cluster) · [SDKs and MCP](#build-with-pmetal)

| Goal | Start here |
| --- | --- |
| Find a checkpoint that fits | [Search the Hub](docs/cli/search.md), [estimate memory](docs/cli/fit.md), [download](docs/cli/download.md), and [verify the files](docs/cli/verify.md). |
| Turn documents into training data | [Inspect, filter, split, or synthesize datasets](docs/cli/dataset.md). [Tokenize shards](docs/cli/tokenize.md) for pretraining. |
| Align a model to feedback | Use [preference pairs](docs/cli/preference.md), [reasoning rewards](docs/cli/grpo.md), or a [teacher model](docs/training/distillation.md). |
| Build a search system | [Train an embedding model](docs/cli/embed-train.md), then serve embeddings and rerank results through the [HTTP API](docs/cli/serve.md). |
| Connect a coding assistant | [Point a coding agent at a local model](docs/cli/launch.md). Preview the client configuration with `pmetal launch codex --config-only` and watch requests in [`pmetal top`](docs/cli/top.md). |
| Flag requests for human review | Give a [Clef decision model](docs/cli/decide.md) an internal request and a list of possible actions. Use the probability of each option to identify uncertain cases. |
| Fit a larger model in memory | [Quantize weights](docs/models/quantization.md), [compress the KV cache](docs/models/quantization.md#kv-cache-quantization), or stream [layers](docs/models/supported.md#ssd-decoder-layer-streaming) and [experts](docs/models/supported.md#ssd-expert-streaming) from SSD. |
| Speed up generation | Train an [MTP predictor](docs/cli/train-mtp.md) or a [DFlash draft model](docs/cli/train-draft.md). The target model verifies proposed tokens during [speculative decoding](docs/cli/dflash.md). |
| Package a model | [Merge checkpoints](docs/models/merging.md), [fuse an adapter](docs/cli/fuse.md), [export GGUF or MLX](docs/cli/quantize.md), [write an Ollama Modelfile](docs/cli/ollama.md), or [upload to the Hub](docs/cli/upload.md). |
| Measure a change | [Evaluate perplexity and benchmark tasks](docs/cli/eval.md), compare [training and decode throughput](docs/cli/bench.md), or publish a [reproducible benchmark](docs/benchmarks.md). |

<details>
<summary><strong>Watch · Rerank internal documents</strong> (9s)</summary>

<a href="public/demos/search.mp4?raw=true">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="public/demos/search-still.webp">
    <img src="public/demos/search.webp" width="832" alt="Reranking moves the relevant policy ahead of a delivery schedule.">
  </picture>
</a>

[Download MP4](public/demos/search.mp4?raw=true) · [Try the commands](examples/showcases.md#search-three-help-articles)

</details>

<details>
<summary><strong>Watch · Fix a failing shopping cart test with a local model</strong> (9s)</summary>

<a href="public/demos/code.mp4?raw=true">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="public/demos/code-still.webp">
    <img src="public/demos/code.webp" width="832" alt="A local coding model changes addition to multiplication. The test now returns 36 for three items at 12 each.">
  </picture>
</a>

[Download MP4](public/demos/code.mp4?raw=true) · [Try the commands](examples/showcases.md#ask-for-a-code-fix)

</details>

### Training methods

Start with [supervised fine-tuning](docs/training/overview.md) for reviewed input and output pairs. PMetal reads JSONL, JSON, CSV, Parquet, Arrow, and directories of shards. It recognizes chat messages, ShareGPT, Alpaca, prompt/completion pairs, reasoning examples, and plain text [from the columns](docs/training/overview.md#dataset-formats).

<details>
<summary><strong>Watch · Stream frozen layers from SSD during training</strong> (9s)</summary>

<a href="public/demos/stream.mp4?raw=true">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="public/demos/stream-still.webp">
    <img src="public/demos/stream.webp" width="832" alt="The separate Qwen3-0.6B run streams 28 layers per step and plots training loss over 72 steps.">
  </picture>
</a>

[Download MP4](public/demos/stream.mp4?raw=true) · [Try the commands](examples/showcases.md#stream-training-and-export-gguf)

</details>

<details>
<summary><strong>Choose a training objective and see its commands</strong></summary>

| Starting point | Method | Command |
| --- | --- | --- |
| Labeled examples | LoRA, DoRA, rsLoRA, LoRA+, PiSSA, OLoRA, LoftQ, per-expert MoE adapters, or full fine-tuning | [`train`](docs/cli/train.md) |
| Limited memory | QLoRA with NF4, FP4, MXFP4, or int8, plus quantization-aware training | [`train --quantization` or `--qat`](docs/cli/train.md) |
| Chosen and rejected answers | DPO, robust DPO, IPO, hinge, SimPO, ORPO | [`preference`](docs/cli/preference.md) |
| Individually rated completions | KTO | [`preference --loss kto`](docs/cli/preference.md) |
| A reward function | GRPO, DAPO, Dr. GRPO, GSPO | [`grpo`](docs/cli/grpo.md) |
| Teacher outputs | Online, cached, progressive, cross-vocabulary, or reward-guided distillation | [`distill`](docs/cli/distill.md), [`rlkd`](docs/cli/rlkd.md) |
| Raw text or a new architecture | Full-parameter pretraining with document masking, or block diffusion training for DiffusionGemma | [`pretrain`](docs/cli/pretrain.md), [`train-diffusion`](docs/cli/train-diffusion.md) |
| A draft checkpoint | Multi-token prediction or block-diffusion drafting | [`train-mtp`](docs/cli/train-mtp.md), [`train-draft`](docs/cli/train-draft.md) |

The [training guide](docs/training/overview.md#training-infrastructure) covers sequence packing, gradient checkpointing, optimizers, learning-rate schedules, and resuming from checkpoints. Adapters use the PEFT layout, with `adapter_config.json` beside `adapter_model.safetensors`.

</details>

### Supported models

The [architecture registry](crates/pmetal-core/src/model_type.rs) covers **36 language model architectures**. Of these, **34** support LoRA, **20** support expert offload, and **17** support vision. These capabilities overlap and depend on the checkpoint. Check the [model matrix](docs/models/supported.md) for exact variants and [known limits](docs/models/supported.md#not-supported-yet).

- **Language and vision** — Qwen, Llama, Gemma, DeepSeek, Mistral, Mixtral, Kimi, GLM, Phi, GPT-OSS, Granite, and more. PMetal detects the architecture from the checkpoint.
- **Encoders** — BERT, RoBERTa, XLM-RoBERTa, CamemBERT, DistilBERT, and ModernBERT for [embeddings and contrastive training](docs/models/supported.md#embedding--encoder-models).
- **Packed weights** — Supported MLX, NVFP4, FP8, and MXFP4 checkpoints can stay packed during inference. [GGUF support](docs/models/supported.md#gguf-checkpoints) varies by architecture and tensor type.

<details>
<summary><strong>Watch · Fuse an adapter and export a smaller GGUF</strong> (9s)</summary>

<a href="public/demos/export.mp4?raw=true">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="public/demos/export-still.webp">
    <img src="public/demos/export.webp" width="832" alt="Fused weights shrink from 1,503.3 MB to 396.7 MB in Q4_K_M GGUF. Both versions predict the same label on the held-out request.">
  </picture>
</a>

[Download MP4](public/demos/export.mp4?raw=true) · [Try the commands](examples/showcases.md#stream-training-and-export-gguf)

</details>

<details>
<summary><strong>Merge, calibrate, and export weights</strong></summary>

[Merge](docs/models/merging.md) checkpoints tensor by tensor. Choose from 17 CLI strategies including SLERP, TIES, DARE, and DELLA. Fisher and RegMean are available through YAML or the library.

For [GGUF export](docs/models/quantization.md), choose from 33 methods including K-quants, IQ1–IQ4, ternary, and block floating point. An [importance matrix](docs/cli/imatrix.md) identifies weights that need more precision. KL calibration selects tensor types against a bits-per-weight budget. [MLX output](docs/models/quantization.md#mlx-format) is available for supported checkpoints.

</details>

### Speech, images, music, and video

Each workflow uses a compatible media checkpoint. [Serving options](docs/cli/serve.md) let you load media models alongside a language model or run them independently.

| Workflow | Models and commands |
| --- | --- |
| Speech | [Speak](docs/cli/speak.md) with Qwen3-TTS or Kokoro. [Transcribe](docs/cli/transcribe.md) with Qwen3-ASR, Cohere Transcribe, or Whisper. [Align words](docs/models/speech.md), [vocode audio](docs/cli/vocode.md), or fine-tune [speech synthesis](docs/cli/train-tts.md) and [recognition](docs/cli/train-asr.md). |
| Images | [Generate or edit](docs/cli/image.md) with FLUX.1 and [upscale](docs/cli/upscale.md) with Kandinsky ImageSR. |
| Music | [Compose](docs/cli/compose.md) from a description with ACE-Music-V1-Flash. |
| Video | [Generate from text or an image](docs/cli/video.md) with Wan2.1, Wan2.2, or LTX-Video. |

## Hardware support

Run `pmetal info` to see your GPU, Neural Engine, measured memory bandwidth, and working-set limit. `pmetal doctor` checks the runtime and Metal libraries. The [hardware guide](docs/hardware-support.md) maps chip families to features and OS requirements.

- **GPU** — [PMetal’s Rust runtime](crates/pmetal-runtime/) uses [MLX](https://github.com/ml-explore/mlx) alongside custom Metal kernels for attention, recurrent layers, and optimizer updates. Use [`infer --backend direct-metal`](docs/cli/infer.md#which-engine-decodes) to run supported GGUF and SafeTensors decoders directly on Metal.
- **Neural Engine** — Supported models can use `infer --ane` or `serve --ane`, including GPU and ANE co-execution. [ANE training](docs/cli/train.md) is experimental.
- **M5 and later** — GPU neural accelerators (NAX) require macOS 26.2 or later. Metal 4.1 kernels require macOS 27 or later. See [Apple Silicon internals](docs/hardware/apple-silicon.md) and [kernel tuning](docs/hardware/kernel-tuning.md).

### Multi-Mac cluster

Preview how to place a large model before starting a cluster. This example asks PMetal to plan for 80 layers, 140 GiB of weights, and a 4 GiB cache.

```bash
pmetal cluster preview --layers 80 --weight-gb 140 --kv-gb 4
```

The [cluster guide](docs/cli/cluster.md) covers the shared secret, peer discovery, Thunderbolt 5 RDMA checks, and sharding across Macs with different amounts of memory. Use `cluster infer` for pipeline, tensor, or hybrid parallel inference. For data-parallel training, run `train --distributed-auto` on each configured Mac.

<details>
<summary><strong>Watch · Plan an 80-layer split across two Macs</strong> (9s)</summary>

<a href="public/demos/cluster.mp4?raw=true">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="public/demos/cluster-still.webp">
    <img src="public/demos/cluster.webp" width="832" alt="The placement planner assigns 54 layers and 26 layers to two simulated Macs with different memory budgets.">
  </picture>
</a>

[Download MP4](public/demos/cluster.mp4?raw=true) · [Try the commands](examples/showcases.md#plan-a-two-mac-split)

</details>

## Build with PMetal

| Interface | Entry point |
| --- | --- |
| [Python](docs/python/quick-start.md) | [Install the Python SDK](docs/installation.md#python-sdk) for inference, typed training jobs, callbacks, and [lower-level control](docs/python/full-control.md). |
| [Rust SDK](docs/sdk/overview.md) | Enable the [features](docs/configuration/feature-flags.md) you use. Start with the [examples](crates/pmetal/examples/) or [API reference](https://epistates.github.io/pmetal/pmetal/). |
| [Swift and C](crates/pmetal-ffi/README.md) | Build `pmetal-ffi` with `--features native` for C99 and SwiftPM (`PMetalKit`), streaming generation, and cancellation. |
| [Node.js and Bun](crates/pmetal-node/) | Use the TypeScript wrapper around the native library through `koffi` or `bun:ffi`. |
| [MCP server](docs/cli/mcp.md) | Launch `pmetal mcp` over stdio. Its 68 tools let a client manage models and datasets, start jobs, inspect logs, and steer training. |

<details>
<summary><strong>Python and Rust examples</strong></summary>

### Python

```python
import pmetal

from pathlib import Path

print(pmetal.infer("./base", Path("request.txt").read_text(), chat=True))
```

For training in-process, pass a `TrainSpec` and callbacks to `pmetal.Trainer`. See the [Python package](crates/pmetal-py/README.md) for wheel compatibility and examples.

### Rust SDK

From an async function with the training features enabled, call the same [training orchestrator](docs/sdk/training-and-adaptation.md) as the CLI.

```rust
use pmetal::trainer::orchestrator::{TrainingJobConfig, run_training};

let config = TrainingJobConfig::builder()
    .model_id("./base")
    .dataset("train.jsonl")
    .output_dir("./rust-output")
    .build();

let result = run_training(config, None, Vec::new()).await?;
println!("final loss {:.4}", result.final_loss);
```

[Inference and serving](docs/sdk/inference-and-serving.md) · [Training and adaptation](docs/sdk/training-and-adaptation.md) · [Manual training loop](docs/sdk/advanced.md)

</details>

## Installation

For a prebuilt install, follow the [download and checksum instructions](docs/installation.md#prebuilt-binaries). Keep `pmetal` and its matching `mlx.metallib` together. The desktop app, standalone CLI, and Python wheel are separate downloads.

<details>
<summary><strong>Install from Cargo or build from source</strong></summary>

Builds require Rust 1.95 or later, CMake, Xcode command line tools, and the Metal toolchain. A checkout pins Rust in [`rust-toolchain.toml`](rust-toolchain.toml). See [build prerequisites](docs/installation.md#requirements).

```bash
cargo install pmetal --features product
```

Or build a checkout.

```bash
git clone https://github.com/Epistates/pmetal.git
cd pmetal
cargo build --release --locked -p pmetal --features product
./target/release/pmetal info
```

The default Cargo build includes the training CLI. `product` adds the terminal UI, server, MCP, distributed execution, and media tools. To build the [Tauri and Svelte desktop app](crates/pmetal-gui/README.md), install Bun and run the following from the repository root.

```bash
cd crates/pmetal-gui
bun install
bun tauri build
```

</details>

## Development

[Contributing guide](CONTRIBUTING.md) · [Workspace crates](crates/) · [Documentation index](docs/README.md) · [Changelog](CHANGELOG.md) · [Security policy](SECURITY.md)

```bash
just test         # Run workspace tests with Metal tests serialized
just preflight    # Run the preflight checks
just kani-verify  # Check the ring all-reduce and topology proofs
```

You can also work on an [offline optimization challenge](challenges/README.md) with Python 3.11+ on a machine without Apple Silicon.

### Community benchmarks and hardware sponsorship

Core development uses an 8 GB M1 and a 128 GB M4. To contribute results from your Mac, follow the [benchmark guide](docs/benchmarks.md#running-the-receipt-generators) and submit a [benchmark receipt](.github/ISSUE_TEMPLATE/benchmark-receipt.yml). The scripts record interleaved timings and quality checks so others can examine the evidence.

M5 and later hardware is especially useful for validating NAX kernels. To offer a loan or sponsor testing, [open an issue](https://github.com/Epistates/pmetal/issues).

## License

Choose [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE). See [third-party notices](THIRD_PARTY_NOTICES) for attributions. PMetal builds on [MLX](https://github.com/ml-explore/mlx) and [Tauri](https://tauri.app). Kernel implementations cite their source papers and reference code.
