[![Crates.io](https://img.shields.io/crates/v/pmetal.svg)](https://crates.io/crates/pmetal)
[![Docs](https://img.shields.io/badge/docs-API-blue.svg)](https://epistates.github.io/pmetal/pmetal/)
[![Rust](https://img.shields.io/badge/rust-1.95+-orange.svg)](https://www.rust-lang.org)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](LICENSE-MIT)
[![Platform](https://img.shields.io/badge/platform-macOS%2014%2B%20(Apple%20Silicon)-lightgrey.svg)](https://www.apple.com/macos)

# PMetal

**Powdered Metal**: fine-tuning, inference and serving for Apple Silicon, written in Rust.

PMetal trains and runs large language models on the Mac's GPU and Neural Engine, with no Python or CUDA in the loop. One tensor runtime (MLX under it, PMetal's own Metal kernels beside it) sits under a command line, a terminal UI, a desktop app, an MCP server, Python bindings and a Rust SDK.

What sets it apart:

- **One job spec for every surface.** Each command's fields, defaults, ranges and checks are defined once in `pmetal-core`; the CLI, TUI, GUI, MCP server and Python bindings are generated from it, so they cannot drift apart.
- **Fine-tuning with the full LoRA family.** LoRA, QLoRA, DoRA, rsLoRA, LoRA+ and PiSSA/OLoRA/LoftQ initialisation, with one adapter per routed expert on MoE models and QLoRA on NVFP4 checkpoints (the base stays packed). Adapters are written in the PEFT layout and agree with PEFT to 4e-6 in logits both ways.
- **Training adapts the model the server runs.** LoRA attaches to the same module graph inference uses, and the architectures are checked against reference outputs from `transformers`, so what you tune is what you serve.
- **Drafters trained on a Mac.** `train-mtp` and `train-draft` produce MTP predictors and DFlash block-diffusion drafts; `infer --mtp`, `infer --draft-model` and `dflash` use them for exact speculative decoding (every drafted token is verified).
- **Packed weights stay packed.** NVFP4, FP8 and MXFP4 checkpoints run in their stored form, `--isq` adds dynamic layer-sensitivity in-situ quantization, MoE experts stream from SSD (direct GGUF or packed) with hardware-gated `--expert-prefetch`, and the KV cache can be TurboQuant-compressed to 2 to 4 bits.
- **One server, three API families + built-in `/admin`.** OpenAI (`chat/completions`, `completions`, `responses` HTTP + RFC 6455 WebSocket, `embeddings`, `rerank`, `audio/speech`, `audio/transcriptions`, `audio/music`, `images/generations`, `images/edits`, `images/upscale`, `videos/generations`), Anthropic Messages, and native Ollama (`/api/*` and `/ollama/api/*`), with an embedded zero-CDN `/admin` control plane, dynamic multi-model LRU pooling (`--dynamic`), block-paged RAM/SSD & VLM prefix caching, hot-swappable multi-LoRA adapters (`/v1/adapters`) batched via `ActiveLoraBatch`, incremental tool-call streaming, grammar-constrained JSON-schema output, vision input (6 wired families), adaptive speculation, and continuous batching over quantized/TurboQuant `FusedBatchKVCache`.
- **The Neural Engine, for training and inference.** Whole-model inference on the ANE (int8 and 6D LUT4/LUT6 palettized weights, dynamic FP16 preflight scaling, multi-layer chunking, `SplitArgmaxHead`, GPU+ANE co-execution, DFlash drafting), and a dynamic ANE training path.
- **Quantization you can budget.** GGUF output across 33 methods (including all 7 `IQ1`–`IQ3` importance-matrix encoders) with KL-calibrated per-tensor types (`--kl-validate`, `--target-bpw`) and `--ple-precision`.
- **Multi-Mac cluster & SSD layer streaming.** Thunderbolt 5 RDMA / JACCL capability probing (`cluster rdma`), unequal-RAM heterogeneous pipeline auto-sharding (`cluster plan`), live PP/TP/hybrid distributed inference (`cluster infer`), ranked placement planning across `MlxJacclRdma`, `HybridJacclPp`, `MlxRing`, `DisaggregatedPd`, and zero-copy `SsdStreamed` (`cluster preview`), plus authenticated, encrypted Thunderbolt-preferred ring all-reduce for training (`ZeRO-1/2` and `DiLoCo` in `pmetal-distributed`).

Around that: GRPO, DAPO and GSPO; DPO, IPO, SimPO, ORPO and KTO; distillation; embedding-model training; pretraining; Hugging Face Hub search, download, upload and verification; model merging; and LoRA fusing.

## Quick start

```bash
brew install epistates/tap/pmetal

pmetal train --model Qwen/Qwen3-0.6B --dataset train.jsonl --output ./output
pmetal infer --model Qwen/Qwen3-0.6B --lora ./output/adapter_model.safetensors \
  --prompt "Explain quantum entanglement" --chat
pmetal serve --model Qwen/Qwen3-0.6B --port 8080
```

`train.jsonl` holds chat messages, ShareGPT, Alpaca, prompt/completion or plain text rows; the format is detected from the columns (see [Dataset formats](docs/training/overview.md#dataset-formats)). Models download from the Hugging Face Hub on first use. Other ways to install are under [Installation](#installation).

## Use PMetal your way

### Command line

```bash
# Fine-tune with LoRA (sequence packing and gradient checkpointing are on by default)
pmetal train --model Qwen/Qwen3-0.6B --dataset train.jsonl --output ./output \
  --lora-r 16 --batch-size 4 --learning-rate 2e-4

# QLoRA: the base model is packed to NF4 on the GPU
pmetal train --model Qwen/Qwen3-0.6B --dataset train.jsonl --quantization nf4

# Preference tuning, GRPO and distillation
pmetal preference --model Qwen/Qwen3-0.6B --dataset pairs.jsonl --loss dpo
pmetal grpo --model Qwen/Qwen3-0.6B --dataset reasoning.jsonl --reasoning-rewards
pmetal distill --teacher Qwen/Qwen3-4B --student Qwen/Qwen3.5-0.8B-Base --dataset train.jsonl

# Search the Hub with a fit estimate for this Mac, then merge, fuse and quantize
pmetal search "qwen 0.6b" --detailed
pmetal merge --model-a model-a --model-b model-b --method slerp --t 0.5 --output merged
pmetal fuse --model Qwen/Qwen3-0.6B --lora ./output/adapter_model.safetensors --output ./fused
pmetal quantize --model ./fused --output model.gguf --method q4_k_m

# Perplexity on a dataset, and a benchmark
pmetal eval --model Qwen/Qwen3-0.6B --dataset eval.jsonl
pmetal eval --model Qwen/Qwen3-0.6B --task gsm8k --limit 50
```

Speculative decoding with a Qwen3.6 checkpoint that bundles its own multi-token-prediction head, and with a predictor you trained yourself:

```bash
pmetal infer --model Qwen/Qwen3.6-35B-A3B --mtp --prompt "Explain monotonic queues."

pmetal tokenize --input train.jsonl --output ./tok --tokenizer Qwen/Qwen3.6-35B-A3B
pmetal train-mtp --model Qwen/Qwen3.6-35B-A3B --family qwen3-next \
  --shards ./tok/shard_00000.bin --output ./qwen-mtp
pmetal infer --model Qwen/Qwen3.6-35B-A3B --mtp --mtp-model ./qwen-mtp --prompt "Explain monotonic queues."
```

`pmetal <command> --help` lists every option; each command is documented under [`docs/cli/`](docs/cli/).

| Workflow | Commands | Description |
|----------|----------|-------------|
| **Training** | `train`, `pretrain`, `preference` (alias `dpo`), `grpo`, `rlkd`, `distill`, `embed-train`, `train-mtp`, `train-draft`, `train-diffusion`, `train-tts`, `train-asr` | SFT/LoRA/QLoRA/DoRA (`--full`, `--ane`, `--tune-vision`), pretraining, DPO/IPO/SimPO/ORPO/KTO, GRPO/DAPO/GSPO, RLKD, distillation, encoders, speculative drafters, block diffusion, and speech fine-tuning |
| **Inference & Serving** | `infer`, `decide`, `serve`, `dflash`, `run`, `start`, `list` | Single-prompt chat/tools/vision/speculation, Clef one-pass decisions, OpenAI/Anthropic/Ollama/Media HTTP + WS server, DFlash decoding, and quick-run/daemon helpers |
| **Media** | `speak`, `transcribe`, `vocode`, `image`, `upscale`, `compose` (alias `music`), `video` | Qwen3-TTS & Kokoro-82M speech, Qwen3-ASR / Cohere Transcribe 2.0 / Whisper STT, BigVGAN vocoding, FLUX.1 image gen/edit, Kandinsky ImageSR 2.0 upscaling, ACE-Music-V1-Flash songs, and Wan2.2/Wan2.1/LTX-Video generation |
| **Model & Data Tools** | `search`, `download`, `upload`, `verify`, `fit`, `dataset`, `tokenize`, `merge`, `fuse`, `quantize`, `imatrix`, `pack-experts`, `ollama` | Hub ops & device fit, dataset prep + `dataset synth`, pretraining shards, 17-strategy CLI merging, LoRA fusing, 33-method GGUF/MLX quantization, imatrix calibration, MoE SSD packing, and Ollama Modelfiles |
| **Ops & Cluster** | `eval`, `bench`, `bench-gen`, `bench-workload`, `bench-corpus`, `bench-gdn`, `cluster`, `tui`, `dashboard`, `mcp`, `mcp-client`, `info`, `memory`, `doctor`, `setup`, `top`, `log`, `init`, `update`, `plugin`, `completions` | Evaluation & benchmarks, multi-Mac cluster (`keygen`, `rdma`, `plan`, `preview`, `status`, `up`, `infer`, `bench`, `pipeline-bench`), 37-tab TUI, 68-tool MCP server & client, diagnostics, live monitoring, plugins, and shell completions |

`serve` and `mcp` are in the prebuilt binary and the Homebrew formula; if you build from source, add `--features product`.

### Terminal UI

<img src="public/pmetal_tui.png" alt="pmetal screenshot showing TUI" style="width: 100%; max-width: 100%; margin: 20px 0;"/>

```bash
pmetal tui
```

37 tabs covering 31 of the 39 job specs in `pmetal-core`. Every job tab is a form built from the command's job spec; `S` shows the exact `pmetal` command and starts it as a supervised child process with a scrollable log, and quitting stops what you started.

| Group | Tabs |
|-------|------|
| **System & Data** | `System`, `Models`, `Datasets`, `Tokenize` |
| **Training** | `Training`, `EmbedTrain`, `Pretrain`, `Distill`, `RLKD`, `GRPO`, `Preference`, `TrainMTP`, `TrainDraft`, `Diffusion`, `TrainTTS`, `TrainASR` (`L` steers LR on running jobs) |
| **Monitoring** | `Monitor` (live loss, LR, throughput), `Jobs` (session + on-disk runs and logs) |
| **Inference & Media** | `Inference` (warm `pmetal serve` chat + sidebar), `DFlash`, `Decide`, `Serve`, `Speak`, `Transcribe`, `Image`, `Upscale`, `Compose`, `Video`, `Vocode` |
| **Model Ops & Eval** | `Fuse`, `Quantize`, `IMatrix`, `PackExp`, `Merge`, `Bench`, `Eval`, `Modelfile` |

`Ctrl+P` jumps to any tab, `Tab`/`Shift+Tab` cycle, `Alt+1`..`Alt+9` pick one of the first nine, `?` lists the keys of the current tab. See [`docs/cli/tui.md`](docs/cli/tui.md).

### Desktop app

<img src="public/pmetal_gui.png" alt="pmetal screenshot showing GUI" style="width: 100%; max-width: 100%; margin: 20px 0;"/>

A Tauri + Svelte app. Every `pmetal` command has a form drawn from its job spec, so the app cannot drift from the command line. Pages: Dashboard, Jobs, Train, Run (chat, server, DFlash), Models and Datasets (local and Hub), Tools (merge, fuse, quantize, Modelfile, pack experts), Measure (perplexity, benchmarks), Advanced and Settings.

Jobs run as `pmetal` processes under the shared job supervisor (the app bundles the CLI), carry on while you use other pages and are stopped when you quit. A Hugging Face token is kept in the macOS Keychain. Download the app from the [Releases](https://github.com/Epistates/pmetal/releases) page, or run it from source:

```bash
cd crates/pmetal-gui && bun install && bun tauri dev
```

### MCP server

`pmetal mcp` exposes 68 tools over stdio for Claude Desktop, Claude Code and other MCP clients: training, inference, model and dataset operations, device information and job control, with read-only resources and prompts. The tools are generated from the same job specs. See [`docs/cli/mcp.md`](docs/cli/mcp.md).

### Python

PyO3 bindings, one `abi3` wheel for CPython 3.11–3.15 (plus free-threaded 3.14t) on macOS 14+ Apple Silicon, linked against a shared relocatable `libpmetal_mlx.dylib` with zero-copy `ExternalBuffer` support. Commands are exposed as 31 typed spec classes (`TrainSpec`, `GrpoSpec`, `MergeSpec`, ...) with the command line's fields, defaults and checks.

```python
import pmetal

# Fine-tune in this process (releases the GIL; Ctrl-C stops after the step and keeps the weights)
spec = pmetal.TrainSpec(model="Qwen/Qwen3-0.6B", dataset="train.jsonl", epochs=3, lora_r=16)
result = pmetal.Trainer(spec, callbacks=[pmetal.LoggingCallback(10)]).train()
print(result.final_loss, result.total_steps, result.weights_path)

# Any other command, as the command line runs it
pmetal.run(pmetal.MergeSpec(model_a="a", model_b="b", output="merged"))

# Inference
model = pmetal.Model.load("Qwen/Qwen3-0.6B")
print(model.generate("The capital of France is", max_tokens=16, temperature=0.0))
print(pmetal.infer("Qwen/Qwen3-0.6B", "What is 2+2?", chat=True, no_thinking=True))
```

See [`crates/pmetal-py/README.md`](crates/pmetal-py/README.md) and [`docs/python/`](docs/python/quick-start.md).

### Rust SDK

`pmetal` re-exports every sub-crate behind a feature flag, so one dependency gets you the framework. `orchestrator::run_training` is the one-call entry point the CLI itself uses:

```rust
use pmetal::trainer::orchestrator::{TrainingJobConfig, run_training};

let config = TrainingJobConfig::builder()
    .model_id("Qwen/Qwen3-0.6B")
    .dataset("train.jsonl")
    .output_dir("./output")
    .build();

let result = run_training(config, None, Vec::new()).await?;
println!("final loss {:.4} over {} steps", result.final_loss, result.total_steps);
```

Inference goes through the model dispatcher:

```rust
use pmetal::models::generate;
use pmetal::prelude::*;

let model_dir = pmetal::hub::resolve_model_path("Qwen/Qwen3-0.6B", None, None).await?;
let mut model = DynamicModel::load(&model_dir)?;
let tokenizer = Tokenizer::from_model_dir(&model_dir)?;

let input_ids = tokenizer.encode_with_special_tokens("What is 2+2?")?;
let output = generate(
    |input| model.forward(input, None),
    &input_ids,
    GenerationConfig::sampling(256, 0.7),
)?;
println!("{}", tokenizer.decode(&output.token_ids[input_ids.len()..])?);
```

For step-by-step control use the crates directly (`pmetal_trainer::TrainingLoop`, `pmetal_models::DynamicModel`, `pmetal_lora::DynamicLoraModel`, `pmetal_distill::Distiller`). Every code block in each crate's README is compiled as a doctest. See [`crates/pmetal/examples/`](crates/pmetal/examples/) and [`docs/sdk/advanced.md`](docs/sdk/advanced.md).

## Supported models

### Language models

Loaded from the Hugging Face Hub or a local directory; the architecture is detected from `config.json`. `ARCHITECTURE_REGISTRY` registers **36** architectures (**20** MoE-offloadable, **17** vision-capable, **34** LoRA-trainable). A `model_type` that is not listed is refused by name and never run as a similar family (see [Not supported yet](docs/models/supported.md#not-supported-yet)).

| Family | Variants | `model_type` values |
|--------|----------|---------------------|
| Llama | 2, 3, 3.1, 3.2, 3.3 | `llama`, `llama3` |
| Llama 4 | Scout, Maverick (vision; MoE offload) | `llama4`, `llama4_text` |
| Llama 3.2 Vision | 11B, 90B (image input) | `mllama`, `mllama_text_model` |
| Qwen 2 / 2.5 / VL / Omni | dense, Qwen2-VL, Qwen2.5-VL, Qwen2.5-Omni / Qwen2-Audio thinker | `qwen2`, `qwen2_5`, `qwen2_vl`, `qwen2_5_vl`, `qwen2_5_omni`, `qwen2_audio` (and `_text`) |
| Qwen 3 / VL | dense, Qwen3-VL (3D M-RoPE + DeepStack; image and video) | `qwen3`, `qwen3_vl` (and `_text`) |
| Qwen 3 MoE / VL-MoE / Omni | Qwen3-30B-A3B, Qwen3-VL-MoE, Qwen3-Omni-MoE thinker (MoE offload) | `qwen3_moe`, `qwen3moe`, `qwen3_vl_moe`, `qwen3_omni_moe` (and `_text`) |
| Qwen 3.5 / 3.6 / 3.8 | hybrid Gated DeltaNet, dense and MoE; image, video, `fish_omni` audio, `minicpmo` (MiniCPM-o 5.5) | `qwen3_next`, `qwen3next`, `qwen3_5`, `qwen3_5_moe`, `qwen3_6`, `qwen3_6_moe`, `fish_omni`, `fish_qwen3_omni`, `minicpmo` (and `_text`) |
| Qwen 4 / 3.8 Flash Next | sparse attention + GDN + PLE n-gram tables (packed MLX / NVFP4 / GGUF) | `qwen4_moe`, `qwen4_exp` (and `_text`, aliases) |
| DeepSeek / GLM-5 DSA / Kimi K2 | V2, V3, R1, V3.2, GLM-5 DSA, Kimi K2/K2.5/VL (MLA, lazy MoonViT) | `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `deepseek2`, `glm_moe_dsa`, `kimi_k2`, `kimi_k25`, `kimi_vl` |
| DeepSeek V4 / V4.1 Flash | mHC, Engram n-gram memory, sparse MLA / shared-KV MQA, `hash_moe` | `deepseek_v4`, `deepseek_v41`, `deepseek_v41_text`, `memt_deepseek_v4` |
| Kimi Linear / K3 / K3.1 | hybrid KDA + MLA + MoE, optional BlockAttnRes, lazy MoonViT | `kimi_linear`, `kimi_k3`, `kimi_k31` |
| Mistral / Mistral 3 / Pixtral | 7B, Mistral 3, Ministral 3 (QK-norm / SWA), Pixtral vision-language | `mistral`, `mistral3`, `ministral`, `ministral3`, `pixtral` |
| Mistral 4 / Large 4 | MLA + DSA sparse indexer, cross-layer KV sharing, MoE, lazy Pixtral | `mistral4`, `mistral_large4` |
| Mixtral | 8x7B, 8x22B sparse MoE (MoE offload) | `mixtral` |
| OLMoE | AllenAI sparse MoE (`OLMoE-1B-7B`; MoE offload) | `olmoe` |
| GLM-4.5 / 4.6 / 4.7 MoE | sparse MoE with shared experts (MoE offload) | `glm4_moe`, `glm4moe`, `glm4_moe_lite`, `glm4moelite` |
| Gemma | 1, 2, 3 | `gemma`, `gemma2`, `gemma3`, `gemma3_text` |
| Gemma 4 | dense and MoE (image input on vision checkpoints) | `gemma4`, `gemma4_text`, `gemma4_unified`, `gemma4_unified_text` |
| DiffusionGemma | dense, MoE | `diffusion_gemma`, `diffusion_gemma_text` |
| Phi | Phi-3, Phi-3.5, Phi-4 | `phi3`, `phi4` |
| Cohere | Command R, R+, R7B, Command A | `cohere`, `cohere2`, `command_r`, `command-r` |
| Granite | 3.x (including MoE), 4.0, 4.0-H | `granite`, `granitemoe`, `granitemoeshared`, `granitemoehybrid` |
| Nemotron-H, Nemotron 3 | hybrid Mamba-2 and attention | `nemotron_h`, `nemotronh`, `nemotron-h` |
| GPT-OSS | 20B, 120B (MXFP4 checkpoints run packed) | `gpt_oss`, `gptoss`, `gpt-oss` |
| Inkling 2 | 2-Mini, 2-Mini-Base; image input | `inkling2`, `inkling2_text`, `inkling2_loop`, `inkling2_loop_text` |
| Muse Glimmer | 1.5 30B text + vision (gated local/global attention; inference-only) | `muse_glimmer`, `muse_glimmer_text` |
| Nanbeige | looped decoder (`Nanbeige4.3-3B`) | `nanbeige` |
| LFM2 / LFM2.5 / LFM2.5-MoE / LFM3 | short-conv + GQA / sliding attention; dense LFM2/2.5 inference-only | `lfm2`, `lfm2_moe`, `lfm2moe`, `lfm2_5_moe`, `lfm3` |
| MiniCPM5 MoE | gated-attention sparse MoE (`MiniCPM5-15B-A2.5B`) | `minicpm5_moe` |
| Flint | sparse MoE + GQA (`Flint 40B-A2.5B`; MoE offload) | `flint`, `flint_moe` |
| MiniMax M3 / M3.1-Flash / VL | hybrid lightning/GQA + QK-norm + MoE + vision (MoE offload) | `minimax_m3`, `minimax_m3_text`, `minimax_m3_flash`, `minimax_m3_vl` |
| Step 5 | GQA + sparse MoE + optional sliding window (MoE offload) | `step5`, `step5_text` |
| Clef | decision models (`pmetal decide`, `/v1/systemone`) | Qwen3, Qwen3.5, and Qwen4-MoE backbones |

Unreleased/preview architectures follow published reference clients; `step5_preview` remains refused until its additional operators land. See [`docs/models/supported.md`](docs/models/supported.md) for the complete 36-architecture matrix (including all model_type aliases and per-family feature support).

Quantized checkpoints load packed: MLX-quantized (affine, mxfp4, nvfp4, mxfp8), NVIDIA ModelOpt NVFP4 and FP8, and gpt-oss MXFP4. Direct `.gguf` files (and GGUF-only directories) also load through the dispatcher for `pmetal infer`, `pmetal eval`, and `pmetal serve` (see [GGUF checkpoints](docs/models/supported.md#gguf-checkpoints)).

**Encoders**: BERT, RoBERTa, XLM-RoBERTa, CamemBERT, DistilBERT and ModernBERT (`bert`, `roberta`, `xlm-roberta`, `xlm_roberta`, `camembert`, `distilbert`, `modernbert`) run for embeddings (`/v1/embeddings`) and train with `pmetal embed-train`.

**Speech**: Qwen3-TTS (CustomVoice, VoiceDesign and Base, with voice cloning) and Kokoro-82M speak via `pmetal speak` and `/v1/audio/speech`; Qwen3-ASR (with Qwen3-ForcedAligner word timings), Cohere Transcribe 2.0 (`CohereLabs/cohere-transcribe-2.0`, `-nano`, `cohere_asr_v2`, 14 languages, verbatim/clean mode, built-in dual 80 ms CTC / 10 ms boundary alignment heads), and Whisper transcribe via `pmetal transcribe` and `/v1/audio/transcriptions`; Qwen3-Omni combines multimodal thinker and speech output; MiniCPM-o 5.5 (`minicpmo`) adds a Qwen3.5-MoE backbone, NaViT 16× vision + Canvas 3-D M-RoPE (`pmetal infer` / `pmetal serve`, video frames passed as images), Whisper-medium audio encoder, and 25 Hz S3 discrete speech token decoder (waveform vocoding uses the checkpoint's external `assets/token2wav_causal_vocoder`). See [`docs/models/speech.md`](docs/models/speech.md).

**Image, music & video**: FLUX.1 (`pmetal image`, `/v1/images/generations`, `/v1/images/edits`), Kandinsky ImageSR 2.0 super-resolution (`pmetal upscale`, `/v1/images/upscale`), ACE-Music-V1-Flash text-to-song synthesis (`pmetal compose`, `/v1/audio/music`), and Wan2.2 / Wan2.1 / LTX-Video generation (`pmetal video`, `/v1/videos/generations`). See [`docs/models/image.md`](docs/models/image.md).

**Fine-tuning** supports LoRA and QLoRA (`--quantization nf4|fp4|mxfp4|int8`) across 34 of 36 registered architectures (`Lfm2` and `MuseGlimmer` are inference-only, `supports_lora: false`). QLoRA packs both dense projections and stacked routed MoE expert projections (`visit_experts_mut`), leaving `lm_head`, MoE routers, and already-packed/FP8 weights as loaded; LoRA adapts routed experts one adapter per expert. Adapters are written in the PEFT layout. DiffusionGemma trains through `train-diffusion`.

**Speculative decoding** (exact: every drafted token is verified, so output quality does not change):

- Gemma 4 MTP assistant checkpoints (`gemma4_assistant`) draft for a Gemma 4 target with `infer --draft-model`.
- Qwen3Next/Qwen3.6 checkpoints with bundled `mtp.*` weights (or a predictor from `train-mtp`) use `infer --mtp`; sampling controls carry through, and acceptance metrics are printed. LoRA and packed expert offload are separate modes: fuse the adapter first to combine them.
- DFlash drafts (including DFlash 2) run with `pmetal dflash` on a Qwen target, or with `infer --ane --draft-model` for a model on the Neural Engine. `train-draft` makes custom drafts.

See [`docs/models/supported.md`](docs/models/supported.md).

## Training methods

Every method below is a command with the same form in the CLI, TUI, GUI, MCP server and Python (the TUI has tabs for the ones in its list above).

| Method | Command | Library |
|--------|---------|---------|
| SFT, LoRA, QLoRA, DoRA, rsLoRA, LoRA+ | `train` (`--quantization`, `--dora`, `--rslora`) | `orchestrator::run_training()` |
| DPO, Robust DPO, IPO, hinge | `preference --loss dpo\|ipo\|hinge` | `PreferenceTrainer` |
| SimPO, ORPO | `preference --loss simpo\|orpo` | `PreferenceTrainer` |
| KTO | `preference --loss kto` | `KtoTrainer` |
| GRPO, DAPO | `grpo` (`--dapo`, `--loss-type`) | `GrpoTrainer` |
| Dr. GRPO, GSPO | `grpo --loss-type dr_grpo\|gspo` | `GrpoConfig::for_dr_grpo`, `for_gspo` |
| Knowledge distillation | `distill` | `Distiller` |
| TAID | `distill --loss-type taid` | `TaidDistiller` |
| RLKD (GRPO plus distillation) | `rlkd` | `RlkdTrainer` |
| Embedding models | `embed-train` | `EmbeddingTrainer` |
| Pretraining | `pretrain` (with `--document-mask`) | `pmetal_trainer` |
| Block diffusion (DiffusionGemma) | `train-diffusion` | `DiffusionGemmaTrainer` |
| MTP and DFlash draft training | `train-mtp`, `train-draft` | `pmetal_trainer::mtp_training` |
| Neural Engine training | `train --ane` (experimental) | `AneTrainingLoop` |

Common to the training commands: optimizers `adamw`, `sgd`, `lion`, `adafactor`, `muon`, `adamw_schedule_free` and `adamw_8bit`; schedules `cosine`, `linear`, `constant`, `cosine_with_restarts`, `polynomial` and `wsd`; adaptive learning-rate control, best-loss checkpoint rollback, `--resume` that restores the optimizer, label smoothing, z-loss and NEFTune, `--cut-cross-entropy`, and live learning-rate steering from the TUI, GUI and MCP server. A training config can also be given as YAML (`pmetal init` writes a sample; see [`docs/configuration/config-file.md`](docs/configuration/config-file.md)). Details: [`docs/training/`](docs/training/overview.md).

## Notable technology

- **Own tensor runtime + decoupled native models** (`pmetal-runtime` + `pmetal-native-models`): arrays, autodiff, compiled graphs, optimizers, and custom Metal 4 / 4.1 / NAX shaders (with MLX 0.33 NAX JIT enabled on macOS 26.2+ / Apple10) in `pmetal-runtime`; standalone optimized native decoders live in `pmetal-native-models`. Custom kernels cover fused Gated DeltaNet / KDA recurrence, fused AdamW, varlen packed SDPA, and ANE weight-gradient GEMMs.
- **TurboQuant KV cache** (`infer --kv-turboquant`, native Qwen3, Qwen3.5 and Llama 4 engines): rotated, Lloyd-Max-quantized keys and values stored bit-packed, 1 to 8 bits per coordinate, with decode attending straight from the packed cache. At head dimension 128 that is 3.8x smaller than bf16 at 4 bits, 4.9x at 3 bits and 7.1x at 2 bits. Sinks and a recent window stay exact; each KV head's keys are centred and scaled from the first tokens the cache sees. On Qwen3-0.6B text this keeps 4-bit keys and values within 0.3% perplexity of bf16 and 3-bit within 2.3%.
- **Neural Engine**: training kernels compiled once, with weights packed beside activations in IOSurfaces; inference with the whole model on the ANE, several layers per program over a KV cache in IOSurfaces, int8 and 6D LUT4/LUT6 palettized weights, `SplitArgmaxHead`, and GPU+ANE co-execution (`infer --ane`, `serve --ane`).
- **Server**: OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses` HTTP + RFC 6455 WS, `/v1/embeddings`, `/v1/rerank`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/music`, `/v1/images/generations`, `/v1/images/edits`, `/v1/images/upscale`, `/v1/videos/generations`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), native Ollama (`/api/*`, `/ollama/api/*`), live multi-LoRA adapters (`/v1/adapters` with heterogeneous `ActiveLoraBatch` batching), embedded `/admin`, and cluster diagnostics (`/v1/cluster/*`), with streaming, incremental tool calls parsed per model family, JSON-schema and `tool_choice` enforced by constrained decoding, `logit_bias`, logprobs (including prompt logprobs with `echo`), `reasoning_content`, images and videos (6 wired families: Qwen2/2.5/3/3.5/4-VL & Omni, MiniCPM-o 5.5, Gemma 4, Llama 3.2 Vision, Muse Glimmer, Inkling 2), prefix caching, `--continuous-batch` over fp16/quantized/TurboQuant `FusedBatchKVCache`, adaptive speculative decoding on the GPU (`--mtp`, `--draft-model`), `--dynamic` multi-model pooling, Prometheus metrics at `/metrics`, optional API keys and CORS origins. See [`crates/pmetal-serve/README.md`](crates/pmetal-serve/README.md).
- **Datasets**: JSONL, JSON, Parquet, Arrow and CSV, or a directory of shards; messages, ShareGPT, Alpaca, prompt/completion, reasoning and plain-text rows are detected automatically. `pmetal dataset` analyzes, converts, filters, splits, prepares, and synthesizes (`dataset synth`) them.
- **Merging**: 19 strategies in the library (17 on the command line: linear, SLERP, TIES, DARE-TIES, DARE-Linear, DELLA, DELLA-Linear, task arithmetic, Breadcrumbs, Breadcrumbs-TIES, Model Stock, consensus, Multi-SLERP, nearswap, passthrough, RAM, RAM+, plus `--config` YAML recipes; `fisher` and `regmean` via YAML/library), streamed tensor by tensor from memory-mapped checkpoints, with FP8 inputs, layer slices, MoE expert alignment, and reproducible masks. See [`docs/models/merging.md`](docs/models/merging.md).
- **Quantization**: GGUF (33 methods including K-quants, all 7 `IQ1`–`IQ3` importance-matrix encoders, `IQ4_NL`, `IQ4_XS`, ternary, MXFP4 and NVFP4, with importance matrices measured by `pmetal imatrix` or on the fly with `--calibration-dataset`, KL-calibrated `--kl-calibrate --target-bpw`, `--kl-validate`, and `--ple-precision`) and MLX-format output. See [`docs/models/quantization.md`](docs/models/quantization.md).
- **Distillation**: online, offline (compressed top-k, int8/int4 or sampled logit caches) and progressive; KL, reverse KL, Jensen-Shannon, skew KL, soft cross-entropy, MSE and cross-vocabulary universal-logit losses; rationale distillation; on-policy generation. See [`docs/training/distillation.md`](docs/training/distillation.md).

## Multi-Mac cluster

Connect two or more Apple Silicon Macs for data-parallel training. PMetal enumerates every network interface, advertises over mDNS and forms a ring biased toward the fastest fabric: Thunderbolt over Ethernet over Wi-Fi, without configuration. Links between ranks are authenticated and encrypted with a shared cluster secret, so every Mac needs the same one.

```bash
# Once, on one Mac; copy ~/.pmetal/cluster_secret (mode 600) to every other Mac
pmetal cluster keygen

# On every Mac
pmetal cluster rdma          # inspect Thunderbolt 5 RDMA / JACCL readiness & wire ABI tag
pmetal cluster preview --layers 80 --weight-gb 140 --kv-gb 4  # ranked cluster & SSD-streamed placement plans
pmetal cluster status        # local interfaces and any peers already announcing
pmetal cluster up            # join the cluster and hold the connection open
pmetal cluster bench --mb 64 --iters 10                 # all-reduce throughput per fabric
pmetal cluster pipeline-bench --tokens 16 --layers 32   # pipeline activation transport

# Distributed training: run the same command on each Mac at the same time
pmetal train --model Qwen/Qwen3-0.6B --dataset train.jsonl --distributed-auto
```

Wired today: gradient all-reduce for multi-machine training, live pipeline-parallel / tensor-parallel / hybrid distributed inference (`pmetal cluster infer`), fabric-aware ring formation with fallback when a cable is unplugged, gradient compression (`--compression-strategy none|topk|fp16|random`), live Thunderbolt 5 RDMA / JACCL readiness probing (`cluster rdma`), ranked placement planning across `LocalMetal`, `MlxJacclRdma`, `HybridJacclPp`, `MlxRing`, `DisaggregatedPd`, and zero-copy `SsdStreamed` safetensors streaming (`cluster preview`), live TCP disaggregated KV prefill streaming in `pmetal-serve`, and a transport-tested pipeline harness.

## Community Benchmarks & Hardware Sponsorship

We want every published performance number to be reproducible, thermally fair, and tamper-evident. PMetal includes two stdlib-only receipt generators that seal measurements with a SHA-256 digest:

```bash
# 1. Verify the receipt scripts locally
python3 scripts/perf_receipt.py --self-test
python3 scripts/quality_receipt.py --self-test

# 2. Run an interleaved ABBA (A, B, B, A) benchmark comparing two commands
python3 scripts/perf_receipt.py \
  --name decode_compare \
  --pairs 2 \
  --cmd-a "pmetal infer --model Qwen/Qwen3-0.6B --prompt 'Explain gravity.' --max-tokens 128 --temperature 0" \
  --cmd-b "pmetal infer --model Qwen/Qwen3-0.6B --prompt 'Explain gravity.' --max-tokens 128 --temperature 0" \
  --out perf_receipt.json

# 3. Record a quality receipt (KL divergence, top-1 agreement, tool margin, needle recall)
python3 scripts/quality_receipt.py \
  --name q4_eval \
  --model-id Qwen/Qwen3-0.6B \
  --quant-mode q4 \
  --kl 0.008 --top1 0.992 --tool-margin 2.4 --needle-recall 1.0 \
  --out quality_receipt.json

# 4. Re-verify any receipt digest before submitting
python3 scripts/perf_receipt.py --verify perf_receipt.json
python3 scripts/quality_receipt.py --verify quality_receipt.json
```

Have an **M1, M2, M3, M4, or M5+** Mac? Open a **Benchmark Receipt** issue using [`.github/ISSUE_TEMPLATE/benchmark-receipt.yml`](.github/ISSUE_TEMPLATE/benchmark-receipt.yml) with your receipt JSON and (optionally) apples-to-apples baselines against `mlx-lm`, `oMLX`, `llama.cpp`, `Strata`, or `TensorFold`. Verified community results are published in [`docs/benchmarks.md`](docs/benchmarks.md).

**Hardware testing & sponsorship.** Core development currently tests on **M1 (8 GB)** and **M4 (128 GB)**. We do not yet have M5+ Apple Silicon hardware in-house to validate NAX kernels and Apple10 performance directly. If you would like to sponsor or loan M5+ verification hardware (or help fund test hardware), please open an issue on [GitHub Issues](https://github.com/Epistates/pmetal/issues) to coordinate.

## Hardware support

PMetal detects the Apple Silicon generation, tier, core counts, memory bandwidth and features at startup and tunes itself. Run `pmetal info` to see what it found.

| Chip family | GPU family | NAX | ANE | Status |
|-------------|-----------|-----|-----|--------|
| M1 / Pro / Max / Ultra | Apple7 | - | yes | Supported |
| M2 / Pro / Max / Ultra | Apple8 | - | yes | Supported |
| M3 / Pro / Max / Ultra | Apple9 | - | yes | Supported |
| M4 / Pro / Max | Apple9 | - | yes | Supported |
| M5 and later | Apple10 | yes | yes | Supported |

macOS 14 (Sonoma) or later. NAX (the neural accelerators in M5-generation GPU cores) is used through MLX's NAX kernels on macOS 26.2 or later. An Ultra is treated as two Max dies joined by UltraFusion. Details: [`docs/hardware-support.md`](docs/hardware-support.md).

## Installation

**Homebrew** (builds the CLI, TUI, server and MCP server from source against the pinned MLX):

```bash
brew install epistates/tap/pmetal
```

**Prebuilt binary.** Use the GitHub CLI (`gh`) to download and verify the latest [release](https://github.com/Epistates/pmetal/releases), then install `pmetal` and its matching `mlx.metallib`.

```bash
(
set -e
cd "$(mktemp -d)"
tag=$(gh release view --repo Epistates/pmetal --json tagName --jq .tagName)
archive="pmetal-${tag}-aarch64-apple-darwin.tar.gz"
gh release download "$tag" --repo Epistates/pmetal --pattern "$archive" --pattern "$archive.sha256"
shasum -a 256 -c "$archive.sha256"
tar xzf "$archive" pmetal mlx.metallib
sudo mkdir -p /usr/local/bin
sudo install -m 755 pmetal /usr/local/bin/pmetal
sudo install -m 644 mlx.metallib /usr/local/bin/mlx.metallib
/usr/local/bin/pmetal --version
)
```

**crates.io:**

```bash
cargo install pmetal --features product
```

The default build includes the training CLI. Add `--features dashboard` for the TUI or `--features product` for the complete distribution. Building needs the Xcode command line tools, the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`) and CMake (`brew install cmake`). MLX is linked statically, so the installed binary is self-contained.

**From source:**

```bash
git clone https://github.com/epistates/pmetal.git && cd pmetal
cargo build --release --features product   # target/release/pmetal
```

The repository pins its toolchain in `rust-toolchain.toml` (rustup installs it on first use); the minimum supported Rust version for library users is 1.95.

**Desktop app:** download the DMG from the Releases page, or `cd crates/pmetal-gui && bun install && bun tauri build`.

**Python:** one `abi3` wheel for CPython 3.11–3.15 (plus free-threaded 3.14t) on macOS 14+ Apple Silicon, bundling a private shared relocatable `libpmetal_mlx.dylib`, `mlx.metallib`, and the `pmetal` CLI:

```bash
pip install pmetal  # or build locally via: cd crates/pmetal-py && pip install maturin && maturin develop --profile wheel
```

Switch from Unsloth on Apple Silicon with one import change (`from pmetal import FastLanguageModel, FastVisionModel, SFTTrainer, GRPOTrainer`).

More detail, including GUI setup and troubleshooting: [`docs/installation.md`](docs/installation.md).

## Workspace

```text
crates/
├── pmetal-runtime      # Tensor runtime: arrays, autodiff, optimizers, custom Metal 4/4.1 & NAX kernels
├── pmetal-native-models # Standalone optimized native decoder engines split out of pmetal-runtime
├── pmetal-core         # Configs, traits, fit engine, torch loader, error handling, shared job specs
├── pmetal-core-derive  # Derive macro for the job specs and ConfigBuilder
├── pmetal-metal        # Metal context, ANE runtime and kernels
├── pmetal-cache        # KV caches, prefix reuse, speculative-decoding state
├── pmetal-models       # Model architectures, dispatcher, speculative decoders
├── pmetal-lora         # LoRA/QLoRA as a property of Linear
├── pmetal-trainer      # Training loops (SFT, preference, GRPO, MTP, ...)
├── pmetal-data         # Datasets, chat templates, tokenization, image processing
├── pmetal-hub          # Hugging Face Hub client and model fit estimation
├── pmetal-distill      # Knowledge distillation (losses, offline caches, TAID)
├── pmetal-merge        # Model merging and LoRA fusing
├── pmetal-gguf         # GGUF reader, writer and quantization
├── pmetal-distributed  # Ring all-reduce, mDNS discovery, authenticated transport
├── pmetal-vocoder      # BigVGAN neural vocoder & Qwen3-TTS 12 Hz codec
├── pmetal-speech       # Qwen3-TTS, Qwen3-ASR, Qwen3-ForcedAligner, speech fine-tuning
├── pmetal-image        # Kandinsky ImageSR 2.0, GIF/video super-resolution, FLUX primitives
├── pmetal-music        # ACE-Music-V1-Flash text-to-song music synthesis
├── pmetal-video        # Wan2.2 / Wan2.1 / LTX-Video generation pipeline
├── pmetal-serve        # OpenAI-, Anthropic-, Ollama-, and Audio-compatible HTTP server
├── pmetal-supervisor   # Runs pmetal commands as supervised child processes
├── pmetal-mcp          # MCP server (68 tools)
├── pmetal-ffi          # Standalone C99 ABI & SwiftPM bridge (PMetalKit, --features native), its own workspace
├── pmetal-py           # Python bindings (maturin / PyO3)
├── pmetal              # Umbrella crate: the CLI, the TUI and re-exports of the rest
└── pmetal-gui          # Desktop app (Tauri + Svelte), its own workspace
```

Cargo features of the umbrella crate (defaults: `cli`, `trainer`, `lora`, `merge`, `ane`; use `product` for the complete installer) are listed in [`docs/configuration/feature-flags.md`](docs/configuration/feature-flags.md).

## Documentation

- [Documentation index](docs/README.md), [getting started](docs/getting-started.md), and [installation](docs/installation.md)
- [CLI reference](docs/cli/train.md): one page per command
- [Rust SDK guides](docs/sdk/overview.md) ([inference & serving](docs/sdk/inference-and-serving.md), [training & adaptation](docs/sdk/training-and-adaptation.md), [speech & distributed](docs/sdk/speech-and-distributed.md), [advanced](docs/sdk/advanced.md)) and [Python SDK](docs/python/quick-start.md)
- [Training](docs/training/overview.md), [models](docs/models/supported.md), [configuration file](docs/configuration/config-file.md), and [feature flags](docs/configuration/feature-flags.md)
- [Hardware](docs/hardware-support.md), [benchmarks](docs/benchmarks.md), [contributing](CONTRIBUTING.md), [security policy](SECURITY.md) and the [changelog](CHANGELOG.md)

## Development

[Optimize PMetal with an offline challenge](challenges/README.md). Try
`python3 challenges/run.py retrieval-prompt` with Python 3.11+ on a computer
without Apple Silicon, or explore the catalog with `python3 challenges/run.py --list`.

```bash
just test         # workspace tests, single-threaded for Metal
just preflight    # everything CI runs
just kani-verify  # cargo-kani proofs for ring all-reduce and topology
```

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Third-party attributions are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx), Apple's array framework, which `pmetal-runtime` uses as its backend
- [Tauri](https://tauri.app), the desktop application framework
- The papers and reference implementations the individual features follow are cited where they are implemented; kernel techniques are attributed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)
