# PMetal Documentation

PMetal 0.14.0 provides a shared execution model for training, inference, and serving on Apple Silicon. Use the guides below to plan capacity, validate a run, and operate a deployment.

| Task | References |
| --- | --- |
| Establish a baseline | [Hardware requirements](hardware-support.md) · [Architecture support](models/supported.md) · [Memory estimates](cli/fit.md) · [Checkpoint validation](cli/verify.md) |
| Train a model | [Training objectives](training/overview.md) · [Configuration](configuration/config-file.md) · [Evaluation and checkpoints](cli/train.md) · [Run monitoring](cli/dashboard.md) |
| Validate a release | [Evaluation tasks](cli/eval.md) · [Benchmarks](benchmarks.md) · [API conformance](conformance-ledger.md) |
| Deploy and monitor | [Inference server](cli/serve.md) · [Server telemetry](cli/top.md) · [Cluster planning](cli/cluster.md) |
| Integrate an application | [Rust SDK](sdk/overview.md) · [Python SDK](python/quick-start.md) · [MCP server](cli/mcp.md) |

## Getting Started

- [Getting Started](getting-started.md) covers installation, LoRA training, validation, and serving a named adapter.
- [Installation](installation.md): Homebrew, prebuilt binaries, crates.io, source builds, desktop GUI, and Python wheel
- [Feature Flags](configuration/feature-flags.md): Cargo feature matrix and minimal library profiles
- [Configuration File](configuration/config-file.md): YAML training configuration schema

## Developer SDK (Rust)

- [SDK Overview](sdk/overview.md): 25-crate workspace (+ standalone `pmetal-ffi` C99/SwiftPM & `pmetal-gui`), dependency layering, minimal feature profiles, and API stability (`#[non_exhaustive]`, opaque error sources)
- [Inference & Serving SDK](sdk/inference-and-serving.md): `InferenceRunner`, `DynamicModel`, streaming ISQ, TurboQuant & quantized batched KV caches, batched multi-LoRA, ANE `SplitArgmaxHead`, `pmetal-serve`, `pmetal-ffi`/`PMetalKit`, and `pmetal-supervisor`
- [Training & Adaptation SDK](sdk/training-and-adaptation.md): `orchestrator::run_training`, `TrainingLoop` (varlen SDPA & Level 1/2 compiled steps), LoRA/QLoRA/DoRA/rsLoRA/PiSSA/OLoRA/LoRA+, GRPO/DAPO/GSPO, Preference/KTO, Distillation, RLKD, and `TrainingCallback`
- [Speech, Distributed & Merging SDK](sdk/speech-and-distributed.md): Qwen3-TTS/ASR/Omni, Kokoro, Whisper, Cohere Transcribe 2.0, Fish Omni, TB5 RDMA/JACCL, tensor parallelism & hybrid PP+TP, disaggregated prefill/decode, and programmatic merging
- [Advanced SDK Usage](sdk/advanced.md): Low-level manual training loop and crate table
- [Rustdoc API Reference](https://epistates.github.io/pmetal/pmetal/): Generated API docs for every workspace crate

## Python SDK

- [Python Quick Start](python/quick-start.md): `finetune`, `infer`, `infer_with_metrics`, `Model`, and `system_info`
- [Python Full Control](python/full-control.md): All 31 typed job specs, `ExternalBuffer` (DLPack/PEP 3118), callbacks, custom GRPO rewards, `run()`/`start()` supervision, Hub client, and exceptions

## Models, Training & Hardware

- [Supported Models](models/supported.md): 36 architectures (20 MoE-offloadable), VLMs, omni, encoders, GGUF, and quantized checkpoints
- [Image & Video Models](models/image.md): FLUX.1 T2I/img2img, Kandinsky ImageSR 2.0 super-resolution, and Wan2.1/2.2 & LTX-Video pointers
- [Speech Models](models/speech.md): Qwen3-TTS/ASR/ForcedAligner, Kokoro-82M, Whisper, Cohere Transcribe 2.0, Fish Omni, and Qwen3-Omni
- [Model Merging](models/merging.md): 19 merging strategies (17 CLI/spec + Fisher, RegMean) and YAML recipes
- [Quantization](models/quantization.md): 33 GGUF methods (incl. IQ1–IQ3), importance matrices, KL calibration, streaming ISQ, and quantized KV caches
- [Training Overview](training/overview.md) & [Training Methods](training/methods.md): SFT, varlen SDPA, compiled steps, preference, GRPO, RLKD, distillation, pretraining, embeddings
- [Distillation Guide](training/distillation.md): Online, offline, progressive, TAID, and chunked distillation
- [Apple Silicon Support](hardware/apple-silicon.md), [Hardware Support](hardware-support.md), and [Kernel Tuning](hardware/kernel-tuning.md)

## Verification & Benchmarks

- [Kernel Contract](kernel-contract.md): 5-gate planted-control verification for custom Metal/runtime kernels
- [Serving Conformance Ledger](conformance-ledger.md): C1–C7 invariants across token accounting, SSE UTF-8/stops, caches, tools, errors, and batching
- [Community Benchmarks](benchmarks.md): Standardized ABBA receipts with SHA-256 digests and optional HMAC/Ed25519 signing
- [Implementation Report](audits/implementation.md): Evidence log and v0.11.0 addendum

## Surfaces & CLI Reference

- **Interactive surfaces**: [Terminal UI (`pmetal tui`)](cli/tui.md), [Dashboard (`pmetal dashboard`)](cli/dashboard.md), [MCP Server (`pmetal mcp`)](cli/mcp.md), [`mcp-client`](cli/mcp-client.md), [`plugin`](cli/plugin.md)
- **Inference & serving**: [`infer`](cli/infer.md), [`run`](cli/run.md), [`serve`](cli/serve.md), [`image`](cli/image.md), [`compose`](cli/compose.md), [`upscale`](cli/upscale.md), [`video`](cli/video.md), [`dflash`](cli/dflash.md), [`decide`](cli/decide.md), [`speak`](cli/speak.md), [`transcribe`](cli/transcribe.md), [`vocode`](cli/vocode.md)
- **Training**: [`train`](cli/train.md), [`pretrain`](cli/pretrain.md), [`preference`](cli/preference.md) (alias `dpo`), [`grpo`](cli/grpo.md), [`rlkd`](cli/rlkd.md), [`distill`](cli/distill.md), [`embed-train`](cli/embed-train.md), [`train-mtp`](cli/train-mtp.md), [`train-draft`](cli/train-draft.md), [`train-diffusion`](cli/train-diffusion.md), [`train-tts`](cli/train-tts.md), [`train-asr`](cli/train-asr.md)
- **Model & data operations**: [`merge`](cli/merge.md), [`fuse`](cli/fuse.md), [`quantize`](cli/quantize.md), [`imatrix`](cli/imatrix.md), [`pack-experts`](cli/pack-experts.md), [`dataset`](cli/dataset.md), [`tokenize`](cli/tokenize.md), [`ollama`](cli/ollama.md)
- **Hub, cluster & diagnostics**: [`list`](cli/list.md), [`search`](cli/search.md), [`download`](cli/download.md), [`upload`](cli/upload.md), [`verify`](cli/verify.md), [`fit`](cli/fit.md), [`cluster`](cli/cluster.md), [`eval`](cli/eval.md), [`bench`](cli/bench.md) (`bench`, `bench-gen`, `bench-workload`, `bench-corpus`, `bench-gdn`), [`doctor`](cli/doctor.md), [`setup`](cli/setup.md), [`start`](cli/start.md), [`top`](cli/top.md), [`log`](cli/log.md), [`update`](cli/update.md), [`info`](cli/info.md), [`memory`](cli/memory.md), [`init`](cli/init.md), [`completions`](cli/completions.md)

## Contributing

- [Contributing Guide](contributing.md)
