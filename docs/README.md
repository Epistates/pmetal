# PMetal Documentation

Complete documentation index for PMetal (v0.10.0) on Apple Silicon.

## Getting Started

- [Getting Started](getting-started.md): Install PMetal, run your first LoRA fine-tune, chat, and serve
- [Installation](installation.md): Homebrew, prebuilt binaries, crates.io, source builds, desktop GUI, and Python wheel
- [Feature Flags](configuration/feature-flags.md): Cargo feature matrix and minimal library profiles
- [Configuration File](configuration/config-file.md): YAML training configuration schema

## Developer SDK (Rust)

- [SDK Overview](sdk/overview.md): 24-crate architecture, dependency layering, minimal feature profiles, and v0.8.0 API stability (`#[non_exhaustive]`, opaque error sources)
- [Inference & Serving SDK](sdk/inference-and-serving.md): `InferenceRunner`, `DynamicModel`, TurboQuant KV caches, ANE `WeightFormat`, speculative decoding, embedding `pmetal-serve` with hot-swap multi-LoRA, and supervised child jobs (`pmetal-supervisor`)
- [Training & Adaptation SDK](sdk/training-and-adaptation.md): `orchestrator::run_training`, `TrainingLoop`, LoRA/QLoRA/DoRA/rsLoRA/PiSSA/OLoRA/LoRA+, GRPO/DAPO/GSPO, Preference/KTO, Distillation, RLKD, and `TrainingCallback`
- [Speech, Distributed & Merging SDK](sdk/speech-and-distributed.md): Qwen3-TTS, Qwen3-ASR, Qwen3-ForcedAligner, speech fine-tuning, Thunderbolt 5 RDMA/JACCL, placement planning, disaggregated prefill/decode, and programmatic model merging
- [Advanced SDK Usage](sdk/advanced.md): Low-level manual training loop and crate table
- [Rustdoc API Reference](https://epistates.github.io/pmetal/pmetal/): Generated API docs for every workspace crate

## Python SDK

- [Python Quick Start](python/quick-start.md): `finetune`, `infer`, `infer_with_metrics`, `Model`, and `system_info`
- [Python Full Control](python/full-control.md): All 28 typed job specs, training callbacks, custom GRPO rewards, `run()`/`start()` supervision, Hub client, and exceptions

## Models, Training & Hardware

- [Supported Models](models/supported.md): Language models, VLMs, encoders, GGUF, and quantized checkpoints
- [Image & Video Models](models/image.md): Kandinsky ImageSR 2.0, quantization/memory benchmarks, recursive & GIF/video super-resolution, FLUX primitives
- [Speech Models](models/speech.md): Qwen3-TTS, Qwen3-ASR, and Qwen3-ForcedAligner parity and benchmarks
- [Model Merging](models/merging.md): 18 merging strategies and YAML recipes
- [Quantization](models/quantization.md): GGUF, importance matrices, KL-calibrated dynamic quantization, and MLX formats
- [Training Overview](training/overview.md) & [Training Methods](training/methods.md): SFT, preference, GRPO, RLKD, distillation, pretraining, embeddings
- [Distillation Guide](training/distillation.md): Online, offline, progressive, and TAID distillation
- [Apple Silicon Support](hardware/apple-silicon.md), [Hardware Support](hardware-support.md), and [Kernel Tuning](hardware/kernel-tuning.md)

## Surfaces & CLI Reference

- **Interactive surfaces**: [Terminal UI (`pmetal tui`)](cli/tui.md), [Dashboard (`pmetal dashboard`)](cli/dashboard.md), [MCP Server (`pmetal mcp`)](cli/mcp.md)
- **Inference & serving**: [`infer`](cli/infer.md), [`serve`](cli/serve.md), [`upscale`](cli/upscale.md), [`video`](cli/video.md), [`dflash`](cli/dflash.md), [`decide`](cli/decide.md), [`speak`](cli/speak.md), [`transcribe`](cli/transcribe.md), [`vocode`](cli/vocode.md)
- **Training**: [`train`](cli/train.md), [`pretrain`](cli/pretrain.md), [`preference`](cli/preference.md) (alias `dpo`), [`grpo`](cli/grpo.md), [`rlkd`](cli/rlkd.md), [`distill`](cli/distill.md), [`embed-train`](cli/embed-train.md), [`train-mtp`](cli/train-mtp.md), [`train-draft`](cli/train-draft.md), [`train-diffusion`](cli/train-diffusion.md), [`train-tts`](cli/train-tts.md), [`train-asr`](cli/train-asr.md)
- **Model & data operations**: [`merge`](cli/merge.md), [`fuse`](cli/fuse.md), [`quantize`](cli/quantize.md), [`imatrix`](cli/imatrix.md), [`pack-experts`](cli/pack-experts.md), [`dataset`](cli/dataset.md), [`tokenize`](cli/tokenize.md), [`ollama`](cli/ollama.md)
- **Hub, cluster & diagnostics**: [`search`](cli/search.md), [`download`](cli/download.md), [`upload`](cli/upload.md), [`verify`](cli/verify.md), [`cluster`](cli/cluster.md), [`eval`](cli/eval.md), [`bench`](cli/bench.md) (`bench`, `bench-gen`, `bench-workload`, `bench-corpus`, `bench-gdn`), [`info`](cli/info.md), [`memory`](cli/memory.md), [`init`](cli/init.md), [`completions`](cli/completions.md)

## Contributing

- [Contributing Guide](contributing.md)
