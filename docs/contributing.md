# Contributing

Guidelines for contributing to PMetal: code style, testing, Metal shaders, and adding new model architectures. The full guide is [`CONTRIBUTING.md`](https://github.com/Epistates/pmetal/blob/main/CONTRIBUTING.md) in the repository.

Thank you for your interest in contributing to PMetal!

## Getting Started

### Prerequisites

- **macOS 14 or later on Apple Silicon**: PMetal targets Apple Silicon exclusively
- **Rust**: install via [rustup](https://rustup.rs/). The repository pins its toolchain in `rust-toolchain.toml`; the minimum supported Rust version for library users is 1.95
- **Xcode Command Line Tools**: `xcode-select --install`
- **Metal Toolchain**: `xcodebuild -downloadComponent MetalToolchain`
- **CMake**: `brew install cmake` (required for the MLX native build)
- **just**: `brew install just` (the project's task runner)
- **bun** (optional, for GUI): `brew install oven-sh/bun/bun`

### Development Setup

```bash
# Install all build dependencies
xcode-select --install
xcodebuild -downloadComponent MetalToolchain
brew install cmake just

git clone https://github.com/epistates/pmetal.git
cd pmetal

cargo build   # Build CLI + TUI
just test     # Workspace tests (single-threaded: MLX's GPU state is not thread-safe)
just lint     # clippy with -D warnings

# GUI development
cd crates/pmetal-gui && bun install && bun tauri dev
```

`just --list` shows every recipe; `just preflight` runs everything CI runs.

## How to Contribute

### Reporting Bugs

Before reporting, collect:

1. macOS version and Apple Silicon chip (`pmetal info` prints both)
2. PMetal version (`pmetal --version`), and the Rust version (`rustc --version`) if you built it
3. Steps to reproduce
4. Expected vs actual behavior
5. Error messages and stack traces

### Pull Requests

1. Fork and create a feature branch from `main`
2. Follow the coding guidelines below
3. Ensure `just test` passes
4. Run `just lint`
5. Run `just fmt` (the GUI's `src-tauri` is a separate workspace that `cargo fmt --all` does not reach)
6. Update docs for public API, flag and behavior changes
7. Open a PR with a clear description

## Coding Guidelines

For documentation changes, follow the [README and API documentation guidelines](../CONTRIBUTING.md#documentation). Include a reproducible example and explain how to verify the result.

### Rust Style

- Follow the [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/)
- Use `rustfmt` (default config)
- Address all `clippy` warnings
- **Avoid `.unwrap()` and `.expect()` in library crates**: return `Result` with `thiserror`, and reserve `expect` for a stated invariant
- Use descriptive variable names

### Job Specs

A command's fields, defaults, ranges and checks live in its job spec under `crates/pmetal-core/src/jobs/`; the CLI, TUI, GUI, MCP server and Python bindings are generated from it. After changing a spec, regenerate the GUI types (`UPDATE_SPEC_TYPES=1 cargo test --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml spec_types`), the Python stub (`just update-python-stub`), and verify `just check-workspace-deps`. Cross-platform standalone optimization challenges live in `challenges/run.py`.

### Testing & Fuzzing

- Add tests for all new functionality
- Use descriptive names: `test_<function>_<scenario>_<expected>`
- 10 fuzz targets cover GGUF, PyTorch pickle/ZIP, safetensors headers/indexes, Jinja chat templates, serving streams, distributed wire framing, and tokenizers (`just fuzz` runs all 10):

```bash
cargo +nightly install cargo-fuzz
cargo +nightly fuzz run gguf_reader -- -max_total_time=60
```

### Adding a New Model Architecture

1. Register the architecture, `model_type` aliases, and flags in `crates/pmetal-core/src/model_type.rs` (`ARCHITECTURE_REGISTRY`)
2. Implement the model in `crates/pmetal-models/src/architectures/` (see `traits.rs` for `CausalLMModel`)
3. Wire it into `crates/pmetal-models/src/dispatcher/` (`registry.rs`, `load.rs`, `exec.rs`, `capabilities.rs`) and optionally `crates/pmetal-distributed/src/tensor_parallel/plan.rs` for tensor parallelism
4. LoRA and QLoRA attach automatically via `pmetal-lora`'s `AdaptedModel`
5. Add forward/generation tests, reference parity checks, and update the model support tables

### Adding a New Metal Kernel

1. Check that the tensor runtime has no op that does the job (dense attention, RoPE, SwiGLU, LoRA and GEMM run as runtime ops)
2. Add the shader under `pmetal-metal/src/kernels/metal/` (or `metal4/` for MSL 4.0/4.1 NAX) or via `pmetal-runtime`'s `MetalKernel`
3. Add Rust bindings in `pmetal-metal/src/kernels/` (or `pmetal-runtime/src/`) and register in `mod.rs`
4. Verify all 5 gates of the [Kernel Contract](kernel-contract.md) (`cargo test -p pmetal-runtime --test kernel_contract`)
5. Document threadgroup assumptions and add benchmarks if performance-critical

## Project Structure

```
crates/
├── pmetal-runtime/       # Tensor runtime: arrays, autodiff, MLX/NAX JIT, optimizers, custom Metal kernels
├── pmetal-native-models/ # Compiled fast-path native LLM engines (Qwen3/3.5/4, Gemma 4, DeepSeek, GPT-OSS, Llama 4)
├── pmetal-core/          # Core types, configs, job specs, fit, restricted PyTorch reader
├── pmetal-core-derive/   # Derive macros for JobSpec and ConfigBuilder
├── pmetal-metal/         # Metal 3/4/4.1 context, NAX kernels, ANE runtime and co-execution
├── pmetal-cache/         # KV caches (incl. quantized/TurboQuant fused batch), prefix reuse, spec state
├── pmetal-models/        # 36 LLM/VLM/omni architectures, dispatcher, streaming ISQ
├── pmetal-lora/          # LoRA/QLoRA/QAT adapters attached to DynamicModel
├── pmetal-trainer/       # Training loops (SFT, preference, GRPO, MTP, continual_guard, ...)
├── pmetal-data/          # Dataset processing (datasets feature), chat templates, tokenization
├── pmetal-hub/           # Hugging Face Hub client and artifact transactions
├── pmetal-distill/       # Knowledge distillation (incl. TAID and chunked losses)
├── pmetal-merge/         # Model merging (19 strategies) and LoRA fusing
├── pmetal-gguf/          # GGUF reader, writer, NEON dequant, and 33 quantization methods (incl. IQ1–IQ3)
├── pmetal-distributed/   # Ring all-reduce, TB5 RDMA/JACCL, tensor parallelism, hybrid PP+TP
├── pmetal-vocoder/       # BigVGAN neural vocoder & Qwen3-TTS 12 Hz codec
├── pmetal-speech/        # Qwen3-TTS/ASR/Omni, Kokoro-82M, Whisper, Cohere Transcribe 2.0, Fish Omni
├── pmetal-image/         # FLUX.1 T2I/img2img, Kandinsky ImageSR 2.0, GIF/video super-resolution
├── pmetal-music/         # ACE-Music-V1-Flash text-to-song composition
├── pmetal-video/         # Wan2.1/Wan2.2 & LTX-Video generation pipelines
├── pmetal-serve/         # OpenAI-, Anthropic-, Ollama-, and Media-compatible HTTP/WS server
├── pmetal-supervisor/    # Supervised pmetal child processes, history/orphan recovery, Seatbelt sandbox
├── pmetal-mcp/           # MCP server (68 tools)
├── pmetal-py/            # Python bindings (maturin/PyO3)
├── pmetal/               # Umbrella crate: CLI, TUI, and re-exports
├── pmetal-ffi/           # Standalone C99 ABI & SwiftPM bridge (PMetalKit), own workspace
└── pmetal-gui/           # Desktop GUI (Tauri + Svelte), own workspace
```

## License

Contributions are licensed under the same dual MIT/Apache-2.0 license as the project.
