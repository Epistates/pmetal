# Contributing to PMetal

Thank you for your interest in contributing to PMetal! This document provides guidelines and information for contributors.

## Code of Conduct

By participating in this project, you agree to maintain a respectful and inclusive environment for everyone.

## Getting Started

### Optimize a component on any platform

The [optimization challenges](challenges/README.md) run independently of the
Apple Silicon runtime. Use Python 3.11+ to start with the standard library.

```sh
python3 challenges/run.py --python-only
python3 challenges/run.py --search inference
```

The Rust challenges also need `rustc` and a linker. Each challenge identifies
the production file, a correctness check and a measurable objective. You can
submit a pull request without a Mac. Include your measurements and state which
hardware checks remain for CI or maintainers.

### Prerequisites for a full PMetal build

- **macOS 14 or later on Apple Silicon**: PMetal targets Apple Silicon exclusively
- **Rust**: install via [rustup](https://rustup.rs/). The repository pins its toolchain in `rust-toolchain.toml` (rustup installs it on first use); the minimum supported Rust version for library users is 1.95
- **Xcode Command Line Tools**: `xcode-select --install`
- **Metal Toolchain**: `xcodebuild -downloadComponent MetalToolchain`
- **CMake**: `brew install cmake` (builds MLX)
- **[just](https://github.com/casey/just)**: `brew install just` (the project's task runner)
- **bun** (optional, for GUI development): `brew install oven-sh/bun/bun`

### Setting Up the Development Environment

```bash
# Clone the repository
git clone https://github.com/epistates/pmetal.git
cd pmetal

# Build CLI + TUI
cargo build

# Run the workspace tests (single-threaded: MLX's GPU state is not thread-safe)
just test

# Lint
just lint

# GUI development (requires bun)
cd crates/pmetal-gui
bun install
bun tauri dev
```

The first build compiles MLX, which takes several minutes and about 1 GB of disk; later builds reuse it. `just --list` shows every recipe, and `just preflight` runs everything CI runs (formatting, clippy with default, all and minimal features, rustdoc, tests in debug and release, the GUI's checks, version and lockfile checks, and `cargo deny`).

## How to Contribute

### Reporting Bugs

Before reporting a bug:
1. Check existing issues to avoid duplicates
2. Collect relevant information:
   - macOS version and Apple Silicon chip (`pmetal info` prints both)
   - PMetal version (`pmetal --version`) and Rust version (`rustc --version`) if you built it
   - Steps to reproduce
   - Expected vs actual behavior
   - Error messages and stack traces

### Suggesting Features

Feature requests are welcome! Please:
1. Describe the use case and motivation
2. Explain the proposed solution
3. Consider alternatives you've thought about

### Pull Requests

1. **Fork and branch**: Create a feature branch from `main`
2. **Make changes**: Follow the coding guidelines below
3. **Test**: Ensure all tests pass (`just test`)
4. **Lint**: Run `just lint` (clippy with `-D warnings`)
5. **Format**: Run `just fmt` (the GUI's `src-tauri` is its own workspace, so `cargo fmt --all` alone misses it)
6. **Document**: Update documentation for public API, flag and behavior changes
7. **Submit**: Open a PR with a clear description

## Coding Guidelines

### Rust Style

- Follow the [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/)
- Use `rustfmt` for formatting (default configuration)
- Address all `clippy` warnings (CI runs `-D warnings`)
- **Avoid `unwrap()` and `expect()` in library crates.** Return `Result` and use `thiserror` for meaningful error propagation; reserve `expect` for an invariant, with a message that states it
- Unsafe code is denied by a workspace lint; the few FFI modules that need it opt in explicitly
- Use descriptive variable names

### Job specs are the single source of options

A command's fields, defaults, ranges and checks live in its job spec under `crates/pmetal-core/src/jobs/`. The CLI, TUI, GUI, MCP server and Python bindings are generated from those specs, so add or change an option there, not in each surface. Then regenerate what is derived from the specs: the GUI's `src/lib/specs.generated.ts` (`UPDATE_SPEC_TYPES=1 cargo test --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml spec_types`) and the Python stub (`just update-python-stub`, which `just preflight` checks). Removing a flag means removing it from the spec as well, or it stays a live control in the GUI and the MCP server.

### Documentation

Write for engineers evaluating, integrating, and operating PMetal. Open each crate README with the task it handles and where it fits in the application. Explain the inputs, outputs, supported configurations, and failure modes that affect an integration.

Use realistic workloads in examples. Keep small fixtures reproducible, state their purpose, and distinguish an integration check from a quality or capacity measurement. Report the hardware, checkpoint, precision, and workload with performance results. Label estimates and experimental features explicitly.

- Document all public APIs with doc comments
- Include examples in doc comments where helpful
- Update `README.md` and `docs/` for user-facing changes
- Every code block in a crate's `README.md` is compiled as a doctest (the READMEs are the crates' rustdoc front pages), so editing one can fail `cargo test`

### Testing & Fuzzing

- Add unit and integration tests for all new functionality.
- Maintain existing test coverage.
- Use descriptive test names: `test_<function>_<scenario>_<expected>`
- Tests that touch the GPU run single-threaded (`just test` does this).
- **Fuzzing:** 10 fuzz targets cover GGUF, PyTorch pickle/ZIP, safetensors headers/indexes, Jinja chat templates, serving streams, distributed wire framing, and tokenizers (`just fuzz` runs all 10).
  - To run fuzz tests locally, install the nightly toolchain and `cargo-fuzz`:
    ```bash
    cargo +nightly install cargo-fuzz
    cargo +nightly fuzz run gguf_reader -- -max_total_time=60
    ```
  - Any panics discovered by the fuzzer must be resolved before a PR will be accepted.

### Metal Shaders

When contributing Metal kernels:
- Check first that the tensor runtime has no op that does the job: dense attention, RoPE, SwiGLU, LoRA and GEMM run as runtime ops, and hand-written kernels for them measured slower and were removed
- Add Metal 4.0/4.1 NAX shaders under `pmetal-metal/src/kernels/metal4/` or runtime ops via `pmetal-runtime`'s `MetalKernel`
- Verify all 5 gates of the [Kernel Contract](docs/kernel-contract.md) (`cargo test -p pmetal-runtime --test kernel_contract`)
- Follow Metal Best Practices Guide
- Use appropriate data types for precision/performance tradeoffs
- Document thread group size assumptions
- Include performance notes where relevant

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

### Adding a New Model Architecture

1. Register the architecture, `model_type` aliases, and flags in `crates/pmetal-core/src/model_type.rs` (`ARCHITECTURE_REGISTRY`)
2. Implement the model in `pmetal-models/src/architectures/` (see `traits.rs` for `CausalLMModel`)
3. Wire it into `pmetal-models/src/dispatcher/` (`registry.rs`, `load.rs`, `exec.rs`, `capabilities.rs`) and optionally `crates/pmetal-distributed/src/tensor_parallel/plan.rs` for tensor parallelism
4. LoRA and QLoRA attach automatically via `pmetal-lora`'s `AdaptedModel`; check parameter names and gradient checkpointing
5. Add tests: forward pass, generation, and parity check against reference outputs (`transformers`)
6. Update the model support tables (`README.md`, `docs/models/supported.md`, `crates/pmetal-models/README.md`)

### Adding a New Metal Kernel

1. Check that the tensor runtime has no op that does the job
2. Add the `.metal` shader under `pmetal-metal/src/kernels/metal/` (or `metal4/` for MSL 4.0/4.1 NAX) or via `pmetal-runtime`'s `MetalKernel`
3. Add Rust bindings, register in `mod.rs`, and verify all 5 gates of the [Kernel Contract](docs/kernel-contract.md)
4. Add benchmarks if performance-critical and document threadgroup assumptions

## Performance Considerations

PMetal prioritizes performance. When contributing:

- Profile before and after changes for performance-critical code
- Use `cargo bench` to validate optimizations, and `pmetal bench-workload` for an end-to-end check
- Benchmarks record the machine's load average; take timings on a quiet machine
- Consider memory usage, especially for large models
- Leverage Metal's parallel capabilities appropriately
- Avoid unnecessary allocations in hot paths

## Dependencies

Every dependency is declared once, in the root `[workspace.dependencies]`, and kept at its latest release, but not its newest hour:

- **Wait a week for a new release.** Most malicious releases are caught and pulled within days, so a version younger than seven days is not taken unless it fixes a security advisory. Bun enforces this when it resolves (`minimumReleaseAge` in `crates/pmetal-gui/bunfig.toml`), as does pip in CI (`PIP_UPLOADED_PRIOR_TO`); for crates, check with `just audit-deps`.
- **No install scripts.** `package.json` trusts no dependency, so bun runs no package's install scripts. A package that needs one is a new dependency to discuss in the pull request.
- **Lockfiles are the install.** CI installs with `bun install --frozen-lockfile` and builds against the committed `Cargo.lock` files; GitHub Actions are pinned to a commit, with the release in a comment.
- **Check before you push a dependency change.** `just audit-deps` checks every pinned crate and npm package against OSV's malware and advisory records and lists the versions younger than a week; `just deny` checks advisories, licenses and sources for the crates the macOS build compiles. `just deps-check` reports what is behind.

Run `just check-workspace-deps` after changing a Rust dependency. This checks
manifest inheritance, resolved direct versions and the shared dev and CI
profiles across the root, GUI and fuzz workspaces. The two tokenizer
adapters intentionally use different API generations.

### Keeping local builds small

`just check`, lint, documentation and non-release Rust test recipes share
`target/ci` and omit debug symbols. Use `cargo check --profile ci` for the
same profile when working directly with Cargo. The dev profile
keeps PMetal source locations. Both disable incremental caches by default.
Use `CARGO_INCREMENTAL=1` for repeated edits to one build configuration.
Keep the same profile and feature set where possible so Cargo can reuse
artifacts. Release optimization and benchmark symbols are independent.

`just prune-preview 7` lists build units unchanged for seven days.
`just prune 7` removes those units, skipping profiles locked by Cargo.
The default is three days. Age measures modification time, so a cached
dependency reused without recompilation may be rebuilt after pruning.
The shared MLX prefix stays in place. On a successful cache fill the build
script discards its temporary CMake tree after verifying the cached files.

## Licensing

By contributing, you agree that your contributions will be licensed under the same dual MIT/Apache 2.0 license as the project. New dependencies must have a permissive license (`just deny` checks this against `deny.toml`), and third-party code you adapt needs an attribution in `THIRD_PARTY_NOTICES`.

## Questions?

Open a GitHub issue for questions about contributing. We're happy to help!
