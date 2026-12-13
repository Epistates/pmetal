# PMetal Code & Documentation Audit Triage

Catalog of incomplete code paths, library-only (unwired) features, explicit runtime refusals, missing runnable examples, and remaining documentation/verification gaps observed while auditing all 22 workspace crates + `pmetal-gui` and `docs/`.

> **Note:** No `TODO`, `FIXME`, `XXX`, `todo!()`, or `unimplemented!()` placeholders exist in `crates/` or `docs/`. The items below are explicit feature boundaries, library-only APIs not yet exposed on CLI/UI surfaces, and documentation/testing completeness items for triage.

## Files in `audit/`

### Code, Docs & Examples Audit
- [Code Gaps & Unwired Features](./code-gaps-and-unwired-features.md): Library-only capabilities not wired to CLI/job specs, explicit runtime/serving refusals, and unsupported model/hardware paths.
- [Docs, Examples & Verification Gaps](./docs-and-examples-gaps.md): Crates lacking `examples/*.rs` binaries, ignored doctests, minor spec/CLI/TUI surface gaps, and checks not run or not automated in CI.

### Exhaustive Test Suite Audit
- [Test Suite Quality & Triage Summary](./test-audit-summary.md): Execution results across 21 workspace crates + `pmetal-gui`, systemic cross-crate testing hazards, and P0/P1/P2 triage matrix.
- [Test Findings: Foundation, Data & Runtime](./test-findings-foundation-and-data.md): `pmetal-core-derive`, `pmetal-core`, `pmetal-cache`, `pmetal-data`, `pmetal-gguf`, `pmetal-hub`, `pmetal-metal`, `pmetal-runtime`.
- [Test Findings: Models, Adaptation, Merging & Training](./test-findings-models-and-training.md): `pmetal-models`, `pmetal-lora`, `pmetal-merge`, `pmetal-distill`, `pmetal-distributed`, `pmetal-trainer`.
- [Test Findings: Serving, Multimodal, CLI/TUI, Python, GUI & Fuzz](./test-findings-apps-and-surfaces.md): `pmetal-serve`, `pmetal-speech`, `pmetal-vocoder`, `pmetal-image`, `pmetal-mcp`, `pmetal-supervisor`, `pmetal`, `pmetal-py`, `pmetal-gui`, `fuzz/`.

## Summary of Items Already Resolved During the Audit

The following documentation and example defects were fixed directly in the repository and verified with `cargo fmt`, `cargo doc`, `cargo test --doc`, `cargo clippy`, and `pmetal-mcp`'s `docs_tool_list` test:

- Fixed broken/non-compiling Rust & Python snippets in [docs/sdk/inference-and-serving.md](../docs/sdk/inference-and-serving.md), [docs/sdk/training-and-adaptation.md](../docs/sdk/training-and-adaptation.md), [docs/sdk/speech-and-distributed.md](../docs/sdk/speech-and-distributed.md), [docs/python/quick-start.md](../docs/python/quick-start.md), and [docs/python/full-control.md](../docs/python/full-control.md).
- Removed copy-paste corruption and separated `--adapter` vs `--lora` in [docs/cli/serve.md](../docs/cli/serve.md); fixed `LORA_SPEC` `--adapter` invocation in [examples/serve_multilora_ollama.sh](../examples/serve_multilora_ollama.sh).
- Removed phantom distillation loss claims and updated TAID CLI wiring across [README.md](../README.md), [docs/training/overview.md](../docs/training/overview.md), [docs/training/distillation.md](../docs/training/distillation.md), and [docs/cli/distill.md](../docs/cli/distill.md).
- Enabled `ReadmeDoctests` for `pmetal-image` ([Cargo.toml](../crates/pmetal-image/Cargo.toml), [lib.rs](../crates/pmetal-image/src/lib.rs)) and updated all crate `README.md`s with missing modules, feature flags, config tables, and compiling doctests.
- Added [crates/pmetal/examples/inference_runner.rs](../crates/pmetal/examples/inference_runner.rs) and [crates/pmetal/examples/orchestrator_train.rs](../crates/pmetal/examples/orchestrator_train.rs).
