# PMetal Test Suite Quality & Triage Summary

Exhaustive audit of unit tests (`src/` `#[cfg(test)]`), integration suites (`tests/`), doc-tests, GUI tests (`src-tauri` + Svelte/TS), Python tests (`pmetal-py`), and fuzz targets (`fuzz/`) across all 22 workspace crates + `pmetal-gui` + `fuzz/`.

## Audit Reports

- [Foundation, Data & Runtime Crates](./test-findings-foundation-and-data.md): `pmetal-core-derive`, `pmetal-core`, `pmetal-cache`, `pmetal-data`, `pmetal-gguf`, `pmetal-hub`, `pmetal-metal`, `pmetal-runtime`
- [Models, Adaptation, Merging & Training Crates](./test-findings-models-and-training.md): `pmetal-models`, `pmetal-lora`, `pmetal-merge`, `pmetal-distill`, `pmetal-distributed`, `pmetal-trainer`
- [Serving, Multimodal, Control Plane, CLI/TUI, Python, GUI & Fuzz](./test-findings-apps-and-surfaces.md): `pmetal-serve`, `pmetal-speech`, `pmetal-vocoder`, `pmetal-image`, `pmetal-mcp`, `pmetal-supervisor`, `pmetal`, `pmetal-py`, `pmetal-gui`, `fuzz/`

---

## Observed Test Execution Baseline

- **Workspace Rust suite (`cargo test --no-fail-fast --workspace --exclude pmetal-py -- --test-threads=1 --skip every_key_the_tables_document_does_something`)**: Exited 0 after `cargo clean -p pmetal-metal`. Every executed unit, integration, and doc test across the 21 workspace crates passed under `--test-threads=1`, skipping only `every_key_the_tables_document_does_something` and `#[ignore]` tests.
  - Note on `pmetal`: running without skipping `tui::app::tests::every_key_the_tables_document_does_something` hung for >3 minutes on a developer machine with cached Hugging Face assets. Running it in isolation with `HF_HOME=/nonexistent` passed in `0.10s` (`1 passed; 0 failed`), confirming the test triggers live `$HOME/.cache/huggingface` scanning inside `spawn_blocking` and blocks Tokio runtime shutdown.
  - Note on `pmetal-metal`: a prior shared-target `DOCS_RS=1` doc build left a 0-byte `pmetal_kernels.metallib`, causing 32 `pmetal-metal` unit tests to fail with `LibraryLoad("Invalid library file (unexpected end of file)")` until `cargo clean -p pmetal-metal` cleared the cache.
- **GUI frontend (`cd crates/pmetal-gui && bun test`)**: `39 pass; 0 fail` across 6 files (SSR-only component smoke coverage + TS utility/store unit tests).
- **GUI Tauri Rust (`cargo test --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml`)**: `111 passed; 0 failed; 1 ignored` (`real_keychain_round_trip`).
- **Python (`crates/pmetal-py/tests`)**: Not executed in this environment (`python3 -m pytest` unavailable: `No module named pytest`, and `target/py-stub-venv` absent); audited statically.

---

## Prioritized Triage Matrix

### P0 — Broken Assertions, Tautologies & Real-Hang / False-Pass Bugs

| Finding | Location | Why It Matters |
| :--- | :--- | :--- |
| Packing error assertions disabled via `\|\| packing` | [training_loop/tests.rs](../crates/pmetal-trainer/src/training_loop/tests.rs#L1492-L1493) | `assert!(message.contains("step 3") \|\| packing)` and `assert!(message.contains(expect) \|\| packing)` always succeed when `packing == true`. |
| Mathematically tautological offset invariant | [tokenizer.rs](../crates/pmetal-data/src/tokenizer.rs#L797) | `assert!(s >= end.min(s) && e >= s)` is always true for backwards offsets (`s < end`); intended `s >= end`. |
| MSE gradient test reimplements MSE inline | [mse.rs](../crates/pmetal-distill/src/losses/mse.rs#L152-L195) | Never calls `MseLoss::compute`; differentiates inline `student.subtract(&teacher)` math instead. |
| Reward format tests never call crate code | [reward_model.rs](../crates/pmetal-trainer/src/reward_model.rs#L393-L421) | Duplicates `match &template` locally and asserts string equality on local code. |
| TUI key-table test scans real `$HOME/.cache/huggingface` & hangs | [tui/app/tests.rs](../crates/pmetal/src/tui/app/tests.rs#L1017-L1095) | Pressing `R` on `Models`/`Datasets`/`Jobs` spawns `spawn_blocking` directory/dataset scans across real user caches, blocking Tokio runtime teardown. |
| `ShardIndex::write` partial-file checks test nonexistent filenames | [safetensors_index.rs](../crates/pmetal-core/src/safetensors_index.rs#L305-L323) | Asserts `*.partial` without `.<pid>.<seq>`, which `ShardIndex::write` never creates; `before` read from a different path than `blocked`. |
| Unignored real-weights tests silently pass when env vars unset | [modernbert_real_weights.rs](../crates/pmetal-models/tests/modernbert_real_weights.rs#L19-L23), [sentence_transformers_real_weights.rs](../crates/pmetal-models/tests/sentence_transformers_real_weights.rs#L20-L26) | Missing `#[ignore]`; print `SKIPPED` and return green in default `cargo test`. |
| Stale expectation in Accelerate cross-entropy test | [accelerate.rs](../crates/pmetal-metal/src/accelerate.rs#L1011-L1032) | Checks `-(sm[2] + 1e-10).ln()` while ignoring `dlogits` completely. |
| Directory resolution test is tautological under absolute `TempDir` | [resolve.rs](../crates/pmetal-hub/src/resolve.rs#L101-L110) | Passes an absolute `/...` path, which already fails `is_hf_id` regardless of the `.exists()` check. |
| Unbounded spin loop risk in MCP HTTP test helper | [serve.rs](../crates/pmetal-mcp/tests/serve.rs#L29-L44) | `serve_once` does not break on `read(&mut buf) == 0` (EOF). |
| `DOCS_RS=1` poisons cached `pmetal-metal` metallib | [build.rs](../crates/pmetal-metal/build.rs#L537) | `DOCS_RS=1` writes a 0-byte `pmetal_kernels.metallib`; subsequent builds check `!metallib_file.exists()` without checking `len() == 0`, breaking 32 tests until `cargo clean -p pmetal-metal`. |
| Nightly ANE CI filter misses all ANE integration tests | [nightly-real-weights.yml](../.github/workflows/nightly-real-weights.yml#L41) | `cargo test ... ane::` only matches `src/ane/` unit tests, skipping all 12 `#[ignore]` integration tests in `ane_extend::`, `ane_lm::`, and `ane_training_e2e::`. |
| 16 stale `--test <name>` doc commands across `autotests = false` crates | e.g. [ane_lm.rs](../crates/pmetal-metal/tests/ane_lm.rs#L3), [real_weights.rs](../crates/pmetal-image/tests/real_weights.rs#L7) | Copy-pasting the documented `cargo test --test ...` command fails (`no test target named ...`) after crates consolidated into `tests/integration.rs` (or `real_weights`). |

### P1 — Systemic Isolation & Concurrency Hazards

1. **Consolidated integration binaries (`autotests = false` + `tests/integration.rs`) defeat standalone-process isolation assumptions**:
   - [buffer_cache_limit.rs](../crates/pmetal-runtime/tests/buffer_cache_limit.rs#L7) (doc claims *"own test binary"*) mutates global `set_buffer_cache_limit` unsynchronized alongside [device_controls.rs](../crates/pmetal-runtime/tests/device_controls.rs#L31) inside `pmetal-runtime/tests/integration.rs`.
   - [buffer_cache.rs](../crates/pmetal-serve/tests/buffer_cache.rs#L7) (doc claims *"own test binary"*) shares `pmetal-serve/tests/integration.rs`.
   - [memory.rs](../crates/pmetal-vocoder/tests/memory.rs#L2-L4) (doc claims *"one test so that the process-wide peak-memory counter sees only its work"*) shares `pmetal-vocoder/tests/integration.rs`.
   - [pmetal-hub/tests/integration.rs](../crates/pmetal-hub/tests/integration.rs) mixes `OnceLock` (`download_fake_hub.rs`) and `Once` (`support/fixtures.rs`) calling `std::env::set_var` / `remove_var("HF_ENDPOINT" | "HF_HUB_CACHE" | "HF_HOME")`, causing races and cross-module pollution under parallel execution.
   - [pmetal-data/tests/integration.rs](../crates/pmetal-data/tests/integration.rs) races `PMETAL_CHAT_TEMPLATE_FROZEN_DATE="2026-01-15"` (`chat_template_kwargs_parity.rs`, `chat_template_suite.rs`) against `"2026-04-14"` (`chat_template_audit.rs`).
   - [qwen3_next_expert_offload.rs](../crates/pmetal-models/tests/qwen3_next_expert_offload.rs#L271) mutates `SLAB_BYTES_ENV_VAR` under `#[serial]`, which only serializes with other `#[serial]` tests inside `pmetal-models/tests/integration.rs` (safe under `--test-threads=1`, unsafe under parallel default `cargo test`).
2. **Process-global panic hook & RSS / peak-memory / RNG state**:
   - [terminal.rs](../crates/pmetal/src/tui/terminal.rs#L136-L139) replaces `std::panic::set_hook` globally while tests run concurrently.
   - `resident_kib()` / `resident_bytes()` (`ps -o rss=`) in [context.rs](../crates/pmetal-metal/src/context.rs#L1051-L1068) and [generation_stream_leak.rs](../crates/pmetal-runtime/tests/generation_stream_leak.rs#L61), plus unsynchronized `get_peak_memory()` in [fused_batch.rs](../crates/pmetal-cache/src/kv_cache/fused_batch.rs#L896-L950).
   - Note on RNG seeding: `pmetal-runtime`'s `strict-errors` feature ([strict_seed.rs](../crates/pmetal-runtime/src/strict_seed.rs)) is enabled in `[dev-dependencies]` of every GPU crate and deterministically seeds each named `#[test]` thread from its thread name, so unkeyed draws in single-thread `#[test]` functions are deterministic. However, manual `random::seed(...)` calls ([vocoder](../crates/pmetal-vocoder/tests/train.rs#L26-L33) vs `fused.rs`/`generator.rs`; [speech](../crates/pmetal-speech/src/tts/tests.rs#L175)) and spawned unnamed threads remain inconsistent across tests.
3. **TOCTOU localhost `free_port()` helpers & fixed ports**:
   - Binding `127.0.0.1:0` and dropping the `TcpListener` before spawning workers across `pmetal-distributed` (`pipeline_harness_smoke.rs`, `common/mod.rs`, `ring_throughput.rs`) and `pmetal-trainer` (`distributed_compressed_sync.rs`, `distributed_training.rs`, `distributed_smoke.rs`).
   - Fixed port scan `18760..18800` + leaked task in [media_tiny_vlm.rs](../crates/pmetal-serve/tests/media_tiny_vlm.rs#L477-L486).

### P2 — Naive, Theatrical, Weak-Oracle & Incomplete Tests

- **All-zero weights + shape-only tests in `pmetal-image`**: `vae.rs`, `flux_dit.rs`, `flux_pipeline.rs`, `kandinsky_dit.rs`, and `pipeline.rs` construct all-zero weights (`Array::zeros_f32`) and assert only `.shape()` / `.is_finite()`. `tiled_vae_and_save_reload_match_untiled` never compares tiled vs untiled pixel values.
- **Shape-only unit tests across `pmetal-models/src/architectures/`**: `llama`, `qwen2`, `mistral`, `phi`, `gemma`, `cohere`, `granite`, `qwen3`, `qwen3_moe`, `qwen3_next`, `gpt_oss`, `deepseek`, `llama4`, `mllama`, `dflash_draft`, `diffusion_gemma`, `gemma4_vision` unit tests mostly assert output shapes (or `!is_empty()`) rather than numerical invariants or cache vs uncached parity.
- **Silent-skip loops in `pmetal-lora`**: `base_parity.rs` and `qlora.rs` use `let Ok(...) = ... else { continue };` without a minimum `checked` counter guard.
- **Factory-only pretrain integration tests in `pmetal-trainer`**: `phi_pretrain.rs`, `qwen3_moe_pretrain.rs`, `qwen3_next_pretrain.rs`, and `gpt_oss_pretrain.rs` call `create_model` and inspect config fields without running a single forward/backward/training step.
- **Boilerplate `argv_round_trip` & redundant `Default` tests**: 15 `crates/pmetal-core/src/jobs/*.rs` tests only check `argv.contains(&"--flag")`; 16 `Default::default()` tests in `crates/pmetal/src/cli/argv_roundtrip.rs` duplicate the full `round_trips(...)` tests.
- **Compiled-vs-eager / VJP checks dropping state or value assertions**: `pmetal-runtime` `qwen3_native/mod.rs` drops `(comp_k, comp_v)` and `(conv_state, ssm_state)` checks; `gated_delta_tests.rs` `unit_lower_inverse_...` checks only `.is_finite()` instead of gradient accuracy; `pmetal-distill/src/losses/*.rs` unit tests check only `>= 0.0` / `is_finite()`; `pmetal-cache` `kv_cache/tests.rs` omits `MambaCacheEntry` `conv_kernel_size > 1` rewind and `BatchKVCache` numeric checks.
- **Fuzz targets only testing sanitized valid inputs**: `fuzz/fuzz_targets/{gguf_quantize,gguf_dequant,torch_pickle}.rs` skip error-invariant paths and completely omit `TorchArchive` ZIP/ZIP64 parsing.
- **Missing test coverage**: Notable untested modules/features include `pmetal-lora` DoRA/rsLoRA/dropout/multimodal forward & gradients, `pmetal-trainer` `StreamedLoraTrainer` disk streaming & `AneTrainingLoop::run` & `RlkdTrainer::run`, `pmetal-serve` `decision.rs`, `pmetal-mcp` `model_info`/`delete_local_model`/`catalog.rs` resources+prompts, `pmetal-models` synthetic forward parity for `Llama`/`Mistral`/`Phi`/`Phi4`, `pmetal-runtime` `compat/indexing.rs` / `native_checkpoint.rs` / `qwen3_native/speculative.rs`, `pmetal-image` `weights.rs`, and `pmetal-gui` SvelteKit routes & Tauri command handlers.
