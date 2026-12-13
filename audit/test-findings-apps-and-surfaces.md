# Test Audit Findings: Serving, Multimodal, Control Plane, CLI/TUI, Python, GUI & Fuzz

Covers `pmetal-serve`, `pmetal-speech`, `pmetal-vocoder`, `pmetal-image`, `pmetal-mcp`, `pmetal-supervisor`, `pmetal`, `pmetal-py`, `pmetal-gui`, and `fuzz/`.

---

## 1. `crates/pmetal-serve`

**Overall:** `154 passed` unit; `110 passed; 18 ignored` integration. Protocol formatting, SSE, stop-sequences, and continuous-batch scheduler tests are solid; isolation/ports and route payload assertions have gaps.

### Broken / Racy / Isolation Defects
- [buffer_cache.rs](../crates/pmetal-serve/tests/buffer_cache.rs#L7) claims to be *"its own test binary"*, yet compiles inside `tests/integration.rs` and mutates process-wide `set_buffer_cache_limit` / `clear_cache()` concurrently with other tests.
- [media_tiny_vlm.rs](../crates/pmetal-serve/tests/media_tiny_vlm.rs#L477-L486): Probes fixed ports `18760..18800` instead of `:0` and leaks a detached `tokio::spawn` server task.
- Sleep-poll timing tests & stale doc commands: `api_errors.rs:265-281` (up to 2.5s), `speech_route.rs:283-290` (up to 5s + 5ms/char mock sleep), `batching_real_weights.rs:709` (`sleep(300ms)`). `real_model_api.rs:7`, `batching_real_weights.rs:8`, `real_tool_calls.rs:7`, and `mllama_real_weights.rs:7` cite removed `--test <name>` targets instead of `--test integration`.

### Weak Assertions & Coverage Gaps
- [adapters_http.rs](../crates/pmetal-serve/tests/adapters_http.rs#L159-L186): Verifies HTTP 200 and `"model": "code-lora"`, never checking output divergence from base or restoration after deletion.
- [image_upscale_route.rs](../crates/pmetal-serve/tests/image_upscale_route.rs#L184-L215): Does not decode `b64_json` PNG payload or parse SSE JSON data (checks substring `"event: progress"`/`"complete"` only); lacks 400/404 validation tests.
- [ollama_http.rs](../crates/pmetal-serve/tests/ollama_http.rs#L42-L135): Checks `done == true` and `lines.len() >= 2` without verifying streamed NDJSON reconstruction or 404/error/tool-call cases.
- [continuous_pump.rs](../crates/pmetal-serve/src/continuous_pump.rs#L1462-L1493): `cancel_before_prefill_drops_request` explicitly ignores `let _ = pump.tick(&mut stub);` and does not verify cancelled request never ran.
- **Untested modules/paths**: `src/decision.rs` (0 tests), `src/cluster.rs` (disaggregated server errors, decode client, `/v1/cluster/previews` validation), HTTP adapter error paths (409 duplicate, 404 delete, active delete, continuous batching + LoRA), real tiny speech/transcription engine wiring, and TLS/CORS/shutdown in `server.rs`.

---

## 2. `crates/pmetal-speech`

**Overall:** `45 passed` unit (thorough DSP, speaker, talker, ASR, repetition, word-alignment fixtures); `0 passed; 11 ignored` integration.

### Flaky / Silent-Skip / Gaps
- [qwen3_asr_release.rs](../crates/pmetal-speech/tests/qwen3_asr_release.rs) (4 tests) and [qwen3_tts_release.rs](../crates/pmetal-speech/tests/qwen3_tts_release.rs) (7 tests): Every integration test is `#[ignore]` AND silently early-`return`s when env vars are unset (passing falsely on `--ignored`). Both buffer-cache tests also mutate global cache limits inside shared `tests/integration.rs`.
- Explicit `random::seed(...)` calls ([tts/tests.rs](../crates/pmetal-speech/src/tts/tests.rs#L175-L199), [finetune.rs](../crates/pmetal-speech/src/finetune.rs#L558-L650)) run without `Mutex` guards (`strict-errors` isolates thread-local keys per test thread, though `vocoder/tests/train.rs` still documents `random::seed` as global).
- **Zero non-ignored tests** for `TranscriptStream` (`stt/qwen3_asr/stream.rs`), `Qwen3Tts::{synthesize,speak,clone_voice,prepare_speaker}`, `TextInput::Interleaved`, `SpeakerSlot::{Cloned,Designed}`, `Qwen3Asr::{transcribe,transcribe_chunks}`, `Qwen3ForcedAligner::align`, and `src/qwen3.rs`.

---

## 3. `crates/pmetal-vocoder`

**Overall:** `23 passed` unit; `106 passed; 10 ignored` integration. Non-ignored PyTorch/librosa/nnAudio fixture comparisons are strong.

### Flaky / Silent-Skip / Gaps
- [tests/memory.rs](../crates/pmetal-vocoder/tests/memory.rs#L2-L4) doc claims standalone-binary peak-memory isolation, but `tests/integration.rs` compiles it into one binary where parallel tests allocate MLX memory concurrently.
- Inconsistent `random::seed(...)` locking between `tests/{fused,generator}.rs` and `Mutex`-guarded `tests/train.rs` (`train.rs:26-27` documents the seed as process-wide vs thread-local in [compat/mod.rs](../crates/pmetal-runtime/src/compat/mod.rs#L475)).
- `#[ignore]` tests in [qwen3_tts_codec.rs](../crates/pmetal-vocoder/tests/qwen3_tts_codec.rs#L104-L115) and [real_checkpoint.rs](../crates/pmetal-vocoder/tests/real_checkpoint.rs) silently return/continue when env vars/files are missing.
- No non-ignored `.pt` checkpoint loading tests (`BigVGAN::load_weights`, `BigVGANDiscriminator::load_checkpoint`); sparse edge-case coverage in `codec/{encoder,model}.rs`.

---

## 4. `crates/pmetal-image`

**Overall:** `31 passed` unit; `0 passed; 1 ignored` integration. **High concentration of naive all-zero synthetic tests.**

### Naive / Tautological / Misleading Tests
- [vae.rs](../crates/pmetal-image/src/vae.rs#L1252-L1494):
  - `synthetic_tiny_vae_weights` fills all conv/linear weights & biases with `Array::zeros_f32` (outputs trivially all `0.0`).
  - `tiny_vae_encode_decode_roundtrip_and_shapes` checks only `.shape()` and `.is_finite()`.
  - `tiled_vae_and_save_reload_match_untiled` asserts `z_full.shape() == z_tiled.shape()` and `d_full.shape() == d_tiled.shape()` — **never comparing tiled vs untiled tensor values**, and `save_to_dir`/`from_dir` compares all-zero decodes.
- [flux_dit.rs](../crates/pmetal-image/src/flux_dit.rs#L1011-L1144): All-zero linear weights; checks only `shape() == &[1, 4, 8]` (not even `is_finite()`, and Q8 on zero weights checks no quantization accuracy).
- [flux_pipeline.rs](../crates/pmetal-image/src/flux_pipeline.rs#L409-L431): All-zero DiT/VAE/embeddings; asserts only `(8, 8)`.
- [kandinsky_dit.rs](../crates/pmetal-image/src/kandinsky_dit.rs#L1261-L1462): All-zero weights in `forward_baked_and_unbaked_and_all_quant_modes`; `Q4`/`Mxfp4`/`Nvfp4` serialization round-trips never tested with non-zero weights.
- [pipeline.rs](../crates/pmetal-image/src/pipeline.rs#L1197-L1425): All-zero weights; `staged_profiled_rgba_and_save_quantized_work` runs `out_dyn` vs `out_sync` without ever comparing pixels or alpha preservation.
- [video.rs](../crates/pmetal-image/src/video.rs#L737-L855): `ffmpeg_video_streaming_round_trip_with_audio` silently `return`s if `ffmpeg` is absent; `animated_gif_round_trip_and_recursive` ignores pixel values.
- [tests/real_weights.rs](../crates/pmetal-image/tests/real_weights.rs#L102-L110): Doc comment cites wrong `--test integration` name (`real_weights` is its own binary); despite `parity` name, never compares baked vs diffusers outputs against each other.

### Coverage Gaps
- `src/weights.rs` (0 unit tests: sharded safetensors, FP8 dequantization, fused QKV); `lora.rs` (single tensor only); `gguf.rs` (`Q8_0` only); `vae.rs` (`quant_conv`, `shift_factor`, sampling); `postprocess.rs` (`ColorFix::None`, JPEG/WebP/TIFF, ICC).

---

## 5. `crates/pmetal-mcp`

**Overall:** `13 passed` unit; `66 passed` integration. Schema, protocol, path policy, and spec-generation tests are strong; `jobs.rs` / `serve.rs` have loop/timeout defects and `native.rs` / `catalog.rs` lack coverage.

### Weak / Flaky / Buggy
- Silent polling timeouts without failure: [jobs.rs](../crates/pmetal-mcp/tests/jobs.rs#L72-L78), [L166-L176](../crates/pmetal-mcp/tests/jobs.rs#L166-L176), [L269-L279](../crates/pmetal-mcp/tests/jobs.rs#L269-L279), and [serve.rs](../crates/pmetal-mcp/tests/serve.rs#L300-L310) exit `0..100` `50ms` loops silently on timeout.
- Weak assertions: `jobs.rs:187-197` checks `elapsed_seconds < 20.0` for `300ms` stop grace; `jobs.rs:281-289` checks `!state.starts_with("running")` instead of `== "stopped"`; `serve.rs:315,467` & `paths.rs:249` use wall-clock elapsed upper bounds.
- Helper loop bug in [tests/serve.rs](../crates/pmetal-mcp/tests/serve.rs#L29-L44): `serve_once` spins infinitely if client closes socket before `\r\n\r\n` (`n == 0` unchecked).

### Coverage Gaps
- Untested `native.rs` tools: `model_info`, `inspect_output` (depth/symlink/manifest/`last_jsonl_record`), `delete_local_model`, `download_model`, `verify_model`, `list_local_models`, `device_info` (ok), `search_models` (ok), `model_fit`, `job_reset_lr`, `job_graceful_stop` (running job).
- Untested `catalog.rs` resources (`pmetal://device`, `pmetal://jobs`, invalid subpath) & prompts (`evaluate_adapter`, `export_for_ollama`, errors); `PathPolicy::from_env`, `PMETAL_MCP_ALLOW_*`, `schema_check` nested object properties.

---

## 6. `crates/pmetal-supervisor`

**Overall:** `38 passed` unit; `21 passed` integration. Strong real-process and Seatbelt tests.

### Minor Timing Risks & Gaps
- [tests/supervisor.rs](../crates/pmetal-supervisor/tests/supervisor.rs#L437-L464) (`standard_output_arrives_in_pieces_for_a_job_that_asks`) relies on `sleep 0.2` intervals for chunking (`deltas.len() >= 2`); `wait_until` 5s timeout (`lines 34-42`) leaves tight 700ms margin on `stop_deadline = 4.3s`.
- Gaps: `text::sanitize_delta` (0 unit tests for ANSI/bidi stripping); `sandbox::max_output_bytes` / `truncated` & `\n/\r/\0/)` SBPL rejections; `Supervisor::wait()` timeout; `--log-metrics` fallback when `--log-events` is `None`; `LogBuffer::last_nonblank`; `group.rs` invalid PIDs.

---

## 7. `crates/pmetal` (CLI + TUI)

**Overall:** `38` lib + `412` bin (`1 ignored`, `1` skipped hang) + `22` integration (`3 ignored`) passed.

### Broken / Flaky / Redundant
- **Live-cache hang**: [tui/app/tests.rs](../crates/pmetal/src/tui/app/tests.rs#L1017-L1095) (`every_key_the_tables_document_does_something`) presses `R` on `Models`, `Datasets`, and `Jobs` without overriding `HF_HOME` / `custom_dirs`, spawning blocking scans of real `$HOME/.cache/huggingface` assets inside `spawn_blocking` and blocking Tokio runtime exit (>3m hang observed; passes in `0.10s` with `HF_HOME=/nonexistent`).
- **Global panic-hook mutation**: [tui/terminal.rs](../crates/pmetal/src/tui/terminal.rs#L116-L152) (`a_panic_kills_the_jobs_the_interface_started`) calls `std::panic::take_hook()` / `set_hook()` in parallel test execution.
- **Unnecessary cfg gate**: [inference_runner/tests.rs](../crates/pmetal/src/inference_runner/tests.rs#L412-L419) gates `repetition_detector_no_loop_short_stream` behind `#[cfg(unix)]`.
- **Silent early return**: [cli/doc_examples.rs](../crates/pmetal/src/cli/doc_examples.rs#L253-L257) returns if `docs/cli` isn't found.
- **16 redundant `Default::default()` roundtrips**: [cli/argv_roundtrip.rs](../crates/pmetal/src/cli/argv_roundtrip.rs#L330-L676) duplicate the full `round_trips(...)` tests (`lines 689-1662`).
- **Single-profile corpus smoke**: [commands/bench/tests.rs](../crates/pmetal/src/commands/bench/tests.rs#L68-L75) only checks `moe_only = true, quick = false`.

### Coverage Gaps
- `tests/graceful_stop/main.rs` omits `train-mtp`, `train-diffusion`, `train-tts`, `train-asr`.
- Command modules (`decide`, `dflash`, `eval`, `imatrix`, `ollama`, `search`, `serve`, `speak`, `train_asr`, `train_tts`, `transcribe`, `upscale`, `cluster`) lack unit tests.
- `tui/tabs/tools.rs:500-565` checks 5 of 14 `ToolTab` constructors; `tui/forms_cli.rs:248-431` tests non-default values for 13 of 28 specs; TUI LR modal, HF download/search, dataset conversion, and `--metrics-file` tailing lack app-level tests.

---

## 8. `crates/pmetal-py`

**Note:** Excluded from `cargo test --workspace`; pytest could not run in this environment (`pytest` not installed). Audited statically:
- **Silent skips**: `test_threads.py:34-39` (passes vacuously on GIL Python), `test_jobs.py:78-83` (skips if CLI absent), `test_metallib.py:29-36` (skips unless wheel `_bin` staged), `test_stubs.py:33-80` (skips if `mypy`/`pyright` missing), `test_errors.py:94-117` (skips without `test-hooks`).
- **Timing & signal races**: `test_real_cli.py:81-95` (`sleep(0.5)` after `"started"` before `cancel()`), `threading.Timer` SIGINT races in `test_model.py`, `test_infer.py`, `test_dflash.py`, `test_hub.py`, `test_jobs.py`; wall-clock GIL tick ratios in `test_dflash.py`, `test_model.py`, `test_hub.py`.
- **Mocked / trivial / gaps**: `metallib.rs:52-61` trivial single path check; `test_fast_language_model.py:139-182` mocks `pmetal.fast.{run,Model.load,infer}` with `MagicMock` and never calls `SFTTrainer.train()` / `GRPOTrainer.train()`; `system_info()` has 0 runtime tests; `upload_model()` only tests error path; `test_real_cli.py` only covers 3 of 28 specs.

---

## 9. `crates/pmetal-gui`

**Execution:** `bun test` (`39 pass; 0 fail`); Tauri Rust (`111 passed; 0 failed; 1 ignored`).

### Defects & Gaps
- [src-tauri/src/state/tests.rs](../crates/pmetal-gui/src-tauri/src/state/tests.rs#L321-L328) (`f_script`): Writes `std::env::temp_dir().join("pmetal-gui-state-test-<pid>")` outside `TempDir` and leaks it on disk.
- Sleep-sensitive tests: [hub.rs](../crates/pmetal-gui/src-tauri/src/hub.rs#L517-L543) (`30ms` wait vs `300ms` mock future), [jobs/tests.rs](../crates/pmetal-gui/src-tauri/src/jobs/tests.rs#L211-L236) (`200ms` wait for `/bin/sh` `trap`).
- [components.test.ts](../crates/pmetal-gui/src/lib/components/components.test.ts#L1-L215): SSR-only HTML substring checks with global `$app/state` mock and shared `formsStore` mutation; [recipes.test.ts](../crates/pmetal-gui/src/lib/recipes.test.ts#L37-L62) manually duplicates `trainAllowed` keys instead of reading generated specs and skips checking `GRPO_RECIPES` / `PREFERENCE_RECIPES`.
- **Untested**: All 8 SvelteKit routes, `api.ts`, `jobs.svelte.ts`, `stores.svelte.ts`, `src-tauri/src/logging.rs`, and all `#[tauri::command]` dispatchers (`commands.rs` tests helpers only).

---

## 10. `fuzz/`

- [torch_pickle.rs](../fuzz/fuzz_targets/torch_pickle.rs#L5-L7): Only calls `pickle::load(data)`; never fuzzes `TorchArchive::open` ZIP/ZIP64 parsing in `pmetal-hub/src/torch/zip.rs`.
- [gguf_quantize.rs](../fuzz/fuzz_targets/gguf_quantize.rs#L6-L51): Filters out unsupported dtypes, aligns length to `block_size`, restricts to `[1, n]`, and builds valid positive `importance` — never fuzzing error invariants.
- [gguf_dequant.rs](../fuzz/fuzz_targets/gguf_dequant.rs#L6-L32): Restricts to `[1, aligned]` and casts `(n_blocks * block_len) as i32` (potential truncation at huge `-max_len`); never tests invalid shapes or `expected_byte_size_checked`.
- [gguf_reader.rs](../fuzz/fuzz_targets/gguf_reader.rs#L25-L32): Uses `.unwrap_or(i32::MAX)` and discards `dequantize` errors.
- Missing fuzz targets for safetensors headers and Jinja chat template rendering.

---

## 11. CI Workflows & Build Scripts

- **Broken nightly ANE filter**: [.github/workflows/nightly-real-weights.yml](../.github/workflows/nightly-real-weights.yml#L41) runs `cargo test --release -p pmetal-metal -- --ignored --test-threads=1 ane::`, which only matches `src/ane/` unit tests and skips all 12 `#[ignore]` integration tests in `ane_extend::`, `ane_lm::`, and `ane_training_e2e::`.
- **Shared-cache `DOCS_RS=1` hazard**: [crates/pmetal-metal/build.rs](../crates/pmetal-metal/build.rs#L34-L38) writes a 0-byte `pmetal_kernels.metallib`, and line 537 (`!metallib_file.exists()`) skips relinking on the next non-`DOCS_RS` build because the 0-byte file still exists and `.air`/`.flags` appear up-to-date.
