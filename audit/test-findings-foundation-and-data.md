# Test Audit Findings: Foundation, Data & Runtime Crates

Covers `pmetal-core-derive`, `pmetal-core`, `pmetal-cache`, `pmetal-data`, `pmetal-gguf`, `pmetal-hub`, `pmetal-metal`, and `pmetal-runtime`.

---

## 1. `crates/pmetal-core-derive`

**Overall:** Clean and strong (`11 passed` unit tests in [src/lib.rs](../crates/pmetal-core-derive/src/lib.rs#L1362-L1531) + integration/trybuild tests in `pmetal-core`).

### Coverage Gaps
- `#[job(repeat)]`, `#[job(valued)]`, `#[job(always)]` error paths (`check_attr_consistency`, [src/lib.rs](../crates/pmetal-core-derive/src/lib.rs#L752-L797)) and duplicate `--flag` rejection across fields ([src/lib.rs](../crates/pmetal-core-derive/src/lib.rs#L150-L156)) have no unit or `trybuild` compile-fail tests.
- Hyphen-prefixed `--flag=val` escaping ([src/lib.rs](../crates/pmetal-core-derive/src/lib.rs#L1124-L1189)) is tested only on plain `i64` in [job_spec_derive.rs](../crates/pmetal-core/tests/job_spec_derive.rs#L223), not on `String`, `Option<String>`, `csv`, or `repeat`.
- Exact inclusive `min`/`max` range equality and `kind = "enum"` on `Option<String>` allowing `""` ([src/lib.rs](../crates/pmetal-core-derive/src/lib.rs#L1289-L1308)) are untested.

---

## 2. `crates/pmetal-core`

**Overall:** Core config/form/derive tests (`184 passed` unit, `21 passed` integration) are strong; job spec unit tests and `safetensors_index.rs` contain stale/boilerplate checks, and `types.rs` / `events.rs` / `validation.rs` / `paths.rs` have gaps.

### Broken / Stale Tests
- [safetensors_index.rs](../crates/pmetal-core/src/safetensors_index.rs#L295-L324) (`an_index_round_trips_through_a_file`, `a_failed_write_leaves_the_old_index_and_no_partial_file`):
  - Asserts `!dir.path().join(format!("{INDEX_FILE}.partial")).exists()` (line 305) and `!dir.path().join("blocked.partial").exists()` (line 322), whereas `ShardIndex::write` (lines 177–180) creates `.<pid>.<seq>.partial`. Neither assertion would catch a leaked temp file.
  - Line 316 reads `before` from `path` (`model.safetensors.index.json`), while line 320 writes to `blocked` (`dir.path().join("blocked")`), so line 323 does not test failed overwrite atomicity on `path`.

### Naive / Theatrical / Misnamed Tests
- **Boilerplate `argv_round_trip` tests (`crates/pmetal-core/src/jobs/*.rs`)**: Assert only `.contains(&"--flag")` on 2–3 flags without checking values or parsing back: [decide.rs](../crates/pmetal-core/src/jobs/decide.rs#L82-L93), [dflash.rs](../crates/pmetal-core/src/jobs/dflash.rs#L153-L163), [distill.rs](../crates/pmetal-core/src/jobs/distill.rs#L583-L594), [embed_train.rs](../crates/pmetal-core/src/jobs/embed_train.rs#L258-L268), [eval.rs](../crates/pmetal-core/src/jobs/eval.rs#L235-L244), [fuse.rs](../crates/pmetal-core/src/jobs/fuse.rs#L85-L95), [grpo.rs](../crates/pmetal-core/src/jobs/grpo.rs#L712-L721), [infer.rs](../crates/pmetal-core/src/jobs/infer.rs#L821-L830), [merge.rs](../crates/pmetal-core/src/jobs/merge.rs#L366-L377), [pack_experts.rs](../crates/pmetal-core/src/jobs/pack_experts.rs#L68-L77), [pretrain.rs](../crates/pmetal-core/src/jobs/pretrain.rs#L312-L321), [quantize.rs](../crates/pmetal-core/src/jobs/quantize.rs#L266-L275), [rlkd.rs](../crates/pmetal-core/src/jobs/rlkd.rs#L393-L404), [tokenize.rs](../crates/pmetal-core/src/jobs/tokenize.rs#L93-L103), and [bench.rs](../crates/pmetal-core/src/jobs/bench.rs#L76-L87) (`defaults_emit_argv`).
- [train.rs](../crates/pmetal-core/src/jobs/train.rs#L1396-L1407) (`argv_round_trip_via_serde`): Never calls `to_argv()`; only round-trips YAML via `serde_saphyr`.
- **Trivial constant assertions (`subcommand_and_kind`)**: `train.rs:1268-1271`, `serve.rs:1036-1039`, `train_asr.rs:303-306`, `train_diffusion.rs:301-307`, `train_draft.rs:316-319`, `train_tts.rs:274-277`.
- [events.rs](../crates/pmetal-core/src/events.rs#L1073-L1077) (`null_sink_drops`): Calls no-op `NullSink.emit(...)` and asserts default `!sink.is_cancelled()`.

### Coverage Gaps
- [types.rs](../crates/pmetal-core/src/types.rs): Zero unit tests (`Dtype::size_bytes`, `TrainingState::tokens_per_sec`, `update_step`, `next_epoch`, `Quantization` serde names, `lenient_f64`).
- [events.rs](../crates/pmetal-core/src/events.rs): Zero tests for `BroadcastSink` (lines 683–703), `TrainingCallbackToSink` (lines 742–829), `JobStatus::apply_event` terminal-state absorption (lines 510–515) & non-regression from `Running` (lines 529–533), `Phase::message()`, `JobEvent::set_job_id`.
- Untested edge cases in [validation.rs](../crates/pmetal-core/src/validation.rs) (`DistributedTrainingConfig`, `LoraConfig::loraplus_lr_ratio`/`all-linear`), [paths.rs](../crates/pmetal-core/src/paths.rs#L121-L152) (`find_adapter_weights`, `adapter_dir`, `adapter_base_model`, root `"/"` rejection), [control.rs](../crates/pmetal-core/src/control.rs#L54-L68) (`write_lr_control` validation), [scheduler.rs](../crates/pmetal-core/src/scheduler.rs#L203-L227) (`step()`, `set_step()`, `is_complete()`), and `normalize()` rules in `train_draft`, `train_mtp`, `serve`, `merge`, `infer`, `upscale`.

---

## 3. `crates/pmetal-cache`

**Overall:** Reference parity tests (`kv_cache/reference_tests.rs`, `prefix_cache.rs`) are detailed (`134 passed; 1 ignored` unit; `5 ignored` cost tests); global memory-counter races and shape-only unit tests remain.

### Flaky / Unsafe Tests
- [fused_batch.rs](../crates/pmetal-cache/src/kv_cache/fused_batch.rs#L896-L950) (`growing_does_not_hold_the_cache_twice`): Uses process-global `reset_peak_memory()`, `get_active_memory()`, `get_peak_memory()` without process isolation.
- [reference_tests.rs](../crates/pmetal-cache/src/kv_cache/reference_tests.rs#L1388-L1428) & [fused_batch.rs](../crates/pmetal-cache/src/kv_cache/fused_batch.rs#L955-L984): `moves <= 6` / `moves <= steps / 16` checks explicitly depend on Metal command-buffer release timing under load.

### Naive / Weak / Coverage Gaps
- [prefix_cache.rs](../crates/pmetal-cache/src/prefix_cache.rs#L1497-L1534) (`async_disk_tier_enforces_backpressure_and_drop_drains_cleanly`): Sets `max_inflight = 1` across 16 inserts, but only asserts `pc.disk_len() >= 1` without checking `dropped_disk_writes()` or proving backpressure fired.
- [kv_cache/tests.rs](../crates/pmetal-cache/src/kv_cache/tests.rs): Builder-only checks (`test_kv_cache_config`, `test_cache_mode_{rotating,quantized,turboquant,turboquant_mixed}`) and shape/flag checks on `zeros`/`ones` (`test_kv_cache_basic`, `test_kv_cache_accumulation`, `test_batch_kv_cache`, `test_batch_kv_cache_reset_indices`); `BatchKVCache` lacks numerical value equivalence tests.
- [mamba.rs](../crates/pmetal-cache/src/kv_cache/mamba.rs#L351-L395): `test_gdn_rollback_*` in `kv_cache/tests.rs` hardcodes `conv_kernel_size: 1`, leaving `update_conv_state` and `rewind` for `conv_kernel_size > 1` completely untested.
- [sparse_kv_store.rs](../crates/pmetal-cache/src/sparse_kv_store.rs#L1058-L1191): Only 2 tests; lacks multi-history/multi-layer isolation, block-boundary incremental appends, partial-tail warmup seeding, asymmetric `head_dim != value_head_dim`, and error-path tests.
- Zero-assertion `#[ignore = "timing; run by hand"]` benchmarks in [kv_cache_cost.rs](../crates/pmetal-cache/tests/kv_cache_cost.rs#L92-L137) and [reference_tests.rs](../crates/pmetal-cache/src/kv_cache/reference_tests.rs#L1319-L1350).

---

## 4. `crates/pmetal-data`

**Overall:** Parity/packing/streaming tests are extensive (`191 passed; 3 ignored` unit; `76 passed; 6 ignored` integration), but contain one tautological assertion, non-iterating iterator tests, and an env-var race.

### Broken / Tautological / Misleading Tests
- [tokenizer.rs](../crates/pmetal-data/src/tokenizer.rs#L782-L806) (`offsets_are_byte_spans_of_the_input`, line 797): `assert!(s >= end.min(s) && e >= s);` — `s >= end.min(s)` is always true for any integers, failing to enforce non-backwards spans (`s >= end`).
- [dataloader.rs](../crates/pmetal-data/src/dataloader.rs#L972-L987), [L1033-L1053](../crates/pmetal-data/src/dataloader.rs#L1033-L1053) (`test_dataloader_iterator`, `test_batch_iterator`): Only assert `loader.num_batches() == 3` / `4` and never call `.next()` or `.try_next_batch()`.
- [bpe_files.rs](../crates/pmetal-data/tests/bpe_files.rs#L91-L102) (`full_release_matches_transformers`): `#[ignore]` test that silently returns `()` when `QWEN2_BPE_DIR`/`QWEN2_BPE_EXPECTED` are unset; same in [throughput.rs](../crates/pmetal-data/tests/throughput.rs#L126-L193) when `PMETAL_BENCH_TOKENIZER` is unset (zero assertions on packed output; doc also cites stale `--test throughput` / `--test chat_template_audit` in `chat_template_audit.rs:45`).
- [doc_ingest.rs](../crates/pmetal-data/src/doc_ingest.rs#L795-L810) (`txt_chunking_respects_size_and_overlap_and_strips_html`): Checks `chunks.len() >= 3` and `contains("Beta")`, never verifying `len <= 300` or overlap.

### Flaky / Env Races & Gaps
- [chat_template_kwargs_parity.rs](../crates/pmetal-data/tests/chat_template_kwargs_parity.rs#L96-L109), [chat_template_suite.rs](../crates/pmetal-data/tests/chat_template_suite.rs#L108-L116), and [chat_template_audit.rs](../crates/pmetal-data/tests/chat_template_audit.rs#L346-L363) all run in `tests/integration.rs` and mutate `PMETAL_CHAT_TEMPLATE_FROZEN_DATE` (`"2026-01-15"` vs `"2026-04-14"`) via `std::env::set_var` without locking.
- [rows.rs](../crates/pmetal-data/src/rows.rs#L1111-L1128) sleeps `1100ms` twice for mtime separation.
- [image_processing.rs](../crates/pmetal-data/src/image_processing.rs#L1028-L1079) has constructor-field/single-pixel assertions (full image parity is in `tests/`), [jinja_chat.rs](../crates/pmetal-data/src/jinja_chat.rs#L672-L679) only tests `%Y` digits, and [dataset/embedding.rs](../crates/pmetal-data/src/dataset/embedding.rs) has zero tests.

---

## 5. `crates/pmetal-gguf`

**Overall:** Strong roundtrip and byte-exact dequant tests (`120 passed` unit; `36 passed; 2 ignored` integration).

### Weak / Naive / Gaps
- [dynamic.rs](../crates/pmetal-gguf/src/dynamic.rs#L958-L986) (`test_tensor_type_selection`): Asserts `q_proj_type == GgmlType::Q6K || q_proj_type == GgmlType::Q4K`, passing even if top-percentile selection failed, and passes `&[]` shape (skipping alignment fallback).
- Zero-assertion / discarded-output tests: [reader.rs](../crates/pmetal-gguf/src/reader.rs#L1148-L1158) (`corrupting_any_byte_never_panics`: `let _ = read(bytes);`), [quantize.rs](../crates/pmetal-gguf/src/quantize.rs#L1350-L1379) (`non_finite_input_does_not_panic`: `let _ = quantize(...).unwrap();` never inspects quantized bytes).
- Trivial static/default/Display tests: `dynamic.rs:1118-1126` (`Default`), `types.rs:679-691` (5 static sizes), `reader.rs:863-868` (`Display`), `writer.rs:667-692` (subsumed by round-trip).
- Coverage gaps: `Q1_0` omitted from [quantize.rs](../crates/pmetal-gguf/src/quantize.rs#L1054-L1073) round-trip error and stability tests; [quantize_reference.rs](../crates/pmetal-gguf/tests/quantize_reference.rs#L71-L80) only covers 8 formats (omits `Q2K`–`Q8K`, `Iq4Nl`, `Iq4Xs`, `Nvfp4`, `Q1_0`); [tokenizer.rs](../crates/pmetal-gguf/src/tokenizer.rs) has 0 unit tests; [real_files.rs](../crates/pmetal-gguf/tests/real_files.rs#L5) and [throughput.rs](../crates/pmetal-gguf/tests/throughput.rs#L2) doc comments reference removed `--test real_files` / `--test throughput` targets.

---

## 6. `crates/pmetal-hub`

**Overall:** Fake-hub HTTP/upload/search tests (`159 passed; 1 ignored` unit; `50 passed; 3 ignored` integration) are rich, but suffer from a severe cross-module env-var race and one tautological resolver test.

### Broken / Unsafe / Naive
- **Env-var race in [tests/integration.rs](../crates/pmetal-hub/tests/integration.rs#L6-L12)**:
  - [download_fake_hub.rs](../crates/pmetal-hub/tests/download_fake_hub.rs#L21-L48) (`OnceLock` calling `set_var("HF_ENDPOINT" | "HF_HUB_CACHE" | "HF_HOME")`) races against [support/fixtures.rs](../crates/pmetal-hub/tests/support/fixtures.rs#L10-L27) (`Once` calling `remove_var("HF_ENDPOINT" | "HF_HUB_CACHE")` + `set_var("HF_HOME")`) in the same test binary, causing races under parallel runs and leaking endpoints into `real_hub`.
- [resolve.rs](../crates/pmetal-hub/src/resolve.rs#L101-L110) (`an_existing_directory_wins_over_a_hub_id`): Passes an absolute `TempDir` path (`/var/...`), which already returns `false` from `is_hf_id`, making the test pass even if `.exists()` precedence broke.
- [tensors.rs](../crates/pmetal-hub/src/tensors.rs#L238-L249) (`non_safetensors_input_is_an_error_not_a_panic`): Discards `let _ = summarize_safetensors(&path);` for `b""`, `b"short"`, and empty `{}` cases, only asserting `is_err()` on `[0xff; 64]`.
- Timing/mtime sensitivity: [cache.rs](../crates/pmetal-hub/src/cache.rs#L494) & `:555` (`thread::sleep(20ms)` for snapshot ordering), [download_options.rs](../crates/pmetal-hub/tests/download_options.rs#L158-L171) (`started.elapsed() < 10s`).

---

## 7. `crates/pmetal-metal`

**Overall:** `172 passed; 4 ignored` unit; `3 passed; 12 ignored` integration after cleaning stale 0-byte `pmetal_kernels.metallib` left by shared `DOCS_RS=1` cache. Contains stale expectations, conditional early returns, RSS races, and weak assertions.

### Broken / Stale / Conditional-Skip / Racy
- **Shared-cache `DOCS_RS=1` hazard**: Running `DOCS_RS=1 cargo doc` writes a 0-byte placeholder `pmetal_kernels.metallib` ([build.rs](../crates/pmetal-metal/build.rs#L34-L38)); subsequent non-`DOCS_RS` builds check `let library_stale = !stale.is_empty() || !metallib_file.exists();` ([build.rs](../crates/pmetal-metal/build.rs#L537)) without checking `len() == 0`, skipping relinking and failing all 32 `MetalContext` tests with `LibraryLoad("Invalid library file (unexpected end of file)")` until `cargo clean -p pmetal-metal`. Also note [ane_lm.rs](../crates/pmetal-metal/tests/ane_lm.rs#L3) cites removed `--test ane_lm`.
- [accelerate.rs](../crates/pmetal-metal/src/accelerate.rs#L1011-L1032) (`test_cross_entropy_basic`): Stale expectation `-(sm[2] + 1e-10).ln()` and completely ignores `dlogits`.
- [context.rs](../crates/pmetal-metal/src/context.rs#L1051-L1068) (`new_command_buffers_do_not_accumulate`): Measures process-wide `resident_kib()` (`ps -o rss=`) while parallel tests run in the same binary.
- **Silent early returns**: `context.rs:1103-1105` (`Unknown` GPU family), `context.rs:1332-1334` (`!residency_set_active()`), `chip.rs:349` (`Unknown` GPU), `kernels/dw_gemm.rs:488-499` (`!supports_mpp()`), `ane/runtime.rs:1306-1368, 1575-1602, 1446, 1492, 1606` (`AneNotAvailable => return`), and all 4 `#[ignore]` tests in [tests/ane_lm.rs](../crates/pmetal-metal/tests/ane_lm.rs#L38-L187) (silently pass when env vars unset).

### Naive / Weak / Gaps
- Zero assertions: `accelerate.rs:854-857` (`test_scale_inplace_empty`), `neon_convert.rs:317-322` (`test_empty_slices`), `tests/ane_extend.rs:342` (benchmark).
- Finiteness/ratio-only checks: `accelerate.rs:1147-1156` (`gemm_accepts_exactly_sized_operands_in_every_transpose_mode` checks only `.is_finite()`), `neon_convert.rs:375-379` (subnormal checked only with `.is_finite()`), `ane/loss.rs:104-162` (sign/ratio/positivity only, no exact `dlogits`), `ane/iosurface.rs:827-833, 937-943` (`< 0.01` / `< 0.1` instead of exact fp16 equality).
- Duplicate/theatrical test: [ane/dynamic_trainer/tests.rs](../crates/pmetal-metal/src/ane/dynamic_trainer/tests.rs#L73-L86) (`test_dynamic_trainer_no_recompile_needed`) duplicates `test_dynamic_trainer_creation` and asserts `compile_count() == 0` without compiling or running any step.
- MIL tests (`dynamic_kernel.rs`, `mil.rs`) only assert `.mil_text.contains(...)`; `ane_training_e2e.rs` checks only `is_ok()` / `last_loss < first_loss` / gradient sign agreement.
- Gaps: `Lut4`/`Lut6` in `tests/ane_extend.rs`; `kernels/batched_command_buffer.rs` error paths; `msl_layout.rs`; `error.rs`.

---

## 8. `crates/pmetal-runtime`

**Overall:** `457 passed; 9 ignored` unit; `151+1+1 passed; 4 ignored` integration. Most core/TurboQuant reference tests are rigorous, but compiled cache states go unchecked, one VJP check skips accuracy, and `buffer_cache_limit.rs` breaks its own process isolation.

### Broken / Stale / Racy
- **Isolation violated by [Cargo.toml](../crates/pmetal-runtime/Cargo.toml) + [integration.rs](../crates/pmetal-runtime/tests/integration.rs#L8)**: [buffer_cache_limit.rs](../crates/pmetal-runtime/tests/buffer_cache_limit.rs#L7) states *"This is its own test binary"*, yet compiles inside `integration.rs` and mutates process-global cache limits unsynchronized against [device_controls.rs](../crates/pmetal-runtime/tests/device_controls.rs#L31).
- [generation_stream_leak.rs](../crates/pmetal-runtime/tests/generation_stream_leak.rs#L61): Process-wide `ps -o rss=` inside shared `integration` binary.
- [metal_kernel.rs](../crates/pmetal-runtime/tests/metal_kernel.rs#L148): `let _ = pmetal_runtime::check_unobserved_error();` swallows runtime error state instead of asserting it was set/cleared (lines 148, 180, 195).
- Env / conditional skips: `env_flag.rs:30-39` (`env::set_var` without isolation), `src/memory.rs:96` (`bound_command_buffer_memory` sets `MAX_MB_PER_BUFFER` unsynchronized at startup), `nn/gated_delta_tests.rs:521-535` (reads ambient `PMETAL_GDN_CHUNK_SIZE`), `metallib.rs:301-317` & `inline_array/diagnostics.rs:504-508` (early returns), `tests/unseeded_draws.rs:56` (non-ignored worker test early-returns unless triggered).

### Numerical Parity Drops & Naive Tests
- [qwen3_native/mod.rs](../crates/pmetal-runtime/src/qwen3_native/mod.rs#L1013-L1271):
  - `compiled_quantized_attn_matches_eager_across_affine_and_mxfp4` (line 1048) never asserts `(comp_k, comp_v)` match `(upd_k, upd_v)`.
  - `compiled_mixed_quantized_gdn_matches_eager_replay_path` (lines 1134–1271) never compares `c_compiled.{conv_state, ssm_state}` against `c_eager`.
- [nn/gated_delta_tests.rs](../crates/pmetal-runtime/src/nn/gated_delta_tests.rs#L1049-L1065) (`unit_lower_inverse_handles_correlated_chunk_64_and_128_without_overflow`): Claims exact VJP verification in doc comment, asserts only `.is_finite()`.
- [turboquant/mixed_tests.rs](../crates/pmetal-runtime/src/turboquant/mixed_tests.rs#L173-L196): `truncate_a_mixed_cache_and_continue` and `outlier_counts_are_rounded_to_what_the_kernels_read` (line 255) check only `.len()` instead of reconstructed key/attention equivalence.
- Shape/dtype/loose checks: `tests/smoke.rs` (shapes only, never checks `3.0` / RMS values), `tests/multi_axis_shape_ops.rs` (`zeros` + shapes only), `tests/fused_image_ops.rs:79-83` (shapeless check verifies shape only), `tests/sdpa_vjp.rs:97-119` (`.is_finite()` only, no uncheckpointed comparison), `scalar.rs:156-190` & `decode.rs:1794-1799` (dtype only), `inline_array/eval.rs:224-230` (f16/bf16 byte length only), `try_ops.rs:384-389` (shape only, never evals or checks error flag), `compat/ops.rs:600-621` (loose inequality on exact FP8 values), `compat/layers.rs:2195-2212` (discards evaluated `y`), `qwen3_native/load.rs:1248` (`<= 0.75` diff).
- Benchmark / wall-clock tests inside test binaries: `eval_batch.rs`, `adamw_bench.rs`, `moe_prefill_bench.rs`, `turboquant/bench_tests.rs`, `nn/attention_tests.rs`, `codebook_tests.rs::building_a_codebook_is_cheap` (`elapsed < 3s` with no codebook assertion).

### Coverage Gaps
- Zero tests in [compat/indexing.rs](../crates/pmetal-runtime/src/compat/indexing.rs), [qwen3_native/speculative.rs](../crates/pmetal-runtime/src/qwen3_native/speculative.rs) (`rewind_verify`, `commit_tree_gdn`), and [native_checkpoint.rs](../crates/pmetal-runtime/src/native_checkpoint.rs).
- Native forward/cache/moe/generate submodules outside `qwen3_native/mod.rs` and `gemma4_native/tests.rs` lack unit/synthetic execution tests in `pmetal-runtime`.
