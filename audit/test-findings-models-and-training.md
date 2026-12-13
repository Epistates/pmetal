# Test Audit Findings: Models, Adaptation, Merging & Training Crates

Covers `pmetal-models`, `pmetal-lora`, `pmetal-merge`, `pmetal-distill`, `pmetal-distributed`, and `pmetal-trainer`.

---

## 1. `crates/pmetal-models`

**Overall:** `478 passed` unit; `367 passed; 40 ignored` integration. Integration parity suites are comprehensive for newer models, while inline architecture tests are largely shape-only and two real-weights integration tests skip silently without `#[ignore]`.

### Broken / Stale / Silent-Skip Tests
- **Unignored real-weights tests that return green when env vars are missing**:
  - [modernbert_real_weights.rs](../crates/pmetal-models/tests/modernbert_real_weights.rs#L19-L23) (`PMETAL_MODERNBERT_DIR`)
  - [sentence_transformers_real_weights.rs](../crates/pmetal-models/tests/sentence_transformers_real_weights.rs#L20-L26) (`PMETAL_MINILM_DIR`)
- **`#[ignore]` tests that return silently when env vars are missing** (passing falsely on `--ignored`): [ane_dflash.rs](../crates/pmetal-models/tests/ane_dflash.rs#L56-L137), [ane_generation.rs](../crates/pmetal-models/tests/ane_generation.rs#L42-L141), [ane_penalties.rs](../crates/pmetal-models/tests/ane_penalties.rs#L67-L178), [gpt_oss_real_weights.rs](../crates/pmetal-models/tests/gpt_oss_real_weights.rs#L133-L173), [last_position_real_weights.rs](../crates/pmetal-models/tests/last_position_real_weights.rs#L39-L42), [deepseek_native_real_weights.rs](../crates/pmetal-models/tests/deepseek_native_real_weights.rs#L71-L137), [mllama_parity.rs](../crates/pmetal-models/tests/mllama_parity.rs#L226-L232), [gemma4_parity.rs](../crates/pmetal-models/tests/gemma4_parity.rs#L824-L831), and [real_checkpoint_layouts.rs](../crates/pmetal-models/tests/real_checkpoint_layouts.rs#L104-L107).
- **Discarded outputs / zero-assertion benchmark**: [ane_penalties.rs](../crates/pmetal-models/tests/ane_penalties.rs#L172-L248) (`sampling_overhead_on_qwen3_4b`), [pld.rs](../crates/pmetal-models/src/pld.rs#L485-L533) (`let _ = generate_pld_streaming_with(...)` ignores `GenerationOutput`), and [generation.rs](../crates/pmetal-models/src/generation.rs#L1736-L1782) (ignores returned prefill logits).
- **Misleading fp16 MoE test**: [llama4.rs](../crates/pmetal-models/src/architectures/llama4.rs#L1364-L1389) (`test_llama4_moe_accepts_float16_inputs`) only casts `x` to `Float16` while weights remain `Float32`, promoting outputs back to `Float32`.

### Naive / Shape-Only / Flaky / Gaps
- **Shape-only unit tests across `src/architectures/`**: `llama.rs:505-596`, `qwen2.rs:589-656`, `mistral.rs:490-614`, `phi.rs:702-884`, `gemma.rs:1257-1438`, `cohere.rs:855-889`, `granite.rs:1506-1656`, `qwen3.rs:870-939`, `qwen3_moe.rs:1066-1444`, `qwen3_next/tests.rs:130-217,815-845`, `gpt_oss.rs:1522-1539` (zeros + shape), `deepseek.rs:1396-1424` (does not check finiteness), `diffusion_gemma/tests.rs:285-372`, `llama4.rs:1106-1118`, `dflash_draft.rs:845-868`, `mllama.rs:1836-1963`, `gemma4_vision.rs:925-956`.
- **Plumbing-only integration checks**: [compute_dtype.rs](../crates/pmetal-models/tests/compute_dtype.rs#L1-L55) never calls `forward_with_cache`; [cached_decode.rs](../crates/pmetal-models/tests/cached_decode.rs) keeps TurboQuant in its 9-token exact window; [dflash_gdn_rewind.rs](../crates/pmetal-models/tests/dflash_gdn_rewind.rs#L70) omits `kept = 0`.
- **RNG seeding & timing / env sensitivity**: Unkeyed `random::normal` / `::new()` calls in named `#[test]` threads are deterministically seeded from the test thread name via `pmetal-runtime`'s `strict-errors` ([strict_seed.rs](../crates/pmetal-runtime/src/strict_seed.rs)), though [generation.rs](../crates/pmetal-models/src/generation.rs#L1484-L1528) uses Monte Carlo bounds sensitive to seed hash shifts. [qwen3_next_expert_offload.rs](../crates/pmetal-models/tests/qwen3_next_expert_offload.rs#L271) mutates `SLAB_BYTES_ENV_VAR` inside shared `tests/integration.rs` under `#[serial]`. [ane_generation.rs](../crates/pmetal-models/tests/ane_generation.rs#L159-L163) asserts `reused * 4 < with_load`; [model_thread.rs](../crates/pmetal-models/src/model_thread.rs#L341-L349) spins up to 1,000 `yield_now()` calls.
- **Gaps**: No synthetic HF forward parity fixture for `Llama`, `Mistral`, `Phi`, `Phi4`, `Gemma` v1, or `Gemma3`; `tests/cached_decode.rs` omits MoE & hybrid architectures.

---

## 2. `crates/pmetal-lora`

**Overall:** `24 passed` unit; `84 passed; 3 ignored` integration. Solid base-parity and gradient checks on covered dense/some MoE cases, but silent skips and missing DoRA/rsLoRA/dropout/multimodal runtime tests exist.

### Broken / Silent-Skip / Misleading
- **Silent `else { continue }` loops with no minimum `checked` guard**: [base_parity.rs](../crates/pmetal-lora/tests/base_parity.rs#L230-L240) (also lines `273-279`, `388-399`, `710-714`, `750-754`), [qlora.rs](../crates/pmetal-lora/tests/qlora.rs#L105-L109), and [tests/common/mod.rs](../crates/pmetal-lora/tests/common/mod.rs#L608-L613) (`silent_adapters`). If model staging/loading fails, the tests pass vacuously with zero assertions.
- [gradient_checkpointing.rs](../crates/pmetal-lora/tests/gradient_checkpointing.rs#L320-L334) (`the_support_check_and_the_setter_agree`): Comment claims coverage of unsupported architectures, but `CASES` only contains architectures supporting gradient checkpointing.

### Feature Coverage & Test Gaps
- *(Note: Unkeyed random draws in `tests/neftune.rs`, `tests/base_parity.rs`, and `src/` are deterministically seeded per test thread via `strict-errors`.)*
- **Untested LoRA features**: `supports_adapter_bypass` / `set_adapters_enabled` (0 tests), `use_dora` forward/gradient/merge/QLoRA math (only PEFT serialization tested), `use_rslora` `alpha / sqrt(r)` runtime scaling (only PEFT serialization tested), `dropout > 0.0` / `set_training`, `forward_with_images` / multimodal LoRA, `has_recurrent_layers`, `create_cache_with_mode`, and `LoraInit::Loftq` training steps.

---

## 3. `crates/pmetal-merge`

**Overall:** `197 passed` unit; `45 passed` integration. Mathematical unit tests on Slerp/TIES/DARE/ModelStock/RAM/NearSwap/MoE permutation are good, with minor naive/coverage gaps.

### Naive / Misleading / Gaps
- [dtype_consistency.rs](../crates/pmetal-merge/tests/dtype_consistency.rs#L126-L144) (`matching_dtype_passes_through`): Discards `let _ = MergeBuilder::...::run().expect(...)` with zero assertions on output files, tensor values, or dtypes.
- [stochastic_methods.rs](../crates/pmetal-merge/tests/stochastic_methods.rs#L1-L69): Doc header claims coverage of `DARE, DELLA`, but only tests `DareMerge`.
- [breadcrumbs.rs](../crates/pmetal-merge/src/methods/breadcrumbs.rs#L152-L183): Unit tests only use 1-element `[1]` tensors; combined `with_ties() + gamma > 0 + density < 1` is untested.
- **Untested variants**: `DellaMerge::new()` (`elect_sign: true`) merge math, `PassthroughMerge::merge` unit test, 7 of 12 `requires_base_model()` variants in `config.rs:1012-1035`, `FisherMerge` (`fallback_to_mean: false`), `RegMeanMerge` degenerate Gram fallbacks, and end-to-end `MergeBuilder` tests for 14 of 18 `MergeMethodConfig` variants.

---

## 4. `crates/pmetal-distill`

**Overall:** Integration tests (`56 passed`) rigorously verify f64 formulas and central finite-difference gradients, whereas many inline `src/` unit tests (`114 passed`) are weak or broken.

### Broken / Tautological / Misleading
- [mse.rs](../crates/pmetal-distill/src/losses/mse.rs#L152-L195) (`test_mse_gradient_flow`): Reimplements MSE inline instead of calling `MseLoss::compute`, asserting only positive loss and non-zero norm.
- [jensen_shannon.rs](../crates/pmetal-distill/src/losses/jensen_shannon.rs#L296-L318) (`test_js_cross_vocab_symmetry_hint`): Docstring claims role-swap symmetry, but calls `compute` once and asserts only `is_finite() && >= 0.0`.
- **Magnitude-free inline unit tests** (assert only `> 0.0` / `>= 0.0` / `is_finite()`): `jensen_shannon.rs` (`176, 208, 240, 271, 323`), `kl_divergence.rs` (`200, 249, 269, 302, 328, 387, 413`), `soft_cross_entropy.rs` (`87, 151, 169, 201, 227, 253, 280`), `hidden_state.rs` (`524-561`), `universal_logit.rs` (`190, 206`), `distill.rs` (`608-622`), `reasoning.rs` (`277-306, 327, 390`).
- [sota_loss_dispatch.rs](../crates/pmetal-distill/tests/sota_loss_dispatch.rs#L39-L111): Asserts only `>= -1e-3` and `abs() < 1e-3` on identical inputs; omits `LossType::Taid`.

### Coverage Gaps
- Gradient flow through `HiddenStateLoss::linear_mapping`; disk `LogitCache` roundtrip for `Int8`/`Int4`/`None`; reverse KL cross-vocab f64 parity.

---

## 5. `crates/pmetal-distributed`

**Overall:** `185 passed` unit; `8 passed; 2 ignored` integration. Protocol security, compression, DiLoCo/ZeRO math, and MLX tensor-parallel tests are solid, with minor swallowed errors, conditional skips, and TOCTOU port races.

### Broken / Swallowed / Flaky / Theatrical
- [transport_tests.rs](../crates/pmetal-distributed/src/transport_tests.rs#L161) (`a_peer_that_is_the_wrong_rank_is_refused`): Discards `let _ = client_handshake(stream, &params(2, 1)).await;` without asserting the dialer's refusal error.
- **Conditional no-ops / early returns**: [mlx_dist/backend.rs](../crates/pmetal-distributed/src/mlx_dist/backend.rs#L259-L264), [mlx_dist/group.rs](../crates/pmetal-distributed/src/mlx_dist/group.rs#L88-L100), and [mlx_dist/ops.rs](../crates/pmetal-distributed/src/mlx_dist/ops.rs#L120-L123).
- **TOCTOU localhost port races + sleep polling**: [pipeline_harness_smoke.rs](../crates/pmetal-distributed/tests/pipeline_harness_smoke.rs#L23-L52) (`grab_free_ports` drops probe sockets, forcing a 4-try retry loop on `"address already in use"`), [tests/common/mod.rs](../crates/pmetal-distributed/tests/common/mod.rs#L21-L74) (`free_ports` + `25ms` sleep poll), [ring_throughput.rs](../crates/pmetal-distributed/tests/ring_throughput.rs#L20-L29). Also hardcoded ports `"127.0.0.1:9"` (`ring_integration.rs:212`) and `"127.0.0.1:1"` (`transport_tests.rs:428`).
- [rdma.rs](../crates/pmetal-distributed/src/rdma.rs#L567-L571) (`local_rdma_probe_never_panics`): Zero assertions.
- [pipeline_harness_smoke.rs](../crates/pmetal-distributed/tests/pipeline_harness_smoke.rs#L183-L225): Rank 1 hand-rolls a constant stub `17` instead of exercising `PipelineGenerationLoop::serve_middle_shard` / `serve_last_shard`.
- **Timing tests & stale doc command**: [metrics.rs](../crates/pmetal-distributed/src/metrics.rs#L489-L499) (`sleep(10ms)` -> `assert!(hist.mean() >= 10.0)`), [collective_tests.rs](../crates/pmetal-distributed/src/collective_tests.rs#L173-L175) (`sleep(150ms)`), and [ring_throughput.rs](../crates/pmetal-distributed/tests/ring_throughput.rs#L7) (`#[ignore]` benchmark referencing removed `--test ring_throughput` instead of `--test integration`).

### Coverage Gaps
- `PipelineGenerationLoop::serve_middle_shard` / `serve_last_shard`, `StreamMultiplexer::dispatch`, `AutoDiscoveryBackend::establish_ring`, `DisaggregatedPrefillServer::serve` loop / auth rejection.

---

## 6. `crates/pmetal-trainer`

**Overall:** `317 passed` unit; `50 passed; 3 ignored` integration. Core `training_loop`, optimizer parity, and curriculum/logprob tests are strong, alongside several critical broken/tautological/factory-only tests and major trainer gaps.

### Broken / Stale / Racy
- [training_loop/tests.rs](../crates/pmetal-trainer/src/training_loop/tests.rs#L1492-L1493) (`a_failed_step_stops_the_run_and_names_the_step`):
  ```rust
  assert!(message.contains("step 3") || packing, "{message}");
  assert!(message.contains(expect) || packing, "{message}");
  ```
  `|| packing` unconditionally passes both assertions whenever `use_sequence_packing` is `true`.
- [optimizer/tests.rs](../crates/pmetal-trainer/src/optimizer/tests.rs#L296): Swallows `let _ = pmetal_runtime::check_unobserved_error();` (lines 296, 305).
- **TOCTOU localhost port races**: [distributed_compressed_sync.rs](../crates/pmetal-trainer/tests/distributed_compressed_sync.rs#L21-L27), [distributed_training.rs](../crates/pmetal-trainer/tests/distributed_training.rs#L21-L27), [distributed_smoke.rs](../crates/pmetal-trainer/tests/distributed_smoke.rs#L25-L28) (plus non-ignored `distributed_smoke_worker` at line 161 early-returning when `ENV_RANK` unset).
- **Conditional early returns**: [checkpoint_memory.rs](../crates/pmetal-trainer/tests/checkpoint_memory.rs#L143-L147) (non-`applegpu`), [grpo_real_model.rs](../crates/pmetal-trainer/tests/grpo_real_model.rs#L20-L24) (`#[ignore]` + silent return + finiteness-only checks).
- [ane_reward.rs](../crates/pmetal-trainer/src/ane_reward.rs#L672-L694): `100 * 10ms` sleep-poll loop.

### Naive / Tautological / Theatrical
- [reward_model.rs](../crates/pmetal-trainer/src/reward_model.rs#L393-L421) (`test_format_input_no_template`, `test_format_input_with_template`): Inline string formatting reimplementation; calls nothing in `pmetal-trainer`.
- **Factory-only `*_pretrain.rs` suites (zero forward/backward/pretrain steps)**: [phi_pretrain.rs](../crates/pmetal-trainer/tests/phi_pretrain.rs#L5-L18), [qwen3_moe_pretrain.rs](../crates/pmetal-trainer/tests/qwen3_moe_pretrain.rs#L31-L67), [qwen3_next_pretrain.rs](../crates/pmetal-trainer/tests/qwen3_next_pretrain.rs#L40-L66), and [gpt_oss_pretrain.rs](../crates/pmetal-trainer/tests/gpt_oss_pretrain.rs#L41-L77).
- [training_e2e.rs](../crates/pmetal-trainer/tests/training_e2e.rs): Doc header promises checkpoint save/load tests (absent); non-QLoRA multi-step test does not check loss decrease, weight updates, or `check_unobserved_error()`.
- [ane_training.rs](../crates/pmetal-trainer/src/ane_training.rs#L337-L441): Only checks `step == 0` / `compile_count == 0` without running `AneTrainingLoop::run()`.
- [distributed_bridge.rs](../crates/pmetal-trainer/src/distributed_bridge.rs#L886-L1145): `DiLoCoSync` and `ZeroShardedSync` only tested against no-op `SingleRankBackend` (no multi-rank integration tests).
- `grpo/mod.rs:2875-2919` & `grpo/external_env.rs:316-362`: Do not assert policy weights moved after stepping.
- [determinism.rs](../crates/pmetal-trainer/tests/determinism.rs#L172-L207): Zero-assertion `#[ignore = "timing report"]` inside integration tests; also `determinism.rs:171`, `grpo_real_model.rs:6`, `checkpoint_memory.rs:11`, and `distributed_smoke.rs:7,157` cite removed `--test <name>` target names instead of `--test integration`.

### Coverage Gaps
- `StreamedLoraTrainer` (`SafetensorsDecoderSource`, disk streaming, convergence on real blocks); `RlkdTrainer::run` & `0 < alpha < 1`; `grpo/{loss,job,subprocess,teacher}.rs`; `PreferenceTrainer` checkpoint save/resume; `eval/harness.rs` (`Mmlu`, `Arc*`, `Hellaswag`, `.parquet`, `eval/model.rs`); `pretrain/init.rs`; `callbacks.rs`; `sft.rs`.
