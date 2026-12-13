# Documentation, Examples & Verification Gaps

Remaining completeness opportunities for runnable examples, doctest coverage, and automated doc verification.

---

## 1. Crates Without Runnable `examples/*.rs` Binaries

Currently, only 4 crates ship `crates/<crate>/examples/*.rs`:
- `pmetal` (7 examples, including the newly added `inference_runner.rs` and `orchestrator_train.rs`)
- `pmetal-runtime` (`native_generate.rs`, `native_prefill_bench.rs`, `native_qwen35.rs`)
- `pmetal-speech` (`speak.rs`, `transcribe.rs`, `align.rs`, `voice_similarity.rs`)
- `pmetal-vocoder` (`synth_bench.rs`)

The remaining library crates rely solely on README / rustdoc snippets. High-value runnable `examples/*.rs` candidates (using synthetic arrays or `tempfile::tempdir()` so they run without multi-GB Hub downloads):

| Crate | Suggested Example(s) | Priority |
|-------|----------------------|----------|
| `pmetal-data` | `pack_and_batch.rs` (`SequencePacker::pack_with_stats`, `DataLoader::with_length_grouping`, `state()`/`restore()`); `streaming_shards.rs` | Medium |
| `pmetal-models` | `architecture_resolve.rs` (`ModelArchitecture::resolve_config`, `UnsupportedModel` handling); `generate_sampling.rs` | Medium |
| `pmetal-lora` | `peft_roundtrip.rs` (`LoraConfig` + `peft_config` / `lora_config_from_peft` + `QatConfig`) | Medium |
| `pmetal-trainer` | `training_config_and_eval.rs` (`TrainSpec` -> `TrainingJobConfig`, `ParamGroupOptimizerBuilder`, `GrpoConfig`, `eval::evaluate` with a mock `EvalModel`) | Medium |
| `pmetal-distill` | `distill_losses_and_taid.rs` (`Distiller`, `TaidDistiller`, `LogitCache` `TopK`/`Sampled` round-trip) | Medium |
| `pmetal-merge` | `merge_strategies.rs` (`MergeBuilder` merging synthetic safetensors in `tempdir`) | Medium |
| `pmetal-distributed` | `rdma_and_shard_plan.rs` (`LocalRdmaCapabilities::probe`, `plan_cluster_sharding`, `RingBackend::with_listener`) | Low |
| `pmetal-cache` | `quantized_prefix_cache.rs` (`KVCache` quantized modes + `PrefixCache` hit/rollback) | Low |
| `pmetal-gguf` | `kl_calibrate_and_roundtrip.rs` (`DynamicQuantizer::calibrate_tensor` + `GgufBuilder` / `GgufContent`) | Low |
| `pmetal-hub` | `offline_scan_and_fit.rs` (`estimate_fit`, `local::scan`, `verify_model_dir`) | Low |
| `pmetal-image` | `flux_scheduler_and_lora.rs` (`FlowMatchEulerDiscreteScheduler`, `LoraSpec::parse`) | Low |
| `pmetal-serve` | `embedded_router.rs` (`build_router_for`, `build_decision_router_with`, `startup_adapters`) | Low |
| `pmetal` | `grpo_custom_reward.rs` (`run_grpo_job` with a custom Rust `RewardFunction`) and `embedded_serve.rs` | Medium |

---

## 2. Ignored (`ignore`) Doctests in Crate Source Files

While every crate `README.md` (`ReadmeDoctests` and `DeriveReadmeDoctests`) compiles and passes under `cargo test --doc`, several internal rustdoc snippets remain marked `ignore` and are not compiler-checked:

- `crates/pmetal-runtime/src/` (13 ignored doctests, including `scalar.rs`, `try_ops.rs`, `error.rs`, `compat/nn.rs`, `compat/traits.rs`, `optimizer.rs`, `inline_array/autograd.rs`, `inline_array/factory.rs`, `nn/training.rs`, `qwen3_native/forward.rs`)
- `crates/pmetal-trainer/src/` (6 ignored: `ane_reward.rs`, `callbacks.rs` x3, `embedding_trainer.rs`, `rlkd.rs`)
- `crates/pmetal-distill/src/` (2 ignored: `losses/mod.rs`, `taid.rs`)
- `crates/pmetal-gguf/src/` (2 ignored: `dequant.rs`, `reader.rs`)
- `crates/pmetal-cache/src/kv_cache/mod.rs` (1 ignored)
- `crates/pmetal-distributed/src/namespace.rs` (1 ignored)
- `crates/pmetal-lora/src/dynamic.rs` (1 ignored)
- `crates/pmetal-metal/src/kernels/batched_command_buffer.rs` (1 ignored)
- `crates/pmetal-models/src/common/local_attention.rs` (1 ignored)
- `crates/pmetal-serve/src/sse.rs` (1 ignored)

**Triage action:** Audit `ignore` blocks that only need minimal setup (`no_run` or self-contained synthetic arrays) so API drift in internal module docs is caught at compile time.

---

## 3. Surfaces Not Exercised in This Session

The Rust workspace checks (`cargo fmt`, `cargo doc`, `cargo test --doc`, `cargo clippy --workspace --all-targets`, `cargo clippy -p pmetal --no-default-features --features cli`, and `pmetal-mcp`'s `docs_tool_list` test) all passed after the final edit. The following non-Rust / standalone-workspace suites were **not** executed:

- **Python SDK (`pmetal-py`)**: `just check-python-stub` and `just test-python` (`ruff` + `pytest` + `mypy`/`pyright`/`stubtest`).
- **Desktop GUI (`pmetal-gui`)**: `just check-gui`, `just lint-gui`, and `just test-gui` (`bun run check`, `bun test`, `cargo test --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml`).

---

## 4. Suggested CI / Automation Guardrails

- `pmetal-mcp` already enforces exact parity between `tools/list` and [docs/cli/mcp.md](../docs/cli/mcp.md) via `docs_tool_list`.
- Adding lightweight parity tests for:
  1. `pmetal_models::ModelArchitecture` variants / `model_type` strings vs. [docs/models/supported.md](../docs/models/supported.md), and
  2. `crates/pmetal/src/cli/mod.rs` `Commands` variants vs. `docs/cli/*.md`
  would prevent future drift automatically.
