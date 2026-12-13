# Code Gaps, Unwired Features & Explicit Limitations

Items observed in `crates/` where functionality is library-only (not exposed on CLI/specs/UI), partially supported across architectures, or explicitly refused at runtime.

---

## 1. Library-Only Features Not Wired to CLI / Job Specs

| Area | Implemented in Library | Missing Surface / Gap | Priority |
|------|------------------------|-----------------------|----------|
| **MXFP4 QLoRA** | `QLoraScheme::Mxfp4` ([pmetal-lora/src/qlora.rs](../crates/pmetal-lora/src/qlora.rs#L53-L54)) and `QuantizationScheme::Mxfp4` ([pmetal-trainer/src/orchestrator.rs](../crates/pmetal-trainer/src/orchestrator.rs#L67)) | Not in `TrainSpec::quantization` `enum_options` ([train.rs](../crates/pmetal-core/src/jobs/train.rs#L438)) or CLI `QuantizationMethod` ([cli/train.rs](../crates/pmetal/src/cli/train.rs#L361-L371)) | Medium |
| **Streamed LoRA Trainer** | `StreamedLoraTrainer` ([pmetal-trainer/src/streamed_lora.rs](../crates/pmetal-trainer/src/streamed_lora.rs)) with boundary checkpoints & exact VJP | No `TrainSpec` field or `pmetal train --stream-layers` CLI flag | Medium |
| **Breadcrumbs TIES Consensus** | `BreadcrumbsMerge::with_ties_consensus()` ([pmetal-merge/src/methods/breadcrumbs.rs](../crates/pmetal-merge/src/methods/breadcrumbs.rs#L42-L52)) | Not a `MergeMethodConfig` variant ([pmetal-merge/src/config.rs](../crates/pmetal-merge/src/config.rs#L324-L404)) and not reachable via CLI/YAML | Low |
| **Fisher & RegMean Merging** | `MergeMethodConfig::Fisher`, `MergeMethodConfig::RegMean` ([pmetal-merge/src/config.rs](../crates/pmetal-merge/src/config.rs#L392-L403)) | Deliberately omitted from `pmetal merge --method` (available via `--config` YAML or Rust SDK) | Low |
| **Diagnostic Bridge Toggle** | `inline_array/diagnostics.rs` ([diagnostics.rs](../crates/pmetal-runtime/src/inline_array/diagnostics.rs#L420)) | Diagnostic toggle retained for A/B perf experiments, not wired into CLI | Low |

---

## 2. Explicit Runtime & Serving Limitations

### Serving (`pmetal-serve`)
- **Multi-LoRA hot-swapping** ([crates/pmetal-serve/src/adapters.rs](../crates/pmetal-serve/src/adapters.rs#L614-L633)):
  - DoRA magnitude tensors (`lora_magnitude_vector` / `.magnitude`) are refused on dynamic `/v1/adapters` load; users must fuse offline via `pmetal fuse`.
  - 3D batched MoE-expert LoRA tensors are refused on dynamic `/v1/adapters` load; users must fuse offline.
- **Disaggregated prefill/decode** ([crates/pmetal-serve/src/engine/mod.rs](../crates/pmetal-serve/src/engine/mod.rs#L3352-L3381)):
  - Incremental non-zero `start_pos` disaggregated prefill is refused (`unsupported`).
  - Hybrid recurrent / Mamba / Gated DeltaNet state serialization is not yet implemented for disaggregated KV prefill.
- **Unimplemented OpenAI / Anthropic / Responses API fields** (explicitly refused with `400` rather than silently ignored):
  - `/v1/chat/completions` & `/v1/completions` ([routes.rs](../crates/pmetal-serve/src/routes.rs#L689), [routes.rs](../crates/pmetal-serve/src/routes.rs#L1333-L1343)): `prediction`, `insert` mode, ranking `n`/candidates.
  - `/v1/responses` ([responses.rs](../crates/pmetal-serve/src/responses.rs#L110-L113), [responses.rs](../crates/pmetal-serve/src/responses.rs#L271)): stored `prompt`, context compaction, non-`function` tool types.
  - `/v1/messages` ([anthropic.rs](../crates/pmetal-serve/src/anthropic.rs#L205-L206), [anthropic.rs](../crates/pmetal-serve/src/anthropic.rs#L535)): `mcp_servers`, `container`, server tools.

### Models, Vision, Native Engines & ANE (`pmetal-models`, `pmetal-runtime`, `pmetal-metal`, `pmetal`)
- **Native engine TurboQuant & rollback gaps**:
  - TurboQuant native KV cache is not supported across all native engines ([crates/pmetal/src/native_inference.rs](../crates/pmetal/src/native_inference.rs#L661), [native_inference.rs](../crates/pmetal/src/native_inference.rs#L1109)).
  - `qwen3_native` rollback does not yet preserve tree-attention context ([crates/pmetal-runtime/src/qwen3_native/forward.rs](../crates/pmetal-runtime/src/qwen3_native/forward.rs#L375)).
- **Dispatcher / architecture partial methods** ([crates/pmetal-models/src/dispatcher/mod.rs](../crates/pmetal-models/src/dispatcher/mod.rs#L1843), [mod.rs](../crates/pmetal-models/src/dispatcher/mod.rs#L2046), [mod.rs](../crates/pmetal-models/src/dispatcher/mod.rs#L2590)):
  - `forward_with_positions`, `forward_hidden_with_positions`, and `forward_batched` are only implemented for specific subsets of `ModelArchitecture` (`BERT`, `DiffusionGemma`, `Qwen4Exp`, hybrids, etc. return explicit errors).
  - `DFlashTarget` `forward_with_capture` is only wired for supported target architectures ([dflash_decoder.rs](../crates/pmetal-models/src/dflash_decoder.rs#L1340-L1345)).
  - Architecture-specific refusals: `Qwen3_5Vision` DeepStack (`qwen3_5_vision.rs:164`), `Bert` sinusoidal position embeddings (`bert.rs:191,200`), `ModernBert` non-default RoPE (`modernbert.rs:217`), `Granite` scaled RoPE / partial rotary (`granite.rs:352,363`), and `pooling::mean_sqrt_len_tokens` (`pooling.rs:98,122`).
- **Refused model families** ([crates/pmetal-core/src/model_type.rs](../crates/pmetal-core/src/model_type.rs#L118-L537)): `qwen3_vl*`, `qwen2_vl`, `qwen2_5_vl`, `qwen3_omni_moe`, `qwen2_moe`, `mixtral`, `deepseek_v32` / `index_topk`, `deepseek_v4*`, `glm4*`, `glm5_next`, `kimi_*`, `minimax_*`, `gemma3n`, `paligemma`, `embedding_gemma2`, `mistral3`, `ministral3`, `mistral4`, `pixtral`, `llava`, `granite_swa`, `granite_switch`, `nemotron_h_omni`, etc.
- **ANE checkpoint engine** ([crates/pmetal-metal/src/ane/checkpoint.rs](../crates/pmetal-metal/src/ane/checkpoint.rs#L201-L264)): Plain RoPE and full-attention layers only; sliding-window attention and hybrid linear-attention layers are refused.
- **LoRA & Merging constraints**:
  - LoRA bias terms (`bias != "none"`) are refused ([crates/pmetal-core/src/validation.rs](../crates/pmetal-core/src/validation.rs#L239)).
  - PEFT adapters with per-module ranks or `modules_to_save` are refused ([crates/pmetal-lora/README.md](../crates/pmetal-lora/README.md#L135-L136)).
  - `pmetal-merge` `vocab_mismatch: union` is not implemented ([crates/pmetal-merge/src/merge.rs](../crates/pmetal-merge/src/merge.rs#L308)).

---

## 3. Distribution, Packaging & UI Gaps

- **Spec vs. runtime mismatch on `pack-experts`**: `PackExpertsSpec::bits` ([crates/pmetal-core/src/jobs/pack_experts.rs](../crates/pmetal-core/src/jobs/pack_experts.rs#L31-L39)) validates `min = 2, max = 8`, whereas CLI / runtime execution only accepts `2` or `4` ([docs/cli/pack-experts.md](../docs/cli/pack-experts.md#L19)). Consider constraining `PackExpertsSpec::bits` to `enum_options` / `2` or `4`.
- **TUI live LR control (`L`)**: `L` is only bound on `Training`, `Distill`, `GRPO`, and `RLKD` tabs ([crates/pmetal/src/tui/keys.rs](../crates/pmetal/src/tui/keys.rs#L137), [input.rs](../crates/pmetal/src/tui/app/input.rs#L459-L462)), not on `Preference`, `Pretrain`, `EmbedTrain`, `TrainMTP`, `TrainDraft`, `Diffusion`, `TrainTTS`, or `TrainASR`.
- **Desktop GUI auto-updater (`pmetal-gui`)**: Disabled by design until signing keys (`tauri-plugin-updater`, `pubkey`, HTTPS endpoints) are provisioned ([crates/pmetal-gui/README.md](../crates/pmetal-gui/README.md#L142-L149)).
- **Python PyPI release (`pmetal-py`)**: Wheel is built locally via `just build-wheel` / `maturin` and not yet published to PyPI ([crates/pmetal-py/README.md](../crates/pmetal-py/README.md#L15)).
- **Hardware validation open items** ([docs/hardware-support.md](../docs/hardware-support.md#L53-L56)):
  - Validate the local UltraFusion pipeline planner on physical Ultra hardware.
  - Check in `bench-corpus` reports across additional Apple Silicon generations.
