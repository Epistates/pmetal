# Optimize PMetal

Choose a small piece of production code, measure it, then improve it while
keeping its outputs correct. There are **63 offline challenges**. Four run
with Python 3.11+ alone. The other 59 also need the Rust toolchain pinned in
`rust-toolchain.toml` and a host linker. No model downloads, Apple hardware,
GPU, Cargo build, account or AptLLM installation are required. Install the
toolchain before going offline.

## Your first contribution

From a trusted checkout, try the Python prompt challenge.

```sh
python3 challenges/run.py retrieval-prompt
```

The runner prints the editable file, metric and score. Open
[`retrieval_prompt`](../scripts/inference_sweep.py), reduce intermediate
allocations, then run the same command again. A lower peak byte count is better
if the output still matches the reference. Read the
[challenge rules](retrieval-prompt/README.md) before editing.

| If you like working on | Try |
| --- | --- |
| Python and text | [Long-context prompts](retrieval-prompt/README.md) |
| Rust and streaming | [Job output](supervisor-log-stream/README.md) or [stop sequences](stream-stop/README.md) |
| Training algorithms | [Sequence packing](data-pack-plan/README.md) |
| Model inference | [MoE prediction](moe-markov-predictor/README.md) or [paged KV storage](paged-kv-pool/README.md) |
| Numerical work | [AdamW](host-adamw-step/README.md) or [FP4 conversion](gguf-fp4-codec/README.md) |

```sh
python3 challenges/run.py --list
python3 challenges/run.py --search audio
python3 challenges/run.py --python-only
python3 challenges/run.py supervisor-log-stream stream-stop
python3 challenges/run.py --all
```

Include your before and after scores, platform, toolchain versions, and a
short explanation of the change in your pull request. Keep the checker,
fixtures and reference unchanged. Improvements should generalize to new inputs.
Run the owning crate's tests when you have a Mac. If you cannot run those,
describe what you verified locally so maintainers can cover hardware tests.

## Optional paired comparisons with AptLLM

See [`aptllm/aptllm-cli#install`](https://github.com/aptllm/aptllm-cli#install)
for platform notes. This tested example for
**`@aptllm/cli` `v0.6.1`** requires **Node.js 24+**:

```sh
# Use a temporary directory and leave the repository and global npm installation alone.
aptllm_dir=$(mktemp -d) &&
(
  cd "$aptllm_dir" &&
  curl -fsSLO https://github.com/aptllm/aptllm-cli/releases/download/v0.6.1/aptllm-cli-0.6.1.tgz &&
  echo '38e35c1d1700624bfba531287d48cfc7831170bd323359b26d2cb920ea1db475  aptllm-cli-0.6.1.tgz' | shasum -a 256 -c - &&
  tar -xzf aptllm-cli-0.6.1.tgz
) && aptllm() { node "$aptllm_dir/package/bin/aptllm.mjs" "$@"; } &&
aptllm --version
```

The digest comes from the [v0.6.1 checksums](https://github.com/aptllm/aptllm-cli/releases/download/v0.6.1/SHA256SUMS).
Update both the version and digest when upgrading. Linux users can replace
`shasum -a 256 -c -` with `sha256sum -c -`.

---

## Live Tier-1 Challenges (63 Offline Micro-Benchmarks)

Rust challenges pin `rust-toolchain.toml` (`1.101.0`, Rust edition `2024`) and
compile standalone via `rustc --edition=2024 -O` inside a temporary directory.
Python challenges run pure stdlib under `python3 -I -B`. All 63 challenges use
array-form `evaluate` in `aptllm.json`. Baselines are reference values for
individual probes. Allocation counts can vary with hash seeds and platform.
Use a quiet host and the end-to-end tracks below to measure runtime gains.
Challenges marked **Regression guard** sit at or near their structural floor
for the tracked metric; treat them as guards against regressions rather than
targets for further micro-optimization.

### Core, Runtime, Metal & ANE

| Challenge | Crate / Area | Editable File | Metric & Direction | Baseline | Status |
| --- | --- | --- | --- | --- | --- |
| [`host-adamw-step`](./host-adamw-step/README.md) | `pmetal-core` | `crates/pmetal-core/src/adamw.rs` | `criteria`: `ir_work_units` (`min`, w=1), `alloc_bytes` (`min`, w=0, max `0`) | `159` IR / `0` B | Regression guard |
| [`core-lr-scheduler`](./core-lr-scheduler/README.md) | `pmetal-core` | `crates/pmetal-core/src/lr_math.rs` | Reachable LLVM IR work units (`min`) | `143` (base `222`) | Regression guard |
| [`core-safetensors-index`](./core-safetensors-index/README.md) | `pmetal-core` | `crates/pmetal-core/src/safetensors_index.rs` | Requested heap bytes (`min`) | `38,054,018` | Open |
| [`ane-mil-builder`](./ane-mil-builder/README.md) | `pmetal-metal` | `crates/pmetal-metal/src/ane/mil.rs` | Requested heap bytes (`min`) | `45,595` (base `345,343`) | Open |
| [`ane-fp16-preflight`](./ane-fp16-preflight/README.md) | `pmetal-metal` | `crates/pmetal-metal/src/ane/fp16_preflight.rs` | `criteria`: `alloc_bytes` (`min`, w=1, max `0`), `max_rel_err` (`min`, w=0) | `0` B / `6.56e-8` | Regression guard |
| [`ane-heterogeneous-ctrl`](./ane-heterogeneous-ctrl/README.md) | `pmetal-metal` | `crates/pmetal-metal/src/ane/heterogeneous.rs` | Control-policy trace cost (`min`) | `64,367,860` (base `75,898,920`) | Open |
| [`ane-backward-scratch`](./ane-backward-scratch/README.md) | `pmetal-metal` | `crates/pmetal-metal/src/ane/scratch.rs` | Scratch buffer bytes (`min`) | `9,996,880` (base `9,998,128`) | Open |
| [`paged-kv-pool`](./paged-kv-pool/README.md) | `pmetal-cache` | `crates/pmetal-cache/src/paged_kv.rs` | Requested heap bytes (`min`) | `266,696` (base `510,880`) | Open |
| [`cache-radix-prefix`](./cache-radix-prefix/README.md) | `pmetal-cache` | `crates/pmetal-cache/src/radix_index.rs` | `seeds` + `criteria`: `alloc_bytes` (`min`), `live_bytes_leak` (`min`, max `0`) | `1,738,388` B / `0` leak (base `~19,250,448`) | Open |
| [`runtime-turboquant-codebook`](./runtime-turboquant-codebook/README.md) | `pmetal-runtime` | `crates/pmetal-runtime/src/turboquant/codebook.rs` | Requested heap bytes (`min`) | `224` (base `100,951,792`) | Regression guard |

### Models, Data, Merge & GGUF

| Challenge | Crate / Area | Editable File | Metric & Direction | Baseline | Status |
| --- | --- | --- | --- | --- | --- |
| [`gguf-fp4-codec`](./gguf-fp4-codec/README.md) | `pmetal-gguf` | `crates/pmetal-gguf/src/fp4.rs` | Reachable LLVM IR work units (`min`) | `76` (base `189`) | Regression guard |
| [`gguf-kquant-codec`](./gguf-kquant-codec/README.md) | `pmetal-gguf` | `crates/pmetal-gguf/src/k_quant_dequant.rs` | Reachable LLVM IR work units (`min`) | `864` (base `1,851`) | Regression guard |
| [`gguf-kquant-quantize`](./gguf-kquant-quantize/README.md) | `pmetal-gguf` | `crates/pmetal-gguf/src/k_quant_quantize.rs` | `seeds` + `criteria`: `weighted_mse` (`min`), `ir_work_units` (`min`), `alloc_bytes` (`max: 0`) | `0.01572` / `5,931` IR / `0` B | Regression guard |
| [`gguf-iq-dequant`](./gguf-iq-dequant/README.md) | `pmetal-gguf` | `crates/pmetal-gguf/src/iq_dequant.rs` | `criteria`: `ir_work_units` (`min`), `alloc_bytes` (`min`, max `0`) | `1,734` IR / `0` B (base `2,806` IR) | Regression guard |
| [`gguf-dynamic-budget`](./gguf-dynamic-budget/README.md) | `pmetal-gguf` | `crates/pmetal-gguf/src/dynamic_plan.rs` | `seeds` + `criteria`: `alloc_bytes` (`min`), `max_kld_err` (`max: 1e-6`) | `24,160.5` B / `3.04e-15` (base `31,352` B) | Open |
| [`data-pack-plan`](./data-pack-plan/README.md) | `pmetal-data` | `crates/pmetal-data/src/pack_plan.rs` | Requested heap bytes (`min`) | `477,808` (base `1,862,924`) | Open |
| [`data-infer-stream`](./data-infer-stream/README.md) | `pmetal-data` | `crates/pmetal-data/src/infer_stream.rs` | Requested heap bytes (`min`) | `10,240` (base `38,929`) | Open |
| [`data-reasoning-stream`](./data-reasoning-stream/README.md) | `pmetal-data` | `crates/pmetal-data/src/reasoning_state.rs` | `criteria`: `alloc_bytes` (`min`), `ir_work_units` (`min`) | `0` B / `484` IR (base `78,064` B / `903` IR) | Regression guard |
| [`data-pillow-resample`](./data-pillow-resample/README.md) | `pmetal-data` | `crates/pmetal-data/src/pillow_kernel.rs` | `criteria`: `ir_work_units` (`min`), `alloc_bytes` (`min`) | `1,667` IR / `773,768` B (base `1,731` IR / `796,008` B) | Open |
| [`pld-suffix-index`](./pld-suffix-index/README.md) | `pmetal-models` | `crates/pmetal-models/src/pld_index.rs` | Requested heap bytes (`min`) | `83,840` (base `1,291,160`) | Open |
| [`moe-markov-predictor`](./moe-markov-predictor/README.md) | `pmetal-models` | `crates/pmetal-models/src/expert_markov.rs` | Requested heap bytes (`min`) | `94,840` (base `~5,605,000`) | Open |
| [`models-cache-policy`](./models-cache-policy/README.md) | `pmetal-models` | `crates/pmetal-models/src/cache_budget.rs` | `criteria`: `ir_work_units` (`min`), `alloc_bytes` (`max: 0`) | `436` IR / `0` B (base `971` IR) | Regression guard |
| [`models-gguf-key-map`](./models-gguf-key-map/README.md) | `pmetal-models` | `crates/pmetal-models/src/gguf_key_map.rs` | Requested heap bytes (`min`) | `3,011,789` (base `6,323,484`) | Open |
| [`models-ollama-modelfile`](./models-ollama-modelfile/README.md) | `pmetal-models` | `crates/pmetal-models/src/ollama.rs` | Requested heap bytes (`min`) | `2,711,672` (base `14,327,796`) | Open |
| [`merge-hungarian-align`](./merge-hungarian-align/README.md) | `pmetal-merge` | `crates/pmetal-merge/src/hungarian.rs` | Requested heap bytes (`min`) | `33,696` (base `1,273,032`) | Open |
| [`lora-target-match`](./lora-target-match/README.md) | `pmetal-lora` | `crates/pmetal-lora/src/target_match.rs` | Requested heap bytes (`min`) | `122,242` (base `680,237`) | Open |
| [`trainer-eval-gsm8k`](./trainer-eval-gsm8k/README.md) | `pmetal-trainer` | `crates/pmetal-trainer/src/eval/gsm8k_parse.rs` | Requested heap bytes (`min`) | `2,339` (base `363,213`) | Open |
| [`trainer-continual-gates`](./trainer-continual-gates/README.md) | `pmetal-trainer` | `crates/pmetal-trainer/src/continual_guard/gates_math.rs` | Requested heap bytes (`min`) | `2,152` (base `3,600`) | Open |
| [`trainer-adaptive-lr`](./trainer-adaptive-lr/README.md) | `pmetal-trainer` | `crates/pmetal-trainer/src/adaptive_lr_core.rs` | `seeds` + `criteria`: `trace_regret` (`min`), `false_rollbacks` (`max: 0`), `alloc_bytes` (`max: 0`) | `2.19` / `0` / `0` B (base `2.4276`) | Regression guard |
| [`distill-logit-codec`](./distill-logit-codec/README.md) | `pmetal-distill` | `crates/pmetal-distill/src/codec.rs` | Requested heap bytes (`min`) | `54,632` (base `76,928`) | Open |

### Serving, Supervisor, Distributed & Hub

| Challenge | Crate / Area | Editable File | Metric & Direction | Baseline | Status |
| --- | --- | --- | --- | --- | --- |
| [`stream-stop`](./stream-stop/README.md) | `pmetal-serve` | `crates/pmetal-serve/src/stop.rs` | Requested heap bytes (`min`) | `507` (base `4,757`) | Regression guard |
| [`serve-batch-plan`](./serve-batch-plan/README.md) | `pmetal-serve` | `crates/pmetal-serve/src/batch_plan.rs` | Requested heap bytes (`min`) | `402,680` (base `745,960`) | Open |
| [`serve-tool-stream`](./serve-tool-stream/README.md) | `pmetal-serve` | `crates/pmetal-serve/src/tool_stream.rs` | Requested heap bytes (`min`) | `59,728` (base `1,041,146`) | Open |
| [`serve-recall-store`](./serve-recall-store/README.md) | `pmetal-serve` | `crates/pmetal-serve/src/recall/index.rs` | `seeds` + `criteria`: `alloc_bytes` (`min`), `serialized_bytes` (`min`), `accepted_drafts` (`min: 350`) | `821,964` B / `184,757` B / `427.5` (base `3,887,250` B) | Open |
| [`supervisor-log-stream`](./supervisor-log-stream/README.md) | `pmetal-supervisor` | `crates/pmetal-supervisor/src/log/stream.rs` | Requested heap bytes (`min`) | `195,898` (base `520,163`) | Open |
| [`supervisor-secret-redactor`](./supervisor-secret-redactor/README.md) | `pmetal-supervisor` | `crates/pmetal-supervisor/src/redact.rs` | Requested heap bytes (`min`) | `43,998` (base `47,893`) | Open |
| [`dist-apportion`](./dist-apportion/README.md) | `pmetal-distributed` | `crates/pmetal-distributed/src/apportion.rs` | Requested heap bytes (`min`) | `105,624` (base `422,496`) | Open |
| [`dist-layer-assignment`](./dist-layer-assignment/README.md) | `pmetal-distributed` | `crates/pmetal-distributed/src/layer_assignment.rs` | Requested heap bytes (`min`) | `2,880` (base `261,184`) | Open |
| [`dist-zero-layout`](./dist-zero-layout/README.md) | `pmetal-distributed` | `crates/pmetal-distributed/src/zero/layout.rs` | Requested heap bytes (`min`) | `5,701,184` (base `5,957,184`) | Open |
| [`dist-grad-compress`](./dist-grad-compress/README.md) | `pmetal-distributed` | `crates/pmetal-distributed/src/compress_codec.rs` | Requested heap bytes (`min`) | `221,616` (base `692,088`) | Open |
| [`dist-mcdma-scheduler`](./dist-mcdma-scheduler/README.md) | `pmetal-distributed` | `crates/pmetal-distributed/src/mcdma/stripe_plan.rs` | `seeds` + `criteria`: `simulated_makespan_us` (`min`), `alloc_bytes` (`min`) | `15,948.5` µs / `412,264` B (base `25,896.8` µs / `417,272` B) | Open |
| [`hub-pickle-arena`](./hub-pickle-arena/README.md) | `pmetal-core` | `crates/pmetal-core/src/torch/pickle.rs` | Requested heap bytes (`min`) | `318,285` (base `2,750,013`) | Open |
| [`hub-select-plan`](./hub-select-plan/README.md) | `pmetal-hub` | `crates/pmetal-hub/src/select_plan.rs` | Requested heap bytes (`min`) | `257,963` (base `2,095,362`) | Open |
| [`mcp-path-policy`](./mcp-path-policy/README.md) | `pmetal-mcp` | `crates/pmetal-mcp/src/path_check.rs` | Requested heap bytes (`min`) | `325,656` (base `1,477,400`) | Open |
| [`gui-protected-paths`](./gui-protected-paths/README.md) | `pmetal-gui` | `crates/pmetal-gui/src-tauri/src/path_guard.rs` | Requested heap bytes (`min`) | `25,056` (base `6,284,896`) | Open |
| [`tui-log-wrap`](./tui-log-wrap/README.md) | `pmetal` | `crates/pmetal/src/tui/widgets/log_wrap.rs` | Requested heap bytes (`min`) | `3,017,724` (base `3,892,048`) | Open |
| [`cli-sentencepiece-proto`](./cli-sentencepiece-proto/README.md) | `pmetal` | `crates/pmetal/src/commands/gguf_export/sentencepiece.rs` | Requested heap bytes (`min`) | `1,728,485` (base `36,036,091`) | Open |
| [`cli-workload-analysis`](./cli-workload-analysis/README.md) | `pmetal` | `crates/pmetal/src/commands/bench/workload_math.rs` | Requested heap bytes (`min`) | `17,912` (base `17,079,528`) | Open |

### Media (Speech, Vocoder & Image)

| Challenge | Crate / Area | Editable File | Metric & Direction | Baseline | Status |
| --- | --- | --- | --- | --- | --- |
| [`qwen3-asr-chunks`](./qwen3-asr-chunks/README.md) | `pmetal-speech` | `crates/pmetal-speech/src/stt/qwen3_asr/chunks.rs` | Requested heap bytes (`min`) | `5,396` (base `113,122`) | Open |
| [`qwen3-asr-repetition`](./qwen3-asr-repetition/README.md) | `pmetal-speech` | `crates/pmetal-speech/src/stt/qwen3_asr/repetition.rs` | Requested heap bytes (`min`) | `9,825` (base `19,457,462`) | Open |
| [`speech-word-split`](./speech-word-split/README.md) | `pmetal-speech` | `crates/pmetal-speech/src/stt/qwen3_asr/word_split.rs` | Requested heap bytes (`min`) | `71,465` (base `170,796`) | Open |
| [`media-flow-schedule`](./media-flow-schedule/README.md) | `pmetal-image` | `crates/pmetal-image/src/flow_schedule.rs` | Requested heap bytes (`min`) | `29,392` | Open |
| [`image-bicubic-tiling`](./image-bicubic-tiling/README.md) | `pmetal-image` | `crates/pmetal-image/src/tiling_math.rs` | `criteria`: `ir_work_units` (`min`), `alloc_bytes` (`min`) | `2,156` IR / `126,496` B (base `2,523` IR / `127,176` B) | Open |
| [`vocoder-mel-filterbank`](./vocoder-mel-filterbank/README.md) | `pmetal-vocoder` | `crates/pmetal-vocoder/src/audio/mel_filterbank.rs` | Requested heap bytes (`min`) | `3,587,488` (base `3,597,888`) | Open |
| [`vocoder-wav-pcm`](./vocoder-wav-pcm/README.md) | `pmetal-vocoder` | `crates/pmetal-vocoder/src/audio/wav.rs` | Requested heap bytes (`min`) | `152,576` (base `152,584`) | Regression guard |
| [`vocoder-sinc-resample`](./vocoder-sinc-resample/README.md) | `pmetal-vocoder` | `crates/pmetal-vocoder/src/audio/resample_kernel.rs` | `criteria`: `alloc_bytes` (`min`), `ir_work_units` (`min`) | `11,900,580` B / `352` IR (base `461` IR) | Open |
| [`vocoder-cqt-basis`](./vocoder-cqt-basis/README.md) | `pmetal-vocoder` | `crates/pmetal-vocoder/src/audio/cqt_basis.rs` | Requested heap bytes (`min`) | `42,531,648` (base `87,556,384`) | Open |
| [`music-window-plan`](./music-window-plan/README.md) | `pmetal-music` | `crates/pmetal-music/src/window_plan.rs` | Requested heap bytes (`min`) | `0` | Regression guard |
| [`video-unipc-schedule`](./video-unipc-schedule/README.md) | `pmetal-video` | `crates/pmetal-video/src/unipc_schedule.rs` | Requested heap bytes (`min`) | `205,216` (base `649,632`) | Open |

### Receipt & Qualification Scripts (Pure Python Stdlib)

| Challenge | Crate / Area | Editable File | Metric & Direction | Baseline | Status |
| --- | --- | --- | --- | --- | --- |
| [`retrieval-prompt`](./retrieval-prompt/README.md) | `scripts` | `scripts/inference_sweep.py` | Peak traced bytes (`min`) | `~414,283` (base `~2,582,465`) | Open |
| [`perf-receipt-scoring`](./perf-receipt-scoring/README.md) | `scripts` | `scripts/perf_receipt.py` | Peak traced memory bytes (`min`) | `~944,801` (base `~947,627`) | Open |
| [`quality-receipt-scoring`](./quality-receipt-scoring/README.md) | `scripts` | `scripts/quality_receipt.py` | Peak traced memory bytes (`min`) | `~92,154` (base `~347,306`) | Open |
| [`py-stub-gen`](./py-stub-gen/README.md) | `pmetal-py` | `crates/pmetal-py/stub.py` | Peak traced bytes (`min`) | `~11,099` (base `~25,196`) | Open |

> Every challenge directory holds its tracked `aptllm.json`, `check.py`,
> `README.md`, and (for Rust challenges) `probe.rs` (plus any local stub listed
> in `inputs`). See each challenge's `README.md` for its exact oracle rules and
> optimization ideas. The `stream-stop` reference comparison above was measured
> on arm64 macOS with Rust 1.101.0 (base `4cd86040`).

---

## Autoresearch Workflow (Humans & AI Coding Agents)

### Standalone Check (No CLI Needed)

Run any challenge directly from the repo root:

```sh
python3 -I -B challenges/stream-stop/check.py
```

### AptLLM Loop

```sh
# 1. Discover and validate all challenges
aptllm list
aptllm check --all
aptllm baseline --all

# 2. Inspect one challenge's exact contract, editable file, and oracle rules
aptllm --challenge stream-stop guide

# 3. Preview and run a paired comparison against HEAD after editing ONLY the solution file
aptllm --challenge stream-stop compare --base HEAD --dry-run
aptllm --challenge stream-stop compare --base HEAD --repeat 3 --progress
```

### Contributor Hygiene

- Keep each challenge's `aptllm.json`, `check.py`, `probe.rs`, and any listed
  `inputs` **tracked** in Git and unchanged during optimization PRs (modifying
  `inputs` rotates the benchmark fingerprint).
- Keep local `.aptllm/` run caches/results **untracked** — ignore `.aptllm/` in
  your `.git/info/exclude` or check `git status` before committing.
- After optimizing a file, run the owning crate's unit tests (e.g.,
  `cargo test --locked --profile ci -p <crate> --lib -- --test-threads=1`) to
  confirm production callers still pass and use the optimized entry point.
- Keep commits scoped strictly to the target `solution` file; never add AptLLM
  dependencies to any PMetal manifest.

### Production Quality Rules

Single-metric wins are only accepted when the code stays worthy of production:

- **Shipping code path only:** Optimize the live function called by production
  code — never leave dead single-threaded wrappers or diverge from `rayon`/async
  callers just to hit a probe entry point.
- **No static IR gaming:** Do not add `#[inline(never)]` or artificial
  outlining solely to lower static reachable LLVM IR instruction counts.
- **No oversized static LUTs:** Avoid static lookup tables larger than 4 KiB
  (e.g., 128–256 KiB `f16` tables); prefer compact bit-math or cache-friendly
  tables that do not bloat binary size and L1/L2 cache pressure.
- **No complexity or maintainability regressions:** Do not trade CPU time or
  security/maintainability to shave heap bytes (e.g., replacing `serde_json`,
  `cargo metadata`, or `slice::sort_by` with hand-rolled parsers or
  super-linear custom sorts, or adding probabilistic filters that multiply CPU
  work).
- **Zero external tooling dependencies:** Keep zero AptLLM dependencies in any
  PMetal manifest or source file.

---

## Add a challenge

1. Pick a production function that can run offline. Start from
   [retrieval-prompt](retrieval-prompt/) for Python or
   [supervisor-log-stream](supervisor-log-stream/) for Rust.
2. Point `solution` at the production file. List the checker, probe and every
   fixed input in `inputs`. Keep the Python evaluator isolated with `-I -B`.
3. Write strong validation tests covering semantics, boundary cases, and
   production caller parity, plus negative/mutation checks proving the checker
   rejects semantic regressions and proxy-gaming tricks (e.g., CPU or asymptotic
   blowup, oversized static LUTs, or outlining). Count work or memory outside
   the oracle. Print a single JSON score or named metrics with explicit limits.
   Avoid ranking wall time on shared hosts.
4. Document the metric, constraints and owning tests. Update this catalog and
   run `python3 challenges/run.py --all` plus the owning crate's tests (and
   `scripts/test_challenge_runner.py` to verify Python-only hermeticity). If
   installed, run `aptllm check --all` and `aptllm baseline --all` too.

## Local Tier-2 & Tier-3 Tracks

Beyond these standalone Tier-1 micro-benchmarks, PMetal defines two heavier
local tracks that are kept out of single-file offline CI discovery:

- **Tier-2 (multi-file / crate-scoped algorithmic tracks)**: Cargo-backed
  multi-file harnesses covering runtime residency/KV accounting, speculative
  decoding rollback, GGUF quantization/imatrix guards, sequence packing,
  continuous batching, distributed wire/replay recovery, hub atomic caching,
  and media STFT/alignment pipelines.
- **Tier-3 (Apple Silicon quiet-host end-to-end tracks)**: Hardware-gated
  Metal/MLX/ANE throughput, TTFT/ITL, unified memory, and quality-floor
  evaluations scored with `scripts/perf_receipt.py` (`pmetal.perf_receipt.v3`,
  ABBA blocks with ≥ 26 trials and macOS `host_ready()` quiet-host gates) and
  `scripts/quality_receipt.py` (`pmetal.quality_receipt.v1`).

> Keep multi-file object-form `evaluate` profiles off connected default
> branches until hosted discovery supports execution profiles. Shared CI
> runners gate **correctness only** — never rank timings from shared or noisy
> machines.

---

## Security Note

**AptLLM evaluators are NOT a sandbox.** Both `check.py` and `aptllm` execute
code with your local user permissions and environment.

- Run **trusted code only**; review diffs and `aptllm.json` / `check.py` /
  `probe.rs` before running `aptllm compare`.
- Never execute untrusted pull-request code on a machine holding credentials,
  signing keys, or OIDC tokens.
- Keep PR CI jobs **read-only** (`permissions: contents: read`) with no secrets
  or platform-reporting tokens exposed to the evaluation step.
