# Optimize PMetal

Choose a small piece of production code, measure it, then improve it while
keeping its outputs correct. There are **27 offline challenges**. Three run
with Python 3.11+ alone. The other 24 also need the Rust toolchain pinned in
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

## Live Tier-1 Challenges (27 Offline Micro-Benchmarks)

Rust challenges pin `rust-toolchain.toml` (`1.101.0`, Rust edition `2024`) and
compile standalone via `rustc --edition=2024 -O` inside a temporary directory.
Python challenges run pure stdlib under `python3 -I -B`. All 27 challenges use
array-form `evaluate` in `aptllm.json`. Baselines are reference values for
individual probes. Allocation counts can vary with hash seeds and platform.
Use a quiet host and the end-to-end tracks below to measure runtime gains.

### Core, Runtime, Metal & ANE

| Challenge | Crate / Area | Editable File | Metric & Direction | Baseline | Status |
| --- | --- | --- | --- | --- | --- |
| [`host-adamw-step`](./host-adamw-step/README.md) | `pmetal-core` | `crates/pmetal-core/src/adamw.rs` | `criteria`: `max_abs_err` (`min`, w=1), `alloc_bytes` (`min`, w=0, max `0`) | `4.91e-6` / `0` B | Existing |
| [`ane-mil-builder`](./ane-mil-builder/README.md) | `pmetal-metal` | `crates/pmetal-metal/src/ane/mil.rs` | Requested heap bytes (`min`) | `345,343` | Existing |
| [`ane-fp16-preflight`](./ane-fp16-preflight/README.md) | `pmetal-metal` | `crates/pmetal-metal/src/ane/fp16_preflight.rs` | `criteria`: `alloc_bytes` (`min`, w=1, max `0`), `max_rel_err` (`min`, w=0) | `0` B / `6.56e-8` | Existing |
| [`ane-heterogeneous-ctrl`](./ane-heterogeneous-ctrl/README.md) | `pmetal-metal` | `crates/pmetal-metal/src/ane/heterogeneous.rs` | Control-policy trace cost (`min`) | `75,898,920` | New |
| [`ane-backward-scratch`](./ane-backward-scratch/README.md) | `pmetal-metal` | `crates/pmetal-metal/src/ane/scratch.rs` | Scratch buffer bytes (`min`) | `9,998,128` | New |
| [`paged-kv-pool`](./paged-kv-pool/README.md) | `pmetal-cache` | `crates/pmetal-cache/src/paged_kv.rs` | Requested heap bytes (`min`) | `510,880` | Existing |

### Models, Data, Merge & GGUF

| Challenge | Crate / Area | Editable File | Metric & Direction | Baseline | Status |
| --- | --- | --- | --- | --- | --- |
| [`gguf-fp4-codec`](./gguf-fp4-codec/README.md) | `pmetal-gguf` | `crates/pmetal-gguf/src/fp4.rs` | Reachable LLVM IR work units (`min`) | `189` | Existing |
| [`data-pack-plan`](./data-pack-plan/README.md) | `pmetal-data` | `crates/pmetal-data/src/pack_plan.rs` | Requested heap bytes (`min`) | `1,862,924` | New |
| [`data-infer-stream`](./data-infer-stream/README.md) | `pmetal-data` | `crates/pmetal-data/src/infer_stream.rs` | Requested heap bytes (`min`) | `38,929` | New |
| [`pld-suffix-index`](./pld-suffix-index/README.md) | `pmetal-models` | `crates/pmetal-models/src/pld_index.rs` | Requested heap bytes (`min`) | `1,291,160` | New |
| [`moe-markov-predictor`](./moe-markov-predictor/README.md) | `pmetal-models` | `crates/pmetal-models/src/expert_markov.rs` | Requested heap bytes (`min`) | `~5,605,000` | New |
| [`merge-hungarian-align`](./merge-hungarian-align/README.md) | `pmetal-merge` | `crates/pmetal-merge/src/hungarian.rs` | Requested heap bytes (`min`) | `1,273,032` | New |

### Serving, Supervisor, Distributed & Hub

| Challenge | Crate / Area | Editable File | Metric & Direction | Baseline | Status |
| --- | --- | --- | --- | --- | --- |
| [`stream-stop`](./stream-stop/README.md) | `pmetal-serve` | `crates/pmetal-serve/src/stop.rs` | Requested heap bytes (`min`) | `997` (base `4,757`) | Existing |
| [`supervisor-log-stream`](./supervisor-log-stream/README.md) | `pmetal-supervisor` | `crates/pmetal-supervisor/src/log/stream.rs` | Requested heap bytes (`min`) | `520,163` | New |
| [`supervisor-secret-redactor`](./supervisor-secret-redactor/README.md) | `pmetal-supervisor` | `crates/pmetal-supervisor/src/redact.rs` | Requested heap bytes (`min`) | `47,893` | New |
| [`dist-apportion`](./dist-apportion/README.md) | `pmetal-distributed` | `crates/pmetal-distributed/src/apportion.rs` | Requested heap bytes (`min`) | `422,496` | Existing |
| [`dist-layer-assignment`](./dist-layer-assignment/README.md) | `pmetal-distributed` | `crates/pmetal-distributed/src/layer_assignment.rs` | Requested heap bytes (`min`) | `261,184` | New |
| [`dist-zero-layout`](./dist-zero-layout/README.md) | `pmetal-distributed` | `crates/pmetal-distributed/src/zero/layout.rs` | Requested heap bytes (`min`) | `5,957,184` | New |
| [`hub-pickle-arena`](./hub-pickle-arena/README.md) | `pmetal-hub` | `crates/pmetal-hub/src/torch/pickle.rs` | Requested heap bytes (`min`) | `2,750,013` | New |

### Media (Speech, Vocoder & Image)

| Challenge | Crate / Area | Editable File | Metric & Direction | Baseline | Status |
| --- | --- | --- | --- | --- | --- |
| [`qwen3-asr-chunks`](./qwen3-asr-chunks/README.md) | `pmetal-speech` | `crates/pmetal-speech/src/stt/qwen3_asr/chunks.rs` | Requested heap bytes (`min`) | `113,122` | Existing |
| [`qwen3-asr-repetition`](./qwen3-asr-repetition/README.md) | `pmetal-speech` | `crates/pmetal-speech/src/stt/qwen3_asr/repetition.rs` | Requested heap bytes (`min`) | `986,786` (base `19,457,462`) | Existing |
| [`media-flow-schedule`](./media-flow-schedule/README.md) | `pmetal-image` | `crates/pmetal-image/src/flow_schedule.rs` | Requested heap bytes (`min`) | `29,392` | New |
| [`vocoder-mel-filterbank`](./vocoder-mel-filterbank/README.md) | `pmetal-vocoder` | `crates/pmetal-vocoder/src/audio/mel_filterbank.rs` | Requested heap bytes (`min`) | `3,597,888` | New |
| [`vocoder-wav-pcm`](./vocoder-wav-pcm/README.md) | `pmetal-vocoder` | `crates/pmetal-vocoder/src/audio/wav.rs` | Requested heap bytes (`min`) | `152,584` | New |

### Receipt & Qualification Scripts (Pure Python Stdlib)

| Challenge | Crate / Area | Editable File | Metric & Direction | Baseline | Status |
| --- | --- | --- | --- | --- | --- |
| [`retrieval-prompt`](./retrieval-prompt/README.md) | `scripts` | `scripts/inference_sweep.py` | Peak traced bytes (`min`) | `~2,582,465` | New |
| [`perf-receipt-scoring`](./perf-receipt-scoring/README.md) | `scripts` | `scripts/perf_receipt.py` | Peak traced memory bytes (`min`) | `~947,627` | New |
| [`quality-receipt-scoring`](./quality-receipt-scoring/README.md) | `scripts` | `scripts/quality_receipt.py` | Peak traced memory bytes (`min`) | `~347,306` | New |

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

---

## Add a challenge

1. Pick a production function that can run offline. Start from
   [retrieval-prompt](retrieval-prompt/) for Python or
   [supervisor-log-stream](supervisor-log-stream/) for Rust.
2. Point `solution` at the production file. List the checker, probe and every
   fixed input in `inputs`. Keep the Python evaluator isolated with `-I -B`.
3. Check semantics independently, including boundary cases. Count work or
   memory outside the oracle. Print a single JSON score or named metrics with
   explicit limits. Avoid ranking wall time on shared hosts.
4. Document the metric, constraints and owning tests. Update this catalog and
   run `python3 challenges/run.py --all`. If installed, run `aptllm check --all`
   and `aptllm baseline --all` too.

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
