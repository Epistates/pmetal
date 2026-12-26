# PMetal Community Benchmarks

PMetal publishes **only verified, receipt-backed** performance and quality numbers. Rows without a verified community receipt are explicitly marked *Awaiting community receipt* — never estimated or extrapolated.

Every submission pairs behavioral conformance (see [`conformance-ledger.md`](conformance-ledger.md)) with tamper-evident SHA-256 receipts produced by:

- [`scripts/perf_receipt.py`](../scripts/perf_receipt.py) (`pmetal.perf_receipt.v3`) — interleaved **ABBA** timing, median/IQR, speedup ratio, and `token_sha256` output parity.
- [`scripts/quality_receipt.py`](../scripts/quality_receipt.py) (`pmetal.quality_receipt.v1`) — KL divergence, top-1 argmax agreement, tool-call logit margin, and long-context needle recall.

Core development currently tests on **M1 (8 GB)** and **M4 (128 GB)**. Community submissions across M1–M5+ hardware (and sponsorship/loans for M5+ verification hardware) are warmly welcome — open a [Benchmark Receipt issue](../.github/ISSUE_TEMPLATE/benchmark-receipt.yml).

---

## Standardized ABBA Methodology

Single-pass benchmarks on Apple Silicon are noisy due to thermal throttling, unified-memory paging, and macOS background daemons. All PMetal receipts use an interleaved **ABBA** schedule (`A, B, B, A` repeated for `--pairs N`):

1. **Warm up** both baseline (`A`) and candidate (`B`) with one recorded run excluded from timing statistics so Metal shaders, `mlx.metallib`, and disk page caches are warm.
2. **Interleave** runs in `A, B, B, A` order (required `--pairs 6` or higher for published comparisons).
3. **Report robust statistics**: median and interquartile range (`iqr_ms`), not best-of-N or raw mean.
4. **Verify output parity**: compare `token_sha256` across baseline and candidate under greedy decoding (`--temperature 0`). A faster run that changes output tokens fails `token_sha256_parity` and is marked `passed: false`.
5. **Seal with SHA-256**: `receipt_sha256` covers the canonical JSON payload (`sort_keys=True, separators=(",", ":")`). Any post-hoc edit invalidates `--verify`.

### What a receipt proves

Performance commands must each write one JSON trace to stdout. The collector enables
`PMETAL_RECEIPT_TRACE=1` for child processes. **Use only public benchmark prompts.**
Prompt and output IDs are reversible. Receipts also contain the model path and system
metadata. Use a shareable path before collecting and review the file before posting.

The comparison measures process wall time including interpreter startup, loading,
tokenization and generation. It cannot establish a sustained decode throughput win.
Every run must use the same local snapshot, prompt IDs, greedy settings and termination
reason. The per-side build and output IDs must remain stable across warm-ups and trials.
Digest verification accepts old receipts. Publication additionally requires v3
`--qualify`, which recomputes the result from at least six complete blocks, requires
identical generated IDs and enforces a speedup threshold of at least 1.0.
Both the pooled speedup and the lower endpoint of the paired interval must meet the threshold.
Each block yields a ratio of summed baseline time to summed candidate time. The collector
uses a two-sided binomial sign interval for the median ratio with at least 95% coverage
under independent blocks with a common median. Six blocks is the minimum for finite
bounds. Correlated thermal drift can invalidate that assumption. Separate phase ratios
are diagnostic only. Zero-duration phases have no ratio.

On macOS, the collector checks load before every launch, including warm-ups.
It waits 1.25 seconds per sample for up to five samples. The final sample
must show at most 250% aggregate CPU, at most 30% GPU and normal memory
pressure. Missing or incomplete readings and unresolved contention prevent
qualification. The collector keeps all trials for diagnosis. These snapshots
cannot detect every interruption during execution.

Qualification requires `--snapshot`. The collector hashes top-level checkpoint,
tokenizer and configuration files before and after the run outside timed regions.
Use a dedicated snapshot directory. Manual timing imports cannot qualify. A digest can be recomputed by anyone. Reviewers
must reproduce the run and verify the checkpoint revision and software provenance.
Quality qualification requires a separate JSONL file containing aligned full-vocabulary
logits and exact retrieval results. Each line needs a unique case ID. Provide
reference and candidate values in identical tokenizer order at the same teacher-forced
position. The tool margin compares the target logit to the strongest other candidate.
The evaluator uses forward KL, exact argmax agreement and exact string retrieval.
A minimal format example follows. Real submissions need representative workloads,
pinned dataset splits and tokenizer revisions. Share only redistributable evidence.

```jsonl
{"id":"call-1","kind":"logits","reference":[0,2],"candidate":[0,2],"tool_token":1}
{"id":"depth-50","kind":"needle","expected":"42","actual":"42"}
```

The file digest and case counts are sealed into the receipt. Replaying with
`--qualify` enforces the standard thresholds. Imported summaries are for exploration.

### Local interoperability and prefill checks

Run the export check with a local PMetal binary, `uv`, `curl` and a version
of `llama-server` that supports Unix sockets. It trains three steps on synthetic
data. The test checks the active and merged PEFT logits, then compares Q8_0
GGUF tokenization and four greedy IDs against the unquantized base model.

```sh
uv run scripts/check_exports.py --pmetal target/ci/pmetal
```

Run the Qwen3.5-0.8B-4bit prefill matrix from a Python environment containing
MLX-LM. The optional `--stage-in` directory must exist. It holds a temporary
copy with symlinks resolved. Use a dedicated snapshot and keep the output
directory outside it. A successful check requires wall-time qualification at
each length. Inspect the separate TTFT intervals for prefill regressions.
The fixed prompt asks for one word and does not measure sustained decode.

```sh
python3 scripts/check_qwen_prefill.py --model "$MODEL" --pmetal target/sweep/pmetal \
  --stage-in "$SSD" --out results --lengths 4096 512 16384
python3 scripts/perf_receipt.py --qualify results/qwen35-prefill-4096.json.gz
```

To compare two PMetal builds, add `--baseline-pmetal /path/to/previous/pmetal`
and choose a separate output directory. The script fingerprints PMetal binaries
before and after each length. Both commands inherit the same runtime switches.
The hashes identify the executables only. Record dynamic library versions
and the source revisions separately.

### Running the Receipt Generators

The example assumes MLX-LM is installed in the active Python environment and
`MODEL` points to an immutable local Qwen3.5-0.8B-4bit snapshot. This checkpoint
needs an extra end token in MLX-LM. Check both tokenizers for other models.

```bash
# Self-test both scripts (stdlib-only, no GPU required)
python3 scripts/perf_receipt.py --self-test
python3 scripts/quality_receipt.py --self-test

# Generate an ABBA performance receipt
export MODEL
python3 scripts/perf_receipt.py \
  --snapshot "$MODEL" \
  --name pmetal_vs_baseline \
  --pairs 6 \
  --cmd-a 'python3 scripts/mlx_lm_trace.py --model "$MODEL" --prompt Hello --max-tokens 8 --extra-stop-id 248044' \
  --cmd-b 'pmetal infer --model "$MODEL" --prompt Hello --max-tokens 8 --json --no-thinking --temperature 0 --top-k 0 --top-p 1 --min-p 0 --repetition-penalty 1 --frequency-penalty 0 --presence-penalty 0' \
  --out perf_receipt.json

# Generate a quality receipt from raw evidence
python3 scripts/quality_receipt.py --name model_eval --model-id "$MODEL" \
  --quant-mode q4 --evidence cases.jsonl --out quality_receipt.json
python3 scripts/quality_receipt.py --qualify quality_receipt.json --evidence cases.jsonl

# Verify digests before opening an issue
python3 scripts/perf_receipt.py --verify perf_receipt.json
python3 scripts/perf_receipt.py --qualify perf_receipt.json
python3 scripts/quality_receipt.py --verify quality_receipt.json
```

---

## Hardware Tiers Matrix

No verified community numbers have been published yet. Every row below will be updated only after a receipt passes `--verify` and review.

| Chip Tier | Unified RAM | GPU Family | NAX | Prefill (tok/s) | Decode (tok/s) | Receipt |
|-----------|-------------|------------|-----|-----------------|----------------|---------|
| M1 | 8 GB | Apple7 | - | *Awaiting community receipt* | *Awaiting community receipt* | — |
| M1 Pro / Max / Ultra | 16–128 GB | Apple7 | - | *Awaiting community receipt* | *Awaiting community receipt* | — |
| M2 / Pro / Max / Ultra | 8–192 GB | Apple8 | - | *Awaiting community receipt* | *Awaiting community receipt* | — |
| M3 / Pro / Max / Ultra | 8–512 GB | Apple9 | - | *Awaiting community receipt* | *Awaiting community receipt* | — |
| M4 | 16–32 GB | Apple9 | - | *Awaiting community receipt* | *Awaiting community receipt* | — |
| M4 Pro / Max | 24–128 GB | Apple9 | - | *Awaiting community receipt* | *Awaiting community receipt* | — |
| M5 / Pro / Max | 16–128 GB+ | Apple10 | yes | *Awaiting community receipt* | *Awaiting community receipt* | — |
| M5 Ultra | TBD | Apple10 | yes | *Awaiting community receipt* | *Awaiting community receipt* | — |

---

## Apples-to-Apples Comparison Protocol

When submitting comparisons against **`mlx-lm`**, **`oMLX`**, **`llama.cpp`**, **`Strata`**, or **`TensorFold`**, keep every variable identical between `A` and `B`:

- **Same machine & power state**: plugged into AC power, Low Power Mode off, no heavy background builds/browsers. Record chip, unified RAM, macOS version, and Xcode/Metal toolchain version.
- **Same model & precision**: identical Hugging Face checkpoint (or verified equivalent GGUF quantization for `llama.cpp`) and bit width (e.g., 4-bit affine, Q4_K_M, FP16/BF16).
- **Same prompt & token budget**: fixed prompt text, fixed `--max-tokens` (e.g., 128 or 256), greedy decoding (`temperature=0`), and identical chat-template / thinking-mode settings.
- **Same context length & cache state**: report whether prefix caching is warm or cold; for KV quantization benchmarks, state KV bit width explicitly.
- **Separate prefill from decode**: report prompt-eval throughput (TTFT / prefill tok/s) and steady-state decode throughput (tok/s) separately alongside end-to-end wall time.
- **Pin exact versions**: record PMetal commit SHA and the exact competitor version/commit SHA.
- **No cherry-picking**: submit the full JSON receipt produced by `scripts/perf_receipt.py` (all ABBA samples included).

---

## Submission Checklist

Before opening a **Benchmark Receipt** issue:

- [ ] Each submitted receipt returns `VALID` with `--verify` and `PASS` with `--qualify`. Include the raw evidence for quality replay.
- [ ] `token_sha256_parity` is `true` for same-engine or greedy-equivalence runs (or explain any expected tokenizer/rounding difference).
- [ ] Apple Silicon chip, unified RAM, macOS version, and Xcode/Metal version are filled in.
- [ ] PMetal commit SHA, exact CLI command(s), model ID, and quant/ISQ mode are recorded.
- [ ] If comparing against `mlx-lm`, `oMLX`, `llama.cpp`, `Strata`, or `TensorFold`, competitor version and command are included verbatim.
- [ ] Full JSON receipt is pasted into the issue form without editing any fields after sealing.
