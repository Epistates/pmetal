# PMetal Community Benchmarks

PMetal publishes **only verified, receipt-backed** performance and quality numbers. Rows without a verified community receipt are explicitly marked *Awaiting community receipt* — never estimated or extrapolated.

Every submission pairs behavioral conformance (see [`conformance-ledger.md`](conformance-ledger.md)) with tamper-evident SHA-256 receipts produced by:

- [`scripts/perf_receipt.py`](../scripts/perf_receipt.py) (`pmetal.perf_receipt.v1`) — interleaved **ABBA** timing, median/IQR, speedup ratio, and `token_sha256` output parity.
- [`scripts/quality_receipt.py`](../scripts/quality_receipt.py) (`pmetal.quality_receipt.v1`) — KL divergence, top-1 argmax agreement, tool-call logit margin, and long-context needle recall.

Core development currently tests on **M1 (8 GB)** and **M4 (128 GB)**. Community submissions across M1–M5+ hardware (and sponsorship/loans for M5+ verification hardware) are warmly welcome — open a [Benchmark Receipt issue](../.github/ISSUE_TEMPLATE/benchmark-receipt.yml).

---

## Standardized ABBA Methodology

Single-pass benchmarks on Apple Silicon are noisy due to thermal throttling, unified-memory paging, and macOS background daemons. All PMetal receipts use an interleaved **ABBA** schedule (`A, B, B, A` repeated for `--pairs N`):

1. **Warm up** both baseline (`A`) and candidate (`B`) with one discarded run so Metal shaders, `mlx.metallib`, and disk page caches are warm.
2. **Interleave** runs in `A, B, B, A` order (recommended `--pairs 3` or higher for published comparisons).
3. **Report robust statistics**: median and interquartile range (`iqr_ms`), not best-of-N or raw mean.
4. **Verify output parity**: compare `token_sha256` across baseline and candidate under greedy decoding (`--temperature 0`). A faster run that changes output tokens fails `token_sha256_parity` and is marked `passed: false`.
5. **Seal with SHA-256**: `receipt_sha256` covers the canonical JSON payload (`sort_keys=True, separators=(",", ":")`). Any post-hoc edit invalidates `--verify`.

### Running the Receipt Generators

```bash
# Self-test both scripts (stdlib-only, no GPU required)
python3 scripts/perf_receipt.py --self-test
python3 scripts/quality_receipt.py --self-test

# Generate an ABBA performance receipt
python3 scripts/perf_receipt.py \
  --name pmetal_vs_baseline \
  --pairs 3 \
  --cmd-a "<baseline command>" \
  --cmd-b "<candidate command>" \
  --out perf_receipt.json

# Generate a quality receipt
python3 scripts/quality_receipt.py \
  --name model_eval \
  --model-id <hf-repo-or-local-id> \
  --quant-mode <fp16|bf16|q4|q8|nvfp4|mxfp4|gguf-q4_k_m> \
  --kl <kl_divergence> \
  --top1 <top1_agreement> \
  --tool-margin <min_tool_logit_margin> \
  --needle-recall <needle_recall> \
  --out quality_receipt.json

# Verify digests before opening an issue
python3 scripts/perf_receipt.py --verify perf_receipt.json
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

- [ ] Both `scripts/perf_receipt.py --verify` and (if included) `scripts/quality_receipt.py --verify` print `VALID`.
- [ ] `token_sha256_parity` is `true` for same-engine or greedy-equivalence runs (or explain any expected tokenizer/rounding difference).
- [ ] Apple Silicon chip, unified RAM, macOS version, and Xcode/Metal version are filled in.
- [ ] PMetal commit SHA, exact CLI command(s), model ID, and quant/ISQ mode are recorded.
- [ ] If comparing against `mlx-lm`, `oMLX`, `llama.cpp`, `Strata`, or `TensorFold`, competitor version and command are included verbatim.
- [ ] Full JSON receipt is pasted into the issue form without editing any fields after sealing.
