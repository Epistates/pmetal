# Quality receipt scoring memory probe

`scripts/quality_receipt.py` implements tamper-evident SHA-256 quality receipts
for KL divergence, top-1 agreement, tool-call logit margin, long-context needle
recall, and `paired_logits_v1` JSONL evidence replay using only the Python
standard library.

Run from the repo root with Python 3 installed. The standalone check needs no
models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/quality-receipt-scoring/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install `@aptllm/cli` per https://github.com/aptllm/aptllm-cli#install,
then run:

```sh
aptllm --challenge quality-receipt-scoring guide
aptllm --challenge quality-receipt-scoring check
aptllm --challenge quality-receipt-scoring baseline
aptllm --challenge quality-receipt-scoring compare --base HEAD --dry-run
```

## Metric & oracle

- **Metric**: `tracemalloc` peak bytes (`min`, lower is better), summed across
  two consecutive fresh measurement runs (`vocab=64, rows=12` and
  `vocab=256, rows=8`) exercising `run_self_test()`, `kl_and_top1_from_logits`,
  `softmax`, `kl_divergence_from_probs`, `canonical_json_bytes`,
  `verify_receipt`, `score_evidence`, and `qualifies`.
- **Anti-cheat**: Runs all reference oracle allocations and validation checks
  outside `tracemalloc`, captures `run_self_test()` stdout cleanly, enforces
  two consecutive fresh passes, and tests tamper detection.
- **Oracle**: An independent 80-digit `decimal.Decimal` KL and softmax oracle
  enforces `max_err <= 1e-10` on random and extreme `[-1000, 1000]` logits,
  verifies `paired_logits_v1` JSONL replay fields and SHA-256 evidence digests,
  and checks fail-closed rejection of `NaN`/`±inf`, `bool` tokens, duplicate
  IDs, and invalid metric bounds.
