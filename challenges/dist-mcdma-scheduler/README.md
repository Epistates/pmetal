# MCDMA striped chunk scheduler

`crates/pmetal-distributed/src/mcdma/stripe_plan.rs` holds the pure-`std`
striped chunk planner used by `StripedChunkScheduler` for bonded Thunderbolt 5
RDMA links (`1..=8` `rdma_en*` devices). `crates/pmetal-distributed/src/mcdma/scheduler.rs`
keeps `serde`, Noise crypto, and session/transport glue and delegates all
planning and failover decisions to `stripe_plan`.

This challenge uses the external [`@aptllm/cli`](https://github.com/aptllm/aptllm-cli#install)
tool with zero AptLLM dependencies in any PMetal manifest.

## Standalone Check

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/dist-mcdma-scheduler/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge dist-mcdma-scheduler guide
aptllm --challenge dist-mcdma-scheduler check
aptllm --challenge dist-mcdma-scheduler baseline
aptllm --challenge dist-mcdma-scheduler compare --base HEAD --dry-run
aptllm --challenge dist-mcdma-scheduler compare --base HEAD --repeat 3 --progress
```

## Metrics & Correctness Oracle

`aptllm.json` uses multi-seed (`[13, 29, 43, 61]`) `criteria` with a
`pmetal.challenge_receipt.v1` receipt string:

- `simulated_makespan_us` (`min`, `weight: 2`, `scale: 1000`): total simulated
  transfer makespan across heterogeneous links (`10..=80` Gbps, `1500..=9000`
  MTU) with link failures and recoveries.
- `alloc_bytes` (`min`, `weight: 1`, `scale: 10000`): heap bytes requested
  inside `plan()` calls.

Hard invariants enforced by `probe.rs`:
- Exact byte conservation covering `[0..total_bytes)` with no gaps and no
  overlaps.
- Only healthy links receive stripes; `active_links` matches healthy link count.
- Alignment preserved for non-final stripes when `stripe_bytes` is a multiple
  of 64 or 4096 bytes.
- Returns `Err(StripePlanError::AllLinksDown)` when 0 healthy links remain, and
  resumes cleanly once a link recovers.
- `next_healthy_link` respects `exclude` and skips unhealthy links.
- Cumulative `bytes_scheduled` matches independently summed per-link totals.
- Two consecutive identical passes per seed and `LIVE_after == LIVE_before`
  leak check.

## Owning Tests

- `crates/pmetal-distributed/src/mcdma/tests.rs` (run with
  `cargo test -p pmetal-distributed --lib mcdma`).
