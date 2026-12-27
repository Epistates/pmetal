# Adaptive LR controller core

`crates/pmetal-trainer/src/adaptive_lr_core.rs` holds the pure-`std` state
machine of `AdaptiveLrController`: EMA loss tracking, z-score spike detection
and cooldown recovery, plateau LR reductions, trend-slope divergence detection
with optional rollback, warmup capping, and manual control commands.
`crates/pmetal-trainer/src/adaptive_lr.rs` keeps the `ConfigBuilder` derive,
control-file I/O, and `tracing` output and delegates every transition to
`AdaptiveLrCore`.

This challenge uses the external [`@aptllm/cli`](https://github.com/aptllm/aptllm-cli#install)
tool with zero AptLLM dependencies in any PMetal manifest.

## Standalone Check

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/trainer-adaptive-lr/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge trainer-adaptive-lr guide
aptllm --challenge trainer-adaptive-lr check
aptllm --challenge trainer-adaptive-lr baseline
aptllm --challenge trainer-adaptive-lr compare --base HEAD --dry-run
aptllm --challenge trainer-adaptive-lr compare --base HEAD --repeat 3 --progress
```

## Metrics & Correctness Oracle

`aptllm.json` uses multi-seed (`[101, 202, 303, 404, 505]`) `criteria` with a
`pmetal.challenge_receipt.v1` receipt string:

- `trace_regret` (`min`, `weight: 1`, `scale: 10.0`): closed-loop regret across
  clean decay, transient/burst spikes, plateau stalls, genuine divergence
  needing rollback, and noisy warmup.
- `false_rollbacks` (`min`, `weight: 0`, `max: 0`): rollbacks/early-stops fired
  during non-divergent regimes (clean decay, transient spikes, plateau, warmup).
- `alloc_bytes` (`min`, `weight: 0`, `max: 0`): heap bytes requested during
  steady-state `step()` and `apply_control()` calls.

Hard invariants enforced by `probe.rs`:
- Independent reference oracle parity (`<= 1e-12`) across 240 mixed steps
  including NaN loss and spikes.
- `min_lr <= adjusted_lr <= scheduled_lr` and finite outputs on every step.
- Detects and recovers from transient loss spikes, detects plateaus, catches
  genuine divergence with rollback, and suppresses premature rollbacks during
  warmup grace periods. (Regime 2 runs with default `rollback_enabled: false`
  so the unfixed baseline passes `false_rollbacks == 0` while paying
  `trace_regret` for spurious post-spike divergence reductions caused by
  excluded spikes remaining in `loss_window`.)
- Two consecutive identical passes per seed and `LIVE_after == LIVE_before`
  leak check.

## Owning Tests

- `crates/pmetal-trainer/src/adaptive_lr.rs` (`mod tests`, run with
  `cargo test -p pmetal-trainer --lib adaptive_lr`).
