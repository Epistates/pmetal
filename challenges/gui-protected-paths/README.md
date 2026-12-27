# Check GUI protected paths with less allocation

Edit [the pure-std path guard](../../crates/pmetal-gui/src-tauri/src/path_guard.rs).
It rejects writes, scans, and deletes targeting system directories, the user's
home directory, or credential/settings paths in both case-sensitive and
case-insensitive (macOS APFS) modes.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py gui-protected-paths
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe runs two independent rounds (a
drop-guarded real temp home directory and a synthetic non-existent home path),
explicitly testing both `case_insensitive = true` and `case_insensitive = false`
so results are deterministic on both macOS and Linux. It covers system
directories, all private home entries, case-variant bypass attempts,
prefix-boundary traps, and safe output directories against an independent
oracle, and asserts zero net live-byte delta.

Preserve the exact protection verdicts and reason strings for every path and
case-sensitivity mode, and keep zero `unsafe` code.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml`.
