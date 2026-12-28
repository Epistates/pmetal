# PyTorch pickle arena loader

The restricted unpickler in `crates/pmetal-core/src/torch/pickle.rs` parses
PyTorch `.pt`/`.bin` `data.pkl` manifests using flat arenas and an allow-list
of globals (`OrderedDict` and tensor rebuilders) so hostile payloads cannot
execute code or create `Rc<RefCell<_>>` leak cycles.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/hub-pickle-arena/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge hub-pickle-arena guide
aptllm --challenge hub-pickle-arena check
aptllm --challenge hub-pickle-arena baseline
aptllm --challenge hub-pickle-arena compare --base HEAD --dry-run
aptllm --challenge hub-pickle-arena compare --base HEAD --repeat 3 --progress
```

## Stub API surface

`challenges/hub-pickle-arena/pmetal_core_stub.rs` compiles as
`libpmetal_core.rlib` (with `--crate-name pmetal_core`) and provides only the
items imported by `pickle.rs`:

- `pub type Result<T> = std::result::Result<T, PMetalError>;`
- `#[non_exhaustive] pub enum PMetalError { Serialization(String) }` with
  `Debug`, `Display` (`"Serialization error: {msg}"`), and `std::error::Error`.

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better) across two
  independent valid PyTorch state-dict rounds (protocol 2 with `BINPUT`/`BINGET`
  and protocol 4 with `FRAME`/`STACK_GLOBAL`/`MEMOIZE`/`LONG_BINPUT`, all 12
  `TorchDtype` variants, `_rebuild_tensor`, `_rebuild_tensor_v2`,
  `_rebuild_parameter`, `torch.Size`), self-referential containers, dense
  `MEMO`/`DUP` stress, and 24 hostile/malformed rejection cases.
- **Anti-cheat**: Single-threaded `#[global_allocator]` counts `alloc` and full
  `realloc` sizes, asserts zero net live-byte delta after every drop and
  rejection, uses `std::hint::black_box`, and runs two independent deterministic
  seeds.
- **Oracle**: Verifies exact storage keys, dtypes, offsets, shapes, strides,
  `__meta__` container handling, self-referential container termination, and
  error rejection strings for code-execution globals, `DUP`/`MEMO` fuzzing,
  oversized length claims, and malformed streams.
