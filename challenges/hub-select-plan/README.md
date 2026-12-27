# Select Hub model files with less allocation

Edit [the Hub file selector](../../crates/pmetal-hub/src/select_plan.rs).
It turns a repository file listing into the exact set of weights, indexes,
configs, and tokenizers to download while filtering alternative exports and
rejecting escaping shard paths.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py hub-select-plan
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe prepares the synthetic repository
listings and expected answers before counting. It checks that live bytes return
to their starting value after every case.

Try reducing intermediate strings, maps, and duplicate scans across `plan_model`,
`index_files_to_read`, `gguf_variants`, `gguf_quant_label`, `is_ace_music_repo`,
and `plan_ace_music_model`. Preserve weight-format priority (`Auto`,
`Safetensors`, `Gguf`, `PyTorch`), sharded index selection, GGUF quantization
preference and split completeness, hybrid diffusers and ACE-Music layouts,
auxiliary file filtering, and path-traversal rejection.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-hub`.
