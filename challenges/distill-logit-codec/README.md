# Encode and decode sharded logit records with less allocation

Edit [the logit-cache codec](../../crates/pmetal-distill/src/codec.rs).
It serializes, checksums, validates, and decodes sharded binary records for
offline distillation caches (`Full`, `TopKSparse`, `Int8PerToken`,
`Int4PerToken`, and `Sampled`) alongside per-row affine quantization.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py distill-logit-codec
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe precomputes oracle bytes,
CRC-32 checksums, and quantization outputs and reserves its output containers
before counting. It checks that live bytes return to their starting value after
each round.

Try pre-sizing record buffers in `encode_binary_record` to avoid repeated
reallocation growth while preserving byte-exact little-endian wire layout,
IEEE 802.3 CRC-32 values, per-row affine quantization math, and every
truncation, trailing-byte, range, NaN, and overflow rejection guard.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-distill`.
