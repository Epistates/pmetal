# Stream job output with less allocation

Edit [the supervisor decoder](../../crates/pmetal-supervisor/src/log/stream.rs).
It handles raw bytes from training and inference jobs. A read can end halfway
through a UTF-8 character or contain only a fragment of a long progress line.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py supervisor-log-stream
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe prepares the expected text and
reserves its output containers before counting. It checks that live bytes
return to their starting value after each replay.

Try reducing the allocations for short reads. Preserve the timing of complete
lines, empty lines, CRLF removal, the final unterminated line, byte caps,
dropped-byte counts and replacement characters. A split UTF-8 character must
wait for the remaining bytes. The long-line case must stay bounded even when
there is no newline.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-supervisor`.
