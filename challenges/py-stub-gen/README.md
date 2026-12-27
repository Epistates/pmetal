# Generate Python type stubs with less memory

Edit only `options_name`, `doc`, `field_doc`, and `spec_stub` in
[stub.py](../../crates/pmetal-py/stub.py). These helpers render each spec
class's `TypedDict` options and attribute docstrings without importing the
compiled `pmetal` extension.

From the repository root, use Python 3.11+ with the standard library.

```sh
python3 -I -B challenges/run.py py-stub-gen
```

The score is the highest peak traced memory in bytes across individual calls.
Lower is better. Compare on the same Python version and machine. The fixtures
cover a deterministic 31-spec catalog modeled on `SPEC_ORDER` with options,
bounds, multiline docstrings, `EXTRA_METHODS`, and triple-quote escaping.
Cases run in both forward and reverse orders to catch state carried between
calls.

Try avoiding intermediate lists, repeated string passes, and unnecessary
dedenting work. Preserve exact byte-for-byte output, `SPEC_ORDER`,
`EXTRA_METHODS`, and CLI behavior (`--check` and stub writing). Do not cache
fixtures or move allocations outside the measured calls.
