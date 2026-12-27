# Check MCP path and Hub ID policy with less allocation

Edit [the pure-std path checker](../../crates/pmetal-mcp/src/path_check.rs).
It normalizes paths, follows symlinks on the deepest existing prefix, enforces
root containment, and validates Hugging Face Hub identifiers before MCP tools
touch disk.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py mcp-path-policy
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe runs two independent rounds over
1,200+ path and reference checks inside drop-guarded temporary directories,
covering `..` traversal, `.` normalization, sibling-prefix traps, escaping and
internal symlinks, empty strings, NUL bytes, existing relative model paths, and
valid/invalid Hub IDs. It checks outputs against an independent oracle and
asserts zero net live-byte delta after clearing outcomes.

Preserve symlink-escape rejection, root containment semantics, exact resolved
paths, error categories (`empty`, `NUL`, `outside the directories` with
`roots_env`, and `neither a Hugging Face ID`), and zero `unsafe` code.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-mcp`.
