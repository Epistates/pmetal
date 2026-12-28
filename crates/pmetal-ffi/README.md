# pmetal-ffi

Standalone, versioned C99 ABI and SwiftPM wrapper (`PMetalKit`) for PMetal.

This crate is intentionally excluded from the root Cargo workspace (like
`crates/pmetal-gui/src-tauri` and `fuzz/`) so the root lockfile, publish order,
and `crates.io` checks remain untouched.

## Build & Smoke Test

```sh
cargo test --manifest-path crates/pmetal-ffi/Cargo.toml --offline
cargo build --manifest-path crates/pmetal-ffi/Cargo.toml --offline --lib
clang -std=c99 -Wall -Wextra -Werror -pedantic \
    -I crates/pmetal-ffi/include \
    crates/pmetal-ffi/tests/c_smoke.c \
    /path/to/target/debug/libpmetal_ffi.a \
    -o /tmp/pmetal_ffi_c_smoke && /tmp/pmetal_ffi_c_smoke
```

## Layout

- `include/pmetal.h` — Versioned C99 ABI header (`PMetalEngine*`, `PMetalSession*`, streaming token callback with cancel flag, error buffer, ABI version query).
- `include/module.modulemap` — SwiftPM / Clang module map (`CPMetal`).
- `src/lib.rs` — Safe handle-table implementation with `catch_unwind` panic boundaries (`cdylib`, `staticlib`, `rlib`).
- `Package.swift` + `swift/Sources/PMetalKit/PMetalKit.swift` — SwiftPM wrapper exposing `AsyncThrowingStream<String, Error>`, `Task` cancellation, `close()`, and `deinit`.
- `tests/c_smoke.c` — C99 compile, link, and lifecycle smoke test.
