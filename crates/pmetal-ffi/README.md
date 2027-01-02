# pmetal-ffi

Embed PMetal in C and Swift applications through the versioned C99 ABI (`0.2.0`) or the SwiftPM package `PMetalKit`. Both interfaces support streaming inference and cancellation.

This crate is intentionally excluded from the root Cargo workspace (like
`crates/pmetal-gui/src-tauri` and `fuzz/`) so the root lockfile, publish order,
and `crates.io` checks remain unaffected.

## Features

| Feature | Default | Description |
|---------|---------|-------------|
| *(none)* | yes | Lightweight ABI and handle-table smoke build (`pmetal_session_generate` returns `PMETAL_ERR_UNAVAILABLE`) |
| `native` | no | Full MLX inference via `pmetal-models`, `pmetal-data` (no `datasets`), `pmetal-cache`, and `pmetal-runtime`: dedicated `ModelThread`, chat templates with `enable_thinking`, UTF-8-safe `IncrementalDecoder` streaming, stop tokens, and cooperative cancellation |

`[profile.release]` sets `panic = "unwind"` so `catch_unwind` catches Rust panics
at the C boundary and returns `PMETAL_ERR_PANIC` instead of aborting the host process.

## Build & Smoke Test

```sh
# Lightweight ABI build + C99 smoke test
cargo test --manifest-path crates/pmetal-ffi/Cargo.toml --offline
cargo build --manifest-path crates/pmetal-ffi/Cargo.toml --offline --lib
clang -std=c99 -Wall -Wextra -Werror -pedantic \
    -I crates/pmetal-ffi/include \
    crates/pmetal-ffi/tests/c_smoke.c \
    crates/pmetal-ffi/target/debug/libpmetal_ffi.a \
    -o /tmp/pmetal_ffi_c_smoke && /tmp/pmetal_ffi_c_smoke

# Full native MLX inference build (link host binaries with macOS frameworks + colocated mlx.metallib)
cargo build --manifest-path crates/pmetal-ffi/Cargo.toml --release --features native --lib
clang -std=c99 -O2 -I crates/pmetal-ffi/include app.c \
    crates/pmetal-ffi/target/release/libpmetal_ffi.a \
    -framework Metal -framework Foundation -framework Accelerate -lc++ -o app
# Build PMetal.xcframework + matching mlx.metallib for SwiftPM / Xcode
just build-xcframework
```

## C99 Usage

```c
#include "pmetal.h"
#include <stdio.h>

static int32_t on_token(const char *utf8, size_t len, void *ctx) {
    (void)ctx;
    fwrite(utf8, 1, len, stdout);
    return 0; /* return non-zero to cancel */
}

int main(void) {
    PMetalEngine *engine = NULL;
    PMetalSession *session = NULL;
    pmetal_generate_options_t opts;
    pmetal_generate_options_init(&opts);
    opts.max_tokens = 128;

    char err[256];
    int32_t cancel = 0;
    pmetal_cancel_flag_store(&cancel, 0);

    /* Optional: point MLX at a bundled mlx.metallib before loading a model */
    if (pmetal_set_metallib_path("/path/to/mlx.metallib", err, sizeof(err)) != PMETAL_OK) {
        fprintf(stderr, "metallib error: %s\n", err);
        return 1;
    }

    if (pmetal_engine_create("/path/to/model", &engine, err, sizeof(err)) != PMETAL_OK ||
        pmetal_session_create(engine, &session, err, sizeof(err)) != PMETAL_OK) {
        fprintf(stderr, "error: %s\n", err);
        pmetal_session_free(session);
        pmetal_engine_free(engine);
        return 1;
    }

    pmetal_status_t st = pmetal_session_generate(
        session, "Summarize: Deployment paused after the error rate rose.", &opts, &cancel, on_token, NULL, err, sizeof(err)
    );
    if (st != PMETAL_OK) {
        fprintf(stderr, "status: %s (%s)\n", pmetal_status_str(st), err);
    }
    pmetal_session_free(session);
    pmetal_engine_free(engine);
    return 0;
}
```

## SwiftPM Usage (`PMetalKit`)

Run `just build-xcframework` to produce `crates/pmetal-ffi/build/PMetal.xcframework`
plus its matching `mlx.metallib` (auto-detected by `Package.swift`), or link
`libpmetal_ffi` directly (`-Lcrates/pmetal-ffi/target/release -lpmetal_ffi`):

```swift
import Foundation
import PMetalKit

// Configure mlx.metallib from your app bundle (or pass an explicit path via setMetallibPath)
try PMetalEngine.configureMetallib(in: .main)
let engine = try PMetalEngine(modelPath: "/path/to/model")
let session = try engine.makeSession()
defer {
    session.close()
    engine.close()
}

var opts = GenerateOptions()
opts.maxTokens = 128
for try await chunk in session.generate(prompt: "Summarize: Deployment paused after the error rate rose.", options: opts) {
    print(chunk, terminator: "")
}
```

Swift `Task` cancellation propagates directly to the atomic cancel flag; errors map to `PMetalError`.

## Layout

- `include/pmetal.h` — Versioned C99 ABI header (`PMetalEngine*`, `PMetalSession*`, streaming token callback with cancel flag, error buffer, ABI version query).
- `include/module.modulemap` — SwiftPM / Clang module map (`CPMetal`).
- `src/lib.rs` — Safe handle-table implementation with `catch_unwind` panic boundaries (`cdylib`, `staticlib`, `rlib`).
- `Package.swift` + `swift/Sources/PMetalKit/PMetalKit.swift` — SwiftPM wrapper exposing `AsyncThrowingStream<String, Error>`, `Task` cancellation, `close()`, and `deinit`.
- `tests/c_smoke.c` — C99 compile, link, and lifecycle smoke test.

## Requirements

- Rust 1.95 or later, Swift 5.10 or later (for `PMetalKit`)
- macOS 14 or later on Apple Silicon (for `--features native`)

## License

MIT OR Apache-2.0
