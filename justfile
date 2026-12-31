# PMetal Development Justfile
# Run `just --list` to see all available recipes

set shell := ["zsh", "-cu"]

# Workspace version (single source of truth)
version := `grep '^version = ' Cargo.toml | head -1 | sed 's/version = "//;s/"//'`

# Default recipe - show help
default:
    @just --list

# ─── Pre-publish gate ───────────────────────────────────────────────
# Runs every check that CI performs. If this passes, publish is safe.

# Full pre-publish validation (mirrors CI + release pipelines)
preflight: fmt-check check-workspace-deps check-publish-order check-crates-io lint lint-all-features lint-min-features doc-check test test-release check-gui lint-gui test-gui check-python-stub check-version check-lockfile deny
    @echo ""
    @echo "All preflight checks passed -- safe to publish {{ version }}"

# ─── Formatting ─────────────────────────────────────────────────────

# Format code.
#
# pmetal-gui/src-tauri is `exclude`d from the workspace, so `--all` does not
# reach it. It needs its own invocation or it drifts unformatted.
fmt:
    cargo fmt --all
    cargo fmt --manifest-path crates/pmetal-ffi/Cargo.toml
    cargo fmt --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml
    cargo fmt --manifest-path fuzz/Cargo.toml

# Check formatting without changing files (CI: check job)
fmt-check:
    cargo fmt --all -- --check
    cargo fmt --manifest-path crates/pmetal-ffi/Cargo.toml -- --check
    cargo fmt --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml -- --check
    cargo fmt --manifest-path fuzz/Cargo.toml -- --check

# ─── Linting ────────────────────────────────────────────────────────

# Clippy with default features (CI: check job)
lint:
    cargo clippy --profile ci --workspace --all-targets -- -D warnings

# Clippy with ALL features enabled (catches cfg-gated field mismatches)
lint-all-features:
    cargo clippy --profile ci --workspace --all-targets --all-features -- -D warnings

# Clippy on the smallest CLI build (`cli` alone: no trainer, LoRA or ANE), and
# on pmetal-trainer built alone, without the `distributed` feature the
# workspace build turns on for it (as the Python bindings build it). Nothing
# else compiles the paths those features gate off, so unused-code warnings
# there went unseen.
lint-min-features:
    cargo clippy --profile ci -p pmetal --all-targets --no-default-features --features cli -- -D warnings
    cargo clippy --profile ci -p pmetal-trainer --all-targets -- -D warnings

# Rustdoc with warnings as errors: an intra-doc link that doesn't resolve or
# points at a private item, or prose rustdoc reads as HTML (CI: check job)
doc-check:
    RUSTDOCFLAGS="-D warnings" cargo doc --profile ci --workspace --exclude pmetal-py --no-deps

# ─── Building ───────────────────────────────────────────────────────

# Build the project in release mode (CI: check job)
build:
    cargo build --workspace --exclude pmetal-py --release

# Build in debug mode
build-debug:
    cargo build --workspace --exclude pmetal-py

# Check compilation without building
check:
    cargo check --profile ci --workspace

# Build CLI binary (mirrors release CI: feature set + self-contained MLX)
build-cli:
    PMETAL_MLX_STATIC=1 cargo build --locked --release -p pmetal --features product

# Check local checkpoints serially on Metal, with per-model logs.
[positional-arguments]
inference-sweep *args:
    python3 scripts/inference_sweep.py --build "$@"

# Typecheck and build the GUI frontend.
#
# The Rust side needs this first: `tauri::generate_context!` embeds
# `frontendDist` at compile time and panics when the directory is missing, so
# `check-gui` used to pass only on a checkout where someone had already built
# the frontend.
gui-frontend:
    cd crates/pmetal-gui && bun install --frozen-lockfile && bun run check && bun test && bun run build

# Check GUI compiles (mirrors release CI -- catches cfg mismatches)
check-gui: gui-frontend
    cargo check --profile ci --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml

# Clippy for the GUI crate, which `--workspace` does not reach (see `fmt`).
lint-gui: gui-frontend
    cargo clippy --profile ci --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml --all-targets -- -D warnings

# The GUI's own tests, which `--workspace` does not reach either: the job
# runner, the keychain token, path checks, and the Tauri security configuration.
test-gui: gui-frontend
    cargo test --profile ci --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml

# Stage the relocatable CLI sidecar, shared libpmetal_mlx.dylib, and metallib
# the release bundle expects.
#
# `bun tauri dev` and a plain `bun tauri build` do NOT need this: externalBin
# and frameworks live in tauri.bundle.conf.json, merged only for release bundles.
# Run this before `just build-gui-bundle`.
stage-gui-sidecar:
    #!/usr/bin/env zsh
    set -euo pipefail
    SIDECAR_DIR=crates/pmetal-gui/src-tauri/binaries
    TRIPLE=$(rustc -vV | sed -n 's/^host: //p')
    mkdir -p "$SIDECAR_DIR"
    env -u PMETAL_MLX_STATIC PMETAL_MLX_RELOCATABLE=1 \
        cargo build --locked --release --target "$TRIPLE" -p pmetal --features product,no-embed-metallib
    DYLIB_CANDIDATES=(
        target/"$TRIPLE"/release/build/pmetal-runtime/*/out/relocatable/libpmetal_mlx.dylib(N.)
        target/"$TRIPLE"/release/build/pmetal-runtime-*/out/relocatable/libpmetal_mlx.dylib(N.)
    )
    if (( ${#DYLIB_CANDIDATES[@]} > 0 )); then
        STAGED_DYLIB=$(ls -t "${DYLIB_CANDIDATES[@]}" | head -n 1)
    else
        STAGED_DYLIB=""
    fi
    if [[ -z "$STAGED_DYLIB" || ! -f "$STAGED_DYLIB" ]]; then
        echo "FAIL: missing staged relocatable libpmetal_mlx.dylib for GUI bundle" >&2
        exit 1
    fi
    cp "$STAGED_DYLIB" "$SIDECAR_DIR/libpmetal_mlx.dylib"
    DYLIB_ID=$(otool -D "$SIDECAR_DIR/libpmetal_mlx.dylib" | sed -n '2p')
    if [[ "$DYLIB_ID" != "@rpath/libpmetal_mlx.dylib" ]]; then
        echo "FAIL: expected @rpath/libpmetal_mlx.dylib install name, got $DYLIB_ID" >&2
        exit 1
    fi
    cp "target/$TRIPLE/release/pmetal" "$SIDECAR_DIR/pmetal-$TRIPLE"
    chmod +x "$SIDECAR_DIR/pmetal-$TRIPLE"
    # Run the staged sidecar beside libpmetal_mlx.dylib to discover and verify mlx.metallib.
    INFO=$(env -u PMETAL_METALLIB_PATH "$SIDECAR_DIR/pmetal-$TRIPLE" info --json)
    METALLIB=$(jq -r '.mlx.metallib // empty' <<<"$INFO")
    EXPECTED=$(jq -r '.mlx.metallib_sha256 // empty' <<<"$INFO")
    if [[ -z "$METALLIB" || -z "$EXPECTED" || ! -f "$METALLIB" ]]; then
        echo "FAIL: the CLI reports no mlx.metallib"
        exit 1
    fi
    if [[ $(shasum -a 256 "$METALLIB" | cut -d' ' -f1) != "$EXPECTED" ]]; then
        echo "FAIL: $METALLIB does not match the CLI's mlx.metallib digest ($EXPECTED)"
        exit 1
    fi
    cp "$METALLIB" "$SIDECAR_DIR/mlx.metallib"
    scripts/epichord/stage.sh
    echo "Staged relocatable sidecars for $TRIPLE"

# Build the Python wheel the way CI ships it: by default, the extension module
# and bundled `pmetal` CLI share a single relocatable `_bin/libpmetal_mlx.dylib`
# and `_bin/mlx.metallib` (no duplicate static MLX copy). When `PMETAL_WHEEL_CLI_DIR`
# points at a standalone static release CLI tarball, that exact CLI and
# metallib are bundled instead. Output: target/wheels.
#
# With no `interpreter` the wheel is the abi3 one, for CPython 3.11 and later.
# A free-threaded CPython cannot load that, and maturin builds a version-specific
# wheel for an interpreter that cannot use the stable ABI only when it is named:
# `just build-wheel python3.14t`.
build-wheel interpreter="":
    #!/usr/bin/env zsh
    set -euo pipefail
    TRIPLE=$(rustc -vV | sed -n 's/^host: //p')
    MATURIN_ARGS=(--locked --target "$TRIPLE" --strip --out ../../target/wheels)
    if [[ -n "{{ interpreter }}" ]]; then MATURIN_ARGS+=(--interpreter "{{ interpreter }}"); fi
    PKG=crates/pmetal-py/py_src/pmetal
    mkdir -p "$PKG/_bin"
    rm -f "$PKG/_bin/libmlx.dylib" "$PKG/_bin/libpmetal_mlx.dylib" "$PKG/_bin/pmetal" "$PKG/_bin/mlx.metallib"
    # A release ships the exact CLI from its tarball, including its signature.
    # Standalone Python builds produce a relocatable CLI sharing one libpmetal_mlx.dylib.
    if [[ -n "${PMETAL_WHEEL_CLI_DIR:-}" ]]; then
        CLI="$PMETAL_WHEEL_CLI_DIR/pmetal"
        METALLIB="$PMETAL_WHEEL_CLI_DIR/mlx.metallib"
        if [[ -f "$PMETAL_WHEEL_CLI_DIR/libpmetal_mlx.dylib" ]]; then
            cp "$PMETAL_WHEEL_CLI_DIR/libpmetal_mlx.dylib" "$PKG/_bin/libpmetal_mlx.dylib"
            export PMETAL_MLX_RELOCATABLE=1
            unset PMETAL_MLX_STATIC
        else
            export PMETAL_MLX_STATIC=1
            unset PMETAL_MLX_RELOCATABLE
        fi
    else
        export PMETAL_MLX_RELOCATABLE=1
        unset PMETAL_MLX_STATIC
        cargo build --locked --profile wheel --target "$TRIPLE" -p pmetal --features product,no-embed-metallib
        CLI="target/$TRIPLE/wheel/pmetal"
        METALLIB=""
        DYLIB_CANDIDATES=(
            target/"$TRIPLE"/wheel/build/pmetal-runtime/*/out/relocatable/libpmetal_mlx.dylib(N.)
            target/"$TRIPLE"/wheel/build/pmetal-runtime-*/out/relocatable/libpmetal_mlx.dylib(N.)
        )
        if (( ${#DYLIB_CANDIDATES[@]} > 0 )); then
            STAGED_DYLIB=$(ls -t "${DYLIB_CANDIDATES[@]}" | head -n 1)
        else
            STAGED_DYLIB=""
        fi
        if [[ -z "$STAGED_DYLIB" || ! -f "$STAGED_DYLIB" ]]; then
            echo "FAIL: missing staged relocatable libpmetal_mlx.dylib for wheel" >&2
            exit 1
        fi
        cp "$STAGED_DYLIB" "$PKG/_bin/libpmetal_mlx.dylib"
        DYLIB_ID=$(otool -D "$PKG/_bin/libpmetal_mlx.dylib" | sed -n '2p')
        if [[ "$DYLIB_ID" != "@rpath/libpmetal_mlx.dylib" ]]; then
            echo "FAIL: expected @rpath/libpmetal_mlx.dylib install name, got $DYLIB_ID" >&2
            exit 1
        fi
    fi
    [[ -x "$CLI" ]]
    cp "$CLI" "$PKG/_bin/pmetal"
    if [[ -n "$METALLIB" ]]; then
        [[ -s "$METALLIB" ]]
        cp "$METALLIB" "$PKG/_bin/mlx.metallib"
    fi
    EXPECTED=$(awk -F'"' '/^version = / {print $2; exit}' Cargo.toml)
    ACTUAL=$("$PKG/_bin/pmetal" --version | awk 'NR == 1 {print $2}')
    if [[ -z "$EXPECTED" || "$ACTUAL" != "$EXPECTED" ]]; then
        echo "FAIL: wheel expects pmetal $EXPECTED, got $ACTUAL from $CLI" >&2
        exit 1
    fi
    INFO=$(env -u PMETAL_METALLIB_PATH "$PKG/_bin/pmetal" info --json)
    if [[ -z "$METALLIB" ]]; then
        METALLIB=$(jq -er '.mlx.metallib' <<<"$INFO")
        [[ -s "$METALLIB" ]]
        cp "$METALLIB" "$PKG/_bin/mlx.metallib"
    fi
    SHA256=$(jq -er '.mlx.metallib_sha256' <<<"$INFO")
    [[ -n "$SHA256" ]]
    echo "$SHA256  $PKG/_bin/mlx.metallib" | shasum -a 256 -c -
    cd crates/pmetal-py && MACOSX_DEPLOYMENT_TARGET=14.0 maturin build "${MATURIN_ARGS[@]}"

# The Python type stub is what the compiled module says it is: build the
# extension (dev profile) into a venv under target/ and compare the stub
# `stub.py` would write with the one checked in. `just update-python-stub`
# rewrites it. (CI: the python job checks it against the wheel.)
check-python-stub: (_python-stub "--check")

update-python-stub: (_python-stub "")

_python-stub mode:
    #!/usr/bin/env zsh
    set -euo pipefail
    venv=$PWD/target/py-stub-venv
    [ -x $venv/bin/python ] || uv venv -q -p 3.12 $venv
    [ -x $venv/bin/maturin ] || uv pip install -q -p $venv/bin/python "maturin>=1.16,<2.0"
    cd crates/pmetal-py
    VIRTUAL_ENV=$venv $venv/bin/maturin develop -q --profile dev
    $venv/bin/python stub.py {{mode}}

# Python bindings: lint, then the pytest suite (stubs included) against the
# extension installed by `maturin develop`.
test-python:
    cd crates/pmetal-py && python -m ruff check . && python -m ruff format --check . && python -m pytest tests

# Build the release GUI bundle the way release CI does (sidecar and shared dylib included)
build-gui-bundle: stage-gui-sidecar
    cd crates/pmetal-gui && env -u PMETAL_MLX_STATIC PMETAL_MLX_RELOCATABLE=1 bun run tauri build -c src-tauri/tauri.bundle.conf.json -- --locked

# Build the standalone PMetal.xcframework and matching mlx.metallib for SwiftPM/Xcode
build-xcframework:
    scripts/build-xcframework.sh

# Test the standalone @pmetal/node TypeScript SDK against libpmetal_ffi
test-node:
    cargo build --manifest-path crates/pmetal-ffi/Cargo.toml --profile ci
    cd crates/pmetal-node && bun test

# ─── Testing ────────────────────────────────────────────────────────

# Show stale Cargo units without touching the shared MLX prefix.
prune-preview days="3":
    python3 scripts/prune_target.py {{quote(days)}}

# Remove only stale build units, skipping profiles locked by Cargo.
prune days="3":
    python3 scripts/prune_target.py --apply {{quote(days)}}
    du -sh target

# Run all workspace tests, single-threaded for Metal GPU safety (CI: test job)
test:
    cargo test --profile ci --workspace --exclude pmetal-py -- --test-threads=1

# Run all workspace tests in release mode (CI: release test job)
test-release:
    cargo test --workspace --exclude pmetal-py --release -- --test-threads=1

# Run tests for a specific package
test-pkg pkg:
    cargo test --profile ci --package {{ pkg }} -- --test-threads=1

# Run tests with output shown
test-verbose:
    cargo test --profile ci --workspace --exclude pmetal-py -- --test-threads=1 --nocapture

# Run only unit tests (no doc tests)
test-unit:
    cargo test --profile ci --workspace --exclude pmetal-py --lib -- --test-threads=1

# Run specific test by name
test-name name:
    cargo test --profile ci {{ name }} -- --test-threads=1 --nocapture

# ─── Version & Release ──────────────────────────────────────────────

# Verify all workspace crate versions are consistent (CI: deny & release verify jobs)
check-version:
    scripts/check-version.sh

# Verify Cargo.lock satisfies the manifests without needing changes.
#
# `cargo update --locked` is NOT this check: `--locked` forbids writing the
# lockfile and `cargo update` exists to write it, so that command fails the
# moment any dependency anywhere publishes a new version. It never passes for
# long, which is how a red `preflight` went unnoticed. `cargo metadata --locked`
# resolves the graph and fails only if Cargo.lock would have to change.
# Yanked crates are `just audit`'s job, not this one.
check-lockfile:
    cargo metadata --locked --format-version 1 > /dev/null || (echo "FAIL: Cargo.lock is out of date -- run cargo update --workspace" && exit 1)
    cargo metadata --locked --format-version 1 --manifest-path crates/pmetal-ffi/Cargo.toml > /dev/null || (echo "FAIL: crates/pmetal-ffi/Cargo.lock is out of date -- run cargo update --workspace --manifest-path crates/pmetal-ffi/Cargo.toml" && exit 1)
    cargo metadata --locked --format-version 1 --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml > /dev/null || (echo "FAIL: the GUI's Cargo.lock is out of date -- run cargo update --workspace --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml" && exit 1)
    cargo metadata --locked --format-version 1 --manifest-path fuzz/Cargo.toml > /dev/null || (echo "FAIL: fuzz/Cargo.lock is out of date -- run cargo update --workspace --manifest-path fuzz/Cargo.toml" && exit 1)
    @echo "Cargo.lock, FFI, GUI, and fuzz satisfy the manifests"

# Bump version across all crates (updates workspace, gui, ffi, changelog stub)
bump new_version:
    #!/usr/bin/env zsh
    set -euo pipefail
    OLD="{{ version }}"
    NEW="{{ new_version }}"
    echo "Bumping $OLD -> $NEW"
    # Workspace Cargo.toml
    sed -i '' "s/version = \"$OLD\"/version = \"$NEW\"/g" Cargo.toml
    # FFI
    sed -i '' "s/version = \"$OLD\"/version = \"$NEW\"/" crates/pmetal-ffi/Cargo.toml
    # Node SDK
    sed -i '' "s/\"version\": \"$OLD\"/\"version\": \"$NEW\"/" crates/pmetal-node/package.json
    # GUI
    sed -i '' "s/version = \"$OLD\"/version = \"$NEW\"/" crates/pmetal-gui/src-tauri/Cargo.toml
    sed -i '' "s/\"version\": \"$OLD\"/\"version\": \"$NEW\"/" crates/pmetal-gui/package.json
    sed -i '' "s/\"version\": \"$OLD\"/\"version\": \"$NEW\"/" crates/pmetal-gui/src-tauri/tauri.conf.json
    # Update lockfiles across all four Cargo workspaces
    cargo update --workspace
    cargo update --workspace --manifest-path crates/pmetal-ffi/Cargo.toml
    cargo update --workspace --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml
    cargo update --workspace --manifest-path fuzz/Cargo.toml
    echo "Bumped to $NEW -- update CHANGELOG.md before publishing"

# ─── Dependencies ───────────────────────────────────────────────────

# Refresh all Cargo resolutions together. Review release age before committing.
update:
    cargo update
    cargo update --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml
    cargo update --manifest-path fuzz/Cargo.toml
    scripts/check-workspace-deps.sh

# Report everything behind upstream: crates in all three cargo workspaces
# (majors included), bun and the GUI's JS, the MLX pin, the Rust toolchain,
# the maturin floor, GitHub Actions, and duplicate crate versions. Read-only.
deps-check:
    scripts/deps-check.sh

alias outdated := deps-check

# One version per dependency: members inherit every dependency from the root
# [workspace.dependencies], and the GUI and fuzz workspaces repeat the root's
# requirement for every crate they share with it (CI: deny job).
check-workspace-deps:
    scripts/check-workspace-deps.sh

# The crates are published in dependency order, and none is left out: the list
# is derived from the manifests and checked against them (CI: deny job).
check-publish-order:
    scripts/check-publish-order.sh

# Every published crate is one crates.io accepts (description, license,
# keywords, categories, size), which `cargo publish --dry-run` never asks it
# about (CI: deny job).
check-crates-io:
    scripts/check-crates-io.sh

# ─── Utilities ──────────────────────────────────────────────────────

# Clean build artifacts
clean:
    cargo clean

# Build documentation
doc:
    cargo doc --profile ci --workspace --exclude pmetal-py --no-deps --open

# Show dependency tree
deps:
    cargo tree --workspace

# License, advisory, ban and source policy from deny.toml (CI: deny job).
# The GUI and fuzz workspaces use the same policy.
deny:
    cargo deny check
    cargo deny --manifest-path crates/pmetal-ffi/Cargo.toml check
    cargo deny --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml check
    cargo deny --manifest-path fuzz/Cargo.toml check

# Security advisories only, with deny.toml's reviewed ignores applied
audit:
    cargo deny check advisories
    cargo deny --manifest-path crates/pmetal-ffi/Cargo.toml check advisories
    cargo deny --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml check advisories
    cargo deny --manifest-path fuzz/Cargo.toml check advisories

# CI: Dependencies, weekly (Mondays). Before a release, run it with --fail-on-young.
# Malware and advisories (OSV) for every pinned crate and npm package, and versions younger than a week
audit-deps *ARGS:
    python3 scripts/audit-lockfiles.py {{ARGS}}

# ─── Benchmarks ─────────────────────────────────────────────────────

# Run all standalone offline challenge checkers (no workspace build required)
check-challenges:
    python3 -I -B challenges/run.py --all

# Run all pmetal-metal benchmarks
bench-metal:
    cargo bench -p pmetal-metal

# ─── Fuzzing ────────────────────────────────────────────────────────

# Run all 10 fuzz targets (CI: fuzz job)
fuzz duration="90":
    cargo +nightly fuzz run gguf_reader -- -max_total_time={{ duration }}
    cargo +nightly fuzz run gguf_dequant -- -max_total_time={{ duration }}
    cargo +nightly fuzz run gguf_quantize -- -max_total_time={{ duration }}
    cargo +nightly fuzz run torch_pickle -- -max_total_time={{ duration }}
    cargo +nightly fuzz run safetensors_header -- -max_total_time={{ duration }}
    cargo +nightly fuzz run safetensors_index -- -max_total_time={{ duration }}
    cargo +nightly fuzz run jinja_chat -- -max_total_time={{ duration }}
    cargo +nightly fuzz run serve_stream -- -max_total_time={{ duration }}
    cargo +nightly fuzz run distributed_wire -- -max_total_time={{ duration }}
    cargo +nightly fuzz run tokenizer_parse -- -max_total_time={{ duration }}

# ─── Kani Verification ──────────────────────────────────────────────

# Install Kani verifier
kani-setup:
    cargo install --locked kani-verifier
    cargo kani setup

# Run Kani verification on distributed primitives
kani-verify:
    cargo kani --package pmetal-distributed

# ─── Training Shortcuts ─────────────────────────────────────────────

# Run a training job
train model_path output_dir:
    cargo run --release --bin pmetal -- train --model {{ model_path }} --output {{ output_dir }}

# Launch TUI dashboard
tui:
    cargo run --release --features product --bin pmetal -- tui
