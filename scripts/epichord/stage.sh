#!/usr/bin/env bash
# Build the published Epichord worker independently of PMetal's C++ bridge.
# Supply-chain hardening:
#   - Supports pinned local source (`EPICHORD_SOURCE_DIR`) with `--locked --offline`.
#   - Otherwise requires either a pinned checksum (`EPICHORD_CRATE_SHA256`), a
#     pinned lockfile (`EPICHORD_LOCKFILE` or `scripts/epichord/Cargo.lock`), or
#     explicit `EPICHORD_ALLOW_UNVERIFIED=1` opt-in for ad-hoc local builds.
#   - Verifies static MLX linking and emits SHA256SUMS for staged outputs.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)

EPICHORD_VERSION="${EPICHORD_VERSION:-0.2.0}"
export CMAKE_TOOLCHAIN_FILE="$here/mlx-0.33.cmake"
export CARGO_TARGET_DIR="$root/target/epichord-mlx-0.33.0"
export MLX_RS_METAL_PATH="$CARGO_TARGET_DIR/metal-jit"
dest="$root/crates/pmetal-gui/src-tauri/binaries/epichord"

verify_sha256() {
    local file="$1"
    local expected="$2"
    local actual
    actual=$(shasum -a 256 "$file" | awk '{print $1}')
    if [[ "$actual" != "$expected" ]]; then
        echo "ERROR: SHA-256 mismatch for $file (expected $expected, got $actual)" >&2
        exit 1
    fi
}

install_root="$CARGO_TARGET_DIR/install"
mkdir -p "$install_root"

if [[ -n "${EPICHORD_SOURCE_DIR:-}" ]]; then
    if [[ ! -f "$EPICHORD_SOURCE_DIR/Cargo.lock" ]]; then
        echo "ERROR: EPICHORD_SOURCE_DIR=$EPICHORD_SOURCE_DIR is missing Cargo.lock" >&2
        exit 1
    fi
    cargo install --force --locked --offline \
        --path "$EPICHORD_SOURCE_DIR" \
        --root "$install_root"
elif [[ -n "${EPICHORD_CRATE_ARCHIVE:-}" ]]; then
    if [[ -z "${EPICHORD_CRATE_SHA256:-}" ]]; then
        echo "ERROR: EPICHORD_CRATE_ARCHIVE requires EPICHORD_CRATE_SHA256" >&2
        exit 1
    fi
    verify_sha256 "$EPICHORD_CRATE_ARCHIVE" "$EPICHORD_CRATE_SHA256"
    unpack_dir=$(mktemp -d)
    trap 'rm -rf "$unpack_dir"' EXIT
    tar -xzf "$EPICHORD_CRATE_ARCHIVE" -C "$unpack_dir"
    crate_dir=$(find "$unpack_dir" -mindepth 1 -maxdepth 1 -type d | head -n 1)
    if [[ -z "$crate_dir" ]]; then
        echo "ERROR: Failed to unpack EPICHORD_CRATE_ARCHIVE" >&2
        exit 1
    fi
    lock_src="${EPICHORD_LOCKFILE:-$here/Cargo.lock}"
    if [[ -f "$lock_src" ]]; then
        cp "$lock_src" "$crate_dir/Cargo.lock"
    fi
    cargo install --force --locked --offline \
        --path "$crate_dir" \
        --root "$install_root"
else
    lock_src="${EPICHORD_LOCKFILE:-$here/Cargo.lock}"
    if [[ -f "$lock_src" ]]; then
        if [[ -n "${EPICHORD_CRATE_SHA256:-}" ]]; then
            # Check cached crate tarball when available before installing.
            cargo_home="${CARGO_HOME:-$HOME/.cargo}"
            cached=$(find "$cargo_home/registry/cache" -name "epichord-cli-${EPICHORD_VERSION}.crate" 2>/dev/null | head -n 1 || true)
            if [[ -n "$cached" ]]; then
                verify_sha256 "$cached" "$EPICHORD_CRATE_SHA256"
            fi
        fi
        cargo install --force --locked --root "$install_root" epichord-cli --version "=${EPICHORD_VERSION}"
    elif [[ -n "${EPICHORD_CRATE_SHA256:-}" ]]; then
        cargo install --force --locked --root "$install_root" epichord-cli --version "=${EPICHORD_VERSION}"
        cargo_home="${CARGO_HOME:-$HOME/.cargo}"
        cached=$(find "$cargo_home/registry/cache" -name "epichord-cli-${EPICHORD_VERSION}.crate" 2>/dev/null | head -n 1 || true)
        if [[ -z "$cached" ]]; then
            echo "ERROR: Could not locate cached epichord-cli-${EPICHORD_VERSION}.crate to verify SHA-256" >&2
            exit 1
        fi
        verify_sha256 "$cached" "$EPICHORD_CRATE_SHA256"
    elif [[ "${EPICHORD_ALLOW_UNVERIFIED:-0}" == "1" ]]; then
        echo "WARNING: EPICHORD_ALLOW_UNVERIFIED=1 set; installing epichord-cli=${EPICHORD_VERSION} without pinned lockfile or SHA-256" >&2
        cargo install --force --locked --root "$install_root" epichord-cli --version "=${EPICHORD_VERSION}"
    else
        echo "ERROR: Refusing blind unverified cargo install of epichord-cli=${EPICHORD_VERSION}." >&2
        echo "Provide EPICHORD_SOURCE_DIR, EPICHORD_CRATE_ARCHIVE+EPICHORD_CRATE_SHA256, scripts/epichord/Cargo.lock, EPICHORD_CRATE_SHA256, or EPICHORD_ALLOW_UNVERIFIED=1." >&2
        exit 1
    fi
fi

if [[ ! -f "$MLX_RS_METAL_PATH/mlx.metallib" ]]; then
    echo "ERROR: Missing $MLX_RS_METAL_PATH/mlx.metallib after Epichord build" >&2
    exit 1
fi

mkdir -p "$dest/licenses"
cp "$here"/licenses/* "$dest/licenses/"
install -m 755 "$install_root/bin/epichord" "$dest/epichord"
install -m 644 "$MLX_RS_METAL_PATH/mlx.metallib" "$dest/mlx.metallib"
install -m 644 "$dest/mlx.metallib" "$install_root/bin/mlx.metallib"

linked=$(otool -L "$dest/epichord")
if grep -q 'libmlx.*dylib' <<<"$linked"; then
    echo 'Epichord must link MLX statically' >&2
    exit 1
fi

if command -v cargo-audit >/dev/null 2>&1 && [[ -f "${EPICHORD_LOCKFILE:-$here/Cargo.lock}" ]]; then
    cargo audit --file "${EPICHORD_LOCKFILE:-$here/Cargo.lock}"
fi

(cd "$dest" && shasum -a 256 epichord mlx.metallib > SHA256SUMS)
"$dest/epichord" --version
