#!/usr/bin/env bash
# Build the published worker independently of PMetal's C++ bridge. The
# mlx-sys 0.7 compatibility files come from Epistates/epichord 0.2.0.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
export CMAKE_TOOLCHAIN_FILE="$here/mlx-0.33.cmake"
export CARGO_TARGET_DIR="$root/target/epichord-mlx-0.33.0"
export MLX_RS_METAL_PATH="$CARGO_TARGET_DIR/metal-jit"
dest="$root/crates/pmetal-gui/src-tauri/binaries/epichord"
cargo install --force --locked --root "$CARGO_TARGET_DIR/install" epichord-cli --version '=0.2.0'
mkdir -p "$dest/licenses"
cp "$here"/licenses/* "$dest/licenses/"
install -m 755 "$CARGO_TARGET_DIR/install/bin/epichord" "$dest/epichord"
install -m 644 "$MLX_RS_METAL_PATH/mlx.metallib" "$dest/mlx.metallib"
install -m 644 "$dest/mlx.metallib" "$CARGO_TARGET_DIR/install/bin/mlx.metallib"
linked=$(otool -L "$dest/epichord")
if grep -q 'libmlx.*dylib' <<<"$linked"; then
    echo 'Epichord must link MLX statically' >&2
    exit 1
fi
"$dest/epichord" --version
