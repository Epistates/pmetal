#!/usr/bin/env bash
# Build PMetal.xcframework (static native libpmetal_ffi.a + C headers) and stage
# its matching mlx.metallib + SHA-256 digest into crates/pmetal-ffi/build/.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FFI_DIR="$ROOT/crates/pmetal-ffi"
OUT_DIR="$FFI_DIR/build"
TRIPLE="${PMETAL_FFI_TARGET:-aarch64-apple-darwin}"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"

echo "Building pmetal-ffi staticlib ($TRIPLE, --features native, static MLX)..."
PMETAL_MLX_STATIC=1 \
    cargo build --locked --release \
    --manifest-path "$FFI_DIR/Cargo.toml" \
    --target "$TRIPLE" \
    --features native \
    --lib

STATIC_LIB="$TARGET_DIR/$TRIPLE/release/libpmetal_ffi.a"
if [[ ! -f "$STATIC_LIB" ]]; then
    echo "ERROR: missing built static library at $STATIC_LIB" >&2
    exit 1
fi

rm -rf "$OUT_DIR/PMetal.xcframework"
mkdir -p "$OUT_DIR"

xcodebuild -create-xcframework \
    -library "$STATIC_LIB" \
    -headers "$FFI_DIR/include" \
    -output "$OUT_DIR/PMetal.xcframework"

# Stage matching mlx.metallib from the build's MLX prefix or runtime OUT_DIR.
METALLIB=""
PREFIX_DIR="${PMETAL_MLX_PREFIX:-$TARGET_DIR/mlx-prefix}"
if [[ -d "$PREFIX_DIR" ]]; then
    METALLIB=$(find "$PREFIX_DIR" -name mlx.metallib -type f -print0 2>/dev/null \
        | xargs -0 ls -t 2>/dev/null | head -n 1 || true)
fi
if [[ -z "$METALLIB" ]]; then
    METALLIB=$(find "$TARGET_DIR/$TRIPLE/release/build/pmetal-runtime" "$TARGET_DIR/$TRIPLE/release/build" -maxdepth 4 -name mlx.metallib -type f -print0 2>/dev/null \
        | xargs -0 ls -t 2>/dev/null | head -n 1 || true)
fi
if [[ -z "$METALLIB" || ! -f "$METALLIB" ]]; then
    echo "ERROR: could not locate matching mlx.metallib under $PREFIX_DIR or $TARGET_DIR" >&2
    exit 1
fi
cp "$METALLIB" "$OUT_DIR/mlx.metallib"
(cd "$OUT_DIR" && shasum -a 256 mlx.metallib > mlx.metallib.sha256)

if [[ -n "${PMETAL_CODESIGN_IDENTITY:-}" ]]; then
    echo "Signing PMetal.xcframework with $PMETAL_CODESIGN_IDENTITY..."
    codesign --force --verify --timestamp --sign "$PMETAL_CODESIGN_IDENTITY" "$OUT_DIR/PMetal.xcframework"
    codesign --verify --strict "$OUT_DIR/PMetal.xcframework"
fi

echo "Built $OUT_DIR/PMetal.xcframework and staged $OUT_DIR/mlx.metallib"
