#!/bin/sh
# Clean-environment smoke test for a release PMetal CLI tarball.
#
# Usage:
#   sh packaging/smoke.sh path/to/pmetal-cli-aarch64-apple-darwin.tar.gz

set -eu

TMP_DIR=""

die() {
    printf 'FAIL: %s\n' "$*" >&2
    exit 1
}

cleanup() {
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
}

trap cleanup EXIT INT TERM

if [ "$#" -ne 1 ]; then
    printf 'Usage: %s <pmetal-cli-tarball.tar.gz>\n' "$0" >&2
    exit 2
fi

TARBALL="$1"
[ -f "$TARBALL" ] || die "tarball not found: $TARBALL"

command -v tar >/dev/null 2>&1 || die "tar is required"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pmetal-smoke.XXXXXX")"
EXTRACT_DIR="${TMP_DIR}/extract"
EMPTY_HOME="${TMP_DIR}/home"
mkdir -p "$EXTRACT_DIR" "$EMPTY_HOME"

tar -xzf "$TARBALL" -C "$EXTRACT_DIR"

BIN="$(find "$EXTRACT_DIR" -type f -name pmetal | head -n 1)"
LIB="$(find "$EXTRACT_DIR" -type f -name mlx.metallib | head -n 1)"

[ -n "$BIN" ] || die "tarball does not contain pmetal binary"
[ -x "$BIN" ] || die "pmetal binary is not executable: $BIN"
[ -n "$LIB" ] || die "tarball does not contain mlx.metallib"
[ -s "$LIB" ] || die "mlx.metallib is empty: $LIB"

printf 'OK: found executable %s and non-empty %s\n' "$BIN" "$LIB"

# Run with an isolated, empty environment so dev caches or env vars cannot mask bugs.
VERSION_OUT="$(env -i HOME="$EMPTY_HOME" PATH="/usr/bin:/bin" "$BIN" --version)"
[ -n "$VERSION_OUT" ] || die "pmetal --version produced empty output"
printf 'OK: clean-env --version -> %s\n' "$VERSION_OUT"

# Check dynamic linkage for leaked developer or build-runner paths on macOS.
if command -v otool >/dev/null 2>&1; then
    LINK_OUT="$(otool -L "$BIN")"
    BAD_LINKS="$(printf '%s\n' "$LINK_OUT" | awk '
        NR == 1 { next }
        {
            path = $1
            if (path ~ /^\/Users\// || path ~ /^\/home\// || path ~ /^\/var\/folders\// ||
                path ~ /target\/(debug|release)/ || path ~ /^\/opt\/homebrew\//) {
                print path
            }
        }
    ')"
    if [ -n "$BAD_LINKS" ]; then
        printf 'FAIL: detected non-portable library linkage:\n%s\n' "$BAD_LINKS" >&2
        exit 1
    fi
    printf 'OK: otool -L found no dev/build path leaks\n'
else
    printf 'WARN: otool not available; skipped linkage check\n'
fi

printf 'PASS: smoke checks succeeded for %s\n' "$TARBALL"
