#!/bin/sh
# Clean-environment smoke test for a release PMetal CLI tarball.
#
# Usage:
#   sh packaging/smoke.sh path/to/pmetal-v0.10.0-aarch64-apple-darwin.tar.gz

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

BIN="$EXTRACT_DIR/pmetal"
LIB="$EXTRACT_DIR/mlx.metallib"
[ -f "$BIN" ] && [ ! -L "$BIN" ] || die "missing root-level pmetal"
[ -f "$LIB" ] && [ ! -L "$LIB" ] || die "missing root-level mlx.metallib"
[ -x "$BIN" ] || die "pmetal binary is not executable: $BIN"
[ -s "$LIB" ] || die "mlx.metallib is empty: $LIB"

printf 'OK: found executable %s and non-empty %s\n' "$BIN" "$LIB"

# Run with an isolated, empty environment so dev caches or env vars cannot mask bugs.
VERSION_OUT="$(env -i HOME="$EMPTY_HOME" PATH="/usr/bin:/bin" "$BIN" --version)"
[ -n "$VERSION_OUT" ] || die "pmetal --version produced empty output"
case "${TARBALL##*/}" in
    pmetal-v*-aarch64-apple-darwin.tar.gz)
        expected=${TARBALL##*/}
        expected=${expected#pmetal-v}
        expected=${expected%-aarch64-apple-darwin.tar.gz}
        actual=$(printf '%s\n' "$VERSION_OUT" | awk 'NR == 1 {print $2}')
        [ "$actual" = "$expected" ] || die "archive expects $expected, CLI reports $VERSION_OUT"
        ;;
esac
printf 'OK: clean-env --version -> %s\n' "$VERSION_OUT"

# A local build tree can mask a missing or stale copy in the archive.
env -i HOME="$EMPTY_HOME" PATH="/usr/bin:/bin" "$BIN" info --json > "$TMP_DIR/info.json"
python3 - "$LIB" "$TMP_DIR/info.json" <<'PYTHON'
import hashlib
import json
import sys
from pathlib import Path

library, report = map(Path, sys.argv[1:])
mlx = json.loads(report.read_text())["mlx"]
if not mlx["metallib"] or not library.samefile(mlx["metallib"]):
    sys.exit(f"FAIL: CLI selected {mlx['metallib']} instead of {library}")
if hashlib.sha256(library.read_bytes()).hexdigest() != mlx["metallib_sha256"]:
    sys.exit("FAIL: packaged mlx.metallib differs from the CLI build")
print("OK: CLI selected the matching packaged mlx.metallib")
PYTHON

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
