#!/bin/sh
# PMetal CLI installer (POSIX sh, HTTPS-only, SHA-256 verified, atomic install).
#
# Usage:
#   sh install.sh [--version <tag>] [--prefix <dir>] [--dry-run] [--help]
#
# Installs `pmetal` and `mlx.metallib` atomically into `<prefix>/bin/`
# (default: `$HOME/.local/bin/`).

set -eu

REPO="epistates/pmetal"
DEFAULT_PREFIX="${HOME:-/tmp}/.local"
PREFIX="$DEFAULT_PREFIX"
VERSION="latest"
DRY_RUN=0
TMP_DIR=""
STAGE_BIN=""
STAGE_LIB=""

usage() {
    cat <<'EOF'
Install PMetal CLI for macOS (Apple Silicon).

Usage:
  install.sh [--version <vX.Y.Z|latest>] [--prefix <dir>] [--dry-run] [--help]

Options:
  --version <ver>   Release tag to install (default: latest)
  --prefix <dir>    Installation prefix (default: $HOME/.local; installs to <dir>/bin)
  --dry-run         Print download URLs and target paths without changing anything
  --help            Show this help text
EOF
}

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

cleanup() {
    if [ -n "$STAGE_BIN" ] && [ -e "$STAGE_BIN" ]; then
        rm -f "$STAGE_BIN"
    fi
    if [ -n "$STAGE_LIB" ] && [ -e "$STAGE_LIB" ]; then
        rm -f "$STAGE_LIB"
    fi
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
}

trap cleanup EXIT INT TERM

while [ "$#" -gt 0 ]; do
    case "$1" in
        --version)
            [ "$#" -ge 2 ] || die "--version requires a value"
            VERSION="$2"
            shift 2
            ;;
        --prefix)
            [ "$#" -ge 2 ] || die "--prefix requires a value"
            PREFIX="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1 (try --help)"
            ;;
    esac
done

[ -n "$PREFIX" ] || die "--prefix must not be empty"

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
    die "PMetal requires macOS on Apple Silicon (Darwin/arm64), detected ${OS}/${ARCH}"
fi

# Resolve latest once, from its checksum manifest. The archive download
# then uses a version-specific URL even if another release appears mid-install.
if [ "$VERSION" = latest ]; then
    SUMS_URL="https://github.com/${REPO}/releases/latest/download/SHA256SUMS"
    TAG="<tag-from-SHA256SUMS>"
else
    case "$VERSION" in *[!v0-9.]*) die "invalid release tag" ;; esac
    printf '%s' "$VERSION" | grep -Eq '^v[0-9]+[.][0-9]+[.][0-9]+$' || die "expected --version vX.Y.Z or latest"
    TAG="$VERSION"
    SUMS_URL="https://github.com/${REPO}/releases/download/${TAG}/SHA256SUMS"
fi
BIN_DIR="${PREFIX}/bin"

if [ "$DRY_RUN" -eq 1 ]; then
    printf 'Dry run (no downloads or filesystem writes):\n'
    printf '  platform:   %s/%s\n' "$OS" "$ARCH"
    printf '  tarball:    %s\n' "https://github.com/${REPO}/releases/download/${TAG}/pmetal-${TAG}-aarch64-apple-darwin.tar.gz"
    printf '  checksums:  %s\n' "$SUMS_URL"
    printf '  install_to: %s/pmetal\n' "$BIN_DIR"
    printf '  metallib:   %s/mlx.metallib\n' "$BIN_DIR"
    exit 0
fi

command -v curl >/dev/null 2>&1 || die "curl is required but not installed"
command -v tar >/dev/null 2>&1 || die "tar is required but not installed"

if command -v shasum >/dev/null 2>&1; then
    HASH_TOOL="shasum"
elif command -v sha256sum >/dev/null 2>&1; then
    HASH_TOOL="sha256sum"
else
    die "shasum or sha256sum is required for SHA-256 verification"
fi

compute_sha256() {
    if [ "$HASH_TOOL" = "shasum" ]; then
        shasum -a 256 "$1" | awk '{ print $1 }'
    else
        sha256sum "$1" | awk '{ print $1 }'
    fi
}

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pmetal-install.XXXXXX")"
SUMS="${TMP_DIR}/SHA256SUMS"
EXTRACT_DIR="${TMP_DIR}/extract"

printf 'Downloading %s ...\n' "$SUMS_URL"
curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fSL "$SUMS_URL" -o "$SUMS"

# sha256sum emits ./name for the workflow's ./*.tar.gz glob. Ignore
# desktop bundles, wheels and unrelated entries. Reject ambiguous manifests.
ENTRY="$(awk '
    NF == 2 {
        name = $2
        sub(/^[*]/, "", name)
        if (index(name, "./") == 1) name = substr(name, 3)
        if (name ~ /^pmetal-v[0-9]+[.][0-9]+[.][0-9]+-aarch64-apple-darwin[.]tar[.]gz$/) {
            count++
            if (length($1) == 64 && $1 ~ /^[0-9a-fA-F]+$/) print tolower($1), name
        }
    }
    END { if (count != 1) exit 1 }
' "$SUMS")" || die "expected exactly one PMetal CLI archive in SHA256SUMS"
[ -n "$ENTRY" ] || die "invalid SHA-256 in SHA256SUMS"
EXPECTED_SHA=${ENTRY%% *}
ASSET=${ENTRY#* }
TAG=${ASSET#pmetal-}
TAG=${TAG%-aarch64-apple-darwin.tar.gz}
[ "$VERSION" = latest ] || [ "$TAG" = "$VERSION" ] || die "archive tag $TAG does not match $VERSION"
ARCHIVE="${TMP_DIR}/${ASSET}"
TARBALL_URL="https://github.com/${REPO}/releases/download/${TAG}/${ASSET}"
printf 'Downloading %s ...\n' "$TARBALL_URL"
curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fSL "$TARBALL_URL" -o "$ARCHIVE"
ACTUAL_SHA="$(compute_sha256 "$ARCHIVE")"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    die "SHA-256 mismatch for ${ASSET}: expected ${EXPECTED_SHA}, got ${ACTUAL_SHA}"
fi
printf 'Verified SHA-256: %s\n' "$ACTUAL_SHA"

mkdir -p "$EXTRACT_DIR"
tar -xzf "$ARCHIVE" -C "$EXTRACT_DIR" pmetal mlx.metallib
BIN_SRC="$EXTRACT_DIR/pmetal"
LIB_SRC="$EXTRACT_DIR/mlx.metallib"
for file in "$BIN_SRC" "$LIB_SRC"; do
    [ -f "$file" ] && [ ! -L "$file" ] && [ -s "$file" ] || die "invalid archive member: ${file##*/}"
done

mkdir -p "$BIN_DIR"

# Stage inside BIN_DIR so rename(2) is atomic on the same filesystem.
STAGE_BIN="$(mktemp "${BIN_DIR}/.pmetal.XXXXXX")"
STAGE_LIB="$(mktemp "${BIN_DIR}/.mlx.metallib.XXXXXX")"
cp "$BIN_SRC" "$STAGE_BIN"
cp "$LIB_SRC" "$STAGE_LIB"
chmod 0755 "$STAGE_BIN"
chmod 0644 "$STAGE_LIB"
mv -f "$STAGE_LIB" "${BIN_DIR}/mlx.metallib"
mv -f "$STAGE_BIN" "${BIN_DIR}/pmetal"

printf 'Installed PMetal to %s/pmetal\n' "$BIN_DIR"
printf 'Installed Metal library to %s/mlx.metallib\n' "$BIN_DIR"

case ":${PATH:-}:" in
    *":${BIN_DIR}:"*) ;;
    *)
        # shellcheck disable=SC2016
        printf '\nNote: %s is not on your PATH. Add:\n  export PATH="%s:$PATH"\n' "$BIN_DIR" "$BIN_DIR"
        ;;
esac
