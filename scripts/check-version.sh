#!/usr/bin/env bash
# Verify all workspace, GUI, Python, changelog, and optional release tag versions match.
set -euo pipefail
cd "$(dirname "$0")/.."

TAG=""
while (($# > 0)); do
    case "$1" in
        --tag)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo "FAIL: --tag requires a non-empty value" >&2
                exit 1
            fi
            TAG="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

WS_VER=$(awk -F'"' '/^version = / { print $2; exit }' Cargo.toml)
if [[ -z "$WS_VER" ]]; then
    echo "FAIL: could not read workspace version from Cargo.toml" >&2
    exit 1
fi
echo "Workspace version: $WS_VER"

ERRORS=0

# Cargo dependency examples track the workspace major.minor release.
# Keep historical migration notes and model version numbers out of the check.
if ! awk -v series="${WS_VER%.*}" '
    match($0, /pmetal(-[a-z]+)* = (\{ version = )?"[0-9]+\.[0-9]+"/) {
        split(substr($0, RSTART, RLENGTH), fields, "\"")
        if (fields[2] != series) {
            print "FAIL: " FILENAME ":" FNR " expects PMetal " series
            failed = 1
        }
    }
    END { exit failed }
' crates/*/README.md crates/pmetal/src/lib.rs docs/sdk/*.md docs/configuration/*.md; then
    ERRORS=$((ERRORS + 1))
fi

if ! grep -q '^version\.workspace = true$' crates/pmetal-py/Cargo.toml; then
    echo "FAIL: crates/pmetal-py/Cargo.toml does not use version.workspace = true"
    ERRORS=$((ERRORS + 1))
fi

GUI_VER=$(awk -F'"' '/^version = / { print $2; exit }' crates/pmetal-gui/src-tauri/Cargo.toml)
if [[ "$GUI_VER" != "$WS_VER" ]]; then
    echo "FAIL: crates/pmetal-gui/src-tauri/Cargo.toml version = \"$GUI_VER\" (expected \"$WS_VER\")"
    ERRORS=$((ERRORS + 1))
fi

GUI_PACKAGE_VER=$(jq -r '.version // empty' crates/pmetal-gui/package.json)
if [[ "$GUI_PACKAGE_VER" != "$WS_VER" ]]; then
    echo "FAIL: crates/pmetal-gui/package.json version = \"$GUI_PACKAGE_VER\" (expected \"$WS_VER\")"
    ERRORS=$((ERRORS + 1))
fi

GUI_TAURI_CONF_VER=$(jq -r '.version // empty' crates/pmetal-gui/src-tauri/tauri.conf.json)
if [[ "$GUI_TAURI_CONF_VER" != "$WS_VER" ]]; then
    echo "FAIL: crates/pmetal-gui/src-tauri/tauri.conf.json version = \"$GUI_TAURI_CONF_VER\" (expected \"$WS_VER\")"
    ERRORS=$((ERRORS + 1))
fi

FFI_VER=$(awk -F'"' '/^version = / { print $2; exit }' crates/pmetal-ffi/Cargo.toml)
if [[ "$FFI_VER" != "$WS_VER" ]]; then
    echo "FAIL: crates/pmetal-ffi/Cargo.toml version = \"$FFI_VER\" (expected \"$WS_VER\")"
    ERRORS=$((ERRORS + 1))
fi

NODE_VER=$(jq -r '.version // empty' crates/pmetal-node/package.json)
if [[ "$NODE_VER" != "$WS_VER" ]]; then
    echo "FAIL: crates/pmetal-node/package.json version = \"$NODE_VER\" (expected \"$WS_VER\")"
    ERRORS=$((ERRORS + 1))
fi

if ! grep -qF "[$WS_VER]" CHANGELOG.md; then
    echo "FAIL: CHANGELOG.md missing entry for [$WS_VER]"
    ERRORS=$((ERRORS + 1))
fi

if [[ -n "$TAG" ]]; then
    TAG_VER="${TAG#v}"
    if [[ "$TAG_VER" != "$WS_VER" ]]; then
        echo "FAIL: release tag \"$TAG\" ($TAG_VER) does not match workspace version \"$WS_VER\""
        ERRORS=$((ERRORS + 1))
    fi
fi

if ((ERRORS > 0)); then
    echo "FAIL: $ERRORS version inconsistencies found"
    exit 1
fi

echo "All versions consistent"
