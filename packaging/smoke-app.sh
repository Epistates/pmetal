#!/bin/sh
# Run the desktop bundle outside the checkout, without a GUI session or user state.
set -eu

[ "$#" -eq 2 ] || { echo "Usage: $0 PMetal.app extracted-cli-directory" >&2; exit 2; }
tmp=$(mktemp -d "${TMPDIR:-/tmp}/pmetal-app.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
app="$tmp/Installed Apps/PMetal.app"
mkdir -p "$tmp/Installed Apps" "$tmp/home"
ditto "$1" "$app"

gui="$app/Contents/MacOS/pmetal-gui"
cli="$app/Contents/MacOS/pmetal"
resources="$app/Contents/Resources"
cmp "$resources/mlx.metallib" "$2/mlx.metallib"

# Signing a nested executable may change its bytes. Compare the linker UUID.
uuid() {
    xcrun dwarfdump --uuid "$1" | awk '$3 == "(arm64)" {print $2}'
}
expected=$(uuid "$2/pmetal")
if [ -z "$expected" ] || [ "$(uuid "$cli")" != "$expected" ]; then
    echo "Desktop sidecar differs from the arm64 CLI release build" >&2
    exit 1
fi

for exe in "$gui" "$cli" "$resources/epichord/epichord"; do
    lipo "$exe" -verify_arch arm64
    links=$(otool -arch arm64 -L "$exe")
    printf '%s\n' "$links" | awk '
        NR > 1 && $1 !~ /^\/(usr\/lib|System\/Library)\// {
            print "Unexpected dependency:", $0
            bad = 1
        }
        END {exit bad}
    '
done

cd "$tmp"
env -i HOME="$tmp/home" PATH=/usr/bin:/bin "$gui" --check-bundle
