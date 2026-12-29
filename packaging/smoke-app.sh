#!/bin/sh
# Run the desktop bundle outside the checkout, without a GUI session or user state.
set -eu

[ "$#" -ge 1 ] && [ "$#" -le 2 ] || {
    echo "Usage: $0 PMetal.app [extracted-cli-directory]" >&2
    exit 2
}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/pmetal-app.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
app="$tmp/Installed Apps/PMetal.app"
mkdir -p "$tmp/Installed Apps" "$tmp/home"
ditto "$1" "$app"

gui="$app/Contents/MacOS/pmetal-gui"
cli="$app/Contents/MacOS/pmetal"
resources="$app/Contents/Resources"
framework_mlx="$app/Contents/Frameworks/libpmetal_mlx.dylib"

[ -s "$resources/mlx.metallib" ] || { echo "Missing Contents/Resources/mlx.metallib" >&2; exit 1; }
if [ "$#" -eq 2 ]; then
    cmp "$resources/mlx.metallib" "$2/mlx.metallib"
fi

check_system_only_links() {
    exe="$1"
    lipo "$exe" -verify_arch arm64
    own_id=$(otool -arch arm64 -D "$exe" | sed -n '2p')
    links=$(otool -arch arm64 -L "$exe")
    printf '%s\n' "$links" | awk -v own="$own_id" '
        NR > 1 && $1 != own && $1 !~ /^\/(usr\/lib|System\/Library)\// {
            print "Unexpected dependency:", $0
            bad = 1
        }
        END {exit bad}
    '
}

check_shared_mlx_links() {
    exe="$1"
    lipo "$exe" -verify_arch arm64
    links=$(otool -arch arm64 -L "$exe")
    printf '%s\n' "$links" | awk '
        NR > 1 && $1 !~ /^\/(usr\/lib|System\/Library)\// && $1 != "@rpath/libpmetal_mlx.dylib" {
            print "Unexpected dependency:", $0
            bad = 1
        }
        END {exit bad}
    '
    rpaths=$(otool -arch arm64 -l "$exe" | awk '
        $1 == "cmd" && $2 == "LC_RPATH" { in_rpath = 1; next }
        in_rpath && $1 == "path" { print $2; in_rpath = 0 }
    ')
    if ! printf '%s\n' "$rpaths" | grep -Eq '^@(executable_path|loader_path)/\.\./Frameworks$'; then
        echo "Missing Frameworks LC_RPATH on $exe (got: $rpaths)" >&2
        exit 1
    fi
}

if [ -f "$framework_mlx" ]; then
    dylib_id=$(otool -arch arm64 -D "$framework_mlx" | sed -n '2p')
    if [ "$dylib_id" != "@rpath/libpmetal_mlx.dylib" ]; then
        echo "Expected @rpath/libpmetal_mlx.dylib install name, got $dylib_id" >&2
        exit 1
    fi
    check_system_only_links "$framework_mlx"
    check_shared_mlx_links "$gui"
    check_shared_mlx_links "$cli"
    check_system_only_links "$resources/epichord/epichord"
else
    if [ "$#" -eq 2 ]; then
        # Signing a nested executable may change its bytes. Compare the linker UUID.
        uuid() {
            xcrun dwarfdump --uuid "$1" | awk '$3 == "(arm64)" {print $2}'
        }
        expected=$(uuid "$2/pmetal")
        if [ -z "$expected" ] || [ "$(uuid "$cli")" != "$expected" ]; then
            echo "Desktop sidecar differs from the arm64 CLI release build" >&2
            exit 1
        fi
    fi
    for exe in "$gui" "$cli" "$resources/epichord/epichord"; do
        check_system_only_links "$exe"
    done
fi

cd "$tmp"
env -i HOME="$tmp/home" PATH=/usr/bin:/bin "$gui" --check-bundle
