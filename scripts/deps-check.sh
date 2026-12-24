#!/usr/bin/env bash
# Report everything versioned in the repo that is behind upstream. Read-only:
# it changes no file, and exits 0 whatever it finds.
#
#   cargo     requirements behind the latest release (majors included) and
#             lockfile entries behind a compatible release, per workspace
#   bun       the GUI's JS dependencies and the pinned bun itself
#   MLX       the bridge's pin against the latest release and upstream main
#   Metal-cpp Apple header release used by the MLX build
#   Rust      rust-toolchain.toml against the latest stable
#   maturin   the pyproject floor against the latest release
#   actions   each pinned `uses:` in .github/workflows against the newest release
#   dups      crates that resolve to more than one version, per lockfile
#
# Needs network access, cargo-edit (`cargo upgrade`), bun, jq and curl.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

CARGO_DIRS=(. crates/pmetal-gui/src-tauri fuzz)

section() { printf '\n== %s\n' "$*"; }

section "cargo: requirements behind the latest release"
if cargo upgrade --version >/dev/null 2>&1; then
    for dir in "${CARGO_DIRS[@]}"; do
        echo "-- $dir"
        # --ignore-rust-version: without it, cargo upgrade proposes the newest
        # version whose declared rust-version fits the MSRV, which can be a
        # downgrade.
        cargo upgrade --manifest-path "$dir/Cargo.toml" --dry-run --incompatible \
            --ignore-rust-version --pinned allow 2>&1 |
            grep -vE '^ *(Checking|Updating)|aborting upgrade|Re-run with|^ *(latest|local):' || true
    done
else
    echo "cargo-edit is not installed: cargo install cargo-edit"
fi

section "cargo: lockfile entries behind a compatible release"
for dir in "${CARGO_DIRS[@]}"; do
    if ! report=$(cargo update --manifest-path "$dir/Cargo.toml" --dry-run --verbose 2>&1); then
        printf '%s\n' "-- $dir: update check failed" "$report" >&2
        continue
    fi
    out=$(grep -E '^ *(Updating|Unchanged|Adding|Removing|Downgrading) [a-z]' <<<"$report" |
        grep -v 'crates.io index' || true)
    updatable=$(grep -Ec '^ *(Updating|Adding|Removing|Downgrading) ' <<<"$out" || true)
    held=$(grep 'Unchanged' <<<"$out" || true)
    echo "-- $dir: $updatable updatable by \`cargo update\`"
    if [[ -n $held ]]; then
        echo "   held back by an upstream requirement (cargo update -p NAME --precise VERSION --dry-run names it):"
        awk '{ sub(/^ */, "   "); print }' <<<"$held"
    fi
done

section "bun"
(
    cd crates/pmetal-gui || exit
    pinned=$(jq -r '.packageManager' package.json)
    latest=$(curl -fsSL https://registry.npmjs.org/bun/latest | jq -r .version)
    echo "packageManager: $pinned, latest bun: $latest"
    bun outdated 2>&1 || true
)

section "MLX"
pin=$(sed -nE 's/^const BUNDLED_MLX_GIT_TAG: &str = "([^"]+)";/\1/p' crates/pmetal-runtime/build.rs)
refs=$(git ls-remote https://github.com/ml-explore/mlx.git refs/heads/main 'refs/tags/v*')
main_sha=$(awk '$2 == "refs/heads/main" { print $1 }' <<<"$refs")
latest_tag=$(awk '$2 !~ /\^\{\}$/ && $2 ~ /^refs\/tags\/v[0-9.]+$/ { sub("refs/tags/", "", $2); print $2 }' <<<"$refs" |
    sort -V | tail -1)
latest_tag_sha=$(awk -v t="refs/tags/$latest_tag^{}" -v l="refs/tags/$latest_tag" \
    '$2 == t { peeled = $1 } $2 == l { plain = $1 } END { print peeled ? peeled : plain }' <<<"$refs")
echo "pinned:         $pin"
echo "latest release: $latest_tag ($latest_tag_sha)"
echo "main:           $main_sha"
if [[ -z "$pin" || -z "$latest_tag_sha" ]]; then
    echo "could not resolve MLX revisions"
elif [[ $pin == "$main_sha" || $pin == "$latest_tag" || $pin == "$latest_tag_sha" ]]; then
    echo "up to date"
else
    echo "behind: compare https://github.com/ml-explore/mlx/compare/$pin...main"
fi

section "Metal-cpp"
pin=$(sed -nE 's|.*apple/metal-cpp/tar.gz/([0-9a-f]{40})$|\1|p' crates/pmetal-runtime/cmake/CMakeLists.txt)
refs=$(git ls-remote --tags https://github.com/apple/metal-cpp.git 'refs/tags/release/metal-cpp_macOS*')
latest=$(awk '$2 !~ /\^\{\}$/ { print $2 }' <<<"$refs" |
    sed -nE 's|^refs/tags/release/metal-cpp_macOS([0-9.]+)_iOS[0-9.]+$|\1|p' | sort -V | tail -1)
sha=$(awk -v tag="refs/tags/release/metal-cpp_macOS${latest}_iOS" '
    index($2, tag) == 1 { if ($2 ~ /\^\{\}$/) peeled=$1; else plain=$1 }
    END { print peeled ? peeled : plain }' <<<"$refs")
echo "pinned:         $pin"
echo "latest release: $latest ($sha)"
if [[ -z "$sha" || -z "$pin" ]]; then
    echo "could not resolve Metal-cpp revisions"
elif [[ $pin == "$sha" ]]; then
    echo "up to date"
else
    echo "behind: compare https://github.com/apple/metal-cpp/compare/$pin...$sha"
fi

section "Rust toolchain"
pinned=$(sed -nE 's/^channel = "([^"]+)"/\1/p' rust-toolchain.toml)
stable=$(curl -fsSL https://static.rust-lang.org/dist/channel-rust-stable.toml |
    awk '/^\[pkg.rustc\]/ { f = 1 } f && /^version/ { print $3; exit }' | tr -d '"')
echo "rust-toolchain.toml: $pinned, latest stable: $stable"
msrv=$(sed -nE 's/^rust-version = "([^"]+)"/\1/p' Cargo.toml)
echo "workspace rust-version (MSRV): $msrv"

section "maturin"
floor=$(sed -nE 's/.*"maturin>=([0-9.]+),.*/\1/p' crates/pmetal-py/pyproject.toml)
latest=$(curl -fsSL https://pypi.org/pypi/maturin/json | jq -r .info.version)
echo "pyproject floor: $floor, latest: $latest"

section "GitHub Actions (pinned by commit; the comment names the release)"
grep -rhoE 'uses: *[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40} # [A-Za-z0-9_.-]+' .github/workflows .github/actions |
    sed -E 's/uses: *//; s/ # / /' | sort -u | while read -r pinned version; do
    action=${pinned%@*}
    sha=${pinned#*@}
    refs=$(git ls-remote "https://github.com/$action.git" 2>/dev/null)
    if [[ $version =~ ^v[0-9] ]]; then
        newest=$(awk '{ sub("refs/tags/", "", $2); sub(/\^\{\}$/, "", $2); print $2 }' <<<"$refs" |
            grep -E '^v[0-9]+(\.[0-9]+)+$' | sort -V | tail -1)
        flag=""
        [[ -n $newest && $version != "$newest" ]] && flag="  <- behind"
        printf '%-40s %-10s newest: %s%s\n' "$action" "$version" "${newest:-?}" "$flag"
    else
        # A branch (dtolnay/rust-toolchain's stable and nightly).
        head=$(awk -v r="refs/heads/$version" '$2 == r { print $1 }' <<<"$refs")
        flag=""
        [[ -n $head && $head != "$sha" ]] && flag="  <- branch has moved"
        printf '%-40s %-10s pinned %.12s, branch head %.12s%s\n' "$action" "$version" "$sha" "${head:-?}" "$flag"
    fi
done

# Counted in what macOS actually builds (all features), not in Cargo.lock:
# the lockfile also lists every optional dependency and every other
# platform's, none of which is compiled here.
section "duplicate crate versions (distinct versions per crate name, macOS build graph)"
for dir in "${CARGO_DIRS[@]}"; do
    if ! tree=$(cargo tree --locked --manifest-path "$dir/Cargo.toml" --duplicates --all-features \
        --target aarch64-apple-darwin -e normal,build,dev --prefix none); then
        echo "-- $dir: dependency tree unavailable" >&2
        continue
    fi
    printf '%s\n' "$tree" |
        awk '/^[A-Za-z0-9_-]+ v[0-9]/ { print $1, $2 }' | sort -u |
        awk -v d="$dir" '{ c[$1]++ } END {
            for (k in c) if (c[k] > 1) { crates++; extra += c[k] - 1 }
            printf "-- %s: %d crates with more than one version (%d extra versions)\n", d, crates, extra
        }'
done
echo "   list them with: cargo tree --duplicates --target aarch64-apple-darwin [--manifest-path DIR/Cargo.toml]"
