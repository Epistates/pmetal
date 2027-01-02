#!/usr/bin/env bash
# Offline Apple9 (M4) & Apple10 (M5) Metal device translation verifier.
#
# Translates PMetal's compiled Metal 3 (`pmetal_kernels.metallib`) and Metal 4.1
# (`pmetal_kernels_metal4.metallib`) AIR libraries to native Apple GPU machine
# code via `metal-tt` without requiring M5 hardware on the runner.
#
# Enforces four strict invariants for every (library, target_arch) pair:
#   1. `metal-tt` exits 0 (using regular-file log capture to avoid pipe hangs).
#   2. Zero `Max Unstruct ID` warnings in translator output (Xcode 27.2 silent
#      control-flow overflow guard).
#   3. `metal-lipo device.metallib -archs` contains the exact requested arch.
#   4. `metal-objdump --build-table=pipeline device.metallib` reports a compute
#      pipeline entry for 100% of kernel symbols in `metal-objdump --syms`.
#
# Usage:
#   scripts/verify_metal_tt.sh [--build] [--metal3 PATH] [--metal4 PATH] [--archs "arch1 arch2"]
#
# Environment overrides:
#   METAL_TOOLS          Explicit Metal toolchain bin directory (bypasses xcrun/cryptex probe)
#   PMETAL_VERIFY_ARCHS  Space-separated list of applegpu_* architectures to translate
#   PMETAL_TARGET_OS     macOS target version for `metal-tt` (default: auto 27.0 or 26.2)

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DO_BUILD=0
METAL3_LIB=""
METAL4_LIB=""
CUSTOM_ARCHS="${PMETAL_VERIFY_ARCHS:-}"
TARGET_OS="${PMETAL_TARGET_OS:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build)
            DO_BUILD=1
            shift
            ;;
        --metal3)
            METAL3_LIB="$2"
            shift 2
            ;;
        --metal4)
            METAL4_LIB="$2"
            shift 2
            ;;
        --archs)
            CUSTOM_ARCHS="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,24p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

# Guard against inherited CLT SDKROOT poisoning Xcode tools.
if [[ -n "${SDKROOT:-}" ]]; then
    XCODE_SDK="$(env -u SDKROOT xcrun --sdk macosx --show-sdk-path 2>/dev/null || true)"
    if [[ -n "$XCODE_SDK" && "$SDKROOT" != "$XCODE_SDK" ]]; then
        echo "WARN: SDKROOT ($SDKROOT) diverges from Xcode SDK ($XCODE_SDK); unsetting SDKROOT for metal-tt verification" >&2
        unset SDKROOT
    fi
fi

# Resolve a single, consistent Apple Metal toolchain bin directory using
# `InstalledDir:` from `xcrun metal --version` (or an unambiguous Xcode
# major.minor cryptex mount). Never mix forwarding stubs with cryptex binaries.
resolve_metal_bin_dir() {
    if [[ -n "${METAL_TOOLS:-}" ]]; then
        local dir="${METAL_TOOLS%/}"
        if [[ -x "$dir/metal" && -x "$dir/metal-tt" ]]; then
            printf '%s\n' "$dir"
            return 0
        fi
        echo "ERROR: METAL_TOOLS=$dir does not contain executable metal and metal-tt" >&2
        return 1
    fi

    local info=""
    if info="$(xcrun -sdk macosx metal --version 2>&1)"; then
        local installed_dir
        installed_dir="$(printf '%s\n' "$info" | sed -n 's/^InstalledDir: //p' | head -n 1)"
        if [[ -n "$installed_dir" && -x "$installed_dir/metal" && -x "$installed_dir/metal-tt" ]]; then
            printf '%s\n' "$installed_dir"
            return 0
        fi
    fi

    local xcode_ver
    xcode_ver="$(xcodebuild -version 2>/dev/null | awk -F '[ .]' '/^Xcode / {print $2 "." $3; exit}')"
    if [[ -z "$xcode_ver" ]]; then
        echo "ERROR: Could not determine active Xcode version and xcrun metal failed" >&2
        return 1
    fi

    local found=""
    local candidate
    for candidate in \
        /private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v"${xcode_ver}".*/Metal.xctoolchain/usr/metal/current/bin \
        /private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v"${xcode_ver}".*/Metal.xctoolchain/usr/bin; do
        [[ -x "$candidate/metal" && -x "$candidate/metal-tt" ]] || continue
        local canon
        canon="$(cd "$candidate" && pwd -P)"
        if [[ -n "$found" && "$found" != "$canon" ]]; then
            echo "ERROR: Ambiguous MetalToolchain cryptex mounts for Xcode ${xcode_ver} ($found vs $canon). Set METAL_TOOLS explicitly." >&2
            return 1
        fi
        found="$canon"
    done

    if [[ -n "$found" ]]; then
        printf '%s\n' "$found"
        return 0
    fi

    echo "ERROR: No Metal toolchain found for Xcode ${xcode_ver}." >&2
    return 1
}

METAL_BIN="$(resolve_metal_bin_dir)"
METAL="$METAL_BIN/metal"
METAL_TT="$METAL_BIN/metal-tt"
METAL_NT="$METAL_BIN/metal-nt"
METAL_LIPO="$METAL_BIN/metal-lipo"
METAL_OBJDUMP="$METAL_BIN/metal-objdump"

for tool in "$METAL" "$METAL_TT" "$METAL_NT" "$METAL_LIPO" "$METAL_OBJDUMP"; do
    if [[ ! -x "$tool" ]]; then
        echo "ERROR: Required Metal tool missing or not executable: $tool" >&2
        exit 1
    fi
done

SDK_VER="$(xcrun -sdk macosx --show-sdk-version 2>/dev/null || echo "26.2")"
if [[ -z "$TARGET_OS" ]]; then
    SDK_MAJOR="${SDK_VER%%.*}"
    if [[ "$SDK_MAJOR" -ge 27 ]]; then
        TARGET_OS="27.0"
    else
        TARGET_OS="26.2"
    fi
fi

echo "=== PMetal Offline metal-tt Verification ==="
echo "Toolchain bin : $METAL_BIN"
echo "Compiler      : $("$METAL" --version 2>&1 | head -n 1)"
echo "macOS SDK     : $SDK_VER (translation target: air64-apple-macos${TARGET_OS})"

find_latest_metallib() {
    local filename="$1"
    local best=""
    local best_mtime=0
    while IFS= read -r -d '' f; do
        [[ -s "$f" ]] || continue
        local mt
        mt="$(stat -f '%m' "$f" 2>/dev/null || echo 0)"
        if [[ "$mt" -gt "$best_mtime" ]]; then
            best="$f"
            best_mtime="$mt"
        fi
    done < <(find "$ROOT_DIR/target" -type f -name "$filename" -print0 2>/dev/null)
    printf '%s' "$best"
}

if [[ "$DO_BUILD" -eq 1 ]]; then
    echo "Building pmetal-metal shaders..."
    (cd "$ROOT_DIR" && cargo build --profile ci --lib -p pmetal-metal)
fi

if [[ -z "$METAL3_LIB" ]]; then
    METAL3_LIB="$(find_latest_metallib "pmetal_kernels.metallib")"
fi
if [[ -z "$METAL4_LIB" ]]; then
    METAL4_LIB="$(find_latest_metallib "pmetal_kernels_metal4.metallib")"
fi

if [[ -z "$METAL3_LIB" || ! -s "$METAL3_LIB" ]]; then
    echo "No compiled pmetal_kernels.metallib found under target/; building pmetal-metal..."
    (cd "$ROOT_DIR" && cargo build --profile ci --lib -p pmetal-metal)
    METAL3_LIB="$(find_latest_metallib "pmetal_kernels.metallib")"
    METAL4_LIB="$(find_latest_metallib "pmetal_kernels_metal4.metallib")"
fi

if [[ -z "$METAL3_LIB" || ! -s "$METAL3_LIB" ]]; then
    echo "ERROR: Could not locate non-empty pmetal_kernels.metallib" >&2
    exit 1
fi

# Discover available Apple9 (M4 = g16*) and Apple10 (M5 = g17*) GPU architectures
# directly from the active Metal toolchain's `metal-nt`.
discover_target_archs() {
    local os_ver="$1"
    local avail
    avail="$("$METAL_NT" -available-archs macos "$os_ver" 2>/dev/null || "$METAL_NT" -archs 2>/dev/null || true)"
    local picked=()
    local candidate
    for candidate in applegpu_g16s applegpu_g16g applegpu_g17g applegpu_g17s applegpu_g17d; do
        if [[ " ${avail} " == *" ${candidate} "* ]]; then
            picked+=("$candidate")
        fi
    done
    if [[ "${#picked[@]}" -eq 0 ]]; then
        local tok
        for tok in $avail; do
            case "$tok" in
                applegpu_g16*|applegpu_g17*) picked+=("$tok") ;;
            esac
        done
    fi
    printf '%s\n' "${picked[*]:-}"
}

if [[ -n "$CUSTOM_ARCHS" ]]; then
    TARGET_ARCHS="$CUSTOM_ARCHS"
else
    TARGET_ARCHS="$(discover_target_archs "$TARGET_OS")"
fi

if [[ -z "$TARGET_ARCHS" ]]; then
    echo "ERROR: Could not discover any Apple9 (g16*) or Apple10 (g17*) architectures from $METAL_NT" >&2
    exit 1
fi

# Check whether a Metal 3 kernel uses function constants `QUANT_M_TILE` (index 2)
# and `QUANT_X_F16` (index 3) and therefore requires specialization in `pipelines.mtlp-json`.
needs_v2_fc_specialization() {
    local fn="$1"
    case "$fn" in
        v2_q512_*|v2_k4_*|v2_multi3_*|v2_swiglu_simt_*|v2_m3_*)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

# Check whether a Metal 4 kernel uses `mpp::tensor_ops::matmul2d` over
# `execution_simdgroups<4>` and therefore requires `[128, 1, 1]` threadgroup size.
needs_tg_128() {
    local fn="$1"
    case "$fn" in
        dw_gemm_accum_metal4|matmul_*_metal4|quant_matmul_*_metal4)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/pmetal-metal-tt.XXXXXX")"
trap 'rm -rf "$TMP_ROOT"' EXIT

PASS_COUNT=0
FAIL_COUNT=0

verify_one() {
    local label="$1"
    local src_lib="$2"
    local os_ver="$3"
    local arch="$4"

    local workdir="$TMP_ROOT/${label}_${arch}"
    mkdir -p "$workdir"
    cp "$src_lib" "$workdir/compiler.metallib"

    local syms_out="$workdir/syms.txt"
    "$METAL_OBJDUMP" --syms "$workdir/compiler.metallib" > "$syms_out"

    # Extract every exported kernel name from FUNCTION_LIST entries.
    local funcs=()
    while IFS= read -r fn; do
        [[ -n "$fn" ]] && funcs+=("$fn")
    done < <(awk '/FUNCTION_LIST[[:space:]]+[A-Za-z0-9_]+/ { for (i = 1; i <= NF; i++) if ($i == "FUNCTION_LIST" && i + 1 <= NF) print $(i + 1) }' "$syms_out" | sort -u)

    local expected_count="${#funcs[@]}"
    if [[ "$expected_count" -eq 0 ]]; then
        echo "FAIL [$label / $arch]: zero FUNCTION_LIST entries found in $src_lib" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
        return 1
    fi

    # Build pipelines.mtlp-json listing every compute kernel in the metallib.
    # When `SKIP_V2_FC=1` (production Metal 3 metallib whose `v2_*` kernels carry
    # runtime function constants 2 & 3 — affected by an Apple `applegpu-nt` bug
    # on multi-entry `specialized_functions` in a linked metallib), those 53
    # kernels are verified in the companion `pmetal_direct_v2` pass compiled with
    # `-DPMETAL_OFFLINE_TT_CONSTANTS`.
    local manifest="$workdir/pipelines.mtlp-json"
    local active_funcs=()
    for fn in "${funcs[@]}"; do
        if [[ "${SKIP_V2_FC:-0}" -eq 1 ]] && needs_v2_fc_specialization "$fn"; then
            continue
        fi
        active_funcs+=("$fn")
    done
    expected_count="${#active_funcs[@]}"
    if [[ "$expected_count" -eq 0 ]]; then
        echo "FAIL [$label / $arch]: zero active compute kernels after filtering" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
        return 1
    fi

    {
        printf '{\n'
        printf '  "libraries": {\n'
        printf '    "paths": [{ "label": "Compiler", "path": "./compiler.metallib" }]\n'
        printf '  },\n'
        printf '  "pipelines": {\n'
        printf '    "compute_pipelines": [\n'
        local idx=0
        for fn in "${active_funcs[@]}"; do
            idx=$((idx + 1))
            local comma=","
            if [[ "$idx" -eq "$expected_count" ]]; then
                comma=""
            fi
            if needs_tg_128 "$fn"; then
                printf '      { "compute_function": "alias:Compiler#%s", "required_threads_per_threadgroup": [128, 1, 1] }%s\n' "$fn" "$comma"
            else
                printf '      { "compute_function": "alias:Compiler#%s" }%s\n' "$fn" "$comma"
            fi
        done
        printf '    ]\n'
        printf '  }\n'
        printf '}\n'
    } > "$manifest"

    local log_file="$workdir/metal_tt.log"
    local device_lib="$workdir/device.metallib"

    # Redirect directly to a regular file to avoid pipe backpressure hangs.
    local status=0
    (
        cd "$workdir"
        "$METAL_TT" \
            -target "air64-apple-macos${os_ver}" \
            -arch "$arch" \
            -disable-disk-cache \
            pipelines.mtlp-json \
            -o device.metallib
    ) > "$log_file" 2>&1 || status=$?

    if [[ "$status" -ne 0 ]]; then
        echo "FAIL [$label / $arch]: metal-tt exited with status $status" >&2
        sed -n '1,80p' "$log_file" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
        return 1
    fi

    # Check 1: Xcode 27.2 silent control-flow overflow guard.
    if grep -q "Max Unstruct ID" "$log_file"; then
        echo "FAIL [$label / $arch]: detected 'Max Unstruct ID' backend overflow warning!" >&2
        grep -n "Max Unstruct ID" "$log_file" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
        return 1
    fi

    # Check 2: non-empty output & architecture slice verification via metal-lipo.
    if [[ ! -s "$device_lib" ]]; then
        echo "FAIL [$label / $arch]: metal-tt produced empty device.metallib" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
        return 1
    fi
    local slices
    slices="$("$METAL_LIPO" "$device_lib" -archs 2>&1)"
    if [[ " ${slices} " != *" ${arch} "* ]]; then
        echo "FAIL [$label / $arch]: metal-lipo -archs missing '$arch' (got: $slices)" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
        return 1
    fi

    # Check 3: pipeline completeness via metal-objdump --build-table=pipeline.
    local table_file="$workdir/pipeline_table.txt"
    "$METAL_OBJDUMP" --build-table=pipeline "$device_lib" > "$table_file"
    local actual_count
    actual_count="$(grep -cE '^\[[0-9]+\][[:space:]]+compute[[:space:]]' "$table_file" || true)"
    if [[ "$actual_count" -ne "$expected_count" ]]; then
        echo "FAIL [$label / $arch]: pipeline table count mismatch (expected $expected_count, got $actual_count)" >&2
        sed -n '1,60p' "$table_file" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
        return 1
    fi

    local size_bytes
    size_bytes="$(stat -f '%z' "$device_lib")"
    printf 'PASS  %-22s %-14s macos%-5s %3d/%3d pipelines  %7d B  0 MaxUnstructID\n' \
        "$label" "$arch" "$os_ver" "$actual_count" "$expected_count" "$size_bytes"
    PASS_COUNT=$((PASS_COUNT + 1))
}

echo ""
echo "Metal 3 library : $METAL3_LIB"
echo "Target archs    : $TARGET_ARCHS"
for arch in $TARGET_ARCHS; do
    SKIP_V2_FC=1 verify_one "pmetal_kernels" "$METAL3_LIB" "$TARGET_OS" "$arch" || true
done

# Companion pass: compile `direct_llm_ops.metal` with `-DPMETAL_OFFLINE_TT_CONSTANTS`
# so all 53 function-constant-specialized `v2_*` kernels are ALSO lowered and checked
# for zero `Max Unstruct ID` across every Apple9 and Apple10/M5 GPU target.
DIRECT_V2_SRC="$ROOT_DIR/crates/pmetal-metal/src/kernels/metal/direct_llm_ops.metal"
if [[ -f "$DIRECT_V2_SRC" ]]; then
    DIRECT_V2_AIR="$TMP_ROOT/direct_llm_ops_v2.air"
    DIRECT_V2_LIB="$TMP_ROOT/pmetal_direct_v2.metallib"
    METALLIB_TOOL="$METAL_BIN/metallib"
    if "$METAL" -std=metal3.1 -O3 -ffast-math -target air64-apple-macos14.0 \
        -DPMETAL_OFFLINE_TT_CONSTANTS -I "$ROOT_DIR/crates/pmetal-metal/src/kernels/metal" \
        -c "$DIRECT_V2_SRC" -o "$DIRECT_V2_AIR" \
        && "$METALLIB_TOOL" "$DIRECT_V2_AIR" -o "$DIRECT_V2_LIB"; then
        echo ""
        echo "DirectV2 library: $DIRECT_V2_LIB (direct_llm_ops.metal with -DPMETAL_OFFLINE_TT_CONSTANTS)"
        echo "Target archs    : $TARGET_ARCHS"
        for arch in $TARGET_ARCHS; do
            SKIP_V2_FC=0 verify_one "pmetal_direct_v2" "$DIRECT_V2_LIB" "$TARGET_OS" "$arch" || true
        done
    else
        echo "ERROR: failed to compile direct_llm_ops.metal for DirectV2 offline metal-tt verification" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
fi

if [[ -n "$METAL4_LIB" && -s "$METAL4_LIB" ]]; then
    echo ""
    echo "Metal 4 library : $METAL4_LIB"
    echo "Target archs    : $TARGET_ARCHS"
    for arch in $TARGET_ARCHS; do
        SKIP_V2_FC=0 verify_one "pmetal_kernels_metal4" "$METAL4_LIB" "$TARGET_OS" "$arch" || true
    done
else
    echo "ERROR: pmetal_kernels_metal4.metallib not found or empty!" >&2
    FAIL_COUNT=$((FAIL_COUNT + 1))
fi

echo ""
echo "=== Verification Summary: ${PASS_COUNT} passed, ${FAIL_COUNT} failed ==="
if [[ "$FAIL_COUNT" -ne 0 ]]; then
    exit 1
fi
