#!/usr/bin/env bash
# Check newly added .rs/.ts/.svelte files against a base ref (default: main)
# and warn/fail if any exceeds the line-count threshold (default: 800 LOC).
set -euo pipefail

BASE_REF="main"
MAX_LOC=800
STRICT=0

usage() {
    cat <<'EOF'
Usage: scripts/check-file-size.sh [--base REF] [--max-loc N] [--strict]

Checks newly added .rs, .ts, and .svelte files compared to BASE_REF (default:
main) and flags any file exceeding MAX_LOC lines (default: 800).

Options:
  --base REF   Git base ref to diff against (default: main)
  --max-loc N  Maximum line count before flagging (default: 800)
  --strict     Exit non-zero if any newly added file exceeds MAX_LOC
  -h, --help   Show this help message
EOF
}

while (($# > 0)); do
    case "$1" in
        --base)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo "ERROR: --base requires a non-empty value" >&2
                exit 2
            fi
            BASE_REF="$2"
            shift 2
            ;;
        --max-loc)
            if (($# < 2)) || [[ ! "${2:-}" =~ ^[0-9]+$ ]]; then
                echo "ERROR: --max-loc requires a positive integer" >&2
                exit 2
            fi
            MAX_LOC="$2"
            shift 2
            ;;
        --strict)
            STRICT=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

if ! git rev-parse --verify "${BASE_REF}^{commit}" >/dev/null 2>&1; then
    echo "WARN: base ref '${BASE_REF}' not found; skipping file-size check." >&2
    exit 0
fi

MERGE_BASE="$(git merge-base "$BASE_REF" HEAD)"

FLAGGED=0
CHECKED=0

while IFS= read -r -d '' file; do
    case "$file" in
        *.rs|*.ts|*.svelte) ;;
        *) continue ;;
    esac

    if [[ ! -f "$file" ]]; then
        continue
    fi

    CHECKED=$((CHECKED + 1))
    LINES="$(wc -l < "$file" | tr -d '[:space:]')"
    if ((LINES > MAX_LOC)); then
        echo "WARN: new file exceeds ${MAX_LOC} LOC (${LINES}): ${file}"
        FLAGGED=$((FLAGGED + 1))
    fi
done < <(git diff --name-only --diff-filter=A -z "$MERGE_BASE"...HEAD)

echo "Checked ${CHECKED} newly added .rs/.ts/.svelte file(s) vs ${BASE_REF} (max ${MAX_LOC} LOC, flagged ${FLAGGED})."

if ((FLAGGED > 0 && STRICT == 1)); then
    exit 1
fi
exit 0
