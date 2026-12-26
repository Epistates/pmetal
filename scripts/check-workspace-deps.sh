#!/usr/bin/env bash
# Keep the command shared by just, CI and contributor scripts stable.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 scripts/check_dependency_versions.py
