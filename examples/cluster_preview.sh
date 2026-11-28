#!/usr/bin/env bash
# Probe local Thunderbolt 5 RDMA / JACCL readiness and compute ranked
# placement + zero-copy SSD layer-streaming plans (no model download required).

set -euo pipefail

PMETAL_BIN="${PMETAL_BIN:-./target/release/pmetal}"
LAYERS="${LAYERS:-80}"
WEIGHT_GB="${WEIGHT_GB:-140}"
KV_GB="${KV_GB:-4}"

echo "=== 1. Local Hardware & Metal 4 / ANE Report ==="
"$PMETAL_BIN" info

echo ""
echo "=== 2. Thunderbolt 5 RDMA / JACCL Readiness ==="
"$PMETAL_BIN" cluster rdma

echo ""
echo "=== 3. Ranked Cluster & SSD-Streamed Placement Preview (${LAYERS}L / ${WEIGHT_GB} GiB) ==="
"$PMETAL_BIN" cluster preview \
    --layers "$LAYERS" \
    --weight-gb "$WEIGHT_GB" \
    --kv-gb "$KV_GB"
