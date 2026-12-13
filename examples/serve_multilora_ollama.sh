#!/usr/bin/env bash
# OpenAI-, Anthropic-, and Ollama-compatible server with live multi-LoRA
# adapters, continuous batching, and cluster RDMA/placement endpoints.

set -euo pipefail

PMETAL_BIN="${PMETAL_BIN:-./target/release/pmetal}"
MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
LORA_SPEC="${LORA_SPEC:-}"

echo "=== PMetal Unified Server (OpenAI + Anthropic + Ollama + Multi-LoRA) ==="
echo "Model:   $MODEL"
echo "Address: http://$HOST:$PORT"
echo ""
echo "Example requests once ready:"
echo "  OpenAI:     curl http://$HOST:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'"
echo "  Ollama:     curl http://$HOST:$PORT/api/chat -H 'Content-Type: application/json' -d '{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"stream\":false}'"
echo "  Multi-LoRA: curl -X POST http://$HOST:$PORT/v1/adapters -H 'Content-Type: application/json' -d '{\"name\":\"custom-lora\",\"path\":\"./output\"}'"
echo "  Cluster:    curl http://$HOST:$PORT/v1/cluster/rdma"
echo ""

if ! "$PMETAL_BIN" serve --help >/dev/null 2>&1; then
    echo "This pmetal binary was built without the serve feature." >&2
    echo "Build it with: cargo build -p pmetal --release --features serve,mcp" >&2
    exit 1
fi

ARGS=(
    serve
    --model "$MODEL"
    --host "$HOST"
    --port "$PORT"
    --continuous-batch
)
if [[ -n "$LORA_SPEC" ]]; then
    ARGS+=(--adapter "$LORA_SPEC")
fi

exec "$PMETAL_BIN" "${ARGS[@]}"
