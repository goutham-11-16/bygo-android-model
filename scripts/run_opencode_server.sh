#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_PATH="${1:-/home/goutham/Personal Files/WePocketModel_assets/WePocketModel1.0-2B-GGUF-quant/bygo-2b-q4km-q8v.gguf}"
PORT="${PORT:-8080}"
CTX="${CTX:-4096}"
THREADS="${THREADS:-4}"
BIN="${LLAMA_SERVER_BIN:-$PROJECT_ROOT/build-server/bin/llama-server}"

if [[ ! -x "$BIN" ]]; then
  echo "llama-server not found at: $BIN" >&2
  exit 1
fi
if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Model file not found at: $MODEL_PATH" >&2
  exit 1
fi

echo "Starting byGo OpenAI-compatible server for OpenCode..."
echo "  Model:    $MODEL_PATH"
echo "  Endpoint: http://localhost:${PORT}/v1"
exec "$BIN" \
  -m "$MODEL_PATH" \
  --alias bygo-2b \
  --host 127.0.0.1 \
  --port "$PORT" \
  -c "$CTX" \
  -t "$THREADS" \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --repeat-penalty 1.08
