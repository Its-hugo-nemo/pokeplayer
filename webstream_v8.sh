#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
# V8: one resident model (gemma4:12b, 100% GPU on the P4000 pair) for every role.
# System Ollama on port 11435 (P4000 pair, gemma4:12b resident, MAX_LOADED_MODELS=1).
exec /usr/bin/python3 run_v8.py \
  --rom "${ROM_PATH:-roms/leafgreen.gba}" \
  --sym "${SYM_PATH:-pokeleafgreen_rev1.sym}" \
  --ollama-host "${OLLAMA_HOST:-http://127.0.0.1:11435}" \
  --model "${PRIMARY_MODEL:-gemma4:12b}" \
  --executor-model "${EXECUTOR_MODEL:-gemma4:12b}" \
  --stream-port "${WEB_STREAM_PORT:-8780}" \
  --ui-port "${WEB_UI_PORT:-8770}" \
  "$@"
