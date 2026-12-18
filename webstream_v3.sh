#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
exec /usr/bin/python3 run_v3.py \
  --rom "${ROM_PATH:-roms/leafgreen.gba}" \
  --sym "${SYM_PATH:-pokeleafgreen_rev1.sym}" \
  --ollama-host "${OLLAMA_HOST:-http://10.42.1.233:11435}" \
  --model "${PRIMARY_MODEL:-gemma4:12b}" \
  --stream-port "${WEB_STREAM_PORT:-8780}" \
  --ui-port "${WEB_UI_PORT:-8770}" \
  "$@"
