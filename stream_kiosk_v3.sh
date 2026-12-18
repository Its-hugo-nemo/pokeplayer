#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export DISPLAY="${DISPLAY:-:0}"
nohup firefox --kiosk "http://127.0.0.1:${WEB_STREAM_PORT:-8780}/?kiosk=1" > state/kiosk.log 2>&1 < /dev/null &
echo "[v3] Launched Firefox kiosk on DISPLAY=$DISPLAY -> http://127.0.0.1:${WEB_STREAM_PORT:-8780}/?kiosk=1"
