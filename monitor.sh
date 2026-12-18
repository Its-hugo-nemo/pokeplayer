#!/usr/bin/env bash
SCRIPT_DIR="$HOME/Desktop/pokemon-leafgreen-ai-v7"
LOG_FILE="$SCRIPT_DIR/state/webstream_v7.log"
CHECK_INTERVAL=15

while true; do
    PID=$(pgrep -f 'run_v7.py' | head -1)
    
    if [ -z "$PID" ]; then
        echo "[$(date '+%H:%M:%S')] Process not running. Restarting..."
        cd "$SCRIPT_DIR"
        bash webstream_v7.sh >> state/webstream_v7.log 2>&1 &
        sleep 5
    else
        ERRORS=$(tail -100 "$LOG_FILE" | grep -c "ERROR\|Exception\|Traceback" 2>/dev/null || echo 0)
        STEP=$(tail -5 "$LOG_FILE" | grep -oP 'step \K[0-9]+' | tail -1)
        echo "[$(date '+%H:%M:%S')] PID=$PID | Step=$STEP | Errors=$ERRORS"
    fi
    
    sleep $CHECK_INTERVAL
done
