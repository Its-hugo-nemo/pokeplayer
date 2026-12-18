#!/bin/bash
LOG_FILE="/home/freegeek/Desktop/pokemon-leafgreen-ai-v7/monitor_status.log"
PID_FILE="/home/freegeek/Desktop/pokemon-leafgreen-ai-v7/monitor.pid"

echo $! > $PID_FILE

while true; do
    # Check if run_v7.py is running
    PID=$(pgrep -f 'run_v7.py' | head -1)
    
    if [ -z "$PID" ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] CRASHED: run_v7.py is not running" >> $LOG_FILE
        # Try to restart
        sleep 5
        cd /home/freegeek/Desktop/pokemon-leafgreen-ai-v7
        bash webstream_v7.sh >> state/webstream_v7.log 2>&1 &
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] RESTARTED" >> $LOG_FILE
    else
        # Get current step
        STEP=$(tail -1 ~/Desktop/pokemon-leafgreen-ai-v7/state/webstream_v7.log | grep -oP 'step \K[0-9]+')
        MAP=$(cat ~/Desktop/pokemon-leafgreen-ai-v7/state/game_snapshot.json | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("map_name", "unknown"))' 2>/dev/null || echo "unknown")
        PARTY=$(cat ~/Desktop/pokemon-leafgreen-ai-v7/state/game_snapshot.json | python3 -c 'import sys,json; d=json.load(sys.stdin); print(len(d.get("party", [])))' 2>/dev/null || echo "0")
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] OK: PID=$PID | Step=$STEP | Map=$MAP | Party=$Pokemon" >> $LOG_FILE
    fi
    
    sleep 300  # 5 minutes
done
