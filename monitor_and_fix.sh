#!/bin/bash
LOG="/home/freegeek/Desktop/pokemon-leafgreen-ai-v7/monitor_status.log"
SCRIPT_DIR="/home/freegeek/Desktop/pokemon-leafgreen-ai-v7"
CHECKS_BEFORE_STUCK=3
DVI_X=1920
DVI_Y=0
export DISPLAY=:0

# Get current step
STEP=$(tail -1 "$SCRIPT_DIR/state/webstream_v7.log" 2>/dev/null | grep -oP 'step \K[0-9]+' || echo "0")

# Get map
MAP=$(python3 -c 'import json; d=json.load(open("/home/freegeek/Desktop/pokemon-leafgreen-ai-v7/state/game_snapshot.json")); print(d.get("map_name", "unknown"))' 2>/dev/null || echo "unknown")

# Get party info
PARTY=$(python3 -c 'import json; d=json.load(open("/home/freegeek/Desktop/pokemon-leafgreen-ai-v7/state/game_snapshot.json")); print(len(d.get("party", [])))' 2>/dev/null || echo "0")

# Check if script is running
PID=$(pgrep -f 'run_v7.py' | head -1)
TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')

if [ -z "$PID" ]; then
    echo "[$TIMESTAMP] CRASHED: run_v7.py not running. Restarting..." >> "$LOG"
    sleep 3
    cd $SCRIPT_DIR
    # Remove the forced A-press patch if it exists
    if grep -q 'Force A-press' src/executor_v3.py 2>/dev/null; then
        cp src/executor_v3.py.bak src/executor_v3.py 2>/dev/null
        rm -rf src/__pycache__ 2>/dev/null
        echo "[$TIMESTAMP] Removed stuck patch and cleared pycache" >> "$LOG"
    fi
    bash webstream_v7.sh >> state/webstream_v7.log 2>&1 &
    sleep 5
    NEW_PID=$(pgrep -f 'run_v7.py' | head -1)
    if [ -n "$NEW_PID" ]; then
        echo "[$TIMESTAMP] RESTARTED: New PID=$NEW_PID" >> "$LOG"
    else
        echo "[$TIMESTAMP] RESTART FAILED" >> "$LOG"
    fi
else
    # Check if stuck (same step for multiple checks)
    STUCK_COUNT=0
    if [ -f "$SCRIPT_DIR/stuck_count.txt" ]; then
        STUCK_COUNT=$(cat "$SCRIPT_DIR/stuck_count.txt")
    fi
    
    if [ -f "$SCRIPT_DIR/last_step.txt" ]; then
        LAST_STEP=$(cat "$SCRIPT_DIR/last_step.txt")
        if [ "$STEP" = "$LAST_STEP" ]; then
            STUCK_COUNT=$((STUCK_COUNT + 1))
        else
            STUCK_COUNT=0
        fi
    fi
    echo "$STEP" > "$SCRIPT_DIR/last_step.txt"
    echo "$STUCK_COUNT" > "$SCRIPT_DIR/stuck_count.txt"
    
    if [ "$STUCK_COUNT" -ge "$CHECKS_BEFORE_STUCK" ]; then
        echo "[$TIMESTAMP] STUCK: Step $STEP for $STUCK_COUNT checks. Removing patch and restarting..." >> "$LOG"
        kill -9 $PID 2>/dev/null
        sleep 2
        cd $SCRIPT_DIR
        cp src/executor_v3.py.bak src/executor_v3.py 2>/dev/null
        rm -rf src/__pycache__ 2>/dev/null
        bash webstream_v7.sh >> state/webstream_v7.log 2>&1 &
        sleep 5
        NEW_PID=$(pgrep -f 'run_v7.py' | head -1)
        if [ -n "$NEW_PID" ]; then
            echo "[$TIMESTAMP] RESTARTED after stuck fix: New PID=$NEW_PID" >> "$LOG"
        fi
        STUCK_COUNT=0
        echo "0" > "$SCRIPT_DIR/stuck_count.txt"
    else
        echo "[$TIMESTAMP] OK: PID=$PID | Step=$STEP | Map=$MAP | Party=$PARTY Pokemon" >> "$LOG"
    fi
fi

# Force game to DVI monitor if running
if [ -n "$PID" ]; then
    # Try to find MGBA window
    WIN_ID=$(wmctrl -l 2>/dev/null | grep -i "mGBA\|Pokemon\|LeafGreen" | head -1 | awk '{print $1}')
    if [ -n "$WIN_ID" ]; then
        # Move window to DVI monitor
        wmctrl -i -r $WIN_ID -e 0,$DVI_X,$DVI_Y,-1,-1 2>/dev/null
        echo "[$TIMESTAMP] Moved MGBA window to DVI monitor at ($DVI_X, $DVI_Y)" >> "$LOG"
    else
        echo "[$TIMESTAMP] MGBA window not found (may be hidden or minimized)" >> "$LOG"
    fi
fi
