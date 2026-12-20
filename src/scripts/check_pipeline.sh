#!/bin/bash
# Pipeline status checker - reusable functions
# Uses common.sh for shared variables

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

# Function to check pipeline status
check_pipeline_status() {
    echo "=== Pipeline Status Check ==="
    echo ""
    
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE" 2>/dev/null)
        if ps -p "$PID" > /dev/null 2>&1; then
            echo "✓ Pipeline RUNNING (PID: $PID)"
            return 0
        else
            echo "✗ Pipeline STOPPED"
            return 1
        fi
    else
        echo "⚠ PID file not found"
        return 2
    fi
}

# Function to show file status
show_file_status() {
    echo ""
    echo "=== File Status ==="
    JSONL_COUNT=$(find data/raw -maxdepth 1 -name "*.jsonl" -type f 2>/dev/null | wc -l | tr -d ' ')
    PARQUET_COUNT=$(find data/processed -maxdepth 1 -name "*.parquet" -type f 2>/dev/null | wc -l | tr -d ' ')
    RESULTS_COUNT=0
    if [ -d "data/results" ]; then
        RESULTS_COUNT=$(find data/results -type f 2>/dev/null | wc -l | tr -d ' ')
    fi
    
    echo "  JSONL files: ${JSONL_COUNT:-0}"
    echo "  Parquet files: ${PARQUET_COUNT:-0}"
    echo "  Exploration results: ${RESULTS_COUNT:-0}"
}

# Function to show latest log output
show_latest_log() {
    echo ""
    echo "=== Latest Log Output ==="
    if [ -f "$LOG_FILE" ]; then
        tail -15 "$LOG_FILE" 2>/dev/null | tail -10 || echo "  No log output yet"
    else
        echo "  Log file not found"
    fi
}

# Main execution (if run directly, not sourced)
if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
    check_pipeline_status
    show_file_status
    show_latest_log
fi
