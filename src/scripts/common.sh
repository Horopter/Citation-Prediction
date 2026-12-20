#!/bin/bash
# Common functions and variables for all scripts
# Source this file at the beginning of other scripts: source "$(dirname "$0")/common.sh"

# Get script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Standard paths
PID_FILE="${PID_FILE:-$PROJECT_ROOT/pids/pipeline.pid}"
LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/logs/pipeline_run.log}"

# Function to get pipeline PID
get_pipeline_pid() {
    if [ -f "$PID_FILE" ]; then
        cat "$PID_FILE" 2>/dev/null || echo ""
    else
        echo ""
    fi
}

# Function to check if pipeline is running
is_pipeline_running() {
    local pid=$(get_pipeline_pid)
    if [ -z "$pid" ]; then
        return 2  # PID file not found
    fi
    if ps -p "$pid" > /dev/null 2>&1; then
        return 0  # Running
    else
        return 1  # Stopped
    fi
}

# Function to show log tail
show_log_tail() {
    local lines="${1:-20}"
    if [ -f "$LOG_FILE" ]; then
        tail -n "$lines" "$LOG_FILE" 2>/dev/null || echo "  No log output yet"
    else
        echo "  Log file not found"
    fi
}

