#!/bin/bash
# Kill all previous notebook instances to ensure clean execution
# This includes: jupyter kernels, papermill processes, and ipykernel processes

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

echo "=== Killing Previous Notebook Instances ==="
echo ""

KILLED_COUNT=0

# Function to kill processes by pattern
kill_by_pattern() {
    local pattern="$1"
    local name="$2"
    
    # Find PIDs matching the pattern
    local pids=$(pgrep -f "$pattern" 2>/dev/null || true)
    
    if [ -n "$pids" ]; then
        echo "  Found $name processes:"
        for pid in $pids; do
            if ps -p "$pid" > /dev/null 2>&1; then
                echo "    - Killing PID $pid ($(ps -p $pid -o comm= 2>/dev/null || echo 'unknown'))"
                kill -TERM "$pid" 2>/dev/null || true
                KILLED_COUNT=$((KILLED_COUNT + 1))
            fi
        done
        
        # Wait a bit for graceful shutdown
        sleep 2
        
        # Force kill if still running
        for pid in $pids; do
            if ps -p "$pid" > /dev/null 2>&1; then
                echo "    - Force killing PID $pid"
                kill -KILL "$pid" 2>/dev/null || true
            fi
        done
    else
        echo "  ✓ No $name processes found"
    fi
}

# Kill papermill processes
echo "1. Checking for papermill processes..."
kill_by_pattern "papermill" "papermill"

# Kill jupyter notebook processes
echo ""
echo "2. Checking for jupyter notebook processes..."
kill_by_pattern "jupyter.*notebook" "jupyter notebook"

# Kill jupyter lab processes
echo ""
echo "3. Checking for jupyter lab processes..."
kill_by_pattern "jupyter.*lab" "jupyter lab"

# Kill ipykernel processes
echo ""
echo "4. Checking for ipykernel processes..."
kill_by_pattern "ipykernel" "ipykernel"

# Kill python processes running notebooks (by checking command line)
echo ""
echo "5. Checking for Python processes running notebooks..."
NOTEBOOK_PIDS=$(ps aux | grep -E "python.*\.ipynb|python.*notebook" | grep -v grep | awk '{print $2}' || true)

if [ -n "$NOTEBOOK_PIDS" ]; then
    echo "  Found Python notebook processes:"
    for pid in $NOTEBOOK_PIDS; do
        if ps -p "$pid" > /dev/null 2>&1; then
            echo "    - Killing PID $pid"
            kill -TERM "$pid" 2>/dev/null || true
            KILLED_COUNT=$((KILLED_COUNT + 1))
        fi
    done
    sleep 2
    for pid in $NOTEBOOK_PIDS; do
        if ps -p "$pid" > /dev/null 2>&1; then
            echo "    - Force killing PID $pid"
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done
else
    echo "  ✓ No Python notebook processes found"
fi

# Clean up any stale kernel connections
echo ""
echo "6. Cleaning up stale kernel connections..."
if command -v jupyter > /dev/null 2>&1; then
    # List all kernels
    jupyter kernelspec list > /dev/null 2>&1 || true
    
    # Try to clean up runtime directory
    RUNTIME_DIR="$HOME/.local/share/jupyter/runtime"
    if [ -d "$RUNTIME_DIR" ]; then
        STALE_FILES=$(find "$RUNTIME_DIR" -name "kernel-*.json" -mmin +60 2>/dev/null | wc -l || echo "0")
        if [ "$STALE_FILES" -gt 0 ]; then
            echo "  Found $STALE_FILES stale kernel connection files (older than 60 minutes)"
            find "$RUNTIME_DIR" -name "kernel-*.json" -mmin +60 -delete 2>/dev/null || true
            echo "  ✓ Cleaned up stale kernel connections"
        else
            echo "  ✓ No stale kernel connections found"
        fi
    fi
else
    echo "  ⚠ jupyter command not found, skipping kernel cleanup"
fi

echo ""
if [ $KILLED_COUNT -gt 0 ]; then
    echo "✓ Killed $KILLED_COUNT previous notebook instance(s)"
    echo "  Waiting 3 seconds for cleanup..."
    sleep 3
else
    echo "✓ No previous notebook instances found - ready for clean execution"
fi

echo ""
echo "=== Cleanup Complete ==="

