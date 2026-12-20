#!/bin/bash
# Continuous pipeline progress monitor
# Uses functions from check_pipeline.sh and common.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"
source "$SCRIPT_DIR/check_pipeline.sh"
# Note: SCRIPT_DIR needed here for sourcing, PROJECT_ROOT comes from common.sh

CHECK_INTERVAL="${CHECK_INTERVAL:-30}"

echo "=== Pipeline Progress Monitor ==="
echo "Monitoring: $LOG_FILE"
echo "Check interval: ${CHECK_INTERVAL}s"
echo "Press Ctrl+C to stop monitoring"
echo ""

while true; do
  clear
  echo "=== Pipeline Status ($(date +%Y-%m-%d\ %H:%M:%S)) ==="
  echo ""
  
  # Check if pipeline is running
  check_pipeline_status
  status_code=$?
  
  if [ $status_code -eq 1 ]; then
    # Pipeline stopped - show final output
    echo ""
    echo "=== Final Output ==="
    tail -100 "$LOG_FILE" 2>/dev/null
    if [ -f logs/pipeline_results.json ]; then
      echo ""
      echo "=== Results Summary ==="
      python3 -c "
import json
try:
    with open('logs/pipeline_results.json') as f:
        d = json.load(f)
    print(f\"F1 Score: {d.get('f1_score', 'N/A')}\")
    print(\"\\nSteps:\")
    for k, v in d.get('steps', {}).items():
        status = '✓' if v.get('success') else '✗'
        dur = v.get('duration', 0)
        print(f\"  {status} {k}: {dur:.1f}s\")
except Exception as e:
    print(f\"Error reading results: {e}\")
" 2>/dev/null
    fi
    break
  elif [ $status_code -eq 2 ]; then
    echo "⚠ PID file not found - pipeline may not be running"
  fi
  # If status_code is 0, pipeline is running - continue monitoring
  
  echo ""
  echo "=== Recent Activity (last 20 lines) ==="
  tail -20 "$LOG_FILE" 2>/dev/null | grep -E "\[INFO\]|\[ERROR\]|\[WARNING\]|STEP|Running|Converting|Executing|✓|✗" | tail -15 || echo "  Waiting for output..."
  
  echo ""
  echo "=== Current Step ==="
  tail -10 "$LOG_FILE" 2>/dev/null | grep -E "STEP [0-9]|Converting|Downloading|Running.*notebook|Prediction" | tail -1 || echo "  Initializing..."
  
  show_file_status
  
  echo ""
  echo "Next update in ${CHECK_INTERVAL}s... (Press Ctrl+C to stop)"
  sleep "$CHECK_INTERVAL"
done
