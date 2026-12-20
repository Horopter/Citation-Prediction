#!/bin/bash

#SBATCH --job-name=citation-pred
#SBATCH --account=eecs442f25_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=8:00:00
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=santoshd@umich.edu
#SBATCH --mail-type=FAIL,TIME_LIMIT,NODE_FAIL

set -euo pipefail
set -o errtrace
umask 077

# Suppress Python warnings
export PYTHONWARNINGS="ignore::UserWarning,ignore::DeprecationWarning,ignore::FutureWarning"

module purge
module load python3.11-anaconda/2024.02
module load cuda/12.1 || true

mkdir -p logs .pip-cache
export PIP_CACHE_DIR="$PWD/.pip-cache"
export WORK_DIR="${SLURM_TMPDIR:-$PWD}"
export ORIG_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
# Use a single shared virtual environment (not job-specific)
export VENV_DIR="$ORIG_DIR/venv"

# Setup logging function to ensure all output goes to SLURM log files
# SLURM captures stdout to --output and stderr to --error
# This function ensures messages are visible in both
log() {
    # Send to both stdout and stderr to ensure visibility
    echo "$@" >&1
    echo "$@" >&2
    # Force flush
    sync 2>/dev/null || true
}

# Also create a log file in the working directory for easier access
LOG_FILE="${SLURM_SUBMIT_DIR:-$PWD}/logs/citation-pred-${SLURM_JOB_ID:-$$}.out"
log_to_file() {
    echo "$@" | tee -a "$LOG_FILE" >&2
    sync 2>/dev/null || true
}

# Venv should already be created and packages installed before running this script
log "Activating virtual environment: $VENV_DIR"
if [ ! -d "$VENV_DIR" ]; then
    log "✗ ERROR: Virtual environment not found: $VENV_DIR"
    log "   Please create and activate the venv before running this script"
    exit 1
fi
source "$VENV_DIR/bin/activate"
export VIRTUAL_ENV_DISABLE_PROMPT=1

mkdir -p "$WORK_DIR/runs" "$WORK_DIR/weights" "$WORK_DIR/.cache"
ln -snf "$WORK_DIR/runs" runs || true
ln -snf "$WORK_DIR/weights" weights || true

export HF_HOME="$WORK_DIR/.cache/hf"
mkdir -p "$HF_HOME"

export MALLOC_TRIM_THRESHOLD_=134217728
export MALLOC_MMAP_THRESHOLD_=131072
export PYTORCH_ALLOC_CONF="expandable_segments:true,max_split_size_mb:128,garbage_collection_threshold:0.8"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_SERVICE_FORCE_INTEL=1

# Print system information (ensure it appears in SLURM output log)
set +u  # Temporarily allow unset variables for SLURM_JOB_ID
log "=========================================="
log "JOB STARTUP INFORMATION"
log "=========================================="
log "Host:        $(hostname)"
log "Date:        $(date -Is)"
log "SLURM_JOBID: ${SLURM_JOB_ID:-none}"
log "CUDA_HOME:   ${CUDA_HOME:-none}"
log "Working directory: $(pwd)"
log "Python:      $(which python 2>/dev/null || echo 'not found')"
log ""
log "=== GPU Information ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi | while IFS= read -r line; do log "$line"; done
else
    log "No nvidia-smi available (CPU-only node or CUDA not loaded)"
fi
log "=========================================="
log ""
log "=== Starting dependency installation ==="
set -u  # Re-enable strict mode

# ============================================================================
# Verify Environment
# ============================================================================

log "Verifying Python environment..."
# Simple check - just verify Python works and key packages are importable
# Skip detailed verification to avoid crashes from torch initialization
if python -c "import sys; import papermill; import ipykernel; print('✓ Basic packages available', flush=True)" 2>/dev/null; then
    log "✓ Python environment verified"
else
    log "⚠ WARNING: Could not verify all packages, but continuing anyway..."
    log "   Packages should be installed before running this script"
fi

KNAME="citation-${SLURM_JOB_ID:-$$}"
python -m ipykernel install --user --name "${KNAME}" --display-name "Citation Prediction (${KNAME})"
trap 'jupyter kernelspec remove -y "${KNAME}" 2>/dev/null || true' EXIT

NOTEBOOK_IN="src/notebooks/citation_prediction.ipynb"
ORIG_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
STAMP="$(date +%Y%m%d-%H%M%S)"
NOTEBOOK_OUT="$WORK_DIR/runs/citation_prediction_executed_${STAMP}.ipynb"

# Pre-flight validation (fail-fast)
log "Running pre-flight validation..."
VALIDATION_ERRORS=0

# Check for pre-computed features from data_exploration.ipynb
if [ -f "$ORIG_DIR/data/results/X_train.parquet" ]; then
    log "✓ Found pre-computed features in data/results/"
    RESULTS_SOURCE="$ORIG_DIR/data/results"
elif [ -f "$ORIG_DIR/data/train.parquet" ]; then
    log "⚠ WARNING: Found raw data files but not pre-computed features"
    log "   Expected: $ORIG_DIR/data/results/X_train.parquet"
    log "   Run data_exploration.ipynb first to generate features"
    VALIDATION_ERRORS=$((VALIDATION_ERRORS + 1))
else
    log "✗ ERROR: No pre-computed features found!"
    log "   Expected: $ORIG_DIR/data/results/X_train.parquet"
    log "   Run data_exploration.ipynb first to generate features"
    VALIDATION_ERRORS=$((VALIDATION_ERRORS + 1))
fi

# Check for models (optional, for local model loading)
if [ ! -d "$ORIG_DIR/models/allenai_scibert_scivocab_uncased" ]; then
    log "⚠ WARNING: SciBERT model not found (will download from HuggingFace if needed)"
    log "   Expected: $ORIG_DIR/models/allenai_scibert_scivocab_uncased"
else
    if [ ! -f "$ORIG_DIR/models/allenai_scibert_scivocab_uncased/config.json" ]; then
        log "✗ ERROR: SciBERT model incomplete (missing config.json)"
        VALIDATION_ERRORS=$((VALIDATION_ERRORS + 1))
    else
        log "✓ SciBERT model found and validated"
    fi
fi

# Check for notebook
if [ ! -f "$ORIG_DIR/$NOTEBOOK_IN" ]; then
    log "✗ ERROR: Notebook not found: $NOTEBOOK_IN"
    VALIDATION_ERRORS=$((VALIDATION_ERRORS + 1))
else
    log "✓ Notebook found: $NOTEBOOK_IN"
fi

if [ $VALIDATION_ERRORS -gt 0 ]; then
    log ""
    log "❌ PRE-FLIGHT VALIDATION FAILED: $VALIDATION_ERRORS error(s) found"
    log "   Fix errors before proceeding!"
    exit 1
fi

log "✅ Pre-flight validation passed!"
log ""

# Copy data files to work directory if not already there
# Note: If using SLURM_TMPDIR, copy files there for faster I/O
if [ -n "${SLURM_TMPDIR:-}" ] && [ "$WORK_DIR" != "$ORIG_DIR" ]; then
    log "Using SLURM_TMPDIR: $SLURM_TMPDIR"
    log "Copying files to work directory..."
    
    # Create data/results directory in work dir
    mkdir -p "$WORK_DIR/data/results"
    
    # Copy pre-computed features and results
    if [ -d "$RESULTS_SOURCE" ]; then
        log "Copying pre-computed features..."
        cp -rv "$RESULTS_SOURCE"/* "$WORK_DIR/data/results/" || {
            log "✗ ERROR: Failed to copy result files"
            exit 1
        }
        log "✓ Copied pre-computed features to $WORK_DIR/data/results/"
    fi
    
    # Copy models directory
    if [ -d "$ORIG_DIR/models" ]; then
        cp -rv "$ORIG_DIR/models" "$WORK_DIR/" || {
            log "⚠ WARNING: Failed to copy models directory (will download if needed)"
        }
        log "✓ Copied models directory"
    fi
    
    # Copy notebook
    mkdir -p "$WORK_DIR/src/notebooks"
    cp -v "$ORIG_DIR/$NOTEBOOK_IN" "$WORK_DIR/$NOTEBOOK_IN" || {
        log "✗ ERROR: Failed to copy notebook"
        exit 1
    }
    
    # Change to work directory for execution
    cd "$WORK_DIR"
    log "✓ Changed to work directory: $WORK_DIR"
fi

# Create metrics and logs directories
mkdir -p metrics logs

# Start resource monitoring in background
MONITOR_LOG="$WORK_DIR/logs/resource_monitor.log"
(
    while true; do
        echo "$(date -Is) | RAM: $(free -h | awk '/^Mem:/ {print $3 "/" $2}') | GPU: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | awk '{print $1"/"$2"MB"}' || echo "N/A")" >> "$MONITOR_LOG"
        sleep 60
    done
) &
MONITOR_PID=$!
trap "kill $MONITOR_PID 2>/dev/null || true" EXIT

log "Running papermill -> ${NOTEBOOK_OUT}"
log "Resource monitoring started (PID: $MONITOR_PID)"
log "Monitor log: $MONITOR_LOG"

# Kill previous notebook instances before running
log ""
log "=== Killing Previous Notebook Instances ==="
if [ -f "$ORIG_DIR/src/scripts/kill_notebook_instances.sh" ]; then
    bash "$ORIG_DIR/src/scripts/kill_notebook_instances.sh"
elif [ -f "src/scripts/kill_notebook_instances.sh" ]; then
    bash "src/scripts/kill_notebook_instances.sh"
else
    log "⚠ Kill script not found, attempting manual cleanup..."
    pkill -f "papermill.*citation_prediction" 2>/dev/null || true
    pkill -f "ipykernel.*citation" 2>/dev/null || true
    sleep 2
    log "✓ Cleanup attempted"
fi
log ""

# Run notebook with kernel (suppress warnings in output)
NOTEBOOK_START=$(date +%s)
if ! papermill "${NOTEBOOK_IN}" "${NOTEBOOK_OUT}" -k "${KNAME}" 2>&1 | grep -v "UserWarning:" | grep -v "DeprecationWarning:" | grep -v "FutureWarning:" | grep -v "Can't initialize NVML" | tee "$WORK_DIR/logs/notebook_execution.log"; then
    NOTEBOOK_END=$(date +%s)
    NOTEBOOK_DURATION=$((NOTEBOOK_END - NOTEBOOK_START))
    log "✗ ERROR: Papermill failed after ${NOTEBOOK_DURATION}s!"
    log "Attempting fallback execution..."
    
    # Save failure info
    echo "{\"failed_at\": \"papermill\", \"duration_seconds\": $NOTEBOOK_DURATION, \"timestamp\": \"$(date -Is)\"}" > "$WORK_DIR/metrics/execution_failure.json"
    
    if ! jupyter nbconvert --to script "${NOTEBOOK_IN}" --stdout 2>&1 | python 2>&1 | tee "$WORK_DIR/logs/fallback_execution.log"; then
        log "✗ ERROR: Fallback execution also failed!"
        log "Check notebook for errors in logs/citation-pred-*.err"
        log "Check execution logs: $WORK_DIR/logs/notebook_execution.log"
        exit 1
    fi
fi

NOTEBOOK_END=$(date +%s)
NOTEBOOK_DURATION=$((NOTEBOOK_END - NOTEBOOK_START))
log "✓ Notebook execution completed in ${NOTEBOOK_DURATION}s"

# Stop monitoring
kill $MONITOR_PID 2>/dev/null || true

log "Done. Output: ${NOTEBOOK_OUT}"

# Copy results back to original directory if using SLURM_TMPDIR
if [ -n "${SLURM_TMPDIR:-}" ] && [ "$WORK_DIR" != "$ORIG_DIR" ]; then
    log "Copying results back to original directory: $ORIG_DIR"
    
    # Copy entire runs directory (organized by run ID)
    if [ -d "$WORK_DIR/runs" ]; then
        log "Copying run directories..."
        cp -rv "$WORK_DIR/runs" "$ORIG_DIR/" 2>/dev/null || true
        log "✓ Copied runs directory to $ORIG_DIR/runs/"
    fi
    
    # Also copy notebook output to runs directory for this job
    if [ -n "${SLURM_JOB_ID:-}" ] && [ -f "${NOTEBOOK_OUT}" ]; then
        RUN_OUT_DIR="$ORIG_DIR/runs/run_${SLURM_JOB_ID}"
        mkdir -p "$RUN_OUT_DIR"
        cp -v "${NOTEBOOK_OUT}" "$RUN_OUT_DIR/" 2>/dev/null || true
    fi
    
    # Copy submission file (symlink from notebook) for compatibility
    if [ -f "submission.csv" ]; then
        # Check if it's a symlink
        if [ -L "submission.csv" ]; then
            # Copy the actual file
            TARGET=$(readlink -f submission.csv)
            if [ -f "$TARGET" ]; then
                cp -v "$TARGET" "$ORIG_DIR/submission.csv" 2>/dev/null || true
            fi
        else
            cp -v submission.csv "$ORIG_DIR/" 2>/dev/null || true
        fi
    fi
    
    # Copy model checkpoint (if exists in root for compatibility)
    if [ -f "best_model.pt" ]; then
        if [ -n "${SLURM_JOB_ID:-}" ]; then
            RUN_OUT_DIR="$ORIG_DIR/runs/run_${SLURM_JOB_ID}/models"
            mkdir -p "$RUN_OUT_DIR"
            cp -v best_model.pt "$RUN_OUT_DIR/" 2>/dev/null || true
        fi
        cp -v best_model.pt "$ORIG_DIR/" 2>/dev/null || true
    fi
fi

log "Checking for submission file..."
SUBMISSION_FOUND=0
if [ -f "submission.csv" ]; then
    log "✓ Submission file created: submission.csv"
    ls -lh submission.csv
    LINE_COUNT=$(wc -l < submission.csv)
    log "   Line count: $LINE_COUNT"
    if [ "$LINE_COUNT" -lt 100000 ]; then
        log "⚠ WARNING: Submission file has fewer than 100,000 lines (expected 100,001 with header)"
    fi
    SUBMISSION_FOUND=1
elif [ -f "$WORK_DIR/submission.csv" ]; then
    log "✓ Submission file in work directory: $WORK_DIR/submission.csv"
    ls -lh "$WORK_DIR/submission.csv"
    LINE_COUNT=$(wc -l < "$WORK_DIR/submission.csv")
    log "   Line count: $LINE_COUNT"
    SUBMISSION_FOUND=1
fi

if [ $SUBMISSION_FOUND -eq 0 ]; then
    log "✗ ERROR: Submission file not found!"
    log "   Expected: submission.csv or $WORK_DIR/submission.csv"
    log "   Check notebook execution logs for errors"
    
    # Generate diagnostic report
    log "Generating diagnostic report..."
    {
        echo "=== DIAGNOSTIC REPORT ==="
        echo "Timestamp: $(date -Is)"
        echo "Working directory: $WORK_DIR"
        echo "Original directory: $ORIG_DIR"
        echo ""
        echo "=== Files in working directory ==="
        ls -lah "$WORK_DIR" 2>/dev/null | head -20
        echo ""
        echo "=== Metrics directory ==="
        ls -lah "$WORK_DIR/metrics" 2>/dev/null || echo "Metrics directory not found"
        echo ""
        echo "=== Logs directory ==="
        ls -lah "$WORK_DIR/logs" 2>/dev/null || echo "Logs directory not found"
        echo ""
        echo "=== Recent errors ==="
        find "$WORK_DIR/metrics" -name "error_*.json" -exec cat {} \; 2>/dev/null | head -50
    } > "$WORK_DIR/logs/diagnostic_report.txt"
    
    log "Diagnostic report saved to: $WORK_DIR/logs/diagnostic_report.txt"
    [ -n "${SLURM_TMPDIR:-}" ] && cp -v "$WORK_DIR/logs/diagnostic_report.txt" "$ORIG_DIR/logs/" 2>/dev/null || true
    
    exit 1
fi

# Generate final summary
log ""
log "============================================================"
log "EXECUTION SUMMARY"
log "============================================================"
log "Notebook execution time: ${NOTEBOOK_DURATION}s"
log "Submission file: submission.csv ($LINE_COUNT lines)"

# Check for metrics
if [ -d "metrics" ]; then
    METRIC_FILES=$(find metrics -name "*.json" | wc -l)
    log "Metrics files generated: $METRIC_FILES"
    
    # Check for errors
    ERROR_FILES=$(find metrics -name "error_*.json" | wc -l)
    if [ "$ERROR_FILES" -gt 0 ]; then
        log "⚠ WARNING: $ERROR_FILES error files found in metrics/"
        log "   Review error files for details"
    else
        log "✓ No error files found"
    fi
fi

# Check for logs
if [ -d "logs" ]; then
    LOG_FILES=$(find logs -name "*.log" | wc -l)
    log "Log files generated: $LOG_FILES"
fi

log "============================================================"

