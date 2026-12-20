#!/bin/bash

#SBATCH --job-name=data-explore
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

# ============================================================================
# Configuration and Setup
# ============================================================================

module purge
module load python3.11-anaconda/2024.02
module load cuda/12.1 || true

# Directory setup
mkdir -p logs .pip-cache
export PIP_CACHE_DIR="$PWD/.pip-cache"
export WORK_DIR="${SLURM_TMPDIR:-$PWD}"
export ORIG_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
# Use a single shared virtual environment (not job-specific)
export VENV_DIR="$ORIG_DIR/venv"

# ============================================================================
# Logging Functions
# ============================================================================

# Unified logging function - sends to both stdout and stderr for SLURM capture
log() {
    echo "$@" >&1
    echo "$@" >&2
    sync 2>/dev/null || true
}

# ============================================================================
# Virtual Environment Setup
# ============================================================================

log "Activating virtual environment: $VENV_DIR"
# Venv should already be created and packages installed before running this script
if [ ! -d "$VENV_DIR" ]; then
    log "✗ ERROR: Virtual environment not found: $VENV_DIR"
    log "   Please create and activate the venv before running this script"
    exit 1
fi
source "$VENV_DIR/bin/activate"
export VIRTUAL_ENV_DISABLE_PROMPT=1

# Create working directories
mkdir -p "$WORK_DIR/runs" "$WORK_DIR/.cache" "$WORK_DIR/logs" "$WORK_DIR/metrics" "$WORK_DIR/data/results"
ln -snf "$WORK_DIR/runs" runs 2>/dev/null || true

export HF_HOME="$WORK_DIR/.cache/hf"
mkdir -p "$HF_HOME"

# ============================================================================
# Environment Variables for Performance
# ============================================================================

export MALLOC_TRIM_THRESHOLD_=134217728
export MALLOC_MMAP_THRESHOLD_=131072
export PYTORCH_ALLOC_CONF="expandable_segments:true,max_split_size_mb:128,garbage_collection_threshold:0.8"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_SERVICE_FORCE_INTEL=1

# ============================================================================
# System Information
# ============================================================================

set +u  # Allow unset for SLURM_JOB_ID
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
log "=== Verifying environment ==="
set -u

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

# ============================================================================
# spaCy Model Download
# ============================================================================

log "Downloading spaCy model (if needed, max 5 minutes)..."
if command -v timeout >/dev/null 2>&1; then
    timeout 300 python -m spacy download en_core_web_sm 2>&1 | head -20 || {
        log "⚠ spaCy model download failed or timed out (will skip NER features)"
        log "   This is not critical - NER features are optional"
    }
else
    python -m spacy download en_core_web_sm 2>&1 | head -20 || {
        log "⚠ spaCy model download failed (will skip NER features)"
        log "   This is not critical - NER features are optional"
    }
fi

# ============================================================================
# Jupyter Kernel Setup
# ============================================================================

KNAME="data-explore-${SLURM_JOB_ID:-$$}"
log "Installing Jupyter kernel: ${KNAME}..."
if python -m ipykernel install --user --name "${KNAME}" --display-name "Data Exploration (${KNAME})" 2>&1; then
    log "✓ Kernel installed successfully"
    trap 'jupyter kernelspec remove -y "${KNAME}" 2>/dev/null || true' EXIT
else
    log "✗ ERROR: Failed to install ipykernel"
    log "   Attempting to continue anyway..."
fi

# ============================================================================
# Notebook Configuration
# ============================================================================

NOTEBOOK_IN="src/notebooks/data_exploration_organized.ipynb"
STAMP="$(date +%Y%m%d-%H%M%S)"
NOTEBOOK_OUT="$WORK_DIR/runs/data_exploration_executed_${STAMP}.ipynb"

# ============================================================================
# Pre-flight Validation
# ============================================================================

log "Running pre-flight validation..."
VALIDATION_ERRORS=0

# Check for data files
if [ -f "$ORIG_DIR/data/processed/train.parquet" ]; then
    log "✓ Found data files in data/processed/ directory"
    DATA_SOURCE="$ORIG_DIR/data/processed"
elif [ -f "$ORIG_DIR/data/train.parquet" ]; then
    log "✓ Found data files in data/ directory"
    DATA_SOURCE="$ORIG_DIR/data"
elif [ -f "$ORIG_DIR/train.parquet" ]; then
    log "✓ Found data files in root directory"
    DATA_SOURCE="$ORIG_DIR"
else
    log "✗ ERROR: No parquet data files found!"
    log "   Expected: $ORIG_DIR/data/processed/train.parquet or $ORIG_DIR/data/train.parquet"
    VALIDATION_ERRORS=$((VALIDATION_ERRORS + 1))
fi

# Check for notebook
if [ ! -f "$ORIG_DIR/$NOTEBOOK_IN" ]; then
    log "✗ ERROR: Notebook not found: $NOTEBOOK_IN"
    VALIDATION_ERRORS=$((VALIDATION_ERRORS + 1))
else
    log "✓ Notebook found: $NOTEBOOK_IN"
fi

# Check for models directory (optional)
if [ -d "$ORIG_DIR/models" ]; then
    log "✓ Models directory found (optional)"
else
    log "⚠ WARNING: Models directory not found (will download from HuggingFace if needed)"
fi

if [ $VALIDATION_ERRORS -gt 0 ]; then
    log ""
    log "❌ PRE-FLIGHT VALIDATION FAILED: $VALIDATION_ERRORS error(s) found"
    log "   Fix errors before proceeding!"
    exit 1
fi

log "✅ Pre-flight validation passed!"
log ""

# ============================================================================
# File Copying (if using SLURM_TMPDIR)
# ============================================================================

if [ -n "${SLURM_TMPDIR:-}" ] && [ "$WORK_DIR" != "$ORIG_DIR" ]; then
    log "Using SLURM_TMPDIR: $SLURM_TMPDIR"
    log "Copying files to work directory..."
    
    # Create directory structure
    mkdir -p "$WORK_DIR/data/processed" "$WORK_DIR/data/results" "$WORK_DIR/src/notebooks"
    
    # Copy data files
    if [ -d "$DATA_SOURCE" ]; then
        if [ "$DATA_SOURCE" = "$ORIG_DIR/data/processed" ]; then
            if cp -v "$DATA_SOURCE"/train.parquet "$DATA_SOURCE"/val.parquet "$DATA_SOURCE"/test.parquet "$WORK_DIR/data/processed/" 2>/dev/null; then
                log "✓ Copied data files to $WORK_DIR/data/processed/"
            else
                log "⚠ WARNING: Some data files may be missing (continuing anyway)"
            fi
        else
            if cp -v "$DATA_SOURCE"/*.parquet "$WORK_DIR/data/processed/" 2>/dev/null; then
                log "✓ Copied data files to $WORK_DIR/data/processed/"
            else
                log "⚠ WARNING: Failed to copy some data files"
            fi
        fi
    fi
    
    # Copy models directory (if exists)
    if [ -d "$ORIG_DIR/models" ]; then
        if cp -rv "$ORIG_DIR/models" "$WORK_DIR/" 2>/dev/null; then
            log "✓ Copied models directory"
        else
            log "⚠ WARNING: Failed to copy models directory (will download if needed)"
        fi
    fi
    
    # Copy notebook
    if cp -v "$ORIG_DIR/$NOTEBOOK_IN" "$WORK_DIR/$NOTEBOOK_IN" 2>/dev/null; then
        log "✓ Copied notebook"
    else
        log "✗ ERROR: Failed to copy notebook"
        exit 1
    fi
    
    # Change to work directory
    cd "$WORK_DIR"
    log "✓ Changed to work directory: $WORK_DIR"
fi

# ============================================================================
# Resource Monitoring
# ============================================================================

MONITOR_LOG="$WORK_DIR/logs/resource_monitor.log"
(
    while true; do
        echo "$(date -Is) | RAM: $(free -h 2>/dev/null | awk '/^Mem:/ {print $3 "/" $2}' || echo "N/A") | GPU: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | awk '{print $1"/"$2"MB"}' || echo "N/A")" >> "$MONITOR_LOG"
        sleep 60
    done
) &
MONITOR_PID=$!
trap "kill $MONITOR_PID 2>/dev/null || true" EXIT

log "Resource monitoring started (PID: $MONITOR_PID)"
log "Monitor log: $MONITOR_LOG"

# ============================================================================
# Cleanup Previous Instances
# ============================================================================

log ""
log "=== Killing Previous Notebook Instances ==="
if [ -f "$ORIG_DIR/src/scripts/kill_notebook_instances.sh" ]; then
    bash "$ORIG_DIR/src/scripts/kill_notebook_instances.sh"
elif [ -f "src/scripts/kill_notebook_instances.sh" ]; then
    bash "src/scripts/kill_notebook_instances.sh"
else
    log "⚠ Kill script not found, attempting manual cleanup..."
    pkill -f "papermill.*data_exploration" 2>/dev/null || true
    pkill -f "ipykernel.*data-explore" 2>/dev/null || true
    sleep 2
    log "✓ Cleanup attempted"
fi
log ""

# ============================================================================
# Notebook Execution
# ============================================================================

log "Running papermill -> ${NOTEBOOK_OUT}"
NOTEBOOK_START=$(date +%s)

# Suppress warnings in papermill output (NVML warnings, etc.)
if ! papermill "${NOTEBOOK_IN}" "${NOTEBOOK_OUT}" -k "${KNAME}" 2>&1 | grep -v "UserWarning:" | grep -v "DeprecationWarning:" | grep -v "FutureWarning:" | grep -v "Can't initialize NVML" | tee "$WORK_DIR/logs/notebook_execution.log"; then
    NOTEBOOK_END=$(date +%s)
    NOTEBOOK_DURATION=$((NOTEBOOK_END - NOTEBOOK_START))
    log "✗ ERROR: Papermill failed after ${NOTEBOOK_DURATION}s!"
    log "Check notebook for errors in logs/data-explore-*.err"
    log "Check execution logs: $WORK_DIR/logs/notebook_execution.log"
    
    # Save failure info
    echo "{\"failed_at\": \"papermill\", \"duration_seconds\": $NOTEBOOK_DURATION, \"timestamp\": \"$(date -Is)\"}" > "$WORK_DIR/metrics/execution_failure.json"
    exit 1
fi

NOTEBOOK_END=$(date +%s)
NOTEBOOK_DURATION=$((NOTEBOOK_END - NOTEBOOK_START))
log "✓ Notebook execution completed in ${NOTEBOOK_DURATION}s"

# Stop monitoring
kill $MONITOR_PID 2>/dev/null || true
log "Done. Output: ${NOTEBOOK_OUT}"

# ============================================================================
# Copy Results Back (if using SLURM_TMPDIR)
# ============================================================================

if [ -n "${SLURM_TMPDIR:-}" ] && [ "$WORK_DIR" != "$ORIG_DIR" ]; then
    log "Copying results back to original directory: $ORIG_DIR"
    
    # Copy results directory
    if [ -d "$WORK_DIR/data/results" ]; then
        log "Copying results directory..."
        mkdir -p "$ORIG_DIR/data/results"
        if cp -rv "$WORK_DIR/data/results"/* "$ORIG_DIR/data/results/" 2>/dev/null; then
            log "✓ Copied results to $ORIG_DIR/data/results/"
        else
            log "⚠ WARNING: Some result files may not have been copied"
        fi
    fi
    
    # Copy runs directory
    if [ -d "$WORK_DIR/runs" ]; then
        log "Copying run directories..."
        if cp -rv "$WORK_DIR/runs" "$ORIG_DIR/" 2>/dev/null; then
            log "✓ Copied runs directory to $ORIG_DIR/runs/"
        fi
    fi
    
    # Copy notebook output to job-specific directory
    if [ -n "${SLURM_JOB_ID:-}" ] && [ -f "${NOTEBOOK_OUT}" ]; then
        RUN_OUT_DIR="$ORIG_DIR/runs/run_${SLURM_JOB_ID}"
        mkdir -p "$RUN_OUT_DIR"
        cp -v "${NOTEBOOK_OUT}" "$RUN_OUT_DIR/" 2>/dev/null || true
    fi
fi

# ============================================================================
# Result Validation
# ============================================================================

log "Checking for result files..."
RESULT_FILES_FOUND=0

# Expected core output files
EXPECTED_FILES=(
    "data/results/X_train.parquet"
    "data/results/X_val.parquet"
    "data/results/y_train.npy"
    "data/results/y_val.npy"
)

for file in "${EXPECTED_FILES[@]}"; do
    if [ -f "$file" ] || [ -f "$WORK_DIR/$file" ]; then
        log "✓ Found: $file"
        RESULT_FILES_FOUND=$((RESULT_FILES_FOUND + 1))
    else
        log "✗ Missing: $file"
    fi
done

# Expected embedding files (optional)
EMBEDDING_FILES=(
    "data/results/scibert_X_train.parquet"
    "data/results/sent_transformer_X_train.parquet"
    "data/results/specter2_X_train.parquet"
    "data/results/ner_features_X_train.parquet"
)

EMBEDDING_COUNT=0
for file in "${EMBEDDING_FILES[@]}"; do
    if [ -f "$file" ] || [ -f "$WORK_DIR/$file" ]; then
        log "✓ Found embedding: $file"
        EMBEDDING_COUNT=$((EMBEDDING_COUNT + 1))
    fi
done

if [ $RESULT_FILES_FOUND -lt 2 ]; then
    log "✗ ERROR: Too few result files found ($RESULT_FILES_FOUND/4 expected minimum)"
    log "   Check notebook execution logs for errors"
    
    # Generate diagnostic report
    log "Generating diagnostic report..."
    {
        echo "=== DIAGNOSTIC REPORT ==="
        echo "Timestamp: $(date -Is)"
        echo "Working directory: $WORK_DIR"
        echo "Original directory: $ORIG_DIR"
        echo ""
        echo "=== Files in data/results/ ==="
        ls -lah "$WORK_DIR/data/results" 2>/dev/null || echo "Results directory not found"
        echo ""
        echo "=== Logs directory ==="
        ls -lah "$WORK_DIR/logs" 2>/dev/null || echo "Logs directory not found"
    } > "$WORK_DIR/logs/diagnostic_report.txt"
    
    log "Diagnostic report saved to: $WORK_DIR/logs/diagnostic_report.txt"
    [ -n "${SLURM_TMPDIR:-}" ] && cp -v "$WORK_DIR/logs/diagnostic_report.txt" "$ORIG_DIR/logs/" 2>/dev/null || true
    
    exit 1
fi

# ============================================================================
# Final Summary
# ============================================================================

log ""
log "============================================================"
log "EXECUTION SUMMARY"
log "============================================================"
log "Notebook execution time: ${NOTEBOOK_DURATION}s"
log "Core result files found: $RESULT_FILES_FOUND/4"
log "Embedding files found: $EMBEDDING_COUNT/4"

# Check for metrics
if [ -d "metrics" ]; then
    METRIC_FILES=$(find metrics -name "*.json" 2>/dev/null | wc -l)
    log "Metrics files generated: $METRIC_FILES"
    
    ERROR_FILES=$(find metrics -name "error_*.json" 2>/dev/null | wc -l)
    if [ "$ERROR_FILES" -gt 0 ]; then
        log "⚠ WARNING: $ERROR_FILES error files found in metrics/"
        log "   Review error files for details"
    else
        log "✓ No error files found"
    fi
fi

# Check for logs
if [ -d "logs" ]; then
    LOG_FILES=$(find logs -name "*.log" 2>/dev/null | wc -l)
    log "Log files generated: $LOG_FILES"
fi

log "============================================================"

