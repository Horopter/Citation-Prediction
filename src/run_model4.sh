#!/bin/bash

#SBATCH --job-name=model4
#SBATCH --account=eecs442f25_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=2:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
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
export VENV_DIR="$ORIG_DIR/venv"

# ============================================================================
# Logging Functions
# ============================================================================

log() {
    echo "$@" >&1
    echo "$@" >&2
    sync 2>/dev/null || true
}

# ============================================================================
# Virtual Environment Setup
# ============================================================================

log "Activating virtual environment: $VENV_DIR"
if [ ! -d "$VENV_DIR" ]; then
    log "✗ ERROR: Virtual environment not found: $VENV_DIR"
    exit 1
fi
source "$VENV_DIR/bin/activate"
export VIRTUAL_ENV_DISABLE_PROMPT=1

mkdir -p "$WORK_DIR/runs" "$WORK_DIR/logs" "$WORK_DIR/data/submission_files"
ln -snf "$WORK_DIR/runs" runs 2>/dev/null || true

# ============================================================================
# Environment Variables for Performance
# ============================================================================

export PYTORCH_ALLOC_CONF="expandable_segments:true,max_split_size_mb:128"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

# ============================================================================
# System Information
# ============================================================================

set +u
log "=========================================="
log "JOB STARTUP INFORMATION"
log "=========================================="
log "Host:        $(hostname)"
log "Date:        $(date -Is)"
log "SLURM_JOBID: ${SLURM_JOB_ID:-none}"
log "Working directory: $(pwd)"
log "Python:      $(which python 2>/dev/null || echo 'not found')"
log "=========================================="
set -u

# ============================================================================
# Verify Environment
# ============================================================================

log "Verifying Python environment..."
if python -c "import sys; import papermill; import ipykernel; print('✓ Basic packages available', flush=True)" 2>/dev/null; then
    log "✓ Python environment verified"
else
    log "⚠ WARNING: Could not verify all packages"
fi

# ============================================================================
# Jupyter Kernel Setup
# ============================================================================

KNAME="model4-${SLURM_JOB_ID:-$$}"
log "Installing Jupyter kernel: ${KNAME}..."
if python -m ipykernel install --user --name "${KNAME}" --display-name "Model 4 (${KNAME})" 2>&1; then
    log "✓ Kernel installed successfully"
    trap 'jupyter kernelspec remove -y "${KNAME}" 2>/dev/null || true' EXIT
fi

# ============================================================================
# Notebook Configuration
# ============================================================================

NOTEBOOK_IN="src/notebooks/model4_reg_plus_all_embeddings_pca_linear.ipynb"
STAMP="$(date +%Y%m%d-%H%M%S)"
NOTEBOOK_OUT="$WORK_DIR/runs/model4_executed_${STAMP}.ipynb"

# ============================================================================
# Pre-flight Validation
# ============================================================================

log "Running pre-flight validation..."
VALIDATION_ERRORS=0

# Check for model-ready files
if [ -f "$ORIG_DIR/data/model_ready/train_model_ready.parquet" ]; then
    log "✓ Found model-ready files"
elif [ -f "$WORK_DIR/data/model_ready/train_model_ready.parquet" ]; then
    log "✓ Found model-ready files (in work dir)"
else
    log "✗ ERROR: Model-ready files not found!"
    log "   Expected: $ORIG_DIR/data/model_ready/train_model_ready.parquet"
    log "   Please run data_exploration_next_steps.ipynb first"
    VALIDATION_ERRORS=$((VALIDATION_ERRORS + 1))
fi

# Check for notebook
if [ ! -f "$ORIG_DIR/$NOTEBOOK_IN" ]; then
    log "✗ ERROR: Notebook not found: $NOTEBOOK_IN"
    VALIDATION_ERRORS=$((VALIDATION_ERRORS + 1))
else
    log "✓ Notebook found: $NOTEBOOK_IN"
fi

if [ $VALIDATION_ERRORS -gt 0 ]; then
    log "❌ PRE-FLIGHT VALIDATION FAILED: $VALIDATION_ERRORS error(s) found"
    exit 1
fi

log "✅ Pre-flight validation passed!"

# ============================================================================
# File Copying (if using SLURM_TMPDIR)
# ============================================================================

if [ -n "${SLURM_TMPDIR:-}" ] && [ "$WORK_DIR" != "$ORIG_DIR" ]; then
    log "Using SLURM_TMPDIR: $SLURM_TMPDIR"
    mkdir -p "$WORK_DIR/data/model_ready" "$WORK_DIR/data/submission_files" "$WORK_DIR/src/notebooks"
    
    if [ -d "$ORIG_DIR/data/model_ready" ]; then
        cp -rv "$ORIG_DIR/data/model_ready"/* "$WORK_DIR/data/model_ready/" 2>/dev/null || true
        log "✓ Copied model_ready files"
    fi
    
    cp -v "$ORIG_DIR/$NOTEBOOK_IN" "$WORK_DIR/$NOTEBOOK_IN" 2>/dev/null || exit 1
    cd "$WORK_DIR"
fi

# ============================================================================
# Cleanup Previous Instances
# ============================================================================

log "=== Killing Previous Notebook Instances ==="
pkill -f "papermill.*model4" 2>/dev/null || true
pkill -f "ipykernel.*model4" 2>/dev/null || true
sleep 2
log "✓ Cleanup attempted"

# ============================================================================
# Notebook Execution
# ============================================================================

log "Running papermill -> ${NOTEBOOK_OUT}"
NOTEBOOK_START=$(date +%s)

if ! papermill "${NOTEBOOK_IN}" "${NOTEBOOK_OUT}" -k "${KNAME}" 2>&1 | grep -v "UserWarning:" | grep -v "DeprecationWarning:" | tee "$WORK_DIR/logs/notebook_execution.log"; then
    NOTEBOOK_END=$(date +%s)
    NOTEBOOK_DURATION=$((NOTEBOOK_END - NOTEBOOK_START))
    log "✗ ERROR: Papermill failed after ${NOTEBOOK_DURATION}s!"
    exit 1
fi

NOTEBOOK_END=$(date +%s)
NOTEBOOK_DURATION=$((NOTEBOOK_END - NOTEBOOK_START))
log "✓ Notebook execution completed in ${NOTEBOOK_DURATION}s"

# ============================================================================
# Copy Results Back
# ============================================================================

if [ -n "${SLURM_TMPDIR:-}" ] && [ "$WORK_DIR" != "$ORIG_DIR" ]; then
    log "Copying results back..."
    
    if [ -d "$WORK_DIR/data/submission_files" ]; then
        mkdir -p "$ORIG_DIR/data/submission_files"
        cp -rv "$WORK_DIR/data/submission_files"/* "$ORIG_DIR/data/submission_files/" 2>/dev/null || true
    fi
    
    if [ -n "${SLURM_JOB_ID:-}" ] && [ -f "${NOTEBOOK_OUT}" ]; then
        RUN_OUT_DIR="$ORIG_DIR/runs/run_${SLURM_JOB_ID}"
        mkdir -p "$RUN_OUT_DIR"
        cp -v "${NOTEBOOK_OUT}" "$RUN_OUT_DIR/" 2>/dev/null || true
    fi
fi

# ============================================================================
# Result Validation
# ============================================================================

log "Checking for submission file..."
if [ -f "data/submission_files/submission_model4.csv" ] || [ -f "$WORK_DIR/data/submission_files/submission_model4.csv" ]; then
    log "✓ Found submission file: submission_model4.csv"
else
    log "✗ WARNING: Submission file not found"
fi

log ""
log "============================================================"
log "EXECUTION SUMMARY"
log "============================================================"
log "Notebook execution time: ${NOTEBOOK_DURATION}s"
log "============================================================"

