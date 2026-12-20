#!/bin/bash
# Create a safe zip file of the project excluding large files and problematic directories
# This avoids "zip bomb" detection errors

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

# Default output name
OUTPUT_NAME="${1:-Kaggle2_safe.zip}"
OUTPUT_PATH="$(cd "$(dirname "$OUTPUT_NAME")" && pwd)/$(basename "$OUTPUT_NAME")"

echo "Creating safe zip file: $OUTPUT_PATH"
echo "Excluding large files and problematic directories..."
echo ""

# Directories and files to exclude
EXCLUDE_PATTERNS=(
    # Virtual environments
    "venv/"
    "*.venv/"
    "__pycache__/"
    "*.pyc"
    "*.pyo"
    "*.pyd"
    ".Python"
    
    # Note: data/ and models/ folders are INCLUDED (user requested)
    # Only exclude nltk_data which can be regenerated
    "data/nltk_data/"
    
    # Cache directories
    ".cache/"
    ".pip-cache/"
    ".pytest_cache/"
    ".mypy_cache/"
    ".ruff_cache/"
    ".ipynb_checkpoints/"
    
    # Build artifacts
    "build/"
    "dist/"
    "*.egg-info/"
    ".eggs/"
    
    # IDE files
    ".vscode/"
    ".idea/"
    "*.swp"
    "*.swo"
    "*~"
    ".DS_Store"
    
    # Logs (can be large)
    "logs/*.log"
    "logs/*.out"
    "logs/*.err"
    
    # Temporary files
    "*.tmp"
    "*.temp"
    "tmp/"
    "temp/"
    
    # Git
    ".git/"
    ".gitignore"
    
    # SLURM temporary directories
    "runs/"
    "weights/"
    
    # Jupyter
    ".jupyter/"
    "*.ipynb_checkpoints"
    
    # OS files
    ".DS_Store"
    "Thumbs.db"
    "desktop.ini"
)

# Build exclude arguments for zip
EXCLUDE_ARGS=()
for pattern in "${EXCLUDE_PATTERNS[@]}"; do
    EXCLUDE_ARGS+=(-x "$pattern")
done

# Create zip file
if command -v zip >/dev/null 2>&1; then
    # Use zip command with exclusions
    zip -r "$OUTPUT_PATH" . \
        "${EXCLUDE_ARGS[@]}" \
        -x "*.zip" \
        -x "$(basename "$OUTPUT_PATH")" \
        2>&1 | grep -v "adding:" | grep -v "updating:" || true
    
    echo ""
    echo "✓ Zip file created: $OUTPUT_PATH"
    echo ""
    
    # Show zip file info
    ZIP_SIZE=$(du -h "$OUTPUT_PATH" | cut -f1)
    ZIP_FILES=$(unzip -l "$OUTPUT_PATH" 2>/dev/null | tail -1 | awk '{print $2}')
    echo "  Size: $ZIP_SIZE"
    echo "  Files: $ZIP_FILES"
    echo ""
    echo "Key exclusions (to prevent zip bomb detection):"
    echo "  ✓ Virtual environment: venv/ directory (1.5GB+)"
    echo "  ✓ Cache directories: .cache/, .pip-cache/, etc."
    echo "  ✓ Build artifacts and temporary files"
    echo ""
    echo "Note: data/ and models/ folders are INCLUDED in this zip file."
    echo ""
    echo "⚠ WARNING: This zip includes large data and model files."
    echo "   The zip file may be large (10GB+). Ensure you have sufficient disk space."
    
elif command -v 7z >/dev/null 2>&1; then
    # Fallback to 7z if zip is not available
    echo "Using 7z instead of zip..."
    7z a "$OUTPUT_PATH" . \
        -xr@"$PROJECT_ROOT/.gitignore" \
        -xr!venv \
        -xr!data/nltk_data \
        -xr!.cache \
        -xr!.pip-cache \
        -xr!*.pyc \
        -xr!__pycache__ \
        -xr!.ipynb_checkpoints
    
    echo ""
    echo "✓ Zip file created: $OUTPUT_PATH"
    
else
    echo "✗ ERROR: Neither 'zip' nor '7z' command found"
    echo "   Install zip: brew install zip (macOS) or apt-get install zip (Linux)"
    exit 1
fi

