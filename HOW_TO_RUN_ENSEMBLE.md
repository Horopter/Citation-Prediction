# How to Run Ensemble Prediction

## Quick Start

```bash
# Basic usage - uses all models with weighted mean ensemble
python3 ensemble_predict.py
```

This will:
1. Load all models from `models/saved_models/`
2. Load test data from `data/model_ready/test_model_ready.parquet`
3. Generate ensemble predictions
4. Save submission to `data/submission_files/submission_ensemble.csv`

## Prerequisites

1. **Test data**: `data/model_ready/test_model_ready.parquet` must exist
2. **Saved models**: At least one model file in `models/saved_models/` (e.g., `model_xgboost_all_features_best.pkl`)
3. **Python packages**: 
   - `polars` (required)
   - `numpy` (required)
   - `torch` (optional, only needed for PyTorch MLP models)

## Installation

If packages are missing:

```bash
# Activate your virtual environment first
source venv/bin/activate

# Install required packages
pip install polars numpy

# Optional: For PyTorch MLP models
pip install torch
```

## Usage Examples

### 1. Basic Ensemble (All Models)
```bash
python3 ensemble_predict.py
```

### 2. Use Specific Models Only
```bash
python3 ensemble_predict.py --models model_xgboost model_lightgbm model_catboost
```

### 3. Try Different Ensemble Methods

**Majority Voting:**
```bash
python3 ensemble_predict.py --method vote
```

**Geometric Mean:**
```bash
python3 ensemble_predict.py --method geometric_mean
```

**Simple Average:**
```bash
python3 ensemble_predict.py --method mean
```

**Rank-based:**
```bash
python3 ensemble_predict.py --method rank_mean
```

### 4. Custom Threshold
```bash
python3 ensemble_predict.py --threshold 0.4
```

### 5. Different Tie-Breaking Strategy
```bash
# Conservative (predict negative on ties)
python3 ensemble_predict.py --tie-breaker conservative

# Aggressive (predict positive on ties)
python3 ensemble_predict.py --tie-breaker aggressive

# Use probability mean to break ties
python3 ensemble_predict.py --tie-breaker prob_mean
```

### 6. Use GPU for PyTorch Models
```bash
python3 ensemble_predict.py --device cuda
```

### 7. Custom Paths
```bash
python3 ensemble_predict.py \
    --test-data data/model_ready/test_model_ready.parquet \
    --models-dir models/saved_models \
    --output data/submission_files/my_ensemble.csv
```

## Command Line Options

```
--test-data PATH          Path to test data parquet file
                          Default: data/model_ready/test_model_ready.parquet

--models-dir PATH         Directory containing saved model .pkl files
                          Default: models/saved_models

--output PATH             Output submission file path
                          Default: data/submission_files/submission_ensemble.csv

--models [MODELS ...]     Specific model files to use (optional)
                          Example: --models model_xgboost model_lightgbm

--method METHOD           Ensemble method:
                          - mean: Simple average
                          - weighted_mean: Weighted by performance (default)
                          - geometric_mean: Geometric mean
                          - rank_mean: Rank-based averaging
                          - vote: Majority voting

--threshold FLOAT         Classification threshold (auto if not specified)
                          Uses average of model thresholds if available

--tie-breaker STRATEGY    Tie-breaking strategy:
                          - conservative: Predict negative (default)
                          - aggressive: Predict positive
                          - prob_mean: Use probability mean

--device DEVICE           Device for PyTorch models (cpu or cuda)
                          Default: cpu
```

## Output

The script generates a CSV file with two columns:
- `work_id`: Work identifier
- `label`: Binary prediction (0 or 1)

Example:
```csv
work_id,label
W1234567890,0
W2345678901,1
W3456789012,0
...
```

## Troubleshooting

### Error: "Test data not found"
- Make sure `data/model_ready/test_model_ready.parquet` exists
- Check the path is correct

### Error: "No model files found"
- Ensure model files are in `models/saved_models/`
- Model files should be named `model_*_all_features_best.pkl`

### Error: "PyTorch not available"
- This is only a warning if you have PyTorch MLP models
- Install: `pip install torch`
- Or skip PyTorch models: `--models model_xgboost model_lightgbm model_catboost`

### Error: "Feature mismatch"
- Models were trained with different preprocessing
- Make sure all models use the same data preprocessing pipeline

## Tips

1. **Start with default settings**: `python3 ensemble_predict.py`
2. **Try different methods**: Weighted mean usually works best
3. **Check individual models first**: If ensemble fails, check individual model predictions
4. **Use GPU for speed**: If you have PyTorch models and GPU: `--device cuda`

