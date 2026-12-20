# Kaggle Dataset: f-25-si-670-kaggle-2

## Dataset Overview

This dataset contains academic papers from OpenAlex in JSONL format. The task appears to be a binary classification problem.

## Files

- **train.jsonl**: 960,000 training samples with labels
- **val.jsonl**: 120,000 validation samples with labels  
- **test.no_label.jsonl**: 120,000 test samples without labels

## Data Structure

Each record contains:
- **Metadata**: `work_id`, `id`, `title`, `display_name`, `type`, `publication_year`, `publication_date`, etc.
- **Authors**: `authorships` array with author information and affiliations
- **Concepts**: Array of research concepts/topics with relevance scores
- **Abstract**: Text abstract (present in ~55% of records)
- **Open Access Info**: `open_access` object with OA status
- **Locations**: Publication locations and sources
- **Related Works**: Array of related work IDs
- **Label**: Binary label (0 or 1) - only in train and val files

## Label Distribution

From a sample of training data:
- **Label 0**: ~92% (majority class)
- **Label 1**: ~8% (minority class)

This is an imbalanced classification problem.

## Key Statistics (from sample)

- **Publication Years**: 2018-2022
- **Abstract Coverage**: ~55% of records have abstracts
- **Average Concepts**: ~10 concepts per paper
- **Concept Range**: 1-32 concepts per paper

## Project Structure

See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for detailed folder organization and data flow.

## Usage

### Data Preparation

1. **Convert JSONL to Parquet** (if needed):
   ```bash
   python3 src/scripts/convert_to_parquet.py
   ```
   This converts JSONL files from `data/raw/` to parquet files in `data/processed/`.

### Model Training

Models are trained using Jupyter notebooks in `src/notebooks/`:

1. **XGBoost Model**:
   ```bash
   cd src/notebooks
   jupyter notebook model_xgboost_all_features.ipynb
   ```

2. **LightGBM Model**:
   ```bash
   jupyter notebook model_lightgbm_all_features.ipynb
   ```

3. **CatBoost Model**:
   ```bash
   jupyter notebook model_catboost_all_features.ipynb
   ```

4. **PyTorch MLP Model**:
   ```bash
   jupyter notebook model_pytorch_mlp_all_features.ipynb
   ```

Each notebook:
- Loads feature-engineered data from `data/model_ready/`
- Trains the model with hyperparameter tuning
- Saves the trained model to `models/saved_models/`
- Generates predictions in `data/submission_files/`

### Ensemble Prediction

After training individual models, generate ensemble predictions:

```bash
# Basic usage - uses all models with weighted mean ensemble
python3 ensemble_predict.py

# Use specific models only
python3 ensemble_predict.py --models model_xgboost model_lightgbm model_catboost

# Try different ensemble methods
python3 ensemble_predict.py --method geometric_mean
```

See [HOW_TO_RUN_ENSEMBLE.md](../HOW_TO_RUN_ENSEMBLE.md) for detailed usage.

### GreatLakes Deployment

For cluster deployment:

1. **Run Ensemble on GreatLakes**:
   ```bash
   sbatch run_ensemble_greatlakes.sh
   ```

**Note:** Ensure all models are trained and saved in `models/saved_models/` before running ensemble.

## Data Loading Example

```python
import json

def load_jsonl(filepath):
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

# Load training data
train_data = load_jsonl('train.jsonl')
```

