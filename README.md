# Citation Prediction Project

A comprehensive machine learning pipeline for binary classification of academic papers using ensemble methods and state-of-the-art text embeddings.

## Overview

This project implements a multi-model ensemble approach for predicting citations in academic papers. It combines traditional feature engineering with pre-trained text embeddings (SciBERT, SPECTER2, Sentence Transformers) and uses multiple model architectures (XGBoost, LightGBM, CatBoost, MLP) with a weighted ensemble strategy.

## Key Features

- **Multi-Model Ensemble**: Combines 5 different model architectures
- **Advanced Feature Engineering**: 54 regular features + 1,920 embedding dimensions
- **Class Imbalance Handling**: SMOTETomek resampling
- **Robust Evaluation**: 5-fold cross-validation with hyperparameter tuning
- **Production-Ready**: OOM-resistant design with chunked processing
- **GreatLakes Compatible**: SLURM scripts for cluster deployment

## Quick Start

### Prerequisites

```bash
# Install dependencies
pip install -r requirements.txt
```

### Data Preparation

1. Place raw JSONL files in `data/raw/`:
   - `train.jsonl`
   - `val.jsonl`
   - `test.no_label.jsonl`

2. Convert to Parquet format:
   ```bash
   python3 src/scripts/convert_to_parquet.py
   ```

### Model Training

Train individual models using Jupyter notebooks in `src/notebooks/`:

```bash
# XGBoost
jupyter notebook src/notebooks/model_xgboost_all_features.ipynb

# LightGBM
jupyter notebook src/notebooks/model_lightgbm_all_features.ipynb

# CatBoost
jupyter notebook src/notebooks/model_catboost_all_features.ipynb

# PyTorch MLP
jupyter notebook src/notebooks/model_pytorch_mlp_all_features.ipynb
```

### Ensemble Prediction

After training all models, generate ensemble predictions:

```bash
# Basic usage - weighted mean ensemble
python3 ensemble_predict.py

# Use specific models
python3 ensemble_predict.py --models model_xgboost model_lightgbm model_catboost

# Try different ensemble methods
python3 ensemble_predict.py --method geometric_mean
```

See [HOW_TO_RUN_ENSEMBLE.md](HOW_TO_RUN_ENSEMBLE.md) for detailed usage.

### GreatLakes Cluster Deployment

```bash
# Submit ensemble job
sbatch run_ensemble_greatlakes.sh
```

## Project Structure

```
Kaggle2/
├── data/                    # Data directory
│   ├── raw/                 # Input JSONL files
│   ├── processed/           # Processed parquet files
│   ├── model_ready/         # Feature-engineered data
│   └── submission_files/    # Model predictions
├── models/                  # Model files
│   └── saved_models/       # Trained model checkpoints
├── src/                     # Source code
│   ├── notebooks/           # Training notebooks
│   ├── scripts/             # Python and shell scripts
│   └── utils/               # Utility modules
├── docs/                    # Documentation
├── ensemble_predict.py      # Ensemble prediction script
└── requirements.txt         # Python dependencies
```

See [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) for detailed structure.

## Modeling Approach

The project uses a unified preprocessing pipeline with:
- **Feature Engineering**: 54 regular features + embeddings from 3 pre-trained models
- **Preprocessing**: PCA compression (for tree models), StandardScaler, SMOTETomek
- **Training**: 5-fold CV, hyperparameter tuning, threshold optimization
- **Ensemble**: Weighted averaging based on validation F1 scores

See [MODELING_APPROACH.md](MODELING_APPROACH.md) for comprehensive details.

## Documentation

- [Dataset Information](data/README.md) - Kaggle dataset details
- [Project Structure](docs/PROJECT_STRUCTURE.md) - Folder organization and data flow
- [Modeling Approach](MODELING_APPROACH.md) - Technical approach summary
- [Ensemble Guide](HOW_TO_RUN_ENSEMBLE.md) - Ensemble prediction usage

## Models Trained

1. **XGBoost** - Gradient boosting with tree-based learning
2. **LightGBM** - Optimized gradient boosting
3. **CatBoost** - Gradient boosting with categorical handling
4. **sklearn MLP** - Multi-layer perceptron neural network
5. **PyTorch MLP** - Deep neural network with batch normalization

## Requirements

- Python 3.8+
- See `requirements.txt` for full dependency list
- PyTorch (for PyTorch MLP model)
- CUDA (optional, for GPU acceleration)

## License

This project is for academic/educational purposes.

## Author

Citation Prediction Project - SI 670 F25

