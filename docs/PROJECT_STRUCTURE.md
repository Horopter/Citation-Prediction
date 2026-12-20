# Project Structure

## Folder Organization

```
Kaggle2/
├── docs/                      # Documentation files
│   └── PROJECT_STRUCTURE.md   # This file
├── README.md                  # Project overview and quick start
├── data/README.md             # Dataset overview and structure
├── logs/                      # Log files (empty, cleaned)
├── runs/                      # Execution outputs
│   └── model_xgboost_output.ipynb  # XGBoost model training notebook
├── data/                      # Data directory
│   ├── raw/                   # Input JSONL files
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   └── test.no_label.jsonl
│   ├── processed/             # Processed parquet files (converted from JSONL)
│   │   ├── train.parquet
│   │   ├── val.parquet
│   │   └── test.parquet
│   ├── model_ready/           # Feature-engineered data ready for modeling
│   │   ├── train_model_ready.parquet
│   │   ├── val_model_ready.parquet
│   │   ├── test_model_ready.parquet
│   │   ├── *_engineered.parquet  # Additional engineered features
│   │   └── *.csv              # Feature analysis reports
│   ├── submission_files/      # Model predictions and submissions
│   │   ├── submission_ensemble.csv  # Final ensemble predictions
│   │   └── submission_model_*.csv    # Individual model predictions
│   └── nltk_data/             # NLTK data files
├── models/                    # Model files
│   ├── saved_models/          # Trained model checkpoints (.pkl)
│   │   ├── model_catboost_all_features_best.pkl
│   │   ├── model_lightgbm_all_features_best.pkl
│   │   ├── model_mlp_all_features_best.pkl
│   │   └── model_pytorch_mlp_all_features_best.pkl
│   ├── allenai_scibert_scivocab_uncased/  # SciBERT model
│   ├── allenai_specter2/       # SPECTER2 model
│   └── sentence-transformers_all-MiniLM-L6-v2/  # Sentence transformer
├── src/                       # Source code
│   ├── notebooks/             # Main training notebooks
│   │   ├── model_xgboost_all_features.ipynb
│   │   ├── model_lightgbm_all_features.ipynb
│   │   ├── model_catboost_all_features.ipynb
│   │   ├── model_pytorch_mlp_all_features.ipynb
│   │   └── data_exploration_*.ipynb
│   ├── experimental/          # Experimental model notebooks (24 files)
│   ├── scripts/               # Python and shell scripts
│   │   ├── convert_to_parquet.py  # JSONL to Parquet converter
│   │   └── run_*.sh           # Model training scripts
│   └── utils/                 # Utility modules
│       ├── model_training_utils.py  # Shared training utilities
│       └── pca_utils.py       # PCA utilities
├── venv/                      # Python virtual environment
├── ensemble_predict.py        # Ensemble prediction script
├── test_ensemble_methods.py   # Ensemble testing script
├── run_ensemble_greatlakes.sh # GreatLakes cluster ensemble script
├── requirements.txt           # Python dependencies
├── MODELING_APPROACH.md       # Modeling approach summary
└── HOW_TO_RUN_ENSEMBLE.md     # Ensemble usage guide
```

## Data Flow

1. **Raw Data**: `data/raw/` - JSONL files (train, val, test)
2. **Processed Data**: `data/processed/` - Parquet files (converted from JSONL)
3. **Model-Ready Data**: `data/model_ready/` - Feature-engineered data with:
   - Regular numeric features (54 features)
   - Text embeddings (sentence transformers, SciBERT, SPECTER2)
   - Feature analysis reports (correlations, ANOVA, etc.)
4. **Trained Models**: `models/saved_models/` - Saved model checkpoints
5. **Predictions**: `data/submission_files/` - Final submission files

## File Locations

- **Documentation**: 
  - `README.md` - Project overview and quick start
  - `data/README.md` - Dataset overview and structure
  - `docs/PROJECT_STRUCTURE.md` - This file
  - `MODELING_APPROACH.md` - Modeling approach summary
  - `HOW_TO_RUN_ENSEMBLE.md` - Ensemble usage guide
- **Data**: 
  - Input: `data/raw/` (JSONL files)
  - Processed: `data/processed/` (parquet files)
  - Model-ready: `data/model_ready/` (feature-engineered parquet files)
  - Submissions: `data/submission_files/` (CSV predictions)
- **Models**: 
  - Saved: `models/saved_models/` (trained model checkpoints)
  - Embeddings: `models/allenai_*/`, `models/sentence-transformers_*/`
- **Notebooks**: 
  - Main: `src/notebooks/` (production model training)
  - Experimental: `src/experimental/` (exploratory models)
  - Runs: `runs/` (execution outputs)

## Path References

- **Training Notebooks** read from: `data/model_ready/` (feature-engineered parquet files)
- **Training Notebooks** write to: `models/saved_models/` (trained models) and `data/submission_files/` (predictions)
- **Ensemble Script** reads from: `models/saved_models/` and `data/model_ready/test_model_ready.parquet`
- **Ensemble Script** writes to: `data/submission_files/submission_ensemble.csv`
- **Scripts** location: `src/scripts/` (Python and shell scripts)
