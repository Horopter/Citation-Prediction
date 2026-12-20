# Version notes from the code comparison

## Canonical repo

`Citation-Prediction` is the destination because it holds the project logo (`Predicting Paper Impact.png` and `Predicting Paper Impact Square.png`) and the latest SI670 citation-prediction pipeline.

## citation-impact-networks → v0.1

This is a separate 2018 project: SNAP `cit-HepTh` / `cit-HepPh` graphs, PageRank, in-degree, and a random-forest comparison against an out-degree baseline. None of its 9 files share content with the Kaggle pipeline. It is stored as an earlier citation-impact version, not as a parent of the Kaggle code.

## Kaggle2 → v1.0 / v1.1 / v1.2

`Kaggle2` is the November 2025 working copy of the same SI670 Kaggle 2 task.

- Shared with current `main`: processed train/val/test parquet files, SPECTER2 / SciBERT / MiniLM model files, experimental notebooks, exploration notebooks, and most SLURM scripts.
- `Kaggle2` `main` still has earlier CatBoost / LightGBM / XGBoost notebooks, root-level `ensemble_predict.py`, `HOW_TO_RUN_ENSEMBLE.md`, and `MODELING_APPROACH.md`.
- Current `main` adds the logo, raw JSONL parts, model-ready feature tables, saved models, executed `runs/`, submission CSVs, leakage-test notebooks, and `src/utils/add_reference_features.py`.
- The `submission` branch keeps `submission.zip`.
- The `codefreeze-2025-11-18` tag keeps the pre-refactor pipeline (`src/pipeline.py`, `model1`–`model4` notebooks) and the 1.4 GB competition archive.

## Current main → v2.0

`main` remains the working tree. The 2026-10-18 `archive/local-2026-10-18-1792332834` branch is an empty cleanup snapshot and is left unchanged.

## Git LFS

`Citation-Prediction` exceeded its GitHub LFS budget, so the full `Kaggle2` history could not be pushed: that history references LFS objects this repo does not already store.

v1.0–v1.2 are therefore code snapshots of the `Kaggle2` tips:

- Shared LFS files keep the same pointers already present on `main` (processed parquet files and embedding models).
- Unique LFS artifacts, including `archive/f-25-si-670-kaggle-2.zip` and `submission.zip`, remain on `Horopter/Kaggle2`. Each missing file has a `.MISSING.txt` recovery note with its original LFS oid.

The original `Kaggle2` repository is unchanged and still holds the full commit history and LFS objects.
