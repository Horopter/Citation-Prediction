#!/bin/bash
#SBATCH --job-name=ensemble_predict
#SBATCH --account=si670f25_class
#SBATCH --partition=standard
#SBATCH --time=1:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/ensemble_%j.out
#SBATCH --error=logs/ensemble_%j.err

# Run ensemble prediction
cd /gpfs/accounts/si670f25_class_root/si670f25_class/santoshd/Kaggle_2

# Activate conda environment if needed
# module load python3.11-anaconda/2024.02
# source activate your_env_name

# Run ensemble prediction
python3 ensemble_predict.py \
  --test-data data/model_ready/test_model_ready.parquet \
  --models-dir models/saved_models \
  --output data/submission_files/submission_ensemble.csv \
  --method mean

echo "✅ Ensemble prediction completed!"
echo "Submission file: data/submission_files/submission_ensemble.csv"
