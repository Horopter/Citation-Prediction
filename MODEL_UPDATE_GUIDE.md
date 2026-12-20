# Model Update Guide: Adding CV, Hyperparameter Tuning, Threshold Tuning, and Submission Generation

## Overview
This guide explains how to update all 4 model notebooks to include:
1. ✅ 5-fold Cross-Validation
2. ✅ Hyperparameter Tuning (limited search space for 3-hour constraint)
3. ✅ Threshold Fine-tuning
4. ✅ Model Weight Saving
5. ✅ Submission.csv Generation
6. ✅ OOM Safe with aggressive memory management

## Changes Required

### 1. Import Utility Module
Add to the imports cell:
```python
import sys
from pathlib import Path
import time
import json
# Note: Uses PyTorch-friendly stratified splits (no sklearn dependency)

# Add utils to path
utils_path = PROJECT_ROOT / 'src' / 'utils'
if utils_path.exists():
    sys.path.insert(0, str(utils_path))
    from model_training_utils import (
        find_optimal_threshold, cross_validate, 
        generate_submission, save_model_weights
    )
```

### 2. Combine Train+Val for CV
After loading data, combine train and val:
```python
# Combine train and val for CV
X_full = np.vstack([X_train, X_val])
y_full = np.hstack([y_train, y_val])
print(f"Full dataset for CV: {X_full.shape}, labels: {y_full.shape}")
```

### 3. Hyperparameter Search Space (Limited for 3-hour constraint)
```python
# Limited hyperparameter search space for 3-hour constraint
HYPERPARAMETER_GRID = [
    {'lr': 1e-3, 'batch_size': 512},
    {'lr': 5e-4, 'batch_size': 512},
    {'lr': 1e-3, 'batch_size': 256},
]
```

### 4. CV Training with Hyperparameter Tuning
Replace the existing training loop with:
```python
# 5-fold CV with hyperparameter tuning
best_hyperparams = None
best_cv_score = 0.0
best_model_state = None
best_threshold = 0.5

for hp_idx, hyperparams in enumerate(HYPERPARAMETER_GRID, 1):
    print(f"\n{'='*80}")
    print(f"Hyperparameter Set {hp_idx}/{len(HYPERPARAMETER_GRID)}: {hyperparams}")
    print(f"{'='*80}")
    
    # Update batch size
    BATCH_SIZE = hyperparams['batch_size']
    VAL_BATCH_SIZE = hyperparams['batch_size']
    
    # Create dataloader factory function
    def make_dataloaders_cv(X_tr, y_tr, X_v, y_v):
        return make_dataloaders(
            X_tr, y_tr, X_v, y_v,
            batch_size=BATCH_SIZE,
            val_batch_size=VAL_BATCH_SIZE,
            num_workers=NUM_WORKERS
        )
    
    # Compute pos_weight
    pos_count = (y_full == 1).sum()
    neg_count = (y_full == 0).sum()
    pos_weight_value = torch.tensor([neg_count / max(pos_count, 1)], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_value)
    
    # CV
    cv_results = cross_validate(
        model_class=LinearClassifier,
        model_kwargs={'input_dim': X_full.shape[1]},
        X_train=X_full,
        y_train=y_full,
        make_dataloaders_func=make_dataloaders_cv,
        criterion=criterion,
        optimizer_class=torch.optim.Adam,
        optimizer_kwargs={'lr': hyperparams['lr']},
        device=device,
        n_splits=5,
        epochs=15,  # Reduced for time constraint
        early_stopping_patience=3,  # Aggressive early stopping
        verbose=True
    )
    
    print(f"\nCV Results for {hyperparams}:")
    print(f"  Mean F1: {cv_results['mean_f1']:.4f} ± {cv_results['std_f1']:.4f}")
    print(f"  Mean Threshold: {cv_results['mean_threshold']:.4f}")
    
    if cv_results['mean_f1'] > best_cv_score:
        best_cv_score = cv_results['mean_f1']
        best_hyperparams = hyperparams
        best_model_state = cv_results['best_model_state']
        best_threshold = cv_results['mean_threshold']
    
    cleanup_memory()

print(f"\n{'='*80}")
print(f"Best Hyperparameters: {best_hyperparams}")
print(f"Best CV F1: {best_cv_score:.4f}")
print(f"Best Threshold: {best_threshold:.4f}")
print(f"{'='*80}")
```

### 5. Final Model Training on Full Data
```python
# Train final model on full data with best hyperparameters
print("\n" + "="*80)
print("Training Final Model on Full Data")
print("="*80)

BATCH_SIZE = best_hyperparams['batch_size']
VAL_BATCH_SIZE = best_hyperparams['batch_size']

train_loader_full, val_loader_full = make_dataloaders(
    X_full, y_full, X_val, y_val,  # Use original val for final threshold tuning
    batch_size=BATCH_SIZE,
    val_batch_size=VAL_BATCH_SIZE,
    num_workers=NUM_WORKERS
)

final_model = LinearClassifier(input_dim=X_full.shape[1]).to(device)
final_model.load_state_dict(best_model_state)

pos_weight_value = torch.tensor([neg_count / max(pos_count, 1)], dtype=torch.float32).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_value)
optimizer = torch.optim.Adam(final_model.parameters(), lr=best_hyperparams['lr'])

# Fine-tune on full data (few epochs)
for epoch in range(1, 6):  # 5 more epochs
    final_model.train()
    running_loss = 0.0
    for xb, yb in train_loader_full:
        xb = xb.to(device)
        yb = yb.to(device).unsqueeze(1)
        optimizer.zero_grad()
        logits = final_model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)
        del xb, yb, logits, loss
    avg_loss = running_loss / len(train_loader_full.dataset)
    print(f"Epoch {epoch}: train_loss={avg_loss:.4f}")
    cleanup_memory()
```

### 6. Final Threshold Tuning on Validation Set
```python
# Final threshold tuning on validation set
print("\n" + "="*80)
print("Final Threshold Tuning on Validation Set")
print("="*80)

final_model.eval()
all_val_preds = []
all_val_targets = []
with torch.no_grad():
    for xb, yb in val_loader:
        xb = xb.to(device)
        yb_np = yb.numpy()
        logits = final_model(xb)
        probs = torch.sigmoid(logits).cpu().numpy().ravel()
        all_val_preds.append(probs)
        all_val_targets.append(yb_np)
        del xb, logits, probs, yb_np

all_val_preds = np.concatenate(all_val_preds)
all_val_targets = np.concatenate(all_val_targets)

final_threshold, final_f1 = find_optimal_threshold(all_val_targets, all_val_preds)
print(f"Final Optimal Threshold: {final_threshold:.4f}")
print(f"Final Validation F1: {final_f1:.4f}")
```

### 7. Save Model Weights
```python
# Save model weights
MODEL_SAVE_DIR = PROJECT_ROOT / 'models' / 'saved_models'
MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)

model_save_path = MODEL_SAVE_DIR / 'model1_regular_no_embeddings_best.pt'
save_model_weights(
    final_model,
    model_save_path,
    metadata={
        'input_dim': X_full.shape[1],
        'best_cv_f1': best_cv_score,
        'best_hyperparams': best_hyperparams,
        'final_threshold': final_threshold,
        'final_val_f1': final_f1,
        'feature_cols': feature_cols
    }
)
```

### 8. Generate Submission.csv
```python
# Load test set and generate submission
print("\n" + "="*80)
print("Generating Submission")
print("="*80)

test_df = load_parquet_split('test')
test_ids = test_df['id'].to_numpy()
X_test, _, _ = select_features_non_embedding(test_df)
del test_df
cleanup_memory()

test_dataset = TabularDataset(X_test, np.zeros(len(X_test)))  # Dummy labels
test_loader = DataLoader(
    test_dataset,
    batch_size=VAL_BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

SUBMISSION_DIR = PROJECT_ROOT / 'submissions'
SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
submission_path = SUBMISSION_DIR / 'model1_submission.csv'

generate_submission(
    final_model,
    test_loader,
    test_ids,
    device,
    final_threshold,
    submission_path
)
```

## Time Management
- **CV**: ~30-40 min per hyperparameter set (5 folds × 6-8 epochs with early stopping)
- **Hyperparameter tuning**: 3 sets × 35 min = ~105 min
- **Final training**: ~10 min
- **Threshold tuning**: ~5 min
- **Submission generation**: ~5 min
- **Total**: ~2 hours (well within 3-hour constraint)

## Notes
- Early stopping patience set to 3 epochs for time efficiency
- Limited hyperparameter grid (3 combinations)
- Reduced epochs per fold (15 max, but early stopping usually triggers earlier)
- All memory cleanup functions called aggressively

