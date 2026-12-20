#!/usr/bin/env python3
"""
Test different ensemble methods and configurations to find optimal setup.
"""
import polars as pl
import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve
from pathlib import Path
import pickle
import sys

def load_model_predictions(val_df, models_dir):
    """Load probability predictions from all models."""
    model_probas = {}
    
    for model_file in sorted(models_dir.glob("model_*_all_features_best.pkl")):
        try:
            with open(model_file, 'rb') as f:
                model_data = pickle.load(f)
            
            model_name = model_file.stem.replace('_all_features_best', '')
            
            # Prepare features
            is_pytorch = 'model_state_dict' in model_data
            
            if is_pytorch:
                from ensemble_predict import prepare_features_pytorch
                X = prepare_features_pytorch(val_df, model_data)
                
                # Predict
                try:
                    import torch
                    from ensemble_predict import predict_pytorch_model
                    y_proba = predict_pytorch_model(model_data, X, device='cpu')
                    model_probas[model_name] = y_proba
                    print(f"✅ Loaded {model_name}: {y_proba.shape}")
                except Exception as e:
                    print(f"⚠️  Skipping {model_name}: {e}")
                    continue
            else:
                from ensemble_predict import prepare_features_sklearn, predict_sklearn_model
                X = prepare_features_sklearn(val_df, model_data)
                y_proba = predict_sklearn_model(model_data, X)
                model_probas[model_name] = y_proba
                print(f"✅ Loaded {model_name}: {y_proba.shape}")
                
        except Exception as e:
            print(f"⚠️  Error loading {model_file.name}: {e}")
            continue
    
    return model_probas


def test_ensemble_methods(model_probas, y_true):
    """Test different ensemble methods and find optimal threshold."""
    results = []
    
    model_names = list(model_probas.keys())
    predictions = np.array([model_probas[name] for name in model_names])
    
    print("\n" + "=" * 80)
    print("TESTING ENSEMBLE METHODS")
    print("=" * 80)
    
    # Method 1: Simple Mean
    print("\n1. Simple Mean (equal weights)")
    ensemble_proba = np.mean(predictions, axis=0)
    best_thresh, best_f1 = find_optimal_threshold(ensemble_proba, y_true)
    results.append({
        'method': 'mean',
        'threshold': best_thresh,
        'f1': best_f1,
        'proba': ensemble_proba
    })
    print(f"   Best F1: {best_f1:.4f} at threshold {best_thresh:.4f}")
    
    # Method 2: Weighted Mean (squared weights)
    print("\n2. Weighted Mean (squared weights)")
    # Load weights from models
    models_dir = Path("models/saved_models")
    weights = []
    for name in model_names:
        model_file = models_dir / f"model_{name}_all_features_best.pkl"
        with open(model_file, 'rb') as f:
            md = pickle.load(f)
        best_f1 = md.get('best_f1') or md.get('best_cv_score', 0)
        weight = best_f1 ** 2 if best_f1 > 0 else 1.0
        weights.append(weight)
    
    weights = np.array(weights)
    weights = weights / weights.sum()
    print(f"   Weights: {dict(zip(model_names, weights.round(3)))}")
    ensemble_proba = np.average(predictions, axis=0, weights=weights)
    best_thresh, best_f1 = find_optimal_threshold(ensemble_proba, y_true)
    results.append({
        'method': 'weighted_mean_squared',
        'threshold': best_thresh,
        'f1': best_f1,
        'proba': ensemble_proba
    })
    print(f"   Best F1: {best_f1:.4f} at threshold {best_thresh:.4f}")
    
    # Method 3: Weighted Mean (linear weights)
    print("\n3. Weighted Mean (linear weights)")
    weights_linear = np.array([md.get('best_f1') or md.get('best_cv_score', 0) 
                              for md in [pickle.load(open(models_dir / f"model_{name}_all_features_best.pkl", 'rb')) 
                                        for name in model_names]])
    weights_linear = weights_linear / weights_linear.sum()
    print(f"   Weights: {dict(zip(model_names, weights_linear.round(3)))}")
    ensemble_proba = np.average(predictions, axis=0, weights=weights_linear)
    best_thresh, best_f1 = find_optimal_threshold(ensemble_proba, y_true)
    results.append({
        'method': 'weighted_mean_linear',
        'threshold': best_thresh,
        'f1': best_f1,
        'proba': ensemble_proba
    })
    print(f"   Best F1: {best_f1:.4f} at threshold {best_thresh:.4f}")
    
    # Method 4: Geometric Mean
    print("\n4. Geometric Mean")
    epsilon = 1e-10
    log_proba = np.mean(np.log(predictions + epsilon), axis=0)
    ensemble_proba = np.exp(log_proba)
    best_thresh, best_f1 = find_optimal_threshold(ensemble_proba, y_true)
    results.append({
        'method': 'geometric_mean',
        'threshold': best_thresh,
        'f1': best_f1,
        'proba': ensemble_proba
    })
    print(f"   Best F1: {best_f1:.4f} at threshold {best_thresh:.4f}")
    
    # Method 5: Exclude similar models (only XGBoost + PyTorch MLP)
    print("\n5. Selective Ensemble (XGBoost + PyTorch MLP only)")
    if 'model_xgboost' in model_probas and 'model_pytorch_mlp' in model_probas:
        selective_preds = np.array([model_probas['model_xgboost'], 
                                   model_probas['model_pytorch_mlp']])
        ensemble_proba = np.mean(selective_preds, axis=0)
        best_thresh, best_f1 = find_optimal_threshold(ensemble_proba, y_true)
        results.append({
            'method': 'selective_xgb_mlp',
            'threshold': best_thresh,
            'f1': best_f1,
            'proba': ensemble_proba
        })
        print(f"   Best F1: {best_f1:.4f} at threshold {best_thresh:.4f}")
    
    # Method 6: Best model only (baseline)
    print("\n6. Best Individual Model (baseline)")
    best_individual_f1 = 0
    best_individual_name = None
    for name, proba in model_probas.items():
        thresh, f1 = find_optimal_threshold(proba, y_true)
        if f1 > best_individual_f1:
            best_individual_f1 = f1
            best_individual_name = name
    print(f"   Best: {best_individual_name} (F1 = {best_individual_f1:.4f})")
    
    return results, best_individual_f1


def find_optimal_threshold(y_proba, y_true):
    """Find optimal threshold using precision-recall curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_thresh = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]
    return best_thresh, best_f1


def main():
    # Load validation data
    val_df = pl.read_parquet("data/model_ready/val_model_ready.parquet")
    y_true = val_df['label'].to_numpy()
    
    # Load model predictions
    models_dir = Path("models/saved_models")
    print("Loading model predictions...")
    model_probas = load_model_predictions(val_df, models_dir)
    
    if not model_probas:
        print("❌ No model predictions loaded!")
        return
    
    # Test ensemble methods
    results, best_individual_f1 = test_ensemble_methods(model_probas, y_true)
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\nBest Individual Model F1: {best_individual_f1:.4f}")
    print("\nEnsemble Methods:")
    print(f"{'Method':<25} {'F1 Score':<12} {'Threshold':<12} {'Improvement':<12}")
    print("-" * 80)
    
    results.sort(key=lambda x: x['f1'], reverse=True)
    for r in results:
        improvement = r['f1'] - best_individual_f1
        marker = " ⭐ BEST" if r == results[0] else ""
        print(f"{r['method']:<25} {r['f1']:<12.4f} {r['threshold']:<12.4f} {improvement:+.4f}{marker}")
    
    # Recommendation
    best_ensemble = results[0]
    print("\n" + "=" * 80)
    print("RECOMMENDATION")
    print("=" * 80)
    print(f"\nBest ensemble method: {best_ensemble['method']}")
    print(f"Optimal threshold: {best_ensemble['threshold']:.4f}")
    print(f"F1 Score: {best_ensemble['f1']:.4f}")
    
    improvement = best_ensemble['f1'] - best_individual_f1
    if improvement > 0:
        print(f"✅ Improvement over best individual: +{improvement:.4f}")
    else:
        print(f"⚠️  No improvement over best individual ({improvement:.4f})")
        print("\nConsider:")
        print("  • Using best individual model only")
        print("  • Removing redundant models")
        print("  • Different ensemble method")


if __name__ == "__main__":
    main()


