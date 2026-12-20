#!/usr/bin/env python3
"""
Download all models required by notebooks locally for offline use
"""

import os
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
import torch

def download_transformers_model(model_name, output_dir):
    """Download HuggingFace transformers model and tokenizer to local directory"""
    print(f"\n{'='*60}")
    print(f"Downloading {model_name}")
    print(f"{'='*60}")
    
    output_path = Path(output_dir) / model_name.replace("/", "_")
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory: {output_path}")
    
    try:
        print("Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.save_pretrained(str(output_path))
        print("✓ Tokenizer saved")
        
        print("Downloading model...")
        model = AutoModel.from_pretrained(model_name)
        model.save_pretrained(str(output_path))
        print("✓ Model saved")
        
        # Save model info
        info_file = output_path / "model_info.txt"
        with open(info_file, 'w') as f:
            f.write(f"Model: {model_name}\n")
            f.write(f"Tokenizer vocab size: {len(tokenizer)}\n")
            f.write(f"Model config: {model.config}\n")
        
        print(f"✓ Model info saved")
        size_gb = sum(f.stat().st_size for f in output_path.rglob('*') if f.is_file()) / (1024**3)
        print(f"\nTotal size: {size_gb:.2f} GB")
        
        return True
    except Exception as e:
        print(f"✗ Error downloading {model_name}: {e}")
        return False

def download_sentence_transformer(model_name, output_dir):
    """Download sentence-transformers model to local directory"""
    print(f"\n{'='*60}")
    print(f"Downloading {model_name}")
    print(f"{'='*60}")
    
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("✗ sentence-transformers not installed. Install with: pip install sentence-transformers")
        return False
    
    output_path = Path(output_dir) / model_name.replace("/", "_")
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory: {output_path}")
    
    try:
        print("Downloading sentence-transformer model...")
        model = SentenceTransformer(model_name)
        model.save(str(output_path))
        print("✓ Model saved")
        
        # Save model info
        info_file = output_path / "model_info.txt"
        with open(info_file, 'w') as f:
            f.write(f"Model: {model_name}\n")
            f.write(f"Model type: sentence-transformers\n")
            f.write(f"Max sequence length: {model.max_seq_length}\n")
        
        print(f"✓ Model info saved")
        size_gb = sum(f.stat().st_size for f in output_path.rglob('*') if f.is_file()) / (1024**3)
        print(f"\nTotal size: {size_gb:.2f} GB")
        
        return True
    except Exception as e:
        print(f"✗ Error downloading {model_name}: {e}")
        return False

if __name__ == "__main__":
    # Create models directory
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Models to download
    transformers_models = [
        "allenai/scibert_scivocab_uncased",  # For fine-tuning in citation_prediction.ipynb
    ]
    
    sentence_transformer_models = [
        "sentence-transformers/all-MiniLM-L6-v2",  # For embeddings in data_exploration.ipynb
    ]
    
    print("=" * 80)
    print("DOWNLOADING ALL REQUIRED MODELS")
    print("=" * 80)
    print(f"Models will be saved to: {models_dir.absolute()}")
    print()
    
    success_count = 0
    total_models = len(transformers_models) + len(sentence_transformer_models)
    
    # Download transformers models
    for model_name in transformers_models:
        if download_transformers_model(model_name, models_dir):
            success_count += 1
    
    # Download sentence-transformer models
    for model_name in sentence_transformer_models:
        if download_sentence_transformer(model_name, models_dir):
            success_count += 1
    
    print(f"\n{'='*80}")
    print(f"DOWNLOAD COMPLETE: {success_count}/{total_models} models downloaded")
    print(f"Models saved to: {models_dir.absolute()}")
    print(f"{'='*80}")
    
    if success_count == total_models:
        print("\n✓ All models downloaded successfully!")
        print("\nModels are now available locally and will be used by notebooks.")
    else:
        print("\n⚠ Some models failed to download. Check errors above.")

