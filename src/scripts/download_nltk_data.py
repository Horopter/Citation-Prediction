#!/usr/bin/env python3
"""
Download NLTK data locally for offline use
"""

import os
import sys
from pathlib import Path

def download_nltk_data():
    """Download common NLTK data packages locally"""
    try:
        import nltk
    except ImportError:
        print("✗ nltk not installed. Install with: pip install nltk")
        return False
    
    # Set NLTK data directory to project's data/nltk_data
    project_root = Path(__file__).parent.parent.parent
    nltk_data_dir = project_root / 'data' / 'nltk_data'
    nltk_data_dir.mkdir(parents=True, exist_ok=True)
    
    # Add to NLTK path
    nltk.data.path.insert(0, str(nltk_data_dir))
    
    print("=" * 80)
    print("DOWNLOADING NLTK DATA")
    print("=" * 80)
    print(f"Data will be saved to: {nltk_data_dir.absolute()}")
    print()
    
    # Common NLTK data packages that are often needed
    packages = [
        'punkt',           # Sentence tokenizer
        'punkt_tab',       # Updated punkt tokenizer
        'stopwords',       # Stop words list
        'wordnet',         # WordNet lexical database
        'averaged_perceptron_tagger',  # POS tagger
        'vader_lexicon',   # VADER sentiment analyzer
        'omw-1.4',         # Open Multilingual Wordnet
    ]
    
    success_count = 0
    for package in packages:
        print(f"\n{'='*60}")
        print(f"Downloading {package}")
        print(f"{'='*60}")
        
        try:
            nltk.download(package, download_dir=str(nltk_data_dir), quiet=False)
            print(f"✓ {package} downloaded successfully")
            success_count += 1
        except Exception as e:
            print(f"✗ Error downloading {package}: {e}")
    
    print(f"\n{'='*80}")
    print(f"DOWNLOAD COMPLETE: {success_count}/{len(packages)} packages downloaded")
    print(f"Data saved to: {nltk_data_dir.absolute()}")
    print(f"{'='*80}")
    
    if success_count == len(packages):
        print("\n✓ All NLTK data downloaded successfully!")
        print("\nTo use this data in notebooks, add this at the beginning:")
        print("  import nltk")
        print(f"  nltk.data.path.insert(0, '{nltk_data_dir.absolute()}')")
    else:
        print("\n⚠ Some packages failed to download. Check errors above.")
    
    return success_count == len(packages)

if __name__ == "__main__":
    success = download_nltk_data()
    sys.exit(0 if success else 1)

