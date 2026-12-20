# Model 1 Sanity Check Issues

## Problem
The notebook has cells out of order. The CV preparation cell (which uses `X_train` and `X_val`) comes BEFORE the data loading cell.

## Current Structure
- Cell 2: Setup (defines PROJECT_ROOT)
- Cell 3: CV prep (tries to use X_train/X_val - FAILS)
- Cell 10: Data loading (defines X_train/X_val)
- Cell 12: CV loop (needs HYPERPARAMETER_GRID and X_full)

## Required Order
1. Setup (Cell 2)
2. Data loading (Cell 10) 
3. CV prep (Cell 3) - should come after data loading
4. CV loop (Cell 12)
5. Final threshold tuning
6. Submission generation

## Recommendation
The notebook needs manual restructuring. Cells should be reordered so that:
- Data is loaded before any CV operations
- CV prep comes right before CV loop
- All dependencies are satisfied

Alternatively, run the notebook interactively in Jupyter where cells can be executed out of order.

