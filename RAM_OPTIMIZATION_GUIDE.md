# RAM Optimization Guide for Notebooks

## Key Optimizations Applied

### 1. Use Lazy Evaluation
- Replace `pl.read_parquet()` with `pl.scan_parquet()` where possible
- Only collect when absolutely necessary
- Use lazy operations for filtering, sampling, etc.

### 2. Minimize Numpy Conversions
- Avoid `.to_numpy()` unless required by sklearn/scipy
- Use Polars native operations for correlations, aggregations
- Convert to numpy only for final model training

### 3. Memory Cleanup
- Add explicit `del` statements after large operations
- Call `gc.collect()` after deleting large objects
- Avoid keeping multiple copies of data

### 4. Chunked Processing
- Process data in chunks for large operations
- Use streaming operations where possible
- Sample data for expensive operations (correlation, feature importance)

### 5. Avoid Unnecessary Clones
- Use views/references where possible
- Only clone when mutation is needed
- Use lazy evaluation to avoid materialization

## Specific Changes Made

### data_exploration.ipynb
1. Data loading: Use lazy evaluation, only collect when needed
2. Correlation analysis: Use sampling and Polars native operations
3. Feature extraction: Process in chunks with cleanup
4. Imputation: Minimize numpy conversions

### citation_prediction.ipynb
1. Data loading: Use lazy evaluation
2. Model training: Convert to numpy only for final training
3. Feature encoding: Process in batches
4. Memory cleanup: Add explicit cleanup after operations

