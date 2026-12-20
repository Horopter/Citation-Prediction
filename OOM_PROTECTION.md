# OOM Protection & Dead Kernel Prevention

This document describes the comprehensive memory management and OOM protection mechanisms implemented across all model training notebooks.

## Overview

All models are protected against:
- **Out-of-Memory (OOM) kills**: Automatic memory monitoring and cleanup
- **Dead kernels**: Periodic heartbeat messages and checkpoint saving
- **Memory leaks**: Aggressive garbage collection and tensor cleanup

## Protection Mechanisms

### 1. Memory Monitoring

#### `check_memory_safe(ram_threshold_gb=0.9, gpu_threshold=0.85)`
- Monitors RAM and GPU memory usage
- Returns `(is_safe, memory_info_dict)`
- Automatically triggers cleanup if thresholds exceeded
- **Thresholds**: 90% RAM, 85% GPU (configurable)

#### `get_memory_usage()`
- Returns current memory stats as dict:
  - `ram_gb`: Current RAM usage
  - `gpu_used_gb`: GPU memory allocated
  - `gpu_reserved_gb`: GPU memory reserved
  - `gpu_total_gb`: Total GPU memory

#### `memory_usage()`
- Prints human-readable memory stats
- Called periodically to keep track of memory consumption

### 2. Safe Training Steps

#### `safe_training_step(model, xb, yb, criterion, optimizer, device)`
- Wraps training step in try-except
- Catches OOM errors gracefully
- Returns `loss_value` or `None` if OOM occurred
- Automatically cleans up on OOM

**Usage in training loop:**
```python
loss_val = safe_training_step(model, xb, yb, criterion, optimizer, device)
if loss_val is not None:
    running_loss += loss_val * xb.size(0)
else:
    # OOM occurred - skip batch and cleanup
    cleanup_memory()
    continue
```

### 3. Adaptive Batch Size

#### `adaptive_batch_size(current_batch_size, min_batch_size=32)`
- Monitors memory pressure
- Suggests batch size reduction if memory is high
- Prevents OOM by reducing batch size dynamically
- Never goes below `min_batch_size` (default: 32)

### 4. Periodic Memory Checks

Memory is checked at multiple points:
- **Before each epoch**: Pre-emptive cleanup if needed
- **Every 10 batches** (training): Early detection
- **Every 20 batches** (validation/test): Prevent accumulation
- **Every 50 batches**: Aggressive cleanup
- **After each fold** (CV): Full cleanup

### 5. Aggressive Cleanup

#### `cleanup_memory()`
- Runs `gc.collect()` twice (thorough cleanup)
- Clears GPU cache: `torch.cuda.empty_cache()`
- Synchronizes GPU: `torch.cuda.synchronize()`
- Called automatically at strategic points

### 6. Checkpoint Saving

#### CV Checkpoints
- Saved after each fold: `cv_fold_{fold_idx}_checkpoint.pt`
- Contains:
  - Model state dict
  - Best metrics
  - Fold results
  - Timestamp
- Enables recovery from kernel crashes

**Usage:**
```python
cv_results = cross_validate(
    ...,
    checkpoint_dir=PROJECT_ROOT / 'data' / 'checkpoints' / 'model1_cv'
)
```

### 7. Kernel Heartbeat

- Timestamp printed at start of each fold
- Memory usage printed periodically
- Prevents kernel timeout by keeping it active
- Format: `Fold 1/5 - 2025-11-17 16:45:10`

### 8. OOM Recovery in Data Loading

#### Training Loop
- OOM errors caught per batch
- Failed batches skipped (with warning)
- Training continues with remaining batches
- No crash on single-batch OOM

#### Validation Loop
- OOM errors caught per batch
- Failed batches skipped
- Metrics computed on successful batches only

#### Test/Inference Loop
- OOM errors caught per batch
- Failed batches use zero predictions as fallback
- Ensures submission file generation completes

### 9. Memory-Efficient DataLoaders

All DataLoaders configured with:
- `num_workers=0`: Avoids multiprocessing memory overhead
- `pin_memory=False`: Saves memory (no pinned memory)
- `batch_size=512`: Balanced for large datasets (can be reduced)

### 10. Explicit Tensor Cleanup

After each batch:
```python
del xb, yb, logits, loss  # Immediate cleanup
```

After each fold:
```python
del model, optimizer, train_loader, val_loader
cleanup_memory()
```

## Implementation Details

### Training Loop Protection

```python
for epoch in range(1, epochs + 1):
    # Check memory before epoch
    is_safe, _ = check_memory_safe()
    if not is_safe:
        cleanup_memory()
    
    for batch_idx, (xb, yb) in enumerate(train_loader):
        # Periodic memory check every 10 batches
        if batch_idx % 10 == 0:
            is_safe, _ = check_memory_safe()
            if not is_safe:
                cleanup_memory()
        
        # Safe training step with OOM protection
        loss_val = safe_training_step(model, xb, yb, criterion, optimizer, device)
        
        if loss_val is not None:
            running_loss += loss_val * xb.size(0)
        else:
            # OOM occurred - skip this batch
            cleanup_memory()
            continue
        
        # Periodic cleanup every 50 batches
        if batch_idx % 50 == 0:
            cleanup_memory()
```

### Cross-Validation Protection

```python
for fold_idx, (train_idx, val_idx) in enumerate(splits, 1):
    # Kernel heartbeat
    print(f"Fold {fold_idx}/{n_splits} - {time.strftime('%Y-%m-%d %H:%M:%S')}")
    memory_usage()
    
    # Memory check before fold
    is_safe, _ = check_memory_safe()
    if not is_safe:
        cleanup_memory()
    
    # ... train fold ...
    
    # Save checkpoint after each fold
    if checkpoint_dir:
        torch.save({...}, checkpoint_path)
    
    # Cleanup after fold
    del model, optimizer, train_loader, val_loader
    cleanup_memory()
```

## Best Practices

1. **Monitor Memory Regularly**: Use `memory_usage()` at key points
2. **Use Checkpoints**: Always provide `checkpoint_dir` for long runs
3. **Reduce Batch Size**: If OOM occurs, reduce `BATCH_SIZE` (512 → 256 → 128)
4. **Watch for Warnings**: Memory warnings indicate pressure - cleanup will trigger
5. **Check Logs**: Look for `⚠️` warnings in output

## Configuration

### Memory Thresholds
- RAM threshold: 90% (configurable in `check_memory_safe`)
- GPU threshold: 85% (configurable in `check_memory_safe`)

### Batch Sizes
- Default: 512 (training), 512 (validation)
- Minimum: 32 (enforced by `adaptive_batch_size`)

### Cleanup Frequency
- Every 10 batches: Memory check
- Every 50 batches: Aggressive cleanup
- After each fold: Full cleanup

## Recovery from Crashes

If a kernel dies or OOM kills the process:

1. **Check Checkpoints**: Look in `data/checkpoints/` for saved fold states
2. **Resume from Checkpoint**: Load saved state and continue from last fold
3. **Reduce Batch Size**: Lower `BATCH_SIZE` if OOM occurred
4. **Check Memory**: Use `memory_usage()` to verify available memory

## Monitoring

Watch for these indicators:
- `⚠️ Memory warning`: Memory pressure detected
- `⚠️ OOM detected`: OOM error caught and handled
- `⚠️ Skipping batch`: Batch skipped due to OOM
- `💾 Checkpoint saved`: Progress saved successfully

## Files Modified

- `src/utils/model_training_utils.py`: Core memory management utilities
- All model notebooks: Use protected training loops

## Summary

All models now have:
- ✅ Automatic memory monitoring
- ✅ OOM error handling
- ✅ Checkpoint saving
- ✅ Kernel heartbeat
- ✅ Adaptive batch sizing
- ✅ Aggressive cleanup
- ✅ Graceful degradation

Models are **safe from OOM kills and dead kernels**.

