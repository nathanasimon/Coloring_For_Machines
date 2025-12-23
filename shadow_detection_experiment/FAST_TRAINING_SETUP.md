# 🚀 Fast Training Setup (20 Minutes Target)

## Optimizations Applied

### 1. **Mixed Precision Training (AMP)**
- **2x speedup** with automatic mixed precision
- Uses FP16 for forward pass, FP32 for gradients
- Enabled automatically on CUDA GPUs

### 2. **Larger Batch Size**
- **Batch size: 32** (on GPU) vs 8 (original)
- **4x more samples per iteration** = faster training
- Automatically adjusts based on GPU availability

### 3. **Optimized Data Loading**
- **num_workers: 4** (parallel data loading)
- **pin_memory: True** (faster GPU transfer)
- **persistent_workers: True** (reuse workers)

### 4. **Fewer Epochs + Early Stopping**
- **10 epochs** (down from 20)
- **Early stopping** after 3 epochs without improvement
- **Time-based stopping** at 90% of target time (18 min)

### 5. **Higher Learning Rate**
- **LR: 2e-4** (up from 1e-4)
- Faster convergence
- Learning rate scheduler with patience=2

### 6. **Kaggle Dataset Download**
- Updated to use Kaggle dataset: https://www.kaggle.com/datasets/sabarinathan/istd-dataset
- Uses `opendatasets` library (simpler than Kaggle API)

## Expected Performance

### On H100 (80GB)
- **Training time: ~10-15 minutes**
- Batch size: 32-64 (if memory allows)
- Mixed precision: Enabled

### On A100 (40GB)
- **Training time: ~15-20 minutes**
- Batch size: 32
- Mixed precision: Enabled

### On T4 (Colab Free)
- **Training time: ~30-40 minutes**
- Batch size: 16 (memory limited)
- Mixed precision: Enabled

## GPU Recommendation

**For 20-minute training:**
- ✅ **H100**: Best choice (~10-15 min)
- ✅ **A100**: Good choice (~15-20 min)
- ⚠️ **T4**: May exceed 20 min (~30-40 min)

## Usage

The notebook automatically:
1. Detects GPU availability
2. Sets optimal batch size
3. Enables mixed precision
4. Shows real-time time estimates
5. Stops early if approaching time limit

## Time Tracking

During training, you'll see:
```
Time  - Epoch: 45.2s, Elapsed: 2.3min, Est. remaining: 8.1min
```

This helps you monitor progress and ensures you stay within the 20-minute target!


