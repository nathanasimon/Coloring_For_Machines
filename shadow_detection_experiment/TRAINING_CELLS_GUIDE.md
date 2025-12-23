# 📝 Training Cells Guide

## Cells to Update for Training

### ✅ Already Updated (No Changes Needed)
- **Cell 2**: Dependencies installed
- **Cell 4**: Kaggle dataset download (updated)
- **Cell 10**: Relational features (bug fixed)
- **Cell 12**: Architecture adaptation function (ready)
- **Cell 14**: Dataset & dataloaders (optimized)
- **Cell 16**: Training functions (fast mode enabled)

### 🔧 Cell 18: Train Relational Model (UPDATE THIS!)

**Current Status:** Ready but commented out

**What to do:**

1. **STEP 1: Load Baseline Model**
   ```python
   # Uncomment and adapt:
   from BDRAR.models import BDRAR
   baseline_model = BDRAR()
   baseline_checkpoint = torch.load('BDRAR/checkpoint/best_model.pth', map_location=device)
   baseline_model.load_state_dict(baseline_checkpoint)
   baseline_model = baseline_model.to(device)
   baseline_model.eval()
   ```

2. **STEP 2: Adapt for Relational Input**
   ```python
   # Uncomment:
   relational_model = adapt_baseline_for_relational(baseline_model)
   relational_model = relational_model.to(device)
   ```

3. **STEP 3: Data Loaders** ✅ Already runs automatically

4. **STEP 4: Start Training**
   ```python
   # Uncomment:
   relational_model, rel_history = train_relational_model(
       relational_model, 
       train_loader, 
       val_loader, 
       num_epochs=10,        # Fast: 10 epochs
       lr=2e-4,              # Higher LR
       device=device,
       target_time_min=20    # 20 min target
   )
   ```

## Quick Start Checklist

- [ ] Run Cell 2: Install dependencies
- [ ] Run Cell 4: Download ISTD dataset from Kaggle
- [ ] Run Cell 6: Setup BDRAR baseline
- [ ] Run Cell 8: Evaluate baseline (optional)
- [ ] Run Cell 10: Define relational features ✅ Fixed
- [ ] Run Cell 12: Architecture adaptation ✅ Ready
- [ ] Run Cell 14: Dataset setup ✅ Optimized
- [ ] Run Cell 16: Training functions ✅ Fast mode
- [ ] **Run Cell 18: Uncomment STEP 1, 2, 4 and train!** 🔥

## Training Parameters (Fast Mode)

- **Epochs**: 10 (down from 20)
- **Learning Rate**: 2e-4 (up from 1e-4)
- **Batch Size**: 32 (GPU) / 8 (CPU)
- **Mixed Precision**: Enabled (2x speedup)
- **Early Stopping**: After 3 epochs no improvement
- **Time Limit**: Stops at 18 min (90% of 20 min target)

## Expected Output

```
🚀 Fast Training Mode (target: 20 min)
   Epochs: 10, Batch size: 32
   Mixed precision: True
==========================================================

Epoch 1/10
Training: 100%|██████████| 45/45 [00:45<00:00]
Validation: 100%|██████████| 8/8 [00:08<00:00]
Train - Loss: 0.2341, IoU: 0.7234, BER: 0.1234
Val   - Loss: 0.2456, IoU: 0.7123, BER: 0.1345
Time  - Epoch: 53.2s, Elapsed: 0.9min, Est. remaining: 8.1min
✓ Saved best model (IoU: 0.7123)
...
```

## Notes

- **Cell 18** is the main training cell - update this one!
- All other cells are already optimized
- Training will automatically stop early if approaching 20 min limit
- Mixed precision is enabled automatically on CUDA GPUs


