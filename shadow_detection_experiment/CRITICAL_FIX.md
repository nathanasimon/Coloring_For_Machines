# 🔧 CRITICAL FIX: Relational Model Underperformance

## Root Causes Identified

### 1. **Random Initialization of First Conv Layer** ⚠️ CRITICAL
**Problem:** The relational model's first conv layer (12 channels) was randomly initialized, while RGB model uses pretrained ImageNet weights.

**Impact:** Huge disadvantage - model starts from scratch instead of leveraging pretrained features.

**Fix:** Properly initialize the 12-channel conv layer:
- Channels 0-2: Copy pretrained RGB weights (most important!)
- Channels 3-5: Use RGB weights for local contrast (similar structure)
- Channel 6: Average RGB weights for gradient
- Channels 7-8: Small random initialization for ratios
- Channels 9-11: Average RGB weights for local std

### 2. **Over-Normalization Destroying Information** ⚠️
**Problem:** Excessive tanh normalization was compressing information.

**Fix:** Use simpler clipping-based normalization:
- Local contrast: `clamp(-0.5, 0.5) + 0.5` instead of `tanh`
- Local std: `clamp(0, 0.3) / 0.3` instead of `tanh`
- Preserves relationships better

## Changes Made

### `models/relational_model.py`
- ✅ Proper initialization of first conv layer using pretrained weights
- ✅ Intelligent weight copying for each feature channel

### `models/relational_features.py`
- ✅ Simplified normalization (clipping instead of tanh)
- ✅ Preserves more information in features

## Expected Improvement

With these fixes:
- ✅ Model starts with pretrained knowledge (not random)
- ✅ Features preserve more information
- ✅ Should match or exceed RGB performance

## Next Steps

1. **Retrain the relational model** with these fixes
2. **Compare results** - should see significant improvement
3. **If still underperforming:** May need to adjust feature extraction or training hyperparameters

## Why This Matters

The random initialization was the **biggest problem** - it's like training RGB from scratch vs using pretrained weights. Now both models start from the same pretrained base, making it a fair comparison!


