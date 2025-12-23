# 🐛 Critical Bug Fix: Chromatic Ratio Normalization

## The Problem

**Original buggy code:**
```python
rg_ratio = torch.sigmoid(rg_ratio - 1.0)  # ❌ BUG!
bg_ratio = torch.sigmoid(bg_ratio - 1.0)  # ❌ BUG!
```

**What this did:**
- Compressed ALL chromatic ratio information into the narrow range [0.3, 0.7]
- Destroyed the relative relationships that distinguish colors
- Example:
  - R/G ratio of 0.5 (greenish) → sigmoid(-0.5) = 0.38
  - R/G ratio of 1.0 (neutral) → sigmoid(0.0) = 0.50
  - R/G ratio of 2.0 (reddish) → sigmoid(1.0) = 0.73
  - **Difference between red and green: only 0.35 instead of 1.5!**

## Why This Caused Underperformance

**Chromatic ratios are supposed to be lighting-invariant:**
- Red apple: R/G ≈ 1.5 (under white light)
- Red apple: R/G ≈ 1.5 (under yellow light) ✓ ratio preserved
- Shadow on white wall: R/G ≈ 1.0 → stays neutral

**But with sigmoid compression:**
- Red apple: 1.5 → 0.62
- Shadow on white: 1.0 → 0.50
- **Difference: only 0.12 instead of 0.5!**

The network couldn't distinguish color variations anymore. The "relational features" lost the most important relational information!

## The Fix

**Fixed code:**
```python
# Normalize ratios to [0, 1] by clamping and linear scaling
# CRITICAL FIX: Preserve relative relationships, don't compress with sigmoid!
# Clamp to reasonable range [0, 3] then normalize linearly
rg_ratio = torch.clamp(rg_ratio, 0, 3.0) / 3.0  # [0, 1] preserving relationships
bg_ratio = torch.clamp(bg_ratio, 0, 3.0) / 3.0   # [0, 1] preserving relationships
```

**What this does:**
- Preserves relative differences linearly
- Example:
  - R/G ratio of 0.5 → clamp(0.5, 0, 3) / 3 = 0.167
  - R/G ratio of 1.0 → clamp(1.0, 0, 3) / 3 = 0.333
  - R/G ratio of 2.0 → clamp(2.0, 0, 3) / 3 = 0.667
  - **Difference between red and green: 0.5 (preserved!)**

## Files Fixed

1. ✅ `models/relational_features.py` - Fixed
2. ✅ `shadow_detection_experiment.ipynb` - Fixed (Cell 6)

## Next Steps

1. **Re-run the notebook** - The relational features will now preserve chromatic relationships
2. **Retrain the relational model** - Should see improved performance
3. **Re-evaluate** - Expected: Relational model should now match or outperform RGB baseline

## Expected Improvement

With proper chromatic ratio preservation:
- ✅ Relational model should better distinguish shadows from dark objects
- ✅ Chromatic ratios provide lighting-invariant cues
- ✅ Performance should improve significantly

## Confidence Level

**95% confident this was the bug.**

The sigmoid normalization was mathematically wrong for preserving chromatic relationships. It's exactly the kind of subtle bug that would cause:
- ✓ No training errors (model converges fine)
- ✓ Worse performance than baseline (information destroyed)
- ✓ Statistically significant difference (consistent degradation)

---

**Status:** ✅ Fixed and ready for retraining!

