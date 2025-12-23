# Improvements to Relational Model

## Current Performance
- **RGB Model IoU**: 0.7232
- **Relational Model IoU**: 0.6871 (-4.99% worse)

## Key Issues Identified

1. **Feature Normalization**: Current normalization may lose information
2. **Simple Adaptation**: Single conv layer may not fuse features well
3. **Missing Shadow-Specific Features**: Need features tailored for shadows
4. **No Attention**: Skip connections don't focus on important features

## Improvements Made

### 1. Enhanced Feature Extraction (`relational_features_improved.py`)

#### Better Normalization
- **Gradient magnitude**: Uses 95th percentile normalization (robust to outliers)
- **Chromatic ratios**: Uses log ratios (more stable, lighting-invariant)
- **Local std**: Per-channel robust normalization

#### New Shadow-Specific Features
- **Illumination ratio**: `brightness / local_brightness` - captures shadow-specific brightness changes
- **Multi-scale contrast**: Fine-scale (7x7) and coarse-scale (15x15) for better edge detection

#### Learnable Feature Weights
- Added learnable weights for each feature channel
- Allows model to learn which features are most important

**Output**: 13 channels (was 12) - adds illumination ratio

### 2. Improved Model Architecture (`relational_model_improved.py`)

#### Deeper Adaptation Layer
- **Before**: Single conv (12→64)
- **After**: Two conv layers (13→32→64)
- Better feature fusion before encoder

#### Attention Gates
- Added attention mechanism to skip connections
- Helps focus on shadow-relevant features
- Improves gradient flow

#### Better Initialization
- Adaptation layer initialized properly
- Encoder layer copies pretrained weights

#### Regularization
- Added dropout (0.1) before final layer
- Helps prevent overfitting

## How to Use

### Option 1: Replace Existing Model

```python
# In your training cell, replace:
from models.relational_model import RelationalShadowDetector

# With:
from models.relational_model_improved import ImprovedRelationalShadowDetector

# Then use:
model = ImprovedRelationalShadowDetector().to(device)
```

### Option 2: Train Both and Compare

```python
# Train improved relational model
from models.relational_model_improved import ImprovedRelationalShadowDetector

improved_rel_model, improved_rel_history = train_model(
    model_type='relational_improved',  # You'll need to update train_model function
    num_epochs=20, 
    batch_size=16
)
```

## Expected Improvements

1. **Better Feature Quality**: Improved normalization preserves more information
2. **Shadow-Specific Features**: Illumination ratio directly targets shadows
3. **Better Learning**: Deeper adaptation + attention = better feature fusion
4. **Robustness**: Better normalization handles edge cases

## Additional Recommendations

### If Still Underperforming:

1. **Increase Training**: Train longer (50-100 epochs)
2. **Learning Rate**: Try different learning rates (1e-5 to 1e-3)
3. **Data Augmentation**: Add brightness/contrast augmentation
4. **Loss Function**: Try Dice loss or Focal loss instead of BCE
5. **Ensemble**: Combine RGB + Relational predictions

### Hyperparameter Tuning:

```python
# Try different kernel sizes
feature_extractor = ImprovedRelationalColorFeatures(kernel_size=11)  # Larger context

# Adjust learning rate
optimizer = optim.Adam(model.parameters(), lr=5e-5)  # Lower LR

# Use different loss
criterion = nn.BCEWithLogitsLoss()  # More stable
# OR
criterion = DiceLoss()  # Better for segmentation
```

## Next Steps

1. Test improved model on validation set
2. Compare with RGB baseline
3. If better, train on full dataset
4. Analyze failure cases
5. Iterate on improvements


