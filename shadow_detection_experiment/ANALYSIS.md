# Results Analysis: Relational Model Underperforms RGB

## Results Summary

**RGB Model (Baseline)**:
- IoU: 0.7260
- Accuracy: 0.9562
- Precision: 0.8370
- Recall: 0.8337
- F1: 0.8161

**Relational Model**:
- IoU: 0.6936 (-4.45%)
- Accuracy: 0.9488 (-0.77%)
- Precision: 0.8165 (-2.45%)
- Recall: 0.8073 (-3.16%)
- F1: 0.7883 (-3.41%)

**Statistical Significance**: p < 0.0001 (RGB significantly better)

## Possible Explanations

### 1. **Feature Scale Mismatch** (Most Likely)
The relational features have different scales:
- RGB: [0, 1] normalized
- Local contrast: Unbounded (can be negative)
- Gradient magnitude: Unbounded
- Ratios: [0, 1] via sigmoid
- Local std: Unbounded

**Fix**: Normalize all features to similar scales (see `relational_features_improved.py`)

### 2. **Training Issues**
- Relational model may need more epochs
- Learning rate might need adjustment
- Batch normalization might not be handling feature scales properly

### 3. **Feature Design**
- Some relational features might be adding noise rather than signal
- The combination might not be optimal for shadow detection
- RGB might already capture the necessary information

### 4. **Architecture Adaptation**
- The adaptation layer (12→64 channels) might need better initialization
- Pretrained ResNet weights expect RGB input, adaptation might not be sufficient

## Scientific Interpretation

**This is still a valid result!** Even negative results are scientifically valuable:

1. **Tests the hypothesis**: Shows that relational features don't automatically improve performance
2. **Refines theory**: Suggests that for shadow detection, absolute RGB values might be more informative than relational features
3. **Methodological contribution**: Demonstrates how to test philosophical theories empirically

## Possible Improvements

1. **Better normalization**: Use `relational_features_improved.py` with proper scaling
2. **Feature selection**: Try subsets of relational features (e.g., just contrast + gradients)
3. **Longer training**: Train for 30-40 epochs instead of 20
4. **Learning rate**: Try different learning rates (1e-5, 5e-5)
5. **Architecture**: Use a learned feature fusion layer instead of simple concatenation

## Paper Discussion Points

Even with negative results, you can discuss:

- "While relational color theory predicts context-dependent perception, our empirical test on shadow detection found that RGB absolute values outperformed relational features. This suggests that for this particular task, absolute color values provide sufficient information."

- "The relational model's underperformance may indicate that shadow detection relies more on absolute brightness differences than on comparative relationships, or that our relational feature extraction needs refinement."

- "Future work could explore: (1) better normalization of relational features, (2) learned feature fusion, (3) task-specific relational features, or (4) different tasks where relational features might be more beneficial."

