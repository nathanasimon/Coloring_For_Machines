# Fair Comparison: RGB vs Relational Models

## ✅ Identical Components (Everything Same Except Input Features)

### Architecture
- **Both models**: U-Net with ResNet-18 encoder
- **Encoder**: Same ResNet-18 layers (layer1-4)
- **Decoder**: Same U-Net decoder blocks
- **Only difference**: First conv layer input channels
  - RGB model: `Conv2d(3, 64, ...)` 
  - Relational model: `Conv2d(12, 64, ...)` (after feature extraction)

### Training Hyperparameters
- **Optimizer**: Adam (same for both)
- **Learning Rate**: 1e-4 (same for both)
- **Batch Size**: 8 (same for both)
- **Epochs**: 20 (same for both)
- **Loss Function**: Binary Cross-Entropy (same for both)
- **Scheduler**: ReduceLROnPlateau with patience=3 (same for both)
- **Data Split**: Same train/val/test split (same for both)

### Data
- **Dataset**: SBU Shadow Dataset (same for both)
- **Preprocessing**: Same transforms (resize, normalize) (same for both)
- **Augmentation**: Same augmentation (same for both)

### Feature Normalization
- **RGB Model**: Input normalized to [0, 1]
- **Relational Model**: All features normalized to [0, 1] for fair comparison
  - Local contrast: tanh normalization → [0, 1]
  - Gradients: max normalization → [0, 1]
  - Ratios: sigmoid normalization → [0, 1]
  - Local std: tanh normalization → [0, 1]

## 🔬 The Only Difference: Input Features

### RGB Model (Color Realism)
- **Input**: Raw RGB values [B, 3, H, W]
- **Philosophy**: Color is absolute property of pixels

### Relational Model (Chirimuuta-inspired)
- **Input**: Relational features [B, 12, H, W]
  - RGB (3 channels)
  - Local contrast (3 channels)
  - Gradient magnitude (1 channel)
  - R/G ratio (1 channel)
  - B/G ratio (1 channel)
  - Local std (3 channels)
- **Philosophy**: Color is relational, context-dependent, task-specific

## 📊 Fair Comparison Criteria Met

✅ Same architecture (except input channels)  
✅ Same training procedure  
✅ Same hyperparameters  
✅ Same dataset and splits  
✅ Same evaluation metrics  
✅ Feature normalization to same scale  
✅ Same random seed (if set)  

## 🎯 Scientific Validity

This setup ensures that any performance difference between models is due **only** to the difference in input representation (RGB absolute vs relational features), not due to architectural differences, training differences, or feature scale mismatches.

