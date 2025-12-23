# Shadow Detection Experiment

This project compares two shadow detection models to test philosophical theories of color perception:
1. **RGB Absolute Model** (color realism baseline)
2. **Relational Color Model** (Chirimuuta-inspired)

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
```bash
python download_data.py
```
Follow the instructions to download the SBU Shadow Dataset and extract it to `data/SBU/SBUgray/` with the structure:
- `data/SBU/SBUgray/ShadowImages/`
- `data/SBU/SBUgray/ShadowMasks/`

### 3. Train Models
```bash
python train.py
```
This will train both models sequentially (takes ~40-60 minutes).

### 4. Evaluate Models
```bash
python evaluate.py
```

### 5. Generate Visualizations
```bash
python visualize.py
```

### 6. Generate Paper Content
```bash
python generate_paper_content.py
```

## Project Structure

```
shadow_detection_experiment/
├── data/                    # Dataset directory
├── models/                  # Model definitions
│   ├── rgb_model.py        # RGB Absolute Model
│   ├── relational_features.py  # Relational feature extraction
│   └── relational_model.py # Relational Color Model
├── results/                 # Output directory for results
├── dataset.py              # Data loading utilities
├── train.py                # Training script
├── evaluate.py             # Evaluation script
├── visualize.py            # Visualization script
└── generate_paper_content.py  # Paper content generator
```

## Expected Outputs

After running all scripts, results will be in `results/`:
- `rgb_best.pth` / `relational_best.pth` - Trained model weights
- `rgb_history.npy` / `relational_history.npy` - Training histories
- `statistical_comparison.npy` - Statistical test results
- `predictions_comparison.png` - Visual comparison of predictions
- `training_curves.png` - Training/validation curves
- `paper_content.txt` - Formatted results for paper

## Troubleshooting

- **CUDA out of memory**: Reduce `batch_size` in `train.py` (try 4 or 2)
- **Dataset not found**: Ensure SBU dataset is extracted to correct location
- **Training too slow**: Reduce `num_epochs` or image size in `dataset.py`

