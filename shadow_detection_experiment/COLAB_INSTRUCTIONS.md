# Google Colab Instructions

## Quick Start

1. **Upload the notebook to Google Colab:**
   - Go to https://colab.research.google.com/
   - Click "Upload" → Select `shadow_detection_experiment.ipynb`
   - Or use File → Upload notebook

2. **Enable GPU (recommended):**
   - Runtime → Change runtime type → Hardware accelerator → GPU (T4 or better)
   - This will speed up training significantly (~10-15 minutes vs ~1.5 hours)

3. **Run all cells:**
   - Runtime → Run all
   - Or click the "Play" button on each cell sequentially
   - The notebook will:
     - Install dependencies
     - Download SBU dataset (~286MB)
     - Train both models (~10-15 min on GPU, ~1.5 hours on CPU)
     - Evaluate and compare models
     - Generate visualizations
     - Create paper-ready results

## What the Notebook Does

The notebook runs the complete experiment:

1. **Setup** - Installs PyTorch and dependencies
2. **Download** - Downloads SBU Shadow Dataset (~286MB)
3. **Models** - Defines RGB and Relational color models
4. **Dataset** - Creates data loaders
5. **Training** - Trains both models (20 epochs each)
6. **Evaluation** - Statistical comparison with t-tests
7. **Visualization** - Side-by-side predictions and training curves
8. **Paper Content** - Generates formatted results table

## Expected Runtime

- **With GPU (T4/V100)**: ~10-15 minutes total
- **CPU only**: ~1.5-2 hours total

## Output Files

All results are saved in the `results/` directory:
- `rgb_best.pth` / `relational_best.pth` - Trained models
- `statistical_comparison.npy` - Statistical test results
- `predictions_comparison.png` - Visual comparison
- `training_curves.png` - Training/validation curves
- `paper_content.txt` - Formatted results for paper

## Downloading Results

After completion:
- Files → Download → results/ (or individual files)
- Or use: `from google.colab import files; files.download('results/statistical_comparison.npy')`

## Troubleshooting

- **Out of memory**: Reduce `batch_size` from 16 to 8 in training cells
- **Slow download**: The dataset is ~286MB, be patient
- **GPU not available**: Training will use CPU (slower but works)

