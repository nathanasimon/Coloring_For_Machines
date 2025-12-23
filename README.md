# Illuminant Estimation with Relational Features

This repository implements illuminant estimation models based on Chirimuuta's relational color theory, comparing relational features against RGB baselines on the SimpleCube++ dataset.

## Overview

Illuminant estimation is the task of predicting the color of the light source in an image. This project explores how **relational features** (based on Chirimuuta's theory) compare to traditional RGB pixel-based approaches.

### Key Insight

From Chirimuuta's work:
- **Illuminant-invariant features** (like R/G, B/G ratios) reveal object color but hide illuminant information
- **Illuminant-dependent features** (scene-wide chromatic means, specular highlights, shadow regions) encode illuminant information

This implementation focuses on illuminant-dependent relational features:
1. Scene-wide absolute chromatic means (global illuminant tint)
2. Specular highlight chromaticity (direct illuminant reflection)
3. Shadow region chromaticity (Kingdom's shadow heuristic)

## Results

On SimpleCube++ dataset:
- **RGB Baseline**: 2.34° mean angular error
- **Relational Model**: 2.14° mean angular error
- **Improvement**: 8.45% reduction in error

## Dataset

The SimpleCube++ dataset contains 2,234 images (1,772 train, 462 test) with ground truth illuminant RGB values.

**Note**: The dataset is ~2GB and is not included in this repository. See [Dataset Setup](#dataset-setup) for download instructions.

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.12+
- CUDA-capable GPU (recommended)

### Setup

1. Clone this repository:
```bash
git clone <your-repo-url>
cd PhilofColor
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset Setup

### Option 1: Download via Kaggle API (Recommended)

1. Get your Kaggle API token:
   - Go to https://www.kaggle.com/ → Account → API → Create New Token
   - This downloads `kaggle.json`

2. Set up Kaggle credentials:
   ```bash
   # Option A: Place kaggle.json in ~/.kaggle/
   mkdir -p ~/.kaggle
   cp kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   
   # Option B: Set environment variable
   export KAGGLE_API_TOKEN='your_token_here'
   ```

3. Accept dataset terms:
   - Visit https://www.kaggle.com/datasets/savfod/simplecube-raw-images-with-gt-illumination
   - Click "Accept" to accept the dataset terms

4. Run the notebook:
   - Open `colorchecker_experiment/simplecube_experiment.ipynb`
   - Run Cell 1 to download the dataset

### Option 2: Manual Download

1. Download from Kaggle: https://www.kaggle.com/datasets/savfod/simplecube-raw-images-with-gt-illumination
2. Extract to `SimpleCube++/` directory in the project root
3. Ensure structure: `SimpleCube++/train/PNG/` and `SimpleCube++/test/PNG/`

## Usage

### Running the Notebook

1. Open `colorchecker_experiment/simplecube_experiment.ipynb` in Jupyter or Google Colab
2. Run cells sequentially:
   - Cell 0: Install dependencies
   - Cell 1: Download dataset (if needed)
   - Cell 2: Setup dataset paths
   - Cell 3: Load ground truth
   - Cell 4: Create datasets
   - Cell 5-7: Define models
   - Cell 8-9: Train models
   - Cell 10: Evaluate and visualize

### Running the Visualization Script

The standalone visualization script demonstrates illuminant estimation concepts:

```bash
python colorchecker_experiment/visualize_illuminant_estimation.py
```

This generates three figures:
1. `illuminants_comparison.png` - Same scene under different lights
2. `correction_process.png` - How illuminant correction works
3. `ambiguity_problem.png` - Why illuminant estimation is challenging

## Project Structure

```
PhilofColor/
├── colorchecker_experiment/
│   ├── simplecube_experiment.ipynb    # Main experiment notebook
│   └── visualize_illuminant_estimation.py  # Standalone visualization
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
└── .gitignore                         # Git ignore rules
```

## Models

### RGB Baseline
- Input: Raw RGB pixels (3 channels)
- Architecture: ResNet18 encoder + FC layers
- Baseline for comparison

### Relational Model
- Input: Illuminant-dependent relational features (9 channels)
  - Scene-wide absolute chromatic means (3)
  - Specular highlight chromaticity (3)
  - Shadow region chromaticity (3)
- Architecture: ResNet18 encoder (modified for 9 channels) + FC layers
- Uses pretrained ImageNet weights with smart initialization

## Citation

If you use this code, please cite:

- **SimpleCube++ Dataset**: [Kaggle Dataset](https://www.kaggle.com/datasets/savfod/simplecube-raw-images-with-gt-illumination)
- **Relational Color Theory**: Chirimuuta, M. (2015). *Outside Color: Perceptual Science and the Puzzle of Color in Philosophy*. MIT Press.

## License

This project is provided as-is for research and educational purposes.

## Contributing

Contributions welcome! Please feel free to submit issues or pull requests.

