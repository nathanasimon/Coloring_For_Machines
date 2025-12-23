# SimpleCube++ Illuminant Estimation

Illuminant estimation using relational features based on Chirimuuta's theory.

## Quick Start

1. Install dependencies: `pip install torch torchvision scipy pandas kaggle kagglehub`
2. Set Kaggle API token: `export KAGGLE_API_TOKEN='your_token'`
3. Open `SimpleCube_Illuminant_Estimation.ipynb` and run cells sequentially

## Dataset

Download SimpleCube++ dataset from Kaggle: https://www.kaggle.com/datasets/savfod/simplecube-raw-images-with-gt-illumination

The notebook will download it automatically if you have Kaggle API set up.

## Results

- RGB Baseline: ~2.34° mean angular error
- Relational Model: ~2.14° mean angular error
- Improvement: ~8.45%
