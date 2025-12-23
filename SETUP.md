# Setup Guide

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up Kaggle API:**
   ```bash
   # Get token from https://www.kaggle.com/ → Account → API
   export KAGGLE_API_TOKEN='your_token_here'
   ```

3. **Download dataset:**
   - Open `colorchecker_experiment/simplecube_experiment.ipynb`
   - Run Cell 1 to download SimpleCube++ dataset (~2GB)

4. **Run the experiment:**
   - Continue running cells in the notebook sequentially

## Detailed Setup

### Kaggle API Setup

#### Option 1: Environment Variable (Recommended for CI/CD)
```bash
export KAGGLE_API_TOKEN='your_token_here'
```

#### Option 2: Kaggle Credentials File
```bash
# Place kaggle.json in ~/.kaggle/
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

#### Option 3: For Google Colab
```python
from google.colab import files
files.upload()  # Upload kaggle.json
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
```

### Dataset Download

The SimpleCube++ dataset is available on Kaggle:
- **Dataset**: [simplecube-raw-images-with-gt-illumination](https://www.kaggle.com/datasets/savfod/simplecube-raw-images-with-gt-illumination)
- **Size**: ~2GB
- **Format**: PNG images + CSV ground truth files

**Important**: You must accept the dataset terms on Kaggle before downloading.

### Dataset Structure

After download, the dataset should have this structure:
```
SimpleCube++/
├── train/
│   ├── PNG/
│   │   ├── 00_0002.png
│   │   ├── 00_0004.png
│   │   └── ...
│   └── gt.csv
└── test/
    ├── PNG/
    │   ├── 00_0001.png
    │   └── ...
    └── gt.csv
```

### Troubleshooting

#### "KAGGLE_API_TOKEN not set"
- Make sure you've set the environment variable or placed `kaggle.json` in `~/.kaggle/`
- Verify the token is valid by checking your Kaggle account

#### "Dataset terms not accepted"
- Visit the dataset page on Kaggle
- Click "Accept" to accept the terms and conditions

#### "Dataset not found"
- Check that the dataset downloaded successfully
- Verify the path: `SimpleCube++/train/PNG/` should exist
- Try re-running the download cell

#### CUDA/GPU Issues
- The code works on CPU but is much slower
- For GPU: Install CUDA-compatible PyTorch from https://pytorch.org/
- Check GPU availability: `torch.cuda.is_available()`

## Environment Variables

You can set these environment variables to customize behavior:

- `KAGGLE_API_TOKEN`: Your Kaggle API token (required for dataset download)
- `CUDA_VISIBLE_DEVICES`: Specify which GPU to use (e.g., `0` for first GPU)

## Next Steps

After setup:
1. Run the notebook cells sequentially
2. Models will train automatically (expect ~10-20 minutes on GPU)
3. Results and visualizations will be saved automatically
4. Check the evaluation cell for detailed metrics

