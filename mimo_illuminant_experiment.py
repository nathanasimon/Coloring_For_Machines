"""
MIMO Illuminant Estimation Experiment
Converted from Jupyter notebook to plain Python script
Multi-Illuminant Multi-Object (2014) Dataset - Testing Chirimuuta's relational features
"""

# ============================================================================
# IMPORTS AND SETUP
# ============================================================================
# Note: Install dependencies first: pip install torch torchvision scipy pandas pillow tqdm
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import subprocess
import shutil
import json
import zipfile
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from scipy import stats
import scipy.io
from tqdm import tqdm

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

# ============================================================================
# CELL 2: Download MIMO Dataset
# ============================================================================
# Multi-Illuminant Multi-Object (2014) - Perfect for testing Chirimuuta!
# Multiple light sources per scene = need relational reasoning

def download_mimo_dataset():
    """Download and extract MIMO dataset"""
    os.makedirs('data/mimo', exist_ok=True)
    
    # Download MIMO dataset
    url = "http://www5.cs.fau.de/fileadmin/research/datasets/color_and_reflectance/benchmark_mirf.tar.gz"
    tar_path = "data/mimo.tar.gz"
    
    if not os.path.exists(tar_path):
        print("Downloading MIMO dataset...")
        subprocess.run(['wget', url, '-O', tar_path], check=True)
    else:
        print("Dataset archive already exists.")
    
    # Extract tar.gz
    if not os.path.exists('data/mimo/benchmark_mirf'):
        print("Extracting dataset...")
        subprocess.run(['tar', '-xzf', tar_path, '-C', 'data/mimo/'], check=True)
    else:
        print("Dataset already extracted.")
    
    # Check structure
    print("\nDataset structure:")
    result = subprocess.run(['find', 'data/mimo/', '-type', 'd'], capture_output=True, text=True)
    print(result.stdout[:1000])  # Print first 1000 chars

# Uncomment to download dataset:
# download_mimo_dataset()

# ============================================================================
# CELL 3: Diagnostic - Check MIMO Structure
# ============================================================================
def check_mimo_structure():
    """Check MIMO dataset structure"""
    print("="*70)
    print("MIMO Dataset Structure Analysis")
    print("="*70)
    
    # Check archive contents before extracting
    print("\n1. Archive contents:")
    if os.path.exists('data/mimo.tar.gz'):
        result = subprocess.run(['tar', '-tzf', 'data/mimo.tar.gz'], capture_output=True, text=True)
        lines = result.stdout.split('\n')[:50]
        print('\n'.join(lines))
    else:
        print("Archive check failed, already extracted?")
    
    # Check directory structure
    print("\n2. Directory structure:")
    result = subprocess.run(['find', 'data/mimo/', '-type', 'd'], capture_output=True, text=True)
    lines = result.stdout.split('\n')[:20]
    print('\n'.join(lines))
    
    # Check all files
    print("\n3. All files found:")
    result = subprocess.run(['find', 'data/mimo/', '-type', 'f'], capture_output=True, text=True)
    lines = result.stdout.split('\n')[:30]
    print('\n'.join(lines))
    
    # Check for ground truth files
    print("\n4. Ground truth files:")
    result = subprocess.run(['find', 'data/mimo/', '-name', '*illum*', '-o', '-name', '*gt*', '-o', '-name', '*ground*'], 
                          capture_output=True, text=True)
    lines = result.stdout.split('\n')[:20]
    print('\n'.join(lines))
    
    # Check for images
    print("\n5. Image files:")
    result = subprocess.run(['find', 'data/mimo/', '-name', '*.png', '-o', '-name', '*.jpg'], 
                          capture_output=True, text=True)
    lines = result.stdout.split('\n')[:20]
    print('\n'.join(lines))
    
    # Check for readme/documentation
    print("\n6. Documentation files:")
    result = subprocess.run(['find', 'data/mimo/', '-name', '*.txt', '-o', '-name', 'README*', '-o', '-name', '*.md'], 
                          capture_output=True, text=True)
    lines = result.stdout.split('\n')[:10]
    print('\n'.join(lines))
    
    print("\n" + "="*70)
    print("Please check the output above to understand MIMO structure")
    print("="*70)

# Uncomment to check structure:
# check_mimo_structure()

# ============================================================================
# CELL 3b: Parse MIMO Pixel-Wise Ground Truth
# ============================================================================
def parse_pixelwise_ground_truth():
    """Parse MIMO pixel-wise ground truth maps"""
    print("="*80)
    print("PARSING MIMO PIXEL-WISE GROUND TRUTH")
    print("="*80)
    
    # Find ground truth directory
    gt_dir = None
    img_dir = None
    
    # Look for groundtruth directory
    for root, dirs, files in os.walk('data/mimo/'):
        if 'groundtruth' in root.lower() or 'ground_truth' in root.lower():
            gt_dir = root
            print(f"Found ground truth directory: {gt_dir}")
            break
    
    # Find image directory (srgb8bit)
    for root, dirs, files in os.walk('data/mimo/'):
        if 'srgb8bit' in root and any(f.endswith('.png') for f in files):
            img_dir = root
            print(f"Found image directory: {img_dir}")
            break
    
    if gt_dir is None:
        print("\n⚠️  Ground truth directory not found. Searching for alternative formats...")
        for root, dirs, files in os.walk('data/mimo/'):
            if 'lab' in root.lower():
                print(f"Checking: {root}")
                for f in files[:5]:
                    print(f"  File: {f}")
    
    # Dictionary to store pixel-wise ground truth maps
    pixelwise_gt = {}
    
    if gt_dir and os.path.exists(gt_dir):
        print(f"\nLoading pixel-wise ground truth from: {gt_dir}")
        gt_files = [f for f in os.listdir(gt_dir) if f.endswith('.png')]
        print(f"Found {len(gt_files)} ground truth files")
        
        # Load pixel-wise maps
        for gt_file in gt_files[:5]:  # Check first 5
            gt_path = os.path.join(gt_dir, gt_file)
            try:
                gt_img = Image.open(gt_path).convert('RGB')
                gt_array = np.array(gt_img).astype(np.float32) / 255.0
                print(f"  {gt_file}: shape {gt_array.shape}, range [{gt_array.min():.3f}, {gt_array.max():.3f}]")
                pixelwise_gt[gt_file] = gt_array
            except Exception as e:
                print(f"  Error loading {gt_file}: {e}")
        
        if len(pixelwise_gt) > 0:
            print(f"\n✓ Successfully loaded {len(pixelwise_gt)} pixel-wise ground truth maps")
        else:
            print("\n⚠️  Could not load pixel-wise maps. Trying alternative format...")
            
            # Alternative: Check if ground truth is stored as .mat files
            mat_files = glob.glob(os.path.join(gt_dir, '**', '*.mat'), recursive=True)
            if mat_files:
                print(f"Found {len(mat_files)} .mat files")
                for mat_file in mat_files[:3]:
                    try:
                        mat_data = scipy.io.loadmat(mat_file)
                        print(f"  {os.path.basename(mat_file)}: keys = {list(mat_data.keys())[:5]}")
                    except Exception as e:
                        print(f"  Error: {e}")
    
    # If we still don't have pixel-wise GT, check if there's a different structure
    if len(pixelwise_gt) == 0:
        print("\n" + "="*80)
        print("ALTERNATIVE: Checking for per-image illuminant files...")
        print("="*80)
        
        readme_files = glob.glob('data/mimo/**/*README*', recursive=True)
        readme_files.extend(glob.glob('data/mimo/**/*readme*', recursive=True))
        readme_files.extend(glob.glob('data/mimo/**/*.txt', recursive=True))
        
        if readme_files:
            print(f"Found {len(readme_files)} documentation files:")
            for readme in readme_files[:3]:
                print(f"  {readme}")
                try:
                    with open(readme, 'r') as f:
                        lines = f.readlines()[:20]
                        print("    First 20 lines:")
                        for line in lines:
                            print(f"      {line.strip()}")
                except:
                    pass
    
    return pixelwise_gt, gt_dir, img_dir

def compute_crop_illuminant(pixelwise_map, crop_coords):
    """
    Compute average illuminant for a crop region from pixel-wise map.
    
    Args:
        pixelwise_map: H×W×3 array of illuminant RGB values
        crop_coords: (x0, y0, x1, y1) crop coordinates
    
    Returns:
        Average illuminant [R, G, B] for that crop
    """
    x0, y0, x1, y1 = crop_coords
    crop_region = pixelwise_map[y0:y1, x0:x1, :]
    
    # Average over the crop region
    avg_illum = np.mean(crop_region, axis=(0, 1))
    
    # Normalize to unit vector (illuminants are typically normalized)
    norm = np.linalg.norm(avg_illum)
    if norm > 0:
        avg_illum = avg_illum / norm
    
    return avg_illum.tolist()

# ============================================================================
# CELL 4: Dataset with 6 crops per image + PIXEL-WISE PER-CROP GROUND TRUTH
# ============================================================================
class IlluminantDatasetWithCrops(Dataset):
    def __init__(self, img_dir, pixelwise_gt_dir=None, size=128, crops_per_image=6):
        self.img_dir = img_dir
        self.size = size
        self.crops_per_image = crops_per_image
        
        # Find images
        self.images = []
        for root, dirs, files in os.walk(img_dir):
            for f in files:
                if f.endswith('.png'):
                    self.images.append((f, os.path.join(root, f)))
        
        # Load pixel-wise ground truth maps
        self.pixelwise_gt = {}
        if pixelwise_gt_dir and os.path.exists(pixelwise_gt_dir):
            print(f"Loading pixel-wise ground truth from: {pixelwise_gt_dir}")
            gt_files = [f for f in os.listdir(pixelwise_gt_dir) if f.endswith('.png')]
            
            for gt_file in gt_files:
                gt_path = os.path.join(pixelwise_gt_dir, gt_file)
                try:
                    gt_img = Image.open(gt_path).convert('RGB')
                    gt_array = np.array(gt_img).astype(np.float32) / 255.0
                    # Normalize each pixel to unit vector (illuminants are normalized)
                    norms = np.linalg.norm(gt_array, axis=2, keepdims=True)
                    norms = np.maximum(norms, 1e-8)  # Avoid division by zero
                    gt_array = gt_array / norms
                    self.pixelwise_gt[gt_file] = gt_array
                except Exception as e:
                    print(f"  Warning: Could not load {gt_file}: {e}")
            
            print(f"  ✓ Loaded {len(self.pixelwise_gt)} pixel-wise ground truth maps")
        else:
            print("⚠️  No pixel-wise ground truth directory provided. Will use fallback.")
        
        # Match images with ground truth
        matched_images = []
        for img_name, img_path in self.images:
            # Try to find matching ground truth
            if img_name in self.pixelwise_gt:
                matched_images.append((img_name, img_path))
            else:
                # Try alternative naming (e.g., different extension, prefix, etc.)
                base_name = os.path.splitext(img_name)[0]
                for gt_name in self.pixelwise_gt.keys():
                    if base_name in gt_name or gt_name.startswith(base_name):
                        matched_images.append((img_name, img_path))
                        break
        
        if len(matched_images) == 0:
            print("⚠️  No matching ground truth found. Using all images with fallback.")
            matched_images = self.images
        
        self.images = matched_images
        print(f"Found {len(self.images)} images with pixel-wise ground truth")
    
    def __len__(self):
        return len(self.images) * self.crops_per_image
    
    def __getitem__(self, idx):
        img_idx = idx // self.crops_per_image
        crop_idx = idx % self.crops_per_image
        
        img_name, img_path = self.images[img_idx]
        img = Image.open(img_path).convert('RGB')
        
        # MIMO images are 452×302
        w, h = img.size
        crop_w = w // 3
        crop_h = h // 2
        
        crops_coords = [
            (0, 0, crop_w, crop_h),
            (crop_w, 0, 2*crop_w, crop_h),
            (2*crop_w, 0, w, crop_h),
            (0, crop_h, crop_w, h),
            (crop_w, crop_h, 2*crop_w, h),
            (2*crop_w, crop_h, w, h)
        ]
        
        crop_coords_crop = crops_coords[crop_idx]
        
        # Crop image
        crop = img.crop(crop_coords_crop)
        crop = crop.resize((self.size, self.size))
        crop_tensor = torch.tensor(np.array(crop)).permute(2,0,1).float() / 255.0
        
        # Compute per-crop ground truth from pixel-wise map
        if img_name in self.pixelwise_gt:
            pixelwise_map = self.pixelwise_gt[img_name]
            # Compute average illuminant for this crop region
            x0, y0, x1, y1 = crop_coords_crop
            crop_region = pixelwise_map[y0:y1, x0:x1, :]
            avg_illum = np.mean(crop_region, axis=(0, 1))
            # Normalize
            norm = np.linalg.norm(avg_illum)
            if norm > 0:
                avg_illum = avg_illum / norm
            illum = torch.tensor(avg_illum, dtype=torch.float32)
        else:
            # Fallback: try to find matching GT by name
            base_name = os.path.splitext(img_name)[0]
            found_gt = None
            for gt_name, gt_map in self.pixelwise_gt.items():
                if base_name in gt_name or gt_name.startswith(base_name):
                    found_gt = gt_map
                    break
            
            if found_gt is not None:
                x0, y0, x1, y1 = crop_coords_crop
                crop_region = found_gt[y0:y1, x0:x1, :]
                avg_illum = np.mean(crop_region, axis=(0, 1))
                norm = np.linalg.norm(avg_illum)
                if norm > 0:
                    avg_illum = avg_illum / norm
                illum = torch.tensor(avg_illum, dtype=torch.float32)
            else:
                # Ultimate fallback: neutral illuminant
                print(f"  Warning: No GT for {img_name}, using neutral illuminant")
                illum = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
        
        return crop_tensor, illum

# Setup dataset
def setup_dataset():
    """Setup MIMO dataset with train/val/test splits"""
    # Find image directory
    img_dir = None
    srgb_dirs = []
    
    for root, dirs, files in os.walk('data/mimo/'):
        if 'srgb8bit' in root and any(f.endswith('.png') or f.endswith('.jpg') for f in files):
            srgb_dirs.append(root)
    
    if len(srgb_dirs) > 0:
        img_dir = srgb_dirs[0]
        print(f"Found MIMO images in: {img_dir}")
    else:
        for root, dirs, files in os.walk('data/mimo/'):
            if any(f.endswith('.png') or f.endswith('.jpg') for f in files):
                if 'mask' not in root.lower():
                    img_dir = root
                    print(f"Found MIMO images in: {img_dir}")
                    break
    
    if img_dir is None:
        raise FileNotFoundError("No image directory found")
    
    # Find pixel-wise ground truth directory
    pixelwise_gt_dir = None
    for root, dirs, files in os.walk('data/mimo/'):
        if 'groundtruth' in root.lower() or 'ground_truth' in root.lower():
            pixelwise_gt_dir = root
            break
    
    if pixelwise_gt_dir is None:
        print("⚠️  WARNING: Pixel-wise ground truth directory not found!")
        print("   Will use fallback (neutral illuminants).")
    else:
        print(f"✓ Using pixel-wise ground truth from: {pixelwise_gt_dir}")
    
    # Create dataset
    dataset = IlluminantDatasetWithCrops(img_dir, pixelwise_gt_dir=pixelwise_gt_dir, crops_per_image=6)
    print(f"Total crops: {len(dataset)} (from {len(dataset.images)} images)")
    
    # Split by IMAGES (not crops) to prevent leakage
    num_images = len(dataset.images)
    indices = list(range(num_images))
    np.random.seed(42)
    np.random.shuffle(indices)
    
    train_img_indices = indices[:14]  # 14 images
    val_img_indices = indices[14:17]  # 3 images
    test_img_indices = indices[17:20] # 3 images
    
    # Convert to crop indices (6 crops per image)
    train_indices = [i*6 + j for i in train_img_indices for j in range(6)]  # 84 crops
    val_indices = [i*6 + j for i in val_img_indices for j in range(6)]      # 18 crops
    test_indices = [i*6 + j for i in test_img_indices for j in range(6)]    # 18 crops
    
    train_subset = torch.utils.data.Subset(dataset, train_indices)
    val_subset = torch.utils.data.Subset(dataset, val_indices)
    test_subset = torch.utils.data.Subset(dataset, test_indices)
    
    train_loader = DataLoader(train_subset, batch_size=16, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_subset, batch_size=16, num_workers=2)
    test_loader = DataLoader(test_subset, batch_size=16, num_workers=2)
    
    print(f"Train: {len(train_subset)} crops from 14 images")
    print(f"Val: {len(val_subset)} crops from 3 images")
    print(f"Test: {len(test_subset)} crops from 3 images")
    
    return dataset, train_loader, val_loader, test_loader, train_subset, val_subset, test_subset

# ============================================================================
# CELL 5: Relational Features (CHIRIMUUTA)
# ============================================================================
class RelationalFeatures(nn.Module):
    """
    CHIRIMUUTA'S KEY INSIGHT:
    Chromatic ratios (R/G, B/G) stay constant when light changes
    - White paper: R/G ≈ 1.0 under ANY light
    - Red apple: R/G > 1.0 under ANY light
    These ratios reveal object color independent of illumination
    """
    def forward(self, rgb):
        r, g, b = rgb[:,0:1], rgb[:,1:2], rgb[:,2:3]
        
        # Chromatic ratios (lighting-invariant) - THE RELATIONAL PART
        rg = torch.clamp(r / (g + 1e-8), 0, 3)
        bg = torch.clamp(b / (g + 1e-8), 0, 3)
        
        # Local contrast (relational, not absolute)
        mean = F.avg_pool2d(rgb, 7, stride=1, padding=3)
        contrast = rgb - mean
        
        # Gradients
        gray = 0.299*r + 0.587*g + 0.114*b
        sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], device=rgb.device).view(1,1,3,3).float()
        sobel_y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], device=rgb.device).view(1,1,3,3).float()
        gx = F.conv2d(gray, sobel_x, padding=1)
        gy = F.conv2d(gray, sobel_y, padding=1)
        grad = torch.sqrt(gx**2 + gy**2 + 1e-8)
        
        # Combine: RGB(3) + rg(1) + bg(1) + contrast(3) + grad(1) = 9 channels
        return torch.cat([rgb, rg, bg, contrast, grad], dim=1)

# ============================================================================
# CELL 6: RGB Baseline Model
# ============================================================================
class RGBModel(nn.Module):
    """RGB baseline: raw pixels → predict light color"""
    def __init__(self):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 3),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.encoder(x).view(x.size(0), -1)
        return self.fc(x)

# ============================================================================
# CELL 7: Relational Model
# ============================================================================
class RelationalModel(nn.Module):
    """Relational: extract ratios → predict light color"""
    def __init__(self):
        super().__init__()
        self.features = RelationalFeatures()
        
        # Adapt 9 channels → 3 for ResNet
        self.adapt = nn.Conv2d(9, 3, 1)
        
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 3),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.features(x)  # Extract relational features
        x = self.adapt(x)
        x = self.encoder(x).view(x.size(0), -1)
        return self.fc(x)

# ============================================================================
# CELL 8: Training Function
# ============================================================================
def angular_error(pred, target):
    """Standard metric: angle between predicted and true illuminant"""
    pred = F.normalize(pred, p=2, dim=1)
    target = F.normalize(target, p=2, dim=1)
    cos = (pred * target).sum(dim=1).clamp(-1, 1)
    return torch.acos(cos) * 180 / 3.14159

def train(model, train_loader, val_loader, epochs=30, model_name=None):
    """Train a model"""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    best_error = 999
    
    if model_name is None:
        model_name = model.__class__.__name__
    
    for epoch in range(epochs):
        # Train
        model.train()
        for imgs, illums in train_loader:
            imgs, illums = imgs.to(device), illums.to(device)
            pred = model(imgs)
            loss = F.mse_loss(pred, illums)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # Validate
        model.eval()
        errors = []
        with torch.no_grad():
            for imgs, illums in val_loader:
                imgs, illums = imgs.to(device), illums.to(device)
                pred = model(imgs)
                errors.extend(angular_error(pred, illums).cpu().numpy())
        
        mean_error = np.mean(errors)
        print(f"Epoch {epoch+1}: {mean_error:.2f}°")
        
        if mean_error < best_error:
            best_error = mean_error
            torch.save(model.state_dict(), f'{model_name}_best.pth')
    
    return model

# ============================================================================
# CELL 12: Visualizations & Detailed Evaluation
# ============================================================================
def visualize_predictions(rgb_model, rel_model, dataloader, device, num_samples=6):
    """Visualize illuminant predictions vs ground truth"""
    rgb_model.eval()
    rel_model.eval()
    
    images, illums = next(iter(dataloader))
    images, illums = images[:num_samples].to(device), illums[:num_samples].to(device)
    
    with torch.no_grad():
        rgb_preds = rgb_model(images)
        rel_preds = rel_model(images)
    
    # Normalize predictions for visualization
    rgb_preds_norm = F.normalize(rgb_preds, p=2, dim=1)
    rel_preds_norm = F.normalize(rel_preds, p=2, dim=1)
    illums_norm = F.normalize(illums, p=2, dim=1)
    
    # Calculate errors
    rgb_errors = angular_error(rgb_preds_norm, illums_norm).cpu().numpy()
    rel_errors = angular_error(rel_preds_norm, illums_norm).cpu().numpy()
    
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4*num_samples))
    for i in range(num_samples):
        # Show image
        img_display = images[i].cpu().permute(1, 2, 0).numpy()
        img_display = np.clip(img_display, 0, 1)
        axes[i, 0].imshow(img_display)
        axes[i, 0].set_title('Input Image')
        axes[i, 0].axis('off')
        
        # Ground truth illuminant
        gt_rgb = illums_norm[i].cpu().numpy()
        axes[i, 1].bar(['R', 'G', 'B'], gt_rgb, color=['red', 'green', 'blue'], alpha=0.7)
        axes[i, 1].set_title(f'Ground Truth\n{gt_rgb}')
        axes[i, 1].set_ylim(0, 1)
        
        # RGB prediction
        rgb_rgb = rgb_preds_norm[i].cpu().numpy()
        axes[i, 2].bar(['R', 'G', 'B'], rgb_rgb, color=['red', 'green', 'blue'], alpha=0.7)
        axes[i, 2].set_title(f'RGB Model\nError: {rgb_errors[i]:.2f}°')
        axes[i, 2].set_ylim(0, 1)
        
        # Relational prediction
        rel_rgb = rel_preds_norm[i].cpu().numpy()
        axes[i, 3].bar(['R', 'G', 'B'], rel_rgb, color=['red', 'green', 'blue'], alpha=0.7)
        axes[i, 3].set_title(f'Relational Model\nError: {rel_errors[i]:.2f}°')
        axes[i, 3].set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('illuminant_predictions_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_error_distribution(rgb_errors, rel_errors):
    """Plot error distribution comparison"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram
    axes[0].hist(rgb_errors, bins=30, alpha=0.5, label='RGB', color='blue', edgecolor='black')
    axes[0].hist(rel_errors, bins=30, alpha=0.5, label='Relational', color='red', edgecolor='black')
    axes[0].set_xlabel('Angular Error (degrees)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Error Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    axes[1].boxplot([rgb_errors, rel_errors], tick_labels=['RGB', 'Relational'])
    axes[1].set_ylabel('Angular Error (degrees)')
    axes[1].set_title('Error Distribution (Box Plot)')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('error_distribution_detailed.png', dpi=150, bbox_inches='tight')
    plt.show()

def detailed_evaluation(rgb_model, rel_model, dataloader, device):
    """Detailed per-image evaluation"""
    rgb_model.eval()
    rel_model.eval()
    
    rgb_errors = []
    rel_errors = []
    
    with torch.no_grad():
        for imgs, illums in tqdm(dataloader, desc='Evaluating'):
            imgs, illums = imgs.to(device), illums.to(device)
            
            rgb_pred = rgb_model(imgs)
            rel_pred = rel_model(imgs)
            
            rgb_err = angular_error(rgb_pred, illums).cpu().numpy()
            rel_err = angular_error(rel_pred, illums).cpu().numpy()
            
            rgb_errors.extend(rgb_err)
            rel_errors.extend(rel_err)
    
    rgb_errors = np.array(rgb_errors)
    rel_errors = np.array(rel_errors)
    
    # Statistical tests
    t_stat, p_value = stats.ttest_rel(rgb_errors, rel_errors)
    mean_diff = np.mean(rel_errors) - np.mean(rgb_errors)
    pooled_std = np.sqrt((np.std(rgb_errors)**2 + np.std(rel_errors)**2) / 2)
    cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
    
    # Percentiles
    percentiles = [25, 50, 75, 90, 95, 99]
    
    print("\n" + "="*70)
    print("DETAILED EVALUATION RESULTS")
    print("="*70)
    print(f"\n{'Metric':<20} {'RGB':<15} {'Relational':<15} {'Difference':<15}")
    print("-"*70)
    print(f"{'Mean Error':<20} {np.mean(rgb_errors):<15.4f} {np.mean(rel_errors):<15.4f} {mean_diff:>+14.4f}°")
    print(f"{'Median Error':<20} {np.median(rgb_errors):<15.4f} {np.median(rel_errors):<15.4f} {np.median(rel_errors) - np.median(rgb_errors):>+14.4f}°")
    print(f"{'Std Dev':<20} {np.std(rgb_errors):<15.4f} {np.std(rel_errors):<15.4f}")
    print(f"{'Min Error':<20} {np.min(rgb_errors):<15.4f} {np.min(rel_errors):<15.4f}")
    print(f"{'Max Error':<20} {np.max(rgb_errors):<15.4f} {np.max(rel_errors):<15.4f}")
    
    print(f"\n{'Percentiles':<20} {'RGB':<15} {'Relational':<15}")
    print("-"*70)
    for p in percentiles:
        rgb_p = np.percentile(rgb_errors, p)
        rel_p = np.percentile(rel_errors, p)
        print(f"{p}th percentile{'':<10} {rgb_p:<15.4f} {rel_p:<15.4f}")
    
    print(f"\n{'Statistical Test':<20} {'Value':<15}")
    print("-"*70)
    print(f"{'t-statistic':<20} {t_stat:<15.4f}")
    print(f"{'p-value':<20} {p_value:<15.4f}")
    print(f"{'Cohen\\'s d':<20} {cohens_d:<15.4f}")
    print(f"{'Significant':<20} {'Yes' if p_value < 0.05 else 'No'}")
    
    improvement = (np.mean(rgb_errors) - np.mean(rel_errors)) / np.mean(rgb_errors) * 100
    print(f"\nImprovement: {improvement:.2f}%")
    
    return rgb_errors, rel_errors, {
        't_statistic': t_stat,
        'p_value': p_value,
        'cohens_d': cohens_d,
        'improvement': improvement
    }

# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    print("="*80)
    print("MIMO Illuminant Estimation Experiment")
    print("="*80)
    
    # Setup dataset
    print("\n[1/5] Setting up dataset...")
    dataset, train_loader, val_loader, test_loader, train_subset, val_subset, test_subset = setup_dataset()
    
    # Create models
    print("\n[2/5] Creating models...")
    rgb_model = RGBModel()
    rel_model = RelationalModel()
    print("✓ Models created")
    
    # Train RGB model
    print("\n[3/5] Training RGB baseline model...")
    rgb_model = train(rgb_model, train_loader, val_loader, epochs=20, model_name='RGBModel')
    print("✓ RGB model trained")
    
    # Train Relational model
    print("\n[4/5] Training Relational model...")
    rel_model = train(rel_model, train_loader, val_loader, epochs=20, model_name='RelationalModel')
    print("✓ Relational model trained")
    
    # Load best models
    rgb_model.load_state_dict(torch.load('RGBModel_best.pth'))
    rel_model.load_state_dict(torch.load('RelationalModel_best.pth'))
    
    # Evaluate
    print("\n[5/5] Evaluating models...")
    rgb_errors_detailed, rel_errors_detailed, stats_dict = detailed_evaluation(
        rgb_model, rel_model, test_loader, device
    )
    
    # Visualizations
    print("\nGenerating visualizations...")
    visualize_predictions(rgb_model, rel_model, test_loader, device, num_samples=6)
    plot_error_distribution(rgb_errors_detailed, rel_errors_detailed)
    
    # Save results
    np.save('rgb_errors_detailed.npy', rgb_errors_detailed)
    np.save('rel_errors_detailed.npy', rel_errors_detailed)
    np.save('statistical_results.npy', stats_dict)
    
    print("\n✓ Experiment complete!")
    print("✓ Results saved to .npy files!")
    print("✓ Visualizations saved!")


