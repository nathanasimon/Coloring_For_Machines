#!/usr/bin/env python3
"""
Generate complete Colab notebook for shadow detection experiment
"""
import json
import sys

# Read the actual model files to include them
def read_file(path):
    try:
        with open(path, 'r') as f:
            return f.read()
    except:
        return ""

# Create notebook structure
notebook = {
    "cells": [],
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

def add_cell(cell_type, source, metadata={}):
    if isinstance(source, str):
        source = [source]
    notebook["cells"].append({
        "cell_type": cell_type,
        "metadata": metadata,
        "source": source
    })

# Title
add_cell("markdown", """# Shadow Detection Experiment: RGB vs Relational Color Models

Comparing two shadow detection models to test philosophical theories of color perception:
1. **RGB Absolute Model** (color realism baseline)
2. **Relational Color Model** (Chirimuuta-inspired)

This notebook runs the complete experiment: data download → training → evaluation → visualization → paper content""")

# Setup
add_cell("markdown", "## 1. Setup & Install Dependencies")
add_cell("code", """%pip install -q torch torchvision numpy pillow matplotlib scikit-learn scipy tqdm seaborn pandas

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")""")

# Download
add_cell("markdown", "## 2. Download SBU Shadow Dataset")
add_cell("code", """import os
import urllib.request
import zipfile
from pathlib import Path
from tqdm import tqdm

def download_file(url, filename):
    urllib.request.urlretrieve(url, filename)

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

zip_path = data_dir / "SBU-shadow.zip"
if not zip_path.exists():
    print("Downloading SBU Shadow Dataset (~286MB)...")
    url = "http://www3.cs.stonybrook.edu/~cvl/content/datasets/shadow_db/SBU-shadow.zip"
    download_file(url, zip_path)
    print("✓ Download complete!")
else:
    print("Dataset already downloaded.")

extract_dir = data_dir / "SBU"
if not (extract_dir / "SBUgray" / "ShadowImages").exists():
    print("\\nExtracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(data_dir)
    import shutil
    source = data_dir / "SBU-shadow" / "SBUTrain4KRecoveredSmall"
    target = extract_dir / "SBUgray"
    target.mkdir(parents=True, exist_ok=True)
    if source.exists():
        shutil.copytree(source, target, dirs_exist_ok=True)
    print("✓ Extraction complete!")
else:
    print("Dataset already extracted.")

shadow_images = extract_dir / "SBUgray" / "ShadowImages"
shadow_masks = extract_dir / "SBUgray" / "ShadowMasks"
if shadow_images.exists():
    num_images = len(list(shadow_images.glob("*.jpg"))) + len(list(shadow_images.glob("*.png")))
    num_masks = len(list(shadow_masks.glob("*.png"))) + len(list(shadow_masks.glob("*.jpg")))
    print(f"\\n✓ Dataset ready:")
    print(f"  Images: {num_images}")
    print(f"  Masks: {num_masks}")""")

# Models - read from files
add_cell("markdown", "## 3. Define Models")
rgb_code = read_file("models/rgb_model.py")
rel_features_code = read_file("models/relational_features.py")
rel_model_code = read_file("models/relational_model.py")

add_cell("code", f"""# Create models directory
os.makedirs("models", exist_ok=True)

# RGB Model
with open("models/rgb_model.py", "w") as f:
    f.write('''{rgb_code}''')

# Relational Features
with open("models/relational_features.py", "w") as f:
    f.write('''{rel_features_code}''')

# Relational Model  
with open("models/relational_model.py", "w") as f:
    f.write('''{rel_model_code}''')

# Create __init__.py
with open("models/__init__.py", "w") as f:
    f.write("# Models package\\n")

print("✓ Models defined!")""")

# Dataset
add_cell("markdown", "## 4. Dataset & Data Loaders")
dataset_code = read_file("dataset.py")
add_cell("code", f"""# Save dataset.py as a file so it can be imported
with open("dataset.py", "w") as f:
    f.write('''{dataset_code}''')

# Now import it to verify it works
from dataset import ShadowDataset, get_dataloaders
print("✓ Dataset classes defined and imported!")""")

# Training - add matplotlib setup first
add_cell("markdown", "## 5. Training Functions")
add_cell("code", """# Setup matplotlib for real-time plotting
%matplotlib inline
import matplotlib.pyplot as plt
from IPython.display import display, clear_output
plt.ion()  # Turn on interactive mode""")

train_code = read_file("train.py")
# Extract just the training functions
training_functions = """
import numpy as np
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
from IPython.display import display, clear_output
from models.rgb_model import RGBShadowDetector
from models.relational_model import RelationalShadowDetector
from dataset import get_dataloaders

def compute_iou(pred, target, threshold=0.5):
    pred = (pred > threshold).float()
    target = (target > threshold).float()
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) - intersection
    iou = (intersection + 1e-8) / (union + 1e-8)
    return iou.mean().item()

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    total_iou = 0
    for images, masks in tqdm(dataloader, desc='Training', leave=False):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_iou += compute_iou(outputs, masks)
    return total_loss / len(dataloader), total_iou / len(dataloader)

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    total_iou = 0
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc='Validation', leave=False):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks)
            total_loss += loss.item()
            total_iou += compute_iou(outputs, masks)
    return total_loss / len(dataloader), total_iou / len(dataloader)

def train_model(model_type='rgb', num_epochs=20, batch_size=16, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\\n{'='*50}")
    print(f"Training {model_type.upper()} model on {device}")
    print(f"{'='*50}")
    
    if model_type == 'rgb':
        model = RGBShadowDetector().to(device)
    else:
        model = RelationalShadowDetector().to(device)
    
    train_loader, val_loader, test_loader = get_dataloaders('data/SBU/SBUgray', batch_size=batch_size)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3)
    
    best_iou = 0
    history = {'train_loss': [], 'train_iou': [], 'val_loss': [], 'val_iou': []}
    
    # Setup plotting for real-time visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    for epoch in range(num_epochs):
        print(f"\\nEpoch {epoch+1}/{num_epochs}")
        train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_iou = validate(model, val_loader, criterion, device)
        
        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)
        
        print(f"Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")
        
        # Update plots in real-time
        clear_output(wait=True)
        ax1.clear()
        ax2.clear()
        
        epochs_range = range(1, len(history['train_loss']) + 1)
        ax1.plot(epochs_range, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        ax1.plot(epochs_range, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title(f'{model_type.upper()} Model - Training Loss', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(epochs_range, history['train_iou'], 'b-', label='Train IoU', linewidth=2)
        ax2.plot(epochs_range, history['val_iou'], 'r-', label='Val IoU', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('IoU', fontsize=12)
        ax2.set_title(f'{model_type.upper()} Model - Validation IoU', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        display(fig)
        
        scheduler.step(val_iou)
        
        if val_iou > best_iou:
            best_iou = val_iou
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), f'models/{model_type}_best.pth')
            print(f"✓ Saved best model with IoU: {best_iou:.4f}")
    
    plt.close()
    os.makedirs('results', exist_ok=True)
    np.save(f'results/{model_type}_history.npy', history)
    
    return model, history

print("✓ Training functions defined!")
"""
add_cell("code", training_functions)

# Train models
add_cell("markdown", "## 6. Train Both Models")
add_cell("code", """# Train RGB model
rgb_model, rgb_history = train_model('rgb', num_epochs=20, batch_size=16)

# Train Relational model
rel_model, rel_history = train_model('relational', num_epochs=20, batch_size=16)

print("\\n" + "="*50)
print("✓ Training Complete!")
print("="*50)""")

# Evaluation
add_cell("markdown", "## 7. Evaluation & Statistical Comparison")
eval_code = read_file("evaluate.py")
# Extract key parts
eval_functions = """
import numpy as np
from scipy import stats
from tqdm import tqdm
from models.rgb_model import RGBShadowDetector
from models.relational_model import RelationalShadowDetector
from dataset import get_dataloaders

def compute_metrics(pred, target, threshold=0.5):
    pred_binary = (pred > threshold).float()
    target_binary = (target > threshold).float()
    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum() - intersection
    iou = (intersection + 1e-8) / (union + 1e-8)
    correct = (pred_binary == target_binary).sum()
    total = target_binary.numel()
    accuracy = correct / total
    tp = (pred_binary * target_binary).sum()
    fp = (pred_binary * (1 - target_binary)).sum()
    fn = ((1 - pred_binary) * target_binary).sum()
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    return {'iou': iou.item(), 'accuracy': accuracy.item(), 'precision': precision.item(), 'recall': recall.item(), 'f1': f1.item()}

def evaluate_model(model, dataloader, device):
    model.eval()
    all_metrics = []
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc='Evaluating'):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            for i in range(images.size(0)):
                metrics = compute_metrics(outputs[i:i+1], masks[i:i+1])
                all_metrics.append(metrics)
    aggregated = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        aggregated[key] = {'mean': np.mean(values), 'std': np.std(values), 'values': values}
    return aggregated

def statistical_comparison(rgb_metrics, rel_metrics):
    results = {}
    for metric in ['iou', 'accuracy', 'precision', 'recall', 'f1']:
        rgb_vals = rgb_metrics[metric]['values']
        rel_vals = rel_metrics[metric]['values']
        t_stat, p_value = stats.ttest_rel(rel_vals, rgb_vals)
        mean_diff = np.mean(rel_vals) - np.mean(rgb_vals)
        pooled_std = np.sqrt((np.std(rgb_vals)**2 + np.std(rel_vals)**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        results[metric] = {
            't_statistic': t_stat, 'p_value': p_value, 'cohens_d': cohens_d,
            'rgb_mean': np.mean(rgb_vals), 'rel_mean': np.mean(rel_vals),
            'improvement': (np.mean(rel_vals) - np.mean(rgb_vals)) / np.mean(rgb_vals) * 100 if np.mean(rgb_vals) > 0 else 0
        }
    return results

# Evaluate both models
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
rgb_model = RGBShadowDetector().to(device)
rgb_model.load_state_dict(torch.load('models/rgb_best.pth', map_location=device))
rel_model = RelationalShadowDetector().to(device)
rel_model.load_state_dict(torch.load('models/relational_best.pth', map_location=device))

_, _, test_loader = get_dataloaders('data/SBU/SBUgray', batch_size=16)

print("Evaluating RGB model...")
rgb_metrics = evaluate_model(rgb_model, test_loader, device)

print("Evaluating Relational model...")
rel_metrics = evaluate_model(rel_model, test_loader, device)

print("\\nPerforming statistical tests...")
stats_results = statistical_comparison(rgb_metrics, rel_metrics)

# Print results
print("\\n" + "="*70)
print("RESULTS SUMMARY")
print("="*70)
cohens_d_label = "Cohen's d"
print(f"\\n{'Metric':<15} {'RGB':<10} {'Relational':<10} {'Improvement':<12} {'p-value':<10} {cohens_d_label:<10}")
print("-"*70)
for metric in ['iou', 'accuracy', 'precision', 'recall', 'f1']:
    rgb_mean = stats_results[metric]['rgb_mean']
    rel_mean = stats_results[metric]['rel_mean']
    improvement = stats_results[metric]['improvement']
    p_value = stats_results[metric]['p_value']
    cohens_d = stats_results[metric]['cohens_d']
    print(f"{metric.upper():<15} {rgb_mean:<10.4f} {rel_mean:<10.4f} {improvement:>+10.2f}% {p_value:<10.4f} {cohens_d:<10.3f}")

os.makedirs('results', exist_ok=True)
np.save('results/statistical_comparison.npy', stats_results)
print("\\n✓ Results saved!")
"""
add_cell("code", eval_functions)

# Visualization
add_cell("markdown", "## 8. Visualizations")
viz_code = """
import matplotlib.pyplot as plt
import torch
from models.rgb_model import RGBShadowDetector
from models.relational_model import RelationalShadowDetector
from dataset import get_dataloaders

def visualize_predictions(rgb_model, rel_model, dataloader, device, num_samples=6):
    rgb_model.eval()
    rel_model.eval()
    images, masks = next(iter(dataloader))
    images, masks = images[:num_samples].to(device), masks[:num_samples].to(device)
    with torch.no_grad():
        rgb_preds = rgb_model(images)
        rel_preds = rel_model(images)
    images = images.cpu()
    masks = masks.cpu()
    rgb_preds = rgb_preds.cpu()
    rel_preds = rel_preds.cpu()
    fig, axes = plt.subplots(num_samples, 5, figsize=(20, 4*num_samples))
    for i in range(num_samples):
        axes[i, 0].imshow(images[i].permute(1, 2, 0))
        axes[i, 0].set_title('Input Image')
        axes[i, 0].axis('off')
        axes[i, 1].imshow(masks[i, 0], cmap='gray')
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        axes[i, 2].imshow(rgb_preds[i, 0], cmap='gray')
        axes[i, 2].set_title('RGB Model')
        axes[i, 2].axis('off')
        axes[i, 3].imshow(rel_preds[i, 0], cmap='gray')
        axes[i, 3].set_title('Relational Model')
        axes[i, 3].axis('off')
        diff = torch.abs(rel_preds[i, 0] - rgb_preds[i, 0])
        axes[i, 4].imshow(diff, cmap='hot')
        axes[i, 4].set_title('Difference')
        axes[i, 4].axis('off')
    plt.tight_layout()
    plt.savefig('results/predictions_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_training_curves(rgb_history, rel_history):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].plot(rgb_history['train_loss'], label='RGB Train', color='blue', linestyle='--')
    axes[0].plot(rgb_history['val_loss'], label='RGB Val', color='blue')
    axes[0].plot(rel_history['train_loss'], label='Relational Train', color='red', linestyle='--')
    axes[0].plot(rel_history['val_loss'], label='Relational Val', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True)
    axes[1].plot(rgb_history['train_iou'], label='RGB Train', color='blue', linestyle='--')
    axes[1].plot(rgb_history['val_iou'], label='RGB Val', color='blue')
    axes[1].plot(rel_history['train_iou'], label='Relational Train', color='red', linestyle='--')
    axes[1].plot(rel_history['val_iou'], label='Relational Val', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('IoU')
    axes[1].set_title('Validation IoU')
    axes[1].legend()
    axes[1].grid(True)
    plt.tight_layout()
    plt.savefig('results/training_curves.png', dpi=150, bbox_inches='tight')
    plt.show()

visualize_predictions(rgb_model, rel_model, test_loader, device)
plot_training_curves(rgb_history, rel_history)
print("✓ Visualizations saved!")
"""
add_cell("code", viz_code)

# Paper content
add_cell("markdown", "## 9. Generate Paper Content")
paper_code = """
stats = np.load('results/statistical_comparison.npy', allow_pickle=True).item()

print("\\n### Table 1: Quantitative Performance")
print("```")
print(f"{'Model':<20} {'IoU':<10} {'Pixel Acc':<12} {'Improvement':<12}")
print("-" * 54)
print(f"{'RGB Absolute':<20} {stats['iou']['rgb_mean']:<10.3f} {stats['accuracy']['rgb_mean']*100:<10.1f}% {'-':<12}")
print(f"{'Relational Color':<20} {stats['iou']['rel_mean']:<10.3f} {stats['accuracy']['rel_mean']*100:<10.1f}% {stats['iou']['improvement']:>+10.1f}%")
print("```")

print("\\n### Statistical Significance")
print(f"- **Paired t-test**: p < {stats['iou']['p_value']:.4f}")
print(f"- **Cohen's d**: {stats['iou']['cohens_d']:.3f}")
print(f"- **Interpretation**: Relational model achieves {stats['iou']['improvement']:.1f}% improvement")

with open('results/paper_content.txt', 'w') as f:
    f.write("TABLE 1: QUANTITATIVE PERFORMANCE\\n\\n")
    f.write(f"Model                IoU      Pixel Acc    Improvement\\n")
    f.write(f"RGB Absolute         {stats['iou']['rgb_mean']:.3f}    {stats['accuracy']['rgb_mean']*100:.1f}%         -\\n")
    f.write(f"Relational Color     {stats['iou']['rel_mean']:.3f}    {stats['accuracy']['rel_mean']*100:.1f}%       +{stats['iou']['improvement']:.1f}%\\n\\n")
    f.write(f"Statistical significance: p < {stats['iou']['p_value']:.4f}\\n")
    f.write(f"Effect size: Cohen's d = {stats['iou']['cohens_d']:.3f}\\n")

print("\\n✓ Paper content saved to results/paper_content.txt")
print("\\n" + "="*70)
print("EXPERIMENT COMPLETE!")
print("="*70)
print("\\nAll results saved in the 'results/' directory")
"""
add_cell("code", paper_code)

# Write notebook
with open("shadow_detection_experiment.ipynb", "w") as f:
    json.dump(notebook, f, indent=1)

print("✓ Notebook created: shadow_detection_experiment.ipynb")
print(f"  Total cells: {len(notebook['cells'])}")
