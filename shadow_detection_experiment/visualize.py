import torch
import matplotlib.pyplot as plt
import numpy as np
from dataset import get_dataloaders
from models.rgb_model import RGBShadowDetector
from models.relational_model import RelationalShadowDetector
import os

def visualize_predictions(rgb_model, rel_model, dataloader, device, num_samples=6):
    """
    Visualize predictions from both models
    """
    rgb_model.eval()
    rel_model.eval()
    
    # Get samples
    images, masks = next(iter(dataloader))
    images, masks = images[:num_samples].to(device), masks[:num_samples].to(device)
    
    with torch.no_grad():
        rgb_preds = rgb_model(images)
        rel_preds = rel_model(images)
    
    # Move to CPU for plotting
    images = images.cpu()
    masks = masks.cpu()
    rgb_preds = rgb_preds.cpu()
    rel_preds = rel_preds.cpu()
    
    # Create figure
    fig, axes = plt.subplots(num_samples, 5, figsize=(20, 4*num_samples))
    
    for i in range(num_samples):
        # Original image
        axes[i, 0].imshow(images[i].permute(1, 2, 0))
        axes[i, 0].set_title('Input Image')
        axes[i, 0].axis('off')
        
        # Ground truth
        axes[i, 1].imshow(masks[i, 0], cmap='gray')
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        
        # RGB prediction
        axes[i, 2].imshow(rgb_preds[i, 0], cmap='gray')
        axes[i, 2].set_title('RGB Model')
        axes[i, 2].axis('off')
        
        # Relational prediction
        axes[i, 3].imshow(rel_preds[i, 0], cmap='gray')
        axes[i, 3].set_title('Relational Model')
        axes[i, 3].axis('off')
        
        # Difference map
        diff = torch.abs(rel_preds[i, 0] - rgb_preds[i, 0])
        axes[i, 4].imshow(diff, cmap='hot')
        axes[i, 4].set_title('Difference (Rel - RGB)')
        axes[i, 4].axis('off')
    
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/predictions_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("Visualization saved to results/predictions_comparison.png")

def plot_training_curves(rgb_history, rel_history):
    """Plot training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss curves
    axes[0].plot(rgb_history['train_loss'], label='RGB Train', color='blue', linestyle='--')
    axes[0].plot(rgb_history['val_loss'], label='RGB Val', color='blue')
    axes[0].plot(rel_history['train_loss'], label='Relational Train', color='red', linestyle='--')
    axes[0].plot(rel_history['val_loss'], label='Relational Val', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # IoU curves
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
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("Training curves saved to results/training_curves.png")

def main():
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    # Load models
    rgb_model = RGBShadowDetector().to(device)
    rgb_model.load_state_dict(torch.load('models/rgb_best.pth', map_location=device))
    
    rel_model = RelationalShadowDetector().to(device)
    rel_model.load_state_dict(torch.load('models/relational_best.pth', map_location=device))
    
    # Get dataloader
    _, _, test_loader = get_dataloaders('data/SBU/SBUgray', batch_size=8)
    
    # Visualize predictions
    visualize_predictions(rgb_model, rel_model, test_loader, device)
    
    # Load and plot training curves
    rgb_history = np.load('results/rgb_history.npy', allow_pickle=True).item()
    rel_history = np.load('results/relational_history.npy', allow_pickle=True).item()
    plot_training_curves(rgb_history, rel_history)

if __name__ == "__main__":
    main()

