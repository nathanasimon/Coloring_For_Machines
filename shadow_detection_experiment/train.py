import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import os
from models.rgb_model import RGBShadowDetector
from models.relational_model import RelationalShadowDetector
from dataset import get_dataloaders

def compute_iou(pred, target, threshold=0.5):
    """Compute Intersection over Union"""
    pred = (pred > threshold).float()
    target = (target > threshold).float()
    
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) - intersection
    
    iou = (intersection + 1e-8) / (union + 1e-8)
    return iou.mean().item()

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_iou = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for images, masks in pbar:
        images, masks = images.to(device), masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_iou += compute_iou(outputs, masks)
        
        pbar.set_postfix({'loss': loss.item(), 'iou': compute_iou(outputs, masks)})
    
    return total_loss / len(dataloader), total_iou / len(dataloader)

def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    total_iou = 0
    
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc='Validation'):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            
            loss = criterion(outputs, masks)
            total_loss += loss.item()
            total_iou += compute_iou(outputs, masks)
    
    return total_loss / len(dataloader), total_iou / len(dataloader)

def train_model(model_type='rgb', num_epochs=20, batch_size=8, lr=1e-4):
    """
    Train shadow detection model
    
    Args:
        model_type: 'rgb' or 'relational'
    """
    # Use MPS (Metal) on Apple Silicon, CUDA on NVIDIA, or CPU otherwise
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print(f"Training {model_type.upper()} model on Apple Silicon GPU (Metal)")
    elif torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Training {model_type.upper()} model on NVIDIA GPU (CUDA)")
    else:
        device = torch.device('cpu')
        print(f"Training {model_type.upper()} model on CPU")
    
    # Create model
    if model_type == 'rgb':
        model = RGBShadowDetector().to(device)
    else:
        model = RelationalShadowDetector().to(device)
    
    # Get dataloaders
    train_loader, val_loader, test_loader = get_dataloaders(
        'data/SBU/SBUgray', batch_size=batch_size
    )
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3)
    
    # Training loop
    best_iou = 0
    history = {'train_loss': [], 'train_iou': [], 'val_loss': [], 'val_iou': []}
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_iou = validate(model, val_loader, criterion, device)
        
        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)
        
        print(f"Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")
        
        scheduler.step(val_iou)
        
        # Save best model
        if val_iou > best_iou:
            best_iou = val_iou
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), f'models/{model_type}_best.pth')
            print(f"Saved best model with IoU: {best_iou:.4f}")
    
    # Save history
    os.makedirs('results', exist_ok=True)
    np.save(f'results/{model_type}_history.npy', history)
    
    return model, history

if __name__ == "__main__":
    # Train RGB model
    print("=" * 50)
    print("Training RGB Absolute Model")
    print("=" * 50)
    rgb_model, rgb_history = train_model('rgb', num_epochs=20)
    
    # Train Relational model
    print("\n" + "=" * 50)
    print("Training Relational Color Model")
    print("=" * 50)
    rel_model, rel_history = train_model('relational', num_epochs=20)

