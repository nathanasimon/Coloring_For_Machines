"""
This is the code for a Colab cell to fix the dataset import issue.
Copy and paste this entire code block into a new cell in Colab.
"""

dataset_cell_code = '''# Save dataset.py as a file so it can be imported
with open("dataset.py", "w") as f:
    f.write("""import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class ShadowDataset(Dataset):
    \"\"\"
    Shadow detection dataset
    Returns: image (RGB), mask (binary shadow mask)
    \"\"\"
    def __init__(self, image_dir, mask_dir, transform=None, size=(256, 256)):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.size = size
        
        # Get all image files
        self.images = sorted([f for f in os.listdir(image_dir) 
                            if f.endswith(('.jpg', '.png', '.jpeg'))])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Load image
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        # Load mask (assuming same name with different extension)
        mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        if not mask_name.endswith('.png'):
            mask_name = mask_name + '.png'
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        # Try alternative mask names if original doesn't exist
        if not os.path.exists(mask_path):
            mask_name = img_name
            mask_path = os.path.join(self.mask_dir, mask_name)
        
        mask = Image.open(mask_path).convert('L')
        
        # Resize
        image = image.resize(self.size)
        mask = mask.resize(self.size, Image.NEAREST)
        
        # Convert to tensors
        image = transforms.ToTensor()(image)  # [3, H, W]
        mask = transforms.ToTensor()(mask)    # [1, H, W]
        
        # Binarize mask
        mask = (mask > 0.5).float()
        
        return image, mask

def get_dataloaders(data_dir, batch_size=8, train_split=0.7, val_split=0.15):
    \"\"\"
    Create train/val/test dataloaders
    \"\"\"
    image_dir = os.path.join(data_dir, 'ShadowImages')
    mask_dir = os.path.join(data_dir, 'ShadowMasks')
    
    # Create full dataset
    full_dataset = ShadowDataset(image_dir, mask_dir)
    
    # Split dataset
    total_size = len(full_dataset)
    train_size = int(train_split * total_size)
    val_size = int(val_split * total_size)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                            shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                          shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=2)
    
    return train_loader, val_loader, test_loader
""")

# Now import it to verify it works
from dataset import ShadowDataset, get_dataloaders
print("✓ Dataset classes defined and imported!")'''

print("="*70)
print("COPY THIS CODE INTO A NEW CELL IN COLAB:")
print("="*70)
print()
print(dataset_cell_code)
print()
print("="*70)

