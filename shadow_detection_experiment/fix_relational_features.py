# Quick fix cell for Colab - Improved relational features with proper normalization

improved_features_code = '''import torch
import torch.nn as nn
import torch.nn.functional as F

class RelationalColorFeatures(nn.Module):
    """Improved version with proper feature normalization"""
    def __init__(self, kernel_size=7):
        super(RelationalColorFeatures, self).__init__()
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
    
    def forward(self, rgb):
        B, C, H, W = rgb.shape
        
        # 1. Local Contrast - normalize with tanh
        local_mean = F.avg_pool2d(rgb, self.kernel_size, stride=1, padding=self.padding)
        local_contrast = rgb - local_mean
        local_contrast = torch.tanh(local_contrast * 5.0)  # Normalize to [-1, 1]
        
        # 2. Gradients - normalize by max
        gray = 0.299 * rgb[:, 0:1, :, :] + 0.587 * rgb[:, 1:2, :, :] + 0.114 * rgb[:, 2:3, :, :]
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=rgb.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=rgb.device).view(1, 1, 3, 3)
        grad_x = F.conv2d(gray, sobel_x, padding=1)
        grad_y = F.conv2d(gray, sobel_y, padding=1)
        grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
        grad_mag = grad_mag / (grad_mag.max() + 1e-8)  # Normalize
        
        # 3. Ratios - already normalized via sigmoid
        epsilon = 1e-8
        r, g, b = rgb[:, 0:1, :, :], rgb[:, 1:2, :, :], rgb[:, 2:3, :, :]
        rg_ratio = torch.sigmoid((r / (g + epsilon) - 1.0) * 2.0)
        bg_ratio = torch.sigmoid((b / (g + epsilon) - 1.0) * 2.0)
        
        # 4. Local std - normalize with tanh
        local_mean = F.avg_pool2d(rgb, self.kernel_size, stride=1, padding=self.padding)
        local_mean_sq = F.avg_pool2d(rgb**2, self.kernel_size, stride=1, padding=self.padding)
        local_var = local_mean_sq - local_mean**2
        local_std = torch.sqrt(torch.clamp(local_var, min=0) + 1e-8)
        local_std = torch.tanh(local_std * 10.0)  # Normalize
        
        return torch.cat([rgb, local_contrast, grad_mag, rg_ratio, bg_ratio, local_std], dim=1)
'''

# Write improved version
with open("models/relational_features.py", "w") as f:
    f.write(improved_features_code)

# Reload
import importlib
import sys
if 'models.relational_features' in sys.modules:
    del sys.modules['models.relational_features']
from models.relational_features import RelationalColorFeatures

print("✓ Updated relational features with proper normalization!")
print("  All features now normalized to similar scales")
print("  Re-train the relational model to see improvement")
