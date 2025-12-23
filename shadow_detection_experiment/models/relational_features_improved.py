import torch
import torch.nn as nn
import torch.nn.functional as F

class ImprovedRelationalColorFeatures(nn.Module):
    """
    IMPROVED Relational Color Features for Shadow Detection
    
    Key improvements:
    1. Better normalization preserving information
    2. Shadow-specific features (illumination ratios, edge strength)
    3. Multi-scale contrast
    4. Learned feature fusion
    """
    def __init__(self, kernel_size=7):
        super(ImprovedRelationalColorFeatures, self).__init__()
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        
        # Learnable feature fusion weights
        self.feature_weights = nn.Parameter(torch.ones(12))
    
    def forward(self, rgb):
        """
        Input: rgb [B, 3, H, W] normalized to [0, 1]
        Output: relational_features [B, 12, H, W]
        """
        B, C, H, W = rgb.shape
        
        # 1. Multi-scale Local Contrast (better shadow detection)
        local_mean_7 = F.avg_pool2d(rgb, 7, stride=1, padding=3)
        local_mean_15 = F.avg_pool2d(rgb, 15, stride=1, padding=7)
        
        # Fine-scale contrast (captures sharp shadow edges)
        fine_contrast = rgb - local_mean_7  # [B, 3, H, W]
        
        # Coarse-scale contrast (captures gradual illumination changes)
        coarse_contrast = local_mean_7 - local_mean_15  # [B, 3, H, W]
        
        # Normalize: use adaptive normalization (preserve relationships)
        fine_contrast = torch.tanh(fine_contrast * 3.0)  # Scale appropriately
        coarse_contrast = torch.tanh(coarse_contrast * 3.0)
        
        # Use fine contrast (more informative for shadows)
        local_contrast = fine_contrast
        
        # 2. Enhanced Illumination Gradients
        gray = 0.299 * rgb[:, 0:1, :, :] + 0.587 * rgb[:, 1:2, :, :] + 0.114 * rgb[:, 2:3, :, :]
        
        # Sobel filters
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                              dtype=torch.float32, device=rgb.device).view(1, 1, 3, 3)
        grad_x = F.conv2d(gray, sobel_x, padding=1)
        
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                              dtype=torch.float32, device=rgb.device).view(1, 1, 3, 3)
        grad_y = F.conv2d(gray, sobel_y, padding=1)
        
        # Gradient magnitude (normalize per-image to preserve relative strength)
        grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)  # [B, 1, H, W]
        # Normalize by 95th percentile (robust to outliers)
        grad_mag_flat = grad_mag.view(B, -1)
        grad_mag_norm = grad_mag / (torch.quantile(grad_mag_flat, 0.95, dim=1, keepdim=True).unsqueeze(-1) + 1e-8)
        grad_mag = torch.clamp(grad_mag_norm, 0, 1)
        
        # 3. Improved Chromatic Ratios (better normalization)
        epsilon = 1e-6
        r, g, b = rgb[:, 0:1, :, :], rgb[:, 1:2, :, :], rgb[:, 2:3, :, :]
        
        # Use log ratios (more stable, lighting-invariant)
        rg_ratio = torch.log((r + epsilon) / (g + epsilon))  # [B, 1, H, W]
        bg_ratio = torch.log((b + epsilon) / (g + epsilon))  # [B, 1, H, W]
        
        # Normalize log ratios to [0, 1] range
        rg_ratio = torch.clamp((rg_ratio + 2.0) / 4.0, 0, 1)  # Assume log ratios in [-2, 2]
        bg_ratio = torch.clamp((bg_ratio + 2.0) / 4.0, 0, 1)
        
        # 4. Illumination Ratio (shadow-specific feature)
        # In shadows, overall brightness decreases but color ratios stay similar
        brightness = (r + g + b) / 3.0  # [B, 1, H, W]
        local_brightness = F.avg_pool2d(brightness, self.kernel_size, stride=1, padding=self.padding)
        illumination_ratio = brightness / (local_brightness + epsilon)  # [B, 1, H, W]
        illumination_ratio = torch.clamp(illumination_ratio, 0, 2.0) / 2.0  # Normalize to [0, 1]
        
        # 5. Local Standard Deviation (texture - normalized better)
        local_std = self._local_std(rgb)  # [B, 3, H, W]
        # Normalize per-channel using robust statistics
        local_std_norm = []
        for c in range(3):
            std_c = local_std[:, c:c+1, :, :]
            std_flat = std_c.view(B, -1)
            std_norm = std_c / (torch.quantile(std_flat, 0.95, dim=1, keepdim=True).unsqueeze(-1) + 1e-8)
            local_std_norm.append(torch.clamp(std_norm, 0, 1))
        local_std = torch.cat(local_std_norm, dim=1)
        
        # Concatenate all relational features
        relational_features = torch.cat([
            rgb,                  # Original RGB [B, 3, H, W]
            local_contrast,       # Local contrast [B, 3, H, W]
            grad_mag,             # Gradient magnitude [B, 1, H, W]
            rg_ratio,             # R/G log ratio [B, 1, H, W]
            bg_ratio,             # B/G log ratio [B, 1, H, W]
            illumination_ratio,   # Illumination ratio [B, 1, H, W] - NEW!
            local_std,            # Local std [B, 3, H, W]
        ], dim=1)  # Total: [B, 13, H, W] (3+3+1+1+1+1+3=13)
        
        # Apply learnable feature weights (soft attention)
        relational_features = relational_features * self.feature_weights.view(1, -1, 1, 1)
        
        return relational_features
    
    def _local_std(self, x):
        """Compute local standard deviation"""
        local_mean = F.avg_pool2d(x, self.kernel_size, stride=1, padding=self.padding)
        local_mean_sq = F.avg_pool2d(x**2, self.kernel_size, stride=1, padding=self.padding)
        local_var = local_mean_sq - local_mean**2
        local_std = torch.sqrt(torch.clamp(local_var, min=0) + 1e-8)
        return local_std
