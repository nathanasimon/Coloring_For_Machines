import torch
import torch.nn as nn
import torch.nn.functional as F

class RelationalColorFeatures(nn.Module):
    """
    Extract relational color features (Chirimuuta-inspired)
    
    Philosophy: Color is relational/contextual
    Features:
    1. Local contrast: pixel relative to local neighborhood
    2. Illumination gradients: spatial rate of change
    3. Chromatic ratios: R/G, B/G (lighting-invariant)
    """
    def __init__(self, kernel_size=7):
        super(RelationalColorFeatures, self).__init__()
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
    
    def forward(self, rgb):
        """
        Input: rgb [B, 3, H, W] normalized to [0, 1]
        Output: relational_features [B, 12, H, W] normalized to similar scale
        
        CRITICAL: All features normalized to [0, 1] range for fair comparison with RGB
        """
        B, C, H, W = rgb.shape
        
        # 1. Local Contrast (pixel - local mean)
        # Keep raw contrast - don't over-normalize (preserves information)
        local_mean = F.avg_pool2d(rgb, self.kernel_size, stride=1, padding=self.padding)
        local_contrast = rgb - local_mean  # [B, 3, H, W]
        # Normalize to [0, 1] by clipping and scaling (preserves relationships better than tanh)
        local_contrast = torch.clamp(local_contrast, -0.5, 0.5) + 0.5  # Shift to [0, 1]
        
        # 2. Illumination Gradients (Sobel filters)
        # Convert to grayscale first
        gray = 0.299 * rgb[:, 0:1, :, :] + 0.587 * rgb[:, 1:2, :, :] + 0.114 * rgb[:, 2:3, :, :]
        
        # Sobel X
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                              dtype=torch.float32, device=rgb.device).view(1, 1, 3, 3)
        grad_x = F.conv2d(gray, sobel_x, padding=1)
        
        # Sobel Y
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                              dtype=torch.float32, device=rgb.device).view(1, 1, 3, 3)
        grad_y = F.conv2d(gray, sobel_y, padding=1)
        
        # Gradient magnitude - normalize by max per batch (preserve scale)
        grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)  # [B, 1, H, W]
        grad_max = grad_mag.view(B, -1).max(dim=1)[0].view(B, 1, 1, 1) + 1e-8
        grad_mag = grad_mag / grad_max  # Normalize to [0, 1] - preserves relative magnitudes
        
        # 3. Chromatic Ratios (lighting-invariant)
        # CRITICAL FIX: Preserve relative relationships, don't compress with sigmoid!
        epsilon = 1e-8
        r, g, b = rgb[:, 0:1, :, :], rgb[:, 1:2, :, :], rgb[:, 2:3, :, :]
        
        rg_ratio = r / (g + epsilon)  # [B, 1, H, W]
        bg_ratio = b / (g + epsilon)  # [B, 1, H, W]
        
        # Normalize ratios to [0, 1] by clamping and linear scaling
        # This preserves relative differences (e.g., 1.5 vs 1.0 stays as 0.5 vs 0.33)
        # Clamp to reasonable range [0, 3] then normalize linearly
        rg_ratio = torch.clamp(rg_ratio, 0, 3.0) / 3.0  # [0, 1] preserving relationships
        bg_ratio = torch.clamp(bg_ratio, 0, 3.0) / 3.0   # [0, 1] preserving relationships
        
        # 4. Local standard deviation (texture information)
        # Keep raw std - clip and scale (preserves texture information)
        local_std = self._local_std(rgb)  # [B, 3, H, W]
        # Normalize by clipping (preserves relationships better than tanh)
        local_std = torch.clamp(local_std, 0, 0.3) / 0.3  # Normalize to [0, 1]
        
        # Concatenate all relational features
        # All features now in [0, 1] range for fair comparison
        relational_features = torch.cat([
            rgb,               # Original RGB [B, 3, H, W] - already [0, 1]
            local_contrast,    # Local contrast [B, 3, H, W] - normalized to [0, 1]
            grad_mag,          # Gradient magnitude [B, 1, H, W] - normalized to [0, 1]
            rg_ratio,          # R/G ratio [B, 1, H, W] - normalized to [0, 1]
            bg_ratio,          # B/G ratio [B, 1, H, W] - normalized to [0, 1]
            local_std,         # Local std [B, 3, H, W] - normalized to [0, 1]
        ], dim=1)  # Total: [B, 12, H, W] (3+3+1+1+1+3=12)
        
        return relational_features
    
    def _local_std(self, x):
        """Compute local standard deviation"""
        local_mean = F.avg_pool2d(x, self.kernel_size, stride=1, padding=self.padding)
        local_mean_sq = F.avg_pool2d(x**2, self.kernel_size, stride=1, padding=self.padding)
        local_var = local_mean_sq - local_mean**2
        local_std = torch.sqrt(torch.clamp(local_var, min=0) + 1e-8)
        return local_std

