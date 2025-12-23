import torch
import torch.nn as nn
import torch.nn.functional as F

class ChirimuutaOutsideColorFeatures(nn.Module):
    """
    Chirimuuta's "Outside Color" Relational Features
    
    Philosophy: Color is relational, contextual, task-specific, and "outside" objects
    
    Key features:
    1. Multi-scale relational comparisons (color exists in relationships)
    2. Contextual illumination relationships (shadows are relational)
    3. Relative chromatic ratios (lighting-invariant relationships)
    4. Cross-region comparisons (color is "outside" objects)
    5. Task-specific shadow features
    """
    def __init__(self, kernel_sizes=[3, 7, 15, 31]):
        super(ChirimuutaOutsideColorFeatures, self).__init__()
        self.kernel_sizes = kernel_sizes
        
        # Learnable weights for feature fusion (task-specific adaptation)
        num_features = 3 + len(kernel_sizes) * 6 + 2 + 1 + 1  # RGB + multi-scale + ratios + cross-region + shadow-specific
        self.feature_weights = nn.Parameter(torch.ones(num_features))
    
    def forward(self, rgb):
        """
        Input: rgb [B, 3, H, W] normalized to [0, 1]
        Output: relational_features [B, C, H, W] where C > 3
        
        Features capture "outside color" - relationships between regions
        """
        B, C, H, W = rgb.shape
        
        features_list = []
        
        # 1. Original RGB (baseline)
        features_list.append(rgb)  # [B, 3, H, W]
        
        # 2. MULTI-SCALE RELATIONAL COMPARISONS (Chirimuuta: color is relational)
        # Compare pixel to regions at multiple scales - color exists in these relationships
        for ksize in self.kernel_sizes:
            padding = ksize // 2
            
            # Local mean at this scale
            local_mean = F.avg_pool2d(rgb, ksize, stride=1, padding=padding)
            
            # RELATIONAL FEATURE 1: Pixel-to-region difference (outside color)
            # This captures how the pixel relates to its context
            pixel_to_region = rgb - local_mean  # [B, 3, H, W]
            
            # RELATIONAL FEATURE 2: Normalized ratio (lighting-invariant relationship)
            # Color ratios capture relational properties independent of absolute illumination
            epsilon = 1e-6
            pixel_to_region_ratio = rgb / (local_mean + epsilon)  # [B, 3, H, W]
            
            # Normalize relational features
            pixel_to_region = torch.tanh(pixel_to_region * 3.0)  # Bound to [-1, 1]
            pixel_to_region_ratio = torch.clamp(pixel_to_region_ratio, 0, 2.0) / 2.0  # Normalize to [0, 1]
            
            features_list.append(pixel_to_region)  # [B, 3, H, W]
            features_list.append(pixel_to_region_ratio)  # [B, 3, H, W]
        
        # 3. CONTEXTUAL CHROMATIC RELATIONSHIPS (Chirimuuta: color is context-dependent)
        # These ratios are lighting-invariant and capture relational color properties
        r, g, b = rgb[:, 0:1, :, :], rgb[:, 1:2, :, :], rgb[:, 2:3, :, :]
        epsilon = 1e-6
        
        # Log ratios (more stable, capture multiplicative relationships)
        rg_log_ratio = torch.log((r + epsilon) / (g + epsilon))  # [B, 1, H, W]
        bg_log_ratio = torch.log((b + epsilon) / (g + epsilon))  # [B, 1, H, W]
        
        # Normalize log ratios
        rg_log_ratio = torch.clamp((rg_log_ratio + 2.0) / 4.0, 0, 1)
        bg_log_ratio = torch.clamp((bg_log_ratio + 2.0) / 4.0, 0, 1)
        
        features_list.append(rg_log_ratio)  # [B, 1, H, W]
        features_list.append(bg_log_ratio)  # [B, 1, H, W]
        
        # 4. CROSS-REGION COMPARISONS (Chirimuuta: color is "outside" objects)
        # Compare distant regions - shadows create relationships between non-adjacent areas
        
        # Brightness for cross-region comparison
        brightness = (r + g + b) / 3.0  # [B, 1, H, W]
        
        # Compare to distant regions (captures shadow boundaries)
        large_kernel = 31
        large_padding = large_kernel // 2
        distant_mean = F.avg_pool2d(brightness, large_kernel, stride=1, padding=large_padding)
        
        # Cross-region illumination relationship
        cross_region_illumination = brightness / (distant_mean + epsilon)  # [B, 1, H, W]
        cross_region_illumination = torch.clamp(cross_region_illumination, 0, 2.0) / 2.0
        
        features_list.append(cross_region_illumination)  # [B, 1, H, W]
        
        # 5. TASK-SPECIFIC SHADOW FEATURES (Chirimuuta: color is task-specific)
        # Features designed specifically for shadow detection task
        
        # Shadow-specific: illumination gradient magnitude
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        
        # Sobel filters for edge detection
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                              dtype=torch.float32, device=rgb.device).view(1, 1, 3, 3)
        grad_x = F.conv2d(gray, sobel_x, padding=1)
        
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                              dtype=torch.float32, device=rgb.device).view(1, 1, 3, 3)
        grad_y = F.conv2d(gray, sobel_y, padding=1)
        
        # Gradient magnitude (shadow boundaries)
        grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)  # [B, 1, H, W]
        
        # Normalize gradient per-image (robust to different image scales)
        grad_mag_flat = grad_mag.view(B, -1)
        grad_mag_norm = grad_mag / (torch.quantile(grad_mag_flat, 0.95, dim=1, keepdim=True).unsqueeze(-1) + 1e-8)
        grad_mag = torch.clamp(grad_mag_norm, 0, 1)
        
        features_list.append(grad_mag)  # [B, 1, H, W]
        
        # Concatenate all features
        relational_features = torch.cat(features_list, dim=1)  # [B, C, H, W]
        
        # Apply learnable feature weights (task-specific adaptation)
        relational_features = relational_features * self.feature_weights.view(1, -1, 1, 1)
        
        return relational_features


