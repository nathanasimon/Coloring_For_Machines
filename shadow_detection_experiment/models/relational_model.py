import torch
import torch.nn as nn
import torchvision.models as models
from models.relational_features import RelationalColorFeatures

class RelationalShadowDetector(nn.Module):
    """
    Relational Color Model (Chirimuuta-inspired)
    
    Philosophy: Color is relational, context-dependent, task-specific
    Input: Relational features [B, 12, H, W]
    Architecture: Same U-Net as RGB model (fair comparison)
    """
    def __init__(self):
        super(RelationalShadowDetector, self).__init__()
        
        # Feature extraction
        self.feature_extractor = RelationalColorFeatures(kernel_size=7)
        
        # Encoder: ResNet-18 (pretrained on ImageNet)
        # CRITICAL: Make identical to RGB model - only change is input channels (3→12)
        try:
            # Newer PyTorch versions use weights parameter
            resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        except AttributeError:
            # Fallback for older versions
            resnet = models.resnet18(pretrained=True)
        
        # Modify ONLY the first conv layer: 12 channels instead of 3
        # CRITICAL: Initialize properly using pretrained weights!
        # Original: resnet.conv1 is Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        new_conv1 = nn.Conv2d(12, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Initialize new conv layer intelligently:
        # - First 3 channels: copy pretrained RGB weights (most important!)
        # - Next 3 channels (local contrast): use RGB weights (similar to RGB)
        # - Next 1 channel (gradient): average of RGB weights
        # - Next 2 channels (ratios): small random initialization
        # - Last 3 channels (local std): average of RGB weights
        with torch.no_grad():
            pretrained_weight = resnet.conv1.weight  # [64, 3, 7, 7]
            
            # First 3 channels: RGB (copy pretrained)
            new_conv1.weight[:, :3, :, :] = pretrained_weight
            
            # Next 3 channels: Local contrast (use RGB weights - similar structure)
            new_conv1.weight[:, 3:6, :, :] = pretrained_weight
            
            # Next 1 channel: Gradient magnitude (average of RGB)
            new_conv1.weight[:, 6:7, :, :] = pretrained_weight.mean(dim=1, keepdim=True)
            
            # Next 2 channels: Chromatic ratios (small random, scaled down)
            nn.init.kaiming_normal_(new_conv1.weight[:, 7:9, :, :], mode='fan_out', nonlinearity='relu')
            new_conv1.weight[:, 7:9, :, :] *= 0.1  # Scale down
            
            # Last 3 channels: Local std (average of RGB)
            new_conv1.weight[:, 9:12, :, :] = pretrained_weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
        
        self.enc1 = nn.Sequential(
            new_conv1,  # Properly initialized!
            resnet.bn1,  # Same BatchNorm
            resnet.relu  # Same ReLU
        )
        
        self.enc2 = resnet.layer1  # 64 channels
        self.enc3 = resnet.layer2  # 128 channels
        self.enc4 = resnet.layer3  # 256 channels
        self.enc5 = resnet.layer4  # 512 channels
        
        self.pool = resnet.maxpool
        
        # Decoder (same as RGB model)
        self.up5 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec5 = self._make_decoder_block(512, 256)
        
        self.up4 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec4 = self._make_decoder_block(256, 128)
        
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = self._make_decoder_block(128, 64)
        
        self.up2 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec2 = self._make_decoder_block(128, 64)
        
        # Final output layer
        self.final = nn.Conv2d(64, 1, 1)
        self.sigmoid = nn.Sigmoid()
    
    def _make_decoder_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Extract relational features
        rel_features = self.feature_extractor(x)  # [B, 12, H, W]
        
        # Encoder (identical to RGB model, just different input)
        e1 = self.enc1(rel_features)    # [B, 64, H/2, W/2] - same as RGB model
        e1_pool = self.pool(e1)         # [B, 64, H/4, W/4]
        
        e2 = self.enc2(e1_pool)         # [B, 64, H/4, W/4]
        e3 = self.enc3(e2)              # [B, 128, H/8, W/8]
        e4 = self.enc4(e3)              # [B, 256, H/16, W/16]
        e5 = self.enc5(e4)              # [B, 512, H/32, W/32]
        
        # Decoder with skip connections
        d5 = self.up5(e5)
        d5 = torch.cat([d5, e4], dim=1)
        d5 = self.dec5(d5)
        
        d4 = self.up4(d5)
        d4 = torch.cat([d4, e3], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.dec2(d2)
        
        # Upsample to original size
        d2 = nn.functional.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False)
        
        # Final prediction
        out = self.final(d2)
        out = self.sigmoid(out)
        
        return out

