import torch
import torch.nn as nn
import torchvision.models as models

class RGBShadowDetector(nn.Module):
    """
    RGB Absolute Model (Color Realism Baseline)
    
    Philosophy: Color is absolute property of pixels
    Input: Raw RGB values [B, 3, H, W]
    Architecture: U-Net with ResNet-18 encoder
    """
    def __init__(self):
        super(RGBShadowDetector, self).__init__()
        
        # Encoder: ResNet-18 (pretrained on ImageNet)
        try:
            # Newer PyTorch versions use weights parameter
            resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        except AttributeError:
            # Fallback for older versions
            resnet = models.resnet18(pretrained=True)
        
        # Extract encoder layers
        self.enc1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # 64 channels
        self.enc2 = resnet.layer1  # 64 channels
        self.enc3 = resnet.layer2  # 128 channels
        self.enc4 = resnet.layer3  # 256 channels
        self.enc5 = resnet.layer4  # 512 channels
        
        self.pool = resnet.maxpool
        
        # Decoder (U-Net style)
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
        # Encoder
        e1 = self.enc1(x)           # [B, 64, H/2, W/2]
        e1_pool = self.pool(e1)     # [B, 64, H/4, W/4]
        
        e2 = self.enc2(e1_pool)     # [B, 64, H/4, W/4]
        e3 = self.enc3(e2)          # [B, 128, H/8, W/8]
        e4 = self.enc4(e3)          # [B, 256, H/16, W/16]
        e5 = self.enc5(e4)          # [B, 512, H/32, W/32]
        
        # Decoder with skip connections
        d5 = self.up5(e5)           # [B, 256, H/16, W/16]
        d5 = torch.cat([d5, e4], dim=1)
        d5 = self.dec5(d5)
        
        d4 = self.up4(d5)           # [B, 128, H/8, W/8]
        d4 = torch.cat([d4, e3], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)           # [B, 64, H/4, W/4]
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)           # [B, 64, H/2, W/2]
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.dec2(d2)
        
        # Upsample to original size
        d2 = nn.functional.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False)
        
        # Final prediction
        out = self.final(d2)
        out = self.sigmoid(out)
        
        return out

