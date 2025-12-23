import torch
import torch.nn as nn
import torchvision.models as models
from models.relational_features_improved import ImprovedRelationalColorFeatures

class ImprovedRelationalShadowDetector(nn.Module):
    """
    IMPROVED Relational Color Model for Shadow Detection
    
    Key improvements:
    1. Better feature extraction with shadow-specific features
    2. Deeper adaptation layer for better feature fusion
    3. Improved initialization using pretrained weights
    4. Attention mechanism for feature selection
    """
    def __init__(self):
        super(ImprovedRelationalShadowDetector, self).__init__()
        
        # Improved feature extraction (13 channels now)
        self.feature_extractor = ImprovedRelationalColorFeatures(kernel_size=7)
        
        # Deeper adaptation layer: 13 channels -> 64 channels
        # This helps fuse relational features better
        self.adapt = nn.Sequential(
            nn.Conv2d(13, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Encoder: ResNet-18 (pretrained)
        try:
            resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        except AttributeError:
            resnet = models.resnet18(pretrained=True)
        
        # First encoder layer (now receives 64 channels from adaptation)
        self.enc1 = nn.Sequential(
            nn.Conv2d(64, 64, 7, stride=2, padding=3, bias=False),
            resnet.bn1,
            resnet.relu
        )
        
        # Initialize enc1 with pretrained weights (copy from resnet.conv1)
        with torch.no_grad():
            self.enc1[0].weight.copy_(resnet.conv1.weight)
        
        self.enc2 = resnet.layer1  # 64 channels
        self.enc3 = resnet.layer2  # 128 channels
        self.enc4 = resnet.layer3  # 256 channels
        self.enc5 = resnet.layer4  # 512 channels
        
        self.pool = resnet.maxpool
        
        # Decoder with attention gates (improved skip connections)
        self.up5 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.att5 = AttentionGate(256, 256)
        self.dec5 = self._make_decoder_block(512, 256)
        
        self.up4 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.att4 = AttentionGate(128, 128)
        self.dec4 = self._make_decoder_block(256, 128)
        
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.att3 = AttentionGate(64, 64)
        self.dec3 = self._make_decoder_block(128, 64)
        
        self.up2 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.att2 = AttentionGate(64, 64)
        self.dec2 = self._make_decoder_block(128, 64)
        
        # Final output layer with dropout for regularization
        self.final = nn.Sequential(
            nn.Dropout2d(0.1),
            nn.Conv2d(64, 1, 1)
        )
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
        # Extract improved relational features
        rel_features = self.feature_extractor(x)  # [B, 13, H, W]
        
        # Adapt features
        adapted = self.adapt(rel_features)  # [B, 64, H, W]
        
        # Encoder
        e1 = self.enc1(adapted)         # [B, 64, H/2, W/2]
        e1_pool = self.pool(e1)         # [B, 64, H/4, W/4]
        
        e2 = self.enc2(e1_pool)         # [B, 64, H/4, W/4]
        e3 = self.enc3(e2)              # [B, 128, H/8, W/8]
        e4 = self.enc4(e3)              # [B, 256, H/16, W/16]
        e5 = self.enc5(e4)              # [B, 512, H/32, W/32]
        
        # Decoder with attention gates
        d5 = self.up5(e5)                # [B, 256, H/16, W/16]
        e4_att = self.att5(d5, e4)       # Apply attention
        d5 = torch.cat([d5, e4_att], dim=1)
        d5 = self.dec5(d5)
        
        d4 = self.up4(d5)                # [B, 128, H/8, W/8]
        e3_att = self.att4(d4, e3)       # Apply attention
        d4 = torch.cat([d4, e3_att], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)                # [B, 64, H/4, W/4]
        e2_att = self.att3(d3, e2)       # Apply attention
        d3 = torch.cat([d3, e2_att], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)                # [B, 64, H/2, W/2]
        e1_att = self.att2(d2, e1)       # Apply attention
        d2 = torch.cat([d2, e1_att], dim=1)
        d2 = self.dec2(d2)
        
        # Upsample to original size
        d2 = nn.functional.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False)
        
        # Final prediction
        out = self.final(d2)
        out = self.sigmoid(out)
        
        return out


class AttentionGate(nn.Module):
    """
    Attention gate for better skip connections
    Helps focus on shadow-relevant features
    """
    def __init__(self, F_g, F_l):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_l, 1, bias=True),
            nn.BatchNorm2d(F_l)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_l, 1, bias=True),
            nn.BatchNorm2d(F_l)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_l, 1, 1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        # g: decoder feature map
        # x: encoder feature map (skip connection)
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi  # Apply attention weights


