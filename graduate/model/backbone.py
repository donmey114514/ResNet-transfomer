import torch
import torch.nn as nn
import torchvision.models as models


class ResNetEncoder(nn.Module):
    def __init__(self, d_model: int = 512, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        base = models.resnet18(weights=weights)
        self.feature_extractor = nn.Sequential(*list(base.children())[:-2])
        self.proj = nn.Conv2d(512, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feature_extractor(x)  # [B, 512, H, W]
        feat = self.proj(feat)  # [B, d_model, H, W]
        b, c, h, w = feat.shape
        feat = feat.flatten(2).transpose(1, 2)  # [B, H*W, d_model]
        return feat
