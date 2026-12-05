"""Binary whole-object segmenter used for the yakancatch and chakincatch weights."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class KettleMask(nn.Module):
    def __init__(self, initial=None):
        super().__init__()
        backbone = resnet18(weights=None)
        if initial is not None:
            backbone.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.level1 = nn.Sequential(backbone.maxpool, backbone.layer1)
        self.level2 = backbone.layer2
        self.level3 = backbone.layer3
        self.level4 = backbone.layer4
        self.decode = nn.ModuleList([
            nn.Sequential(nn.Conv2d(a+b, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
            for a, b, c in [(512, 256, 96), (96, 128, 64), (64, 64, 48), (48, 64, 24)]
        ])
        self.head = nn.Conv2d(24, 1, 1)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, rgb):
        stem = self.stem((rgb.float() / 255 - self.mean) / self.std)
        a = self.level1(stem)
        b = self.level2(a)
        c = self.level3(b)
        y = self.level4(c)
        for skip, layer in zip((c, b, a, stem), self.decode, strict=True):
            up = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = layer(torch.cat([up, skip], dim=1))
        return F.interpolate(self.head(y), size=rgb.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
