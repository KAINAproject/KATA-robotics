"""Pretrained visual features shared across the wrist camera views."""

import torch
from torch import nn
from torch.nn import functional as F


MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
MODEL_REPO = f"timm/{MODEL_NAME}"
MODEL_REVISION = "4476dc0c66daca2ef4a40d2625b4a7063f02b685"
IMAGE_HW = (126, 224)
POOL_HW = (2, 4)


def dinov2_metadata():
    return {
        "name": "dinov2_vits14",
        "repo_id": MODEL_REPO,
        "revision": MODEL_REVISION,
        "image_size_hw": list(IMAGE_HW),
        "frozen": True,
    }


def uses_dinov2(metadata):
    if "image_encoder" not in metadata:
        return False  # Checkpoints created before the encoder was recorded use ResNet-18.
    if metadata["image_encoder"] != dinov2_metadata():
        raise ValueError("Unsupported wrist DP image encoder")
    return True


class DinoV2Encoder(nn.Module):
    def __init__(self, feature_dim, *, pretrained, signed_rgb=False):
        super().__init__()
        from timm import create_model

        pretrained_cfg = None
        if pretrained:
            from huggingface_hub import hf_hub_download

            weights = hf_hub_download(MODEL_REPO, "model.safetensors", revision=MODEL_REVISION)
            pretrained_cfg = {"file": weights}
        self.backbone = create_model(
            MODEL_NAME, pretrained=pretrained, pretrained_cfg_overlay=pretrained_cfg,
            img_size=IMAGE_HW, num_classes=0,
        ).requires_grad_(False).eval()
        self.feature_dim = feature_dim
        embedding_dim = self.backbone.num_features
        self.projection = nn.Linear(embedding_dim * (1 + POOL_HW[0] * POOL_HW[1]), feature_dim)

        mean = torch.tensor(self.backbone.pretrained_cfg["mean"]).view(1, 3, 1, 1)
        std = torch.tensor(self.backbone.pretrained_cfg["std"]).view(1, 3, 1, 1)
        # The Stanford policy's upstream normalizer maps RGB from [0, 1] to [-1, 1].
        if signed_rgb:
            mean = 2 * mean - 1
            std = 2 * std
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            images = F.interpolate(images, size=IMAGE_HW, mode="bilinear", align_corners=False, antialias=True)
            tokens = self.backbone.forward_features((images - self.mean) / self.std)
            # Keep both the global embedding and the location of coarse patch features.
            patches = tokens[:, 1:].transpose(1, 2).unflatten(-1, self.backbone.patch_embed.grid_size)
            spatial = F.adaptive_avg_pool2d(patches, POOL_HW).flatten(1)
            features = torch.cat((tokens[:, 0], spatial), dim=1)
        return self.projection(features)
