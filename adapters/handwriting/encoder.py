"""Frozen pretrained vision style encoder for Baseline 1 (training-free).

Uses torchvision backbones (ConvNeXt-Tiny or ResNet-50) with automatic
bf16/fp16 mixed precision via utils.resource_guard.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from utils.resource_guard import get_amp_dtype, release_gpu_memory

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FrozenStyleEncoder:
    """Extracts L2-normalized visual style embeddings from (H, W, 3) patches."""

    def __init__(
        self,
        backbone: Literal["convnext_tiny", "resnet50"] = "convnext_tiny",
        device: str | torch.device | None = None,
        batch_size: int = 64,
        pretrained: bool = True,
    ) -> None:
        self.backbone_name = backbone
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = int(batch_size)
        self.amp_dtype = get_amp_dtype(self.device)

        self.model = self._build_backbone(backbone, pretrained=pretrained)
        self.model.eval().to(self.device)
        for param in self.model.parameters():
            param.requires_grad_(False)

        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    @staticmethod
    def _build_backbone(
        backbone: Literal["convnext_tiny", "resnet50"],
        pretrained: bool,
    ) -> nn.Module:
        if backbone == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            net = models.convnext_tiny(weights=weights)
            net.classifier = nn.Sequential(net.classifier[0], net.classifier[1])
            return net
        if backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            net.fc = nn.Identity()
            return net
        raise ValueError(f"Unsupported backbone: {backbone}")

    @torch.inference_mode()
    def encode(self, patch_images: list[np.ndarray]) -> np.ndarray:
        """Encode a list of uint8 RGB patches (H, W, 3) into L2-normalized (N, D)."""
        if not patch_images:
            return np.zeros((0, 0), dtype=np.float32)

        all_feats: list[np.ndarray] = []
        mean = self._mean.to(self.device)
        std = self._std.to(self.device)

        use_amp = self.device.type == "cuda" and self.amp_dtype in (
            torch.bfloat16,
            torch.float16,
        )

        for start in range(0, len(patch_images), self.batch_size):
            chunk = patch_images[start : start + self.batch_size]
            batch_np = np.stack(chunk, axis=0)  # (B, H, W, 3)
            tensor = (
                torch.from_numpy(batch_np)
                .permute(0, 3, 1, 2)
                .to(device=self.device, dtype=torch.float32)
                / 255.0
            )
            tensor = (tensor - mean) / std

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                    feats = self.model(tensor)
            else:
                feats = self.model(tensor)

            feats = F.normalize(feats.float(), p=2, dim=-1)
            all_feats.append(feats.cpu().numpy())

        return np.concatenate(all_feats, axis=0).astype(np.float32)

    def unload(self) -> None:
        """Move model off GPU and reclaim VRAM (shared-server politeness)."""
        self.model.to("cpu")
        release_gpu_memory()
