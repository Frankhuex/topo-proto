"""Disentangled handwriting style encoder (ConvNeXt-Tiny + GeM + Sub-Center ArcFace).

Uses the exact same ConvNeXt-Tiny backbone as Baseline 1 so thesis comparisons
between Baseline 1 (frozen ImageNet) and Step 4a (CASIA-HWDB fine-tuned) are
strictly controlled apples-to-apples ablations.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from adapters.handwriting.encoder import IMAGENET_MEAN, IMAGENET_STD
from utils.resource_guard import get_amp_dtype, release_gpu_memory


class GeM2d(nn.Module):
    """Generalized Mean Pooling focusing on salient stroke features over blank paper."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * float(p))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(self.p, min=1.0, max=6.0)
        x = x.clamp(min=self.eps).pow(p)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        return x.pow(1.0 / p).flatten(1)


class DisentangledStyleNet(nn.Module):
    """ConvNeXt-Tiny + GeM + 512-D L2-normalized handwriting style encoder."""

    def __init__(
        self,
        embedding_dim: int = 512,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = models.convnext_tiny(weights=weights)
        self.features = backbone.features  # outputs (B, 768, H/32, W/32)
        self.gem = GeM2d(p=3.0)
        self.head = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(p=dropout),
            nn.Linear(768, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
        self.embedding_dim = int(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.features(x)
        # Shift into non-negative range for stable GeM pooling
        pooled = self.gem(F.gelu(feat_map) + 0.2)
        emb = self.head(pooled)
        return F.normalize(emb.float(), p=2, dim=-1)


class SubCenterArcFaceHead(nn.Module):
    """Sub-Center ArcFace Loss (K sub-centers per writer to handle style drift)."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        sub_centers: int = 2,
        scale: float = 30.0,
        margin: float = 0.35,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.sub_centers = int(sub_centers)
        self.scale = float(scale)
        self.margin = float(margin)
        self.weight = nn.Parameter(
            torch.empty(num_classes * sub_centers, in_features)
        )
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w_norm = F.normalize(self.weight.float(), p=2, dim=-1)
        cosine_all = F.linear(embeddings.float(), w_norm)  # (B, C * K)
        cosine_all = cosine_all.view(-1, self.num_classes, self.sub_centers)
        cosine, _ = torch.max(cosine_all, dim=-1)  # (B, C)
        cosine = cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)

        sine = torch.sqrt((1.0 - cosine * cosine).clamp(min=1e-6))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        logits = logits * self.scale
        return F.cross_entropy(logits, labels)


class TrainedStyleEncoder:
    """Drop-in replacement for FrozenStyleEncoder using a trained checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        batch_size: int = 64,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = int(batch_size)
        self.amp_dtype = get_amp_dtype(self.device)

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        emb_dim = int(ckpt.get("embedding_dim", 512))
        self.model = DisentangledStyleNet(embedding_dim=emb_dim, pretrained=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.inference_mode()
    def encode(self, patch_images: list[np.ndarray]) -> np.ndarray:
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
            batch_np = np.stack(chunk, axis=0)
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
            all_feats.append(feats.float().cpu().numpy())

        return np.concatenate(all_feats, axis=0).astype(np.float32)

    def unload(self) -> None:
        self.model.to("cpu")
        release_gpu_memory()
