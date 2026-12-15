"""Unit tests for Step 4a handwriting style augmentations, DGRL parser, and ArcFace model."""

from __future__ import annotations

import numpy as np
import torch

from adapters.handwriting.augmentations import HandwritingStyleAugment
from adapters.handwriting.dgrl_parser import parse_writer_id
from adapters.handwriting.style_model import DisentangledStyleNet, SubCenterArcFaceHead


def test_parse_writer_id() -> None:
    assert parse_writer_id("HWDB2.0Train/001-P16.dgrl") == "001"
    assert parse_writer_id("1245-P02.dgrl") == "1245"


def test_handwriting_style_augment_output_shape_and_dtype() -> None:
    gray = np.full((64, 256), 250, dtype=np.uint8)
    gray[18:46, 30:220] = 25
    aug = HandwritingStyleAugment(p_ruled=1.0, p_ink=1.0)
    out = aug(gray, rng=np.random.default_rng(123))
    assert out.shape == (64, 256, 3)
    assert out.dtype == np.uint8


def test_disentangled_style_net_and_arcface_forward() -> None:
    net = DisentangledStyleNet(embedding_dim=512, pretrained=False)
    head = SubCenterArcFaceHead(in_features=512, num_classes=10, sub_centers=2)

    x = torch.randn(4, 3, 64, 256)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    embs = net(x)
    assert embs.shape == (4, 512)
    norms = torch.linalg.norm(embs, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    loss = head(embs, labels)
    assert torch.isfinite(loss)
    loss.backward()
