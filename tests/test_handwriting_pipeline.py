"""Unit tests for the handwriting adapter (unwarp, slicing, cache, frozen encoder)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from adapters.handwriting.detector import (
    load_detection_cache,
    save_detection_cache,
    slice_line_into_patches,
    sort_lines_reading_order,
    unwarp_line_polygon,
)
from adapters.handwriting.encoder import FrozenStyleEncoder
from adapters.handwriting.schemas import PageDetectionResult, TextLineBox


def test_unwarp_and_slice_long_and_short_lines() -> None:
    # Synthetic white paper image with a slightly tilted dark line
    img = np.full((300, 800, 3), 245, dtype=np.uint8)
    img[100:140, 50:700, :] = 30

    poly = [(50.0, 100.0), (700.0, 108.0), (700.0, 148.0), (50.0, 140.0)]
    strip = unwarp_line_polygon(img, poly, target_height=64)
    assert strip.shape[0] == 64
    assert strip.shape[1] > 400

    patches, crops = slice_line_into_patches(
        strip, page_id="p1", line_idx=0, window_width=256, stride=64
    )
    assert len(patches) >= 4
    assert len(patches) == len(crops)
    assert all(c.shape == (64, 256, 3) for c in crops)

    # Short line (< window_width) should right-pad cleanly without error
    short_strip = strip[:, :100, :]
    short_patches, short_crops = slice_line_into_patches(
        short_strip, page_id="p1", line_idx=1, window_width=256, stride=64
    )
    assert len(short_patches) == 1
    assert short_crops[0].shape == (64, 256, 3)
    assert short_patches[0].line_width == 100.0


def test_sort_lines_reading_order() -> None:
    p_row1_left = np.array([[10, 50], [120, 50], [120, 80], [10, 80]], dtype=np.float32)
    p_row1_right = np.array([[200, 54], [350, 54], [350, 84], [200, 84]], dtype=np.float32)
    p_row2 = np.array([[15, 130], [340, 130], [340, 160], [15, 160]], dtype=np.float32)

    sorted_polys = sort_lines_reading_order([p_row2, p_row1_right, p_row1_left])
    assert np.allclose(sorted_polys[0][:, 0].min(), 10.0)
    assert np.allclose(sorted_polys[1][:, 0].min(), 200.0)
    assert np.allclose(sorted_polys[2][:, 1].min(), 130.0)


def test_detection_cache_roundtrip(tmp_path: Path) -> None:
    det = PageDetectionResult(
        page_id="demo_p1",
        image_width=1000,
        image_height=1400,
        lines=[
            TextLineBox(
                page_id="demo_p1",
                line_idx=0,
                polygon=[(10.0, 20.0), (500.0, 22.0), (500.0, 62.0), (10.0, 60.0)],
                bbox=(10.0, 20.0, 500.0, 62.0),
            )
        ],
    )
    cache_file = tmp_path / "demo_p1_det.json"
    save_detection_cache(det, cache_file)
    loaded = load_detection_cache(cache_file)
    assert loaded.page_id == det.page_id
    assert len(loaded.lines) == 1
    assert loaded.lines[0].polygon == det.lines[0].polygon


def test_frozen_style_encoder_shape_and_norm() -> None:
    # Use pretrained=False in unit test to avoid network dependency during CI
    encoder = FrozenStyleEncoder(
        backbone="convnext_tiny", device="cpu", batch_size=2, pretrained=False
    )
    dummy_crops = [
        np.random.default_rng(i).integers(0, 255, size=(64, 256, 3), dtype=np.uint8)
        for i in range(3)
    ]
    embs = encoder.encode(dummy_crops)
    assert embs.shape == (3, 768)
    norms = np.linalg.norm(embs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
