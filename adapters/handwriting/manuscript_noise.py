"""Controlled manuscript defects for held-out probes and optional training."""

import cv2
import numpy as np

DEFECTS = ("strike", "bleed", "neighbor", "dropout", "warp", "print")


def perturb(
    rgb: np.ndarray,
    kind: str,
    rng: np.random.Generator,
    donor: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a single defect. Ink donors must be grayscale crops from a different writer."""
    h, w = rgb.shape[:2]
    if kind not in DEFECTS or rgb.shape != (h, w, 3) or min(h, w) < 32:
        raise ValueError("Invalid defect or RGB patch")
    if kind in ("bleed", "neighbor"):
        if donor is None or donor.shape != (h, w):
            raise ValueError("Expected an aligned grayscale donor")
        if kind == "bleed":
            mask = cv2.GaussianBlur(255 - donor[:, ::-1], (5, 5), 0)
            alpha = mask.astype(np.float32) * rng.uniform(0.10, 0.32) / 255
        else:
            depth = int(rng.integers(h // 8, h // 4 + 1))
            mask = np.zeros_like(donor)
            if rng.random() < 0.5:
                mask[:depth] = 255 - donor[-depth:]
            else:
                mask[-depth:] = 255 - donor[:depth]
            alpha = mask.astype(np.float32) * rng.uniform(0.5, 0.95) / 255
        return (rgb * (1 - alpha[..., None])).astype(np.uint8)
    if kind == "warp":
        yy, xx = np.indices((h, w), dtype=np.float32)
        yy += rng.uniform(1, 3) * np.sin(
            xx * rng.uniform(0.01, 0.04) + rng.uniform(0, 6)
        )
        return cv2.remap(rgb, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = rgb.copy()
    if kind == "strike":
        # Keep part of the original evidence on either side of the deletion.
        x = int(rng.integers(w // 10, w // 2))
        end = x + int(rng.integers(w // 6, w // 2))
        y = int(rng.integers(h // 3, 2 * h // 3))
        for _ in range(int(rng.integers(1, 4))):
            cv2.line(
                out,
                (x, y + int(rng.integers(-5, 6))),
                (end, y + int(rng.integers(-6, 7))),
                (38, 38, 38),
                int(rng.integers(1, 3)),
                cv2.LINE_AA,
            )
    elif kind == "dropout":
        dark = np.argwhere(rgb.mean(axis=2) < 150)
        if len(dark):
            paper = np.percentile(rgb, 90, axis=(0, 1))
            for y, x in dark[rng.integers(len(dark), size=8)]:
                out[y : y + 3, x : x + 5] = paper
    elif kind == "print":
        text = str(rng.integers(1, 999))
        layer = np.full_like(rgb, 255)
        cv2.putText(
            layer,
            text,
            (int(rng.choice([1, max(1, w - 35)])), int(rng.choice([15, h - 3]))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (110, 110, 110),
            1,
            cv2.LINE_AA,
        )
        out = np.minimum(layer, rgb)
    return out
