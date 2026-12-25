"""Domain-specific synthetic augmentations for handwriting style disentanglement.

Specifically engineered to close the domain gap between clean CASIA-HWDB scans
and real high-school relay-novel notebooks (ruled/dotted lines, pencil vs. gel
pen ink intensity, bleed-through, uneven lighting, stroke width jitter, and
low-resolution scans).
"""

from __future__ import annotations

import cv2
import numpy as np


class HandwritingStyleAugment:
    """Applies randomized paper, ink, line, and resolution perturbations.

    Expects a grayscale or RGB uint8 line patch of shape (H, W) or (H, W, 3)
    and returns a uint8 RGB patch of shape (H, W, 3).
    """

    def __init__(self, p_ruled: float = 0.65, p_ink: float = 0.85) -> None:
        self.p_ruled = float(p_ruled)
        self.p_ink = float(p_ink)

    def __call__(self, image: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()

        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()

        h, w = gray.shape[:2]

        # 1. Gentle geometric jitter (rotation +/- 2.5 deg & slight scale)
        if rng.random() < 0.5:
            angle = float(rng.uniform(-2.5, 2.5))
            scale = float(rng.uniform(0.94, 1.06))
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            gray = cv2.warpAffine(
                gray,
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255,
            )

        # 2. Morphological stroke-width perturbation (fine ballpoint vs. thick gel pen)
        if rng.random() < 0.35:
            ksize = int(rng.choice([2, 3]))
            kernel = np.ones((ksize, ksize), dtype=np.uint8)
            if rng.random() < 0.5:
                gray = cv2.erode(gray, kernel, iterations=1)  # thicker dark strokes
            else:
                gray = cv2.dilate(gray, kernel, iterations=1)  # thinner dark strokes

        # Normalize foreground ink mask (0 = paper, 1 = ink)
        ink_alpha = np.clip((255.0 - gray.astype(np.float32)) / 255.0, 0.0, 1.0)

        # 3. Random ink darkness (faint pencil ~0.35 to deep black gel pen ~0.98)
        #    and paper brightness/tint so encoder ignores ink contrast!
        if rng.random() < self.p_ink:
            ink_strength = float(rng.uniform(0.32, 1.0))
            paper_level = float(rng.uniform(212.0, 255.0))
            gamma = float(rng.uniform(0.75, 1.35))
            ink_alpha = np.power(ink_alpha, gamma) * ink_strength
        else:
            paper_level = 250.0

        # Build tinted paper canvas (subtle warm/cool paper hue)
        tint = rng.uniform(-10.0, 10.0, size=(3,)).astype(np.float32)
        paper_rgb = np.clip(paper_level + tint, 195.0, 255.0)
        ink_rgb = np.clip(rng.uniform(10.0, 55.0, size=(3,)).astype(np.float32), 5.0, 80.0)

        # Optional blue/gray ink hue shift (20% blue gel pen)
        if rng.random() < 0.20:
            ink_rgb = np.array(
                [rng.uniform(15, 45), rng.uniform(35, 85), rng.uniform(110, 175)],
                dtype=np.float32,
            )

        canvas = (
            paper_rgb[None, None, :] * (1.0 - ink_alpha[:, :, None])
            + ink_rgb[None, None, :] * ink_alpha[:, :, None]
        )

        # 4. Synthetic notebook ruled lines or dotted lines (like vx1_p1 / shengwu!)
        if rng.random() < self.p_ruled:
            line_color = float(rng.uniform(125.0, 215.0))
            y_bot = int(rng.integers(int(h * 0.72), max(int(h * 0.72) + 1, h - 2)))
            y_top = int(rng.integers(1, max(2, int(h * 0.22))))
            is_dotted = rng.random() < 0.45
            for y_pos in (y_bot, y_top) if rng.random() < 0.55 else (y_bot,):
                if is_dotted:
                    step = int(rng.integers(4, 9))
                    for x in range(0, w, step):
                        canvas[y_pos : min(h, y_pos + 1), x : min(w, x + 2), :] = np.minimum(
                            canvas[y_pos : min(h, y_pos + 1), x : min(w, x + 2), :],
                            line_color,
                        )
                else:
                    thick = int(rng.choice([1, 1, 2]))
                    canvas[y_pos : min(h, y_pos + thick), :, :] = np.minimum(
                        canvas[y_pos : min(h, y_pos + thick), :, :],
                        line_color,
                    )

        # 5. Subtle bleed-through from back of page + uneven lighting gradient
        if rng.random() < 0.45:
            ghost = cv2.flip(ink_alpha, 1)
            ghost = cv2.GaussianBlur(ghost, (5, 5), 0)
            bleed_w = float(rng.uniform(0.04, 0.14))
            canvas = canvas * (1.0 - bleed_w * ghost[:, :, None]) + 160.0 * (
                bleed_w * ghost[:, :, None]
            )

        if rng.random() < 0.50:
            grad_x = np.linspace(
                float(rng.uniform(0.88, 1.05)),
                float(rng.uniform(0.88, 1.05)),
                w,
                dtype=np.float32,
            )
            canvas = canvas * grad_x[None, :, None]

        out = np.clip(canvas, 0.0, 255.0).astype(np.uint8)

        # 6. Random low-resolution scan simulation (matches shengwu_p36~p38!)
        if rng.random() < 0.40:
            low_h = int(rng.integers(28, 52))
            low_w = max(32, round(w * (low_h / float(h))))
            small = cv2.resize(out, (low_w, low_h), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

        # 7. Mild sensor noise
        if rng.random() < 0.35:
            noise = rng.normal(0.0, float(rng.uniform(2.0, 7.0)), size=out.shape)
            out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

        return out


def short_ink_patch(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Retain a contiguous stroke-bearing fragment at native scale on clean paper."""
    h, w = gray.shape
    bg = int(np.median(gray))
    ink = gray.astype(np.int16) < bg - 45
    cols = np.flatnonzero(ink.any(axis=0))
    if not len(cols):
        return gray
    width = min(w, int(rng.choice([64, 96, 128, 160, 192])))
    if cols[-1] - cols[0] + 1 <= width:
        return gray
    for _ in range(5):
        left = int(rng.integers(cols[0], cols[-1] - width + 2))
        if ink[:, left : left + width].sum() < h * width * 0.025:
            continue
        # The detector normally pads on the right. Vary placement on a minority.
        dst = 0 if rng.random() < 0.75 else int(rng.integers(w - width + 1))
        out = np.full_like(gray, bg)
        out[:, dst : dst + width] = gray[:, left : left + width]
        return out
    return gray
