"""Visualization utilities for detection previews and mutually exclusive AuthorSpans."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from adapters.handwriting.detector import order_quad_clockwise
from adapters.handwriting.schemas import AuthorSpan, PageDetectionResult

# Distinct RGB colors for up to 12 discovered authors
AUTHOR_PALETTE_RGB: list[tuple[int, int, int]] = [
    (37, 99, 235),    # Blue
    (22, 163, 74),    # Green
    (147, 51, 234),   # Purple
    (234, 88, 12),    # Orange
    (220, 38, 38),    # Red
    (8, 145, 178),    # Cyan
    (219, 39, 119),   # Pink
    (101, 163, 13),   # Lime
    (79, 70, 229),    # Indigo
    (202, 138, 4),    # Amber
    (13, 148, 136),   # Teal
    (124, 58, 237),   # Violet
]


def _author_color_bgr(author_id: int) -> tuple[int, int, int]:
    r, g, b = AUTHOR_PALETTE_RGB[author_id % len(AUTHOR_PALETTE_RGB)]
    return (b, g, r)


def draw_detection_preview(
    image_rgb: np.ndarray,
    det_result: PageDetectionResult,
    out_path: str | Path,
) -> None:
    """Draw rotated text-line polygons and line indices (L0, L1, ...) for QA."""
    canvas = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    h, w = canvas.shape[:2]
    thickness = max(1, int(round(min(h, w) / 450.0)))
    font_scale = max(0.38, min(h, w) / 1400.0)

    for line in det_result.lines:
        quad = order_quad_clockwise(np.asarray(line.polygon, dtype=np.float32))
        pts = quad.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], isClosed=True, color=(235, 99, 37), thickness=thickness)

        tl_x, tl_y = int(quad[0, 0]), max(12, int(quad[0, 1]) - 3)
        cv2.putText(
            canvas,
            f"L{line.line_idx}",
            (tl_x, tl_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (20, 20, 200),
            max(1, thickness),
            cv2.LINE_AA,
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)


def _interpolate_span_quad(
    line_polygon: list[tuple[float, float]],
    x_start: float,
    x_end: float,
    line_width: float,
) -> np.ndarray:
    """Map a horizontal sub-line span [x_start, x_end] back onto the tilted line quad."""
    quad = order_quad_clockwise(np.asarray(line_polygon, dtype=np.float32))
    tl, tr, br, bl = quad[0], quad[1], quad[2], quad[3]
    t0 = float(np.clip(x_start / max(line_width, 1.0), 0.0, 1.0))
    t1 = float(np.clip(x_end / max(line_width, 1.0), 0.0, 1.0))

    p_tl = tl + t0 * (tr - tl)
    p_tr = tl + t1 * (tr - tl)
    p_br = bl + t1 * (br - bl)
    p_bl = bl + t0 * (br - bl)
    return np.stack([p_tl, p_tr, p_br, p_bl], axis=0)


def draw_author_spans(
    image_rgb: np.ndarray,
    det_result: PageDetectionResult,
    spans: list[AuthorSpan],
    line_widths: dict[int, float],
    out_path: str | Path,
    alpha: float = 0.28,
) -> None:
    """Overlay mutually exclusive colored AuthorSpans onto the original scan."""
    base = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    overlay = base.copy()
    h, w = base.shape[:2]
    thickness = max(1, int(round(min(h, w) / 450.0)))
    font_scale = max(0.42, min(h, w) / 1300.0)

    lines_by_idx = {ln.line_idx: ln for ln in det_result.lines}
    seen_authors: set[int] = set()

    for sp in spans:
        line = lines_by_idx.get(sp.line_idx)
        if line is None:
            continue
        lw = line_widths.get(sp.line_idx, max(sp.x_end, 1.0))
        sub_quad = _interpolate_span_quad(line.polygon, sp.x_start, sp.x_end, lw)
        pts = sub_quad.astype(np.int32).reshape(-1, 1, 2)
        color = _author_color_bgr(sp.author_id)
        seen_authors.add(sp.author_id)

        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(base, [pts], isClosed=True, color=color, thickness=thickness)

    blended = cv2.addWeighted(overlay, alpha, base, 1.0 - alpha, 0.0)

    # Draw compact legend bar at top-left
    if seen_authors:
        legend_items = sorted(seen_authors)
        pad = max(8, int(w * 0.012))
        box_h = max(24, int(h * 0.032))
        y0 = pad
        x_cursor = pad
        for aid in legend_items:
            label = f"A{aid}"
            color = _author_color_bgr(aid)
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness)
            )
            rect_w = tw + 2 * pad
            if x_cursor + rect_w > w - pad:
                x_cursor = pad
                y0 += box_h + 6
            cv2.rectangle(
                blended,
                (x_cursor, y0),
                (x_cursor + rect_w, y0 + box_h),
                color,
                -1,
            )
            cv2.putText(
                blended,
                label,
                (x_cursor + pad, y0 + int((box_h + th) / 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                max(1, thickness),
                cv2.LINE_AA,
            )
            x_cursor += rect_w + 8

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), blended)
