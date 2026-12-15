"""Offline rotated text-line detector, JSON cache, unwarp, and sliding-window slicer.

Runs RapidOCR (PP-OCRv4 DBNet ONNX) strictly on CPU so it never competes with
PyTorch for GPU VRAM on shared servers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from adapters.handwriting.schemas import (
    PageDetectionResult,
    TextLineBox,
    TextPatchBox,
)


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    """Load an image with EXIF orientation applied and converted to uint8 RGB."""
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def order_quad_clockwise(points: np.ndarray) -> np.ndarray:
    """Order 4 corner points clockwise starting from top-left: [TL, TR, BR, BL]."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    # Sum (x + y) is smallest at TL, largest at BR
    s = pts.sum(axis=1)
    # Diff (y - x) is smallest at TR, largest at BL
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.stack([tl, tr, br, bl], axis=0)


def sort_lines_reading_order(
    polygons: list[np.ndarray],
) -> list[np.ndarray]:
    """Sort detected polygons into natural top-to-bottom, left-to-right order.

    Polygons whose vertical centers fall within 45% of the median line height
    are grouped on the same visual row and ordered left-to-right.
    """
    if len(polygons) <= 1:
        return polygons

    ordered = [order_quad_clockwise(p) for p in polygons]
    heights = [
        0.5
        * (
            float(np.linalg.norm(p[3] - p[0]))
            + float(np.linalg.norm(p[2] - p[1]))
        )
        for p in ordered
    ]
    med_h = max(float(np.median(heights)), 8.0)
    row_tol = 0.45 * med_h

    items = []
    for p in ordered:
        cy = float(p[:, 1].mean())
        cx = float(p[:, 0].mean())
        x_left = float(p[:, 0].min())
        items.append((cy, x_left, cx, p))

    items.sort(key=lambda t: t[0])

    rows: list[list[tuple[float, float, float, np.ndarray]]] = []
    for item in items:
        if not rows:
            rows.append([item])
            continue
        row_cy = float(np.mean([x[0] for x in rows[-1]]))
        if abs(item[0] - row_cy) <= row_tol:
            rows[-1].append(item)
        else:
            rows.append([item])

    result: list[np.ndarray] = []
    for row in rows:
        row.sort(key=lambda t: t[1])
        result.extend(t[3] for t in row)
    return result


def unwarp_line_polygon(
    image_rgb: np.ndarray,
    polygon: list[tuple[float, float]] | np.ndarray,
    target_height: int = 64,
    pad_y_ratio: float = 0.12,
) -> np.ndarray:
    """Perspective-unwarp a rotated 4-point text line into a flat horizontal strip.

    Preserves the true character aspect ratio while normalizing height to
    `target_height` (default 64 px).
    """
    quad = order_quad_clockwise(np.asarray(polygon, dtype=np.float32))

    # Slight vertical padding to avoid clipping tall ascenders/descenders
    if pad_y_ratio > 0:
        left_vec = quad[3] - quad[0]
        right_vec = quad[2] - quad[1]
        quad = quad.copy()
        quad[0] -= pad_y_ratio * left_vec
        quad[3] += pad_y_ratio * left_vec
        quad[1] -= pad_y_ratio * right_vec
        quad[2] += pad_y_ratio * right_vec

    width_top = float(np.linalg.norm(quad[1] - quad[0]))
    width_bot = float(np.linalg.norm(quad[2] - quad[3]))
    height_left = float(np.linalg.norm(quad[3] - quad[0]))
    height_right = float(np.linalg.norm(quad[2] - quad[1]))

    src_w = max(width_top, width_bot, 1.0)
    src_h = max(height_left, height_right, 1.0)

    out_h = int(target_height)
    out_w = max(int(round(out_h * (src_w / src_h))), 16)

    dst = np.array(
        [
            [0.0, 0.0],
            [float(out_w - 1), 0.0],
            [float(out_w - 1), float(out_h - 1)],
            [0.0, float(out_h - 1)],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    strip = cv2.warpPerspective(
        image_rgb,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return strip


def slice_line_into_patches(
    line_strip: np.ndarray,
    page_id: str,
    line_idx: int,
    window_width: int = 256,
    stride: int = 64,
) -> tuple[list[TextPatchBox], list[np.ndarray]]:
    """Slice an unwarped horizontal line strip into overlapping fixed-width patches.

    Lines shorter than `window_width` are right-padded with the strip's median
    paper background color so stroke proportions are never distorted.
    """
    h, w = line_strip.shape[:2]
    if w <= 0 or h <= 0:
        return [], []

    # Estimate paper background from top/bottom border pixels
    border_pixels = np.concatenate(
        [line_strip[0, :, :], line_strip[-1, :, :]], axis=0
    )
    bg_color = np.median(border_pixels, axis=0).astype(np.uint8)

    patches: list[TextPatchBox] = []
    crops: list[np.ndarray] = []

    if w <= window_width:
        canvas = np.broadcast_to(bg_color, (h, window_width, 3)).copy()
        canvas[:, :w, :] = line_strip
        patches.append(
            TextPatchBox(
                page_id=page_id,
                line_idx=line_idx,
                patch_idx=0,
                x_start=0.0,
                x_end=float(w),
                line_width=float(w),
                line_height=float(h),
            )
        )
        crops.append(canvas)
        return patches, crops

    starts = list(range(0, w - window_width + 1, stride))
    if starts[-1] + window_width < w:
        starts.append(w - window_width)

    for patch_idx, x0 in enumerate(starts):
        x1 = x0 + window_width
        crop = line_strip[:, x0:x1, :].copy()
        patches.append(
            TextPatchBox(
                page_id=page_id,
                line_idx=line_idx,
                patch_idx=patch_idx,
                x_start=float(x0),
                x_end=float(x1),
                line_width=float(w),
                line_height=float(h),
            )
        )
        crops.append(crop)

    return patches, crops


def save_detection_cache(result: PageDetectionResult, cache_path: Path) -> None:
    """Serialize PageDetectionResult to JSON cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "page_id": result.page_id,
        "image_width": result.image_width,
        "image_height": result.image_height,
        "lines": [
            {
                "page_id": ln.page_id,
                "line_idx": ln.line_idx,
                "polygon": [[float(x), float(y)] for x, y in ln.polygon],
                "bbox": [float(v) for v in ln.bbox],
                "text": ln.text,
            }
            for ln in result.lines
        ],
    }
    cache_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_detection_cache(cache_path: Path) -> PageDetectionResult:
    """Load a cached PageDetectionResult from JSON."""
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    lines = [
        TextLineBox(
            page_id=item["page_id"],
            line_idx=int(item["line_idx"]),
            polygon=[(float(p[0]), float(p[1])) for p in item["polygon"]],
            bbox=tuple(float(v) for v in item["bbox"]),  # type: ignore[arg-type]
            text=item.get("text"),
        )
        for item in data["lines"]
    ]
    return PageDetectionResult(
        page_id=data["page_id"],
        image_width=int(data["image_width"]),
        image_height=int(data["image_height"]),
        lines=lines,
    )


class OfflineLineDetector:
    """CPU-only RapidOCR (PP-OCRv4 DBNet) rotated text-line detector with caching."""

    def __init__(
        self,
        min_box_height: float = 8.0,
        min_box_width: float = 16.0,
        det_thresh: float = 0.25,
        det_box_thresh: float = 0.30,
        det_unclip_ratio: float = 1.65,
        det_limit_side_len: int = 1600,
    ) -> None:
        self.min_box_height = float(min_box_height)
        self.min_box_width = float(min_box_width)
        self.det_thresh = float(det_thresh)
        self.det_box_thresh = float(det_box_thresh)
        self.det_unclip_ratio = float(det_unclip_ratio)
        self.det_limit_side_len = int(det_limit_side_len)
        self._engine: Any = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR(
                use_det=True,
                use_cls=False,
                use_rec=False,
                det_thresh=self.det_thresh,
                det_box_thresh=self.det_box_thresh,
                det_unclip_ratio=self.det_unclip_ratio,
                det_limit_side_len=self.det_limit_side_len,
            )
        return self._engine

    def detect_page(
        self,
        image_path: str | Path,
        cache_dir: str | Path | None = None,
        force_refresh: bool = False,
    ) -> PageDetectionResult:
        """Detect rotated text lines on a page, using JSON cache when available."""
        path = Path(image_path)
        page_id = path.stem

        cache_path: Path | None = None
        if cache_dir is not None:
            cache_path = Path(cache_dir) / f"{page_id}_det.json"
            if cache_path.exists() and not force_refresh:
                return load_detection_cache(cache_path)

        img_rgb = load_image_rgb(path)
        img_h, img_w = img_rgb.shape[:2]

        # RapidOCR expects BGR numpy array
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        engine = self._get_engine()
        det_res, _ = engine(img_bgr, use_det=True, use_cls=False, use_rec=False)

        raw_polys: list[np.ndarray] = []
        if det_res:
            for item in det_res:
                # RapidOCR with det-only returns list of 4x2 boxes
                box = np.asarray(item, dtype=np.float32)
                if box.shape != (4, 2):
                    continue
                quad = order_quad_clockwise(box)
                bw = max(
                    float(np.linalg.norm(quad[1] - quad[0])),
                    float(np.linalg.norm(quad[2] - quad[3])),
                )
                bh = max(
                    float(np.linalg.norm(quad[3] - quad[0])),
                    float(np.linalg.norm(quad[2] - quad[1])),
                )
                if bh < self.min_box_height or bw < self.min_box_width:
                    continue
                raw_polys.append(quad)

        sorted_polys = sort_lines_reading_order(raw_polys)

        lines: list[TextLineBox] = []
        for idx, quad in enumerate(sorted_polys):
            x_min = float(quad[:, 0].min())
            y_min = float(quad[:, 1].min())
            x_max = float(quad[:, 0].max())
            y_max = float(quad[:, 1].max())
            lines.append(
                TextLineBox(
                    page_id=page_id,
                    line_idx=idx,
                    polygon=[(float(p[0]), float(p[1])) for p in quad],
                    bbox=(x_min, y_min, x_max, y_max),
                )
            )

        result = PageDetectionResult(
            page_id=page_id,
            image_width=img_w,
            image_height=img_h,
            lines=lines,
        )
        if cache_path is not None:
            save_detection_cache(result, cache_path)
        return result
