"""Data schemas for handwriting line detection, sub-line patches, and spans."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TextLineBox:
    """A detected text line supporting rotated/tilted 4-point polygons.

    Attributes:
        page_id: Identifier of the scanned page.
        line_idx: Reading-order index of this line on the page.
        polygon: 4 corner points [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
            in clockwise order starting from top-left, supporting tilted scans.
        bbox: Axis-aligned enclosing box (x_min, y_min, x_max, y_max).
        text: Optional OCR transcription (unused by core/).
    """

    page_id: str
    line_idx: int
    polygon: list[tuple[float, float]]
    bbox: tuple[float, float, float, float]
    text: str | None = None


@dataclass
class TextPatchBox:
    """A sub-line sliding-window patch sliced along an unwarped text line.

    Coordinates `x_start`, `x_end`, and `line_width` are in the unwarped
    height-normalized line strip coordinate system (e.g., H = 64 px).
    """

    page_id: str
    line_idx: int
    patch_idx: int
    x_start: float
    x_end: float
    line_width: float
    line_height: float = 64.0


@dataclass
class AuthorSpan:
    """A mutually exclusive, non-overlapping author region along a text line."""

    page_id: str
    line_idx: int
    x_start: float
    x_end: float
    author_id: int
    confidence: float


@dataclass
class PageDetectionResult:
    """Cached offline OCR line detection output for a single page."""

    page_id: str
    image_width: int
    image_height: int
    lines: list[TextLineBox] = field(default_factory=list)
