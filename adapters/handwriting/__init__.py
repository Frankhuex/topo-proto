"""Primary validation domain: multi-author handwriting attribution."""

from adapters.handwriting.graph_builder import (
    aggregate_overlapping_patches,
    build_reading_order_graph,
)
from adapters.handwriting.schemas import (
    AuthorSpan,
    PageDetectionResult,
    TextLineBox,
    TextPatchBox,
)

__all__ = [
    "AuthorSpan",
    "PageDetectionResult",
    "TextLineBox",
    "TextPatchBox",
    "aggregate_overlapping_patches",
    "build_reading_order_graph",
]
