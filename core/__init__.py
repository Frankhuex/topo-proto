"""Domain-agnostic Spatio-Temporal Open-World Prototype Router kernel.

Strict boundary: this package depends ONLY on Python stdlib and NumPy.
No image, OCR, or domain-specific libraries may be imported here.
"""

from core.graph import build_chain_graph, find_connected_novel_runs, smooth_assignments
from core.memory import DynamicPrototypeMemory
from core.router import SpatioTemporalPrototypeRouter
from core.types import FeedbackEvent, Prototype, RoutingResult, TokenBatch

__all__ = [
    "DynamicPrototypeMemory",
    "FeedbackEvent",
    "Prototype",
    "RoutingResult",
    "SpatioTemporalPrototypeRouter",
    "TokenBatch",
    "build_chain_graph",
    "find_connected_novel_runs",
    "smooth_assignments",
]
