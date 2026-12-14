"""1D temporal feature-stream adapter for embodied / VLA validation.

Feeds sequential video/trajectory embeddings (T, D) directly into `core/`
with zero modifications to the domain-agnostic kernel.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.graph import build_chain_graph
from core.types import TokenBatch


def build_temporal_batch(
    features: np.ndarray,
    window: int = 1,
    metadata: list[dict[str, Any]] | None = None,
) -> TokenBatch:
    """Wrap a 1D temporal feature stream (T, D) into a core TokenBatch."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"features must have shape (T, D), got {arr.shape}")

    edges, weights = build_chain_graph(num_nodes=arr.shape[0], window=window)
    return TokenBatch(
        embeddings=arr,
        edges=edges,
        edge_weights=weights,
        metadata=metadata,
    )
