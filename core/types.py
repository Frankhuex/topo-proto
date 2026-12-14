"""Pure data contracts for the domain-agnostic prototype router."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


@dataclass
class TokenBatch:
    """Domain-agnostic batch of token embeddings and their adjacency graph G.

    Attributes:
        embeddings: Float array of shape (N, D).
        edges: Integer array of shape (E, 2) listing adjacent token index pairs.
        edge_weights: Optional float array of shape (E,) giving edge strengths.
        metadata: Optional per-token metadata (opaque to core/).
    """

    embeddings: np.ndarray
    edges: np.ndarray
    edge_weights: np.ndarray | None = None
    metadata: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        self.embeddings = np.asarray(self.embeddings, dtype=np.float32)
        if self.embeddings.ndim != 2:
            raise ValueError(
                f"embeddings must have shape (N, D), got {self.embeddings.shape}"
            )

        if self.edges is None or len(self.edges) == 0:
            self.edges = np.zeros((0, 2), dtype=np.int64)
        else:
            self.edges = np.asarray(self.edges, dtype=np.int64)
            if self.edges.ndim != 2 or self.edges.shape[1] != 2:
                raise ValueError(
                    f"edges must have shape (E, 2), got {self.edges.shape}"
                )

        if self.edge_weights is not None:
            self.edge_weights = np.asarray(self.edge_weights, dtype=np.float32)
            if self.edge_weights.shape != (len(self.edges),):
                raise ValueError(
                    f"edge_weights shape {self.edge_weights.shape} != ({len(self.edges)},)"
                )

        if self.metadata is not None and len(self.metadata) != len(self.embeddings):
            raise ValueError("metadata length must match number of tokens N")

    @property
    def num_tokens(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])


@dataclass
class Prototype:
    """A single unit-normalized prototype vector belonging to a class."""

    prototype_id: str
    class_id: int
    vector: np.ndarray
    count: int = 1


@dataclass
class RoutingResult:
    """Output of routing a TokenBatch through SpatioTemporalPrototypeRouter."""

    labels: np.ndarray
    confidences: np.ndarray
    is_novel: np.ndarray
    num_classes: int


@dataclass
class FeedbackEvent:
    """Human-in-the-Loop (HITL) or external correction event."""

    action: Literal["confirm", "reassign", "merge"]
    source_class_id: int | None = None
    target_class_id: int | None = None
    embeddings: np.ndarray | None = None
    note: str = field(default="")
