"""Domain-agnostic graph utilities for spatio-temporal topological continuity."""

from __future__ import annotations

from collections import deque

import numpy as np


def build_chain_graph(
    num_nodes: int,
    window: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a 1D chain adjacency graph connecting nodes within `window` steps."""
    if num_nodes <= 1 or window <= 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for i in range(num_nodes):
        for offset in range(1, window + 1):
            j = i + offset
            if j < num_nodes:
                edges.append((i, j))
                weights.append(1.0 / float(offset))

    return np.asarray(edges, dtype=np.int64), np.asarray(weights, dtype=np.float32)


def build_adjacency(
    num_nodes: int,
    edges: np.ndarray,
    edge_weights: np.ndarray | None = None,
) -> list[list[tuple[int, float]]]:
    """Convert an edge list (E, 2) into an undirected weighted adjacency list."""
    adj: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
    if len(edges) == 0:
        return adj

    weights = (
        np.ones((len(edges),), dtype=np.float32)
        if edge_weights is None
        else edge_weights
    )
    for (u, v), w in zip(edges, weights):
        ui, vi, wf = int(u), int(v), float(w)
        if ui == vi or not (0 <= ui < num_nodes and 0 <= vi < num_nodes):
            continue
        adj[ui].append((vi, wf))
        adj[vi].append((ui, wf))
    return adj


def find_connected_novel_runs(
    novel_mask: np.ndarray,
    norm_embeddings: np.ndarray,
    edges: np.ndarray,
    sim_threshold: float = 0.65,
) -> list[list[int]]:
    """Find connected components of mutually similar candidate-novel tokens.

    Used by the OOD persistence gate (`min_novel_run`) to distinguish genuine
    new classes (multiple adjacent, mutually coherent tokens) from isolated
    mixed/transition tokens at class boundaries.
    """
    num_nodes = len(novel_mask)
    adj = build_adjacency(num_nodes, edges)
    visited = np.zeros(num_nodes, dtype=bool)
    components: list[list[int]] = []

    for start in range(num_nodes):
        if not novel_mask[start] or visited[start]:
            continue

        comp: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True

        while queue:
            u = queue.popleft()
            comp.append(u)
            for v, _ in adj[u]:
                if not novel_mask[v] or visited[v]:
                    continue
                if float(np.dot(norm_embeddings[u], norm_embeddings[v])) >= sim_threshold:
                    visited[v] = True
                    queue.append(v)

        comp.sort()
        components.append(comp)

    components.sort(key=lambda c: c[0])
    return components


def smooth_assignments(
    labels: np.ndarray,
    confidences: np.ndarray,
    edges: np.ndarray,
    edge_weights: np.ndarray | None = None,
    alpha: float = 0.5,
    num_iters: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth discrete label assignments over graph G via confidence-weighted voting.

    Tokens with `label == -1` (e.g., isolated transition tokens withheld from
    spawning ghost classes) carry zero self-weight and inherit the highest-vote
    neighbor class.
    """
    cur_labels = np.asarray(labels, dtype=np.int64).copy()
    cur_confs = np.asarray(confidences, dtype=np.float32).copy()
    num_nodes = len(cur_labels)

    if num_nodes == 0 or len(edges) == 0 or num_iters <= 0:
        return cur_labels, cur_confs

    adj = build_adjacency(num_nodes, edges, edge_weights)

    for _ in range(num_iters):
        next_labels = cur_labels.copy()
        next_confs = cur_confs.copy()

        for i in range(num_nodes):
            neighbors = adj[i]
            if not neighbors:
                continue

            votes: dict[int, float] = {}
            self_label = int(cur_labels[i])
            if self_label >= 0:
                votes[self_label] = (1.0 - alpha) * max(float(cur_confs[i]), 0.0)

            nbr_weight_sum = sum(w for v, w in neighbors if cur_labels[v] >= 0)
            if nbr_weight_sum > 0.0:
                for v, w in neighbors:
                    v_label = int(cur_labels[v])
                    if v_label < 0:
                        continue
                    norm_w = w / nbr_weight_sum
                    votes[v_label] = votes.get(v_label, 0.0) + alpha * norm_w * max(
                        float(cur_confs[v]), 0.0
                    )

            if not votes:
                continue

            best_label = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            total_vote = sum(votes.values())
            next_labels[i] = best_label
            if self_label < 0:
                # Inherited from neighbors
                next_confs[i] = float(votes[best_label]) / max(alpha, 1e-6)
            else:
                next_confs[i] = (
                    float(votes[best_label]) / total_vote if total_vote > 0 else cur_confs[i]
                )

        cur_labels = next_labels
        cur_confs = next_confs

    return cur_labels, cur_confs
