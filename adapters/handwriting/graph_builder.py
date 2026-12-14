"""Reading-order graph builder and mutually exclusive span aggregator."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from adapters.handwriting.schemas import AuthorSpan, TextPatchBox


def build_reading_order_graph(
    patches: list[TextPatchBox],
    intra_line_weight: float = 1.0,
    line_wrap_weight: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a reading-order graph G over sub-line patches.

    Connects:
      - Adjacent patches within the same text line (`intra_line_weight`).
      - The last patch of line k to the first patch of line k+1 on the same
        page (`line_wrap_weight`), modeling continuous writing across line wraps.
    """
    n = len(patches)
    if n <= 1:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    order = sorted(
        range(n),
        key=lambda i: (patches[i].page_id, patches[i].line_idx, patches[i].patch_idx),
    )

    edges: list[tuple[int, int]] = []
    weights: list[float] = []

    for pos in range(n - 1):
        u = order[pos]
        v = order[pos + 1]
        pu, pv = patches[u], patches[v]

        if pu.page_id != pv.page_id:
            continue

        if pu.line_idx == pv.line_idx:
            edges.append((u, v))
            weights.append(float(intra_line_weight))
        elif pv.line_idx == pu.line_idx + 1:
            edges.append((u, v))
            weights.append(float(line_wrap_weight))

    if not edges:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.float32)
    return np.asarray(edges, dtype=np.int64), np.asarray(weights, dtype=np.float32)


def aggregate_overlapping_patches(
    patches: list[TextPatchBox],
    labels: np.ndarray,
    confidences: np.ndarray,
    stride: float,
) -> list[AuthorSpan]:
    """Convert overlapping sliding-window predictions into mutually exclusive spans.

    Divides each line into non-overlapping horizontal bins of width `stride`,
    aggregates confidence-weighted votes from all overlapping patches, and
    merges contiguous bins owned by the same author into clean AuthorSpans.
    """
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if len(patches) != len(labels) or len(patches) != len(confidences):
        raise ValueError("patches, labels, and confidences must have equal length")

    by_line: dict[tuple[str, int], list[tuple[TextPatchBox, int, float]]] = defaultdict(
        list
    )
    for patch, label, conf in zip(patches, labels, confidences):
        by_line[(patch.page_id, patch.line_idx)].append(
            (patch, int(label), float(conf))
        )

    spans: list[AuthorSpan] = []

    for (page_id, line_idx) in sorted(by_line.keys()):
        items = by_line[(page_id, line_idx)]
        line_width = max(p.line_width for p, _, _ in items)
        num_bins = max(1, int(np.ceil(line_width / stride)))

        bin_winners: list[tuple[float, float, int, float]] = []

        for b in range(num_bins):
            b_start = b * stride
            b_end = min((b + 1) * stride, line_width)
            if b_end <= b_start:
                continue

            votes: dict[int, float] = {}
            weight_totals: dict[int, float] = {}

            for patch, label, conf in items:
                overlap = min(b_end, patch.x_end) - max(b_start, patch.x_start)
                if overlap <= 0:
                    continue
                ratio = overlap / (b_end - b_start)
                w = ratio * max(conf, 1e-4)
                votes[label] = votes.get(label, 0.0) + w
                weight_totals[label] = weight_totals.get(label, 0.0) + ratio

            if not votes:
                continue

            best_author = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            mean_conf = votes[best_author] / max(weight_totals[best_author], 1e-6)
            bin_winners.append((b_start, b_end, best_author, float(mean_conf)))

        # Merge contiguous bins belonging to the same author
        for b_start, b_end, author_id, mean_conf in bin_winners:
            if (
                spans
                and spans[-1].page_id == page_id
                and spans[-1].line_idx == line_idx
                and spans[-1].author_id == author_id
                and abs(spans[-1].x_end - b_start) <= 1e-5
            ):
                prev = spans[-1]
                prev_len = prev.x_end - prev.x_start
                cur_len = b_end - b_start
                prev.confidence = (
                    prev.confidence * prev_len + mean_conf * cur_len
                ) / (prev_len + cur_len)
                prev.x_end = b_end
            else:
                spans.append(
                    AuthorSpan(
                        page_id=page_id,
                        line_idx=line_idx,
                        x_start=b_start,
                        x_end=b_end,
                        author_id=author_id,
                        confidence=mean_conf,
                    )
                )

    return spans
