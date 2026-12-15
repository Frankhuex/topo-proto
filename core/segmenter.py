"""Domain-agnostic spherical changepoint segmentation & robust segment pooling.

Pure NumPy implementation (zero vision/OCR dependencies) for Two-Stage
Segment-then-Route in `core/`. Works identically on 1D temporal VLA streams
and 2D reading-order handwriting streams.

Mathematical Formulation:
  Given unit L2-normalized embeddings Z = [z_0, ..., z_{N-1}] in R^{N x D},
  the spherical cosine dispersion of any contiguous segment [a, b) of length L
  admits an exact O(D) closed form via prefix sums P[k] = sum_{t<k} z_t:

      C(a, b) = sum_{t=a}^{b-1} (1 - z_t^T mu_hat_{a:b}) = (b - a) - ||P[b] - P[a]||_2

  Exact dynamic programming minimizes the penalized Potts objective:

      min_{0 = s_0 < ... < s_M = N} sum_m (C(s_m, s_{m+1}) + lambda)

  subject to minimum segment length `min_segment_len`.
"""

from __future__ import annotations

import numpy as np

from core.memory import l2_normalize


def segment_sequence_dp(
    embeddings: np.ndarray,
    switch_penalty: float = 1.6,
    min_segment_len: int = 3,
    max_segment_len: int | None = None,
) -> list[tuple[int, int]]:
    """Find the globally optimal contiguous segmentation via exact DP.

    Args:
        embeddings: Array of shape (N, D); will be L2-normalized internally.
        switch_penalty: Penalty lambda paid for each segment boundary. Higher
            values yield fewer, longer segments; lower values detect shorter turns.
        min_segment_len: Minimum number of tokens per segment (prevents 1-2
            token boundary/glitch micro-segments).
        max_segment_len: Optional upper bound on segment length for O(N * L_max)
            speed on very long sequences.

    Returns:
        List of contiguous `(start, end)` half-open index intervals covering [0, N).
    """
    n = len(embeddings)
    if n == 0:
        return []
    min_len = max(1, int(min_segment_len))
    if n < 2 * min_len:
        return [(0, n)]

    z = l2_normalize(embeddings).astype(np.float64)
    # Prefix sums P[k] = sum_{t=0}^{k-1} z[t], shape (N + 1, D)
    prefix = np.zeros((n + 1, z.shape[1]), dtype=np.float64)
    np.cumsum(z, axis=0, out=prefix[1:])

    dp = np.full((n + 1,), np.inf, dtype=np.float64)
    prev = np.full((n + 1,), -1, dtype=np.int64)
    dp[0] = -float(switch_penalty)  # No switch penalty for the very first segment

    for b in range(min_len, n + 1):
        a_min = 0 if max_segment_len is None else max(0, b - int(max_segment_len))
        a_max = b - min_len  # inclusive
        if a_max < a_min:
            continue

        # Valid starting points a in [a_min, a_max] where dp[a] is finite
        a_indices = np.arange(a_min, a_max + 1, dtype=np.int64)
        valid = np.isfinite(dp[a_indices])
        if not np.any(valid):
            continue
        a_indices = a_indices[valid]

        # Vectorized segment sum vectors: shape (K, D)
        seg_sums = prefix[b][None, :] - prefix[a_indices]
        seg_norms = np.linalg.norm(seg_sums, axis=1)
        seg_lens = (b - a_indices).astype(np.float64)
        seg_costs = seg_lens - seg_norms

        total_costs = dp[a_indices] + seg_costs + float(switch_penalty)
        best_pos = int(np.argmin(total_costs))
        dp[b] = float(total_costs[best_pos])
        prev[b] = int(a_indices[best_pos])

    if prev[n] < 0:
        return [(0, n)]

    segments: list[tuple[int, int]] = []
    cur = n
    while cur > 0:
        p = int(prev[cur])
        if p < 0:
            segments.append((0, cur))
            break
        segments.append((p, cur))
        cur = p
    segments.reverse()
    return segments


def robust_segment_embedding(
    embeddings: np.ndarray,
    keep_ratio: float = 0.70,
) -> np.ndarray:
    """Compute a trimmed unit mean embedding that rejects outlier/glitched tokens.

    Automatically filters out isolated crossed-out scribbles or mixed boundary
    windows at the edges of a segment before pooling.
    """
    z = l2_normalize(embeddings)
    if len(z) == 1:
        return z[0]

    init_mean = l2_normalize(z.mean(axis=0))
    sims = z @ init_mean
    k = max(1, int(np.ceil(len(z) * float(np.clip(keep_ratio, 0.2, 1.0)))))
    top_idx = np.argsort(sims)[-k:]
    return l2_normalize(z[top_idx].mean(axis=0))
