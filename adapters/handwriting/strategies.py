"""Handwriting segmentation and online matching for the studio."""
import numpy as np

from core import RoutingResult, robust_segment_embedding, segment_sequence_dp
from core.memory import l2_normalize


def weighted_dp(x, lines, inner, across, minimum=4):
    """Cost of a cut depends on whether it crosses a physical line boundary."""
    n = len(x)
    if n < 2 * minimum:
        return [(0, n)]
    prefix = np.vstack([np.zeros(x.shape[1]), np.cumsum(l2_normalize(x), axis=0, dtype=np.float64)])
    cost = np.full(n+1, np.inf)
    cost[0] = 0
    prev = np.zeros(n+1, int)
    penalty = np.r_[0., np.where(lines[1:] != lines[:-1], across, inner)]
    for b in range(minimum, n+1):
        a = np.arange(b-minimum+1)
        total = cost[a] + penalty[a] + (b-a - np.linalg.norm(prefix[b]-prefix[a], axis=1))
        prev[b] = total.argmin()
        cost[b] = total[prev[b]]
    result = []
    while n:
        result.append((int(prev[n]), n))
        n = int(prev[n])
    return result[::-1]


def segments(x, lines, router):
    length, penalty = router.min_segment_len, router.switch_penalty
    if router.routing_mode == "segment":
        return segment_sequence_dp(x, penalty, length)
    if router.routing_mode == "topo":
        return weighted_dp(x, lines, penalty, getattr(router, "cross_penalty", 1.1), length)
    cuts = np.r_[0, np.flatnonzero(lines[1:] != lines[:-1])+1, len(x)]
    out = []
    for lo, hi in zip(cuts, cuts[1:]):
        if router.routing_mode == "whole":
            out.append((lo, hi))
        else:
            out.extend((lo+i, lo+j) for i, j in segment_sequence_dp(x[lo:hi], penalty, length))
    return out


def route(router, batch, patches, update):
    if router.routing_mode in ("token", "segment"):
        return router.route(batch, update_memory=update)
    x = l2_normalize(batch.embeddings)
    lines = np.array([p.line_idx for p in patches])
    labels = np.empty(len(x), dtype=int)
    confidence = np.empty(len(x), dtype=np.float32)
    novel = np.zeros(len(x), dtype=bool)
    for a,b in segments(x, lines, router):
        v = robust_segment_embedding(x[a:b], keep_ratio=router.trim_keep_ratio)
        ids, sims = router.memory.match(v)
        cid = int(ids[0])
        if cid < 0 or sims[0] < router.novelty_threshold:
            novel[a:b] = True
            cid = router.memory.create_class(v) if update else -1
        elif update:
            router.memory.update_class(cid, v)
        labels[a:b] = cid
        confidence[a:b] = np.clip(x[a:b] @ v, 0., 1.)
    return RoutingResult(labels, confidence, novel, router.memory.num_classes)
