"""Handwriting segmentation and online matching for the studio."""

import itertools

import numpy as np

from core import RoutingResult, robust_segment_embedding, segment_sequence_dp
from core.memory import l2_normalize


def weighted_dp(x, lines, inner, across, minimum=4):
    """Cost of a cut depends on whether it crosses a physical line boundary."""
    n = len(x)
    if n < 2 * minimum:
        return [(0, n)]
    prefix = np.vstack(
        [np.zeros(x.shape[1]), np.cumsum(l2_normalize(x), axis=0, dtype=np.float64)]
    )
    cost = np.full(n + 1, np.inf)
    cost[0] = 0
    prev = np.zeros(n + 1, int)
    penalty = np.r_[0.0, np.where(lines[1:] != lines[:-1], across, inner)]
    for b in range(minimum, n + 1):
        a = np.arange(b - minimum + 1)
        total = (
            cost[a]
            + penalty[a]
            + (b - a - np.linalg.norm(prefix[b] - prefix[a], axis=1))
        )
        prev[b] = total.argmin()
        cost[b] = total[prev[b]]
    result = []
    while n:
        result.append((int(prev[n]), n))
        n = int(prev[n])
    return result[::-1]


def segments(x, lines, router):
    length, penalty = router.min_segment_len, router.switch_penalty
    if length < 1:
        raise ValueError("最短连续片段必须至少为 1")
    if router.routing_mode == "token":
        return [(i, i + 1) for i in range(len(x))]
    if router.routing_mode == "segment":
        return segment_sequence_dp(x, penalty, length)
    if router.routing_mode == "topo":
        return weighted_dp(
            x, lines, penalty, getattr(router, "cross_penalty", 1.1), length
        )
    cuts = np.r_[0, np.flatnonzero(lines[1:] != lines[:-1]) + 1, len(x)]
    out = []
    for lo, hi in itertools.pairwise(cuts):
        if router.routing_mode == "whole":
            out.append((lo, hi))
        else:
            out.extend(
                (lo + i, lo + j)
                for i, j in segment_sequence_dp(x[lo:hi], penalty, length)
            )
    return out


def match(router, v, method):
    if method == "multi":
        ids, sims = router.memory.match(v)
        return int(ids[0]), float(sims[0])
    data = router.observations
    if not data:
        return -1, -1.0
    if method == "center":
        centers = l2_normalize(np.stack([np.mean(vs, axis=0) for vs in data.values()]))
        sims = centers @ v
        return list(data)[sims.argmax()], float(sims.max())
    labels = np.array([cid for cid, vs in data.items() for _ in vs])
    sims = np.vstack(list(data.values())) @ v
    votes, best = {}, {}
    for i in np.argsort(-sims, kind="stable")[: getattr(router, "neighbors", 3)]:
        cid = int(labels[i])
        best.setdefault(cid, float(sims[i]))
        weight = 1 if method == "knn" else 1 / max(1e-5, 1 - float(sims[i]))
        votes[cid] = votes.get(cid, 0) + weight
    winner = max(votes, key=votes.get)
    return winner, best[winner]


def route(router, batch, patches, update):
    method = getattr(router, "matcher", "multi")
    policy = getattr(router, "policy", "open")
    if policy != "open" and not any(
        router.memory.get_prototypes(i) for i in router.memory.class_ids
    ):
        raise ValueError("固定或冻结需要已有可用的作者笔迹，请先建立作者库")
    update = update and policy != "frozen"
    if (
        method == "multi"
        and policy == "open"
        and router.routing_mode in ("token", "segment")
    ):
        return router.route(batch, update_memory=update)
    if method != "multi":
        if not hasattr(router, "observations"):
            router.observations = {}
        for cid in router.memory.class_ids:
            vectors = [p.vector for p in router.memory.get_prototypes(cid)]
            if vectors:
                router.observations.setdefault(cid, vectors)
    x = l2_normalize(batch.embeddings)
    lines = np.array([p.line_idx for p in patches])
    labels = np.empty(len(x), dtype=int)
    confidence = np.empty(len(x), dtype=np.float32)
    novel = np.zeros(len(x), dtype=bool)
    for a, b in segments(x, lines, router):
        v = robust_segment_embedding(x[a:b], keep_ratio=router.trim_keep_ratio)
        cid, sim = match(router, v, method)
        if policy == "open" and (cid < 0 or sim < router.novelty_threshold):
            novel[a:b] = True
            cid = router.memory.create_class(v) if update else -1
        elif update:
            router.memory.update_class(cid, v)
        if update and method != "multi":
            router.observations.setdefault(cid, []).append(v)
        labels[a:b] = cid
        confidence[a:b] = np.clip(x[a:b] @ v, 0.0, 1.0)
    return RoutingResult(labels, confidence, novel, router.memory.num_classes)
