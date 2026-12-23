"""Quantitative multi-writer diarization & open-world clustering metrics.

Implements standard metrics cited in our literature review:
  - ARI (Adjusted Rand Index)
  - NMI (Normalized Mutual Information)
  - Hungarian-matched Accuracy (optimal 1-to-1 cluster-to-author bijection)
  - DiR (Diarization Error Rate = 1 - Hungarian Accuracy)
  - K_error (|K_pred - K_true|)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from adapters.handwriting.schemas import AuthorSpan


def hungarian_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute optimal 1-to-1 label-matched clustering accuracy via Hungarian matching."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if len(yt) == 0:
        return 0.0

    true_ids = sorted(set(yt.tolist()))
    pred_ids = sorted(set(yp.tolist()))
    t_map = {v: i for i, v in enumerate(true_ids)}
    p_map = {v: i for i, v in enumerate(pred_ids)}

    confusion = np.zeros((len(true_ids), len(pred_ids)), dtype=np.int64)
    for t, p in zip(yt.tolist(), yp.tolist()):
        confusion[t_map[t], p_map[p]] += 1

    row_ind, col_ind = linear_sum_assignment(-confusion)
    matched = int(confusion[row_ind, col_ind].sum())
    return float(matched) / float(len(yt))


def compute_diarization_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
) -> dict[str, float | int]:
    """Compute ARI, NMI, Hungarian Acc, DiR, and Author-Count K error."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: len(y_true)={len(yt)} != len(y_pred)={len(yp)}")
    if len(yt) == 0:
        return {
            "num_samples": 0,
            "ari": 0.0,
            "nmi": 0.0,
            "hungarian_acc": 0.0,
            "dir": 1.0,
            "k_true": 0,
            "k_pred": 0,
            "k_error": 0,
        }

    ari = float(adjusted_rand_score(yt, yp))
    nmi = float(normalized_mutual_info_score(yt, yp))
    acc = hungarian_accuracy(yt, yp)
    k_true = len(set(yt.tolist()))
    k_pred = len(set(yp.tolist()))

    return {
        "num_samples": int(len(yt)),
        "ari": round(ari, 4),
        "nmi": round(nmi, 4),
        "hungarian_acc": round(acc, 4),
        "dir": round(1.0 - acc, 4),
        "k_true": k_true,
        "k_pred": k_pred,
        "k_error": abs(k_pred - k_true),
    }


def _lookup_span_author(spans: list[AuthorSpan], x: float) -> int | None:
    for sp in spans:
        if sp.x_start <= x < sp.x_end:
            return sp.author_id
    if spans and abs(x - spans[-1].x_end) <= 1e-3:
        return spans[-1].author_id
    return None


def evaluate_spans_against_gt(
    pred_spans: list[AuthorSpan],
    gt_spans: list[AuthorSpan],
    sample_step: float = 16.0,
) -> dict[str, float | int]:
    """Evaluate predicted AuthorSpans against ground-truth spans by dense line sampling.

    Dense horizontal sampling along every line ensures mid-line switch boundary
    errors are proportionally penalized in ARI, NMI, and DiR.
    """
    gt_by_line: dict[tuple[str, int], list[AuthorSpan]] = defaultdict(list)
    pred_by_line: dict[tuple[str, int], list[AuthorSpan]] = defaultdict(list)

    for sp in gt_spans:
        gt_by_line[(sp.page_id, sp.line_idx)].append(sp)
    for sp in pred_spans:
        pred_by_line[(sp.page_id, sp.line_idx)].append(sp)

    y_true: list[int] = []
    y_pred: list[int] = []

    for key in sorted(gt_by_line.keys()):
        g_list = sorted(gt_by_line[key], key=lambda s: s.x_start)
        p_list = sorted(pred_by_line.get(key, []), key=lambda s: s.x_start)
        max_x = max(s.x_end for s in g_list)

        xs = np.arange(sample_step * 0.5, max_x, sample_step)
        if len(xs) == 0:
            xs = np.array([max_x * 0.5])

        for x in xs:
            gt_a = _lookup_span_author(g_list, float(x))
            if gt_a is None:
                continue
            pred_a = _lookup_span_author(p_list, float(x))
            y_true.append(gt_a)
            y_pred.append(-1 if pred_a is None else pred_a)

    return compute_diarization_metrics(y_true, y_pred)
