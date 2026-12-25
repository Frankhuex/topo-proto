"""Isolate experimental predictions from edits, reference data and project memory."""

import copy
import itertools
from collections import Counter

from app import writer_memory as wm
from core import DynamicPrototypeMemory


def experiment(
    session, page_id, params, *, reference=False, reviewed=False, multiscale=False
):
    targets = [page_id] if page_id else session.page_order.copy()
    if not targets or any(pid not in session.pages for pid in targets):
        raise ValueError("请先选择有效图片")
    trial = copy.copy(session)
    trial.router = copy.copy(session.router)
    trial.pages = session.pages.copy()
    trial.author_names, trial.author_colors, trial.custom_colors = {}, {}, set()
    trial.writer_samples = None
    if multiscale:
        from app.multiscale import enrich

        enrich(trial, session.page_order if reference else targets)
    if reference:
        trial.page_order = [p for p in session.page_order if p not in targets]
        base, _ = wm.build(trial, trusted_only=True)
        if not base.class_ids:
            raise ValueError("没有参考笔迹，请使用空库或确认其他页的笔迹")
    else:
        base = DynamicPrototypeMemory(ema_decay=0.9, sub_prototype_threshold=0.78)
    trial.page_order = targets
    trial.router.memory = base
    trial.pages = wm.predict(trial, targets, base, params, preserve=False)
    result = []
    for pid in targets:
        original = session.serialize_page(pid)
        predicted = trial.serialize_page(pid)
        truth = [
            s
            for s in original["spans"]
            if not s["excluded"] and (reviewed or s["confirmed"])
        ]
        spans = [s for s in predicted["spans"] if not s["excluded"]]
        result.append(
            {
                "line_counts": Counter(s["line_idx"] for s in original["spans"]),
                "page_id": pid,
                "name": original["display_name"],
                "truth": truth,
                "predictions": spans,
                "width": original["image_width"],
                "height": original["image_height"],
                "image_version": original["image_version"],
            }
        )
    return {
        "multiscale": multiscale,
        "metrics": score(result),
        "pages": result,
        "encoder": session.encoder_label,
        "params": params,
        "reference": reference,
        "reviewed": reviewed,
    }


def score(pages):
    """Sample normalized line coordinates. Score cuts only on fully reviewed lines."""
    from collections import defaultdict

    import numpy as np
    from scipy.optimize import linear_sum_assignment

    from adapters.handwriting.metrics import compute_diarization_metrics

    y, pred, regions = [], [], []
    hits = found = expected = 0
    for page in pages:
        truth, guesses = defaultdict(list), defaultdict(list)
        for sp in page["truth"]:
            truth[sp["line_idx"]].append(sp)
        for sp in page["predictions"]:
            guesses[sp["line_idx"]].append(sp)
        for line, spans in truth.items():
            other = guesses[line]
            if not other:
                raise ValueError("预测缺少文字行，无法评分")
            width = other[-1]["x_end"]
            xs = np.arange(8.0, width, 16.0)
            for x in xs if len(xs) else [width / 2]:
                actual = next(
                    (s for s in spans if s["x_start"] <= x < s["x_end"]), None
                )
                if actual is None:
                    continue
                guess = next((s for s in other if s["x_start"] <= x < s["x_end"]), None)
                if guess is None:
                    raise ValueError("预测区间不完整")
                y.append(actual["author_id"])
                pred.append(guess["author_id"])
                regions.append(guess)
            if len(spans) != page["line_counts"][line]:
                continue

            def cuts(parts):
                return [
                    b["x_start"]
                    for a, b in itertools.pairwise(parts)
                    if a["author_id"] != b["author_id"]
                ]

            a, b = cuts(spans), cuts(other)
            expected += len(a)
            found += len(b)
            i = j = 0
            while i < len(a) and j < len(b):
                if abs(a[i] - b[j]) <= 64:
                    hits += 1
                    i += 1
                    j += 1
                elif a[i] < b[j]:
                    i += 1
                else:
                    j += 1
    if not y:
        return {"num_samples": 0}
    metrics = compute_diarization_metrics(y, pred)
    true_ids, a = np.unique(y, return_inverse=True)
    pred_ids, b = np.unique(pred, return_inverse=True)
    counts = np.zeros((a.max() + 1, b.max() + 1), int)
    np.add.at(counts, (a, b), 1)
    rows, cols = linear_sum_assignment(-counts)
    mapping = dict(zip(cols, rows))
    colors = {s["author_id"]: s.get("color") for page in pages for s in page["truth"]}
    aligned = {pred_ids[col]: colors[true_ids[row]] for row, col in zip(rows, cols)}
    for page in pages:
        for sp in page["predictions"]:
            sp["matched_color"] = aligned.get(sp["author_id"])
    for r, t, p in zip(regions, a, b):
        if mapping.get(p) != t:
            r["error"] = True
    metrics.update(
        boundary_hits=hits,
        boundary_true=expected,
        boundary_pred=found,
        boundary_f1=round(2 * hits / (expected + found), 4)
        if expected + found
        else None,
    )
    return metrics
