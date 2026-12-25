"""Isolate experimental predictions from edits, reference data and project memory."""
import copy

from app import writer_memory as wm
from core import DynamicPrototypeMemory


def experiment(session, page_id, params, *, reference=False, reviewed=False):
    targets = [page_id] if page_id else session.page_order.copy()
    if not targets or any(pid not in session.pages for pid in targets):
        raise ValueError("请先选择有效图片")
    trial = copy.copy(session)
    trial.router = copy.copy(session.router)
    trial.pages = session.pages.copy()
    trial.author_names, trial.author_colors, trial.custom_colors = {}, {}, set()
    trial.writer_samples = None
    if reference:
        trial.page_order = [p for p in session.page_order if p not in targets]
        base, _ = wm.build(trial, trusted_only=True)
        if not base.class_ids:
            raise ValueError("没有参考笔迹，请使用空库或确认其他页的笔迹")
    else:
        base = DynamicPrototypeMemory(ema_decay=.9, sub_prototype_threshold=.78)
    trial.page_order = targets
    trial.router.memory = base
    trial.pages = wm.predict(trial, targets, base, params, preserve=False)
    result = []
    for pid in targets:
        original = session.serialize_page(pid)
        predicted = trial.serialize_page(pid)
        truth = [s for s in original["spans"] if not s["excluded"] and (reviewed or s["confirmed"])]
        spans = [s for s in predicted["spans"] if not s["excluded"]]
        result.append(dict(page_id=pid, name=original["display_name"], truth=truth, predictions=spans,
                           width=original["image_width"], height=original["image_height"],
                           image_version=original["image_version"]))
    return dict(pages=result, encoder=session.encoder_label, params=params,
                reference=reference, reviewed=reviewed)
