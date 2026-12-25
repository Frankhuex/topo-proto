"""Reconstruct studio memory from current regions, never from earlier EMA updates."""
from collections import defaultdict
import copy
import time

import numpy as np

from app import manuscript
from core import DynamicPrototypeMemory, robust_segment_embedding


NOISE = {"print","bleed","other"}


def excluded(page):
    return {line for line, kind in page.region_types.items() if kind in NOISE}


def key(sp):
    return sp.line_idx, round(sp.x_start, 1), round(sp.x_end, 1)


def confirmed(page, sp):
    return page.manual_overrides.get(key(sp)) == sp.author_id


def samples(session):
    """One observation per region. Indices address the existing page embedding matrix."""
    for pid in session.page_order:
        page = session.pages[pid]
        lines = defaultdict(list)
        for i, p in enumerate(page.patches):
            lines[p.line_idx].append((i, p))
        for sp in page.spans:
            if sp.line_idx in excluded(page):
                continue
            indices = [i for i, p in lines[sp.line_idx]
                       if p.x_start >= sp.x_start and min(p.x_end, p.line_width) <= sp.x_end]
            yield dict(page_id=pid, line_idx=sp.line_idx, x_start=sp.x_start, x_end=sp.x_end,
                       author_id=sp.author_id, confirmed=confirmed(page, sp), windows=indices)


def build(session, *, clean=False, trusted_only=False, drop=()):
    """Replay in reading order. Human samples supersede automatic evidence per author."""
    old = session.router.memory
    rows = list(samples(session))
    trusted = {r["author_id"] for r in rows if r["confirmed"] and r["windows"]}
    seed = copy.deepcopy(session._seed_memory_dict or {})
    seed["classes"] = {k: v for k, v in seed.get("classes", {}).items() if v}
    seed_ids = {int(k) for k in seed["classes"]}
    seed["next_class_id"] = old.to_dict()["next_class_id"]
    seed["sub_prototype_threshold"] = old.sub_prototype_threshold
    seed["ema_decay"] = old.ema_decay
    seed["max_prototypes_per_class"] = old.max_prototypes_per_class
    memory = DynamicPrototypeMemory.from_dict(seed)
    keep = seed_ids | {s.author_id for pid in session.page_order for s in session.pages[pid].spans}
    if not clean:
        keep.update(set(old.class_ids) - set(drop))
    for r in rows:
        cid, indices = r["author_id"], r["windows"]
        if not indices:
            r["status"] = "short"
        elif not r["confirmed"] and (trusted_only or cid in trusted or cid in seed_ids):
            r["status"] = "held_out"
        else:
            vectors = session.pages[r["page_id"]].embeddings[indices]
            memory.update_class(cid, robust_segment_embedding(vectors, keep_ratio=0.75))
            r["status"] = "human" if r["confirmed"] else "automatic"
    # A named or very short region can have an identity without any usable feature.
    if not trusted_only:
        data = memory.to_dict()
        for cid in keep - set(memory.class_ids):
            data["classes"][str(cid)] = []
        memory = DynamicPrototypeMemory.from_dict(data)
    return memory, rows


def active(memory):
    data = memory.to_dict()
    data["classes"] = {k: v for k, v in data["classes"].items() if v}
    return DynamicPrototypeMemory.from_dict(data)


def replay(session, **options):
    session.router.memory, session.writer_samples = build(session, **options)


def confirm(session, page_id, span_idx=None, value=True):
    page = session.pages[page_id]
    if span_idx is not None and not 0 <= span_idx < len(page.spans):
        raise ValueError("选区已失效")
    selected = page.spans if span_idx is None else [page.spans[span_idx]]
    if not selected:
        raise ValueError("当前页没有文字区域")
    session._push_undo_snapshot()
    for sp in selected:
        if value:
            page.manual_overrides[key(sp)] = sp.author_id
        else:
            page.manual_overrides.pop(key(sp), None)
    replay(session)
    session.feedback_log.append(dict(action="confirm" if value else "unconfirm",
                                     page_id=page_id, line_idx=selected[0].line_idx,
                                     count=len(selected), timestamp=time.time()))


def predict(session, ids, memory, params=None, preserve=True, selected=None):
    """Run only unlocked lines, with private mutable memory, never mutating source pages."""
    trial = session._build_router(seed_memory=active(memory))
    trial.observations = {}
    pending = {}
    for pid in ids:
        page = copy.copy(session.pages[pid])
        if params is not None:
            page.routing_params = params.copy()
        if not preserve:
            reset = selected or {p.line_idx for p in page.patches}
            reset = reset - excluded(page)
            page.edited_lines = page.edited_lines - reset
            page.manual_overrides = {k:v for k,v in page.manual_overrides.items() if k[0] not in reset}
        router = copy.copy(trial)
        for k, v in page.routing_params.items():
            setattr(router, k, v)
        locked = excluded(page) | page.edited_lines | {k[0] for k in page.manual_overrides}
        if selected:
            locked |= {p.line_idx for p in page.patches} - selected
            page.routing_params = session.pages[pid].routing_params
        if not locked:
            session._route_single_page(page, router=router)
        else:
            indices = [i for i, p in enumerate(page.patches) if p.line_idx not in locked]
            if indices:
                part = copy.copy(page)
                part.patches = [page.patches[i] for i in indices]
                part.embeddings = page.embeddings[indices]
                part.edited_lines, part.manual_overrides = set(), {}
                session._route_single_page(part, router=router)
                page.labels, page.confidences = page.labels.copy(), page.confidences.copy()
                page.labels[indices], page.confidences[indices] = part.labels, part.confidences
                page.spans = sorted([s for s in page.spans if s.line_idx in locked] + part.spans,
                                    key=key)
        pending[pid] = page
    return pending


def rebuild(session, reroute=False, preview=False, remove_id=None):
    """Stage a clean book rebuild. Preview returns counts without touching the editor."""
    trial = copy.copy(session)
    trial.router = copy.copy(session.router)
    trial.pages = session.pages.copy()
    trial.page_order = session.page_order.copy()
    deleted = {}
    record_ids = set()
    if remove_id is not None:
        page = trial.pages.pop(remove_id)
        trial.page_order.remove(remove_id)
        if session.transcript:
            record_ids = {sid for pg, _, sid in manuscript.sources(session) if pg["page_id"] == remove_id}
            record_ids.update(k for k, r in session.transcript.items() if r.get("page_id") == remove_id)
            record_ids.intersection_update(session.transcript)
        affected = sorted({sp.author_id for sp in page.spans})
        deleted = dict(regions=len(page.spans), records=len(record_ids),
                       confirmed_removed=sum(confirmed(page, sp) for sp in page.spans),
                       authors=[session.get_author_display_name(cid) for cid in affected])
    old = {(pid, key(s)): s.author_id for pid, p in trial.pages.items() for s in p.spans}
    if reroute and trial.pages:
        trusted, _ = build(trial, trusted_only=True)
        if not trusted.class_ids and remove_id is None:
            raise ValueError("请先确认至少一段有完整笔迹窗口的作者，或使用参考工程")
        trial.pages.update(predict(trial, trial.page_order, trusted))
        deleted["cold_start"] = not trusted.class_ids
    replay(trial, clean=True)
    removed = set(session.router.memory.class_ids) - set(trial.router.memory.class_ids)
    new = {(pid, key(s)): s.author_id for pid, p in trial.pages.items() for s in p.spans}
    report = dict(before=session.router.memory.num_classes, after=trial.router.memory.num_classes,
                  removed=len(removed), changed=sum(old.get(k) != v for k, v in new.items()),
                  retired_regions=len(old.keys() - new.keys()),
                  confirmed=sum(r["confirmed"] for r in trial.writer_samples),
                  short=sum(r["status"] == "short" for r in trial.writer_samples), **deleted)
    if not preview:
        session._push_undo_snapshot()
        if remove_id is not None:
            session._undo_stack[-1]["removed_page"] = (remove_id, page)
            for sid in record_ids:
                session.transcript.pop(sid)
            session.feedback_log = [e for e in session.feedback_log if e.get("page_id") != remove_id]
        session.router, session.pages = trial.router, trial.pages
        session.page_order = trial.page_order
        session.writer_samples = trial.writer_samples
        for cid in removed:
            session.author_names.pop(cid, None)
            session.author_colors.pop(cid, None)
            session.custom_colors.discard(cid)
        session.feedback_log.append(dict(action="delete_page" if remove_id is not None else "rebuild",
                                         reroute=reroute, timestamp=time.time()))
    return report
