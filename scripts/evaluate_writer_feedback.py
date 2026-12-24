"""Held-out second page and two-page cold start from cached features of a verified ZIP."""
import argparse
import copy
import hashlib
import json
import tempfile
from pathlib import Path

from adapters.handwriting.metrics import evaluate_spans_against_gt
from app import writer_memory as wm
from app.session import HITLSession
from core import robust_segment_embedding


def evaluate(blob):
    with tempfile.TemporaryDirectory() as folder:
        session = HITLSession(upload_dir=Path(folder))
        session.load_project_zip(blob)
        ids = session.page_order[:2]
        if len(ids) != 2:
            raise ValueError("需要两页已核实的标注")
        session.page_order = ids
        session.pages = {pid: session.pages[pid] for pid in ids}
        truth = copy.deepcopy([session.pages[pid].spans for pid in ids])
        for p in session.pages.values():
            p.spans = []
            p.manual_overrides.clear()
            p.edited_lines.clear()
            p.labels.fill(-1)
            p.confidences.fill(0)
        session.author_names.clear()
        session.feedback_log.clear()
        session.writer_samples = None
        session.router = session._build_router()
        results = {"sha256": hashlib.sha256(blob).hexdigest(),
                   "regions": [len(t) for t in truth], "reference": session.reference_project}

        def score(pages, expected):
            spans = [sp for p in pages for sp in p.spans]
            gt = [sp for group in expected for sp in group]
            if not gt or {(s.page_id, s.line_idx) for s in spans} != {(s.page_id, s.line_idx) for s in gt}:
                raise ValueError("预测与真值的检测行不一致")
            return evaluate_spans_against_gt(spans, gt)

        # Reproduce the original online routing on private copies.
        baseline = {}
        online = session._build_router()
        for pid in ids:
            page = copy.copy(session.pages[pid])
            router = copy.copy(online)
            for key, value in page.routing_params.items():
                setattr(router, key, value)
            session._route_single_page(page, router=router)
            baseline[pid] = page
            if pid == ids[0]:
                legacy = copy.deepcopy(router.memory)
        results["two_pages"] = score(baseline.values(), truth)
        results["p2_online"] = score([baseline[ids[1]]], truth[1:])
        first = baseline[ids[0]]
        session.pages[ids[0]] = first
        wm.replay(session)

        def held_out():
            pred = wm.predict(session, ids[1:], session.router.memory)
            return score(pred.values(), truth[1:])

        results["p2_auto_replay"] = held_out()
        # Replay legacy additive feedback only when the first page has exact
        # matching region boundaries and its identities are known from the seed.
        targets = {wm.key(sp): sp.author_id for sp in truth[0]}
        if (set(targets) == {wm.key(sp) for sp in first.spans}
                and set(targets.values()) <= set(session._build_router().memory.class_ids)):
            additive_all = copy.deepcopy(legacy)
            for sp in first.spans:
                target = targets[wm.key(sp)]
                idx = [i for i, patch in enumerate(first.patches)
                       if patch.line_idx == sp.line_idx and patch.x_end > sp.x_start
                       and patch.x_start < sp.x_end]
                if idx:
                    pooled = robust_segment_embedding(first.embeddings[idx], keep_ratio=0.75)
                    additive_all.update_class(target, pooled)
                    if target != sp.author_id:
                        legacy.update_class(target, pooled)
            results["p2_additive_all"] = score(wm.predict(session, ids[1:], additive_all).values(), truth[1:])
            results["p2_additive"] = score(wm.predict(session, ids[1:], legacy).values(), truth[1:])
        first.spans = truth[0]
        wm.confirm(session, ids[0])
        results["p2_corrected"] = held_out()
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(evaluate(parser.parse_args().archive.read_bytes()), indent=2, ensure_ascii=False))
