"""Read-only segmentation study using a frozen set of TopoProto project archives."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment

from adapters.handwriting.graph_builder import aggregate_overlapping_patches, build_reading_order_graph
from adapters.handwriting.metrics import compute_diarization_metrics
from adapters.handwriting.schemas import TextPatchBox, AuthorSpan
from core import (DynamicPrototypeMemory, SpatioTemporalPrototypeRouter, TokenBatch,
                  robust_segment_embedding, segment_sequence_dp)
from core.memory import l2_normalize


@dataclass
class Page:
    patches: list
    z: np.ndarray
    truth: list


def load(path):
    blob = path.read_bytes()
    with ZipFile(io.BytesIO(blob)) as z:
        doc = json.loads(z.read("project.json"))
        bg = {int(i) for i, name in doc["author_names"].items() if name.strip() == "背景印刷"}
        pages = []
        with np.load(io.BytesIO(z.read("embeddings.npz")), allow_pickle=False) as emb:
            for g in doc["pages"]:
                pid = g["page_id"]
                patches = [TextPatchBox(page_id=pid, **p) for p in g["patches"]]
                truth = [AuthorSpan(page_id=pid, **s) for s in g["spans"]]
                x = emb[pid]
                if x.shape != (len(patches), 512) or not np.isfinite(x).all() or not patches:
                    raise ValueError(f"Invalid features: {pid}")
                if {p.line_idx for p in patches} != {s.line_idx for s in truth}:
                    raise ValueError(f"Line mismatch: {pid}")
                pages.append(Page(patches, x, truth))
    if [doc["params"][k] for k in ("target_height","window_width","stride")] != [64,256,64]:
        raise ValueError("Inconsistent patch geometry")
    return pages, bg, dict(sha256=hashlib.sha256(blob).hexdigest(), encoder=doc["encoder"],
                           pages=len(pages), windows=sum(len(p.patches) for p in pages),
                           regions=sum(len(p.truth) for p in pages),
                           print_regions=sum(s.author_id in bg for p in pages for s in p.truth))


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


def split(x, lines, mode, value, minimum=4):
    if mode == "global":
        return segment_sequence_dp(x, value, 4)
    if mode == "topo":
        return weighted_dp(x, lines, 2.2, value)
    cuts = np.r_[0, np.flatnonzero(lines[1:] != lines[:-1])+1, len(x)]
    out = []
    for lo, hi in zip(cuts, cuts[1:]):
        if mode == "whole":
            out.append((lo, hi))
        else:
            out.extend((lo+i, lo+j) for i, j in segment_sequence_dp(x[lo:hi], value, minimum))
    return out


def memory():
    return DynamicPrototypeMemory(ema_decay=.9, sub_prototype_threshold=.78, max_prototypes_per_class=4)


class Bank:
    """Online matching. New classes require the same nearest-similarity threshold."""
    def __init__(self, matcher, threshold):
        self.kind, self.threshold = matcher, threshold
        self.mem = memory()
        self.vectors, self.labels = [], []

    def add(self, v):
        if self.kind == "multi":
            ids, sims = self.mem.match(v)
            if ids[0] < 0 or sims[0] < self.threshold:
                return self.mem.create_class(v)
            cid = int(ids[0])
            self.mem.update_class(cid, v)
            return cid
        cid = -1
        if self.vectors:
            mat = np.stack(self.vectors)
            if self.kind == "center":
                mat = l2_normalize(mat)
            sim = mat @ v
            nearest = int(sim.argmax())
            if sim[nearest] >= self.threshold:
                if self.kind == "knn3":
                    top = np.argsort(-sim, kind="stable")[:3]
                    votes = [self.labels[i] for i in top if sim[i] >= self.threshold]
                    cid = Counter(votes).most_common(1)[0][0]
                else:
                    cid = self.labels[nearest]
        if cid < 0:
            cid = max(self.labels, default=-1)+1
        if self.kind == "center" and cid < len(self.vectors):
            self.vectors[cid] = self.vectors[cid] + v
        else:
            self.vectors.append(v)
            self.labels.append(cid)
        return cid


def original(pages, threshold, mode):
    router = SpatioTemporalPrototypeRouter(routing_mode=mode, memory=memory(), novelty_threshold=threshold,
        min_novel_run=3, novel_cohesion_threshold=.55, smooth_alpha=.6, smooth_iters=2,
        switch_penalty=2.2, min_segment_len=4)
    preds = []
    for p in pages:
        out = router.route(TokenBatch(p.z, *build_reading_order_graph(p.patches)))
        preds.append(aggregate_overlapping_patches(p.patches, out.labels, out.confidences, 64))
    return preds


def prepare(p, mode, value, minimum=4):
    x = l2_normalize(p.z)
    lines = np.array([t.line_idx for t in p.patches])
    segments = split(x, lines, mode, value, minimum)
    conf = np.empty(len(x), np.float32)
    items = []
    for a,b in segments:
        v = robust_segment_embedding(x[a:b], keep_ratio=.70)
        conf[a:b] = np.clip(x[a:b] @ v, 0., 1.)
        items.append((a,b,v))
    return items, conf


def route(pages, prepared, threshold, matcher):
    bank = Bank(matcher, threshold)
    preds = []
    for page, (items, conf) in zip(pages, prepared):
        labels = np.empty(len(conf), int)
        for a,b,v in items:
            labels[a:b] = bank.add(v)
        preds.append(aggregate_overlapping_patches(page.patches, labels, conf, 64))
    return preds


def boundaries(spans):
    return [s.x_start for prev,s in zip(spans, spans[1:]) if s.author_id != prev.author_id]


def score(pages, predictions, bg):
    y, pred, tp, fp, fn = [], [], 0, 0, 0
    counts = []
    for p, guessed in zip(pages, predictions, strict=True):
        gt, auto = defaultdict(list), defaultdict(list)
        for s in p.truth:
            gt[s.line_idx].append(s)
        for s in guessed:
            auto[s.line_idx].append(s)
        if gt.keys() != auto.keys():
            raise ValueError("Missing predicted lines")
        for line, spans in gt.items():
            other = auto[line]
            if any(s.author_id in bg for s in spans):
                if not all(s.author_id in bg for s in spans):
                    raise ValueError("Mixed print/handwriting requires an explicit mask")
                continue
            if spans[-1].x_end != other[-1].x_end:
                raise ValueError("Line length mismatch")
            xs = np.arange(8., spans[-1].x_end, 16.)
            for x in xs if len(xs) else [spans[-1].x_end / 2]:
                y.append(next(s.author_id for s in spans if s.x_start <= x < s.x_end))
                pred.append(next(s.author_id for s in other if s.x_start <= x < s.x_end))
            truth, found = boundaries(spans), boundaries(other)
            i = j = 0
            while i < len(truth) and j < len(found):
                if abs(truth[i]-found[j]) <= 64:
                    tp += 1
                    i += 1
                    j += 1
                elif truth[i] < found[j]:
                    fn += 1
                    i += 1
                else:
                    fp += 1
                    j += 1
            fn += len(truth)-i
            fp += len(found)-j
        counts.append(len(y))
    metrics = compute_diarization_metrics(y,pred)
    _, a = np.unique(y,return_inverse=True)
    _, b = np.unique(pred,return_inverse=True)
    table = np.zeros((a.max()+1,b.max()+1),int)
    np.add.at(table,(a,b),1)
    rows, cols = linear_sum_assignment(-table)
    mapping = np.full(table.shape[1], -1)
    mapping[cols] = rows
    ok = mapping[b] == a
    per_page = [round(float(part.mean()),6) if len(part) else None for part in np.split(ok,counts[:-1])]
    return dict(metrics, correct=int(ok.sum()), tp=tp, fp=fp, fn=fn, per_page=per_page)


def configs():
    yield "S0", "token", 0.
    yield "S1", "global", 2.2
    for v in (.25,.55,1.1,1.65,3.3):
        yield f"S2-{v}", "global", v
    yield "S3", "line", 2.2
    yield "S4", "whole", 0.
    for v in (0.,.25,.55,1.1,1.65):
        yield f"S5-{v}", "topo", v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/4e/ablation"))
    root = parser.parse_args().root
    results, manifest = [], {}
    for path in sorted((root/"input").glob("*.zip")):
        pages, bg, meta = load(path)
        manifest[path.stem] = meta
        print(path.stem, meta, flush=True)
        if len({m["encoder"] for m in manifest.values()}) != 1:
            raise ValueError("Inconsistent encoder")
        for code, mode, value in configs():
            prepared = [prepare(p,mode,value) for p in pages] if mode != "token" else None
            for threshold in (.4,.52,.64):
                for matcher in (["multi"] if mode == "token" else ["multi","center","nn1","knn3"]):
                    if prepared is None:
                        guessed = original(pages,threshold,"token")
                    else:
                        guessed = route(pages,prepared,threshold,matcher)
                    if code == "S1" and matcher == "multi":
                        assert guessed == original(pages,threshold,"segment"), "Baseline parity failed"
                    stats = score(pages, guessed, bg)
                    results.append(dict(book=path.stem, code=code, mode=mode, penalty=value,
                                        threshold=threshold,matcher=matcher,**stats))
        for minimum in (2, 3, 4):
            for penalty in (.25, .55, 1.1, 2.2):
                if minimum == 4 and penalty == 2.2:
                    continue  # already S3
                prep = [prepare(p, "line", penalty, minimum) for p in pages]
                stats = score(pages, route(pages, prep, .52, "multi"), bg)
                results.append(dict(book=path.stem, code=f"extra-m{minimum}-{penalty}", mode="line",
                                    penalty=penalty, threshold=.52, matcher="multi", **stats))
    if not results:
        raise ValueError("Place frozen project ZIPs in <root>/input")
    for name, data in [("manifest",manifest),("results",results)]:
        (root/f"{name}.json").write_text(json.dumps(data,ensure_ascii=False,indent=2))
    with (root/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    from scripts.segmentation_report import report
    report(root)
    print(len(results), "evaluations")


if __name__ == "__main__":
    main()
