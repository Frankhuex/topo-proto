"""Frozen Step 5 verification and downstream probes. Only aggregate metrics leave memory."""

import argparse
import hashlib
import io
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from adapters.handwriting.augmentations import HandwritingStyleAugment
from adapters.handwriting.detector import slice_line_into_patches, unwarp_line_polygon
from adapters.handwriting.manuscript_noise import DEFECTS, perturb
from adapters.handwriting.style_model import TrainedStyleEncoder
from scripts import segmentation_study as study
from scripts.train_style_encoder import HWDBLinePatchDataset, evaluate_unseen_writers
from utils.resource_guard import configure_runtime, get_dataloader_kwargs

BOOKS = {
    "math": "ablation/input/数学2-v7.zip",
    "biology": "ablation/input/生物节选-v3.zip",
    "vx": "ablation/input/薇茜-v2.zip",
    "dove": "ablation/input/道夫-v2.zip",
    "wzy": "wzy/v2.zip",
}
PAIR = ("直升机", "真爱困")
SNAPSHOT = (
    Path(__file__).resolve().parents[1] / "doc/thesis_materials/step5/snapshots.json"
)


def verify_book_inputs(root: Path):
    """The signature locations and background labels refer to these exact versions."""
    expected = json.loads(SNAPSHOT.read_text())
    for name, relative in BOOKS.items():
        path = root / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[name]:
            raise ValueError(f"Unexpected book version: {path.name}")


def verification(same, sims):
    if not same.any() or same.all():
        return None
    fpr, tpr, _ = roc_curve(same, sims)
    i = np.argmin(np.abs(1 - tpr - fpr))
    return {
        "positive": int(same.sum()),
        "negative": int((~same).sum()),
        "auc": round(float(roc_auc_score(same, sims)), 6),
        "eer": round(float((1 - tpr[i] + fpr[i]) / 2), 6),
        "same_cos": round(float(sims[same].mean()), 6),
        "different_cos": round(float(sims[~same].mean()), 6),
    }


def query_metrics(queries, labels, gallery, enrolled):
    scores = queries @ gallery.T
    same = np.equal.outer(labels, enrolled)
    result = verification(same.ravel(), scores.ravel())
    if result is None or not same.any(axis=1).all():
        raise ValueError("Every query must have a positive and negative reference")
    ok = labels == enrolled[scores.argmax(axis=1)]
    return {
        **result,
        "queries": len(labels),
        "correct": int(ok.sum()),
        "top1": round(float(ok.mean()), 6),
    }


def synthetic(encoder, root):
    """Two references and eight independent line queries per held-out writer."""
    rng = np.random.default_rng(42)
    pool = defaultdict(list)
    for line in (root / "manifest.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d["width"] >= 256:
            pool[d["writer_id"]].append(d["path"])
    refs, queries = [], []
    if len(pool) < 2 or any(len(paths) < 10 for paths in pool.values()):
        raise ValueError("Expected at least two writers with ten full lines each")
    for w in sorted(pool):
        for i, p in enumerate(rng.choice(pool[w], 10, replace=False)):
            g = cv2.imread(str(root / p), cv2.IMREAD_GRAYSCALE)
            if g is None or g.shape[1] < 256 or g.shape[0] != 64:
                raise ValueError(f"Invalid HWDB line: {p}")
            start = (g.shape[1] - 256) // 2
            (refs if i < 2 else queries).append(g[:, start : start + 256])
    writers = np.arange(len(pool))
    labels = writers.repeat(8)

    def rgb(g):
        return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)

    gallery = encoder.encode([rgb(g) for g in refs])
    result = {}

    def measure(name, images):
        q = encoder.encode(images)
        result[name] = query_metrics(q, labels, gallery, writers.repeat(2))
        hits = writers.repeat(2)[(q @ gallery.T).argmax(axis=1)] == labels
        result[name]["correct_by_writer"] = (
            hits.reshape(len(pool), 8).sum(axis=1).tolist()
        )

    measure("clean", [rgb(g) for g in queries])
    for width in (64, 128, 192):
        measure(
            str(width),
            [
                rgb(
                    np.pad(
                        g[:, :width], ((0, 0), (0, 256 - width)), constant_values=255
                    )
                )
                for g in queries
            ],
        )
    measure("v1", [HandwritingStyleAugment()(g, rng) for g in queries])
    for i, kind in enumerate(DEFECTS):
        noise_rng = np.random.default_rng(100 + i)
        measure(
            kind,
            [
                perturb(rgb(g), kind, noise_rng, queries[(j + 8) % len(queries)])
                for j, g in enumerate(queries)
            ],
        )
    return result


def read_book(path):
    """Reconstruct every crop, retaining detection geometry but discarding stored features."""
    pages, bg, meta = study.load(path)
    with ZipFile(path) as z:
        doc = json.loads(z.read("project.json"))
        names = {int(k): v for k, v in doc["author_names"].items()}
        crops = []
        for data, p in zip(doc["pages"], pages, strict=True):
            with Image.open(
                io.BytesIO(z.read("images/" + data["image_filename"]))
            ) as im:
                image = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            boxes = []
            batch = []
            for line in data["det_lines"]:
                strip = unwarp_line_polygon(image, line["polygon"], target_height=64)
                segments, patches = slice_line_into_patches(
                    strip, data["page_id"], line["line_idx"]
                )
                boxes.extend(segments)
                batch.extend(patches)
            for a, b in zip(boxes, p.patches, strict=True):
                if (a.line_idx, a.x_start, a.x_end, a.line_width) != (
                    b.line_idx,
                    b.x_start,
                    b.x_end,
                    b.line_width,
                ):
                    raise ValueError(f"Crop geometry mismatch in {path.name}")
            crops.append(batch)
    return pages, bg, meta["sha256"], names, crops


def pure_windows(pages, bg, names):
    """Drop mixed windows. Return page, line, writer, native width and embedding."""
    rows = []
    for idx, p in enumerate(pages):
        for box, feature in zip(p.patches, p.z, strict=True):
            spans = [
                s
                for s in p.truth
                if s.line_idx == box.line_idx
                and s.x_start <= box.x_start
                and box.x_end <= s.x_end
            ]
            if len(spans) == 1 and spans[0].author_id not in bg:
                rows.append(
                    (
                        idx,
                        box.line_idx,
                        names[spans[0].author_id],
                        box.x_end - box.x_start,
                        feature,
                    )
                )
    return rows


def full_pairs(rows, other=None, pair_only=False):
    """Sample all cross-page or cross-book pairs, excluding padded patches."""

    def unpack(source):
        selected = [
            r for r in source if r[3] == 256 and (not pair_only or r[2] in PAIR)
        ]
        if not selected:
            return None
        pg, _, labels, _, x = zip(*selected)
        return np.array(pg), np.asarray(labels), np.stack(x)

    left = unpack(rows)
    right = unpack(other) if other is not None else left
    if left is None or right is None:
        return None
    pg, y, x = left
    pg2, y2, x2 = right
    sims = x @ x2.T
    mask = (
        np.triu(np.not_equal.outer(pg, pg2))
        if other is None
        else np.ones(sims.shape, bool)
    )
    return verification(np.equal.outer(y, y2)[mask], sims[mask])


def short_retrieval(rows, signature=False):
    """Known-writer check with only full-width body windows as references."""
    ref = [r for r in rows if r[3] == 256]
    enrolled = {r[2] for r in ref}
    short = [
        r
        for r in rows
        if r[3] < 256 and (not signature or (r[0] == 1 and 19 <= r[1] <= 26))
    ]
    queries = [r for r in short if r[2] in enrolled]
    result = {"available": len(short), "enrolled": len(queries)}
    if queries and len(enrolled) > 1:
        result.update(
            query_metrics(
                np.stack([r[4] for r in queries]),
                np.array([r[2] for r in queries]),
                np.stack([r[4] for r in ref]),
                np.array([r[2] for r in ref]),
            )
        )
    return result


def manuscripts(encoder, root):
    all_rows = {}
    result = {}
    for name, relative in BOOKS.items():
        pages, bg, digest, names, crops = read_book(root / relative)
        for p, images in zip(pages, crops, strict=True):
            p.z = encoder.encode(images)
        rows = pure_windows(pages, bg, names)
        all_rows[name] = rows
        baseline = study.score(pages, study.original(pages, 0.52, "segment"), bg)
        result[name] = {
            "sha256": digest,
            "cross_page": full_pairs(rows),
            "hard_pair": full_pairs(rows, pair_only=True),
            "short": short_retrieval(rows),
            "routing": baseline,
        }
        if name == "wzy":
            result[name]["signature"] = short_retrieval(rows, True)
    across = {}
    for a, b in combinations(BOOKS, 2):
        metrics = full_pairs(all_rows[a], all_rows[b])
        if metrics:
            across[a + "-" + b] = metrics
    return {"books": result, "cross_book": across}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--hwdb", type=Path, default=Path("data/casia_hwdb/processed/test")
    )
    parser.add_argument("--books", type=Path, default=Path("outputs/4e"))
    args = parser.parse_args()
    verify_book_inputs(args.books)
    cfg = configure_runtime()
    cv2.setNumThreads(1)
    enc = TrainedStyleEncoder(args.checkpoint, device=cfg.device)
    try:
        ds = HWDBLinePatchDataset(args.hwdb, train=False)
        val = DataLoader(
            ds, batch_size=64, shuffle=False, **get_dataloader_kwargs(num_workers=2)
        )
        report = {
            "weights": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "manifest": hashlib.sha256(
                (args.hwdb / "manifest.jsonl").read_bytes()
            ).hexdigest(),
            "hwdb": evaluate_unseen_writers(enc.model, val, enc.device, cfg.amp_dtype),
            "synthetic": synthetic(enc, args.hwdb),
            **manuscripts(enc, args.books),
        }
    finally:
        enc.unload()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output, report["hwdb"])


if __name__ == "__main__":
    main()
