"""Synthetic regression tests with no checkpoint or private data dependency."""

import json

import cv2
import numpy as np
import pytest
import torch

from adapters.handwriting.augmentations import short_ink_patch
from adapters.handwriting.manuscript_noise import DEFECTS, perturb
from adapters.handwriting.schemas import AuthorSpan, TextPatchBox
from scripts.encoder_benchmark import (
    full_pairs,
    pure_windows,
    query_metrics,
    short_retrieval,
)
from scripts.encoder_report import summarize
from scripts.segmentation_study import Page
from scripts.train_style_encoder import HWDBLinePatchDataset


def ink():
    image = np.full((64, 256), 248, np.uint8)
    image[2:62, ::5] = 20
    return image


def test_native_scale_shortening():
    original = ink()
    patch = short_ink_patch(original, np.random.default_rng(42))
    assert 0 < (patch == 20).sum() < (original == 20).sum()
    assert set(np.unique(patch)) == {20, 248}
    assert np.array_equal(patch, short_ink_patch(original, np.random.default_rng(42)))
    blank = np.full_like(original, 255)
    assert np.array_equal(blank, short_ink_patch(blank, np.random.default_rng(2)))


@pytest.mark.parametrize("kind", DEFECTS)
def test_disturbances(kind):
    base = cv2.cvtColor(ink(), cv2.COLOR_GRAY2RGB)
    donor = np.roll(ink(), 2, axis=1)
    first = perturb(base, kind, np.random.default_rng(17), donor)
    assert first.shape == base.shape and first.dtype == np.uint8
    assert not np.array_equal(first, base)
    assert np.array_equal(first, perturb(base, kind, np.random.default_rng(17), donor))
    if kind in ("bleed", "neighbor"):
        with pytest.raises(ValueError):
            perturb(base, kind, np.random.default_rng(17))


def test_training_streams_and_eval_isolation(tmp_path):
    records = []
    for i in range(2):
        path = f"{i}.png"
        assert cv2.imwrite(str(tmp_path / path), np.roll(ink(), i, axis=1))
        records.append(json.dumps({"writer_id": str(i), "path": path}))
    (tmp_path / "manifest.jsonl").write_text("\n".join(records))
    ds = HWDBLinePatchDataset(tmp_path, short_prob=1, defect_prob=1, seed=77)
    a, label = ds[0]
    assert label == 0 and torch.equal(a, ds[0][0])
    ds.epoch[0] = 1
    assert not torch.equal(a, ds[0][0])
    base = HWDBLinePatchDataset(tmp_path, train=False)
    val = HWDBLinePatchDataset(tmp_path, train=False, short_prob=1, defect_prob=1)
    assert torch.equal(base[0][0], val[0][0])
    with pytest.raises(ValueError):
        HWDBLinePatchDataset(tmp_path, short_prob=1.1)


def test_verification_drops_mixed_and_padded():
    v = np.eye(3)
    patches = [
        TextPatchBox("a", 0, i, x, x + 256, 512) for i, x in enumerate((0, 128, 256))
    ]
    patches.append(TextPatchBox("a", 1, 0, 0, 64, 64))
    spans = [
        AuthorSpan("a", 0, 0, 256, 1, 1),
        AuthorSpan("a", 0, 256, 512, 2, 1),
        AuthorSpan("a", 1, 0, 64, 1, 1),
    ]
    p = Page(patches, v[[0, 2, 1, 0]], spans)
    rows = pure_windows([p], set(), {1: "a", 2: "b"})
    assert len(rows) == 3 and full_pairs(rows) is None
    assert short_retrieval(rows)["correct"] == 1
    across = full_pairs(rows, rows)
    assert across["positive"] == 2 and across["negative"] == 2 and across["auc"] == 1.0
    assert len(pure_windows([p], {1}, {2: "b"})) == 1
    assert full_pairs(pure_windows([p, p], set(), {1: "a", 2: "b"})) == across
    with pytest.raises(ValueError):
        query_metrics(v, np.arange(3), v[:2], np.arange(2))


def test_paired_report():
    def run(score):
        return {
            "manifest": "same",
            "books": {},
            "weights": "fixture",
            "synthetic": {
                "64": {"correct_by_writer": [score, score], "top1": score / 8}
            },
        }

    r = summarize([run(3), run(2), run(4)])["synthetic"]["64"]
    assert r["delta_pp"] == 25 and r["ci95"] == [25, 25]
    with pytest.raises(ValueError):
        summarize([run(3), run(2), {**run(4), "manifest": "other"}])


def test_dataset_worker_sees_epoch(tmp_path):
    path = tmp_path / "x.png"
    assert cv2.imwrite(str(path), ink())
    (tmp_path / "manifest.jsonl").write_text(
        json.dumps({"writer_id": "one", "path": path.name})
    )
    ds = HWDBLinePatchDataset(tmp_path, short_prob=0.3)
    loader = torch.utils.data.DataLoader(ds, num_workers=1, persistent_workers=True)
    for epoch in [0, 1, 2]:
        ds.epoch[0] = epoch
        assert torch.equal(next(iter(loader))[0][0], ds[0][0])
    with pytest.raises(ValueError, match="Donors"):
        HWDBLinePatchDataset(tmp_path, defect_prob=0.25)


def test_fixed_query_suite(tmp_path):
    from scripts.encoder_benchmark import synthetic

    class Dummy:
        def encode(self, images):
            # Only exercise pairing, donor selection and query counts here.
            return np.tile([1.0, 0.0], (len(images), 1))

    manifest = []
    for w in [0, 1]:
        for i in range(10):
            path = f"{w}_{i}.png"
            assert cv2.imwrite(str(tmp_path / path), ink())
            manifest.append(json.dumps({"path": path, "writer_id": w, "width": 256}))
    (tmp_path / "manifest.jsonl").write_text("\n".join(manifest))
    results = synthetic(Dummy(), tmp_path)
    assert set(results) == {"clean", "64", "128", "192", "v1", *DEFECTS}
    for item in results.values():
        assert item["correct_by_writer"] == [8, 0] and item["top1"] == 0.5
