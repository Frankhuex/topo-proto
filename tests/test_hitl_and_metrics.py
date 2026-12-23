"""Unit tests for quantitative diarization metrics and the FastAPI HITL Studio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from adapters.handwriting.metrics import (
    compute_diarization_metrics,
    evaluate_spans_against_gt,
)
from adapters.handwriting.schemas import (
    AuthorSpan,
    PageDetectionResult,
    TextLineBox,
    TextPatchBox,
)
from app.server import create_app
from app.session import HITLSession, PageState


def test_diarization_metrics_permutation_invariance() -> None:
    y_true = [0, 0, 0, 1, 1, 1, 2, 2]
    # Permuted cluster IDs (0->5, 1->2, 2->9) should achieve perfect ARI/NMI/Acc=1.0
    y_pred = [5, 5, 5, 2, 2, 2, 9, 9]
    m = compute_diarization_metrics(y_true, y_pred)
    assert m["ari"] == 1.0
    assert m["nmi"] == 1.0
    assert m["hungarian_acc"] == 1.0
    assert m["dir"] == 0.0
    assert m["k_error"] == 0


def test_evaluate_spans_against_gt_midline_boundary() -> None:
    gt = [
        AuthorSpan("p1", 0, 0.0, 320.0, author_id=0, confidence=1.0),
        AuthorSpan("p1", 0, 320.0, 640.0, author_id=1, confidence=1.0),
    ]
    pred_exact = [
        AuthorSpan("p1", 0, 0.0, 320.0, author_id=7, confidence=0.9),
        AuthorSpan("p1", 0, 320.0, 640.0, author_id=3, confidence=0.9),
    ]
    m_exact = evaluate_spans_against_gt(pred_exact, gt, sample_step=16.0)
    assert m_exact["dir"] == 0.0
    assert m_exact["ari"] == 1.0

    # Shifted boundary should incur non-zero DiR
    pred_shifted = [
        AuthorSpan("p1", 0, 0.0, 480.0, author_id=7, confidence=0.9),
        AuthorSpan("p1", 0, 480.0, 640.0, author_id=3, confidence=0.9),
    ]
    m_shift = evaluate_spans_against_gt(pred_shifted, gt, sample_step=16.0)
    assert 0.20 <= m_shift["dir"] <= 0.30


def _build_synthetic_session(tmp_path: Path) -> HITLSession:
    img_path = tmp_path / "demo_p1.png"
    Image.new("RGB", (640, 240), color=(250, 250, 250)).save(img_path)

    rng = np.random.default_rng(11)
    q, _ = np.linalg.qr(rng.normal(size=(32, 32)).astype(np.float32))
    a0, a1 = q[0], q[1]

    def jit(v: np.ndarray) -> np.ndarray:
        x = v + rng.normal(scale=0.04, size=v.shape).astype(np.float32)
        return x / np.linalg.norm(x)

    patches = [
        TextPatchBox("demo_p1", 0, i, i * 64.0, i * 64.0 + 256.0, 640.0)
        for i in range(7)
    ] + [
        TextPatchBox("demo_p1", 1, i, i * 64.0, i * 64.0 + 256.0, 640.0)
        for i in range(7)
    ]
    embs = np.stack([jit(a0) for _ in range(7)] + [jit(a1) for _ in range(7)], axis=0)

    det = PageDetectionResult(
        page_id="demo_p1",
        image_width=640,
        image_height=240,
        lines=[
            TextLineBox("demo_p1", 0, [(20, 40), (620, 40), (620, 90), (20, 90)], (20, 40, 620, 90)),
            TextLineBox("demo_p1", 1, [(20, 130), (620, 130), (620, 180), (20, 180)], (20, 130, 620, 180)),
        ],
    )

    sess = HITLSession(
        checkpoint_path=None,
        routing_mode="segment",
        novelty_threshold=0.55,
        switch_penalty=1.4,
        min_segment_len=3,
    )
    sess.encoder_label = "synthetic:test"
    sess.pages["demo_p1"] = PageState(
        page_id="demo_p1",
        image_path=img_path,
        image_width=640,
        image_height=240,
        det_result=det,
        patches=patches,
        embeddings=embs,
        line_widths={0: 640.0, 1: 640.0},
    )
    sess.page_order = ["demo_p1"]
    sess.reroute_all(reset_feedback=True)
    return sess


def test_hitl_fastapi_workflow_merge_reassign_and_export(tmp_path: Path) -> None:
    sess = _build_synthetic_session(tmp_path)
    gt_out = tmp_path / "gt.json"
    app = create_app(session=sess, gt_path=gt_out)
    client = TestClient(app)

    assert client.get("/health").json()["num_authors"] == 2
    assert client.get("/").status_code == 200
    assert client.get("/api/pages/demo_p1/image").status_code == 200

    page_data = client.get("/api/pages/demo_p1").json()
    assert len(page_data["spans"]) == 2
    a0_id = page_data["spans"][0]["author_id"]
    a1_id = page_data["spans"][1]["author_id"]
    assert a0_id != a1_id

    # Rename author
    r_ren = client.post("/api/authors/rename", json={"author_id": a0_id, "name": "主笔甲"})
    assert r_ren.status_code == 200
    assert any(a["name"] == "主笔甲" for a in r_ren.json()["authors"])

    # Reassign span 1 to author 0
    r_reas = client.post(
        "/api/feedback/reassign",
        json={"page_id": "demo_p1", "span_idx": 1, "target_author_id": a0_id},
    )
    assert r_reas.status_code == 200
    assert r_reas.json()["state"]["hitl_clicks"] == 1

    # Merge a1 into a0, then Undo to verify mistaken merge recovery
    r_merge = client.post(
        "/api/feedback/merge",
        json={"source_id": a1_id, "target_id": a0_id},
    )
    assert r_merge.status_code == 200
    assert r_merge.json()["state"]["num_authors"] == 1
    assert r_merge.json()["state"]["hitl_clicks"] == 2
    assert r_merge.json()["state"]["can_undo"] is True

    r_undo = client.post("/api/feedback/undo")
    assert r_undo.status_code == 200
    assert r_undo.json()["result"]["undone"] is True
    assert r_undo.json()["state"]["num_authors"] == 2
    assert r_undo.json()["state"]["hitl_clicks"] == 1

    # Re-apply merge so export verifies merged state
    client.post("/api/feedback/merge", json={"source_id": a1_id, "target_id": a0_id})

    # Export MLLM JSON & Ground Truth JSON
    mllm = client.get("/api/export/mllm?ocr=0").json()
    assert mllm["schema"] == "topo-proto.mllm-identity-middleware.v1"
    assert len(mllm["records"]) == 2

    gt_res = client.post("/api/export/ground_truth").json()
    assert gt_res["num_spans"] == 2
    assert gt_out.exists()
