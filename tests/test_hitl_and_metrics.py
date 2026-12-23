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


def test_project_zip_export_load_and_new_with_reference(tmp_path: Path) -> None:
    """Verify portable client-side .topo.zip export/load and reference-prototype reuse."""
    sess = _build_synthetic_session(tmp_path)
    sess.project_name = "vol1_novel"
    sess.upload_dir = tmp_path / "uploads"
    app = create_app(session=sess, gt_path=tmp_path / "gt.json")
    client = TestClient(app)

    # Rename an author before exporting
    st0 = client.get("/api/state").json()
    aid0 = st0["authors"][0]["author_id"]
    client.post("/api/authors/rename", json={"author_id": aid0, "name": "高一主笔"})

    # 1. Export portable project .topo.zip
    r_exp = client.get("/api/project/export")
    assert r_exp.status_code == 200
    assert r_exp.headers["content-type"] == "application/zip"
    zip_bytes = r_exp.content
    assert len(zip_bytes) > 500

    # 2. Create blank new project WITHOUT reference zip -> cold start (0 authors, 0 pages)
    r_blank = client.post("/api/project/new", data={"project_name": "fresh_blank"})
    assert r_blank.status_code == 200
    assert r_blank.json()["state"]["project_name"] == "fresh_blank"
    assert r_blank.json()["state"]["num_authors"] == 0
    assert r_blank.json()["state"]["pages"] == []

    # 3. Create new project WITH reference zip -> inherits prototypes & nickname, 0 old pages
    r_ref = client.post(
        "/api/project/new",
        data={"project_name": "vol2_novel"},
        files={"reference_zip": ("vol1_novel.topo.zip", zip_bytes, "application/zip")},
    )
    assert r_ref.status_code == 200
    ref_state = r_ref.json()["state"]
    assert ref_state["project_name"] == "vol2_novel"
    assert ref_state["reference_project"] == "vol1_novel"
    assert ref_state["num_authors"] == 2
    assert ref_state["pages"] == []
    assert any(a["name"] == "高一主笔" for a in ref_state["authors"])

    # 4. Load original full project .topo.zip -> restores pages, images, spans & authors
    r_load = client.post(
        "/api/project/load",
        files={"file": ("vol1_novel.topo.zip", zip_bytes, "application/zip")},
    )
    assert r_load.status_code == 200
    loaded_state = r_load.json()["state"]
    assert loaded_state["project_name"] == "vol1_novel"
    assert len(loaded_state["pages"]) == 1
    assert loaded_state["num_authors"] == 2
    assert client.get("/api/pages/demo_p1/image").status_code == 200

