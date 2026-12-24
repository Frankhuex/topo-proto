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



def test_page_name_and_local_boundary_workflow(tmp_path: Path) -> None:
    sess = _build_synthetic_session(tmp_path)
    sess.upload_dir = tmp_path / "uploads"
    client = TestClient(create_app(session=sess))
    path = "/api/pages/demo_p1"
    for invalid in (" ", "../x", "x" * 121):
        assert client.post(path + "/rename", json={"name": invalid}).status_code == 400
    assert not sess.serialize_state()["can_undo"]
    client.post(path + "/rename", json={"name": " 第一页 "})
    assert sess.serialize_page("demo_p1")["display_name"] == "第一页"
    sess.undo_last_action()
    assert sess.serialize_page("demo_p1")["display_name"] == "demo_p1"
    sess.rename_page("demo_p1", "第一页")
    first, second = sess.pages["demo_p1"].spans
    a, b = first.author_id, second.author_id

    def edit(action, status=200, **params):
        res = client.post(path + "/boundary", json=dict(span_idx=0, action=action, **params))
        assert res.status_code == status, res.text
        if status == 200:
            return res.json()["page"]["spans"]

    edit("move", 400, x=200)
    edit("split", 400, x=0, target_author_id=b)
    edit("split", 400, x=200, target_author_id=a)
    spans = edit("split", x=250, target_author_id=b)
    assert len(spans) == 3 and spans[1]["author_id"] == b
    edit("move", 400, x=640)
    spans = edit("move", x=320)
    assert spans[0]["x_end"] == spans[1]["x_start"] == 320
    assert spans[0]["polygon"][1] == spans[1]["polygon"][0] == [320, 40]
    assert sess.export_mllm_json()["records"][0]["author_id"] == a
    sess.load_project_zip(sess.export_project_zip())
    assert sess.serialize_state()["pages"][0]["display_name"] == "第一页"
    sess._route_single_page(sess.pages["demo_p1"], update_memory=False)
    assert sess.serialize_page("demo_p1")["spans"][0]["x_end"] == 320
    merged = edit("merge", keep="right")
    assert len(merged) == 2 and merged[0]["author_id"] == b
    assert sess.router.memory.num_classes == 2
    sess.undo_last_action()
    assert sess.serialize_page("demo_p1")["spans"][:2] == spans[:2]


def test_same_upload_names_are_independent(tmp_path, monkeypatch):
    sess = _build_synthetic_session(tmp_path)
    sess.upload_dir = tmp_path / "uploads"
    monkeypatch.setattr("app.session.OfflineLineDetector", lambda: None)
    monkeypatch.setattr(sess, "_prepare_page_patches", lambda p, d: (
        PageDetectionResult(p.stem, 100, 100, []), [], [], {}
    ))
    monkeypatch.setattr(sess, "_extract_features_and_unload",
                        lambda data: {k: np.empty((0, 32)) for k in data})
    p, q = [sess.add_uploaded_page("同名.png", data) for data in (b"one", b"two")]
    assert p != q and sess.pages[p].image_path.read_bytes() == b"one"
    assert sess.pages[q].display_name == "同名 (2)"
    client = TestClient(create_app(session=sess))
    assert client.post(f"/api/pages/{q}/rename", json={"name": "同名"}).status_code == 400


def test_split_new_author_is_one_undoable_edit(tmp_path: Path) -> None:
    sess = _build_synthetic_session(tmp_path)
    page = sess.pages["demo_p1"]
    sess.edit_boundary("demo_p1", 0, "split", x=620, create_new=True)
    assert sess.router.memory.num_classes == 3
    assert page.spans[1].author_id != page.spans[0].author_id
    sess.undo_last_action()
    assert sess.router.memory.num_classes == 2
    assert len(page.spans) == 2 and not page.edited_lines


def test_studio_stylesheet_is_css(tmp_path: Path) -> None:
    client = TestClient(create_app(session=_build_synthetic_session(tmp_path)))
    css = client.get("/studio.css")
    assert css.status_code == 200
    assert css.headers["content-type"].startswith("text/css")
    assert "<html" not in css.text.lower()
    assert "#viewport" in css.text and "#add.dragging" in css.text


def test_page_reroute_scopes_preservation_and_undo(tmp_path: Path) -> None:
    import copy

    sess = _build_synthetic_session(tmp_path)
    sess.upload_dir = tmp_path / "uploads"
    pid = "demo_p1"
    for other in ("before", "after"):
        clone = copy.deepcopy(sess.pages[pid])
        clone.page_id = other
        sess.pages[other] = clone
    sess.page_order = ["before", pid, "after"]
    client = TestClient(create_app(session=sess))
    endpoint = f"/api/pages/{pid}/reroute"
    params = dict(routing_mode="token", novelty_threshold=0.45, switch_penalty=2, min_segment_len=5)
    first, second = sess.pages[pid].spans
    sess.rename_author(first.author_id, "甲")
    sess.edit_boundary(pid, 0, "split", x=241, target_author_id=second.author_id)
    memory = sess.router.memory.to_dict()
    original = {p: sess.serialize_page(p) for p in sess.page_order}
    assert client.post(endpoint, json=dict(params, scope="bad")).status_code == 422
    res = client.post(endpoint, json=params).json()
    assert res["page"]["routing_params"] == params
    assert res["page"]["spans"][:2] == original[pid]["spans"][:2]
    assert res["state"]["routing_mode"] == "segment"
    assert sess.router.memory.to_dict() == memory
    for other in ("before", "after"):
        assert sess.serialize_page(other) == original[other]
    sess.undo_last_action()
    assert sess.serialize_page(pid) == original[pid]
    client.post(endpoint, json=dict(params, scope="following", preserve=False)).raise_for_status()
    assert not sess.pages[pid].edited_lines and len(sess.pages[pid].spans) == 2
    assert sess.pages["after"].routing_params == params
    assert sess.serialize_page("before") == original["before"]
    sess.load_project_zip(sess.export_project_zip())
    assert sess.pages[pid].routing_params == params and not sess.pages["before"].routing_params
    assert sess.author_names[first.author_id] == "甲"
    client.post(endpoint, json=dict(params, scope="all")).raise_for_status()
    assert all(p.routing_params == params for p in sess.pages.values())


def test_versioned_scan_cache(tmp_path: Path) -> None:
    sess = _build_synthetic_session(tmp_path)
    client = TestClient(create_app(session=sess))
    path = "/api/pages/demo_p1"
    version = client.get(path).json()["image_version"]
    assert version == client.get("/api/state").json()["pages"][0]["image_version"]
    sess.rename_page("demo_p1", "测试页")
    assert client.get(path).json()["image_version"] == version
    image = client.get(path + "/image", params={"v": version})
    assert "private" in image.headers["cache-control"] and "immutable" in image.headers["cache-control"]
    assert "no-cache" in client.get(path + "/image?v=old").headers["cache-control"]
    Image.new("RGB", (640, 240), "black").save(sess.pages["demo_p1"].image_path)
    sess.upload_dir = tmp_path
    sess.load_project_zip(sess.export_project_zip())
    assert client.get(path).json()["image_version"] != version


def test_reroute_preserves_reassignment_and_registers_new_writer(tmp_path: Path) -> None:
    sess = _build_synthetic_session(tmp_path)
    pid = "demo_p1"
    st = sess.pages[pid]
    dest = st.spans[1].author_id
    sess.reassign_span(pid, 0, target_author_id=dest)
    before = sess.serialize_page(pid)["spans"][0]
    st.embeddings[7:] *= -1  # unseen writer on the unedited second line
    sess.reroute_pages(pid, "page", True, "segment", 0.8, 2.2, 3)
    assert sess.serialize_page(pid)["spans"][0] == before
    assert all(s.author_id in sess.router.memory.class_ids for s in sess.pages[pid].spans)
    assert sess.router.memory.num_classes > 2
    sess.undo_last_action()
    assert sess.router.memory.num_classes == 2


def test_manuscript_roundtrip(tmp_path, monkeypatch):
    sess = _build_synthetic_session(tmp_path)
    client = TestClient(create_app(session=sess, cloud_dir=tmp_path / "cloud"))
    monkeypatch.setattr("rapidocr_onnxruntime.RapidOCR",
                        lambda **kw: lambda crop, **opts: ([["原文", .91]], None))
    path = "/api/manuscript"
    result = client.post(path + "/ocr", json={}).json()
    assert result["processed"] == 2
    assert client.post(path + "/ocr", json={}).json()["processed"] == 0
    a, b = [row["id"] for row in result["rows"]]
    edits = {a: {"text": "修正", "reviewed": True},
             b: {"before": "join", "text": "续行\n下一段", "note": "待核"}}
    payload = {"title": "测试", "book_id": "sample", "edits": edits}
    data = client.post(path, json=payload).json()
    chapter = data["book"]["chapters"][0]
    assert len(chapter["paragraphs"]) == 2
    assert "".join(s["text"] for s in chapter["paragraphs"][0]) == "修正续行"
    assert len(data["links"]) == 3
    assert client.post(path + "/ocr", json={"force": True}).json()["book"] == data["book"]
    sess.load_project_zip(sess.export_project_zip())
    restored = client.get(path).json()
    assert restored["book"] == data["book"]
    assert restored["rows"][0]["raw"] == "原文"
    assert restored["rows"][1]["edit"]["note"] == "待核"
    edits[b] = {"before": "scene"}
    assert client.post(path, json=payload).json()["book"]["chapters"][0]["sceneBreaks"] == [0]
    edits[b] = {"before": "chapter", "chapter": "末章"}
    assert client.post(path, json=payload).json()["book"]["chapters"][1]["title"] == "末章"
    edits["stale"] = {}
    assert client.post(path, json=payload).status_code == 409


def test_writer_memory_moves_once_and_can_restore(tmp_path):
    from app import writer_memory as wm
    s = _build_synthetic_session(tmp_path)
    s.upload_dir = tmp_path / "uploads"
    pid = s.page_order[0]
    a, b = [sp.author_id for sp in s.pages[pid].spans]
    original = s.router.memory.to_dict()
    s.reassign_span(pid, 0, target_author_id=b)
    assert not s.router.memory.get_prototypes(a)
    assert [r["status"] for r in s.writer_samples] == ["human", "held_out"]
    assert sum(p.count for p in s.router.memory.get_prototypes(b)) == 1
    wm.confirm(s, pid, 0)
    assert sum(p.count for p in s.router.memory.get_prototypes(b)) == 1
    wm.confirm(s, pid, 0, False)
    assert [r["status"] for r in s.writer_samples] == ["automatic", "automatic"]
    for _ in range(3):
        assert s.undo_last_action()["undone"]
    assert s.router.memory.to_dict() == original
    wm.confirm(s, pid)
    rows = s.writer_samples
    s.load_project_zip(s.export_project_zip())
    assert s.writer_samples == rows
    assert all(sp["confirmed"] for sp in s.serialize_page(pid)["spans"])


def test_memory_preview_cleanup_and_reprediction(tmp_path):
    s = _build_synthetic_session(tmp_path)
    pid = s.page_order[0]
    c = TestClient(create_app(session=s, cloud_dir=tmp_path / "cloud"))
    url = "/api/memory/rebuild"
    assert c.post(url, json={"reroute": True}).status_code == 400
    assert not s.serialize_state()["can_undo"]
    c.post(f"/api/pages/{pid}/confirm", json={"span_idx": 0}).raise_for_status()
    s.router.memory.create_class(s.pages[pid].embeddings[0])
    initial = s.serialize_state()
    first = s.serialize_page(pid)["spans"][0]
    report = c.post(url, json={}).json()["report"]
    assert report["removed"] == 1
    assert s.serialize_state() == initial
    assert c.post(url, json={"preview": False}).json()["report"] == report
    assert s.router.memory.num_classes == 2
    s.undo_last_action()
    assert s.serialize_state() == initial
    c.post(url, json={"reroute": True, "preview": False}).raise_for_status()
    assert s.serialize_page(pid)["spans"][0] == first


def test_boundary_windows_and_short_span(tmp_path):
    s = _build_synthetic_session(tmp_path)
    pid = s.page_order[0]
    s.edit_boundary(pid, 0, "split", x=620, create_new=True)
    short = s.writer_samples[1]
    assert short["status"] == "short" and short["windows"] == []
    assert not s.router.memory.get_prototypes(short["author_id"])
    s.edit_boundary(pid, 0, "move", x=320)
    left, right = s.writer_samples[:2]
    assert left["windows"] == [0, 1]
    assert right["windows"] == [5, 6]
    assert not set(left["windows"]) & set(right["windows"])


def test_writer_memory_replay_drops_wrong_evidence_and_upload_undo(tmp_path, monkeypatch):
    from app import writer_memory as wm

    s = _build_synthetic_session(tmp_path)
    pid = s.page_order[0]
    p = s.pages[pid]
    a, b = [sp.author_id for sp in p.spans]
    wm.replay(s)
    clean = s.router.memory.to_dict()
    s.reassign_span(pid, 1, target_author_id=a)
    assert not s.router.memory.get_prototypes(b)
    s.reassign_span(pid, 1, target_author_id=b)
    assert s.router.memory.to_dict() == clean
    s.upload_dir = tmp_path / "uploads"
    monkeypatch.setattr("app.session.OfflineLineDetector", lambda: None)
    monkeypatch.setattr(s, "_prepare_page_patches", lambda path, detector: (
        PageDetectionResult(path.stem, 100, 100, []), [], [], {}
    ))
    monkeypatch.setattr(s, "_extract_features_and_unload",
                        lambda data: {k: np.empty((0, 32)) for k in data})
    s.add_uploaded_page("extra.png", b"sample")
    assert len(s.pages) == 2
    s.undo_last_action()
    assert list(s.pages) == s.page_order == [pid]
    assert s.router.memory.to_dict() == clean


def test_delete_last_page_preview_export_undo(tmp_path):
    import io
    import json
    import zipfile

    s = _build_synthetic_session(tmp_path)
    c = TestClient(create_app(session=s, cloud_dir=tmp_path / "cloud"))
    pid = s.page_order[0]
    path = f"/api/pages/{pid}/delete"
    c.post(f"/api/pages/{pid}/confirm", json={}).raise_for_status()
    key = c.get("/api/manuscript").json()["rows"][0]["id"]
    c.post("/api/manuscript", json=dict(book_id="sample", title="书",
           edits={key: {"text": "原文"}})).raise_for_status()
    before, mem = s.serialize_state(), s.router.memory.to_dict()
    report = c.post(path, json={}).json()["report"]
    assert report["records"] == 1 and report["removed"] == 2
    assert s.serialize_state() == before and s.router.memory.to_dict() == mem
    assert c.post(path, json={"preview": False}).json()["report"] == report
    assert not s.pages and not s.transcript and not s.router.memory.class_ids
    assert c.post(path, json={"preview": False}).status_code == 404
    with zipfile.ZipFile(io.BytesIO(s.export_project_zip())) as z:
        assert not any(n.startswith("images/") for n in z.namelist())
        assert not json.loads(z.read("proofreading.json"))["records"]
        assert not json.loads(z.read("project.json"))["pages"]
    s.undo_last_action()
    assert s.serialize_state() == before and s.router.memory.to_dict() == mem
    assert s.transcript[key]["edit"]["text"] == "原文"
    assert c.get(f"/api/pages/{pid}/image").status_code == 200


def test_delete_page_replays_only_remaining_samples(tmp_path):
    import copy
    from app import writer_memory as wm

    s = _build_synthetic_session(tmp_path)
    pid = s.page_order[0]
    wm.confirm(s, pid, 0)
    original = s.router.memory.to_dict()
    first = s.serialize_page(pid)["spans"]
    other = copy.deepcopy(s.pages[pid])
    other.page_id = "second"
    other.embeddings *= -1
    other.manual_overrides.clear()
    for sp in other.spans:
        sp.page_id = "second"
    s.pages["second"] = other
    s.page_order.append("second")
    wm.replay(s)
    mixed = s.router.memory.to_dict()
    assert mixed != original
    wm.rebuild(s, remove_id="second")
    assert s.router.memory.to_dict() == original
    assert s.serialize_page(pid)["spans"] == first
    assert all(r["page_id"] == pid for r in s.writer_samples)
    s.undo_last_action()
    assert s.router.memory.to_dict() == mixed and s.page_order == [pid, "second"]
    wm.rebuild(s, remove_id="second", reroute=True)
    assert s.serialize_page(pid)["spans"][0] == first[0]
    s.undo_last_action()
    assert s.router.memory.to_dict() == mixed


def test_custom_colors_portable_and_undoable(tmp_path):
    s = _build_synthetic_session(tmp_path)
    s.upload_dir = tmp_path / "uploads"
    c = TestClient(create_app(session=s, cloud_dir=tmp_path / "cloud"))
    url = "/api/authors/color"
    a, b = s.router.memory.class_ids
    before = s.serialize_state()["authors"]
    memory = s.router.memory.to_dict()
    assert c.post(url, json={"author_id": a, "color": "red"}).status_code == 422
    assert c.post(url, json={"author_id": 999, "color": "#123456"}).status_code == 404
    result = c.post(url, json={"author_id": a, "color": "#AB1234"}).json()
    assert result["authors"][0]["custom_color"]
    assert result["authors"][1]["color"] == before[1]["color"]
    assert c.get("/api/pages/demo_p1").json()["spans"][0]["color"] == "#ab1234"
    assert c.get("/api/manuscript").json()["rows"][0]["color"] == "#ab1234"
    assert s.router.memory.to_dict() == memory
    archive = s.export_project_zip()
    s.undo_last_action()
    assert s.serialize_state()["authors"] == before
    s.load_project_zip(archive)
    assert s.author_colors[a] == "#ab1234"
    s.merge_authors(a, b)
    assert a not in s.author_colors
    s.undo_last_action()
    assert s.author_colors[a] == "#ab1234"
    s.new_project("参考", archive)
    assert s.author_colors[a] == "#ab1234"
    c.post(url, json={"author_id": a, "color": None}).raise_for_status()
    assert a not in s.custom_colors and s.author_colors[a] != "#ab1234"


def test_automatic_author_colors():
    from app.author_colors import allocate

    colors = {}
    allocate(colors, range(5))
    orig = colors.copy()
    allocate(colors, range(32))
    assert len(set(colors.values())) == 32
    assert all(colors[i] == v for i, v in orig.items())
    for color in colors.values():
        rgb = np.array(list(bytes.fromhex(color[1:]))) / 255
        lum = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        assert 1.05 / (lum @ [.2126, .7152, .0722] + .05) >= 3.5
