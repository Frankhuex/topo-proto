import pytest
from fastapi.testclient import TestClient
from test_hitl_and_metrics import _build_synthetic_session

from app.server import create_app


@pytest.fixture
def studio(tmp_path):
    s = _build_synthetic_session(tmp_path)
    s.upload_dir = tmp_path / "uploads"
    return s, TestClient(create_app(session=s, cloud_dir=tmp_path / "cloud"))


PARAMS = {
    "routing_mode": "line",
    "novelty_threshold": 0.52,
    "switch_penalty": 2.2,
    "min_segment_len": 4,
}
URL = "/api/pages/demo_p1/reroute"


@pytest.mark.parametrize("mode", ["line", "whole", "topo", "segment", "token"])
def test_modes(studio, mode):
    s, c = studio
    r = c.post(URL, json=dict(PARAMS, routing_mode=mode, cross_penalty=0.25))
    assert r.status_code == 200 and len(r.json()["page"]["spans"]) == 2
    s.load_project_zip(s.export_project_zip())
    assert s.pages["demo_p1"].routing_params["cross_penalty"] == 0.25


@pytest.mark.parametrize("method", ["multi", "center", "knn", "weighted"])
def test_freeze(studio, method):
    s, c = studio
    before = s.router.memory.to_dict()
    r = c.post(URL, json=dict(PARAMS, matcher=method, policy="frozen", preserve=False))
    assert r.status_code == 200 and before == s.router.memory.to_dict()


def test_noise(studio):
    from app import manuscript

    s, c = studio
    r = c.post("/api/pages/demo_p1/region", json={"line": 0, "kind": "bleed"})
    assert r.json()["page"]["spans"][0]["excluded"]
    assert all(row["line_idx"] != 0 for row in s.writer_samples)
    s.load_project_zip(s.export_project_zip())
    assert len(list(manuscript.sources(s))) == 1


def test_selection(studio):
    from app import writer_memory as wm

    s, c = studio
    wm.confirm(s, "demo_p1")
    before = s.serialize_page("demo_p1")["spans"][1]
    r = c.post(URL, json=dict(PARAMS, scope="selection", lines=[0], preserve=False))
    spans = r.json()["page"]["spans"]
    assert spans[1] == before and not spans[0]["confirmed"]
    assert (
        c.post(URL, json=dict(PARAMS, scope="selection", lines=[])).status_code == 400
    )


def test_lab(studio):
    from app import writer_memory as wm

    s, c = studio
    before = s.serialize_page("demo_p1")
    data = {"page_id": "demo_p1", "params": PARAMS}
    first = c.post("/api/experiment", json=data).json()["pages"][0]
    assert not first["truth"] and before == s.serialize_page("demo_p1")
    wm.confirm(s, "demo_p1")
    second = c.post("/api/experiment", json=data).json()["pages"][0]
    assert len(second["truth"]) == 2
    assert [(p["author_id"], p["polygon"]) for p in first["predictions"]] == [
        (p["author_id"], p["polygon"]) for p in second["predictions"]
    ]


def test_scores(studio):
    _s, c = studio
    assert c.post("/api/experiment", json={"params": PARAMS}).json()["metrics"] == {
        "num_samples": 0
    }
    data = c.post("/api/experiment", json={"params": PARAMS, "reviewed": True}).json()
    assert (
        data["metrics"]["hungarian_acc"] == 1 and data["metrics"]["boundary_f1"] is None
    )


def test_multiscale_isolated_and_cached(studio, tmp_path, monkeypatch):
    import numpy as np

    s, c = studio
    payload = {"params": PARAMS, "multiscale": True}
    assert c.post("/api/experiment", json=payload).status_code == 400
    s.checkpoint_path = tmp_path / "encoder.pt"
    s.checkpoint_path.touch()
    s.encoder_label = "trained:encoder.pt"
    before = s.pages["demo_p1"].embeddings.copy()
    calls = []

    def encode(inputs):
        pid, crops = next(iter(inputs.items()))
        calls.append(len(crops))
        assert crops[0].shape == (64, 256, 3)
        return {pid: before[:, ::-1]}

    monkeypatch.setattr(s, "_extract_features_and_unload", encode)
    for _ in range(2):
        assert c.post("/api/experiment", json=payload).json()["multiscale"]
    assert calls == [14]
    np.testing.assert_array_equal(before, s.pages["demo_p1"].embeddings)


def test_error_highlight_and_missing_cut():
    from app.experiments import score

    def part(a, b, cid):
        return {"line_idx": 0, "x_start": a, "x_end": b, "author_id": cid}

    pred = part(0, 160, 8)
    page = {
        "line_counts": {0: 2},
        "truth": [part(0, 80, 0), part(80, 160, 1)],
        "predictions": [pred],
    }
    m = score([page])
    assert m["hungarian_acc"] == 0.5 and m["boundary_f1"] == 0 and pred["error"]
