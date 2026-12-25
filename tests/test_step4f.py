from fastapi.testclient import TestClient
import pytest
from app.server import create_app
from test_hitl_and_metrics import _build_synthetic_session


@pytest.fixture
def studio(tmp_path):
    s = _build_synthetic_session(tmp_path)
    s.upload_dir = tmp_path / "uploads"
    return s, TestClient(create_app(session=s, cloud_dir=tmp_path / "cloud"))


PARAMS = dict(routing_mode="line", novelty_threshold=.52, switch_penalty=2.2, min_segment_len=4)
URL = "/api/pages/demo_p1/reroute"


@pytest.mark.parametrize("mode", ["line", "whole", "topo", "segment", "token"])
def test_modes(studio, mode):
    s, c = studio
    r = c.post(URL, json=dict(PARAMS, routing_mode=mode, cross_penalty=.25))
    assert r.status_code == 200 and len(r.json()["page"]["spans"]) == 2
    s.load_project_zip(s.export_project_zip())
    assert s.pages["demo_p1"].routing_params["cross_penalty"] == .25


@pytest.mark.parametrize("method", ["multi", "center", "knn", "weighted"])
def test_freeze(studio,method):
    s,c=studio
    before=s.router.memory.to_dict()
    r=c.post(URL,json=dict(PARAMS,matcher=method,policy="frozen",preserve=False))
    assert r.status_code==200 and before==s.router.memory.to_dict()


def test_noise(studio):
    from app import manuscript
    s,c=studio
    r=c.post("/api/pages/demo_p1/region",json=dict(line=0,kind="bleed"))
    assert r.json()["page"]["spans"][0]["excluded"]
    assert all(row["line_idx"]!=0 for row in s.writer_samples)
    s.load_project_zip(s.export_project_zip())
    assert len(list(manuscript.sources(s)))==1


def test_selection(studio):
    from app import writer_memory as wm
    s,c=studio
    wm.confirm(s,"demo_p1")
    before=s.serialize_page("demo_p1")["spans"][1]
    r=c.post(URL,json=dict(PARAMS,scope="selection",lines=[0],preserve=False))
    spans=r.json()["page"]["spans"]
    assert spans[1]==before and not spans[0]["confirmed"]
    assert c.post(URL,json=dict(PARAMS,scope="selection",lines=[])).status_code==400


def test_lab(studio):
    from app import writer_memory as wm
    s,c=studio
    before=s.serialize_page("demo_p1")
    data=dict(page_id="demo_p1",params=PARAMS)
    first=c.post("/api/experiment",json=data).json()["pages"][0]
    assert not first["truth"] and before==s.serialize_page("demo_p1")
    wm.confirm(s,"demo_p1")
    second=c.post("/api/experiment",json=data).json()["pages"][0]
    assert len(second["truth"])==2 and first["predictions"]==second["predictions"]


def test_scores(studio):
    s,c=studio
    assert c.post("/api/experiment",json=dict(params=PARAMS)).json()["metrics"]=={"num_samples":0}
    data=c.post("/api/experiment",json=dict(params=PARAMS,reviewed=True)).json()
    assert data["metrics"]["hungarian_acc"]==1 and data["metrics"]["boundary_f1"] is None
