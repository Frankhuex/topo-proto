from fastapi.testclient import TestClient

from app.server import create_app


def test_public_projects_persistence_presence_and_conflict(tmp_path):
    c = TestClient(create_app(cloud_dir=tmp_path))
    assert c.get("/api/projects").json() == []
    assert c.get("/api/state").status_code == 410

    def editor(pid=None):
        data = c.post("/api/workspaces", json={"project_id": pid}).json()
        return {"workspace": data["workspace"]}

    a = editor()
    saved = c.post("/api/projects/save", params=a, json={"name": "小说"}).json()
    pid = saved["id"]
    b = editor(pid)
    assert c.get("/api/state", params=b).json()["project_name"] == "小说"
    for key, name in [(a, "甲"), (b, "乙")]:
        pulse = c.post("/api/presence", params=key, json={"nickname": name}).json()
    assert len(pulse["visitors"]) == 2
    assert [v["name"] for v in c.get("/api/projects").json()[0]["visitors"]] == ["甲", "乙"]
    c.post("/api/leave", params=b)
    assert len(c.get("/api/projects").json()[0]["visitors"]) == 1
    c.post("/api/projects/save", params=a, json={"name": "第二稿"}).raise_for_status()
    assert c.get("/api/state", params=b).json()["project_name"] == "小说"
    assert c.post("/api/projects/save", params=b, json={"name": "过期"}).status_code == 409
    copy = c.post("/api/projects/save", params=b, json={"name": "副本", "as_copy": True}).json()
    assert copy["id"] != pid
    c.post("/api/workspaces/close", params=b).raise_for_status()
    assert c.get("/api/state", params=b).status_code == 410
    c = TestClient(create_app(cloud_dir=tmp_path))
    assert len(c.get("/api/projects").json()) == 2
    a = editor(pid)
    assert c.get("/api/state", params=a).json()["project_name"] == "第二稿"
    for rev in range(3, 7):
        assert c.post("/api/projects/save", params=a, json={"name": "更新"}).json()["revision"] == rev
    assert c.get(f"/api/projects/{pid}/download?revision=1").status_code == 404
    zip_data = c.get(f"/api/projects/{pid}/download?revision=2").content
    res = c.post("/api/project/load", params=a, files={"file": ("test.zip", zip_data)})
    assert res.json()["state"]["project_name"] == "第二稿"
    assert c.post("/api/projects/save", params=a, json={"name": "恢复版"}).json()["id"] != pid
