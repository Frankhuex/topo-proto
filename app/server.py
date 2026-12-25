"""FastAPI backend for the TopoProto Human-in-the-Loop (HITL) Annotation Studio.

Strictly binds to 127.0.0.1:18600 by default via `app.config.load_app_config()`.
Can be accessed via SSH port forwarding or URL-path reverse proxy (`/hitl/`).
"""

from __future__ import annotations

import argparse
import time
import json
from pathlib import Path
from urllib.parse import quote
from typing import Any, Literal

from fastapi import Depends, Request, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from app import manuscript, writer_memory as wm
from app.cloud import Editors, ProjectStore, Workspace
from app.config import load_app_config
from app.session import HITLSession

STATIC_DIR = Path(__file__).resolve().parent / "static"


class Region(BaseModel):
    line: int
    kind: Literal["body","signature","title","note","print","bleed","other"]


class ConfirmWriter(BaseModel):
    span_idx: int | None = Field(default=None, ge=0)
    value: bool = True


class RebuildMemory(BaseModel):
    preview: bool = True
    reroute: bool = False


class OCRRequest(BaseModel):
    page_id: str | None = None
    force: bool = False


class ProofEdit(BaseModel):
    text: str | None = Field(default=None, max_length=20000)
    before: Literal["join", "paragraph", "scene", "chapter", "skip"] | None = None
    chapter: str = Field(default="", max_length=200)
    reviewed: bool = False
    note: str = Field(default="", max_length=500)


class ProofRequest(BaseModel):
    edits: dict[str, ProofEdit]
    title: str = Field(max_length=200)
    book_id: str = Field(pattern="^[a-z0-9_-]{1,80}$")


class Presence(BaseModel):
    nickname: str = Field(min_length=1, max_length=24)
    editing: bool = False


class CloudOpen(BaseModel):
    project_id: str | None = None


class CloudSave(BaseModel):
    name: str
    as_copy: bool = False


class RerouteRequest(BaseModel):
    routing_mode: Literal["token", "segment"] = "segment"
    novelty_threshold: float = 0.52
    switch_penalty: float = 2.2
    min_segment_len: int = 4
    reset_feedback: bool = True


class PageRerouteRequest(BaseModel):
    lines: list[int] | None = None
    scope: Literal["page", "following", "all", "selection"] = "page"
    preserve: bool = True
    routing_mode: Literal["token", "segment", "whole", "line", "topo"]
    matcher: Literal["multi","center","knn","weighted"] | None = None
    policy: Literal["open","fixed","frozen"] | None = None
    neighbors: int | None = Field(default=None, ge=1, le=15)
    trim_keep_ratio: float | None = Field(default=None, ge=.1, le=1)
    cross_penalty: float | None = Field(default=None, ge=0, le=10)
    novelty_threshold: float = Field(ge=0, le=1)
    switch_penalty: float = Field(ge=0, le=100)
    min_segment_len: int = Field(ge=1, le=1000)


class Experiment(BaseModel):
    multiscale: bool = False
    page_id: str | None = None
    reference: bool = False
    reviewed: bool = False
    params: PageRerouteRequest


class MergeRequest(BaseModel):
    source_id: int
    target_id: int


class ReassignRequest(BaseModel):
    page_id: str
    span_idx: int
    target_author_id: int | None = None
    create_new: bool = False
    propagate_downstream: bool = False


class PageName(BaseModel):
    name: str


class BoundaryEdit(BaseModel):
    create_new: bool = False
    span_idx: int
    action: Literal["move", "split", "merge"]
    x: float | None = None
    keep: Literal["left", "right"] = "left"
    target_author_id: int | None = None


class AuthorColorRequest(BaseModel):
    author_id: int
    color: str | None = Field(pattern="^#[a-fA-F0-9]{6}$")


class RenameRequest(BaseModel):
    author_id: int
    name: str


def create_app(
    session: HITLSession | None = None,
    input_dir: Path | None = None,
    checkpoint_path: Path | None = None,
    cloud_dir: Path = Path("data/cloud"),
    gt_path: Path = Path("data/golden_novel/ground_truth.json"),
) -> FastAPI:
    """Create the FastAPI application with an initialized HITLSession."""
    app = FastAPI(
        title="TopoProto HITL Annotation Studio",
        version="0.2.0",
        description="Interactive Human-in-the-Loop multi-author handwriting attribution & MLLM middleware.",
    )

    store = ProjectStore(cloud_dir)
    editors = Editors(cloud_dir, checkpoint_path)
    # Injected sessions are for in-process use only. Public requests use a workspace.
    legacy = Workspace(session) if session is not None else None

    def current(request: Request, workspace: str = ""):
        editor = legacy if not workspace and legacy else editors.get(workspace)
        write = request.method != "GET"
        if write and not editor.lock.acquire(blocking=False):
            raise HTTPException(409, "当前工程正在处理其他操作，请稍后再试")
        try:
            yield editor
        finally:
            if write:
                editor.lock.release()

    def current_session(editor: Workspace = Depends(current)):
        return editor.session

    @app.get("/api/projects")
    def project_list():
        projects = store.list_projects()
        visitors = editors.presence()
        for project in projects:
            project["visitors"] = visitors.get(project["id"], [])
        return JSONResponse(projects, headers={"Cache-Control": "no-store"})

    @app.post("/api/presence")
    def heartbeat(workspace: str, req: Presence):
        editor = editors.get(workspace)
        editor.nickname = req.nickname.strip() or "访客"
        editor.editing = req.editing
        editor.last_seen = time.monotonic()
        return {"self": editor.visitor_id,
                "visitors": editors.presence(editor.project_id).get(editor.project_id, [])}

    @app.post("/api/leave")
    def leave(workspace: str):
        editors.get(workspace).last_seen = 0
        return {"ok": True}

    @app.get("/api/projects/{pid}/download")
    def download(pid: str, revision: int | None = None):
        version, data = store.read(pid, revision)
        return Response(data, media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="project-v{version}.topo.zip"'
        })

    @app.post("/api/workspaces")
    def open_editor(req: CloudOpen):
        key, editor = editors.open(store, req.project_id)
        sess = editor.session
        return {"workspace": key, "id": editor.project_id, "revision": editor.revision,
                "state": sess.serialize_state(),
                "page": sess.serialize_page(sess.page_order[0]) if sess.page_order else None}

    @app.post("/api/projects/save")
    def save_project(req: CloudSave, editor: Workspace = Depends(current)):
        return store.save(editor, req.name, req.as_copy)

    @app.post("/api/workspaces/close")
    def close_editor(workspace: str, editor: Workspace = Depends(current)):
        with editors.lock:
            editors.active.pop(workspace, None)
        return {"closed": True}

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/studio.js")
    def studio_script() -> FileResponse:
        return FileResponse(STATIC_DIR / "studio.js")

    @app.get("/studio.css")
    def studio_style() -> FileResponse:
        return FileResponse(STATIC_DIR / "studio.css")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "projects": len(store.list_projects()),
                "num_pages": len(session.pages) if session else 0,
                "num_authors": session.router.memory.num_classes if session else 0}

    @app.get("/api/state")
    def get_state(sess: HITLSession = Depends(current_session)) -> dict[str, Any]:
        return sess.serialize_state()

    @app.get("/api/pages/{page_id}")
    def get_page(page_id: str, sess: HITLSession = Depends(current_session)) -> dict[str, Any]:
        if page_id not in sess.pages:
            raise HTTPException(status_code=404, detail=f"Page '{page_id}' not found")
        return sess.serialize_page(page_id)

    @app.get("/api/pages/{page_id}/image")
    def get_page_image(page_id: str, v: str = "", sess: HITLSession = Depends(current_session)) -> FileResponse:
        if page_id not in sess.pages:
            raise HTTPException(status_code=404, detail=f"Page '{page_id}' not found")
        img_path = sess.pages[page_id].image_path
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Image file missing on disk")
        versioned = v and v == sess.pages[page_id].image_version
        policy = "private, max-age=86400, immutable" if versioned else "private, no-cache"
        return FileResponse(path=img_path, headers={"Cache-Control": policy})

    @app.post("/api/experiment")
    def experiment(req: Experiment, sess: HITLSession = Depends(current_session)):
        from app.experiments import experiment
        params = req.params.model_dump(exclude_none=True, exclude={"lines", "scope", "preserve"})
        try:
            return experiment(sess, req.page_id, params, reference=req.reference, reviewed=req.reviewed, multiscale=req.multiscale)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/pages/{page_id}/region")
    def region(page_id: str, req: Region, sess: HITLSession = Depends(current_session)):
        page = sess.pages.get(page_id)
        if not page or not any(s.line_idx == req.line for s in page.spans):
            raise HTTPException(404, "未找到检测行")
        sess._push_undo_snapshot()
        page.region_types[req.line] = req.kind
        wm.replay(sess)
        return {"state": sess.serialize_state(), "page": sess.serialize_page(page_id)}

    @app.post("/api/pages/{page_id}/reroute")
    def reroute_pages(page_id: str, req: PageRerouteRequest, sess: HITLSession = Depends(current_session)) -> dict[str, Any]:
        if page_id not in sess.pages:
            raise HTTPException(404, "图片不存在")
        try:
            sess.reroute_pages(page_id, **req.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"state": sess.serialize_state(), "page": sess.serialize_page(page_id)}

    @app.post("/api/pages/{page_id}/rename")
    def rename_page(page_id: str, req: PageName, sess: HITLSession = Depends(current_session)) -> dict[str, Any]:
        try:
            sess.rename_page(page_id, req.name)
        except KeyError as exc:
            raise HTTPException(404, "图片不存在") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return sess.serialize_state()

    @app.post("/api/pages/{page_id}/boundary")
    def edit_boundary(page_id: str, req: BoundaryEdit, sess: HITLSession = Depends(current_session)) -> dict[str, Any]:
        try:
            sess.edit_boundary(page_id, **req.model_dump())
        except KeyError as exc:
            raise HTTPException(404, "图片不存在") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"state": sess.serialize_state(), "page": sess.serialize_page(page_id)}

    @app.post("/api/upload")
    async def upload_page(file: UploadFile = File(...), sess: HITLSession = Depends(current_session)) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing filename")
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty upload")
        try:
            pid = sess.add_uploaded_page(file.filename, raw)
        except ValueError as exc:
            raise HTTPException(400, "无法读取图片，请检查格式") from exc
        return {
            "page_id": pid,
            "state": sess.serialize_state(),
            "page": sess.serialize_page(pid),
        }

    @app.post("/api/reroute")
    def reroute(req: RerouteRequest, sess: HITLSession = Depends(current_session)) -> dict[str, Any]:
        sess.reroute_all(
            routing_mode=req.routing_mode,
            novelty_threshold=req.novelty_threshold,
            switch_penalty=req.switch_penalty,
            min_segment_len=req.min_segment_len,
            reset_feedback=req.reset_feedback,
        )
        return sess.serialize_state()

    @app.post("/api/pages/{page_id}/confirm")
    def confirm_writer(page_id: str, req: ConfirmWriter, sess: HITLSession = Depends(current_session)):
        if page_id not in sess.pages:
            raise HTTPException(404, "图片不存在")
        try:
            wm.confirm(sess, page_id, req.span_idx, req.value)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"state": sess.serialize_state(), "page": sess.serialize_page(page_id)}

    @app.post("/api/pages/{page_id}/delete")
    def delete_page(page_id: str, req: RebuildMemory, sess: HITLSession = Depends(current_session)):
        if page_id not in sess.pages:
            raise HTTPException(404, "图片不存在或已删除")
        report = wm.rebuild(sess, remove_id=page_id, **req.model_dump())
        return {"report": report, "state": sess.serialize_state()}

    @app.post("/api/memory/rebuild")
    def rebuild_memory(req: RebuildMemory, sess: HITLSession = Depends(current_session)):
        try:
            report = wm.rebuild(sess, reroute=req.reroute, preview=req.preview)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"report": report, "state": sess.serialize_state()}

    @app.post("/api/feedback/merge")
    def merge_authors(req: MergeRequest, sess: HITLSession = Depends(current_session)) -> dict[str, Any]:
        try:
            res = sess.merge_authors(req.source_id, req.target_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"result": res, "state": sess.serialize_state()}

    @app.post("/api/feedback/undo")
    def undo_feedback(sess: HITLSession = Depends(current_session)) -> dict[str, Any]:
        res = sess.undo_last_action()
        return {"result": res, "state": sess.serialize_state()}

    @app.post("/api/feedback/reassign")
    def reassign_span(req: ReassignRequest, sess: HITLSession = Depends(current_session)) -> dict[str, Any]:
        if req.page_id not in sess.pages:
            raise HTTPException(status_code=404, detail=f"Page '{req.page_id}' not found")
        try:
            res = sess.reassign_span(
                page_id=req.page_id,
                span_idx=req.span_idx,
                target_author_id=req.target_author_id,
                create_new=req.create_new,
                propagate_downstream=req.propagate_downstream,
            )
        except (IndexError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "result": res,
            "state": sess.serialize_state(),
            "page": sess.serialize_page(req.page_id),
        }

    @app.post("/api/authors/color")
    def change_color(req: AuthorColorRequest, sess: HITLSession = Depends(current_session)):
        try:
            sess.set_author_color(req.author_id, req.color)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        return sess.serialize_state()

    @app.post("/api/authors/rename")
    def rename_author(req: RenameRequest, sess: HITLSession = Depends(current_session)) -> dict[str, Any]:
        sess.rename_author(req.author_id, req.name)
        return sess.serialize_state()

    def proof_data(sess):
        book, links = manuscript.assemble(sess)
        return {"book": book, "links": links, "rows": list(manuscript.rows(sess)),
                "can_undo": bool(sess._undo_stack)}

    @app.get("/api/manuscript")
    def manuscript_data(sess: HITLSession = Depends(current_session)):
        return proof_data(sess)

    @app.post("/api/manuscript/ocr")
    def recognize(req: OCRRequest, sess: HITLSession = Depends(current_session)):
        if req.page_id is not None and req.page_id not in sess.pages:
            raise HTTPException(404, "图片不存在")
        count = manuscript.recognize(sess, req.page_id, req.force)
        return dict(proof_data(sess), processed=count)

    @app.post("/api/manuscript")
    def update_text(req: ProofRequest, sess: HITLSession = Depends(current_session)):
        keys = {key: pg["page_id"] for pg, _, key in manuscript.sources(sess)}
        if req.edits.keys() - keys:
            raise HTTPException(409, "作者边界已变化，请重新加载校对内容")
        sess._push_undo_snapshot()
        sess.book_id, sess.book_title = req.book_id, req.title.strip()
        for key, edit in req.edits.items():
            sess.transcript[key] = dict(sess.transcript.get(key, {}), page_id=keys[key], edit=edit.model_dump(exclude_none=True))
        return proof_data(sess)

    @app.get("/api/export/mllm")
    def export_mllm(ocr: bool = Query(default=False), sess: HITLSession = Depends(current_session)) -> JSONResponse:
        payload = sess.export_mllm_json(with_ocr_text=ocr)
        return JSONResponse(
            content=payload,
            headers={
                "Content-Disposition": 'attachment; filename="topo_proto_mllm_export.json"'
            },
        )

    @app.post("/api/export/ground_truth")
    def export_ground_truth(editor: Workspace = Depends(current)) -> dict[str, Any]:
        if editor is legacy:
            return editor.session.save_ground_truth(gt_path)
        target = editor.session.upload_dir / "ground_truth.json"
        editor.session.save_ground_truth(target)
        return JSONResponse(content=json.loads(target.read_text()), headers={
            "Content-Disposition": 'attachment; filename="ground_truth.json"'
        })

    @app.get("/api/project/export")
    def export_project(sess: HITLSession = Depends(current_session)) -> Response:
        data = sess.export_project_zip()
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in sess.project_name) or "topo_proto"
        return Response(
            content=data,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="project.topo.zip"; filename*=UTF-8\'\'{quote(safe)}.topo.zip'
            },
        )

    @app.post("/api/project/load")
    async def load_project(file: UploadFile = File(...), editor: Workspace = Depends(current)) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty project zip")
        try:
            sess = HITLSession(checkpoint_path=checkpoint_path, upload_dir=editor.session.upload_dir,
                               cache_dir=editor.session.cache_dir)
            state = sess.load_project_zip(raw)
            editor.session = sess
            editor.project_id, editor.revision = None, 0
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        first_page = sess.serialize_page(sess.page_order[0]) if sess.page_order else None
        return {"state": state, "page": first_page}

    @app.post("/api/project/new")
    async def new_project(
        editor: Workspace = Depends(current),
        project_name: str = Form(default="untitled_project"),
        reference_zip: UploadFile | None = File(default=None),
        files: list[UploadFile] = File(default=[]),
    ) -> dict[str, Any]:
        sess = HITLSession(checkpoint_path=checkpoint_path, upload_dir=editor.session.upload_dir,
                           cache_dir=editor.session.cache_dir)
        ref_bytes: bytes | None = None
        if reference_zip is not None and reference_zip.filename:
            ref_bytes = await reference_zip.read()
            if not ref_bytes:
                ref_bytes = None
        try:
            sess.new_project(project_name=project_name, reference_zip_bytes=ref_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        for f in files:
            if not f.filename:
                continue
            raw = await f.read()
            if raw:
                sess.add_uploaded_page(f.filename, raw)

        editor.session = sess
        editor.project_id, editor.revision = None, 0
        state = sess.serialize_state()
        first_page = sess.serialize_page(sess.page_order[0]) if sess.page_order else None
        return {"state": state, "page": first_page}

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch TopoProto HITL Web UI.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/golden_novel"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/convnext_tiny_arcface_best.pt"),
    )
    parser.add_argument(
        "--gt-out",
        type=Path,
        default=Path("data/golden_novel/ground_truth.json"),
    )
    parser.add_argument("--allow-external", action="store_true", help="Allow public studio access without authentication")
    return parser.parse_args()


def main() -> None:
    import uvicorn

    args = parse_args()
    cfg = load_app_config(allow_external=args.allow_external)
    print(
        f"[HITL Studio] Opening project library (checkpoint={args.checkpoint})...",
        flush=True,
    )
    app = create_app(
        input_dir=args.input_dir,
        checkpoint_path=args.checkpoint if args.checkpoint.exists() else None,
        gt_path=args.gt_out,
    )
    print(
        f"[HITL Studio] Starting on http://{cfg.host}:{cfg.port} (GPU VRAM released at idle)",
        flush=True,
    )
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
