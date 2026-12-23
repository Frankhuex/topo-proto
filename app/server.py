"""FastAPI backend for the TopoProto Human-in-the-Loop (HITL) Annotation Studio.

Strictly binds to 127.0.0.1:18600 by default via `app.config.load_app_config()`.
Can be accessed via SSH port forwarding or URL-path reverse proxy (`/hitl/`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from app.config import load_app_config
from app.session import HITLSession

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RerouteRequest(BaseModel):
    routing_mode: Literal["token", "segment"] = "segment"
    novelty_threshold: float = 0.52
    switch_penalty: float = 2.2
    min_segment_len: int = 4
    reset_feedback: bool = True


class MergeRequest(BaseModel):
    source_id: int
    target_id: int


class ReassignRequest(BaseModel):
    page_id: str
    span_idx: int
    target_author_id: int | None = None
    create_new: bool = False
    propagate_downstream: bool = False


class RenameRequest(BaseModel):
    author_id: int
    name: str


def create_app(
    session: HITLSession | None = None,
    input_dir: Path | None = None,
    checkpoint_path: Path | None = None,
    gt_path: Path = Path("data/golden_novel/ground_truth.json"),
) -> FastAPI:
    """Create the FastAPI application with an initialized HITLSession."""
    app = FastAPI(
        title="TopoProto HITL Annotation Studio",
        version="0.2.0",
        description="Interactive Human-in-the-Loop multi-author handwriting attribution & MLLM middleware.",
    )

    if session is None:
        session = HITLSession(checkpoint_path=checkpoint_path)
        if input_dir is not None and input_dir.exists():
            session.load_directory(input_dir)

    app.state.session = session
    app.state.gt_path = gt_path

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        sess: HITLSession = app.state.session
        return {
            "ok": True,
            "encoder": sess.encoder_label,
            "num_pages": len(sess.page_order),
            "num_authors": sess.router.memory.num_classes,
        }

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        sess: HITLSession = app.state.session
        return sess.serialize_state()

    @app.get("/api/pages/{page_id}")
    def get_page(page_id: str) -> dict[str, Any]:
        sess: HITLSession = app.state.session
        if page_id not in sess.pages:
            raise HTTPException(status_code=404, detail=f"Page '{page_id}' not found")
        return sess.serialize_page(page_id)

    @app.get("/api/pages/{page_id}/image")
    def get_page_image(page_id: str) -> FileResponse:
        sess: HITLSession = app.state.session
        if page_id not in sess.pages:
            raise HTTPException(status_code=404, detail=f"Page '{page_id}' not found")
        img_path = sess.pages[page_id].image_path
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Image file missing on disk")
        return FileResponse(path=img_path)

    @app.post("/api/upload")
    async def upload_page(file: UploadFile = File(...)) -> dict[str, Any]:
        sess: HITLSession = app.state.session
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing filename")
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty upload")
        pid = sess.add_uploaded_page(file.filename, raw)
        return {
            "page_id": pid,
            "state": sess.serialize_state(),
            "page": sess.serialize_page(pid),
        }

    @app.post("/api/reroute")
    def reroute(req: RerouteRequest) -> dict[str, Any]:
        sess: HITLSession = app.state.session
        sess.reroute_all(
            routing_mode=req.routing_mode,
            novelty_threshold=req.novelty_threshold,
            switch_penalty=req.switch_penalty,
            min_segment_len=req.min_segment_len,
            reset_feedback=req.reset_feedback,
        )
        return sess.serialize_state()

    @app.post("/api/feedback/merge")
    def merge_authors(req: MergeRequest) -> dict[str, Any]:
        sess: HITLSession = app.state.session
        try:
            res = sess.merge_authors(req.source_id, req.target_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"result": res, "state": sess.serialize_state()}

    @app.post("/api/feedback/undo")
    def undo_feedback() -> dict[str, Any]:
        sess: HITLSession = app.state.session
        res = sess.undo_last_action()
        return {"result": res, "state": sess.serialize_state()}

    @app.post("/api/feedback/reassign")
    def reassign_span(req: ReassignRequest) -> dict[str, Any]:
        sess: HITLSession = app.state.session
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

    @app.post("/api/authors/rename")
    def rename_author(req: RenameRequest) -> dict[str, Any]:
        sess: HITLSession = app.state.session
        sess.rename_author(req.author_id, req.name)
        return sess.serialize_state()

    @app.get("/api/export/mllm")
    def export_mllm(ocr: bool = Query(default=False)) -> JSONResponse:
        sess: HITLSession = app.state.session
        payload = sess.export_mllm_json(with_ocr_text=ocr)
        return JSONResponse(
            content=payload,
            headers={
                "Content-Disposition": 'attachment; filename="topo_proto_mllm_export.json"'
            },
        )

    @app.post("/api/export/ground_truth")
    def export_ground_truth() -> dict[str, Any]:
        sess: HITLSession = app.state.session
        return sess.save_ground_truth(app.state.gt_path)

    @app.get("/api/project/export")
    def export_project() -> Response:
        sess: HITLSession = app.state.session
        data = sess.export_project_zip()
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in sess.project_name) or "topo_proto"
        return Response(
            content=data,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{safe}.topo.zip"'
            },
        )

    @app.post("/api/project/load")
    async def load_project(file: UploadFile = File(...)) -> dict[str, Any]:
        sess: HITLSession = app.state.session
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty project zip")
        try:
            state = sess.load_project_zip(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        first_page = sess.serialize_page(sess.page_order[0]) if sess.page_order else None
        return {"state": state, "page": first_page}

    @app.post("/api/project/new")
    async def new_project(
        project_name: str = Form(default="untitled_project"),
        reference_zip: UploadFile | None = File(default=None),
        files: list[UploadFile] = File(default=[]),
    ) -> dict[str, Any]:
        sess: HITLSession = app.state.session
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
    return parser.parse_args()


def main() -> None:
    import uvicorn

    args = parse_args()
    cfg = load_app_config()
    print(
        f"[HITL Studio] Loading pages from {args.input_dir} (checkpoint={args.checkpoint})...",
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
