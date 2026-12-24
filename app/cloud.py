"""Public project snapshots and isolated, short-lived editing workspaces."""
from __future__ import annotations

import sqlite3
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import HTTPException

from app.session import HITLSession


@dataclass
class Workspace:
    session: HITLSession
    project_id: str | None = None
    revision: int = 0
    touched: float = field(default_factory=time.monotonic)
    directory: tempfile.TemporaryDirectory | None = None
    lock: Lock = field(default_factory=Lock)
    nickname: str = ""
    last_seen: float = 0
    editing: bool = False
    visitor_id: str = field(default_factory=lambda: uuid4().hex[:8])


class ProjectStore:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = root / "projects.sqlite3"
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS snapshots (
                    id TEXT NOT NULL, revision INTEGER NOT NULL, name TEXT NOT NULL,
                    updated REAL NOT NULL, pages INTEGER NOT NULL, authors INTEGER NOT NULL,
                    spans INTEGER NOT NULL, size INTEGER NOT NULL, archive BLOB NOT NULL,
                    PRIMARY KEY(id, revision)
                )""")

    def list_projects(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute("""
                SELECT id, revision, name, updated, pages, authors, spans, size
                FROM snapshots JOIN
                (SELECT id, max(revision) revision FROM snapshots GROUP BY id)
                USING(id, revision) ORDER BY updated DESC
            """)]

    def read(self, pid: str, revision: int | None = None):
        with closing(sqlite3.connect(self.db)) as db:
            row = db.execute("""
                SELECT revision, archive FROM snapshots WHERE id=?
                AND (? IS NULL OR revision=?) ORDER BY revision DESC LIMIT 1
            """, (pid, revision, revision)).fetchone()
        if row is None:
            raise HTTPException(404, "工程或版本不存在")
        return row

    def save(self, workspace: Workspace, name: str, as_copy: bool = False):
        name = name.strip()
        if not name or len(name) > 100:
            raise HTTPException(400, "工程名需要 1 至 100 个字符")
        session = workspace.session
        pid = uuid4().hex if as_copy or not workspace.project_id else workspace.project_id
        base = 0 if as_copy else workspace.revision
        original = session.project_name
        try:
            session.project_name = name
            data = session.export_project_zip()
        finally:
            session.project_name = original
        with closing(sqlite3.connect(self.db, timeout=15)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT max(revision) FROM snapshots WHERE id=?", (pid,)).fetchone()[0]
            if (current or 0) != base:
                raise HTTPException(409, "已有更新版本。为避免覆盖他人修改，请另存为副本或重新打开工程。")
            db.execute("INSERT INTO snapshots VALUES (?,?,?,?,?,?,?,?,?)", (
                pid, base + 1, name, time.time(), len(session.pages), session.router.memory.num_classes,
                sum(len(p.spans) for p in session.pages.values()), len(data), data,
            ))
            db.execute("DELETE FROM snapshots WHERE id=? AND revision<=?", (pid, base - 4))
        session.project_name = name
        workspace.project_id = pid
        workspace.revision = base + 1
        return {"id": pid, "revision": base + 1, "name": name}


class Editors:
    def __init__(self, root: Path, checkpoint: Path | None):
        self.root = root
        self.checkpoint = checkpoint
        self.active: dict[str, Workspace] = {}
        self.lock = Lock()

    def open(self, store: ProjectStore, pid: str | None):
        with self.lock:
            now = time.monotonic()
            for key, editor in list(self.active.items()):
                if now - editor.touched > 12 * 3600 and not editor.lock.locked():
                    del self.active[key]
            if len(self.active) >= 64:
                raise HTTPException(503, "当前编辑会话已满，请稍后再试")
            folder = tempfile.TemporaryDirectory(dir=self.root)
            session = HITLSession(checkpoint_path=self.checkpoint, upload_dir=Path(folder.name),
                                  cache_dir=Path(folder.name) / "cache")
            editor = Workspace(session, pid, directory=folder)
            if pid:
                editor.revision, data = store.read(pid)
                session.load_project_zip(data)
            else:
                session.new_project("未命名工程")
            key = uuid4().hex
            self.active[key] = editor
            return key, editor

    def presence(self, pid: str | None = None):
        now = time.monotonic()
        result = {}
        with self.lock:
            for editor in self.active.values():
                if not editor.project_id or not editor.nickname or now - editor.last_seen > 55:
                    continue
                if pid and editor.project_id != pid:
                    continue
                result.setdefault(editor.project_id, []).append({
                    "id": editor.visitor_id, "name": editor.nickname, "editing": editor.editing,
                })
        return result

    def get(self, key: str):
        with self.lock:
            editor = self.active.get(key)
            if editor is None:
                raise HTTPException(410, "编辑会话已结束，请从工程列表重新打开")
            editor.touched = time.monotonic()
            return editor
