"""Stateful Human-in-the-Loop (HITL) multi-page session manager for TopoProto.

Enforces shared-server VRAM politeness: GPU encoder is loaded only during
feature extraction and immediately unloaded (`release_gpu_memory()`) so the
interactive Web UI holds ~0 MB GPU VRAM while idle.
"""

from __future__ import annotations

import copy
import hashlib
import re
from functools import cached_property
import io
import json
import time
import zipfile
from uuid import uuid4
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from adapters.handwriting import strategies
from app import author_colors, manuscript, writer_memory as wm

import cv2
import numpy as np

from adapters.handwriting.detector import (
    OfflineLineDetector,
    load_image_rgb,
    slice_line_into_patches,
    unwarp_line_polygon,
)
from adapters.handwriting.encoder import FrozenStyleEncoder
from adapters.handwriting.graph_builder import (
    aggregate_overlapping_patches,
    build_reading_order_graph,
)
from adapters.handwriting.schemas import (
    AuthorSpan,
    PageDetectionResult,
    TextLineBox,
    TextPatchBox,
)
from adapters.handwriting.style_model import TrainedStyleEncoder
from adapters.handwriting.visualizer import (
    _interpolate_span_quad,
)
from core import (
    DynamicPrototypeMemory,
    SpatioTemporalPrototypeRouter,
    TokenBatch,
)
from utils.resource_guard import configure_runtime

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class PageState:
    """In-memory attribution state for a single scanned manuscript page."""

    page_id: str
    image_path: Path
    image_width: int
    image_height: int
    det_result: PageDetectionResult
    patches: list[TextPatchBox]
    embeddings: np.ndarray
    line_widths: dict[int, float]
    labels: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    confidences: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    spans: list[AuthorSpan] = field(default_factory=list)
    display_name: str = ""
    routing_params: dict[str, Any] = field(default_factory=dict)

    region_types: dict[int,str] = field(default_factory=dict)
    edited_lines: set[int] = field(default_factory=set)
    # Manual human overrides: (line_idx, round(x_start, 1), round(x_end, 1)) -> author_id
    manual_overrides: dict[tuple[int, float, float], int] = field(default_factory=dict)

    @cached_property
    def image_version(self) -> str:
        # Images are immutable for the lifetime of a PageState.
        if not self.image_path.is_file():
            return ""
        with self.image_path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()



class HITLSession:
    """Coordinates handwriting perception, core/ online routing, and HITL feedback."""

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        cache_dir: Path = Path("data/cache"),
        upload_dir: Path = Path("data/uploads"),
        target_height: int = 64,
        window_width: int = 256,
        stride: int = 64,
        routing_mode: Literal["token", "segment"] = "segment",
        novelty_threshold: float = 0.52,
        switch_penalty: float = 2.2,
        min_segment_len: int = 4,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.cache_dir = Path(cache_dir)
        self.upload_dir = Path(upload_dir)
        self.target_height = int(target_height)
        self.window_width = int(window_width)
        self.stride = int(stride)

        self.routing_mode: Literal["token", "segment"] = routing_mode
        self.novelty_threshold = float(novelty_threshold)
        self.switch_penalty = float(switch_penalty)
        self.min_segment_len = int(min_segment_len)

        self.pages: dict[str, PageState] = {}
        self.page_order: list[str] = []
        self.author_names: dict[int, str] = {}
        self.author_colors: dict[int, str] = {}
        self.custom_colors: set[int] = set()
        self.writer_samples = None
        self.transcript = {}
        self.book_title = self.book_id = ""
        self.feedback_log: list[dict[str, Any]] = []
        self._undo_stack: list[dict[str, Any]] = []
        self.project_name: str = "golden_novel_demo"
        self.reference_project: str | None = None
        self._seed_memory_dict: dict[str, Any] | None = None
        self._seed_author_names: dict[int, str] = {}
        self.encoder_label: str = "uninitialized"
        self.router = self._build_router()

    def _build_router(
        self,
        seed_memory: DynamicPrototypeMemory | None = None,
    ) -> SpatioTemporalPrototypeRouter:
        if seed_memory is not None:
            memory = seed_memory
        elif self._seed_memory_dict is not None:
            memory = DynamicPrototypeMemory.from_dict(self._seed_memory_dict)
        else:
            memory = DynamicPrototypeMemory(
                ema_decay=0.9,
                sub_prototype_threshold=0.78,
                max_prototypes_per_class=4,
            )
        return SpatioTemporalPrototypeRouter(
            novelty_threshold=self.novelty_threshold,
            min_novel_run=3,
            novel_cohesion_threshold=0.55,
            smooth_alpha=0.60,
            smooth_iters=2,
            routing_mode=self.routing_mode,
            switch_penalty=self.switch_penalty,
            min_segment_len=self.min_segment_len,
            memory=memory,
        )

    def _extract_features_and_unload(
        self,
        page_crops: dict[str, list[np.ndarray]],
    ) -> dict[str, np.ndarray]:
        """Load style encoder on GPU, extract embeddings, and immediately free VRAM."""
        cfg = configure_runtime()
        if self.checkpoint_path is not None and self.checkpoint_path.exists():
            encoder: Any = TrainedStyleEncoder(
                checkpoint_path=self.checkpoint_path, device=cfg.device
            )
            self.encoder_label = f"trained:{self.checkpoint_path.name}"
        else:
            encoder = FrozenStyleEncoder(backbone="convnext_tiny", device=cfg.device)
            self.encoder_label = "frozen:convnext_tiny"

        out: dict[str, np.ndarray] = {}
        try:
            for pid, crops in page_crops.items():
                out[pid] = encoder.encode(crops)
        finally:
            encoder.unload()
        return out

    def _prepare_page_patches(
        self,
        image_path: Path,
        detector: OfflineLineDetector,
    ) -> tuple[PageDetectionResult, list[TextPatchBox], list[np.ndarray], dict[int, float]]:
        det_res = detector.detect_page(image_path, cache_dir=self.cache_dir)
        img_rgb = load_image_rgb(image_path)

        patches_all: list[TextPatchBox] = []
        crops_all: list[np.ndarray] = []
        lw_map: dict[int, float] = {}

        for line in det_res.lines:
            strip = unwarp_line_polygon(
                img_rgb, line.polygon, target_height=self.target_height
            )
            lw_map[line.line_idx] = float(strip.shape[1])
            p_boxes, p_crops = slice_line_into_patches(
                strip,
                page_id=det_res.page_id,
                line_idx=line.line_idx,
                window_width=self.window_width,
                stride=self.stride,
            )
            patches_all.extend(p_boxes)
            crops_all.extend(p_crops)

        return det_res, patches_all, crops_all, lw_map

    def load_directory(self, input_dir: Path) -> list[str]:
        """Load all scanned pages from `input_dir`, encode once, and route via core/."""
        image_paths = sorted(
            p for p in Path(input_dir).iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not image_paths:
            return []

        detector = OfflineLineDetector()
        raw_prepared: dict[str, tuple[Path, PageDetectionResult, list[TextPatchBox], dict[int, float]]] = {}
        page_crops: dict[str, list[np.ndarray]] = {}

        for path in image_paths:
            det_res, patches, crops, lw_map = self._prepare_page_patches(path, detector)
            pid = det_res.page_id
            raw_prepared[pid] = (path, det_res, patches, lw_map)
            page_crops[pid] = crops
        del detector

        embs_by_page = self._extract_features_and_unload(page_crops)

        self.pages.clear()
        self.page_order.clear()
        self.writer_samples = None
        self.transcript.clear()
        self.book_title = self.book_id = ""
        self.author_names.clear()
        self.author_colors.clear()
        self.custom_colors.clear()
        self.feedback_log.clear()

        for path in image_paths:
            pid = path.stem
            img_path, det_res, patches, lw_map = raw_prepared[pid]
            self.pages[pid] = PageState(
                page_id=pid,
                image_path=img_path,
                image_width=det_res.image_width,
                image_height=det_res.image_height,
                det_result=det_res,
                patches=patches,
                embeddings=embs_by_page[pid],
                line_widths=lw_map,
            )
            self.page_order.append(pid)

        self.reroute_all(reset_feedback=True)
        return list(self.page_order)

    def add_uploaded_page(self, filename: str, image_bytes: bytes) -> str:
        """Ingest a newly uploaded scanned page into the live prototype memory."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        if Path(filename).suffix.lower() not in IMAGE_EXTS:
            raise ValueError("不支持的图片格式")
        base = Path(filename).stem.strip() or "图片"
        name = base
        names = {page.display_name or pid for pid, page in self.pages.items()}
        n = 1
        while name in names:
            n += 1
            name = f"{base} ({n})"
        out_path = self.upload_dir / f"scan_{uuid4().hex}{Path(filename).suffix.lower()}"
        out_path.write_bytes(image_bytes)

        detector = OfflineLineDetector()
        det_res, patches, crops, lw_map = self._prepare_page_patches(out_path, detector)
        del detector

        pid = det_res.page_id
        previous_encoder = self.encoder_label
        embs = self._extract_features_and_unload({pid: crops})[pid]

        state = PageState(
            page_id=pid,
            image_path=out_path,
            display_name=name,
            image_width=det_res.image_width,
            image_height=det_res.image_height,
            det_result=det_res,
            patches=patches,
            embeddings=embs,
            line_widths=lw_map,
        )
        self._push_undo_snapshot()
        self._undo_stack[-1]["encoder"] = previous_encoder
        self.pages[pid] = state
        if pid not in self.page_order:
            self.page_order.append(pid)

        try:
            self.pages.update(wm.predict(self, [pid], self.router.memory))
            wm.replay(self)
        except Exception:
            self.undo_last_action()
            raise
        return pid

    def _route_single_page(
        self, state: PageState, update_memory: bool = True,
        router: SpatioTemporalPrototypeRouter | None = None,
    ) -> None:
        if not state.patches:
            state.labels = np.zeros((0,), dtype=np.int64)
            state.confidences = np.zeros((0,), dtype=np.float32)
            state.spans = []
            return

        edges, weights = build_reading_order_graph(state.patches)
        if router is None:
            router = copy.copy(self.router)
            for key, value in state.routing_params.items():
                setattr(router, key, value)
        res = strategies.route(router, TokenBatch(state.embeddings, edges, weights), state.patches, update_memory)
        locked_lines = state.edited_lines | {key[0] for key in state.manual_overrides}
        locked = [copy.copy(sp) for sp in state.spans if sp.line_idx in locked_lines]
        if locked and len(state.labels) == len(state.patches):
            mask = np.array([p.line_idx in locked_lines for p in state.patches])
            res.labels[mask] = state.labels[mask]
            res.confidences[mask] = state.confidences[mask]
        state.labels = res.labels
        state.confidences = res.confidences
        state.spans = aggregate_overlapping_patches(
            state.patches,
            state.labels,
            state.confidences,
            stride=float(self.stride),
        )
        # Re-apply any human-locked overrides on this page
        for sp in state.spans:
            key = (sp.line_idx, round(sp.x_start, 1), round(sp.x_end, 1))
            if key in state.manual_overrides:
                sp.author_id = state.manual_overrides[key]
                sp.confidence = 1.0

        if locked:
            state.spans = sorted(
                locked + [sp for sp in state.spans if sp.line_idx not in locked_lines],
                key=lambda sp: (sp.line_idx, sp.x_start),
            )

    def reroute_pages(
        self, page_id: str, scope: str, preserve: bool, routing_mode: str,
        novelty_threshold: float, switch_penalty: float, min_segment_len: int, lines=None, **extra,
    ) -> None:
        """Stage updates against private memory, then commit as one undoable operation."""
        start = self.page_order.index(page_id)
        selected = None
        if scope == "selection":
            selected = set(lines or [])
            st = self.pages[page_id]
            if not selected or not selected <= {s.line_idx for s in st.spans} - wm.excluded(st):
                raise ValueError("请框选有效文字行")
        targets = {"selection":[page_id], "page": [page_id], "following": self.page_order[start:], "all": self.page_order}[scope]
        params = dict(routing_mode=routing_mode, novelty_threshold=novelty_threshold,
                      switch_penalty=switch_penalty, min_segment_len=min_segment_len, **extra)
        base = self.router.memory
        if not preserve and params.get("policy","open") == "open":
            # Discard samples from lines about to be reset before predicting them.
            subset = copy.copy(self)
            subset.page_order = [pid for pid in self.page_order if pid not in targets]
            if selected:
                subset.pages = self.pages.copy()
                partial = copy.copy(st)
                partial.spans = [s for s in st.spans if s.line_idx not in selected]
                subset.pages[page_id] = partial
                subset.page_order = self.page_order
            base, _ = wm.build(subset, clean=True)
        pending = wm.predict(self, targets, base, params, preserve, selected)
        self._push_undo_snapshot()
        self.pages.update(pending)
        if params.get("policy") == "frozen":
            self.writer_samples = None
        else:
            wm.replay(self)

    def reroute_all(
        self,
        routing_mode: Literal["token", "segment"] | None = None,
        novelty_threshold: float | None = None,
        switch_penalty: float | None = None,
        min_segment_len: int | None = None,
        reset_feedback: bool = True,
    ) -> None:
        """Re-run core/ routing on CPU using cached embeddings (<50ms)."""
        if routing_mode is not None:
            self.routing_mode = routing_mode
        if novelty_threshold is not None:
            self.novelty_threshold = float(novelty_threshold)
        if switch_penalty is not None:
            self.switch_penalty = float(switch_penalty)
        if min_segment_len is not None:
            self.min_segment_len = max(1, int(min_segment_len))

        self.writer_samples = None
        self.router = self._build_router()
        if reset_feedback:
            self.feedback_log.clear()
            self._undo_stack.clear()
            self.author_names = copy.deepcopy(self._seed_author_names)
            for st in self.pages.values():
                st.manual_overrides.clear()
                st.edited_lines.clear()
                st.routing_params.clear()

        if any(wm.excluded(p) for p in self.pages.values()):
            self.pages.update(wm.predict(self, self.page_order, self.router.memory))
            wm.replay(self)
        else:
            for pid in self.page_order:
                self._route_single_page(self.pages[pid], update_memory=True)

    # ---------------- HITL Operations & Undo ----------------

    def _push_undo_snapshot(self) -> None:
        """Save lightweight deep copy of memory + per-page labels/spans before a HITL edit."""
        snap = {
            "memory": copy.deepcopy(self.router.memory),
            "writer_samples": self.writer_samples,
            "seed": self._seed_memory_dict,
            "seed_names": self._seed_author_names.copy(),
            "colors": self.author_colors.copy(),
            "custom_colors": self.custom_colors.copy(),
            "page_order": self.page_order.copy(),
            "encoder": self.encoder_label,
            "author_names": copy.deepcopy(self.author_names),
            "feedback_log": copy.deepcopy(self.feedback_log),
            "transcript": self.transcript.copy(),
            "book": (self.book_id, self.book_title),
            "pages": {
                pid: {
                    "display_name": st.display_name,
                    "routing_params": st.routing_params.copy(),
                    "region_types": st.region_types.copy(),
                    "edited_lines": st.edited_lines.copy(),
                    "labels": st.labels.copy(),
                    "confidences": st.confidences.copy(),
                    "spans": copy.deepcopy(st.spans),
                    "manual_overrides": copy.deepcopy(st.manual_overrides),
                }
                for pid, st in self.pages.items()
            },
        }
        self._undo_stack.append(snap)
        if len(self._undo_stack) > 30:
            self._undo_stack.pop(0)

    def undo_last_action(self) -> dict[str, Any]:
        """Restore state prior to the most recent HITL merge/reassign operation."""
        if not self._undo_stack:
            return {"undone": False, "remaining": 0}
        snap = self._undo_stack.pop()
        self.router.memory = snap["memory"]
        self.writer_samples = snap["writer_samples"]
        self._seed_memory_dict = snap["seed"]
        self._seed_author_names = snap["seed_names"]
        self.encoder_label = snap["encoder"]
        self.page_order = snap["page_order"]
        if "removed_page" in snap:
            pid, restored = snap["removed_page"]
            self.pages[pid] = restored
        self.pages = {pid: self.pages[pid] for pid in self.page_order}
        self.author_names = snap["author_names"]
        self.author_colors = snap["colors"]
        self.custom_colors = snap["custom_colors"]
        self.feedback_log = snap["feedback_log"]
        self.transcript = snap["transcript"]
        self.book_id, self.book_title = snap["book"]
        for pid, p_snap in snap["pages"].items():
            if pid in self.pages:
                st = self.pages[pid]
                st.display_name = p_snap["display_name"]
                st.routing_params = p_snap["routing_params"]
                st.region_types = p_snap["region_types"]
                st.edited_lines = p_snap["edited_lines"]
                st.labels = p_snap["labels"]
                st.confidences = p_snap["confidences"]
                st.spans = p_snap["spans"]
                st.manual_overrides = p_snap["manual_overrides"]
        return {"undone": True, "remaining": len(self._undo_stack)}

    def merge_authors(self, source_id: int, target_id: int) -> dict[str, Any]:
        """HITL: Merge `source_id` into `target_id` across memory and all loaded pages."""
        if source_id == target_id:
            return {"changed": False}
        if not {source_id, target_id} <= set(self.router.memory.class_ids):
            raise KeyError("作者不存在")
        self._push_undo_snapshot()
        if self._seed_memory_dict and str(source_id) in self._seed_memory_dict["classes"]:
            seed = DynamicPrototypeMemory.from_dict(self._seed_memory_dict)
            data = seed.to_dict()
            if target_id in seed.class_ids:
                seed.merge_classes(source_id, target_id)
                data = seed.to_dict()
            else:
                items = data["classes"].pop(str(source_id))
                for item in items:
                    item["class_id"] = target_id
                data["classes"][str(target_id)] = items
            self._seed_memory_dict = data
            self._seed_author_names.pop(source_id, None)
            if target_id in self.author_names:
                self._seed_author_names[target_id] = self.author_names[target_id]
        for st in self.pages.values():
            st.labels = np.where(st.labels == source_id, target_id, st.labels)
            for sp in st.spans:
                if sp.author_id == source_id:
                    sp.author_id = target_id
            for k, v in list(st.manual_overrides.items()):
                if v == source_id:
                    st.manual_overrides[k] = target_id
            # Keep geometry stable so transcript links and confirmation scope survive.
        wm.replay(self, drop=[source_id])

        self.author_names.pop(source_id, None)
        self.author_colors.pop(source_id, None)
        self.custom_colors.discard(source_id)
        entry = {
            "step": len(self.feedback_log) + 1,
            "action": "merge",
            "source_id": source_id,
            "target_id": target_id,
            "timestamp": round(time.time(), 2),
        }
        self.feedback_log.append(entry)
        return {"changed": True, "event": entry}

    def reassign_span(
        self,
        page_id: str,
        span_idx: int,
        target_author_id: int | None = None,
        create_new: bool = False,
        propagate_downstream: bool = False,
    ) -> dict[str, Any]:
        """HITL: Reassign a clicked span to another author (or spawn a new author) and update memory."""
        st = self.pages[page_id]
        if not (0 <= span_idx < len(st.spans)):
            raise IndexError(f"span_idx {span_idx} out of range")
        if not create_new and target_author_id not in self.router.memory.class_ids:
            raise ValueError("目标作者不存在")
        self._push_undo_snapshot()
        sp = st.spans[span_idx]
        old_author = sp.author_id
        dest_id = self.router.memory.to_dict()["next_class_id"] if create_new else int(target_author_id)
        patch_indices = [i for i, p in enumerate(st.patches) if p.line_idx == sp.line_idx
                         and sp.x_start <= (p.x_start + p.x_end) / 2 < sp.x_end]
        sp.author_id = dest_id
        sp.confidence = 1.0
        for idx in patch_indices:
            st.labels[idx] = dest_id
            st.confidences[idx] = 1.0
        st.manual_overrides[(sp.line_idx, round(sp.x_start, 1), round(sp.x_end, 1))] = dest_id
        wm.replay(self)
        if propagate_downstream:
            later = self.page_order[self.page_order.index(page_id) + 1:]
            self.pages.update(wm.predict(self, later, self.router.memory))
            wm.replay(self)

        entry = {
            "step": len(self.feedback_log) + 1,
            "action": "create_and_reassign" if create_new else "reassign",
            "page_id": page_id,
            "line_idx": sp.line_idx,
            "old_author": old_author,
            "new_author": dest_id,
            "timestamp": round(time.time(), 2),
        }
        self.feedback_log.append(entry)
        return {"changed": True, "event": entry, "new_author": dest_id}

    def rename_page(self, page_id: str, name: str) -> None:
        page = self.pages[page_id]
        clean = name.strip()
        if not clean or len(clean) > 120 or any(c in '/\\:*?"<>|' or ord(c) < 32 for c in clean):
            raise ValueError("请输入 1 至 120 个字符，不含路径符号或控制字符")
        if any((p.display_name or pid) == clean for pid, p in self.pages.items() if pid != page_id):
            raise ValueError("已有同名图片，请换一个名称")
        if clean != (page.display_name or page_id):
            self._push_undo_snapshot()
            page.display_name = clean

    def edit_boundary(
        self, page_id: str, span_idx: int, action: str, x: float | None = None,
        keep: str = "left", target_author_id: int | None = None, create_new: bool = False,
    ) -> None:
        """Lock edited geometry and invalidate confirmations on changed regions."""
        page = self.pages[page_id]
        spans = page.spans
        if not 0 <= span_idx < len(spans):
            raise ValueError("选区已失效，请重新选择")
        left = spans[span_idx]
        line = left.line_idx
        if action == "split":
            if not create_new and (
                target_author_id not in self.router.memory.class_ids or target_author_id == left.author_id
            ):
                raise ValueError("请为右段选择另一位作者")
            end = left.x_end
            right = copy.copy(left)
            if target_author_id is not None:
                right.author_id = target_author_id
        elif action in ("move", "merge"):
            right = next((sp for sp in spans if sp.line_idx == line
                          and abs(sp.x_start - left.x_end) < 0.01), None)
            if right is None or keep not in ("left", "right"):
                raise ValueError("需要同一行内相邻的两个区域")
            end = right.x_end
        else:
            raise ValueError("未知编辑操作")
        if action != "merge":
            if x is None or not left.x_start + 1 <= x <= end - 1:
                raise ValueError("分界线两侧至少保留一个像素")
            x = round(x, 1)
        self._push_undo_snapshot()
        for part in (left, right):
            page.manual_overrides.pop(wm.key(part), None)
        if action == "split":
            if create_new:
                right.author_id = self.router.memory.to_dict()["next_class_id"]
            spans.insert(span_idx + 1, right)
        if action == "merge":
            if keep == "right":
                left.author_id = right.author_id
            left.x_end = right.x_end
            spans.remove(right)
        else:
            left.x_end = right.x_start = x
            right.confidence = 1.0
        left.confidence = 1.0
        page.edited_lines.add(line)
        for part in ([left] if action == "merge" else [left, right]):
            if create_new and action == "split" and part is right:
                page.manual_overrides[wm.key(part)] = part.author_id
            for i, patch in enumerate(page.patches):
                if patch.line_idx == line and part.x_start <= (patch.x_start + patch.x_end) / 2 < part.x_end:
                    page.labels[i], page.confidences[i] = part.author_id, 1.0
        wm.replay(self)
        self.feedback_log.append(dict(step=len(self.feedback_log) + 1, action=action,
                                      page_id=page_id, line_idx=line, timestamp=time.time()))

    def set_author_color(self, author_id: int, color: str | None) -> None:
        if author_id not in self.router.memory.class_ids:
            raise ValueError("作者不存在")
        if color is not None and not re.fullmatch(r"#[0-9A-Fa-f]{6}", color):
            raise ValueError("颜色格式应为 #RRGGBB")
        self._push_undo_snapshot()
        if color is None:
            self.author_colors.pop(author_id, None)
            self.custom_colors.discard(author_id)
        else:
            self.author_colors[author_id] = color.lower()
            self.custom_colors.add(author_id)
        self._allocate_colors()

    def _allocate_colors(self):
        author_colors.allocate(self.author_colors, self.router.memory.class_ids)

    def _load_colors(self, manifest):
        self.author_colors = author_colors.read(manifest)
        self.custom_colors = set(manifest.get("custom_colors", [])) & self.author_colors.keys()

    def rename_author(self, author_id: int, name: str) -> None:
        self._push_undo_snapshot()
        clean = name.strip()
        if clean:
            self.author_names[int(author_id)] = clean
        else:
            self.author_names.pop(int(author_id), None)

    # ---------------- Serialization & Exports ----------------

    def get_author_display_name(self, author_id: int) -> str:
        return self.author_names.get(author_id, f"作者 {author_id + 1}" if author_id >= 0 else "待确认")

    def serialize_page(self, page_id: str) -> dict[str, Any]:
        st = self.pages[page_id]
        self._allocate_colors()
        lines_by_idx = {ln.line_idx: ln for ln in st.det_result.lines}
        sources = {(r["line_idx"], round(r["x_start"], 1), round(r["x_end"], 1)): r
                   for r in self.writer_samples or [] if r["page_id"] == page_id}
        spans_out = []
        for idx, sp in enumerate(st.spans):
            line = lines_by_idx.get(sp.line_idx)
            if line is None:
                continue
            lw = st.line_widths.get(sp.line_idx, max(sp.x_end, 1.0))
            quad = _interpolate_span_quad(line.polygon, sp.x_start, sp.x_end, lw)
            pts = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in quad]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            spans_out.append(
                {
                    "region_type": st.region_types.get(sp.line_idx,"body"),
                    "excluded": sp.line_idx in wm.excluded(st),
                    "span_idx": idx,
                    "confirmed": wm.confirmed(st, sp),
                    "sample_status": sources.get(wm.key(sp), {}).get("status"),
                    "sample_windows": len(sources.get(wm.key(sp), {}).get("windows", [])),
                    "line_idx": sp.line_idx,
                    "x_start": round(sp.x_start, 1),
                    "x_end": round(sp.x_end, 1),
                    "author_id": sp.author_id,
                    "author_name": self.get_author_display_name(sp.author_id),
                    "color": self.author_colors.get(sp.author_id, "#475569"),
                    "confidence": round(float(sp.confidence), 3),
                    "polygon": pts,
                    "bbox": [min(xs), min(ys), max(xs), max(ys)],
                }
            )
        return {
            "page_id": st.page_id,
            "display_name": st.display_name or st.page_id,
            "image_version": st.image_version,
            "routing_params": st.routing_params,
            "image_width": st.image_width,
            "image_height": st.image_height,
            "num_lines": len(st.det_result.lines),
            "num_patches": len(st.patches),
            "spans": spans_out,
        }

    def serialize_state(self) -> dict[str, Any]:
        self._allocate_colors()
        confirmed_counts = {}
        span_counts: dict[int, int] = {}
        for st in self.pages.values():
            for sp in st.spans:
                if wm.confirmed(st, sp):
                    confirmed_counts[sp.author_id] = confirmed_counts.get(sp.author_id, 0) + 1
                span_counts[sp.author_id] = span_counts.get(sp.author_id, 0) + 1

        authors = []
        for cid in self.router.memory.class_ids:
            protos = self.router.memory.get_prototypes(cid)
            authors.append(
                {
                    "author_id": cid,
                    "name": self.get_author_display_name(cid),
                    "color": self.author_colors[cid],
                    "custom_color": cid in self.custom_colors,
                    "num_prototypes": len(protos),
                    "proto_samples": sum(p.count for p in protos),
                    "confirmed": confirmed_counts.get(cid, 0),
                    "num_spans": span_counts.get(cid, 0),
                }
            )

        pages_summary = [
            {
                "page_id": pid,
                "display_name": self.pages[pid].display_name or pid,
                "image_version": self.pages[pid].image_version,
                "num_lines": len(self.pages[pid].det_result.lines),
                "num_spans": len(self.pages[pid].spans),
                "authors": sorted({sp.author_id for sp in self.pages[pid].spans}),
            }
            for pid in self.page_order
        ]

        return {
            "project_name": self.project_name,
            "reference_project": self.reference_project,
            "encoder": self.encoder_label,
            "routing_mode": self.routing_mode,
            "params": {
                "novelty_threshold": self.novelty_threshold,
                "switch_penalty": self.switch_penalty,
                "min_segment_len": self.min_segment_len,
            },
            "color_presets": author_colors.PRESETS,
            "memory_traced": self.writer_samples is not None,
            "confirmed": sum(confirmed_counts.values()),
            "short_samples": sum(r["status"] == "short" for r in self.writer_samples or []),
            "num_authors": self.router.memory.num_classes,
            "hitl_clicks": len(self.feedback_log),
            "can_undo": len(self._undo_stack) > 0,
            "undo_depth": len(self._undo_stack),
            "authors": authors,
            "pages": pages_summary,
            "feedback_log": self.feedback_log[-20:],
        }

    def export_mllm_json(self, with_ocr_text: bool = False) -> dict[str, Any]:
        """Export identity-aware structured `[Author_ID, BBox, Text]` payload for MLLMs."""
        ocr_engine = None
        if with_ocr_text:
            from rapidocr_onnxruntime import RapidOCR

            ocr_engine = RapidOCR(use_det=False, use_cls=False, use_rec=True)

        records: list[dict[str, Any]] = []
        for pid in self.page_order:
            st = self.pages[pid]
            page_ser = self.serialize_page(pid)
            img_rgb = load_image_rgb(st.image_path) if with_ocr_text else None
            for sp in page_ser["spans"]:
                if sp["excluded"]:
                    continue
                text_val: str | None = None
                if with_ocr_text and img_rgb is not None and ocr_engine is not None:
                    crop = unwarp_line_polygon(
                        img_rgb, sp["polygon"], target_height=48, pad_y_ratio=0.10
                    )
                    crop_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                    rec_res, _ = ocr_engine(
                        crop_bgr, use_det=False, use_cls=False, use_rec=True
                    )
                    if rec_res:
                        text_val = "".join(str(item[0]) for item in rec_res if item)
                records.append(
                    {
                        "page_id": pid,
                        "page_name": st.display_name or pid,
                        "line_idx": sp["line_idx"],
                        "author_id": sp["author_id"],
                        "author_name": sp["author_name"],
                        "bbox": sp["bbox"],
                        "polygon": sp["polygon"],
                        "confidence": sp["confidence"],
                        "text": text_val,
                    }
                )

        return {
            "schema": "topo-proto.mllm-identity-middleware.v1",
            "encoder": self.encoder_label,
            "routing_mode": self.routing_mode,
            "hitl_clicks": len(self.feedback_log),
            "authors": {
                str(cid): self.get_author_display_name(cid)
                for cid in self.router.memory.class_ids
            },
            "records": records,
        }

    def save_ground_truth(self, out_path: Path) -> dict[str, Any]:
        """Save current HITL-verified spans as reusable evaluation Ground Truth JSON."""
        spans_data = []
        for pid in self.page_order:
            st = self.pages[pid]
            for sp in st.spans:
                spans_data.append(
                    {
                        "page_id": sp.page_id,
                        "line_idx": sp.line_idx,
                        "x_start": round(float(sp.x_start), 2),
                        "x_end": round(float(sp.x_end), 2),
                        "author_id": int(sp.author_id),
                        "author_name": self.get_author_display_name(sp.author_id),
                    }
                )
        payload = {
            "schema": "topo-proto.ground-truth.v1",
            "pages": list(self.page_order),
            "hitl_clicks_used": len(self.feedback_log),
            "spans": spans_data,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {"saved_to": str(out_path), "num_spans": len(spans_data)}

    # ---------------- Client-Side Portable Project (.topo.zip) ----------------

    def export_project_zip(self) -> bytes:
        """Package full project (memory, pages, cached embeddings, images) into a portable .zip."""
        self._allocate_colors()
        pages_meta: list[dict[str, Any]] = []
        emb_dict: dict[str, np.ndarray] = {}

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for pid in self.page_order:
                st = self.pages[pid]
                img_fname = f"{pid}{st.image_path.suffix.lower() or '.png'}"
                if st.image_path.is_file():
                    zf.write(st.image_path, arcname=f"images/{img_fname}")
                emb_dict[pid] = st.embeddings.astype(np.float32)

                pages_meta.append(
                    {
                        "page_id": st.page_id,
                        "image_filename": img_fname,
                        "display_name": st.display_name or pid,
                        "routing_params": st.routing_params,
                        "region_types": st.region_types,
                        "edited_lines": sorted(st.edited_lines),
                        "image_width": st.image_width,
                        "image_height": st.image_height,
                        "det_lines": [
                            {
                                "line_idx": ln.line_idx,
                                "polygon": [[float(x), float(y)] for x, y in ln.polygon],
                                "bbox": [float(v) for v in ln.bbox],
                                "text": ln.text,
                            }
                            for ln in st.det_result.lines
                        ],
                        "patches": [
                            {
                                "line_idx": p.line_idx,
                                "patch_idx": p.patch_idx,
                                "x_start": float(p.x_start),
                                "x_end": float(p.x_end),
                                "line_width": float(p.line_width),
                                "line_height": float(p.line_height),
                            }
                            for p in st.patches
                        ],
                        "line_widths": {str(k): float(v) for k, v in st.line_widths.items()},
                        "labels": [int(v) for v in st.labels.tolist()],
                        "confidences": [round(float(v), 4) for v in st.confidences.tolist()],
                        "spans": [
                            {
                                "line_idx": sp.line_idx,
                                "x_start": float(sp.x_start),
                                "x_end": float(sp.x_end),
                                "author_id": int(sp.author_id),
                                "confidence": float(sp.confidence),
                            }
                            for sp in st.spans
                        ],
                        "manual_overrides": [
                            {
                                "line_idx": k[0],
                                "x_start": k[1],
                                "x_end": k[2],
                                "author_id": int(v),
                            }
                            for k, v in st.manual_overrides.items()
                        ],
                    }
                )

            project_manifest = {
                "schema": "topo-proto.project.v1",
                "project_name": self.project_name,
                "reference_project": self.reference_project,
                "exported_at": round(time.time(), 2),
                "encoder": self.encoder_label,
                "routing_mode": self.routing_mode,
                "params": {
                    "target_height": self.target_height,
                    "window_width": self.window_width,
                    "stride": self.stride,
                    "novelty_threshold": self.novelty_threshold,
                    "switch_penalty": self.switch_penalty,
                    "min_segment_len": self.min_segment_len,
                },
                "author_colors": {str(k): self.author_colors[k] for k in self.router.memory.class_ids},
                "custom_colors": sorted(self.custom_colors.intersection(self.router.memory.class_ids)),
                "writer_samples": self.writer_samples,
                "memory": self.router.memory.to_dict(),
                "seed_memory": self._seed_memory_dict,
                "seed_author_names": {str(k): v for k, v in self._seed_author_names.items()},
                "author_names": {str(k): v for k, v in self.author_names.items()},
                "feedback_log": self.feedback_log,
                "pages": pages_meta,
            }
            if self.transcript or self.book_title:
                book, links = manuscript.assemble(self)
                proof = dict(book_id=self.book_id, title=self.book_title, records=self.transcript)
                zf.writestr("proofreading.json", json.dumps(proof, ensure_ascii=False))
                zf.writestr("source_map.json", json.dumps(
                    dict(sources=list(manuscript.rows(self)), links=links), ensure_ascii=False))
                if book["chapters"]:
                    zf.writestr(f"books/{book['id']}.json", json.dumps(book, ensure_ascii=False, indent=2))
            zf.writestr(
                "project.json",
                json.dumps(project_manifest, ensure_ascii=False, indent=2),
            )

            emb_buf = io.BytesIO()
            np.savez_compressed(emb_buf, **emb_dict)
            zf.writestr("embeddings.npz", emb_buf.getvalue())

        return buf.getvalue()

    def load_project_zip(self, zip_bytes: bytes) -> dict[str, Any]:
        """Restore a complete project from a client-uploaded `.topo.zip` without re-running GPU."""
        with zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r") as zf:
            if "project.json" not in zf.namelist():
                raise ValueError("Invalid project zip: missing project.json")
            manifest = json.loads(zf.read("project.json").decode("utf-8"))
            if manifest.get("schema") != "topo-proto.project.v1":
                raise ValueError(f"Unsupported project schema: {manifest.get('schema')}")

            emb_npz = None
            if "embeddings.npz" in zf.namelist():
                emb_npz = np.load(io.BytesIO(zf.read("embeddings.npz")), allow_pickle=False)

            proj_name = str(manifest.get("project_name") or "imported_project")
            safe_dir = "".join(c if c.isalnum() or c in "-_" else "_" for c in proj_name) or "project"
            work_img_dir = self.upload_dir / "projects" / f"{safe_dir[:40]}_{uuid4().hex}"
            work_img_dir.mkdir(parents=True, exist_ok=True)

            params = manifest.get("params", {})
            self.target_height = int(params.get("target_height", self.target_height))
            self.window_width = int(params.get("window_width", self.window_width))
            self.stride = int(params.get("stride", self.stride))
            self.routing_mode = manifest.get("routing_mode", "segment")
            self.novelty_threshold = float(params.get("novelty_threshold", self.novelty_threshold))
            self.switch_penalty = float(params.get("switch_penalty", self.switch_penalty))
            self.min_segment_len = int(params.get("min_segment_len", self.min_segment_len))

            self.project_name = proj_name
            self.reference_project = manifest.get("reference_project")
            self.encoder_label = str(manifest.get("encoder", self.encoder_label))
            self._load_colors(manifest)
            self.writer_samples = manifest.get("writer_samples")
            self._seed_memory_dict = manifest.get("seed_memory")
            self._seed_author_names = {
                int(k): str(v) for k, v in manifest.get("seed_author_names", {}).items()
            }
            self.author_names = {
                int(k): str(v) for k, v in manifest.get("author_names", {}).items()
            }
            proof = json.loads(zf.read("proofreading.json")) if "proofreading.json" in zf.namelist() else {}
            self.transcript = proof.get("records", {})
            self.book_id = proof.get("book_id", "")
            if self.book_id and not re.fullmatch(r"[a-z0-9_-]{1,80}", self.book_id):
                raise ValueError("无效的电子书标识")
            self.book_title = proof.get("title", "")
            self.feedback_log = list(manifest.get("feedback_log", []))
            self._undo_stack.clear()

            restored_mem = DynamicPrototypeMemory.from_dict(manifest["memory"])
            self.router = self._build_router(seed_memory=restored_mem)

            self.pages.clear()
            self.page_order.clear()

            for pm in manifest.get("pages", []):
                pid = str(pm["page_id"])
                img_fname = str(pm["image_filename"])
                if (not pid or pid in self.pages or Path(pid).name != pid or pid in {".", ".."}
                        or Path(img_fname).name != img_fname or Path(img_fname).suffix.lower() not in IMAGE_EXTS):
                    raise ValueError("工程图片名称无效")
                arc_img = f"images/{img_fname}"
                img_disk_path = work_img_dir / Path(img_fname).name
                if arc_img not in zf.namelist():
                    raise ValueError("工程缺少原图")
                img_disk_path.write_bytes(zf.read(arc_img))

                det_lines = [
                    TextLineBox(
                        page_id=pid,
                        line_idx=int(ln["line_idx"]),
                        polygon=[(float(p[0]), float(p[1])) for p in ln["polygon"]],
                        bbox=tuple(float(v) for v in ln["bbox"]),  # type: ignore[arg-type]
                        text=ln.get("text"),
                    )
                    for ln in pm.get("det_lines", [])
                ]
                det_res = PageDetectionResult(
                    page_id=pid,
                    image_width=int(pm["image_width"]),
                    image_height=int(pm["image_height"]),
                    lines=det_lines,
                )
                patches = [
                    TextPatchBox(
                        page_id=pid,
                        line_idx=int(p["line_idx"]),
                        patch_idx=int(p["patch_idx"]),
                        x_start=float(p["x_start"]),
                        x_end=float(p["x_end"]),
                        line_width=float(p["line_width"]),
                        line_height=float(p.get("line_height", 64.0)),
                    )
                    for p in pm.get("patches", [])
                ]
                embs = (
                    np.asarray(emb_npz[pid], dtype=np.float32)
                    if emb_npz is not None and pid in emb_npz.files
                    else np.zeros((0, 0), dtype=np.float32)
                )
                spans = [
                    AuthorSpan(
                        page_id=pid,
                        line_idx=int(sp["line_idx"]),
                        x_start=float(sp["x_start"]),
                        x_end=float(sp["x_end"]),
                        author_id=int(sp["author_id"]),
                        confidence=float(sp["confidence"]),
                    )
                    for sp in pm.get("spans", [])
                ]
                overrides = {
                    (int(ov["line_idx"]), float(ov["x_start"]), float(ov["x_end"])): int(
                        ov["author_id"]
                    )
                    for ov in pm.get("manual_overrides", [])
                }

                self.pages[pid] = PageState(
                    page_id=pid,
                    image_path=img_disk_path,
                    display_name=pm.get("display_name") or pid,
                    region_types={int(k):v for k,v in pm.get("region_types",{}).items()},
                    edited_lines=set(pm.get("edited_lines", [])),
                    routing_params={
                        key: pm["routing_params"][key]
                        for key in ("routing_mode", "novelty_threshold", "switch_penalty", "min_segment_len", "cross_penalty", "trim_keep_ratio", "matcher", "policy", "neighbors")
                        if key in pm.get("routing_params", {})
                    },
                    image_width=det_res.image_width,
                    image_height=det_res.image_height,
                    det_result=det_res,
                    patches=patches,
                    embeddings=embs,
                    line_widths={int(k): float(v) for k, v in pm.get("line_widths", {}).items()},
                    labels=np.asarray(pm.get("labels", []), dtype=np.int64),
                    confidences=np.asarray(pm.get("confidences", []), dtype=np.float32),
                    spans=spans,
                    manual_overrides=overrides,
                )
                self.page_order.append(pid)

        return self.serialize_state()

    def new_project(
        self,
        project_name: str,
        reference_zip_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Create a fresh annotation project, optionally seeding prototypes from a reference .zip."""
        clean_name = project_name.strip() or f"project_{int(time.time())}"
        self.project_name = clean_name
        self.pages.clear()
        self.page_order.clear()
        self.writer_samples = None
        self.transcript.clear()
        self.book_title = self.book_id = ""
        self.feedback_log.clear()
        self._undo_stack.clear()

        self._load_colors({})
        if reference_zip_bytes:
            with zipfile.ZipFile(io.BytesIO(reference_zip_bytes), mode="r") as zf:
                if "project.json" not in zf.namelist():
                    raise ValueError("Invalid reference project zip: missing project.json")
                ref = json.loads(zf.read("project.json").decode("utf-8"))
                if ref.get("schema") != "topo-proto.project.v1":
                    raise ValueError(f"Unsupported reference schema: {ref.get('schema')}")
                self._load_colors(ref)
                self.reference_project = str(ref.get("project_name") or "reference")
                self._seed_memory_dict = wm.active(DynamicPrototypeMemory.from_dict(ref["memory"])).to_dict()
                self._seed_author_names = {
                    int(k): str(v) for k, v in ref.get("author_names", {}).items()
                }
                self.author_names = copy.deepcopy(self._seed_author_names)
                self.router = self._build_router(
                    seed_memory=DynamicPrototypeMemory.from_dict(self._seed_memory_dict)
                )
        else:
            self.reference_project = None
            self._seed_memory_dict = None
            self._seed_author_names = {}
            self.author_names = {}
            self.router = self._build_router()

        return self.serialize_state()
