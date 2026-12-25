"""Optional narrow context for laboratory runs. No changes to archived embeddings."""

import copy
import weakref
from collections import OrderedDict
from threading import Lock

import cv2

from app.session import load_image_rgb, unwarp_line_polygon
from core.memory import l2_normalize

_lock = Lock()
_cache = OrderedDict()


def crops(session, page):
    rgb = load_image_rgb(page.image_path)
    lines = {line.line_idx: line for line in page.det_result.lines}
    strips = {}
    for p in page.patches:
        if p.line_idx not in strips:
            strips[p.line_idx] = unwarp_line_polygon(
                rgb, lines[p.line_idx].polygon, target_height=session.target_height
            )
        strip = strips[p.line_idx]
        end = min(strip.shape[1], int(p.x_end))
        start = int(p.x_start)
        width = min(session.window_width // 2, end - start)
        if width <= 0:
            raise ValueError("图像和窗口坐标不一致")
        left = (start + end - width) // 2
        yield cv2.resize(
            strip[:, left : left + width], (session.window_width, session.target_height)
        )


def enrich(trial, targets):
    path = trial.checkpoint_path
    if not path or not path.is_file() or trial.encoder_label != f"trained:{path.name}":
        raise ValueError("双尺度需要与工程匹配的训练权重")
    with _lock:
        pending = {}
        for pid in targets:
            page = trial.pages[pid] = copy.copy(trial.pages[pid])
            if not page.patches:
                continue
            key = id(page.embeddings)
            if key in _cache and _cache[key][0]() is page.embeddings:
                page.embeddings = _cache[key][1]
                _cache.move_to_end(key)
            else:
                pending[pid] = page
        if not pending:
            return

        class Inputs:
            def items(self):
                for pid, page in pending.items():
                    yield pid, list(crops(trial, page))

        narrow = trial._extract_features_and_unload(Inputs())
        for pid, page in pending.items():
            original = page.embeddings
            if original.shape != narrow[pid].shape:
                raise ValueError("双尺度特征维度不匹配")
            page.embeddings = l2_normalize(
                l2_normalize(original) + l2_normalize(narrow[pid])
            )
            _cache[id(original)] = weakref.ref(original), page.embeddings
            while len(_cache) > 12:
                _cache.popitem(last=False)
