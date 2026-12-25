"""OCR of author spans, source-preserving edits and BambooPress assembly."""
from __future__ import annotations

import hashlib
import re
from statistics import median
from threading import Lock

import cv2
import numpy as np

from adapters.handwriting.detector import load_image_rgb, unwarp_line_polygon

_ocr_lock = Lock()


def source_id(page, sp):
    key = f"{page['page_id']}:{page['image_version']}:{sp['line_idx']}:{sp['x_start']}:{sp['x_end']}"
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def sources(session):
    for pid in session.page_order:
        page = session.serialize_page(pid)
        for sp in sorted(page["spans"], key=lambda s: (s["line_idx"], s["x_start"])):
            if sp.get("excluded"):
                continue
            yield page, sp, source_id(page, sp)


def recognize(session, page_id=None, force=False):
    """Only run the CPU recognizer on missing or explicitly requested crops."""
    targets = [(page, sp, key) for page, sp, key in sources(session)
               if (page_id is None or page["page_id"] == page_id)
               and (force or not session.transcript.get(key, {}).get("engine"))]
    if not targets:
        return 0
    from rapidocr_onnxruntime import RapidOCR

    pending = {}
    with _ocr_lock:
        engine = RapidOCR(use_det=False, use_cls=False, use_rec=True, intra_op_num_threads=4,
                          inter_op_num_threads=1, rec_use_cuda=False)
        last = None
        for page, sp, key in targets:
            if page["page_id"] != last:
                last = page["page_id"]
                image = load_image_rgb(session.pages[last].image_path)
            crop = unwarp_line_polygon(image, sp["polygon"], target_height=48, pad_y_ratio=0.08)
            result, _ = engine(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                               use_det=False, use_cls=False, use_rec=True)
            text = "".join(row[0] for row in result or [])
            confidence = min((float(row[1]) for row in result or []), default=0)
            pending[key] = dict(session.transcript.get(key, {}), page_id=last, raw=text,
                                confidence=round(confidence, 4), engine="RapidOCR")
    session._push_undo_snapshot()
    session.transcript.update(pending)
    return len(pending)


def layout(page):
    boxes = [sp["bbox"] for sp in page["spans"]]
    height = median(max(1, y2-y1) for _, y1, _, y2 in boxes)
    left = float(np.percentile([b[0] for b in boxes], 10))
    right = float(np.percentile([b[2] for b in boxes], 90))
    return height, left, right


def auto_break(current, previous):
    if previous is None:
        return "paragraph"
    same_page = previous["page_id"] == current["page_id"]
    if same_page and previous["line_idx"] == current["line_idx"]:
        return "join"
    x, y, _, bottom = current["bbox"]
    _, py, px, pb = previous["bbox"]
    h, left, _ = current["layout"]
    ph, pl, pr = previous["layout"]
    if same_page and min(bottom, pb) - max(y, py) > 0.35 * h and x > px - h:
        return "join"
    gap = same_page and y - pb > 0.85 * h
    short = pr - px > max(1.6 * ph, (pr - pl) * 0.14)
    indent = x - left > 0.68 * h
    ends = previous["raw"].rstrip().endswith(("。", "！", "？", "”", "!", "?", "…"))
    return "paragraph" if indent or gap or (short and (ends or same_page)) else "join"


def rows(session):
    prev = metrics = None
    for page, sp, key in sources(session):
        if prev is None or prev["page_id"] != page["page_id"]:
            metrics = layout(page)
        rec = session.transcript.get(key, {})
        row = dict(sp, id=key, page_id=page["page_id"], page_name=page["display_name"],
                   layout=metrics, raw=rec.get("raw", ""), engine=rec.get("engine"),
                   ocr_confidence=rec.get("confidence"), edit=rec.get("edit", {}))
        row["automatic"] = auto_break(row, prev)
        row["before"] = row["edit"].get("before") or row["automatic"]
        row["text"] = row["edit"].get("text", row["raw"])
        yield row
        prev = row


def assemble(session):
    title = session.book_title or session.project_name
    slug = session.book_id or re.sub("[^a-z0-9_-]", "", title.lower())
    if not slug:
        slug = "book-" + hashlib.sha256(title.encode()).hexdigest()[:10]
    book = dict(id=slug, title=title, authors=[], description="", coverColor="#285b51",
                themeColor="#285b51", themeColorNight="#aed9cc", chapters=[])
    links = []
    chapter = None
    author = None
    pending_break = None
    for row in rows(session):
        before = row["before"]
        if before == "skip":
            continue
        if before == "chapter":
            pending_break = ("chapter", row["edit"].get("chapter"))
        elif before != "join" and (not pending_break or pending_break[0] != "chapter"):
            pending_break = (before, None)
        for i, text in enumerate(row["text"].split("\n")):
            if i:
                pending_break = ("paragraph", None)
            if not text:
                continue
            kind, heading = pending_break or ("join", None)
            pending_break = None
            if chapter is None or kind == "chapter":
                n = len(book["chapters"])
                chapter = dict(id=f"c{n}", title=heading or f"第{n+1}章", parts=[], paragraphs=[])
                book["chapters"].append(chapter)
                author = None
            paragraphs = chapter["paragraphs"]
            if kind == "scene" and paragraphs:
                chapter.setdefault("sceneBreaks", []).append(len(paragraphs)-1)
            if not paragraphs or kind != "join":
                paragraphs.append([])
            para = paragraphs[-1]
            if author != row["author_id"]:
                author = row["author_id"]
                part = chapter["id"] + "-s" + str(len(chapter["parts"]))
                chapter["parts"].append(dict(id=part, author=row["author_name"]))
                if row["author_name"] not in book["authors"]:
                    book["authors"].append(row["author_name"])
            if not para or para[-1]["part"] != part:
                para.append(dict(part=part, text=""))
            start = len(para[-1]["text"])
            para[-1]["text"] += text
            links.append(dict(source_id=row["id"], chapter=chapter["id"], paragraph=len(paragraphs)-1,
                              segment=len(para)-1, start=start, end=start+len(text), part=part))
    return book, links
