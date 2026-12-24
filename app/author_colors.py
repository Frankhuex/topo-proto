"""Stable project colors, allocated far apart in perceptual Lab space."""
from __future__ import annotations

from functools import lru_cache
from itertools import product
import re

import cv2
import numpy as np

PRESETS = (
    "#0050d8", "#d83b00", "#008348", "#a300a6",
    "#b9003b", "#007d94", "#965200", "#5422a2",
    "#c05280", "#517500", "#1b3952", "#804834",
)


@lru_cache(maxsize=1024)
def lab(color):
    rgb = np.array(list(bytes.fromhex(color[1:])), dtype=np.float32) / 255
    return cv2.cvtColor(rgb.reshape(1, 1, 3), cv2.COLOR_RGB2Lab)[0, 0]


@lru_cache(maxsize=1)
def palette():
    # Keep strokes visible against paper: WCAG contrast >= 3.5 against white.
    colors = list(PRESETS)
    for rgb in product(range(0, 256, 17), repeat=3):
        if max(rgb) - min(rgb) < 90:
            continue
        c = np.array(rgb) / 255
        linear = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
        luminance = linear @ [.2126, .7152, .0722]
        if .046 <= luminance <= .25:
            colors.append("#%02x%02x%02x" % rgb)
    return colors, np.stack([lab(c) for c in colors])


def allocate(colors, ids):
    missing = [cid for cid in ids if cid not in colors]
    if not missing:
        return
    options, values = palette()
    distance = np.full(len(options), np.inf)

    def include(color):
        nonlocal distance
        distance = np.minimum(distance, np.sum((values - lab(color)) ** 2, axis=1))

    used = {colors[cid] for cid in ids if cid in colors}
    for color in used:
        include(color)
    for cid in missing:
        # Start with blue/orange, distinct even under common red-green deficiencies.
        color = PRESETS[1] if used == {PRESETS[0]} else options[int(distance.argmax())]
        used.add(color)
        colors[cid] = color
        include(color)


def read(manifest):
    return {int(k): v.lower() for k, v in manifest.get("author_colors", {}).items()
            if isinstance(v, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", v)}
