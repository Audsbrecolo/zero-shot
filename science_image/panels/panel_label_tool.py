"""Associate nearby panel indices, headings and possible legend swatches with panels."""

import re
import subprocess
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from ..encoding import ocr_tool

INDEX = re.compile(r"^(?:\(([a-zA-Z]|\d{1,2})\)|\[([a-zA-Z]|\d{1,2})\]|([a-zA-Z]|\d{1,2})[.)])$")
ROLES = {
    "input": "input",
    "original": "input",
    "source": "input",
    "output": "output",
    "ours": "output",
    "result": "output",
    "gt": "gt",
    "ground truth": "gt",
    "baseline": "baseline",
    "mask": "mask",
    "prediction": "output",
    "zoom": "zoom",
    "detail": "zoom",
    "inset": "zoom",
}


def _swatch(image, box):
    x, y, _, v = box
    if x < 3 or v <= y:
        return None
    start = max(0, x - 2 * (v - y))
    patch = np.asarray(image.crop((start, y, x, v)))
    sample = patch[np.ptp(patch, axis=2) > 50]
    if len(sample) < max(6, 0.18 * (x - start) * (v - y)):
        return None
    rgb = np.median(sample, axis=0)
    if np.median(np.abs(sample - rgb).max(axis=1)) > 18:
        return None
    return dict(rgb=rgb.astype(int).tolist(), box=[start, y, x, v])


def _cost(p, word, is_index):
    x, y, u, v = p["box"]
    a, b, c, d = word["box"]
    w, h = u - x, v - y
    cx, cy = (a + c) / 2, (b + d) / 2
    gap = max(12, min(h * 0.38, 3 * (d - b)))
    if is_index:
        # Top left, top centre or centred below the panel.
        dx = min(abs(cx - x), abs(cx - (x + u) / 2))
        dy = min(abs(cy - y), abs(cy - v))
        if dx <= 0.34 * w and dy <= gap:
            return dx / w + dy / h
    elif x <= cx <= u and y - gap <= cy <= y + 0.18 * h:
        return abs(cx - (x + u) / 2) / w + abs(cy - y) / h
    return 10.0


def assign(image, panels, words):
    labels, headings = [], []
    for t in words:
        if not np.isfinite(t["confidence"]) or t["confidence"] < 0.55:
            continue
        text = t.get("raw", t["text"]).strip()
        match = INDEX.fullmatch(text)
        if match:
            labels.append(dict(t, index=next(g for g in match.groups() if g).lower()))
        elif any(ch.isalpha() for ch in text):
            headings.append(t)
    # Tesseract often returns the two words as separate tokens.
    for first in headings:
        if first["text"].lower() != "ground":
            continue
        x, y, u, v = first["box"]
        for second in headings:
            a, b, c, d = second["box"]
            if (
                second["text"].lower() == "truth"
                and 0 <= a - u <= v - y
                and min(d, v) - max(b, y) > 0.5 * (v - y)
            ):
                headings.remove(second)
                first.update(
                    text="Ground Truth",
                    raw="Ground Truth",
                    box=[x, min(y, b), c, max(v, d)],
                    confidence=min(first["confidence"], second["confidence"]),
                )
                break
    assigned = defaultdict(list)
    for key, pool in [("label", labels), ("title", headings)]:
        if not panels or not pool:
            continue
        cost = np.array([[_cost(p, t, key == "label") for t in pool] for p in panels])
        for i, j in zip(*linear_sum_assignment(cost), strict=True):
            if cost[i, j] >= 10:
                continue
            panel, word = panels[i], pool[j]
            panel[key] = word
            if key == "label":
                assigned[word["index"]].append(panel["id"])
            else:
                panel["title_role"] = ROLES.get(word["text"].strip(" :").lower(), "unknown")
                swatch = _swatch(image, word["box"])
                if swatch:
                    panel["swatch"] = swatch
    missing = []
    out_of_order = False
    indices = [p["label"]["index"] for p in panels if "label" in p]
    if len(indices) > 1 and (all(s.isalpha() for s in indices) or all(s.isdigit() for s in indices)):
        chars = indices[0].isalpha()
        values = [ord(s) if chars else int(s) for s in indices]
        out_of_order = values != sorted(values)
        if max(values) - min(values) <= 16:
            missing = [
                chr(k) if chars else str(k) for k in range(min(values), max(values)) if k not in values
            ]
    return dict(
        duplicates={k: v for k, v in assigned.items() if len(v) > 1},
        missing_between=missing,
        order=indices,
        out_of_order=out_of_order,
        unassigned=[p["id"] for p in panels if "label" not in p],
    )


def read(image, panels, engine, warnings):
    small = image.copy()
    small.thumbnail((1800, 1800))
    scale = (image.width / small.width, image.height / small.height) * 2
    # Textured panels can overwhelm page segmentation. Read exterior headings
    # first, then recover inset/coloured labels from the unmodified page.
    page = np.array(small)
    for p in panels:
        x, y, u, v = [round(x / s) for x, s in zip(p["box"], scale, strict=True)]
        page[y:v, x:u] = 255
    page[np.ptp(page, axis=2) > 70] = 255
    words = []
    try:
        words = ocr_tool.extract(Image.fromarray(page), engine, preserve_raw=True)[:200]
        extra = ocr_tool.extract(small, engine, preserve_raw=True)[:200]
        for t in extra:
            x, y, u, v = t["box"]
            if not any(
                a <= (x + u) / 2 <= c and b <= (y + v) / 2 <= d
                for a, b, c, d in (r["box"] for r in words if r["confidence"] >= 0.55)
            ):
                words.append(t)
    except (OSError, ImportError, RuntimeError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
        warnings.append(f"OCR 不可用，保留面板几何关系 ({type(exc).__name__})")
    for t in words:
        t["box"] = [round(x * s) for x, s in zip(t["box"], scale, strict=True)]
    return assign(image, panels, words)
