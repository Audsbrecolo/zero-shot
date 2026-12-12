"""Measure single-line crops. All reported boxes are in original image pixels."""

import math
import subprocess

import cv2
import numpy as np
from PIL import Image

from ..encoding import ocr_tool


def pixel_box(size, box):
    w, h = size
    a, b, c, d = box
    return [
        math.floor(a * w / 1000),
        math.floor(b * h / 1000),
        math.ceil(c * w / 1000),
        math.ceil(d * h / 1000),
    ]


def _reading(crop, box, engine):
    x, y, u, v = box
    sx, sy = (u - x) / crop.width, (v - y) / crop.height
    tokens = []
    for word in ocr_tool.extract(crop, engine, preserve_raw=True)[:48]:
        if not math.isfinite(word["confidence"]):
            continue
        a, b, c, d = word["box"]
        original = [
            max(x, x + round(a * sx)),
            max(y, y + round(b * sy)),
            min(u, x + round(c * sx)),
            min(v, y + round(d * sy)),
        ]
        if original[2] > original[0] and original[3] > original[1]:
            tokens.append(dict(word, box=original))
    return dict(
        raw=" ".join(t["raw"] for t in tokens)[:240],
        tokens=tokens,
        confidence=min((t["confidence"] for t in tokens), default=0.0),
        size=list(crop.size),
    )


def inspect(image, box, key, engine, warnings):
    crop = image.crop(box).convert("RGB")
    crop.thumbnail((1200, 600), Image.Resampling.LANCZOS)
    item = dict(id=key, box=box, readings=[], text="", status="unreadable")
    if min(crop.size) < 5:
        warnings.append(f"{key} 区域太小")
        return item, crop
    for scale in (1, 2):
        patch = (
            crop if scale == 1 else crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
        )
        try:
            item["readings"].append(_reading(patch, box, engine))
        except (
            OSError,
            ImportError,
            RuntimeError,
            subprocess.SubprocessError,
            ValueError,
            StopIteration,
        ) as exc:
            warnings.append(f"{key} OCR 不可用 ({type(exc).__name__})")
            break
    reads = [r for r in item["readings"] if r["raw"].strip()]
    if reads:
        # Comparison candidates may use a tentative reading, never erase the alternative.
        item["text"] = max(reads, key=lambda r: r["confidence"])["raw"]
        if len(reads) == 2 and reads[0]["raw"] != reads[1]["raw"]:
            item["status"] = "disagree"
        elif len(reads) == 2 and min(r["confidence"] for r in reads) >= 0.7:
            item["status"] = "agree"
        else:
            item["status"] = "tentative"
    return item, crop


def segment(crop, box):
    """Projection groups vertically disconnected dots. A run is only a glyph candidate."""
    gray = np.asarray(crop.convert("L"))
    if min(gray.shape) < 5 or np.ptp(gray) < 35:
        return [], []
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if np.mean(mask) > 127:
        mask = 255 - mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros(count, dtype=bool)
    for i, (_, _, w, h, area) in enumerate(stats[1:], 1):
        # Ignore isolated specks, long rules and panel borders.
        if area >= 2 and not (w >= crop.width * 0.94 and (h <= 2 or h >= crop.height * 0.94)):
            keep[i] = True
    ink = keep[labels]
    edges = np.flatnonzero(np.diff(ink.any(axis=0).astype(int), prepend=0, append=0))
    x, y, u, v = box
    sx, sy = (u - x) / crop.width, (v - y) / crop.height
    segments, masks = [], []
    for a, c in edges.reshape(-1, 2)[:96]:
        rows = np.flatnonzero(ink[:, a:c].any(axis=1))
        b, d = rows[0], rows[-1] + 1
        m = ink[b:d, a:c].astype("uint8") * 255
        _, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = int((hierarchy[0, :, 3] >= 0).sum())
        parts = len(hierarchy[0]) - holes
        coords = [x + round(a * sx), y + round(b * sy), x + round(c * sx), y + round(d * sy)]
        segments.append(dict(box=coords, parts=parts, holes=holes))
        masks.append(m)
    return segments, masks
